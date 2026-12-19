"""Motor standalone nativo MI300X (gfx942): receita campeã `T=4 + MTP3` (608 CTAs) + pool paginado `8x262k` + continuous batching `B=1/2/4/8`.

Responsabilidades:
- Carregar `Qwen3.8-Flash-Next-FP8` completo (48 camadas target + camada 0 draft `mtp.*`, zero ATOM, zero aiter)
  diretamente de `model.safetensors.index.json` e dos shards `.safetensors` para HBM3 (`cuda:0`) + tabela PLE
  Engram (`47,68 GiB`) em RAM do host (`mmap` page-aligned registrado via `hipHostRegister`/`hipHostGetDevicePointer`).
- Aplicar em PyTorch puro na GPU as transformações exatas de layout exigidas pelos kernels CDNA3:
  - `qkv_proj.weight` (`[13312, 2560]` BF16) target e draft: de-interleave de `q_proj` em `[Gate | Q]` + `K` + `V`;
  - `in_proj_qkvzba.weight` (`[16480, 2560]` BF16): concatenação `[qkv | z | b | a]`;
  - `mlp.gate.weight` (`[513, 2560]` BF16) target e draft: concatenação `[router 512 | shared_expert_gate 1]`;
  - `mlp.shared_expert.gate_up_proj.weight` (`[1280, 2560]` BF16) target e draft: `[gate_proj | up_proj]`;
  - `mlp.experts.w13_weight` / `w2_weight` (FP8 E4M3FNUZ) target e draft: saneamento `0x80 -> 0x00`, `shuffle16x16`
    (`native/gfx942/mi300/gemm_fp8.h:indice_aiter_16x16`) e escalas F32 dobradas (`weight_scale_inv.float() * 2.0`);
  - tabelas `cos_cache`/`sin_cache` RoPE em BF16 (`rotary=64`, `theta=10_000_000`, `262.144` posições).
- Executar **prefill matricial** (`redline/engine/prefill.py`) em chunks sobre os mesmos pesos HBM3 + PLE RAM,
  populando exatamente os pools QSA paginados, GDN, PLE e draft MTP do slot selecionado (zero cópia permanente de pesos).
- Construir e capturar os grafos N5 de decode **`B in (1, 2, 4, 8), T=4` (`M=4, 8, 16, 32`) com MTP3 (3 drafts),
  MoE agrupado em `M>=12` e cabeça `PODA-2` em 608 faixas P4** (`grafo_passo_composto`), anexar o programa estático de
  produção (`cadeia_producao_serving_mi300.anexar`, **`fixo_2_por_mp` = 608 CTAs**) sobre `persistente.hsaco` +
  `sessao_runtime.so`, e executar continuous batching real atendendo até 8 usuários simultâneos num único lançamento GPU.
- Gerenciar **pool paginado dinâmico de `vagas` slots** (padrão `8 × 262.144` tokens sobre `65.533` páginas físicas
  compartilhadas = `1.048.528` tokens ativos + 3 páginas/slots dummy dedicados para padding seguro de lote) com
  reaproveitamento exato de prefixo LRU em HBM3, **cache multi-prefixo Tier 2 em RAM do host** (`CachePrefixoTier2RAM`),
  carga paralela multi-thread de shards `.safetensors` (`CarregadorShardsParalelo`), pré-processamento textual fora do
  escalonador GPU (`PoolPreprocessamentoCPU`), Lookup compartilhado multi-conversa (`IndiceLookupCompartilhadoCPU` /
  `spec_arvore_mi300.so`) e decodificação incremental O(1).

@package megakernel.runtime
@llmdoc Motor standalone de inferência MI300X (`gfx942`), 100% autocontido (zero ATOM, zero aiter, zero SHA gate).
        Dimensionamento dinâmico de CPU e RAM via `PerfilRecursosHost` (sem valores fixos de máquina). Todos os
        identificadores e documentação estão em pt-BR; saídas públicas do daemon IPC seguem o contrato de
        `redline.server/motor/mi300.py`.
"""

from __future__ import annotations

import array
import concurrent.futures
import contextlib
import ctypes
import hashlib
import json
import math
import mmap
import multiprocessing
import os
import queue
import random
import re
import struct
import sys
import threading
import time
import traceback
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from redline.engine.prefill import (
    CHUNK_GDN_WY,
    ContextoPrefillMatricial,
    EntradaMultimodalPreparada,
    _aplicar_rope_64,
    _executar_camada_draft_mtp,
    _gemma_rmsnorm,
    _obter_lib_prefill_hip,
    _reconstruir_estado_gdn_do_slot,
    carregar_torre_visual_opcional,
    construir_lut_ple_fp8_bf16,
    digest_midias_ate,
    executar_prefill_matricial,
    executar_um_chunk_prefill_matricial,
    finalizar_prefill_matricial,
    preparar_entrada_multimodal,
    preparar_prefill_matricial,
    selecionar_midias_cauda_prefill,
)

_EXECUTAR_PREFILL_MATRICIAL_ORIGINAL = executar_prefill_matricial
_PREPARAR_PREFILL_MATRICIAL_ORIGINAL = preparar_prefill_matricial
from redline.engine.vision_tower import mesclar_embeddings_multimodais
from redline.engine.host_resources import (
    BLOCO_PAGINAS_KV_TIER2_PADRAO,
    CachePrefixoTier2RAM,
    CarregadorShardsParalelo,
    EntradaPrefixoRAM,
    IndiceLookupCompartilhadoCPU,
    PerfilRecursosHost,
    PoolPreprocessamentoCPU,
)


PASTA_MODELO_PADRAO = Path("./models/qwen3.8-flash-next-fp8")
PASTA_CORE_PADRAO = Path("./build/gfx942")
BIBLIOTECA_HIP_PADRAO = Path("/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/libamdhip64.so.7")

CODIGO_DTYPE_ABI = {"f32": 1, "bf16": 2, "fp8": 3, "i32": 4, "i64": 5}
NUM_CAMADAS_QWEN38 = 48
CAMADAS_QSA_QWEN38 = tuple(range(3, NUM_CAMADAS_QWEN38, 4))
CAMADAS_GDN_QWEN38 = tuple(i for i in range(NUM_CAMADAS_QWEN38) if i not in CAMADAS_QSA_QWEN38)
EXPERTS_QWEN38 = 512
INTERMEDIARIO_MOE = 640
OCULTO_QWEN38 = 2560
HC_RAMOS = 4
CAP_REPLAYSSM = 16
CONV_L_GDN = 10
PLE_CAPS_MI300 = (9, 16)
PAGINA_QSA = 16
RATIO_QSA = 4
PAGINA_COMPRIMIDA_QSA = 4
PAGINAS_POOL_QSA_TETO = 65536
PLE_ALINHAMENTO_LINHAS_HBM3 = 131072  # 131.072 * 160 B = 20 MiB (5.120 x 4 KiB pages / 10 x 2 MiB THP)
PLE_RESERVA_HBM3_GIB_PADRAO = 8.0
SLOTS_DUMMY_MAX = 3  # Máximo de faixas dummy em B in (1, 2, 4, 8): N=5 -> B=8 precisa de 3 dummies.
BUCKETS_LOTE_MI300 = (1, 2, 4, 8)
BUCKETS_LOTE_HIPGRAPH_MI300 = (1, 2, 3, 4, 5, 6, 7, 8)
BUCKETS_T8_MI300 = (1, 2)
PLE_COLUNAS = 160
PLE_SHARDS = 128
CONTEXTO_MAXIMO_ABI = 262144
VOCAB_QWEN38 = 248320
T_PASSO_MTP = 4
PASSOS_DRAFT_MTP = 3
T_PASSO_LOOKUP_T8 = 8
LOOKUP_K_MAX_T8 = 7
LOOKUP_MIN_PROPS_T8 = 4
LOOKUP_MIN_NGRAM = 5
LOOKUP_MAX_NGRAM = 16
LOOKUP_CONTEXTO_JANELA = 8
LIMIAR_STAGING_SHARD_BYTES = 512 * 1024 * 1024
RESERVA_RAM_HOST_GB = 24.0
CACHE_RAM_MIN_TOKENS = 512
TIER2_PREAQUECER_STARTUP_MB_PADRAO = 4096
TIER2_STAGING_SLOTS_GPU_PADRAO = 2
LIMIAR_PREFILL_CURTO_COALESCENCIA = 2048
ORCAMENTO_PREFILL_CURTO_COALESCENCIA = 4096
CHUNK_PREFILL_FLASH_PADRAO = 16384
# @llmdoc Particionamento adaptativo A6 (`4096` com decode concorrente vs `16384` ocioso): troca intencional
#         de justiça de latência sob carga (dentro da tolerância associativa `D-R28-4`). Para forçar
#         determinismo bit-a-bit sob carga variável, fixe `FLASH_CHUNK_PREFILL_PREEMPTIVO=16384`.
CHUNK_PREFILL_PREEMPTIVO_FLASH_PADRAO = 4096
DECODE_PASSOS_POR_CHUNK_PREEMPTIVO_FLASH_PADRAO = 6
A6_ORCAMENTO_DECODE_FRACAO_FLASH_PADRAO = 0.45
A6_PASSOS_DECODE_MIN_ADAPTATIVO_FLASH = 4
A6_PASSOS_DECODE_MAX_ADAPTATIVO_FLASH = 16
A6_EMA_PASSO_DECODE_MS_INICIAL = 18.0
PASSO_CKPT_MULTI_FLASH = 16384
FRONTEIRAS_CKPT_MULTI_CEDO_FLASH: tuple[int, ...] = (4096, 8192, 12288)
MAX_CKPTS_MULTI_FLASH_PADRAO = 64
MAX_BYTES_CKPTS_MULTI_FLASH_MB_PADRAO = 2048
TAG_CAMINHO_DEDUP_PREFILL_FLASH = "flash_prefill_v1_c16384_wy64_qsa2048"
TAG_CAMINHO_DEDUP_PREFILL_FLASH_C4096 = "flash_prefill_v1_c4096_wy64_qsa2048"
TAG_CAMINHO_DEDUP_PREFILL_FLASH_C4096_C16384 = "flash_prefill_v1_c4096_c16384_wy64_qsa2048"
LIMITE_DRAFT_PENDENTE_TOKENS = 256
BLOCO_COPIA_H2H_AVULSOS = 1024
GRID_CAMPEAO_MI300 = "fixo_2_por_mp"

# Contrato do caminho HIP Graph Occ=4 (`kernels/gfx942/flash_decode.hip`, ABI v8, 100% pesos/pools compartilhados).
FLASH_DECODE_ABI_VERSAO = 8
GDN_REPLAY_STRIDE_FLASH = 260
FLAG_VAGA_DUMMY = 0
FLAG_VAGA_TEMP = 1
FLAG_VAGA_GREEDY = 2
FLASH_HIPGRAPH_MIN_B_PADRAO = 1
FLASH_MOE_F32_LOTE_MAX_L_PADRAO = 8
PASTA_DFLASH2_FLASH_PADRAO = Path(
    "./models/dflash2/qwen38-flash-next-incoai"
)
CAMADAS_TAP_DFLASH2_FLASH_PADRAO: tuple[int, ...] = (5, 15, 25, 35, 45)
DFLASH2_MAX_B_FLASH_PADRAO = 2
LM_HEAD_PODA2_TOPK_MAX_L_FLASH_PADRAO = 8
DFLASH2_AL_MIN_FLASH_PADRAO = 0.0
DFLASH2_HISTERESE_PASSOS_MIN_PADRAO = 8
DFLASH2_EMA_AL_INICIAL = 5.0
DFLASH2_EMA_AL_PESO_ANT = 0.65
DFLASH2_EMA_AL_PESO_ATUAL = 0.35
DFLASH2_EMA_AL_TEMP_PESO_ANT = 0.85
DFLASH2_EMA_AL_TEMP_PESO_ATUAL = 0.15
DFLASH2_HISTERESE_TEMP_CONFIRM_PASSOS = 3
DFLASH2_MTP3_EMA_INICIAL = 2.05
DFLASH2_MTP3_EMA_PESO_ANT = 0.85
DFLASH2_MTP3_EMA_PESO_ATUAL = 0.15
DFLASH2_RAZAO_MTP3_PADRAO = 1.15
DFLASH2_AL_PISO_RELATIVO_PADRAO = 2.25
DFLASH2_REHABILITAR_COOLDOWN_BASE_PADRAO = 24
DFLASH2_REHABILITAR_COOLDOWN_FATOR_MAX = 4
DFLASH2_REHABILITAR_COOLDOWN_MAX_PADRAO = (
    DFLASH2_REHABILITAR_COOLDOWN_BASE_PADRAO * DFLASH2_REHABILITAR_COOLDOWN_FATOR_MAX
)
DFLASH2_REHABILITAR_SONDA_PASSOS_PADRAO = 6
DFLASH2_TAPS_PEND_CAP_PADRAO = 512
DFLASH2_MIN_NOVOS_REATIVAR_PADRAO = 64


def _ler_dflash2_max_b_flash(bruto_env: str | None = None) -> int:
    """Resolve e valida fail-loud o teto de lote `FLASH_DFLASH2_MAX_B` (`1..8`, padrão `2`).

    @param bruto_env Sobrescrita opcional para testes (quando `None`, lê `FLASH_DFLASH2_MAX_B`).
    @return Inteiro em `1..8` definindo o maior bucket `B` roteado ao Mega-Grafo DFlash2 no Flash-Next.
    @throws ValueError Se o valor informado não for inteiro válido em `1..8`.
    @llmdoc Roteamento híbrido adaptativo: em `B <= 2` (padrão provado em silício na MI300X) usa Mega-Grafo
            DFlash2 `T=8` (`L <= 16`) com sonda de 1 passo, histerese e zero penalidade em `B=3..8`;
            `FLASH_DFLASH2_MAX_B` em `1..8` permanece suportado via env (com GDN Deferred Register-Replay ou
            `s_snaps_all=32` quando `>= 4`).
    """
    bruto = os.environ.get("FLASH_DFLASH2_MAX_B", "") if bruto_env is None else str(bruto_env)
    bruto = bruto.strip()
    if not bruto:
        return DFLASH2_MAX_B_FLASH_PADRAO
    try:
        val = int(bruto)
    except ValueError as exc:
        raise ValueError(f"FLASH_DFLASH2_MAX_B inválido: {bruto!r} (esperado inteiro em 1..8).") from exc
    if not (1 <= val <= 8):
        raise ValueError(f"FLASH_DFLASH2_MAX_B fora do intervalo [1, 8]: {val}.")
    return val


def _ler_dflash2_al_min_flash(bruto_env: str | None = None) -> float:
    """Resolve e valida fail-loud o limiar de histerese `FLASH_DFLASH2_AL_MIN` (`0..8`, padrão `0.0` opt-in).

    @param bruto_env Sobrescrita opcional para testes (quando `None`, lê `FLASH_DFLASH2_AL_MIN`).
    @return Float finito em `[0.0, 8.0]` (`0.0` desativa a histerese para A/B puro).
    @throws ValueError Se o valor informado não for numérico finito em `[0.0, 8.0]`.
    @llmdoc Histerese adaptativa lossless (`DFlash2 T=8 <-> MTP3 T=4`): quando o EMA de aceitação do slot
            cai abaixo de `FLASH_DFLASH2_AL_MIN` após `DFLASH2_HISTERESE_PASSOS_MIN` passos, o slot rebaixa
            limpamente para MTP3 (eliminando regressão em prosa sem tocar código/raciocínio).
    """
    bruto = os.environ.get("FLASH_DFLASH2_AL_MIN", "") if bruto_env is None else str(bruto_env)
    bruto = bruto.strip()
    if not bruto:
        return DFLASH2_AL_MIN_FLASH_PADRAO
    try:
        val = float(bruto)
    except ValueError as exc:
        raise ValueError(f"FLASH_DFLASH2_AL_MIN inválido: {bruto!r} (esperado float em [0.0, 8.0]).") from exc
    if not math.isfinite(val) or not (0.0 <= val <= 8.0):
        raise ValueError(f"FLASH_DFLASH2_AL_MIN fora do intervalo [0.0, 8.0]: {val}.")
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
        raise ValueError(f"DFLASH2_HISTERESE_PASSOS_MIN inválido: {bruto!r} (esperado inteiro >= 1).") from exc
    if val < 1:
        raise ValueError(f"DFLASH2_HISTERESE_PASSOS_MIN fora do intervalo [1, +inf): {val}.")
    return val


def _ler_dflash2_overlap_host(bruto_env: str | None = None) -> bool:
    """Resolve a flag booleana `DFLASH2_OVERLAP_HOST` (padrão `True`; `0/false/nao/no` desativa para A/B).

    @param bruto_env Sobrescrita opcional para testes (quando `None`, lê `DFLASH2_OVERLAP_HOST`).
    @return `True` se Overlap Host-GPU de 1 passo está habilitado no Mega-Grafo DFlash2.
    @llmdoc Controla launch-ahead de 1 passo no Mega-Grafo DFlash2 (sujeito também a `FLASH_OVERLAP_HOST_LOTE`).
    """
    bruto = os.environ.get("DFLASH2_OVERLAP_HOST", "") if bruto_env is None else str(bruto_env)
    bruto = bruto.strip().lower()
    if not bruto:
        return True
    return bruto not in ("0", "false", "nao", "no", "off")


def _ler_dflash2_rehabilitar_cooldown_base(bruto_env: str | None = None) -> int:
    """Resolve e valida fail-loud o cooldown base `DFLASH2_REHABILITAR_COOLDOWN_BASE` (`>= 0`, padrão `24`).

    @param bruto_env Sobrescrita opcional para testes (quando `None`, lê `DFLASH2_REHABILITAR_COOLDOWN_BASE`).
    @return Inteiro `>= 0` (`0` desativa re-habilitação contínua, preservando rebaixamento de mão única).
    @throws ValueError Se o valor informado não for inteiro `>= 0`.
    @llmdoc Backoff exponencial em passos MTP3 (`24 -> 48 -> 96` com padrão `24`) antes de re-sondar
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
            f"DFLASH2_REHABILITAR_COOLDOWN_BASE inválido: {bruto!r} (esperado inteiro >= 0)."
        ) from exc
    if val < 0:
        raise ValueError(f"DFLASH2_REHABILITAR_COOLDOWN_BASE fora do intervalo [0, +inf): {val}.")
    return val


def _ler_dflash2_rehabilitar_cooldown_max(bruto_env: str | None = None) -> int:
    """Resolve e valida fail-loud o teto de cooldown `DFLASH2_REHABILITAR_COOLDOWN_MAX` (`>= 0`, padrão `0` auto).

    @param bruto_env Sobrescrita opcional para testes (quando `None`, lê `DFLASH2_REHABILITAR_COOLDOWN_MAX`).
    @return Inteiro `>= 0` (`0` aplica o teto automático `4 * cooldown_base`, isto é, `96` para base `24` e `192` para `48`).
    @throws ValueError Se o valor informado não for inteiro `>= 0`.
    @llmdoc Permite limitar ou estender o backoff exponencial de re-sonda sem quebrar overrides customizados de
            `DFLASH2_REHABILITAR_COOLDOWN_BASE`.
    """
    bruto = os.environ.get("DFLASH2_REHABILITAR_COOLDOWN_MAX", "") if bruto_env is None else str(bruto_env)
    bruto = bruto.strip()
    if not bruto:
        return 0
    try:
        val = int(bruto)
    except ValueError as exc:
        raise ValueError(
            f"DFLASH2_REHABILITAR_COOLDOWN_MAX inválido: {bruto!r} (esperado inteiro >= 0)."
        ) from exc
    if val < 0:
        raise ValueError(f"DFLASH2_REHABILITAR_COOLDOWN_MAX fora do intervalo [0, +inf): {val}.")
    return val


def _ler_dflash2_rehabilitar_sonda_passos(bruto_env: str | None = None) -> int:
    """Resolve e valida fail-loud a janela de sonda `DFLASH2_REHABILITAR_SONDA_PASSOS` (`>= 1`, padrão `6`).

    @param bruto_env Sobrescrita opcional para testes (quando `None`, lê `DFLASH2_REHABILITAR_SONDA_PASSOS`).
    @return Inteiro `>= 1` definindo quantos passos DFlash2 executar em cada re-sonda antes de decidir manter ou rebaixar.
    @throws ValueError Se o valor informado não for inteiro `>= 1`.
    @llmdoc Janela curta (`6` passos) com média exata sem viés inicial: reduz rejeições falsas por variância
            de amostragem em `T=1.0`, mantendo custo desprezível em prosa longa e 100% do ganho em código/raciocínio.
    """
    bruto = os.environ.get("DFLASH2_REHABILITAR_SONDA_PASSOS", "") if bruto_env is None else str(bruto_env)
    bruto = bruto.strip()
    if not bruto:
        return DFLASH2_REHABILITAR_SONDA_PASSOS_PADRAO
    try:
        val = int(bruto)
    except ValueError as exc:
        raise ValueError(
            f"DFLASH2_REHABILITAR_SONDA_PASSOS inválido: {bruto!r} (esperado inteiro >= 1)."
        ) from exc
    if val < 1:
        raise ValueError(f"DFLASH2_REHABILITAR_SONDA_PASSOS fora do intervalo [1, +inf): {val}.")
    return val


def _ler_dflash2_razao_mtp3(bruto_env: str | None = None) -> float:
    """Resolve e valida fail-loud o fator relativo `DFLASH2_RAZAO_MTP3` (`[0.0, 4.0]`, padrão `1.15`).

    @param bruto_env Sobrescrita opcional para testes (quando `None`, lê `DFLASH2_RAZAO_MTP3`).
    @return Float finito em `[0.0, 4.0]` (`0.0` desativa a adaptação relativa e preserva limiar estático `FLASH_DFLASH2_AL_MIN`).
    @throws ValueError Se o valor informado não for numérico finito em `[0.0, 4.0]`.
    @llmdoc Modela o ponto de equilíbrio real `DFlash2 T=8` (~10,0 ms/passo) vs `MTP3 T=4` (~8,7 ms/passo, +15%):
            quando `AL_dflash2 >= 1,15 * mtp3_ema_al` (respeitando piso relativo e teto `FLASH_DFLASH2_AL_MIN`),
            o DFlash2 entrega maior vazão em tok/s e não sofre rebaixamento prematuro em `T=1.0`.
    """
    bruto = os.environ.get("DFLASH2_RAZAO_MTP3", "") if bruto_env is None else str(bruto_env)
    bruto = bruto.strip()
    if not bruto:
        return DFLASH2_RAZAO_MTP3_PADRAO
    try:
        val = float(bruto)
    except ValueError as exc:
        raise ValueError(f"DFLASH2_RAZAO_MTP3 inválido: {bruto!r} (esperado float em [0.0, 4.0]).") from exc
    if not math.isfinite(val) or not (0.0 <= val <= 4.0):
        raise ValueError(f"DFLASH2_RAZAO_MTP3 fora do intervalo [0.0, 4.0]: {val}.")
    return val


def _ler_dflash2_al_piso_relativo(bruto_env: str | None = None) -> float:
    """Resolve e valida fail-loud o piso mínimo relativo `DFLASH2_AL_PISO_RELATIVO` (`[0.0, 8.0]`, padrão `2.25`).

    @param bruto_env Sobrescrita opcional para testes (quando `None`, lê `DFLASH2_AL_PISO_RELATIVO`).
    @return Float finito em `[0.0, 8.0]` limitando inferiormente `DFLASH2_RAZAO_MTP3 * mtp3_ema_al`.
    @throws ValueError Se o valor informado não for numérico finito em `[0.0, 8.0]`.
    @llmdoc Garante que ruído puro em `T=1.0` (`AL ~ 1,7..1,8`) sempre rebaixe para MTP3 mesmo quando a EMA
            recente do MTP3 cair temporariamente abaixo de `1,95`, sem nunca ultrapassar `FLASH_DFLASH2_AL_MIN`.
    """
    bruto = os.environ.get("DFLASH2_AL_PISO_RELATIVO", "") if bruto_env is None else str(bruto_env)
    bruto = bruto.strip()
    if not bruto:
        return DFLASH2_AL_PISO_RELATIVO_PADRAO
    try:
        val = float(bruto)
    except ValueError as exc:
        raise ValueError(
            f"DFLASH2_AL_PISO_RELATIVO inválido: {bruto!r} (esperado float em [0.0, 8.0])."
        ) from exc
    if not math.isfinite(val) or not (0.0 <= val <= 8.0):
        raise ValueError(f"DFLASH2_AL_PISO_RELATIVO fora do intervalo [0.0, 8.0]: {val}.")
    return val


def _ler_dflash2_min_novos_reativar(bruto_env: str | None = None) -> int:
    """Resolve e valida fail-loud o mínimo de tokens novos `DFLASH2_MIN_NOVOS_REATIVAR` (`>= 0`, padrão `64`).

    @param bruto_env Sobrescrita opcional para testes (quando `None`, lê `DFLASH2_MIN_NOVOS_REATIVAR`).
    @return Inteiro `>= 0` (`0` desativa reativação curta, exigindo `reap==0`, rewind exato ou `novos >= W`).
    @throws ValueError Se o valor informado não for inteiro `>= 0`.
    @llmdoc Em turnos multi-turn do Claude Code após Tier-2/Fork/B>=3 ou rewind profundo onde `novos < 2048`,
            permite reativar o DFlash2 100% lossless com `dflash2_pos_base = reaproveitados` (posição relativa 0),
            lendo estritamente os `novos` tokens frescos recém-prefillados sem nenhum slot antigo no anel SWA.
    """
    bruto = os.environ.get("DFLASH2_MIN_NOVOS_REATIVAR", "") if bruto_env is None else str(bruto_env)
    bruto = bruto.strip()
    if not bruto:
        return DFLASH2_MIN_NOVOS_REATIVAR_PADRAO
    try:
        val = int(bruto)
    except ValueError as exc:
        raise ValueError(
            f"DFLASH2_MIN_NOVOS_REATIVAR inválido: {bruto!r} (esperado inteiro >= 0)."
        ) from exc
    if val < 0:
        raise ValueError(f"DFLASH2_MIN_NOVOS_REATIVAR fora do intervalo [0, +inf): {val}.")
    return val


def _resolver_teto_paginas_qsa_flash(teto_padrao: int = PAGINAS_POOL_QSA_TETO) -> int:
    """Resolve e valida `FLASH_PAGINAS_POOL_QSA_TETO` (`>= 16`, padrão `65536`).

    @param teto_padrao Teto padrão em páginas de 16 tokens (`65536` = `1.048.576` tokens).
    @return Número máximo de páginas físicas QSA a alocar na HBM3.
    @throws ValueError Se `FLASH_PAGINAS_POOL_QSA_TETO` estiver definida com valor inválido ou `< 16`.
    @llmdoc Permite ajustar a partição entre pool KV QSA em HBM3 e PLE residente em HBM3 (ex.: `24576` páginas
            acomoda `100%` dos `47,68 GiB` da PLE na HBM3 com `0` tráfego PCIe, usando Tier-2 RAM para o restante).
    """
    bruto = os.environ.get("FLASH_PAGINAS_POOL_QSA_TETO", "").strip()
    if not bruto:
        return int(teto_padrao)
    try:
        valor = int(bruto)
    except ValueError as exc:
        raise ValueError(f"FLASH_PAGINAS_POOL_QSA_TETO inválido: {bruto!r}") from exc
    if valor < 16:
        raise ValueError(f"FLASH_PAGINAS_POOL_QSA_TETO deve ser >= 16, recebido {valor}")
    return valor


def _interpretar_flash_ple_config() -> tuple[str, float, float | None]:
    """Resolve e valida `FLASH_PLE_MODO` (`auto` | `ram` | `hbm3`), `FLASH_PLE_RESERVA_HBM3_GIB` e `FLASH_PLE_HBM3_MAX_GIB`.

    @return Tupla `(modo_ple, reserva_hbm3_gib, max_hbm3_gib)`.
    @throws ValueError Se qualquer uma das variáveis contiver valor inválido ou fora de faixa.
    @llmdoc Em `auto` (padrão), ocupa a HBM3 livre acima de `reserva_hbm3_gib` (padrão `8,0 GiB`) até `100%` da PLE
            (`47,68 GiB`), devolvendo a RAM promovida ao kernel via `MADV_DONTNEED`. Em `ram`, mantém `100%` na RAM
            para A/B puro. Em `hbm3`, exige que `100%` da PLE caiba na HBM3 (fail-loud se não couber).
    """
    modo = os.environ.get("FLASH_PLE_MODO", "auto").strip().lower() or "auto"
    if modo not in ("auto", "ram", "hbm3"):
        raise ValueError(f"FLASH_PLE_MODO inválido: {modo!r} (esperado 'auto', 'ram' ou 'hbm3').")

    bruto_res = os.environ.get("FLASH_PLE_RESERVA_HBM3_GIB", "").strip()
    if not bruto_res:
        reserva_gib = PLE_RESERVA_HBM3_GIB_PADRAO
    else:
        try:
            reserva_gib = float(bruto_res)
        except ValueError as exc:
            raise ValueError(f"FLASH_PLE_RESERVA_HBM3_GIB inválido: {bruto_res!r}") from exc
        if not math.isfinite(reserva_gib) or reserva_gib < 0.5:
            raise ValueError(f"FLASH_PLE_RESERVA_HBM3_GIB deve ser >= 0.5 GiB, recebido {reserva_gib}")

    bruto_max = os.environ.get("FLASH_PLE_HBM3_MAX_GIB", "").strip()
    if not bruto_max:
        max_gib: float | None = None
    else:
        try:
            max_gib = float(bruto_max)
        except ValueError as exc:
            raise ValueError(f"FLASH_PLE_HBM3_MAX_GIB inválido: {bruto_max!r}") from exc
        if not math.isfinite(max_gib) or max_gib < 0.0:
            raise ValueError(f"FLASH_PLE_HBM3_MAX_GIB deve ser >= 0.0 GiB, recebido {max_gib}")
    return modo, reserva_gib, max_gib


def _resolver_flags_dflash2_flash_env(
    log_fn: Callable[[str], None] | None = None,
) -> tuple[bool, bool]:
    """Resolve e valida `FLASH_DFLASH2` (`0` | `1` | `auto`) e `FLASH_DFLASH2_SONDA_1PASSO` a partir do ambiente.

    @param log_fn Callback opcional de log para registrar a auto-detecção em `FLASH_DFLASH2=auto`.
    @return Tupla `(usar_dflash2, sonda_rapida_1passo)`.
    @throws ValueError Se `FLASH_DFLASH2` ou `FLASH_DFLASH2_SONDA_1PASSO` contiverem valores inválidos.
    @llmdoc Em modo `auto`, consulta `resolver_caminho_checkpoint_dflash2("flash")` (que exige `config.json` e
            `model.safetensors`), ativando o DFlash2 quando um checkpoint íntegro existe e mantendo MTP3 em
            `FileNotFoundError`.
    """
    modo_df_fn = os.environ.get("FLASH_DFLASH2", "0").strip().lower()
    if modo_df_fn in ("", "0", "false", "nao", "não", "no", "off"):
        usar_dflash2 = False
    elif modo_df_fn in ("1", "true", "sim", "yes", "on"):
        usar_dflash2 = True
    elif modo_df_fn == "auto":
        from redline.engine.dflash2_draft import resolver_caminho_checkpoint_dflash2

        try:
            ckpt_auto = resolver_caminho_checkpoint_dflash2("flash")
            usar_dflash2 = True
            if log_fn is not None:
                log_fn(f"[motor] FLASH_DFLASH2=auto: checkpoint detectado em {ckpt_auto}.")
        except FileNotFoundError:
            usar_dflash2 = False
            if log_fn is not None:
                log_fn("[motor] FLASH_DFLASH2=auto: nenhum checkpoint DFlash2 encontrado; mantendo MTP3.")
    else:
        raise ValueError(f"FLASH_DFLASH2 inválido: {modo_df_fn!r} (esperado 0, 1 ou auto).")

    bruto_sonda = os.environ.get("FLASH_DFLASH2_SONDA_1PASSO", "").strip().lower()
    if bruto_sonda in ("", "0", "false", "nao", "não", "no", "off"):
        sonda_1passo = False
    elif bruto_sonda in ("1", "true", "sim", "yes", "on"):
        sonda_1passo = True
    else:
        raise ValueError(f"FLASH_DFLASH2_SONDA_1PASSO inválido: {bruto_sonda!r} (esperado 0 ou 1).")
    return usar_dflash2, sonda_1passo


@dataclass
class _StagingDFlash2Flash:
    """Buffers pinned estáticos de staging H2D/D2H do Mega-Grafo DFlash2 `(B, T)` no Flash-Next (0 alocações por passo)."""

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
FOLGA_PAGINAS_QSA_CRESCIMENTO_PADRAO = 32  # 32 páginas = 512 tokens de reserva oportunista (evita quedas de overlap)
CAMINHO_FLASH_DECODE_SO_PADRAO = PASTA_CORE_PADRAO / "flash_decode.so"
HC_LARGURA_QWEN38 = HC_RAMOS * OCULTO_QWEN38
HC_LOWRANK_QWEN38 = 320
GDN_CONV_C_QWEN38 = 10240
GDN_Z_DIM_QWEN38 = 6144
GDN_QKVZBA_QWEN38 = 16480
QSA_HQ_QWEN38 = 24
QSA_HKV_QWEN38 = 2
QSA_D_QWEN38 = 256
QSA_QKV_QWEN38 = 13312
QSA_IDX_QWEN38 = 640
QSA_DECODE_NSPLIT = 16
BUDGET_QSA_GRUPOS = 512
LIMIAR_QSA_FLASH_CAUSAL = 2048
TOPK_MOE_QWEN38 = 10
MAX_L_DEC_FLASH = 32
MAX_R_DEC_FLASH = 320
EOS_PLE_QWEN38 = 248044
LM_HEAD_ARGMAX_BLOCOS = (VOCAB_QWEN38 + 511) // 512
LM_HEAD_PODA2_TILES = VOCAB_QWEN38 // 16
LM_HEAD_PODA2_BLOCOS = 304
MAPA_INDICE_GDN_QWEN38: dict[int, int] = {c: i for i, c in enumerate(CAMADAS_GDN_QWEN38)}
SIMBOLOS_FLASH_DECODE_ABI_V1: tuple[str, ...] = (
    "mk_fn_decode_abi_versao",
    "mk_fn_embed_hc_expand_bf16",
    "mk_fn_embed_gather_bf16",
    "mk_fn_hc_norm_down_silu_bf16",
    "mk_fn_hc_up_mix_inject_bf16",
    "mk_fn_gemma_rmsnorm_bf16",
    "mk_fn_draft_somar_h_e_bf16",
    "mk_fn_ple_hash_gather_batched_bf16",
    "mk_fn_ple_decode_batched_bf16",
    "mk_fn_gdn_passo_batched_bf16",
    "mk_fn_qsa_batched_bf16",
    "mk_fn_moe_rotear_agrupar",
    "mk_fn_moe_shared_silu_e_quant_a_bf16",
    "mk_fn_moe_rotear_silu_quant_a",
    "mk_fn_moe_decode_gate_up_indireto_fp8",
    "mk_fn_moe_decode_down_scatter_rotas_fp8",
    "mk_fn_moe_shared_down_reduce_hc_injetar_bf16",
    "mk_fn_out_proj_hc_injetar_bf16",
    "mk_fn_gemm_skinny_bf16",
    "mk_fn_gemm_skinny_duplo_bf16",
    "mk_fn_lm_head_argmax_bf16",
    "mk_fn_commit_rollback_batched",
    "mk_fn_selecionar_raiz_draft_batched",
)
SIMBOLOS_FLASH_DECODE_ABI_V2: tuple[str, ...] = SIMBOLOS_FLASH_DECODE_ABI_V1 + (
    "mk_fn_lm_head_poda2_argmax_bf16",
)
SIMBOLOS_FLASH_DECODE_ABI_V3: tuple[str, ...] = SIMBOLOS_FLASH_DECODE_ABI_V2 + (
    "mk_fn_moe_decode_gate_up_sn40_sk5_f32_fp8",
    "mk_fn_moe_decode_down_scatter_n64_f32_fp8",
    "mk_fn_verificar_greedy_preparar_draft_b1",
    "mk_fn_empacotar_saida_megagrafo_b1",
)
SIMBOLOS_FLASH_DECODE_ABI_V4: tuple[str, ...] = SIMBOLOS_FLASH_DECODE_ABI_V3 + (
    "mk_fn_verificar_greedy_preparar_draft_batched",
    "mk_fn_empacotar_saida_megagrafo_batched",
)
SIMBOLOS_FLASH_DECODE_ABI_V5: tuple[str, ...] = SIMBOLOS_FLASH_DECODE_ABI_V4 + (
    "mk_fn_moe_decode_gate_up_f32_lote_fp8",
    "mk_fn_moe_decode_down_scatter_f32_lote_fp8",
)
SIMBOLOS_FLASH_DECODE_ABI_V6: tuple[str, ...] = SIMBOLOS_FLASH_DECODE_ABI_V5 + (
    "mk_fn_lm_head_logits_bf16",
    "mk_fn_amostrar_leviathan_preparar_draft_b1",
    "mk_fn_amostrar_leviathan_preparar_draft_lote",
)
SIMBOLOS_FLASH_DECODE_ABI_V7: tuple[str, ...] = SIMBOLOS_FLASH_DECODE_ABI_V6 + (
    "mk_fn_gdn_passo_fundido_replay_bf16",
    "mk_fn_gdn_commit_replay_slots",
    "mk_fn_commit_conv_e_marcar_replay_batched",
)
SIMBOLOS_FLASH_DECODE_ABI_V8: tuple[str, ...] = SIMBOLOS_FLASH_DECODE_ABI_V7 + (
    "mk_fn_draft_prologo_embed_norms_bf16",
)


@dataclass
class CheckpointPrefixoMI300:
    """Snapshot leve CPU dos estados recorrentes GDN+PLE em uma fronteira múltipla de 16k de um slot Flash-Next.

    @llmdoc Permite reutilizar prefixos intermediários (`16k, 32k, ...`) tanto in-place (quando há edição ou
            micro-compactação no meio do histórico) quanto via Fork H2H para requisições concorrentes ou subagentes,
            sem duplicar páginas KV enquanto o slot origem permanecer vivo na HBM3.
    """

    pos_tokens: int
    tokens: list[int]
    estados_cpu: dict[str, Any]
    h_alvo: Any
    digest_midia: bytes = b""
    mrope_delta: int = 0
    evento_copia: Any = None
    criado_em: float = field(default_factory=time.monotonic)
    invalidado: bool = False
    pos_prefill_puro: int = 0
    tag_prefill_puro: str = ""
    em_uso_fork: int = 0
    mv_tokens: memoryview | None = field(default=None, repr=False)
    _tokens_ref: Any = field(default=None, init=False, repr=False)

    def obter_mv_tokens(self) -> memoryview:
        """Retorna `memoryview` 1D `uint32` cacheado para comparação `memcmp` em C zero-copy.

        @return `memoryview` contíguo (`format == 'I'`) espelhando integralmente `self.tokens`.
        @llmdoc Constrói `array('I')` sob demanda uma única vez e reconstrói se `self.tokens` for substituído
                ou alterar de tamanho, acelerando `_selecionar_slot_livre` e `_executar_fork_h2h_slot`.
        """
        if (
            self.mv_tokens is not None
            and self._tokens_ref is self.tokens
            and len(self.mv_tokens) == len(self.tokens)
        ):
            return self.mv_tokens
        self.mv_tokens = memoryview(array.array("I", self.tokens))
        self._tokens_ref = self.tokens
        return self.mv_tokens


@dataclass
class _PlanoForkH2HMI300:
    """Plano de cópia HBM3->HBM3 (Fork H2H) de páginas KV + restauração GDN/PLE de outro slot do Flash-Next.

    @llmdoc Valida `slot_origem.geracao == geracao_origem`, `not ckpt.invalidado` e snapshot de páginas físicas
            antes da cópia D2D para garantir ausência total de corrida com resets concorrentes.
    """

    slot_origem: EstadoSlotMI300
    geracao_origem: int
    pos_tokens: int
    num_paginas: int
    paginas_origem_snapshot: tuple[int, ...]
    ckpt: CheckpointPrefixoMI300
    digest_midia: bytes = b""
    mrope_delta: int = 0


@dataclass
class EstadoSlotMI300:
    """Estado lógico de um slot independente no pool paginado dinâmico da MI300X (`8 × 262k`).

    @llmdoc Cada slot mantém sua lista dinâmica de páginas físicas QSA (`paginas`), espelhada num tensor
            pinned `bt_cpu` (`[colunas_qsa]` int32) para preenchimento instantâneo da `block_table`, sua
            linha própria nos pools GDN/PLE (`slot_id`), multi-checkpoints periódicos `16k` (`ckpts_prefixo`)
            e buffers próprios de Prompt/Suffix Lookup O(1).
    """

    slot_id: int
    paginas: list[int] = field(default_factory=list)
    bt_cpu: Any = None
    paginas_gpu: Any = None
    bt_versao: int = 0
    bt_versao_prefixo: int = 0
    tokens_em_cache: list[int] = field(default_factory=list)
    gdn_write_pos: int = 0
    num_accepted_prev: int = 1
    ultimo_acesso: float = 0.0
    ocupado: bool = False
    lookup_handle: Any = None
    c_lookup_props: Any = None
    c_lookup_tam: Any = None
    c_lookup_add: Any = None
    h_alvo_ultimo: Any = None
    ckpt_prompt_tokens: list[int] = field(default_factory=list)
    ckpt_prompt_estados: dict[str, Any] | None = None
    ckpt_prompt_h_alvo: Any = None
    ckpt_prompt_evento: Any = None
    ckpt_prompt_evento_fork: Any = None
    digest_midia: bytes = b""
    mrope_delta: int = 0
    ckpt_prompt_digest_midia: bytes = b""
    ckpt_prompt_mrope_delta: int = 0
    draft_pendente_pos: int | None = None
    draft_pendente_h: list[Any] = field(default_factory=list)
    draft_pendente_ids: list[int] = field(default_factory=list)
    _ple_ngram_sujo_hipgraph: bool = False
    paginas_min_uso: int = 0
    geracao: int = 0
    draft_pos_sinc: int = 0
    pos_prefill_puro: int = 0
    tag_prefill_puro: str = ""
    uid_geracao_cow: str = ""
    pos_cow_compartilhado: int = 0
    ckpt_prompt_pos_prefill_puro: int = 0
    ckpt_prompt_tag_prefill_puro: str = ""
    ckpt_prompt_uid_geracao_cow: str = ""
    ckpt_prompt_pos_cow_compartilhado: int = 0
    ckpts_prefixo: dict[int, CheckpointPrefixoMI300] = field(default_factory=dict)
    ckpt_pos_pendente: int | None = None
    fork_h2h_pendente: _PlanoForkH2HMI300 | None = None
    entrada_ram_pendente: EntradaPrefixoRAM | None = None
    dflash2_valido: bool = False
    dflash2_pos_sinc: int = 0
    dflash2_pos_base: int = 0
    dflash2_taps_pend_n: int = 0
    dflash2_passos_slot: int = 0
    dflash2_ema_al: float = DFLASH2_EMA_AL_INICIAL
    dflash2_obs_ema: int = 0
    dflash2_abaixo_consecutivos: int = 0
    dflash2_ultima_temp: float = 0.0
    dflash2_rebaixado: bool = False
    dflash2_cooldown_mtp: int = 0
    dflash2_rebaixamentos_consecutivos: int = 0
    dflash2_sonda_ativa: bool = False
    dflash2_sonda_soma_al: int = 0
    mtp3_ema_al: float = DFLASH2_MTP3_EMA_INICIAL
    mtp3_obs_histerese: int = 0

    def obter_mv_tokens_em_cache(self) -> memoryview:
        """Retorna `memoryview` 1D `uint32` sempre consistente com `self.tokens_em_cache`.

        @return `memoryview` contíguo (`format == 'I'`) espelhando integralmente `self.tokens_em_cache`.
        @llmdoc Constrói `array('I')` sob demanda (chamado apenas em `_lookup_adicionar` com `n > 8` e em
                `tocar_se_existe` no despejo Tier-2, nunca no hot-path de decode `n <= 8`), evitando qualquer
                estado cacheado stale caso `self.tokens_em_cache` sofra mutação in-place externa (`del`, slice,
                atribuição por índice).
        """
        return memoryview(array.array("I", self.tokens_em_cache))

    def obter_mv_ckpt_prompt(self) -> memoryview:
        """Retorna `memoryview` 1D `uint32` sempre consistente com `self.ckpt_prompt_tokens`.

        @return `memoryview` contíguo (`format == 'I'`) espelhando integralmente `self.ckpt_prompt_tokens`.
        @llmdoc Espelha a API de `EstadoSlotQwen4` para `tocar_se_existe` em Tier 2 RAM sem risco de cache
                incoerente sob mutação in-place externa.
        """
        return memoryview(array.array("I", self.ckpt_prompt_tokens))


def _prefixo_igual_rapido(
    prompt_seq: Sequence[int],
    alvo_seq: Sequence[int],
    n: int,
    *,
    mv_prompt: memoryview | None = None,
    mv_alvo: memoryview | None = None,
) -> bool:
    """Verifica se os primeiros `n` tokens de `prompt_seq` coincidem exatamente com os primeiros `n` de `alvo_seq`.

    @param prompt_seq Sequência de entrada (`list[int]`, `array.array('I')` ou similar).
    @param alvo_seq Sequência de referência (cache ou checkpoint de slot).
    @param n Quantidade exata de tokens do prefixo a comparar (`>= 0`).
    @param mv_prompt `memoryview` 1D `uint32` opcional correspondente a `prompt_seq` para `memcmp` C zero-copy.
    @param mv_alvo `memoryview` 1D `uint32` opcional correspondente a `alvo_seq` para `memcmp` C zero-copy.
    @return `True` se ambas as sequências possuírem ao menos `n` elementos e coincidirem integralmente em `[0, n)`.
    @llmdoc Realiza fast-reject O(1) em 3 pontos (`0`, `n // 2`, `n - 1`) antes de qualquer comparação linear ou
            alocação de fatia. Quando recebe `mv_prompt`/`mv_alvo` ou `array.array('I')`, compara via `memoryview`
            em C sem cópia; mantém 100% de compatibilidade com `list[int]` e combinações heterogêneas.
    """
    n_i = int(n)
    if n_i <= 0:
        return n_i == 0
    if len(prompt_seq) < n_i or len(alvo_seq) < n_i:
        return False
    if prompt_seq[0] != alvo_seq[0]:
        return False
    if n_i > 1:
        if prompt_seq[n_i - 1] != alvo_seq[n_i - 1]:
            return False
        if n_i > 2 and prompt_seq[n_i // 2] != alvo_seq[n_i // 2]:
            return False
    if (
        mv_prompt is not None
        and mv_alvo is not None
        and len(mv_prompt) >= n_i
        and len(mv_alvo) >= n_i
    ):
        return mv_prompt[:n_i] == mv_alvo[:n_i]
    if (
        isinstance(prompt_seq, array.array)
        and isinstance(alvo_seq, array.array)
        and prompt_seq.typecode == "I"
        and alvo_seq.typecode == "I"
    ):
        return memoryview(prompt_seq)[:n_i] == memoryview(alvo_seq)[:n_i]
    if isinstance(prompt_seq, list) and isinstance(alvo_seq, list):
        if len(alvo_seq) == n_i:
            return prompt_seq[:n_i] == alvo_seq
        return prompt_seq[:n_i] == alvo_seq[:n_i]
    prompt_cmp = prompt_seq[:n_i].tolist() if isinstance(prompt_seq, array.array) else list(prompt_seq[:n_i])
    alvo_cmp = alvo_seq[:n_i].tolist() if isinstance(alvo_seq, array.array) else list(alvo_seq[:n_i])
    return prompt_cmp == alvo_cmp


def _decompor_runs_copia_paginas(
    pags_src: Sequence[int],
    pags_dst: Sequence[int],
) -> tuple[list[tuple[int, int, int]], list[int], list[int]]:
    """Decompõe o pareamento `(pags_src[i] -> pags_dst[i])` em runs contíguos e pares avulsos.

    @param pags_src Lista de páginas físicas de origem.
    @param pags_dst Lista de páginas físicas de destino (mesmo tamanho que `pags_src`).
    @return Tupla `(runs_contiguos, avulsos_src, avulsos_dst)` onde cada run é `(s0, d0, qtd)` com `qtd >= 2`
            e `pags_src[i+k] == s0 + k`, `pags_dst[i+k] == d0 + k`.
    @throws ValueError Se `len(pags_src) != len(pags_dst)`.
    @llmdoc Usado pelo ramo fallback `FLASH_FORK_H2H_COW=0` em `_executar_fork_h2h_slot` para copiar trechos
            contíguos via fatia `.copy_(..., non_blocking=True)` sem alocar temporários gigantes de `index_select`.
    """
    n = len(pags_src)
    if n != len(pags_dst):
        raise ValueError(
            f"Comprimento incompatível na decomposição de runs H2H: src={n}, dst={len(pags_dst)}"
        )
    runs: list[tuple[int, int, int]] = []
    avulsos_src: list[int] = []
    avulsos_dst: list[int] = []
    i = 0
    while i < n:
        s0 = int(pags_src[i])
        d0 = int(pags_dst[i])
        qtd = 1
        while (
            i + qtd < n
            and int(pags_src[i + qtd]) == s0 + qtd
            and int(pags_dst[i + qtd]) == d0 + qtd
        ):
            qtd += 1
        if qtd >= 2:
            runs.append((s0, d0, qtd))
        else:
            avulsos_src.append(s0)
            avulsos_dst.append(d0)
        i += qtd
    if len(avulsos_src) == 1:
        runs.append((avulsos_src[0], avulsos_dst[0], 1))
        avulsos_src.clear()
        avulsos_dst.clear()
    return runs, avulsos_src, avulsos_dst


class AlocadorPaginasQSA:
    """Alocador dinâmico de páginas físicas QSA (16 tokens/página) compartilhado entre todos os slots com suporte a CoW.

    @llmdoc Permite 8 usuários simultâneos compartilharem ~1,05M tokens em HBM3 (`65.533` páginas úteis)
            com crescimento sob demanda até `262.144` tokens por slot, Copy-on-Write (`_refcount`) em Fork H2H
            (0 bytes copiados no prefixo compartilhado) e expulsão LRU de slots ociosos respeitando referências vivas.
    """

    def __init__(
        self,
        total_paginas_usuario: int,
        pagina_fallback: int,
        torch: Any,
        *,
        folga_crescimento_paginas: int = 0,
    ) -> None:
        """Inicializa a pilha de páginas físicas livres e a tabela de refcounts CoW.

        @param total_paginas_usuario Quantidade de páginas físicas reservadas aos usuários (`0..N-1`).
        @param pagina_fallback Página física segura preenchida nas colunas não alocadas da `block_table`.
        @param torch Módulo torch.
        @param folga_crescimento_paginas Quantidade máxima de páginas extras reservadas oportunisticamente ao crescer
               um slot quando há páginas já livres no pool (padrão `0`; nunca expulsa slots ociosos pela folga).
        @return None
        @throws ValueError Se `total_paginas_usuario < 16` ou `folga_crescimento_paginas < 0`.
        @llmdoc Páginas maiores que `total_paginas_usuario - 1` ficam reservadas aos slots dummy de lote.
                `_refcount` rastreia quantos donos (slots ou quarentena D2H) apontam para cada página física:
                alocação normal inicia `refcount=1`, e somente páginas com `refcount == 0` voltam a `_livres`.
        """
        if total_paginas_usuario < 16:
            raise ValueError(f"Pool paginado QSA exige >= 16 páginas, recebido {total_paginas_usuario}")
        if int(folga_crescimento_paginas) < 0:
            raise ValueError(
                f"folga_crescimento_paginas deve ser >= 0, recebido {folga_crescimento_paginas}"
            )
        self.total_paginas = int(total_paginas_usuario)
        self.pagina_fallback = int(pagina_fallback)
        self.torch = torch
        self.folga_crescimento_paginas = int(folga_crescimento_paginas)
        self._livres: list[int] = list(range(self.total_paginas - 1, -1, -1))
        # Contagem de referências Copy-on-Write (`pag_fis -> refcount >= 1`).
        # Páginas ausentes possuem `refcount == 0`; páginas com `refcount > 0` nunca entram em `_livres`.
        self._refcount: dict[int, int] = {}
        self._paginas_compartilhadas: int = 0
        # Quarentena assíncrona de páginas QSA em voo D2H (Ciclo 6C): `(evento_d2h, [pags])`.
        # Impede reuso prematuro enquanto SDMA lê as páginas sem bloquear a stream principal de compute.
        self._paginas_em_voo_d2h: deque[tuple[Any, list[int]]] = deque()
        self._total_paginas_quarentena: int = 0
        self._total_quarentena_drenadas: int = 0
        self._total_quarentena_sync_forcado: int = 0

    @property
    def paginas_livres(self) -> int:
        """Quantidade atual de páginas físicas livres no pool QSA.

        @return Inteiro `>= 0`.
        @llmdoc Usado na telemetria de `/api/estado` e `cache_radix`.
        """
        return len(self._livres)

    @property
    def paginas_em_quarentena(self) -> int:
        """Quantidade atual de páginas físicas em quarentena aguardando conclusão de D2H Tier-2.

        @return Inteiro `>= 0`.
        @llmdoc Páginas em quarentena nunca são entregues a novos slots antes do evento DMA concluir.
        """
        return self._total_paginas_quarentena

    @property
    def paginas_compartilhadas_total(self) -> int:
        """Quantidade atual de páginas físicas QSA compartilhadas por dois ou mais donos (`refcount > 1`).

        @return Inteiro `>= 0`.
        @llmdoc Mantido em O(1) nas transições de `refcount` (`1 <-> 2`) e exposto em `_metricas_cache_radix`.
        """
        return self._paginas_compartilhadas

    @property
    def paginas_usadas(self) -> int:
        """Quantidade atual de páginas físicas indisponíveis (alocadas a slots ativos/LRU ou em quarentena D2H).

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
                    f"Invariante QSA violado: página física {p} fora do intervalo [0, {self.total_paginas})"
                )
            rc_ant = self._refcount.get(p, 0)
            if rc_ant != 0:
                raise RuntimeError(
                    f"Invariante QSA violado: página física {p} retirada de _livres já possuía refcount={rc_ant}"
                )
            self._refcount[p] = 1

    def _decrementar_refcount(self, pag_fis: int) -> bool:
        """Decrementa em 1 o `refcount` de `pag_fis` e informa se a página pode retornar a `_livres`.

        @param pag_fis Índice físico da página liberada por um slot ou pela quarentena D2H.
        @return `True` somente quando `refcount` atinge `0` (e `0 <= pag_fis < total_paginas`); `False` caso contrário.
        @llmdoc Garante que nenhuma página com `refcount > 0` nem página fora do pool (`pagina_fallback`) volte a `_livres`.
        """
        p = int(pag_fis)
        rc = self._refcount.get(p, 0)
        if rc == 0:
            if 0 <= p < self.total_paginas:
                raise RuntimeError(
                    f"Invariante QSA violado: liberação dupla / underflow de refcount da página física {p}"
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
                    f"Invariante QSA violado: liberação dupla / underflow de refcount da página física {p} "
                    f"(refcount={rc_atual}, decremento={qtd})"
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
        estado_dst: EstadoSlotMI300,
        paginas_src: list[int],
    ) -> None:
        """Compartilha `paginas_src` com `estado_dst` via Copy-on-Write (`refcount += 1`, 0 páginas alocadas).

        @param estado_dst Slot destino que receberá uma cópia independente da lista de páginas físicas.
        @param paginas_src Lista de páginas físicas já alocadas (`refcount >= 1`) do slot de origem.
        @return None
        @throws ValueError Se alguma página de `paginas_src` estiver fora do pool, com `refcount == 0`,
                           ou exceder a capacidade de `estado_dst.bt_cpu`.
        @throws RuntimeError Se a liberação das páginas antigas de `estado_dst` violar o invariante de
                             `refcount` (underflow ou compartilhamento sem dono distinto vivo em `paginas_src`).
        @llmdoc Valida 100% de `paginas_src` e das páginas antigas de `estado_dst` ANTES de qualquer
                mutação em `_refcount` ou `estado_dst` (operação atômica fail-loud).
                Atualiza `estado_dst.paginas`, `estado_dst.paginas_min_uso`, `estado_dst.bt_cpu` e `bt_versao`,
                permitindo Fork H2H `128k B=4` com 0 bytes copiados no prefixo compartilhado.
        """
        pags_copia = [int(p) for p in paginas_src]
        if estado_dst.bt_cpu is not None and len(pags_copia) > int(estado_dst.bt_cpu.shape[0]):
            raise ValueError(
                f"compartilhar_paginas_cow excede bt_cpu de estado_dst: "
                f"paginas={len(pags_copia)} > cap_bt={int(estado_dst.bt_cpu.shape[0])}"
            )
        for p in pags_copia:
            if p < 0 or p >= self.total_paginas:
                raise ValueError(
                    f"Página física {p} fora do intervalo válido [0, {self.total_paginas}) em compartilhar_paginas_cow"
                )
            if self._refcount.get(p, 0) <= 0:
                raise ValueError(
                    f"Página física {p} não alocada (refcount=0); impossível compartilhar via CoW"
                )
        # Valida atomicamente as páginas antigas de `estado_dst` ANTES de mutar qualquer `_refcount`:
        # além de proibir underflow, exige que toda página em `pags_copia` permaneça viva (`rc_apos >= 1`)
        # após liberar `estado_dst.paginas` (detectando corrupção em que `estado_dst` lista página da origem
        # com `refcount == 1`).
        if estado_dst.paginas:
            demanda_dst = self._validar_decremento_refcount_lote(estado_dst.paginas)
            for p in pags_copia:
                dec_dst = demanda_dst.get(p, 0)
                if dec_dst > 0 and self._refcount.get(p, 0) - dec_dst < 1:
                    raise RuntimeError(
                        f"Invariante QSA violado em compartilhar_paginas_cow: página física {p} "
                        f"consta em origem e destino com refcount insuficiente "
                        f"(refcount={self._refcount.get(p, 0)}, decremento_dst={dec_dst})"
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
        if estado_dst.bt_cpu is not None:
            estado_dst.bt_cpu.fill_(self.pagina_fallback)
            if pags_copia:
                estado_dst.bt_cpu[: len(pags_copia)].copy_(
                    self.torch.tensor(pags_copia, dtype=self.torch.int32)
                )
        estado_dst.bt_versao += 1
        estado_dst.bt_versao_prefixo += 1

    def drenar_quarentena(self, *, forcar_sync: bool = False, paginas_min: int = 0) -> int:
        """Drena da quarentena D2H as páginas cujos eventos já concluíram (não-bloqueante por padrão).

        @param forcar_sync Se `True` (fail-safe sob pressão de pool ou encerramento), sincroniza os eventos
                           mais antigos da fila até liberar ao menos `paginas_min` páginas livres (ou esvaziar).
        @param paginas_min Meta mínima de `len(self._livres)` desejada quando `forcar_sync=True` (`0` = esvaziar).
        @return Quantidade de páginas efetivamente devolvidas a `self._livres`.
        @llmdoc Caminho quente (`forcar_sync=False`) usa exclusivamente `ev.query()` sem jamais bloquear a CPU
                nem a stream principal; sob pressão extrema (`forcar_sync=True`), faz `ev.synchronize()` na
                quantidade mínima de lotes em voo para garantir zero deadlock e zero falso OOM.
                Respeita `refcount` CoW: páginas ainda referenciadas por outro slot têm seu refcount decrementado
                sem retornar a `_livres` até o último dono liberá-las.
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
                    self._total_quarentena_drenadas += len(devolvidas)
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
                self._total_quarentena_drenadas += len(devolvidas)
                self._total_quarentena_sync_forcado += 1
                liberadas += len(devolvidas)
        return liberadas

    def liberar_paginas_slot(self, estado: EstadoSlotMI300, *, evento_d2h: Any | None = None) -> None:
        """Libera a referência de `estado` sobre suas páginas físicas, devolvendo ao pool somente as de `refcount == 0`.

        @param estado Slot cujo mapeamento de páginas será esvaziado.
        @param evento_d2h Evento CUDA/ROCm opcional que sinaliza conclusão do D2H Tier-2 lendo `estado.paginas`.
                          Quando informado e ainda não concluído (`query() == False`), transfere a referência das
                          páginas à quarentena `_paginas_em_voo_d2h` (mantendo o `refcount` vivo enquanto o DMA lê).
        @return None
        @llmdoc Invalida `estado.paginas_gpu`, reenche `bt_cpu` com `pagina_fallback` e incrementa `bt_versao`.
                Com CoW, manter o `refcount` vivo na quarentena D2H garante também que nenhum outro slot que
                compartilhe a mesma página sobrescreva os dados sem isolar via `isolar_pagina_cow` antes do DMA acabar.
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
        if estado.bt_cpu is not None:
            estado.bt_cpu.fill_(self.pagina_fallback)
        estado.bt_versao += 1
        estado.bt_versao_prefixo += 1

    def liberar_paginas_slot_com_evento(self, estado: EstadoSlotMI300, evento_d2h: Any | None) -> None:
        """Wrapper explícito de quarentena D2H para liberação assíncrona das páginas de `estado` (Ciclo 6C).

        @param estado Slot cujo mapeamento de páginas será esvaziado.
        @param evento_d2h Evento de conclusão do D2H Tier-2 (ou `None` para devolução imediata).
        @return None
        @llmdoc Mantém compatibilidade com mocks simples de `_alocador_qsa` que implementam apenas `liberar_paginas_slot(st)`.
        """
        self.liberar_paginas_slot(estado, evento_d2h=evento_d2h)

    def encolher_paginas_slot(self, estado: EstadoSlotMI300, manter_paginas: int) -> None:
        """Libera a referência das páginas excedentes além de `manter_paginas`, preservando o prefixo intacto.

        @param estado Slot cujo mapeamento de páginas será truncado.
        @param manter_paginas Quantidade de páginas iniciais a preservar (`>= 0`).
        @return None
        @llmdoc Usado ao abortar um prefill com prefixo reaproveitado intacto ou recuperar folga oportunista:
                decrementa `refcount` das excedentes e só devolve a `_livres` aquelas que atingirem `refcount == 0`.
        """
        manter = max(0, int(manter_paginas))
        atuais = len(estado.paginas)
        if estado.paginas_min_uso > manter:
            estado.paginas_min_uso = manter
        if atuais <= manter:
            return
        excedentes = estado.paginas[manter:]
        devolvidas = self._decrementar_refcount_lote(excedentes)
        del estado.paginas[manter:]
        if devolvidas:
            self._livres.extend(reversed(devolvidas))
        estado.paginas_gpu = None
        if estado.bt_cpu is not None:
            estado.bt_cpu[manter:atuais].fill_(self.pagina_fallback)
        estado.bt_versao += 1
        estado.bt_versao_prefixo += 1

    def evictar_lru(
        self,
        faltam: int,
        estado_protegido: EstadoSlotMI300,
        todos_slots: list[EstadoSlotMI300],
        resetar_cb: Any,
    ) -> int:
        """Expulsa slots ociosos em ordem LRU até que `len(self._livres) >= faltam` ou acabem os ociosos.

        @param faltam Quantidade mínima de páginas livres desejada no pool.
        @param estado_protegido Slot que originou a alocação e nunca pode ser expulso.
        @param todos_slots Lista completa de slots de usuário do motor.
        @param resetar_cb Callback `resetar_cb(slot_vitima)` que limpa o slot ocioso e libera suas páginas.
        @return Quantidade líquida de páginas livres recuperadas durante a rodada de evicção.
        @llmdoc Nunca expulsa slots marcados com `ocupado=True` (incluindo `st_src` protegido durante Fork H2H).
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
        estado_protegido: EstadoSlotMI300,
        todos_slots: list[EstadoSlotMI300],
        resetar_cb: Any,
    ) -> bool:
        """Garante ao menos `faltam` páginas livres recuperando folga, drenando quarentena e evictando LRU.

        @param faltam Quantidade mínima de páginas livres obrigatórias.
        @param estado_protegido Slot protegido que não pode ser encolhido nem expulso.
        @param todos_slots Lista de todos os slots de usuário.
        @param resetar_cb Callback de reset/evicção de slot ocioso.
        @return `True` se houve recuperação de folga oportunista de outro slot (suprime nova folga neste passo).
        @throws RuntimeError Se nem após drenar quarentena e expulsar todos os ociosos houver `faltam` páginas livres.
        @llmdoc Reutilizado por `garantir_paginas` e `isolar_pagina_cow` mantendo a mesma política de prioridade:
                1) quarentena concluída (não-bloqueante); 2) folga ociosa de outros slots; 3) quarentena sync;
                4) evicção LRU de ociosos (`ocupado=False`); 5) fail-loud explícito.
        """
        meta = int(faltam)
        if self._paginas_em_voo_d2h:
            self.drenar_quarentena(forcar_sync=False)
        houve_devolucao_folga = False
        if len(self._livres) < meta:
            for st in todos_slots:
                if st is estado_protegido or not st.paginas:
                    continue
                pags_cache_st = (len(st.tokens_em_cache) + PAGINA_QSA - 1) // PAGINA_QSA
                manter_st = max(int(st.paginas_min_uso), pags_cache_st)
                if len(st.paginas) > manter_st:
                    self.encolher_paginas_slot(st, manter_st)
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
                f"Pool paginado QSA HBM3 esgotado: faltam {meta} páginas ({meta * PAGINA_QSA} tokens), "
                f"livres={len(self._livres)}/{self.total_paginas} (quarentena={self._total_paginas_quarentena}, "
                f"compartilhadas={self._paginas_compartilhadas})"
            )
        return houve_devolucao_folga

    def isolar_pagina_cow(
        self,
        estado: EstadoSlotMI300,
        idx_pag_logico: int,
        tensores_kv: Sequence[Any] | Mapping[Any, Any],
        slots_todos: list[EstadoSlotMI300],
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
                (481 KiB totais nas 12 camadas QSA + draft) com `t[p_nova].copy_(t[p_ant], non_blocking=True)`,
                decrementa `refcount[p_ant]`, atualiza `estado.paginas[idx]`, `estado.bt_cpu[idx]`,
                invalida `estado.paginas_gpu` e incrementa `estado.bt_versao`. Em caso de falha na cópia,
                devolve `p_nova` ao pool sem vazar páginas nem corromper `estado`.
        """
        idx = int(idx_pag_logico)
        if idx < 0 or idx >= len(estado.paginas):
            raise IndexError(
                f"idx_pag_logico={idx} fora do intervalo [0, {len(estado.paginas)}) no slot {estado.slot_id}"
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
                    tensor_kv[p_nova].copy_(tensor_kv[p_ant], non_blocking=True)
        except Exception:
            if self._decrementar_refcount(p_nova):
                self._livres.append(p_nova)
            raise

        if self._decrementar_refcount(p_ant):
            self._livres.append(p_ant)
        estado.paginas[idx] = p_nova
        if estado.bt_cpu is not None and idx < int(estado.bt_cpu.shape[0]):
            estado.bt_cpu[idx] = p_nova
        estado.paginas_gpu = None
        estado.bt_versao += 1
        estado.bt_versao_prefixo += 1
        return p_nova

    def garantir_paginas(
        self,
        estado: EstadoSlotMI300,
        tokens_necessarios: int,
        todos_slots: list[EstadoSlotMI300],
        resetar_cb: Any,
        *,
        pos_escrita_inicio: int | None = None,
        tensores_kv: Sequence[Any] | Mapping[Any, Any] | None = None,
    ) -> None:
        """Assegura que `estado` possua páginas físicas suficientes para `tokens_necessarios` e isoladas para escrita.

        @param estado Slot ativo que precisa crescer ou receber escritas KV.
        @param tokens_necessarios Quantidade total de tokens (posição + janela T=4/T=8).
        @param todos_slots Lista de todos os slots de usuário (para expulsão LRU de ociosos, se necessário).
        @param resetar_cb Callback `resetar_cb(slot_vitima)` chamado antes de devolver páginas de um slot ocioso.
        @param pos_escrita_inicio Menor posição lógica de token que será escrita (ex.: `inicio_pos - 1` na fronteira
                                  draft KV ou `inicio_pos` em continuação/decode). Quando informado junto com
                                  `tensores_kv`, isola via CoW qualquer página existente em `[pos // 16, pags_alvo)`
                                  com `refcount > 1` antes de qualquer escrita.
        @param tensores_kv Coleção opcional de tensores KV usada no isolamento CoW quando `pos_escrita_inicio` é dado.
        @return None
        @throws RuntimeError Se nem expulsando todos os slots ociosos houver páginas livres suficientes.
        @llmdoc Nunca expulsa slots marcados como `ocupado=True`; falha explicitamente (fail-loud) se a soma
                dos contextos ativos exceder o teto físico do pool QSA.
        """
        pags_alvo = (int(tokens_necessarios) + PAGINA_QSA - 1) // PAGINA_QSA
        if pags_alvo > estado.paginas_min_uso:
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
        houve_devolucao_folga = self._preparar_paginas_livres(faltam, estado, todos_slots, resetar_cb)
        # Reserva oportunista de folga sobre páginas já livres (sem expulsar slots ociosos, sem ping-pong sob pressão
        # e sem estourar `bt_cpu`).
        folga_ef = 0
        if self.folga_crescimento_paginas > 0 and not houve_devolucao_folga:
            sobra_livres = len(self._livres) - faltam
            if sobra_livres > 0:
                folga_ef = min(self.folga_crescimento_paginas, sobra_livres)
                if estado.bt_cpu is not None:
                    cap_bt = int(estado.bt_cpu.shape[0])
                    folga_ef = min(folga_ef, max(0, cap_bt - pags_alvo))
        qtd_alocar = faltam + folga_ef
        pags_fim = atuais + qtd_alocar
        novas = [self._livres.pop() for _ in range(qtd_alocar)]
        self._registrar_alocacao_paginas(novas)
        estado.paginas.extend(novas)
        if estado.bt_cpu is not None:
            estado.bt_cpu[atuais:pags_fim].copy_(self.torch.tensor(novas, dtype=self.torch.int32))
        estado.paginas_gpu = None
        estado.bt_versao += 1

    def obter_paginas_gpu(self, estado: EstadoSlotMI300) -> Any:
        """Retorna tensor GPU `torch.int64` `[len(estado.paginas)]` com os IDs físicos do slot (com cache).

        @param estado Slot ativo.
        @return Tensor `torch.int64` em `cuda:0`.
        @llmdoc Usado pelo prefill matricial paginado (`prefill_mi300.py`); reconstruído só quando o slot cresce.
        """
        if estado.paginas_gpu is None:
            estado.paginas_gpu = self.torch.tensor(estado.paginas, dtype=self.torch.int64, device="cuda:0")
        return estado.paginas_gpu


@dataclass
class ContextoLoteMI300:
    """Agrupa captura, buffers de controle/saída e host pinned para um bucket de lote `B in (1, 2, 4, 8)`.

    @llmdoc Cada bucket compartilha 100% dos pesos e estados persistentes (`pesos_gpu` e `estados_gpu`) e
            mantém apenas seus controles, intermediários, saídas e cache de `block_tables` por faixa `0..B-1`.
    """

    B: int
    M: int
    T: int
    captura: Any
    recibo_cadeia: dict[str, Any]
    buffers_lote: dict[str, Any]
    ctl_target_ids: Any
    ctl_ple_ids: Any
    ctl_ple_slot_in: Any
    ctl_ple_slot_out: Any
    ctl_ple_num_acc: Any
    ctl_qsa_bt: Any
    ctl_qsa_slot: Any
    ctl_qsa_lpos: Any
    ctl_qsa_cslot: Any
    ctl_qsa_seqlen: Any
    ctl_qsa_pos: Any
    ctl_gdn_wp: Any
    ctl_gdn_slot_idx: Any
    ctl_gdn_conv_in: Any
    ctl_gdn_conv_out: Any
    ctl_gdn_conv_acc: Any
    buf_logits: Any
    buf_mixed_final: Any
    buf_hyper_final: Any
    buf_mtp_tokens: Any
    buf_mtp_num_bonus: Any
    buf_mtp_drafts: Any
    h_target_ids: Any
    h_ple_ids: Any
    h_ple_slot: Any
    h_ple_acc: Any
    h_qsa_slot: Any
    h_qsa_lpos: Any
    h_qsa_cslot: Any
    h_qsa_pos: Any
    h_qsa_seqlen: Any
    h_gdn_slot: Any
    h_gdn_acc: Any
    h_gdn_wp: Any
    h_out_num_bonus: Any
    h_out_tokens: Any
    h_out_drafts: Any
    np_target_ids: np.ndarray
    np_ple_ids: np.ndarray
    np_ple_slot: np.ndarray
    np_ple_acc: np.ndarray
    np_qsa_slot: np.ndarray
    np_qsa_lpos: np.ndarray
    np_qsa_cslot: np.ndarray
    np_qsa_pos: np.ndarray
    np_qsa_seqlen: np.ndarray
    np_gdn_slot: np.ndarray
    np_gdn_acc: np.ndarray
    np_gdn_wp: np.ndarray
    np_out_num_bonus: np.ndarray
    np_out_tokens: np.ndarray
    np_out_drafts: np.ndarray | None
    bt_cache_faixas: list[tuple[int, int]]


class _DecodificadorIncremental:
    """Decodificador de texto O(1) por token que preserva espaçamento BPE, UTF-8 multibyte e sequências de parada.

    @llmdoc Mantém janela deslizante curta (`<= 24` tokens) para evitar re-decodificar toda a saída em O(n²)
            a cada token gerado (`A20`), preservando rigorosamente `stop` sequences multi-token e `\ufffd`.
    """

    def __init__(self, tokenizador: Any, sequencias_parada: list[str]) -> None:
        """Inicializa o decodificador incremental com a lista de sequências de parada.

        @param tokenizador Tokenizador HuggingFace compatível com `.decode(ids, skip_special_tokens=False)`.
        @param sequencias_parada Lista de strings de parada não vazias.
        @return None
        @llmdoc Retém cauda suficiente para detectar qualquer `seq` em `sequencias_parada` sem fatiar ao meio.
        """
        self._tok = tokenizador
        self._parar = list(sequencias_parada)
        self._max_parada = max((len(s) for s in self._parar), default=0)
        self._janela_ids: list[int] = []
        self._emitido_janela: str = ""
        self._pendente_parada: str = ""
        self._tokens_pendentes_emissao: int = 0
        self._ultimos_tokens_emitidos: int = 0

    @property
    def ultimos_tokens_emitidos(self) -> int:
        """Retorna a quantidade de tokens contabilizados na última chamada de emissão/finalização.

        @return Inteiro `>= 0` (0 quando os tokens ficaram retidos em `\ufffd` ou buffer de parada).
        @llmdoc Exposição pública somente-leitura sobre `_ultimos_tokens_emitidos`, compartilhada por
                `MotorStandaloneMI300` e `MotorQwen4MI300` sem duplicação de estado interno.
        """
        return self._ultimos_tokens_emitidos

    def adicionar_token(self, tid: int) -> tuple[str, bool]:
        """Consome um token recém-gerado e devolve `(delta_seguro, parou_por_sequencia)`.

        @param tid ID inteiro do token gerado.
        @return Tupla `(delta_emitir, parou)` onde `parou=True` indica casamento de `sequencias_parada`.
        @llmdoc Executa `decode` apenas sobre a janela curta (`<= 24` tokens), mantendo custo O(1) por token
                e contabilizando `_tokens_pendentes_emissao` de forma coerente com `adicionar_lote_sem_parada`.
        """
        self._janela_ids.append(int(tid))
        texto_jan = self._tok.decode(self._janela_ids, skip_special_tokens=False)
        if texto_jan.endswith("\ufffd") or len(texto_jan) <= len(self._emitido_janela):
            self._tokens_pendentes_emissao += 1
            self._ultimos_tokens_emitidos = 0
            return "", False

        novo_bruto = texto_jan[len(self._emitido_janela) :]
        self._emitido_janela = texto_jan

        # Desliza a janela mantendo 4 tokens de âncora BPE para o custo permanecer O(1).
        if len(self._janela_ids) >= 20:
            ancora = self._janela_ids[-4:]
            self._janela_ids = ancora
            self._emitido_janela = self._tok.decode(ancora, skip_special_tokens=False)

        if not self._parar:
            self._ultimos_tokens_emitidos = self._tokens_pendentes_emissao + 1
            self._tokens_pendentes_emissao = 0
            return novo_bruto, False

        combinado = self._pendente_parada + novo_bruto
        menor_idx = -1
        for seq in self._parar:
            idx = combinado.find(seq)
            if idx >= 0 and (menor_idx < 0 or idx < menor_idx):
                menor_idx = idx
        if menor_idx >= 0:
            delta_final = combinado[:menor_idx]
            self._pendente_parada = ""
            self._ultimos_tokens_emitidos = self._tokens_pendentes_emissao + 1
            self._tokens_pendentes_emissao = 0
            return delta_final, True

        reter = max(0, self._max_parada - 1)
        if reter > 0 and len(combinado) > reter:
            emitir = combinado[:-reter]
            self._pendente_parada = combinado[-reter:]
            self._ultimos_tokens_emitidos = self._tokens_pendentes_emissao + 1
            self._tokens_pendentes_emissao = 0
            return emitir, False
        if reter == 0:
            self._pendente_parada = ""
            self._ultimos_tokens_emitidos = self._tokens_pendentes_emissao + 1
            self._tokens_pendentes_emissao = 0
            return combinado, False
        self._pendente_parada = combinado
        self._tokens_pendentes_emissao += 1
        self._ultimos_tokens_emitidos = 0
        return "", False

    def adicionar_lote_sem_parada(self, tids: list[int]) -> tuple[str, int]:
        """Fast-path em lote sem `sequencias_parada`: decodifica todos os tokens em 1 única chamada `decode`.

        @param tids Lista de IDs inteiros gerados no passo atual (sem EOS e respeitando `max_tokens`).
        @return Tupla `(delta_emitir, tokens_emitidos)` com soma exata de tokens (agregando eventuais
                tokens retidos por caractere UTF-8 incompleto `\ufffd` em `adicionar_token` ou lote anterior).
        @throws ValueError Se o decodificador foi configurado com `sequencias_parada` não vazia.
        @llmdoc Elimina 3 de 4 chamadas `tokenizer.decode` em `T=4` (e até 7 de 8 em `T=8`), mantendo
                invariante de janela deslizante O(1) e compatibilidade total ao misturar `adicionar_token` e lote.
        """
        if self._parar:
            raise ValueError("adicionar_lote_sem_parada não pode ser usado com sequencias_parada ativa")
        if not tids:
            self._ultimos_tokens_emitidos = 0
            return "", 0

        self._janela_ids.extend(int(tk) for tk in tids)
        n_lote = len(tids)
        texto_jan = self._tok.decode(self._janela_ids, skip_special_tokens=False)
        if texto_jan.endswith("\ufffd") or len(texto_jan) <= len(self._emitido_janela):
            self._tokens_pendentes_emissao += n_lote
            self._ultimos_tokens_emitidos = 0
            return "", 0

        novo_bruto = texto_jan[len(self._emitido_janela) :]
        self._emitido_janela = texto_jan

        if len(self._janela_ids) >= 20:
            ancora = self._janela_ids[-4:]
            self._janela_ids = ancora
            self._emitido_janela = self._tok.decode(ancora, skip_special_tokens=False)

        tot_emit = self._tokens_pendentes_emissao + n_lote
        self._tokens_pendentes_emissao = 0
        self._ultimos_tokens_emitidos = tot_emit
        return novo_bruto, tot_emit

    def finalizar(self) -> str:
        """Descarrega eventual texto pendente na janela UTF-8 ou no buffer de parada ao término normal.

        @return Texto residual não emitido.
        @llmdoc Chamado somente quando a geração terminou por EOS ou `max_tokens` (nunca por `parada`).
        """
        partes: list[str] = []
        if self._janela_ids:
            texto_jan = self._tok.decode(self._janela_ids, skip_special_tokens=False)
            if len(texto_jan) > len(self._emitido_janela):
                partes.append(texto_jan[len(self._emitido_janela) :])
                self._emitido_janela = texto_jan
        if self._pendente_parada:
            partes.append(self._pendente_parada)
            self._pendente_parada = ""
        return "".join(partes)

    def finalizar_com_tokens(self) -> tuple[str, int]:
        """Descarrega texto residual e retorna também a contagem exata de tokens ainda não contabilizados.

        @return Tupla `(resto_texto, tokens_pendentes)` preservando `tokens_pendentes > 0` mesmo quando `resto_texto == ""`.
        @llmdoc Garante que a soma de `ev["tokens"]` nos eventos internos `texto` do motor iguale exatamente
                `len(gerados)` (consumidores HTTP/SSE que filtram `delta == ""` não contabilizam deltas vazios e usam
                o total agregado do evento `fim`).
        """
        resto = self.finalizar()
        toks_pend = self._tokens_pendentes_emissao
        self._tokens_pendentes_emissao = 0
        self._ultimos_tokens_emitidos = toks_pend
        return resto, toks_pend


@dataclass
class _TrabalhoDecodificacao:
    """Estado de uma requisição em curso dentro do escalonador contínuo de lotes da GPU.

    @llmdoc Criado pela thread de conexão IPC e conduzido exclusivamente pela thread do escalonador GPU,
            comunicando eventos de saída em tempo real via `fila_saida` (sem lock contention).
    """

    id_req: str
    prompt_ids: list[int]
    max_tokens: int
    temperatura: float
    top_p: float
    parar: list[str]
    parar_em_eos: bool
    resetar_sempre: bool
    fila_saida: queue.Queue[dict[str, Any] | None] = field(default_factory=queue.Queue)
    cancelado: threading.Event = field(default_factory=threading.Event)
    estado: EstadoSlotMI300 | None = None
    reaproveitados: int = 0
    t_inicio: float = 0.0
    t_primeiro: float = 0.0
    tok_atual: int = 0
    drafts: list[int] = field(default_factory=list)
    pos_atual: int = 0
    gerados: list[int] = field(default_factory=list)
    passos_mtp: int = 0
    tokens_mtp: int = 0
    soma_lote_exec: int = 0
    decod: _DecodificadorIncremental | None = None
    motivo_fim: str = "max_tokens"
    conversa_uid: str = ""
    buf_lookup_compartilhado: list[int] = field(default_factory=list)
    sobreposicao_lookup_comp: int = 0
    permitir_t8: bool = True
    passos_lookup_t8: int = 0
    tokens_lookup_t8: int = 0
    digest_midia: bytes = b""
    pos_mrope_3d: np.ndarray | None = None
    mrope_delta: int = 0
    midias_imagens: tuple[Any, ...] = ()
    midias_videos: tuple[Any, ...] = ()
    faixas_midias: tuple[tuple[int, int, bytes], ...] = ()
    _encerrado: bool = False
    _sentinel_emitido: bool = False
    top_k: int = 0
    min_p: float = 0.0
    presence_penalty: float = 0.0
    tokens_gerados_unicos: set[int] = field(default_factory=set)
    dflash2_bloco_ids: list[int] = field(default_factory=list)
    dflash2_cand_ids: Any = None
    dflash2_q_probs: Any = None
    passos_dflash2: int = 0
    tokens_dflash2: int = 0


@dataclass
class _RastreioPrefillPuroMI300:
    """Rastreia por chunk a fronteira canônica `pos_prefill_puro` e a grade determinística (`c16384`, `c4096`, `c4096_c16384`).

    @llmdoc Garante paridade numérica exata (0-ULP) na deduplicação cross-slot de blocos KV do Tier 2 RAM:
            - `c16384`: chunks completos de `16.384` desde `pos=0` (`TAG_CAMINHO_DEDUP_PREFILL_FLASH`);
            - `c4096`: chunks completos de `4.096` desde `pos=0` sob A6 preemptivo (`TAG_CAMINHO_DEDUP_PREFILL_FLASH_C4096`);
            - `c4096_c16384`: 4 chunks de `4.096` no 1º bloco de 16k (fronteiras precoces `4k/8k/12k`) seguidos de
              chunks completos de `16.384` a partir de `pos=16384` (`TAG_CAMINHO_DEDUP_PREFILL_FLASH_C4096_C16384`).
            Qualquer transição fora dessas 3 grades canônicas (ex.: `16384 -> 4096` no meio do prefill ou cauda curta)
            trava `ativo = False`, impedindo mismatch ULP entre caminhos numéricos distintos.
    """

    ativo: bool = False
    pos_atual: int = 0
    pos1_previsto: int = -1
    pos_se_pos1: int = 0
    modo_grade: str = ""
    modo_grade_se_pos1: str = ""


def _tag_por_modo_grade_prefill_flash(modo_grade: str) -> str:
    """Converte o modo de grade rastreado (`c16384` | `c4096` | `c4096_c16384`) na tag de dedup Tier 2 correspondente.

    @param modo_grade Identificador interno da grade canônica do rastreio.
    @return String `tag_caminho_dedup` correspondente ou `""` quando indefinido.
    @llmdoc Mantém `TAG_CAMINHO_DEDUP_PREFILL_FLASH` inalterada para a grade `c16384` legada e isola
            as grades `c4096` e `c4096_c16384` em namespaces distintos para impedir mistura ULP.
    """
    if modo_grade == "c16384":
        return TAG_CAMINHO_DEDUP_PREFILL_FLASH
    if modo_grade == "c4096":
        return TAG_CAMINHO_DEDUP_PREFILL_FLASH_C4096
    if modo_grade == "c4096_c16384":
        return TAG_CAMINHO_DEDUP_PREFILL_FLASH_C4096_C16384
    return ""


def _modo_grade_por_tag_prefill_flash(tag: str, pos_prefill_puro: int) -> str:
    """Resolve o modo de grade canônica a partir de `tag_prefill_puro` e `pos_prefill_puro`.

    @param tag Tag de caminho dedup salva no slot/checkpoint/Tier 2 (pode estar vazia em estado legado).
    @param pos_prefill_puro Comprimento do prefixo puro já registrado no estado.
    @return Modo de grade (`"c16384"`, `"c4096"`, `"c4096_c16384"` ou `""`).
    @llmdoc Compatível com estados/testes que preenchem `pos_prefill_puro` sem `tag_prefill_puro`:
            quando `tag == ""` e `pos_prefill_puro > 0` múltiplo de `16384`, assume `"c16384"`.
    """
    if tag == TAG_CAMINHO_DEDUP_PREFILL_FLASH:
        return "c16384"
    if tag == TAG_CAMINHO_DEDUP_PREFILL_FLASH_C4096:
        return "c4096"
    if tag == TAG_CAMINHO_DEDUP_PREFILL_FLASH_C4096_C16384:
        return "c4096_c16384"
    if not tag and pos_prefill_puro > 0 and pos_prefill_puro % CHUNK_PREFILL_FLASH_PADRAO == 0:
        return "c16384"
    return ""


def _avancar_modo_grade_prefill_puro(modo_atual: str, pos0: int, pos1: int) -> tuple[bool, str]:
    """Valida e calcula a transição determinística da grade canônica para um chunk `[pos0, pos1)`.

    @param modo_atual Grade atual do rastreio (`""`, `"c16384"`, `"c4096"` ou `"c4096_c16384"`).
    @param pos0 Posição inicial do chunk executado.
    @param pos1 Posição final do chunk executado.
    @return Tupla `(avanca, novo_modo_grade)`. Quando `avanca` é `False`, o rastreio deve travar `ativo = False`.
    @llmdoc Garante que todo bloco KV compartilhado respeite exatamente a unidade de dedup
            (`BLOCO_PAGINAS_KV_TIER2_PADRAO * PAGINA_QSA = 1024`) e a sequência determinística de chunks.
    """
    delta = int(pos1) - int(pos0)
    unidade_dedup = BLOCO_PAGINAS_KV_TIER2_PADRAO * PAGINA_QSA
    if delta <= 0 or delta % unidade_dedup != 0:
        return False, modo_atual
    c16k = CHUNK_PREFILL_FLASH_PADRAO
    c4k = CHUNK_PREFILL_PREEMPTIVO_FLASH_PADRAO
    if not modo_atual:
        if pos0 == 0 and delta == c16k:
            return True, "c16384"
        if pos0 == 0 and delta == c4k:
            return True, "c4096"
        return False, modo_atual
    if modo_atual == "c16384":
        if pos0 % c16k == 0 and delta == c16k:
            return True, "c16384"
        return False, modo_atual
    if modo_atual == "c4096":
        if pos0 % c4k == 0 and delta == c4k:
            return True, "c4096"
        if pos0 == c16k and delta == c16k:
            return True, "c4096_c16384"
        return False, modo_atual
    if modo_atual == "c4096_c16384":
        if pos0 >= c16k and pos0 % c16k == 0 and delta == c16k:
            return True, "c4096_c16384"
        return False, modo_atual
    return False, modo_atual


@dataclass
class _PrefillEmCursoMI300:
    """Estado intermediário de um prefill chunked preemptivo no escalonador contínuo da MI300X.

    @llmdoc Mantém o contexto `ContextoPrefillMatricial`, o slot ocupado, o trabalho em admissão, o estado dos
            checkpoints (`ckpt_prompt` e multi-checkpoints `4k/8k/16k+`), o modo preemptivo adaptativo A6 e o
            rastreio por chunk de `pos_prefill_puro`, permitindo intercalar passos de decode dos trabalhos em
            `ativos` entre chunks sem bloquear clientes em geração concorrente.
    """

    trab: _TrabalhoDecodificacao
    estado: EstadoSlotMI300
    reaproveitados: int
    ctx_prefill: ContextoPrefillMatricial
    pos_ckpt_alvo: int | None = None
    ckpt_salvo_flag: list[bool] = field(default_factory=lambda: [False])
    ckpt_extra_salvo_flag: list[bool] = field(default_factory=lambda: [False])
    dflash2_taps_prefill: Any = None
    dflash2_pos_jan_ini: int = 0
    dflash2_pos_kv_ini: int = 0
    dflash2_pos_base_novo: int = 0
    chunk_tamanho_ocioso: int = CHUNK_PREFILL_FLASH_PADRAO
    modo_preemptivo: bool = False
    rastreio_puro: _RastreioPrefillPuroMI300 | None = None
    prefill_puro_ativo: bool = False
    pos_prefill_puro_atual: int = 0


def _validar_parametros_amostragem(
    max_tokens: Any,
    temperatura: Any,
    top_p: Any,
) -> tuple[int, float, float]:
    """Valida parâmetros de geração/amostragem antes de admitir uma requisição na fila ou GPU.

    @param max_tokens Máximo de tokens novos (inteiro `>= 0`, não-booleano).
    @param temperatura Temperatura de amostragem (número finito `>= 0.0`).
    @param top_p Nucleus sampling (número finito em `[0.0, 1.0]`).
    @return Tupla sanitizada `(max_tokens_int, temperatura_float, top_p_float)`.
    @throws ValueError Se qualquer parâmetro for `NaN`, `Inf`, negativo, fora de faixa ou de tipo inválido.
    @llmdoc Rejeita entradas inválidas apenas para a requisição corrente sem jamais envenenar o lote ou HIP (A14).
    """
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, (int, np.integer)):
        raise ValueError(f"max_tokens deve ser inteiro >= 0, recebido {max_tokens!r}")
    max_tok_i = int(max_tokens)
    if max_tok_i < 0:
        raise ValueError(f"max_tokens deve ser >= 0, recebido {max_tok_i}")

    if isinstance(temperatura, bool) or not isinstance(temperatura, (int, float, np.number)):
        raise ValueError(f"temperatura deve ser número finito >= 0.0, recebido {temperatura!r}")
    temp_f = float(temperatura)
    if not math.isfinite(temp_f) or temp_f < 0.0:
        raise ValueError(f"temperatura deve ser finita e >= 0.0, recebido {temperatura!r}")

    if isinstance(top_p, bool) or not isinstance(top_p, (int, float, np.number)):
        raise ValueError(f"top_p deve ser número finito em [0.0, 1.0], recebido {top_p!r}")
    top_p_f = float(top_p)
    if not math.isfinite(top_p_f) or top_p_f < 0.0 or top_p_f > 1.0:
        raise ValueError(f"top_p deve ser finito em [0.0, 1.0], recebido {top_p!r}")

    return max_tok_i, temp_f, top_p_f


def _validar_filtros_extras_amostragem(
    top_k: Any = 0,
    min_p: Any = 0.0,
    *,
    vocab: int = VOCAB_QWEN38,
) -> tuple[int, float]:
    """Valida e normaliza filtros opcionais `top_k` e `min_p` de amostragem antes de admitir uma requisição na GPU.

    @param top_k Limite inteiro `>= 0` de tokens mais prováveis (`0` ou `>= vocab` = desabilitado; não-booleano).
    @param min_p Piso relativo finito em `[0.0, 1.0)` em relação ao pico de probabilidade (`0.0` = desabilitado).
    @param vocab Tamanho do vocabulário usado para normalizar `top_k >= vocab` para `0` (evitando wrap 32-bit).
    @return Tupla sanitizada `(top_k_int, min_p_float)`.
    @throws ValueError Se `top_k` ou `min_p` forem de tipo inválido, não finitos ou fora da faixa.
    @llmdoc Complementa `_validar_parametros_amostragem` sem quebrar a assinatura de 3 retornos já testada;
            normaliza `top_k >= vocab` para `0` igualando Mega-Grafo GPU (`u32`) e fallback PyTorch (A12).
    """
    if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)):
        raise ValueError(f"top_k deve ser inteiro >= 0, recebido {top_k!r}")
    top_k_i = int(top_k)
    if top_k_i < 0:
        raise ValueError(f"top_k deve ser >= 0, recebido {top_k_i}")
    top_k_ef = 0 if (top_k_i <= 0 or (vocab > 0 and top_k_i >= vocab)) else min(top_k_i, 0x7FFFFFFF)

    if isinstance(min_p, bool) or not isinstance(min_p, (int, float, np.number)):
        raise ValueError(f"min_p deve ser número finito em [0.0, 1.0), recebido {min_p!r}")
    min_p_f = float(min_p)
    if not math.isfinite(min_p_f) or min_p_f < 0.0 or min_p_f >= 1.0:
        raise ValueError(f"min_p deve ser finito em [0.0, 1.0), recebido {min_p!r}")

    return top_k_ef, min_p_f


def _validar_presence_penalty_flash(presence_penalty: Any = 0.0) -> float:
    """Valida e normaliza `presence_penalty` como número finito em `[-2.0, 2.0]`.

    @param presence_penalty Penalidade aditiva aplicada uma única vez por token já gerado na requisição.
    @return Float finito em `[-2.0, 2.0]` (com `-0.0` normalizado para `0.0`).
    @throws ValueError Se booleano, não numérico, overflow, não finito ou fora de `[-2.0, 2.0]`.
    @llmdoc Paridade exata com `qwen4_engine._validar_presence_penalty` e contrato HTTP OpenAI/Anthropic.
    """
    if isinstance(presence_penalty, bool) or not isinstance(presence_penalty, (int, float, np.number)):
        raise ValueError(f"presence_penalty deve ser número finito em [-2.0, 2.0], recebido {presence_penalty!r}")
    try:
        pp_f = float(presence_penalty)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"presence_penalty inválido: {presence_penalty!r}") from exc
    if not math.isfinite(pp_f) or pp_f < -2.0 or pp_f > 2.0:
        raise ValueError(f"presence_penalty deve estar em [-2.0, 2.0], recebido {presence_penalty!r}")
    return 0.0 if pp_f == 0.0 else pp_f


def _resolver_presence_penalty_padrao_env_flash(*, raciocinio_ativo: bool = True) -> float:
    """Lê eventual padrão de `presence_penalty` nas variáveis de ambiente `REDLINE_PRESENCE_PENALTY*` (padrão `0.0`).

    @param raciocinio_ativo `True` para modo Thinking; `False` para modo Non-thinking.
    @return Valor validado em `[-2.0, 2.0]`.
    @throws ValueError Se a variável de ambiente estiver definida com valor inválido.
    @llmdoc Alinhado a `qwen4_engine._resolver_presence_penalty_padrao_env`: checa primeiro a env específica
            do modo (`REDLINE_PRESENCE_PENALTY_THINKING` / `REDLINE_PRESENCE_PENALTY_NON_THINKING`) e depois
            `REDLINE_PRESENCE_PENALTY`; sem env definida, retorna `0.0` na IPC direta do worker.
    """
    chave_modo = "REDLINE_PRESENCE_PENALTY_THINKING" if raciocinio_ativo else "REDLINE_PRESENCE_PENALTY_NON_THINKING"
    for nome_env in (chave_modo, "REDLINE_PRESENCE_PENALTY"):
        bruto = os.environ.get(nome_env)
        if bruto is not None and bruto.strip() != "":
            try:
                num = float(bruto.strip())
            except ValueError as exc:
                raise ValueError(f"{nome_env} inválido: {bruto!r} (esperado número em [-2.0, 2.0])") from exc
            return _validar_presence_penalty_flash(num)
    return 0.0


def _aplicar_presence_penalty_logits_flash(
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
    @param tokens_vistos Coleção de IDs de tokens já gerados antes dos `drafts` deste passo.
    @param drafts Lista opcional `[d_0, ..., d_{L-2}]` para verificação especulativa `2D` (`L = len(drafts) + 1`).
    @param arredondar_bf16 Quando `True` (logits originais em BF16), arredonda os logits penalizados em BF16 RNE
                           (`.to(bfloat16).to(float32)`), garantindo paridade 0-ULP bit-exata com
                           `mk_fn_aplicar_presence_penalty_lote_bf16` para qualquer `presence_penalty in [-2, 2]`.
    @return Tensor FP32 com `presence_penalty` aplicada (clonado para nunca mutar buffer compartilhado).
    @llmdoc Paridade exata com `qwen4_engine._aplicar_presence_penalty_logits`, usada no caminho fora do
            Mega-Grafo (Lookup `T=8`, fallback 2-grafos e `persistente.hsaco`); quando os kernels nativos HIP
            estão disponíveis no `.so`, o Mega-Grafo `B=1..8` e o DFlash2 aplicam `presence_penalty` diretamente
            em GPU com bitmask persistente por vaga (`presenca_bits_gpu`).
    """
    pp = _validar_presence_penalty_flash(presence_penalty)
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


def _empacotar_params_amostragem_b1(
    temperatura: float,
    top_p: float = 0.95,
    top_k: int = 0,
    min_p: float = 0.0,
    *,
    seed64: int | None = None,
    vocab: int = VOCAB_QWEN38,
) -> tuple[int, int, int, int, int, int]:
    """Empacota os 6 `uint32` de controle da amostragem Leviathan `δ = 0` em GPU no Mega-Grafo `temp > 0` / `pp != 0`.

    @param temperatura Temperatura finita (`<= 0.0` ou `top_p <= 0.0` ativa modo greedy na faixa via `params[0]=0`).
    @param top_p Nucleus sampling em `[0.0, 1.0]`.
    @param top_k Filtro inteiro `>= 0` (`0` ou `>= vocab` = desabilitado, normalizado sem wrap `u32`).
    @param min_p Filtro relativo em `[0.0, 1.0)` (`0.0` = desabilitado).
    @param seed64 Semente 64-bit opcional; quando omitida usa `random.getrandbits(64)` (respeitando `random.seed`).
    @param vocab Tamanho do vocabulário para normalizar `top_k >= vocab` para `0` antes do empacotamento `u32`.
    @return Tupla `(inv_temp_u32, top_p_u32, min_p_u32, top_k_u32, seed_lo_u32, seed_hi_u32)` pronta para o slab H2D.
    @llmdoc Mantém o HIP Graph `temp > 0` 100% invariante a mudanças de temperatura, `top_p`, `top_k`, `min_p` e RNG
            (24 B embutidos no mesmo slab contíguo `h2d_tgt_din`), sem truncamento modular de `top_k >= 2^32`.
            Quando `temperatura <= 0.0` ou `top_p <= 0.0`, retorna `(0, 0, 0, 0, 0, 0)` para acionar `kFlagVagaGreedy`
            sobre os logits já penalizados por `presence_penalty`.
    """
    temp_f = float(temperatura)
    top_p_f = float(top_p)
    if temp_f <= 0.0 or top_p_f <= 0.0:
        return (0, 0, 0, 0, 0, 0)
    inv_temp = 1.0 / max(temp_f, 1e-5)
    inv_temp_u32 = struct.unpack("<I", struct.pack("<f", inv_temp))[0]
    top_p_u32 = struct.unpack("<I", struct.pack("<f", top_p_f))[0]
    min_p_u32 = struct.unpack("<I", struct.pack("<f", float(min_p)))[0]
    top_k_i = int(top_k)
    top_k_ef = 0 if (top_k_i <= 0 or (vocab > 0 and top_k_i >= vocab)) else min(top_k_i, 0x7FFFFFFF)
    top_k_u32 = top_k_ef & 0xFFFFFFFF
    s64 = (random.getrandbits(64) if seed64 is None else int(seed64)) & 0xFFFFFFFFFFFFFFFF
    return (inv_temp_u32, top_p_u32, min_p_u32, top_k_u32, s64 & 0xFFFFFFFF, (s64 >> 32) & 0xFFFFFFFF)


def _topk_desempate_menor_indice(t: Any, probs: Any, k: int) -> tuple[Any, Any]:
    """Seleciona top-`k` por linha desempatando empates exatos estritamente por menor índice de vocabulário `v`.

    @param t Módulo `torch`.
    @param probs Tensor `[..., V]` de probabilidades finitas não-negativas.
    @param k Quantidade de elementos a selecionar (`1 <= k <= V`).
    @return Tupla `(vals, idxs)` com formato `[..., k]` ordenados por `(-prob, idx)` crescente.
    @llmdoc Espelha exatamente o desempate determinístico por menor índice `v` de
            `kernel_fn_amostrar_leviathan_b1_linhas` (A13), igualando 100% Mega-Grafo GPU e fallback PyTorch
            em empates BF16 exatos na fronteira de `top_k` ou `top_p`.
    """
    vals_k, idxs_k = t.topk(probs, k=k, dim=-1, largest=True, sorted=True)
    limiar = vals_k[..., -1:]
    eh_maior = probs > limiar
    eh_igual = probs == limiar
    n_maior = eh_maior.sum(dim=-1, keepdim=True)
    falta = k - n_maior
    tem_empate_fronteira = bool((eh_igual.sum(dim=-1, keepdim=True) > falta).any().item())
    tem_empate_interno = bool(k > 1 and (vals_k[..., :-1] == vals_k[..., 1:]).any().item())
    if not tem_empate_fronteira and not tem_empate_interno:
        return vals_k, idxs_k
    pos_igual = eh_igual.to(t.int64).cumsum(dim=-1)
    masc = eh_maior | (eh_igual & (pos_igual <= falta))
    eh_1d = probs.ndim == 1
    p2 = probs.unsqueeze(0) if eh_1d else probs
    m2 = masc.unsqueeze(0) if eh_1d else masc
    out_vals = []
    out_idxs = []
    for r in range(int(p2.shape[0])):
        idx_sel = t.nonzero(m2[r], as_tuple=False).squeeze(-1)
        val_sel = p2[r, idx_sel]
        val_ord, perm = t.sort(val_sel, descending=True, stable=True)
        idx_ord = idx_sel[perm]
        out_vals.append(val_ord[:k])
        out_idxs.append(idx_ord[:k])
    res_v = t.stack(out_vals, dim=0)
    res_i = t.stack(out_idxs, dim=0)
    if eh_1d:
        return res_v.squeeze(0), res_i.squeeze(0)
    return res_v, res_i


def _empacotar_params_amostragem_lote(
    trabalhos: list[Any],
    b_exec: int,
    np_params_lote: Any,
    np_flags_vaga: Any,
    *,
    seeds64: list[int | None] | None = None,
) -> None:
    """Empacota `params_amostragem_lote [B, 6] u32` e `flags_vaga_lote [B] u32` para lotes homogêneos ou mistos.

    @param trabalhos Trabalhos ativos (`1 <= len(trabalhos) <= b_exec`).
    @param b_exec Tamanho do bucket em execução (`1 <= b_exec <= 8`).
    @param np_params_lote Visão NumPy `uint32` `(>= b_exec, 6)` no slab pinned H2D.
    @param np_flags_vaga Visão NumPy `uint32` `(>= b_exec,)` no slab pinned H2D (`0=dummy, 1=temp>0, 2=greedy`).
    @param seeds64 Lista opcional de sementes 64-bit por vaga ativa (para testes determinísticos).
    @return None
    @llmdoc Permite misturar requisições greedy (`temp=0` ou `top_p=0`), requisições `temp > 0` com hiperparâmetros
            distintos e vagas dummy (`r >= len(trabalhos)`) no mesmo replay de Mega-Grafo de lote sem sincronismo extra.
    """
    n_ativos = len(trabalhos)
    for r in range(int(b_exec)):
        if r >= n_ativos:
            np_flags_vaga[r] = FLAG_VAGA_DUMMY
            np_params_lote[r, :6] = 0
            continue
        trab = trabalhos[r]
        temp_r = float(getattr(trab, "temperatura", 0.0))
        top_p_r = float(getattr(trab, "top_p", 0.95))
        if temp_r > 0.0 and top_p_r > 0.0:
            np_flags_vaga[r] = FLAG_VAGA_TEMP
            s64_r = None if (seeds64 is None or r >= len(seeds64)) else seeds64[r]
            np_params_lote[r, :6] = _empacotar_params_amostragem_b1(
                temp_r,
                top_p_r,
                int(getattr(trab, "top_k", 0)),
                float(getattr(trab, "min_p", 0.0)),
                seed64=s64_r,
            )
        else:
            np_flags_vaga[r] = FLAG_VAGA_GREEDY
            np_params_lote[r, :6] = 0


_MARCADOR_VISAO_IMAGEM = "<|vision_start|><|image_pad|><|vision_end|>"
_MARCADOR_VISAO_VIDEO = "<|vision_start|><|video_pad|><|vision_end|>"
_TOKENS_ESPECIAIS_CONTROLE_BASE: tuple[str, ...] = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_pad|>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
    "<tts_pad>",
    "<tts_text_bos>",
    "<tts_text_eod>",
    "<tts_text_bos_single>",
)


def _coletar_tokens_controle(tokenizador: Any) -> tuple[str, ...]:
    """Coleta todos os tokens especiais de controle/ChatML/visão/ferramentas/raciocínio (`<...>`) do tokenizador.

    @param tokenizador Tokenizador HuggingFace (ou stub de teste).
    @return Tupla deduplicada ordenada por comprimento decrescente.
    @llmdoc Combina a lista oficial Qwen3.8/Qwen4 (`<|...|>`, `<tool_call>`, `</tool_call>`, `<tool_response>`,
            `</tool_response>`, `<think>`, `</think>`, `<tts_*>`) com `all_special_tokens`/`additional_special_tokens`
            para impedir injeção de qualquer token especial de controle antes de `apply_chat_template` (A3).
    """
    conjunto: set[str] = set(_TOKENS_ESPECIAIS_CONTROLE_BASE)
    for atr in ("all_special_tokens", "additional_special_tokens"):
        vals = getattr(tokenizador, atr, None)
        if isinstance(vals, (list, tuple, set)):
            for tok in vals:
                if isinstance(tok, str) and tok.startswith("<") and tok.endswith(">") and len(tok) > 2:
                    conjunto.add(tok)
    return tuple(sorted(conjunto, key=len, reverse=True))


def _sanitizar_texto_controle(texto: str, tokens_controle: tuple[str, ...]) -> str:
    """Neutraliza tokens especiais `<...>` em texto não confiável inserindo `\\u200b` logo após `<`.

    @param texto Texto arbitrário de campo não confiável (mensagem, sistema, argumentos ou ferramenta).
    @param tokens_controle Tupla de tokens especiais `<...>` a neutralizar.
    @return Texto sanitizado idempotente que nunca produz IDs especiais de controle ao tokenizar.
    @llmdoc Segue o mesmo escape de `sanitizar_marcadores_visao` (`<\\u200b|...` para `<|...|>` e
            `<\\u200btool_call>` / `<\\u200b/tool_response>` / `<\\u200bthink>` para marcadores XML especiais Qwen),
            garantindo fast-path O(1) quando `<` não ocorre e idempotência em textos já sanitizados (A3).
    """
    if "<" not in texto:
        return texto
    for tok in tokens_controle:
        if tok in texto:
            texto = texto.replace(tok, "<\u200b" + tok[1:])
    return texto


def _sanitizar_estrutura_controle(valor: Any, tokens_controle: tuple[str, ...]) -> Any:
    """Sanitiza recursivamente strings em estruturas aninhadas (`tool_calls`, definições de `tools`).

    @param valor Valor arbitrário (`str`, `dict`, `list`, `tuple` ou escalar).
    @param tokens_controle Tupla de tokens especiais `<...>` a neutralizar.
    @return Nova estrutura sem mutar a entrada, com todas as strings sanitizadas.
    @llmdoc Protege argumentos de `tool_calls`, `tool_call_id` e esquemas JSON de `ferramentas` contra
            injeção de delimitadores ChatML ou marcadores visuais falsos.
    """
    if isinstance(valor, str):
        return _sanitizar_texto_controle(valor, tokens_controle)
    if isinstance(valor, dict):
        return {
            (
                _sanitizar_texto_controle(k, tokens_controle) if isinstance(k, str) else k
            ): _sanitizar_estrutura_controle(v, tokens_controle)
            for k, v in valor.items()
        }
    if isinstance(valor, list):
        return [_sanitizar_estrutura_controle(item, tokens_controle) for item in valor]
    if isinstance(valor, tuple):
        return tuple(_sanitizar_estrutura_controle(item, tokens_controle) for item in valor)
    return valor


def _fila_marcadores_midias(midias: list[dict[str, Any]] | None) -> list[str]:
    """Deriva a sequência ordenada de marcadores visuais confiáveis correspondentes aos itens reais em `midias`.

    @param midias Lista opcional de mídias validadas (`imagem`/`pdf`/`video`).
    @return Fila ordenada de strings `_MARCADOR_VISAO_IMAGEM` / `_MARCADOR_VISAO_VIDEO`.
    @llmdoc Cada item `imagem`/`pdf` autoriza exatamente 1 `_MARCADOR_VISAO_IMAGEM` e cada `video` autoriza
            exatamente 1 `_MARCADOR_VISAO_VIDEO`; qualquer marcador excedente ou fora de ordem é sanitizado.
    """
    if not midias:
        return []
    fila: list[str] = []
    for item in midias:
        if not isinstance(item, dict):
            continue
        tipo = str(item.get("tipo") or "").strip().lower()
        if tipo in ("imagem", "image", "pdf"):
            fila.append(_MARCADOR_VISAO_IMAGEM)
        elif tipo == "video":
            fila.append(_MARCADOR_VISAO_VIDEO)
    return fila


def _sanitizar_conteudo_mensagem(
    bruto: Any,
    *,
    papel: str,
    fila_marcadores: list[str],
    tokens_controle: tuple[str, ...],
) -> str:
    """Sanitiza o `conteudo`/`content` de uma mensagem preservando apenas os marcadores confiáveis de `midias`.

    @param bruto Valor bruto de `conteudo`/`content` (`str`, lista de partes ou `None`).
    @param papel Papel ChatML normalizado (`user`, `assistant`, `system`, `tool`).
    @param fila_marcadores Fila mutável de marcadores confiáveis ainda não consumidos (ordem de `midias`).
    @param tokens_controle Tupla de tokens especiais `<...>` a neutralizar.
    @return String sanitizada pronta para `apply_chat_template`.
    @llmdoc Apenas mensagens `user`/`tool` podem carregar marcadores confiáveis de `midias`. Em listas de
            partes, blocos `text`/`refusal` são sempre sanitizados sem consumir a fila de mídias, enquanto
            blocos visuais explícitos consomem o próximo marcador esperado.
    """
    if bruto is None:
        return ""
    aceita_midia = papel in ("user", "tool")
    if isinstance(bruto, list):
        pedacos_partes: list[str] = []
        for parte in bruto:
            if isinstance(parte, dict):
                tipo = str(parte.get("type") or "").strip().lower()
                if tipo == "text":
                    pedacos_partes.append(_sanitizar_texto_controle(str(parte.get("text") or ""), tokens_controle))
                elif tipo == "refusal":
                    pedacos_partes.append(_sanitizar_texto_controle(str(parte.get("refusal") or ""), tokens_controle))
                elif tipo in ("image", "image_url", "input_image", "pdf", "document"):
                    if aceita_midia and fila_marcadores and fila_marcadores[0] == _MARCADOR_VISAO_IMAGEM:
                        pedacos_partes.append(fila_marcadores.pop(0))
                elif tipo in ("video", "video_url"):
                    if aceita_midia and fila_marcadores and fila_marcadores[0] == _MARCADOR_VISAO_VIDEO:
                        pedacos_partes.append(fila_marcadores.pop(0))
                else:
                    pedacos_partes.append(_sanitizar_texto_controle(str(parte), tokens_controle))
            else:
                pedacos_partes.append(_sanitizar_texto_controle(str(parte), tokens_controle))
        return "".join(pedacos_partes)

    texto = bruto if isinstance(bruto, str) else str(bruto)
    if not aceita_midia or not fila_marcadores or "<|" not in texto:
        return _sanitizar_texto_controle(texto, tokens_controle)

    pedacos: list[str] = []
    pos = 0
    tam = len(texto)
    while pos < tam and fila_marcadores:
        esperado = fila_marcadores[0]
        idx = texto.find(esperado, pos)
        if idx < 0:
            break
        if idx > pos:
            pedacos.append(_sanitizar_texto_controle(texto[pos:idx], tokens_controle))
        pedacos.append(fila_marcadores.pop(0))
        pos = idx + len(esperado)
    if pos < tam:
        pedacos.append(_sanitizar_texto_controle(texto[pos:], tokens_controle))
    return "".join(pedacos)


_CACHE_SEG_TOK_SEPARADOR = "<|im_start|>"
_CACHE_SEG_TOK_MAX_ENTRADAS = 4096
_CACHE_SEG_TOK_MAX_TOKENS = 2_000_000


class _CacheTokenizacaoSegmentosImStart:
    """Cache LRU thread-safe por segmento `<|im_start|>` para tokenização 100% bit-exata em conversas longas.

    @llmdoc Em tokenizadores ByteLevel BPE do Qwen (`Qwen4-35B-A3B` e `Qwen3.8-Flash-Next`), `<|im_start|>` é um
            `AddedToken` especial literal (`lstrip=False, rstrip=False, single_word=False, normalized=False`) que
            atua como barreira incondicional do pré-tokenizador, tornando cada turno independente dos demais.
            Antes de ativar, executa um auto-teste único (`< 0,2 ms`) garantindo equivalência bit-exata. Armazena
            os IDs em `array('I')` (4 bytes/token, teto fixo de ~8 MiB sem reter texto).
    """

    def __init__(self, tokenizador: Any) -> None:
        self._trava = threading.Lock()
        self._cache: OrderedDict[tuple[bytes, int], array.array] = OrderedDict()
        self._total_tokens: int = 0
        self._ativo: bool = self._verificar_seguranca(tokenizador)

    @staticmethod
    def _verificar_seguranca(tokenizador: Any) -> bool:
        try:
            vocab = tokenizador.get_vocab() if hasattr(tokenizador, "get_vocab") else None
            if not isinstance(vocab, dict):
                return False
            tid = vocab.get(_CACHE_SEG_TOK_SEPARADOR)
            if tid is None:
                return False
            added = getattr(tokenizador, "added_tokens_decoder", None)
            if not isinstance(added, dict):
                return False
            at = added.get(tid)
            if at is None:
                return False
            if (
                str(getattr(at, "content", "")) != _CACHE_SEG_TOK_SEPARADOR
                or bool(getattr(at, "lstrip", False))
                or bool(getattr(at, "rstrip", False))
                or bool(getattr(at, "single_word", False))
                or bool(getattr(at, "normalized", False))
            ):
                return False
            # Auto-teste único (< 0,2 ms) comprovando aditividade bit-exata na fronteira <|im_start|>.
            p0 = "abc \n"
            p1 = f"{_CACHE_SEG_TOK_SEPARADOR}user\nhello world!<|im_end|>\n"
            p2 = f"{_CACHE_SEG_TOK_SEPARADOR}assistant\n"
            inteiro = list(tokenizador.encode(p0 + p1 + p2, add_special_tokens=False))
            partes = (
                list(tokenizador.encode(p0, add_special_tokens=False))
                + list(tokenizador.encode(p1, add_special_tokens=False))
                + list(tokenizador.encode(p2, add_special_tokens=False))
            )
            return inteiro == partes
        except Exception:
            return False

    def codificar(self, tokenizador: Any, texto: str) -> list[int]:
        """Codifica `texto` usando cache LRU por segmento `<|im_start|>` quando seguro e vantajoso.

        @param tokenizador Tokenizador HF com `.encode(..., add_special_tokens=False)`.
        @param texto String já formatada por `apply_chat_template`.
        @return Lista de IDs inteiros bit-exata a `list(tokenizador.encode(texto, add_special_tokens=False))`.
        @llmdoc Em textos curtos (`< 1024` chars) ou sem `<|im_start|>`, delega direto ao `encode` original.
        """
        if not self._ativo or len(texto) < 1024 or _CACHE_SEG_TOK_SEPARADOR not in texto:
            return list(tokenizador.encode(texto, add_special_tokens=False))

        partes = texto.split(_CACHE_SEG_TOK_SEPARADOR)
        if len(partes) <= 2:
            return list(tokenizador.encode(texto, add_special_tokens=False))

        saida: list[int] = []
        for idx, parte in enumerate(partes):
            seg = parte if idx == 0 else (_CACHE_SEG_TOK_SEPARADOR + parte)
            if not seg:
                continue
            chave = (hashlib.blake2b(seg.encode("utf-8"), digest_size=24).digest(), len(seg))
            with self._trava:
                arr_hit = self._cache.get(chave)
                if arr_hit is not None:
                    self._cache.move_to_end(chave)
            if arr_hit is not None:
                saida.extend(arr_hit)
                continue

            ids_seg = list(tokenizador.encode(seg, add_special_tokens=False))
            saida.extend(ids_seg)
            if ids_seg and len(ids_seg) <= (_CACHE_SEG_TOK_MAX_TOKENS // 4):
                try:
                    arr_novo = array.array("I", ids_seg)
                except OverflowError:
                    continue
                with self._trava:
                    if chave not in self._cache:
                        self._cache[chave] = arr_novo
                        self._total_tokens += len(arr_novo)
                    else:
                        self._cache.move_to_end(chave)
                    while (
                        len(self._cache) > _CACHE_SEG_TOK_MAX_ENTRADAS
                        or self._total_tokens > _CACHE_SEG_TOK_MAX_TOKENS
                    ):
                        _, arr_ev = self._cache.popitem(last=False)
                        self._total_tokens -= len(arr_ev)
        return saida


def _obter_cache_seg_tokenizador(tokenizador: Any) -> _CacheTokenizacaoSegmentosImStart | None:
    """Obtém ou inicializa o `_CacheTokenizacaoSegmentosImStart` anexado à instância do tokenizador.

    @param tokenizador Instância do tokenizador.
    @return Cache pronto ou `None` se o objeto não permitir atributos.
    @llmdoc Lazy init com verificação única por tokenizador; zero custo em stubs de teste.
    """
    cache = getattr(tokenizador, "_redline_cache_seg_im_start", None)
    if cache is not None:
        return cache
    cache = _CacheTokenizacaoSegmentosImStart(tokenizador)
    try:
        setattr(tokenizador, "_redline_cache_seg_im_start", cache)
    except AttributeError:
        return None
    return cache


def _chat_com_system_tardio_em_user(chat: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Converte mensagens `system` em índice `> 0` para `user` envolto em `<system-reminder>` sem mutar `chat`.

    @param chat Lista de mensagens ChatML já sanitizadas para `apply_chat_template`.
    @return Nova lista onde apenas entradas com índice `> 0` e `role == 'system'` viram `role == 'user'` com
            `<system-reminder>\\n...\\n</system-reminder>`.
    @llmdoc Fallback automático para templates que rejeitam `system` fora da posição 0 (como `Qwen3.8-Flash-Next`),
            preservando ordem cronológica e cache de prefixo KV sem alterar o bloco `system` inicial.
    """
    saida: list[dict[str, Any]] = []
    for idx, item in enumerate(chat):
        if idx > 0 and item.get("role") == "system":
            conteudo = str(item.get("content") or "")
            novo_item = dict(item)
            novo_item["role"] = "user"
            novo_item["content"] = f"<system-reminder>\n{conteudo}\n</system-reminder>"
            saida.append(novo_item)
        else:
            saida.append(item)
    return saida


def _template_suporta_system_tardio(tokenizador: Any) -> bool:
    """Sonda uma única vez (e memoriza no tokenizador) se `apply_chat_template` aceita `system` em índice `> 0`.

    @param tokenizador Tokenizador do motor com `apply_chat_template`.
    @return True quando o template renderiza `role='system'` após mensagens de conversa (ex.: `Qwen4-35B-A3B`);
            False quando recusa `system` não-inicial (ex.: `Qwen3.8-Flash-Next`).
    @llmdoc Usa sonda determinística mínima (2 vs 5 mensagens curtas, < 0,2 ms uma única vez por instância),
            eliminando heurísticas por texto de exceção em requisições reais e impedindo falso negativo permanente
            no Qwen4 quando um pedido real falha por outro motivo. Se nem a sonda base renderizar, retorna True sem
            memorizar para que a chamada real falhe alto com a exceção original.
    """
    cache = getattr(tokenizador, "_redline_suporta_system_tardio", None)
    if isinstance(cache, bool):
        return cache
    sonda_base = [
        {"role": "system", "content": "s0"},
        {"role": "user", "content": "u1"},
    ]
    sonda_tardia = [
        {"role": "system", "content": "s0"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "system", "content": "s2"},
        {"role": "user", "content": "u2"},
    ]
    try:
        tokenizador.apply_chat_template(sonda_base, tokenize=False, add_generation_prompt=True)
    except Exception:
        return True
    try:
        tokenizador.apply_chat_template(sonda_tardia, tokenize=False, add_generation_prompt=True)
        suporta = True
    except Exception:
        suporta = False
    try:
        setattr(tokenizador, "_redline_suporta_system_tardio", suporta)
    except Exception:
        pass
    return suporta


def _formatar_prompt_ids_sanitizado(
    tokenizador: Any,
    mensagens: list[dict[str, Any]],
    *,
    sistema: str = "",
    ferramentas: list[Any] | None = None,
    variaveis_template: dict[str, Any] | None = None,
    prefixo_forcado: str = "",
    midias: list[dict[str, Any]] | None = None,
) -> list[int]:
    """Aplica sanitização de tokens de controle/ChatML/visão e renderiza o prompt em IDs de tokens.

    @param tokenizador Tokenizador do motor com `apply_chat_template` e `encode`.
    @param mensagens Lista de mensagens `{papel, conteudo, ...}` do contrato HTTP/IPC.
    @param sistema Prompt de sistema opcional.
    @param ferramentas Lista opcional de definições de ferramentas.
    @param variaveis_template Opções de template (ex.: `enable_thinking`).
    @param prefixo_forcado Prefixo de saída forçada quando aplicável.
    @param midias Lista opcional de mídias reais cujos marcadores posicionais devem ser preservados intactos.
    @return Lista de IDs inteiros prontos para prefill.
    @llmdoc Compartilhada por `MotorStandaloneMI300` e `MotorQwen4MI300` (A6/A3): neutraliza todos os tokens
            especiais `<...>` (`<|...|>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`,
            `<think>`, `</think>`, `<tts_*>`) em campos não confiáveis antes de `apply_chat_template`, preservando
            os delimitadores gerados pelo template, `<tool_call>` em `prefixo_forcado` confiável e os marcadores
            visuais correspondentes a `midias`. Mensagens `system` tardias (índice `> 0`) são enviadas nativamente
            ao template (suportado por `Qwen4-35B-A3B`); se o template recusar `system` fora da posição 0 (como
            `Qwen3.8-Flash-Next`), aplica fallback automático para `role="user"` com `<system-reminder>` na mesma
            posição cronológica após sonda determinística única (`_template_suporta_system_tardio`), mantendo
            fail-loud quando não há nenhuma mensagem `user` real.
    """
    mapa_papel = {
        "usuario": "user",
        "assistente": "assistant",
        "sistema": "system",
        "ferramenta": "tool",
        "user": "user",
        "assistant": "assistant",
        "system": "system",
        "tool": "tool",
    }
    tokens_controle = _coletar_tokens_controle(tokenizador)
    fila_marcadores = _fila_marcadores_midias(midias)

    chat: list[dict[str, Any]] = []
    if sistema:
        chat.append({"role": "system", "content": _sanitizar_texto_controle(sistema, tokens_controle)})
    for m in mensagens:
        papel = mapa_papel.get(str(m.get("papel") or m.get("role") or "user"), "user")
        bruto_conteudo = m.get("conteudo") if "conteudo" in m else m.get("content", "")
        conteudo = _sanitizar_conteudo_mensagem(
            bruto_conteudo,
            papel=papel,
            fila_marcadores=fila_marcadores,
            tokens_controle=tokens_controle,
        )
        item_chat: dict[str, Any] = {"role": papel, "content": conteudo}
        if m.get("chamadas"):
            item_chat["tool_calls"] = [
                {
                    "id": _sanitizar_texto_controle(str(c.get("id") or ""), tokens_controle),
                    "type": "function",
                    "function": {
                        "name": _sanitizar_texto_controle(str(c["nome"]), tokens_controle),
                        "arguments": _sanitizar_estrutura_controle(c["argumentos"], tokens_controle),
                    },
                }
                for c in m["chamadas"]
            ]
        elif m.get("tool_calls"):
            item_chat["tool_calls"] = _sanitizar_estrutura_controle(m["tool_calls"], tokens_controle)
        if papel == "tool":
            id_ch = m.get("id_chamada") if "id_chamada" in m else m.get("tool_call_id")
            if id_ch is not None:
                item_chat["tool_call_id"] = _sanitizar_estrutura_controle(id_ch, tokens_controle)
        chat.append(item_chat)

    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    variaveis = variaveis_template or {}
    if prefixo_forcado:
        kwargs["enable_thinking"] = False
    elif "enable_thinking" in variaveis:
        kwargs["enable_thinking"] = bool(variaveis["enable_thinking"])
    elif "reasoning_effort" in variaveis:
        kwargs["enable_thinking"] = True
    else:
        kwargs["enable_thinking"] = False
    if (
        kwargs["enable_thinking"]
        and "reasoning_effort" in variaveis
        and variaveis["reasoning_effort"] is not None
    ):
        kwargs["reasoning_effort"] = str(variaveis["reasoning_effort"])
    if ferramentas:
        kwargs["tools"] = _sanitizar_estrutura_controle(ferramentas, tokens_controle)

    def _renderizar_template(mensagens_chat: list[dict[str, Any]]) -> str:
        return tokenizador.apply_chat_template(mensagens_chat, **kwargs)

    tem_system_tardio = any(item.get("role") == "system" for item in chat[1:])
    if tem_system_tardio and not _template_suporta_system_tardio(tokenizador):
        if not any(item.get("role") == "user" for item in chat):
            raise ValueError(
                "No user query found in messages (late system message cannot substitute a user turn)."
            )
        texto = _renderizar_template(_chat_com_system_tardio_em_user(chat))
    else:
        texto = _renderizar_template(chat)

    if prefixo_forcado:
        # `prefixo_forcado` é gerado pelo servidor (`<tool_call>\n...` em `ferramentas.py`), logo preserva
        # delimitadores `<tool_call>` confiáveis enquanto neutraliza qualquer delimitador ChatML/visão `<|...|>`.
        tokens_controle_chatml = tuple(tok for tok in tokens_controle if tok.startswith("<|"))
        texto = texto + _sanitizar_texto_controle(prefixo_forcado, tokens_controle_chatml)
    cache_seg = _obter_cache_seg_tokenizador(tokenizador)
    if cache_seg is not None:
        return cache_seg.codificar(tokenizador, texto)
    return list(tokenizador.encode(texto, add_special_tokens=False))


def _localizar_libamdhip64() -> Path:
    """Localiza a biblioteca compartilhada `libamdhip64.so*` do ROCm 10.2 instalado no ambiente.

    @return Caminho absoluto da biblioteca `libamdhip64`.
    @throws FileNotFoundError Se nenhuma `libamdhip64.so*` for encontrada nos diretórios conhecidos.
    @llmdoc Usada para `hipHostRegister` / `hipHostGetDevicePointer` da tabela PLE Engram na RAM do host.
    """
    candidatos = [
        BIBLIOTECA_HIP_PADRAO,
        Path("/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/libamdhip64.so"),
        Path("/opt/rocm/lib/libamdhip64.so"),
        Path("/opt/rocm/core-10.2/lib/libamdhip64.so"),
    ]
    for caminho in candidatos:
        if caminho.is_file():
            return caminho
    raise FileNotFoundError("libamdhip64.so não encontrada nos caminhos ROCm conhecidos")


def _shuffle_fp8_16x16(peso_u8: Any) -> Any:
    """Reordena matriz FP8 `[N, K]` (uint8) para o layout `shuffle16x16` esperado por `gemm_fp8.h`.

    @param peso_u8 Tensor PyTorch contíguo `uint8` de forma `(N, K)` com `N % 16 == 0` e `K % 32 == 0`.
    @return Tensor PyTorch contíguo `uint8` de forma `(N, K)` no layout `indice_aiter_16x16`.
    @throws ValueError Se forma/alinhamento não satisfizerem `N % 16 == 0` e `K % 32 == 0`.
    @llmdoc Implementação pura em PyTorch (zero aiter) da fórmula literal de
            `native/gfx942/mi300/gemm_fp8.h:23-24`.
    """
    if peso_u8.ndim != 2:
        raise ValueError(f"shuffle16x16 exige tensor 2D, recebido {tuple(peso_u8.shape)}")
    linhas, colunas = int(peso_u8.shape[0]), int(peso_u8.shape[1])
    if linhas % 16 != 0 or colunas % 32 != 0:
        raise ValueError(f"shuffle16x16 exige N%16==0 e K%32==0, recebido ({linhas}, {colunas})")
    return (
        peso_u8.contiguous()
        .view(linhas // 16, 16, colunas // 32, 2, 16)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .view(linhas, colunas)
    )


def _shuffle_fp8_16x16_lote(peso_u8_3d: Any) -> Any:
    """Reordena em lote um banco de matrizes FP8 `[K, N, C]` para o layout `shuffle16x16` na GPU.

    @param peso_u8_3d Tensor PyTorch contíguo `uint8` de forma `(K, N, C)` com `N % 16 == 0` e `C % 32 == 0`.
    @return Tensor PyTorch contíguo `uint8` `(K, N, C)` bit-a-bit idêntico a `_shuffle_fp8_16x16` por fatia.
    @throws ValueError Se forma/alinhamento não satisfizerem o contrato `16x32`.
    @llmdoc Elimina ~150.000 lançamentos individuais de kernel durante a carga de pesos MoE na HBM3.
    """
    if peso_u8_3d.ndim != 3:
        raise ValueError(f"shuffle16x16_lote exige tensor 3D, recebido {tuple(peso_u8_3d.shape)}")
    qtd, linhas, colunas = int(peso_u8_3d.shape[0]), int(peso_u8_3d.shape[1]), int(peso_u8_3d.shape[2])
    if linhas % 16 != 0 or colunas % 32 != 0:
        raise ValueError(f"shuffle16x16_lote exige N%16==0 e C%32==0, recebido ({qtd}, {linhas}, {colunas})")
    return (
        peso_u8_3d.contiguous()
        .view(qtd, linhas // 16, 16, colunas // 32, 2, 16)
        .permute(0, 1, 3, 4, 2, 5)
        .contiguous()
        .view(qtd, linhas, colunas)
    )


def _normalizar_e4m3fn_para_fnuz_u8(peso_u8: Any) -> Any:
    """Converte bytes FP8 E4M3FN (`uint8`) para E4M3FNUZ (`uint8`), mapeando `-0.0` (`0x80`) para `0x00`.

    @param peso_u8 Tensor PyTorch `uint8` com códigos FP8 E4M3FN lidos do safetensors.
    @return Tensor PyTorch `uint8` pronto para MFMA FNUZ na MI300X (`gfx942`).
    @llmdoc A diferença de bias do expoente (FN bias 7 vs FNUZ bias 8, fator 2x) é compensada
            dobrando `weight_scale_inv.float() * 2.0` nas escalas F32 dos blocos 128x128.
    """
    return peso_u8.masked_fill(peso_u8 == 0x80, 0)


def _deintercalar_q_gate_bf16(q_proj: Any, num_cabecas: int = 24, dim_cabeca: int = 256) -> tuple[Any, Any]:
    """Separa `q_proj.weight` (`[12288, 2560]` BF16) em `(gate, q)` conforme `QKVGParallelLinear`.

    @param q_proj Tensor BF16 `[num_cabecas * 2 * dim_cabeca, hidden]`.
    @param num_cabecas Número de cabeças Q (24 no Qwen3.8-Flash-Next).
    @param dim_cabeca Dimensão por cabeça (256 no Qwen3.8-Flash-Next).
    @return Tupla `(gate, q)`, cada um com forma `[num_cabecas * dim_cabeca, hidden]` BF16 contíguo.
    @throws ValueError Se a forma de `q_proj` não corresponder ao contrato.
    @llmdoc No checkpoint, cada cabeça traz `[Q (256) | Gate (256)]`; no buffer residente
            `qkv_proj.weight` do megakernel (`qsa_composto_u4_mi300.py:46`), `Gate` ocupa `[0:6144]`
            e `Q` ocupa `[6144:12288]`.
    """
    esperado = num_cabecas * 2 * dim_cabeca
    if q_proj.ndim != 2 or int(q_proj.shape[0]) != esperado:
        raise ValueError(f"q_proj esperado com {esperado} linhas, recebido {tuple(q_proj.shape)}")
    oculto = int(q_proj.shape[1])
    blocos = q_proj.view(num_cabecas, 2, dim_cabeca, oculto)
    q = blocos[:, 0, :, :].reshape(num_cabecas * dim_cabeca, oculto).contiguous()
    gate = blocos[:, 1, :, :].reshape(num_cabecas * dim_cabeca, oculto).contiguous()
    return gate, q


def _construir_tabela_rope(torch: Any, max_posicoes: int, rotary: int, theta: float, device: str) -> tuple[Any, Any]:
    """Pré-calcula `(cos_cache, sin_cache)` `[max_posicoes, rotary // 2]` em BF16 para RoPE/MRoPE.

    @param torch Módulo torch.
    @param max_posicoes Número de posições suportadas na tabela (ex.: 262144).
    @param rotary Dimensão rotatória (64 no Qwen3.8-Flash-Next → 32 frequências).
    @param theta Base RoPE (`rope_theta`, 10_000_000 no Qwen3.8-Flash-Next).
    @param device Dispositivo de destino (`cuda:0`).
    @return Tupla `(cos_cache, sin_cache)` contíguos em BF16 na GPU.
    @llmdoc Usa exatamente a expressão de `modelo/operacoes.py:frequencias_rope` em FP32 na CPU
            antes de converter para BF16 na GPU.
    """
    inv_freq = theta ** (-torch.arange(0, rotary, 2, dtype=torch.float32) / float(rotary))
    posicoes = torch.arange(0, max_posicoes, dtype=torch.float32)
    angulos = torch.outer(posicoes, inv_freq)
    cos_cache = angulos.cos().to(dtype=torch.bfloat16, device=device).contiguous()
    sin_cache = angulos.sin().to(dtype=torch.bfloat16, device=device).contiguous()
    return cos_cache, sin_cache


_VALORES_BOOL_VERDADEIROS_FLASH = frozenset(("1", "true", "sim", "yes", "on", "ligado"))
_VALORES_BOOL_FALSOS_FLASH = frozenset(("0", "false", "nao", "no", "off", "desligado"))


class _FallbackHipGraphCaptura(RuntimeError):
    """Sinal interno emitido quando a captura sob demanda do HIP Graph falha com `FLASH_HIPGRAPH_EXIGIR=0`."""


class _ErroValidacaoColetaVoo(RuntimeError):
    """Erro lógico de validação de metadados ou pacote D2H durante a coleta de um passo Mega-Grafo em voo."""


class _ErroColetaVooDrenado(RuntimeError):
    """Erro lógico de coleta de passo em voo já drenado com GPU sincronizada e trabalhos do voo falhados limpos."""


def _interpretar_flag_bool_flash(nome_env: str, valor: Any = None, *, padrao: bool = False) -> bool:
    """Interpreta flags booleanas `FLASH_HIPGRAPH_*` com validação fail-loud unificada.

    @param nome_env Nome da variável de ambiente (usada quando `valor is None` e no diagnóstico de erro).
    @param valor Valor explícito opcional (`bool`/`int`/`str`/`None`).
    @param padrao Valor padrão quando a variável estiver ausente ou vazia.
    @return Booleano interpretado.
    @throws ValueError Se o valor informado não pertencer aos literais aceitos.
    @llmdoc Aceita `("1", "true", "sim", "yes", "on", "ligado")` e `("0", "false", "nao", "no", "off", "desligado")`
            de forma uniforme entre `FLASH_HIPGRAPH_T8`, `FLASH_HIPGRAPH_PREAQUECER`, `FLASH_HIPGRAPH_EXIGIR`
            e `FLASH_PULAR_N5_HIPGRAPH`.
    """
    bruto = os.environ.get(nome_env) if valor is None else valor
    if bruto is None:
        return bool(padrao)
    if isinstance(bruto, bool):
        return bruto
    texto = str(bruto).strip().lower()
    if texto == "":
        return bool(padrao)
    if texto in _VALORES_BOOL_VERDADEIROS_FLASH:
        return True
    if texto in _VALORES_BOOL_FALSOS_FLASH:
        return False
    raise ValueError(
        f"{nome_env} inválido: {bruto!r} "
        f"(esperado um de {sorted(_VALORES_BOOL_VERDADEIROS_FLASH)} ou {sorted(_VALORES_BOOL_FALSOS_FLASH)})"
    )


def _interpretar_flash_hipgraph_min_b(valor: Any = None) -> int:
    """Interpreta o limiar `FLASH_HIPGRAPH_MIN_B` para roteamento dinâmico HIP Graph Occ=4 vs `persistente.hsaco`.

    @param valor Valor explícito (`int`/`str`/`None`). Se `None`, lê `os.environ.get("FLASH_HIPGRAPH_MIN_B")`.
    @return `0` (desligado) ou bucket válido em `BUCKETS_LOTE_MI300` (`1, 2, 4, 8`).
    @throws ValueError Se o valor informado for negativo, inválido ou fora dos buckets suportados.
    @llmdoc Padrão é `FLASH_HIPGRAPH_MIN_B_PADRAO = 1` (HIP Graph Occ=4 em todos os buckets `B=1/2/4/8`,
            validado em silício na MI300X acima de `persistente.hsaco` em `B=1`, `B=4` e `B=8`; aceita `2/4/8`
            para roteamento híbrido e `0`/`off` para forçar 100% `persistente.hsaco`).
    """
    bruto = os.environ.get("FLASH_HIPGRAPH_MIN_B") if valor is None else valor
    if bruto is None:
        return FLASH_HIPGRAPH_MIN_B_PADRAO
    if isinstance(bruto, bool):
        return 1 if bruto else 0
    texto = str(bruto).strip().lower()
    if texto == "":
        return FLASH_HIPGRAPH_MIN_B_PADRAO
    if texto in _VALORES_BOOL_FALSOS_FLASH:
        return 0
    try:
        num = int(texto)
    except ValueError as exc:
        raise ValueError(
            f"FLASH_HIPGRAPH_MIN_B inválido: {bruto!r} (esperado 0/off ou um de {BUCKETS_LOTE_MI300})"
        ) from exc
    if num < 0:
        raise ValueError(
            f"FLASH_HIPGRAPH_MIN_B inválido: {bruto!r} (valor negativo não permitido; esperado 0/off ou um de {BUCKETS_LOTE_MI300})"
        )
    if num == 0:
        return 0
    if num not in BUCKETS_LOTE_MI300:
        raise ValueError(
            f"FLASH_HIPGRAPH_MIN_B={num} fora dos buckets suportados {BUCKETS_LOTE_MI300} (ou 0 para desligar)"
        )
    return num


def _interpretar_flash_buckets_lote(
    valor: Any = None,
    *,
    modo_pular_n5: bool = False,
    vagas: int = 8,
) -> tuple[int, ...]:
    """Interpreta `FLASH_BUCKETS_LOTE` (fail-loud) e seleciona os buckets de lote efetivos para `vagas`.

    @param valor Valor explícito (`str`/`tuple`/`list`/`None`). Se `None`, lê `os.environ.get("FLASH_BUCKETS_LOTE")`.
    @param modo_pular_n5 `True` no modo boot rápido HIP Graph Occ=4 (`FLASH_PULAR_N5_HIPGRAPH=1`), onde o padrão
                         passa a incluir os buckets intermediários `(1, 2, 3, 4, 5, 6, 7, 8)` sem padding;
                         `False` no modo legado N5 (`persistente.hsaco`), mantendo `(1, 2, 4, 8)` para não inflar o boot.
    @param vagas Quantidade máxima de vagas configuradas no motor (`1..8`).
    @return Tupla estritamente crescente de buckets efetivos (`1 <= b <= 8`, sempre iniciando em `1`).
    @throws ValueError Se `FLASH_BUCKETS_LOTE` contiver valores inválidos, duplicados, fora de `1..8`, sem `1`,
                       ou lacuna consecutiva maior que `SLOTS_DUMMY_MAX + 1`.
    @llmdoc Frente F1-Flash: elimina padding dummy em `B=3/5/6/7` no modo HIP Graph Occ=4 (`~0,15 s`/bucket na captura),
            preservando `(1, 2, 4, 8)` no modo legado N5 e a regra A13 (`menor_teto >= vagas`).
    """
    if vagas < 1 or vagas > 8:
        raise ValueError(f"vagas deve estar em [1, 8], recebido {vagas}")

    bruto = os.environ.get("FLASH_BUCKETS_LOTE") if valor is None else valor
    if bruto is None or (isinstance(bruto, str) and bruto.strip() == ""):
        candidatos = BUCKETS_LOTE_HIPGRAPH_MI300 if modo_pular_n5 else BUCKETS_LOTE_MI300
    else:
        if isinstance(bruto, bool):
            raise ValueError(f"FLASH_BUCKETS_LOTE inválido: {bruto!r} (esperado lista de inteiros em 1..8)")
        itens_raw: list[Any]
        if isinstance(bruto, str):
            partes = [p.strip() for p in bruto.split(",")]
            if not partes or any(p == "" for p in partes):
                raise ValueError(f"FLASH_BUCKETS_LOTE inválido: {bruto!r} (lista vazia ou vírgula sobrando)")
            itens_raw = partes
        elif isinstance(bruto, (tuple, list)):
            itens_raw = list(bruto)
            if not itens_raw:
                raise ValueError("FLASH_BUCKETS_LOTE inválido: lista vazia")
        else:
            raise ValueError(f"FLASH_BUCKETS_LOTE inválido: {bruto!r} (esperado string CSV ou sequência de ints)")

        vistos: set[int] = set()
        lista_parsed: list[int] = []
        for item in itens_raw:
            if isinstance(item, bool):
                raise ValueError(f"FLASH_BUCKETS_LOTE inválido: elemento booleano {item!r}")
            try:
                num = int(item)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"FLASH_BUCKETS_LOTE inválido: elemento {item!r} em {bruto!r} (esperado inteiro em 1..8)"
                ) from exc
            if num < 1 or num > 8:
                raise ValueError(f"FLASH_BUCKETS_LOTE inválido: bucket {num} fora de [1, 8]")
            if num in vistos:
                raise ValueError(f"FLASH_BUCKETS_LOTE inválido: bucket duplicado {num} em {bruto!r}")
            vistos.add(num)
            lista_parsed.append(num)
        lista_parsed.sort()
        if lista_parsed[0] != 1:
            raise ValueError(f"FLASH_BUCKETS_LOTE inválido: deve conter o bucket 1 (recebido {tuple(lista_parsed)})")
        for idx in range(len(lista_parsed) - 1):
            if (lista_parsed[idx + 1] - lista_parsed[idx] - 1) > SLOTS_DUMMY_MAX:
                raise ValueError(
                    f"FLASH_BUCKETS_LOTE inválido: lacuna entre {lista_parsed[idx]} e {lista_parsed[idx + 1]} "
                    f"excede SLOTS_DUMMY_MAX={SLOTS_DUMMY_MAX}"
                )
        candidatos = tuple(lista_parsed)

    # A13: mantém todos os buckets <= vagas + o menor bucket >= vagas caso vagas não esteja presente.
    buckets_lista = [b for b in candidatos if b <= vagas]
    menor_teto = next((b for b in candidatos if b >= vagas), candidatos[-1])
    if menor_teto not in buckets_lista:
        buckets_lista.append(menor_teto)
    if buckets_lista[-1] < vagas:
        raise ValueError(
            f"FLASH_BUCKETS_LOTE={candidatos} não cobre vagas={vagas} (maior bucket={buckets_lista[-1]})"
        )
    return tuple(buckets_lista)


def _interpretar_flash_chunk_prefill(valor: Any = None) -> int:
    """Interpreta `FLASH_CHUNK_PREFILL` em modo fail-loud para o tamanho de chunk do prefill Flash-Next.

    @param valor Valor explícito (`int`/`str`/`None`). Se `None`, lê `os.environ.get("FLASH_CHUNK_PREFILL")`.
    @return Inteiro validado `>= 64`; padrão `CHUNK_PREFILL_FLASH_PADRAO` (`16384`).
    @throws ValueError Se o valor informado não for inteiro válido, for booleano ou for `< 64`.
    @llmdoc Promove o chunk padrão do Flash-Next para `16384` (paridade com Qwen4 e `prefill_mi300.py`:
            2× menos lançamentos GDN/HC/rocBLAS/QSA/MoE e 2× menos leituras HBM3 de `W13`/`W2` FP8 em 64k/128k).
    """
    bruto = os.environ.get("FLASH_CHUNK_PREFILL") if valor is None else valor
    if bruto is None:
        return CHUNK_PREFILL_FLASH_PADRAO
    if isinstance(bruto, bool):
        raise ValueError(f"FLASH_CHUNK_PREFILL inválido: {bruto!r} (esperado inteiro >= 64)")
    texto = str(bruto).strip()
    if texto == "":
        return CHUNK_PREFILL_FLASH_PADRAO
    try:
        num = int(texto)
    except ValueError as exc:
        raise ValueError(f"FLASH_CHUNK_PREFILL inválido: {bruto!r} (esperado inteiro >= 64)") from exc
    if num < 64:
        raise ValueError(f"FLASH_CHUNK_PREFILL inválido: {num} (esperado inteiro >= 64)")
    return num


def _interpretar_flash_chunk_prefill_preemptivo(valor: Any = None) -> int:
    """Interpreta `FLASH_CHUNK_PREFILL_PREEMPTIVO` em modo fail-loud para o chunk preemptivo A6 do Flash-Next.

    @param valor Valor explícito (`int`/`str`/`None`). Se `None`, lê `os.environ.get("FLASH_CHUNK_PREFILL_PREEMPTIVO")`.
    @return Inteiro validado múltiplo de `CHUNK_GDN_WY` (`64`) e `>= 64`; padrão `4096`.
    @throws ValueError Se o valor informado não for inteiro válido, for booleano, `< 64` ou não múltiplo de `64`.
    @llmdoc Aplicado dinamicamente apenas quando `ativos` está não vazio (prefill concorrente com decode),
            preservando `FLASH_CHUNK_PREFILL` (`16384`) com 0% de regressão de TTFT quando o motor está ocioso.
            O tamanho padrão `4096` já é pré-aquecido em `_preaquecer_roteamento_moe_prefill` no startup.
            O particionamento adaptativo (`4096` com decode concorrente vs `16384` ocioso) é uma troca
            intencional de justiça de latência sob carga (tolerância associativa `D-R28-4`); determinismo
            bit-a-bit sob carga variável pode ser forçado fixando `FLASH_CHUNK_PREFILL_PREEMPTIVO=16384`.
    """
    bruto = os.environ.get("FLASH_CHUNK_PREFILL_PREEMPTIVO") if valor is None else valor
    if bruto is None:
        return CHUNK_PREFILL_PREEMPTIVO_FLASH_PADRAO
    if isinstance(bruto, bool):
        raise ValueError(
            f"FLASH_CHUNK_PREFILL_PREEMPTIVO inválido: {bruto!r} "
            f"(esperado inteiro >= {CHUNK_GDN_WY} múltiplo de {CHUNK_GDN_WY})"
        )
    texto = str(bruto).strip()
    if texto == "":
        return CHUNK_PREFILL_PREEMPTIVO_FLASH_PADRAO
    try:
        num = int(texto)
    except ValueError as exc:
        raise ValueError(
            f"FLASH_CHUNK_PREFILL_PREEMPTIVO inválido: {bruto!r} "
            f"(esperado inteiro >= {CHUNK_GDN_WY} múltiplo de {CHUNK_GDN_WY})"
        ) from exc
    if num < CHUNK_GDN_WY or num % CHUNK_GDN_WY != 0:
        raise ValueError(
            f"FLASH_CHUNK_PREFILL_PREEMPTIVO inválido: {num} "
            f"(esperado inteiro >= {CHUNK_GDN_WY} múltiplo de {CHUNK_GDN_WY})"
        )
    return num


def _interpretar_flash_decode_passos_por_chunk_preemptivo(valor: Any = None) -> int:
    """Interpreta `FLASH_DECODE_PASSOS_POR_CHUNK_PREEMPTIVO` em modo fail-loud (`>= 1`, padrão `6`).

    @param valor Valor explícito (`int`/`str`/`None`). Se `None`, lê
                 `os.environ.get("FLASH_DECODE_PASSOS_POR_CHUNK_PREEMPTIVO")`.
    @return Inteiro validado `>= 1` indicando quantos passos de decode intercalar após cada chunk preemptivo.
    @throws ValueError Se o valor informado não for inteiro válido, for booleano ou for `< 1`.
    @llmdoc Evita inanição de requisições em decode concorrente durante prefills longos (`98k/154k`),
            permitindo fixar manualmente a razão decode/chunk (sobrescrevendo o orçamento adaptativo A6) sem
            impactar o caminho ocioso (`ativos` vazio).
    """
    bruto = os.environ.get("FLASH_DECODE_PASSOS_POR_CHUNK_PREEMPTIVO") if valor is None else valor
    if bruto is None:
        return DECODE_PASSOS_POR_CHUNK_PREEMPTIVO_FLASH_PADRAO
    if isinstance(bruto, bool):
        raise ValueError(
            f"FLASH_DECODE_PASSOS_POR_CHUNK_PREEMPTIVO inválido: {bruto!r} (esperado inteiro >= 1)"
        )
    texto = str(bruto).strip()
    if texto == "":
        return DECODE_PASSOS_POR_CHUNK_PREEMPTIVO_FLASH_PADRAO
    try:
        num = int(texto)
    except ValueError as exc:
        raise ValueError(
            f"FLASH_DECODE_PASSOS_POR_CHUNK_PREEMPTIVO inválido: {bruto!r} (esperado inteiro >= 1)"
        ) from exc
    if num < 1:
        raise ValueError(
            f"FLASH_DECODE_PASSOS_POR_CHUNK_PREEMPTIVO inválido: {num} (esperado inteiro >= 1)"
        )
    return num


def _interpretar_flash_a6_orcamento_decode_fracao(valor: Any = None) -> float:
    """Interpreta `FLASH_A6_ORCAMENTO_DECODE_FRACAO` em modo fail-loud (`[0.0, 4.0]`, padrão `0.45`).

    @param valor Valor explícito (`float`/`int`/`str`/`None`). Se `None`, lê
                 `os.environ.get("FLASH_A6_ORCAMENTO_DECODE_FRACAO")`.
    @return Float finito em `[0.0, 4.0]`; `0.0` desativa a adaptação por tempo e usa valor fixo de passos.
    @throws ValueError Se o valor for booleano, não-numérico, NaN/Inf ou fora de `[0.0, 4.0]`.
    @llmdoc Dimensiona dinamicamente a rajada de decode entre chunks preemptivos A6 para atingir orçamento
            alvo `fracao * dt_chunk_ms` (limitado a `[A6_PASSOS_DECODE_MIN_ADAPTATIVO_FLASH,
            A6_PASSOS_DECODE_MAX_ADAPTATIVO_FLASH]`), evitando quedas para `18-25 tok/s` em contextos longos.
    """
    bruto = os.environ.get("FLASH_A6_ORCAMENTO_DECODE_FRACAO") if valor is None else valor
    if bruto is None:
        return A6_ORCAMENTO_DECODE_FRACAO_FLASH_PADRAO
    if isinstance(bruto, bool):
        raise ValueError(
            f"FLASH_A6_ORCAMENTO_DECODE_FRACAO inválido: {bruto!r} (esperado número em [0.0, 4.0])"
        )
    texto = str(bruto).strip()
    if texto == "":
        return A6_ORCAMENTO_DECODE_FRACAO_FLASH_PADRAO
    try:
        val = float(texto)
    except ValueError as exc:
        raise ValueError(
            f"FLASH_A6_ORCAMENTO_DECODE_FRACAO inválido: {bruto!r} (esperado número em [0.0, 4.0])"
        ) from exc
    if not math.isfinite(val) or val < 0.0 or val > 4.0:
        raise ValueError(
            f"FLASH_A6_ORCAMENTO_DECODE_FRACAO fora do intervalo [0.0, 4.0]: {val}"
        )
    return val


def _interpretar_flash_max_ckpts_prefixo(valor: Any = None) -> int:
    """Interpreta `FLASH_MAX_CKPTS_PREFIXO` em modo fail-loud (inteiro `>= 0`, padrão `64`).

    @param valor Valor explícito (`int`/`str`/`None`). Se `None`, lê `os.environ.get("FLASH_MAX_CKPTS_PREFIXO")`.
    @return Inteiro `>= 0` (`0` desabilita multi-checkpoints periódicos/herdados).
    @throws ValueError Se o valor for booleano, não-inteiro ou negativo.
    @llmdoc Fail-loud alinhado aos demais parsers A6 (A4): evita mascarar configuração inválida em testes/medições.
    """
    bruto = os.environ.get("FLASH_MAX_CKPTS_PREFIXO") if valor is None else valor
    if bruto is None:
        return MAX_CKPTS_MULTI_FLASH_PADRAO
    if isinstance(bruto, bool):
        raise ValueError(f"FLASH_MAX_CKPTS_PREFIXO inválido: {bruto!r} (esperado inteiro >= 0)")
    texto = str(bruto).strip()
    if texto == "":
        return MAX_CKPTS_MULTI_FLASH_PADRAO
    try:
        num = int(texto)
    except ValueError as exc:
        raise ValueError(f"FLASH_MAX_CKPTS_PREFIXO inválido: {bruto!r} (esperado inteiro >= 0)") from exc
    if num < 0:
        raise ValueError(f"FLASH_MAX_CKPTS_PREFIXO inválido: {num} (esperado inteiro >= 0)")
    return num


def _interpretar_flash_max_ckpts_prefixo_mb(valor: Any = None) -> int:
    """Interpreta `FLASH_MAX_CKPTS_PREFIXO_MB` em modo fail-loud (inteiro `>= 0` MiB, padrão `2048`).

    @param valor Valor explícito (`int`/`str`/`None`). Se `None`, lê `os.environ.get("FLASH_MAX_CKPTS_PREFIXO_MB")`.
    @return Limite em MiB (`0` desabilita novas alocações de multi-checkpoints em RAM).
    @throws ValueError Se o valor for booleano, não-inteiro ou negativo.
    @llmdoc Impõe teto explícito de RAM para estados GDN+PLE únicos em `ckpts_prefixo` (A2), evitando crescimento
            sem orçamento fora do `CachePrefixoTier2RAM`.
    """
    bruto = os.environ.get("FLASH_MAX_CKPTS_PREFIXO_MB") if valor is None else valor
    if bruto is None:
        return MAX_BYTES_CKPTS_MULTI_FLASH_MB_PADRAO
    if isinstance(bruto, bool):
        raise ValueError(f"FLASH_MAX_CKPTS_PREFIXO_MB inválido: {bruto!r} (esperado inteiro >= 0)")
    texto = str(bruto).strip()
    if texto == "":
        return MAX_BYTES_CKPTS_MULTI_FLASH_MB_PADRAO
    try:
        num = int(texto)
    except ValueError as exc:
        raise ValueError(f"FLASH_MAX_CKPTS_PREFIXO_MB inválido: {bruto!r} (esperado inteiro >= 0)") from exc
    if num < 0:
        raise ValueError(f"FLASH_MAX_CKPTS_PREFIXO_MB inválido: {num} (esperado inteiro >= 0)")
    return num


def _assinatura_estados_ckpt(estados_cpu: Mapping[str, Any]) -> tuple[int, ...]:
    """Retorna assinatura de identidade dos tensores de `estados_cpu` para deduplicar aliases zero-copy (A1).

    @param estados_cpu Mapa `{nome: tensor}` armazenado em `CheckpointPrefixoMI300.estados_cpu`.
    @return Tupla ordenada dos `id(tensor)` dos estados do checkpoint.
    @llmdoc Checkpoints herdados sem cópia (`clonar_estados=False`) partilham exatamente os mesmos objetos tensor
            e portanto a mesma assinatura, ocupando 0 bytes extras de RAM.
    """
    return tuple(id(v) for _, v in sorted(estados_cpu.items()))


def _estimar_bytes_estados_ckpt(estados_cpu: Mapping[str, Any], chaves: set[str] | None = None) -> int:
    """Estima o tamanho em bytes dos tensores de um mapa de estados GDN+PLE (A2).

    @param estados_cpu Mapa `{nome: tensor}` de estados recorrentes.
    @param chaves Subconjunto opcional de chaves a contabilizar (`None` = todas).
    @return Quantidade total de bytes (`int >= 0`).
    @llmdoc Usa `numel() * element_size()` quando disponível para contabilizar o orçamento `FLASH_MAX_CKPTS_PREFIXO_MB`.
    """
    total = 0
    for nome_est, tensor in estados_cpu.items():
        if chaves is not None and nome_est not in chaves:
            continue
        fn_numel = getattr(tensor, "numel", None)
        fn_elem = getattr(tensor, "element_size", None)
        if callable(fn_numel) and callable(fn_elem):
            total += int(fn_numel()) * int(fn_elem())
    return total


def _interpretar_flash_qsa_folga_paginas(valor: Any = None) -> int:
    """Interpreta `FLASH_QSA_FOLGA_PAGINAS` em modo fail-loud para reserva oportunista de páginas QSA.

    @param valor Valor explícito (`int`/`str`/`None`). Se `None`, lê `os.environ.get("FLASH_QSA_FOLGA_PAGINAS")`.
    @return Inteiro validado `>= 0`; padrão `FOLGA_PAGINAS_QSA_CRESCIMENTO_PADRAO` (`32`).
    @throws ValueError Se o valor informado não for inteiro válido ou for negativo (ou booleano).
    @llmdoc Fail-loud alinhado a `_interpretar_flag_bool_flash` e `_interpretar_flash_moe_f32_lote_max_l`:
            valores inválidos como `"off"` ou `"false"` levantam `ValueError` em vez de ativar `32` em silêncio.
    """
    bruto = os.environ.get("FLASH_QSA_FOLGA_PAGINAS") if valor is None else valor
    if bruto is None:
        return FOLGA_PAGINAS_QSA_CRESCIMENTO_PADRAO
    if isinstance(bruto, bool):
        raise ValueError(f"FLASH_QSA_FOLGA_PAGINAS inválido: {bruto!r} (esperado inteiro >= 0)")
    texto = str(bruto).strip()
    if texto == "":
        return FOLGA_PAGINAS_QSA_CRESCIMENTO_PADRAO
    try:
        num = int(texto)
    except ValueError as exc:
        raise ValueError(f"FLASH_QSA_FOLGA_PAGINAS inválido: {bruto!r} (esperado inteiro >= 0)") from exc
    if num < 0:
        raise ValueError(f"FLASH_QSA_FOLGA_PAGINAS inválido: {num} (esperado inteiro >= 0)")
    return num


def _interpretar_flash_moe_f32_lote_max_l(valor: Any = None) -> int:
    """Interpreta o teto `FLASH_MOE_F32_LOTE_MAX_L` para despacho Best-of-Both do MoE F32 em lote.

    @param valor Valor explícito (`int`/`str`/`None`). Se `None`, lê `os.environ.get("FLASH_MOE_F32_LOTE_MAX_L")`.
    @return Inteiro validado em `[0, 32]` (`MAX_L_DEC_FLASH`); padrão `8` (`FLASH_MOE_F32_LOTE_MAX_L_PADRAO`).
    @throws ValueError Se o valor informado não for inteiro válido ou estiver fora de `[0, 32]`.
    @llmdoc Best-of-Both validado em silício MI300X (`rocprofv3 B=8`): em `L <= 8` (`B=2`, `T=8` e drafts `d2/d3`
            de `B=4/8`), `sn40_sk5 + down_scatter_n64_f32` é 2.3x mais rápido que `sk4_fp8 + down_scatter_fp8`;
            em `L = 32`, `sk4_fp8 + down_scatter_fp8` vence `sn20_sk5 + n128_f32`. Aceita `0..32` (tipicamente
            `0`, `8`, `16` ou `32`) para A/B limpo com validação fail-loud.
    """
    bruto = os.environ.get("FLASH_MOE_F32_LOTE_MAX_L") if valor is None else valor
    if bruto is None:
        return FLASH_MOE_F32_LOTE_MAX_L_PADRAO
    if isinstance(bruto, bool):
        raise ValueError(
            f"FLASH_MOE_F32_LOTE_MAX_L inválido: {bruto!r} (esperado inteiro em [0, {MAX_L_DEC_FLASH}])"
        )
    texto = str(bruto).strip()
    if texto == "":
        return FLASH_MOE_F32_LOTE_MAX_L_PADRAO
    try:
        num = int(texto)
    except ValueError as exc:
        raise ValueError(
            f"FLASH_MOE_F32_LOTE_MAX_L inválido: {bruto!r} (esperado inteiro em [0, {MAX_L_DEC_FLASH}])"
        ) from exc
    if num < 0 or num > MAX_L_DEC_FLASH:
        raise ValueError(
            f"FLASH_MOE_F32_LOTE_MAX_L={num} fora do intervalo permitido [0, {MAX_L_DEC_FLASH}]"
        )
    return num


def _decidir_pular_n5_hipgraph(
    *,
    min_b: int,
    exigir: bool,
    lib_flash_decode: Any,
    valor_env: Any = None,
) -> tuple[bool, bool]:
    """Decide se o boot rápido deve omitir a montagem/captura dos 6 grafos N5 `persistente.hsaco`.

    @param min_b Valor efetivo de `FLASH_HIPGRAPH_MIN_B` (`0` ou `1/2/4/8`).
    @param exigir Valor efetivo de `FLASH_HIPGRAPH_EXIGIR`.
    @param lib_flash_decode Biblioteca `flash_decode_aux.so` carregada (ou `None` se ausente).
    @param valor_env Valor explícito opcional para `FLASH_PULAR_N5_HIPGRAPH` (se `None`, lê o ambiente).
    @return Tupla `(flag_pular_n5, modo_pular_n5_efetivo)`.
    @throws ValueError Se `FLASH_PULAR_N5_HIPGRAPH` contiver literal booleano inválido.
    @llmdoc Padrão de `FLASH_PULAR_N5_HIPGRAPH` é `True` quando `min_b == 1` e `exigir == True` (boot rápido
            de ~415 s para ~90-110 s), e `False` quando `exigir == False` (preservando fallback instantâneo a
            `persistente.hsaco` sem surpresas). Só ativa `modo_pular_n5_efetivo=True` quando `lib_flash_decode`
            foi carregado, `min_b == 1` e `flag_pular_n5 == True`; em `min_b == 0`, `min_b > 1` ou
            `FLASH_PULAR_N5_HIPGRAPH=0`, o boot com `persistente.hsaco` permanece 100% idêntico.
    """
    padrao_pular = bool(int(min_b) == 1 and bool(exigir))
    flag_pular = _interpretar_flag_bool_flash("FLASH_PULAR_N5_HIPGRAPH", valor=valor_env, padrao=padrao_pular)
    modo_efetivo = bool(lib_flash_decode is not None and int(min_b) == 1 and flag_pular)
    return flag_pular, modo_efetivo


def _configurar_assinaturas_flash_decode(lib: Any) -> int:
    """Valida a ABI v8 unificada e configura as 39 assinaturas `ctypes` obrigatórias de `flash_decode_aux.so` (fail-loud).

    @param lib Objeto `ctypes.CDLL` (ou equivalente de teste) carregado de `flash_decode_aux.so`.
    @return Versão da ABI confirmada (`FLASH_DECODE_ABI_VERSAO == 8`).
    @throws RuntimeError Se qualquer símbolo obrigatório estiver ausente ou a versão ABI divergir.
    @llmdoc Mantém correspondência estrita 1:1 com `kernels/gfx942/flash_decode.hip`, incluindo
            `ctypes.c_int32` assinado para `rope_desl` em `mk_fn_qsa_batched_bf16` (suportando `eh_longo < 0`
            para QSA denso 1-pass `T6-Flash` em `B=1`), PODA-2 INT8 (`mk_fn_lm_head_poda2_argmax_bf16`), MoE FP8 fundido
            `sn40_sk5`/`down_scatter_n64_f32` (`B=1`), MoE FP8 F32 em lote (`sn40_sk5`/`sn20_sk5` + `down_scatter_n64_f32`/`n128_f32`
            para `L > 4`, ABI v5), os micro-kernels do Mega-Grafo único `B=1` e Greedy Batched `1 <= B <= 8`,
            os kernels de `lm_head` BF16 (`1 <= L <= 32`) + amostragem Leviathan `δ = 0` em GPU (ABI v6),
            GDN Deferred Register-Replay (ABI v7) e o prólogo MTP3 fundido (`mk_fn_draft_prologo_embed_norms_bf16`, ABI v8).
    """
    ausentes = [nome for nome in SIMBOLOS_FLASH_DECODE_ABI_V8 if not hasattr(lib, nome)]
    if ausentes:
        raise RuntimeError(
            f"flash_decode_aux.so incompatível: símbolos ausentes para ABI v{FLASH_DECODE_ABI_VERSAO}: {ausentes}"
        )

    lib.mk_fn_decode_abi_versao.argtypes = []
    lib.mk_fn_decode_abi_versao.restype = ctypes.c_uint32
    abi = int(lib.mk_fn_decode_abi_versao())
    if abi != FLASH_DECODE_ABI_VERSAO:
        raise RuntimeError(
            f"flash_decode_aux.so com ABI v{abi}, esperado v{FLASH_DECODE_ABI_VERSAO}; recompile flash_decode_aux.hip"
        )

    p = ctypes.c_void_p
    i = ctypes.c_int
    i32 = ctypes.c_int32

    assinaturas: dict[str, list[Any]] = {
        "mk_fn_embed_hc_expand_bf16": [p, p, p, i, p],
        "mk_fn_embed_gather_bf16": [p, p, p, i, p],
        "mk_fn_hc_norm_down_silu_bf16": [p] * 6 + [i, p],
        "mk_fn_hc_up_mix_inject_bf16": [p] * 7 + [i, p],
        "mk_fn_gemma_rmsnorm_bf16": [p] * 3 + [i, i, p],
        "mk_fn_draft_somar_h_e_bf16": [p] * 3 + [i, p],
        "mk_fn_ple_hash_gather_batched_bf16": [p] * 7 + [i, i, p],
        "mk_fn_ple_decode_batched_bf16": [p] * 10 + [i, i, i, p],
        "mk_fn_gdn_passo_batched_bf16": [p] * 10 + [i, i, i, i, p],
        "mk_fn_qsa_batched_bf16": [p] * 22 + [i32, i32] + [i] * 6 + [p],
        "mk_fn_moe_rotear_agrupar": [p] * 7 + [i, i, p],
        "mk_fn_moe_shared_silu_e_quant_a_bf16": [p] * 5 + [i, i, p],
        "mk_fn_moe_rotear_silu_quant_a": [p] * 12 + [i, i, i, p],
        "mk_fn_moe_decode_gate_up_indireto_fp8": [p] * 11 + [i, p],
        "mk_fn_moe_decode_gate_up_sn40_sk5_f32_fp8": [p] * 10 + [i, p],
        "mk_fn_moe_decode_down_scatter_n64_f32_fp8": [p] * 9 + [i, p],
        "mk_fn_moe_decode_gate_up_f32_lote_fp8": [p] * 10 + [i, p],
        "mk_fn_moe_decode_down_scatter_f32_lote_fp8": [p] * 9 + [i, p],
        "mk_fn_moe_decode_down_scatter_rotas_fp8": [p] * 10 + [i, p],
        "mk_fn_moe_shared_down_reduce_hc_injetar_bf16": [p] * 7 + [i, i, p],
        "mk_fn_out_proj_hc_injetar_bf16": [p] * 4 + [i, p],
        "mk_fn_gemm_skinny_bf16": [p] * 3 + [i, i, i, p],
        "mk_fn_gemm_skinny_duplo_bf16": [p] * 5 + [i, i, i, i, p],
        "mk_fn_lm_head_argmax_bf16": [p] * 5 + [i, i, p],
        "mk_fn_lm_head_poda2_argmax_bf16": [p] * 10 + [i, i, p],
        "mk_fn_commit_rollback_batched": [p] * 7 + [i] * 9 + [p],
        "mk_fn_selecionar_raiz_draft_batched": [p] * 5 + [i, i, p],
        "mk_fn_verificar_greedy_preparar_draft_b1": [p] * 7 + [i, p],
        "mk_fn_empacotar_saida_megagrafo_b1": [p] * 4 + [i, p],
        "mk_fn_verificar_greedy_preparar_draft_batched": [p] * 7 + [i, i, p],
        "mk_fn_empacotar_saida_megagrafo_batched": [p] * 4 + [i, i, p],
        "mk_fn_lm_head_logits_bf16": [p] * 4 + [i, i, p],
        "mk_fn_amostrar_leviathan_preparar_draft_b1": [p] * 12 + [i, i, p],
        "mk_fn_amostrar_leviathan_preparar_draft_lote": [p] * 13 + [i, i, i, p],
        "mk_fn_gdn_passo_fundido_replay_bf16": [p] * 12 + [i] * 5 + [p],
        "mk_fn_gdn_commit_replay_slots": [p] * 5 + [i] * 4 + [p],
        "mk_fn_commit_conv_e_marcar_replay_batched": [p] * 8 + [i] * 8 + [p],
        "mk_fn_draft_prologo_embed_norms_bf16": [p] * 7 + [i, p],
    }
    for nome_fn, argtypes in assinaturas.items():
        fn = getattr(lib, nome_fn)
        fn.argtypes = argtypes
        fn.restype = ctypes.c_int
    # Export opcional Ciclo 5B + presence_penalty nativo em GPU (retrocompatível com ABI v8: configurado quando presente no `.so`).
    assinaturas_opcionais_c5b: dict[str, list[Any]] = {
        "mk_fn_out_proj_hc_injetar_sk2_bf16": [p] * 5 + [i, p],
        "mk_fn_aplicar_presence_penalty_lote_bf16": [p] * 6 + [i] * 4 + [p],
        "mk_fn_marcar_presenca_aceitos_lote": [p] * 4 + [i] * 5 + [p],
        "mk_fn_lm_head_poda2_topk_logits_bf16": [p] * 18 + [i, i, p, i, i, i, i, p],
        "mk_fn_ple_hash_gather_hibrido_batched_bf16": [p] * 8 + [ctypes.c_uint64, ctypes.c_uint64, i, i, p],
        "mk_fn_qsa_batched_cauda_bf16": [p] * 22 + [i32, i32] + [i] * 6 + [p, i, p],
    }
    for nome_fn, argtypes in assinaturas_opcionais_c5b.items():
        if hasattr(lib, nome_fn):
            fn = getattr(lib, nome_fn)
            fn.argtypes = argtypes
            fn.restype = ctypes.c_int
    return abi


def _carregar_lib_flash_decode(
    pasta_core: Path,
    *,
    caminho_explicito: Path | None = None,
    exigir: bool = False,
    log: Any = None,
) -> tuple[Any | None, Path | None, int]:
    """Localiza, carrega e valida `flash_decode_aux.so` (ABI v8 unificada: `FLASH_DECODE_ABI_VERSAO=8`, 39 símbolos) para o caminho HIP Graph Occ=4.

    @param pasta_core Diretório `pasta_core` do motor (`gfx942-core`).
    @param caminho_explicito Caminho opcional prioritário sobre os padrões.
    @param exigir Se `True`, falha explicitamente (`FileNotFoundError`) se nenhum `.so` for encontrado.
    @param log Callback opcional de log.
    @return Tupla `(lib, caminho_encontrado, versao_abi)` ou `(None, None, 0)` se ausente e `exigir=False`.
    @throws FileNotFoundError Se `exigir=True` (ou `FLASH_DECODE_SO` apontar para caminho inexistente) e não houver `.so`.
    @throws RuntimeError Se o `.so` encontrado possuir ABI incompatível ou símbolos ausentes (sempre fail-loud).
    @llmdoc Valida estritamente a ABI v8 unificada (`FLASH_DECODE_ABI_VERSAO=8`, 39 símbolos `SIMBOLOS_FLASH_DECODE_ABI_V8`).
            Ordem de busca segura (sem diretórios compartilhados em `/tmp`): `FLASH_DECODE_SO` explícito ->
            `caminho_explicito` -> `pasta_core/flash_decode_aux.so` -> `CAMINHO_FLASH_DECODE_SO_PADRAO`.
    """
    env_so = os.environ.get("FLASH_DECODE_SO", "").strip()
    if env_so:
        p_env = Path(env_so)
        if not p_env.is_file():
            raise FileNotFoundError(f"FLASH_DECODE_SO não encontrado: {p_env}")
        lib = ctypes.CDLL(str(p_env))
        abi = _configurar_assinaturas_flash_decode(lib)
        return lib, p_env, abi

    candidatos: list[Path] = []
    if caminho_explicito is not None:
        candidatos.append(Path(caminho_explicito))
    candidatos.extend(
        [
            Path(pasta_core) / "flash_decode.so",
            CAMINHO_FLASH_DECODE_SO_PADRAO,
        ]
    )
    vistos: set[str] = set()
    for cand in candidatos:
        chave = str(cand)
        if chave in vistos:
            continue
        vistos.add(chave)
        if cand.is_file():
            lib = ctypes.CDLL(str(cand))
            abi = _configurar_assinaturas_flash_decode(lib)
            if log is not None:
                log(
                    f"[motor] flash_decode_aux.so carregado: {cand} "
                    f"(ABI v{abi}, {len(SIMBOLOS_FLASH_DECODE_ABI_V8)} símbolos)"
                )
            return lib, cand, abi

    if exigir:
        raise FileNotFoundError(
            f"flash_decode_aux.so ausente (procurado em {[str(c) for c in candidatos]})"
        )
    if log is not None:
        log("[motor] flash_decode_aux.so ausente; todos os buckets seguirão em persistente.hsaco.")
    return None, None, 0


def _verificar_chamada_flash_hip(rc: int, nome: str) -> None:
    """Falha explicitamente se uma chamada a `flash_decode_aux.so` retornar código diferente de zero.

    @param rc Código inteiro retornado pela função `extern "C"`.
    @param nome Nome da função invocada para diagnóstico claro.
    @return None
    @throws RuntimeError Se `rc != 0`.
    @llmdoc Fail-loud imediato em argumentos inválidos (`-1`) ou erros `hipError_t`.
    """
    if int(rc) != 0:
        raise RuntimeError(f"{nome} falhou com código HIP {rc}")


class TabelaPLEHostRegistrada:
    """Mantém a tabela PLE Engram FP8 (`47,68 GiB`) em modo puro RAM zero-copy ou híbrido `HBM3 + RAM` (`0-ULP`).

    @llmdoc Usa `mmap.mmap(-1, bytes)` durante a leitura paralela dos 128 shards `.safetensors`. Em seguida, pode:
            (a) registrar `100%` em RAM (`registrar_gpu()`) para `persistente.hsaco` ou `FLASH_PLE_MODO=ram`; ou
            (b) promover um prefixo alinhado `[0, linhas_hbm3)` (`0..100%` da PLE) para um tensor contíguo na HBM3,
                registrar via `hipHostRegisterMapped` apenas a cauda restante `[linhas_hbm3, total_linhas)` e liberar
                as páginas físicas de RAM do prefixo promovido via `madvise(MADV_DONTNEED)`.
    """

    def __init__(self, total_linhas: int, colunas: int = PLE_COLUNAS) -> None:
        """Aloca a região `mmap` anônima page-aligned para a tabela PLE completa.

        @param total_linhas Total de linhas físicas da tabela PLE (320.001.536 no Qwen3.8-Flash-Next).
        @param colunas Número de bytes FP8 por linha (160).
        @return None
        @throws ValueError Se dimensões forem inválidas.
        @llmdoc O registro HIP ou promoção híbrida HBM3 ocorre após o preenchimento dos shards.
        """
        if total_linhas <= 0 or colunas <= 0:
            raise ValueError(f"Dimensões PLE inválidas: ({total_linhas}, {colunas})")
        self.total_linhas = int(total_linhas)
        self.colunas = int(colunas)
        self.total_bytes = self.total_linhas * self.colunas
        self._mm = mmap.mmap(-1, self.total_bytes, access=mmap.ACCESS_WRITE)
        self._visao = memoryview(self._mm)
        self._array_u8 = np.frombuffer(self._mm, dtype=np.uint8).reshape(self.total_linhas, self.colunas)
        self._ptr_host = int(self._array_u8.ctypes.data)
        self._ptr_host_registrado: int = 0
        self._bytes_host_registrados: int = 0
        self._ptr_device: int | None = None
        self._tensor_hbm3: Any = None
        self.linhas_hbm3: int = 0
        self._ram_prefixo_liberada: bool = False
        self.ultimo_erro_madvise: str | None = None
        self._lib_hip: Any = None
        self._registrado = False
        self._fechado = False

    @property
    def array_u8(self) -> np.ndarray:
        """Devolve a visão NumPy gravável `[total_linhas, colunas]` `uint8` sobre o `mmap` íntegro.

        @return Array NumPy 2D `uint8` apontando para o buffer `mmap`.
        @throws RuntimeError Se a tabela estiver fechada ou se o prefixo em RAM já foi descartado via `MADV_DONTNEED`.
        @llmdoc Usado no carregamento dos 128 shards PLE e no modo 100% RAM; falha alto se acessado após `MADV_DONTNEED`.
        """
        if self._fechado:
            raise RuntimeError("Tabela PLE já fechada")
        if self._ram_prefixo_liberada:
            raise RuntimeError(
                "Prefixo de RAM da tabela PLE foi descartado via MADV_DONTNEED no modo híbrido; "
                "array_u8 completo na CPU não está disponível"
            )
        return self._array_u8

    @property
    def ponteiro_hbm3(self) -> int:
        """Retorna o ponteiro device U64 do prefixo PLE residente em HBM3 (`0` quando em modo 100% RAM)."""
        if self._fechado or self._tensor_hbm3 is None or self.linhas_hbm3 <= 0:
            return 0
        return int(self._tensor_hbm3.data_ptr())

    @property
    def ponteiro_device_cauda(self) -> int:
        """Retorna o ponteiro device U64 da cauda PLE em RAM zero-copy (`0` quando `100%` da PLE está em HBM3)."""
        if self._fechado:
            raise RuntimeError("Tabela PLE já fechada")
        if self.linhas_hbm3 >= self.total_linhas:
            return 0
        if not self._registrado or not self._ptr_device:
            raise RuntimeError("Cauda da tabela PLE do host não está registrada na GPU")
        return int(self._ptr_device)

    @property
    def bytes_hbm3(self) -> int:
        """Total de bytes da PLE residentes em HBM3."""
        return int(self.linhas_hbm3) * int(self.colunas)

    @property
    def bytes_ram_ativos(self) -> int:
        """Total de bytes físicos da PLE mantidos em RAM do host após eventual `MADV_DONTNEED` confirmado do prefixo."""
        if self._ram_prefixo_liberada:
            return max(0, self.total_linhas - self.linhas_hbm3) * self.colunas
        return self.total_bytes

    @property
    def ponteiro_device(self) -> int:
        """Retorna o ponteiro device único da tabela inteira (`100%` RAM ou `100%` HBM3).

        @return Endereço U64 válido em dispositivo cobrindo todas as linhas `[0, total_linhas)`.
        @throws RuntimeError Se em modo híbrido parcial (`0 < linhas_hbm3 < total_linhas`), não registrada ou fechada.
        @llmdoc Falha alto no modo híbrido parcial para impedir que chamadores legados leiam a cauda deslocada da linha 0.
        """
        if self._fechado:
            raise RuntimeError("Tabela PLE já fechada")
        if 0 < self.linhas_hbm3 < self.total_linhas:
            raise RuntimeError(
                "TabelaPLEHostRegistrada em modo híbrido parcial não possui ponteiro_device único; "
                "use ponteiro_hbm3 e ponteiro_device_cauda"
            )
        if self.linhas_hbm3 >= self.total_linhas and self._tensor_hbm3 is not None:
            return int(self._tensor_hbm3.data_ptr())
        if not self._registrado or not self._ptr_device:
            raise RuntimeError("Tabela PLE do host não está registrada na GPU")
        return self._ptr_device

    def _registrar_faixa_host_hip(self, ptr_host: int, nbytes: int) -> int:
        """Registra `[ptr_host, ptr_host + nbytes)` page-aligned no runtime HIP via `hipHostRegisterMapped`."""
        caminho_hip = _localizar_libamdhip64()
        lib = ctypes.CDLL(str(caminho_hip))
        lib.hipHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        lib.hipHostRegister.restype = ctypes.c_int
        lib.hipHostGetDevicePointer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
        lib.hipHostGetDevicePointer.restype = ctypes.c_int
        lib.hipHostUnregister.argtypes = [ctypes.c_void_p]
        lib.hipHostUnregister.restype = ctypes.c_int

        rc = int(lib.hipHostRegister(ctypes.c_void_p(ptr_host), ctypes.c_size_t(nbytes), 2))
        if rc != 0:
            raise RuntimeError(f"hipHostRegister falhou para tabela PLE ({nbytes} B): código HIP {rc}")
        alias = ctypes.c_void_p()
        rc_alias = int(lib.hipHostGetDevicePointer(ctypes.byref(alias), ctypes.c_void_p(ptr_host), 0))
        if rc_alias != 0 or not alias.value:
            lib.hipHostUnregister(ctypes.c_void_p(ptr_host))
            raise RuntimeError(f"hipHostGetDevicePointer falhou para tabela PLE: código HIP {rc_alias}")

        self._lib_hip = lib
        self._ptr_host_registrado = int(ptr_host)
        self._bytes_host_registrados = int(nbytes)
        self._ptr_device = int(alias.value)
        self._registrado = True
        return self._ptr_device

    def registrar_gpu(self) -> int:
        """Registra `100%` da região `mmap` no runtime HIP com `hipHostRegisterMapped` (modo puro RAM).

        @return Ponteiro de dispositivo U64.
        @throws RuntimeError Se `hipHostRegister` ou `hipHostGetDevicePointer` retornarem erro.
        @llmdoc Usa `hipHostRegisterMapped = 2` sobre todo o buffer quando `linhas_hbm3 == 0`.
        """
        if self._fechado:
            raise RuntimeError("Tabela PLE já fechada")
        if self._registrado and self._ptr_device:
            return self._ptr_device
        return self._registrar_faixa_host_hip(self._ptr_host, self.total_bytes)

    def configurar_hibrido_hbm3(
        self,
        torch_mod: Any,
        linhas_hbm3_alvo: int,
        *,
        liberar_ram_promovida: bool = True,
    ) -> tuple[int, int]:
        """Promove `[0, linhas_hbm3)` para HBM3, registra a cauda `[linhas_hbm3, total_linhas)` e libera RAM promovida.

        @param torch_mod Módulo `torch` ativo em ROCm.
        @param linhas_hbm3_alvo Quantidade desejada de linhas em HBM3 (`0..total_linhas`).
        @param liberar_ram_promovida Se `True`, chama `madvise(MADV_DONTNEED)` no prefixo promovido para devolver RSS.
        @return Tupla `(linhas_hbm3_efetivas, linhas_ram_restantes)`.
        @throws RuntimeError Se a tabela já estiver registrada/fechada ou o registro HIP da cauda falhar.
        @llmdoc Alinha `linhas_hbm3` (quando parcial) a `PLE_ALINHAMENTO_LINHAS_HBM3` (`131.072` linhas = `20 MiB`),
                garantindo alinhamento exato a páginas de `4 KiB` e `2 MiB` THP tanto para `hipHostRegister` da cauda
                quanto para `MADV_DONTNEED` do prefixo. Copia em fatias pinned de `256 MiB` (zero pico extra de RAM/VRAM).
        """
        if self._fechado:
            raise RuntimeError("Tabela PLE já fechada")
        if self._registrado:
            raise RuntimeError("Tabela PLE já registrada no HIP antes de configurar_hibrido_hbm3")

        alvo = max(0, min(int(linhas_hbm3_alvo), self.total_linhas))
        if 0 < alvo < self.total_linhas:
            alvo = (alvo // PLE_ALINHAMENTO_LINHAS_HBM3) * PLE_ALINHAMENTO_LINHAS_HBM3

        if alvo <= 0:
            self.linhas_hbm3 = 0
            self._tensor_hbm3 = None
            self.registrar_gpu()
            return 0, self.total_linhas

        tensor_gpu = torch_mod.empty((alvo, self.colunas), dtype=torch_mod.uint8, device="cuda:0")
        linhas_fatia = max(1, (256 * 1024 * 1024) // self.colunas)
        buf_pin = torch_mod.empty((min(alvo, linhas_fatia), self.colunas), dtype=torch_mod.uint8, pin_memory=True)
        np_pin = buf_pin.numpy()
        for ini in range(0, alvo, linhas_fatia):
            fim = min(alvo, ini + linhas_fatia)
            n_f = fim - ini
            np.copyto(np_pin[:n_f], self._array_u8[ini:fim])
            tensor_gpu[ini:fim].copy_(buf_pin[:n_f], non_blocking=False)
        del np_pin, buf_pin
        torch_mod.cuda.synchronize()

        self._tensor_hbm3 = tensor_gpu
        self.linhas_hbm3 = alvo
        bytes_hbm3 = alvo * self.colunas
        linhas_ram = self.total_linhas - alvo

        if linhas_ram > 0:
            self._registrar_faixa_host_hip(self._ptr_host + bytes_hbm3, linhas_ram * self.colunas)
        else:
            self._ptr_device = int(tensor_gpu.data_ptr())

        if liberar_ram_promovida and bytes_hbm3 > 0 and os.name == "posix":
            try:
                libc = ctypes.CDLL("libc.so.6", use_errno=True)
                libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                libc.madvise.restype = ctypes.c_int
                rc_madv = int(libc.madvise(ctypes.c_void_p(self._ptr_host), ctypes.c_size_t(bytes_hbm3), 4))
                if rc_madv == 0:
                    self._ram_prefixo_liberada = True
                    self.ultimo_erro_madvise = None
                else:
                    err_no = ctypes.get_errno()
                    self._ram_prefixo_liberada = False
                    self.ultimo_erro_madvise = f"rc={rc_madv}, errno={err_no}"
            except Exception as exc:
                self._ram_prefixo_liberada = False
                self.ultimo_erro_madvise = f"{type(exc).__name__}: {exc}"
        return alvo, linhas_ram

    def fechar(self) -> None:
        """Desregistra eventual cauda do HIP, libera o tensor HBM3 e fecha o `mmap` do host.

        @return None
        @llmdoc Seguro para chamada repetida; usa exatamente `_ptr_host_registrado` passado a `hipHostRegister`.
        """
        if self._fechado:
            return
        if self._registrado and self._lib_hip is not None and self._ptr_host_registrado:
            try:
                self._lib_hip.hipHostUnregister(ctypes.c_void_p(self._ptr_host_registrado))
            finally:
                self._registrado = False
                self._ptr_device = None
                self._ptr_host_registrado = 0
                self._bytes_host_registrados = 0
        self._tensor_hbm3 = None
        self.linhas_hbm3 = 0
        try:
            del self._array_u8
        except AttributeError:
            pass
        try:
            self._visao.release()
        except Exception:
            pass
        try:
            self._mm.close()
        finally:
            self._fechado = True


def _construir_grafo_mtp3_t4(
    *,
    requests: int = 1,
    paginas_qsa: int,
    colunas_qsa: int,
    max_seq_len: int,
    rope_posicoes: int,
    slots_estado: int = 11,
    validar_estrutura: bool = False,
) -> Any:
    """Constrói o grafo N5 completo da receita campeã (`B in (1,2,4,8), T=4` + MTP3 3 drafts + PODA-2 + MoE agrupado).

    @param requests Tamanho do lote simultâneo `B` (`1, 2, 4` ou `8`; `M = 4*B`).
    @param paginas_qsa Número total de páginas de 16 tokens no pool KV QSA (ex.: 65536).
    @param colunas_qsa Colunas por requisição na `block_table` (ex.: 16384 = 262.144 / 16).
    @param max_seq_len Comprimento máximo de contexto para bucket do seletor QSA (<= 262144).
    @param rope_posicoes Linhas na tabela RoPE `cos_cache`/`sin_cache` (ex.: 262144).
    @param slots_estado Número total de slots nos pools GDN/PLE (`vagas + dummies`, padrão 11).
    @param validar_estrutura Se True, executa validador estrutural Python (o C++ `admitir_composto` valida sempre).
    @return Instância `Grafo` pronta para captura no `BackendHIPCapturado` em `fixo_2_por_mp` (608 CTAs).
    @throws ValueError Se qualquer parâmetro violar os contratos U2/U3/U4/U5/U6.
    @llmdoc Ativa a receita campeã gfx942 completa: HC GSU/fusões/combine_norma/up_misturar, PLE pacote + spec (5,12),
            GDN densa_larga + fatias + z_tardio + p4_conv_epilogo (em `M<=32`) + atualizar_t4_fundido + gdn_g2, QSA
            split + seletor intercalado (`seletor_partes=4` em `B<=4`, `0` em `B>=8`) + pooling_unico + draft U4b,
            MoE R78/agrupado (`M>=12`, onda única `Q=60` em `M=32`)/M4/onda/onda12/fusões/conferência/equilíbrio +
            `rotear_partes=5` (`B>=2`), e `saida=True` com 3 passadas draft MTP e cabeça `PODA-2` em 608 faixas P4.
    """
    os.environ.setdefault("MK_ALVO_GPU", "gfx942")
    from runtime import gdn_composto_u3_mi300 as u3
    from runtime import moe_composto_u5_mi300 as u5
    from runtime import norma_hc_atom_mi300 as u2
    from runtime.passo_composto_r33_mi300 import grafo_passo_composto

    B = int(requests)
    M = B * T_PASSO_MTP
    plano_qsa_base = dict(
        paginas=paginas_qsa,
        colunas=colunas_qsa,
        max_seq_len=max_seq_len,
        rope_posicoes=rope_posicoes,
        rope_tabela="bf16",
        mrope_secoes=(11, 11, 10),
        mrope_interleaved=True,
        posicoes_eixos=3,
        kv_splits=64,
        block_n=64,
        norma_peso="bf16",
        indexer_norma="op7",
        atencao_split=True,
        seletor_score_tarefas=True,
        score_intercalado=True,
        indexer_primeiro=True,
        qkv_apos_indexer=True,
        pooling_unico=True,
        gate_fundido=True,
        fusoes=True,
        seletor_partes=4,
    )
    split_agrupar_target = {1: 1, 2: 2, 4: 3, 8: 5}.get(B, 5 if B >= 8 else 1)
    reduzir_agrupar_target = 4 if B >= 8 else 2
    # Ciclo 3: `seletor_partes=4` (perfil campeão gfx942 `_TD`) mantém `max_pais=608` em B=1/2/4 (M=4/8/16).
    # Em B=8 (M=32) já há 32 CTAs de seletor por camada; dividir em 4 partes quadruplicaria leituras de `scores`
    # (+1.296 tarefas redundantes) e elevaria `max_pais` de 770 para 818, então mantemos 0 em B>=8.
    seletor_partes_b = 4 if B <= 4 else 0
    plano_qsa_target = dict(
        plano_qsa_base,
        posicoes_passo=M,
        score_faixa=4096,
        score_intercalado_bloco=512,
        seletor_partes=seletor_partes_b,
        split_agrupar=split_agrupar_target,
        reduzir_agrupar=reduzir_agrupar_target,
        norma_rope_agrupar=True,
    )
    # Frente 4B: agrupamento QSA unificado em todos os B (1, 2, 4, 8) — score_faixa=4096 (<=512 pais WAR),
    # norma_rope_agrupar=True e split_agrupar/reduzir_agrupar sob PAIS_MAXIMOS=1024 — habilitando
    # atencao_split + gate_fundido + score paralelo em todas as 3 passadas do draft (δ=0).
    planos_qsa_draft = tuple(
        dict(
            plano_qsa_base,
            posicoes_passo=(M if k == 0 else B),
            atencao_split=True,
            gate_fundido=True,
            split_agrupar=(split_agrupar_target if k == 0 else (1 if B == 1 else 2)),
            reduzir_agrupar=(reduzir_agrupar_target if k == 0 else 1),
            seletor_score_tarefas=True,
            score_intercalado=True,
            score_faixa=4096,
            score_intercalado_bloco=512,
            seletor_partes=seletor_partes_b,
            norma_rope_agrupar=True,
        )
        for k in range(PASSOS_DRAFT_MTP)
    )

    with (
        u2.gemm_hc_gsu_ativo(True),
        u2.hc_fusao_ativo(True),
        u2.hc_deps_precisas_ativo(True),
        u2.hc_combine_norma_ativo(True),
        u2.hc_up_misturar_ativo(True),
        u3.pacote_ple_ativo(True),
        u3.densa_larga_ativa(True),
        u3.fatias_ativa(True),
        u3.z_tardio_ativo(True),
        u3.estado_morto_ativo(True),
        u3.p4_conv_epilogo_ativo(M <= 32),
        u5.moe_rotear_partes_ativo(u5.ROTEAR_PARTES_SERVING if B >= 2 else 0),
    ):
        return grafo_passo_composto(
            requests=B,
            tokens_request=T_PASSO_MTP,
            draft=True,
            ple=True,
            ple_spec=True,
            ple_caps=PLE_CAPS_MI300,
            ple_key_ordem_hipblaslt=True,
            plano_qsa=plano_qsa_target,
            planos_qsa_draft=planos_qsa_draft,
            qsa_draft_u4b=True,
            moe=True,
            moe_draft=True,
            moe_r78=True,
            moe_agrupado=True,
            moe_fusoes=True,
            moe_m4=True,
            moe_onda=True,
            moe_onda12=True,
            moe_conferencia=True,
            moe_equilibrio=True,
            saida=True,
            passos_draft=PASSOS_DRAFT_MTP,
            cabeca_saida_p4=True,
            cabeca_saida_poda2=True,
            slots=slots_estado,
            cap=CAP_REPLAYSSM,
            conv_l=CONV_L_GDN,
            conv_layout=0,
            ckpt_dtype="f32",
            densa_ordem_hipblaslt=True,
            atualizar_t4_fundido=True,
            conv_estado_paralelo=True,
            conv_prep_fundido=True,
            gdn_g2=True,
            validar_estrutura=validar_estrutura,
            prova=f"standalone-mi300-b{B}t4-mtp3",
        )


def _construir_grafo_mtp3_t4_worker(params: dict[str, Any]) -> tuple[tuple[int, int], Any]:
    """Auxiliar picklable no topo do módulo para montar um grafo `(B, T)` em processo filho paralelo.

    @param params Dicionário de argumentos (`tokens_request` = 4 ou 8; `precomputar_plano_grid` opcional).
    @return Tupla `((B, T), grafo)` pronta para o processo principal capturar na GPU.
    @llmdoc Executado em `multiprocessing` contexto `spawn` (CPU puro, sem tocar CUDA) sobreposto à carga HBM3.
            Quando `precomputar_plano_grid` é informado (int > 0 ou política `'fixo_2_por_mp'`/`'fixo_4_por_mp'`),
            pré-calcula e grava o plano estático em disco via `garantir_plano_cache_disco` sem bloquear o boot.
    """
    p = dict(params)
    B = int(p["requests"])
    T = int(p.pop("tokens_request", T_PASSO_MTP))
    precomputar_plano_grid = p.pop("precomputar_plano_grid", None)
    if T == T_PASSO_LOOKUP_T8:
        grafo = _construir_grafo_lookup_t8(**p)
    else:
        grafo = _construir_grafo_mtp3_t4(**p)
    if (
        isinstance(precomputar_plano_grid, int)
        and not isinstance(precomputar_plano_grid, bool)
        and precomputar_plano_grid > 0
    ) or (isinstance(precomputar_plano_grid, str) and bool(precomputar_plano_grid)):
        from runtime.cadeia_producao_serving_mi300 import garantir_plano_cache_disco

        try:
            garantir_plano_cache_disco(
                grafo,
                modelo="target",
                M=B * T,
                grid=precomputar_plano_grid,
            )
        except OSError:
            pass
    return (B, T), grafo


def _construir_grafo_lookup_t8(
    *,
    requests: int = 1,
    paginas_qsa: int,
    colunas_qsa: int,
    max_seq_len: int,
    rope_posicoes: int,
    slots_estado: int = 11,
    validar_estrutura: bool = False,
) -> Any:
    """Constrói o grafo N5 `T=8` (`Lookup K=7`, 0 ms de draft na GPU) para `B in (1, 2)` (`M in (8, 16)`).

    @param requests Tamanho do lote simultâneo `B` (`1` ou `2`; `M = 8*B`).
    @param paginas_qsa Número total de páginas de 16 tokens no pool KV QSA (mesmo pool de `T=4`).
    @param colunas_qsa Colunas por requisição na `block_table`.
    @param max_seq_len Comprimento máximo de contexto para o seletor QSA (`<= 262144`).
    @param rope_posicoes Linhas na tabela RoPE `cos_cache`/`sin_cache`.
    @param slots_estado Número total de slots nos pools GDN/PLE (`vagas + dummies`, idêntico a `T=4`).
    @param validar_estrutura Se True, executa validador estrutural Python antes da captura.
    @return Instância `Grafo` pronta para captura no `BackendHIPCapturado` em `fixo_2_por_mp` (`608 CTAs`).
    @throws ValueError Se `requests not in (1, 2)` ou algum parâmetro violar os contratos U2/U3/U4/U5/U6.
    @llmdoc Compartilha 100% dos pesos e pools de estado HBM3 com `T=4` (`CONV_L_GDN=10`, `PLE_CAPS_MI300=(9,16)`),
            executa a cabeça target `PODA-2` + verificação greedy `CORPO 64` em `T=8` e omite completamente as
            3 passadas draft MTP na GPU (`0 ms` de custo de rascunho).
    """
    os.environ.setdefault("MK_ALVO_GPU", "gfx942")
    from runtime import gdn_composto_u3_mi300 as u3
    from runtime import moe_composto_u5_mi300 as u5
    from runtime import norma_hc_atom_mi300 as u2
    from runtime.passo_composto_r33_mi300 import grafo_passo_composto

    B = int(requests)
    if B not in BUCKETS_T8_MI300:
        raise ValueError(f"Bucket T=8 Lookup K=7 suporta apenas B in {BUCKETS_T8_MI300}, recebido {B}")
    M = B * T_PASSO_LOOKUP_T8
    plano_qsa_target = dict(
        paginas=paginas_qsa,
        colunas=colunas_qsa,
        max_seq_len=max_seq_len,
        rope_posicoes=rope_posicoes,
        rope_tabela="bf16",
        mrope_secoes=(11, 11, 10),
        mrope_interleaved=True,
        posicoes_eixos=3,
        posicoes_passo=M,
        kv_splits=64,
        block_n=64,
        norma_peso="bf16",
        indexer_norma="op7",
        atencao_split=True,
        seletor_score_tarefas=True,
        score_intercalado=True,
        score_faixa=4096,
        score_intercalado_bloco=512,
        indexer_primeiro=True,
        qkv_apos_indexer=True,
        pooling_unico=True,
        gate_fundido=True,
        fusoes=True,
        seletor_partes=4,
        norma_rope_agrupar=True,
        split_agrupar=(2 if B == 1 else 3),
        reduzir_agrupar=2,
    )

    with (
        u2.gemm_hc_gsu_ativo(True),
        u2.hc_fusao_ativo(True),
        u2.hc_deps_precisas_ativo(True),
        u2.hc_combine_norma_ativo(True),
        u2.hc_up_misturar_ativo(True),
        u3.pacote_ple_ativo(True),
        u3.densa_larga_ativa(True),
        u3.fatias_ativa(True),
        u3.z_tardio_ativo(True),
        u3.estado_morto_ativo(True),
        u3.p4_conv_epilogo_ativo(False),
        u5.moe_rotear_partes_ativo(u5.ROTEAR_PARTES_SERVING if M >= 8 else 0),
    ):
        return grafo_passo_composto(
            requests=B,
            tokens_request=T_PASSO_LOOKUP_T8,
            draft=False,
            ple=True,
            ple_spec=True,
            ple_caps=PLE_CAPS_MI300,
            ple_key_ordem_hipblaslt=True,
            plano_qsa=plano_qsa_target,
            moe=True,
            moe_draft=False,
            moe_r78=True,
            moe_agrupado=True,
            moe_fusoes=True,
            moe_m4=True,
            moe_onda=True,
            moe_onda12=True,
            moe_conferencia=True,
            moe_equilibrio=True,
            saida=False,
            embedding_target=True,
            cabeca_target="p4",
            cabeca_saida_poda2=True,
            como_serving=True,
            slots=slots_estado,
            cap=CAP_REPLAYSSM,
            conv_l=CONV_L_GDN,
            conv_layout=0,
            ckpt_dtype="f32",
            densa_ordem_hipblaslt=True,
            atualizar_t4_fundido=True,
            conv_estado_paralelo=True,
            conv_prep_fundido=True,
            gdn_g2=True,
            validar_estrutura=validar_estrutura,
            prova=f"standalone-mi300-b{B}t8-lookup",
        )


class CarregadorPesosQwen38MI300:
    """Carrega os pesos reais de `Qwen3.8-Flash-Next-FP8` (target + `mtp.*`) dos `.safetensors` para HBM3 + PLE RAM.

    @llmdoc Abre cada arquivo `.safetensors` no máximo uma vez, descartando apenas `model.visual.*`,
            e constrói exatamente os tensores esperados pelo grafo `T=4 + MTP3` e pelo prefill matricial.
    """

    def __init__(
        self,
        pasta_modelo: Path,
        torch: Any,
        *,
        rope_posicoes: int = CONTEXTO_MAXIMO_ABI,
        carregar_mtp: bool = True,
        perfil_host: PerfilRecursosHost | None = None,
        registrar_ple_imediato: bool = True,
        log: Any = None,
    ) -> None:
        """Inicializa o carregador com o diretório do checkpoint FP8.

        @param pasta_modelo Diretório contendo `config.json` e `model.safetensors.index.json`.
        @param torch Módulo torch já configurado em ROCm.
        @param rope_posicoes Número de posições para `cos_cache`/`sin_cache`.
        @param carregar_mtp Se True, carrega também os pesos `mtp.*` (~2,51 GiB) para especulação MTP3.
        @param perfil_host Perfil dinâmico de CPU/RAM para dimensionar as threads de carga paralela de shards.
        @param log Callback opcional `log(msg)` para telemetria de carregamento.
        @return None
        @throws FileNotFoundError Se `config.json` ou `model.safetensors.index.json` não existirem.
        @llmdoc Sem SHA gate nem dependência de ATOM/aiter.
        """
        self.pasta_modelo = Path(pasta_modelo)
        self.torch = torch
        self.rope_posicoes = int(rope_posicoes)
        self.carregar_mtp = bool(carregar_mtp)
        self.perfil_host = perfil_host
        self.registrar_ple_imediato = bool(registrar_ple_imediato)
        self._log = log or (lambda _msg: None)

        arq_cfg = self.pasta_modelo / "config.json"
        arq_idx = self.pasta_modelo / "model.safetensors.index.json"
        if not arq_cfg.is_file() or not arq_idx.is_file():
            raise FileNotFoundError(f"Checkpoint incompleto em {self.pasta_modelo} (falta config.json ou index.json)")

        self.config = json.loads(arq_cfg.read_text(encoding="utf-8"))
        self.text_config = self.config.get("text_config") or self.config
        self.weight_map: dict[str, str] = json.loads(arq_idx.read_text(encoding="utf-8"))["weight_map"]
        self.tensores_gpu: dict[str, Any] = {}
        self.tabela_ple: TabelaPLEHostRegistrada | None = None
        self.metricas_shards: dict[str, Any] = {}

    def carregar_todos(self) -> tuple[dict[str, Any], TabelaPLEHostRegistrada]:
        """Executa o carregamento completo dos pesos target + MTP para HBM3 e da tabela PLE na RAM pinned.

        @return Tupla `(tensores_gpu, tabela_ple_host)` onde `tensores_gpu` mapeia nome do buffer do grafo
                para o tensor residente em `cuda:0`.
        @throws KeyError Se algum tensor esperado faltar no `weight_map`.
        @throws RuntimeError Se ocorrer falha de memória ou registro HIP.
        @llmdoc Usa `CarregadorShardsParalelo` para ler os arquivos `.safetensors` em paralelo nas threads
                dinâmicas de `perfil_host.threads_carga_pesos`, serializando via `secao_gpu()` apenas a cópia/alocação
                em HBM3 e escrita na tabela PLE RAM, com propagação fail-loud imediata de qualquer erro.
        """
        from safetensors import safe_open

        t = self.torch
        t0 = time.monotonic()
        perfil_efetivo = self.perfil_host or PerfilRecursosHost.detectar(reserva_ram_gb=RESERVA_RAM_HOST_GB)
        carregador_par = CarregadorShardsParalelo(perfil=perfil_efetivo, torch_mod=t)
        self._log(
            f"[carregador] Iniciando carga direta paralela de {self.pasta_modelo} "
            f"(mtp={self.carregar_mtp}, threads={carregador_par.max_workers}, zero ATOM, zero aiter)..."
        )

        # 1. Pré-calcula tabela RoPE compartilhada entre todas as 12 camadas QSA target e a camada 0 draft.
        rope_params = self.text_config.get("rope_parameters") or {}
        rope_theta = float(rope_params.get("rope_theta", self.text_config.get("rope_theta", 10_000_000.0)))
        cos_cache, sin_cache = _construir_tabela_rope(t, self.rope_posicoes, 64, rope_theta, "cuda:0")
        for camada in CAMADAS_QSA_QWEN38:
            base_qsa = f"model.layers.{camada}.self_attn"
            self.tensores_gpu[f"{base_qsa}.rotary_emb.cos_cache"] = cos_cache
            self.tensores_gpu[f"{base_qsa}.rotary_emb.sin_cache"] = sin_cache
            self.tensores_gpu[f"{base_qsa}.indexer.rotary_emb.cos_cache"] = cos_cache
            self.tensores_gpu[f"{base_qsa}.indexer.rotary_emb.sin_cache"] = sin_cache
        if self.carregar_mtp:
            base_dqsa = "draft::model.layers.0.self_attn"
            self.tensores_gpu[f"{base_dqsa}.rotary_emb.cos_cache"] = cos_cache
            self.tensores_gpu[f"{base_dqsa}.rotary_emb.sin_cache"] = sin_cache
            self.tensores_gpu[f"{base_dqsa}.indexer.rotary_emb.cos_cache"] = cos_cache
            self.tensores_gpu[f"{base_dqsa}.indexer.rotary_emb.sin_cache"] = sin_cache

        # 2. Pré-aloca bancos contíguos de saída na GPU para tensores fundidos (target + draft MTP).
        bancos_gdn_in: dict[int, Any] = {}
        for camada in CAMADAS_GDN_QWEN38:
            bancos_gdn_in[camada] = t.empty((16480, OCULTO_QWEN38), dtype=t.bfloat16, device="cuda:0")
            self.tensores_gpu[f"model.layers.{camada}.linear_attn.in_proj_qkvzba.weight"] = bancos_gdn_in[camada]

        bancos_qsa_qkv: dict[str, Any] = {}
        for camada in CAMADAS_QSA_QWEN38:
            chave_q = f"model.layers.{camada}.self_attn"
            bancos_qsa_qkv[chave_q] = t.empty((13312, OCULTO_QWEN38), dtype=t.bfloat16, device="cuda:0")
            self.tensores_gpu[f"{chave_q}.qkv_proj.weight"] = bancos_qsa_qkv[chave_q]
        if self.carregar_mtp:
            chave_dq = "draft::model.layers.0.self_attn"
            bancos_qsa_qkv[chave_dq] = t.empty((13312, OCULTO_QWEN38), dtype=t.bfloat16, device="cuda:0")
            self.tensores_gpu[f"{chave_dq}.qkv_proj.weight"] = bancos_qsa_qkv[chave_dq]

        bancos_moe_gate: dict[str, Any] = {}
        bancos_moe_sgu: dict[str, Any] = {}
        bancos_moe_w13: dict[str, Any] = {}
        bancos_moe_s13: dict[str, Any] = {}
        bancos_moe_w2: dict[str, Any] = {}
        bancos_moe_s2: dict[str, Any] = {}

        prefixos_moe = [f"model.layers.{c}.mlp" for c in range(NUM_CAMADAS_QWEN38)]
        if self.carregar_mtp:
            prefixos_moe.append("draft::model.layers.0.mlp")

        for p in prefixos_moe:
            bancos_moe_gate[p] = t.empty((513, OCULTO_QWEN38), dtype=t.bfloat16, device="cuda:0")
            bancos_moe_sgu[p] = t.empty((2 * INTERMEDIARIO_MOE, OCULTO_QWEN38), dtype=t.bfloat16, device="cuda:0")
            bancos_moe_w13[p] = t.empty(
                (EXPERTS_QWEN38, 2 * INTERMEDIARIO_MOE, OCULTO_QWEN38), dtype=t.uint8, device="cuda:0"
            )
            bancos_moe_s13[p] = t.empty((EXPERTS_QWEN38, 10, 20), dtype=t.float32, device="cuda:0")
            bancos_moe_w2[p] = t.empty(
                (EXPERTS_QWEN38, OCULTO_QWEN38, INTERMEDIARIO_MOE), dtype=t.uint8, device="cuda:0"
            )
            bancos_moe_s2[p] = t.empty((EXPERTS_QWEN38, 20, 5), dtype=t.float32, device="cuda:0")
            self.tensores_gpu[f"{p}.gate.weight"] = bancos_moe_gate[p]
            self.tensores_gpu[f"{p}.shared_expert.gate_up_proj.weight"] = bancos_moe_sgu[p]
            self.tensores_gpu[f"{p}.experts.w13_weight"] = bancos_moe_w13[p]
            self.tensores_gpu[f"{p}.experts.w13_weight_scale"] = bancos_moe_s13[p]
            self.tensores_gpu[f"{p}.experts.w2_weight"] = bancos_moe_w2[p]
            self.tensores_gpu[f"{p}.experts.w2_weight_scale"] = bancos_moe_s2[p]

        t.cuda.synchronize()
        livre_apos_pre, total_gpu = t.cuda.mem_get_info(0)
        self._log(
            f"[carregador] Bancos MoE/GDN/QSA (target+MTP) pré-alocados na HBM3 "
            f"(livre={(livre_apos_pre / 1024**3):.2f} / {(total_gpu / 1024**3):.2f} GiB)"
        )

        # 3. Mede tamanho total da tabela PLE pelos 128 shards abrindo cada arquivo safetensors apenas 1 vez.
        prefixo_ple_shard = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
        por_arq_ple: dict[str, list[tuple[int, str]]] = {}
        for s_idx in range(PLE_SHARDS):
            chave = f"{prefixo_ple_shard}{s_idx}.weight"
            arq = self.weight_map[chave]
            por_arq_ple.setdefault(arq, []).append((s_idx, chave))

        linhas_por_shard_ple: dict[int, tuple[int, str]] = {}
        for arq, lista_ple in por_arq_ple.items():
            with safe_open(str(self.pasta_modelo / arq), framework="pt", device="cpu") as f:
                for s_idx, chave in lista_ple:
                    forma = f.get_slice(chave).get_shape()
                    if len(forma) != 2 or int(forma[1]) != PLE_COLUNAS:
                        raise ValueError(f"Shard PLE {s_idx} com forma inesperada: {forma}")
                    linhas_por_shard_ple[s_idx] = (int(forma[0]), chave)

        formas_ple: list[tuple[int, int, str]] = []
        linhas_totais_ple = 0
        for s_idx in range(PLE_SHARDS):
            n_lin, chave = linhas_por_shard_ple[s_idx]
            formas_ple.append((linhas_totais_ple, n_lin, chave))
            linhas_totais_ple += n_lin

        self._log(
            f"[carregador] Alocando tabela PLE Engram na RAM do host: "
            f"{linhas_totais_ple:,} x {PLE_COLUNAS} = {(linhas_totais_ple * PLE_COLUNAS) / 1024**3:.2f} GiB..."
        )
        self.tabela_ple = TabelaPLEHostRegistrada(linhas_totais_ple, PLE_COLUNAS)
        mapa_ple_shard = {chave: (inicio, n_lin) for inicio, n_lin, chave in formas_ple}

        # 4. Agrupa todas as chaves relevantes por arquivo .safetensors para leitura paralela batcheada.
        por_arquivo: dict[str, list[str]] = {}
        for chave, arq in self.weight_map.items():
            if chave.startswith("model.visual."):
                continue
            if not self.carregar_mtp and chave.startswith("mtp."):
                continue
            por_arquivo.setdefault(arq, []).append(chave)

        itens_shards = sorted(por_arquivo.items())
        ple_destino_u8 = self.tabela_ple.array_u8

        def _classificar_expert_moe(chave: str) -> tuple[str, int, str, str] | None:
            if chave.startswith("mtp.layers.0.mlp.experts."):
                prefixo_moe = "draft::model.layers.0.mlp"
                resto_e = chave[len("mtp.layers.0.mlp.experts.") :]
            elif chave.startswith("model.language_model.layers."):
                resto = chave[len("model.language_model.layers.") :]
                idx_m = resto.find(".mlp.experts.")
                if idx_m <= 0 or not resto[:idx_m].isdigit():
                    return None
                prefixo_moe = f"model.layers.{int(resto[:idx_m])}.mlp"
                resto_e = resto[idx_m + len(".mlp.experts.") :]
            else:
                return None
            partes = resto_e.split(".")
            if len(partes) != 3 or not partes[0].isdigit():
                return None
            return prefixo_moe, int(partes[0]), partes[1], partes[2]

        def _despachar_lotes_gpu(
            grupos_moe: dict[tuple[str, str, str], list[tuple[int, Any]]],
            outros: list[tuple[str, Any]],
        ) -> None:
            # Empilha tensores MoE na CPU FORA de `secao_gpu()` (100% paralelo nas 16 threads CPU).
            preparados_moe: list[tuple[str, str, str, list[int], Any]] = []
            for (prefixo_moe, proj, campo), itens_e in grupos_moe.items():
                itens_e.sort(key=lambda par: par[0])
                eids = [par[0] for par in itens_e]
                if campo == "weight":
                    emp = t.stack([par[1].view(t.uint8) for par in itens_e], dim=0).contiguous()
                elif campo == "weight_scale_inv":
                    emp = t.stack([par[1].to(dtype=t.float32) for par in itens_e], dim=0).contiguous()
                else:
                    continue
                preparados_moe.append((prefixo_moe, proj, campo, eids, emp))
            grupos_moe.clear()

            if not preparados_moe and not outros:
                return

            with carregador_par.secao_gpu():
                for prefixo_moe, proj, campo, eids, emp_cpu in preparados_moe:
                    contiguo = len(eids) > 0 and (eids[-1] - eids[0] + 1 == len(eids))
                    if campo == "weight":
                        u8_gpu = _normalizar_e4m3fn_para_fnuz_u8(emp_cpu.to(device="cuda:0"))
                        shuf = _shuffle_fp8_16x16_lote(u8_gpu)
                        if proj == "gate_proj":
                            alvo = bancos_moe_w13[prefixo_moe][:, 0:INTERMEDIARIO_MOE, :]
                        elif proj == "up_proj":
                            alvo = bancos_moe_w13[prefixo_moe][:, INTERMEDIARIO_MOE : 2 * INTERMEDIARIO_MOE, :]
                        elif proj == "down_proj":
                            alvo = bancos_moe_w2[prefixo_moe]
                        else:
                            continue
                        if contiguo:
                            alvo[eids[0] : eids[-1] + 1].copy_(shuf)
                        else:
                            idx_g = t.tensor(eids, dtype=t.long, device="cuda:0")
                            alvo.index_copy_(0, idx_g, shuf)
                    elif campo == "weight_scale_inv":
                        esc = emp_cpu.to(device="cuda:0") * 2.0
                        if proj == "gate_proj":
                            alvo_s = bancos_moe_s13[prefixo_moe][:, 0:5, :]
                        elif proj == "up_proj":
                            alvo_s = bancos_moe_s13[prefixo_moe][:, 5:10, :]
                        elif proj == "down_proj":
                            alvo_s = bancos_moe_s2[prefixo_moe]
                        else:
                            continue
                        if contiguo:
                            alvo_s[eids[0] : eids[-1] + 1].copy_(esc)
                        else:
                            idx_g = t.tensor(eids, dtype=t.long, device="cuda:0")
                            alvo_s.index_copy_(0, idx_g, esc)

                for chave_o, tensor_o in outros:
                    self._despachar_tensor_checkpoint(
                        chave_o,
                        tensor_o,
                        bancos_gdn_in=bancos_gdn_in,
                        bancos_qsa_qkv=bancos_qsa_qkv,
                        bancos_moe_gate=bancos_moe_gate,
                        bancos_moe_sgu=bancos_moe_sgu,
                        bancos_moe_w13=bancos_moe_w13,
                        bancos_moe_s13=bancos_moe_s13,
                        bancos_moe_w2=bancos_moe_w2,
                        bancos_moe_s2=bancos_moe_s2,
                    )
            outros.clear()

        def _processar_shard(_idx_shard: int, item: tuple[str, list[str]]) -> None:
            arq, chaves = item
            grupos_moe: dict[tuple[str, str, str], list[tuple[int, Any]]] = {}
            outros: list[tuple[str, Any]] = []
            bytes_lote = 0
            with safe_open(str(self.pasta_modelo / arq), framework="pt", device="cpu") as f:
                for chave in chaves:
                    if chave in mapa_ple_shard:
                        # Cada shard PLE escreve em faixa estritamente disjunta na RAM -> 100% paralelo sem lock GPU!
                        inicio, n_lin = mapa_ple_shard[chave]
                        shard_u8 = f.get_tensor(chave).view(t.uint8)
                        if not shard_u8.is_contiguous():
                            shard_u8 = shard_u8.contiguous()
                        ple_destino_u8[inicio : inicio + n_lin, :] = shard_u8.numpy()
                        del shard_u8
                        continue

                    tensor_cpu = f.get_tensor(chave)
                    bytes_lote += int(tensor_cpu.element_size()) * int(tensor_cpu.nelement())
                    cls_moe = _classificar_expert_moe(chave)
                    if cls_moe is not None:
                        prefixo_moe, eid, proj, campo = cls_moe
                        grupos_moe.setdefault((prefixo_moe, proj, campo), []).append((eid, tensor_cpu))
                    else:
                        outros.append((chave, tensor_cpu))
                    if bytes_lote >= LIMIAR_STAGING_SHARD_BYTES:
                        _despachar_lotes_gpu(grupos_moe, outros)
                        bytes_lote = 0
            _despachar_lotes_gpu(grupos_moe, outros)

        def _ao_progresso(concluidos: int, total: int, _tempo_s: float) -> None:
            if concluidos % 24 == 0 or concluidos == total:
                self._log(
                    f"[carregador] Shards lidos: {concluidos}/{total} "
                    f"({time.monotonic() - t0:.1f}s)"
                )

        carregador_par.carregar_shards(
            itens_shards,
            _processar_shard,
            callback_progresso=_ao_progresso,
        )
        self.metricas_shards = carregador_par.metricas()

        t.cuda.synchronize()
        if self.registrar_ple_imediato:
            self._log("[carregador] Registrando tabela PLE (47,68 GiB RAM) via hipHostRegister...")
            t_reg = time.monotonic()
            ptr_ple = self.tabela_ple.registrar_gpu()
            self._log(
                f"[carregador] Tabela PLE registrada em {time.monotonic() - t_reg:.1f}s "
                f"(ptr_device=0x{ptr_ple:x}); carga total={time.monotonic() - t0:.1f}s"
            )
        else:
            self._log(
                f"[carregador] Pesos HBM3 + mmap PLE concluídos em {time.monotonic() - t0:.1f}s "
                f"(aguardando partição híbrida HBM3+RAM da PLE)."
            )
        return self.tensores_gpu, self.tabela_ple

    def _despachar_subbloco_qsa(
        self,
        prefixo_qsa: str,
        sub: str,
        tensor_cpu: Any,
        bancos_qsa_qkv: dict[str, Any],
    ) -> None:
        """Carrega um tensor de `self_attn.*` (target ou draft MTP) para o destino exato na HBM3.

        @param prefixo_qsa Ex.: `'model.layers.3.self_attn'` ou `'draft::model.layers.0.self_attn'`.
        @param sub Sufixo após `self_attn.`.
        @param tensor_cpu Tensor na CPU vindo do safetensors.
        @param bancos_qsa_qkv Mapa de bancos `qkv_proj.weight`.
        @return None
        @llmdoc Aplica `_deintercalar_q_gate_bf16` igualmente no target e no draft MTP.
        """
        t = self.torch
        if sub == "q_proj.weight":
            q_gpu = tensor_cpu.to(device="cuda:0", dtype=t.bfloat16)
            gate, q = _deintercalar_q_gate_bf16(q_gpu)
            bancos_qsa_qkv[prefixo_qsa][0:6144].copy_(gate)
            bancos_qsa_qkv[prefixo_qsa][6144:12288].copy_(q)
        elif sub == "k_proj.weight":
            bancos_qsa_qkv[prefixo_qsa][12288:12800].copy_(tensor_cpu.to(dtype=t.bfloat16), non_blocking=False)
        elif sub == "v_proj.weight":
            bancos_qsa_qkv[prefixo_qsa][12800:13312].copy_(tensor_cpu.to(dtype=t.bfloat16), non_blocking=False)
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
        """Carrega um tensor de `mlp.*` (target ou draft MTP) para os bancos MoE na HBM3.

        @param prefixo_moe Ex.: `'model.layers.0.mlp'` ou `'draft::model.layers.0.mlp'`.
        @param sub Sufixo após `mlp.`.
        @param tensor_cpu Tensor na CPU vindo do safetensors.
        @return None
        @llmdoc Executa FNUZ + `shuffle16x16` + escalas `* 2.0` tanto nas 48 camadas target quanto no draft.
        """
        t = self.torch
        if sub == "gate.weight":
            bancos_moe_gate[prefixo_moe][0:512].copy_(tensor_cpu.to(dtype=t.bfloat16), non_blocking=False)
        elif sub == "shared_expert_gate.weight":
            bancos_moe_gate[prefixo_moe][512:513].copy_(
                tensor_cpu.reshape(1, OCULTO_QWEN38).to(dtype=t.bfloat16), non_blocking=False
            )
        elif sub == "shared_expert.gate_proj.weight":
            bancos_moe_sgu[prefixo_moe][0:INTERMEDIARIO_MOE].copy_(
                tensor_cpu.to(dtype=t.bfloat16), non_blocking=False
            )
        elif sub == "shared_expert.up_proj.weight":
            bancos_moe_sgu[prefixo_moe][INTERMEDIARIO_MOE : 2 * INTERMEDIARIO_MOE].copy_(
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
                u8_gpu = _normalizar_e4m3fn_para_fnuz_u8(tensor_cpu.view(t.uint8).to(device="cuda:0"))
                shuf = _shuffle_fp8_16x16(u8_gpu)
                if proj == "gate_proj":
                    bancos_moe_w13[prefixo_moe][eid, 0:INTERMEDIARIO_MOE, :].copy_(shuf)
                elif proj == "up_proj":
                    bancos_moe_w13[prefixo_moe][eid, INTERMEDIARIO_MOE : 2 * INTERMEDIARIO_MOE, :].copy_(shuf)
                elif proj == "down_proj":
                    bancos_moe_w2[prefixo_moe][eid].copy_(shuf)
            elif campo == "weight_scale_inv":
                esc = tensor_cpu.to(device="cuda:0", dtype=t.float32) * 2.0
                if proj == "gate_proj":
                    bancos_moe_s13[prefixo_moe][eid, 0:5, :].copy_(esc)
                elif proj == "up_proj":
                    bancos_moe_s13[prefixo_moe][eid, 5:10, :].copy_(esc)
                elif proj == "down_proj":
                    bancos_moe_s2[prefixo_moe][eid].copy_(esc)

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
        """Encaminha um tensor do checkpoint safetensors (target ou `mtp.*`) para o destino exato na HBM3.

        @param chave Nome completo do tensor no `model.safetensors.index.json`.
        @param tensor_cpu Tensor carregado na CPU pelo `safe_open`.
        @return None
        @llmdoc Suporta integralmente target (48 camadas + PLE + embedding + lm_head) e draft (`mtp.*`).
        """
        t = self.torch
        if chave == "lm_head.weight":
            self.tensores_gpu["lm_head.weight"] = tensor_cpu.to(device="cuda:0", dtype=t.bfloat16).contiguous()
            return
        if chave == "model.language_model.embed_tokens.weight":
            self.tensores_gpu["model.embed_tokens.weight"] = (
                tensor_cpu.to(device="cuda:0", dtype=t.bfloat16).contiguous()
            )
            return
        if chave.startswith("model.language_model.hyper_connection_mixer."):
            suf = chave[len("model.language_model.") :]
            self.tensores_gpu["model." + suf] = tensor_cpu.to(device="cuda:0", dtype=t.bfloat16).contiguous()
            return

        # Bloco MTP draft (`mtp.*`).
        if chave.startswith("mtp."):
            suf_mtp = chave[len("mtp.") :]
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

        prefixo_camada = "model.language_model.layers."
        if not chave.startswith(prefixo_camada):
            return

        resto = chave[len(prefixo_camada) :]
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
                    tensor_cpu.reshape(10240, 4).to(device="cuda:0", dtype=t.bfloat16).contiguous()
                )
            elif suf_ple == "ple_embedding.ngram_embedding.weight_scale":
                self.tensores_gpu["model.layers.1.ple.ngram_embedding.weight_scale"] = (
                    tensor_cpu.to(device="cuda:0", dtype=t.float32).reshape(1).contiguous()
                )
            elif suf_ple.startswith("ple_embedding."):
                nome_const = suf_ple[len("ple_embedding.") :]
                self.tensores_gpu[f"model.layers.1.ple.{nome_const}"] = (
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
                bancos_gdn_in[camada][0:10240].copy_(tensor_cpu.to(dtype=t.bfloat16), non_blocking=False)
            elif sub == "in_proj_z.weight":
                bancos_gdn_in[camada][10240:16384].copy_(tensor_cpu.to(dtype=t.bfloat16), non_blocking=False)
            elif sub == "in_proj_b.weight":
                bancos_gdn_in[camada][16384:16432].copy_(tensor_cpu.to(dtype=t.bfloat16), non_blocking=False)
            elif sub == "in_proj_a.weight":
                bancos_gdn_in[camada][16432:16480].copy_(tensor_cpu.to(dtype=t.bfloat16), non_blocking=False)
            elif sub == "conv1d.weight":
                self.tensores_gpu[f"{base_buf}.linear_attn.conv1d.weight"] = (
                    tensor_cpu.reshape(10240, 4).to(device="cuda:0", dtype=t.bfloat16).contiguous()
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


class MotorStandaloneMI300:
    """Executa inferência completa do `Qwen3.8-Flash-Next-FP8` com continuous batching `B=1/2/4/8` (`T=4 MTP3`, `608 CTAs`) e pool paginado `8×262k`.

    @llmdoc Combina prefill matricial paginado em PyTorch/ROCm 10.2 + HIP nativo sobre os mesmos pesos HBM3 + PLE RAM
            com decode especulativo MTP3 + Prompt/Suffix Lookup O(1) em 4 capturas simultâneas (`B=1, 2, 4, 8`) no
            megakernel `persistente.hsaco`, gerenciando `vagas` slots dinâmicos com reaproveitamento de prefixo LRU.
    """

    def __init__(
        self,
        *,
        pasta_modelo: Path = PASTA_MODELO_PADRAO,
        pasta_core: Path = PASTA_CORE_PADRAO,
        contexto_max: int = CONTEXTO_MAXIMO_ABI,
        vagas: int = 8,
        habilitar_lookup_compartilhado: bool = True,
        flash_hipgraph_min_b: int | None = None,
        log: Any = None,
    ) -> None:
        """Carrega pesos target+MTP, captura os buckets `B in (1,2,4,8)` em 608 CTAs e inicia o escalonador contínuo.

        @param pasta_modelo Caminho do checkpoint `Qwen3.8-Flash-Next-FP8`.
        @param pasta_core Diretório contendo `persistente.hsaco` e `sessao_runtime.so` (compilados com `M<=32` PODA-2).
        @param contexto_max Contexto máximo por vaga em tokens (múltiplo de 16 até 262144, padrão 262144).
        @param vagas Número de slots simultâneos servidos pelo escalonador (1..8, padrão 8 -> pool paginado 8×262k).
        @param flash_hipgraph_min_b Menor bucket `B` roteado para HIP Graph Occ=4 (`1/2/4/8`, `0` desliga; `None` lê `FLASH_HIPGRAPH_MIN_B`, padrão `1`).
        @param log Callback de log opcional.
        @return None
        @throws ValueError Se `contexto_max`, `vagas` ou `flash_hipgraph_min_b` forem inválidos ou faltarem artefatos do core.
        @throws RuntimeError Se a captura, o registro HIP ou a validação ABI de `flash_decode_aux.so` falharem.
        @llmdoc Constrói os grafos `B=1/2/4/8` em paralelo na CPU sobrepostos à carga HBM3 dos pesos (100% sem ATOM/aiter)
                e habilita o caminho HIP Graph Occ=4 (`flash_decode_aux.so`) compartilhando 100% dos mesmos pesos e pools.
                Quando `FLASH_HIPGRAPH_MIN_B=1` com `flash_decode_aux.so` presente e modo pular N5 ativo
                (`FLASH_HIPGRAPH_EXIGIR=1` ou `FLASH_PULAR_N5_HIPGRAPH=1`), omite a montagem CPU e captura dos
                6 grafos N5 `persistente.hsaco`, reduzindo o boot de ~415 s para ~90-110 s.
        """
        if contexto_max < 256 or contexto_max > CONTEXTO_MAXIMO_ABI or contexto_max % PAGINA_QSA != 0:
            raise ValueError(
                f"contexto_max deve ser múltiplo de {PAGINA_QSA} em [256, {CONTEXTO_MAXIMO_ABI}], recebido {contexto_max}"
            )
        if vagas < 1 or vagas > 8:
            raise ValueError(f"vagas deve estar em [1, 8], recebido {vagas}")
        self._flash_hipgraph_min_b: int = _interpretar_flash_hipgraph_min_b(flash_hipgraph_min_b)
        self._flash_hipgraph_t8: bool = _interpretar_flag_bool_flash("FLASH_HIPGRAPH_T8", padrao=True)
        self._flash_hipgraph_exigir: bool = _interpretar_flag_bool_flash("FLASH_HIPGRAPH_EXIGIR", padrao=False)
        self._flash_hipgraph_preaquecer: bool = _interpretar_flag_bool_flash("FLASH_HIPGRAPH_PREAQUECER", padrao=True)
        self._flash_hipgraph_poda2: bool = _interpretar_flag_bool_flash("FLASH_HIPGRAPH_PODA2", padrao=True)
        self._flash_out_proj_sk2: bool = _interpretar_flag_bool_flash("FLASH_OUT_PROJ_SK2", padrao=True)
        self._flash_qsa_curto_1pass: bool = _interpretar_flag_bool_flash("FLASH_QSA_CURTO_1PASS", padrao=False)
        self._flash_mtp_prologo_fundido: bool = _interpretar_flag_bool_flash("FLASH_MTP_PROLOGO_FUNDIDO", padrao=True)
        self._flash_moe_sn40_sk5: bool = _interpretar_flag_bool_flash("FLASH_MOE_SN40_SK5", padrao=True)
        self._flash_moe_f32_lote: bool = _interpretar_flag_bool_flash("FLASH_MOE_F32_LOTE", padrao=True)
        _max_l_f32_env = _interpretar_flash_moe_f32_lote_max_l()
        self._moe_f32_lote_max_l: int = _max_l_f32_env if self._flash_moe_f32_lote else 0
        self._usar_moe_f32_lote: bool = bool(self._flash_moe_f32_lote and self._moe_f32_lote_max_l >= 5)
        self._flash_megagrafo_b1: bool = _interpretar_flag_bool_flash("FLASH_MEGAGRAFO_B1", padrao=True)
        self._flash_megagrafo_b1_temp: bool = _interpretar_flag_bool_flash("FLASH_MEGAGRAFO_B1_TEMP", padrao=True)
        self._flash_megagrafo_lote: bool = _interpretar_flag_bool_flash("FLASH_MEGAGRAFO_LOTE", padrao=True)
        self._flash_megagrafo_lote_temp: bool = _interpretar_flag_bool_flash(
            "FLASH_MEGAGRAFO_LOTE_TEMP", padrao=True
        )
        self._flash_gdn_replay: bool = _interpretar_flag_bool_flash("FLASH_GDN_REPLAY", padrao=True)
        self._gdn_replay_sujo_slots: set[int] = set()
        self._flash_overlap_host_lote: bool = _interpretar_flag_bool_flash("FLASH_OVERLAP_HOST_LOTE", padrao=True)
        self._coalescer_admissao_curta: bool = _interpretar_flag_bool_flash(
            "FLASH_COALESCER_ADMISSAO_CURTA", padrao=True
        )
        self._flash_chunk_prefill: int = _interpretar_flash_chunk_prefill()
        self._flash_chunk_prefill_preemptivo: int = _interpretar_flash_chunk_prefill_preemptivo()
        self._flash_decode_passos_por_chunk_preemptivo: int = (
            _interpretar_flash_decode_passos_por_chunk_preemptivo()
        )
        self._flash_decode_passos_preemp_explicito: bool = bool(
            (os.environ.get("FLASH_DECODE_PASSOS_POR_CHUNK_PREEMPTIVO") or "").strip()
        )
        self._flash_a6_orcamento_decode_fracao: float = _interpretar_flash_a6_orcamento_decode_fracao()
        self._flash_a6_ema_decode_ms: float = A6_EMA_PASSO_DECODE_MS_INICIAL
        self._flash_ckpt_cedo_prefill_frio: bool = _interpretar_flag_bool_flash(
            "FLASH_CKPT_CEDO_PREFILL_FRIO", padrao=True
        )
        self._max_ckpts_multi_flash: int = _interpretar_flash_max_ckpts_prefixo()
        self._max_bytes_ckpts_multi_flash: int = _interpretar_flash_max_ckpts_prefixo_mb() * 1024 * 1024
        self._decode_ativo_durante_admissao: bool = False
        self._seq_despejo_tier2: int = 0
        self._flash_qsa_folga_paginas: int = _interpretar_flash_qsa_folga_paginas()
        self._usar_hipgraph_flash: bool = False
        self._lib_flash_decode: Any = None
        self._caminho_flash_decode_so: Path | None = None
        self._flash_decode_abi: int = 0
        self._hg_bufs: dict[str, Any] | None = None
        self._buf_moe_inter_f32: Any = None
        self._hg_grafos_target: dict[tuple[int, int, int], Any] = {}
        self._hg_grafos_draft: dict[tuple[int, int, int], Any] = {}
        self._hg_grafos_megagrafo_b1: dict[tuple[int, int], Any] = {}
        self._megagrafo_b1_regimes_falhos: set[tuple[int, int]] = set()
        self._hg_grafos_megagrafo_b1_temp: dict[tuple[int, int], Any] = {}
        self._megagrafo_b1_temp_regimes_falhos: set[tuple[int, int]] = set()
        self._estado_megagrafo_b1_pendente: tuple[EstadoSlotMI300, int] | None = None
        self._passos_megagrafo_b1: int = 0
        self._passos_megagrafo_b1_temp: int = 0
        self._hg_grafos_megagrafo_lote: dict[tuple[int, int, int], Any] = {}
        self._megagrafo_lote_regimes_falhos: set[tuple[int, int, int]] = set()
        self._hg_grafos_megagrafo_lote_temp: dict[tuple[int, int, int], Any] = {}
        self._megagrafo_lote_temp_regimes_falhos: set[tuple[int, int, int]] = set()
        self._estados_megagrafo_lote_pendentes: list[tuple[EstadoSlotMI300, int]] = []
        self._passos_megagrafo_lote: int = 0
        self._passos_megagrafo_lote_temp: int = 0
        self._passo_megagrafo_em_voo: dict[str, Any] | None = None
        self._overlap_autorizado_passo: bool = False
        self._passos_overlap_host_lote: int = 0
        self._hg_stream: Any = None
        self.pasta_modelo = Path(pasta_modelo)
        self.pasta_core = Path(pasta_core)
        self.contexto_max = int(contexto_max)
        self.vagas = int(vagas)
        self.colunas_qsa = self.contexto_max // PAGINA_QSA
        self._log = log or (lambda msg: print(msg, flush=True))
        self._trava_gpu = threading.Lock()
        self._trava_escalonador = threading.Lock()
        self._cond_escalonador = threading.Condition(self._trava_escalonador)
        self._fila_pendentes: deque[_TrabalhoDecodificacao] = deque()
        self._fechado = False
        self._thread_escalonador: threading.Thread | None = None

        # Carrega `flash_decode_aux.so` (CPU/ctypes, < 5 ms) ANTES da definição de buckets e da montagem CPU dos
        # grafos N5: no modo boot rápido (`_modo_pular_n5_hipgraph=True`) habilita os buckets intermediários
        # `B = 1..8` sem padding (`FLASH_BUCKETS_LOTE`), mantendo `(1, 2, 4, 8)` no modo legado N5.
        if self._flash_hipgraph_min_b > 0:
            self._lib_flash_decode, self._caminho_flash_decode_so, self._flash_decode_abi = _carregar_lib_flash_decode(
                self.pasta_core,
                exigir=self._flash_hipgraph_exigir,
                log=self._log,
            )
        self._flash_pular_n5_hipgraph, self._modo_pular_n5_hipgraph = _decidir_pular_n5_hipgraph(
            min_b=self._flash_hipgraph_min_b,
            exigir=self._flash_hipgraph_exigir,
            lib_flash_decode=self._lib_flash_decode,
        )
        # No pacote REDLINE standalone (sem `sessao_runtime.so` N5 legado em `pasta_core`),
        # evita tentar importar módulo N5 inexistente quando `FLASH_PULAR_N5_HIPGRAPH` não foi
        # fixado explicitamente como `"0"` e `flash_decode.so` + `min_b == 1` estão ativos.
        if (
            not self._modo_pular_n5_hipgraph
            and "FLASH_PULAR_N5_HIPGRAPH" not in os.environ
            and self._lib_flash_decode is not None
            and int(self._flash_hipgraph_min_b) == 1
            and not (self.pasta_core / "sessao_runtime.so").is_file()
        ):
            self._flash_pular_n5_hipgraph = True
            self._modo_pular_n5_hipgraph = True
        self._buckets: tuple[int, ...] = _interpretar_flash_buckets_lote(
            modo_pular_n5=self._modo_pular_n5_hipgraph,
            vagas=self.vagas,
        )
        self._buckets_t8: tuple[int, ...] = tuple(b for b in BUCKETS_T8_MI300 if b <= self.vagas)
        self._num_dummies = SLOTS_DUMMY_MAX if self.vagas > 1 else 0
        self._slots_estado = self.vagas + self._num_dummies
        self._teto_paginas_qsa = _resolver_teto_paginas_qsa_flash(PAGINAS_POOL_QSA_TETO)
        self._ple_modo_cfg, self._ple_reserva_hbm3_gib, self._ple_hbm3_max_gib = _interpretar_flash_ple_config()
        self._paginas_usuario = min(self.vagas * self.colunas_qsa, self._teto_paginas_qsa - self._num_dummies)
        self._pagina_dummy_base = self._paginas_usuario
        self.paginas_qsa = self._paginas_usuario + self._num_dummies

        # Inicia a montagem CPU dos grafos `T=4` (`B in (1,2,4,8)`) e `T=8` (`B in (1,2)`) em paralelo ANTES da carga HBM3,
        # exceto no modo boot rápido HIP Graph Occ=4 (`_modo_pular_n5_hipgraph=True`).
        t_grafos_ini = time.monotonic()
        pares_grafos: list[tuple[int, int]] = [(b, T_PASSO_MTP) for b in self._buckets] + [
            (b, T_PASSO_LOOKUP_T8) for b in self._buckets_t8
        ]
        futuros_grafos: dict[tuple[int, int], Any] = {}
        executor_grafos: concurrent.futures.ProcessPoolExecutor | None = None
        if self._modo_pular_n5_hipgraph:
            self._log(
                f"[motor] Modo boot rápido HIP Graph Occ=4 ativo (min_B=1, exigir={self._flash_hipgraph_exigir}, "
                f"FLASH_PULAR_N5_HIPGRAPH=1): pulando montagem CPU e captura dos {len(pares_grafos)} grafos N5 persistente.hsaco."
            )
        elif len(pares_grafos) > 1:
            self._log(
                f"[motor] Disparando montagem paralela CPU dos grafos N5 T=4 (B={self._buckets}) + "
                f"T=8 Lookup K=7 (B={self._buckets_t8}) "
                f"(paginas_qsa={self.paginas_qsa}, slots_estado={self._slots_estado})..."
            )
            ctx_mp = multiprocessing.get_context("spawn")
            executor_grafos = concurrent.futures.ProcessPoolExecutor(
                max_workers=len(pares_grafos), mp_context=ctx_mp
            )
            for b_lote, t_passo in pares_grafos:
                params_bt = dict(
                    requests=b_lote,
                    tokens_request=t_passo,
                    paginas_qsa=self.paginas_qsa,
                    colunas_qsa=self.colunas_qsa,
                    max_seq_len=self.contexto_max,
                    rope_posicoes=CONTEXTO_MAXIMO_ABI,
                    slots_estado=self._slots_estado,
                    validar_estrutura=False,
                    precomputar_plano_grid=GRID_CAMPEAO_MI300,
                )
                futuros_grafos[(b_lote, t_passo)] = executor_grafos.submit(_construir_grafo_mtp3_t4_worker, params_bt)

        try:
            import torch
            from transformers import AutoTokenizer

            self.torch = torch
            if not torch.cuda.is_available():
                raise RuntimeError("GPU ROCm indisponível neste host")

            self._log("[motor] Carregando tokenizador oficial do checkpoint...")
            self.tokenizador = AutoTokenizer.from_pretrained(str(self.pasta_modelo), local_files_only=True)
            self.eos_ids = self._extrair_eos_ids()

            # Carrega pesos target + MTP na HBM3 + tabela PLE em mmap (partição híbrida HBM3+RAM após alocar pools).
            perfil_carga = PerfilRecursosHost.detectar(reserva_ram_gb=RESERVA_RAM_HOST_GB)
            carregador = CarregadorPesosQwen38MI300(
                self.pasta_modelo,
                torch,
                rope_posicoes=CONTEXTO_MAXIMO_ABI,
                carregar_mtp=True,
                perfil_host=perfil_carga,
                registrar_ple_imediato=not self._modo_pular_n5_hipgraph,
                log=self._log,
            )
            self.pesos_gpu, self.tabela_ple = carregador.carregar_todos()

            # Carrega a torre visual standalone BF16 (~0,9 GiB HBM3) quando `vision_config` existir no checkpoint.
            self._cfg_visao, self._torre_visual, self._prep_visao = carregar_torre_visual_opcional(
                self.pasta_modelo,
                device="cuda:0",
                dtype=torch.bfloat16,
                log=self._log,
            )

            # Gera os tensores exatos de CABECA-PODA (`poda2`, INT8 + escala + cota rigorosa) na GPU (< 0,5 s).
            t_poda = time.monotonic()
            from redline.engine.poda2_lm_head import gerar as gerar_cabeca_poda

            pesos_poda = gerar_cabeca_poda(torch, self.pesos_gpu["lm_head.weight"])
            for k_poda, v_poda in pesos_poda.items():
                self.pesos_gpu[k_poda] = v_poda.contiguous()
            torch.cuda.synchronize()
            self._log(
                f"[motor] CABECA-PODA (poda2 INT8 exata) gerada na GPU em {time.monotonic() - t_poda:.2f}s "
                f"(q8={pesos_poda['lm_head.poda.q8'].numel() / 1024**2:.1f} MiB)"
            )

            # Pré-calcula LUT FP8->BF16 e constantes PLE na CPU para o prefill matricial.
            self._lut_ple_bf16 = construir_lut_ple_fp8_bf16(
                torch, self.pesos_gpu["model.layers.1.ple.ngram_embedding.weight_scale"]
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
            # Guarda fail-loud de limites da tabela Engram zero-copy antes de qualquer HIP Graph (A10, ABI v5):
            # garante `sz > 0`, `off >= 0` e `off + sz <= n_rows` para todas as cabeças PLE.
            n_linhas_ple = int(getattr(self.tabela_ple, "total_linhas", 0) or self.tabela_ple.array_u8.shape[0])
            for h_idx in range(int(self._ple_sizes_i64.shape[0])):
                sz_h = int(self._ple_sizes_i64[h_idx])
                off_h = int(self._ple_offs_i64[h_idx])
                if sz_h <= 0 or off_h < 0 or (off_h + sz_h) > n_linhas_ple:
                    raise ValueError(
                        f"Cabeça PLE {h_idx} fora dos limites da tabela Engram: "
                        f"off={off_h}, sz={sz_h}, n_linhas={n_linhas_ple}"
                    )

            # Coleta os grafos N5 `T=4` e `T=8` construídos em paralelo (somente quando não pulando N5).
            grafos_por_b: dict[int, Any] = {}
            grafos_t8_por_b: dict[int, Any] = {}
            if not self._modo_pular_n5_hipgraph:
                if executor_grafos is not None:
                    for b_lote, t_passo in pares_grafos:
                        _, grafo_bt = futuros_grafos[(b_lote, t_passo)].result()
                        if t_passo == T_PASSO_LOOKUP_T8:
                            grafos_t8_por_b[b_lote] = grafo_bt
                        else:
                            grafos_por_b[b_lote] = grafo_bt
                        self._log(
                            f"[motor] Grafo N5 B={b_lote} T={t_passo} (M={b_lote * t_passo}) pronto "
                            f"({len(grafo_bt.tarefas)} tarefas, {len(grafo_bt.buffers)} buffers, "
                            f"t={time.monotonic() - t_grafos_ini:.1f}s)"
                        )
                else:
                    b0 = self._buckets[0]
                    grafos_por_b[b0] = _construir_grafo_mtp3_t4(
                        requests=b0,
                        paginas_qsa=self.paginas_qsa,
                        colunas_qsa=self.colunas_qsa,
                        max_seq_len=self.contexto_max,
                        rope_posicoes=CONTEXTO_MAXIMO_ABI,
                        slots_estado=self._slots_estado,
                        validar_estrutura=False,
                    )
        finally:
            if executor_grafos is not None:
                executor_grafos.shutdown(wait=True)

        # Aloca estados persistentes compartilhados UMA ÚNICA VEZ (pool paginado QSA + 11 slots GDN/PLE).
        self.estados_gpu: dict[str, Any] = {}
        self.estados_zeraveis: list[Any] = []
        self._estados_kv_gpu: dict[str, Any] = {}
        self._estados_slot_gpu: dict[str, Any] = {}
        self._alocar_estados_compartilhados(
            None if self._modo_pular_n5_hipgraph else grafos_por_b[self._buckets[0]]
        )
        self.buffers_gpu = self.estados_gpu

        # Inicializa a sessão nativa do megakernel (`sessao_runtime.so` + `persistente.hsaco`), exceto no modo pular N5.
        self._lotes: dict[int, ContextoLoteMI300] = {}
        self._lotes_t8: dict[int, ContextoLoteMI300] = {}
        if self._modo_pular_n5_hipgraph:
            self.backend = None
            self.grafo = None
            self.captura = None
            self.recibo_cadeia = None
        else:
            from runtime.backend_capturado import BackendHIPCapturado
            from runtime.cadeia_producao_serving_mi300 import anexar as anexar_cadeia
            from runtime.sequencia import VinculoGPU

            arq_dll = self.pasta_core / "sessao_runtime.so"
            arq_hsaco = self.pasta_core / "persistente.hsaco"
            if not arq_dll.is_file() or not arq_hsaco.is_file():
                raise FileNotFoundError(f"Artefatos do core ausentes em {self.pasta_core}")

            self.backend = BackendHIPCapturado(str(arq_dll), str(arq_hsaco), limite_tarefas=1048576)
            self.backend.configurar_grid_operacional(GRID_CAMPEAO_MI300)
            self.backend.grid_operacional = GRID_CAMPEAO_MI300

            fn_emprestar_gpu = self.backend.dll.mk_atom_emprestar
            fn_emprestar_gpu.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
            fn_emprestar_gpu.restype = ctypes.c_int

            fn_emprestar_ple = self.backend.dll.mk_atom_emprestar_host_ple
            fn_emprestar_ple.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
            fn_emprestar_ple.restype = ctypes.c_int

            ptr_ple = self.tabela_ple.ponteiro_device
            if fn_emprestar_ple(self.backend.sessao, ctypes.c_uint64(ptr_ple), ctypes.c_uint64(self.tabela_ple.total_bytes)):
                raise RuntimeError(f"mk_atom_emprestar_host_ple falhou: {self.backend._erro()}")

            faixas_registradas: set[tuple[int, int]] = set()
            preparados: dict[int, tuple[dict[str, Any], list[Any], Any]] = {}
            preparados_t8: dict[int, tuple[dict[str, Any], list[Any], Any]] = {}
            # Fase 1: alocar buffers e chamar `mk_atom_emprestar` para TODOS os buckets (`T=4` e `T=8`) ANTES da 1ª captura!
            for b_lote in self._buckets:
                preparados[b_lote] = self._preparar_bucket_lote(
                    B=b_lote,
                    T=T_PASSO_MTP,
                    grafo=grafos_por_b[b_lote],
                    ptr_ple=ptr_ple,
                    faixas_registradas=faixas_registradas,
                    fn_emprestar_gpu=fn_emprestar_gpu,
                    VinculoGPU=VinculoGPU,
                )
            for b_t8 in self._buckets_t8:
                preparados_t8[b_t8] = self._preparar_bucket_lote(
                    B=b_t8,
                    T=T_PASSO_LOOKUP_T8,
                    grafo=grafos_t8_por_b[b_t8],
                    ptr_ple=ptr_ple,
                    faixas_registradas=faixas_registradas,
                    fn_emprestar_gpu=fn_emprestar_gpu,
                    VinculoGPU=VinculoGPU,
                )

            # Fase 2: capturar cada bucket (`T=4` e `T=8`) e anexar o programa estático (608 CTAs).
            for b_lote in self._buckets:
                buffers_lote, vinculos, catalogo = preparados[b_lote]
                ctx_b = self._capturar_bucket_lote(
                    B=b_lote,
                    T=T_PASSO_MTP,
                    grafo=grafos_por_b[b_lote],
                    buffers_lote=buffers_lote,
                    vinculos=vinculos,
                    catalogo=catalogo,
                    anexar_cadeia=anexar_cadeia,
                )
                self._lotes[b_lote] = ctx_b
            for b_t8 in self._buckets_t8:
                buffers_lote_t8, vinculos_t8, catalogo_t8 = preparados_t8[b_t8]
                ctx_t8 = self._capturar_bucket_lote(
                    B=b_t8,
                    T=T_PASSO_LOOKUP_T8,
                    grafo=grafos_t8_por_b[b_t8],
                    buffers_lote=buffers_lote_t8,
                    vinculos=vinculos_t8,
                    catalogo=catalogo_t8,
                    anexar_cadeia=anexar_cadeia,
                )
                self._lotes_t8[b_t8] = ctx_t8
            # Compatibilidade para código que inspeciona self.captura / self.grafo.
            self.grafo = grafos_por_b[self._buckets[0]]
            self.captura = self._lotes[self._buckets[0]].captura
            self.recibo_cadeia = self._lotes[self._buckets[0]].recibo_cadeia
        torch.cuda.synchronize()

        # Pool paginado dinâmico QSA + slots independentes + índice O(1) de Prompt/Suffix Lookup por slot (A19).
        lib_aux = _obter_lib_prefill_hip(self.pasta_core)
        self._lib_lookup = lib_aux if (lib_aux is not None and hasattr(lib_aux, "mk_lookup_criar")) else None
        pag_fallback = self._pagina_dummy_base if self._num_dummies > 0 else 0
        self._alocador_qsa = AlocadorPaginasQSA(
            self._paginas_usuario,
            pag_fallback,
            torch,
            folga_crescimento_paginas=self._flash_qsa_folga_paginas,
        )
        self._slots: list[EstadoSlotMI300] = [
            EstadoSlotMI300(
                slot_id=s,
                bt_cpu=torch.full((self.colunas_qsa,), pag_fallback, dtype=torch.int32, pin_memory=True),
                lookup_handle=self._lib_lookup.mk_lookup_criar() if self._lib_lookup is not None else None,
                c_lookup_props=(ctypes.c_int32 * LOOKUP_K_MAX_T8)(),
                c_lookup_tam=ctypes.c_int32(0),
                c_lookup_add=(ctypes.c_int32 * T_PASSO_LOOKUP_T8)(),
            )
            for s in range(self.vagas)
        ]
        # Buffer GPU pré-alocado por slot para `st.h_alvo_ultimo` (8 × 20 KiB = 160 KiB -> 0 `.detach().clone()`/passo).
        self._buf_h_alvo_por_slot = torch.empty(
            (self.vagas, 1, HC_RAMOS * OCULTO_QWEN38), dtype=torch.bfloat16, device="cuda:0"
        )
        self._views_h_alvo_por_slot = tuple(self._buf_h_alvo_por_slot[s] for s in range(self.vagas))
        self._ref_buf_h_alvo_por_slot = self._buf_h_alvo_por_slot
        # `block_tables` fixas dos slots dummy (`self.vagas .. self.vagas + _num_dummies - 1`).
        self._bt_dummies_cpu: list[Any] = [
            torch.full(
                (self.colunas_qsa,),
                self._pagina_dummy_base + d,
                dtype=torch.int32,
                pin_memory=True,
            )
            for d in range(self._num_dummies)
        ]

        for s_idx in range(self.vagas):
            self._resetar_estado_slot(self._slots[s_idx], salvar_em_ram=False)

        # Telemetria global do escalonador contínuo.
        self._total_prefix_hits: int = 0
        self._total_requisicoes: int = 0
        self._total_passos_mtp: int = 0
        self._total_tokens_aceitos_mtp: int = 0
        self._total_lookup_hits: int = 0
        self._total_passos_lookup_t8: int = 0
        self._total_tokens_aceitos_lookup_t8: int = 0
        self._seq_conversa_lookup: int = 0
        self._passos_por_bucket: dict[int, int] = {b: 0 for b in self._buckets}
        self._passos_hipgraph_por_bucket: dict[int, int] = {b: 0 for b in self._buckets}
        self._passos_hipgraph_t8: int = 0
        self._em_curso_gpu: int = 0
        # DFlash2 HIP Graph (`FLASH_DFLASH2=0|1|auto`, padrão `0` -> 0 bytes extras e 0 desvios no MTP3!).
        self._usar_dflash2, self._dflash2_sonda_rapida_1passo = _resolver_flags_dflash2_flash_env(self._log)
        self._dflash2_max_b: int = _ler_dflash2_max_b_flash()
        self._dflash2_al_min: float = _ler_dflash2_al_min_flash()
        self._dflash2_razao_mtp3: float = _ler_dflash2_razao_mtp3()
        self._dflash2_al_piso_relativo: float = _ler_dflash2_al_piso_relativo()
        self._dflash2_histerese_passos_min: int = _ler_dflash2_histerese_passos_min()
        self._dflash2_overlap_host: bool = _ler_dflash2_overlap_host()
        self._dflash2_rehabilitar_cooldown_base: int = _ler_dflash2_rehabilitar_cooldown_base()
        self._dflash2_rehabilitar_cooldown_max: int = _ler_dflash2_rehabilitar_cooldown_max()
        self._dflash2_rehabilitar_sonda_passos: int = _ler_dflash2_rehabilitar_sonda_passos()
        self._dflash2_min_novos_reativar: int = _ler_dflash2_min_novos_reativar()
        self._dflash2_mtp3_ema_temp: float = DFLASH2_MTP3_EMA_INICIAL
        self._dflash2_mtp3_obs_temp: int = 0
        self._dflash2_motor: Any = None
        self._dflash2_camadas: tuple[int, ...] = ()
        self._dflash2_mapa_camadas: dict[int, int] = {}
        self._dflash2_verificador: str = "bloco"
        self._buf_dflash2_taps_alvo: Any = None
        self._buf_dflash2_pos_atual: Any = None
        self._dflash2_taps_pend_slots: dict[int, Any] = {}
        self._hg_grafos_target_dflash2: dict[tuple[int, int, int, bool], Any] = {}
        self._hg_grafos_commit_dflash2: dict[tuple[int, int], Any] = {}
        self._hg_grafos_megagrafo_dflash2: dict[tuple[int, int, int, int, bool], Any] = {}
        self._dflash2_staging: dict[tuple[int, int], _StagingDFlash2Flash] = {}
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

        # Caminho dedicado HIP Graph Occ=4 (`flash_decode_aux.so` ABI v4, 30 símbolos, 100% pesos/pools compartilhados).
        if self._flash_hipgraph_min_b > 0 and self._lib_flash_decode is not None:
            self._hg_stream = torch.cuda.Stream()
            self._hg_bufs = self._alocar_buffers_hipgraph_flash()
            self._usar_hipgraph_flash = True
        if self._usar_dflash2:
            self._inicializar_dflash2_flash()

        # Particiona a tabela PLE entre HBM3 livre e RAM zero-copy ANTES de medir `MemAvailable` do Tier 2 RAM,
        # para que as páginas liberadas via `MADV_DONTNEED` ampliem automaticamente o orçamento do cache Tier 2!
        if self._modo_pular_n5_hipgraph:
            self._configurar_ple_hibrida_startup(lib_prefill=lib_aux)

        self._perfil_host = PerfilRecursosHost.detectar(reserva_ram_gb=RESERVA_RAM_HOST_GB)
        self._log(self._perfil_host.resumo_log())

        # Recursos dinâmicos CPU+RAM: cache multi-prefixo Tier 2 na RAM, pool de tokenização e lookup compartilhado.
        self._cache_ram = CachePrefixoTier2RAM(
            orcamento_bytes=self._perfil_host.orcamento_cache_ram_bytes,
            usar_pinned=True,
            torch_mod=torch,
        )
        self._pool_prep = PoolPreprocessamentoCPU(perfil=self._perfil_host)
        self._habilitar_lookup_compartilhado = bool(habilitar_lookup_compartilhado)
        arq_spec_so = self.pasta_core / "speculative_tree.so"
        # Nota de isolamento (A19): índice compartilhado entre conversas/subagentes pressupõe implantação
        # single-tenant (servidor privado isolado por UFW); desabilite com `habilitar_lookup_compartilhado=False`
        # em cenários multi-tenant onde telemetria de aceitação/latência não possa cruzar sessões.
        self._lookup_compartilhado = (
            IndiceLookupCompartilhadoCPU(
                perfil=self._perfil_host,
                caminho_so=arq_spec_so if arq_spec_so.is_file() else None,
            )
            if self._habilitar_lookup_compartilhado
            else None
        )

        if (
            os.environ.get("MK_PREAQUECER_PREFILL", "1").strip().lower()
            not in ("0", "false", "nao", "no")
        ):
            self._preaquecer_prefill_startup()

        if (
            self._usar_hipgraph_flash
            and self._lib_flash_decode is not None
            and self._hg_bufs is not None
            and self._flash_hipgraph_preaquecer
        ):
            self._preaquecer_grafos_hipgraph_startup()

        self._preaquecer_tier2_startup()

        # Inicia thread dedicada do escalonador contínuo de GPU (`B=1/2/4/8`).
        self._thread_escalonador = threading.Thread(
            target=self._laco_escalonador_gpu,
            name="mi300-escalonador-continuo",
            daemon=True,
        )
        self._thread_escalonador.start()

        livre_fim, total_fim = torch.cuda.mem_get_info(0)
        hg_resumo = (
            f"ativo(min_B={self._flash_hipgraph_min_b}, ABI=v{self._flash_decode_abi}, "
            f"pular_n5={self._modo_pular_n5_hipgraph})"
            if (self._usar_hipgraph_flash and self._lib_flash_decode is not None and self._flash_hipgraph_min_b > 0)
            else f"desligado(min_B={self._flash_hipgraph_min_b})"
        )
        self._log(
            f"[motor] Motor standalone MI300X continuous batching pronto! "
            f"vagas={self.vagas}x{self.contexto_max} (pool paginado={self._paginas_usuario} pags = "
            f"{self._paginas_usuario * PAGINA_QSA:,} tok), buckets={self._buckets}, buckets_t8={self._buckets_t8}, "
            f"hipgraph_occ4={hg_resumo}, grid=608 CTAs, MTP3=3 drafts + Lookup K=7 T=8, "
            f"PLE=HBM3({self.tabela_ple.bytes_hbm3 / 1024**3:.2f} GiB)+RAM({self.tabela_ple.bytes_ram_ativos / 1024**3:.2f} GiB), "
            f"tier2_ram={self._perfil_host.orcamento_cache_ram_bytes / 1024**3:.2f} GiB, "
            f"lookup_comp={self._lookup_compartilhado.backend if self._lookup_compartilhado is not None else 'desabilitado'}, "
            f"HBM3 usada={((total_fim - livre_fim) / 1024**3):.2f} / {(total_fim / 1024**3):.2f} GiB"
        )

    def _configurar_ple_hibrida_startup(self, *, lib_prefill: Any = None) -> None:
        """Promove para a HBM3 livre até `100%` da tabela PLE (`47,68 GiB`) e registra apenas a cauda em RAM.

        @param lib_prefill Objeto `ctypes.CDLL` de `prefill.so` para verificar suporte ao gather híbrido.
        @return None
        @throws RuntimeError Se `FLASH_PLE_MODO=hbm3` for exigido mas a HBM3 livre não comportar `100%` da PLE.
        @llmdoc Executa somente quando todos os pools persistentes (pesos, KV QSA, GDN Replay, `_hg_bufs` e DFlash2)
                já estão alocados na HBM3. Quando `flash_decode.so` e `prefill.so` expõem os kernels híbridos, promove
                o maior múltiplo de `20 MiB` que couber respeitando `FLASH_PLE_RESERVA_HBM3_GIB` (ou `100%` quando
                toda a PLE cabe) e libera o RSS das páginas promovidas via `MADV_DONTNEED`.
        """
        t = self.torch
        t_ini = time.monotonic()
        t.cuda.synchronize()
        modo = getattr(self, "_ple_modo_cfg", "auto")
        reserva_gib = float(getattr(self, "_ple_reserva_hbm3_gib", PLE_RESERVA_HBM3_GIB_PADRAO))
        max_gib = getattr(self, "_ple_hbm3_max_gib", None)
        tem_kernels_hibridos = bool(
            self._lib_flash_decode is not None
            and hasattr(self._lib_flash_decode, "mk_fn_ple_hash_gather_hibrido_batched_bf16")
            and lib_prefill is not None
            and hasattr(lib_prefill, "mk_ple_hash_gather_hibrido_dequant_bf16")
        )
        if modo == "ram" or not tem_kernels_hibridos:
            if modo == "hbm3" and not tem_kernels_hibridos:
                raise RuntimeError(
                    "FLASH_PLE_MODO=hbm3 exige mk_fn_ple_hash_gather_hibrido_batched_bf16 e "
                    "mk_ple_hash_gather_hibrido_dequant_bf16 compilados em flash_decode.so/prefill.so."
                )
            ptr_ple = self.tabela_ple.registrar_gpu()
            self._log(
                f"[motor] PLE 100% RAM registrada em {time.monotonic() - t_ini:.2f}s "
                f"({self.tabela_ple.total_bytes / 1024**3:.2f} GiB, ptr_device=0x{ptr_ple:x})."
            )
            return

        livre_b, total_b = t.cuda.mem_get_info(0)
        reserva_b = int(round(reserva_gib * (1024**3)))
        disponivel_b = max(0, int(livre_b) - reserva_b)
        if max_gib is not None:
            disponivel_b = min(disponivel_b, int(round(float(max_gib) * (1024**3))))

        if modo == "hbm3":
            if disponivel_b < self.tabela_ple.total_bytes:
                raise RuntimeError(
                    f"FLASH_PLE_MODO=hbm3: HBM3 livre após reserva ({disponivel_b / 1024**3:.2f} GiB; "
                    f"livre={livre_b / 1024**3:.2f} GiB, reserva={reserva_gib:.2f} GiB) insuficiente para "
                    f"100% da PLE ({self.tabela_ple.total_bytes / 1024**3:.2f} GiB). "
                    f"Reduza FLASH_PAGINAS_POOL_QSA_TETO ou use FLASH_PLE_MODO=auto."
                )
            linhas_alvo = self.tabela_ple.total_linhas
        elif disponivel_b >= self.tabela_ple.total_bytes:
            linhas_alvo = self.tabela_ple.total_linhas
        else:
            linhas_alvo = disponivel_b // int(self.tabela_ple.colunas)

        lin_hbm3, lin_ram = self.tabela_ple.configurar_hibrido_hbm3(
            t,
            linhas_alvo,
            liberar_ram_promovida=True,
        )
        if lin_hbm3 > 0 and not self.tabela_ple._ram_prefixo_liberada:
            self._log(
                f"[motor] Aviso: madvise(MADV_DONTNEED) não liberou o prefixo PLE em RAM "
                f"({self.tabela_ple.ultimo_erro_madvise}); mantendo contabilidade RSS completa."
            )
        pct_hbm3 = 100.0 * float(lin_hbm3) / float(max(1, self.tabela_ple.total_linhas))
        self._log(
            f"[motor] PLE híbrida HBM3+RAM configurada em {time.monotonic() - t_ini:.2f}s "
            f"(modo={modo}, HBM3={self.tabela_ple.bytes_hbm3 / 1024**3:.2f} GiB [{pct_hbm3:.1f}% = {lin_hbm3:,} linhas], "
            f"RAM={self.tabela_ple.bytes_ram_ativos / 1024**3:.2f} GiB [{lin_ram:,} linhas], "
            f"reserva_hbm3={reserva_gib:.2f} GiB / total_hbm3={total_b / 1024**3:.2f} GiB)."
        )

    def _extrair_eos_ids(self) -> set[int]:
        """Coleta o conjunto de IDs de parada de turno do tokenizador/config do Qwen3.8.

        @return Conjunto de inteiros com IDs EOS / `<|im_end|>`.
        @llmdoc Evita vazamento de `<|im_end|>` ou `<|endoftext|>` na resposta ao cliente.
        """
        eos: set[int] = {248044}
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

    def _especificacoes_estados_compartilhados(self) -> list[tuple[str, tuple[int, ...], str]]:
        """Lista os 234 buffers persistentes `"estado"` (PLE, 36×GDN, 12×QSA target e 1×QSA draft) sem grafo N5.

        @return Lista ordenada de tuplas `(nome, forma, dtype_str)` idêntica aos buffers `"estado"` dos grafos N5.
        @llmdoc Permite ao modo boot rápido (`_modo_pular_n5_hipgraph=True`) alocar os exatos mesmos 234 pools HBM3
                consumidos por `prefill_mi300.py`, `CachePrefixoTier2RAM`, `ckpt_prompt` e `flash_decode_aux.so`
                sem construir nenhum grafo N5 na CPU.
        """
        specs: list[tuple[str, tuple[int, ...], str]] = [
            ("model.layers.1.ple.ple_ngram_state", (self._slots_estado, PLE_CAPS_MI300[0]), "i64"),
            (
                "model.layers.1.ple.ple_conv_state",
                (self._slots_estado, HC_LARGURA_QWEN38, PLE_CAPS_MI300[1]),
                "bf16",
            ),
        ]
        for cam in CAMADAS_GDN_QWEN38:
            pref_gdn = f"model.layers.{cam}.linear_attn"
            specs.append((f"{pref_gdn}.conv_state", (self._slots_estado, GDN_CONV_C_QWEN38, CONV_L_GDN), "bf16"))
            specs.append((f"{pref_gdn}.replayssm.ckpt", (self._slots_estado, 48, 128, 128), "f32"))
            specs.append((f"{pref_gdn}.replayssm.buf_k", (self._slots_estado, 48, CAP_REPLAYSSM, 128), "bf16"))
            specs.append((f"{pref_gdn}.replayssm.buf_u", (self._slots_estado, 48, CAP_REPLAYSSM, 128), "bf16"))
            specs.append((f"{pref_gdn}.replayssm.buf_g", (self._slots_estado, 48, CAP_REPLAYSSM), "f32"))
        prefixos_qsa = [f"model.layers.{cam}.self_attn" for cam in CAMADAS_QSA_QWEN38] + [
            "draft::model.layers.0.self_attn"
        ]
        usar_raw_cauda = bool(getattr(self, "_raw_key_cauda_por_slot", False))
        forma_raw_qsa = (
            (self._slots_estado, 64, 128)
            if usar_raw_cauda
            else (self.paginas_qsa, PAGINA_QSA, 1, 128)
        )
        for pref_qsa in prefixos_qsa:
            specs.append((f"{pref_qsa}.k_cache", (self.paginas_qsa, PAGINA_QSA, QSA_HKV_QWEN38, QSA_D_QWEN38), "bf16"))
            specs.append((f"{pref_qsa}.v_cache", (self.paginas_qsa, PAGINA_QSA, QSA_HKV_QWEN38, QSA_D_QWEN38), "bf16"))
            specs.append((f"{pref_qsa}.raw_key_cache", forma_raw_qsa, "bf16"))
            specs.append((f"{pref_qsa}.compressed_key_cache", (self.paginas_qsa, PAGINA_COMPRIMIDA_QSA, 1, 128), "bf16"))
        return specs

    def _alocar_estados_compartilhados(self, grafo_ref: Any = None) -> None:
        """Aloca na HBM3 todos os buffers `"estado"` (pool QSA paginado + pools GDN/PLE) uma única vez.

        @param grafo_ref Um dos grafos N5 (ou `None` no modo boot rápido sem N5, usando `_especificacoes_estados_compartilhados`).
        @return None
        @llmdoc Todos os buckets (`persistente.hsaco` e HIP Graph Occ=4) apontam para os exatos mesmos ponteiros HBM3.
                Quando `FLASH_RAW_KEY_CAUDA_SLOT=1` (padrão) e os exports `*_cauda_bf16` estão disponíveis no modo HIP Graph,
                aloca `raw_key_cache` como anel circular `[slots_estado, 64, 128]` por slot (`-3,25 GiB` HBM3 e `-10,81%` Tier-2).
        """
        t = self.torch
        lib_dec = getattr(self, "_lib_flash_decode", None)
        lib_pre = _obter_lib_prefill_hip(exigir=False)
        self._raw_key_cauda_por_slot = bool(
            grafo_ref is None
            and _interpretar_flag_bool_flash("FLASH_RAW_KEY_CAUDA_SLOT", padrao=True)
            and lib_dec is not None
            and hasattr(lib_dec, "mk_fn_qsa_batched_cauda_bf16")
            and lib_pre is not None
            and hasattr(lib_pre, "mk_qsa_prefill_pool_comp_cauda_bf16")
        )
        mapa_dt = {
            "f32": t.float32,
            "bf16": t.bfloat16,
            "fp8": t.uint8,
            "i32": t.int32,
            "i64": t.int64,
        }
        if grafo_ref is not None:
            itens = [(b.nome, b.forma, b.dtype) for b in grafo_ref.buffers if b.categoria == "estado"]
        else:
            itens = self._especificacoes_estados_compartilhados()
        sufixos_kv = (
            (".k_cache", ".v_cache", ".compressed_key_cache")
            if self._raw_key_cauda_por_slot
            else (".k_cache", ".v_cache", ".raw_key_cache", ".compressed_key_cache")
        )
        for nome, forma, dtype_str in itens:
            tensor = t.zeros(forma, dtype=mapa_dt[dtype_str], device="cuda:0")
            self.estados_gpu[nome] = tensor
            if nome.endswith(sufixos_kv):
                self._estados_kv_gpu[nome] = tensor
            else:
                self.estados_zeraveis.append(tensor)
                self._estados_slot_gpu[nome] = tensor
        t.cuda.synchronize()

    def _preparar_bucket_lote(
        self,
        *,
        B: int,
        T: int = T_PASSO_MTP,
        grafo: Any,
        ptr_ple: int,
        faixas_registradas: set[tuple[int, int]],
        fn_emprestar_gpu: Any,
        VinculoGPU: Any,
    ) -> tuple[dict[str, Any], list[Any], Any]:
        """Aloca buffers efêmeros/controles do bucket `(B, T)` e registra todas as faixas GPU antes de qualquer captura.

        @param B Tamanho do lote (`1, 2, 4` ou `8`).
        @param T Tokens por requisição (`4` para MTP3 ou `8` para Lookup `K=7`).
        @param grafo Grafo N5 construído para `requests=B, tokens_request=T`.
        @param ptr_ple Ponteiro device da tabela PLE na RAM pinned.
        @param faixas_registradas Conjunto compartilhado de `(ptr, nbytes)` já registrados em `mk_atom_emprestar`.
        @param fn_emprestar_gpu Binding ctypes de `mk_atom_emprestar`.
        @param VinculoGPU Classe `VinculoGPU`.
        @return Tupla `(buffers_lote, vinculos, catalogo)` pronta para `_capturar_bucket_lote`.
        @throws KeyError|ValueError|RuntimeError Se algum buffer divergir ou `mk_atom_emprestar` falhar.
        @llmdoc `sessao_runtime.so` exige que todo `mk_atom_emprestar` ocorra antes do primeiro `mk_capturar`.
                Compartilha os 5 tensores de controle GDN entre as 36 camadas lineares (5 H2D/passo em vez de 180).
        """
        t = self.torch
        mapa_dt = {
            "f32": t.float32,
            "bf16": t.bfloat16,
            "fp8": t.uint8,
            "i32": t.int32,
            "i64": t.int64,
        }
        sufixos_gdn_compartilhados = (
            ".linear_attn.conv.slot_in",
            ".linear_attn.conv.slot_out",
            ".linear_attn.conv.num_accepted",
            ".linear_attn.replayssm.slot_idx",
            ".linear_attn.replayssm.write_pos",
        )
        compartilhados_gdn: dict[str, Any] = {}
        buffers_lote: dict[str, Any] = {}

        for b in grafo.buffers:
            if b.categoria in ("peso", "estado"):
                continue
            dt = mapa_dt[b.dtype]
            chave_comp = None
            if b.categoria == "entrada":
                for suf in sufixos_gdn_compartilhados:
                    if b.nome.endswith(suf):
                        chave_comp = suf
                        break
            if chave_comp is not None:
                tensor = compartilhados_gdn.get(chave_comp)
                if tensor is None:
                    tensor = t.zeros(b.forma, dtype=dt, device="cuda:0")
                    compartilhados_gdn[chave_comp] = tensor
            else:
                tensor = t.zeros(b.forma, dtype=dt, device="cuda:0")
            buffers_lote[b.nome] = tensor

        # Inicializa controles constantes deste bucket `(B, T)`.
        tok2req = [r for r in range(B) for _ in range(T)]
        cu_seq = [r * T for r in range(B + 1)]
        buffers_lote["target.qsa.token_to_req"].copy_(t.tensor(tok2req, dtype=t.int32, device="cuda:0"))
        if "draft.qsa.requisicoes_reais" in buffers_lote:
            buffers_lote["draft.qsa.requisicoes_reais"].fill_(B)
        buffers_lote["model.layers.1.ple.query_start_loc"].copy_(t.tensor(cu_seq, dtype=t.int32, device="cuda:0"))
        buffers_lote["model.layers.1.ple.has_initial_state"].fill_(1)
        cu_gpu = t.tensor(cu_seq, dtype=t.int32, device="cuda:0")
        for cam in CAMADAS_GDN_QWEN38:
            buffers_lote[f"model.layers.{cam}.linear_attn.cu_seqlens"].copy_(cu_gpu)
        t.cuda.synchronize()

        # Monta vínculos e catálogo `expert_slot` reutilizando `pesos_gpu` e `estados_gpu`.
        vinculos: list[Any] = []
        catalogo = np.zeros((len(grafo.buffers), EXPERTS_QWEN38), dtype=np.uint64)
        for b in grafo.buffers:
            imutavel = 1 if b.categoria in ("peso", "entrada") else 0
            cod_dt = CODIGO_DTYPE_ABI[b.dtype]
            if b.nome == "model.layers.1.ple.ngram_embedding.weight":
                vinculos.append(VinculoGPU(ptr_ple, int(b.elementos), cod_dt, 1))
                continue

            tensor = self.pesos_gpu.get(b.nome)
            if tensor is None:
                tensor = self.estados_gpu.get(b.nome)
            if tensor is None:
                tensor = buffers_lote.get(b.nome)
            if tensor is None:
                raise KeyError(f"Buffer do grafo B={B} sem tensor alocado: {b.nome} (cat={b.categoria}, forma={b.forma})")
            if int(tensor.numel()) != int(b.elementos):
                raise ValueError(
                    f"Buffer {b.nome} (B={B}) com elementos divergentes: tensor={tensor.numel()} vs grafo={b.elementos}"
                )
            ptr = int(tensor.data_ptr())
            nbytes = int(tensor.numel() * tensor.element_size())
            chave_faixa = (ptr, nbytes)
            if chave_faixa not in faixas_registradas:
                if fn_emprestar_gpu(self.backend.sessao, ctypes.c_uint64(ptr), ctypes.c_uint64(nbytes)):
                    raise RuntimeError(
                        f"mk_atom_emprestar falhou para {b.nome} (B={B}, ptr=0x{ptr:x}, bytes={nbytes}): "
                        f"{self.backend._erro()}"
                    )
                faixas_registradas.add(chave_faixa)
            vinculos.append(VinculoGPU(ptr, int(b.elementos), cod_dt, imutavel))

            if b.resolucao == "expert_slot":
                if int(tensor.shape[0]) != EXPERTS_QWEN38:
                    raise ValueError(f"Banco expert_slot {b.nome} com shape[0]={tensor.shape[0]} != {EXPERTS_QWEN38}")
                stride_bytes = int(tensor[0].numel() * tensor.element_size())
                catalogo[b.id, :] = np.uint64(ptr) + np.arange(EXPERTS_QWEN38, dtype=np.uint64) * np.uint64(
                    stride_bytes
                )

        return buffers_lote, vinculos, catalogo

    def _capturar_bucket_lote(
        self,
        *,
        B: int,
        T: int = T_PASSO_MTP,
        grafo: Any,
        buffers_lote: dict[str, Any],
        vinculos: list[Any],
        catalogo: Any,
        anexar_cadeia: Any,
    ) -> ContextoLoteMI300:
        """Captura o grafo `(B, T)` e anexa o programa estático (`608 CTAs`) sobre os vínculos já emprestados.

        @param B Tamanho do lote (`1, 2, 4` ou `8`).
        @param T Tokens por requisição (`4` para MTP3 ou `8` para Lookup `K=7`).
        @param grafo Grafo N5 construído para `requests=B, tokens_request=T`.
        @param buffers_lote Dicionário de buffers efêmeros/controles do bucket `(B, T)`.
        @param vinculos Lista de `VinculoGPU` já registrados em `mk_atom_emprestar`.
        @param catalogo Tabela `uint64 [nbuffers, 512]` de endereços `expert_slot`.
        @param anexar_cadeia Função `cadeia_producao_serving_mi300.anexar`.
        @return Instância `ContextoLoteMI300` pronta para replay em `(B, T)`.
        @throws RuntimeError Se a captura ou o anexo do programa estático falharem.
        @llmdoc Executado após todos os buckets terem concluído `_preparar_bucket_lote`.
        """
        t = self.torch
        M = B * T

        t_cap = time.monotonic()
        self._log(
            f"[motor] Capturando grafo N5 B={B} T={T} (M={M}) e anexando plano estático ({GRID_CAMPEAO_MI300} = 608 CTAs)..."
        )
        captura = self.backend.capturar(grafo, vinculos, catalogo, seed=0)
        recibo = anexar_cadeia(self.backend, captura, grafo, t, modelo="target", M=M)
        if recibo is None:
            raise RuntimeError(f"Falha ao anexar cadeia estática de produção à captura B={B} T={T} (M={M})")
        self._log(
            f"[motor] Captura B={B} T={T} (M={M}) pronta em {time.monotonic() - t_cap:.1f}s "
            f"(grid={recibo.get('grid')}, cache={recibo.get('plano_cache', {}).get('estado')})"
        )

        gdn0 = f"model.layers.{CAMADAS_GDN_QWEN38[0]}.linear_attn"
        buf_mtp_tokens = buffers_lote["mtp.tokens"]
        buf_mtp_num_bonus = buffers_lote["mtp.num_bonus"]
        buf_mtp_drafts = buffers_lote.get("mtp.draft_token_ids")

        h_target_ids = t.empty((M + 1,), dtype=t.int32, pin_memory=True)
        h_ple_ids = t.empty((M,), dtype=t.int64, pin_memory=True)
        h_ple_slot = t.empty((B,), dtype=t.int32, pin_memory=True)
        h_ple_acc = t.empty((B,), dtype=t.int32, pin_memory=True)
        h_qsa_slot = t.empty((M,), dtype=t.int64, pin_memory=True)
        h_qsa_lpos = t.empty((M,), dtype=t.int64, pin_memory=True)
        h_qsa_cslot = t.empty((M,), dtype=t.int64, pin_memory=True)
        h_qsa_pos = t.empty((3, M), dtype=t.int64, pin_memory=True)
        h_qsa_seqlen = t.empty((B,), dtype=t.int32, pin_memory=True)
        h_gdn_slot = t.empty((B,), dtype=t.int32, pin_memory=True)
        h_gdn_acc = t.empty((B,), dtype=t.int32, pin_memory=True)
        h_gdn_wp = t.zeros((self._slots_estado,), dtype=t.int32, pin_memory=True)
        h_out_num_bonus = t.empty((B,), dtype=buf_mtp_num_bonus.dtype, pin_memory=True)
        h_out_tokens = t.empty((B, T), dtype=buf_mtp_tokens.dtype, pin_memory=True)
        h_out_drafts = (
            t.empty(tuple(buf_mtp_drafts.shape), dtype=buf_mtp_drafts.dtype, pin_memory=True)
            if buf_mtp_drafts is not None
            else None
        )

        return ContextoLoteMI300(
            B=B,
            M=M,
            T=T,
            captura=captura,
            recibo_cadeia=recibo,
            buffers_lote=buffers_lote,
            ctl_target_ids=buffers_lote["target.input_ids"],
            ctl_ple_ids=buffers_lote["model.layers.1.ple.input_ids"],
            ctl_ple_slot_in=buffers_lote["model.layers.1.ple.slot_in"],
            ctl_ple_slot_out=buffers_lote["model.layers.1.ple.slot_out"],
            ctl_ple_num_acc=buffers_lote["model.layers.1.ple.num_accepted"],
            ctl_qsa_bt=buffers_lote["target.qsa.block_tables"],
            ctl_qsa_slot=buffers_lote["target.qsa.slot_mapping"],
            ctl_qsa_lpos=buffers_lote["target.qsa.logical_positions"],
            ctl_qsa_cslot=buffers_lote["target.qsa.compressed_slot_mapping"],
            ctl_qsa_seqlen=buffers_lote["target.qsa.seq_lens"],
            ctl_qsa_pos=buffers_lote["target.qsa.positions"],
            ctl_gdn_wp=buffers_lote[f"{gdn0}.replayssm.write_pos"],
            ctl_gdn_slot_idx=buffers_lote[f"{gdn0}.replayssm.slot_idx"],
            ctl_gdn_conv_in=buffers_lote[f"{gdn0}.conv.slot_in"],
            ctl_gdn_conv_out=buffers_lote[f"{gdn0}.conv.slot_out"],
            ctl_gdn_conv_acc=buffers_lote[f"{gdn0}.conv.num_accepted"],
            buf_logits=buffers_lote.get("target.logits"),
            buf_mixed_final=buffers_lote.get("model.hyper_connection_mixer.mix.saida"),
            buf_hyper_final=buffers_lote.get("model.hyper_connection_mixer.hyper_input"),
            buf_mtp_tokens=buf_mtp_tokens,
            buf_mtp_num_bonus=buf_mtp_num_bonus,
            buf_mtp_drafts=buf_mtp_drafts,
            h_target_ids=h_target_ids,
            h_ple_ids=h_ple_ids,
            h_ple_slot=h_ple_slot,
            h_ple_acc=h_ple_acc,
            h_qsa_slot=h_qsa_slot,
            h_qsa_lpos=h_qsa_lpos,
            h_qsa_cslot=h_qsa_cslot,
            h_qsa_pos=h_qsa_pos,
            h_qsa_seqlen=h_qsa_seqlen,
            h_gdn_slot=h_gdn_slot,
            h_gdn_acc=h_gdn_acc,
            h_gdn_wp=h_gdn_wp,
            h_out_num_bonus=h_out_num_bonus,
            h_out_tokens=h_out_tokens,
            h_out_drafts=h_out_drafts,
            np_target_ids=h_target_ids.numpy(),
            np_ple_ids=h_ple_ids.numpy(),
            np_ple_slot=h_ple_slot.numpy(),
            np_ple_acc=h_ple_acc.numpy(),
            np_qsa_slot=h_qsa_slot.numpy(),
            np_qsa_lpos=h_qsa_lpos.numpy(),
            np_qsa_cslot=h_qsa_cslot.numpy(),
            np_qsa_pos=h_qsa_pos.numpy(),
            np_qsa_seqlen=h_qsa_seqlen.numpy(),
            np_gdn_slot=h_gdn_slot.numpy(),
            np_gdn_acc=h_gdn_acc.numpy(),
            np_gdn_wp=h_gdn_wp.numpy(),
            np_out_num_bonus=h_out_num_bonus.numpy(),
            np_out_tokens=h_out_tokens.numpy(),
            np_out_drafts=h_out_drafts.numpy() if h_out_drafts is not None else None,
            bt_cache_faixas=[(-1, -1) for _ in range(B)],
        )

    def _cache_ram_habilitado(self) -> bool:
        """Indica se o cache multi-prefixo Tier 2 em RAM está ativo com orçamento positivo.

        @return `True` quando `_cache_ram` está inicializado e com orçamento de bytes `> 0`.
        @llmdoc Compatível tanto com `CachePrefixoTier2RAM` atual quanto com implementações que exponham `.habilitado`.
        """
        cache = getattr(self, "_cache_ram", None)
        if cache is None:
            return False
        if hasattr(cache, "habilitado"):
            return bool(cache.habilitado)
        return int(getattr(cache, "_orcamento_bytes", 0)) > 0

    def _fork_h2h_cow_ativo(self) -> bool:
        """Indica se o Fork H2H Copy-on-Write (`FLASH_FORK_H2H_COW`) está habilitado (padrão `True`).

        @return `True` para compartilhar páginas via `compartilhar_paginas_cow` + isolar a última página;
                `False` para usar o fallback por cópia de runs contíguos HBM3->HBM3.
        @throws ValueError Se `FLASH_FORK_H2H_COW` contiver valor booleano inválido (fail-loud).
        @llmdoc Lê `FLASH_FORK_H2H_COW` dinamicamente quando presente no ambiente (facilitando A/B e testes
                com `monkeypatch.setenv`) ou respeita o atributo `_fork_h2h_cow` do motor (padrão `True`).
        """
        if "FLASH_FORK_H2H_COW" in os.environ:
            return _interpretar_flag_bool_flash("FLASH_FORK_H2H_COW", padrao=True)
        attr = getattr(self, "_fork_h2h_cow", None)
        if attr is not None:
            return bool(attr)
        return True

    def _garantir_paginas_slot(
        self,
        estado: EstadoSlotMI300,
        tokens_necessarios: int,
        *,
        pos_escrita_inicio: int | None = None,
    ) -> None:
        """Garante páginas físicas QSA para `estado` e isola via CoW qualquer página compartilhada antes de escrita.

        @param estado Slot ativo que crescerá ou receberá escritas KV.
        @param tokens_necessarios Quantidade total de tokens (posição + janela especulativa).
        @param pos_escrita_inicio Menor posição lógica de token que será escrita (ou `None` se só alocação).
        @return None
        @llmdoc Preserva 100% de compatibilidade com mocks simples de `garantir_paginas` (4 argumentos posicionais)
                e possui custo O(1) (`paginas_compartilhadas_total == 0`) quando nenhuma página está compartilhada.
        """
        aloc = self._alocador_qsa
        if (
            pos_escrita_inicio is not None
            and int(getattr(aloc, "paginas_compartilhadas_total", 0)) > 0
            and hasattr(aloc, "isolar_pagina_cow")
            and hasattr(aloc, "refcount_pagina")
            and estado.paginas
        ):
            kv_dict = getattr(self, "_estados_kv_gpu", None)
            if kv_dict:
                pags_alvo = (int(tokens_necessarios) + PAGINA_QSA - 1) // PAGINA_QSA
                idx_ini = max(0, int(pos_escrita_inicio) // PAGINA_QSA)
                idx_fim = min(len(estado.paginas), max(idx_ini + 1, pags_alvo))
                tensores_kv: list[Any] | None = None
                for idx_p in range(idx_ini, idx_fim):
                    if aloc.refcount_pagina(estado.paginas[idx_p]) > 1:
                        if tensores_kv is None:
                            tensores_kv = list(kv_dict.values())
                        aloc.isolar_pagina_cow(
                            estado,
                            idx_p,
                            tensores_kv,
                            self._slots,
                            self._resetar_estado_slot,
                        )
        aloc.garantir_paginas(estado, tokens_necessarios, self._slots, self._resetar_estado_slot)

    def _sincronizar_draft_pendente(
        self,
        estado: EstadoSlotMI300,
        paginas_gpu: Any | None = None,
    ) -> None:
        """Descarrega em lote as posições pendentes do KV draft MTP acumuladas durante `T=8` Lookup.

        @param estado Slot ativo ou ocioso com pendências em `draft_pendente_*`.
        @param paginas_gpu Tensor `int64` opcional já materializado com as páginas do slot.
        @return None
        @llmdoc Mantém 100% de paridade (`δ = 0`) no KV cache de `draft::model.layers.0.self_attn.*`
                antes do próximo passo `T=4` MTP3, continuação de prefixo ou snapshot no Tier 2 RAM.
        """
        if not estado.draft_pendente_h or estado.draft_pendente_pos is None:
            estado.draft_pendente_pos = None
            estado.draft_pendente_h.clear()
            estado.draft_pendente_ids.clear()
            return
        t = self.torch
        x_cat = t.cat(estado.draft_pendente_h, dim=0)
        ids_cat = t.tensor(estado.draft_pendente_ids, dtype=t.long, device=x_cat.device)
        aloc = getattr(self, "_alocador_qsa", None)
        if (
            aloc is not None
            and int(getattr(aloc, "paginas_compartilhadas_total", 0)) > 0
            and hasattr(aloc, "isolar_pagina_cow")
            and hasattr(aloc, "refcount_pagina")
            and estado.paginas
        ):
            kv_dict = getattr(self, "_estados_kv_gpu", None)
            if kv_dict:
                pos_dp = max(0, int(estado.draft_pendente_pos))
                idx_dp_ini = pos_dp // PAGINA_QSA
                idx_dp_fim = min(
                    len(estado.paginas),
                    (pos_dp + max(1, len(estado.draft_pendente_ids)) + PAGINA_QSA - 1) // PAGINA_QSA,
                )
                tensores_kv_dp: list[Any] | None = None
                isolou_dp = False
                for idx_dp in range(idx_dp_ini, idx_dp_fim):
                    if aloc.refcount_pagina(estado.paginas[idx_dp]) > 1:
                        if tensores_kv_dp is None:
                            tensores_kv_dp = list(kv_dict.values())
                        aloc.isolar_pagina_cow(
                            estado,
                            idx_dp,
                            tensores_kv_dp,
                            self._slots,
                            self._resetar_estado_slot,
                        )
                        isolou_dp = True
                if isolou_dp:
                    paginas_gpu = None
        if paginas_gpu is None:
            paginas_gpu = self._alocador_qsa.obter_paginas_gpu(estado)
        cos_cache = self.pesos_gpu.get(
            "draft::model.layers.0.self_attn.rotary_emb.cos_cache",
            self.pesos_gpu["model.layers.3.self_attn.rotary_emb.cos_cache"],
        )
        sin_cache = self.pesos_gpu.get(
            "draft::model.layers.0.self_attn.rotary_emb.sin_cache",
            self.pesos_gpu["model.layers.3.self_attn.rotary_emb.sin_cache"],
        )
        cfg_mrope = getattr(self, "_cfg_visao", None)
        with t.inference_mode():
            _executar_camada_draft_mtp(
                t,
                x_cat,
                ids_cat,
                inicio_pos=int(estado.draft_pendente_pos),
                pagina_base=0,
                pesos_gpu=self.pesos_gpu,
                buffers_gpu=self.estados_gpu,
                cos_cache=cos_cache,
                sin_cache=sin_cache,
                paginas_slot=paginas_gpu,
                rope_deslocamento=1 + int(estado.mrope_delta),
                mrope_section=cfg_mrope.mrope_section if cfg_mrope is not None else (11, 11, 10),
                mrope_interleaved=cfg_mrope.mrope_interleaved if cfg_mrope is not None else True,
                slot=estado.slot_id,
            )
        estado.draft_pendente_pos = None
        estado.draft_pendente_h.clear()
        estado.draft_pendente_ids.clear()
        estado.draft_pos_sinc = max(int(getattr(estado, "draft_pos_sinc", 0)), len(estado.tokens_em_cache))

    def _min_tokens_tier2_salvar(self) -> int:
        """Retorna o piso mínimo de tokens para salvar snapshot no cache Tier 2 RAM (Ciclo 6C).

        @return Inteiro `>= 1` lido de `MK_TIER2_MIN_TOKENS_SALVAR` ou `CACHE_RAM_MIN_TOKENS` (`512`) por padrão.
        @llmdoc Permite ajustar o limiar via ambiente sem alterar o contrato padrão validado nos testes.
        """
        bruto = os.environ.get("MK_TIER2_MIN_TOKENS_SALVAR", "").strip()
        if bruto:
            try:
                val = int(bruto)
                if val >= 1:
                    return val
            except ValueError:
                pass
        return CACHE_RAM_MIN_TOKENS

    def _preaquecer_tier2_startup(self) -> None:
        """Pré-aquece slabs `uint8` pinados do Tier-2 e 1 buffer de staging GPU uma única vez no startup (Ciclo 6C).

        @return None
        @llmdoc Executa 1 única vez no `__init__` antes de abrir o servidor (ZERO thread background durante prefills,
                preservando `reserva_slabs_u8_bytes == 0`), eliminando os `~400–550 ms` de `hipHostMalloc` frio
                síncrono na primeira evicção de slots (ex.: `B4_T00`). Controlado por `MK_TIER2_PREAQUECER_STARTUP_MB`.
        """
        if not self._cache_ram_habilitado():
            return
        try:
            mb_alvo = int(
                os.environ.get("MK_TIER2_PREAQUECER_STARTUP_MB", str(TIER2_PREAQUECER_STARTUP_MB_PADRAO)).strip()
            )
        except ValueError:
            mb_alvo = TIER2_PREAQUECER_STARTUP_MB_PADRAO
        if mb_alvo > 0 and hasattr(self._cache_ram, "pre_aquecer_slabs_u8_startup"):
            t0 = time.monotonic()
            slabs_aloc = self._cache_ram.pre_aquecer_slabs_u8_startup(alvo_bytes=mb_alvo * 1024 * 1024)
            if slabs_aloc > 0:
                self._log(
                    f"[motor] Tier-2 RAM pré-aquecido no startup: {slabs_aloc} slabs pinned "
                    f"({slabs_aloc * 32} MiB) em {(time.monotonic() - t0) * 1000.0:.1f} ms (0 thread background)."
                )
        # Pré-aloca 1 buffer de staging GPU para estados recorrentes quando há tensores CUDA.
        estados_gpu_map = getattr(self, "_estados_slot_gpu", None)
        if estados_gpu_map and any(bool(getattr(v, "is_cuda", False)) for v in estados_gpu_map.values()):
            anel = getattr(self, "_staging_estados_tier2_gpu", None)
            if anel is None:
                anel = []
                self._staging_estados_tier2_gpu = anel
            if not anel:
                try:
                    t = self.torch
                    est_stg = {
                        nome: t.empty(tuple(tensor[0].shape), dtype=tensor.dtype, device=tensor.device)
                        for nome, tensor in estados_gpu_map.items()
                        if bool(getattr(tensor, "is_cuda", False))
                    }
                    anel.append({"estados": est_stg, "h_alvo": None, "evento_d2h": None})
                    bytes_stg = sum(int(v.numel()) * int(v.element_size()) for v in est_stg.values())
                    self._log(
                        f"[motor] Tier-2 staging HBM3 pré-alocado: 1/{TIER2_STAGING_SLOTS_GPU_PADRAO} buffer "
                        f"({bytes_stg / (1024.0 * 1024.0):.1f} MiB; teto {TIER2_STAGING_SLOTS_GPU_PADRAO} buffers = "
                        f"{(bytes_stg * TIER2_STAGING_SLOTS_GPU_PADRAO) / (1024.0 * 1024.0):.1f} MiB fora do pool KV)."
                    )
                except Exception:
                    pass
        self._prealocar_ckpt_prompt_pinned_startup()

    def _novo_uid_geracao_cow(self) -> str:
        """Gera um identificador único de geração CoW para deduplicação exata de páginas físicas compartilhadas no Tier 2.

        @return String única no formato `fncow_<seq>`.
        @llmdoc Escopo isolado de páginas CoW imutáveis (`[0, pos_cow_compartilhado)`): nunca cruza slots sem
                compartilhamento físico de páginas HBM3.
        """
        seq = int(getattr(self, "_seq_uid_cow", 0)) + 1
        self._seq_uid_cow = seq
        return f"fncow_{seq}"

    def _alocar_dict_ckpt_prompt_pinned(self, s_id: int, *, usar_pinned: bool) -> dict[str, Any]:
        """Aloca `ckpt_prompt_estados` a partir de 1 único slab CPU contíguo alinhado a 256 bytes.

        @param s_id Índice do slot de referência para shapes/dtypes em `self._estados_slot_gpu`.
        @param usar_pinned Se `True`, aloca o slab em memória pinada numa única chamada `hipHostMalloc`.
        @return Dicionário `{nome_estado: tensor_cpu}` fatiado do slab contíguo.
        @llmdoc Substitui 74 chamadas `hipHostMalloc` separadas (~65 ms/slot) por 1 único slab contíguo.
        """
        t = self.torch
        alinh = 256
        meta: list[tuple[str, tuple[int, ...], Any, int, int]] = []
        off = 0
        for nome_est, tensor_gpu in self._estados_slot_gpu.items():
            sub = tensor_gpu[s_id]
            forma = tuple(int(d) for d in sub.shape)
            nbytes = int(sub.numel()) * int(tensor_gpu.element_size())
            meta.append((nome_est, forma, tensor_gpu.dtype, off, nbytes))
            off += ((nbytes + alinh - 1) // alinh) * alinh
        if off <= 0:
            return {
                nome_est: t.empty(tuple(tensor_gpu[s_id].shape), dtype=tensor_gpu.dtype, device="cpu", pin_memory=usar_pinned)
                for nome_est, tensor_gpu in self._estados_slot_gpu.items()
            }
        try:
            slab = t.empty((off,), dtype=t.uint8, device="cpu", pin_memory=usar_pinned)
            saida: dict[str, Any] = {}
            for nome_est, forma, dt_e, off_i, nbytes_i in meta:
                saida[nome_est] = slab[off_i : off_i + nbytes_i].view(dt_e).reshape(forma)
            return saida
        except (RuntimeError, TypeError, AttributeError):
            novos: dict[str, Any] = {}
            for nome_est, tensor_gpu in self._estados_slot_gpu.items():
                forma_est = tuple(tensor_gpu[s_id].shape)
                try:
                    novos[nome_est] = t.empty(forma_est, dtype=tensor_gpu.dtype, device="cpu", pin_memory=usar_pinned)
                except (RuntimeError, TypeError, AttributeError):
                    novos[nome_est] = t.empty(forma_est, dtype=tensor_gpu.dtype, device="cpu")
            return novos

    def _prealocar_ckpt_prompt_pinned_startup(self) -> None:
        """Pré-aloca 1 slab pinado contíguo de `ckpt_prompt_estados` por slot no startup, eliminando `hipHostMalloc` em runtime.

        @return None
        @llmdoc Elimina os `~65 ms × 7 = 455 ms` de alocação fria `pin_memory=True` na 1ª onda `B=8` CoW.
        """
        t = self.torch
        cuda_mod = getattr(t, "cuda", None)
        if cuda_mod is None or not callable(getattr(cuda_mod, "is_available", None)) or not cuda_mod.is_available():
            return
        estados_gpu_map = getattr(self, "_estados_slot_gpu", None)
        if not estados_gpu_map or not any(bool(getattr(v, "is_cuda", False)) for v in estados_gpu_map.values()):
            return
        t0 = time.monotonic()
        alocados = 0
        bytes_tot = 0
        inf_mode = getattr(t, "inference_mode", None)
        ctx_inf = inf_mode(False) if callable(inf_mode) else contextlib.nullcontext()
        with ctx_inf:
            for st in self._slots:
                if st.ckpt_prompt_estados is not None:
                    continue
                try:
                    st.ckpt_prompt_estados = self._alocar_dict_ckpt_prompt_pinned(st.slot_id, usar_pinned=True)
                    alocados += 1
                    bytes_tot += sum(int(v.numel()) * int(v.element_size()) for v in st.ckpt_prompt_estados.values())
                except Exception:
                    break
        if alocados > 0:
            self._log(
                f"[motor] Buffers pinned ckpt_prompt pré-alocados no startup: {alocados}/{len(self._slots)} slots "
                f"({bytes_tot / (1024.0 * 1024.0):.1f} MiB) em {(time.monotonic() - t0) * 1000.0:.1f} ms."
            )

    def _sincronizar_d2h_tier2_seguro(self) -> None:
        """Drena a stream DMA do cache Tier-2 em caminhos de erro/fallback antes de liberar páginas/staging (`77eab502` #3).

        @return None
        @llmdoc Evita race read-after-free de SDMA caso `salvar_slot_assincrono` falhe no meio da fila D2H ou retorne
                sem `evento_copia` após iniciar transferências assíncronas.
        """
        cache = getattr(self, "_cache_ram", None)
        sinc_cache = getattr(cache, "sincronizar_stream_copia", None)
        if callable(sinc_cache):
            try:
                sinc_cache()
                return
            except Exception:
                pass
        cuda_mod = getattr(getattr(self, "torch", None), "cuda", None)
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
        """Copia estados recorrentes CUDA do slot para um buffer de staging HBM3 (~25 µs D2D) antes do D2H (Ciclo 6C).

        @param estados_salvar Mapa `{nome: tensor}` dos estados recorrentes do slot a salvar.
        @param h_salvar Tensor opcional do último estado oculto `h_alvo_ultimo`.
        @return Tupla `(estados_para_d2h, h_para_d2h, descritor_staging_ou_None)`.
        @llmdoc Quando todos os tensores já residem em CPU (ex.: `ckpt_prompt_estados`), retorna os objetos originais
                sem cópia nem alocação. Para tensores CUDA, executa D2D na `current_stream()` em HBM3 (`5,3 TB/s`),
                permitindo zerar e reusar o slot imediatamente enquanto o D2H GPU->RAM corre assíncrono em `stream_copia`.
        """
        tem_est_cuda = any(bool(getattr(v, "is_cuda", False)) for v in estados_salvar.values())
        tem_h_cuda = h_salvar is not None and bool(getattr(h_salvar, "is_cuda", False))
        if not tem_est_cuda and not tem_h_cuda:
            return estados_salvar, h_salvar, None

        anel: list[dict[str, Any]] | None = getattr(self, "_staging_estados_tier2_gpu", None)
        if anel is None:
            anel = []
            self._staging_estados_tier2_gpu = anel

        stg: dict[str, Any] | None = None
        for cand in anel:
            ev_ant = cand.get("evento_d2h")
            if ev_ant is None:
                stg = cand
                break
            q_fn = getattr(ev_ant, "query", None)
            if callable(q_fn) and bool(q_fn()):
                cand["evento_d2h"] = None
                stg = cand
                break

        if stg is None:
            if len(anel) < TIER2_STAGING_SLOTS_GPU_PADRAO:
                stg = {"estados": {}, "h_alvo": None, "evento_d2h": None}
                anel.append(stg)
            else:
                cursor = int(getattr(self, "_staging_estados_tier2_cursor", 0)) % len(anel)
                self._staging_estados_tier2_cursor = (cursor + 1) % len(anel)
                stg = anel[cursor]
                ev_ant = stg.get("evento_d2h")
                if ev_ant is not None:
                    cuda_mod = getattr(self.torch, "cuda", None)
                    cur_st_fn = getattr(cuda_mod, "current_stream", None) if cuda_mod is not None else None
                    if callable(cur_st_fn):
                        cur_st_fn().wait_event(ev_ant)
                    elif callable(getattr(ev_ant, "synchronize", None)):
                        ev_ant.synchronize()
                    stg["evento_d2h"] = None

        mapa_staged: dict[str, Any] = {}
        bufs_est: dict[str, Any] = stg["estados"]
        for nome_e, src_e in estados_salvar.items():
            if not bool(getattr(src_e, "is_cuda", False)):
                mapa_staged[nome_e] = src_e
                continue
            src_det = src_e.detach()
            dst_e = bufs_est.get(nome_e)
            if (
                dst_e is None
                or tuple(dst_e.shape) != tuple(src_det.shape)
                or dst_e.dtype != src_det.dtype
                or dst_e.device != src_det.device
            ):
                dst_e = src_det.clone()
                bufs_est[nome_e] = dst_e
            else:
                dst_e.copy_(src_det, non_blocking=True)
            mapa_staged[nome_e] = dst_e

        h_staged = h_salvar
        if tem_h_cuda and h_salvar is not None:
            h_det = h_salvar.detach()
            dst_h = stg.get("h_alvo")
            if (
                dst_h is None
                or tuple(dst_h.shape) != tuple(h_det.shape)
                or dst_h.dtype != h_det.dtype
                or dst_h.device != h_det.device
            ):
                dst_h = h_det.clone()
                stg["h_alvo"] = dst_h
            else:
                dst_h.copy_(h_det, non_blocking=True)
            h_staged = dst_h

        return mapa_staged, h_staged, stg

    def _liberar_plano_fork_pendente(self, estado: EstadoSlotMI300) -> None:
        """Descarta eventual plano de Fork H2H pendente em `estado`, decrementando `em_uso_fork`.

        @param estado Slot cujo plano pendente será limpo.
        @return None
        @llmdoc Evita vazamento de referência `em_uso_fork` em cancelamentos, erros ou nova seleção do slot.
        """
        plano = getattr(estado, "fork_h2h_pendente", None)
        if plano is not None:
            plano.ckpt.em_uso_fork = max(0, int(plano.ckpt.em_uso_fork) - 1)
            estado.fork_h2h_pendente = None

    def _resetar_estado_slot(self, estado: EstadoSlotMI300, *, salvar_em_ram: bool = True) -> None:
        """Zera os estados recorrentes (GDN/PLE), devolve as páginas QSA do slot e limpa o índice Lookup.

        @param estado Instância `EstadoSlotMI300` cujo slot será limpo.
        @param salvar_em_ram Se `True` e o slot contiver prefixo elegível (`>= 512` tokens, texto puro e
               `h_alvo_ultimo` presente), salva snapshot compacto no cache Tier 2 RAM antes de zerar.
               Passe `False` em resets por erro/falha de trabalho ou inicialização/encerramento.
        @return None
        @llmdoc Prioriza sempre `ckpt_prompt_tokens` (checkpoint limpo pré-`<think>`/`tool_use`) sobre
                `tokens_em_cache`, porque no caminho HIP Graph Occ=4 `gdn_write_pos` permanece `0` após
                o decode (o código anterior salvava o turno com `<think>` e resultava em 0% de hits no
                Tier 2 RAM). Persiste também multi-checkpoints `16k` elegíveis aproveitando deduplicação
                de blocos KV no `CachePrefixoTier2RAM`. Incrementa `estado.geracao` e invalida `ckpts_prefixo`.
        """
        s = estado.slot_id
        self._liberar_plano_fork_pendente(estado)
        estado.ckpt_pos_pendente = None
        estado.entrada_ram_pendente = None
        if salvar_em_ram:
            self._materializar_estado_b1_se_pendente(estado)
            self._garantir_gdn_comitado_slots([s])
        else:
            self._materializar_estado_b1_se_pendente(estado, descartar=True)
        evento_kv_d2h: Any | None = None
        if salvar_em_ram and self._cache_ram_habilitado() and estado.paginas:
            # Prioriza SEMPRE `ckpt_prompt_*` (corte pré-`<|im_start|>assistant\n<think>`) quando válido
            # em texto puro — inclusive no caminho HIP Graph Occ=4 onde `gdn_write_pos == 0` pós-decode —
            # recuando para `tokens_em_cache` apenas quando não há checkpoint pré-sufixo válido.
            min_toks_ram = self._min_tokens_tier2_salvar()
            tokens_salvar: list[int] | None = None
            estados_salvar: dict[str, Any] | None = None
            h_salvar: Any = None
            wp_salvar = 0
            acc_salvar = 1
            pos_puro_salvar = 0
            tag_puro_salvar = ""
            if (
                len(estado.ckpt_prompt_tokens) >= min_toks_ram
                and estado.ckpt_prompt_h_alvo is not None
                and estado.ckpt_prompt_estados is not None
                and not estado.ckpt_prompt_digest_midia
            ):
                n_pags_ckpt = (len(estado.ckpt_prompt_tokens) + PAGINA_QSA - 1) // PAGINA_QSA
                if 0 < n_pags_ckpt <= len(estado.paginas):
                    self._sincronizar_evento_ckpt_prompt(estado)
                    tokens_salvar = estado.ckpt_prompt_tokens
                    estados_salvar = estado.ckpt_prompt_estados
                    h_salvar = estado.ckpt_prompt_h_alvo
                    wp_salvar = 0
                    acc_salvar = 1
                    pos_puro_salvar = min(
                        len(tokens_salvar),
                        max(0, int(getattr(estado, "ckpt_prompt_pos_prefill_puro", 0))),
                    )
                    tag_puro_salvar = str(getattr(estado, "ckpt_prompt_tag_prefill_puro", "") or "")
                    uid_cow_salvar = str(getattr(estado, "ckpt_prompt_uid_geracao_cow", "") or "")
                    pos_cow_salvar = min(
                        len(tokens_salvar),
                        max(0, int(getattr(estado, "ckpt_prompt_pos_cow_compartilhado", 0))),
                    )
            if (
                tokens_salvar is None
                and len(estado.tokens_em_cache) >= min_toks_ram
                and estado.h_alvo_ultimo is not None
                and estado.gdn_write_pos == 0
                and not estado.digest_midia
            ):
                if estado._ple_ngram_sujo_hipgraph:
                    self._sincronizar_ple_ngram_slot_flash(estado)
                if estado.draft_pendente_h:
                    self._sincronizar_draft_pendente(estado)
                tokens_salvar = estado.tokens_em_cache
                estados_salvar = {nome: tensor[s] for nome, tensor in self._estados_slot_gpu.items()}
                h_salvar = estado.h_alvo_ultimo
                wp_salvar = estado.gdn_write_pos
                acc_salvar = estado.num_accepted_prev
                pos_puro_salvar = min(
                    len(tokens_salvar),
                    max(0, int(getattr(estado, "pos_prefill_puro", 0))),
                )
                tag_puro_salvar = str(getattr(estado, "tag_prefill_puro", "") or "")
                uid_cow_salvar = str(getattr(estado, "uid_geracao_cow", "") or "")
                pos_cow_salvar = min(
                    len(tokens_salvar),
                    max(0, int(getattr(estado, "pos_cow_compartilhado", 0))),
                )
            if tokens_salvar is None:
                uid_cow_salvar = str(getattr(estado, "uid_geracao_cow", "") or "")
                pos_cow_salvar = max(0, int(getattr(estado, "pos_cow_compartilhado", 0)))

            tag_dedup_princ = (
                tag_puro_salvar
                if tag_puro_salvar
                else (TAG_CAMINHO_DEDUP_PREFILL_FLASH if pos_puro_salvar > 0 else "")
            )

            # Pré-filtra multi-checkpoints elegíveis para habilitar dedup intra-slot bit-idêntico apenas quando útil.
            ckpts_multi = getattr(estado, "ckpts_prefixo", None)
            ckpts_multi_elegiveis: list[tuple[int, CheckpointPrefixoMI300]] = []
            if ckpts_multi and isinstance(self._cache_ram, CachePrefixoTier2RAM):
                tam_princ_pre = len(tokens_salvar) if tokens_salvar is not None else 0
                draft_sinc_pre = int(getattr(estado, "draft_pos_sinc", 0))
                for pos_c, ckpt in sorted(ckpts_multi.items(), key=lambda par: par[0], reverse=True):
                    if (
                        ckpt.invalidado
                        or ckpt.digest_midia
                        or pos_c < min_toks_ram
                        or (tam_princ_pre > 0 and pos_c >= tam_princ_pre)
                        or not ckpt.estados_cpu
                        or ckpt.h_alvo is None
                        or draft_sinc_pre < pos_c
                    ):
                        continue
                    n_pags_c = (pos_c + PAGINA_QSA - 1) // PAGINA_QSA
                    if n_pags_c <= 0 or n_pags_c > len(estado.paginas):
                        continue
                    ckpts_multi_elegiveis.append((pos_c, ckpt))

            # A7+A10: se a entrada principal não registrou `pos_puro_salvar > 0`, mas algum multi-ckpt elegível
            # que é prefixo exato de `tokens_salvar` (mesmas páginas físicas `estado.paginas[:n_pags_c]`) possui
            # `pos_prefill_puro > 0` em grade canônica, promove `pos_puro_salvar`/`tag_dedup_princ` até esse maior
            # prefixo puro — assim a entrada principal popula o namespace global para `[0, pos_puro_salvar)` e
            # `intra::` para o restante, evitando recópia D2H sem descartar metadados de grade nem dedup cross-slot.
            if tokens_salvar is not None and pos_puro_salvar <= 0 and ckpts_multi_elegiveis:
                for pos_c, ckpt in ckpts_multi_elegiveis:
                    pos_puro_ck = min(pos_c, max(0, int(getattr(ckpt, "pos_prefill_puro", 0))))
                    if (
                        pos_puro_ck > pos_puro_salvar
                        and len(ckpt.tokens) == pos_c
                        and len(tokens_salvar) >= pos_c
                        and _prefixo_igual_rapido(tokens_salvar, ckpt.tokens, pos_c)
                    ):
                        pos_puro_salvar = pos_puro_ck
                        tag_ck = str(getattr(ckpt, "tag_prefill_puro", "") or "")
                        tag_puro_salvar = tag_ck if tag_ck else TAG_CAMINHO_DEDUP_PREFILL_FLASH
                        tag_dedup_princ = tag_puro_salvar

            tag_intra_despejo = ""
            if isinstance(self._cache_ram, CachePrefixoTier2RAM) and (
                (tokens_salvar is not None and len(ckpts_multi_elegiveis) >= 1)
                or (tokens_salvar is None and len(ckpts_multi_elegiveis) >= 2)
            ):
                seq_desp = int(getattr(self, "_seq_despejo_tier2", 0)) + 1
                self._seq_despejo_tier2 = seq_desp
                tag_intra_despejo = f"s{s}_g{int(getattr(estado, 'geracao', 0))}_d{seq_desp}"

            if tokens_salvar is not None and estados_salvar is not None and h_salvar is not None:
                n_pags_usadas = (len(tokens_salvar) + PAGINA_QSA - 1) // PAGINA_QSA
                ja_existe_princ = bool(
                    isinstance(self._cache_ram, CachePrefixoTier2RAM)
                    and len(tokens_salvar) > 0
                    and self._cache_ram.tocar_se_existe(
                        tokens_salvar,
                        pos_prefill_puro_min=pos_puro_salvar,
                        tag_caminho_dedup=(tag_dedup_princ or TAG_CAMINHO_DEDUP_PREFILL_FLASH) if pos_puro_salvar > 0 else "",
                        exigir_h_alvo=True,
                        mv_tokens=(
                            estado.obter_mv_ckpt_prompt()
                            if tokens_salvar is estado.ckpt_prompt_tokens
                            else (
                                estado.obter_mv_tokens_em_cache()
                                if tokens_salvar is estado.tokens_em_cache
                                else None
                            )
                        ),
                    )
                )
                if len(estado.paginas) >= n_pags_usadas and not ja_existe_princ:
                    try:
                        tem_est_cuda_orig = any(
                            bool(getattr(v, "is_cuda", False)) for v in estados_salvar.values()
                        ) or bool(getattr(h_salvar, "is_cuda", False))
                        estados_d2h = estados_salvar
                        h_d2h = h_salvar
                        stg_usado: dict[str, Any] | None = None
                        if tem_est_cuda_orig:
                            try:
                                estados_d2h, h_d2h, stg_usado = self._estagiar_estados_gpu_para_tier2(
                                    estados_salvar, h_salvar
                                )
                            except Exception:
                                estados_d2h, h_d2h, stg_usado = estados_salvar, h_salvar, None
                        try:
                            entrada_salva = self._cache_ram.salvar_slot_assincrono(
                                tokens=tokens_salvar,
                                kv_paginas=self._estados_kv_gpu,
                                estados_gdn_ple=estados_d2h,
                                h_alvo_ultimo=h_d2h,
                                gdn_write_pos=wp_salvar,
                                num_accepted_prev=acc_salvar,
                                paginas_usadas=estado.paginas[:n_pags_usadas],
                                pos_prefill_puro=pos_puro_salvar,
                                tag_caminho_dedup=tag_dedup_princ or TAG_CAMINHO_DEDUP_PREFILL_FLASH,
                                registrar_evento_estados=True,
                                tag_intra_slot=tag_intra_despejo,
                                tag_cow_compartilhado=uid_cow_salvar,
                                pos_cow_compartilhado=pos_cow_salvar,
                            )
                        except TypeError:
                            try:
                                entrada_salva = self._cache_ram.salvar_slot_assincrono(
                                    tokens=tokens_salvar,
                                    kv_paginas=self._estados_kv_gpu,
                                    estados_gdn_ple=estados_d2h,
                                    h_alvo_ultimo=h_d2h,
                                    gdn_write_pos=wp_salvar,
                                    num_accepted_prev=acc_salvar,
                                    paginas_usadas=estado.paginas[:n_pags_usadas],
                                    pos_prefill_puro=pos_puro_salvar,
                                    tag_caminho_dedup=tag_dedup_princ or TAG_CAMINHO_DEDUP_PREFILL_FLASH,
                                    registrar_evento_estados=True,
                                    tag_intra_slot=tag_intra_despejo,
                                )
                            except TypeError:
                                try:
                                    entrada_salva = self._cache_ram.salvar_slot_assincrono(
                                        tokens=tokens_salvar,
                                        kv_paginas=self._estados_kv_gpu,
                                        estados_gdn_ple=estados_d2h,
                                        h_alvo_ultimo=h_d2h,
                                        gdn_write_pos=wp_salvar,
                                        num_accepted_prev=acc_salvar,
                                        paginas_usadas=estado.paginas[:n_pags_usadas],
                                        pos_prefill_puro=pos_puro_salvar,
                                        tag_caminho_dedup=tag_dedup_princ or TAG_CAMINHO_DEDUP_PREFILL_FLASH,
                                        registrar_evento_estados=True,
                                    )
                                except TypeError:
                                    try:
                                        entrada_salva = self._cache_ram.salvar_slot_assincrono(
                                            tokens=tokens_salvar,
                                            kv_paginas=self._estados_kv_gpu,
                                            estados_gdn_ple=estados_d2h,
                                            h_alvo_ultimo=h_d2h,
                                            gdn_write_pos=wp_salvar,
                                            num_accepted_prev=acc_salvar,
                                            paginas_usadas=estado.paginas[:n_pags_usadas],
                                            pos_prefill_puro=pos_puro_salvar,
                                            tag_caminho_dedup=tag_dedup_princ or TAG_CAMINHO_DEDUP_PREFILL_FLASH,
                                        )
                                    except TypeError:
                                        entrada_salva = self._cache_ram.salvar_slot_assincrono(
                                            tokens=tokens_salvar,
                                            kv_paginas=self._estados_kv_gpu,
                                            estados_gdn_ple=estados_d2h,
                                            h_alvo_ultimo=h_d2h,
                                            gdn_write_pos=wp_salvar,
                                            num_accepted_prev=acc_salvar,
                                            paginas_usadas=estado.paginas[:n_pags_usadas],
                                        )
                        if entrada_salva is not None:
                            ev_copia = getattr(entrada_salva, "evento_copia", None)
                            ev_est = getattr(entrada_salva, "evento_estados_copia", None)
                            if stg_usado is not None:
                                ev_stg = ev_est if ev_est is not None else ev_copia
                                if ev_stg is not None:
                                    stg_usado["evento_d2h"] = ev_stg
                                else:
                                    # Sem evento devolvido após staging CUDA: drena D2H antes de liberar staging/páginas (`77eab502` #3).
                                    self._sincronizar_d2h_tier2_seguro()
                                    stg_usado["evento_d2h"] = None
                            elif tem_est_cuda_orig:
                                ev_aguardar_est = ev_est if ev_est is not None else ev_copia
                                if ev_aguardar_est is not None:
                                    self.torch.cuda.current_stream().wait_event(ev_aguardar_est)
                                else:
                                    self._sincronizar_d2h_tier2_seguro()
                            if ev_copia is not None:
                                evento_kv_d2h = ev_copia
                            else:
                                self._sincronizar_d2h_tier2_seguro()
                        else:
                            # `salvar_slot_assincrono` retornou None: garante que nenhum D2H parcial fique em voo.
                            self._sincronizar_d2h_tier2_seguro()
                            if stg_usado is not None:
                                stg_usado["evento_d2h"] = None
                    except Exception as exc:
                        # Exceção no meio de D2H: drena stream DMA antes de liberar páginas QSA e staging (`77eab502` #3).
                        self._sincronizar_d2h_tier2_seguro()
                        if stg_usado is not None:
                            stg_usado["evento_d2h"] = None
                        self._log(f"[motor] Aviso: falha ao salvar slot {s} no cache Tier 2 RAM: {exc}")

            # Persiste também fronteiras precoces (`4k/8k/12k`) e periódicas `16k` em texto puro quando usando
            # `CachePrefixoTier2RAM` em ordem decrescente de tamanho: a entrada maior popula os blocos e todas
            # as menores atingem 100% de dedup (global ou intra-slot) com zero D2H KV extra!
            # Sob decode ativo ou rajada multi-vaga (`_lote_previsto_prefill > 1`), preserva latência de admissão
            # persistindo apenas a entrada principal e pulando a gravação secundária dos sub-checkpoints.
            em_rajada_ou_decode = (
                bool(getattr(self, "_decode_ativo_durante_admissao", False))
                or int(getattr(self, "_lote_previsto_prefill", 0)) > 1
            )
            if ckpts_multi_elegiveis and not em_rajada_ou_decode and isinstance(self._cache_ram, CachePrefixoTier2RAM):
                ref_toks_intra: list[int] | None = tokens_salvar
                for pos_c, ckpt in ckpts_multi_elegiveis:
                    n_pags_c = (pos_c + PAGINA_QSA - 1) // PAGINA_QSA
                    try:
                        eh_prefixo_ref = (
                            ref_toks_intra is None
                            or (
                                len(ckpt.tokens) == pos_c
                                and len(ref_toks_intra) >= pos_c
                                and _prefixo_igual_rapido(ref_toks_intra, ckpt.tokens, pos_c)
                            )
                        )
                        if ref_toks_intra is None and len(ckpt.tokens) == pos_c:
                            ref_toks_intra = ckpt.tokens
                        if tokens_salvar is not None and eh_prefixo_ref:
                            if pos_puro_salvar > 0:
                                pos_puro_c = min(len(ckpt.tokens), pos_puro_salvar)
                                tag_c = tag_dedup_princ or TAG_CAMINHO_DEDUP_PREFILL_FLASH
                            elif tag_intra_despejo:
                                # A7: quando a entrada principal gravou todos os blocos cheios sob `intra::<tag_intra_despejo>`
                                # (`pos_puro_salvar == 0`), alinha `pos_puro_c = 0` para que o multi-ckpt acerte 100% no
                                # namespace `intra::` já populado em vez de recopiar D2H no namespace global.
                                pos_puro_c = 0
                                tag_c = TAG_CAMINHO_DEDUP_PREFILL_FLASH
                            else:
                                pos_puro_c = min(len(ckpt.tokens), max(0, int(getattr(ckpt, "pos_prefill_puro", 0))))
                                tag_ckpt_c = str(getattr(ckpt, "tag_prefill_puro", "") or "")
                                tag_c = tag_ckpt_c if tag_ckpt_c else (
                                    TAG_CAMINHO_DEDUP_PREFILL_FLASH if pos_puro_c > 0 else ""
                                )
                        else:
                            pos_puro_c = min(len(ckpt.tokens), max(0, int(getattr(ckpt, "pos_prefill_puro", 0))))
                            tag_ckpt_c = str(getattr(ckpt, "tag_prefill_puro", "") or "")
                            tag_c = tag_ckpt_c if tag_ckpt_c else (
                                TAG_CAMINHO_DEDUP_PREFILL_FLASH if pos_puro_c > 0 else ""
                            )
                        if len(ckpt.tokens) > 0 and self._cache_ram.tocar_se_existe(
                            ckpt.tokens,
                            pos_prefill_puro_min=pos_puro_c,
                            tag_caminho_dedup=tag_c if pos_puro_c > 0 else "",
                            exigir_h_alvo=True,
                            mv_tokens=ckpt.obter_mv_tokens() if hasattr(ckpt, "obter_mv_tokens") else None,
                        ):
                            continue
                        if ckpt.evento_copia is not None:
                            ckpt.evento_copia.synchronize()
                            ckpt.evento_copia = None
                        tag_intra_c = tag_intra_despejo if eh_prefixo_ref else ""
                        try:
                            ent_c = self._cache_ram.salvar_slot_assincrono(
                                tokens=ckpt.tokens,
                                kv_paginas=self._estados_kv_gpu,
                                estados_gdn_ple=ckpt.estados_cpu,
                                h_alvo_ultimo=ckpt.h_alvo,
                                gdn_write_pos=0,
                                num_accepted_prev=1,
                                paginas_usadas=estado.paginas[:n_pags_c],
                                pos_prefill_puro=pos_puro_c,
                                tag_caminho_dedup=tag_c or TAG_CAMINHO_DEDUP_PREFILL_FLASH,
                                tag_intra_slot=tag_intra_c,
                                tag_cow_compartilhado=uid_cow_salvar,
                                pos_cow_compartilhado=min(pos_c, pos_cow_salvar),
                            )
                        except TypeError:
                            ent_c = self._cache_ram.salvar_slot_assincrono(
                                tokens=ckpt.tokens,
                                kv_paginas=self._estados_kv_gpu,
                                estados_gdn_ple=ckpt.estados_cpu,
                                h_alvo_ultimo=ckpt.h_alvo,
                                gdn_write_pos=0,
                                num_accepted_prev=1,
                                paginas_usadas=estado.paginas[:n_pags_c],
                                pos_prefill_puro=pos_puro_c,
                                tag_caminho_dedup=tag_c or TAG_CAMINHO_DEDUP_PREFILL_FLASH,
                                tag_intra_slot=tag_intra_c,
                            )
                        if ent_c is not None and getattr(ent_c, "evento_copia", None) is not None:
                            evento_kv_d2h = ent_c.evento_copia
                        else:
                            self._sincronizar_d2h_tier2_seguro()
                    except Exception as exc_c:
                        self._sincronizar_d2h_tier2_seguro()
                        self._log(
                            f"[motor] Aviso: falha ao salvar multi-ckpt {pos_c} do slot {s} no Tier 2 RAM: {exc_c}"
                        )

        estado.geracao = int(getattr(estado, "geracao", 0)) + 1
        ckpts_ant = getattr(estado, "ckpts_prefixo", None)
        if ckpts_ant:
            for ckpt_v in ckpts_ant.values():
                ckpt_v.invalidado = True
            ckpts_ant.clear()
        for tensor in self.estados_zeraveis:
            tensor[s].zero_()
        self._zerar_gdn_replay_slots([s])
        if evento_kv_d2h is not None and hasattr(self._alocador_qsa, "liberar_paginas_slot_com_evento"):
            self._alocador_qsa.liberar_paginas_slot_com_evento(estado, evento_kv_d2h)
        else:
            if evento_kv_d2h is not None:
                cuda_mod = getattr(self.torch, "cuda", None)
                if cuda_mod is not None and callable(getattr(cuda_mod, "current_stream", None)):
                    cuda_mod.current_stream().wait_event(evento_kv_d2h)
            self._alocador_qsa.liberar_paginas_slot(estado)
        estado.tokens_em_cache = []
        estado.gdn_write_pos = 0
        estado.num_accepted_prev = 1
        estado.h_alvo_ultimo = None
        estado.ckpt_prompt_tokens = []
        estado.ckpt_prompt_h_alvo = None
        estado.ckpt_prompt_evento = None
        estado.ckpt_prompt_evento_fork = None
        estado.digest_midia = b""
        estado.mrope_delta = 0
        estado.ckpt_prompt_digest_midia = b""
        estado.ckpt_prompt_mrope_delta = 0
        estado.draft_pos_sinc = 0
        estado.pos_prefill_puro = 0
        estado.tag_prefill_puro = ""
        estado.uid_geracao_cow = ""
        estado.pos_cow_compartilhado = 0
        estado.ckpt_prompt_pos_prefill_puro = 0
        estado.ckpt_prompt_tag_prefill_puro = ""
        estado.ckpt_prompt_uid_geracao_cow = ""
        estado.ckpt_prompt_pos_cow_compartilhado = 0
        estado.draft_pendente_pos = None
        estado.draft_pendente_h.clear()
        estado.draft_pendente_ids.clear()
        estado._ple_ngram_sujo_hipgraph = False
        self._invalidar_dflash2_slot(estado, reiniciar_histerese=True)
        # Limpeza incondicional de eventual pendência do Mega-Grafo B=1 associada a este slot.
        self._materializar_estado_b1_se_pendente(estado, descartar=True)
        if self._lib_lookup is not None and estado.lookup_handle:
            self._lib_lookup.mk_lookup_limpar(estado.lookup_handle)

    def _preaquecer_roteamento_moe_prefill(
        self,
        tamanhos_l: tuple[int, ...] | None = None,
    ) -> None:
        """Aquece `rocprim` (`topk`/`argsort`/`bincount`/`cumsum`) e shapes `rocBLAS` do prefill longo (`L = 16384`).

        @param tamanhos_l Comprimentos `L` representativos de chunk longo (padrão `(4096, 8192, chunk_prefill)`).
        @return None
        @llmdoc Elimina as pausas frias de `gap_inter` observadas no 1º prefill `64k/128k` do Flash-Next
                causadas por carregamento/compilação tardia de `rocprim` (`R = L × 10` até `163.840`)
                e algoritmos `rocBLAS/Tensile` (`F.linear` e `torch.bmm` WY `12288×64×128`) em `M = 16384`,
                usando tensores transitórios sem duplicar pesos e liberados ao final do método.
        """
        chunk_alvo = int(getattr(self, "_flash_chunk_prefill", CHUNK_PREFILL_FLASH_PADRAO))
        chunk_preemp = int(
            getattr(self, "_flash_chunk_prefill_preemptivo", CHUNK_PREFILL_PREEMPTIVO_FLASH_PADRAO)
        )
        if tamanhos_l is None:
            tamanhos_ef = tuple(sorted({4096, 8192, chunk_preemp, chunk_alvo}))
        else:
            tamanhos_ef = tuple(int(v) for v in tamanhos_l if int(v) > 0)
        t = self.torch
        F = t.nn.functional
        pesos = getattr(self, "pesos_gpu", None) or {}
        dispositivo = None
        for w_ref in pesos.values():
            if hasattr(w_ref, "device"):
                dispositivo = w_ref.device
                break
        if dispositivo is None:
            dispositivo = t.device("cuda:0")
        with t.inference_mode():
            for l_int in tamanhos_ef:
                r_int = l_int * TOPK_MOE_QWEN38
                logits_sint = t.zeros((l_int, EXPERTS_QWEN38), dtype=t.float32, device=dispositivo)
                _vals, _ids = t.topk(logits_sint, k=TOPK_MOE_QWEN38, dim=-1, largest=True, sorted=True)
                flat_e = t.arange(r_int, device=dispositivo, dtype=t.int64) % EXPERTS_QWEN38
                ordem_e = t.argsort(flat_e, stable=False)
                flat_tok = (
                    t.arange(l_int, device=dispositivo, dtype=t.int64)
                    .unsqueeze(1)
                    .expand(l_int, TOPK_MOE_QWEN38)
                    .reshape(-1)
                )
                _ = flat_tok[ordem_e]
                cnts = t.bincount(flat_e, minlength=EXPERTS_QWEN38)
                _ = t.cumsum(cnts, dim=0)
                del logits_sint, _vals, _ids, flat_e, ordem_e, flat_tok, cnts

            # Aquece shapes `rocBLAS/Tensile` de `L = max(tamanhos_ef)` (1 chamada por família única de GEMM e `bmm` WY).
            l_longo = int(max(tamanhos_ef)) if tamanhos_ef else chunk_alvo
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
                    "model.layers.0.mlp.gate.weight",
                    "model.layers.0.mlp.shared_expert.gate_up_proj.weight",
                    "model.layers.0.mlp.shared_expert.down_proj.weight",
                    "model.layers.1.ple.key_proj.weight",
                    "model.layers.1.ple.value_proj.weight",
                )
                buf_in_por_k: dict[int, Any] = {}
                for ch_w in chaves_gemm:
                    w = pesos.get(ch_w)
                    if w is None or getattr(w, "ndim", 0) != 2:
                        continue
                    k_dim = int(w.shape[1])
                    x_in = buf_in_por_k.get(k_dim)
                    if x_in is None:
                        x_in = t.zeros((l_longo, k_dim), dtype=w.dtype, device=w.device)
                        buf_in_por_k[k_dim] = x_in
                    _y = F.linear(x_in, w)
                    del _y
                buf_in_por_k.clear()

                # Aquece `torch.bmm` do pipeline WY GDN (`num_chunks * 48`, `CS=64`, `D=128`).
                cs_wy = 64
                n_mat = ((l_longo + cs_wy - 1) // cs_wy) * 48
                k_bmm = t.zeros((n_mat, cs_wy, 128), dtype=t.bfloat16, device=dispositivo)
                m_bmm = t.bmm(k_bmm, k_bmm.transpose(1, 2))
                _u_bmm = t.bmm(m_bmm, k_bmm)
                del k_bmm, m_bmm, _u_bmm

    def _preaquecer_prefill_startup(self) -> None:
        """Executa prefill sintético (`L = 64`) + warmup `rocprim`/rocBLAS (`L = 4096/8192`) no slot 0 no startup.

        @return None
        @llmdoc Elimina o stall frio da 1ª requisição (~9 s) e os ~1,95 s de `gap_inter` no 1º prefill 64k,
                aquecendo rocBLAS (`L=64` e `L=8192`), `rocprim` (`L=4096/8192`) e todos os kernels HIP de
                `prefill_aux.so` ABI v5 (`CHUNK_GDN_WY=64`, HC, PLE, QSA, MoE FP8 e Draft MTP com
                `incluir_draft_mtp=True`) sem poluir o cache Tier 2 RAM nem o índice de lookup compartilhado,
                e restaura 100% do estado do slot 0 (`paginas_usadas == 0`, `tokens_em_cache == []`,
                `h_alvo_ultimo is None`, lookup limpo) no bloco `finally`.
                Controlável via `MK_PREAQUECER_PREFILL` (padrão `'1'`).
        """
        if not getattr(self, "_slots", None):
            return
        t = self.torch
        t0 = time.monotonic()
        slot_0 = self._slots[0]
        ids_pre = [1 + (i % 256) for i in range(64)]
        lk_comp_bkp = getattr(self, "_lookup_compartilhado", None)
        chunk_pre = int(getattr(self, "_flash_chunk_prefill", CHUNK_PREFILL_FLASH_PADRAO))
        self._log(
            f"[motor] Pré-aquecendo prefill (rocBLAS + prefill_aux.so L=64 + rocprim/GEMM L={chunk_pre} no slot 0)..."
        )
        try:
            self._lookup_compartilhado = None
            self._alocador_qsa.garantir_paginas(
                slot_0, len(ids_pre) + T_PASSO_MTP, self._slots, self._resetar_estado_slot
            )
            paginas_gpu = self._alocador_qsa.obter_paginas_gpu(slot_0)
            cfg_mrope = getattr(self, "_cfg_visao", None)
            lin_ple_hbm3_pre = int(getattr(self.tabela_ple, "linhas_hbm3", 0))
            executar_prefill_matricial(
                t,
                prompt_ids=ids_pre,
                inicio_pos=0,
                slot=slot_0.slot_id,
                pagina_base=0,
                write_pos_inicial=0,
                pesos_gpu=self.pesos_gpu,
                buffers_gpu=self.estados_gpu,
                tabela_ple_u8=None if lin_ple_hbm3_pre > 0 else self.tabela_ple.array_u8,
                lut_ple_bf16=self._lut_ple_bf16,
                mult_u64=self._ple_mult_u64,
                sizes_i64=self._ple_sizes_i64,
                offs_i64=self._ple_offs_i64,
                ptr_ple_device=(
                    int(self.tabela_ple.ponteiro_device_cauda)
                    if hasattr(self.tabela_ple, "ponteiro_device_cauda")
                    else int(getattr(self.tabela_ple, "ponteiro_device", 0))
                ),
                ptr_ple_hbm3=int(getattr(self.tabela_ple, "ponteiro_hbm3", 0)),
                linhas_ple_hbm3=lin_ple_hbm3_pre,
                total_linhas_ple=int(getattr(self.tabela_ple, "total_linhas", 0)),
                incluir_draft_mtp=True,
                chunk_tamanho=chunk_pre,
                paginas_slot=paginas_gpu,
                num_accepted_prev=1,
                h_alvo_anterior=None,
                mrope_section=cfg_mrope.mrope_section if cfg_mrope is not None else (11, 11, 10),
                mrope_interleaved=cfg_mrope.mrope_interleaved if cfg_mrope is not None else True,
            )
            self._preaquecer_roteamento_moe_prefill()
        except Exception as exc:
            self._log(f"[motor] Aviso: pré-aquecimento de prefill falhou ({type(exc).__name__}: {exc}); seguindo.")
        finally:
            self._lookup_compartilhado = lk_comp_bkp
            try:
                from redline.engine import prefill as _prefill_mod

                cache_h = getattr(_prefill_mod, "_ULTIMO_H_ALVO_POR_SLOT", None)
                if isinstance(cache_h, dict):
                    cache_h.pop(slot_0.slot_id, None)
            except Exception:
                pass
            t.cuda.synchronize()
            self._resetar_estado_slot(slot_0, salvar_em_ram=False)
            t.cuda.synchronize()
        self._log(
            f"[motor] Pré-aquecimento de prefill concluído em {time.monotonic() - t0:.2f}s "
            f"(paginas_usadas={self._alocador_qsa.paginas_usadas})."
        )

    def _desativar_hipgraph_flash(self, motivo: str) -> None:
        """Desativa o caminho HIP Graph Occ=4 e limpa grafos parciais, recuando limpo para `persistente.hsaco`.

        @param motivo Descrição da falha que motivou o recuo.
        @return None
        @llmdoc Evita falhas repetidas em runtime quando `FLASH_HIPGRAPH_EXIGIR=0`, preservando os clientes ativos.
                Consome integralmente eventual passo Mega-Grafo em voo antes de limpar grafos (ou falha com
                `resetar_slot=True` se a coleta falhar), garantindo coerência GPU-host.
        """
        try:
            self._drenar_passo_megagrafo_em_voo_se_ativo()
            self._materializar_estado_b1_se_pendente()
            self._garantir_gdn_comitado_slots()
        finally:
            self._usar_hipgraph_flash = False
            if hasattr(self, "_hg_grafos_target") and isinstance(self._hg_grafos_target, dict):
                self._hg_grafos_target.clear()
            if hasattr(self, "_hg_grafos_draft") and isinstance(self._hg_grafos_draft, dict):
                self._hg_grafos_draft.clear()
            if hasattr(self, "_hg_grafos_megagrafo_b1") and isinstance(self._hg_grafos_megagrafo_b1, dict):
                self._hg_grafos_megagrafo_b1.clear()
            if hasattr(self, "_megagrafo_b1_regimes_falhos") and isinstance(self._megagrafo_b1_regimes_falhos, set):
                self._megagrafo_b1_regimes_falhos.clear()
            if hasattr(self, "_hg_grafos_megagrafo_b1_temp") and isinstance(self._hg_grafos_megagrafo_b1_temp, dict):
                self._hg_grafos_megagrafo_b1_temp.clear()
            if hasattr(self, "_megagrafo_b1_temp_regimes_falhos") and isinstance(self._megagrafo_b1_temp_regimes_falhos, set):
                self._megagrafo_b1_temp_regimes_falhos.clear()
            self._estado_megagrafo_b1_pendente = None
            if hasattr(self, "_hg_grafos_megagrafo_lote") and isinstance(self._hg_grafos_megagrafo_lote, dict):
                self._hg_grafos_megagrafo_lote.clear()
            if hasattr(self, "_megagrafo_lote_regimes_falhos") and isinstance(self._megagrafo_lote_regimes_falhos, set):
                self._megagrafo_lote_regimes_falhos.clear()
            if hasattr(self, "_hg_grafos_megagrafo_lote_temp") and isinstance(
                self._hg_grafos_megagrafo_lote_temp, dict
            ):
                self._hg_grafos_megagrafo_lote_temp.clear()
            if hasattr(self, "_megagrafo_lote_temp_regimes_falhos") and isinstance(
                self._megagrafo_lote_temp_regimes_falhos, set
            ):
                self._megagrafo_lote_temp_regimes_falhos.clear()
            if hasattr(self, "_estados_megagrafo_lote_pendentes") and isinstance(self._estados_megagrafo_lote_pendentes, list):
                self._estados_megagrafo_lote_pendentes.clear()
            if hasattr(self, "_hg_grafos_megagrafo_dflash2") and isinstance(self._hg_grafos_megagrafo_dflash2, dict):
                self._hg_grafos_megagrafo_dflash2.clear()
            if hasattr(self, "_hg_grafos_target_dflash2") and isinstance(self._hg_grafos_target_dflash2, dict):
                self._hg_grafos_target_dflash2.clear()
            if hasattr(self, "_hg_grafos_commit_dflash2") and isinstance(self._hg_grafos_commit_dflash2, dict):
                self._hg_grafos_commit_dflash2.clear()
            if hasattr(self, "_dflash2_staging") and isinstance(self._dflash2_staging, dict):
                for st_df in self._dflash2_staging.values():
                    st_df.ultima_chave_params = None
                    st_df.ultima_assinatura_bloco = None
            log_fn = getattr(self, "_log", None)
            if log_fn is not None:
                log_fn(f"[motor] HIP Graph Occ=4 desativado ({motivo}); recuando limpo para persistente.hsaco.")

    def _usar_hipgraph_para_bucket(self, b_exec: int, *, t_passo: int = T_PASSO_MTP) -> bool:
        """Decide se o bucket `(b_exec, t_passo)` deve rodar no caminho HIP Graph Occ=4 ou em `persistente.hsaco`.

        @param b_exec Bucket de lote selecionado (`1, 2, 4` ou `8`).
        @param t_passo Janela de tokens por requisição (`T_PASSO_MTP=4` ou `T_PASSO_LOOKUP_T8=8`).
        @return `True` se HIP Graph estiver ativo, `flash_decode_aux.so` carregado e `b_exec >= self._flash_hipgraph_min_b`.
        @llmdoc `FLASH_HIPGRAPH_MIN_B=0` força 100% `persistente.hsaco`; padrão `1` habilita HIP Graph Occ=4 em
                todos os buckets `B=1/2/4/8` (`T=4` e `T=8`); `2/4/8` ativa roteamento híbrido. Nota numérica (A5/A9):
                alternar entre `persistente.hsaco` e HIP Graph altera a ordem associativa BF16/FP32 das reduções
                (e `L=1` vs MFMA `L>=2`), sem garantia de igualdade bit-a-bit não medida — a verificação de
                divergência depende de medição A/B real na MI300X.
        """
        if not bool(getattr(self, "_usar_hipgraph_flash", True)):
            return False
        if getattr(self, "_lib_flash_decode", None) is None or getattr(self, "_hg_bufs", None) is None:
            return False
        min_b = int(getattr(self, "_flash_hipgraph_min_b", 0))
        if min_b <= 0 or int(b_exec) < min_b:
            return False
        if int(t_passo) == T_PASSO_LOOKUP_T8:
            return bool(getattr(self, "_flash_hipgraph_t8", True)) and int(b_exec) in BUCKETS_T8_MI300
        return int(t_passo) == T_PASSO_MTP

    def _alocar_buffers_hipgraph_flash(self) -> dict[str, Any]:
        """Aloca os buffers estáticos do caminho HIP Graph Occ=4 compartilhando 100% dos pesos e pools HBM3.

        @return Dicionário de tensores GPU, pinned CPU e tabelas de ponteiros para os pools `self.estados_gpu`.
        @llmdoc Zero bytes de pesos duplicados: reutiliza diretamente `self.pesos_gpu`, `self.estados_gpu` e
                `self.tabela_ple.ponteiro_device`. Um único tensor `s_snaps_all [36, 24, 48, 128, 128]` FP32
                atende simultaneamente `T=4` (`B_cap=8, T_cap=3`) e `T=8` (`B_cap=3, T_cap=8`).
        """
        t = self.torch
        dev = "cuda:0"
        max_b = 8
        g_stride_max = CONTEXTO_MAXIMO_ABI // RATIO_QSA

        ple_conv_base = np.empty((self._slots_estado,), dtype=np.uint64)
        pool_ple_conv = self.estados_gpu["model.layers.1.ple.ple_conv_state"]
        for s in range(self._slots_estado):
            ple_conv_base[s] = int(pool_ple_conv[s].data_ptr())

        gdn_conv_base = np.empty((len(CAMADAS_GDN_QWEN38), self._slots_estado), dtype=np.uint64)
        gdn_s_base = np.empty((len(CAMADAS_GDN_QWEN38), self._slots_estado), dtype=np.uint64)
        for ig, c in enumerate(CAMADAS_GDN_QWEN38):
            pool_c = self.estados_gpu[f"model.layers.{c}.linear_attn.conv_state"]
            pool_s = self.estados_gpu[f"model.layers.{c}.linear_attn.replayssm.ckpt"]
            for s in range(self._slots_estado):
                gdn_conv_base[ig, s] = int(pool_c[s].data_ptr())
                gdn_s_base[ig, s] = int(pool_s[s].data_ptr())

        n_gdn = len(CAMADAS_GDN_QWEN38)
        n_ple_ext = max_b * (T_PASSO_LOOKUP_T8 + 2)  # 80 int64 = 640 B

        # Bloco H2D contíguo unificado (`h2d_tgt_tudo`: 143 + 584 = 727 int64 = 5.816 B):
        # - `h2d_tgt_din` (1.144 B): 1 cópia H2D quando os slots não mudam (inclui `params_amostragem_*`, `slot_ids_lote` e `pp_lote_f32` [8] f32);
        # - `h2d_tgt_tudo` (5.816 B): 1 única cópia H2D mesmo quando os slots mudam (zero cópias separadas!).
        n_tgt_din = n_ple_ext + 63
        n_gdn_ptrs = n_gdn * max_b
        n_tgt_ptrs = max_b + 2 * n_gdn_ptrs
        h_h2d_tgt_tudo = t.zeros((n_tgt_din + n_tgt_ptrs,), dtype=t.int64, pin_memory=True)
        h_h2d_tgt_din = h_h2d_tgt_tudo[0:n_tgt_din]
        h_ids_ple_ext = h_h2d_tgt_din[0:n_ple_ext]
        h_tgt_i32 = h_h2d_tgt_din[n_ple_ext : n_ple_ext + 63].view(t.int32)
        h_ids_target = h_tgt_i32[0:MAX_L_DEC_FLASH]
        h_pos_por_req = h_tgt_i32[MAX_L_DEC_FLASH : MAX_L_DEC_FLASH + max_b]
        h_mrope_delta = h_tgt_i32[MAX_L_DEC_FLASH + max_b : MAX_L_DEC_FLASH + 2 * max_b]
        h_params_amostragem_b1 = h_tgt_i32[MAX_L_DEC_FLASH + 2 * max_b : MAX_L_DEC_FLASH + 2 * max_b + 6]
        off_lote_par = MAX_L_DEC_FLASH + 2 * max_b + 6
        h_params_amostragem_lote = h_tgt_i32[off_lote_par : off_lote_par + max_b * 6].view(max_b, 6)
        h_flags_vaga_lote = h_tgt_i32[off_lote_par + max_b * 6 : off_lote_par + max_b * 6 + max_b]
        off_slot_ids = off_lote_par + max_b * 7
        h_slot_ids_lote = h_tgt_i32[off_slot_ids : off_slot_ids + max_b]
        h_slot_ids_lote.fill_(-1)
        off_pp_lote = off_slot_ids + max_b
        h_pp_lote_f32 = h_tgt_i32[off_pp_lote : off_pp_lote + max_b].view(t.float32)
        h_pp_lote_f32.zero_()

        h_h2d_tgt_ptrs = h_h2d_tgt_tudo[n_tgt_din : n_tgt_din + n_tgt_ptrs]
        h_ple_conv_ptrs = h_h2d_tgt_ptrs[0:max_b]
        h_gdn_conv_ptrs = h_h2d_tgt_ptrs[max_b : max_b + n_gdn_ptrs].view(n_gdn, max_b)
        h_gdn_s_ptrs = h_h2d_tgt_ptrs[max_b + n_gdn_ptrs : max_b + 2 * n_gdn_ptrs].view(n_gdn, max_b)

        # Bloco H2D contíguo 3 (Draft: aceitos + ids_draft_sync + pos_draft_1 + pos_draft_2 = 56 int32 = 224 B -> 1 H2D!).
        h_h2d_dft_i32 = t.zeros((3 * max_b + MAX_L_DEC_FLASH,), dtype=t.int32, pin_memory=True)
        h_aceitos = h_h2d_dft_i32[0:max_b]
        h_aceitos.fill_(1)
        h_ids_draft_sync = h_h2d_dft_i32[max_b : max_b + MAX_L_DEC_FLASH]
        h_pos_draft_1 = h_h2d_dft_i32[max_b + MAX_L_DEC_FLASH : 2 * max_b + MAX_L_DEC_FLASH]
        h_pos_draft_2 = h_h2d_dft_i32[2 * max_b + MAX_L_DEC_FLASH : 3 * max_b + MAX_L_DEC_FLASH]

        h_paginas_por_req = t.zeros((max_b, self.colunas_qsa), dtype=t.int64, pin_memory=True)
        h_alvos_target = t.zeros((MAX_L_DEC_FLASH,), dtype=t.int32, pin_memory=True)
        h_out_drafts_3 = t.zeros((PASSOS_DRAFT_MTP, max_b), dtype=t.int32, pin_memory=True)
        h_saida_megagrafo_b1 = t.zeros((8,), dtype=t.int32, pin_memory=True)
        h_saida_megagrafo_lote = t.zeros((max_b, 8), dtype=t.int32, pin_memory=True)

        # Espelhos GPU contíguos (views zero-copy com endereços fixos estáveis para captura de HIP Graph!).
        h2d_tgt_tudo = t.zeros((n_tgt_din + n_tgt_ptrs,), dtype=t.int64, device=dev)
        h2d_tgt_din = h2d_tgt_tudo[0:n_tgt_din]
        ids_ple_ext = h2d_tgt_din[0:n_ple_ext]
        tgt_i32 = h2d_tgt_din[n_ple_ext : n_ple_ext + 63].view(t.int32)
        ids_target = tgt_i32[0:MAX_L_DEC_FLASH]
        pos_por_req = tgt_i32[MAX_L_DEC_FLASH : MAX_L_DEC_FLASH + max_b]
        mrope_delta = tgt_i32[MAX_L_DEC_FLASH + max_b : MAX_L_DEC_FLASH + 2 * max_b]
        params_amostragem_b1 = tgt_i32[MAX_L_DEC_FLASH + 2 * max_b : MAX_L_DEC_FLASH + 2 * max_b + 6]
        params_amostragem_lote = tgt_i32[off_lote_par : off_lote_par + max_b * 6].view(max_b, 6)
        flags_vaga_lote = tgt_i32[off_lote_par + max_b * 6 : off_lote_par + max_b * 6 + max_b]
        slot_ids_lote = tgt_i32[off_slot_ids : off_slot_ids + max_b]
        slot_ids_lote.fill_(-1)
        pp_lote_f32 = tgt_i32[off_pp_lote : off_pp_lote + max_b].view(t.float32)
        pp_lote_f32.zero_()
        presenca_v_words = (VOCAB_QWEN38 + 31) // 32
        presenca_bits_gpu = t.zeros((int(self.vagas), presenca_v_words), dtype=t.int32, device=dev)
        presenca_tmp_toks_gpu = t.zeros((16,), dtype=t.int32, device=dev)
        presenca_tmp_cnt_gpu = t.zeros((1,), dtype=t.int32, device=dev)
        presenca_tmp_slot_gpu = t.zeros((1,), dtype=t.int32, device=dev)

        h2d_tgt_ptrs = h2d_tgt_tudo[n_tgt_din : n_tgt_din + n_tgt_ptrs]
        ple_conv_ptrs = h2d_tgt_ptrs[0:max_b]
        gdn_conv_ptrs = h2d_tgt_ptrs[max_b : max_b + n_gdn_ptrs].view(n_gdn, max_b)
        gdn_s_ptrs = h2d_tgt_ptrs[max_b + n_gdn_ptrs : max_b + 2 * n_gdn_ptrs].view(n_gdn, max_b)

        h2d_dft_i32 = t.zeros((3 * max_b + MAX_L_DEC_FLASH,), dtype=t.int32, device=dev)
        aceitos_por_req = h2d_dft_i32[0:max_b]
        aceitos_por_req.fill_(1)
        ids_draft_sync = h2d_dft_i32[max_b : max_b + MAX_L_DEC_FLASH]
        pos_draft_1 = h2d_dft_i32[max_b + MAX_L_DEC_FLASH : 2 * max_b + MAX_L_DEC_FLASH]
        pos_draft_2 = h2d_dft_i32[2 * max_b + MAX_L_DEC_FLASH : 3 * max_b + MAX_L_DEC_FLASH]

        np_ids_target = h_ids_target.numpy()
        np_ids_ple_ext = h_ids_ple_ext.numpy()
        np_pos_por_req = h_pos_por_req.numpy()
        np_saida_megagrafo_lote = h_saida_megagrafo_lote.numpy()
        x_hc_gpu = t.empty((MAX_L_DEC_FLASH, HC_LARGURA_QWEN38), dtype=t.bfloat16, device=dev)
        saida_megagrafo_lote_gpu = t.zeros((max_b, 8), dtype=t.int32, device=dev)

        usar_replay_alloc = bool(
            getattr(self, "_flash_gdn_replay", True)
            and self._lib_flash_decode is not None
            and hasattr(self._lib_flash_decode, "mk_fn_gdn_passo_fundido_replay_bf16")
            and hasattr(self._lib_flash_decode, "mk_fn_gdn_commit_replay_slots")
            and hasattr(self._lib_flash_decode, "mk_fn_commit_conv_e_marcar_replay_batched")
        )
        gdn_replay_all = (
            t.zeros(
                (len(CAMADAS_GDN_QWEN38), 2, self._slots_estado, T_PASSO_LOOKUP_T8, 48, GDN_REPLAY_STRIDE_FLASH),
                dtype=t.float32,
                device=dev,
            )
            if usar_replay_alloc
            else None
        )
        n_snaps_gdn_alloc = (
            32
            if (
                getattr(self, "_usar_dflash2", False)
                and int(getattr(self, "_dflash2_max_b", DFLASH2_MAX_B_FLASH_PADRAO)) >= 4
            )
            else 24
        )
        s_snaps_all = (
            None
            if usar_replay_alloc
            else t.empty((len(CAMADAS_GDN_QWEN38), n_snaps_gdn_alloc, 48, 128, 128), dtype=t.float32, device=dev)
        )
        dev_gdn_replay_n = t.zeros((self._slots_estado,), dtype=t.int32, device=dev)
        dev_gdn_buf_idx = t.zeros((self._slots_estado,), dtype=t.int32, device=dev)
        gdn_s_base_ptrs_gpu = t.as_tensor(gdn_s_base.view(np.int64), dtype=t.int64, device=dev)
        h_flush_slot_ids = t.zeros((self._slots_estado,), dtype=t.int32, pin_memory=True)
        flush_slot_ids_gpu = t.zeros((self._slots_estado,), dtype=t.int32, device=dev)

        bufs: dict[str, Any] = {
            # Residual HC e scratch HC
            "x_hc": x_hc_gpu,
            "views_x_hc_linhas": tuple(x_hc_gpu[i : i + 1] for i in range(MAX_L_DEC_FLASH)),
            "ref_x_hc": x_hc_gpu,
            "x_hc_norm": t.empty((MAX_L_DEC_FLASH, HC_LARGURA_QWEN38), dtype=t.bfloat16, device=dev),
            "hc_down": t.empty((MAX_L_DEC_FLASH, HC_LOWRANK_QWEN38), dtype=t.bfloat16, device=dev),
            "hc_parcial_down": t.empty((20, MAX_L_DEC_FLASH, HC_LOWRANK_QWEN38), dtype=t.float32, device=dev),
            "mixed": t.empty((MAX_L_DEC_FLASH, OCULTO_QWEN38), dtype=t.bfloat16, device=dev),
            "raw_inject": t.empty((MAX_L_DEC_FLASH, HC_RAMOS), dtype=t.bfloat16, device=dev),
            "mixed_final": t.empty((MAX_L_DEC_FLASH, OCULTO_QWEN38), dtype=t.bfloat16, device=dev),
            # PLE
            "ids_ple_ext": ids_ple_ext,
            "ple_emb": t.empty((MAX_L_DEC_FLASH, OCULTO_QWEN38), dtype=t.bfloat16, device=dev),
            "ple_key": t.empty((MAX_L_DEC_FLASH, HC_LARGURA_QWEN38), dtype=t.bfloat16, device=dev),
            "ple_val": t.empty((MAX_L_DEC_FLASH, OCULTO_QWEN38), dtype=t.bfloat16, device=dev),
            "ple_gated": t.empty((MAX_L_DEC_FLASH, HC_LARGURA_QWEN38), dtype=t.bfloat16, device=dev),
            "ent_ple_conv": t.empty((max_b * HC_LARGURA_QWEN38 * (9 + T_PASSO_LOOKUP_T8),), dtype=t.bfloat16, device=dev),
            # GDN (36 camadas)
            "qkvzba_gdn_all": t.empty(
                (len(CAMADAS_GDN_QWEN38), MAX_L_DEC_FLASH, GDN_QKVZBA_QWEN38), dtype=t.bfloat16, device=dev
            ),
            "gdn_conv_out": t.empty((MAX_L_DEC_FLASH, GDN_CONV_C_QWEN38), dtype=t.bfloat16, device=dev),
            "gdn_gated": t.empty((MAX_L_DEC_FLASH, GDN_Z_DIM_QWEN38), dtype=t.bfloat16, device=dev),
            "s_snaps_all": s_snaps_all,
            "gdn_replay_all": gdn_replay_all,
            "gdn_replay_t_cap": T_PASSO_LOOKUP_T8,
            "gdn_replay_n_vagas": self._slots_estado,
            "dev_gdn_replay_n": dev_gdn_replay_n,
            "dev_gdn_buf_idx": dev_gdn_buf_idx,
            "gdn_s_base_ptrs_gpu": gdn_s_base_ptrs_gpu,
            "h_flush_slot_ids": h_flush_slot_ids,
            "np_flush_slot_ids": h_flush_slot_ids.numpy(),
            "flush_slot_ids_gpu": flush_slot_ids_gpu,
            "ev_flush_slot_ids_obj": None,
            "ev_flush_slot_ids_pendente": None,
            # QSA
            "qsa_qkv": t.empty((MAX_L_DEC_FLASH, QSA_QKV_QWEN38), dtype=t.bfloat16, device=dev),
            "qsa_idx": t.empty((MAX_L_DEC_FLASH, QSA_IDX_QWEN38), dtype=t.bfloat16, device=dev),
            "qsa_q_rope": t.empty((MAX_L_DEC_FLASH, QSA_HQ_QWEN38, QSA_D_QWEN38), dtype=t.bfloat16, device=dev),
            "qsa_iq_rope": t.empty((MAX_L_DEC_FLASH, 4, 128), dtype=t.bfloat16, device=dev),
            "qsa_scores": t.empty((MAX_L_DEC_FLASH, g_stride_max), dtype=t.float32, device=dev),
            "qsa_top_g": t.empty((MAX_L_DEC_FLASH, BUDGET_QSA_GRUPOS), dtype=t.int64, device=dev),
            "qsa_tmp_o": t.empty(
                (MAX_L_DEC_FLASH, QSA_HQ_QWEN38, QSA_DECODE_NSPLIT, QSA_D_QWEN38), dtype=t.float32, device=dev
            ),
            "qsa_tmp_ml": t.empty((MAX_L_DEC_FLASH, QSA_HQ_QWEN38, QSA_DECODE_NSPLIT, 2), dtype=t.float32, device=dev),
            "qsa_gated": t.empty((MAX_L_DEC_FLASH, GDN_Z_DIM_QWEN38), dtype=t.bfloat16, device=dev),
            "qsa_g_stride": g_stride_max,
            # MoE
            "moe_gate_out": t.empty((MAX_L_DEC_FLASH, EXPERTS_QWEN38 + 1), dtype=t.bfloat16, device=dev),
            "moe_sh_gu": t.empty((MAX_L_DEC_FLASH, 2 * INTERMEDIARIO_MOE), dtype=t.bfloat16, device=dev),
            "moe_sh_act": t.empty((MAX_L_DEC_FLASH, INTERMEDIARIO_MOE), dtype=t.bfloat16, device=dev),
            "moe_a_fp8": t.empty((MAX_L_DEC_FLASH, OCULTO_QWEN38), dtype=t.uint8, device=dev),
            "moe_sa": t.empty((MAX_L_DEC_FLASH, OCULTO_QWEN38 // 128), dtype=t.float32, device=dev),
            "moe_tok_ord": t.empty((MAX_R_DEC_FLASH,), dtype=t.int64, device=dev),
            "moe_w_ord": t.empty((MAX_R_DEC_FLASH,), dtype=t.float32, device=dev),
            "moe_t_e": t.empty((MAX_R_DEC_FLASH,), dtype=t.int32, device=dev),
            "moe_t_m0": t.empty((MAX_R_DEC_FLASH,), dtype=t.int32, device=dev),
            "moe_t_cnt": t.empty((MAX_R_DEC_FLASH,), dtype=t.int32, device=dev),
            "moe_n_tar": t.zeros((1,), dtype=t.int32, device=dev),
            "moe_inter_fp8": t.empty((MAX_R_DEC_FLASH, INTERMEDIARIO_MOE), dtype=t.uint8, device=dev),
            "moe_s_inter": t.empty((MAX_R_DEC_FLASH, INTERMEDIARIO_MOE // 128), dtype=t.float32, device=dev),
            "moe_inter_f32": t.empty((MAX_R_DEC_FLASH, INTERMEDIARIO_MOE), dtype=t.float32, device=dev),
            "moe_parcial_rotas": t.empty((MAX_R_DEC_FLASH, OCULTO_QWEN38), dtype=t.float32, device=dev),
            # LM head argmax (BF16 completo + CABECA-PODA INT8, `δ = 0` frente à Fase 3 / kernel `L = 1`)
            "lm_max_vals": t.empty((MAX_L_DEC_FLASH, LM_HEAD_ARGMAX_BLOCOS), dtype=t.float32, device=dev),
            "lm_max_ids": t.empty((MAX_L_DEC_FLASH, LM_HEAD_ARGMAX_BLOCOS), dtype=t.int32, device=dev),
            "lm_poda_tile_sup": t.empty((MAX_L_DEC_FLASH, LM_HEAD_PODA2_TILES), dtype=t.float32, device=dev),
            "lm_poda_blk_lmax": t.empty((MAX_L_DEC_FLASH, LM_HEAD_PODA2_BLOCOS), dtype=t.float32, device=dev),
            "lm_poda_wave_lmax": t.empty((MAX_L_DEC_FLASH, LM_HEAD_PODA2_BLOCOS * 16), dtype=t.float32, device=dev),
            "lm_poda_cand_tiles": t.empty((MAX_L_DEC_FLASH, LM_HEAD_PODA2_TILES), dtype=t.int32, device=dev),
            "lm_poda_cand_cnt": t.empty((MAX_L_DEC_FLASH,), dtype=t.int32, device=dev),
            "lm_logits_bf16": t.empty((MAX_L_DEC_FLASH, VOCAB_QWEN38), dtype=t.bfloat16, device=dev),
            "lm_hist_bf16": t.empty((MAX_L_DEC_FLASH, 65536), dtype=t.int32, device=dev),
            "leviathan_scratch_b1": t.zeros((8,), dtype=t.int32, device=dev),
            "leviathan_scratch_lote": t.zeros((max_b, 8), dtype=t.int32, device=dev),
            "alvos_target": t.zeros((MAX_L_DEC_FLASH,), dtype=t.int32, device=dev),
            # Draft MTP
            "ids_draft_sync": ids_draft_sync,
            "draft_emb": t.empty((MAX_L_DEC_FLASH, OCULTO_QWEN38), dtype=t.bfloat16, device=dev),
            "draft_e_n": t.empty((MAX_L_DEC_FLASH, OCULTO_QWEN38), dtype=t.bfloat16, device=dev),
            "draft_e_fc": t.empty((MAX_L_DEC_FLASH, OCULTO_QWEN38), dtype=t.bfloat16, device=dev),
            "draft_h_n": t.empty((MAX_L_DEC_FLASH, HC_LARGURA_QWEN38), dtype=t.bfloat16, device=dev),
            "draft_h_fc": t.empty((MAX_L_DEC_FLASH, HC_LARGURA_QWEN38), dtype=t.bfloat16, device=dev),
            "draft_x_sync": t.empty((MAX_L_DEC_FLASH, HC_LARGURA_QWEN38), dtype=t.bfloat16, device=dev),
            "draft_mixed_sync": t.empty((MAX_L_DEC_FLASH, OCULTO_QWEN38), dtype=t.bfloat16, device=dev),
            "draft_x_raiz": t.empty((max_b, HC_LARGURA_QWEN38), dtype=t.bfloat16, device=dev),
            "draft_mixed_d1": t.empty((max_b, OCULTO_QWEN38), dtype=t.bfloat16, device=dev),
            "draft_x_s2": t.empty((max_b, HC_LARGURA_QWEN38), dtype=t.bfloat16, device=dev),
            "draft_mixed_d2": t.empty((max_b, OCULTO_QWEN38), dtype=t.bfloat16, device=dev),
            "draft_x_s3": t.empty((max_b, HC_LARGURA_QWEN38), dtype=t.bfloat16, device=dev),
            "draft_mixed_d3": t.empty((max_b, OCULTO_QWEN38), dtype=t.bfloat16, device=dev),
            "out_drafts_3": t.zeros((PASSOS_DRAFT_MTP, max_b), dtype=t.int32, device=dev),
            "saida_megagrafo_b1": t.zeros((8,), dtype=t.int32, device=dev),
            "saida_megagrafo_lote": saida_megagrafo_lote_gpu,
            "views_saida_mg_lote": {b: saida_megagrafo_lote_gpu[:b] for b in range(2, max_b + 1)},
            "views_h_saida_mg_lote": {b: h_saida_megagrafo_lote[:b] for b in range(2, max_b + 1)},
            "views_np_saida_mg_lote": {b: np_saida_megagrafo_lote[:b] for b in range(1, max_b + 1)},
            "refs_saida_mg_lote": (h_saida_megagrafo_lote, saida_megagrafo_lote_gpu, np_saida_megagrafo_lote),
            # Slabs H2D compactados (views zero-copy acima preservam 100% dos endereços fixos de HIP Graph!)
            "h2d_tgt_tudo": h2d_tgt_tudo,
            "h_h2d_tgt_tudo": h_h2d_tgt_tudo,
            "h2d_tgt_din": h2d_tgt_din,
            "h_h2d_tgt_din": h_h2d_tgt_din,
            "h2d_tgt_ptrs": h2d_tgt_ptrs,
            "h_h2d_tgt_ptrs": h_h2d_tgt_ptrs,
            "h2d_dft_i32": h2d_dft_i32,
            "h_h2d_dft_i32": h_h2d_dft_i32,
            # Controles GPU (views dos slabs acima)
            "ids_target": ids_target,
            "pos_por_req": pos_por_req,
            "pos_draft_1": pos_draft_1,
            "pos_draft_2": pos_draft_2,
            "mrope_delta": mrope_delta,
            "params_amostragem_b1": params_amostragem_b1,
            "params_amostragem_lote": params_amostragem_lote,
            "flags_vaga_lote": flags_vaga_lote,
            "slot_ids_lote": slot_ids_lote,
            "pp_lote_f32": pp_lote_f32,
            "presenca_bits_gpu": presenca_bits_gpu,
            "presenca_tmp_toks_gpu": presenca_tmp_toks_gpu,
            "presenca_tmp_cnt_gpu": presenca_tmp_cnt_gpu,
            "presenca_tmp_slot_gpu": presenca_tmp_slot_gpu,
            "aceitos_por_req": aceitos_por_req,
            "paginas_por_req": t.zeros((max_b, self.colunas_qsa), dtype=t.int64, device=dev),
            "ple_conv_ptrs": ple_conv_ptrs,
            "gdn_conv_ptrs": gdn_conv_ptrs,
            "gdn_s_ptrs": gdn_s_ptrs,
            # Pinned host + visões NumPy zero-copy + `memoryview` 1D pré-cacheados (zero `TensorImpl` no staging H2D)
            "h_ids_target": h_ids_target,
            "np_ids_target": np_ids_target,
            "mv_ids_target": memoryview(np_ids_target),
            "h_ids_ple_ext": h_ids_ple_ext,
            "np_ids_ple_ext": np_ids_ple_ext,
            "mv_ids_ple_ext": memoryview(np_ids_ple_ext),
            "h_pos_por_req": h_pos_por_req,
            "np_pos_por_req": np_pos_por_req,
            "mv_pos_por_req": memoryview(np_pos_por_req),
            "refs_mv_staging": (np_ids_target, np_ids_ple_ext, np_pos_por_req),
            "h_pos_draft_1": h_pos_draft_1,
            "np_pos_draft_1": h_pos_draft_1.numpy(),
            "h_pos_draft_2": h_pos_draft_2,
            "np_pos_draft_2": h_pos_draft_2.numpy(),
            "h_mrope_delta": h_mrope_delta,
            "np_mrope_delta": h_mrope_delta.numpy(),
            "h_params_amostragem_b1": h_params_amostragem_b1,
            "np_params_amostragem_b1": h_params_amostragem_b1.numpy().view(np.uint32),
            "h_params_amostragem_lote": h_params_amostragem_lote,
            "np_params_amostragem_lote": h_params_amostragem_lote.numpy().view(np.uint32),
            "h_flags_vaga_lote": h_flags_vaga_lote,
            "np_flags_vaga_lote": h_flags_vaga_lote.numpy().view(np.uint32),
            "h_slot_ids_lote": h_slot_ids_lote,
            "np_slot_ids_lote": h_slot_ids_lote.numpy(),
            "h_pp_lote_f32": h_pp_lote_f32,
            "np_pp_lote_f32": h_pp_lote_f32.numpy(),
            "h_aceitos": h_aceitos,
            "np_aceitos": h_aceitos.numpy(),
            "h_ids_draft_sync": h_ids_draft_sync,
            "np_ids_draft_sync": h_ids_draft_sync.numpy(),
            "h_paginas_por_req": h_paginas_por_req,
            "h_ple_conv_ptrs": h_ple_conv_ptrs,
            "np_ple_conv_ptrs": h_ple_conv_ptrs.numpy().view(np.uint64),
            "h_gdn_conv_ptrs": h_gdn_conv_ptrs,
            "np_gdn_conv_ptrs": h_gdn_conv_ptrs.numpy().view(np.uint64),
            "h_gdn_s_ptrs": h_gdn_s_ptrs,
            "np_gdn_s_ptrs": h_gdn_s_ptrs.numpy().view(np.uint64),
            "h_alvos_target": h_alvos_target,
            "np_alvos_target": h_alvos_target.numpy(),
            "h_out_drafts_3": h_out_drafts_3,
            "np_out_drafts_3": h_out_drafts_3.numpy(),
            "h_saida_megagrafo_b1": h_saida_megagrafo_b1,
            "np_saida_megagrafo_b1": h_saida_megagrafo_b1.numpy(),
            "h_saida_megagrafo_lote": h_saida_megagrafo_lote,
            "np_saida_megagrafo_lote": np_saida_megagrafo_lote,
            # Tabelas base de ponteiros dos pools compartilhados e cache de faixas
            "ple_conv_base_ptrs": ple_conv_base,
            "gdn_conv_base_ptrs": gdn_conv_base,
            "gdn_s_base_ptrs": gdn_s_base,
            "bt_cache_faixas_hg": [(-1, -1) for _ in range(max_b)],
            "bt_n_pags_hg": [0] * max_b,
            "ptrs_slots_cache_hg": [-1] * max_b,
            "slots_ativos": [0] * max_b,
        }
        self._buf_moe_inter_f32 = bufs["moe_inter_f32"]
        t.cuda.synchronize()
        return bufs

    def _tem_poda2_topk_hip_flash(
        self, bufs: dict[str, Any] | None = None, L: int = T_PASSO_MTP
    ) -> bool:
        """Indica se a `CABECA-PODA` Top-K Exata `0-ULP` (`T > 0`, `1 <= top_k <= 64` + `pp` fundida) está ativa para `L`.

        @param bufs Dicionário `_hg_bufs` (quando `None`, consulta `self._hg_bufs`).
        @param L Total de tokens do passo (`B * T_passo`; ativo por padrão em `L <= 8`, configurável via
                 `FLASH_LM_HEAD_PODA2_TOPK_MAX_L`).
        @return `True` quando `FLASH_LM_HEAD_PODA2_TOPK=1` (padrão), `1 <= L <= max_l`, `flash_decode.so` exporta
                `mk_fn_lm_head_poda2_topk_logits_bf16` e os tensores `lm_head.poda.*` + `lm_poda_wave_lmax` existem.
        @throws ValueError Se `FLASH_LM_HEAD_PODA2_TOPK` ou `FLASH_LM_HEAD_PODA2_TOPK_MAX_L` contiverem valor inválido.
        @llmdoc Em `L <= 8` (`B=1..2` MTP3 e `B=1` DFlash2 `T=8`), economiza leitura de `w_lm` BF16 (`+9,48%` em `B=1`);
                em `L > 8` (`B=3..8`), cede por padrão ao GEMM 2D MFMA BF16 `1-pass` preservando o MALL `256 MiB`
                (`n_split=32` disponível via `FLASH_LM_HEAD_PODA2_TOPK_MAX_L=16`).
        """
        bruto = os.environ.get("FLASH_LM_HEAD_PODA2_TOPK", "1").strip().lower()
        if bruto in ("0", "false", "nao", "não", "no", "off"):
            return False
        if bruto not in ("", "1", "true", "sim", "yes", "on"):
            raise ValueError(f"FLASH_LM_HEAD_PODA2_TOPK inválido: {bruto!r} (esperado 0 ou 1).")
        bruto_max_l = os.environ.get(
            "FLASH_LM_HEAD_PODA2_TOPK_MAX_L", str(LM_HEAD_PODA2_TOPK_MAX_L_FLASH_PADRAO)
        ).strip()
        try:
            max_l = int(bruto_max_l) if bruto_max_l else LM_HEAD_PODA2_TOPK_MAX_L_FLASH_PADRAO
        except ValueError as exc:
            raise ValueError(
                f"FLASH_LM_HEAD_PODA2_TOPK_MAX_L inválido: {bruto_max_l!r} (esperado inteiro >= 1)."
            ) from exc
        if max_l < 1:
            raise ValueError(
                f"FLASH_LM_HEAD_PODA2_TOPK_MAX_L inválido: {max_l} (esperado inteiro >= 1)."
            )
        if int(L) > max_l:
            return False
        if not bool(getattr(self, "_flash_hipgraph_poda2", True)):
            return False
        lib = getattr(self, "_lib_flash_decode", None)
        pesos = getattr(self, "pesos_gpu", None)
        b = getattr(self, "_hg_bufs", None) if bufs is None else bufs
        if lib is None or not isinstance(pesos, dict) or not isinstance(b, dict):
            return False
        return (
            hasattr(lib, "mk_fn_lm_head_poda2_topk_logits_bf16")
            and "lm_head.weight" in pesos
            and "lm_head.poda.q8" in pesos
            and "lm_head.poda.escala" in pesos
            and "lm_head.poda.cota" in pesos
            and "lm_poda_tile_sup" in b
            and "lm_poda_wave_lmax" in b
            and "lm_poda_cand_tiles" in b
            and "lm_poda_cand_cnt" in b
        )

    def _usar_gdn_replay_flash(self) -> bool:
        """Indica se o modo GDN Deferred Register-Replay (Ciclo 5A, zero-snapshot 0-ULP) está ativo no Flash-Next.

        @return `True` quando `FLASH_GDN_REPLAY=1`, a biblioteca ABI v7 possui os 3 símbolos de replay e os buffers
                estáticos (`gdn_replay_all`, `dev_gdn_replay_n`, `dev_gdn_buf_idx`, `slot_ids_lote`) estão alocados.
        @llmdoc Permite A/B direto em silício via `FLASH_GDN_REPLAY=0/1` sem recompilar `.so` e mantém 100% de
                compatibilidade com mocks CPU que instanciam o motor via `object.__new__`.
        """
        if not bool(getattr(self, "_flash_gdn_replay", False)):
            return False
        lib = getattr(self, "_lib_flash_decode", None)
        bufs = getattr(self, "_hg_bufs", None)
        if lib is None or not isinstance(bufs, dict):
            return False
        return (
            bufs.get("gdn_replay_all") is not None
            and bufs.get("dev_gdn_replay_n") is not None
            and bufs.get("dev_gdn_buf_idx") is not None
            and bufs.get("slot_ids_lote") is not None
            and hasattr(lib, "mk_fn_gdn_passo_fundido_replay_bf16")
            and hasattr(lib, "mk_fn_gdn_commit_replay_slots")
            and hasattr(lib, "mk_fn_commit_conv_e_marcar_replay_batched")
        )

    def _tem_presence_penalty_hip_flash(self) -> bool:
        """Indica se os kernels HIP nativos de `presence_penalty` e o bitmask GPU estão prontos no Flash-Next.

        @return `True` quando `mk_fn_aplicar_presence_penalty_lote_bf16`, `mk_fn_marcar_presenca_aceitos_lote`
                e os buffers `presenca_bits_gpu`/`pp_lote_f32`/`slot_ids_lote` estão presentes em `_hg_bufs`.
        @llmdoc Permite executar Mega-Grafo `B=1..8` e DFlash2 com `presence_penalty != 0.0` em GPU mantendo
                fallback gracioso em `.so` legado ou mocks CPU.
        """
        lib = getattr(self, "_lib_flash_decode", None)
        bufs = getattr(self, "_hg_bufs", None)
        if lib is None or not isinstance(bufs, dict):
            return False
        return bool(
            hasattr(lib, "mk_fn_aplicar_presence_penalty_lote_bf16")
            and hasattr(lib, "mk_fn_marcar_presenca_aceitos_lote")
            and bufs.get("presenca_bits_gpu") is not None
            and bufs.get("pp_lote_f32") is not None
            and bufs.get("np_pp_lote_f32") is not None
            and bufs.get("slot_ids_lote") is not None
            and bufs.get("presenca_tmp_toks_gpu") is not None
            and bufs.get("presenca_tmp_cnt_gpu") is not None
            and bufs.get("presenca_tmp_slot_gpu") is not None
        )

    def _marcar_presenca_tokens_host_flash(self, slot_id: int, tokens: Sequence[int]) -> None:
        """Marca 1..16 tokens recém-gerados em `presenca_bits_gpu[slot_id]` fora do Mega-Grafo do Flash-Next.

        @param slot_id Índice físico da vaga (`0 <= slot_id < self.vagas`).
        @param tokens Sequência de IDs de tokens gerados a registrar no bitmask GPU.
        @return None
        @throws ValueError Se `slot_id` estiver fora de `[0, self.vagas)` com HIP nativo ativo.
        @throws RuntimeError Se buffers temporários estiverem ausentes ou o kernel retornar código != `0`.
        @llmdoc Chamado apenas no 1º token pós-prefill e nos caminhos fora do Mega-Grafo (Lookup `T=8` / 2 grafos /
                `persistente.hsaco`) quando `presence_penalty != 0.0`; 0 overhead no hot-path do Mega-Grafo.
        """
        if not tokens or not self._tem_presence_penalty_hip_flash():
            return
        if not (0 <= int(slot_id) < int(self.vagas)):
            raise ValueError(f"slot_id={slot_id} fora de [0, {self.vagas}) em _marcar_presenca_tokens_host_flash")
        validos = [int(tk) for tk in tokens if 0 <= int(tk) < VOCAB_QWEN38]
        if not validos:
            return
        bufs = self._hg_bufs
        assert isinstance(bufs, dict)
        buf_toks = bufs.get("presenca_tmp_toks_gpu")
        buf_cnt = bufs.get("presenca_tmp_cnt_gpu")
        buf_slot = bufs.get("presenca_tmp_slot_gpu")
        if buf_toks is None or buf_cnt is None or buf_slot is None:
            raise RuntimeError("Buffers temporários de presence_penalty ausentes em _marcar_presenca_tokens_host_flash")
        t = self.torch
        cap = int(buf_toks.shape[0])
        with t.inference_mode():
            stream = int(t.cuda.current_stream().cuda_stream)
            for ini in range(0, len(validos), cap):
                fatia = validos[ini : ini + cap]
                n_f = len(fatia)
                buf_toks[:n_f].copy_(t.tensor(fatia, dtype=t.int32))
                buf_cnt.fill_(n_f)
                buf_slot.fill_(int(slot_id))
                _verificar_chamada_flash_hip(
                    self._lib_flash_decode.mk_fn_marcar_presenca_aceitos_lote(
                        buf_toks.data_ptr(),
                        buf_cnt.data_ptr(),
                        buf_slot.data_ptr(),
                        bufs["presenca_bits_gpu"].data_ptr(),
                        1,
                        cap,
                        cap,
                        int(self.vagas),
                        VOCAB_QWEN38,
                        stream,
                    ),
                    "mk_fn_marcar_presenca_aceitos_lote(host)",
                )

    def _inicializar_presenca_slot_gpu_flash(
        self,
        slot_id: int,
        tok_inicial: int | None = None,
        *,
        presence_penalty: float = 0.0,
    ) -> None:
        """Zera o bitmask `presenca_bits_gpu[slot_id]` ao admitir nova requisição e marca `tok_inicial`.

        @param slot_id Índice físico da vaga (`0 <= slot_id < self.vagas`).
        @param tok_inicial 1º token gerado pelo prefill (marcado quando `presence_penalty != 0.0`).
        @param presence_penalty Penalidade efetiva da requisição.
        @return None
        @llmdoc Isola completamente o bitmask persistente entre requisições consecutivas na mesma vaga (`31 KB`).
        """
        bufs = getattr(self, "_hg_bufs", None)
        buf = bufs.get("presenca_bits_gpu") if isinstance(bufs, dict) else None
        if buf is None or not (0 <= int(slot_id) < int(buf.shape[0])):
            return
        with self.torch.inference_mode():
            buf[int(slot_id)].zero_()
        if tok_inicial is not None and float(presence_penalty) != 0.0:
            self._marcar_presenca_tokens_host_flash(int(slot_id), (int(tok_inicial),))

    def _registrar_gdn_replay_sujo(self, slots: Any) -> None:
        """Marca os índices físicos `slots` como possuindo replay GDN pendente de materialização em HBM3.

        @param slots Iterável de índices físicos de slots (`0..n_vagas-1`).
        @return None
        @llmdoc Mantém o fast-path O(1) de `_garantir_gdn_comitado_slots` para slots já limpos/comitados.
        """
        if not self._usar_gdn_replay_flash():
            return
        sujos = getattr(self, "_gdn_replay_sujo_slots", None)
        if sujos is None:
            sujos = set()
            self._gdn_replay_sujo_slots = sujos
        bufs = self._hg_bufs
        n_vagas = int(bufs.get("gdn_replay_n_vagas", getattr(self, "_slots_estado", 0))) if bufs is not None else 0
        for s in slots:
            si = int(s)
            if 0 <= si < n_vagas:
                sujos.add(si)

    def _zerar_gdn_replay_slots(self, slots: Any) -> None:
        """Zera `dev_gdn_replay_n[s]` e `dev_gdn_buf_idx[s]` e limpa o marcador de replay pendente de `slots`.

        @param slots Iterável de índices físicos de slots recém-resetados, pós-prefill ou pós-restauração Tier-2/Fork.
        @return None
        @llmdoc Garante que um slot novo ou restaurado nunca reaplique vetores de replay de uma geração anterior.
        """
        sujos = getattr(self, "_gdn_replay_sujo_slots", None)
        bufs = getattr(self, "_hg_bufs", None)
        dev_n = bufs.get("dev_gdn_replay_n") if isinstance(bufs, dict) else None
        dev_b = bufs.get("dev_gdn_buf_idx") if isinstance(bufs, dict) else None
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
        """Materializa em HBM3 (`replayssm.ckpt`) o Deferred Register-Replay pendente dos `slots` indicados (0-ULP).

        @param slots Iterável de índices físicos de slots a comitar; se `None`, comita todos os slots pendentes.
        @param forcar Se `True`, invoca `mk_fn_gdn_commit_replay_slots` mesmo se o conjunto host não tiver marcado o slot.
        @return Quantidade de slots submetidos a `mk_fn_gdn_commit_replay_slots` (`0` quando no-op O(1)).
        @throws RuntimeError Se `mk_fn_gdn_commit_replay_slots` retornar código diferente de `0`.
        @llmdoc Ponto único de consistência antes de qualquer leitura externa de `replayssm.ckpt`: finalização de
                requisição, salvamento/evicção Tier-2 RAM, prefill incremental, captura de checkpoint, fallback para
                `persistente.hsaco`, troca de regime ou debug/auditoria.
        """
        if not self._usar_gdn_replay_flash():
            return 0
        bufs = self._hg_bufs
        assert bufs is not None
        lib = self._lib_flash_decode
        sujos = getattr(self, "_gdn_replay_sujo_slots", None)
        if sujos is None:
            sujos = set()
            self._gdn_replay_sujo_slots = sujos
        n_vagas = int(bufs.get("gdn_replay_n_vagas", bufs["dev_gdn_replay_n"].shape[0]))
        if slots is None:
            alvos = sorted(s for s in sujos if 0 <= int(s) < n_vagas)
        else:
            cand = sorted({int(s) for s in slots if 0 <= int(s) < n_vagas})
            alvos = cand if forcar else [s for s in cand if s in sujos]
        if not alvos:
            return 0
        n_slots = len(alvos)
        # Sincroniza o evento da cópia H2D anterior antes de sobrescrever `h_flush_slot_ids` (achado 7644a689 #4).
        ev_ant = bufs.get("ev_flush_slot_ids_pendente")
        if ev_ant is not None:
            ev_ant.synchronize()
            bufs["ev_flush_slot_ids_pendente"] = None
        np_flush = bufs.get("np_flush_slot_ids")
        if np_flush is not None:
            np_flush[:n_slots] = alvos
        else:
            for i_s, s_val in enumerate(alvos):
                bufs["h_flush_slot_ids"][i_s] = s_val
        bufs["flush_slot_ids_gpu"][:n_slots].copy_(bufs["h_flush_slot_ids"][:n_slots], non_blocking=True)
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
                ev_flush = bufs.get("ev_flush_slot_ids_obj")
                if ev_flush is None:
                    ev_flush = ev_cls(enable_timing=False)
                    bufs["ev_flush_slot_ids_obj"] = ev_flush
                ev_flush.record(stream_obj)
                bufs["ev_flush_slot_ids_pendente"] = ev_flush
        t_cap = int(bufs.get("gdn_replay_t_cap", T_PASSO_LOOKUP_T8))
        _verificar_chamada_flash_hip(
            lib.mk_fn_gdn_commit_replay_slots(
                bufs["gdn_s_base_ptrs_gpu"].data_ptr(),
                bufs["flush_slot_ids_gpu"].data_ptr(),
                bufs["dev_gdn_replay_n"].data_ptr(),
                bufs["dev_gdn_buf_idx"].data_ptr(),
                bufs["gdn_replay_all"].data_ptr(),
                len(CAMADAS_GDN_QWEN38),
                n_vagas,
                t_cap,
                n_slots,
                stream,
            ),
            "mk_fn_gdn_commit_replay_slots",
        )
        for s_val in alvos:
            sujos.discard(s_val)
        return n_slots

    def _consolidar_slot_para_hipgraph(self, estado: EstadoSlotMI300) -> None:
        """Coloca `estado` em forma canônica (`gdn_write_pos=0`, `num_accepted_prev=1`) ao entrar no HIP Graph Occ=4.

        @param estado Slot que pode ter vindo de passos recentes em `persistente.hsaco`.
        @return None
        @llmdoc No-op O(1) quando o slot já está canônico (pós-prefill ou pós-HIP Graph). Ao transicionar de
                `persistente.hsaco` com `gdn_write_pos > 0` ou `num_accepted_prev > 1`, reconstrói `S` em
                `replayssm.ckpt[s]` via PyTorch FP32 (`_reconstruir_estado_gdn_do_slot`, cuja ordem associativa difere
                do replay no kernel) e desloca `conv_state` (stride 10) e `ple_conv_state` (stride 16) para `0`.
                A verificação de eventual divergência numérica nessa transição depende de medição A/B real na MI300X.
        """
        wp = int(estado.gdn_write_pos)
        acc = int(estado.num_accepted_prev)
        if wp == 0 and acc == 1:
            return
        s = estado.slot_id
        off = max(0, acc - 1)
        if wp > 0:
            for c in CAMADAS_GDN_QWEN38:
                s_rec = _reconstruir_estado_gdn_do_slot(self.torch, self.estados_gpu, c, s, wp)
                self.estados_gpu[f"model.layers.{c}.linear_attn.replayssm.ckpt"][s].copy_(s_rec)
            estado.gdn_write_pos = 0
        if off > 0:
            for c in CAMADAS_GDN_QWEN38:
                cv = self.estados_gpu[f"model.layers.{c}.linear_attn.conv_state"][s]
                fatia = cv[:, off : off + 3].clone()
                cv.zero_()
                cv[:, :3].copy_(fatia)
            ple_cv = self.estados_gpu["model.layers.1.ple.ple_conv_state"][s]
            fatia_p = ple_cv[:, off : off + 9].clone()
            ple_cv.zero_()
            ple_cv[:, :9].copy_(fatia_p)
            estado.num_accepted_prev = 1

    def _sincronizar_ple_ngram_slot_flash(self, estado: EstadoSlotMI300) -> None:
        """Sincroniza `ple_ngram_state[s, 0:2]` a partir de `estado.tokens_em_cache[-2:]` ao sair do HIP Graph.

        @param estado Slot que executou passos no caminho HIP Graph Occ=4.
        @return None
        @llmdoc Mantém `ple_ngram_state[s, 0:2]` consistente ao retornar para `persistente.hsaco`, salvar Tier 2 RAM
                ou continuar prefill (sem afirmar igualdade bit-a-bit não medida entre `persistente.hsaco` e HIP Graph).
        """
        pool_ng = self.estados_gpu.get("model.layers.1.ple.ple_ngram_state")
        if pool_ng is not None:
            s = estado.slot_id
            toks = estado.tokens_em_cache
            tok_m2 = int(toks[-2]) if len(toks) >= 2 else EOS_PLE_QWEN38
            tok_m1 = int(toks[-1]) if len(toks) >= 1 else EOS_PLE_QWEN38
            pool_ng[s].zero_()
            pool_ng[s, 0] = tok_m2
            pool_ng[s, 1] = tok_m1
        estado._ple_ngram_sujo_hipgraph = False

    def _hc_misturar_hipgraph_flash(
        self,
        x_hc: Any,
        prefixo_hc: str,
        L: int,
        bufs: dict[str, Any],
        stream: int,
        *,
        com_inject: bool = True,
        mixed_dest: Any = None,
    ) -> None:
        """Executa HC K1 (`norm+w_down+silu`) + HC K2 (`w_up+sigmoid+mix[+w_inject]`) em 2 launches Occ=4.

        @param x_hc Tensor GPU BF16 `[L, 10240]` com o resíduo HC.
        @param prefixo_hc Prefixo dos pesos HC em `self.pesos_gpu`.
        @param L Quantidade de tokens no passo (`1 <= L <= 32`).
        @param bufs Dicionário de buffers estáticos `_hg_bufs`.
        @param stream Endereço `hipStream_t` da stream de captura/execução.
        @param com_inject Se `True`, calcula também `raw_inject [L, 4]` em paralelo no K2.
        @param mixed_dest Buffer opcional de destino `[L, 2560]` (padrão `bufs["mixed"]`).
        @return None
        @llmdoc Executa `mk_fn_hc_norm_down_silu_bf16` + `mk_fn_hc_up_mix_inject_bf16` em todo `1 <= L <= 32`.
        """
        lib = self._lib_flash_decode
        pesos = self.pesos_gpu
        w_norm = pesos[f"{prefixo_hc}.hc_norm.weight"]
        w_down = pesos[f"{prefixo_hc}.input_mix_weight_down.weight"]
        w_up = pesos[f"{prefixo_hc}.input_mix_weight_up.weight"]
        w_inj = pesos[f"{prefixo_hc}.block_inject_weight.weight"] if com_inject else None
        out_mix = bufs["mixed"] if mixed_dest is None else mixed_dest

        _verificar_chamada_flash_hip(
            lib.mk_fn_hc_norm_down_silu_bf16(
                x_hc.data_ptr(),
                w_norm.data_ptr(),
                w_down.data_ptr(),
                bufs["x_hc_norm"].data_ptr(),
                bufs["hc_down"].data_ptr(),
                bufs["hc_parcial_down"].data_ptr(),
                L,
                stream,
            ),
            "mk_fn_hc_norm_down_silu_bf16",
        )
        _verificar_chamada_flash_hip(
            lib.mk_fn_hc_up_mix_inject_bf16(
                bufs["x_hc_norm"].data_ptr(),
                bufs["hc_down"].data_ptr(),
                bufs["hc_parcial_down"].data_ptr(),
                w_up.data_ptr(),
                w_inj.data_ptr() if w_inj is not None else 0,
                out_mix.data_ptr(),
                bufs["raw_inject"].data_ptr() if com_inject else 0,
                L,
                stream,
            ),
            "mk_fn_hc_up_mix_inject_bf16",
        )

    def _aplicar_ple_hipgraph_flash(
        self,
        x_hc: Any,
        B: int,
        T: int,
        bufs: dict[str, Any],
        stream: int,
    ) -> None:
        """Executa a camada 1 PLE Engram completa sobre `ptr_ple_device` zero-copy dentro do HIP Graph.

        @param x_hc Resíduo HC GPU BF16 `[B * T, 10240]` atualizado in-place.
        @param B Tamanho do lote (`1, 2, 4` ou `8`).
        @param T Tokens por requisição (`4` ou `8`).
        @param bufs Dicionário `_hg_bufs`.
        @param stream Endereço `hipStream_t`.
        @return None
        @llmdoc `hash+gather zero-copy` + `key/value` em 1 launch `gemm_skinny_duplo` + `ple_decode_batched`.
        """
        lib = self._lib_flash_decode
        pesos = self.pesos_gpu
        p = "model.layers.1.ple"
        L = B * T
        lin_ple_hbm3 = int(getattr(self.tabela_ple, "linhas_hbm3", 0))
        if lin_ple_hbm3 > 0:
            if not hasattr(lib, "mk_fn_ple_hash_gather_hibrido_batched_bf16"):
                raise RuntimeError(
                    "PLE híbrida ativa (linhas_hbm3 > 0) exige flash_decode.so com "
                    "mk_fn_ple_hash_gather_hibrido_batched_bf16"
                )
            _verificar_chamada_flash_hip(
                lib.mk_fn_ple_hash_gather_hibrido_batched_bf16(
                    bufs["ids_ple_ext"].data_ptr(),
                    int(self.tabela_ple.ponteiro_hbm3),
                    int(self.tabela_ple.ponteiro_device_cauda),
                    self._lut_ple_bf16.data_ptr(),
                    pesos[f"{p}.layer_multipliers"].data_ptr(),
                    pesos[f"{p}.ngram_heads_vocab_sizes"].data_ptr(),
                    pesos[f"{p}.ngram_heads_offsets"].data_ptr(),
                    bufs["ple_emb"].data_ptr(),
                    int(self.tabela_ple.total_linhas),
                    lin_ple_hbm3,
                    B,
                    T,
                    stream,
                ),
                "mk_fn_ple_hash_gather_hibrido_batched_bf16",
            )
        else:
            _verificar_chamada_flash_hip(
                lib.mk_fn_ple_hash_gather_batched_bf16(
                    bufs["ids_ple_ext"].data_ptr(),
                    int(self.tabela_ple.ponteiro_device),
                    self._lut_ple_bf16.data_ptr(),
                    pesos[f"{p}.layer_multipliers"].data_ptr(),
                    pesos[f"{p}.ngram_heads_vocab_sizes"].data_ptr(),
                    pesos[f"{p}.ngram_heads_offsets"].data_ptr(),
                    bufs["ple_emb"].data_ptr(),
                    B,
                    T,
                    stream,
                ),
                "mk_fn_ple_hash_gather_batched_bf16",
            )
        _verificar_chamada_flash_hip(
            lib.mk_fn_gemm_skinny_duplo_bf16(
                bufs["ple_emb"].data_ptr(),
                pesos[f"{p}.key_proj.weight"].data_ptr(),
                pesos[f"{p}.value_proj.weight"].data_ptr(),
                bufs["ple_key"].data_ptr(),
                bufs["ple_val"].data_ptr(),
                L,
                HC_LARGURA_QWEN38,
                OCULTO_QWEN38,
                OCULTO_QWEN38,
                stream,
            ),
            "mk_fn_gemm_skinny_duplo_bf16(ple)",
        )
        _verificar_chamada_flash_hip(
            lib.mk_fn_ple_decode_batched_bf16(
                x_hc.data_ptr(),
                bufs["ple_key"].data_ptr(),
                bufs["ple_val"].data_ptr(),
                pesos[f"{p}.norm_key.weight"].data_ptr(),
                pesos[f"{p}.norm_query.weight"].data_ptr(),
                pesos[f"{p}.norm_conv.weight"].data_ptr(),
                pesos[f"{p}.conv1d.weight"].data_ptr(),
                bufs["ple_conv_ptrs"].data_ptr(),
                bufs["ple_gated"].data_ptr(),
                bufs["ent_ple_conv"].data_ptr(),
                PLE_CAPS_MI300[1],
                B,
                T,
                stream,
            ),
            "mk_fn_ple_decode_batched_bf16",
        )

    def _aplicar_qsa_hipgraph_flash(
        self,
        mixed: Any,
        prefixo_qsa: str,
        B: int,
        T: int,
        bufs: dict[str, Any],
        stream: int,
        *,
        rope_desl: int,
        eh_longo: int,
        pos_t: Any,
        mrope_t: Any,
        pags_t: Any,
        x_hc: Any,
        raw_inject: Any,
    ) -> None:
        """Executa um bloco QSA completo (`qkv+idx` fundido + `qsa_batched` + `o_proj+hc_injetar`) no HIP Graph.

        @param mixed Entrada misturada HC BF16 `[B * T, 2560]`.
        @param prefixo_qsa Ex.: `'model.layers.3.self_attn'` ou `'draft::model.layers.0.self_attn'`.
        @param B,T Dimensões do lote.
        @param bufs Dicionário `_hg_bufs`.
        @param stream Endereço `hipStream_t`.
        @param rope_desl Deslocamento base (`0` target, `1` draft).
        @param eh_longo `0` para atenção causal densa (`<= 2048`), `1` para seleção esparsa Top-512.
        @param pos_t,mrope_t,pags_t Controles GPU de posição, M-RoPE delta e tabela de páginas.
        @param x_hc,raw_inject Resíduo HC `[L, 10240]` atualizado in-place e logits HC `[L, 4]`.
        @return None
        @llmdoc Opera diretamente sobre `self.estados_gpu[f"{prefixo_qsa}.*"]` e `self.pesos_gpu[f"{prefixo_qsa}.*"]`.
        """
        lib = self._lib_flash_decode
        pesos = self.pesos_gpu
        estados = self.estados_gpu
        L = B * T
        cos_cache = pesos.get(
            f"{prefixo_qsa}.rotary_emb.cos_cache",
            pesos["model.layers.3.self_attn.rotary_emb.cos_cache"],
        )
        sin_cache = pesos.get(
            f"{prefixo_qsa}.rotary_emb.sin_cache",
            pesos["model.layers.3.self_attn.rotary_emb.sin_cache"],
        )
        _verificar_chamada_flash_hip(
            lib.mk_fn_gemm_skinny_duplo_bf16(
                mixed.data_ptr(),
                pesos[f"{prefixo_qsa}.qkv_proj.weight"].data_ptr(),
                pesos[f"{prefixo_qsa}.indexer.index_qk_proj.weight"].data_ptr(),
                bufs["qsa_qkv"].data_ptr(),
                bufs["qsa_idx"].data_ptr(),
                L,
                QSA_QKV_QWEN38,
                QSA_IDX_QWEN38,
                OCULTO_QWEN38,
                stream,
            ),
            "mk_fn_gemm_skinny_duplo_bf16(qsa)",
        )
        # Campanha K1 (provado em silício): Split-KV denso MFMA (`eh_longo_hip = 0`, `NSPLIT=64/32/16`) é
        # 2,2x–3,9x mais rápido que o 1-pass/escalar em `pos=512..2048` (`B=1..8`), virando o padrão;
        # `FLASH_QSA_CURTO_1PASS=1` permanece como opt-in em `B == 1` (`eh_longo_hip = -1`).
        eh_longo_hip = (
            -1
            if (int(eh_longo) == 0 and int(B) == 1 and getattr(self, "_flash_qsa_curto_1pass", False))
            else int(eh_longo)
        )
        raw_t = estados[f"{prefixo_qsa}.raw_key_cache"]
        usar_raw_cauda = bool(
            getattr(raw_t, "ndim", 0) == 3
            and int(raw_t.shape[1]) == 64
            and int(raw_t.shape[2]) == 128
            and hasattr(lib, "mk_fn_qsa_batched_cauda_bf16")
            and bufs.get("slot_ids_lote") is not None
        )
        if usar_raw_cauda:
            _verificar_chamada_flash_hip(
                lib.mk_fn_qsa_batched_cauda_bf16(
                    bufs["qsa_qkv"].data_ptr(),
                    bufs["qsa_idx"].data_ptr(),
                    pesos[f"{prefixo_qsa}.q_norm.weight"].data_ptr(),
                    pesos[f"{prefixo_qsa}.k_norm.weight"].data_ptr(),
                    pesos[f"{prefixo_qsa}.indexer.q_layernorm.weight"].data_ptr(),
                    pesos[f"{prefixo_qsa}.indexer.k_layernorm.weight"].data_ptr(),
                    cos_cache.data_ptr(),
                    sin_cache.data_ptr(),
                    pags_t.data_ptr(),
                    pos_t.data_ptr(),
                    mrope_t.data_ptr(),
                    bufs["qsa_q_rope"].data_ptr(),
                    bufs["qsa_iq_rope"].data_ptr(),
                    estados[f"{prefixo_qsa}.k_cache"].data_ptr(),
                    estados[f"{prefixo_qsa}.v_cache"].data_ptr(),
                    raw_t.data_ptr(),
                    estados[f"{prefixo_qsa}.compressed_key_cache"].data_ptr(),
                    bufs["qsa_scores"].data_ptr() if eh_longo else 0,
                    bufs["qsa_top_g"].data_ptr() if eh_longo else 0,
                    bufs["qsa_tmp_o"].data_ptr(),
                    bufs["qsa_tmp_ml"].data_ptr(),
                    bufs["qsa_gated"].data_ptr(),
                    ctypes.c_int32(int(rope_desl)),
                    ctypes.c_int32(int(cos_cache.shape[0])),
                    int(self.colunas_qsa),
                    int(bufs["qsa_g_stride"]) if eh_longo else 0,
                    BUDGET_QSA_GRUPOS if eh_longo else 0,
                    eh_longo_hip,
                    B,
                    T,
                    bufs["slot_ids_lote"].data_ptr(),
                    int(raw_t.shape[0]),
                    stream,
                ),
                "mk_fn_qsa_batched_cauda_bf16",
            )
        else:
            _verificar_chamada_flash_hip(
                lib.mk_fn_qsa_batched_bf16(
                    bufs["qsa_qkv"].data_ptr(),
                    bufs["qsa_idx"].data_ptr(),
                    pesos[f"{prefixo_qsa}.q_norm.weight"].data_ptr(),
                    pesos[f"{prefixo_qsa}.k_norm.weight"].data_ptr(),
                    pesos[f"{prefixo_qsa}.indexer.q_layernorm.weight"].data_ptr(),
                    pesos[f"{prefixo_qsa}.indexer.k_layernorm.weight"].data_ptr(),
                    cos_cache.data_ptr(),
                    sin_cache.data_ptr(),
                    pags_t.data_ptr(),
                    pos_t.data_ptr(),
                    mrope_t.data_ptr(),
                    bufs["qsa_q_rope"].data_ptr(),
                    bufs["qsa_iq_rope"].data_ptr(),
                    estados[f"{prefixo_qsa}.k_cache"].data_ptr(),
                    estados[f"{prefixo_qsa}.v_cache"].data_ptr(),
                    raw_t.data_ptr(),
                    estados[f"{prefixo_qsa}.compressed_key_cache"].data_ptr(),
                    bufs["qsa_scores"].data_ptr() if eh_longo else 0,
                    bufs["qsa_top_g"].data_ptr() if eh_longo else 0,
                    bufs["qsa_tmp_o"].data_ptr(),
                    bufs["qsa_tmp_ml"].data_ptr(),
                    bufs["qsa_gated"].data_ptr(),
                    ctypes.c_int32(int(rope_desl)),
                    ctypes.c_int32(int(cos_cache.shape[0])),
                    int(self.colunas_qsa),
                    int(bufs["qsa_g_stride"]) if eh_longo else 0,
                    BUDGET_QSA_GRUPOS if eh_longo else 0,
                    eh_longo_hip,
                    B,
                    T,
                    stream,
                ),
                "mk_fn_qsa_batched_bf16",
            )
        self._executar_out_proj_hc_injetar_hipgraph_flash(
            bufs["qsa_gated"],
            pesos[f"{prefixo_qsa}.o_proj.weight"],
            raw_inject,
            x_hc,
            bufs,
            L,
            stream,
            "qsa",
        )

    def _executar_out_proj_hc_injetar_hipgraph_flash(
        self,
        x_in: Any,
        w_out: Any,
        raw_inject: Any,
        x_hc: Any,
        bufs: dict[str, Any],
        L: int,
        stream: int,
        contexto: str,
    ) -> None:
        """Executa `out_proj + hc_injetar` (Split-K=2 em `L > 16` via `FLASH_OUT_PROJ_SK2=1` ou caminho 1-launch).

        @param x_in Ativação BF16 `[L, 6144]`.
        @param w_out Peso BF16 `[2560, 6144]`.
        @param raw_inject Logits HC BF16 `[L, 4]`.
        @param x_hc Resíduo HC BF16 `[L, 10240]` atualizado in-place.
        @param bufs Dicionário `_hg_bufs` (reutiliza `moe_parcial_rotas` sem alocação extra).
        @param L Quantidade de tokens (`1 <= L <= 32`).
        @param stream Ponteiro `hipStream_t`.
        @param contexto Rótulo curto (`'gdn'` ou `'qsa'`).
        @return None
        @llmdoc Reutiliza `bufs["moe_parcial_rotas"]` (`2,62 MB >= 640 KiB`) disjunto do sub-bloco MoE.
        """
        lib = self._lib_flash_decode
        parcial = bufs.get("moe_parcial_rotas")
        if (
            L > 16
            and parcial is not None
            and getattr(self, "_flash_out_proj_sk2", True)
            and hasattr(lib, "mk_fn_out_proj_hc_injetar_sk2_bf16")
        ):
            _verificar_chamada_flash_hip(
                lib.mk_fn_out_proj_hc_injetar_sk2_bf16(
                    x_in.data_ptr(),
                    w_out.data_ptr(),
                    raw_inject.data_ptr(),
                    x_hc.data_ptr(),
                    parcial.data_ptr(),
                    L,
                    stream,
                ),
                f"mk_fn_out_proj_hc_injetar_sk2_bf16({contexto})",
            )
            return
        _verificar_chamada_flash_hip(
            lib.mk_fn_out_proj_hc_injetar_bf16(
                x_in.data_ptr(),
                w_out.data_ptr(),
                raw_inject.data_ptr(),
                x_hc.data_ptr(),
                L,
                stream,
            ),
            f"mk_fn_out_proj_hc_injetar_bf16({contexto})",
        )

    def _aplicar_moe_e_injetar_hipgraph_flash(
        self,
        x_hc: Any,
        prefixo_hc: str,
        prefixo_moe: str,
        L: int,
        bufs: dict[str, Any],
        stream: int,
    ) -> None:
        """Executa sub-bloco MoE completo (`HC mix` + `gate+shared_gu` + `rotear` + `silu+quant` + `w13` + `w2` + `epílogo 4-em-1`).

        @param x_hc Resíduo HC GPU BF16 `[L, 10240]` atualizado in-place.
        @param prefixo_hc Prefixo dos pesos HC MLP (`model.layers.{c}.mlp_hyper_connection` ou draft).
        @param prefixo_moe Prefixo dos pesos MoE (`model.layers.{c}.mlp` ou draft).
        @param L Quantidade de tokens (`1 <= L <= 32`).
        @param bufs Dicionário `_hg_bufs`.
        @param stream Endereço `hipStream_t`.
        @return None
        @llmdoc 100% sobre os mesmos bancos FP8 `shuffle16x16` + BF16 da HBM3 (`0` byte duplicado, `0` `atomicAdd`, `Occ=4`).
        """
        lib = self._lib_flash_decode
        pesos = self.pesos_gpu
        max_blocos = L * TOPK_MOE_QWEN38

        self._hc_misturar_hipgraph_flash(
            x_hc,
            prefixo_hc,
            L,
            bufs,
            stream,
            com_inject=True,
        )
        _verificar_chamada_flash_hip(
            lib.mk_fn_gemm_skinny_duplo_bf16(
                bufs["mixed"].data_ptr(),
                pesos[f"{prefixo_moe}.gate.weight"].data_ptr(),
                pesos[f"{prefixo_moe}.shared_expert.gate_up_proj.weight"].data_ptr(),
                bufs["moe_gate_out"].data_ptr(),
                bufs["moe_sh_gu"].data_ptr(),
                L,
                EXPERTS_QWEN38 + 1,
                2 * INTERMEDIARIO_MOE,
                OCULTO_QWEN38,
                stream,
            ),
            "mk_fn_gemm_skinny_duplo_bf16(moe)",
        )
        _verificar_chamada_flash_hip(
            lib.mk_fn_moe_rotear_silu_quant_a(
                bufs["moe_gate_out"].data_ptr(),
                bufs["moe_tok_ord"].data_ptr(),
                bufs["moe_w_ord"].data_ptr(),
                bufs["moe_t_e"].data_ptr(),
                bufs["moe_t_m0"].data_ptr(),
                bufs["moe_t_cnt"].data_ptr(),
                bufs["moe_n_tar"].data_ptr(),
                bufs["moe_sh_gu"].data_ptr(),
                bufs["moe_sh_act"].data_ptr(),
                bufs["mixed"].data_ptr(),
                bufs["moe_a_fp8"].data_ptr(),
                bufs["moe_sa"].data_ptr(),
                L,
                EXPERTS_QWEN38 + 1,
                2 * INTERMEDIARIO_MOE,
                stream,
            ),
            "mk_fn_moe_rotear_silu_quant_a",
        )
        buf_inter_f32 = bufs.get("moe_inter_f32")
        usar_sn40_sk5 = (
            L <= 4
            and bool(getattr(self, "_flash_moe_sn40_sk5", True))
            and buf_inter_f32 is not None
            and hasattr(lib, "mk_fn_moe_decode_gate_up_sn40_sk5_f32_fp8")
            and hasattr(lib, "mk_fn_moe_decode_down_scatter_n64_f32_fp8")
        )
        cap_f32_lote_ok = buf_inter_f32 is not None and (
            not hasattr(buf_inter_f32, "shape") or int(buf_inter_f32.shape[0]) >= max_blocos
        )
        usar_f32_lote_flag = bool(
            getattr(self, "_usar_moe_f32_lote", getattr(self, "_flash_moe_f32_lote", False))
        )
        if hasattr(self, "_flash_moe_f32_lote") and not bool(self._flash_moe_f32_lote):
            usar_f32_lote_flag = False
        moe_f32_lote_max_l = int(getattr(self, "_moe_f32_lote_max_l", FLASH_MOE_F32_LOTE_MAX_L_PADRAO))
        usar_f32_lote = (
            usar_f32_lote_flag
            and 5 <= L <= moe_f32_lote_max_l
            and cap_f32_lote_ok
            and hasattr(lib, "mk_fn_moe_decode_gate_up_f32_lote_fp8")
            and hasattr(lib, "mk_fn_moe_decode_down_scatter_f32_lote_fp8")
        )
        if usar_sn40_sk5:
            _verificar_chamada_flash_hip(
                lib.mk_fn_moe_decode_gate_up_sn40_sk5_f32_fp8(
                    bufs["moe_a_fp8"].data_ptr(),
                    bufs["moe_sa"].data_ptr(),
                    bufs["moe_tok_ord"].data_ptr(),
                    pesos[f"{prefixo_moe}.experts.w13_weight"].data_ptr(),
                    pesos[f"{prefixo_moe}.experts.w13_weight_scale"].data_ptr(),
                    bufs["moe_t_e"].data_ptr(),
                    bufs["moe_t_m0"].data_ptr(),
                    bufs["moe_t_cnt"].data_ptr(),
                    bufs["moe_n_tar"].data_ptr(),
                    buf_inter_f32.data_ptr(),
                    max_blocos,
                    stream,
                ),
                "mk_fn_moe_decode_gate_up_sn40_sk5_f32_fp8",
            )
            _verificar_chamada_flash_hip(
                lib.mk_fn_moe_decode_down_scatter_n64_f32_fp8(
                    buf_inter_f32.data_ptr(),
                    pesos[f"{prefixo_moe}.experts.w2_weight"].data_ptr(),
                    pesos[f"{prefixo_moe}.experts.w2_weight_scale"].data_ptr(),
                    bufs["moe_w_ord"].data_ptr(),
                    bufs["moe_t_e"].data_ptr(),
                    bufs["moe_t_m0"].data_ptr(),
                    bufs["moe_t_cnt"].data_ptr(),
                    bufs["moe_n_tar"].data_ptr(),
                    bufs["moe_parcial_rotas"].data_ptr(),
                    max_blocos,
                    stream,
                ),
                "mk_fn_moe_decode_down_scatter_n64_f32_fp8",
            )
        elif usar_f32_lote:
            _verificar_chamada_flash_hip(
                lib.mk_fn_moe_decode_gate_up_f32_lote_fp8(
                    bufs["moe_a_fp8"].data_ptr(),
                    bufs["moe_sa"].data_ptr(),
                    bufs["moe_tok_ord"].data_ptr(),
                    pesos[f"{prefixo_moe}.experts.w13_weight"].data_ptr(),
                    pesos[f"{prefixo_moe}.experts.w13_weight_scale"].data_ptr(),
                    bufs["moe_t_e"].data_ptr(),
                    bufs["moe_t_m0"].data_ptr(),
                    bufs["moe_t_cnt"].data_ptr(),
                    bufs["moe_n_tar"].data_ptr(),
                    buf_inter_f32.data_ptr(),
                    max_blocos,
                    stream,
                ),
                "mk_fn_moe_decode_gate_up_f32_lote_fp8",
            )
            _verificar_chamada_flash_hip(
                lib.mk_fn_moe_decode_down_scatter_f32_lote_fp8(
                    buf_inter_f32.data_ptr(),
                    pesos[f"{prefixo_moe}.experts.w2_weight"].data_ptr(),
                    pesos[f"{prefixo_moe}.experts.w2_weight_scale"].data_ptr(),
                    bufs["moe_w_ord"].data_ptr(),
                    bufs["moe_t_e"].data_ptr(),
                    bufs["moe_t_m0"].data_ptr(),
                    bufs["moe_t_cnt"].data_ptr(),
                    bufs["moe_n_tar"].data_ptr(),
                    bufs["moe_parcial_rotas"].data_ptr(),
                    max_blocos,
                    stream,
                ),
                "mk_fn_moe_decode_down_scatter_f32_lote_fp8",
            )
        else:
            _verificar_chamada_flash_hip(
                lib.mk_fn_moe_decode_gate_up_indireto_fp8(
                    bufs["moe_a_fp8"].data_ptr(),
                    bufs["moe_sa"].data_ptr(),
                    bufs["moe_tok_ord"].data_ptr(),
                    pesos[f"{prefixo_moe}.experts.w13_weight"].data_ptr(),
                    pesos[f"{prefixo_moe}.experts.w13_weight_scale"].data_ptr(),
                    bufs["moe_t_e"].data_ptr(),
                    bufs["moe_t_m0"].data_ptr(),
                    bufs["moe_t_cnt"].data_ptr(),
                    bufs["moe_n_tar"].data_ptr(),
                    bufs["moe_inter_fp8"].data_ptr(),
                    bufs["moe_s_inter"].data_ptr(),
                    max_blocos,
                    stream,
                ),
                "mk_fn_moe_decode_gate_up_indireto_fp8",
            )
            _verificar_chamada_flash_hip(
                lib.mk_fn_moe_decode_down_scatter_rotas_fp8(
                    bufs["moe_inter_fp8"].data_ptr(),
                    bufs["moe_s_inter"].data_ptr(),
                    pesos[f"{prefixo_moe}.experts.w2_weight"].data_ptr(),
                    pesos[f"{prefixo_moe}.experts.w2_weight_scale"].data_ptr(),
                    bufs["moe_w_ord"].data_ptr(),
                    bufs["moe_t_e"].data_ptr(),
                    bufs["moe_t_m0"].data_ptr(),
                    bufs["moe_t_cnt"].data_ptr(),
                    bufs["moe_n_tar"].data_ptr(),
                    bufs["moe_parcial_rotas"].data_ptr(),
                    max_blocos,
                    stream,
                ),
                "mk_fn_moe_decode_down_scatter_rotas_fp8",
            )
        _verificar_chamada_flash_hip(
            lib.mk_fn_moe_shared_down_reduce_hc_injetar_bf16(
                bufs["moe_sh_act"].data_ptr(),
                pesos[f"{prefixo_moe}.shared_expert.down_proj.weight"].data_ptr(),
                bufs["moe_gate_out"].data_ptr(),
                bufs["moe_tok_ord"].data_ptr(),
                bufs["moe_parcial_rotas"].data_ptr(),
                bufs["raw_inject"].data_ptr(),
                x_hc.data_ptr(),
                EXPERTS_QWEN38 + 1,
                L,
                stream,
            ),
            "mk_fn_moe_shared_down_reduce_hc_injetar_bf16",
        )

    def _executar_camada_draft_hipgraph_flash(
        self,
        x_in: Any,
        ids_in: Any,
        B: int,
        T: int,
        bufs: dict[str, Any],
        stream: int,
        *,
        eh_longo: int,
        pos_t: Any,
        mrope_t: Any,
        pags_t: Any,
        x_out: Any,
        mixed_out: Any,
    ) -> None:
        """Executa 1 passada da camada draft MTP (`mtp.layers.0`) 100% em kernels HIP Occ=4 dentro do HIP Graph.

        @param x_in Hidden HC BF16 `[B * T, 10240]` vindo do target ou da passada anterior do draft.
        @param ids_in IDs de token `int32 [B * T]` deslocados para o draft.
        @param B,T Dimensões do lote (`T=4` no sync, `T=1` na cadeia `d2`/`d3`).
        @param bufs Dicionário `_hg_bufs`.
        @param stream Endereço `hipStream_t`.
        @param eh_longo `0` denso ou `1` esparso Top-512.
        @param pos_t,mrope_t,pags_t Controles GPU da camada QSA do draft (`rope_desl = 1`).
        @param x_out Saída oculta BF16 `[B * T, 10240]`.
        @param mixed_out Saída misturada final BF16 `[B * T, 2560]` para `lm_head_argmax`.
        @return None
        @llmdoc Fatiamento automático de `fc_hidden` em blocos `<= 32` linhas quando `L * 4 > 32` (`B >= 4, T = 4`).
        """
        lib = self._lib_flash_decode
        pesos = self.pesos_gpu
        L = B * T

        # Prólogo MTP: embedding + pre_fc_norm_embedding + pre_fc_norm_hidden (fundido em 1 launch quando ativo) + FCs + soma.
        usar_prologo_fundido = (
            getattr(self, "_flash_mtp_prologo_fundido", True)
            and hasattr(lib, "mk_fn_draft_prologo_embed_norms_bf16")
        )
        if usar_prologo_fundido:
            _verificar_chamada_flash_hip(
                lib.mk_fn_draft_prologo_embed_norms_bf16(
                    ids_in.data_ptr(),
                    pesos["model.embed_tokens.weight"].data_ptr(),
                    pesos["draft::mtp.pre_fc_norm_embedding.weight"].data_ptr(),
                    x_in.data_ptr(),
                    pesos["draft::mtp.pre_fc_norm_hidden.weight"].data_ptr(),
                    bufs["draft_e_n"].data_ptr(),
                    bufs["draft_h_n"].data_ptr(),
                    L,
                    stream,
                ),
                "mk_fn_draft_prologo_embed_norms_bf16",
            )
            _verificar_chamada_flash_hip(
                lib.mk_fn_gemm_skinny_bf16(
                    bufs["draft_e_n"].data_ptr(),
                    pesos["draft::mtp.fc_embedding.weight"].data_ptr(),
                    bufs["draft_e_fc"].data_ptr(),
                    L,
                    OCULTO_QWEN38,
                    OCULTO_QWEN38,
                    stream,
                ),
                "mk_fn_gemm_skinny_bf16(fc_embedding)",
            )
        else:
            _verificar_chamada_flash_hip(
                lib.mk_fn_embed_gather_bf16(
                    ids_in.data_ptr(),
                    pesos["model.embed_tokens.weight"].data_ptr(),
                    bufs["draft_emb"].data_ptr(),
                    L,
                    stream,
                ),
                "mk_fn_embed_gather_bf16(draft)",
            )
            _verificar_chamada_flash_hip(
                lib.mk_fn_gemma_rmsnorm_bf16(
                    bufs["draft_emb"].data_ptr(),
                    pesos["draft::mtp.pre_fc_norm_embedding.weight"].data_ptr(),
                    bufs["draft_e_n"].data_ptr(),
                    L,
                    OCULTO_QWEN38,
                    stream,
                ),
                "mk_fn_gemma_rmsnorm_bf16(draft_emb)",
            )
            _verificar_chamada_flash_hip(
                lib.mk_fn_gemm_skinny_bf16(
                    bufs["draft_e_n"].data_ptr(),
                    pesos["draft::mtp.fc_embedding.weight"].data_ptr(),
                    bufs["draft_e_fc"].data_ptr(),
                    L,
                    OCULTO_QWEN38,
                    OCULTO_QWEN38,
                    stream,
                ),
                "mk_fn_gemm_skinny_bf16(fc_embedding)",
            )
            _verificar_chamada_flash_hip(
                lib.mk_fn_gemma_rmsnorm_bf16(
                    x_in.data_ptr(),
                    pesos["draft::mtp.pre_fc_norm_hidden.weight"].data_ptr(),
                    bufs["draft_h_n"].data_ptr(),
                    L,
                    HC_LARGURA_QWEN38,
                    stream,
                ),
                "mk_fn_gemma_rmsnorm_bf16(draft_hid)",
            )
        total_lin_fc = L * HC_RAMOS
        h_n_flat = bufs["draft_h_n"].view(-1, OCULTO_QWEN38)
        h_fc_flat = bufs["draft_h_fc"].view(-1, OCULTO_QWEN38)
        w_fc_hid = pesos["draft::mtp.fc_hidden.weight"]
        for r0 in range(0, total_lin_fc, MAX_L_DEC_FLASH):
            n_fatia = min(MAX_L_DEC_FLASH, total_lin_fc - r0)
            _verificar_chamada_flash_hip(
                lib.mk_fn_gemm_skinny_bf16(
                    h_n_flat[r0].data_ptr(),
                    w_fc_hid.data_ptr(),
                    h_fc_flat[r0].data_ptr(),
                    n_fatia,
                    OCULTO_QWEN38,
                    OCULTO_QWEN38,
                    stream,
                ),
                "mk_fn_gemm_skinny_bf16(fc_hidden)",
            )
        _verificar_chamada_flash_hip(
            lib.mk_fn_draft_somar_h_e_bf16(
                bufs["draft_h_fc"].data_ptr(),
                bufs["draft_e_fc"].data_ptr(),
                x_out.data_ptr(),
                L,
                stream,
            ),
            "mk_fn_draft_somar_h_e_bf16",
        )

        # Bloco QSA draft (`rope_desl = 1`) + Bloco MoE draft + HC mixer final draft.
        self._hc_misturar_hipgraph_flash(
            x_out, "draft::model.layers.0.attn_hyper_connection", L, bufs, stream, com_inject=True
        )
        self._aplicar_qsa_hipgraph_flash(
            bufs["mixed"],
            "draft::model.layers.0.self_attn",
            B,
            T,
            bufs,
            stream,
            rope_desl=1,
            eh_longo=eh_longo,
            pos_t=pos_t,
            mrope_t=mrope_t,
            pags_t=pags_t,
            x_hc=x_out,
            raw_inject=bufs["raw_inject"],
        )
        self._aplicar_moe_e_injetar_hipgraph_flash(
            x_out,
            "draft::model.layers.0.mlp_hyper_connection",
            "draft::model.layers.0.mlp",
            L,
            bufs,
            stream,
        )
        self._hc_misturar_hipgraph_flash(
            x_out,
            "draft::model.hyper_connection_mixer",
            L,
            bufs,
            stream,
            com_inject=False,
            mixed_dest=mixed_out,
        )

    def _lm_head_argmax_hipgraph_flash(
        self,
        mixed_t: Any,
        alvos_out_t: Any,
        L: int,
        bufs: dict[str, Any],
        stream: int,
        tag: str,
    ) -> None:
        """Executa `lm_head + argmax` greedy via CABECA-PODA (`poda2` INT8, poda `δ = 0` frente à Fase 3) com fallback BF16 limpo.

        @param mixed_t Entrada misturada final BF16 `[L, 2560]`.
        @param alvos_out_t Saída GPU `int32 [L]` recebendo os IDs vencedores.
        @param L Quantidade de tokens (`1 <= L <= 32`).
        @param bufs Dicionário `_hg_bufs` com os buffers scratch de `lm_head` / `poda2`.
        @param stream Endereço `hipStream_t` da stream ativa.
        @param tag Rótulo diagnóstico da chamada (`target`, `d1`, `d2`, `d3`).
        @return None
        @llmdoc Usa `mk_fn_lm_head_poda2_argmax_bf16` sempre que `lm_head.poda.{q8,escala,cota}` e os 4 buffers
                scratch PODA-2 estiverem disponíveis (e `FLASH_HIPGRAPH_PODA2` não estiver desligado), preservando
                `mixed_final` intacto para o caminho `temp > 0` (Leviathan via `F.linear(..., lm_head.weight)`).
                Precisão numérica (A1): a poda do PODA-2 é `δ = 0` exata em relação à aritmética de referência da
                própria Fase 3 (`= kernel L = 1`, `fmaf` por lane + redução por wave64 sobre `lm_head.weight` BF16).
                Já `mk_fn_lm_head_argmax_bf16` com `L >= 2` acumula via MFMA 16×16×16 em ordem FP32 distinta,
                podendo divergir da Fase 3 em empates de 1 ULP BF16. Quando `poda2` não estiver presente
                (ex.: testes CPU sem `lm_head.poda.*` ou `FLASH_HIPGRAPH_PODA2=0`), recua limpo para
                `mk_fn_lm_head_argmax_bf16` (BF16 completo).
        """
        lib = self._lib_flash_decode
        pesos = self.pesos_gpu
        usar_poda2 = (
            bool(getattr(self, "_flash_hipgraph_poda2", True))
            and "lm_head.poda.q8" in pesos
            and "lm_head.poda.escala" in pesos
            and "lm_head.poda.cota" in pesos
            and "lm_poda_tile_sup" in bufs
            and "lm_poda_blk_lmax" in bufs
            and "lm_poda_cand_tiles" in bufs
            and "lm_poda_cand_cnt" in bufs
        )
        if usar_poda2:
            _verificar_chamada_flash_hip(
                lib.mk_fn_lm_head_poda2_argmax_bf16(
                    mixed_t.data_ptr(),
                    pesos["lm_head.poda.q8"].data_ptr(),
                    pesos["lm_head.poda.escala"].data_ptr(),
                    pesos["lm_head.poda.cota"].data_ptr(),
                    pesos["lm_head.weight"].data_ptr(),
                    bufs["lm_poda_tile_sup"].data_ptr(),
                    bufs["lm_poda_blk_lmax"].data_ptr(),
                    bufs["lm_poda_cand_tiles"].data_ptr(),
                    bufs["lm_poda_cand_cnt"].data_ptr(),
                    alvos_out_t.data_ptr(),
                    L,
                    VOCAB_QWEN38,
                    stream,
                ),
                f"mk_fn_lm_head_poda2_argmax_bf16({tag})",
            )
            return
        _verificar_chamada_flash_hip(
            lib.mk_fn_lm_head_argmax_bf16(
                mixed_t.data_ptr(),
                pesos["lm_head.weight"].data_ptr(),
                bufs["lm_max_vals"].data_ptr(),
                bufs["lm_max_ids"].data_ptr(),
                alvos_out_t.data_ptr(),
                L,
                VOCAB_QWEN38,
                stream,
            ),
            f"mk_fn_lm_head_argmax_bf16({tag})",
        )

    def _corpo_target_hipgraph_flash(
        self,
        B: int,
        T: int,
        eh_longo: int,
        bufs: dict[str, Any],
        stream: int,
        *,
        com_argmax: bool = True,
        taps_dflash2_dest: Any = None,
    ) -> None:
        """Corpo completo das 48 camadas target (+ `lm_head_argmax` opcional) capturado no HIP Graph Occ=4.

        @param B Tamanho do bucket (`1, 2, 4` ou `8`).
        @param T Tokens por requisição (`4` ou `8`).
        @param eh_longo `0` denso (`<= 2048`) ou `1` esparso Top-512 (`> 2048`).
        @param bufs Dicionário `_hg_bufs`.
        @param stream Endereço `hipStream_t`.
        @param com_argmax Se `True` (padrão), executa `_lm_head_argmax_hipgraph_flash` (`poda2` INT8); se `False`,
                          encerra em `mixed_final` para que o Mega-Grafo `temp > 0` execute 1 único `lm_head` BF16
                          sem desperdiçar `poda2`.
        @return None
        @llmdoc Grava `x_hc [L, 10240]`, `mixed_final [L, 2560]` e (se `com_argmax=True`) `alvos_target [L]` sem alocar 1 byte na GPU.
        """
        lib = self._lib_flash_decode
        pesos = self.pesos_gpu
        L = B * T
        x_hc = bufs["x_hc"]
        _, t_cap_gdn = self._gdn_snaps_cap_flash(bufs, T)

        _verificar_chamada_flash_hip(
            lib.mk_fn_embed_hc_expand_bf16(
                bufs["ids_target"].data_ptr(),
                pesos["model.embed_tokens.weight"].data_ptr(),
                x_hc.data_ptr(),
                L,
                stream,
            ),
            "mk_fn_embed_hc_expand_bf16",
        )

        for c in range(NUM_CAMADAS_QWEN38):
            if c == 1:
                self._aplicar_ple_hipgraph_flash(x_hc, B, T, bufs, stream)

            pa = f"model.layers.{c}.attn_hyper_connection"
            self._hc_misturar_hipgraph_flash(
                x_hc,
                pa,
                L,
                bufs,
                stream,
                com_inject=True,
            )

            ig = MAPA_INDICE_GDN_QWEN38.get(c)
            if ig is not None:
                p_gdn = f"model.layers.{c}.linear_attn"
                qkvzba_c = bufs["qkvzba_gdn_all"][ig]
                _verificar_chamada_flash_hip(
                    lib.mk_fn_gemm_skinny_bf16(
                        bufs["mixed"].data_ptr(),
                        pesos[f"{p_gdn}.in_proj_qkvzba.weight"].data_ptr(),
                        qkvzba_c.data_ptr(),
                        L,
                        GDN_QKVZBA_QWEN38,
                        OCULTO_QWEN38,
                        stream,
                    ),
                    "mk_fn_gemm_skinny_bf16(gdn_in)",
                )
                if self._usar_gdn_replay_flash():
                    _verificar_chamada_flash_hip(
                        lib.mk_fn_gdn_passo_fundido_replay_bf16(
                            qkvzba_c.data_ptr(),
                            bufs["gdn_conv_ptrs"][ig].data_ptr(),
                            bufs["gdn_s_ptrs"][ig].data_ptr(),
                            bufs["slot_ids_lote"].data_ptr(),
                            bufs["dev_gdn_replay_n"].data_ptr(),
                            bufs["dev_gdn_buf_idx"].data_ptr(),
                            bufs["gdn_replay_all"][ig].data_ptr(),
                            pesos[f"{p_gdn}.conv1d.weight"].data_ptr(),
                            pesos[f"{p_gdn}.A_log"].data_ptr(),
                            pesos[f"{p_gdn}.dt_bias"].data_ptr(),
                            pesos[f"{p_gdn}.norm.weight"].data_ptr(),
                            bufs["gdn_gated"].data_ptr(),
                            CONV_L_GDN,
                            int(bufs.get("gdn_replay_n_vagas", self._slots_estado)),
                            int(bufs.get("gdn_replay_t_cap", T_PASSO_LOOKUP_T8)),
                            B,
                            T,
                            stream,
                        ),
                        "mk_fn_gdn_passo_fundido_replay_bf16",
                    )
                else:
                    _verificar_chamada_flash_hip(
                        lib.mk_fn_gdn_passo_batched_bf16(
                            qkvzba_c.data_ptr(),
                            bufs["gdn_conv_out"].data_ptr(),
                            bufs["gdn_conv_ptrs"][ig].data_ptr(),
                            bufs["gdn_s_ptrs"][ig].data_ptr(),
                            bufs["s_snaps_all"][ig].data_ptr(),
                            pesos[f"{p_gdn}.conv1d.weight"].data_ptr(),
                            pesos[f"{p_gdn}.A_log"].data_ptr(),
                            pesos[f"{p_gdn}.dt_bias"].data_ptr(),
                            pesos[f"{p_gdn}.norm.weight"].data_ptr(),
                            bufs["gdn_gated"].data_ptr(),
                            CONV_L_GDN,
                            t_cap_gdn,
                            B,
                            T,
                            stream,
                        ),
                        "mk_fn_gdn_passo_batched_bf16",
                    )
                self._executar_out_proj_hc_injetar_hipgraph_flash(
                    bufs["gdn_gated"],
                    pesos[f"{p_gdn}.out_proj.weight"],
                    bufs["raw_inject"],
                    x_hc,
                    bufs,
                    L,
                    stream,
                    "gdn",
                )
            else:
                self._aplicar_qsa_hipgraph_flash(
                    bufs["mixed"],
                    f"model.layers.{c}.self_attn",
                    B,
                    T,
                    bufs,
                    stream,
                    rope_desl=0,
                    eh_longo=eh_longo,
                    pos_t=bufs["pos_por_req"],
                    mrope_t=bufs["mrope_delta"],
                    pags_t=bufs["paginas_por_req"],
                    x_hc=x_hc,
                    raw_inject=bufs["raw_inject"],
                )

            self._aplicar_moe_e_injetar_hipgraph_flash(
                x_hc,
                f"model.layers.{c}.mlp_hyper_connection",
                f"model.layers.{c}.mlp",
                L,
                bufs,
                stream,
            )
            if taps_dflash2_dest is not None:
                idx_tap_df = self._dflash2_mapa_camadas.get(c)
                if idx_tap_df is not None:
                    self._dflash2_motor.extrair_tap_hc_mean(
                        x_hc[:L],
                        taps_dflash2_dest,
                        idx_tap_df,
                        hc_ramos=HC_RAMOS,
                        stream_ptr=stream,
                    )

        self._hc_misturar_hipgraph_flash(
            x_hc,
            "model.hyper_connection_mixer",
            L,
            bufs,
            stream,
            com_inject=False,
            mixed_dest=bufs["mixed_final"],
        )
        if com_argmax:
            self._lm_head_argmax_hipgraph_flash(
                bufs["mixed_final"],
                bufs["alvos_target"],
                L,
                bufs,
                stream,
                "target",
            )

    def _corpo_draft_hipgraph_flash(self, B: int, T: int, eh_longo: int, bufs: dict[str, Any], stream: int) -> None:
        """Corpo completo de commit/rollback GDN+PLE + Draft MTP3 (`sync + d1 + d2 + d3`) em 1 HIP Graph.

        @param B Tamanho do bucket (`1, 2, 4` ou `8`).
        @param T Tokens por requisição (`4` executa commit/rollback + MTP3; `8` executa somente commit/rollback).
        @param eh_longo `0` denso ou `1` esparso Top-512 para a camada QSA do draft.
        @param bufs Dicionário `_hg_bufs`.
        @param stream Endereço `hipStream_t`.
        @return None
        @llmdoc Mantém os slots em forma canônica após o commit/rollback; para `T=8`, zero custo de draft na GPU.
        """
        lib = self._lib_flash_decode
        b_cap_gdn, t_cap_gdn = self._gdn_snaps_cap_flash(bufs, T)

        if self._usar_gdn_replay_flash():
            _verificar_chamada_flash_hip(
                lib.mk_fn_commit_conv_e_marcar_replay_batched(
                    bufs["ple_conv_ptrs"].data_ptr(),
                    bufs["ent_ple_conv"].data_ptr(),
                    bufs["gdn_conv_ptrs"].data_ptr(),
                    bufs["qkvzba_gdn_all"].data_ptr(),
                    bufs["aceitos_por_req"].data_ptr(),
                    bufs["slot_ids_lote"].data_ptr(),
                    bufs["dev_gdn_replay_n"].data_ptr(),
                    bufs["dev_gdn_buf_idx"].data_ptr(),
                    PLE_CAPS_MI300[1],
                    CONV_L_GDN,
                    8,
                    MAX_L_DEC_FLASH,
                    GDN_QKVZBA_QWEN38,
                    int(bufs.get("gdn_replay_n_vagas", self._slots_estado)),
                    B,
                    T,
                    stream,
                ),
                "mk_fn_commit_conv_e_marcar_replay_batched",
            )
        else:
            _verificar_chamada_flash_hip(
                lib.mk_fn_commit_rollback_batched(
                    bufs["ple_conv_ptrs"].data_ptr(),
                    bufs["ent_ple_conv"].data_ptr(),
                    bufs["gdn_conv_ptrs"].data_ptr(),
                    bufs["qkvzba_gdn_all"].data_ptr(),
                    bufs["gdn_s_ptrs"].data_ptr(),
                    bufs["s_snaps_all"].data_ptr(),
                    bufs["aceitos_por_req"].data_ptr(),
                    PLE_CAPS_MI300[1],
                    CONV_L_GDN,
                    8,
                    b_cap_gdn,
                    MAX_L_DEC_FLASH,
                    t_cap_gdn,
                    GDN_QKVZBA_QWEN38,
                    B,
                    T,
                    stream,
                ),
                "mk_fn_commit_rollback_batched",
            )
        if T != T_PASSO_MTP:
            return

        self._executar_camada_draft_hipgraph_flash(
            bufs["x_hc"],
            bufs["ids_draft_sync"],
            B,
            T_PASSO_MTP,
            bufs,
            stream,
            eh_longo=eh_longo,
            pos_t=bufs["pos_por_req"],
            mrope_t=bufs["mrope_delta"],
            pags_t=bufs["paginas_por_req"],
            x_out=bufs["draft_x_sync"],
            mixed_out=bufs["draft_mixed_sync"],
        )
        _verificar_chamada_flash_hip(
            lib.mk_fn_selecionar_raiz_draft_batched(
                bufs["draft_x_sync"].data_ptr(),
                bufs["draft_mixed_sync"].data_ptr(),
                bufs["aceitos_por_req"].data_ptr(),
                bufs["draft_x_raiz"].data_ptr(),
                bufs["draft_mixed_d1"].data_ptr(),
                B,
                T_PASSO_MTP,
                stream,
            ),
            "mk_fn_selecionar_raiz_draft_batched",
        )
        self._lm_head_argmax_hipgraph_flash(
            bufs["draft_mixed_d1"],
            bufs["out_drafts_3"][0],
            B,
            bufs,
            stream,
            "d1",
        )

        # Cadeia d2 (`L = B, T = 1`, `pos = pos_draft_1`)
        self._executar_camada_draft_hipgraph_flash(
            bufs["draft_x_raiz"],
            bufs["out_drafts_3"][0],
            B,
            1,
            bufs,
            stream,
            eh_longo=eh_longo,
            pos_t=bufs["pos_draft_1"],
            mrope_t=bufs["mrope_delta"],
            pags_t=bufs["paginas_por_req"],
            x_out=bufs["draft_x_s2"],
            mixed_out=bufs["draft_mixed_d2"],
        )
        self._lm_head_argmax_hipgraph_flash(
            bufs["draft_mixed_d2"],
            bufs["out_drafts_3"][1],
            B,
            bufs,
            stream,
            "d2",
        )

        # Cadeia d3 (`L = B, T = 1`, `pos = pos_draft_2`)
        self._executar_camada_draft_hipgraph_flash(
            bufs["draft_x_s2"],
            bufs["out_drafts_3"][1],
            B,
            1,
            bufs,
            stream,
            eh_longo=eh_longo,
            pos_t=bufs["pos_draft_2"],
            mrope_t=bufs["mrope_delta"],
            pags_t=bufs["paginas_por_req"],
            x_out=bufs["draft_x_s3"],
            mixed_out=bufs["draft_mixed_d3"],
        )
        self._lm_head_argmax_hipgraph_flash(
            bufs["draft_mixed_d3"],
            bufs["out_drafts_3"][2],
            B,
            bufs,
            stream,
            "d3",
        )

    def _salvar_estados_recorrentes_slots(self, slots: list[int]) -> dict[str, Any]:
        """Faz backup temporário de `replayssm.ckpt`, `conv_state` e `ple_conv_state` dos slots antes de capturar grafo.

        @param slots Lista de índices físicos de slots ativos (`0..self._slots_estado-1`).
        @return Dicionário `{chave: {slot: clone_gpu}}` para restauração exata pós-captura.
        @llmdoc Usado apenas durante captura preguiçosa de HIP Graph (nunca no caminho quente de replay).
        """
        unicos = sorted(set(int(s) for s in slots))
        self._garantir_gdn_comitado_slots(unicos)
        bkp: dict[str, dict[int, Any]] = {}
        chaves = ["model.layers.1.ple.ple_conv_state"]
        for c in CAMADAS_GDN_QWEN38:
            chaves.append(f"model.layers.{c}.linear_attn.conv_state")
            chaves.append(f"model.layers.{c}.linear_attn.replayssm.ckpt")
        for ch in chaves:
            tensor = self.estados_gpu[ch]
            bkp[ch] = {s: tensor[s].clone() for s in unicos}
        bufs = getattr(self, "_hg_bufs", None)
        if isinstance(bufs, dict) and bufs.get("dev_gdn_replay_n") is not None and bufs.get("dev_gdn_buf_idx") is not None:
            bkp["__gdn_replay_meta__"] = {
                -1: (
                    bufs["dev_gdn_replay_n"].clone(),
                    bufs["dev_gdn_buf_idx"].clone(),
                    set(getattr(self, "_gdn_replay_sujo_slots", set())),
                )
            }
        if isinstance(bufs, dict) and bufs.get("presenca_bits_gpu") is not None:
            p_gpu = bufs["presenca_bits_gpu"]
            n_p_slots = int(p_gpu.shape[0])
            bkp["__presenca_bits_gpu__"] = {s: p_gpu[s].clone() for s in unicos if 0 <= s < n_p_slots}
        return bkp

    def _restaurar_estados_recorrentes_slots(self, bkp: dict[str, dict[int, Any]]) -> None:
        """Restaura `replayssm.ckpt`, `conv_state`, `ple_conv_state` e metadados de replay salvos por `_salvar_estados_recorrentes_slots`.

        @param bkp Dicionário retornado por `_salvar_estados_recorrentes_slots`.
        @return None
        @llmdoc Garante que warmup + captura nunca mutem o estado recorrente real de nenhuma requisição ativa.
        """
        for ch, por_slot in bkp.items():
            if ch == "__gdn_replay_meta__":
                bufs = getattr(self, "_hg_bufs", None)
                if isinstance(bufs, dict) and -1 in por_slot:
                    rep_n, rep_b, sujos_bkp = por_slot[-1]
                    if bufs.get("dev_gdn_replay_n") is not None:
                        bufs["dev_gdn_replay_n"].copy_(rep_n)
                    if bufs.get("dev_gdn_buf_idx") is not None:
                        bufs["dev_gdn_buf_idx"].copy_(rep_b)
                    self._gdn_replay_sujo_slots = set(sujos_bkp)
                continue
            if ch == "__presenca_bits_gpu__":
                bufs = getattr(self, "_hg_bufs", None)
                p_gpu = bufs.get("presenca_bits_gpu") if isinstance(bufs, dict) else None
                if p_gpu is not None:
                    for s_p, val_p in por_slot.items():
                        p_gpu[s_p].copy_(val_p)
                continue
            tensor = self.estados_gpu[ch]
            for s, val in por_slot.items():
                tensor[s].copy_(val)

    def _executar_target_hipgraph_flash(self, B: int, T: int, eh_longo: int) -> None:
        """Executa (capturando preguiçosamente se necessário) o HIP Graph target `(B, T, eh_longo)`.

        @param B Bucket de lote (`1, 2, 4` ou `8`).
        @param T Tokens por requisição (`4` ou `8`).
        @param eh_longo `0` denso ou `1` esparso Top-512.
        @return None
        @throws _FallbackHipGraphCaptura Se a captura falhar com `FLASH_HIPGRAPH_EXIGIR=0` e `persistente.hsaco` disponível.
        @throws RuntimeError Se a captura falhar com `FLASH_PULAR_N5_HIPGRAPH=1` (mantendo HIP Graph ativo para recuperação).
        @llmdoc Protege o estado recorrente vivo com backup/restore em `try/finally` durante warmup + captura;
                em falha de captura com `FLASH_HIPGRAPH_EXIGIR=0`, só desativa `_usar_hipgraph_flash` quando
                `persistente.hsaco` está carregado. No modo boot rápido (`_modo_pular_n5_hipgraph=True`), preserva
                `_usar_hipgraph_flash=True` e os grafos já capturados para permitir recuperação após OOM transitório (A5).
        """
        t = self.torch
        bufs = self._hg_bufs
        assert bufs is not None
        chave = (int(B), int(T), int(eh_longo))
        grafo = self._hg_grafos_target.get(chave)
        if grafo is None:
            slots_b = list(bufs["slots_ativos"][:B])
            bkp = self._salvar_estados_recorrentes_slots(slots_b)
            try:
                t.cuda.synchronize()
                st_cap = self._hg_stream
                taps_dest_cap = self._taps_dest_mtp3_se_ativo(B, T, bufs)
                with t.cuda.stream(st_cap):
                    if taps_dest_cap is not None:
                        self._corpo_target_hipgraph_flash(
                            B, T, eh_longo, bufs, int(st_cap.cuda_stream), taps_dflash2_dest=taps_dest_cap
                        )
                    else:
                        self._corpo_target_hipgraph_flash(B, T, eh_longo, bufs, int(st_cap.cuda_stream))
                st_cap.synchronize()
                self._restaurar_estados_recorrentes_slots(bkp)
                t.cuda.synchronize()
                grafo = t.cuda.CUDAGraph()
                with t.cuda.graph(grafo, stream=st_cap):
                    if taps_dest_cap is not None:
                        self._corpo_target_hipgraph_flash(
                            B, T, eh_longo, bufs, int(st_cap.cuda_stream), taps_dflash2_dest=taps_dest_cap
                        )
                    else:
                        self._corpo_target_hipgraph_flash(B, T, eh_longo, bufs, int(st_cap.cuda_stream))
                st_cap.synchronize()
            except Exception as exc:
                if bool(getattr(self, "_flash_hipgraph_exigir", False)):
                    raise
                if bool(getattr(self, "_modo_pular_n5_hipgraph", False)):
                    self._log(
                        f"[motor] AVISO: falha na captura target HIP Graph ({B}, {T}, {eh_longo}) "
                        f"com FLASH_PULAR_N5_HIPGRAPH=1 (mantendo HIP Graph ativo para recuperação): "
                        f"{type(exc).__name__}: {exc}"
                    )
                    raise RuntimeError(
                        f"Captura target HIP Graph ({B}, {T}, {eh_longo}) falhou e persistente.hsaco foi omitido "
                        f"no boot (FLASH_PULAR_N5_HIPGRAPH=1): {type(exc).__name__}: {exc}"
                    ) from exc
                self._desativar_hipgraph_flash(
                    f"falha na captura target ({B}, {T}, {eh_longo}): {type(exc).__name__}: {exc}"
                )
                raise _FallbackHipGraphCaptura(
                    f"Captura target HIP Graph ({B}, {T}, {eh_longo}) falhou; recuando para persistente.hsaco"
                ) from exc
            finally:
                try:
                    t.cuda.synchronize()
                finally:
                    self._restaurar_estados_recorrentes_slots(bkp)
                    t.cuda.synchronize()
            self._hg_grafos_target[chave] = grafo
        grafo.replay()
        self._registrar_gdn_replay_sujo(bufs["slots_ativos"][:B])

    def _garantir_grafo_draft_hipgraph_flash(self, B: int, T: int, eh_longo: int) -> Any:
        """Garante em cache o HIP Graph de commit/rollback + draft `(B, T, eh_longo)` sem executá-lo.

        @param B Bucket de lote (`1, 2, 4` ou `8`).
        @param T Tokens por requisição (`4` ou `8`).
        @param eh_longo `0` denso ou `1` esparso Top-512.
        @return Instância `CUDAGraph` pronta para `replay()`.
        @throws _FallbackHipGraphCaptura Se a captura falhar com `FLASH_HIPGRAPH_EXIGIR=0` e `persistente.hsaco` disponível.
        @throws RuntimeError Se a captura falhar com `FLASH_PULAR_N5_HIPGRAPH=1` (mantendo HIP Graph ativo para recuperação).
        @llmdoc Permite pré-capturar o grafo de draft ANTES do replay do target no passo 3, garantindo que
                qualquer falha de captura em runtime (A8) recue o passo inteiro para `persistente.hsaco`
                sem mutar estado e sem derrubar clientes ativos nem na primeira ocorrência. No modo boot
                rápido (`_modo_pular_n5_hipgraph=True`), preserva `_usar_hipgraph_flash=True` e os grafos
                já capturados para permitir recuperação após OOM transitório (A5).
        """
        t = self.torch
        bufs = self._hg_bufs
        assert bufs is not None
        chave = (int(B), int(T), int(eh_longo))
        grafo = self._hg_grafos_draft.get(chave)
        if grafo is None:
            slots_b = list(bufs["slots_ativos"][:B])
            bkp = self._salvar_estados_recorrentes_slots(slots_b)
            try:
                t.cuda.synchronize()
                st_cap = self._hg_stream
                with t.cuda.stream(st_cap):
                    self._corpo_draft_hipgraph_flash(B, T, eh_longo, bufs, int(st_cap.cuda_stream))
                st_cap.synchronize()
                self._restaurar_estados_recorrentes_slots(bkp)
                t.cuda.synchronize()
                grafo = t.cuda.CUDAGraph()
                with t.cuda.graph(grafo, stream=st_cap):
                    self._corpo_draft_hipgraph_flash(B, T, eh_longo, bufs, int(st_cap.cuda_stream))
                st_cap.synchronize()
            except Exception as exc:
                if bool(getattr(self, "_flash_hipgraph_exigir", False)):
                    raise
                if bool(getattr(self, "_modo_pular_n5_hipgraph", False)):
                    self._log(
                        f"[motor] AVISO: falha na captura draft HIP Graph ({B}, {T}, {eh_longo}) "
                        f"com FLASH_PULAR_N5_HIPGRAPH=1 (mantendo HIP Graph ativo para recuperação): "
                        f"{type(exc).__name__}: {exc}"
                    )
                    raise RuntimeError(
                        f"Captura draft HIP Graph ({B}, {T}, {eh_longo}) falhou e persistente.hsaco foi omitido "
                        f"no boot (FLASH_PULAR_N5_HIPGRAPH=1): {type(exc).__name__}: {exc}"
                    ) from exc
                self._desativar_hipgraph_flash(
                    f"falha na captura draft ({B}, {T}, {eh_longo}): {type(exc).__name__}: {exc}"
                )
                raise _FallbackHipGraphCaptura(
                    f"Captura draft HIP Graph ({B}, {T}, {eh_longo}) falhou; recuando para persistente.hsaco"
                ) from exc
            finally:
                try:
                    t.cuda.synchronize()
                finally:
                    self._restaurar_estados_recorrentes_slots(bkp)
                    t.cuda.synchronize()
            self._hg_grafos_draft[chave] = grafo
        return grafo

    def _executar_draft_hipgraph_flash(self, B: int, T: int, eh_longo: int) -> None:
        """Executa (capturando preguiçosamente se necessário) o HIP Graph de commit/rollback + draft `(B, T, eh_longo)`.

        @param B Bucket de lote (`1, 2, 4` ou `8`).
        @param T Tokens por requisição (`4` ou `8`).
        @param eh_longo `0` denso ou `1` esparso Top-512.
        @return None
        @throws _FallbackHipGraphCaptura Se a captura sob demanda falhar com `FLASH_HIPGRAPH_EXIGIR=0`.
        @llmdoc Reutiliza `_garantir_grafo_draft_hipgraph_flash` e dispara `grafo.replay()`. No passo de decode,
                os grafos de draft elegíveis são pré-garantidos antes do target para que eventual falha de captura
                recue limpo para `persistente.hsaco` no mesmo passo sem derrubar requisições ativas (A8).
        """
        grafo = self._garantir_grafo_draft_hipgraph_flash(B, T, eh_longo)
        grafo.replay()

    def _materializar_linha_x_hc_para_slot(self, estado: EstadoSlotMI300, row_ult: int) -> None:
        """Copia a linha `row_ult` de `_hg_bufs["x_hc"]` para `estado.h_alvo_ultimo` com validação de faixa.

        @param estado Slot destino que receberá o hidden HC `[1, 10240]`.
        @param row_ult Índice da linha válida em `_hg_bufs["x_hc"]` (`0 <= row_ult < MAX_L_DEC_FLASH`).
        @return None
        @throws RuntimeError Se `row_ult` estiver fora de `[0, MAX_L_DEC_FLASH)`.
        @llmdoc Centraliza a materialização de `h_alvo_ultimo` usada tanto em `_materializar_estado_b1_se_pendente`
                quanto nas faixas que encerram durante um passo do Mega-Grafo em lote (`B=2/4/8`).
        """
        row_c = int(row_ult)
        if not (0 <= row_c < MAX_L_DEC_FLASH):
            raise RuntimeError(
                f"Mega-Grafo lote pendente com row_ult inválido={row_c} (esperado 0..{MAX_L_DEC_FLASH - 1})"
            )
        bufs = getattr(self, "_hg_bufs", None)
        if bufs is None or "x_hc" not in bufs:
            return
        buf_h_slots = getattr(self, "_buf_h_alvo_por_slot", None)
        x_hc_buf = bufs["x_hc"]
        x_hc_linha = (
            bufs["views_x_hc_linhas"][row_c]
            if bufs.get("ref_x_hc") is x_hc_buf and "views_x_hc_linhas" in bufs
            else x_hc_buf[row_c : row_c + 1]
        )
        if buf_h_slots is not None:
            slot_i = int(estado.slot_id)
            views_h = getattr(self, "_views_h_alvo_por_slot", None)
            buf_slot = (
                views_h[slot_i]
                if views_h is not None and getattr(self, "_ref_buf_h_alvo_por_slot", None) is buf_h_slots
                else buf_h_slots[slot_i]
            )
            buf_slot.copy_(x_hc_linha, non_blocking=True)
            estado.h_alvo_ultimo = buf_slot
        else:
            estado.h_alvo_ultimo = x_hc_linha.detach().clone()

    def _materializar_estado_b1_se_pendente(
        self,
        estado: EstadoSlotMI300 | None = None,
        *,
        descartar: bool = False,
    ) -> bool:
        """Materializa sob demanda `h_alvo_ultimo` adiado pelo último Mega-Grafo único (`B=1` ou lote `B=2/4/8`).

        @param estado Quando informado, materializa apenas se a pendência pertencer a este `estado`;
                      quando `None`, materializa qualquer pendência ativa (`B=1` e lote) antes de sobrescrever `_hg_bufs["x_hc"]`.
        @param descartar Se `True` (ex.: reset com `salvar_em_ram=False`, cancelamento ou falha), descarta sem cópia GPU.
        @return `True` se havia ao menos uma pendência que foi materializada ou descartada; `False` caso contrário.
        @throws RuntimeError Se `aceitos` (`B=1`) ou `row_ult` (lote) registrado na pendência estiver fora dos limites válidos.
        @llmdoc Elimina a cópia D2D de `h_alvo_ultimo` durante sequências contínuas de Mega-Grafo (`B=1` e `B=2/4/8`),
                preservando consistência total antes de prefill, chunk prefill, reset, fallback, snapshot Tier 2 RAM
                ou troca de batch (`B` / `T = 8`).
        """
        houve = False

        pend = getattr(self, "_estado_megagrafo_b1_pendente", None)
        if pend is not None:
            st_pend, aceitos_pend = pend
            if estado is None or st_pend is estado or int(st_pend.slot_id) == int(estado.slot_id):
                self._estado_megagrafo_b1_pendente = None
                houve = True
                if not descartar:
                    aceitos_c = int(aceitos_pend)
                    if not (1 <= aceitos_c <= T_PASSO_MTP):
                        raise RuntimeError(
                            f"Mega-Grafo B=1 pendente com aceitos inválido={aceitos_c} (esperado 1..{T_PASSO_MTP})"
                        )
                    self._materializar_linha_x_hc_para_slot(st_pend, aceitos_c - 1)

        pends_lote = getattr(self, "_estados_megagrafo_lote_pendentes", None)
        if pends_lote:
            restantes: list[tuple[EstadoSlotMI300, int]] = []
            alvos_lote: list[tuple[EstadoSlotMI300, int]] = []
            for st_p, row_p in pends_lote:
                if estado is None or st_p is estado or int(st_p.slot_id) == int(estado.slot_id):
                    alvos_lote.append((st_p, int(row_p)))
                else:
                    restantes.append((st_p, int(row_p)))
            if alvos_lote:
                self._estados_megagrafo_lote_pendentes = restantes
                houve = True
                if not descartar:
                    for st_p, row_p in alvos_lote:
                        self._materializar_linha_x_hc_para_slot(st_p, row_p)
        return houve

    def _corpo_megagrafo_b1_hipgraph_flash(
        self,
        eh_longo_target: int,
        eh_longo_draft: int,
        bufs: dict[str, Any],
        stream: int,
    ) -> None:
        """Corpo completo do Mega-Grafo único `B = 1` Greedy `T = 4` MTP3 (100% GPU, 1 único D2H de 32 B).

        @param eh_longo_target `0` denso (`<= 2048`) ou `1` esparso Top-512 (`> 2048`) no target `L=4`.
        @param eh_longo_draft `0` denso ou `1` esparso Top-512 na camada draft MTP3 (`sync + d1/d2/d3`).
        @param bufs Dicionário `_hg_bufs`.
        @param stream Endereço `hipStream_t`.
        @return None
        @throws RuntimeError Se qualquer kernel HIP do pipeline retornar código diferente de `0`.
        @llmdoc Encadeia num único HIP Graph: `_corpo_target_hipgraph_flash(1, 4, eh_longo_target)` ->
                `mk_fn_verificar_greedy_preparar_draft_b1` -> `_corpo_draft_hipgraph_flash(1, 4, eh_longo_draft)` ->
                `mk_fn_empacotar_saida_megagrafo_b1`, eliminando o sync D2H intermediário, o 2º H2D e o gap inter-grafo.
                Nota numérica: o caminho MoE `sn40_sk5`/`down_scatter_n64_f32` (`FLASH_MOE_SN40_SK5=1`) tem ordem de
                redução FP32 Split-K=5 distinta de `sk8`/`sk4`/`sk2`; na fronteira `2048` (`eh_longo_draft_min !=
                eh_longo_draft_max`), o motor recua limpo para os 2 grafos garantindo o mesmo regime de draft em
                100% das posições entre `FLASH_MEGAGRAFO_B1=0` e `1`. Validação de divergência depende de A/B real
                em silício na MI300X.
        """
        lib = self._lib_flash_decode
        taps_dest = self._taps_dest_mtp3_se_ativo(1, T_PASSO_MTP, bufs)
        if taps_dest is not None:
            self._corpo_target_hipgraph_flash(
                1, T_PASSO_MTP, eh_longo_target, bufs, stream, taps_dflash2_dest=taps_dest
            )
        else:
            self._corpo_target_hipgraph_flash(1, T_PASSO_MTP, eh_longo_target, bufs, stream)
        _verificar_chamada_flash_hip(
            lib.mk_fn_verificar_greedy_preparar_draft_b1(
                bufs["alvos_target"].data_ptr(),
                bufs["ids_target"].data_ptr(),
                bufs["pos_por_req"].data_ptr(),
                bufs["aceitos_por_req"].data_ptr(),
                bufs["ids_draft_sync"].data_ptr(),
                bufs["pos_draft_1"].data_ptr(),
                bufs["pos_draft_2"].data_ptr(),
                int(self.contexto_max),
                stream,
            ),
            "mk_fn_verificar_greedy_preparar_draft_b1",
        )
        self._corpo_draft_hipgraph_flash(1, T_PASSO_MTP, eh_longo_draft, bufs, stream)
        out_drafts = bufs["out_drafts_3"]
        stride_drafts = int(out_drafts.stride(0)) if hasattr(out_drafts, "stride") else int(out_drafts.shape[1])
        _verificar_chamada_flash_hip(
            lib.mk_fn_empacotar_saida_megagrafo_b1(
                bufs["alvos_target"].data_ptr(),
                bufs["aceitos_por_req"].data_ptr(),
                out_drafts.data_ptr(),
                bufs["saida_megagrafo_b1"].data_ptr(),
                stride_drafts,
                stream,
            ),
            "mk_fn_empacotar_saida_megagrafo_b1",
        )

    def _executar_megagrafo_b1_hipgraph_flash(self, eh_longo_target: int, eh_longo_draft: int) -> bool:
        """Executa (capturando preguiçosamente com backup/restore se necessário) o Mega-Grafo único `B = 1`.

        @param eh_longo_target `0` denso ou `1` esparso Top-512 para o target `L=4`.
        @param eh_longo_draft `0` denso ou `1` esparso Top-512 para o draft MTP3.
        @return `True` se o Mega-Grafo executou via replay; `False` se desabilitado ou se a captura deste regime
                falhou com `FLASH_HIPGRAPH_EXIGIR=0` (chamador recua limpo para os 2 grafos `target + draft`).
        @throws Exception Se a captura falhar com `FLASH_HIPGRAPH_EXIGIR=1` (fail-loud).
        @llmdoc Rastreia falhas de captura isoladamente por regime `(eh_longo_target, eh_longo_draft)` em
                `_megagrafo_b1_regimes_falhos`, sem derrubar o motor nem desativar os demais regimes ou o caminho
                de 2 grafos quando `FLASH_HIPGRAPH_EXIGIR=0`.
        """
        t = self.torch
        bufs = self._hg_bufs
        if bufs is None or not (
            bool(getattr(self, "_usar_hipgraph_flash", False))
            and bool(getattr(self, "_flash_megagrafo_b1", False))
        ):
            return False
        chave = (int(eh_longo_target), int(eh_longo_draft))
        grafos = getattr(self, "_hg_grafos_megagrafo_b1", None)
        if grafos is None:
            grafos = {}
            self._hg_grafos_megagrafo_b1 = grafos
        grafo = grafos.get(chave)
        if grafo is not None:
            grafo.replay()
            self._registrar_gdn_replay_sujo(bufs["slots_ativos"][:1])
            return True

        regimes_falhos = getattr(self, "_megagrafo_b1_regimes_falhos", None)
        if regimes_falhos is not None and chave in regimes_falhos:
            return False

        # Materializa eventual pendência antes do warmup/captura para que a captura nunca sobrescreva `x_hc` vivo.
        self._materializar_estado_b1_se_pendente()

        slots_b = [int(bufs["slots_ativos"][0])]
        bkp = self._salvar_estados_recorrentes_slots(slots_b)
        try:
            t.cuda.synchronize()
            st_cap = self._hg_stream
            with t.cuda.stream(st_cap):
                self._corpo_megagrafo_b1_hipgraph_flash(chave[0], chave[1], bufs, int(st_cap.cuda_stream))
            st_cap.synchronize()
            self._restaurar_estados_recorrentes_slots(bkp)
            t.cuda.synchronize()
            grafo = t.cuda.CUDAGraph()
            with t.cuda.graph(grafo, stream=st_cap):
                self._corpo_megagrafo_b1_hipgraph_flash(chave[0], chave[1], bufs, int(st_cap.cuda_stream))
            st_cap.synchronize()
        except Exception as exc:
            if bool(getattr(self, "_flash_hipgraph_exigir", False)):
                raise
            if regimes_falhos is None:
                regimes_falhos = set()
                self._megagrafo_b1_regimes_falhos = regimes_falhos
            regimes_falhos.add(chave)
            log_fn = getattr(self, "_log", None)
            if log_fn is not None:
                log_fn(
                    f"[motor] AVISO: captura Mega-Grafo B=1 regime={chave} falhou "
                    f"({type(exc).__name__}: {exc}); desabilitando apenas regime={chave} e recuando para 2 grafos."
                )
            return False
        finally:
            try:
                t.cuda.synchronize()
            finally:
                self._restaurar_estados_recorrentes_slots(bkp)
                t.cuda.synchronize()

        grafos[chave] = grafo
        log_fn = getattr(self, "_log", None)
        if log_fn is not None:
            log_fn(
                f"[motor] Mega-Grafo único B=1 Greedy T=4 MTP3 capturado "
                f"(regime={chave}; total={len(grafos)})."
            )
        grafo.replay()
        self._registrar_gdn_replay_sujo(bufs["slots_ativos"][:1])
        return True

    def _corpo_megagrafo_b1_temp_hipgraph_flash(
        self,
        eh_longo_target: int,
        eh_longo_draft: int,
        bufs: dict[str, Any],
        stream: int,
    ) -> None:
        """Corpo completo do Mega-Grafo único `B = 1` `temperatura > 0` `T = 4` MTP3 (Leviathan `δ = 0` 100% GPU).

        @param eh_longo_target `0` denso (`<= 2048`) ou `1` esparso Top-512 (`> 2048`) no target `L=4`.
        @param eh_longo_draft `0` denso ou `1` esparso Top-512 na camada draft MTP3 (`sync + d1/d2/d3`).
        @param bufs Dicionário `_hg_bufs`.
        @param stream Endereço `hipStream_t`.
        @return None
        @throws RuntimeError Se qualquer kernel HIP do pipeline retornar código diferente de `0`.
        @llmdoc Salto v18 (ABI v6): encadeia num único HIP Graph `_corpo_target_hipgraph_flash(1, 4, ..., com_argmax=False)`
                -> `mk_fn_lm_head_logits_bf16` (1 única passagem BF16 NT em `w_lm`, eliminando `poda2 + F.linear`
                duplicados) -> `mk_fn_amostrar_leviathan_preparar_draft_b1` (histograma exato 16-bit BF16 + filtros
                `top_k`/`min_p`/`top_p` + verificação especulativa Leviathan `δ = 0` + preparação do draft em GPU)
                -> `_corpo_draft_hipgraph_flash(1, 4, eh_longo_draft)` -> `mk_fn_empacotar_saida_megagrafo_b1` (32 B).
                Permite 1 único D2H de 32 B e overlap Host-GPU idêntico ao Mega-Grafo greedy.
        """
        lib = self._lib_flash_decode
        pesos = self.pesos_gpu
        taps_dest = self._taps_dest_mtp3_se_ativo(1, T_PASSO_MTP, bufs)
        if taps_dest is not None:
            self._corpo_target_hipgraph_flash(
                1, T_PASSO_MTP, eh_longo_target, bufs, stream, com_argmax=False, taps_dflash2_dest=taps_dest
            )
        else:
            self._corpo_target_hipgraph_flash(1, T_PASSO_MTP, eh_longo_target, bufs, stream, com_argmax=False)
        tem_pp_hip = self._tem_presence_penalty_hip_flash()
        if self._tem_poda2_topk_hip_flash(bufs, T_PASSO_MTP):
            _verificar_chamada_flash_hip(
                lib.mk_fn_lm_head_poda2_topk_logits_bf16(
                    bufs["mixed_final"].data_ptr(),
                    pesos["lm_head.poda.q8"].data_ptr(),
                    pesos["lm_head.poda.escala"].data_ptr(),
                    pesos["lm_head.poda.cota"].data_ptr(),
                    pesos["lm_head.weight"].data_ptr(),
                    bufs["lm_poda_tile_sup"].data_ptr(),
                    bufs["lm_poda_wave_lmax"].data_ptr(),
                    bufs["lm_poda_cand_tiles"].data_ptr(),
                    bufs["lm_poda_cand_cnt"].data_ptr(),
                    bufs["lm_logits_bf16"].data_ptr(),
                    bufs["lm_max_vals"].data_ptr(),
                    bufs["slot_ids_lote"].data_ptr() if "slot_ids_lote" in bufs else None,
                    bufs["params_amostragem_b1"].data_ptr(),
                    None,
                    None,
                    None,
                    bufs["presenca_bits_gpu"].data_ptr() if tem_pp_hip else None,
                    bufs["ids_target"].data_ptr() if tem_pp_hip else None,
                    T_PASSO_MTP,
                    1,
                    bufs["pp_lote_f32"].data_ptr() if tem_pp_hip else None,
                    1,
                    T_PASSO_MTP,
                    int(self.vagas),
                    VOCAB_QWEN38,
                    stream,
                ),
                "mk_fn_lm_head_poda2_topk_logits_bf16(B=1)",
            )
        else:
            _verificar_chamada_flash_hip(
                lib.mk_fn_lm_head_logits_bf16(
                    bufs["mixed_final"].data_ptr(),
                    pesos["lm_head.weight"].data_ptr(),
                    bufs["lm_logits_bf16"].data_ptr(),
                    bufs["lm_max_vals"].data_ptr(),
                    T_PASSO_MTP,
                    VOCAB_QWEN38,
                    stream,
                ),
                "mk_fn_lm_head_logits_bf16",
            )
            if tem_pp_hip:
                _verificar_chamada_flash_hip(
                    lib.mk_fn_aplicar_presence_penalty_lote_bf16(
                        bufs["lm_logits_bf16"].data_ptr(),
                        bufs["lm_max_vals"].data_ptr(),
                        bufs["presenca_bits_gpu"].data_ptr(),
                        bufs["ids_target"].data_ptr(),
                        bufs["slot_ids_lote"].data_ptr(),
                        bufs["pp_lote_f32"].data_ptr(),
                        1,
                        T_PASSO_MTP,
                        int(self.vagas),
                        VOCAB_QWEN38,
                        stream,
                    ),
                    "mk_fn_aplicar_presence_penalty_lote_bf16(B=1)",
                )
        _verificar_chamada_flash_hip(
            lib.mk_fn_amostrar_leviathan_preparar_draft_b1(
                bufs["lm_logits_bf16"].data_ptr(),
                bufs["lm_max_vals"].data_ptr(),
                bufs["lm_hist_bf16"].data_ptr(),
                bufs["ids_target"].data_ptr(),
                bufs["pos_por_req"].data_ptr(),
                bufs["params_amostragem_b1"].data_ptr(),
                bufs["leviathan_scratch_b1"].data_ptr(),
                bufs["alvos_target"].data_ptr(),
                bufs["aceitos_por_req"].data_ptr(),
                bufs["ids_draft_sync"].data_ptr(),
                bufs["pos_draft_1"].data_ptr(),
                bufs["pos_draft_2"].data_ptr(),
                VOCAB_QWEN38,
                int(self.contexto_max),
                stream,
            ),
            "mk_fn_amostrar_leviathan_preparar_draft_b1",
        )
        if self._tem_presence_penalty_hip_flash():
            _verificar_chamada_flash_hip(
                lib.mk_fn_marcar_presenca_aceitos_lote(
                    bufs["alvos_target"].data_ptr(),
                    bufs["aceitos_por_req"].data_ptr(),
                    bufs["slot_ids_lote"].data_ptr(),
                    bufs["presenca_bits_gpu"].data_ptr(),
                    1,
                    T_PASSO_MTP,
                    T_PASSO_MTP,
                    int(self.vagas),
                    VOCAB_QWEN38,
                    stream,
                ),
                "mk_fn_marcar_presenca_aceitos_lote(B=1)",
            )
        self._corpo_draft_hipgraph_flash(1, T_PASSO_MTP, eh_longo_draft, bufs, stream)
        out_drafts = bufs["out_drafts_3"]
        stride_drafts = int(out_drafts.stride(0)) if hasattr(out_drafts, "stride") else int(out_drafts.shape[1])
        _verificar_chamada_flash_hip(
            lib.mk_fn_empacotar_saida_megagrafo_b1(
                bufs["alvos_target"].data_ptr(),
                bufs["aceitos_por_req"].data_ptr(),
                out_drafts.data_ptr(),
                bufs["saida_megagrafo_b1"].data_ptr(),
                stride_drafts,
                stream,
            ),
            "mk_fn_empacotar_saida_megagrafo_b1(temp)",
        )

    def _executar_megagrafo_b1_temp_hipgraph_flash(self, eh_longo_target: int, eh_longo_draft: int) -> bool:
        """Executa (capturando preguiçosamente com backup/restore se necessário) o Mega-Grafo único `B = 1` `temp > 0`.

        @param eh_longo_target `0` denso ou `1` esparso Top-512 para o target `L=4`.
        @param eh_longo_draft `0` denso ou `1` esparso Top-512 para o draft MTP3.
        @return `True` se o Mega-Grafo `temp > 0` executou via replay; `False` se desabilitado ou se a captura deste
                regime falhou com `FLASH_HIPGRAPH_EXIGIR=0` (chamador recua limpo para os 2 grafos `target + draft`).
        @throws Exception Se a captura falhar com `FLASH_HIPGRAPH_EXIGIR=1` (fail-loud).
        @llmdoc Invariante a `temperatura`, `top_p`, `top_k`, `min_p` e semente RNG (lidos do buffer GPU
                `params_amostragem_b1` atualizado via H2D). Rastreia falhas isoladamente por regime em
                `_megagrafo_b1_temp_regimes_falhos`.
        """
        t = self.torch
        bufs = self._hg_bufs
        if bufs is None or not (
            bool(getattr(self, "_usar_hipgraph_flash", False))
            and bool(getattr(self, "_flash_megagrafo_b1", False))
            and bool(getattr(self, "_flash_megagrafo_b1_temp", False))
        ):
            return False
        chave = (int(eh_longo_target), int(eh_longo_draft))
        grafos = getattr(self, "_hg_grafos_megagrafo_b1_temp", None)
        if grafos is None:
            grafos = {}
            self._hg_grafos_megagrafo_b1_temp = grafos
        grafo = grafos.get(chave)
        if grafo is not None:
            grafo.replay()
            self._registrar_gdn_replay_sujo(bufs["slots_ativos"][:1])
            return True

        regimes_falhos = getattr(self, "_megagrafo_b1_temp_regimes_falhos", None)
        if regimes_falhos is not None and chave in regimes_falhos:
            return False

        self._materializar_estado_b1_se_pendente()

        slots_b = [int(bufs["slots_ativos"][0])]
        bkp = self._salvar_estados_recorrentes_slots(slots_b)
        try:
            t.cuda.synchronize()
            st_cap = self._hg_stream
            with t.cuda.stream(st_cap):
                self._corpo_megagrafo_b1_temp_hipgraph_flash(chave[0], chave[1], bufs, int(st_cap.cuda_stream))
            st_cap.synchronize()
            self._restaurar_estados_recorrentes_slots(bkp)
            t.cuda.synchronize()
            grafo = t.cuda.CUDAGraph()
            with t.cuda.graph(grafo, stream=st_cap):
                self._corpo_megagrafo_b1_temp_hipgraph_flash(chave[0], chave[1], bufs, int(st_cap.cuda_stream))
            st_cap.synchronize()
        except Exception as exc:
            if bool(getattr(self, "_flash_hipgraph_exigir", False)):
                raise
            if regimes_falhos is None:
                regimes_falhos = set()
                self._megagrafo_b1_temp_regimes_falhos = regimes_falhos
            regimes_falhos.add(chave)
            log_fn = getattr(self, "_log", None)
            if log_fn is not None:
                log_fn(
                    f"[motor] AVISO: captura Mega-Grafo B=1 temp>0 regime={chave} falhou "
                    f"({type(exc).__name__}: {exc}); desabilitando apenas regime={chave} e recuando para 2 grafos."
                )
            return False
        finally:
            try:
                t.cuda.synchronize()
            finally:
                self._restaurar_estados_recorrentes_slots(bkp)
                t.cuda.synchronize()

        grafos[chave] = grafo
        log_fn = getattr(self, "_log", None)
        if log_fn is not None:
            log_fn(
                f"[motor] Mega-Grafo único B=1 temp>0 Leviathan δ=0 T=4 MTP3 capturado "
                f"(regime={chave}; total={len(grafos)})."
            )
        grafo.replay()
        self._registrar_gdn_replay_sujo(bufs["slots_ativos"][:1])
        return True

    def _corpo_megagrafo_lote_hipgraph_flash(
        self,
        B: int,
        eh_longo_target: int,
        eh_longo_draft: int,
        bufs: dict[str, Any],
        stream: int,
    ) -> None:
        """Corpo completo do Mega-Grafo único Greedy Batched `B in (2, 4, 8)` `T = 4` MTP3 (100% GPU, 1 D2H <= 256 B).

        @param B Tamanho do bucket (`2, 4` ou `8`).
        @param eh_longo_target `0` denso (`<= 2048`) ou `1` esparso Top-512 (`> 2048`) no target `L = B * 4`.
        @param eh_longo_draft `0` denso ou `1` esparso Top-512 na camada draft MTP3 (`sync + d1/d2/d3`).
        @param bufs Dicionário `_hg_bufs`.
        @param stream Endereço `hipStream_t`.
        @return None
        @throws RuntimeError Se qualquer kernel HIP do pipeline retornar código diferente de `0`.
        @llmdoc Salto v11 (ABI v4): encadeia num único HIP Graph `_corpo_target_hipgraph_flash(B, 4, eh_longo_target)`
                -> `mk_fn_verificar_greedy_preparar_draft_batched` -> `_corpo_draft_hipgraph_flash(B, 4, eh_longo_draft)`
                -> `mk_fn_empacotar_saida_megagrafo_batched`, eliminando 100% do sync intermediário e do gap host de
                ~1,0 ms/passo entre Target e Draft em `B=4/8`. Validação A/B depende de medição real na MI300X.
        """
        lib = self._lib_flash_decode
        taps_dest = self._taps_dest_mtp3_se_ativo(B, T_PASSO_MTP, bufs)
        if taps_dest is not None:
            self._corpo_target_hipgraph_flash(
                B, T_PASSO_MTP, eh_longo_target, bufs, stream, taps_dflash2_dest=taps_dest
            )
        else:
            self._corpo_target_hipgraph_flash(B, T_PASSO_MTP, eh_longo_target, bufs, stream)
        _verificar_chamada_flash_hip(
            lib.mk_fn_verificar_greedy_preparar_draft_batched(
                bufs["alvos_target"].data_ptr(),
                bufs["ids_target"].data_ptr(),
                bufs["pos_por_req"].data_ptr(),
                bufs["aceitos_por_req"].data_ptr(),
                bufs["ids_draft_sync"].data_ptr(),
                bufs["pos_draft_1"].data_ptr(),
                bufs["pos_draft_2"].data_ptr(),
                int(B),
                int(self.contexto_max),
                stream,
            ),
            "mk_fn_verificar_greedy_preparar_draft_batched",
        )
        self._corpo_draft_hipgraph_flash(B, T_PASSO_MTP, eh_longo_draft, bufs, stream)
        out_drafts = bufs["out_drafts_3"]
        stride_drafts = int(out_drafts.stride(0)) if hasattr(out_drafts, "stride") else int(out_drafts.shape[1])
        _verificar_chamada_flash_hip(
            lib.mk_fn_empacotar_saida_megagrafo_batched(
                bufs["alvos_target"].data_ptr(),
                bufs["aceitos_por_req"].data_ptr(),
                out_drafts.data_ptr(),
                bufs["saida_megagrafo_lote"].data_ptr(),
                int(B),
                stride_drafts,
                stream,
            ),
            "mk_fn_empacotar_saida_megagrafo_batched",
        )

    def _executar_megagrafo_lote_hipgraph_flash(
        self,
        B: int,
        eh_longo_target: int,
        eh_longo_draft: int,
    ) -> bool:
        """Executa (capturando preguiçosamente com backup/restore se necessário) o Mega-Grafo Batched `B in (2, 4, 8)`.

        @param B Tamanho do bucket (`2, 4` ou `8`).
        @param eh_longo_target `0` denso ou `1` esparso Top-512 para o target `L = B * 4`.
        @param eh_longo_draft `0` denso ou `1` esparso Top-512 para o draft MTP3.
        @return `True` se executou via replay; `False` se desabilitado ou se a captura deste regime falhou com
                `FLASH_HIPGRAPH_EXIGIR=0` (chamador recua limpo para os 2 grafos `target + draft`).
        @throws Exception Se a captura falhar com `FLASH_HIPGRAPH_EXIGIR=1` (fail-loud).
        @llmdoc Salto v11 (ABI v4): isola falhas de captura por regime `(B, eh_longo_target, eh_longo_draft)` em
                `_megagrafo_lote_regimes_falhos`, sem derrubar o motor nem desativar os demais regimes ou 2 grafos.
        """
        t = self.torch
        bufs = self._hg_bufs
        if bufs is None or not (
            bool(getattr(self, "_usar_hipgraph_flash", False))
            and bool(getattr(self, "_flash_megagrafo_lote", False))
        ):
            return False
        chave = (int(B), int(eh_longo_target), int(eh_longo_draft))
        grafos = getattr(self, "_hg_grafos_megagrafo_lote", None)
        if grafos is None:
            grafos = {}
            self._hg_grafos_megagrafo_lote = grafos
        grafo = grafos.get(chave)
        if grafo is not None:
            grafo.replay()
            self._registrar_gdn_replay_sujo(bufs["slots_ativos"][:B])
            return True

        regimes_falhos = getattr(self, "_megagrafo_lote_regimes_falhos", None)
        if regimes_falhos is not None and chave in regimes_falhos:
            return False

        # Materializa todas as pendências antes do warmup/captura para nunca sobrescrever `x_hc` vivo.
        self._materializar_estado_b1_se_pendente()

        slots_b = [int(s) for s in bufs["slots_ativos"][:B]]
        bkp = self._salvar_estados_recorrentes_slots(slots_b)
        try:
            t.cuda.synchronize()
            st_cap = self._hg_stream
            with t.cuda.stream(st_cap):
                self._corpo_megagrafo_lote_hipgraph_flash(chave[0], chave[1], chave[2], bufs, int(st_cap.cuda_stream))
            st_cap.synchronize()
            self._restaurar_estados_recorrentes_slots(bkp)
            t.cuda.synchronize()
            grafo = t.cuda.CUDAGraph()
            with t.cuda.graph(grafo, stream=st_cap):
                self._corpo_megagrafo_lote_hipgraph_flash(chave[0], chave[1], chave[2], bufs, int(st_cap.cuda_stream))
            st_cap.synchronize()
        except Exception as exc:
            if bool(getattr(self, "_flash_hipgraph_exigir", False)):
                raise
            if regimes_falhos is None:
                regimes_falhos = set()
                self._megagrafo_lote_regimes_falhos = regimes_falhos
            regimes_falhos.add(chave)
            log_fn = getattr(self, "_log", None)
            if log_fn is not None:
                log_fn(
                    f"[motor] AVISO: captura Mega-Grafo lote regime={chave} falhou "
                    f"({type(exc).__name__}: {exc}); desabilitando apenas regime={chave} e recuando para 2 grafos."
                )
            return False
        finally:
            try:
                t.cuda.synchronize()
            finally:
                self._restaurar_estados_recorrentes_slots(bkp)
                t.cuda.synchronize()

        grafos[chave] = grafo
        log_fn = getattr(self, "_log", None)
        if log_fn is not None:
            log_fn(
                f"[motor] Mega-Grafo único Batched B={B} Greedy T=4 MTP3 capturado "
                f"(regime={chave}; total={len(grafos)})."
            )
        grafo.replay()
        self._registrar_gdn_replay_sujo(bufs["slots_ativos"][:B])
        return True

    def _corpo_megagrafo_lote_temp_hipgraph_flash(
        self,
        B: int,
        eh_longo_target: int,
        eh_longo_draft: int,
        bufs: dict[str, Any],
        stream: int,
    ) -> None:
        """Corpo completo do Mega-Grafo único de Lote `B in 2..8` em `temperatura > 0` / Lote Misto (`T = 4` MTP3).

        @param B Tamanho do bucket (`2 <= B <= 8`, inclusive intermediários `3, 5, 6, 7`).
        @param eh_longo_target `0` denso (`<= 2048`) ou `1` esparso Top-512 (`> 2048`) no target `L = B * 4`.
        @param eh_longo_draft `0` denso ou `1` esparso Top-512 na camada draft MTP3 (`sync + d1/d2/d3`).
        @param bufs Dicionário `_hg_bufs`.
        @param stream Endereço `hipStream_t`.
        @return None
        @throws RuntimeError Se qualquer kernel HIP do pipeline retornar código diferente de `0`.
        @llmdoc Frente F1-Flash (ABI v6): encadeia num único HIP Graph `_corpo_target_hipgraph_flash(B, 4, ..., com_argmax=False)`
                -> `mk_fn_lm_head_logits_bf16(L = 4*B)` (1 única leitura de `lm_head.weight` BF16 NT!)
                -> `mk_fn_amostrar_leviathan_preparar_draft_lote` (Leviathan `δ = 0` por vaga + vagas greedy + dummies
                + fail-loud D-R32-1 em `NaN`/`+Inf`) -> `_corpo_draft_hipgraph_flash(B, 4, eh_longo_draft)`
                -> `mk_fn_empacotar_saida_megagrafo_batched` (`<= 256 B`, 1 único D2H + overlap Host-GPU).
        """
        lib = self._lib_flash_decode
        pesos = self.pesos_gpu
        L = int(B) * T_PASSO_MTP
        taps_dest = self._taps_dest_mtp3_se_ativo(B, T_PASSO_MTP, bufs)
        if taps_dest is not None:
            self._corpo_target_hipgraph_flash(
                B, T_PASSO_MTP, eh_longo_target, bufs, stream, com_argmax=False, taps_dflash2_dest=taps_dest
            )
        else:
            self._corpo_target_hipgraph_flash(B, T_PASSO_MTP, eh_longo_target, bufs, stream, com_argmax=False)
        tem_pp_hip = self._tem_presence_penalty_hip_flash()
        if self._tem_poda2_topk_hip_flash(bufs, B * T_PASSO_MTP):
            _verificar_chamada_flash_hip(
                lib.mk_fn_lm_head_poda2_topk_logits_bf16(
                    bufs["mixed_final"].data_ptr(),
                    pesos["lm_head.poda.q8"].data_ptr(),
                    pesos["lm_head.poda.escala"].data_ptr(),
                    pesos["lm_head.poda.cota"].data_ptr(),
                    pesos["lm_head.weight"].data_ptr(),
                    bufs["lm_poda_tile_sup"].data_ptr(),
                    bufs["lm_poda_wave_lmax"].data_ptr(),
                    bufs["lm_poda_cand_tiles"].data_ptr(),
                    bufs["lm_poda_cand_cnt"].data_ptr(),
                    bufs["lm_logits_bf16"].data_ptr(),
                    bufs["lm_max_vals"].data_ptr(),
                    bufs["slot_ids_lote"].data_ptr(),
                    bufs["params_amostragem_lote"].data_ptr(),
                    bufs["flags_vaga_lote"].data_ptr(),
                    None,
                    None,
                    bufs["presenca_bits_gpu"].data_ptr() if tem_pp_hip else None,
                    bufs["ids_target"].data_ptr() if tem_pp_hip else None,
                    T_PASSO_MTP,
                    1,
                    bufs["pp_lote_f32"].data_ptr() if tem_pp_hip else None,
                    int(B),
                    T_PASSO_MTP,
                    int(self.vagas),
                    VOCAB_QWEN38,
                    stream,
                ),
                f"mk_fn_lm_head_poda2_topk_logits_bf16(B={B})",
            )
        else:
            _verificar_chamada_flash_hip(
                lib.mk_fn_lm_head_logits_bf16(
                    bufs["mixed_final"].data_ptr(),
                    pesos["lm_head.weight"].data_ptr(),
                    bufs["lm_logits_bf16"].data_ptr(),
                    bufs["lm_max_vals"].data_ptr(),
                    L,
                    VOCAB_QWEN38,
                    stream,
                ),
                f"mk_fn_lm_head_logits_bf16(B={B})",
            )
            if tem_pp_hip:
                _verificar_chamada_flash_hip(
                    lib.mk_fn_aplicar_presence_penalty_lote_bf16(
                        bufs["lm_logits_bf16"].data_ptr(),
                        bufs["lm_max_vals"].data_ptr(),
                        bufs["presenca_bits_gpu"].data_ptr(),
                        bufs["ids_target"].data_ptr(),
                        bufs["slot_ids_lote"].data_ptr(),
                        bufs["pp_lote_f32"].data_ptr(),
                        int(B),
                        T_PASSO_MTP,
                        int(self.vagas),
                        VOCAB_QWEN38,
                        stream,
                    ),
                    f"mk_fn_aplicar_presence_penalty_lote_bf16(B={B})",
                )
        _verificar_chamada_flash_hip(
            lib.mk_fn_amostrar_leviathan_preparar_draft_lote(
                bufs["lm_logits_bf16"].data_ptr(),
                bufs["lm_max_vals"].data_ptr(),
                bufs["lm_hist_bf16"].data_ptr(),
                bufs["ids_target"].data_ptr(),
                bufs["pos_por_req"].data_ptr(),
                bufs["params_amostragem_lote"].data_ptr(),
                bufs["flags_vaga_lote"].data_ptr(),
                bufs["leviathan_scratch_lote"].data_ptr(),
                bufs["alvos_target"].data_ptr(),
                bufs["aceitos_por_req"].data_ptr(),
                bufs["ids_draft_sync"].data_ptr(),
                bufs["pos_draft_1"].data_ptr(),
                bufs["pos_draft_2"].data_ptr(),
                int(B),
                VOCAB_QWEN38,
                int(self.contexto_max),
                stream,
            ),
            f"mk_fn_amostrar_leviathan_preparar_draft_lote(B={B})",
        )
        if self._tem_presence_penalty_hip_flash():
            _verificar_chamada_flash_hip(
                lib.mk_fn_marcar_presenca_aceitos_lote(
                    bufs["alvos_target"].data_ptr(),
                    bufs["aceitos_por_req"].data_ptr(),
                    bufs["slot_ids_lote"].data_ptr(),
                    bufs["presenca_bits_gpu"].data_ptr(),
                    int(B),
                    T_PASSO_MTP,
                    T_PASSO_MTP,
                    int(self.vagas),
                    VOCAB_QWEN38,
                    stream,
                ),
                f"mk_fn_marcar_presenca_aceitos_lote(B={B})",
            )
        self._corpo_draft_hipgraph_flash(B, T_PASSO_MTP, eh_longo_draft, bufs, stream)
        out_drafts = bufs["out_drafts_3"]
        stride_drafts = int(out_drafts.stride(0)) if hasattr(out_drafts, "stride") else int(out_drafts.shape[1])
        _verificar_chamada_flash_hip(
            lib.mk_fn_empacotar_saida_megagrafo_batched(
                bufs["alvos_target"].data_ptr(),
                bufs["aceitos_por_req"].data_ptr(),
                out_drafts.data_ptr(),
                bufs["saida_megagrafo_lote"].data_ptr(),
                int(B),
                stride_drafts,
                stream,
            ),
            f"mk_fn_empacotar_saida_megagrafo_batched(temp,B={B})",
        )

    def _executar_megagrafo_lote_temp_hipgraph_flash(
        self,
        B: int,
        eh_longo_target: int,
        eh_longo_draft: int,
    ) -> bool:
        """Executa (capturando preguiçosamente com backup/restore se necessário) o Mega-Grafo Lote `temp > 0` / Misto.

        @param B Tamanho do bucket (`2 <= B <= 8`).
        @param eh_longo_target `0` denso ou `1` esparso Top-512 para o target `L = B * 4`.
        @param eh_longo_draft `0` denso ou `1` esparso Top-512 para o draft MTP3.
        @return `True` se executou via replay; `False` se desabilitado ou se a captura falhou com
                `FLASH_HIPGRAPH_EXIGIR=0` (chamador recua limpo para os 2 grafos `target + draft`).
        @throws Exception Se a captura falhar com `FLASH_HIPGRAPH_EXIGIR=1` (fail-loud).
        @llmdoc Invariante a hiperparâmetros por vaga (`params_amostragem_lote`), mistura greedy/`temp > 0`/dummy
                (`flags_vaga_lote`) e sementes RNG, atualizados no mesmo slab H2D `h2d_tgt_din`.
        """
        t = self.torch
        bufs = self._hg_bufs
        if bufs is None or not (
            bool(getattr(self, "_usar_hipgraph_flash", False))
            and bool(getattr(self, "_flash_megagrafo_lote", False))
            and bool(getattr(self, "_flash_megagrafo_lote_temp", True))
        ):
            return False
        chave = (int(B), int(eh_longo_target), int(eh_longo_draft))
        grafos = getattr(self, "_hg_grafos_megagrafo_lote_temp", None)
        if grafos is None:
            grafos = {}
            self._hg_grafos_megagrafo_lote_temp = grafos
        grafo = grafos.get(chave)
        if grafo is not None:
            grafo.replay()
            self._registrar_gdn_replay_sujo(bufs["slots_ativos"][:B])
            return True

        regimes_falhos = getattr(self, "_megagrafo_lote_temp_regimes_falhos", None)
        if regimes_falhos is not None and chave in regimes_falhos:
            return False

        self._materializar_estado_b1_se_pendente()

        slots_b = [int(s) for s in bufs["slots_ativos"][:B]]
        bkp = self._salvar_estados_recorrentes_slots(slots_b)
        try:
            t.cuda.synchronize()
            st_cap = self._hg_stream
            with t.cuda.stream(st_cap):
                self._corpo_megagrafo_lote_temp_hipgraph_flash(
                    chave[0], chave[1], chave[2], bufs, int(st_cap.cuda_stream)
                )
            st_cap.synchronize()
            self._restaurar_estados_recorrentes_slots(bkp)
            t.cuda.synchronize()
            grafo = t.cuda.CUDAGraph()
            with t.cuda.graph(grafo, stream=st_cap):
                self._corpo_megagrafo_lote_temp_hipgraph_flash(
                    chave[0], chave[1], chave[2], bufs, int(st_cap.cuda_stream)
                )
            st_cap.synchronize()
        except Exception as exc:
            if bool(getattr(self, "_flash_hipgraph_exigir", False)):
                raise
            if regimes_falhos is None:
                regimes_falhos = set()
                self._megagrafo_lote_temp_regimes_falhos = regimes_falhos
            regimes_falhos.add(chave)
            log_fn = getattr(self, "_log", None)
            if log_fn is not None:
                log_fn(
                    f"[motor] AVISO: captura Mega-Grafo lote temp>0 regime={chave} falhou "
                    f"({type(exc).__name__}: {exc}); desabilitando apenas regime={chave} e recuando para 2 grafos."
                )
            return False
        finally:
            try:
                t.cuda.synchronize()
            finally:
                self._restaurar_estados_recorrentes_slots(bkp)
                t.cuda.synchronize()

        grafos[chave] = grafo
        log_fn = getattr(self, "_log", None)
        if log_fn is not None:
            log_fn(
                f"[motor] Mega-Grafo único Batched B={B} temp>0/Misto Leviathan δ=0 T=4 MTP3 capturado "
                f"(regime={chave}; total={len(grafos)})."
            )
        grafo.replay()
        self._registrar_gdn_replay_sujo(bufs["slots_ativos"][:B])
        return True

    def _preaquecer_grafos_hipgraph_startup(self) -> None:
        """Pré-captura todos os HIP Graphs Occ=4 elegíveis no startup sem vazar páginas nem sujar slots.

        @return None
        @throws Exception Se `FLASH_HIPGRAPH_EXIGIR` estiver ativo e a pré-captura falhar (fail-loud no boot).
        @llmdoc Captura `(B, 4, 0)` e `(B, 4, 1)` para todo `B >= self._flash_hipgraph_min_b` (e `(B, 8, 0/1)`
                quando `T=8` está habilitado) usando apenas slots livres/dummies e restaura 100% no bloco `finally`.
                Em falha com `FLASH_HIPGRAPH_EXIGIR=0`, desativa `self._usar_hipgraph_flash` e limpa grafos parciais
                para operar 100% em `persistente.hsaco` sem falhar em runtime.
        """
        bufs = self._hg_bufs
        if self._lib_flash_decode is None or bufs is None or not getattr(self, "_slots", None):
            return
        t = self.torch
        t0 = time.monotonic()
        pares_captura: list[tuple[int, int]] = []
        for b in self._buckets:
            if self._usar_hipgraph_para_bucket(b, t_passo=T_PASSO_MTP):
                pares_captura.append((b, T_PASSO_MTP))
        for b_t8 in self._buckets_t8:
            if self._usar_hipgraph_para_bucket(b_t8, t_passo=T_PASSO_LOOKUP_T8):
                pares_captura.append((b_t8, T_PASSO_LOOKUP_T8))
        if not pares_captura:
            return
        self._log(f"[motor] Pré-capturando HIP Graphs Occ=4 (pares={pares_captura})...")
        slots_tocados: list[int] = []
        try:
            pag_segura = self._pagina_dummy_base if self._num_dummies > 0 else 0
            for b, t_p in pares_captura:
                L = b * t_p
                slots_b = [min(r, self._slots_estado - 1) for r in range(b)]
                slots_tocados.extend(slots_b)
                bufs["slots_ativos"][:b] = slots_b
                if "np_slot_ids_lote" in bufs:
                    vistos_pre: set[int] = set()
                    for r_s, s_val in enumerate(slots_b):
                        if s_val not in vistos_pre:
                            bufs["np_slot_ids_lote"][r_s] = s_val
                            vistos_pre.add(s_val)
                        else:
                            bufs["np_slot_ids_lote"][r_s] = -1
                bufs["np_ids_target"][:L] = 1
                bufs["np_ids_draft_sync"][:L] = 1
                bufs["np_ids_ple_ext"][: b * (t_p + 2)] = EOS_PLE_QWEN38
                bufs["np_pos_por_req"][:b] = 0
                bufs["np_pos_draft_1"][:b] = 1
                bufs["np_pos_draft_2"][:b] = 2
                bufs["np_mrope_delta"][:b] = 0
                bufs["np_aceitos"][:b] = 1
                for r in range(b):
                    s_r = slots_b[r]
                    bufs["np_ple_conv_ptrs"][r] = bufs["ple_conv_base_ptrs"][s_r]
                    bufs["np_gdn_conv_ptrs"][:, r] = bufs["gdn_conv_base_ptrs"][:, s_r]
                    bufs["np_gdn_s_ptrs"][:, r] = bufs["gdn_s_base_ptrs"][:, s_r]
                bufs["paginas_por_req"][:b].fill_(pag_segura)
                bufs["bt_cache_faixas_hg"][:b] = [(-1, -1)] * b
                if "h2d_tgt_tudo" in bufs:
                    bufs["h2d_tgt_tudo"].copy_(bufs["h_h2d_tgt_tudo"], non_blocking=True)
                    bufs["h2d_dft_i32"].copy_(bufs["h_h2d_dft_i32"], non_blocking=True)
                elif "h2d_tgt_din" in bufs:
                    bufs["h2d_tgt_din"].copy_(bufs["h_h2d_tgt_din"], non_blocking=True)
                    bufs["h2d_tgt_ptrs"].copy_(bufs["h_h2d_tgt_ptrs"], non_blocking=True)
                    bufs["h2d_dft_i32"].copy_(bufs["h_h2d_dft_i32"], non_blocking=True)
                else:
                    bufs["ids_target"][:L].copy_(bufs["h_ids_target"][:L], non_blocking=True)
                    bufs["ids_draft_sync"][:L].copy_(bufs["h_ids_draft_sync"][:L], non_blocking=True)
                    bufs["ids_ple_ext"][: b * (t_p + 2)].copy_(bufs["h_ids_ple_ext"][: b * (t_p + 2)], non_blocking=True)
                    bufs["pos_por_req"][:b].copy_(bufs["h_pos_por_req"][:b], non_blocking=True)
                    bufs["pos_draft_1"][:b].copy_(bufs["h_pos_draft_1"][:b], non_blocking=True)
                    bufs["pos_draft_2"][:b].copy_(bufs["h_pos_draft_2"][:b], non_blocking=True)
                    bufs["mrope_delta"][:b].copy_(bufs["h_mrope_delta"][:b], non_blocking=True)
                    bufs["aceitos_por_req"][:b].copy_(bufs["h_aceitos"][:b], non_blocking=True)
                    bufs["ple_conv_ptrs"][:b].copy_(bufs["h_ple_conv_ptrs"][:b], non_blocking=True)
                    bufs["gdn_conv_ptrs"][:, :b].copy_(bufs["h_gdn_conv_ptrs"][:, :b], non_blocking=True)
                    bufs["gdn_s_ptrs"][:, :b].copy_(bufs["h_gdn_s_ptrs"][:, :b], non_blocking=True)
                t.cuda.synchronize()
                for eh_longo in (0, 1):
                    self._executar_target_hipgraph_flash(b, t_p, eh_longo)
                    self._executar_draft_hipgraph_flash(b, t_p, eh_longo)
                    t.cuda.synchronize()
                if (
                    b == 1
                    and t_p == T_PASSO_MTP
                    and bool(getattr(self, "_flash_megagrafo_b1", True))
                    and bufs.get("saida_megagrafo_b1") is not None
                    and hasattr(self._lib_flash_decode, "mk_fn_verificar_greedy_preparar_draft_b1")
                ):
                    for el_t in (0, 1):
                        for el_d in (0, 1):
                            self._executar_megagrafo_b1_hipgraph_flash(el_t, el_d)
                            t.cuda.synchronize()
                if (
                    b == 1
                    and t_p == T_PASSO_MTP
                    and bool(getattr(self, "_flash_megagrafo_b1", True))
                    and bool(getattr(self, "_flash_megagrafo_b1_temp", True))
                    and bufs.get("saida_megagrafo_b1") is not None
                    and bufs.get("lm_logits_bf16") is not None
                    and bufs.get("lm_hist_bf16") is not None
                    and bufs.get("params_amostragem_b1") is not None
                    and hasattr(self._lib_flash_decode, "mk_fn_lm_head_logits_bf16")
                    and hasattr(self._lib_flash_decode, "mk_fn_amostrar_leviathan_preparar_draft_b1")
                ):
                    np_par = bufs.get("np_params_amostragem_b1")
                    if np_par is not None:
                        np_par[:6] = _empacotar_params_amostragem_b1(1.0, 0.95, 0, 0.0, seed64=1)
                        if "np_pp_lote_f32" in bufs:
                            bufs["np_pp_lote_f32"][:1] = 0.0
                        if "h2d_tgt_din" in bufs:
                            bufs["h2d_tgt_din"].copy_(bufs["h_h2d_tgt_din"], non_blocking=True)
                        else:
                            bufs["params_amostragem_b1"].copy_(bufs["h_params_amostragem_b1"], non_blocking=True)
                            if "pp_lote_f32" in bufs and "h_pp_lote_f32" in bufs:
                                bufs["pp_lote_f32"][:1].copy_(bufs["h_pp_lote_f32"][:1], non_blocking=True)
                        t.cuda.synchronize()
                    for el_t in (0, 1):
                        for el_d in (0, 1):
                            self._executar_megagrafo_b1_temp_hipgraph_flash(el_t, el_d)
                            t.cuda.synchronize()
                if (
                    2 <= b <= 8
                    and t_p == T_PASSO_MTP
                    and bool(getattr(self, "_flash_megagrafo_lote", True))
                    and bufs.get("saida_megagrafo_lote") is not None
                    and hasattr(self._lib_flash_decode, "mk_fn_verificar_greedy_preparar_draft_batched")
                    and hasattr(self._lib_flash_decode, "mk_fn_empacotar_saida_megagrafo_batched")
                ):
                    for el_t in (0, 1):
                        for el_d in (0, 1):
                            self._executar_megagrafo_lote_hipgraph_flash(b, el_t, el_d)
                            t.cuda.synchronize()
                if (
                    2 <= b <= 8
                    and t_p == T_PASSO_MTP
                    and bool(getattr(self, "_flash_megagrafo_lote", True))
                    and bool(getattr(self, "_flash_megagrafo_lote_temp", True))
                    and bufs.get("saida_megagrafo_lote") is not None
                    and bufs.get("lm_logits_bf16") is not None
                    and int(bufs["lm_logits_bf16"].shape[0]) >= b * T_PASSO_MTP
                    and bufs.get("lm_hist_bf16") is not None
                    and int(bufs["lm_hist_bf16"].shape[0]) >= b * T_PASSO_MTP
                    and bufs.get("leviathan_scratch_lote") is not None
                    and bufs.get("params_amostragem_lote") is not None
                    and bufs.get("flags_vaga_lote") is not None
                    and hasattr(self._lib_flash_decode, "mk_fn_lm_head_logits_bf16")
                    and hasattr(self._lib_flash_decode, "mk_fn_amostrar_leviathan_preparar_draft_lote")
                    and hasattr(self._lib_flash_decode, "mk_fn_empacotar_saida_megagrafo_batched")
                ):
                    np_par_l = bufs.get("np_params_amostragem_lote")
                    np_flg_l = bufs.get("np_flags_vaga_lote")
                    if np_par_l is not None and np_flg_l is not None:
                        par_base = _empacotar_params_amostragem_b1(1.0, 0.95, 0, 0.0, seed64=1)
                        for r_pre in range(b):
                            np_par_l[r_pre, :6] = par_base
                            np_flg_l[r_pre] = FLAG_VAGA_TEMP
                        if "np_pp_lote_f32" in bufs:
                            bufs["np_pp_lote_f32"][:b] = 0.0
                        if "h2d_tgt_din" in bufs:
                            bufs["h2d_tgt_din"].copy_(bufs["h_h2d_tgt_din"], non_blocking=True)
                        else:
                            bufs["params_amostragem_lote"].copy_(bufs["h_params_amostragem_lote"], non_blocking=True)
                            bufs["flags_vaga_lote"].copy_(bufs["h_flags_vaga_lote"], non_blocking=True)
                            if "pp_lote_f32" in bufs and "h_pp_lote_f32" in bufs:
                                bufs["pp_lote_f32"][:b].copy_(bufs["h_pp_lote_f32"][:b], non_blocking=True)
                        t.cuda.synchronize()
                    for el_t in (0, 1):
                        for el_d in (0, 1):
                            self._executar_megagrafo_lote_temp_hipgraph_flash(b, el_t, el_d)
                            t.cuda.synchronize()
            if getattr(self, "_usar_dflash2", False) and getattr(self, "_dflash2_motor", None) is not None:
                self._preaquecer_megagrafos_dflash2_startup(slots_tocados, pag_segura)
        except Exception as exc:
            self._desativar_hipgraph_flash(f"falha na pré-captura startup: {type(exc).__name__}: {exc}")
            if bool(getattr(self, "_flash_hipgraph_exigir", False)):
                raise
            if bool(getattr(self, "_modo_pular_n5_hipgraph", False)):
                raise RuntimeError(
                    f"Pré-captura HIP Graph Occ=4 falhou e persistente.hsaco foi omitido no boot "
                    f"(FLASH_PULAR_N5_HIPGRAPH=1): {type(exc).__name__}: {exc}"
                ) from exc
        finally:
            t.cuda.synchronize()
            for s_id in sorted(set(slots_tocados)):
                if s_id < self.vagas:
                    self._resetar_estado_slot(self._slots[s_id], salvar_em_ram=False)
                else:
                    for tensor in self.estados_zeraveis:
                        tensor[s_id].zero_()
            bufs["bt_cache_faixas_hg"] = [(-1, -1) for _ in range(8)]
            if "ptrs_slots_cache_hg" in bufs:
                bufs["ptrs_slots_cache_hg"] = [-1] * 8
            if "saida_megagrafo_b1" in bufs:
                bufs["saida_megagrafo_b1"].zero_()
            if "saida_megagrafo_lote" in bufs:
                bufs["saida_megagrafo_lote"].zero_()
            self._estado_megagrafo_b1_pendente = None
            if isinstance(getattr(self, "_estados_megagrafo_lote_pendentes", None), list):
                self._estados_megagrafo_lote_pendentes.clear()
            if getattr(self, "_usar_dflash2", False) and getattr(self, "_dflash2_motor", None) is not None:
                self._dflash2_motor.reiniciar_cache(zerar_memoria=False)
                for st_df in getattr(self, "_dflash2_staging", {}).values():
                    st_df.ultima_chave_params = None
                    st_df.ultima_assinatura_bloco = None
            t.cuda.synchronize()
        self._log(
            f"[motor] Pré-captura HIP Graph Occ=4 concluída em {time.monotonic() - t0:.2f}s "
            f"(ativo={getattr(self, '_usar_hipgraph_flash', True)}, "
            f"target={len(self._hg_grafos_target)}, draft={len(self._hg_grafos_draft)}, "
            f"megagrafo_b1={len(getattr(self, '_hg_grafos_megagrafo_b1', {}))}, "
            f"megagrafo_b1_temp={len(getattr(self, '_hg_grafos_megagrafo_b1_temp', {}))}, "
            f"megagrafo_lote={len(getattr(self, '_hg_grafos_megagrafo_lote', {}))}, "
            f"megagrafo_lote_temp={len(getattr(self, '_hg_grafos_megagrafo_lote_temp', {}))}, "
            f"megagrafo_dflash2={len(getattr(self, '_hg_grafos_megagrafo_dflash2', {}))}, "
            f"paginas_usadas={self._alocador_qsa.paginas_usadas})."
        )

    def _drenar_passo_megagrafo_em_voo_se_ativo(self, *, descartar_em_falha: bool = False) -> bool:
        """Consome ou descarta com segurança um passo launch-ahead em `_passo_megagrafo_em_voo`.

        @param descartar_em_falha Se `True` (encerramento, reset ou tratamento de exceção), sincroniza a GPU,
                                  zera `_passo_megagrafo_em_voo` e descarta pendências `x_hc` (o chamador
                                  encerra/reseta os slots via `_falhar_trabalho(resetar_slot=True)` ou `fechar`).
                                  Se `False` (trabalhos permanecem vivos, ex.: `_desativar_hipgraph_flash`,
                                  divergência de lote/bucket/`t_passo` ou ramo `else` do escalonador), coleta
                                  e consome integralmente o pacote D2H do passo já executado na GPU sem lançar
                                  novo overlap; se a coleta falhar, sincroniza a GPU, falha os trabalhos em voo
                                  com `resetar_slot=True` e propaga a exceção.
        @return `True` se havia um passo em voo que foi drenado/consumido; `False` caso contrário.
        @throws Exception Propaga o erro se a coleta (`descartar_em_falha=False`) falhar após sincronizar a GPU
                          e resetar/falhar os trabalhos afetados.
        @llmdoc Invariante fail-loud de coerência GPU-host: nunca descarta silenciosamente um passo já executado
                na GPU enquanto os trabalhos continuam vivos, impedindo que o estado GDN/KV/PLE da GPU fique
                1 passo adiantado em relação a `pos_atual` e `tokens_em_cache` no host.
        """
        voo = getattr(self, "_passo_megagrafo_em_voo", None)
        if voo is None:
            return False

        def _sincronizar_gpu_seguro() -> None:
            t = getattr(self, "torch", None)
            cuda = getattr(t, "cuda", None) if t is not None else None
            if cuda is not None and hasattr(cuda, "synchronize"):
                cuda.synchronize()

        if descartar_em_falha:
            self._passo_megagrafo_em_voo = None
            _sincronizar_gpu_seguro()
            if hasattr(self, "_materializar_estado_b1_se_pendente"):
                try:
                    self._materializar_estado_b1_se_pendente(descartar=True)
                except Exception:
                    self._estado_megagrafo_b1_pendente = None
                    pends = getattr(self, "_estados_megagrafo_lote_pendentes", None)
                    if isinstance(pends, list):
                        pends.clear()
            return True

        trabalhos_voo = list(voo.get("trabalhos") or ())
        b_exec_voo = int(voo.get("b_exec", 0))
        modo_voo = str(voo.get("modo", ""))
        prev_ov = bool(getattr(self, "_overlap_autorizado_passo", False))
        self._overlap_autorizado_passo = False
        try:
            if (
                not trabalhos_voo
                or b_exec_voo <= 0
                or modo_voo not in ("b1", "b1_temp", "lote", "lote_temp", "dflash2")
                or (modo_voo in ("b1", "b1_temp") and (b_exec_voo != 1 or len(trabalhos_voo) != 1))
                or (modo_voo in ("lote", "lote_temp") and not (2 <= b_exec_voo <= 8))
                or (modo_voo == "dflash2" and not (1 <= b_exec_voo <= 8))
                or getattr(self, "_hg_bufs", None) is None
            ):
                raise _ErroValidacaoColetaVoo(
                    "Passo Mega-Grafo em voo inválido para coleta (trabalhos/b_exec/modo/_hg_bufs ausentes ou incoerentes)"
                )
            if modo_voo == "dflash2":
                self._executar_passo_lote_dflash2_flash(
                    trabalhos_voo,
                    b_exec_voo,
                    int(voo.get("t_passo", T_PASSO_LOOKUP_T8)),
                )
            else:
                self._executar_passo_lote_hipgraph_flash(
                    trabalhos_voo,
                    b_exec_voo,
                    t_passo=T_PASSO_MTP,
                )
            return True
        except Exception as exc:
            self._passo_megagrafo_em_voo = None
            erro_sync_gpu: Exception | None = None
            try:
                _sincronizar_gpu_seguro()
            except Exception as exc_sync:
                erro_sync_gpu = exc_sync
            if hasattr(self, "_materializar_estado_b1_se_pendente"):
                try:
                    self._materializar_estado_b1_se_pendente(descartar=True)
                except Exception:
                    self._estado_megagrafo_b1_pendente = None
                    pends = getattr(self, "_estados_megagrafo_lote_pendentes", None)
                    if isinstance(pends, list):
                        pends.clear()
            msg = f"Falha ao coletar passo Mega-Grafo em voo ({type(exc).__name__}: {exc})"
            todos_falhados_limpos = True
            for trab_v in trabalhos_voo:
                try:
                    self._falhar_trabalho(trab_v, msg, resetar_slot=True)
                except Exception:
                    st_v = getattr(trab_v, "estado", None)
                    if st_v is not None:
                        try:
                            self._resetar_estado_slot(st_v, salvar_em_ram=False)
                        except Exception:
                            pass
                        st_v.ocupado = False
                        trab_v.estado = None
                    trab_v.tok_atual = -1
                    if not getattr(trab_v, "_sentinel_emitido", False) and not getattr(trab_v, "_encerrado", False):
                        fila_v = getattr(trab_v, "fila_saida", None)
                        if fila_v is not None:
                            try:
                                fila_v.put({"tipo": "erro", "mensagem": msg})
                                fila_v.put(None)
                                trab_v._sentinel_emitido = True
                            except Exception:
                                todos_falhados_limpos = False
                    trab_v._encerrado = True
            if erro_sync_gpu is not None:
                raise erro_sync_gpu from exc
            if todos_falhados_limpos and isinstance(exc, (_ErroValidacaoColetaVoo, _ErroColetaVooDrenado)):
                raise _ErroColetaVooDrenado(str(exc)) from exc
            raise
        finally:
            self._overlap_autorizado_passo = prev_ov

    def _eh_erro_prep_overlap_recuperavel(self, exc: Exception) -> bool:
        """Classifica por lista de inclusão se uma exceção pré-replay do overlap Host-GPU é recuperável (M3).

        @param exc Exceção capturada antes de `grafo.replay()`.
        @return `True` apenas para falhas recuperáveis conhecidas de preparação pré-replay (`MemoryError`,
                `TimeoutError`, `BufferError` ou `RuntimeError` de esgotamento de pool/páginas sem erro HIP/CUDA);
                `False` para qualquer outro erro (incluindo `AssertionError`, `AttributeError`, `NameError`,
                `TypeError`, `KeyError`, `ValueError`, `IndexError` e erros de dispositivo CUDA/HIP), que devem propagar.
        @llmdoc Salto v17 (M3): lista de inclusão estrita — nunca engole bugs de código, violações fail-loud de
                vocabulário nem falhas pegajosas de GPU no pré-replay.
        """
        t_mod = getattr(self, "torch", None)
        acc_err = getattr(t_mod, "AcceleratorError", None) if t_mod is not None else None
        if isinstance(acc_err, type) and issubclass(acc_err, BaseException) and isinstance(exc, acc_err):
            return False
        if isinstance(exc, (MemoryError, TimeoutError, BufferError)):
            return True
        if isinstance(exc, RuntimeError):
            msg_low = str(exc).lower()
            if re.search(r"\b(hip|cuda|device)\b", msg_low):
                return False
            if any(chave in msg_low for chave in ("pool", "página", "pagina", "esgotad")):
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
                f"[Flash-Next] Aviso: falha recuperável na preparação pré-replay overlap ({modo}, "
                f"ocorrência #{cont}): {type(exc).__name__}: {exc}; desarmando launch-ahead neste passo.",
                file=sys.stderr,
            )
        return cont

    def _verificar_elegivel_overlap_megagrafo_prox(
        self,
        trabalhos: list[_TrabalhoDecodificacao],
        b_exec: int,
        eh_longo_target: int,
        eh_longo_draft: int,
        drafts_prox_por_req: list[list[int]],
        permitir_overlap: bool,
        *,
        pos_prox_por_req: list[int] | None = None,
        tok_prox_por_req: list[int] | None = None,
        gerados_len_prox_por_req: list[int] | None = None,
        sufixos_cache_por_req: list[list[int]] | None = None,
        ignorar_gdn_canonico: bool = False,
        eh_temp: bool = False,
    ) -> tuple[bool, Any]:
        """Verifica em O(1) se o passo N+1 do Mega-Grafo pode ser lançado em overlap antes da emissão do passo N.

        @param trabalhos Trabalhos ativos (já atualizados ou com estado projetado via parâmetros `*_prox_por_req`).
        @param b_exec Bucket atual (`1, 2, 4` ou `8`).
        @param eh_longo_target Regime denso/esparso atual do target (`0` ou `1`).
        @param eh_longo_draft Regime denso/esparso atual do draft (`0` ou `1`).
        @param drafts_prox_por_req Rascunhos `[d0, d1, d2]` selecionados para cada trabalho no passo N+1.
        @param permitir_overlap Sinalização do escalonador (False se há prefill preemptivo ou chamada unitária isolada).
        @param pos_prox_por_req Posições projetadas do passo N+1 (evita mutar `trab.pos_atual` antes de `replay()`).
        @param tok_prox_por_req Tokens âncora projetados do passo N+1 (evita mutar `trab.tok_atual` antes de `replay()`).
        @param gerados_len_prox_por_req Contagens projetadas de `len(trab.gerados)` após o passo N.
        @param sufixos_cache_por_req Tokens comprometidos no passo N ainda não anexados a `st.tokens_em_cache`.
        @param ignorar_gdn_canonico Se `True`, confia no commit canônico já concluído pelo Mega-Grafo GPU.
        @return Tupla `(elegivel, grafo)` com o objeto `CUDAGraph` já capturado quando `elegivel=True`.
        @llmdoc Só autoriza launch-ahead quando TODAS as faixas continuam sem EOS/`max_tokens`/stop-strings/cancelamento,
                sem novo trabalho na fila, sem alocação de páginas QSA pendente, sem mudança de regime `2048` e sem
                ativação de `T=8` Lookup no passo seguinte (usando `_consultar_lookup_com_sufixo` sem copiar cache).
        """
        vagas_tot = int(getattr(self, "vagas", 0))
        tem_vaga_livre = (vagas_tot <= 0) or (len(trabalhos) < vagas_tot)
        if (
            not permitir_overlap
            or not bool(getattr(self, "_flash_overlap_host_lote", True))
            or bool(getattr(self, "_fechado", False))
            or (tem_vaga_livre and bool(getattr(self, "_fila_pendentes", None)))
        ):
            return False, None
        bufs = getattr(self, "_hg_bufs", None)
        if bufs is None:
            return False, None
        if b_exec == 1:
            mapa_b1 = (
                getattr(self, "_hg_grafos_megagrafo_b1_temp", None)
                if eh_temp
                else getattr(self, "_hg_grafos_megagrafo_b1", None)
            )
            grafo = (mapa_b1 or {}).get((int(eh_longo_target), int(eh_longo_draft)))
        elif 2 <= b_exec <= 8:
            mapa_lote = (
                getattr(self, "_hg_grafos_megagrafo_lote_temp", None)
                if eh_temp
                else getattr(self, "_hg_grafos_megagrafo_lote", None)
            )
            grafo = (mapa_lote or {}).get((int(b_exec), int(eh_longo_target), int(eh_longo_draft)))
        else:
            return False, None
        if grafo is None:
            return False, None

        colunas_qsa_ef = int(getattr(self, "colunas_qsa", bufs["paginas_por_req"].shape[1]))
        cap_pag_qsa = colunas_qsa_ef * PAGINA_QSA
        bt_cache = bufs["bt_cache_faixas_hg"]
        ptrs_cache = bufs.get("ptrs_slots_cache_hg")
        aloc_qsa = getattr(self, "_alocador_qsa", None)
        pode_crescer_pag_inline = bool(
            aloc_qsa is not None and int(getattr(aloc_qsa, "folga_crescimento_paginas", 0)) > 0
        )
        ctx_max = int(self.contexto_max)

        max_pos_fim_prox = 0
        max_pos_d_min_prox = 0
        max_pos_d_max_prox = 0

        for r, trab in enumerate(trabalhos):
            if trab.cancelado.is_set():
                return False, None
            if trab.decod is None or getattr(trab.decod, "_parar", None):
                return False, None
            tok_a = int(tok_prox_por_req[r]) if tok_prox_por_req is not None else int(trab.tok_atual)
            if tok_a < 0 or tok_a >= VOCAB_QWEN38:
                return False, None
            n_ger = (
                int(gerados_len_prox_por_req[r])
                if gerados_len_prox_por_req is not None
                else len(trab.gerados)
            )
            if n_ger >= trab.max_tokens:
                return False, None
            st = trab.estado
            if (
                st is None
                or (not ignorar_gdn_canonico and (int(st.gdn_write_pos) != 0 or int(st.num_accepted_prev) != 1))
                or bool(st.draft_pendente_h)
            ):
                return False, None
            pos_tr = int(pos_prox_por_req[r]) if pos_prox_por_req is not None else int(trab.pos_atual)
            if pos_tr < 0 or pos_tr + T_PASSO_MTP > ctx_max or pos_tr + T_PASSO_MTP > cap_pag_qsa:
                return False, None
            alvo_pags_prox = min(ctx_max, pos_tr + T_PASSO_MTP + 2)
            precisa_pag_r = alvo_pags_prox > len(st.paginas) * PAGINA_QSA
            if precisa_pag_r:
                if not pode_crescer_pag_inline:
                    return False, None
            elif bt_cache[r] != (st.slot_id, st.bt_versao):
                return False, None
            if ptrs_cache is not None and ptrs_cache[r] != st.slot_id:
                return False, None
            props_r = drafts_prox_por_req[r]
            if len(props_r) != PASSOS_DRAFT_MTP:
                return False, None
            for dk in props_r:
                if dk < 0 or dk >= VOCAB_QWEN38:
                    return False, None

            pos_fim_r = pos_tr + T_PASSO_MTP
            if pos_fim_r > max_pos_fim_prox:
                max_pos_fim_prox = pos_fim_r
            pd2_min = min(ctx_max - 1, pos_tr + 2)
            pd2_max = min(ctx_max - 1, pos_tr + T_PASSO_MTP + 1)
            if ((pd2_min + 1) > LIMIAR_QSA_FLASH_CAUSAL) != ((pd2_max + 1) > LIMIAR_QSA_FLASH_CAUSAL):
                return False, None
            if pd2_min + 1 > max_pos_d_min_prox:
                max_pos_d_min_prox = pd2_min + 1
            if pd2_max + 1 > max_pos_d_max_prox:
                max_pos_d_max_prox = pd2_max + 1

        el_t_prox = 1 if max_pos_fim_prox > LIMIAR_QSA_FLASH_CAUSAL else 0
        el_d_min_prox = 1 if max(max_pos_fim_prox, max_pos_d_min_prox) > LIMIAR_QSA_FLASH_CAUSAL else 0
        el_d_max_prox = 1 if max(max_pos_fim_prox, max_pos_d_max_prox) > LIMIAR_QSA_FLASH_CAUSAL else 0
        if (
            el_t_prox != int(eh_longo_target)
            or el_d_min_prox != el_d_max_prox
            or el_d_max_prox != int(eh_longo_draft)
        ):
            return False, None

        # Preserva seleção dinâmica de `T=8` Lookup em `B in (1, 2)`: se o passo seguinte ativaria `T=8`,
        # devolve ao escalonador sem launch-ahead `T=4`.
        n_ativos = len(trabalhos)
        if b_exec in (1, 2) and n_ativos == b_exec:
            lotes_t8 = getattr(self, "_lotes_t8", None) or {}
            t8_hg_ativo = self._usar_hipgraph_para_bucket(n_ativos, t_passo=T_PASSO_LOOKUP_T8)
            if (n_ativos in lotes_t8 or t8_hg_ativo) and all(
                tr.permitir_t8
                and (
                    (int(pos_prox_por_req[r_t8]) if pos_prox_por_req is not None else int(tr.pos_atual))
                    + T_PASSO_LOOKUP_T8
                    <= ctx_max
                )
                for r_t8, tr in enumerate(trabalhos)
            ):
                props_t8_prox = [
                    self._consultar_lookup_com_sufixo(
                        tr.estado,
                        int(tok_prox_por_req[r_t8]) if tok_prox_por_req is not None else int(tr.tok_atual),
                        sufixos_cache_por_req[r_t8] if sufixos_cache_por_req is not None else (),
                        max_k=LOOKUP_K_MAX_T8,
                        nao_bloqueante=False,
                    )
                    for r_t8, tr in enumerate(trabalhos)
                    if tr.estado is not None
                ]
                usar_t8_prox = (
                    (n_ativos == 1 and len(props_t8_prox[0]) >= LOOKUP_MIN_PROPS_T8)
                    or (
                        n_ativos == 2
                        and (
                            (len(props_t8_prox[0]) >= 3 and len(props_t8_prox[1]) >= 3)
                            or max(len(props_t8_prox[0]), len(props_t8_prox[1])) >= 5
                        )
                    )
                )
                if usar_t8_prox:
                    return False, None

        return True, grafo

    def _lancar_proximo_passo_megagrafo_overlap(
        self,
        trabalhos: list[_TrabalhoDecodificacao],
        b_exec: int,
        eh_longo_target: int,
        eh_longo_draft: int,
        grafo: Any,
        drafts_prox_por_req: list[list[int]],
        *,
        pos_prox_por_req: list[int] | None = None,
        tok_prox_por_req: list[int] | None = None,
        caudas_ple_por_req: list[tuple[int, int]] | None = None,
        estado_tentou_replay: list[bool] | None = None,
        eh_temp: bool = False,
    ) -> dict[str, Any]:
        """Prepara apenas os controles dinâmicos (832 B H2D) e dispara `grafo.replay()` + D2H async do passo N+1.

        @param trabalhos Trabalhos ativos do lote.
        @param b_exec Bucket de execução (`1, 2, 4` ou `8`).
        @param eh_longo_target Regime denso/esparso do target (`0` ou `1`).
        @param eh_longo_draft Regime denso/esparso do draft (`0` ou `1`).
        @param grafo Instância `CUDAGraph` já capturada para o regime atual.
        @param drafts_prox_por_req Rascunhos `[d0, d1, d2]` por faixa para o passo N+1.
        @param pos_prox_por_req Posições projetadas do passo N+1 (evita mutar `trab.pos_atual` antes de `replay()`).
        @param tok_prox_por_req Tokens âncora projetados do passo N+1 (evita mutar `trab.tok_atual` antes de `replay()`).
        @param caudas_ple_por_req Pares `(tok_m2, tok_m1)` pré-calculados sem mutar `st.tokens_em_cache`.
        @param estado_tentou_replay Lista de 1 bool opcional marcada `True` imediatamente antes de `grafo.replay()`.
        @return Dicionário de contexto do passo em voo a ser consumido na próxima iteração.
        @throws ValueError Se qualquer `tok_atual` ou rascunho em `drafts_prox_por_req` sair de `[0, VOCAB_QWEN38)`.
        @llmdoc Salto v17: usa `memoryview` 1D pré-cacheado e views de `saida_megagrafo_lote` (com checagem de
                identidade `is` para compatibilidade com mocks CPU), eliminando alocações `TensorImpl` e indexação
                NumPy antes de `grafo.replay()`. Mantém validação fail-loud integral antes do H2D/`replay()`, 1 única
                cópia H2D contígua (`h2d_tgt_din`, 832 B) e `grafo.replay()` + D2H protegidos no mesmo `try/except`.
        """
        bufs = self._hg_bufs
        assert bufs is not None
        np_ids = bufs["np_ids_target"]
        np_ple = bufs["np_ids_ple_ext"]
        np_pos = bufs["np_pos_por_req"]
        stride_ple = T_PASSO_MTP + 2

        refs_mv = bufs.get("refs_mv_staging")
        usar_mv = (
            refs_mv is not None
            and refs_mv[0] is np_ids
            and refs_mv[1] is np_ple
            and refs_mv[2] is np_pos
        )
        mv_ids = bufs["mv_ids_target"] if usar_mv else None
        mv_ple = bufs["mv_ids_ple_ext"] if usar_mv else None
        mv_pos = bufs["mv_pos_por_req"] if usar_mv else None

        # Validação fail-loud integral ANTES de mutar buffers pinned/H2D ou disparar `grafo.replay()` (revisão #2).
        ctx_max = int(self.contexto_max)
        colunas_qsa_ef = int(getattr(self, "colunas_qsa", bufs["paginas_por_req"].shape[1]))
        cap_pag_qsa = colunas_qsa_ef * PAGINA_QSA
        bt_cache = bufs["bt_cache_faixas_hg"]
        bt_n_pags = bufs.get("bt_n_pags_hg")
        faixas_cresc_pag: list[tuple[int, EstadoSlotMI300, int]] = []
        itens_lanc: list[tuple[int, int, int, int, int, int, int]] = []
        for r, trab in enumerate(trabalhos):
            st = trab.estado
            assert st is not None
            tok_a = int(tok_prox_por_req[r]) if tok_prox_por_req is not None else int(trab.tok_atual)
            if tok_a < 0 or tok_a >= VOCAB_QWEN38:
                raise ValueError(
                    f"tok_atual={tok_a} fora do intervalo [0, {VOCAB_QWEN38}) (slot={st.slot_id}) "
                    "antes do lançamento overlap HIP Graph"
                )
            props = drafts_prox_por_req[r]
            if len(props) != PASSOS_DRAFT_MTP:
                raise ValueError(
                    f"drafts_prox[{r}] com tamanho inválido={len(props)} (esperado {PASSOS_DRAFT_MTP}) "
                    "antes do lançamento overlap HIP Graph"
                )
            d0 = int(props[0])
            d1 = int(props[1])
            d2 = int(props[2])
            if d0 < 0 or d0 >= VOCAB_QWEN38:
                raise ValueError(
                    f"draft_prox[0]={d0} fora do intervalo [0, {VOCAB_QWEN38}) (slot={st.slot_id}) "
                    "antes do lançamento overlap HIP Graph"
                )
            if d1 < 0 or d1 >= VOCAB_QWEN38:
                raise ValueError(
                    f"draft_prox[1]={d1} fora do intervalo [0, {VOCAB_QWEN38}) (slot={st.slot_id}) "
                    "antes do lançamento overlap HIP Graph"
                )
            if d2 < 0 or d2 >= VOCAB_QWEN38:
                raise ValueError(
                    f"draft_prox[2]={d2} fora do intervalo [0, {VOCAB_QWEN38}) (slot={st.slot_id}) "
                    "antes do lançamento overlap HIP Graph"
                )
            if caudas_ple_por_req is not None:
                tok_m2, tok_m1 = caudas_ple_por_req[r]
            else:
                toks_cache = st.tokens_em_cache
                n_tc = len(toks_cache)
                tok_m2 = int(toks_cache[-2]) if n_tc >= 2 else EOS_PLE_QWEN38
                tok_m1 = int(toks_cache[-1]) if n_tc >= 1 else EOS_PLE_QWEN38
            pos_a = int(pos_prox_por_req[r]) if pos_prox_por_req is not None else int(trab.pos_atual)
            alvo_pags_r = min(ctx_max, cap_pag_qsa, pos_a + T_PASSO_MTP + 2)
            precisa_cow_r = (
                int(getattr(self._alocador_qsa, "paginas_compartilhadas_total", 0)) > 0
                and hasattr(self._alocador_qsa, "refcount_pagina")
                and bool(st.paginas)
                and any(
                    self._alocador_qsa.refcount_pagina(st.paginas[idx_p]) > 1
                    for idx_p in range(
                        max(0, pos_a // PAGINA_QSA),
                        min(len(st.paginas), max(pos_a // PAGINA_QSA + 1, (alvo_pags_r + PAGINA_QSA - 1) // PAGINA_QSA)),
                    )
                )
            )
            if alvo_pags_r > len(st.paginas) * PAGINA_QSA or precisa_cow_r or bt_cache[r] != (st.slot_id, st.bt_versao):
                faixas_cresc_pag.append((r, st, alvo_pags_r, pos_a, precisa_cow_r))
            itens_lanc.append((tok_a, d0, d1, d2, tok_m2, tok_m1, pos_a))

        # Crescimento de páginas QSA inline no overlap (elimina queda do overlap e dreno síncrono em fronteiras):
        # invalida `bt_cache[r]` ANTES de mutar staging e só atualiza após `.copy_()` concluir sem erro.
        bt_dmas_inline: list[tuple[int, int, int, tuple[int, int], int]] = []
        bt_prefixo_versao_ov = bufs.get("bt_prefixo_versao_hg")
        if bt_prefixo_versao_ov is None or len(bt_prefixo_versao_ov) < len(bt_cache):
            bt_prefixo_versao_ov = [-1] * len(bt_cache)
            bufs["bt_prefixo_versao_hg"] = bt_prefixo_versao_ov
        if faixas_cresc_pag:
            for r_p, st_p, alvo_p, pos_p, precisa_cow_p in faixas_cresc_pag:
                if precisa_cow_p or alvo_p > len(st_p.paginas) * PAGINA_QSA:
                    self._garantir_paginas_slot(st_p, alvo_p, pos_escrita_inicio=pos_p)
                chave_bt_p = (st_p.slot_id, st_p.bt_versao)
                pref_v_p = int(getattr(st_p, "bt_versao_prefixo", 0))
                pref_mudou_p = int(bt_prefixo_versao_ov[r_p]) != pref_v_p
                ant_bt = bt_cache[r_p]
                n_pags_p = min(
                    colunas_qsa_ef,
                    max(1, len(st_p.paginas), (alvo_p + PAGINA_QSA - 1) // PAGINA_QSA),
                )
                prev_n_p = (
                    int(bt_n_pags[r_p])
                    if (
                        not precisa_cow_p
                        and not pref_mudou_p
                        and bt_n_pags is not None
                        and r_p < len(bt_n_pags)
                        and isinstance(ant_bt, tuple)
                        and len(ant_bt) == 2
                        and ant_bt[0] == st_p.slot_id
                        and 0 < int(bt_n_pags[r_p]) < n_pags_p
                    )
                    else 0
                )
                bt_cache[r_p] = (-1, -1)
                if bt_n_pags is not None and r_p < len(bt_n_pags):
                    bt_n_pags[r_p] = 0
                bt_prefixo_versao_ov[r_p] = -1
                bufs["h_paginas_por_req"][r_p, prev_n_p:n_pags_p].copy_(st_p.bt_cpu[prev_n_p:n_pags_p])
                bt_dmas_inline.append((r_p, prev_n_p, n_pags_p, chave_bt_p, pref_v_p))

        if mv_ids is not None and mv_ple is not None and mv_pos is not None:
            for r, (tok_a, d0, d1, d2, tok_m2, tok_m1, pos_a) in enumerate(itens_lanc):
                base_m = r * T_PASSO_MTP
                mv_ids[base_m] = tok_a
                mv_ids[base_m + 1] = d0
                mv_ids[base_m + 2] = d1
                mv_ids[base_m + 3] = d2
                base_p = r * stride_ple
                mv_ple[base_p] = tok_m2
                mv_ple[base_p + 1] = tok_m1
                mv_ple[base_p + 2] = tok_a
                mv_ple[base_p + 3] = d0
                mv_ple[base_p + 4] = d1
                mv_ple[base_p + 5] = d2
                mv_pos[r] = pos_a
        else:
            for r, (tok_a, d0, d1, d2, tok_m2, tok_m1, pos_a) in enumerate(itens_lanc):
                base_m = r * T_PASSO_MTP
                np_ids[base_m] = tok_a
                np_ids[base_m + 1] = d0
                np_ids[base_m + 2] = d1
                np_ids[base_m + 3] = d2
                base_p = r * stride_ple
                np_ple[base_p + 0] = tok_m2
                np_ple[base_p + 1] = tok_m1
                np_ple[base_p + 2] = tok_a
                np_ple[base_p + 3] = d0
                np_ple[base_p + 4] = d1
                np_ple[base_p + 5] = d2
                np_pos[r] = pos_a

        if b_exec == 1 and eh_temp:
            np_par_ov = bufs.get("np_params_amostragem_b1")
            if np_par_ov is not None:
                trab0_ov = trabalhos[0]
                np_par_ov[:6] = _empacotar_params_amostragem_b1(
                    float(getattr(trab0_ov, "temperatura", 0.0)),
                    float(getattr(trab0_ov, "top_p", 0.95)),
                    int(getattr(trab0_ov, "top_k", 0)),
                    float(getattr(trab0_ov, "min_p", 0.0)),
                )
            np_pp_ov = bufs.get("np_pp_lote_f32")
            if np_pp_ov is not None:
                np_pp_ov[0] = float(getattr(trabalhos[0], "presence_penalty", 0.0))
        elif 2 <= b_exec <= 8 and eh_temp:
            np_par_l_ov = bufs.get("np_params_amostragem_lote")
            np_flg_l_ov = bufs.get("np_flags_vaga_lote")
            if np_par_l_ov is not None and np_flg_l_ov is not None:
                _empacotar_params_amostragem_lote(trabalhos, b_exec, np_par_l_ov, np_flg_l_ov)
            np_pp_l_ov = bufs.get("np_pp_lote_f32")
            if np_pp_l_ov is not None:
                n_trabs_ov = len(trabalhos)
                for r_pp_ov in range(b_exec):
                    np_pp_l_ov[r_pp_ov] = (
                        float(getattr(trabalhos[r_pp_ov], "presence_penalty", 0.0)) if r_pp_ov < n_trabs_ov else 0.0
                    )

        refs_saida = bufs.get("refs_saida_mg_lote")
        usar_views_saida = (
            b_exec != 1
            and refs_saida is not None
            and refs_saida[0] is bufs.get("h_saida_megagrafo_lote")
            and refs_saida[1] is bufs.get("saida_megagrafo_lote")
            and b_exec in bufs.get("views_h_saida_mg_lote", ())
        )

        try:
            for r_u, ini_u, fim_u, chave_bt_u, pref_v_u in bt_dmas_inline:
                bufs["paginas_por_req"][r_u, ini_u:fim_u].copy_(
                    bufs["h_paginas_por_req"][r_u, ini_u:fim_u], non_blocking=True
                )
                bt_cache[r_u] = chave_bt_u
                if bt_n_pags is not None and r_u < len(bt_n_pags):
                    bt_n_pags[r_u] = fim_u
                bt_prefixo_versao_ov[r_u] = pref_v_u
            if "h2d_tgt_din" in bufs:
                bufs["h2d_tgt_din"].copy_(bufs["h_h2d_tgt_din"], non_blocking=True)
            else:
                L = b_exec * T_PASSO_MTP
                bufs["ids_target"][:L].copy_(bufs["h_ids_target"][:L], non_blocking=True)
                bufs["ids_ple_ext"][: b_exec * stride_ple].copy_(
                    bufs["h_ids_ple_ext"][: b_exec * stride_ple], non_blocking=True
                )
                bufs["pos_por_req"][:b_exec].copy_(bufs["h_pos_por_req"][:b_exec], non_blocking=True)
                if b_exec == 1 and eh_temp and "params_amostragem_b1" in bufs and "h_params_amostragem_b1" in bufs:
                    bufs["params_amostragem_b1"].copy_(bufs["h_params_amostragem_b1"], non_blocking=True)
                    if "pp_lote_f32" in bufs and "h_pp_lote_f32" in bufs:
                        bufs["pp_lote_f32"][:1].copy_(bufs["h_pp_lote_f32"][:1], non_blocking=True)
                elif 2 <= b_exec <= 8 and eh_temp:
                    if "params_amostragem_lote" in bufs and "h_params_amostragem_lote" in bufs:
                        bufs["params_amostragem_lote"][:b_exec].copy_(
                            bufs["h_params_amostragem_lote"][:b_exec], non_blocking=True
                        )
                    if "flags_vaga_lote" in bufs and "h_flags_vaga_lote" in bufs:
                        bufs["flags_vaga_lote"][:b_exec].copy_(
                            bufs["h_flags_vaga_lote"][:b_exec], non_blocking=True
                        )
                    if "pp_lote_f32" in bufs and "h_pp_lote_f32" in bufs:
                        bufs["pp_lote_f32"][:b_exec].copy_(
                            bufs["h_pp_lote_f32"][:b_exec], non_blocking=True
                        )

            if estado_tentou_replay is not None:
                estado_tentou_replay[0] = True
            grafo.replay()
            self._materializar_estado_b1_se_pendente(descartar=True)
            if b_exec == 1:
                bufs["h_saida_megagrafo_b1"].copy_(bufs["saida_megagrafo_b1"], non_blocking=True)
            elif usar_views_saida:
                bufs["views_h_saida_mg_lote"][b_exec].copy_(
                    bufs["views_saida_mg_lote"][b_exec], non_blocking=True
                )
            else:
                bufs["h_saida_megagrafo_lote"][:b_exec].copy_(
                    bufs["saida_megagrafo_lote"][:b_exec], non_blocking=True
                )
        except Exception:
            if estado_tentou_replay is None or estado_tentou_replay[0]:
                t_mod = getattr(self, "torch", None)
                cuda_mod = getattr(t_mod, "cuda", None) if t_mod is not None else None
                if cuda_mod is not None and hasattr(cuda_mod, "synchronize"):
                    try:
                        cuda_mod.synchronize()
                    except Exception:
                        pass
            self._passo_megagrafo_em_voo = None
            raise
        return {
            "trabalhos": tuple(trabalhos),
            "b_exec": int(b_exec),
            "eh_longo_target": int(eh_longo_target),
            "eh_longo_draft": int(eh_longo_draft),
            "drafts_por_req": [list(p) for p in drafts_prox_por_req],
            "modo": (
                ("b1_temp" if eh_temp else "b1")
                if b_exec == 1
                else ("lote_temp" if eh_temp else "lote")
            ),
        }

    def _consumir_pacote_mg_b1_e_overlap(
        self,
        trabalhos: list[_TrabalhoDecodificacao],
        drafts_por_req: list[list[int]],
        eh_longo_target: int,
        eh_longo_draft_mg: int,
        *,
        permitir_overlap: bool,
        consumir_padrao: bool,
        eh_temp: bool = False,
    ) -> None:
        """Sincroniza e valida o pacote D2H `B=1` (`[8]` int32), dispara overlap N+1 antes da atualização de host e finaliza o passo N.

        @param trabalhos Lista com o único trabalho ativo (`B = 1`).
        @param drafts_por_req Drafts `[d0, d1, d2]` usados no passo N.
        @param eh_longo_target Regime denso/esparso do target (`0` ou `1`).
        @param eh_longo_draft_mg Regime denso/esparso do draft (`0` ou `1`).
        @param permitir_overlap Se `True` e `FLASH_OVERLAP_HOST_LOTE=1`, dispara `grafo.replay()` do passo N+1 antes de
                                atualizar `tokens_em_cache`, métricas e emitir eventos do passo N.
        @param consumir_padrao `True` quando `_consumir_lote_tokens_trabalho` não foi sobrescrito.
        @return None
        @throws _ErroValidacaoColetaVoo Se `aceitos` ou qualquer token alvo violar os limites válidos.
        @llmdoc Salto v17 (Alvo 1 + M1/M2/M3): move `tokens_em_cache.extend`, `_lookup_adicionar` (quando não feito no
                pré-replay) e métricas para pós-`replay()`; preserva lookup k=3 sem copiar `tokens_em_cache` via
                `_consultar_lookup_com_sufixo` (M1), atomicidade do Estágio 3 em Laço 3a -> fallback lookup -> Laço 3b (M2)
                e blindagem pré-replay por lista de inclusão com log rate-limited em `sys.stderr` (M3).
                `FLASH_OVERLAP_HOST_LOTE=0` preserva integralmente a ordem original v11.
        """
        t = self.torch
        bufs = self._hg_bufs
        assert bufs is not None
        t.cuda.synchronize()
        pacote = bufs["np_saida_megagrafo_b1"].tolist()
        ac_raw = int(pacote[4])
        if eh_temp and (ac_raw == 0 or any(int(pacote[k]) < 0 for k in range(T_PASSO_MTP))):
            raise _ErroValidacaoColetaVoo(
                "logit não-finito (NaN/+Inf) ou distribuição degenerada detectada no Mega-Grafo temp>0 "
                f"(aceitos={ac_raw}, alvos={[int(pacote[k]) for k in range(T_PASSO_MTP)]})"
            )
        if not (1 <= ac_raw <= T_PASSO_MTP):
            raise _ErroValidacaoColetaVoo(
                f"Mega-Grafo B=1 retornou aceitos inválido={ac_raw} (esperado 1..{T_PASSO_MTP})"
            )
        aceitos = ac_raw
        nb = aceitos - 1
        novos_toks = [int(pacote[k]) for k in range(aceitos)]
        for k_nt, tok_nt in enumerate(novos_toks):
            if tok_nt < 0 or tok_nt >= VOCAB_QWEN38:
                raise _ErroValidacaoColetaVoo(
                    f"Mega-Grafo B=1 retornou token alvo[{k_nt}]={tok_nt} "
                    f"fora do intervalo [0, {VOCAB_QWEN38})"
                )
        prox_drafts_mtp = [int(pacote[5]), int(pacote[6]), int(pacote[7])]

        trab = trabalhos[0]
        st = trab.estado
        assert st is not None
        props = drafts_por_req[0]
        comprometidos = [int(trab.tok_atual)] + ([int(props[k]) for k in range(nb)] if nb > 0 else [])
        pos_ant = int(trab.pos_atual)
        pos_next = pos_ant + aceitos
        prox_tok = novos_toks[-1]

        def _registrar_metricas_b1() -> None:
            self._passos_por_bucket[1] = self._passos_por_bucket.get(1, 0) + 1
            self._passos_hipgraph_por_bucket[1] = self._passos_hipgraph_por_bucket.get(1, 0) + 1
            self._passos_megagrafo_b1 = getattr(self, "_passos_megagrafo_b1", 0) + 1
            if eh_temp:
                self._passos_megagrafo_b1_temp = getattr(self, "_passos_megagrafo_b1_temp", 0) + 1
            self._total_passos_mtp += 1
            self._total_tokens_aceitos_mtp += aceitos
            trab.passos_mtp += 1
            trab.tokens_mtp += aceitos
            trab.soma_lote_exec += 1

        eos_ids = getattr(self, "eos_ids", ())
        sem_parada_b1 = (
            consumir_padrao
            and trab.decod is not None
            and hasattr(trab.decod, "adicionar_lote_sem_parada")
            and not getattr(trab.decod, "_parar", None)
            and not (trab.parar_em_eos and any(tk in eos_ids for tk in novos_toks))
            and (len(trab.gerados) + aceitos < trab.max_tokens)
            and (pos_next + T_PASSO_MTP <= self.contexto_max)
        )
        pausar_overlap_df = self._registrar_taps_mtp3_para_dflash2(
            trabalhos, 1, T_PASSO_MTP, [aceitos], [pos_ant]
        )
        overlap_habilitado = (
            permitir_overlap
            and bool(getattr(self, "_flash_overlap_host_lote", True))
            and not pausar_overlap_df
        )

        if not overlap_habilitado or not sem_parada_b1:
            _registrar_metricas_b1()
            st.gdn_write_pos = 0
            st.num_accepted_prev = 1
            st._ple_ngram_sujo_hipgraph = True
            st.tokens_em_cache.extend(comprometidos)
            self._lookup_adicionar(st, comprometidos, registrar_compartilhado=False)
            trab.pos_atual = pos_next
            if int(getattr(st, "draft_pos_sinc", -1)) == pos_ant:
                st.draft_pos_sinc = pos_next
            self._estado_megagrafo_b1_pendente = (st, aceitos)

            if sem_parada_b1:
                trab.gerados.extend(novos_toks)
                if float(getattr(trab, "presence_penalty", 0.0)) != 0.0:
                    unicos_b1 = getattr(trab, "tokens_gerados_unicos", None)
                    if unicos_b1 is not None:
                        unicos_b1.update(novos_toks)
                st.h_alvo_ultimo = None
                trab.tok_atual = prox_tok
                # Ordem original v11 (`OVERLAP=0`): Lookup compartilhado ANTES de selecionar drafts.
                self._acumular_lookup_compartilhado_trabalho(trab, comprometidos)
                trab.drafts = self._selecionar_drafts_com_lookup(st, prox_tok, prox_drafts_mtp)
                self._emitir_emissao_adiada_megagrafo([(trab, comprometidos, novos_toks)], acumular_lookup=False)
                return

            self._acumular_lookup_compartilhado_trabalho(trab, comprometidos)
            parou = self._consumir_lote_tokens_trabalho(trab, novos_toks)
            if not parou and (len(trab.gerados) >= trab.max_tokens or trab.pos_atual + T_PASSO_MTP > self.contexto_max):
                trab.motivo_fim = "max_tokens"
                parou = True

            if not parou:
                st.h_alvo_ultimo = None
                trab.tok_atual = prox_tok
                trab.drafts = self._selecionar_drafts_com_lookup(st, prox_tok, prox_drafts_mtp)
            else:
                self._materializar_estado_b1_se_pendente(st)
                trab.tok_atual = -1
            return

        # Caminho Overlap Host-GPU `B=1` (`FLASH_OVERLAP_HOST_LOTE=1`, salto v17):
        # 1+2) Pré-replay mínimo: ZERO `tokens_em_cache.extend`, ZERO métricas e ZERO alocação `TensorImpl` antes de `replay()`!
        if aceitos >= 2:
            tok_m2 = comprometidos[aceitos - 2]
            tok_m1 = comprometidos[aceitos - 1]
        else:
            cache_toks = st.tokens_em_cache
            tok_m2 = int(cache_toks[-1]) if cache_toks else EOS_PLE_QWEN38
            tok_m1 = comprometidos[0]

        lib_lk = getattr(self, "_lib_lookup", None)
        lk_comp = getattr(self, "_lookup_compartilhado", None)
        tem_lk_slot = (lib_lk is not None) and bool(st.lookup_handle)
        lookup_adicionado = False
        if tem_lk_slot:
            # Médio #1 (`514ac90d`): atualiza o índice nativo do slot ANTES de checar elegibilidade de `T=8`
            # para que `mk_lookup_consultar` enxergue os 1..4 tokens recém-comprometidos no passo N.
            self._lookup_adicionar(st, comprometidos, registrar_compartilhado=False)
            lookup_adicionado = True

        ok_ov, grafo_prox = self._verificar_elegivel_overlap_megagrafo_prox(
            trabalhos,
            1,
            eh_longo_target,
            eh_longo_draft_mg,
            [prox_drafts_mtp],
            permitir_overlap,
            pos_prox_por_req=[pos_next],
            tok_prox_por_req=[prox_tok],
            gerados_len_prox_por_req=[len(trab.gerados) + aceitos],
            sufixos_cache_por_req=[comprometidos],
            ignorar_gdn_canonico=True,
            eh_temp=eh_temp,
        )

        drafts_lk_consultado = False
        drafts_prox = prox_drafts_mtp
        voo_lancado = False
        estado_replay_flag = [False]
        pendentes_emissao_b1 = [(trab, comprometidos, novos_toks)]
        sel_padrao = (
            getattr(self._selecionar_drafts_com_lookup, "__func__", None)
            is MotorStandaloneMI300._selecionar_drafts_com_lookup
        )

        if ok_ov and grafo_prox is not None:
            try:
                if not sel_padrao:
                    drafts_prox = self._selecionar_drafts_com_lookup(st, prox_tok, prox_drafts_mtp)
                    drafts_lk_consultado = True
                elif tem_lk_slot or lk_comp is not None:
                    if tem_lk_slot and not lookup_adicionado:
                        self._lookup_adicionar(st, comprometidos, registrar_compartilhado=False)
                        lookup_adicionado = True
                    props_lk = self._consultar_lookup_com_sufixo(
                        st, prox_tok, comprometidos, max_k=PASSOS_DRAFT_MTP, nao_bloqueante=False
                    )
                    if len(props_lk) == PASSOS_DRAFT_MTP:
                        self._total_lookup_hits += 1
                        drafts_prox = props_lk
                    else:
                        drafts_prox = prox_drafts_mtp
                    drafts_lk_consultado = True
                voo_prox = self._lancar_proximo_passo_megagrafo_overlap(
                    trabalhos,
                    1,
                    eh_longo_target,
                    eh_longo_draft_mg,
                    grafo_prox,
                    [drafts_prox],
                    pos_prox_por_req=[pos_next],
                    tok_prox_por_req=[prox_tok],
                    caudas_ple_por_req=[(tok_m2, tok_m1)],
                    estado_tentou_replay=estado_replay_flag,
                    eh_temp=eh_temp,
                )
                self._passo_megagrafo_em_voo = voo_prox
                self._passos_overlap_host_lote = getattr(self, "_passos_overlap_host_lote", 0) + 1
                voo_lancado = True
            except Exception as exc:
                if not estado_replay_flag[0] and self._eh_erro_prep_overlap_recuperavel(exc):
                    torch_mod = getattr(self, "torch", None)
                    cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
                    if cuda_mod is not None and hasattr(cuda_mod, "synchronize"):
                        try:
                            cuda_mod.synchronize()
                        except Exception:
                            pass
                    self._passo_megagrafo_em_voo = None
                    self._registrar_falha_prep_overlap("b1", exc)
                    voo_lancado = False
                else:
                    self._passo_megagrafo_em_voo = None
                    self._estado_megagrafo_b1_pendente = None if estado_replay_flag[0] else (st, aceitos)
                    _registrar_metricas_b1()
                    st.gdn_write_pos = 0
                    st.num_accepted_prev = 1
                    st._ple_ngram_sujo_hipgraph = True
                    st.tokens_em_cache.extend(comprometidos)
                    if not lookup_adicionado:
                        try:
                            self._lookup_adicionar(st, comprometidos, registrar_compartilhado=False)
                            lookup_adicionado = True
                        except Exception:
                            pass
                    trab.pos_atual = pos_next
                    if int(getattr(st, "draft_pos_sinc", -1)) == pos_ant:
                        st.draft_pos_sinc = pos_next
                    trab.gerados.extend(novos_toks)
                    if float(getattr(trab, "presence_penalty", 0.0)) != 0.0:
                        unicos_b1_err = getattr(trab, "tokens_gerados_unicos", None)
                        if unicos_b1_err is not None:
                            unicos_b1_err.update(novos_toks)
                    st.h_alvo_ultimo = None
                    trab.tok_atual = prox_tok
                    trab.drafts = drafts_prox
                    try:
                        self._emitir_emissao_adiada_megagrafo(pendentes_emissao_b1, acumular_lookup=True)
                    except Exception:
                        pass
                    raise

        # 3) Estágio 3 pós-replay estrito (M2): Laço 3a (estado puro + métricas) -> fallback lookup -> Laço 3b (emissão).
        try:
            _registrar_metricas_b1()
            st.gdn_write_pos = 0
            st.num_accepted_prev = 1
            st._ple_ngram_sujo_hipgraph = True
            st.tokens_em_cache.extend(comprometidos)
            if not lookup_adicionado:
                self._lookup_adicionar(st, comprometidos, registrar_compartilhado=False)
                lookup_adicionado = True
            trab.pos_atual = pos_next
            if int(getattr(st, "draft_pos_sinc", -1)) == pos_ant:
                st.draft_pos_sinc = pos_next
            trab.gerados.extend(novos_toks)
            if float(getattr(trab, "presence_penalty", 0.0)) != 0.0:
                unicos_b1_ov = getattr(trab, "tokens_gerados_unicos", None)
                if unicos_b1_ov is not None:
                    unicos_b1_ov.update(novos_toks)
            st.h_alvo_ultimo = None
            self._estado_megagrafo_b1_pendente = None if voo_lancado else (st, aceitos)
            trab.tok_atual = prox_tok

            if not voo_lancado and not drafts_lk_consultado:
                drafts_prox = self._selecionar_drafts_com_lookup(st, prox_tok, prox_drafts_mtp)
            trab.drafts = drafts_prox

            self._emitir_emissao_adiada_megagrafo(pendentes_emissao_b1, acumular_lookup=True)
        except Exception:
            if voo_lancado:
                self._drenar_passo_megagrafo_em_voo_se_ativo(descartar_em_falha=True)
            raise

    def _consumir_pacote_mg_lote_e_overlap(
        self,
        trabalhos: list[_TrabalhoDecodificacao],
        b_exec: int,
        drafts_por_req: list[list[int]],
        eh_longo_target: int,
        eh_longo_draft_lote: int,
        *,
        permitir_overlap: bool,
        consumir_padrao: bool,
        eh_temp: bool = False,
    ) -> None:
        """Sincroniza e valida o pacote D2H `[B, 8]` int32 do Mega-Grafo lote, dispara overlap N+1 antes da atualização de host e finaliza o passo N.

        @param trabalhos Lista de trabalhos ativos (`1 <= len(trabalhos) <= b_exec`).
        @param b_exec Tamanho do bucket (`2, 4` ou `8`).
        @param drafts_por_req Drafts `[d0, d1, d2]` usados por faixa no passo N.
        @param eh_longo_target Regime denso/esparso do target (`0` ou `1`).
        @param eh_longo_draft_lote Regime denso/esparso do draft (`0` ou `1`).
        @param permitir_overlap Se `True` e `FLASH_OVERLAP_HOST_LOTE=1`, dispara `grafo.replay()` do passo N+1 antes de
                                atualizar `tokens_em_cache`, métricas e emitir eventos do passo N.
        @param consumir_padrao `True` quando `_consumir_lote_tokens_trabalho` não foi sobrescrito.
        @return None
        @throws _ErroValidacaoColetaVoo Se qualquer faixa violar a validação fail-loud.
        @llmdoc Salto v17 (Alvo 1 + M1/M2/M3): validação fail-loud integral antes de mutar qualquer estado; com
                `FLASH_OVERLAP_HOST_LOTE=1`, move `tokens_em_cache.extend`, `_lookup_adicionar` (quando não feito no
                pré-replay) e métricas para pós-`replay()`, preserva lookup k=3 no launch-ahead sem copiar
                `tokens_em_cache` nem duplicar `_total_lookup_hits` (M1), divide o Estágio 3 estritamente em Laço 3a
                (estado puro + métricas `0..B-1`) -> consultas fallback se `not voo_lancado` -> Laço 3b (emissão +
                lookup compartilhado) garantindo atomicidade estado-GPU sob exceção na emissão (M2), e aplica blindagem
                pré-replay por lista de inclusão com log rate-limited em `sys.stderr` (M3). `FLASH_OVERLAP_HOST_LOTE=0`
                preserva integralmente a ordem original v11.
        """
        t = self.torch
        bufs = self._hg_bufs
        assert bufs is not None
        n_ativos = len(trabalhos)
        t.cuda.synchronize()
        refs_saida = bufs.get("refs_saida_mg_lote")
        if (
            refs_saida is not None
            and refs_saida[2] is bufs["np_saida_megagrafo_lote"]
            and n_ativos in bufs.get("views_np_saida_mg_lote", ())
        ):
            pacotes = bufs["views_np_saida_mg_lote"][n_ativos].tolist()
        else:
            pacotes = bufs["np_saida_megagrafo_lote"][:n_ativos].tolist()

        # Validação fail-loud integral ANTES de mutar qualquer contador ou estado Python no host!
        validados_lote: list[tuple[int, int, list[int], list[int]]] = []
        for r, pac_r in enumerate(pacotes):
            ac_raw = int(pac_r[4])
            if not (1 <= ac_raw <= T_PASSO_MTP):
                raise _ErroValidacaoColetaVoo(
                    f"Mega-Grafo lote B={b_exec} faixa={r} retornou aceitos inválido={ac_raw} "
                    f"(esperado 1..{T_PASSO_MTP})"
                )
            nb_r = ac_raw - 1
            props_r = drafts_por_req[r]
            novos_toks_r = [int(pac_r[k]) for k in range(ac_raw)]
            for k_nt, tok_nt in enumerate(novos_toks_r):
                if tok_nt < 0 or tok_nt >= VOCAB_QWEN38:
                    raise _ErroValidacaoColetaVoo(
                        f"Mega-Grafo lote B={b_exec} faixa={r} retornou token alvo[{k_nt}]={tok_nt} "
                        f"fora do intervalo [0, {VOCAB_QWEN38})"
                    )
                if k_nt < nb_r and tok_nt != int(props_r[k_nt]):
                    raise _ErroValidacaoColetaVoo(
                        f"Mega-Grafo lote B={b_exec} faixa={r} retornou alvo[{k_nt}]={tok_nt} "
                        f"divergente do draft proposto={int(props_r[k_nt])} (aceitos={ac_raw})"
                    )
            vaga_eh_temp = (
                eh_temp
                and float(getattr(trabalhos[r], "temperatura", 0.0)) > 0.0
                and float(getattr(trabalhos[r], "top_p", 0.95)) > 0.0
            )
            if not vaga_eh_temp and nb_r < (T_PASSO_MTP - 1) and novos_toks_r[nb_r] == int(props_r[nb_r]):
                raise _ErroValidacaoColetaVoo(
                    f"Mega-Grafo lote B={b_exec} faixa={r} retornou aceitos={ac_raw} mas "
                    f"alvo[{nb_r}]={novos_toks_r[nb_r]} igual ao draft proposto={int(props_r[nb_r])}"
                )
            prox_drafts_r = [int(pac_r[5]), int(pac_r[6]), int(pac_r[7])]
            for k_d, d_tok in enumerate(prox_drafts_r):
                if d_tok < 0 or d_tok >= VOCAB_QWEN38:
                    raise _ErroValidacaoColetaVoo(
                        f"Mega-Grafo lote B={b_exec} faixa={r} retornou draft[{k_d}]={d_tok} "
                        f"fora do intervalo [0, {VOCAB_QWEN38})"
                    )
            validados_lote.append((ac_raw, nb_r, novos_toks_r, prox_drafts_r))

        def _registrar_metricas_lote() -> None:
            self._passos_por_bucket[b_exec] = self._passos_por_bucket.get(b_exec, 0) + 1
            self._passos_hipgraph_por_bucket[b_exec] = self._passos_hipgraph_por_bucket.get(b_exec, 0) + 1
            self._passos_megagrafo_lote = getattr(self, "_passos_megagrafo_lote", 0) + 1
            if eh_temp:
                self._passos_megagrafo_lote_temp = getattr(self, "_passos_megagrafo_lote_temp", 0) + 1
            for r_m, trab_m in enumerate(trabalhos):
                ac_m = validados_lote[r_m][0]
                self._total_passos_mtp += 1
                self._total_tokens_aceitos_mtp += ac_m
                trab_m.passos_mtp += 1
                trab_m.tokens_mtp += ac_m
                trab_m.soma_lote_exec += b_exec

        # Checa em O(1) se TODAS as faixas seguem sem EOS/`max_tokens`/stop-strings para habilitar
        # launch-ahead do passo N+1 na GPU ANTES de atualizar host/emitir `EventoToken`/Lookup compartilhado!
        eos_ids = getattr(self, "eos_ids", ())
        ctx_max = int(self.contexto_max)
        todos_sem_parada_lote = consumir_padrao
        if todos_sem_parada_lote:
            for r, trab in enumerate(trabalhos):
                aceitos_r, _nb_r, novos_toks_r, _pd_r = validados_lote[r]
                if (
                    trab.decod is None
                    or not hasattr(trab.decod, "adicionar_lote_sem_parada")
                    or getattr(trab.decod, "_parar", None)
                    or (trab.parar_em_eos and any(tk in eos_ids for tk in novos_toks_r))
                    or (len(trab.gerados) + aceitos_r >= trab.max_tokens)
                    or (trab.pos_atual + aceitos_r + T_PASSO_MTP > ctx_max)
                ):
                    todos_sem_parada_lote = False
                    break

        pos_ant_lote = [int(trab.pos_atual) for trab in trabalhos]
        pausar_overlap_df = self._registrar_taps_mtp3_para_dflash2(
            trabalhos,
            b_exec,
            T_PASSO_MTP,
            [validados_lote[r][0] for r in range(n_ativos)],
            pos_ant_lote,
        )
        overlap_habilitado = (
            permitir_overlap
            and bool(getattr(self, "_flash_overlap_host_lote", True))
            and not pausar_overlap_df
        )

        if not overlap_habilitado or not todos_sem_parada_lote:
            self._passos_por_bucket[b_exec] = self._passos_por_bucket.get(b_exec, 0) + 1
            self._passos_hipgraph_por_bucket[b_exec] = self._passos_hipgraph_por_bucket.get(b_exec, 0) + 1
            self._passos_megagrafo_lote = getattr(self, "_passos_megagrafo_lote", 0) + 1
            if eh_temp:
                self._passos_megagrafo_lote_temp = getattr(self, "_passos_megagrafo_lote_temp", 0) + 1

            if todos_sem_parada_lote:
                pendentes_continuando: list[tuple[EstadoSlotMI300, int]] = []
                pendentes_emissao: list[tuple[_TrabalhoDecodificacao, list[int], list[int]]] = []
                prox_drafts_mtp_lote: list[list[int]] = []
                for r, trab in enumerate(trabalhos):
                    st = trab.estado
                    assert st is not None
                    aceitos, nb, novos_toks, prox_drafts_mtp = validados_lote[r]
                    props = drafts_por_req[r]
                    row_ult = r * T_PASSO_MTP + (aceitos - 1)
                    pos_ant_r = pos_ant_lote[r]

                    st.gdn_write_pos = 0
                    st.num_accepted_prev = 1
                    st._ple_ngram_sujo_hipgraph = True

                    comprometidos = [int(trab.tok_atual)] + ([int(props[k]) for k in range(nb)] if nb > 0 else [])
                    st.tokens_em_cache.extend(comprometidos)
                    self._lookup_adicionar(st, comprometidos, registrar_compartilhado=False)

                    self._total_passos_mtp += 1
                    self._total_tokens_aceitos_mtp += aceitos
                    trab.passos_mtp += 1
                    trab.tokens_mtp += aceitos
                    trab.soma_lote_exec += b_exec
                    trab.pos_atual += aceitos
                    if int(getattr(st, "draft_pos_sinc", -1)) == pos_ant_r:
                        st.draft_pos_sinc = trab.pos_atual
                    trab.gerados.extend(novos_toks)
                    if float(getattr(trab, "presence_penalty", 0.0)) != 0.0:
                        unicos_l0 = getattr(trab, "tokens_gerados_unicos", None)
                        if unicos_l0 is not None:
                            unicos_l0.update(novos_toks)

                    st.h_alvo_ultimo = None
                    pendentes_continuando.append((st, row_ult))
                    trab.tok_atual = novos_toks[-1]
                    prox_drafts_mtp_lote.append(prox_drafts_mtp)
                    pendentes_emissao.append((trab, comprometidos, novos_toks))

                self._estados_megagrafo_lote_pendentes = pendentes_continuando
                # Ordem original v11 (`OVERLAP=0`): Lookup compartilhado ANTES de selecionar drafts.
                for r, (trab, comprometidos, _novos) in enumerate(pendentes_emissao):
                    st = trab.estado
                    assert st is not None
                    self._acumular_lookup_compartilhado_trabalho(trab, comprometidos)
                    trab.drafts = self._selecionar_drafts_com_lookup(st, trab.tok_atual, prox_drafts_mtp_lote[r])
                self._emitir_emissao_adiada_megagrafo(pendentes_emissao, acumular_lookup=False)
                return

            pendentes_continuando = []
            for r, trab in enumerate(trabalhos):
                st = trab.estado
                assert st is not None
                aceitos, nb, novos_toks, prox_drafts_mtp = validados_lote[r]
                props = drafts_por_req[r]
                row_ult = r * T_PASSO_MTP + (aceitos - 1)
                pos_ant_r = pos_ant_lote[r]

                st.gdn_write_pos = 0
                st.num_accepted_prev = 1
                st._ple_ngram_sujo_hipgraph = True

                comprometidos = [int(trab.tok_atual)] + ([int(props[k]) for k in range(nb)] if nb > 0 else [])
                st.tokens_em_cache.extend(comprometidos)
                self._lookup_adicionar(st, comprometidos, registrar_compartilhado=False)
                self._acumular_lookup_compartilhado_trabalho(trab, comprometidos)

                self._total_passos_mtp += 1
                self._total_tokens_aceitos_mtp += aceitos
                trab.passos_mtp += 1
                trab.tokens_mtp += aceitos
                trab.soma_lote_exec += b_exec
                trab.pos_atual += aceitos
                if int(getattr(st, "draft_pos_sinc", -1)) == pos_ant_r:
                    st.draft_pos_sinc = trab.pos_atual

                parou = self._consumir_lote_tokens_trabalho(trab, novos_toks)
                if not parou and (
                    len(trab.gerados) >= trab.max_tokens or trab.pos_atual + T_PASSO_MTP > self.contexto_max
                ):
                    trab.motivo_fim = "max_tokens"
                    parou = True

                if not parou:
                    st.h_alvo_ultimo = None
                    pendentes_continuando.append((st, row_ult))
                    trab.tok_atual = novos_toks[-1]
                    trab.drafts = self._selecionar_drafts_com_lookup(st, trab.tok_atual, prox_drafts_mtp)
                else:
                    # Materializa diretamente a linha `row_ult` de `x_hc` sem depender de lista compartilhada,
                    # preservando `h_alvo_ultimo` de TODAS as faixas que encerram no mesmo passo do lote.
                    self._materializar_linha_x_hc_para_slot(st, row_ult)
                    trab.tok_atual = -1
            self._estados_megagrafo_lote_pendentes = pendentes_continuando
            return

        # Caminho Overlap Host-GPU Lote (`FLASH_OVERLAP_HOST_LOTE=1`, salto v17):
        # 1+2) Pré-replay mínimo: ZERO `tokens_em_cache.extend`, ZERO métricas e ZERO criação de `TensorImpl` antes de `replay()`!
        comprometidos_lote: list[list[int]] = []
        pos_next_lote: list[int] = []
        prox_toks_lote: list[int] = []
        gerados_len_prox: list[int] = []
        prox_drafts_mtp_lote: list[list[int]] = []
        caudas_ple_lote: list[tuple[int, int]] = []
        pendentes_emissao: list[tuple[_TrabalhoDecodificacao, list[int], list[int]]] = []

        for r, trab in enumerate(trabalhos):
            st = trab.estado
            assert st is not None
            aceitos, nb, novos_toks, prox_drafts_mtp = validados_lote[r]
            props = drafts_por_req[r]
            comp_r = [int(trab.tok_atual)] + ([int(props[k]) for k in range(nb)] if nb > 0 else [])
            comprometidos_lote.append(comp_r)
            pos_next_lote.append(int(trab.pos_atual) + aceitos)
            prox_toks_lote.append(novos_toks[-1])
            gerados_len_prox.append(len(trab.gerados) + aceitos)
            prox_drafts_mtp_lote.append(prox_drafts_mtp)
            pendentes_emissao.append((trab, comp_r, novos_toks))
            if aceitos >= 2:
                caudas_ple_lote.append((comp_r[aceitos - 2], comp_r[aceitos - 1]))
            else:
                cache_toks = st.tokens_em_cache
                tok_m2 = int(cache_toks[-1]) if cache_toks else EOS_PLE_QWEN38
                caudas_ple_lote.append((tok_m2, comp_r[0]))

        lib_lk = getattr(self, "_lib_lookup", None)
        lk_comp = getattr(self, "_lookup_compartilhado", None)
        lookup_adicionado: list[bool] = [False] * n_ativos
        if lib_lk is not None:
            # Médio #1 (`514ac90d`): atualiza o índice nativo por slot ANTES de checar elegibilidade de `T=8`
            # no lote (`B<=2`), evitando previsão de `T=8` sobre histórico nativo sem os tokens do passo N.
            for r_lk, trab_lk in enumerate(trabalhos):
                st_lk = trab_lk.estado
                if st_lk is not None and st_lk.lookup_handle:
                    self._lookup_adicionar(st_lk, comprometidos_lote[r_lk], registrar_compartilhado=False)
                    lookup_adicionado[r_lk] = True

        ok_ov, grafo_prox = self._verificar_elegivel_overlap_megagrafo_prox(
            trabalhos,
            b_exec,
            eh_longo_target,
            eh_longo_draft_lote,
            prox_drafts_mtp_lote,
            permitir_overlap,
            pos_prox_por_req=pos_next_lote,
            tok_prox_por_req=prox_toks_lote,
            gerados_len_prox_por_req=gerados_len_prox,
            sufixos_cache_por_req=comprometidos_lote,
            ignorar_gdn_canonico=True,
            eh_temp=eh_temp,
        )

        drafts_lk_consultado: list[bool] = [False] * n_ativos
        drafts_lk_res: list[list[int] | None] = [None] * n_ativos
        drafts_prox_lote: list[list[int]] = []
        voo_lancado = False
        estado_replay_flag = [False]
        sel_padrao = (
            getattr(self._selecionar_drafts_com_lookup, "__func__", None)
            is MotorStandaloneMI300._selecionar_drafts_com_lookup
        )

        if ok_ov and grafo_prox is not None:
            try:
                for r, trab in enumerate(trabalhos):
                    st = trab.estado
                    assert st is not None
                    tem_lk_slot = (lib_lk is not None) and bool(st.lookup_handle)
                    if not sel_padrao:
                        dr_r = self._selecionar_drafts_com_lookup(st, prox_toks_lote[r], prox_drafts_mtp_lote[r])
                        drafts_lk_consultado[r] = True
                        drafts_lk_res[r] = dr_r
                    elif tem_lk_slot or lk_comp is not None:
                        comp_r = comprometidos_lote[r]
                        if tem_lk_slot and not lookup_adicionado[r]:
                            self._lookup_adicionar(st, comp_r, registrar_compartilhado=False)
                            lookup_adicionado[r] = True
                        props_lk = self._consultar_lookup_com_sufixo(
                            st, prox_toks_lote[r], comp_r, max_k=PASSOS_DRAFT_MTP, nao_bloqueante=False
                        )
                        if len(props_lk) == PASSOS_DRAFT_MTP:
                            self._total_lookup_hits += 1
                            dr_r = props_lk
                        else:
                            dr_r = prox_drafts_mtp_lote[r]
                        drafts_lk_consultado[r] = True
                        drafts_lk_res[r] = dr_r
                    else:
                        dr_r = prox_drafts_mtp_lote[r]
                    drafts_prox_lote.append(dr_r)

                voo_prox = self._lancar_proximo_passo_megagrafo_overlap(
                    trabalhos,
                    b_exec,
                    eh_longo_target,
                    eh_longo_draft_lote,
                    grafo_prox,
                    drafts_prox_lote,
                    pos_prox_por_req=pos_next_lote,
                    tok_prox_por_req=prox_toks_lote,
                    caudas_ple_por_req=caudas_ple_lote,
                    estado_tentou_replay=estado_replay_flag,
                    eh_temp=eh_temp,
                )
                self._passo_megagrafo_em_voo = voo_prox
                self._passos_overlap_host_lote = getattr(self, "_passos_overlap_host_lote", 0) + 1
                voo_lancado = True
            except Exception as exc:
                if not estado_replay_flag[0] and self._eh_erro_prep_overlap_recuperavel(exc):
                    torch_mod = getattr(self, "torch", None)
                    cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
                    if cuda_mod is not None and hasattr(cuda_mod, "synchronize"):
                        try:
                            cuda_mod.synchronize()
                        except Exception:
                            pass
                    self._passo_megagrafo_em_voo = None
                    self._registrar_falha_prep_overlap("lote", exc)
                    voo_lancado = False
                else:
                    self._passo_megagrafo_em_voo = None
                    pendentes_err: list[tuple[EstadoSlotMI300, int]] = []
                    _registrar_metricas_lote()
                    for r_err, trab_err in enumerate(trabalhos):
                        st_err = trab_err.estado
                        assert st_err is not None
                        aceitos_err = validados_lote[r_err][0]
                        st_err.gdn_write_pos = 0
                        st_err.num_accepted_prev = 1
                        st_err._ple_ngram_sujo_hipgraph = True
                        st_err.tokens_em_cache.extend(comprometidos_lote[r_err])
                        if not lookup_adicionado[r_err]:
                            try:
                                self._lookup_adicionar(st_err, comprometidos_lote[r_err], registrar_compartilhado=False)
                                lookup_adicionado[r_err] = True
                            except Exception:
                                pass
                        trab_err.pos_atual = pos_next_lote[r_err]
                        if int(getattr(st_err, "draft_pos_sinc", -1)) == pos_ant_lote[r_err]:
                            st_err.draft_pos_sinc = pos_next_lote[r_err]
                        trab_err.gerados.extend(validados_lote[r_err][2])
                        if float(getattr(trab_err, "presence_penalty", 0.0)) != 0.0:
                            unicos_l_err = getattr(trab_err, "tokens_gerados_unicos", None)
                            if unicos_l_err is not None:
                                unicos_l_err.update(validados_lote[r_err][2])
                        st_err.h_alvo_ultimo = None
                        pendentes_err.append((st_err, r_err * T_PASSO_MTP + (aceitos_err - 1)))
                        trab_err.tok_atual = prox_toks_lote[r_err]
                        trab_err.drafts = (
                            drafts_prox_lote[r_err]
                            if r_err < len(drafts_prox_lote)
                            else prox_drafts_mtp_lote[r_err]
                        )
                    self._estados_megagrafo_lote_pendentes = [] if estado_replay_flag[0] else pendentes_err
                    try:
                        self._emitir_emissao_adiada_megagrafo(pendentes_emissao, acumular_lookup=True)
                    except Exception:
                        pass
                    raise

        # 3) Estágio 3 pós-replay dividido em dois laços estritos (M2 — atomicidade estado-GPU):
        #    - Laço 3a (estado puro + métricas, sem IO/tokenizador) em TODAS as faixas `0..n_ativos-1`;
        #    - Consultas fallback `_selecionar_drafts_com_lookup` se `not voo_lancado` ANTES de Lookup compartilhado (M1);
        #    - Laço 3b (emissão `fila_saida` + acumulação de Lookup compartilhado).
        try:
            _registrar_metricas_lote()
            pendentes_continuando = []
            for r, trab in enumerate(trabalhos):
                st = trab.estado
                assert st is not None
                aceitos_r, _nb_r, novos_toks_r, _pd_r = validados_lote[r]
                row_ult = r * T_PASSO_MTP + (aceitos_r - 1)
                st.gdn_write_pos = 0
                st.num_accepted_prev = 1
                st._ple_ngram_sujo_hipgraph = True
                st.tokens_em_cache.extend(comprometidos_lote[r])
                if not lookup_adicionado[r]:
                    self._lookup_adicionar(st, comprometidos_lote[r], registrar_compartilhado=False)
                    lookup_adicionado[r] = True
                trab.pos_atual = pos_next_lote[r]
                if int(getattr(st, "draft_pos_sinc", -1)) == pos_ant_lote[r]:
                    st.draft_pos_sinc = pos_next_lote[r]
                trab.gerados.extend(novos_toks_r)
                if float(getattr(trab, "presence_penalty", 0.0)) != 0.0:
                    unicos_l1 = getattr(trab, "tokens_gerados_unicos", None)
                    if unicos_l1 is not None:
                        unicos_l1.update(novos_toks_r)
                st.h_alvo_ultimo = None
                pendentes_continuando.append((st, row_ult))
                trab.tok_atual = prox_toks_lote[r]
            self._estados_megagrafo_lote_pendentes = [] if voo_lancado else pendentes_continuando

            if not voo_lancado:
                for r, trab in enumerate(trabalhos):
                    st = trab.estado
                    assert st is not None
                    if drafts_lk_consultado[r] and drafts_lk_res[r] is not None:
                        trab.drafts = drafts_lk_res[r]
                    else:
                        trab.drafts = self._selecionar_drafts_com_lookup(
                            st, prox_toks_lote[r], prox_drafts_mtp_lote[r]
                        )
            else:
                for r, trab in enumerate(trabalhos):
                    trab.drafts = drafts_prox_lote[r]

            self._emitir_emissao_adiada_megagrafo(pendentes_emissao, acumular_lookup=True)
        except Exception:
            if voo_lancado:
                self._drenar_passo_megagrafo_em_voo_se_ativo(descartar_em_falha=True)
            raise

    def _emitir_emissao_adiada_megagrafo(
        self,
        pendentes_emissao: list[tuple[_TrabalhoDecodificacao, list[int], list[int]]],
        *,
        acumular_lookup: bool = True,
    ) -> None:
        """Executa o trabalho de host (Lookup compartilhado opcional + decode incremental + `fila_saida.put`) do passo N.

        @param pendentes_emissao Lista de `(trab, comprometidos, novos_toks)` já validados do passo N (sem EOS/stop).
        @param acumular_lookup Se `True` (caminho `FLASH_OVERLAP_HOST_LOTE=1`), executa
                               `_acumular_lookup_compartilhado_trabalho` no Laço 3b após o estado puro e a seleção
                               de rascunhos; se `False` (`FLASH_OVERLAP_HOST_LOTE=0`), o Lookup compartilhado já foi
                               acumulado na ordem original (v11) antes de `_selecionar_drafts_com_lookup`.
        @return None
        @llmdoc Com `FLASH_OVERLAP_HOST_LOTE=1`, a saída greedy é idêntica (rascunhos afetam apenas taxa de aceitação)
                e o Lookup compartilhado é acumulado no Laço 3b (tanto em launch-ahead quanto no fallback inelegível);
                com `FLASH_OVERLAP_HOST_LOTE=0`, preserva-se estritamente a ordem v11.
        """
        for trab, comprometidos, novos_toks in pendentes_emissao:
            if acumular_lookup:
                self._acumular_lookup_compartilhado_trabalho(trab, comprometidos)
            assert trab.decod is not None
            delta, n_toks_emit = trab.decod.adicionar_lote_sem_parada(novos_toks)
            if delta:
                trab.fila_saida.put({"tipo": "texto", "delta": delta, "tokens": n_toks_emit})

    def _executar_passo_lote_hipgraph_flash(
        self,
        trabalhos: list[_TrabalhoDecodificacao],
        b_exec: int,
        *,
        t_passo: int = T_PASSO_MTP,
        propostas_t8: list[list[int]] | None = None,
    ) -> None:
        """Executa 1 passo batched (`B in (1,2,4,8), T=4` ou `B in (1,2), T=8`) no caminho HIP Graph Occ=4.

        @param trabalhos Lista não vazia de requisições ativas (`1 <= len(trabalhos) <= b_exec`).
        @param b_exec Bucket de execução (`1, 2, 4` ou `8`).
        @param t_passo Janela de tokens por requisição (`T_PASSO_MTP=4` ou `T_PASSO_LOOKUP_T8=8`).
        @param propostas_t8 Lista de rascunhos Lookup (somente quando `t_passo == T_PASSO_LOOKUP_T8`).
        @return None (atualiza `trabalhos` in-place em greedy e `temperatura > 0`).
        @throws ValueError Se `pos_atual + t_passo` exceder `self.contexto_max` ou `self.colunas_qsa * PAGINA_QSA`,
                           se qualquer token ID sair de `[0, VOCAB_QWEN38)` ou se `aceitos_por_req` sair de `[1, t_passo]`.
        @llmdoc Compartilha 100% dos mesmos pesos HBM3, tabela PLE zero-copy e pools QSA/GDN/PLE de
                `persistente.hsaco`. Mantém cada slot em forma canônica (`gdn_write_pos=0, num_accepted_prev=1`)
                e suporta `mrope_delta`, amostragem Leviathan (`_amostrar_especulativo_t4`) e Lookup.
                Validação fail-loud de capacidade QSA (`colunas_qsa * PAGINA_QSA`) e de IDs `[0, VOCAB_QWEN38)`
                ocorre no host antes do H2D (A3/A4); as guardas device em `pag_stride` e `kVocabQwen38` dentro de
                `flash_decode_aux.hip` são proteção defensiva complementar dentro de HIP Graph (onde não há exceção
                de device).
                Nota numérica (A5/A9/A2): a ordem associativa BF16/FP32 difere entre `L=1` e MFMA `L>=2` e entre
                `persistente.hsaco` e HIP Graph (não se afirma igualdade bit-a-bit não medida; a verificação de
                divergência em silício / A/B depende de medição real na MI300X). Além disso, o regime `eh_longo`
                (denso vs esparso Top-512) é decidido no nível do lote (`max_pos_fim` / `max_pos_draft_fim` do
                lote ativo) por desenho de bucket de HIP Graph (igual ao Qwen4), de modo que requisições curtas
                (`<= 2048` tokens) no mesmo lote de uma requisição `> 2048` tokens executam o caminho esparso
                Top-512 (indexer + radix + split-kv), com aritmética distinta da atenção causal densa.
        """
        t = self.torch
        bufs = self._hg_bufs
        assert bufs is not None
        n_ativos = len(trabalhos)
        L = b_exec * t_passo
        permitir_overlap = bool(getattr(self, "_overlap_autorizado_passo", False))
        consumir_padrao = (
            getattr(self._consumir_lote_tokens_trabalho, "__func__", None)
            is MotorStandaloneMI300._consumir_lote_tokens_trabalho
        )

        # Fast-path Overlap Host-GPU (v12): se o passo atual já foi lançado em launch-ahead no fim do passo anterior
        # para exatamente este lote e bucket `T=4`, pula todo o preparo H2D e o `grafo.replay()` e vai direto ao sync!
        voo = getattr(self, "_passo_megagrafo_em_voo", None)
        retomar_voo_modo: str | None = None
        if voo is not None:
            if (
                t_passo == T_PASSO_MTP
                and int(voo["b_exec"]) == int(b_exec)
                and voo["trabalhos"] == tuple(trabalhos)
            ):
                self._passo_megagrafo_em_voo = None
                retomar_voo_modo = str(voo["modo"])
                drafts_por_req = voo["drafts_por_req"]
                eh_longo_target = int(voo["eh_longo_target"])
                eh_longo_draft_voo = int(voo["eh_longo_draft"])
            else:
                trabs_voo_ids = {id(tr) for tr in (voo.get("trabalhos") or ())}
                try:
                    self._drenar_passo_megagrafo_em_voo_se_ativo()
                except _ErroColetaVooDrenado:
                    # `_drenar_passo_megagrafo_em_voo_se_ativo` confirmou erro apenas lógico de coleta com GPU
                    # sincronizada e já falhou/resetou os trabalhos em voo; preserva trabalhos inocentes.
                    # Erros HIP / OOM / page-fault NÃO são capturados aqui e propagam fail-loud.
                    pass
                trabalhos = [tr for tr in trabalhos if int(getattr(tr, "tok_atual", 0)) >= 0 and tr.estado is not None]
                n_ativos = len(trabalhos)
                if n_ativos == 0:
                    return
                if (
                    t_passo == T_PASSO_LOOKUP_T8
                    and propostas_t8 is not None
                    and any(id(tr) in trabs_voo_ids for tr in trabalhos)
                ):
                    propostas_t8 = [
                        self._consultar_lookup_k(tr.estado, tr.tok_atual, max_k=LOOKUP_K_MAX_T8)
                        for tr in trabalhos
                        if tr.estado is not None
                    ]
                eh_longo_draft_voo = 0
        else:
            eh_longo_draft_voo = 0

        if retomar_voo_modo is None:
            np_ids = bufs["np_ids_target"]
            np_ple = bufs["np_ids_ple_ext"]
            np_pos = bufs["np_pos_por_req"]
            np_mrope = bufs["np_mrope_delta"]
            np_slot_ids = bufs.get("np_slot_ids_lote")
            np_ple_ptrs = bufs["np_ple_conv_ptrs"]
            np_gdn_c_ptrs = bufs["np_gdn_conv_ptrs"]
            np_gdn_s_ptrs = bufs["np_gdn_s_ptrs"]
            ple_base = bufs["ple_conv_base_ptrs"]
            gdn_c_base = bufs["gdn_conv_base_ptrs"]
            gdn_s_base = bufs["gdn_s_base_ptrs"]
            bt_cache = bufs["bt_cache_faixas_hg"]
            ptrs_cache = bufs.get("ptrs_slots_cache_hg")
            ptrs_sujo = ptrs_cache is None
            colunas_qsa_ef = int(getattr(self, "colunas_qsa", bufs["paginas_por_req"].shape[1]))
            cap_pag_qsa = colunas_qsa_ef * PAGINA_QSA

            drafts_por_req = []
            bt_sujas: list[tuple[int, int, int, tuple[int, int], int]] = []
            ptrs_sujas: list[tuple[int, int]] = []
            max_pos_fim = 0
            stride_ple = t_passo + 2

            # 1. Prepara faixas ativas (`0..n_ativos-1`), garantindo forma canônica, limites de contexto e `block_table`.
            for r, trab in enumerate(trabalhos):
                st = trab.estado
                assert st is not None
                s = st.slot_id
                pos_atual = int(trab.pos_atual)
                if pos_atual < 0 or pos_atual + t_passo > self.contexto_max:
                    raise ValueError(
                        f"pos_atual={pos_atual} + t_passo={t_passo} excede contexto_max={self.contexto_max} "
                        f"(slot={s}) antes do lançamento HIP Graph"
                    )
                if pos_atual + t_passo > cap_pag_qsa:
                    raise ValueError(
                        f"pos_atual={pos_atual} + t_passo={t_passo} excede capacidade da block_table QSA "
                        f"({colunas_qsa_ef} * {PAGINA_QSA} = {cap_pag_qsa}, slot={s}) antes do lançamento HIP Graph"
                    )
                self._consolidar_slot_para_hipgraph(st)
                bufs["slots_ativos"][r] = s
                if np_slot_ids is not None:
                    np_slot_ids[r] = s
                if pos_atual + t_passo > max_pos_fim:
                    max_pos_fim = pos_atual + t_passo

                chave_bt = (s, st.bt_versao)
                if bt_cache[r] != chave_bt:
                    alvo_toks_bt = min(
                        cap_pag_qsa,
                        pos_atual + t_passo + (2 if t_passo == T_PASSO_MTP else 0),
                    )
                    n_pags = min(
                        colunas_qsa_ef,
                        max(1, len(st.paginas), (alvo_toks_bt + PAGINA_QSA - 1) // PAGINA_QSA),
                    )
                    bt_n_pags = bufs.get("bt_n_pags_hg")
                    bt_prefixo_versao = bufs.get("bt_prefixo_versao_hg")
                    if bt_prefixo_versao is None or len(bt_prefixo_versao) < len(bt_cache):
                        bt_prefixo_versao = [-1] * len(bt_cache)
                        bufs["bt_prefixo_versao_hg"] = bt_prefixo_versao
                    ant_bt = bt_cache[r]
                    pref_v = int(getattr(st, "bt_versao_prefixo", 0))
                    pref_mudou = int(bt_prefixo_versao[r]) != pref_v
                    ini_p = (
                        int(bt_n_pags[r])
                        if (
                            not pref_mudou
                            and bt_n_pags is not None
                            and r < len(bt_n_pags)
                            and isinstance(ant_bt, tuple)
                            and len(ant_bt) == 2
                            and ant_bt[0] == s
                            and 0 < int(bt_n_pags[r]) < n_pags
                        )
                        else 0
                    )
                    bufs["h_paginas_por_req"][r, ini_p:n_pags].copy_(st.bt_cpu[ini_p:n_pags])
                    bt_sujas.append((r, ini_p, n_pags, chave_bt, pref_v))

                if t_passo == T_PASSO_LOOKUP_T8:
                    props = list(propostas_t8[r]) if propostas_t8 is not None else []
                    if len(props) < LOOKUP_K_MAX_T8:
                        extras = [int(x) for x in trab.drafts] if not props else []
                        props.extend(extras[: LOOKUP_K_MAX_T8 - len(props)])
                        if len(props) < LOOKUP_K_MAX_T8:
                            props.extend([0] * (LOOKUP_K_MAX_T8 - len(props)))
                    props = props[:LOOKUP_K_MAX_T8]
                else:
                    props = [int(trab.drafts[0]), int(trab.drafts[1]), int(trab.drafts[2])]
                drafts_por_req.append(props)

                tok_a = int(trab.tok_atual)
                if tok_a < 0 or tok_a >= VOCAB_QWEN38:
                    raise ValueError(
                        f"tok_atual={tok_a} fora do intervalo [0, {VOCAB_QWEN38}) (slot={s}) antes do lançamento HIP Graph"
                    )
                base_m = r * t_passo
                np_ids[base_m] = tok_a
                for k_d, dk in enumerate(props):
                    dk_i = int(dk)
                    if dk_i < 0 or dk_i >= VOCAB_QWEN38:
                        raise ValueError(
                            f"draft[{k_d}]={dk_i} fora do intervalo [0, {VOCAB_QWEN38}) (slot={s}) antes do lançamento HIP Graph"
                        )
                    np_ids[base_m + 1 + k_d] = dk_i

                toks_cache = st.tokens_em_cache
                n_tc = len(toks_cache)
                tok_m2 = int(toks_cache[-2]) if n_tc >= 2 else EOS_PLE_QWEN38
                tok_m1 = int(toks_cache[-1]) if n_tc >= 1 else EOS_PLE_QWEN38
                base_p = r * stride_ple
                np_ple[base_p + 0] = tok_m2
                np_ple[base_p + 1] = tok_m1
                np_ple[base_p + 2] = tok_a
                for k_d, dk in enumerate(props):
                    np_ple[base_p + 3 + k_d] = int(dk)

                np_pos[r] = pos_atual
                np_mrope[r] = int(st.mrope_delta)
                if ptrs_cache is None or ptrs_cache[r] != s:
                    if ptrs_cache is not None:
                        ptrs_cache[r] = -1
                        ptrs_sujas.append((r, s))
                    np_ple_ptrs[r] = ple_base[s]
                    np_gdn_c_ptrs[:, r] = gdn_c_base[:, s]
                    np_gdn_s_ptrs[:, r] = gdn_s_base[:, s]
                    ptrs_sujo = True

            # 2. Preenche eventuais faixas dummy (`n_ativos..b_exec-1`) com slots e páginas dedicados disjuntos.
            for r in range(n_ativos, b_exec):
                d_idx = r - n_ativos
                s_dum = self.vagas + d_idx
                bufs["slots_ativos"][r] = s_dum
                if np_slot_ids is not None:
                    np_slot_ids[r] = s_dum
                chave_bt_d = (s_dum, 0)
                if bt_cache[r] != chave_bt_d:
                    bufs["h_paginas_por_req"][r, :1].copy_(self._bt_dummies_cpu[d_idx][:1])
                    bt_sujas.append((r, 0, 1, chave_bt_d, -1))
                base_m = r * t_passo
                np_ids[base_m : base_m + t_passo] = 0
                base_p = r * stride_ple
                np_ple[base_p : base_p + stride_ple] = EOS_PLE_QWEN38
                np_pos[r] = 0
                np_mrope[r] = 0
                if ptrs_cache is None or ptrs_cache[r] != s_dum:
                    if ptrs_cache is not None:
                        ptrs_cache[r] = -1
                        ptrs_sujas.append((r, s_dum))
                    np_ple_ptrs[r] = ple_base[s_dum]
                    np_gdn_c_ptrs[:, r] = gdn_c_base[:, s_dum]
                    np_gdn_s_ptrs[:, r] = gdn_s_base[:, s_dum]
                    ptrs_sujo = True

            # 2b. Cópia H2D incremental por faixa suja de `paginas_por_req`: atualiza apenas `[r, ini:n_pags]`,
            #     preservando integralmente `pag_segura` em colunas `>= n_pags` e linhas limpas intermediárias.
            #     `bt_cache[r_u]` e `bt_n_pags_hg[r_u]` só são atualizados APÓS `.copy_()` concluir sem erro!
            bt_n_pags_hg = bufs.get("bt_n_pags_hg")
            bt_prefixo_versao_hg = bufs.get("bt_prefixo_versao_hg")
            for r_u, ini_u, n_p_u, chave_bt_u, pref_v_u in bt_sujas:
                if ini_u > 0:
                    bufs["paginas_por_req"][r_u, ini_u:n_p_u].copy_(
                        bufs["h_paginas_por_req"][r_u, ini_u:n_p_u], non_blocking=True
                    )
                else:
                    bufs["paginas_por_req"][r_u, :n_p_u].copy_(
                        bufs["h_paginas_por_req"][r_u, :n_p_u], non_blocking=True
                    )
                bt_cache[r_u] = chave_bt_u
                if bt_n_pags_hg is not None and r_u < len(bt_n_pags_hg):
                    bt_n_pags_hg[r_u] = n_p_u
                if bt_prefixo_versao_hg is not None and r_u < len(bt_prefixo_versao_hg):
                    bt_prefixo_versao_hg[r_u] = pref_v_u

            # 3. H2D compactado dos controles target (1 única cópia contígua: 856 B se slots inalterados, 5.528 B se mudou!).
            #    Para B=1 `temp > 0`, empacota `params_amostragem_b1` [6] u32 no mesmo slab H2D (zero H2D adicional).
            #    `ptrs_cache[r_p]` só é atualizado APÓS concluir a cópia H2D dos ponteiros (nunca no laço 1!).
            eh_temp_b1_prep = (
                b_exec == 1
                and n_ativos == 1
                and t_passo == T_PASSO_MTP
                and (
                    (
                        float(getattr(trabalhos[0], "temperatura", 0.0)) > 0.0
                        and float(getattr(trabalhos[0], "top_p", 0.95)) > 0.0
                    )
                    or float(getattr(trabalhos[0], "presence_penalty", 0.0)) != 0.0
                )
            )
            eh_temp_lote_prep = (
                2 <= b_exec <= 8
                and t_passo == T_PASSO_MTP
                and any(
                    (float(getattr(tr, "temperatura", 0.0)) > 0.0 and float(getattr(tr, "top_p", 0.95)) > 0.0)
                    or float(getattr(tr, "presence_penalty", 0.0)) != 0.0
                    for tr in trabalhos
                )
            )
            if eh_temp_b1_prep:
                np_par_b1 = bufs.get("np_params_amostragem_b1")
                if np_par_b1 is not None:
                    trab0_p = trabalhos[0]
                    np_par_b1[:6] = _empacotar_params_amostragem_b1(
                        float(getattr(trab0_p, "temperatura", 0.0)),
                        float(getattr(trab0_p, "top_p", 0.95)),
                        int(getattr(trab0_p, "top_k", 0)),
                        float(getattr(trab0_p, "min_p", 0.0)),
                    )
                np_pp_b1 = bufs.get("np_pp_lote_f32")
                if np_pp_b1 is not None:
                    np_pp_b1[0] = float(getattr(trabalhos[0], "presence_penalty", 0.0))
            elif eh_temp_lote_prep:
                np_par_l = bufs.get("np_params_amostragem_lote")
                np_flg_l = bufs.get("np_flags_vaga_lote")
                if np_par_l is not None and np_flg_l is not None:
                    _empacotar_params_amostragem_lote(trabalhos, b_exec, np_par_l, np_flg_l)
                np_pp_l = bufs.get("np_pp_lote_f32")
                if np_pp_l is not None:
                    for r_pp_p in range(b_exec):
                        np_pp_l[r_pp_p] = (
                            float(getattr(trabalhos[r_pp_p], "presence_penalty", 0.0)) if r_pp_p < n_ativos else 0.0
                        )
            if ptrs_sujo and "h2d_tgt_tudo" in bufs:
                bufs["h2d_tgt_tudo"].copy_(bufs["h_h2d_tgt_tudo"], non_blocking=True)
            elif "h2d_tgt_din" in bufs:
                bufs["h2d_tgt_din"].copy_(bufs["h_h2d_tgt_din"], non_blocking=True)
                if ptrs_sujo:
                    bufs["h2d_tgt_ptrs"].copy_(bufs["h_h2d_tgt_ptrs"], non_blocking=True)
            else:
                bufs["ids_target"][:L].copy_(bufs["h_ids_target"][:L], non_blocking=True)
                bufs["ids_ple_ext"][: b_exec * stride_ple].copy_(bufs["h_ids_ple_ext"][: b_exec * stride_ple], non_blocking=True)
                bufs["pos_por_req"][:b_exec].copy_(bufs["h_pos_por_req"][:b_exec], non_blocking=True)
                if eh_temp_b1_prep and "params_amostragem_b1" in bufs and "h_params_amostragem_b1" in bufs:
                    bufs["params_amostragem_b1"].copy_(bufs["h_params_amostragem_b1"], non_blocking=True)
                    if "pp_lote_f32" in bufs and "h_pp_lote_f32" in bufs:
                        bufs["pp_lote_f32"][:1].copy_(bufs["h_pp_lote_f32"][:1], non_blocking=True)
                elif eh_temp_lote_prep:
                    if "params_amostragem_lote" in bufs and "h_params_amostragem_lote" in bufs:
                        bufs["params_amostragem_lote"][:b_exec].copy_(
                            bufs["h_params_amostragem_lote"][:b_exec], non_blocking=True
                        )
                    if "flags_vaga_lote" in bufs and "h_flags_vaga_lote" in bufs:
                        bufs["flags_vaga_lote"][:b_exec].copy_(
                            bufs["h_flags_vaga_lote"][:b_exec], non_blocking=True
                        )
                    if "pp_lote_f32" in bufs and "h_pp_lote_f32" in bufs:
                        bufs["pp_lote_f32"][:b_exec].copy_(
                            bufs["h_pp_lote_f32"][:b_exec], non_blocking=True
                        )
                bufs["mrope_delta"][:b_exec].copy_(bufs["h_mrope_delta"][:b_exec], non_blocking=True)
                if "slot_ids_lote" in bufs and "h_slot_ids_lote" in bufs:
                    bufs["slot_ids_lote"][:b_exec].copy_(bufs["h_slot_ids_lote"][:b_exec], non_blocking=True)
                bufs["ple_conv_ptrs"][:b_exec].copy_(bufs["h_ple_conv_ptrs"][:b_exec], non_blocking=True)
                bufs["gdn_conv_ptrs"][:, :b_exec].copy_(bufs["h_gdn_conv_ptrs"][:, :b_exec], non_blocking=True)
                bufs["gdn_s_ptrs"][:, :b_exec].copy_(bufs["h_gdn_s_ptrs"][:, :b_exec], non_blocking=True)
            if ptrs_cache is not None:
                for r_p, s_p in ptrs_sujas:
                    ptrs_cache[r_p] = s_p

            # A2: `eh_longo_target` é decidido no nível do lote (`max_pos_fim` do lote ativo) por desenho de bucket de
            # HIP Graph (igual ao Qwen4): requisições curtas no mesmo lote de uma requisição >2048 tokens usam o
            # caminho esparso Top-512 (indexer + radix + split-kv), com ordem aritmética distinta da atenção causal densa.
            eh_longo_target = 1 if max_pos_fim > LIMIAR_QSA_FLASH_CAUSAL else 0

            # 3b. Caminho Mega-Grafo Único `B=1` Greedy `T=4` MTP3 (1 replay + 1 único D2H sync de 32 B!).
            #     Na transição de `B=1` para outro slot ou `B > 1`, materializa `pend_mg` antes de sobrescrever `x_hc`.
            pend_mg = getattr(self, "_estado_megagrafo_b1_pendente", None)
            pends_lote_ant = getattr(self, "_estados_megagrafo_lote_pendentes", None)
            if pend_mg is not None and (b_exec != 1 or n_ativos != 1 or pend_mg[0] is not trabalhos[0].estado):
                self._materializar_estado_b1_se_pendente(pend_mg[0])
            if pends_lote_ant:
                slots_lote_ids = {int(tr.estado.slot_id) for tr in trabalhos if tr.estado is not None}
                for st_p, _row_p in list(pends_lote_ant):
                    if b_exec == 1 or int(st_p.slot_id) not in slots_lote_ids:
                        self._materializar_estado_b1_se_pendente(st_p)

        # 3b. Caminho Mega-Grafo Único `B=1` `T=4` MTP3 — Greedy (`poda2`) e `temp > 0` (Leviathan `δ = 0` em GPU)
        #     (1 replay + 1 único D2H sync de 32 B + overlap Host-GPU opcional!).
        eh_temp_mg_b1 = False
        if retomar_voo_modo in ("b1", "b1_temp"):
            exec_b1_ok = True
            eh_longo_draft_mg = eh_longo_draft_voo
            eh_temp_mg_b1 = retomar_voo_modo == "b1_temp"
        elif retomar_voo_modo is None:
            pos_b1_mg = int(trabalhos[0].pos_atual) if n_ativos == 1 else 0
            pos_d2_min_mg = min(self.contexto_max - 1, pos_b1_mg + 1 + 1)
            pos_d2_max_mg = min(self.contexto_max - 1, pos_b1_mg + T_PASSO_MTP + 1)
            eh_longo_draft_min_mg = 1 if (pos_d2_min_mg + 1) > LIMIAR_QSA_FLASH_CAUSAL else 0
            eh_longo_draft_max_mg = 1 if (pos_d2_max_mg + 1) > LIMIAR_QSA_FLASH_CAUSAL else 0
            eh_longo_draft_mg = eh_longo_draft_max_mg
            regime_mg = (eh_longo_target, eh_longo_draft_mg)
            lib_dec_mg = getattr(self, "_lib_flash_decode", None)
            temp_b1 = float(getattr(trabalhos[0], "temperatura", 0.0)) if n_ativos == 1 else 0.0
            top_p_b1 = float(getattr(trabalhos[0], "top_p", 0.95)) if n_ativos == 1 else 0.95
            pp_b1 = float(getattr(trabalhos[0], "presence_penalty", 0.0)) if n_ativos == 1 else 0.0
            tem_pp_hip_b1 = self._tem_presence_penalty_hip_flash()
            eh_temp_mg_b1 = bool((temp_b1 > 0.0 and top_p_b1 > 0.0) or pp_b1 != 0.0)
            base_megagrafo_b1 = (
                b_exec == 1
                and n_ativos == 1
                and (pp_b1 == 0.0 or tem_pp_hip_b1)
                and t_passo == T_PASSO_MTP
                and eh_longo_draft_min_mg == eh_longo_draft_max_mg
                and bool(getattr(self, "_usar_hipgraph_flash", False))
                and bool(getattr(self, "_flash_megagrafo_b1", False))
                and bufs.get("saida_megagrafo_b1") is not None
                and bufs.get("h_saida_megagrafo_b1") is not None
                and lib_dec_mg is not None
                and hasattr(lib_dec_mg, "mk_fn_empacotar_saida_megagrafo_b1")
            )
            if not eh_temp_mg_b1:
                elegivel_megagrafo_b1 = (
                    base_megagrafo_b1
                    and regime_mg not in getattr(self, "_megagrafo_b1_regimes_falhos", ())
                    and hasattr(lib_dec_mg, "mk_fn_verificar_greedy_preparar_draft_b1")
                )
                exec_b1_ok = bool(
                    elegivel_megagrafo_b1
                    and self._executar_megagrafo_b1_hipgraph_flash(eh_longo_target, eh_longo_draft_mg)
                )
            else:
                elegivel_megagrafo_b1_temp = (
                    base_megagrafo_b1
                    and bool(getattr(self, "_flash_megagrafo_b1_temp", True))
                    and regime_mg not in getattr(self, "_megagrafo_b1_temp_regimes_falhos", ())
                    and bufs.get("lm_logits_bf16") is not None
                    and bufs.get("lm_hist_bf16") is not None
                    and bufs.get("leviathan_scratch_b1") is not None
                    and bufs.get("params_amostragem_b1") is not None
                    and hasattr(lib_dec_mg, "mk_fn_lm_head_logits_bf16")
                    and hasattr(lib_dec_mg, "mk_fn_amostrar_leviathan_preparar_draft_b1")
                )
                exec_b1_ok = bool(
                    elegivel_megagrafo_b1_temp
                    and self._executar_megagrafo_b1_temp_hipgraph_flash(eh_longo_target, eh_longo_draft_mg)
                )
            if exec_b1_ok:
                self._materializar_estado_b1_se_pendente(descartar=True)
                bufs["h_saida_megagrafo_b1"].copy_(bufs["saida_megagrafo_b1"], non_blocking=True)
        else:
            exec_b1_ok = False
            eh_longo_draft_mg = 0

        if exec_b1_ok:
            self._consumir_pacote_mg_b1_e_overlap(
                trabalhos,
                drafts_por_req,
                eh_longo_target,
                eh_longo_draft_mg,
                permitir_overlap=permitir_overlap,
                consumir_padrao=consumir_padrao,
                eh_temp=eh_temp_mg_b1,
            )
            return

        # 3c. Caminho Mega-Grafo Único Batched `B in 2..8` `T=4` MTP3 — Greedy (`poda2`) e `temp > 0` / Misto
        #     (Leviathan `δ = 0` 100% GPU + 1 replay + 1 D2H <= 256 B + overlap Host-GPU!).
        eh_temp_mg_lote = False
        if retomar_voo_modo in ("lote", "lote_temp"):
            exec_lote_ok = True
            eh_longo_draft_lote = eh_longo_draft_voo
            eh_temp_mg_lote = retomar_voo_modo == "lote_temp"
        elif retomar_voo_modo is None:
            elegivel_megagrafo_lote = False
            eh_longo_draft_lote = 0
            lib_dec_mg = getattr(self, "_lib_flash_decode", None)
            algum_pp_lote = any(float(getattr(tr, "presence_penalty", 0.0)) != 0.0 for tr in trabalhos)
            tem_pp_hip_lote = self._tem_presence_penalty_hip_flash()
            eh_temp_mg_lote = bool(
                algum_pp_lote
                or any(
                    float(getattr(tr, "temperatura", 0.0)) > 0.0 and float(getattr(tr, "top_p", 0.95)) > 0.0
                    for tr in trabalhos
                )
            )
            base_megagrafo_lote = (
                2 <= b_exec <= 8
                and (not algum_pp_lote or tem_pp_hip_lote)
                and t_passo == T_PASSO_MTP
                and bool(getattr(self, "_usar_hipgraph_flash", False))
                and bool(getattr(self, "_flash_megagrafo_lote", False))
                and bufs.get("saida_megagrafo_lote") is not None
                and bufs.get("h_saida_megagrafo_lote") is not None
                and lib_dec_mg is not None
                and hasattr(lib_dec_mg, "mk_fn_empacotar_saida_megagrafo_batched")
            )
            if base_megagrafo_lote:
                todos_estaveis_fronteira = True
                max_pos_d_min_lote = max_pos_fim
                max_pos_d_max_lote = max_pos_fim
                for tr in trabalhos:
                    pos_tr = int(tr.pos_atual)
                    pd2_min = min(self.contexto_max - 1, pos_tr + 1 + 1)
                    pd2_max = min(self.contexto_max - 1, pos_tr + T_PASSO_MTP + 1)
                    if ((pd2_min + 1) > LIMIAR_QSA_FLASH_CAUSAL) != ((pd2_max + 1) > LIMIAR_QSA_FLASH_CAUSAL):
                        todos_estaveis_fronteira = False
                        break
                    max_pos_d_min_lote = max(max_pos_d_min_lote, pd2_min + 1)
                    max_pos_d_max_lote = max(max_pos_d_max_lote, pd2_max + 1)
                el_d_min_lote = 1 if max_pos_d_min_lote > LIMIAR_QSA_FLASH_CAUSAL else 0
                el_d_max_lote = 1 if max_pos_d_max_lote > LIMIAR_QSA_FLASH_CAUSAL else 0
                eh_longo_draft_lote = el_d_max_lote
                regime_lote = (int(b_exec), eh_longo_target, eh_longo_draft_lote)
                if not eh_temp_mg_lote:
                    elegivel_megagrafo_lote = (
                        todos_estaveis_fronteira
                        and el_d_min_lote == el_d_max_lote
                        and regime_lote not in getattr(self, "_megagrafo_lote_regimes_falhos", ())
                        and hasattr(lib_dec_mg, "mk_fn_verificar_greedy_preparar_draft_batched")
                    )
                else:
                    buf_logits = bufs.get("lm_logits_bf16")
                    buf_hist = bufs.get("lm_hist_bf16")
                    elegivel_megagrafo_lote = (
                        todos_estaveis_fronteira
                        and el_d_min_lote == el_d_max_lote
                        and bool(getattr(self, "_flash_megagrafo_lote_temp", True))
                        and regime_lote not in getattr(self, "_megagrafo_lote_temp_regimes_falhos", ())
                        and buf_logits is not None
                        and int(buf_logits.shape[0]) >= b_exec * T_PASSO_MTP
                        and buf_hist is not None
                        and int(buf_hist.shape[0]) >= b_exec * T_PASSO_MTP
                        and bufs.get("leviathan_scratch_lote") is not None
                        and bufs.get("params_amostragem_lote") is not None
                        and bufs.get("flags_vaga_lote") is not None
                        and hasattr(lib_dec_mg, "mk_fn_lm_head_logits_bf16")
                        and hasattr(lib_dec_mg, "mk_fn_amostrar_leviathan_preparar_draft_lote")
                    )
            if not eh_temp_mg_lote:
                exec_lote_ok = bool(
                    elegivel_megagrafo_lote
                    and self._executar_megagrafo_lote_hipgraph_flash(b_exec, eh_longo_target, eh_longo_draft_lote)
                )
            else:
                exec_lote_ok = bool(
                    elegivel_megagrafo_lote
                    and self._executar_megagrafo_lote_temp_hipgraph_flash(b_exec, eh_longo_target, eh_longo_draft_lote)
                )
            if exec_lote_ok:
                # Replay já sobrescreveu `x_hc` na GPU: descartamos imediatamente pendências antigas para
                # impedir que qualquer erro de validação D2H deixe ponteiro apontando para `x_hc` sobrescrito.
                self._materializar_estado_b1_se_pendente(descartar=True)
                refs_saida = bufs.get("refs_saida_mg_lote")
                if (
                    refs_saida is not None
                    and refs_saida[0] is bufs["h_saida_megagrafo_lote"]
                    and refs_saida[1] is bufs["saida_megagrafo_lote"]
                    and b_exec in bufs.get("views_h_saida_mg_lote", ())
                ):
                    bufs["views_h_saida_mg_lote"][b_exec].copy_(
                        bufs["views_saida_mg_lote"][b_exec], non_blocking=True
                    )
                else:
                    bufs["h_saida_megagrafo_lote"][:b_exec].copy_(
                        bufs["saida_megagrafo_lote"][:b_exec], non_blocking=True
                    )
        else:
            exec_lote_ok = False
            eh_longo_draft_lote = 0

        if exec_lote_ok:
            self._consumir_pacote_mg_lote_e_overlap(
                trabalhos,
                b_exec,
                drafts_por_req,
                eh_longo_target,
                eh_longo_draft_lote,
                permitir_overlap=permitir_overlap,
                consumir_padrao=consumir_padrao,
                eh_temp=eh_temp_mg_lote,
            )
            return

        # Caindo no caminho de 2 grafos (`target + draft`): materializa eventual pendência anterior antes de sobrescrever `x_hc`.
        self._materializar_estado_b1_se_pendente()

        # Garante captura dos grafos de draft elegíveis ANTES do replay do target (A8): se a captura sob demanda
        # do draft falhar com `FLASH_HIPGRAPH_EXIGIR=0`, recua o passo inteiro para `persistente.hsaco` sem
        # mutar estado nem derrubar clientes ativos.
        regimes_draft_pre = (eh_longo_target,)
        if (
            t_passo == T_PASSO_MTP
            and eh_longo_target == 0
            and (max_pos_fim + 2) > LIMIAR_QSA_FLASH_CAUSAL
        ):
            regimes_draft_pre = (0, 1)
        faltam_draft = [el_d for el_d in regimes_draft_pre if (b_exec, t_passo, el_d) not in self._hg_grafos_draft]
        if faltam_draft:
            bufs["np_aceitos"][:b_exec] = 1
            if t_passo == T_PASSO_MTP:
                bufs["np_ids_draft_sync"][:L] = 0
                for r_d in range(b_exec):
                    p_base_d = int(np_pos[r_d])
                    bufs["np_pos_draft_1"][r_d] = min(self.contexto_max - 1, p_base_d + 1)
                    bufs["np_pos_draft_2"][r_d] = min(self.contexto_max - 1, p_base_d + 2)
            if "h2d_dft_i32" in bufs:
                bufs["h2d_dft_i32"].copy_(bufs["h_h2d_dft_i32"], non_blocking=True)
            else:
                bufs["aceitos_por_req"][:b_exec].copy_(bufs["h_aceitos"][:b_exec], non_blocking=True)
                if t_passo == T_PASSO_MTP:
                    bufs["ids_draft_sync"][:L].copy_(bufs["h_ids_draft_sync"][:L], non_blocking=True)
                    bufs["pos_draft_1"][:b_exec].copy_(bufs["h_pos_draft_1"][:b_exec], non_blocking=True)
                    bufs["pos_draft_2"][:b_exec].copy_(bufs["h_pos_draft_2"][:b_exec], non_blocking=True)
            for el_d in faltam_draft:
                self._garantir_grafo_draft_hipgraph_flash(b_exec, t_passo, el_d)

        self._executar_target_hipgraph_flash(b_exec, t_passo, eh_longo_target)
        if t_passo == T_PASSO_LOOKUP_T8:
            self._passos_hipgraph_t8 += 1
            if propostas_t8 is not None:
                self._total_lookup_hits += sum(1 for p in propostas_t8 if len(p) >= 3)
        else:
            self._passos_por_bucket[b_exec] = self._passos_por_bucket.get(b_exec, 0) + 1
            self._passos_hipgraph_por_bucket[b_exec] = self._passos_hipgraph_por_bucket.get(b_exec, 0) + 1

        # 4. Lê argmax target (1 cópia D2H de `L` ints) somente se alguma faixa usa greedy; pula D2H+sync se todas são `temp > 0`.
        algum_greedy_2g = any(
            not (
                (float(getattr(tr, "temperatura", 0.0)) > 0.0 and float(getattr(tr, "top_p", 0.95)) > 0.0)
                or float(getattr(tr, "presence_penalty", 0.0)) != 0.0
            )
            for tr in trabalhos
        )
        if algum_greedy_2g:
            bufs["h_alvos_target"][:L].copy_(bufs["alvos_target"][:L], non_blocking=True)
            t.cuda.synchronize()
        np_alvos = bufs["np_alvos_target"]

        np_aceitos = bufs["np_aceitos"]
        np_ids_dsync = bufs["np_ids_draft_sync"]
        np_pos_d1 = bufs["np_pos_draft_1"]
        np_pos_d2 = bufs["np_pos_draft_2"]

        resultados_req: list[tuple[list[int], int, int]] = []
        max_pos_draft_fim = max_pos_fim
        for r, trab in enumerate(trabalhos):
            row0 = r * t_passo
            props = drafts_por_req[r]
            pp_r = float(getattr(trab, "presence_penalty", 0.0))
            if (trab.temperatura > 0.0 and trab.top_p > 0.0) or pp_r != 0.0:
                logits_t = t.nn.functional.linear(
                    bufs["mixed_final"][row0 : row0 + t_passo], self.pesos_gpu["lm_head.weight"]
                )
                tk_r = int(getattr(trab, "top_k", 0))
                mp_r = float(getattr(trab, "min_p", 0.0))
                if pp_r != 0.0:
                    novos_toks, nb = self._amostrar_especulativo_t4(
                        logits_t,
                        props,
                        trab.temperatura,
                        trab.top_p,
                        top_k=tk_r,
                        min_p=mp_r,
                        presence_penalty=pp_r,
                        tokens_vistos=trab.tokens_gerados_unicos,
                    )
                elif tk_r > 0 or mp_r > 0.0:
                    novos_toks, nb = self._amostrar_especulativo_t4(
                        logits_t, props, trab.temperatura, trab.top_p, top_k=tk_r, min_p=mp_r
                    )
                else:
                    novos_toks, nb = self._amostrar_especulativo_t4(logits_t, props, trab.temperatura, trab.top_p)
                aceitos = nb + 1
            else:
                alvos_r = [int(np_alvos[row0 + k]) for k in range(t_passo)]
                nb = 0
                for k_d, dk in enumerate(props):
                    if alvos_r[k_d] == dk:
                        nb = k_d + 1
                    else:
                        break
                aceitos = nb + 1
                novos_toks = alvos_r[:aceitos]

            resultados_req.append((novos_toks, nb, aceitos))
            if pp_r != 0.0 and trab.estado is not None:
                self._marcar_presenca_tokens_host_flash(trab.estado.slot_id, novos_toks)
            np_aceitos[r] = aceitos
            if t_passo == T_PASSO_MTP:
                for k_nt, tok_nt in enumerate(novos_toks):
                    tok_nt_i = int(tok_nt)
                    if tok_nt_i < 0 or tok_nt_i >= VOCAB_QWEN38:
                        raise ValueError(
                            f"token alvo[{k_nt}]={tok_nt_i} fora do intervalo [0, {VOCAB_QWEN38}) "
                            f"antes do H2D de ids_draft_sync"
                        )
                for k in range(T_PASSO_MTP):
                    np_ids_dsync[row0 + k] = novos_toks[k] if k < aceitos else novos_toks[-1]
                pos_d1 = min(self.contexto_max - 1, int(trab.pos_atual) + aceitos)
                pos_d2 = min(self.contexto_max - 1, int(trab.pos_atual) + aceitos + 1)
                np_pos_d1[r] = pos_d1
                np_pos_d2[r] = pos_d2
                max_pos_draft_fim = max(max_pos_draft_fim, pos_d2 + 1)

        for r in range(n_ativos, b_exec):
            row0 = r * t_passo
            np_aceitos[r] = 1
            if t_passo == T_PASSO_MTP:
                np_ids_dsync[row0 : row0 + T_PASSO_MTP] = 0
                np_pos_d1[r] = 1
                np_pos_d2[r] = 2

        # 5. Valida fail-loud `aceitos_por_req` em `[1, T]` antes do H2D e executa 1 replay do HIP Graph Draft.
        for r_val in range(b_exec):
            aceitos_r = int(np_aceitos[r_val])
            if not (1 <= aceitos_r <= t_passo):
                raise ValueError(
                    f"aceitos_por_req[{r_val}]={aceitos_r} fora da faixa válida [1, {t_passo}] antes do H2D"
                )
        if "h2d_dft_i32" in bufs:
            if t_passo == T_PASSO_MTP:
                bufs["h2d_dft_i32"].copy_(bufs["h_h2d_dft_i32"], non_blocking=True)
            else:
                bufs["aceitos_por_req"][:b_exec].copy_(bufs["h_aceitos"][:b_exec], non_blocking=True)
        else:
            bufs["aceitos_por_req"][:b_exec].copy_(bufs["h_aceitos"][:b_exec], non_blocking=True)
            if t_passo == T_PASSO_MTP:
                bufs["ids_draft_sync"][:L].copy_(bufs["h_ids_draft_sync"][:L], non_blocking=True)
                bufs["pos_draft_1"][:b_exec].copy_(bufs["h_pos_draft_1"][:b_exec], non_blocking=True)
                bufs["pos_draft_2"][:b_exec].copy_(bufs["h_pos_draft_2"][:b_exec], non_blocking=True)

        # A2: assim como no target, `eh_longo_draft` é decidido no nível do lote (`max_pos_draft_fim` do lote ativo)
        # por desenho de bucket de HIP Graph (igual ao Qwen4); requisições curtas no mesmo lote de uma requisição
        # >2048 tokens usam o caminho esparso Top-512 também no draft.
        eh_longo_draft = 1 if max_pos_draft_fim > LIMIAR_QSA_FLASH_CAUSAL else 0
        self._executar_draft_hipgraph_flash(b_exec, t_passo, eh_longo_draft)

        if t_passo == T_PASSO_MTP:
            bufs["h_out_drafts_3"].copy_(bufs["out_drafts_3"], non_blocking=True)
        t.cuda.synchronize()
        self._registrar_taps_mtp3_para_dflash2(
            trabalhos,
            b_exec,
            t_passo,
            [resultados_req[r][2] for r in range(len(trabalhos))],
            [int(trab.pos_atual) for trab in trabalhos],
        )
        np_drafts_3 = bufs["np_out_drafts_3"]
        buf_h_slots = getattr(self, "_buf_h_alvo_por_slot", None)

        # 6. Atualiza o estado canônico de cada slot e emite streaming para os clientes.
        for r, trab in enumerate(trabalhos):
            st = trab.estado
            assert st is not None
            novos_toks, nb, aceitos = resultados_req[r]
            props = drafts_por_req[r]
            pos_ant = int(trab.pos_atual)

            st.gdn_write_pos = 0
            st.num_accepted_prev = 1
            st._ple_ngram_sujo_hipgraph = True

            row0_h = r * t_passo
            row_ult = row0_h + (aceitos - 1)

            if t_passo == T_PASSO_LOOKUP_T8:
                if st.draft_pendente_pos is None:
                    st.draft_pendente_pos = pos_ant
                st.draft_pendente_h.append(bufs["x_hc"][row0_h : row0_h + aceitos].detach().clone())
                st.draft_pendente_ids.extend(int(tk) for tk in novos_toks)
                if len(st.draft_pendente_ids) >= LIMITE_DRAFT_PENDENTE_TOKENS:
                    self._sincronizar_draft_pendente(st)

            comprometidos = [int(trab.tok_atual)] + ([int(props[k]) for k in range(nb)] if nb > 0 else [])
            st.tokens_em_cache.extend(comprometidos)
            self._lookup_adicionar(st, comprometidos, registrar_compartilhado=False)
            self._acumular_lookup_compartilhado_trabalho(trab, comprometidos)

            self._total_passos_mtp += 1
            self._total_tokens_aceitos_mtp += aceitos
            trab.passos_mtp += 1
            trab.tokens_mtp += aceitos
            if t_passo == T_PASSO_LOOKUP_T8:
                self._total_passos_lookup_t8 += 1
                self._total_tokens_aceitos_lookup_t8 += aceitos
                trab.passos_lookup_t8 += 1
                trab.tokens_lookup_t8 += aceitos
            trab.soma_lote_exec += b_exec
            trab.pos_atual += aceitos
            if t_passo == T_PASSO_MTP and int(getattr(st, "draft_pos_sinc", -1)) == pos_ant:
                st.draft_pos_sinc = trab.pos_atual

            parou = self._consumir_lote_tokens_trabalho(trab, novos_toks)
            if not parou and (len(trab.gerados) >= trab.max_tokens or trab.pos_atual + T_PASSO_MTP > self.contexto_max):
                trab.motivo_fim = "max_tokens"
                parou = True

            if not parou:
                # Adia cópia D2D de `h_alvo_ultimo` até o passo terminal (elimina `B` `__amd_rocclr_copyBuffer`/passo
                # e impede reuso de `h_alvo_ultimo` obsoleto caso a requisição seja cancelada no meio da geração).
                st.h_alvo_ultimo = None
                trab.tok_atual = novos_toks[-1]
                prox_drafts = (
                    [int(np_drafts_3[k, r]) for k in range(PASSOS_DRAFT_MTP)]
                    if t_passo == T_PASSO_MTP
                    else [0] * PASSOS_DRAFT_MTP
                )
                trab.drafts = self._selecionar_drafts_com_lookup(st, trab.tok_atual, prox_drafts)
            else:
                if buf_h_slots is not None:
                    buf_slot = buf_h_slots[st.slot_id]
                    buf_slot.copy_(bufs["x_hc"][row_ult : row_ult + 1], non_blocking=True)
                    st.h_alvo_ultimo = buf_slot
                else:
                    st.h_alvo_ultimo = bufs["x_hc"][row_ult : row_ult + 1].detach().clone()
                trab.tok_atual = -1

    def _novo_uid_conversa_lookup(self) -> str:
        """Gera um identificador monotonicamente único por requisição para isolamento de sentinelas (A10).

        @return String única no formato `fn_<seq>`.
        @llmdoc Elimina colisões quando pedidos omitem `id` (evitando `"req_mi300"` repetido) ou reutilizam slots.
        """
        with self._cond_escalonador:
            self._seq_conversa_lookup += 1
            return f"fn_{self._seq_conversa_lookup}"

    def _acumular_lookup_compartilhado_trabalho(
        self,
        trab: _TrabalhoDecodificacao,
        tokens: list[int],
        *,
        forcar_flush: bool = False,
    ) -> None:
        """Acumula tokens gerados por requisição e envia blocos contíguos (`>= 32`) ao índice compartilhado (A9/A10).

        @param trab Trabalho em decodificação.
        @param tokens Novos tokens comprometidos neste passo (ou lista vazia no flush final).
        @param forcar_flush Se `True`, descarrega qualquer resíduo pendente ao encerrar a requisição.
        @return None
        @llmdoc Evita que o escalonamento concorrente `B=2/4/8` intercale 1..4 tokens de requisições diferentes
                inserindo sentinelas a cada passo: envia blocos contíguos `>= 32` tokens com `id_origem=None`
                (delimitados por sentinela `-1`) mantendo sobreposição de `LOOKUP_MAX_NGRAM - 1` tokens.
        """
        lookup_comp = getattr(self, "_lookup_compartilhado", None)
        if lookup_comp is None or self._fechado:
            trab.buf_lookup_compartilhado.clear()
            trab.sobreposicao_lookup_comp = 0
            return
        if tokens:
            trab.buf_lookup_compartilhado.extend(int(tk) for tk in tokens)
        bloco_min = 32
        sobreposicao = max(0, LOOKUP_MAX_NGRAM - 1)
        novos_acum = len(trab.buf_lookup_compartilhado) - trab.sobreposicao_lookup_comp
        if novos_acum <= 0:
            return
        if not forcar_flush and len(trab.buf_lookup_compartilhado) < bloco_min:
            return
        if forcar_flush and len(trab.buf_lookup_compartilhado) < LOOKUP_MIN_NGRAM:
            trab.buf_lookup_compartilhado.clear()
            trab.sobreposicao_lookup_comp = 0
            return
        bloco_enviar = list(trab.buf_lookup_compartilhado)
        if forcar_flush:
            trab.buf_lookup_compartilhado.clear()
            trab.sobreposicao_lookup_comp = 0
        else:
            cauda = bloco_enviar[-sobreposicao:] if sobreposicao > 0 else []
            trab.buf_lookup_compartilhado = list(cauda)
            trab.sobreposicao_lookup_comp = len(cauda)
        try:
            lookup_comp.registrar_assincrono(bloco_enviar, id_origem=None)
        except RuntimeError:
            pass

    def _lookup_adicionar(
        self,
        estado: EstadoSlotMI300,
        tokens: list[int],
        *,
        id_origem: str | int | None = None,
        registrar_compartilhado: bool = True,
    ) -> None:
        """Anexa tokens comprometidos ao índice local O(1) do slot e opcionalmente ao índice compartilhado.

        @param estado Slot ativo.
        @param tokens Lista de IDs recém-comprometidos no `tokens_em_cache` do slot.
        @param id_origem Identificador único da conversa (`None` força sentinela de isolamento).
        @param registrar_compartilhado Se `False`, atualiza apenas o índice local do slot (no decode concorrente
               `B>=1`, o envio compartilhado ocorre em blocos contíguos via `_acumular_lookup_compartilhado_trabalho`).
        @return None
        @llmdoc Mantém o índice C++ local em lockstep exato com `estado.tokens_em_cache` e alimenta em segundo
                plano o `IndiceLookupCompartilhadoCPU` sem fragmentar n-grams sob `B=2/4/8` (A9/A10).
        """
        if not tokens:
            return
        if self._lib_lookup is not None and estado.lookup_handle:
            n_tok = len(tokens)
            buf_c = estado.c_lookup_add
            if buf_c is not None and n_tok <= len(buf_c):
                for i_tk, tk in enumerate(tokens):
                    buf_c[i_tk] = int(tk)
                self._lib_lookup.mk_lookup_adicionar_lote(estado.lookup_handle, buf_c, n_tok)
            else:
                arr = None
                if tokens is estado.tokens_em_cache:
                    mv_cache = estado.obter_mv_tokens_em_cache()
                    if len(mv_cache) == n_tok:
                        arr = np.frombuffer(mv_cache, dtype=np.int32)
                if arr is None:
                    arr = np.asarray(tokens, dtype=np.int32)
                ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                self._lib_lookup.mk_lookup_adicionar_lote(estado.lookup_handle, ptr, int(arr.size))
        if not registrar_compartilhado:
            return
        lookup_comp = getattr(self, "_lookup_compartilhado", None)
        if lookup_comp is not None and not self._fechado:
            try:
                lookup_comp.registrar_assincrono(tokens, id_origem=id_origem)
            except RuntimeError:
                pass

    def _sincronizar_lookup_prefixo_slot(
        self,
        estado: EstadoSlotMI300,
        tokens: list[int],
        *,
        slot_src: EstadoSlotMI300 | None = None,
    ) -> None:
        """Sincroniza o índice C++ `IndiceLookupSufixo` do slot com `tokens` via truncamento `O(removidos)` ou clone `memcpy`.

        @param estado Slot destino cujo `lookup_handle` deve refletir exatamente `tokens`.
        @param tokens Sequência completa de tokens em cache restaurada/clonada no slot.
        @param slot_src Slot origem opcional em Fork H2H CoW para clonagem vetorial rápida quando `estado` estava vazio.
        @return None
        @llmdoc Elimina a re-indexação escalar `O(L)` (`~14..28 ms` por vaga sob `_trava_gpu`) em rollbacks
                `ckpt_prompt`/`ckpt_multi` (`mk_lookup_truncar_se_prefixo`, `~15 µs`) e em Fork H2H CoW
                (`mk_lookup_clonar_ate`, `~120 µs`), validando `100%` dos tokens por `memcmp` em C (`0-ULP`).
        """
        lib_lk = getattr(self, "_lib_lookup", None)
        if lib_lk is None or not estado.lookup_handle:
            return
        n_tok = len(tokens)
        if n_tok == 0:
            lib_lk.mk_lookup_limpar(estado.lookup_handle)
            return
        arr = None
        if tokens is estado.tokens_em_cache and hasattr(estado, "obter_mv_tokens_em_cache"):
            mv_cache = estado.obter_mv_tokens_em_cache()
            if len(mv_cache) == n_tok:
                arr = np.frombuffer(mv_cache, dtype=np.int32)
        if arr is None:
            arr = np.asarray(tokens, dtype=np.int32)
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        n_c = int(arr.size)
        fn_trunc = getattr(lib_lk, "mk_lookup_truncar_se_prefixo", None)
        if callable(fn_trunc) and int(fn_trunc(estado.lookup_handle, ptr, n_c)) == 1:
            return
        if (
            slot_src is not None
            and slot_src is not estado
            and getattr(slot_src, "lookup_handle", None)
        ):
            fn_clon = getattr(lib_lk, "mk_lookup_clonar_ate", None)
            if callable(fn_clon) and int(fn_clon(slot_src.lookup_handle, estado.lookup_handle, ptr, n_c)) == 1:
                return
        lib_lk.mk_lookup_limpar(estado.lookup_handle)
        lib_lk.mk_lookup_adicionar_lote(estado.lookup_handle, ptr, n_c)

    def _fork_destino_dispensa_salvar_ram_flash(
        self,
        estado_dst: EstadoSlotMI300,
        plano: _PlanoForkH2HMI300,
    ) -> bool:
        """Verifica se `estado_dst` já compartilha `[0, plano.pos_tokens)` com cauda descartada `< _min_tokens_tier2_salvar()`.

        @param estado_dst Slot livre prestes a receber `plano` via Fork H2H.
        @param plano Descritor do Fork H2H (`pos_tokens`, `ckpt`, `digest_midia`).
        @return `True` somente quando `estado_dst` começa pelo mesmo prefixo `[0, plano.pos_tokens)` e perderá menos de
                `_min_tokens_tier2_salvar()` tokens exclusivos na cauda (dispensando despejo redundante no Tier 2 RAM).
        @llmdoc Evita despejar centenas de MiB de páginas KV de cauda não-canônica por vaga em rajadas CoW multi-turno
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
        if not _prefixo_igual_rapido(estado_dst.tokens_em_cache, plano.ckpt.tokens, pos_f):
            return False
        if n_cp_dst > 0 and not _prefixo_igual_rapido(estado_dst.ckpt_prompt_tokens, plano.ckpt.tokens, pos_f):
            return False
        return True

    def _consultar_lookup_com_sufixo(
        self,
        estado: EstadoSlotMI300,
        tok_atual: int,
        sufixo_cache: Sequence[int] = (),
        *,
        max_k: int = PASSOS_DRAFT_MTP,
        nao_bloqueante: bool = False,
    ) -> list[int]:
        """Consulta até `max_k` rascunhos fortes (`>= LOOKUP_MIN_NGRAM`) lendo a cauda de `tokens_em_cache` + `sufixo_cache` sem copiar a lista inteira.

        @param estado Slot ativo cujo histórico (mais `sufixo_cache`) precede `tok_atual`.
        @param tok_atual Token âncora atual (posição `L`).
        @param sufixo_cache Tokens recém-comprometidos ainda não anexados a `estado.tokens_em_cache` (vazio no caso padrão).
        @param max_k Máximo de tokens propostos (`1..7`, padrão `3` para `T=4`).
        @return Lista de `0..max_k` IDs válidos no vocabulário (vazia se não houver casamento forte).
        @llmdoc Salto v17 (M1): permite consultar rascunhos k=3/k=7 no staging pré-replay sem mutar
                `estado.tokens_em_cache` nem copiar o histórico completo (fatia apenas os últimos
                `LOOKUP_CONTEXTO_JANELA` tokens), preservando 100% de paridade com `FLASH_OVERLAP_HOST_LOTE=0`.
        """
        k_lim = max(1, min(int(max_k), LOOKUP_K_MAX_T8))
        n_suf = len(sufixo_cache)
        n_cache_eff = len(estado.tokens_em_cache) + n_suf
        lib_lk = getattr(self, "_lib_lookup", None)
        if (
            lib_lk is not None
            and estado.lookup_handle
            and n_cache_eff >= LOOKUP_MIN_NGRAM
        ):
            estado.c_lookup_tam.value = 0
            n_prop = int(
                lib_lk.mk_lookup_consultar(
                    estado.lookup_handle,
                    int(tok_atual),
                    k_lim,
                    LOOKUP_MIN_NGRAM,
                    LOOKUP_MAX_NGRAM,
                    VOCAB_QWEN38,
                    estado.c_lookup_props,
                    ctypes.byref(estado.c_lookup_tam),
                )
            )
            if n_prop > 0 and int(estado.c_lookup_tam.value) >= LOOKUP_MIN_NGRAM:
                return [int(estado.c_lookup_props[i]) for i in range(min(n_prop, k_lim))]

        lookup_comp = getattr(self, "_lookup_compartilhado", None)
        if lookup_comp is not None and n_cache_eff >= (LOOKUP_MIN_NGRAM - 1):
            jan = LOOKUP_CONTEXTO_JANELA
            if n_suf == 0:
                contexto_janela = estado.tokens_em_cache[-jan:]
            elif n_suf >= jan:
                contexto_janela = list(sufixo_cache[-jan:])
            else:
                falta = jan - n_suf
                cache_toks = estado.tokens_em_cache
                contexto_janela = (
                    (cache_toks[-falta:] + list(sufixo_cache)) if cache_toks else list(sufixo_cache)
                )
            if hasattr(lookup_comp, "consultar_contexto_k"):
                props_comp, ng_comp = lookup_comp.consultar_contexto_k(
                    contexto_janela + [int(tok_atual)],
                    max_k=k_lim,
                    min_ngram=LOOKUP_MIN_NGRAM,
                )
            else:
                try:
                    props_comp, ng_comp = lookup_comp.consultar_k(
                        int(tok_atual),
                        max_k=k_lim,
                        min_ngram=LOOKUP_MIN_NGRAM,
                        max_ngram=max(LOOKUP_MIN_NGRAM, len(contexto_janela) + 1),
                        contexto=contexto_janela,
                        vocab=VOCAB_QWEN38,
                        nao_bloqueante=nao_bloqueante,
                    )
                except TypeError:
                    props_comp, ng_comp = lookup_comp.consultar_k(
                        int(tok_atual),
                        max_k=k_lim,
                        min_ngram=LOOKUP_MIN_NGRAM,
                        max_ngram=max(LOOKUP_MIN_NGRAM, len(contexto_janela) + 1),
                        contexto=contexto_janela,
                        vocab=VOCAB_QWEN38,
                    )
            if (
                props_comp
                and int(ng_comp) >= LOOKUP_MIN_NGRAM
                and all(0 <= int(tk) < VOCAB_QWEN38 for tk in props_comp)
            ):
                return [int(tk) for tk in props_comp[:k_lim]]
        return []

    def _consultar_lookup_k(
        self,
        estado: EstadoSlotMI300,
        tok_atual: int,
        *,
        max_k: int = LOOKUP_K_MAX_T8,
    ) -> list[int]:
        """Consulta até `max_k` rascunhos fortes (`>= LOOKUP_MIN_NGRAM`) no índice local do slot ou no compartilhado.

        @param estado Slot ativo cujo histórico precede `tok_atual`.
        @param tok_atual Token âncora atual (posição `L`).
        @param max_k Máximo de tokens propostos (`1..7`, padrão `7` para `T=8`).
        @return Lista de `0..max_k` IDs válidos no vocabulário (vazia se não houver casamento forte).
        @llmdoc Consulta primeiro o índice C++ local (`< 2 µs`); em miss, consulta o `IndiceLookupCompartilhadoCPU`
                com a janela de contexto dos últimos `8` tokens + `[tok_atual]`.
        """
        return self._consultar_lookup_com_sufixo(estado, tok_atual, (), max_k=max_k)

    def _selecionar_drafts_com_lookup(
        self, estado: EstadoSlotMI300, tok_atual: int, drafts_mtp: list[int]
    ) -> list[int]:
        """Substitui `drafts_mtp` pelos 3 tokens do Prompt/Suffix Lookup (local ou compartilhado) quando há casamento forte (`>= 5` tokens).

        @param estado Slot ativo cujo histórico precede `tok_atual` (usa buffers ctypes próprios do slot — A19).
        @param tok_atual Token âncora atual (posição `L`).
        @param drafts_mtp Lista `[d1, d2, d3]` proposta pelo MTP3 da GPU.
        @return Lista `[d1, d2, d3]` a ser verificada pelo target em `T=4` (distribuição 100% exata).
        @llmdoc Reutiliza `_consultar_lookup_k(..., max_k=3)` preservando 100% o contrato de `T=4`.
        """
        props = self._consultar_lookup_k(estado, tok_atual, max_k=PASSOS_DRAFT_MTP)
        if len(props) == PASSOS_DRAFT_MTP:
            self._total_lookup_hits += 1
            return props
        return drafts_mtp

    def _selecionar_slot_livre(
        self,
        prompt_ids: list[int],
        resetar_sempre: bool,
        digest_midia: bytes = b"",
        *,
        faixas_midias: Sequence[tuple[int, int, bytes]] = (),
    ) -> tuple[EstadoSlotMI300, int, bool] | None:
        """Escolhe o melhor slot ocioso (HBM3 direto, multi-ckpt `16k`, Fork H2H concorrente, Tier 2 RAM ou LRU).

        @param prompt_ids Lista de IDs do prompt.
        @param resetar_sempre Se True (provas reprodutíveis), não reaproveita prefixo e usa o slot LRU.
        @param digest_midia Digest BLAKE2b de 16 bytes das mídias do prompt completo (`b""` em texto puro).
        @param faixas_midias Faixas `(pos_ini, pos_fim, registro_blake2b)` das mídias em `prompt_ids` para
               comparação por prefixo `[0, P)` sem invalidar o cache ao anexar novas imagens em turnos seguintes.
        @return Tupla `(slot, tokens_reaproveitados, restaurar_ckpt_prompt)` ou None se todos ocupados.
        @llmdoc Avalia, em ordem de maior prefixo comum:
                1. Hit direto em slot ocioso (`tokens_em_cache`, `ckpt_prompt_tokens` ou `ckpts_prefixo` 16k);
                2. Fork H2H a partir de `ckpts_prefixo` 16k ou `ckpt_prompt_tokens` de slots ocupados (ou de
                   outro slot ocioso preservando seu sufixo);
                3. Cache Tier 2 RAM sempre que possuir prefixo em texto puro estritamente maior que `melhor_hbm3`.
                Planos de multi-ckpt, Fork H2H ou Tier 2 ficam anexados em `slot.{ckpt_pos,fork_h2h,entrada_ram}_pendente`
                preservando 100% a assinatura de retorno `(slot, reaproveitados, usar_ckpt_prompt)`.
        """
        livres = [st for st in self._slots if not st.ocupado]
        if not livres:
            return None
        if not resetar_sempre:
            melhor_slot: EstadoSlotMI300 | None = None
            melhor_pref = 0
            modo_direto = ""  # "cache" | "ckpt_prompt" | "ckpt_multi"
            pos_ckpt_direto: int | None = None

            # Candidato de Fork H2H: (slot_origem, pos_tokens, ckpt_ou_None, digest_prefixo, mrope_delta)
            melhor_fork: tuple[EstadoSlotMI300, int, CheckpointPrefixoMI300 | None, bytes, int] | None = None
            melhor_pref_fork = 0

            n_prompt = len(prompt_ids)
            mv_prompt: memoryview | None = None
            if n_prompt > 0:
                try:
                    mv_prompt = memoryview(array.array("I", prompt_ids))
                except (OverflowError, TypeError, ValueError):
                    mv_prompt = None
            cache_dig_prefixo: dict[int, bytes | None] = {}
            min_cache_livre = min(len(s_l.tokens_em_cache) for s_l in livres)

            def _digest_prefixo(pos: int) -> bytes | None:
                if pos not in cache_dig_prefixo:
                    cache_dig_prefixo[pos] = digest_midias_ate(faixas_midias, pos, digest_midia)
                return cache_dig_prefixo[pos]

            for st in livres:
                cache = st.tokens_em_cache
                n_cache = len(cache)
                if (
                    n_cache > melhor_pref
                    and st.h_alvo_ultimo is not None
                    and n_prompt > n_cache
                ):
                    dig_c = _digest_prefixo(n_cache)
                    if dig_c is not None and st.digest_midia == dig_c and _prefixo_igual_rapido(prompt_ids, cache, n_cache):
                        melhor_pref = n_cache
                        melhor_slot = st
                        modo_direto = "cache"
                        pos_ckpt_direto = None

                ckpt_toks = st.ckpt_prompt_tokens
                n_cp = len(ckpt_toks)
                if (
                    n_cp > melhor_pref
                    and st.ckpt_prompt_h_alvo is not None
                    and st.ckpt_prompt_estados is not None
                    and n_prompt > n_cp
                ):
                    dig_cp = _digest_prefixo(n_cp)
                    if (
                        dig_cp is not None
                        and st.ckpt_prompt_digest_midia == dig_cp
                        and _prefixo_igual_rapido(prompt_ids, ckpt_toks, n_cp)
                    ):
                        melhor_pref = n_cp
                        melhor_slot = st
                        modo_direto = "ckpt_prompt"
                        pos_ckpt_direto = None

                ckpts_st = getattr(st, "ckpts_prefixo", None)
                if ckpts_st and (len(livres) == 1 or min_cache_livre > 0):
                    draft_sinc = int(getattr(st, "draft_pos_sinc", 0))
                    for pos_c, ckpt in sorted(ckpts_st.items(), key=lambda par: par[0], reverse=True):
                        if len(livres) > 1 and pos_c > min_cache_livre:
                            continue
                        empate_lru_multi = (
                            pos_c == melhor_pref
                            and modo_direto == "ckpt_multi"
                            and melhor_slot is not None
                            and st.ultimo_acesso < melhor_slot.ultimo_acesso
                        )
                        if pos_c < melhor_pref or (pos_c == melhor_pref and not empate_lru_multi):
                            break
                        n_pags_c = (pos_c + PAGINA_QSA - 1) // PAGINA_QSA
                        if (
                            n_prompt > pos_c
                            and not ckpt.invalidado
                            and ckpt.estados_cpu
                            and ckpt.h_alvo is not None
                            and draft_sinc >= pos_c
                            and 0 < n_pags_c <= len(st.paginas)
                        ):
                            dig_m = _digest_prefixo(pos_c)
                            if (
                                dig_m is not None
                                and ckpt.digest_midia == dig_m
                                and _prefixo_igual_rapido(
                                    prompt_ids,
                                    ckpt.tokens,
                                    pos_c,
                                    mv_prompt=mv_prompt,
                                    mv_alvo=ckpt.obter_mv_tokens() if mv_prompt is not None else None,
                                )
                            ):
                                melhor_pref = pos_c
                                melhor_slot = st
                                modo_direto = "ckpt_multi"
                                pos_ckpt_direto = pos_c
                                break

            # Busca Fork H2H em TODOS os slots (inclusive ocupados em decode!) nas fronteiras 16k e `ckpt_prompt`.
            for st_src in self._slots:
                draft_sinc_src = int(getattr(st_src, "draft_pos_sinc", 0))
                ckpts_src = getattr(st_src, "ckpts_prefixo", None)
                if ckpts_src and (st_src.ocupado or len(livres) >= 2):
                    for pos_c, ckpt in sorted(ckpts_src.items(), key=lambda par: par[0], reverse=True):
                        if pos_c <= melhor_pref_fork:
                            break
                        n_pags_c = (pos_c + PAGINA_QSA - 1) // PAGINA_QSA
                        if (
                            n_prompt > pos_c
                            and pos_c % PAGINA_QSA == 0
                            and not ckpt.invalidado
                            and ckpt.estados_cpu
                            and ckpt.h_alvo is not None
                            and draft_sinc_src >= pos_c
                            and 0 < n_pags_c <= len(st_src.paginas)
                        ):
                            dig_m = _digest_prefixo(pos_c)
                            if (
                                dig_m is not None
                                and ckpt.digest_midia == dig_m
                                and _prefixo_igual_rapido(
                                    prompt_ids,
                                    ckpt.tokens,
                                    pos_c,
                                    mv_prompt=mv_prompt,
                                    mv_alvo=ckpt.obter_mv_tokens() if mv_prompt is not None else None,
                                )
                            ):
                                melhor_pref_fork = pos_c
                                melhor_fork = (st_src, pos_c, ckpt, ckpt.digest_midia, int(ckpt.mrope_delta))
                                break

                pos_cp = len(st_src.ckpt_prompt_tokens)
                if (
                    st_src.ocupado
                    and pos_cp > melhor_pref_fork
                    and n_prompt > pos_cp
                    and pos_cp % PAGINA_QSA == 0
                    and st_src.ckpt_prompt_estados is not None
                    and st_src.ckpt_prompt_h_alvo is not None
                    and draft_sinc_src >= pos_cp
                    and 0 < (pos_cp // PAGINA_QSA) <= len(st_src.paginas)
                ):
                    dig_cp = _digest_prefixo(pos_cp)
                    if (
                        dig_cp is not None
                        and st_src.ckpt_prompt_digest_midia == dig_cp
                        and _prefixo_igual_rapido(prompt_ids, st_src.ckpt_prompt_tokens, pos_cp)
                    ):
                        melhor_pref_fork = pos_cp
                        melhor_fork = (
                            st_src,
                            pos_cp,
                            None,
                            st_src.ckpt_prompt_digest_midia,
                            int(st_src.ckpt_prompt_mrope_delta),
                        )

            melhor_hbm3 = max(melhor_pref, melhor_pref_fork)

            # Consulta Tier 2 RAM quando não há hit HBM3 OU quando o Tier 2 possui prefixo estritamente maior
            # em texto puro (`_digest_prefixo(len(cand_ram.tokens)) == b""`, inclusive quando o novo turno anexou
            # uma imagem somente após o prefixo em texto puro!).
            entrada_ram: EntradaPrefixoRAM | None = None
            cache_ram_fn = getattr(self, "_cache_ram_habilitado", None)
            if callable(cache_ram_fn) and cache_ram_fn():
                cache_ram_obj = getattr(self, "_cache_ram", None)
                deve_consultar_ram = melhor_hbm3 == 0
                if not deve_consultar_ram and isinstance(cache_ram_obj, CachePrefixoTier2RAM):
                    with cache_ram_obj._trava:
                        deve_consultar_ram = any(
                            melhor_hbm3 < tam_r < n_prompt for tam_r in cache_ram_obj._contagem_tamanhos
                        )
                elif not deve_consultar_ram and cache_ram_obj is not None:
                    deve_consultar_ram = True
                if deve_consultar_ram and cache_ram_obj is not None:
                    try:
                        cand_ram = cache_ram_obj.buscar_melhor_prefixo(
                            prompt_ids,
                            min_tokens=melhor_hbm3,
                            contar_miss=(melhor_hbm3 == 0),
                        )
                    except TypeError:
                        cand_ram = cache_ram_obj.buscar_melhor_prefixo(prompt_ids)
                    if (
                        cand_ram is not None
                        and melhor_hbm3 < len(cand_ram.tokens) < n_prompt
                        and getattr(cand_ram, "h_alvo_ultimo", None) is not None
                        and _digest_prefixo(len(cand_ram.tokens)) == b""
                    ):
                        entrada_ram = cand_ram

            if entrada_ram is not None:
                escolhido = min(livres, key=lambda st: st.ultimo_acesso)
                self._liberar_plano_fork_pendente(escolhido)
                escolhido.ocupado = True
                escolhido.ultimo_acesso = time.monotonic()
                escolhido.ckpt_pos_pendente = None
                escolhido.entrada_ram_pendente = entrada_ram
                return escolhido, len(entrada_ram.tokens), False

            if melhor_pref > 0 and melhor_pref >= melhor_pref_fork and melhor_slot is not None:
                self._liberar_plano_fork_pendente(melhor_slot)
                melhor_slot.ocupado = True
                melhor_slot.ultimo_acesso = time.monotonic()
                melhor_slot.entrada_ram_pendente = None
                melhor_slot.ckpt_pos_pendente = pos_ckpt_direto if modo_direto == "ckpt_multi" else None
                return melhor_slot, melhor_pref, modo_direto == "ckpt_prompt"

            if melhor_fork is not None and melhor_pref_fork > 0:
                st_src, pos_f, ckpt_f, dig_f, mrope_f = melhor_fork
                if ckpt_f is None:
                    assert st_src.ckpt_prompt_estados is not None
                    ckpt_f = CheckpointPrefixoMI300(
                        pos_tokens=pos_f,
                        tokens=list(st_src.ckpt_prompt_tokens),
                        estados_cpu=dict(st_src.ckpt_prompt_estados),
                        h_alvo=st_src.ckpt_prompt_h_alvo,
                        digest_midia=dig_f,
                        mrope_delta=int(mrope_f),
                        evento_copia=st_src.ckpt_prompt_evento,
                        pos_prefill_puro=int(getattr(st_src, "ckpt_prompt_pos_prefill_puro", 0)),
                        tag_prefill_puro=str(getattr(st_src, "ckpt_prompt_tag_prefill_puro", "") or ""),
                    )
                livres_dst = [st for st in livres if st is not st_src] or livres
                escolhido = min(livres_dst, key=lambda st: st.ultimo_acesso)
                self._liberar_plano_fork_pendente(escolhido)
                escolhido.ocupado = True
                escolhido.ultimo_acesso = time.monotonic()
                escolhido.ckpt_pos_pendente = None
                escolhido.entrada_ram_pendente = None
                n_pags_f = (pos_f + PAGINA_QSA - 1) // PAGINA_QSA
                ckpt_f.em_uso_fork += 1
                escolhido.fork_h2h_pendente = _PlanoForkH2HMI300(
                    slot_origem=st_src,
                    geracao_origem=int(getattr(st_src, "geracao", 0)),
                    pos_tokens=pos_f,
                    num_paginas=n_pags_f,
                    paginas_origem_snapshot=tuple(st_src.paginas[:n_pags_f]),
                    ckpt=ckpt_f,
                    digest_midia=dig_f,
                    mrope_delta=int(mrope_f),
                )
                return escolhido, pos_f, False

        escolhido = min(livres, key=lambda st: st.ultimo_acesso)
        self._liberar_plano_fork_pendente(escolhido)
        escolhido.ocupado = True
        escolhido.ultimo_acesso = time.monotonic()
        escolhido.ckpt_pos_pendente = None
        escolhido.entrada_ram_pendente = None
        return escolhido, 0, False

    def _escolher_bucket_lote(self, n_ativos: int) -> int:
        """Escolhe o menor bucket capturado `B in self._buckets` tal que `B >= n_ativos`.

        @param n_ativos Quantidade de requisições atualmente decodificando em paralelo (`1..self.vagas`).
        @return Bucket `B` (`1, 2, 4` ou `8`).
        @throws ValueError Se `n_ativos < 1` ou exceder `self._buckets[-1]`.
        @llmdoc Minimiza padding: 1 usuário -> B=1, 2 -> B=2, 3..4 -> B=4, 5..8 -> B=8.
        """
        for b in self._buckets:
            if b >= n_ativos:
                return b
        raise ValueError(f"n_ativos={n_ativos} fora dos buckets capturados {self._buckets}")

    def _falhar_trabalho(
        self,
        trab: _TrabalhoDecodificacao,
        mensagem: str,
        *,
        resetar_slot: bool = True,
    ) -> None:
        """Encerra um único trabalho com evento de erro explícito + sentinela `None` e libera seu slot.

        @param trab Trabalho a ser encerrado com falha.
        @param mensagem Texto de erro a emitir ao consumidor.
        @param resetar_slot Se True, zera o slot e devolve suas páginas QSA ao pool livre.
        @return None
        @llmdoc Isola falhas individuais (como esgotamento de páginas QSA — A14) sem afetar demais trabalhos do lote.
                Idempotente (revisão #3): se o trabalho já foi encerrado (`_encerrado=True` ou `estado is None and
                tok_atual < 0`), retorna sem emitir erro/sentinela duplicados em `fila_saida`.
        """
        if (
            getattr(trab, "_sentinel_emitido", False)
            or getattr(trab, "_encerrado", False)
            or (trab.estado is None and int(getattr(trab, "tok_atual", 0)) < 0)
        ):
            return
        log_fn = getattr(self, "_log", None)
        if callable(log_fn):
            tb_txt = traceback.format_exc() if sys.exc_info()[0] is not None else ""
            if tb_txt and tb_txt.strip() != "NoneType: None":
                log_fn(f"[motor] Falha no trabalho req={trab.id_req}: {mensagem}\n{tb_txt.rstrip()}")
            else:
                log_fn(f"[motor] Falha no trabalho req={trab.id_req}: {mensagem}")
        try:
            try:
                self._acumular_lookup_compartilhado_trabalho(trab, [], forcar_flush=True)
            except Exception:
                pass
            st = trab.estado
            if st is not None:
                try:
                    self._materializar_estado_b1_se_pendente(st, descartar=True)
                except Exception as exc:
                    log_fn = getattr(self, "_log", None)
                    if callable(log_fn):
                        log_fn(
                            f"[motor] Aviso: falha ao descartar estado pendente B=1 do slot {st.slot_id} "
                            f"em _falhar_trabalho ({type(exc).__name__}: {exc})"
                        )
                if resetar_slot:
                    try:
                        self._resetar_estado_slot(st, salvar_em_ram=False)
                    except Exception:
                        pass
                st.ultimo_acesso = time.monotonic()
                st.ocupado = False
                trab.estado = None
        finally:
            trab.tok_atual = -1
            if not getattr(trab, "_sentinel_emitido", False):
                trab.fila_saida.put({"tipo": "erro", "mensagem": mensagem})
                trab.fila_saida.put(None)
                trab._sentinel_emitido = True
            trab._encerrado = True

    @staticmethod
    def _gdn_snaps_cap_flash(bufs: dict[str, Any], T: int) -> tuple[int, int]:
        """Calcula `(b_cap_gdn, t_cap_gdn)` compatível com o stride `s_snaps_all.shape[1]` (`24` ou `32`).

        @param bufs Dicionário `_hg_bufs` contendo `"s_snaps_all"`.
        @param T Largura do bloco (`4` para MTP3 ou `8` para T=8 / DFlash2).
        @return Tupla `(b_cap_gdn, t_cap_gdn)` garantindo `b_cap_gdn * t_cap_gdn == s_snaps_all.shape[1]`.
        @llmdoc Com `FLASH_DFLASH2=0`, `s_snaps_all.shape[1] == 24` -> `(8, 3)` em `T=4` e `(3, 8)` em `T=8` (bit-idêntico).
                Com `FLASH_DFLASH2=1`, `s_snaps_all.shape[1] == 32` -> `(8, 4)` em `T=4` e `(4, 8)` em `T=8` (`B=4, T=8`!).
        """
        s_snaps = bufs.get("s_snaps_all")
        n_snaps = int(s_snaps.shape[1]) if (s_snaps is not None and getattr(s_snaps, "ndim", 0) >= 2) else 24
        if int(T) == T_PASSO_MTP:
            if n_snaps >= 32:
                return 8, 4
            return 8, 3
        if n_snaps >= 32:
            return 4, 8
        return 3, 8

    def _inicializar_dflash2_flash(
        self,
        *,
        motor_dflash2: Any = None,
        caminho_checkpoint: str | Path | None = None,
    ) -> None:
        """Inicializa `MotorRascunhoDFlash2HIP` opt-in (`FLASH_DFLASH2=1`) compartilhando `embed_tokens` e `lm_head`.

        @param motor_dflash2 Instância pré-construída (opcional para testes CPU sem checkpoint/GPU).
        @param caminho_checkpoint Caminho do checkpoint DFlash2 (padrão `FLASH_DFLASH2_PATH` ou `PASTA_DFLASH2_FLASH_PADRAO`).
        @return None
        @llmdoc Zero duplicação de VRAM: vincula `pesos_gpu["model.embed_tokens.weight"]` e `pesos_gpu["lm_head.weight"]`
                diretamente ao `MotorRascunhoDFlash2HIP` (com `max_vagas = self.vagas + 1` para vaga pad dedicada),
                aloca `dflash2_taps_alvo [32, 5*2560]` (~800 KiB) para `hc_mean` em `(5, 15, 25, 35, 45)` e suporta
                `T=8` em `B <= 4` (`L <= 32`, `b_cap_gdn = 4`) no Mega-Grafo único DFlash2. Quando `FLASH_DFLASH2=0`,
                este método nunca é chamado.
        """
        from redline.engine.dflash2_draft import MotorRascunhoDFlash2HIP, resolver_verificador_dflash2

        t = self.torch
        self._dflash2_verificador = resolver_verificador_dflash2()
        self._dflash2_max_b = _ler_dflash2_max_b_flash()
        self._dflash2_al_min = _ler_dflash2_al_min_flash()
        _, self._dflash2_sonda_rapida_1passo = _resolver_flags_dflash2_flash_env()
        self._dflash2_razao_mtp3 = _ler_dflash2_razao_mtp3()
        self._dflash2_al_piso_relativo = _ler_dflash2_al_piso_relativo()
        self._dflash2_histerese_passos_min = _ler_dflash2_histerese_passos_min()
        self._dflash2_overlap_host = _ler_dflash2_overlap_host()
        self._dflash2_rehabilitar_cooldown_base = _ler_dflash2_rehabilitar_cooldown_base()
        self._dflash2_rehabilitar_cooldown_max = _ler_dflash2_rehabilitar_cooldown_max()
        self._dflash2_rehabilitar_sonda_passos = _ler_dflash2_rehabilitar_sonda_passos()
        self._dflash2_min_novos_reativar = _ler_dflash2_min_novos_reativar()
        if not hasattr(self, "_dflash2_mtp3_ema_temp"):
            self._dflash2_mtp3_ema_temp = DFLASH2_MTP3_EMA_INICIAL
        if not hasattr(self, "_dflash2_mtp3_obs_temp"):
            self._dflash2_mtp3_obs_temp = 0
        if not hasattr(self, "_dflash2_taps_pend_slots"):
            self._dflash2_taps_pend_slots = {}
        if not hasattr(self, "_total_passos_dflash2_rebaixado_histerese"):
            self._total_passos_dflash2_rebaixado_histerese = 0
        if not hasattr(self, "_total_slots_dflash2_rebaixados_histerese"):
            self._total_slots_dflash2_rebaixados_histerese = 0
        if not hasattr(self, "_total_repromocoes_dflash2"):
            self._total_repromocoes_dflash2 = 0
        if not hasattr(self, "_total_repromocoes_dflash2_sucesso"):
            self._total_repromocoes_dflash2_sucesso = 0
        if not hasattr(self, "_total_taps_ressinc_dflash2"):
            self._total_taps_ressinc_dflash2 = 0
        if not hasattr(self, "_total_rewinds_dflash2"):
            self._total_rewinds_dflash2 = 0
        if not hasattr(self, "_total_reativacoes_curtas_dflash2"):
            self._total_reativacoes_curtas_dflash2 = 0
        if not hasattr(self, "_passos_overlap_dflash2"):
            self._passos_overlap_dflash2 = 0
        emb_w = self.pesos_gpu["model.embed_tokens.weight"]
        lm_w = self.pesos_gpu["lm_head.weight"]
        disp = emb_w.device

        poda2_pesos: dict[str, Any] | None = None
        if (
            bool(getattr(self, "_flash_hipgraph_poda2", True))
            and "lm_head.poda.q8" in self.pesos_gpu
            and "lm_head.poda.escala" in self.pesos_gpu
            and "lm_head.poda.cota" in self.pesos_gpu
        ):
            poda2_pesos = {
                "w_q8": self.pesos_gpu["lm_head.poda.q8"],
                "w_escala": self.pesos_gpu["lm_head.poda.escala"],
                "w_cota": self.pesos_gpu["lm_head.poda.cota"],
                "layout_q8": 1,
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
                    layout_q8=1,
                    peso_lm_head_ref=lm_w,
                )
            elif hasattr(motor_df, "desvincular_poda2_lm_head"):
                motor_df.desvincular_poda2_lm_head()
        else:
            from redline.engine.dflash2_draft import resolver_caminho_checkpoint_dflash2

            if caminho_checkpoint is not None:
                pasta_df = Path(caminho_checkpoint)
            elif os.environ.get("FLASH_DFLASH2_PATH", "").strip():
                pasta_df = Path(os.environ["FLASH_DFLASH2_PATH"].strip())
            else:
                try:
                    pasta_df = resolver_caminho_checkpoint_dflash2("flash")
                except FileNotFoundError:
                    pasta_df = PASTA_DFLASH2_FLASH_PADRAO
            motor_df = MotorRascunhoDFlash2HIP.de_checkpoint(
                pasta_df,
                max_vagas=self.vagas + 1,
                max_taps_passo=T_PASSO_LOOKUP_T8,
                dispositivo=disp,
                pasta_core=self.pasta_core,
                peso_embed_tokens=emb_w,
                peso_lm_head=lm_w,
                poda2_pesos=poda2_pesos,
            )

        self._dflash2_motor = motor_df
        self._dflash2_camadas = tuple(
            int(c) for c in motor_df.config.camadas_captura_efetivas(eh_qwen4=False, modo_tap="hc_mean")
        )
        self._dflash2_mapa_camadas = {c: idx for idx, c in enumerate(self._dflash2_camadas)}
        with t.inference_mode(False), t.no_grad():
            taps_buf = t.empty((MAX_L_DEC_FLASH, int(motor_df.dim_ctx)), dtype=t.bfloat16, device=disp)
            pos_df_buf = t.zeros((max(int(self.vagas), 1),), dtype=t.int32, device=disp)
        self._buf_dflash2_taps_alvo = taps_buf
        self._buf_dflash2_pos_atual = pos_df_buf
        if getattr(self, "_hg_bufs", None) is not None:
            self._hg_bufs["dflash2_taps_alvo"] = taps_buf
            self._hg_bufs["dflash2_pos_atual"] = pos_df_buf
        self._hg_grafos_megagrafo_dflash2 = {}
        self._dflash2_staging = {}
        self._total_passos_megagrafo_dflash2 = 0
        self._usar_dflash2 = True
        log_fn = getattr(self, "_log", None)
        if callable(log_fn):
            s_snaps_ref = self._hg_bufs.get("s_snaps_all") if isinstance(getattr(self, "_hg_bufs", None), dict) else None
            n_snaps_log = (
                "replay"
                if self._usar_gdn_replay_flash()
                else (int(s_snaps_ref.shape[1]) if (s_snaps_ref is not None and getattr(s_snaps_ref, "ndim", 0) >= 2) else 24)
            )
            log_fn(
                f"[motor] DFlash2 Mega-Grafo HIP ativado (opt-in): camadas hc_mean={self._dflash2_camadas}, "
                f"verificador={self._dflash2_verificador}, max_b={self._dflash2_max_b} (s_snaps={n_snaps_log}), "
                f"histerese=(al_min={self._dflash2_al_min:.2f}, razao_mtp3={self._dflash2_razao_mtp3:.2f}, "
                f"piso_rel={self._dflash2_al_piso_relativo:.2f}, passos_min={self._dflash2_histerese_passos_min}, "
                f"rehab_cd={self._dflash2_rehabilitar_cooldown_base}->{self._dflash2_cooldown_max_efetivo()}, "
                f"sonda={self._dflash2_rehabilitar_sonda_passos}), "
                f"overlap_host={self._dflash2_overlap_host}, "
                f"cache_kv={motor_df.bytes_cache_kv() / 1024**2:.1f} MiB (embed/lm_head 100% compartilhados)."
            )

    def _dflash2_rehabilitar_ativo(self) -> bool:
        """Indica se a re-habilitação contínua de DFlash2 após rebaixamento por histerese está ativa.

        @return `True` quando `FLASH_DFLASH2=1`, `FLASH_DFLASH2_AL_MIN > 0` e `DFLASH2_REHABILITAR_COOLDOWN_BASE > 0`.
        @llmdoc Com `DFLASH2_REHABILITAR_COOLDOWN_BASE=0` ou `FLASH_DFLASH2_AL_MIN=0`, retorna `False` e preserva
                100% o comportamento anterior sem nenhum tap capturado em MTP3.
        """
        return (
            bool(getattr(self, "_usar_dflash2", False))
            and getattr(self, "_dflash2_motor", None) is not None
            and float(getattr(self, "_dflash2_al_min", DFLASH2_AL_MIN_FLASH_PADRAO)) > 0.0
            and int(getattr(self, "_dflash2_rehabilitar_cooldown_base", 0)) > 0
        )

    def _taps_dest_mtp3_se_ativo(self, B: int, T: int, bufs: dict[str, Any]) -> Any:
        """Retorna a fatia `dflash2_taps_alvo[:B*T]` para captura dos 5 hidden taps em MTP3 estritamente em `B <= max_b`.

        @param B Bucket de lote do grafo MTP3 (`1..8`).
        @param T Janela de tokens por requisição (`4` ou `8`).
        @param bufs Dicionário `_hg_bufs` do Flash-Next.
        @return Tensor `[B*T, 5*H]` em BF16 quando re-habilitação ativa e `B <= FLASH_DFLASH2_MAX_B`; `None` caso contrário.
        @llmdoc Garante 0 kernels extras e 0% de overhead em `B=3..8` (`B > FLASH_DFLASH2_MAX_B`) e quando a
                re-habilitação estiver desativada (`COOLDOWN_BASE=0` ou `AL_MIN=0`).
        """
        if not self._dflash2_rehabilitar_ativo():
            return None
        max_b_df = int(getattr(self, "_dflash2_max_b", DFLASH2_MAX_B_FLASH_PADRAO))
        if int(B) > max_b_df:
            return None
        taps_buf = bufs.get("dflash2_taps_alvo")
        if taps_buf is None:
            taps_buf = getattr(self, "_buf_dflash2_taps_alvo", None)
        L = int(B) * int(T)
        if taps_buf is None or int(getattr(taps_buf, "shape", (0,))[0]) < L:
            return None
        return taps_buf[:L]

    def _obter_buf_taps_pend_dflash2(self, slot_id: int) -> Any:
        """Retorna (alocando sob demanda fora de `inference_mode()`) o buffer GPU `[cap, 5*H]` de taps pendentes do slot.

        @param slot_id Índice da vaga (`0 <= slot_id < self.vagas`).
        @return Tensor BF16 `[DFLASH2_TAPS_PEND_CAP_PADRAO, dim_ctx]` residente na GPU do `MotorRascunhoDFlash2HIP`.
        @llmdoc Aloca 12,5 MiB por vaga apenas quando a vaga efetivamente acumula taps em MTP3 para re-sync DFlash2.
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
        estado: EstadoSlotMI300,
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

    def _registrar_taps_mtp3_para_dflash2(
        self,
        trabalhos: Sequence[_TrabalhoDecodificacao],
        b_exec: int,
        t_passo: int,
        aceitos_por_req: Sequence[int],
        pos_antes_por_req: Sequence[int],
    ) -> bool:
        """Copia os taps `hc_mean` aceitos no passo MTP3 (`B <= max_b`) para o buffer pendente de cada slot em ordem FIFO.

        @param trabalhos Trabalhos ativos do passo MTP3 concluído.
        @param b_exec Bucket executado (`1..8`).
        @param t_passo Largura de tokens por faixa (`4` ou `8`).
        @param aceitos_por_req Quantidade de tokens aceitos por faixa neste passo (`1..t_passo`).
        @param pos_antes_por_req Posição lógica inicial de cada faixa antes deste passo.
        @return `True` se TODOS os trabalhos ativos estão prontos para re-entrar/re-sondar DFlash2 no próximo passo
                (sinalizando para pausar 1 único passo de Overlap Host-GPU MTP3); `False` caso contrário.
        @llmdoc Chamado imediatamente após `t.cuda.synchronize()` do passo N e ANTES de eventual `grafo_prox.replay()`
                de Overlap: a cópia D2D na stream corrente é estritamente ordenada antes do passo N+1 sobrescrever
                `dflash2_taps_alvo` (0 sincronizações extras). Invariante estrito `pos_sinc + pend == pos_ant` com
                invalidação fail-safe em qualquer divergência ou em `B > FLASH_DFLASH2_MAX_B`.
        """
        if not self._dflash2_rehabilitar_ativo():
            return False
        max_b_df = int(getattr(self, "_dflash2_max_b", DFLASH2_MAX_B_FLASH_PADRAO))
        bufs = getattr(self, "_hg_bufs", None)
        taps_src = bufs.get("dflash2_taps_alvo") if isinstance(bufs, dict) else None
        L_req = int(b_exec) * int(t_passo)
        if int(b_exec) > max_b_df or taps_src is None or int(getattr(taps_src, "shape", (0,))[0]) < L_req:
            for trab in trabalhos:
                st = trab.estado
                if st is not None and bool(getattr(st, "dflash2_valido", False)):
                    self._invalidar_dflash2_slot(st)
            return False

        t = self.torch
        nb = bool(getattr(getattr(taps_src, "device", None), "type", "") == "cuda")
        eh_passo_mtp3 = int(t_passo) == T_PASSO_MTP
        todos_prontos = bool(trabalhos)
        for r, trab in enumerate(trabalhos):
            st = trab.estado
            if st is None:
                todos_prontos = False
                continue
            ac = int(aceitos_por_req[r])
            if eh_passo_mtp3 and 1 <= ac <= T_PASSO_MTP:
                self._registrar_aceitos_mtp3_histerese_slot(
                    st, ac, temperatura=float(getattr(trab, "temperatura", 0.0))
                )
            if not bool(getattr(st, "dflash2_valido", False)):
                todos_prontos = False
                continue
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

    def _preparar_repromocao_dflash2_trabalhos(
        self,
        trabalhos: Sequence[_TrabalhoDecodificacao],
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
            or not getattr(self, "_usar_hipgraph_flash", False)
            or getattr(self, "_lib_flash_decode", None) is None
            or getattr(self, "_hg_bufs", None) is None
        ):
            return False
        max_b_df = int(getattr(self, "_dflash2_max_b", DFLASH2_MAX_B_FLASH_PADRAO))
        if not trabalhos or int(b_exec) > max_b_df or (int(b_exec) * int(t_passo)) > MAX_L_DEC_FLASH:
            return False
        if (
            int(t_passo) == T_PASSO_LOOKUP_T8
            and not self._usar_gdn_replay_flash()
            and self._hg_bufs.get("s_snaps_all") is not None
        ):
            b_cap_gdn, _ = self._gdn_snaps_cap_flash(self._hg_bufs, t_passo)
            if int(b_exec) > b_cap_gdn:
                return False

        precisa_acao = False
        tem_pp_hip_df = self._tem_presence_penalty_hip_flash()
        for tr in trabalhos:
            if float(getattr(tr, "presence_penalty", 0.0)) != 0.0 and not tem_pp_hip_df:
                return False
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
                st.dflash2_abaixo_consecutivos = 0
                self._total_repromocoes_dflash2 = int(getattr(self, "_total_repromocoes_dflash2", 0)) + 1
            tr.dflash2_bloco_ids = []
            tr.dflash2_cand_ids = None
            tr.dflash2_q_probs = None

        st_df = getattr(self, "_dflash2_staging", {}).get((int(b_exec), int(t_passo)))
        if st_df is not None:
            st_df.ultima_assinatura_bloco = None
        return True

    def _dflash2_cooldown_max_efetivo(self) -> int:
        """Retorna o teto efetivo de cooldown exponencial de re-sonda DFlash2 em passos MTP3.

        @return Inteiro `>= 0` (`0` quando re-habilitação desativada; `4 * cooldown_base` no modo automático
                ou `max(DFLASH2_REHABILITAR_COOLDOWN_MAX, cooldown_base)` quando configurado explicitamente).
        @llmdoc Com `cooldown_base = 24` (padrão) e `cooldown_max = 0` (auto), resulta no backoff `24 -> 48 -> 96`;
                preserva `48 -> 96 -> 192` automaticamente quando o operador/teste define `cooldown_base = 48`.
        """
        cooldown_base = int(getattr(self, "_dflash2_rehabilitar_cooldown_base", 0))
        if cooldown_base <= 0:
            return 0
        cooldown_max_cfg = int(getattr(self, "_dflash2_rehabilitar_cooldown_max", 0))
        if cooldown_max_cfg > 0:
            return max(cooldown_max_cfg, cooldown_base)
        return max(cooldown_base * DFLASH2_REHABILITAR_COOLDOWN_FATOR_MAX, cooldown_base)

    def _registrar_aceitos_mtp3_histerese_slot(
        self,
        estado: EstadoSlotMI300,
        aceitos: int,
        *,
        temperatura: float = 0.0,
    ) -> float:
        """Atualiza a EMA recente de aceitação MTP3 do slot (e telemetria global em `temp > 0`) para histerese DFlash2.

        @param estado Slot que concluiu 1 passo MTP3 (`T=4`) em `B <= FLASH_DFLASH2_MAX_B`.
        @param aceitos Tokens aceitos no passo MTP3 (`1..4`).
        @param temperatura Temperatura de amostragem do trabalho (`0.0` para greedy, `> 0.0` para sampling).
        @return Nova EMA `estado.mtp3_ema_al` atualizada sem viés inicial.
        @llmdoc Usa média exata nos primeiros passos (`peso = max(0.15, 1/obs)`) convergindo para EMA suave
                `0.85 * ant + 0.15 * aceitos` estritamente por vaga (`estado.mtp3_ema_al`). Em `temp > 0`,
                atualiza `_dflash2_mtp3_ema_temp` / `_dflash2_mtp3_obs_temp` exclusivamente como telemetria
                agregada de observabilidade (exposta em `estado()`): `_limiar_histerese_dflash2_efetivo` não lê
                essa EMA global, mantendo o limiar 100% determinístico por vaga sem contaminação cruzada.
        """
        ac_f = float(max(1, min(int(aceitos), T_PASSO_MTP)))
        obs_novo = int(getattr(estado, "mtp3_obs_histerese", 0)) + 1
        ema_ant = float(getattr(estado, "mtp3_ema_al", DFLASH2_MTP3_EMA_INICIAL))
        peso = max(DFLASH2_MTP3_EMA_PESO_ATUAL, 1.0 / float(obs_novo))
        ema_novo = (1.0 - peso) * ema_ant + peso * ac_f
        estado.mtp3_obs_histerese = obs_novo
        estado.mtp3_ema_al = ema_novo
        temp_f = float(temperatura)
        if temp_f > 0.0:
            estado.dflash2_ultima_temp = temp_f
            obs_g = int(getattr(self, "_dflash2_mtp3_obs_temp", 0)) + 1
            ema_g_ant = float(getattr(self, "_dflash2_mtp3_ema_temp", DFLASH2_MTP3_EMA_INICIAL))
            peso_g = max(DFLASH2_MTP3_EMA_PESO_ATUAL, 1.0 / float(obs_g))
            self._dflash2_mtp3_obs_temp = obs_g
            self._dflash2_mtp3_ema_temp = (1.0 - peso_g) * ema_g_ant + peso_g * ac_f
        return ema_novo

    def _limiar_histerese_dflash2_efetivo(
        self,
        estado: EstadoSlotMI300 | None,
        *,
        temperatura: float = 0.0,
    ) -> float:
        """Calcula o limiar efetivo de aceitação DFlash2 adaptado à EMA recente do MTP3 e à temperatura.

        @param estado Slot avaliado (ou `None` para consulta agregada global em `temperatura`).
        @param temperatura Temperatura de amostragem do trabalho (`0.0` greedy, `> 0.0` sampling).
        @return Limiar efetivo em tok/passo (`0.0` se histerese desligada via `FLASH_DFLASH2_AL_MIN=0`).
        @llmdoc Fórmula exata (100% determinística por vaga, sem vazamento entre requisições):
                - `al_min_base <= 0` -> `0.0` (histerese desativada).
                - `temperatura <= 0` -> `al_min_base` (preserva 100% do comportamento greedy, mesmo com `mtp3_obs > 0`).
                - `DFLASH2_RAZAO_MTP3 <= 0` -> `al_min_base` (modo estático legado).
                - `temperatura > 0` e `mtp3_obs > 0` no slot -> `min(al_min_base, max(piso_relativo, razao_mtp3 * mtp3_ema_al))`.
                - `temperatura > 0` e `mtp3_obs == 0` -> usa `DFLASH2_MTP3_EMA_INICIAL` (`2.05`), evitando expulsão
                  prematura em `2.5..2.6` sem contaminação cruzada de requisições anteriores.
        """
        al_min_base = float(getattr(self, "_dflash2_al_min", DFLASH2_AL_MIN_FLASH_PADRAO))
        if al_min_base <= 0.0:
            return 0.0
        if float(temperatura) <= 0.0:
            return al_min_base
        razao_mtp3 = float(getattr(self, "_dflash2_razao_mtp3", DFLASH2_RAZAO_MTP3_PADRAO))
        if razao_mtp3 <= 0.0:
            return al_min_base
        piso_rel = float(getattr(self, "_dflash2_al_piso_relativo", DFLASH2_AL_PISO_RELATIVO_PADRAO))
        obs_slot = int(getattr(estado, "mtp3_obs_histerese", 0)) if estado is not None else 0
        if obs_slot > 0 and estado is not None:
            mtp3_ema_ef = float(getattr(estado, "mtp3_ema_al", DFLASH2_MTP3_EMA_INICIAL))
        else:
            mtp3_ema_ef = DFLASH2_MTP3_EMA_INICIAL
        return min(al_min_base, max(piso_rel, razao_mtp3 * mtp3_ema_ef))

    def _reiniciar_histerese_dflash2_slot(self, estado: EstadoSlotMI300) -> None:
        """Zera acumuladores da histerese adaptativa, EMA MTP3 e cooldown DFlash2 de `estado` ao iniciar novo pedido.

        @param estado Slot cuja histerese será reinicializada.
        @return None
        @llmdoc Garante que cada nova requisição inicie elegível em DFlash2 (`ema=5.0, obs_ema=0, passos=0,
                rebaixado=False, cooldown=0, sonda=False, mtp3_ema_al=2.05, mtp3_obs=0`), sem zerar
                `dflash2_taps_pend_n` para permitir flush no reuso multi-turn nem a telemetria global
                `_dflash2_mtp3_ema_temp`.
        """
        estado.dflash2_passos_slot = 0
        estado.dflash2_ema_al = DFLASH2_EMA_AL_INICIAL
        estado.dflash2_obs_ema = 0
        estado.dflash2_abaixo_consecutivos = 0
        estado.dflash2_ultima_temp = 0.0
        estado.dflash2_rebaixado = False
        estado.dflash2_cooldown_mtp = 0
        estado.dflash2_rebaixamentos_consecutivos = 0
        estado.dflash2_sonda_ativa = False
        estado.dflash2_sonda_soma_al = 0
        estado.mtp3_ema_al = DFLASH2_MTP3_EMA_INICIAL
        estado.mtp3_obs_histerese = 0

    def _atualizar_histerese_dflash2_slot(
        self,
        estado: EstadoSlotMI300,
        aceitos: int,
        *,
        temperatura: float = 0.0,
    ) -> bool:
        """Atualiza EMA/sonda de aceitação do slot com limiar relativo ao MTP3 e backoff exponencial (`24 -> 48 -> 96`).

        @param estado Slot que concluiu 1 passo DFlash2.
        @param aceitos Quantidade de tokens aceitos (`1..T`) no passo concluído.
        @param temperatura Temperatura de amostragem do trabalho (`0.0` para greedy, `> 0.0` para sampling).
        @return `True` se o slot está (ou acabou de ser) rebaixado para MTP3; `False` caso permaneça em DFlash2.
        @llmdoc Histerese adaptativa 100% lossless (`DFlash2 T=8 <-> MTP3 T=4`):
                - Limiar efetivo via `_limiar_histerese_dflash2_efetivo(estado, temperatura=temperatura)`.
                - Em modo normal: em greedy (`temp == 0` ou `razao_mtp3 == 0`) usa EMA `0.65 * ant + 0.35 * aceitos`
                  com confirmação imediata (`1` passo); em sampling (`temp > 0` com adaptação ativa) usa EMA suave
                  sem viés inicial (`peso = max(0.15, 1/obs)`) + persistência de `3` passos consecutivos abaixo do
                  limiar (`DFLASH2_HISTERESE_TEMP_CONFIRM_PASSOS`) para eliminar thrashing por 1-2 passos azarados.
                  Rebaixa se `passos >= passos_min`, `ema < al_min_ef` e `abaixo >= confirm`; após `2 * passos_min`
                  passos saudáveis zera o contador de backoff.
                - Em modo re-sonda (`dflash2_sonda_ativa=True`): acumula média exata sem viés por `sonda_passos` (`6`);
                  se `media < al_min_ef`, rebaixa com cooldown exponencial (`base -> 2*base -> 4*base <= teto`, padrão `24->48->96`);
                  se `media >= al_min_ef`, confirma re-promoção e retoma o modo normal preservando `obs_ema = sonda_passos`.
        """
        temp_f = float(temperatura)
        estado.dflash2_ultima_temp = temp_f
        al_min_ef = self._limiar_histerese_dflash2_efetivo(estado, temperatura=temp_f)
        razao_mtp3 = float(getattr(self, "_dflash2_razao_mtp3", DFLASH2_RAZAO_MTP3_PADRAO))
        passos_min = int(getattr(self, "_dflash2_histerese_passos_min", DFLASH2_HISTERESE_PASSOS_MIN_PADRAO))
        cooldown_base = int(getattr(self, "_dflash2_rehabilitar_cooldown_base", 0))
        sonda_passos = max(
            1, int(getattr(self, "_dflash2_rehabilitar_sonda_passos", DFLASH2_REHABILITAR_SONDA_PASSOS_PADRAO))
        )

        def _agendar_cooldown() -> None:
            n_reb = int(getattr(estado, "dflash2_rebaixamentos_consecutivos", 0)) + 1
            estado.dflash2_rebaixamentos_consecutivos = n_reb
            if cooldown_base > 0:
                teto_cd = self._dflash2_cooldown_max_efetivo()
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
            estado.dflash2_obs_ema = passos_s
            if (
                bool(getattr(self, "_dflash2_sonda_rapida_1passo", False))
                and al_min_ef > 0.0
                and passos_s == 1
                and int(aceitos) <= 2
            ):
                estado.dflash2_sonda_ativa = False
                estado.dflash2_sonda_soma_al = 0
                estado.dflash2_abaixo_consecutivos = 0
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
            estado.dflash2_abaixo_consecutivos = 0
            if al_min_ef > 0.0 and media_s < al_min_ef:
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
        obs_ema = int(getattr(estado, "dflash2_obs_ema", 0)) + 1
        ema_ant = float(getattr(estado, "dflash2_ema_al", DFLASH2_EMA_AL_INICIAL))
        modo_temp_adapt = temp_f > 0.0 and razao_mtp3 > 0.0
        if modo_temp_adapt:
            peso_atual = max(DFLASH2_EMA_AL_TEMP_PESO_ATUAL, 1.0 / float(obs_ema))
            ema_novo = (1.0 - peso_atual) * ema_ant + peso_atual * float(aceitos)
        else:
            ema_novo = DFLASH2_EMA_AL_PESO_ANT * ema_ant + DFLASH2_EMA_AL_PESO_ATUAL * float(aceitos)
        estado.dflash2_passos_slot = passos
        estado.dflash2_obs_ema = obs_ema
        estado.dflash2_ema_al = ema_novo
        if (
            bool(getattr(self, "_dflash2_sonda_rapida_1passo", False))
            and al_min_ef > 0.0
            and passos == 1
            and int(aceitos) <= 2
        ):
            if not bool(getattr(estado, "dflash2_rebaixado", False)):
                estado.dflash2_rebaixado = True
                estado.dflash2_abaixo_consecutivos = 0
                _agendar_cooldown()
                self._total_slots_dflash2_rebaixados_histerese = (
                    int(getattr(self, "_total_slots_dflash2_rebaixados_histerese", 0)) + 1
                )
            return True
        if al_min_ef > 0.0 and ema_novo < al_min_ef:
            abaixo = int(getattr(estado, "dflash2_abaixo_consecutivos", 0)) + 1
        else:
            abaixo = 0
        estado.dflash2_abaixo_consecutivos = abaixo
        confirm_min = DFLASH2_HISTERESE_TEMP_CONFIRM_PASSOS if modo_temp_adapt else 1
        if al_min_ef > 0.0 and passos >= passos_min and ema_novo < al_min_ef and abaixo >= confirm_min:
            if not bool(getattr(estado, "dflash2_rebaixado", False)):
                estado.dflash2_rebaixado = True
                estado.dflash2_abaixo_consecutivos = 0
                _agendar_cooldown()
                self._total_slots_dflash2_rebaixados_histerese = (
                    int(getattr(self, "_total_slots_dflash2_rebaixados_histerese", 0)) + 1
                )
            return True
        if (
            al_min_ef > 0.0
            and not bool(getattr(estado, "dflash2_rebaixado", False))
            and passos >= 2 * passos_min
            and ema_novo >= al_min_ef
            and int(getattr(estado, "dflash2_rebaixamentos_consecutivos", 0)) > 0
        ):
            estado.dflash2_rebaixamentos_consecutivos = 0
        return bool(getattr(estado, "dflash2_rebaixado", False))

    def _invalidar_dflash2_slot(
        self,
        estado: EstadoSlotMI300,
        *,
        zerar_memoria: bool = False,
        reiniciar_histerese: bool = False,
    ) -> None:
        """Invalida o cache circular DFlash2 de `estado` (fail-safe em reset/Tier 2 RAM/Fork H2H/rollback)."""
        estado.dflash2_valido = False
        estado.dflash2_pos_sinc = 0
        estado.dflash2_pos_base = 0
        estado.dflash2_taps_pend_n = 0
        estado.dflash2_cooldown_mtp = 0
        estado.dflash2_sonda_ativa = False
        estado.dflash2_sonda_soma_al = 0
        estado.dflash2_abaixo_consecutivos = 0
        if reiniciar_histerese:
            self._reiniciar_histerese_dflash2_slot(estado)
        motor_df = getattr(self, "_dflash2_motor", None)
        if motor_df is not None:
            motor_df.reiniciar_vaga(estado.slot_id, zerar_memoria=zerar_memoria)
        for st_df in getattr(self, "_dflash2_staging", {}).values():
            st_df.ultima_assinatura_bloco = None
            st_df.ultima_chave_params = None
            st_df.ultima_chave_rapida_b1 = None

    def _dflash2_bloco_para_lote(self, b_exec: int) -> int:
        """Escolhe largura de bloco `T` compatível com `MAX_L_DEC_FLASH = 32` e `s_snaps_all` (`b_cap=4`): `T=8` em `B<=4`, `T=4` em `B>=5`."""
        motor_df = getattr(self, "_dflash2_motor", None)
        max_b_cfg = int(motor_df.config.block_size) if motor_df is not None else T_PASSO_LOOKUP_T8
        if int(b_exec) <= 4:
            return min(T_PASSO_LOOKUP_T8, max_b_cfg)
        return min(T_PASSO_MTP, max_b_cfg)

    def _dflash2_modo_verif(self) -> int:
        """Retorna o código ABI v3 do verificador GPU: `1` (`bloco` Sun et al. `δ=0`) ou `0` (`leviathan` `δ=0`)."""
        return 1 if getattr(self, "_dflash2_verificador", "bloco") == "bloco" else 0

    def _dflash2_slot_pad(self, trabalhos: Sequence[_TrabalhoDecodificacao]) -> int:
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

    def _dflash2_elegivel_trabalhos(
        self, trabalhos: Sequence[_TrabalhoDecodificacao], b_exec: int, t_passo: int
    ) -> bool:
        """Verifica se TODOS os `trabalhos` são elegíveis ao Mega-Grafo DFlash2 (`B <= FLASH_DFLASH2_MAX_B`, `δ = 0`, fail-safe)."""
        if (
            not getattr(self, "_usar_dflash2", False)
            or getattr(self, "_dflash2_motor", None) is None
            or not getattr(self, "_usar_hipgraph_flash", False)
            or getattr(self, "_lib_flash_decode", None) is None
            or getattr(self, "_hg_bufs", None) is None
        ):
            return False
        max_b_df = int(getattr(self, "_dflash2_max_b", DFLASH2_MAX_B_FLASH_PADRAO))
        if not trabalhos or int(b_exec) > max_b_df or (int(b_exec) * int(t_passo)) > MAX_L_DEC_FLASH:
            return False
        if (
            int(t_passo) == T_PASSO_LOOKUP_T8
            and not self._usar_gdn_replay_flash()
            and self._hg_bufs.get("s_snaps_all") is not None
        ):
            b_cap_gdn, _ = self._gdn_snaps_cap_flash(self._hg_bufs, t_passo)
            if int(b_exec) > b_cap_gdn:
                return False
        tem_pp_hip_df = self._tem_presence_penalty_hip_flash()
        for tr in trabalhos:
            if float(getattr(tr, "presence_penalty", 0.0)) != 0.0 and not tem_pp_hip_df:
                return False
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
            if int(tr.pos_atual) + int(t_passo) > int(self.contexto_max):
                return False
        return True

    def _obter_staging_dflash2(self, B: int, T: int) -> _StagingDFlash2Flash:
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
            except (RuntimeError, TypeError, AttributeError):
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

        st_df = _StagingDFlash2Flash(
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
        trabalhos: Sequence[_TrabalhoDecodificacao],
        slot_pad: int,
        *,
        gerar_uniforms: bool = True,
    ) -> tuple[_StagingDFlash2Flash, Any, Any, bool]:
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
                gbuf.uniforms_dev.uniform_(0.0, 1.0)
                vbuf.uniforms_verif_dev.uniform_(0.0, 1.0)
        return st_df, gbuf, vbuf, algum_temp

    def _dflash2_propor_inicial_lote(
        self,
        B: int,
        T: int,
        trabalhos: Sequence[_TrabalhoDecodificacao],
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
                        f"pos_relativa DFlash2 negativa ({pos_rel_r}) em _dflash2_propor_inicial_lote "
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
                "Falha numérica (NaN/+Inf) detectada em mk_dflash2_lm_head_topk16_bf16 no passo inicial DFlash2 (D-R32-1)."
            )
        blocos = [[int(v) for v in st_df.np_ids_bloco_out[r].tolist()] for r in range(n_at)]
        for r in range(n_at):
            tr = trabalhos[r]
            tr.dflash2_bloco_ids = blocos[r]
            tr.dflash2_cand_ids = None
            tr.dflash2_q_probs = None
        return blocos

    def _corpo_megagrafo_dflash2_hipgraph_flash(
        self,
        B: int,
        T: int,
        eh_longo: int,
        modo_verif: int,
        bufs: dict[str, Any],
        stream: int,
        eh_greedy: bool = False,
    ) -> None:
        """Corpo do Mega-Grafo único DFlash2 no Flash-Next (`B=1..4 T=8`, `L<=32`): Target -> Verify -> Commit -> Draft.

        @param B Tamanho do bucket (`1..max_b`).
        @param T Largura do bloco DFlash2 (`8` em `B<=4`, `4` em `B>=5`).
        @param eh_longo `0` denso (`<= 2048`) ou `1` esparso Top-512 (`> 2048`).
        @param modo_verif `1` = Block Verification Sun et al. `δ=0`, `0` = Leviathan `δ=0`.
        @param bufs Dicionário `_hg_bufs`.
        @param stream Endereço `hipStream_t`.
        @param eh_greedy Se `True` (`T = 0.0`), usa `lm_head_poda2` (`com_argmax=True`) + `verificar_greedy_hip`;
                         se `False` (`T > 0`), mantém `mk_fn_lm_head_logits_bf16` + `verificar_bloco_hip` (`δ = 0`).
        @return None
        @llmdoc 100% GPU + 100% HIP Graph + 0 sync intermediário + 1 único D2H empacotado:
                - Greedy (`eh_greedy=True`): `_corpo_target_hipgraph_flash(..., com_argmax=True)` (`poda2` INT8 exata)
                  -> `mk_dflash2_verificar_greedy_dev` (100% bit-exato ao BF16);
                - Estocástico (`eh_greedy=False`): `_corpo_target_hipgraph_flash(..., com_argmax=False)` ->
                  `mk_fn_lm_head_logits_bf16` -> `mk_dflash2_verificar_bloco_dev` (Leviathan / Sun et al. `δ = 0`).
        """
        t = self.torch
        lib = self._lib_flash_decode
        pesos = self.pesos_gpu
        motor_df = self._dflash2_motor
        L = int(B) * int(T)
        gbuf = motor_df.obter_buffers_grafo(B, T)
        vbuf = motor_df.obter_buffers_verificacao(B, T)
        zero_copia_taps = int(gbuf.T_max_ctx) == int(T)
        taps_dest = (
            gbuf.taps_aceitos_dev
            if zero_copia_taps
            else bufs.get("dflash2_taps_alvo", self._buf_dflash2_taps_alvo)[:L]
        )
        usar_greedy_poda2 = bool(eh_greedy and hasattr(motor_df, "verificar_greedy_hip"))

        self._corpo_target_hipgraph_flash(
            B, T, eh_longo, bufs, stream, com_argmax=usar_greedy_poda2, taps_dflash2_dest=taps_dest
        )
        tem_pp_hip_df = self._tem_presence_penalty_hip_flash()
        usar_poda2_topk_df = (not usar_greedy_poda2) and self._tem_poda2_topk_hip_flash(bufs, B * T)
        if not usar_greedy_poda2:
            if usar_poda2_topk_df:
                _verificar_chamada_flash_hip(
                    lib.mk_fn_lm_head_poda2_topk_logits_bf16(
                        bufs["mixed_final"].data_ptr(),
                        pesos["lm_head.poda.q8"].data_ptr(),
                        pesos["lm_head.poda.escala"].data_ptr(),
                        pesos["lm_head.poda.cota"].data_ptr(),
                        pesos["lm_head.weight"].data_ptr(),
                        bufs["lm_poda_tile_sup"].data_ptr(),
                        bufs["lm_poda_wave_lmax"].data_ptr(),
                        bufs["lm_poda_cand_tiles"].data_ptr(),
                        bufs["lm_poda_cand_cnt"].data_ptr(),
                        bufs["lm_logits_bf16"].data_ptr(),
                        None,
                        bufs["slot_ids_lote"].data_ptr() if "slot_ids_lote" in bufs else None,
                        None,
                        None,
                        vbuf.top_k_dev.data_ptr(),
                        gbuf.greedy_mask_dev.data_ptr(),
                        bufs["presenca_bits_gpu"].data_ptr() if tem_pp_hip_df else None,
                        gbuf.ids_bloco_out.data_ptr() if tem_pp_hip_df else None,
                        int(T),
                        1,
                        bufs["pp_lote_f32"].data_ptr() if tem_pp_hip_df else None,
                        int(B),
                        int(T),
                        int(self.vagas),
                        int(pesos["lm_head.weight"].shape[0]),
                        stream,
                    ),
                    f"mk_fn_lm_head_poda2_topk_logits_bf16(dflash2,B={B},T={T})",
                )
            else:
                _verificar_chamada_flash_hip(
                    lib.mk_fn_lm_head_logits_bf16(
                        bufs["mixed_final"].data_ptr(),
                        pesos["lm_head.weight"].data_ptr(),
                        bufs["lm_logits_bf16"].data_ptr(),
                        bufs["lm_max_vals"].data_ptr(),
                        L,
                        int(pesos["lm_head.weight"].shape[0]),
                        stream,
                    ),
                    f"mk_fn_lm_head_logits_bf16(dflash2,B={B},T={T})",
                )

        pos_df_buf = bufs.get("dflash2_pos_atual")
        pos_bloco_atual_df = pos_df_buf[:B] if pos_df_buf is not None else bufs["pos_por_req"][:B]
        with t.inference_mode(False), t.no_grad():
            if usar_greedy_poda2:
                motor_df.verificar_greedy_hip(
                    bufs["alvos_target"][:L],
                    B=B,
                    T=T,
                    ids_bloco_draft=gbuf.ids_bloco_out,
                    pos_bloco_atual_dev=pos_bloco_atual_df,
                    tokens_aceitos_out=vbuf.tokens_aceitos_out,
                    num_aceitos_out=bufs["aceitos_por_req"][:B],
                    ids_ancora_prox_out=gbuf.ids_ancora_dev,
                    pos_ctx_prox_out=gbuf.pos_ctx_dev,
                    pos_bloco_prox_out=gbuf.pos_bloco_dev,
                    n_acc_prox_out=gbuf.n_acc_dev,
                    erro_verif_out=vbuf.erro_verif_out,
                    stream_ptr=stream,
                )
            else:
                if tem_pp_hip_df and not usar_poda2_topk_df:
                    _verificar_chamada_flash_hip(
                        lib.mk_fn_aplicar_presence_penalty_lote_bf16(
                            bufs["lm_logits_bf16"].data_ptr(),
                            0,
                            bufs["presenca_bits_gpu"].data_ptr(),
                            gbuf.ids_bloco_out.data_ptr(),
                            bufs["slot_ids_lote"].data_ptr(),
                            bufs["pp_lote_f32"].data_ptr(),
                            int(B),
                            int(T),
                            int(self.vagas),
                            int(pesos["lm_head.weight"].shape[0]),
                            stream,
                        ),
                        f"mk_fn_aplicar_presence_penalty_lote_bf16(dflash2,B={B},T={T})",
                    )
                motor_df.verificar_bloco_hip(
                    bufs["lm_logits_bf16"][:L],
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
                    num_aceitos_out=bufs["aceitos_por_req"][:B],
                    ids_ancora_prox_out=gbuf.ids_ancora_dev,
                    pos_ctx_prox_out=gbuf.pos_ctx_dev,
                    pos_bloco_prox_out=gbuf.pos_bloco_dev,
                    n_acc_prox_out=gbuf.n_acc_dev,
                    erro_verif_out=vbuf.erro_verif_out,
                    modo_verif=modo_verif,
                    stream_ptr=stream,
                )
                if self._tem_presence_penalty_hip_flash():
                    _verificar_chamada_flash_hip(
                        lib.mk_fn_marcar_presenca_aceitos_lote(
                            vbuf.tokens_aceitos_out.data_ptr(),
                            bufs["aceitos_por_req"].data_ptr(),
                            bufs["slot_ids_lote"].data_ptr(),
                            bufs["presenca_bits_gpu"].data_ptr(),
                            int(B),
                            int(T),
                            int(T),
                            int(self.vagas),
                            int(pesos["lm_head.weight"].shape[0]),
                            stream,
                        ),
                        f"mk_fn_marcar_presenca_aceitos_lote(dflash2,B={B},T={T})",
                    )

            if self._usar_gdn_replay_flash():
                _verificar_chamada_flash_hip(
                    lib.mk_fn_commit_conv_e_marcar_replay_batched(
                        bufs["ple_conv_ptrs"].data_ptr(),
                        bufs["ent_ple_conv"].data_ptr(),
                        bufs["gdn_conv_ptrs"].data_ptr(),
                        bufs["qkvzba_gdn_all"].data_ptr(),
                        bufs["aceitos_por_req"].data_ptr(),
                        bufs["slot_ids_lote"].data_ptr(),
                        bufs["dev_gdn_replay_n"].data_ptr(),
                        bufs["dev_gdn_buf_idx"].data_ptr(),
                        PLE_CAPS_MI300[1],
                        CONV_L_GDN,
                        8,
                        MAX_L_DEC_FLASH,
                        GDN_QKVZBA_QWEN38,
                        int(bufs.get("gdn_replay_n_vagas", self._slots_estado)),
                        B,
                        T,
                        stream,
                    ),
                    f"mk_fn_commit_conv_e_marcar_replay_batched(megagrafo_dflash2,B={B},T={T})",
                )
            else:
                b_cap_gdn, t_cap_gdn = self._gdn_snaps_cap_flash(bufs, T)
                _verificar_chamada_flash_hip(
                    lib.mk_fn_commit_rollback_batched(
                        bufs["ple_conv_ptrs"].data_ptr(),
                        bufs["ent_ple_conv"].data_ptr(),
                        bufs["gdn_conv_ptrs"].data_ptr(),
                        bufs["qkvzba_gdn_all"].data_ptr(),
                        bufs["gdn_s_ptrs"].data_ptr(),
                        bufs["s_snaps_all"].data_ptr(),
                        bufs["aceitos_por_req"].data_ptr(),
                        PLE_CAPS_MI300[1],
                        CONV_L_GDN,
                        8,
                        b_cap_gdn,
                        MAX_L_DEC_FLASH,
                        t_cap_gdn,
                        GDN_QKVZBA_QWEN38,
                        B,
                        T,
                        stream,
                    ),
                    f"mk_fn_commit_rollback_batched(megagrafo_dflash2,B={B},T={T})",
                )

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
                    bufs["aceitos_por_req"][:B],
                    vbuf.erro_verif_out,
                    gbuf.ids_bloco_out,
                    gbuf.erro_topk,
                    pacote_d2h,
                    B=B,
                    T=T,
                    stream_ptr=stream,
                )

    def _executar_megagrafo_dflash2_hipgraph_flash(
        self, B: int, T: int, eh_longo: int, *, eh_greedy: bool = False
    ) -> bool:
        """Executa o Mega-Grafo único DFlash2 `(B, T, eh_longo)` no Flash-Next (separado em greedy `poda2` e `temp > 0`)."""
        t = self.torch
        bufs = self._hg_bufs
        assert bufs is not None
        modo_verif = self._dflash2_modo_verif()
        chave = (int(B), int(T), int(eh_longo), int(modo_verif), bool(eh_greedy))
        grafos = getattr(self, "_hg_grafos_megagrafo_dflash2", None)
        if grafos is None:
            grafos = {}
            self._hg_grafos_megagrafo_dflash2 = grafos
        grafo = grafos.get(chave)
        if grafo is not None:
            grafo.replay()
            self._registrar_gdn_replay_sujo(bufs["slots_ativos"][:B])
            self._total_passos_megagrafo_dflash2 = int(getattr(self, "_total_passos_megagrafo_dflash2", 0)) + 1
            return True

        st_cap = getattr(self, "_hg_stream", None)
        if st_cap is None or not bool(getattr(self, "_usar_hipgraph_flash", False)):
            stream_ptr = int(t.cuda.current_stream().cuda_stream) if getattr(t.cuda, "is_available", lambda: False)() else 0
            self._corpo_megagrafo_dflash2_hipgraph_flash(
                B, T, eh_longo, modo_verif, bufs, stream_ptr, eh_greedy=eh_greedy
            )
            self._registrar_gdn_replay_sujo(bufs["slots_ativos"][:B])
            self._total_passos_megagrafo_dflash2 = int(getattr(self, "_total_passos_megagrafo_dflash2", 0)) + 1
            return False

        motor_df = self._dflash2_motor
        gbuf = motor_df.obter_buffers_grafo(B, T)
        slot_pad_df = self.vagas if int(getattr(motor_df, "max_vagas", self.vagas)) > self.vagas else None
        slots_b = [int(s) for s in bufs["slots_ativos"][:B]]
        bkp = self._salvar_estados_recorrentes_slots(slots_b)
        with t.inference_mode(False), t.no_grad():
            bkp_ids_blk = gbuf.ids_bloco_out.clone()
            bkp_cands = gbuf.cand_ids_out.clone()
            bkp_qprobs = gbuf.q_probs_out.clone()
            bkp_slot_df = gbuf.slot_ids_dev.clone()
            bkp_kv: dict[int, tuple[Any, Any]] = {}
            if slot_pad_df is not None:
                gbuf.slot_ids_dev.fill_(slot_pad_df)
            elif hasattr(motor_df, "k_cache") and hasattr(motor_df, "v_cache"):
                for s_i in set(int(x) for x in slots_b if 0 <= int(x) < motor_df.max_vagas):
                    bkp_kv[s_i] = (motor_df.k_cache[:, s_i].clone(), motor_df.v_cache[:, s_i].clone())

        def _restaurar_df(*, incluir_slot_df: bool = False) -> None:
            with t.inference_mode(False), t.no_grad():
                gbuf.ids_bloco_out.copy_(bkp_ids_blk)
                gbuf.cand_ids_out.copy_(bkp_cands)
                gbuf.q_probs_out.copy_(bkp_qprobs)
                if incluir_slot_df:
                    gbuf.slot_ids_dev.copy_(bkp_slot_df)
                    for s_i, (bk_k, bk_v) in bkp_kv.items():
                        motor_df.k_cache[:, s_i].copy_(bk_k)
                        motor_df.v_cache[:, s_i].copy_(bk_v)

        try:
            t.cuda.synchronize()
            with t.cuda.stream(st_cap):
                self._corpo_megagrafo_dflash2_hipgraph_flash(
                    B, T, eh_longo, modo_verif, bufs, int(st_cap.cuda_stream), eh_greedy=eh_greedy
                )
            st_cap.synchronize()
            self._restaurar_estados_recorrentes_slots(bkp)
            _restaurar_df(incluir_slot_df=False)
            t.cuda.synchronize()
            grafo = t.cuda.CUDAGraph()
            with t.cuda.graph(grafo, stream=st_cap):
                self._corpo_megagrafo_dflash2_hipgraph_flash(
                    B, T, eh_longo, modo_verif, bufs, int(st_cap.cuda_stream), eh_greedy=eh_greedy
                )
            st_cap.synchronize()
        finally:
            try:
                t.cuda.synchronize()
            finally:
                self._restaurar_estados_recorrentes_slots(bkp)
                _restaurar_df(incluir_slot_df=True)
                t.cuda.synchronize()

        grafos[chave] = grafo
        log_fn = getattr(self, "_log", None)
        if callable(log_fn):
            log_fn(
                f"[motor] Mega-Grafo único DFlash2 Flash-Next capturado (B={B}, T={T}, longo={eh_longo}, "
                f"modo_verif={modo_verif}, greedy={eh_greedy}; total={len(grafos)})."
            )
        grafo.replay()
        self._registrar_gdn_replay_sujo(bufs["slots_ativos"][:B])
        self._total_passos_megagrafo_dflash2 = int(getattr(self, "_total_passos_megagrafo_dflash2", 0)) + 1
        return True

    def _preaquecer_megagrafos_dflash2_startup(
        self,
        slots_tocados: list[int],
        pag_segura: int,
    ) -> list[tuple[int, int]]:
        """Pré-captura no startup os grafos DFlash2 (draft inicial + Mega-Grafo único `B<=max_b`, `eh_longo in (0,1)`).

        @param slots_tocados Lista acumulada de slots tocados para restauração no `finally` de `_preaquecer_grafos_hipgraph_startup`.
        @param pag_segura Página QSA segura (`_pagina_dummy_base` ou `0`) para a captura sem vazar páginas.
        @return Lista de pares `(B, T)` pré-capturados.
        @llmdoc Elimina 100% da captura preguiçosa na 1ª requisição; 0 overhead quando `FLASH_DFLASH2=0`.
        """
        bufs = self._hg_bufs
        motor_df = getattr(self, "_dflash2_motor", None)
        if not getattr(self, "_usar_dflash2", False) or motor_df is None or bufs is None:
            return []
        t = self.torch
        max_b_df = min(int(getattr(self, "_dflash2_max_b", DFLASH2_MAX_B_FLASH_PADRAO)), int(motor_df.max_vagas))
        buckets_df = tuple(b for b in getattr(self, "_buckets", (1,)) if 1 <= b <= max_b_df)
        if 1 not in buckets_df:
            buckets_df = (1,) + buckets_df

        slot_pad_df = self.vagas if int(getattr(motor_df, "max_vagas", self.vagas)) > self.vagas else 0
        pares: list[tuple[int, int]] = []
        for b_df in buckets_df:
            t_df = self._dflash2_bloco_para_lote(b_df)
            if (b_df * t_df) > MAX_L_DEC_FLASH:
                continue
            if not self._usar_gdn_replay_flash():
                b_cap_gdn, _ = self._gdn_snaps_cap_flash(bufs, t_df)
                if int(t_df) == T_PASSO_LOOKUP_T8 and b_df > b_cap_gdn:
                    continue
            # Pré-aloca staging pinned fora de `inference_mode()` no startup (evita `hipHostMalloc` síncrono na 1ª req).
            self._obter_staging_dflash2(b_df, t_df)
            motor_df.capturar_grafo(b_df, t_df)
            gbuf = motor_df.obter_buffers_grafo(b_df, t_df)
            vbuf = motor_df.obter_buffers_verificacao(b_df, t_df)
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

            L = b_df * t_df
            slots_b = [min(r, int(getattr(self, "_slots_estado", self.vagas)) - 1) for r in range(b_df)]
            slots_tocados.extend(slots_b)
            if "slots_ativos" in bufs:
                bufs["slots_ativos"][:b_df] = slots_b
            if "np_slot_ids_lote" in bufs:
                vistos_df_pre: set[int] = set()
                for r_s_df, s_val_df in enumerate(slots_b):
                    if s_val_df not in vistos_df_pre:
                        bufs["np_slot_ids_lote"][r_s_df] = s_val_df
                        vistos_df_pre.add(s_val_df)
                    else:
                        bufs["np_slot_ids_lote"][r_s_df] = -1
            if "np_ids_target" in bufs:
                bufs["np_ids_target"][:L] = 1
                bufs["np_ids_ple_ext"][: b_df * (t_df + 2)] = EOS_PLE_QWEN38
                bufs["np_pos_por_req"][:b_df] = 0
                bufs["np_mrope_delta"][:b_df] = 0
                if "np_pp_lote_f32" in bufs:
                    bufs["np_pp_lote_f32"][:b_df] = 0.0
                bufs["np_aceitos"][:b_df] = 1
                for r in range(b_df):
                    s_r = slots_b[r]
                    bufs["np_ple_conv_ptrs"][r] = bufs["ple_conv_base_ptrs"][s_r]
                    bufs["np_gdn_conv_ptrs"][:, r] = bufs["gdn_conv_base_ptrs"][:, s_r]
                    bufs["np_gdn_s_ptrs"][:, r] = bufs["gdn_s_base_ptrs"][:, s_r]
                bufs["paginas_por_req"][:b_df].fill_(pag_segura)
                bufs["bt_cache_faixas_hg"][:b_df] = [(-1, -1)] * b_df
                if "h2d_tgt_tudo" in bufs:
                    bufs["h2d_tgt_tudo"].copy_(bufs["h_h2d_tgt_tudo"], non_blocking=True)
                elif "h2d_tgt_din" in bufs:
                    bufs["h2d_tgt_din"].copy_(bufs["h_h2d_tgt_din"], non_blocking=True)
                    bufs["h2d_tgt_ptrs"].copy_(bufs["h_h2d_tgt_ptrs"], non_blocking=True)
                else:
                    bufs["ids_target"][:L].copy_(bufs["h_ids_target"][:L], non_blocking=True)
                    bufs["ids_ple_ext"][: b_df * (t_df + 2)].copy_(
                        bufs["h_ids_ple_ext"][: b_df * (t_df + 2)], non_blocking=True
                    )
                    bufs["pos_por_req"][:b_df].copy_(bufs["h_pos_por_req"][:b_df], non_blocking=True)
                    bufs["mrope_delta"][:b_df].copy_(bufs["h_mrope_delta"][:b_df], non_blocking=True)
                    bufs["ple_conv_ptrs"][:b_df].copy_(bufs["h_ple_conv_ptrs"][:b_df], non_blocking=True)
                    bufs["gdn_conv_ptrs"][:, :b_df].copy_(bufs["h_gdn_conv_ptrs"][:, :b_df], non_blocking=True)
                    bufs["gdn_s_ptrs"][:, :b_df].copy_(bufs["h_gdn_s_ptrs"][:, :b_df], non_blocking=True)
                    if "slot_ids_lote" in bufs and "h_slot_ids_lote" in bufs:
                        bufs["slot_ids_lote"][:b_df].copy_(bufs["h_slot_ids_lote"][:b_df], non_blocking=True)
            eh_cuda = bool(getattr(motor_df.dispositivo, "type", str(motor_df.dispositivo)) == "cuda")
            if eh_cuda:
                t.cuda.synchronize()
            for eh_longo_df in (0, 1):
                self._executar_megagrafo_dflash2_hipgraph_flash(b_df, t_df, eh_longo_df, eh_greedy=True)
                if eh_cuda:
                    t.cuda.synchronize()
                self._executar_megagrafo_dflash2_hipgraph_flash(b_df, t_df, eh_longo_df, eh_greedy=False)
                if eh_cuda:
                    t.cuda.synchronize()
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
            self._executar_megagrafo_dflash2_hipgraph_flash(b_df, t_df, 0, eh_greedy=False)
            if eh_cuda:
                t.cuda.synchronize()
            with t.inference_mode(False), t.no_grad():
                gbuf.temps_dev.zero_()
                gbuf.greedy_mask_dev.fill_(1)
                vbuf.top_p_dev.fill_(1.0)
                vbuf.erro_verif_out.zero_()
            pares.append((b_df, t_df))

        # Aquece `_amostrar_logits` (prefill `temp=0.7, top_p=0.95`: `softmax`/`topk`/`sort`/`cumsum`/`multinomial`)
        # no startup para evitar carga lazy de módulos ATen/rocPRIM no 1º caso estocástico.
        if (
            pares
            and bool(getattr(motor_df.dispositivo, "type", str(motor_df.dispositivo)) == "cuda")
            and "lm_logits_bf16" in bufs
            and callable(getattr(self, "_amostrar_logits", None))
        ):
            with t.inference_mode(False), t.no_grad():
                bufs["lm_logits_bf16"][0].zero_()
                self._amostrar_logits(bufs["lm_logits_bf16"][0], 0.7, 0.95)
                t.cuda.synchronize()
        return pares

    def _enfileirar_d2h_dflash2_flash(
        self,
        st_df: _StagingDFlash2Flash,
        gbuf: Any,
        vbuf: Any,
        bufs: dict[str, Any],
        b_exec: int,
        nb: bool,
    ) -> None:
        """Enfileira o D2H compacto (<= 280 B) do Mega-Grafo DFlash2 sem criar `TensorImpl` extra por passo.

        @param st_df Staging pinned pré-alocado de `(b_exec, t_passo)`.
        @param gbuf Buffers de grafo do `MotorRascunhoDFlash2HIP`.
        @param vbuf Buffers do verificador GPU.
        @param bufs Dicionário `_hg_bufs` do Flash-Next.
        @param b_exec Bucket ativo (`1..max_b`).
        @param nb Se `True` (CUDA/HIP), realiza cópias assíncronas `non_blocking=True`.
        @return None
        @llmdoc Cacheia a view `aceitos_por_req[:b_exec]` em `st_df` (0 slicing no caminho quente) e enfileira
                D2H logo após `grafo.replay()` sem `cuda.Event` (padrão Onda 3 ROCr).
        """
        aceitos_base = bufs["aceitos_por_req"]
        if st_df.ref_aceitos_gpu_base is not aceitos_base or st_df.view_aceitos_gpu is None:
            st_df.view_aceitos_gpu = aceitos_base[:b_exec]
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

    def _aguardar_d2h_dflash2_flash(self, nb: bool) -> None:
        """Sincroniza apenas a stream ativa após D2H do Mega-Grafo DFlash2 (no-op em CPU/stubs)."""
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

    def _consumir_pacote_dflash2_flash_e_overlap(
        self,
        trabalhos: list[_TrabalhoDecodificacao],
        b_exec: int,
        t_passo: int,
        entradas_por_req: list[list[int]],
        pos_antes_por_req: list[int],
        slot_pad_df: int,
        *,
        algum_temp: bool,
        permitir_overlap: bool,
        d2h_ja_enfileirado: bool,
    ) -> None:
        """Sincroniza/valida o pacote D2H DFlash2, dispara overlap N+1 antes do trabalho host e finaliza o passo N.

        @param trabalhos Trabalhos ativos do passo N (`1 <= len <= max_b`).
        @param b_exec Bucket de lote (`1..max_b`).
        @param t_passo Largura do bloco DFlash2 (`8` ou `4`).
        @param entradas_por_req Blocos `[T]` enviados ao target no passo N.
        @param pos_antes_por_req Posições lógicas iniciais de cada trabalho no passo N.
        @param slot_pad_df Vaga segura de padding DFlash2.
        @param algum_temp Se `True`, algum trabalho do lote usa amostragem `temp > 0`.
        @param permitir_overlap Se `True`, dispara `grafo_next.replay()` do passo N+1 antes do Estágio 3 host.
        @param d2h_ja_enfileirado Se `True`, o D2H já foi enfileirado após o `replay()` (voo de overlap).
        @return None
        @throws RuntimeError Se `erro_verif != 0` ou `erro_topk != 0` (D-R32-1 fail-loud).
        @throws ValueError Se `aceitos` estiver fora de `[1, t_passo]`.
        @llmdoc Ciclo 5D: combina histerese adaptativa lossless (`FLASH_DFLASH2_AL_MIN`) com Overlap Host-GPU de
                1 passo no Mega-Grafo DFlash2. Só dispara N+1 quando N não teve EOS/max_tokens/stop/cancelamento/
                rebaixamento por histerese (0 rollback necessário); captura `draft_pendente_h` na janela inicial
                de avaliação/confirmação (`<= passos_min` em greedy, `<= passos_min + confirm_min - 1 = 10` em `T>0`)
                e na janela de re-sonda (`<= sonda_passos = 6`), liberando imediatamente em vagas saudáveis para
                garantir 0% de overhead no regime estacionário DFlash2 (rebaixamentos tardios raros após essa janela
                permanecem 100% lossless `δ = 0` no modelo alvo, idêntico ao comportamento de `main`), e omite D2D de
                `h_alvo_ultimo` enquanto o lote permanece em sequência contínua de overlap DFlash2.
        """
        t = self.torch
        bufs = self._hg_bufs
        assert bufs is not None
        motor_df = self._dflash2_motor
        st_df = self._obter_staging_dflash2(b_exec, t_passo)
        gbuf = motor_df.obter_buffers_grafo(b_exec, t_passo)
        vbuf = motor_df.obter_buffers_verificacao(b_exec, t_passo)
        nb = bool(getattr(motor_df.dispositivo, "type", str(motor_df.dispositivo)) == "cuda")
        n_ativos = len(trabalhos)

        if not d2h_ja_enfileirado:
            self._enfileirar_d2h_dflash2_flash(st_df, gbuf, vbuf, bufs, b_exec, nb)
        self._aguardar_d2h_dflash2_flash(nb)

        if int(st_df.mv_erro_verif[0]) != 0:
            st_df.ultima_assinatura_bloco = None
            raise RuntimeError(
                f"Falha numérica (NaN/+Inf) detectada em mk_dflash2_verificar_bloco_dev (Flash-Next B={b_exec}, D-R32-1 fail-loud)."
            )
        if int(st_df.mv_erro_topk[0]) != 0:
            st_df.ultima_assinatura_bloco = None
            raise RuntimeError(
                f"Falha numérica (NaN/+Inf) detectada em mk_dflash2_lm_head_topk16_bf16 (Flash-Next B={b_exec}, D-R32-1 fail-loud)."
            )

        # Estágio 1: extrai resultados validados dos buffers pinned para locais Python (antes de eventual replay N+1).
        mv_acc = st_df.mv_num_aceitos
        np_toks = st_df.np_tokens_aceitos
        np_blks = st_df.np_ids_bloco_out
        aceitos_por_req: list[int] = []
        novos_por_req: list[list[int]] = []
        comprometidos_por_req: list[list[int]] = []
        pos_next_por_req: list[int] = []
        prox_blocos_por_req: list[list[int]] = []
        rebaixou_algum = False

        al_min = float(getattr(self, "_dflash2_al_min", DFLASH2_AL_MIN_FLASH_PADRAO))
        passos_min = int(getattr(self, "_dflash2_histerese_passos_min", DFLASH2_HISTERESE_PASSOS_MIN_PADRAO))
        x_hc_buf = bufs.get("x_hc")

        for r in range(n_ativos):
            aceitos = int(mv_acc[r])
            if not (1 <= aceitos <= t_passo):
                st_df.ultima_assinatura_bloco = None
                raise ValueError(f"aceitos={aceitos} fora de [1, {t_passo}] em _executar_passo_lote_dflash2_flash")
            novos_toks: list[int] = np_toks[r, :aceitos].tolist()
            ent_r = entradas_por_req[r]
            pos_ant = pos_antes_por_req[r]
            pos_next = pos_ant + aceitos
            prox_blk: list[int] = np_blks[r].tolist()

            aceitos_por_req.append(aceitos)
            novos_por_req.append(novos_toks)
            comprometidos_por_req.append(ent_r[:aceitos])
            pos_next_por_req.append(pos_next)
            prox_blocos_por_req.append(prox_blk)

            st = trabalhos[r].estado
            assert st is not None
            passos_antes = int(getattr(st, "dflash2_passos_slot", 0))
            estava_em_sonda = bool(getattr(st, "dflash2_sonda_ativa", False))
            modo_temp_cap = (
                float(trabalhos[r].temperatura) > 0.0
                and float(getattr(self, "_dflash2_razao_mtp3", DFLASH2_RAZAO_MTP3_PADRAO)) > 0.0
            )
            margem_confirm = (DFLASH2_HISTERESE_TEMP_CONFIRM_PASSOS - 1) if modo_temp_cap else 0
            limite_cap_draft = (
                int(getattr(self, "_dflash2_rehabilitar_sonda_passos", DFLASH2_REHABILITAR_SONDA_PASSOS_PADRAO))
                if estava_em_sonda
                else (passos_min + margem_confirm)
            )
            # Captura limitada à janela inicial/confirmação (`<= 8` greedy, `<= 10` em `T>0`) e re-sonda (`<= 6`),
            # evitando qualquer cópia D2D ou quebra de overlap no regime estacionário saudável (A9).
            if (
                al_min > 0.0
                and passos_antes < limite_cap_draft
                and x_hc_buf is not None
                and (
                    (st.draft_pendente_pos is not None and int(st.draft_pendente_pos) + len(st.draft_pendente_ids) == pos_ant)
                    or (st.draft_pendente_pos is None and int(getattr(st, "draft_pos_sinc", -1)) == pos_ant)
                )
            ):
                row0_h = r * t_passo
                if st.draft_pendente_pos is None:
                    st.draft_pendente_pos = pos_ant
                st.draft_pendente_h.append(x_hc_buf[row0_h : row0_h + aceitos].detach().clone())
                st.draft_pendente_ids.extend(novos_toks)

            rebaixou_r = self._atualizar_histerese_dflash2_slot(
                st, aceitos, temperatura=float(trabalhos[r].temperatura)
            )
            if rebaixou_r:
                rebaixou_algum = True
            elif (
                (estava_em_sonda and not bool(getattr(st, "dflash2_sonda_ativa", False)))
                or (
                    not estava_em_sonda
                    and st.dflash2_passos_slot >= passos_min
                    and (
                        st.dflash2_passos_slot >= limite_cap_draft
                        or int(getattr(st, "dflash2_abaixo_consecutivos", 0)) == 0
                    )
                )
            ) and st.draft_pendente_h:
                # Passou da janela de avaliação/confirmação ou sonda sem rebaixar: libera tensores transitórios.
                st.draft_pendente_pos = None
                st.draft_pendente_h.clear()
                st.draft_pendente_ids.clear()

        # Estágio 2: tenta launch-ahead Overlap Host-GPU (passo N+1) ANTES de extend/lookup/decode/fila_saida.put!
        voo_lancado = False
        consumir_padrao = (
            getattr(self._consumir_lote_tokens_trabalho, "__func__", None)
            is MotorStandaloneMI300._consumir_lote_tokens_trabalho
        )
        overlap_ativo = (
            permitir_overlap
            and bool(getattr(self, "_flash_overlap_host_lote", True))
            and bool(getattr(self, "_dflash2_overlap_host", True))
            and not rebaixou_algum
            and consumir_padrao
        )
        if overlap_ativo:
            eos_ids = getattr(self, "eos_ids", ())
            colunas_qsa_ef = int(getattr(self, "colunas_qsa", bufs["paginas_por_req"].shape[1]))
            cap_pag_qsa = colunas_qsa_ef * PAGINA_QSA
            bt_cache = bufs["bt_cache_faixas_hg"]
            ptrs_cache = bufs.get("ptrs_slots_cache_hg")
            pode_ov = True
            max_pos_fim_next = 0
            for r, trab in enumerate(trabalhos):
                st = trab.estado
                assert st is not None
                aceitos_r = aceitos_por_req[r]
                novos_r = novos_por_req[r]
                pos_next_r = pos_next_por_req[r]
                prox_blk_r = prox_blocos_por_req[r]
                if (
                    trab.cancelado.is_set()
                    or getattr(trab, "_encerrado", False)
                    or bool(trab.parar)
                    or (trab.decod is not None and bool(getattr(trab.decod, "_parar", None)))
                    or (trab.parar_em_eos and any(tk in eos_ids for tk in novos_r))
                    or (len(trab.gerados) + aceitos_r >= trab.max_tokens)
                    or (pos_next_r + t_passo > self.contexto_max)
                    or (pos_next_r + t_passo > cap_pag_qsa)
                    or ((len(st.paginas) << 4) < pos_next_r + t_passo)
                    or (bt_cache[r] != (st.slot_id, st.bt_versao))
                    or (ptrs_cache is not None and ptrs_cache[r] != st.slot_id)
                    or any(tk < 0 or tk >= VOCAB_QWEN38 for tk in prox_blk_r)
                ):
                    pode_ov = False
                    break
                if pos_next_r + t_passo > max_pos_fim_next:
                    max_pos_fim_next = pos_next_r + t_passo

            if pode_ov:
                eh_longo_next = 1 if max_pos_fim_next > LIMIAR_QSA_FLASH_CAUSAL else 0
                modo_verif = self._dflash2_modo_verif()
                algum_pp_df_ov = any(float(getattr(tr_p, "presence_penalty", 0.0)) != 0.0 for tr_p in trabalhos)
                eh_greedy_df_ov = (not bool(algum_temp)) and (not algum_pp_df_ov)
                grafo_next = getattr(self, "_hg_grafos_megagrafo_dflash2", {}).get(
                    (int(b_exec), int(t_passo), int(eh_longo_next), int(modo_verif), eh_greedy_df_ov)
                )
                if grafo_next is not None:
                    tentou_replay = False
                    try:
                        np_ids = bufs["np_ids_target"]
                        np_ple = bufs["np_ids_ple_ext"]
                        np_pos = bufs["np_pos_por_req"]
                        stride_ple = t_passo + 2
                        for r, trab in enumerate(trabalhos):
                            st = trab.estado
                            assert st is not None
                            aceitos_r = aceitos_por_req[r]
                            comp_r = comprometidos_por_req[r]
                            prox_blk_r = prox_blocos_por_req[r]
                            if aceitos_r >= 2:
                                tok_m2 = comp_r[aceitos_r - 2]
                                tok_m1 = comp_r[aceitos_r - 1]
                            else:
                                cache_toks = st.tokens_em_cache
                                tok_m2 = int(cache_toks[-1]) if cache_toks else EOS_PLE_QWEN38
                                tok_m1 = comp_r[0]
                            base_m = r * t_passo
                            np_ids[base_m : base_m + t_passo] = prox_blk_r
                            base_p = r * stride_ple
                            np_ple[base_p + 0] = tok_m2
                            np_ple[base_p + 1] = tok_m1
                            np_ple[base_p + 2 : base_p + stride_ple] = prox_blk_r
                            np_pos[r] = pos_next_por_req[r]
                            st_df.np_pos_bloco_ini[r] = pos_next_por_req[r] - int(getattr(st, "dflash2_pos_base", 0))
                        for r_pad_df in range(n_ativos, b_exec):
                            st_df.np_pos_bloco_ini[r_pad_df] = 0

                        with t.inference_mode(False), t.no_grad():
                            if "h2d_tgt_din" in bufs:
                                bufs["h2d_tgt_din"].copy_(bufs["h_h2d_tgt_din"], non_blocking=nb)
                            else:
                                L_ov = b_exec * t_passo
                                bufs["ids_target"][:L_ov].copy_(bufs["h_ids_target"][:L_ov], non_blocking=nb)
                                bufs["ids_ple_ext"][: b_exec * stride_ple].copy_(
                                    bufs["h_ids_ple_ext"][: b_exec * stride_ple], non_blocking=nb
                                )
                                bufs["pos_por_req"][:b_exec].copy_(bufs["h_pos_por_req"][:b_exec], non_blocking=nb)
                            if "dflash2_pos_atual" in bufs:
                                bufs["dflash2_pos_atual"][:b_exec].copy_(st_df.h_pos_bloco_ini, non_blocking=nb)
                            if algum_temp:
                                gbuf.uniforms_dev.uniform_(0.0, 1.0)
                                vbuf.uniforms_verif_dev.uniform_(0.0, 1.0)
                        tentou_replay = True
                        grafo_next.replay()
                        self._registrar_gdn_replay_sujo(bufs["slots_ativos"][:b_exec])
                        self._enfileirar_d2h_dflash2_flash(st_df, gbuf, vbuf, bufs, b_exec, nb)
                        self._total_passos_megagrafo_dflash2 = (
                            int(getattr(self, "_total_passos_megagrafo_dflash2", 0)) + 1
                        )
                        self._passos_por_bucket[b_exec] = self._passos_por_bucket.get(b_exec, 0) + 1
                        self._passos_hipgraph_por_bucket[b_exec] = self._passos_hipgraph_por_bucket.get(b_exec, 0) + 1
                        self._passos_overlap_dflash2 = int(getattr(self, "_passos_overlap_dflash2", 0)) + 1
                        self._passo_megagrafo_em_voo = {
                            "modo": "dflash2",
                            "trabalhos": tuple(trabalhos),
                            "b_exec": int(b_exec),
                            "t_passo": int(t_passo),
                            "eh_longo_target": int(eh_longo_next),
                            "entradas_por_req": [list(b_p) for b_p in prox_blocos_por_req],
                            "pos_antes_por_req": list(pos_next_por_req),
                            "slot_pad_df": int(slot_pad_df),
                            "algum_temp": bool(algum_temp),
                            "d2h_enfileirado": True,
                        }
                        voo_lancado = True
                    except Exception as exc:
                        if not tentou_replay and self._eh_erro_prep_overlap_recuperavel(exc):
                            self._passo_megagrafo_em_voo = None
                            self._registrar_falha_prep_overlap("dflash2", exc)
                            voo_lancado = False
                        else:
                            self._passo_megagrafo_em_voo = None
                            self._aguardar_d2h_dflash2_flash(nb)
                            raise

        # Quando não há passo N+1 em voo (saída/parada/rebaixamento/sem overlap), materializa `h_alvo_ultimo` agora!
        if not voo_lancado and x_hc_buf is not None:
            buf_h_slots = getattr(self, "_buf_h_alvo_por_slot", None)
            for r, trab in enumerate(trabalhos):
                st = trab.estado
                assert st is not None
                row_ult = r * t_passo + (aceitos_por_req[r] - 1)
                if buf_h_slots is not None:
                    buf_slot = buf_h_slots[st.slot_id]
                    buf_slot.copy_(x_hc_buf[row_ult : row_ult + 1], non_blocking=nb)
                    st.h_alvo_ultimo = buf_slot
                else:
                    st.h_alvo_ultimo = x_hc_buf[row_ult : row_ult + 1].detach().clone()

        # Estágio 3: atualiza estado canônico dos slots, Lookup, métricas e emite eventos (em paralelo com N+1!).
        prox_assinatura: list[tuple[int, int, int]] = []
        todos_continuam = True
        try:
            for r, trab in enumerate(trabalhos):
                st = trab.estado
                assert st is not None
                aceitos = aceitos_por_req[r]
                novos_toks = novos_por_req[r]
                comprometidos = comprometidos_por_req[r]
                pos_next = pos_next_por_req[r]
                prox_blk = prox_blocos_por_req[r]

                st.gdn_write_pos = 0
                st.num_accepted_prev = 1
                st._ple_ngram_sujo_hipgraph = True
                st.tokens_em_cache.extend(comprometidos)
                self._lookup_adicionar(st, comprometidos, registrar_compartilhado=False)
                self._acumular_lookup_compartilhado_trabalho(trab, comprometidos)

                self._total_passos_mtp += 1
                self._total_tokens_aceitos_mtp += aceitos
                self._total_passos_dflash2 += 1
                self._total_tokens_aceitos_dflash2 += aceitos
                trab.passos_mtp += 1
                trab.tokens_mtp += aceitos
                trab.passos_dflash2 += 1
                trab.tokens_dflash2 += aceitos
                trab.soma_lote_exec += b_exec
                trab.pos_atual = pos_next
                st.dflash2_pos_sinc = pos_next

                parou = self._consumir_lote_tokens_trabalho(trab, novos_toks)
                if not parou and (len(trab.gerados) >= trab.max_tokens or trab.pos_atual + T_PASSO_MTP > self.contexto_max):
                    trab.motivo_fim = "max_tokens"
                    parou = True

                if not parou:
                    prox_anc = int(novos_toks[-1])
                    trab.tok_atual = prox_anc
                    if rebaixou_algum:
                        todos_continuam = False
                        trab.dflash2_bloco_ids = []
                        trab.dflash2_cand_ids = None
                        trab.dflash2_q_probs = None
                        # Transição limpa DFlash2 -> MTP3: semeia os 3 rascunhos frescos já produzidos pela GPU!
                        if len(prox_blk) >= 1 + PASSOS_DRAFT_MTP and all(
                            0 <= int(prox_blk[k]) < VOCAB_QWEN38 for k in range(1, 1 + PASSOS_DRAFT_MTP)
                        ):
                            trab.drafts = [int(prox_blk[1]), int(prox_blk[2]), int(prox_blk[3])]
                    else:
                        trab.dflash2_bloco_ids = prox_blk
                        trab.dflash2_cand_ids = None
                        trab.dflash2_q_probs = None
                        prox_assinatura.append((int(st.slot_id), int(trab.pos_atual), prox_anc))
                else:
                    todos_continuam = False
                    trab.tok_atual = -1
                    trab.dflash2_bloco_ids = []
                    trab.dflash2_cand_ids = None
                    trab.dflash2_q_probs = None
        except Exception:
            if voo_lancado:
                self._drenar_passo_megagrafo_em_voo_se_ativo(descartar_em_falha=True)
            raise

        st_df.ultima_assinatura_bloco = (
            tuple(prox_assinatura) if (todos_continuam and len(prox_assinatura) == n_ativos) else None
        )

    def _executar_passo_lote_dflash2_flash(
        self,
        trabalhos: list[_TrabalhoDecodificacao],
        b_exec: int,
        t_passo: int,
    ) -> None:
        """Executa 1 passo completo DFlash2 no Flash-Next (`B=1..4 T=8`, `L<=32`) via Mega-Grafo único (`δ = 0`).

        @param trabalhos Lista de requisições ativas elegíveis (`estado.dflash2_valido == True`).
        @param b_exec Bucket de lote (`1..max_b`).
        @param t_passo Largura do bloco (`8` em `B<=4`, `4` em `B>=5`).
        @return None
        @llmdoc 1 único replay de HIP Graph executa Target (`hc_mean` + `mk_fn_lm_head_logits_bf16`) ->
                `mk_dflash2_verificar_bloco_dev` (greedy, `bloco` Sun et al., `leviathan` ou lote misto) ->
                `mk_fn_commit_rollback_batched` (`b_cap=4, t_cap=8` em `T=8`) -> DFlash2 Draft ABI v3, seguido de
                D2H compacto (<= 280 B), Overlap Host-GPU de 1 passo e histerese adaptativa (`FLASH_DFLASH2_AL_MIN`).
        """
        permitir_overlap = bool(getattr(self, "_overlap_autorizado_passo", False))
        voo = getattr(self, "_passo_megagrafo_em_voo", None)
        if (
            voo is not None
            and voo.get("modo") == "dflash2"
            and int(voo["b_exec"]) == int(b_exec)
            and int(voo["t_passo"]) == int(t_passo)
            and voo["trabalhos"] == tuple(trabalhos)
        ):
            self._passo_megagrafo_em_voo = None
            self._consumir_pacote_dflash2_flash_e_overlap(
                trabalhos,
                b_exec,
                t_passo,
                voo["entradas_por_req"],
                voo["pos_antes_por_req"],
                int(voo["slot_pad_df"]),
                algum_temp=bool(voo.get("algum_temp", False)),
                permitir_overlap=permitir_overlap,
                d2h_ja_enfileirado=bool(voo.get("d2h_enfileirado", False)),
            )
            return

        bufs = self._hg_bufs
        assert bufs is not None
        n_ativos = len(trabalhos)
        L = b_exec * t_passo
        slot_pad_df = self._dflash2_slot_pad(trabalhos)

        # 1. Garante que `gbuf(b_exec, t_passo)` contém os blocos/probs coerentes do lote atual (0 re-propostas no estado estacionário).
        st_df = self._obter_staging_dflash2(b_exec, t_passo)
        assinatura_esperada = tuple(
            (int(tr.estado.slot_id), int(tr.pos_atual), int(tr.tok_atual))
            for tr in trabalhos
            if tr.estado is not None
        )
        precisa_propor = (
            st_df.ultima_assinatura_bloco != assinatura_esperada
            or any(
                len(tr.dflash2_bloco_ids) != t_passo or int(tr.dflash2_bloco_ids[0]) != int(tr.tok_atual)
                for tr in trabalhos
            )
        )
        if precisa_propor:
            self._dflash2_propor_inicial_lote(b_exec, t_passo, trabalhos, slot_pad_df)
            st_df.ultima_assinatura_bloco = assinatura_esperada

        # 2. Prepara staging H2D target (idêntico ao caminho HIP Graph Occ=4, com validação fail-loud).
        np_ids = bufs["np_ids_target"]
        np_ple = bufs["np_ids_ple_ext"]
        np_pos = bufs["np_pos_por_req"]
        np_mrope = bufs["np_mrope_delta"]
        np_slot_ids = bufs.get("np_slot_ids_lote")
        np_ple_ptrs = bufs["np_ple_conv_ptrs"]
        np_gdn_c_ptrs = bufs["np_gdn_conv_ptrs"]
        np_gdn_s_ptrs = bufs["np_gdn_s_ptrs"]
        ple_base = bufs["ple_conv_base_ptrs"]
        gdn_c_base = bufs["gdn_conv_base_ptrs"]
        gdn_s_base = bufs["gdn_s_base_ptrs"]
        bt_cache = bufs["bt_cache_faixas_hg"]
        ptrs_cache = bufs.get("ptrs_slots_cache_hg")
        ptrs_sujo = ptrs_cache is None
        colunas_qsa_ef = int(getattr(self, "colunas_qsa", bufs["paginas_por_req"].shape[1]))
        cap_pag_qsa = colunas_qsa_ef * PAGINA_QSA

        entradas_por_req: list[list[int]] = []
        pos_antes_por_req: list[int] = []
        bt_sujas: list[tuple[int, int, int, tuple[int, int], int]] = []
        ptrs_sujas: list[tuple[int, int]] = []
        max_pos_fim = 0
        stride_ple = t_passo + 2

        for r, trab in enumerate(trabalhos):
            st = trab.estado
            assert st is not None
            s = st.slot_id
            pos_atual = int(trab.pos_atual)
            if pos_atual < 0 or pos_atual + t_passo > self.contexto_max or pos_atual + t_passo > cap_pag_qsa:
                raise ValueError(
                    f"pos_atual={pos_atual} + t_passo={t_passo} excede limite QSA/contexto (slot={s})"
                )
            self._consolidar_slot_para_hipgraph(st)
            bufs["slots_ativos"][r] = s
            if np_slot_ids is not None:
                np_slot_ids[r] = s
            if pos_atual + t_passo > max_pos_fim:
                max_pos_fim = pos_atual + t_passo

            chave_bt = (s, st.bt_versao)
            if bt_cache[r] != chave_bt:
                alvo_toks_bt = min(cap_pag_qsa, pos_atual + t_passo)
                n_pags = min(
                    colunas_qsa_ef,
                    max(1, len(st.paginas), (alvo_toks_bt + PAGINA_QSA - 1) // PAGINA_QSA),
                )
                bt_n_pags = bufs.get("bt_n_pags_hg")
                bt_prefixo_versao = bufs.get("bt_prefixo_versao_hg")
                if bt_prefixo_versao is None or len(bt_prefixo_versao) < len(bt_cache):
                    bt_prefixo_versao = [-1] * len(bt_cache)
                    bufs["bt_prefixo_versao_hg"] = bt_prefixo_versao
                ant_bt = bt_cache[r]
                pref_v = int(getattr(st, "bt_versao_prefixo", 0))
                pref_mudou = int(bt_prefixo_versao[r]) != pref_v
                ini_p = (
                    int(bt_n_pags[r])
                    if (
                        not pref_mudou
                        and bt_n_pags is not None
                        and r < len(bt_n_pags)
                        and isinstance(ant_bt, tuple)
                        and len(ant_bt) == 2
                        and ant_bt[0] == s
                        and 0 < int(bt_n_pags[r]) < n_pags
                    )
                    else 0
                )
                bufs["h_paginas_por_req"][r, ini_p:n_pags].copy_(st.bt_cpu[ini_p:n_pags])
                bt_sujas.append((r, ini_p, n_pags, chave_bt, pref_v))

            ent_r = list(trab.dflash2_bloco_ids)
            for tk_chk in ent_r:
                if tk_chk < 0 or tk_chk >= VOCAB_QWEN38:
                    raise ValueError(f"Token DFlash2 fora do vocabulário Flash-Next [0, {VOCAB_QWEN38}): {tk_chk}")
            entradas_por_req.append(ent_r)
            pos_antes_por_req.append(pos_atual)

            base_m = r * t_passo
            np_ids[base_m : base_m + t_passo] = ent_r
            toks_cache = st.tokens_em_cache
            n_tc = len(toks_cache)
            tok_m2 = int(toks_cache[-2]) if n_tc >= 2 else EOS_PLE_QWEN38
            tok_m1 = int(toks_cache[-1]) if n_tc >= 1 else EOS_PLE_QWEN38
            base_p = r * stride_ple
            np_ple[base_p + 0] = tok_m2
            np_ple[base_p + 1] = tok_m1
            np_ple[base_p + 2 : base_p + stride_ple] = ent_r

            np_pos[r] = pos_atual
            np_mrope[r] = int(st.mrope_delta)
            if ptrs_cache is None or ptrs_cache[r] != s:
                if ptrs_cache is not None:
                    ptrs_cache[r] = -1
                    ptrs_sujas.append((r, s))
                np_ple_ptrs[r] = ple_base[s]
                np_gdn_c_ptrs[:, r] = gdn_c_base[:, s]
                np_gdn_s_ptrs[:, r] = gdn_s_base[:, s]
                ptrs_sujo = True

        for r in range(n_ativos, b_exec):
            d_idx = r - n_ativos
            s_dum = self.vagas + d_idx
            bufs["slots_ativos"][r] = s_dum
            if np_slot_ids is not None:
                np_slot_ids[r] = s_dum
            chave_bt_d = (s_dum, 0)
            if bt_cache[r] != chave_bt_d:
                bufs["h_paginas_por_req"][r, :1].copy_(self._bt_dummies_cpu[d_idx][:1])
                bt_sujas.append((r, 0, 1, chave_bt_d, -1))
            base_m = r * t_passo
            np_ids[base_m : base_m + t_passo] = 0
            base_p = r * stride_ple
            np_ple[base_p : base_p + stride_ple] = EOS_PLE_QWEN38
            np_pos[r] = 0
            np_mrope[r] = 0
            if ptrs_cache is None or ptrs_cache[r] != s_dum:
                if ptrs_cache is not None:
                    ptrs_cache[r] = -1
                    ptrs_sujas.append((r, s_dum))
                np_ple_ptrs[r] = ple_base[s_dum]
                np_gdn_c_ptrs[:, r] = gdn_c_base[:, s_dum]
                np_gdn_s_ptrs[:, r] = gdn_s_base[:, s_dum]
                ptrs_sujo = True

        st_df, gbuf, vbuf, algum_temp = self._dflash2_staging_params_e_uniforms(
            b_exec, t_passo, trabalhos, slot_pad_df, gerar_uniforms=True
        )
        algum_pp_df = any(float(getattr(tr_p, "presence_penalty", 0.0)) != 0.0 for tr_p in trabalhos)
        np_pp_df = bufs.get("np_pp_lote_f32")
        if np_pp_df is not None:
            for r_pp_df in range(b_exec):
                np_pp_df[r_pp_df] = (
                    float(getattr(trabalhos[r_pp_df], "presence_penalty", 0.0)) if r_pp_df < n_ativos else 0.0
                )
        nb = bool(getattr(self._dflash2_motor.dispositivo, "type", str(self._dflash2_motor.dispositivo)) == "cuda")
        if "dflash2_pos_atual" in bufs:
            for r_p_df in range(b_exec):
                if r_p_df < n_ativos:
                    st_p_df = trabalhos[r_p_df].estado
                    pos_base_p_df = int(getattr(st_p_df, "dflash2_pos_base", 0)) if st_p_df is not None else 0
                    st_df.np_pos_bloco_ini[r_p_df] = pos_antes_por_req[r_p_df] - pos_base_p_df
                else:
                    st_df.np_pos_bloco_ini[r_p_df] = 0
            bufs["dflash2_pos_atual"][:b_exec].copy_(st_df.h_pos_bloco_ini, non_blocking=nb)

        bt_n_pags_hg = bufs.get("bt_n_pags_hg")
        bt_prefixo_versao_hg = bufs.get("bt_prefixo_versao_hg")
        for r_u, ini_u, n_p_u, chave_bt_u, pref_v_u in bt_sujas:
            bufs["paginas_por_req"][r_u, ini_u:n_p_u].copy_(
                bufs["h_paginas_por_req"][r_u, ini_u:n_p_u], non_blocking=nb
            )
            bt_cache[r_u] = chave_bt_u
            if bt_n_pags_hg is not None and r_u < len(bt_n_pags_hg):
                bt_n_pags_hg[r_u] = n_p_u
            if bt_prefixo_versao_hg is not None and r_u < len(bt_prefixo_versao_hg):
                bt_prefixo_versao_hg[r_u] = pref_v_u

        if ptrs_sujo and "h2d_tgt_tudo" in bufs:
            bufs["h2d_tgt_tudo"].copy_(bufs["h_h2d_tgt_tudo"], non_blocking=nb)
        elif "h2d_tgt_din" in bufs:
            bufs["h2d_tgt_din"].copy_(bufs["h_h2d_tgt_din"], non_blocking=nb)
            if ptrs_sujo:
                bufs["h2d_tgt_ptrs"].copy_(bufs["h_h2d_tgt_ptrs"], non_blocking=nb)
        else:
            bufs["ids_target"][:L].copy_(bufs["h_ids_target"][:L], non_blocking=nb)
            bufs["ids_ple_ext"][: b_exec * stride_ple].copy_(bufs["h_ids_ple_ext"][: b_exec * stride_ple], non_blocking=nb)
            bufs["pos_por_req"][:b_exec].copy_(bufs["h_pos_por_req"][:b_exec], non_blocking=nb)
            bufs["mrope_delta"][:b_exec].copy_(bufs["h_mrope_delta"][:b_exec], non_blocking=nb)
            bufs["ple_conv_ptrs"][:b_exec].copy_(bufs["h_ple_conv_ptrs"][:b_exec], non_blocking=nb)
            bufs["gdn_conv_ptrs"][:, :b_exec].copy_(bufs["h_gdn_conv_ptrs"][:, :b_exec], non_blocking=nb)
            bufs["gdn_s_ptrs"][:, :b_exec].copy_(bufs["h_gdn_s_ptrs"][:, :b_exec], non_blocking=nb)
            if "slot_ids_lote" in bufs and "h_slot_ids_lote" in bufs:
                bufs["slot_ids_lote"][:b_exec].copy_(bufs["h_slot_ids_lote"][:b_exec], non_blocking=nb)
            if "pp_lote_f32" in bufs and "h_pp_lote_f32" in bufs:
                bufs["pp_lote_f32"][:b_exec].copy_(bufs["h_pp_lote_f32"][:b_exec], non_blocking=nb)
        if ptrs_cache is not None:
            for r_p, s_p in ptrs_sujas:
                ptrs_cache[r_p] = s_p

        eh_longo_target = 1 if max_pos_fim > LIMIAR_QSA_FLASH_CAUSAL else 0
        self._materializar_estado_b1_se_pendente()

        # 3. 1 único Mega-Grafo DFlash2: Target (`poda2` greedy ou `logits` temp>0/pp!=0) + Verify + Commit + Draft!
        self._executar_megagrafo_dflash2_hipgraph_flash(
            b_exec, t_passo, eh_longo_target, eh_greedy=(not algum_temp and not algum_pp_df)
        )
        self._passos_por_bucket[b_exec] = self._passos_por_bucket.get(b_exec, 0) + 1
        self._passos_hipgraph_por_bucket[b_exec] = self._passos_hipgraph_por_bucket.get(b_exec, 0) + 1

        # 4+5. Enfileira D2H, valida D-R32-1, dispara eventual overlap N+1 e conclui Estágio 3 host.
        self._enfileirar_d2h_dflash2_flash(st_df, gbuf, vbuf, bufs, b_exec, nb)
        self._consumir_pacote_dflash2_flash_e_overlap(
            trabalhos,
            b_exec,
            t_passo,
            entradas_por_req,
            pos_antes_por_req,
            slot_pad_df,
            algum_temp=algum_temp,
            permitir_overlap=permitir_overlap,
            d2h_ja_enfileirado=True,
        )

    def _executar_passo_lote_mtp3(self, trabalhos: list[_TrabalhoDecodificacao]) -> None:
        """Executa 1 lançamento do megakernel `T=4 + MTP3` (`608 CTAs`) para `N = len(trabalhos)` usuários em paralelo.

        @param trabalhos Lista não vazia de requisições ativas (`1 <= len(trabalhos) <= self.vagas`).
        @return None (atualiza `trabalhos` in-place e enfileira eventos de texto/fim em `trabalho.fila_saida`).
        @llmdoc Reserva páginas QSA individualmente por trabalho antes do lançamento (A14), falhando e liberando
                apenas o trabalho que esgotou o pool sem derrubar os demais. Preenche as faixas `0..N-1` com slots
                reais e `N..B-1` com os slots/páginas dummy dedicados (`self.vagas + d`).
        """
        # Fast-path Overlap Host-GPU (v12): se o passo atual já foi lançado em voo no passo anterior para este
        # mesmo lote, pula `garantir_paginas`, checagem `T=8` e seleção de bucket e coleta direto na GPU!
        voo = getattr(self, "_passo_megagrafo_em_voo", None)
        if voo is not None:
            if voo["trabalhos"] == tuple(trabalhos):
                if voo.get("modo") == "dflash2":
                    self._executar_passo_lote_dflash2_flash(
                        trabalhos,
                        int(voo["b_exec"]),
                        int(voo["t_passo"]),
                    )
                    return
                self._executar_passo_lote_hipgraph_flash(
                    trabalhos,
                    int(voo["b_exec"]),
                    t_passo=T_PASSO_MTP,
                )
                return
            try:
                self._drenar_passo_megagrafo_em_voo_se_ativo()
            except _ErroColetaVooDrenado:
                # `_drenar_passo_megagrafo_em_voo_se_ativo` confirmou erro apenas lógico de coleta com GPU
                # sincronizada, limpou `_passo_megagrafo_em_voo` e falhou/resetou os trabalhos em voo; preserva
                # eventuais trabalhos inocentes de `trabalhos`. Erros HIP/OOM propagam fail-loud!
                pass

        # 1. Garante páginas físicas QSA em 1 única chamada por trabalho antes de escolher o bucket (A14):
        #    quando HIP Graph está ativo, já reserva `pos_atual + T_PASSO_MTP + 2` (cobrindo target + cadeia draft `d2/d3`).
        usa_hg_possivel = bool(getattr(self, "_usar_hipgraph_flash", False)) and (
            getattr(self, "_lib_flash_decode", None) is not None
        )
        prontos: list[_TrabalhoDecodificacao] = []
        finalizados_previos: list[_TrabalhoDecodificacao] = []
        for trab in trabalhos:
            if int(getattr(trab, "tok_atual", 0)) < 0:
                finalizados_previos.append(trab)
                continue
            st = trab.estado
            if st is None:
                self._falhar_trabalho(trab, "RuntimeError: trabalho sem slot associado", resetar_slot=False)
                continue
            alvo_pags = (
                min(self.contexto_max, trab.pos_atual + T_PASSO_MTP + 2)
                if (usa_hg_possivel and trab.pos_atual + T_PASSO_MTP <= self.contexto_max)
                else (trab.pos_atual + T_PASSO_MTP)
            )
            try:
                self._garantir_paginas_slot(st, alvo_pags, pos_escrita_inicio=trab.pos_atual)
            except Exception as exc:
                self._falhar_trabalho(trab, f"{type(exc).__name__}: {exc}", resetar_slot=True)
                continue
            prontos.append(trab)

        if len(prontos) + len(finalizados_previos) != len(trabalhos):
            trabalhos[:] = prontos + finalizados_previos
        if not prontos:
            return
        trabalhos = prontos

        n_ativos = len(trabalhos)
        # 1a. Caminho DFlash2 HIP Graph opt-in (`FLASH_DFLASH2=1`, padrão `0` -> 0 desvios no MTP3!).
        if getattr(self, "_usar_dflash2", False):
            b_exec_df = self._escolher_bucket_lote(n_ativos)
            t_df = self._dflash2_bloco_para_lote(b_exec_df)
            if self._dflash2_rehabilitar_ativo():
                self._preparar_repromocao_dflash2_trabalhos(trabalhos, b_exec_df, t_df)
            if self._dflash2_elegivel_trabalhos(trabalhos, b_exec_df, t_df):
                for trab_df in trabalhos:
                    assert trab_df.estado is not None
                    alvo_pags_df = min(self.contexto_max, trab_df.pos_atual + t_df)
                    self._garantir_paginas_slot(
                        trab_df.estado, alvo_pags_df, pos_escrita_inicio=trab_df.pos_atual
                    )
                self._executar_passo_lote_dflash2_flash(trabalhos, b_exec_df, t_df)
                return
            if any(
                trab_fb.estado is not None and bool(getattr(trab_fb.estado, "dflash2_rebaixado", False))
                for trab_fb in trabalhos
            ):
                self._total_passos_dflash2_rebaixado_histerese = (
                    int(getattr(self, "_total_passos_dflash2_rebaixado_histerese", 0)) + 1
                )
            max_b_df = int(getattr(self, "_dflash2_max_b", DFLASH2_MAX_B_FLASH_PADRAO))
            preservar_taps_rehab = (
                self._dflash2_rehabilitar_ativo()
                and b_exec_df <= max_b_df
                and self._usar_hipgraph_para_bucket(b_exec_df, t_passo=T_PASSO_MTP)
            )
            for trab_fb in trabalhos:
                if trab_fb.estado is not None and trab_fb.estado.dflash2_valido and not preservar_taps_rehab:
                    self._invalidar_dflash2_slot(trab_fb.estado)
                trab_fb.dflash2_bloco_ids = []
                trab_fb.dflash2_cand_ids = None
                trab_fb.dflash2_q_probs = None

        # 1b. Seleção dinâmica do bucket `T=8` (`Lookup K=7`, 0 ms de draft na GPU) para `B in (1, 2)`.
        lotes_t8 = getattr(self, "_lotes_t8", None) or {}
        t8_hg_ativo = self._usar_hipgraph_para_bucket(n_ativos, t_passo=T_PASSO_LOOKUP_T8)
        if (
            ((n_ativos in lotes_t8) or t8_hg_ativo)
            and all(
                trab.permitir_t8
                and trab.pos_atual + T_PASSO_LOOKUP_T8 <= self.contexto_max
                and trab.estado is not None
                and trab.estado.gdn_write_pos <= CAP_REPLAYSSM - T_PASSO_LOOKUP_T8
                for trab in trabalhos
            )
        ):
            propostas_t8: list[list[int]] = []
            for trab in trabalhos:
                assert trab.estado is not None
                propostas_t8.append(self._consultar_lookup_k(trab.estado, trab.tok_atual, max_k=LOOKUP_K_MAX_T8))
            usar_t8 = (
                (n_ativos == 1 and len(propostas_t8[0]) >= LOOKUP_MIN_PROPS_T8)
                or (
                    n_ativos == 2
                    and (
                        (len(propostas_t8[0]) >= 3 and len(propostas_t8[1]) >= 3)
                        or max(len(propostas_t8[0]), len(propostas_t8[1])) >= 5
                    )
                )
            )
            if usar_t8:
                # Garante páginas QSA para a janela `T=8` antes de disparar o bucket `T=8`.
                ok_pags_t8 = True
                for trab in trabalhos:
                    assert trab.estado is not None
                    try:
                        self._garantir_paginas_slot(
                            trab.estado,
                            trab.pos_atual + T_PASSO_LOOKUP_T8,
                            pos_escrita_inicio=trab.pos_atual,
                        )
                    except Exception:
                        ok_pags_t8 = False
                        break
                if ok_pags_t8:
                    self._materializar_estado_b1_se_pendente()
                    if t8_hg_ativo:
                        try:
                            self._executar_passo_lote_hipgraph_flash(
                                trabalhos, n_ativos, t_passo=T_PASSO_LOOKUP_T8, propostas_t8=propostas_t8
                            )
                            return
                        except _FallbackHipGraphCaptura:
                            if bool(getattr(self, "_modo_pular_n5_hipgraph", False)) or (
                                getattr(self, "backend", object()) is None
                            ):
                                raise RuntimeError(
                                    f"Fallback T=8 para persistente.hsaco indisponível em B={n_ativos}: "
                                    "os grafos N5 foram omitidos no boot (modo_pular_n5=True / backend=None)."
                                )
                    if n_ativos in lotes_t8:
                        self._garantir_gdn_comitado_slots(
                            [tr.estado.slot_id for tr in trabalhos if tr.estado is not None]
                        )
                        for trab in trabalhos:
                            st = trab.estado
                            if st is not None:
                                if st.dflash2_valido:
                                    self._invalidar_dflash2_slot(st)
                                if st._ple_ngram_sujo_hipgraph:
                                    self._sincronizar_ple_ngram_slot_flash(st)
                        self._executar_passo_lote_t8(trabalhos, propostas_t8)
                        return

        # 1c. Descarrega eventual KV pendente do draft MTP (acumulado em passos `T=8`) antes do grafo `T=4`.
        for trab in trabalhos:
            st = trab.estado
            if st is not None and st.draft_pendente_h:
                self._sincronizar_draft_pendente(st)

        # Nota (A9): alternar entre `persistente.hsaco` e HIP Graph conforme `B` cruza `FLASH_HIPGRAPH_MIN_B`
        # altera a ordem associativa BF16/FP32 das reduções; verificação de divergência em silício requer A/B na MI300X.
        b_exec = self._escolher_bucket_lote(n_ativos)
        if self._usar_hipgraph_para_bucket(b_exec, t_passo=T_PASSO_MTP):
            try:
                self._executar_passo_lote_hipgraph_flash(trabalhos, b_exec, t_passo=T_PASSO_MTP)
                return
            except _FallbackHipGraphCaptura:
                pass

        for trab in trabalhos:
            st = trab.estado
            if st is not None:
                if st.dflash2_valido:
                    self._invalidar_dflash2_slot(st)
                if st._ple_ngram_sujo_hipgraph:
                    self._sincronizar_ple_ngram_slot_flash(st)
        self._materializar_estado_b1_se_pendente()
        self._garantir_gdn_comitado_slots(
            [tr.estado.slot_id for tr in trabalhos if tr.estado is not None]
        )

        if bool(getattr(self, "_modo_pular_n5_hipgraph", False)) or (getattr(self, "backend", object()) is None):
            raise RuntimeError(
                f"Fallback T=4 para persistente.hsaco indisponível no bucket B={b_exec}: "
                "os grafos N5 foram omitidos no boot (modo_pular_n5=True / backend=None)."
            )
        try:
            ctx = self._lotes[b_exec]
        except KeyError as exc:
            raise RuntimeError(
                f"Bucket B={b_exec} ausente em _lotes de persistente.hsaco "
                f"(disponíveis={sorted(getattr(self, '_lotes', {}).keys())})"
            ) from exc
        self._passos_por_bucket[b_exec] = self._passos_por_bucket.get(b_exec, 0) + 1

        # 2. Preenche controles das faixas ativas (`0..n_ativos-1`) diretamente nas visões NumPy zero-copy pinned.
        np_target_ids = ctx.np_target_ids
        np_ple_ids = ctx.np_ple_ids
        np_ple_slot = ctx.np_ple_slot
        np_ple_acc = ctx.np_ple_acc
        np_qsa_slot = ctx.np_qsa_slot
        np_qsa_lpos = ctx.np_qsa_lpos
        np_qsa_cslot = ctx.np_qsa_cslot
        np_qsa_pos = ctx.np_qsa_pos
        np_qsa_seqlen = ctx.np_qsa_seqlen
        np_gdn_slot = ctx.np_gdn_slot
        np_gdn_acc = ctx.np_gdn_acc
        np_gdn_wp = ctx.np_gdn_wp

        np_target_ids[ctx.M] = 0
        for r, trab in enumerate(trabalhos):
            st = trab.estado
            assert st is not None
            s = st.slot_id
            wp = st.gdn_write_pos
            acc_prev = st.num_accepted_prev
            pos_atual = trab.pos_atual
            pags = st.paginas

            # Atualiza linha `r` da `block_table` somente se o slot ou a versão de páginas mudou.
            chave_bt = (s, st.bt_versao)
            if ctx.bt_cache_faixas[r] != chave_bt:
                ctx.ctl_qsa_bt[r].copy_(st.bt_cpu, non_blocking=True)
                ctx.bt_cache_faixas[r] = chave_bt

            base_m = r * T_PASSO_MTP
            d0, d1, d2 = int(trab.drafts[0]), int(trab.drafts[1]), int(trab.drafts[2])
            tok_a = int(trab.tok_atual)
            np_target_ids[base_m + 0] = tok_a
            np_target_ids[base_m + 1] = d0
            np_target_ids[base_m + 2] = d1
            np_target_ids[base_m + 3] = d2

            np_ple_ids[base_m + 0] = tok_a
            np_ple_ids[base_m + 1] = d0
            np_ple_ids[base_m + 2] = d1
            np_ple_ids[base_m + 3] = d2
            np_ple_slot[r] = s
            np_ple_acc[r] = acc_prev

            delta_mrope = int(st.mrope_delta)
            for j in range(T_PASSO_MTP):
                pj = pos_atual + j
                p_fis = pags[pj // PAGINA_QSA]
                off_p = pj % PAGINA_QSA
                mj = base_m + j
                np_qsa_slot[mj] = p_fis * PAGINA_QSA + off_p
                np_qsa_lpos[mj] = pj
                np_qsa_cslot[mj] = (
                    (p_fis * PAGINA_COMPRIMIDA_QSA + (off_p // RATIO_QSA))
                    if ((pj + 1) % RATIO_QSA == 0)
                    else -1
                )
                # `target.qsa.positions` (`ctl_qsa_pos`) é usado exclusivamente para M-RoPE de Q/K/Indexer Q
                # (e propagado pelos CORPOS 30/31 ao draft MTP), separado de `logical_positions` / `slot_mapping`.
                pj_rope = pj + delta_mrope if delta_mrope == 0 else max(0, pj + delta_mrope)
                np_qsa_pos[0, mj] = pj_rope
                np_qsa_pos[1, mj] = pj_rope
                np_qsa_pos[2, mj] = pj_rope

            np_qsa_seqlen[r] = pos_atual + T_PASSO_MTP
            np_gdn_slot[r] = s
            np_gdn_acc[r] = acc_prev
            np_gdn_wp[s] = wp

        # 3. Preenche eventuais faixas dummy (`n_ativos..b_exec-1`) com slots e páginas dedicados disjuntos.
        for r in range(n_ativos, b_exec):
            d_idx = r - n_ativos
            s_dum = self.vagas + d_idx
            p_dum = self._pagina_dummy_base + d_idx

            chave_bt_d = (s_dum, 0)
            if ctx.bt_cache_faixas[r] != chave_bt_d:
                ctx.ctl_qsa_bt[r].copy_(self._bt_dummies_cpu[d_idx], non_blocking=True)
                ctx.bt_cache_faixas[r] = chave_bt_d

            base_m = r * T_PASSO_MTP
            for j in range(T_PASSO_MTP):
                mj = base_m + j
                np_target_ids[mj] = 0
                np_ple_ids[mj] = 0
                np_qsa_slot[mj] = p_dum * PAGINA_QSA + j
                np_qsa_lpos[mj] = j
                np_qsa_cslot[mj] = (p_dum * PAGINA_COMPRIMIDA_QSA) if (j == 3) else -1
                np_qsa_pos[0, mj] = j
                np_qsa_pos[1, mj] = j
                np_qsa_pos[2, mj] = j

            np_ple_slot[r] = s_dum
            np_ple_acc[r] = 1
            np_qsa_seqlen[r] = T_PASSO_MTP
            np_gdn_slot[r] = s_dum
            np_gdn_acc[r] = 1
            np_gdn_wp[s_dum] = 0

        # 4. Transfere controles H2D e dispara UM único replay GPU para todo o lote `B`.
        ctx.ctl_target_ids.copy_(ctx.h_target_ids, non_blocking=True)
        ctx.ctl_ple_ids.copy_(ctx.h_ple_ids, non_blocking=True)
        ctx.ctl_ple_slot_in.copy_(ctx.h_ple_slot, non_blocking=True)
        ctx.ctl_ple_slot_out.copy_(ctx.h_ple_slot, non_blocking=True)
        ctx.ctl_ple_num_acc.copy_(ctx.h_ple_acc, non_blocking=True)
        ctx.ctl_qsa_slot.copy_(ctx.h_qsa_slot, non_blocking=True)
        ctx.ctl_qsa_lpos.copy_(ctx.h_qsa_lpos, non_blocking=True)
        ctx.ctl_qsa_cslot.copy_(ctx.h_qsa_cslot, non_blocking=True)
        ctx.ctl_qsa_pos.copy_(ctx.h_qsa_pos, non_blocking=True)
        ctx.ctl_qsa_seqlen.copy_(ctx.h_qsa_seqlen, non_blocking=True)
        ctx.ctl_gdn_conv_in.copy_(ctx.h_gdn_slot, non_blocking=True)
        ctx.ctl_gdn_conv_out.copy_(ctx.h_gdn_slot, non_blocking=True)
        ctx.ctl_gdn_conv_acc.copy_(ctx.h_gdn_acc, non_blocking=True)
        ctx.ctl_gdn_slot_idx.copy_(ctx.h_gdn_slot, non_blocking=True)
        ctx.ctl_gdn_wp.copy_(ctx.h_gdn_wp, non_blocking=True)

        self.torch.cuda.synchronize()
        self.backend.replay(ctx.captura)

        # 5. Lê saídas via 3 cópias D2H assíncronas em buffers pinned + 1 único sync (zero alocação CPU).
        ctx.h_out_num_bonus[:n_ativos].copy_(ctx.buf_mtp_num_bonus[:n_ativos], non_blocking=True)
        ctx.h_out_tokens[:n_ativos].copy_(ctx.buf_mtp_tokens[:n_ativos], non_blocking=True)
        ctx.h_out_drafts[:, :n_ativos].copy_(ctx.buf_mtp_drafts[:, :n_ativos], non_blocking=True)
        self.torch.cuda.synchronize()
        np_num_bonus = ctx.np_out_num_bonus
        np_tokens = ctx.np_out_tokens
        np_drafts = ctx.np_out_drafts
        assert np_drafts is not None
        buf_h_slots = getattr(self, "_buf_h_alvo_por_slot", None)

        # 6. Atualiza estado de cada usuário ativo e envia eventos de texto/fim em streaming.
        for r, trab in enumerate(trabalhos):
            st = trab.estado
            assert st is not None
            wp_ant = st.gdn_write_pos
            base_wp = 0 if (wp_ant + 2 * T_PASSO_MTP > CAP_REPLAYSSM) else wp_ant

            nb = int(np_num_bonus[r])
            aceitos = nb + 1
            novos_toks = [int(np_tokens[r, k]) for k in range(aceitos)]
            prox_drafts = [int(np_drafts[k, r]) for k in range(PASSOS_DRAFT_MTP)]

            # Amostragem especulativa exata por rejeição (Leviathan et al., δ = 0) para temperatura > 0 e top_p > 0:
            # `top_p == 0.0` equivale a greedy (A18) e segue direto no caminho MTP3 greedy acima.
            pp_r_l = float(getattr(trab, "presence_penalty", 0.0))
            if (trab.temperatura > 0.0 and trab.top_p > 0.0) or pp_r_l != 0.0:
                row0 = r * T_PASSO_MTP
                if ctx.buf_logits is not None:
                    logits_4 = ctx.buf_logits[row0 : row0 + T_PASSO_MTP]
                else:
                    logits_4 = self.torch.nn.functional.linear(
                        ctx.buf_mixed_final[row0 : row0 + T_PASSO_MTP], self.pesos_gpu["lm_head.weight"]
                    )
                tk_r = int(getattr(trab, "top_k", 0))
                mp_r = float(getattr(trab, "min_p", 0.0))
                if pp_r_l != 0.0:
                    novos_toks, nb = self._amostrar_especulativo_t4(
                        logits_4,
                        trab.drafts,
                        trab.temperatura,
                        trab.top_p,
                        top_k=tk_r,
                        min_p=mp_r,
                        presence_penalty=pp_r_l,
                        tokens_vistos=trab.tokens_gerados_unicos,
                    )
                elif tk_r > 0 or mp_r > 0.0:
                    novos_toks, nb = self._amostrar_especulativo_t4(
                        logits_4, trab.drafts, trab.temperatura, trab.top_p, top_k=tk_r, min_p=mp_r
                    )
                else:
                    novos_toks, nb = self._amostrar_especulativo_t4(
                        logits_4, trab.drafts, trab.temperatura, trab.top_p
                    )
                aceitos = nb + 1

            if pp_r_l != 0.0:
                self._marcar_presenca_tokens_host_flash(st.slot_id, novos_toks)
            st.gdn_write_pos = base_wp + aceitos
            st.num_accepted_prev = aceitos
            if ctx.buf_hyper_final is not None:
                row_ult = r * T_PASSO_MTP + (aceitos - 1)
                if buf_h_slots is not None:
                    buf_slot = buf_h_slots[st.slot_id]
                    buf_slot.copy_(ctx.buf_hyper_final[row_ult : row_ult + 1], non_blocking=True)
                    st.h_alvo_ultimo = buf_slot
                else:
                    st.h_alvo_ultimo = ctx.buf_hyper_final[row_ult : row_ult + 1].detach().clone()
            else:
                st.h_alvo_ultimo = None
            comprometidos = [int(trab.tok_atual)] + ([int(trab.drafts[k]) for k in range(nb)] if nb > 0 else [])
            st.tokens_em_cache.extend(comprometidos)
            self._lookup_adicionar(st, comprometidos, registrar_compartilhado=False)
            self._acumular_lookup_compartilhado_trabalho(trab, comprometidos)

            self._total_passos_mtp += 1
            self._total_tokens_aceitos_mtp += aceitos
            trab.passos_mtp += 1
            trab.tokens_mtp += aceitos
            trab.soma_lote_exec += b_exec
            trab.pos_atual += aceitos

            parou = self._consumir_lote_tokens_trabalho(trab, novos_toks)
            if not parou and (len(trab.gerados) >= trab.max_tokens or trab.pos_atual + T_PASSO_MTP > self.contexto_max):
                trab.motivo_fim = "max_tokens"
                parou = True

            if not parou:
                trab.tok_atual = novos_toks[-1]
                trab.drafts = self._selecionar_drafts_com_lookup(st, trab.tok_atual, prox_drafts)
            else:
                trab.tok_atual = -1  # Sinaliza término para o escalonador encerrar o trabalho.

    def _executar_passo_lote_t8(
        self,
        trabalhos: list[_TrabalhoDecodificacao],
        propostas_por_trab: list[list[int]],
    ) -> None:
        """Executa 1 lançamento do megakernel `T=8` (`Lookup K=7`, 0 ms draft GPU) para `B in (1, 2)`.

        @param trabalhos Lista de `1` ou `2` requisições ativas prontas para verificação em `T=8`.
        @param propostas_por_trab Lista paralela com `0..7` rascunhos Lookup por trabalho (preenchidos até 7).
        @return None (atualiza `trabalhos` in-place com paridade exata `δ = 0` em greedy e `temperatura > 0`).
        @llmdoc Compartilha 100% dos pools persistentes HBM3 com `T=4` (`CONV_L_GDN=10`, `PLE_CAPS=(9,16)`),
                evita completamente as 3 passadas draft MTP na GPU e faz rollback/flush exato no ReplaySSM.
        """
        n_ativos = len(trabalhos)
        if bool(getattr(self, "_modo_pular_n5_hipgraph", False)) or (getattr(self, "backend", object()) is None):
            raise RuntimeError(
                f"Fallback T=8 para persistente.hsaco indisponível no bucket B={n_ativos}: "
                "os grafos N5 foram omitidos no boot (modo_pular_n5=True / backend=None)."
            )
        try:
            ctx = self._lotes_t8[n_ativos]
        except KeyError as exc:
            raise RuntimeError(
                f"Bucket T=8 B={n_ativos} ausente em _lotes_t8 de persistente.hsaco "
                f"(disponíveis={sorted(getattr(self, '_lotes_t8', {}).keys())})"
            ) from exc
        self._total_lookup_hits += sum(1 for p in propostas_por_trab if len(p) >= 3)

        np_target_ids = ctx.np_target_ids
        np_ple_ids = ctx.np_ple_ids
        np_ple_slot = ctx.np_ple_slot
        np_ple_acc = ctx.np_ple_acc
        np_qsa_slot = ctx.np_qsa_slot
        np_qsa_lpos = ctx.np_qsa_lpos
        np_qsa_cslot = ctx.np_qsa_cslot
        np_qsa_pos = ctx.np_qsa_pos
        np_qsa_seqlen = ctx.np_qsa_seqlen
        np_gdn_slot = ctx.np_gdn_slot
        np_gdn_acc = ctx.np_gdn_acc
        np_gdn_wp = ctx.np_gdn_wp

        drafts_7_lista: list[list[int]] = []
        np_target_ids[ctx.M] = 0
        for r, trab in enumerate(trabalhos):
            st = trab.estado
            assert st is not None
            s = st.slot_id
            wp = st.gdn_write_pos
            acc_prev = st.num_accepted_prev
            pos_atual = trab.pos_atual
            pags = st.paginas

            chave_bt = (s, st.bt_versao)
            if ctx.bt_cache_faixas[r] != chave_bt:
                ctx.ctl_qsa_bt[r].copy_(st.bt_cpu, non_blocking=True)
                ctx.bt_cache_faixas[r] = chave_bt

            props = list(propostas_por_trab[r])
            if len(props) < LOOKUP_K_MAX_T8:
                # Completa eventuais rascunhos ausentes com `trab.drafts` (quando a outra faixa de B=2 puxou T=8) ou 0.
                extras = [int(x) for x in trab.drafts] if not props else []
                props.extend(extras[: LOOKUP_K_MAX_T8 - len(props)])
                if len(props) < LOOKUP_K_MAX_T8:
                    props.extend([0] * (LOOKUP_K_MAX_T8 - len(props)))
            props = props[:LOOKUP_K_MAX_T8]
            drafts_7_lista.append(props)

            base_m = r * T_PASSO_LOOKUP_T8
            tok_a = int(trab.tok_atual)
            np_target_ids[base_m] = tok_a
            np_ple_ids[base_m] = tok_a
            for k_d in range(LOOKUP_K_MAX_T8):
                dk = int(props[k_d])
                np_target_ids[base_m + 1 + k_d] = dk
                np_ple_ids[base_m + 1 + k_d] = dk
            np_ple_slot[r] = s
            np_ple_acc[r] = acc_prev

            delta_mrope = int(st.mrope_delta)
            for j in range(T_PASSO_LOOKUP_T8):
                pj = pos_atual + j
                p_fis = pags[pj // PAGINA_QSA]
                off_p = pj % PAGINA_QSA
                mj = base_m + j
                np_qsa_slot[mj] = p_fis * PAGINA_QSA + off_p
                np_qsa_lpos[mj] = pj
                np_qsa_cslot[mj] = (
                    (p_fis * PAGINA_COMPRIMIDA_QSA + (off_p // RATIO_QSA))
                    if ((pj + 1) % RATIO_QSA == 0)
                    else -1
                )
                pj_rope = pj + delta_mrope if delta_mrope == 0 else max(0, pj + delta_mrope)
                np_qsa_pos[0, mj] = pj_rope
                np_qsa_pos[1, mj] = pj_rope
                np_qsa_pos[2, mj] = pj_rope

            np_qsa_seqlen[r] = pos_atual + T_PASSO_LOOKUP_T8
            np_gdn_slot[r] = s
            np_gdn_acc[r] = acc_prev
            np_gdn_wp[s] = wp

        ctx.ctl_target_ids.copy_(ctx.h_target_ids, non_blocking=True)
        ctx.ctl_ple_ids.copy_(ctx.h_ple_ids, non_blocking=True)
        ctx.ctl_ple_slot_in.copy_(ctx.h_ple_slot, non_blocking=True)
        ctx.ctl_ple_slot_out.copy_(ctx.h_ple_slot, non_blocking=True)
        ctx.ctl_ple_num_acc.copy_(ctx.h_ple_acc, non_blocking=True)
        ctx.ctl_qsa_slot.copy_(ctx.h_qsa_slot, non_blocking=True)
        ctx.ctl_qsa_lpos.copy_(ctx.h_qsa_lpos, non_blocking=True)
        ctx.ctl_qsa_cslot.copy_(ctx.h_qsa_cslot, non_blocking=True)
        ctx.ctl_qsa_pos.copy_(ctx.h_qsa_pos, non_blocking=True)
        ctx.ctl_qsa_seqlen.copy_(ctx.h_qsa_seqlen, non_blocking=True)
        ctx.ctl_gdn_conv_in.copy_(ctx.h_gdn_slot, non_blocking=True)
        ctx.ctl_gdn_conv_out.copy_(ctx.h_gdn_slot, non_blocking=True)
        ctx.ctl_gdn_conv_acc.copy_(ctx.h_gdn_acc, non_blocking=True)
        ctx.ctl_gdn_slot_idx.copy_(ctx.h_gdn_slot, non_blocking=True)
        ctx.ctl_gdn_wp.copy_(ctx.h_gdn_wp, non_blocking=True)

        self.torch.cuda.synchronize()
        self.backend.replay(ctx.captura)

        ctx.h_out_num_bonus[:n_ativos].copy_(ctx.buf_mtp_num_bonus[:n_ativos], non_blocking=True)
        ctx.h_out_tokens[:n_ativos].copy_(ctx.buf_mtp_tokens[:n_ativos], non_blocking=True)
        self.torch.cuda.synchronize()
        np_num_bonus = ctx.np_out_num_bonus
        np_tokens = ctx.np_out_tokens
        buf_h_slots = getattr(self, "_buf_h_alvo_por_slot", None)

        for r, trab in enumerate(trabalhos):
            st = trab.estado
            assert st is not None
            wp_ant = st.gdn_write_pos
            base_wp = 0 if (wp_ant + 2 * T_PASSO_LOOKUP_T8 > CAP_REPLAYSSM) else wp_ant

            nb = int(np_num_bonus[r])
            aceitos = nb + 1
            novos_toks = [int(np_tokens[r, k]) for k in range(aceitos)]
            drafts_7 = drafts_7_lista[r]

            pp_r_t8 = float(getattr(trab, "presence_penalty", 0.0))
            if (trab.temperatura > 0.0 and trab.top_p > 0.0) or pp_r_t8 != 0.0:
                row0 = r * T_PASSO_LOOKUP_T8
                if ctx.buf_logits is not None:
                    logits_8 = ctx.buf_logits[row0 : row0 + T_PASSO_LOOKUP_T8]
                else:
                    logits_8 = self.torch.nn.functional.linear(
                        ctx.buf_mixed_final[row0 : row0 + T_PASSO_LOOKUP_T8], self.pesos_gpu["lm_head.weight"]
                    )
                tk_r = int(getattr(trab, "top_k", 0))
                mp_r = float(getattr(trab, "min_p", 0.0))
                if pp_r_t8 != 0.0:
                    novos_toks, nb = self._amostrar_especulativo_t4(
                        logits_8,
                        drafts_7,
                        trab.temperatura,
                        trab.top_p,
                        top_k=tk_r,
                        min_p=mp_r,
                        presence_penalty=pp_r_t8,
                        tokens_vistos=trab.tokens_gerados_unicos,
                    )
                elif tk_r > 0 or mp_r > 0.0:
                    novos_toks, nb = self._amostrar_especulativo_t4(
                        logits_8, drafts_7, trab.temperatura, trab.top_p, top_k=tk_r, min_p=mp_r
                    )
                else:
                    novos_toks, nb = self._amostrar_especulativo_t4(
                        logits_8, drafts_7, trab.temperatura, trab.top_p
                    )
                aceitos = nb + 1

            if pp_r_t8 != 0.0:
                self._marcar_presenca_tokens_host_flash(st.slot_id, novos_toks)
            pos_ant = trab.pos_atual
            st.gdn_write_pos = base_wp + aceitos
            st.num_accepted_prev = aceitos
            if ctx.buf_hyper_final is not None:
                row0_h = r * T_PASSO_LOOKUP_T8
                row_ult = row0_h + (aceitos - 1)
                if buf_h_slots is not None:
                    buf_slot = buf_h_slots[st.slot_id]
                    buf_slot.copy_(ctx.buf_hyper_final[row_ult : row_ult + 1], non_blocking=True)
                    st.h_alvo_ultimo = buf_slot
                else:
                    st.h_alvo_ultimo = ctx.buf_hyper_final[row_ult : row_ult + 1].detach().clone()
                if st.draft_pendente_pos is None:
                    st.draft_pendente_pos = pos_ant
                st.draft_pendente_h.append(ctx.buf_hyper_final[row0_h : row0_h + aceitos].detach().clone())
                st.draft_pendente_ids.extend(int(tk) for tk in novos_toks)
                if len(st.draft_pendente_ids) >= LIMITE_DRAFT_PENDENTE_TOKENS:
                    self._sincronizar_draft_pendente(st)
            else:
                st.h_alvo_ultimo = None
            comprometidos = [int(trab.tok_atual)] + ([int(drafts_7[k]) for k in range(nb)] if nb > 0 else [])
            st.tokens_em_cache.extend(comprometidos)
            self._lookup_adicionar(st, comprometidos, registrar_compartilhado=False)
            self._acumular_lookup_compartilhado_trabalho(trab, comprometidos)

            self._total_passos_mtp += 1
            self._total_tokens_aceitos_mtp += aceitos
            self._total_passos_lookup_t8 += 1
            self._total_tokens_aceitos_lookup_t8 += aceitos
            trab.passos_mtp += 1
            trab.tokens_mtp += aceitos
            trab.passos_lookup_t8 += 1
            trab.tokens_lookup_t8 += aceitos
            trab.soma_lote_exec += n_ativos
            trab.pos_atual += aceitos

            parou = self._consumir_lote_tokens_trabalho(trab, novos_toks)
            if not parou and (len(trab.gerados) >= trab.max_tokens or trab.pos_atual + T_PASSO_MTP > self.contexto_max):
                trab.motivo_fim = "max_tokens"
                parou = True

            if not parou:
                trab.tok_atual = novos_toks[-1]
                # Se o próximo passo permanecer em Lookup, entra novamente em T=8; se recuar para T=4,
                # tenta lookup curto de 3 tokens ou zera drafts para 1 passo T=4 regenerar MTP3.
                trab.drafts = self._selecionar_drafts_com_lookup(st, trab.tok_atual, [0] * PASSOS_DRAFT_MTP)
            else:
                trab.tok_atual = -1

    def _consumir_lote_tokens_trabalho(self, trab: _TrabalhoDecodificacao, lote: list[int]) -> bool:
        """Processa os `1..4` tokens aceitos de um trabalho via `_DecodificadorIncremental` O(1) e enfileira `texto`.

        @param trab Trabalho em decodificação.
        @param lote Lista de IDs aceitos neste passo.
        @return True se atingiu EOS, sequência de parada ou `max_tokens`.
        @llmdoc Evita O(n²) em respostas longas (A20) e para imediatamente no primeiro EOS ou sequência `parar`.
                Quando não há `sequencias_parada`, usa `adicionar_lote_sem_parada` (1 única chamada a `decode()`
                e 1 único `fila_saida.put()` por passo em vez de 3-4×).
        """
        assert trab.decod is not None
        if hasattr(trab.decod, "adicionar_lote_sem_parada") and not getattr(trab.decod, "_parar", None):
            eos_ids = getattr(self, "eos_ids", ())
            parar_eos = trab.parar_em_eos
            max_toks = trab.max_tokens
            restantes_max = max_toks - len(trab.gerados)
            aceitos_uteis: list[int] = []
            parou = False
            for tk in lote:
                if parar_eos and tk in eos_ids:
                    trab.motivo_fim = "fim_turno"
                    parou = True
                    break
                if restantes_max <= 0:
                    trab.motivo_fim = "max_tokens"
                    parou = True
                    break
                aceitos_uteis.append(tk)
                restantes_max -= 1
                if restantes_max <= 0:
                    trab.motivo_fim = "max_tokens"
                    parou = True
                    break
            if aceitos_uteis:
                trab.gerados.extend(aceitos_uteis)
                unicos_g = getattr(trab, "tokens_gerados_unicos", None)
                if unicos_g is not None:
                    unicos_g.update(int(tk) for tk in aceitos_uteis)
                delta, n_toks_emit = trab.decod.adicionar_lote_sem_parada(aceitos_uteis)
                if delta:
                    trab.fila_saida.put({"tipo": "texto", "delta": delta, "tokens": n_toks_emit})
            return parou

        for tk in lote:
            if trab.parar_em_eos and tk in self.eos_ids:
                trab.motivo_fim = "fim_turno"
                return True
            trab.gerados.append(tk)
            unicos_g = getattr(trab, "tokens_gerados_unicos", None)
            if unicos_g is not None:
                unicos_g.add(int(tk))
            delta, parou_seq = trab.decod.adicionar_token(tk)
            if delta:
                n_toks_emit = int(getattr(trab.decod, "_ultimos_tokens_emitidos", 1)) or 1
                trab.fila_saida.put({"tipo": "texto", "delta": delta, "tokens": n_toks_emit})
            if parou_seq:
                trab.motivo_fim = "parada"
                return True
            if len(trab.gerados) >= trab.max_tokens:
                trab.motivo_fim = "max_tokens"
                return True
        return False

    def _sincronizar_evento_ckpt_prompt(self, estado: EstadoSlotMI300) -> None:
        """Sincroniza eventual evento DMA D2H pendente de `estado.ckpt_prompt_estados` antes de lê-lo ou sobrescrevê-lo.

        @param estado Slot dono do checkpoint pré-sufixo.
        @return None
        @llmdoc Evita `torch.cuda.synchronize()` global bloqueante em `_capturar_checkpoint_prefixo_slot`,
                sincronizando apenas o evento do slot quando efetivamente necessário (restauração, nova captura ou Tier 2).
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

    @staticmethod
    def _calcular_mrope_delta_ate(pos_mrope_3d: Any, pos_tokens: int, fallback_delta: int = 0) -> int:
        """Calcula o `mrope_delta` exato correspondente ao prefixo `[0, pos_tokens)`.

        @param pos_mrope_3d Array/tensor `[3, L]` de posições 3D M-RoPE, ou `None` em texto puro.
        @param pos_tokens Comprimento do prefixo (`> 0`).
        @param fallback_delta Valor de fallback quando `pos_mrope_3d` não cobre `pos_tokens`.
        @return Inteiro `max(pos_mrope_3d[:, :pos_tokens]) + 1 - pos_tokens` (ou `0` em texto puro).
        @llmdoc Garante que checkpoints intermediários antes de uma imagem tardia registrem `mrope_delta` exato
                do prefixo `[0, pos_tokens)`, sem contaminar o delta com mídias após `pos_tokens`.
        """
        if pos_mrope_3d is None or pos_tokens <= 0:
            return 0
        try:
            comp = int(pos_mrope_3d.shape[1])
            if pos_tokens <= comp:
                return int(pos_mrope_3d[:, :pos_tokens].max()) + 1 - int(pos_tokens)
        except Exception:
            pass
        return int(fallback_delta)

    def _limite_ckpts_multi_flash(self) -> int:
        """Retorna o limite global de multi-checkpoints únicos em RAM (env `FLASH_MAX_CKPTS_PREFIXO`, padrão 64).

        @return Inteiro `>= 0` (`0` desabilita multi-checkpoints periódicos/herdados).
        @throws ValueError Se `FLASH_MAX_CKPTS_PREFIXO` estiver definido no ambiente com valor inválido (fail-loud, A4).
        @llmdoc Protege o orçamento de RAM do host sob sessões longas em 8 vagas simultâneas sem engolir erros de env.
        """
        if "FLASH_MAX_CKPTS_PREFIXO" in os.environ:
            return _interpretar_flash_max_ckpts_prefixo(os.environ["FLASH_MAX_CKPTS_PREFIXO"])
        return int(getattr(self, "_max_ckpts_multi_flash", MAX_CKPTS_MULTI_FLASH_PADRAO))

    def _limite_bytes_ckpts_multi_flash(self) -> int:
        """Retorna o orçamento máximo em bytes para estados GDN+PLE únicos em `ckpts_prefixo` (padrão 2048 MiB, A2).

        @return Inteiro em bytes (`0` desabilita novas alocações de multi-checkpoints).
        @throws ValueError Se `FLASH_MAX_CKPTS_PREFIXO_MB` estiver definido no ambiente com valor inválido.
        @llmdoc Contabiliza apenas conjuntos de tensores únicos (aliases zero-copy de Fork H2H custam 0 bytes).
        """
        if "FLASH_MAX_CKPTS_PREFIXO_MB" in os.environ:
            return _interpretar_flash_max_ckpts_prefixo_mb(os.environ["FLASH_MAX_CKPTS_PREFIXO_MB"]) * 1024 * 1024
        return int(
            getattr(self, "_max_bytes_ckpts_multi_flash", MAX_BYTES_CKPTS_MULTI_FLASH_MB_PADRAO * 1024 * 1024)
        )

    def _contar_ckpts_multi_unicos_e_bytes(self) -> tuple[int, int, set[tuple[int, ...]]]:
        """Conta conjuntos únicos de estados GDN+PLE ativos em `ckpts_prefixo` e sua pegada real em bytes (A1+A2).

        @return Tupla `(num_unicos, total_bytes_unicos, assinaturas_ativas)`.
        @llmdoc Aliases zero-copy herdados via Fork H2H compartilham a mesma assinatura e não inflam a contagem de RAM.
        """
        assinaturas: set[tuple[int, ...]] = set()
        total_bytes = 0
        for st in self._slots:
            ckpts = getattr(st, "ckpts_prefixo", None)
            if not ckpts:
                continue
            for ckpt in ckpts.values():
                if ckpt.invalidado or not ckpt.estados_cpu:
                    continue
                sig = _assinatura_estados_ckpt(ckpt.estados_cpu)
                if sig not in assinaturas:
                    assinaturas.add(sig)
                    total_bytes += _estimar_bytes_estados_ckpt(ckpt.estados_cpu)
        return len(assinaturas), total_bytes, assinaturas

    def _evictar_ckpt_multi_lru_se_cheio(
        self,
        limite: int,
        *,
        bytes_novos: int = 0,
        max_bytes: int | None = None,
    ) -> None:
        """Expulsa checkpoints fora de uso de Fork H2H até liberar espaço dentro de `limite` e `max_bytes` (A1+A2).

        @param limite Capacidade máxima global de conjuntos únicos em `ckpts_prefixo` somados entre todos os slots.
        @param bytes_novos Bytes adicionais previstos para uma nova alocação única (`0` para alias zero-copy).
        @param max_bytes Teto global em bytes para estados únicos (`None` lê `_limite_bytes_ckpts_multi_flash`).
        @return None
        @llmdoc Prefere evictar primeiro checkpoints de slots ociosos, depois os mais antigos por `criado_em`,
                contabilizando conjuntos de tensores únicos para não penalizar aliases zero-copy.
        """
        if limite <= 0:
            return
        teto_bytes = self._limite_bytes_ckpts_multi_flash() if max_bytes is None else max(0, int(max_bytes))
        while True:
            unicos, bytes_totais, _ = self._contar_ckpts_multi_unicos_e_bytes()
            excede_contagem = unicos >= limite
            excede_bytes = teto_bytes > 0 and bytes_novos > 0 and (bytes_totais + bytes_novos) > teto_bytes
            if not excede_contagem and not excede_bytes:
                return
            candidato: tuple[tuple[int, float], EstadoSlotMI300, int, CheckpointPrefixoMI300] | None = None
            for st in self._slots:
                ckpts = getattr(st, "ckpts_prefixo", None)
                if not ckpts:
                    continue
                for pos_c, ckpt in ckpts.items():
                    if ckpt.em_uso_fork > 0 or ckpt.invalidado:
                        continue
                    prio = (1 if st.ocupado else 0, ckpt.criado_em)
                    if candidato is None or prio < candidato[0]:
                        candidato = (prio, st, pos_c, ckpt)
            if candidato is None:
                return
            _, st_vit, pos_vit, ckpt_vit = candidato
            st_vit.ckpts_prefixo.pop(pos_vit, None)
            ckpt_vit.invalidado = True

    def _capturar_checkpoint_prefixo_slot(
        self,
        estado: EstadoSlotMI300,
        trab: _TrabalhoDecodificacao,
        pos_salva: int,
        h_ckpt: Any,
        *,
        pos_prefill_puro: int = 0,
        tag_prefill_puro: str = "",
    ) -> None:
        """Grava snapshot pinned CPU dos estados recorrentes GDN+PLE do `estado` em `pos_salva` (Frente `ckpt_prompt`).

        @param estado Slot dono do prefixo em prefill.
        @param trab Trabalho em prefill.
        @param pos_salva Quantidade de tokens do prefixo até o ponto de checkpoint.
        @param h_ckpt Hidden HC BF16 `[1, 10240]` da posição `pos_salva - 1`.
        @param pos_prefill_puro Comprimento do prefixo canônico rastreado em grade determinística (`c16384`, `c4096` ou `c4096_c16384`) para dedup KV Tier 2.
        @return None
        @llmdoc Calcula o digest multimodal estritamente para `[0, pos_salva)` via `digest_midias_ate` (recusando
                capturar se `pos_salva` cortar uma mídia ao meio). Registra `cuda.Event().record()` assíncrono em
                `estado.ckpt_prompt_evento` sem `cuda.synchronize()` global bloqueante.
        """
        faixas = getattr(trab, "faixas_midias", ())
        dig_pos = digest_midias_ate(faixas, pos_salva, trab.digest_midia)
        if dig_pos is None:
            return
        s_id = estado.slot_id
        self._garantir_gdn_comitado_slots([s_id])
        t = self.torch
        cuda_mod = getattr(t, "cuda", None)
        tem_cuda_src = any(bool(getattr(v, "is_cuda", False)) for v in self._estados_slot_gpu.values())
        usar_pinned = bool(
            tem_cuda_src
            and cuda_mod is not None
            and callable(getattr(cuda_mod, "is_available", None))
            and cuda_mod.is_available()
        )
        inf_mode = getattr(t, "inference_mode", None)
        ctx_inf_false = inf_mode(False) if callable(inf_mode) else contextlib.nullcontext()
        self._sincronizar_evento_ckpt_prompt(estado)
        with ctx_inf_false:
            precisa_alocar = (
                estado.ckpt_prompt_estados is None
                or set(estado.ckpt_prompt_estados.keys()) != set(self._estados_slot_gpu.keys())
            )
            if not precisa_alocar and estado.ckpt_prompt_estados is not None:
                for nome_est, tensor_gpu in self._estados_slot_gpu.items():
                    dst_est = estado.ckpt_prompt_estados[nome_est]
                    fn_inf = getattr(dst_est, "is_inference", None)
                    eh_inf = bool(callable(fn_inf) and fn_inf())
                    if (
                        eh_inf
                        or tuple(dst_est.shape) != tuple(tensor_gpu[s_id].shape)
                        or dst_est.dtype != tensor_gpu.dtype
                    ):
                        precisa_alocar = True
                        break
            if precisa_alocar:
                estado.ckpt_prompt_estados = self._alocar_dict_ckpt_prompt_pinned(s_id, usar_pinned=usar_pinned)
            assert estado.ckpt_prompt_estados is not None
            for nome_est, tensor_gpu in self._estados_slot_gpu.items():
                src_slice = tensor_gpu[s_id]
                src_det = src_slice.detach() if callable(getattr(src_slice, "detach", None)) else src_slice
                estado.ckpt_prompt_estados[nome_est].copy_(src_det, non_blocking=usar_pinned)
            usar_evento_cuda = cuda_mod is not None and (
                not callable(getattr(cuda_mod, "is_available", None))
                or (tem_cuda_src and bool(cuda_mod.is_available()))
            )
            if usar_evento_cuda and callable(getattr(cuda_mod, "Event", None)):
                ev_ckpt = cuda_mod.Event()
                ev_ckpt.record()
                estado.ckpt_prompt_evento = ev_ckpt
            elif usar_evento_cuda and callable(getattr(cuda_mod, "synchronize", None)):
                cuda_mod.synchronize()
            estado.ckpt_prompt_tokens = (
                list(trab.prompt_ids[:pos_salva])
                if isinstance(trab.prompt_ids, list)
                else [int(x) for x in trab.prompt_ids[:pos_salva]]
            )
            estado.ckpt_prompt_h_alvo = h_ckpt.detach().clone()
            estado.ckpt_prompt_digest_midia = dig_pos
            estado.ckpt_prompt_mrope_delta = self._calcular_mrope_delta_ate(
                trab.pos_mrope_3d, pos_salva, trab.mrope_delta
            )
            estado.ckpt_prompt_pos_prefill_puro = min(pos_salva, max(0, int(pos_prefill_puro)))
            estado.ckpt_prompt_tag_prefill_puro = str(tag_prefill_puro or "") if estado.ckpt_prompt_pos_prefill_puro > 0 else ""
            if not getattr(estado, "uid_geracao_cow", ""):
                estado.uid_geracao_cow = self._novo_uid_geracao_cow()
                estado.pos_cow_compartilhado = int(pos_salva)
            estado.ckpt_prompt_uid_geracao_cow = str(estado.uid_geracao_cow)
            estado.ckpt_prompt_pos_cow_compartilhado = min(
                int(pos_salva),
                max(0, int(getattr(estado, "pos_cow_compartilhado", 0))),
            )

    def _capturar_ckpt_multi_slot(
        self,
        estado: EstadoSlotMI300,
        trab: _TrabalhoDecodificacao,
        pos_salva: int,
        h_ckpt: Any,
        *,
        pos_prefill_puro: int = 0,
        tag_prefill_puro: str = "",
    ) -> CheckpointPrefixoMI300 | None:
        """Captura multi-checkpoint em fronteira precoce (`4096/8192/12288`) ou periódica `16k` em `estado.ckpts_prefixo[pos_salva]`.

        @param estado Slot ativo sendo prefillado.
        @param trab Trabalho em prefill.
        @param pos_salva Fronteira elegível (`4096/8192/12288` ou múltipla de `16.384` tokens) recém-concluída.
        @param h_ckpt Hidden HC BF16 `[1, 10240]` da posição `pos_salva - 1`.
        @param pos_prefill_puro Comprimento do prefixo canônico rastreado em grade determinística (`c16384`, `c4096` ou `c4096_c16384`).
        @param tag_prefill_puro Tag de dedup KV Tier 2 correspondente à grade rastreada (`""` se fora de grade).
        @return Instância `CheckpointPrefixoMI300` gravada ou `None` se desabilitado, fora do orçamento ou se cortar mídia.
        @llmdoc Respeita os tetos globais `FLASH_MAX_CKPTS_PREFIXO` e `FLASH_MAX_CKPTS_PREFIXO_MB` via eviction LRU
                antes de alocar novo buffer CPU.
        """
        limite = self._limite_ckpts_multi_flash()
        max_bytes = self._limite_bytes_ckpts_multi_flash()
        if limite <= 0 or max_bytes <= 0 or not self._estados_slot_gpu:
            return None
        faixas = getattr(trab, "faixas_midias", ())
        dig_pos = digest_midias_ate(faixas, pos_salva, trab.digest_midia)
        if dig_pos is None:
            return None
        s_id = estado.slot_id
        bytes_novo = sum(
            int(tg[s_id].numel()) * int(tg.element_size())
            for tg in self._estados_slot_gpu.values()
            if callable(getattr(tg[s_id], "numel", None)) and callable(getattr(tg, "element_size", None))
        )
        if bytes_novo > max_bytes:
            return None
        antigo = estado.ckpts_prefixo.pop(pos_salva, None)
        if antigo is not None:
            antigo.invalidado = True
        self._evictar_ckpt_multi_lru_se_cheio(limite, bytes_novos=bytes_novo, max_bytes=max_bytes)
        unicos_apos, bytes_apos, _ = self._contar_ckpts_multi_unicos_e_bytes()
        if unicos_apos >= limite or (bytes_apos + bytes_novo) > max_bytes:
            return None
        self._garantir_gdn_comitado_slots([s_id])
        t = self.torch
        cuda_mod = getattr(t, "cuda", None)
        tem_cuda_src = any(bool(getattr(tg, "is_cuda", False)) for tg in self._estados_slot_gpu.values())
        usar_pinned = bool(
            tem_cuda_src
            and cuda_mod is not None
            and callable(getattr(cuda_mod, "is_available", None))
            and cuda_mod.is_available()
        )
        inf_mode = getattr(t, "inference_mode", None)
        ctx_inf_false = inf_mode(False) if callable(inf_mode) else contextlib.nullcontext()
        with ctx_inf_false:
            estados_cpu: dict[str, Any] = {}
            for nome_est, tensor_gpu in self._estados_slot_gpu.items():
                forma_est = tuple(tensor_gpu[s_id].shape)
                if usar_pinned:
                    try:
                        estados_cpu[nome_est] = t.empty(
                            forma_est,
                            dtype=tensor_gpu.dtype,
                            device="cpu",
                            pin_memory=True,
                        )
                    except (RuntimeError, TypeError, AttributeError):
                        estados_cpu[nome_est] = t.empty(
                            forma_est,
                            dtype=tensor_gpu.dtype,
                            device="cpu",
                        )
                else:
                    estados_cpu[nome_est] = t.empty(
                        forma_est,
                        dtype=tensor_gpu.dtype,
                        device="cpu",
                        pin_memory=False,
                    )
            for nome_est, tensor_gpu in self._estados_slot_gpu.items():
                src_slice = tensor_gpu[s_id]
                src_det = src_slice.detach() if callable(getattr(src_slice, "detach", None)) else src_slice
                estados_cpu[nome_est].copy_(src_det, non_blocking=usar_pinned)
            ev_ckpt: Any = None
            if tem_cuda_src and cuda_mod is not None and callable(getattr(cuda_mod, "Event", None)):
                ev_ckpt = cuda_mod.Event()
                ev_ckpt.record()
            elif tem_cuda_src and cuda_mod is not None and callable(getattr(cuda_mod, "synchronize", None)):
                cuda_mod.synchronize()
            h_salvo = h_ckpt.detach().clone()
        pos_puro_lim = min(pos_salva, max(0, int(pos_prefill_puro)))
        ckpt = CheckpointPrefixoMI300(
            pos_tokens=pos_salva,
            tokens=(
                list(trab.prompt_ids[:pos_salva])
                if isinstance(trab.prompt_ids, list)
                else [int(x) for x in trab.prompt_ids[:pos_salva]]
            ),
            estados_cpu=estados_cpu,
            h_alvo=h_salvo,
            digest_midia=dig_pos,
            mrope_delta=self._calcular_mrope_delta_ate(trab.pos_mrope_3d, pos_salva, trab.mrope_delta),
            evento_copia=ev_ckpt,
            pos_prefill_puro=pos_puro_lim,
            tag_prefill_puro=str(tag_prefill_puro or "") if pos_puro_lim > 0 else "",
        )
        estado.ckpts_prefixo[pos_salva] = ckpt
        return ckpt

    def _calcular_pos_ckpt_prompt_seguro(
        self,
        trab: _TrabalhoDecodificacao,
        reaproveitados: int,
    ) -> int | None:
        """Calcula a posição `pos_ckpt_alvo` pré-`<think>` alinhada a WY (`64`) sem cortar mídias.

        @param trab Trabalho prestes a entrar em prefill.
        @param reaproveitados Quantidade de tokens reaproveitados do cache.
        @return Posição `pos_ckpt_alvo` em `(reaproveitados, n_entrada)` alinhada a `CHUNK_GDN_WY` (`64`,
                múltiplo de `PAGINA_QSA`), ou recuada à fronteira de página antes de mídia tardia, ou `None`.
        @llmdoc Alinha `cand_ckpt` a `CHUNK_GDN_WY` (`64`, em paridade com Qwen4) em vez de `PAGINA_QSA` (`16`)
                para que `reaproveitados % 64 == 0` se mantenha nos hits multi-turno seguintes e
                `_calcular_posicoes_ckpt_multi_flash` continue ativo em 100% dos turnos alinhados.
                Quando `cand_ckpt` cai dentro de uma mídia `[m_ini, m_fim)`, tenta primeiro uma fronteira de
                página entre `m_fim` e `<|im_start|>assistant`; se não couber, recua para a fronteira de
                página imediatamente anterior a `m_ini` (`(m_ini // 16) * 16`).
        """
        n_entrada = len(trab.prompt_ids)
        if trab.resetar_sempre or n_entrada < CACHE_RAM_MIN_TOKENS + 32 or not self._estados_slot_gpu:
            return None
        cand_ckpt = ((n_entrada - 24) // CHUNK_GDN_WY) * CHUNK_GDN_WY
        faixas = getattr(trab, "faixas_midias", ())
        if faixas:
            if digest_midias_ate(faixas, cand_ckpt, trab.digest_midia) is not None:
                return cand_ckpt if (cand_ckpt > reaproveitados and cand_ckpt >= CACHE_RAM_MIN_TOKENS) else None
            # `cand_ckpt` cai dentro de uma faixa de mídia `[m_ini, m_fim)`.
            faixa_conflito = next(((ini, fim) for ini, fim, _ in faixas if ini < cand_ckpt < fim), None)
            if faixa_conflito is not None:
                m_ini, m_fim = faixa_conflito
                # 1. Tenta fronteira de página logo após `m_fim`, ainda estritamente antes do sufixo `<|im_start|>assistant`.
                limite_sufixo = n_entrada - 8
                tok_im_start = getattr(self, "_token_im_start_id", None)
                if tok_im_start is None and getattr(self, "tokenizador", None) is not None:
                    try:
                        tid_s = self.tokenizador.convert_tokens_to_ids("<|im_start|>")
                        if isinstance(tid_s, int) and tid_s >= 0:
                            tok_im_start = tid_s
                            self._token_im_start_id = tid_s
                    except Exception:
                        pass
                if isinstance(tok_im_start, int):
                    for idx_s in range(n_entrada - 1, max(m_fim - 1, n_entrada - 48), -1):
                        if trab.prompt_ids[idx_s] == tok_im_start:
                            limite_sufixo = min(limite_sufixo, idx_s)
                            break
                # 1. Tenta fronteira logo após `m_fim` alinhada a WY (`64`), recuando para `PAGINA_QSA` (`16`)
                #    apenas quando nenhum múltiplo de `64` couber antes do sufixo `<|im_start|>assistant`.
                for alinhamento_apos in (CHUNK_GDN_WY, PAGINA_QSA):
                    pos_apos = ((m_fim + alinhamento_apos - 1) // alinhamento_apos) * alinhamento_apos
                    if (
                        pos_apos > reaproveitados
                        and pos_apos >= CACHE_RAM_MIN_TOKENS
                        and pos_apos <= limite_sufixo
                        and digest_midias_ate(faixas, pos_apos, trab.digest_midia) is not None
                    ):
                        return pos_apos
                # 2. Recua para fronteira anterior à mídia (e fora de qualquer mídia anterior), preferindo
                #    alinhamento WY (`64`) para manter `reaproveitados % 64 == 0` e `ckpts_multi` ativos no turno
                #    seguinte, e recuando para `PAGINA_QSA` (`16`) apenas quando não couber múltiplo de `64`.
                for alinhamento_antes in (CHUNK_GDN_WY, PAGINA_QSA):
                    pos_antes = (m_ini // alinhamento_antes) * alinhamento_antes
                    while pos_antes >= CACHE_RAM_MIN_TOKENS and pos_antes > reaproveitados:
                        if digest_midias_ate(faixas, pos_antes, trab.digest_midia) is not None:
                            return pos_antes
                        faixa_ant = next(((ini, fim) for ini, fim, _ in faixas if ini < pos_antes < fim), None)
                        if faixa_ant is None:
                            break
                        pos_antes = (faixa_ant[0] // alinhamento_antes) * alinhamento_antes
            return None

        # Compatibilidade com chamadas/testes sintéticos que preenchem `digest_midia` sem `faixas_midias`.
        ultimo_tok_vis = -1
        if trab.digest_midia and getattr(self, "_cfg_visao", None) is not None:
            ids_vis = (self._cfg_visao.image_token_id, self._cfg_visao.video_token_id)
            for idx_v in range(n_entrada - 1, -1, -1):
                if trab.prompt_ids[idx_v] in ids_vis:
                    ultimo_tok_vis = idx_v
                    break
        if cand_ckpt > reaproveitados and cand_ckpt >= CACHE_RAM_MIN_TOKENS and cand_ckpt > ultimo_tok_vis:
            return cand_ckpt
        return None

    def _ckpt_cedo_prefill_frio_ativo(self) -> bool:
        """Indica se fronteiras precoces (`4096, 8192, 12288`) devem ser gravadas também em prefill frio `> 16k`.

        @return `True` quando `FLASH_CKPT_CEDO_PREFILL_FRIO` estiver ativo (padrão `True`).
        @llmdoc Em sessões multi-agente onde o prompt principal frio tem `> 16k` (ex.: `64k-154k`) e subagentes
                chegam com `17k-22k` compartilhando os primeiros `4k-12k`, gravar `(4096, 8192, 12288)` no 1º bloco
                de 16k elimina `reuso = 0` com apenas 3 cópias D2H leves de estados recorrentes.
        """
        bruto = os.environ.get("FLASH_CKPT_CEDO_PREFILL_FRIO")
        if bruto is not None and bruto.strip() != "":
            return _interpretar_flag_bool_flash("FLASH_CKPT_CEDO_PREFILL_FRIO", padrao=True)
        return bool(getattr(self, "_flash_ckpt_cedo_prefill_frio", True))

    def _calcular_posicoes_ckpt_multi_flash(
        self,
        trab: _TrabalhoDecodificacao,
        reaproveitados: int,
        pos_ckpt_alvo: int | None,
    ) -> list[int]:
        """Calcula fronteiras antecipadas (`4k, 8k, 12k`) e periódicas `16k` (`16384, 32768, ...`) alinhadas a WY (`64`).

        @param trab Trabalho em prefill.
        @param reaproveitados Posição inicial do prefill.
        @param pos_ckpt_alvo Posição de `ckpt_prompt` (evita duplicação quando coincidir).
        @return Lista crescente de posições em `(reaproveitados, len(trab.prompt_ids))` alinhadas a `CHUNK_GDN_WY` (`64`).
        @llmdoc Habilita captura de novas fronteiras `4k/8k/12k` e `16k, 32k, 48k, ...` inclusive durante
                crescimento incremental multi-turno com `reaproveitados % CHUNK_GDN_WY != 0` (após decode),
                garantindo que toda posição retornada permaneça alinhada à grade absoluta de `64` tokens
                (`pos % CHUNK_GDN_WY == 0`), enquanto a deduplicação global do Tier 2 segue protegida por
                `rastreio_puro.ativo`. Inclui fronteiras antecipadas (`4096, 8192, 12288`) em prompts
                curtos/médios (`<= 16k`), retomadas intermediárias (`0 < reap < 16k`) e em prefill frio
                `> 16k` (`reap == 0` quando `FLASH_CKPT_CEDO_PREFILL_FRIO=1`, padrão).
        """
        n_entrada = len(trab.prompt_ids)
        passo = PASSO_CKPT_MULTI_FLASH
        fronteiras_cedo = tuple(
            p for p in FRONTEIRAS_CKPT_MULTI_CEDO_FLASH if p > 0 and p % CHUNK_GDN_WY == 0 and p < passo
        )
        menor_fronteira = min(fronteiras_cedo[0], passo) if fronteiras_cedo else passo
        if (
            trab.resetar_sempre
            or self._limite_ckpts_multi_flash() <= 0
            or not self._estados_slot_gpu
            or reaproveitados < 0
            or n_entrada <= menor_fronteira
        ):
            return []
        faixas = getattr(trab, "faixas_midias", ())
        posicoes: list[int] = []
        incluir_cedo = (
            n_entrada <= passo
            or (0 < reaproveitados < passo)
            or (reaproveitados == 0 and self._ckpt_cedo_prefill_frio_ativo())
        )
        if incluir_cedo:
            for pos_cedo in fronteiras_cedo:
                if (
                    reaproveitados < pos_cedo < n_entrada
                    and pos_cedo != pos_ckpt_alvo
                    and digest_midias_ate(faixas, pos_cedo, trab.digest_midia) is not None
                ):
                    posicoes.append(pos_cedo)
        primeiro = ((max(reaproveitados, 0) // passo) + 1) * passo
        pos = primeiro
        while pos < n_entrada:
            if (
                pos % CHUNK_GDN_WY == 0
                and pos != pos_ckpt_alvo
                and digest_midias_ate(faixas, pos, trab.digest_midia) is not None
            ):
                posicoes.append(pos)
            pos += passo
        return posicoes

    def _clonar_estados_cpu_para_ckpt(self, estados_origem: Mapping[str, Any]) -> dict[str, Any]:
        """Cria cópia CPU independente e imutável de um mapa de estados GDN/PLE para `CheckpointPrefixoMI300`.

        @param estados_origem Mapa `{nome: tensor}` de origem (CPU ou GPU).
        @return Novo dicionário `{nome: tensor_cpu_clonado}` sem aliasing com buffers mutáveis/recicláveis.
        @llmdoc Evita corrupção silenciosa caso a origem seja `ckpt_prompt_estados` (reutilizado in-place no slot)
                ou `EntradaPrefixoRAM.estados_gdn_ple` (devolvido ao pool pinned do Tier 2 ao ser expulso).
        """
        t = self.torch
        inf_mode = getattr(t, "inference_mode", None)
        ctx_inf_false = inf_mode(False) if callable(inf_mode) else contextlib.nullcontext()
        clonados: dict[str, Any] = {}
        with ctx_inf_false:
            for nome_est, tensor_src in estados_origem.items():
                src_det = tensor_src.detach() if callable(getattr(tensor_src, "detach", None)) else tensor_src
                if bool(getattr(src_det, "is_cuda", False)) and callable(getattr(src_det, "cpu", None)):
                    clonados[nome_est] = src_det.cpu().clone()
                elif callable(getattr(src_det, "clone", None)):
                    clonados[nome_est] = src_det.clone()
                else:
                    clonados[nome_est] = src_det
        return clonados

    def _herdar_ckpts_prefixo_apos_fork(
        self,
        estado: EstadoSlotMI300,
        candidatos_heranca: list[tuple[int, CheckpointPrefixoMI300, bool]],
    ) -> int:
        """Popula `estado.ckpts_prefixo` no slot destino de um Fork H2H respeitando LRU global e imutabilidade.

        @param estado Slot destino que acabou de receber páginas KV e estados GDN/PLE do Fork H2H.
        @param candidatos_heranca Lista de `(pos_c, ckpt_src, clonar_estados)` com `pos_c <= plano.pos_tokens`.
        @return Quantidade de checkpoints efetivamente registrados em `estado.ckpts_prefixo`.
        @llmdoc Cria novas instâncias `CheckpointPrefixoMI300` com `tokens=list(...)`, `em_uso_fork=0`,
                `invalidado=False` e `evento_copia=None`, isolando o ciclo de vida do slot destino contra futuros
                resets de `st_src`. Clona `estados_cpu` sempre que `clonar_estados=True` (ex.: `ckpt_prompt` mutável).
        """
        limite = self._limite_ckpts_multi_flash()
        max_bytes = self._limite_bytes_ckpts_multi_flash()
        if limite <= 0 or not candidatos_heranca:
            return 0
        # Mantém até `limite` maiores posições (incluindo o próprio ponto do fork) e insere em ordem crescente:
        # aliases zero-copy (`clonar_estados=False`) já presentes em `self._slots` ocupam 0 bytes extras de RAM,
        # preservam `criado_em` da origem e NUNCA expulsam checkpoints únicos de outras conversas ociosas (A1).
        ordenados = sorted(candidatos_heranca, key=lambda item: item[0])[-limite:]
        inseridos = 0
        for pos_c, ckpt_src, clonar_estados in ordenados:
            if pos_c <= 0 or not ckpt_src.estados_cpu or ckpt_src.h_alvo is None:
                continue
            antigo = estado.ckpts_prefixo.pop(pos_c, None)
            if antigo is not None:
                antigo.invalidado = True
            sig_src = _assinatura_estados_ckpt(ckpt_src.estados_cpu)
            unicos_at, bytes_at, sigs_ativas = self._contar_ckpts_multi_unicos_e_bytes()
            eh_alias_zero_copy = (not clonar_estados) and (sig_src in sigs_ativas)
            if not eh_alias_zero_copy:
                # A2: sob decode ativo ou rajada multi-vaga (`_lote_previsto_prefill > 1`), evita clonar ~117 MiB
                # de `ckpt_prompt` de forma síncrona na thread do escalonador (aliases zero-copy seguem herdados em 0 ms).
                if clonar_estados and (
                    bool(getattr(self, "_decode_ativo_durante_admissao", False))
                    or int(getattr(self, "_lote_previsto_prefill", 0)) > 1
                ):
                    continue
                bytes_est = _estimar_bytes_estados_ckpt(ckpt_src.estados_cpu)
                if max_bytes <= 0 or bytes_est > max_bytes:
                    continue
                self._evictar_ckpt_multi_lru_se_cheio(limite, bytes_novos=bytes_est, max_bytes=max_bytes)
                unicos_at, bytes_at, _ = self._contar_ckpts_multi_unicos_e_bytes()
                if unicos_at >= limite or (bytes_at + bytes_est) > max_bytes:
                    continue
            estados_novo = (
                self._clonar_estados_cpu_para_ckpt(ckpt_src.estados_cpu)
                if clonar_estados
                else dict(ckpt_src.estados_cpu)
            )
            pos_puro_c = min(pos_c, max(0, int(getattr(ckpt_src, "pos_prefill_puro", 0))))
            tag_puro_c = str(getattr(ckpt_src, "tag_prefill_puro", "") or "") if pos_puro_c > 0 else ""
            criado_em_novo = (
                float(getattr(ckpt_src, "criado_em", time.monotonic()))
                if not clonar_estados
                else time.monotonic()
            )
            estado.ckpts_prefixo[pos_c] = CheckpointPrefixoMI300(
                pos_tokens=pos_c,
                tokens=[int(x) for x in ckpt_src.tokens[:pos_c]],
                estados_cpu=estados_novo,
                h_alvo=ckpt_src.h_alvo.detach().clone(),
                digest_midia=ckpt_src.digest_midia,
                mrope_delta=int(ckpt_src.mrope_delta),
                evento_copia=None,
                invalidado=False,
                criado_em=criado_em_novo,
                pos_prefill_puro=pos_puro_c,
                tag_prefill_puro=tag_puro_c,
                em_uso_fork=0,
            )
            inseridos += 1
        return inseridos

    def _registrar_ckpt_pos_restore_tier2(
        self,
        estado: EstadoSlotMI300,
        entrada_ram: EntradaPrefixoRAM,
        tokens_rest: list[int],
    ) -> CheckpointPrefixoMI300 | None:
        """Registra o prefixo recém-restaurado do Tier 2 RAM em `estado.ckpts_prefixo` para servir futuros Forks H2H CoW.

        @param estado Slot destino após `restaurar_slot_gpu` concluir com sucesso.
        @param entrada_ram Entrada `EntradaPrefixoRAM` restaurada para `estado`.
        @param tokens_rest Lista de tokens exatos restaurados (`reaproveitados = len(tokens_rest)`).
        @return Instância `CheckpointPrefixoMI300` registrada ou `None` quando não elegível, sob carga ativa ou acima do orçamento.
        @llmdoc Exige `len(tokens_rest) % PAGINA_QSA == 0`, `gdn_write_pos == 0` e `num_accepted_prev == 1`
                (invariantes 100% lossless do Fork H2H). Para evitar travar `ativos` ou estourar RAM (A2):
                - Pula o clone síncrono de ~117 MiB quando há decode ativo (`_decode_ativo_durante_admissao=True`);
                - Nunca faz fallback síncrono `.cpu()` na GPU se `entrada_ram` já foi expulsa;
                - Respeita rigorosamente `FLASH_MAX_CKPTS_PREFIXO` e `FLASH_MAX_CKPTS_PREFIXO_MB` antes de clonar.
        """
        pos_rest = len(tokens_rest)
        limite = self._limite_ckpts_multi_flash()
        max_bytes = self._limite_bytes_ckpts_multi_flash()
        if (
            limite <= 0
            or max_bytes <= 0
            or bool(getattr(self, "_decode_ativo_durante_admissao", False))
            or pos_rest <= 0
            or pos_rest % PAGINA_QSA != 0
            or not self._estados_slot_gpu
            or estado.h_alvo_ultimo is None
            or int(estado.gdn_write_pos) != 0
            or int(estado.num_accepted_prev) != 1
        ):
            return None

        chaves_esperadas = set(self._estados_slot_gpu.keys())
        cache_ram_obj = getattr(self, "_cache_ram", None)
        est_ram_src = getattr(entrada_ram, "estados_gdn_ple", None)
        if not isinstance(est_ram_src, Mapping) or not chaves_esperadas.issubset(est_ram_src.keys()):
            return None
        bytes_est = _estimar_bytes_estados_ckpt(est_ram_src, chaves=chaves_esperadas)
        if bytes_est > max_bytes:
            return None

        antigo = estado.ckpts_prefixo.pop(pos_rest, None)
        if antigo is not None:
            antigo.invalidado = True
        self._evictar_ckpt_multi_lru_se_cheio(limite, bytes_novos=bytes_est, max_bytes=max_bytes)
        unicos_apos, bytes_apos, _ = self._contar_ckpts_multi_unicos_e_bytes()
        if unicos_apos >= limite or (bytes_apos + bytes_est) > max_bytes:
            return None

        estados_clonados: dict[str, Any] | None = None
        trava_ram = getattr(cache_ram_obj, "_trava", None)
        if trava_ram is not None and isinstance(cache_ram_obj, CachePrefixoTier2RAM):
            with trava_ram:
                if not getattr(entrada_ram, "expulsa", False):
                    entrada_ram.leitores_ativos += 1
                    fixou_leitor = True
                else:
                    fixou_leitor = False
            if fixou_leitor:
                try:
                    estados_clonados = self._clonar_estados_cpu_para_ckpt(
                        {k: est_ram_src[k] for k in chaves_esperadas}
                    )
                finally:
                    with trava_ram:
                        entrada_ram.leitores_ativos = max(0, int(entrada_ram.leitores_ativos) - 1)
                        if entrada_ram.expulsa and entrada_ram.leitores_ativos == 0:
                            cache_ram_obj._finalizar_remocao_entrada_locked(entrada_ram)
        elif not getattr(entrada_ram, "expulsa", False):
            estados_clonados = self._clonar_estados_cpu_para_ckpt(
                {k: est_ram_src[k] for k in chaves_esperadas}
            )

        if estados_clonados is None:
            return None

        pos_puro_r = min(pos_rest, max(0, int(getattr(estado, "pos_prefill_puro", 0))))
        tag_puro_r = str(getattr(estado, "tag_prefill_puro", "") or "") if pos_puro_r > 0 else ""
        ckpt_rest = CheckpointPrefixoMI300(
            pos_tokens=pos_rest,
            tokens=list(tokens_rest),
            estados_cpu=estados_clonados,
            h_alvo=estado.h_alvo_ultimo.detach().clone(),
            digest_midia=b"",
            mrope_delta=0,
            evento_copia=None,
            invalidado=False,
            pos_prefill_puro=pos_puro_r,
            tag_prefill_puro=tag_puro_r,
            em_uso_fork=0,
        )
        estado.ckpts_prefixo[pos_rest] = ckpt_rest
        return ckpt_rest

    def _executar_fork_h2h_slot(self, estado: EstadoSlotMI300, plano: _PlanoForkH2HMI300) -> bool:
        """Materializa Fork H2H via Copy-on-Write (`FLASH_FORK_H2H_COW=1`) ou cópia por runs contíguos e restaura GDN+PLE.

        @param estado Slot destino já marcado como `ocupado=True`.
        @param plano Plano `_PlanoForkH2HMI300` selecionado por `_selecionar_slot_livre`.
        @return `True` se o fork concluiu com sucesso; `False` se a origem foi invalidada (tratar como miss limpo).
        @llmdoc Protege `st_src.ocupado = True` num `try/finally` antes de qualquer reset/alocação (paridade com
                `motor_qwen4_mi300.py`), impedindo evicção da origem durante `garantir_paginas`/`isolar_pagina_cow`.
                No modo CoW padrão (`FLASH_FORK_H2H_COW=1`), compartilha `[0, n_pags)` com 0 bytes copiados em HBM3
                e isola apenas a última página `n_pags - 1` (481 KiB) para escritas da fronteira draft KV (`inicio_pos - 1`)
                e eventual cauda não-múltipla de 16, sem `cuda.synchronize()` bloqueante. No modo fallback (`=0`),
                decompõe em runs contíguos `(s0, d0, qtd)` com `.copy_(..., non_blocking=True)` e `index_copy_` em
                blocos `<= 1024` apenas para pares avulsos.
        """
        st_src = plano.slot_origem
        ckpt = plano.ckpt
        n_pags = int(plano.num_paginas)

        def _origem_valida() -> bool:
            return (
                int(getattr(st_src, "geracao", 0)) == plano.geracao_origem
                and not ckpt.invalidado
                and len(st_src.paginas) >= n_pags
                and tuple(st_src.paginas[:n_pags]) == plano.paginas_origem_snapshot
            )

        if not _origem_valida():
            return False

        # Garante que nenhuma alocação ou isolamento CoW evicte o slot de origem enquanto este fork ocorre.
        era_ocupado_src = bool(st_src.ocupado)
        st_src.ocupado = True
        salvar_dst_ram = not self._fork_destino_dispensa_salvar_ram_flash(estado, plano)
        lk_handle_dst = estado.lookup_handle
        candidatos_heranca: list[tuple[int, CheckpointPrefixoMI300, bool]] = []
        try:
            estado.lookup_handle = None
            try:
                self._resetar_estado_slot(estado, salvar_em_ram=salvar_dst_ram)
            finally:
                estado.lookup_handle = lk_handle_dst
            if not _origem_valida():
                self._resetar_estado_slot(estado, salvar_em_ram=False)
                return False

            pags_src = list(plano.paginas_origem_snapshot)
            t = self.torch
            usar_cow = (
                self._fork_h2h_cow_ativo()
                and hasattr(self._alocador_qsa, "compartilhar_paginas_cow")
                and hasattr(self._alocador_qsa, "isolar_pagina_cow")
            )
            if usar_cow:
                try:
                    self._alocador_qsa.compartilhar_paginas_cow(estado, pags_src)
                    if n_pags > 0:
                        self._alocador_qsa.isolar_pagina_cow(
                            estado,
                            n_pags - 1,
                            list(self._estados_kv_gpu.values()),
                            self._slots,
                            self._resetar_estado_slot,
                        )
                except Exception:
                    self._resetar_estado_slot(estado, salvar_em_ram=False)
                    raise

                with t.inference_mode():
                    if ckpt.evento_copia is not None:
                        ckpt.evento_copia.synchronize()
                        ckpt.evento_copia = None
                    s_id = estado.slot_id
                    teve_h2d_fk = False
                    for nome_est, tensor_gpu in self._estados_slot_gpu.items():
                        snap_cpu = ckpt.estados_cpu.get(nome_est)
                        if snap_cpu is not None:
                            eh_cuda_fk = bool(getattr(tensor_gpu, "is_cuda", False))
                            tensor_gpu[s_id].copy_(snap_cpu, non_blocking=eh_cuda_fk)
                            if eh_cuda_fk:
                                teve_h2d_fk = True
                    if teve_h2d_fk:
                        cuda_mod_fk = getattr(t, "cuda", None)
                        if cuda_mod_fk is not None and callable(getattr(cuda_mod_fk, "Event", None)):
                            ev_fk = cuda_mod_fk.Event()
                            ev_fk.record()
                            st_src.ckpt_prompt_evento_fork = ev_fk
            else:
                self._alocador_qsa.garantir_paginas(
                    estado, plano.pos_tokens + T_PASSO_MTP, self._slots, self._resetar_estado_slot
                )
                if not _origem_valida():
                    self._resetar_estado_slot(estado, salvar_em_ram=False)
                    return False

                pags_dst = list(estado.paginas[:n_pags])
                runs_cont, avulsos_src, avulsos_dst = _decompor_runs_copia_paginas(pags_src, pags_dst)
                with t.inference_mode():
                    for tensor_kv in self._estados_kv_gpu.values():
                        dev_kv = tensor_kv.device
                        for s0, d0, qtd in runs_cont:
                            tensor_kv[d0 : d0 + qtd].copy_(tensor_kv[s0 : s0 + qtd], non_blocking=True)
                        if avulsos_src:
                            for ini in range(0, len(avulsos_src), BLOCO_COPIA_H2H_AVULSOS):
                                fim = min(len(avulsos_src), ini + BLOCO_COPIA_H2H_AVULSOS)
                                idx_s = t.tensor(avulsos_src[ini:fim], dtype=t.long, device=dev_kv)
                                idx_d = t.tensor(avulsos_dst[ini:fim], dtype=t.long, device=dev_kv)
                                tensor_kv.index_copy_(0, idx_d, tensor_kv.index_select(0, idx_s))

                    if ckpt.evento_copia is not None:
                        ckpt.evento_copia.synchronize()
                        ckpt.evento_copia = None
                    s_id = estado.slot_id
                    for nome_est, tensor_gpu in self._estados_slot_gpu.items():
                        snap_cpu = ckpt.estados_cpu.get(nome_est)
                        if snap_cpu is not None:
                            tensor_gpu[s_id].copy_(
                                snap_cpu, non_blocking=bool(getattr(tensor_gpu, "is_cuda", False))
                            )
                cuda_mod = getattr(t, "cuda", None)
                tem_cuda_dst = any(
                    bool(getattr(v, "is_cuda", False)) for v in self._estados_slot_gpu.values()
                ) or any(bool(getattr(v, "is_cuda", False)) for v in self._estados_kv_gpu.values())
                if (
                    tem_cuda_dst
                    and cuda_mod is not None
                    and callable(getattr(cuda_mod, "synchronize", None))
                ):
                    cuda_mod.synchronize()

            # Coleta os checkpoints herdáveis enquanto `st_src` ainda está protegido contra reset/evicção.
            ckpts_src_mapa = getattr(st_src, "ckpts_prefixo", None) or {}
            posicoes_coletadas: set[int] = set()
            mv_ckpt_base: memoryview | None = None
            if ckpts_src_mapa and ckpt.tokens:
                try:
                    mv_ckpt_base = ckpt.obter_mv_tokens()
                except (OverflowError, TypeError, ValueError):
                    mv_ckpt_base = None
            for pos_c, ckpt_c in ckpts_src_mapa.items():
                if (
                    0 < pos_c <= plano.pos_tokens
                    and not ckpt_c.invalidado
                    and ckpt_c.estados_cpu
                    and ckpt_c.h_alvo is not None
                    and len(ckpt_c.tokens) == pos_c
                    and _prefixo_igual_rapido(
                        ckpt.tokens,
                        ckpt_c.tokens,
                        pos_c,
                        mv_prompt=mv_ckpt_base,
                        mv_alvo=ckpt_c.obter_mv_tokens() if mv_ckpt_base is not None else None,
                    )
                ):
                    if ckpt_c.evento_copia is not None:
                        ckpt_c.evento_copia.synchronize()
                        ckpt_c.evento_copia = None
                    candidatos_heranca.append((pos_c, ckpt_c, False))
                    posicoes_coletadas.add(pos_c)
            if (
                plano.pos_tokens > 0
                and plano.pos_tokens not in posicoes_coletadas
                and ckpt.estados_cpu
                and ckpt.h_alvo is not None
                and len(ckpt.tokens) == plano.pos_tokens
            ):
                # `plano.ckpt` sintetizado de `st_src.ckpt_prompt_estados` usa buffers reutilizáveis in-place:
                # clona `estados_cpu` para impedir aliasing mutável quando `st_src` fizer novo prefill.
                veio_de_ckpts_src = ckpts_src_mapa.get(plano.pos_tokens) is ckpt
                candidatos_heranca.append((plano.pos_tokens, ckpt, not veio_de_ckpts_src))
        except Exception:
            if lk_handle_dst and getattr(self, "_lib_lookup", None) is not None:
                self._lib_lookup.mk_lookup_limpar(lk_handle_dst)
            raise
        finally:
            st_src.ocupado = era_ocupado_src

        estado.tokens_em_cache = list(ckpt.tokens)
        estado.gdn_write_pos = 0
        estado.num_accepted_prev = 1
        estado.h_alvo_ultimo = ckpt.h_alvo.detach().clone()
        estado.digest_midia = plano.digest_midia
        estado.mrope_delta = int(plano.mrope_delta)
        estado.draft_pos_sinc = plano.pos_tokens
        estado.pos_prefill_puro = min(plano.pos_tokens, max(0, int(ckpt.pos_prefill_puro)))
        estado.tag_prefill_puro = (
            str(getattr(ckpt, "tag_prefill_puro", "") or "") if estado.pos_prefill_puro > 0 else ""
        )
        uid_src_cow = str(getattr(st_src, "uid_geracao_cow", "") or "")
        if not uid_src_cow:
            uid_src_cow = self._novo_uid_geracao_cow()
            st_src.uid_geracao_cow = uid_src_cow
            st_src.pos_cow_compartilhado = max(int(getattr(st_src, "pos_cow_compartilhado", 0)), plano.pos_tokens)
            if st_src.ckpt_prompt_tokens and not getattr(st_src, "ckpt_prompt_uid_geracao_cow", ""):
                st_src.ckpt_prompt_uid_geracao_cow = uid_src_cow
                st_src.ckpt_prompt_pos_cow_compartilhado = min(
                    len(st_src.ckpt_prompt_tokens), int(st_src.pos_cow_compartilhado)
                )
        estado.uid_geracao_cow = uid_src_cow
        estado.pos_cow_compartilhado = min(
            plano.pos_tokens,
            int(getattr(st_src, "pos_cow_compartilhado", 0)),
        )
        self._herdar_ckpts_prefixo_apos_fork(estado, candidatos_heranca)
        estado._ple_ngram_sujo_hipgraph = False
        self._invalidar_dflash2_slot(estado, reiniciar_histerese=True)
        self._sincronizar_lookup_prefixo_slot(estado, estado.tokens_em_cache, slot_src=st_src)
        self._total_fork_h2h_hits = int(getattr(self, "_total_fork_h2h_hits", 0)) + 1
        return True

    def _limpar_contexto_prefill(self, prefill: _PrefillEmCursoMI300) -> None:
        """Libera referências GPU temporárias de um `_PrefillEmCursoMI300` após erro ou cancelamento.

        @param prefill Contexto em curso cujos buffers efêmeros serão descartados.
        @return None
        @llmdoc Evita retenção de `partes_x_final`, `inputs_embeds` e estados temporários GDN/PLE na HBM3.
        """
        ctx = getattr(prefill, "ctx_prefill", None)
        if ctx is None:
            return
        if isinstance(getattr(ctx, "partes_x_final", None), list):
            ctx.partes_x_final.clear()
        if isinstance(getattr(ctx, "estados_gdn_S", None), dict):
            ctx.estados_gdn_S.clear()
        if isinstance(getattr(ctx, "hists_gdn_conv", None), dict):
            ctx.hists_gdn_conv.clear()
        if hasattr(ctx, "hist_ple_conv"):
            ctx.hist_ple_conv = None
        if hasattr(ctx, "inputs_embeds"):
            ctx.inputs_embeds = None
        if hasattr(ctx, "pos_mrope_t"):
            ctx.pos_mrope_t = None
        if hasattr(prefill, "dflash2_taps_prefill"):
            prefill.dflash2_taps_prefill = None

    def _iniciar_prefill_trabalho(
        self, trab: _TrabalhoDecodificacao
    ) -> tuple[_PrefillEmCursoMI300 | None, bool]:
        """Seleciona slot livre, restaura cache/ckpt, codifica visão e prepara o prefill chunk a chunk.

        @param trab Trabalho pendente pronto para admissão na GPU.
        @return Tupla `(prefill_em_curso, entrou_decode_imediato)`. Quando `prefill_em_curso` não é `None`,
                o chamador deve conduzir os chunks via `_executar_um_chunk_prefill_trabalho` e
                `_finalizar_prefill_trabalho`.
        @llmdoc Preserva 100% de compatibilidade com testes que sobrescrevem `executar_prefill_matricial`
                sem sobrescrever `preparar_prefill_matricial`. Em qualquer exceção (A17), reseta o slot
                com `salvar_em_ram=False` e libera a vaga imediatamente.
        """
        self._materializar_estado_b1_se_pendente()
        faixas_trab = getattr(trab, "faixas_midias", ())
        try:
            sel = self._selecionar_slot_livre(
                trab.prompt_ids,
                trab.resetar_sempre,
                trab.digest_midia,
                faixas_midias=faixas_trab,
            )
        except TypeError:
            sel = self._selecionar_slot_livre(trab.prompt_ids, trab.resetar_sempre, trab.digest_midia)
        if sel is None:
            # A17: nunca deixar consumidora bloqueada em `fila_saida.get()` quando não houver slot livre.
            trab.fila_saida.put(
                {
                    "tipo": "erro",
                    "mensagem": "RuntimeError: nenhum slot livre disponível no escalonador MI300X",
                }
            )
            trab.fila_saida.put(None)
            return None, False
        estado, reaproveitados, usar_ckpt_prompt = sel
        sucesso_handoff = False
        finalizado = False

        try:
            trab.estado = estado
            trab.reaproveitados = reaproveitados
            n_entrada = len(trab.prompt_ids)
            self._total_requisicoes += 1
            trab.t_inicio = time.monotonic()

            entrada_ram_pend = getattr(estado, "entrada_ram_pendente", None)
            estado.entrada_ram_pendente = None
            plano_fork = getattr(estado, "fork_h2h_pendente", None)
            estado.fork_h2h_pendente = None
            ckpt_pos_pend = getattr(estado, "ckpt_pos_pendente", None)
            estado.ckpt_pos_pendente = None
            plano_pendente_invalidado = False

            if entrada_ram_pend is not None:
                self._resetar_estado_slot(estado, salvar_em_ram=True)
                tokens_necessarios_ram = max(
                    n_entrada + T_PASSO_MTP,
                    int(entrada_ram_pend.num_paginas) * PAGINA_QSA,
                )
                self._alocador_qsa.garantir_paginas(
                    estado, tokens_necessarios_ram, self._slots, self._resetar_estado_slot
                )
                try:
                    info_rest = self._cache_ram.restaurar_slot_gpu(
                        entrada_ram_pend,
                        kv_destino=self._estados_kv_gpu,
                        estados_gdn_ple_destino=self._estados_slot_gpu,
                        paginas_destino=estado.paginas,
                        slot_id=estado.slot_id,
                        sincronizar=True,
                    )
                except LookupError:
                    self._resetar_estado_slot(estado, salvar_em_ram=False)
                    reaproveitados = 0
                    trab.reaproveitados = 0
                    plano_pendente_invalidado = True
                else:
                    tokens_rest = list(entrada_ram_pend.tokens)
                    estado.tokens_em_cache = tokens_rest
                    estado.h_alvo_ultimo = info_rest["h_alvo_ultimo"]
                    estado.gdn_write_pos = int(info_rest["gdn_write_pos"])
                    estado.num_accepted_prev = int(info_rest["num_accepted_prev"])
                    estado.digest_midia = b""
                    estado.mrope_delta = 0
                    estado.draft_pos_sinc = len(tokens_rest)
                    self._invalidar_dflash2_slot(estado)
                    estado.pos_prefill_puro = min(
                        len(tokens_rest),
                        max(0, int(getattr(entrada_ram_pend, "pos_prefill_puro", 0))),
                    )
                    estado.tag_prefill_puro = (
                        str(getattr(entrada_ram_pend, "tag_caminho_dedup", "") or "")
                        if estado.pos_prefill_puro > 0
                        else ""
                    )
                    self._registrar_ckpt_pos_restore_tier2(estado, entrada_ram_pend, tokens_rest)
                    self._lookup_adicionar(estado, tokens_rest, registrar_compartilhado=False)
                    self._zerar_gdn_replay_slots([estado.slot_id])
                    reaproveitados = len(tokens_rest)
                    trab.reaproveitados = reaproveitados
                    self._total_tier2_restores = int(getattr(self, "_total_tier2_restores", 0)) + 1
            elif plano_fork is not None:
                try:
                    ok_fork = self._executar_fork_h2h_slot(estado, plano_fork)
                finally:
                    plano_fork.ckpt.em_uso_fork = max(0, int(plano_fork.ckpt.em_uso_fork) - 1)
                if not ok_fork:
                    reaproveitados = 0
                    trab.reaproveitados = 0
                    plano_pendente_invalidado = True
                else:
                    self._zerar_gdn_replay_slots([estado.slot_id])
            elif ckpt_pos_pend is not None and reaproveitados > 0:
                ckpt_m = getattr(estado, "ckpts_prefixo", {}).get(ckpt_pos_pend)
                if ckpt_m is not None and not ckpt_m.invalidado and ckpt_m.estados_cpu:
                    if ckpt_m.evento_copia is not None:
                        ckpt_m.evento_copia.synchronize()
                        ckpt_m.evento_copia = None
                    s_id = estado.slot_id
                    for nome_est, tensor_gpu in self._estados_slot_gpu.items():
                        snap_cpu = ckpt_m.estados_cpu.get(nome_est)
                        if snap_cpu is not None:
                            tensor_gpu[s_id].copy_(snap_cpu, non_blocking=bool(getattr(tensor_gpu, "is_cuda", False)))
                    cuda_mod = getattr(self.torch, "cuda", None)
                    tem_cuda_m = any(bool(getattr(v, "is_cuda", False)) for v in self._estados_slot_gpu.values())
                    if tem_cuda_m and cuda_mod is not None and callable(getattr(cuda_mod, "synchronize", None)):
                        cuda_mod.synchronize()
                    n_pags_m = (ckpt_pos_pend + PAGINA_QSA - 1) // PAGINA_QSA
                    self._alocador_qsa.encolher_paginas_slot(estado, n_pags_m)
                    for pos_exc in [p for p in list(estado.ckpts_prefixo) if p > ckpt_pos_pend]:
                        c_exc = estado.ckpts_prefixo.pop(pos_exc)
                        c_exc.invalidado = True
                    if len(estado.ckpt_prompt_tokens) > ckpt_pos_pend:
                        estado.ckpt_prompt_tokens = []
                        estado.ckpt_prompt_h_alvo = None
                        estado.ckpt_prompt_digest_midia = b""
                        estado.ckpt_prompt_mrope_delta = 0
                        estado.ckpt_prompt_pos_prefill_puro = 0
                        estado.ckpt_prompt_tag_prefill_puro = ""
                    estado.tokens_em_cache = list(ckpt_m.tokens)
                    estado.gdn_write_pos = 0
                    estado.num_accepted_prev = 1
                    estado.h_alvo_ultimo = ckpt_m.h_alvo.detach().clone()
                    estado.digest_midia = ckpt_m.digest_midia
                    estado.mrope_delta = int(ckpt_m.mrope_delta)
                    estado.draft_pos_sinc = ckpt_pos_pend
                    self._invalidar_dflash2_slot(estado)
                    estado.pos_prefill_puro = min(ckpt_pos_pend, max(0, int(ckpt_m.pos_prefill_puro)))
                    estado.tag_prefill_puro = (
                        str(getattr(ckpt_m, "tag_prefill_puro", "") or "")
                        if estado.pos_prefill_puro > 0
                        else ""
                    )
                    estado.draft_pendente_pos = None
                    estado.draft_pendente_h.clear()
                    estado.draft_pendente_ids.clear()
                    estado._ple_ngram_sujo_hipgraph = False
                    self._sincronizar_lookup_prefixo_slot(estado, estado.tokens_em_cache)
                    self._zerar_gdn_replay_slots([estado.slot_id])
                else:
                    reaproveitados = 0
                    trab.reaproveitados = 0
                    plano_pendente_invalidado = True
            elif usar_ckpt_prompt and reaproveitados > 0 and estado.ckpt_prompt_estados is not None:
                # Restaura apenas GDN+PLE (~117 MiB, ~2,5 ms) mantendo 100% das páginas KV do prefixo na HBM3!
                self._sincronizar_evento_ckpt_prompt(estado)
                s_id = estado.slot_id
                for nome_est, tensor_gpu in self._estados_slot_gpu.items():
                    snap_cpu = estado.ckpt_prompt_estados.get(nome_est)
                    if snap_cpu is not None:
                        tensor_gpu[s_id].copy_(snap_cpu, non_blocking=bool(getattr(tensor_gpu, "is_cuda", False)))
                cuda_mod = getattr(self.torch, "cuda", None)
                tem_cuda_cp = any(bool(getattr(v, "is_cuda", False)) for v in self._estados_slot_gpu.values())
                if tem_cuda_cp and cuda_mod is not None:
                    if callable(getattr(cuda_mod, "Event", None)):
                        ev_rest = cuda_mod.Event()
                        ev_rest.record()
                        estado.ckpt_prompt_evento_fork = ev_rest
                    elif callable(getattr(cuda_mod, "synchronize", None)):
                        cuda_mod.synchronize()
                estado.tokens_em_cache = list(estado.ckpt_prompt_tokens)
                estado.gdn_write_pos = 0
                estado.num_accepted_prev = 1
                estado.h_alvo_ultimo = estado.ckpt_prompt_h_alvo.detach().clone()
                estado.digest_midia = estado.ckpt_prompt_digest_midia
                estado.mrope_delta = estado.ckpt_prompt_mrope_delta
                estado.draft_pos_sinc = len(estado.tokens_em_cache)
                self._invalidar_dflash2_slot(estado)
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
                for pos_exc in [p for p in list(getattr(estado, "ckpts_prefixo", ())) if p > reaproveitados]:
                    c_exc = estado.ckpts_prefixo.pop(pos_exc)
                    c_exc.invalidado = True
                estado.draft_pendente_pos = None
                estado.draft_pendente_h.clear()
                estado.draft_pendente_ids.clear()
                # A5: `ckpt_prompt_estados` acabou de restaurar o snapshot exato de `ple_ngram_state` (9 colunas);
                # limpa a flag de dirty do HIP Graph para impedir que `_sincronizar_ple_ngram_slot_flash` sobrescreva
                # as colunas 2..8 restauradas logo em seguida.
                estado._ple_ngram_sujo_hipgraph = False
                self._sincronizar_lookup_prefixo_slot(estado, estado.tokens_em_cache)
                self._zerar_gdn_replay_slots([estado.slot_id])

            if reaproveitados == 0:
                self._resetar_estado_slot(estado)
                # Só reconsulta Tier 2 RAM se um plano pendente (`plano_fork` / `ckpt_pos_pend` / `entrada_ram_pend`)
                # foi invalidado no meio do setup — elimina a 2ª busca completa e o miss duplo em cold misses normais!
                if plano_pendente_invalidado and not trab.resetar_sempre and self._cache_ram_habilitado():
                    entrada_ram = self._cache_ram.buscar_melhor_prefixo(trab.prompt_ids)
                    if (
                        entrada_ram is not None
                        and len(entrada_ram.tokens) < n_entrada
                        and digest_midias_ate(faixas_trab, len(entrada_ram.tokens), trab.digest_midia) == b""
                    ):
                        tokens_necessarios_ram = max(
                            n_entrada + T_PASSO_MTP,
                            int(entrada_ram.num_paginas) * PAGINA_QSA,
                        )
                        self._alocador_qsa.garantir_paginas(
                            estado, tokens_necessarios_ram, self._slots, self._resetar_estado_slot
                        )
                        try:
                            info_rest = self._cache_ram.restaurar_slot_gpu(
                                entrada_ram,
                                kv_destino=self._estados_kv_gpu,
                                estados_gdn_ple_destino=self._estados_slot_gpu,
                                paginas_destino=estado.paginas,
                                slot_id=estado.slot_id,
                                sincronizar=True,
                            )
                        except LookupError:
                            # A22: entrada expulsa do Tier 2 durante `garantir_paginas` -> trata como miss limpo.
                            self._resetar_estado_slot(estado, salvar_em_ram=False)
                            reaproveitados = 0
                            trab.reaproveitados = 0
                        else:
                            tokens_rest = list(entrada_ram.tokens)
                            estado.tokens_em_cache = tokens_rest
                            estado.h_alvo_ultimo = info_rest["h_alvo_ultimo"]
                            estado.gdn_write_pos = int(info_rest["gdn_write_pos"])
                            estado.num_accepted_prev = int(info_rest["num_accepted_prev"])
                            estado.digest_midia = b""
                            estado.mrope_delta = 0
                            estado.draft_pos_sinc = len(tokens_rest)
                            self._invalidar_dflash2_slot(estado)
                            estado.pos_prefill_puro = min(
                                len(tokens_rest),
                                max(0, int(getattr(entrada_ram, "pos_prefill_puro", 0))),
                            )
                            estado.tag_prefill_puro = (
                                str(getattr(entrada_ram, "tag_caminho_dedup", "") or "")
                                if estado.pos_prefill_puro > 0
                                else ""
                            )
                            self._registrar_ckpt_pos_restore_tier2(estado, entrada_ram, tokens_rest)
                            self._lookup_adicionar(estado, tokens_rest, registrar_compartilhado=False)
                            reaproveitados = len(tokens_rest)
                            trab.reaproveitados = reaproveitados
                            self._total_tier2_restores = int(getattr(self, "_total_tier2_restores", 0)) + 1

            if reaproveitados > 0:
                self._total_prefix_hits += 1

            trab.fila_saida.put(
                {
                    "tipo": "inicio",
                    "id": trab.id_req,
                    "tokens_entrada": n_entrada,
                    "tokens_reaproveitados": reaproveitados,
                    "cache_radix": self._metricas_cache_radix(),
                }
            )

            # Garante páginas físicas para todo o prompt + janela MTP (incluindo d2/d3 em total_prompt+1)
            # e isola via CoW qualquer página existente na faixa de escrita (`inicio_pos - 1` do draft KV em diante).
            pos_cow_prefill: int | None = None
            if reaproveitados > 0:
                pos_cow_prefill = max(0, reaproveitados - 1)
                if estado.draft_pendente_h and estado.draft_pendente_pos is not None:
                    pos_cow_prefill = min(pos_cow_prefill, max(0, int(estado.draft_pendente_pos)))
            self._garantir_paginas_slot(
                estado, n_entrada + T_PASSO_MTP, pos_escrita_inicio=pos_cow_prefill
            )
            paginas_gpu = self._alocador_qsa.obter_paginas_gpu(estado)
            if reaproveitados > 0 and estado._ple_ngram_sujo_hipgraph:
                self._sincronizar_ple_ngram_slot_flash(estado)
            if reaproveitados > 0 and estado.draft_pendente_h:
                self._sincronizar_draft_pendente(estado, paginas_gpu)

            # Emite progresso inicial + callback por chunk para o gráfico ao vivo de Prefill tok/s no painel.
            novos_prompt = max(1, n_entrada - reaproveitados)
            trab.fila_saida.put(
                {
                    "tipo": "fase",
                    "fase": "lendo",
                    "progresso": 0.0,
                    "consumidos": reaproveitados,
                    "base": reaproveitados,
                }
            )

            def _emitir_progresso_prefill(fracao: float) -> None:
                f_lim = max(0.0, min(1.0, float(fracao)))
                cons = reaproveitados + int(round(f_lim * novos_prompt))
                trab.fila_saida.put(
                    {
                        "tipo": "fase",
                        "fase": "lendo",
                        "progresso": f_lim,
                        "consumidos": min(n_entrada, cons),
                        "base": reaproveitados,
                    }
                )

            # Checkpoint pré-sufixo (`ckpt_prompt`) + multi-checkpoints periódicos `16k`:
            # - `pos_ckpt_alvo`: corta antes de `<|im_start|>assistant\n<think>` sem cortar mídias; quando uma imagem
            #   tardia ocupa o final do prompt, recua para a fronteira de página antes da mídia em vez de cair no
            #   fallback pós-`<think>` em `n_entrada`.
            # - `posicoes_ckpt_extra`: fronteiras `16k, 32k, ...` para hits in-place e Fork H2H concorrente.
            ckpt_salvo_flag = [False]
            ckpt_extra_salvo_flag = [False]
            pos_ckpt_alvo = self._calcular_pos_ckpt_prompt_seguro(trab, reaproveitados)
            posicoes_ckpt_extra = self._calcular_posicoes_ckpt_multi_flash(trab, reaproveitados, pos_ckpt_alvo)

            chunk_prefill_eff = int(getattr(self, "_flash_chunk_prefill", CHUNK_PREFILL_FLASH_PADRAO))
            pos_puro_estado = max(0, int(getattr(estado, "pos_prefill_puro", 0)))
            tag_puro_estado = str(getattr(estado, "tag_prefill_puro", "") or "")
            modo_grade_ini = _modo_grade_por_tag_prefill_flash(tag_puro_estado, pos_puro_estado)
            passo_grade_ini = (
                CHUNK_PREFILL_PREEMPTIVO_FLASH_PADRAO
                if modo_grade_ini == "c4096"
                else CHUNK_PREFILL_FLASH_PADRAO
            )
            pos_puro_base = (min(pos_puro_estado, reaproveitados) // passo_grade_ini) * passo_grade_ini
            if pos_puro_base == 0:
                modo_grade_ini = ""
            prefill_puro_ativo_ini = (
                not faixas_trab
                and not trab.digest_midia
                and (
                    reaproveitados == 0
                    or (
                        reaproveitados == pos_puro_estado
                        and bool(modo_grade_ini)
                        and reaproveitados % passo_grade_ini == 0
                        and pos_puro_base == reaproveitados
                    )
                )
            )
            rastreio_puro = _RastreioPrefillPuroMI300(
                ativo=prefill_puro_ativo_ini,
                pos_atual=pos_puro_base,
                pos1_previsto=-1,
                pos_se_pos1=pos_puro_base,
                modo_grade=modo_grade_ini,
                modo_grade_se_pos1=modo_grade_ini,
            )

            def _pos_e_tag_puro_em(pos_corte: int) -> tuple[int, str]:
                p_i = int(pos_corte)
                if rastreio_puro.pos1_previsto == p_i:
                    pos_ef = min(p_i, rastreio_puro.pos_se_pos1)
                    tag_ef = _tag_por_modo_grade_prefill_flash(rastreio_puro.modo_grade_se_pos1) if pos_ef > 0 else ""
                    return pos_ef, tag_ef
                pos_ef = min(p_i, rastreio_puro.pos_atual)
                tag_ef = _tag_por_modo_grade_prefill_flash(rastreio_puro.modo_grade) if pos_ef > 0 else ""
                return pos_ef, tag_ef

            def _capturar_checkpoint_prefixo(pos_salva: int, h_ckpt: Any) -> None:
                pos_puro_cp, tag_puro_cp = _pos_e_tag_puro_em(pos_salva)
                self._capturar_checkpoint_prefixo_slot(
                    estado,
                    trab,
                    pos_salva,
                    h_ckpt,
                    pos_prefill_puro=pos_puro_cp,
                    tag_prefill_puro=tag_puro_cp,
                )
                ckpt_salvo_flag[0] = True

            def _capturar_checkpoint_multi(pos_salva: int, h_ckpt: Any) -> None:
                pos_puro_cm, tag_puro_cm = _pos_e_tag_puro_em(pos_salva)
                self._capturar_ckpt_multi_slot(
                    estado,
                    trab,
                    pos_salva,
                    h_ckpt,
                    pos_prefill_puro=pos_puro_cm,
                    tag_prefill_puro=tag_puro_cm,
                )
                ckpt_extra_salvo_flag[0] = True

            def _atualizar_checkpoint_draft_raw_cauda(pos_salva: int) -> None:
                chave_dr = "draft::model.layers.0.self_attn.raw_key_cache"
                src_dr = self.estados_gpu.get(chave_dr)
                if src_dr is None:
                    return
                fatia_dr = src_dr[estado.slot_id].detach()
                eh_cuda_dr = bool(getattr(fatia_dr, "is_cuda", False))
                cuda_m = getattr(self.torch, "cuda", None)
                usar_nb_dr = bool(
                    eh_cuda_dr
                    and cuda_m is not None
                    and callable(getattr(cuda_m, "is_available", None))
                    and cuda_m.is_available()
                )
                atualizou_cp = False
                if (
                    pos_ckpt_alvo is not None
                    and int(pos_salva) == int(pos_ckpt_alvo)
                    and estado.ckpt_prompt_estados is not None
                    and len(estado.ckpt_prompt_tokens) == int(pos_salva)
                    and chave_dr in estado.ckpt_prompt_estados
                ):
                    self._sincronizar_evento_ckpt_prompt(estado)
                    estado.ckpt_prompt_estados[chave_dr].copy_(fatia_dr, non_blocking=usar_nb_dr)
                    atualizou_cp = True
                ckpt_m_dr = estado.ckpts_prefixo.get(int(pos_salva))
                atualizou_cm = False
                if ckpt_m_dr is not None and not ckpt_m_dr.invalidado and chave_dr in ckpt_m_dr.estados_cpu:
                    if ckpt_m_dr.evento_copia is not None:
                        ckpt_m_dr.evento_copia.synchronize()
                        ckpt_m_dr.evento_copia = None
                    ckpt_m_dr.estados_cpu[chave_dr].copy_(fatia_dr, non_blocking=usar_nb_dr)
                    atualizou_cm = True
                if eh_cuda_dr and cuda_m is not None and (atualizou_cp or atualizou_cm):
                    if callable(getattr(cuda_m, "Event", None)):
                        ev_dr = cuda_m.Event()
                        ev_dr.record()
                        if atualizou_cp:
                            estado.ckpt_prompt_evento = ev_dr
                        if atualizou_cm and ckpt_m_dr is not None:
                            ckpt_m_dr.evento_copia = ev_dr
                    elif callable(getattr(cuda_m, "synchronize", None)):
                        cuda_m.synchronize()

            # Codificação visual standalone (somente para as mídias novas presentes na cauda [reaproveitados:]).
            inputs_embeds_mm: Any = None
            inputs_embeds_offset_mm: int = 0
            if (trab.midias_imagens or trab.midias_videos) and self._torre_visual is not None and self._cfg_visao is not None:
                cfg_v = self._cfg_visao
                trecho_novo = trab.prompt_ids[reaproveitados:]
                tem_vis_novo = any(
                    tid == cfg_v.image_token_id or tid == cfg_v.video_token_id for tid in trecho_novo
                )
                if tem_vis_novo:
                    imgs_cauda, vids_cauda = selecionar_midias_cauda_prefill(
                        trab.prompt_ids,
                        reaproveitados,
                        trab.midias_imagens,
                        trab.midias_videos,
                        cfg_v,
                    )
                    with self.torch.inference_mode():
                        emb_imgs = (
                            self._torre_visual.codificar_midias(imgs_cauda)
                            if imgs_cauda
                            else None
                        )
                        emb_vids = (
                            self._torre_visual.codificar_midias(vids_cauda)
                            if vids_cauda
                            else None
                        )
                        ids_cauda_gpu = self.torch.tensor(trecho_novo, dtype=self.torch.long, device="cuda:0")
                        emb_texto = self.pesos_gpu["model.embed_tokens.weight"][ids_cauda_gpu]
                        inputs_embeds_mm = mesclar_embeddings_multimodais(
                            emb_texto,
                            ids_cauda_gpu,
                            emb_imgs,
                            emb_vids,
                            cfg_v,
                            in_place=True,
                        )
                        inputs_embeds_offset_mm = int(reaproveitados)

            cfg_mrope = getattr(self, "_cfg_visao", None)
            lin_ple_hbm3_slot = int(getattr(self.tabela_ple, "linhas_hbm3", 0))
            kw_prefill: dict[str, Any] = dict(
                prompt_ids=trab.prompt_ids,
                inicio_pos=reaproveitados,
                slot=estado.slot_id,
                pagina_base=0,
                write_pos_inicial=estado.gdn_write_pos,
                pesos_gpu=self.pesos_gpu,
                buffers_gpu=self.estados_gpu,
                tabela_ple_u8=None if lin_ple_hbm3_slot > 0 else self.tabela_ple.array_u8,
                lut_ple_bf16=self._lut_ple_bf16,
                mult_u64=self._ple_mult_u64,
                sizes_i64=self._ple_sizes_i64,
                offs_i64=self._ple_offs_i64,
                ptr_ple_device=(
                    int(self.tabela_ple.ponteiro_device_cauda)
                    if hasattr(self.tabela_ple, "ponteiro_device_cauda")
                    else int(getattr(self.tabela_ple, "ponteiro_device", 0))
                ),
                ptr_ple_hbm3=int(getattr(self.tabela_ple, "ponteiro_hbm3", 0)),
                linhas_ple_hbm3=lin_ple_hbm3_slot,
                total_linhas_ple=int(getattr(self.tabela_ple, "total_linhas", 0)),
                incluir_draft_mtp=True,
                chunk_tamanho=int(getattr(self, "_flash_chunk_prefill", CHUNK_PREFILL_FLASH_PADRAO)),
                callback_progresso=_emitir_progresso_prefill,
                paginas_slot=paginas_gpu,
                num_accepted_prev=estado.num_accepted_prev,
                h_alvo_anterior=estado.h_alvo_ultimo if reaproveitados > 0 else None,
                pos_checkpoint=pos_ckpt_alvo,
                callback_checkpoint=_capturar_checkpoint_prefixo if pos_ckpt_alvo is not None else None,
                inputs_embeds=inputs_embeds_mm,
                inputs_embeds_offset=inputs_embeds_offset_mm,
                posicoes_mrope_3d=trab.pos_mrope_3d,
                mrope_section=cfg_mrope.mrope_section if cfg_mrope is not None else (11, 11, 10),
                mrope_interleaved=cfg_mrope.mrope_interleaved if cfg_mrope is not None else True,
            )
            if posicoes_ckpt_extra:
                kw_prefill["posicoes_checkpoint_extra"] = posicoes_ckpt_extra
                kw_prefill["callback_checkpoint_extra"] = _capturar_checkpoint_multi
            if getattr(self, "_raw_key_cauda_por_slot", False) and (pos_ckpt_alvo is not None or posicoes_ckpt_extra):
                kw_prefill["callback_checkpoint_draft"] = _atualizar_checkpoint_draft_raw_cauda
            if getattr(trab, "digest_midia", b"") or getattr(trab, "faixas_midias", ()):
                kw_prefill["digest_midia"] = getattr(trab, "digest_midia", b"")
                kw_prefill["faixas_midias"] = getattr(trab, "faixas_midias", ())

            # Garante que `replayssm.ckpt[s]` em HBM3 esteja comitado (0-ULP) antes de prefill incremental!
            if reaproveitados > 0:
                self._garantir_gdn_comitado_slots([estado.slot_id])

            dflash2_taps_prefill: Any = None
            dflash2_pos_jan_ini = 0
            dflash2_pos_kv_ini = 0
            dflash2_pos_base_novo = 0
            self._reiniciar_histerese_dflash2_slot(estado)
            lote_prev_df = int(getattr(self, "_lote_previsto_prefill", 0))
            max_b_df_pre = int(getattr(self, "_dflash2_max_b", DFLASH2_MAX_B_FLASH_PADRAO))
            if getattr(self, "_usar_dflash2", False) and getattr(self, "_dflash2_motor", None) is not None:
                if lote_prev_df > max_b_df_pre:
                    # Lote acima de `FLASH_DFLASH2_MAX_B` (ex.: B=4..8) cairá no MTP3 no 1º passo:
                    # evita alocação de taps e 17 kernels DFlash2/prompt desperdiçados durante o prefill!
                    estado.dflash2_valido = False
                    estado.dflash2_pos_sinc = 0
                    estado.dflash2_pos_base = 0
                    estado.dflash2_taps_pend_n = 0
                else:
                    motor_df = self._dflash2_motor
                    janela_df = int(motor_df.janela_swa)
                    novos_df = n_entrada - reaproveitados
                    valido_antes_df = False
                    pend_df = int(getattr(estado, "dflash2_taps_pend_n", 0))
                    pos_sinc_df = int(getattr(estado, "dflash2_pos_sinc", 0))
                    pos_base_df = int(getattr(estado, "dflash2_pos_base", 0))
                    min_novos_reativar = int(
                        getattr(self, "_dflash2_min_novos_reativar", DFLASH2_MIN_NOVOS_REATIVAR_PADRAO)
                    )
                    if reaproveitados == 0 or novos_df >= janela_df:
                        # 1) Prefill frio ou turno longo (>= W=2048): preenche 100% da janela circular com base 0.
                        estado.dflash2_taps_pend_n = 0
                        estado.dflash2_pos_base = 0
                        motor_df.reiniciar_vaga(estado.slot_id, zerar_memoria=False)
                        dflash2_pos_base_novo = 0
                        valido_antes_df = True
                    elif (
                        estado.dflash2_valido
                        and 0 <= pos_base_df <= reaproveitados
                        and (pos_sinc_df + pend_df) == reaproveitados
                    ):
                        # 2) Acerto exato de prefixo: continua anel existente (flush de taps pendentes se houver).
                        valido_antes_df = (
                            self._dflash2_flush_taps_pendentes_slot(estado) if pend_df > 0 else True
                        )
                        dflash2_pos_base_novo = pos_base_df
                    elif (
                        estado.dflash2_valido
                        and 0 <= pos_base_df <= reaproveitados
                        and pos_sinc_df < reaproveitados < (pos_sinc_df + pend_df)
                    ):
                        # 3a) Rewind dentro da fila de taps pendentes MTP3: flush parcial até `reaproveitados`.
                        k_flush = reaproveitados - pos_sinc_df
                        valido_antes_df = self._dflash2_flush_taps_pendentes_slot(estado, max_tokens=k_flush)
                        dflash2_pos_base_novo = pos_base_df
                        if valido_antes_df:
                            self._total_rewinds_dflash2 = int(getattr(self, "_total_rewinds_dflash2", 0)) + 1
                    elif (
                        estado.dflash2_valido
                        and 0 <= pos_base_df <= reaproveitados <= pos_sinc_df
                        and max(pos_base_df, n_entrada - janela_df) >= max(pos_base_df, pos_sinc_df - janela_df)
                    ):
                        # 3b) Rewind exato no anel circular SWA-2048 (ex.: remoção de `<think>` entre turnos):
                        #     todos os slots lidos em `[max(base, n_entrada-W) .. reaproveitados)` seguem 100% intactos!
                        estado.dflash2_taps_pend_n = 0
                        estado.dflash2_pos_sinc = reaproveitados
                        dflash2_pos_base_novo = pos_base_df
                        if hasattr(motor_df, "_tamanhos_logicos") and 0 <= estado.slot_id < len(
                            motor_df._tamanhos_logicos
                        ):
                            motor_df._tamanhos_logicos[estado.slot_id] = reaproveitados - pos_base_df
                        valido_antes_df = True
                        self._total_rewinds_dflash2 = int(getattr(self, "_total_rewinds_dflash2", 0)) + 1
                    elif min_novos_reativar > 0 and novos_df >= min_novos_reativar:
                        # 4) Reativação limpa em turno curto (`novos >= 64`): reinicia anel com `pos_base = reaproveitados`
                        #    (`pos_inicial=0`), lendo estritamente os `novos` tokens frescos sem slots antigos/sujos!
                        estado.dflash2_taps_pend_n = 0
                        estado.dflash2_pos_base = reaproveitados
                        motor_df.reiniciar_vaga(estado.slot_id, zerar_memoria=False)
                        dflash2_pos_base_novo = reaproveitados
                        valido_antes_df = True
                        self._total_reativacoes_curtas_dflash2 = (
                            int(getattr(self, "_total_reativacoes_curtas_dflash2", 0)) + 1
                        )
                    else:
                        estado.dflash2_valido = False
                        estado.dflash2_pos_sinc = 0
                        estado.dflash2_pos_base = 0
                        estado.dflash2_taps_pend_n = 0
                    if valido_antes_df:
                        dflash2_pos_jan_ini = max(reaproveitados, n_entrada - janela_df)
                        dflash2_pos_kv_ini = dflash2_pos_jan_ini - dflash2_pos_base_novo
                        n_cap_df = n_entrada - dflash2_pos_jan_ini
                        if n_cap_df > 0:
                            inf_df = getattr(self.torch, "inference_mode", None)
                            ctx_df = inf_df(False) if callable(inf_df) else contextlib.nullcontext()
                            with ctx_df:
                                dflash2_taps_prefill = self.torch.empty(
                                    (n_cap_df, int(motor_df.dim_ctx)),
                                    dtype=self.torch.bfloat16,
                                    device=motor_df.dispositivo,
                                )
                            mapa_df = dict(self._dflash2_mapa_camadas)
                            buf_df_ref = dflash2_taps_prefill
                            jan_ini_ref = dflash2_pos_jan_ini

                            def _capturar_tap_dflash2_prefill(
                                camada_tap: int, x_slice_hc: Any, pos0_ef: int, pos1_ef: int
                            ) -> None:
                                idx_t = mapa_df.get(int(camada_tap))
                                if idx_t is None or pos1_ef <= pos0_ef:
                                    return
                                dst_ini = pos0_ef - jan_ini_ref
                                dst_fim = pos1_ef - jan_ini_ref
                                motor_df.extrair_tap_hc_mean(
                                    x_slice_hc.contiguous(),
                                    buf_df_ref[dst_ini:dst_fim],
                                    idx_t,
                                    hc_ramos=HC_RAMOS,
                                )

                            kw_prefill["capturar_taps_dflash2"] = _capturar_tap_dflash2_prefill
                            kw_prefill["camadas_taps_dflash2"] = self._dflash2_camadas
                            kw_prefill["janela_taps_dflash2"] = janela_df
            # Compatibilidade com testes que sobrescrevem `executar_prefill_matricial` no módulo sem sobrescrever `preparar_prefill_matricial`.
            if (
                executar_prefill_matricial is not _EXECUTAR_PREFILL_MATRICIAL_ORIGINAL
                and preparar_prefill_matricial is _PREPARAR_PREFILL_MATRICIAL_ORIGINAL
            ):
                res_pre = executar_prefill_matricial(self.torch, **kw_prefill)
                if dflash2_taps_prefill is not None:
                    res_pre["_dflash2_taps_prefill"] = dflash2_taps_prefill
                    res_pre["_dflash2_pos_jan_ini"] = dflash2_pos_jan_ini
                    res_pre["_dflash2_pos_kv_ini"] = dflash2_pos_kv_ini
                    res_pre["_dflash2_pos_base"] = dflash2_pos_base_novo
                finalizado, entrou_decode = self._concluir_admissao_trabalho(
                    trab,
                    estado,
                    reaproveitados,
                    res_pre,
                    ckpt_salvo_no_prefill=ckpt_salvo_flag[0],
                )
                sucesso_handoff = entrou_decode
                return None, entrou_decode

            ctx_prefill = preparar_prefill_matricial(self.torch, **kw_prefill)
            prefill_obj = _PrefillEmCursoMI300(
                trab=trab,
                estado=estado,
                reaproveitados=reaproveitados,
                ctx_prefill=ctx_prefill,
                pos_ckpt_alvo=pos_ckpt_alvo,
                ckpt_salvo_flag=ckpt_salvo_flag,
                ckpt_extra_salvo_flag=ckpt_extra_salvo_flag,
                dflash2_taps_prefill=dflash2_taps_prefill,
                dflash2_pos_jan_ini=dflash2_pos_jan_ini,
                dflash2_pos_kv_ini=dflash2_pos_kv_ini,
                dflash2_pos_base_novo=dflash2_pos_base_novo,
                chunk_tamanho_ocioso=chunk_prefill_eff,
                modo_preemptivo=False,
                rastreio_puro=rastreio_puro,
                prefill_puro_ativo=rastreio_puro.ativo,
                pos_prefill_puro_atual=rastreio_puro.pos_atual,
            )
            sucesso_handoff = True
            return prefill_obj, False
        except Exception as exc:
            log_fn = getattr(self, "_log", None)
            if callable(log_fn):
                log_fn(
                    f"[motor] Erro ao iniciar prefill req={trab.id_req}: {type(exc).__name__}: {exc}\n"
                    f"{traceback.format_exc().rstrip()}"
                )
            # A17: falha durante prefill pode ter mutado parcialmente o slot; zera sem salvar em RAM antes de liberar.
            try:
                self._resetar_estado_slot(estado, salvar_em_ram=False)
            except Exception:
                pass
            estado.ultimo_acesso = time.monotonic()
            estado.ocupado = False
            trab.estado = None
            if not finalizado:
                trab.fila_saida.put({"tipo": "erro", "mensagem": f"{type(exc).__name__}: {exc}"})
                trab.fila_saida.put(None)
            return None, False
        finally:
            if not sucesso_handoff and (estado.ocupado and trab.estado is estado):
                estado.ultimo_acesso = time.monotonic()
                estado.ocupado = False
                trab.estado = None

    def _executar_um_chunk_prefill_trabalho(self, prefill: _PrefillEmCursoMI300) -> bool:
        """Executa exatamente 1 chunk adaptativo (`16.384` ocioso ou `FLASH_CHUNK_PREFILL_PREEMPTIVO` com ativos).

        @param prefill Contexto `_PrefillEmCursoMI300` retornado por `_iniciar_prefill_trabalho`.
        @return `True` se ainda restam chunks; `False` se o último chunk acabou de concluir.
        @llmdoc Ajusta `ctx.chunk_tamanho` dinamicamente por chunk: usa `chunk_tamanho_ocioso` (`16384`) quando
                `prefill.modo_preemptivo` é `False` (0% regressão de TTFT ocioso) e limita ao menor entre
                `chunk_tamanho_ocioso` e `self._flash_chunk_prefill_preemptivo` (padrão `4096`) quando `ativos`
                está não vazio. Esse particionamento adaptativo (`4096` com decode concorrente vs `16384` ocioso)
                é uma troca intencional de justiça de latência sob carga (tolerância associativa `D-R28-4`);
                determinismo bit-a-bit sob carga variável pode ser forçado fixando
                `FLASH_CHUNK_PREFILL_PREEMPTIVO=16384`. Rastreia `pos_prefill_puro` e a grade determinística
                (`c16384`, `c4096` ou `c4096_c16384`) por chunk via `_avancar_modo_grade_prefill_puro`,
                garantindo 0-ULP na deduplicação KV do Tier 2 RAM com chunks adaptativos e fronteiras precoces.
        """
        self._materializar_estado_b1_se_pendente()
        ctx = prefill.ctx_prefill
        chunk_ocioso = int(
            getattr(prefill, "chunk_tamanho_ocioso", 0)
            or getattr(self, "_flash_chunk_prefill", CHUNK_PREFILL_FLASH_PADRAO)
        )
        if hasattr(ctx, "chunk_tamanho"):
            if bool(getattr(prefill, "modo_preemptivo", False)):
                chunk_preemp = int(
                    getattr(
                        self,
                        "_flash_chunk_prefill_preemptivo",
                        CHUNK_PREFILL_PREEMPTIVO_FLASH_PADRAO,
                    )
                )
                ctx.chunk_tamanho = max(CHUNK_GDN_WY, min(chunk_ocioso, chunk_preemp))
            else:
                ctx.chunk_tamanho = chunk_ocioso

        rastreio = getattr(prefill, "rastreio_puro", None)
        pos0_ch = int(getattr(ctx, "pos_atual", 0))
        tot_ch = int(getattr(ctx, "total_prompt", 0))
        executa_chunk = not bool(getattr(ctx, "concluido", False)) and pos0_ch < tot_ch
        if rastreio is not None and executa_chunk and hasattr(ctx, "chunk_tamanho"):
            pos1_prev = min(tot_ch, pos0_ch + int(ctx.chunk_tamanho))
            ckpt_alvo_ctx = getattr(ctx, "ckpt_alvo", None)
            if ckpt_alvo_ctx is not None and pos0_ch < int(ckpt_alvo_ctx) < pos1_prev:
                pos1_prev = int(ckpt_alvo_ctx)
            for p_ext in getattr(ctx, "posicoes_ckpt_extra", ()) or ():
                if pos0_ch < int(p_ext) < pos1_prev:
                    pos1_prev = int(p_ext)
                    break
            avanca_prev, modo_prev = (
                _avancar_modo_grade_prefill_puro(rastreio.modo_grade, pos0_ch, pos1_prev)
                if (rastreio.ativo and pos0_ch == rastreio.pos_atual)
                else (False, rastreio.modo_grade)
            )
            rastreio.pos1_previsto = pos1_prev
            rastreio.pos_se_pos1 = pos1_prev if avanca_prev else rastreio.pos_atual
            rastreio.modo_grade_se_pos1 = modo_prev if avanca_prev else rastreio.modo_grade

        tem_mais = executar_um_chunk_prefill_matricial(ctx)

        if rastreio is not None and executa_chunk:
            pos1_real = int(getattr(ctx, "pos_atual", pos0_ch))
            avanca_real, modo_real = (
                _avancar_modo_grade_prefill_puro(rastreio.modo_grade, pos0_ch, pos1_real)
                if (rastreio.ativo and pos0_ch == rastreio.pos_atual)
                else (False, rastreio.modo_grade)
            )
            if avanca_real:
                rastreio.pos_atual = pos1_real
                rastreio.modo_grade = modo_real
            else:
                rastreio.ativo = False
            rastreio.pos1_previsto = -1
            rastreio.pos_se_pos1 = rastreio.pos_atual
            rastreio.modo_grade_se_pos1 = rastreio.modo_grade
            prefill.pos_prefill_puro_atual = rastreio.pos_atual
            prefill.prefill_puro_ativo = rastreio.ativo
        return tem_mais

    def _finalizar_prefill_trabalho(self, prefill: _PrefillEmCursoMI300) -> dict[str, Any]:
        """Executa cabeça final + draft MTP (`d1/d2/d3`) de um prefill cujos chunks já terminaram.

        @param prefill Contexto `_PrefillEmCursoMI300` após `_executar_um_chunk_prefill_trabalho` retornar `False`.
        @return Dicionário de resultados do prefill matricial.
        @llmdoc Delega integralmente a `finalizar_prefill_matricial(prefill.ctx_prefill)` e propaga
                `_pos_prefill_puro_rastreado` quando o rastreio por chunk estiver presente.
        """
        self._materializar_estado_b1_se_pendente()
        res = finalizar_prefill_matricial(prefill.ctx_prefill)
        rastreio = getattr(prefill, "rastreio_puro", None)
        if rastreio is not None:
            res["_pos_prefill_puro_rastreado"] = int(rastreio.pos_atual)
            res["_tag_prefill_puro_rastreado"] = (
                _tag_por_modo_grade_prefill_flash(rastreio.modo_grade) if rastreio.pos_atual > 0 else ""
            )
        if getattr(prefill, "dflash2_taps_prefill", None) is not None:
            res["_dflash2_taps_prefill"] = prefill.dflash2_taps_prefill
            res["_dflash2_pos_jan_ini"] = int(getattr(prefill, "dflash2_pos_jan_ini", 0))
            res["_dflash2_pos_kv_ini"] = int(getattr(prefill, "dflash2_pos_kv_ini", prefill.dflash2_pos_jan_ini))
            res["_dflash2_pos_base"] = int(getattr(prefill, "dflash2_pos_base_novo", 0))
            prefill.dflash2_taps_prefill = None
        return res

    def _concluir_admissao_trabalho(
        self,
        trab: _TrabalhoDecodificacao,
        estado: EstadoSlotMI300,
        reaproveitados: int,
        res_pre: dict[str, Any],
        *,
        ckpt_salvo_no_prefill: bool,
    ) -> tuple[bool, bool]:
        """Conclui a admissão pós-prefill: atualiza estado, salva checkpoint final se necessário e emite 1º token.

        @param trab Trabalho cujo prefill concluiu.
        @param estado Slot ocupado por `trab`.
        @param reaproveitados Tokens reaproveitados do cache de prefixo.
        @param res_pre Saída de `finalizar_prefill_matricial` ou `executar_prefill_matricial`.
        @param ckpt_salvo_no_prefill Indica se `ckpt_prompt` pré-sufixo já foi gravado durante o prefill.
        @return Tupla `(finalizado, entrou_decode)`.
        @llmdoc Emite `fase=lendo 1.0` e `fase=gerando`, inicializa `_DecodificadorIncremental` e finaliza
                imediatamente caso `max_tokens <= 0` ou o 1º token já encerre o trabalho.
        """
        n_entrada = len(trab.prompt_ids)
        self.torch.cuda.synchronize()
        estado.tokens_em_cache = (
            list(trab.prompt_ids)
            if isinstance(trab.prompt_ids, list)
            else [int(x) for x in trab.prompt_ids]
        )
        estado.gdn_write_pos = 0
        estado.num_accepted_prev = 1
        self._zerar_gdn_replay_slots([estado.slot_id])
        estado.h_alvo_ultimo = res_pre["h_alvo_ultimo"]
        estado.digest_midia = trab.digest_midia
        estado.mrope_delta = trab.mrope_delta
        estado.draft_pos_sinc = n_entrada
        self._reiniciar_histerese_dflash2_slot(estado)
        taps_df_pre = res_pre.pop("_dflash2_taps_prefill", None)
        pos_jan_pop = int(res_pre.pop("_dflash2_pos_jan_ini", 0))
        pos_kv_pop = int(res_pre.pop("_dflash2_pos_kv_ini", pos_jan_pop))
        pos_base_pop = int(res_pre.pop("_dflash2_pos_base", getattr(estado, "dflash2_pos_base", 0)))
        if taps_df_pre is not None and getattr(self, "_dflash2_motor", None) is not None:
            self._dflash2_motor.atualizar_contexto_prefill(
                taps_df_pre,
                slot_id=estado.slot_id,
                pos_inicial=pos_kv_pop,
            )
            estado.dflash2_valido = True
            estado.dflash2_pos_sinc = n_entrada
            estado.dflash2_pos_base = pos_base_pop
        elif getattr(self, "_usar_dflash2", False):
            estado.dflash2_valido = False
            estado.dflash2_pos_sinc = 0
            estado.dflash2_pos_base = 0
        pos_puro_rastreado = res_pre.pop("_pos_prefill_puro_rastreado", None)
        tag_puro_rastreado = res_pre.pop("_tag_prefill_puro_rastreado", None)
        chunk_prefill_eff = int(getattr(self, "_flash_chunk_prefill", CHUNK_PREFILL_FLASH_PADRAO))
        faixas_trab = getattr(trab, "faixas_midias", ())
        if pos_puro_rastreado is not None:
            estado.pos_prefill_puro = min(n_entrada, max(0, int(pos_puro_rastreado)))
            estado.tag_prefill_puro = str(tag_puro_rastreado or "") if estado.pos_prefill_puro > 0 else ""
        elif (
            not faixas_trab
            and not trab.digest_midia
            and chunk_prefill_eff == CHUNK_PREFILL_FLASH_PADRAO
            and (
                reaproveitados == 0
                or (
                    reaproveitados % CHUNK_PREFILL_FLASH_PADRAO == 0
                    and int(getattr(estado, "pos_prefill_puro", 0)) >= reaproveitados
                    and str(getattr(estado, "tag_prefill_puro", "") or "")
                    in ("", TAG_CAMINHO_DEDUP_PREFILL_FLASH, TAG_CAMINHO_DEDUP_PREFILL_FLASH_C4096_C16384)
                )
            )
        ):
            # A3: no fallback monolítico sem rastreio por chunk, se o prefill frio >16k incluiu fronteiras
            # precoces (`4096/8192/12288`), o 1º bloco de 16k foi fatiado em 4x4096 -> tag `c4096_c16384`.
            estado.pos_prefill_puro = (n_entrada // CHUNK_PREFILL_FLASH_PADRAO) * CHUNK_PREFILL_FLASH_PADRAO
            if estado.pos_prefill_puro <= 0:
                estado.tag_prefill_puro = ""
            elif reaproveitados == 0 and self._ckpt_cedo_prefill_frio_ativo() and self._limite_ckpts_multi_flash() > 0:
                estado.tag_prefill_puro = TAG_CAMINHO_DEDUP_PREFILL_FLASH_C4096_C16384
            elif reaproveitados > 0 and str(getattr(estado, "tag_prefill_puro", "") or ""):
                estado.tag_prefill_puro = str(estado.tag_prefill_puro)
            else:
                estado.tag_prefill_puro = TAG_CAMINHO_DEDUP_PREFILL_FLASH
        else:
            estado.pos_prefill_puro = min(n_entrada, int(getattr(estado, "pos_prefill_puro", 0)))
            if estado.pos_prefill_puro <= 0:
                estado.tag_prefill_puro = ""
        if not getattr(estado, "uid_geracao_cow", ""):
            estado.uid_geracao_cow = self._novo_uid_geracao_cow()
            estado.pos_cow_compartilhado = n_entrada

        # Só grava fallback de `ckpt_prompt` em `n_entrada` se NÃO houver já um `ckpt_prompt` pré-`<think>` válido
        # cobrindo prefixo de `trab.prompt_ids` (preserva o checkpoint limpo quando uma imagem tardia bloqueia corte).
        ckpt_existente_valido = False
        if estado.ckpt_prompt_tokens and estado.ckpt_prompt_estados is not None and estado.ckpt_prompt_h_alvo is not None:
            n_ck = len(estado.ckpt_prompt_tokens)
            if (
                CACHE_RAM_MIN_TOKENS <= n_ck < n_entrada
                and trab.prompt_ids[:n_ck] == estado.ckpt_prompt_tokens
                and digest_midias_ate(faixas_trab, n_ck, trab.digest_midia) == estado.ckpt_prompt_digest_midia
            ):
                ckpt_existente_valido = True
        if (
            not ckpt_salvo_no_prefill
            and not ckpt_existente_valido
            and not trab.resetar_sempre
            and n_entrada >= CACHE_RAM_MIN_TOKENS
            and self._estados_slot_gpu
        ):
            self._capturar_checkpoint_prefixo_slot(
                estado,
                trab,
                n_entrada,
                res_pre["h_alvo_ultimo"],
                pos_prefill_puro=estado.pos_prefill_puro,
                tag_prefill_puro=estado.tag_prefill_puro,
            )
        self._total_tokens_reaproveitados = getattr(self, "_total_tokens_reaproveitados", 0) + reaproveitados
        self._lookup_adicionar(
            estado,
            trab.prompt_ids[reaproveitados:],
            id_origem=trab.conversa_uid or None,
            registrar_compartilhado=True,
        )
        # Inicializa a janela de sobreposição do buffer de decode com a cauda do prompt para n-grams de fronteira.
        cauda_prompt = trab.prompt_ids[-(LOOKUP_MAX_NGRAM - 1) :] if LOOKUP_MAX_NGRAM > 1 else []
        trab.buf_lookup_compartilhado = [int(tk) for tk in cauda_prompt]
        trab.sobreposicao_lookup_comp = len(trab.buf_lookup_compartilhado)

        if trab.temperatura <= 0.0 or trab.top_p <= 0.0:
            tok_atual = res_pre["greedy_token"]
        else:
            tk_pre = int(getattr(trab, "top_k", 0))
            mp_pre = float(getattr(trab, "min_p", 0.0))
            if tk_pre > 0 or mp_pre > 0.0:
                tok_atual = self._amostrar_logits(
                    res_pre["logits_ultimo"][0], trab.temperatura, trab.top_p, top_k=tk_pre, min_p=mp_pre
                )
            else:
                tok_atual = self._amostrar_logits(res_pre["logits_ultimo"][0], trab.temperatura, trab.top_p)
        drafts = self._selecionar_drafts_com_lookup(estado, tok_atual, list(res_pre["draft_tokens"]))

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
        trab.pos_atual = n_entrada
        trab.tok_atual = tok_atual
        trab.drafts = drafts
        self._inicializar_presenca_slot_gpu_flash(
            estado.slot_id,
            tok_atual,
            presence_penalty=float(getattr(trab, "presence_penalty", 0.0)),
        )

        if trab.max_tokens <= 0:
            trab.motivo_fim = "max_tokens"
            self._finalizar_trabalho(trab)
            return True, False

        parou = self._consumir_lote_tokens_trabalho(trab, [tok_atual])
        if parou or len(trab.gerados) >= trab.max_tokens or trab.pos_atual + T_PASSO_MTP > self.contexto_max:
            if not parou:
                trab.motivo_fim = "max_tokens"
            self._finalizar_trabalho(trab)
            return True, False
        return False, True

    def _abortar_prefill_em_curso(self, prefill: _PrefillEmCursoMI300) -> None:
        """Cancela limpo um prefill em andamento entre chunks, preservando prefixo intacto quando seguro.

        @param prefill Contexto `_PrefillEmCursoMI300` cujo trabalho foi cancelado pelo cliente.
        @return None
        @llmdoc Descarta tensores temporários do prefill, sincroniza a stream GPU antes de liberar páginas e
                decide com segurança se o prefixo reaproveitado pode ser preservado no slot (A3):
                - Quando `reaproveitados > 0`, nenhum chunk com `gravar_pools=True` executou ainda
                  (`not ckpt_salvo_flag[0]` e prefill não concluído) e `estado` mantém o prefixo coerente
                  (`len(tokens_em_cache) == reaproveitados`, `h_alvo_ultimo is not None` e páginas suficientes),
                  os pools GPU GDN/PLE e as páginas KV (target + draft) de `[0, reaproveitados)` permaneceram
                  100% intactos (o prefill só grava KV target em `[reaproveitados, pos_atual)` e não altera
                  KV draft nem pools GDN/PLE antes de `pos_ckpt_alvo` ou do último chunk). Nesse caso, devolve
                  apenas as páginas excedentes alocadas para o sufixo descartado via `encolher_paginas_slot` e
                  preserva o slot válido na HBM3 (evitando refazer prefill de 100k tokens no turno seguinte).
                - Quando `reaproveitados == 0` (sem prefixo prévio) ou após `gravar_pools=True` já ter
                  sobrescrito in-place os pools GDN/PLE da GPU e `ckpt_prompt_estados` (sem que o KV draft
                  tenha sido populado por `finalizar_prefill_matricial`), o reset limpo com `salvar_em_ram=False`
                  é obrigatório para nunca expor nem salvar KV/GDN/PLE parcial ou inconsistente.
        """
        ctx = getattr(prefill, "ctx_prefill", None)
        ckpt_gravado = bool(getattr(prefill, "ckpt_salvo_flag", None) and prefill.ckpt_salvo_flag[0])
        ckpt_extra_gravado = bool(getattr(prefill, "ckpt_extra_salvo_flag", None) and prefill.ckpt_extra_salvo_flag[0])
        pos_ctx = int(getattr(ctx, "pos_atual", 0) or 0)
        tot_ctx = int(getattr(ctx, "total_prompt", 0) or 0)
        ultimo_gravado = bool(getattr(ctx, "concluido", False)) or (tot_ctx > 0 and pos_ctx >= tot_ctx)
        reap = int(getattr(prefill, "reaproveitados", 0) or 0)

        self._limpar_contexto_prefill(prefill)
        st = prefill.estado
        trab = prefill.trab
        try:
            if st is not None and not getattr(self, "_fechado", False):
                n_pags_prefixo = (reap + PAGINA_QSA - 1) // PAGINA_QSA if reap > 0 else 0
                prefixo_intacto = (
                    reap > 0
                    and not ckpt_gravado
                    and not ckpt_extra_gravado
                    and not ultimo_gravado
                    and len(st.tokens_em_cache) == reap
                    and st.h_alvo_ultimo is not None
                    and len(st.paginas) >= n_pags_prefixo
                )
                if prefixo_intacto:
                    torch_mod = getattr(self, "torch", None)
                    cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
                    if cuda_mod is not None and hasattr(cuda_mod, "synchronize"):
                        cuda_mod.synchronize()
                    aloc = getattr(self, "_alocador_qsa", None)
                    if aloc is not None:
                        aloc.encolher_paginas_slot(st, n_pags_prefixo)
                    if len(st.ckpt_prompt_tokens) > reap:
                        st.ckpt_prompt_tokens = []
                        st.ckpt_prompt_h_alvo = None
                        st.ckpt_prompt_digest_midia = b""
                        st.ckpt_prompt_mrope_delta = 0
                else:
                    self._resetar_estado_slot(st, salvar_em_ram=False)
        except Exception as exc_ab:
            log_fn = getattr(self, "_log", None)
            if log_fn is not None:
                log_fn(
                    f"[motor] Aviso ao abortar prefill em curso req={trab.id_req}: "
                    f"{type(exc_ab).__name__}: {exc_ab}"
                )
            if st is not None and not getattr(self, "_fechado", False):
                try:
                    self._resetar_estado_slot(st, salvar_em_ram=False)
                except Exception:
                    pass
        finally:
            if st is not None:
                st.ultimo_acesso = time.monotonic()
                st.ocupado = False
            trab.estado = None
            trab.tok_atual = -1
            trab._encerrado = True
            trab.fila_saida.put(None)

    def _admitir_e_prefillar(self, trab: _TrabalhoDecodificacao) -> bool:
        """Aloca slot livre, executa o prefill matricial paginado completo e emite os eventos iniciais do trabalho.

        @param trab Trabalho pendente pronto para entrar na GPU.
        @return True se o trabalho deve entrar no laço de decode ativo; False se já terminou, cancelou ou falhou.
        @llmdoc Usado quando `ativos` está vazio (zero overhead de preempção) e checa cancelamento entre chunks.
                Em caso de exceção no prefill (A17), reseta o slot com `salvar_em_ram=False` e libera a vaga.
        """
        prefill, entrou_imed = self._iniciar_prefill_trabalho(trab)
        if prefill is None:
            return entrou_imed
        finalizado = False
        try:
            while True:
                if trab.cancelado.is_set():
                    self._abortar_prefill_em_curso(prefill)
                    return False
                if not self._executar_um_chunk_prefill_trabalho(prefill):
                    break
            res_pre = self._finalizar_prefill_trabalho(prefill)
            finalizado, entrou_decode = self._concluir_admissao_trabalho(
                trab,
                prefill.estado,
                prefill.reaproveitados,
                res_pre,
                ckpt_salvo_no_prefill=prefill.ckpt_salvo_flag[0],
            )
            return entrou_decode
        except Exception as exc:
            self._limpar_contexto_prefill(prefill)
            if not finalizado:
                self._falhar_trabalho(trab, f"{type(exc).__name__}: {exc}", resetar_slot=True)
            else:
                st = prefill.estado
                if st is not None and st.ocupado and trab.estado is st:
                    st.ultimo_acesso = time.monotonic()
                    st.ocupado = False
                    trab.estado = None
            return False

    def _finalizar_trabalho(self, trab: _TrabalhoDecodificacao) -> None:
        """Emite eventual cauda de texto, confere o latch GPU, envia evento `fim` e libera o slot.

        @param trab Trabalho concluído.
        @return None
        @llmdoc Preserva o cache do slot liberado para reaproveitamento LRU em requisições futuras.
        """
        st = trab.estado
        try:
            self._acumular_lookup_compartilhado_trabalho(trab, [], forcar_flush=True)
            if st is not None:
                self._materializar_estado_b1_se_pendente(st)
                self._garantir_gdn_comitado_slots([st.slot_id])
                if bool(getattr(st, "dflash2_valido", False)) and int(getattr(st, "dflash2_taps_pend_n", 0)) > 0:
                    self._dflash2_flush_taps_pendentes_slot(st)
            if trab.decod is not None and trab.motivo_fim != "parada":
                resto = trab.decod.finalizar()
                toks_pend = int(getattr(trab.decod, "_tokens_pendentes_emissao", 0))
                if hasattr(trab.decod, "_tokens_pendentes_emissao"):
                    trab.decod._tokens_pendentes_emissao = 0
                if resto or toks_pend > 0:
                    trab.fila_saida.put({"tipo": "texto", "delta": resto, "tokens": toks_pend})

            t_fim = time.monotonic()
            backend_atual = getattr(self, "backend", None)
            latch = backend_atual.latch_erro(caller_concluiu=True) if backend_atual is not None else {"armado": False}
            if latch.get("armado"):
                raise RuntimeError(f"Latch GPU armado no megakernel MI300X: {latch}")

            n_entrada = len(trab.prompt_ids)
            novos_prompt = n_entrada - trab.reaproveitados
            ttft_s = max(trab.t_primeiro - trab.t_inicio, 1e-6)
            decode_s = max(t_fim - trab.t_primeiro, 1e-6)
            duracao_s = max(t_fim - trab.t_inicio, 1e-6)
            decode_tok_s = (trab.tokens_mtp / decode_s) if trab.tokens_mtp > 0 else (len(trab.gerados) / ttft_s)
            prefill_tok_s = novos_prompt / ttft_s if novos_prompt > 0 else 0.0
            media_mtp = round(trab.tokens_mtp / trab.passos_mtp, 3) if trab.passos_mtp > 0 else 0.0
            lote_medio = round(trab.soma_lote_exec / trab.passos_mtp, 2) if trab.passos_mtp > 0 else 1.0

            trab.fila_saida.put(
                {
                    "tipo": "fim",
                    "motivo": trab.motivo_fim,
                    "tokens_entrada": n_entrada,
                    "tokens_saida": len(trab.gerados),
                    "tokens_saida_ids": list(trab.gerados),
                    "latch": latch,
                    "cache_radix": self._metricas_cache_radix(),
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
                        "lote_medio": lote_medio,
                        "slot": st.slot_id if st is not None else -1,
                    },
                }
            )
        except Exception as exc:
            trab.fila_saida.put({"tipo": "erro", "mensagem": f"{type(exc).__name__}: {exc}"})
            if st is not None:
                try:
                    self._resetar_estado_slot(st, salvar_em_ram=False)
                except Exception:
                    st.tokens_em_cache = []
                    st.ckpt_prompt_tokens = []
                    st.ckpts_prefixo.clear()
                    st.h_alvo_ultimo = None
                    st.ckpt_prompt_h_alvo = None
                    st.geracao += 1
        finally:
            if st is not None:
                st.ultimo_acesso = time.monotonic()
                st.ocupado = False
                trab.estado = None
            trab._encerrado = True
            trab.fila_saida.put(None)

    def _estimar_novos_tokens_coalescencia(self, p_cand: _TrabalhoDecodificacao) -> int:
        """Estima a quantidade líquida de novos tokens de prefill de `p_cand` sem tocar GPU nem mutar slots.

        @param p_cand Trabalho pendente candidato à coalescência de admissão antes do 1º passo de decode.
        @return Inteiro `>= 0` com o total estimado de tokens novos após descontar hits HBM3 ou Fork H2H.
        @llmdoc Consulta apenas em CPU os slots livres/ocupados (`tokens_em_cache`, `ckpt_prompt_tokens` e
                `ckpts_prefixo`) usando `_prefixo_igual_rapido` (fast-reject em 3 pontos). Permite coalescer
                lotes `4×128k` via Fork H2H CoW com sufixo curto (`<= LIMIAR_PREFILL_CURTO_COALESCENCIA`),
                mantendo intacta a proteção A6 contra prefills longos frios (`> 2048` tokens novos).
        """
        prompt_ids = p_cand.prompt_ids
        n_prompt = len(prompt_ids)
        if n_prompt <= LIMIAR_PREFILL_CURTO_COALESCENCIA or bool(getattr(p_cand, "resetar_sempre", False)):
            return n_prompt
        slots = getattr(self, "_slots", ())
        if not slots:
            return n_prompt
        livres_n = sum(1 for st in slots if not st.ocupado)
        if livres_n <= 0:
            return n_prompt

        faixas_midias = getattr(p_cand, "faixas_midias", ())
        digest_midia = getattr(p_cand, "digest_midia", b"")
        cache_dig: dict[int, bytes | None] = {}

        def _dig(pos: int) -> bytes | None:
            if pos not in cache_dig:
                cache_dig[pos] = digest_midias_ate(faixas_midias, pos, digest_midia)
            return cache_dig[pos]

        melhor_pref = 0
        for st in slots:
            draft_sinc = int(getattr(st, "draft_pos_sinc", 0))
            if not st.ocupado:
                cache = st.tokens_em_cache
                n_cache = len(cache)
                if (
                    melhor_pref < n_cache < n_prompt
                    and st.h_alvo_ultimo is not None
                ):
                    dig_c = _dig(n_cache)
                    if (
                        dig_c is not None
                        and st.digest_midia == dig_c
                        and _prefixo_igual_rapido(prompt_ids, cache, n_cache)
                    ):
                        melhor_pref = n_cache

                ckpt_toks = st.ckpt_prompt_tokens
                n_cp = len(ckpt_toks)
                if (
                    melhor_pref < n_cp < n_prompt
                    and st.ckpt_prompt_h_alvo is not None
                    and st.ckpt_prompt_estados is not None
                ):
                    dig_cp = _dig(n_cp)
                    if (
                        dig_cp is not None
                        and st.ckpt_prompt_digest_midia == dig_cp
                        and _prefixo_igual_rapido(prompt_ids, ckpt_toks, n_cp)
                    ):
                        melhor_pref = n_cp

                ckpts_st = getattr(st, "ckpts_prefixo", None)
                if ckpts_st and livres_n == 1:
                    for pos_c, ckpt in sorted(ckpts_st.items(), key=lambda par: par[0], reverse=True):
                        if pos_c <= melhor_pref:
                            break
                        n_pags_c = (pos_c + PAGINA_QSA - 1) // PAGINA_QSA
                        if (
                            n_prompt > pos_c
                            and not ckpt.invalidado
                            and ckpt.estados_cpu
                            and ckpt.h_alvo is not None
                            and draft_sinc >= pos_c
                            and 0 < n_pags_c <= len(st.paginas)
                        ):
                            dig_m = _dig(pos_c)
                            if (
                                dig_m is not None
                                and ckpt.digest_midia == dig_m
                                and _prefixo_igual_rapido(prompt_ids, ckpt.tokens, pos_c)
                            ):
                                melhor_pref = pos_c
                                break

            ckpts_src = getattr(st, "ckpts_prefixo", None)
            if ckpts_src and (st.ocupado or livres_n >= 2):
                for pos_c, ckpt in sorted(ckpts_src.items(), key=lambda par: par[0], reverse=True):
                    if pos_c <= melhor_pref:
                        break
                    n_pags_c = (pos_c + PAGINA_QSA - 1) // PAGINA_QSA
                    if (
                        n_prompt > pos_c
                        and pos_c % PAGINA_QSA == 0
                        and not ckpt.invalidado
                        and ckpt.estados_cpu
                        and ckpt.h_alvo is not None
                        and draft_sinc >= pos_c
                        and 0 < n_pags_c <= len(st.paginas)
                    ):
                        dig_m = _dig(pos_c)
                        if (
                            dig_m is not None
                            and ckpt.digest_midia == dig_m
                            and _prefixo_igual_rapido(prompt_ids, ckpt.tokens, pos_c)
                        ):
                            melhor_pref = pos_c
                            break

            pos_cp_src = len(st.ckpt_prompt_tokens)
            if (
                st.ocupado
                and melhor_pref < pos_cp_src < n_prompt
                and pos_cp_src % PAGINA_QSA == 0
                and st.ckpt_prompt_estados is not None
                and st.ckpt_prompt_h_alvo is not None
                and draft_sinc >= pos_cp_src
                and 0 < (pos_cp_src // PAGINA_QSA) <= len(st.paginas)
            ):
                dig_cp_src = _dig(pos_cp_src)
                if (
                    dig_cp_src is not None
                    and st.ckpt_prompt_digest_midia == dig_cp_src
                    and _prefixo_igual_rapido(prompt_ids, st.ckpt_prompt_tokens, pos_cp_src)
                ):
                    melhor_pref = pos_cp_src

        return max(0, n_prompt - melhor_pref)

    def _prefill_elegivel_coalescencia_curta(self, prefill: _PrefillEmCursoMI300) -> bool:
        """Indica se um `_PrefillEmCursoMI300` é curto de 1 chunk e elegível à coalescência na subida de lote.

        @param prefill Contexto `_PrefillEmCursoMI300` retornado por `_iniciar_prefill_trabalho`.
        @return `True` quando o trecho novo cabe em 1 chunk (`<= LIMIAR_PREFILL_CURTO_COALESCENCIA`); `False`
                para qualquer prefill multi-chunk (real ou simulado em testes A6).
        @llmdoc Preserva integralmente o contrato A6 para prefills multi-chunk, enquanto permite que rajadas de
                prefills curtos simultâneos (ex. B=8) saltem direto ao bucket cheio sem rampa de subida/descida.
        """
        ctx = getattr(prefill, "ctx_prefill", None)
        if ctx is None:
            return False
        total_sim = getattr(ctx, "total", None)
        if total_sim is not None:
            return int(total_sim) <= 1
        novos = getattr(ctx, "novos", None)
        chunk_tam = getattr(ctx, "chunk_tamanho", None)
        if novos is None or chunk_tam is None:
            return False
        n_novos = int(novos)
        return n_novos <= LIMIAR_PREFILL_CURTO_COALESCENCIA and n_novos <= int(chunk_tam)

    def _atualizar_ema_decode_a6_ms(self, dt_decode_ms: float) -> None:
        """Atualiza o EMA de latência por passo de decode (`ms`) usado pelo orçamento adaptativo A6.

        @param dt_decode_ms Duração observada do passo de decode em milissegundos.
        @return None
        @llmdoc Ignora medições abaixo de `0.5 ms` (stubs sintéticos em CPU) e suaviza oscilações com
                peso `0.7 / 0.3` para dimensionar com estabilidade a rajada de decode entre chunks de prefill.
        """
        if not math.isfinite(dt_decode_ms) or dt_decode_ms < 0.5:
            return
        ema_ant = float(getattr(self, "_flash_a6_ema_decode_ms", A6_EMA_PASSO_DECODE_MS_INICIAL))
        self._flash_a6_ema_decode_ms = 0.7 * ema_ant + 0.3 * float(dt_decode_ms)

    def _calcular_passos_decode_preemptivo_a6(self, dt_chunk_ms: float) -> int:
        """Calcula quantos passos de decode intercalar após um chunk preemptivo A6 de duração `dt_chunk_ms`.

        @param dt_chunk_ms Duração em milissegundos do chunk preemptivo recém-executado.
        @return Inteiro `>= 1` de passos de decode para a rajada antes do próximo chunk de prefill.
        @llmdoc Preserva integralmente o override explícito de `FLASH_DECODE_PASSOS_POR_CHUNK_PREEMPTIVO`.
                No modo adaptativo padrão (`FLASH_A6_ORCAMENTO_DECODE_FRACAO=0.45`), dimensiona a rajada
                como `ceil(fracao * dt_chunk_ms / ema_decode_ms)` clampado em
                `[max(A6_PASSOS_DECODE_MIN_ADAPTATIVO_FLASH, piso_cfg), A6_PASSOS_DECODE_MAX_ADAPTATIVO_FLASH]`
                (`[4..16]`, piso padrão `6`), evitando quedas para `18-25 tok/s` durante prefills longos.
        """
        piso_cfg = max(
            1,
            int(getattr(self, "_flash_decode_passos_por_chunk_preemptivo", 1)),
        )
        if bool(getattr(self, "_flash_decode_passos_preemp_explicito", False)):
            return piso_cfg
        fracao = float(getattr(self, "_flash_a6_orcamento_decode_fracao", 0.0))
        if fracao <= 0.0 or not math.isfinite(dt_chunk_ms) or dt_chunk_ms <= 0.0:
            return piso_cfg
        ema_dec_ms = max(0.5, float(getattr(self, "_flash_a6_ema_decode_ms", A6_EMA_PASSO_DECODE_MS_INICIAL)))
        passos_adapt = int(math.ceil((fracao * dt_chunk_ms) / ema_dec_ms))
        piso_efetivo = min(
            A6_PASSOS_DECODE_MAX_ADAPTATIVO_FLASH,
            max(A6_PASSOS_DECODE_MIN_ADAPTATIVO_FLASH, piso_cfg),
        )
        return min(A6_PASSOS_DECODE_MAX_ADAPTATIVO_FLASH, max(piso_efetivo, passos_adapt))

    def _laco_escalonador_gpu(self) -> None:
        """Laço principal da thread única dona da GPU: admite prefills preemptivos e executa lotes `B=1/2/4/8`.

        @return None
        @llmdoc Elimina contenção de trava GPU: múltiplas requisições HTTP/IPC chegam em paralelo e são
                agrupadas automaticamente no menor bucket `B in (1, 2, 4, 8)` em cada passo de decode.
                Quando `ativos` está não vazio, executa prefill chunked preemptivo adaptativo (limitado a
                `FLASH_CHUNK_PREFILL_PREEMPTIVO`, padrão `4.096`, ou corte de checkpoint) intercalando uma
                rajada adaptativa de passos de decode (`DECODE_PASSOS_POR_CHUNK_PREEMPTIVO_FLASH_PADRAO=6`,
                escalada até `[4, 16]` via `FLASH_A6_ORCAMENTO_DECODE_FRACAO=0.45`, com overlap Host-GPU
                ativo nos passos intermediários da rajada e dreno limpo no último passo antes do próximo
                chunk). Quando `ativos` está vazio, executa todos os chunks direto em `FLASH_CHUNK_PREFILL`
                (`16.384`) até o fim (zero overhead de TTFT ocioso).
        """
        ativos: list[_TrabalhoDecodificacao] = []
        prefill_em_curso: _PrefillEmCursoMI300 | None = None
        passos_decode_restantes_preemp: int = 0
        while True:
            # 0. Fast-path Overlap Host-GPU (v12): se o passo anterior já lançou `grafo.replay()` na GPU para `ativos`,
            #    coleta imediatamente esse passo em voo (mantendo o estado GPU 100% consistente com `tokens_em_cache`)
            #    sem pagar lock em `_cond_escalonador` nem rechecagens redundantes.
            voo_atual = getattr(self, "_passo_megagrafo_em_voo", None)
            if voo_atual is not None:
                if self._fechado:
                    with self._trava_gpu:
                        self._drenar_passo_megagrafo_em_voo_se_ativo(descartar_em_falha=True)
                elif ativos and voo_atual["trabalhos"] == tuple(ativos):
                    with self._trava_gpu:
                        if prefill_em_curso is not None and passos_decode_restantes_preemp > 0:
                            passos_decode_restantes_preemp -= 1
                        tem_vaga_livre = len(ativos) < self.vagas
                        em_rajada_preemp_voo = (
                            prefill_em_curso is not None and passos_decode_restantes_preemp > 0
                        )
                        pode_overlap_voo = (
                            not self._fechado
                            and not any(trab.cancelado.is_set() for trab in ativos)
                        )
                        if em_rajada_preemp_voo:
                            self._overlap_autorizado_passo = (
                                pode_overlap_voo
                                and not prefill_em_curso.trab.cancelado.is_set()
                            )
                        else:
                            self._overlap_autorizado_passo = (
                                pode_overlap_voo
                                and prefill_em_curso is None
                                and (not tem_vaga_livre or not self._fila_pendentes)
                            )
                        try:
                            t0_dec_voo = time.perf_counter()
                            self._executar_passo_lote_mtp3(ativos)
                            self._atualizar_ema_decode_a6_ms((time.perf_counter() - t0_dec_voo) * 1000.0)
                        except Exception as exc:
                            self._drenar_passo_megagrafo_em_voo_se_ativo(descartar_em_falha=True)
                            msg = f"{type(exc).__name__}: {exc}"
                            for trab in ativos:
                                self._falhar_trabalho(trab, msg, resetar_slot=True)
                            ativos.clear()
                            self._em_curso_gpu = 1 if prefill_em_curso is not None else 0
                            continue
                        finally:
                            self._overlap_autorizado_passo = False
                        proximos = []
                        for trab in ativos:
                            if getattr(trab, "_encerrado", False):
                                continue
                            if trab.tok_atual < 0:
                                self._finalizar_trabalho(trab)
                            else:
                                proximos.append(trab)
                        ativos = proximos
                        self._em_curso_gpu = len(ativos) + (1 if prefill_em_curso is not None else 0)
                    continue
                else:
                    with self._trava_gpu:
                        trabs_voo = list(voo_atual.get("trabalhos") or ())
                        try:
                            self._drenar_passo_megagrafo_em_voo_se_ativo()
                        except _ErroColetaVooDrenado:
                            trabs_voo_ids = {id(tr) for tr in trabs_voo}
                            ativos = [tr for tr in ativos if id(tr) not in trabs_voo_ids and tr.estado is not None]
                            self._em_curso_gpu = len(ativos) + (1 if prefill_em_curso is not None else 0)
                        except Exception as exc_dreno:
                            msg_dreno = f"{type(exc_dreno).__name__}: {exc_dreno}"
                            for trab in ativos:
                                self._falhar_trabalho(trab, msg_dreno, resetar_slot=True)
                            ativos.clear()
                            self._em_curso_gpu = 1 if prefill_em_curso is not None else 0
                            continue
                        else:
                            finalizados_ids: set[int] = set()
                            for trab_v in trabs_voo:
                                if not getattr(trab_v, "_encerrado", False) and trab_v.tok_atual < 0 and trab_v.estado is not None:
                                    self._finalizar_trabalho(trab_v)
                                    finalizados_ids.add(id(trab_v))
                            proximos_v: list[_TrabalhoDecodificacao] = []
                            for trab in ativos:
                                if id(trab) in finalizados_ids or getattr(trab, "_encerrado", False):
                                    continue
                                if trab.tok_atual < 0:
                                    self._finalizar_trabalho(trab)
                                else:
                                    proximos_v.append(trab)
                            ativos = proximos_v
                            self._em_curso_gpu = len(ativos) + (1 if prefill_em_curso is not None else 0)

            # 1. Drena cancelamentos de clientes que desconectaram (tanto em `ativos` quanto em `prefill_em_curso`).
            precisa_drenar_ativos = bool(ativos and any(trab.cancelado.is_set() for trab in ativos))
            precisa_drenar_prefill = bool(
                prefill_em_curso is not None and prefill_em_curso.trab.cancelado.is_set()
            )
            if precisa_drenar_ativos or precisa_drenar_prefill:
                with self._trava_gpu:
                    if precisa_drenar_prefill and prefill_em_curso is not None:
                        self._abortar_prefill_em_curso(prefill_em_curso)
                        prefill_em_curso = None
                        passos_decode_restantes_preemp = 0
                    if ativos:
                        restantes: list[_TrabalhoDecodificacao] = []
                        for trab in ativos:
                            if trab.cancelado.is_set():
                                self._acumular_lookup_compartilhado_trabalho(trab, [], forcar_flush=True)
                                if trab.estado is not None:
                                    self._materializar_estado_b1_se_pendente(trab.estado, descartar=True)
                                    trab.estado.ultimo_acesso = time.monotonic()
                                    trab.estado.ocupado = False
                                    trab.estado = None
                                trab.fila_saida.put(None)
                            else:
                                restantes.append(trab)
                        ativos = restantes

            # 2. Aguarda trabalho quando não há ativos, prefill em curso nem pendentes (respeitando shutdown A18).
            novos_admitir: list[_TrabalhoDecodificacao] = []
            with self._cond_escalonador:
                while not ativos and prefill_em_curso is None and not self._fila_pendentes and not self._fechado:
                    self._cond_escalonador.wait(timeout=0.5)
                if self._fechado and not ativos and prefill_em_curso is None:
                    while self._fila_pendentes:
                        p = self._fila_pendentes.popleft()
                        p.fila_saida.put({"tipo": "erro", "mensagem": "worker MI300X em encerramento"})
                        p.fila_saida.put(None)
                    self._em_curso_gpu = 0
                    return
                if prefill_em_curso is not None:
                    vagas_livres = 0
                elif ativos:
                    vagas_livres = 1 if (len(ativos) + 0) < self.vagas else 0
                else:
                    vagas_livres = self.vagas
                while vagas_livres > 0 and self._fila_pendentes and not self._fechado:
                    p = self._fila_pendentes.popleft()
                    if p.cancelado.is_set():
                        p.fila_saida.put(None)
                        continue
                    novos_admitir.append(p)
                    vagas_livres -= 1

            # 3. Admite prefills (direto apenas para a 1ª requisição se `ativos` vazio; 1 chunk preemptivo se `ativos` não vazio) + 1 decode.
            devolver_pendentes: list[_TrabalhoDecodificacao] = []
            try:
                with self._trava_gpu:
                    if self._fechado:
                        if prefill_em_curso is not None:
                            trab_pre = prefill_em_curso.trab
                            self._limpar_contexto_prefill(prefill_em_curso)
                            prefill_em_curso = None
                            self._falhar_trabalho(trab_pre, "worker MI300X em encerramento", resetar_slot=True)
                        for p in novos_admitir:
                            p.fila_saida.put({"tipo": "erro", "mensagem": "worker MI300X em encerramento"})
                            p.fila_saida.put(None)
                        for trab in ativos:
                            if trab.estado is not None:
                                trab.estado.ocupado = False
                                trab.estado = None
                            trab.fila_saida.put({"tipo": "erro", "mensagem": "worker MI300X em encerramento"})
                            trab.fila_saida.put(None)
                        ativos.clear()
                        self._em_curso_gpu = 0
                        return

                    admitir_sobrescrito = (
                        getattr(self._admitir_e_prefillar, "__func__", None)
                        is not MotorStandaloneMI300._admitir_e_prefillar
                    )

                    if not ativos:
                        passos_decode_restantes_preemp = 0
                        # Sem ninguém decodificando: executa todos os chunks restantes direto (zero overhead)
                        # apenas até a 1ª requisição entrar em `ativos`; as restantes voltam para a frente de
                        # `_fila_pendentes` para admissão preemptiva (intercalando decode entre chunks, A6).
                        if prefill_em_curso is not None:
                            ctx_dir = prefill_em_curso
                            prefill_em_curso = None
                            trab_dir = ctx_dir.trab
                            self._em_curso_gpu = 1
                            finalizado_dir = False
                            try:
                                abortado = False
                                while True:
                                    if trab_dir.cancelado.is_set():
                                        self._abortar_prefill_em_curso(ctx_dir)
                                        abortado = True
                                        break
                                    ctx_dir.modo_preemptivo = False
                                    if not self._executar_um_chunk_prefill_trabalho(ctx_dir):
                                        break
                                if not abortado:
                                    res_pre = self._finalizar_prefill_trabalho(ctx_dir)
                                    finalizado_dir, entrou_dir = self._concluir_admissao_trabalho(
                                        trab_dir,
                                        ctx_dir.estado,
                                        ctx_dir.reaproveitados,
                                        res_pre,
                                        ckpt_salvo_no_prefill=ctx_dir.ckpt_salvo_flag[0],
                                    )
                                    if entrou_dir:
                                        ativos.append(trab_dir)
                            except Exception as exc_dir:
                                self._limpar_contexto_prefill(ctx_dir)
                                if not finalizado_dir:
                                    self._falhar_trabalho(
                                        trab_dir, f"{type(exc_dir).__name__}: {exc_dir}", resetar_slot=True
                                    )

                        # A6 + Coalescência de Admissão Curta:
                        # - Quando `ativos` está vazio e chegam múltiplos prefills CURTOS de 1 chunk (ex. rajada B=8),
                        #   coalesce até `self.vagas` dentro de `ORCAMENTO_PREFILL_CURTO_COALESCENCIA` (com re-poll
                        #   não-bloqueante de `_fila_pendentes`) para saltar direto ao bucket cheio sem 14 passos
                        #   subutilizados de rampa de subida/descida.
                        # - Em qualquer prefill multi-chunk (real ou teste A6), interrompe imediatamente após a 1ª
                        #   requisição ingressar em `ativos` preservando 100% o contrato A6.
                        coalescer_ativo = bool(
                            getattr(self, "_coalescer_admissao_curta", True) and not admitir_sobrescrito
                        )
                        tokens_rajada = 0
                        rajada_curta_ativa = False
                        idx_restante = len(novos_admitir)
                        for idx_p, p in enumerate(novos_admitir):
                            if ativos:
                                idx_restante = idx_p
                                break
                            if p.cancelado.is_set():
                                p.fila_saida.put(None)
                                continue
                            self._em_curso_gpu = len(ativos) + 1
                            self._lote_previsto_prefill = (
                                len(ativos) + (len(novos_admitir) - idx_p) + len(self._fila_pendentes)
                            )
                            try:
                                if not coalescer_ativo:
                                    if self._admitir_e_prefillar(p):
                                        ativos.append(p)
                                    continue
                                pre_p0, entrou_p0 = self._iniciar_prefill_trabalho(p)
                            finally:
                                self._lote_previsto_prefill = 0
                            if pre_p0 is None:
                                if entrou_p0:
                                    ativos.append(p)
                                    novos_p0_im = max(0, len(p.prompt_ids) - int(getattr(p, "reaproveitados", 0)))
                                    rajada_curta_ativa = novos_p0_im <= LIMIAR_PREFILL_CURTO_COALESCENCIA
                                    tokens_rajada += novos_p0_im
                                continue
                            era_curto_p0 = self._prefill_elegivel_coalescencia_curta(pre_p0)
                            novos_p0 = max(0, len(p.prompt_ids) - int(pre_p0.reaproveitados))
                            finalizado_p0 = False
                            try:
                                abortado_p0 = False
                                while True:
                                    if p.cancelado.is_set():
                                        self._abortar_prefill_em_curso(pre_p0)
                                        abortado_p0 = True
                                        break
                                    pre_p0.modo_preemptivo = False
                                    if not self._executar_um_chunk_prefill_trabalho(pre_p0):
                                        break
                                if not abortado_p0:
                                    res_p0 = self._finalizar_prefill_trabalho(pre_p0)
                                    finalizado_p0, entrou_fim_p0 = self._concluir_admissao_trabalho(
                                        p,
                                        pre_p0.estado,
                                        pre_p0.reaproveitados,
                                        res_p0,
                                        ckpt_salvo_no_prefill=pre_p0.ckpt_salvo_flag[0],
                                    )
                                    if entrou_fim_p0:
                                        ativos.append(p)
                                        rajada_curta_ativa = era_curto_p0
                                        tokens_rajada += novos_p0
                            except Exception as exc_p0:
                                self._limpar_contexto_prefill(pre_p0)
                                if not finalizado_p0:
                                    self._falhar_trabalho(
                                        p, f"{type(exc_p0).__name__}: {exc_p0}", resetar_slot=True
                                    )

                        fila_coalescer = novos_admitir[idx_restante:]
                        while (
                            coalescer_ativo
                            and rajada_curta_ativa
                            and ativos
                            and prefill_em_curso is None
                            and len(ativos) < self.vagas
                            and tokens_rajada < ORCAMENTO_PREFILL_CURTO_COALESCENCIA
                            and not self._fechado
                        ):
                            if not fila_coalescer:
                                with self._cond_escalonador:
                                    folga_q = self.vagas - len(ativos)
                                    while folga_q > 0 and self._fila_pendentes and not self._fechado:
                                        p_rep = self._fila_pendentes.popleft()
                                        if p_rep.cancelado.is_set():
                                            p_rep.fila_saida.put(None)
                                            continue
                                        fila_coalescer.append(p_rep)
                                        folga_q -= 1
                            if not fila_coalescer:
                                break
                            p_cand = fila_coalescer[0]
                            if p_cand.cancelado.is_set():
                                fila_coalescer.pop(0)
                                p_cand.fila_saida.put(None)
                                continue
                            novos_est = self._estimar_novos_tokens_coalescencia(p_cand)
                            if (
                                novos_est > LIMIAR_PREFILL_CURTO_COALESCENCIA
                                or tokens_rajada + novos_est > ORCAMENTO_PREFILL_CURTO_COALESCENCIA
                            ):
                                break
                            fila_coalescer.pop(0)
                            self._em_curso_gpu = len(ativos) + 1
                            self._lote_previsto_prefill = (
                                len(ativos) + len(fila_coalescer) + len(self._fila_pendentes) + 1
                            )
                            self._decode_ativo_durante_admissao = bool(ativos)
                            try:
                                pre_c, entrou_c = self._iniciar_prefill_trabalho(p_cand)
                            finally:
                                self._decode_ativo_durante_admissao = False
                                self._lote_previsto_prefill = 0
                            if pre_c is None:
                                if entrou_c:
                                    ativos.append(p_cand)
                                    tokens_rajada += max(
                                        0, len(p_cand.prompt_ids) - int(getattr(p_cand, "reaproveitados", 0))
                                    )
                                continue
                            if not self._prefill_elegivel_coalescencia_curta(pre_c):
                                # Multi-chunk detectado: preserva A6 sem rodar nenhum chunk antes do 1º decode de `ativos`.
                                prefill_em_curso = pre_c
                                break
                            novos_c = max(0, len(p_cand.prompt_ids) - int(pre_c.reaproveitados))
                            finalizado_c = False
                            try:
                                abortado_c = False
                                while True:
                                    if p_cand.cancelado.is_set():
                                        self._abortar_prefill_em_curso(pre_c)
                                        abortado_c = True
                                        break
                                    pre_c.modo_preemptivo = False
                                    if not self._executar_um_chunk_prefill_trabalho(pre_c):
                                        break
                                if not abortado_c:
                                    res_c = self._finalizar_prefill_trabalho(pre_c)
                                    finalizado_c, entrou_fim_c = self._concluir_admissao_trabalho(
                                        p_cand,
                                        pre_c.estado,
                                        pre_c.reaproveitados,
                                        res_c,
                                        ckpt_salvo_no_prefill=pre_c.ckpt_salvo_flag[0],
                                    )
                                    if entrou_fim_c:
                                        ativos.append(p_cand)
                                        tokens_rajada += novos_c
                            except Exception as exc_c:
                                self._limpar_contexto_prefill(pre_c)
                                if not finalizado_c:
                                    self._falhar_trabalho(
                                        p_cand, f"{type(exc_c).__name__}: {exc_c}", resetar_slot=True
                                    )
                        if fila_coalescer:
                            devolver_pendentes = fila_coalescer
                    else:
                        # Há trabalhos decodificando: executa 1 chunk preemptivo (limitado a
                        # `FLASH_CHUNK_PREFILL_PREEMPTIVO`) a cada `FLASH_DECODE_PASSOS_POR_CHUNK_PREEMPTIVO`
                        # passos de decode de `ativos`, evitando inanição de decode durante prefills longos.
                        if prefill_em_curso is not None and passos_decode_restantes_preemp > 0:
                            passos_decode_restantes_preemp -= 1
                        else:
                            passos_decode_restantes_preemp = 0
                            if prefill_em_curso is None and novos_admitir:
                                p = novos_admitir.pop(0)
                                if p.cancelado.is_set():
                                    p.fila_saida.put(None)
                                elif admitir_sobrescrito:
                                    if self._admitir_e_prefillar(p):
                                        ativos.append(p)
                                else:
                                    self._lote_previsto_prefill = (
                                        len(ativos) + len(novos_admitir) + len(self._fila_pendentes) + 1
                                    )
                                    self._decode_ativo_durante_admissao = True
                                    try:
                                        ctx_novo, entrou_imed = self._iniciar_prefill_trabalho(p)
                                    finally:
                                        self._decode_ativo_durante_admissao = False
                                        self._lote_previsto_prefill = 0
                                    if ctx_novo is not None:
                                        prefill_em_curso = ctx_novo
                                    elif entrou_imed:
                                        ativos.append(p)

                            if prefill_em_curso is not None:
                                self._em_curso_gpu = len(ativos) + 1
                                trab_pre = prefill_em_curso.trab
                                if trab_pre.cancelado.is_set():
                                    self._abortar_prefill_em_curso(prefill_em_curso)
                                    prefill_em_curso = None
                                else:
                                    finalizado_pre = False
                                    try:
                                        prefill_em_curso.modo_preemptivo = True
                                        t0_chunk_pre = time.perf_counter()
                                        tem_mais = self._executar_um_chunk_prefill_trabalho(prefill_em_curso)
                                        dt_chunk_ms = (time.perf_counter() - t0_chunk_pre) * 1000.0
                                        if not tem_mais:
                                            res_pre = self._finalizar_prefill_trabalho(prefill_em_curso)
                                            ctx_fim = prefill_em_curso
                                            prefill_em_curso = None
                                            finalizado_pre, entrou_pre = self._concluir_admissao_trabalho(
                                                trab_pre,
                                                ctx_fim.estado,
                                                ctx_fim.reaproveitados,
                                                res_pre,
                                                ckpt_salvo_no_prefill=ctx_fim.ckpt_salvo_flag[0],
                                            )
                                            if entrou_pre:
                                                ativos.append(trab_pre)
                                        else:
                                            passos_cfg = self._calcular_passos_decode_preemptivo_a6(dt_chunk_ms)
                                            passos_decode_restantes_preemp = max(0, passos_cfg - 1)
                                    except Exception as exc_pre:
                                        if prefill_em_curso is not None:
                                            self._limpar_contexto_prefill(prefill_em_curso)
                                        prefill_em_curso = None
                                        passos_decode_restantes_preemp = 0
                                        if not finalizado_pre:
                                            self._falhar_trabalho(
                                                trab_pre,
                                                f"{type(exc_pre).__name__}: {exc_pre}",
                                                resetar_slot=True,
                                            )

                    self._em_curso_gpu = len(ativos) + (1 if prefill_em_curso is not None else 0)
                    if not ativos:
                        continue

                    # 4. Executa 1 passo de decode em lote `B in (1, 2, 4, 8)` para TODOS os `ativos` juntos!
                    tem_vaga_livre = len(ativos) < self.vagas
                    em_rajada_preemp = prefill_em_curso is not None and passos_decode_restantes_preemp > 0
                    pode_overlap_passo = (
                        not self._fechado
                        and not any(trab.cancelado.is_set() for trab in ativos)
                    )
                    if em_rajada_preemp:
                        self._overlap_autorizado_passo = (
                            pode_overlap_passo
                            and not prefill_em_curso.trab.cancelado.is_set()
                        )
                    else:
                        self._overlap_autorizado_passo = (
                            pode_overlap_passo
                            and prefill_em_curso is None
                            and (not tem_vaga_livre or (not self._fila_pendentes and not devolver_pendentes))
                        )
                    try:
                        t0_dec_passo = time.perf_counter()
                        self._executar_passo_lote_mtp3(ativos)
                        self._atualizar_ema_decode_a6_ms((time.perf_counter() - t0_dec_passo) * 1000.0)
                    except Exception as exc:
                        self._drenar_passo_megagrafo_em_voo_se_ativo(descartar_em_falha=True)
                        # Erro fatal de GPU: encerra todos os ativos com mensagem explícita e limpa slots.
                        msg = f"{type(exc).__name__}: {exc}"
                        for trab in ativos:
                            self._falhar_trabalho(trab, msg, resetar_slot=True)
                        ativos.clear()
                        self._em_curso_gpu = 1 if prefill_em_curso is not None else 0
                        continue
                    finally:
                        self._overlap_autorizado_passo = False

                    # 5. Finaliza trabalhos que terminaram neste passo, mantendo os demais no próximo lote.
                    proximos: list[_TrabalhoDecodificacao] = []
                    for trab in ativos:
                        if getattr(trab, "_encerrado", False):
                            continue
                        if trab.tok_atual < 0:
                            self._finalizar_trabalho(trab)
                        else:
                            proximos.append(trab)
                    ativos = proximos
                    self._em_curso_gpu = len(ativos) + (1 if prefill_em_curso is not None else 0)
            finally:
                if devolver_pendentes:
                    with self._cond_escalonador:
                        for p_rest in reversed(devolver_pendentes):
                            self._fila_pendentes.appendleft(p_rest)

    def _enfileirar_trabalho(self, trab: _TrabalhoDecodificacao) -> None:
        """Submete um trabalho ao escalonador contínuo da GPU de forma segura contra encerramento (A18).

        @param trab Instância `_TrabalhoDecodificacao`.
        @return None
        @throws RuntimeError Se o motor já estiver em encerramento (`_fechado=True`).
        @llmdoc Acorda imediatamente a thread `_laco_escalonador_gpu`.
        """
        trab.max_tokens, trab.temperatura, trab.top_p = _validar_parametros_amostragem(
            trab.max_tokens, trab.temperatura, trab.top_p
        )
        trab.top_k, trab.min_p = _validar_filtros_extras_amostragem(
            getattr(trab, "top_k", 0), getattr(trab, "min_p", 0.0)
        )
        with self._cond_escalonador:
            if self._fechado:
                raise RuntimeError("MotorStandaloneMI300 já está encerrado")
            self._fila_pendentes.append(trab)
            self._cond_escalonador.notify()

    def _amostrar_logits(
        self,
        logits_1d: Any,
        temperatura: float,
        top_p: float = 0.95,
        *,
        top_k: int = 0,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        tokens_vistos: Any = None,
    ) -> int:
        """Amostra um token de um vetor 1D de logits BF16/F32 na GPU com `temperature`, `presence_penalty`, `top_k`, `min_p` e `top_p`.

        @param logits_1d Tensor `[VOCAB]` na GPU.
        @param temperatura Temperatura (`0.0` usa argmax; deve ser finita `>= 0.0`).
        @param top_p Nucleus sampling quando `temperatura > 0` (finito em `[0.0, 1.0]`).
        @param top_k Limite inteiro `>= 0` de tokens mais prováveis (`0` = desabilitado).
        @param min_p Piso relativo em `[0.0, 1.0)` em relação ao pico de probabilidade (`0.0` = desabilitado).
        @param presence_penalty Penalidade aditiva finita em `[-2.0, 2.0]` aplicada 1× por token em `tokens_vistos`.
        @param tokens_vistos Coleção opcional de IDs já gerados na requisição.
        @return ID inteiro do token escolhido.
        @throws ValueError Se qualquer parâmetro de amostragem for inválido.
        @llmdoc Evita transferência do vetor de 248.320 logits para a CPU e mantém ordem matemática exata
                `presence_penalty -> top_k -> min_p -> top_p` idêntica a `qwen4_engine`.
        """
        _, temperatura, top_p = _validar_parametros_amostragem(0, temperatura, top_p)
        top_k, min_p = _validar_filtros_extras_amostragem(top_k, min_p)
        pp_ef = _validar_presence_penalty_flash(presence_penalty)
        t = self.torch
        logits_f = logits_1d.float()
        if pp_ef != 0.0:
            if bool(t.isnan(logits_f).any().item()) or bool(t.isposinf(logits_f).any().item()):
                raise RuntimeError("Logits contêm NaN ou +Inf em _amostrar_logits (D-R32-1 fail-loud)")
            logits_f = _aplicar_presence_penalty_logits_flash(
                t,
                logits_f,
                pp_ef,
                tokens_vistos,
                arredondar_bf16=(getattr(logits_1d, "dtype", None) == t.bfloat16),
            )
        if temperatura <= 0.0 or top_p <= 0.0:
            return int(t.argmax(logits_f).item())
        logits = logits_f / max(float(temperatura), 1e-5)
        probs = t.softmax(logits, dim=-1)
        vocab = int(probs.shape[-1])
        if 0 < top_k < vocab:
            vals_k, idxs_k = _topk_desempate_menor_indice(t, probs, top_k)
            if min_p > 0.0:
                pico = vals_k[0]
                vals_k = vals_k.masked_fill(vals_k < (min_p * pico), 0.0)
                if float(vals_k.sum().item()) <= 0.0:
                    vals_k[0] = 1.0
            vals_k = vals_k / vals_k.sum()
            if 0.0 < top_p < 1.0:
                acumulado = t.cumsum(vals_k, dim=-1)
                mascara = acumulado - vals_k > top_p
                vals_k = vals_k.masked_fill(mascara, 0.0)
                soma = vals_k.sum()
                if float(soma.item()) > 0.0:
                    vals_k = vals_k / soma
            escolhido = int(t.multinomial(vals_k, num_samples=1).item())
            return int(idxs_k[escolhido].item())
        if min_p > 0.0:
            pico = probs.max()
            probs = probs.masked_fill(probs < (min_p * pico), 0.0)
            soma_mp = probs.sum()
            if float(soma_mp.item()) > 0.0:
                probs = probs / soma_mp
            else:
                return int(t.argmax(logits_f).item())
        if 0.0 < top_p < 1.0:
            k_rapido = min(256, vocab)
            vals, idxs = _topk_desempate_menor_indice(t, probs, k_rapido)
            if float(vals.sum().item()) >= top_p:
                acumulado = t.cumsum(vals, dim=-1)
                mascara = acumulado - vals > top_p
                vals = vals.masked_fill(mascara, 0.0)
                soma = vals.sum()
                if float(soma.item()) > 0.0:
                    vals = vals / soma
                    escolhido = int(t.multinomial(vals, num_samples=1).item())
                    return int(idxs[escolhido].item())
            ordenado, indices = t.sort(probs, descending=True)
            acumulado = t.cumsum(ordenado, dim=-1)
            mascara = acumulado - ordenado > top_p
            ordenado = ordenado.masked_fill(mascara, 0.0)
            soma = ordenado.sum()
            if float(soma.item()) > 0.0:
                ordenado = ordenado / soma
                escolhido = int(t.multinomial(ordenado, num_samples=1).item())
                return int(indices[escolhido].item())
        return int(t.multinomial(probs, num_samples=1).item())

    def _amostrar_especulativo_t4(
        self,
        logits_4: Any,
        drafts: list[int],
        temperatura: float,
        top_p: float = 0.95,
        *,
        top_k: int = 0,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        tokens_vistos: Any = None,
    ) -> tuple[list[int], int]:
        """Amostragem especulativa por rejeição exata (Leviathan et al., `δ = 0`) nos drafts MTP (`T=4`) ou Lookup (`T=8`).

        @param logits_4 Tensor GPU `[L, VOCAB]` (`L = len(drafts) + 1`) com os logits do target para `(tok_atual, d0, ...)`.
        @param drafts Lista `[d0, ..., d_{L-2}]` proposta no passo anterior (distribuição determinística `q(d_k)=1`).
        @param temperatura Temperatura finita `>= 0.0`.
        @param top_p Nucleus sampling em `[0.0, 1.0]`.
        @param top_k Limite inteiro `>= 0` de tokens mais prováveis (`0` = desabilitado).
        @param min_p Piso relativo em `[0.0, 1.0)` em relação ao pico (`0.0` = desabilitado).
        @param presence_penalty Penalidade aditiva finita em `[-2.0, 2.0]` aplicada 1× por token presente na linha `k`.
        @param tokens_vistos Coleção opcional de IDs já gerados antes dos `drafts` deste passo.
        @return Tupla `(tokens_gerados [1..L], num_bonus [0..L-1])`.
        @llmdoc Para rascunho determinístico `q(x) = 1[x == d_k]`, aceitar `d_k` com probabilidade exata `p_k(d_k)`
                e, em rejeição, reamostrar da distribuição residual normalizada `p_k'(x) = p_k(x)/(1-p_k(d_k))`
                para `x != d_k` produz distribuição marginal matematicamente idêntica a `p_k(x)` (`δ = 0`).
                Mantém a ordem `presence_penalty -> top_k -> min_p -> top_p` com paridade a `qwen4_engine`.
        """
        top_k, min_p = _validar_filtros_extras_amostragem(top_k, min_p)
        pp_ef = _validar_presence_penalty_flash(presence_penalty)
        t = self.torch
        if pp_ef != 0.0:
            logits_4_f = logits_4.float()
            if bool(t.isnan(logits_4_f).any().item()) or bool(t.isposinf(logits_4_f).any().item()):
                raise RuntimeError(
                    "logit não-finito (NaN/+Inf) ou distribuição degenerada detectada na amostragem especulativa"
                )
            logits_4 = _aplicar_presence_penalty_logits_flash(
                t,
                logits_4_f,
                pp_ef,
                tokens_vistos,
                drafts=drafts,
                arredondar_bf16=(getattr(logits_4, "dtype", None) == t.bfloat16),
            )
        if temperatura <= 0.0 or top_p <= 0.0:
            alvos = t.argmax(logits_4, dim=-1).cpu().tolist()
            nb_g = 0
            for k in range(len(drafts)):
                if int(alvos[k]) == int(drafts[k]):
                    nb_g += 1
                else:
                    break
            return [int(alvos[i]) for i in range(nb_g + 1)], nb_g
        temp = max(float(temperatura), 1e-5)
        probs_4 = t.softmax(logits_4.float() / temp, dim=-1)
        if not bool(t.isfinite(probs_4).all().item()):
            raise RuntimeError(
                "logit não-finito (NaN/+Inf) ou distribuição degenerada detectada na amostragem especulativa"
            )
        vocab = int(probs_4.shape[-1])
        if min_p > 0.0:
            picos = probs_4.max(dim=-1, keepdim=True).values
            probs_4 = probs_4.masked_fill(probs_4 < (min_p * picos), 0.0)
            somas_mp = probs_4.sum(dim=-1, keepdim=True).clamp_min(1e-30)
            probs_4 = probs_4 / somas_mp
        usa_top_k = 0 < top_k < vocab
        usa_nucleus = 0.0 < top_p < 1.0
        vals_cpu: list[list[float]] = []
        idxs_cpu: list[list[int]] = []
        if usa_top_k:
            vals_4, idxs_4 = _topk_desempate_menor_indice(t, probs_4, top_k)
            vals_cpu = vals_4.cpu().tolist()
            idxs_cpu = idxs_4.cpu().tolist()
        elif usa_nucleus:
            k_top = min(256, vocab)
            vals_4, idxs_4 = _topk_desempate_menor_indice(t, probs_4, k_top)
            vals_cpu = vals_4.cpu().tolist()
            idxs_cpu = idxs_4.cpu().tolist()

        def _distribuicao_linha(linha_idx: int) -> tuple[list[float], list[int], bool]:
            if usa_top_k:
                vs = vals_cpu[linha_idx]
                ixs = idxs_cpu[linha_idx]
                soma_k = sum(vs)
                if soma_k <= 0.0:
                    return [1.0], [int(ixs[0])], True
                vs_n = [v / soma_k for v in vs]
                if not usa_nucleus:
                    return vs_n, ixs, True
                acc = 0.0
                f_vs: list[float] = []
                f_ixs: list[int] = []
                for v, ix in zip(vs_n, ixs):
                    if acc > top_p and f_vs:
                        break
                    f_vs.append(v)
                    f_ixs.append(ix)
                    acc += v
                if acc > 0.0:
                    inv = 1.0 / acc
                    return [v * inv for v in f_vs], f_ixs, True
                return [1.0], [int(ixs[0])], True
            # Com `top_p >= 1.0`, nunca trunca no top-256 (A17): cai no caminho exato de vocabulário inteiro
            # na GPU para distribuição 100% matematicamente idêntica (δ = 0) em toda a cauda.
            if not usa_nucleus:
                return [], [], False
            vs = vals_cpu[linha_idx]
            ixs = idxs_cpu[linha_idx]
            soma_top = sum(vs)
            if soma_top >= top_p:
                acc = 0.0
                f_vs = []
                f_ixs = []
                for v, ix in zip(vs, ixs):
                    if acc > top_p and f_vs:
                        break
                    f_vs.append(v)
                    f_ixs.append(ix)
                    acc += v
                if acc > 0.0:
                    inv = 1.0 / acc
                    return [v * inv for v in f_vs], f_ixs, True
            return [], [], False

        def _sortear_cpu(ps: list[float], ixs: list[int]) -> int:
            u = random.random()
            acc = 0.0
            for p_val, ix in zip(ps, ixs):
                acc += p_val
                if u < acc:
                    return int(ix)
            return int(ixs[-1])

        tokens_out: list[int] = []
        nb = 0
        n_drafts = len(drafts)
        # Quando `top_p >= 1.0` (`not usa_nucleus`), lê todos os escalares `p_k(d_k)` em 1 única transferência D2H
        # em vez de `n_drafts` chamadas `.item()` síncronas em série, preservando distribuição idêntica `δ = 0`.
        p_dks_cheio: list[float] | None = None
        if not usa_nucleus and n_drafts > 0 and vocab > 0:
            linhas_idx = t.arange(n_drafts, device=probs_4.device, dtype=t.long)
            drafts_clamp = [max(0, min(int(d), vocab - 1)) for d in drafts]
            d_idx = t.tensor(drafts_clamp, device=probs_4.device, dtype=t.long)
            vals_d = probs_4[linhas_idx, d_idx].cpu().tolist()
            p_dks_cheio = [
                float(vals_d[k]) if 0 <= int(drafts[k]) < vocab else 0.0 for k in range(n_drafts)
            ]

        for k in range(n_drafts):
            dk = int(drafts[k])
            ps, ixs, ok_fast = _distribuicao_linha(k)
            if not ok_fast:
                # Fallback exato GPU para distribuições de entropia extremamente plana (top-256 < top_p) ou `top_p >= 1.0`.
                p_linha = probs_4[k]
                if usa_nucleus:
                    ord_p, ord_i = t.sort(p_linha, descending=True)
                    cum = t.cumsum(ord_p, dim=-1)
                    ord_p = ord_p.masked_fill(cum - ord_p > top_p, 0.0)
                    s_tot = float(ord_p.sum().item())
                    if s_tot > 0.0:
                        ord_p = ord_p / s_tot
                    p_linha = t.zeros_like(p_linha)
                    p_linha.scatter_(0, ord_i, ord_p)
                    p_dk = float(p_linha[dk].item()) if 0 <= dk < vocab else 0.0
                else:
                    p_dk = (
                        p_dks_cheio[k]
                        if p_dks_cheio is not None
                        else (float(p_linha[dk].item()) if 0 <= dk < vocab else 0.0)
                    )
                if random.random() < p_dk:
                    tokens_out.append(dk)
                    nb += 1
                    continue
                p_res = p_linha.clone()
                if 0 <= dk < vocab:
                    p_res[dk] = 0.0
                s_res = float(p_res.sum().item())
                if s_res > 0.0:
                    tok_rep = int(t.multinomial(p_res / s_res, num_samples=1).item())
                else:
                    tok_rep = dk
                tokens_out.append(tok_rep)
                return tokens_out, nb

            pos_dk = -1
            for j, ix in enumerate(ixs):
                if ix == dk:
                    pos_dk = j
                    break
            p_dk = ps[pos_dk] if pos_dk >= 0 else 0.0
            if random.random() < p_dk:
                tokens_out.append(dk)
                nb += 1
                continue
            # Rejeitado: reamostra da distribuição residual exata (zera `dk` e renormaliza).
            if pos_dk >= 0:
                rem = 1.0 - p_dk
                if rem > 1e-12 and len(ps) > 1:
                    ps_res = [0.0 if j == pos_dk else v / rem for j, v in enumerate(ps)]
                    tokens_out.append(_sortear_cpu(ps_res, ixs))
                else:
                    tokens_out.append(dk)
            else:
                tokens_out.append(_sortear_cpu(ps, ixs))
            return tokens_out, nb

        # Todos os `n_drafts` aceitos: amostra o token bônus da linha `n_drafts` (`probs_4[n_drafts]`).
        ps3, ixs3, ok_fast3 = _distribuicao_linha(n_drafts)
        if ok_fast3:
            tokens_out.append(_sortear_cpu(ps3, ixs3))
        elif not usa_nucleus and not usa_top_k:
            tokens_out.append(int(t.multinomial(probs_4[n_drafts], num_samples=1).item()))
        else:
            tokens_out.append(
                self._amostrar_logits(logits_4[n_drafts], temperatura, top_p, top_k=top_k, min_p=min_p)
            )
        return tokens_out, nb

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
        """Converte mensagens do contrato HTTP em IDs de tokens usando o `chat_template` oficial.

        @param mensagens Lista de mensagens `{papel, conteudo, ...}` do contrato `MotorMI300`.
        @param sistema Prompt de sistema opcional.
        @param ferramentas Lista de ferramentas opcionais.
        @param variaveis_template Opções de template (ex.: `enable_thinking`).
        @param prefixo_forcado Prefixo de saída forçada quando aplicável.
        @param midias Lista opcional de mídias reais cujos marcadores posicionais devem ser preservados intactos.
        @return Lista de IDs inteiros do prompt pronto para prefill.
        @llmdoc Mapeia papéis internos (`usuario`/`assistente`/`sistema`/`ferramenta`) para os papéis ChatML
                oficiais (`user`/`assistant`/`system`/`tool`) e sanitiza tokens especiais `<|...|>` em campos
                não confiáveis antes de `apply_chat_template`, preservando os marcadores confiáveis de `midias`.
        """
        return _formatar_prompt_ids_sanitizado(
            self.tokenizador,
            mensagens,
            sistema=sistema,
            ferramentas=ferramentas,
            variaveis_template=variaveis_template,
            prefixo_forcado=prefixo_forcado,
            midias=midias,
        )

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
        habilitar_t8: bool = True,
        midias: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Executa prefill matricial + decode `T=4 MTP3` direto sobre IDs de tokens (provas e benchmark).

        @param prompt_ids Lista não vazia de IDs de entrada.
        @param max_tokens Máximo de tokens novos a gerar.
        @param temperatura Temperatura (`0.0` = greedy MTP3 puro).
        @param top_p Nucleus sampling quando `temperatura > 0`.
        @param parar_em_eos Se True, interrompe ao emitir qualquer EOS.
        @param habilitar_t8 Se True, permite verificação `T=8` Lookup quando aplicável.
        @param midias Lista opcional de mídias (`imagem`/`video`/`pdf`) alinhadas aos placeholders em `prompt_ids`.
        @return Dicionário com `tokens_saida_ids`, `texto`, `ttft_ms`, `prefill_tok_s`, `decode_tok_s`,
                `mtp_tokens_por_passo`, `passos_mtp` e `latch`.
        @llmdoc Submete ao escalonador contínuo com `resetar_sempre=True` para medição reprodutível em 1..8 threads.
        """
        if not prompt_ids:
            raise ValueError("prompt_ids não pode ser vazio")
        max_tokens_v, temperatura_v, top_p_v = _validar_parametros_amostragem(max_tokens, temperatura, top_p)
        top_k_v, min_p_v = _validar_filtros_extras_amostragem(top_k, min_p)
        presence_penalty_v = _validar_presence_penalty_flash(presence_penalty)

        ids_finais = [int(x) for x in prompt_ids]
        prep_mm: EntradaMultimodalPreparada | None = None
        if midias:
            if getattr(self, "_torre_visual", None) is None or getattr(self, "_prep_visao", None) is None:
                raise RuntimeError("Checkpoint carregado não possui torre visual habilitada para processar 'midias'")
            prep_mm = preparar_entrada_multimodal(ids_finais, midias, self._prep_visao)
            ids_finais = prep_mm.prompt_ids

        if len(ids_finais) + T_PASSO_MTP > self.contexto_max:
            raise ValueError(f"prompt ({len(ids_finais)}) excede contexto_max ({self.contexto_max})")

        trab = _TrabalhoDecodificacao(
            id_req="prova_ids",
            prompt_ids=ids_finais,
            max_tokens=max_tokens_v,
            temperatura=temperatura_v,
            top_p=top_p_v,
            parar=[],
            parar_em_eos=bool(parar_em_eos),
            resetar_sempre=True,
            conversa_uid=self._novo_uid_conversa_lookup(),
            permitir_t8=bool(habilitar_t8),
            digest_midia=prep_mm.digest_midia if prep_mm is not None else b"",
            pos_mrope_3d=prep_mm.pos_mrope_3d if prep_mm is not None else None,
            mrope_delta=prep_mm.mrope_delta if prep_mm is not None else 0,
            midias_imagens=prep_mm.midias_imagens if prep_mm is not None else (),
            midias_videos=prep_mm.midias_videos if prep_mm is not None else (),
            top_k=top_k_v,
            min_p=min_p_v,
            presence_penalty=presence_penalty_v,
            faixas_midias=prep_mm.faixas_midias if prep_mm is not None else (),
        )
        self._enfileirar_trabalho(trab)
        partes_texto: list[str] = []
        evento_fim: dict[str, Any] | None = None
        while True:
            ev = trab.fila_saida.get()
            if ev is None:
                break
            if ev.get("tipo") == "erro":
                raise RuntimeError(str(ev.get("mensagem") or "erro desconhecido na GPU"))
            if ev.get("tipo") == "texto":
                partes_texto.append(str(ev.get("delta") or ""))
            elif ev.get("tipo") == "fim":
                evento_fim = ev
        if evento_fim is None:
            raise RuntimeError("Geração encerrou sem evento fim")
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
        """Processa uma requisição IPC completa no formato de `MotorMI300` e emite eventos NDJSON em streaming.

        @param requisicao Dicionário recebido do socket Unix (`/run/redline/worker-mi300.sock`).
        @param midias Lista opcional de mídias (`imagem`/`video`/`pdf`); quando omitida usa `requisicao.get("midias")`.
        @return Iterador de dicionários no protocolo `inicio`/`fase`/`texto`/`fim`/`erro`.
        @throws ValueError Se `max_tokens`, `temperatura` ou `top_p` forem inválidos (`NaN`, `Inf`, negativos ou fora da faixa).
        @llmdoc Valida parâmetros de amostragem antes de admitir na fila GPU (A14), executa `formatar_prompt_ids`
                e eventual pré-processamento multimodal no `PoolPreprocessamentoCPU` fora do escalonador GPU,
                respeita explicitamente `max_tokens=0` / `top_p=0.0` (A22) e cancela se o cliente fechar.
        """
        id_req = str(requisicao.get("id") or "req_mi300")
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
            _resolver_presence_penalty_padrao_env_flash(raciocinio_ativo=raciocinio_req)
            if pp_bruto is None
            else _validar_presence_penalty_flash(pp_bruto)
        )
        parar = [str(p) for p in (requisicao.get("parar") or []) if p]

        def _iter_eventos() -> Iterator[dict[str, Any]]:
            pool_prep = getattr(self, "_pool_prep", None)
            try:
                if pool_prep is not None:
                    prompt_ids = pool_prep.tokenizar_async(
                        self.formatar_prompt_ids,
                        mensagens,
                        sistema=sistema,
                        ferramentas=ferramentas,
                        variaveis_template=variaveis,
                        prefixo_forcado=prefixo_forcado,
                        midias=midias_req,
                    ).result()
                else:
                    prompt_ids = self.formatar_prompt_ids(
                        mensagens,
                        sistema=sistema,
                        ferramentas=ferramentas,
                        variaveis_template=variaveis,
                        prefixo_forcado=prefixo_forcado,
                        midias=midias_req,
                    )
            except RuntimeError as exc:
                yield {"tipo": "erro", "mensagem": str(exc)}
                return

            prep_mm: EntradaMultimodalPreparada | None = None
            if midias_req:
                if getattr(self, "_torre_visual", None) is None or getattr(self, "_prep_visao", None) is None:
                    yield {
                        "tipo": "erro",
                        "mensagem": "Checkpoint carregado não possui torre visual habilitada para entradas multimodais",
                        "pedido_invalido": True,
                    }
                    return
                try:
                    if pool_prep is not None:
                        prep_mm = pool_prep.tokenizar_async(
                            preparar_entrada_multimodal,
                            prompt_ids,
                            midias_req,
                            self._prep_visao,
                        ).result()
                    else:
                        prep_mm = preparar_entrada_multimodal(prompt_ids, midias_req, self._prep_visao)
                    prompt_ids = prep_mm.prompt_ids
                except (ValueError, TypeError) as exc:
                    yield {"tipo": "erro", "mensagem": str(exc), "pedido_invalido": True}
                    return
                except Exception as exc:
                    yield {"tipo": "erro", "mensagem": f"{type(exc).__name__}: {exc}"}
                    return

            n_entrada = len(prompt_ids)
            if n_entrada <= 0:
                yield {"tipo": "erro", "mensagem": "prompt vazio após tokenização", "pedido_invalido": True}
                return
            if n_entrada + T_PASSO_MTP > self.contexto_max:
                yield {
                    "tipo": "erro",
                    "mensagem": f"prompt ({n_entrada} tokens) excede contexto máximo ({self.contexto_max})",
                    "pedido_invalido": True,
                }
                return
            max_tok_efetivo = min(max_tokens, self.contexto_max - n_entrada)

            trab = _TrabalhoDecodificacao(
                id_req=id_req,
                prompt_ids=prompt_ids,
                max_tokens=max_tok_efetivo,
                temperatura=temperatura,
                top_p=top_p,
                parar=parar,
                parar_em_eos=True,
                resetar_sempre=False,
                conversa_uid=self._novo_uid_conversa_lookup(),
                digest_midia=prep_mm.digest_midia if prep_mm is not None else b"",
                pos_mrope_3d=prep_mm.pos_mrope_3d if prep_mm is not None else None,
                mrope_delta=prep_mm.mrope_delta if prep_mm is not None else 0,
                midias_imagens=prep_mm.midias_imagens if prep_mm is not None else (),
                midias_videos=prep_mm.midias_videos if prep_mm is not None else (),
                top_k=top_k,
                min_p=min_p,
                presence_penalty=presence_penalty,
                faixas_midias=prep_mm.faixas_midias if prep_mm is not None else (),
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
                    if ev.get("tipo") == "fim":
                        # Remove campos internos de prova antes de serializar no socket IPC.
                        ev_publico = {k: v for k, v in ev.items() if k not in ("tokens_saida_ids", "latch")}
                        yield ev_publico
                    else:
                        yield ev
            finally:
                trab.cancelado.set()
                with self._cond_escalonador:
                    self._cond_escalonador.notify()

        return _iter_eventos()

    def _metricas_cache_radix(self) -> dict[str, Any]:
        """Monta snapshot leve do pool paginado (`8 × 262k`), buckets contínuos `B=1/2/4/8`, MTP3 e HBM3/RAM.

        @return Dicionário compatível com `cache_radix` do `MotorMI300`.
        @llmdoc Reportado nos eventos `inicio`, `fim` e na ação `estado` do socket IPC.
        """
        media_mtp = (
            round(self._total_tokens_aceitos_mtp / self._total_passos_mtp, 3)
            if self._total_passos_mtp > 0
            else 0.0
        )
        media_df = (
            round(self._total_tokens_aceitos_dflash2 / self._total_passos_dflash2, 3)
            if getattr(self, "_total_passos_dflash2", 0) > 0
            else 0.0
        )
        suf_modo_df = "dflash2" if getattr(self, "_usar_dflash2", False) else "mtp3"
        snap: dict[str, Any] = {
            "modo": f"continuous_batch_paginado_{self.vagas}x{self.contexto_max // 1024}k_{suf_modo_df}",
            "pid_worker": os.getpid(),
            "vagas": self.vagas,
            "vagas_ocupadas": sum(1 for s in self._slots if s.ocupado),
            "posicoes_por_vaga": [len(s.tokens_em_cache) for s in self._slots],
            "em_curso_gpu": self._em_curso_gpu,
            "buckets_lote": list(self._buckets),
            "passos_por_bucket": dict(self._passos_por_bucket),
            "paginas_usadas": self._alocador_qsa.paginas_usadas,
            "paginas_livres": self._alocador_qsa.paginas_livres,
            "paginas_em_quarentena": int(getattr(self._alocador_qsa, "paginas_em_quarentena", 0)),
            "paginas_compartilhadas_total": int(getattr(self._alocador_qsa, "paginas_compartilhadas_total", 0)),
            "paginas_totais": self._alocador_qsa.total_paginas,
            "tokens_em_cache": sum(len(s.tokens_em_cache) for s in self._slots),
            "tokens_reaproveitados_total": getattr(self, "_total_tokens_reaproveitados", 0),
            "contexto_max": self.contexto_max,
            "grid_ctas": 608,
            "mtp_drafts": PASSOS_DRAFT_MTP,
            "mtp_tokens_por_passo": media_mtp,
            "dflash2_ativo": bool(getattr(self, "_usar_dflash2", False)),
            "dflash2_verificador": str(getattr(self, "_dflash2_verificador", "bloco")),
            "dflash2_camadas_tap": list(getattr(self, "_dflash2_camadas", ())),
            "passos_dflash2": int(getattr(self, "_total_passos_dflash2", 0)),
            "tokens_aceitos_dflash2": int(getattr(self, "_total_tokens_aceitos_dflash2", 0)),
            "media_aceitos_dflash2": media_df,
            "dflash2_al_min": float(getattr(self, "_dflash2_al_min", DFLASH2_AL_MIN_FLASH_PADRAO)),
            "dflash2_razao_mtp3": float(getattr(self, "_dflash2_razao_mtp3", DFLASH2_RAZAO_MTP3_PADRAO)),
            "dflash2_al_piso_relativo": float(
                getattr(self, "_dflash2_al_piso_relativo", DFLASH2_AL_PISO_RELATIVO_PADRAO)
            ),
            "dflash2_al_min_efetivo_temp": round(
                float(self._limiar_histerese_dflash2_efetivo(None, temperatura=1.0)), 3
            ),
            "dflash2_al_min_efetivo_por_vaga": [
                round(
                    float(
                        self._limiar_histerese_dflash2_efetivo(
                            s, temperatura=float(getattr(s, "dflash2_ultima_temp", 0.0))
                        )
                    ),
                    3,
                )
                for s in self._slots
            ],
            "dflash2_mtp3_ema_temp": round(
                float(getattr(self, "_dflash2_mtp3_ema_temp", DFLASH2_MTP3_EMA_INICIAL)), 3
            ),
            "dflash2_mtp3_obs_temp": int(getattr(self, "_dflash2_mtp3_obs_temp", 0)),
            "dflash2_mtp3_ema_por_vaga": [
                round(float(getattr(s, "mtp3_ema_al", DFLASH2_MTP3_EMA_INICIAL)), 3) for s in self._slots
            ],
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
            "dflash2_rehabilitar_cooldown_max": int(self._dflash2_cooldown_max_efetivo()),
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
            "lookup_hits": self._total_lookup_hits,
            "buckets_t8": list(getattr(self, "_buckets_t8", ())),
            "passos_lookup_t8": getattr(self, "_total_passos_lookup_t8", 0),
            "tokens_aceitos_lookup_t8": getattr(self, "_total_tokens_aceitos_lookup_t8", 0),
            "media_lookup_t8": (
                round(self._total_tokens_aceitos_lookup_t8 / self._total_passos_lookup_t8, 3)
                if getattr(self, "_total_passos_lookup_t8", 0) > 0
                else 0.0
            ),
            "acertos_prefixo": self._total_prefix_hits,
            "acertos_fork_h2h": int(getattr(self, "_total_fork_h2h_hits", 0)),
            "restauracoes_tier2_ram": int(getattr(self, "_total_tier2_restores", 0)),
            "ckpts_multi_ativos": sum(len(getattr(s, "ckpts_prefixo", ())) for s in self._slots),
            "total_requisicoes": self._total_requisicoes,
            "teto_paginas_qsa": int(getattr(self, "_teto_paginas_qsa", PAGINAS_POOL_QSA_TETO)),
            "ple_modo": str(getattr(self, "_ple_modo_cfg", "auto")),
            "ple_hbm3_gib": round(int(getattr(self.tabela_ple, "bytes_hbm3", 0)) / 1024**3, 2),
            "ple_ram_gib": round(int(getattr(self.tabela_ple, "bytes_ram_ativos", self.tabela_ple.total_bytes)) / 1024**3, 2),
            "ple_hbm3_fracao": round(
                float(getattr(self.tabela_ple, "linhas_hbm3", 0)) / float(max(1, int(self.tabela_ple.total_linhas))),
                4,
            ),
            "raw_key_cauda_por_slot": bool(getattr(self, "_raw_key_cauda_por_slot", False)),
            "multimodal": {
                "ativo": getattr(self, "_torre_visual", None) is not None,
                "imagens": True,
                "videos": True,
                "pdf_visual": True,
                "audio": False,
            },
            "hipgraph_occ4": {
                "ativo": (
                    bool(getattr(self, "_usar_hipgraph_flash", True))
                    and getattr(self, "_lib_flash_decode", None) is not None
                    and int(getattr(self, "_flash_hipgraph_min_b", 0)) > 0
                ),
                "min_b": int(getattr(self, "_flash_hipgraph_min_b", 0)),
                "abi": int(getattr(self, "_flash_decode_abi", 0)),
                "so_path": str(getattr(self, "_caminho_flash_decode_so", "") or ""),
                "t8_habilitado": bool(getattr(self, "_flash_hipgraph_t8", False)),
                "modo_pular_n5": bool(getattr(self, "_modo_pular_n5_hipgraph", False)),
                "passos_por_bucket": dict(getattr(self, "_passos_hipgraph_por_bucket", {})),
                "passos_t8": int(getattr(self, "_passos_hipgraph_t8", 0)),
                "grafos_target": len(getattr(self, "_hg_grafos_target", {})),
                "grafos_draft": len(getattr(self, "_hg_grafos_draft", {})),
                "grafos_megagrafo_b1": len(getattr(self, "_hg_grafos_megagrafo_b1", {})),
                "passos_megagrafo_b1": int(getattr(self, "_passos_megagrafo_b1", 0)),
                "grafos_megagrafo_b1_temp": len(getattr(self, "_hg_grafos_megagrafo_b1_temp", {})),
                "passos_megagrafo_b1_temp": int(getattr(self, "_passos_megagrafo_b1_temp", 0)),
                "grafos_megagrafo_lote": len(getattr(self, "_hg_grafos_megagrafo_lote", {})),
                "passos_megagrafo_lote": int(getattr(self, "_passos_megagrafo_lote", 0)),
                "grafos_megagrafo_lote_temp": len(getattr(self, "_hg_grafos_megagrafo_lote_temp", {})),
                "passos_megagrafo_lote_temp": int(getattr(self, "_passos_megagrafo_lote_temp", 0)),
                "moe_sn40_sk5_habilitado": bool(getattr(self, "_flash_moe_sn40_sk5", False)),
                "moe_f32_lote_habilitado": bool(
                    getattr(self, "_usar_moe_f32_lote", getattr(self, "_flash_moe_f32_lote", False))
                ),
                "moe_f32_lote_max_l": int(
                    getattr(
                        self,
                        "_moe_f32_lote_max_l",
                        FLASH_MOE_F32_LOTE_MAX_L_PADRAO if getattr(self, "_flash_moe_f32_lote", False) else 0,
                    )
                ),
                "megagrafo_b1_habilitado": bool(getattr(self, "_flash_megagrafo_b1", False)),
                "megagrafo_b1_temp_habilitado": bool(
                    getattr(self, "_flash_megagrafo_b1", False) and getattr(self, "_flash_megagrafo_b1_temp", False)
                ),
                "megagrafo_lote_habilitado": bool(getattr(self, "_flash_megagrafo_lote", False)),
                "megagrafo_lote_temp_habilitado": bool(
                    getattr(self, "_flash_megagrafo_lote", False) and getattr(self, "_flash_megagrafo_lote_temp", False)
                ),
                "overlap_host_lote_habilitado": bool(getattr(self, "_flash_overlap_host_lote", False)),
                "passos_overlap_host_lote": int(getattr(self, "_passos_overlap_host_lote", 0)),
            },
        }
        if getattr(self, "_perfil_host", None) is not None:
            snap["recursos_host"] = self._perfil_host.para_dict()
        if getattr(self, "_cache_ram", None) is not None:
            snap["tier2_ram"] = self._cache_ram.metricas()
        if getattr(self, "_lookup_compartilhado", None) is not None:
            snap["lookup_compartilhado"] = self._lookup_compartilhado.metricas()
        if getattr(self, "_pool_prep", None) is not None:
            snap["preprocessamento_cpu"] = self._pool_prep.metricas()
        return snap

    def fechar(self) -> None:
        """Encerra o escalonador contínuo, pools CPU, cache Tier 2 RAM, capturas, sessão HIP e PLE em ordem segura.

        @return None
        @llmdoc Aguarda `_thread_escalonador` terminar antes de encerrar `_pool_prep`/`_lookup_compartilhado`,
                limpar `_cache_ram` (sincronizando eventos DMA pendentes com o contexto HIP ainda vivo) e destruir
                capturas ou chamar `hipHostUnregister` (A18). Zero vazamento de threads ou slots.
        """
        with self._cond_escalonador:
            if self._fechado:
                return
            self._fechado = True
            self._cond_escalonador.notify_all()
        if self._thread_escalonador is not None and self._thread_escalonador.is_alive():
            self._thread_escalonador.join(timeout=15.0)
        try:
            if getattr(self, "_pool_prep", None) is not None:
                self._pool_prep.fechar()
        except Exception:
            pass
        try:
            if getattr(self, "_lookup_compartilhado", None) is not None:
                self._lookup_compartilhado.fechar()
        except Exception:
            pass
        with self._trava_gpu:
            try:
                aloc = getattr(self, "_alocador_qsa", None)
                if aloc is not None and hasattr(aloc, "drenar_quarentena"):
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
                if getattr(self, "_cache_ram", None) is not None:
                    if hasattr(self._cache_ram, "fechar"):
                        self._cache_ram.fechar(wait=True)
                    self._cache_ram.limpar()
            except Exception:
                pass
            try:
                self._drenar_passo_megagrafo_em_voo_se_ativo(descartar_em_falha=True)
                if getattr(self, "_hg_grafos_target", None):
                    self._hg_grafos_target.clear()
                if getattr(self, "_hg_grafos_draft", None):
                    self._hg_grafos_draft.clear()
                if getattr(self, "_hg_grafos_megagrafo_b1", None):
                    self._hg_grafos_megagrafo_b1.clear()
                if getattr(self, "_megagrafo_b1_regimes_falhos", None):
                    self._megagrafo_b1_regimes_falhos.clear()
                if getattr(self, "_hg_grafos_megagrafo_b1_temp", None):
                    self._hg_grafos_megagrafo_b1_temp.clear()
                if getattr(self, "_megagrafo_b1_temp_regimes_falhos", None):
                    self._megagrafo_b1_temp_regimes_falhos.clear()
                self._estado_megagrafo_b1_pendente = None
                if getattr(self, "_hg_grafos_megagrafo_lote", None):
                    self._hg_grafos_megagrafo_lote.clear()
                if getattr(self, "_megagrafo_lote_regimes_falhos", None):
                    self._megagrafo_lote_regimes_falhos.clear()
                if getattr(self, "_hg_grafos_megagrafo_lote_temp", None):
                    self._hg_grafos_megagrafo_lote_temp.clear()
                if getattr(self, "_megagrafo_lote_temp_regimes_falhos", None):
                    self._megagrafo_lote_temp_regimes_falhos.clear()
                if isinstance(getattr(self, "_estados_megagrafo_lote_pendentes", None), list):
                    self._estados_megagrafo_lote_pendentes.clear()
                self._hg_bufs = None
                self._hg_stream = None
            except Exception:
                pass
            try:
                if getattr(self, "backend", None) is not None:
                    for ctx_b in list(getattr(self, "_lotes", {}).values()) + list(getattr(self, "_lotes_t8", {}).values()):
                        if ctx_b.captura is not None and not ctx_b.captura.fechado:
                            self.backend.destruir_graph(ctx_b.captura)
            except Exception:
                pass
            try:
                if getattr(self, "backend", None) is not None:
                    self.backend.fechar()
            except Exception:
                pass
            try:
                if getattr(self, "_lib_lookup", None) is not None and getattr(self, "_slots", None):
                    for st in self._slots:
                        if st.lookup_handle:
                            self._lib_lookup.mk_lookup_destruir(st.lookup_handle)
                            st.lookup_handle = None
            except Exception:
                pass
            try:
                if getattr(self, "tabela_ple", None) is not None:
                    self.tabela_ple.fechar()
            except Exception:
                pass
