"""Motor nativo REDLINE para Mistral 5 Flash MXFP4 (422B-A24B) em AMD Instinct MI350X (gfx950 / CDNA4).

Responsabilidades:
- Carregar diretamente na HBM3E o checkpoint oficial MXFP4/BF16 (`NemoChonk-Flash-422B-A24B-Preview`,
  ~237,4 GiB texto + MTP; os pesos da torre visual ficam em RAM, ver `mistral_vision.py`), empilhando pesos contíguos (`wqkv_gate`,
  `w_decay_beta`, `conv_w`, `wqkv`, `idx_wk_wp`, especialistas `[512, N, K/2]` + escalas E8M0 `[512, N, K/32]`)
  e construindo a sombra CABECA-PODA INT8 0-ULP de `output.weight` (`1,375 GiB`).
- Executar os 52 blocos híbridos Wide-Residual (3 fluxos; 40 GDP Householder-3, 12 DSA Sparse MQA
  `HQ=32, HKV=1, D=256, NoPE, topk=2048`, 36 Shortcut Latent MoE MXFP4 `E=512, top-10`, 4 Dense FFN)
  e o cabeçote nativo MTP (`mtp_layers.0`, profundidade até 3) 100% sobre os kernels CDNA4 nativos
  em `mistral5.so`.
- Capturar e reproduzir HIP Graph (`torch.cuda.CUDAGraph`) no passo de decode para eliminar overhead
  de despacho CPU nos ~600 lançamentos de kernel por passo.
- Gerenciar cache KV paginado FP8 (`528 B/tok`) + cache de indexador FP8 (`132 B/tok`) + estados GDP
  (`S [40, 64, 128]` FP32 + `conv [28160, 3]` BF16) com reutilização de prefixo Radix em memória.
- Expor a interface completa esperada por `worker_daemon.py` (`formatar_prompt_ids`, `gerar_ids_brutos`,
  `gerar_streaming_requisicao`, `_metricas_cache_radix`, `fechar`).

@package redline.engine.mistral5_engine
@llmdoc Motor principal na precisão original do checkpoint (`δ=0` na especulação, MXFP4/BF16, FlashAttention BF16 MFMA com partição exata da unidade) para Mistral 5 Flash MXFP4 na MI350X.
"""

from __future__ import annotations

import contextlib
import ctypes
import glob
import hashlib
import json
import math
import os
import queue
import secrets
import struct
import sys
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from redline.engine.controle_saida import ControleSaida, VocabularioControle
from redline.engine.fila_curta import LIMIAR_PREFILL_CURTO, MAX_CURTOS_POR_INTERVALO, retirar_curto
from redline.engine.gpu_arch import (
    SondaFilaGPUOciosa,
    carregar_biblioteca,
    limitar_alocador_torch,
    notificar_se_erro_gpu_fatal,
)
from redline.engine.host_resources import (
    ESPERA_OCIOSO_S,
    CachePrefixoTier2RAM,
    PerfilRecursosHost,
)
from redline.engine.mistral_imagem import IDS_IMAGEM_TEKKEN
from redline.engine.mistral_vision import (
    PREFIXOS_PESOS_VISUAIS_M5,
    ConfigVisaoMistral,
    ImagemMistral,
    ImagensPromptMistral,
    PreparadorMidiasMistral,
    TorreVisualMistral,
)
from redline.engine.tekken_tokenizer import (
    ID_ARGS_TEKKEN,
    ID_CALL_ID_TEKKEN,
    ID_CHAMADA_FERR_TEKKEN,
    ID_FIM_PENSAR_TEKKEN,
    ID_PENSAR_TEKKEN,
    TokenizadorTekkenV15,
    gerar_call_id_tekken,
)


CONTEXTO_MAXIMO_MISTRAL5 = 1048576
TAMANHO_PAGINA_KV_M5 = 64
DIM_OCULTA_M5 = 5632
VOCAB_M5 = 262144
LATENTE_MOE_M5 = 1536
OCULTO_MOE_M5 = 7168
NUM_ESPECIALISTAS_M5 = 512
# Até este número de tokens no tronco, o mixer é o ramo longo do dual-stream e entra primeiro no HIP Graph: o primeiro
# ramo herda a fila de hardware da bifurcação, e o segundo paga a espera entre filas (MI350X: -2,2% em B=1 T=1, 16k).
MIXER_PRIMEIRO_M_MAX_M5 = 4
# Até este número de tokens no tronco, cada ramo do bloco MoE abre com a sua própria leitura (`mk_m5_wide_abrir_ramo_bf16`,
# -0,47 ms/passo em B=1 e eliminação de 36 drenagens dual-stream `wait_join -> ler_mixer(16 CTAs) -> record_fork` em B=4 T=4);
# acima disso (ex.: B=8, M=32), reler e gravar `[M, 3, 5632]` nos dois ramos custa +65 MB e 36 lançamentos extras de 512 threads,
# sendo mais rápido o caminho unificado de 2 leituras (`ler_mixer`).
ABRIR_RAMO_DIVIDIDO_M_MAX_M5 = 16
TOPK_MOE_M5 = 10
GDP_CABECAS_M5 = 40
GDP_DIM_K_M5 = 128
GDP_DIM_V_M5 = 64
GDP_CONV_DIM_M5 = 28160
DSA_TOPK_M5 = 2048
DSA_FP8_LINHA_BYTES = 528
DSA_IDX_LINHA_BYTES = 132
RADIX_MAX_BYTES_PADRAO_M5 = int(1.2 * 1024**3)
PREFILL_IDX_SCORES_BYTES_M5 = 1024 * 1024 * 1024
PREFILL_CHUNK_MAX_PADRAO_M5 = 8192
PREFILL_CHUNK_PREEMPTIVO_M5 = 2048
PASSO_CHECKPOINT_RADIX_M5 = 4096
LIMIAR_CHECKPOINT_DENSO_RADIX_M5 = 4 * PASSO_CHECKPOINT_RADIX_M5
LIMIAR_CHECKPOINT_MEDIO_RADIX_M5 = 32 * PASSO_CHECKPOINT_RADIX_M5
PASSO_CHECKPOINT_MEDIO_RADIX_M5 = 4 * PASSO_CHECKPOINT_RADIX_M5
PASSO_CHECKPOINT_LONGO_RADIX_M5 = 8 * PASSO_CHECKPOINT_RADIX_M5
MIN_AVANCO_CKPT_DECODE_M5 = 256
PASSO_CKPT_DECODE_CURTO_M5 = 1024
PASSO_CKPT_DECODE_LONGO_M5 = 2048
LIMIAR_CKPT_DECODE_LONGO_M5 = 4096
MAX_RAMOS_LINHAGEM_TIER2_M5 = 8192
RESERVA_RAM_HOST_TIER2_M5_GB = 24.0
FRACAO_RAM_CACHE_TIER2_M5 = 0.88
M_MAX_SCRATCH_M5 = 32
MTP_PROF_PERMITIDAS_M5 = (3, 5, 7)
MTP_AL_RECUAR_M5 = 2.8


_F32X3 = struct.Struct("<3f")
_F32X3_COMO_U32 = struct.Struct("<3I")
_F32 = struct.Struct("<f")
_F32_COMO_U32 = struct.Struct("<I")


def _digest_bloco_linhagem_t2(ids_seq: Sequence[int], fim_bi: int) -> bytes:
    """Calcula digest BLAKE2b de 128 bits do prefixo `ids_seq[:fim_bi]` para desambiguar ramos de uma linhagem Tier-2.

    @param ids_seq Sequência de IDs de tokens (incluindo hashes de imagem em `ids_radix`).
    @param fim_bi Limite exclusivo do primeiro bloco cheio de `1.024` tokens após o ponto de restauração.
    @return Digest binário de `16` bytes determinístico sobre `int64` little-endian.
    @llmdoc Usado uma única vez por salto de checkpoint para decidir se dois pedidos que partiram do mesmo prefixo
            divergiram em tokens (podendo compartilhar o mesmo escopo sem colisão) ou repetiram os mesmos `1.024` tokens.
    """
    arr = np.ascontiguousarray(ids_seq[:fim_bi], dtype="<i8")
    return hashlib.blake2b(arr.tobytes(), digest_size=16).digest()


def _checar_rc(rc: int, nome: str) -> None:
    """Valida o código de retorno HIP/C de um kernel nativo `mk_m5_*` em modo fail-loud.

    @param rc Código inteiro retornado por `mistral5.so` (`0` = sucesso).
    @param nome Nome da função nativa invocada para diagnóstico.
    @return None
    @throws RuntimeError Se `rc != 0`.
    @llmdoc Garante verificação efetiva mesmo sob `python -O`, evitando silenciamento de erros HIP (A25).
    """
    if int(rc) != 0:
        raise RuntimeError(f"Native kernel {nome} failed with rc={rc}")


def _simbolo_ctypes(lib: Any, nome: str) -> Any | None:
    """Retorna o símbolo `ctypes` `nome` de `lib` apenas quando for função nativa configurada (`argtypes` presente).

    @param lib Biblioteca `ctypes.CDLL` ou stub Python de teste.
    @param nome Nome do símbolo `extern "C"`.
    @return Ponteiro de função `ctypes` ou `None` quando ausente ou interceptado por stub genérico.
    @llmdoc Evita despachar `lambda *args: 0` de stubs `__getattr__` parciais (ex.: `_LibStubIdxReal`) como kernel real.
    """
    fn = getattr(lib, nome, None)
    return fn if (fn is not None and getattr(fn, "argtypes", None) is not None) else None


def _proximo_alvo_checkpoint_radix(pos: int, chunk_lim: int) -> int:
    """Calcula a próxima fronteira de checkpoint intermediário Radix/Tier-2 a partir de `pos`.

    @param pos Posição atual de prefill já processada (`>= 0`).
    @param chunk_lim Limite efetivo de tokens do próximo chunk de prefill.
    @return Próxima posição-alvo de checkpoint (`4096` e `8192` nos primeiros 8k; depois múltiplos de `max(4096, chunk_lim)`).
    @llmdoc Garante checkpoints em `4096` e `8192` nos primeiros 8k tokens mesmo com `chunk_lim=8192` ocioso
            (preservando reaproveitamento de prefixos em `[4096, 8191]`) e a partir de `8192` avança em múltiplos de
            `max(4096, chunk_lim)` para manter chunks cheios `BM=128` em prefills longos (ou `4096` sob preempção).
    """
    if pos < 2 * PASSO_CHECKPOINT_RADIX_M5:
        return ((pos // PASSO_CHECKPOINT_RADIX_M5) + 1) * PASSO_CHECKPOINT_RADIX_M5
    passo_ck = max(PASSO_CHECKPOINT_RADIX_M5, chunk_lim)
    return ((pos // passo_ck) + 1) * passo_ck


def _eh_fronteira_canonica_radix(pos: int, chunk_max: int) -> bool:
    """Indica se `pos` pertence à grade canônica ociosa de checkpoints Radix/Tier-2 para `chunk_max`.

    @param pos Posição de prefixo em tokens (`>= 0`).
    @param chunk_max Tamanho máximo canônico de chunk ocioso (`self._prefill_chunk_max`, padrão `8192`).
    @return `True` quando `pos` é uma fronteira produzida pela sequência ociosa de chunks de `chunk_max` +
            `_proximo_alvo_checkpoint_radix` (ex.: `4096, 8192, 16384, ...` para `8192`; `4096, 8192, 12288, ...`
            para `6144`; ou a grade reiniciada a cada `4096` `((pos % 4096) % chunk_max) == 0` para `chunk_max < 4096`,
            cobrindo divisores como `2048`/`1024` e não-divisores como `3072`/`4032`).
    @llmdoc Permite deduplicação global cross-slot em Tier-2 para qualquer `M5_PREFILL_CHUNK_MAX` múltiplo de `64`
            (inclusive `< 4096` não-divisores de `4096` e `> 4096` não-múltiplos de `4096`), bloqueando cortes
            preemptivos ou curtos fora da grade (`A3/A13/A15`).
    """
    if pos <= 0 or chunk_max <= 0:
        return False
    if chunk_max < PASSO_CHECKPOINT_RADIX_M5:
        return ((pos % PASSO_CHECKPOINT_RADIX_M5) % chunk_max) == 0
    if pos <= 2 * PASSO_CHECKPOINT_RADIX_M5:
        return (pos % PASSO_CHECKPOINT_RADIX_M5) == 0
    return (pos % chunk_max) == 0


def _proximo_fim_canonico_radix(pos: int, chunk_max: int, usar_ck_interm: bool) -> int:
    """Calcula a próxima posição `fim` canônica a partir de `pos` para `chunk_max` (inclusive `< 4096`).

    @param pos Posição atual no prefill (`>= 0`).
    @param chunk_max Tamanho canônico de chunk ocioso (`self._prefill_chunk_max`).
    @param usar_ck_interm `True` quando checkpoints intermediários Tier-2 estão ativos.
    @return Próximo `fim` esperado na grade canônica (`min(pos + chunk_max, _proximo_alvo_checkpoint_radix(...))`).
    @llmdoc Fecha `A15`: com `chunk_max=2048` e Tier-2 ativo, avança em `2048 -> 4096 -> 6144 -> 8192`,
            enquanto com `chunk_max=8192` avança em `4096 -> 8192 -> 16384 -> 24576`.
    """
    fim_chunk = pos + chunk_max
    if not usar_ck_interm:
        return fim_chunk
    return min(fim_chunk, _proximo_alvo_checkpoint_radix(pos, chunk_max))


def _eh_marco_checkpoint_interm_m5(pos: int, chunk_lim: int) -> bool:
    """Indica se a fronteira intermediária `pos` deve ser persistida em Tier-2 RAM durante o prefill.

    @param pos Posição candidata de checkpoint intermediário em tokens (`> 0`).
    @param chunk_lim Limite efetivo de tokens do chunk de prefill em curso.
    @return `True` quando `pos` atinge a cadência adaptativa de persistência (`4.096` até `16.384`,
            `16.384` em `(16.384, 131.072]` e `32.768` acima de `131.072`, alinhada a `max(4096, chunk_lim)`).
    @llmdoc Mantém a grade de execução dos chunks e das fronteiras canônicas intacta enquanto reduz em `4x–8x`
            a criação de snapshots privados de estados GDP em prefills preemptivos longos.
    """
    if pos <= 0:
        return False
    passo_base = max(PASSO_CHECKPOINT_RADIX_M5, int(chunk_lim))
    if pos <= LIMIAR_CHECKPOINT_DENSO_RADIX_M5:
        alvo_esp = passo_base
    elif pos <= LIMIAR_CHECKPOINT_MEDIO_RADIX_M5:
        alvo_esp = PASSO_CHECKPOINT_MEDIO_RADIX_M5
    else:
        alvo_esp = PASSO_CHECKPOINT_LONGO_RADIX_M5
    mult = max(1, (alvo_esp + passo_base - 1) // passo_base)
    passo_ef = passo_base * mult
    return (pos % passo_ef) == 0


def _atualizar_prof_mtp_adaptativa(prof_atual: int, prof_max: int, al_janela: deque[int]) -> int:
    """Atualiza a profundidade MTP (`3 <-> 7` quando `prof_max==7`, ou `3 <-> 5`) segundo a aceitação média recente (`al`).

    @param prof_atual Profundidade atual (`3`, `5` ou `7`).
    @param prof_max Teto de profundidade habilitado (`3`, `5` ou `7`).
    @param al_janela Janela deslizante com tokens aceitos nos últimos passos MTP.
    @return Nova profundidade em `(3, 5, 7)` (não altera a distribuição, `δ=0`).
    @llmdoc Em CDNA4 MFMA `16x16x32`, `T=6` e `T=8` pagam o mesmo tile `M=16`, portanto saltar direto `3 <-> 7`
            (promovendo em `al >= 3.35` sobre `>= 3` passos e recuando em `al < 3.6` no `prof=7` / `< 2.8` no `prof=5`)
            maximiza vazão em Code/Math/Edit sem qualquer penalidade em QA.
    """
    if prof_max <= 3:
        return 3
    n = len(al_janela)
    if n < 2:
        return prof_atual
    al_media = sum(al_janela) / float(n)
    if prof_atual == 7 and n >= 3 and al_media < 3.6:
        al_janela.clear()
        return 3
    if prof_atual == 5 and al_media < MTP_AL_RECUAR_M5:
        al_janela.clear()
        return 3
    if n >= 3 and prof_atual < prof_max and al_media >= 3.35:
        al_janela.clear()
        return 7 if prof_max >= 7 else 5
    return prof_atual


def _tamanho_cauda_utf8_incompleta(dados: bytes | bytearray) -> int:
    """Determina quantos bytes finais (`0..3`) de `dados` formam um prefixo UTF-8 válido incompleto.

    @param dados Buffer de bytes pendentes.
    @return Quantidade de bytes a reter na cauda (`0..3`); `0` se não houver prefixo válido incompleto.
    @llmdoc Implementa as regras RFC 3629 para evitar que bytes inválidos travem o buffer de streaming (A17).
    """
    n = len(dados)
    if n == 0:
        return 0
    limite = min(3, n)
    for tam in range(1, limite + 1):
        b0 = dados[n - tam]
        if 0x80 <= b0 <= 0xBF:
            continue
        if 0xC2 <= b0 <= 0xDF:
            esperado = 2
        elif 0xE0 <= b0 <= 0xEF:
            esperado = 3
        elif 0xF0 <= b0 <= 0xF4:
            esperado = 4
        else:
            return 0
        if tam >= esperado:
            return 0
        if tam >= 2:
            b1 = dados[n - tam + 1]
            if b0 == 0xE0 and not (0xA0 <= b1 <= 0xBF):
                return 0
            if b0 == 0xED and not (0x80 <= b1 <= 0x9F):
                return 0
            if b0 == 0xF0 and not (0x90 <= b1 <= 0xBF):
                return 0
            if b0 == 0xF4 and not (0x80 <= b1 <= 0x8F):
                return 0
            if b0 not in (0xE0, 0xED, 0xF0, 0xF4) and not (0x80 <= b1 <= 0xBF):
                return 0
        if tam == 3:
            b2 = dados[n - 1]
            if not (0x80 <= b2 <= 0xBF):
                return 0
        return tam
    return 0


def _decodificar_seguro_utf8(acum: bytearray) -> str:
    """Decodifica o maior prefixo decodificável de `acum`, retendo apenas cauda UTF-8 válida incompleta.

    @param acum Buffer mutável de bytes acumulados no streaming.
    @return Texto UTF-8 decodificado (bytes inválidos substituídos por U+FFFD sem travar o buffer).
    @llmdoc Só retém 1..3 bytes no final quando formarem prefixo UTF-8 válido incompleto segundo RFC 3629 (A17).
    """
    if not acum:
        return ""
    reter = _tamanho_cauda_utf8_incompleta(acum)
    corte = len(acum) - reter
    if corte <= 0:
        return ""
    txt = bytes(acum[:corte]).decode("utf-8", errors="replace")
    del acum[:corte]
    return txt


def _json_finito(valor: Any) -> bool:
    """Verifica recursivamente se uma estrutura JSON não contém `NaN` nem `Infinity`.

    @param valor Estrutura decodificada por `json.loads`.
    @return True se todos os números forem finitos; False caso contrário.
    @llmdoc Garante que argumentos de chamada de ferramenta emitidos pelo motor sejam JSON estrito.
    """
    if isinstance(valor, float):
        return math.isfinite(valor)
    if isinstance(valor, dict):
        return all(_json_finito(v) for v in valor.values())
    if isinstance(valor, list):
        return all(_json_finito(v) for v in valor)
    return True


def _analisar_blocos_mistral5(padrao: str) -> list[dict[str, Any]]:
    """Converte `hybrid_layer_pattern` (92 subcamadas) nos 52 blocos decodificadores do checkpoint.

    @param padrao String `hybrid_layer_pattern` de `params.json`.
    @return Lista de 52 descritores `{block_idx, mixer_layer_id, mixer, ffn, ffn_layer_id}`.
    @llmdoc Espelha exatamente o mapeamento do checkpoint (`5(*)+6(E)` residem juntos em `layers.5.*`).
    """
    blocos: list[dict[str, Any]] = []
    atual: dict[str, Any] | None = None
    for idx, ch in enumerate(padrao):
        if ch in ("M", "*"):
            atual = {
                "block_idx": len(blocos),
                "mixer_layer_id": idx,
                "mixer": "gdp" if ch == "M" else "dsa",
                "ffn": "none",
                "ffn_layer_id": None,
            }
            blocos.append(atual)
        elif ch == "-":
            assert atual is not None
            atual["ffn"] = "dense"
            atual["ffn_layer_id"] = idx
        elif ch == "E":
            assert atual is not None
            atual["ffn"] = "moe"
            atual["ffn_layer_id"] = atual["mixer_layer_id"]
        else:
            raise ValueError(f"Unsupported symbol {ch!r} in hybrid_layer_pattern at {idx}")
    return blocos


@dataclass
class _BlocoPesosM5:
    """Agrupa todos os tensores GPU de um dos 52 blocos decodificadores para acesso O(1) no loop quente.

    @llmdoc Evita buscas em dicionário por string durante captura e execução do HIP Graph.
    """

    block_idx: int
    mixer: str  # "gdp" ou "dsa"
    ffn: str    # "none", "dense" ou "moe"
    gdp_idx: int = -1
    dsa_idx: int = -1

    # Wide Residual & normas da atenção
    attn_r_logit: torch.Tensor | None = None
    attn_w_logit: torch.Tensor | None = None
    attn_ret_logit: torch.Tensor | None = None
    attn_norm_w: torch.Tensor | None = None

    # GDP (quando mixer == "gdp")
    gdp_wqkv_gate_db: torch.Tensor | None = None  # [30880, 5632] fundido (gdp_wqkv_gate[30720] + gdp_w_decay_beta[160])
    gdp_wqkv_gate: torch.Tensor | None = None     # [30720, 5632] view contígua de gdp_wqkv_gate_db (120 * 256)
    gdp_w_decay_beta: torch.Tensor | None = None  # [160, 5632] view contígua de gdp_wqkv_gate_db
    gdp_conv_w: torch.Tensor | None = None      # [28160, 4]
    gdp_a_log: torch.Tensor | None = None       # [40]
    gdp_dt_bias: torch.Tensor | None = None     # [40]
    gdp_o_norm_w: torch.Tensor | None = None    # [2560]
    gdp_wo: torch.Tensor | None = None          # [5632, 2560]

    # DSA (quando mixer == "dsa")
    dsa_wqkv_idx: torch.Tensor | None = None    # [8840, 5632] fundido (dsa_wqkv[8704] + idx_wk_wp[136])
    dsa_wqkv: torch.Tensor | None = None        # [8704, 5632] view contígua de dsa_wqkv_idx (34 * 256)
    dsa_wo: torch.Tensor | None = None          # [5632, 8192]
    idx_q_ln_w: torch.Tensor | None = None      # [5632]
    idx_q_ln_b: torch.Tensor | None = None      # [5632]
    idx_wq_b: torch.Tensor | None = None        # [1024, 5632]
    idx_wk_wp: torch.Tensor | None = None       # [136, 5632] view contígua de dsa_wqkv_idx
    idx_k_ln_w: torch.Tensor | None = None      # [128]
    idx_k_ln_b: torch.Tensor | None = None      # [128]

    # Wide Residual & normas da FFN
    ffn_r_logit: torch.Tensor | None = None
    ffn_w_logit: torch.Tensor | None = None
    ffn_ret_logit: torch.Tensor | None = None
    ffn_norm_w: torch.Tensor | None = None

    # Dense FFN (quando ffn == "dense")
    dense_w1: torch.Tensor | None = None        # [22528, 5632]
    dense_w2: torch.Tensor | None = None        # [5632, 22528]

    # Shortcut Latent MoE (quando ffn == "moe")
    sc_r_logit: torch.Tensor | None = None      # [3]
    sc_norm_w: torch.Tensor | None = None       # [5632]
    moe_gate_down_w: torch.Tensor | None = None # [2048, 5632] fundido (gate[512] + down[1536])
    moe_biases: torch.Tensor | None = None      # [512] fp32
    moe_norm_w: torch.Tensor | None = None      # [1536]
    moe_up_w: torch.Tensor | None = None        # [5632, 1536]
    moe_sh_w1: torch.Tensor | None = None       # [7168, 5632]
    moe_sh_w2: torch.Tensor | None = None       # [5632, 7168]
    moe_w1_u8: torch.Tensor | None = None       # [512, 7168, 768]
    moe_s1_u8: torch.Tensor | None = None       # [512, 7168, 48]
    moe_w2_u8: torch.Tensor | None = None       # [512, 1536, 3584]
    moe_s2_u8: torch.Tensor | None = None       # [512, 1536, 224]


@dataclass
class _PesosMTPM5:
    """Agrupa os tensores GPU do cabeçote nativo `mtp_layers.0` (profundidade até 3, single-stream DSA BF16 + MoE MXFP4).

    @llmdoc Carregado opcionalmente (~6,07 GiB em HBM3E); compartilha `tok_embeddings` e `output_weight`/CABECA-PODA do trunk.
    """

    norm_e: torch.Tensor
    norm_h: torch.Tensor
    linear: torch.Tensor
    norm: torch.Tensor
    attn_norm: torch.Tensor
    dsa_wqkv: torch.Tensor
    dsa_wo: torch.Tensor
    idx_q_ln_w: torch.Tensor
    idx_q_ln_b: torch.Tensor
    idx_wq_b: torch.Tensor
    idx_wk_wp: torch.Tensor
    idx_k_ln_w: torch.Tensor
    idx_k_ln_b: torch.Tensor
    ffn_norm: torch.Tensor
    moe_biases: torch.Tensor
    moe_norm_w: torch.Tensor
    moe_up_w: torch.Tensor
    moe_sh_w1: torch.Tensor
    moe_sh_w2: torch.Tensor
    moe_w1_u8: torch.Tensor
    moe_s1_u8: torch.Tensor
    moe_w2_u8: torch.Tensor
    moe_s2_u8: torch.Tensor
    moe_gate_down_w: torch.Tensor | None = None
    dsa_wqkv_idx: torch.Tensor | None = None


class _IndiceSufixoM5:
    """Índice de sufixos O(1) em memória (4-gramas e 3-gramas) para especulação Lookup T=8 sem custo de draft.

    @llmdoc Mantém a última ocorrência de cada n-grama na sequência ativa (prompt + gerados) e propõe
            até `k_max` continuações exatas em < 10 us de CPU.
    """

    def __init__(self, ids_iniciais: list[int], vetados: tuple[int, ...] = ()) -> None:
        """Constrói o índice inicial a partir dos tokens do prompt.

        @param ids_iniciais Tokens do prompt.
        @param vetados Tokens que nunca entram numa proposta (os de imagem, num pedido com imagem).
        @return None
        @llmdoc Complexidade linear O(N) uma única vez após o prefill.
        """
        self.seq: list[int] = list(ids_iniciais)
        self._vetados = vetados
        self._tab4: dict[tuple[int, int, int, int], int] = {}
        self._tab3: dict[tuple[int, int, int], int] = {}
        self._indexar_faixa(0, len(self.seq))

    def _indexar_faixa(self, ini: int, fim: int) -> None:
        """Indexa n-gramas terminando entre `ini` e `fim - 1` (atualizando para a posição mais recente).

        @param ini Início da janela nova.
        @param fim Fim exclusivo.
        @return None
        @llmdoc Mantém apenas o índice mais recente para favorecer localidade em código e edição.
        """
        s = self.seq
        for i in range(max(3, ini), fim):
            self._tab3[(s[i - 3], s[i - 2], s[i - 1])] = i
            if i >= 4:
                self._tab4[(s[i - 4], s[i - 3], s[i - 2], s[i - 1])] = i

    def anexar(self, novos: list[int]) -> None:
        """Anexa novos tokens aceitos e atualiza o índice em O(len(novos)).

        @param novos Tokens recém-aceitos.
        @return None
        @llmdoc Chamado ao final de cada passo especulativo.
        """
        ini = len(self.seq)
        self.seq.extend(novos)
        self._indexar_faixa(ini, len(self.seq))

    def propor(self, k_max: int = 7, min_match: int = 3) -> list[int]:
        """Propõe até `k_max` tokens de continuação quando a cauda coincide com histórico anterior.

        @param k_max Máximo de tokens de draft a propor (`7` para bloco `T=8`).
        @param min_match Comprimento mínimo de continuação disponível para disparar Lookup.
        @return Lista de até `k_max` IDs de draft, ou vazia se não houver match útil.
        @llmdoc Prioriza 4-grama (alta precisão) e cai para 3-grama se não houver match de 4-grama.
        """
        s = self.seq
        n = len(s)
        if n < 5:
            return []
        pos = self._tab4.get((s[-4], s[-3], s[-2], s[-1]))
        if pos is None or pos >= n:
            pos = self._tab3.get((s[-3], s[-2], s[-1]))
        if pos is None or pos >= n:
            return []
        disp = min(k_max, n - pos)
        if disp < min_match:
            return []
        proposta = s[pos : pos + disp]
        if self._vetados:
            corte = next((i for i, t in enumerate(proposta) if t in self._vetados), disp)
            return proposta[:corte] if corte >= min_match else []
        return proposta


class _AlocadorPaginasDSAM5:
    """Alocador de páginas físicas HBM3E com Copy-on-Write (`refcount`) para DSA KV FP8 + Indexer + MTP.

    @llmdoc Mantém contagem de referência por página física (`tam_pagina = 64`), permitindo Fork H2H zero-copy
            (`compartilhar_cow`) e isolamento sob demanda de 1 única página (`isolar_pagina_cow`, `< 600 KiB` D2D)
            somente quando `refcount > 1`. A lista interna `_livres` é compartilhada diretamente como
            `MotorMistral5MI350._paginas_livres` para telemetria coerente em tempo real.
    """

    def __init__(
        self,
        num_paginas: int,
        *,
        tam_pagina: int = TAMANHO_PAGINA_KV_M5,
        pagina_reservada: int = 0,
    ) -> None:
        """Inicializa o pool de páginas físicas com contagem de referência.

        @param num_paginas Quantidade total de páginas físicas no pool HBM3E.
        @param tam_pagina Tokens por página (`64`).
        @param pagina_reservada Índice físico reservado exclusivamente para captura HIP Graph (nunca liberado).
        @return None
        @llmdoc A página reservada nasce com `refcount = 1` e fora de `_livres`.
        """
        self.num_paginas = int(num_paginas)
        self.tam_pagina = int(tam_pagina)
        self.pagina_reservada = int(pagina_reservada)
        self._refcount: list[int] = [0] * self.num_paginas
        self._livres: list[int] = [p for p in range(self.num_paginas) if p != self.pagina_reservada]
        if 0 <= self.pagina_reservada < self.num_paginas:
            self._refcount[self.pagina_reservada] = 1
        self._cow_forks: int = 0
        self._cow_isolamentos: int = 0

    def alocar(self, n: int) -> list[int]:
        """Reserva `n` páginas livres com `refcount = 1`.

        @param n Quantidade de páginas físicas solicitadas.
        @return Lista de `n` IDs físicos de página.
        @throws RuntimeError Se não houver páginas livres suficientes.
        @llmdoc Complexidade O(n); deve ser chamada sob trava do motor.
        """
        if n <= 0:
            return []
        if len(self._livres) < n:
            raise RuntimeError(f"DSA KV pool exhausted: need {n}, free {len(self._livres)}")
        pags = self._livres[-n:]
        del self._livres[-n:]
        for p in pags:
            self._refcount[p] = 1
        return pags

    def liberar(self, pags: list[int]) -> None:
        """Decrementa `refcount` de cada página em `pags`, devolvendo ao pool livre as que atingirem `0`.

        @param pags Lista de IDs físicos de página.
        @return None
        @llmdoc Ignora com segurança `pagina_reservada` e nunca decrementa abaixo de `0`.
        """
        for p in pags:
            if p == self.pagina_reservada or not (0 <= p < self.num_paginas):
                continue
            rc = self._refcount[p]
            if rc <= 0:
                continue
            rc -= 1
            self._refcount[p] = rc
            if rc == 0:
                self._livres.append(p)

    def refcount(self, pag: int) -> int:
        """Consulta a contagem de referência atual de uma página física.

        @param pag Índice físico da página.
        @return Contagem de referência (`>= 0`).
        @llmdoc Usado antes de escritas em página parcialmente preenchida para decidir isolamento CoW.
        """
        return self._refcount[pag] if (0 <= pag < self.num_paginas) else 0

    def isolar_pagina_cow(
        self,
        pag: int,
        dsa_kv_cache: list[torch.Tensor],
        dsa_idx_cache: list[torch.Tensor],
        mtp_k_cache: torch.Tensor | None = None,
        mtp_v_cache: torch.Tensor | None = None,
        mtp_idx_cache: torch.Tensor | None = None,
    ) -> int:
        """Isola 1 página física compartilhada (`refcount > 1`) copiando apenas essa página em HBM3E.

        @param pag Página física a escrever.
        @param dsa_kv_cache Lista dos 12 caches KV FP8 DSA (`[num_pags, 64, 528]`).
        @param dsa_idx_cache Lista dos 12 caches de indexador FP8 DSA (`[num_pags, 64, 132]`).
        @param mtp_k_cache Cache K BF16 opcional do MTP (`[num_pags, 64, 256]`).
        @param mtp_v_cache Cache V BF16 opcional do MTP (`[num_pags, 64, 256]`).
        @param mtp_idx_cache Cache de indexador FP8 opcional do MTP (`[num_pags, 64, 132]`).
        @return ID físico exclusivo (`pag` se já tinha `refcount <= 1`, ou nova página alocada).
        @llmdoc Copia < 600 KiB em HBM3E somente quando a página realmente possui múltiplos leitores.
        """
        if self._refcount[pag] <= 1:
            return pag
        nova = self.alocar(1)[0]
        for di in range(len(dsa_kv_cache)):
            dsa_kv_cache[di][nova].copy_(dsa_kv_cache[di][pag], non_blocking=True)
            dsa_idx_cache[di][nova].copy_(dsa_idx_cache[di][pag], non_blocking=True)
        if mtp_k_cache is not None and mtp_v_cache is not None and mtp_idx_cache is not None:
            mtp_k_cache[nova].copy_(mtp_k_cache[pag], non_blocking=True)
            mtp_v_cache[nova].copy_(mtp_v_cache[pag], non_blocking=True)
            mtp_idx_cache[nova].copy_(mtp_idx_cache[pag], non_blocking=True)
        self._refcount[pag] -= 1
        self._cow_isolamentos += 1
        return nova


@dataclass
class _TrabalhoM5:
    """Descritor de uma requisição submetida ao escalonador contínuo nativo do Mistral 5.

    @llmdoc Isola o estado por vaga da thread de streaming do cliente via `fila_saida` e `cancelado`,
            permitindo Continuous Batching real (`B = 1..8`) sem bloquear a GPU em sockets lentos.
    """

    req_id: int
    ids_entrada: list[int]
    max_tokens: int
    temperatura: float
    top_p: float
    top_k: int
    presence_penalty: float
    parar_em_eos: bool
    modo_spec: str
    mtp_profundidade: int
    usar_radix: bool
    min_p: float = 0.0
    fila_saida: queue.Queue[dict[str, Any] | None] = field(default_factory=queue.Queue)
    cancelado: threading.Event = field(default_factory=threading.Event)
    vaga: int = -1
    paginas: list[int] = field(default_factory=list)
    bt_gpu: torch.Tensor | None = None
    gerados: list[int] = field(default_factory=list)
    vistos: set[int] = field(default_factory=set)
    pos_cur: int = 0
    pos_radix: int = 0
    t_criacao: float = field(default_factory=time.perf_counter)
    t_ttft_ms: float = 0.0
    t_dec0: float = 0.0
    passos_decode: int = 0
    passos_mtp: int = 0
    passos_lookup: int = 0
    toks_aceitos_total: int = 0
    drafts_propostos_total: int = 0
    indice_lookup: _IndiceSufixoM5 | None = None
    usar_mtp: bool = False
    usar_lookup: bool = False
    greedy_poda: bool = False
    prof_mtp: int = 3
    prof_mtp_atual: int = 3
    prof_mtp_max: int = 3
    mtp_adaptativo: bool = False
    al_janela: deque[int] = field(default_factory=lambda: deque(maxlen=8))
    toks_acc_mtp: list[int] = field(default_factory=list)
    h_acc_mtp: torch.Tensor | None = None
    pos_mtp_ini: int = 0
    lookup_falhas_consec: int = 0
    lookup_cooldown: int = 0
    prefill_finito: torch.Tensor | None = None
    concluido: bool = False
    controle: ControleSaida | None = None
    passo_unico: bool = False  # True quando todo token passa pelo controle; False com só o orçamento de raciocínio
    tokens_observados: int = 0  # quantos de `gerados` o controle já conhece
    passo_sozinho: bool = False  # pedido com semente: nada na conta dele pode depender das outras vagas
    imagens: ImagensPromptMistral | None = None
    pos_puro_radix: int = 0
    ultimo_ckpt_pos: int = 0
    uid_cow_t2: str = ""
    pos_cow_t2: int = 0
    tag_intra_t2: str = ""
    eh_dono_linhagem_t2: bool = False
    bi_claim_pendente_t2: int = -1
    ramo_pendente_gravacao_t2: tuple[str, int, bytes] | None = None
    max_pos_salva_t2: int = 0
    tem_ckpt_em_conferencia: bool = False
    pos_fim_pensar_dec: int = -1
    salvou_pos_pensar_dec: bool = False
    bloqueou_ckpt_decode: bool = False
    pos_snap_rolante_dec: int = 0

    @property
    def ids_radix(self) -> list[int]:
        """Tokens do prompt como chave do cache de prefixo: com imagem, cada `[IMG]` leva o conteúdo dela."""
        return self.ids_entrada if self.imagens is None else self.imagens.ids_cache


@dataclass
class _PrefillEmCursoM5:
    """Estado de um prefill em chunks preemptivo em execução no escalonador contínuo.

    @llmdoc Permite intercalar chunks `<= 2048` com rajadas de decode quando há requisições ativas,
            usando chunks de `8192` (`_prefill_chunk_max`) quando a GPU está ociosa.
    """

    trabalho: _TrabalhoM5
    pos: int
    pos_ck_alvo: int
    h_last: torch.Tensor | None = None
    canonico_radix: bool = False
    pos_puro_radix: int = 0


@dataclass
class _VooM5:
    """Descritor de um passo GPU em voo para Overlap Host-GPU duplo-buffer (`pp_idx` em `{0, 1}`).

    @llmdoc Associa o evento HIP do passo lançado ao par de buffers pinned D2H `[pp_idx]`, permitindo
            publicar tokens do passo anterior enquanto a GPU executa o passo seguinte sem bolhas.
    """

    modo: str
    pp_idx: int
    trabalhos: list[_TrabalhoM5]
    T_exec: int
    lim_passos: list[int]
    evento: torch.cuda.Event
    origens: list[str]
    passo_t0: float


class MotorMistral5MI350:
    """Motor residente CDNA4 (`gfx950`) para Mistral 5 Flash MXFP4 (422B-A24B).

    @llmdoc Implementa carregamento paralelo em HBM3E, especulação exata (`δ=0`), HIP Graph
            no decode, cache KV paginado FP8 + indexador DSA + CABECA-PODA INT8 0-ULP e contrato
            IPC de streaming para `worker_daemon.py`.
    """

    _vocabulario_controle: VocabularioControle | None = None
    _ha_controle: bool = False  # alguma vaga ativa tem controle de saída; só a thread do escalonador lê e escreve
    _visao: TorreVisualMistral | None = None

    def __init__(
        self,
        pasta_modelo: str | Path,
        pasta_core: str | Path,
        *,
        contexto_maximo: int = 131072,
        vagas: int = 8,
        usar_hip_graph: bool = True,
        usar_poda2: bool = True,
        carregar_mtp: bool = True,
    ) -> None:
        """Inicializa pesos, pools de cache paginado, sombra CABECA-PODA e grafos HIP na MI350X.

        @param pasta_modelo Diretório com `params.json`, `tekken.json` e os 13 shards safetensors.
        @param pasta_core Diretório contendo `mistral5.so`.
        @param contexto_maximo Contexto máximo por vaga em tokens.
        @param vagas Número de vagas simultâneas (`1..8`).
        @param usar_hip_graph Habilita captura/replay de HIP Graph no decode.
        @param usar_poda2 Habilita CABECA-PODA INT8 0-ULP na cabeça LM (`V=262.144`).
        @param carregar_mtp Quando True, carrega também os pesos `mtp_layers.0` (~6,07 GiB adicionais).
        @llmdoc Falha explicitamente caso algum tensor esperado ou `mistral5.so` esteja ausente.
        """
        t_boot = time.perf_counter()
        self.pasta_modelo = Path(pasta_modelo)
        self.pasta_core = Path(pasta_core)
        self.device = torch.device("cuda:0")
        self.contexto_maximo = int(contexto_maximo)
        self.vagas = max(1, min(8, int(vagas)))
        self.usar_hip_graph = bool(usar_hip_graph)
        self.usar_poda2 = bool(usar_poda2)
        self.carregar_mtp = bool(carregar_mtp)
        self.tam_pagina = TAMANHO_PAGINA_KV_M5
        self._lock = threading.RLock()
        self._vagas_livres: list[int] = list(range(self.vagas))
        self._posicoes_vagas: list[int] = [0] * self.vagas
        self._ultima_vaga_bt0: int = -1

        self.params = json.loads((self.pasta_modelo / "params.json").read_text(encoding="utf-8"))
        self.eps = float(self.params.get("norm_eps", 1e-5))
        self.idx_eps = float((self.params.get("dsa") or {}).get("norm_eps", 1e-6))
        self.max_forget = float(self.params["residual"]["wide_residual"]["retention"]["max_forget"])
        self.routed_scale = float(self.params["moe"]["routed_scale"])
        self.clamp_scale = float(self.params.get("squared_relu_tanh_clamp_scale", 16.0))
        self.gdp_lower_bound = float(self.params["gdp"]["decay"]["lower_bound"])
        self.dsa_topk = int((self.params.get("dsa") or {}).get("topk", DSA_TOPK_M5))

        self.tokenizador = TokenizadorTekkenV15(self.pasta_modelo)
        self._vocabulario_controle = VocabularioControle.de_tekken(self.tokenizador)
        self.lib = carregar_biblioteca("mistral5", self.pasta_core)
        _vp, _f32, _i32 = ctypes.c_void_p, ctypes.c_float, ctypes.c_int
        fn_add2_rn = getattr(self.lib, "mk_m5_add2_rmsnorm_bf16", None)
        if fn_add2_rn is not None and getattr(fn_add2_rn, "argtypes", None) is None and hasattr(fn_add2_rn, "restype"):
            fn_add2_rn.argtypes = [_vp, _vp, _vp, _vp, _vp, _f32, _i32, _i32, _vp]
            fn_add2_rn.restype = _i32
        fn_topk_arv = getattr(self.lib, "mk_m5_dsa_topk_seq_arvore_f32", None)
        if fn_topk_arv is not None and getattr(fn_topk_arv, "argtypes", None) is None and hasattr(fn_topk_arv, "restype"):
            fn_topk_arv.argtypes = [_vp, _vp, _vp, _vp, _vp, _i32, _i32, _i32, _i32, _i32, _vp]
            fn_topk_arv.restype = _i32
        self._fn_dsa_topk_seq_arvore = _simbolo_ctypes(self.lib, "mk_m5_dsa_topk_seq_arvore_f32")

        for _nome_fn, _args_fn in (
            ("mk_m5_gemv_bf16_f32_nt", [_vp, _vp, _vp, _i32, _i32, _vp]),
            ("mk_m5_gemm_bf16_f32_nt", [_vp, _vp, _vp, _i32, _i32, _i32, _vp]),
            ("mk_m5_gemm_bf16_gate_down_1launch_nt", [_vp] * 6 + [_i32, _vp]),
            ("mk_m5_gemm_bf16_fast_m16_sk_1launch_nt", [_vp] * 5 + [_i32] * 5 + [_f32, _vp]),
            ("mk_m5_gemm_bf16_fast_m32_sk_1launch_nt", [_vp] * 5 + [_i32] * 5 + [_f32, _vp]),
            ("mk_m5_moe_rotear_agrupar_1launch", [_vp] * 9 + [_f32, _i32, _vp]),
            ("mk_m5_gdp_completo_strided_4cta_bf16", [_vp] * 11 + [_i32, _i32, _f32, _f32, _vp]),
            ("mk_m5_gdp_spec_strided_4cta_bf16", [_vp] * 13 + [_i32, _i32, _f32, _f32, _vp]),
        ):
            _fn_cand = getattr(self.lib, _nome_fn, None)
            if _fn_cand is not None and getattr(_fn_cand, "argtypes", None) is None and hasattr(_fn_cand, "restype"):
                _fn_cand.argtypes = _args_fn
                _fn_cand.restype = _i32

        self._ultimo_snap_gdp_vaga: dict[int, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        self._ultimo_snap_gdp_vaga_multi: dict[int, list[tuple[list[torch.Tensor], list[torch.Tensor]]]] = {}
        self._slot_por_snap_S_id: dict[int, int] = {}

        self._prefill_chunk_max = PREFILL_CHUNK_MAX_PADRAO_M5
        self._batch_mtp3_max_b = 4
        self._ema_acc_lote_b5: float = 0.55
        self._t_lote_b5_ativo: int = 2
        self._cooldown_t_lote_b5: int = 0
        self._mtp_prof_max = 7

        self._carregar_pesos_hbm3e()
        self._alocar_caches_e_scratch()
        self._preparador_midias = PreparadorMidiasMistral(limite_tokens=self.contexto_maximo)
        self._carregar_visao()

        self._grafos_decode: dict[tuple[Any, ...], tuple[torch.cuda.CUDAGraph, dict[str, torch.Tensor]]] = {}
        self._radix_prefixos: dict[tuple[int, bytes], dict[str, Any]] = {}
        self._radix_max_bytes = RADIX_MAX_BYTES_PADRAO_M5
        self._ultimo_hit_radix_pos_puro: int = 0
        self._ultimo_hit_radix_uid_cow: str = ""
        self._ultimo_hit_radix_pos_cow: int = 0
        self._ultimo_hit_radix_tag_intra: str = ""
        self._seq_linhagem_t2: int = 0
        self._ramos_linhagem_t2: OrderedDict[tuple[str, int, bytes], int] = OrderedDict()
        self._snap_rolante_dec_cpu: dict[int, dict[str, Any]] = {}
        self._cache_ids_ckpt_decode: tuple[Any, int, frozenset[int]] | None = None
        self._fechado = False
        self._recursos_limpos = False
        self._erro_fatal_escalonador: BaseException | None = None

        # Os pesos texto+MTP (HBM3E) e a torre visual já foram carregados e o Mistral 5 não mantém tabelas PLE em RAM:
        # destina 88% da RAM livre acima da reserva de 24 GiB ao Tier-2 (~188 GiB na MI350X de 251 GiB), impedindo
        # expulsão prematura de prefixos quando 16+ agentes longos disputam as 8 vagas de execução com RAM ainda disponível.
        self._perfil_host: PerfilRecursosHost | None = None
        self._cache_tier2: CachePrefixoTier2RAM | None = None
        self._perfil_host = PerfilRecursosHost.detectar(
            reserva_ram_gb=RESERVA_RAM_HOST_TIER2_M5_GB,
            fracao_ram_cache=FRACAO_RAM_CACHE_TIER2_M5,
        )
        orcamento_t2 = (
            self._perfil_host.orcamento_cache_ram_bytes or self._radix_max_bytes
        )
        self._cache_tier2 = CachePrefixoTier2RAM(
            orcamento_t2,
            usar_pinned=True,
            bloco_paginas_kv=16,
            tokens_por_pagina=self.tam_pagina,
            torch_mod=torch,
        )
        # Depois da carga, só o escalonador ocioso (ou falta de reserva abaixo do teto) aloca novos slabs fixados.
        perfil_reserva_t2 = PerfilRecursosHost.detectar(
            reserva_ram_gb=RESERVA_RAM_HOST_TIER2_M5_GB,
            fracao_ram_cache=FRACAO_RAM_CACHE_TIER2_M5,
        )
        print(f"[mistral5] {self._cache_tier2.reservar_na_carga(perfil_reserva_t2)}", flush=True)

        self._metricas_radix = {
            "hits": 0,
            "misses": 0,
            "tokens_reusados": 0,
            "tokens_reaproveitados_total": 0,
            "acertos_prefixo": 0,
            "paginas_livres": len(self._paginas_livres),
            "paginas_totais": self._num_paginas_kv,
            "radix_bytes": 0,
            "radix_max_bytes": self._radix_max_bytes,
            "radix_entradas": 0,
        }
        self._cache_tier2.reservar_estagio_restauracao()
        if self.carregar_mtp and self._mtp is not None:
            self._construir_sombra_poda2_i4_se_couber()

        # Escalonador contínuo nativo + estado de overlap duplo-buffer Host-GPU
        self._fila_trabalhos: deque[_TrabalhoM5] = deque()
        self._cond_escalonador = threading.Condition(threading.Lock())
        self._seq_req_id = 0
        self._voo_m5: _VooM5 | None = None
        self._ev_kv_tier2_por_vaga: dict[int, Any] = {}
        self._pp_prox: int = 0
        self._lote_assinatura_ativa: tuple[int, ...] = ()
        self._lote_em_mtp: bool = False
        self._lote_t_spec_ativo: int = 1
        self._precapturar_grafos_boot()
        self._aquecer_prefill()
        limitar_alocador_torch()
        self._sonda_gpu_ociosa = SondaFilaGPUOciosa()
        self._thread_escalonador: threading.Thread | None = None
        self._thread_escalonador = threading.Thread(
            target=self._loop_escalonador_m5,
            name="mistral5-scheduler",
            daemon=True,
        )
        self._thread_escalonador.start()

        free_b, tot_b = torch.cuda.mem_get_info()
        t2_gib = self._cache_tier2._orcamento_bytes / 1024**3
        print(
            f"[mistral5] Boot complete in {time.perf_counter() - t_boot:.1f}s | "
            f"vagas={self.vagas} ctx={self.contexto_maximo} pages={self._num_paginas_kv} "
            f"({self._num_paginas_kv * self.tam_pagina:,} tok pool) | "
            f"chunk={self._prefill_chunk_max} M_max={self._m_max_scratch} "
            f"batch_mtp3_max_b={self._batch_mtp3_max_b} tier2={t2_gib:.1f}GiB "
            f"cb={'on'} | "
            f"HBM={(tot_b - free_b) / 1024**3:.2f}/{tot_b / 1024**3:.2f} GiB",
            flush=True,
        )

    @contextlib.contextmanager
    def _captura_grafo(self, grafo: torch.cuda.CUDAGraph) -> Iterator[None]:
        """Captura em `grafo` os kernels lançados no bloco `with`, em stream próprio.

        @param grafo Grafo HIP vazio que recebe a captura.
        @return Gerenciador de contexto sem valor.
        @llmdoc Equivale a `torch.cuda.graph`, sem o `torch.cuda.empty_cache()` da entrada: depois da carga o motor não
                devolve HBM, nem quando um pedido exige um grafo que a pré-captura não cobriu.
        """
        torch.cuda.synchronize()
        with torch.cuda.stream(self._stream_captura):
            grafo.capture_begin(capture_error_mode="global")
            try:
                yield
            finally:
                grafo.capture_end()

    @torch.no_grad()
    def _aquecer_prefill(self) -> None:
        """Roda um prefill do maior chunk na carga para reservar o que as bibliotecas alocam no primeiro uso.

        @return None
        @llmdoc Cobre o workspace do hipBLASLt, os snapshots GDP e a cabeça do MTP, com checkpoint
                intra-chunk. Usa a vaga 0 e páginas temporárias; zera os estados ao final. A torre visual roda antes com a
                maior imagem, uma faixa e uma de 1 token, para a memória da atenção também nascer aqui.
        """
        if self._visao is not None:
            lado = self._visao.cfg.patches_por_lado // self._visao.cfg.juncao
            self._visao.codificar(
                [
                    ImagemMistral(h, w, torch.zeros((4 * h * w, 588), dtype=torch.bfloat16), b"")
                    for h, w in ((lado, lado), (1, lado), (1, 1))
                ],
                self._mem_arena_prefill,
            )
        n = self._prefill_chunk_max
        paginas = self._alocar_paginas_seq((n + self.tam_pagina - 1) // self.tam_pagina)
        h = self._prefill_chunk_vaga(0, [1] * n, paginas, 0, snap_gdp_em_offset=n - self.tam_pagina)
        self._prefill_mtp_chunk([1] * n, h, paginas, 0)
        torch.cuda.synchronize()
        self._ultimo_snap_gdp_vaga.clear()
        self._ultimo_snap_gdp_vaga_multi.clear()
        self._slot_por_snap_S_id.clear()
        self._zerar_estados_vaga(0)
        self._liberar_paginas_seq(paginas)

    def _carregar_visao(self) -> None:
        """Carrega a torre visual em RAM fixada e reserva ali os vetores das imagens do prefill em curso.

        @return None
        @throws RuntimeError Se a arena do prefill não comportar a maior passada da torre.
        @llmdoc A torre não ocupa HBM própria: os pesos (3,16 GiB) ficam na RAM e sobem um bloco por vez para a arena do
                prefill, que está livre entre dois chunks. Assim, vagas, contexto e páginas KV são os mesmos de antes em
                todos os perfis. A maior passada tem um chunk de tokens `[IMG]`, o token seguinte (que o MTP lê) e o resto
                das imagens cortadas nas duas pontas.
        """
        cfg = ConfigVisaoMistral.de_params(self.params)
        if cfg is None:
            return
        t0 = time.perf_counter()
        maior_imagem = (cfg.patches_por_lado // cfg.juncao) ** 2
        max_tokens = self._prefill_chunk_max + 1 + 2 * (maior_imagem - 1)
        self._visao = TorreVisualMistral(cfg, self.pasta_modelo, self.device)
        precisa = self._visao.bytes_area(max_tokens)
        if precisa > self._mem_arena_prefill.numel():
            raise RuntimeError(f"Vision needs {precisa} bytes, prefill arena has {self._mem_arena_prefill.numel()}")
        self._vetores_imagem = torch.empty((max_tokens, DIM_OCULTA_M5), dtype=torch.bfloat16, pin_memory=True)
        # Prompt dono de `_vetores_imagem` e a faixa de linhas da tabela dele que está ali, a partir da linha 0.
        self._vetores_imagem_faixa: tuple[ImagensPromptMistral | None, int, int] = (None, 0, 0)
        print(
            f"[mistral5] Vision tower loaded in {time.perf_counter() - t0:.1f}s "
            f"({self._visao.bytes_pesos / 1024**3:.2f} GiB in host RAM, no HBM reserved)",
            flush=True,
        )

    @torch.no_grad()
    def _garantir_vetores_imagem(self, imagens: ImagensPromptMistral, ini: int, fim: int) -> None:
        """Codifica as imagens que aparecem nas posições `[ini, fim)` do prompt e ainda não têm vetores prontos.

        @param imagens Imagens do pedido.
        @param ini Primeira posição que o prefill vai ler.
        @param fim Fim exclusivo, já com o token seguinte ao chunk, que o MTP lê.
        @return None
        @llmdoc Usa a arena do prefill: chamar sempre antes do chunk, nunca no meio dele. Imagem que o cache de prefixo já
                cobre não passa por aqui. A que atravessa dois chunks guarda os vetores na RAM e não é codificada de novo, mesmo
                que um pedido curto com imagem seja lido entre os dois: os vetores dela esperam em `imagem_cortada`.
        """
        a, b = imagens.linhas(ini, fim)
        if a == b:
            return
        imagens.linhas_lidas = imagens.linhas(ini, fim - 1)[1]
        dono, tem_ini, tem_fim = self._vetores_imagem_faixa
        if dono is not None and dono is not imagens and dono.linhas_lidas < int(dono.inicios[-1]):
            corte = int(dono.inicios[dono.indices_imagens(tem_fim - 1, tem_fim)[0]])
            torch.cuda.synchronize()
            dono.imagem_cortada = (corte, tem_fim, self._vetores_imagem[corte - tem_ini : tem_fim - tem_ini].clone())
        if dono is not imagens and imagens.imagem_cortada is not None:
            tem_ini, tem_fim, vetores = imagens.imagem_cortada
            torch.cuda.synchronize()
            self._vetores_imagem[: tem_fim - tem_ini] = vetores
            imagens.imagem_cortada = None
            dono = imagens
            self._vetores_imagem_faixa = (dono, tem_ini, tem_fim)
        if dono is imagens and tem_ini <= a and b <= tem_fim:
            return
        i, j = imagens.indices_imagens(a, b)
        novo_ini, novo_fim = int(imagens.inicios[i]), int(imagens.inicios[j])
        guardadas = 0
        if dono is imagens and tem_ini <= novo_ini < tem_fim:
            guardadas = tem_fim - novo_ini
            torch.cuda.synchronize()
            self._vetores_imagem[:guardadas] = self._vetores_imagem[novo_ini - tem_ini : tem_fim - tem_ini].clone()
            i = imagens.indices_imagens(tem_fim, novo_fim)[0]
        self._vetores_imagem_faixa = (None, 0, 0)
        vetores = self._visao.codificar(imagens.imagens[i:j], self._mem_arena_prefill)
        self._vetores_imagem[guardadas : guardadas + vetores.shape[0]].copy_(vetores, non_blocking=True)
        self._vetores_imagem_faixa = (imagens, novo_ini, novo_fim)

    def _injetar_imagens(self, imagens: ImagensPromptMistral, pos_ini: int, entradas: torch.Tensor) -> None:
        """Escreve os vetores das imagens por cima dos embeddings dos tokens `[IMG]`.

        @param imagens Imagens do pedido, com os vetores garantidos para estas posições.
        @param pos_ini Posição do prompt da primeira linha de `entradas`.
        @param entradas Embeddings BF16 `[L, 5632]`, alterados no lugar.
        @return None
        @llmdoc Passa pelo `mixer_out` da arena, que não está em uso nem no começo do chunk nem no prefill do MTP.
        """
        a, b = imagens.linhas(pos_ini, pos_ini + entradas.shape[0])
        if a == b:
            return
        base = self._vetores_imagem_faixa[1]
        vetores = self._arena_prefill["mixer_out"][: b - a]
        vetores.copy_(self._vetores_imagem[a - base : b - base], non_blocking=True)
        alvo = torch.from_numpy(imagens.posicoes[a:b] - pos_ini).to(self.device)
        entradas.index_copy_(0, alvo, vetores)

    def _stream_ptr(self) -> int:
        """Retorna o ponteiro bruto do stream HIP corrente.

        @return Endereço inteiro do `hipStream_t` atual.
        @llmdoc Usado em todas as chamadas `ctypes` para `mistral5.so` (incluindo captura HIP Graph).
        """
        return int(torch.cuda.current_stream().cuda_stream)

    def _carregar_pesos_hbm3e(self) -> None:
        """Carrega os 13 shards safetensors diretamente em HBM3E e empilha projeções fundidas.

        @return None
        @llmdoc Pula os 276 tensores visuais (`3,16 GiB`), que `_carregar_visao` põe na RAM, e, opcionalmente, os pesos MTP (`6,07 GiB`),
                liberando ~50–56 GiB de HBM3E para KV paginado FP8, sombra CABECA-PODA e HIP Graphs.
        """
        t0 = time.perf_counter()
        descritores = _analisar_blocos_mistral5(self.params["hybrid_layer_pattern"])
        shards = sorted(glob.glob(str(self.pasta_modelo / "consolidated-*.safetensors")))
        if not shards:
            raise FileNotFoundError(f"No consolidated-*.safetensors found in {self.pasta_modelo}")

        # Pré-aloca tensores empilhados de especialistas [512, N, K/2] e [512, N, K/32]
        moe_lids = [d["ffn_layer_id"] for d in descritores if d["ffn"] == "moe"]
        exp_map: dict[str, dict[str, torch.Tensor]] = {}
        for lid in moe_lids:
            exp_map[f"layers.{lid}"] = {
                "w1_w": torch.empty((NUM_ESPECIALISTAS_M5, OCULTO_MOE_M5, LATENTE_MOE_M5 // 2), dtype=torch.uint8, device=self.device),
                "w1_s": torch.empty((NUM_ESPECIALISTAS_M5, OCULTO_MOE_M5, LATENTE_MOE_M5 // 32), dtype=torch.uint8, device=self.device),
                "w2_w": torch.empty((NUM_ESPECIALISTAS_M5, LATENTE_MOE_M5, OCULTO_MOE_M5 // 2), dtype=torch.uint8, device=self.device),
                "w2_s": torch.empty((NUM_ESPECIALISTAS_M5, LATENTE_MOE_M5, OCULTO_MOE_M5 // 32), dtype=torch.uint8, device=self.device),
            }
        if self.carregar_mtp:
            exp_map["mtp_layers.0"] = {
                "w1_w": torch.empty((NUM_ESPECIALISTAS_M5, OCULTO_MOE_M5, LATENTE_MOE_M5 // 2), dtype=torch.uint8, device=self.device),
                "w1_s": torch.empty((NUM_ESPECIALISTAS_M5, OCULTO_MOE_M5, LATENTE_MOE_M5 // 32), dtype=torch.uint8, device=self.device),
                "w2_w": torch.empty((NUM_ESPECIALISTAS_M5, LATENTE_MOE_M5, OCULTO_MOE_M5 // 2), dtype=torch.uint8, device=self.device),
                "w2_s": torch.empty((NUM_ESPECIALISTAS_M5, LATENTE_MOE_M5, OCULTO_MOE_M5 // 32), dtype=torch.uint8, device=self.device),
            }

        brutos: dict[str, torch.Tensor] = {}
        contagem_exp: dict[str, set[tuple[int, str]]] = {k: set() for k in exp_map}

        def _carregar_shard(sp: str) -> tuple[dict[str, torch.Tensor], list[tuple[str, int, str]]]:
            loc: dict[str, torch.Tensor] = {}
            exp_vistos: list[tuple[str, int, str]] = []
            with safe_open(sp, framework="pt", device="cuda:0") as f:
                for k in f.keys():
                    if k.startswith(PREFIXOS_PESOS_VISUAIS_M5):
                        continue
                    if not self.carregar_mtp and (k.startswith("mtp_") or k.startswith("mtp_layers.")):
                        continue
                    if ".experts." in k:
                        prefix, rest = k.split(".experts.", 1)
                        parts = rest.split(".")
                        if prefix not in exp_map or len(parts) < 3:
                            raise RuntimeError(f"Unexpected expert tensor key in checkpoint: {k}")
                        eid = int(parts[0])
                        if not (0 <= eid < NUM_ESPECIALISTAS_M5):
                            raise RuntimeError(
                                f"Expert id {eid} out of range [0, {NUM_ESPECIALISTAS_M5}) in key {k}"
                            )
                        wn = parts[1]
                        kd = "w" if parts[2] == "weight" else "s"
                        chave_sub = f"{wn}_{kd}"
                        if chave_sub not in exp_map[prefix]:
                            raise RuntimeError(f"Unexpected expert sub-tensor {chave_sub!r} in key {k}")
                        exp_map[prefix][chave_sub][eid].copy_(f.get_tensor(k))
                        exp_vistos.append((prefix, eid, chave_sub))
                    else:
                        loc[k] = f.get_tensor(k)
            return loc, exp_vistos

        # 4 threads para paralelizar leitura NVMe + DMA direto cuda:0 sem disputar lock excessivamente
        with ThreadPoolExecutor(max_workers=4) as pool:
            for loc, exp_vistos in pool.map(_carregar_shard, shards):
                brutos.update(loc)
                for prefix, eid, chave_sub in exp_vistos:
                    contagem_exp[prefix].add((eid, chave_sub))
        torch.cuda.synchronize()

        esperado_exp = NUM_ESPECIALISTAS_M5 * 4
        for lid in moe_lids:
            prefix_l = f"layers.{lid}"
            carregados = len(contagem_exp[prefix_l])
            if carregados != esperado_exp:
                raise RuntimeError(
                    f"Incomplete MoE expert tensors for {prefix_l}: loaded {carregados}/{esperado_exp}"
                )

        self.tok_embeddings = brutos.pop("tok_embeddings.weight")
        self.output_weight = brutos.pop("output.weight")
        self.norm_weight = brutos.pop("norm.weight")
        self.wide_readout_logit = brutos.pop("wide_residual_readout.read_logit")

        # Monta os 52 blocos empilhando projeções irmãs e liberando imediatamente os originais
        self.blocos: list[_BlocoPesosM5] = []
        n_gdp = 0
        n_dsa = 0
        for d in descritores:
            bi = d["block_idx"]
            mlid = d["mixer_layer_id"]
            flid = d["ffn_layer_id"]
            mp = f"layers.{mlid}"

            bl = _BlocoPesosM5(block_idx=bi, mixer=d["mixer"], ffn=d["ffn"])
            bl.attn_r_logit = brutos.pop(f"{mp}.attention_connection.reader.read_logit")
            bl.attn_w_logit = brutos.pop(f"{mp}.attention_connection.writer.write_logit")
            bl.attn_ret_logit = brutos.pop(f"{mp}.attention_connection.writer.discount.retention_logit")
            bl.attn_norm_w = brutos.pop(f"{mp}.attention_norm.weight")

            if d["mixer"] == "gdp":
                bl.gdp_idx = n_gdp
                n_gdp += 1
                p = f"{mp}.attention"
                bl.gdp_wqkv_gate_db = torch.cat([
                    brutos.pop(f"{p}.wq.weight"),
                    brutos.pop(f"{p}.wk.weight"),
                    brutos.pop(f"{p}.wv.weight"),
                    brutos.pop(f"{p}.wo_gate.weight"),
                    brutos.pop(f"{p}.w_decay.weight"),
                    brutos.pop(f"{p}.w_beta.weight"),
                ], dim=0).contiguous()
                bl.gdp_wqkv_gate = bl.gdp_wqkv_gate_db[:30720]
                bl.gdp_w_decay_beta = bl.gdp_wqkv_gate_db[30720:]
                bl.gdp_conv_w = torch.cat([
                    brutos.pop(f"{p}.q_conv1d.weight"),
                    brutos.pop(f"{p}.k_conv1d.weight"),
                    brutos.pop(f"{p}.v_conv1d.weight"),
                ], dim=0).contiguous()
                bl.gdp_a_log = brutos.pop(f"{p}.decay.A_log")
                bl.gdp_dt_bias = brutos.pop(f"{p}.decay.dt_bias")
                bl.gdp_o_norm_w = brutos.pop(f"{p}.o_norm.weight")
                bl.gdp_wo = brutos.pop(f"{p}.wo.weight")
            else:
                bl.dsa_idx = n_dsa
                n_dsa += 1
                p = f"{mp}.attention"
                bl.dsa_wqkv_idx = torch.cat([
                    brutos.pop(f"{p}.wq.weight"),
                    brutos.pop(f"{p}.wk.weight"),
                    brutos.pop(f"{p}.wv.weight"),
                    brutos.pop(f"{p}.indexer.wk.weight"),
                    brutos.pop(f"{p}.indexer.weights_proj.weight"),
                ], dim=0).contiguous()
                bl.dsa_wqkv = bl.dsa_wqkv_idx[:8704]
                bl.idx_wk_wp = bl.dsa_wqkv_idx[8704:]
                bl.dsa_wo = brutos.pop(f"{p}.wo.weight")
                bl.idx_q_ln_w = brutos.pop(f"{p}.indexer.q_input_norm.weight")
                bl.idx_q_ln_b = brutos.pop(f"{p}.indexer.q_input_norm.bias")
                bl.idx_wq_b = brutos.pop(f"{p}.indexer.wq_b.weight")
                bl.idx_k_ln_w = brutos.pop(f"{p}.indexer.k_norm.weight")
                bl.idx_k_ln_b = brutos.pop(f"{p}.indexer.k_norm.bias")

            if d["ffn"] != "none":
                fp = f"layers.{flid}"
                bl.ffn_r_logit = brutos.pop(f"{fp}.ffn_connection.reader.read_logit")
                bl.ffn_w_logit = brutos.pop(f"{fp}.ffn_connection.writer.write_logit")
                bl.ffn_ret_logit = brutos.pop(f"{fp}.ffn_connection.writer.discount.retention_logit")
                bl.ffn_norm_w = brutos.pop(f"{fp}.ffn_norm.weight")
                if d["ffn"] == "dense":
                    bl.dense_w1 = brutos.pop(f"{fp}.ffn.ffn.w1.weight")
                    bl.dense_w2 = brutos.pop(f"{fp}.ffn.ffn.w2.weight")
                else:
                    bl.sc_r_logit = brutos.pop(f"{fp}.shortcut_moe_reader.read_logit")
                    bl.sc_norm_w = brutos.pop(f"{fp}.shortcut_moe_pre_norm.weight")
                    bl.moe_gate_down_w = torch.cat([
                        brutos.pop(f"{fp}.gate.weight"),
                        brutos.pop(f"{fp}.routed_expert_down_proj.weight"),
                    ], dim=0).contiguous()
                    bl.moe_biases = brutos.pop(f"{fp}.router_biases")
                    bl.moe_norm_w = brutos.pop(f"{fp}.routed_expert_norm.weight")
                    bl.moe_up_w = brutos.pop(f"{fp}.routed_expert_up_proj.weight")
                    bl.moe_sh_w1 = brutos.pop(f"{fp}.shared_experts.w1.weight")
                    bl.moe_sh_w2 = brutos.pop(f"{fp}.shared_experts.w2.weight")
                    ed = exp_map.pop(fp)
                    bl.moe_w1_u8 = ed["w1_w"]
                    bl.moe_s1_u8 = ed["w1_s"]
                    bl.moe_w2_u8 = ed["w2_w"]
                    bl.moe_s2_u8 = ed["w2_s"]

            self.blocos.append(bl)

        self.num_gdp = n_gdp
        self.num_dsa = n_dsa
        self._mtp: _PesosMTPM5 | None = None
        num_mtp_cfg = int(
            self.params.get("num_mtp_layers")
            or (self.params.get("mtp") or {}).get("num_layers")
            or 0
        )
        tem_pesos_mtp_parciais = any(k.startswith("mtp_") for k in brutos) or bool(contagem_exp.get("mtp_layers.0"))
        if self.carregar_mtp and (num_mtp_cfg > 0 or tem_pesos_mtp_parciais):
            mp = "mtp_layers.0"
            pa = f"{mp}.attention"
            chaves_mtp_obrigatorias = (
                "mtp_norm_e.weight",
                "mtp_norm_h.weight",
                "mtp_linear.weight",
                "mtp_norm.weight",
                f"{mp}.attention_norm.weight",
                f"{pa}.wq.weight",
                f"{pa}.wk.weight",
                f"{pa}.wv.weight",
                f"{pa}.wo.weight",
                f"{pa}.indexer.q_input_norm.weight",
                f"{pa}.indexer.q_input_norm.bias",
                f"{pa}.indexer.wq_b.weight",
                f"{pa}.indexer.wk.weight",
                f"{pa}.indexer.weights_proj.weight",
                f"{pa}.indexer.k_norm.weight",
                f"{pa}.indexer.k_norm.bias",
                f"{mp}.ffn_norm.weight",
                f"{mp}.gate.weight",
                f"{mp}.router_biases",
                f"{mp}.routed_expert_down_proj.weight",
                f"{mp}.routed_expert_norm.weight",
                f"{mp}.routed_expert_up_proj.weight",
                f"{mp}.shared_experts.w1.weight",
                f"{mp}.shared_experts.w2.weight",
            )
            faltando_mtp = [c for c in chaves_mtp_obrigatorias if c not in brutos]
            if faltando_mtp:
                raise RuntimeError(
                    f"Checkpoint expects MTP (num_mtp_layers={num_mtp_cfg}) but required MTP weights are missing: "
                    f"{faltando_mtp[:8]}"
                )
            carregados_mtp_exp = len(contagem_exp.get(mp, ()))
            if carregados_mtp_exp != esperado_exp:
                raise RuntimeError(
                    f"Incomplete MoE expert tensors for {mp}: loaded {carregados_mtp_exp}/{esperado_exp}"
                )
            ed = exp_map.pop(mp)
            mtp_gate_down_w = torch.cat([
                brutos.pop(f"{mp}.gate.weight"),
                brutos.pop(f"{mp}.routed_expert_down_proj.weight"),
            ], dim=0).contiguous()
            mtp_dsa_wqkv_idx = torch.cat([
                brutos.pop(f"{pa}.wq.weight"),
                brutos.pop(f"{pa}.wk.weight"),
                brutos.pop(f"{pa}.wv.weight"),
                brutos.pop(f"{pa}.indexer.wk.weight"),
                brutos.pop(f"{pa}.indexer.weights_proj.weight"),
            ], dim=0).contiguous()
            self._mtp = _PesosMTPM5(
                norm_e=brutos.pop("mtp_norm_e.weight"),
                norm_h=brutos.pop("mtp_norm_h.weight"),
                linear=brutos.pop("mtp_linear.weight"),
                norm=brutos.pop("mtp_norm.weight"),
                attn_norm=brutos.pop(f"{mp}.attention_norm.weight"),
                dsa_wqkv=mtp_dsa_wqkv_idx[:8704],
                dsa_wo=brutos.pop(f"{pa}.wo.weight"),
                idx_q_ln_w=brutos.pop(f"{pa}.indexer.q_input_norm.weight"),
                idx_q_ln_b=brutos.pop(f"{pa}.indexer.q_input_norm.bias"),
                idx_wq_b=brutos.pop(f"{pa}.indexer.wq_b.weight"),
                idx_wk_wp=mtp_dsa_wqkv_idx[8704:],
                idx_k_ln_w=brutos.pop(f"{pa}.indexer.k_norm.weight"),
                idx_k_ln_b=brutos.pop(f"{pa}.indexer.k_norm.bias"),
                ffn_norm=brutos.pop(f"{mp}.ffn_norm.weight"),
                moe_biases=brutos.pop(f"{mp}.router_biases"),
                moe_norm_w=brutos.pop(f"{mp}.routed_expert_norm.weight"),
                moe_up_w=brutos.pop(f"{mp}.routed_expert_up_proj.weight"),
                moe_sh_w1=brutos.pop(f"{mp}.shared_experts.w1.weight"),
                moe_sh_w2=brutos.pop(f"{mp}.shared_experts.w2.weight"),
                moe_w1_u8=ed["w1_w"],
                moe_s1_u8=ed["w1_s"],
                moe_w2_u8=ed["w2_w"],
                moe_s2_u8=ed["w2_s"],
                moe_gate_down_w=mtp_gate_down_w,
                dsa_wqkv_idx=mtp_dsa_wqkv_idx,
            )

        # Constrói sombra CABECA-PODA INT8 0-ULP (1.375 GiB) quando PODA2 ou rascunho MTP está ativo; sombra 4-bit nasce após o pool KV.
        self.poda_w_i8: torch.Tensor | None = None
        self.poda_scale: torch.Tensor | None = None
        self.poda_err: torch.Tensor | None = None
        self.poda_w_i4: torch.Tensor | None = None
        self.poda_scale_i4: torch.Tensor | None = None
        self.poda_err_i4: torch.Tensor | None = None
        if self.usar_poda2 or self._mtp is not None:
            self.poda_w_i8 = torch.empty((VOCAB_M5, DIM_OCULTA_M5), dtype=torch.int8, device=self.device)
            self.poda_scale = torch.empty((VOCAB_M5,), dtype=torch.float32, device=self.device)
            self.poda_err = torch.empty((VOCAB_M5,), dtype=torch.float32, device=self.device)
            _checar_rc(
                self.lib.mk_m5_poda2_construir_sombra_i8(
                    self.output_weight.data_ptr(),
                    self.poda_w_i8.data_ptr(),
                    self.poda_scale.data_ptr(),
                    self.poda_err.data_ptr(),
                    VOCAB_M5,
                    self._stream_ptr(),
                ),
                "mk_m5_poda2_construir_sombra_i8",
            )
            torch.cuda.synchronize()

        torch.cuda.empty_cache()
        print(f"[mistral5] Weights loaded & packed in {time.perf_counter() - t0:.1f}s (GDP={n_gdp}, DSA={n_dsa})", flush=True)

    def _construir_sombra_poda2_i4_se_couber(self) -> None:
        """Aloca e constrói a sombra FP4 E2M1 (`G=32`, `793 MiB`) do rascunho MTP após reservar 100% do pool KV.

        @return None
        @llmdoc Executado após `_alocar_caches_e_scratch` e `reservar_estagio_restauracao` apenas quando restam
                ao menos `3.3 GiB` de HBM3E livres (preservando `>= 2.0 GiB` de folga pós-grafos para o ROCr na
                MI350X com `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0`). Recua para `poda_w_i8` caso contrário.
        """
        fn_build = _simbolo_ctypes(self.lib, "mk_m5_poda2_construir_sombra_i4")
        fn_draft = _simbolo_ctypes(self.lib, "mk_m5_poda2_draft_argmax_2estagios_bf16")
        if fn_build is None or fn_draft is None:
            return
        free_b, _ = torch.cuda.mem_get_info()
        if free_b < int(3.3 * 1024**3):
            return
        w_i4 = torch.empty((VOCAB_M5, DIM_OCULTA_M5 // 2), dtype=torch.uint8, device=self.device)
        sc_i4 = torch.empty((VOCAB_M5, DIM_OCULTA_M5 // 32), dtype=torch.bfloat16, device=self.device)
        err_i4 = torch.empty((VOCAB_M5,), dtype=torch.float32, device=self.device)
        _checar_rc(
            fn_build(
                self.output_weight.data_ptr(),
                w_i4.data_ptr(),
                sc_i4.data_ptr(),
                err_i4.data_ptr(),
                VOCAB_M5,
                self._stream_ptr(),
            ),
            "mk_m5_poda2_construir_sombra_i4",
        )
        torch.cuda.synchronize()
        self.poda_w_i4 = w_i4
        self.poda_scale_i4 = sc_i4
        self.poda_err_i4 = err_i4

    def _alocar_caches_e_scratch(self) -> None:
        """Aloca estados GDP, pool paginado DSA FP8 e buffers de trabalho pré-alocados (HIP Graph safe).

        @return None
        @llmdoc Dimensiona o pool de páginas DSA FP8 (`528 + 132 = 660 B/tok/camada`) respeitando a
                HBM3E livre com reserva de `11.5 GiB` para a arena do prefill, scratch e HIP Graphs.
        """
        # 40 camadas GDP: S [vagas, 40, 64, 128] FP32 (50 MiB/vaga), conv [vagas, 28160, 3] BF16 (6.4 MiB/vaga)
        self.gdp_S = [
            torch.zeros((self.vagas, GDP_CABECAS_M5, GDP_DIM_V_M5, GDP_DIM_K_M5), dtype=torch.float32, device=self.device)
            for _ in range(self.num_gdp)
        ]
        self.gdp_conv = [
            torch.zeros((self.vagas, GDP_CONV_DIM_M5, 3), dtype=torch.bfloat16, device=self.device)
            for _ in range(self.num_gdp)
        ]

        # Calcula páginas KV DSA FP8 (+ 1 camada BF16 do MTP) com reserva de 11.5 GiB, que cobre a arena fixa do prefill,
        # o scratch de decode, os grafos HIP e os workspaces do hipBLASLt.
        free_b, _ = torch.cuda.mem_get_info()
        self._alocar_arena_prefill()
        bytes_por_pag = self.num_dsa * self.tam_pagina * (DSA_FP8_LINHA_BYTES + DSA_IDX_LINHA_BYTES)
        if self._mtp is not None:
            bytes_por_pag += self.tam_pagina * (2 * 256 * 2 + DSA_IDX_LINHA_BYTES)
        # Reserva +1 página exclusiva para `_pagina_scratch_captura` garantindo 100% do `contexto_maximo` livre (A30).
        pags_desejadas = (self.vagas * self.contexto_maximo + self.tam_pagina - 1) // self.tam_pagina + 1
        # A área da volta da RAM nasce depois, em `reservar_estagio_restauracao`, e já fica fora do pool aqui.
        orcamento_kv = max(0, free_b - int(11.5 * 1024**3) - CachePrefixoTier2RAM.ESTAGIO_RESTAURACAO_BYTES)
        pags_max_hbm = orcamento_kv // bytes_por_pag
        self._num_paginas_kv = int(max(64, min(pags_desejadas, pags_max_hbm)))
        # Alocador CoW HBM3E com página 0 reservada exclusivamente para captura HIP Graph (A30).
        self._pagina_scratch_captura: int = 0
        self._alocador_paginas = _AlocadorPaginasDSAM5(
            self._num_paginas_kv,
            tam_pagina=self.tam_pagina,
            pagina_reservada=self._pagina_scratch_captura,
        )
        # Mantém `self._paginas_livres` apontando para a mesma lista do alocador CoW (coerência O(1)).
        self._paginas_livres: list[int] = self._alocador_paginas._livres

        self.dsa_kv_cache = [
            torch.empty((self._num_paginas_kv, self.tam_pagina, DSA_FP8_LINHA_BYTES), dtype=torch.uint8, device=self.device)
            for _ in range(self.num_dsa)
        ]
        self.dsa_idx_cache = [
            torch.empty((self._num_paginas_kv, self.tam_pagina, DSA_IDX_LINHA_BYTES), dtype=torch.uint8, device=self.device)
            for _ in range(self.num_dsa)
        ]
        # Zera a página scratch exclusiva (página 0) para que capturas HIP Graph nunca leiam lixo/NaN de torch.empty
        for di in range(self.num_dsa):
            self.dsa_kv_cache[di][self._pagina_scratch_captura].zero_()
            self.dsa_idx_cache[di][self._pagina_scratch_captura].zero_()
        self.mtp_k_cache: torch.Tensor | None = None
        self.mtp_v_cache: torch.Tensor | None = None
        self.mtp_idx_cache: torch.Tensor | None = None
        if self._mtp is not None:
            self.mtp_k_cache = torch.empty((self._num_paginas_kv, self.tam_pagina, 256), dtype=torch.bfloat16, device=self.device)
            self.mtp_v_cache = torch.empty((self._num_paginas_kv, self.tam_pagina, 256), dtype=torch.bfloat16, device=self.device)
            self.mtp_idx_cache = torch.empty((self._num_paginas_kv, self.tam_pagina, DSA_IDX_LINHA_BYTES), dtype=torch.uint8, device=self.device)
            self.mtp_k_cache[self._pagina_scratch_captura].zero_()
            self.mtp_v_cache[self._pagina_scratch_captura].zero_()
            self.mtp_idx_cache[self._pagina_scratch_captura].zero_()

        self._max_pags_por_seq = (self.contexto_maximo + self.tam_pagina - 1) // self.tam_pagina
        self._n_splits_dsa = 16

        # Scratch fixo para decode/spec M <= 32 (cobre B=8 com MTP3 T=4 -> M=32, B=1 Deep MTP7 T=8 e Lookup T=8!)
        M_MAX = M_MAX_SCRATCH_M5
        B = self.vagas
        self._m_max_scratch = M_MAX
        self._buf_streams = torch.empty((M_MAX, 3, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_x_mixer = torch.empty((M_MAX, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_x_sc = torch.empty((M_MAX, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_x_ffn = torch.empty((M_MAX, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_mixer_out = torch.empty((M_MAX, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_ffn_out = torch.empty((M_MAX, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_sh_out = torch.empty((M_MAX, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_h_final = torch.empty((M_MAX, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)

        # GDP scratch + buffers especulativos (cobre B=8, T=4 -> 8*(3+4)=56 entradas de anel e M_MAX=32 snapshots S)
        self._buf_qkv_gate_db = torch.empty((M_MAX, 30880), dtype=torch.bfloat16, device=self.device)
        self._buf_gdp_of32 = torch.empty((M_MAX, GDP_CABECAS_M5, GDP_DIM_V_M5), dtype=torch.float32, device=self.device)
        self._buf_gdp_onorm = torch.empty((M_MAX, 2560), dtype=torch.bfloat16, device=self.device)
        self._max_t_spec = 8
        self._buf_gdp_conv_ring = [
            torch.empty((56 * GDP_CONV_DIM_M5,), dtype=torch.bfloat16, device=self.device)
            for _ in range(self.num_gdp)
        ]
        self._buf_gdp_S_snap = [
            torch.empty((M_MAX, GDP_CABECAS_M5, GDP_DIM_V_M5, GDP_DIM_K_M5), dtype=torch.float32, device=self.device)
            for _ in range(self.num_gdp)
        ]
        self._buf_gdp_conv_ring_ptrs = torch.tensor(
            [t.data_ptr() for t in self._buf_gdp_conv_ring], dtype=torch.int64, device=self.device
        )
        self._buf_gdp_conv_state_ptrs = torch.tensor(
            [t.data_ptr() for t in self.gdp_conv], dtype=torch.int64, device=self.device
        )
        self._buf_gdp_S_snap_ptrs = torch.tensor(
            [t.data_ptr() for t in self._buf_gdp_S_snap], dtype=torch.int64, device=self.device
        )
        self._buf_gdp_S_pool_ptrs = torch.tensor(
            [t.data_ptr() for t in self.gdp_S], dtype=torch.int64, device=self.device
        )

        # DSA scratch
        self._buf_dsa_qkv_idx = torch.empty((M_MAX, 8840), dtype=torch.bfloat16, device=self.device)
        self._buf_dsa_pout = torch.empty((M_MAX, self._n_splits_dsa, 32, 256), dtype=torch.float32, device=self.device)
        self._buf_dsa_plse = torch.empty((M_MAX, self._n_splits_dsa, 32), dtype=torch.float32, device=self.device)
        self._buf_dsa_aout = torch.empty((M_MAX, 32, 256), dtype=torch.bfloat16, device=self.device)
        self._buf_idx_qln = torch.empty((M_MAX, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_idx_qb = torch.empty((M_MAX, 1024), dtype=torch.bfloat16, device=self.device)

        # Dense & MoE scratch (+ agrupador GPU M<=32 HIP-Graph-safe)
        self._buf_dense_h = torch.empty((M_MAX, 22528), dtype=torch.bfloat16, device=self.device)
        self._buf_sh_h = torch.empty((M_MAX, OCULTO_MOE_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_gate_f32 = torch.empty((M_MAX, NUM_ESPECIALISTAS_M5), dtype=torch.float32, device=self.device)
        self._buf_topk_ids = torch.empty((M_MAX, TOPK_MOE_M5), dtype=torch.int32, device=self.device)
        self._buf_topk_w = torch.empty((M_MAX, TOPK_MOE_M5), dtype=torch.float32, device=self.device)
        self._buf_moe_z = torch.empty((M_MAX, LATENTE_MOE_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_moe_h = torch.empty((M_MAX, TOPK_MOE_M5, OCULTO_MOE_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_moe_parc = torch.empty((M_MAX, TOPK_MOE_M5, LATENTE_MOE_M5), dtype=torch.float32, device=self.device)
        self._buf_moe_znorm = torch.empty((M_MAX, LATENTE_MOE_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_moe_uniq_eid = torch.empty((M_MAX * TOPK_MOE_M5,), dtype=torch.int32, device=self.device)
        self._buf_moe_uniq_cnt = torch.empty((M_MAX * TOPK_MOE_M5,), dtype=torch.int32, device=self.device)
        self._buf_moe_uniq_tks = torch.empty((M_MAX * TOPK_MOE_M5, 32), dtype=torch.int32, device=self.device)
        self._buf_moe_d_nu = torch.empty((1,), dtype=torch.int32, device=self.device)
        self._buf_splitk_parc = torch.empty((M_MAX, 8, 8704), dtype=torch.float32, device=self.device)
        # Dual-stream HIP-Graph-safe (`MoE Roteado || Mixer (GDP/DSA) + Shared Expert`) com Split-K isolado
        self._stream_moe_par = torch.cuda.Stream(device=self.device)
        self._ev_moe_fork = torch.cuda.Event()
        self._ev_moe_join = torch.cuda.Event()
        # Segundo jogo de fluxos e saídas: um ramo ainda lê o do bloco anterior enquanto o outro grava o do atual
        self._bufs_troca_ramos = tuple(
            torch.empty_like(b) for b in (self._buf_streams, self._buf_mixer_out, self._buf_ffn_out, self._buf_sh_out)
        )
        self._stream_captura = torch.cuda.Stream(device=self.device)
        self._buf_splitk_parc_par = torch.empty_like(self._buf_splitk_parc)
        # Contadores atômicos auto-zerados (disjuntos entre stream principal e `_stream_moe_par`) + eventos ping-pong
        self._buf_gate_down_cnt_u32 = torch.zeros((256,), dtype=torch.int32, device=self.device)
        self._buf_gate_down_cnt_par_u32 = torch.zeros((256,), dtype=torch.int32, device=self.device)
        self._buf_sk_cnt_u32 = torch.zeros((2048,), dtype=torch.int32, device=self.device)
        self._buf_sk_cnt_par_u32 = torch.zeros((2048,), dtype=torch.int32, device=self.device)
        self._buf_moe_grp_cnt_u32 = torch.zeros((4,), dtype=torch.int32, device=self.device)
        self._buf_moe_grp_cnt_par_u32 = torch.zeros((4,), dtype=torch.int32, device=self.device)
        self._buf_gdp_onorm_cnt_u32 = torch.zeros((512,), dtype=torch.int32, device=self.device)
        self._ev_voo_pp = (torch.cuda.Event(), torch.cuda.Event())

        # MTP scratch (+ buffer ping-pong para grafo encadeado MTP3/5/7/Batch sem sync CPU!)
        self._buf_mtp_eh = torch.empty((M_MAX, 2 * DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_mtp_res = torch.empty((M_MAX, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_mtp_x = torch.empty((M_MAX, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_mtp_out = torch.empty((M_MAX, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_mtp_out2 = torch.zeros((B, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_mtp_h_gather = torch.zeros((B, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_mtp_p0_qkv_b = torch.empty((self.vagas, 8840), dtype=torch.bfloat16, device=self.device)
        self._buf_mtp_p0_xnorm_b = torch.empty((self.vagas, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_mtp_p0_res_b = torch.empty((self.vagas, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_mtp_p0_seq_b = torch.empty((self.vagas,), dtype=torch.int32, device=self.device)
        self._buf_mtp_p0_t2r_b = torch.empty((self.vagas,), dtype=torch.int32, device=self.device)
        self._buf_mtp_tok_in = torch.zeros((M_MAX,), dtype=torch.long, device=self.device)
        self._buf_mtp_h_in = torch.zeros((M_MAX, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_mtp_chain_err = torch.zeros((B,), dtype=torch.int32, device=self.device)
        self._buf_mtp_chain_err_host_pp = torch.zeros((2, B), dtype=torch.int32, pin_memory=True)
        self._np_mtp_chain_err_host_pp = self._buf_mtp_chain_err_host_pp.numpy()
        self._buf_pos_base = torch.zeros((B,), dtype=torch.int32, device=self.device)
        self._buf_pos_cur_dev = torch.zeros((B,), dtype=torch.int32, device=self.device)
        self._buf_pos_base_host = torch.zeros((B,), dtype=torch.int32, pin_memory=True)

        # Prefill MoE tile builder GPU (elimina 36 .cpu().tolist() syncs por chunk!)
        self._buf_prefill_d_ntiles = torch.zeros((1,), dtype=torch.int32, device=self.device)
        # Buffers pinned host para escrita em lote de metadados (M_MAX = 32)
        self._buf_meta_kv_host = torch.zeros((M_MAX,), dtype=torch.int32, pin_memory=True)
        self._buf_meta_sl_host = torch.ones((M_MAX,), dtype=torch.int32, pin_memory=True)
        self._buf_meta_tok_host = torch.zeros((M_MAX,), dtype=torch.long, pin_memory=True)

        # CABECA-PODA scratch (M_MAX <= 32) + verificação especulativa + duplo-buffer D2H ping-pong [2, ...]
        self._buf_poda_n1 = torch.empty((M_MAX,), dtype=torch.float32, device=self.device)
        self._buf_poda_mlo = torch.empty((M_MAX,), dtype=torch.uint32, device=self.device)
        self._buf_poda_hi = torch.empty((M_MAX, VOCAB_M5), dtype=torch.float32, device=self.device)
        self._buf_poda_cids = torch.empty((M_MAX, 4096), dtype=torch.int32, device=self.device)
        self._buf_poda_ccnt = torch.empty((M_MAX,), dtype=torch.int32, device=self.device)
        self._buf_poda_tok_err = torch.empty((2, M_MAX), dtype=torch.int32, device=self.device)
        self._buf_poda_tok = self._buf_poda_tok_err[0]
        self._buf_poda_err = self._buf_poda_tok_err[1]
        self._buf_poda_draft_vals = torch.empty(
            (M_MAX, (VOCAB_M5 + 255) // 256), dtype=torch.float32, device=self.device
        )
        self._buf_poda_draft_ids = torch.empty(
            (M_MAX, (VOCAB_M5 + 255) // 256), dtype=torch.int32, device=self.device
        )
        self._buf_poda_lgt = torch.empty((M_MAX,), dtype=torch.float32, device=self.device)
        self._buf_poda_aceita_flag = torch.zeros((M_MAX,), dtype=torch.int32, device=self.device)
        self._buf_lm_head_1linha_bf16 = torch.empty((VOCAB_M5,), dtype=torch.bfloat16, device=self.device)
        self._buf_lm_head_1linha_f32 = torch.empty((VOCAB_M5,), dtype=torch.float32, device=self.device)
        self._buf_params_lote_gpu = torch.zeros((B, 8), dtype=torch.int32, device=self.device)
        self._buf_params_lote_host = torch.zeros((B, 8), dtype=torch.int32, pin_memory=True)
        # Amostragem avulsa gulosa: parâmetros zerados e saídas próprias, sem tocar no estado do lote
        self._buf_params_guloso = torch.zeros((1, 8), dtype=torch.int32, device=self.device)
        self._buf_guloso_aux = torch.zeros((2,), dtype=torch.int32, device=self.device)
        self._rng_seed_base = secrets.randbits(64)
        self._rng_passo_seq = 0
        self._buf_poda_host_pp = torch.empty((2, 2, M_MAX), dtype=torch.int32, pin_memory=True)
        self._buf_poda_host = self._buf_poda_host_pp[0]
        self._np_poda_host_pp = self._buf_poda_host_pp.numpy()
        self._np_params_lote_host = self._buf_params_lote_host.numpy().view(np.uint32)
        self._buf_prefill_finito_host = torch.empty((), dtype=torch.bool, pin_memory=True)

        self._buf_spec_n_aceitos = torch.ones((B,), dtype=torch.int32, device=self.device)
        self._buf_spec_emit = torch.zeros((M_MAX,), dtype=torch.int32, device=self.device)
        self._buf_spec_host = torch.empty((B, 1 + self._max_t_spec), dtype=torch.int32, pin_memory=True)
        self._buf_spec_na_host_pp = torch.zeros((2, B), dtype=torch.int32, pin_memory=True)
        self._buf_spec_emit_host_pp = torch.zeros((2, M_MAX), dtype=torch.int32, pin_memory=True)
        self._np_spec_na_host_pp = self._buf_spec_na_host_pp.numpy()
        self._np_spec_emit_host_pp = self._buf_spec_emit_host_pp.numpy()

        # Buffers estáticos do indexador DSA (>2048) para captura HIP Graph em buckets de contexto até 1M
        self._buf_idx_scores_cap = min(self.contexto_maximo, CONTEXTO_MAXIMO_MISTRAL5)
        self._buf_idx_scores = torch.empty((M_MAX, self._buf_idx_scores_cap), dtype=torch.float32, device=self.device)
        self._buf_idx_topk = torch.empty((M_MAX, self.dsa_topk), dtype=torch.int32, device=self.device)
        self._buf_dec_topk_cand_chave = torch.empty((M_MAX, 32 * self.dsa_topk), dtype=torch.int32, device=self.device)
        self._buf_dec_topk_cand_idx = torch.empty((M_MAX, 32 * self.dsa_topk), dtype=torch.int32, device=self.device)
        self._seq_lens_topk_ptr: int = 0

        # Metadados estáticos por token/vaga para HIP Graph (M_MAX <= 32)
        self._buf_tok_in = torch.zeros((M_MAX,), dtype=torch.long, device=self.device)
        self._buf_slot_ids = torch.arange(B, dtype=torch.int32, device=self.device)
        self._buf_tok_to_req = torch.zeros((M_MAX,), dtype=torch.int32, device=self.device)
        self._buf_kv_slot_map = torch.zeros((M_MAX,), dtype=torch.int32, device=self.device)
        self._buf_seq_lens = torch.ones((M_MAX,), dtype=torch.int32, device=self.device)
        self._buf_block_table = torch.zeros((B, self._max_pags_por_seq), dtype=torch.int32, device=self.device)

        # Scratch fixo do Counting Sort GPU (128 KiB)
        self._buf_csort_hist = torch.empty((64, NUM_ESPECIALISTAS_M5), dtype=torch.int32, device=self.device)
        self._buf_csort_err = torch.empty((64,), dtype=torch.int32, device=self.device)
        self._tok_to_req_zerado = True

        # Metadados estáticos + pinned host para prefill sem alocações nem copyBuffer/fillBuffer síncronos
        L_pf = self._prefill_chunk_max
        self._buf_pf_tids_gpu = torch.empty((L_pf,), dtype=torch.long, device=self.device)
        self._buf_pf_slot_gpu = torch.empty((L_pf,), dtype=torch.int32, device=self.device)
        self._buf_pf_seq_gpu = torch.empty((L_pf,), dtype=torch.int32, device=self.device)
        self._buf_pf_t2r_zero = torch.zeros((L_pf,), dtype=torch.int32, device=self.device)
        self._buf_pf_bt_gpu = torch.empty((1, self._max_pags_por_seq), dtype=torch.int32, device=self.device)
        # O tronco e o MTP escrevem aqui antes de a placa ler o que o anterior escreveu: cada envio usa uma posição do anel, e o
        # evento dela marca quando a placa terminou de copiá-la (`_enviar_metadados_prefill`).
        self._anel_pf_host = [
            {
                nome: torch.empty((n,), dtype=tipo, pin_memory=True)
                for nome, n, tipo in (
                    ("tids", L_pf, torch.long), ("slot", L_pf, torch.int32), ("seq", L_pf, torch.int32),
                    ("bt", self._max_pags_por_seq, torch.int32),
                )
            }
            for _ in range(4)
        ]
        self._ev_pf_host = [torch.cuda.Event() for _ in self._anel_pf_host]
        self._idx_pf_host: int = 0
        self._np_pf_arange = np.arange(L_pf, dtype=np.int32)
        self._buf_pf_vagas_i32 = [
            torch.tensor([v], dtype=torch.int32, device=self.device) for v in range(self.vagas)
        ]
        self._buf_pf_h_last = torch.empty((self.vagas, 1, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)

        # Anel triplo de staging GPU para snapshots GDP + h_last (elimina wait_event D2H entre chunks de prefill)
        self._buf_tier2_snap_S = torch.empty(
            (3, self.num_gdp, GDP_CABECAS_M5, GDP_DIM_V_M5, GDP_DIM_K_M5), dtype=torch.float32, device=self.device
        )
        self._buf_tier2_snap_conv = torch.empty(
            (3, self.num_gdp, GDP_CONV_DIM_M5, 3), dtype=torch.bfloat16, device=self.device
        )
        self._buf_tier2_snap_h = torch.empty((3, 1, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        self._ev_tier2_snap_d2h: list[Any] = [None, None, None]
        self._idx_tier2_snap: int = 0
        self._zero_mtp_kv_slot = torch.zeros((256,), dtype=torch.bfloat16, device=self.device)
        self._zero_mtp_idx_slot = torch.zeros((DSA_IDX_LINHA_BYTES,), dtype=torch.uint8, device=self.device)

    def _reservar_slot_snap_tier2(self) -> int:
        """Reserva o próximo slot `[0..2]` do anel de staging GPU para snapshot GDP/Tier-2 sem bloquear a CPU.

        @return Índice `s` em `{0, 1, 2}` pronto para escrita na stream HIP corrente.
        @llmdoc Só aguarda eventual evento DMA D2H de 3 checkpoints atrás (normalmente já concluído há centenas de ms).
        """
        s = int(getattr(self, "_idx_tier2_snap", 0))
        self._idx_tier2_snap = (s + 1) % 3
        evs = getattr(self, "_ev_tier2_snap_d2h", None)
        if evs is not None and evs[s] is not None:
            torch.cuda.current_stream(self.device).wait_event(evs[s])
            evs[s] = None
        return s

    def _enviar_metadados_prefill(
        self, ids: list[int], paginas_seq: list[int], pos_ini: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Envia à placa os ids, a posição física, o comprimento causal e a tabela de páginas de um trecho do prefill.

        @param ids Tokens do trecho.
        @param paginas_seq Páginas físicas da sequência.
        @param pos_ini Posição do primeiro token na sequência.
        @return `(tids [L], slot_map [L], seq_lens [L], bt [1, n_pags])` na placa, válidos até o próximo envio na mesma stream.
        @llmdoc As cópias entram na fila sem esperar. A CPU só volta a escrever numa posição do anel depois do evento gravado
                logo atrás das cópias dela; os buffers da placa podem ser os mesmos, porque ali a ordem da stream já protege.
        """
        L, n_pags = len(ids), len(paginas_seq)
        i = self._idx_pf_host
        self._idx_pf_host = (i + 1) % len(self._anel_pf_host)
        self._ev_pf_host[i].synchronize()
        host = self._anel_pf_host[i]
        tids, slot, seq, bt = (host[nome].numpy() for nome in ("tids", "slot", "seq", "bt"))
        tids[:L] = ids
        bt[:n_pags] = paginas_seq
        pos_vec = self._np_pf_arange[:L] + pos_ini
        np.add(bt[pos_vec // self.tam_pagina] * self.tam_pagina, pos_vec % self.tam_pagina, out=slot[:L])
        np.add(pos_vec, 1, out=seq[:L])
        self._buf_pf_tids_gpu[:L].copy_(host["tids"][:L], non_blocking=True)
        self._buf_pf_slot_gpu[:L].copy_(host["slot"][:L], non_blocking=True)
        self._buf_pf_seq_gpu[:L].copy_(host["seq"][:L], non_blocking=True)
        self._buf_pf_bt_gpu[0, :n_pags].copy_(host["bt"][:n_pags], non_blocking=True)
        self._ev_pf_host[i].record(torch.cuda.current_stream(self.device))
        return (
            self._buf_pf_tids_gpu[:L], self._buf_pf_slot_gpu[:L], self._buf_pf_seq_gpu[:L], self._buf_pf_bt_gpu[:, :n_pags],
        )

    def _garantir_tok_to_req_b1_zerado(self, n: int) -> None:
        """Garante que `_buf_tok_to_req[:n]` contenha zeros em `B = 1` sem relançar `fillBuffer` a cada passo.

        @param n Quantidade de posições ativas (`1.._m_max_scratch`).
        @return None
        @llmdoc Elimina lançamentos eager PyTorch (`zero_()`) antes do replay MTP em `B = 1` estacionário.
        """
        if not getattr(self, "_tok_to_req_zerado", False):
            lim = max(int(n), int(getattr(self, "_m_max_scratch", n)))
            self._buf_tok_to_req[:lim].zero_()
            self._tok_to_req_zerado = True

    def _alocar_paginas_seq(self, n_pags: int) -> list[int]:
        """Reserva `n_pags` páginas físicas livres do pool DSA (via alocador CoW quando presente).

        @param n_pags Quantidade de páginas a reservar.
        @return Lista de IDs físicos de página.
        @throws RuntimeError Se não houver páginas livres suficientes.
        """
        aloc = self._alocador_paginas
        return aloc.alocar(n_pags)

    def _liberar_paginas_seq(self, pags: list[int]) -> None:
        """Devolve páginas reservadas ao pool livre (decrementando `refcount` CoW quando aplicável).

        @param pags Lista de IDs físicos de página.
        @return None
        @llmdoc Chamado no encerramento de cada requisição ou em erro.
        """
        if not pags:
            return
        aloc = self._alocador_paginas
        aloc.liberar(pags)

    def _definir_pos_vaga(self, vaga: int, pos: int) -> None:
        """Atualiza a posição de contexto ativa da `vaga` para telemetria do dashboard em O(1).

        @param vaga Índice da vaga (`0..vagas-1`).
        @param pos Quantidade atual de tokens residentes na vaga (`0` quando livre).
        @return None
        """
        pos_v = getattr(self, "_posicoes_vagas", None)
        if pos_v is None:
            pos_v = [0] * self.vagas
            self._posicoes_vagas = pos_v
        if 0 <= vaga < len(pos_v):
            pos_v[vaga] = max(0, int(pos))

    def _liberar_vaga(self, vaga: int) -> None:
        """Devolve uma vaga ao pool de vagas livres e acorda threads em espera.

        @param vaga Índice da vaga liberada.
        @return None
        @llmdoc Sempre chamado em bloco `finally` sob trava curta; zera `_posicoes_vagas[vaga]`.
        """
        with self._lock:
            self._definir_pos_vaga(vaga, 0)
            if vaga not in self._vagas_livres:
                self._vagas_livres.append(vaga)
                self._vagas_livres.sort()
            if self._ultima_vaga_bt0 == vaga:
                self._ultima_vaga_bt0 = -1

    def _sincronizar_bt0_vaga(self, vaga: int, bt_vaga_gpu: torch.Tensor) -> None:
        """Garante que `_buf_block_table[0]` e `_buf_slot_ids[0]` reflitam a `vaga` ativa antes de um passo GPU B=1.

        @param vaga Índice da vaga ativa (`0..vagas-1`).
        @param bt_vaga_gpu Tensor GPU `[n_pags]` int32 com a tabela de páginas da requisição.
        @return None
        @llmdoc Deve ser chamada sob `self._lock`; preenche a cauda além de `n_pags` com `_pagina_scratch_captura`
                (A1) e invalida `_lote_assinatura_ativa`/`_lote_em_mtp` para nunca corromper lotes intercalados (A5).
        """
        if self._ultima_vaga_bt0 != vaga:
            n_pags = int(bt_vaga_gpu.numel())
            self._buf_block_table[0, :n_pags].copy_(bt_vaga_gpu)
            if n_pags < self._buf_block_table.shape[1]:
                self._buf_block_table[0, n_pags:].fill_(self._pagina_scratch_captura)
            self._buf_slot_ids[0] = vaga
            self._ultima_vaga_bt0 = vaga
            self._lote_assinatura_ativa = ()
            self._lote_em_mtp = False

    def _zerar_estados_vaga(self, vaga: int) -> None:
        """Zera os 40 estados GDP (`S` e `conv`) da vaga informada antes de um novo prefill.

        @param vaga Índice da vaga (`0..vagas-1`).
        @return None
        @llmdoc Garante isolamento total entre requisições independentes.
        """
        for gi in range(self.num_gdp):
            self.gdp_S[gi][vaga].zero_()
            self.gdp_conv[gi][vaga].zero_()

    def _gemm_bf16_decode(
        self,
        X: torch.Tensor,
        W: torch.Tensor,
        out: torch.Tensor,
        *,
        aplicar_relu2: int = 0,
        stream_ptr: int | None = None,
        splitk_buf: torch.Tensor | None = None,
    ) -> None:
        """Despacha GEMM/GEMV BF16 otimizada para decode (`M <= 32`) com cargas NT de cacheline `128 B`.

        @param X Ativações `[M, K]` BF16.
        @param W Pesos `[N, K]` BF16.
        @param out Saída `[M, N]` BF16.
        @param aplicar_relu2 `1` para aplicar `clamped_relu2(16.0)` na saída (inclusive fundida na Fase 2 do Split-K).
        @param stream_ptr Ponteiro opcional `hipStream_t` (usa o stream corrente quando `None`).
        @param splitk_buf Buffer parcial Split-K opcional isolado para execução dual-stream.
        @return None
        @llmdoc `M == 1` usa `mk_m5_gemv_bf16_nt`; `2 <= M <= 32` usa `mk_m5_gemm_bf16_fast_m{16,32}[_sk]_nt`
                (sem `lds.w` cross-wave, `1` barreira por `K=256` e política `sk(N, K)` independente de `M` para
                invariância `0-ULP` de lote entre `M=4` e `M=32`).
        """
        M, K = X.shape
        N = W.shape[0]
        st = self._stream_ptr() if stream_ptr is None else int(stream_ptr)
        if M == 1:
            _checar_rc(
                self.lib.mk_m5_gemv_bf16_nt(
                    X.data_ptr(), W.data_ptr(), out.data_ptr(), N, K, aplicar_relu2, self.clamp_scale, st,
                ),
                "mk_m5_gemv_bf16_nt",
            )
            return

        if N >= 16384 or K <= 2560:
            sk = 1
        elif N <= 2048:
            sk = 8 if (K // 256) >= 8 else 4
        elif N <= 5632:
            if 8192 <= K <= 16384:
                sk = 8 if (K // 256) >= 8 else 4
            else:
                sk = 5 if K > 16384 else 4
        elif N == 8840 and K == 5632:
            sk = 3
        else:
            sk = 1

        if sk > 1 and (K // 256) >= sk and sk * N <= 8 * 8704:
            sk_buf = self._buf_splitk_parc if splitk_buf is None else splitk_buf
            if sk <= 4 and M <= 8:
                fn_sk_1l = _simbolo_ctypes(self.lib, "mk_m5_gemm_bf16_fast_m16_sk_1launch_nt")
                sk_cnt = (
                    getattr(self, "_buf_sk_cnt_par_u32", None)
                    if (splitk_buf is not None and splitk_buf is getattr(self, "_buf_splitk_parc_par", None))
                    else getattr(self, "_buf_sk_cnt_u32", None)
                )
                if fn_sk_1l is not None and sk_cnt is not None:
                    _checar_rc(
                        fn_sk_1l(
                            X.data_ptr(), W.data_ptr(), sk_buf[:M].data_ptr(), sk_cnt.data_ptr(), out.data_ptr(),
                            M, N, K, sk, aplicar_relu2, self.clamp_scale, st,
                        ),
                        "mk_m5_gemm_bf16_fast_m16_sk_1launch_nt",
                    )
                    return
            nome_sk = "mk_m5_gemm_bf16_fast_m16_sk_nt" if M <= 16 else "mk_m5_gemm_bf16_fast_m32_sk_nt"
            fn_sk = _simbolo_ctypes(self.lib, nome_sk)
            if fn_sk is not None:
                _checar_rc(
                    fn_sk(
                        X.data_ptr(), W.data_ptr(), sk_buf[:M].data_ptr(), out.data_ptr(),
                        M, N, K, sk, aplicar_relu2, self.clamp_scale, st,
                    ),
                    nome_sk,
                )
                return

        nome_nt = "mk_m5_gemm_bf16_fast_m16_nt" if M <= 16 else "mk_m5_gemm_bf16_fast_m32_nt"
        fn_nt = _simbolo_ctypes(self.lib, nome_nt)
        if fn_nt is None:
            nome_nt = "mk_m5_gemm_bf16_mfma_m16_nt" if M <= 16 else "mk_m5_gemm_bf16_mfma_m32_nt"
            fn_nt = getattr(self.lib, nome_nt)
        _checar_rc(
            fn_nt(X.data_ptr(), W.data_ptr(), out.data_ptr(), M, N, K, aplicar_relu2, self.clamp_scale, st),
            nome_nt,
        )

    def _elegivel_poda2_gpu_params(
        self,
        *,
        temperatura: float,
        top_p: float,
        min_p: float,
        presence_penalty: float,
    ) -> bool:
        """Avalia se uma configuração de amostragem pode rodar CABECA-PODA2 + Leviathan `δ=0` 100% em GPU.

        @param temperatura Temperatura de amostragem (`0.0` ou `> 0.0`).
        @param top_p Nucleus sampling (`<= 0.0` equivale a argmax determinístico).
        @param min_p Filtro relativo ao pico (`> 0.0` habilita margem de poda exata `-T * log(min_p)`).
        @param presence_penalty Penalidade de presença (`0.0` exigido no caminho GPU).
        @return `True` se o caminho GPU `mk_m5_poda2_amostrar_leviathan_bf16` for exato (`δ=0`).
        @llmdoc Pedidos com `presence_penalty != 0.0` ou `T > 0` com `min_p == 0.0` e `top_p > 0.0` permanecem no
                caminho de fallback exato em FP32 (`F.linear` + `_verificar_bloco_estocastico_delta0`).
        """
        return presence_penalty == 0.0 and (temperatura <= 0.0 or min_p > 0.0 or top_p <= 0.0)

    def _elegivel_poda2_gpu_m5(self, trab: _TrabalhoM5) -> bool:
        """Indica se `trab` pode executar CABECA-PODA2 + amostrador/Leviathan `δ=0` dentro do HIP Graph.

        @param trab Descritor da requisição ativa no escalonador contínuo.
        @return `True` se `trab` atende a todas as pré-condições da amostragem exata (`δ=0`) em GPU.
        @llmdoc Delega a `_elegivel_poda2_gpu_params` garantindo critério único no escalonador.
        """
        if not bool(getattr(self, "usar_poda2", True)) or getattr(self, "poda_w_i8", None) is None:
            return False
        return self._elegivel_poda2_gpu_params(
            temperatura=trab.temperatura,
            top_p=trab.top_p,
            min_p=trab.min_p,
            presence_penalty=trab.presence_penalty,
        )

    def _empacotar_linha_params_gpu(
        self,
        row_idx: int,
        *,
        temperatura: float,
        top_p: float,
        top_k: int,
        min_p: float,
        seq_base: int,
    ) -> None:
        """Grava os 8 campos `uint32` da vaga `row_idx` em `_buf_params_lote_host[row_idx]` com semente 64-bit fresca.

        @param row_idx Índice da vaga no lote (`0..vagas-1`).
        @param temperatura Temperatura da requisição.
        @param top_p Parâmetro `top_p`.
        @param top_k Parâmetro `top_k` (`0` desativa).
        @param min_p Parâmetro `min_p` (`0.0` desativa).
        @param seq_base Contador monotônico do passo corrente.
        @return None
        @llmdoc `margem_poda = -T * log(min_p) + 1e-4` garante cobertura completa do suporte ativo de `min_p`.
        """
        eh_estoc = (temperatura > 0.0) and (top_p > 0.0)
        if eh_estoc:
            temp_f = float(temperatura)
            inv_temp = 1.0 / temp_f
            top_p_f = max(0.0, min(1.0, float(top_p)))
            min_p_f = max(0.0, min(1.0, float(min_p)))
            top_k_u = max(0, int(top_k))
            margem_poda = (-temp_f * math.log(min_p_f) + 1e-4) if min_p_f > 0.0 else 0.0
            flags_u = 1
        else:
            inv_temp = 1.0
            top_p_f = 1.0
            min_p_f = 0.0
            top_k_u = 0
            margem_poda = 0.0
            flags_u = 0
        passo_mix = ((seq_base * 0x9E3779B97F4A7C15) ^ ((row_idx + 1) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
        seed64 = (self._rng_seed_base ^ passo_mix) & 0xFFFFFFFFFFFFFFFF
        self._np_params_lote_host[row_idx] = (
            flags_u,
            *_F32X3_COMO_U32.unpack(_F32X3.pack(inv_temp, top_p_f, min_p_f)),
            top_k_u & 0xFFFFFFFF,
            *_F32_COMO_U32.unpack(_F32.pack(margem_poda)),
            seed64 & 0xFFFFFFFF,
            seed64 >> 32,
        )

    def _preencher_params_lote_gpu_m5(self, trabs: list[_TrabalhoM5]) -> None:
        """Empacota parâmetros `[B, 8]` uint32 e sementes 64-bit frescas em `_buf_params_lote_gpu[:B]`.

        @param trabs Lista de `B` trabalhos ativos no passo GPU atual.
        @return None
        @llmdoc Copia assíncrona via pinned `_buf_params_lote_host[:B]` (`non_blocking=True`) antes de cada replay.
        """
        B = len(trabs)
        self._rng_passo_seq += 1
        seq_base = self._rng_passo_seq
        for b, trab in enumerate(trabs):
            self._empacotar_linha_params_gpu(
                b,
                temperatura=trab.temperatura,
                top_p=trab.top_p,
                top_k=trab.top_k,
                min_p=trab.min_p,
                seq_base=seq_base,
            )
        self._buf_params_lote_gpu[:B].copy_(self._buf_params_lote_host[:B], non_blocking=True)

    def _commit_gdp_spec_all(self, B: int, T: int) -> None:
        """Consolida os snapshots GDP especulativos das 40 camadas em 1 lançamento GPU.

        @param B Número de vagas no lote (`1..vagas`).
        @param T Tamanho do bloco especulativo (`1..8`).
        @return None
        @llmdoc Usa `mk_m5_gdp_commit_spec_all` dentro e fora do HIP Graph.
        """
        _checar_rc(
            self.lib.mk_m5_gdp_commit_spec_all(
                self._buf_gdp_conv_ring_ptrs.data_ptr(),
                self._buf_gdp_conv_state_ptrs.data_ptr(),
                self._buf_gdp_S_snap_ptrs.data_ptr(),
                self._buf_gdp_S_pool_ptrs.data_ptr(),
                self._buf_slot_ids[:B].data_ptr(),
                self._buf_spec_n_aceitos[:B].data_ptr(),
                self.num_gdp,
                B,
                T,
                self._stream_ptr(),
            ),
            "mk_m5_gdp_commit_spec_all",
        )

    @staticmethod
    def _fatias_topk(largura: int) -> int:
        """Fatias por linha no Top-K do DSA: uma até `32768` posições e, acima disso, uma a cada `32768`, com teto de `16`."""
        return min(16, (largura + 32767) // 32768)

    def _dsa_topk_em_buffers(self, scores_idx: torch.Tensor, M: int, max_seq_len: int) -> int:
        """Seleciona os `dsa_topk` (`2048`) maiores índices por token com Top-K causal em sequência (`1..32` fatias).

        @param scores_idx Tensor contíguo `[M, max_seq_len]` FP32 produzido pelo indexador DSA.
        @param M Número de tokens no passo (`1.._m_max_scratch`).
        @param max_seq_len Comprimento de contexto da janela (`> dsa_topk`).
        @return Endereço inteiro GPU de `self._buf_idx_topk[:M]`, com índices em ordem crescente.
        @llmdoc Prioriza `mk_m5_dsa_topk_seq_arvore_f32` (fusão em árvore sobre `cap_fatias_buf = 32`) com fallback
                para `mk_m5_dsa_topk_seq_f32`, dimensionado por `mk_m5_dsa_topk_fatias_otimo` e `_seq_lens_topk_ptr`;
                recua para `mk_m5_dsa_topk_f32` quando `self.lib` é um stub de teste em CPU.
        """
        saida = self._buf_idx_topk[:M].data_ptr()
        fn_arv = getattr(self, "_fn_dsa_topk_seq_arvore", None)
        if fn_arv is None:
            fn_arv = _simbolo_ctypes(self.lib, "mk_m5_dsa_topk_seq_arvore_f32")
        fn_seq = _simbolo_ctypes(self.lib, "mk_m5_dsa_topk_seq_f32")
        fn_otimo = _simbolo_ctypes(self.lib, "mk_m5_dsa_topk_fatias_otimo")
        if (fn_arv is not None or fn_seq is not None) and fn_otimo is not None:
            cap_fatias_buf = max(1, int(self._buf_dec_topk_cand_chave.shape[1]) // self.dsa_topk)
            teto_fatias = min(32, cap_fatias_buf)
            nf = int(fn_otimo(M, max_seq_len, self.dsa_topk, teto_fatias))
            seq_ptr = int(getattr(self, "_seq_lens_topk_ptr", 0))
            if fn_arv is not None:
                _checar_rc(
                    fn_arv(
                        scores_idx.data_ptr(), seq_ptr,
                        self._buf_dec_topk_cand_chave.data_ptr(), self._buf_dec_topk_cand_idx.data_ptr(),
                        saida, M, max_seq_len, self.dsa_topk, nf, cap_fatias_buf, self._stream_ptr(),
                    ),
                    "mk_m5_dsa_topk_seq_arvore_f32",
                )
                return saida
            assert fn_seq is not None
            _checar_rc(
                fn_seq(
                    scores_idx.data_ptr(), seq_ptr,
                    self._buf_dec_topk_cand_chave.data_ptr(), self._buf_dec_topk_cand_idx.data_ptr(),
                    saida, M, max_seq_len, self.dsa_topk, nf, self._stream_ptr(),
                ),
                "mk_m5_dsa_topk_seq_f32",
            )
            return saida
        _checar_rc(
            self.lib.mk_m5_dsa_topk_f32(
                scores_idx.data_ptr(), self._buf_dec_topk_cand_chave.data_ptr(), self._buf_dec_topk_cand_idx.data_ptr(),
                saida, M, max_seq_len, self.dsa_topk, self._fatias_topk(max_seq_len), self._stream_ptr(),
            ),
            "mk_m5_dsa_topk_f32",
        )
        return saida

    def _gate_e_moe_decode_em_buffers(
        self,
        M: int,
        x_sc: torch.Tensor,
        gate_down_w: torch.Tensor,
        biases: torch.Tensor,
        w1_u8: torch.Tensor,
        s1_u8: torch.Tensor,
        w2_u8: torch.Tensor,
        s2_u8: torch.Tensor,
        norm_w: torch.Tensor,
        up_w: torch.Tensor,
        ffn_out: torch.Tensor,
        *,
        stream_ptr: int | None = None,
        splitk_buf: torch.Tensor | None = None,
    ) -> None:
        """Executa gate + roteador top-10 + down + MoE MXFP4 + norm + up sobre buffers estáticos `[M, ...]`.

        @param M Número total de tokens (`1..32`).
        @param x_sc Entrada do MoE `[M, 5632]` BF16.
        @param gate_down_w Peso fundido `[2048, 5632]` BF16 (`gate[512]` + `down[1536]`).
        @param biases Viés FP32 `[512]`.
        @param w1_u8 Pesos W1 `[512, 7168, 768]` uint8.
        @param s1_u8 Escalas S1 `[512, 7168, 48]` uint8.
        @param w2_u8 Pesos W2 `[512, 1536, 3584]` uint8.
        @param s2_u8 Escalas S2 `[512, 1536, 224]` uint8.
        @param norm_w Peso `routed_expert_norm` `[1536]` BF16.
        @param up_w Projeção up `[5632, 1536]` BF16.
        @param ffn_out Saída `[M, 5632]` BF16.
        @param stream_ptr Ponteiro opcional `hipStream_t` para execução paralela dual-stream dentro do HIP Graph.
        @param splitk_buf Buffer parcial Split-K opcional isolado para o stream paralelo.
        @return None
        @llmdoc `M == 1` usa os kernels de 1 token, sem agrupamento; `2 <= M <= 32` usa `gate_down` Split-K=4,
                `mk_m5_moe_rotear_agrupar_fast` e o MoE persistente `BM=16` ou `BM=32`.
                Todos os buffers internos tocados aqui são 100% disjuntos dos buffers do Mixer (GDP/DSA) e do Shared Expert.
        """
        st = self._stream_ptr() if stream_ptr is None else int(stream_ptr)
        sk_buf = splitk_buf if splitk_buf is not None else self._buf_splitk_parc
        gate = self._buf_gate_f32[:M].data_ptr()
        z = self._buf_moe_z[:M].data_ptr()
        topk_ids = self._buf_topk_ids[:M].data_ptr()
        topk_w = self._buf_topk_w[:M].data_ptr()
        h = self._buf_moe_h[:M].data_ptr()
        parc = self._buf_moe_parc[:M].data_ptr()
        znorm = self._buf_moe_znorm[:M]

        if M == 1:
            _checar_rc(
                self.lib.mk_m5_gemv_bf16_gate_down_nt(x_sc.data_ptr(), gate_down_w.data_ptr(), gate, z, st),
                "mk_m5_gemv_bf16_gate_down_nt",
            )
            _checar_rc(
                self.lib.mk_m5_moe_rotear_rapido_w256(
                    gate, biases.data_ptr(), topk_ids, topk_w, self.routed_scale, 1, st,
                ),
                "mk_m5_moe_rotear_rapido_w256",
            )
            _checar_rc(
                self.lib.mk_m5_moe_decode_w1_mxfp4_bf16(
                    z, topk_ids, w1_u8.data_ptr(), s1_u8.data_ptr(), h, self.clamp_scale, 1, st,
                ),
                "mk_m5_moe_decode_w1_mxfp4_bf16",
            )
            _checar_rc(
                self.lib.mk_m5_moe_decode_w2_norm_mxfp4_bf16(
                    h, topk_ids, topk_w, w2_u8.data_ptr(), s2_u8.data_ptr(), parc, norm_w.data_ptr(),
                    znorm.data_ptr(), self.eps, 1, st,
                ),
                "mk_m5_moe_decode_w2_norm_mxfp4_bf16",
            )
        else:
            eh_ramo_par = splitk_buf is not None and splitk_buf is getattr(self, "_buf_splitk_parc_par", None)
            # Em `M <= MIXER_PRIMEIRO_M_MAX_M5` no ramo lateral (`_stream_moe_par`), o MoE já termina oculto sob o Mixer:
            # preservar escrita local em L2 do XCD e `1` CTA evita disputar CUs/portas `sc1` do MALL com o stream principal.
            # No MTP single-stream (`not eh_ramo_par`) e em `M > MIXER_PRIMEIRO_M_MAX_M5` (`B >= 2` / `MTP5..7`), o MoE está
            # no caminho crítico e usa `gate_down_1launch_nt` + `moe_rotear_agrupar_1launch` (`M` CUs paralelas, `0-ULP`).
            usar_moe_1l = (not eh_ramo_par) or (M > MIXER_PRIMEIRO_M_MAX_M5)
            gd_cnt = (
                getattr(self, "_buf_gate_down_cnt_par_u32", None)
                if eh_ramo_par
                else getattr(self, "_buf_gate_down_cnt_u32", None)
            )
            fn_gd_1l = _simbolo_ctypes(self.lib, "mk_m5_gemm_bf16_gate_down_1launch_nt") if usar_moe_1l else None
            if fn_gd_1l is not None and gd_cnt is not None:
                _checar_rc(
                    fn_gd_1l(
                        x_sc.data_ptr(), gate_down_w.data_ptr(), sk_buf.data_ptr(), gd_cnt.data_ptr(),
                        gate, z, M, st,
                    ),
                    "mk_m5_gemm_bf16_gate_down_1launch_nt",
                )
            else:
                fn_gd = _simbolo_ctypes(self.lib, "mk_m5_gemm_bf16_gate_down_fast_nt")
                nome_gd = "mk_m5_gemm_bf16_gate_down_fast_nt"
                if fn_gd is None:
                    fn_gd = self.lib.mk_m5_gemm_bf16_gate_down_sk_decode_nt
                    nome_gd = "mk_m5_gemm_bf16_gate_down_sk_decode_nt"
                _checar_rc(
                    fn_gd(
                        x_sc.data_ptr(), gate_down_w.data_ptr(), sk_buf.data_ptr(), gate, z, M, st,
                    ),
                    nome_gd,
                )
            uniq = (
                self._buf_moe_uniq_eid.data_ptr(), self._buf_moe_uniq_cnt.data_ptr(),
                self._buf_moe_uniq_tks.data_ptr(), self._buf_moe_d_nu.data_ptr(),
            )
            moe_cnt = (
                getattr(self, "_buf_moe_grp_cnt_par_u32", None)
                if eh_ramo_par
                else getattr(self, "_buf_moe_grp_cnt_u32", None)
            )
            fn_rot_1l = _simbolo_ctypes(self.lib, "mk_m5_moe_rotear_agrupar_1launch") if usar_moe_1l else None
            if fn_rot_1l is not None and moe_cnt is not None:
                _checar_rc(
                    fn_rot_1l(
                        gate, biases.data_ptr(), moe_cnt.data_ptr(), topk_ids, topk_w, *uniq,
                        self.routed_scale, M, st,
                    ),
                    "mk_m5_moe_rotear_agrupar_1launch",
                )
            else:
                _checar_rc(
                    self.lib.mk_m5_moe_rotear_agrupar_fast(
                        gate, biases.data_ptr(), topk_ids, topk_w, *uniq, self.routed_scale, M, st,
                    ),
                    "mk_m5_moe_rotear_agrupar_fast",
                )
            fn_moe = (
                self.lib.mk_m5_moe_m16_persist_sem_agrupar if M <= 16 else self.lib.mk_m5_moe_m32_persist_sem_agrupar
            )
            _checar_rc(
                fn_moe(
                    z, topk_w, w1_u8.data_ptr(), s1_u8.data_ptr(), w2_u8.data_ptr(), s2_u8.data_ptr(),
                    norm_w.data_ptr(), *uniq, h, parc, znorm.data_ptr(), self.clamp_scale, self.eps, M, st,
                ),
                "mk_m5_moe_m16_persist_sem_agrupar" if M <= 16 else "mk_m5_moe_m32_persist_sem_agrupar",
            )
        self._gemm_bf16_decode(znorm, up_w, ffn_out, stream_ptr=st, splitk_buf=splitk_buf)

    def _obter_scores_idx_contiguos(self, M: int, max_seq_len: int) -> torch.Tensor:
        """Retorna tensor 100% contíguo `[M, max_seq_len]` FP32 para o indexador DSA.

        @param M Número de tokens no passo (`1.._m_max_scratch`).
        @param max_seq_len Comprimento máximo de contexto da janela (`> dsa_topk`).
        @return Tensor `[M, max_seq_len]` FP32 com `stride == (max_seq_len, 1)` (sempre contíguo).
        @llmdoc Evita fatiamento não-contíguo `[:M, :max_seq_len]` (stride `_buf_idx_scores_cap != max_seq_len`),
                que causava leitura de lixo/`NaN` em `tok >= 1` quando `M > 1` e `2048 < max_seq_len < _buf_idx_scores_cap`.
        """
        if max_seq_len <= self._buf_idx_scores_cap:
            return self._buf_idx_scores.view(-1)[: M * max_seq_len].view(M, max_seq_len)
        return torch.empty((M, max_seq_len), dtype=torch.float32, device=self.device)

    def _pontuador_idx_decode(self) -> tuple[Any, str]:
        """Escolhe o kernel de pontuação do indexador no decode.

        @return Função nativa e o nome dela; as duas opções têm os mesmos argumentos.
        @llmdoc `..._seq_...` não escreve depois do maior comprimento da requisição, e ali ficam pontuações velhas. Só pode andar com
                o Top-K em sequência, que lê apenas `[0, seq_lens[m])`: por isso a condição é a mesma de `_dsa_topk_em_buffers`.
        """
        nome = "mk_m5_dsa_indexer_scores_decode_seq_mfma_fp8"
        fn_pontuar = _simbolo_ctypes(self.lib, nome)
        fn_topk_seq = (
            getattr(self, "_fn_dsa_topk_seq_arvore", None)
            or _simbolo_ctypes(self.lib, "mk_m5_dsa_topk_seq_arvore_f32")
            or _simbolo_ctypes(self.lib, "mk_m5_dsa_topk_seq_f32")
        )
        fn_otimo = _simbolo_ctypes(self.lib, "mk_m5_dsa_topk_fatias_otimo")
        if fn_pontuar is not None and fn_topk_seq is not None and fn_otimo is not None:
            return fn_pontuar, nome
        nome = "mk_m5_dsa_indexer_scores_decode_strided_mfma_fp8"
        return getattr(self.lib, nome), nome

    def _lancar_moe_lateral(
        self, M: int, x_sc: torch.Tensor, bl: Any, ffn_out: torch.Tensor, escrita: tuple[Any, ...] | None = None,
    ) -> None:
        """Lança em `_stream_moe_par` a leitura do atalho (quando `escrita` presente) e o MoE roteado do bloco.

        @param M Número de tokens no passo.
        @param x_sc Entrada do atalho `[M, 5632]` BF16, gravada na abertura dividida (`M <= 16`) ou por `ler_mixer` (`M > 16`).
        @param bl Bloco com os pesos do MoE.
        @param ffn_out Saída `[M, 5632]` BF16.
        @param escrita Fluxos do bloco anterior e a escrita pendente neles (`M <= 16`), ou `None` quando `x_sc` já foi lido (`M > 16`).
        @return None
        @llmdoc Depende só de `_ev_moe_fork` e do MoE anterior, então pode ser chamado antes ou depois do mixer sem mudar o
                cálculo; a ordem decide qual ramo herda a fila de hardware da bifurcação (`MIXER_PRIMEIRO_M_MAX_M5`).
        """
        self._stream_moe_par.wait_event(self._ev_moe_fork)
        if escrita is not None:
            fluxos, *pendente = escrita
            _checar_rc(
                self.lib.mk_m5_wide_abrir_ramo_bf16(
                    fluxos, 0, *pendente, bl.sc_r_logit.data_ptr(), bl.sc_norm_w.data_ptr(), x_sc.data_ptr(),
                    self.eps, M, 0, 0, 0, 0.0, int(self._stream_moe_par.cuda_stream),
                ),
                "mk_m5_wide_abrir_ramo_bf16",
            )
        self._gate_e_moe_decode_em_buffers(
            M, x_sc, bl.moe_gate_down_w, bl.moe_biases,
            bl.moe_w1_u8, bl.moe_s1_u8, bl.moe_w2_u8, bl.moe_s2_u8,
            bl.moe_norm_w, bl.moe_up_w, ffn_out,
            stream_ptr=int(self._stream_moe_par.cuda_stream),
            splitk_buf=self._buf_splitk_parc_par,
        )
        self._ev_moe_join.record(self._stream_moe_par)

    def _passo_decode_em_buffers(
        self,
        B: int,
        usar_poda2: bool,
        max_seq_len: int,
        *,
        T: int = 1,
        modo_spec_gdp: bool = False,
    ) -> None:
        """Executa 1 passo completo dos 52 blocos sobre buffers estáticos `[B * T, ...]` (100% HIP-Graph-safe!).

        @param B Número de sequências (`1..vagas`).
        @param usar_poda2 Quando True, encerra com `mk_m5_poda2_amostrar_leviathan_bf16` (guloso 0-ULP ou `δ = 0`,
                          conforme `_buf_params_lote_gpu`) e, com `modo_spec_gdp`, com `_commit_gdp_spec_all`.
        @param max_seq_len Limite superior de comprimento de sequência no lote (ativa indexador quando `> 2048`).
        @param T Tokens por sequência (`1` no decode padrão, `4` no MTP3, `6` no MTP5, `8` no MTP7/Lookup).
        @param modo_spec_gdp Quando True (`T > 1`), preserva `S_pool`/`conv_state` e grava snapshots.
        @return None
        @llmdoc Zero alocações dinâmicas em `M = B * T <= 32`; usa Top-K nativo no DSA, `gate+down` fundido no MoE
                e commit GDP unificado em 1 único lançamento GPU. O MoE roteado corre em `_stream_moe_par`; o encontro
                das filas é o da abertura do bloco seguinte, onde o ramo do mixer espera o fim do MoE e o ramo do MoE
                espera o fim do mixer. Um buffer lido na abertura só volta a ser gravado depois do encontro seguinte.
        """
        st = self._stream_ptr()
        M = B * T
        streams = self._buf_streams[:M]
        x_mixer = self._buf_x_mixer[:M]
        x_sc = self._buf_x_sc[:M]
        x_ffn = self._buf_x_ffn[:M]
        mixer_out = self._buf_mixer_out[:M]
        ffn_out = self._buf_ffn_out[:M]
        sh_out = self._buf_sh_out[:M]
        h_final = self._buf_h_final[:M]

        _checar_rc(
            self.lib.mk_m5_embed_wide_init_bf16(
                self._buf_tok_in[:M].data_ptr(),
                self.tok_embeddings.data_ptr(),
                streams.data_ptr(),
                M,
                st,
            ),
            "mk_m5_embed_wide_init_bf16",
        )

        slot_ids_ptr = self._buf_slot_ids[:B].data_ptr()
        tok_to_req_ptr = self._buf_tok_to_req[:M].data_ptr()
        kv_slot_map_ptr = self._buf_kv_slot_map[:M].data_ptr()
        seq_lens_ptr = self._buf_seq_lens[:M].data_ptr()
        bt_ptr = self._buf_block_table[:B].data_ptr()

        def ler_mixer(bloco: _BlocoPesosM5 | None, *args: Any) -> None:
            # A leitura que alimenta um DSA com indexador já grava a LayerNorm de `x_mixer` em `_buf_idx_qln`.
            if bloco is not None and bloco.mixer == "dsa" and max_seq_len > self.dsa_topk:
                rc = self.lib.mk_m5_wide_write_read_norm_ln_bf16(
                    *args, bloco.idx_q_ln_w.data_ptr(), bloco.idx_q_ln_b.data_ptr(),
                    self._buf_idx_qln[:M].data_ptr(), self.idx_eps, st,
                )
            else:
                rc = self.lib.mk_m5_wide_write_read_norm_bf16(*args, st)
            _checar_rc(rc, "mk_m5_wide_write_read_norm_bf16")

        abrir_dividido = M <= ABRIR_RAMO_DIVIDIDO_M_MAX_M5
        escrita_ramo: tuple[Any, ...] | None = None
        livres: tuple[torch.Tensor, ...] | None = None

        def abrir_bloco(prox: _BlocoPesosM5 | None, veio_de_moe: bool, *pendente: Any) -> None:
            # Em `M <= 16` (`abrir_dividido`, `ABRIR_RAMO_DIVIDIDO_M_MAX_M5 = 16`), cada ramo de um bloco MoE abre com sua própria leitura (`mk_m5_wide_abrir_ramo_bf16`);
            # em `M > 16` (`M = 32`), `ler_mixer` emite `x_mixer` e `x_sc` juntos em 1 único kernel sem duplicar `[M, 3, 5632]`.
            nonlocal streams, mixer_out, ffn_out, sh_out, livres, escrita_ramo
            st_principal = torch.cuda.current_stream(self.device)
            abre_moe = prox is not None and prox.ffn == "moe"
            if not abrir_dividido:
                if veio_de_moe:
                    st_principal.wait_event(self._ev_moe_join)
                ler_mixer(
                    prox,
                    streams.data_ptr(), *pendente,
                    prox.attn_r_logit.data_ptr() if prox is not None else self.wide_readout_logit.data_ptr(),
                    prox.attn_norm_w.data_ptr() if prox is not None else self.norm_weight.data_ptr(),
                    x_mixer.data_ptr() if prox is not None else h_final.data_ptr(),
                    prox.sc_r_logit.data_ptr() if abre_moe else 0,
                    prox.sc_norm_w.data_ptr() if abre_moe else 0,
                    x_sc.data_ptr() if abre_moe else 0,
                    self.eps, M,
                )
                if abre_moe:
                    self._ev_moe_fork.record(st_principal)
                return
            if abre_moe:
                self._ev_moe_fork.record(st_principal)
            if veio_de_moe:
                st_principal.wait_event(self._ev_moe_join)
            if not abre_moe:
                ler_mixer(
                    prox,
                    streams.data_ptr(), *pendente,
                    prox.attn_r_logit.data_ptr() if prox is not None else self.wide_readout_logit.data_ptr(),
                    prox.attn_norm_w.data_ptr() if prox is not None else self.norm_weight.data_ptr(),
                    x_mixer.data_ptr() if prox is not None else h_final.data_ptr(),
                    0, 0, 0, self.eps, M,
                )
                return
            if livres is None:
                livres = tuple(b[:M] for b in self._bufs_troca_ramos)
            com_ln = prox.mixer == "dsa" and max_seq_len > self.dsa_topk
            escrita_ramo = (streams.data_ptr(), *pendente)
            _checar_rc(
                self.lib.mk_m5_wide_abrir_ramo_bf16(
                    streams.data_ptr(), livres[0].data_ptr(), *pendente,
                    prox.attn_r_logit.data_ptr(), prox.attn_norm_w.data_ptr(), x_mixer.data_ptr(), self.eps, M,
                    prox.idx_q_ln_w.data_ptr() if com_ln else 0, prox.idx_q_ln_b.data_ptr() if com_ln else 0,
                    self._buf_idx_qln[:M].data_ptr() if com_ln else 0, self.idx_eps, st,
                ),
                "mk_m5_wide_abrir_ramo_bf16",
            )
            (streams, mixer_out, ffn_out, sh_out), livres = livres, (streams, mixer_out, ffn_out, sh_out)

        bl0 = self.blocos[0]
        bl0_sc = bl0.ffn == "moe"
        ler_mixer(
            bl0,
            streams.data_ptr(), 0, 0, 0, 0, self.max_forget,
            bl0.attn_r_logit.data_ptr(), bl0.attn_norm_w.data_ptr(), x_mixer.data_ptr(),
            bl0.sc_r_logit.data_ptr() if bl0_sc else 0,
            bl0.sc_norm_w.data_ptr() if bl0_sc else 0,
            x_sc.data_ptr() if bl0_sc else 0,
            self.eps, M,
        )
        if bl0_sc:
            self._ev_moe_fork.record(torch.cuda.current_stream(self.device))

        n_blocos = len(self.blocos)
        for bi in range(n_blocos):
            bl = self.blocos[bi]
            if bl.ffn == "moe" and M > MIXER_PRIMEIRO_M_MAX_M5:
                assert (not abrir_dividido) or (escrita_ramo is not None) or (bi == 0)
                self._lancar_moe_lateral(M, x_sc, bl, ffn_out, escrita_ramo if (abrir_dividido and bi > 0) else None)
            if bl.mixer == "gdp":
                qkv_gate_db = self._buf_qkv_gate_db[:M]
                self._gemm_bf16_decode(x_mixer, bl.gdp_wqkv_gate_db, qkv_gate_db)
                gdp_cnt = getattr(self, "_buf_gdp_onorm_cnt_u32", None)
                if modo_spec_gdp:
                    fn_gdp_spec4 = _simbolo_ctypes(self.lib, "mk_m5_gdp_spec_strided_4cta_bf16")
                    if fn_gdp_spec4 is not None and gdp_cnt is not None:
                        _checar_rc(
                            fn_gdp_spec4(
                                qkv_gate_db.data_ptr(),
                                self.gdp_conv[bl.gdp_idx].data_ptr(),
                                self._buf_gdp_conv_ring[bl.gdp_idx].data_ptr(),
                                bl.gdp_conv_w.data_ptr(),
                                bl.gdp_a_log.data_ptr(),
                                bl.gdp_dt_bias.data_ptr(),
                                self.gdp_S[bl.gdp_idx].data_ptr(),
                                self._buf_gdp_S_snap[bl.gdp_idx].data_ptr(),
                                slot_ids_ptr,
                                self._buf_gdp_of32[:M].data_ptr(),
                                gdp_cnt.data_ptr(),
                                bl.gdp_o_norm_w.data_ptr(),
                                self._buf_gdp_onorm[:M].data_ptr(),
                                B, T, self.gdp_lower_bound, self.eps, st,
                            ),
                            "mk_m5_gdp_spec_strided_4cta_bf16",
                        )
                    else:
                        _checar_rc(
                            self.lib.mk_m5_gdp_spec_strided_bf16(
                                qkv_gate_db.data_ptr(),
                                self.gdp_conv[bl.gdp_idx].data_ptr(),
                                self._buf_gdp_conv_ring[bl.gdp_idx].data_ptr(),
                                bl.gdp_conv_w.data_ptr(),
                                bl.gdp_a_log.data_ptr(),
                                bl.gdp_dt_bias.data_ptr(),
                                self.gdp_S[bl.gdp_idx].data_ptr(),
                                self._buf_gdp_S_snap[bl.gdp_idx].data_ptr(),
                                slot_ids_ptr,
                                self._buf_gdp_of32[:M].data_ptr(),
                                bl.gdp_o_norm_w.data_ptr(),
                                self._buf_gdp_onorm[:M].data_ptr(),
                                B, T, self.gdp_lower_bound, self.eps, st,
                            ),
                            "mk_m5_gdp_spec_strided_bf16",
                        )
                else:
                    fn_gdp_comp4 = _simbolo_ctypes(self.lib, "mk_m5_gdp_completo_strided_4cta_bf16")
                    if fn_gdp_comp4 is not None and gdp_cnt is not None:
                        _checar_rc(
                            fn_gdp_comp4(
                                qkv_gate_db.data_ptr(),
                                self.gdp_conv[bl.gdp_idx].data_ptr(),
                                bl.gdp_conv_w.data_ptr(),
                                bl.gdp_a_log.data_ptr(),
                                bl.gdp_dt_bias.data_ptr(),
                                self.gdp_S[bl.gdp_idx].data_ptr(),
                                slot_ids_ptr,
                                self._buf_gdp_of32[:M].data_ptr(),
                                gdp_cnt.data_ptr(),
                                bl.gdp_o_norm_w.data_ptr(),
                                self._buf_gdp_onorm[:M].data_ptr(),
                                B, T, self.gdp_lower_bound, self.eps, st,
                            ),
                            "mk_m5_gdp_completo_strided_4cta_bf16",
                        )
                    else:
                        _checar_rc(
                            self.lib.mk_m5_gdp_completo_strided_bf16(
                                qkv_gate_db.data_ptr(),
                                self.gdp_conv[bl.gdp_idx].data_ptr(),
                                bl.gdp_conv_w.data_ptr(),
                                bl.gdp_a_log.data_ptr(),
                                bl.gdp_dt_bias.data_ptr(),
                                self.gdp_S[bl.gdp_idx].data_ptr(),
                                slot_ids_ptr,
                                self._buf_gdp_of32[:M].data_ptr(),
                                bl.gdp_o_norm_w.data_ptr(),
                                self._buf_gdp_onorm[:M].data_ptr(),
                                B, T, self.gdp_lower_bound, self.eps, st,
                            ),
                            "mk_m5_gdp_completo_strided_bf16",
                        )
                self._gemm_bf16_decode(self._buf_gdp_onorm[:M], bl.gdp_wo, mixer_out)
            else:
                qkv_idx = self._buf_dsa_qkv_idx[:M]
                qb = self._buf_idx_qb[:M]
                qb_parc_ptr = 0
                com_indexador = max_seq_len > self.dsa_topk
                sk_parc = getattr(self, "_buf_splitk_parc", None)
                if com_indexador and M <= 16 and sk_parc is not None:
                    # `qkv_idx` e `q_idx` são independentes e dividem a grade de um só lançamento.
                    _checar_rc(
                        self.lib.mk_m5_dsa_projetar_qkv_qb_bf16(
                            x_mixer.data_ptr(), bl.dsa_wqkv_idx.data_ptr(), qkv_idx.data_ptr(),
                            self._buf_idx_qln[:M].data_ptr(), bl.idx_wq_b.data_ptr(),
                            sk_parc.data_ptr(), qb.data_ptr(), M, st,
                        ),
                        "mk_m5_dsa_projetar_qkv_qb_bf16",
                    )
                    qb_parc_ptr = sk_parc.data_ptr() if M > 1 else 0
                else:
                    self._gemm_bf16_decode(x_mixer, bl.dsa_wqkv_idx, qkv_idx)
                    if com_indexador:
                        self._gemm_bf16_decode(self._buf_idx_qln[:M], bl.idx_wq_b, qb)
                _checar_rc(
                    self.lib.mk_m5_dsa_gravar_kv_idx_fp8(
                        qkv_idx.data_ptr(), self.dsa_kv_cache[bl.dsa_idx].data_ptr(),
                        bl.idx_k_ln_w.data_ptr(), bl.idx_k_ln_b.data_ptr(),
                        self.dsa_idx_cache[bl.dsa_idx].data_ptr(), kv_slot_map_ptr,
                        qb_parc_ptr, qb.data_ptr(), self.idx_eps, 1e-10, M, self.tam_pagina, st,
                    ),
                    "mk_m5_dsa_gravar_kv_idx_fp8",
                )

                topk_ptr = 0
                if com_indexador:
                    scores_idx = self._obter_scores_idx_contiguos(M, max_seq_len)
                    fn_pontuar, nome_pontuar = self._pontuador_idx_decode()
                    _checar_rc(
                        fn_pontuar(
                            self._buf_idx_qb[:M].data_ptr(),
                            qkv_idx.data_ptr() + 8832 * 2,
                            self.dsa_idx_cache[bl.dsa_idx].data_ptr(),
                            bt_ptr, tok_to_req_ptr, seq_lens_ptr, scores_idx.data_ptr(),
                            B, T, max_seq_len, self._max_pags_por_seq, self.tam_pagina, 8840, st,
                        ),
                        nome_pontuar,
                    )
                    self._seq_lens_topk_ptr = seq_lens_ptr
                    try:
                        topk_ptr = self._dsa_topk_em_buffers(scores_idx, M, max_seq_len)
                    finally:
                        self._seq_lens_topk_ptr = 0

                _checar_rc(
                    self.lib.mk_m5_dsa_attn_splitkv_strided_fp8(
                        qkv_idx.data_ptr(), self.dsa_kv_cache[bl.dsa_idx].data_ptr(), bt_ptr,
                        tok_to_req_ptr, seq_lens_ptr, topk_ptr,
                        self._buf_dsa_pout[:M].data_ptr(), self._buf_dsa_plse[:M].data_ptr(),
                        self._buf_dsa_aout[:M].data_ptr(),
                        M, self._max_pags_por_seq, self.tam_pagina, self.dsa_topk, self._n_splits_dsa, 8840, st,
                    ),
                    "mk_m5_dsa_attn_splitkv_strided_fp8",
                )
                self._gemm_bf16_decode(self._buf_dsa_aout[:M].view(M, 8192), bl.dsa_wo, mixer_out)

            prox = self.blocos[bi + 1] if (bi + 1 < n_blocos) else None
            if bl.ffn == "none":
                abrir_bloco(
                    prox, False, mixer_out.data_ptr(), 0, bl.attn_w_logit.data_ptr(), bl.attn_ret_logit.data_ptr(), self.max_forget,
                )
                continue

            _checar_rc(
                self.lib.mk_m5_wide_write_read_norm_bf16(
                    streams.data_ptr(), mixer_out.data_ptr(), 0,
                    bl.attn_w_logit.data_ptr(), bl.attn_ret_logit.data_ptr(), self.max_forget,
                    bl.ffn_r_logit.data_ptr(), bl.ffn_norm_w.data_ptr(), x_ffn.data_ptr(),
                    0, 0, 0, self.eps, M, st,
                ),
                "mk_m5_wide_write_read_norm_bf16",
            )

            extra_ptr = 0
            if bl.ffn == "dense":
                self._gemm_bf16_decode(x_ffn, bl.dense_w1, self._buf_dense_h[:M], aplicar_relu2=1)
                self._gemm_bf16_decode(self._buf_dense_h[:M], bl.dense_w2, ffn_out)
            else:
                self._gemm_bf16_decode(x_ffn, bl.moe_sh_w1, self._buf_sh_h[:M], aplicar_relu2=1)
                self._gemm_bf16_decode(self._buf_sh_h[:M], bl.moe_sh_w2, sh_out)
                if M <= MIXER_PRIMEIRO_M_MAX_M5:
                    assert (not abrir_dividido) or (escrita_ramo is not None) or (bi == 0)
                    self._lancar_moe_lateral(M, x_sc, bl, ffn_out, escrita_ramo if (abrir_dividido and bi > 0) else None)
                extra_ptr = sh_out.data_ptr()

            abrir_bloco(
                prox, bl.ffn == "moe", ffn_out.data_ptr(), extra_ptr,
                bl.ffn_w_logit.data_ptr(), bl.ffn_ret_logit.data_ptr(), self.max_forget,
            )

        if usar_poda2:
            _checar_rc(
                self.lib.mk_m5_poda2_amostrar_leviathan_bf16(
                    h_final.data_ptr(),
                    self.output_weight.data_ptr(),
                    self.poda_w_i8.data_ptr(),
                    self.poda_scale.data_ptr(),
                    self.poda_err.data_ptr(),
                    self._buf_poda_n1[:M].data_ptr(),
                    self._buf_poda_mlo[:M].data_ptr(),
                    self._buf_poda_hi[:M].data_ptr(),
                    self._buf_poda_cids[:M].data_ptr(),
                    self._buf_poda_ccnt[:M].data_ptr(),
                    self._buf_poda_err[:M].data_ptr(),
                    self._buf_tok_in[:M].data_ptr() if T > 1 else 0,
                    self._buf_params_lote_gpu[:B].data_ptr(),
                    self._buf_poda_tok[:M].data_ptr(),
                    self._buf_poda_lgt[:M].data_ptr(),
                    self._buf_poda_aceita_flag[:M].data_ptr(),
                    self._buf_spec_n_aceitos[:B].data_ptr(),
                    self._buf_spec_emit[:M].data_ptr(),
                    B,
                    T,
                    VOCAB_M5,
                    4096,
                    st,
                ),
                "mk_m5_poda2_amostrar_leviathan_bf16",
            )
            if modo_spec_gdp:
                self._commit_gdp_spec_all(B, T)

    def _chamar_poda2_draft_mtp(self, h_poda: torch.Tensor, m_poda: int, st: int) -> None:
        """Executa a cabeça de rascunho PODA2 do MTP (2-estágios `0-ULP` FP4/BF16 ou fallback Fase 1 INT8).

        @param h_poda Tensor oculto pós-norm do MTP `[m_poda, 5632]` BF16.
        @param m_poda Número de tokens (`1..vagas`) a projetar sobre o vocabulário.
        @param st Ponteiro `hipStream_t` ativo.
        @return None
        @llmdoc Quando `poda_w_i4` está ativa, usa `mk_m5_poda2_draft_argmax_2estagios_bf16` (`1.26x` mais rápida
                em `M=1` e `0-ULP` bit-exata contra `output.weight` BF16). Grava diretamente em `_buf_poda_tok[:m_poda]`
                e `_buf_poda_err[:m_poda]`. O Trunk permanece 100% na PODA2 exata + verificação Leviathan `δ=0`.
        """
        w_i4 = getattr(self, "poda_w_i4", None)
        if w_i4 is not None:
            _checar_rc(
                self.lib.mk_m5_poda2_draft_argmax_2estagios_bf16(
                    h_poda.data_ptr(),
                    self.output_weight.data_ptr(),
                    w_i4.data_ptr(),
                    self.poda_scale_i4.data_ptr(),
                    self.poda_err_i4.data_ptr(),
                    self._buf_poda_hi[:m_poda].data_ptr(),
                    self._buf_poda_draft_vals[:m_poda].data_ptr(),
                    self._buf_poda_draft_ids[:m_poda].data_ptr(),
                    self._buf_poda_tok[:m_poda].data_ptr(),
                    self._buf_poda_err[:m_poda].data_ptr(),
                    m_poda,
                    VOCAB_M5,
                    st,
                ),
                "mk_m5_poda2_draft_argmax_2estagios_bf16",
            )
            return
        _checar_rc(
            self.lib.mk_m5_poda2_draft_argmax_fase1_bf16(
                h_poda.data_ptr(),
                self.poda_w_i8.data_ptr(),
                self.poda_scale.data_ptr(),
                self._buf_poda_draft_vals[:m_poda].data_ptr(),
                self._buf_poda_draft_ids[:m_poda].data_ptr(),
                self._buf_poda_tok[:m_poda].data_ptr(),
                self._buf_poda_err[:m_poda].data_ptr(),
                m_poda,
                VOCAB_M5,
                st,
            ),
            "mk_m5_poda2_draft_argmax_fase1_bf16",
        )

    def _gravar_kv_mtp(
        self,
        qkv: torch.Tensor,
        passo_qkv: int,
        ikw: torch.Tensor,
        passo_ikw: int,
        col_ik: int,
        slot_map: torch.Tensor,
        M: int,
        st: int,
    ) -> None:
        """Grava K e V (BF16) e a chave do indexador (FP8) do cabeçote MTP lendo direto das projeções.

        @param qkv Projeção com `K` em `[8192, 8448)` e `V` em `[8448, 8704)`.
        @param passo_qkv Colunas de `qkv` (`8840` no decode, `8704` no prefill).
        @param ikw Projeção que contém a chave do indexador.
        @param passo_ikw Colunas de `ikw` (`8840` no decode, `136` no prefill).
        @param col_ik Primeira coluna da chave do indexador em `ikw` (`8704` no decode, `0` no prefill).
        @param slot_map Índice físico por token `[M]` int32.
        @param M Número de tokens.
        @param st Ponteiro `hipStream_t` ativo.
        @return None
        @llmdoc Caminho único do decode e do prefill para o cache do `mtp_layers.0`.
        """
        mtp = self._mtp
        _checar_rc(
            self.lib.mk_m5_dsa_kv_write_strided_bf16(
                qkv.data_ptr(), self.mtp_k_cache.data_ptr(), self.mtp_v_cache.data_ptr(),
                slot_map.data_ptr(), M, self.tam_pagina, passo_qkv, st,
            ),
            "mk_m5_dsa_kv_write_strided_bf16",
        )
        _checar_rc(
            self.lib.mk_m5_dsa_indexer_k_write_strided_fp8(
                ikw.data_ptr(), mtp.idx_k_ln_w.data_ptr(), mtp.idx_k_ln_b.data_ptr(),
                self.mtp_idx_cache.data_ptr(), slot_map.data_ptr(),
                self.idx_eps, 1e-10, M, self.tam_pagina, passo_ikw, col_ik, st,
            ),
            "mk_m5_dsa_indexer_k_write_strided_fp8",
        )

    def _atencao_mtp_em_buffers(
        self,
        x_norm: torch.Tensor,
        qkv_idx: torch.Tensor,
        tok_to_req: torch.Tensor,
        seq_lens: torch.Tensor,
        B: int,
        T: int,
        max_seq_len: int,
        mixer_out: torch.Tensor,
        st: int,
    ) -> None:
        """Executa indexador, Top-K, atenção DSA BF16 e projeção `wo` do cabeçote MTP para `B * T` tokens.

        @param x_norm Entrada normalizada `[B * T, 5632]` BF16.
        @param qkv_idx Projeção fundida `[B * T, 8840]` BF16 (`Q | K | V | ik | iw`).
        @param tok_to_req Requisição de cada token `[B * T]` int32.
        @param seq_lens Comprimento causal por token `[B * T]` int32.
        @param B Sequências.
        @param T Tokens por sequência (`1..8`).
        @param max_seq_len Limite de contexto; o indexador só roda acima de `dsa_topk`.
        @param mixer_out Saída `[B * T, 5632]` BF16.
        @param st Ponteiro `hipStream_t` ativo.
        @return None
        @llmdoc `Q` e `iw` são lidos direto de `qkv_idx`, sem desempacotar.
        """
        mtp = self._mtp
        M = B * T
        bt_ptr = self._buf_block_table.data_ptr()
        topk_ptr = 0
        if max_seq_len > self.dsa_topk:
            _checar_rc(
                self.lib.mk_m5_layernorm_bf16(
                    x_norm.data_ptr(), mtp.idx_q_ln_w.data_ptr(), mtp.idx_q_ln_b.data_ptr(),
                    self._buf_idx_qln[:M].data_ptr(), self.idx_eps, M, DIM_OCULTA_M5, st,
                ),
                "mk_m5_layernorm_bf16",
            )
            self._gemm_bf16_decode(self._buf_idx_qln[:M], mtp.idx_wq_b, self._buf_idx_qb[:M])
            scores_idx = self._obter_scores_idx_contiguos(M, max_seq_len)
            fn_pontuar, nome_pontuar = self._pontuador_idx_decode()
            _checar_rc(
                fn_pontuar(
                    self._buf_idx_qb[:M].data_ptr(),
                    qkv_idx.data_ptr() + 8832 * 2,
                    self.mtp_idx_cache.data_ptr(), bt_ptr,
                    tok_to_req.data_ptr(), seq_lens.data_ptr(), scores_idx.data_ptr(),
                    B, T, max_seq_len, self._max_pags_por_seq, self.tam_pagina, 8840, st,
                ),
                nome_pontuar,
            )
            self._seq_lens_topk_ptr = seq_lens.data_ptr()
            try:
                topk_ptr = self._dsa_topk_em_buffers(scores_idx, M, max_seq_len)
            finally:
                self._seq_lens_topk_ptr = 0
        fn_attn_mtp = _simbolo_ctypes(self.lib, "mk_m5_dsa_attn_splitkv_mfma_bf16")
        nome_attn_mtp = "mk_m5_dsa_attn_splitkv_mfma_bf16"
        if fn_attn_mtp is None:
            fn_attn_mtp = self.lib.mk_m5_dsa_attn_splitkv_bf16
            nome_attn_mtp = "mk_m5_dsa_attn_splitkv_bf16"
        _checar_rc(
            fn_attn_mtp(
                qkv_idx.data_ptr(), self.mtp_k_cache.data_ptr(), self.mtp_v_cache.data_ptr(),
                bt_ptr, tok_to_req.data_ptr(), seq_lens.data_ptr(), topk_ptr,
                self._buf_dsa_pout[:M].data_ptr(), self._buf_dsa_plse[:M].data_ptr(),
                self._buf_dsa_aout[:M].data_ptr(),
                M, self._max_pags_por_seq, self.tam_pagina, self.dsa_topk, self._n_splits_dsa, 8840, st,
            ),
            nome_attn_mtp,
        )
        self._gemm_bf16_decode(self._buf_dsa_aout[:M].view(M, 8192), mtp.dsa_wo, mixer_out)

    def _rmsnorm_add2_mtp(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        res: torch.Tensor,
        norm_w: torch.Tensor,
        out: torch.Tensor,
        M: int,
        st: int,
    ) -> None:
        """Funde `residual += bf16(x1 + x2)` + `out = rmsnorm(residual, norm_w)` em 1 kernel HIP (`0-ULP`).

        @param x1 Primeira parcela `[M, 5632]` BF16 (`ffn_out`).
        @param x2 Segunda parcela `[M, 5632]` BF16 (`sh_out`).
        @param res Residual `[M, 5632]` BF16 atualizado in-place.
        @param norm_w Peso RMSNorm `[5632]` BF16 (`mtp.norm`).
        @param out Saída normalizada `[M, 5632]` BF16.
        @param M Número de tokens (`1..32`).
        @param st Ponteiro `hipStream_t` ativo.
        @return None
        @llmdoc Elimina 100% de `at::native::vectorized_elementwise_kernel` na camada MTP (`B=1` e `B>1`).
        """
        fn_add2 = getattr(self.lib, "mk_m5_add2_rmsnorm_bf16", None)
        if fn_add2 is not None:
            _checar_rc(
                fn_add2(
                    x1.data_ptr(), x2.data_ptr(), res.data_ptr(),
                    norm_w.data_ptr(), out.data_ptr(),
                    self.eps, M, DIM_OCULTA_M5, st,
                ),
                "mk_m5_add2_rmsnorm_bf16",
            )
            return
        x1.add_(x2)
        _checar_rc(
            self.lib.mk_m5_rmsnorm_bf16(
                x1.data_ptr(), res.data_ptr(), norm_w.data_ptr(), out.data_ptr(),
                self.eps, M, DIM_OCULTA_M5, st,
            ),
            "mk_m5_rmsnorm_bf16",
        )

    def _mtp_passo_em_buffers(
        self,
        M: int,
        max_seq_len: int,
        usar_poda2_greedy: bool,
        *,
        h_in_override: torch.Tensor | None = None,
        out_override: torch.Tensor | None = None,
        poda2_todos: bool = False,
        B_idx: int,
        T_idx: int,
    ) -> None:
        """Executa 1 passo do cabeçote nativo `mtp_layers.0` (single-stream DSA BF16 + MoE MXFP4) sobre buffers estáticos.

        @param M Número de tokens (`1..32`).
        @param max_seq_len Limite de contexto para ativar o indexador DSA do MTP quando `> 2048`.
        @param usar_poda2_greedy Se True, dispara CABECA-PODA INT8 0-ULP sobre `out_final[M-1:M]` (ou `out_final[:M]`).
        @param h_in_override Tensor opcional `[M, 5632]` substituindo `_buf_mtp_h_in[:M]` (zero cópia no grafo encadeado).
        @param out_override Tensor opcional `[M, 5632]` substituindo `_buf_mtp_out[:M]`.
        @param poda2_todos Se True, executa CABECA-PODA sobre todos os `M` tokens em vez de apenas `out_final[M-1:M]`.
        @param B_idx Sequências do passo (`B_idx * T_idx == M`).
        @param T_idx Tokens por sequência (`1..8`).
        @return None
        @llmdoc Usa `_buf_mtp_tok_in[:M]`, `h_in_override` (ou `_buf_mtp_h_in[:M]`), `_buf_kv_slot_map[:M]` e `_buf_seq_lens[:M]`.
        """
        mtp = self._mtp
        st = self._stream_ptr()
        eh = self._buf_mtp_eh[:M]
        res = self._buf_mtp_res[:M]
        x_norm = self._buf_mtp_x[:M]
        mixer_out = self._buf_mixer_out[:M]
        ffn_out = self._buf_ffn_out[:M]
        sh_out = self._buf_sh_out[:M]
        h_in_src = h_in_override if h_in_override is not None else self._buf_mtp_h_in[:M]
        out_final = out_override if out_override is not None else self._buf_mtp_out[:M]

        # 1) cat([RMSNorm(emb, mtp_norm_e), RMSNorm(h, mtp_norm_h)]) -> mtp_linear -> res
        _checar_rc(
            self.lib.mk_m5_mtp_combinar_eh_bf16(
                self._buf_mtp_tok_in[:M].data_ptr(),
                self.tok_embeddings.data_ptr(),
                h_in_src.data_ptr(),
                mtp.norm_e.data_ptr(),
                mtp.norm_h.data_ptr(),
                eh.data_ptr(),
                self.eps, M, st,
            ),
            "mk_m5_mtp_combinar_eh_bf16",
        )
        self._gemm_bf16_decode(eh, mtp.linear, res)

        # 2) attention_norm -> DSA BF16 paged
        _checar_rc(
            self.lib.mk_m5_rmsnorm_bf16(res.data_ptr(), 0, mtp.attn_norm.data_ptr(), x_norm.data_ptr(), self.eps, M, DIM_OCULTA_M5, st),
            "mk_m5_rmsnorm_bf16",
        )
        qkv_idx = self._buf_dsa_qkv_idx[:M]
        self._gemm_bf16_decode(x_norm, mtp.dsa_wqkv_idx, qkv_idx)
        self._gravar_kv_mtp(qkv_idx, 8840, qkv_idx, 8840, 8704, self._buf_kv_slot_map[:M], M, st)
        self._atencao_mtp_em_buffers(
            x_norm, qkv_idx, self._buf_tok_to_req[:M], self._buf_seq_lens[:M], B_idx, T_idx, max_seq_len, mixer_out, st,
        )

        # 3) residual += mixer_out; x_norm = rmsnorm(residual, ffn_norm)
        _checar_rc(
            self.lib.mk_m5_rmsnorm_bf16(
                mixer_out.data_ptr(), res.data_ptr(), mtp.ffn_norm.data_ptr(), x_norm.data_ptr(),
                self.eps, M, DIM_OCULTA_M5, st,
            ),
            "mk_m5_rmsnorm_bf16",
        )

        # 4) Latent MoE MXFP4 (SEM shortcut: routed_in == x_norm!) + shared expert
        self._gemm_bf16_decode(x_norm, mtp.moe_sh_w1, self._buf_sh_h[:M], aplicar_relu2=1)
        self._gemm_bf16_decode(self._buf_sh_h[:M], mtp.moe_sh_w2, sh_out)
        self._gate_e_moe_decode_em_buffers(
            M, x_norm, mtp.moe_gate_down_w, mtp.moe_biases,
            mtp.moe_w1_u8, mtp.moe_s1_u8, mtp.moe_w2_u8, mtp.moe_s2_u8,
            mtp.moe_norm_w, mtp.moe_up_w, ffn_out,
        )
        # 5) residual += bf16(ffn_out + sh_out); out_final = rmsnorm(residual, mtp_norm) — 1 kernel HIP 0-ULP!
        self._rmsnorm_add2_mtp(ffn_out, sh_out, res, mtp.norm, out_final, M, st)

        if usar_poda2_greedy:
            if poda2_todos:
                h_poda = out_final[:M]
                m_poda = M
            else:
                h_poda = out_final[M - 1 : M]
                m_poda = 1
            self._chamar_poda2_draft_mtp(h_poda, m_poda, st)

    @torch.no_grad()
    def _prefill_mtp_chunk(
        self,
        ids_next: list[int],
        h_trunk: torch.Tensor,
        paginas_seq: list[int],
        pos_ini: int,
        imagens: ImagensPromptMistral | None = None,
    ) -> None:
        """Popula o cache KV BF16 e o indexador FP8 do cabeçote MTP durante o prefill (`pos_ini..pos_ini+L-1`).

        @param ids_next Tokens `ids[p + 1]` correspondentes às posições `p` de `h_trunk`.
        @param h_trunk Estados ocultos pós-norm do trunk `[L, 5632]` BF16.
        @param paginas_seq Páginas físicas da sequência.
        @param pos_ini Posição inicial de escrita no cache KV do MTP.
        @param imagens Imagens do pedido, ou None. O MTP lê os mesmos vetores de imagem que o tronco, como no oficial.
        @return None
        @llmdoc Executa apenas a projeção QKV/indexer e escrita de cache do bloco `mtp_layers.0` (sem precisar
                computar a FFN/MoE do MTP nos tokens intermediários do prompt, economizando > 85% do tempo!).
        """
        if not ids_next:
            return
        mtp = self._mtp
        st = self._stream_ptr()
        L = len(ids_next)
        a = self._arena_prefill
        eh, res, x_norm, qkv_idx = (a[n][:L] for n in ("mtp_eh", "mtp_res", "mtp_x", "mtp_qkv_idx"))
        if getattr(self, "_buf_pf_tids_gpu", None) is not None and L <= self._buf_pf_tids_gpu.shape[0]:
            tids, slot_map, _seq, _bt = self._enviar_metadados_prefill(ids_next, paginas_seq, pos_ini)
        else:
            tids = torch.tensor(ids_next, dtype=torch.long, device=self.device)
            slot_map = torch.tensor(
                [paginas_seq[(pos_ini + i) // self.tam_pagina] * self.tam_pagina + ((pos_ini + i) % self.tam_pagina) for i in range(L)],
                dtype=torch.int32, device=self.device,
            )
        embeddings = self.tok_embeddings
        if imagens is not None:
            # O kernel busca a linha `tids[i]` de uma tabela: aqui a tabela são as próprias entradas, já com as imagens.
            embeddings = torch.index_select(self.tok_embeddings, 0, tids, out=a["ffn_out"][:L])
            self._injetar_imagens(imagens, pos_ini + 1, embeddings)
            tids = torch.arange(L, dtype=torch.long, device=self.device)
        _checar_rc(
            self.lib.mk_m5_mtp_combinar_eh_bf16(
                tids.data_ptr(), embeddings.data_ptr(), h_trunk.data_ptr(),
                mtp.norm_e.data_ptr(), mtp.norm_h.data_ptr(), eh.data_ptr(),
                self.eps, L, st,
            ),
            "mk_m5_mtp_combinar_eh_bf16",
        )
        torch.mm(eh, mtp.linear.t(), out=res)
        _checar_rc(
            self.lib.mk_m5_rmsnorm_bf16(res.data_ptr(), 0, mtp.attn_norm.data_ptr(), x_norm.data_ptr(), self.eps, L, DIM_OCULTA_M5, st),
            "mk_m5_rmsnorm_bf16",
        )
        torch.mm(x_norm, mtp.dsa_wqkv_idx.t(), out=qkv_idx)
        self._gravar_kv_mtp(qkv_idx, 8840, qkv_idx, 8840, 8704, slot_map, L, st)

    def _bucket_ctx_grafo(self, seq_len: int) -> int:
        """Arredonda `seq_len` para o bucket de captura HIP Graph (`2048`, `4096`, ..., `24576`, ..., `1048576`).

        @param seq_len Comprimento atual da sequência (inclusivo).
        @return Limite `max_seq_cap` do grafo HIP correspondente (`<= 2048` dispensa indexador; `0` quando `usar_hip_graph=False`).
        @llmdoc Inclui o bucket intermediário `24576` entre `16384` e `32768` para reduzir trabalho desperdiçado do
                indexador DSA em contextos de 16k..24k, mantendo decode 100% em HIP Graph até `1M` quando `usar_hip_graph=True`.
        """
        if not bool(getattr(self, "usar_hip_graph", True)):
            return 0
        if seq_len <= self.dsa_topk:
            return self.dsa_topk
        for cap in (4096, 8192, 16384, 24576, 32768, 65536, 131072, 262144, 524288, 1048576):
            if seq_len <= cap and cap <= self._buf_idx_scores_cap:
                return cap
        return 0

    def _mtp3_chain_em_buffers(self, k: int, max_seq_len: int, prof: int = 3) -> None:
        """Encadeia `prof` (`3`, `5` ou `7`) passos greedy de MTP (`d1 -> ... -> d_{prof}`) 100% em GPU sem sync CPU!

        @param k Número de tokens aceitos no passo anterior (`1..8`).
        @param max_seq_len Capacidade de contexto do grafo (`2048`, `4096`, ...).
        @param prof Profundidade do encadeamento MTP (`3` -> `T=4`, `5` -> `T=6`, `7` -> `T=8`).
        @return None
        @llmdoc Grava `d1..d_{prof}` diretamente em `self._buf_tok_in[1..prof]` usando ping-pong sem cópia entre
                `_buf_mtp_out` e `_buf_mtp_out2` e acumula eventuais flags em `self._buf_mtp_chain_err[0]`.
        """
        st = self._stream_ptr()
        bt0_ptr = self._buf_block_table[0].data_ptr()
        poda_tok_ptr = self._buf_poda_tok.data_ptr()
        poda_err_ptr = self._buf_poda_err.data_ptr()
        err_acc_ptr = self._buf_mtp_chain_err.data_ptr()
        mtp_tok_ptr = self._buf_mtp_tok_in.data_ptr()
        blk_tok_ptr = self._buf_tok_in.data_ptr()
        slot_map_ptr = self._buf_kv_slot_map.data_ptr()
        seq_lens_ptr = self._buf_seq_lens.data_ptr()

        # Draft 1 (M = k): lê _buf_mtp_h_in[:k] -> escreve _buf_mtp_out[:k]
        self._mtp_passo_em_buffers(k, max_seq_len=max_seq_len, usar_poda2_greedy=True, B_idx=1, T_idx=k)
        _checar_rc(
            self.lib.mk_m5_mtp_chain_prep(
                poda_tok_ptr, poda_err_ptr, err_acc_ptr, mtp_tok_ptr, blk_tok_ptr,
                slot_map_ptr, seq_lens_ptr, bt0_ptr, self.tam_pagina, 1, k - 1, 1 if prof > 1 else 0, st,
            ),
            "mk_m5_mtp_chain_prep",
        )
        # Drafts 2..prof (M = 1 cada): ping-pong zero-cópia entre _buf_mtp_out e _buf_mtp_out2
        h_prev = self._buf_mtp_out[k - 1 : k]
        usar_out2 = True
        for d_idx in range(2, prof + 1):
            h_dst = self._buf_mtp_out2[:1] if usar_out2 else self._buf_mtp_out[:1]
            self._mtp_passo_em_buffers(
                1, max_seq_len=max_seq_len, usar_poda2_greedy=True,
                h_in_override=h_prev, out_override=h_dst, B_idx=1, T_idx=1,
            )
            _checar_rc(
                self.lib.mk_m5_mtp_chain_prep(
                    poda_tok_ptr, poda_err_ptr, err_acc_ptr, mtp_tok_ptr, blk_tok_ptr,
                    slot_map_ptr, seq_lens_ptr, bt0_ptr, self.tam_pagina, d_idx, 0,
                    1 if d_idx < prof else 0, st,
                ),
                "mk_m5_mtp_chain_prep",
            )
            h_prev = h_dst
            usar_out2 = not usar_out2

    def _obter_ou_capturar_grafo_mtp3_chain(
        self,
        k: int,
        ctx_cap: int = 2048,
        *,
        prof: int = 3,
    ) -> torch.cuda.CUDAGraph:
        """Retorna (ou captura) o HIP Graph único encadeando `prof` (`3`, `5` ou `7`) drafts greedy MTP em 1 replay!

        @param k Número de tokens aceitos alimentados no passo 0 (`1..8`).
        @param ctx_cap Bucket de contexto (`2048`, `4096`, ...).
        @param prof Profundidade do encadeamento MTP (`3`, `5` ou `7`, onde `T = prof + 1`).
        @return `torch.cuda.CUDAGraph` pronto para `.replay()`.
        @llmdoc Elimina `prof` sincronizações D2H e `prof` escritas H2D por passo MTP (`MTP3 T=4`, `MTP5 T=6`, `MTP7 T=8`).
        """
        prof_i = int(prof)
        T_blk = prof_i + 1
        chave = ("mtp_chain", prof_i, k, int(ctx_cap))
        existente = self._grafos_decode.get(chave)
        if existente is not None:
            return existente[0]
        bk_sl = self._buf_seq_lens[:k].clone()
        bk_t2r = self._buf_tok_to_req[:k].clone()
        bk_sm = self._buf_kv_slot_map[:k].clone()
        bk_bt0 = self._buf_block_table[:1, :1].clone()
        bk_ti = self._buf_tok_in[:T_blk].clone()
        bk_mt = self._buf_mtp_tok_in[:k].clone()
        bk_mh = self._buf_mtp_h_in[:k].clone()
        pg_sc = self._pagina_scratch_captura
        try:
            self._buf_block_table[0, 0] = pg_sc
            self._buf_tok_to_req[:k].zero_()
            self._buf_mtp_tok_in[:k].fill_(1)
            self._buf_mtp_h_in[:k].zero_()
            for _ in range(2):
                for i in range(k):
                    self._buf_seq_lens[i] = min(12 + i, ctx_cap - T_blk)
                    self._buf_kv_slot_map[i] = pg_sc * self.tam_pagina + i
                self._mtp3_chain_em_buffers(k, max_seq_len=ctx_cap, prof=prof_i)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            for i in range(k):
                self._buf_seq_lens[i] = min(12 + i, ctx_cap - T_blk)
                self._buf_kv_slot_map[i] = pg_sc * self.tam_pagina + i
            with self._captura_grafo(g):
                self._mtp3_chain_em_buffers(k, max_seq_len=ctx_cap, prof=prof_i)
            torch.cuda.synchronize()
            self._grafos_decode[chave] = (g, {})
            return g
        finally:
            self._buf_block_table[:1, :1].copy_(bk_bt0)
            self._buf_seq_lens[:k].copy_(bk_sl)
            self._buf_tok_to_req[:k].copy_(bk_t2r)
            self._buf_kv_slot_map[:k].copy_(bk_sm)
            self._buf_tok_in[:T_blk].copy_(bk_ti)
            self._buf_mtp_tok_in[:k].copy_(bk_mt)
            self._buf_mtp_h_in[:k].copy_(bk_mh)
            torch.cuda.synchronize()

    def _mtp_batch_chain_em_buffers(self, B: int, T: int, max_seq_len: int) -> None:
        """Encadeia em GPU os drafts MTP em lote (`B=2..4` com `T=4` e `B=5..8` com política adaptativa `T=2 <-> T=4`) dentro de 1 único HIP Graph!

        @param B Número de vagas (`2..8`).
        @param T Tamanho do bloco especulativo (`2` para MTP1 ou `4` para MTP3; exige `B * T <= 32`, `_m_max_scratch=32`).
        @param max_seq_len Capacidade de contexto do grafo (`2048`, `4096`, ...).
        @return None
        @llmdoc Lê `_buf_h_final[:B*T]`, `_buf_spec_emit[:B,:T]`, `_buf_spec_n_aceitos[:B]` e `_buf_pos_base[:B]`;
                deixa `_buf_tok_in[:B*T]`, `_buf_kv_slot_map[:B*T]`, `_buf_seq_lens[:B*T]` e `_buf_tok_to_req[:B*T]`
                100% prontos para o replay imediato do grafo do trunk `[B, T]` sem nenhuma cópia H2D!
        """
        st = self._stream_ptr()
        M = B * T
        bt_ptr = self._buf_block_table.data_ptr()
        poda_tok_ptr = self._buf_poda_tok.data_ptr()
        poda_err_ptr = self._buf_poda_err.data_ptr()
        err_acc_ptr = self._buf_mtp_chain_err.data_ptr()
        pos_base_ptr = self._buf_pos_base.data_ptr()
        pos_cur_ptr = self._buf_pos_cur_dev.data_ptr()
        mtp_tok_ptr = self._buf_mtp_tok_in.data_ptr()
        blk_tok_ptr = self._buf_tok_in.data_ptr()
        slot_map_ptr = self._buf_kv_slot_map.data_ptr()
        seq_lens_ptr = self._buf_seq_lens.data_ptr()
        t2r_ptr = self._buf_tok_to_req.data_ptr()

        # Pass 0: popula KV causal MTP de todos os B*T estados do trunk + grava âncora e pos_cur
        _checar_rc(
            self.lib.mk_m5_mtp_batch_prep_pass0(
                self._buf_spec_emit.data_ptr(),
                self._buf_spec_n_aceitos.data_ptr(),
                pos_base_ptr,
                bt_ptr,
                mtp_tok_ptr,
                slot_map_ptr,
                seq_lens_ptr,
                t2r_ptr,
                blk_tok_ptr,
                pos_cur_ptr,
                B, T, self._max_pags_por_seq, self.tam_pagina, st,
            ),
            "mk_m5_mtp_batch_prep_pass0",
        )
        mtp = self._mtp

        # Pass 0 compacto [B*T -> B]: grava KV + Indexer K sobre todos os B*T tokens e compacta o último aceito por vaga!
        eh_m = self._buf_mtp_eh[:M]
        res_m = self._buf_mtp_res[:M]
        xnorm_m = self._buf_mtp_x[:M]
        qkv_m = self._buf_dsa_qkv_idx[:M]
        _checar_rc(
            self.lib.mk_m5_mtp_combinar_eh_bf16(
                mtp_tok_ptr,
                self.tok_embeddings.data_ptr(),
                self._buf_h_final[:M].data_ptr(),
                mtp.norm_e.data_ptr(),
                mtp.norm_h.data_ptr(),
                eh_m.data_ptr(),
                self.eps, M, st,
            ),
            "mk_m5_mtp_combinar_eh_bf16",
        )
        self._gemm_bf16_decode(eh_m, mtp.linear, res_m)
        _checar_rc(
            self.lib.mk_m5_rmsnorm_bf16(
                res_m.data_ptr(), 0, mtp.attn_norm.data_ptr(), xnorm_m.data_ptr(),
                self.eps, M, DIM_OCULTA_M5, st,
            ),
            "mk_m5_rmsnorm_bf16",
        )
        self._gemm_bf16_decode(xnorm_m, mtp.dsa_wqkv_idx, qkv_m)
        self._gravar_kv_mtp(qkv_m, 8840, qkv_m, 8840, 8704, self._buf_kv_slot_map[:M], M, st)

        qkv_b = self._buf_mtp_p0_qkv_b[:B]
        xnorm_b = self._buf_mtp_p0_xnorm_b[:B]
        res_b = self._buf_mtp_p0_res_b[:B]
        seq_b = self._buf_mtp_p0_seq_b[:B]
        t2r_b = self._buf_mtp_p0_t2r_b[:B]
        _checar_rc(
            self.lib.mk_m5_mtp_batch_gather_pass0_ultimo(
                qkv_m.data_ptr(), xnorm_m.data_ptr(), res_m.data_ptr(),
                seq_lens_ptr, t2r_ptr, self._buf_spec_n_aceitos[:B].data_ptr(),
                qkv_b.data_ptr(), xnorm_b.data_ptr(), res_b.data_ptr(),
                seq_b.data_ptr(), t2r_b.data_ptr(),
                B, T, st,
            ),
            "mk_m5_mtp_batch_gather_pass0_ultimo",
        )
        mixer_out_b = self._buf_mixer_out[:B]
        ffn_out_b = self._buf_ffn_out[:B]
        sh_out_b = self._buf_sh_out[:B]
        self._atencao_mtp_em_buffers(xnorm_b, qkv_b, t2r_b, seq_b, B, 1, max_seq_len, mixer_out_b, st)
        _checar_rc(
            self.lib.mk_m5_rmsnorm_bf16(
                mixer_out_b.data_ptr(), res_b.data_ptr(), mtp.ffn_norm.data_ptr(), xnorm_b.data_ptr(),
                self.eps, B, DIM_OCULTA_M5, st,
            ),
            "mk_m5_rmsnorm_bf16",
        )
        self._gemm_bf16_decode(xnorm_b, mtp.moe_sh_w1, self._buf_sh_h[:B], aplicar_relu2=1)
        self._gemm_bf16_decode(self._buf_sh_h[:B], mtp.moe_sh_w2, sh_out_b)
        self._gate_e_moe_decode_em_buffers(
            B, xnorm_b, mtp.moe_gate_down_w, mtp.moe_biases,
            mtp.moe_w1_u8, mtp.moe_s1_u8, mtp.moe_w2_u8, mtp.moe_s2_u8,
            mtp.moe_norm_w, mtp.moe_up_w, ffn_out_b,
        )
        self._rmsnorm_add2_mtp(ffn_out_b, sh_out_b, res_b, mtp.norm, self._buf_mtp_h_gather[:B], B, st)
        self._chamar_poda2_draft_mtp(self._buf_mtp_h_gather[:B], B, st)
        _checar_rc(
            self.lib.mk_m5_mtp_batch_chain_prep(
                poda_tok_ptr, poda_err_ptr, err_acc_ptr, pos_cur_ptr, bt_ptr,
                mtp_tok_ptr, blk_tok_ptr, slot_map_ptr, seq_lens_ptr, t2r_ptr,
                B, T, self._max_pags_por_seq, self.tam_pagina, 1, 1 if T > 2 else 0, st,
            ),
            "mk_m5_mtp_batch_chain_prep",
        )
        if T > 2:
            # Draft 2 (M = B): lê _buf_mtp_h_gather[:B] -> escreve _buf_mtp_out2[:B]
            self._mtp_passo_em_buffers(
                B, max_seq_len=max_seq_len, usar_poda2_greedy=True, poda2_todos=True,
                h_in_override=self._buf_mtp_h_gather[:B], out_override=self._buf_mtp_out2[:B],
                B_idx=B, T_idx=1,
            )
            _checar_rc(
                self.lib.mk_m5_mtp_batch_chain_prep(
                    poda_tok_ptr, poda_err_ptr, err_acc_ptr, pos_cur_ptr, bt_ptr,
                    mtp_tok_ptr, blk_tok_ptr, slot_map_ptr, seq_lens_ptr, t2r_ptr,
                    B, T, self._max_pags_por_seq, self.tam_pagina, 2, 1 if T > 3 else 0, st,
                ),
                "mk_m5_mtp_batch_chain_prep",
            )
        if T > 3:
            # Draft 3 (M = B): lê _buf_mtp_out2[:B] -> escreve _buf_mtp_h_gather[:B]
            self._mtp_passo_em_buffers(
                B, max_seq_len=max_seq_len, usar_poda2_greedy=True, poda2_todos=True,
                h_in_override=self._buf_mtp_out2[:B], out_override=self._buf_mtp_h_gather[:B],
                B_idx=B, T_idx=1,
            )
            _checar_rc(
                self.lib.mk_m5_mtp_batch_chain_prep(
                    poda_tok_ptr, poda_err_ptr, err_acc_ptr, pos_cur_ptr, bt_ptr,
                    mtp_tok_ptr, blk_tok_ptr, slot_map_ptr, seq_lens_ptr, t2r_ptr,
                    B, T, self._max_pags_por_seq, self.tam_pagina, 3, 0, st,
                ),
                "mk_m5_mtp_batch_chain_prep",
            )

    def _obter_ou_capturar_grafo_mtp_batch(self, B: int, T: int, ctx_cap: int = 2048) -> torch.cuda.CUDAGraph:
        """Retorna (ou captura) o HIP Graph encadeado de MTP em lote `(B, T, ctx_cap)`.

        @param B Número de vagas (`2..8`).
        @param T Tamanho do bloco (`2` ou `4`).
        @param ctx_cap Bucket de contexto (`2048`, `4096`, ...).
        @return `torch.cuda.CUDAGraph` pronto para `.replay()`.
        @llmdoc Salva e restaura todos os buffers de trabalho e zera `_buf_h_final[:B*T]` na captura para evitar NaN.
        """
        chave = ("mtp_batch", B, T, int(ctx_cap))
        existente = self._grafos_decode.get(chave)
        if existente is not None:
            return existente[0]
        M = B * T
        bk_hf = self._buf_h_final[:M].clone()
        bk_em = self._buf_spec_emit[:M].clone()
        bk_na = self._buf_spec_n_aceitos[:B].clone()
        bk_pb = self._buf_pos_base[:B].clone()
        bk_pc = self._buf_pos_cur_dev[:B].clone()
        bk_ti = self._buf_tok_in[:M].clone()
        bk_mt = self._buf_mtp_tok_in[:M].clone()
        bk_sm = self._buf_kv_slot_map[:M].clone()
        bk_sl = self._buf_seq_lens[:M].clone()
        bk_t2r = self._buf_tok_to_req[:M].clone()
        bk_bt = self._buf_block_table[:B, :1].clone()
        pg_sc = self._pagina_scratch_captura
        try:
            self._buf_block_table[:B, 0].fill_(pg_sc)
            self._buf_h_final[:M].zero_()
            self._buf_spec_emit[:M].fill_(1)
            self._buf_spec_n_aceitos[:B].fill_(1)
            self._buf_pos_base[:B].fill_(min(12, ctx_cap - T - 2))
            for _ in range(2):
                self._mtp_batch_chain_em_buffers(B, T, max_seq_len=ctx_cap)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with self._captura_grafo(g):
                self._mtp_batch_chain_em_buffers(B, T, max_seq_len=ctx_cap)
            torch.cuda.synchronize()
            self._grafos_decode[chave] = (g, {})
            return g
        finally:
            self._buf_block_table[:B, :1].copy_(bk_bt)
            self._buf_h_final[:M].copy_(bk_hf)
            self._buf_spec_emit[:M].copy_(bk_em)
            self._buf_spec_n_aceitos[:B].copy_(bk_na)
            self._buf_pos_base[:B].copy_(bk_pb)
            self._buf_pos_cur_dev[:B].copy_(bk_pc)
            self._buf_tok_in[:M].copy_(bk_ti)
            self._buf_mtp_tok_in[:M].copy_(bk_mt)
            self._buf_kv_slot_map[:M].copy_(bk_sm)
            self._buf_seq_lens[:M].copy_(bk_sl)
            self._buf_tok_to_req[:M].copy_(bk_t2r)
            torch.cuda.synchronize()

    def _obter_ou_capturar_grafo_mtp(self, M: int, usar_poda2: bool, ctx_cap: int = 2048) -> torch.cuda.CUDAGraph:
        """Retorna (ou captura na 1ª chamada) o HIP Graph do passo MTP `mtp_layers.0` para `(M, usar_poda2, ctx_cap)`.

        @param M Número de tokens no passo MTP (`1..4`).
        @param usar_poda2 Se inclui CABECA-PODA INT8 0-ULP no último token.
        @param ctx_cap Capacidade do contexto (`2048` sem indexador; `4096..1048576` com indexador).
        @return `torch.cuda.CUDAGraph` pronto para `.replay()`.
        @llmdoc Elimina 100% do overhead CPU dos ~25 lançamentos por passo de MTP (< 0.3 ms/draft!).
        """
        chave = ("mtp", M, 1 if usar_poda2 else 0, int(ctx_cap))
        existente = self._grafos_decode.get(chave)
        if existente is not None:
            return existente[0]
        bk_sl = self._buf_seq_lens[:M].clone()
        bk_t2r = self._buf_tok_to_req[:M].clone()
        bk_sm = self._buf_kv_slot_map[:M].clone()
        bk_bt0 = self._buf_block_table[:1, :1].clone()
        pg_sc = self._pagina_scratch_captura
        try:
            self._buf_block_table[0, 0] = pg_sc
            self._buf_seq_lens[:M].fill_(min(16, ctx_cap))
            self._buf_tok_to_req[:M].zero_()
            for i in range(M):
                self._buf_kv_slot_map[i] = pg_sc * self.tam_pagina + i
            for _ in range(2):
                self._mtp_passo_em_buffers(M, max_seq_len=ctx_cap, usar_poda2_greedy=usar_poda2, B_idx=1, T_idx=M)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with self._captura_grafo(g):
                self._mtp_passo_em_buffers(M, max_seq_len=ctx_cap, usar_poda2_greedy=usar_poda2, B_idx=1, T_idx=M)
            torch.cuda.synchronize()
            self._grafos_decode[chave] = (g, {})
            return g
        finally:
            self._buf_block_table[:1, :1].copy_(bk_bt0)
            self._buf_kv_slot_map[:M].copy_(bk_sm)
            self._buf_seq_lens[:M].copy_(bk_sl)
            self._buf_tok_to_req[:M].copy_(bk_t2r)
            torch.cuda.synchronize()

    def _obter_ou_capturar_grafo_decode(
        self,
        B: int,
        usar_poda2: bool,
        ctx_cap: int = 2048,
        *,
        T: int = 1,
        modo_spec_gdp: bool = False,
    ) -> torch.cuda.CUDAGraph:
        """Retorna (ou captura na 1ª chamada) o HIP Graph para `(B, T, usar_poda2, ctx_cap, spec)`.

        @param B Número de sequências (`1..vagas`).
        @param usar_poda2 Se inclui CABECA-PODA2 + amostrador/Leviathan `δ=0` + commit GDP no grafo.
        @param ctx_cap Capacidade do grafo (`2048` sem indexador; `4096..1048576` com indexador DSA).
        @param T Tokens por sequência (`1`, `2`, `4`, `6` ou `8`).
        @param modo_spec_gdp Usa GDP speculative snapshot sem mutar antes do commit.
        @return `torch.cuda.CUDAGraph` pronto para `.replay()`.
        @llmdoc Em `modo_spec_gdp` sem `usar_poda2`, `gdp_S` e `gdp_conv` são somente leitura e dispensam backup;
                nos demais modos redireciona temporariamente `_buf_slot_ids[:B]` para o slot `0`, salvando e
                restaurando apenas essa vaga junto a `_buf_seq_lens` e `_buf_params_lote_gpu`.
        """
        chave = (
            B,
            T,
            1 if usar_poda2 else 0,
            int(ctx_cap),
            1 if modo_spec_gdp else 0,
        )
        existente = self._grafos_decode.get(chave)
        if existente is not None:
            return existente[0]

        # A1: sincroniza cópias H2D assíncronas pendentes (ex.: `_preencher_params_lote_gpu_m5`) antes de clonar
        # os buffers da GPU e usa tensor CPU próprio na captura, preservando `_buf_params_lote_host` intacto.
        torch.cuda.synchronize()
        M = B * T
        toca_gdp = (not modo_spec_gdp) or usar_poda2
        if toca_gdp:
            bk_sids = self._buf_slot_ids[:B].clone()
            bk_S = [g_s[0].clone() for g_s in self.gdp_S]
            bk_c = [g_c[0].clone() for g_c in self.gdp_conv]
        else:
            bk_sids = None
            bk_S = None
            bk_c = None
        bk_sl = self._buf_seq_lens[:M].clone()
        bk_t2r = self._buf_tok_to_req[:M].clone()
        bk_sm = self._buf_kv_slot_map[:M].clone()
        bk_bt = self._buf_block_table[:B, :1].clone()
        bk_params = self._buf_params_lote_gpu[:B].clone() if usar_poda2 else None
        pg_sc = self._pagina_scratch_captura
        try:
            if toca_gdp:
                self._buf_slot_ids[:B].fill_(0)
            self._buf_block_table[:B, 0].fill_(pg_sc)
            self._buf_seq_lens[:M].fill_(min(16, ctx_cap))
            for i in range(M):
                self._buf_kv_slot_map[i] = pg_sc * self.tam_pagina + (i % self.tam_pagina)
            for b in range(B):
                self._buf_tok_to_req[b * T : (b + 1) * T].fill_(b)
            if usar_poda2:
                params_cap_cpu = torch.tensor(
                    [
                        (
                            1, *_F32X3_COMO_U32.unpack(_F32X3.pack(1.0, 1.0, 0.005)),
                            0, *_F32_COMO_U32.unpack(_F32.pack(5.3)), 1, 2,
                        )
                    ]
                    * B,
                    dtype=torch.int32,
                )
                self._buf_params_lote_gpu[:B].copy_(params_cap_cpu)
            for _ in range(2):
                self._passo_decode_em_buffers(
                    B, usar_poda2, max_seq_len=ctx_cap,
                    T=T, modo_spec_gdp=modo_spec_gdp,
                )
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with self._captura_grafo(g):
                self._passo_decode_em_buffers(
                    B, usar_poda2, max_seq_len=ctx_cap,
                    T=T, modo_spec_gdp=modo_spec_gdp,
                )
            torch.cuda.synchronize()
            self._grafos_decode[chave] = (g, {})
            return g
        finally:
            self._buf_block_table[:B, :1].copy_(bk_bt)
            self._buf_kv_slot_map[:M].copy_(bk_sm)
            self._buf_seq_lens[:M].copy_(bk_sl)
            self._buf_tok_to_req[:M].copy_(bk_t2r)
            if bk_params is not None:
                self._buf_params_lote_gpu[:B].copy_(bk_params)
            if bk_sids is not None:
                self._buf_slot_ids[:B].copy_(bk_sids)
            if bk_S is not None and bk_c is not None:
                for gi in range(self.num_gdp):
                    self.gdp_S[gi][0].copy_(bk_S[gi])
                    self.gdp_conv[gi][0].copy_(bk_c[gi])
            torch.cuda.synchronize()

    @torch.no_grad()
    def _precapturar_grafos_boot(self) -> None:
        """Grava na carga os grafos HIP do decode com CABECA-PODA2 na GPU até `262144` tokens de contexto.

        @return None
        @llmdoc Para cada balde de contexto `(2048, 4096, 8192, 16384, 24576, 32768, 65536, 131072, 262144)` que cabe em
                `min(contexto_maximo, _buf_idx_scores_cap, _max_pags_por_seq * tam_pagina)` (exigindo ao menos `1.5 GiB`
                de HBM3E livre antes de capturar `262144`) e cada `B` de `1` a `vagas`: `T=1`; em `B=1`, `T=4..8` e as
                cadeias `mtp_chain` de profundidade `3` e `7` com `k=1..8`; em lote, os `T` de `_escolher_t_lote_m5`
                com o `mtp_batch` correspondente. Restaura estados GDP e página scratch zerados ao concluir e registra
                tempo e acréscimo de HBM3E. Erros de kernel propagam.
        """
        if not bool(getattr(self, "usar_hip_graph", True)):
            return
        cap_lim = min(self.contexto_maximo, self._buf_idx_scores_cap, self._max_pags_por_seq * self.tam_pagina)
        caps_alvo = [c for c in (2048, 4096, 8192, 16384, 24576, 32768, 65536, 131072, 262144) if c <= cap_lim]
        if not caps_alvo:
            return
        usar_poda_boot = bool(getattr(self, "usar_poda2", True)) and getattr(self, "poda_w_i8", None) is not None
        tem_mtp_boot = self._mtp is not None
        torch.cuda.synchronize()
        free_antes, tot_antes = torch.cuda.mem_get_info()
        usada_antes = tot_antes - free_antes
        t0 = time.perf_counter()
        n_antes = len(self._grafos_decode)
        caps: list[int] = []
        try:
            for cap in caps_alvo:
                if cap == 262144:
                    torch.cuda.synchronize()
                    if torch.cuda.mem_get_info()[0] < int(1.5 * 1024**3):
                        break
                caps.append(cap)
                for B in range(1, self.vagas + 1):
                    # T=1 fecha toda resposta em que sobra menos de um bloco especulativo até `max_tokens`
                    self._obter_ou_capturar_grafo_decode(B, usar_poda_boot, ctx_cap=cap)
                    # B=1: MTP usa T=4 e T=8; Lookup usa T=8 ou, no fim da última página, de 4 a 7
                    blocos = range(4, 9) if B == 1 else ((4,) if B <= self._batch_mtp3_max_b else (2, 4))
                    if B > 1 and not tem_mtp_boot:
                        blocos = ()
                    for T in blocos:
                        self._obter_ou_capturar_grafo_decode(B, usar_poda_boot, ctx_cap=cap, T=T, modo_spec_gdp=True)
                        if B > 1 and tem_mtp_boot:
                            self._obter_ou_capturar_grafo_mtp_batch(B, T, ctx_cap=cap)
                if tem_mtp_boot and usar_poda_boot:
                    for k in range(1, 9):
                        for prof in (3, 7):
                            self._obter_ou_capturar_grafo_mtp3_chain(k, ctx_cap=cap, prof=prof)
        finally:
            self._buf_slot_ids.copy_(torch.arange(self.vagas, dtype=torch.int32, device=self.device))
            for gi in range(self.num_gdp):
                self.gdp_S[gi].zero_()
                self.gdp_conv[gi].zero_()
            pg_sc = self._pagina_scratch_captura
            for di in range(self.num_dsa):
                self.dsa_kv_cache[di][pg_sc].zero_()
                self.dsa_idx_cache[di][pg_sc].zero_()
            if self.mtp_k_cache is not None and self.mtp_v_cache is not None and self.mtp_idx_cache is not None:
                self.mtp_k_cache[pg_sc].zero_()
                self.mtp_v_cache[pg_sc].zero_()
                self.mtp_idx_cache[pg_sc].zero_()
            self._buf_tok_in.zero_()
            self._buf_mtp_tok_in.zero_()
            self._buf_h_final.zero_()
            self._buf_mtp_h_in.zero_()
            self._buf_block_table.zero_()
            self._buf_seq_lens.fill_(1)
            self._buf_kv_slot_map.zero_()
            self._buf_tok_to_req.zero_()
            self._tok_to_req_zerado = True
            torch.cuda.synchronize()
        dt_s = time.perf_counter() - t0
        free_depois, tot_depois = torch.cuda.mem_get_info()
        usada_depois = tot_depois - free_depois
        delta_mib = (usada_depois - usada_antes) / (1024.0 * 1024.0)
        usada_gib = usada_depois / (1024.0 ** 3)
        free_gib = free_depois / (1024.0 ** 3)
        n_capturados = len(self._grafos_decode) - n_antes
        print(
            f"[mistral5] Pre-captured {n_capturados} HIP graphs in {dt_s:.2f}s "
            f"(caps={caps}, HBM_delta={delta_mib:+.1f} MiB, HBM_used={usada_gib:.2f} GiB, HBM_free={free_gib:.2f} GiB)",
            flush=True,
        )

    def _alocar_arena_prefill(self) -> None:
        """Reserva na carga toda a HBM usada pelo laço de prefill e fatia os buffers fixos em `self._arena_prefill`.

        @return None
        @llmdoc O laço de 52 blocos não aloca nem devolve HBM: um pedido negado com a placa ocupada faz o ROCr suspender
                as filas, e na `gfx950` isso corrompe os kernels em voo. Três regiões: `base` (vive o chunk inteiro),
                `moe` (MoE roteado) e `fase`, que GDP, DSA, FFN e MTP compartilham porque nunca estão vivos ao mesmo tempo.
        """
        L = self._prefill_chunk_max
        bf, f32, i32, u8 = torch.bfloat16, torch.float32, torch.int32, torch.uint8
        D, M_tot = DIM_OCULTA_M5, L * TOPK_MOE_M5
        ws_floats = (int(self.lib.mk_m5_gdp_prefill_wy_workspace_bytes(L)) + 3) // 4
        base = {
            "streams": (bf, (L, 3, D)), "x_mixer": (bf, (L, D)), "x_sc": (bf, (L, D)), "h_final": (bf, (L, D)),
            "mixer_out": (bf, (L, D)), "ffn_out": (bf, (L, D)),
        }
        moe = {
            "gate_down": (bf, (L, NUM_ESPECIALISTAS_M5 + LATENTE_MOE_M5)),
            "topk_ids": (i32, (L, TOPK_MOE_M5)), "topk_w": (f32, (L, TOPK_MOE_M5)),
            "ordem": (i32, (M_tot,)), "tok_ord": (i32, (M_tot,)), "w_ord": (f32, (M_tot,)),
            "tile_meta": (i32, ((M_tot + 63) // 64 + NUM_ESPECIALISTAS_M5, 3)),
            "znorm": (bf, (L, LATENTE_MOE_M5)),
            "z_fp8": (u8, (L, LATENTE_MOE_M5)), "z_sc": (u8, (L, LATENTE_MOE_M5 // 32)),
            "h_fp8": (u8, (M_tot, OCULTO_MOE_M5)), "h_sc": (u8, (M_tot, OCULTO_MOE_M5 // 32)),
            "parcial": (f32, (L, TOPK_MOE_M5, LATENTE_MOE_M5)),
        }
        gdp = {
            "qkv_gate_db": (bf, (L, 30880)), "qkv_c": (bf, (L, GDP_CONV_DIM_M5)),
            "of32": (f32, (L, GDP_CABECAS_M5, GDP_DIM_V_M5)), "onorm": (bf, (L, 2560)), "wy_ws": (f32, (ws_floats,)),
        }
        dsa = {
            "dsa_qkv_idx": (bf, (L, 8840)), "a_out": (bf, (L, 8192)),
            "qln": (bf, (L, D)), "qb": (bf, (L, 1024)), "topk_idx": (i32, (L, self.dsa_topk)),
            "scores": (f32, (PREFILL_IDX_SCORES_BYTES_M5 // 4,)),  # pontuações do sub-lote e, atrás delas, as candidatas do Top-K
        }
        ffn = {
            "x_ffn": (bf, (L, D)), "sh_out": (bf, (L, D)), "sh_h": (bf, (L, OCULTO_MOE_M5)), "dense_h": (bf, (L, 22528)),
        }
        mtp = {
            "mtp_eh": (bf, (L, 2 * D)), "mtp_res": (bf, (L, D)), "mtp_x": (bf, (L, D)), "mtp_qkv_idx": (bf, (L, 8840)),
        }

        def fatiar(ini: int, *plantas: dict[str, tuple[torch.dtype, tuple[int, ...]]]) -> tuple[int, list[tuple[str, int, int]]]:
            fatias, fim_max = [], ini
            for planta in plantas:
                pos = ini
                for nome, (tipo, forma) in planta.items():
                    n = math.prod(forma) * tipo.itemsize
                    fatias.append((nome, pos, n))
                    pos += (n + 4095) // 4096 * 4096
                fim_max = max(fim_max, pos)
            return fim_max, fatias

        fim_base, f_base = fatiar(0, base)
        fim_moe, f_moe = fatiar(fim_base, moe)
        total, f_fase = fatiar(fim_moe, gdp, dsa, ffn, mtp)
        self._mem_arena_prefill = torch.empty((total,), dtype=u8, device=self.device)
        formas = {**base, **moe, **gdp, **dsa, **ffn, **mtp}
        self._arena_prefill: dict[str, torch.Tensor] = {
            nome: self._mem_arena_prefill[pos : pos + n].view(formas[nome][0]).view(formas[nome][1])
            for nome, pos, n in (*f_base, *f_moe, *f_fase)
        }

    def _executar_moe_roteado_prefill(self, bl: _BlocoPesosM5, L: int, st: int) -> torch.Tensor:
        """Executa o ramo MoE roteado completo de um bloco (`x_sc -> ffn_out`) no stream HIP corrente `st`.

        @param bl Pesos GPU do bloco MoE atual.
        @param L Número de tokens do chunk.
        @param st Ponteiro `hipStream_t` do stream corrente, onde rodam todos os kernels do ramo MoE.
        @return Tensor `ffn_out` `[L, 5632]` BF16 (buffer fixo da arena).
        @llmdoc GEMM fundida `[gate | down]` (`2048 × 5632`), roteador BF16 strided, quantização MXFP8 strided, Counting
                Sort HIP 512 buckets + `tile_meta` fundido e MoE `BM=128` (`L >= 6144`) ou `BM=64`.
        """
        a = self._arena_prefill
        M_tot = L * TOPK_MOE_M5
        gd, ffn_out, znorm = a["gate_down"][:L], a["ffn_out"][:L], a["znorm"][:L]
        topk_ids, topk_w, parcial = a["topk_ids"].data_ptr(), a["topk_w"].data_ptr(), a["parcial"].data_ptr()
        z_fp8, z_sc, h_fp8, h_sc = (a[n].data_ptr() for n in ("z_fp8", "z_sc", "h_fp8", "h_sc"))
        ordem, tok_ord, w_ord, tile_meta = (a[n].data_ptr() for n in ("ordem", "tok_ord", "w_ord", "tile_meta"))
        d_nt = self._buf_prefill_d_ntiles.data_ptr()

        torch.mm(a["x_sc"][:L], bl.moe_gate_down_w.t(), out=gd)
        _checar_rc(
            self.lib.mk_m5_moe_rotear_sigmoid_topk10_strided_bf16(
                gd.data_ptr(), bl.moe_biases.data_ptr(), topk_ids, topk_w, self.routed_scale, L, 2048, st,
            ),
            "mk_m5_moe_rotear_sigmoid_topk10_strided_bf16",
        )
        _checar_rc(
            self.lib.mk_m5_quant_bf16_para_mxfp8_strided(
                gd.data_ptr(), z_fp8, z_sc, L, LATENTE_MOE_M5, NUM_ESPECIALISTAS_M5, 2048, st,
            ),
            "mk_m5_quant_bf16_para_mxfp8_strided",
        )
        if L >= 6144:
            bm, fn_w1, fn_w2 = 128, self.lib.mk_m5_moe_grouped_bm128_bn128_w1_quant_mxfp8_bf16, self.lib.mk_m5_moe_grouped_bm128_bn128_w2_scatter_f32
        else:
            bm, fn_w1, fn_w2 = 64, self.lib.mk_m5_moe_grouped_bm64_bn128_w1_quant_mxfp8_bf16, self.lib.mk_m5_moe_grouped_bm64_bn128_w2_scatter_f32
        max_tiles = (M_tot + bm - 1) // bm + NUM_ESPECIALISTAS_M5
        _checar_rc(
            self.lib.mk_m5_moe_csort_tiles_i32(
                topk_ids, topk_w, self._buf_csort_hist.data_ptr(), self._buf_csort_err.data_ptr(),
                ordem, tok_ord, w_ord, tile_meta, d_nt, M_tot, bm, st,
            ),
            "mk_m5_moe_csort_tiles_i32",
        )
        _checar_rc(
            fn_w1(
                z_fp8, z_sc, tok_ord, tile_meta, d_nt, bl.moe_w1_u8.data_ptr(), bl.moe_s1_u8.data_ptr(),
                h_fp8, h_sc, self.clamp_scale, max_tiles, M_tot, st,
            ),
            f"mk_m5_moe_grouped_bm{bm}_bn128_w1_quant_mxfp8_bf16",
        )
        _checar_rc(
            fn_w2(
                h_fp8, h_sc, ordem, w_ord, tile_meta, d_nt, bl.moe_w2_u8.data_ptr(), bl.moe_s2_u8.data_ptr(),
                parcial, max_tiles, M_tot, st,
            ),
            f"mk_m5_moe_grouped_bm{bm}_bn128_w2_scatter_f32",
        )
        _checar_rc(
            self.lib.mk_m5_moe_reduzir10_rmsnorm_bf16(parcial, bl.moe_norm_w.data_ptr(), znorm.data_ptr(), self.eps, L, st),
            "mk_m5_moe_reduzir10_rmsnorm_bf16",
        )
        return torch.mm(znorm, bl.moe_up_w.t(), out=ffn_out)

    def _gdp_segmento_prefill(self, bl: _BlocoPesosM5, vaga: int, ini: int, fim: int, st: int) -> None:
        """Executa conv1d + recorrência Householder-3 + `o_norm` do GDP nos tokens `[ini, fim)` do chunk.

        @param bl Pesos GPU do bloco.
        @param vaga Índice da vaga dona do estado recorrente.
        @param ini Primeiro token do segmento.
        @param fim Fim exclusivo do segmento.
        @param st Ponteiro `hipStream_t`.
        @return None
        @llmdoc WY em chunks de 16 tokens para segmentos de 64 tokens ou mais; abaixo disso, a recorrência direta.
        """
        a, L = self._arena_prefill, fim - ini
        qgdb, qkv_c = a["qkv_gate_db"][ini:fim], a["qkv_c"][ini:fim]
        of32, onorm = a["of32"][ini:fim], a["onorm"][ini:fim]
        S = self.gdp_S[bl.gdp_idx].data_ptr()
        qgdb_ptr = qgdb.data_ptr()
        _checar_rc(
            self.lib.mk_m5_gdp_conv1d_silu_strided_bf16(
                qgdb_ptr, 30880, bl.gdp_conv_w.data_ptr(), self.gdp_conv[bl.gdp_idx].data_ptr(), qkv_c.data_ptr(),
                vaga, L, st,
            ),
            "mk_m5_gdp_conv1d_silu_strided_bf16",
        )
        if L >= 64:
            _checar_rc(
                self.lib.mk_m5_gdp_prefill_wy_strided_bf16(
                    qkv_c.data_ptr(), qgdb_ptr + GDP_CONV_DIM_M5 * 2,
                    qgdb_ptr + 30720 * 2, qgdb_ptr + (30720 + GDP_CABECAS_M5) * 2,
                    bl.gdp_a_log.data_ptr(), bl.gdp_dt_bias.data_ptr(), S, vaga,
                    of32.data_ptr(), bl.gdp_o_norm_w.data_ptr(), onorm.data_ptr(), a["wy_ws"].data_ptr(),
                    L, self.gdp_lower_bound, self.eps, 30880, 30880, 30880, st,
                ),
                "mk_m5_gdp_prefill_wy_strided_bf16",
            )
            return
        vagas_i32 = getattr(self, "_buf_pf_vagas_i32", None)
        slot = vagas_i32[vaga] if (vagas_i32 is not None and vaga < len(vagas_i32)) else torch.tensor([vaga], dtype=torch.int32, device=self.device)
        _checar_rc(
            self.lib.mk_m5_gdp_hh3_onorm_bf16(
                qkv_c.data_ptr(), qgdb_ptr + GDP_CONV_DIM_M5 * 2,
                qgdb_ptr + 30720 * 2, qgdb_ptr + (30720 + GDP_CABECAS_M5) * 2,
                bl.gdp_a_log.data_ptr(), bl.gdp_dt_bias.data_ptr(), S, slot.data_ptr(),
                of32.data_ptr(), bl.gdp_o_norm_w.data_ptr(), onorm.data_ptr(),
                1, L, self.gdp_lower_bound, self.eps, 30880, 30880, st,
            ),
            "mk_m5_gdp_hh3_onorm_bf16",
        )

    @torch.no_grad()
    def _prefill_chunk_vaga(
        self,
        vaga: int,
        token_ids: list[int],
        paginas_seq: list[int],
        pos_ini: int,
        *,
        snap_gdp_em_offset: int | Sequence[int] | None = None,
        imagens: ImagensPromptMistral | None = None,
    ) -> torch.Tensor:
        """Executa prefill matricial (em chunks de até `_prefill_chunk_max` tokens) de `token_ids` na `vaga` e devolve `h_final`.

        @param vaga Índice da vaga (`0..vagas-1`).
        @param token_ids Tokens do prompt/chunk a processar (`1.._prefill_chunk_max`).
        @param paginas_seq Lista de páginas físicas alocadas para esta sequência.
        @param pos_ini Posição inicial absoluta na sequência (`0` no 1º chunk).
        @param snap_gdp_em_offset Offset (ou sequência ordenada de offsets) intra-chunk opcional (`0 < cut < L`) onde
                                  capturar snapshot 0-ULP dos 40 estados GDP (`gdp_S`, `gdp_conv`) sem passada extra.
        @param imagens Imagens do pedido, com os vetores deste chunk já garantidos, ou None num pedido só de texto.
        @return Tensor `h_final` `[L, 5632]` BF16 de todos os tokens do chunk. É um buffer da arena: vale até o
                próximo prefill; quem guardar linhas depois disso precisa cloná-las.
        @llmdoc Todos os tensores do laço saem de `self._arena_prefill`: nenhuma camada aloca ou devolve HBM. Projeções
                fundidas (`gdp_wqkv_gate_db` `[30880, 5632]` e `dsa_wqkv_idx` `[8840, 5632]`), GDP WY/Householder-3 com
                split exato em `snap_gdp_em_offset`, escrita fundida KV+Indexador FP8 e MoE agrupado MXFP4.
        """
        L = len(token_ids)
        if not 0 < L <= self._prefill_chunk_max:
            raise ValueError(f"Prefill chunk must have 1..{self._prefill_chunk_max} tokens, got {L}")
        a = self._arena_prefill
        st = self._stream_ptr()
        modo_multi_snap = isinstance(snap_gdp_em_offset, Sequence)
        if modo_multi_snap:
            cuts_gdp = sorted({int(c) for c in snap_gdp_em_offset if 0 < int(c) < L})
        elif snap_gdp_em_offset is not None and 0 < int(snap_gdp_em_offset) < L:
            cuts_gdp = [int(snap_gdp_em_offset)]
        else:
            cuts_gdp = []
        usar_anel_snap = getattr(self, "_buf_tier2_snap_S", None) is not None
        slots_snap = [self._reservar_slot_snap_tier2() for _ in cuts_gdp] if (cuts_gdp and usar_anel_snap) else []
        snaps_capturados: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = [([], []) for _ in cuts_gdp]
        pos_fim = pos_ini + L
        n_pags_total = len(paginas_seq)
        indexar = pos_fim > self.dsa_topk

        streams, x_mixer, x_sc, h_final, mixer_out, ffn_buf = (
            a[n][:L] for n in ("streams", "x_mixer", "x_sc", "h_final", "mixer_out", "ffn_out")
        )
        qkv_gate_db, onorm = a["qkv_gate_db"][:L], a["onorm"][:L]
        qkv_idx, a_out, qln, qb = (a[n][:L] for n in ("dsa_qkv_idx", "a_out", "qln", "qb"))
        topk_idx = a["topk_idx"][:L]
        x_ffn, sh_out, sh_h, dense_h = (a[n][:L] for n in ("x_ffn", "sh_out", "sh_h", "dense_h"))
        # Sub-lote do Top-K: `[l, pos_fim]` pontuações e, com a linha em fatias, `[l, cols_cand]` chaves e `[l, cols_cand]` índices.
        n_fatias = self._fatias_topk(pos_fim)
        cols_cand = n_fatias * self.dsa_topk if n_fatias > 1 else 0
        l_max_idx = min(L, PREFILL_IDX_SCORES_BYTES_M5 // (4 * (pos_fim + 2 * cols_cand)))
        scores_ptr = a["scores"].data_ptr()
        cand_chave_ptr = scores_ptr + 4 * l_max_idx * pos_fim
        cand_idx_ptr = cand_chave_ptr + 4 * l_max_idx * cols_cand

        if getattr(self, "_buf_pf_tids_gpu", None) is not None and L <= self._buf_pf_tids_gpu.shape[0]:
            tids, slot_map, seq_lens_t, bt = self._enviar_metadados_prefill(token_ids, paginas_seq, pos_ini)
            t2r = self._buf_pf_t2r_zero[:L]
        else:
            tids = torch.tensor(token_ids, dtype=torch.long, device=self.device)
            slot_map = torch.tensor(
                [paginas_seq[(pos_ini + i) // self.tam_pagina] * self.tam_pagina + ((pos_ini + i) % self.tam_pagina) for i in range(L)],
                dtype=torch.int32,
                device=self.device,
            )
            bt = torch.tensor(paginas_seq, dtype=torch.int32, device=self.device).unsqueeze(0)
            t2r = torch.zeros((L,), dtype=torch.int32, device=self.device)
            seq_lens_t = torch.arange(pos_ini + 1, pos_fim + 1, dtype=torch.int32, device=self.device)

        if imagens is None:
            _checar_rc(
                self.lib.mk_m5_embed_wide_init_bf16(
                    tids.data_ptr(), self.tok_embeddings.data_ptr(), streams.data_ptr(), L, st,
                ),
                "mk_m5_embed_wide_init_bf16",
            )
        else:
            torch.index_select(self.tok_embeddings, 0, tids, out=x_ffn)
            self._injetar_imagens(imagens, pos_ini, x_ffn)
            streams.copy_(x_ffn.unsqueeze(1))

        # Leitura inicial do bloco 0
        bl0 = self.blocos[0]
        _checar_rc(
            self.lib.mk_m5_wide_write_read_norm_bf16(
                streams.data_ptr(), 0, 0, 0, 0, self.max_forget,
                bl0.attn_r_logit.data_ptr(), bl0.attn_norm_w.data_ptr(), x_mixer.data_ptr(),
                bl0.sc_r_logit.data_ptr() if bl0.ffn == "moe" else 0,
                bl0.sc_norm_w.data_ptr() if bl0.ffn == "moe" else 0,
                x_sc.data_ptr() if bl0.ffn == "moe" else 0,
                self.eps, L, st,
            ),
            "mk_m5_wide_write_read_norm_bf16",
        )

        n_blocos = len(self.blocos)
        for bi in range(n_blocos):
            bl = self.blocos[bi]
            # 1) Mixer
            if bl.mixer == "gdp":
                torch.mm(x_mixer, bl.gdp_wqkv_gate_db.t(), out=qkv_gate_db)
                seg_ini = 0
                for idx_c, cut_c in enumerate(cuts_gdp):
                    self._gdp_segmento_prefill(bl, vaga, seg_ini, cut_c, st)
                    if usar_anel_snap:
                        s_slot = slots_snap[idx_c]
                        dst_s = self._buf_tier2_snap_S[s_slot, bl.gdp_idx]
                        dst_c = self._buf_tier2_snap_conv[s_slot, bl.gdp_idx]
                        dst_s.copy_(self.gdp_S[bl.gdp_idx][vaga])
                        dst_c.copy_(self.gdp_conv[bl.gdp_idx][vaga])
                        snaps_capturados[idx_c][0].append(dst_s)
                        snaps_capturados[idx_c][1].append(dst_c)
                    else:
                        snaps_capturados[idx_c][0].append(self.gdp_S[bl.gdp_idx][vaga].clone())
                        snaps_capturados[idx_c][1].append(self.gdp_conv[bl.gdp_idx][vaga].clone())
                    seg_ini = cut_c
                self._gdp_segmento_prefill(bl, vaga, seg_ini, L, st)
                torch.mm(onorm, bl.gdp_wo.t(), out=mixer_out)
            else:
                torch.mm(x_mixer, bl.dsa_wqkv_idx.t(), out=qkv_idx)
                _checar_rc(
                    self.lib.mk_m5_dsa_gravar_kv_idx_fp8(
                        qkv_idx.data_ptr(), self.dsa_kv_cache[bl.dsa_idx].data_ptr(),
                        bl.idx_k_ln_w.data_ptr(), bl.idx_k_ln_b.data_ptr(),
                        self.dsa_idx_cache[bl.dsa_idx].data_ptr(), slot_map.data_ptr(),
                        0, 0, self.idx_eps, 1e-10, L, self.tam_pagina, st,
                    ),
                    "mk_m5_dsa_gravar_kv_idx_fp8",
                )
                # Caminho unificado FP8 sobre o cache KV recém-escrito (A23: zero divergência frio vs pós-Radix)
                if indexar:
                    _checar_rc(
                        self.lib.mk_m5_layernorm_bf16(
                            x_mixer.data_ptr(), bl.idx_q_ln_w.data_ptr(), bl.idx_q_ln_b.data_ptr(),
                            qln.data_ptr(), self.idx_eps, L, DIM_OCULTA_M5, st,
                        ),
                        "mk_m5_layernorm_bf16",
                    )
                    torch.mm(qln, bl.idx_wq_b.t(), out=qb)
                    for sub_ini in range(0, L, l_max_idx):
                        sub_l = min(l_max_idx, L - sub_ini)
                        sub = slice(sub_ini, sub_ini + sub_l)
                        _checar_rc(
                            self.lib.mk_m5_dsa_indexer_scores_prefill_mfma_fp8(
                                qb[sub].data_ptr(), qkv_idx[sub].data_ptr() + 8832 * 2, self.dsa_idx_cache[bl.dsa_idx].data_ptr(),
                                bt.data_ptr(), t2r[sub].data_ptr(), seq_lens_t[sub].data_ptr(), scores_ptr,
                                sub_l, pos_fim, n_pags_total, self.tam_pagina, 8840, st,
                            ),
                            "mk_m5_dsa_indexer_scores_prefill_mfma_fp8",
                        )
                        _checar_rc(
                            self.lib.mk_m5_dsa_topk_f32(
                                scores_ptr, cand_chave_ptr, cand_idx_ptr, topk_idx[sub].data_ptr(),
                                sub_l, pos_fim, self.dsa_topk, n_fatias, st,
                            ),
                            "mk_m5_dsa_topk_f32",
                        )
                _checar_rc(
                    self.lib.mk_m5_dsa_attn_prefill_mfma_fp8(
                        qkv_idx.data_ptr(), self.dsa_kv_cache[bl.dsa_idx].data_ptr(), bt.data_ptr(),
                        t2r.data_ptr(), seq_lens_t.data_ptr(), topk_idx.data_ptr() if indexar else 0, a_out.data_ptr(),
                        L, n_pags_total, self.tam_pagina, self.dsa_topk, 8840, st,
                    ),
                    "mk_m5_dsa_attn_prefill_mfma_fp8",
                )
                torch.mm(a_out, bl.dsa_wo.t(), out=mixer_out)

            # 2) FFN + Wide Residual
            prox = self.blocos[bi + 1] if (bi + 1 < n_blocos) else None
            r1 = prox.attn_r_logit.data_ptr() if prox is not None else self.wide_readout_logit.data_ptr()
            nw1 = prox.attn_norm_w.data_ptr() if prox is not None else self.norm_weight.data_ptr()
            o1 = x_mixer.data_ptr() if prox is not None else h_final.data_ptr()
            tem_sc = prox is not None and prox.ffn == "moe"
            leitura_prox = (
                r1, nw1, o1,
                prox.sc_r_logit.data_ptr() if tem_sc else 0,
                prox.sc_norm_w.data_ptr() if tem_sc else 0,
                x_sc.data_ptr() if tem_sc else 0,
            )
            sem_ffn = bl.ffn == "none"
            _checar_rc(
                self.lib.mk_m5_wide_write_read_norm_bf16(
                    streams.data_ptr(), mixer_out.data_ptr(), 0,
                    bl.attn_w_logit.data_ptr(), bl.attn_ret_logit.data_ptr(), self.max_forget,
                    *(leitura_prox if sem_ffn else (bl.ffn_r_logit.data_ptr(), bl.ffn_norm_w.data_ptr(), x_ffn.data_ptr(), 0, 0, 0)),
                    self.eps, L, st,
                ),
                "mk_m5_wide_write_read_norm_bf16",
            )
            if sem_ffn:
                continue

            oculto, w1, w2, saida = (
                (dense_h, bl.dense_w1, bl.dense_w2, ffn_buf) if bl.ffn == "dense"
                else (sh_h, bl.moe_sh_w1, bl.moe_sh_w2, sh_out)
            )
            torch.mm(x_ffn, w1.t(), out=oculto)
            _checar_rc(
                self.lib.mk_m5_clamped_relu2_bf16(oculto.data_ptr(), oculto.data_ptr(), self.clamp_scale, oculto.numel(), st),
                "mk_m5_clamped_relu2_bf16",
            )
            torch.mm(oculto, w2.t(), out=saida)
            extra_ptr = 0
            if bl.ffn == "moe":
                extra_ptr = sh_out.data_ptr()
                self._executar_moe_roteado_prefill(bl, L, st)
            _checar_rc(
                self.lib.mk_m5_wide_write_read_norm_bf16(
                    streams.data_ptr(), ffn_buf.data_ptr(), extra_ptr,
                    bl.ffn_w_logit.data_ptr(), bl.ffn_ret_logit.data_ptr(), self.max_forget,
                    *leitura_prox, self.eps, L, st,
                ),
                "mk_m5_wide_write_read_norm_bf16",
            )

        if cuts_gdp:
            if usar_anel_snap:
                mapa_slots = getattr(self, "_slot_por_snap_S_id", None)
                if mapa_slots is None:
                    mapa_slots = {}
                    self._slot_por_snap_S_id = mapa_slots
                for idx_c, (s_list, _c_list) in enumerate(snaps_capturados):
                    mapa_slots[id(s_list)] = slots_snap[idx_c]
            self._ultimo_snap_gdp_vaga[vaga] = snaps_capturados[0]
            if modo_multi_snap:
                self._ultimo_snap_gdp_vaga_multi[vaga] = snaps_capturados
            else:
                getattr(self, "_ultimo_snap_gdp_vaga_multi", {}).pop(vaga, None)
        else:
            self._ultimo_snap_gdp_vaga.pop(vaga, None)
            getattr(self, "_ultimo_snap_gdp_vaga_multi", {}).pop(vaga, None)
        return h_final

    @staticmethod
    def _probabilidades_de_logits(
        logits: torch.Tensor,
        *,
        temperatura: float,
        top_p: float,
        top_k: int,
        min_p: float = 0.0,
    ) -> torch.Tensor:
        """Constrói a distribuição exata de amostragem a partir de `logits [V]` FP32 (para `T > 0` e Leviathan `δ=0`).

        @param logits Vetor `[V]` FP32 já com `presence_penalty` aplicada se houver.
        @param temperatura Temperatura estritamente `> 0.0`.
        @param top_p Nucleus sampling (`<= 1.0`).
        @param top_k Top-K sampling (`<= 0` desativa).
        @param min_p Filtro relativo ao pico (`0.0` desativa; oficial Mistral 5 = `0.005`).
        @return Vetor `[V]` FP32 de probabilidades normalizadas somando 1.0.
        @throws ValueError Se `temperatura <= 0.0` ou não finita (A12).
        @llmdoc Usado tanto no amostrador padrão quanto no critério Leviathan `δ=0` de verificação especulativa.
        """
        temp_f = float(temperatura)
        if not math.isfinite(temp_f) or temp_f <= 0.0:
            raise ValueError(f"temperatura must be finite and > 0.0 for _probabilidades_de_logits, got {temperatura!r}")
        min_p_f = max(0.0, min(1.0, float(min_p)))
        esc = logits / temp_f
        if top_p <= 0.0:
            # A11: `top_p <= 0` restringe a distribuição estritamente ao token mais provável (argmax determinístico).
            probs_det = torch.zeros_like(esc)
            probs_det[int(torch.argmax(esc).item())] = 1.0
            return probs_det
        if top_k > 0 and top_k < esc.numel():
            vals, idxs = torch.topk(esc, k=top_k)
            p_sub = F.softmax(vals, dim=-1)
            if min_p_f > 0.0:
                p_sub = p_sub.masked_fill(p_sub < (min_p_f * p_sub.max()), 0.0)
                p_sub = p_sub / p_sub.sum()
            if top_p < 1.0:
                cdf = torch.cumsum(p_sub, dim=-1)
                p_sub = p_sub.masked_fill((cdf - p_sub) > top_p, 0.0)
                p_sub = p_sub / p_sub.sum()
            probs = torch.zeros_like(esc)
            probs.scatter_(0, idxs, p_sub)
            return probs
        probs = F.softmax(esc, dim=-1)
        if min_p_f > 0.0:
            probs = probs.masked_fill(probs < (min_p_f * probs.max()), 0.0)
            probs = probs / probs.sum()
        if top_p < 1.0:
            s_probs, s_idx = torch.sort(probs, descending=True)
            cdf = torch.cumsum(s_probs, dim=-1)
            s_probs = s_probs.masked_fill((cdf - s_probs) > top_p, 0.0)
            s_probs = s_probs / s_probs.sum()
            probs_out = torch.zeros_like(esc)
            probs_out.scatter_(0, s_idx, s_probs)
            return probs_out
        return probs

    def _projetar_lm_head_f32_1linha(
        self,
        h_1linha: torch.Tensor,
        *,
        msg_erro: str = "numerical fault: non-finite logits in lm_head",
    ) -> torch.Tensor:
        """Projeta 1 linha oculta `[1, K]` BF16 sobre `output_weight [V, K]` BF16 em FP32 exato (`0-ULP`) e valida finitude.

        @param h_1linha Estado oculto `[1, K]` BF16.
        @param msg_erro Mensagem de `RuntimeError` disparada se algum logit não for finito.
        @return Vetor `[V]` FP32 validado como finito (reutiliza `_buf_lm_head_1linha_f32` quando disponível).
        @throws RuntimeError Se o kernel nativo falhar ou se houver `NaN`/`Inf` nos logits.
        @llmdoc Em GPU com dimensões alinhadas ao GEMV nativo, usa `mk_m5_gemv_bf16_f32_nt` (leituras non-temporal de
                `output_weight` sem poluir o MALL e acumulador FP32 `0-ULP` bit a bit idêntico a `kernel_m5_poda2_refinar_eval_cands_bf16`);
                recua para `F.linear` em FP32 em stubs/CPU sem quantizar a BF16.
        """
        v_tam, k_tam = self.output_weight.shape
        fn_gemv_f32 = _simbolo_ctypes(getattr(self, "lib", None), "mk_m5_gemv_bf16_f32_nt")
        buf_f32 = getattr(self, "_buf_lm_head_1linha_f32", None)
        if (
            fn_gemv_f32 is not None
            and h_1linha.is_cuda
            and buf_f32 is not None
            and buf_f32.numel() >= v_tam
            and (k_tam & 7) == 0
        ):
            h_c = h_1linha if h_1linha.is_contiguous() else h_1linha.contiguous()
            logits = buf_f32[:v_tam]
            _checar_rc(
                fn_gemv_f32(
                    h_c.data_ptr(),
                    self.output_weight.data_ptr(),
                    logits.data_ptr(),
                    v_tam,
                    k_tam,
                    self._stream_ptr(),
                ),
                "mk_m5_gemv_bf16_f32_nt",
            )
        else:
            logits = F.linear(h_1linha.float(), self.output_weight.float())[0]
        if not torch.isfinite(logits).all():
            raise RuntimeError(msg_erro)
        return logits

    def _projetar_lm_head_f32_linhas(self, h_linhas: torch.Tensor) -> torch.Tensor:
        """Projeta `N` linhas ocultas `[N, K]` BF16 sobre `output_weight [V, K]` BF16 em FP32 exato (`0-ULP`) em 1 única passada NT.

        @param h_linhas Tensor `[N, K]` BF16 (`N >= 0`).
        @return Tensor `[N, V]` FP32 recém-alocado (sem arredondamento intermediário a BF16).
        @throws RuntimeError Se o kernel nativo `mk_m5_gemm_bf16_f32_nt` falhar.
        @llmdoc Em GPU, lança `mk_m5_gemm_bf16_f32_nt`, que lê os `2,95 GB` de `output_weight` uma única vez com carga
                não-temporal blocada em `4` linhas de `W`/CTA para todo `1 <= N <= 16` (`1,38 ms` vs `9,83 ms` de `16` GEMVs = `7,12x`
                em `M = 16`, e `2` fatias para `17 <= N <= 32`, `0-ULP` bit-idêntico à PODA2); em CPU/stubs usa `F.linear` em FP32.
                Deixa a checagem de finitude ao chamador para preservar isolamento por vaga.
        """
        n_linhas = int(h_linhas.shape[0])
        v_tam, k_tam = self.output_weight.shape
        if n_linhas <= 0:
            return torch.empty((0, v_tam), dtype=torch.float32, device=h_linhas.device)
        fn_gemm_f32 = _simbolo_ctypes(getattr(self, "lib", None), "mk_m5_gemm_bf16_f32_nt")
        if fn_gemm_f32 is not None and h_linhas.is_cuda and (k_tam & 7) == 0:
            h_c = h_linhas if h_linhas.is_contiguous() else h_linhas.contiguous()
            out_f32 = torch.empty((n_linhas, v_tam), dtype=torch.float32, device=h_c.device)
            _checar_rc(
                fn_gemm_f32(
                    h_c.data_ptr(),
                    self.output_weight.data_ptr(),
                    out_f32.data_ptr(),
                    n_linhas,
                    v_tam,
                    k_tam,
                    self._stream_ptr(),
                ),
                "mk_m5_gemm_bf16_f32_nt",
            )
            return out_f32
        return F.linear(h_linhas.float(), self.output_weight.float())

    @staticmethod
    def _argmax_guloso_menor_id(logits_1d: torch.Tensor) -> int:
        """Seleciona o índice de maior logit FP32 com desempate determinístico pelo menor ID (`0-ULP` igual à PODA2).

        @param logits_1d Vetor 1D FP32 `[V]` finito.
        @return Menor índice `0 <= id < V` que atinge `max(logits_1d)`.
        @llmdoc Espelha `v > best_v || (v == best_v && id < best_i)` de `kernel_m5_poda2_amostrar_linha_gpu`.
        """
        max_v = logits_1d.max()
        return int(torch.nonzero(logits_1d == max_v, as_tuple=False)[0, 0].item())

    @torch.no_grad()
    def _amostrar_de_hidden(
        self,
        h_last: torch.Tensor,
        *,
        temperatura: float,
        top_p: float,
        top_k: int,
        presence_penalty: float,
        vistos: set[int] | None,
        min_p: float = 0.0,
    ) -> int:
        """Amostra o próximo token a partir de `h_last [1, 5632]` (CABECA-PODA 0-ULP no greedy; GEMV FP32 NT `0-ULP` no fallback/T>0).

        @param h_last Estado oculto final normalizado `[1, 5632]` BF16.
        @param temperatura Temperatura (`0.0` = greedy).
        @param top_p Nucleus sampling (`<= 1.0`).
        @param top_k Top-K sampling (`<= 0` desativa).
        @param presence_penalty Penalidade de presença aditiva.
        @param vistos Conjunto de IDs já gerados na requisição (para `presence_penalty`).
        @param min_p Filtro relativo ao pico (`0.0` desativa; oficial Mistral 5 = `0.005`).
        @return ID do próximo token.
        @llmdoc Usa `_projetar_lm_head_f32_1linha` em FP32 nativo; qualquer NaN dispara `RuntimeError`.
        """
        if (
            bool(getattr(self, "usar_poda2", True))
            and getattr(self, "poda_w_i8", None) is not None
            and temperatura <= 0.0
            and presence_penalty == 0.0
        ):
            _checar_rc(
                self.lib.mk_m5_poda2_amostrar_leviathan_bf16(
                    h_last.data_ptr(), self.output_weight.data_ptr(),
                    self.poda_w_i8.data_ptr(), self.poda_scale.data_ptr(), self.poda_err.data_ptr(),
                    self._buf_poda_n1[:1].data_ptr(), self._buf_poda_mlo[:1].data_ptr(),
                    self._buf_poda_hi[:1].data_ptr(), self._buf_poda_cids[:1].data_ptr(),
                    self._buf_poda_ccnt[:1].data_ptr(), self._buf_poda_err[:1].data_ptr(),
                    0, self._buf_params_guloso.data_ptr(),
                    self._buf_poda_tok[:1].data_ptr(), self._buf_poda_lgt[:1].data_ptr(),
                    self._buf_poda_aceita_flag[:1].data_ptr(),
                    self._buf_guloso_aux[:1].data_ptr(), self._buf_guloso_aux[1:].data_ptr(),
                    1, 1, VOCAB_M5, 4096, self._stream_ptr(),
                ),
                "mk_m5_poda2_amostrar_leviathan_bf16",
            )
            self._buf_poda_host[:, :1].copy_(self._buf_poda_tok_err[:, :1])
            err = int(self._buf_poda_host[1, 0])
            if err == 0:
                return int(self._buf_poda_host[0, 0])
            if err != 2:
                raise RuntimeError(f"poda2 numerical fault (err={err})")

        logits = self._projetar_lm_head_f32_1linha(h_last)
        if presence_penalty != 0.0 and vistos:
            idx_v = torch.tensor(list(vistos), dtype=torch.long, device=self.device)
            logits.index_add_(0, idx_v, torch.full((len(vistos),), -float(presence_penalty), dtype=torch.float32, device=self.device))
        if temperatura <= 0.0:
            return self._argmax_guloso_menor_id(logits)
        probs = self._probabilidades_de_logits(
            logits, temperatura=temperatura, top_p=top_p, top_k=top_k, min_p=min_p
        )
        return int(torch.multinomial(probs, 1).item())

    def _mtp_gerar_drafts_b1(
        self,
        toks_acc: list[int],
        h_trunk_acc: torch.Tensor,
        pos_ini_mtp: int,
        paginas: list[int],
        *,
        profundidade: int,
        greedy_poda: bool,
        temperatura: float,
        top_p: float,
        top_k: int,
        presence_penalty: float,
        vistos: set[int],
        min_p: float = 0.0,
    ) -> tuple[list[int], list[torch.Tensor] | None]:
        """Gera `profundidade` (até 3) tokens de rascunho via cabeçote nativo `mtp_layers.0` (KV 100% sincronizado).

        @param toks_acc Lista dos `k >= 1` tokens recém-aceitos (`toks_acc[-1]` é o token âncora atual).
        @param h_trunk_acc Estados ocultos pós-norm do trunk `[k, 5632]` BF16 correspondentes às posições anteriores.
        @param pos_ini_mtp Posição no cache KV do MTP para `toks_acc[0]` (ou seja, `pos_cur - k`).
        @param paginas Páginas físicas da vaga ativa.
        @param profundidade Quantidade de tokens draft a propor (`1..3`).
        @param greedy_poda True para usar CABECA-PODA INT8 0-ULP dentro do HIP Graph MTP.
        @param temperatura Temperatura de amostragem (`0.0` ou `> 0.0`).
        @param top_p Nucleus sampling.
        @param top_k Top-K sampling.
        @param presence_penalty Penalidade de presença.
        @param vistos Tokens já gerados.
        @param min_p Limiar relativo ao pico (`0.0` desativa; oficial Mistral 5 = `0.005`); sob `temperatura > 0`
                     com `min_p == 0.0` (e `top_p > 0.0`), cai no fallback exato CPU/FP32 em vez de CABECA-PODA2 GPU.
        @return Tupla `(drafts, q_probs_list_ou_None)`.
        @llmdoc Em `temperatura <= 0.0` sem `greedy_poda` (ex.: `presence_penalty != 0` ou `usar_poda2=False`),
                usa `argmax` determinístico após `presence_penalty`, nunca dividindo por `0.0` (A12).
        """
        k = len(toks_acc)
        assert 1 <= k <= self._m_max_scratch
        drafts: list[int] = []
        eh_estocastico = (not greedy_poda) and (temperatura > 0.0)
        q_probs_list: list[torch.Tensor] | None = ([] if eh_estocastico else None)

        # Passo 0: alimenta os k pares (toks_acc, h_trunk_acc) para manter o KV do MTP 100% exato e emitir d1
        self._garantir_tok_to_req_b1_zerado(k)
        for i in range(k):
            p = pos_ini_mtp + i
            self._buf_mtp_tok_in[i] = toks_acc[i]
            self._buf_kv_slot_map[i] = paginas[p // self.tam_pagina] * self.tam_pagina + (p % self.tam_pagina)
            self._buf_seq_lens[i] = p + 1
        self._buf_mtp_h_in[:k].copy_(h_trunk_acc)

        cap0 = self._bucket_ctx_grafo(pos_ini_mtp + k)
        if cap0 > 0:
            self._obter_ou_capturar_grafo_mtp(k, greedy_poda, ctx_cap=cap0).replay()
        else:
            self._mtp_passo_em_buffers(k, max_seq_len=pos_ini_mtp + k, usar_poda2_greedy=greedy_poda, B_idx=1, T_idx=k)

        if greedy_poda:
            self._buf_poda_host[:, :1].copy_(self._buf_poda_tok_err[:, :1])
            d_tok = int(self._buf_poda_host[0, 0])
            if int(self._buf_poda_host[1, 0]) != 0:
                d_tok = self._amostrar_de_hidden(
                    self._buf_mtp_out[k - 1 : k], temperatura=0.0, top_p=1.0, top_k=0, presence_penalty=0.0, vistos=None
                )
        else:
            lgt = self._projetar_lm_head_f32_1linha(
                self._buf_mtp_out[k - 1 : k],
                msg_erro="numerical fault: non-finite logits in MTP draft step 0",
            )
            if presence_penalty != 0.0 and vistos:
                lgt = lgt.clone()
                idx_v = torch.tensor(list(vistos), dtype=torch.long, device=self.device)
                lgt.index_add_(0, idx_v, torch.full((len(vistos),), -float(presence_penalty), dtype=torch.float32, device=self.device))
            if temperatura <= 0.0:
                d_tok = self._argmax_guloso_menor_id(lgt)
            else:
                q_p = self._probabilidades_de_logits(lgt, temperatura=temperatura, top_p=top_p, top_k=top_k, min_p=min_p)
                d_tok = int(torch.multinomial(q_p, 1).item())
                assert q_probs_list is not None
                q_probs_list.append(q_p)

        drafts.append(d_tok)
        h_prev_mtp = self._buf_mtp_out[k - 1 : k]

        # Passos 1..profundidade-1 (M = 1 recorrente via HIP Graph!)
        for step in range(1, profundidade):
            p = pos_ini_mtp + k - 1 + step
            self._buf_mtp_tok_in[0] = d_tok
            self._buf_mtp_h_in[:1].copy_(h_prev_mtp)
            self._buf_kv_slot_map[0] = paginas[p // self.tam_pagina] * self.tam_pagina + (p % self.tam_pagina)
            self._buf_seq_lens[0] = p + 1

            cap_s = self._bucket_ctx_grafo(p + 1)
            if cap_s > 0:
                self._obter_ou_capturar_grafo_mtp(1, greedy_poda, ctx_cap=cap_s).replay()
            else:
                self._mtp_passo_em_buffers(1, max_seq_len=p + 1, usar_poda2_greedy=greedy_poda, B_idx=1, T_idx=1)

            if greedy_poda:
                self._buf_poda_host[:, :1].copy_(self._buf_poda_tok_err[:, :1])
                d_tok = int(self._buf_poda_host[0, 0])
                if int(self._buf_poda_host[1, 0]) != 0:
                    d_tok = self._amostrar_de_hidden(
                        self._buf_mtp_out[:1], temperatura=0.0, top_p=1.0, top_k=0, presence_penalty=0.0, vistos=None
                    )
            else:
                lgt = self._projetar_lm_head_f32_1linha(
                    self._buf_mtp_out[:1],
                    msg_erro=f"numerical fault: non-finite logits in MTP draft step {step}",
                )
                if presence_penalty != 0.0:
                    v_all = vistos | set(drafts)
                    if v_all:
                        lgt = lgt.clone()
                        idx_v = torch.tensor(list(v_all), dtype=torch.long, device=self.device)
                        lgt.index_add_(0, idx_v, torch.full((len(v_all),), -float(presence_penalty), dtype=torch.float32, device=self.device))
                if temperatura <= 0.0:
                    d_tok = self._argmax_guloso_menor_id(lgt)
                else:
                    q_p = self._probabilidades_de_logits(lgt, temperatura=temperatura, top_p=top_p, top_k=top_k, min_p=min_p)
                    d_tok = int(torch.multinomial(q_p, 1).item())
                    assert q_probs_list is not None
                    q_probs_list.append(q_p)
            drafts.append(d_tok)
            h_prev_mtp = self._buf_mtp_out[:1]

        return drafts, q_probs_list

    def formatar_prompt_ids(
        self,
        mensagens: list[dict[str, Any]],
        *,
        sistema: str = "",
        variaveis_template: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        ferramentas: list[dict[str, Any]] | None = None,
        prefixo_forcado: str = "",
        formato_resposta: dict[str, Any] | None = None,
        grades_midias: list[list[tuple[int, int]]] | None = None,
    ) -> list[int]:
        """Formata mensagens de chat em IDs Tekken v15 segundo o protocolo Mistral 5.

        @param mensagens Lista de mensagens (`role`/`papel`, `content`/`conteudo`, `chamadas`/`tool_calls`).
        @param sistema Prompt de sistema opcional do campo `sistema` da requisição IPC (A11/A40).
        @param variaveis_template Dicionário opcional com `enable_thinking` e `reasoning_effort`.
        @param tools Lista opcional de ferramentas (alias de `ferramentas`).
        @param ferramentas Lista opcional de ferramentas no contrato REDLINE.
        @param prefixo_forcado Prefixo opcional de saída forçada (desliga raciocínio e injeta tokens Tekken, A14).
        @param formato_resposta Formato JSON pedido, que o Mistral recebe em `[MODEL_SETTINGS]`, ou None.
        @param grades_midias Grades `(linhas, colunas)` das imagens de cada mídia, na ordem das mensagens, ou None.
        @return Lista de IDs de tokens pronta para o motor.
        @llmdoc Compatível com `worker_daemon.py`, `mi300_worker.py` e `qwen4_engine.py`.
        """
        vt = variaveis_template or {}
        ferr_ef = ferramentas if ferramentas is not None else tools
        if prefixo_forcado:
            en_think: bool | None = False
            r_effort: str | None = None
        else:
            en_think = (
                bool(vt["enable_thinking"])
                if ("enable_thinking" in vt and vt["enable_thinking"] is not None)
                else None
            )
            r_effort = vt.get("reasoning_effort")
        return self.tokenizador.formatar_chat_ids(
            mensagens,
            sistema=sistema,
            enable_thinking=en_think,
            reasoning_effort=r_effort,
            tools=ferr_ef,
            add_generation_prompt=True,
            prefixo_forcado=prefixo_forcado,
            formato_resposta=formato_resposta,
            grades_midias=grades_midias,
        )

    def _codificar_prompt_cru(self, prompt: Any, sufixo: Any) -> list[int]:
        """Converte `prompt_cru` em IDs, sem o formato de conversa.

        @param prompt Texto ou lista de IDs.
        @param sufixo Texto depois do trecho a preencher, ou None.
        @return IDs do prompt.
        @throws ValueError Se o prompt ou o sufixo tiver tipo errado, ou algum ID estiver fora do vocabulário.
        @llmdoc O texto não ganha `<s>`, como o contrato pede. Com sufixo, o prompt é o de preenchimento do meio da Mistral.
        """
        if sufixo is not None:
            if not isinstance(prompt, str) or not isinstance(sufixo, str):
                raise ValueError("suffix must be a string and needs a text prompt")
            return self.tokenizador.codificar_preenchimento_meio(prompt, sufixo)
        if isinstance(prompt, str):
            return self.tokenizador.encode(prompt)
        limite = self.tokenizador.vocab_size
        if not isinstance(prompt, list) or any(type(t) is not int or not 0 <= t < limite for t in prompt):
            raise ValueError(f"prompt must be a string or a list of token ids from 0 to {limite - 1}")
        return list(prompt)

    def _criar_controle_m5(
        self, requisicao: dict[str, Any], ids_prompt: list[int], *, raciocinio_pode_abrir: bool
    ) -> ControleSaida | None:
        """Cria o controle de saída do pedido.

        @param requisicao Pedido do worker.
        @param ids_prompt IDs do prompt, para a `repetition_penalty`.
        @param raciocinio_pode_abrir True quando o próprio modelo pode emitir `[THINK]` no começo da resposta.
        @return O controle, ou None num pedido comum.
        @throws ValueError Valor inválido, esquema não suportado ou `ignorar_eos` junto de formato JSON.
        @llmdoc O prompt do Mistral nunca termina com o raciocínio aberto: quem emite `[THINK]` é o modelo.
        """
        if requisicao.get("ignorar_eos") and requisicao.get("formato_resposta") is not None:
            # Terminado o JSON só o fim é permitido: ignorá-lo encheria a resposta de marcas de fim.
            raise ValueError("ignore_eos cannot be combined with response_format")
        controle = ControleSaida.do_pedido(
            requisicao,
            vocabulario=self._vocabulario_controle,
            raciocinio_aberto=False,
            raciocinio_pode_abrir=raciocinio_pode_abrir,
        )
        if controle is not None:
            controle.iniciar_prompt(ids_prompt)
        return controle

    def _escolher_controlado_m5(self, trab: _TrabalhoM5, logits: torch.Tensor) -> int:
        """Escolhe o próximo token de uma vaga com controle e publica os `logprobs` dele.

        @param trab Trabalho com `controle`.
        @param logits Linha `[V]` FP32 de logits exatos.
        @return ID do token escolhido.
        @throws RuntimeError Se a linha tiver NaN ou infinito positivo, ou se nenhum token puder sair.
        @llmdoc O evento `logprobs` entra na fila antes do evento `tokens`, e por isso sai antes de qualquer texto do
                token, inclusive o do token de fim.
        """
        assert trab.controle is not None
        token = int(
            trab.controle.escolher(
                logits,
                temperatura=trab.temperatura,
                top_p=trab.top_p,
                top_k=trab.top_k,
                min_p=trab.min_p,
                presence_penalty=trab.presence_penalty,
            )
        )
        tokens_lp = trab.controle.drenar_logprobs()
        if tokens_lp and not trab.cancelado.is_set():
            trab.fila_saida.put_nowait({"tipo": "logprobs", "tokens": tokens_lp})
        return token

    @staticmethod
    def _vagas_em_passo_unico_m5(ativos: list[_TrabalhoM5], margem: int) -> list[_TrabalhoM5]:
        """Separa as vagas cujo próximo token tem de ser escolhido pelo controle de saída.

        @param ativos Trabalhos ativos.
        @param margem Quantos tokens o motor pode aceitar antes da próxima chamada, contando o passo em voo.
        @return Vagas que precisam andar 1 token neste passo; as outras seguem pelo caminho de sempre.
        @llmdoc A vaga que só tem orçamento de raciocínio usa MTP e Lookup longe do limite. Aqui o controle dela fica
                sabendo dos tokens que esse caminho aceitou.
        """
        unicas: list[_TrabalhoM5] = []
        for trab in ativos:
            if trab.controle is None:
                continue
            if not trab.passo_unico and trab.tokens_observados < len(trab.gerados):
                trab.controle.observar(trab.gerados[trab.tokens_observados :])
                trab.tokens_observados = len(trab.gerados)
            if trab.passo_unico or trab.controle.exige_passo_unico(margem):
                unicas.append(trab)
        return unicas

    def _entrada_radix_serve(self, entrada: Any, n_paginas: int, usar_mtp: bool) -> bool:
        """Diz se um pedido pode partir desta entrada do cache de prefixo.

        @param entrada Entrada encontrada por `buscar_melhor_prefixo`.
        @param n_paginas Páginas do pedido.
        @param usar_mtp Se `True`, a entrada precisa trazer também o KV e o estado do MTP.
        @return `True` se ela termina em fim de página, cabe nas páginas do pedido e tem tudo o que ele usa.
        """
        toks = len(entrada.tokens)
        nb = toks // self.tam_pagina
        if nb <= 0 or toks != nb * self.tam_pagina or nb > n_paginas:
            return False
        return not usar_mtp or (
            entrada.num_accepted_prev == 1
            and "draft::mtp_k" in entrada.kv_paginas
            and entrada.h_alvo_ultimo is not None
        )

    def _buscar_prefixo_radix(
        self,
        ids_entrada: list[int],
        vaga: int,
        paginas: list[int],
        usar_mtp: bool,
    ) -> tuple[int, torch.Tensor | None]:
        """Restaura o maior prefixo alinhado a página (`64` tokens) já em cache Radix na `vaga` (100% bit-exato).

        @param ids_entrada Tokens completos do prompt (`_TrabalhoM5.ids_radix`).
        @param vaga Índice da vaga (`0..vagas-1`).
        @param paginas Páginas físicas já alocadas para a sequência.
        @param usar_mtp Se True, exige que o snapshot contenha também o KV do MTP e `h_last` para recompor `pos-1`.
        @return Tupla `(tokens_restaurados, h_last_ou_None)` (`(0, None)` em miss).
        @llmdoc Usa hash encadeado incremental O(n) + validação exata dos tokens no hit (A19); para MTP,
                devolve `h_last` da posição `pos_radix - 1` para recomputar o slot `pos_radix - 1` do KV MTP
                com `ids_entrada[pos_radix]` real do novo pedido (A28).
        """
        self._ultimo_hit_radix_pos_puro = 0
        self._ultimo_hit_radix_uid_cow = ""
        self._ultimo_hit_radix_pos_cow = 0
        self._ultimo_hit_radix_tag_intra = ""
        max_blks = (len(ids_entrada) - 1) // self.tam_pagina
        if max_blks <= 0:
            self._metricas_radix["misses"] += 1
            return 0, None

        cache_t2 = self._cache_tier2
        ent_t2 = cache_t2.buscar_melhor_prefixo(ids_entrada)
        if ent_t2 is None:
            self._metricas_radix["misses"] += 1
            return 0, None
        toks_hit = len(ent_t2.tokens)
        nb = toks_hit // self.tam_pagina
        if not self._entrada_radix_serve(ent_t2, len(paginas), usar_mtp):
            self._metricas_radix["misses"] += 1
            return 0, None

        kv_dst: dict[str, torch.Tensor] = {}
        for di in range(self.num_dsa):
            kv_dst[f"dsa_kv_{di}"] = self.dsa_kv_cache[di]
            kv_dst[f"dsa_idx_{di}"] = self.dsa_idx_cache[di]
        if (
            "draft::mtp_k" in ent_t2.kv_paginas
            and self.mtp_k_cache is not None
            and self.mtp_v_cache is not None
            and self.mtp_idx_cache is not None
        ):
            kv_dst["draft::mtp_k"] = self.mtp_k_cache
            kv_dst["draft::mtp_v"] = self.mtp_v_cache
            kv_dst["draft::mtp_idx"] = self.mtp_idx_cache
        est_dst: dict[str, torch.Tensor] = {}
        for gi in range(self.num_gdp):
            est_dst[f"gdp_S_{gi}"] = self.gdp_S[gi]
            est_dst[f"gdp_conv_{gi}"] = self.gdp_conv[gi]
        try:
            res_t2 = cache_t2.restaurar_slot_gpu(
                ent_t2,
                kv_destino=kv_dst,
                estados_gdn_ple_destino=est_dst,
                paginas_destino=paginas[:nb],
                slot_id=vaga,
                sincronizar=True,
            )
        except LookupError:
            self._metricas_radix["misses"] += 1
            return 0, None
        self._metricas_radix["hits"] += 1
        self._metricas_radix["tokens_reusados"] += toks_hit
        self._metricas_radix["tokens_reaproveitados_total"] = (
            int(self._metricas_radix.get("tokens_reaproveitados_total", 0)) + toks_hit
        )
        self._metricas_radix["acertos_prefixo"] = int(self._metricas_radix.get("acertos_prefixo", 0)) + 1
        self._ultimo_hit_radix_pos_puro = min(toks_hit, max(0, int(getattr(ent_t2, "pos_prefill_puro", 0))))
        self._ultimo_hit_radix_uid_cow = str(getattr(ent_t2, "_m5_uid_cow", "") or "")
        self._ultimo_hit_radix_pos_cow = min(toks_hit, max(0, int(getattr(ent_t2, "_m5_pos_cow", 0))))
        self._ultimo_hit_radix_tag_intra = str(getattr(ent_t2, "_m5_tag_intra", "") or "")
        h_last_t2 = res_t2["h_alvo_ultimo"] if (usar_mtp) else None
        return toks_hit, h_last_t2

    def _gerar_uid_linhagem_t2(self) -> str:
        """Gera um identificador monotônico único de linhagem para deduplicação de blocos KV em Tier-2 RAM.

        @return String identificadora única da linhagem (`"m5_l<seq>"`).
        @llmdoc Sincronizado sob `self._lock` para unicidade estrita entre admissões e checkpoints.
        """
        with self._lock:
            seq = int(getattr(self, "_seq_linhagem_t2", 0)) + 1
            self._seq_linhagem_t2 = seq
        return f"m5_l{seq}"

    def _toks_por_bloco_tier2_m5(self) -> int:
        """Retorna a granularidade em tokens de cada bloco compartilhado do `CachePrefixoTier2RAM` (`16 * 64 = 1.024`).

        @return Quantidade inteira de tokens por bloco cheio de deduplicação Tier-2.
        @llmdoc Lê `bloco_paginas_kv` diretamente da instância `_cache_tier2` para manter alinhamento exato com o cache.
        """
        bloco_p = int(getattr(self._cache_tier2, "bloco_paginas_kv", 16))
        return max(self.tam_pagina, bloco_p * self.tam_pagina)

    def _registrar_ou_reivindicar_ramo_t2(self, escopo: str, bi: int, dig_b: bytes, req_id: int) -> bool:
        """Reivindica `(escopo, bi, dig_b)` para `req_id` caso nenhum outro pedido tenha gravado os mesmos `1.024` tokens.

        @param escopo Escopo candidato (`"cow::<uid>"` ou `"intra::<tag>"`).
        @param bi Índice do primeiro bloco cheio de `1.024` tokens estendido a partir do ponto de restauração.
        @param dig_b Digest BLAKE2b de `128` bits do prefixo até `(bi + 1) * toks_bloco`.
        @param req_id Identificador único da requisição candidata.
        @return `True` se `req_id` é o único dono de `(escopo, bi, dig_b)`; `False` se outro pedido já o ocupou.
        @llmdoc Como `CachePrefixoTier2RAM` indexa blocos compartilhados pelo hash encadeado completo dos tokens até o fim
                do bloco, ramos com tokens distintos no bloco `bi` (como o turno seguinte sem `reasoning_content` ou agentes
                bifurcando de um prefixo comum) possuem chaves disjuntas e permanecem donos extensíveis da mesma linhagem
                sem recópia D2H nem perda de propriedade em múltiplos turnos.
        """
        if not escopo:
            return False
        chave = (escopo, int(bi), dig_b)
        with self._lock:
            mapa = getattr(self, "_ramos_linhagem_t2", None)
            if mapa is None:
                mapa = OrderedDict()
                self._ramos_linhagem_t2 = mapa
            dono = mapa.get(chave)
            if dono is not None and dono != int(req_id):
                return False
            mapa[chave] = int(req_id)
            mapa.move_to_end(chave)
            while len(mapa) > MAX_RAMOS_LINHAGEM_TIER2_M5:
                mapa.popitem(last=False)
            return True

    def _liberar_ramo_se_dono_t2(self, chave: tuple[str, int, bytes] | None, req_id: int) -> None:
        """Libera uma chave `(escopo, bi, dig_b)` de `_ramos_linhagem_t2` caso ela ainda pertença a `req_id`.

        @param chave Tupla `(escopo, bi, dig_b)` reivindicada antes da gravação efetiva do bloco, ou `None`.
        @param req_id Identificador da requisição que está encerrando sem ter persistido o bloco reivindicado.
        @return None
        @llmdoc Evita que cancelamento durante o prefill deixe reivindicação órfã bloqueando a nova tentativa do mesmo prompt.
        """
        if chave is None:
            return
        alvo = int(req_id)
        with self._lock:
            mapa = getattr(self, "_ramos_linhagem_t2", None)
            if mapa is not None and mapa.get(chave) == alvo:
                mapa.pop(chave, None)

    def _purgar_ramos_req_t2(self, req_id: int) -> None:
        """Remove reivindicações de ramos Tier-2 pertencentes a uma requisição descartada por erro.

        @param req_id Identificador da requisição encerrada com falha.
        @return None
        @llmdoc Libera as chaves `(escopo, bi, dig_b)` associadas ao pedido descartado sob `self._lock`.
        """
        alvo = int(req_id)
        with self._lock:
            mapa = getattr(self, "_ramos_linhagem_t2", None)
            if not mapa:
                return
            chaves_rem = [ch for ch, dono in mapa.items() if dono == alvo]
            for ch in chaves_rem:
                mapa.pop(ch, None)

    def _resolver_claim_linhagem_t2(self, trab: _TrabalhoM5, ids_seq: Sequence[int]) -> None:
        """Resolve preguiçosamente a propriedade do escopo herdado assim que `ids_seq` completa o bloco `bi_claim_pendente_t2`.

        @param trab Trabalho dono da sequência em prefill ou decode.
        @param ids_seq Sequência completa de tokens disponível até o momento (prompt ou prefixo de checkpoint).
        @return None
        @llmdoc Se o primeiro bloco cheio após `pos_radix` tem digest inédito no escopo herdado, `trab` mantém a linhagem
                extensível (`0` recópia em todos os turnos subsequentes). Apenas quando outro pedido distinto já gravou
                exatamente os mesmos `1.024` tokens sob o mesmo escopo, `trab` preserva o compartilhamento CoW de
                `[0 .. pos_radix)` e isola o novo sufixo em uma nova tag herdável.
        """
        bi_pend = int(getattr(trab, "bi_claim_pendente_t2", -1))
        if bi_pend < 0:
            return
        toks_bloco = self._toks_por_bloco_tier2_m5()
        fim_bi = (bi_pend + 1) * toks_bloco
        if len(ids_seq) < fim_bi:
            return
        dig_b = _digest_bloco_linhagem_t2(ids_seq, fim_bi)
        escopo = (
            f"cow::{trab.uid_cow_t2}"
            if (trab.eh_dono_linhagem_t2 and trab.uid_cow_t2)
            else (f"intra::{trab.tag_intra_t2}" if trab.tag_intra_t2 else "")
        )
        trab.bi_claim_pendente_t2 = -1
        if escopo and self._registrar_ou_reivindicar_ramo_t2(escopo, bi_pend, dig_b, trab.req_id):
            trab.ramo_pendente_gravacao_t2 = (escopo, int(bi_pend), dig_b)
            return
        trab.ramo_pendente_gravacao_t2 = None
        if trab.eh_dono_linhagem_t2 and trab.uid_cow_t2:
            trab.eh_dono_linhagem_t2 = False
            trab.pos_cow_t2 = int(trab.pos_radix)
            trab.tag_intra_t2 = self._gerar_uid_linhagem_t2()
            return
        if trab.uid_cow_t2 and trab.pos_cow_t2 >= max(toks_bloco, int(trab.pos_radix) - trab.pos_cow_t2):
            trab.eh_dono_linhagem_t2 = False
            trab.tag_intra_t2 = self._gerar_uid_linhagem_t2()
            return
        trab.eh_dono_linhagem_t2 = True
        trab.uid_cow_t2 = self._gerar_uid_linhagem_t2()
        trab.pos_cow_t2 = 0
        trab.tag_intra_t2 = ""

    def _atribuir_linhagem_tier2_m5(self, trab: _TrabalhoM5, pos_radix: int) -> None:
        """Configura em `trab` os escopos `tag_cow_compartilhado` e `tag_intra_slot` para deduplicação Tier-2.

        @param trab Trabalho recém-admitido em uma vaga.
        @param pos_radix Quantidade de tokens restaurados do cache Tier-2 (`0` em miss).
        @return None
        @llmdoc Garante `trab.pos_radix = pos_radix` antes de qualquer resolução de colisão, preservando o prefixo CoW
                compartilhado `[0 .. pos_radix)` quando dois agentes repetem os mesmos `1.024` tokens seguintes, e mantém
                a propriedade extensível da linhagem entre turnos mesmo quando o cliente omite `reasoning_content`.
        """
        pos_radix_ef = max(0, int(pos_radix))
        trab.pos_radix = pos_radix_ef
        trab.ramo_pendente_gravacao_t2 = None
        if not trab.usar_radix:
            return
        uid_hit = str(getattr(self, "_ultimo_hit_radix_uid_cow", "") or "") if pos_radix_ef > 0 else ""
        pos_cow_hit = (
            min(pos_radix_ef, max(0, int(getattr(self, "_ultimo_hit_radix_pos_cow", 0))))
            if pos_radix_ef > 0
            else 0
        )
        tag_intra_hit = str(getattr(self, "_ultimo_hit_radix_tag_intra", "") or "") if pos_radix_ef > 0 else ""
        toks_bloco = self._toks_por_bloco_tier2_m5()
        bi_novo = pos_radix_ef // toks_bloco
        trab.ultimo_ckpt_pos = pos_radix_ef
        trab.max_pos_salva_t2 = pos_radix_ef
        trab.bi_claim_pendente_t2 = -1

        if uid_hit and pos_radix_ef > 0 and pos_cow_hit == pos_radix_ef:
            trab.eh_dono_linhagem_t2 = True
            trab.uid_cow_t2 = uid_hit
            trab.pos_cow_t2 = pos_radix_ef
            trab.tag_intra_t2 = ""
            trab.bi_claim_pendente_t2 = bi_novo
            self._resolver_claim_linhagem_t2(trab, trab.ids_radix)
            return
        if pos_radix_ef > 0 and tag_intra_hit:
            trab.eh_dono_linhagem_t2 = False
            trab.uid_cow_t2 = uid_hit
            trab.pos_cow_t2 = pos_cow_hit if uid_hit else 0
            trab.tag_intra_t2 = tag_intra_hit
            trab.bi_claim_pendente_t2 = bi_novo
            self._resolver_claim_linhagem_t2(trab, trab.ids_radix)
            return
        if uid_hit and pos_cow_hit > 0 and pos_cow_hit >= (len(trab.ids_entrada) // 2):
            trab.eh_dono_linhagem_t2 = False
            trab.uid_cow_t2 = uid_hit
            trab.pos_cow_t2 = pos_cow_hit
            trab.tag_intra_t2 = self._gerar_uid_linhagem_t2()
            return
        trab.eh_dono_linhagem_t2 = True
        trab.uid_cow_t2 = self._gerar_uid_linhagem_t2()
        trab.pos_cow_t2 = 0
        trab.tag_intra_t2 = ""
        trab.max_pos_salva_t2 = 0

    def _salvar_prefixo_radix(
        self,
        ids_prefixo: list[int],
        vaga: int,
        paginas: list[int],
        tem_mtp: bool,
        *,
        h_last: torch.Tensor | None = None,
        snap_gdp_override: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None,
        pos_prefill_puro_max: int = 0,
        trab: _TrabalhoM5 | None = None,
        aguardar_kv_gpu: bool = False,
    ) -> None:
        """Grava checkpoint exato de um prefixo alinhado a página (`64` tokens) no cache Radix em RAM CPU.

        @param ids_prefixo Lista de IDs do prefixo (comprimento múltiplo exato de `64`).
        @param vaga Vaga cujo estado GDP será salvo.
        @param paginas Lista de páginas físicas da sequência.
        @param tem_mtp Indica se o cache KV do MTP foi populado até `len(ids_prefixo) - 2`.
        @param h_last Tensor `[1, 5632]` BF16 da posição `len(ids_prefixo) - 1` para recomputar MTP no restore.
        @param snap_gdp_override Tupla opcional `(snap_S, snap_conv)` capturada no offset exato do checkpoint.
        @param pos_prefill_puro_max Maior fronteira canônica alcançada sem desvio antes deste checkpoint (`>= 0`).
                                    Garante deduplicação global cross-slot em Tier-2 para todos os blocos puros
                                    `[0..pos_dedup_puro)` sem deduplicar globalmente blocos de chunks preemptivos.
        @param trab Trabalho opcional dono da gravação para propagação de linhagem CoW/intra-slot e conferência.
        @param aguardar_kv_gpu Se `True`, enfileira `wait_event(ev_kv)` na stream HIP corrente após o D2H KV
                               (usado em checkpoints intermediários de decode antes do próximo passo escrever o slot `K - 1` do MTP).
        @return None
        @llmdoc Respeita `self._radix_max_bytes`, habilita deduplicação global cross-slot até `pos_dedup_puro` e
                deduplicação por linhagem CoW / intra-slot nos blocos seguintes (`0` duplicação quadrática de RAM e D2H).
                A entrada nasce em conferência (`vaga + 1`) até confirmação de estado finito.
        """
        n_tok_pref = len(ids_prefixo)
        nb = n_tok_pref // self.tam_pagina
        if nb <= 0 or n_tok_pref != nb * self.tam_pagina:
            return
        tem_mtp_ef = bool(
            tem_mtp
            and h_last is not None
            and self.mtp_k_cache is not None
            and self.mtp_v_cache is not None
            and self.mtp_idx_cache is not None
        )

        chunk_max_canon = getattr(self, "_prefill_chunk_max", PREFILL_CHUNK_MAX_PADRAO_M5)
        pos_dedup_puro = min(n_tok_pref, max(0, int(pos_prefill_puro_max)))
        if pos_dedup_puro > 0 and not _eh_fronteira_canonica_radix(pos_dedup_puro, chunk_max_canon):
            pos_dedup_puro = 0
        tag_dedup_m5 = f"m5_c{chunk_max_canon}_ck{PASSO_CHECKPOINT_RADIX_M5}_p{self.tam_pagina}"

        cache_t2 = self._cache_tier2
        if cache_t2.tocar_se_existe(
            ids_prefixo,
            pos_prefill_puro_min=pos_dedup_puro,
            tag_caminho_dedup=tag_dedup_m5 if pos_dedup_puro > 0 else "",
            exigir_h_alvo=tem_mtp_ef,
        ):
            if snap_gdp_override is not None:
                getattr(self, "_slot_por_snap_S_id", {}).pop(id(snap_gdp_override[0]), None)
            if trab is not None:
                if trab.ramo_pendente_gravacao_t2 is not None:
                    _, bi_pend_hit, _ = trab.ramo_pendente_gravacao_t2
                    if n_tok_pref >= (bi_pend_hit + 1) * self._toks_por_bloco_tier2_m5():
                        trab.ramo_pendente_gravacao_t2 = None
                if n_tok_pref > trab.ultimo_ckpt_pos:
                    trab.ultimo_ckpt_pos = n_tok_pref
            return

        kv_map: dict[str, torch.Tensor] = {}
        for di in range(self.num_dsa):
            kv_map[f"dsa_kv_{di}"] = self.dsa_kv_cache[di]
            kv_map[f"dsa_idx_{di}"] = self.dsa_idx_cache[di]
        if tem_mtp_ef:
            kv_map["draft::mtp_k"] = self.mtp_k_cache
            kv_map["draft::mtp_v"] = self.mtp_v_cache
            kv_map["draft::mtp_idx"] = self.mtp_idx_cache

        usar_anel = getattr(self, "_buf_tier2_snap_S", None) is not None
        slot_anel: int | None = None
        est_map: dict[str, torch.Tensor] = {}
        h_src_t2 = h_last if tem_mtp_ef else None
        if usar_anel:
            mapa_slots = getattr(self, "_slot_por_snap_S_id", {})
            if snap_gdp_override is not None and id(snap_gdp_override[0]) in mapa_slots:
                slot_anel = mapa_slots.pop(id(snap_gdp_override[0]))
                snap_S_ov, snap_conv_ov = snap_gdp_override
                for gi in range(self.num_gdp):
                    est_map[f"gdp_S_{gi}"] = snap_S_ov[gi]
                    est_map[f"gdp_conv_{gi}"] = snap_conv_ov[gi]
            else:
                slot_anel = self._reservar_slot_snap_tier2()
                if snap_gdp_override is not None:
                    snap_S_ov, snap_conv_ov = snap_gdp_override
                    for gi in range(self.num_gdp):
                        dst_s = self._buf_tier2_snap_S[slot_anel, gi]
                        dst_c = self._buf_tier2_snap_conv[slot_anel, gi]
                        dst_s.copy_(snap_S_ov[gi])
                        dst_c.copy_(snap_conv_ov[gi])
                        est_map[f"gdp_S_{gi}"] = dst_s
                        est_map[f"gdp_conv_{gi}"] = dst_c
                else:
                    for gi in range(self.num_gdp):
                        dst_s = self._buf_tier2_snap_S[slot_anel, gi]
                        dst_c = self._buf_tier2_snap_conv[slot_anel, gi]
                        dst_s.copy_(self.gdp_S[gi][vaga])
                        dst_c.copy_(self.gdp_conv[gi][vaga])
                        est_map[f"gdp_S_{gi}"] = dst_s
                        est_map[f"gdp_conv_{gi}"] = dst_c
            if tem_mtp_ef and h_last is not None:
                dst_h = self._buf_tier2_snap_h[slot_anel]
                dst_h.copy_(h_last)
                h_src_t2 = dst_h
        else:
            if snap_gdp_override is not None:
                snap_S_ov, snap_conv_ov = snap_gdp_override
                for gi in range(self.num_gdp):
                    est_map[f"gdp_S_{gi}"] = snap_S_ov[gi]
                    est_map[f"gdp_conv_{gi}"] = snap_conv_ov[gi]
            else:
                for gi in range(self.num_gdp):
                    est_map[f"gdp_S_{gi}"] = self.gdp_S[gi][vaga]
                    est_map[f"gdp_conv_{gi}"] = self.gdp_conv[gi][vaga]

        uid_cow = ""
        pos_cow = 0
        tag_intra = ""
        max_salva_ant = 0
        if trab is not None:
            self._resolver_claim_linhagem_t2(trab, ids_prefixo)
            max_salva_ant = max(0, int(trab.max_pos_salva_t2))
            if trab.eh_dono_linhagem_t2 and trab.uid_cow_t2:
                uid_cow = trab.uid_cow_t2
                pos_cow = n_tok_pref
            else:
                if trab.uid_cow_t2 and trab.pos_cow_t2 > 0:
                    uid_cow = trab.uid_cow_t2
                    pos_cow = min(n_tok_pref, int(trab.pos_cow_t2))
                tag_intra = trab.tag_intra_t2
        ent_t2 = cache_t2.salvar_slot_assincrono(
            tokens=ids_prefixo,
            kv_paginas=kv_map,
            estados_gdn_ple=est_map,
            h_alvo_ultimo=h_src_t2,
            num_accepted_prev=1 if tem_mtp_ef else 0,
            paginas_usadas=paginas[:nb],
            pos_prefill_puro=pos_dedup_puro,
            tag_caminho_dedup=tag_dedup_m5,
            registrar_evento_estados=True,
            tag_intra_slot=tag_intra,
            tag_cow_compartilhado=uid_cow,
            pos_cow_compartilhado=pos_cow,
            em_conferencia=vaga + 1,
        )
        if ent_t2 is not None:
            if uid_cow and pos_cow > 0:
                ent_t2._m5_uid_cow = uid_cow
                ent_t2._m5_pos_cow = pos_cow
            if tag_intra:
                ent_t2._m5_tag_intra = tag_intra
            if trab is not None:
                toks_bloco = self._toks_por_bloco_tier2_m5()
                bi_ini = max_salva_ant // toks_bloco
                fim_bi_ini = (bi_ini + 1) * toks_bloco
                if n_tok_pref > max_salva_ant and n_tok_pref >= fim_bi_ini:
                    escopo_reg = (
                        f"cow::{trab.uid_cow_t2}"
                        if (trab.eh_dono_linhagem_t2 and trab.uid_cow_t2)
                        else (f"intra::{trab.tag_intra_t2}" if trab.tag_intra_t2 else "")
                    )
                    if escopo_reg:
                        self._registrar_ou_reivindicar_ramo_t2(
                            escopo_reg,
                            bi_ini,
                            _digest_bloco_linhagem_t2(ids_prefixo, fim_bi_ini),
                            trab.req_id,
                        )
                if trab.ramo_pendente_gravacao_t2 is not None:
                    _, bi_pend_ok, _ = trab.ramo_pendente_gravacao_t2
                    if n_tok_pref >= (bi_pend_ok + 1) * toks_bloco:
                        trab.ramo_pendente_gravacao_t2 = None
                trab.tem_ckpt_em_conferencia = True
                if n_tok_pref > trab.max_pos_salva_t2:
                    trab.max_pos_salva_t2 = n_tok_pref
                if n_tok_pref > trab.ultimo_ckpt_pos:
                    trab.ultimo_ckpt_pos = n_tok_pref
            ev_est = getattr(ent_t2, "evento_estados_copia", None) or getattr(ent_t2, "evento_copia", None)
            ev_kv = getattr(ent_t2, "evento_copia", None)
            if usar_anel and slot_anel is not None:
                self._ev_tier2_snap_d2h[slot_anel] = ev_est
                if tem_mtp_ef:
                    # O último bloco de `draft::mtp_*` é sempre privado em Tier-2 (`chave_dedup=None`);
                    # zera o slot `len(ids_prefixo) - 1` diretamente na RAM na stream DMA sem destruir a página HBM3E!
                    bloco_p = int(getattr(cache_t2, "bloco_paginas_kv", 16))
                    idx_pag_loc = (nb - 1) % bloco_p
                    pares_z: list[tuple[Any, Any]] = []
                    for nome_m, z_gpu in (
                        ("draft::mtp_k", self._zero_mtp_kv_slot),
                        ("draft::mtp_v", self._zero_mtp_kv_slot),
                        ("draft::mtp_idx", self._zero_mtp_idx_slot),
                    ):
                        pool_m = getattr(ent_t2, "kv_blocos_pool", {}).get(nome_m)
                        if pool_m:
                            dst_z = pool_m[-1][idx_pag_loc, self.tam_pagina - 1]
                        else:
                            dst_z = ent_t2.kv_paginas[nome_m][nb - 1, self.tam_pagina - 1]
                        pares_z.append((dst_z, z_gpu))
                    if ev_kv is not None and hasattr(cache_t2, "copiar_para_ram"):
                        try:
                            ev_z = cache_t2.copiar_para_ram(pares_z)
                            ent_t2.evento_copia = ev_z
                            ev_kv = ev_z
                        except Exception:
                            ev_kv.synchronize()
                            for dst_z, _ in pares_z:
                                dst_z.zero_()
                    else:
                        for dst_z, _ in pares_z:
                            dst_z.zero_()
                if ev_kv is not None:
                    self._ev_kv_tier2_por_vaga[vaga] = ev_kv
                    if aguardar_kv_gpu:
                        torch.cuda.current_stream(self.device).wait_event(ev_kv)
            else:
                stream_t2 = getattr(cache_t2, "_stream_copia", None)
                if snap_gdp_override is not None and stream_t2 is not None:
                    for t_ov in snap_gdp_override[0]:
                        if t_ov.is_cuda:
                            t_ov.record_stream(stream_t2)
                    for t_ov in snap_gdp_override[1]:
                        if t_ov.is_cuda:
                            t_ov.record_stream(stream_t2)
                if tem_mtp_ef and h_last is not None and h_last.is_cuda and stream_t2 is not None:
                    h_last.record_stream(stream_t2)
                if tem_mtp_ef:
                    bloco_p = int(getattr(cache_t2, "bloco_paginas_kv", 16))
                    idx_pag_loc = (nb - 1) % bloco_p
                    z_kv_ref = getattr(self, "_zero_mtp_kv_slot", None)
                    z_idx_ref = getattr(self, "_zero_mtp_idx_slot", None)
                    pares_z_fb: list[tuple[Any, Any]] = []
                    for nome_m, z_gpu in (
                        ("draft::mtp_k", z_kv_ref),
                        ("draft::mtp_v", z_kv_ref),
                        ("draft::mtp_idx", z_idx_ref),
                    ):
                        pool_m = getattr(ent_t2, "kv_blocos_pool", {}).get(nome_m)
                        if pool_m:
                            dst_z = pool_m[-1][idx_pag_loc, self.tam_pagina - 1]
                        else:
                            dst_z = ent_t2.kv_paginas[nome_m][nb - 1, self.tam_pagina - 1]
                        pares_z_fb.append((dst_z, z_gpu))
                    if ev_kv is not None and z_kv_ref is not None and z_idx_ref is not None and hasattr(cache_t2, "copiar_para_ram"):
                        try:
                            ev_z = cache_t2.copiar_para_ram(pares_z_fb)
                            ent_t2.evento_copia = ev_z
                            ev_kv = ev_z
                        except Exception:
                            ev_kv.synchronize()
                            for dst_z, _ in pares_z_fb:
                                dst_z.zero_()
                    else:
                        if ev_kv is not None:
                            ev_kv.synchronize()
                        for dst_z, _ in pares_z_fb:
                            dst_z.zero_()
                if ev_est is not None:
                    torch.cuda.current_stream().wait_event(ev_est)
                if ev_kv is not None:
                    self._ev_kv_tier2_por_vaga[vaga] = ev_kv
                    if tem_mtp_ef or aguardar_kv_gpu:
                        torch.cuda.current_stream().wait_event(ev_kv)
        return


    @torch.no_grad()
    def gerar_ids_brutos(
        self,
        ids_entrada: list[int],
        *,
        max_tokens: int = 128,
        temperatura: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 0,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        parar_em_eos: bool = True,
        modo_spec: str = "auto",
        mtp_profundidade: int = 3,
        usar_radix: bool = True,
    ) -> dict[str, Any]:
        """Executa prefill + decode completo (Native MTP Depth-3 GPU-chained, Lookup T=8, Leviathan δ=0, Radix Cache).

        @param ids_entrada Lista de IDs de entrada.
        @param max_tokens Máximo de tokens de saída.
        @param temperatura Temperatura (`0.0` ativa CABECA-PODA INT8 0-ULP; `>0` usa Leviathan δ=0 no spec).
        @param top_p Nucleus sampling.
        @param top_k Top-K sampling.
        @param min_p Limiar relativo ao pico (`0.0` desativa; oficial Mistral 5 = `0.005`); sob `temperatura > 0`
                     com `min_p == 0.0` (e `top_p > 0.0`), usa o fallback exato CPU/FP32 em vez de CABECA-PODA2 GPU.
        @param presence_penalty Penalidade de presença.
        @param parar_em_eos Encerra ao gerar `</s>` (`eos_token_id == 2`).
        @param modo_spec `"auto"` (Lookup T=8 com fallback MTP3 T=4), `"mtp3"`, `"lookup"` ou `"none"`.
        @param mtp_profundidade Profundidade do MTP (`1..3`, padrão `3` -> `T=4`).
        @param usar_radix Habilita reutilização de prefixo Radix alinhado a 64 tokens.
        @return Dicionário com texto, IDs gerados, TTFT, vazões, aceitação média e contagens spec.
        @llmdoc Em `modo_spec != "none"`, a verificação é exata (`δ=0`) em relação à passada do alvo. Em greedy, o texto pode diferir
                de `none`, porque o tamanho do passo muda o arredondamento.
        """
        resumo: dict[str, Any] | None = None
        for ev in self._submeter_trabalho_streaming(
            ids_entrada, max_tokens=max_tokens, temperatura=temperatura,
            top_p=top_p, top_k=top_k, min_p=min_p, presence_penalty=presence_penalty,
            parar_em_eos=parar_em_eos, modo_spec=modo_spec,
            mtp_profundidade=mtp_profundidade, usar_radix=usar_radix,
        ):
            if ev["tipo"] == "resumo":
                resumo = {k: v for k, v in ev.items() if k != "tipo"}
        assert resumo is not None
        return resumo

    def _atualizar_politica_t_lote_b5(self, B: int, T_exec: int, aceitos_por_vaga: list[int]) -> None:
        """Atualiza a política adaptativa `T=2 <-> T=4` em lotes `B > 4` segundo a aceitação medida.

        @param B Número de vagas simultâneas no lote (`> 4` para ativação).
        @param T_exec Comprimento especulativo executado no passo (`2` ou `4`).
        @param aceitos_por_vaga Lista com os tokens aceitos em cada vaga (`1..T_exec`).
        @return None
        @llmdoc Mantém média móvel exponencial (`0.80 / 0.20`) da taxa de aceitação de rascunhos com histerese
                (`>= 0.72` promove `T=2 -> T=4`; `< 0.52` rebaixa `T=4 -> T=2`) e cooldown de 8 passos para
                evitar oscilações em `B = 5..8`.
        """
        if (
            B <= 4
            or T_exec <= 1
            or not aceitos_por_vaga
        ):
            return
        acc_passo = sum(max(0, min(int(n) - 1, T_exec - 1)) for n in aceitos_por_vaga) / float(B * (T_exec - 1))
        ema_novo = 0.80 * float(getattr(self, "_ema_acc_lote_b5", 0.55)) + 0.20 * acc_passo
        self._ema_acc_lote_b5 = ema_novo
        cd = int(getattr(self, "_cooldown_t_lote_b5", 0))
        if cd > 0:
            cd -= 1
            self._cooldown_t_lote_b5 = cd
        if cd <= 0:
            t_ativo = int(getattr(self, "_t_lote_b5_ativo", 2))
            if t_ativo == 2 and ema_novo >= 0.72:
                self._t_lote_b5_ativo = 4
                self._cooldown_t_lote_b5 = 8
            elif t_ativo == 4 and ema_novo < 0.52:
                self._t_lote_b5_ativo = 2
                self._cooldown_t_lote_b5 = 8

    def _escolher_t_lote_m5(self, B: int) -> int:
        """Escolhe o comprimento especulativo `T` (`4`, `2` ou `1`) para um lote de tamanho `B`.

        @param B Número de sequências ativas no lote (`>= 1`).
        @return `4` (`MTP3`), `2` (`MTP1`) ou `1` (sem spec caso `B * 2 > _m_max_scratch`).
        @llmdoc Respeita `_batch_mtp3_max_b` quando fixo; para `B > 4` sob `_batch_mtp_adaptativo_b5` e suporte
                nativo `M <= 32`, alterna dinamicamente entre `T=2` e `T=4` via `_t_lote_b5_ativo`.
        """
        m_max = int(self._m_max_scratch)
        if B <= int(getattr(self, "_batch_mtp3_max_b", 8)):
            t_cand = 4
        elif B > 4 and B * 4 <= m_max:
            t_cand = int(getattr(self, "_t_lote_b5_ativo", 2))
        else:
            t_cand = 2
        if B * t_cand > m_max:
            t_cand = 2 if (B * 2 <= m_max) else 1
        return t_cand

    # =========================================================================
    # ESCALONADOR CONTÍNUO NATIVO + OVERLAP HOST-GPU DUPLO-BUFFER (PRIORIDADE 3)
    # =========================================================================

    def _submeter_trabalho_streaming(
        self,
        ids_entrada: list[int],
        *,
        max_tokens: int = 128,
        temperatura: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 0,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        parar_em_eos: bool = True,
        modo_spec: str = "auto",
        mtp_profundidade: int = 3,
        usar_radix: bool = True,
        controle: ControleSaida | None = None,
        passo_sozinho: bool = False,
        imagens: ImagensPromptMistral | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Submete uma requisição à fila do escalonador contínuo e consome seus eventos sem travar a GPU.

        @param ids_entrada Tokens de entrada validados.
        @param max_tokens Máximo de tokens de saída.
        @param temperatura Temperatura de amostragem (`0.0` = greedy).
        @param top_p Nucleus sampling.
        @param top_k Top-K sampling.
        @param min_p Limiar relativo ao pico (`0.0` desativa; oficial Mistral 5 = `0.005`); sob `temperatura > 0`
                     com `min_p == 0.0` (e `top_p > 0.0`), usa o fallback exato CPU/FP32 em vez de CABECA-PODA2 GPU.
        @param presence_penalty Penalidade de presença.
        @param parar_em_eos Encerra ao gerar EOS.
        @param modo_spec `"auto"`, `"mtp3"`, `"mtp5"`, `"mtp7"`, `"mtp_auto"`, `"lookup"` ou `"none"`.
        @param mtp_profundidade Profundidade inicial MTP (`1..7`).
        @param usar_radix Habilita cache de prefixo Radix/Tier-2.
        @param controle Controle de saída do pedido, ou None. Com ele a vaga anda 1 token por passo, sem rascunho; se o
                        único recurso é o orçamento de raciocínio, isso só acontece perto do limite.
        @param passo_sozinho True no pedido com semente: lê o prompt em pedaços de tamanho fixo e anda em passos só dele.
        @param imagens Imagens de `ids_entrada`, ou None num pedido só de texto.
        @return Iterador de eventos `tokens` a cada passo e um `resumo` no fim; com `logprobs` pedido, também os eventos
                `logprobs`, cada um antes dos `tokens` a que se refere.
        @llmdoc Sinaliza `trabalho.cancelado` em `finally` quando o cliente interrompe (stop/desconexão).
        """
        n_in = len(ids_entrada)
        if n_in == 0:
            raise ValueError("ids_entrada cannot be empty")
        if n_in >= self.contexto_maximo:
            raise ValueError(f"Prompt ({n_in} tokens) exceeds contexto_maximo={self.contexto_maximo}")
        max_tokens_ef = max(0, min(int(max_tokens), self.contexto_maximo - n_in))
        if max_tokens_ef == 0:
            yield {
                "tipo": "resumo",
                "texto": "",
                "ids_saida": [],
                "tokens_entrada": n_in,
                "tokens_reaproveitados": 0,
                "tokens_saida": 0,
                "ttft_ms": 0.0,
                "prefill_tok_s": 0.0,
                "decode_tok_s": 0.0,
                "mtp_tokens_por_passo": 1.0,
                "passos_decode": 0,
                "passos_mtp": 0,
                "passos_lookup": 0,
                "modo_spec": modo_spec,
                "latch": {"armado": False},
            }
            return

        usar_mtp = (
            self._mtp is not None
            and modo_spec in ("auto", "mtp3", "mtp5", "mtp7", "mtp_auto")
            and mtp_profundidade >= 1
        )
        usar_lookup = modo_spec in ("auto", "lookup")
        if modo_spec == "mtp3":
            prof_mtp, prof_max, adapt = 3, 3, False
        elif modo_spec == "mtp5":
            prof_mtp, prof_max, adapt = 5, 5, False
        elif modo_spec == "mtp7":
            prof_mtp, prof_max, adapt = 7, 7, False
        elif modo_spec == "mtp_auto":
            prof_max = getattr(self, "_mtp_prof_max", 7)
            prof_mtp, adapt = 3, (prof_max > 3)
        else:
            prof_mtp = max(1, min(7, int(mtp_profundidade)))
            prof_max = max(prof_mtp, getattr(self, "_mtp_prof_max", 3))
            adapt = prof_max > 3
        # Margem negativa: só é verdadeiro para quem precisa do controle em todo token, e não só perto do orçamento.
        passo_unico = controle is not None and controle.exige_passo_unico(-1)
        if passo_unico:
            usar_lookup = False
            modo_spec = "none"
        greedy_poda = (
            bool(getattr(self, "usar_poda2", True))
            and getattr(self, "poda_w_i8", None) is not None
            and temperatura <= 0.0
            and presence_penalty == 0.0
        )

        with self._cond_escalonador:
            err_fatal = getattr(self, "_erro_fatal_escalonador", None)
            if err_fatal is not None:
                raise RuntimeError(
                    f"Mistral5 scheduler stopped after fatal error: {type(err_fatal).__name__}: {err_fatal}"
                ) from err_fatal
            if self._fechado:
                raise RuntimeError("MotorMistral5MI350 is closed")
            th_esc = self._thread_escalonador
            if not th_esc.is_alive():
                raise RuntimeError("Mistral5 scheduler thread is not alive")
            self._seq_req_id += 1
            trab = _TrabalhoM5(
                req_id=self._seq_req_id,
                ids_entrada=list(ids_entrada),
                max_tokens=max_tokens_ef,
                temperatura=float(temperatura),
                top_p=float(top_p),
                top_k=int(top_k),
                min_p=float(min_p),
                presence_penalty=float(presence_penalty),
                parar_em_eos=bool(parar_em_eos),
                modo_spec=modo_spec,
                mtp_profundidade=prof_mtp,
                usar_radix=bool(usar_radix),
                usar_mtp=usar_mtp,
                usar_lookup=usar_lookup,
                greedy_poda=greedy_poda,
                prof_mtp=prof_mtp,
                prof_mtp_atual=prof_mtp,
                prof_mtp_max=prof_max,
                mtp_adaptativo=adapt,
                controle=controle,
                passo_unico=passo_unico,
                passo_sozinho=passo_sozinho,
                imagens=imagens,
            )
            self._fila_trabalhos.append(trab)
            self._cond_escalonador.notify_all()

        try:
            while True:
                try:
                    ev = trab.fila_saida.get(timeout=0.5)
                except queue.Empty:
                    err_fatal = getattr(self, "_erro_fatal_escalonador", None)
                    if err_fatal is not None:
                        raise RuntimeError(
                            f"Mistral5 scheduler failed while awaiting response: "
                            f"{type(err_fatal).__name__}: {err_fatal}"
                        ) from err_fatal
                    th_esc = self._thread_escalonador
                    if not th_esc.is_alive():
                        try:
                            ev = trab.fila_saida.get_nowait()
                        except queue.Empty:
                            raise RuntimeError(
                                "Mistral5 scheduler thread died while awaiting response"
                            )
                    else:
                        continue
                if ev is None:
                    break
                if ev.get("tipo") == "erro_interno":
                    exc_ev = ev.get("exc")
                    if isinstance(exc_ev, BaseException):
                        raise exc_ev
                    raise RuntimeError(str(ev.get("erro") or "Mistral5 scheduler internal error"))
                yield ev
        finally:
            trab.cancelado.set()
            with self._cond_escalonador:
                self._cond_escalonador.notify_all()

    def _paginas_necessarias_trab(self, trab: _TrabalhoM5) -> int:
        """Calcula o número total de páginas KV necessárias para admitir `trab`.

        @param trab Trabalho candidato da fila do escalonador.
        @return Quantidade inteira de páginas KV (`>= 1`).
        @llmdoc Usado pelo escalonador contínuo para evitar bloqueio de fila e stalls de overlap (`A18`/`A19`).
        """
        n_tot = min(self.contexto_maximo, len(trab.ids_entrada) + trab.max_tokens + self._max_t_spec)
        return (n_tot + self.tam_pagina - 1) // self.tam_pagina

    def _tem_candidato_admissivel_locked(
        self,
        max_paginas: int | None,
        ultrapassagens_topo: tuple[int, int],
        *,
        max_ultrapassagens: int = 8,
    ) -> bool:
        """Verifica sob `_cond_escalonador` se há trabalho admissível sem violar reserva anti-inanição do topo.

        @param max_paginas Páginas livres disponíveis (quando há ativos); `None` não restringe.
        @param ultrapassagens_topo Par `(req_id_topo, contagem)` de ultrapassagens por falta de páginas.
        @param max_ultrapassagens Limite de ultrapassagens antes de reservar páginas para o topo (`A20`).
        @return `True` se houver trabalho cancelado a drenar ou trabalho elegível admissível.
        @llmdoc Alinhado 1:1 a `_escolher_proximo_trabalho_locked`; preserva overlap duplo-buffer (`A18`),
                evita bloqueio de fila (`A19`) e impede inanição de pedidos grandes (`A20`).
        """
        if not self._fila_trabalhos:
            return False
        if any(t.cancelado.is_set() for t in self._fila_trabalhos):
            return True
        if max_paginas is None:
            return True
        topo = self._fila_trabalhos[0]
        if self._paginas_necessarias_trab(topo) <= max_paginas:
            return True
        req_id_topo, cnt_topo = ultrapassagens_topo
        if req_id_topo == topo.req_id and cnt_topo >= max_ultrapassagens:
            return False
        return any(self._paginas_necessarias_trab(t) <= max_paginas for t in self._fila_trabalhos)

    def _escolher_proximo_trabalho_locked(
        self,
        furafila_curtos: int,
        *,
        max_paginas: int | None = None,
        ultrapassagens_topo: tuple[int, int] = (0, 0),
        max_ultrapassagens: int = 8,
    ) -> tuple[_TrabalhoM5 | None, int, tuple[int, int]]:
        """Seleciona o próximo trabalho admissível da fila sob `_cond_escalonador`, priorizando curtos/hits sem inanição.

        @param furafila_curtos Contador consecutivo de prompts curtos promovidos à frente de um longo.
        @param max_paginas Limite atual de páginas livres (quando há ativos em curso); `None` não restringe.
        @param ultrapassagens_topo Par `(req_id_topo, contagem)` de ultrapassagens sobre o topo sem páginas.
        @param max_ultrapassagens Teto de ultrapassagens antes de reservar páginas para o topo (`A20`).
        @return Tupla `(trabalho_ou_None, novo_furafila_curtos, novo_ultrapassagens_topo)`.
        @llmdoc Descarta trabalhos já cancelados, permite ultrapassar um topo sem páginas até `max_ultrapassagens`
                vezes (`A19`) e então reserva páginas até o topo caber (`A20`), garantindo ausência de inanição.
        """
        if self._fila_trabalhos:
            vivos: deque[_TrabalhoM5] = deque()
            for item in self._fila_trabalhos:
                if item.cancelado.is_set():
                    item.fila_saida.put_nowait(None)
                else:
                    vivos.append(item)
            self._fila_trabalhos = vivos
        if not self._fila_trabalhos:
            return None, 0, (0, 0)

        topo = self._fila_trabalhos[0]
        req_id_topo, cnt_topo = ultrapassagens_topo
        if req_id_topo != topo.req_id:
            req_id_topo, cnt_topo = topo.req_id, 0

        topo_cabe = (max_paginas is None) or (self._paginas_necessarias_trab(topo) <= max_paginas)
        if not topo_cabe and cnt_topo >= max_ultrapassagens:
            # A20: reserva páginas para o pedido grande no topo — impede inanição sob fluxo contínuo de curtos.
            return None, furafila_curtos, (req_id_topo, cnt_topo)

        elegiveis = [
            idx
            for idx, cand in enumerate(self._fila_trabalhos)
            if max_paginas is None or self._paginas_necessarias_trab(cand) <= max_paginas
        ]
        if not elegiveis:
            return None, furafila_curtos, (req_id_topo, cnt_topo)

        def _retirar_indice(pos_alvo: int) -> _TrabalhoM5:
            if pos_alvo == 0:
                return self._fila_trabalhos.popleft()
            lista_tmp = list(self._fila_trabalhos)
            esc_item = lista_tmp.pop(pos_alvo)
            self._fila_trabalhos.clear()
            self._fila_trabalhos.extend(lista_tmp)
            return esc_item

        def _atualizar_ultrapassagem(pos_escolhida: int) -> tuple[int, int]:
            if pos_escolhida == 0:
                return (0, 0)
            if not topo_cabe:
                return (req_id_topo, cnt_topo + 1)
            return (req_id_topo, cnt_topo)

        primeiro_el = elegiveis[0]
        if len(elegiveis) == 1 or furafila_curtos >= 4:
            novo_ff = 0 if primeiro_el == 0 else furafila_curtos
            return _retirar_indice(primeiro_el), novo_ff, _atualizar_ultrapassagem(primeiro_el)

        # Procura primeiro prompt curto (<= 2048) ou hit rápido em Tier-2 RAM entre os elegíveis
        cache_t2 = self._cache_tier2
        idx_melhor = -1
        for idx in elegiveis:
            cand = self._fila_trabalhos[idx]
            if len(cand.ids_entrada) <= PREFILL_CHUNK_PREEMPTIVO_M5:
                idx_melhor = idx
                break
            if cand.usar_radix and len(cand.ids_entrada) >= self.tam_pagina + 1:
                pos_ck = ((len(cand.ids_entrada) - 1) // self.tam_pagina) * self.tam_pagina
                if pos_ck > 0 and cache_t2.tocar_se_existe(cand.ids_radix[:pos_ck], exigir_h_alvo=cand.usar_mtp):
                    idx_melhor = idx
                    break
        if idx_melhor > primeiro_el:
            return _retirar_indice(idx_melhor), furafila_curtos + 1, _atualizar_ultrapassagem(idx_melhor)
        return _retirar_indice(primeiro_el), 0, _atualizar_ultrapassagem(primeiro_el)

    def _sincronizar_lote_gpu_m5(self, ativos: list[_TrabalhoM5]) -> bool:
        """Sincroniza `_buf_block_table[:B]` e `_buf_slot_ids[:B]` somente quando a composição de `ativos` muda.

        @param ativos Lista ordenada de trabalhos ativos (`1 <= B <= vagas`).
        @return `True` se houve troca de composição do lote; `False` em no-op O(1).
        @llmdoc Elimina cópias redundantes de tabela de páginas a cada passo de decode estacionário.
        """
        sig = tuple(t.req_id for t in ativos)
        if sig == self._lote_assinatura_ativa:
            return False
        for b, trab in enumerate(ativos):
            assert trab.bt_gpu is not None
            n_pags = int(trab.bt_gpu.numel())
            self._buf_block_table[b, :n_pags].copy_(trab.bt_gpu)
            if n_pags < self._buf_block_table.shape[1]:
                self._buf_block_table[b, n_pags:].fill_(self._pagina_scratch_captura)
            self._buf_slot_ids[b] = trab.vaga
        self._lote_assinatura_ativa = sig
        if len(ativos) == 1:
            self._garantir_tok_to_req_b1_zerado(self._m_max_scratch)
            self._ultima_vaga_bt0 = ativos[0].vaga
        else:
            self._tok_to_req_zerado = False
            self._ultima_vaga_bt0 = -1
        return True

    def _concluir_conferencia_radix_m5(self, trab: _TrabalhoM5, vaga: int, erro: BaseException | None) -> None:
        """Decide o destino do que `trab` gravou no cache de prefixo quando ele termina.

        @param trab Trabalho que está terminando.
        @param vaga Vaga em que ele estava.
        @param erro Exceção que encerrou o trabalho, ou `None`.
        @return None
        @llmdoc Com erro, remove todos os prefixos gravados pelo prompt e pela geração, para o mesmo pedido não falhar
                de novo pelo cache, e libera os ramos reivindicados pela requisição. Sem erro, confirma tanto checkpoints
                pendentes de prefill cancelado quanto checkpoints gravados no decode.
        """
        if not trab.usar_radix:
            return
        finito, trab.prefill_finito = trab.prefill_finito, None
        tem_conf = bool(getattr(trab, "tem_ckpt_em_conferencia", False))
        trab.tem_ckpt_em_conferencia = False
        ramo_pend = getattr(trab, "ramo_pendente_gravacao_t2", None)
        trab.ramo_pendente_gravacao_t2 = None
        invalido = erro is not None or (finito is not None and not bool(finito))
        if invalido:
            ids_desc = (trab.ids_radix + trab.gerados) if trab.gerados else trab.ids_radix
            self._cache_tier2.descartar_prefixos(ids_desc)
            self._purgar_ramos_req_t2(trab.req_id)
            return
        if ramo_pend is not None:
            self._liberar_ramo_se_dono_t2(ramo_pend, trab.req_id)
        if (finito is not None or tem_conf) and vaga >= 0:
            self._cache_tier2.confirmar_conferencia(vaga + 1)

    def _finalizar_trabalho_m5(
        self,
        trab: _TrabalhoM5,
        ativos: list[_TrabalhoM5],
        *,
        erro: BaseException | None = None,
    ) -> None:
        """Encerra um trabalho no escalonador, publicando `resumo` (ou erro) e liberando vaga e páginas HBM3E.

        @param trab Trabalho a finalizar.
        @param ativos Lista mutável de trabalhos ativos.
        @param erro Exceção opcional a propagar ao cliente.
        @return None
        @llmdoc Seguro para chamada única por trabalho; persiste eventual snapshot rolante pendente da última fronteira
                de `64` tokens quando o encerramento ocorre sem erro, e envolve `ev_kv.synchronize()` e a finalização em
                `try/except/finally` para sempre liberar `paginas`, `vaga`, estado da vaga e sinalizar `None`.
        """
        if trab in ativos:
            ativos.remove(trab)

        k_rol_fin = int(getattr(trab, "pos_snap_rolante_dec", 0))
        ult_ck_fin = max(int(getattr(trab, "ultimo_ckpt_pos", 0)), int(getattr(trab, "pos_radix", 0)))
        if (
            erro is None
            and not self._fechado
            and trab.usar_radix
            and not trab.bloqueou_ckpt_decode
            and trab.prefill_finito is None
            and trab.vaga >= 0
            and trab.paginas
            and k_rol_fin > ult_ck_fin
            and (k_rol_fin - ult_ck_fin) >= MIN_AVANCO_CKPT_DECODE_M5
        ):
            try:
                self._commitar_snap_rolante_decode_m5(trab, k_rol_fin, aguardar_kv_gpu=False)
            except Exception as exc_rol:
                self._sincronizar_stream_tier2_seguro()
                print(
                    f"[mistral5] Warning: failed to commit rolling decode checkpoint on finalize for "
                    f"req_id={trab.req_id} (slot={trab.vaga}): {type(exc_rol).__name__}: {exc_rol}",
                    flush=True,
                )
        trab.pos_snap_rolante_dec = 0

        pags_lib = trab.paginas
        trab.paginas = []
        trab.bt_gpu = None
        trab.h_acc_mtp = None
        vaga_lib = trab.vaga
        trab.vaga = -1

        erro_ef: BaseException | None = erro
        sentinela_enviado = bool(trab.concluido)
        try:
            if vaga_lib >= 0:
                ev_kv = self._ev_kv_tier2_por_vaga.pop(vaga_lib, None)
                if ev_kv is not None:
                    # A8/A2: garante que eventual D2H Tier-2 KV tenha concluído antes de devolver páginas ao pool LIFO;
                    # erro HIP aqui é registrado na fila/log sem jamais abortar a limpeza deste ou de outros trabalhos.
                    try:
                        ev_kv.synchronize()
                    except Exception as exc_kv:
                        print(
                            f"[mistral5] Error in ev_kv.synchronize for req_id={trab.req_id} "
                            f"(vaga={vaga_lib}): {type(exc_kv).__name__}: {exc_kv}",
                            flush=True,
                        )
                        if erro_ef is None:
                            erro_ef = exc_kv
            try:
                self._concluir_conferencia_radix_m5(trab, vaga_lib, erro_ef)
            except Exception as exc_conf:
                print(
                    f"[mistral5] Error settling prefix cache entries for req_id={trab.req_id}: "
                    f"{type(exc_conf).__name__}: {exc_conf}",
                    flush=True,
                )
                if erro_ef is None:
                    erro_ef = exc_conf

            if not trab.concluido:
                trab.concluido = True
                try:
                    if erro_ef is not None:
                        trab.fila_saida.put_nowait({
                            "tipo": "erro_interno",
                            "exc": erro_ef,
                            "erro": f"{type(erro_ef).__name__}: {erro_ef}",
                        })
                    elif not trab.cancelado.is_set():
                        t_dec = max(1e-6, time.perf_counter() - (trab.t_dec0 or trab.t_criacao))
                        n_dec_toks = max(1, len(trab.gerados) - 1)
                        texto = self.tokenizador.decode(trab.gerados, skip_special_tokens=False)
                        trab.fila_saida.put_nowait({
                            "tipo": "resumo",
                            "texto": texto,
                            "ids_saida": list(trab.gerados),
                            "tokens_entrada": len(trab.ids_entrada),
                            "tokens_reaproveitados": trab.pos_radix,
                            "tokens_saida": len(trab.gerados),
                            "ttft_ms": trab.t_ttft_ms,
                            "prefill_tok_s": max(1, len(trab.ids_entrada) - trab.pos_radix) / max(1e-6, trab.t_ttft_ms / 1000.0),
                            "decode_tok_s": n_dec_toks / t_dec,
                            "mtp_tokens_por_passo": trab.toks_aceitos_total / max(1, trab.passos_decode),
                            "mtp_aceitacao": (
                                round(
                                    max(0.0, min(1.0, (trab.toks_aceitos_total - trab.passos_decode) / trab.drafts_propostos_total)),
                                    4,
                                )
                                if trab.drafts_propostos_total > 0
                                else 0.0
                            ),
                            "passos_decode": trab.passos_decode,
                            "passos_mtp": trab.passos_mtp,
                            "passos_lookup": trab.passos_lookup,
                            "modo_spec": trab.modo_spec,
                            "latch": {"armado": False},
                        })
                except Exception as exc_pub:
                    print(
                        f"[mistral5] Error publishing final event for req_id={trab.req_id}: "
                        f"{type(exc_pub).__name__}: {exc_pub}",
                        flush=True,
                    )
                    try:
                        trab.fila_saida.put_nowait({
                            "tipo": "erro_interno",
                            "exc": exc_pub,
                            "erro": f"{type(exc_pub).__name__}: {exc_pub}",
                        })
                    except Exception:
                        pass
                try:
                    trab.fila_saida.put_nowait(None)
                    sentinela_enviado = True
                except Exception as exc_none:
                    print(
                        f"[mistral5] Error signaling sentinel for req_id={trab.req_id}: "
                        f"{type(exc_none).__name__}: {exc_none}",
                        flush=True,
                    )
        except Exception as exc_fin:
            print(
                f"[mistral5] Unexpected error in _finalizar_trabalho_m5 for req_id={trab.req_id}: "
                f"{type(exc_fin).__name__}: {exc_fin}",
                flush=True,
            )
            if not trab.concluido:
                trab.concluido = True
                try:
                    trab.fila_saida.put_nowait({
                        "tipo": "erro_interno",
                        "exc": exc_fin,
                        "erro": f"{type(exc_fin).__name__}: {exc_fin}",
                    })
                except Exception:
                    pass
        finally:
            if not sentinela_enviado:
                try:
                    trab.fila_saida.put_nowait(None)
                except Exception:
                    pass
            if vaga_lib >= 0:
                try:
                    self._definir_pos_vaga(vaga_lib, 0)
                except Exception:
                    pass
                self._ev_kv_tier2_por_vaga.pop(vaga_lib, None)
            if pags_lib:
                try:
                    self._liberar_paginas_seq(pags_lib)
                except Exception as exc_pag:
                    print(
                        f"[mistral5] Error freeing KV pages for req_id={trab.req_id}: "
                        f"{type(exc_pag).__name__}: {exc_pag}",
                        flush=True,
                    )
            if vaga_lib >= 0:
                try:
                    self._liberar_vaga(vaga_lib)
                except Exception as exc_vaga:
                    print(
                        f"[mistral5] Error freeing slot {vaga_lib} for req_id={trab.req_id}: "
                        f"{type(exc_vaga).__name__}: {exc_vaga}",
                        flush=True,
                    )
            self._lote_assinatura_ativa = ()
            self._lote_em_mtp = False
            if erro_ef is not None:
                notificar_se_erro_gpu_fatal(self, erro_ef)

    def _publicar_passo_trabalho_m5(
        self,
        trab: _TrabalhoM5,
        emitidos: list[int],
        origem: str,
        *,
        drafts_propostos: int | None = None,
    ) -> bool:
        """Atualiza métricas/estado de host de `trab` e enfileira `{"tipo": "tokens", ...}` sem bloquear a GPU.

        @param trab Trabalho que produziu `emitidos`.
        @param emitidos Tokens aceitos neste passo (`len >= 1`).
        @param origem Origem do passo (`"mtp3"`, `"mtp5"`, `"mtp7"`, `"lookup"`, `"none"`).
        @param drafts_propostos Quantidade real de tokens draft propostos e elegíveis neste passo; quando omitido,
                                infere pelo sufixo de `origem` (`mtpN` -> `N`, `lookup` -> `7`).
        @return `True` se o trabalho terminou (EOS, `max_tokens`, contexto ou cancelado), `False` se continua.
        @llmdoc Executado em paralelo enquanto a GPU já executa o próximo passo no esquema duplo-buffer.
        """
        n_acc = len(emitidos)
        trab.gerados.extend(emitidos)
        trab.vistos.update(emitidos)
        if trab.indice_lookup is not None:
            trab.indice_lookup.anexar(emitidos)
        trab.pos_cur += n_acc
        self._definir_pos_vaga(trab.vaga, trab.pos_cur)
        trab.passos_decode += 1
        trab.toks_aceitos_total += n_acc
        if origem.startswith("mtp"):
            trab.passos_mtp += 1
            suf_mtp = origem[3:]
            n_prop = int(drafts_propostos) if drafts_propostos is not None else (int(suf_mtp) if suf_mtp.isdigit() else 3)
            trab.drafts_propostos_total += max(0, n_prop)
            if trab.mtp_adaptativo:
                trab.al_janela.append(n_acc)
                trab.prof_mtp_atual = _atualizar_prof_mtp_adaptativa(
                    trab.prof_mtp_atual, trab.prof_mtp_max, trab.al_janela
                )
            if trab.lookup_cooldown > 0:
                trab.lookup_cooldown -= 1
        elif origem == "lookup":
            trab.passos_lookup += 1
            n_prop = int(drafts_propostos) if drafts_propostos is not None else 7
            trab.drafts_propostos_total += max(0, n_prop)
            if n_acc <= 2:
                trab.lookup_falhas_consec += 1
                trab.lookup_cooldown = min(64, 4 << min(4, trab.lookup_falhas_consec - 1))
            elif n_acc >= 4:
                trab.lookup_falhas_consec = 0
                trab.lookup_cooldown = 0
        elif trab.lookup_cooldown > 0:
            trab.lookup_cooldown -= 1

        t_dec_parcial = max(1e-6, time.perf_counter() - trab.t_dec0)
        taxa_aceit_mtp = (
            round(
                max(0.0, min(1.0, (trab.toks_aceitos_total - trab.passos_decode) / trab.drafts_propostos_total)),
                4,
            )
            if trab.drafts_propostos_total > 0
            else 0.0
        )
        if not trab.cancelado.is_set():
            trab.fila_saida.put_nowait({
                "tipo": "tokens",
                "ids": list(emitidos),
                "tokens_reaproveitados": trab.pos_radix,
                "ttft_ms": trab.t_ttft_ms,
                "tokens_saida": len(trab.gerados),
                "decode_tok_s": max(1, len(trab.gerados) - 1) / t_dec_parcial,
                "mtp_tokens_por_passo": trab.toks_aceitos_total / max(1, trab.passos_decode),
                "mtp_aceitacao": taxa_aceit_mtp,
            })

        cap_pags = len(trab.paginas) * self.tam_pagina
        terminou = (
            trab.cancelado.is_set()
            or len(trab.gerados) >= trab.max_tokens
            or trab.pos_cur >= min(self.contexto_maximo, cap_pags)
            or (trab.parar_em_eos and bool(emitidos) and emitidos[-1] == self.tokenizador.eos_token_id)
        )
        return terminou

    def _ids_controle_ckpt_decode_m5(self) -> tuple[int, frozenset[int]]:
        """Retorna os IDs de token `[/THINK]` e de início/campos de chamada de ferramenta que delimitam checkpoints de decode.

        @return Tupla `(id_fim_pensar, ids_bloqueio_ferramenta)`.
        @llmdoc Memoizado por instância de tokenizador; no protocolo Tekken v15, `[CALL_ID]` é omitido do histórico e
                `[ARGS]` tem o JSON reformatado no turno seguinte, portanto checkpoints de decode param antes de `[TOOL_CALLS]`.
        """
        tok = getattr(self, "tokenizador", None)
        cache_cur = getattr(self, "_cache_ids_ckpt_decode", None)
        if cache_cur is not None and cache_cur[0] is tok:
            return cache_cur[1], cache_cur[2]
        esp = getattr(tok, "_especial_por_str", None) or {}
        id_fim_think = int(esp.get("[/THINK]", ID_FIM_PENSAR_TEKKEN))
        ids_bloq = frozenset((
            int(esp.get("[TOOL_CALLS]", ID_CHAMADA_FERR_TEKKEN)),
            int(esp.get("[CALL_ID]", ID_CALL_ID_TEKKEN)),
            int(esp.get("[ARGS]", ID_ARGS_TEKKEN)),
        ))
        self._cache_ids_ckpt_decode = (tok, id_fim_think, ids_bloq)
        return id_fim_think, ids_bloq

    def _sincronizar_stream_tier2_seguro(self) -> None:
        """Drena de forma tolerante a falhas a stream DMA dedicada do `_cache_tier2` após erro em checkpoint auxiliar.

        @return None
        @llmdoc Evita que uma cópia D2H abortada deixe transferências pendentes sobre páginas ou buffers de staging.
        """
        cache_t2 = getattr(self, "_cache_tier2", None)
        stream_t2 = getattr(cache_t2, "_stream_copia", None) if cache_t2 is not None else None
        if stream_t2 is not None:
            try:
                stream_t2.synchronize()
            except Exception:
                pass

    def _obter_buf_snap_rolante_dec(self, vaga: int) -> dict[str, Any]:
        """Obtém ou aloca sob demanda o buffer em RAM host do snapshot rolante de fronteira de página (`64` tokens) da `vaga`.

        @param vaga Índice da vaga (`0..vagas-1`).
        @return Dicionário `{"S": Tensor, "conv": Tensor, "h": Tensor, "ev": Event | None}` em RAM host.
        @llmdoc Ocupa `0 B` de HBM3E adicional (`~56,5 MiB` por vaga em RAM host, fixada quando `device.type == "cuda"`),
                permitindo persistir a última fronteira exata de `64` tokens ao encerrar ou atingir `[TOOL_CALLS]` mesmo
                quando o passo final não cruza múltiplo de `64`.
        """
        mapa = getattr(self, "_snap_rolante_dec_cpu", None)
        if mapa is None:
            mapa = {}
            self._snap_rolante_dec_cpu = mapa
        buf = mapa.get(vaga)
        if buf is None:
            usar_pin = self.device.type == "cuda"
            buf_h_ref = getattr(self, "_buf_h_final", None)
            dim_h = int(buf_h_ref.shape[1]) if buf_h_ref is not None else DIM_OCULTA_M5
            buf = {
                "S": torch.empty(
                    (self.num_gdp, GDP_CABECAS_M5, GDP_DIM_V_M5, GDP_DIM_K_M5),
                    dtype=torch.float32,
                    pin_memory=usar_pin,
                ),
                "conv": torch.empty(
                    (self.num_gdp, GDP_CONV_DIM_M5, 3),
                    dtype=torch.bfloat16,
                    pin_memory=usar_pin,
                ),
                "h": torch.empty((1, dim_h), dtype=torch.bfloat16, pin_memory=usar_pin),
                "ev": None,
            }
            mapa[vaga] = buf
        return buf

    def _avaliar_ckpt_decode_passo_m5(
        self,
        trab: _TrabalhoM5,
        pos_prev: int,
        emitidos: list[int],
        *,
        terminou: bool,
    ) -> tuple[str, int]:
        """Classifica sem efeitos colaterais a ação de checkpoint de decode do passo `(pos_prev -> pos_prev + len(emitidos))`.

        @param trab Trabalho que executou o passo.
        @param pos_prev Posição da sequência antes deste passo (`len(ids_entrada) + len(gerados_anteriores) - 1`).
        @param emitidos Tokens aceitos neste passo (`1..T_exec`).
        @param terminou `True` quando este passo encerra a geração de `trab`.
        @return Tupla `(acao, k_alvo)` com `acao` em `{"nenhuma", "salvar_direto", "capturar_rolante", "commitar_rolante"}`.
        @llmdoc `salvar_direto` dispara nos marcos periódicos de `1.024`/`2.048` tokens, na primeira fronteira de `64`
                tokens estritamente posterior a `[/THINK]` (`K > p_think`, garantindo que `[/THINK]` esteja contido em
                `ids[:K]`), ou quando `terminou`/`[TOOL_CALLS]` coincide com o cruzamento de `K`. Nos demais cruzamentos de
                múltiplos de `64` com avanço `>= 256`, retorna `capturar_rolante` (sem quebrar o overlap Host-GPU); e quando
                `terminou`/`[TOOL_CALLS]` ocorre entre fronteiras de `64`, retorna `commitar_rolante` com a última fronteira
                capturada.
        """
        if (
            not trab.usar_radix
            or trab.bloqueou_ckpt_decode
            or (getattr(self, "_mtp", None) is not None and not trab.usar_mtp)
            or getattr(self, "_cache_tier2", None) is None
            or not trab.paginas
            or not emitidos
        ):
            return "nenhuma", 0
        n_in = len(trab.ids_entrada)
        idx_anc = pos_prev - n_in
        if idx_anc < 0 or idx_anc >= len(trab.gerados):
            return "nenhuma", 0
        ancora = trab.gerados[idx_anc]
        id_fim_think, ids_bloq = self._ids_controle_ckpt_decode_m5()
        p_think = int(trab.pos_fim_pensar_dec)
        bateu_bloqueio = False
        pos_lim = pos_prev + len(emitidos)
        for off, tid in enumerate((ancora, *emitidos)):
            p_tok = pos_prev + off
            if tid in ids_bloq:
                pos_lim = min(pos_lim, p_tok)
                bateu_bloqueio = True
                break
            if tid == id_fim_think and p_think < 0:
                p_think = p_tok
        pos_lim = min(pos_lim, len(trab.paginas) * self.tam_pagina)
        ult_ck = max(trab.ultimo_ckpt_pos, trab.pos_radix)

        if pos_lim > pos_prev:
            ger_ate_lim = max(0, pos_lim - n_in)
            passo_per = (
                PASSO_CKPT_DECODE_CURTO_M5
                if ger_ate_lim <= LIMIAR_CKPT_DECODE_LONGO_M5
                else PASSO_CKPT_DECODE_LONGO_M5
            )
            k_per = (pos_lim // passo_per) * passo_per
            if pos_prev < k_per <= pos_lim and k_per > ult_ck:
                return "salvar_direto", k_per

            k_pag = (pos_lim // self.tam_pagina) * self.tam_pagina
            dispara_pos_pensar = (
                p_think >= 0
                and not trab.salvou_pos_pensar_dec
                and k_pag > p_think
            )
            if pos_prev < k_pag <= pos_lim and (k_pag - ult_ck) >= MIN_AVANCO_CKPT_DECODE_M5:
                if terminou or bateu_bloqueio or dispara_pos_pensar:
                    return "salvar_direto", k_pag
                return "capturar_rolante", k_pag

        if terminou or bateu_bloqueio:
            k_rol = int(trab.pos_snap_rolante_dec)
            if k_rol > ult_ck and (k_rol - ult_ck) >= MIN_AVANCO_CKPT_DECODE_M5:
                return "commitar_rolante", k_rol
        return "nenhuma", 0

    def _alvo_ckpt_decode_passo_m5(
        self,
        trab: _TrabalhoM5,
        pos_prev: int,
        emitidos: list[int],
        *,
        terminou: bool,
    ) -> int:
        """Retorna a fronteira `K` a persistir em Tier-2 neste passo, ou `0` quando não há gravação imediata em Tier-2.

        @param trab Trabalho que executou o passo.
        @param pos_prev Posição da sequência antes deste passo.
        @param emitidos Tokens aceitos neste passo (`1..T_exec`).
        @param terminou `True` quando este passo encerra a geração de `trab`.
        @return Posição `K` múltipla de `64` para persistência imediata (`salvar_direto` ou `commitar_rolante`), ou `0`.
        @llmdoc Wrapper sem efeitos colaterais sobre `_avaliar_ckpt_decode_passo_m5`.
        """
        acao, k_alvo = self._avaliar_ckpt_decode_passo_m5(trab, pos_prev, emitidos, terminou=terminou)
        return k_alvo if acao in ("salvar_direto", "commitar_rolante") else 0

    def _atualizar_marcos_ckpt_decode_m5(
        self,
        trab: _TrabalhoM5,
        pos_prev: int,
        emitidos: list[int],
        *,
        salvou_k: int = 0,
    ) -> None:
        """Atualiza `pos_fim_pensar_dec`, `salvou_pos_pensar_dec` e `bloqueou_ckpt_decode` após um passo de decode.

        @param trab Trabalho atualizado por `_publicar_passo_trabalho_m5`.
        @param pos_prev Posição anterior ao passo.
        @param emitidos Tokens aceitos neste passo.
        @param salvou_k Posição `K > 0` efetivamente persistida em Tier-2 neste passo, ou `0` caso contrário.
        @return None
        @llmdoc Só marca `salvou_pos_pensar_dec = True` quando um checkpoint com `salvou_k > pos_fim_pensar_dec` (contendo
                de fato o token `[/THINK]`) foi gravado em Tier-2.
        """
        if not trab.usar_radix or trab.bloqueou_ckpt_decode or not emitidos:
            return
        idx_anc = pos_prev - len(trab.ids_entrada)
        if idx_anc < 0 or idx_anc >= len(trab.gerados):
            return
        ancora = trab.gerados[idx_anc]
        id_fim_think, ids_bloq = self._ids_controle_ckpt_decode_m5()
        for off, tid in enumerate((ancora, *emitidos)):
            p_tok = pos_prev + off
            if tid in ids_bloq:
                trab.bloqueou_ckpt_decode = True
                break
            if tid == id_fim_think and trab.pos_fim_pensar_dec < 0:
                trab.pos_fim_pensar_dec = p_tok
        if (
            trab.pos_fim_pensar_dec >= 0
            and salvou_k > trab.pos_fim_pensar_dec
            and not trab.salvou_pos_pensar_dec
        ):
            trab.salvou_pos_pensar_dec = True

    def _capturar_snap_rolante_decode_m5(
        self,
        trab: _TrabalhoM5,
        *,
        pos_prev: int,
        k_pag: int,
        b_lote: int,
        T_exec: int,
        modo_spec_gdp: bool,
    ) -> None:
        """Captura assincronamente em RAM host `(gdp_S(k_pag), gdp_conv(k_pag), h[k_pag - 1])` ao cruzar `k_pag`.

        @param trab Trabalho dono da vaga.
        @param pos_prev Posição da sequência antes deste passo.
        @param k_pag Fronteira múltipla de `64` cruzada neste passo (`pos_prev < k_pag <= pos_prev + T_exec`).
        @param b_lote Índice da vaga no lote GPU executado (`0..B-1`).
        @param T_exec Largura temporal executada no passo GPU (`1..8`).
        @param modo_spec_gdp `True` quando o passo usou `_buf_gdp_S_snap` e `_buf_gdp_conv_ring`.
        @return None
        @llmdoc Isolada por vaga com `try/except`: não interrompe o overlap Host-GPU nem reseta `_lote_em_mtp`, copiando
                apenas estados recorrentes + `h` para RAM host enquanto as páginas KV `[0 .. k_pag // 64)` seguem intactas
                em HBM3E até o término da requisição.
        """
        try:
            na_k = k_pag - pos_prev
            if na_k < 1 or na_k > T_exec or trab.vaga < 0:
                return
            if modo_spec_gdp:
                idx_h = b_lote * T_exec + (na_k - 1)
                h_k = self._buf_h_final[idx_h : idx_h + 1]
                src_s = [self._buf_gdp_S_snap[gi][idx_h] for gi in range(self.num_gdp)]
                tam_anel_b = GDP_CONV_DIM_M5 * (3 + T_exec)
                src_c = [
                    self._buf_gdp_conv_ring[gi][b_lote * tam_anel_b : (b_lote + 1) * tam_anel_b]
                    .view(GDP_CONV_DIM_M5, 3 + T_exec)[:, na_k : na_k + 3]
                    for gi in range(self.num_gdp)
                ]
            else:
                h_k = self._buf_h_final[b_lote : b_lote + 1]
                src_s = [self.gdp_S[gi][trab.vaga] for gi in range(self.num_gdp)]
                src_c = [self.gdp_conv[gi][trab.vaga] for gi in range(self.num_gdp)]

            buf_rol = self._obter_buf_snap_rolante_dec(trab.vaga)
            usar_anel = self.device.type == "cuda" and getattr(self, "_buf_tier2_snap_S", None) is not None
            if usar_anel:
                slot_anel = self._reservar_slot_snap_tier2()
                for gi in range(self.num_gdp):
                    self._buf_tier2_snap_S[slot_anel, gi].copy_(src_s[gi])
                    self._buf_tier2_snap_conv[slot_anel, gi].copy_(src_c[gi])
                if trab.usar_mtp:
                    self._buf_tier2_snap_h[slot_anel].copy_(h_k)
                stream_copia = self._cache_tier2._obter_stream_copia()
                stream_cur = torch.cuda.current_stream(self.device)
                stream_copia.wait_stream(stream_cur)
                with torch.cuda.stream(stream_copia):
                    buf_rol["S"].copy_(self._buf_tier2_snap_S[slot_anel], non_blocking=True)
                    buf_rol["conv"].copy_(self._buf_tier2_snap_conv[slot_anel], non_blocking=True)
                    if trab.usar_mtp:
                        buf_rol["h"].copy_(self._buf_tier2_snap_h[slot_anel], non_blocking=True)
                    ev_rol = torch.cuda.Event()
                    ev_rol.record(stream_copia)
                self._ev_tier2_snap_d2h[slot_anel] = ev_rol
                buf_rol["ev"] = ev_rol
            else:
                ev_ant = buf_rol.get("ev")
                if ev_ant is not None:
                    ev_ant.synchronize()
                    buf_rol["ev"] = None
                for gi in range(self.num_gdp):
                    buf_rol["S"][gi].copy_(src_s[gi])
                    buf_rol["conv"][gi].copy_(src_c[gi])
                if trab.usar_mtp:
                    buf_rol["h"].copy_(h_k)
            trab.pos_snap_rolante_dec = int(k_pag)
        except Exception as exc:
            self._sincronizar_stream_tier2_seguro()
            trab.pos_snap_rolante_dec = 0
            trab.bloqueou_ckpt_decode = True
            print(
                f"[mistral5] Warning: failed to stage rolling decode snapshot for req_id={trab.req_id} "
                f"(slot={trab.vaga}): {type(exc).__name__}: {exc}",
                flush=True,
            )

    def _commitar_snap_rolante_decode_m5(
        self,
        trab: _TrabalhoM5,
        k_rol: int,
        *,
        aguardar_kv_gpu: bool,
    ) -> tuple[bool, bool]:
        """Persiste em Tier-2 RAM o snapshot rolante `k_rol` previamente capturado para `trab`.

        @param trab Trabalho dono da vaga.
        @param k_rol Fronteira múltipla de `64` armazenada em `_snap_rolante_dec_cpu[trab.vaga]`.
        @param aguardar_kv_gpu Se `True`, sincroniza a stream HIP corrente com o evento DMA KV após enfileirar D2H.
        @return Tupla `(fez_flush_mtp, salvou_ckpt)`.
        @llmdoc Garante que eventuais slots MTP `< k_rol - 1` ainda retidos em `toks_acc_mtp` sejam descarregados antes
                do D2H KV, sincroniza `buf_rol["ev"]` e grava `(ids_radix + gerados)[:k_rol]` sem aliasing de buffers.
        """
        n_in = len(trab.ids_entrada)
        n_ger_pref = k_rol - n_in
        nb = k_rol // self.tam_pagina
        buf_rol = getattr(self, "_snap_rolante_dec_cpu", {}).get(trab.vaga)
        if (
            buf_rol is None
            or nb <= 0
            or k_rol != nb * self.tam_pagina
            or nb > len(trab.paginas)
            or n_ger_pref <= 0
            or n_ger_pref > len(trab.gerados)
        ):
            trab.pos_snap_rolante_dec = 0
            return False, False

        fez_flush_mtp = False
        if trab.usar_mtp:
            n_flush = max(0, (k_rol - 1) - trab.pos_mtp_ini)
            if n_flush > 0:
                if trab.h_acc_mtp is None or len(trab.toks_acc_mtp) < n_flush:
                    trab.pos_snap_rolante_dec = 0
                    return False, False
                self._prefill_mtp_chunk(
                    trab.toks_acc_mtp[:n_flush],
                    trab.h_acc_mtp[:n_flush],
                    trab.paginas,
                    trab.pos_mtp_ini,
                )
                trab.toks_acc_mtp = trab.toks_acc_mtp[n_flush:]
                trab.h_acc_mtp = trab.h_acc_mtp[n_flush:].clone()
                trab.pos_mtp_ini += n_flush
                fez_flush_mtp = True

        ev_rol = buf_rol.get("ev")
        if ev_rol is not None:
            ev_rol.synchronize()
            buf_rol["ev"] = None

        usar_anel = getattr(self, "_buf_tier2_snap_S", None) is not None
        if usar_anel:
            snap_s = [buf_rol["S"][gi] for gi in range(self.num_gdp)]
            snap_c = [buf_rol["conv"][gi] for gi in range(self.num_gdp)]
            h_rol = buf_rol["h"] if trab.usar_mtp else None
        else:
            snap_s = [buf_rol["S"][gi].clone() for gi in range(self.num_gdp)]
            snap_c = [buf_rol["conv"][gi].clone() for gi in range(self.num_gdp)]
            h_rol = buf_rol["h"].clone() if trab.usar_mtp else None

        ids_pref = trab.ids_radix + trab.gerados[:n_ger_pref]
        self._salvar_prefixo_radix(
            ids_pref,
            trab.vaga,
            trab.paginas,
            tem_mtp=trab.usar_mtp,
            h_last=h_rol,
            snap_gdp_override=(snap_s, snap_c),
            pos_prefill_puro_max=trab.pos_puro_radix,
            trab=trab,
            aguardar_kv_gpu=aguardar_kv_gpu,
        )
        trab.pos_snap_rolante_dec = 0
        return fez_flush_mtp, True

    def _talvez_salvar_ckpt_decode_passo_m5(
        self,
        trab: _TrabalhoM5,
        *,
        pos_prev: int,
        emitidos: list[int],
        terminou: bool,
        b_lote: int,
        T_exec: int,
        modo_spec_gdp: bool,
    ) -> bool:
        """Executa de forma isolada por vaga a persistência ou captura rolante de checkpoint `0-ULP` após um passo de decode.

        @param trab Trabalho já atualizado por `_publicar_passo_trabalho_m5`.
        @param pos_prev Posição da sequência antes deste passo.
        @param emitidos Tokens aceitos neste passo (`len >= 1`).
        @param terminou `True` quando `trab` encerrou a geração neste passo.
        @param b_lote Índice da vaga dentro do lote GPU executado (`0..B-1`).
        @param T_exec Largura temporal executada no passo GPU (`1..8`).
        @param modo_spec_gdp `True` quando o passo rodou em modo especulativo com `_buf_gdp_S_snap` e `_buf_gdp_conv_ring`.
        @return `True` se houve gravação/flush de MTP neste passo; `False` em no-op ou apenas captura rolante.
        @llmdoc Qualquer falha no cache auxiliar é capturada localmente por vaga com log de aviso e desativação de novos
                checkpoints naquela requisição, sem jamais abortar respostas nem descartar prefixos compartilhados do lote.
        """
        fez_flush_mtp = False
        try:
            acao_ck, k_alvo = self._avaliar_ckpt_decode_passo_m5(trab, pos_prev, emitidos, terminou=terminou)
            if acao_ck == "nenhuma" or k_alvo <= 0:
                self._atualizar_marcos_ckpt_decode_m5(trab, pos_prev, emitidos, salvou_k=0)
                return False

            if acao_ck == "capturar_rolante":
                self._capturar_snap_rolante_decode_m5(
                    trab,
                    pos_prev=pos_prev,
                    k_pag=k_alvo,
                    b_lote=b_lote,
                    T_exec=T_exec,
                    modo_spec_gdp=modo_spec_gdp,
                )
                self._atualizar_marcos_ckpt_decode_m5(trab, pos_prev, emitidos, salvou_k=0)
                return False

            if acao_ck == "commitar_rolante":
                fez_flush_mtp, salvou_rol = self._commitar_snap_rolante_decode_m5(
                    trab,
                    k_alvo,
                    aguardar_kv_gpu=not terminou,
                )
                self._atualizar_marcos_ckpt_decode_m5(
                    trab,
                    pos_prev,
                    emitidos,
                    salvou_k=k_alvo if salvou_rol else 0,
                )
                return fez_flush_mtp or salvou_rol

            na_k = k_alvo - pos_prev
            n_in = len(trab.ids_entrada)
            n_ger_pref = k_alvo - n_in
            if na_k < 1 or na_k > len(emitidos) or na_k > T_exec or n_ger_pref <= 0 or n_ger_pref > len(trab.gerados):
                self._atualizar_marcos_ckpt_decode_m5(trab, pos_prev, emitidos, salvou_k=0)
                return False

            if trab.usar_mtp and trab.toks_acc_mtp and trab.h_acc_mtp is not None:
                n_flush = max(0, (k_alvo - 1) - trab.pos_mtp_ini)
                if n_flush > 0:
                    n_flush_ef = min(n_flush, len(trab.toks_acc_mtp))
                    self._prefill_mtp_chunk(
                        trab.toks_acc_mtp[:n_flush_ef],
                        trab.h_acc_mtp[:n_flush_ef],
                        trab.paginas,
                        trab.pos_mtp_ini,
                    )
                    trab.toks_acc_mtp = trab.toks_acc_mtp[n_flush_ef:]
                    trab.h_acc_mtp = trab.h_acc_mtp[n_flush_ef:].clone()
                    trab.pos_mtp_ini += n_flush_ef
                    fez_flush_mtp = True

            if modo_spec_gdp:
                idx_h = b_lote * T_exec + (na_k - 1)
                h_k = self._buf_h_final[idx_h : idx_h + 1]
                snap_s = [self._buf_gdp_S_snap[gi][idx_h] for gi in range(self.num_gdp)]
                tam_anel_b = GDP_CONV_DIM_M5 * (3 + T_exec)
                snap_conv = [
                    self._buf_gdp_conv_ring[gi][b_lote * tam_anel_b : (b_lote + 1) * tam_anel_b]
                    .view(GDP_CONV_DIM_M5, 3 + T_exec)[:, na_k : na_k + 3]
                    for gi in range(self.num_gdp)
                ]
                snap_gdp: tuple[list[torch.Tensor], list[torch.Tensor]] | None = (snap_s, snap_conv)
            else:
                h_k = self._buf_h_final[b_lote : b_lote + 1]
                snap_gdp = None

            ids_pref = trab.ids_radix + trab.gerados[:n_ger_pref]
            self._salvar_prefixo_radix(
                ids_pref,
                trab.vaga,
                trab.paginas,
                tem_mtp=trab.usar_mtp,
                h_last=h_k,
                snap_gdp_override=snap_gdp,
                pos_prefill_puro_max=trab.pos_puro_radix,
                trab=trab,
                aguardar_kv_gpu=not terminou,
            )
            trab.pos_snap_rolante_dec = 0
            self._atualizar_marcos_ckpt_decode_m5(trab, pos_prev, emitidos, salvou_k=k_alvo)
            return True
        except Exception as exc:
            self._sincronizar_stream_tier2_seguro()
            trab.pos_snap_rolante_dec = 0
            trab.bloqueou_ckpt_decode = True
            self._atualizar_marcos_ckpt_decode_m5(trab, pos_prev, emitidos, salvou_k=0)
            print(
                f"[mistral5] Warning: failed to save decode checkpoint for req_id={trab.req_id} "
                f"(slot={trab.vaga}): {type(exc).__name__}: {exc}",
                flush=True,
            )
            return fez_flush_mtp

    def _drenar_voo_m5(
        self,
        ativos: list[_TrabalhoM5],
        *,
        capturar_mtp_saida: bool = True,
    ) -> list[_TrabalhoM5]:
        """Sincroniza e conclui o passo GPU em voo (`self._voo_m5`), publicando tokens e reparando `err==2` se ocorrer.

        @param ativos Lista de trabalhos ativos.
        @param capturar_mtp_saida Se `True`, salva `h_acc_mtp`/`toks_acc_mtp` dos sobreviventes para transição de modo.
        @return Lista de trabalhos que atingiram condição de término neste passo.
        @llmdoc Deve ser chamada antes de qualquer prefill, mudança de lote ou desligamento do escalonador. No lote,
                a vaga com falha numérica é encerrada com erro e as outras publicam o passo normalmente.
        """
        voo = self._voo_m5
        if voo is None:
            return []
        self._voo_m5 = None
        voo.evento.synchronize()

        pp = voo.pp_idx
        trabs = voo.trabalhos
        B = len(trabs)
        T_exec = voo.T_exec
        M = B * T_exec
        poda_h = self._np_poda_host_pp[pp]
        na_h = self._np_spec_na_host_pp[pp]
        emit_h = self._np_spec_emit_host_pp[pp]
        err_ch_h = self._np_mtp_chain_err_host_pp[pp]
        finalizados: list[_TrabalhoM5] = []

        if voo.modo == "b1_mtp_chain":
            trab = trabs[0]
            err_chain = int(err_ch_h[0])
            if err_chain not in (0, 2):
                raise RuntimeError(f"poda2 fault in MTP chain: err={err_chain}")
            errs = poda_h[1, :T_exec].tolist()
            if any(e not in (0, 2) for e in errs):
                raise RuntimeError(f"poda2 fault in spec block: {errs}")
            lim_p = voo.lim_passos[0]
            pos_prev = trab.pos_cur
            n_acc_gpu = int(na_h[0])
            t_ovf = next((t for t, e in enumerate(errs) if e == 2), T_exec)
            if t_ovf < n_acc_gpu and t_ovf < lim_p:
                bloco_gpu = [int(x) for x in self._buf_tok_in[:T_exec].tolist()]
                toks_gpu = [int(poda_h[0, i]) for i in range(T_exec)]
                emitidos = self._refazer_bloco_transbordado(
                    trab, 0, toks_gpu, errs, bloco_gpu, lim_p, prefixo_aceito=t_ovf,
                )
                n_acc = len(emitidos)
                self._buf_spec_n_aceitos[0] = n_acc
                self._commit_gdp_spec_all(1, T_exec)
            else:
                n_acc = min(n_acc_gpu, T_exec, t_ovf, lim_p)
                emitidos = emit_h[:n_acc].tolist()
                if n_acc < n_acc_gpu:
                    self._buf_spec_n_aceitos[0] = n_acc
                    self._commit_gdp_spec_all(1, T_exec)
            if trab.parar_em_eos and self.tokenizador.eos_token_id in emitidos:
                idx_eos = emitidos.index(self.tokenizador.eos_token_id)
                emitidos = emitidos[: idx_eos + 1]
                n_acc = len(emitidos)
            if trab.usar_mtp and capturar_mtp_saida:
                trab.toks_acc_mtp = list(emitidos)
                trab.h_acc_mtp = self._buf_h_final[:n_acc].clone()
                trab.pos_mtp_ini = pos_prev
            terminou_b0 = self._publicar_passo_trabalho_m5(trab, emitidos, voo.origens[0])
            if capturar_mtp_saida and not self._fechado:
                self._talvez_salvar_ckpt_decode_passo_m5(
                    trab,
                    pos_prev=pos_prev,
                    emitidos=emitidos,
                    terminou=terminou_b0,
                    b_lote=0,
                    T_exec=T_exec,
                    modo_spec_gdp=True,
                )
            if terminou_b0:
                finalizados.append(trab)
            return finalizados

        if voo.modo == "batch_mtp":
            falhas: dict[int, RuntimeError] = {}
            errs_trunk = poda_h[1, :M].tolist()
            vagas_reparo: list[tuple[int, int]] = []
            for b in range(B):
                ec = int(err_ch_h[b])
                base_b = b * T_exec
                errs_b = errs_trunk[base_b : base_b + T_exec]
                if ec not in (0, 2) or any(e not in (0, 2) for e in errs_b):
                    falhas[b] = RuntimeError(f"poda2 fault in batch MTP slot={b}: chain={ec} trunk={errs_b}")
                    continue
                t_ovf = next((t for t, e in enumerate(errs_b) if e == 2), T_exec)
                if t_ovf < int(na_h[b]):
                    vagas_reparo.append((b, t_ovf))
            if vagas_reparo:
                bloco_gpu = [int(x) for x in self._buf_tok_in[:M].tolist()]
                na_fix_gpu = False
                for b, t_ovf in vagas_reparo:
                    base_b = b * T_exec
                    try:
                        em_b_fix = self._refazer_bloco_transbordado(
                            trabs[b],
                            base_b,
                            [int(poda_h[0, base_b + t]) for t in range(T_exec)],
                            errs_trunk[base_b : base_b + T_exec],
                            bloco_gpu[base_b : base_b + T_exec],
                            voo.lim_passos[b],
                            prefixo_aceito=t_ovf,
                        )
                    except RuntimeError as exc_b:
                        falhas[b] = exc_b
                        continue
                    na_h[b] = len(em_b_fix)
                    for t, tv in enumerate(em_b_fix):
                        emit_h[base_b + t] = tv
                    self._buf_spec_n_aceitos[b] = len(em_b_fix)
                    self._buf_spec_emit[base_b : base_b + len(em_b_fix)].copy_(
                        torch.tensor(em_b_fix, dtype=torch.int32, device=self.device)
                    )
                    na_fix_gpu = True
                if na_fix_gpu:
                    self._commit_gdp_spec_all(B, T_exec)

            aceitos_passo: list[int] = []
            for b, trab in enumerate(trabs):
                pos_prev = trab.pos_cur
                if b in falhas:
                    self._buf_pos_base_host[b] = pos_prev
                    continue
                na_gpu = int(na_h[b])
                na_eff = min(na_gpu, T_exec, voo.lim_passos[b])
                em_b = emit_h[b * T_exec : b * T_exec + na_eff].tolist()
                if trab.parar_em_eos and self.tokenizador.eos_token_id in em_b:
                    idx_eos = em_b.index(self.tokenizador.eos_token_id)
                    em_b = em_b[: idx_eos + 1]
                    na_eff = len(em_b)
                aceitos_passo.append(na_eff)
                if trab.usar_mtp and capturar_mtp_saida:
                    trab.toks_acc_mtp = list(em_b)
                    trab.h_acc_mtp = self._buf_h_final[b * T_exec : b * T_exec + na_eff].clone()
                    trab.pos_mtp_ini = pos_prev
                self._buf_pos_base_host[b] = pos_prev
                terminou_b = self._publicar_passo_trabalho_m5(trab, em_b, voo.origens[b])
                if capturar_mtp_saida and not self._fechado:
                    self._talvez_salvar_ckpt_decode_passo_m5(
                        trab,
                        pos_prev=pos_prev,
                        emitidos=em_b,
                        terminou=terminou_b,
                        b_lote=b,
                        T_exec=T_exec,
                        modo_spec_gdp=True,
                    )
                if terminou_b:
                    finalizados.append(trab)
            self._atualizar_politica_t_lote_b5(len(aceitos_passo), T_exec, aceitos_passo)
            self._buf_pos_base[:B].copy_(self._buf_pos_base_host[:B], non_blocking=True)
            if capturar_mtp_saida:
                self._lote_em_mtp = False
            for b, exc_b in falhas.items():
                self._finalizar_trabalho_m5(trabs[b], ativos, erro=exc_b)
            return finalizados

        # Modos `b1_t1` e `batch_t1` (greedy PODA2 ou PODA2 estocástico `T > 0 / min_p` em voo)
        for b, trab in enumerate(trabs):
            pos_prev = trab.pos_cur
            err = int(poda_h[1, b])
            try:
                if err == 0:
                    nxt = int(poda_h[0, b])
                elif err == 2:
                    nxt = self._amostrar_de_hidden(
                        self._buf_h_final[b : b + 1],
                        temperatura=trab.temperatura,
                        top_p=trab.top_p,
                        top_k=trab.top_k,
                        min_p=trab.min_p,
                        presence_penalty=trab.presence_penalty,
                        vistos=trab.vistos,
                    )
                else:
                    raise RuntimeError(f"poda2 fault slot={b} err={err}")
            except RuntimeError as exc_b:
                self._finalizar_trabalho_m5(trab, ativos, erro=exc_b)
                continue
            if trab.usar_mtp:
                if trab.toks_acc_mtp and trab.h_acc_mtp is not None:
                    self._prefill_mtp_chunk(trab.toks_acc_mtp, trab.h_acc_mtp, trab.paginas, trab.pos_mtp_ini)
                trab.toks_acc_mtp = [nxt]
                trab.h_acc_mtp = self._buf_h_final[b : b + 1].clone()
                trab.pos_mtp_ini = pos_prev
            terminou_t1 = self._publicar_passo_trabalho_m5(trab, [nxt], "none")
            if capturar_mtp_saida and not self._fechado:
                self._talvez_salvar_ckpt_decode_passo_m5(
                    trab,
                    pos_prev=pos_prev,
                    emitidos=[nxt],
                    terminou=terminou_t1,
                    b_lote=b,
                    T_exec=1,
                    modo_spec_gdp=False,
                )
            if terminou_t1:
                finalizados.append(trab)
        return finalizados

    def _lancar_b1_mtp_chain_async_m5(
        self,
        trab: _TrabalhoM5,
        prof_eff: int,
        cap_chain: int,
        lim_passo: int,
        *,
        toks_acc: list[int],
        h_acc_src: torch.Tensor,
        pos_mtp_ini: int,
        ancora_tok: int,
        pos_cur_step: int,
    ) -> None:
        """Dispara `mtp_chain(prof_eff)` + `trunk_decode(T=prof_eff+1)` + D2H `non_blocking=True` no buffer ping-pong!

        @param trab Trabalho `B=1` ativo.
        @param prof_eff Profundidade MTP (`3`, `5` ou `7`).
        @param cap_chain Bucket de contexto do HIP Graph.
        @param lim_passo Limite máximo de tokens aceitáveis neste passo.
        @param toks_acc Tokens aceitos no passo anterior (`len = k_m <= 8`).
        @param h_acc_src Tensor GPU `[k_m, 5632]` com os estados ocultos correspondentes.
        @param pos_mtp_ini Posição inicial de escrita no cache KV do MTP.
        @param ancora_tok Último token aceito (âncora do bloco trunk).
        @param pos_cur_step Posição inicial do bloco trunk.
        @return None
        @llmdoc Registra `self._voo_m5` no buffer ping-pong `pp` sem sincronizar CPU (overlap total com host!).
        """
        T_chain = prof_eff + 1
        k_m = len(toks_acc)
        paginas = trab.paginas
        for i in range(k_m):
            pm = pos_mtp_ini + i
            self._buf_meta_tok_host[i] = toks_acc[i]
            self._buf_meta_kv_host[i] = paginas[pm // self.tam_pagina] * self.tam_pagina + (pm % self.tam_pagina)
            self._buf_meta_sl_host[i] = pm + 1
        self._buf_meta_tok_host[8] = ancora_tok
        for ti in range(T_chain):
            pt = pos_cur_step + ti
            self._buf_meta_kv_host[16 + ti] = paginas[pt // self.tam_pagina] * self.tam_pagina + (pt % self.tam_pagina)
            self._buf_meta_sl_host[16 + ti] = pt + 1

        self._buf_mtp_tok_in[:k_m].copy_(self._buf_meta_tok_host[:k_m], non_blocking=True)
        self._buf_kv_slot_map[:k_m].copy_(self._buf_meta_kv_host[:k_m], non_blocking=True)
        self._buf_seq_lens[:k_m].copy_(self._buf_meta_sl_host[:k_m], non_blocking=True)
        self._buf_mtp_h_in[:k_m].copy_(h_acc_src)
        self._buf_tok_in[:1].copy_(self._buf_meta_tok_host[8:9], non_blocking=True)
        self._garantir_tok_to_req_b1_zerado(max(k_m, T_chain))

        self._obter_ou_capturar_grafo_mtp3_chain(k_m, ctx_cap=cap_chain, prof=prof_eff).replay()

        self._buf_kv_slot_map[:T_chain].copy_(self._buf_meta_kv_host[16 : 16 + T_chain], non_blocking=True)
        self._buf_seq_lens[:T_chain].copy_(self._buf_meta_sl_host[16 : 16 + T_chain], non_blocking=True)
        self._preencher_params_lote_gpu_m5([trab])

        self._obter_ou_capturar_grafo_decode(
            1,
            True,
            ctx_cap=cap_chain,
            T=T_chain,
            modo_spec_gdp=True,
        ).replay()

        pp = self._pp_prox
        self._pp_prox = 1 - pp
        self._buf_poda_host_pp[pp].copy_(self._buf_poda_tok_err, non_blocking=True)
        self._buf_mtp_chain_err_host_pp[pp, :1].copy_(self._buf_mtp_chain_err[:1], non_blocking=True)
        self._buf_spec_na_host_pp[pp, :1].copy_(self._buf_spec_n_aceitos[:1], non_blocking=True)
        self._buf_spec_emit_host_pp[pp, :T_chain].copy_(self._buf_spec_emit[:T_chain], non_blocking=True)
        ev_pp = getattr(self, "_ev_voo_pp", None)
        ev = ev_pp[pp] if ev_pp is not None else torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        self._voo_m5 = _VooM5(
            modo="b1_mtp_chain",
            pp_idx=pp,
            trabalhos=[trab],
            T_exec=T_chain,
            lim_passos=[lim_passo],
            evento=ev,
            origens=[f"mtp{prof_eff}"],
            passo_t0=time.perf_counter(),
        )

    def _lancar_batch_mtp_async_m5(
        self,
        ativos: list[_TrabalhoM5],
        T_spec: int,
        lim_passos: list[int],
        max_p_passo: int,
    ) -> None:
        """Dispara `mtp_batch(B, T_spec)` + `trunk_decode(B, T_spec)` + D2H `non_blocking=True` no buffer ping-pong!

        @param ativos Lista de `B >= 2` trabalhos em lote.
        @param T_spec Tamanho do bloco especulativo (`4` em `B <= _batch_mtp3_max_b`, senão `2`).
        @param lim_passos Limite máximo aceitável por vaga neste passo.
        @param max_p_passo Comprimento máximo causal esperado no passo.
        @return None
        """
        B = len(ativos)
        M_spec = B * T_spec
        self._tok_to_req_zerado = False
        self._preencher_params_lote_gpu_m5(ativos)
        cap_cur = self._bucket_ctx_grafo(max_p_passo + 2)
        if cap_cur > 0:
            self._obter_ou_capturar_grafo_mtp_batch(B, T_spec, ctx_cap=cap_cur).replay()
            self._obter_ou_capturar_grafo_decode(
                B,
                True,
                ctx_cap=cap_cur,
                T=T_spec,
                modo_spec_gdp=True,
            ).replay()
        else:
            self._mtp_batch_chain_em_buffers(B, T_spec, max_seq_len=max_p_passo)
            self._passo_decode_em_buffers(
                B,
                True,
                max_seq_len=max_p_passo,
                T=T_spec,
                modo_spec_gdp=True,
            )

        pp = self._pp_prox
        self._pp_prox = 1 - pp
        self._buf_mtp_chain_err_host_pp[pp, :B].copy_(self._buf_mtp_chain_err[:B], non_blocking=True)
        self._buf_poda_host_pp[pp].copy_(self._buf_poda_tok_err, non_blocking=True)
        self._buf_spec_na_host_pp[pp, :B].copy_(self._buf_spec_n_aceitos[:B], non_blocking=True)
        self._buf_spec_emit_host_pp[pp, :M_spec].copy_(self._buf_spec_emit[:M_spec], non_blocking=True)
        ev_pp = getattr(self, "_ev_voo_pp", None)
        ev = ev_pp[pp] if ev_pp is not None else torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        self._voo_m5 = _VooM5(
            modo="batch_mtp",
            pp_idx=pp,
            trabalhos=list(ativos),
            T_exec=T_spec,
            lim_passos=lim_passos,
            evento=ev,
            origens=[f"mtp{T_spec - 1}" for _ in range(B)],
            passo_t0=time.perf_counter(),
        )

    def _tentar_overlap_passo_seguinte_m5(
        self,
        ativos: list[_TrabalhoM5],
        *,
        pode_continuar_lote: bool,
    ) -> tuple[bool, list[_TrabalhoM5]]:
        """Aplica Overlap Host-GPU duplo-buffer: dispara replay `N+1` ANTES de publicar tokens do passo `N`!

        @param ativos Lista atual de trabalhos ativos.
        @param pode_continuar_lote `True` quando não há prefill preemptivo nem mudança de composição pendente.
        @return Tupla `(consumiu_voo_e_relancou, finalizados)`. Se `False`, o chamador deve drenar via `_drenar_voo_m5`.
        @llmdoc Exato (`δ=0`): verifica `err == 0` e ausência de EOS/término em `pp0` (~2 us) antes de
                lançar `N+1` em `pp1`, mantendo a publicação em `fila_saida`, `vistos` e `_IndiceSufixoM5`
                100% sobreposta ao processamento GPU de `N+1`.
        """
        voo = self._voo_m5
        if voo is None or not pode_continuar_lote:
            return False, []
        if voo.modo not in ("b1_mtp_chain", "batch_mtp"):
            return False, []

        voo.evento.synchronize()
        pp = voo.pp_idx
        trabs = voo.trabalhos
        B = len(trabs)
        T_exec = voo.T_exec
        M = B * T_exec
        poda_h = self._np_poda_host_pp[pp]
        na_h = self._np_spec_na_host_pp[pp]
        err_ch_h = self._np_mtp_chain_err_host_pp[pp]
        emit_h = self._np_spec_emit_host_pp[pp]

        # Checagem ultra-rápida (~2 us em RAM pinned) de integridade e elegibilidade para launch-ahead
        if err_ch_h[:B].any() or poda_h[1, :M].any():
            return False, []

        eos_id = self.tokenizador.eos_token_id
        em_por_vaga: list[list[int]] = []
        prox_lims: list[int] = []
        rolantes_pendentes: list[tuple[int, _TrabalhoM5, int]] = []
        max_p_prox = 0
        for b, trab in enumerate(trabs):
            if trab.cancelado.is_set():
                return False, []
            na_gpu = int(na_h[b])
            lim_cur = voo.lim_passos[b]
            if na_gpu > lim_cur or na_gpu < 1 or na_gpu > T_exec:
                return False, []
            em_b = emit_h[b * T_exec : b * T_exec + na_gpu].tolist()
            if trab.parar_em_eos and eos_id in em_b:
                return False, []
            acao_ck, k_ck = self._avaliar_ckpt_decode_passo_m5(trab, trab.pos_cur, em_b, terminou=False)
            if acao_ck in ("salvar_direto", "commitar_rolante"):
                return False, []
            if acao_ck == "capturar_rolante" and k_ck > 0:
                rolantes_pendentes.append((b, trab, k_ck))
            prox_ger = len(trab.gerados) + na_gpu
            prox_pos = trab.pos_cur + na_gpu
            cap_pags = len(trab.paginas) * self.tam_pagina
            lim_next = min(trab.max_tokens - prox_ger, self.contexto_maximo - prox_pos, cap_pags - prox_pos)
            if lim_next < T_exec:
                return False, []
            em_por_vaga.append(em_b)
            prox_lims.append(lim_next)
            if prox_pos + T_exec > max_p_prox:
                max_p_prox = prox_pos + T_exec

        # Se B=1 com Lookup ativo e houver match de sufixo, drena para rodar Lookup T=8 (mais rápido!)
        if voo.modo == "b1_mtp_chain":
            trab0 = trabs[0]
            if trab0.mtp_adaptativo:
                # Simula se profundidade mudaria neste passo; em transição de profundidade, drena limpo
                jan_tmp = deque(trab0.al_janela, maxlen=8)
                jan_tmp.append(len(em_por_vaga[0]))
                if _atualizar_prof_mtp_adaptativa(trab0.prof_mtp_atual, trab0.prof_mtp_max, jan_tmp) != trab0.prof_mtp_atual:
                    return False, []
            if trab0.usar_lookup and trab0.lookup_cooldown == 0 and trab0.indice_lookup is not None:
                # Verifica rapidamente sem mutar antes do lançamento se há match Lookup
                seq_s = trab0.indice_lookup.seq
                em0 = em_por_vaga[0]
                cauda = (seq_s[-4:] + em0)[-4:]
                if len(cauda) == 4 and (
                    tuple(cauda) in trab0.indice_lookup._tab4 or tuple(cauda[1:]) in trab0.indice_lookup._tab3
                ):
                    return False, []
            cap_next = self._bucket_ctx_grafo(max_p_prox)
            if cap_next <= 0:
                return False, []
            # LANÇA PASSO N+1 IMEDIATAMENTE EM pp_next ANTES DE PUBLICAR PASSO N!
            pos_prev0 = trab0.pos_cur
            for b_rol, trab_rol, k_rol in rolantes_pendentes:
                self._capturar_snap_rolante_decode_m5(
                    trab_rol,
                    pos_prev=trab_rol.pos_cur,
                    k_pag=k_rol,
                    b_lote=b_rol,
                    T_exec=T_exec,
                    modo_spec_gdp=True,
                )
            em0 = em_por_vaga[0]
            n_acc0 = len(em0)
            self._voo_m5 = None
            self._lancar_b1_mtp_chain_async_m5(
                trab0,
                T_exec - 1,
                cap_next,
                prox_lims[0],
                toks_acc=em0,
                h_acc_src=self._buf_h_final[:n_acc0],
                pos_mtp_ini=pos_prev0,
                ancora_tok=em0[-1],
                pos_cur_step=pos_prev0 + n_acc0,
            )
            # Agora publica passo N (CPU 100% sobreposta ao replay GPU de N+1!)
            self._publicar_passo_trabalho_m5(trab0, em0, voo.origens[0])
            self._atualizar_marcos_ckpt_decode_m5(trab0, pos_prev0, em0)
            return True, []

        # `batch_mtp`: se a política adaptativa em `B > 4` decidir alternar `T=2 <-> T=4`, drena limpo antes de relançar
        aceitos_ov = [len(em_b) for em_b in em_por_vaga]
        if (
            B > 4
            and T_exec > 1
        ):
            acc_sim = sum(max(0, min(n - 1, T_exec - 1)) for n in aceitos_ov) / float(B * (T_exec - 1))
            ema_sim = 0.80 * float(getattr(self, "_ema_acc_lote_b5", 0.55)) + 0.20 * acc_sim
            cd_sim = max(0, int(getattr(self, "_cooldown_t_lote_b5", 0)) - 1)
            t_cur_pol = int(getattr(self, "_t_lote_b5_ativo", 2))
            t_sim = t_cur_pol
            if cd_sim <= 0:
                if t_cur_pol == 2 and ema_sim >= 0.72:
                    t_sim = 4
                elif t_cur_pol == 4 and ema_sim < 0.52:
                    t_sim = 2
            if t_sim != T_exec:
                return False, []

        # `batch_mtp`: `_buf_h_final`, `_buf_spec_emit`, `_buf_spec_n_aceitos` e `_buf_pos_cur_dev` já estão em GPU!
        for b_rol, trab_rol, k_rol in rolantes_pendentes:
            self._capturar_snap_rolante_decode_m5(
                trab_rol,
                pos_prev=trab_rol.pos_cur,
                k_pag=k_rol,
                b_lote=b_rol,
                T_exec=T_exec,
                modo_spec_gdp=True,
            )
        self._buf_pos_base[:B].copy_(self._buf_pos_cur_dev[:B])
        self._voo_m5 = None
        self._lancar_batch_mtp_async_m5(trabs, T_exec, prox_lims, max_p_prox)
        # Agora publica passo N de todas as B vagas em paralelo à GPU rodando N+1!
        self._atualizar_politica_t_lote_b5(B, T_exec, aceitos_ov)
        for b, trab in enumerate(trabs):
            pos_prev_b = trab.pos_cur
            self._publicar_passo_trabalho_m5(trab, em_por_vaga[b], voo.origens[b])
            self._atualizar_marcos_ckpt_decode_m5(trab, pos_prev_b, em_por_vaga[b])
        return True, []

    def _iniciar_admissao_m5(
        self,
        trab: _TrabalhoM5,
        ativos: list[_TrabalhoM5],
    ) -> tuple[str, _PrefillEmCursoM5 | None]:
        """Aloca vaga e páginas para `trab`, consulta Radix/Tier-2 e cria `_PrefillEmCursoM5`.

        @param trab Trabalho retirado da fila de espera.
        @param ativos Lista de trabalhos ativos.
        @return Tupla `(estado, prefill)`: `("ok", pf)` em sucesso, `("adiar", None)` quando vaga/páginas
                estão temporariamente ocupadas por outros trabalhos (A6/A9), ou `("descartar", None)` em
                cancelamento/erro definitivo.
        @llmdoc Executa sob `self._lock`; nunca descarta silenciosamente requisições por contenção temporária.
        """
        if trab.cancelado.is_set():
            trab.fila_saida.put_nowait(None)
            return "descartar", None
        n_in = len(trab.ids_entrada)
        n_pags = self._paginas_necessarias_trab(trab)
        if ativos and len(self._paginas_livres) < n_pags:
            # A9: falta temporária de páginas com trabalhos ativos — adia sem falhar o pedido.
            return "adiar", None
        with self._lock:
            vaga = self._vagas_livres.pop(0)
        trab.vaga = vaga
        try:
            paginas = self._alocar_paginas_seq(n_pags)
            trab.paginas = paginas
            self._zerar_estados_vaga(vaga)
            trab.bt_gpu = torch.tensor(paginas, dtype=torch.int32, device=self.device)
            self._ultima_vaga_bt0 = -1
            self._sincronizar_bt0_vaga(vaga, trab.bt_gpu)
            self._garantir_tok_to_req_b1_zerado(self._m_max_scratch)

            if trab.usar_radix:
                pos_radix, h_last_radix = self._buscar_prefixo_radix(trab.ids_radix, vaga, paginas, trab.usar_mtp)
                trab.pos_radix = pos_radix
                self._atribuir_linhagem_tier2_m5(trab, pos_radix)
            else:
                pos_radix, h_last_radix = 0, None
                trab.pos_radix = 0
            self._definir_pos_vaga(vaga, pos_radix)
            if trab.usar_mtp and pos_radix > 0 and h_last_radix is not None:
                if trab.imagens is not None:
                    self._garantir_vetores_imagem(trab.imagens, pos_radix, pos_radix + 1)
                self._prefill_mtp_chunk([trab.ids_entrada[pos_radix]], h_last_radix, paginas, pos_radix - 1, trab.imagens)

            pos_ck_alvo = (
                ((n_in - 1) // self.tam_pagina) * self.tam_pagina
                if (trab.usar_radix and n_in >= self.tam_pagina + 1)
                else 0
            )
            if not trab.cancelado.is_set():
                trab.fila_saida.put_nowait({
                    "tipo": "fase",
                    "fase": "lendo",
                    "progresso": float(pos_radix) / max(1, n_in),
                    "consumidos": int(pos_radix),
                    "base": int(pos_radix),
                    "tokens_reaproveitados": int(pos_radix),
                })
            chunk_max_adm = getattr(self, "_prefill_chunk_max", PREFILL_CHUNK_MAX_PADRAO_M5)
            pos_puro_radix = (
                0
                if pos_radix == 0
                else min(pos_radix, max(0, int(getattr(self, "_ultimo_hit_radix_pos_puro", 0))))
            )
            canonico_radix = (
                pos_radix == 0
                or (
                    pos_puro_radix == pos_radix
                    and _eh_fronteira_canonica_radix(pos_radix, chunk_max_adm)
                    and not (
                        chunk_max_adm >= 2 * PASSO_CHECKPOINT_RADIX_M5
                        and pos_radix < 2 * PASSO_CHECKPOINT_RADIX_M5
                    )
                )
            )
            return "ok", _PrefillEmCursoM5(
                trabalho=trab,
                pos=pos_radix,
                pos_ck_alvo=pos_ck_alvo,
                h_last=None,
                canonico_radix=canonico_radix,
                pos_puro_radix=pos_puro_radix,
            )
        except Exception as exc:
            self._finalizar_trabalho_m5(trab, ativos, erro=exc)
            return "descartar", None

    def _leitura_curta_m5(self, trab: _TrabalhoM5) -> bool:
        """Diz se `trab` tem no máximo `LIMIAR_PREFILL_CURTO` tokens fora do cache de prefixo.

        @param trab Pedido da fila.
        @return `True` se a leitura dele é curta.
        @llmdoc Consulta só as entradas que deixariam até esse tanto de fora, então um prompt longo sem acerto não paga o hash
                do prompt.
        """
        n = len(trab.ids_entrada)
        if n <= LIMIAR_PREFILL_CURTO or not trab.usar_radix:
            return n <= LIMIAR_PREFILL_CURTO
        ent = self._cache_tier2.buscar_melhor_prefixo(
            trab.ids_radix, min_tokens=n - LIMIAR_PREFILL_CURTO - 1, contar_miss=False, contar_hit=False
        )
        return ent is not None and self._entrada_radix_serve(ent, self._paginas_necessarias_trab(trab), trab.usar_mtp)

    def _admitir_curtos_entre_chunks_m5(self, longo: _PrefillEmCursoM5, ativos: list[_TrabalhoM5]) -> None:
        """Atende os pedidos curtos da fila enquanto a leitura de `longo` está parada entre dois pedaços.

        @param longo Leitura parada. Se ela mesma é curta, ninguém passa na frente.
        @param ativos Vagas gerando; recebe os pedidos que entrarem.
        @return None
        @llmdoc Chamar sob `self._lock`, sem passo em voo e com a placa sem trabalho pendente. A leitura longa mantém a vaga e
                as páginas dela, que já saíram das listas livres. Entram no máximo `MAX_CURTOS_POR_INTERVALO`. Quem não cabe
                nas vagas ou nas páginas livres continua na fila. Cada pedido curto é lido nos mesmos pedaços que teria
                sozinho.
        """
        if len(longo.trabalho.ids_entrada) - longo.trabalho.pos_radix <= LIMIAR_PREFILL_CURTO:
            return
        for _ in range(MAX_CURTOS_POR_INTERVALO):
            if not self._vagas_livres or self._fechado:
                return
            livres = len(self._paginas_livres)
            with self._cond_escalonador:
                achado = retirar_curto(
                    self._fila_trabalhos,
                    lambda t: self._paginas_necessarias_trab(t) <= livres and self._leitura_curta_m5(t),
                )
            if achado is None:
                return
            _, pf = self._iniciar_admissao_m5(achado[0], ativos)
            if pf is not None:
                while not self._avancar_prefill_chunk_m5(pf, ativos, preemptivo=False):
                    pass

    def _avancar_prefill_chunk_m5(
        self,
        pf: _PrefillEmCursoM5,
        ativos: list[_TrabalhoM5],
        *,
        preemptivo: bool = True,
    ) -> bool:
        """Executa 1 chunk de prefill (`self._prefill_chunk_max` ocioso, padrão `8192`, ou `<= 2048` preemptivo com `ativos`) e promove para `ativos` ao concluir.

        @param pf Estado do prefill em andamento.
        @param ativos Lista de trabalhos em decode ativo.
        @param preemptivo Se `False`, usa o chunk ocioso mesmo com `ativos`.
        @return `True` se o prefill concluiu (ou foi cancelado/falhou), `False` se ainda há chunks restantes. Nos dois casos a
                placa já terminou o chunk: só assim um pedido que chegou enquanto ela trabalhava entra antes do próximo.
        @llmdoc Salva checkpoints intermediários Radix/Tier-2 em `4096` e `8192` nos primeiros 8k tokens e depois em
                múltiplos de `max(4096, chunk_lim)` (`8192` ocioso para manter `BM=128` em prefills longos; `4096` sob
                preempção) e no fim (preservando A28), emite eventos `fase=lendo` para o dashboard e prepara `tok0` +
                `h_acc_mtp`.
        """
        trab = pf.trabalho
        if trab.cancelado.is_set():
            self._finalizar_trabalho_m5(trab, ativos)
            return True

        ids_in = trab.ids_entrada
        n_in = len(ids_in)
        # O corte dos pedaços muda o arredondamento: com semente, é sempre o mesmo.
        chunk_lim = (
            min(PREFILL_CHUNK_PREEMPTIVO_M5, self._prefill_chunk_max)
            if (ativos and preemptivo) or trab.passo_sozinho
            else self._prefill_chunk_max
        )
        fim = min(pf.pos + chunk_lim, n_in)
        usar_ck_interm = bool(trab.usar_radix)
        prox_ck = _proximo_alvo_checkpoint_radix(pf.pos, chunk_lim) if usar_ck_interm else 0
        chunk_max_canon = getattr(self, "_prefill_chunk_max", PREFILL_CHUNK_MAX_PADRAO_M5)

        # P6: quando ocioso nos primeiros 8.192 tokens (`pf.pos == 0`, `fim >= 8192`), processa `0 -> 8192` em 1 único
        # chunk `BM=128` (-43 ms vs 2×4096 `BM=64`) capturando o snapshot Radix intermediário em `4096` intra-chunk!
        ck_4k_8k_fundido = bool(
            usar_ck_interm
            and pf.pos == 0
            and prox_ck == PASSO_CHECKPOINT_RADIX_M5
            and fim >= 2 * PASSO_CHECKPOINT_RADIX_M5
        )
        if ck_4k_8k_fundido:
            fim = 2 * PASSO_CHECKPOINT_RADIX_M5
            ck_intra_chunk = bool(
                fim == n_in
                and PASSO_CHECKPOINT_RADIX_M5 < pf.pos_ck_alvo < fim
                and pf.pos_ck_alvo > trab.pos_radix
            )
            eh_checkpoint = fim < n_in
            pos_puro_4k = (
                PASSO_CHECKPOINT_RADIX_M5
                if (pf.canonico_radix and chunk_max_canon >= 2 * PASSO_CHECKPOINT_RADIX_M5)
                else 0
            )
            if (
                pf.canonico_radix
                and (not ck_intra_chunk)
                and eh_checkpoint
                and chunk_max_canon >= 2 * PASSO_CHECKPOINT_RADIX_M5
                and _eh_fronteira_canonica_radix(fim, chunk_max_canon)
            ):
                pf.pos_puro_radix = fim
            else:
                pf.pos_puro_radix = pos_puro_4k
                pf.canonico_radix = False
        else:
            pos_puro_4k = 0
            if usar_ck_interm and pf.pos < prox_ck < fim and prox_ck < n_in:
                fim = prox_ck
            ck_intra_chunk = bool(
                trab.usar_radix
                and fim == n_in
                and pf.pos < pf.pos_ck_alvo < fim
                and pf.pos_ck_alvo > trab.pos_radix
            )
            if (not ck_intra_chunk) and pf.pos_ck_alvo > pf.pos and pf.pos_ck_alvo < fim:
                fim = pf.pos_ck_alvo
            eh_checkpoint = bool(
                (not ck_intra_chunk)
                and trab.usar_radix
                and fim > trab.pos_radix
                and fim < n_in
                and (
                    fim == pf.pos_ck_alvo
                    or (usar_ck_interm and fim == prox_ck and _eh_marco_checkpoint_interm_m5(fim, chunk_lim))
                )
            )
            esperado_fim_canon = _proximo_fim_canonico_radix(pf.pos, chunk_max_canon, usar_ck_interm)
            if (
                pf.canonico_radix
                and (not ck_intra_chunk)
                and fim == esperado_fim_canon
                and not (pf.pos == 0 and chunk_max_canon >= 2 * PASSO_CHECKPOINT_RADIX_M5 and fim < 2 * PASSO_CHECKPOINT_RADIX_M5)
            ):
                pf.pos_puro_radix = fim
            else:
                pf.canonico_radix = False

        try:
            assert trab.bt_gpu is not None
            self._ultima_vaga_bt0 = -1
            self._sincronizar_bt0_vaga(trab.vaga, trab.bt_gpu)
            ids_ck = trab.ids_radix
            if trab.imagens is not None:
                self._garantir_vetores_imagem(trab.imagens, pf.pos, min(fim + 1, n_in))
            if ck_4k_8k_fundido:
                if ck_intra_chunk:
                    # `n_in == 8192`: captura `4096` e `pos_ck_alvo` (`8128`) na mesma passada `BM=128`!
                    h_chunk = self._prefill_chunk_vaga(
                        trab.vaga, ids_in[:fim], trab.paginas, 0,
                        snap_gdp_em_offset=(PASSO_CHECKPOINT_RADIX_M5, pf.pos_ck_alvo), imagens=trab.imagens,
                    )
                    snaps_m = getattr(self, "_ultimo_snap_gdp_vaga_multi", {}).pop(trab.vaga, [])
                    getattr(self, "_ultimo_snap_gdp_vaga", {}).pop(trab.vaga, None)
                    snap_4k = snaps_m[0] if len(snaps_m) > 0 else None
                    snap_alvo = snaps_m[1] if len(snaps_m) > 1 else None
                    if trab.usar_mtp:
                        self._prefill_mtp_chunk(ids_in[1:fim], h_chunk[:-1], trab.paginas, 0, trab.imagens)
                        if PASSO_CHECKPOINT_RADIX_M5 > trab.pos_radix:
                            self._salvar_prefixo_radix(
                                ids_ck[:PASSO_CHECKPOINT_RADIX_M5], trab.vaga, trab.paginas,
                                tem_mtp=True, h_last=h_chunk[PASSO_CHECKPOINT_RADIX_M5 - 1 : PASSO_CHECKPOINT_RADIX_M5],
                                snap_gdp_override=snap_4k, pos_prefill_puro_max=pos_puro_4k, trab=trab,
                            )
                        self._salvar_prefixo_radix(
                            ids_ck[: pf.pos_ck_alvo], trab.vaga, trab.paginas,
                            tem_mtp=True, h_last=h_chunk[pf.pos_ck_alvo - 1 : pf.pos_ck_alvo],
                            snap_gdp_override=snap_alvo, pos_prefill_puro_max=pf.pos_puro_radix, trab=trab,
                        )
                    else:
                        if PASSO_CHECKPOINT_RADIX_M5 > trab.pos_radix:
                            self._salvar_prefixo_radix(
                                ids_ck[:PASSO_CHECKPOINT_RADIX_M5], trab.vaga, trab.paginas,
                                tem_mtp=False, snap_gdp_override=snap_4k, pos_prefill_puro_max=pos_puro_4k, trab=trab,
                            )
                        self._salvar_prefixo_radix(
                            ids_ck[: pf.pos_ck_alvo], trab.vaga, trab.paginas,
                            tem_mtp=False, snap_gdp_override=snap_alvo, pos_prefill_puro_max=pf.pos_puro_radix, trab=trab,
                        )
                else:
                    # `n_in > 8192`: captura `4096` intra-chunk e `8192` no estado final do chunk `BM=128`!
                    h_chunk = self._prefill_chunk_vaga(
                        trab.vaga, ids_in[:fim], trab.paginas, 0,
                        snap_gdp_em_offset=PASSO_CHECKPOINT_RADIX_M5, imagens=trab.imagens,
                    )
                    snap_4k = getattr(self, "_ultimo_snap_gdp_vaga", {}).pop(trab.vaga, None)
                    if trab.usar_mtp:
                        if fim < n_in:
                            self._prefill_mtp_chunk(ids_in[1 : fim + 1], h_chunk, trab.paginas, 0, trab.imagens)
                        else:
                            self._prefill_mtp_chunk(ids_in[1:fim], h_chunk[:-1], trab.paginas, 0, trab.imagens)
                        if PASSO_CHECKPOINT_RADIX_M5 > trab.pos_radix:
                            self._salvar_prefixo_radix(
                                ids_ck[:PASSO_CHECKPOINT_RADIX_M5], trab.vaga, trab.paginas,
                                tem_mtp=True, h_last=h_chunk[PASSO_CHECKPOINT_RADIX_M5 - 1 : PASSO_CHECKPOINT_RADIX_M5],
                                snap_gdp_override=snap_4k, pos_prefill_puro_max=pos_puro_4k, trab=trab,
                            )
                        if eh_checkpoint:
                            self._salvar_prefixo_radix(
                                ids_ck[:fim], trab.vaga, trab.paginas,
                                tem_mtp=True, h_last=h_chunk[-1:],
                                pos_prefill_puro_max=pf.pos_puro_radix, trab=trab,
                            )
                    else:
                        if PASSO_CHECKPOINT_RADIX_M5 > trab.pos_radix:
                            self._salvar_prefixo_radix(
                                ids_ck[:PASSO_CHECKPOINT_RADIX_M5], trab.vaga, trab.paginas,
                                tem_mtp=False, snap_gdp_override=snap_4k, pos_prefill_puro_max=pos_puro_4k, trab=trab,
                            )
                        if eh_checkpoint:
                            self._salvar_prefixo_radix(
                                ids_ck[:fim], trab.vaga, trab.paginas,
                                tem_mtp=False, pos_prefill_puro_max=pf.pos_puro_radix, trab=trab,
                            )
            elif ck_intra_chunk:
                cut_ck = pf.pos_ck_alvo - pf.pos
                h_chunk = self._prefill_chunk_vaga(
                    trab.vaga, ids_in[pf.pos : fim], trab.paginas, pf.pos,
                    snap_gdp_em_offset=cut_ck, imagens=trab.imagens,
                )
                snap_gdp = getattr(self, "_ultimo_snap_gdp_vaga", {}).pop(trab.vaga, None)
                if trab.usar_mtp:
                    if fim - pf.pos > 1:
                        self._prefill_mtp_chunk(ids_in[pf.pos + 1 : fim], h_chunk[:-1], trab.paginas, pf.pos, trab.imagens)
                    self._salvar_prefixo_radix(
                        ids_ck[: pf.pos_ck_alvo],
                        trab.vaga,
                        trab.paginas,
                        tem_mtp=True,
                        h_last=h_chunk[cut_ck - 1 : cut_ck],
                        snap_gdp_override=snap_gdp,
                        pos_prefill_puro_max=pf.pos_puro_radix,
                        trab=trab,
                    )
                else:
                    self._salvar_prefixo_radix(
                        ids_ck[: pf.pos_ck_alvo],
                        trab.vaga,
                        trab.paginas,
                        tem_mtp=False,
                        snap_gdp_override=snap_gdp,
                        pos_prefill_puro_max=pf.pos_puro_radix,
                        trab=trab,
                    )
            else:
                h_chunk = self._prefill_chunk_vaga(
                    trab.vaga, ids_in[pf.pos : fim], trab.paginas, pf.pos, imagens=trab.imagens
                )
                if trab.usar_mtp:
                    if fim < n_in:
                        self._prefill_mtp_chunk(ids_in[pf.pos + 1 : fim + 1], h_chunk, trab.paginas, pf.pos, trab.imagens)
                    elif fim - pf.pos > 1:
                        self._prefill_mtp_chunk(ids_in[pf.pos + 1 : fim], h_chunk[:-1], trab.paginas, pf.pos, trab.imagens)
                    if eh_checkpoint:
                        self._salvar_prefixo_radix(
                            ids_ck[:fim],
                            trab.vaga,
                            trab.paginas,
                            tem_mtp=True,
                            h_last=h_chunk[-1:],
                            pos_prefill_puro_max=pf.pos_puro_radix,
                            trab=trab,
                        )
                elif eh_checkpoint:
                    self._salvar_prefixo_radix(
                        ids_ck[:fim],
                        trab.vaga,
                        trab.paginas,
                        tem_mtp=False,
                        pos_prefill_puro_max=pf.pos_puro_radix,
                        trab=trab,
                    )

            # Um valor não finito em qualquer camada chega ao estado oculto final do mesmo token.
            menor, maior = torch.aminmax(h_chunk)
            finito = torch.isfinite(menor) & torch.isfinite(maior)
            trab.prefill_finito = finito if trab.prefill_finito is None else (trab.prefill_finito & finito)

            pf.pos = fim
            self._definir_pos_vaga(trab.vaga, fim)
            if pf.pos < n_in:
                torch.cuda.current_stream().synchronize()
                if not trab.cancelado.is_set():
                    trab.fila_saida.put_nowait({
                        "tipo": "fase",
                        "fase": "lendo",
                        "progresso": min(0.999, float(pf.pos) / max(1, n_in)),
                        "consumidos": int(pf.pos),
                        "base": int(trab.pos_radix),
                        "tokens_reaproveitados": int(trab.pos_radix),
                    })
                return False

            buf_hl = getattr(self, "_buf_pf_h_last", None)
            if buf_hl is not None:
                buf_hl[trab.vaga].copy_(h_chunk[-1:])
                pf.h_last = buf_hl[trab.vaga]
            else:
                pf.h_last = h_chunk[-1:].clone()

            # Concluiu prefill: amostra `tok0`, emite 1º evento e insere em `ativos`
            assert pf.h_last is not None
            self._buf_prefill_finito_host.copy_(trab.prefill_finito, non_blocking=True)
            if trab.controle is not None and self._vagas_em_passo_unico_m5([trab], self._max_t_spec):
                tok0 = self._escolher_controlado_m5(trab, self._projetar_lm_head_f32_linhas(pf.h_last)[0])
                trab.tokens_observados = 1
            else:
                tok0 = self._amostrar_de_hidden(
                    pf.h_last,
                    temperatura=trab.temperatura,
                    top_p=trab.top_p,
                    top_k=trab.top_k,
                    min_p=trab.min_p,
                    presence_penalty=trab.presence_penalty,
                    vistos=trab.vistos,
                )
            torch.cuda.synchronize()
            if not bool(self._buf_prefill_finito_host):
                raise RuntimeError("numerical fault: non-finite hidden state in prefill")
            trab.prefill_finito = None
            trab.pos_puro_radix = pf.pos_puro_radix
            if trab.ultimo_ckpt_pos < trab.pos_radix:
                trab.ultimo_ckpt_pos = trab.pos_radix
            if trab.usar_radix:
                trab.tem_ckpt_em_conferencia = False
                self._cache_tier2.confirmar_conferencia(trab.vaga + 1)
            agora = time.perf_counter()
            trab.t_ttft_ms = (agora - trab.t_criacao) * 1000.0
            trab.t_dec0 = agora
            trab.gerados = [tok0]
            trab.vistos.add(tok0)
            trab.pos_cur = n_in
            self._definir_pos_vaga(trab.vaga, trab.pos_cur)
            trab.toks_acc_mtp = [tok0]
            trab.h_acc_mtp = pf.h_last.clone()
            trab.pos_mtp_ini = n_in - 1
            if trab.passo_unico:
                # O prefill preenche o KV do MTP para o cache de prefixo servir aos pedidos comuns. No decode desta vaga
                # ninguém rascunha, então nada além do prompt precisa dele.
                trab.usar_mtp = False
                trab.toks_acc_mtp, trab.h_acc_mtp = [], None
            if trab.usar_lookup:
                trab.indice_lookup = _IndiceSufixoM5(ids_in + [tok0], IDS_IMAGEM_TEKKEN if trab.imagens is not None else ())

            if not trab.cancelado.is_set():
                trab.fila_saida.put_nowait({
                    "tipo": "tokens",
                    "ids": [tok0],
                    "tokens_reaproveitados": trab.pos_radix,
                    "ttft_ms": trab.t_ttft_ms,
                    "tokens_saida": 1,
                    "decode_tok_s": 1.0 / max(1e-6, trab.t_ttft_ms / 1000.0),
                    "mtp_tokens_por_passo": 1.0,
                })

            if (
                trab.cancelado.is_set()
                or len(trab.gerados) >= trab.max_tokens
                or (trab.parar_em_eos and tok0 == self.tokenizador.eos_token_id)
            ):
                self._finalizar_trabalho_m5(trab, ativos)
                return True

            ativos.append(trab)
            if trab.controle is not None:
                self._ha_controle = True
            self._lote_assinatura_ativa = ()
            self._lote_em_mtp = False
            return True
        except Exception as exc:
            self._finalizar_trabalho_m5(trab, ativos, erro=exc)
            return True

    def _executar_passo_decode_b1_m5(self, trab: _TrabalhoM5, ativos: list[_TrabalhoM5]) -> None:
        """Executa 1 passo de decode em `B = 1` no escalonador (Lookup T=8 / Deep MTP3-5-7 / Leviathan δ=0 / T=1).

        @param trab Trabalho único ativo.
        @param ativos Lista de ativos (`[trab]`).
        @return None
        @llmdoc No caminho `greedy_poda + MTP chain`, dispara assincronamente em `_voo_m5` para overlap duplo-buffer!
        """
        cap_pags = len(trab.paginas) * self.tam_pagina
        restante = trab.max_tokens - len(trab.gerados)
        lim_passo = min(restante, self.contexto_maximo - trab.pos_cur, cap_pags - trab.pos_cur)
        if lim_passo <= 0 or trab.cancelado.is_set():
            self._finalizar_trabalho_m5(trab, ativos)
            return

        self._sincronizar_lote_gpu_m5(ativos)

        # 1) Lookup T=8 O(1) quando há match útil e fora de cooldown
        drafts: list[int] = []
        q_probs_draft: list[torch.Tensor] | None = None
        origem_spec = "none"
        if trab.usar_lookup and trab.lookup_cooldown == 0 and lim_passo >= 4 and trab.indice_lookup is not None:
            cand_lk = trab.indice_lookup.propor(k_max=min(7, lim_passo - 1), min_match=3)
            if len(cand_lk) >= 3:
                drafts = cand_lk
                origem_spec = "lookup"

        elegivel_gpu = self._elegivel_poda2_gpu_m5(trab)

        # 2) Deep MTP GPU-chain assíncrono (prof = 3, 5 ou 7 -> T = 4, 6 ou 8) com Overlap Host-GPU!
        if not drafts and trab.usar_mtp and lim_passo >= 4:
            if trab.prof_mtp_atual in MTP_PROF_PERMITIDAS_M5 and lim_passo >= trab.prof_mtp_atual + 1:
                prof_eff = trab.prof_mtp_atual
            elif trab.prof_mtp_atual >= 3 and lim_passo >= 4:
                prof_eff = 3
            else:
                prof_eff = min(trab.prof_mtp_atual, lim_passo - 1)
            T_chain = prof_eff + 1
            cap_chain = self._bucket_ctx_grafo(trab.pos_cur + T_chain)
            if (
                elegivel_gpu
                and prof_eff in MTP_PROF_PERMITIDAS_M5
                and lim_passo >= T_chain
                and cap_chain > 0
                and trab.h_acc_mtp is not None
                and 1 <= len(trab.toks_acc_mtp) <= 8
            ):
                self._lancar_b1_mtp_chain_async_m5(
                    trab,
                    prof_eff,
                    cap_chain,
                    lim_passo,
                    toks_acc=trab.toks_acc_mtp,
                    h_acc_src=trab.h_acc_mtp,
                    pos_mtp_ini=trab.pos_mtp_ini,
                    ancora_tok=trab.gerados[-1],
                    pos_cur_step=trab.pos_cur,
                )
                return
            assert trab.h_acc_mtp is not None
            drafts, q_probs_draft = self._mtp_gerar_drafts_b1(
                trab.toks_acc_mtp, trab.h_acc_mtp, trab.pos_mtp_ini, trab.paginas,
                profundidade=prof_eff, greedy_poda=trab.greedy_poda,
                temperatura=trab.temperatura, top_p=trab.top_p, top_k=trab.top_k,
                min_p=trab.min_p, presence_penalty=trab.presence_penalty, vistos=trab.vistos,
            )
            origem_spec = f"mtp{prof_eff}"

        # 3) T=1 padrão (assíncrono quando greedy_poda ou PODA2 estocástico `T > 0 / min_p`)
        if not drafts:
            p = trab.pos_cur
            pag_fis = trab.paginas[p // self.tam_pagina]
            self._buf_meta_tok_host[0] = trab.gerados[-1]
            self._buf_meta_kv_host[0] = pag_fis * self.tam_pagina + (p % self.tam_pagina)
            self._buf_meta_sl_host[0] = p + 1
            self._buf_tok_in[:1].copy_(self._buf_meta_tok_host[:1], non_blocking=True)
            self._buf_kv_slot_map[:1].copy_(self._buf_meta_kv_host[:1], non_blocking=True)
            self._buf_seq_lens[:1].copy_(self._buf_meta_sl_host[:1], non_blocking=True)
            self._garantir_tok_to_req_b1_zerado(1)
            if elegivel_gpu:
                self._preencher_params_lote_gpu_m5([trab])

            cap_cur = self._bucket_ctx_grafo(p + 1)
            if cap_cur > 0:
                self._obter_ou_capturar_grafo_decode(
                    1, elegivel_gpu, ctx_cap=cap_cur,
                ).replay()
            else:
                self._passo_decode_em_buffers(
                    1, elegivel_gpu, max_seq_len=p + 1,
                )

            if elegivel_gpu:
                pp = self._pp_prox
                self._pp_prox = 1 - pp
                self._buf_poda_host_pp[pp].copy_(self._buf_poda_tok_err, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(torch.cuda.current_stream())
                self._voo_m5 = _VooM5(
                    modo="b1_t1",
                    pp_idx=pp,
                    trabalhos=[trab],
                    T_exec=1,
                    lim_passos=[lim_passo],
                    evento=ev,
                    origens=["none"],
                    passo_t0=time.perf_counter(),
                )
                return

            nxt = self._amostrar_de_hidden(
                self._buf_h_final[:1], temperatura=trab.temperatura, top_p=trab.top_p,
                top_k=trab.top_k, min_p=trab.min_p, presence_penalty=trab.presence_penalty, vistos=trab.vistos,
            )
            if trab.usar_mtp:
                if trab.toks_acc_mtp and trab.h_acc_mtp is not None:
                    self._prefill_mtp_chunk(trab.toks_acc_mtp, trab.h_acc_mtp, trab.paginas, trab.pos_mtp_ini)
                trab.toks_acc_mtp = [nxt]
                trab.h_acc_mtp = self._buf_h_final[:1].clone()
                trab.pos_mtp_ini = p
            terminou_s1 = self._publicar_passo_trabalho_m5(trab, [nxt], "none")
            self._talvez_salvar_ckpt_decode_passo_m5(
                trab,
                pos_prev=p,
                emitidos=[nxt],
                terminou=terminou_s1,
                b_lote=0,
                T_exec=1,
                modo_spec_gdp=False,
            )
            if terminou_s1:
                self._finalizar_trabalho_m5(trab, ativos)
            return

        # 4) Verificação síncrona de bloco especulativo (Lookup T=8 greedy/estocástico GPU ou Leviathan δ=0 fallback)
        bloco_in = [trab.gerados[-1], *drafts]
        T_blk = len(bloco_in)
        T_exec = (
            8
            if (origem_spec == "lookup" and T_blk < 8 and trab.pos_cur + 8 <= min(self.contexto_maximo, cap_pags))
            else T_blk
        )
        while len(bloco_in) < T_exec:
            bloco_in.append(bloco_in[-1])
        for ti in range(T_exec):
            pt = trab.pos_cur + ti
            self._buf_meta_tok_host[ti] = bloco_in[ti]
            self._buf_meta_kv_host[ti] = trab.paginas[pt // self.tam_pagina] * self.tam_pagina + (pt % self.tam_pagina)
            self._buf_meta_sl_host[ti] = pt + 1
        self._buf_tok_in[:T_exec].copy_(self._buf_meta_tok_host[:T_exec], non_blocking=True)
        self._buf_kv_slot_map[:T_exec].copy_(self._buf_meta_kv_host[:T_exec], non_blocking=True)
        self._buf_seq_lens[:T_exec].copy_(self._buf_meta_sl_host[:T_exec], non_blocking=True)
        self._garantir_tok_to_req_b1_zerado(T_exec)

        usar_poda_blk = elegivel_gpu and (q_probs_draft is None)
        if usar_poda_blk:
            self._preencher_params_lote_gpu_m5([trab])

        cap_cur = self._bucket_ctx_grafo(trab.pos_cur + T_exec)
        if cap_cur > 0:
            self._obter_ou_capturar_grafo_decode(
                1, usar_poda_blk, ctx_cap=cap_cur, T=T_exec,
                modo_spec_gdp=True,
            ).replay()
        else:
            self._passo_decode_em_buffers(
                1, usar_poda_blk, max_seq_len=trab.pos_cur + T_exec, T=T_exec,
                modo_spec_gdp=True,
            )

        emitidos: list[int] = []
        if usar_poda_blk:
            self._buf_poda_host.copy_(self._buf_poda_tok_err, non_blocking=True)
            self._buf_spec_host[0, :1].copy_(self._buf_spec_n_aceitos[:1], non_blocking=True)
            self._buf_spec_host[0, 1 : 1 + T_exec].copy_(self._buf_spec_emit[:T_exec], non_blocking=True)
            torch.cuda.current_stream().synchronize()
            errs = [int(self._buf_poda_host[1, i]) for i in range(T_exec)]
            if any(e not in (0, 2) for e in errs):
                raise RuntimeError(f"poda2 fault in spec block: {errs}")
            n_acc_gpu = int(self._buf_spec_host[0, 0])
            t_ovf = next((t for t, e in enumerate(errs[:T_blk]) if e == 2), T_blk)
            if t_ovf < n_acc_gpu and t_ovf < lim_passo:
                toks_gpu = [int(self._buf_poda_host[0, i]) for i in range(T_blk)]
                emitidos = self._refazer_bloco_transbordado(
                    trab, 0, toks_gpu, errs[:T_blk], bloco_in[:T_blk], lim_passo, prefixo_aceito=t_ovf,
                )
                n_acc = len(emitidos)
                precisa_commit = True
            else:
                n_acc = min(n_acc_gpu, T_blk, t_ovf, lim_passo)
                emitidos = [int(self._buf_spec_host[0, 1 + i]) for i in range(n_acc)]
                precisa_commit = n_acc < n_acc_gpu
            if precisa_commit:
                self._buf_spec_n_aceitos[0] = n_acc
                self._commit_gdp_spec_all(1, T_exec)
        else:
            logits_blk = self._projetar_lm_head_f32_linhas(self._buf_h_final[:T_blk])
            if not torch.isfinite(logits_blk).all():
                raise RuntimeError("numerical fault: non-finite logits in spec block")
            vistos_loc = set(trab.vistos)
            if trab.temperatura <= 0.0:
                for i in range(T_blk):
                    l_i = logits_blk[i]
                    if trab.presence_penalty != 0.0 and vistos_loc:
                        idx_v = torch.tensor(list(vistos_loc), dtype=torch.long, device=self.device)
                        l_i = l_i.clone()
                        l_i.index_add_(
                            0, idx_v,
                            torch.full((len(vistos_loc),), -float(trab.presence_penalty), dtype=torch.float32, device=self.device),
                        )
                    tg_i = self._argmax_guloso_menor_id(l_i)
                    emitidos.append(tg_i)
                    vistos_loc.add(tg_i)
                    if i + 1 < T_blk and tg_i != bloco_in[i + 1]:
                        break
            else:
                aceitou_tudo = True
                for i in range(T_blk - 1):
                    l_i = logits_blk[i]
                    if trab.presence_penalty != 0.0 and vistos_loc:
                        idx_v = torch.tensor(list(vistos_loc), dtype=torch.long, device=self.device)
                        l_i = l_i.clone()
                        l_i.index_add_(
                            0, idx_v,
                            torch.full((len(vistos_loc),), -float(trab.presence_penalty), dtype=torch.float32, device=self.device),
                        )
                    p_i = self._probabilidades_de_logits(l_i, temperatura=trab.temperatura, top_p=trab.top_p, top_k=trab.top_k, min_p=trab.min_p)
                    d_cand = bloco_in[i + 1]
                    p_d = float(p_i[d_cand].item())
                    if q_probs_draft is not None and i < len(q_probs_draft):
                        q_i = q_probs_draft[i]
                        q_d = float(q_i[d_cand].item())
                        aceita_p = 1.0 if q_d <= 0.0 else min(1.0, p_d / q_d)
                    else:
                        q_i = None
                        aceita_p = p_d
                    if float(torch.rand((), device=self.device).item()) < aceita_p:
                        emitidos.append(d_cand)
                        vistos_loc.add(d_cand)
                    else:
                        if q_i is not None:
                            res_p = torch.clamp(p_i - q_i, min=0.0)
                            s_res = float(res_p.sum().item())
                            res_p = (res_p / s_res) if s_res > 1e-12 else p_i
                        else:
                            res_p = p_i.clone()
                            res_p[d_cand] = 0.0
                            s_res = float(res_p.sum().item())
                            res_p = (res_p / s_res) if s_res > 1e-12 else p_i
                        tok_corr = int(torch.multinomial(res_p, 1).item())
                        emitidos.append(tok_corr)
                        vistos_loc.add(tok_corr)
                        aceitou_tudo = False
                        break
                if aceitou_tudo:
                    l_last = logits_blk[T_blk - 1]
                    if trab.presence_penalty != 0.0 and vistos_loc:
                        idx_v = torch.tensor(list(vistos_loc), dtype=torch.long, device=self.device)
                        l_last = l_last.clone()
                        l_last.index_add_(
                            0, idx_v,
                            torch.full((len(vistos_loc),), -float(trab.presence_penalty), dtype=torch.float32, device=self.device),
                        )
                    p_last = self._probabilidades_de_logits(l_last, temperatura=trab.temperatura, top_p=trab.top_p, top_k=trab.top_k, min_p=trab.min_p)
                    emitidos.append(int(torch.multinomial(p_last, 1).item()))
            n_acc = min(len(emitidos), lim_passo)
            emitidos = emitidos[:n_acc]
            self._buf_spec_n_aceitos[0] = n_acc
            self._commit_gdp_spec_all(1, T_exec)

        if trab.parar_em_eos and self.tokenizador.eos_token_id in emitidos:
            idx_eos = emitidos.index(self.tokenizador.eos_token_id)
            emitidos = emitidos[: idx_eos + 1]
            n_acc = len(emitidos)

        pos_prev = trab.pos_cur
        if trab.usar_mtp:
            if origem_spec == "lookup":
                if trab.toks_acc_mtp and trab.h_acc_mtp is not None:
                    self._prefill_mtp_chunk(trab.toks_acc_mtp, trab.h_acc_mtp, trab.paginas, trab.pos_mtp_ini)
                if n_acc > 1:
                    self._prefill_mtp_chunk(emitidos[:-1], self._buf_h_final[: n_acc - 1], trab.paginas, pos_prev)
                trab.toks_acc_mtp = [emitidos[-1]]
                trab.h_acc_mtp = self._buf_h_final[n_acc - 1 : n_acc].clone()
                trab.pos_mtp_ini = pos_prev + n_acc - 1
            else:
                trab.toks_acc_mtp = list(emitidos)
                trab.h_acc_mtp = self._buf_h_final[:n_acc].clone()
                trab.pos_mtp_ini = pos_prev

        n_drafts_prop = max(0, min(T_blk, lim_passo) - 1)
        terminou_sp = self._publicar_passo_trabalho_m5(
            trab, emitidos, origem_spec, drafts_propostos=n_drafts_prop
        )
        self._talvez_salvar_ckpt_decode_passo_m5(
            trab,
            pos_prev=pos_prev,
            emitidos=emitidos,
            terminou=terminou_sp,
            b_lote=0,
            T_exec=T_exec,
            modo_spec_gdp=True,
        )
        if terminou_sp:
            self._finalizar_trabalho_m5(trab, ativos)

    def _verificar_bloco_estocastico_delta0_params(
        self,
        logits_vaga: torch.Tensor,
        bloco_toks: list[int],
        *,
        temperatura: float,
        top_p: float,
        top_k: int,
        min_p: float,
        presence_penalty: float,
        vistos: set[int] | None,
        parar_em_eos: bool,
        lim_passo: int,
    ) -> list[int]:
        """Executa verificação especulativa exata (`δ = 0` Leviathan ou greedy com `presence_penalty`) por parâmetros.

        @param logits_vaga Tensor FP32 `[T_spec, VOCAB_M5]` já validado como finito.
        @param bloco_toks Lista de `T_spec` tokens `[ancora, d1, ..., d_{T-1}]` avaliados pelo trunk.
        @param temperatura Temperatura de amostragem (`0.0` ou `> 0.0`).
        @param top_p Nucleus sampling (`<= 1.0`).
        @param top_k Top-K sampling (`<= 0` desativa).
        @param min_p Filtro relativo ao pico (`0.0` desativa).
        @param presence_penalty Penalidade de presença aditiva.
        @param vistos Conjunto de IDs já gerados na requisição (opcional).
        @param parar_em_eos Trunca imediatamente no primeiro `eos_token_id` quando True.
        @param lim_passo Máximo de tokens emitíveis neste passo.
        @return Lista não-vazia de `1..min(T_spec, lim_passo)` tokens aceitos/corrigidos.
        @llmdoc Garante fallback exato (`δ = 0`) quando `mk_m5_poda2_amostrar_leviathan_bf16` reporta
                overflow `err == 2` ou quando `presence_penalty != 0.0` / `min_p == 0.0`.
        """
        T_blk = len(bloco_toks)
        pp = float(presence_penalty)
        vistos_base = set(vistos) if vistos else set()
        idx_base: torch.Tensor | None = None
        vals_base: torch.Tensor | None = None
        if pp != 0.0 and vistos_base:
            idx_base = torch.tensor(list(vistos_base), dtype=torch.long, device=logits_vaga.device)
            vals_base = torch.full((idx_base.numel(),), -pp, dtype=torch.float32, device=logits_vaga.device)
        novos_vistos: set[int] = set()

        def _logits_com_pp(row_idx: int) -> torch.Tensor:
            l_row = logits_vaga[row_idx]
            if pp == 0.0 or (idx_base is None and not novos_vistos):
                return l_row
            l_mod = l_row.clone()
            if idx_base is not None and vals_base is not None:
                l_mod.index_add_(0, idx_base, vals_base)
            for tok_n in novos_vistos:
                l_mod[tok_n] -= pp
            return l_mod

        emitidos: list[int] = []
        if temperatura <= 0.0:
            for i in range(T_blk):
                tg_i = self._argmax_guloso_menor_id(_logits_com_pp(i))
                emitidos.append(tg_i)
                if tg_i not in vistos_base:
                    novos_vistos.add(tg_i)
                if i + 1 < T_blk and tg_i != bloco_toks[i + 1]:
                    break
        else:
            aceitou_tudo = True
            for i in range(T_blk - 1):
                p_i = self._probabilidades_de_logits(
                    _logits_com_pp(i), temperatura=temperatura, top_p=top_p, top_k=top_k, min_p=min_p,
                )
                d_cand = bloco_toks[i + 1]
                p_d = float(p_i[d_cand].item())
                if float(torch.rand((), device=logits_vaga.device).item()) < p_d:
                    emitidos.append(d_cand)
                    if d_cand not in vistos_base:
                        novos_vistos.add(d_cand)
                else:
                    res_p = p_i.clone()
                    res_p[d_cand] = 0.0
                    s_res = float(res_p.sum().item())
                    res_p = (res_p / s_res) if s_res > 1e-12 else p_i
                    tok_corr = int(torch.multinomial(res_p, 1).item())
                    emitidos.append(tok_corr)
                    if tok_corr not in vistos_base:
                        novos_vistos.add(tok_corr)
                    aceitou_tudo = False
                    break
            if aceitou_tudo:
                p_last = self._probabilidades_de_logits(
                    _logits_com_pp(T_blk - 1), temperatura=temperatura, top_p=top_p, top_k=top_k, min_p=min_p,
                )
                emitidos.append(int(torch.multinomial(p_last, 1).item()))

        n_acc = min(len(emitidos), lim_passo)
        emitidos = emitidos[:n_acc]
        if parar_em_eos and self.tokenizador.eos_token_id in emitidos:
            emitidos = emitidos[: emitidos.index(self.tokenizador.eos_token_id) + 1]
        return emitidos

    def _refazer_bloco_transbordado(
        self,
        trab: _TrabalhoM5,
        base: int,
        toks_gpu: list[int],
        errs: list[int],
        bloco: list[int],
        lim_passo: int,
        *,
        prefixo_aceito: int = 0,
    ) -> list[int]:
        """Refaz a verificação causal de uma vaga a partir da primeira linha transbordada (`err == 2`).

        @param trab Trabalho dono do bloco (sem `presence_penalty`, por ser elegível à GPU).
        @param base Primeira linha da vaga em `_buf_h_final`.
        @param toks_gpu Tokens que a GPU escolheu, válidos onde `errs == 0`.
        @param errs Situação de cada linha (`0` ou `2`).
        @param bloco Tokens de entrada `[ancora, d1, ...]` do bloco.
        @param lim_passo Máximo de tokens emitíveis neste passo.
        @param prefixo_aceito Quantidade de posições iniciais (`0..T-1`) já aceitas com `err == 0` na GPU antes do
                              primeiro `err == 2`.
        @return Tokens aceitos/corrigidos, de `1` a `min(len(bloco), lim_passo)`.
        @throws RuntimeError Se qualquer linha recalculada produzir logits não finitos.
        @llmdoc Preserva `bloco[1 : prefixo_aceito + 1]` já aceito com `δ = 0` na GPU e projeta `output_weight`
                apenas 1 linha por vez sob demanda a partir de `prefixo_aceito`, interrompendo imediatamente na
                primeira rejeição, em `lim_passo` ou no primeiro `eos_token_id` (quando `parar_em_eos`).
        """
        T = len(bloco)
        t_ini = max(0, min(int(prefixo_aceito), T, lim_passo))
        emitidos: list[int] = list(bloco[1 : t_ini + 1])
        eos_id = self.tokenizador.eos_token_id if trab.parar_em_eos else None
        if eos_id is not None and eos_id in emitidos:
            return emitidos[: emitidos.index(eos_id) + 1]
        if len(emitidos) >= lim_passo or t_ini >= T:
            return emitidos[:lim_passo]

        msg_ovf = "numerical fault: non-finite logits while redoing an overflowed spec block"
        if trab.temperatura <= 0.0:
            for t in range(t_ini, T):
                tok = toks_gpu[t]
                if errs[t] == 2:
                    logits_g = self._projetar_lm_head_f32_1linha(
                        self._buf_h_final[base + t : base + t + 1], msg_erro=msg_ovf,
                    )
                    tok = self._argmax_guloso_menor_id(logits_g)
                emitidos.append(tok)
                if len(emitidos) >= lim_passo or (eos_id is not None and tok == eos_id):
                    break
                if t + 1 < T and tok != bloco[t + 1]:
                    break
            return emitidos[:lim_passo]
        aceitou_tudo = True
        for t in range(t_ini, T - 1):
            logits_row = self._projetar_lm_head_f32_1linha(
                self._buf_h_final[base + t : base + t + 1], msg_erro=msg_ovf,
            )
            p_t = self._probabilidades_de_logits(
                logits_row,
                temperatura=trab.temperatura,
                top_p=trab.top_p,
                top_k=trab.top_k,
                min_p=trab.min_p,
            )
            d_cand = bloco[t + 1]
            p_d = float(p_t[d_cand].item())
            if float(torch.rand((), device=logits_row.device).item()) < p_d:
                emitidos.append(d_cand)
                if len(emitidos) >= lim_passo or (eos_id is not None and d_cand == eos_id):
                    aceitou_tudo = False
                    break
            else:
                res_p = p_t.clone()
                res_p[d_cand] = 0.0
                s_res = float(res_p.sum().item())
                res_p = (res_p / s_res) if s_res > 1e-12 else p_t
                tok_corr = int(torch.multinomial(res_p, 1).item())
                emitidos.append(tok_corr)
                aceitou_tudo = False
                break
        if aceitou_tudo and len(emitidos) < lim_passo:
            logits_last = self._projetar_lm_head_f32_1linha(
                self._buf_h_final[base + T - 1 : base + T], msg_erro=msg_ovf,
            )
            p_last = self._probabilidades_de_logits(
                logits_last,
                temperatura=trab.temperatura,
                top_p=trab.top_p,
                top_k=trab.top_k,
                min_p=trab.min_p,
            )
            emitidos.append(int(torch.multinomial(p_last, 1).item()))
        emitidos = emitidos[:lim_passo]
        if eos_id is not None and eos_id in emitidos:
            emitidos = emitidos[: emitidos.index(eos_id) + 1]
        return emitidos

    def _verificar_bloco_estocastico_delta0(
        self,
        logits_vaga: torch.Tensor,
        bloco_toks: list[int],
        trab: _TrabalhoM5,
        lim_passo: int,
    ) -> list[int]:
        """Executa verificação especulativa exata (`δ = 0` Leviathan ou greedy com `presence_penalty`) para 1 vaga.

        @param logits_vaga Tensor FP32 `[T_spec, VOCAB_M5]` já validado como finito.
        @param bloco_toks Lista de `T_spec` tokens `[ancora, d1, ..., d_{T-1}]` avaliados pelo trunk.
        @param trab Trabalho com parâmetros de amostragem (`temperatura`, `top_p`, `top_k`, `presence_penalty`, `vistos`).
        @param lim_passo Máximo de tokens emitíveis nesta vaga neste passo.
        @return Lista não-vazia de `1..min(T_spec, lim_passo)` tokens aceitos/corrigidos.
        @llmdoc Delega a `_verificar_bloco_estocastico_delta0_params` preservando a assinatura usada pelo scheduler e testes.
        """
        return self._verificar_bloco_estocastico_delta0_params(
            logits_vaga,
            bloco_toks,
            temperatura=trab.temperatura,
            top_p=trab.top_p,
            top_k=trab.top_k,
            min_p=trab.min_p,
            presence_penalty=trab.presence_penalty,
            vistos=trab.vistos,
            parar_em_eos=trab.parar_em_eos,
            lim_passo=lim_passo,
        )

    def _executar_passo_decode_lote_m5(self, ativos: list[_TrabalhoM5]) -> None:
        """Executa 1 passo de Continuous Batching real (`B = 2..vagas`) via Batch MTP (`T=4`/`T=2`) ou Batch `T=1`.

        @param ativos Lista de `B >= 2` trabalhos ativos.
        @return None
        @llmdoc Em lotes greedy ou estocásticos elegíveis (`T > 0 / min_p`, `presence_penalty == 0`) com MTP,
                usa Batch MTP assíncrono em HIP Graph + `_voo_m5` duplo-buffer (`δ = 0`); em lotes com
                `presence_penalty != 0` ou `min_p == 0`, usa o fallback exato `F.linear` + Leviathan `δ = 0`.
        """
        B = len(ativos)
        mudou_lote = self._sincronizar_lote_gpu_m5(ativos)

        lim_passos: list[int] = []
        for trab in ativos:
            cap_pags = len(trab.paginas) * self.tam_pagina
            lim_b = min(trab.max_tokens - len(trab.gerados), self.contexto_maximo - trab.pos_cur, cap_pags - trab.pos_cur)
            lim_passos.append(lim_b)

        # Verifica elegibilidade para Batch MTP (`T=4` até `_batch_mtp3_max_b`, senão `T=2`)
        todos_poda2_mtp = all(
            self._elegivel_poda2_gpu_m5(t) and t.usar_mtp and t.h_acc_mtp is not None for t in ativos
        )
        todos_estoc_mtp = (
            not todos_poda2_mtp
            and all(t.usar_mtp and t.h_acc_mtp is not None for t in ativos)
        )
        T_spec = self._escolher_t_lote_m5(B)
        pode_batch_mtp_poda2 = (
            todos_poda2_mtp
            and T_spec > 1
            and all(lim_b >= T_spec for lim_b in lim_passos)
        )
        pode_batch_mtp_estoc = (
            todos_estoc_mtp
            and T_spec > 1
            and all(lim_b >= T_spec for lim_b in lim_passos)
        )

        if pode_batch_mtp_poda2 or pode_batch_mtp_estoc:
            M_spec = B * T_spec
            if mudou_lote or not self._lote_em_mtp or self._lote_t_spec_ativo != T_spec:
                # Semeia estado MTP em lote preservando invariante causal exata
                self._buf_h_final[:M_spec].zero_()
                self._buf_spec_emit[:M_spec].zero_()
                for b, trab in enumerate(ativos):
                    assert trab.h_acc_mtp is not None
                    if len(trab.toks_acc_mtp) > 1:
                        self._prefill_mtp_chunk(
                            trab.toks_acc_mtp[:-1], trab.h_acc_mtp[:-1], trab.paginas, trab.pos_mtp_ini
                        )
                        trab.toks_acc_mtp = [trab.gerados[-1]]
                        trab.h_acc_mtp = trab.h_acc_mtp[-1:].clone()
                        trab.pos_mtp_ini = trab.pos_cur - 1
                    self._buf_h_final[b * T_spec : b * T_spec + 1].copy_(trab.h_acc_mtp)
                    self._buf_spec_emit[b * T_spec] = trab.gerados[-1]
                    self._buf_spec_n_aceitos[b] = 1
                    self._buf_pos_base_host[b] = max(0, trab.pos_cur - 1)
                self._buf_pos_base[:B].copy_(self._buf_pos_base_host[:B], non_blocking=True)
                self._lote_em_mtp = True
                self._lote_t_spec_ativo = T_spec

            max_p_passo = max(t.pos_cur for t in ativos) + T_spec
            if pode_batch_mtp_poda2:
                self._lancar_batch_mtp_async_m5(ativos, T_spec, lim_passos, max_p_passo)
                return

            # Batch MTP Estocástico Leviathan δ=0 (presence_penalty != 0 ou min_p == 0) sobre HIP Graphs!
            self._tok_to_req_zerado = False
            cap_cur = self._bucket_ctx_grafo(max_p_passo + 2)
            if cap_cur > 0:
                self._obter_ou_capturar_grafo_mtp_batch(B, T_spec, ctx_cap=cap_cur).replay()
                self._obter_ou_capturar_grafo_decode(
                    B, False, ctx_cap=cap_cur, T=T_spec, modo_spec_gdp=True,
                ).replay()
            else:
                self._mtp_batch_chain_em_buffers(B, T_spec, max_seq_len=max_p_passo)
                self._passo_decode_em_buffers(
                    B, False, max_seq_len=max_p_passo, T=T_spec,
                    modo_spec_gdp=True,
                )

            logits_blk = self._projetar_lm_head_f32_linhas(self._buf_h_final[:M_spec])
            finitos = torch.isfinite(logits_blk).view(B, -1).all(dim=1).tolist()
            errs_chain = [int(x) for x in self._buf_mtp_chain_err[:B].tolist()]
            falhas = {
                b: RuntimeError(f"numerical fault in stochastic batch MTP slot={b}: finite_logits={finitos[b]} err={ec}")
                for b, ec in enumerate(errs_chain)
                if not finitos[b] or ec not in (0, 2)
            }
            bloco_gpu = [int(x) for x in self._buf_tok_in[:M_spec].tolist()]

            na_list: list[int] = [1] * B
            emit_flat: list[int] = [0] * M_spec
            em_por_vaga: list[list[int]] = []
            pos_prevs: list[int] = []
            for b, trab in enumerate(ativos):
                base = b * T_spec
                pos_prevs.append(trab.pos_cur)
                if b in falhas:
                    em_por_vaga.append([])
                    continue
                emit_b = self._verificar_bloco_estocastico_delta0(
                    logits_blk[base : base + T_spec],
                    bloco_gpu[base : base + T_spec],
                    trab,
                    lim_passos[b],
                )
                n_acc_b = len(emit_b)
                na_list[b] = n_acc_b
                emit_flat[base : base + n_acc_b] = emit_b
                em_por_vaga.append(emit_b)

            self._buf_spec_n_aceitos[:B].copy_(torch.tensor(na_list, dtype=torch.int32, device=self.device))
            self._buf_spec_emit[:M_spec].copy_(torch.tensor(emit_flat, dtype=torch.int32, device=self.device))
            self._buf_pos_base[:B].copy_(self._buf_pos_cur_dev[:B])
            self._commit_gdp_spec_all(B, T_spec)

            origem_lote = f"mtp{T_spec - 1}"
            aceitos_ok = [n for b, n in enumerate(na_list) if b not in falhas]
            self._atualizar_politica_t_lote_b5(len(aceitos_ok), T_spec, aceitos_ok)
            finalizados_est: list[_TrabalhoM5] = []
            falhos_est = [(ativos[b], exc_b) for b, exc_b in falhas.items()]
            for b, trab in enumerate(ativos):
                if b in falhas:
                    continue
                base = b * T_spec
                emit_b = em_por_vaga[b]
                n_acc_b = len(emit_b)
                trab.toks_acc_mtp = list(emit_b)
                trab.h_acc_mtp = self._buf_h_final[base : base + n_acc_b].clone()
                trab.pos_mtp_ini = pos_prevs[b]
                terminou_est = self._publicar_passo_trabalho_m5(trab, emit_b, origem_lote)
                if self._talvez_salvar_ckpt_decode_passo_m5(
                    trab,
                    pos_prev=pos_prevs[b],
                    emitidos=emit_b,
                    terminou=terminou_est,
                    b_lote=b,
                    T_exec=T_spec,
                    modo_spec_gdp=True,
                ):
                    self._lote_em_mtp = False
                if terminou_est:
                    finalizados_est.append(trab)
            for fin in finalizados_est:
                self._finalizar_trabalho_m5(fin, ativos)
            for trab_f, exc_f in falhos_est:
                self._finalizar_trabalho_m5(trab_f, ativos, erro=exc_f)
            return

        # Caminho Batch T=1 (greedy, estocástico GPU PODA2 `T > 0 / min_p`, ou fallback exato `F.linear`)
        self._lote_em_mtp = False
        self._tok_to_req_zerado = False
        todos_poda2_t1 = all(self._elegivel_poda2_gpu_m5(t) for t in ativos)
        for b, trab in enumerate(ativos):
            self._buf_tok_to_req[b] = b
            p = min(trab.pos_cur, len(trab.paginas) * self.tam_pagina - 1)
            self._buf_meta_tok_host[b] = trab.gerados[-1]
            self._buf_meta_kv_host[b] = trab.paginas[p // self.tam_pagina] * self.tam_pagina + (p % self.tam_pagina)
            self._buf_meta_sl_host[b] = p + 1
        self._buf_tok_in[:B].copy_(self._buf_meta_tok_host[:B], non_blocking=True)
        self._buf_kv_slot_map[:B].copy_(self._buf_meta_kv_host[:B], non_blocking=True)
        self._buf_seq_lens[:B].copy_(self._buf_meta_sl_host[:B], non_blocking=True)
        if todos_poda2_t1:
            self._preencher_params_lote_gpu_m5(ativos)

        max_p = max(t.pos_cur for t in ativos) + 1
        cap_cur = self._bucket_ctx_grafo(max_p)
        if cap_cur > 0:
            self._obter_ou_capturar_grafo_decode(
                B, todos_poda2_t1, ctx_cap=cap_cur, T=1,
            ).replay()
        else:
            self._passo_decode_em_buffers(
                B, todos_poda2_t1, max_seq_len=max_p, T=1,
            )

        if todos_poda2_t1:
            pp = self._pp_prox
            self._pp_prox = 1 - pp
            self._buf_poda_host_pp[pp].copy_(self._buf_poda_tok_err, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream())
            self._voo_m5 = _VooM5(
                modo="batch_t1",
                pp_idx=pp,
                trabalhos=list(ativos),
                T_exec=1,
                lim_passos=lim_passos,
                evento=ev,
                origens=["none" for _ in range(B)],
                passo_t0=time.perf_counter(),
            )
            return

        logits_b = self._projetar_lm_head_f32_linhas(self._buf_h_final[:B])
        finitos_t1 = torch.isfinite(logits_b).all(dim=1).tolist()
        finalizados: list[_TrabalhoM5] = []
        falhos: list[_TrabalhoM5] = []
        for b, trab in enumerate(ativos):
            if not finitos_t1[b]:
                falhos.append(trab)
                continue
            pos_prev = trab.pos_cur
            l_b = logits_b[b]
            if trab.presence_penalty != 0.0 and trab.vistos:
                idx_v = torch.tensor(list(trab.vistos), dtype=torch.long, device=self.device)
                l_b = l_b.clone()
                l_b.index_add_(
                    0, idx_v,
                    torch.full((len(trab.vistos),), -float(trab.presence_penalty), dtype=torch.float32, device=self.device),
                )
            if trab.temperatura <= 0.0:
                nxt = self._argmax_guloso_menor_id(l_b)
            else:
                p_b = self._probabilidades_de_logits(l_b, temperatura=trab.temperatura, top_p=trab.top_p, top_k=trab.top_k, min_p=trab.min_p)
                nxt = int(torch.multinomial(p_b, 1).item())
            if trab.usar_mtp:
                if trab.toks_acc_mtp and trab.h_acc_mtp is not None:
                    self._prefill_mtp_chunk(trab.toks_acc_mtp, trab.h_acc_mtp, trab.paginas, trab.pos_mtp_ini)
                trab.toks_acc_mtp = [nxt]
                trab.h_acc_mtp = self._buf_h_final[b : b + 1].clone()
                trab.pos_mtp_ini = pos_prev
            terminou_bt1 = self._publicar_passo_trabalho_m5(trab, [nxt], "none")
            self._talvez_salvar_ckpt_decode_passo_m5(
                trab,
                pos_prev=pos_prev,
                emitidos=[nxt],
                terminou=terminou_bt1,
                b_lote=b,
                T_exec=1,
                modo_spec_gdp=False,
            )
            if terminou_bt1:
                finalizados.append(trab)
        for fin in finalizados:
            self._finalizar_trabalho_m5(fin, ativos)
        for trab_f in falhos:
            self._finalizar_trabalho_m5(
                trab_f, ativos, erro=RuntimeError("numerical fault: non-finite logits in continuous batch lm_head")
            )

    def _executar_passo_com_controle_m5(self, ativos: list[_TrabalhoM5], unicas: list[_TrabalhoM5]) -> None:
        """Executa 1 passo quando ao menos uma vaga tem de passar pelo controle de saída.

        @param ativos Lista mutável de trabalhos ativos; os que terminarem saem dela.
        @param unicas Vagas de `ativos` que andam 1 token, escolhido pelo controle.
        @return None
        @llmdoc As outras vagas andam primeiro, num lote só delas e pelo caminho de sempre (MTP, Lookup ou `T=1`). Assim
                nenhuma vaga comum muda de caminho por causa de um pedido controlado. O passo delas é drenado aqui
                mesmo, sem overlap, porque os dois lotes usam os mesmos buffers.
                Pedido com semente anda em um passo só dele: o tamanho do lote muda o arredondamento da multiplicação que dá os
                logits, e a posição da vaga mais longa escolhe o grafo de todas. As outras controladas andam juntas.
        """
        outras = [t for t in ativos if t not in unicas]
        try:
            if len(outras) == 1:
                self._executar_passo_decode_b1_m5(outras[0], outras)
            elif outras:
                self._executar_passo_decode_lote_m5(outras)
            for fin in self._drenar_voo_m5(outras):
                self._finalizar_trabalho_m5(fin, outras)
            for grupo in ([t] for t in unicas if t.passo_sozinho):
                self._executar_passo_unico_m5(grupo)
            if juntas := [t for t in unicas if not t.passo_sozinho]:
                self._executar_passo_unico_m5(juntas)
        finally:
            ativos[:] = [t for t in ativos if not t.concluido]

    def _executar_passo_unico_m5(self, unicas: list[_TrabalhoM5]) -> None:
        """Anda 1 token em cada vaga de `unicas`, com a linha completa de logits exatos e sem rascunho.

        @param unicas Lista mutável de `1..vagas` trabalhos com `controle`; os que terminarem saem dela.
        @return None
        @llmdoc Usa o grafo `T=1` gravado na carga, que inclui a CABECA-PODA; o token que ela escolhe é ignorado. O estado
                do MTP e do Lookup fica como o de um passo `T=1` comum, para a vaga que volta ao caminho rápido depois
                do raciocínio. A falha do controle encerra só o pedido dele.
        """
        B = len(unicas)
        self._sincronizar_lote_gpu_m5(unicas)
        self._lote_em_mtp = False
        self._tok_to_req_zerado = False
        for b, trab in enumerate(unicas):
            p = trab.pos_cur
            self._buf_tok_to_req[b] = b
            self._buf_meta_tok_host[b] = trab.gerados[-1]
            self._buf_meta_kv_host[b] = trab.paginas[p // self.tam_pagina] * self.tam_pagina + (p % self.tam_pagina)
            self._buf_meta_sl_host[b] = p + 1
        self._buf_tok_in[:B].copy_(self._buf_meta_tok_host[:B], non_blocking=True)
        self._buf_kv_slot_map[:B].copy_(self._buf_meta_kv_host[:B], non_blocking=True)
        self._buf_seq_lens[:B].copy_(self._buf_meta_sl_host[:B], non_blocking=True)
        usar_poda_grafo = bool(getattr(self, "usar_poda2", True)) and getattr(self, "poda_w_i8", None) is not None
        max_p = max(t.pos_cur for t in unicas) + 1
        cap_cur = self._bucket_ctx_grafo(max_p)
        if cap_cur > 0:
            self._obter_ou_capturar_grafo_decode(B, usar_poda_grafo, ctx_cap=cap_cur).replay()
        else:
            self._passo_decode_em_buffers(B, usar_poda_grafo, max_seq_len=max_p)

        logits = self._projetar_lm_head_f32_linhas(self._buf_h_final[:B])
        for b, trab in enumerate(list(unicas)):
            pos_prev = trab.pos_cur
            try:
                token = self._escolher_controlado_m5(trab, logits[b])
            except Exception as exc:
                self._finalizar_trabalho_m5(trab, unicas, erro=exc)
                continue
            if trab.usar_mtp:
                if trab.toks_acc_mtp and trab.h_acc_mtp is not None:
                    self._prefill_mtp_chunk(trab.toks_acc_mtp, trab.h_acc_mtp, trab.paginas, trab.pos_mtp_ini)
                trab.toks_acc_mtp = [token]
                trab.h_acc_mtp = self._buf_h_final[b : b + 1].clone()
                trab.pos_mtp_ini = pos_prev
            terminou = self._publicar_passo_trabalho_m5(trab, [token], "none")
            trab.tokens_observados = len(trab.gerados)
            self._talvez_salvar_ckpt_decode_passo_m5(
                trab,
                pos_prev=pos_prev,
                emitidos=[token],
                terminou=terminou,
                b_lote=b,
                T_exec=1,
                modo_spec_gdp=False,
            )
            if terminou:
                self._finalizar_trabalho_m5(trab, unicas)

    @torch.no_grad()
    def _loop_escalonador_m5(self) -> None:
        """Thread GPU única de Continuous Batching nativo + prefill preemptivo + Overlap Host-GPU duplo-buffer.

        @return None
        @llmdoc Agrupa requisições concorrentes em `B = 1..vagas` sem bloquear a GPU em sockets lentos,
                intercala prefills longos em chunks `<= 2048` com rajadas de decode (usando `8192` / `_prefill_chunk_max` ociosa)
                e drena limpo no encerramento do motor (`fechar()`), sem jamais silenciar erro fatal (A2).
        """
        ativos: list[_TrabalhoM5] = []
        prefill_em_curso: _PrefillEmCursoM5 | None = None
        furafila_curtos = 0
        ultrapassagens_topo: tuple[int, int] = (0, 0)
        passos_desde_prefill = 0
        PASSOS_DECODE_POR_CHUNK = 4

        def _finalizar_seguro(
            trab_fin: _TrabalhoM5,
            *,
            erro_fin: BaseException | None = None,
        ) -> None:
            try:
                self._finalizar_trabalho_m5(trab_fin, ativos, erro=erro_fin)
            except Exception as exc_fin_local:
                print(
                    f"[mistral5] Error finalizing req_id={getattr(trab_fin, 'req_id', '?')}: "
                    f"{type(exc_fin_local).__name__}: {exc_fin_local}",
                    flush=True,
                )
                if trab_fin in ativos:
                    ativos.remove(trab_fin)
                try:
                    trab_fin.concluido = True
                    trab_fin.fila_saida.put_nowait({
                        "tipo": "erro_interno",
                        "erro": f"{type(exc_fin_local).__name__}: {exc_fin_local}",
                    })
                    trab_fin.fila_saida.put_nowait(None)
                except Exception:
                    pass

        try:
            sonda_gpu_ociosa = getattr(self, "_sonda_gpu_ociosa", None) or SondaFilaGPUOciosa()
            while True:
                # 1) Aguarda trabalho quando completamente ocioso
                if not ativos and prefill_em_curso is None and self._voo_m5 is None:
                    rodar_sonda_ociosa = False
                    with self._cond_escalonador:
                        espera_s = ESPERA_OCIOSO_S
                        while not self._fila_trabalhos and not self._fechado:
                            if not self._cond_escalonador.wait(timeout=espera_s):
                                cresceu_ocioso = self._cache_tier2.crescer_no_ocioso()
                                espera_s = 0.001 if cresceu_ocioso else 0.2
                                if not cresceu_ocioso and sonda_gpu_ociosa.vencida(
                                    getattr(self, "_ao_erro_gpu_fatal", None)
                                ):
                                    rodar_sonda_ociosa = True
                                    break
                        if self._fechado and not self._fila_trabalhos:
                            break
                        if self._fila_trabalhos:
                            rodar_sonda_ociosa = False
                    if rodar_sonda_ociosa:
                        with self._lock:
                            if not ativos and prefill_em_curso is None and self._voo_m5 is None and not self._fechado:
                                sonda_gpu_ociosa.executar(torch, getattr(self, "_ao_erro_gpu_fatal", None))
                        continue
                sonda_gpu_ociosa.marcar_atividade()

                if self._fechado:
                    with self._lock:
                        if self._voo_m5 is not None:
                            try:
                                self._drenar_voo_m5(ativos, capturar_mtp_saida=False)
                            except Exception:
                                self._voo_m5 = None
                        err_fech = RuntimeError("MotorMistral5MI350 is closed")
                        if prefill_em_curso is not None:
                            _finalizar_seguro(prefill_em_curso.trabalho, erro_fin=err_fech)
                            prefill_em_curso = None
                        for t_rest in list(ativos):
                            _finalizar_seguro(t_rest, erro_fin=err_fech)
                    break

                # 2) Verifica se há admissão viável ou chunk preemptivo pendente
                with self._lock:
                    tem_vaga_livre = bool(self._vagas_livres)
                    max_pags_snap = len(self._paginas_livres) if ativos else None
                with self._cond_escalonador:
                    tem_cand_admissivel = self._tem_candidato_admissivel_locked(
                        max_pags_snap,
                        ultrapassagens_topo,
                    )
                pode_admitir = (
                    prefill_em_curso is None
                    and tem_cand_admissivel
                    and tem_vaga_livre
                    and len(ativos) < self.vagas
                    and not self._fechado
                )
                precisa_preempt = (prefill_em_curso is not None or pode_admitir) and (
                    not ativos or passos_desde_prefill >= PASSOS_DECODE_POR_CHUNK
                )

                with self._lock:
                    # 3) Overlap Host-GPU duplo-buffer: se há passo em voo e nenhuma interrupção, relança N+1 antes de publicar N!
                    if self._voo_m5 is not None:
                        try:
                            relancou, _ = self._tentar_overlap_passo_seguinte_m5(
                                ativos,
                                # Relançar aceita até dois blocos antes da próxima conferência do orçamento de raciocínio
                                pode_continuar_lote=(
                                    not precisa_preempt
                                    and not self._fechado
                                    and not (
                                        self._ha_controle
                                        and self._vagas_em_passo_unico_m5(ativos, 2 * self._max_t_spec)
                                    )
                                ),
                            )
                        except Exception as exc:
                            self._voo_m5 = None
                            for t_err in list(ativos):
                                _finalizar_seguro(t_err, erro_fin=exc)
                            continue
                        if relancou:
                            passos_desde_prefill += 1
                            continue
                        try:
                            finalizados = self._drenar_voo_m5(ativos, capturar_mtp_saida=True)
                        except Exception as exc:
                            for t_err in list(ativos):
                                _finalizar_seguro(t_err, erro_fin=exc)
                            continue
                        for fin in finalizados:
                            _finalizar_seguro(fin)
                        passos_desde_prefill += 1
                    # Remove eventuais cancelados antes do próximo passo
                    for t_c in [t for t in ativos if t.cancelado.is_set()]:
                        _finalizar_seguro(t_c)

                    # 4) Admissão em lote: quando há pedidos aguardando com vaga livre, forma o lote completo
                    #    imediatamente para prefills curtos/quentes (<= 512 tokens restantes), evitando 7 capturas
                    #    escalonadas de HIP Graph (B=2,3,4,5,6,7,8) em rajadas concorrentes!
                    while (
                        prefill_em_curso is None
                        and len(ativos) < self.vagas
                        and not self._fechado
                    ):
                        with self._lock:
                            if not self._vagas_livres:
                                break
                            max_pags_adm = len(self._paginas_livres) if ativos else None
                        if ativos and passos_desde_prefill < PASSOS_DECODE_POR_CHUNK:
                            with self._cond_escalonador:
                                if not self._tem_candidato_admissivel_locked(max_pags_adm, ultrapassagens_topo):
                                    tem_curto_elegivel = False
                                else:
                                    tem_curto_elegivel = any(
                                        (not t.cancelado.is_set())
                                        and len(t.ids_entrada) <= 1024
                                        and (max_pags_adm is None or self._paginas_necessarias_trab(t) <= max_pags_adm)
                                        for t in self._fila_trabalhos
                                    )
                            if not tem_curto_elegivel:
                                break
                        with self._cond_escalonador:
                            prox_trab, furafila_curtos, ultrapassagens_topo = self._escolher_proximo_trabalho_locked(
                                furafila_curtos,
                                max_paginas=max_pags_adm,
                                ultrapassagens_topo=ultrapassagens_topo,
                            )
                        if prox_trab is None:
                            break
                        status_adm, pf_novo = self._iniciar_admissao_m5(prox_trab, ativos)
                        if status_adm == "adiar":
                            # A6/A9: devolve o trabalho ao início da fila para admissão assim que vaga/páginas liberarem.
                            with self._cond_escalonador:
                                self._fila_trabalhos.appendleft(prox_trab)
                            break
                        if status_adm != "ok" or pf_novo is None:
                            continue
                        rem_toks = len(pf_novo.trabalho.ids_entrada) - pf_novo.pos
                        if rem_toks <= 512:
                            # Prefill curto/quente: conclui no ato e tenta admitir o próximo da rajada no mesmo lote!
                            while not self._avancar_prefill_chunk_m5(pf_novo, ativos):
                                pass
                            passos_desde_prefill = 0
                            continue
                        prefill_em_curso = pf_novo
                        break

                    # 5) Executa 1 chunk de prefill longo (8192 / _prefill_chunk_max ocioso; <= 2048 preemptivo quando há `ativos`)
                    #    Antes dele entram os pedidos curtos que chegaram desde o chunk anterior.
                    if prefill_em_curso is not None and (not ativos or passos_desde_prefill >= PASSOS_DECODE_POR_CHUNK):
                        self._admitir_curtos_entre_chunks_m5(prefill_em_curso, ativos)
                        concluiu_pf = self._avancar_prefill_chunk_m5(prefill_em_curso, ativos)
                        if concluiu_pf:
                            prefill_em_curso = None
                        passos_desde_prefill = 0
                        if not ativos:
                            continue

                    # 6) Executa 1 passo de decode (`B = 1` ou Continuous Batching `B = 2..vagas`)
                    if ativos:
                        try:
                            unicas: list[_TrabalhoM5] = []
                            if self._ha_controle:
                                self._ha_controle = any(t.controle is not None for t in ativos)
                                unicas = self._vagas_em_passo_unico_m5(ativos, self._max_t_spec)
                            if unicas:
                                self._executar_passo_com_controle_m5(ativos, unicas)
                            elif len(ativos) == 1:
                                self._executar_passo_decode_b1_m5(ativos[0], ativos)
                            else:
                                self._executar_passo_decode_lote_m5(ativos)
                            if self._voo_m5 is None:
                                # A2: passos síncronos (T>0, Lookup, Batch MTP estocástico) também avançam a janela de preempção.
                                passos_desde_prefill += 1
                        except Exception as exc:
                            self._voo_m5 = None
                            for t_err in list(ativos):
                                _finalizar_seguro(t_err, erro_fin=exc)

            # Drenagem limpa de encerramento
            with self._cond_escalonador:
                while self._fila_trabalhos:
                    rest = self._fila_trabalhos.popleft()
                    try:
                        rest.fila_saida.put_nowait({"tipo": "erro_interno", "exc": RuntimeError("MotorMistral5MI350 is closed")})
                        rest.fila_saida.put_nowait(None)
                    except Exception:
                        pass
        except BaseException as exc_fatal:
            self._erro_fatal_escalonador = exc_fatal
            self._fechado = True
            self._voo_m5 = None
            msg_fatal = f"{type(exc_fatal).__name__}: {exc_fatal}"
            print(f"[mistral5] FATAL scheduler error: {msg_fatal}", flush=True)

            trabs_notificar: list[_TrabalhoM5] = []
            vistos_ids: set[int] = set()
            if prefill_em_curso is not None:
                t_pf = prefill_em_curso.trabalho
                prefill_em_curso = None
                if id(t_pf) not in vistos_ids:
                    vistos_ids.add(id(t_pf))
                    trabs_notificar.append(t_pf)
            for t_at in list(ativos):
                if id(t_at) not in vistos_ids:
                    vistos_ids.add(id(t_at))
                    trabs_notificar.append(t_at)
            ativos.clear()
            try:
                with self._cond_escalonador:
                    while self._fila_trabalhos:
                        t_q = self._fila_trabalhos.popleft()
                        if id(t_q) not in vistos_ids:
                            vistos_ids.add(id(t_q))
                            trabs_notificar.append(t_q)
            except Exception:
                pass

            for t_f in trabs_notificar:
                try:
                    if not t_f.concluido:
                        t_f.concluido = True
                        t_f.fila_saida.put_nowait({"tipo": "erro_interno", "erro": msg_fatal})
                        t_f.fila_saida.put_nowait(None)
                except Exception:
                    pass
                try:
                    pags_f = t_f.paginas
                    t_f.paginas = []
                    t_f.bt_gpu = None
                    t_f.h_acc_mtp = None
                    vaga_f = t_f.vaga
                    t_f.vaga = -1
                    if vaga_f >= 0:
                        self._definir_pos_vaga(vaga_f, 0)
                        self._ev_kv_tier2_por_vaga.pop(vaga_f, None)
                    if pags_f:
                        self._liberar_paginas_seq(pags_f)
                    if vaga_f >= 0:
                        self._liberar_vaga(vaga_f)
                except Exception:
                    pass

            try:
                with self._cond_escalonador:
                    self._cond_escalonador.notify_all()
            except Exception:
                pass
            notificar_se_erro_gpu_fatal(self, exc_fatal)

    def gerar_streaming_requisicao(
        self,
        requisicao: dict[str, Any],
        *,
        midias: Any | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Processa uma requisição NDJSON do `worker_daemon.py` emitindo deltas incrementais em tempo real.

        @param requisicao Dicionário IPC (`mensagens` ou `ids_entrada`, `sistema`, `prefixo_forcado`,
               `max_tokens`, `temperatura`, `stop`/`parar`, `ferramentas`, etc.). Também aceita `prompt_cru`, `sufixo`,
               `ignorar_eos`, `usar_cache` e os campos de `ControleSaida.do_pedido`.
        @param midias Lista opcional de imagens e PDFs, na ordem das partes `image` e `pdf` das mensagens. Vídeo, áudio e
               mídia junto de prompt cru são recusados com `pedido_invalido=True`.
        @return Iterador de eventos `{tipo: 'inicio'|'logprobs'|'raciocinio'|'texto'|'chamada'|'fim'|'erro', ...}`.
        @llmdoc Emite motivos exclusivamente no contrato `MOTIVOS_FIM` (`fim_turno`, `max_tokens`, `parada`, `chamada`),
                decodifica UTF-8 com segurança via `_decodificar_seguro_utf8` (A17), parseia chamadas nativas
                Tekken (`[TOOL_CALLS]`, `[CALL_ID]`, `[ARGS]`, A14) e preserva métricas reais em `parada` (A18).
        """
        midias_req = midias if midias is not None else (requisicao.get("midias") or None)
        if midias_req and self._visao is None:
            yield {
                "tipo": "erro",
                "mensagem": "Mistral5-Flash-422B was loaded without its vision encoder: media inputs are not supported",
                "pedido_invalido": True,
            }
            return

        sistema = str(requisicao.get("sistema") or "")
        prefixo_forcado = str(requisicao.get("prefixo_forcado") or "")

        sufixo = requisicao.get("sufixo")
        eh_cru = requisicao.get("prompt_cru") is not None or sufixo is not None

        try:
            for campo, nome in (("ignorar_eos", "ignore_eos"), ("usar_cache", "cache_prompt")):
                if not isinstance(requisicao.get(campo), (bool, type(None))):
                    raise ValueError(f"{nome} must be a boolean")
            if midias_req and (eh_cru or requisicao.get("ids_entrada")):
                raise ValueError("Media inputs need chat messages, not a raw prompt")
            midias_prontas = self._preparador_midias.preparar(midias_req) if midias_req else None
            if eh_cru:
                ids_in = self._codificar_prompt_cru(requisicao.get("prompt_cru"), sufixo)
            elif "ids_entrada" in requisicao and requisicao["ids_entrada"]:
                ids_in = [int(x) for x in requisicao["ids_entrada"]]
            else:
                msgs = requisicao.get("mensagens") or []
                vt = requisicao.get("variaveis_template") or {}
                ids_in = self.formatar_prompt_ids(
                    msgs,
                    sistema=sistema,
                    variaveis_template=vt,
                    ferramentas=requisicao.get("ferramentas"),
                    prefixo_forcado=prefixo_forcado,
                    formato_resposta=requisicao.get("formato_resposta"),
                    grades_midias=(
                        [[(im.linhas, im.colunas) for im in m] for m in midias_prontas] if midias_prontas else None
                    ),
                )
            imagens = ImagensPromptMistral(ids_in, [im for m in midias_prontas for im in m]) if midias_prontas else None
        except ValueError as exc:
            yield {"tipo": "erro", "mensagem": str(exc), "pedido_invalido": True}
            return

        if not ids_in:
            yield {
                "tipo": "erro",
                "mensagem": "Prompt cannot be empty after tokenization",
                "pedido_invalido": True,
            }
            return

        if len(ids_in) >= self.contexto_maximo:
            yield {
                "tipo": "erro",
                "mensagem": f"Prompt ({len(ids_in)} tokens) exceeds maximum context ({self.contexto_maximo})",
                "pedido_invalido": True,
            }
            return

        max_tokens_bruto = requisicao.get("max_tokens")
        max_tokens = 16384 if max_tokens_bruto is None else int(max_tokens_bruto)
        if max_tokens < 0:
            yield {
                "tipo": "erro",
                "mensagem": f"max_tokens must be >= 0, got {max_tokens}",
                "pedido_invalido": True,
            }
            return
        max_tokens = min(max_tokens, self.contexto_maximo - len(ids_in))

        temperatura = float(requisicao.get("temperatura") if requisicao.get("temperatura") is not None else 1.0)
        top_p = float(requisicao.get("top_p") if requisicao.get("top_p") is not None else 1.0)
        top_k = int(requisicao.get("top_k") or 0)
        min_p = float(requisicao.get("min_p") if requisicao.get("min_p") is not None else 0.005)
        presence_penalty = float(requisicao.get("presence_penalty") or 0.0)
        stops = [str(s) for s in (requisicao.get("stop") or requisicao.get("parar") or []) if s]
        max_stop_len = max((len(s) for s in stops), default=0)
        parar_em_eos = not requisicao.get("ignorar_eos")

        id_fim_think = self.tokenizador._especial_por_str.get("[/THINK]", ID_FIM_PENSAR_TEKKEN)
        try:
            # Com o raciocínio desligado o prompt já traz `[THINK][/THINK]`, e o modelo não o abre de novo.
            controle = self._criar_controle_m5(
                requisicao, ids_in,
                raciocinio_pode_abrir=not (eh_cru or prefixo_forcado or ids_in[-1] == id_fim_think),
            )
        except ValueError as exc:
            yield {"tipo": "erro", "mensagem": str(exc), "pedido_invalido": True}
            return

        if max_tokens == 0:
            yield {
                "tipo": "inicio",
                "tokens_entrada": len(ids_in),
                "tokens_reaproveitados": 0,
                "cache_radix": self._metricas_cache_radix(),
            }
            yield {
                "tipo": "fim",
                "motivo": "max_tokens",
                "tokens_entrada": len(ids_in),
                "tokens_reaproveitados": 0,
                "tokens_saida": 0,
                "ttft_ms": 0.0,
                "tok_s": 0.0,
                "mtp_tokens_por_passo": 1.0,
                "mtp_aceitacao": 0.0,
                "cache_radix": self._metricas_cache_radix(),
                "metricas": {
                    "ttft_ms": 0.0,
                    "tok_s": 0.0,
                    "decode_tok_s": 0.0,
                    "tempo_por_token_ms": 0.0,
                    "mtp_aceitacao": 0.0,
                    "mtp_tokens_por_passo": 1.0,
                },
            }
            return

        id_think = self.tokenizador._especial_por_str.get("[THINK]", ID_PENSAR_TEKKEN)
        id_tool_calls = self.tokenizador._especial_por_str.get("[TOOL_CALLS]", ID_CHAMADA_FERR_TEKKEN)
        id_call_id = self.tokenizador._especial_por_str.get("[CALL_ID]", ID_CALL_ID_TEKKEN)
        id_args = self.tokenizador._especial_por_str.get("[ARGS]", ID_ARGS_TEKKEN)
        id_eos = self.tokenizador.eos_token_id
        if eh_cru:
            # A saída do prompt cru é texto puro: nada dela vira raciocínio nem chamada de ferramenta. `[THINK]` e
            # `[/THINK]` saem escritos, porque o `tekken.json` não os marca como tokens de controle.
            id_think = id_fim_think = id_tool_calls = -1

        em_raciocinio = False
        buf_bytes = bytearray()
        buf_texto = ""
        motivo = "max_tokens"
        resumo: dict[str, Any] = {}
        parou_por_stop = False

        # Estado do parser nativo de chamadas de ferramenta Tekken v15 (A14)
        tool_estado: str | None = None  # None | "nome" | "call_id" | "args"
        tool_nome_bytes = bytearray()
        tool_id_bytes = bytearray()
        tool_args_bytes = bytearray()
        tool_tokens = 0
        num_chamadas = 0

        if prefixo_forcado:
            ids_pref = self.tokenizador.codificar_prefixo_forcado(prefixo_forcado)
            if ids_pref and ids_pref[0] == id_tool_calls:
                tool_estado = "nome"
                for ptid in ids_pref[1:]:
                    if ptid == id_call_id:
                        tool_estado = "call_id"
                    elif ptid == id_args:
                        tool_estado = "args"
                    else:
                        b_pref = self.tokenizador.decodificar_bytes([ptid], skip_special_tokens=True)
                        if tool_estado == "nome":
                            tool_nome_bytes.extend(b_pref)
                        elif tool_estado == "call_id":
                            tool_id_bytes.extend(b_pref)
                        elif tool_estado == "args":
                            tool_args_bytes.extend(b_pref)

        def _finalizar_chamada(*, truncada: bool = False) -> dict[str, Any] | None:
            nonlocal tool_estado, tool_tokens, num_chamadas
            if tool_estado is None:
                return None
            estado_encerrado = tool_estado
            nome = bytes(tool_nome_bytes).decode("utf-8", errors="replace").strip()
            call_id = bytes(tool_id_bytes).decode("utf-8", errors="replace").strip()
            args_txt = bytes(tool_args_bytes).decode("utf-8", errors="replace").strip()
            toks_ev = max(1, tool_tokens)
            tool_nome_bytes.clear()
            tool_id_bytes.clear()
            tool_args_bytes.clear()
            tool_tokens = 0
            tool_estado = None

            if not nome:
                if args_txt:
                    return {"tipo": "texto", "delta": args_txt, "tokens": toks_ev}
                return None

            argumentos: dict[str, Any] | None = None
            # A66: se truncada por max_tokens antes de [ARGS] ou sem corpo JSON válido completo,
            # nunca emite chamada sintética com argumentos={} (cai para texto).
            if truncada and (estado_encerrado != "args" or not args_txt):
                argumentos = None
            elif not args_txt:
                argumentos = {}
            else:
                try:
                    parsed = json.loads(args_txt)
                except ValueError:
                    parsed = None
                if isinstance(parsed, dict) and _json_finito(parsed):
                    argumentos = parsed

            if argumentos is None:
                bruto_fallback = f"{nome}({args_txt})" if args_txt else nome
                return {"tipo": "texto", "delta": bruto_fallback, "tokens": toks_ev}

            if not call_id:
                call_id = gerar_call_id_tekken()
            num_chamadas += 1
            return {
                "tipo": "chamada",
                "id": call_id,
                "nome": nome,
                "argumentos": argumentos,
                "tokens": toks_ev,
            }

        t_req0 = time.perf_counter()
        t_primeiro: float | None = None
        tokens_saida_acum = 0
        tokens_reaproveitados_acum = 0
        ttft_ms_acum = 0.0
        decode_tok_s_acum = 0.0
        mtp_tpp_acum = 1.0
        mtp_aceit_acum = 0.0

        modo_spec_req = str(requisicao.get("modo_spec") or "auto")
        gen = self._submeter_trabalho_streaming(
            ids_in, max_tokens=max_tokens, temperatura=temperatura,
            top_p=top_p, top_k=top_k, min_p=min_p, presence_penalty=presence_penalty,
            parar_em_eos=parar_em_eos, modo_spec=modo_spec_req,
            usar_radix=requisicao.get("usar_cache") is not False, controle=controle,
            passo_sozinho=controle is not None and requisicao.get("semente") is not None, imagens=imagens,
        )
        emitiu_inicio_stream = False
        try:
            emitiu_gerando_stream = False
            for ev in gen:
                if "tokens_reaproveitados" in ev and ev["tokens_reaproveitados"] is not None:
                    tokens_reaproveitados_acum = max(
                        tokens_reaproveitados_acum,
                        int(ev["tokens_reaproveitados"]),
                    )
                if not emitiu_inicio_stream:
                    emitiu_inicio_stream = True
                    yield {
                        "tipo": "inicio",
                        "tokens_entrada": len(ids_in),
                        "tokens_reaproveitados": tokens_reaproveitados_acum,
                        "cache_radix": self._metricas_cache_radix(),
                    }
                if ev["tipo"] in ("fase", "logprobs"):
                    yield ev
                    continue
                if ev["tipo"] == "resumo":
                    resumo = ev
                    break
                if t_primeiro is None:
                    t_primeiro = time.perf_counter()
                if not emitiu_gerando_stream:
                    emitiu_gerando_stream = True
                    yield {
                        "tipo": "fase",
                        "fase": "gerando",
                        "tokens_reaproveitados": tokens_reaproveitados_acum,
                    }
                if "ttft_ms" in ev and ev["ttft_ms"]:
                    ttft_ms_acum = float(ev["ttft_ms"])
                elif ttft_ms_acum <= 0.0:
                    ttft_ms_acum = (t_primeiro - t_req0) * 1000.0
                if "decode_tok_s" in ev and ev["decode_tok_s"]:
                    decode_tok_s_acum = float(ev["decode_tok_s"])
                if "mtp_tokens_por_passo" in ev and ev["mtp_tokens_por_passo"]:
                    mtp_tpp_acum = float(ev["mtp_tokens_por_passo"])
                if "mtp_aceitacao" in ev and ev["mtp_aceitacao"] is not None:
                    mtp_aceit_acum = float(ev["mtp_aceitacao"])

                ids_ev = ev["ids"]
                for tid in ids_ev:
                    tokens_saida_acum += 1
                    if tid == id_eos:
                        ev_ch = _finalizar_chamada()
                        if ev_ch is not None:
                            yield ev_ch
                        if parar_em_eos:
                            motivo = "fim_turno"
                        continue
                    if tid == id_tool_calls:
                        if buf_texto and not em_raciocinio:
                            yield {"tipo": "texto", "delta": buf_texto}
                            buf_texto = ""
                        if buf_bytes:
                            txt_pend = bytes(buf_bytes).decode("utf-8", errors="replace")
                            buf_bytes.clear()
                            if txt_pend:
                                yield {"tipo": "raciocinio" if em_raciocinio else "texto", "delta": txt_pend}
                        if em_raciocinio:
                            em_raciocinio = False
                        if buf_texto:
                            yield {"tipo": "texto", "delta": buf_texto}
                            buf_texto = ""
                        ev_ch = _finalizar_chamada()
                        if ev_ch is not None:
                            yield ev_ch
                        tool_estado = "nome"
                        tool_tokens = 1
                        continue
                    if tool_estado is not None:
                        tool_tokens += 1
                        if tid == id_call_id:
                            tool_estado = "call_id"
                        elif tid == id_args:
                            tool_estado = "args"
                        else:
                            b_tc = self.tokenizador.decodificar_bytes([tid], skip_special_tokens=True)
                            if tool_estado == "nome":
                                tool_nome_bytes.extend(b_tc)
                            elif tool_estado == "call_id":
                                tool_id_bytes.extend(b_tc)
                            elif tool_estado == "args":
                                tool_args_bytes.extend(b_tc)
                        if tool_tokens % 32 == 0:
                            # A8: mantém o canal NDJSON vivo e atualiza `output_tokens` no dashboard durante tool calls longas.
                            yield {
                                "tipo": "fase",
                                "fase": "gerando",
                                "tokens_saida": tokens_saida_acum,
                            }
                        continue
                    if tid == id_think:
                        if buf_texto and not em_raciocinio:
                            yield {"tipo": "texto", "delta": buf_texto}
                            buf_texto = ""
                        if buf_bytes and not em_raciocinio:
                            txt_ant = bytes(buf_bytes).decode("utf-8", errors="replace")
                            buf_bytes.clear()
                            if txt_ant:
                                yield {"tipo": "texto", "delta": txt_ant}
                        em_raciocinio = True
                        continue
                    if tid == id_fim_think:
                        # A17: drena TODOS os bytes pendentes de raciocínio antes de sair de `em_raciocinio`
                        if buf_bytes:
                            txt_rest = bytes(buf_bytes).decode("utf-8", errors="replace")
                            buf_bytes.clear()
                            if txt_rest:
                                yield {"tipo": "raciocinio", "delta": txt_rest}
                        em_raciocinio = False
                        continue
                    buf_bytes.extend(self.tokenizador.decodificar_bytes([tid], skip_special_tokens=True))
                    delta = _decodificar_seguro_utf8(buf_bytes)
                    if not delta:
                        continue
                    if em_raciocinio:
                        yield {"tipo": "raciocinio", "delta": delta}
                    else:
                        if stops:
                            buf_texto += delta
                            idx_hit = -1
                            for stp in stops:
                                p_hit = buf_texto.find(stp)
                                if p_hit >= 0 and (idx_hit < 0 or p_hit < idx_hit):
                                    idx_hit = p_hit
                            if idx_hit >= 0:
                                emitir_agora = buf_texto[:idx_hit]
                                buf_texto = ""
                                if emitir_agora:
                                    yield {"tipo": "texto", "delta": emitir_agora}
                                motivo = "parada"
                                parou_por_stop = True
                                break
                            seguro = len(buf_texto) - max(0, max_stop_len - 1)
                            if seguro > 0:
                                yield {"tipo": "texto", "delta": buf_texto[:seguro]}
                                buf_texto = buf_texto[seguro:]
                        else:
                            yield {"tipo": "texto", "delta": delta}
                if parou_por_stop:
                    break
        finally:
            gen.close()

        if not parou_por_stop:
            ev_ch_final = _finalizar_chamada(truncada=(motivo == "max_tokens"))
            if ev_ch_final is not None:
                yield ev_ch_final
            if buf_texto and not em_raciocinio:
                yield {"tipo": "texto", "delta": buf_texto}
                buf_texto = ""
            if buf_bytes:
                tail = bytes(buf_bytes).decode("utf-8", errors="replace")
                buf_bytes.clear()
                if tail:
                    yield {"tipo": "raciocinio" if em_raciocinio else "texto", "delta": tail}
            if buf_texto:
                yield {"tipo": "texto", "delta": buf_texto}
                buf_texto = ""

        if num_chamadas > 0 and motivo == "fim_turno":
            motivo = "chamada"

        # A18: garante métricas reais acumuladas mesmo em `parada` (quando `resumo` não foi alcançado)
        agora = time.perf_counter()
        if ttft_ms_acum <= 0.0 and tokens_saida_acum > 0:
            ttft_ms_acum = max(1e-3, ((t_primeiro or agora) - t_req0) * 1000.0)
        if decode_tok_s_acum <= 0.0 and tokens_saida_acum > 0:
            dt_dec = max(1e-6, agora - (t_primeiro or t_req0))
            decode_tok_s_acum = tokens_saida_acum / dt_dec

        if not emitiu_inicio_stream:
            yield {
                "tipo": "inicio",
                "tokens_entrada": resumo.get("tokens_entrada", len(ids_in)),
                "tokens_reaproveitados": resumo.get("tokens_reaproveitados", tokens_reaproveitados_acum),
                "cache_radix": self._metricas_cache_radix(),
            }

        decode_tok_s_final = float(resumo.get("decode_tok_s", decode_tok_s_acum))
        ttft_ms_final = float(resumo.get("ttft_ms", ttft_ms_acum))
        mtp_tpp_final = float(resumo.get("mtp_tokens_por_passo", mtp_tpp_acum))
        mtp_aceit_final = float(resumo.get("mtp_aceitacao", mtp_aceit_acum))
        tempo_por_tok_ms_final = round(1000.0 / decode_tok_s_final, 3) if decode_tok_s_final > 0.0 else 0.0
        yield {
            "tipo": "fim",
            "motivo": motivo,
            "tokens_entrada": resumo.get("tokens_entrada", len(ids_in)),
            "tokens_reaproveitados": resumo.get("tokens_reaproveitados", tokens_reaproveitados_acum),
            "tokens_saida": resumo.get("tokens_saida", tokens_saida_acum),
            "ttft_ms": ttft_ms_final,
            "tok_s": decode_tok_s_final,
            "decode_tok_s": decode_tok_s_final,
            "tempo_por_token_ms": tempo_por_tok_ms_final,
            "mtp_tokens_por_passo": mtp_tpp_final,
            "mtp_aceitacao": mtp_aceit_final,
            "cache_radix": self._metricas_cache_radix(),
            "metricas": {
                "ttft_ms": round(ttft_ms_final, 3),
                "tok_s": round(decode_tok_s_final, 3),
                "decode_tok_s": round(decode_tok_s_final, 3),
                "tempo_por_token_ms": tempo_por_tok_ms_final,
                "mtp_aceitacao": round(max(0.0, min(1.0, mtp_aceit_final)), 4),
                "mtp_tokens_por_passo": round(mtp_tpp_final, 4),
            },
        }

    def _metricas_cache_radix(self) -> dict[str, Any]:
        """Retorna telemetria completa do pool paginado KV (CoW), vagas ativas e cache Radix / Tier-2 RAM.

        @return Dicionário compatível com `/api/state`, `worker_daemon.py` e eventos `inicio`/`fim` do dashboard.
        @llmdoc Nunca bloqueia em `self._lock` durante decode/prefill ativo: tenta aquisição não-bloqueante para
                atualizar o snapshot completo e, se a GPU estiver ocupada, devolve o último snapshot enriquecido
                com contadores atômicos vivos (`pid_worker`, `posicoes_por_vaga`, `paginas_livres`, `acertos_prefixo`).
        """
        adquiriu = self._lock.acquire(blocking=False)
        try:
            paginas_livres = len(self._paginas_livres)
            paginas_totais = int(
                self._num_paginas_kv
            )
            tam_pag = int(getattr(self, "tam_pagina", TAMANHO_PAGINA_KV_M5))
            pags_reserv = 1
            paginas_usadas = max(0, paginas_totais - paginas_livres - pags_reserv)

            pos_vagas = list(getattr(self, "_posicoes_vagas", [0] * self.vagas))
            if len(pos_vagas) != self.vagas:
                pos_vagas = (pos_vagas + [0] * self.vagas)[: self.vagas]
            vagas_livres = getattr(self, "_vagas_livres", None)
            if vagas_livres is not None:
                vagas_ocupadas = max(0, self.vagas - len(vagas_livres))
            else:
                vagas_ocupadas = sum(1 for p in pos_vagas if p > 0)

            metricas_base = dict(self._metricas_radix)
            metricas_base["paginas_livres"] = paginas_livres
            metricas_base["paginas_totais"] = paginas_totais

            cache_t2 = self._cache_tier2
            m_t2: dict[str, Any] | None = None
            m_t2 = cache_t2.metricas()
            metricas_base["radix_bytes"] = int(m_t2.get("bytes_usados", 0))
            metricas_base["radix_max_bytes"] = int(m_t2.get("orcamento_bytes", 0))
            metricas_base["radix_entradas"] = int(m_t2.get("entradas", 0))
            res = dict(metricas_base)
            res["tier2"] = m_t2

            if adquiriu:
                self._metricas_radix["paginas_livres"] = paginas_livres
                self._metricas_radix["paginas_totais"] = paginas_totais
                self._metricas_radix["radix_bytes"] = metricas_base["radix_bytes"]
                self._metricas_radix["radix_max_bytes"] = metricas_base["radix_max_bytes"]
                self._metricas_radix["radix_entradas"] = metricas_base["radix_entradas"]

            acertos_radix = int(metricas_base.get("hits", 0))
            acertos_t2 = int(m_t2.get("hits", 0)) if m_t2 is not None else 0
            acertos_prefixo = max(
                int(metricas_base.get("acertos_prefixo", 0)),
                acertos_radix,
                acertos_t2,
            )
            tokens_reap_total = max(
                int(metricas_base.get("tokens_reaproveitados_total", 0)),
                int(metricas_base.get("tokens_reusados", 0)),
            )
            if adquiriu:
                tokens_radix_mem = sum(
                    len(ent.get("tokens", ())) for ent in getattr(self, "_radix_prefixos", {}).values()
                )
                self._ultimo_tokens_radix_mem = tokens_radix_mem
            else:
                tokens_radix_mem = int(getattr(self, "_ultimo_tokens_radix_mem", 0))
            tokens_t2_ram = int(m_t2.get("tokens_em_ram", 0)) if m_t2 is not None else 0
            if tokens_radix_mem > 0:
                tokens_em_cache = tokens_radix_mem + tokens_t2_ram
            else:
                tokens_em_cache = paginas_usadas * tam_pag + tokens_t2_ram

            res.update({
                "pid_worker": os.getpid(),
                "habilitado": True,
                "ativo": True,
                "modo": "continuous_batch_paginado_m5",
                "arquitetura": "gfx950",
                "vagas": self.vagas,
                "vagas_ocupadas": int(vagas_ocupadas),
                "posicoes_por_vaga": pos_vagas,
                "paginas_usadas": int(paginas_usadas),
                "acertos_prefixo": int(acertos_prefixo),
                "tokens_reaproveitados_total": int(tokens_reap_total),
                "tokens_em_cache": int(tokens_em_cache),
            })
            aloc = self._alocador_paginas
            res["cow_forks"] = aloc._cow_forks
            res["cow_isolamentos"] = aloc._cow_isolamentos
            return res
        finally:
            if adquiriu:
                self._lock.release()

    def fechar(self) -> None:
        """Encerra o escalonador contínuo, limpa Tier-2 RAM e libera grafos HIP na GPU de forma limpa.

        @return None
        @llmdoc Chamado no encerramento do daemon em `SIGINT`/`SIGTERM`; idempotente via `_recursos_limpos`
                (limpa Tier-2 e grafos HIP mesmo após `_fechado=True` por erro fatal do escalonador).
        """
        with self._lock:
            if getattr(self, "_recursos_limpos", False):
                return
            self._recursos_limpos = True
            self._fechado = True
        cond_esc = getattr(self, "_cond_escalonador", None)
        if cond_esc is not None:
            with cond_esc:
                cond_esc.notify_all()
        th = self._thread_escalonador
        if th.is_alive() and th is not threading.current_thread():
            th.join(timeout=5.0)
        cache_t2 = self._cache_tier2
        cache_t2.limpar()
        with self._lock:
            self._grafos_decode.clear()
            mapa_ramos = getattr(self, "_ramos_linhagem_t2", None)
            if mapa_ramos is not None:
                mapa_ramos.clear()
            snap_rol = getattr(self, "_snap_rolante_dec_cpu", None)
            if snap_rol is not None:
                snap_rol.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
