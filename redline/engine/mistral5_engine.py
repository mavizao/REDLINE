"""Motor nativo REDLINE para Mistral 5 Flash MXFP4 (422B-A24B) em AMD Instinct MI350X (gfx950 / CDNA4).

Responsabilidades:
- Carregar diretamente na HBM3E o checkpoint oficial MXFP4/BF16 (`NemoChonk-Flash-422B-A24B-Preview`,
  ~237,4 GiB texto + MTP sem o codificador visual Pixtral), empilhando pesos contíguos (`wqkv_gate`,
  `w_decay_beta`, `conv_w`, `wqkv`, `idx_wk_wp`, especialistas `[512, N, K/2]` + escalas E8M0 `[512, N, K/32]`)
  e construindo a sombra CABECA-PODA INT8 0-ULP de `output.weight` (`1,375 GiB`).
- Executar os 52 blocos híbridos Wide-Residual (3 fluxos; 40 GDP Householder-3, 12 DSA Sparse MQA
  `HQ=32, HKV=1, D=256, NoPE, topk=2048`, 36 Shortcut Latent MoE MXFP4 `E=512, top-10`, 4 Dense FFN)
  e o cabeçote nativo MTP (`mtp_layers.0`, profundidade até 3) 100% sobre os kernels CDNA4 nativos
  em `mistral5.so` (`ELF GATE PASS`, zero ATOM, zero aiter, zero vLLM).
- Capturar e reproduzir HIP Graph (`torch.cuda.CUDAGraph`) no passo de decode para eliminar overhead
  de despacho CPU nos ~600 lançamentos de kernel por passo.
- Gerenciar cache KV paginado FP8 (`528 B/tok`) + cache de indexador FP8 (`132 B/tok`) + estados GDP
  (`S [40, 64, 128]` FP32 + `conv [28160, 3]` BF16) com reutilização de prefixo Radix em memória.
- Expor a interface completa esperada por `worker_daemon.py` (`formatar_prompt_ids`, `gerar_ids_brutos`,
  `gerar_streaming_requisicao`, `_metricas_cache_radix`, `fechar`).

@package redline.engine.mistral5_engine
@llmdoc Motor principal 100% lossless (`δ=0` na especulação, MXFP4/BF16 `0-ULP / <=1 ULP`, FlashAttention BF16 MFMA com partição exata da unidade) para Mistral 5 Flash MXFP4 na MI350X.
"""

from __future__ import annotations

import array
import ctypes
import glob
import hashlib
import json
import math
import os
import queue
import secrets
import struct
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn.functional as F
from safetensors import safe_open

from redline.engine.host_resources import (
    CachePrefixoTier2RAM,
    PerfilRecursosHost,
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
TOPK_MOE_M5 = 10
GDP_CABECAS_M5 = 40
GDP_DIM_K_M5 = 128
GDP_DIM_V_M5 = 64
GDP_CONV_DIM_M5 = 28160
DSA_TOPK_M5 = 2048
DSA_FP8_LINHA_BYTES = 528
DSA_IDX_LINHA_BYTES = 132
RADIX_MAX_BYTES_PADRAO_M5 = int(1.2 * 1024**3)
PREFILL_IDX_SCORES_MAX_BYTES_M5 = 256 * 1024 * 1024
PREFILL_IDX_SCORES_AUTO_MAX_BYTES_M5 = 1024 * 1024 * 1024
PREFILL_CHUNK_MAX_PADRAO_M5 = 8192
PREFILL_CHUNK_PREEMPTIVO_M5 = 2048
PASSO_CHECKPOINT_RADIX_M5 = 4096
M_MAX_SCRATCH_M5 = 32
MTP_PROF_PERMITIDAS_M5 = (3, 5, 7)
MTP_AL_PROMOVER_M5 = 3.4
MTP_AL_RECUAR_M5 = 2.8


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


def _ler_radix_max_bytes() -> int:
    """Resolve e valida o teto de bytes em RAM do cache Radix via `M5_RADIX_MAX_BYTES`.

    @return Inteiro `>= 0` com o orçamento máximo em bytes (padrão `1.2 GiB`).
    @throws ValueError Se `M5_RADIX_MAX_BYTES` não for um inteiro `>= 0`.
    @llmdoc Permite controlar rigidamente o consumo de RAM do cache Radix em contextos longos (A20).
    """
    bruto = os.environ.get("M5_RADIX_MAX_BYTES", "").strip()
    if not bruto:
        return RADIX_MAX_BYTES_PADRAO_M5
    try:
        val = int(bruto)
    except ValueError as exc:
        raise ValueError(f"M5_RADIX_MAX_BYTES invalid: {bruto!r} (expected integer >= 0)") from exc
    if val < 0:
        raise ValueError(f"M5_RADIX_MAX_BYTES must be >= 0, got {val}")
    return val


def _ler_prefill_chunk_max() -> int:
    """Resolve e valida o tamanho máximo de chunk de prefill frio via `M5_PREFILL_CHUNK_MAX` (padrão `8192`).

    @return Inteiro `>= 64` múltiplo de `TAMANHO_PAGINA_KV_M5` (`64`).
    @throws ValueError Se `M5_PREFILL_CHUNK_MAX` não for inteiro válido `>= 64` múltiplo de `64`.
    @llmdoc Em preempção com decodes ativos o escalonador limita o chunk a `<= 2048`; quando ociosa, usa até `8192`
            (acionando o caminho `BM=128` 3-estágios na MI350X com folga de `11.5 GiB` reservada em HBM3E).
    """
    bruto = os.environ.get("M5_PREFILL_CHUNK_MAX", "").strip()
    if not bruto:
        return PREFILL_CHUNK_MAX_PADRAO_M5
    try:
        val = int(bruto)
    except ValueError as exc:
        raise ValueError(
            f"M5_PREFILL_CHUNK_MAX invalid: {bruto!r} (expected integer >= {TAMANHO_PAGINA_KV_M5} multiple of {TAMANHO_PAGINA_KV_M5})"
        ) from exc
    if val < TAMANHO_PAGINA_KV_M5 or (val % TAMANHO_PAGINA_KV_M5) != 0:
        raise ValueError(
            f"M5_PREFILL_CHUNK_MAX must be >= {TAMANHO_PAGINA_KV_M5} and a multiple of {TAMANHO_PAGINA_KV_M5}, got {val}"
        )
    return val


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


def _ler_batch_mtp3_max_b(suporta_m32: bool) -> int:
    """Resolve e valida o maior `B` habilitado para `MTP3 T=4` em lote via `M5_BATCH_MTP3_MAX_B`.

    @param suporta_m32 `True` quando os kernels nativos `M <= 32` (`mk_m5_moe_m32_mxfp4_bf16`) estão presentes.
    @return Inteiro em `1..8` (padrão `4`: A/B em silício na MI350X provou `MTP1 T=2` +12% mais rápido em `B=8`
            pela física de fan-out dos 512 especialistas MoE `240` vs `139` únicos; `M5_BATCH_MTP3_MAX_B=8` libera `M=32`).
    @throws ValueError Se `M5_BATCH_MTP3_MAX_B` não for inteiro em `1..8`.
    @llmdoc Usa `4` como padrão otimizado por medição A/B em silício, preservando override explícito até `8` com `M=32`.
    """
    padrao = 4
    bruto = os.environ.get("M5_BATCH_MTP3_MAX_B", "").strip()
    if not bruto:
        return padrao
    try:
        val = int(bruto)
    except ValueError as exc:
        raise ValueError(f"M5_BATCH_MTP3_MAX_B invalid: {bruto!r} (expected integer in 1..8)") from exc
    if not (1 <= val <= 8):
        raise ValueError(f"M5_BATCH_MTP3_MAX_B must be in 1..8, got {val}")
    return min(val, 8 if suporta_m32 else 4)


def _ler_mtp_prof_max() -> int:
    """Resolve e valida a profundidade máxima de MTP em `B=1` via `M5_MTP_PROF_MAX` (padrão `7`; suporta `3`, `5`, `7`).

    @return Inteiro em `(3, 5, 7)`.
    @throws ValueError Se `M5_MTP_PROF_MAX` estiver fora de `{3, 5, 7}`.
    @llmdoc A/B em silício na MI350X provou `MTP7` (`T=8`) com `+5,8%` em Code, `+4,7%` em Math e `+4,0%` em Edit
            (100% bit-exato) e `0,0%` perda em QA via histerese adaptativa `3 <-> 7`.
    """
    bruto = os.environ.get("M5_MTP_PROF_MAX", "").strip()
    if not bruto:
        return 7
    try:
        val = int(bruto)
    except ValueError as exc:
        raise ValueError(f"M5_MTP_PROF_MAX invalid: {bruto!r} (expected 3, 5 or 7)") from exc
    if val not in MTP_PROF_PERMITIDAS_M5:
        raise ValueError(f"M5_MTP_PROF_MAX must be one of {MTP_PROF_PERMITIDAS_M5}, got {val}")
    return val


def _ler_mtp_adaptativo() -> bool:
    """Interpreta a flag `M5_MTP_ADAPTATIVO` para controle dinâmico `prof: 3 <-> 7` em `B=1` (padrão `True`).

    @return `True` salvo se `M5_MTP_ADAPTATIVO` estiver explicitamente desligada (`0/false/no/off/nao`).
    @llmdoc Mantém `prof=3` em prosa/QA (`al < 3.4`, 0% perda) e promove direto para `prof=7` (`T=8`, mesmo tile
            MFMA `M=16` que `T=6`, vencendo `MTP5` em silício) em Code/Math/Edit (`+4%..+6%` lossless `δ=0`).
    """
    bruto = os.environ.get("M5_MTP_ADAPTATIVO", "").strip().lower()
    if not bruto:
        return True
    return bruto not in ("0", "false", "no", "off", "nao")


def _atualizar_prof_mtp_adaptativa(prof_atual: int, prof_max: int, al_janela: deque[int]) -> int:
    """Atualiza a profundidade MTP (`3 <-> 7` quando `prof_max==7`, ou `3 <-> 5`) segundo a aceitação média recente (`al`).

    @param prof_atual Profundidade atual (`3`, `5` ou `7`).
    @param prof_max Teto de profundidade habilitado (`3`, `5` ou `7`).
    @param al_janela Janela deslizante com tokens aceitos nos últimos passos MTP.
    @return Nova profundidade em `(3, 5, 7)` (100% lossless `δ=0`).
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


def _carregar_lib_mistral5(pasta_core: Path) -> ctypes.CDLL:
    """Carrega `mistral5.so` e vincula todas as assinaturas C `argtypes`/`restype`.

    @param pasta_core Diretório contendo `mistral5.so`.
    @return Handle `ctypes.CDLL` pronto para invocação com zero overhead de lookup.
    @throws FileNotFoundError Se `mistral5.so` não existir.
    @llmdoc Todas as funções retornam `int` (`0` = sucesso HIP).
    """
    caminho_so = Path(pasta_core) / "mistral5.so"
    if not caminho_so.is_file():
        raise FileNotFoundError(f"Native Mistral 5 library not found: {caminho_so}")
    lib = ctypes.CDLL(str(caminho_so))
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    cf = ctypes.c_float
    ci64 = ctypes.c_int64

    assinaturas: dict[str, list[Any]] = {
        "mk_m5_embed_wide_init_bf16": [vp, vp, vp, ci, vp],
        "mk_m5_wide_write_read_norm_bf16": [vp, vp, vp, vp, vp, cf, vp, vp, vp, vp, vp, vp, cf, ci, vp],
        "mk_m5_rmsnorm_bf16": [vp, vp, vp, vp, cf, ci, ci, vp],
        "mk_m5_clamped_relu2_bf16": [vp, vp, cf, ci64, vp],
        "mk_m5_moe_rotear_sigmoid_topk10": [vp, vp, vp, vp, cf, ci, vp],
        "mk_m5_moe_decode_w1_mxfp4_bf16": [vp, vp, vp, vp, vp, cf, ci, vp],
        "mk_m5_moe_decode_w2_norm_mxfp4_bf16": [vp, vp, vp, vp, vp, vp, vp, vp, cf, ci, vp],
        "mk_m5_quant_bf16_para_mxfp8": [vp, vp, vp, ci, ci, vp],
        "mk_m5_gdp_completo_bf16": [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, cf, cf, vp],
        "mk_m5_dsa_kv_write_fp8": [vp, vp, vp, vp, ci, ci, vp],
        "mk_m5_dsa_kv_write_bf16": [vp, vp, vp, vp, vp, ci, ci, vp],
        "mk_m5_dsa_attn_splitkv_bf16": [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, vp],
        "mk_m5_dsa_attn_splitkv_fp8": [vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, vp],
        "mk_m5_layernorm_bf16": [vp, vp, vp, vp, cf, ci, ci, vp],
        "mk_m5_dsa_indexer_k_write_fp8": [vp, vp, vp, vp, vp, cf, cf, ci, ci, vp],
        "mk_m5_dsa_indexer_scores_fp8": [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp],
        "mk_m5_gemv_bf16_nt": [vp, vp, vp, ci, ci, ci, ci, cf, vp],
        "mk_m5_gate_f32": [vp, vp, vp, ci, vp],
        "mk_m5_poda2_construir_sombra_i8": [vp, vp, vp, vp, ci, vp],
        "mk_m5_poda2_greedy_bf16": [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, vp],
        "mk_m5_gemm_bf16_mfma_m16_nt": [vp, vp, vp, ci, ci, ci, ci, ci, cf, vp],
        "mk_m5_gemm_bf16_mfma_m16_sk_nt": [vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, cf, vp],
        "mk_m5_moe_m16_mxfp4_bf16": [vp] * 15 + [cf, cf, ci, vp],
        "mk_m5_gdp_spec_bf16": [vp] * 15 + [ci, ci, cf, cf, vp],
        "mk_m5_gdp_commit_spec": [vp] * 6 + [ci, ci, vp],
        "mk_m5_mtp_combinar_eh_bf16": [vp] * 6 + [cf, ci, vp],
        "mk_m5_verificar_bloco_greedy": [vp] * 4 + [ci, ci, vp],
        "mk_m5_unpack_gdp_qkv_bf16": [vp] * 6 + [ci, vp],
        "mk_m5_unpack_dsa_qkv_bf16": [vp] * 7 + [ci, vp],
        "mk_m5_mtp_chain_prep": [vp] * 8 + [ci, ci, ci, ci, vp],
        "mk_m5_mtp_batch_prep_pass0": [vp] * 10 + [ci, ci, ci, ci, vp],
        "mk_m5_mtp_batch_gather_h": [vp] * 3 + [ci, ci, vp],
        "mk_m5_mtp_batch_chain_prep": [vp] * 10 + [ci, ci, ci, ci, ci, ci, vp],
        "mk_m5_moe_build_tiles_prefill": [vp, vp, vp, ci, vp],
        "mk_m5_moe_grouped_dinamico_bf16": [vp] * 7 + [ci, ci, ci, ci, cf, vp],
    }
    for nome, args in assinaturas.items():
        fn = getattr(lib, nome)
        fn.argtypes = args
        fn.restype = ci

    # Exports opcionais das prioridades 1/2/3/5 em `mistral5.so` (fallback limpo se `.so` antigo estiver em uso)
    assinaturas_opcionais: dict[str, list[Any]] = {
        "mk_m5_moe_build_tiles_bm128": [vp, vp, vp, ci, vp],
        "mk_m5_moe_grouped_bm128_bn128_w1_quant_mxfp8_bf16": [vp] * 9 + [cf, ci, ci, vp],
        "mk_m5_moe_grouped_bm128_bn128_w2_scatter_f32": [vp] * 9 + [ci, ci, vp],
        "mk_m5_moe_build_tiles_bm64": [vp, vp, vp, ci, vp],
        "mk_m5_moe_grouped_bm64_bn128_w1_quant_mxfp8_bf16": [vp] * 9 + [cf, ci, ci, vp],
        "mk_m5_moe_grouped_bm64_bn128_w2_scatter_f32": [vp] * 9 + [ci, ci, vp],
        "mk_m5_moe_grouped_bm64_w1_quant_mxfp8_bf16": [vp] * 9 + [cf, ci, ci, vp],
        "mk_m5_moe_grouped_bm64_w2_scatter_f32": [vp] * 9 + [ci, ci, vp],
        "mk_m5_moe_reduzir10_rmsnorm_bf16": [vp, vp, vp, cf, ci, vp],
        "mk_m5_dsa_attn_prefill_mfma_fp8": [vp] * 7 + [ci, ci, ci, ci, vp],
        "mk_m5_dsa_indexer_scores_prefill_mfma_fp8": [vp] * 7 + [ci, ci, ci, ci, vp],
        "mk_m5_dsa_topk2048_radix_f32": [vp, vp, ci, ci, ci, vp],
        "mk_m5_dsa_topk2048_split_f32": [vp, vp, vp, vp, ci, ci, ci, ci, vp],
        "mk_m5_moe_csort_tiles_i32": [vp] * 9 + [ci, ci, vp],
        "mk_m5_moe_rotear_sigmoid_topk10_strided_bf16": [vp, vp, vp, vp, cf, ci, ci, vp],
        "mk_m5_quant_bf16_para_mxfp8_strided": [vp, vp, vp, ci, ci, ci, ci, vp],
        "mk_m5_gdp_conv1d_silu_strided_bf16": [vp, ci, vp, vp, vp, ci, ci, vp],
        "mk_m5_gdp_hh3_onorm_bf16": [vp] * 11 + [ci, ci, cf, cf, vp],
        "mk_m5_gdp_prefill_wy_bf16": [vp] * 7 + [ci, vp, vp, vp, vp, ci, cf, cf, vp],
        "mk_m5_gdp_prefill_wy_strided_bf16": [vp] * 7 + [ci, vp, vp, vp, vp, ci, cf, cf, ci, ci, ci, vp],
        "mk_m5_gemm_bf16_mfma_m32_nt": [vp, vp, vp, ci, ci, ci, ci, ci, cf, vp],
        "mk_m5_gemm_bf16_mfma_m32_sk_nt": [vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, cf, vp],
        "mk_m5_moe_m32_mxfp4_bf16": [vp] * 15 + [cf, cf, ci, vp],
        "mk_m5_poda2_amostrar_leviathan_bf16": [vp] * 18 + [ci] * 4 + [vp],
        "mk_m5_gdp_commit_spec_all": [vp] * 6 + [ci, ci, ci, vp],
        "mk_m5_gemm_bf16_gate_down_decode_nt": [vp, vp, vp, vp, ci, vp],
        "mk_m5_gemm_bf16_gate_down_sk_decode_nt": [vp] * 5 + [ci, vp],
        "mk_m5_moe_rotear_agrupar_fast": [vp] * 8 + [cf, ci, ci, vp],
        "mk_m5_moe_m16_persist_sem_agrupar": [vp] * 14 + [cf, cf, ci, vp],
        "mk_m5_moe_m32_persist_sem_agrupar": [vp] * 14 + [cf, cf, ci, vp],
        "mk_m5_gdp_completo_strided_bf16": [vp] * 10 + [ci, ci, cf, cf, vp],
        "mk_m5_gdp_spec_strided_bf16": [vp] * 12 + [ci, ci, cf, cf, vp],
        "mk_m5_dsa_kv_write_strided_fp8": [vp] * 3 + [ci, ci, ci, vp],
        "mk_m5_dsa_kv_write_strided_bf16": [vp] * 4 + [ci, ci, ci, vp],
        "mk_m5_dsa_indexer_k_write_strided_fp8": [vp] * 5 + [cf, cf, ci, ci, ci, ci, vp],
        "mk_m5_dsa_attn_splitkv_strided_fp8": [vp] * 9 + [ci] * 6 + [vp],
        "mk_m5_dsa_indexer_scores_decode_mfma_fp8": [vp] * 7 + [ci] * 5 + [vp],
        "mk_m5_dsa_indexer_scores_decode_strided_mfma_fp8": [vp] * 7 + [ci] * 6 + [vp],
        "mk_m5_mtp_batch_gather_pass0_ultimo": [vp] * 11 + [ci, ci, vp],
        "mk_m5_poda2_draft_argmax_fase1_bf16": [vp] * 8 + [ci, ci, vp],
        "mk_m5_unpack_dsa_qkv_fundido_bf16": [vp] * 6 + [ci, vp],
    }
    for nome, args in assinaturas_opcionais.items():
        fn_opt = getattr(lib, nome, None)
        if fn_opt is not None:
            fn_opt.argtypes = args
            fn_opt.restype = ci
    fn_wy_ws = getattr(lib, "mk_m5_gdp_prefill_wy_workspace_bytes", None)
    if fn_wy_ws is not None:
        fn_wy_ws.argtypes = [ci]
        fn_wy_ws.restype = ci64
    return lib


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
    moe_gate_w: torch.Tensor | None = None      # [512, 5632] view contígua de moe_gate_down_w
    moe_biases: torch.Tensor | None = None      # [512] fp32
    moe_down_w: torch.Tensor | None = None      # [1536, 5632] view contígua de moe_gate_down_w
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
    moe_gate_w: torch.Tensor
    moe_biases: torch.Tensor
    moe_down_w: torch.Tensor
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

    def __init__(self, ids_iniciais: list[int]) -> None:
        """Constrói o índice inicial a partir dos tokens do prompt.

        @param ids_iniciais Tokens do prompt.
        @return None
        @llmdoc Complexidade linear O(N) uma única vez após o prefill.
        """
        self.seq: list[int] = list(ids_iniciais)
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
        return s[pos : pos + disp]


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

    def compartilhar_cow(self, pags: list[int]) -> list[int]:
        """Compartilha páginas já alocadas em modo Copy-on-Write (Fork H2H zero-copy).

        @param pags Lista de páginas físicas já vivas (`refcount >= 1`).
        @return Nova lista contendo os mesmos IDs físicos com `refcount` incrementado.
        @throws RuntimeError Se alguma página informada não estiver ativa (`refcount <= 0`).
        @llmdoc Zero cópia D2D na bifurcação; mutações posteriores isolam somente a página modificada.
        """
        for p in pags:
            if not (0 <= p < self.num_paginas) or self._refcount[p] <= 0:
                raise RuntimeError(f"Cannot CoW-share inactive page {p} (refcount={self._refcount[p] if 0 <= p < self.num_paginas else -1})")
        for p in pags:
            self._refcount[p] += 1
        self._cow_forks += 1
        return list(pags)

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
    concluido: bool = False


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
    modo_poda2_amostra: bool = False


class MotorMistral5MI350:
    """Motor residente CDNA4 (`gfx950`) para Mistral 5 Flash MXFP4 (422B-A24B).

    @llmdoc Implementa carregamento paralelo em HBM3E, inferência 100% lossless (`δ=0`), HIP Graph
            no decode, cache KV paginado FP8 + indexador DSA + CABECA-PODA INT8 0-ULP e contrato
            IPC de streaming para `worker_daemon.py`.
    """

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
        desab_mtp_env = os.environ.get("M5_DISABLE_MTP", "").strip().lower() in ("1", "true", "yes", "on")
        self.carregar_mtp = bool(carregar_mtp) and (not desab_mtp_env)
        self.tam_pagina = TAMANHO_PAGINA_KV_M5
        self._lock = threading.RLock()
        self._vaga_cond = threading.Condition(self._lock)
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
        self.lib = _carregar_lib_mistral5(self.pasta_core)

        # Vincula handles opcionais das prioridades 1/2/3/5 e prefill v2/v3 em `mistral5.so`
        self._fn_moe_build_tiles_bm128 = getattr(self.lib, "mk_m5_moe_build_tiles_bm128", None)
        self._fn_moe_bm128_bn128_w1_quant = getattr(
            self.lib, "mk_m5_moe_grouped_bm128_bn128_w1_quant_mxfp8_bf16", None
        )
        self._fn_moe_bm128_bn128_w2_scatter = getattr(
            self.lib, "mk_m5_moe_grouped_bm128_bn128_w2_scatter_f32", None
        )
        self._fn_moe_build_tiles_bm64 = getattr(self.lib, "mk_m5_moe_build_tiles_bm64", None)
        self._fn_moe_bm64_bn128_w1_quant = getattr(
            self.lib, "mk_m5_moe_grouped_bm64_bn128_w1_quant_mxfp8_bf16", None
        )
        self._fn_moe_bm64_bn128_w2_scatter = getattr(
            self.lib, "mk_m5_moe_grouped_bm64_bn128_w2_scatter_f32", None
        )
        self._fn_moe_bm64_w1_quant = getattr(self.lib, "mk_m5_moe_grouped_bm64_w1_quant_mxfp8_bf16", None)
        self._fn_moe_bm64_w2_scatter = getattr(self.lib, "mk_m5_moe_grouped_bm64_w2_scatter_f32", None)
        self._fn_moe_reduzir10_rmsnorm = getattr(self.lib, "mk_m5_moe_reduzir10_rmsnorm_bf16", None)
        self._fn_dsa_attn_prefill_mfma_fp8 = getattr(self.lib, "mk_m5_dsa_attn_prefill_mfma_fp8", None)
        self._fn_dsa_idx_scores_prefill_mfma_fp8 = getattr(self.lib, "mk_m5_dsa_indexer_scores_prefill_mfma_fp8", None)
        self._fn_dsa_topk2048_radix = getattr(self.lib, "mk_m5_dsa_topk2048_radix_f32", None)
        self._fn_dsa_topk2048_split = getattr(self.lib, "mk_m5_dsa_topk2048_split_f32", None)
        self._fn_moe_csort_tiles = getattr(self.lib, "mk_m5_moe_csort_tiles_i32", None)
        self._fn_moe_rotear_strided_bf16 = getattr(self.lib, "mk_m5_moe_rotear_sigmoid_topk10_strided_bf16", None)
        self._fn_quant_mxfp8_strided = getattr(self.lib, "mk_m5_quant_bf16_para_mxfp8_strided", None)
        self._fn_gdp_conv1d_strided = getattr(self.lib, "mk_m5_gdp_conv1d_silu_strided_bf16", None)
        self._fn_gdp_hh3_onorm = getattr(self.lib, "mk_m5_gdp_hh3_onorm_bf16", None)
        self._fn_gdp_prefill_wy = getattr(self.lib, "mk_m5_gdp_prefill_wy_bf16", None)
        self._fn_gdp_prefill_wy_strided = getattr(self.lib, "mk_m5_gdp_prefill_wy_strided_bf16", None)
        self._fn_gdp_prefill_wy_ws = getattr(self.lib, "mk_m5_gdp_prefill_wy_workspace_bytes", None)
        self._buf_gdp_wy_ws: torch.Tensor | None = None
        self._fn_gemm_m32_nt = getattr(self.lib, "mk_m5_gemm_bf16_mfma_m32_nt", None)
        self._fn_gemm_m32_sk_nt = getattr(self.lib, "mk_m5_gemm_bf16_mfma_m32_sk_nt", None)
        self._fn_moe_m32 = getattr(self.lib, "mk_m5_moe_m32_mxfp4_bf16", None)
        self._fn_poda2_amostrar_lev = getattr(self.lib, "mk_m5_poda2_amostrar_leviathan_bf16", None)
        self._fn_gdp_commit_all = getattr(self.lib, "mk_m5_gdp_commit_spec_all", None)
        self._fn_gemm_gate_down_dec = getattr(self.lib, "mk_m5_gemm_bf16_gate_down_decode_nt", None)
        self._fn_gemm_gate_down_sk_dec = getattr(self.lib, "mk_m5_gemm_bf16_gate_down_sk_decode_nt", None)
        self._fn_moe_rotear_agrupar_fast = getattr(self.lib, "mk_m5_moe_rotear_agrupar_fast", None)
        self._fn_moe_m16_persist_sem_agrupar = getattr(self.lib, "mk_m5_moe_m16_persist_sem_agrupar", None)
        self._fn_moe_m32_persist_sem_agrupar = getattr(self.lib, "mk_m5_moe_m32_persist_sem_agrupar", None)
        self._fn_gdp_completo_strided = getattr(self.lib, "mk_m5_gdp_completo_strided_bf16", None)
        self._fn_gdp_spec_strided = getattr(self.lib, "mk_m5_gdp_spec_strided_bf16", None)
        self._fn_dsa_kv_write_strided_fp8 = getattr(self.lib, "mk_m5_dsa_kv_write_strided_fp8", None)
        self._fn_dsa_kv_write_strided_bf16 = getattr(self.lib, "mk_m5_dsa_kv_write_strided_bf16", None)
        self._fn_dsa_idx_k_write_strided = getattr(self.lib, "mk_m5_dsa_indexer_k_write_strided_fp8", None)
        self._fn_dsa_attn_splitkv_strided_fp8 = getattr(self.lib, "mk_m5_dsa_attn_splitkv_strided_fp8", None)
        self._fn_dsa_idx_scores_dec_mfma = getattr(self.lib, "mk_m5_dsa_indexer_scores_decode_mfma_fp8", None)
        self._fn_dsa_idx_scores_dec_strided_mfma = getattr(
            self.lib, "mk_m5_dsa_indexer_scores_decode_strided_mfma_fp8", None
        )
        self._fn_mtp_batch_gather_p0 = getattr(self.lib, "mk_m5_mtp_batch_gather_pass0_ultimo", None)
        self._fn_poda2_draft_argmax_f1 = getattr(self.lib, "mk_m5_poda2_draft_argmax_fase1_bf16", None)
        self._fn_unpack_dsa_qkv_fundido = getattr(self.lib, "mk_m5_unpack_dsa_qkv_fundido_bf16", None)
        self._usar_dual_stream_decode: bool = (
            os.environ.get("M5_DUAL_STREAM_DECODE", "1").strip().lower()
            not in ("0", "false", "no", "off", "nao")
        )
        self._usar_dual_stream_prefill: bool = (
            os.environ.get("M5_PREFILL_DUAL_STREAM", "1").strip().lower()
            not in ("0", "false", "no", "off", "nao")
        )
        self._metricas_precaptura_boot: dict[str, Any] = {
            "n_grafos": 0,
            "tempo_s": 0.0,
            "hbm_delta_mib": 0.0,
            "hbm_used_gib": 0.0,
            "hbm_free_gib": 0.0,
            "caps": [],
        }
        self._usar_dsa_prefill_no_decode: bool = (
            os.environ.get("M5_DSA_PREFILL_NO_DECODE", "0").strip().lower()
            in ("1", "true", "yes", "on", "sim")
        )
        self._usar_mtp_draft_fast_poda2: bool = (
            os.environ.get("M5_MTP_DRAFT_FAST_PODA2", "1").strip().lower()
            not in ("0", "false", "no", "off", "nao")
        )
        self._ultimo_snap_gdp_vaga: dict[int, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}

        self._prefill_chunk_max = _ler_prefill_chunk_max()
        self._batch_mtp3_max_b = _ler_batch_mtp3_max_b(self._fn_moe_m32 is not None)
        tem_env_max_b = bool(os.environ.get("M5_BATCH_MTP3_MAX_B", "").strip())
        self._batch_mtp_adaptativo_b5: bool = (
            (not tem_env_max_b)
            and (
                os.environ.get("M5_BATCH_MTP3_ADAPTATIVO", "1").strip().lower()
                not in ("0", "false", "no", "off", "nao")
            )
        )
        self._ema_acc_lote_b5: float = 0.55
        self._t_lote_b5_ativo: int = 2
        self._cooldown_t_lote_b5: int = 0
        self._mtp_prof_max = _ler_mtp_prof_max()
        self._mtp_adaptativo = _ler_mtp_adaptativo()

        self._carregar_pesos_hbm3e()
        self._alocar_caches_e_scratch()

        self._grafos_decode: dict[tuple[Any, ...], tuple[torch.cuda.CUDAGraph, dict[str, torch.Tensor]]] = {}
        self._radix_prefixos: dict[tuple[int, bytes], dict[str, Any]] = {}
        self._radix_max_entradas = 16
        self._radix_max_bytes = _ler_radix_max_bytes()
        self._radix_bytes_atuais = 0
        self._ultimo_hit_radix_pos_puro: int = 0
        self._fechado = False
        self._recursos_limpos = False
        self._erro_fatal_escalonador: BaseException | None = None

        # Tier-2 RAM CoW com deduplicação BLAKE2b-256 e DMA dedicado (`M5_TIER2_RAM != "0"`)
        self._perfil_host: PerfilRecursosHost | None = None
        self._cache_tier2: CachePrefixoTier2RAM | None = None
        desab_tier2 = os.environ.get("M5_TIER2_RAM", "1").strip().lower() in ("0", "false", "no", "off", "nao")
        if not desab_tier2:
            self._perfil_host = PerfilRecursosHost.detectar()
            tem_env_radix = bool(os.environ.get("M5_RADIX_MAX_BYTES", "").strip())
            orcamento_t2 = (
                self._radix_max_bytes
                if tem_env_radix
                else (self._perfil_host.orcamento_cache_ram_bytes or self._radix_max_bytes)
            )
            self._cache_tier2 = CachePrefixoTier2RAM(
                orcamento_t2,
                usar_pinned=True,
                bloco_paginas_kv=16,
                tokens_por_pagina=self.tam_pagina,
                torch_mod=torch,
            )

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

        # Escalonador contínuo nativo + estado de overlap duplo-buffer Host-GPU
        self._fila_trabalhos: deque[_TrabalhoM5] = deque()
        self._cond_escalonador = threading.Condition(threading.Lock())
        self._seq_req_id = 0
        self._voo_m5: _VooM5 | None = None
        self._pausar_overlap_externo: int = 0
        self._ev_kv_tier2_por_vaga: dict[int, Any] = {}
        self._pp_prox: int = 0
        self._lote_assinatura_ativa: tuple[int, ...] = ()
        self._lote_em_mtp: bool = False
        self._lote_t_spec_ativo: int = 1
        if (
            self.usar_hip_graph
            and os.environ.get("M5_PRECAPTURAR_GRAFOS", "1").strip().lower()
            not in ("0", "false", "no", "off", "nao")
        ):
            self._precapturar_grafos_boot()
        self._thread_escalonador: threading.Thread | None = None
        desab_cb = os.environ.get("M5_CONTINUOUS_BATCHING", "1").strip().lower() in ("0", "false", "no", "off", "nao")
        if not desab_cb:
            self._thread_escalonador = threading.Thread(
                target=self._loop_escalonador_m5,
                name="mistral5-scheduler",
                daemon=True,
            )
            self._thread_escalonador.start()

        free_b, tot_b = torch.cuda.mem_get_info()
        t2_gib = (self._cache_tier2._orcamento_bytes / 1024**3) if self._cache_tier2 is not None else 0.0
        print(
            f"[mistral5] Boot complete in {time.perf_counter() - t_boot:.1f}s | "
            f"vagas={self.vagas} ctx={self.contexto_maximo} pages={self._num_paginas_kv} "
            f"({self._num_paginas_kv * self.tam_pagina:,} tok pool) | "
            f"chunk={self._prefill_chunk_max} M_max={self._m_max_scratch} "
            f"batch_mtp3_max_b={self._batch_mtp3_max_b} tier2={t2_gib:.1f}GiB "
            f"cb={'on' if self._thread_escalonador is not None else 'off'} | "
            f"HBM={(tot_b - free_b) / 1024**3:.2f}/{tot_b / 1024**3:.2f} GiB",
            flush=True,
        )

    def _stream_ptr(self) -> int:
        """Retorna o ponteiro bruto do stream HIP corrente.

        @return Endereço inteiro do `hipStream_t` atual.
        @llmdoc Usado em todas as chamadas `ctypes` para `mistral5.so` (incluindo captura HIP Graph).
        """
        return int(torch.cuda.current_stream().cuda_stream)

    def _carregar_pesos_hbm3e(self) -> None:
        """Carrega os 13 shards safetensors diretamente em HBM3E e empilha projeções fundidas.

        @return None
        @llmdoc Pula os 276 tensores visuais (`3,16 GiB`) e, opcionalmente, os pesos MTP (`6,07 GiB`),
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
        ignorar_vis = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")

        def _carregar_shard(sp: str) -> tuple[dict[str, torch.Tensor], list[tuple[str, int, str]]]:
            loc: dict[str, torch.Tensor] = {}
            exp_vistos: list[tuple[str, int, str]] = []
            with safe_open(sp, framework="pt", device="cuda:0") as f:
                for k in f.keys():
                    if k.startswith(ignorar_vis):
                        continue
                    if not self.carregar_mtp and k.startswith("mtp_"):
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
                    bl.moe_gate_w = bl.moe_gate_down_w[:512]
                    bl.moe_down_w = bl.moe_gate_down_w[512:]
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
                moe_gate_w=mtp_gate_down_w[:512],
                moe_biases=brutos.pop(f"{mp}.router_biases"),
                moe_down_w=mtp_gate_down_w[512:],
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
        self._pesos_mtp = brutos if self.carregar_mtp else {}
        self._exp_mtp = None

        # Constrói sombra CABECA-PODA INT8 0-ULP (1.375 GiB)
        if self.usar_poda2:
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
        else:
            self.poda_w_i8 = None
            self.poda_scale = None
            self.poda_err = None

        torch.cuda.empty_cache()
        print(f"[mistral5] Weights loaded & packed in {time.perf_counter() - t0:.1f}s (GDP={n_gdp}, DSA={n_dsa})", flush=True)

    def _alocar_caches_e_scratch(self) -> None:
        """Aloca estados GDP, pool paginado DSA FP8 e buffers de trabalho pré-alocados (HIP Graph safe).

        @return None
        @llmdoc Dimensiona o pool de páginas DSA FP8 (`528 + 132 = 660 B/tok/camada`) respeitando a
                HBM3E livre com reserva de segurança de `6 GiB` para scratch/prefill/HIP Graphs.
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

        # Calcula páginas KV DSA FP8 (+ 1 camada BF16 do MTP se carregado) respeitando reserva de 11.5 GiB
        # (garante folga segura para chunk padrão 8192 + dual-stream + buffer dinâmico do indexador em 8x1M).
        free_b, _ = torch.cuda.mem_get_info()
        bytes_por_pag = self.num_dsa * self.tam_pagina * (DSA_FP8_LINHA_BYTES + DSA_IDX_LINHA_BYTES)
        if self._mtp is not None:
            bytes_por_pag += self.tam_pagina * (2 * 256 * 2 + DSA_IDX_LINHA_BYTES)
        # Reserva +1 página exclusiva para `_pagina_scratch_captura` garantindo 100% do `contexto_maximo` livre (A30).
        pags_desejadas = (self.vagas * self.contexto_maximo + self.tam_pagina - 1) // self.tam_pagina + 1
        orcamento_kv = max(0, free_b - int(11.5 * 1024**3))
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
        if self._mtp is not None:
            self.mtp_k_cache = torch.empty((self._num_paginas_kv, self.tam_pagina, 256), dtype=torch.bfloat16, device=self.device)
            self.mtp_v_cache = torch.empty((self._num_paginas_kv, self.tam_pagina, 256), dtype=torch.bfloat16, device=self.device)
            self.mtp_idx_cache = torch.empty((self._num_paginas_kv, self.tam_pagina, DSA_IDX_LINHA_BYTES), dtype=torch.uint8, device=self.device)
            self.mtp_k_cache[self._pagina_scratch_captura].zero_()
            self.mtp_v_cache[self._pagina_scratch_captura].zero_()
            self.mtp_idx_cache[self._pagina_scratch_captura].zero_()
        else:
            self.mtp_k_cache = None
            self.mtp_v_cache = None
            self.mtp_idx_cache = None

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
        self._buf_qkv_gate = torch.empty((M_MAX, 30720), dtype=torch.bfloat16, device=self.device)
        self._buf_qkv_c = torch.empty((M_MAX, GDP_CONV_DIM_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_gate_c = torch.empty((M_MAX, 2560), dtype=torch.bfloat16, device=self.device)
        self._buf_decay_beta = torch.empty((M_MAX, 160), dtype=torch.bfloat16, device=self.device)
        self._buf_dec_c = torch.empty((M_MAX, GDP_CABECAS_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_bet_c = torch.empty((M_MAX, 120), dtype=torch.bfloat16, device=self.device)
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
        self._buf_dsa_qkv = torch.empty((M_MAX, 8704), dtype=torch.bfloat16, device=self.device)
        self._buf_dsa_q = torch.empty((M_MAX, 8192), dtype=torch.bfloat16, device=self.device)
        self._buf_dsa_k = torch.empty((M_MAX, 256), dtype=torch.bfloat16, device=self.device)
        self._buf_dsa_v = torch.empty((M_MAX, 256), dtype=torch.bfloat16, device=self.device)
        self._buf_dsa_pout = torch.empty((M_MAX, self._n_splits_dsa, 32, 256), dtype=torch.float32, device=self.device)
        self._buf_dsa_plse = torch.empty((M_MAX, self._n_splits_dsa, 32), dtype=torch.float32, device=self.device)
        self._buf_dsa_aout = torch.empty((M_MAX, 32, 256), dtype=torch.bfloat16, device=self.device)
        self._buf_idx_qln = torch.empty((M_MAX, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        self._buf_idx_qb = torch.empty((M_MAX, 1024), dtype=torch.bfloat16, device=self.device)
        self._buf_idx_kw = torch.empty((M_MAX, 136), dtype=torch.bfloat16, device=self.device)
        self._buf_idx_ik = torch.empty((M_MAX, 128), dtype=torch.bfloat16, device=self.device)
        self._buf_idx_iw = torch.empty((M_MAX, 8), dtype=torch.bfloat16, device=self.device)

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
        self._buf_splitk_parc_par = torch.empty_like(self._buf_splitk_parc)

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
        self._buf_mtp_chain_err_host = self._buf_mtp_chain_err_host_pp[0]
        self._buf_pos_base = torch.zeros((B,), dtype=torch.int32, device=self.device)
        self._buf_pos_cur_dev = torch.zeros((B,), dtype=torch.int32, device=self.device)
        self._buf_pos_base_host = torch.zeros((B,), dtype=torch.int32, pin_memory=True)

        # Prefill MoE tile builder GPU (elimina 36 .cpu().tolist() syncs por chunk!)
        self._buf_prefill_tile_meta = torch.empty((4096, 3), dtype=torch.int32, device=self.device)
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
        self._buf_params_lote_gpu = torch.zeros((B, 8), dtype=torch.int32, device=self.device)
        self._buf_params_lote_host = torch.zeros((B, 8), dtype=torch.int32, pin_memory=True)
        self._rng_seed_base = secrets.randbits(64)
        self._rng_passo_seq = 0
        self._buf_poda_host_pp = torch.empty((2, 2, M_MAX), dtype=torch.int32, pin_memory=True)
        self._buf_poda_host = self._buf_poda_host_pp[0]

        self._buf_spec_n_aceitos = torch.ones((B,), dtype=torch.int32, device=self.device)
        self._buf_spec_emit = torch.zeros((M_MAX,), dtype=torch.int32, device=self.device)
        self._buf_spec_host = torch.empty((B, 1 + self._max_t_spec), dtype=torch.int32, pin_memory=True)
        self._buf_spec_na_host_pp = torch.zeros((2, B), dtype=torch.int32, pin_memory=True)
        self._buf_spec_na_host = self._buf_spec_na_host_pp[0]
        self._buf_spec_emit_host_pp = torch.zeros((2, M_MAX), dtype=torch.int32, pin_memory=True)
        self._buf_spec_emit_host = self._buf_spec_emit_host_pp[0]

        # Buffers estáticos do indexador DSA (>2048) para captura HIP Graph em buckets de contexto até 1M
        self._buf_idx_scores_cap = min(self.contexto_maximo, CONTEXTO_MAXIMO_MISTRAL5)
        self._buf_idx_scores = torch.empty((M_MAX, self._buf_idx_scores_cap), dtype=torch.float32, device=self.device)
        self._buf_idx_topk = torch.empty((M_MAX, self.dsa_topk), dtype=torch.int32, device=self.device)
        self._buf_dec_topk_s1_vals = torch.empty((M_MAX, 32 * self.dsa_topk), dtype=torch.float32, device=self.device)
        self._buf_dec_topk_s1_idx = torch.empty((M_MAX, 32 * self.dsa_topk), dtype=torch.int32, device=self.device)
        self._buf_dec_topk_s2_idx = torch.empty((M_MAX, self.dsa_topk), dtype=torch.int32, device=self.device)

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

    def _alocar_paginas_seq(self, n_pags: int) -> list[int]:
        """Reserva `n_pags` páginas físicas livres do pool DSA (via alocador CoW quando presente).

        @param n_pags Quantidade de páginas a reservar.
        @return Lista de IDs físicos de página.
        @throws RuntimeError Se não houver páginas livres suficientes.
        @llmdoc Alocação O(n_pags) protegida sob `_lock`; mantém fallback compatível com stub CPU.
        """
        aloc = getattr(self, "_alocador_paginas", None)
        if aloc is not None:
            return aloc.alocar(n_pags)
        if len(self._paginas_livres) < n_pags:
            raise RuntimeError(f"DSA KV pool exhausted: need {n_pags}, free {len(self._paginas_livres)}")
        pags = self._paginas_livres[-n_pags:]
        del self._paginas_livres[-n_pags:]
        return pags

    def _liberar_paginas_seq(self, pags: list[int]) -> None:
        """Devolve páginas reservadas ao pool livre (decrementando `refcount` CoW quando aplicável).

        @param pags Lista de IDs físicos de página.
        @return None
        @llmdoc Chamado no encerramento de cada requisição ou em erro.
        """
        if not pags:
            return
        aloc = getattr(self, "_alocador_paginas", None)
        if aloc is not None:
            aloc.liberar(pags)
        else:
            self._paginas_livres.extend(pags)

    def _isolar_pagina_se_compartilhada(
        self,
        paginas: list[int],
        idx_pag: int,
        bt_row: int | None = None,
    ) -> int:
        """Garante exclusividade CoW da página `paginas[idx_pag]` antes de qualquer escrita parcial.

        @param paginas Lista mutável de páginas físicas da sequência.
        @param idx_pag Índice lógico da página na sequência.
        @param bt_row Linha opcional em `self._buf_block_table` a atualizar quando a página for isolada.
        @return ID físico exclusivo após eventual isolamento CoW.
        @llmdoc No-op O(1) quando `refcount <= 1`; copia 1 única página (`< 600 KiB`) se compartilhada.
        """
        aloc = getattr(self, "_alocador_paginas", None)
        pag = paginas[idx_pag]
        if aloc is None or aloc.refcount(pag) <= 1:
            return pag
        nova = aloc.isolar_pagina_cow(
            pag,
            self.dsa_kv_cache,
            self.dsa_idx_cache,
            self.mtp_k_cache,
            self.mtp_v_cache,
            self.mtp_idx_cache,
        )
        paginas[idx_pag] = nova
        if bt_row is not None:
            self._buf_block_table[bt_row, idx_pag] = nova
        return nova

    def _adquirir_vaga(self) -> int:
        """Adquire uma vaga livre (`0..vagas-1`) sob trava curta, liberando `self._lock` imediatamente após.

        @return Índice da vaga reservada.
        @throws RuntimeError Se o motor tiver sido encerrado durante a espera.
        @llmdoc Impede que um cliente lento no socket retenha `self._lock` ou bloqueie demais vagas (A15/A48).
        """
        with self._vaga_cond:
            while not self._vagas_livres and not self._fechado:
                self._vaga_cond.wait(timeout=0.5)
            if self._fechado:
                raise RuntimeError("MotorMistral5MI350 is closed")
            return self._vagas_livres.pop(0)

    def _definir_pos_vaga(self, vaga: int, pos: int) -> None:
        """Atualiza a posição de contexto ativa da `vaga` para telemetria do dashboard em O(1).

        @param vaga Índice da vaga (`0..vagas-1`).
        @param pos Quantidade atual de tokens residentes na vaga (`0` quando livre).
        @return None
        @llmdoc Tolerante a stubs CPU que não inicializam `_posicoes_vagas` via `__init__`.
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
        with self._vaga_cond:
            self._definir_pos_vaga(vaga, 0)
            if vaga not in self._vagas_livres:
                self._vagas_livres.append(vaga)
                self._vagas_livres.sort()
            if self._ultima_vaga_bt0 == vaga:
                self._ultima_vaga_bt0 = -1
            self._vaga_cond.notify_all()

    def _adquirir_vagas(self, n: int) -> list[int]:
        """Adquire `n` vagas simultâneas (`1..self.vagas`) para execução em lote `gerar_lote_ids`.

        @param n Quantidade de vagas solicitadas.
        @return Lista ordenada de `n` índices de vaga.
        @throws RuntimeError Se o motor for encerrado durante a espera.
        @llmdoc Garante isolamento entre requisições concorrentes de streaming e chamadas em lote.
        """
        with self._vaga_cond:
            while len(self._vagas_livres) < n and not self._fechado:
                self._vaga_cond.wait(timeout=0.5)
            if self._fechado:
                raise RuntimeError("MotorMistral5MI350 is closed")
            escolhidas = self._vagas_livres[:n]
            del self._vagas_livres[:n]
            return escolhidas

    def _liberar_vagas(self, vagas_lote: list[int]) -> None:
        """Devolve múltiplas vagas ao pool e notifica consumidores aguardando vaga.

        @param vagas_lote Lista de índices de vaga a liberar.
        @return None
        @llmdoc Mantém `_vagas_livres` ordenada para alocação determinística e zera `_posicoes_vagas`.
        """
        with self._vaga_cond:
            for v in vagas_lote:
                self._definir_pos_vaga(v, 0)
                if v not in self._vagas_livres:
                    self._vagas_livres.append(v)
            self._vagas_livres.sort()
            self._ultima_vaga_bt0 = -1
            self._vaga_cond.notify_all()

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

    def _entrar_secao_externa_exclusiva(self) -> bool:
        """Pausa o escalonador contínuo e drena eventual `_voo_m5` até o término da chamada externa.

        @return `True` se `_pausar_overlap_externo` foi incrementado e deve ser liberado em `_sair_secao_externa_exclusiva`.
        @llmdoc Mantém o escalonador pausado durante toda a execução de `_gerar_ids_iter` ou `gerar_lote_ids` (inclusive
                entre chunks/yields), impedindo corrupção concorrente dos buffers estáticos de GPU (`A7`).
        """
        th = getattr(self, "_thread_escalonador", None)
        if th is None or not th.is_alive() or th is threading.current_thread():
            with self._lock:
                self._lote_assinatura_ativa = ()
                self._lote_em_mtp = False
                self._ultima_vaga_bt0 = -1
            return False
        with self._cond_escalonador:
            self._pausar_overlap_externo += 1
            self._cond_escalonador.notify_all()
        try:
            while True:
                with self._lock:
                    if self._voo_m5 is None:
                        self._lote_assinatura_ativa = ()
                        self._lote_em_mtp = False
                        self._ultima_vaga_bt0 = -1
                        return True
                with self._cond_escalonador:
                    self._cond_escalonador.notify_all()
                    self._cond_escalonador.wait(timeout=0.005)
        except BaseException:
            with self._cond_escalonador:
                self._pausar_overlap_externo = max(0, self._pausar_overlap_externo - 1)
                self._cond_escalonador.notify_all()
            raise

    def _sair_secao_externa_exclusiva(self, pausou: bool) -> None:
        """Encerra a seção exclusiva externa, invalida assinaturas de lote e acorda o escalonador contínuo.

        @param pausou Retorno booleano de `_entrar_secao_externa_exclusiva`.
        @return None
        @llmdoc Sempre chamado no `finally` de `_gerar_ids_iter` e `gerar_lote_ids` (`A7`).
        """
        with self._lock:
            self._lote_assinatura_ativa = ()
            self._lote_em_mtp = False
            self._ultima_vaga_bt0 = -1
        if pausou:
            with self._cond_escalonador:
                self._pausar_overlap_externo = max(0, self._pausar_overlap_externo - 1)
                self._cond_escalonador.notify_all()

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
        split_k: int = 1,
        stream_ptr: int | None = None,
        splitk_buf: torch.Tensor | None = None,
    ) -> None:
        """Despacha GEMM/GEMV BF16 otimizada para decode (`M <= 32`) com cargas NT.

        @param X Ativações `[M, K]` BF16.
        @param W Pesos `[N, K]` BF16.
        @param out Saída `[M, N]` BF16.
        @param aplicar_relu2 `1` para aplicar `clamped_relu2(16.0)` na saída.
        @param split_k Parâmetro legado mantido por compatibilidade.
        @param stream_ptr Ponteiro opcional `hipStream_t` (usa o stream corrente quando `None`).
        @param splitk_buf Buffer parcial Split-K opcional isolado para execução dual-stream.
        @return None
        @llmdoc Usa `mk_m5_gemm_bf16_mfma_m32_sk_nt` / `mk_m5_gemm_bf16_mfma_m32_nt` em `17 <= M <= 32`
                (com fallback em duas fatias `<= 16` se `.so` antigo), `m16` em `2 <= M <= 16` e `gemv` em `M == 1`.
        """
        M, K = X.shape
        N = W.shape[0]
        st = self._stream_ptr() if stream_ptr is None else int(stream_ptr)
        sk_buf = self._buf_splitk_parc if splitk_buf is None else splitk_buf
        _ = split_k
        if 17 <= M <= 32:
            fn_m32_sk = getattr(self, "_fn_gemm_m32_sk_nt", None)
            fn_m32 = getattr(self, "_fn_gemm_m32_nt", None)
            if fn_m32 is not None:
                if 512 < N <= 5632 and K >= 5632 and fn_m32_sk is not None:
                    sk = 4 if (N <= 1536 or K >= 16384) else 3
                    _checar_rc(
                        fn_m32_sk(
                            X.data_ptr(), W.data_ptr(), sk_buf[:M].data_ptr(), out.data_ptr(),
                            M, N, K, sk, aplicar_relu2, 0, self.clamp_scale, st,
                        ),
                        "mk_m5_gemm_bf16_mfma_m32_sk_nt",
                    )
                    return
                _checar_rc(
                    fn_m32(
                        X.data_ptr(), W.data_ptr(), out.data_ptr(),
                        M, N, K, aplicar_relu2, 0, self.clamp_scale, st,
                    ),
                    "mk_m5_gemm_bf16_mfma_m32_nt",
                )
                return
            # Fallback limpo para `.so` antigo sem m32: divide em 2 fatias <= 16 (HIP-Graph-safe)
            self._gemm_bf16_decode(
                X[:16], W, out[:16], aplicar_relu2=aplicar_relu2, stream_ptr=st, splitk_buf=sk_buf,
            )
            self._gemm_bf16_decode(
                X[16:M], W, out[16:M], aplicar_relu2=aplicar_relu2, stream_ptr=st, splitk_buf=sk_buf,
            )
            return
        if 2 <= M <= 16:
            # Split-K determinístico para saturar 256 CUs quando N <= 5632 e K >= 5632 (elimina cauda de onda!)
            if 512 < N <= 5632 and K >= 5632:
                sk = 4 if (N <= 1536 or K >= 16384) else 3
                _checar_rc(
                    self.lib.mk_m5_gemm_bf16_mfma_m16_sk_nt(
                        X.data_ptr(), W.data_ptr(), sk_buf[:M].data_ptr(), out.data_ptr(),
                        M, N, K, sk, aplicar_relu2, 0, self.clamp_scale, st,
                    ),
                    "mk_m5_gemm_bf16_mfma_m16_sk_nt",
                )
                return
            _checar_rc(
                self.lib.mk_m5_gemm_bf16_mfma_m16_nt(
                    X.data_ptr(), W.data_ptr(), out.data_ptr(),
                    M, N, K, aplicar_relu2, 0, self.clamp_scale, st,
                ),
                "mk_m5_gemm_bf16_mfma_m16_nt",
            )
            return
        _checar_rc(
            self.lib.mk_m5_gemv_bf16_nt(
                X.data_ptr(), W.data_ptr(), out.data_ptr(),
                M, N, K, aplicar_relu2, self.clamp_scale, st,
            ),
            "mk_m5_gemv_bf16_nt",
        )

    @staticmethod
    def _f32_para_i32_bits(val: float) -> int:
        """Reinterpreta os 32 bits IEEE-754 de um `float32` como inteiro `int32` com sinal para buffers Torch.

        @param val Valor em ponto flutuante.
        @return Inteiro Python no intervalo `[-2^31, 2^31 - 1]` com padrão de bits idêntico.
        @llmdoc Usado ao empacotar `params_lote_u32` para `mk_m5_poda2_amostrar_leviathan_bf16`.
        """
        return struct.unpack("<i", struct.pack("<f", float(val)))[0]

    @staticmethod
    def _u32_para_i32_bits(val: int) -> int:
        """Reinterpreta um inteiro `uint32` (`0..2^32 - 1`) como `int32` com sinal preservando os 32 bits.

        @param val Inteiro sem sinal de 32 bits.
        @return Inteiro Python no intervalo `[-2^31, 2^31 - 1]`.
        @llmdoc Evita `OverflowError` ao gravar sementes 32-bit `>= 2^31` em tensores `torch.int32`.
        """
        return struct.unpack("<i", struct.pack("<I", int(val) & 0xFFFFFFFF))[0]

    def _elegivel_poda2_gpu_params(
        self,
        *,
        temperatura: float,
        top_p: float,
        min_p: float,
        presence_penalty: float,
        greedy_poda: bool,
    ) -> bool:
        """Avalia se uma configuração de amostragem pode rodar CABECA-PODA2 + Leviathan `δ=0` 100% em GPU.

        @param temperatura Temperatura de amostragem (`0.0` ou `> 0.0`).
        @param top_p Nucleus sampling (`<= 0.0` equivale a argmax determinístico).
        @param min_p Filtro relativo ao pico (`> 0.0` habilita margem de poda exata `-T * log(min_p)`).
        @param presence_penalty Penalidade de presença (`0.0` exigido no caminho GPU).
        @param greedy_poda True quando já elegível para PODA2 greedy puro.
        @return `True` se o caminho GPU `mk_m5_poda2_amostrar_leviathan_bf16` for 100% lossless (`δ=0`).
        @llmdoc Pedidos com `presence_penalty != 0.0` ou `T > 0` com `min_p == 0.0` e `top_p > 0.0` permanecem no
                caminho de fallback exato em FP32 (`F.linear` + `_verificar_bloco_estocastico_delta0`).
        """
        return bool(
            self.usar_poda2
            and self.poda_w_i8 is not None
            and getattr(self, "_fn_poda2_amostrar_lev", None) is not None
            and presence_penalty == 0.0
            and (greedy_poda or (temperatura > 0.0 and (min_p > 0.0 or top_p <= 0.0)))
        )

    def _elegivel_poda2_gpu_m5(self, trab: _TrabalhoM5) -> bool:
        """Indica se `trab` pode executar CABECA-PODA2 + amostrador/Leviathan `δ=0` dentro do HIP Graph.

        @param trab Descritor da requisição ativa no escalonador contínuo.
        @return `True` se `trab` atende a todas as pré-condições de 100% lossless (`δ=0`) em GPU.
        @llmdoc Delega a `_elegivel_poda2_gpu_params` garantindo critério único entre scheduler e `_gerar_ids_iter`.
        """
        return self._elegivel_poda2_gpu_params(
            temperatura=trab.temperatura,
            top_p=trab.top_p,
            min_p=trab.min_p,
            presence_penalty=trab.presence_penalty,
            greedy_poda=trab.greedy_poda,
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
        @llmdoc `margem_poda = -T * log(min_p) + 1e-4` garante cobertura 100% lossless do suporte ativo de `min_p`.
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
        host = self._buf_params_lote_host
        host[row_idx, 0] = self._u32_para_i32_bits(flags_u)
        host[row_idx, 1] = self._f32_para_i32_bits(inv_temp)
        host[row_idx, 2] = self._f32_para_i32_bits(top_p_f)
        host[row_idx, 3] = self._f32_para_i32_bits(min_p_f)
        host[row_idx, 4] = self._u32_para_i32_bits(top_k_u)
        host[row_idx, 5] = self._f32_para_i32_bits(margem_poda)
        host[row_idx, 6] = self._u32_para_i32_bits(seed64 & 0xFFFFFFFF)
        host[row_idx, 7] = self._u32_para_i32_bits((seed64 >> 32) & 0xFFFFFFFF)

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

    def _preencher_params_unico_gpu_m5(
        self,
        *,
        temperatura: float,
        top_p: float,
        top_k: int,
        min_p: float,
    ) -> None:
        """Empacota parâmetros `[1, 8]` uint32 e semente 64-bit fresca para o caminho `B=1` (`_gerar_ids_iter`).

        @param temperatura Temperatura da requisição.
        @param top_p Nucleus sampling.
        @param top_k Top-K sampling.
        @param min_p Filtro relativo ao pico.
        @return None
        @llmdoc Espelha `_preencher_params_lote_gpu_m5` para chamadas diretas fora do escalonador contínuo.
        """
        self._rng_passo_seq += 1
        self._empacotar_linha_params_gpu(
            0,
            temperatura=temperatura,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            seq_base=self._rng_passo_seq,
        )
        self._buf_params_lote_gpu[:1].copy_(self._buf_params_lote_host[:1], non_blocking=True)

    def _commit_gdp_spec_all(self, B: int, T: int) -> None:
        """Consolida os snapshots GDP especulativos das 40 camadas em 1 lançamento GPU (ou fallback por camada).

        @param B Número de vagas no lote (`1..vagas`).
        @param T Tamanho do bloco especulativo (`1..8`).
        @return None
        @llmdoc Usa `mk_m5_gdp_commit_spec_all` quando disponível na biblioteca nativa (reduzindo 40 lançamentos
                para 1 dentro e fora do HIP Graph), mantendo fallback limpo para `.so` antigo e stubs de teste CPU.
        """
        st = self._stream_ptr()
        sl_p = self._buf_slot_ids[:B].data_ptr()
        na_p = self._buf_spec_n_aceitos[:B].data_ptr()
        fn_all = getattr(self, "_fn_gdp_commit_all", None)
        if (
            fn_all is not None
            and getattr(self, "_buf_gdp_conv_ring_ptrs", None) is not None
            and getattr(self, "_buf_gdp_conv_state_ptrs", None) is not None
            and getattr(self, "_buf_gdp_S_snap_ptrs", None) is not None
            and getattr(self, "_buf_gdp_S_pool_ptrs", None) is not None
        ):
            _checar_rc(
                fn_all(
                    self._buf_gdp_conv_ring_ptrs.data_ptr(),
                    self._buf_gdp_conv_state_ptrs.data_ptr(),
                    self._buf_gdp_S_snap_ptrs.data_ptr(),
                    self._buf_gdp_S_pool_ptrs.data_ptr(),
                    sl_p,
                    na_p,
                    self.num_gdp,
                    B,
                    T,
                    st,
                ),
                "mk_m5_gdp_commit_spec_all",
            )
            return
        for gi in range(self.num_gdp):
            _checar_rc(
                self.lib.mk_m5_gdp_commit_spec(
                    self._buf_gdp_conv_ring[gi].data_ptr(),
                    self.gdp_conv[gi].data_ptr(),
                    self._buf_gdp_S_snap[gi].data_ptr(),
                    self.gdp_S[gi].data_ptr(),
                    sl_p,
                    na_p,
                    B,
                    T,
                    st,
                ),
                "mk_m5_gdp_commit_spec",
            )

    def _dsa_topk_em_buffers(self, scores_idx: torch.Tensor, M: int, max_seq_len: int) -> int:
        """Seleciona os `dsa_topk` (`2048`) maiores índices por token usando kernels nativos HIP-Graph-safe.

        @param scores_idx Tensor contíguo `[M, max_seq_len]` FP32 produzido pelo indexador DSA.
        @param M Número de tokens no passo (`1.._m_max_scratch`).
        @param max_seq_len Comprimento de contexto da janela (`> dsa_topk`).
        @return Endereço inteiro GPU de `self._buf_idx_topk[:M]`.
        @llmdoc Elimina `torch.topk` (e suas alocações temporárias) no decode/MTP: usa `mk_m5_dsa_topk2048_radix_f32`
                em `max_seq_len <= 16384` e `mk_m5_dsa_topk2048_split_f32` em `> 16384` com escalonamento dinâmico
                (`n_splits = 4 / 8 / 16 / 32` até `1M` limitado à capacidade do buffer `s1`), mantendo fallback
                para `torch.topk` somente se nenhum símbolo nativo estiver carregado.
        """
        st = self._stream_ptr()
        fn_radix = getattr(self, "_fn_dsa_topk2048_radix", None)
        fn_split = getattr(self, "_fn_dsa_topk2048_split", None)
        if 1 <= self.dsa_topk <= 2048 and max_seq_len >= self.dsa_topk:
            s1_vals = getattr(self, "_buf_dec_topk_s1_vals", None)
            s1_idx = getattr(self, "_buf_dec_topk_s1_idx", None)
            if (
                max_seq_len > 16384
                and fn_split is not None
                and s1_vals is not None
                and s1_idx is not None
            ):
                if max_seq_len <= 32768:
                    n_splits = 4
                elif max_seq_len <= 65536:
                    n_splits = 8
                elif max_seq_len <= 262144:
                    # Com Fase 2 em árvore multi-CTA em LDS, 16 splits vence 8 e 32 em 128k..256k para todo M (1..32).
                    n_splits = 16
                else:
                    # Em >256k (512k..1M), 32 splits com árvore 32->8->2->1 em LDS atinge 10.2x..13.5x para todo M.
                    n_splits = 32
                max_splits_buf = int(s1_vals.shape[1]) // max(1, self.dsa_topk)
                n_splits = min(32, max_splits_buf, n_splits, max_seq_len // self.dsa_topk)
                if n_splits >= 2:
                    _checar_rc(
                        fn_split(
                            scores_idx.data_ptr(),
                            s1_vals.data_ptr(),
                            s1_idx.data_ptr(),
                            self._buf_idx_topk[:M].data_ptr(),
                            M,
                            max_seq_len,
                            self.dsa_topk,
                            n_splits,
                            st,
                        ),
                        "mk_m5_dsa_topk2048_split_f32",
                    )
                    return self._buf_idx_topk[:M].data_ptr()
            if fn_radix is not None:
                _checar_rc(
                    fn_radix(
                        scores_idx.data_ptr(),
                        self._buf_idx_topk[:M].data_ptr(),
                        M,
                        max_seq_len,
                        self.dsa_topk,
                        st,
                    ),
                    "mk_m5_dsa_topk2048_radix_f32",
                )
                return self._buf_idx_topk[:M].data_ptr()
        topk_idx = torch.topk(scores_idx, k=self.dsa_topk, dim=-1).indices
        self._buf_idx_topk[:M].copy_(topk_idx)
        return self._buf_idx_topk[:M].data_ptr()

    def _gate_e_moe_decode_em_buffers(
        self,
        M: int,
        x_sc: torch.Tensor,
        gate_w: torch.Tensor,
        biases: torch.Tensor,
        down_w: torch.Tensor,
        w1_u8: torch.Tensor,
        s1_u8: torch.Tensor,
        w2_u8: torch.Tensor,
        s2_u8: torch.Tensor,
        norm_w: torch.Tensor,
        up_w: torch.Tensor,
        ffn_out: torch.Tensor,
        *,
        gate_down_w: torch.Tensor | None = None,
        stream_ptr: int | None = None,
        splitk_buf: torch.Tensor | None = None,
    ) -> None:
        """Executa gate + roteador top-10 + down + MoE MXFP4 + norm + up sobre buffers estáticos `[M, ...]`.

        @param M Número total de tokens (`1..32`).
        @param x_sc Entrada do MoE `[M, 5632]` BF16.
        @param gate_w Peso do gate `[512, 5632]` BF16.
        @param biases Viés FP32 `[512]`.
        @param down_w Projeção down `[1536, 5632]` BF16.
        @param w1_u8 Pesos W1 `[512, 7168, 768]` uint8.
        @param s1_u8 Escalas S1 `[512, 7168, 48]` uint8.
        @param w2_u8 Pesos W2 `[512, 1536, 3584]` uint8.
        @param s2_u8 Escalas S2 `[512, 1536, 224]` uint8.
        @param norm_w Peso `routed_expert_norm` `[1536]` BF16.
        @param up_w Projeção up `[5632, 1536]` BF16.
        @param ffn_out Saída `[M, 5632]` BF16.
        @param gate_down_w Peso fundido opcional `[2048, 5632]` BF16 (`gate` + `down`) para 1 único lançamento GPU.
        @param stream_ptr Ponteiro opcional `hipStream_t` para execução paralela dual-stream dentro do HIP Graph.
        @param splitk_buf Buffer parcial Split-K opcional isolado para o stream paralelo.
        @return None
        @llmdoc Quando `gate_down_w` e `mk_m5_gemm_bf16_gate_down_sk_decode_nt` (`M >= 2`, Split-K=4) ou
                `mk_m5_gemm_bf16_gate_down_decode_nt` estão disponíveis, funde `gate` FP32 e `down` BF16 em 1 único
                lançamento; em `M == 1` usa kernels 1-token; em `2 <= M <= 32` usa `mk_m5_moe_rotear_agrupar_fast`
                + `mk_m5_moe_m16/m32_persist_sem_agrupar` (com fallback limpo para `mk_m5_moe_m16/m32_mxfp4_bf16`).
                Todos os buffers internos tocados aqui são 100% disjuntos dos buffers do Mixer (GDP/DSA) e do Shared Expert.
        """
        st = self._stream_ptr() if stream_ptr is None else int(stream_ptr)
        sk_buf = splitk_buf if splitk_buf is not None else self._buf_splitk_parc
        fn_gd_sk_dec = getattr(self, "_fn_gemm_gate_down_sk_dec", None)
        fn_gd_dec = getattr(self, "_fn_gemm_gate_down_dec", None)
        fn_rot_agrupar_fast = getattr(self, "_fn_moe_rotear_agrupar_fast", None)
        fn_moe_m16_persist = getattr(self, "_fn_moe_m16_persist_sem_agrupar", None)
        fn_moe_m32_persist = getattr(self, "_fn_moe_m32_persist_sem_agrupar", None)

        if M >= 2 and gate_down_w is not None and fn_gd_sk_dec is not None:
            _checar_rc(
                fn_gd_sk_dec(
                    x_sc.data_ptr(),
                    gate_down_w.data_ptr(),
                    sk_buf.data_ptr(),
                    self._buf_gate_f32[:M].data_ptr(),
                    self._buf_moe_z[:M].data_ptr(),
                    M,
                    st,
                ),
                "mk_m5_gemm_bf16_gate_down_sk_decode_nt",
            )
        elif gate_down_w is not None and fn_gd_dec is not None:
            _checar_rc(
                fn_gd_dec(
                    x_sc.data_ptr(),
                    gate_down_w.data_ptr(),
                    self._buf_gate_f32[:M].data_ptr(),
                    self._buf_moe_z[:M].data_ptr(),
                    M,
                    st,
                ),
                "mk_m5_gemm_bf16_gate_down_decode_nt",
            )
        else:
            if M == 1:
                _checar_rc(
                    self.lib.mk_m5_gate_f32(x_sc.data_ptr(), gate_w.data_ptr(), self._buf_gate_f32[:1].data_ptr(), 1, st),
                    "mk_m5_gate_f32",
                )
            elif M <= 16:
                _checar_rc(
                    self.lib.mk_m5_gemm_bf16_mfma_m16_nt(
                        x_sc.data_ptr(), gate_w.data_ptr(), self._buf_gate_f32[:M].data_ptr(),
                        M, NUM_ESPECIALISTAS_M5, DIM_OCULTA_M5, 0, 1, self.clamp_scale, st,
                    ),
                    "mk_m5_gemm_bf16_mfma_m16_nt",
                )
            else:
                fn_m32 = getattr(self, "_fn_gemm_m32_nt", None)
                if fn_m32 is not None:
                    _checar_rc(
                        fn_m32(
                            x_sc.data_ptr(), gate_w.data_ptr(), self._buf_gate_f32[:M].data_ptr(),
                            M, NUM_ESPECIALISTAS_M5, DIM_OCULTA_M5, 0, 1, self.clamp_scale, st,
                        ),
                        "mk_m5_gemm_bf16_mfma_m32_nt",
                    )
                else:
                    # Fallback `.so` antigo: duas fatias m16_nt (saida_f32=1) preservando logits FP32 exatos.
                    _checar_rc(
                        self.lib.mk_m5_gemm_bf16_mfma_m16_nt(
                            x_sc[:16].data_ptr(), gate_w.data_ptr(), self._buf_gate_f32[:16].data_ptr(),
                            16, NUM_ESPECIALISTAS_M5, DIM_OCULTA_M5, 0, 1, self.clamp_scale, st,
                        ),
                        "mk_m5_gemm_bf16_mfma_m16_nt",
                    )
                    _checar_rc(
                        self.lib.mk_m5_gemm_bf16_mfma_m16_nt(
                            x_sc[16:M].data_ptr(), gate_w.data_ptr(), self._buf_gate_f32[16:M].data_ptr(),
                            M - 16, NUM_ESPECIALISTAS_M5, DIM_OCULTA_M5, 0, 1, self.clamp_scale, st,
                        ),
                        "mk_m5_gemm_bf16_mfma_m16_nt",
                    )
            self._gemm_bf16_decode(x_sc, down_w, self._buf_moe_z[:M], stream_ptr=st, splitk_buf=splitk_buf)

        if M == 1:
            _checar_rc(
                self.lib.mk_m5_moe_rotear_sigmoid_topk10(
                    self._buf_gate_f32[:1].data_ptr(), biases.data_ptr(),
                    self._buf_topk_ids[:1].data_ptr(), self._buf_topk_w[:1].data_ptr(),
                    self.routed_scale, 1, st,
                ),
                "mk_m5_moe_rotear_sigmoid_topk10",
            )
            _checar_rc(
                self.lib.mk_m5_moe_decode_w1_mxfp4_bf16(
                    self._buf_moe_z[:1].data_ptr(), self._buf_topk_ids[:1].data_ptr(),
                    w1_u8.data_ptr(), s1_u8.data_ptr(),
                    self._buf_moe_h[:1].data_ptr(), self.clamp_scale, 1, st,
                ),
                "mk_m5_moe_decode_w1_mxfp4_bf16",
            )
            _checar_rc(
                self.lib.mk_m5_moe_decode_w2_norm_mxfp4_bf16(
                    self._buf_moe_h[:1].data_ptr(), self._buf_topk_ids[:1].data_ptr(),
                    self._buf_topk_w[:1].data_ptr(), w2_u8.data_ptr(), s2_u8.data_ptr(),
                    self._buf_moe_parc[:1].data_ptr(), norm_w.data_ptr(),
                    self._buf_moe_znorm[:1].data_ptr(), self.eps, 1, st,
                ),
                "mk_m5_moe_decode_w2_norm_mxfp4_bf16",
            )
        elif M <= 16:
            if fn_rot_agrupar_fast is not None and fn_moe_m16_persist is not None:
                _checar_rc(
                    fn_rot_agrupar_fast(
                        self._buf_gate_f32[:M].data_ptr(), biases.data_ptr(),
                        self._buf_topk_ids[:M].data_ptr(), self._buf_topk_w[:M].data_ptr(),
                        self._buf_moe_uniq_eid.data_ptr(), self._buf_moe_uniq_cnt.data_ptr(),
                        self._buf_moe_uniq_tks.data_ptr(), self._buf_moe_d_nu.data_ptr(),
                        self.routed_scale, M, 16, st,
                    ),
                    "mk_m5_moe_rotear_agrupar_fast",
                )
                _checar_rc(
                    fn_moe_m16_persist(
                        self._buf_moe_z[:M].data_ptr(), self._buf_topk_w[:M].data_ptr(),
                        w1_u8.data_ptr(), s1_u8.data_ptr(), w2_u8.data_ptr(), s2_u8.data_ptr(),
                        norm_w.data_ptr(),
                        self._buf_moe_uniq_eid.data_ptr(), self._buf_moe_uniq_cnt.data_ptr(),
                        self._buf_moe_uniq_tks.data_ptr(), self._buf_moe_d_nu.data_ptr(),
                        self._buf_moe_h[:M].data_ptr(), self._buf_moe_parc[:M].data_ptr(),
                        self._buf_moe_znorm[:M].data_ptr(),
                        self.clamp_scale, self.eps, M, st,
                    ),
                    "mk_m5_moe_m16_persist_sem_agrupar",
                )
            else:
                _checar_rc(
                    self.lib.mk_m5_moe_rotear_sigmoid_topk10(
                        self._buf_gate_f32[:M].data_ptr(), biases.data_ptr(),
                        self._buf_topk_ids[:M].data_ptr(), self._buf_topk_w[:M].data_ptr(),
                        self.routed_scale, M, st,
                    ),
                    "mk_m5_moe_rotear_sigmoid_topk10",
                )
                _checar_rc(
                    self.lib.mk_m5_moe_m16_mxfp4_bf16(
                        self._buf_moe_z[:M].data_ptr(), self._buf_topk_ids[:M].data_ptr(),
                        self._buf_topk_w[:M].data_ptr(),
                        w1_u8.data_ptr(), s1_u8.data_ptr(), w2_u8.data_ptr(), s2_u8.data_ptr(),
                        norm_w.data_ptr(),
                        self._buf_moe_uniq_eid.data_ptr(), self._buf_moe_uniq_cnt.data_ptr(),
                        self._buf_moe_uniq_tks.data_ptr(), self._buf_moe_d_nu.data_ptr(),
                        self._buf_moe_h[:M].data_ptr(), self._buf_moe_parc[:M].data_ptr(),
                        self._buf_moe_znorm[:M].data_ptr(),
                        self.clamp_scale, self.eps, M, st,
                    ),
                    "mk_m5_moe_m16_mxfp4_bf16",
                )
        else:
            if fn_rot_agrupar_fast is not None and fn_moe_m32_persist is not None:
                _checar_rc(
                    fn_rot_agrupar_fast(
                        self._buf_gate_f32[:M].data_ptr(), biases.data_ptr(),
                        self._buf_topk_ids[:M].data_ptr(), self._buf_topk_w[:M].data_ptr(),
                        self._buf_moe_uniq_eid.data_ptr(), self._buf_moe_uniq_cnt.data_ptr(),
                        self._buf_moe_uniq_tks.data_ptr(), self._buf_moe_d_nu.data_ptr(),
                        self.routed_scale, M, 32, st,
                    ),
                    "mk_m5_moe_rotear_agrupar_fast",
                )
                _checar_rc(
                    fn_moe_m32_persist(
                        self._buf_moe_z[:M].data_ptr(), self._buf_topk_w[:M].data_ptr(),
                        w1_u8.data_ptr(), s1_u8.data_ptr(), w2_u8.data_ptr(), s2_u8.data_ptr(),
                        norm_w.data_ptr(),
                        self._buf_moe_uniq_eid.data_ptr(), self._buf_moe_uniq_cnt.data_ptr(),
                        self._buf_moe_uniq_tks.data_ptr(), self._buf_moe_d_nu.data_ptr(),
                        self._buf_moe_h[:M].data_ptr(), self._buf_moe_parc[:M].data_ptr(),
                        self._buf_moe_znorm[:M].data_ptr(),
                        self.clamp_scale, self.eps, M, st,
                    ),
                    "mk_m5_moe_m32_persist_sem_agrupar",
                )
            else:
                _checar_rc(
                    self.lib.mk_m5_moe_rotear_sigmoid_topk10(
                        self._buf_gate_f32[:M].data_ptr(), biases.data_ptr(),
                        self._buf_topk_ids[:M].data_ptr(), self._buf_topk_w[:M].data_ptr(),
                        self.routed_scale, M, st,
                    ),
                    "mk_m5_moe_rotear_sigmoid_topk10",
                )
                fn_moe_m32 = getattr(self, "_fn_moe_m32", None)
                if fn_moe_m32 is not None:
                    _checar_rc(
                        fn_moe_m32(
                            self._buf_moe_z[:M].data_ptr(), self._buf_topk_ids[:M].data_ptr(),
                            self._buf_topk_w[:M].data_ptr(),
                            w1_u8.data_ptr(), s1_u8.data_ptr(), w2_u8.data_ptr(), s2_u8.data_ptr(),
                            norm_w.data_ptr(),
                            self._buf_moe_uniq_eid.data_ptr(), self._buf_moe_uniq_cnt.data_ptr(),
                            self._buf_moe_uniq_tks.data_ptr(), self._buf_moe_d_nu.data_ptr(),
                            self._buf_moe_h[:M].data_ptr(), self._buf_moe_parc[:M].data_ptr(),
                            self._buf_moe_znorm[:M].data_ptr(),
                            self.clamp_scale, self.eps, M, st,
                        ),
                        "mk_m5_moe_m32_mxfp4_bf16",
                    )
                else:
                    for off_m in (0, 16):
                        mc = min(16, M - off_m)
                        _checar_rc(
                            self.lib.mk_m5_moe_m16_mxfp4_bf16(
                                self._buf_moe_z[off_m : off_m + mc].data_ptr(),
                                self._buf_topk_ids[off_m : off_m + mc].data_ptr(),
                                self._buf_topk_w[off_m : off_m + mc].data_ptr(),
                                w1_u8.data_ptr(), s1_u8.data_ptr(), w2_u8.data_ptr(), s2_u8.data_ptr(),
                                norm_w.data_ptr(),
                                self._buf_moe_uniq_eid.data_ptr(), self._buf_moe_uniq_cnt.data_ptr(),
                                self._buf_moe_uniq_tks.data_ptr(), self._buf_moe_d_nu.data_ptr(),
                                self._buf_moe_h[off_m : off_m + mc].data_ptr(),
                                self._buf_moe_parc[off_m : off_m + mc].data_ptr(),
                                self._buf_moe_znorm[off_m : off_m + mc].data_ptr(),
                                self.clamp_scale, self.eps, mc, st,
                            ),
                            "mk_m5_moe_m16_mxfp4_bf16",
                        )
        self._gemm_bf16_decode(self._buf_moe_znorm[:M], up_w, ffn_out, stream_ptr=st, splitk_buf=splitk_buf)

    def _obter_scores_idx_contiguos(self, M: int, max_seq_len: int) -> torch.Tensor:
        """Retorna tensor 100% contíguo `[M, max_seq_len]` FP32 para `mk_m5_dsa_indexer_scores_fp8`.

        @param M Número de tokens no passo (`1.._m_max_scratch`).
        @param max_seq_len Comprimento máximo de contexto da janela (`> dsa_topk`).
        @return Tensor `[M, max_seq_len]` FP32 com `stride == (max_seq_len, 1)` (sempre contíguo).
        @llmdoc Evita fatiamento não-contíguo `[:M, :max_seq_len]` (stride `_buf_idx_scores_cap != max_seq_len`),
                que causava leitura de lixo/`NaN` em `tok >= 1` quando `M > 1` e `2048 < max_seq_len < _buf_idx_scores_cap`.
        """
        if max_seq_len <= self._buf_idx_scores_cap:
            return self._buf_idx_scores.view(-1)[: M * max_seq_len].view(M, max_seq_len)
        return torch.empty((M, max_seq_len), dtype=torch.float32, device=self.device)

    def _passo_decode_em_buffers(
        self,
        B: int,
        usar_poda2_greedy: bool,
        max_seq_len: int,
        *,
        T: int = 1,
        modo_spec_gdp: bool = False,
        commit_greedy_spec: bool = False,
        modo_poda2_amostra: bool = False,
    ) -> None:
        """Executa 1 passo completo dos 52 blocos sobre buffers estáticos `[B * T, ...]` (100% HIP-Graph-safe!).

        @param B Número de sequências (`1..vagas`).
        @param usar_poda2_greedy Quando True, encerra com `mk_m5_poda2_greedy_bf16` (0-ULP).
        @param max_seq_len Limite superior de comprimento de sequência no lote (ativa indexador quando `> 2048`).
        @param T Tokens por sequência (`1` no decode padrão, `4` no MTP3, `6` no MTP5, `8` no MTP7/Lookup).
        @param modo_spec_gdp Quando True (`T > 1`), preserva `S_pool`/`conv_state` e grava snapshots.
        @param commit_greedy_spec Quando True, executa `verificar_bloco_greedy` + `_commit_gdp_spec_all` no grafo.
        @param modo_poda2_amostra Quando True, encerra com `mk_m5_poda2_amostrar_leviathan_bf16` (`T > 0 / min_p`,
                                  `δ = 0`) + `_commit_gdp_spec_all` quando `modo_spec_gdp=True`.
        @return None
        @llmdoc Zero alocações dinâmicas em `M = B * T <= 32`; usa Top-K nativo no DSA, `gate+down` fundido no MoE
                e commit GDP unificado em 1 único lançamento GPU.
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

        bl0 = self.blocos[0]
        _checar_rc(
            self.lib.mk_m5_wide_write_read_norm_bf16(
                streams.data_ptr(), 0, 0, 0, 0, self.max_forget,
                bl0.attn_r_logit.data_ptr(), bl0.attn_norm_w.data_ptr(), x_mixer.data_ptr(),
                bl0.sc_r_logit.data_ptr() if bl0.ffn == "moe" else 0,
                bl0.sc_norm_w.data_ptr() if bl0.ffn == "moe" else 0,
                x_sc.data_ptr() if bl0.ffn == "moe" else 0,
                self.eps, M, st,
            ),
            "mk_m5_wide_write_read_norm_bf16",
        )

        n_blocos = len(self.blocos)
        dual_stream_ativo = bool(
            getattr(self, "_usar_dual_stream_decode", False)
            and getattr(self, "_stream_moe_par", None) is not None
            and getattr(self, "_ev_moe_fork", None) is not None
            and getattr(self, "_ev_moe_join", None) is not None
            and getattr(self, "_buf_splitk_parc_par", None) is not None
        )
        fn_unpack_dsa_fund = getattr(self, "_fn_unpack_dsa_qkv_fundido", None)
        buf_dsa_qkv_idx = getattr(self, "_buf_dsa_qkv_idx", None)
        buf_qkv_gate_db = getattr(self, "_buf_qkv_gate_db", None)
        fn_gdp_spec_strided = getattr(self, "_fn_gdp_spec_strided", None)
        fn_gdp_comp_strided = getattr(self, "_fn_gdp_completo_strided", None)
        fn_dsa_kv_write_strided_fp8 = getattr(self, "_fn_dsa_kv_write_strided_fp8", None)
        fn_dsa_idx_k_write_strided = getattr(self, "_fn_dsa_idx_k_write_strided", None)
        fn_dsa_attn_splitkv_strided_fp8 = getattr(self, "_fn_dsa_attn_splitkv_strided_fp8", None)
        fn_dsa_idx_scores_dec_strided_mfma = getattr(self, "_fn_dsa_idx_scores_dec_strided_mfma", None)
        fn_idx_dec_mfma = getattr(self, "_fn_dsa_idx_scores_dec_mfma", None)
        fn_dsa_prefill_mfma_fp8 = getattr(self, "_fn_dsa_attn_prefill_mfma_fp8", None)
        usar_dsa_prefill_dec = bool(getattr(self, "_usar_dsa_prefill_no_decode", False)) and (
            fn_dsa_prefill_mfma_fp8 is not None
        )
        for bi in range(n_blocos):
            bl = self.blocos[bi]
            moe_em_paralelo = dual_stream_ativo and (bl.ffn == "moe")
            st_main_obj: torch.cuda.Stream | None = None
            if moe_em_paralelo:
                st_main_obj = torch.cuda.current_stream(self.device)
                self._ev_moe_fork.record(st_main_obj)
                self._stream_moe_par.wait_event(self._ev_moe_fork)
                self._gate_e_moe_decode_em_buffers(
                    M, x_sc, bl.moe_gate_w, bl.moe_biases, bl.moe_down_w,
                    bl.moe_w1_u8, bl.moe_s1_u8, bl.moe_w2_u8, bl.moe_s2_u8,
                    bl.moe_norm_w, bl.moe_up_w, ffn_out,
                    gate_down_w=bl.moe_gate_down_w,
                    stream_ptr=int(self._stream_moe_par.cuda_stream),
                    splitk_buf=self._buf_splitk_parc_par,
                )
                self._ev_moe_join.record(self._stream_moe_par)
            if bl.mixer == "gdp":
                bl_wqkv_gate_db = getattr(bl, "gdp_wqkv_gate_db", None)
                if (
                    bl_wqkv_gate_db is not None
                    and buf_qkv_gate_db is not None
                    and fn_gdp_spec_strided is not None
                    and fn_gdp_comp_strided is not None
                ):
                    qkv_gate_db = buf_qkv_gate_db[:M]
                    self._gemm_bf16_decode(x_mixer, bl_wqkv_gate_db, qkv_gate_db)
                    if modo_spec_gdp:
                        _checar_rc(
                            fn_gdp_spec_strided(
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
                        _checar_rc(
                            fn_gdp_comp_strided(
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
                else:
                    qkv_gate = self._buf_qkv_gate[:M]
                    decay_beta = self._buf_decay_beta[:M]
                    self._gemm_bf16_decode(x_mixer, bl.gdp_wqkv_gate, qkv_gate)
                    self._gemm_bf16_decode(x_mixer, bl.gdp_w_decay_beta, decay_beta)
                    if M == 1:
                        qkv_c = qkv_gate[:, :GDP_CONV_DIM_M5]
                        gate_c = qkv_gate[:, GDP_CONV_DIM_M5:]
                        dec_c = decay_beta[:, :GDP_CABECAS_M5]
                        bet_c = decay_beta[:, GDP_CABECAS_M5:]
                    else:
                        qkv_c = self._buf_qkv_c[:M]
                        gate_c = self._buf_gate_c[:M]
                        dec_c = self._buf_dec_c[:M]
                        bet_c = self._buf_bet_c[:M]
                        _checar_rc(
                            self.lib.mk_m5_unpack_gdp_qkv_bf16(
                                qkv_gate.data_ptr(), decay_beta.data_ptr(),
                                qkv_c.data_ptr(), gate_c.data_ptr(), dec_c.data_ptr(), bet_c.data_ptr(),
                                M, st,
                            ),
                            "mk_m5_unpack_gdp_qkv_bf16",
                        )
                    if modo_spec_gdp:
                        _checar_rc(
                            self.lib.mk_m5_gdp_spec_bf16(
                                qkv_c.data_ptr(), gate_c.data_ptr(), dec_c.data_ptr(), bet_c.data_ptr(),
                                self.gdp_conv[bl.gdp_idx].data_ptr(), self._buf_gdp_conv_ring[bl.gdp_idx].data_ptr(),
                                bl.gdp_conv_w.data_ptr(), bl.gdp_a_log.data_ptr(), bl.gdp_dt_bias.data_ptr(),
                                self.gdp_S[bl.gdp_idx].data_ptr(), self._buf_gdp_S_snap[bl.gdp_idx].data_ptr(),
                                slot_ids_ptr, self._buf_gdp_of32[:M].data_ptr(), bl.gdp_o_norm_w.data_ptr(),
                                self._buf_gdp_onorm[:M].data_ptr(),
                                B, T, self.gdp_lower_bound, self.eps, st,
                            ),
                            "mk_m5_gdp_spec_bf16",
                        )
                    else:
                        _checar_rc(
                            self.lib.mk_m5_gdp_completo_bf16(
                                qkv_c.data_ptr(), gate_c.data_ptr(), dec_c.data_ptr(), bet_c.data_ptr(),
                                self.gdp_conv[bl.gdp_idx].data_ptr(), bl.gdp_conv_w.data_ptr(),
                                bl.gdp_a_log.data_ptr(), bl.gdp_dt_bias.data_ptr(),
                                self.gdp_S[bl.gdp_idx].data_ptr(), slot_ids_ptr,
                                self._buf_gdp_of32[:M].data_ptr(), bl.gdp_o_norm_w.data_ptr(),
                                self._buf_gdp_onorm[:M].data_ptr(),
                                B, T, self.gdp_lower_bound, self.eps, st,
                            ),
                            "mk_m5_gdp_completo_bf16",
                        )
                self._gemm_bf16_decode(self._buf_gdp_onorm[:M], bl.gdp_wo, mixer_out)
            else:
                bl_wqkv_idx = getattr(bl, "dsa_wqkv_idx", None)
                usar_dsa_strided = (
                    (not usar_dsa_prefill_dec)
                    and bl_wqkv_idx is not None
                    and buf_dsa_qkv_idx is not None
                    and fn_dsa_kv_write_strided_fp8 is not None
                    and fn_dsa_idx_k_write_strided is not None
                    and fn_dsa_attn_splitkv_strided_fp8 is not None
                    and fn_dsa_idx_scores_dec_strided_mfma is not None
                )
                if usar_dsa_strided:
                    qkv_idx = buf_dsa_qkv_idx[:M]
                    self._gemm_bf16_decode(x_mixer, bl_wqkv_idx, qkv_idx)
                    _checar_rc(
                        fn_dsa_kv_write_strided_fp8(
                            qkv_idx.data_ptr(), self.dsa_kv_cache[bl.dsa_idx].data_ptr(),
                            kv_slot_map_ptr, M, self.tam_pagina, 8840, st,
                        ),
                        "mk_m5_dsa_kv_write_strided_fp8",
                    )
                    _checar_rc(
                        fn_dsa_idx_k_write_strided(
                            qkv_idx.data_ptr(), bl.idx_k_ln_w.data_ptr(), bl.idx_k_ln_b.data_ptr(),
                            self.dsa_idx_cache[bl.dsa_idx].data_ptr(), kv_slot_map_ptr,
                            self.idx_eps, 1e-10, M, self.tam_pagina, 8840, 8704, st,
                        ),
                        "mk_m5_dsa_indexer_k_write_strided_fp8",
                    )

                    topk_ptr = 0
                    if max_seq_len > self.dsa_topk:
                        _checar_rc(
                            self.lib.mk_m5_layernorm_bf16(
                                x_mixer.data_ptr(), bl.idx_q_ln_w.data_ptr(), bl.idx_q_ln_b.data_ptr(),
                                self._buf_idx_qln[:M].data_ptr(), self.idx_eps, M, DIM_OCULTA_M5, st,
                            ),
                            "mk_m5_layernorm_bf16",
                        )
                        self._gemm_bf16_decode(self._buf_idx_qln[:M], bl.idx_wq_b, self._buf_idx_qb[:M])
                        scores_idx = self._obter_scores_idx_contiguos(M, max_seq_len)
                        if B > 0 and T > 0 and B * T == M:
                            _checar_rc(
                                fn_dsa_idx_scores_dec_strided_mfma(
                                    self._buf_idx_qb[:M].data_ptr(),
                                    qkv_idx.data_ptr() + 8832 * 2,
                                    self.dsa_idx_cache[bl.dsa_idx].data_ptr(),
                                    bt_ptr, tok_to_req_ptr, seq_lens_ptr, scores_idx.data_ptr(),
                                    B, T, max_seq_len, self._max_pags_por_seq, self.tam_pagina, 8840, st,
                                ),
                                "mk_m5_dsa_indexer_scores_decode_strided_mfma_fp8",
                            )
                        else:
                            iw_tmp = qkv_idx[:, 8832:8840] if M == 1 else self._buf_idx_iw[:M]
                            if M > 1:
                                iw_tmp.copy_(qkv_idx[:, 8832:8840])
                            _checar_rc(
                                self.lib.mk_m5_dsa_indexer_scores_fp8(
                                    self._buf_idx_qb[:M].data_ptr(), iw_tmp.data_ptr(),
                                    self.dsa_idx_cache[bl.dsa_idx].data_ptr(), bt_ptr,
                                    tok_to_req_ptr, seq_lens_ptr, scores_idx.data_ptr(),
                                    M, max_seq_len, self._max_pags_por_seq, self.tam_pagina, st,
                                ),
                                "mk_m5_dsa_indexer_scores_fp8",
                            )
                        topk_ptr = self._dsa_topk_em_buffers(scores_idx, M, max_seq_len)

                    _checar_rc(
                        fn_dsa_attn_splitkv_strided_fp8(
                            qkv_idx.data_ptr(), self.dsa_kv_cache[bl.dsa_idx].data_ptr(), bt_ptr,
                            tok_to_req_ptr, seq_lens_ptr, topk_ptr,
                            self._buf_dsa_pout[:M].data_ptr(), self._buf_dsa_plse[:M].data_ptr(),
                            self._buf_dsa_aout[:M].data_ptr(),
                            M, self._max_pags_por_seq, self.tam_pagina, self.dsa_topk, self._n_splits_dsa, 8840, st,
                        ),
                        "mk_m5_dsa_attn_splitkv_strided_fp8",
                    )
                else:
                    if bl_wqkv_idx is not None and fn_unpack_dsa_fund is not None and buf_dsa_qkv_idx is not None:
                        qkv_idx = buf_dsa_qkv_idx[:M]
                        self._gemm_bf16_decode(x_mixer, bl_wqkv_idx, qkv_idx)
                        if M == 1:
                            q_c = qkv_idx[:, :8192]
                            k_c = qkv_idx[:, 8192:8448]
                            v_c = qkv_idx[:, 8448:8704]
                            ik_c = qkv_idx[:, 8704:8832]
                            iw_c = qkv_idx[:, 8832:8840]
                        else:
                            q_c = self._buf_dsa_q[:M]
                            k_c = self._buf_dsa_k[:M]
                            v_c = self._buf_dsa_v[:M]
                            ik_c = self._buf_idx_ik[:M]
                            iw_c = self._buf_idx_iw[:M]
                            _checar_rc(
                                fn_unpack_dsa_fund(
                                    qkv_idx.data_ptr(),
                                    q_c.data_ptr(), k_c.data_ptr(), v_c.data_ptr(),
                                    ik_c.data_ptr(), iw_c.data_ptr(), M, st,
                                ),
                                "mk_m5_unpack_dsa_qkv_fundido_bf16",
                            )
                    else:
                        qkv = self._buf_dsa_qkv[:M]
                        self._gemm_bf16_decode(x_mixer, bl.dsa_wqkv, qkv)
                        self._gemm_bf16_decode(x_mixer, bl.idx_wk_wp, self._buf_idx_kw[:M])
                        if M == 1:
                            q_c = qkv[:, :8192]
                            k_c = qkv[:, 8192:8448]
                            v_c = qkv[:, 8448:8704]
                            ik_c = self._buf_idx_kw[:1, :128]
                            iw_c = self._buf_idx_kw[:1, 128:]
                        else:
                            q_c = self._buf_dsa_q[:M]
                            k_c = self._buf_dsa_k[:M]
                            v_c = self._buf_dsa_v[:M]
                            ik_c = self._buf_idx_ik[:M]
                            iw_c = self._buf_idx_iw[:M]
                            _checar_rc(
                                self.lib.mk_m5_unpack_dsa_qkv_bf16(
                                    qkv.data_ptr(), self._buf_idx_kw[:M].data_ptr(),
                                    q_c.data_ptr(), k_c.data_ptr(), v_c.data_ptr(),
                                    ik_c.data_ptr(), iw_c.data_ptr(), M, st,
                                ),
                                "mk_m5_unpack_dsa_qkv_bf16",
                            )

                    _checar_rc(
                        self.lib.mk_m5_dsa_kv_write_fp8(
                            k_c.data_ptr(), v_c.data_ptr(), self.dsa_kv_cache[bl.dsa_idx].data_ptr(),
                            kv_slot_map_ptr, M, self.tam_pagina, st,
                        ),
                        "mk_m5_dsa_kv_write_fp8",
                    )
                    _checar_rc(
                        self.lib.mk_m5_dsa_indexer_k_write_fp8(
                            ik_c.data_ptr(), bl.idx_k_ln_w.data_ptr(), bl.idx_k_ln_b.data_ptr(),
                            self.dsa_idx_cache[bl.dsa_idx].data_ptr(), kv_slot_map_ptr,
                            self.idx_eps, 1e-10, M, self.tam_pagina, st,
                        ),
                        "mk_m5_dsa_indexer_k_write_fp8",
                    )

                    topk_ptr = 0
                    if max_seq_len > self.dsa_topk:
                        _checar_rc(
                            self.lib.mk_m5_layernorm_bf16(
                                x_mixer.data_ptr(), bl.idx_q_ln_w.data_ptr(), bl.idx_q_ln_b.data_ptr(),
                                self._buf_idx_qln[:M].data_ptr(), self.idx_eps, M, DIM_OCULTA_M5, st,
                            ),
                            "mk_m5_layernorm_bf16",
                        )
                        self._gemm_bf16_decode(self._buf_idx_qln[:M], bl.idx_wq_b, self._buf_idx_qb[:M])
                        scores_idx = self._obter_scores_idx_contiguos(M, max_seq_len)
                        if fn_idx_dec_mfma is not None and B > 0 and T > 0 and B * T == M:
                            _checar_rc(
                                fn_idx_dec_mfma(
                                    self._buf_idx_qb[:M].data_ptr(), iw_c.data_ptr(),
                                    self.dsa_idx_cache[bl.dsa_idx].data_ptr(), bt_ptr,
                                    tok_to_req_ptr, seq_lens_ptr, scores_idx.data_ptr(),
                                    B, T, max_seq_len, self._max_pags_por_seq, self.tam_pagina, st,
                                ),
                                "mk_m5_dsa_indexer_scores_decode_mfma_fp8",
                            )
                        else:
                            _checar_rc(
                                self.lib.mk_m5_dsa_indexer_scores_fp8(
                                    self._buf_idx_qb[:M].data_ptr(), iw_c.data_ptr(),
                                    self.dsa_idx_cache[bl.dsa_idx].data_ptr(), bt_ptr,
                                    tok_to_req_ptr, seq_lens_ptr, scores_idx.data_ptr(),
                                    M, max_seq_len, self._max_pags_por_seq, self.tam_pagina, st,
                                ),
                                "mk_m5_dsa_indexer_scores_fp8",
                            )
                        topk_ptr = self._dsa_topk_em_buffers(scores_idx, M, max_seq_len)

                    if usar_dsa_prefill_dec:
                        assert fn_dsa_prefill_mfma_fp8 is not None
                        _checar_rc(
                            fn_dsa_prefill_mfma_fp8(
                                q_c.data_ptr(), self.dsa_kv_cache[bl.dsa_idx].data_ptr(), bt_ptr,
                                tok_to_req_ptr, seq_lens_ptr, topk_ptr,
                                self._buf_dsa_aout[:M].data_ptr(),
                                M, self._max_pags_por_seq, self.tam_pagina, self.dsa_topk, st,
                            ),
                            "mk_m5_dsa_attn_prefill_mfma_fp8",
                        )
                    else:
                        _checar_rc(
                            self.lib.mk_m5_dsa_attn_splitkv_fp8(
                                q_c.data_ptr(), self.dsa_kv_cache[bl.dsa_idx].data_ptr(), bt_ptr,
                                tok_to_req_ptr, seq_lens_ptr, topk_ptr,
                                self._buf_dsa_pout[:M].data_ptr(), self._buf_dsa_plse[:M].data_ptr(),
                                self._buf_dsa_aout[:M].data_ptr(),
                                M, self._max_pags_por_seq, self.tam_pagina, self.dsa_topk, self._n_splits_dsa, st,
                            ),
                            "mk_m5_dsa_attn_splitkv_fp8",
                        )
                self._gemm_bf16_decode(self._buf_dsa_aout[:M].view(M, 8192), bl.dsa_wo, mixer_out)

            prox = self.blocos[bi + 1] if (bi + 1 < n_blocos) else None
            if bl.ffn == "none":
                r1 = prox.attn_r_logit.data_ptr() if prox is not None else self.wide_readout_logit.data_ptr()
                nw1 = prox.attn_norm_w.data_ptr() if prox is not None else self.norm_weight.data_ptr()
                o1 = x_mixer.data_ptr() if prox is not None else h_final.data_ptr()
                has_sc2 = (prox is not None and prox.ffn == "moe")
                _checar_rc(
                    self.lib.mk_m5_wide_write_read_norm_bf16(
                        streams.data_ptr(), mixer_out.data_ptr(), 0,
                        bl.attn_w_logit.data_ptr(), bl.attn_ret_logit.data_ptr(), self.max_forget,
                        r1, nw1, o1,
                        prox.sc_r_logit.data_ptr() if has_sc2 else 0,
                        prox.sc_norm_w.data_ptr() if has_sc2 else 0,
                        x_sc.data_ptr() if has_sc2 else 0,
                        self.eps, M, st,
                    ),
                    "mk_m5_wide_write_read_norm_bf16",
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
                if moe_em_paralelo:
                    assert st_main_obj is not None
                    st_main_obj.wait_event(self._ev_moe_join)
                else:
                    self._gate_e_moe_decode_em_buffers(
                        M, x_sc, bl.moe_gate_w, bl.moe_biases, bl.moe_down_w,
                        bl.moe_w1_u8, bl.moe_s1_u8, bl.moe_w2_u8, bl.moe_s2_u8,
                        bl.moe_norm_w, bl.moe_up_w, ffn_out,
                        gate_down_w=bl.moe_gate_down_w,
                    )
                extra_ptr = sh_out.data_ptr()

            r1 = prox.attn_r_logit.data_ptr() if prox is not None else self.wide_readout_logit.data_ptr()
            nw1 = prox.attn_norm_w.data_ptr() if prox is not None else self.norm_weight.data_ptr()
            o1 = x_mixer.data_ptr() if prox is not None else h_final.data_ptr()
            has_sc2 = (prox is not None and prox.ffn == "moe")
            _checar_rc(
                self.lib.mk_m5_wide_write_read_norm_bf16(
                    streams.data_ptr(), ffn_out.data_ptr(), extra_ptr,
                    bl.ffn_w_logit.data_ptr(), bl.ffn_ret_logit.data_ptr(), self.max_forget,
                    r1, nw1, o1,
                    prox.sc_r_logit.data_ptr() if has_sc2 else 0,
                    prox.sc_norm_w.data_ptr() if has_sc2 else 0,
                    x_sc.data_ptr() if has_sc2 else 0,
                    self.eps, M, st,
                ),
                "mk_m5_wide_write_read_norm_bf16",
            )

        if modo_poda2_amostra and self.usar_poda2:
            fn_poda_lev = getattr(self, "_fn_poda2_amostrar_lev", None)
            if fn_poda_lev is None:
                raise RuntimeError("mk_m5_poda2_amostrar_leviathan_bf16 is not available in mistral5.so")
            _checar_rc(
                fn_poda_lev(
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
        elif usar_poda2_greedy and self.usar_poda2:
            if M <= 16 or getattr(self, "_fn_moe_m32", None) is not None:
                _checar_rc(
                    self.lib.mk_m5_poda2_greedy_bf16(
                        h_final.data_ptr(), self.output_weight.data_ptr(),
                        self.poda_w_i8.data_ptr(), self.poda_scale.data_ptr(), self.poda_err.data_ptr(),
                        self._buf_poda_n1[:M].data_ptr(), self._buf_poda_mlo[:M].data_ptr(),
                        self._buf_poda_hi[:M].data_ptr(), self._buf_poda_cids[:M].data_ptr(),
                        self._buf_poda_ccnt[:M].data_ptr(), self._buf_poda_err[:M].data_ptr(),
                        self._buf_poda_tok[:M].data_ptr(), self._buf_poda_lgt[:M].data_ptr(),
                        M, VOCAB_M5, 4096, st,
                    ),
                    "mk_m5_poda2_greedy_bf16",
                )
            else:
                for off_p in (0, 16):
                    mc = min(16, M - off_p)
                    _checar_rc(
                        self.lib.mk_m5_poda2_greedy_bf16(
                            h_final[off_p : off_p + mc].data_ptr(), self.output_weight.data_ptr(),
                            self.poda_w_i8.data_ptr(), self.poda_scale.data_ptr(), self.poda_err.data_ptr(),
                            self._buf_poda_n1[off_p : off_p + mc].data_ptr(),
                            self._buf_poda_mlo[off_p : off_p + mc].data_ptr(),
                            self._buf_poda_hi[off_p : off_p + mc].data_ptr(),
                            self._buf_poda_cids[off_p : off_p + mc].data_ptr(),
                            self._buf_poda_ccnt[off_p : off_p + mc].data_ptr(),
                            self._buf_poda_err[off_p : off_p + mc].data_ptr(),
                            self._buf_poda_tok[off_p : off_p + mc].data_ptr(),
                            self._buf_poda_lgt[off_p : off_p + mc].data_ptr(),
                            mc, VOCAB_M5, 4096, st,
                        ),
                        "mk_m5_poda2_greedy_bf16",
                    )
            if modo_spec_gdp and commit_greedy_spec:
                _checar_rc(
                    self.lib.mk_m5_verificar_bloco_greedy(
                        self._buf_tok_in[:M].data_ptr(),
                        self._buf_poda_tok[:M].data_ptr(),
                        self._buf_spec_n_aceitos[:B].data_ptr(),
                        self._buf_spec_emit[:M].data_ptr(),
                        B, T, st,
                    ),
                    "mk_m5_verificar_bloco_greedy",
                )
                self._commit_gdp_spec_all(B, T)

    def _chamar_poda2_draft_mtp(self, h_poda: torch.Tensor, m_poda: int, st: int) -> None:
        """Executa a cabeça de rascunho PODA2 do MTP (Fast Argmax Fase 1 quando habilitado, ou PODA2 exata).

        @param h_poda Tensor oculto pós-norm do MTP `[m_poda, 5632]` BF16.
        @param m_poda Número de tokens (`1..M_MAX`) a projetar sobre o vocabulário.
        @param st Ponteiro `hipStream_t` ativo.
        @return None
        @llmdoc Grava diretamente em `_buf_poda_tok[:m_poda]` e `_buf_poda_err[:m_poda]` (100% compatível com
                `mk_m5_mtp_chain_prep` e `mk_m5_mtp_batch_chain_prep`). O Trunk permanece 100% na PODA2 exata
                + verificação Leviathan `δ=0`, preservando geração final lossless.
        """
        fn_f1 = getattr(self, "_fn_poda2_draft_argmax_f1", None)
        buf_vals = getattr(self, "_buf_poda_draft_vals", None)
        buf_ids = getattr(self, "_buf_poda_draft_ids", None)
        if (
            getattr(self, "_usar_mtp_draft_fast_poda2", False)
            and fn_f1 is not None
            and buf_vals is not None
            and buf_ids is not None
        ):
            _checar_rc(
                fn_f1(
                    h_poda.data_ptr(),
                    self.poda_w_i8.data_ptr(),
                    self.poda_scale.data_ptr(),
                    0,
                    buf_vals[:m_poda].data_ptr(),
                    buf_ids[:m_poda].data_ptr(),
                    self._buf_poda_tok[:m_poda].data_ptr(),
                    self._buf_poda_err[:m_poda].data_ptr(),
                    m_poda,
                    VOCAB_M5,
                    st,
                ),
                "mk_m5_poda2_draft_argmax_fase1_bf16",
            )
            return
        _checar_rc(
            self.lib.mk_m5_poda2_greedy_bf16(
                h_poda.data_ptr(), self.output_weight.data_ptr(),
                self.poda_w_i8.data_ptr(), self.poda_scale.data_ptr(), self.poda_err.data_ptr(),
                self._buf_poda_n1[:m_poda].data_ptr(), self._buf_poda_mlo[:m_poda].data_ptr(),
                self._buf_poda_hi[:m_poda].data_ptr(), self._buf_poda_cids[:m_poda].data_ptr(),
                self._buf_poda_ccnt[:m_poda].data_ptr(), self._buf_poda_err[:m_poda].data_ptr(),
                self._buf_poda_tok[:m_poda].data_ptr(), self._buf_poda_lgt[:m_poda].data_ptr(),
                m_poda, VOCAB_M5, 4096, st,
            ),
            "mk_m5_poda2_greedy_bf16",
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
        B_idx: int | None = None,
        T_idx: int | None = None,
    ) -> None:
        """Executa 1 passo do cabeçote nativo `mtp_layers.0` (single-stream DSA BF16 + MoE MXFP4) sobre buffers estáticos.

        @param M Número de tokens (`1..32`).
        @param max_seq_len Limite de contexto para ativar o indexador DSA do MTP quando `> 2048`.
        @param usar_poda2_greedy Se True, dispara CABECA-PODA INT8 0-ULP sobre `out_final[M-1:M]` (ou `out_final[:M]`).
        @param h_in_override Tensor opcional `[M, 5632]` substituindo `_buf_mtp_h_in[:M]` (zero cópia no grafo encadeado).
        @param out_override Tensor opcional `[M, 5632]` substituindo `_buf_mtp_out[:M]`.
        @param poda2_todos Se True, executa CABECA-PODA sobre todos os `M` tokens em vez de apenas `out_final[M-1:M]`.
        @param B_idx Batch `B` opcional do passo para habilitar `mk_m5_dsa_indexer_scores_decode_mfma_fp8` quando `B_idx * T_idx == M`.
        @param T_idx Comprimento especulativo `T` opcional por sequência para o indexador MFMA decode.
        @return None
        @llmdoc Usa `_buf_mtp_tok_in[:M]`, `h_in_override` (ou `_buf_mtp_h_in[:M]`), `_buf_kv_slot_map[:M]` e `_buf_seq_lens[:M]`.
                Suporta projeção fundida `dsa_wqkv_idx` (`[8840, 5632]`) e indexador decode MFMA quando disponíveis.
        """
        assert self._mtp is not None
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
        mtp_wqkv_idx = getattr(mtp, "dsa_wqkv_idx", None)
        fn_unpack_dsa_fund = getattr(self, "_fn_unpack_dsa_qkv_fundido", None)
        buf_dsa_qkv_idx = getattr(self, "_buf_dsa_qkv_idx", None)
        fn_kv_strided_bf16 = getattr(self, "_fn_dsa_kv_write_strided_bf16", None)
        fn_idx_k_strided = getattr(self, "_fn_dsa_idx_k_write_strided", None)
        fn_idx_dec_strided_mfma = getattr(self, "_fn_dsa_idx_scores_dec_strided_mfma", None)
        fn_idx_dec_mfma = getattr(self, "_fn_dsa_idx_scores_dec_mfma", None)

        kv_slot_map_ptr = self._buf_kv_slot_map[:M].data_ptr()
        tok_to_req_ptr = self._buf_tok_to_req[:M].data_ptr()
        seq_lens_ptr = self._buf_seq_lens[:M].data_ptr()
        bt_ptr = self._buf_block_table.data_ptr()

        usar_mtp_strided = (
            mtp_wqkv_idx is not None
            and buf_dsa_qkv_idx is not None
            and fn_kv_strided_bf16 is not None
            and fn_idx_k_strided is not None
            and fn_idx_dec_strided_mfma is not None
        )
        if usar_mtp_strided:
            qkv_idx = buf_dsa_qkv_idx[:M]
            self._gemm_bf16_decode(x_norm, mtp_wqkv_idx, qkv_idx)
            _checar_rc(
                fn_kv_strided_bf16(
                    qkv_idx.data_ptr(),
                    self.mtp_k_cache.data_ptr(), self.mtp_v_cache.data_ptr(),
                    kv_slot_map_ptr, M, self.tam_pagina, 8840, st,
                ),
                "mk_m5_dsa_kv_write_strided_bf16",
            )
            _checar_rc(
                fn_idx_k_strided(
                    qkv_idx.data_ptr(), mtp.idx_k_ln_w.data_ptr(), mtp.idx_k_ln_b.data_ptr(),
                    self.mtp_idx_cache.data_ptr(), kv_slot_map_ptr,
                    self.idx_eps, 1e-10, M, self.tam_pagina, 8840, 8704, st,
                ),
                "mk_m5_dsa_indexer_k_write_strided_fp8",
            )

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
                if (
                    B_idx is not None
                    and T_idx is not None
                    and B_idx > 0
                    and T_idx > 0
                    and B_idx * T_idx == M
                ):
                    _checar_rc(
                        fn_idx_dec_strided_mfma(
                            self._buf_idx_qb[:M].data_ptr(),
                            qkv_idx.data_ptr() + 8832 * 2,
                            self.mtp_idx_cache.data_ptr(), bt_ptr,
                            tok_to_req_ptr, seq_lens_ptr, scores_idx.data_ptr(),
                            B_idx, T_idx, max_seq_len, self._max_pags_por_seq, self.tam_pagina, 8840, st,
                        ),
                        "mk_m5_dsa_indexer_scores_decode_strided_mfma_fp8",
                    )
                else:
                    iw_tmp = qkv_idx[:, 8832:8840] if M == 1 else self._buf_idx_iw[:M]
                    if M > 1:
                        iw_tmp.copy_(qkv_idx[:, 8832:8840])
                    _checar_rc(
                        self.lib.mk_m5_dsa_indexer_scores_fp8(
                            self._buf_idx_qb[:M].data_ptr(), iw_tmp.data_ptr(),
                            self.mtp_idx_cache.data_ptr(), bt_ptr,
                            tok_to_req_ptr, seq_lens_ptr, scores_idx.data_ptr(),
                            M, max_seq_len, self._max_pags_por_seq, self.tam_pagina, st,
                        ),
                        "mk_m5_dsa_indexer_scores_fp8",
                    )
                topk_ptr = self._dsa_topk_em_buffers(scores_idx, M, max_seq_len)

            if M == 1:
                q_c = qkv_idx[:, :8192]
            else:
                q_c = self._buf_dsa_q[:M]
                q_c.copy_(qkv_idx[:, :8192])
        else:
            if mtp_wqkv_idx is not None and fn_unpack_dsa_fund is not None and buf_dsa_qkv_idx is not None:
                qkv_idx = buf_dsa_qkv_idx[:M]
                self._gemm_bf16_decode(x_norm, mtp_wqkv_idx, qkv_idx)
                if M == 1:
                    q_c = qkv_idx[:, :8192]
                    k_c = qkv_idx[:, 8192:8448]
                    v_c = qkv_idx[:, 8448:8704]
                    ik_c = qkv_idx[:, 8704:8832]
                    iw_c = qkv_idx[:, 8832:8840]
                else:
                    q_c, k_c, v_c = self._buf_dsa_q[:M], self._buf_dsa_k[:M], self._buf_dsa_v[:M]
                    ik_c, iw_c = self._buf_idx_ik[:M], self._buf_idx_iw[:M]
                    _checar_rc(
                        fn_unpack_dsa_fund(
                            qkv_idx.data_ptr(),
                            q_c.data_ptr(), k_c.data_ptr(), v_c.data_ptr(),
                            ik_c.data_ptr(), iw_c.data_ptr(), M, st,
                        ),
                        "mk_m5_unpack_dsa_qkv_fundido_bf16",
                    )
            else:
                qkv = self._buf_dsa_qkv[:M]
                self._gemm_bf16_decode(x_norm, mtp.dsa_wqkv, qkv)
                self._gemm_bf16_decode(x_norm, mtp.idx_wk_wp, self._buf_idx_kw[:M])
                if M == 1:
                    q_c, k_c, v_c = qkv[:, :8192], qkv[:, 8192:8448], qkv[:, 8448:8704]
                    ik_c, iw_c = self._buf_idx_kw[:1, :128], self._buf_idx_kw[:1, 128:]
                else:
                    q_c, k_c, v_c = self._buf_dsa_q[:M], self._buf_dsa_k[:M], self._buf_dsa_v[:M]
                    ik_c, iw_c = self._buf_idx_ik[:M], self._buf_idx_iw[:M]
                    _checar_rc(
                        self.lib.mk_m5_unpack_dsa_qkv_bf16(
                            qkv.data_ptr(), self._buf_idx_kw[:M].data_ptr(),
                            q_c.data_ptr(), k_c.data_ptr(), v_c.data_ptr(),
                            ik_c.data_ptr(), iw_c.data_ptr(), M, st,
                        ),
                        "mk_m5_unpack_dsa_qkv_bf16",
                    )

            _checar_rc(
                self.lib.mk_m5_dsa_kv_write_bf16(
                    k_c.data_ptr(), v_c.data_ptr(),
                    self.mtp_k_cache.data_ptr(), self.mtp_v_cache.data_ptr(),
                    kv_slot_map_ptr, M, self.tam_pagina, st,
                ),
                "mk_m5_dsa_kv_write_bf16",
            )
            _checar_rc(
                self.lib.mk_m5_dsa_indexer_k_write_fp8(
                    ik_c.data_ptr(), mtp.idx_k_ln_w.data_ptr(), mtp.idx_k_ln_b.data_ptr(),
                    self.mtp_idx_cache.data_ptr(), kv_slot_map_ptr,
                    self.idx_eps, 1e-10, M, self.tam_pagina, st,
                ),
                "mk_m5_dsa_indexer_k_write_fp8",
            )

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
                if (
                    fn_idx_dec_mfma is not None
                    and B_idx is not None
                    and T_idx is not None
                    and B_idx > 0
                    and T_idx > 0
                    and B_idx * T_idx == M
                ):
                    _checar_rc(
                        fn_idx_dec_mfma(
                            self._buf_idx_qb[:M].data_ptr(), iw_c.data_ptr(),
                            self.mtp_idx_cache.data_ptr(), bt_ptr,
                            tok_to_req_ptr, seq_lens_ptr, scores_idx.data_ptr(),
                            B_idx, T_idx, max_seq_len, self._max_pags_por_seq, self.tam_pagina, st,
                        ),
                        "mk_m5_dsa_indexer_scores_decode_mfma_fp8",
                    )
                else:
                    _checar_rc(
                        self.lib.mk_m5_dsa_indexer_scores_fp8(
                            self._buf_idx_qb[:M].data_ptr(), iw_c.data_ptr(),
                            self.mtp_idx_cache.data_ptr(), bt_ptr,
                            tok_to_req_ptr, seq_lens_ptr, scores_idx.data_ptr(),
                            M, max_seq_len, self._max_pags_por_seq, self.tam_pagina, st,
                        ),
                        "mk_m5_dsa_indexer_scores_fp8",
                    )
                topk_ptr = self._dsa_topk_em_buffers(scores_idx, M, max_seq_len)

        _checar_rc(
            self.lib.mk_m5_dsa_attn_splitkv_bf16(
                q_c.data_ptr(), self.mtp_k_cache.data_ptr(), self.mtp_v_cache.data_ptr(),
                bt_ptr, tok_to_req_ptr, seq_lens_ptr, topk_ptr,
                self._buf_dsa_pout[:M].data_ptr(), self._buf_dsa_plse[:M].data_ptr(),
                self._buf_dsa_aout[:M].data_ptr(),
                M, self._max_pags_por_seq, self.tam_pagina, self.dsa_topk, self._n_splits_dsa, st,
            ),
            "mk_m5_dsa_attn_splitkv_bf16",
        )
        self._gemm_bf16_decode(self._buf_dsa_aout[:M].view(M, 8192), mtp.dsa_wo, mixer_out)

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
            M, x_norm, mtp.moe_gate_w, mtp.moe_biases, mtp.moe_down_w,
            mtp.moe_w1_u8, mtp.moe_s1_u8, mtp.moe_w2_u8, mtp.moe_s2_u8,
            mtp.moe_norm_w, mtp.moe_up_w, ffn_out,
            gate_down_w=getattr(mtp, "moe_gate_down_w", None),
        )
        ffn_out.add_(sh_out)

        # 5) residual += ffn_out; out_final = rmsnorm(residual, mtp_norm)
        _checar_rc(
            self.lib.mk_m5_rmsnorm_bf16(
                ffn_out.data_ptr(), res.data_ptr(), mtp.norm.data_ptr(), out_final.data_ptr(),
                self.eps, M, DIM_OCULTA_M5, st,
            ),
            "mk_m5_rmsnorm_bf16",
        )

        if usar_poda2_greedy and self.usar_poda2:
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
    ) -> None:
        """Popula o cache KV BF16 e o indexador FP8 do cabeçote MTP durante o prefill (`pos_ini..pos_ini+L-1`).

        @param ids_next Tokens `ids[p + 1]` correspondentes às posições `p` de `h_trunk`.
        @param h_trunk Estados ocultos pós-norm do trunk `[L, 5632]` BF16.
        @param paginas_seq Páginas físicas da sequência.
        @param pos_ini Posição inicial de escrita no cache KV do MTP.
        @return None
        @llmdoc Executa apenas a projeção QKV/indexer e escrita de cache do bloco `mtp_layers.0` (sem precisar
                computar a FFN/MoE do MTP nos tokens intermediários do prompt, economizando > 85% do tempo!).
        """
        if self._mtp is None or not ids_next:
            return
        mtp = self._mtp
        st = self._stream_ptr()
        L = len(ids_next)
        tids = torch.tensor(ids_next, dtype=torch.long, device=self.device)
        eh = torch.empty((L, 2 * DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        _checar_rc(
            self.lib.mk_m5_mtp_combinar_eh_bf16(
                tids.data_ptr(), self.tok_embeddings.data_ptr(), h_trunk.contiguous().data_ptr(),
                mtp.norm_e.data_ptr(), mtp.norm_h.data_ptr(), eh.data_ptr(),
                self.eps, L, st,
            ),
            "mk_m5_mtp_combinar_eh_bf16",
        )
        res = F.linear(eh, mtp.linear)
        x_norm = torch.empty((L, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        _checar_rc(
            self.lib.mk_m5_rmsnorm_bf16(res.data_ptr(), 0, mtp.attn_norm.data_ptr(), x_norm.data_ptr(), self.eps, L, DIM_OCULTA_M5, st),
            "mk_m5_rmsnorm_bf16",
        )
        qkv = F.linear(x_norm, mtp.dsa_wqkv)
        k_c = qkv[:, 8192:8448].contiguous()
        v_c = qkv[:, 8448:8704].contiguous()
        slot_map = torch.tensor(
            [paginas_seq[(pos_ini + i) // self.tam_pagina] * self.tam_pagina + ((pos_ini + i) % self.tam_pagina) for i in range(L)],
            dtype=torch.int32, device=self.device,
        )
        _checar_rc(
            self.lib.mk_m5_dsa_kv_write_bf16(
                k_c.data_ptr(), v_c.data_ptr(),
                self.mtp_k_cache.data_ptr(), self.mtp_v_cache.data_ptr(),
                slot_map.data_ptr(), L, self.tam_pagina, st,
            ),
            "mk_m5_dsa_kv_write_bf16",
        )
        ikw = F.linear(x_norm, mtp.idx_wk_wp)
        ik_c = ikw[:, :128].contiguous()
        _checar_rc(
            self.lib.mk_m5_dsa_indexer_k_write_fp8(
                ik_c.data_ptr(), mtp.idx_k_ln_w.data_ptr(), mtp.idx_k_ln_b.data_ptr(),
                self.mtp_idx_cache.data_ptr(), slot_map.data_ptr(),
                self.idx_eps, 1e-10, L, self.tam_pagina, st,
            ),
            "mk_m5_dsa_indexer_k_write_fp8",
        )

    def _bucket_ctx_grafo(self, seq_len: int) -> int:
        """Arredonda `seq_len` para o bucket de captura HIP Graph (`2048`, `4096`, ..., `24576`, ..., `1048576`).

        @param seq_len Comprimento atual da sequência (inclusivo).
        @return Limite `max_seq_cap` do grafo HIP correspondente (`<= 2048` dispensa indexador).
        @llmdoc Inclui o bucket intermediário `24576` entre `16384` e `32768` para reduzir trabalho desperdiçado do
                indexador DSA em contextos de 16k..24k, mantendo decode 100% em HIP Graph até `1M`.
        """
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
                `_buf_mtp_out` e `_buf_mtp_out2` e acumula eventuais flags D-R32-1 em `self._buf_mtp_chain_err[0]`.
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
            with torch.cuda.graph(g):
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
        mtp_wqkv_idx = getattr(mtp, "dsa_wqkv_idx", None) if mtp is not None else None
        fn_gather_p0 = getattr(self, "_fn_mtp_batch_gather_p0", None)
        fn_kv_strided_bf16 = getattr(self, "_fn_dsa_kv_write_strided_bf16", None)
        fn_idx_k_strided = getattr(self, "_fn_dsa_idx_k_write_strided", None)
        fn_unpack_dsa_fund = getattr(self, "_fn_unpack_dsa_qkv_fundido", None)
        fn_idx_dec_strided_mfma = getattr(self, "_fn_dsa_idx_scores_dec_strided_mfma", None)
        fn_idx_dec_mfma = getattr(self, "_fn_dsa_idx_scores_dec_mfma", None)
        buf_dsa_qkv_idx = getattr(self, "_buf_dsa_qkv_idx", None)
        p0_qkv_b = getattr(self, "_buf_mtp_p0_qkv_b", None)
        p0_xnorm_b = getattr(self, "_buf_mtp_p0_xnorm_b", None)
        p0_res_b = getattr(self, "_buf_mtp_p0_res_b", None)
        p0_seq_b = getattr(self, "_buf_mtp_p0_seq_b", None)
        p0_t2r_b = getattr(self, "_buf_mtp_p0_t2r_b", None)

        if (
            T > 1
            and mtp is not None
            and mtp_wqkv_idx is not None
            and fn_gather_p0 is not None
            and fn_kv_strided_bf16 is not None
            and fn_idx_k_strided is not None
            and buf_dsa_qkv_idx is not None
            and p0_qkv_b is not None
            and p0_xnorm_b is not None
            and p0_res_b is not None
            and p0_seq_b is not None
            and p0_t2r_b is not None
        ):
            # Pass 0 compacto [B*T -> B]: grava KV + Indexer K sobre todos os B*T tokens e compacta o último aceito por vaga!
            eh_m = self._buf_mtp_eh[:M]
            res_m = self._buf_mtp_res[:M]
            xnorm_m = self._buf_mtp_x[:M]
            qkv_m = buf_dsa_qkv_idx[:M]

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
            self._gemm_bf16_decode(xnorm_m, mtp_wqkv_idx, qkv_m)
            _checar_rc(
                fn_kv_strided_bf16(
                    qkv_m.data_ptr(), self.mtp_k_cache.data_ptr(), self.mtp_v_cache.data_ptr(),
                    slot_map_ptr, M, self.tam_pagina, 8840, st,
                ),
                "mk_m5_dsa_kv_write_strided_bf16",
            )
            _checar_rc(
                fn_idx_k_strided(
                    qkv_m.data_ptr(), mtp.idx_k_ln_w.data_ptr(), mtp.idx_k_ln_b.data_ptr(),
                    self.mtp_idx_cache.data_ptr(), slot_map_ptr,
                    self.idx_eps, 1e-10, M, self.tam_pagina, 8840, 8704, st,
                ),
                "mk_m5_dsa_indexer_k_write_strided_fp8",
            )

            qkv_b = p0_qkv_b[:B]
            xnorm_b = p0_xnorm_b[:B]
            res_b = p0_res_b[:B]
            seq_b = p0_seq_b[:B]
            t2r_b = p0_t2r_b[:B]
            _checar_rc(
                fn_gather_p0(
                    qkv_m.data_ptr(), xnorm_m.data_ptr(), res_m.data_ptr(),
                    seq_lens_ptr, t2r_ptr, self._buf_spec_n_aceitos[:B].data_ptr(),
                    qkv_b.data_ptr(), xnorm_b.data_ptr(), res_b.data_ptr(),
                    seq_b.data_ptr(), t2r_b.data_ptr(),
                    B, T, st,
                ),
                "mk_m5_mtp_batch_gather_pass0_ultimo",
            )

            q_b = self._buf_dsa_q[:B]
            iw_b = self._buf_idx_iw[:B]
            if fn_unpack_dsa_fund is not None:
                _checar_rc(
                    fn_unpack_dsa_fund(
                        qkv_b.data_ptr(),
                        q_b.data_ptr(), self._buf_dsa_k[:B].data_ptr(), self._buf_dsa_v[:B].data_ptr(),
                        0, iw_b.data_ptr(), B, st,
                    ),
                    "mk_m5_unpack_dsa_qkv_fundido_bf16",
                )
            else:
                q_b.copy_(qkv_b[:, :8192])
                iw_b.copy_(qkv_b[:, 8832:8840])

            topk_ptr = 0
            if max_seq_len > self.dsa_topk:
                _checar_rc(
                    self.lib.mk_m5_layernorm_bf16(
                        xnorm_b.data_ptr(), mtp.idx_q_ln_w.data_ptr(), mtp.idx_q_ln_b.data_ptr(),
                        self._buf_idx_qln[:B].data_ptr(), self.idx_eps, B, DIM_OCULTA_M5, st,
                    ),
                    "mk_m5_layernorm_bf16",
                )
                self._gemm_bf16_decode(self._buf_idx_qln[:B], mtp.idx_wq_b, self._buf_idx_qb[:B])
                scores_idx = self._obter_scores_idx_contiguos(B, max_seq_len)
                if fn_idx_dec_strided_mfma is not None:
                    _checar_rc(
                        fn_idx_dec_strided_mfma(
                            self._buf_idx_qb[:B].data_ptr(),
                            qkv_b.data_ptr() + 8832 * 2,
                            self.mtp_idx_cache.data_ptr(), bt_ptr,
                            t2r_b.data_ptr(), seq_b.data_ptr(), scores_idx.data_ptr(),
                            B, 1, max_seq_len, self._max_pags_por_seq, self.tam_pagina, 8840, st,
                        ),
                        "mk_m5_dsa_indexer_scores_decode_strided_mfma_fp8",
                    )
                elif fn_idx_dec_mfma is not None:
                    _checar_rc(
                        fn_idx_dec_mfma(
                            self._buf_idx_qb[:B].data_ptr(), iw_b.data_ptr(),
                            self.mtp_idx_cache.data_ptr(), bt_ptr,
                            t2r_b.data_ptr(), seq_b.data_ptr(), scores_idx.data_ptr(),
                            B, 1, max_seq_len, self._max_pags_por_seq, self.tam_pagina, st,
                        ),
                        "mk_m5_dsa_indexer_scores_decode_mfma_fp8",
                    )
                else:
                    _checar_rc(
                        self.lib.mk_m5_dsa_indexer_scores_fp8(
                            self._buf_idx_qb[:B].data_ptr(), iw_b.data_ptr(),
                            self.mtp_idx_cache.data_ptr(), bt_ptr,
                            t2r_b.data_ptr(), seq_b.data_ptr(), scores_idx.data_ptr(),
                            B, max_seq_len, self._max_pags_por_seq, self.tam_pagina, st,
                        ),
                        "mk_m5_dsa_indexer_scores_fp8",
                    )
                topk_ptr = self._dsa_topk_em_buffers(scores_idx, B, max_seq_len)

            _checar_rc(
                self.lib.mk_m5_dsa_attn_splitkv_bf16(
                    q_b.data_ptr(), self.mtp_k_cache.data_ptr(), self.mtp_v_cache.data_ptr(),
                    bt_ptr, t2r_b.data_ptr(), seq_b.data_ptr(), topk_ptr,
                    self._buf_dsa_pout[:B].data_ptr(), self._buf_dsa_plse[:B].data_ptr(),
                    self._buf_dsa_aout[:B].data_ptr(),
                    B, self._max_pags_por_seq, self.tam_pagina, self.dsa_topk, self._n_splits_dsa, st,
                ),
                "mk_m5_dsa_attn_splitkv_bf16",
            )
            mixer_out_b = self._buf_mixer_out[:B]
            ffn_out_b = self._buf_ffn_out[:B]
            sh_out_b = self._buf_sh_out[:B]
            self._gemm_bf16_decode(self._buf_dsa_aout[:B].view(B, 8192), mtp.dsa_wo, mixer_out_b)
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
                B, xnorm_b, mtp.moe_gate_w, mtp.moe_biases, mtp.moe_down_w,
                mtp.moe_w1_u8, mtp.moe_s1_u8, mtp.moe_w2_u8, mtp.moe_s2_u8,
                mtp.moe_norm_w, mtp.moe_up_w, ffn_out_b,
                gate_down_w=getattr(mtp, "moe_gate_down_w", None),
            )
            ffn_out_b.add_(sh_out_b)
            _checar_rc(
                self.lib.mk_m5_rmsnorm_bf16(
                    ffn_out_b.data_ptr(), res_b.data_ptr(), mtp.norm.data_ptr(),
                    self._buf_mtp_h_gather[:B].data_ptr(),
                    self.eps, B, DIM_OCULTA_M5, st,
                ),
                "mk_m5_rmsnorm_bf16",
            )
        else:
            self._mtp_passo_em_buffers(
                M, max_seq_len=max_seq_len, usar_poda2_greedy=False,
                h_in_override=self._buf_h_final[:M], out_override=self._buf_mtp_out[:M],
                B_idx=B, T_idx=T,
            )
            _checar_rc(
                self.lib.mk_m5_mtp_batch_gather_h(
                    self._buf_mtp_out.data_ptr(), self._buf_spec_n_aceitos.data_ptr(),
                    self._buf_mtp_h_gather.data_ptr(), B, T, st,
                ),
                "mk_m5_mtp_batch_gather_h",
            )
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
            with torch.cuda.graph(g):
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
            with torch.cuda.graph(g):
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
        commit_greedy_spec: bool = False,
        modo_poda2_amostra: bool = False,
    ) -> torch.cuda.CUDAGraph:
        """Retorna (ou captura na 1ª chamada) o HIP Graph para `(B, T, usar_poda2, ctx_cap, spec, amostra)`.

        @param B Número de sequências (`1..vagas`).
        @param usar_poda2 Se inclui CABECA-PODA INT8 0-ULP greedy no grafo.
        @param ctx_cap Capacidade do grafo (`2048` sem indexador; `4096..1048576` com indexador DSA).
        @param T Tokens por sequência (`1`, `2`, `4`, `6` ou `8`).
        @param modo_spec_gdp Usa GDP speculative snapshot sem mutar antes do commit.
        @param commit_greedy_spec Inclui verificação greedy + commit GDP dentro do mesmo grafo.
        @param modo_poda2_amostra Inclui CABECA-PODA2 + amostrador/Leviathan `δ=0` + commit GDP no grafo.
        @return `torch.cuda.CUDAGraph` pronto para `.replay()`.
        @llmdoc Salva e restaura `gdp_S`, `gdp_conv`, `_buf_seq_lens` e `_buf_params_lote_gpu` ao redor da captura,
                preenchendo parâmetros estocásticos seguros (finitos) durante warmup e captura de `modo_poda2_amostra`.
        """
        chave = (
            B,
            T,
            1 if usar_poda2 else 0,
            int(ctx_cap),
            1 if modo_spec_gdp else 0,
            1 if commit_greedy_spec else 0,
            1 if modo_poda2_amostra else 0,
        )
        existente = self._grafos_decode.get(chave)
        if existente is not None:
            return existente[0]

        M = B * T
        slots_cap = sorted({int(v) for v in self._buf_slot_ids[:B].tolist()})
        bk_S = {s: [g_s[s].clone() for g_s in self.gdp_S] for s in slots_cap}
        bk_c = {s: [g_c[s].clone() for g_c in self.gdp_conv] for s in slots_cap}
        bk_sl = self._buf_seq_lens[:M].clone()
        bk_t2r = self._buf_tok_to_req[:M].clone()
        bk_sm = self._buf_kv_slot_map[:M].clone()
        bk_bt = self._buf_block_table[:B, :1].clone()
        bk_params = self._buf_params_lote_gpu[:B].clone() if modo_poda2_amostra else None
        pg_sc = self._pagina_scratch_captura
        try:
            self._buf_block_table[:B, 0].fill_(pg_sc)
            self._buf_seq_lens[:M].fill_(min(16, ctx_cap))
            for i in range(M):
                self._buf_kv_slot_map[i] = pg_sc * self.tam_pagina + (i % self.tam_pagina)
            for b in range(B):
                self._buf_tok_to_req[b * T : (b + 1) * T].fill_(b)
            if modo_poda2_amostra:
                for b in range(B):
                    self._buf_params_lote_host[b, 0] = self._u32_para_i32_bits(1)
                    self._buf_params_lote_host[b, 1] = self._f32_para_i32_bits(1.0)
                    self._buf_params_lote_host[b, 2] = self._f32_para_i32_bits(1.0)
                    self._buf_params_lote_host[b, 3] = self._f32_para_i32_bits(0.005)
                    self._buf_params_lote_host[b, 4] = self._u32_para_i32_bits(0)
                    self._buf_params_lote_host[b, 5] = self._f32_para_i32_bits(5.3)
                    self._buf_params_lote_host[b, 6] = self._u32_para_i32_bits(1)
                    self._buf_params_lote_host[b, 7] = self._u32_para_i32_bits(2)
                self._buf_params_lote_gpu[:B].copy_(self._buf_params_lote_host[:B])
            for _ in range(2):
                self._passo_decode_em_buffers(
                    B, usar_poda2, max_seq_len=ctx_cap,
                    T=T, modo_spec_gdp=modo_spec_gdp, commit_greedy_spec=commit_greedy_spec,
                    modo_poda2_amostra=modo_poda2_amostra,
                )
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._passo_decode_em_buffers(
                    B, usar_poda2, max_seq_len=ctx_cap,
                    T=T, modo_spec_gdp=modo_spec_gdp, commit_greedy_spec=commit_greedy_spec,
                    modo_poda2_amostra=modo_poda2_amostra,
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
            for s in slots_cap:
                for gi in range(self.num_gdp):
                    self.gdp_S[gi][s].copy_(bk_S[s][gi])
                    self.gdp_conv[gi][s].copy_(bk_c[s][gi])
            torch.cuda.synchronize()

    @torch.no_grad()
    def _precapturar_grafos_boot(self) -> None:
        """Pré-captura os grafos HIP mais quentes no boot para eliminar latência de captura no 1º pedido.

        @return None
        @llmdoc Captura os buckets `(2048, 16384, 24576, 32768, 65536, 131072)` que cabem em
                `min(contexto_maximo, _buf_idx_scores_cap, _max_pags_por_seq * tam_pagina)` para
                `B=1 (T=4 + mtp_chain prof=3 k=1..4)` e `B in (2, 4, 8)` elegíveis (`T=2` + `T=4` quando
                `B <= _batch_mtp3_max_b` ou `B == 8` sob `_batch_mtp_adaptativo_b5` para troca dinâmica `T=2 <-> T=4`
                com 0 ms de trava), restaurando estados GDP e página scratch zerados ao concluir.
                Mede e registra tempo total, delta real de HBM3E usada (MiB) e HBM livre/usada (GiB) em
                `self._metricas_precaptura_boot`. Erros de kernel propagam explicitamente (fail-loud).
        """
        cap_lim = min(self.contexto_maximo, self._buf_idx_scores_cap, self._max_pags_por_seq * self.tam_pagina)
        caps = [c for c in (2048, 16384, 24576, 32768, 65536, 131072) if c <= cap_lim]
        if not caps:
            self._metricas_precaptura_boot = {
                "n_grafos": 0,
                "tempo_s": 0.0,
                "hbm_delta_mib": 0.0,
                "hbm_used_gib": 0.0,
                "hbm_free_gib": 0.0,
                "caps": [],
            }
            return
        torch.cuda.synchronize()
        free_antes, tot_antes = torch.cuda.mem_get_info()
        usada_antes = tot_antes - free_antes
        t0 = time.perf_counter()
        tem_poda2_amostra = bool(
            self.usar_poda2
            and self.poda_w_i8 is not None
            and getattr(self, "_fn_poda2_amostrar_lev", None) is not None
        )
        usar_poda_greedy_cap = (not tem_poda2_amostra) and self.usar_poda2 and (self.poda_w_i8 is not None)
        tem_mtp_poda2 = bool(self._mtp is not None and self.usar_poda2 and self.poda_w_i8 is not None)
        lotes_b = [b for b in (2, 4, 8) if b <= self.vagas]
        n_antes = len(self._grafos_decode)
        try:
            for cap in caps:
                # B=1: T=4 (spec GDP + CABECA-PODA2 amostrador/Leviathan) + mtp_chain(prof=3, k=1..4)
                self._buf_slot_ids[0] = 0
                if 4 <= self._m_max_scratch:
                    self._obter_ou_capturar_grafo_decode(
                        1,
                        usar_poda_greedy_cap,
                        ctx_cap=cap,
                        T=4,
                        modo_spec_gdp=True,
                        commit_greedy_spec=usar_poda_greedy_cap,
                        modo_poda2_amostra=tem_poda2_amostra,
                    )
                    if tem_mtp_poda2:
                        for k_pre in range(1, 5):
                            self._obter_ou_capturar_grafo_mtp3_chain(k_pre, ctx_cap=cap, prof=3)
                # B in (2, 4, 8): T=2 (+ mtp_batch) e T=4 (+ mtp_batch) quando B <= _batch_mtp3_max_b
                for B in lotes_b:
                    for b_i in range(B):
                        self._buf_slot_ids[b_i] = b_i
                    if B * 2 <= self._m_max_scratch:
                        self._obter_ou_capturar_grafo_decode(
                            B,
                            usar_poda_greedy_cap,
                            ctx_cap=cap,
                            T=2,
                            modo_spec_gdp=True,
                            commit_greedy_spec=usar_poda_greedy_cap,
                            modo_poda2_amostra=tem_poda2_amostra,
                        )
                        if tem_mtp_poda2:
                            self._obter_ou_capturar_grafo_mtp_batch(B, 2, ctx_cap=cap)
                    precapturar_t4 = (
                        (B <= self._batch_mtp3_max_b or (getattr(self, "_batch_mtp_adaptativo_b5", False) and B == 8))
                        and B * 4 <= self._m_max_scratch
                        and (getattr(self, "_fn_moe_m32", None) is not None or B * 4 <= 16)
                    )
                    if precapturar_t4:
                        self._obter_ou_capturar_grafo_decode(
                            B,
                            usar_poda_greedy_cap,
                            ctx_cap=cap,
                            T=4,
                            modo_spec_gdp=True,
                            commit_greedy_spec=usar_poda_greedy_cap,
                            modo_poda2_amostra=tem_poda2_amostra,
                        )
                        if tem_mtp_poda2:
                            self._obter_ou_capturar_grafo_mtp_batch(B, 4, ctx_cap=cap)
        finally:
            self._buf_slot_ids.copy_(torch.arange(self.vagas, dtype=torch.int32, device=self.device))
            for gi in range(self.num_gdp):
                self.gdp_S[gi].zero_()
                self.gdp_conv[gi].zero_()
            pg_sc = self._pagina_scratch_captura
            for di in range(self.num_dsa):
                self.dsa_kv_cache[di][pg_sc].zero_()
                self.dsa_idx_cache[di][pg_sc].zero_()
            if self._mtp is not None and self.mtp_k_cache is not None:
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
            torch.cuda.synchronize()
        dt_s = time.perf_counter() - t0
        free_depois, tot_depois = torch.cuda.mem_get_info()
        usada_depois = tot_depois - free_depois
        delta_mib = (usada_depois - usada_antes) / (1024.0 * 1024.0)
        usada_gib = usada_depois / (1024.0 ** 3)
        free_gib = free_depois / (1024.0 ** 3)
        n_capturados = len(self._grafos_decode) - n_antes
        self._metricas_precaptura_boot = {
            "n_grafos": int(n_capturados),
            "tempo_s": round(dt_s, 4),
            "hbm_delta_mib": round(delta_mib, 2),
            "hbm_used_gib": round(usada_gib, 3),
            "hbm_free_gib": round(free_gib, 3),
            "caps": list(caps),
        }
        print(
            f"[mistral5] Pre-captured {n_capturados} HIP graphs in {dt_s:.2f}s "
            f"(caps={caps}, HBM_delta={delta_mib:+.1f} MiB, HBM_used={usada_gib:.2f} GiB, HBM_free={free_gib:.2f} GiB)",
            flush=True,
        )

    def _executar_moe_roteado_prefill(
        self,
        bl: _BlocoPesosM5,
        L: int,
        x_sc: torch.Tensor,
        topk_ids_moe_buf: torch.Tensor,
        topk_w_moe_buf: torch.Tensor,
        ordem_i32_buf: torch.Tensor,
        tok_ord_i32_buf: torch.Tensor,
        w_ord_buf: torch.Tensor,
        znorm_buf: torch.Tensor,
        z_fp8_buf: torch.Tensor,
        z_sc_buf: torch.Tensor,
        h_fp8_buf: torch.Tensor,
        h_sc_buf: torch.Tensor,
        parcial_f32_buf: torch.Tensor,
        st: int,
    ) -> torch.Tensor:
        """Executa o ramo MoE roteado completo de um bloco (`x_sc -> ffn_out`) no stream HIP `st`.

        @param bl Pesos GPU do bloco MoE atual.
        @param L Número de tokens do chunk.
        @param x_sc Ativação de atalho `[L, 5632]` BF16 já pronta antes do mixer do mesmo bloco.
        @param topk_ids_moe_buf Buffer pré-alocado `[L, 10]` int32.
        @param topk_w_moe_buf Buffer pré-alocado `[L, 10]` float32.
        @param ordem_i32_buf Buffer pré-alocado `[L * 10]` int32.
        @param tok_ord_i32_buf Buffer pré-alocado `[L * 10]` int32.
        @param w_ord_buf Buffer pré-alocado `[L * 10]` float32.
        @param znorm_buf Buffer pré-alocado `[L, 1536]` BF16.
        @param z_fp8_buf Buffer pré-alocado `[L, 1536]` uint8.
        @param z_sc_buf Buffer pré-alocado `[L, 48]` uint8.
        @param h_fp8_buf Buffer pré-alocado `[L * 10, 7168]` uint8.
        @param h_sc_buf Buffer pré-alocado `[L * 10, 224]` uint8.
        @param parcial_f32_buf Buffer pré-alocado `[L, 10, 1536]` float32.
        @param st Ponteiro `hipStream_t` onde lançar todos os kernels do ramo MoE.
        @return Tensor `ffn_out` `[L, 5632]` BF16.
        @llmdoc Usa GEMM fundida `[gate | down]` (`2048 × 5632`), roteador BF16 strided, quantização MXFP8 strided,
                Counting Sort HIP 512 buckets + `tile_meta` fundido (sem `torch.argsort`) e MoE `BM=128` (`L >= 6144`,
                3-estágios + XCD-swizzle) ou `BM=64` (XCD-swizzle); pode rodar em paralelo com GDP/DSA num 2º stream.
        """
        assert bl.moe_biases is not None and bl.moe_norm_w is not None and bl.moe_up_w is not None
        assert bl.moe_w1_u8 is not None and bl.moe_s1_u8 is not None
        assert bl.moe_w2_u8 is not None and bl.moe_s2_u8 is not None

        topk_ids = topk_ids_moe_buf
        topk_w = topk_w_moe_buf
        M_tot = L * TOPK_MOE_M5
        znorm = znorm_buf

        fn_build_bm128 = getattr(self, "_fn_moe_build_tiles_bm128", None)
        fn_bm128_w1 = getattr(self, "_fn_moe_bm128_bn128_w1_quant", None)
        fn_bm128_w2 = getattr(self, "_fn_moe_bm128_bn128_w2_scatter", None)
        fn_build_bm64 = getattr(self, "_fn_moe_build_tiles_bm64", None)
        fn_bn128_w1 = getattr(self, "_fn_moe_bm64_bn128_w1_quant", None)
        fn_bn128_w2 = getattr(self, "_fn_moe_bm64_bn128_w2_scatter", None)
        fn_bm64_w1 = getattr(self, "_fn_moe_bm64_w1_quant", None)
        fn_bm64_w2 = getattr(self, "_fn_moe_bm64_w2_scatter", None)
        fn_csort_tiles = getattr(self, "_fn_moe_csort_tiles", None)
        fn_rot_strided = getattr(self, "_fn_moe_rotear_strided_bf16", None)
        fn_quant_strided = getattr(self, "_fn_quant_mxfp8_strided", None)

        usar_bm128 = (
            L >= 6144
            and fn_build_bm128 is not None
            and fn_bm128_w1 is not None
            and fn_bm128_w2 is not None
        )
        usar_v2_plus = usar_bm128 or (
            fn_build_bm64 is not None and fn_bn128_w1 is not None and fn_bn128_w2 is not None
        )

        # Projeção fundida `[gate(512) | down(1536)]` -> 1 única GEMM `[L, 2048]`, 0 `.float()`, 0 `.contiguous()`!
        usar_gd_fundido = (
            usar_v2_plus
            and bl.moe_gate_down_w is not None
            and fn_rot_strided is not None
            and fn_quant_strided is not None
        )
        z_tensor: torch.Tensor | None = None
        if usar_gd_fundido:
            gd = F.linear(x_sc, bl.moe_gate_down_w)
            _checar_rc(
                fn_rot_strided(
                    gd.data_ptr(), bl.moe_biases.data_ptr(),
                    topk_ids.data_ptr(), topk_w.data_ptr(),
                    self.routed_scale, L, 2048, st,
                ),
                "mk_m5_moe_rotear_sigmoid_topk10_strided_bf16",
            )
            _checar_rc(
                fn_quant_strided(
                    gd.data_ptr(), z_fp8_buf.data_ptr(), z_sc_buf.data_ptr(),
                    L, LATENTE_MOE_M5, NUM_ESPECIALISTAS_M5, 2048, st,
                ),
                "mk_m5_quant_bf16_para_mxfp8_strided",
            )
        else:
            assert bl.moe_gate_w is not None and bl.moe_down_w is not None
            gate_lgt = F.linear(x_sc, bl.moe_gate_w).float()
            _checar_rc(
                self.lib.mk_m5_moe_rotear_sigmoid_topk10(
                    gate_lgt.data_ptr(), bl.moe_biases.data_ptr(),
                    topk_ids.data_ptr(), topk_w.data_ptr(), self.routed_scale, L, st,
                ),
                "mk_m5_moe_rotear_sigmoid_topk10",
            )
            z_tensor = F.linear(x_sc, bl.moe_down_w)

        if usar_v2_plus:
            z_fp8 = z_fp8_buf
            z_sc = z_sc_buf
            if not usar_gd_fundido:
                assert z_tensor is not None
                _checar_rc(
                    self.lib.mk_m5_quant_bf16_para_mxfp8(
                        z_tensor.contiguous().data_ptr(), z_fp8.data_ptr(), z_sc.data_ptr(), L, LATENTE_MOE_M5, st,
                    ),
                    "mk_m5_quant_bf16_para_mxfp8",
                )

            bm_ativo = 128 if usar_bm128 else 64
            max_tiles_at = (M_tot + bm_ativo - 1) // bm_ativo + NUM_ESPECIALISTAS_M5
            if self._buf_prefill_tile_meta.shape[0] < max_tiles_at:
                self._buf_prefill_tile_meta = torch.empty((max_tiles_at, 3), dtype=torch.int32, device=self.device)
            tile_meta_at = self._buf_prefill_tile_meta
            d_nt_at = self._buf_prefill_d_ntiles

            if fn_csort_tiles is not None and hasattr(self, "_buf_csort_hist"):
                # Prefill v4: Counting Sort GPU (512 buckets) + tile_meta fundido em int32 (ZERO torch.argsort!)
                _checar_rc(
                    fn_csort_tiles(
                        topk_ids.data_ptr(), topk_w.data_ptr(),
                        self._buf_csort_hist.data_ptr(), self._buf_csort_err.data_ptr(),
                        ordem_i32_buf.data_ptr(), tok_ord_i32_buf.data_ptr(), w_ord_buf.data_ptr(),
                        tile_meta_at.data_ptr(), d_nt_at.data_ptr(),
                        M_tot, bm_ativo, st,
                    ),
                    "mk_m5_moe_csort_tiles_i32",
                )
                ordem_i32 = ordem_i32_buf
                tok_ord_i32 = tok_ord_i32_buf
                w_ord = w_ord_buf
            else:
                flat_e = topk_ids.view(-1)
                ordem = torch.argsort(flat_e, stable=True)
                e_ord = flat_e[ordem].contiguous()
                tok_ord_i32 = torch.div(ordem, TOPK_MOE_M5, rounding_mode="floor").to(torch.int32).contiguous()
                ordem_i32 = ordem.to(torch.int32).contiguous()
                w_ord = topk_w.view(-1)[ordem].contiguous()
                if usar_bm128:
                    assert fn_build_bm128 is not None
                    _checar_rc(
                        fn_build_bm128(e_ord.data_ptr(), tile_meta_at.data_ptr(), d_nt_at.data_ptr(), M_tot, st),
                        "mk_m5_moe_build_tiles_bm128",
                    )
                else:
                    assert fn_build_bm64 is not None
                    _checar_rc(
                        fn_build_bm64(e_ord.data_ptr(), tile_meta_at.data_ptr(), d_nt_at.data_ptr(), M_tot, st),
                        "mk_m5_moe_build_tiles_bm64",
                    )

            h_fp8 = h_fp8_buf
            h_sc = h_sc_buf
            parcial_f32 = parcial_f32_buf
            if usar_bm128:
                assert fn_bm128_w1 is not None and fn_bm128_w2 is not None
                _checar_rc(
                    fn_bm128_w1(
                        z_fp8.data_ptr(), z_sc.data_ptr(), tok_ord_i32.data_ptr(),
                        tile_meta_at.data_ptr(), d_nt_at.data_ptr(),
                        bl.moe_w1_u8.data_ptr(), bl.moe_s1_u8.data_ptr(),
                        h_fp8.data_ptr(), h_sc.data_ptr(),
                        self.clamp_scale, max_tiles_at, M_tot, st,
                    ),
                    "mk_m5_moe_grouped_bm128_bn128_w1_quant_mxfp8_bf16",
                )
                _checar_rc(
                    fn_bm128_w2(
                        h_fp8.data_ptr(), h_sc.data_ptr(), ordem_i32.data_ptr(), w_ord.data_ptr(),
                        tile_meta_at.data_ptr(), d_nt_at.data_ptr(),
                        bl.moe_w2_u8.data_ptr(), bl.moe_s2_u8.data_ptr(),
                        parcial_f32.data_ptr(), max_tiles_at, M_tot, st,
                    ),
                    "mk_m5_moe_grouped_bm128_bn128_w2_scatter_f32",
                )
            else:
                assert fn_bn128_w1 is not None and fn_bn128_w2 is not None
                _checar_rc(
                    fn_bn128_w1(
                        z_fp8.data_ptr(), z_sc.data_ptr(), tok_ord_i32.data_ptr(),
                        tile_meta_at.data_ptr(), d_nt_at.data_ptr(),
                        bl.moe_w1_u8.data_ptr(), bl.moe_s1_u8.data_ptr(),
                        h_fp8.data_ptr(), h_sc.data_ptr(),
                        self.clamp_scale, max_tiles_at, M_tot, st,
                    ),
                    "mk_m5_moe_grouped_bm64_bn128_w1_quant_mxfp8_bf16",
                )
                _checar_rc(
                    fn_bn128_w2(
                        h_fp8.data_ptr(), h_sc.data_ptr(), ordem_i32.data_ptr(), w_ord.data_ptr(),
                        tile_meta_at.data_ptr(), d_nt_at.data_ptr(),
                        bl.moe_w2_u8.data_ptr(), bl.moe_s2_u8.data_ptr(),
                        parcial_f32.data_ptr(), max_tiles_at, M_tot, st,
                    ),
                    "mk_m5_moe_grouped_bm64_bn128_w2_scatter_f32",
                )

            fn_red10 = getattr(self, "_fn_moe_reduzir10_rmsnorm", None)
            if fn_red10 is not None:
                _checar_rc(
                    fn_red10(
                        parcial_f32.data_ptr(), bl.moe_norm_w.data_ptr(),
                        znorm.data_ptr(), self.eps, L, st,
                    ),
                    "mk_m5_moe_reduzir10_rmsnorm_bf16",
                )
            else:
                routed_bf = parcial_f32.sum(dim=1).to(torch.bfloat16).contiguous()
                _checar_rc(
                    self.lib.mk_m5_rmsnorm_bf16(
                        routed_bf.data_ptr(), 0, bl.moe_norm_w.data_ptr(),
                        znorm.data_ptr(), self.eps, L, LATENTE_MOE_M5, st,
                    ),
                    "mk_m5_rmsnorm_bf16",
                )
            return F.linear(znorm, bl.moe_up_w)

        # Fallback legado (quando `mistral5.so` não tem kernels v2+)
        assert z_tensor is not None
        flat_e = topk_ids.view(-1)
        ordem = torch.argsort(flat_e, stable=True)
        e_ord = flat_e[ordem].contiguous()
        tok_ord = torch.div(ordem, TOPK_MOE_M5, rounding_mode="floor")
        w_ord = topk_w.view(-1)[ordem].contiguous()
        if fn_bm64_w1 is not None and fn_bm64_w2 is not None:
            z_fp8 = z_fp8_buf
            z_sc = z_sc_buf
            _checar_rc(
                self.lib.mk_m5_quant_bf16_para_mxfp8(
                    z_tensor.contiguous().data_ptr(), z_fp8.data_ptr(), z_sc.data_ptr(), L, LATENTE_MOE_M5, st,
                ),
                "mk_m5_quant_bf16_para_mxfp8",
            )
            tok_ord_i32 = tok_ord.to(torch.int32).contiguous()
            ordem_i32 = ordem.to(torch.int32).contiguous()
            exp_ids_u, counts_u = torch.unique_consecutive(e_ord, return_counts=True)
            exp_ids_i32 = exp_ids_u.to(torch.int32).contiguous()
            n_exps_ativos = int(exp_ids_i32.numel())
            exp_offs_i32 = torch.zeros((n_exps_ativos + 1,), dtype=torch.int32, device=self.device)
            exp_offs_i32[1:] = torch.cumsum(counts_u, dim=0, dtype=torch.int32)
            _checar_rc(
                fn_bm64_w1(
                    z_fp8.data_ptr(), z_sc.data_ptr(), tok_ord_i32.data_ptr(),
                    exp_ids_i32.data_ptr(), exp_offs_i32.data_ptr(),
                    bl.moe_w1_u8.data_ptr(), bl.moe_s1_u8.data_ptr(),
                    h_fp8_buf.data_ptr(), h_sc_buf.data_ptr(),
                    self.clamp_scale, n_exps_ativos, M_tot, st,
                ),
                "mk_m5_moe_grouped_bm64_w1_quant_mxfp8_bf16",
            )
            _checar_rc(
                fn_bm64_w2(
                    h_fp8_buf.data_ptr(), h_sc_buf.data_ptr(), ordem_i32.data_ptr(), w_ord.data_ptr(),
                    exp_ids_i32.data_ptr(), exp_offs_i32.data_ptr(),
                    bl.moe_w2_u8.data_ptr(), bl.moe_s2_u8.data_ptr(),
                    parcial_f32_buf.data_ptr(), n_exps_ativos, M_tot, st,
                ),
                "mk_m5_moe_grouped_bm64_w2_scatter_f32",
            )
            fn_red10 = getattr(self, "_fn_moe_reduzir10_rmsnorm", None)
            if fn_red10 is not None:
                _checar_rc(
                    fn_red10(
                        parcial_f32_buf.data_ptr(), bl.moe_norm_w.data_ptr(),
                        znorm.data_ptr(), self.eps, L, st,
                    ),
                    "mk_m5_moe_reduzir10_rmsnorm_bf16",
                )
            else:
                routed_bf = parcial_f32_buf.sum(dim=1).to(torch.bfloat16).contiguous()
                _checar_rc(
                    self.lib.mk_m5_rmsnorm_bf16(
                        routed_bf.data_ptr(), 0, bl.moe_norm_w.data_ptr(),
                        znorm.data_ptr(), self.eps, L, LATENTE_MOE_M5, st,
                    ),
                    "mk_m5_rmsnorm_bf16",
                )
            return F.linear(znorm, bl.moe_up_w)

        z_ord = z_tensor.index_select(0, tok_ord).contiguous()
        z_fp8 = torch.empty((M_tot, LATENTE_MOE_M5), dtype=torch.uint8, device=self.device)
        z_sc = torch.empty((M_tot, LATENTE_MOE_M5 // 32), dtype=torch.uint8, device=self.device)
        _checar_rc(
            self.lib.mk_m5_quant_bf16_para_mxfp8(z_ord.data_ptr(), z_fp8.data_ptr(), z_sc.data_ptr(), M_tot, LATENTE_MOE_M5, st),
            "mk_m5_quant_bf16_para_mxfp8",
        )
        max_tiles = (M_tot + 15) // 16 + NUM_ESPECIALISTAS_M5
        if self._buf_prefill_tile_meta.shape[0] < max_tiles:
            self._buf_prefill_tile_meta = torch.empty((max_tiles, 3), dtype=torch.int32, device=self.device)
        tile_meta = self._buf_prefill_tile_meta
        d_nt = self._buf_prefill_d_ntiles
        _checar_rc(
            self.lib.mk_m5_moe_build_tiles_prefill(e_ord.data_ptr(), tile_meta.data_ptr(), d_nt.data_ptr(), M_tot, st),
            "mk_m5_moe_build_tiles_prefill",
        )
        h_all = torch.empty((M_tot, OCULTO_MOE_M5), dtype=torch.bfloat16, device=self.device)
        _checar_rc(
            self.lib.mk_m5_moe_grouped_dinamico_bf16(
                z_fp8.data_ptr(), z_sc.data_ptr(), tile_meta.data_ptr(), d_nt.data_ptr(),
                bl.moe_w1_u8.data_ptr(), bl.moe_s1_u8.data_ptr(),
                h_all.data_ptr(), max_tiles, OCULTO_MOE_M5, LATENTE_MOE_M5, 1, self.clamp_scale, st,
            ),
            "mk_m5_moe_grouped_dinamico_bf16",
        )
        h_fp8 = torch.empty((M_tot, OCULTO_MOE_M5), dtype=torch.uint8, device=self.device)
        h_sc = torch.empty((M_tot, OCULTO_MOE_M5 // 32), dtype=torch.uint8, device=self.device)
        _checar_rc(
            self.lib.mk_m5_quant_bf16_para_mxfp8(h_all.data_ptr(), h_fp8.data_ptr(), h_sc.data_ptr(), M_tot, OCULTO_MOE_M5, st),
            "mk_m5_quant_bf16_para_mxfp8",
        )
        o_all = torch.empty((M_tot, LATENTE_MOE_M5), dtype=torch.bfloat16, device=self.device)
        _checar_rc(
            self.lib.mk_m5_moe_grouped_dinamico_bf16(
                h_fp8.data_ptr(), h_sc.data_ptr(), tile_meta.data_ptr(), d_nt.data_ptr(),
                bl.moe_w2_u8.data_ptr(), bl.moe_s2_u8.data_ptr(),
                o_all.data_ptr(), max_tiles, LATENTE_MOE_M5, OCULTO_MOE_M5, 0, self.clamp_scale, st,
            ),
            "mk_m5_moe_grouped_dinamico_bf16",
        )
        routed_ord = o_all.float() * w_ord.unsqueeze(-1)
        routed_unord = torch.empty_like(routed_ord)
        routed_unord[ordem] = routed_ord
        routed_lat = routed_unord.view(L, TOPK_MOE_M5, LATENTE_MOE_M5).sum(dim=1)
        routed_bf = routed_lat.to(torch.bfloat16)
        _checar_rc(
            self.lib.mk_m5_rmsnorm_bf16(
                routed_bf.data_ptr(), 0, bl.moe_norm_w.data_ptr(), znorm.data_ptr(), self.eps, L, LATENTE_MOE_M5, st,
            ),
            "mk_m5_rmsnorm_bf16",
        )
        return F.linear(znorm, bl.moe_up_w)

    @torch.no_grad()
    def _prefill_chunk_vaga(
        self,
        vaga: int,
        token_ids: list[int],
        paginas_seq: list[int],
        pos_ini: int,
        *,
        snap_gdp_em_offset: int | None = None,
    ) -> torch.Tensor:
        """Executa prefill matricial (em chunks de até `_prefill_chunk_max` tokens) de `token_ids` na `vaga` e devolve `h_final`.

        @param vaga Índice da vaga (`0..vagas-1`).
        @param token_ids Tokens do prompt/chunk a processar.
        @param paginas_seq Lista de páginas físicas alocadas para esta sequência.
        @param pos_ini Posição inicial absoluta na sequência (`0` no 1º chunk).
        @param snap_gdp_em_offset Offset intra-chunk opcional (`0 < cut < L`) onde capturar snapshot 0-ULP
                                  dos 40 estados GDP (`gdp_S`, `gdp_conv`) em `self._ultimo_snap_gdp_vaga[vaga]`,
                                  eliminando a passada extra das 52 camadas no último múltiplo de 64 tokens do prompt.
        @return Tensor `h_final` `[L, 5632]` BF16 de todos os tokens do chunk.
        @llmdoc Usa `F.linear` (rocBLAS MFMA BF16) nas projeções grandes, GDP WY/Householder-3 (com split
                intra-chunk exato quando `snap_gdp_em_offset` está ativo), `mk_m5_dsa_kv_write_fp8` +
                `mk_m5_dsa_attn_prefill_mfma_fp8` (caminho FP8 unificado sem divergência frio vs pós-Radix, A23)
                e MoE agrupado MXFP4 (`BM=128`/`BM=64` hardware CDNA4 `16x16x128_f8f6f4`). Quando
                `M5_PREFILL_DUAL_STREAM=1` (padrão), sobrepõe o MoE roteado (`x_sc -> ffn_out`) em
                `self._stream_moe_par` com o Mixer (`GDP`/`DSA`) + Shared Expert na stream principal,
                preservando 0-ULP bit-exato, `record_stream` completo e drenagem segura em `try/finally`.
        """
        st_main_obj = torch.cuda.current_stream(self.device)
        st = int(st_main_obj.cuda_stream)
        dual_stream_prefill = bool(getattr(self, "_usar_dual_stream_prefill", False))
        st_moe_obj: torch.cuda.Stream | None = None
        if dual_stream_prefill:
            st_moe_obj = getattr(self, "_stream_moe_par", None)
            if st_moe_obj is None:
                st_moe_obj = torch.cuda.Stream(device=self.device)
                self._stream_moe_par = st_moe_obj
            if getattr(self, "_ev_moe_fork", None) is None:
                self._ev_moe_fork = torch.cuda.Event()
            if getattr(self, "_ev_moe_join", None) is None:
                self._ev_moe_join = torch.cuda.Event()
        st_moe = int(st_moe_obj.cuda_stream) if st_moe_obj is not None else st
        L = len(token_ids)
        cut_gdp = int(snap_gdp_em_offset) if (snap_gdp_em_offset is not None and 0 < int(snap_gdp_em_offset) < L) else 0
        snap_S: list[torch.Tensor] = []
        snap_conv: list[torch.Tensor] = []
        tids = torch.tensor(token_ids, dtype=torch.long, device=self.device)
        emb = F.embedding(tids, self.tok_embeddings)
        streams = emb.unsqueeze(1).repeat(1, 3, 1).contiguous()

        x_mixer = torch.empty((L, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        x_sc = torch.empty((L, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        x_ffn = torch.empty((L, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        h_final = torch.empty((L, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device)
        slot_id_t = torch.tensor([vaga], dtype=torch.int32, device=self.device)

        slot_map = torch.tensor(
            [paginas_seq[(pos_ini + i) // self.tam_pagina] * self.tam_pagina + ((pos_ini + i) % self.tam_pagina) for i in range(L)],
            dtype=torch.int32,
            device=self.device,
        )
        n_pags_total = len(paginas_seq)
        bt = torch.tensor(paginas_seq, dtype=torch.int32, device=self.device).unsqueeze(0)
        t2r = torch.zeros((L,), dtype=torch.int32, device=self.device)
        seq_lens_t = torch.arange(pos_ini + 1, pos_ini + L + 1, dtype=torch.int32, device=self.device)
        pos_fim = pos_ini + L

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

        # Buffers de trabalho reutilizados por todo o loop de 52 blocos (evita churn do alocador sem reter HBM após o chunk)
        qkv_c_buf = torch.empty((L, GDP_CONV_DIM_M5), dtype=torch.bfloat16, device=self.device)
        of32_buf = torch.empty((L, GDP_CABECAS_M5, GDP_DIM_V_M5), dtype=torch.float32, device=self.device)
        onorm_buf = torch.empty((L, 2560), dtype=torch.bfloat16, device=self.device)
        q_c_buf = torch.empty((L, 8192), dtype=torch.bfloat16, device=self.device)
        k_c_buf = torch.empty((L, 256), dtype=torch.bfloat16, device=self.device)
        v_c_buf = torch.empty((L, 256), dtype=torch.bfloat16, device=self.device)
        ik_c_buf = torch.empty((L, 128), dtype=torch.bfloat16, device=self.device)
        iw_c_buf = torch.empty((L, 8), dtype=torch.bfloat16, device=self.device)
        a_out_buf = torch.empty((L, 8192), dtype=torch.bfloat16, device=self.device)
        qln_buf = torch.empty((L, DIM_OCULTA_M5), dtype=torch.bfloat16, device=self.device) if pos_fim > self.dsa_topk else None
        topk_idx_buf = torch.empty((L, self.dsa_topk), dtype=torch.int32, device=self.device) if pos_fim > self.dsa_topk else None
        topk_ids_moe_buf = torch.empty((L, TOPK_MOE_M5), dtype=torch.int32, device=self.device)
        topk_w_moe_buf = torch.empty((L, TOPK_MOE_M5), dtype=torch.float32, device=self.device)
        M_tot_chunk = L * TOPK_MOE_M5
        ordem_i32_buf = torch.empty((M_tot_chunk,), dtype=torch.int32, device=self.device)
        tok_ord_i32_buf = torch.empty((M_tot_chunk,), dtype=torch.int32, device=self.device)
        w_ord_buf = torch.empty((M_tot_chunk,), dtype=torch.float32, device=self.device)
        znorm_buf = torch.empty((L, LATENTE_MOE_M5), dtype=torch.bfloat16, device=self.device)
        z_fp8_buf = torch.empty((L, LATENTE_MOE_M5), dtype=torch.uint8, device=self.device)
        z_sc_buf = torch.empty((L, LATENTE_MOE_M5 // 32), dtype=torch.uint8, device=self.device)
        h_fp8_buf = torch.empty((M_tot_chunk, OCULTO_MOE_M5), dtype=torch.uint8, device=self.device)
        h_sc_buf = torch.empty((M_tot_chunk, OCULTO_MOE_M5 // 32), dtype=torch.uint8, device=self.device)
        parcial_f32_buf = torch.empty((L, TOPK_MOE_M5, LATENTE_MOE_M5), dtype=torch.float32, device=self.device)
        if st_moe_obj is not None:
            for buf_moe_par in (
                x_sc,
                topk_ids_moe_buf,
                topk_w_moe_buf,
                ordem_i32_buf,
                tok_ord_i32_buf,
                w_ord_buf,
                znorm_buf,
                z_fp8_buf,
                z_sc_buf,
                h_fp8_buf,
                h_sc_buf,
                parcial_f32_buf,
            ):
                buf_moe_par.record_stream(st_moe_obj)

        # Item (6): reutiliza um único buffer dinâmico de pontuações do indexador (até 1 GiB conforme folga HBM3E)
        # + scratch minúsculo para Top-K Multi-CTA quando `sub_l < 256` em contextos longos (112k..1M).
        scores_sub_buf: torch.Tensor | None = None
        cand_scores_buf: torch.Tensor | None = None
        cand_idx_buf: torch.Tensor | None = None
        l_max_idx = L
        if pos_fim > self.dsa_topk:
            free_idx_b, _ = torch.cuda.mem_get_info()
            idx_budget = max(
                PREFILL_IDX_SCORES_MAX_BYTES_M5,
                min(PREFILL_IDX_SCORES_AUTO_MAX_BYTES_M5, int(free_idx_b * 0.25)),
            )
            l_max_idx = min(L, max(1, idx_budget // max(1, pos_fim * 4)))
            scores_sub_buf = torch.empty((l_max_idx, pos_fim), dtype=torch.float32, device=self.device)

        n_blocos = len(self.blocos)
        moe_em_voo = False
        try:
            for bi in range(n_blocos):
                bl = self.blocos[bi]
                moe_em_paralelo = (st_moe_obj is not None) and (bl.ffn == "moe")
                ffn_out_par: torch.Tensor | None = None
                if moe_em_paralelo:
                    assert st_moe_obj is not None
                    self._ev_moe_fork.record(st_main_obj)
                    st_moe_obj.wait_event(self._ev_moe_fork)
                    moe_em_voo = True
                    with torch.cuda.stream(st_moe_obj):
                        ffn_out_par = self._executar_moe_roteado_prefill(
                            bl, L, x_sc,
                            topk_ids_moe_buf, topk_w_moe_buf,
                            ordem_i32_buf, tok_ord_i32_buf, w_ord_buf,
                            znorm_buf, z_fp8_buf, z_sc_buf,
                            h_fp8_buf, h_sc_buf, parcial_f32_buf,
                            st_moe,
                        )
                    self._ev_moe_join.record(st_moe_obj)

                # 1) Mixer
                if bl.mixer == "gdp":
                    qkv_gate = F.linear(x_mixer, bl.gdp_wqkv_gate)
                    decay_beta = F.linear(x_mixer, bl.gdp_w_decay_beta)
                    fn_conv_strided = getattr(self, "_fn_gdp_conv1d_strided", None)
                    fn_hh3_onorm = getattr(self, "_fn_gdp_hh3_onorm", None)
                    fn_wy = getattr(self, "_fn_gdp_prefill_wy", None)
                    fn_wy_strided = getattr(self, "_fn_gdp_prefill_wy_strided", None)
                    fn_wy_ws = getattr(self, "_fn_gdp_prefill_wy_ws", None)

                    def _exec_gdp_seg(seg_ini: int, seg_fim: int) -> None:
                        L_seg = seg_fim - seg_ini
                        qg_s = qkv_gate[seg_ini:seg_fim]
                        db_s = decay_beta[seg_ini:seg_fim]
                        qkv_c_s = qkv_c_buf[seg_ini:seg_fim]
                        of32_s = of32_buf[seg_ini:seg_fim]
                        onorm_s = onorm_buf[seg_ini:seg_fim]
                        if fn_conv_strided is not None and fn_hh3_onorm is not None:
                            _checar_rc(
                                fn_conv_strided(
                                    qg_s.data_ptr(), 30720, bl.gdp_conv_w.data_ptr(),
                                    self.gdp_conv[bl.gdp_idx].data_ptr(), qkv_c_s.data_ptr(),
                                    vaga, L_seg, st,
                                ),
                                "mk_m5_gdp_conv1d_silu_strided_bf16",
                            )
                            if fn_wy_strided is not None and fn_wy_ws is not None and L_seg >= 64 and qg_s.is_contiguous() and db_s.is_contiguous():
                                ws_bytes = int(fn_wy_ws(L_seg))
                                ws_buf = getattr(self, "_buf_gdp_wy_ws", None)
                                if ws_buf is None or ws_buf.numel() * ws_buf.element_size() < ws_bytes:
                                    ws_buf = torch.empty((ws_bytes + 3) // 4, dtype=torch.float32, device=self.device)
                                    self._buf_gdp_wy_ws = ws_buf
                                _checar_rc(
                                    fn_wy_strided(
                                        qkv_c_s.data_ptr(),
                                        qg_s.data_ptr() + GDP_CONV_DIM_M5 * 2,
                                        db_s.data_ptr(),
                                        db_s.data_ptr() + GDP_CABECAS_M5 * 2,
                                        bl.gdp_a_log.data_ptr(), bl.gdp_dt_bias.data_ptr(),
                                        self.gdp_S[bl.gdp_idx].data_ptr(), vaga,
                                        of32_s.data_ptr(), bl.gdp_o_norm_w.data_ptr(), onorm_s.data_ptr(),
                                        ws_buf.data_ptr(), L_seg, self.gdp_lower_bound, self.eps,
                                        30720, 160, 160, st,
                                    ),
                                    "mk_m5_gdp_prefill_wy_strided_bf16",
                                )
                            else:
                                gate_c = qg_s[:, GDP_CONV_DIM_M5:].contiguous()
                                dec_c = db_s[:, :GDP_CABECAS_M5].contiguous()
                                bet_c = db_s[:, GDP_CABECAS_M5:].contiguous()
                                if fn_wy is not None and fn_wy_ws is not None and L_seg >= 64:
                                    ws_bytes = int(fn_wy_ws(L_seg))
                                    ws_buf = getattr(self, "_buf_gdp_wy_ws", None)
                                    if ws_buf is None or ws_buf.numel() * ws_buf.element_size() < ws_bytes:
                                        ws_buf = torch.empty((ws_bytes + 3) // 4, dtype=torch.float32, device=self.device)
                                        self._buf_gdp_wy_ws = ws_buf
                                    _checar_rc(
                                        fn_wy(
                                            qkv_c_s.data_ptr(), gate_c.data_ptr(), dec_c.data_ptr(), bet_c.data_ptr(),
                                            bl.gdp_a_log.data_ptr(), bl.gdp_dt_bias.data_ptr(),
                                            self.gdp_S[bl.gdp_idx].data_ptr(), vaga,
                                            of32_s.data_ptr(), bl.gdp_o_norm_w.data_ptr(), onorm_s.data_ptr(),
                                            ws_buf.data_ptr(), L_seg, self.gdp_lower_bound, self.eps, st,
                                        ),
                                        "mk_m5_gdp_prefill_wy_bf16",
                                    )
                                else:
                                    _checar_rc(
                                        fn_hh3_onorm(
                                            qkv_c_s.data_ptr(), gate_c.data_ptr(), dec_c.data_ptr(), bet_c.data_ptr(),
                                            bl.gdp_a_log.data_ptr(), bl.gdp_dt_bias.data_ptr(),
                                            self.gdp_S[bl.gdp_idx].data_ptr(), slot_id_t.data_ptr(),
                                            of32_s.data_ptr(), bl.gdp_o_norm_w.data_ptr(), onorm_s.data_ptr(),
                                            1, L_seg, self.gdp_lower_bound, self.eps, st,
                                        ),
                                        "mk_m5_gdp_hh3_onorm_bf16",
                                    )
                        else:
                            gate_c = torch.empty((L_seg, 2560), dtype=torch.bfloat16, device=self.device)
                            dec_c = torch.empty((L_seg, GDP_CABECAS_M5), dtype=torch.bfloat16, device=self.device)
                            bet_c = torch.empty((L_seg, 120), dtype=torch.bfloat16, device=self.device)
                            _checar_rc(
                                self.lib.mk_m5_unpack_gdp_qkv_bf16(
                                    qg_s.data_ptr(), db_s.data_ptr(),
                                    qkv_c_s.data_ptr(), gate_c.data_ptr(), dec_c.data_ptr(), bet_c.data_ptr(),
                                    L_seg, st,
                                ),
                                "mk_m5_unpack_gdp_qkv_bf16",
                            )
                            _checar_rc(
                                self.lib.mk_m5_gdp_completo_bf16(
                                    qkv_c_s.data_ptr(), gate_c.data_ptr(), dec_c.data_ptr(), bet_c.data_ptr(),
                                    self.gdp_conv[bl.gdp_idx].data_ptr(), bl.gdp_conv_w.data_ptr(),
                                    bl.gdp_a_log.data_ptr(), bl.gdp_dt_bias.data_ptr(),
                                    self.gdp_S[bl.gdp_idx].data_ptr(), slot_id_t.data_ptr(),
                                    of32_s.data_ptr(), bl.gdp_o_norm_w.data_ptr(), onorm_s.data_ptr(),
                                    1, L_seg, self.gdp_lower_bound, self.eps, st,
                                ),
                                "mk_m5_gdp_completo_bf16",
                            )

                    if cut_gdp > 0:
                        _exec_gdp_seg(0, cut_gdp)
                        snap_S.append(self.gdp_S[bl.gdp_idx][vaga].clone())
                        snap_conv.append(self.gdp_conv[bl.gdp_idx][vaga].clone())
                        _exec_gdp_seg(cut_gdp, L)
                    else:
                        _exec_gdp_seg(0, L)
                    mixer_out = F.linear(onorm_buf, bl.gdp_wo)
                else:
                    q_c = q_c_buf
                    k_c = k_c_buf
                    v_c = v_c_buf
                    ik_c = ik_c_buf
                    iw_c = iw_c_buf
                    qkv = F.linear(x_mixer, bl.dsa_wqkv)
                    ikw = F.linear(x_mixer, bl.idx_wk_wp)
                    _checar_rc(
                        self.lib.mk_m5_unpack_dsa_qkv_bf16(
                            qkv.data_ptr(), ikw.data_ptr(),
                            q_c.data_ptr(), k_c.data_ptr(), v_c.data_ptr(), ik_c.data_ptr(), iw_c.data_ptr(),
                            L, st,
                        ),
                        "mk_m5_unpack_dsa_qkv_bf16",
                    )
                    _checar_rc(
                        self.lib.mk_m5_dsa_kv_write_fp8(
                            k_c.data_ptr(), v_c.data_ptr(), self.dsa_kv_cache[bl.dsa_idx].data_ptr(),
                            slot_map.data_ptr(), L, self.tam_pagina, st,
                        ),
                        "mk_m5_dsa_kv_write_fp8",
                    )
                    _checar_rc(
                        self.lib.mk_m5_dsa_indexer_k_write_fp8(
                            ik_c.data_ptr(), bl.idx_k_ln_w.data_ptr(), bl.idx_k_ln_b.data_ptr(),
                            self.dsa_idx_cache[bl.dsa_idx].data_ptr(), slot_map.data_ptr(),
                            self.idx_eps, 1e-10, L, self.tam_pagina, st,
                        ),
                        "mk_m5_dsa_indexer_k_write_fp8",
                    )

                    # Caminho unificado FP8 sobre o cache KV recém-escrito (A23: zero divergência frio vs pós-Radix)
                    topk_ptr = 0
                    topk_idx: torch.Tensor | None = None
                    if pos_fim > self.dsa_topk:
                        assert qln_buf is not None and topk_idx_buf is not None and scores_sub_buf is not None
                        qln = qln_buf
                        _checar_rc(
                            self.lib.mk_m5_layernorm_bf16(
                                x_mixer.data_ptr(), bl.idx_q_ln_w.data_ptr(), bl.idx_q_ln_b.data_ptr(),
                                qln.data_ptr(), self.idx_eps, L, DIM_OCULTA_M5, st,
                            ),
                            "mk_m5_layernorm_bf16",
                        )
                        qb = F.linear(qln, bl.idx_wq_b)
                        topk_idx = topk_idx_buf
                        fn_idx_mfma = getattr(self, "_fn_dsa_idx_scores_prefill_mfma_fp8", None)
                        fn_topk_radix = getattr(self, "_fn_dsa_topk2048_radix", None)
                        fn_topk_split = getattr(self, "_fn_dsa_topk2048_split", None)
                        usar_topk_nativo = (
                            fn_topk_radix is not None and 1 <= self.dsa_topk <= 2048 and pos_fim >= self.dsa_topk
                        )
                        for sub_ini in range(0, L, l_max_idx):
                            sub_fim = min(sub_ini + l_max_idx, L)
                            sub_l = sub_fim - sub_ini
                            scores_sub = scores_sub_buf[:sub_l]
                            if fn_idx_mfma is not None:
                                _checar_rc(
                                    fn_idx_mfma(
                                        qb[sub_ini:sub_fim].contiguous().data_ptr(),
                                        iw_c[sub_ini:sub_fim].contiguous().data_ptr(),
                                        self.dsa_idx_cache[bl.dsa_idx].data_ptr(),
                                        bt.data_ptr(),
                                        t2r[sub_ini:sub_fim].data_ptr(),
                                        seq_lens_t[sub_ini:sub_fim].data_ptr(),
                                        scores_sub.data_ptr(),
                                        sub_l, pos_fim, n_pags_total, self.tam_pagina, st,
                                    ),
                                    "mk_m5_dsa_indexer_scores_prefill_mfma_fp8",
                                )
                            else:
                                _checar_rc(
                                    self.lib.mk_m5_dsa_indexer_scores_fp8(
                                        qb[sub_ini:sub_fim].contiguous().data_ptr(),
                                        iw_c[sub_ini:sub_fim].contiguous().data_ptr(),
                                        self.dsa_idx_cache[bl.dsa_idx].data_ptr(),
                                        bt.data_ptr(),
                                        t2r[sub_ini:sub_fim].data_ptr(),
                                        seq_lens_t[sub_ini:sub_fim].data_ptr(),
                                        scores_sub.data_ptr(),
                                        sub_l, pos_fim, n_pags_total, self.tam_pagina, st,
                                    ),
                                    "mk_m5_dsa_indexer_scores_fp8",
                                )
                            if usar_topk_nativo:
                                assert fn_topk_radix is not None
                                if fn_topk_split is not None and sub_l < 256 and pos_fim >= self.dsa_topk * 2:
                                    n_sp_tk = min(8, max(2, (256 + sub_l - 1) // sub_l), pos_fim // self.dsa_topk)
                                    cand_cols = n_sp_tk * self.dsa_topk
                                    if cand_scores_buf is None or cand_scores_buf.shape[0] < sub_l or cand_scores_buf.shape[1] < cand_cols:
                                        cand_scores_buf = torch.empty((l_max_idx, cand_cols), dtype=torch.float32, device=self.device)
                                        cand_idx_buf = torch.empty((l_max_idx, cand_cols), dtype=torch.int32, device=self.device)
                                    assert cand_idx_buf is not None
                                    c_sc_sub = cand_scores_buf.view(-1)[: sub_l * cand_cols].view(sub_l, cand_cols)
                                    c_ix_sub = cand_idx_buf.view(-1)[: sub_l * cand_cols].view(sub_l, cand_cols)
                                    _checar_rc(
                                        fn_topk_split(
                                            scores_sub.data_ptr(),
                                            c_sc_sub.data_ptr(),
                                            c_ix_sub.data_ptr(),
                                            topk_idx[sub_ini:sub_fim].data_ptr(),
                                            sub_l, pos_fim, self.dsa_topk, n_sp_tk, st,
                                        ),
                                        "mk_m5_dsa_topk2048_split_f32",
                                    )
                                else:
                                    _checar_rc(
                                        fn_topk_radix(
                                            scores_sub.data_ptr(),
                                            topk_idx[sub_ini:sub_fim].data_ptr(),
                                            sub_l, pos_fim, self.dsa_topk, st,
                                        ),
                                        "mk_m5_dsa_topk2048_radix_f32",
                                    )
                            else:
                                topk_idx[sub_ini:sub_fim].copy_(
                                    torch.topk(scores_sub, k=self.dsa_topk, dim=-1).indices.to(torch.int32)
                                )
                        topk_ptr = topk_idx.data_ptr()

                    a_out = a_out_buf
                    fn_dsa_prefill = getattr(self, "_fn_dsa_attn_prefill_mfma_fp8", None)
                    if fn_dsa_prefill is not None:
                        _checar_rc(
                            fn_dsa_prefill(
                                q_c.data_ptr(), self.dsa_kv_cache[bl.dsa_idx].data_ptr(), bt.data_ptr(),
                                t2r.data_ptr(), seq_lens_t.data_ptr(), topk_ptr, a_out.data_ptr(),
                                L, n_pags_total, self.tam_pagina, self.dsa_topk, st,
                            ),
                            "mk_m5_dsa_attn_prefill_mfma_fp8",
                        )
                    else:
                        n_sp = 1
                        pout = torch.empty((L, n_sp, 32, 256), dtype=torch.float32, device=self.device)
                        plse = torch.empty((L, n_sp, 32), dtype=torch.float32, device=self.device)
                        _checar_rc(
                            self.lib.mk_m5_dsa_attn_splitkv_fp8(
                                q_c.data_ptr(), self.dsa_kv_cache[bl.dsa_idx].data_ptr(), bt.data_ptr(),
                                t2r.data_ptr(), seq_lens_t.data_ptr(), topk_ptr,
                                pout.data_ptr(), plse.data_ptr(), a_out.data_ptr(),
                                L, n_pags_total, self.tam_pagina, self.dsa_topk, n_sp, st,
                            ),
                            "mk_m5_dsa_attn_splitkv_fp8",
                        )
                    mixer_out = F.linear(a_out, bl.dsa_wo)

                # 2) FFN + Wide Residual
                prox = self.blocos[bi + 1] if (bi + 1 < n_blocos) else None
                if bl.ffn == "none":
                    r1 = prox.attn_r_logit.data_ptr() if prox is not None else self.wide_readout_logit.data_ptr()
                    nw1 = prox.attn_norm_w.data_ptr() if prox is not None else self.norm_weight.data_ptr()
                    o1 = x_mixer.data_ptr() if prox is not None else h_final.data_ptr()
                    has_sc2 = (prox is not None and prox.ffn == "moe")
                    _checar_rc(
                        self.lib.mk_m5_wide_write_read_norm_bf16(
                            streams.data_ptr(), mixer_out.data_ptr(), 0,
                            bl.attn_w_logit.data_ptr(), bl.attn_ret_logit.data_ptr(), self.max_forget,
                            r1, nw1, o1,
                            prox.sc_r_logit.data_ptr() if has_sc2 else 0,
                            prox.sc_norm_w.data_ptr() if has_sc2 else 0,
                            x_sc.data_ptr() if has_sc2 else 0,
                            self.eps, L, st,
                        ),
                        "mk_m5_wide_write_read_norm_bf16",
                    )
                    continue

                _checar_rc(
                    self.lib.mk_m5_wide_write_read_norm_bf16(
                        streams.data_ptr(), mixer_out.data_ptr(), 0,
                        bl.attn_w_logit.data_ptr(), bl.attn_ret_logit.data_ptr(), self.max_forget,
                        bl.ffn_r_logit.data_ptr(), bl.ffn_norm_w.data_ptr(), x_ffn.data_ptr(),
                        0, 0, 0, self.eps, L, st,
                    ),
                    "mk_m5_wide_write_read_norm_bf16",
                )

                extra_ptr = 0
                if bl.ffn == "dense":
                    u = F.linear(x_ffn, bl.dense_w1)
                    _checar_rc(
                        self.lib.mk_m5_clamped_relu2_bf16(u.data_ptr(), u.data_ptr(), self.clamp_scale, u.numel(), st),
                        "mk_m5_clamped_relu2_bf16",
                    )
                    ffn_out = F.linear(u, bl.dense_w2)
                else:
                    us = F.linear(x_ffn, bl.moe_sh_w1)
                    _checar_rc(
                        self.lib.mk_m5_clamped_relu2_bf16(us.data_ptr(), us.data_ptr(), self.clamp_scale, us.numel(), st),
                        "mk_m5_clamped_relu2_bf16",
                    )
                    sh_out = F.linear(us, bl.moe_sh_w2)
                    extra_ptr = sh_out.data_ptr()
                    if moe_em_paralelo:
                        assert ffn_out_par is not None
                        st_main_obj.wait_event(self._ev_moe_join)
                        ffn_out_par.record_stream(st_main_obj)
                        moe_em_voo = False
                        ffn_out = ffn_out_par
                    else:
                        ffn_out = self._executar_moe_roteado_prefill(
                            bl, L, x_sc,
                            topk_ids_moe_buf, topk_w_moe_buf,
                            ordem_i32_buf, tok_ord_i32_buf, w_ord_buf,
                            znorm_buf, z_fp8_buf, z_sc_buf,
                            h_fp8_buf, h_sc_buf, parcial_f32_buf,
                            st,
                        )

                r1 = prox.attn_r_logit.data_ptr() if prox is not None else self.wide_readout_logit.data_ptr()
                nw1 = prox.attn_norm_w.data_ptr() if prox is not None else self.norm_weight.data_ptr()
                o1 = x_mixer.data_ptr() if prox is not None else h_final.data_ptr()
                has_sc2 = (prox is not None and prox.ffn == "moe")
                _checar_rc(
                    self.lib.mk_m5_wide_write_read_norm_bf16(
                        streams.data_ptr(), ffn_out.data_ptr(), extra_ptr,
                        bl.ffn_w_logit.data_ptr(), bl.ffn_ret_logit.data_ptr(), self.max_forget,
                        r1, nw1, o1,
                        prox.sc_r_logit.data_ptr() if has_sc2 else 0,
                        prox.sc_norm_w.data_ptr() if has_sc2 else 0,
                        x_sc.data_ptr() if has_sc2 else 0,
                        self.eps, L, st,
                    ),
                    "mk_m5_wide_write_read_norm_bf16",
                )
        finally:
            if moe_em_voo and st_moe_obj is not None:
                st_main_obj.wait_stream(st_moe_obj)
                st_moe_obj.synchronize()
                moe_em_voo = False

        snap_map = getattr(self, "_ultimo_snap_gdp_vaga", None)
        if snap_map is None:
            snap_map = {}
            self._ultimo_snap_gdp_vaga = snap_map
        if cut_gdp > 0:
            snap_map[vaga] = (snap_S, snap_conv)
        else:
            snap_map.pop(vaga, None)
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
        """Amostra o próximo token a partir de `h_last [1, 5632]` (CABECA-PODA 0-ULP no greedy; BF16 MFMA no T>0).

        @param h_last Estado oculto final normalizado `[1, 5632]` BF16.
        @param temperatura Temperatura (`0.0` = greedy).
        @param top_p Nucleus sampling (`<= 1.0`).
        @param top_k Top-K sampling (`<= 0` desativa).
        @param presence_penalty Penalidade de presença aditiva.
        @param vistos Conjunto de IDs já gerados na requisição (para `presence_penalty`).
        @param min_p Filtro relativo ao pico (`0.0` desativa; oficial Mistral 5 = `0.005`).
        @return ID do próximo token.
        @llmdoc Usa `F.linear(h_last, self.output_weight).float()` em BF16 nativo (~0.45 ms vs ~5 ms FP32);
                qualquer NaN dispara `RuntimeError` (D-R32-1).
        """
        if temperatura <= 0.0 and presence_penalty == 0.0 and self.usar_poda2:
            _checar_rc(
                self.lib.mk_m5_poda2_greedy_bf16(
                    h_last.data_ptr(), self.output_weight.data_ptr(),
                    self.poda_w_i8.data_ptr(), self.poda_scale.data_ptr(), self.poda_err.data_ptr(),
                    self._buf_poda_n1[:1].data_ptr(), self._buf_poda_mlo[:1].data_ptr(),
                    self._buf_poda_hi[:1].data_ptr(), self._buf_poda_cids[:1].data_ptr(),
                    self._buf_poda_ccnt[:1].data_ptr(), self._buf_poda_err[:1].data_ptr(),
                    self._buf_poda_tok[:1].data_ptr(), self._buf_poda_lgt[:1].data_ptr(),
                    1, VOCAB_M5, 4096, self._stream_ptr(),
                ),
                "mk_m5_poda2_greedy_bf16",
            )
            self._buf_poda_host[:, :1].copy_(self._buf_poda_tok_err[:, :1])
            err = int(self._buf_poda_host[1, 0])
            if err == 0:
                return int(self._buf_poda_host[0, 0])
            if err != 2:
                raise RuntimeError(f"CABECA-PODA D-R32-1 numerical fault (err={err})")

        logits = F.linear(h_last, self.output_weight).float()[0]
        if not torch.isfinite(logits).all():
            raise RuntimeError("D-R32-1 numerical fault: non-finite logits in lm_head")
        if presence_penalty != 0.0 and vistos:
            idx_v = torch.tensor(list(vistos), dtype=torch.long, device=self.device)
            logits.index_add_(0, idx_v, torch.full((len(vistos),), -float(presence_penalty), dtype=torch.float32, device=self.device))
        if temperatura <= 0.0:
            return int(torch.argmax(logits).item())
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
        for i in range(k):
            p = pos_ini_mtp + i
            self._buf_mtp_tok_in[i] = toks_acc[i]
            self._buf_kv_slot_map[i] = paginas[p // self.tam_pagina] * self.tam_pagina + (p % self.tam_pagina)
            self._buf_seq_lens[i] = p + 1
            self._buf_tok_to_req[i] = 0
        self._buf_mtp_h_in[:k].copy_(h_trunk_acc)

        cap0 = self._bucket_ctx_grafo(pos_ini_mtp + k) if self.usar_hip_graph else 0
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
            lgt = F.linear(self._buf_mtp_out[k - 1 : k], self.output_weight).float()[0]
            if not torch.isfinite(lgt).all():
                raise RuntimeError("D-R32-1 numerical fault: non-finite logits in MTP draft step 0")
            if presence_penalty != 0.0 and vistos:
                idx_v = torch.tensor(list(vistos), dtype=torch.long, device=self.device)
                lgt.index_add_(0, idx_v, torch.full((len(vistos),), -float(presence_penalty), dtype=torch.float32, device=self.device))
            if temperatura <= 0.0:
                d_tok = int(torch.argmax(lgt).item())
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
            self._buf_tok_to_req[0] = 0

            cap_s = self._bucket_ctx_grafo(p + 1) if self.usar_hip_graph else 0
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
                lgt = F.linear(self._buf_mtp_out[:1], self.output_weight).float()[0]
                if not torch.isfinite(lgt).all():
                    raise RuntimeError(f"D-R32-1 numerical fault: non-finite logits in MTP draft step {step}")
                if presence_penalty != 0.0:
                    v_all = vistos | set(drafts)
                    if v_all:
                        idx_v = torch.tensor(list(v_all), dtype=torch.long, device=self.device)
                        lgt.index_add_(0, idx_v, torch.full((len(v_all),), -float(presence_penalty), dtype=torch.float32, device=self.device))
                if temperatura <= 0.0:
                    d_tok = int(torch.argmax(lgt).item())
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
    ) -> list[int]:
        """Formata mensagens de chat em IDs Tekken v15 segundo o protocolo Mistral 5.

        @param mensagens Lista de mensagens (`role`/`papel`, `content`/`conteudo`, `chamadas`/`tool_calls`).
        @param sistema Prompt de sistema opcional do campo `sistema` da requisição IPC (A11/A40).
        @param variaveis_template Dicionário opcional com `enable_thinking` e `reasoning_effort`.
        @param tools Lista opcional de ferramentas (alias de `ferramentas`).
        @param ferramentas Lista opcional de ferramentas no contrato REDLINE.
        @param prefixo_forcado Prefixo opcional de saída forçada (desliga raciocínio e injeta tokens Tekken, A14).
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
        )

    @staticmethod
    def _hashes_blocos_radix(ids: list[int], tam_pagina: int, max_blks: int) -> list[bytes]:
        """Calcula hashes encadeados incrementais BLAKE2b-128 por bloco de `tam_pagina` tokens em O(n).

        @param ids Sequência completa de tokens de entrada.
        @param tam_pagina Tamanho do bloco alinhado à página (`64`).
        @param max_blks Quantidade máxima de blocos completos a indexar.
        @return Lista de `max_blks` digests de 16 bytes (índice `b` representa `ids[:(b + 1) * tam_pagina]`).
        @llmdoc Substitui `tuple(ids[:nb*64])` em loop O(n²) por passe linear O(n) (A19).
        """
        hashes: list[bytes] = []
        h_prev = b""
        for bi in range(max_blks):
            bloco = ids[bi * tam_pagina : (bi + 1) * tam_pagina]
            h = hashlib.blake2b(digest_size=16)
            h.update(h_prev)
            h.update(array.array("q", bloco).tobytes())
            h_prev = h.digest()
            hashes.append(h_prev)
        return hashes

    @staticmethod
    def _calcular_bytes_entrada_radix(ent: dict[str, Any]) -> int:
        """Contabiliza o tamanho exato em bytes de uma entrada do cache Radix em RAM CPU (A20).

        @param ent Dicionário de snapshot Radix contendo tensores GDP, DSA, MTP opcional, `h_last` e `tokens`.
        @return Quantidade total exata em bytes.
        @llmdoc Usado na evicção LRU por orçamento de bytes (`M5_RADIX_MAX_BYTES`).
        """
        total = 0
        toks = ent.get("tokens")
        if toks is not None:
            total += len(toks) * getattr(toks, "itemsize", 8)
        for chave_lista in ("gdp_S", "gdp_conv", "dsa_kv", "dsa_idx"):
            for t in ent.get(chave_lista) or ():
                total += int(t.numel() * t.element_size())
        for chave_t in ("mtp_k", "mtp_v", "mtp_idx", "h_last"):
            t = ent.get(chave_t)
            if t is not None:
                total += int(t.numel() * t.element_size())
        return total

    def _buscar_prefixo_radix(
        self,
        ids_entrada: list[int],
        vaga: int,
        paginas: list[int],
        usar_mtp: bool,
    ) -> tuple[int, torch.Tensor | None]:
        """Restaura o maior prefixo alinhado a página (`64` tokens) já em cache Radix na `vaga` (100% bit-exato).

        @param ids_entrada Tokens completos do prompt.
        @param vaga Índice da vaga (`0..vagas-1`).
        @param paginas Páginas físicas já alocadas para a sequência.
        @param usar_mtp Se True, exige que o snapshot contenha também o KV do MTP e `h_last` para recompor `pos-1`.
        @return Tupla `(tokens_restaurados, h_last_ou_None)` (`(0, None)` em miss).
        @llmdoc Usa hash encadeado incremental O(n) + validação exata dos tokens no hit (A19); para MTP,
                devolve `h_last` da posição `pos_radix - 1` para recomputar o slot `pos_radix - 1` do KV MTP
                com `ids_entrada[pos_radix]` real do novo pedido (A28).
        """
        self._ultimo_hit_radix_pos_puro = 0
        max_blks = (len(ids_entrada) - 1) // self.tam_pagina
        if max_blks <= 0:
            self._metricas_radix["misses"] += 1
            return 0, None

        cache_t2 = getattr(self, "_cache_tier2", None)
        if cache_t2 is not None:
            ent_t2 = cache_t2.buscar_melhor_prefixo(ids_entrada)
            if ent_t2 is None:
                self._metricas_radix["misses"] += 1
                return 0, None
            toks_hit = len(ent_t2.tokens)
            nb = toks_hit // self.tam_pagina
            if (
                nb <= 0
                or toks_hit != nb * self.tam_pagina
                or nb > len(paginas)
                or (
                    usar_mtp
                    and (
                        ent_t2.num_accepted_prev != 1
                        or "draft::mtp_k" not in ent_t2.kv_paginas
                        or ent_t2.h_alvo_ultimo is None
                    )
                )
            ):
                self._metricas_radix["misses"] += 1
                return 0, None

            kv_dst: dict[str, torch.Tensor] = {}
            for di in range(self.num_dsa):
                kv_dst[f"dsa_kv_{di}"] = self.dsa_kv_cache[di]
                kv_dst[f"dsa_idx_{di}"] = self.dsa_idx_cache[di]
            if "draft::mtp_k" in ent_t2.kv_paginas and self._mtp is not None:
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
            h_last_t2 = res_t2["h_alvo_ultimo"] if (usar_mtp and self._mtp is not None) else None
            return toks_hit, h_last_t2

        if not self._radix_prefixos:
            self._metricas_radix["misses"] += 1
            return 0, None

        hashes = self._hashes_blocos_radix(ids_entrada, self.tam_pagina, max_blks)
        for nb in range(max_blks, 0, -1):
            chave = (nb, hashes[nb - 1])
            ent = self._radix_prefixos.get(chave)
            if ent is None:
                continue
            if usar_mtp and not ent.get("tem_mtp", False):
                continue
            toks_hit = nb * self.tam_pagina
            # Validação exata dos tokens para eliminar qualquer risco teórico de colisão de hash (A19)
            if ent.get("tokens") != array.array("q", ids_entrada[:toks_hit]):
                continue
            # Atualiza ordem LRU
            del self._radix_prefixos[chave]
            self._radix_prefixos[chave] = ent

            dst_pags = torch.tensor(paginas[:nb], dtype=torch.long, device=self.device)
            for gi in range(self.num_gdp):
                self.gdp_S[gi][vaga].copy_(ent["gdp_S"][gi], non_blocking=True)
                self.gdp_conv[gi][vaga].copy_(ent["gdp_conv"][gi], non_blocking=True)
            for di in range(self.num_dsa):
                self.dsa_kv_cache[di].index_copy_(0, dst_pags, ent["dsa_kv"][di].to(self.device, non_blocking=True))
                self.dsa_idx_cache[di].index_copy_(0, dst_pags, ent["dsa_idx"][di].to(self.device, non_blocking=True))
            h_last_dev: torch.Tensor | None = None
            if usar_mtp and self._mtp is not None:
                self.mtp_k_cache.index_copy_(0, dst_pags, ent["mtp_k"].to(self.device, non_blocking=True))
                self.mtp_v_cache.index_copy_(0, dst_pags, ent["mtp_v"].to(self.device, non_blocking=True))
                self.mtp_idx_cache.index_copy_(0, dst_pags, ent["mtp_idx"].to(self.device, non_blocking=True))
                if ent.get("h_last") is not None:
                    h_last_dev = ent["h_last"].to(self.device, non_blocking=True)
            self._metricas_radix["hits"] += 1
            self._metricas_radix["tokens_reusados"] += toks_hit
            self._metricas_radix["tokens_reaproveitados_total"] = (
                int(self._metricas_radix.get("tokens_reaproveitados_total", 0)) + toks_hit
            )
            self._metricas_radix["acertos_prefixo"] = int(self._metricas_radix.get("acertos_prefixo", 0)) + 1
            return toks_hit, h_last_dev
        self._metricas_radix["misses"] += 1
        return 0, None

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
    ) -> None:
        """Grava checkpoint exato de um prefixo alinhado a página (`64` tokens) no cache Radix em RAM CPU.

        @param ids_prefixo Lista de IDs do prefixo (comprimento múltiplo exato de `64`).
        @param vaga Vaga cujo estado GDP será salvo.
        @param paginas Lista de páginas físicas da sequência.
        @param tem_mtp Indica se o cache KV do MTP foi populado até `len(ids_prefixo) - 2` (A28).
        @param h_last Tensor `[1, 5632]` BF16 da posição `len(ids_prefixo) - 1` para recomputar MTP no restore (A28).
        @param snap_gdp_override Tupla opcional `(snap_S, snap_conv)` capturada intra-chunk no offset exato do
                                 checkpoint (evita passada extra das 52 camadas no fim do prompt).
        @param pos_prefill_puro_max Maior fronteira canônica alcançada sem desvio antes deste checkpoint (`>= 0`).
                                    Garante deduplicação global cross-slot em Tier-2 para todos os blocos puros
                                    `[0..pos_dedup_puro)` (inclusive no checkpoint final e em turnos seguintes) sem
                                    nunca deduplicar blocos produzidos por chunks preemptivos ou cortes curtos (`A3/A13`).
        @return None
        @llmdoc Respeita tanto `self._radix_max_entradas` quanto `self._radix_max_bytes` (`M5_RADIX_MAX_BYTES`);
                recusa armazenar uma entrada individual que exceda o orçamento total de bytes (A20) e habilita
                deduplicação global cross-slot em `salvar_slot_assincrono` exatamente até `pos_prefill_puro_max`.
        """
        nb = len(ids_prefixo) // self.tam_pagina
        if nb <= 0 or len(ids_prefixo) != nb * self.tam_pagina:
            return
        tem_mtp_ef = bool(tem_mtp and self._mtp is not None and h_last is not None)

        cache_t2 = getattr(self, "_cache_tier2", None)
        if cache_t2 is not None:
            if cache_t2.tocar_se_existe(ids_prefixo, exigir_h_alvo=tem_mtp_ef):
                return
            if tem_mtp_ef:
                # A28: zera o slot `len(ids_prefixo) - 1` antes do D2H para não vazar token fora da chave.
                pag_ult = paginas[nb - 1]
                self.mtp_k_cache[pag_ult, self.tam_pagina - 1].zero_()
                self.mtp_v_cache[pag_ult, self.tam_pagina - 1].zero_()
                self.mtp_idx_cache[pag_ult, self.tam_pagina - 1].zero_()
            kv_map: dict[str, torch.Tensor] = {}
            for di in range(self.num_dsa):
                kv_map[f"dsa_kv_{di}"] = self.dsa_kv_cache[di]
                kv_map[f"dsa_idx_{di}"] = self.dsa_idx_cache[di]
            if tem_mtp_ef:
                kv_map["draft::mtp_k"] = self.mtp_k_cache
                kv_map["draft::mtp_v"] = self.mtp_v_cache
                kv_map["draft::mtp_idx"] = self.mtp_idx_cache
            est_map: dict[str, torch.Tensor] = {}
            if snap_gdp_override is not None:
                snap_S_ov, snap_conv_ov = snap_gdp_override
                for gi in range(self.num_gdp):
                    est_map[f"gdp_S_{gi}"] = snap_S_ov[gi]
                    est_map[f"gdp_conv_{gi}"] = snap_conv_ov[gi]
            else:
                for gi in range(self.num_gdp):
                    est_map[f"gdp_S_{gi}"] = self.gdp_S[gi][vaga]
                    est_map[f"gdp_conv_{gi}"] = self.gdp_conv[gi][vaga]
            chunk_max_canon = getattr(self, "_prefill_chunk_max", PREFILL_CHUNK_MAX_PADRAO_M5)
            pos_dedup_puro = min(len(ids_prefixo), max(0, int(pos_prefill_puro_max)))
            if pos_dedup_puro > 0 and not _eh_fronteira_canonica_radix(pos_dedup_puro, chunk_max_canon):
                pos_dedup_puro = 0
            ent_t2 = cache_t2.salvar_slot_assincrono(
                tokens=ids_prefixo,
                kv_paginas=kv_map,
                estados_gdn_ple=est_map,
                h_alvo_ultimo=h_last if tem_mtp_ef else None,
                num_accepted_prev=1 if tem_mtp_ef else 0,
                paginas_usadas=paginas[:nb],
                pos_prefill_puro=pos_dedup_puro,
                tag_caminho_dedup=f"m5_c{chunk_max_canon}_ck{PASSO_CHECKPOINT_RADIX_M5}_p{self.tam_pagina}",
                registrar_evento_estados=True,
            )
            if ent_t2 is not None:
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
                ev_est = getattr(ent_t2, "evento_estados_copia", None) or getattr(ent_t2, "evento_copia", None)
                if ev_est is not None:
                    torch.cuda.current_stream().wait_event(ev_est)
                ev_kv = getattr(ent_t2, "evento_copia", None)
                if ev_kv is not None:
                    self._ev_kv_tier2_por_vaga[vaga] = ev_kv
                    if tem_mtp_ef:
                        # A28: ordena na GPU a cópia D2H do slot `fim-1` zerado antes de o prefill seguinte
                        # sobrescrever `mtp_k_cache[pag_ult, 63]` com `ids_in[fim]` em checkpoints intermediários.
                        torch.cuda.current_stream().wait_event(ev_kv)
            return

        hashes = self._hashes_blocos_radix(ids_prefixo, self.tam_pagina, nb)
        chave = (nb, hashes[-1])

        existente = self._radix_prefixos.get(chave)
        if existente is not None:
            if tem_mtp_ef and not existente.get("tem_mtp", False):
                pass
            else:
                return

        # Estima o custo exato em bytes ANTES de copiar da GPU ou evictar entradas válidas (A20)
        gdp_S_src = snap_gdp_override[0] if snap_gdp_override is not None else [self.gdp_S[gi][vaga] for gi in range(self.num_gdp)]
        gdp_conv_src = snap_gdp_override[1] if snap_gdp_override is not None else [self.gdp_conv[gi][vaga] for gi in range(self.num_gdp)]
        bytes_gdp = sum(
            int(gdp_S_src[gi].numel() * gdp_S_src[gi].element_size())
            + int(gdp_conv_src[gi].numel() * gdp_conv_src[gi].element_size())
            for gi in range(self.num_gdp)
        )
        bytes_dsa = sum(
            nb * self.tam_pagina * (int(self.dsa_kv_cache[di].shape[-1]) * int(self.dsa_kv_cache[di].element_size())
                                    + int(self.dsa_idx_cache[di].shape[-1]) * int(self.dsa_idx_cache[di].element_size()))
            for di in range(self.num_dsa)
        )
        bytes_mtp = 0
        if tem_mtp_ef:
            bytes_mtp = (
                nb * self.tam_pagina * (
                    int(self.mtp_k_cache.shape[-1]) * int(self.mtp_k_cache.element_size())
                    + int(self.mtp_v_cache.shape[-1]) * int(self.mtp_v_cache.element_size())
                    + int(self.mtp_idx_cache.shape[-1]) * int(self.mtp_idx_cache.element_size())
                )
                + int(h_last.numel() * h_last.element_size())
            )
        bytes_toks = len(ids_prefixo) * 8
        est_bytes = bytes_gdp + bytes_dsa + bytes_mtp + bytes_toks
        if self._radix_max_bytes <= 0 or est_bytes > self._radix_max_bytes:
            return

        if existente is not None:
            self._radix_bytes_atuais = max(0, self._radix_bytes_atuais - int(existente.get("nbytes", 0)))
            del self._radix_prefixos[chave]

        while self._radix_prefixos and (
            len(self._radix_prefixos) >= self._radix_max_entradas
            or self._radix_bytes_atuais + est_bytes > self._radix_max_bytes
        ):
            antiga = next(iter(self._radix_prefixos))
            ent_ant = self._radix_prefixos.pop(antiga)
            self._radix_bytes_atuais = max(0, self._radix_bytes_atuais - int(ent_ant.get("nbytes", 0)))

        src_pags = torch.tensor(paginas[:nb], dtype=torch.long, device=self.device)
        ent: dict[str, Any] = {
            "tokens": array.array("q", ids_prefixo),
            "tem_mtp": tem_mtp_ef,
            "gdp_S": [gdp_S_src[gi].detach().cpu() for gi in range(self.num_gdp)],
            "gdp_conv": [gdp_conv_src[gi].detach().cpu() for gi in range(self.num_gdp)],
            "dsa_kv": [self.dsa_kv_cache[di].index_select(0, src_pags).detach().cpu() for di in range(self.num_dsa)],
            "dsa_idx": [self.dsa_idx_cache[di].index_select(0, src_pags).detach().cpu() for di in range(self.num_dsa)],
        }
        if tem_mtp_ef:
            # A28: zera explicitamente o slot `pos_ck_alvo - 1` (último slot da última página) para que
            # nenhum dado do snapshot dependa de `ids_entrada[pos_ck_alvo]` (fora da chave).
            mtp_k_cpu = self.mtp_k_cache.index_select(0, src_pags).detach().cpu()
            mtp_v_cpu = self.mtp_v_cache.index_select(0, src_pags).detach().cpu()
            mtp_idx_cpu = self.mtp_idx_cache.index_select(0, src_pags).detach().cpu()
            mtp_k_cpu[-1, -1].zero_()
            mtp_v_cpu[-1, -1].zero_()
            mtp_idx_cpu[-1, -1].zero_()
            ent["mtp_k"] = mtp_k_cpu
            ent["mtp_v"] = mtp_v_cpu
            ent["mtp_idx"] = mtp_idx_cpu
            ent["h_last"] = h_last.detach().cpu()
        nbytes = self._calcular_bytes_entrada_radix(ent)
        if nbytes > self._radix_max_bytes:
            return
        ent["nbytes"] = nbytes
        self._radix_prefixos[chave] = ent
        self._radix_bytes_atuais += nbytes

    def _gerar_ids_iter(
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
    ) -> Iterator[dict[str, Any]]:
        """Gerador incremental que executa prefill (com Radix Prefix Cache) + decode (MTP3 GPU-chain / Lookup T=8 / Leviathan δ=0).

        @param ids_entrada Lista de IDs de entrada.
        @param max_tokens Máximo de tokens de saída (limitado automaticamente a `contexto_maximo - len(ids_entrada)`).
        @param temperatura Temperatura (`0.0` = CABECA-PODA INT8 0-ULP ou argmax; `>0` = Leviathan δ=0).
        @param top_p Nucleus sampling.
        @param top_k Top-K sampling.
        @param min_p Limiar relativo ao pico (`0.0` desativa; oficial Mistral 5 = `0.005`); sob `temperatura > 0`
                     com `min_p == 0.0` (e `top_p > 0.0`), usa o fallback exato CPU/FP32 em vez de CABECA-PODA2 GPU.
        @param presence_penalty Penalidade de presença.
        @param parar_em_eos Encerra ao gerar `</s>`.
        @param modo_spec `"auto"`, `"mtp3"`, `"lookup"` ou `"none"`.
        @param mtp_profundidade Profundidade MTP (`1..3`).
        @param usar_radix Habilita reutilização de prefixo Radix alinhado a 64 tokens.
        @return Iterador emitindo `{"tipo": "tokens", "ids": [...], ...}` a cada passo e `{"tipo": "resumo", ...}` no fim.
        @llmdoc Nunca segura `self._lock` através de `yield` (A15/A48): adquire uma vaga livre sob trava curta,
                executa cada passo de GPU sob `self._lock`, solta antes de cada `yield` e libera vaga/páginas no `finally`.
                Salva checkpoints intermediários Radix/Tier-2 em `4096` e `8192` nos primeiros 8k tokens e depois em
                múltiplos de `max(4096, chunk_lim)` para manter `BM=128` em prefills longos (além do checkpoint final A28).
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

        n_tot_max = n_in + max_tokens_ef
        usar_mtp = (
            modo_spec in ("auto", "mtp3", "mtp5", "mtp7", "mtp_auto")
            and (self._mtp is not None)
            and (mtp_profundidade >= 1)
        )
        usar_lookup = (modo_spec in ("auto", "lookup"))
        if modo_spec == "mtp3":
            prof_mtp = 3
            prof_mtp_max = 3
            mtp_adaptativo = False
        elif modo_spec == "mtp5":
            prof_mtp = 5
            prof_mtp_max = 5
            mtp_adaptativo = False
        elif modo_spec == "mtp7":
            prof_mtp = 7
            prof_mtp_max = 7
            mtp_adaptativo = False
        elif modo_spec == "mtp_auto":
            prof_mtp = 3
            prof_mtp_max = getattr(self, "_mtp_prof_max", 7)
            mtp_adaptativo = prof_mtp_max > 3
        else:
            prof_mtp = max(1, min(7, int(mtp_profundidade)))
            prof_mtp_max = max(prof_mtp, getattr(self, "_mtp_prof_max", 3))
            mtp_adaptativo = bool(getattr(self, "_mtp_adaptativo", False)) and (prof_mtp_max > 3)
        prof_mtp_atual = prof_mtp
        al_janela_mtp: deque[int] = deque(maxlen=8)
        greedy_poda = (temperatura <= 0.0 and presence_penalty == 0.0 and self.usar_poda2)
        elegivel_gpu_estoc = (not greedy_poda) and self._elegivel_poda2_gpu_params(
            temperatura=temperatura,
            top_p=top_p,
            min_p=min_p,
            presence_penalty=presence_penalty,
            greedy_poda=greedy_poda,
        )

        vaga = self._adquirir_vaga()
        paginas: list[int] = []
        pausou_ext = False
        try:
            pausou_ext = self._entrar_secao_externa_exclusiva()
            t0 = time.perf_counter()
            n_pags = (n_tot_max + self.tam_pagina - 1) // self.tam_pagina
            with self._lock:
                paginas = self._alocar_paginas_seq(n_pags)
                self._zerar_estados_vaga(vaga)
                bt_req_gpu = torch.tensor(paginas, dtype=torch.int32, device=self.device)
                self._ultima_vaga_bt0 = -1
                self._sincronizar_bt0_vaga(vaga, bt_req_gpu)
                self._buf_tok_to_req[: self._m_max_scratch].zero_()

                # 1) Consulta Radix Prefix Cache exato em múltiplos de 64 tokens (A19/A28)
                if usar_radix:
                    pos_radix, h_last_radix = self._buscar_prefixo_radix(ids_entrada, vaga, paginas, usar_mtp)
                else:
                    pos_radix, h_last_radix = 0, None
                if usar_mtp and pos_radix > 0 and h_last_radix is not None:
                    # A28: recomputa a posição `pos_radix - 1` do KV MTP usando o token real `ids_entrada[pos_radix]`
                    self._prefill_mtp_chunk([ids_entrada[pos_radix]], h_last_radix, paginas, pos_radix - 1)
                self._definir_pos_vaga(vaga, pos_radix)

            chunk_lim = getattr(self, "_prefill_chunk_max", PREFILL_CHUNK_MAX_PADRAO_M5)
            pos_puro_radix = (
                0
                if pos_radix == 0
                else min(pos_radix, max(0, int(getattr(self, "_ultimo_hit_radix_pos_puro", 0))))
            )
            canonico_radix = (
                pos_radix == 0
                or (
                    pos_puro_radix == pos_radix
                    and _eh_fronteira_canonica_radix(pos_radix, chunk_lim)
                )
            )
            pos_ck_alvo = ((n_in - 1) // self.tam_pagina) * self.tam_pagina if (usar_radix and n_in >= self.tam_pagina + 1) else 0
            usar_ck_interm = bool(usar_radix and getattr(self, "_cache_tier2", None) is not None)
            pos = pos_radix
            yield {
                "tipo": "fase",
                "fase": "lendo",
                "progresso": float(pos) / max(1, n_in),
                "consumidos": int(pos),
                "base": int(pos_radix),
                "tokens_reaproveitados": int(pos_radix),
            }
            h_last: torch.Tensor | None = None
            while pos < n_in:
                fim = min(pos + chunk_lim, n_in)
                prox_ck = _proximo_alvo_checkpoint_radix(pos, chunk_lim) if usar_ck_interm else 0
                if usar_ck_interm and pos < prox_ck < fim and prox_ck < n_in:
                    fim = prox_ck
                ck_intra_chunk = bool(
                    usar_radix
                    and fim == n_in
                    and pos < pos_ck_alvo < fim
                    and pos_ck_alvo > pos_radix
                )
                if (not ck_intra_chunk) and pos_ck_alvo > pos and pos_ck_alvo < fim:
                    fim = pos_ck_alvo
                eh_checkpoint = bool(
                    (not ck_intra_chunk)
                    and usar_radix
                    and fim > pos_radix
                    and fim < n_in
                    and (fim == pos_ck_alvo or (usar_ck_interm and fim == prox_ck))
                )
                esperado_fim_canon = _proximo_fim_canonico_radix(pos, chunk_lim, usar_ck_interm)
                if canonico_radix and (not ck_intra_chunk) and fim == esperado_fim_canon:
                    pos_puro_radix = fim
                else:
                    canonico_radix = False
                with self._lock:
                    self._sincronizar_bt0_vaga(vaga, bt_req_gpu)
                    if ck_intra_chunk:
                        cut_ck = pos_ck_alvo - pos
                        h_chunk = self._prefill_chunk_vaga(
                            vaga, ids_entrada[pos:fim], paginas, pos,
                            snap_gdp_em_offset=cut_ck,
                        )
                        snap_gdp = getattr(self, "_ultimo_snap_gdp_vaga", {}).pop(vaga, None)
                        if usar_mtp:
                            # A28: popula MTP até `pos_ck_alvo - 2` -> salva checkpoint com slot `pos_ck_alvo - 1`
                            # zerado -> popula cauda `pos_ck_alvo - 1 .. n_in - 2` sem 2ª passada das 52 camadas!
                            if cut_ck > 1:
                                self._prefill_mtp_chunk(ids_entrada[pos + 1 : pos_ck_alvo], h_chunk[: cut_ck - 1], paginas, pos)
                            self._salvar_prefixo_radix(
                                ids_entrada[:pos_ck_alvo],
                                vaga,
                                paginas,
                                tem_mtp=True,
                                h_last=h_chunk[cut_ck - 1 : cut_ck].contiguous(),
                                snap_gdp_override=snap_gdp,
                                pos_prefill_puro_max=pos_puro_radix,
                            )
                            if fim - pos_ck_alvo > 0:
                                self._prefill_mtp_chunk(
                                    ids_entrada[pos_ck_alvo:fim],
                                    h_chunk[cut_ck - 1 : -1],
                                    paginas,
                                    pos_ck_alvo - 1,
                                )
                        else:
                            self._salvar_prefixo_radix(
                                ids_entrada[:pos_ck_alvo],
                                vaga,
                                paginas,
                                tem_mtp=False,
                                snap_gdp_override=snap_gdp,
                                pos_prefill_puro_max=pos_puro_radix,
                            )
                    else:
                        h_chunk = self._prefill_chunk_vaga(vaga, ids_entrada[pos:fim], paginas, pos)
                        if usar_mtp:
                            if eh_checkpoint:
                                # A28: popula MTP somente até `fim - 2` antes do snapshot Radix/Tier-2,
                                # e em seguida preenche `fim - 1` para o pedido atual.
                                if fim - pos > 1:
                                    self._prefill_mtp_chunk(ids_entrada[pos + 1 : fim], h_chunk[:-1], paginas, pos)
                                self._salvar_prefixo_radix(
                                    ids_entrada[:fim],
                                    vaga,
                                    paginas,
                                    tem_mtp=True,
                                    h_last=h_chunk[-1:].contiguous(),
                                    pos_prefill_puro_max=pos_puro_radix,
                                )
                                self._prefill_mtp_chunk([ids_entrada[fim]], h_chunk[-1:], paginas, fim - 1)
                            else:
                                if fim < n_in:
                                    self._prefill_mtp_chunk(ids_entrada[pos + 1 : fim + 1], h_chunk, paginas, pos)
                                elif fim - pos > 1:
                                    self._prefill_mtp_chunk(ids_entrada[pos + 1 : fim], h_chunk[:-1], paginas, pos)
                        elif eh_checkpoint:
                            self._salvar_prefixo_radix(
                                ids_entrada[:fim],
                                vaga,
                                paginas,
                                tem_mtp=False,
                                pos_prefill_puro_max=pos_puro_radix,
                            )
                    h_last = h_chunk[-1:].contiguous()
                    self._definir_pos_vaga(vaga, fim)
                pos = fim
                if pos < n_in:
                    yield {
                        "tipo": "fase",
                        "fase": "lendo",
                        "progresso": min(0.999, float(pos) / max(1, n_in)),
                        "consumidos": int(pos),
                        "base": int(pos_radix),
                        "tokens_reaproveitados": int(pos_radix),
                    }
            assert h_last is not None

            vistos: set[int] = set()
            with self._lock:
                self._sincronizar_bt0_vaga(vaga, bt_req_gpu)
                tok0 = self._amostrar_de_hidden(
                    h_last, temperatura=temperatura, top_p=top_p, top_k=top_k,
                    presence_penalty=presence_penalty, vistos=vistos, min_p=min_p,
                )
                torch.cuda.synchronize()
                t_ttft = time.perf_counter() - t0
                h_acc_mtp: torch.Tensor = h_last.clone()

                # Pré-captura dos grafos relevantes antes do cronômetro estacionário
                cap_ini = self._bucket_ctx_grafo(n_in + 1) if self.usar_hip_graph else 0
                if cap_ini > 0:
                    if not usar_mtp and not usar_lookup:
                        self._obter_ou_capturar_grafo_decode(
                            1, greedy_poda, ctx_cap=cap_ini, modo_poda2_amostra=elegivel_gpu_estoc,
                        )
                    else:
                        if usar_mtp:
                            T_m = prof_mtp_atual + 1
                            self._obter_ou_capturar_grafo_decode(
                                1, greedy_poda, ctx_cap=cap_ini, T=T_m,
                                modo_spec_gdp=True, commit_greedy_spec=greedy_poda,
                                modo_poda2_amostra=elegivel_gpu_estoc,
                            )
                            if (greedy_poda or elegivel_gpu_estoc) and prof_mtp_atual in MTP_PROF_PERMITIDAS_M5:
                                for k_pre in range(1, T_m + 1):
                                    self._obter_ou_capturar_grafo_mtp3_chain(k_pre, ctx_cap=cap_ini, prof=prof_mtp_atual)
                            else:
                                self._obter_ou_capturar_grafo_mtp(1, greedy_poda, ctx_cap=cap_ini)
                        if usar_lookup:
                            self._obter_ou_capturar_grafo_decode(
                                1, greedy_poda, ctx_cap=cap_ini, T=8,
                                modo_spec_gdp=True, commit_greedy_spec=greedy_poda,
                                modo_poda2_amostra=elegivel_gpu_estoc,
                            )

            gerados = [tok0]
            vistos.add(tok0)
            t_ttft_ms = t_ttft * 1000.0
            # Yield fora de `self._lock` (A15/A48)
            yield {
                "tipo": "tokens",
                "ids": [tok0],
                "tokens_reaproveitados": pos_radix,
                "ttft_ms": t_ttft_ms,
                "tokens_saida": 1,
                "decode_tok_s": 1.0 / max(1e-6, t_ttft),
                "mtp_tokens_por_passo": 1.0,
            }
            indice_lookup = _IndiceSufixoM5(ids_entrada + [tok0]) if usar_lookup else None
            toks_acc_mtp: list[int] = [tok0]
            pos_mtp_ini = n_in - 1

            t_dec0 = time.perf_counter()
            pos_cur = n_in
            passos_decode = 0
            passos_mtp = 0
            passos_lookup = 0
            toks_aceitos_total = 0
            drafts_propostos_total = 0
            lookup_falhas_consec = 0
            lookup_cooldown = 0
            cap_paginas_tok = len(paginas) * self.tam_pagina

            while len(gerados) < max_tokens_ef:
                if parar_em_eos and gerados[-1] == self.tokenizador.eos_token_id:
                    break
                restante = max_tokens_ef - len(gerados)
                # A16: garante que nenhum passo especulativo escreva além de `contexto_maximo` nem das páginas alocadas
                lim_passo = min(restante, self.contexto_maximo - pos_cur, cap_paginas_tok - pos_cur)
                if lim_passo <= 0:
                    break

                drafts: list[int] = []
                q_probs_draft: list[torch.Tensor] | None = None
                origem_spec = "none"
                usou_chain_gpu = False

                if usar_lookup and lookup_cooldown == 0 and lim_passo >= 4 and indice_lookup is not None:
                    cand_lk = indice_lookup.propor(k_max=min(7, lim_passo - 1), min_match=3)
                    if len(cand_lk) >= 3:
                        drafts = cand_lk
                        origem_spec = "lookup"

                emitidos: list[int] = []
                n_acc = 0

                with self._lock:
                    self._sincronizar_bt0_vaga(vaga, bt_req_gpu)

                    if not drafts and usar_mtp and lim_passo >= 2:
                        if prof_mtp_atual in MTP_PROF_PERMITIDAS_M5 and lim_passo >= prof_mtp_atual + 1:
                            prof_eff = prof_mtp_atual
                        elif prof_mtp_atual >= 3 and lim_passo >= 4:
                            prof_eff = 3
                        else:
                            prof_eff = min(prof_mtp_atual, lim_passo - 1)
                        T_chain = prof_eff + 1
                        cap_chain = self._bucket_ctx_grafo(pos_cur + T_chain) if self.usar_hip_graph else 0
                        if (
                            (greedy_poda or elegivel_gpu_estoc)
                            and prof_eff in MTP_PROF_PERMITIDAS_M5
                            and lim_passo >= T_chain
                            and cap_chain > 0
                            and 1 <= len(toks_acc_mtp) <= 8
                        ):
                            # Caminho ULTRA-RÁPIDO: 1 HIP Graph encadeia d1..d_{prof} em GPU + 1 HIP Graph verifica T=prof+1 (ZERO sync intermediário!)
                            k_m = len(toks_acc_mtp)
                            for i in range(k_m):
                                pm = pos_mtp_ini + i
                                self._buf_meta_tok_host[i] = toks_acc_mtp[i]
                                self._buf_meta_kv_host[i] = paginas[pm // self.tam_pagina] * self.tam_pagina + (pm % self.tam_pagina)
                                self._buf_meta_sl_host[i] = pm + 1
                            self._buf_meta_tok_host[8] = gerados[-1]
                            for ti in range(T_chain):
                                pt = pos_cur + ti
                                self._buf_meta_kv_host[16 + ti] = paginas[pt // self.tam_pagina] * self.tam_pagina + (pt % self.tam_pagina)
                                self._buf_meta_sl_host[16 + ti] = pt + 1

                            self._buf_mtp_tok_in[:k_m].copy_(self._buf_meta_tok_host[:k_m], non_blocking=True)
                            self._buf_kv_slot_map[:k_m].copy_(self._buf_meta_kv_host[:k_m], non_blocking=True)
                            self._buf_seq_lens[:k_m].copy_(self._buf_meta_sl_host[:k_m], non_blocking=True)
                            self._buf_mtp_h_in[:k_m].copy_(h_acc_mtp)
                            self._buf_tok_in[:1].copy_(self._buf_meta_tok_host[8:9], non_blocking=True)
                            self._buf_tok_to_req[: max(k_m, T_chain)].zero_()

                            self._obter_ou_capturar_grafo_mtp3_chain(k_m, ctx_cap=cap_chain, prof=prof_eff).replay()

                            self._buf_kv_slot_map[:T_chain].copy_(self._buf_meta_kv_host[16 : 16 + T_chain], non_blocking=True)
                            self._buf_seq_lens[:T_chain].copy_(self._buf_meta_sl_host[16 : 16 + T_chain], non_blocking=True)
                            if elegivel_gpu_estoc:
                                self._preencher_params_unico_gpu_m5(
                                    temperatura=temperatura, top_p=top_p, top_k=top_k, min_p=min_p,
                                )

                            self._obter_ou_capturar_grafo_decode(
                                1, greedy_poda, ctx_cap=cap_chain, T=T_chain,
                                modo_spec_gdp=True, commit_greedy_spec=greedy_poda,
                                modo_poda2_amostra=elegivel_gpu_estoc,
                            ).replay()

                            self._buf_poda_host[:, :T_chain].copy_(self._buf_poda_tok_err[:, :T_chain], non_blocking=True)
                            self._buf_mtp_chain_err_host.copy_(self._buf_mtp_chain_err, non_blocking=True)
                            self._buf_spec_host[0, :1].copy_(self._buf_spec_n_aceitos[:1], non_blocking=True)
                            self._buf_spec_host[0, 1 : 1 + T_chain].copy_(self._buf_spec_emit[:T_chain], non_blocking=True)
                            torch.cuda.current_stream().synchronize()

                            err_chain = int(self._buf_mtp_chain_err_host[0])
                            if err_chain not in (0, 2):
                                raise RuntimeError(f"CABECA-PODA D-R32-1 fault in MTP{prof_eff} chain: err={err_chain}")

                            errs = [int(self._buf_poda_host[1, i]) for i in range(T_chain)]
                            usou_chain_gpu = True
                            origem_spec = f"mtp{prof_eff}"
                            if any(e != 0 for e in errs):
                                if any(e not in (0, 2) for e in errs):
                                    raise RuntimeError(f"CABECA-PODA D-R32-1 fault in spec block: {errs}")
                                bloco_gpu = [int(x) for x in self._buf_tok_in[:T_chain].tolist()]
                                if elegivel_gpu_estoc:
                                    logits_blk = F.linear(self._buf_h_final[:T_chain], self.output_weight).float()
                                    if not torch.isfinite(logits_blk).all():
                                        raise RuntimeError("D-R32-1 numerical fault: non-finite logits in MTP chain spec block")
                                    emitidos = self._verificar_bloco_estocastico_delta0_params(
                                        logits_blk, bloco_gpu,
                                        temperatura=temperatura, top_p=top_p, top_k=top_k, min_p=min_p,
                                        presence_penalty=presence_penalty, vistos=vistos,
                                        parar_em_eos=parar_em_eos, lim_passo=lim_passo,
                                    )
                                    n_acc = len(emitidos)
                                else:
                                    tg_fix = [int(self._buf_poda_host[0, i]) for i in range(T_chain)]
                                    for i, e in enumerate(errs):
                                        if e == 2:
                                            tg_fix[i] = self._amostrar_de_hidden(
                                                self._buf_h_final[i : i + 1], temperatura=0.0, top_p=1.0, top_k=0,
                                                presence_penalty=0.0, vistos=None,
                                            )
                                    emitidos = []
                                    for i in range(T_chain):
                                        emitidos.append(tg_fix[i])
                                        if i + 1 < T_chain and tg_fix[i] != bloco_gpu[i + 1]:
                                            break
                                    n_acc = min(len(emitidos), lim_passo)
                                    emitidos = emitidos[:n_acc]
                                self._buf_spec_n_aceitos[0] = n_acc
                                self._commit_gdp_spec_all(1, T_chain)
                            else:
                                n_acc_gpu = int(self._buf_spec_host[0, 0])
                                n_acc = min(n_acc_gpu, T_chain, lim_passo)
                                emitidos = [int(self._buf_spec_host[0, 1 + i]) for i in range(n_acc)]
                                if n_acc < n_acc_gpu:
                                    self._buf_spec_n_aceitos[0] = n_acc
                                    self._commit_gdp_spec_all(1, T_chain)
                        else:
                            drafts, q_probs_draft = self._mtp_gerar_drafts_b1(
                                toks_acc_mtp, h_acc_mtp, pos_mtp_ini, paginas,
                                profundidade=prof_eff, greedy_poda=greedy_poda,
                                temperatura=temperatura, top_p=top_p, top_k=top_k,
                                presence_penalty=presence_penalty, vistos=vistos, min_p=min_p,
                            )
                            origem_spec = f"mtp{prof_eff}"

                    if not usou_chain_gpu and not drafts:
                        # Passo T=1 padrão (HIP Graph B=1)
                        pag_fis = paginas[pos_cur // self.tam_pagina]
                        off_pag = pos_cur % self.tam_pagina
                        self._buf_meta_tok_host[0] = gerados[-1]
                        self._buf_meta_kv_host[0] = pag_fis * self.tam_pagina + off_pag
                        self._buf_meta_sl_host[0] = pos_cur + 1
                        self._buf_tok_in[:1].copy_(self._buf_meta_tok_host[:1], non_blocking=True)
                        self._buf_kv_slot_map[:1].copy_(self._buf_meta_kv_host[:1], non_blocking=True)
                        self._buf_seq_lens[:1].copy_(self._buf_meta_sl_host[:1], non_blocking=True)
                        self._buf_tok_to_req[:1].zero_()
                        if elegivel_gpu_estoc:
                            self._preencher_params_unico_gpu_m5(
                                temperatura=temperatura, top_p=top_p, top_k=top_k, min_p=min_p,
                            )

                        cap_cur = self._bucket_ctx_grafo(pos_cur + 1) if self.usar_hip_graph else 0
                        if cap_cur > 0:
                            self._obter_ou_capturar_grafo_decode(
                                1, greedy_poda, ctx_cap=cap_cur, modo_poda2_amostra=elegivel_gpu_estoc,
                            ).replay()
                        else:
                            self._passo_decode_em_buffers(
                                1, greedy_poda, max_seq_len=pos_cur + 1, modo_poda2_amostra=elegivel_gpu_estoc,
                            )

                        if greedy_poda or elegivel_gpu_estoc:
                            self._buf_poda_host[:, :1].copy_(self._buf_poda_tok_err[:, :1])
                            nxt = int(self._buf_poda_host[0, 0])
                            err = int(self._buf_poda_host[1, 0])
                            if err == 2:
                                nxt = self._amostrar_de_hidden(
                                    self._buf_h_final[:1],
                                    temperatura=temperatura if elegivel_gpu_estoc else 0.0,
                                    top_p=top_p if elegivel_gpu_estoc else 1.0,
                                    top_k=top_k if elegivel_gpu_estoc else 0,
                                    min_p=min_p if elegivel_gpu_estoc else 0.0,
                                    presence_penalty=presence_penalty if elegivel_gpu_estoc else 0.0,
                                    vistos=vistos if elegivel_gpu_estoc else None,
                                )
                            elif err != 0:
                                raise RuntimeError(f"CABECA-PODA D-R32-1 fault (err={err})")
                        else:
                            nxt = self._amostrar_de_hidden(
                                self._buf_h_final[:1], temperatura=temperatura, top_p=top_p, top_k=top_k,
                                presence_penalty=presence_penalty, vistos=vistos, min_p=min_p,
                            )

                        emitidos = [nxt]
                        n_acc = 1
                        if usar_mtp:
                            toks_acc_mtp = [nxt]
                            h_acc_mtp = self._buf_h_final[:1].clone()
                            pos_mtp_ini = pos_cur
                    elif not usou_chain_gpu:
                        bloco_in = [gerados[-1], *drafts]
                        T_blk = len(bloco_in)
                        T_exec = (
                            8
                            if (origem_spec == "lookup" and T_blk < 8 and pos_cur + 8 <= min(self.contexto_maximo, cap_paginas_tok))
                            else T_blk
                        )
                        while len(bloco_in) < T_exec:
                            bloco_in.append(bloco_in[-1])

                        for ti in range(T_exec):
                            p = pos_cur + ti
                            self._buf_meta_tok_host[ti] = bloco_in[ti]
                            self._buf_meta_kv_host[ti] = paginas[p // self.tam_pagina] * self.tam_pagina + (p % self.tam_pagina)
                            self._buf_meta_sl_host[ti] = p + 1
                        self._buf_tok_in[:T_exec].copy_(self._buf_meta_tok_host[:T_exec], non_blocking=True)
                        self._buf_kv_slot_map[:T_exec].copy_(self._buf_meta_kv_host[:T_exec], non_blocking=True)
                        self._buf_seq_lens[:T_exec].copy_(self._buf_meta_sl_host[:T_exec], non_blocking=True)
                        self._buf_tok_to_req[:T_exec].zero_()

                        usar_poda_amostra_blk = elegivel_gpu_estoc and (q_probs_draft is None)
                        if usar_poda_amostra_blk:
                            self._preencher_params_unico_gpu_m5(
                                temperatura=temperatura, top_p=top_p, top_k=top_k, min_p=min_p,
                            )

                        cap_cur = self._bucket_ctx_grafo(pos_cur + T_exec) if self.usar_hip_graph else 0
                        if cap_cur > 0:
                            self._obter_ou_capturar_grafo_decode(
                                1, greedy_poda, ctx_cap=cap_cur, T=T_exec,
                                modo_spec_gdp=True, commit_greedy_spec=greedy_poda,
                                modo_poda2_amostra=usar_poda_amostra_blk,
                            ).replay()
                        else:
                            self._passo_decode_em_buffers(
                                1, greedy_poda, max_seq_len=pos_cur + T_exec, T=T_exec,
                                modo_spec_gdp=True, commit_greedy_spec=greedy_poda,
                                modo_poda2_amostra=usar_poda_amostra_blk,
                            )

                        if greedy_poda or usar_poda_amostra_blk:
                            self._buf_poda_host[:, :T_exec].copy_(self._buf_poda_tok_err[:, :T_exec], non_blocking=True)
                            self._buf_spec_host[0, :1].copy_(self._buf_spec_n_aceitos[:1], non_blocking=True)
                            self._buf_spec_host[0, 1 : 1 + T_exec].copy_(self._buf_spec_emit[:T_exec], non_blocking=True)
                            torch.cuda.current_stream().synchronize()
                            errs = [int(self._buf_poda_host[1, i]) for i in range(T_exec)]
                            if any(e != 0 for e in errs):
                                if any(e not in (0, 2) for e in errs):
                                    raise RuntimeError(f"CABECA-PODA D-R32-1 fault in spec block: {errs}")
                                if usar_poda_amostra_blk:
                                    logits_blk = F.linear(self._buf_h_final[:T_blk], self.output_weight).float()
                                    if not torch.isfinite(logits_blk).all():
                                        raise RuntimeError("D-R32-1 numerical fault: non-finite logits in spec block")
                                    emitidos = self._verificar_bloco_estocastico_delta0_params(
                                        logits_blk, bloco_in[:T_blk],
                                        temperatura=temperatura, top_p=top_p, top_k=top_k, min_p=min_p,
                                        presence_penalty=presence_penalty, vistos=vistos,
                                        parar_em_eos=parar_em_eos, lim_passo=lim_passo,
                                    )
                                    n_acc = len(emitidos)
                                else:
                                    tg_fix = [int(self._buf_poda_host[0, i]) for i in range(T_exec)]
                                    for i, e in enumerate(errs):
                                        if e == 2:
                                            tg_fix[i] = self._amostrar_de_hidden(
                                                self._buf_h_final[i : i + 1], temperatura=0.0, top_p=1.0, top_k=0,
                                                presence_penalty=0.0, vistos=None,
                                            )
                                    emitidos = []
                                    for i in range(T_blk):
                                        emitidos.append(tg_fix[i])
                                        if i + 1 < T_blk and tg_fix[i] != bloco_in[i + 1]:
                                            break
                                    n_acc = min(len(emitidos), lim_passo)
                                    emitidos = emitidos[:n_acc]
                                self._buf_spec_n_aceitos[0] = n_acc
                                self._commit_gdp_spec_all(1, T_exec)
                            else:
                                n_acc_gpu = int(self._buf_spec_host[0, 0])
                                n_acc = min(n_acc_gpu, T_blk, lim_passo)
                                emitidos = [int(self._buf_spec_host[0, 1 + i]) for i in range(n_acc)]
                                if n_acc < n_acc_gpu:
                                    self._buf_spec_n_aceitos[0] = n_acc
                                    self._commit_gdp_spec_all(1, T_exec)
                        else:
                            logits_blk = F.linear(self._buf_h_final[:T_blk], self.output_weight).float()
                            if not torch.isfinite(logits_blk).all():
                                raise RuntimeError("D-R32-1 numerical fault: non-finite logits in spec block")
                            emitidos = []
                            vistos_loc = set(vistos)
                            if temperatura <= 0.0:
                                # A12: verificação greedy determinística (ex.: presence_penalty != 0 ou usar_poda2=False)
                                for i in range(T_blk):
                                    l_i = logits_blk[i]
                                    if presence_penalty != 0.0 and vistos_loc:
                                        idx_v = torch.tensor(list(vistos_loc), dtype=torch.long, device=self.device)
                                        l_i = l_i.clone()
                                        l_i.index_add_(
                                            0, idx_v,
                                            torch.full((len(vistos_loc),), -float(presence_penalty), dtype=torch.float32, device=self.device),
                                        )
                                    tg_i = int(torch.argmax(l_i).item())
                                    emitidos.append(tg_i)
                                    vistos_loc.add(tg_i)
                                    if i + 1 < T_blk and tg_i != bloco_in[i + 1]:
                                        break
                            else:
                                aceitou_tudo = True
                                for i in range(T_blk - 1):
                                    l_i = logits_blk[i]
                                    if presence_penalty != 0.0 and vistos_loc:
                                        idx_v = torch.tensor(list(vistos_loc), dtype=torch.long, device=self.device)
                                        l_i = l_i.clone()
                                        l_i.index_add_(
                                            0, idx_v,
                                            torch.full((len(vistos_loc),), -float(presence_penalty), dtype=torch.float32, device=self.device),
                                        )
                                    p_i = self._probabilidades_de_logits(l_i, temperatura=temperatura, top_p=top_p, top_k=top_k, min_p=min_p)
                                    d_cand = bloco_in[i + 1]
                                    p_d = float(p_i[d_cand].item())
                                    if q_probs_draft is not None and i < len(q_probs_draft):
                                        q_i = q_probs_draft[i]
                                        q_d = float(q_i[d_cand].item())
                                        aceita_p = 1.0 if q_d <= 0.0 else min(1.0, p_d / q_d)
                                    else:
                                        q_i = None
                                        aceita_p = p_d
                                    u_rand = float(torch.rand((), device=self.device).item())
                                    if u_rand < aceita_p:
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
                                    if presence_penalty != 0.0 and vistos_loc:
                                        idx_v = torch.tensor(list(vistos_loc), dtype=torch.long, device=self.device)
                                        l_last = l_last.clone()
                                        l_last.index_add_(
                                            0, idx_v,
                                            torch.full((len(vistos_loc),), -float(presence_penalty), dtype=torch.float32, device=self.device),
                                        )
                                    p_last = self._probabilidades_de_logits(l_last, temperatura=temperatura, top_p=top_p, top_k=top_k, min_p=min_p)
                                    emitidos.append(int(torch.multinomial(p_last, 1).item()))

                            n_acc = min(len(emitidos), lim_passo)
                            emitidos = emitidos[:n_acc]
                            self._buf_spec_n_aceitos[0] = n_acc
                            self._commit_gdp_spec_all(1, T_exec)

                    if parar_em_eos and self.tokenizador.eos_token_id in emitidos:
                        idx_eos = emitidos.index(self.tokenizador.eos_token_id)
                        emitidos = emitidos[: idx_eos + 1]
                        n_acc = len(emitidos)

                    if usar_mtp and (usou_chain_gpu or drafts):
                        if origem_spec == "lookup":
                            if toks_acc_mtp:
                                self._prefill_mtp_chunk(toks_acc_mtp, h_acc_mtp, paginas, pos_mtp_ini)
                            if n_acc > 1:
                                self._prefill_mtp_chunk(emitidos[:-1], self._buf_h_final[: n_acc - 1], paginas, pos_cur)
                            toks_acc_mtp = [emitidos[-1]]
                            h_acc_mtp = self._buf_h_final[n_acc - 1 : n_acc].clone()
                            pos_mtp_ini = pos_cur + n_acc - 1
                        else:
                            toks_acc_mtp = list(emitidos)
                            h_acc_mtp = self._buf_h_final[:n_acc].clone()
                            pos_mtp_ini = pos_cur

                gerados.extend(emitidos)
                vistos.update(emitidos)
                if indice_lookup is not None:
                    indice_lookup.anexar(emitidos)
                pos_cur += n_acc
                self._definir_pos_vaga(vaga, pos_cur)
                passos_decode += 1
                toks_aceitos_total += n_acc
                if origem_spec.startswith("mtp"):
                    passos_mtp += 1
                    suf_mtp = origem_spec[3:]
                    n_prop_mtp = int(suf_mtp) if suf_mtp.isdigit() else 3
                    n_prop_eff = n_prop_mtp if usou_chain_gpu else len(drafts)
                    drafts_propostos_total += max(0, min(n_prop_eff, lim_passo - 1))
                    if mtp_adaptativo:
                        al_janela_mtp.append(n_acc)
                        prof_mtp_atual = _atualizar_prof_mtp_adaptativa(prof_mtp_atual, prof_mtp_max, al_janela_mtp)
                    if lookup_cooldown > 0:
                        lookup_cooldown -= 1
                elif origem_spec == "lookup":
                    passos_lookup += 1
                    drafts_propostos_total += max(0, min(len(drafts), lim_passo - 1))
                    if len(emitidos) <= 2:
                        lookup_falhas_consec += 1
                        lookup_cooldown = min(64, 4 << min(4, lookup_falhas_consec - 1))
                    elif len(emitidos) >= 4:
                        lookup_falhas_consec = 0
                        lookup_cooldown = 0
                elif lookup_cooldown > 0:
                    lookup_cooldown -= 1

                t_dec_parcial = max(1e-6, time.perf_counter() - t_dec0)
                taxa_aceit_parcial = (
                    round(max(0.0, min(1.0, (toks_aceitos_total - passos_decode) / drafts_propostos_total)), 4)
                    if drafts_propostos_total > 0
                    else 0.0
                )
                # Yield fora de `self._lock` (A15/A48) com métricas vivas (A18)
                yield {
                    "tipo": "tokens",
                    "ids": list(emitidos),
                    "tokens_reaproveitados": pos_radix,
                    "ttft_ms": t_ttft_ms,
                    "tokens_saida": len(gerados),
                    "decode_tok_s": max(1, len(gerados) - 1) / t_dec_parcial,
                    "mtp_tokens_por_passo": toks_aceitos_total / max(1, passos_decode),
                    "mtp_aceitacao": taxa_aceit_parcial,
                }

            with self._lock:
                torch.cuda.synchronize()
            t_dec = max(1e-6, time.perf_counter() - t_dec0)
            n_dec_toks = max(1, len(gerados) - 1)
            texto = self.tokenizador.decode(gerados, skip_special_tokens=False)
            taxa_aceit_final = (
                round(max(0.0, min(1.0, (toks_aceitos_total - passos_decode) / drafts_propostos_total)), 4)
                if drafts_propostos_total > 0
                else 0.0
            )
            yield {
                "tipo": "resumo",
                "texto": texto,
                "ids_saida": gerados,
                "tokens_entrada": n_in,
                "tokens_reaproveitados": pos_radix,
                "tokens_saida": len(gerados),
                "ttft_ms": t_ttft_ms,
                "prefill_tok_s": max(1, n_in - pos_radix) / max(1e-6, t_ttft),
                "decode_tok_s": n_dec_toks / t_dec,
                "mtp_tokens_por_passo": toks_aceitos_total / max(1, passos_decode),
                "mtp_aceitacao": taxa_aceit_final,
                "passos_decode": passos_decode,
                "passos_mtp": passos_mtp,
                "passos_lookup": passos_lookup,
                "modo_spec": modo_spec,
                "latch": {"armado": False},
            }
        finally:
            if paginas:
                with self._lock:
                    ev_kv = self._ev_kv_tier2_por_vaga.pop(vaga, None)
                    if ev_kv is not None:
                        ev_kv.synchronize()
                    self._liberar_paginas_seq(paginas)
            else:
                self._ev_kv_tier2_por_vaga.pop(vaga, None)
            self._liberar_vaga(vaga)
            self._sair_secao_externa_exclusiva(pausou_ext)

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
        @llmdoc Em `modo_spec != "none"`, garante saída 100% lossless (`δ=0`, bit-idêntica em greedy contra `none`).
        """
        resumo: dict[str, Any] | None = None
        for ev in self._gerar_ids_iter(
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
            or not getattr(self, "_batch_mtp_adaptativo_b5", False)
            or getattr(self, "_fn_moe_m32", None) is None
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
        m_max = int(getattr(self, "_m_max_scratch", M_MAX_SCRATCH_M5))
        suporta_m32 = getattr(self, "_fn_moe_m32", None) is not None
        max_b_mtp3 = int(getattr(self, "_batch_mtp3_max_b", 8 if suporta_m32 else 4))
        if B <= max_b_mtp3:
            t_cand = 4 if (suporta_m32 or B * 4 <= 16) else 2
        elif B > 4 and getattr(self, "_batch_mtp_adaptativo_b5", False) and suporta_m32 and B * 4 <= m_max:
            t_cand = int(getattr(self, "_t_lote_b5_ativo", 2))
        else:
            t_cand = 2
        if B * t_cand > m_max:
            t_cand = 2 if (B * 2 <= m_max) else 1
        return t_cand

    @torch.no_grad()
    def gerar_lote_ids(
        self,
        lista_ids_entrada: list[list[int]],
        *,
        max_tokens: int = 64,
        temperatura: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 0,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        parar_em_eos: bool = True,
        modo_spec: str = "auto",
    ) -> dict[str, Any]:
        """Executa Continuous Batching real para `B = 1..vagas` sequências simultâneas usando `MFMA 16x16x32_bf16` + HIP Graph!

        Em `modo_spec="auto"` (greedy com MTP disponível), ativa automaticamente **Batch Speculative Decoding**
        100% em GPU (`B=2..4` com MTP3 `T=4`, `B=5..8` com política adaptativa `T=2 <-> T=4` segundo aceitação,
        `B * T <= 32` com `_m_max_scratch=32`) dentro de 2 grafos HIP encadeados sem sincronizações intermediárias!

        @param lista_ids_entrada Lista de `B` prompts em IDs Tekken v15 (`1 <= B <= self.vagas`).
        @param max_tokens Máximo de tokens gerados por sequência.
        @param temperatura Temperatura (`0.0` = CABECA-PODA INT8 0-ULP em lote).
        @param top_p Nucleus sampling.
        @param top_k Top-K sampling.
        @param min_p Filtro relativo ao pico (`0.0` desativa; oficial Mistral 5 = `0.005`).
        @param presence_penalty Penalidade de presença.
        @param parar_em_eos Encerra cada sequência ao gerar `</s>`.
        @param modo_spec `"auto"` / `"mtp"` ativa Batch Spec (`T=4` em `B<=4` e política adaptativa `T=2 <-> T=4` em `B > 4`, `B * T <= 32`); `"none"` força `T=1`.
        @return Dicionário com saídas por vaga, vazão agregada (`agg_decode_tok_s`), por vaga e `mtp_tokens_por_passo`.
        @llmdoc Todas as `B` sequências compartilham 1 única leitura HBM3E de cada peso BF16, `W_i8` e especialistas MoE comuns.
        """
        B = len(lista_ids_entrada)
        if B < 1 or B > self.vagas:
            raise ValueError(f"Batch size B={B} out of range 1..{self.vagas}")
        for b, ids_in in enumerate(lista_ids_entrada):
            if not ids_in:
                raise ValueError(f"Batch slot {b}: ids_entrada cannot be empty")
            if len(ids_in) >= self.contexto_maximo:
                raise ValueError(
                    f"Batch slot {b}: prompt ({len(ids_in)} tokens) exceeds contexto_maximo={self.contexto_maximo}"
                )

        greedy_poda = (temperatura <= 0.0 and presence_penalty == 0.0 and self.usar_poda2)
        usar_spec_lote = (
            modo_spec in ("auto", "mtp", "mtp3", "mtp1")
            and greedy_poda
            and self._mtp is not None
            and max_tokens >= 4
        )
        T_spec = 1
        if usar_spec_lote:
            if modo_spec == "mtp1":
                T_spec = 2
            elif modo_spec == "mtp3":
                T_spec = (
                    4
                    if (
                        B * 4 <= self._m_max_scratch
                        and (getattr(self, "_fn_moe_m32", None) is not None or B * 4 <= 16)
                    )
                    else 2
                )
            else:
                T_spec = self._escolher_t_lote_m5(B)
            if B * T_spec > self._m_max_scratch:
                T_spec = 2 if (B * 2 <= self._m_max_scratch) else 1
            if T_spec == 1:
                usar_spec_lote = False

        vagas_lote = self._adquirir_vagas(B)
        pags_por_vaga: list[list[int]] = []
        pausou_ext = False
        try:
            pausou_ext = self._entrar_secao_externa_exclusiva()
            with self._lock:
                self._ultima_vaga_bt0 = -1
                self._lote_assinatura_ativa = ()
                self._lote_em_mtp = False
                t_pre0 = time.perf_counter()
                chunk_lim = getattr(self, "_prefill_chunk_max", PREFILL_CHUNK_MAX_PADRAO_M5)
                gerados: list[list[int]] = []
                vistos_lote: list[set[int]] = []
                pos_cur: list[int] = []
                max_toks_por_vaga: list[int] = []
                h_prefill_ult: list[torch.Tensor] = []
                ativas: list[bool] = [True] * B

                for b in range(B):
                    ids_in = lista_ids_entrada[b]
                    max_tok_b = max(0, min(int(max_tokens), self.contexto_maximo - len(ids_in)))
                    max_toks_por_vaga.append(max_tok_b)
                    n_tot = min(self.contexto_maximo, len(ids_in) + max_tok_b + T_spec)
                    n_pags = (n_tot + self.tam_pagina - 1) // self.tam_pagina
                    pags = self._alocar_paginas_seq(n_pags)
                    pags_por_vaga.append(pags)
                    vaga_b = vagas_lote[b]
                    self._zerar_estados_vaga(vaga_b)
                    self._buf_block_table[b, :n_pags].copy_(torch.tensor(pags, dtype=torch.int32, device=self.device))
                    if n_pags < self._buf_block_table.shape[1]:
                        self._buf_block_table[b, n_pags:].fill_(self._pagina_scratch_captura)
                    pos = 0
                    h_last = None
                    while pos < len(ids_in):
                        fim = min(pos + chunk_lim, len(ids_in))
                        h_chunk = self._prefill_chunk_vaga(vaga_b, ids_in[pos:fim], pags, pos)
                        if usar_spec_lote and fim - pos > 1:
                            self._prefill_mtp_chunk(ids_in[pos + 1 : fim], h_chunk[:-1], pags, pos)
                        if usar_spec_lote and pos > 0:
                            assert h_last is not None
                            self._prefill_mtp_chunk([ids_in[pos]], h_last, pags, pos - 1)
                        h_last = h_chunk[-1:].contiguous()
                        pos = fim
                    assert h_last is not None
                    h_prefill_ult.append(h_last)
                    v_set: set[int] = set()
                    if max_tok_b == 0:
                        gerados.append([])
                        vistos_lote.append(v_set)
                        pos_cur.append(len(ids_in))
                        ativas[b] = False
                        continue
                    t0_tok = self._amostrar_de_hidden(
                        h_last, temperatura=temperatura, top_p=top_p, top_k=top_k,
                        min_p=min_p, presence_penalty=presence_penalty, vistos=v_set,
                    )
                    gerados.append([t0_tok])
                    v_set.add(t0_tok)
                    vistos_lote.append(v_set)
                    pos_cur.append(len(ids_in))
                    self._definir_pos_vaga(vaga_b, len(ids_in))
                    if parar_em_eos and t0_tok == self.tokenizador.eos_token_id:
                        ativas[b] = False
                    if len(gerados[b]) >= max_tok_b:
                        ativas[b] = False

                torch.cuda.synchronize()
                t_prefill_total = time.perf_counter() - t_pre0

                for b in range(B):
                    self._buf_slot_ids[b] = vagas_lote[b]

                t_dec0 = time.perf_counter()
                passos = 0
                toks_gerados_lote = 0
                t_spec_usado = 1

                # Caminho 1: Batch Speculative Decoding (HIP Graph ou eager acima do maior bucket, A22)
                if usar_spec_lote and T_spec > 1 and any(ativas):
                    M_spec = B * T_spec
                    t_spec_usado = T_spec
                    max_p_ini = max(pos_cur) + T_spec + 2
                    cap_ini = self._bucket_ctx_grafo(max_p_ini) if self.usar_hip_graph else 0
                    if cap_ini > 0:
                        self._obter_ou_capturar_grafo_mtp_batch(B, T_spec, ctx_cap=cap_ini)
                        self._obter_ou_capturar_grafo_decode(
                            B, True, ctx_cap=cap_ini, T=T_spec, modo_spec_gdp=True, commit_greedy_spec=True,
                        )
                    self._buf_h_final[:M_spec].zero_()
                    self._buf_spec_emit[:M_spec].zero_()
                    for b in range(B):
                        self._buf_h_final[b * T_spec : b * T_spec + 1].copy_(h_prefill_ult[b])
                        self._buf_spec_emit[b * T_spec] = gerados[b][-1] if gerados[b] else 0
                        self._buf_spec_n_aceitos[b] = 1
                        self._buf_pos_base_host[b] = max(0, pos_cur[b] - 1)
                    self._buf_pos_base[:B].copy_(self._buf_pos_base_host[:B], non_blocking=True)
                    torch.cuda.synchronize()

                    t_dec0 = time.perf_counter()
                    while any(ativas) and any(len(gerados[b]) < max_toks_por_vaga[b] for b in range(B) if ativas[b]):
                        max_p_passo = max(pos_cur) + T_spec
                        if max_p_passo > self.contexto_maximo or any(
                            pos_cur[b] + T_spec > len(pags_por_vaga[b]) * self.tam_pagina for b in range(B) if ativas[b]
                        ):
                            # Fronteira final de contexto: delega cauda ao caminho T=1 sem truncar nenhuma vaga (A22)
                            break

                        cap_cur = self._bucket_ctx_grafo(max_p_passo + 2) if self.usar_hip_graph else 0
                        if cap_cur > 0:
                            self._obter_ou_capturar_grafo_mtp_batch(B, T_spec, ctx_cap=cap_cur).replay()
                            self._obter_ou_capturar_grafo_decode(
                                B, True, ctx_cap=cap_cur, T=T_spec, modo_spec_gdp=True, commit_greedy_spec=True,
                            ).replay()
                        else:
                            # A22: acima do maior bucket de grafo, executa eager sem truncar silenciosamente!
                            self._mtp_batch_chain_em_buffers(B, T_spec, max_seq_len=max_p_passo)
                            self._passo_decode_em_buffers(
                                B, True, max_seq_len=max_p_passo, T=T_spec,
                                modo_spec_gdp=True, commit_greedy_spec=True,
                            )

                        self._buf_mtp_chain_err_host[:B].copy_(self._buf_mtp_chain_err[:B], non_blocking=True)
                        self._buf_poda_host[:, :M_spec].copy_(self._buf_poda_tok_err[:, :M_spec], non_blocking=True)
                        self._buf_spec_na_host[:B].copy_(self._buf_spec_n_aceitos[:B], non_blocking=True)
                        self._buf_spec_emit_host[:M_spec].copy_(self._buf_spec_emit[:M_spec], non_blocking=True)
                        torch.cuda.current_stream().synchronize()

                        for b in range(B):
                            ec = int(self._buf_mtp_chain_err_host[b])
                            if ec not in (0, 2):
                                raise RuntimeError(f"CABECA-PODA D-R32-1 fault in batch MTP slot={b} err={ec}")
                        errs_trunk = [int(self._buf_poda_host[1, i]) for i in range(M_spec)]
                        if any(e not in (0, 2) for e in errs_trunk):
                            raise RuntimeError(f"CABECA-PODA D-R32-1 fault in batch trunk: {errs_trunk}")

                        if any(e == 2 for e in errs_trunk):
                            bloco_gpu = [int(x) for x in self._buf_tok_in[:M_spec].tolist()]
                            na_fix_gpu = False
                            for b in range(B):
                                if any(errs_trunk[b * T_spec + t] == 2 for t in range(T_spec)):
                                    tg_b = [int(self._buf_poda_host[0, b * T_spec + t]) for t in range(T_spec)]
                                    for t in range(T_spec):
                                        idx_m = b * T_spec + t
                                        if errs_trunk[idx_m] == 2:
                                            tg_b[t] = self._amostrar_de_hidden(
                                                self._buf_h_final[idx_m : idx_m + 1], temperatura=0.0,
                                                top_p=1.0, top_k=0, presence_penalty=0.0, vistos=None,
                                            )
                                    em_b = []
                                    for t in range(T_spec):
                                        em_b.append(tg_b[t])
                                        if t + 1 < T_spec and tg_b[t] != bloco_gpu[b * T_spec + t + 1]:
                                            break
                                    self._buf_spec_na_host[b] = len(em_b)
                                    for t, tv in enumerate(em_b):
                                        self._buf_spec_emit_host[b * T_spec + t] = tv
                                    self._buf_spec_n_aceitos[b] = len(em_b)
                                    self._buf_spec_emit[b * T_spec : b * T_spec + len(em_b)].copy_(
                                        torch.tensor(em_b, dtype=torch.int32, device=self.device)
                                    )
                                    na_fix_gpu = True
                            if na_fix_gpu:
                                self._commit_gdp_spec_all(B, T_spec)

                        aceitos_lote: list[int] = []
                        for b in range(B):
                            if not ativas[b] or len(gerados[b]) >= max_toks_por_vaga[b]:
                                # A1/A10: vaga já finalizada redireciona todas as escritas dummy à página scratch 0.
                                self._buf_block_table[b, :].fill_(self._pagina_scratch_captura)
                                self._buf_pos_base_host[b] = 0
                                continue
                            na_gpu = int(self._buf_spec_na_host[b])
                            rest_b = max_toks_por_vaga[b] - len(gerados[b])
                            na_eff = min(na_gpu, T_spec, rest_b)
                            em_b = [int(self._buf_spec_emit_host[b * T_spec + t]) for t in range(na_eff)]
                            if parar_em_eos and self.tokenizador.eos_token_id in em_b:
                                idx_eos = em_b.index(self.tokenizador.eos_token_id)
                                em_b = em_b[: idx_eos + 1]
                                na_eff = len(em_b)
                                ativas[b] = False
                            gerados[b].extend(em_b)
                            vistos_lote[b].update(em_b)
                            self._buf_pos_base_host[b] = pos_cur[b]
                            pos_cur[b] += na_eff
                            toks_gerados_lote += na_eff
                            aceitos_lote.append(na_eff)
                            if len(gerados[b]) >= max_toks_por_vaga[b]:
                                ativas[b] = False
                            if not ativas[b]:
                                self._buf_block_table[b, :].fill_(self._pagina_scratch_captura)
                                self._buf_pos_base_host[b] = 0

                        if len(aceitos_lote) == B:
                            self._atualizar_politica_t_lote_b5(B, T_spec, aceitos_lote)
                        self._buf_pos_base[:B].copy_(self._buf_pos_base_host[:B], non_blocking=True)
                        passos += 1

                    if not any(ativas):
                        torch.cuda.synchronize()
                        t_dec = max(1e-6, time.perf_counter() - t_dec0)
                        return {
                            "B": B,
                            "T_spec": T_spec,
                            "passos": passos,
                            "tokens_decode_total": toks_gerados_lote,
                            "agg_decode_tok_s": toks_gerados_lote / t_dec,
                            "per_slot_decode_tok_s": (toks_gerados_lote / max(1, B)) / t_dec,
                            "mtp_tokens_por_passo": (toks_gerados_lote / max(1, B)) / max(1, passos),
                            "prefill_total_ms": t_prefill_total * 1000.0,
                            "textos": [self.tokenizador.decode(g, skip_special_tokens=False) for g in gerados],
                            "ids_saida": gerados,
                        }

                # Caminho 2: Continuous Batching T=1 (temperatura > 0, presence_penalty != 0, modo_spec='none' ou cauda de contexto)
                for b in range(B):
                    self._buf_tok_to_req[b] = b

                max_p_ini = max(pos_cur) + 1
                cap_ini = self._bucket_ctx_grafo(max_p_ini) if self.usar_hip_graph else 0
                if cap_ini > 0:
                    self._obter_ou_capturar_grafo_decode(B, greedy_poda, ctx_cap=cap_ini, T=1)

                if passos == 0:
                    t_dec0 = time.perf_counter()

                while any(ativas) and any(len(gerados[b]) < max_toks_por_vaga[b] for b in range(B) if ativas[b]):
                    for b in range(B):
                        p = min(pos_cur[b], len(pags_por_vaga[b]) * self.tam_pagina - 1)
                        pags = pags_por_vaga[b]
                        self._buf_meta_tok_host[b] = gerados[b][-1] if gerados[b] else 0
                        self._buf_meta_kv_host[b] = pags[p // self.tam_pagina] * self.tam_pagina + (p % self.tam_pagina)
                        self._buf_meta_sl_host[b] = p + 1
                    self._buf_tok_in[:B].copy_(self._buf_meta_tok_host[:B], non_blocking=True)
                    self._buf_kv_slot_map[:B].copy_(self._buf_meta_kv_host[:B], non_blocking=True)
                    self._buf_seq_lens[:B].copy_(self._buf_meta_sl_host[:B], non_blocking=True)

                    max_p = max(pos_cur) + 1
                    if max_p > self.contexto_maximo:
                        break
                    cap_cur = self._bucket_ctx_grafo(max_p) if self.usar_hip_graph else 0
                    if cap_cur > 0:
                        self._obter_ou_capturar_grafo_decode(B, greedy_poda, ctx_cap=cap_cur, T=1).replay()
                    else:
                        self._passo_decode_em_buffers(B, greedy_poda, max_seq_len=max_p, T=1)

                    if greedy_poda:
                        self._buf_poda_host[:, :B].copy_(self._buf_poda_tok_err[:, :B])
                        for b in range(B):
                            if not ativas[b] or len(gerados[b]) >= max_toks_por_vaga[b]:
                                continue
                            err = int(self._buf_poda_host[1, b])
                            if err == 0:
                                nxt = int(self._buf_poda_host[0, b])
                            elif err == 2:
                                nxt = self._amostrar_de_hidden(
                                    self._buf_h_final[b : b + 1], temperatura=0.0, top_p=1.0, top_k=0,
                                    presence_penalty=0.0, vistos=None,
                                )
                            else:
                                raise RuntimeError(f"CABECA-PODA D-R32-1 fault slot={b} err={err}")
                            gerados[b].append(nxt)
                            vistos_lote[b].add(nxt)
                            pos_cur[b] += 1
                            toks_gerados_lote += 1
                            if (parar_em_eos and nxt == self.tokenizador.eos_token_id) or len(gerados[b]) >= max_toks_por_vaga[b]:
                                ativas[b] = False
                    else:
                        logits_b = F.linear(self._buf_h_final[:B], self.output_weight).float()
                        if not torch.isfinite(logits_b).all():
                            raise RuntimeError("D-R32-1 numerical fault: non-finite logits in batch lm_head")
                        for b in range(B):
                            if not ativas[b] or len(gerados[b]) >= max_toks_por_vaga[b]:
                                continue
                            l_b = logits_b[b]
                            if presence_penalty != 0.0 and vistos_lote[b]:
                                idx_v = torch.tensor(list(vistos_lote[b]), dtype=torch.long, device=self.device)
                                l_b = l_b.clone()
                                l_b.index_add_(
                                    0, idx_v,
                                    torch.full((len(vistos_lote[b]),), -float(presence_penalty), dtype=torch.float32, device=self.device),
                                )
                            if temperatura <= 0.0:
                                # A12: argmax determinístico sem dividir por 0.0
                                nxt = int(torch.argmax(l_b).item())
                            else:
                                p_b = self._probabilidades_de_logits(l_b, temperatura=temperatura, top_p=top_p, top_k=top_k, min_p=min_p)
                                nxt = int(torch.multinomial(p_b, 1).item())
                            gerados[b].append(nxt)
                            vistos_lote[b].add(nxt)
                            pos_cur[b] += 1
                            toks_gerados_lote += 1
                            if (parar_em_eos and nxt == self.tokenizador.eos_token_id) or len(gerados[b]) >= max_toks_por_vaga[b]:
                                ativas[b] = False
                    passos += 1

                torch.cuda.synchronize()
                t_dec = max(1e-6, time.perf_counter() - t_dec0)
                return {
                    "B": B,
                    "T_spec": t_spec_usado,
                    "passos": passos,
                    "tokens_decode_total": toks_gerados_lote,
                    "agg_decode_tok_s": toks_gerados_lote / t_dec,
                    "per_slot_decode_tok_s": (toks_gerados_lote / max(1, B)) / t_dec,
                    "mtp_tokens_por_passo": (toks_gerados_lote / max(1, B)) / max(1, passos),
                    "prefill_total_ms": t_prefill_total * 1000.0,
                    "textos": [self.tokenizador.decode(g, skip_special_tokens=False) for g in gerados],
                    "ids_saida": gerados,
                }
        finally:
            if pags_por_vaga:
                with self._lock:
                    for pags in pags_por_vaga:
                        self._liberar_paginas_seq(pags)
            self._liberar_vagas(vagas_lote)
            self._sair_secao_externa_exclusiva(pausou_ext)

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
        @return Iterador no mesmo contrato de `_gerar_ids_iter` (`tokens` + `resumo`).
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
            modo_spec in ("auto", "mtp3", "mtp5", "mtp7", "mtp_auto")
            and (self._mtp is not None)
            and (mtp_profundidade >= 1)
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
            adapt = bool(getattr(self, "_mtp_adaptativo", False)) and (prof_max > 3)
        greedy_poda = (temperatura <= 0.0 and presence_penalty == 0.0 and self.usar_poda2)

        with self._cond_escalonador:
            err_fatal = getattr(self, "_erro_fatal_escalonador", None)
            if err_fatal is not None:
                raise RuntimeError(
                    f"Mistral5 scheduler stopped after fatal error: {type(err_fatal).__name__}: {err_fatal}"
                ) from err_fatal
            if self._fechado:
                raise RuntimeError("MotorMistral5MI350 is closed")
            th_esc = getattr(self, "_thread_escalonador", None)
            if th_esc is None or not th_esc.is_alive():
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
                    th_esc = getattr(self, "_thread_escalonador", None)
                    if th_esc is None or not th_esc.is_alive():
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
        cache_t2 = getattr(self, "_cache_tier2", None)
        idx_melhor = -1
        for idx in elegiveis:
            cand = self._fila_trabalhos[idx]
            if len(cand.ids_entrada) <= PREFILL_CHUNK_PREEMPTIVO_M5:
                idx_melhor = idx
                break
            if cand.usar_radix and cache_t2 is not None and len(cand.ids_entrada) >= self.tam_pagina + 1:
                pos_ck = ((len(cand.ids_entrada) - 1) // self.tam_pagina) * self.tam_pagina
                if pos_ck > 0 and cache_t2.tocar_se_existe(cand.ids_entrada[:pos_ck], exigir_h_alvo=cand.usar_mtp):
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
        self._ultima_vaga_bt0 = ativos[0].vaga if len(ativos) == 1 else -1
        return True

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
        @llmdoc Seguro para chamada única por trabalho; envolve `ev_kv.synchronize()` e a finalização em
                `try/except/finally` para sempre liberar `paginas`, `vaga`, estado da vaga e sinalizar `None`
                mesmo se `ev_kv.synchronize()` relançar erro HIP (A2).
        """
        if trab in ativos:
            ativos.remove(trab)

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
        @llmdoc Deve ser chamada antes de qualquer prefill, mudança de lote ou desligamento do escalonador.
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
        poda_h = self._buf_poda_host_pp[pp]
        na_h = self._buf_spec_na_host_pp[pp]
        emit_h = self._buf_spec_emit_host_pp[pp]
        err_ch_h = self._buf_mtp_chain_err_host_pp[pp]
        finalizados: list[_TrabalhoM5] = []

        if voo.modo == "b1_mtp_chain":
            trab = trabs[0]
            err_chain = int(err_ch_h[0])
            if err_chain not in (0, 2):
                raise RuntimeError(f"CABECA-PODA D-R32-1 fault in MTP chain: err={err_chain}")
            errs = [int(poda_h[1, i]) for i in range(T_exec)]
            lim_p = voo.lim_passos[0]
            pos_prev = trab.pos_cur
            if any(e != 0 for e in errs):
                if any(e not in (0, 2) for e in errs):
                    raise RuntimeError(f"CABECA-PODA D-R32-1 fault in spec block: {errs}")
                bloco_gpu = [int(x) for x in self._buf_tok_in[:T_exec].tolist()]
                if voo.modo_poda2_amostra:
                    logits_blk = F.linear(self._buf_h_final[:T_exec], self.output_weight).float()
                    if not torch.isfinite(logits_blk).all():
                        raise RuntimeError("D-R32-1 numerical fault: non-finite logits in stochastic MTP chain fallback")
                    emitidos = self._verificar_bloco_estocastico_delta0(logits_blk, bloco_gpu, trab, lim_p)
                    n_acc = len(emitidos)
                else:
                    tg_fix = [int(poda_h[0, i]) for i in range(T_exec)]
                    for i, e in enumerate(errs):
                        if e == 2:
                            tg_fix[i] = self._amostrar_de_hidden(
                                self._buf_h_final[i : i + 1], temperatura=0.0, top_p=1.0, top_k=0,
                                presence_penalty=0.0, vistos=None,
                            )
                    emitidos = []
                    for i in range(T_exec):
                        emitidos.append(tg_fix[i])
                        if i + 1 < T_exec and tg_fix[i] != bloco_gpu[i + 1]:
                            break
                    n_acc = min(len(emitidos), lim_p)
                    emitidos = emitidos[:n_acc]
                self._buf_spec_n_aceitos[0] = n_acc
                self._commit_gdp_spec_all(1, T_exec)
            else:
                n_acc_gpu = int(na_h[0])
                n_acc = min(n_acc_gpu, T_exec, lim_p)
                emitidos = [int(emit_h[i]) for i in range(n_acc)]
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
            if self._publicar_passo_trabalho_m5(trab, emitidos, voo.origens[0]):
                finalizados.append(trab)
            return finalizados

        if voo.modo == "batch_mtp":
            for b in range(B):
                ec = int(err_ch_h[b])
                if ec not in (0, 2):
                    raise RuntimeError(f"CABECA-PODA D-R32-1 fault in batch MTP slot={b} err={ec}")
            errs_trunk = [int(poda_h[1, i]) for i in range(M)]
            if any(e not in (0, 2) for e in errs_trunk):
                raise RuntimeError(f"CABECA-PODA D-R32-1 fault in batch trunk: {errs_trunk}")
            if any(e == 2 for e in errs_trunk):
                bloco_gpu = [int(x) for x in self._buf_tok_in[:M].tolist()]
                na_fix_gpu = False
                for b in range(B):
                    if any(errs_trunk[b * T_exec + t] == 2 for t in range(T_exec)):
                        base_b = b * T_exec
                        if voo.modo_poda2_amostra:
                            logits_b = F.linear(
                                self._buf_h_final[base_b : base_b + T_exec], self.output_weight
                            ).float()
                            if not torch.isfinite(logits_b).all():
                                raise RuntimeError(
                                    f"D-R32-1 numerical fault: non-finite logits in stochastic batch MTP fallback slot={b}"
                                )
                            em_b_fix = self._verificar_bloco_estocastico_delta0(
                                logits_b, bloco_gpu[base_b : base_b + T_exec], trabs[b], voo.lim_passos[b]
                            )
                        else:
                            tg_b = [int(poda_h[0, base_b + t]) for t in range(T_exec)]
                            for t in range(T_exec):
                                idx_m = base_b + t
                                if errs_trunk[idx_m] == 2:
                                    tg_b[t] = self._amostrar_de_hidden(
                                        self._buf_h_final[idx_m : idx_m + 1], temperatura=0.0,
                                        top_p=1.0, top_k=0, presence_penalty=0.0, vistos=None,
                                    )
                            em_b_fix = []
                            for t in range(T_exec):
                                em_b_fix.append(tg_b[t])
                                if t + 1 < T_exec and tg_b[t] != bloco_gpu[base_b + t + 1]:
                                    break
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
                na_gpu = int(na_h[b])
                na_eff = min(na_gpu, T_exec, voo.lim_passos[b])
                em_b = [int(emit_h[b * T_exec + t]) for t in range(na_eff)]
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
                if self._publicar_passo_trabalho_m5(trab, em_b, voo.origens[b]):
                    finalizados.append(trab)
            self._atualizar_politica_t_lote_b5(B, T_exec, aceitos_passo)
            self._buf_pos_base[:B].copy_(self._buf_pos_base_host[:B], non_blocking=True)
            if capturar_mtp_saida:
                self._lote_em_mtp = False
            return finalizados

        # Modos `b1_t1` e `batch_t1` (greedy PODA2 ou PODA2 estocástico `T > 0 / min_p` em voo)
        for b, trab in enumerate(trabs):
            pos_prev = trab.pos_cur
            err = int(poda_h[1, b])
            if err == 0:
                nxt = int(poda_h[0, b])
            elif err == 2:
                if voo.modo_poda2_amostra:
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
                    nxt = self._amostrar_de_hidden(
                        self._buf_h_final[b : b + 1], temperatura=0.0, top_p=1.0, top_k=0,
                        presence_penalty=0.0, vistos=None,
                    )
            else:
                raise RuntimeError(f"CABECA-PODA D-R32-1 fault slot={b} err={err}")
            if trab.usar_mtp:
                if trab.toks_acc_mtp and trab.h_acc_mtp is not None:
                    self._prefill_mtp_chunk(trab.toks_acc_mtp, trab.h_acc_mtp, trab.paginas, trab.pos_mtp_ini)
                trab.toks_acc_mtp = [nxt]
                trab.h_acc_mtp = self._buf_h_final[b : b + 1].clone()
                trab.pos_mtp_ini = pos_prev
            if self._publicar_passo_trabalho_m5(trab, [nxt], "none"):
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
        modo_poda2_amostra: bool = False,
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
        @param modo_poda2_amostra Quando True, verifica drafts via CABECA-PODA2 + Leviathan `δ=0` no HIP Graph.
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
        self._buf_tok_to_req[: max(k_m, T_chain)].zero_()

        self._obter_ou_capturar_grafo_mtp3_chain(k_m, ctx_cap=cap_chain, prof=prof_eff).replay()

        self._buf_kv_slot_map[:T_chain].copy_(self._buf_meta_kv_host[16 : 16 + T_chain], non_blocking=True)
        self._buf_seq_lens[:T_chain].copy_(self._buf_meta_sl_host[16 : 16 + T_chain], non_blocking=True)
        if modo_poda2_amostra:
            self._preencher_params_lote_gpu_m5([trab])

        self._obter_ou_capturar_grafo_decode(
            1,
            not modo_poda2_amostra,
            ctx_cap=cap_chain,
            T=T_chain,
            modo_spec_gdp=True,
            commit_greedy_spec=(not modo_poda2_amostra),
            modo_poda2_amostra=modo_poda2_amostra,
        ).replay()

        pp = self._pp_prox
        self._pp_prox = 1 - pp
        self._buf_poda_host_pp[pp, :, :T_chain].copy_(self._buf_poda_tok_err[:, :T_chain], non_blocking=True)
        self._buf_mtp_chain_err_host_pp[pp, :1].copy_(self._buf_mtp_chain_err[:1], non_blocking=True)
        self._buf_spec_na_host_pp[pp, :1].copy_(self._buf_spec_n_aceitos[:1], non_blocking=True)
        self._buf_spec_emit_host_pp[pp, :T_chain].copy_(self._buf_spec_emit[:T_chain], non_blocking=True)
        ev = torch.cuda.Event()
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
            modo_poda2_amostra=modo_poda2_amostra,
        )

    def _lancar_batch_mtp_async_m5(
        self,
        ativos: list[_TrabalhoM5],
        T_spec: int,
        lim_passos: list[int],
        max_p_passo: int,
        *,
        modo_poda2_amostra: bool = False,
    ) -> None:
        """Dispara `mtp_batch(B, T_spec)` + `trunk_decode(B, T_spec)` + D2H `non_blocking=True` no buffer ping-pong!

        @param ativos Lista de `B >= 2` trabalhos em lote.
        @param T_spec Tamanho do bloco especulativo (`4` em `B <= _batch_mtp3_max_b`, senão `2`).
        @param lim_passos Limite máximo aceitável por vaga neste passo.
        @param max_p_passo Comprimento máximo causal esperado no passo.
        @param modo_poda2_amostra Quando True, verifica o lote via CABECA-PODA2 + Leviathan `δ=0` no HIP Graph.
        @return None
        @llmdoc Usa HIP Graph em `<= _buf_idx_scores_cap` (até `1M`) e fallback eager seguro acima do maior bucket (A22).
        """
        B = len(ativos)
        M_spec = B * T_spec
        if modo_poda2_amostra:
            self._preencher_params_lote_gpu_m5(ativos)
        cap_cur = self._bucket_ctx_grafo(max_p_passo + 2) if self.usar_hip_graph else 0
        if cap_cur > 0:
            self._obter_ou_capturar_grafo_mtp_batch(B, T_spec, ctx_cap=cap_cur).replay()
            self._obter_ou_capturar_grafo_decode(
                B,
                not modo_poda2_amostra,
                ctx_cap=cap_cur,
                T=T_spec,
                modo_spec_gdp=True,
                commit_greedy_spec=(not modo_poda2_amostra),
                modo_poda2_amostra=modo_poda2_amostra,
            ).replay()
        else:
            self._mtp_batch_chain_em_buffers(B, T_spec, max_seq_len=max_p_passo)
            self._passo_decode_em_buffers(
                B,
                not modo_poda2_amostra,
                max_seq_len=max_p_passo,
                T=T_spec,
                modo_spec_gdp=True,
                commit_greedy_spec=(not modo_poda2_amostra),
                modo_poda2_amostra=modo_poda2_amostra,
            )

        pp = self._pp_prox
        self._pp_prox = 1 - pp
        self._buf_mtp_chain_err_host_pp[pp, :B].copy_(self._buf_mtp_chain_err[:B], non_blocking=True)
        self._buf_poda_host_pp[pp, :, :M_spec].copy_(self._buf_poda_tok_err[:, :M_spec], non_blocking=True)
        self._buf_spec_na_host_pp[pp, :B].copy_(self._buf_spec_n_aceitos[:B], non_blocking=True)
        self._buf_spec_emit_host_pp[pp, :M_spec].copy_(self._buf_spec_emit[:M_spec], non_blocking=True)
        ev = torch.cuda.Event()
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
            modo_poda2_amostra=modo_poda2_amostra,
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
        @llmdoc 100% lossless `δ=0`: verifica `err == 0` e ausência de EOS/término em `pp0` (~2 us) antes de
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
        poda_h = self._buf_poda_host_pp[pp]
        na_h = self._buf_spec_na_host_pp[pp]
        err_ch_h = self._buf_mtp_chain_err_host_pp[pp]
        emit_h = self._buf_spec_emit_host_pp[pp]

        # Checagem ultra-rápida (~2 us em RAM pinned) de integridade e elegibilidade para launch-ahead
        for b in range(B):
            if int(err_ch_h[b]) != 0:
                return False, []
        for i in range(M):
            if int(poda_h[1, i]) != 0:
                return False, []

        eos_id = self.tokenizador.eos_token_id
        em_por_vaga: list[list[int]] = []
        prox_lims: list[int] = []
        max_p_prox = 0
        for b, trab in enumerate(trabs):
            if trab.cancelado.is_set():
                return False, []
            na_gpu = int(na_h[b])
            lim_cur = voo.lim_passos[b]
            if na_gpu > lim_cur or na_gpu < 1 or na_gpu > T_exec:
                return False, []
            em_b = [int(emit_h[b * T_exec + t]) for t in range(na_gpu)]
            if trab.parar_em_eos and eos_id in em_b:
                return False, []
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
            cap_next = self._bucket_ctx_grafo(max_p_prox) if self.usar_hip_graph else 0
            if cap_next <= 0:
                return False, []
            # LANÇA PASSO N+1 IMEDIATAMENTE EM pp_next ANTES DE PUBLICAR PASSO N!
            pos_prev0 = trab0.pos_cur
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
                modo_poda2_amostra=voo.modo_poda2_amostra,
            )
            # Agora publica passo N (CPU 100% sobreposta ao replay GPU de N+1!)
            self._publicar_passo_trabalho_m5(trab0, em0, voo.origens[0])
            return True, []

        # `batch_mtp`: se a política adaptativa em `B > 4` decidir alternar `T=2 <-> T=4`, drena limpo antes de relançar
        aceitos_ov = [len(em_b) for em_b in em_por_vaga]
        if (
            B > 4
            and T_exec > 1
            and getattr(self, "_batch_mtp_adaptativo_b5", False)
            and getattr(self, "_fn_moe_m32", None) is not None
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
        self._buf_pos_base[:B].copy_(self._buf_pos_cur_dev[:B])
        self._voo_m5 = None
        self._lancar_batch_mtp_async_m5(
            trabs, T_exec, prox_lims, max_p_prox, modo_poda2_amostra=voo.modo_poda2_amostra,
        )
        # Agora publica passo N de todas as B vagas em paralelo à GPU rodando N+1!
        self._atualizar_politica_t_lote_b5(B, T_exec, aceitos_ov)
        for b, trab in enumerate(trabs):
            self._publicar_passo_trabalho_m5(trab, em_por_vaga[b], voo.origens[b])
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
        with self._vaga_cond:
            if not self._vagas_livres:
                # A6: vaga temporariamente segurada por chamada externa (`gerar_lote_ids`/`gerar_ids_brutos`)
                return "adiar", None
            vaga = self._vagas_livres.pop(0)
        trab.vaga = vaga
        try:
            paginas = self._alocar_paginas_seq(n_pags)
            trab.paginas = paginas
            self._zerar_estados_vaga(vaga)
            trab.bt_gpu = torch.tensor(paginas, dtype=torch.int32, device=self.device)
            self._ultima_vaga_bt0 = -1
            self._sincronizar_bt0_vaga(vaga, trab.bt_gpu)
            self._buf_tok_to_req[: self._m_max_scratch].zero_()

            if trab.usar_radix:
                pos_radix, h_last_radix = self._buscar_prefixo_radix(trab.ids_entrada, vaga, paginas, trab.usar_mtp)
            else:
                pos_radix, h_last_radix = 0, None
            trab.pos_radix = pos_radix
            self._definir_pos_vaga(vaga, pos_radix)
            if trab.usar_mtp and pos_radix > 0 and h_last_radix is not None:
                self._prefill_mtp_chunk([trab.ids_entrada[pos_radix]], h_last_radix, paginas, pos_radix - 1)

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

    def _avancar_prefill_chunk_m5(
        self,
        pf: _PrefillEmCursoM5,
        ativos: list[_TrabalhoM5],
    ) -> bool:
        """Executa 1 chunk de prefill (`self._prefill_chunk_max` ocioso, padrão `8192`, ou `<= 2048` preemptivo com `ativos`) e promove para `ativos` ao concluir.

        @param pf Estado do prefill em andamento.
        @param ativos Lista de trabalhos em decode ativo.
        @return `True` se o prefill concluiu (ou foi cancelado/falhou), `False` se ainda há chunks restantes.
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
        chunk_lim = (
            min(PREFILL_CHUNK_PREEMPTIVO_M5, self._prefill_chunk_max)
            if ativos
            else self._prefill_chunk_max
        )
        fim = min(pf.pos + chunk_lim, n_in)
        usar_ck_interm = bool(trab.usar_radix and getattr(self, "_cache_tier2", None) is not None)
        prox_ck = _proximo_alvo_checkpoint_radix(pf.pos, chunk_lim) if usar_ck_interm else 0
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
            and (fim == pf.pos_ck_alvo or (usar_ck_interm and fim == prox_ck))
        )
        chunk_max_canon = getattr(self, "_prefill_chunk_max", PREFILL_CHUNK_MAX_PADRAO_M5)
        esperado_fim_canon = _proximo_fim_canonico_radix(pf.pos, chunk_max_canon, usar_ck_interm)
        if pf.canonico_radix and (not ck_intra_chunk) and fim == esperado_fim_canon:
            pf.pos_puro_radix = fim
        else:
            pf.canonico_radix = False

        try:
            assert trab.bt_gpu is not None
            self._ultima_vaga_bt0 = -1
            self._sincronizar_bt0_vaga(trab.vaga, trab.bt_gpu)
            if ck_intra_chunk:
                cut_ck = pf.pos_ck_alvo - pf.pos
                h_chunk = self._prefill_chunk_vaga(
                    trab.vaga, ids_in[pf.pos : fim], trab.paginas, pf.pos,
                    snap_gdp_em_offset=cut_ck,
                )
                snap_gdp = getattr(self, "_ultimo_snap_gdp_vaga", {}).pop(trab.vaga, None)
                if trab.usar_mtp:
                    # A28: popula MTP até `pos_ck_alvo - 2` -> salva checkpoint com slot `pos_ck_alvo - 1`
                    # zerado -> popula cauda `pos_ck_alvo - 1 .. n_in - 2` sem 2ª passada das 52 camadas!
                    if cut_ck > 1:
                        self._prefill_mtp_chunk(ids_in[pf.pos + 1 : pf.pos_ck_alvo], h_chunk[: cut_ck - 1], trab.paginas, pf.pos)
                    self._salvar_prefixo_radix(
                        ids_in[: pf.pos_ck_alvo],
                        trab.vaga,
                        trab.paginas,
                        tem_mtp=True,
                        h_last=h_chunk[cut_ck - 1 : cut_ck].contiguous(),
                        snap_gdp_override=snap_gdp,
                        pos_prefill_puro_max=pf.pos_puro_radix,
                    )
                    if fim - pf.pos_ck_alvo > 0:
                        self._prefill_mtp_chunk(
                            ids_in[pf.pos_ck_alvo : fim],
                            h_chunk[cut_ck - 1 : -1],
                            trab.paginas,
                            pf.pos_ck_alvo - 1,
                        )
                else:
                    self._salvar_prefixo_radix(
                        ids_in[: pf.pos_ck_alvo],
                        trab.vaga,
                        trab.paginas,
                        tem_mtp=False,
                        snap_gdp_override=snap_gdp,
                        pos_prefill_puro_max=pf.pos_puro_radix,
                    )
            else:
                h_chunk = self._prefill_chunk_vaga(trab.vaga, ids_in[pf.pos : fim], trab.paginas, pf.pos)
                if trab.usar_mtp:
                    if eh_checkpoint:
                        if fim - pf.pos > 1:
                            self._prefill_mtp_chunk(ids_in[pf.pos + 1 : fim], h_chunk[:-1], trab.paginas, pf.pos)
                        self._salvar_prefixo_radix(
                            ids_in[:fim],
                            trab.vaga,
                            trab.paginas,
                            tem_mtp=True,
                            h_last=h_chunk[-1:].contiguous(),
                            pos_prefill_puro_max=pf.pos_puro_radix,
                        )
                        self._prefill_mtp_chunk([ids_in[fim]], h_chunk[-1:], trab.paginas, fim - 1)
                    else:
                        if fim < n_in:
                            self._prefill_mtp_chunk(ids_in[pf.pos + 1 : fim + 1], h_chunk, trab.paginas, pf.pos)
                        elif fim - pf.pos > 1:
                            self._prefill_mtp_chunk(ids_in[pf.pos + 1 : fim], h_chunk[:-1], trab.paginas, pf.pos)
                elif eh_checkpoint:
                    self._salvar_prefixo_radix(
                        ids_in[:fim],
                        trab.vaga,
                        trab.paginas,
                        tem_mtp=False,
                        pos_prefill_puro_max=pf.pos_puro_radix,
                    )

            pf.h_last = h_chunk[-1:].contiguous()
            pf.pos = fim
            self._definir_pos_vaga(trab.vaga, fim)
            if pf.pos < n_in:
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

            # Concluiu prefill: amostra `tok0`, emite 1º evento e insere em `ativos`
            assert pf.h_last is not None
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
            if trab.usar_lookup:
                trab.indice_lookup = _IndiceSufixoM5(ids_in + [tok0])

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

        elegivel_gpu_estoc = (not trab.greedy_poda) and self._elegivel_poda2_gpu_m5(trab)

        # 2) Deep MTP GPU-chain assíncrono (prof = 3, 5 ou 7 -> T = 4, 6 ou 8) com Overlap Host-GPU!
        if not drafts and trab.usar_mtp and lim_passo >= 2:
            if trab.prof_mtp_atual in MTP_PROF_PERMITIDAS_M5 and lim_passo >= trab.prof_mtp_atual + 1:
                prof_eff = trab.prof_mtp_atual
            elif trab.prof_mtp_atual >= 3 and lim_passo >= 4:
                prof_eff = 3
            else:
                prof_eff = min(trab.prof_mtp_atual, lim_passo - 1)
            T_chain = prof_eff + 1
            cap_chain = self._bucket_ctx_grafo(trab.pos_cur + T_chain) if self.usar_hip_graph else 0
            if (
                (trab.greedy_poda or elegivel_gpu_estoc)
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
                    modo_poda2_amostra=elegivel_gpu_estoc,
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
            self._buf_tok_to_req[:1].zero_()
            if elegivel_gpu_estoc:
                self._preencher_params_lote_gpu_m5([trab])

            cap_cur = self._bucket_ctx_grafo(p + 1) if self.usar_hip_graph else 0
            if cap_cur > 0:
                self._obter_ou_capturar_grafo_decode(
                    1, trab.greedy_poda, ctx_cap=cap_cur, modo_poda2_amostra=elegivel_gpu_estoc,
                ).replay()
            else:
                self._passo_decode_em_buffers(
                    1, trab.greedy_poda, max_seq_len=p + 1, modo_poda2_amostra=elegivel_gpu_estoc,
                )

            if trab.greedy_poda or elegivel_gpu_estoc:
                pp = self._pp_prox
                self._pp_prox = 1 - pp
                self._buf_poda_host_pp[pp, :, :1].copy_(self._buf_poda_tok_err[:, :1], non_blocking=True)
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
                    modo_poda2_amostra=elegivel_gpu_estoc,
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
            if self._publicar_passo_trabalho_m5(trab, [nxt], "none"):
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
        self._buf_tok_to_req[:T_exec].zero_()

        usar_poda_amostra_blk = elegivel_gpu_estoc and (q_probs_draft is None)
        if usar_poda_amostra_blk:
            self._preencher_params_lote_gpu_m5([trab])

        cap_cur = self._bucket_ctx_grafo(trab.pos_cur + T_exec) if self.usar_hip_graph else 0
        if cap_cur > 0:
            self._obter_ou_capturar_grafo_decode(
                1, trab.greedy_poda, ctx_cap=cap_cur, T=T_exec,
                modo_spec_gdp=True, commit_greedy_spec=trab.greedy_poda,
                modo_poda2_amostra=usar_poda_amostra_blk,
            ).replay()
        else:
            self._passo_decode_em_buffers(
                1, trab.greedy_poda, max_seq_len=trab.pos_cur + T_exec, T=T_exec,
                modo_spec_gdp=True, commit_greedy_spec=trab.greedy_poda,
                modo_poda2_amostra=usar_poda_amostra_blk,
            )

        emitidos: list[int] = []
        if trab.greedy_poda or usar_poda_amostra_blk:
            self._buf_poda_host[:, :T_exec].copy_(self._buf_poda_tok_err[:, :T_exec], non_blocking=True)
            self._buf_spec_host[0, :1].copy_(self._buf_spec_n_aceitos[:1], non_blocking=True)
            self._buf_spec_host[0, 1 : 1 + T_exec].copy_(self._buf_spec_emit[:T_exec], non_blocking=True)
            torch.cuda.current_stream().synchronize()
            errs = [int(self._buf_poda_host[1, i]) for i in range(T_exec)]
            if any(e != 0 for e in errs):
                if any(e not in (0, 2) for e in errs):
                    raise RuntimeError(f"CABECA-PODA D-R32-1 fault in spec block: {errs}")
                if usar_poda_amostra_blk:
                    logits_blk = F.linear(self._buf_h_final[:T_blk], self.output_weight).float()
                    if not torch.isfinite(logits_blk).all():
                        raise RuntimeError("D-R32-1 numerical fault: non-finite logits in spec block")
                    emitidos = self._verificar_bloco_estocastico_delta0(logits_blk, bloco_in[:T_blk], trab, lim_passo)
                    n_acc = len(emitidos)
                else:
                    tg_fix = [int(self._buf_poda_host[0, i]) for i in range(T_exec)]
                    for i, e in enumerate(errs):
                        if e == 2:
                            tg_fix[i] = self._amostrar_de_hidden(
                                self._buf_h_final[i : i + 1], temperatura=0.0, top_p=1.0, top_k=0,
                                presence_penalty=0.0, vistos=None,
                            )
                    for i in range(T_blk):
                        emitidos.append(tg_fix[i])
                        if i + 1 < T_blk and tg_fix[i] != bloco_in[i + 1]:
                            break
                    n_acc = min(len(emitidos), lim_passo)
                    emitidos = emitidos[:n_acc]
                precisa_commit = True
            else:
                n_acc_gpu = int(self._buf_spec_host[0, 0])
                n_acc = min(n_acc_gpu, T_blk, lim_passo)
                emitidos = [int(self._buf_spec_host[0, 1 + i]) for i in range(n_acc)]
                precisa_commit = n_acc < n_acc_gpu
            if precisa_commit:
                self._buf_spec_n_aceitos[0] = n_acc
                self._commit_gdp_spec_all(1, T_exec)
        else:
            logits_blk = F.linear(self._buf_h_final[:T_blk], self.output_weight).float()
            if not torch.isfinite(logits_blk).all():
                raise RuntimeError("D-R32-1 numerical fault: non-finite logits in spec block")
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
                    tg_i = int(torch.argmax(l_i).item())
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
        if self._publicar_passo_trabalho_m5(trab, emitidos, origem_spec, drafts_propostos=n_drafts_prop):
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
        @llmdoc Garante fallback 100% lossless (`δ = 0`) quando `mk_m5_poda2_amostrar_leviathan_bf16` reporta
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
                tg_i = int(torch.argmax(_logits_com_pp(i)).item())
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
        todos_greedy_mtp = (
            self._mtp is not None
            and all(t.greedy_poda and t.usar_mtp and t.h_acc_mtp is not None for t in ativos)
        )
        todos_poda2_estoc_mtp = (
            (not todos_greedy_mtp)
            and self._mtp is not None
            and all(self._elegivel_poda2_gpu_m5(t) and t.usar_mtp and t.h_acc_mtp is not None for t in ativos)
        )
        todos_estoc_mtp = (
            (not todos_greedy_mtp)
            and (not todos_poda2_estoc_mtp)
            and self._mtp is not None
            and self.usar_poda2
            and self.poda_w_i8 is not None
            and all(t.usar_mtp and t.h_acc_mtp is not None for t in ativos)
        )
        T_spec = self._escolher_t_lote_m5(B)
        pode_batch_mtp_greedy = (
            todos_greedy_mtp
            and T_spec > 1
            and all(lim_b >= T_spec for lim_b in lim_passos)
        )
        pode_batch_mtp_poda2_estoc = (
            todos_poda2_estoc_mtp
            and T_spec > 1
            and all(lim_b >= T_spec for lim_b in lim_passos)
        )
        pode_batch_mtp_estoc = (
            todos_estoc_mtp
            and T_spec > 1
            and all(lim_b >= T_spec for lim_b in lim_passos)
        )

        if pode_batch_mtp_greedy or pode_batch_mtp_poda2_estoc or pode_batch_mtp_estoc:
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
            if pode_batch_mtp_greedy:
                self._lancar_batch_mtp_async_m5(ativos, T_spec, lim_passos, max_p_passo, modo_poda2_amostra=False)
                return
            if pode_batch_mtp_poda2_estoc:
                self._lancar_batch_mtp_async_m5(ativos, T_spec, lim_passos, max_p_passo, modo_poda2_amostra=True)
                return

            # Batch MTP Estocástico Leviathan δ=0 (presence_penalty != 0 ou min_p == 0) sobre HIP Graphs!
            cap_cur = self._bucket_ctx_grafo(max_p_passo + 2) if self.usar_hip_graph else 0
            if cap_cur > 0:
                self._obter_ou_capturar_grafo_mtp_batch(B, T_spec, ctx_cap=cap_cur).replay()
                self._obter_ou_capturar_grafo_decode(
                    B, False, ctx_cap=cap_cur, T=T_spec, modo_spec_gdp=True, commit_greedy_spec=False,
                ).replay()
            else:
                self._mtp_batch_chain_em_buffers(B, T_spec, max_seq_len=max_p_passo)
                self._passo_decode_em_buffers(
                    B, False, max_seq_len=max_p_passo, T=T_spec,
                    modo_spec_gdp=True, commit_greedy_spec=False,
                )

            logits_blk = F.linear(self._buf_h_final[:M_spec], self.output_weight).float()
            if not torch.isfinite(logits_blk).all():
                raise RuntimeError("D-R32-1 numerical fault: non-finite logits in stochastic batch MTP")
            errs_chain = [int(x) for x in self._buf_mtp_chain_err[:B].tolist()]
            for b_e, ec in enumerate(errs_chain):
                if ec not in (0, 2):
                    raise RuntimeError(f"CABECA-PODA D-R32-1 fault in stochastic batch MTP slot={b_e} err={ec}")
            bloco_gpu = [int(x) for x in self._buf_tok_in[:M_spec].tolist()]

            na_list: list[int] = [1] * B
            emit_flat: list[int] = [0] * M_spec
            em_por_vaga: list[list[int]] = []
            pos_prevs: list[int] = []
            for b, trab in enumerate(ativos):
                base = b * T_spec
                pos_prevs.append(trab.pos_cur)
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
            self._atualizar_politica_t_lote_b5(B, T_spec, na_list)
            finalizados_est: list[_TrabalhoM5] = []
            for b, trab in enumerate(ativos):
                base = b * T_spec
                emit_b = em_por_vaga[b]
                n_acc_b = len(emit_b)
                trab.toks_acc_mtp = list(emit_b)
                trab.h_acc_mtp = self._buf_h_final[base : base + n_acc_b].clone()
                trab.pos_mtp_ini = pos_prevs[b]
                if self._publicar_passo_trabalho_m5(trab, emit_b, origem_lote):
                    finalizados_est.append(trab)
            for fin in finalizados_est:
                self._finalizar_trabalho_m5(fin, ativos)
            return

        # Caminho Batch T=1 (greedy, estocástico GPU PODA2 `T > 0 / min_p`, ou fallback exato `F.linear`)
        self._lote_em_mtp = False
        todos_greedy_poda = all(t.greedy_poda for t in ativos)
        todos_poda2_estoc_t1 = (not todos_greedy_poda) and all(self._elegivel_poda2_gpu_m5(t) for t in ativos)
        for b, trab in enumerate(ativos):
            self._buf_tok_to_req[b] = b
            p = min(trab.pos_cur, len(trab.paginas) * self.tam_pagina - 1)
            self._buf_meta_tok_host[b] = trab.gerados[-1]
            self._buf_meta_kv_host[b] = trab.paginas[p // self.tam_pagina] * self.tam_pagina + (p % self.tam_pagina)
            self._buf_meta_sl_host[b] = p + 1
        self._buf_tok_in[:B].copy_(self._buf_meta_tok_host[:B], non_blocking=True)
        self._buf_kv_slot_map[:B].copy_(self._buf_meta_kv_host[:B], non_blocking=True)
        self._buf_seq_lens[:B].copy_(self._buf_meta_sl_host[:B], non_blocking=True)
        if todos_poda2_estoc_t1:
            self._preencher_params_lote_gpu_m5(ativos)

        max_p = max(t.pos_cur for t in ativos) + 1
        cap_cur = self._bucket_ctx_grafo(max_p) if self.usar_hip_graph else 0
        if cap_cur > 0:
            self._obter_ou_capturar_grafo_decode(
                B, todos_greedy_poda, ctx_cap=cap_cur, T=1, modo_poda2_amostra=todos_poda2_estoc_t1,
            ).replay()
        else:
            self._passo_decode_em_buffers(
                B, todos_greedy_poda, max_seq_len=max_p, T=1, modo_poda2_amostra=todos_poda2_estoc_t1,
            )

        if todos_greedy_poda or todos_poda2_estoc_t1:
            pp = self._pp_prox
            self._pp_prox = 1 - pp
            self._buf_poda_host_pp[pp, :, :B].copy_(self._buf_poda_tok_err[:, :B], non_blocking=True)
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
                modo_poda2_amostra=todos_poda2_estoc_t1,
            )
            return

        logits_b = F.linear(self._buf_h_final[:B], self.output_weight).float()
        if not torch.isfinite(logits_b).all():
            raise RuntimeError("D-R32-1 numerical fault: non-finite logits in continuous batch lm_head")
        finalizados: list[_TrabalhoM5] = []
        for b, trab in enumerate(ativos):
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
                nxt = int(torch.argmax(l_b).item())
            else:
                p_b = self._probabilidades_de_logits(l_b, temperatura=trab.temperatura, top_p=trab.top_p, top_k=trab.top_k, min_p=trab.min_p)
                nxt = int(torch.multinomial(p_b, 1).item())
            if trab.usar_mtp:
                if trab.toks_acc_mtp and trab.h_acc_mtp is not None:
                    self._prefill_mtp_chunk(trab.toks_acc_mtp, trab.h_acc_mtp, trab.paginas, trab.pos_mtp_ini)
                trab.toks_acc_mtp = [nxt]
                trab.h_acc_mtp = self._buf_h_final[b : b + 1].clone()
                trab.pos_mtp_ini = pos_prev
            if self._publicar_passo_trabalho_m5(trab, [nxt], "none"):
                finalizados.append(trab)
        for fin in finalizados:
            self._finalizar_trabalho_m5(fin, ativos)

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
            while True:
                # 1) Aguarda trabalho quando completamente ocioso
                if not ativos and prefill_em_curso is None and self._voo_m5 is None:
                    with self._cond_escalonador:
                        while not self._fila_trabalhos and not self._fechado:
                            self._cond_escalonador.wait(timeout=0.2)
                        if self._fechado and not self._fila_trabalhos:
                            break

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
                with self._vaga_cond:
                    tem_vaga_livre = bool(self._vagas_livres)
                    max_pags_snap = len(self._paginas_livres) if ativos else None
                with self._cond_escalonador:
                    pausar_ext = self._pausar_overlap_externo > 0
                    tem_cand_admissivel = self._tem_candidato_admissivel_locked(
                        max_pags_snap,
                        ultrapassagens_topo,
                    )
                pode_admitir = (
                    prefill_em_curso is None
                    and tem_cand_admissivel
                    and tem_vaga_livre
                    and len(ativos) < self.vagas
                    and not pausar_ext
                    and not self._fechado
                )
                precisa_preempt = (
                    pausar_ext
                    or (
                        (prefill_em_curso is not None or pode_admitir)
                        and (not ativos or passos_desde_prefill >= PASSOS_DECODE_POR_CHUNK)
                    )
                )

                aguardar_pausa_ext = False
                aguardar_vaga_ext = False
                with self._lock:
                    # A7: relê `_pausar_overlap_externo` já dentro de `self._lock` para eliminar a janela TOCTOU
                    # entre `_entrar_secao_externa_exclusiva` (que checa `_voo_m5 is None` sob `_lock`) e o lançamento.
                    with self._cond_escalonador:
                        if self._pausar_overlap_externo > 0:
                            pausar_ext = True
                            precisa_preempt = True
                    # 3) Overlap Host-GPU duplo-buffer: se há passo em voo e nenhuma interrupção, relança N+1 antes de publicar N!
                    if self._voo_m5 is not None:
                        try:
                            relancou, _ = self._tentar_overlap_passo_seguinte_m5(
                                ativos,
                                pode_continuar_lote=(not precisa_preempt and not self._fechado),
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
                        if pausar_ext:
                            with self._cond_escalonador:
                                self._cond_escalonador.notify_all()
                            continue

                    if pausar_ext:
                        aguardar_pausa_ext = True
                    else:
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
                            with self._vaga_cond:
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

                        # Evita busy-spin se há trabalho aguardando vaga externa (`gerar_lote_ids`) sem ativos no escalonador
                        if not ativos and prefill_em_curso is None and self._voo_m5 is None:
                            with self._vaga_cond:
                                sem_vaga = not self._vagas_livres
                            if sem_vaga:
                                aguardar_vaga_ext = True

                        if not aguardar_vaga_ext:
                            # 5) Executa 1 chunk de prefill longo (8192 / _prefill_chunk_max ocioso; <= 2048 preemptivo quando há `ativos`)
                            if prefill_em_curso is not None and (not ativos or passos_desde_prefill >= PASSOS_DECODE_POR_CHUNK):
                                concluiu_pf = self._avancar_prefill_chunk_m5(prefill_em_curso, ativos)
                                if concluiu_pf:
                                    prefill_em_curso = None
                                passos_desde_prefill = 0
                                if not ativos:
                                    continue

                            # 6) Executa 1 passo de decode (`B = 1` ou Continuous Batching `B = 2..vagas`)
                            if ativos:
                                try:
                                    if len(ativos) == 1:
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

                # A17: toda espera de condição/vaga ocorre FORA de `self._lock` (sem reter o RLock durante o sono)
                if aguardar_pausa_ext:
                    with self._cond_escalonador:
                        self._cond_escalonador.notify_all()
                        if self._pausar_overlap_externo > 0 and not self._fechado:
                            self._cond_escalonador.wait(timeout=0.01)
                    continue
                if aguardar_vaga_ext:
                    with self._vaga_cond:
                        if not self._vagas_livres and not self._fechado:
                            self._vaga_cond.wait(timeout=0.01)
                    continue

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
            try:
                with self._vaga_cond:
                    self._vaga_cond.notify_all()
            except Exception:
                pass

    def gerar_streaming_requisicao(
        self,
        requisicao: dict[str, Any],
        *,
        midias: Any | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Processa uma requisição NDJSON do `worker_daemon.py` emitindo deltas incrementais em tempo real.

        @param requisicao Dicionário IPC (`mensagens` ou `ids_entrada`, `sistema`, `prefixo_forcado`,
               `max_tokens`, `temperatura`, `stop`/`parar`, `ferramentas`, etc.).
        @param midias Lista opcional de mídias; recusada com `pedido_invalido=True` (modelo texto-puro, A26).
        @return Iterador de eventos `{tipo: 'inicio'|'raciocinio'|'texto'|'chamada'|'fim'|'erro', ...}`.
        @llmdoc Emite motivos exclusivamente no contrato `MOTIVOS_FIM` (`fim_turno`, `max_tokens`, `parada`, `chamada`),
                decodifica UTF-8 com segurança via `_decodificar_seguro_utf8` (A17), parseia chamadas nativas
                Tekken (`[TOOL_CALLS]`, `[CALL_ID]`, `[ARGS]`, A14) e preserva métricas reais em `parada` (A18).
        """
        midias_req = midias if midias is not None else (requisicao.get("midias") or None)
        if midias_req:
            yield {
                "tipo": "erro",
                "mensagem": "Mistral5-Flash-422B does not support multimodal media inputs",
                "pedido_invalido": True,
            }
            return

        sistema = str(requisicao.get("sistema") or "")
        prefixo_forcado = str(requisicao.get("prefixo_forcado") or "")

        try:
            if "ids_entrada" in requisicao and requisicao["ids_entrada"]:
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
                )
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
        id_fim_think = self.tokenizador._especial_por_str.get("[/THINK]", ID_FIM_PENSAR_TEKKEN)
        id_tool_calls = self.tokenizador._especial_por_str.get("[TOOL_CALLS]", ID_CHAMADA_FERR_TEKKEN)
        id_call_id = self.tokenizador._especial_por_str.get("[CALL_ID]", ID_CALL_ID_TEKKEN)
        id_args = self.tokenizador._especial_por_str.get("[ARGS]", ID_ARGS_TEKKEN)
        id_eos = self.tokenizador.eos_token_id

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
        usar_escalonador = (
            getattr(self, "_thread_escalonador", None) is not None
            and "_gerar_ids_iter" not in self.__dict__
        )
        if usar_escalonador:
            gen = self._submeter_trabalho_streaming(
                ids_in, max_tokens=max_tokens, temperatura=temperatura,
                top_p=top_p, top_k=top_k, min_p=min_p, presence_penalty=presence_penalty,
                modo_spec=modo_spec_req,
            )
        else:
            gen = self._gerar_ids_iter(
                ids_in, max_tokens=max_tokens, temperatura=temperatura,
                top_p=top_p, top_k=top_k, min_p=min_p, presence_penalty=presence_penalty,
                modo_spec=modo_spec_req,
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
                if ev["tipo"] == "fase":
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
                getattr(self, "_num_paginas_kv", self._metricas_radix.get("paginas_totais", paginas_livres))
            )
            tam_pag = int(getattr(self, "tam_pagina", TAMANHO_PAGINA_KV_M5))
            pags_reserv = 1 if getattr(self, "_alocador_paginas", None) is not None else 0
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

            cache_t2 = getattr(self, "_cache_tier2", None)
            m_t2: dict[str, Any] | None = None
            if cache_t2 is not None:
                m_t2 = cache_t2.metricas()
                metricas_base["radix_bytes"] = int(m_t2.get("bytes_usados", 0))
                metricas_base["radix_max_bytes"] = int(m_t2.get("orcamento_bytes", 0))
                metricas_base["radix_entradas"] = int(m_t2.get("entradas", 0))
                res = dict(metricas_base)
                res["tier2"] = m_t2
            else:
                metricas_base["radix_bytes"] = int(getattr(self, "_radix_bytes_atuais", 0))
                metricas_base["radix_max_bytes"] = int(getattr(self, "_radix_max_bytes", 0))
                metricas_base["radix_entradas"] = len(getattr(self, "_radix_prefixos", {}))
                res = dict(metricas_base)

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
            aloc = getattr(self, "_alocador_paginas", None)
            if aloc is not None:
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
                (limpa Tier-2, grafos HIP e workspace WY mesmo após `_fechado=True` por erro fatal do escalonador).
        """
        with self._vaga_cond:
            if getattr(self, "_recursos_limpos", False):
                return
            self._recursos_limpos = True
            self._fechado = True
            self._vaga_cond.notify_all()
        cond_esc = getattr(self, "_cond_escalonador", None)
        if cond_esc is not None:
            with cond_esc:
                cond_esc.notify_all()
        th = getattr(self, "_thread_escalonador", None)
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=5.0)
        cache_t2 = getattr(self, "_cache_tier2", None)
        if cache_t2 is not None:
            cache_t2.limpar()
        with self._lock:
            self._grafos_decode.clear()
            self._buf_gdp_wy_ws = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
