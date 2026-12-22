"""Prefill matricial de alta vazão para MI300X (`gfx942`) operando direto sobre os pesos HBM3 + PLE RAM.

Responsabilidades:
- Executar o prefill completo de `Qwen3.8-Flash-Next-FP8` em blocos matriciais (`CHUNK=1024..2048`) usando
  PyTorch/ROCm 10.2 puro sobre os **mesmos** tensores residentes na HBM3 (`pesos_gpu`) e a **mesma** tabela PLE
  na RAM do host (`tabela_ple_u8`), sem qualquer dependência de ATOM, aiter ou duplicação permanente de pesos.
- Popular exatamente os mesmos pools de estado consumidos pelos kernels nativos HIP Graph Occ=4 (`flash_decode.so` / `qwen4_decode.so`):
  - 12 camadas QSA target (`k_cache`, `v_cache`, `raw_key_cache`, `compressed_key_cache`);
  - 36 camadas GDN (`conv.pool` [S, 10240, 6] e `replayssm.ckpt` [S, 48, 128, 128] FP32 com `write_pos=0`);
  - Camada 1 PLE (`ple_ngram_state` [S, cap_ng] e `ple_conv_state` [S, 10240, cap_cv]);
  - Camada 0 do draft MTP (`draft::model.layers.0.self_attn.{k,v,raw,compressed}_cache`) + geração dos 3
    tokens iniciais de especulação `[d1, d2, d3]`.
- Suportar continuação incremental (`inicio_pos > 0`) a partir de estados vivos no slot (inclusive reconstruindo
  `S` a partir de `ckpt + buf_k/u/g[:write_pos]` quando o slot veio de passos de decode).

@package megakernel.runtime
@llmdoc Prefill matricial 100% autocontido (zero ATOM, zero aiter, zero SHA gate).
        Fórmulas conferidas linha a linha contra `native/gfx942/{hc_residual_rapido_r72.h, corpos_g1_r73.h,
        corpos_g2_r84.h, operacoes.h, operacoes_ple.h, qsa_pooling_unico.h, router.h, shared_expert.h,
        saida_composta.h}`.
"""

from __future__ import annotations

import base64
import contextlib
import ctypes
import hashlib
import json
import logging
import math
import os
import re
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from redline.engine.gpu_arch import detectar_alvo_gpu, fp8_hardware_eh_fnuz, pasta_core_padrao_gpu
from redline.engine.vision_tower import (
    ConfigVisaoQwen,
    MidiaProcessada,
    PreprocessadorMultimodalQwen,
    TorreVisualQwenMI300,
    calcular_posicoes_mrope_3d,
    expandir_tokens_midia,
    hash_midias_blake2b,
    mesclar_embeddings_multimodais,
    montar_cos_sin_mrope_3d,
)


NUM_CAMADAS_QWEN38 = 48
CAMADAS_QSA_QWEN38 = tuple(range(3, NUM_CAMADAS_QWEN38, 4))
CAMADAS_GDN_QWEN38 = tuple(i for i in range(NUM_CAMADAS_QWEN38) if i not in CAMADAS_QSA_QWEN38)
EXPERTS_QWEN38 = 512
TOPK_MOE_QWEN38 = 10
INTERMEDIARIO_MOE = 640
OCULTO_QWEN38 = 2560
HC_RAMOS = 4
EOS_PLE = 248044
PAGINA_QSA = 16
RATIO_QSA = 4
PAGINA_COMPRIMIDA_QSA = 4
BUDGET_QSA_GRUPOS = 512  # 512 * 4 = 2048 tokens selecionados pelo indexer QSA
CHUNK_GDN_WY = 64
BLOCO_EXPERTS_BMM = 64
LIMIAR_EXPERT_QUENTE = 96
CHUNK_PREFILL_PADRAO = 16384
LIMIAR_QSA_FLASH_CAUSAL = BUDGET_QSA_GRUPOS * RATIO_QSA  # 512 * 4 = 2048 (budget exato QSA; paridade com decode nativo)
PREFILL_AUX_ABI_MINIMA = 5
PREFILL_AUX_ABI_VERSAO = 7
ENV_QSA_DESACOPLAR_MALL = "PREFILL_QSA_DESACOPLAR_MALL"
ENV_QSA_FUNDIR_QKV_IDX = "PREFILL_QSA_FUNDIR_QKV_IDX"
ENV_HC_FUNDIR_DOWN_INJECT = "PREFILL_HC_FUNDIR_DOWN_INJECT"
ENV_PREAQUECER_ROCPRIM = "PREFILL_PREAQUECER_ROCPRIM"

_LIB_PREFILL_AUX: Any | None = None
_LIB_PREFILL_AUX_ORIGEM: Path | None = None
_LIB_PREFILL_AUX_ALVO: str | None = None
_FN_UNSHUFFLE_DEQUANT: Any | None = None
_AUX_TENTADO: bool = False
_SCRATCH_W13_BF16: Any | None = None
_SCRATCH_W2_BF16: Any | None = None
_SCRATCH_MOE_HIP: dict[str, Any] = {}
_ROCPRIM_PREAQUECIDO_DEVICES: set[str] = set()
_LOGGER = logging.getLogger(__name__)
_CACHE_W_QKV_IDX: dict[
    tuple[Any, ...],
    tuple[Any, Any, int, int, Any, object, weakref.finalize, weakref.finalize],
] = {}
_CACHE_PESO_BF16_PEQUENO: dict[
    tuple[int, str],
    tuple[Any, int, Any, object, weakref.finalize],
] = {}
_RECUSAS_CACHE_W_QKV_IDX_INFERENCIA: int = 0
_AVISO_RECUSA_CACHE_W_QKV_IDX_EMITIDO: bool = False
_ULTIMO_H_ALVO_POR_SLOT: dict[int, tuple[int, int, bytes, bytes, Any]] = {}


def _digest_midia_cache_h(
    inputs_embeds: Any,
    digest_midia: bytes | None,
    faixas_midias: Sequence[tuple[int, int, bytes]],
    ate_pos: int,
    total_prompt: int,
    *,
    inputs_embeds_offset: int = 0,
) -> bytes | None:
    """Calcula o digest de mídia determinístico para validação do cache `_ULTIMO_H_ALVO_POR_SLOT`.

    @param inputs_embeds Tensor opcional `[total_prompt, H]` (ou apenas cauda quando `inputs_embeds_offset > 0`).
    @param digest_midia Digest BLAKE2b opcional das mídias do prompt completo.
    @param faixas_midias Faixas `(pos_ini, pos_fim, registro_blake2b)` das mídias no prompt.
    @param ate_pos Prefixo `[:ate_pos]` a validar (`inicio_pos` na leitura, `total_prompt` na gravação).
    @param total_prompt Comprimento total do prompt.
    @param inputs_embeds_offset Deslocamento inicial do tensor `inputs_embeds` no prompt completo (`0` = integral).
    @return Bytes do digest (`b""` em texto puro) ou `None` quando o corte cai no meio de uma mídia ou não há
            como comprovar a identidade multimodal com segurança (ex.: `inputs_embeds_offset > 0` sem `faixas_midias`/`digest_midia`).
    @llmdoc Impede reuso cruzado de `h_alvo` entre prompts com mesmos placeholders `<|image_pad|>` mas mídias distintas.
    """
    if faixas_midias:
        return digest_midias_ate(faixas_midias, ate_pos, digest_fallback=digest_midia or b"")
    if digest_midia:
        # Sem faixas individuais, o digest só é válido no comprimento integral (ou se não houver corte parcial).
        return bytes(digest_midia) if ate_pos == total_prompt else None
    if inputs_embeds is not None:
        if int(inputs_embeds_offset) > 0:
            # Modo tail-only sem `faixas_midias`/`digest_midia`: fail-closed para nunca gravar/ler como texto puro (`b""`).
            return None
        # Chamador passou `inputs_embeds` integral sem `faixas_midias`/`digest_midia`: gera digest dos bytes do prefixo.
        try:
            import torch as _t

            fatia = inputs_embeds[:ate_pos].detach().cpu().contiguous()
            u8 = fatia.view(_t.uint8).numpy().tobytes()
            return hashlib.blake2b(u8, digest_size=16).digest()
        except Exception:
            return None
    return b""


def preaquecer_roteamento_moe_prefill(
    torch: Any,
    device: Any,
    *,
    tamanhos_l: Sequence[int] = (4096, 8192, CHUNK_PREFILL_PADRAO),
    aquecer_gemm_bf16: bool = True,
) -> bool:
    """Preaquece kernels rocPRIM (`topk`/`argsort`/`bincount`/`cumsum`) e code objects Tensile BF16 do prefill longo.

    @param torch Módulo PyTorch ativo.
    @param device Dispositivo destino (`cuda:N` / `torch.device`). No-op em CPU.
    @param tamanhos_l Comprimentos de chunk `L` a aquecer para evitar JIT/carga fria no 1º prefill longo (64k/128k).
    @param aquecer_gemm_bf16 Quando `True`, aquece também as formas `F.linear` BF16 predominantes dos chunks `8192` e
                             `16384` (eliminando pausas frias de Tensile e expansões `hipMalloc` do caching allocator).
    @return `True` se o preaquecimento foi executado nesta chamada; `False` se já estava aquecido, desabilitado por env
            (`PREFILL_PREAQUECER_ROCPRIM=0`) ou em dispositivo não-CUDA.
    @llmdoc Elimina a anomalia de `gap_inter = 1.950 ms` (21 pausas no 1º prefill 64k do Flash-Next), causada porque
            o startup do Flash-Next aquecia apenas `L=64`, deixando `rocprim` (`~1,81 s`), code objects Tensile de
            `M=8192/16384` e segmentos do caching allocator frios até o primeiro prompt longo. Idempotente por dispositivo.
    """
    if not _flag_env_ativa(ENV_PREAQUECER_ROCPRIM, padrao=True):
        return False
    tipo_dev = getattr(device, "type", None)
    chave_dev = str(device)
    if tipo_dev is None:
        eh_cuda = chave_dev.startswith("cuda")
    else:
        eh_cuda = str(tipo_dev) == "cuda"
    if not eh_cuda:
        return False
    if chave_dev in _ROCPRIM_PREAQUECIDO_DEVICES:
        return False

    try:
        with torch.no_grad():
            for l_warm in tamanhos_l:
                l_int = int(l_warm)
                if l_int <= 0:
                    continue
                logits = torch.zeros((l_int, EXPERTS_QWEN38), dtype=torch.float32, device=device)
                _, topk_ids = torch.topk(logits, k=TOPK_MOE_QWEN38, dim=-1, largest=True, sorted=True)
                flat_e = topk_ids.reshape(-1)
                _ = torch.argsort(flat_e, stable=False)
                cnts = torch.bincount(flat_e, minlength=EXPERTS_QWEN38)
                _ = torch.cumsum(cnts, dim=0)
                del logits, topk_ids, flat_e, cnts

            if aquecer_gemm_bf16:
                F_nn = torch.nn.functional
                for m_gemm in (8192, CHUNK_PREFILL_PADRAO):
                    x_2560 = torch.zeros((m_gemm, OCULTO_QWEN38), dtype=torch.bfloat16, device=device)
                    for n_out in (
                        EXPERTS_QWEN38 + 1,
                        640,
                        2 * INTERMEDIARIO_MOE,
                        OCULTO_QWEN38,
                        7168,
                        13312,
                        16480,
                    ):
                        w_tmp = torch.zeros((n_out, OCULTO_QWEN38), dtype=torch.bfloat16, device=device)
                        _ = F_nn.linear(x_2560, w_tmp)
                        del w_tmp
                    del x_2560
                    for k_in in (INTERMEDIARIO_MOE, 6144):
                        x_k = torch.zeros((m_gemm, k_in), dtype=torch.bfloat16, device=device)
                        w_k = torch.zeros((OCULTO_QWEN38, k_in), dtype=torch.bfloat16, device=device)
                        _ = F_nn.linear(x_k, w_k)
                        del x_k, w_k
                    x_hc = torch.zeros((m_gemm, HC_RAMOS * OCULTO_QWEN38), dtype=torch.bfloat16, device=device)
                    w_hc_down = torch.zeros((324, HC_RAMOS * OCULTO_QWEN38), dtype=torch.bfloat16, device=device)
                    _ = F_nn.linear(x_hc, w_hc_down)
                    del x_hc, w_hc_down
                    x_hc_up = torch.zeros((m_gemm, 320), dtype=torch.bfloat16, device=device)
                    w_hc_up = torch.zeros((HC_RAMOS * OCULTO_QWEN38, 320), dtype=torch.bfloat16, device=device)
                    _ = F_nn.linear(x_hc_up, w_hc_up)
                    del x_hc_up, w_hc_up
    except Exception as exc:
        _LOGGER.warning("Non-fatal failure while prewarming prefill MoE/GEMM routing on %s: %s", chave_dev, exc)
        return False

    _ROCPRIM_PREAQUECIDO_DEVICES.add(chave_dev)
    return True


def _digest_tokens(tokens: list[int]) -> bytes:
    """Calcula digest determinístico de 16 bytes de uma sequência de IDs de token."""
    return hashlib.blake2b(np.asarray(tokens, dtype=np.int64).tobytes(), digest_size=16).digest()


def _flag_env_ativa(nome: str, padrao: bool = True) -> bool:
    """Lê uma variável de ambiente booleana de otimização para A/B limpo em silício.

    @param nome Nome da variável de ambiente (ex.: `PREFILL_QSA_DESACOPLAR_MALL`).
    @param padrao Valor retornado quando a variável está ausente ou vazia.
    @return `True` se habilitada; `False` se igual a `0`, `false`, `off`, `no`, `nao` ou `não`.
    @llmdoc Avaliada dinamicamente em tempo de chamada para permitir A/B e testes sem recarregar o módulo.
    """
    bruto = os.environ.get(nome)
    if bruto is None:
        return padrao
    limpo = bruto.strip().lower()
    if not limpo:
        return padrao
    return limpo not in {"0", "false", "nao", "não", "off", "no"}


def _garantir_contiguo(tensor: Any) -> Any:
    """Retorna o tensor sem cópia quando já é contíguo, ou sua versão contígua caso contrário.

    @param tensor Tensor PyTorch de entrada.
    @return O próprio `tensor` se `tensor.is_contiguous()`, senão `tensor.contiguous()`.
    @llmdoc Evita chamadas redundantes de `.contiguous()` no caminho quente preservando `data_ptr()` contíguo
            exigido pelos kernels HIP.
    """
    return tensor if tensor.is_contiguous() else tensor.contiguous()


def _garantir_bf16_contiguo(torch: Any, tensor: Any) -> Any:
    """Retorna o tensor sem cópia quando já é `bfloat16` contíguo, convertendo apenas quando necessário.

    @param torch Módulo torch.
    @param tensor Tensor PyTorch de entrada.
    @return Tensor `torch.bfloat16` contíguo pronto para passagem via `data_ptr()` a kernels HIP.
    @llmdoc Centraliza a guarda de dtype + contiguidade evitando ramificações repetidas em QSA/GDN/MoE.
    """
    if tensor.dtype == torch.bfloat16 and tensor.is_contiguous():
        return tensor
    return tensor.to(dtype=torch.bfloat16).contiguous()


def _evict_peso_bf16_pequeno(chave: tuple[int, str], sentinela: object) -> None:
    """Remove entrada de `_CACHE_PESO_BF16_PEQUENO` na coleta do tensor de origem."""
    atual = _CACHE_PESO_BF16_PEQUENO.get(chave)
    if atual is not None and atual[3] is sentinela:
        removida = _CACHE_PESO_BF16_PEQUENO.pop(chave, None)
        if removida is not None:
            removida[4].detach()


def _obter_peso_bf16_pequeno_cache(torch: Any, tensor: Any) -> Any:
    """Converte tensores pequenos (`<= 4096` elementos, ex.: `A_log`/`dt_bias` `[48]`) para BF16 1× por versão.

    @param torch Módulo torch.
    @param tensor Peso pequeno (F32 ou BF16) residente no dispositivo.
    @return Tensor `torch.bfloat16` contíguo (zero-copy se já BF16 contíguo, ou cópia em cache por `_version`).
    @llmdoc Evita ~1.152 lançamentos PyTorch de conversão F32->BF16 por prefill 128k (36 camadas GDN × 2 vetores × 16
            chunks) com custo total de apenas ~6,9 KiB em HBM3 e liberação automática via `weakref.finalize`.
    """
    if tensor.dtype == torch.bfloat16 and tensor.is_contiguous():
        return tensor
    if int(tensor.numel()) > 4096:
        return tensor.to(dtype=torch.bfloat16).contiguous()
    versao = _versao_tensor_segura(tensor)
    if versao is None:
        return tensor.to(dtype=torch.bfloat16).contiguous()
    chave = (id(tensor), str(tensor.device))
    entrada = _CACHE_PESO_BF16_PEQUENO.get(chave)
    if entrada is not None:
        ref_t, ver_cache, bf_cache, _, fin_t = entrada
        if ref_t() is tensor and ver_cache == versao:
            return bf_cache
        fin_t.detach()
        _CACHE_PESO_BF16_PEQUENO.pop(chave, None)
    bf_conv = tensor.to(dtype=torch.bfloat16).contiguous()
    sentinela = object()
    try:
        ref_t = weakref.ref(tensor)
        fin_t = weakref.finalize(tensor, _evict_peso_bf16_pequeno, chave, sentinela)
    except TypeError:
        return bf_conv
    _CACHE_PESO_BF16_PEQUENO[chave] = (ref_t, versao, bf_conv, sentinela, fin_t)
    return bf_conv


def _versao_tensor_segura(tensor: Any) -> int | None:
    """Obtém `tensor._version` de forma segura, retornando `None` para tensores sem versionamento.

    @param tensor Tensor PyTorch de entrada.
    @return Contador inteiro `_version`, ou `None` quando `tensor.is_inference()` é verdadeiro ou `_version` é indisponível.
    @llmdoc Protege `_obter_w_qkv_idx_cache` contra `RuntimeError` (tensores de `torch.inference_mode()`) e
            `AttributeError` (objetos/wrappers sem `_version`), permitindo recuo limpo e observável para o caminho
            de duas GEMMs sem fusão.
    """
    fn_inf = getattr(tensor, "is_inference", None)
    if callable(fn_inf) and fn_inf():
        return None
    try:
        return int(tensor._version)
    except (RuntimeError, AttributeError):
        return None


def _evict_w_qkv_idx_cache(chave: tuple[Any, ...], sentinela: object) -> None:
    """Remove a entrada `chave` de `_CACHE_W_QKV_IDX` se ainda pertencer à mesma `sentinela`.

    @param chave Chave da entrada em `_CACHE_W_QKV_IDX`.
    @param sentinela Objeto identificador único criado na inserção da entrada (sem reter `w_cat`).
    @llmdoc Callback de `weakref.finalize` registrado em `w_qkv` e `w_idx` para liberar `w_cat` (~885 MiB em 13
            camadas QSA) imediatamente na coleta de qualquer um dos pesos de origem, desanexando também o
            finalizer irmão para evitar acúmulo no registro global de `weakref.finalize`.
    """
    atual = _CACHE_W_QKV_IDX.get(chave)
    if atual is not None and atual[5] is sentinela:
        removida = _CACHE_W_QKV_IDX.pop(chave, None)
        if removida is not None:
            removida[6].detach()
            removida[7].detach()


def _obter_w_qkv_idx_cache(torch: Any, w_qkv: Any, w_idx: Any, *, contexto: str = "") -> Any | None:
    """Retorna `torch.cat([w_qkv, w_idx], dim=0)` pré-concatenado 1× em cache (nunca por chunk), ou `None` sem suporte.

    @param torch Módulo torch.
    @param w_qkv Peso `qkv_proj.weight` (`[13312, 2560]` BF16 no Flash-Next).
    @param w_idx Peso `indexer.index_qk_proj.weight` (`[640, 2560]` BF16 no Flash-Next).
    @param contexto Identificador opcional (ex.: `prefixo_camada`) incluído no aviso de recuo.
    @return Tensor `[N_qkv + N_idx, K]` contíguo residente no mesmo dispositivo/dtype, ou `None` se algum peso for
            tensor de inferência/sem `_version` (incrementando `_RECUSAS_CACHE_W_QKV_IDX_INFERENCIA` e emitindo
            aviso explícito 1× por processo antes de recuar para duas GEMMs separadas).
    @llmdoc Usa `weakref.ref`, `weakref.finalize` (com `.detach()` explícito na purga/evicção para zero acúmulo em
            `.copy_()` repetidos), snapshot `list(_CACHE_W_QKV_IDX.items())` imune a mutação por GC durante iteração
            e contadores `_version` evitando colisão por reciclagem de endereço e leitura obsoleta. Usado apenas
            quando `PREFILL_QSA_FUNDIR_QKV_IDX=1`.
    """
    ver_qkv = _versao_tensor_segura(w_qkv)
    ver_idx = _versao_tensor_segura(w_idx)
    if ver_qkv is None or ver_idx is None:
        global _RECUSAS_CACHE_W_QKV_IDX_INFERENCIA, _AVISO_RECUSA_CACHE_W_QKV_IDX_EMITIDO
        _RECUSAS_CACHE_W_QKV_IDX_INFERENCIA += 1
        if not _AVISO_RECUSA_CACHE_W_QKV_IDX_EMITIDO:
            _AVISO_RECUSA_CACHE_W_QKV_IDX_EMITIDO = True
            sufixo_ctx = f" (layer={contexto})" if contexto else ""
            _LOGGER.warning(
                "%s=1 rejected for unversioned weights (inference tensor or missing _version)%s: "
                "falling back to 2 separate GEMMs (qkv_proj + index_qk_proj).",
                ENV_QSA_FUNDIR_QKV_IDX,
                sufixo_ctx,
            )
        return None
    chave = (
        int(w_qkv.data_ptr()),
        int(w_idx.data_ptr()),
        tuple(int(d) for d in w_qkv.shape),
        tuple(int(d) for d in w_idx.shape),
        w_qkv.dtype,
        str(w_qkv.device),
        ver_qkv,
        ver_idx,
    )
    entrada = _CACHE_W_QKV_IDX.get(chave)
    if entrada is not None:
        ref_qkv, ref_idx, vq, vi, w_cat, _, _, _ = entrada
        if ref_qkv() is w_qkv and ref_idx() is w_idx and vq == ver_qkv and vi == ver_idx:
            return w_cat
    # Limpa entradas coletadas ou invalidadas por mutação in-place (`.copy_()`) sobre snapshot estável.
    obsoletas = [
        k
        for k, (rq, ri, vq, vi, _, _, _, _) in list(_CACHE_W_QKV_IDX.items())
        if (
            rq() is None
            or ri() is None
            or (rq() is w_qkv and ri() is w_idx and (vq != ver_qkv or vi != ver_idx))
        )
    ]
    for k in obsoletas:
        removida = _CACHE_W_QKV_IDX.pop(k, None)
        if removida is not None:
            removida[6].detach()
            removida[7].detach()
    substituida = _CACHE_W_QKV_IDX.pop(chave, None)
    if substituida is not None:
        substituida[6].detach()
        substituida[7].detach()
    w_cat = _garantir_contiguo(torch.cat([w_qkv, w_idx], dim=0))
    sentinela = object()
    fin_qkv = weakref.finalize(w_qkv, _evict_w_qkv_idx_cache, chave, sentinela)
    fin_idx = weakref.finalize(w_idx, _evict_w_qkv_idx_cache, chave, sentinela)
    _CACHE_W_QKV_IDX[chave] = (
        weakref.ref(w_qkv),
        weakref.ref(w_idx),
        ver_qkv,
        ver_idx,
        w_cat,
        sentinela,
        fin_qkv,
        fin_idx,
    )
    return w_cat


@dataclass(frozen=True)
class EntradaMultimodalPreparada:
    """Resultado imutável do pré-processamento CPU de mídias, expansão de IDs e 3D M-RoPE.

    @llmdoc Compartilhado entre `MotorStandaloneMI300` (Flash-Next) e `MotorQwen4MI300` (Qwen4-35B-A3B).
            `prompt_ids` já contém os marcadores de PDF expandidos em `N` blocos por página e cada
            `<|image_pad|>`/`<|video_pad|>` expandido pela contagem comprimida de tokens visuais;
            `pos_mrope_3d` tem shape `[3, len(prompt_ids)]` (`int64`), `digest_midia` identifica todas
            as mídias do prompt completo e `faixas_midias` registra `(inicio, fim_exclusivo, registro_bytes)`
            para calcular o digest exato de qualquer prefixo `[0, pos)` sem invalidar o cache ao anexar
            novas imagens em turnos seguintes.
    """

    prompt_ids: list[int]
    pos_mrope_3d: np.ndarray
    mrope_delta: int
    digest_midia: bytes
    midias_imagens: tuple[MidiaProcessada, ...]
    midias_videos: tuple[MidiaProcessada, ...]
    faixas_midias: tuple[tuple[int, int, bytes], ...] = ()


def _serializar_registro_midia_blake2b(item: MidiaProcessada) -> bytes:
    """Serializa uma `MidiaProcessada` no formato exato de `hash_midias_blake2b` (sem reter arrays de pixels).

    @param item Instância `MidiaProcessada` contendo `tipo`, `grid_thw` e `digest_blake2b`.
    @return Bytes canônicos (~45 B) correspondentes ao bloco da mídia dentro de `hash_midias_blake2b`.
    @llmdoc Permite recompor `hash_midias_blake2b(midias[:k])` em O(k) apenas a partir de `faixas_midias`,
            garantindo igualdade bit a bit entre `digest_midias_ate(faixas, len(prompt))` e `digest_midia`.
    """
    tipo_b = item.tipo.encode("utf-8")
    partes = [
        b"M",
        len(tipo_b).to_bytes(4, "little"),
        tipo_b,
    ]
    for dim in item.grid_thw:
        partes.append(int(dim).to_bytes(8, "little", signed=False))
    partes.append(len(item.digest_blake2b).to_bytes(4, "little"))
    partes.append(item.digest_blake2b)
    return b"".join(partes)


def _calcular_faixas_midias_expandidas(
    ids_com_paginas: Sequence[int],
    midias_imagens: Sequence[MidiaProcessada],
    midias_videos: Sequence[MidiaProcessada],
    cfg: ConfigVisaoQwen,
) -> tuple[tuple[int, int, bytes], ...]:
    """Mapeia cada mídia expandida em `prompt_ids_exp` para `(pos_inicio, pos_fim_exclusivo, registro_blake2b)`.

    @param ids_com_paginas IDs após `expandir_marcadores_pdf_em_ids` (1 placeholder por imagem/página ou vídeo).
    @param midias_imagens Sequência ordenada de `MidiaProcessada` de imagens/páginas de PDF.
    @param midias_videos Sequência ordenada de `MidiaProcessada` de vídeos.
    @param cfg Configuração visual `ConfigVisaoQwen`.
    @return Tupla ordenada e disjunta de `(pos_inicio, pos_fim_exclusivo, registro_blake2b)` em coordenadas
            exatas de `prompt_ids_exp`.
    @llmdoc Espelha a expansão de `expandir_tokens_midia` para associar cada bloco de `<|image_pad|>` /
            `<|video_pad|>` ao seu intervalo exato no prompt expandido.
    """
    unidade = cfg.unidade_merge
    img_id = int(cfg.image_token_id)
    vid_id = int(cfg.video_token_id)
    ids_arr = np.asarray(ids_com_paginas, dtype=np.int64).reshape(-1)
    pos_vis = np.flatnonzero((ids_arr == img_id) | (ids_arr == vid_id))
    if pos_vis.size == 0:
        return ()

    idx_img = 0
    idx_vid = 0
    cursor_in = 0
    cursor_out = 0
    faixas: list[tuple[int, int, bytes]] = []
    for pos_np in pos_vis.tolist():
        cursor_out += pos_np - cursor_in
        tid = int(ids_arr[pos_np])
        if tid == img_id:
            m = midias_imagens[idx_img]
            idx_img += 1
        else:
            m = midias_videos[idx_vid]
            idx_vid += 1
        t_g, h_g, w_g = m.grid_thw
        n_toks = (int(t_g) * int(h_g) * int(w_g)) // unidade
        faixas.append((cursor_out, cursor_out + n_toks, _serializar_registro_midia_blake2b(m)))
        cursor_out += n_toks
        cursor_in = pos_np + 1
    return tuple(faixas)


def selecionar_midias_cauda_prefill(
    prompt_ids_expandidos: Sequence[int],
    inicio_pos: int,
    midias_imagens: Sequence[MidiaProcessada],
    midias_videos: Sequence[MidiaProcessada],
    cfg: ConfigVisaoQwen,
) -> tuple[tuple[MidiaProcessada, ...], tuple[MidiaProcessada, ...]]:
    """Seleciona exclusivamente as mídias localizadas em `[inicio_pos, len(prompt_ids_expandidos))`.

    @param prompt_ids_expandidos Sequência expandida completa de tokens do prompt.
    @param inicio_pos Quantidade de tokens reaproveitados do prefixo (`0 <= inicio_pos <= len(prompt_ids_expandidos)`).
    @param midias_imagens Sequência ordenada completa de `MidiaProcessada` de imagens/páginas de PDF.
    @param midias_videos Sequência ordenada completa de `MidiaProcessada` de vídeos.
    @param cfg Configuração visual `ConfigVisaoQwen`.
    @return Tupla `(imagens_cauda, videos_cauda)` contendo apenas as mídias que pertencem à cauda `[inicio_pos:]`.
    @throws ValueError Se `inicio_pos` cortar uma mídia ao meio ou se a contagem de placeholders antes de
            `inicio_pos` divergir das contagens `num_tokens_llm` acumuladas.
    @llmdoc Evita re-executar a torre visual ViT na GPU em imagens/vídeos históricos já presentes no KV cache
            reaproveitado e permite alocar `inputs_embeds` apenas para a cauda `[inicio_pos:]` (economia de
            centenas de MiB de HBM3 e de múltiplos passes ViT em conversas longas multimodais, 0-ULP idêntico).
    """
    pos = int(inicio_pos)
    if pos <= 0:
        return tuple(midias_imagens), tuple(midias_videos)
    if pos >= len(prompt_ids_expandidos):
        return (), ()

    prefixo_arr = np.asarray(prompt_ids_expandidos[:pos], dtype=np.int64)
    n_img_antes = int(np.count_nonzero(prefixo_arr == int(cfg.image_token_id)))
    n_vid_antes = int(np.count_nonzero(prefixo_arr == int(cfg.video_token_id)))

    def _fatiar(
        lista: Sequence[MidiaProcessada],
        tokens_antes: int,
        rotulo: str,
    ) -> tuple[MidiaProcessada, ...]:
        if tokens_antes == 0:
            return tuple(lista)
        acum = 0
        for idx, m in enumerate(lista):
            acum += int(m.num_tokens_llm)
            if acum == tokens_antes:
                return tuple(lista[idx + 1 :])
            if acum > tokens_antes:
                raise ValueError(
                    f"inicio_pos={pos} splits {rotulo} media #{idx} in the middle "
                    f"(tokens_antes={tokens_antes}, accumulated={acum})"
                )
        raise ValueError(
            f"Prefix [0:{pos}) contains {tokens_antes} {rotulo} tokens, above the total ({acum}) in midias"
        )

    return (
        _fatiar(midias_imagens, n_img_antes, "image"),
        _fatiar(midias_videos, n_vid_antes, "video"),
    )


def digest_midias_ate(
    faixas_midias: Sequence[tuple[int, int, bytes]],
    pos_tokens: int,
    digest_fallback: bytes = b"",
) -> bytes | None:
    """Calcula o digest BLAKE2b-16 das mídias contidas estritamente no prefixo `[0, pos_tokens)`.

    @param faixas_midias Tupla ordenada de `(pos_inicio, pos_fim_exclusivo, registro_blake2b)`.
    @param pos_tokens Comprimento do prefixo candidato (`>= 0`).
    @param digest_fallback Digest global retornado quando `faixas_midias` estiver vazia (compatibilidade com
           chamadores/testes sintéticos que preenchem apenas `digest_midia`).
    @return `b""` se o prefixo `[0, pos_tokens)` for texto puro (nenhuma mídia antes de `pos_tokens`);
            digest BLAKE2b de 16 bytes idêntico a `hash_midias_blake2b` das mídias em `[0, pos_tokens)`;
            ou `None` se `pos_tokens` cortar uma mídia ao meio (`pos_inicio < pos_tokens < pos_fim_exclusivo`).
    @llmdoc Permite reutilizar 100% do prefixo `[0, P)` quando novas imagens são anexadas após `P` em turnos
            posteriores do Claude Code, mantendo isolamento criptográfico total para qualquer mídia dentro de `[0, P)`.
    """
    if not faixas_midias:
        return digest_fallback
    pos = int(pos_tokens)
    registros: list[bytes] = []
    for ini, fim, reg in faixas_midias:
        if ini < pos < fim:
            return None
        if fim <= pos:
            registros.append(reg)
        elif ini >= pos:
            break
    if not registros:
        return b""
    h = hashlib.blake2b(digest_size=16)
    h.update(b"qwen_visao_midias_v1|")
    h.update(len(registros).to_bytes(8, "little", signed=False))
    for reg in registros:
        h.update(reg)
    return h.digest()


def carregar_torre_visual_opcional(
    pasta_modelo: str | Path,
    *,
    device: str | Any = "cuda:0",
    dtype: Any = None,
    log: Callable[[str], None] | None = None,
) -> tuple[ConfigVisaoQwen | None, TorreVisualQwenMI300 | None, PreprocessadorMultimodalQwen | None]:
    """Carrega a torre visual standalone (`model.visual.*`) quando `config.json` contém `vision_config`.

    @param pasta_modelo Diretório do checkpoint contendo `config.json` e shards `.safetensors`.
    @param device Dispositivo destino (`"cuda:0"` ou `"cpu"`).
    @param dtype Dtype alvo (padrão `torch.bfloat16` quando `None`).
    @param log Callback opcional de log.
    @return Tupla `(cfg_visao, torre_visual, preprocessador)` ou `(None, None, None)` para modelos texto-only.
    @throws FileNotFoundError|KeyError|RuntimeError Se `vision_config` existir mas os pesos `model.visual.*` estiverem ausentes/inválidos.
    @llmdoc Tolera ausência de `vision_config` em checkpoints texto-only sem falhar; em checkpoints multimodais
            Qwen3.8/Qwen4 carrega os 333 tensores `model.visual.*` em BF16 (~0,9 GiB HBM3).
    """
    pasta = Path(pasta_modelo)
    arq_cfg = pasta / "config.json"
    if not arq_cfg.is_file():
        return None, None, None
    try:
        bruto = json.loads(arq_cfg.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None, None
    if not isinstance(bruto.get("vision_config"), dict):
        if log is not None:
            log(f"[vision] Checkpoint in {pasta} has no 'vision_config': running in text-only mode.")
        return None, None, None

    import torch as _torch

    dt_alvo = _torch.bfloat16 if dtype is None else dtype
    torre = TorreVisualQwenMI300.de_pasta_modelo(pasta, device=device, dtype=dt_alvo)
    cfg_v = torre.cfg
    prep = PreprocessadorMultimodalQwen(cfg_v)
    if log is not None:
        nbytes = sum(p.numel() * p.element_size() for p in torre.parameters())
        log(
            f"[vision] Standalone vision tower loaded (depth={cfg_v.depth}, "
            f"out_hidden={cfg_v.out_hidden_size}, memory={nbytes / 1024**3:.2f} GiB on {device})."
        )
    return cfg_v, torre, prep


def expandir_marcadores_pdf_em_ids(
    prompt_ids: Sequence[int],
    paginas_por_marcador_imagem: Sequence[int],
    cfg: ConfigVisaoQwen,
) -> list[int]:
    """Expande cada marcador de PDF multi-página em `N` blocos `<|vision_start|><|image_pad|><|vision_end|>`.

    @param prompt_ids Sequência de IDs vinda do chat template com 1 marcador por imagem/PDF em ordem.
    @param paginas_por_marcador_imagem Lista com `1` para cada imagem e `N >= 1` para cada PDF rasterizado.
    @param cfg Configuração visual `ConfigVisaoQwen`.
    @return Nova lista `list[int]` com exatamente `sum(paginas_por_marcador_imagem)` marcadores de imagem
            separados por `<|vision_start|>`/`<|vision_end|>`, pronta para `expandir_tokens_midia` e
            `calcular_posicoes_mrope_3d`.
    @throws ValueError Se a contagem de marcadores de imagem em `prompt_ids` divergir de `paginas_por_marcador_imagem`
            ou se qualquer contagem de páginas for `< 1`.
    @llmdoc Cada página de PDF recebe delimitadores próprios `vision_start`/`vision_end` para que
            `calcular_posicoes_mrope_3d` trate cada página como um run independente com seu próprio grid `(1, H, W)`.
    """
    if not paginas_por_marcador_imagem:
        return [int(t) for t in prompt_ids]

    vs = int(cfg.vision_start_token_id)
    ve = int(cfg.vision_end_token_id)
    img_id = int(cfg.image_token_id)

    ids_arr = np.asarray(prompt_ids, dtype=np.int64).reshape(-1)
    pos_imgs = np.flatnonzero(ids_arr == img_id)
    n_pags_esperados = len(paginas_por_marcador_imagem)

    for idx_m, npg in enumerate(paginas_por_marcador_imagem):
        if int(npg) < 1:
            raise ValueError(f"Invalid page count ({int(npg)}) at marker #{idx_m}")

    if pos_imgs.size > n_pags_esperados:
        raise ValueError(
            f"More image/PDF markers in prompt_ids than items provided ({n_pags_esperados})"
        )
    if pos_imgs.size != n_pags_esperados:
        raise ValueError(
            f"Image/PDF markers in prompt_ids ({int(pos_imgs.size)}) do not match the media list "
            f"({n_pags_esperados})"
        )

    # Fast-path: todas as mídias são imagens unitárias ou PDFs de 1 página -> zero reconstrução da lista.
    if all(int(npg) == 1 for npg in paginas_por_marcador_imagem):
        return ids_arr.tolist()

    ids = ids_arr.tolist()
    n = len(ids)
    saida: list[int] = []
    cursor = 0
    for idx_marc, pos_img in enumerate(pos_imgs.tolist()):
        n_pags = int(paginas_por_marcador_imagem[idx_marc])
        tem_delims = pos_img > 0 and pos_img + 1 < n and ids[pos_img - 1] == vs and ids[pos_img + 1] == ve
        ini_bloco = (pos_img - 1) if tem_delims else pos_img
        fim_bloco = (pos_img + 2) if tem_delims else (pos_img + 1)
        if ini_bloco > cursor:
            saida.extend(ids[cursor:ini_bloco])
        if n_pags == 1:
            saida.extend(ids[ini_bloco:fim_bloco])
        else:
            for _ in range(n_pags):
                saida.extend((vs, img_id, ve))
        cursor = fim_bloco
    if cursor < n:
        saida.extend(ids[cursor:])
    return saida


CACHE_MIDIA_LRU_MAX_ENTRADAS = 64


def _obter_ou_processar_midia_lru(
    prep_visao: PreprocessadorMultimodalQwen,
    tipo: str,
    bruto: bytes,
) -> Any:
    """Processa bytes de imagem/PDF/vídeo com cache LRU thread-safe por BLAKE2b na instância `prep_visao`.

    @param prep_visao Instância de `PreprocessadorMultimodalQwen` (ou stub compatível).
    @param tipo Tipo normalizado (`"imagem"`, `"pdf"` ou `"video"`).
    @param bruto Payload binário já decodificado do base64.
    @return `MidiaProcessada` (imagem/vídeo) ou `tuple[MidiaProcessada, ...]` (páginas de PDF).
    @throws ValueError Para tipo não suportado ou PDF sem páginas.
    @llmdoc Evita re-decodificar Pillow/PDF/patchify das mesmas mídias do histórico em turnos consecutivos
            (derrubando `1,5-1,8 s/turno` para `< 50 ms` em conversas longas multimodais com 0-ULP de diferença).
    """
    trava = getattr(prep_visao, "_trava_cache_midias_lru", None)
    cache = getattr(prep_visao, "_cache_midias_lru", None)
    if trava is None or cache is None:
        trava = threading.Lock()
        cache = OrderedDict()
        try:
            setattr(prep_visao, "_trava_cache_midias_lru", trava)
            setattr(prep_visao, "_cache_midias_lru", cache)
        except AttributeError:
            trava = None
            cache = None

    chave = (tipo, hashlib.blake2b(bruto, digest_size=16).digest(), len(bruto))
    if trava is not None and cache is not None:
        with trava:
            hit = cache.get(chave)
            if hit is not None:
                cache.move_to_end(chave)
                return hit

    if tipo == "imagem":
        valor: Any = prep_visao.processar_imagem_bytes(bruto)
    elif tipo == "pdf":
        pags = prep_visao.processar_pdf_bytes(bruto)
        if not pags:
            raise ValueError("PDF produced no pages after rasterization")
        valor = tuple(pags)
    elif tipo == "video":
        valor = prep_visao.processar_video_bytes(bruto)
    else:
        raise ValueError(f"invalid tipo ({tipo!r}): expected 'imagem', 'video' or 'pdf'")

    if trava is not None and cache is not None:
        with trava:
            cache[chave] = valor
            cache.move_to_end(chave)
            while len(cache) > CACHE_MIDIA_LRU_MAX_ENTRADAS:
                cache.popitem(last=False)
    return valor


def preparar_entrada_multimodal(
    prompt_ids_brutos: Sequence[int],
    midias: Sequence[dict[str, Any]],
    prep_visao: PreprocessadorMultimodalQwen,
) -> EntradaMultimodalPreparada:
    """Pré-processa mídias em CPU, expande PDFs/imagens/vídeos em `prompt_ids` e calcula 3D M-RoPE + BLAKE2b.

    @param prompt_ids_brutos IDs brutos do chat template contendo 1 marcador por mídia na ordem exata de `midias`.
    @param midias Lista de objetos `{"tipo": "imagem"|"video"|"pdf", "mime": str, "dados_b64": str, "nome"?: str}`
           (aceitando também `"dados_bytes": bytes` para chamadas internas/testes).
    @param prep_visao Instância de `PreprocessadorMultimodalQwen`.
    @return `EntradaMultimodalPreparada` com IDs expandidos, `pos_mrope_3d [3, L]`, `mrope_delta` e `digest_midia`.
    @throws ValueError Se alguma mídia for áudio, tiver tipo/base64 inválido ou não casar com os marcadores do prompt.
    @llmdoc Executa 100% em CPU (sem tocar GPU), podendo rodar no `PoolPreprocessamentoCPU` fora da trava GPU.
    """
    if not midias:
        raise ValueError("preparar_entrada_multimodal requires a non-empty 'midias' list")

    cfg = prep_visao.cfg
    midias_imagens: list[MidiaProcessada] = []
    midias_videos: list[MidiaProcessada] = []
    todas_midias_proc: list[MidiaProcessada] = []
    paginas_por_marcador_img: list[int] = []

    for idx, item in enumerate(midias):
        if not isinstance(item, dict):
            raise ValueError(f"midias[{idx}] must be a JSON object")
        tipo = str(item.get("tipo") or "").strip().lower()
        mime = str(item.get("mime") or "").strip().lower()
        if tipo.startswith("audio") or mime.startswith("audio/"):
            raise ValueError("Audio inputs are not supported by this model")

        if tipo not in ("imagem", "pdf", "video"):
            raise ValueError(
                f"invalid midias[{idx}].tipo ({tipo!r}): expected 'imagem', 'video' or 'pdf'"
            )

        valor_proc: Any = None
        if isinstance(item.get("dados_bytes"), (bytes, bytearray, memoryview)):
            bruto = bytes(item["dados_bytes"])
            if not bruto:
                raise ValueError(f"midias[{idx}] decoded to an empty payload")
            try:
                valor_proc = _obter_ou_processar_midia_lru(prep_visao, tipo, bruto)
            except ValueError as exc:
                raise ValueError(f"midias[{idx}] ({exc})") from exc
        else:
            dados_b64 = item.get("dados_b64")
            if not isinstance(dados_b64, str) or not dados_b64.strip():
                raise ValueError(f"midias[{idx}].dados_b64 must be a non-empty base64 string")
            # Fast-path por BLAKE2b da string base64 validada previamente: evita re-executar
            # base64.b64decode em turnos seguintes para imagens já cacheadas (0 alteração no contrato).
            trava_b64 = getattr(prep_visao, "_trava_cache_midias_lru", None)
            cache_b64 = getattr(prep_visao, "_cache_midias_b64_lru", None)
            chave_b64 = (
                tipo,
                hashlib.blake2b(dados_b64.encode("ascii", errors="ignore"), digest_size=16).digest(),
                len(dados_b64),
            )
            if trava_b64 is not None and cache_b64 is not None:
                with trava_b64:
                    hit_b64 = cache_b64.get(chave_b64)
                    if hit_b64 is not None:
                        cache_b64.move_to_end(chave_b64)
                        valor_proc = hit_b64
            if valor_proc is None:
                b64_limpo = (
                    re.sub(r"\s+", "", dados_b64)
                    if ("\n" in dados_b64 or "\r" in dados_b64 or " " in dados_b64 or "\t" in dados_b64)
                    else dados_b64
                )
                try:
                    bruto = base64.b64decode(b64_limpo, validate=True)
                except Exception as exc:
                    raise ValueError(f"invalid midias[{idx}].dados_b64: {exc}") from exc
                if not bruto:
                    raise ValueError(f"midias[{idx}] decoded to an empty payload")
                try:
                    valor_proc = _obter_ou_processar_midia_lru(prep_visao, tipo, bruto)
                except ValueError as exc:
                    raise ValueError(f"midias[{idx}] ({exc})") from exc
                trava_b64 = getattr(prep_visao, "_trava_cache_midias_lru", None)
                if trava_b64 is not None:
                    with trava_b64:
                        cache_b64 = getattr(prep_visao, "_cache_midias_b64_lru", None)
                        if cache_b64 is None:
                            cache_b64 = OrderedDict()
                            try:
                                setattr(prep_visao, "_cache_midias_b64_lru", cache_b64)
                            except AttributeError:
                                cache_b64 = None
                        if cache_b64 is not None:
                            cache_b64[chave_b64] = valor_proc
                            cache_b64.move_to_end(chave_b64)
                            while len(cache_b64) > CACHE_MIDIA_LRU_MAX_ENTRADAS:
                                cache_b64.popitem(last=False)

        if tipo == "imagem":
            midias_imagens.append(valor_proc)
            todas_midias_proc.append(valor_proc)
            paginas_por_marcador_img.append(1)
        elif tipo == "pdf":
            midias_imagens.extend(valor_proc)
            todas_midias_proc.extend(valor_proc)
            paginas_por_marcador_img.append(len(valor_proc))
        else:
            midias_videos.append(valor_proc)
            todas_midias_proc.append(valor_proc)

    ids_com_paginas = expandir_marcadores_pdf_em_ids(prompt_ids_brutos, paginas_por_marcador_img, cfg)
    grids_imagem = [m.grid_thw for m in midias_imagens]
    grids_video = [m.grid_thw for m in midias_videos]
    prompt_ids_exp = expandir_tokens_midia(ids_com_paginas, grids_imagem, grids_video, cfg)
    faixas_midias = _calcular_faixas_midias_expandidas(ids_com_paginas, midias_imagens, midias_videos, cfg)
    pos_3d, mrope_delta = calcular_posicoes_mrope_3d(prompt_ids_exp, grids_imagem, grids_video, cfg)
    digest_midia = digest_midias_ate(faixas_midias, len(prompt_ids_exp))
    if digest_midia is None:
        digest_midia = hash_midias_blake2b(todas_midias_proc)

    return EntradaMultimodalPreparada(
        prompt_ids=prompt_ids_exp,
        pos_mrope_3d=pos_3d,
        mrope_delta=int(mrope_delta),
        digest_midia=digest_midia,
        midias_imagens=tuple(midias_imagens),
        midias_videos=tuple(midias_videos),
        faixas_midias=faixas_midias,
    )


def _obter_lib_prefill_hip(pasta_core: Path | None = None, *, exigir: bool = True) -> Any | None:
    """Carrega preguiçosamente `prefill.so` validando ABI e símbolos obrigatórios.

    @param pasta_core Diretório opcional do core onde procurar `prefill.so` com prioridade máxima.
    @param exigir Quando True (padrão em GPU), lança `FileNotFoundError` se nenhum `prefill.so` existir,
           impedindo fallback silencioso para PyTorch lento. Use `False` apenas em testes CPU sem `.so`.
    @return Objeto `ctypes.CDLL` pronto ou `None` (apenas quando `exigir=False` e nenhum `.so` existir).
    @throws FileNotFoundError Se `exigir=True` e nenhum `prefill.so` for encontrado nos caminhos candidatos.
    @throws RuntimeError Se um `prefill.so` encontrado tiver ABI incompatível ou símbolos obrigatórios ausentes.
    @llmdoc Busca em `pasta_core/prefill.so` (prioritário quando fornecido),
            `pasta_core_padrao_gpu()/prefill.so` (`REDLINE_BUILD_DIR` ou `./build/<alvo>/prefill.so`) e
            `kernels/<alvo>/prefill.so`, nunca fazendo fallback silencioso para `gfx942` quando o alvo é `gfx950`.
            Aceita `PREFILL_AUX_ABI_MINIMA <= mk_prefill_aux_abi_versao() <= PREFILL_AUX_ABI_VERSAO` (5..7),
            exigindo os 44 símbolos ABI v5 sempre, `mk_qsa_prefill_norm_rope_scatter_strided_bf16` quando ABI >= 6
            e os 3 símbolos de roteamento MoE fundido (`mk_moe_prefill_topk_softmax_hist_bf16`,
            `mk_moe_prefill_mapear_ordem_fp32`, `mk_moe_construir_tarefas_hist_i32_gpu`) quando ABI >= 7.
    """
    global _LIB_PREFILL_AUX, _LIB_PREFILL_AUX_ORIGEM, _LIB_PREFILL_AUX_ALVO, _FN_UNSHUFFLE_DEQUANT, _AUX_TENTADO
    alvo = detectar_alvo_gpu()
    pasta_padrao = pasta_core_padrao_gpu()
    if pasta_core is not None:
        alvo_core = (Path(pasta_core) / "prefill.so").resolve()
        if _LIB_PREFILL_AUX is not None and _LIB_PREFILL_AUX_ORIGEM == alvo_core:
            return _LIB_PREFILL_AUX
    elif _LIB_PREFILL_AUX is not None and _LIB_PREFILL_AUX_ALVO == alvo:
        return _LIB_PREFILL_AUX
    elif _AUX_TENTADO and not exigir and _LIB_PREFILL_AUX_ALVO == alvo:
        return None

    u64, u32, i32, i64, vp = ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int, ctypes.c_int64, ctypes.c_void_p
    p_i32 = ctypes.POINTER(ctypes.c_int32)
    assinaturas: dict[str, tuple[list[Any], Any]] = {
        "mk_unshuffle_dequant_fnuz_bf16": ([u64, u64, u64, u64, i32, i32, i32, vp], i32),
        "mk_hc_norm_bf16": ([u64, u64, u64, i32, vp], i32),
        "mk_hc_mix_bf16": ([u64, u64, u64, i32, vp], i32),
        "mk_hc_injetar_inplace_bf16": ([u64, u64, u64, i32, vp], i32),
        "mk_hc_silu_div4_inplace_bf16": ([u64, u64, vp], i32),
        "mk_ple_hash_gather_dequant_bf16": ([u64] * 7 + [i32, vp], i32),
        "mk_moe_quant_a_1x128_fnuz": ([u64, u64, u64, i32, i32, vp], i32),
        "mk_moe_quant_gather_a_1x128_fnuz": ([u64, u64, u64, u64, i32, i32, vp], i32),
        "mk_moe_construir_tarefas_gpu": ([u64] * 8 + [i32, vp], i32),
        "mk_moe_grouped_gate_up_silu_quant_fp8_mfma": ([u64] * 10 + [i32, vp], i32),
        "mk_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto": ([u64] * 11 + [i32, vp], i32),
        "mk_moe_grouped_down_scatter_fp8_mfma": ([u64] * 11 + [i32, vp], i32),
        "mk_gdn_wy_interchunk_mfma_f32": ([u64] * 8 + [i32, i32, i32, vp], i32),
        "mk_gdn_wy_inv64_f32": ([u64, u64, i32, i32, vp], i32),
        "mk_gdn_wy_interchunk_bf16_mfma": ([u64] * 8 + [i32, i32, i32, i32, vp], i32),
        "mk_gdn_conv1d_silu_bf16": ([u64] * 5 + [i32, vp], i32),
        "mk_gdn_gate_rmsnorm_bf16": ([u64] * 4 + [i32, vp], i32),
        "mk_gdn_preparar_chunks_bf16": ([u64] * 9 + [i32, i32, i32, vp], i32),
        "mk_gdn_wy_prep_inv_attn_bf16": ([u64] * 8 + [i32, i32, vp], i32),
        "mk_gdn_escalar_wy_bf16": ([u64] * 9 + [i32, i32, vp], i32),
        "mk_hc_norm_bf16_q4": ([u64, u64, u64, i32, vp], i32),
        "mk_hc_mix_bf16_q4": ([u64, u64, u64, i32, vp], i32),
        "mk_hc_injetar_inplace_bf16_q4": ([u64, u64, u64, i32, vp], i32),
        "mk_moe_grouped_gate_up_silu_quant_fp8_mfma_q4": ([u64] * 10 + [i32, vp], i32),
        "mk_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto_q4": ([u64] * 11 + [i32, vp], i32),
        "mk_moe_grouped_down_scatter_fp8_mfma_q4": ([u64] * 11 + [i32, vp], i32),
        "mk_gdn_conv1d_silu_bf16_q4": ([u64] * 5 + [i32, vp], i32),
        "mk_gdn_preparar_chunks_bf16_q4": ([u64] * 9 + [i32, i32, i32, vp], i32),
        "mk_gdn_gate_rmsnorm_bf16_q4": ([u64] * 4 + [i32, vp], i32),
        "mk_ple_hash_gather_dequant_bf16_q4": ([u64] * 7 + [i32, vp], i32),
        "mk_gdn_passo_t_bf16_q4": ([u64] * 8 + [i32, vp], i32),
        "mk_qsa_atencao_esparsa_prefill_bf16": ([u64] * 6 + [i32, i32, i32, i32, i32, i64, vp], i32),
        "mk_qsa_indexer_radix_top512": ([u64, u64, u64, u64, u32, u32, u32, u32, vp], i32),
        "mk_qsa_prefill_norm_rope_scatter_bf16": ([u64] * 13 + [i32, i32, i32, i64, vp], i32),
        "mk_qsa_prefill_pool_comp_bf16": ([u64] * 6 + [i32, i32, i32, i32, i64, vp], i32),
        "mk_qsa_prefill_attn_gate_bf16": ([u64, u64, u64, i32, i32, i32, i32, vp], i32),
        "mk_moe_prefill_shared_silu_mul_bf16": ([u64, u64, i32, i32, i32, vp], i32),
        "mk_moe_prefill_shared_gate_accum_bf16": ([u64, u64, u64, u64, i32, i32, i32, i32, i32, vp], i32),
        "mk_lookup_criar": ([], vp),
        "mk_lookup_destruir": ([vp], None),
        "mk_lookup_limpar": ([vp], None),
        "mk_lookup_adicionar_lote": ([vp, p_i32, i32], None),
        "mk_lookup_consultar": ([vp, ctypes.c_int32, i32, i32, i32, ctypes.c_int64, p_i32, p_i32], i32),
    }
    assinaturas_abi6: dict[str, tuple[list[Any], Any]] = {
        "mk_qsa_prefill_norm_rope_scatter_strided_bf16": ([u64] * 13 + [i32, i32, i32, i64, i32, i32, vp], i32),
    }
    assinaturas_abi7: dict[str, tuple[list[Any], Any]] = {
        "mk_moe_prefill_topk_softmax_hist_bf16": ([u64, u64, u64, u64, i32, i32, i32, i32, vp], i32),
        "mk_moe_prefill_mapear_ordem_fp32": ([u64, u64, u64, u64, i32, i32, vp], i32),
        "mk_moe_construir_tarefas_hist_i32_gpu": ([u64, u64, u64, u64, u64, i32, vp], i32),
    }

    candidatos: list[Path] = []
    if pasta_core is not None:
        candidatos.append(Path(pasta_core) / "prefill.so")
    for cand_padrao in (
        pasta_padrao / "prefill.so",
        Path(__file__).resolve().parents[2] / "kernels" / alvo / "prefill.so",
    ):
        if cand_padrao not in candidatos:
            candidatos.append(cand_padrao)

    for arq in candidatos:
        if arq.is_file():
            arq_res = arq.resolve()
            if _LIB_PREFILL_AUX is not None and _LIB_PREFILL_AUX_ORIGEM == arq_res:
                return _LIB_PREFILL_AUX
            lib = ctypes.CDLL(str(arq_res))
            if not hasattr(lib, "mk_prefill_aux_abi_versao"):
                raise RuntimeError(
                    f"incompatible prefill.so ({arq_res}) for GPU target {alvo}: required symbol "
                    f"'mk_prefill_aux_abi_versao' missing "
                    f"(expected ABI={PREFILL_AUX_ABI_MINIMA}..{PREFILL_AUX_ABI_VERSAO}). "
                    f"Recompile kernels/{alvo}/prefill.hip."
                )
            lib.mk_prefill_aux_abi_versao.argtypes = []
            lib.mk_prefill_aux_abi_versao.restype = u32
            abi = int(lib.mk_prefill_aux_abi_versao())
            if abi < PREFILL_AUX_ABI_MINIMA or abi > PREFILL_AUX_ABI_VERSAO:
                raise RuntimeError(
                    f"incompatible prefill.so ({arq_res}) for GPU target {alvo}: ABI={abi}, "
                    f"expected={PREFILL_AUX_ABI_MINIMA}..{PREFILL_AUX_ABI_VERSAO}. "
                    f"Recompile kernels/{alvo}/prefill.hip."
                )
            assinaturas_efetivas = dict(assinaturas)
            if abi >= 6:
                assinaturas_efetivas.update(assinaturas_abi6)
            if abi >= 7:
                assinaturas_efetivas.update(assinaturas_abi7)
            ausentes = [nome for nome in assinaturas_efetivas if not hasattr(lib, nome)]
            if ausentes:
                raise RuntimeError(
                    f"incomplete prefill.so ({arq_res}): missing required symbols: "
                    f"{', '.join(ausentes)}."
                )
            for nome, (argtypes, restype) in assinaturas_efetivas.items():
                fn = getattr(lib, nome)
                fn.argtypes = argtypes
                fn.restype = restype
            # Símbolos aditivos v17+ (opcionais, preservando compatibilidade ABI v5/v6/v7).
            for nome_opt in ("mk_hc_injetar_norm_bf16", "mk_hc_injetar_norm_bf16_q4"):
                if hasattr(lib, nome_opt):
                    fn_opt = getattr(lib, nome_opt)
                    fn_opt.argtypes = [u64, u64, u64, u64, u64, i32, vp]
                    fn_opt.restype = i32
            if hasattr(lib, "mk_qsa_atencao_esparsa_prefill_splitkv_bf16"):
                fn_skv = lib.mk_qsa_atencao_esparsa_prefill_splitkv_bf16
                fn_skv.argtypes = [u64] * 8 + [i32, i32, i32, i32, i32, i64, vp]
                fn_skv.restype = i32
            if hasattr(lib, "mk_lookup_truncar_se_prefixo"):
                fn_lkt = lib.mk_lookup_truncar_se_prefixo
                fn_lkt.argtypes = [vp, p_i32, i32]
                fn_lkt.restype = i32
            if hasattr(lib, "mk_lookup_clonar_ate"):
                fn_lkc = lib.mk_lookup_clonar_ate
                fn_lkc.argtypes = [vp, vp, p_i32, i32]
                fn_lkc.restype = i32
            if hasattr(lib, "mk_ple_hash_gather_hibrido_dequant_bf16"):
                fn_ple_hib = lib.mk_ple_hash_gather_hibrido_dequant_bf16
                fn_ple_hib.argtypes = [u64] * 10 + [i32, vp]
                fn_ple_hib.restype = i32
            if hasattr(lib, "mk_qsa_prefill_pool_comp_cauda_bf16"):
                fn_pool_cauda = lib.mk_qsa_prefill_pool_comp_cauda_bf16
                fn_pool_cauda.argtypes = [u64] * 7 + [i32] * 9 + [i64, vp]
                fn_pool_cauda.restype = i32
            _LIB_PREFILL_AUX = lib
            _LIB_PREFILL_AUX_ORIGEM = arq_res
            _LIB_PREFILL_AUX_ALVO = alvo
            _FN_UNSHUFFLE_DEQUANT = lib.mk_unshuffle_dequant_fnuz_bf16
            _AUX_TENTADO = True
            return lib
    if exigir:
        locais = ", ".join(str(c) for c in candidatos)
        raise FileNotFoundError(
            f"prefill.so missing for GPU target {alvo} from all candidate paths ({locais}). "
            f"Expected at {pasta_padrao / 'prefill.so'}; compile kernels/{alvo}/prefill.hip for {alvo}."
        )
    _LIB_PREFILL_AUX_ALVO = alvo
    _AUX_TENTADO = True
    return None


def _obter_fn_unshuffle_hip(*, exigir: bool = True) -> Any | None:
    """Retorna o ponteiro ctypes `mk_unshuffle_dequant_fnuz_bf16` se disponível.

    @param exigir Se True, exige `prefill.so` presente (fail-loud em GPU).
    @return Função ctypes ou `None`.
    @llmdoc Delega a `_obter_lib_prefill_hip(exigir=exigir)` mantendo compatibilidade com testes legados.
    """
    _obter_lib_prefill_hip(exigir=exigir)
    return _FN_UNSHUFFLE_DEQUANT


def _unshuffle_dequant_experts(
    torch: Any,
    w_banco: Any,
    s_banco: Any,
    e_lote: Any,
    scratch: Any,
) -> Any:
    """Executa gather + unshuffle16x16 + dequantização FP8 FNUZ -> BF16 de `B` experts.

    @param torch Módulo torch.
    @param w_banco Banco residente `[512, N, K]` uint8 em `shuffle16x16`.
    @param s_banco Banco residente `[512, N//128, K//128]` float32 (escalas já ×2).
    @param e_lote Tensor `int64` `[B]` na GPU com os IDs dos experts.
    @param scratch Tensor BF16 pré-alocado `[>=B, N, K]` na GPU.
    @return Vista BF16 `[B, N, K]` preenchida.
    @llmdoc Usa o kernel HIP nativo `mk_unshuffle_dequant_fnuz_bf16` (1 única passada HBM3 coalescida,
            ~3,75× mais rápido que o permute 6D em PyTorch) quando disponível.
    """
    B = int(e_lote.shape[0])
    N, K = int(w_banco.shape[1]), int(w_banco.shape[2])
    fn_hip = _obter_fn_unshuffle_hip(exigir=bool(w_banco.is_cuda))
    if fn_hip is not None and w_banco.is_cuda:
        out = scratch[:B]
        e_i64 = e_lote if e_lote.dtype == torch.int64 else e_lote.to(dtype=torch.int64)
        stream = torch.cuda.current_stream().cuda_stream
        rc = fn_hip(
            w_banco.data_ptr(),
            s_banco.data_ptr(),
            e_i64.data_ptr(),
            out.data_ptr(),
            B,
            N,
            K,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"mk_unshuffle_dequant_fnuz_bf16 failed with HIP code {rc}")
        return out
    return _desembaralhar_dequant_bloco_fp8(torch, w_banco[e_lote], s_banco[e_lote])


def construir_lut_ple_fp8_bf16(torch: Any, escala_ple: Any, device: str = "cuda:0") -> Any:
    """Constrói tabela de consulta (256 entradas BF16) para decodificação FP8 E4M3FN da tabela PLE.

    @param torch Módulo torch.
    @param escala_ple Tensor escalar F32 (`model.layers.1.ple.ngram_embedding.weight_scale`).
    @param device Dispositivo destino (`cuda:0`).
    @return Tensor BF16 `[256]` pronto para indexação direta por `uint8`.
    @llmdoc Reproduz exatamente `fp8(uint8_t)` de `native/gfx942/operacoes.h:164-169` (E4M3FN bias=7,
            NaN em `e==15 && m==7`) multiplicado por `arredondar_bf16(escala)`.
    """
    escala_bf16 = float(escala_ple.to(dtype=torch.bfloat16).float().item())
    valores = np.empty(256, dtype=np.float32)
    for v in range(256):
        e = (v >> 3) & 15
        m = v & 7
        if e == 15 and m == 7:
            x = float("nan")
        elif e == 0:
            x = float(m) * 0.001953125
        else:
            x = (1.0 + float(m) * 0.125) * math.ldexp(1.0, e - 7)
        if v & 128:
            x = -x
        valores[v] = x
    t_vals = torch.from_numpy(valores).to(device=device, dtype=torch.bfloat16)
    return (t_vals.float() * escala_bf16).to(dtype=torch.bfloat16).contiguous()


def _gemma_rmsnorm(torch: Any, x: Any, peso: Any, eps: float = 1e-6) -> Any:
    """Aplica Gemma RMSNorm `(1 + peso) * x * rsqrt(mean(x^2) + eps)` retornando BF16.

    @param torch Módulo torch.
    @param x Tensor BF16 `[..., D]`.
    @param peso Tensor BF16 ou F32 `[..., D]` compatível com broadcast na última dimensão.
    @param eps Constante epsilon (1e-6).
    @return Tensor BF16 com a mesma forma de `x`.
    @llmdoc Usa acúmulo FP32 para variância e `(1.0 + peso)` conforme `operacoes.h`, `qsa_pooling_unico.h:188`
            e `saida_composta.h:1794`.
    """
    xf = x.float()
    var = (xf * xf).mean(dim=-1, keepdim=True)
    inv = torch.rsqrt(var + eps)
    return ((xf * inv) * (1.0 + peso.float())).to(dtype=torch.bfloat16)


def _rmsnorm_padrao(torch: Any, x: Any, peso: Any, eps: float = 1e-6) -> Any:
    """Aplica RMSNorm padrão `peso * x * rsqrt(mean(x^2) + eps)` retornando BF16.

    @param torch Módulo torch.
    @param x Tensor BF16/F32 `[..., D]`.
    @param peso Tensor BF16/F32 `[D]`.
    @param eps Constante epsilon (1e-6).
    @return Tensor BF16 com a mesma forma de `x`.
    @llmdoc Usada no `GDN_GATE` (`corpos_g2_r84.h:191-192`), onde `norm.weight` NÃO soma `+1.0`.
    """
    xf = x.float()
    var = (xf * xf).mean(dim=-1, keepdim=True)
    inv = torch.rsqrt(var + eps)
    norm_bf16 = (xf * inv).to(dtype=torch.bfloat16)
    return (norm_bf16.float() * peso.float()).to(dtype=torch.bfloat16)


def _aplicar_rope_64(x: Any, cos: Any, sin: Any) -> Any:
    """Aplica RoPE rotatório nos primeiros 64 canais de `x` (`[L, H, D]` ou `[L, D]`).

    @param x Tensor BF16 com última dimensão `D >= 64`.
    @param cos Tensor BF16 `[L, 32]` (ou `[L, 1, 32]`).
    @param sin Tensor BF16 `[L, 32]` (ou `[L, 1, 32]`).
    @return Tensor BF16 com os primeiros 64 canais rotacionados e os demais preservados.
    @llmdoc Para texto puro os 3 eixos de MRoPE têm a mesma posição, logo MRoPE reduz-se ao RoPE
            padrão nos 64 canais iniciais (`qsa_pooling_unico.h:201-208`).
    """
    if x.ndim == 3:
        c = cos[:, None, :].float()
        s = sin[:, None, :].float()
    else:
        c = cos.float()
        s = sin.float()
    x0 = x[..., :32].float()
    x1 = x[..., 32:64].float()
    y0 = (x0 * c - x1 * s).to(dtype=x.dtype)
    y1 = (x1 * c + x0 * s).to(dtype=x.dtype)
    saida = x.clone()
    saida[..., :32] = y0
    saida[..., 32:64] = y1
    return saida


def _hc_misturar(
    torch: Any,
    x: Any,
    w_norm: Any,
    w_down: Any,
    w_up: Any,
    w_inject: Any | None = None,
    *,
    normed_precomputado: Any | None = None,
) -> tuple[Any, Any | None]:
    """Executa a etapa de mistura do Hyper-Connection (norma + down + scaled_silu + up + mix_gated_mean).

    @param torch Módulo torch.
    @param x Resíduo HC BF16 `[L, 10240]`.
    @param w_norm Peso Gemma RMSNorm `[10240]`.
    @param w_down Peso down `[320, 10240]`.
    @param w_up Peso up `[10240, 320]`.
    @param w_inject Peso opcional `block_inject_weight` `[4, 10240]` (None no mixer final).
    @param normed_precomputado Tensor opcional `[L, 10240]` BF16 já normalizado por `_hc_injetar_e_norm`
                               (elimina `mk_hc_norm_bf16` e releitura de 20 KB/tok da HBM3).
    @return Tupla `(mixed [L, 2560] BF16, raw_inject [L, 4] BF16 ou None)`.
    @llmdoc Corresponde linha a linha a `hc_residual_rapido_r72.h:5-7` e `hc_up_misturar_fusao.h:4`.
            Quando `PREFILL_HC_FUNDIR_DOWN_INJECT != "0"` (padrão ON) e `w_inject` está presente, funde
            `w_down` (`[320, 10240]`) + `w_inject` (`[4, 10240]`) via `torch.cat` efêmero (0 bytes de HBM3
            permanente, ~6,3 MiB temporários) em um único `F.linear` (`N=324`), evitando reler `normed_flat`
            (`320 MiB` em `L=16384`) duas vezes por HC. Como `N=324` pode selecionar kernel hipBLASLt distinto de
            `N=320`+`N=4`, o A-B-C-A em silício na MI300X confirmou `32/32` tokens greedy idênticos em `16k`, `64k`
            e `128k` (com ganho adicional de `-20,2 ms` em `128k`); igualdade de bits do GEMM `N=324` contra
            `N=320`+`N=4` não foi verificada.
    """
    F = torch.nn.functional
    L = int(x.shape[0])
    fundir_down_inject = (
        w_inject is not None
        and _flag_env_ativa(ENV_HC_FUNDIR_DOWN_INJECT, padrao=True)
        and w_down.ndim == 2
        and w_inject.ndim == 2
        and int(w_down.shape[1]) == int(w_inject.shape[1])
        and w_down.dtype == w_inject.dtype
        and w_down.device == w_inject.device
    )

    lib = _obter_lib_prefill_hip(exigir=bool(x.is_cuda))
    if lib is not None and x.is_cuda and hasattr(lib, "mk_hc_norm_bf16"):
        stream = torch.cuda.current_stream().cuda_stream
        if normed_precomputado is not None:
            normed_flat = _garantir_contiguo(normed_precomputado)
        else:
            x_c = _garantir_contiguo(x)
            w_norm_c = _garantir_contiguo(w_norm)
            normed_flat = torch.empty_like(x_c)
            if lib.mk_hc_norm_bf16(x_c.data_ptr(), w_norm_c.data_ptr(), normed_flat.data_ptr(), L, stream) != 0:
                raise RuntimeError("mk_hc_norm_bf16 failed")
        if fundir_down_inject:
            n_down = int(w_down.shape[0])
            w_cat = torch.cat([w_down, w_inject], dim=0)
            down_inj = F.linear(normed_flat, w_cat)
            del w_cat
            # Mantém `down` alinhado/contíguo (`[L, 320]`) para `silu_div4_inplace` e GEMM `w_up`,
            # e `raw_inject` contíguo (`[L, 4]`, 128 KiB em L=16k) pronto para `_hc_injetar`.
            down = _garantir_contiguo(down_inj[:, :n_down])
            raw_inject = _garantir_contiguo(down_inj[:, n_down:])
            del down_inj
        else:
            down = _garantir_contiguo(F.linear(normed_flat, w_down))
            raw_inject = None
        if hasattr(lib, "mk_hc_silu_div4_inplace_bf16"):
            if lib.mk_hc_silu_div4_inplace_bf16(down.data_ptr(), int(down.numel()), stream) != 0:
                raise RuntimeError("mk_hc_silu_div4_inplace_bf16 failed")
            silu_down = down
        else:
            down_div = (down.float() * 0.25).to(dtype=torch.bfloat16)
            silu_down = F.silu(down_div.float()).to(dtype=torch.bfloat16)
        up = _garantir_contiguo(F.linear(silu_down, w_up))
        mixed = torch.empty((L, OCULTO_QWEN38), dtype=torch.bfloat16, device=x.device)
        if lib.mk_hc_mix_bf16(normed_flat.data_ptr(), up.data_ptr(), mixed.data_ptr(), L, stream) != 0:
            raise RuntimeError("mk_hc_mix_bf16 failed")
        if not fundir_down_inject and w_inject is not None:
            raw_inject = F.linear(normed_flat, w_inject)
        return mixed, raw_inject

    if normed_precomputado is not None:
        normed_flat = normed_precomputado
        normed = normed_flat.view(L, HC_RAMOS, OCULTO_QWEN38)
    else:
        normed = _gemma_rmsnorm(torch, x.view(L, HC_RAMOS, OCULTO_QWEN38), w_norm.view(1, HC_RAMOS, OCULTO_QWEN38))
        normed_flat = normed.view(L, HC_RAMOS * OCULTO_QWEN38)
    if fundir_down_inject:
        n_down = int(w_down.shape[0])
        w_cat = torch.cat([w_down, w_inject], dim=0)
        down_inj = F.linear(normed_flat, w_cat)
        del w_cat
        down = down_inj[:, :n_down]
        raw_inject = _garantir_contiguo(down_inj[:, n_down:])
    else:
        down = F.linear(normed_flat, w_down)
        raw_inject = F.linear(normed_flat, w_inject) if w_inject is not None else None
    down_div = (down.float() * 0.25).to(dtype=torch.bfloat16)
    silu_down = F.silu(down_div.float()).to(dtype=torch.bfloat16)
    up = F.linear(silu_down, w_up).view(L, HC_RAMOS, OCULTO_QWEN38)
    mixed = (normed.float() * torch.sigmoid(up.float())).sum(dim=1).mul_(0.25).to(dtype=torch.bfloat16)
    return mixed, raw_inject


def _hc_injetar(torch: Any, x: Any, saida_bloco: Any, raw_inject: Any) -> Any:
    """Executa `HC_INJETAR` (`combine_inject`) somando a saída do bloco nos 4 ramos HC.

    @param torch Módulo torch.
    @param x Resíduo HC BF16 `[L, 10240]`.
    @param saida_bloco Saída do bloco (GDN/QSA/MoE) BF16 `[L, 2560]`.
    @param raw_inject Logits de injeção `[L, 4]` BF16 vindos de `_hc_misturar`.
    @return Novo resíduo HC BF16 `[L, 10240]`.
    @llmdoc Reproduz `gate_h = 2 * sigmoid(bf16(raw_h / 4))`, `y_h = x_h + bloco * gate_h`
            (`hc_residual_rapido_r72.h:94-108`).
    """
    L = int(x.shape[0])
    lib = _obter_lib_prefill_hip(exigir=bool(x.is_cuda))
    if lib is not None and x.is_cuda and hasattr(lib, "mk_hc_injetar_inplace_bf16"):
        stream = torch.cuda.current_stream().cuda_stream
        x_c = _garantir_contiguo(x)
        sb_c = _garantir_contiguo(saida_bloco)
        rw_c = _garantir_contiguo(raw_inject)
        if lib.mk_hc_injetar_inplace_bf16(x_c.data_ptr(), sb_c.data_ptr(), rw_c.data_ptr(), L, stream) != 0:
            raise RuntimeError("mk_hc_injetar_inplace_bf16 failed")
        return x_c

    r_div = (raw_inject.float() * 0.25).to(dtype=torch.bfloat16).float()
    gate = (2.0 * torch.sigmoid(r_div)).view(L, HC_RAMOS, 1)
    y = x.view(L, HC_RAMOS, OCULTO_QWEN38).float() + saida_bloco.float().unsqueeze(1) * gate
    return y.to(dtype=torch.bfloat16).view(L, HC_RAMOS * OCULTO_QWEN38)


def _hc_injetar_e_norm(
    torch: Any,
    x: Any,
    saida_bloco: Any,
    raw_inject: Any,
    w_norm_prox: Any,
) -> tuple[Any, Any | None]:
    """Funde `HC_INJETAR` + `HC_NORM` da etapa seguinte em 1 única passada HBM3 (`-20 KB/tok`).

    @param torch Módulo torch.
    @param x Resíduo HC BF16 `[L, 10240]`.
    @param saida_bloco Saída do bloco (GDN/QSA/MoE) BF16 `[L, 2560]`.
    @param raw_inject Logits de injeção `[L, 4]` BF16 vindos de `_hc_misturar`.
    @param w_norm_prox Peso Gemma RMSNorm `[10240]` da próxima etapa HC.
    @return Tupla `(x_novo [L, 10240] BF16, normed_prox [L, 10240] BF16 ou None se fallback sem fusão)`.
    @llmdoc Prefill v17: quando `mk_hc_injetar_norm_bf16` está disponível no `prefill.so` e `x.is_cuda`,
            grava `x_novo` in-place e produz `normed_prox` no mesmo kernel sem reler `x_novo` da HBM3
            (bit-exato contra `mk_hc_injetar_inplace_bf16` + `mk_hc_norm_bf16`). Em CPU ou `.so` ABI v5/v6
            legado, recua transparentemente para `_hc_injetar` + `normed_prox = None`.
    """
    L = int(x.shape[0])
    lib = _obter_lib_prefill_hip(exigir=bool(x.is_cuda))
    if lib is not None and x.is_cuda and hasattr(lib, "mk_hc_injetar_norm_bf16"):
        stream = torch.cuda.current_stream().cuda_stream
        x_c = _garantir_contiguo(x)
        sb_c = _garantir_contiguo(saida_bloco)
        rw_c = _garantir_contiguo(raw_inject)
        wn_c = _garantir_contiguo(w_norm_prox)
        normed_prox = torch.empty_like(x_c)
        if (
            lib.mk_hc_injetar_norm_bf16(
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
            raise RuntimeError("mk_hc_injetar_norm_bf16 failed")
        return x_c, normed_prox

    x_novo = _hc_injetar(torch, x, saida_bloco, raw_inject)
    return x_novo, None


def _hash_ple_numpy(
    prompt_ids: list[int],
    inicio_pos: int,
    fim_pos: int,
    mult_u64: np.ndarray,
    sizes_i64: np.ndarray,
    offs_i64: np.ndarray,
) -> np.ndarray:
    """Calcula os 16 índices de hash n-gram da camada PLE para `[inicio_pos, fim_pos)` em NumPy vetorizado.

    @param prompt_ids Sequência completa de IDs do prompt (pelo menos até `fim_pos`).
    @param inicio_pos Posição inicial do chunk atual.
    @param fim_pos Posição final exclusiva do chunk atual.
    @param mult_u64 Multiplicadores `layer_multipliers` `[3]` em `uint64`.
    @param sizes_i64 Tamanhos primos `ngram_heads_vocab_sizes` `[16]` em `int64`.
    @param offs_i64 Deslocamentos `ngram_heads_offsets` `[16]` em `int64`.
    @return Array `int64` de forma `[fim_pos - inicio_pos, 16]`.
    @llmdoc Espelha exatamente `executar_ple_caller` (`operacoes_ple.h:397-409`) incluindo aritmética
            modular `uint64` e resto positivo em `int64`.
    """
    L = fim_pos - inicio_pos
    t0 = np.array(prompt_ids[inicio_pos:fim_pos], dtype=np.int64)
    # Token t-1 e t-2 com padding EOS_PLE antes da posição 0.
    t1 = np.full(L, EOS_PLE, dtype=np.int64)
    t2 = np.full(L, EOS_PLE, dtype=np.int64)
    if inicio_pos > 0:
        t1[0] = prompt_ids[inicio_pos - 1]
    if L > 1:
        t1[1:] = t0[:-1]
    if inicio_pos > 1:
        t2[0] = prompt_ids[inicio_pos - 2]
    if inicio_pos > 0 and L > 1:
        t2[1] = prompt_ids[inicio_pos - 1]
    if L > 2:
        t2[2:] = t0[:-2]

    ids_out = np.empty((L, 16), dtype=np.int64)
    # Shift 0: t0 * mult[0] em uint64 (wraparound nativo).
    mixed = t0.astype(np.uint64) * mult_u64[0]
    live = t1 != EOS_PLE
    prev1 = np.where(live, t1, EOS_PLE).astype(np.uint64)
    mixed = mixed ^ (prev1 * mult_u64[1])
    signed1 = mixed.view(np.int64)
    for h in range(8):
        sz = int(sizes_i64[h])
        rem = np.remainder(signed1, sz)
        ids_out[:, h] = rem + int(offs_i64[h])

    live2 = live & (t2 != EOS_PLE)
    prev2 = np.where(live2, t2, EOS_PLE).astype(np.uint64)
    mixed2 = mixed ^ (prev2 * mult_u64[2])
    signed2 = mixed2.view(np.int64)
    for h in range(8):
        sz = int(sizes_i64[8 + h])
        rem = np.remainder(signed2, sz)
        ids_out[:, 8 + h] = rem + int(offs_i64[8 + h])
    return ids_out


def _aplicar_ple_camada1(
    torch: Any,
    x: Any,
    *,
    prompt_ids: list[int],
    inicio_pos: int,
    fim_pos: int,
    slot: int,
    pesos_gpu: dict[str, Any],
    buffers_gpu: dict[str, Any],
    tabela_ple_u8: np.ndarray,
    lut_ple_bf16: Any,
    mult_u64: np.ndarray,
    sizes_i64: np.ndarray,
    offs_i64: np.ndarray,
    hist_conv_entrada: Any | None,
    atualizar_pools: bool,
    ptr_ple_device: int = 0,
    ptr_ple_hbm3: int = 0,
    linhas_ple_hbm3: int = 0,
    total_linhas_ple: int = 0,
) -> tuple[Any, Any]:
    """Executa a camada 1 PLE (`X'' = X + gated + conv(norm_conv(gated))`) para o chunk `[inicio_pos, fim_pos)`.

    @param torch Módulo torch.
    @param x Resíduo HC BF16 `[L, 10240]`.
    @param prompt_ids Lista completa de tokens do prompt.
    @param inicio_pos Índice inicial do chunk.
    @param fim_pos Índice final exclusivo do chunk.
    @param slot Índice do slot de estado (`0..vagas-1`).
    @param pesos_gpu Pesos residentes na HBM3.
    @param buffers_gpu Buffers de estado residentes na HBM3.
    @param tabela_ple_u8 Visão NumPy `[320001536, 160]` uint8 na RAM.
    @param lut_ple_bf16 LUT BF16 `[256]` de FP8 E4M3FN * escala.
    @param mult_u64 Constantes `layer_multipliers` na CPU.
    @param sizes_i64 Constantes `ngram_heads_vocab_sizes` na CPU.
    @param offs_i64 Constantes `ngram_heads_offsets` na CPU.
    @param hist_conv_entrada Histórico `[10240, 9]` BF16 na GPU vindo do chunk anterior ou do pool (None = zeros).
    @param atualizar_pools Se True, grava `ple_ngram_state` e `ple_conv_state` no `slot`.
    @return Tupla `(x_saida [L, 10240] BF16, novo_hist_conv [10240, 9] BF16)`.
    @llmdoc Reproduz exatamente `emitir_ple_camada1` (`gdn_composto_u3_mi300.py:1367-1440`) e
            `executar_conv_ple_pool` (`operacoes.h:1694-1715`: kernel=4, dilation=3, SiLU).
    """
    F = torch.nn.functional
    L = fim_pos - inicio_pos
    p = "model.layers.1.ple"

    # 1. Hash n-gram + gather híbrido HBM3+RAM ou zero-copy direto na GPU (fallback NumPy CPU somente em modo 100% RAM).
    lib = _obter_lib_prefill_hip(exigir=bool(x.is_cuda))
    if int(linhas_ple_hbm3) > 0:
        if (
            lib is None
            or not x.is_cuda
            or int(ptr_ple_hbm3) == 0
            or not hasattr(lib, "mk_ple_hash_gather_hibrido_dequant_bf16")
        ):
            raise RuntimeError(
                "Active hybrid PLE (linhas_ple_hbm3 > 0) requires a CUDA tensor, ptr_ple_hbm3 != 0 and "
                "prefill.so with mk_ple_hash_gather_hibrido_dequant_bf16"
            )
        tok_m2 = prompt_ids[inicio_pos - 2] if inicio_pos >= 2 else EOS_PLE
        tok_m1 = prompt_ids[inicio_pos - 1] if inicio_pos >= 1 else EOS_PLE
        ids_ext = torch.tensor(
            [tok_m2, tok_m1] + prompt_ids[inicio_pos:fim_pos], dtype=torch.int64, device=x.device
        )
        emb = torch.empty((L, OCULTO_QWEN38), dtype=torch.bfloat16, device=x.device)
        stream = torch.cuda.current_stream().cuda_stream
        tot_lin = (
            int(total_linhas_ple)
            if int(total_linhas_ple) > 0
            else (int(tabela_ple_u8.shape[0]) if tabela_ple_u8 is not None else 0)
        )
        if tot_lin <= 0:
            raise ValueError("total_linhas_ple must be > 0 when linhas_ple_hbm3 > 0")
        if (
            lib.mk_ple_hash_gather_hibrido_dequant_bf16(
                ids_ext.data_ptr(),
                int(ptr_ple_hbm3),
                int(ptr_ple_device),
                lut_ple_bf16.data_ptr(),
                pesos_gpu[f"{p}.layer_multipliers"].data_ptr(),
                pesos_gpu[f"{p}.ngram_heads_vocab_sizes"].data_ptr(),
                pesos_gpu[f"{p}.ngram_heads_offsets"].data_ptr(),
                emb.data_ptr(),
                tot_lin,
                int(linhas_ple_hbm3),
                L,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_ple_hash_gather_hibrido_dequant_bf16 failed")
    elif lib is not None and ptr_ple_device and x.is_cuda and hasattr(lib, "mk_ple_hash_gather_dequant_bf16"):
        tok_m2 = prompt_ids[inicio_pos - 2] if inicio_pos >= 2 else EOS_PLE
        tok_m1 = prompt_ids[inicio_pos - 1] if inicio_pos >= 1 else EOS_PLE
        ids_ext = torch.tensor(
            [tok_m2, tok_m1] + prompt_ids[inicio_pos:fim_pos], dtype=torch.int64, device=x.device
        )
        emb = torch.empty((L, OCULTO_QWEN38), dtype=torch.bfloat16, device=x.device)
        stream = torch.cuda.current_stream().cuda_stream
        if (
            lib.mk_ple_hash_gather_dequant_bf16(
                ids_ext.data_ptr(),
                int(ptr_ple_device),
                lut_ple_bf16.data_ptr(),
                pesos_gpu[f"{p}.layer_multipliers"].data_ptr(),
                pesos_gpu[f"{p}.ngram_heads_vocab_sizes"].data_ptr(),
                pesos_gpu[f"{p}.ngram_heads_offsets"].data_ptr(),
                emb.data_ptr(),
                L,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_ple_hash_gather_dequant_bf16 failed")
    else:
        if tabela_ple_u8 is None:
            raise RuntimeError("PLE CPU fallback unavailable: tabela_ple_u8 not provided (hybrid mode active?)")
        ids_hash = _hash_ple_numpy(prompt_ids, inicio_pos, fim_pos, mult_u64, sizes_i64, offs_i64)
        linhas_u8 = np.ascontiguousarray(tabela_ple_u8[ids_hash])  # [L, 16, 160] uint8
        u8_gpu = torch.from_numpy(linhas_u8).to(device=x.device, non_blocking=False)
        emb = lut_ple_bf16[u8_gpu.to(dtype=torch.int32)].view(L, OCULTO_QWEN38)

    # 2. Projeções key/value + normas Gemma + PLE_GATE.
    key = F.linear(emb, pesos_gpu[f"{p}.key_proj.weight"])
    val = F.linear(emb, pesos_gpu[f"{p}.value_proj.weight"])
    key_n = _gemma_rmsnorm(torch, key.view(L, HC_RAMOS, OCULTO_QWEN38), pesos_gpu[f"{p}.norm_key.weight"].view(1, HC_RAMOS, OCULTO_QWEN38))
    qry_n = _gemma_rmsnorm(torch, x.view(L, HC_RAMOS, OCULTO_QWEN38), pesos_gpu[f"{p}.norm_query.weight"].view(1, HC_RAMOS, OCULTO_QWEN38))

    score = (key_n.float() * qry_n.float()).sum(dim=-1) * (OCULTO_QWEN38 ** -0.5)
    sinal = torch.sign(score)
    mag = torch.clamp(score.abs(), min=1e-6)
    gate = torch.sigmoid(sinal * torch.sqrt(mag)).to(dtype=torch.bfloat16)
    gated = (gate.float().unsqueeze(-1) * val.float().unsqueeze(1)).to(dtype=torch.bfloat16).view(L, HC_RAMOS * OCULTO_QWEN38)

    # 3. norm_conv + conv1d dilatada (kernel=4, dilation=3 -> 9 passos de histórico) + SiLU.
    normed = _gemma_rmsnorm(
        torch,
        gated.view(L, HC_RAMOS, OCULTO_QWEN38),
        pesos_gpu[f"{p}.norm_conv.weight"].view(1, HC_RAMOS, OCULTO_QWEN38),
    ).view(L, HC_RAMOS * OCULTO_QWEN38)

    normed_t = normed.transpose(0, 1).contiguous()  # [10240, L]
    if hist_conv_entrada is None:
        hist = torch.zeros((HC_RAMOS * OCULTO_QWEN38, 9), dtype=torch.bfloat16, device=x.device)
    else:
        hist = hist_conv_entrada
    entrada_conv = torch.cat([hist, normed_t], dim=1)  # [10240, 9 + L]
    novo_hist_conv = entrada_conv[:, -9:].contiguous()

    w_conv = pesos_gpu[f"{p}.conv1d.weight"].view(HC_RAMOS * OCULTO_QWEN38, 1, 4)
    conv_bruto = F.conv1d(
        entrada_conv.unsqueeze(0),
        w_conv,
        groups=HC_RAMOS * OCULTO_QWEN38,
        dilation=3,
    ).squeeze(0)  # [10240, L]
    conv_y = F.silu(conv_bruto.float()).to(dtype=torch.bfloat16).transpose(0, 1).contiguous()

    # 4. Residual PLE: X'' = X + (gated + conv_y).
    x_saida = (x.float() + (gated.float() + conv_y.float())).to(dtype=torch.bfloat16)

    # 5. Atualiza pools de estado PLE do slot quando no fim do prompt.
    if atualizar_pools:
        pool_ng = buffers_gpu[f"{p}.ple_ngram_state"]
        pool_ng[slot].zero_()
        tok_m2 = prompt_ids[fim_pos - 2] if fim_pos >= 2 else EOS_PLE
        tok_m1 = prompt_ids[fim_pos - 1] if fim_pos >= 1 else EOS_PLE
        pool_ng[slot, 0] = int(tok_m2)
        pool_ng[slot, 1] = int(tok_m1)

        pool_cv = buffers_gpu[f"{p}.ple_conv_state"]
        pool_cv[slot].zero_()
        pool_cv[slot, :, :9].copy_(novo_hist_conv)

    return x_saida, novo_hist_conv


def _reconstruir_estado_gdn_do_slot(
    torch: Any,
    buffers_gpu: dict[str, Any],
    camada: int,
    slot: int,
    write_pos: int,
) -> Any:
    """Reconstrói o estado exato `S [48, 128, 128]` FP32 a partir de `ckpt` + `buf_k/u/g[:write_pos]`.

    @param torch Módulo torch.
    @param buffers_gpu Dicionário de buffers residentes na HBM3.
    @param camada Índice da camada GDN.
    @param slot Índice do slot de estado.
    @param write_pos Cursor `write_pos` atual do slot (`0..16`).
    @return Tensor FP32 `[48, 128, 128]` pronto para continuar a recorrência.
    @llmdoc Permite reaproveitamento de prefixo mesmo após passos de decode sem exigir flush prévio.
    """
    p = f"model.layers.{camada}.linear_attn.replayssm"
    S = buffers_gpu[f"{p}.ckpt"][slot].float().clone()
    if write_pos <= 0:
        return S
    buf_k = buffers_gpu[f"{p}.buf_k"][slot, :, :write_pos, :].float()  # [48, wp, 128]
    buf_u = buffers_gpu[f"{p}.buf_u"][slot, :, :write_pos, :].float()  # [48, wp, 128]
    buf_g = buffers_gpu[f"{p}.buf_g"][slot, :, :write_pos].float()     # [48, wp]
    g_sum = buf_g.sum(dim=-1)  # [48]
    g_cum = torch.cumsum(buf_g, dim=-1)  # [48, wp]
    k_dec = buf_k * torch.exp(g_sum[:, None] - g_cum).unsqueeze(-1)
    S = S * torch.exp(g_sum)[:, None, None] + torch.bmm(k_dec.transpose(1, 2), buf_u)
    return S


def _inverter_triangular_inferior_unitaria_blocos(torch: Any, M_mat: Any) -> Any:
    """Inverte matriz triangular inferior unitária `[N, CS, CS]` FP32 via divisão por blocos `2×2`.

    @param torch Módulo torch.
    @param M_mat Tensor FP32 `[N, CS, CS]` triangular inferior com diagonal igual a `1.0`.
    @return Tensor FP32 `[N, CS, CS]` igual a `M_mat^{-1}`, numericamente estável (zero potências altas).
    @llmdoc Aplica a identidade exata de Schur `[[A, 0], [C, B]]^{-1} = [[A^{-1}, 0], [-B^{-1} C A^{-1}, B^{-1}]]`
            em `log2(CS_pad)` níveis (`1->2->4->8->16->32->64`), evitando o overflow de Newton-Schulz
            sobre matrizes nilpotentes de norma `> 1` em FP32.
    """
    N, CS, _ = M_mat.shape
    device = M_mat.device
    if CS == 1:
        return torch.ones((N, 1, 1), dtype=torch.float32, device=device)

    CS_pad = 1 << (CS - 1).bit_length()
    if CS_pad != CS:
        M_pad = torch.eye(CS_pad, dtype=torch.float32, device=device).unsqueeze(0).expand(N, CS_pad, CS_pad).clone()
        M_pad[:, :CS, :CS] = M_mat
    else:
        M_pad = M_mat

    # T começa como identidade [N, CS_pad, CS_pad]; cada nível dobra o tamanho dos blocos invertidos.
    T = torch.eye(CS_pad, dtype=torch.float32, device=device).unsqueeze(0).expand(N, CS_pad, CS_pad).clone()
    passo = 1
    while passo < CS_pad:
        dobro = 2 * passo
        nb = CS_pad // dobro
        # Reorganiza M_pad e T em [N, nb, 2, passo, nb, 2, passo]; com advanced indexing não-adjacente `idx_b`
        # nos eixos 1 e 4, PyTorch posiciona `nb` no eixo 0: [nb, N, passo, passo] -> achata em [nb * N, passo, passo].
        M_blk = M_pad.view(N, nb, 2, passo, nb, 2, passo)
        T_blk = T.view(N, nb, 2, passo, nb, 2, passo)
        idx_b = torch.arange(nb, device=device)
        M21 = M_blk[:, idx_b, 1, :, idx_b, 0, :].reshape(nb * N, passo, passo)
        if passo == 1:
            T21 = -M21
        else:
            T11 = T_blk[:, idx_b, 0, :, idx_b, 0, :].reshape(nb * N, passo, passo)
            T22 = T_blk[:, idx_b, 1, :, idx_b, 1, :].reshape(nb * N, passo, passo)
            T21 = -torch.bmm(torch.bmm(T22, M21), T11)
        T_blk[:, idx_b, 1, :, idx_b, 0, :] = T21.view(nb, N, passo, passo)
        passo = dobro

    return T[:, :CS, :CS].contiguous()


def _recorrencia_gdn_wy_f32(
    torch: Any,
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    estado_inicial: Any,
) -> tuple[Any, Any]:
    """Executa recorrência DeltaNet chunkwise WY exata em FP32 (`C=64`) usando apenas `torch.bmm`.

    @param torch Módulo torch.
    @param q Tensor FP32 `[L, 48, 128]` (já L2-normalizado e escalado por `1/sqrt(128)`).
    @param k Tensor FP32 `[L, 48, 128]` (já L2-normalizado).
    @param v Tensor FP32 `[L, 48, 128]`.
    @param g Tensor FP32 `[L, 48]` (`<= 0`, log-decay por passo).
    @param beta Tensor FP32 `[L, 48]` (em `(0, 1)`).
    @param estado_inicial Tensor FP32 `[48, 128, 128]`.
    @return Tupla `(core_out [L, 48, 128] FP32, estado_final [48, 128, 128] FP32)`.
    @llmdoc Inverte `(I + A)` estritamente triangular inferior via blocos recursivos `2×2`
            (`_inverter_triangular_inferior_unitaria_blocos`), garantindo estabilidade numérica exata
            em FP32 sem overflow e sem laços sequenciais por token.
    """
    L = int(q.shape[0])
    H = int(q.shape[1])
    D = int(q.shape[2])
    device = q.device

    CS = min(CHUNK_GDN_WY, L)
    num_chunks = (L + CS - 1) // CS
    L_pad = num_chunks * CS
    pad = L_pad - L

    # Transpõe para [H, L, D] / [H, L] e aplica padding neutro (g=0, beta=0, k=0) na cauda.
    q_h = q.transpose(0, 1).contiguous()
    k_h = k.transpose(0, 1).contiguous()
    v_h = v.transpose(0, 1).contiguous()
    g_h = g.transpose(0, 1).contiguous()
    b_h = beta.transpose(0, 1).contiguous()

    if pad > 0:
        q_h = torch.nn.functional.pad(q_h, (0, 0, 0, pad))
        k_h = torch.nn.functional.pad(k_h, (0, 0, 0, pad))
        v_h = torch.nn.functional.pad(v_h, (0, 0, 0, pad))
        g_h = torch.nn.functional.pad(g_h, (0, pad))
        b_h = torch.nn.functional.pad(b_h, (0, pad))

    # Reorganiza em [NC, H, CS, D] / [NC, H, CS] -> achata N = NC * H para bmm em paralelo.
    q_c = q_h.view(H, num_chunks, CS, D).transpose(0, 1).contiguous()
    k_c = k_h.view(H, num_chunks, CS, D).transpose(0, 1).contiguous()
    v_c = v_h.view(H, num_chunks, CS, D).transpose(0, 1).contiguous()
    g_c = g_h.view(H, num_chunks, CS).transpose(0, 1).contiguous()
    b_c = b_h.view(H, num_chunks, CS).transpose(0, 1).contiguous()

    N = num_chunks * H
    q_f = q_c.reshape(N, CS, D)
    k_f = k_c.reshape(N, CS, D)
    v_f = v_c.reshape(N, CS, D)
    g_f = g_c.reshape(N, CS)
    b_f = b_c.reshape(N, CS)

    g_cum = torch.cumsum(g_f, dim=-1)  # [N, CS]
    masc_estrita = torch.tril(torch.ones((CS, CS), dtype=torch.bool, device=device), diagonal=-1)
    masc_causal = torch.tril(torch.ones((CS, CS), dtype=torch.bool, device=device), diagonal=0)
    identidade = torch.eye(CS, dtype=torch.float32, device=device).unsqueeze(0)

    # Matriz estritamente triangular inferior A = beta_i * exp(g_cum_i - g_cum_j) * (k_i . k_j) para i > j.
    g_diff = (g_cum[:, :, None] - g_cum[:, None, :]).masked_fill(~masc_estrita.unsqueeze(0), 0.0)
    decay_estrito = torch.exp(g_diff).masked_fill(~masc_estrita.unsqueeze(0), 0.0)
    kk = torch.bmm(k_f, k_f.transpose(1, 2))
    A = (b_f[:, :, None] * decay_estrito) * kk

    # Inversão exata e numericamente estável de M = I + A (HIP em LDS quando disponível; fallback Schur 2x2).
    lib = _obter_lib_prefill_hip(exigir=bool(A.is_cuda))
    if lib is not None and A.is_cuda and hasattr(lib, "mk_gdn_wy_inv64_f32") and CS <= 64:
        A_c = A.contiguous()
        T_inv = torch.empty_like(A_c)
        stream = torch.cuda.current_stream().cuda_stream
        if lib.mk_gdn_wy_inv64_f32(A_c.data_ptr(), T_inv.data_ptr(), N, CS, stream) != 0:
            raise RuntimeError("mk_gdn_wy_inv64_f32 failed")
    else:
        M_mat = identidade + A
        T_inv = _inverter_triangular_inferior_unitaria_blocos(torch, M_mat)

    # Fatores WY por chunk (todos os chunks em paralelo!).
    w_all = torch.bmm(T_inv, k_f * (b_f * torch.exp(g_cum))[:, :, None]).view(num_chunks, H, CS, D)
    u_all = torch.bmm(T_inv, v_f * b_f[:, :, None]).view(num_chunks, H, CS, D)

    # Matriz intra-chunk (q_i . k_j) * exp(g_cum_i - g_cum_j) para i >= j (todos os chunks em paralelo!).
    g_diff_c = (g_cum[:, :, None] - g_cum[:, None, :]).masked_fill(~masc_causal.unsqueeze(0), 0.0)
    attn_intra_all = (torch.bmm(q_f, k_f.transpose(1, 2)) * torch.exp(g_diff_c)).masked_fill(
        ~masc_causal.unsqueeze(0), 0.0
    ).view(num_chunks, H, CS, CS)

    q_dec_all = (q_f * torch.exp(g_cum)[:, :, None]).view(num_chunks, H, CS, D)
    g_fim_all = g_cum[:, -1].view(num_chunks, H)
    decay_fim_all = torch.exp(g_fim_all).contiguous()  # [NC, H]
    k_dec_all = (k_f * torch.exp(g_cum[:, -1:] - g_cum)[:, :, None]).view(num_chunks, H, CS, D)

    # Recorrência entre chunks com estado `S [128, 16]` (8 CTAs/cabeça, 16 KiB LDS) e split BF16 em 2 termos (hi+lo) no MFMA 16x16x16.
    S = estado_inicial.float().contiguous()
    if lib is not None and S.is_cuda and hasattr(lib, "mk_gdn_wy_interchunk_bf16_mfma") and D == 128 and CS <= 64:
        w_bf = w_all.to(dtype=torch.bfloat16).contiguous()
        u_bf = u_all.to(dtype=torch.bfloat16).contiguous()
        q_bf = q_dec_all.to(dtype=torch.bfloat16).contiguous()
        k_bf = k_dec_all.to(dtype=torch.bfloat16).contiguous()
        att_bf = attn_intra_all.to(dtype=torch.bfloat16).contiguous()
        core_bf = torch.empty((L, H, D), dtype=torch.bfloat16, device=device)
        stream = torch.cuda.current_stream().cuda_stream
        if (
            lib.mk_gdn_wy_interchunk_bf16_mfma(
                w_bf.data_ptr(),
                u_bf.data_ptr(),
                q_bf.data_ptr(),
                k_bf.data_ptr(),
                att_bf.data_ptr(),
                decay_fim_all.data_ptr(),
                S.data_ptr(),
                core_bf.data_ptr(),
                num_chunks,
                H,
                CS,
                L,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_gdn_wy_interchunk_bf16_mfma failed")
        return core_bf.float(), S
    saidas = torch.empty((num_chunks, H, CS, D), dtype=torch.float32, device=device)
    if lib is not None and S.is_cuda and hasattr(lib, "mk_gdn_wy_interchunk_mfma_f32") and D == 128 and CS <= 64:
        w_c = w_all.contiguous()
        u_c = u_all.contiguous()
        q_c_t = q_dec_all.contiguous()
        k_c_t = k_dec_all.contiguous()
        att_c = attn_intra_all.contiguous()
        stream = torch.cuda.current_stream().cuda_stream
        if (
            lib.mk_gdn_wy_interchunk_mfma_f32(
                w_c.data_ptr(),
                u_c.data_ptr(),
                q_c_t.data_ptr(),
                k_c_t.data_ptr(),
                att_c.data_ptr(),
                decay_fim_all.data_ptr(),
                S.data_ptr(),
                saidas.data_ptr(),
                num_chunks,
                H,
                CS,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_gdn_wy_interchunk_mfma_f32 failed")
    else:
        decay_4d = decay_fim_all[:, :, None, None]
        for c_idx in range(num_chunks):
            v_new = u_all[c_idx] - torch.bmm(w_all[c_idx], S)
            saidas[c_idx] = torch.bmm(q_dec_all[c_idx], S) + torch.bmm(attn_intra_all[c_idx], v_new)
            S = S * decay_4d[c_idx] + torch.bmm(k_dec_all[c_idx].transpose(1, 2), v_new)

    core_out = saidas.transpose(0, 1).reshape(H, L_pad, D)[:, :L, :].transpose(0, 1).contiguous()
    return core_out, S


def _aplicar_bloco_gdn(
    torch: Any,
    mixed: Any,
    *,
    camada: int,
    slot: int,
    pesos_gpu: dict[str, Any],
    buffers_gpu: dict[str, Any],
    estado_S: Any,
    hist_conv: Any,
    atualizar_pools: bool,
) -> tuple[Any, Any, Any]:
    """Executa uma camada GDN completa em lote (`L` tokens) e atualiza o estado recorrente.

    @param torch Módulo torch.
    @param mixed Entrada misturada pelo HC BF16 `[L, 2560]`.
    @param camada Índice da camada GDN (`0..47`, fora de `CAMADAS_QSA_QWEN38`).
    @param slot Índice do slot de estado.
    @param pesos_gpu Pesos residentes na HBM3.
    @param buffers_gpu Buffers de estado residentes na HBM3.
    @param estado_S Estado recorrente `[48, 128, 128]` FP32 de entrada.
    @param hist_conv Histórico conv1d `[10240, 3]` BF16 de entrada.
    @param atualizar_pools Se True, grava `conv.pool` e `replayssm.ckpt` no `slot`.
    @return Tupla `(saida_bloco [L, 2560] BF16, novo_S [48, 128, 128] FP32, novo_hist_conv [10240, 3] BF16)`.
    @llmdoc Reproduz `in_proj_qkvzba` -> `conv1d+SiLU` -> `l2norm(Q)/sqrt(128), l2norm(K)` -> `g, beta`
            -> recorrência WY -> `rmsnorm(core, norm.weight) * sigmoid(z)` -> `out_proj`.
            Evita `.contiguous()` redundantes em saídas de `F.linear`/`torch.bmm` e libera intermediários
            mortos no mesmo stream HIP para reduzir pico transitório de HBM3.
    """
    F = torch.nn.functional
    L = int(mixed.shape[0])
    p = f"model.layers.{camada}.linear_attn"

    qkvzba = _garantir_contiguo(F.linear(mixed, pesos_gpu[f"{p}.in_proj_qkvzba.weight"]))

    lib = _obter_lib_prefill_hip(exigir=bool(qkvzba.is_cuda))
    w_conv_2d = pesos_gpu[f"{p}.conv1d.weight"]  # [10240, 4] BF16 contíguo

    # Caminho HIP 100% fundido (conv1d+SiLU coalescido em 256 canais + preparar_chunks + WY MFMA BF16
    # com split hi+lo pré-calculado em 16 KiB LDS e 8 CTAs/cabeça).
    usar_hip_wy = (
        lib is not None
        and qkvzba.is_cuda
        and hasattr(lib, "mk_gdn_conv1d_silu_bf16")
        and hasattr(lib, "mk_gdn_preparar_chunks_bf16")
        and hasattr(lib, "mk_gdn_wy_prep_inv_attn_bf16")
        and hasattr(lib, "mk_gdn_escalar_wy_bf16")
        and hasattr(lib, "mk_gdn_wy_interchunk_bf16_mfma")
    )
    if usar_hip_wy:
        stream = torch.cuda.current_stream().cuda_stream
        H_gdn = 48
        D_gdn = 128
        CS = min(CHUNK_GDN_WY, L)
        num_chunks = (L + CS - 1) // CS
        N_mat = num_chunks * H_gdn
        dev = qkvzba.device

        q_c = torch.empty((N_mat, CS, D_gdn), dtype=torch.bfloat16, device=dev)
        k_c = torch.empty((N_mat, CS, D_gdn), dtype=torch.bfloat16, device=dev)
        v_c = torch.empty((N_mat, CS, D_gdn), dtype=torch.bfloat16, device=dev)
        g_c = torch.empty((N_mat, CS), dtype=torch.float32, device=dev)
        b_c = torch.empty((N_mat, CS), dtype=torch.float32, device=dev)
        hist_c = _garantir_contiguo(hist_conv)
        novo_hist_conv = torch.empty((10240, 3), dtype=torch.bfloat16, device=dev)

        a_log_bf = _obter_peso_bf16_pequeno_cache(torch, pesos_gpu[f"{p}.A_log"])
        dt_bias_bf = _obter_peso_bf16_pequeno_cache(torch, pesos_gpu[f"{p}.dt_bias"])

        conv_out = torch.empty((L, 10240), dtype=torch.bfloat16, device=dev)
        if (
            lib.mk_gdn_conv1d_silu_bf16(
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
            raise RuntimeError("mk_gdn_conv1d_silu_bf16 failed")
        if (
            lib.mk_gdn_preparar_chunks_bf16(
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
            raise RuntimeError("mk_gdn_preparar_chunks_bf16 failed")
        del conv_out

        kk_bf = _garantir_contiguo(torch.bmm(k_c, k_c.transpose(1, 2)))
        qk_bf = _garantir_contiguo(torch.bmm(q_c, k_c.transpose(1, 2)))

        t_inv_bf = torch.empty((N_mat, CS, CS), dtype=torch.bfloat16, device=dev)
        att_bf = torch.empty((N_mat, CS, CS), dtype=torch.bfloat16, device=dev)
        g_cum = torch.empty((N_mat, CS), dtype=torch.float32, device=dev)
        decay_fim = torch.empty((num_chunks, H_gdn), dtype=torch.float32, device=dev)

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
        del kk_bf, qk_bf, g_c

        q_dec_bf = torch.empty_like(q_c)
        k_dec_bf = torch.empty_like(k_c)
        k_sc_bf = torch.empty_like(k_c)
        v_sc_bf = torch.empty_like(v_c)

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
        del q_c, k_c, v_c, g_cum, b_c

        w_bf = _garantir_contiguo(torch.bmm(t_inv_bf, k_sc_bf))
        u_bf = _garantir_contiguo(torch.bmm(t_inv_bf, v_sc_bf))
        del t_inv_bf, k_sc_bf, v_sc_bf

        novo_S = (
            estado_S
            if (estado_S.dtype == torch.float32 and estado_S.is_contiguous())
            else estado_S.to(dtype=torch.float32).contiguous()
        )
        core_bf = torch.empty((L, H_gdn, D_gdn), dtype=torch.bfloat16, device=dev)
        if (
            lib.mk_gdn_wy_interchunk_bf16_mfma(
                w_bf.data_ptr(),
                u_bf.data_ptr(),
                q_dec_bf.data_ptr(),
                k_dec_bf.data_ptr(),
                att_bf.data_ptr(),
                decay_fim.data_ptr(),
                novo_S.data_ptr(),
                core_bf.data_ptr(),
                num_chunks,
                H_gdn,
                CS,
                L,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_gdn_wy_interchunk_bf16_mfma failed")
        del w_bf, u_bf, q_dec_bf, k_dec_bf, att_bf, decay_fim
        core = core_bf
    else:
        b_raw = qkvzba[:, 16384:16432]
        a_raw = qkvzba[:, 16432:16480]
        qkv = qkvzba[:, :10240]
        qkv_t = qkv.transpose(0, 1).contiguous()  # [10240, L]
        entrada_conv = torch.cat([hist_conv, qkv_t], dim=1)  # [10240, 3 + L]
        novo_hist_conv = entrada_conv[:, -3:].contiguous()
        w_conv = w_conv_2d.view(10240, 1, 4)
        conv_bruto = F.conv1d(entrada_conv.unsqueeze(0), w_conv, groups=10240).squeeze(0)  # [10240, L]
        conv_out = F.silu(conv_bruto.float()).to(dtype=torch.bfloat16).transpose(0, 1).contiguous()

        q = conv_out[:, :2048].view(L, 16, 128).float()
        k = conv_out[:, 2048:4096].view(L, 16, 128).float()
        v = conv_out[:, 4096:10240].view(L, 48, 128).float()

        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * (128.0 ** -0.5)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
        q_exp = q.repeat_interleave(3, dim=1)
        k_exp = k.repeat_interleave(3, dim=1)

        a_log = pesos_gpu[f"{p}.A_log"].float()
        dt_bias = pesos_gpu[f"{p}.dt_bias"].float()
        g = -torch.exp(a_log).unsqueeze(0) * F.softplus(a_raw.float() + dt_bias.unsqueeze(0))
        beta = torch.sigmoid(b_raw.float()).to(dtype=torch.bfloat16).float()

        core, novo_S = _recorrencia_gdn_wy_f32(torch, q_exp, k_exp, v, g, beta, estado_S)

    w_norm = pesos_gpu[f"{p}.norm.weight"]
    if lib is not None and core.is_cuda and hasattr(lib, "mk_gdn_gate_rmsnorm_bf16"):
        stream = torch.cuda.current_stream().cuda_stream
        core_c = _garantir_bf16_contiguo(torch, core)
        gated = torch.empty((L, 6144), dtype=torch.bfloat16, device=qkvzba.device)
        if (
            lib.mk_gdn_gate_rmsnorm_bf16(
                core_c.data_ptr(),
                qkvzba.data_ptr(),
                w_norm.data_ptr(),
                gated.data_ptr(),
                L,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_gdn_gate_rmsnorm_bf16 failed")
    else:
        z = qkvzba[:, 10240:16384]
        core_bf16 = core.to(dtype=torch.bfloat16)
        normed = _rmsnorm_padrao(torch, core_bf16, w_norm)
        gated = (normed.float() * torch.sigmoid(z.view(L, 48, 128).float())).to(dtype=torch.bfloat16).view(L, 6144)
    saida = F.linear(gated, pesos_gpu[f"{p}.out_proj.weight"])

    if atualizar_pools:
        pool_conv = buffers_gpu[f"{p}.conv_state"]
        pool_conv[slot].zero_()
        pool_conv[slot, :, :3].copy_(novo_hist_conv)
        buffers_gpu[f"{p}.replayssm.ckpt"][slot].copy_(novo_S)

    return saida, novo_S, novo_hist_conv


def _aplicar_bloco_qsa(
    torch: Any,
    mixed: Any,
    *,
    prefixo_camada: str,
    inicio_pos: int,
    pagina_base: int,
    pesos_gpu: dict[str, Any],
    buffers_gpu: dict[str, Any],
    cos_cache: Any,
    sin_cache: Any,
    rope_deslocamento: int = 0,
    paginas_slot: Any = None,
    posicoes_mrope_3d: Any = None,
    mrope_section: tuple[int, int, int] = (11, 11, 10),
    mrope_interleaved: bool = True,
    slot: int = 0,
) -> Any:
    """Executa uma camada QSA completa em lote (`L` tokens), gravando caches KV/raw/compressed no slot.

    @param torch Módulo torch.
    @param mixed Entrada misturada pelo HC BF16 `[L, 2560]`.
    @param prefixo_camada Ex.: `'model.layers.3.self_attn'` ou `'draft::model.layers.0.self_attn'`.
    @param inicio_pos Posição lógica inicial do chunk atual na sequência.
    @param pagina_base Índice físico da página 0 deste slot (`slot * colunas_por_slot`, usado se `paginas_slot` for None).
    @param pesos_gpu Pesos residentes na HBM3.
    @param buffers_gpu Buffers de estado residentes na HBM3.
    @param cos_cache Tabela RoPE cos BF16 `[max_pos, 32]`.
    @param sin_cache Tabela RoPE sin BF16 `[max_pos, 32]`.
    @param rope_deslocamento `0` para target, `1` para draft MTP (`qsa_pooling_unico.h:113`), ou deslocamento com `mrope_delta`.
    @param paginas_slot Tensor `torch.int64` `[n_paginas]` na GPU mapeando página lógica -> página física (pool paginado).
    @param posicoes_mrope_3d Tensor/array opcional `[3, >= fim_pos]` (`int64`) com posições 3D M-RoPE `[T, H, W]`.
           Quando `None` (texto puro), aplica fatiamento direto em `cos_cache`/`sin_cache` com zero overhead.
    @param mrope_section Seções `(t, h, w)` do M-RoPE somando `32` (padrão `(11, 11, 10)`).
    @param mrope_interleaved Se `True`, usa intercalação `T, H, W, ...` canônica de 3D M-RoPE (`flash_decode.hip` / `qwen4_decode.hip`).
    @return Saída da projeção `o_proj` BF16 `[L, 2560]`.
    @llmdoc Para `fim_pos <= LIMIAR_QSA_FLASH_CAUSAL` (2048 = budget exato QSA `512 * 4`) executa FlashAttention causal
            direta (com sub-blocos `<= 256` queries quando `inicio_pos > 0` para pico transitório `< 64 MiB`);
            acima de 2048 executa seleção esparsa QSA de 512 grupos comprimidos (2048 tokens) + cauda local com scores do
            indexer em FP32, suportando pool paginado dinâmico até 262.144 tokens sem matriz de atenção quadrática.
            Quando `PREFILL_QSA_DESACOPLAR_MALL != "0"` (padrão ON) e o indexer HIP está ativo, desacopla em 2 passadas
            com mesma aritmética por query: Passada 1 calcula `top_g_all [L, k_top]` (pico adicional de `64 MiB` em
            `L=16384` coexistindo com `scores_scratch` de até `128 MiB` durante a Passada 1) e libera `scores_scratch`;
            Passada 2 lança `mk_qsa_atencao_esparsa_prefill_bf16` uma única vez com `nb=L` (evitando intercalar escritas
            de `scores_scratch` entre leituras de `k_cache`/`v_cache` e reduzindo lançamentos; validado em silício na
            MI300X com `+1,81%` em `64k` e `+4,37%` / `-435,3 ms` em `128k`, `32/32` tokens greedy idênticos).
            Quando `PREFILL_QSA_FUNDIR_QKV_IDX=1` (padrão OFF por orçamento HBM3 de 817,5 MiB nas 12 camadas QSA do
            target (+ 68,125 MiB na camada draft = ~885,6 MiB no total) contra 12–18 GiB livres; `torch.cat` por chunk
            leria + gravaria `2 × 68,125 = 136,25 MiB` contra economia de `80,00 MiB` de releitura de `mixed`, gerando
            perda líquida de `+56,25 MiB`/camada/chunk) e o export ABI v6
            `mk_qsa_prefill_norm_rope_scatter_strided_bf16` está disponível, funde `qkv_proj + index_qk_proj` em 1 GEMM
            com peso pré-concatenado 1× em cache e despacho 100% zero-copy (zero `.contiguous()`).
    """
    F = torch.nn.functional
    L = int(mixed.shape[0])
    fim_pos = inicio_pos + L
    device = mixed.device
    p = prefixo_camada

    lib = _obter_lib_prefill_hip(exigir=bool(mixed.is_cuda))
    w_qkv = pesos_gpu[f"{p}.qkv_proj.weight"]
    w_idx = pesos_gpu[f"{p}.indexer.index_qk_proj.weight"]
    tem_strided_hip = (
        lib is not None
        and mixed.is_cuda
        and hasattr(lib, "mk_qsa_prefill_norm_rope_scatter_strided_bf16")
    )
    fundir_qkv_idx = (
        _flag_env_ativa(ENV_QSA_FUNDIR_QKV_IDX, padrao=False)
        and (tem_strided_hip or not mixed.is_cuda)
        and w_qkv.ndim == 2
        and w_idx.ndim == 2
        and int(w_qkv.shape[1]) == int(w_idx.shape[1])
        and w_qkv.dtype == w_idx.dtype
        and w_qkv.device == w_idx.device
    )

    qkv_idx: Any = None
    d_qkv = int(w_qkv.shape[0])
    if fundir_qkv_idx:
        w_qkv_idx = _obter_w_qkv_idx_cache(torch, w_qkv, w_idx, contexto=p)
        if w_qkv_idx is not None:
            qkv_idx = F.linear(mixed, w_qkv_idx)
            qkv = qkv_idx[:, :d_qkv]
            idx_qk = qkv_idx[:, d_qkv:]
        else:
            # Recuo já contabilizado (`_RECUSAS_CACHE_W_QKV_IDX_INFERENCIA`) e registrado em warning.
            fundir_qkv_idx = False
            qkv = F.linear(mixed, w_qkv)
    else:
        qkv = F.linear(mixed, w_qkv)

    if posicoes_mrope_3d is None:
        pos_rope_ini = inicio_pos + rope_deslocamento
        pos_rope_fim = fim_pos + rope_deslocamento
        cos_chunk = cos_cache[pos_rope_ini:pos_rope_fim]
        sin_chunk = sin_cache[pos_rope_ini:pos_rope_fim]
    else:
        pos_3d_chunk = posicoes_mrope_3d[:, inicio_pos:fim_pos]
        if rope_deslocamento != 0:
            pos_3d_chunk = pos_3d_chunk + int(rope_deslocamento)
        cos_chunk, sin_chunk = montar_cos_sin_mrope_3d(
            pos_3d_chunk,
            cos_cache,
            sin_cache,
            mrope_section=mrope_section,
            interleaved=mrope_interleaved,
        )

    # Grava K/V nas páginas do slot (paginadas dinamicamente quando `paginas_slot` é fornecido).
    k_cache = buffers_gpu[f"{p}.k_cache"]
    v_cache = buffers_gpu[f"{p}.v_cache"]
    k_flat = k_cache.view(-1, 2, 256)
    v_flat = v_cache.view(-1, 2, 256)

    # Indexer Q/K + gravação de raw_key_cache e compressed_key_cache (grupos completos de 4 tokens).
    if not fundir_qkv_idx:
        idx_qk = F.linear(mixed, w_idx)

    raw_cache = buffers_gpu[f"{p}.raw_key_cache"]
    usar_raw_cauda = bool(
        raw_cache.ndim == 3 and int(raw_cache.shape[1]) == 64 and int(raw_cache.shape[2]) == 128
    )
    n_slots_raw = int(raw_cache.shape[0]) if usar_raw_cauda else 0
    slot_ef = int(slot)
    if usar_raw_cauda and (slot_ef < 0 or slot_ef >= n_slots_raw):
        raise ValueError(
            f"slot out of range in circular raw_key_cache ({p}): slot={slot_ef}, n_slots={n_slots_raw}"
        )
    raw_flat = None if usar_raw_cauda else raw_cache.view(-1, 128)
    comp_cache = buffers_gpu[f"{p}.compressed_key_cache"]
    comp_flat = comp_cache.view(-1, 128)

    g_ini = inicio_pos // RATIO_QSA
    g_fim = fim_pos // RATIO_QSA  # exclusivo: requer 4*g + 3 < fim_pos => g < fim_pos // 4
    n_pags_uso = (fim_pos + PAGINA_QSA - 1) // PAGINA_QSA
    precisa_iq = fim_pos > LIMIAR_QSA_FLASH_CAUSAL
    iq_rope: Any = None
    qkv_c: Any = None
    pags_i64: Any = None
    if paginas_slot is not None:
        if int(paginas_slot.shape[0]) < n_pags_uso:
            raise ValueError(
                f"paginas_slot insufficient for fim_pos={fim_pos}: "
                f"got={int(paginas_slot.shape[0])}, required>={n_pags_uso}"
            )
        pags_i64 = (
            paginas_slot
            if (paginas_slot.dtype == torch.int64 and paginas_slot.is_contiguous())
            else paginas_slot.to(dtype=torch.int64).contiguous()
        )

    usar_hip_qsa_pre = (
        lib is not None
        and mixed.is_cuda
        and (
            hasattr(lib, "mk_qsa_prefill_norm_rope_scatter_strided_bf16")
            if fundir_qkv_idx
            else hasattr(lib, "mk_qsa_prefill_norm_rope_scatter_bf16")
        )
        and (
            hasattr(lib, "mk_qsa_prefill_pool_comp_cauda_bf16")
            if usar_raw_cauda
            else hasattr(lib, "mk_qsa_prefill_pool_comp_bf16")
        )
    )
    if usar_hip_qsa_pre:
        # Caminho HIP fundido (ABI v5 contíguo ou ABI v6 strided zero-copy): RMSNorm + RoPE-64 (1D ou 3D)
        # + scatter direto de K/V/(raw paginado) + idx_q em 1 único kernel de 0-spill, seguido por `pool_comp`.
        if int(cos_chunk.shape[0]) < L or int(sin_chunk.shape[0]) < L:
            raise ValueError(
                f"cos_chunk/sin_chunk insufficient for L={L}: "
                f"cos={tuple(cos_chunk.shape)}, sin={tuple(sin_chunk.shape)}"
            )
        stream = torch.cuda.current_stream().cuda_stream
        cos_c = _garantir_bf16_contiguo(torch, cos_chunk)
        sin_c = _garantir_bf16_contiguo(torch, sin_chunk)
        w_qn_c = _garantir_bf16_contiguo(torch, pesos_gpu[f"{p}.q_norm.weight"])
        w_kn_c = _garantir_bf16_contiguo(torch, pesos_gpu[f"{p}.k_norm.weight"])
        pag_ptr = int(pags_i64.data_ptr()) if pags_i64 is not None else 0

        q_rope = torch.empty((L, 24, 256), dtype=torch.bfloat16, device=device)
        if precisa_iq:
            w_iqn_c = _garantir_bf16_contiguo(torch, pesos_gpu[f"{p}.indexer.q_layernorm.weight"])
            iq_rope = torch.empty((L, 4, 128), dtype=torch.bfloat16, device=device)
            w_iqn_ptr = int(w_iqn_c.data_ptr())
            iq_out_ptr = int(iq_rope.data_ptr())
        else:
            w_iqn_ptr = 0
            iq_out_ptr = 0

        raw_ptr_scatter = 0 if usar_raw_cauda else int(raw_cache.data_ptr())
        idx_qk_ref_vivo: Any = None
        if fundir_qkv_idx:
            # Zero-copy ABI v6: passa `qkv_idx` diretamente com `stride_qkv = stride_idx_qk = qkv_idx.shape[1]`
            # (sem `.contiguous()` nas fatias `qkv`/`idx_qk`; `attn_gate` reutiliza `qkv_c` com o mesmo stride!).
            qkv_idx_c = _garantir_bf16_contiguo(torch, qkv_idx)
            stride_tot = int(qkv_idx_c.shape[1])
            qkv_ptr = int(qkv_idx_c.data_ptr())
            idx_qk_ptr = qkv_ptr + d_qkv * 2
            stride_idx_ef = stride_tot
            rc_pre = lib.mk_qsa_prefill_norm_rope_scatter_strided_bf16(
                qkv_ptr,
                w_qn_c.data_ptr(),
                w_kn_c.data_ptr(),
                cos_c.data_ptr(),
                sin_c.data_ptr(),
                pag_ptr,
                q_rope.data_ptr(),
                k_cache.data_ptr(),
                v_cache.data_ptr(),
                idx_qk_ptr,
                w_iqn_ptr,
                raw_ptr_scatter,
                iq_out_ptr,
                L,
                24,
                inicio_pos,
                int(pagina_base),
                stride_tot,
                stride_tot,
                stream,
            )
            if rc_pre != 0:
                raise RuntimeError(
                    f"mk_qsa_prefill_norm_rope_scatter_strided_bf16 failed with HIP code {rc_pre}"
                )
            qkv_c = qkv_idx_c
            idx_qk_ref_vivo = qkv_idx_c
            del idx_qk, qkv_idx
        else:
            qkv_c = _garantir_bf16_contiguo(torch, qkv)
            idx_qk_c = _garantir_bf16_contiguo(torch, idx_qk)
            idx_qk_ptr = int(idx_qk_c.data_ptr())
            stride_idx_ef = int(idx_qk_c.shape[1])
            rc_pre = lib.mk_qsa_prefill_norm_rope_scatter_bf16(
                qkv_c.data_ptr(),
                w_qn_c.data_ptr(),
                w_kn_c.data_ptr(),
                cos_c.data_ptr(),
                sin_c.data_ptr(),
                pag_ptr,
                q_rope.data_ptr(),
                k_cache.data_ptr(),
                v_cache.data_ptr(),
                idx_qk_ptr,
                w_iqn_ptr,
                raw_ptr_scatter,
                iq_out_ptr,
                L,
                24,
                inicio_pos,
                int(pagina_base),
                stream,
            )
            if rc_pre != 0:
                raise RuntimeError(f"mk_qsa_prefill_norm_rope_scatter_bf16 failed with HIP code {rc_pre}")
            idx_qk_ref_vivo = idx_qk_c if usar_raw_cauda else None
            del idx_qk, idx_qk_c

        w_ikn_ptr = 0
        cos_pc_ptr = 0
        sin_pc_ptr = 0
        usar_tab_dir = 1
        w_ikn_c: Any = None
        cos_pc: Any = None
        sin_pc: Any = None
        if g_fim > g_ini:
            w_ikn_c = _garantir_bf16_contiguo(torch, pesos_gpu[f"{p}.indexer.k_layernorm.weight"])
            if posicoes_mrope_3d is None:
                max_pos_comp = max(0, (g_fim - 1) * RATIO_QSA + int(rope_deslocamento))
                if int(cos_cache.shape[0]) <= max_pos_comp or int(sin_cache.shape[0]) <= max_pos_comp:
                    raise ValueError(
                        f"cos_cache/sin_cache insufficient for pool_comp (max_pos={max_pos_comp}): "
                        f"cos={tuple(cos_cache.shape)}, sin={tuple(sin_cache.shape)}"
                    )
                cos_pc = _garantir_bf16_contiguo(torch, cos_cache)
                sin_pc = _garantir_bf16_contiguo(torch, sin_cache)
                usar_tab_dir = 1
            else:
                g_vec = torch.arange(g_ini, g_fim, dtype=torch.long, device=device)
                pos_comp_3d = posicoes_mrope_3d[:, g_vec * RATIO_QSA]
                if rope_deslocamento != 0:
                    pos_comp_3d = pos_comp_3d + int(rope_deslocamento)
                cos_pc_raw, sin_pc_raw = montar_cos_sin_mrope_3d(
                    pos_comp_3d,
                    cos_cache,
                    sin_cache,
                    mrope_section=mrope_section,
                    interleaved=mrope_interleaved,
                )
                if int(cos_pc_raw.shape[0]) < (g_fim - g_ini) or int(sin_pc_raw.shape[0]) < (g_fim - g_ini):
                    raise ValueError(
                        f"3D cos_pc/sin_pc insufficient for n_grupos={g_fim - g_ini}: "
                        f"cos={tuple(cos_pc_raw.shape)}, sin={tuple(sin_pc_raw.shape)}"
                    )
                cos_pc = _garantir_bf16_contiguo(torch, cos_pc_raw)
                sin_pc = _garantir_bf16_contiguo(torch, sin_pc_raw)
                usar_tab_dir = 0
            w_ikn_ptr = int(w_ikn_c.data_ptr())
            cos_pc_ptr = int(cos_pc.data_ptr())
            sin_pc_ptr = int(sin_pc.data_ptr())

        if usar_raw_cauda:
            rc_pc = lib.mk_qsa_prefill_pool_comp_cauda_bf16(
                raw_cache.data_ptr(),
                idx_qk_ptr,
                w_ikn_ptr,
                cos_pc_ptr,
                sin_pc_ptr,
                pag_ptr,
                comp_cache.data_ptr(),
                g_ini,
                g_fim,
                inicio_pos,
                L,
                stride_idx_ef,
                slot_ef,
                n_slots_raw,
                int(rope_deslocamento),
                usar_tab_dir,
                int(pagina_base),
                stream,
            )
            if rc_pc != 0:
                raise RuntimeError(f"mk_qsa_prefill_pool_comp_cauda_bf16 failed with HIP code {rc_pc}")
        elif g_fim > g_ini:
            rc_pc = lib.mk_qsa_prefill_pool_comp_bf16(
                raw_cache.data_ptr(),
                w_ikn_ptr,
                cos_pc_ptr,
                sin_pc_ptr,
                pag_ptr,
                comp_cache.data_ptr(),
                g_ini,
                g_fim,
                int(rope_deslocamento),
                usar_tab_dir,
                int(pagina_base),
                stream,
            )
            if rc_pc != 0:
                raise RuntimeError(f"mk_qsa_prefill_pool_comp_bf16 failed with HIP code {rc_pc}")
        del idx_qk_ref_vivo
    else:
        idx_q = idx_qk[:, 0:512].view(L, 4, 128)
        idx_k = idx_qk[:, 512:640]  # [L, 128]
        q_raw = qkv[:, 6144:12288].view(L, 24, 256)
        k_raw = qkv[:, 12288:12800].view(L, 2, 256)
        v_raw = qkv[:, 12800:13312].view(L, 2, 256)

        q_norm = _gemma_rmsnorm(torch, q_raw, pesos_gpu[f"{p}.q_norm.weight"])
        k_norm = _gemma_rmsnorm(torch, k_raw, pesos_gpu[f"{p}.k_norm.weight"])
        q_rope = _aplicar_rope_64(q_norm, cos_chunk, sin_chunk)
        k_rope = _aplicar_rope_64(k_norm, cos_chunk, sin_chunk)

        if usar_raw_cauda:
            if paginas_slot is not None:
                pos_vec = torch.arange(inicio_pos, fim_pos, dtype=torch.long, device=device)
                slots_fis = paginas_slot[pos_vec // PAGINA_QSA] * PAGINA_QSA + (pos_vec % PAGINA_QSA)
                k_flat[slots_fis] = k_rope
                v_flat[slots_fis] = v_raw
            else:
                slot_ini = pagina_base * PAGINA_QSA + inicio_pos
                slot_fim = pagina_base * PAGINA_QSA + fim_pos
                k_flat[slot_ini:slot_fim].copy_(k_rope)
                v_flat[slot_ini:slot_fim].copy_(v_raw)

            if g_fim > g_ini:
                n_grupos = g_fim - g_ini
                pos_g0 = g_ini * RATIO_QSA
                if pos_g0 < inicio_pos:
                    k_ant = inicio_pos - pos_g0
                    idx_anel_ant = torch.arange(pos_g0, inicio_pos, dtype=torch.long, device=device) & 63
                    bloco_raw = torch.cat([raw_cache[slot_ef, idx_anel_ant], idx_k[: g_fim * RATIO_QSA - inicio_pos]], dim=0)
                else:
                    bloco_raw = idx_k[pos_g0 - inicio_pos : g_fim * RATIO_QSA - inicio_pos]
                raw_grupos = bloco_raw.view(n_grupos, RATIO_QSA, 128)
                pooled = raw_grupos.float().mean(dim=1).to(dtype=torch.bfloat16)
                pooled_norm = _gemma_rmsnorm(torch, pooled, pesos_gpu[f"{p}.indexer.k_layernorm.weight"])
                g_vec = torch.arange(g_ini, g_fim, dtype=torch.long, device=device)
                if posicoes_mrope_3d is None:
                    pos_comp = g_vec * RATIO_QSA + rope_deslocamento
                    cos_comp = cos_cache[pos_comp]
                    sin_comp = sin_cache[pos_comp]
                else:
                    pos_comp_3d = posicoes_mrope_3d[:, g_vec * RATIO_QSA]
                    if rope_deslocamento != 0:
                        pos_comp_3d = pos_comp_3d + int(rope_deslocamento)
                    cos_comp, sin_comp = montar_cos_sin_mrope_3d(
                        pos_comp_3d,
                        cos_cache,
                        sin_cache,
                        mrope_section=mrope_section,
                        interleaved=mrope_interleaved,
                    )
                pooled_rope = _aplicar_rope_64(pooled_norm, cos_comp, sin_comp)
                if paginas_slot is not None:
                    p_vec = paginas_slot[g_vec // PAGINA_COMPRIMIDA_QSA]
                    g_in_pag = g_vec % PAGINA_COMPRIMIDA_QSA
                    cslots_fis = p_vec * PAGINA_COMPRIMIDA_QSA + g_in_pag
                    comp_flat[cslots_fis] = pooled_rope
                else:
                    cslot_ini = pagina_base * PAGINA_COMPRIMIDA_QSA + g_ini
                    comp_flat[cslot_ini : cslot_ini + n_grupos].copy_(pooled_rope)

            n_cauda = min(L, 64)
            idx_cauda = torch.arange(fim_pos - n_cauda, fim_pos, dtype=torch.long, device=device) & 63
            raw_cache[slot_ef, idx_cauda] = idx_k[L - n_cauda : L]
        elif paginas_slot is not None:
            assert raw_flat is not None
            pos_vec = torch.arange(inicio_pos, fim_pos, dtype=torch.long, device=device)
            slots_fis = paginas_slot[pos_vec // PAGINA_QSA] * PAGINA_QSA + (pos_vec % PAGINA_QSA)
            k_flat[slots_fis] = k_rope
            v_flat[slots_fis] = v_raw
            raw_flat[slots_fis] = idx_k

            if g_fim > g_ini:
                g_vec = torch.arange(g_ini, g_fim, dtype=torch.long, device=device)
                p_vec = paginas_slot[g_vec // PAGINA_COMPRIMIDA_QSA]
                g_in_pag = g_vec % PAGINA_COMPRIMIDA_QSA
                raw_grupos = raw_cache.view(-1, PAGINA_COMPRIMIDA_QSA, RATIO_QSA, 128)[p_vec, g_in_pag]
                pooled = raw_grupos.float().mean(dim=1).to(dtype=torch.bfloat16)
                pooled_norm = _gemma_rmsnorm(torch, pooled, pesos_gpu[f"{p}.indexer.k_layernorm.weight"])
                if posicoes_mrope_3d is None:
                    pos_comp = g_vec * RATIO_QSA + rope_deslocamento
                    cos_comp = cos_cache[pos_comp]
                    sin_comp = sin_cache[pos_comp]
                else:
                    pos_comp_3d = posicoes_mrope_3d[:, g_vec * RATIO_QSA]
                    if rope_deslocamento != 0:
                        pos_comp_3d = pos_comp_3d + int(rope_deslocamento)
                    cos_comp, sin_comp = montar_cos_sin_mrope_3d(
                        pos_comp_3d,
                        cos_cache,
                        sin_cache,
                        mrope_section=mrope_section,
                        interleaved=mrope_interleaved,
                    )
                pooled_rope = _aplicar_rope_64(pooled_norm, cos_comp, sin_comp)
                cslots_fis = p_vec * PAGINA_COMPRIMIDA_QSA + g_in_pag
                comp_flat[cslots_fis] = pooled_rope
        else:
            assert raw_flat is not None
            slot_ini = pagina_base * PAGINA_QSA + inicio_pos
            slot_fim = pagina_base * PAGINA_QSA + fim_pos
            k_flat[slot_ini:slot_fim].copy_(k_rope)
            v_flat[slot_ini:slot_fim].copy_(v_raw)
            raw_flat[slot_ini:slot_fim].copy_(idx_k)

            if g_fim > g_ini:
                n_grupos = g_fim - g_ini
                raw_base = pagina_base * PAGINA_QSA + g_ini * RATIO_QSA
                raw_grupos = raw_flat[raw_base : raw_base + n_grupos * RATIO_QSA].view(n_grupos, RATIO_QSA, 128)
                pooled = raw_grupos.float().mean(dim=1).to(dtype=torch.bfloat16)
                pooled_norm = _gemma_rmsnorm(torch, pooled, pesos_gpu[f"{p}.indexer.k_layernorm.weight"])
                g_vec = torch.arange(g_ini, g_fim, dtype=torch.long, device=device)
                if posicoes_mrope_3d is None:
                    pos_comp = g_vec * RATIO_QSA + rope_deslocamento
                    cos_comp = cos_cache[pos_comp]
                    sin_comp = sin_cache[pos_comp]
                else:
                    pos_comp_3d = posicoes_mrope_3d[:, g_vec * RATIO_QSA]
                    if rope_deslocamento != 0:
                        pos_comp_3d = pos_comp_3d + int(rope_deslocamento)
                    cos_comp, sin_comp = montar_cos_sin_mrope_3d(
                        pos_comp_3d,
                        cos_cache,
                        sin_cache,
                        mrope_section=mrope_section,
                        interleaved=mrope_interleaved,
                    )
                pooled_rope = _aplicar_rope_64(pooled_norm, cos_comp, sin_comp)
                cslot_ini = pagina_base * PAGINA_COMPRIMIDA_QSA + g_ini
                comp_flat[cslot_ini : cslot_ini + n_grupos].copy_(pooled_rope)

    # Atenção GQA (24 Q / 2 KV, D=256, scale=1/16).
    attn_transposto = 0
    if fim_pos <= LIMIAR_QSA_FLASH_CAUSAL:
        if paginas_slot is not None:
            pags_uso = paginas_slot[:n_pags_uso]
            k_all = k_cache[pags_uso].view(-1, 2, 256)[:fim_pos]
            v_all = v_cache[pags_uso].view(-1, 2, 256)[:fim_pos]
        else:
            k_slot_base = pagina_base * PAGINA_QSA
            k_all = k_flat[k_slot_base : k_slot_base + fim_pos]
            v_all = v_flat[k_slot_base : k_slot_base + fim_pos]
        q_bh = q_rope.transpose(0, 1).unsqueeze(0)  # [1, 24, L, 256]
        k_bh = k_all.transpose(0, 1).unsqueeze(0)   # [1, 2, fim_pos, 256]
        v_bh = v_all.transpose(0, 1).unsqueeze(0)   # [1, 2, fim_pos, 256]
        if inicio_pos == 0:
            attn = F.scaled_dot_product_attention(
                q_bh, k_bh, v_bh, is_causal=True, scale=256.0 ** -0.5, enable_gqa=True
            )
            attn_3d = attn.squeeze(0)  # [24, L, 256]
            attn_lhd = attn_3d.transpose(0, 1)  # [L, 24, 256]
            if lib is not None and attn_3d.is_cuda and hasattr(lib, "mk_qsa_prefill_attn_gate_bf16"):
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
                attn_out = attn_lhd.contiguous()
        else:
            # Sub-blocos <= 256 queries (<= 512) mantêm máscara + scratch SDPA < 64 MiB para fim_pos <= 2048.
            SUB_Q_FLASH = 256
            k_idx = torch.arange(0, fim_pos, device=device)[None, :]
            attn_out = torch.empty((L, 24, 256), dtype=q_rope.dtype, device=device)
            for q0 in range(0, L, SUB_Q_FLASH):
                q1 = min(L, q0 + SUB_Q_FLASH)
                q_idx = torch.arange(inicio_pos + q0, inicio_pos + q1, device=device)[:, None]
                mascara = k_idx <= q_idx
                attn_s = F.scaled_dot_product_attention(
                    q_bh[:, :, q0:q1, :], k_bh, v_bh, attn_mask=mascara, scale=256.0 ** -0.5, enable_gqa=True
                )
                attn_out[q0:q1] = attn_s.squeeze(0).transpose(0, 1)
    else:
        # Contexto > 2048: seleção esparsa QSA top-512 grupos comprimidos (2048 tokens) + cauda local.
        if iq_rope is None:
            iq_norm = _gemma_rmsnorm(torch, idx_q, pesos_gpu[f"{p}.indexer.q_layernorm.weight"])
            iq_rope = _aplicar_rope_64(iq_norm, cos_chunk, sin_chunk)  # [L, 4, 128]
        n_comp_total = fim_pos // RATIO_QSA
        if paginas_slot is not None:
            pags_uso = paginas_slot[:n_pags_uso]
            comp_all = comp_cache[pags_uso].view(-1, 128)[:n_comp_total]
            k_all_flat = None
            v_all_flat = None
        else:
            k_slot_base = pagina_base * PAGINA_QSA
            c_slot_base = pagina_base * PAGINA_COMPRIMIDA_QSA
            comp_all = comp_flat[c_slot_base : c_slot_base + n_comp_total]  # [G, 128]
            k_all_flat = k_flat[k_slot_base : k_slot_base + fim_pos]
            v_all_flat = v_flat[k_slot_base : k_slot_base + fim_pos]
        attn_out = torch.empty((L, 24, 256), dtype=torch.bfloat16, device=device)
        usar_hip_esparso = (
            lib is not None
            and q_rope.is_cuda
            and hasattr(lib, "mk_qsa_atencao_esparsa_prefill_bf16")
        )
        if usar_hip_esparso:
            # Caminho HIP 100% nativo (Indexer MFMA BF16 + Radix Top-K em 15.404 B LDS [fast-path 2 passadas + fallback 4 passadas] + Atenção Esparsa MFMA 16x16x16):
            # ZERO tensor `[4, nb, G]` FP32, ZERO `torch.topk`, ZERO materialização de `k_sel`/`v_sel` na HBM3!
            pag_ptr = int(pags_i64.data_ptr()) if pags_i64 is not None else 0
            stream = torch.cuda.current_stream().cuda_stream
            k_top = min(BUDGET_QSA_GRUPOS, n_comp_total)
            usar_hip_indexer = hasattr(lib, "mk_qsa_indexer_radix_top512") and k_top > 0
            desacoplar_mall = _flag_env_ativa(ENV_QSA_DESACOPLAR_MALL, padrao=True)
            q_c = _garantir_contiguo(q_rope)
            if usar_hip_indexer and desacoplar_mall:
                # Desacoplamento QSA em 2 passadas (mesma aritmética por query; igualdade de bits não medida):
                # Passada 1: Indexer + Radix Top-512 em todo o chunk `L` gravando em `top_g_all[q0:q1]`
                # (pico adicional de 64 MiB em L=16384 coexistindo com `scores_scratch`), seguido de `del scores_scratch`.
                sub_q = max(16, min(L, (128 * 1024 * 1024) // max(n_comp_total * 4, 1)))
                comp_c = _garantir_contiguo(comp_all)
                iq_c = _garantir_contiguo(iq_rope)
                top_g_all = torch.empty((L, k_top), dtype=torch.int64, device=device)
                scores_scratch = torch.empty((sub_q, n_comp_total), dtype=torch.float32, device=device)
                for q0 in range(0, L, sub_q):
                    q1 = min(L, q0 + sub_q)
                    nb = q1 - q0
                    iq_sub = iq_c[q0:q1]
                    top_g = top_g_all[q0:q1]
                    rc_idx = lib.mk_qsa_indexer_radix_top512(
                        iq_sub.data_ptr(),
                        comp_c.data_ptr(),
                        scores_scratch.data_ptr(),
                        top_g.data_ptr(),
                        nb,
                        inicio_pos + q0,
                        n_comp_total,
                        k_top,
                        stream,
                    )
                    if rc_idx != 0:
                        raise RuntimeError(f"mk_qsa_indexer_radix_top512 failed with HIP code {rc_idx}")
                del scores_scratch
                # Passada 2: Atenção Esparsa em 1 único lançamento para todo o chunk `L` (`nb = L`),
                # usando Split-KV MFMA (Campanha K2, 3,3x–12,1x mais rápido em sufixos curtos L <= 256 @ 128k).
                if L <= 256 and k_top >= 64 and hasattr(lib, "mk_qsa_atencao_esparsa_prefill_splitkv_bf16"):
                    tmp_o_skv = torch.empty((512, 24, 256), dtype=torch.float32, device=device)
                    tmp_ml_skv = torch.empty((512, 24, 2), dtype=torch.float32, device=device)
                    rc = lib.mk_qsa_atencao_esparsa_prefill_splitkv_bf16(
                        q_c.data_ptr(),
                        k_cache.data_ptr(),
                        v_cache.data_ptr(),
                        pag_ptr,
                        top_g_all.data_ptr(),
                        tmp_o_skv.data_ptr(),
                        tmp_ml_skv.data_ptr(),
                        attn_out.data_ptr(),
                        L,
                        inicio_pos,
                        fim_pos,
                        k_top,
                        24,
                        int(pagina_base),
                        stream,
                    )
                    del tmp_o_skv, tmp_ml_skv
                    if rc != 0:
                        raise RuntimeError(f"mk_qsa_atencao_esparsa_prefill_splitkv_bf16 failed with HIP code {rc}")
                else:
                    rc = lib.mk_qsa_atencao_esparsa_prefill_bf16(
                        q_c.data_ptr(),
                        k_cache.data_ptr(),
                        v_cache.data_ptr(),
                        pag_ptr,
                        top_g_all.data_ptr(),
                        attn_out.data_ptr(),
                        L,
                        inicio_pos,
                        fim_pos,
                        k_top,
                        24,
                        int(pagina_base),
                        stream,
                    )
                    if rc != 0:
                        raise RuntimeError(f"mk_qsa_atencao_esparsa_prefill_bf16 failed with HIP code {rc}")
                del top_g_all
            else:
                iq_c = _garantir_contiguo(iq_rope)
                if usar_hip_indexer:
                    sub_q = max(16, min(L, (128 * 1024 * 1024) // max(n_comp_total * 4, 1)))
                    comp_c = _garantir_contiguo(comp_all)
                    scores_scratch = torch.empty((sub_q, n_comp_total), dtype=torch.float32, device=device)
                    top_g_buf = torch.empty((sub_q, k_top), dtype=torch.int64, device=device)
                else:
                    sub_q = max(16, min(L, (128 * 1024 * 1024) // max(n_comp_total * 16, 1)))
                    comp_t_f32 = comp_all.float().t().contiguous()
                    g_idx_all = torch.arange(n_comp_total, device=device)
                for q0 in range(0, L, sub_q):
                    q1 = min(L, q0 + sub_q)
                    nb = q1 - q0
                    if usar_hip_indexer:
                        iq_sub = iq_c[q0:q1]
                        top_g = top_g_buf[:nb]
                        rc_idx = lib.mk_qsa_indexer_radix_top512(
                            iq_sub.data_ptr(),
                            comp_c.data_ptr(),
                            scores_scratch.data_ptr(),
                            top_g.data_ptr(),
                            nb,
                            inicio_pos + q0,
                            n_comp_total,
                            k_top,
                            stream,
                        )
                        if rc_idx != 0:
                            raise RuntimeError(f"mk_qsa_indexer_radix_top512 failed with HIP code {rc_idx}")
                    elif k_top > 0:
                        pos_q = torch.arange(inicio_pos + q0, inicio_pos + q1, device=device)
                        iq_sub = iq_c[q0:q1]  # [nb, 4, 128]
                        scores = torch.matmul(iq_sub.transpose(0, 1).float(), comp_t_f32).sum(dim=0) * (128.0 ** -0.5)
                        max_g_valido = (pos_q + 1) // RATIO_QSA
                        scores = scores.masked_fill(g_idx_all[None, :] >= max_g_valido[:, None], float("-inf"))
                        top_g = _garantir_contiguo(
                            torch.topk(scores, k=k_top, dim=-1, largest=True, sorted=False).indices
                        )
                    else:
                        top_g = torch.empty((nb, 0), dtype=torch.int64, device=device)
                    q_sub = q_c[q0:q1]
                    out_sub = attn_out[q0:q1]
                    rc = lib.mk_qsa_atencao_esparsa_prefill_bf16(
                        q_sub.data_ptr(),
                        k_cache.data_ptr(),
                        v_cache.data_ptr(),
                        pag_ptr,
                        top_g.data_ptr() if k_top > 0 else 0,
                        out_sub.data_ptr(),
                        nb,
                        inicio_pos + q0,
                        fim_pos,
                        k_top,
                        24,
                        int(pagina_base),
                        stream,
                    )
                    if rc != 0:
                        raise RuntimeError(f"mk_qsa_atencao_esparsa_prefill_bf16 failed with HIP code {rc}")
        else:
            # Fallback PyTorch: sub-blocos de 64 queries para manter o scratch de gather KV pequeno (< 64 MB).
            SUB_Q = 64
            g_idx_all = torch.arange(n_comp_total, device=device)
            offs4 = torch.arange(RATIO_QSA, device=device)
            for q0 in range(0, L, SUB_Q):
                q1 = min(L, q0 + SUB_Q)
                nb = q1 - q0
                pos_q = torch.arange(inicio_pos + q0, inicio_pos + q1, device=device)  # [nb]
                # Score QSA: soma sobre as 4 cabeças do indexer dividida por sqrt(128).
                iq_sub = iq_rope[q0:q1]  # [nb, 4, 128]
                scores = torch.einsum("qhd,gd->qg", iq_sub.float(), comp_all.float()) * (128.0 ** -0.5)
                # Mascara grupos futuros ou incompletos para cada query q (grupo g válido sse 4*g + 3 <= pos_q).
                max_g_valido = (pos_q + 1) // RATIO_QSA  # exclusivo (num_grupos_completos)
                scores = scores.masked_fill(g_idx_all[None, :] >= max_g_valido[:, None], float("-inf"))
                k_top = min(BUDGET_QSA_GRUPOS, n_comp_total)
                top_g = torch.topk(scores, k=k_top, dim=-1, largest=True, sorted=False).indices  # [nb, k_top]
                # Mascara grupos inválidos/incompletos (`-inf`) também pós-topk para nunca duplicar `cauda_pos`.
                grupo_val = top_g < max_g_valido[:, None]  # [nb, k_top]
                top_g_seg = torch.where(grupo_val, top_g, torch.zeros_like(top_g))
                # Expande cada grupo completo em 4 posições de token + inclui a cauda não comprimida (até 3 tokens).
                tok_sel = (top_g_seg.unsqueeze(-1) * RATIO_QSA + offs4).view(nb, k_top * RATIO_QSA)
                cauda_ini = max_g_valido * RATIO_QSA  # [nb]
                tok_sel_val = (
                    grupo_val.unsqueeze(-1).expand(nb, k_top, RATIO_QSA).reshape(nb, k_top * RATIO_QSA)
                    & (tok_sel < cauda_ini[:, None])
                )
                cauda_pos = cauda_ini[:, None] + torch.arange(3, device=device)[None, :]  # [nb, 3]
                cauda_val = cauda_pos <= pos_q[:, None]
                cauda_pos_seg = torch.where(cauda_val, cauda_pos, torch.zeros_like(cauda_pos))
                tok_todos = torch.cat([tok_sel, cauda_pos_seg], dim=-1)  # [nb, K_sel]
                mascara_sel = torch.cat(
                    [tok_sel_val, cauda_val],
                    dim=-1,
                )  # [nb, K_sel]
                tok_todos_clamp = tok_todos.clamp(0, fim_pos - 1)
                if paginas_slot is not None:
                    tok_fis = paginas_slot[tok_todos_clamp // PAGINA_QSA] * PAGINA_QSA + (tok_todos_clamp % PAGINA_QSA)
                    k_sel = k_flat[tok_fis]  # [nb, K_sel, 2, 256]
                    v_sel = v_flat[tok_fis]  # [nb, K_sel, 2, 256]
                else:
                    k_sel = k_all_flat[tok_todos_clamp]  # [nb, K_sel, 2, 256]
                    v_sel = v_all_flat[tok_todos_clamp]  # [nb, K_sel, 2, 256]
                # Atenção GQA por query: q [nb, 24, 1, 256], k/v [nb, 2, K_sel, 256].
                q_s = q_rope[q0:q1].unsqueeze(2)  # [nb, 24, 1, 256]
                k_s = k_sel.permute(0, 2, 1, 3)   # [nb, 2, K_sel, 256]
                v_s = v_sel.permute(0, 2, 1, 3)   # [nb, 2, K_sel, 256]
                m_s = mascara_sel[:, None, None, :]  # [nb, 1, 1, K_sel]
                out_s = F.scaled_dot_product_attention(
                    q_s, k_s, v_s, attn_mask=m_s, scale=256.0 ** -0.5, enable_gqa=True
                )
                attn_out[q0:q1] = out_s.squeeze(2)

    if lib is not None and attn_out.is_cuda and hasattr(lib, "mk_qsa_prefill_attn_gate_bf16"):
        qkv_g = qkv_c if qkv_c is not None else _garantir_bf16_contiguo(torch, qkv)
        attn_g = _garantir_bf16_contiguo(torch, attn_out)
        gated = torch.empty((L, 6144), dtype=torch.bfloat16, device=device)
        stream = torch.cuda.current_stream().cuda_stream
        rc_gate = lib.mk_qsa_prefill_attn_gate_bf16(
            attn_g.data_ptr(),
            qkv_g.data_ptr(),
            gated.data_ptr(),
            L,
            24,
            int(qkv_g.shape[1]),
            attn_transposto,
            stream,
        )
        if rc_gate != 0:
            raise RuntimeError(f"mk_qsa_prefill_attn_gate_bf16 failed with HIP code {rc_gate}")
    else:
        gate = qkv[:, 0:6144]
        gated = (attn_out.view(L, 6144).float() * torch.sigmoid(gate.float())).to(dtype=torch.bfloat16)
    return F.linear(gated, pesos_gpu[f"{p}.o_proj.weight"])


def _desembaralhar_dequant_bloco_fp8(
    torch: Any,
    w_shuf: Any,
    escalas: Any,
) -> Any:
    """Desfaz `shuffle16x16` e dequantiza um bloco de experts FP8 E4M3FNUZ para BF16 na GPU.

    @param torch Módulo torch.
    @param w_shuf Tensor `uint8` `[B, N, K]` no layout `indice_aiter_16x16`.
    @param escalas Tensor `float32` `[B, N//128, K//128]` (já dobradas ×2 para FNUZ).
    @return Tensor BF16 `[B, N, K]` pronto para `torch.bmm`.
    @llmdoc Inversa exata de `_shuffle_fp8_16x16` (`motor_standalone_mi300.py:96-102`).
            Opera apenas sobre o subconjunto de experts do bloco atual (`<= BLOCO_EXPERTS_BMM = 64` experts, ~630 MB para os scratches BF16).
    """
    B, N, K = int(w_shuf.shape[0]), int(w_shuf.shape[1]), int(w_shuf.shape[2])
    w_unshuf = (
        w_shuf.view(B, N // 16, K // 32, 2, 16, 16)
        .permute(0, 1, 4, 2, 3, 5)
        .contiguous()
        .view(B, N, K)
    )
    dtype_fp8 = torch.float8_e4m3fnuz if fp8_hardware_eh_fnuz(torch) else torch.float8_e4m3fn
    w_bf16 = w_unshuf.view(dtype_fp8).to(dtype=torch.bfloat16)
    # Multiplica por blocos 128x128 via reshape [B, N//128, 128, K//128, 128] sem materializar repeat_interleave!
    n_blk = N // 128
    k_blk = K // 128
    esc_bf16 = escalas.to(dtype=torch.bfloat16).view(B, n_blk, 1, k_blk, 1)
    return (w_bf16.view(B, n_blk, 128, k_blk, 128) * esc_bf16).view(B, N, K)


def _aplicar_bloco_moe(
    torch: Any,
    mixed: Any,
    *,
    prefixo_camada: str,
    pesos_gpu: dict[str, Any],
) -> Any:
    """Executa uma camada MoE completa (`512` experts FP8 top-10 + shared expert BF16).

    @param torch Módulo torch.
    @param mixed Entrada misturada pelo HC BF16 `[L, 2560]`.
    @param prefixo_camada Ex.: `'model.layers.0.mlp'` ou `'draft::model.layers.0.mlp'`.
    @param pesos_gpu Pesos residentes na HBM3.
    @return Saída combinada BF16 `[L, 2560]`.
    @llmdoc Em GPU com `prefill.so` ABI v5, funde o shared expert (`mk_moe_prefill_shared_silu_mul_bf16` e
            `mk_moe_prefill_shared_gate_accum_bf16` reutilizando scratch FP32 zerado in-place), quantiza `mixed [L, 2560]`
            uma única vez (`mk_moe_quant_a_1x128_fnuz`, 10x menos HBM3 que o gather), calcula
            `tok_ord = ordem_e // TOPK_MOE_QWEN38` sem alocar/gather de `flat_tok`, executa W13 indireto em 16 KiB LDS
            (`mk_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto`) e W2 em 16 KiB LDS (`mk_moe_grouped_down_scatter_fp8_mfma`,
            Occupancy=4). Em CPU/fallback usa `torch.bmm`.
            Router segue `router.h:63-88` (`k=TOPK_MOE_QWEN38` sobre logits F32 + softmax nos escolhidos).
    """
    F = torch.nn.functional
    L = int(mixed.shape[0])
    device = mixed.device
    p = prefixo_camada

    lib = _obter_lib_prefill_hip(exigir=bool(mixed.is_cuda))
    usar_hip_moe = (
        lib is not None
        and mixed.is_cuda
        and hasattr(lib, "mk_moe_quant_a_1x128_fnuz")
        and hasattr(lib, "mk_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto")
    )
    usar_hip_shared = (
        usar_hip_moe
        and hasattr(lib, "mk_moe_prefill_shared_silu_mul_bf16")
        and hasattr(lib, "mk_moe_prefill_shared_gate_accum_bf16")
    )
    usar_hip_router = (
        usar_hip_moe
        and hasattr(lib, "mk_moe_prefill_topk_softmax_hist_bf16")
        and hasattr(lib, "mk_moe_prefill_mapear_ordem_fp32")
        and hasattr(lib, "mk_moe_construir_tarefas_hist_i32_gpu")
    )

    # 1. Router + shared_expert_gate fundidos [L, 513].
    proj_gate = F.linear(mixed, pesos_gpu[f"{p}.gate.weight"])
    proj_gate_c: Any = None
    bufs = _SCRATCH_MOE_HIP
    R = L * TOPK_MOE_QWEN38
    if usar_hip_moe:
        if bufs.get("cap_r", 0) < R or bufs.get("cap_l", 0) < L or bufs.get("device") != device:
            preaquecer_roteamento_moe_prefill(torch, device)
            cap_l = max(L, CHUNK_PREFILL_PADRAO)
            cap_r = max(R, CHUNK_PREFILL_PADRAO * TOPK_MOE_QWEN38)
            cap_blk = (cap_r + 63) // 64 + EXPERTS_QWEN38
            bufs["cap_l"] = cap_l
            bufs["cap_r"] = cap_r
            bufs["device"] = device
            bufs["e_ids_512"] = torch.arange(EXPERTS_QWEN38, device=device, dtype=torch.int64)
            bufs["mixed_fp8"] = torch.empty((cap_l, OCULTO_QWEN38), dtype=torch.uint8, device=device)
            bufs["s_mixed"] = torch.empty((cap_l, OCULTO_QWEN38 // 128), dtype=torch.float32, device=device)
            bufs["inter_fp8"] = torch.empty((cap_r, INTERMEDIARIO_MOE), dtype=torch.uint8, device=device)
            bufs["s_inter"] = torch.empty((cap_r, INTERMEDIARIO_MOE // 128), dtype=torch.float32, device=device)
            bufs["t_e"] = torch.empty((cap_blk,), dtype=torch.int32, device=device)
            bufs["t_m0"] = torch.empty((cap_blk,), dtype=torch.int32, device=device)
            bufs["t_cnt"] = torch.empty((cap_blk,), dtype=torch.int32, device=device)
            bufs["n_tar"] = torch.empty((1,), dtype=torch.int32, device=device)
            bufs["saida_acc_f32"] = torch.zeros((cap_l, OCULTO_QWEN38), dtype=torch.float32, device=device)
            bufs["topk_ids_i32"] = torch.empty((cap_l, TOPK_MOE_QWEN38), dtype=torch.int32, device=device)
            bufs["topk_w_f32"] = torch.empty((cap_l, TOPK_MOE_QWEN38), dtype=torch.float32, device=device)
            bufs["cnts_i32"] = torch.empty((EXPERTS_QWEN38,), dtype=torch.int32, device=device)
            bufs["tok_ord_i64"] = torch.empty((cap_r,), dtype=torch.int64, device=device)
            bufs["w_ord_f32"] = torch.empty((cap_r,), dtype=torch.float32, device=device)
        else:
            if usar_hip_shared and "saida_acc_f32" not in bufs:
                bufs["saida_acc_f32"] = torch.zeros((bufs["cap_l"], OCULTO_QWEN38), dtype=torch.float32, device=device)
            if usar_hip_router and "cnts_i32" not in bufs:
                bufs["topk_ids_i32"] = torch.empty((bufs["cap_l"], TOPK_MOE_QWEN38), dtype=torch.int32, device=device)
                bufs["topk_w_f32"] = torch.empty((bufs["cap_l"], TOPK_MOE_QWEN38), dtype=torch.float32, device=device)
                bufs["cnts_i32"] = torch.empty((EXPERTS_QWEN38,), dtype=torch.int32, device=device)
                bufs["tok_ord_i64"] = torch.empty((bufs["cap_r"],), dtype=torch.int64, device=device)
                bufs["w_ord_f32"] = torch.empty((bufs["cap_r"],), dtype=torch.float32, device=device)

    cnts_v: Any = None
    if usar_hip_router:
        stream = torch.cuda.current_stream().cuda_stream
        proj_gate_c = _garantir_bf16_contiguo(torch, proj_gate)
        topk_ids_v = bufs["topk_ids_i32"][:L]
        topk_w_v = bufs["topk_w_f32"][:L]
        cnts_v = bufs["cnts_i32"]
        if (
            lib.mk_moe_prefill_topk_softmax_hist_bf16(
                proj_gate_c.data_ptr(),
                topk_ids_v.data_ptr(),
                topk_w_v.data_ptr(),
                cnts_v.data_ptr(),
                L,
                EXPERTS_QWEN38,
                TOPK_MOE_QWEN38,
                int(proj_gate_c.shape[1]),
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_moe_prefill_topk_softmax_hist_bf16 failed")
        flat_e = topk_ids_v.reshape(-1)  # [L * 10] int32
        flat_w = topk_w_v.reshape(-1)  # [L * 10] float32
    else:
        router_logits = proj_gate[:, :EXPERTS_QWEN38].float()
        topk_vals, topk_ids = torch.topk(router_logits, k=TOPK_MOE_QWEN38, dim=-1, largest=True, sorted=True)
        topk_w = torch.softmax(topk_vals, dim=-1)  # [L, TOPK_MOE_QWEN38] F32
        flat_e = topk_ids.reshape(-1)  # [L * TOPK_MOE_QWEN38]
        flat_w = topk_w.reshape(-1)  # [L * TOPK_MOE_QWEN38]

    # 2. Shared expert BF16 (fundido em HIP ABI v5 no caminho GPU; PyTorch eager em CPU/fallback).
    sh_gu = F.linear(mixed, pesos_gpu[f"{p}.shared_expert.gate_up_proj.weight"])
    if usar_hip_shared:
        stream = torch.cuda.current_stream().cuda_stream
        sh_gu_c = _garantir_bf16_contiguo(torch, sh_gu)
        sh_act = torch.empty((L, INTERMEDIARIO_MOE), dtype=torch.bfloat16, device=device)
        rc_silu = lib.mk_moe_prefill_shared_silu_mul_bf16(
            sh_gu_c.data_ptr(),
            sh_act.data_ptr(),
            L,
            INTERMEDIARIO_MOE,
            int(sh_gu_c.shape[1]),
            stream,
        )
        if rc_silu != 0:
            raise RuntimeError(f"mk_moe_prefill_shared_silu_mul_bf16 failed with HIP code {rc_silu}")
        sh_down = F.linear(sh_act, pesos_gpu[f"{p}.shared_expert.down_proj.weight"])
        del sh_gu, sh_gu_c, sh_act
        saida_acc: Any = None
    else:
        shared_logit = proj_gate[:, EXPERTS_QWEN38 : EXPERTS_QWEN38 + 1].float()
        sh_act = (F.silu(sh_gu[:, :INTERMEDIARIO_MOE].float()) * sh_gu[:, INTERMEDIARIO_MOE:].float()).to(
            dtype=torch.bfloat16
        )
        sh_down = F.linear(sh_act, pesos_gpu[f"{p}.shared_expert.down_proj.weight"])
        saida_acc = sh_down.float() * torch.sigmoid(shared_logit)  # [L, 2560] F32

    # 3. Caminho rápido HIP nativo: MoE Grouped GEMM FP8 MFMA direto sobre `shuffle16x16`
    #    (ZERO unshuffle, ZERO dequant BF16, ZERO `tolist()`, ZERO `unique_consecutive` sync!).
    w13_banco = pesos_gpu[f"{p}.experts.w13_weight"]
    s13_banco = pesos_gpu[f"{p}.experts.w13_weight_scale"]
    w2_banco = pesos_gpu[f"{p}.experts.w2_weight"]
    s2_banco = pesos_gpu[f"{p}.experts.w2_weight_scale"]

    ordem_e = torch.argsort(flat_e, stable=False)
    if usar_hip_router:
        stream = torch.cuda.current_stream().cuda_stream
        ordem_c = _garantir_contiguo(ordem_e)
        tok_ord = bufs["tok_ord_i64"][:R]
        w_ord = bufs["w_ord_f32"][:R]
        if (
            lib.mk_moe_prefill_mapear_ordem_fp32(
                ordem_c.data_ptr(),
                flat_w.data_ptr(),
                tok_ord.data_ptr(),
                w_ord.data_ptr(),
                R,
                TOPK_MOE_QWEN38,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_moe_prefill_mapear_ordem_fp32 failed")
    else:
        # Como `flat_e` achata `[L, TOPK_MOE_QWEN38]` em row-major, `tok = idx // TOPK_MOE_QWEN38` equivale exatamente a
        # `flat_tok[ordem_e]` sem alocar `[L * TOPK_MOE_QWEN38]` nem executar gather aleatório em HBM3.
        tok_ord = _garantir_contiguo(torch.div(ordem_e, TOPK_MOE_QWEN38, rounding_mode="floor"))
        w_ord = _garantir_contiguo(flat_w[ordem_e])

    if usar_hip_moe:
        max_blocos = (R + 63) // 64 + EXPERTS_QWEN38
        stream = torch.cuda.current_stream().cuda_stream
        mixed_c = _garantir_contiguo(mixed)
        saida_c = bufs["saida_acc_f32"] if usar_hip_shared else _garantir_contiguo(saida_acc)

        if (
            lib.mk_moe_quant_a_1x128_fnuz(
                mixed_c.data_ptr(),
                bufs["mixed_fp8"].data_ptr(),
                bufs["s_mixed"].data_ptr(),
                L,
                OCULTO_QWEN38,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_moe_quant_a_1x128_fnuz failed")

        if usar_hip_router:
            if (
                lib.mk_moe_construir_tarefas_hist_i32_gpu(
                    cnts_v.data_ptr(),
                    bufs["t_e"].data_ptr(),
                    bufs["t_m0"].data_ptr(),
                    bufs["t_cnt"].data_ptr(),
                    bufs["n_tar"].data_ptr(),
                    EXPERTS_QWEN38,
                    stream,
                )
                != 0
            ):
                raise RuntimeError("mk_moe_construir_tarefas_hist_i32_gpu failed")
        else:
            cnts_512 = _garantir_contiguo(torch.bincount(flat_e, minlength=EXPERTS_QWEN38))
            inis_512 = _garantir_contiguo(torch.cumsum(cnts_512, dim=0) - cnts_512)
            if (
                lib.mk_moe_construir_tarefas_gpu(
                    bufs["e_ids_512"].data_ptr(),
                    cnts_512.data_ptr(),
                    inis_512.data_ptr(),
                    0,
                    bufs["t_e"].data_ptr(),
                    bufs["t_m0"].data_ptr(),
                    bufs["t_cnt"].data_ptr(),
                    bufs["n_tar"].data_ptr(),
                    EXPERTS_QWEN38,
                    stream,
                )
                != 0
            ):
                raise RuntimeError("mk_moe_construir_tarefas_gpu failed")

        if (
            lib.mk_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto(
                bufs["mixed_fp8"].data_ptr(),
                bufs["s_mixed"].data_ptr(),
                tok_ord.data_ptr(),
                w13_banco.data_ptr(),
                s13_banco.data_ptr(),
                bufs["t_e"].data_ptr(),
                bufs["t_m0"].data_ptr(),
                bufs["t_cnt"].data_ptr(),
                bufs["n_tar"].data_ptr(),
                bufs["inter_fp8"].data_ptr(),
                bufs["s_inter"].data_ptr(),
                max_blocos,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto failed")

        if usar_hip_shared:
            sh_down_c = _garantir_bf16_contiguo(torch, sh_down)
            if proj_gate_c is None:
                proj_gate_c = _garantir_bf16_contiguo(torch, proj_gate)
            out_bf16 = torch.empty((L, OCULTO_QWEN38), dtype=torch.bfloat16, device=device)

        try:
            if (
                lib.mk_moe_grouped_down_scatter_fp8_mfma(
                    bufs["inter_fp8"].data_ptr(),
                    bufs["s_inter"].data_ptr(),
                    w2_banco.data_ptr(),
                    s2_banco.data_ptr(),
                    tok_ord.data_ptr(),
                    w_ord.data_ptr(),
                    bufs["t_e"].data_ptr(),
                    bufs["t_m0"].data_ptr(),
                    bufs["t_cnt"].data_ptr(),
                    bufs["n_tar"].data_ptr(),
                    saida_c.data_ptr(),
                    max_blocos,
                    stream,
                )
                != 0
            ):
                raise RuntimeError("mk_moe_grouped_down_scatter_fp8_mfma failed")

            if usar_hip_shared:
                rc_acc = lib.mk_moe_prefill_shared_gate_accum_bf16(
                    saida_c.data_ptr(),
                    sh_down_c.data_ptr(),
                    proj_gate_c.data_ptr(),
                    out_bf16.data_ptr(),
                    L,
                    OCULTO_QWEN38,
                    int(proj_gate_c.shape[1]),
                    EXPERTS_QWEN38,
                    1,
                    stream,
                )
                if rc_acc != 0:
                    raise RuntimeError(f"mk_moe_prefill_shared_gate_accum_bf16 failed with HIP code {rc_acc}")
                return out_bf16
        except Exception:
            if usar_hip_shared:
                saida_c.zero_()
            raise

        return saida_c.to(dtype=torch.bfloat16)

    # Fallback PyTorch (CPU ou ambiente sem `prefill.so`).
    global _SCRATCH_W13_BF16, _SCRATCH_W2_BF16
    e_ord = flat_e[ordem_e]
    e_unicos, contagens = torch.unique_consecutive(e_ord, return_counts=True)
    n_ativos = int(e_unicos.numel())
    if n_ativos == 0:
        return saida_acc.to(dtype=torch.bfloat16)

    inicios_t = torch.cumsum(contagens, dim=0) - contagens
    ord_cnt = torch.argsort(contagens, descending=True)
    e_ord_cnt = e_unicos[ord_cnt]
    cnt_ord_t = contagens[ord_cnt]
    ini_ord_t = inicios_t[ord_cnt]
    cnt_cpu = cnt_ord_t.tolist()
    ini_cpu = ini_ord_t.tolist()

    if _SCRATCH_W13_BF16 is None or _SCRATCH_W13_BF16.device != device:
        _SCRATCH_W13_BF16 = torch.empty(
            (BLOCO_EXPERTS_BMM, 2 * INTERMEDIARIO_MOE, OCULTO_QWEN38), dtype=torch.bfloat16, device=device
        )
        _SCRATCH_W2_BF16 = torch.empty(
            (BLOCO_EXPERTS_BMM, OCULTO_QWEN38, INTERMEDIARIO_MOE), dtype=torch.bfloat16, device=device
        )

    x_ord = mixed[tok_ord]  # [L * TOPK_MOE_QWEN38, 2560]

    # 3a. Experts quentes (cnt >= LIMIAR_EXPERT_QUENTE): zero padding via F.linear em lotes de unshuffle HIP.
    n_quentes = 0
    while n_quentes < n_ativos and cnt_cpu[n_quentes] >= LIMIAR_EXPERT_QUENTE:
        n_quentes += 1

    idx_q = 0
    while idx_q < n_quentes:
        fim_q = min(n_quentes, idx_q + BLOCO_EXPERTS_BMM)
        e_lote = e_ord_cnt[idx_q:fim_q]
        w13_bf16 = _unshuffle_dequant_experts(torch, w13_banco, s13_banco, e_lote, _SCRATCH_W13_BF16)
        w2_bf16 = _unshuffle_dequant_experts(torch, w2_banco, s2_banco, e_lote, _SCRATCH_W2_BF16)
        for k_loc in range(fim_q - idx_q):
            s_i = ini_cpu[idx_q + k_loc]
            c_i = cnt_cpu[idx_q + k_loc]
            h13 = F.linear(x_ord[s_i : s_i + c_i], w13_bf16[k_loc])
            act = (F.silu(h13[:, :INTERMEDIARIO_MOE].float()) * h13[:, INTERMEDIARIO_MOE:].float()).to(
                dtype=torch.bfloat16
            )
            y_e = F.linear(act, w2_bf16[k_loc])
            saida_acc.index_add_(0, tok_ord[s_i : s_i + c_i], y_e.float() * w_ord[s_i : s_i + c_i].unsqueeze(-1))
        idx_q = fim_q

    # 3b. Experts restantes (cnt < LIMIAR_EXPERT_QUENTE): já ordenados por contagem decrescente -> bmm denso!
    idx_e = n_quentes
    while idx_e < n_ativos:
        fim_e = min(n_ativos, idx_e + BLOCO_EXPERTS_BMM)
        bsz = fim_e - idx_e
        max_t = cnt_cpu[idx_e]
        e_lote = e_ord_cnt[idx_e:fim_e]
        cnt_bloco = cnt_ord_t[idx_e:fim_e]
        ini_bloco = ini_ord_t[idx_e:fim_e]
        total_bloco = sum(cnt_cpu[idx_e:fim_e])

        # Monta gather vetorizado (sem laço Python) diretamente das fatias ordenadas por contagem!
        b_local = torch.repeat_interleave(torch.arange(bsz, device=device, dtype=torch.long), cnt_bloco)
        offsets_dest = torch.cumsum(cnt_bloco, dim=0) - cnt_bloco
        t_local = torch.arange(total_bloco, device=device, dtype=torch.long) - torch.repeat_interleave(
            offsets_dest, cnt_bloco
        )
        src_idx = torch.repeat_interleave(ini_bloco, cnt_bloco) + t_local

        w13_bf16 = _unshuffle_dequant_experts(torch, w13_banco, s13_banco, e_lote, _SCRATCH_W13_BF16)
        w2_bf16 = _unshuffle_dequant_experts(torch, w2_banco, s2_banco, e_lote, _SCRATCH_W2_BF16)

        x_lote = torch.zeros((bsz, max_t, OCULTO_QWEN38), dtype=torch.bfloat16, device=device)
        x_lote[b_local, t_local] = x_ord[src_idx]

        h13 = torch.bmm(x_lote, w13_bf16.transpose(1, 2))
        act = (F.silu(h13[:, :, :INTERMEDIARIO_MOE].float()) * h13[:, :, INTERMEDIARIO_MOE:].float()).to(
            dtype=torch.bfloat16
        )
        y_lote = torch.bmm(act, w2_bf16.transpose(1, 2))

        y_val = y_lote[b_local, t_local].float() * w_ord[src_idx].unsqueeze(-1)
        saida_acc.index_add_(0, tok_ord[src_idx], y_val)

        idx_e = fim_e

    return saida_acc.to(dtype=torch.bfloat16)


def _executar_camada_draft_mtp(
    torch: Any,
    x_hidden: Any,
    ids_entrada: Any,
    *,
    inicio_pos: int,
    pagina_base: int,
    pesos_gpu: dict[str, Any],
    buffers_gpu: dict[str, Any],
    cos_cache: Any,
    sin_cache: Any,
    paginas_slot: Any = None,
    inputs_embeds: Any = None,
    inputs_embeds_offset: int = 0,
    posicoes_mrope_3d: Any = None,
    rope_deslocamento: int = 1,
    mrope_section: tuple[int, int, int] = (11, 11, 10),
    mrope_interleaved: bool = True,
    slot: int = 0,
) -> tuple[Any, Any]:
    """Executa 1 passada da camada draft MTP (prólogo + HC/QSA/MoE draft + mixer final).

    @param torch Módulo torch.
    @param x_hidden Hidden HC BF16 `[L, 10240]` vindo do target (ou da passada anterior do draft).
    @param ids_entrada Tensor `long` `[L]` na GPU com os tokens deslocados para o draft.
    @param inicio_pos Posição lógica inicial no KV cache do draft (RoPE usa `pos + rope_deslocamento`).
    @param pagina_base Página física base do slot.
    @param pesos_gpu Pesos residentes na HBM3 (incluindo `draft::*`).
    @param buffers_gpu Buffers de estado residentes na HBM3 (incluindo `draft::model.layers.0.self_attn.*`).
    @param cos_cache Tabela RoPE cos BF16 `[max_pos, 32]`.
    @param sin_cache Tabela RoPE sin BF16 `[max_pos, 32]`.
    @param inputs_embeds Embeddings `[L, 2560]` opcionais já mesclados (quando multimodal); `None` usa `embed_tokens`.
    @param posicoes_mrope_3d Tensor opcional `[3, >= inicio_pos + L]` com posições 3D M-RoPE do prompt.
    @param rope_deslocamento Deslocamento RoPE do draft (`1` padrão; `1 + mrope_delta` em passos especulativos pós-mídia).
    @param mrope_section Seções `(t, h, w)` do M-RoPE somando `32`.
    @param mrope_interleaved Se `True`, usa intercalação `T, H, W, ...`.
    @return Tupla `(x_draft_final [L, 10240] BF16, mixed_draft_ultimo [1, 2560] BF16)`.
    @llmdoc Reproduz exatamente `emitir_saida_target` (`saida_composta_u6_mi300.py:774-798`):
            `e_n = gemma(emb, pre_fc_norm_embedding)`, `e_fc = fc_embedding(e_n)`,
            `h_n = gemma(x_hidden, pre_fc_norm_hidden)` (sobre 10240 inteiros!),
            `h_fc = fc_hidden(h_n.view(L*4, 2560))`, `x = h_fc + e_fc[:, None, :]`,
            seguido de HC attn + QSA draft (`rope_deslocamento=1`) + HC mlp + MoE draft + HC final.
    """
    F = torch.nn.functional
    L = int(x_hidden.shape[0])

    if inputs_embeds is not None:
        emb = inputs_embeds.to(device=x_hidden.device, dtype=torch.bfloat16)
    else:
        emb = torch.index_select(pesos_gpu["model.embed_tokens.weight"], 0, ids_entrada)  # [L, 2560]
    e_n = _gemma_rmsnorm(torch, emb, pesos_gpu["draft::mtp.pre_fc_norm_embedding.weight"])
    e_fc = F.linear(e_n, pesos_gpu["draft::mtp.fc_embedding.weight"])  # [L, 2560]

    # CORPO 69: pre_fc_norm_hidden normaliza sobre os 10240 elementos inteiros (um grupo único!).
    h_n = _gemma_rmsnorm(torch, x_hidden, pesos_gpu["draft::mtp.pre_fc_norm_hidden.weight"])
    h_fc = F.linear(h_n.view(L * HC_RAMOS, OCULTO_QWEN38), pesos_gpu["draft::mtp.fc_hidden.weight"]).view(
        L, HC_RAMOS, OCULTO_QWEN38
    )
    x_d = (h_fc.float() + e_fc.float().unsqueeze(1)).to(dtype=torch.bfloat16).view(L, HC_RAMOS * OCULTO_QWEN38)

    # HC attn + QSA draft (rope_deslocamento = 1 + mrope_delta em texto pós-mídia!).
    pa = "draft::model.layers.0.attn_hyper_connection"
    mixed_a, raw_a = _hc_misturar(
        torch,
        x_d,
        pesos_gpu[f"{pa}.hc_norm.weight"],
        pesos_gpu[f"{pa}.input_mix_weight_down.weight"],
        pesos_gpu[f"{pa}.input_mix_weight_up.weight"],
        pesos_gpu[f"{pa}.block_inject_weight.weight"],
    )
    out_a = _aplicar_bloco_qsa(
        torch,
        mixed_a,
        prefixo_camada="draft::model.layers.0.self_attn",
        inicio_pos=inicio_pos,
        pagina_base=pagina_base,
        pesos_gpu=pesos_gpu,
        buffers_gpu=buffers_gpu,
        cos_cache=cos_cache,
        sin_cache=sin_cache,
        rope_deslocamento=rope_deslocamento,
        paginas_slot=paginas_slot,
        posicoes_mrope_3d=posicoes_mrope_3d,
        mrope_section=mrope_section,
        mrope_interleaved=mrope_interleaved,
        slot=slot,
    )
    # HC mlp + MoE draft (funde injetar + hc_norm do mlp em 1 passada HBM3).
    pm = "draft::model.layers.0.mlp_hyper_connection"
    x_d, normed_m_d = _hc_injetar_e_norm(torch, x_d, out_a, raw_a, pesos_gpu[f"{pm}.hc_norm.weight"])
    if normed_m_d is not None:
        mixed_m, raw_m = _hc_misturar(
            torch,
            x_d,
            pesos_gpu[f"{pm}.hc_norm.weight"],
            pesos_gpu[f"{pm}.input_mix_weight_down.weight"],
            pesos_gpu[f"{pm}.input_mix_weight_up.weight"],
            pesos_gpu[f"{pm}.block_inject_weight.weight"],
            normed_precomputado=normed_m_d,
        )
    else:
        mixed_m, raw_m = _hc_misturar(
            torch,
            x_d,
            pesos_gpu[f"{pm}.hc_norm.weight"],
            pesos_gpu[f"{pm}.input_mix_weight_down.weight"],
            pesos_gpu[f"{pm}.input_mix_weight_up.weight"],
            pesos_gpu[f"{pm}.block_inject_weight.weight"],
        )
    out_m = _aplicar_bloco_moe(
        torch,
        mixed_m,
        prefixo_camada="draft::model.layers.0.mlp",
        pesos_gpu=pesos_gpu,
    )
    x_d = _hc_injetar(torch, x_d, out_m, raw_m)

    # Mixer final do draft (só precisamos do último token para o lm_head!).
    pf = "draft::model.hyper_connection_mixer"
    mixed_f, _ = _hc_misturar(
        torch,
        x_d[-1:],
        pesos_gpu[f"{pf}.hc_norm.weight"],
        pesos_gpu[f"{pf}.input_mix_weight_down.weight"],
        pesos_gpu[f"{pf}.input_mix_weight_up.weight"],
        None,
    )
    return x_d, mixed_f


@dataclass
class ContextoPrefillMatricial:
    """Estado incremental de um prefill matricial para execução chunk a chunk no `slot` da MI300X.

    @llmdoc Mantém os estados recorrentes em GPU (`hist_ple_conv`, `estados_gdn_S`, `hists_gdn_conv`), o cursor
            `pos_atual`, os recortes `partes_x_final` do draft MTP e o ponto opcional `ckpt_alvo` entre chunks de
            prefill, permitindo intercalar passos de decode de outros slots ativos sem duplicar código nem
            comprometer `pos_checkpoint` / `callback_checkpoint` (Frente `ckpt_prompt`).
    """

    torch: Any
    prompt_ids: list[int]
    inicio_pos: int
    total_prompt: int
    novos: int
    slot: int
    pagina_base: int
    write_pos_inicial: int
    pesos_gpu: dict[str, Any]
    buffers_gpu: dict[str, Any]
    tabela_ple_u8: np.ndarray
    lut_ple_bf16: Any
    mult_u64: np.ndarray
    sizes_i64: np.ndarray
    offs_i64: np.ndarray
    ptr_ple_device: int
    incluir_draft_mtp: bool
    chunk_tamanho: int
    callback_progresso: Callable[[float], None] | None
    paginas_slot: Any
    num_accepted_prev: int
    h_alvo_anterior: Any
    ckpt_alvo: int | None
    callback_checkpoint: Callable[[int, Any], None] | None
    inputs_embeds: Any
    pos_mrope_t: Any
    mrope_delta_pre: int
    mrope_section: tuple[int, int, int]
    mrope_interleaved: bool
    cos_cache: Any
    sin_cache: Any
    device: Any
    hist_ple_conv: Any
    estados_gdn_S: dict[int, Any]
    hists_gdn_conv: dict[int, Any]
    pos_atual: int
    partes_x_final: list[Any] = field(default_factory=list)
    mixed_final_ultimo: Any = None
    h_alvo_ultimo: Any = None
    concluido: bool = False
    posicoes_ckpt_extra: tuple[int, ...] = ()
    callback_checkpoint_extra: Callable[[int, Any], None] | None = None
    digest_midia: bytes = b""
    faixas_midias: tuple[tuple[int, int, bytes], ...] = ()
    capturar_taps_dflash2: Callable[[int, Any, int, int], None] | None = None
    camadas_taps_dflash2_set: frozenset[int] = field(default_factory=frozenset)
    janela_taps_dflash2: int = 2048
    inputs_embeds_offset: int = 0
    ptr_ple_hbm3: int = 0
    linhas_ple_hbm3: int = 0
    total_linhas_ple: int = 0
    callback_checkpoint_draft: Callable[[int], None] | None = None
    fn_argmax_draft: Callable[[Any], Any] | None = None


def preparar_prefill_matricial(
    torch: Any,
    *,
    prompt_ids: list[int],
    inicio_pos: int,
    slot: int,
    pagina_base: int,
    write_pos_inicial: int,
    pesos_gpu: dict[str, Any],
    buffers_gpu: dict[str, Any],
    tabela_ple_u8: np.ndarray,
    lut_ple_bf16: Any,
    mult_u64: np.ndarray,
    sizes_i64: np.ndarray,
    offs_i64: np.ndarray,
    ptr_ple_device: int = 0,
    ptr_ple_hbm3: int = 0,
    linhas_ple_hbm3: int = 0,
    total_linhas_ple: int = 0,
    incluir_draft_mtp: bool = True,
    chunk_tamanho: int = CHUNK_PREFILL_PADRAO,
    callback_progresso: Callable[[float], None] | None = None,
    paginas_slot: Any = None,
    num_accepted_prev: int = 1,
    h_alvo_anterior: Any = None,
    pos_checkpoint: int | None = None,
    callback_checkpoint: Callable[[int, Any], None] | None = None,
    posicoes_checkpoint_extra: Sequence[int] | None = None,
    callback_checkpoint_extra: Callable[[int, Any], None] | None = None,
    callback_checkpoint_draft: Callable[[int], None] | None = None,
    inputs_embeds: Any = None,
    inputs_embeds_offset: int = 0,
    posicoes_mrope_3d: Any = None,
    mrope_section: tuple[int, int, int] = (11, 11, 10),
    mrope_interleaved: bool = True,
    digest_midia: bytes = b"",
    faixas_midias: Sequence[tuple[int, int, bytes]] = (),
    capturar_taps_dflash2: Callable[[int, Any, int, int], None] | None = None,
    camadas_taps_dflash2: Sequence[int] = (5, 15, 25, 35, 45),
    janela_taps_dflash2: int = 2048,
    fn_argmax_draft: Callable[[Any], Any] | None = None,
) -> ContextoPrefillMatricial:
    """Valida entradas, inicializa estados recorrentes em GPU e prepara `ContextoPrefillMatricial`.

    @param torch Módulo torch (ROCm).
    @param prompt_ids Lista completa dos tokens do prompt (inclui prefixo reaproveitado até `inicio_pos`).
    @param inicio_pos Quantidade de tokens de prefixo já presentes no cache do `slot` (`0 <= inicio_pos < len(prompt_ids)`).
    @param slot Índice do slot de estado (`0..vagas-1`).
    @param pagina_base Página física inicial deste slot (`slot * colunas_por_slot`).
    @param write_pos_inicial Cursor `write_pos` ReplaySSM do slot antes deste prefill (`0` após reset).
    @param pesos_gpu Pesos residentes na HBM3 (mesmos do megakernel).
    @param buffers_gpu Buffers de estado residentes na HBM3 (mesmos do megakernel).
    @param tabela_ple_u8 Visão NumPy `[320001536, 160]` uint8 na RAM.
    @param lut_ple_bf16 LUT BF16 `[256]` de decodificação PLE.
    @param mult_u64 Constantes `layer_multipliers` CPU.
    @param sizes_i64 Constantes `ngram_heads_vocab_sizes` CPU.
    @param offs_i64 Constantes `ngram_heads_offsets` CPU.
    @param ptr_ple_device Ponteiro device da tabela PLE pinned (0 usa caminho NumPy CPU).
    @param incluir_draft_mtp Se True, retém `x_final` de cada chunk para popular o KV do draft MTP ao final.
    @param chunk_tamanho Tamanho máximo de bloco processado por vez (padrão `CHUNK_PREFILL_PADRAO`).
    @param callback_progresso Callback opcional `fn(fracao)` chamado ao fim de cada bloco.
    @param paginas_slot Tensor `torch.int64` `[n_paginas]` na GPU mapeando página lógica -> página física.
    @param num_accepted_prev Quantidade de tokens aceitos no passo anterior do slot (`1..4`).
    @param h_alvo_anterior Hidden HC BF16 opcional `[1, 10240]` da posição `inicio_pos - 1` do target.
    @param pos_checkpoint Posição opcional (`inicio_pos < pos_checkpoint < total_prompt`) para corte e checkpoint.
    @param callback_checkpoint Callback opcional `fn(pos_checkpoint, h_alvo_ckpt)` invocado ao fechar `pos_checkpoint`.
    @param inputs_embeds Tensor opcional `[total_prompt, 2560]` BF16 já mesclado com embeddings visuais.
    @param posicoes_mrope_3d Tensor ou array `int64` opcional `[3, total_prompt]` com posições 3D M-RoPE `[T, H, W]`.
    @param mrope_section Seções `(t, h, w)` do M-RoPE somando `32` (padrão `(11, 11, 10)`).
    @param mrope_interleaved Se `True`, usa intercalação `T, H, W, ...` canônica de 3D M-RoPE (`flash_decode.hip` / `qwen4_decode.hip`).
    @return Instância `ContextoPrefillMatricial` pronta para `executar_um_chunk_prefill_matricial`.
    @throws ValueError Se `prompt_ids` for vazio, `inicio_pos >= len(prompt_ids)`, `chunk_tamanho <= 0` ou shapes divergirem.
    @llmdoc Primeira etapa da API incremental usada tanto por `executar_prefill_matricial` quanto pelo
            prefill chunked preemptivo no escalonador contínuo de `motor_standalone_mi300.py`.
    """
    total_prompt = len(prompt_ids)
    if total_prompt <= 0 or inicio_pos < 0 or inicio_pos >= total_prompt:
        raise ValueError(f"Invalid prefill range: inicio_pos={inicio_pos}, total={total_prompt}")
    if int(chunk_tamanho) <= 0:
        raise ValueError(f"chunk_tamanho must be positive, got {chunk_tamanho}")

    cos_cache = pesos_gpu["model.layers.3.self_attn.rotary_emb.cos_cache"]
    sin_cache = pesos_gpu["model.layers.3.self_attn.rotary_emb.sin_cache"]
    device = cos_cache.device
    novos = total_prompt - inicio_pos

    emb_offset = int(inputs_embeds_offset)
    if inputs_embeds is not None:
        if emb_offset < 0 or emb_offset > inicio_pos:
            raise ValueError(
                f"invalid inputs_embeds_offset ({emb_offset}) for inicio_pos={inicio_pos}"
            )
        comp_emb_esp = total_prompt - emb_offset
        if inputs_embeds.ndim != 2 or int(inputs_embeds.shape[0]) != comp_emb_esp or int(inputs_embeds.shape[1]) != OCULTO_QWEN38:
            raise ValueError(
                f"inputs_embeds must have shape [{comp_emb_esp}, {OCULTO_QWEN38}] "
                f"(offset={emb_offset}), got {tuple(inputs_embeds.shape)}"
            )

    pos_mrope_t: Any = None
    mrope_delta_pre = 0
    if posicoes_mrope_3d is not None:
        if isinstance(posicoes_mrope_3d, torch.Tensor):
            pos_mrope_t = posicoes_mrope_3d.to(device=device, dtype=torch.long)
        else:
            pos_mrope_t = torch.as_tensor(posicoes_mrope_3d, dtype=torch.long, device=device)
        if pos_mrope_t.ndim != 2 or int(pos_mrope_t.shape[0]) != 3 or int(pos_mrope_t.shape[1]) != total_prompt:
            raise ValueError(
                f"posicoes_mrope_3d must have shape [3, {total_prompt}], got {tuple(pos_mrope_t.shape)}"
            )
        mrope_delta_pre = int(pos_mrope_t.max().item()) + 1 - total_prompt

    # Inicializa estados recorrentes em GPU para atravessar os chunks sem reescrever pools no meio.
    if inicio_pos == 0:
        hist_ple_conv = torch.zeros((HC_RAMOS * OCULTO_QWEN38, 9), dtype=torch.bfloat16, device=device)
        estados_gdn_S = {
            cam: torch.zeros((48, 128, 128), dtype=torch.float32, device=device)
            for cam in CAMADAS_GDN_QWEN38
        }
        hists_gdn_conv = {
            cam: torch.zeros((10240, 3), dtype=torch.bfloat16, device=device)
            for cam in CAMADAS_GDN_QWEN38
        }
    else:
        pool_ple_cv = buffers_gpu["model.layers.1.ple.ple_conv_state"]
        max_off_ple = max(0, int(pool_ple_cv.shape[-1]) - 9)
        off_ple = max(0, min(max_off_ple, int(num_accepted_prev) - 1))
        hist_ple_conv = pool_ple_cv[slot, :, off_ple : off_ple + 9].clone()
        estados_gdn_S = {
            cam: _reconstruir_estado_gdn_do_slot(torch, buffers_gpu, cam, slot, write_pos_inicial)
            for cam in CAMADAS_GDN_QWEN38
        }
        pool_gdn0 = buffers_gpu[f"model.layers.{CAMADAS_GDN_QWEN38[0]}.linear_attn.conv_state"]
        max_off_gdn = max(0, int(pool_gdn0.shape[-1]) - 3)
        off_gdn = max(0, min(max_off_gdn, int(num_accepted_prev) - 1))
        hists_gdn_conv = {
            cam: buffers_gpu[f"model.layers.{cam}.linear_attn.conv_state"][slot, :, off_gdn : off_gdn + 3].clone()
            for cam in CAMADAS_GDN_QWEN38
        }

    ckpt_alvo = (
        int(pos_checkpoint)
        if (
            pos_checkpoint is not None
            and callback_checkpoint is not None
            and inicio_pos < int(pos_checkpoint) < total_prompt
        )
        else None
    )
    posicoes_extra_limpas = (
        tuple(sorted({int(p) for p in posicoes_checkpoint_extra if inicio_pos < int(p) < total_prompt}))
        if (posicoes_checkpoint_extra and callback_checkpoint_extra is not None)
        else ()
    )

    return ContextoPrefillMatricial(
        torch=torch,
        prompt_ids=prompt_ids,
        inicio_pos=inicio_pos,
        total_prompt=total_prompt,
        novos=novos,
        slot=slot,
        pagina_base=pagina_base,
        write_pos_inicial=write_pos_inicial,
        pesos_gpu=pesos_gpu,
        buffers_gpu=buffers_gpu,
        tabela_ple_u8=tabela_ple_u8,
        lut_ple_bf16=lut_ple_bf16,
        mult_u64=mult_u64,
        sizes_i64=sizes_i64,
        offs_i64=offs_i64,
        ptr_ple_device=ptr_ple_device,
        incluir_draft_mtp=incluir_draft_mtp,
        chunk_tamanho=int(chunk_tamanho),
        callback_progresso=callback_progresso,
        paginas_slot=paginas_slot,
        num_accepted_prev=num_accepted_prev,
        h_alvo_anterior=h_alvo_anterior,
        ckpt_alvo=ckpt_alvo,
        callback_checkpoint=callback_checkpoint,
        inputs_embeds=inputs_embeds,
        pos_mrope_t=pos_mrope_t,
        mrope_delta_pre=mrope_delta_pre,
        mrope_section=mrope_section,
        mrope_interleaved=mrope_interleaved,
        cos_cache=cos_cache,
        sin_cache=sin_cache,
        device=device,
        hist_ple_conv=hist_ple_conv,
        estados_gdn_S=estados_gdn_S,
        hists_gdn_conv=hists_gdn_conv,
        pos_atual=inicio_pos,
        posicoes_ckpt_extra=posicoes_extra_limpas,
        callback_checkpoint_extra=callback_checkpoint_extra,
        digest_midia=bytes(digest_midia) if digest_midia else b"",
        faixas_midias=tuple(faixas_midias) if faixas_midias else (),
        capturar_taps_dflash2=capturar_taps_dflash2,
        camadas_taps_dflash2_set=(
            frozenset(int(c) for c in camadas_taps_dflash2)
            if capturar_taps_dflash2 is not None
            else frozenset()
        ),
        janela_taps_dflash2=max(1, int(janela_taps_dflash2)),
        inputs_embeds_offset=emb_offset,
        ptr_ple_hbm3=int(ptr_ple_hbm3),
        linhas_ple_hbm3=int(linhas_ple_hbm3),
        total_linhas_ple=(
            int(total_linhas_ple)
            if int(total_linhas_ple) > 0
            else (int(tabela_ple_u8.shape[0]) if tabela_ple_u8 is not None else 0)
        ),
        callback_checkpoint_draft=callback_checkpoint_draft,
        fn_argmax_draft=fn_argmax_draft,
    )


def executar_um_chunk_prefill_matricial(ctx: ContextoPrefillMatricial) -> bool:
    """Executa exatamente 1 bloco `[pos0, pos1)` de `ctx` nas 48 camadas do target, respeitando checkpoints.

    @param ctx Contexto preparado por `preparar_prefill_matricial`.
    @return `True` se ainda restam blocos pendentes após este chunk; `False` quando o último bloco concluiu.
    @llmdoc Grava os pools recorrentes GDN/PLE somente ao fechar o bloco de `ckpt_alvo`, de alguma fronteira
            periódica em `posicoes_ckpt_extra` (`16k, 32k, ...`) ou o último bloco (`pos1 == total_prompt`),
            mantendo 100% de paridade matemática e de checkpoint com o caminho monolítico.
    """
    if ctx.concluido or ctx.pos_atual >= ctx.total_prompt:
        ctx.concluido = True
        return False

    torch = ctx.torch
    pos0 = ctx.pos_atual
    pos1 = min(ctx.total_prompt, pos0 + ctx.chunk_tamanho)
    if ctx.ckpt_alvo is not None and pos0 < ctx.ckpt_alvo < pos1:
        pos1 = ctx.ckpt_alvo
    if ctx.posicoes_ckpt_extra:
        for p_ext in ctx.posicoes_ckpt_extra:
            if pos0 < p_ext < pos1:
                pos1 = p_ext
                break
    eh_ultimo = pos1 == ctx.total_prompt
    eh_checkpoint = ctx.ckpt_alvo is not None and pos1 == ctx.ckpt_alvo
    eh_ckpt_extra = bool(ctx.callback_checkpoint_extra is not None and pos1 in ctx.posicoes_ckpt_extra)
    gravar_pools = eh_ultimo or eh_checkpoint or eh_ckpt_extra

    h_ckpt_extra_tmp: Any = None
    h_ckpt_tmp: Any = None
    h_ultimo_tmp: Any = None
    with torch.inference_mode():
        # Embedding inicial replicado nos 4 ramos HC [L, 10240].
        # Em modo multimodal (`inputs_embeds is not None`), injeta embeddings visuais preservando PLE sobre `prompt_ids`.
        if ctx.inputs_embeds is not None:
            emb0 = ctx.inputs_embeds[pos0 - ctx.inputs_embeds_offset : pos1 - ctx.inputs_embeds_offset]
            if emb0.device != ctx.device or emb0.dtype != torch.bfloat16:
                emb0 = emb0.to(device=ctx.device, dtype=torch.bfloat16)
        else:
            ids_t = torch.tensor(ctx.prompt_ids[pos0:pos1], dtype=torch.long, device=ctx.device)
            emb0 = ctx.pesos_gpu["model.embed_tokens.weight"][ids_t]
        x = emb0.unsqueeze(1).expand(-1, HC_RAMOS, -1).reshape(pos1 - pos0, HC_RAMOS * OCULTO_QWEN38).contiguous()

        normed_attn: Any | None = None
        for camada in range(NUM_CAMADAS_QWEN38):
            if camada == 1:
                normed_attn = None
                x, ctx.hist_ple_conv = _aplicar_ple_camada1(
                    torch,
                    x,
                    prompt_ids=ctx.prompt_ids,
                    inicio_pos=pos0,
                    fim_pos=pos1,
                    slot=ctx.slot,
                    pesos_gpu=ctx.pesos_gpu,
                    buffers_gpu=ctx.buffers_gpu,
                    tabela_ple_u8=ctx.tabela_ple_u8,
                    lut_ple_bf16=ctx.lut_ple_bf16,
                    mult_u64=ctx.mult_u64,
                    sizes_i64=ctx.sizes_i64,
                    offs_i64=ctx.offs_i64,
                    hist_conv_entrada=ctx.hist_ple_conv,
                    atualizar_pools=gravar_pools,
                    ptr_ple_device=ctx.ptr_ple_device,
                    ptr_ple_hbm3=ctx.ptr_ple_hbm3,
                    linhas_ple_hbm3=ctx.linhas_ple_hbm3,
                    total_linhas_ple=ctx.total_linhas_ple,
                )

            # Sub-bloco atenção (GDN ou QSA) com HC.
            pa = f"model.layers.{camada}.attn_hyper_connection"
            if normed_attn is not None:
                mixed_a, raw_a = _hc_misturar(
                    torch,
                    x,
                    ctx.pesos_gpu[f"{pa}.hc_norm.weight"],
                    ctx.pesos_gpu[f"{pa}.input_mix_weight_down.weight"],
                    ctx.pesos_gpu[f"{pa}.input_mix_weight_up.weight"],
                    ctx.pesos_gpu[f"{pa}.block_inject_weight.weight"],
                    normed_precomputado=normed_attn,
                )
            else:
                mixed_a, raw_a = _hc_misturar(
                    torch,
                    x,
                    ctx.pesos_gpu[f"{pa}.hc_norm.weight"],
                    ctx.pesos_gpu[f"{pa}.input_mix_weight_down.weight"],
                    ctx.pesos_gpu[f"{pa}.input_mix_weight_up.weight"],
                    ctx.pesos_gpu[f"{pa}.block_inject_weight.weight"],
                )
            normed_attn = None
            if camada in CAMADAS_QSA_QWEN38:
                out_a = _aplicar_bloco_qsa(
                    torch,
                    mixed_a,
                    prefixo_camada=f"model.layers.{camada}.self_attn",
                    inicio_pos=pos0,
                    pagina_base=ctx.pagina_base,
                    pesos_gpu=ctx.pesos_gpu,
                    buffers_gpu=ctx.buffers_gpu,
                    cos_cache=ctx.cos_cache,
                    sin_cache=ctx.sin_cache,
                    rope_deslocamento=0,
                    paginas_slot=ctx.paginas_slot,
                    posicoes_mrope_3d=ctx.pos_mrope_t,
                    mrope_section=ctx.mrope_section,
                    mrope_interleaved=ctx.mrope_interleaved,
                    slot=ctx.slot,
                )
            else:
                out_a, ctx.estados_gdn_S[camada], ctx.hists_gdn_conv[camada] = _aplicar_bloco_gdn(
                    torch,
                    mixed_a,
                    camada=camada,
                    slot=ctx.slot,
                    pesos_gpu=ctx.pesos_gpu,
                    buffers_gpu=ctx.buffers_gpu,
                    estado_S=ctx.estados_gdn_S[camada],
                    hist_conv=ctx.hists_gdn_conv[camada],
                    atualizar_pools=gravar_pools,
                )

            # Sub-bloco MoE com HC (funde injetar + hc_norm do MoE em 1 passada HBM3).
            pm = f"model.layers.{camada}.mlp_hyper_connection"
            x, normed_mlp = _hc_injetar_e_norm(torch, x, out_a, raw_a, ctx.pesos_gpu[f"{pm}.hc_norm.weight"])
            if normed_mlp is not None:
                mixed_m, raw_m = _hc_misturar(
                    torch,
                    x,
                    ctx.pesos_gpu[f"{pm}.hc_norm.weight"],
                    ctx.pesos_gpu[f"{pm}.input_mix_weight_down.weight"],
                    ctx.pesos_gpu[f"{pm}.input_mix_weight_up.weight"],
                    ctx.pesos_gpu[f"{pm}.block_inject_weight.weight"],
                    normed_precomputado=normed_mlp,
                )
            else:
                mixed_m, raw_m = _hc_misturar(
                    torch,
                    x,
                    ctx.pesos_gpu[f"{pm}.hc_norm.weight"],
                    ctx.pesos_gpu[f"{pm}.input_mix_weight_down.weight"],
                    ctx.pesos_gpu[f"{pm}.input_mix_weight_up.weight"],
                    ctx.pesos_gpu[f"{pm}.block_inject_weight.weight"],
                )
            del normed_mlp
            out_m = _aplicar_bloco_moe(
                torch,
                mixed_m,
                prefixo_camada=f"model.layers.{camada}.mlp",
                pesos_gpu=ctx.pesos_gpu,
            )
            if 1 <= camada < NUM_CAMADAS_QWEN38 - 1:
                pa_prox = f"model.layers.{camada + 1}.attn_hyper_connection"
                x, normed_attn = _hc_injetar_e_norm(
                    torch, x, out_m, raw_m, ctx.pesos_gpu[f"{pa_prox}.hc_norm.weight"]
                )
            else:
                x = _hc_injetar(torch, x, out_m, raw_m)
                normed_attn = None

            if ctx.capturar_taps_dflash2 is not None and camada in ctx.camadas_taps_dflash2_set:
                pos_jan_ini = max(ctx.inicio_pos, ctx.total_prompt - ctx.janela_taps_dflash2)
                if pos1 > pos_jan_ini:
                    ini_loc = max(0, pos_jan_ini - pos0)
                    ctx.capturar_taps_dflash2(camada, x[ini_loc:], pos0 + ini_loc, pos1)

        if ctx.incluir_draft_mtp:
            ctx.partes_x_final.append(x)

        if eh_ckpt_extra and ctx.callback_checkpoint_extra is not None:
            h_ckpt_extra_tmp = x[-1:]

        if eh_checkpoint and ctx.callback_checkpoint is not None:
            h_ckpt_tmp = x[-1:]

        if eh_ultimo:
            h_ultimo_tmp = x[-1:]
            pf = "model.hyper_connection_mixer"
            ctx.mixed_final_ultimo, _ = _hc_misturar(
                torch,
                x[-1:],
                ctx.pesos_gpu[f"{pf}.hc_norm.weight"],
                ctx.pesos_gpu[f"{pf}.input_mix_weight_down.weight"],
                ctx.pesos_gpu[f"{pf}.input_mix_weight_up.weight"],
                None,
            )

    # Materializa clones persistentes e dispara `callback_checkpoint` / `callback_checkpoint_extra` explicitamente
    # fora de `inference_mode()`, impedindo que buffers reutilizados entre turnos (ex.: `ckpt_prompt_estados`)
    # virem tensores de inferência.
    if (
        (eh_ultimo and h_ultimo_tmp is not None)
        or (eh_checkpoint and ctx.callback_checkpoint is not None and h_ckpt_tmp is not None)
        or (eh_ckpt_extra and ctx.callback_checkpoint_extra is not None and h_ckpt_extra_tmp is not None)
    ):
        inf_mode = getattr(torch, "inference_mode", None)
        ctx_inf_false = inf_mode(False) if callable(inf_mode) else contextlib.nullcontext()
        with ctx_inf_false:
            if eh_ultimo and h_ultimo_tmp is not None:
                ctx.h_alvo_ultimo = h_ultimo_tmp.detach().clone()
            if eh_ckpt_extra and ctx.callback_checkpoint_extra is not None and h_ckpt_extra_tmp is not None:
                ctx.callback_checkpoint_extra(pos1, h_ckpt_extra_tmp.detach().clone())
            if eh_checkpoint and ctx.callback_checkpoint is not None and h_ckpt_tmp is not None:
                ctx.callback_checkpoint(pos1, h_ckpt_tmp.detach().clone())

    if ctx.callback_progresso is not None:
        ctx.callback_progresso((pos1 - ctx.inicio_pos) / max(ctx.novos, 1))

    ctx.pos_atual = pos1
    if ctx.pos_atual >= ctx.total_prompt:
        ctx.concluido = True
        return False
    return True


def finalizar_prefill_matricial(ctx: ContextoPrefillMatricial) -> dict[str, Any]:
    """Calcula a cabeça final (`lm_head`), popula o KV do draft MTP (`d1/d2/d3`) e libera buffers temporários de `ctx`.

    @param ctx Contexto `ContextoPrefillMatricial` que já executou todos os chunks até `total_prompt`.
    @return Dicionário idêntico ao retorno de `executar_prefill_matricial`.
    @throws RuntimeError Se chamado antes de todos os chunks de `ctx` terem sido executados.
    @throws ValueError Se em continuação de prefixo (`inicio_pos > 0`) faltar `h_alvo_anterior`.
    @llmdoc Terceira e última etapa da API incremental; registra `_ULTIMO_H_ALVO_POR_SLOT[ctx.slot]` e limpa
            `ctx.partes_x_final` após popular o KV do draft para devolver HBM3 imediatamente.
    """
    if ctx.pos_atual < ctx.total_prompt or ctx.mixed_final_ultimo is None:
        raise RuntimeError(
            f"finalizar_prefill_matricial called before the chunks completed "
            f"(pos_atual={ctx.pos_atual}, total_prompt={ctx.total_prompt})"
        )

    torch = ctx.torch
    F = torch.nn.functional

    with torch.inference_mode():
        # Cabeça final do target sobre o último token do prompt (argmax direto em BF16: 0-ULP idêntico, sem materializar 1 MiB FP32).
        logits_ultimo = F.linear(ctx.mixed_final_ultimo, ctx.pesos_gpu["lm_head.weight"])  # [1, VOCAB]
        toks_4_gpu = torch.empty((4,), dtype=torch.long, device=ctx.device)
        toks_4_gpu[0:1].copy_(torch.argmax(logits_ultimo, dim=-1).reshape(1).to(dtype=torch.long))
        tok0_t = toks_4_gpu[0:1]

        # Popula o KV cache do draft MTP em todo o trecho novo e gera os 3 primeiros rascunhos [d1, d2, d3]
        # mantendo `tok0`, `d1`, `d2`, `d3` em tensor GPU `[4]` e fazendo 1 única transferência D2H `.tolist()`.
        # Em continuação de prefixo (`inicio_pos > 0`), recalcula a fronteira `inicio_pos - 1` do draft
        # com o novo `prompt_ids[inicio_pos]` sempre que o hidden `h_alvo` anterior estiver disponível.
        draft_tokens: list[int] = []
        draft_pos_anterior_recalculada = False
        if ctx.incluir_draft_mtp:
            if ctx.inicio_pos > 0:
                h_prev = ctx.h_alvo_anterior
                if h_prev is None and ctx.write_pos_inicial == 0:
                    entrada_cache = _ULTIMO_H_ALVO_POR_SLOT.get(ctx.slot)
                    if isinstance(entrada_cache, tuple) and len(entrada_cache) == 5:
                        motor_salvo, pos_salva, dig_salvo, dig_midia_salvo, h_salvo = entrada_cache
                        dig_midia_ini = _digest_midia_cache_h(
                            ctx.inputs_embeds,
                            ctx.digest_midia,
                            ctx.faixas_midias,
                            ctx.inicio_pos,
                            ctx.total_prompt,
                            inputs_embeds_offset=ctx.inputs_embeds_offset,
                        )
                        if (
                            motor_salvo == id(ctx.pesos_gpu)
                            and pos_salva == ctx.inicio_pos
                            and dig_salvo == _digest_tokens(ctx.prompt_ids[: ctx.inicio_pos])
                            and dig_midia_ini is not None
                            and dig_midia_salvo == dig_midia_ini
                        ):
                            h_prev = h_salvo
                if h_prev is None:
                    raise ValueError(
                        f"Prefix continuation with MTP draft (slot={ctx.slot}, inicio_pos={ctx.inicio_pos}) requires "
                        "`h_alvo_anterior` (or a cache entry exactly at `inicio_pos`) to recompute "
                        "the `inicio_pos - 1` boundary of the draft KV without stale state."
                    )
                h_prev_t = h_prev.to(device=ctx.device, dtype=torch.bfloat16).reshape(1, HC_RAMOS * OCULTO_QWEN38)
                ids_prev = torch.tensor([ctx.prompt_ids[ctx.inicio_pos]], dtype=torch.long, device=ctx.device)
                emb_prev = (
                    ctx.inputs_embeds[ctx.inicio_pos - ctx.inputs_embeds_offset : ctx.inicio_pos - ctx.inputs_embeds_offset + 1]
                    if ctx.inputs_embeds is not None
                    else None
                )
                _executar_camada_draft_mtp(
                    torch,
                    h_prev_t,
                    ids_prev,
                    inicio_pos=ctx.inicio_pos - 1,
                    pagina_base=ctx.pagina_base,
                    pesos_gpu=ctx.pesos_gpu,
                    buffers_gpu=ctx.buffers_gpu,
                    cos_cache=ctx.cos_cache,
                    sin_cache=ctx.sin_cache,
                    paginas_slot=ctx.paginas_slot,
                    inputs_embeds=emb_prev,
                    posicoes_mrope_3d=ctx.pos_mrope_t,
                    rope_deslocamento=1,
                    mrope_section=ctx.mrope_section,
                    mrope_interleaved=ctx.mrope_interleaved,
                    slot=ctx.slot,
                )
                draft_pos_anterior_recalculada = True
            ids_shift_host = ctx.prompt_ids[ctx.inicio_pos + 1 : ctx.total_prompt]
            n_shift_host = len(ids_shift_host)
            pos_d = ctx.inicio_pos
            x_d_ultimo = None
            mixed_d_ultimo = None
            for parte_x in ctx.partes_x_final:
                tam_p = int(parte_x.shape[0])
                off_rel = pos_d - ctx.inicio_pos
                fim_rel = off_rel + tam_p
                if fim_rel <= n_shift_host:
                    ids_p = torch.tensor(
                        ids_shift_host[off_rel:fim_rel], dtype=torch.long, device=ctx.device
                    )
                elif off_rel < n_shift_host:
                    ids_host_p = torch.tensor(
                        ids_shift_host[off_rel:n_shift_host], dtype=torch.long, device=ctx.device
                    )
                    ids_p = torch.cat([ids_host_p, tok0_t], dim=0)
                else:
                    ids_p = tok0_t
                emb_p: Any = None
                if ctx.inputs_embeds is not None:
                    ini_e = pos_d + 1 - ctx.inputs_embeds_offset
                    fim_e = min(pos_d + tam_p + 1, ctx.total_prompt) - ctx.inputs_embeds_offset
                    if fim_e - ini_e == tam_p:
                        emb_p = ctx.inputs_embeds[ini_e:fim_e]
                    else:
                        emb_greedy = torch.index_select(
                            ctx.pesos_gpu["model.embed_tokens.weight"], 0, ids_p[-1:]
                        )
                        if fim_e > ini_e:
                            emb_p = torch.cat(
                                [ctx.inputs_embeds[ini_e:fim_e].to(device=ctx.device, dtype=torch.bfloat16), emb_greedy],
                                dim=0,
                            )
                        else:
                            emb_p = emb_greedy
                x_d_chunk, mixed_d_ultimo = _executar_camada_draft_mtp(
                    torch,
                    parte_x,
                    ids_p,
                    inicio_pos=pos_d,
                    pagina_base=ctx.pagina_base,
                    pesos_gpu=ctx.pesos_gpu,
                    buffers_gpu=ctx.buffers_gpu,
                    cos_cache=ctx.cos_cache,
                    sin_cache=ctx.sin_cache,
                    paginas_slot=ctx.paginas_slot,
                    inputs_embeds=emb_p,
                    posicoes_mrope_3d=ctx.pos_mrope_t,
                    rope_deslocamento=1,
                    mrope_section=ctx.mrope_section,
                    mrope_interleaved=ctx.mrope_interleaved,
                    slot=ctx.slot,
                )
                x_d_ultimo = x_d_chunk[-1:]
                pos_d += tam_p
                if ctx.callback_checkpoint_draft is not None and (
                    (ctx.ckpt_alvo is not None and pos_d == ctx.ckpt_alvo)
                    or (pos_d in ctx.posicoes_ckpt_extra)
                ):
                    inf_d = getattr(torch, "inference_mode", None)
                    ctx_inf_d = inf_d(False) if callable(inf_d) else contextlib.nullcontext()
                    with ctx_inf_d:
                        ctx.callback_checkpoint_draft(pos_d)
            ctx.partes_x_final.clear()

            def _gravar_argmax_draft(mixed_t: Any, dest_1: Any) -> Any:
                if ctx.fn_argmax_draft is not None:
                    res_d = ctx.fn_argmax_draft(mixed_t)
                    if isinstance(res_d, torch.Tensor):
                        dest_1.copy_(res_d.reshape(1).to(device=ctx.device, dtype=torch.long))
                    else:
                        dest_1.fill_(int(res_d))
                    return dest_1
                logits_d = F.linear(mixed_t, ctx.pesos_gpu["lm_head.weight"])
                dest_1.copy_(torch.argmax(logits_d, dim=-1).reshape(1).to(dtype=torch.long))
                return dest_1

            # d1 a partir do último token do prefill do draft (mantém o token na GPU sem sync D2H).
            tok_cur_t = _gravar_argmax_draft(mixed_d_ultimo, toks_4_gpu[1:2])

            # d2 e d3 via 2 passos M=1 do draft (posições total_prompt e total_prompt+1; o 1º passo T=4
            # sobrescreverá essas posições no KV cache do draft com as posições verificadas reais).
            x_cur = x_d_ultimo
            pos_spec = ctx.total_prompt
            rope_desl_spec = 1 + ctx.mrope_delta_pre
            for passo_d in range(2):
                x_cur, mixed_cur = _executar_camada_draft_mtp(
                    torch,
                    x_cur,
                    tok_cur_t,
                    inicio_pos=pos_spec,
                    pagina_base=ctx.pagina_base,
                    pesos_gpu=ctx.pesos_gpu,
                    buffers_gpu=ctx.buffers_gpu,
                    cos_cache=ctx.cos_cache,
                    sin_cache=ctx.sin_cache,
                    paginas_slot=ctx.paginas_slot,
                    rope_deslocamento=rope_desl_spec,
                    slot=ctx.slot,
                )
                tok_cur_t = _gravar_argmax_draft(mixed_cur, toks_4_gpu[passo_d + 2 : passo_d + 3])
                pos_spec += 1

            # Única transferência D2H dos 4 tokens [greedy_tok, d1, d2, d3] (elimina 4 syncs seriais .item()).
            toks_4 = [int(v) for v in toks_4_gpu.tolist()]
            greedy_tok = toks_4[0]
            draft_tokens = toks_4[1:]
        else:
            greedy_tok = int(tok0_t.item())

        if ctx.h_alvo_ultimo is not None:
            dig_midia_fim = _digest_midia_cache_h(
                ctx.inputs_embeds,
                ctx.digest_midia,
                ctx.faixas_midias,
                ctx.total_prompt,
                ctx.total_prompt,
                inputs_embeds_offset=ctx.inputs_embeds_offset,
            )
            if dig_midia_fim is not None:
                _ULTIMO_H_ALVO_POR_SLOT[ctx.slot] = (
                    id(ctx.pesos_gpu),
                    ctx.total_prompt,
                    _digest_tokens(ctx.prompt_ids),
                    dig_midia_fim,
                    ctx.h_alvo_ultimo,
                )
            else:
                _ULTIMO_H_ALVO_POR_SLOT.pop(ctx.slot, None)

    return {
        "logits_ultimo": logits_ultimo,
        "greedy_token": greedy_tok,
        "draft_tokens": draft_tokens,
        "tokens_processados": ctx.novos,
        "h_alvo_ultimo": ctx.h_alvo_ultimo,
        "draft_pos_anterior_recalculada": draft_pos_anterior_recalculada,
    }


def executar_prefill_matricial(
    torch: Any,
    *,
    prompt_ids: list[int],
    inicio_pos: int,
    slot: int,
    pagina_base: int,
    write_pos_inicial: int,
    pesos_gpu: dict[str, Any],
    buffers_gpu: dict[str, Any],
    tabela_ple_u8: np.ndarray,
    lut_ple_bf16: Any,
    mult_u64: np.ndarray,
    sizes_i64: np.ndarray,
    offs_i64: np.ndarray,
    ptr_ple_device: int = 0,
    ptr_ple_hbm3: int = 0,
    linhas_ple_hbm3: int = 0,
    total_linhas_ple: int = 0,
    incluir_draft_mtp: bool = True,
    chunk_tamanho: int = CHUNK_PREFILL_PADRAO,
    callback_progresso: Callable[[float], None] | None = None,
    paginas_slot: Any = None,
    num_accepted_prev: int = 1,
    h_alvo_anterior: Any = None,
    pos_checkpoint: int | None = None,
    callback_checkpoint: Callable[[int, Any], None] | None = None,
    posicoes_checkpoint_extra: Sequence[int] | None = None,
    callback_checkpoint_extra: Callable[[int, Any], None] | None = None,
    callback_checkpoint_draft: Callable[[int], None] | None = None,
    inputs_embeds: Any = None,
    inputs_embeds_offset: int = 0,
    posicoes_mrope_3d: Any = None,
    mrope_section: tuple[int, int, int] = (11, 11, 10),
    mrope_interleaved: bool = True,
    digest_midia: bytes = b"",
    faixas_midias: Sequence[tuple[int, int, bytes]] = (),
    capturar_taps_dflash2: Callable[[int, Any, int, int], None] | None = None,
    camadas_taps_dflash2: Sequence[int] = (5, 15, 25, 35, 45),
    janela_taps_dflash2: int = 2048,
    fn_argmax_draft: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """Executa o prefill matricial completo do trecho `[inicio_pos, len(prompt_ids))` no `slot`.

    @param torch Módulo torch (ROCm).
    @param prompt_ids Lista completa dos tokens do prompt (inclui prefixo reaproveitado até `inicio_pos`).
    @param inicio_pos Quantidade de tokens de prefixo já presentes no cache do `slot` (`0 <= inicio_pos < len(prompt_ids)`).
    @param slot Índice do slot de estado (`0..vagas-1`).
    @param pagina_base Página física inicial deste slot (`slot * colunas_por_slot`).
    @param write_pos_inicial Cursor `write_pos` ReplaySSM do slot antes deste prefill (`0` após reset).
    @param pesos_gpu Pesos residentes na HBM3 (mesmos do megakernel).
    @param buffers_gpu Buffers de estado residentes na HBM3 (mesmos do megakernel).
    @param tabela_ple_u8 Visão NumPy `[320001536, 160]` uint8 na RAM.
    @param lut_ple_bf16 LUT BF16 `[256]` de decodificação PLE.
    @param mult_u64 Constantes `layer_multipliers` CPU.
    @param sizes_i64 Constantes `ngram_heads_vocab_sizes` CPU.
    @param offs_i64 Constantes `ngram_heads_offsets` CPU.
    @param incluir_draft_mtp Se True, popula KV do draft MTP e devolve `[d1, d2, d3]`.
    @param chunk_tamanho Tamanho máximo de bloco processado por vez (padrão `CHUNK_PREFILL_PADRAO`).
    @param callback_progresso Callback opcional `fn(fracao)` chamado a cada bloco.
    @param paginas_slot Tensor `torch.int64` `[n_paginas]` na GPU mapeando página lógica -> página física.
    @param num_accepted_prev Quantidade de tokens aceitos no passo anterior do slot (`1..4`).
    @param h_alvo_anterior Hidden HC BF16 opcional `[1, 10240]` (ou `[10240]`) da posição `inicio_pos - 1` do target.
           Quando fornecido (ou encontrado no cache interno do `slot` validado por digest do prefixo com
           `write_pos_inicial == 0`), a entrada `inicio_pos - 1` do KV/compressed cache do draft MTP é recalculada
           com o novo `prompt_ids[inicio_pos]` antes de processar `[inicio_pos, total_prompt)`.
    @param pos_checkpoint Posição opcional (`inicio_pos < pos_checkpoint < total_prompt`) onde o laço fecha um bloco
           e grava os pools recorrentes GDN/PLE para que `callback_checkpoint(pos_checkpoint, h_alvo)` capture um
           checkpoint limpo anterior ao sufixo de template (`<|im_start|>assistant\n<think>...`).
    @param callback_checkpoint Callback opcional `fn(pos_checkpoint, h_alvo_ckpt)` invocado exatamente ao concluir
           o bloco que termina em `pos_checkpoint`.
    @param inputs_embeds Tensor opcional `[total_prompt, 2560]` BF16 já mesclado com embeddings da torre visual.
           Quando `None` (texto puro), usa `embed_tokens` diretamente com zero overhead.
    @param posicoes_mrope_3d Tensor ou array `int64` opcional `[3, total_prompt]` com posições 3D M-RoPE `[T, H, W]`.
           Quando `None` (texto puro), usa RoPE 1D direto com zero overhead.
    @param mrope_section Seções `(t, h, w)` do M-RoPE somando `32` (padrão `(11, 11, 10)`).
    @param mrope_interleaved Se `True`, usa intercalação `T, H, W, ...` canônica de 3D M-RoPE (`flash_decode.hip` / `qwen4_decode.hip`).
    @return Dicionário com `logits_ultimo` (`[1, VOCAB]` BF16), `greedy_token` (`int`),
            `draft_tokens` (`list[int]` de tamanho 3 quando `incluir_draft_mtp=True`, senão `[]`),
            `tokens_processados` (`int`), `h_alvo_ultimo` (`[1, 10240]` BF16) e
            `draft_pos_anterior_recalculada` (`bool`).
    @throws ValueError Se `prompt_ids` for vazio, `inicio_pos >= len(prompt_ids)` ou shapes multimodais divergirem.
    @llmdoc Delega integralmente a `preparar_prefill_matricial`, `executar_um_chunk_prefill_matricial` e
            `finalizar_prefill_matricial` (zero duplicação de código e 100% retrocompatível). Ao final, todos os
            estados do `slot` ficam alinhados com `write_pos=0`, `conv.num_accepted=1`, `ple.num_accepted=1` e
            `has_initial_state=1`, prontos para entrar direto no decode `T=4 + MTP3`.
    """
    ctx = preparar_prefill_matricial(
        torch,
        prompt_ids=prompt_ids,
        inicio_pos=inicio_pos,
        slot=slot,
        pagina_base=pagina_base,
        write_pos_inicial=write_pos_inicial,
        pesos_gpu=pesos_gpu,
        buffers_gpu=buffers_gpu,
        tabela_ple_u8=tabela_ple_u8,
        lut_ple_bf16=lut_ple_bf16,
        mult_u64=mult_u64,
        sizes_i64=sizes_i64,
        offs_i64=offs_i64,
        ptr_ple_device=ptr_ple_device,
        ptr_ple_hbm3=ptr_ple_hbm3,
        linhas_ple_hbm3=linhas_ple_hbm3,
        total_linhas_ple=total_linhas_ple,
        incluir_draft_mtp=incluir_draft_mtp,
        chunk_tamanho=chunk_tamanho,
        callback_progresso=callback_progresso,
        paginas_slot=paginas_slot,
        num_accepted_prev=num_accepted_prev,
        h_alvo_anterior=h_alvo_anterior,
        pos_checkpoint=pos_checkpoint,
        callback_checkpoint=callback_checkpoint,
        posicoes_checkpoint_extra=posicoes_checkpoint_extra,
        callback_checkpoint_extra=callback_checkpoint_extra,
        callback_checkpoint_draft=callback_checkpoint_draft,
        inputs_embeds=inputs_embeds,
        inputs_embeds_offset=inputs_embeds_offset,
        posicoes_mrope_3d=posicoes_mrope_3d,
        mrope_section=mrope_section,
        mrope_interleaved=mrope_interleaved,
        digest_midia=digest_midia,
        faixas_midias=faixas_midias,
        capturar_taps_dflash2=capturar_taps_dflash2,
        camadas_taps_dflash2=camadas_taps_dflash2,
        janela_taps_dflash2=janela_taps_dflash2,
        fn_argmax_draft=fn_argmax_draft,
    )
    while executar_um_chunk_prefill_matricial(ctx):
        pass
    return finalizar_prefill_matricial(ctx)
