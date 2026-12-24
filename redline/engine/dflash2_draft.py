"""Rascunhador DFlash2 do Qwen4 e do Flash-Next: configuração, carga do checkpoint e execução nos kernels nativos.

O passo inteiro roda em `dflash2_draft.so` e entra no HIP Graph do modelo alvo. O modelo de referência em PyTorch, usado
nos testes de paridade, está em `tests/referencia_dflash2.py`.

@package redline.engine.dflash2_draft
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import json
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import torch
from torch import Tensor
from safetensors.torch import load_file as _carregar_safetensors_lib

from redline.engine.gpu_arch import placa_ativa


MAX_M_SKINNY_DFLASH2_HIP: int = 32
MAX_M_PODA2_DFLASH2_HIP: int = 16
MAX_BLKS_LM_HEAD_DFLASH2_HIP: int = 304
MAX_SPLITS_ATTN_DFLASH2_HIP: int = 32
MODOS_TAP_DFLASH2_VALIDOS: tuple[str, ...] = ("mixed_a", "hc_mean", "hc_stream0", "hc_sum")
VERIFICADORES_DFLASH2_VALIDOS: tuple[str, ...] = ("bloco", "leviathan")
_MAPA_DTYPE_SAFETENSORS: dict[str, tuple[torch.dtype, int]] = {
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
    "F64": (torch.float64, 8),
    "I64": (torch.int64, 8),
    "I32": (torch.int32, 4),
    "I16": (torch.int16, 2),
    "I8": (torch.int8, 1),
    "U8": (torch.uint8, 1),
}

_MAPA_DTYPE_CONFIG: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}

_ALIASES_CHAVES_SELETOR: dict[str, str] = {
    "candidate_selector.predecessor_codebook.weight": "candidate_selector.predecessor_codebook",
    "candidate_selector.successor_codebook.weight": "candidate_selector.successor_codebook",
}


# ---------------------------------------------------------------------------
# Configuração e validação de checkpoint
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfigDFlash2:
    """Configuração estrutural imutável de um checkpoint `DFlash2DraftModel`.

    @llmdoc Unifica o formato de `config.json` de `Qwen4-35B-A3B-Dflash2` (`RadixArk`/`incoai`, `H=2048, I=6144,
            16Q/2KV, hd=128, is_causal=True, rope_theta=10_000_000, taps=(19,23,27,31,35)`) e
            `Qwen3.8-Flash-Next-DFlash2` (`incoai`, `H=2560, I=7680, 32Q/8KV, hd=128, is_causal=False,
            rope_theta=10_000, taps=(5,15,25,35,45)`). Valida todas as invariantes no `__post_init__`.
            - Qwen4 (`eh_qwen4=True`, `modo_tap_padrao="mixed_a"`): captura `mixed_a` (saída de
              `attn_hyper_connection.mix`, já `[N, H]`) com offset `+1` em `camadas_captura_efetivas(True)` -> `(20,
              24, 28, 32, 36)`.
            - Flash-Next (`eh_qwen4=False`, `modo_tap_padrao="hc_mean"`): captura pós-camada com média FP32 dos 4
              ramos HC (`offset=0`) em `camadas_captura_efetivas(False)` -> `(5, 15, 25, 35, 45)`.
    """

    hidden_size: int
    intermediate_size: int
    vocab_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    is_causal: bool
    sliding_window: int | None
    use_sliding_window: bool
    block_size: int
    target_layer_ids: tuple[int, ...]
    mask_token_id: int
    conv_kernel_size: int
    conv_group_size: int
    selector_rank: int
    selector_top_k: int
    max_position_embeddings: int = 1048576
    partial_rotary_factor: float = 1.0
    rope_is_neox_style: bool = True
    attention_bias: bool = False
    use_gemma_norm: bool = False
    output_multiplier: float = 1.0
    final_logit_softcapping: float | None = None
    input_embedding_scale: float = 1.0
    dtype_nome: str = "bfloat16"
    layer_types: tuple[str, ...] = ()
    arquitetura: str = "DFlash2DraftModel"

    def __post_init__(self) -> None:
        if self.hidden_size <= 0 or self.intermediate_size <= 0:
            raise ValueError(
                f"Invalid hidden dimensions: hidden_size={self.hidden_size}, "
                f"intermediate_size={self.intermediate_size}."
            )
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}.")
        if self.num_hidden_layers <= 0:
            raise ValueError(f"num_hidden_layers must be positive, got {self.num_hidden_layers}.")
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError(
                f"Invalid heads: Q={self.num_attention_heads}, KV={self.num_key_value_heads}."
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be a multiple of "
                f"num_key_value_heads ({self.num_key_value_heads})."
            )
        if self.head_dim <= 0 or self.head_dim % 2 != 0:
            raise ValueError(f"head_dim must be a positive even number, got {self.head_dim}.")
        if not (0.0 < self.partial_rotary_factor <= 1.0):
            raise ValueError(
                f"partial_rotary_factor must be in (0, 1], got {self.partial_rotary_factor}."
            )
        dim_rot = int(round(self.head_dim * self.partial_rotary_factor))
        if dim_rot <= 0 or dim_rot % 2 != 0:
            raise ValueError(f"Invalid rotary dimension: {dim_rot}.")
        if self.rope_theta <= 0.0:
            raise ValueError(f"rope_theta must be positive, got {self.rope_theta}.")
        if self.rms_norm_eps <= 0.0:
            raise ValueError(f"rms_norm_eps must be positive, got {self.rms_norm_eps}.")
        if self.sliding_window is not None and self.sliding_window <= 0:
            raise ValueError(f"sliding_window must be positive or None, got {self.sliding_window}.")
        if self.block_size < 2:
            raise ValueError(f"block_size must be >= 2, got {self.block_size}.")
        if len(self.target_layer_ids) == 0:
            raise ValueError("target_layer_ids cannot be empty.")
        if any(idx < 0 for idx in self.target_layer_ids):
            raise ValueError(f"target_layer_ids contains a negative index: {self.target_layer_ids}.")
        if not (0 <= self.mask_token_id < self.vocab_size):
            raise ValueError(
                f"mask_token_id ({self.mask_token_id}) outside the vocabulary [0, {self.vocab_size})."
            )
        if self.conv_kernel_size <= 0:
            raise ValueError(f"conv_kernel_size must be positive, got {self.conv_kernel_size}.")
        if self.conv_group_size <= 0 or self.hidden_size % self.conv_group_size != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"conv_group_size ({self.conv_group_size})."
            )
        if self.selector_rank <= 0 or self.selector_top_k <= 0 or self.selector_top_k > self.vocab_size:
            raise ValueError(
                f"Invalid selector parameters: rank={self.selector_rank}, "
                f"top_k={self.selector_top_k}, vocab_size={self.vocab_size}."
            )
        if self.final_logit_softcapping is not None and self.final_logit_softcapping <= 0.0:
            raise ValueError(
                f"final_logit_softcapping must be positive or None, got {self.final_logit_softcapping}."
            )
        if self.layer_types and len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"len(layer_types)={len(self.layer_types)} differs from num_hidden_layers={self.num_hidden_layers}."
            )

    @property
    def num_grupos_conv(self) -> int:
        """Número de grupos de canais na convolução dinâmica agrupada (`H // g`)."""
        return self.hidden_size // self.conv_group_size

    @property
    def dim_contexto_alvo(self) -> int:
        """Largura de entrada da projeção `fc` (`len(target_layer_ids) * hidden_size`)."""
        return len(self.target_layer_ids) * self.hidden_size

    def camadas_captura_efetivas(
        self,
        eh_qwen4: bool | None = None,
        *,
        modo_tap: str | None = None,
    ) -> tuple[int, ...]:
        """Retorna os índices zero-based efetivos de captura no motor alvo conforme arquitetura e `modo_tap`.

        @param eh_qwen4 Indica se o modelo alvo é `Qwen4-35B-A3B` (`True`, offset `+1` no modo `mixed_a`)
                        ou `Qwen3.8-Flash-Next` (`False`, offset `0` no modo `hc_mean`). Quando `None`,
                        infere a partir de `self.is_causal`.
        @param modo_tap Estratégia de captura (`"mixed_a"`, `"hc_mean"`, `"hc_stream0"` ou `"hc_sum"`).
                        Quando `None`, usa `"mixed_a"` se `eh_qwen4` else `"hc_mean"`.
        @return Tupla de índices de camada no motor alvo (`(20, 24, 28, 32, 36)` para Qwen4 `mixed_a`
                ou `(5, 15, 25, 35, 45)` para Flash-Next `hc_mean`).
        @llmdoc No `MotorQwen4MI300`, `attn_hyper_connection.mix` (`mixed_a`) da camada `l + 1` consome
                exatamente a saída pós-MLP da camada `l`, justificando o deslocamento `+1` sobre
                `target_layer_ids = (19, 23, 27, 31, 35)` -> `(20, 24, 28, 32, 36)`.
        """
        alvo_qwen4 = self.is_causal if eh_qwen4 is None else bool(eh_qwen4)
        modo = ("mixed_a" if alvo_qwen4 else "hc_mean") if modo_tap is None else str(modo_tap)
        if modo not in MODOS_TAP_DFLASH2_VALIDOS:
            raise ValueError(
                f"Invalid modo_tap: {modo!r}. Use one of {MODOS_TAP_DFLASH2_VALIDOS}."
            )
        if alvo_qwen4 and modo == "mixed_a":
            return tuple(int(idx) + 1 for idx in self.target_layer_ids)
        return self.target_layer_ids

    def tamanho_bloco_adaptativo(self, tamanho_lote: int) -> int:
        """Escolhe o tamanho de bloco `T` ótimo por lote `B` (`T=8` em `B<=2`, `T=4` em `B>=3` no Qwen4; `T=8` em Flash-Next).

        @param tamanho_lote Número de sequências simultâneas `B >= 1`.
        @return Largura de bloco `T` recomendada (`4` ou `8`, limitada a `self.block_size`).
        """
        if tamanho_lote <= 0:
            raise ValueError(f"tamanho_lote must be positive, got {tamanho_lote}.")
        if self.is_causal and tamanho_lote >= 3:
            return min(4, self.block_size)
        return min(8, self.block_size)

    def tensores_esperados(self) -> dict[str, tuple[int, ...]]:
        """Retorna o mapa completo de nomes canônicos e shapes exatos esperados em `model.safetensors`.

        @llmdoc Para 5 camadas DFlash2, produz exatamente 81 tensores (6 de topo + 15 por camada).
        """
        h = self.hidden_size
        inter = self.intermediate_size
        nq = self.num_attention_heads
        nkv = self.num_key_value_heads
        hd = self.head_dim
        k = self.conv_kernel_size
        grupos = self.num_grupos_conv
        rank = self.selector_rank
        vocab = self.vocab_size

        esperados: dict[str, tuple[int, ...]] = {
            "fc.weight": (h, self.dim_contexto_alvo),
            "hidden_norm.weight": (h,),
            "norm.weight": (h,),
            "candidate_selector.hidden_projection.weight": (rank, h),
            "candidate_selector.predecessor_codebook": (vocab, rank),
            "candidate_selector.successor_codebook": (vocab, rank),
        }
        for i in range(self.num_hidden_layers):
            p = f"layers.{i}"
            esperados[f"{p}.input_layernorm.weight"] = (h,)
            esperados[f"{p}.post_attention_layernorm.weight"] = (h,)
            esperados[f"{p}.attention_conv.base_kernel"] = (2, k, h)
            esperados[f"{p}.attention_conv.kernel_projection.weight"] = (2 * k * grupos, h)
            esperados[f"{p}.mlp_conv.base_kernel"] = (2, k, h)
            esperados[f"{p}.mlp_conv.kernel_projection.weight"] = (2 * k * grupos, h)
            esperados[f"{p}.self_attn.q_proj.weight"] = (nq * hd, h)
            esperados[f"{p}.self_attn.k_proj.weight"] = (nkv * hd, h)
            esperados[f"{p}.self_attn.v_proj.weight"] = (nkv * hd, h)
            esperados[f"{p}.self_attn.o_proj.weight"] = (h, nq * hd)
            esperados[f"{p}.self_attn.q_norm.weight"] = (hd,)
            esperados[f"{p}.self_attn.k_norm.weight"] = (hd,)
            esperados[f"{p}.mlp.gate_proj.weight"] = (inter, h)
            esperados[f"{p}.mlp.up_proj.weight"] = (inter, h)
            esperados[f"{p}.mlp.down_proj.weight"] = (h, inter)
        return esperados

    @classmethod
    def de_dicionario(cls, dados: Mapping[str, Any]) -> ConfigDFlash2:
        """Constrói e valida `ConfigDFlash2` a partir de um dicionário lido de `config.json`."""
        dflash = dados.get("dflash_config") or {}
        if not isinstance(dflash, Mapping):
            raise ValueError("Field 'dflash_config' in config.json must be a JSON object.")

        def _obter(chave: str, padrao: Any = None, obrigatorio: bool = False) -> Any:
            if chave in dflash and dflash[chave] is not None:
                return dflash[chave]
            if chave in dados and dados[chave] is not None:
                return dados[chave]
            if obrigatorio:
                raise ValueError(f"Required field missing from config.json: {chave!r}.")
            return padrao

        rope_params = dados.get("rope_parameters") or dados.get("rope_scaling") or {}
        rope_theta_raw = dados.get("rope_theta")
        if rope_theta_raw is None and isinstance(rope_params, Mapping):
            rope_theta_raw = rope_params.get("rope_theta")
        if rope_theta_raw is None:
            rope_theta_raw = 10000.0

        partial_rot_raw = dados.get("partial_rotary_factor")
        if partial_rot_raw is None and isinstance(rope_params, Mapping):
            partial_rot_raw = rope_params.get("partial_rotary_factor", 1.0)
        if partial_rot_raw is None:
            partial_rot_raw = 1.0

        hidden_size = int(_obter("hidden_size", obrigatorio=True))
        num_attention_heads = int(_obter("num_attention_heads", obrigatorio=True))
        head_dim = int(_obter("head_dim", hidden_size // num_attention_heads))
        num_key_value_heads = int(_obter("num_key_value_heads", num_attention_heads))
        num_hidden_layers = int(_obter("num_hidden_layers", obrigatorio=True))

        layer_types_raw = dados.get("layer_types")
        layer_types = tuple(str(x) for x in layer_types_raw) if layer_types_raw else ()

        is_causal_raw = dados.get("is_causal")
        if is_causal_raw is None:
            is_causal = bool(layer_types and layer_types[0] == "sliding_attention")
        else:
            is_causal = bool(is_causal_raw)

        use_sw = bool(dados.get("use_sliding_window", dados.get("sliding_window") is not None))
        sw_raw = dados.get("sliding_window")
        sliding_window = int(sw_raw) if (use_sw and sw_raw is not None) else None

        target_ids_raw = _obter("target_layer_ids")
        if target_ids_raw is None:
            num_target_layers = _obter("num_target_layers")
            if num_target_layers is None:
                raise ValueError(
                    "config.json must specify 'target_layer_ids' or 'num_target_layers'."
                )
            n_alvo = int(num_target_layers)
            if num_hidden_layers == 1:
                target_layer_ids = (n_alvo // 2,)
            else:
                inicio = 1
                fim = n_alvo - 3
                vaos = fim - inicio
                target_layer_ids = tuple(
                    round(inicio + (i * vaos) / (num_hidden_layers - 1))
                    for i in range(num_hidden_layers)
                )
        else:
            target_layer_ids = tuple(int(x) for x in target_ids_raw)

        softcap_raw = _obter("final_logit_softcapping", None)
        softcap = float(softcap_raw) if softcap_raw is not None else None

        dtype_nome = str(dados.get("torch_dtype") or dados.get("dtype") or "bfloat16")
        arqs = dados.get("architectures") or ["DFlash2DraftModel"]
        arquitetura = str(arqs[0]) if isinstance(arqs, Sequence) and len(arqs) > 0 else "DFlash2DraftModel"

        return cls(
            hidden_size=hidden_size,
            intermediate_size=int(_obter("intermediate_size", obrigatorio=True)),
            vocab_size=int(_obter("vocab_size", obrigatorio=True)),
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            rms_norm_eps=float(_obter("rms_norm_eps", 1e-6)),
            rope_theta=float(rope_theta_raw),
            is_causal=is_causal,
            sliding_window=sliding_window,
            use_sliding_window=use_sw,
            block_size=int(_obter("block_size", 8)),
            target_layer_ids=target_layer_ids,
            mask_token_id=int(_obter("mask_token_id", obrigatorio=True)),
            conv_kernel_size=int(_obter("conv_kernel_size", 2)),
            conv_group_size=int(_obter("conv_group_size", 16)),
            selector_rank=int(_obter("selector_rank", 256)),
            selector_top_k=int(_obter("selector_top_k", 16)),
            max_position_embeddings=int(dados.get("max_position_embeddings", 1048576)),
            partial_rotary_factor=float(partial_rot_raw),
            rope_is_neox_style=bool(dados.get("rope_is_neox_style", dados.get("is_neox_style", True))),
            attention_bias=bool(dados.get("attention_bias", False)),
            use_gemma_norm=bool(dados.get("use_gemma_norm", False)),
            output_multiplier=float(_obter("output_multiplier", 1.0)),
            final_logit_softcapping=softcap,
            input_embedding_scale=float(_obter("input_embedding_scale", 1.0)),
            dtype_nome=dtype_nome,
            layer_types=layer_types,
            arquitetura=arquitetura,
        )

    @classmethod
    def de_json(cls, caminho: str | Path) -> ConfigDFlash2:
        """Lê `config.json` (ou uma pasta contendo `config.json`) e devolve `ConfigDFlash2`."""
        p = Path(caminho)
        arq_cfg = p / "config.json" if p.is_dir() else p
        if not arq_cfg.is_file():
            raise FileNotFoundError(f"config.json file not found: {arq_cfg}")
        with arq_cfg.open("r", encoding="utf-8") as arq:
            dados = json.load(arq)
        if not isinstance(dados, Mapping):
            raise ValueError(f"Invalid config.json (expected a JSON object): {arq_cfg}")
        return cls.de_dicionario(dados)


def _ler_cabecalho_safetensors(caminho_safetensors: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any], int]:
    """Lê o cabeçalho JSON de um arquivo `.safetensors` em O(1) sem carregar os dados binários."""
    if not caminho_safetensors.is_file():
        raise FileNotFoundError(f"safetensors file not found: {caminho_safetensors}")
    with caminho_safetensors.open("rb") as arq:
        prefixo = arq.read(8)
        if len(prefixo) != 8:
            raise ValueError(f"Truncated safetensors file (header < 8 bytes): {caminho_safetensors}")
        tam_cabecalho = struct.unpack("<Q", prefixo)[0]
        bruto = arq.read(tam_cabecalho)
        if len(bruto) != tam_cabecalho:
            raise ValueError(f"Truncated JSON header in {caminho_safetensors}")
    cabecalho = json.loads(bruto.decode("utf-8"))
    if not isinstance(cabecalho, dict):
        raise ValueError(f"Malformed safetensors header in {caminho_safetensors}")
    metadados = cabecalho.pop("__metadata__", {})
    return cabecalho, metadados, 8 + tam_cabecalho


class CarregadorDFlash2:
    """Carregador autocontido e fail-loud de checkpoints DFlash2 (`config.json` + `model.safetensors`).

    @llmdoc Valida 100% dos nomes canônicos, shapes e dtypes antes de instanciar `ModeloRascunhoDFlash2`.
            Aceita o alias `.weight` em `candidate_selector.{predecessor,successor}_codebook` caso apareça
            em checkpoints convertidos, mas falha explicitamente diante de qualquer tensor ausente, extra
            ou com shape divergente.
    """

    @staticmethod
    def _normalizar_chave(chave: str) -> str:
        return _ALIASES_CHAVES_SELETOR.get(chave, chave)

    @classmethod
    def inspecionar_cabecalho(cls, pasta_checkpoint: str | Path) -> dict[str, Any]:
        """Audita `config.json` e o cabeçalho de `model.safetensors` sem alocar os pesos na RAM.

        @param pasta_checkpoint Diretório contendo `config.json` e `model.safetensors`.
        @return Dicionário com `config`, `total_tensores`, `total_parametros`, `bytes_arquivo`,
                `dtypes`, `metadados` e `chaves_validadas=True`.
        """
        pasta = Path(pasta_checkpoint)
        config = ConfigDFlash2.de_json(pasta / "config.json")
        arq_pesos = pasta / "model.safetensors"
        cabecalho, metadados, _ = _ler_cabecalho_safetensors(arq_pesos)

        esperados = config.tensores_esperados()
        normalizados: dict[str, tuple[tuple[int, ...], str]] = {}
        for chave_bruta, info in cabecalho.items():
            chave = cls._normalizar_chave(chave_bruta)
            if chave in normalizados:
                raise ValueError(f"Duplicate key after normalization in {arq_pesos}: {chave!r}.")
            shape = tuple(int(d) for d in info["shape"])
            normalizados[chave] = (shape, str(info["dtype"]))

        faltando = sorted(set(esperados.keys()) - set(normalizados.keys()))
        extras = sorted(set(normalizados.keys()) - set(esperados.keys()))
        if faltando or extras:
            raise ValueError(
                f"Tensor mismatch in {arq_pesos}: "
                f"missing={faltando[:10]} (total {len(faltando)}), "
                f"extras={extras[:10]} (total {len(extras)})."
            )

        total_params = 0
        dtypes_vistos: set[str] = set()
        for chave, shape_esp in esperados.items():
            shape_real, dtype_real = normalizados[chave]
            if shape_real != shape_esp:
                raise ValueError(
                    f"Shape mismatch for {chave!r} in {arq_pesos}: "
                    f"expected {shape_esp}, found {shape_real}."
                )
            total_params += math.prod(shape_real)
            dtypes_vistos.add(dtype_real)

        return {
            "pasta": str(pasta),
            "config": config,
            "total_tensores": len(normalizados),
            "total_parametros": int(total_params),
            "bytes_arquivo": int(arq_pesos.stat().st_size),
            "dtypes": sorted(dtypes_vistos),
            "metadados": metadados,
            "chaves_validadas": True,
        }

    @classmethod
    def carregar_pesos(
        cls,
        pasta_checkpoint: str | Path,
        *,
        dispositivo: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        validar_finitude: bool = False,
    ) -> tuple[ConfigDFlash2, dict[str, Tensor]]:
        """Carrega `config.json` e todos os tensores de `model.safetensors`, validando 100% do contrato."""
        pasta = Path(pasta_checkpoint)
        auditoria = cls.inspecionar_cabecalho(pasta)
        config: ConfigDFlash2 = auditoria["config"]
        arq_pesos = pasta / "model.safetensors"

        disp_alvo = torch.device(dispositivo)
        brutos = _carregar_safetensors_lib(str(arq_pesos), device=str(disp_alvo))

        esperados = config.tensores_esperados()
        pesos: dict[str, Tensor] = {}
        for chave_bruta, tensor in brutos.items():
            chave = cls._normalizar_chave(chave_bruta)
            if chave not in esperados:
                raise ValueError(f"Unexpected tensor in {arq_pesos}: {chave_bruta!r}.")
            shape_esp = esperados[chave]
            if tuple(tensor.shape) != shape_esp:
                raise ValueError(
                    f"Shape mismatch while loading {chave!r}: expected {shape_esp}, got {tuple(tensor.shape)}."
                )
            if dtype is not None and tensor.dtype != dtype:
                tensor = tensor.to(dtype=dtype)
            if validar_finitude and not bool(torch.isfinite(tensor).all().item()):
                raise ValueError(f"Non-finite tensor (NaN/Inf) detected in {chave!r} ({arq_pesos}).")
            pesos[chave] = tensor.contiguous()

        faltando = sorted(set(esperados.keys()) - set(pesos.keys()))
        if faltando:
            raise ValueError(f"Tensors missing after loading {arq_pesos}: {faltando[:10]}.")
        return config, pesos

# ---------------------------------------------------------------------------
# Primitivas matemáticas puras (RMSNorm, RoPE, extração de taps e amostragem)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Convolução dinâmica causal agrupada (`GroupedDynamicCausalConv`)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Cache KV circular SWA-2048 (`[5, B, W=2048, n_kv, hd]`)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Blocos do backbone DFlash2 (Atenção GQA SWA + MLP SwiGLU + Camada)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Seletor de candidatos pareados (`CandidateSelector`)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Modelo completo `ModeloRascunhoDFlash2`
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Verificadores 100% Lossless (`δ = 0`): Greedy, Leviathan e Block Verification
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Carregamento ABI v1 e Runtime HIP Graph (`MotorRascunhoDFlash2HIP`)
# ---------------------------------------------------------------------------


def resolver_caminho_checkpoint_dflash2(
    modelo: str,
    caminho_explicito: str | Path | None = None,
) -> Path:
    """Resolve o diretório de checkpoint DFlash2 alinhando `RadixArk` vs `incoai` com `deploy/download_models.sh`.

    @param modelo Identificador da família arquitetural (`"qwen4"` ou `"flash"` / `"flash_next"`).
    @param caminho_explicito Caminho explícito opcional (prioridade máxima quando fornecido; fail-loud se ausente).
    @return `Path` validado do diretório de checkpoint DFlash2 encontrado.
    @throws ValueError Se `modelo` não corresponder a uma arquitetura suportada (`qwen4` ou `flash`).
    @throws FileNotFoundError Se `caminho_explicito` / variável de ambiente explícita não existir, ou se nenhum dos
            caminhos candidatos existir em disco.
    @llmdoc Para `qwen4`, verifica estritamente na ordem:
            1) `caminho_explicito` (quando informado);
            2) variável de ambiente `MK_QWEN4_DFLASH2_PATH` (quando definida e não vazia);
            3) `<REDLINE_MODELS_DIR>/dflash2/qwen4-35b-a3b-radixark`;
            4) `./models/dflash2/qwen4-35b-a3b-radixark`;
            5) `<REDLINE_MODELS_DIR>/dflash2/qwen4-35b-a3b-incoai`;
            6) `./models/dflash2/qwen4-35b-a3b-incoai`.
            Para `flash`, verifica `caminho_explicito`, `FLASH_DFLASH2_PATH` e os equivalentes `qwen38-flash-next-incoai`
            seguido de `qwen38-flash-next-radixark`.
    """
    chave = str(modelo).strip().lower().replace("_", "-")
    if chave in ("qwen4", "qwen4-35b-a3b", "q4", "qwen4-moe"):
        var_env = "MK_QWEN4_DFLASH2_PATH"
        subpastas = ("qwen4-35b-a3b-radixark", "qwen4-35b-a3b-incoai")
    elif chave in ("flash", "flash-next", "qwen3.8-flash-next", "qwen38-flash-next"):
        var_env = "FLASH_DFLASH2_PATH"
        subpastas = ("qwen38-flash-next-incoai", "qwen38-flash-next-radixark")
    else:
        raise ValueError(
            f"Unknown DFlash2 model: {modelo!r}. Expected 'qwen4' or 'flash'."
        )

    def _eh_ckpt_completo(pasta_cand: Path) -> bool:
        return (
            pasta_cand.is_dir()
            and (pasta_cand / "config.json").is_file()
            and (pasta_cand / "model.safetensors").is_file()
        )

    if caminho_explicito is not None and str(caminho_explicito).strip() != "":
        p_exp = Path(caminho_explicito)
        if not _eh_ckpt_completo(p_exp):
            raise FileNotFoundError(
                f"Explicit DFlash2 checkpoint missing or incomplete (requires config.json and model.safetensors) "
                f"for {modelo!r}: {p_exp}"
            )
        return p_exp

    bruto_env = os.environ.get(var_env, "").strip()
    if bruto_env:
        p_env = Path(bruto_env)
        if not _eh_ckpt_completo(p_env):
            raise FileNotFoundError(
                f"DFlash2 checkpoint set in {var_env} missing or incomplete "
                f"(requires config.json and model.safetensors): {p_env}"
            )
        return p_env

    models_dir_bruto = os.environ.get("REDLINE_MODELS_DIR", "").strip()
    models_dir = Path(models_dir_bruto) if models_dir_bruto else Path("/srv/redline/models")

    candidatos: list[Path] = []
    for sub in subpastas:
        candidatos.append(models_dir / "dflash2" / sub)
        candidatos.append(Path("./models/dflash2") / sub)

    for cand in candidatos:
        if _eh_ckpt_completo(cand):
            return cand

    lista = ", ".join(str(c) for c in candidatos)
    raise FileNotFoundError(
        f"No complete DFlash2 checkpoint (config.json + model.safetensors) found for {modelo!r} "
        f"({var_env} not set; candidates checked in order: {lista})."
    )


def _ptr_void(tensor: Tensor | None) -> ctypes.c_void_p:
    """Retorna ponteiro `ctypes.c_void_p` do `data_ptr()` de `tensor` (ou ponteiro nulo se `None`)."""
    if tensor is None:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(int(tensor.data_ptr()))


def _identidade_tensor_poda2(t: Tensor) -> tuple[int, int, tuple[int, ...], int | None]:
    """Identidade estável de tensor `(id, data_ptr, shape, _version)` contra GC/reuso e mutação in-place.

    @param t Tensor PyTorch de entrada (normal ou criado sob `torch.inference_mode()`).
    @return Tupla `(id(t), data_ptr, shape, versao)`, onde `versao` é `int` para tensores normais e `None`
            para tensores de inferência (`torch.inference_mode()` não rastreia `_version`).
    @llmdoc Tensores criados sob `torch.inference_mode()` levantam `RuntimeError` ao acessar `._version`, e mutações
            in-place dentro de `inference_mode()` não são detectáveis por `_version`. Por isso, este helper devolve
            `versao=None` sem falhar no bind/replay, e o despacho `poda2` exige `versao is not None`.
    """
    try:
        versao: int | None = int(getattr(t, "_version", 0))
    except RuntimeError:
        versao = None
    return (id(t), int(t.data_ptr()), tuple(t.shape), versao)


def _normalizar_stream_ptr(stream_ptr: int | ctypes.c_void_p | None, dispositivo: torch.device) -> ctypes.c_void_p:
    """Resolve `stream_ptr` efetivo na stream CUDA/HIP corrente (ou `0` em CPU)."""
    if stream_ptr is not None:
        if isinstance(stream_ptr, ctypes.c_void_p):
            return stream_ptr
        return ctypes.c_void_p(int(stream_ptr))
    if dispositivo.type == "cuda":
        return ctypes.c_void_p(int(torch.cuda.current_stream(dispositivo).cuda_stream))
    return ctypes.c_void_p(0)


def _valor_stream_ptr(stream_ptr: int | ctypes.c_void_p | None) -> int:
    """Extrai o inteiro sem sinal equivalente a `stream_ptr` (`0` quando `None` ou ponteiro nulo)."""
    if stream_ptr is None:
        return 0
    if isinstance(stream_ptr, ctypes.c_void_p):
        return int(stream_ptr.value or 0)
    return int(stream_ptr)


@contextmanager
def _na_stream_hip(
    stream_ptr: int | ctypes.c_void_p | None,
    *,
    is_cuda: bool | None = None,
) -> Iterator[None]:
    """Ativa `torch.cuda.ExternalStream(stream_ptr)` para ops PyTorch quando difere da stream atual.

    @param stream_ptr Ponteiro de stream HIP (`int`, `ctypes.c_void_p` ou `None`).
    @param is_cuda Opcional; quando `False`, executa no-op imediato sem tocar `torch.cuda`.
                   Quando `None`, consulta `torch.cuda.is_available()`.
    """
    ptr_int = _valor_stream_ptr(stream_ptr)
    if ptr_int == 0:
        yield
        return
    if is_cuda is False:
        yield
        return
    ext_cls = getattr(torch.cuda, "ExternalStream", None)
    stream_ctx = getattr(torch.cuda, "stream", None)
    if ext_cls is None or stream_ctx is None:
        yield
        return
    if is_cuda is None:
        try:
            if not torch.cuda.is_available():
                yield
                return
        except Exception:
            yield
            return
    atual = torch.cuda.current_stream()
    if int(getattr(atual, "cuda_stream", 0)) == ptr_int:
        yield
        return
    with stream_ctx(ext_cls(ptr_int)):
        yield


@dataclass(frozen=True)
class PesosCamadaDFlash2HIP:
    """Pesos BF16 contíguos empacotados de uma camada DFlash2 para mínimo número de GEMMs por camada.

    @llmdoc Funde `q_proj`/`k_proj`/`v_proj` em `w_qkv` (com `w_kv_ctx` como fatia contígua `[n_q*128:]`
            sem duplicar VRAM) e `gate_proj`/`up_proj` em `w_gate_up`, reduzindo de 7 para 5 GEMMs
            principais por camada no bloco de rascunho e 1 GEMM por camada na atualização KV de contexto.
    """

    w_qkv: Tensor
    w_kv_ctx: Tensor
    w_o: Tensor
    w_gate_up: Tensor
    w_down: Tensor
    w_conv_attn_proj: Tensor
    w_conv_mlp_proj: Tensor
    base_attn_pre: Tensor
    base_attn_pos: Tensor
    base_mlp_pre: Tensor
    base_mlp_pos: Tensor
    w_input_norm: Tensor
    w_post_attn_norm: Tensor
    w_q_norm: Tensor
    w_k_norm: Tensor


@dataclass
class BuffersGrafoDFlash2HIP:
    """Buffers estáticos pré-alocados para captura e replay de HIP Graph em um bucket `(B, T)`.

    @llmdoc Todos os tensores são alocados fora de `torch.inference_mode()` com `contiguous()` garantido
            e zero aliasing entre entradas e saídas de kernels HIP.
    """

    B: int
    T: int
    T_max_ctx: int
    # Entradas device fixas
    taps_aceitos_dev: Tensor
    pos_ctx_dev: Tensor
    n_acc_dev: Tensor
    pos_bloco_dev: Tensor
    slot_ids_dev: Tensor
    ids_ancora_dev: Tensor
    temps_dev: Tensor
    uniforms_dev: Tensor
    greedy_mask_dev: Tensor
    # Buffers intermediários estáticos
    ctx_fc: Tensor
    ctx_norm: Tensor
    ctx_kv_proj: Tensor
    ids_entrada: Tensor
    residual: Tensor
    normed: Tensor
    conv_din: Tensor
    conv_pre_out: Tensor
    qkv: Tensor
    q: Tensor
    k_ruido: Tensor
    v_ruido: Tensor
    attn_out: Tensor
    sub_out: Tensor
    mlp_mid: Tensor
    oculto_mascaras: Tensor
    lm_topk_chaves: Tensor
    lm_topk_erro_blks: Tensor
    max_blks_lm: int
    cand_ids: Tensor
    cand_vals: Tensor
    h_proj: Tensor
    erro_topk: Tensor
    # Saídas device fixas
    ids_bloco_out: Tensor
    q_probs_out: Tensor
    # Scratch Split-KV da atenção SWA-2048 MFMA (ABI v5, ~2–4 MiB por bucket)
    attn_split_o: Tensor
    attn_split_ml: Tensor
    attn_max_splits: int
    # Scratch CABECA-PODA (`poda2` INT8 exata Top-16, ABI v6, ~1–2,2 MiB para `n_mask <= 16`)
    lm_poda_tile_sup: Tensor
    lm_poda_blk_ltop16: Tensor
    lm_poda_cand_tiles: Tensor
    lm_poda_cand_cnt: Tensor
    lm_poda_cap_tiles: int

    @property
    def cand_ids_out(self) -> Tensor:
        """View `[B, T - 1, 16]` (int32) dos top-16 candidatos retornados pelo kernel `topk16`."""
        return self.cand_ids.view(self.B, self.T - 1, 16)


@dataclass(frozen=True)
class ResultadoPassoDFlash2HIP:
    """Saída device de um passo completo de rascunho HIP (`executar_passo_rascunho_hip`)."""

    ids_bloco: Tensor
    cand_ids: Tensor
    q_probs: Tensor
    erro_topk: Tensor
    usou_grafo: bool

    @property
    def tokens_rascunho(self) -> Tensor:
        """Fatia `[B, T - 1]` (int32) dos tokens propostos (excluindo a âncora na coluna 0)."""
        return self.ids_bloco[:, 1:]


@dataclass
class BuffersVerificacaoDFlash2HIP:
    """Buffers scratch e saídas estáticas pré-alocados para `mk_dflash2_verificar_bloco_dev` em `(B, T)`.

    @llmdoc Alocado fora de `torch.inference_mode()` com `hist_bf16_scratch` alinhado a 16 B,
            100% capturável em HIP Graph sem alocações dinâmicas nem sincronização de host.
    """

    B: int
    T: int
    K: int
    # Parâmetros de amostragem estáticos na GPU
    top_p_dev: Tensor
    top_k_dev: Tensor
    min_p_dev: Tensor
    uniforms_verif_dev: Tensor
    # Scratch device (zerados/inicializados pelo próprio kernel na GPU)
    hist_bf16_scratch: Tensor
    aux_p_cand_scratch: Tensor
    aux_tok_scratch: Tensor
    aux_p_draft_scratch: Tensor
    # Saídas device fixas
    tokens_aceitos_out: Tensor
    num_aceitos_out: Tensor
    ids_ancora_prox_out: Tensor
    pos_ctx_prox_out: Tensor
    pos_bloco_prox_out: Tensor
    n_acc_prox_out: Tensor
    erro_verif_out: Tensor
    pacote_d2h_dev: Tensor | None = None


@dataclass(frozen=True)
class ResultadoVerificacaoDFlash2HIP:
    """Saída 100% device da verificação especulativa HIP (`verificar_bloco_hip`, zero sync de host)."""

    tokens_aceitos: Tensor
    num_aceitos: Tensor
    ids_ancora_prox: Tensor
    pos_ctx_prox: Tensor | None
    pos_bloco_prox: Tensor | None
    n_acc_prox: Tensor | None
    erro_verif: Tensor


class MotorRascunhoDFlash2HIP:
    """Motor de inferência HIP + HIP Graph 100% capturável para o drafter **DFlash2** na MI300X."""

    def __init__(
        self,
        config: ConfigDFlash2,
        pesos: Mapping[str, Tensor],
        *,
        max_vagas: int = 8,
        max_taps_passo: int | None = None,
        dispositivo: str | torch.device = "cuda:0",
        lib: Any,
        peso_embed_tokens: Tensor | None = None,
        peso_lm_head: Tensor | None = None,
        poda2_pesos: Mapping[str, Any] | None = None,
        fabrica_grafo: Callable[[], Any] | None = None,
    ) -> None:
        self._validar_config_hip(config)
        if max_vagas <= 0:
            raise ValueError(f"max_vagas must be positive, got {max_vagas}.")

        self.config = config
        self.dispositivo = torch.device(dispositivo)
        self.dtype = torch.bfloat16
        self.max_vagas = int(max_vagas)
        self.max_taps_passo = int(config.block_size if max_taps_passo is None else max_taps_passo)
        if self.max_taps_passo <= 0:
            raise ValueError(f"max_taps_passo must be positive, got {self.max_taps_passo}.")

        self.num_camadas = int(config.num_hidden_layers)
        self.H = int(config.hidden_size)
        self.I = int(config.intermediate_size)
        self.V = int(config.vocab_size)
        self.n_q = int(config.num_attention_heads)
        self.n_kv = int(config.num_key_value_heads)
        self.head_dim = int(config.head_dim)
        self.num_grupos_conv = int(config.num_grupos_conv)
        self.dim_ctx = int(config.dim_contexto_alvo)
        self.janela_swa = int(config.sliding_window if config.sliding_window is not None else 2048)
        self.eps = float(config.rms_norm_eps)
        self.rope_theta = float(config.rope_theta)
        self.is_causal_int = 1 if config.is_causal else 0
        self.escala_attn = float(self.head_dim) ** -0.5
        self.escala_emb = float(config.input_embedding_scale)
        self.mask_token_id = int(config.mask_token_id)
        self.selector_rank = int(config.selector_rank)
        self.selector_top_k = int(config.selector_top_k)

        self.lib_hip = lib
        self._fabrica_grafo = fabrica_grafo

        # Guarda crítica (lição F4): toda alocação persistente ocorre fora de `inference_mode()`.
        with torch.inference_mode(False), torch.no_grad():
            self._empacotar_pesos(pesos)
            self.k_cache = torch.zeros(
                (self.num_camadas, self.max_vagas, self.janela_swa, self.n_kv, self.head_dim),
                device=self.dispositivo,
                dtype=self.dtype,
            )
            self.v_cache = torch.zeros(
                (self.num_camadas, self.max_vagas, self.janela_swa, self.n_kv, self.head_dim),
                device=self.dispositivo,
                dtype=self.dtype,
            )
            self._pos_prefill_dev = torch.zeros((1,), device=self.dispositivo, dtype=torch.int32)
            self._n_acc_prefill_dev = torch.zeros((1,), device=self.dispositivo, dtype=torch.int32)
            self._slot_prefill_dev = torch.zeros((1,), device=self.dispositivo, dtype=torch.int32)
            self._arange_slots_dev = torch.arange(self.max_vagas, device=self.dispositivo, dtype=torch.int32)

        self._tamanhos_logicos: list[int] = [0] * self.max_vagas
        self._buffers_grafos: dict[tuple[int, int], BuffersGrafoDFlash2HIP] = {}
        self._buffers_verificacao: dict[tuple[int, int], BuffersVerificacaoDFlash2HIP] = {}
        self._grafos_capturados: dict[tuple[int, int], Any] = {}
        self._ptrs_tabelas_capturadas: dict[
            tuple[int, int],
            tuple[tuple[int, int, tuple[int, ...], int | None], tuple[int, int, tuple[int, ...], int | None]],
        ] = {}
        self._stream_captura: Any | None = None

        self._peso_embed_tokens: Tensor | None = None
        self._peso_embed_tokens_id: tuple[int, int, tuple[int, ...], int | None] | None = None
        self._peso_lm_head: Tensor | None = None
        self._peso_lm_head_id: tuple[int, int, tuple[int, ...], int | None] | None = None
        self._poda2_w_q8: Tensor | None = None
        self._poda2_w_escala: Tensor | None = None
        self._poda2_w_cota: Tensor | None = None
        self._poda2_layout_q8: int | None = None
        self._poda2_lm_head_obj: Tensor | None = None
        self._poda2_lm_head_id: tuple[int, int, tuple[int, ...], int | None] | None = None
        if peso_embed_tokens is not None or peso_lm_head is not None:
            if peso_embed_tokens is None or peso_lm_head is None:
                raise ValueError("Provide peso_embed_tokens and peso_lm_head together (or omit both).")
            self.vincular_tabelas_alvo(peso_embed_tokens, peso_lm_head)
        if poda2_pesos is not None:
            self._vincular_poda2_de_dict(poda2_pesos)

    @staticmethod
    def _validar_config_hip(config: ConfigDFlash2) -> None:
        if config.head_dim != 128:
            raise ValueError(f"ABI v1 DFlash2 HIP requires head_dim=128, got {config.head_dim}.")
        if config.hidden_size % 16 != 0:
            raise ValueError(f"ABI v1 DFlash2 HIP requires hidden_size to be a multiple of 16, got {config.hidden_size}.")
        if config.intermediate_size % 16 != 0:
            raise ValueError(
                f"ABI v1 DFlash2 HIP requires intermediate_size to be a multiple of 16, got {config.intermediate_size}."
            )
        if config.conv_kernel_size != 2 or config.conv_group_size != 16:
            raise ValueError(
                f"ABI v1 DFlash2 HIP requires conv (k=2, g=16), got k={config.conv_kernel_size}, "
                f"g={config.conv_group_size}."
            )
        if config.selector_rank != 256 or config.selector_top_k != 16:
            raise ValueError(
                f"ABI v1 DFlash2 HIP requires selector (rank=256, top_k=16), got rank={config.selector_rank}, "
                f"top_k={config.selector_top_k}."
            )
        if config.attention_bias:
            raise ValueError("ABI v1 DFlash2 HIP does not support attention_bias=True.")
        if config.use_gemma_norm:
            raise ValueError("ABI v1 DFlash2 HIP does not support use_gemma_norm=True.")
        if abs(config.partial_rotary_factor - 1.0) > 1e-6 or not config.rope_is_neox_style:
            raise ValueError("DFlash2 HIP ABI v1 requires full NeoX RoPE (partial_rotary_factor=1.0).")

    def _mover_bf16(self, tensor: Tensor, shape_esperado: tuple[int, ...], nome: str) -> Tensor:
        if tuple(tensor.shape) != shape_esperado:
            raise ValueError(f"Shape mismatch for {nome!r}: expected {shape_esperado}, got {tuple(tensor.shape)}.")
        return tensor.detach().to(device=self.dispositivo, dtype=self.dtype).contiguous()

    def _empacotar_pesos(self, pesos: Mapping[str, Tensor]) -> None:
        esperados = self.config.tensores_esperados()
        faltando = sorted(set(esperados.keys()) - set(pesos.keys()))
        if faltando:
            raise ValueError(f"Weights missing while packing MotorRascunhoDFlash2HIP: {faltando[:10]}.")

        self.w_fc = self._mover_bf16(pesos["fc.weight"], esperados["fc.weight"], "fc.weight")
        self.w_hidden_norm = self._mover_bf16(
            pesos["hidden_norm.weight"], esperados["hidden_norm.weight"], "hidden_norm.weight"
        )
        self.w_norm_final = self._mover_bf16(pesos["norm.weight"], esperados["norm.weight"], "norm.weight")
        self.w_hidden_proj = self._mover_bf16(
            pesos["candidate_selector.hidden_projection.weight"],
            esperados["candidate_selector.hidden_projection.weight"],
            "candidate_selector.hidden_projection.weight",
        )
        self.predecessor_codebook = self._mover_bf16(
            pesos["candidate_selector.predecessor_codebook"],
            esperados["candidate_selector.predecessor_codebook"],
            "candidate_selector.predecessor_codebook",
        )
        self.successor_codebook = self._mover_bf16(
            pesos["candidate_selector.successor_codebook"],
            esperados["candidate_selector.successor_codebook"],
            "candidate_selector.successor_codebook",
        )

        camadas_pack: list[PesosCamadaDFlash2HIP] = []
        n_q_cols = self.n_q * self.head_dim
        for i in range(self.num_camadas):
            p = f"layers.{i}"
            wq = self._mover_bf16(pesos[f"{p}.self_attn.q_proj.weight"], esperados[f"{p}.self_attn.q_proj.weight"], f"{p}.self_attn.q_proj.weight")
            wk = self._mover_bf16(pesos[f"{p}.self_attn.k_proj.weight"], esperados[f"{p}.self_attn.k_proj.weight"], f"{p}.self_attn.k_proj.weight")
            wv = self._mover_bf16(pesos[f"{p}.self_attn.v_proj.weight"], esperados[f"{p}.self_attn.v_proj.weight"], f"{p}.self_attn.v_proj.weight")
            w_qkv = torch.cat((wq, wk, wv), dim=0).contiguous()
            # Fatia contígua `[n_q*128:]` sem duplicar VRAM (row-major 2D contíguo).
            w_kv_ctx = w_qkv[n_q_cols:]
            if not w_kv_ctx.is_contiguous():
                w_kv_ctx = w_kv_ctx.contiguous()

            wg = self._mover_bf16(pesos[f"{p}.mlp.gate_proj.weight"], esperados[f"{p}.mlp.gate_proj.weight"], f"{p}.mlp.gate_proj.weight")
            wu = self._mover_bf16(pesos[f"{p}.mlp.up_proj.weight"], esperados[f"{p}.mlp.up_proj.weight"], f"{p}.mlp.up_proj.weight")
            w_gate_up = torch.cat((wg, wu), dim=0).contiguous()

            base_attn = self._mover_bf16(
                pesos[f"{p}.attention_conv.base_kernel"],
                esperados[f"{p}.attention_conv.base_kernel"],
                f"{p}.attention_conv.base_kernel",
            )
            base_mlp = self._mover_bf16(
                pesos[f"{p}.mlp_conv.base_kernel"],
                esperados[f"{p}.mlp_conv.base_kernel"],
                f"{p}.mlp_conv.base_kernel",
            )

            camadas_pack.append(
                PesosCamadaDFlash2HIP(
                    w_qkv=w_qkv,
                    w_kv_ctx=w_kv_ctx,
                    w_o=self._mover_bf16(pesos[f"{p}.self_attn.o_proj.weight"], esperados[f"{p}.self_attn.o_proj.weight"], f"{p}.self_attn.o_proj.weight"),
                    w_gate_up=w_gate_up,
                    w_down=self._mover_bf16(pesos[f"{p}.mlp.down_proj.weight"], esperados[f"{p}.mlp.down_proj.weight"], f"{p}.mlp.down_proj.weight"),
                    w_conv_attn_proj=self._mover_bf16(
                        pesos[f"{p}.attention_conv.kernel_projection.weight"],
                        esperados[f"{p}.attention_conv.kernel_projection.weight"],
                        f"{p}.attention_conv.kernel_projection.weight",
                    ),
                    w_conv_mlp_proj=self._mover_bf16(
                        pesos[f"{p}.mlp_conv.kernel_projection.weight"],
                        esperados[f"{p}.mlp_conv.kernel_projection.weight"],
                        f"{p}.mlp_conv.kernel_projection.weight",
                    ),
                    base_attn_pre=base_attn[0].contiguous(),
                    base_attn_pos=base_attn[1].contiguous(),
                    base_mlp_pre=base_mlp[0].contiguous(),
                    base_mlp_pos=base_mlp[1].contiguous(),
                    w_input_norm=self._mover_bf16(
                        pesos[f"{p}.input_layernorm.weight"],
                        esperados[f"{p}.input_layernorm.weight"],
                        f"{p}.input_layernorm.weight",
                    ),
                    w_post_attn_norm=self._mover_bf16(
                        pesos[f"{p}.post_attention_layernorm.weight"],
                        esperados[f"{p}.post_attention_layernorm.weight"],
                        f"{p}.post_attention_layernorm.weight",
                    ),
                    w_q_norm=self._mover_bf16(
                        pesos[f"{p}.self_attn.q_norm.weight"],
                        esperados[f"{p}.self_attn.q_norm.weight"],
                        f"{p}.self_attn.q_norm.weight",
                    ),
                    w_k_norm=self._mover_bf16(
                        pesos[f"{p}.self_attn.k_norm.weight"],
                        esperados[f"{p}.self_attn.k_norm.weight"],
                        f"{p}.self_attn.k_norm.weight",
                    ),
                )
            )
        self.camadas: tuple[PesosCamadaDFlash2HIP, ...] = tuple(camadas_pack)

    @classmethod
    def de_checkpoint(
        cls,
        pasta_checkpoint: str | Path,
        *,
        max_vagas: int = 8,
        max_taps_passo: int | None = None,
        dispositivo: str | torch.device = "cuda:0",
        lib: Any,
        peso_embed_tokens: Tensor | None = None,
        peso_lm_head: Tensor | None = None,
        poda2_pesos: Mapping[str, Any] | None = None,
        validar_finitude: bool = False,
        fabrica_grafo: Callable[[], Any] | None = None,
    ) -> MotorRascunhoDFlash2HIP:
        """Carrega o checkpoint DFlash2 via `CarregadorDFlash2` e empacota diretamente na GPU."""
        config, pesos = CarregadorDFlash2.carregar_pesos(
            pasta_checkpoint,
            dispositivo=dispositivo,
            dtype=torch.bfloat16,
            validar_finitude=validar_finitude,
        )
        return cls(
            config,
            pesos,
            max_vagas=max_vagas,
            max_taps_passo=max_taps_passo,
            dispositivo=dispositivo,
            lib=lib,
            peso_embed_tokens=peso_embed_tokens,
            peso_lm_head=peso_lm_head,
            poda2_pesos=poda2_pesos,
            fabrica_grafo=fabrica_grafo,
        )

    def _vincular_poda2_de_dict(
        self,
        poda2_pesos: Mapping[str, Any],
        *,
        peso_lm_head_ref: Tensor | None = None,
    ) -> None:
        """Extrai tensores `w_q8`/`w_escala`/`w_cota` de dicionário (Flash-Next ou Qwen4) e vincula sem cópia.

        @param poda2_pesos Dicionário contendo `(w_q8|q8|lm_head.poda.q8)`, `(w_escala|escala|lm_head.poda.escala)`
               e `(w_cota|cota|lm_head.poda.cota)`, além de `layout_q8` opcional (`0` ou `1`).
        @param peso_lm_head_ref Tensor `lm_head` opcional ao qual esta `poda2` pertence.
        @return None
        @throws ValueError Caso algum tensor obrigatório esteja ausente ou incompatível.
        @llmdoc Aceita diretamente os dicionários produzidos por `MotorStandaloneMI300` e `MotorQwen4MI300`.
        """
        w_q8 = (
            poda2_pesos.get("w_q8")
            if "w_q8" in poda2_pesos
            else poda2_pesos.get("q8", poda2_pesos.get("lm_head.poda.q8"))
        )
        w_escala = (
            poda2_pesos.get("w_escala")
            if "w_escala" in poda2_pesos
            else poda2_pesos.get("escala", poda2_pesos.get("lm_head.poda.escala"))
        )
        w_cota = (
            poda2_pesos.get("w_cota")
            if "w_cota" in poda2_pesos
            else poda2_pesos.get("cota", poda2_pesos.get("lm_head.poda.cota"))
        )
        if w_q8 is None or w_escala is None or w_cota is None:
            raise ValueError(
                "poda2_pesos must contain w_q8/q8, w_escala/escala and w_cota/cota (none missing)."
            )
        layout_raw = poda2_pesos.get("layout_q8")
        layout = int(layout_raw) if layout_raw is not None else None
        self.vincular_poda2_lm_head(
            w_q8,
            w_escala,
            w_cota,
            layout_q8=layout,
            peso_lm_head_ref=peso_lm_head_ref,
        )

    def vincular_poda2_lm_head(
        self,
        w_q8: Tensor,
        w_escala: Tensor,
        w_cota: Tensor,
        *,
        layout_q8: int | None = None,
        peso_lm_head_ref: Tensor | None = None,
    ) -> None:
        """Vincula os tensores residentes da `CABECA-PODA` (`poda2` INT8 exata) com ZERO VRAM extra.

        @param w_q8 Pesos quantizados INT8 da `lm_head`: `uint8 [V*2560]` empacotado (`layout_q8=1`, Flash-Next)
               ou `int8 [V, 2048]` row-major (`layout_q8=0`, Qwen4).
        @param w_escala Escalas FP32 por linha `[V]`.
        @param w_cota Cotas rigorosas FP32 por linha `[V]`.
        @param layout_q8 `0` (row-major `K=2048`) ou `1` (empacotado MFMA `K=2560`); se `None`, inferido pelo dtype/shape.
        @param peso_lm_head_ref Tensor `lm_head` de referência opcional. Se omitido, usa `self._peso_lm_head`
               quando já vinculado; se ambos forem `None`, fica pendente até a 1ª `vincular_tabelas_alvo(...)`.
        @return None
        @throws ValueError Se shapes, dtypes, dispositivo, contiguidade ou layout forem incompatíveis.
        @llmdoc Mantém referência forte + identidade `(id, data_ptr, shape, _version)` da `lm_head` associada,
                impedindo reuso de endereço após GC e detectando mutações in-place (A1/A2/A6).
        """
        if layout_q8 is None:
            if self.H == 2560 and w_q8.dtype == torch.uint8 and w_q8.ndim == 1:
                layout_ef = 1
            elif self.H == 2048 and w_q8.dtype == torch.int8 and w_q8.ndim == 2:
                layout_ef = 0
            else:
                raise ValueError(
                    f"Could not infer layout_q8 for H={self.H}, shape={tuple(w_q8.shape)}, dtype={w_q8.dtype}."
                )
        else:
            layout_ef = int(layout_q8)
            if layout_ef not in (0, 1):
                raise ValueError(f"layout_q8 must be 0 or 1, got {layout_ef}.")

        if layout_ef == 1:
            if self.H != 2560 or (self.V % 16) != 0:
                raise ValueError(
                    f"layout_q8=1 (packed Flash-Next) requires H=2560 and V a multiple of 16; got H={self.H}, V={self.V}."
                )
            if tuple(w_q8.shape) != (self.V * self.H,) or w_q8.dtype != torch.uint8:
                raise ValueError(
                    f"w_q8 (layout_q8=1) must have shape {(self.V * self.H,)} and dtype uint8; "
                    f"got shape={tuple(w_q8.shape)}, dtype={w_q8.dtype}."
                )
        else:
            if self.H != 2048:
                raise ValueError(f"layout_q8=0 (Qwen4 row-major) requires H=2048; got H={self.H}.")
            if tuple(w_q8.shape) != (self.V, self.H) or w_q8.dtype != torch.int8:
                raise ValueError(
                    f"w_q8 (layout_q8=0) must have shape {(self.V, self.H)} and dtype int8; "
                    f"got shape={tuple(w_q8.shape)}, dtype={w_q8.dtype}."
                )

        for nome, t in (("w_escala", w_escala), ("w_cota", w_cota)):
            if tuple(t.shape) != (self.V,) or t.dtype != torch.float32:
                raise ValueError(
                    f"{nome} must have shape {(self.V,)} and dtype float32; got shape={tuple(t.shape)}, dtype={t.dtype}."
                )
        for nome, t in (("w_q8", w_q8), ("w_escala", w_escala), ("w_cota", w_cota)):
            if t.device != self.dispositivo:
                raise ValueError(f"{nome} is on {t.device}, expected {self.dispositivo}.")
            if not t.is_contiguous():
                raise ValueError(f"{nome} must be contiguous in memory for HIP Graph capture.")

        if peso_lm_head_ref is not None:
            if (
                tuple(peso_lm_head_ref.shape) != (self.V, self.H)
                or peso_lm_head_ref.dtype != self.dtype
                or peso_lm_head_ref.device != self.dispositivo
                or not peso_lm_head_ref.is_contiguous()
            ):
                raise ValueError(
                    f"Invalid peso_lm_head_ref: expected shape {(self.V, self.H)}, dtype {self.dtype}, "
                    f"device {self.dispositivo} and contiguous; got shape={tuple(peso_lm_head_ref.shape)}, "
                    f"dtype={peso_lm_head_ref.dtype}, device={peso_lm_head_ref.device}, "
                    f"contiguous={peso_lm_head_ref.is_contiguous()}."
                )
            lm_ref: Tensor | None = peso_lm_head_ref
        elif self._peso_lm_head is not None:
            lm_ref = self._peso_lm_head
        else:
            lm_ref = None
        if lm_ref is not None:
            self._validar_pertencimento_poda2_lm_head(lm_ref, w_q8, w_escala, w_cota, layout_ef)
        lm_id_atual = _identidade_tensor_poda2(lm_ref) if lm_ref is not None else None

        novos_ids = (
            _identidade_tensor_poda2(w_q8),
            _identidade_tensor_poda2(w_escala),
            _identidade_tensor_poda2(w_cota),
            layout_ef,
        )
        atuais_ids = (
            (
                _identidade_tensor_poda2(self._poda2_w_q8),
                _identidade_tensor_poda2(self._poda2_w_escala),
                _identidade_tensor_poda2(self._poda2_w_cota),
                int(self._poda2_layout_q8),
            )
            if self._poda2_w_q8 is not None
            and self._poda2_w_escala is not None
            and self._poda2_w_cota is not None
            and self._poda2_layout_q8 is not None
            else None
        )
        if (
            atuais_ids != novos_ids
            or lm_ref is not self._poda2_lm_head_obj
            or lm_id_atual != self._poda2_lm_head_id
        ):
            self._grafos_capturados.clear()
            self._ptrs_tabelas_capturadas.clear()
        self._poda2_w_q8 = w_q8
        self._poda2_w_escala = w_escala
        self._poda2_w_cota = w_cota
        self._poda2_layout_q8 = layout_ef
        self._poda2_lm_head_obj = lm_ref
        self._poda2_lm_head_id = lm_id_atual

    def vincular_tabelas_alvo(self, peso_embed_tokens: Tensor, peso_lm_head: Tensor) -> None:
        """Vincula e valida `embed_tokens` e `lm_head` compartilhados do modelo alvo (`[V, H]` BF16 contíguos).

        @llmdoc Suporta ambas as ordens (`poda2 -> tabelas` e `tabelas -> poda2`). Se `poda2` já estava
                associada a outro tensor `lm_head` ou a versão in-place `_version` mudou, invalida `poda2`
                e limpa os grafos HIP capturados (A1/A2/A6).
        """
        for nome, t in (("peso_embed_tokens", peso_embed_tokens), ("peso_lm_head", peso_lm_head)):
            if tuple(t.shape) != (self.V, self.H):
                raise ValueError(f"{nome} must have shape {(self.V, self.H)}, got {tuple(t.shape)}.")
            if t.dtype != self.dtype:
                raise ValueError(f"{nome} must be {self.dtype}, got {t.dtype}.")
            if t.device != self.dispositivo:
                raise ValueError(f"{nome} is on {t.device}, expected {self.dispositivo}.")
            if not t.is_contiguous():
                raise ValueError(f"{nome} must be contiguous in memory for HIP Graph capture.")

        novo_emb_id = _identidade_tensor_poda2(peso_embed_tokens)
        novo_lm_id = _identidade_tensor_poda2(peso_lm_head)

        if (
            self._poda2_w_q8 is not None
            or self._poda2_w_escala is not None
            or self._poda2_w_cota is not None
            or self._poda2_layout_q8 is not None
        ):
            if self._poda2_lm_head_obj is None:
                # Ordem `poda2 -> tabelas` na 1ª vinculação: valida pertencimento matemático fail-loud antes de ativar.
                assert (
                    self._poda2_w_q8 is not None
                    and self._poda2_w_escala is not None
                    and self._poda2_w_cota is not None
                    and self._poda2_layout_q8 is not None
                )
                self._validar_pertencimento_poda2_lm_head(
                    peso_lm_head,
                    self._poda2_w_q8,
                    self._poda2_w_escala,
                    self._poda2_w_cota,
                    int(self._poda2_layout_q8),
                )
                self._poda2_lm_head_obj = peso_lm_head
                self._poda2_lm_head_id = novo_lm_id
            else:
                mesmo_lm = (
                    peso_lm_head is self._poda2_lm_head_obj
                    and novo_lm_id == self._poda2_lm_head_id
                )
                if not mesmo_lm:
                    self._poda2_w_q8 = None
                    self._poda2_w_escala = None
                    self._poda2_w_cota = None
                    self._poda2_layout_q8 = None
                    self._poda2_lm_head_obj = None
                    self._poda2_lm_head_id = None
                    self._grafos_capturados.clear()
                    self._ptrs_tabelas_capturadas.clear()

        if self._peso_embed_tokens is not None and self._peso_lm_head is not None:
            emb_mudou = (
                peso_embed_tokens is not self._peso_embed_tokens
                or novo_emb_id != self._peso_embed_tokens_id
            )
            lm_mudou = (
                peso_lm_head is not self._peso_lm_head
                or novo_lm_id != self._peso_lm_head_id
            )
            if emb_mudou or lm_mudou:
                self._grafos_capturados.clear()
                self._ptrs_tabelas_capturadas.clear()
        self._peso_embed_tokens = peso_embed_tokens
        self._peso_embed_tokens_id = novo_emb_id
        self._peso_lm_head = peso_lm_head
        self._peso_lm_head_id = novo_lm_id

    def _validar_pertencimento_poda2_lm_head(
        self,
        peso_lm_head: Tensor,
        w_q8: Tensor,
        w_escala: Tensor,
        w_cota: Tensor,
        layout_q8: int,
    ) -> None:
        """Confere fail-loud que `(w_q8, w_escala, w_cota)` pertencem matematicamente a `peso_lm_head`.

        @param peso_lm_head Matriz `lm_head` `[V, H]` BF16 do modelo alvo.
        @param w_q8 Sombra INT8 (`[V, H]` `int8` em `layout_q8=0`, ou `[V*H]` `uint8` empacotada em `layout_q8=1`).
        @param w_escala Escala FP32 `[V]`.
        @param w_cota Cota superior rigorosa FP32 `[V]`.
        @param layout_q8 `0` (row-major `H=2048`) ou `1` (empacotado MFMA `H=2560`).
        @return None
        @throws ValueError Se escalas/cotas não forem finitas não-negativas ou divergirem de `peso_lm_head`.
        @llmdoc Executado em ambas as ordens de vinculação (`tabelas -> poda2` e `poda2 -> tabelas`), impedindo que
                o draft opere com sombra `CABECA-PODA` gerada a partir de outro `lm_head`.
        """
        if not bool(torch.isfinite(w_escala).all()) or not bool(torch.isfinite(w_cota).all()):
            raise ValueError("CABECA-PODA DFlash2: w_escala or w_cota contains non-finite values.")
        if not bool((w_escala >= 0).all()) or not bool((w_cota >= 0).all()):
            raise ValueError("CABECA-PODA DFlash2: w_escala or w_cota contains negative values.")

        n_am = min(int(self.V), 64)
        passo = max(1, (int(self.V) - 1) // max(1, n_am - 1))
        linhas = sorted({min(int(self.V) - 1, i * passo) for i in range(n_am)} | {0, int(self.V) - 1})
        idx_dev = torch.tensor(linhas, dtype=torch.long, device=self.dispositivo)

        w_sub = peso_lm_head.index_select(0, idx_dev).detach().to(torch.float64)
        if not bool(torch.isfinite(w_sub).all()):
            raise ValueError("CABECA-PODA DFlash2: peso_lm_head contains a non-finite value.")
        s_sub = w_escala.index_select(0, idx_dev).detach().to(torch.float64)
        c_sub = w_cota.index_select(0, idx_dev).detach().to(torch.float64)

        if int(layout_q8) == 0:
            q_sub = w_q8.index_select(0, idx_dev).detach().to(torch.float64)
        else:
            bytes_tile = 16 * int(self.H)
            janelas = int(self.H) // 128
            linhas_q: list[Tensor] = []
            q8_cpu = w_q8.detach().cpu()
            for j_lin in linhas:
                t_id = j_lin // 16
                c_id = j_lin % 16
                bloco = q8_cpu[t_id * bytes_tile : (t_id + 1) * bytes_tile].view(torch.int8)
                bloco = bloco.reshape(janelas, 2, 4, 16, 2, 8)
                linha_q = bloco[:, :, :, c_id, :, :].permute(0, 3, 1, 2, 4).contiguous().reshape(self.H)
                linhas_q.append(linha_q)
            q_sub = torch.stack(linhas_q, dim=0).to(device=self.dispositivo, dtype=torch.float64)

        s_ref = (w_sub.abs().amax(dim=1) / 127.0).to(torch.float32).to(torch.float64)
        if not bool(torch.allclose(s_sub, s_ref, rtol=1e-4, atol=1e-6)):
            raise ValueError("CABECA-PODA DFlash2: w_escala incompatible with the bound peso_lm_head.")
        erro_l2 = (w_sub - s_sub[:, None] * q_sub).norm(dim=1)
        if not bool((erro_l2 <= c_sub * (1.0 + 1e-5) + 1e-12).all()):
            raise ValueError("CABECA-PODA DFlash2: w_cota violates the L2 error bound against the bound peso_lm_head.")

    def bytes_cache_kv(self) -> int:
        """Retorna o total de bytes ocupados pelo pool circular KV SWA-2048 (`k_cache + v_cache`)."""
        return int(self.k_cache.numel() * self.k_cache.element_size() + self.v_cache.numel() * self.v_cache.element_size())

    def reiniciar_vaga(self, slot_id: int, *, zerar_memoria: bool = False) -> None:
        """Reinicia o contador lógico de uma vaga (e zera o cache físico opcionalmente)."""
        self._validar_slot_id(slot_id)
        self._tamanhos_logicos[slot_id] = 0
        if zerar_memoria:
            with torch.inference_mode(False), torch.no_grad():
                self.k_cache[:, slot_id].zero_()
                self.v_cache[:, slot_id].zero_()

    def reiniciar_cache(self, *, zerar_memoria: bool = False) -> None:
        """Reinicia todas as vagas do pool circular KV."""
        self._tamanhos_logicos = [0] * self.max_vagas
        if zerar_memoria:
            with torch.inference_mode(False), torch.no_grad():
                self.k_cache.zero_()
                self.v_cache.zero_()

    def _validar_slot_id(self, slot_id: int) -> None:
        if not (0 <= slot_id < self.max_vagas):
            raise ValueError(f"slot_id ({slot_id}) outside [0, {self.max_vagas}).")

    @staticmethod
    def _checar_rc(nome: str, rc: int) -> None:
        if int(rc) != 0:
            raise RuntimeError(f"HIP kernel {nome} failed with return code {int(rc)}.")

    # -- Extração direta de taps em GPU (ABI v1) ----------------------------

    def extrair_tap_hc_mean(
        self,
        entrada_hc: Tensor,
        taps_cat: Tensor,
        indice_tap: int,
        *,
        hc_ramos: int = 4,
        stream_ptr: int | ctypes.c_void_p | None = None,
    ) -> None:
        """Executa `mk_dflash2_extrair_hc_mean_bf16` gravando a média dos `hc_ramos` na fatia `indice_tap`."""
        if entrada_hc.ndim != 2 or taps_cat.ndim != 2:
            raise ValueError(
                f"entrada_hc and taps_cat must be 2D; got {tuple(entrada_hc.shape)} and {tuple(taps_cat.shape)}."
            )
        n_toks = int(entrada_hc.shape[0])
        if int(entrada_hc.shape[1]) != hc_ramos * self.H:
            raise ValueError(
                f"Width of entrada_hc ({entrada_hc.shape[1]}) differs from hc_ramos*H ({hc_ramos * self.H})."
            )
        stride_saida = int(taps_cat.shape[1])
        col_offset = int(indice_tap) * self.H
        if int(taps_cat.shape[0]) < n_toks or col_offset < 0 or col_offset + self.H > stride_saida:
            raise ValueError(
                f"taps_cat {tuple(taps_cat.shape)} incompatible with N={n_toks}, indice_tap={indice_tap}, H={self.H}."
            )
        if not (entrada_hc.is_contiguous() and taps_cat.is_contiguous()):
            raise ValueError("entrada_hc and taps_cat must be contiguous.")
        rc = self.lib_hip.mk_dflash2_extrair_hc_mean_bf16(
            _ptr_void(entrada_hc),
            _ptr_void(taps_cat),
            int(n_toks),
            int(self.H),
            int(hc_ramos),
            int(col_offset),
            int(stride_saida),
            _normalizar_stream_ptr(stream_ptr, self.dispositivo),
        )
        self._checar_rc("mk_dflash2_extrair_hc_mean_bf16", rc)

    def copiar_tap_mixed_a(
        self,
        entrada_tap: Tensor,
        taps_cat: Tensor,
        indice_tap: int,
        *,
        stream_ptr: int | ctypes.c_void_p | None = None,
    ) -> None:
        """Executa `mk_dflash2_copiar_tap_bf16` gravando `mixed_a [N, H]` na fatia `indice_tap` de `taps_cat`."""
        if entrada_tap.ndim != 2 or taps_cat.ndim != 2:
            raise ValueError(
                f"entrada_tap and taps_cat must be 2D; got {tuple(entrada_tap.shape)} and {tuple(taps_cat.shape)}."
            )
        n_toks = int(entrada_tap.shape[0])
        if int(entrada_tap.shape[1]) != self.H:
            raise ValueError(f"Width of entrada_tap ({entrada_tap.shape[1]}) differs from H ({self.H}).")
        stride_saida = int(taps_cat.shape[1])
        col_offset = int(indice_tap) * self.H
        if int(taps_cat.shape[0]) < n_toks or col_offset < 0 or col_offset + self.H > stride_saida:
            raise ValueError(
                f"taps_cat {tuple(taps_cat.shape)} incompatible with N={n_toks}, indice_tap={indice_tap}, H={self.H}."
            )
        if not (entrada_tap.is_contiguous() and taps_cat.is_contiguous()):
            raise ValueError("entrada_tap and taps_cat must be contiguous.")
        rc = self.lib_hip.mk_dflash2_copiar_tap_bf16(
            _ptr_void(entrada_tap),
            _ptr_void(taps_cat),
            int(n_toks),
            int(self.H),
            int(col_offset),
            int(stride_saida),
            _normalizar_stream_ptr(stream_ptr, self.dispositivo),
        )
        self._checar_rc("mk_dflash2_copiar_tap_bf16", rc)

    # -- Prefill do contexto alvo no cache circular KV SWA-2048 -------------

    def atualizar_contexto_prefill(
        self,
        taps_cat: Tensor,
        slot_id: int,
        pos_inicial: int = 0,
        *,
        stream_ptr: int | ctypes.c_void_p | None = None,
    ) -> int:
        """Projeta os últimos `min(N, W)` tokens de `taps_cat` (`[N, 5*H]`) e grava no cache circular KV da vaga.

        @param taps_cat Tensor `[N, 5*H]` (ou `[1, N, 5*H]`) com os 5 taps concatenados do modelo alvo.
        @param slot_id Índice da vaga no pool circular (`0 <= slot_id < max_vagas`).
        @param pos_inicial Posição lógica absoluta do primeiro token de `taps_cat` (padrão `0`).
        @param stream_ptr Stream HIP opcional (padrão: stream corrente do dispositivo).
        @return Quantidade efetiva `min(N, W)` de tokens gravados no cache circular.
        @llmdoc Executa `fc` -> `mk_dflash2_rmsnorm_bf16` -> 5× (`F.linear(..., w_kv_ctx)` +
                `mk_dflash2_kv_ctx_norm_rope_scatter_dev_bf16`) em `torch.no_grad()` sem `inference_mode()`.
        """
        self._validar_slot_id(slot_id)
        if pos_inicial < 0:
            raise ValueError(f"pos_inicial cannot be negative: {pos_inicial}.")

        if taps_cat.ndim == 3:
            if int(taps_cat.shape[0]) != 1:
                raise ValueError(f"3D taps_cat in prefill requires lote=1, got {tuple(taps_cat.shape)}.")
            taps_2d = taps_cat[0]
        elif taps_cat.ndim == 2:
            taps_2d = taps_cat
        else:
            raise ValueError(f"taps_cat must be 2D [N, D_ctx] or 3D [1, N, D_ctx], got {tuple(taps_cat.shape)}.")

        n_total, dim = int(taps_2d.shape[0]), int(taps_2d.shape[1])
        if dim != self.dim_ctx:
            raise ValueError(f"Width of taps_cat ({dim}) differs from the expected ({self.dim_ctx}).")
        if n_total == 0:
            self._tamanhos_logicos[slot_id] = max(self._tamanhos_logicos[slot_id], int(pos_inicial))
            return 0

        w = self.janela_swa
        if n_total > w:
            descarte = n_total - w
            taps_ef = taps_2d[descarte:]
            pos_ef = int(pos_inicial) + descarte
            n_ef = w
        else:
            taps_ef = taps_2d
            pos_ef = int(pos_inicial)
            n_ef = n_total

        s_ptr = _normalizar_stream_ptr(stream_ptr, self.dispositivo)
        with torch.inference_mode(False), torch.no_grad(), _na_stream_hip(s_ptr):
            taps_gpu = taps_ef.to(device=self.dispositivo, dtype=self.dtype).contiguous()
            ctx_fc = torch.empty((n_ef, self.H), device=self.dispositivo, dtype=self.dtype)
            self._gemm_bf16(taps_gpu, self.w_fc, ctx_fc, s_ptr)
            ctx_norm = torch.empty_like(ctx_fc)
            rc = self.lib_hip.mk_dflash2_rmsnorm_bf16(
                _ptr_void(ctx_fc),
                _ptr_void(self.w_hidden_norm),
                _ptr_void(ctx_norm),
                int(n_ef),
                int(self.H),
                float(self.eps),
                s_ptr,
            )
            self._checar_rc("mk_dflash2_rmsnorm_bf16", rc)

            self._pos_prefill_dev.fill_(pos_ef)
            self._n_acc_prefill_dev.fill_(n_ef)
            self._slot_prefill_dev.fill_(int(slot_id))

            kv_proj_buf = torch.empty((n_ef, 2 * self.n_kv * self.head_dim), device=self.dispositivo, dtype=self.dtype)
            for idx_camada, camada in enumerate(self.camadas):
                self._gemm_bf16(ctx_norm, camada.w_kv_ctx, kv_proj_buf, s_ptr)
                rc = self.lib_hip.mk_dflash2_kv_ctx_norm_rope_scatter_dev_bf16(
                    _ptr_void(kv_proj_buf),
                    _ptr_void(camada.w_k_norm),
                    _ptr_void(self.k_cache[idx_camada]),
                    _ptr_void(self.v_cache[idx_camada]),
                    _ptr_void(self._pos_prefill_dev),
                    _ptr_void(self._n_acc_prefill_dev),
                    _ptr_void(self._slot_prefill_dev),
                    1,
                    int(self.max_vagas),
                    int(n_ef),
                    int(self.janela_swa),
                    int(self.n_kv),
                    int(self.head_dim),
                    float(self.eps),
                    float(self.rope_theta),
                    s_ptr,
                )
                self._checar_rc("mk_dflash2_kv_ctx_norm_rope_scatter_dev_bf16", rc)

        self._tamanhos_logicos[slot_id] = int(pos_inicial) + n_total
        return n_ef

    # -- Buffers estáticos e captura/replay de HIP Graph por `(B, T)` -------

    def _validar_bucket(self, B: int, T: int) -> None:
        if not (1 <= B <= self.max_vagas):
            raise ValueError(f"B ({B}) out of range [1, {self.max_vagas}].")
        if not (2 <= T <= 8):
            raise ValueError(f"T ({T}) outside [2, 8].")
        if B * T > MAX_M_PODA2_DFLASH2_HIP:
            raise ValueError(f"B * T ({B} * {T}) above the {MAX_M_PODA2_DFLASH2_HIP} rows the DFlash2 kernels take.")

    def obter_buffers_grafo(self, B: int, T: int) -> BuffersGrafoDFlash2HIP:
        """Aloca (uma única vez, fora de `inference_mode()`) e devolve os buffers estáticos do bucket `(B, T)`."""
        self._validar_bucket(B, T)
        chave = (int(B), int(T))
        existente = self._buffers_grafos.get(chave)
        if existente is not None:
            return existente

        disp = self.dispositivo
        dt = self.dtype
        t_max = self.max_taps_passo
        n_bt = B * T
        n_ctx = B * t_max
        n_mask = B * (T - 1)
        max_blks_lm = min(MAX_BLKS_LM_HEAD_DFLASH2_HIP, (self.V + 15) // 16)
        n_tiles_lm = (self.V + 15) // 16
        gqa = self.n_q // self.n_kv
        n_m_blks_attn = (gqa * int(T) + 31) // 32
        base_ctas_attn = max(1, n_m_blks_attn * int(B) * self.n_kv)
        n_tiles_attn_max = (self.janela_swa + int(T) + 15) // 16
        attn_max_splits = max(
            1,
            min(
                MAX_SPLITS_ATTN_DFLASH2_HIP,
                n_tiles_attn_max,
                (256 + base_ctas_attn - 1) // base_ctas_attn,
            ),
        )

        with torch.inference_mode(False), torch.no_grad():
            buf = BuffersGrafoDFlash2HIP(
                B=int(B),
                T=int(T),
                T_max_ctx=int(t_max),
                taps_aceitos_dev=torch.zeros((n_ctx, self.dim_ctx), device=disp, dtype=dt),
                pos_ctx_dev=torch.zeros((B,), device=disp, dtype=torch.int32),
                n_acc_dev=torch.zeros((B,), device=disp, dtype=torch.int32),
                pos_bloco_dev=torch.zeros((B,), device=disp, dtype=torch.int32),
                slot_ids_dev=torch.arange(B, device=disp, dtype=torch.int32),
                ids_ancora_dev=torch.zeros((B,), device=disp, dtype=torch.int32),
                temps_dev=torch.zeros((B,), device=disp, dtype=torch.float32),
                uniforms_dev=torch.full((n_mask,), 0.5, device=disp, dtype=torch.float32),
                greedy_mask_dev=torch.ones((B,), device=disp, dtype=torch.int32),
                ctx_fc=torch.empty((n_ctx, self.H), device=disp, dtype=dt),
                ctx_norm=torch.empty((n_ctx, self.H), device=disp, dtype=dt),
                ctx_kv_proj=torch.empty((n_ctx, 2 * self.n_kv * self.head_dim), device=disp, dtype=dt),
                ids_entrada=torch.empty((n_bt,), device=disp, dtype=torch.int32),
                residual=torch.empty((n_bt, self.H), device=disp, dtype=dt),
                normed=(normed_buf := torch.empty((n_bt, self.H), device=disp, dtype=dt)),
                conv_din=torch.empty((n_bt, 4 * self.num_grupos_conv), device=disp, dtype=dt),
                conv_pre_out=torch.empty((n_bt, self.H), device=disp, dtype=dt),
                qkv=torch.empty((n_bt, (self.n_q + 2 * self.n_kv) * self.head_dim), device=disp, dtype=dt),
                q=torch.empty((n_bt, self.n_q, self.head_dim), device=disp, dtype=dt),
                k_ruido=torch.empty((n_bt, self.n_kv, self.head_dim), device=disp, dtype=dt),
                v_ruido=torch.empty((n_bt, self.n_kv, self.head_dim), device=disp, dtype=dt),
                attn_out=torch.empty((n_bt, self.n_q * self.head_dim), device=disp, dtype=dt),
                sub_out=torch.empty((n_bt, self.H), device=disp, dtype=dt),
                mlp_mid=torch.empty((n_bt, self.I), device=disp, dtype=dt),
                oculto_mascaras=(
                    normed_buf[1:]
                    if int(B) == 1
                    else torch.empty((n_mask, self.H), device=disp, dtype=dt)
                ),
                lm_topk_chaves=torch.empty((n_mask, max_blks_lm, self.selector_top_k), device=disp, dtype=torch.int64),
                lm_topk_erro_blks=torch.empty((max_blks_lm,), device=disp, dtype=torch.int32),
                max_blks_lm=int(max_blks_lm),
                cand_ids=torch.empty((n_mask, self.selector_top_k), device=disp, dtype=torch.int32),
                cand_vals=torch.empty((n_mask, self.selector_top_k), device=disp, dtype=torch.float32),
                h_proj=torch.empty((n_mask, self.selector_rank), device=disp, dtype=dt),
                erro_topk=torch.zeros((1,), device=disp, dtype=torch.int32),
                ids_bloco_out=torch.empty((B, T), device=disp, dtype=torch.int32),
                q_probs_out=torch.empty((B, T - 1, self.selector_top_k), device=disp, dtype=torch.float32),
                attn_split_o=torch.empty(
                    (int(B), int(T), self.n_q, attn_max_splits, self.head_dim),
                    device=disp,
                    dtype=torch.float32,
                ),
                attn_split_ml=torch.empty(
                    (int(B), int(T), self.n_q, attn_max_splits, 2),
                    device=disp,
                    dtype=torch.float32,
                ),
                attn_max_splits=int(attn_max_splits),
                lm_poda_tile_sup=torch.empty((n_mask, n_tiles_lm), device=disp, dtype=torch.float32),
                lm_poda_blk_ltop16=torch.empty((n_mask, max_blks_lm, self.selector_top_k), device=disp, dtype=torch.float32),
                lm_poda_cand_tiles=torch.empty((n_mask, n_tiles_lm), device=disp, dtype=torch.int32),
                lm_poda_cand_cnt=torch.empty((n_mask,), device=disp, dtype=torch.int32),
                lm_poda_cap_tiles=int(n_tiles_lm),
            )
        self._buffers_grafos[chave] = buf
        return buf

    def _resolver_tabelas_alvo(
        self,
        peso_embed_tokens: Tensor | None,
        peso_lm_head: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        emb = self._peso_embed_tokens if peso_embed_tokens is None else peso_embed_tokens
        lm = self._peso_lm_head if peso_lm_head is None else peso_lm_head
        if emb is None or lm is None:
            raise ValueError(
                "Target tables (peso_embed_tokens and peso_lm_head) not bound. "
                "Call vincular_tabelas_alvo(...) or pass them in the call."
            )
        if (emb is not self._peso_embed_tokens) or (lm is not self._peso_lm_head):
            for nome, t in (("peso_embed_tokens", emb), ("peso_lm_head", lm)):
                if tuple(t.shape) != (self.V, self.H) or t.dtype != self.dtype or t.device != self.dispositivo or not t.is_contiguous():
                    raise ValueError(
                        f"Invalid {nome}: expected shape {(self.V, self.H)}, dtype {self.dtype}, "
                        f"device {self.dispositivo} and contiguous; got shape={tuple(t.shape)}, "
                        f"dtype={t.dtype}, device={t.device}, contiguous={t.is_contiguous()}."
                    )
        return emb, lm

    def _gemm_bf16(
        self,
        a: Tensor,
        w: Tensor,
        out: Tensor,
        s_ptr: ctypes.c_void_p,
    ) -> None:
        """Despacha `out = a @ w^T` via `mk_dflash2_gemm_skinny_bf16` para `1 <= M <= 32` (rocBLAS para `M > 32`)."""
        m = int(a.shape[0])
        k = int(a.shape[1])
        n = int(w.shape[0])
        if 1 <= m <= MAX_M_SKINNY_DFLASH2_HIP and k >= 16 and (k % 16) == 0:
            rc = self.lib_hip.mk_dflash2_gemm_skinny_bf16(
                _ptr_void(a),
                _ptr_void(w),
                _ptr_void(out),
                m,
                n,
                k,
                s_ptr,
            )
            self._checar_rc("mk_dflash2_gemm_skinny_bf16", rc)
            return
        with _na_stream_hip(s_ptr):
            torch.mm(a, w.t(), out=out)

    def _executar_corpo_passo_hip(
        self,
        B: int,
        T: int,
        buf: BuffersGrafoDFlash2HIP,
        peso_embed_tokens: Tensor,
        peso_lm_head: Tensor,
        *,
        atualizar_ctx: bool = True,
        stream_ptr: int | ctypes.c_void_p | None = None,
    ) -> None:
        """Executa toda a cadeia do passo de rascunho sobre os buffers estáticos `buf` (100% capturável em HIP Graph)."""
        s_ptr = _normalizar_stream_ptr(stream_ptr, self.dispositivo)
        lib = self.lib_hip
        n_bt = B * T
        n_ctx = B * buf.T_max_ctx
        n_mask = B * (T - 1)

        with _na_stream_hip(s_ptr):
            # 1) Atualização incremental de contexto KV dos `n_acc_dev[b]` tokens aceitos do passo anterior.
            if atualizar_ctx:
                self._gemm_bf16(buf.taps_aceitos_dev, self.w_fc, buf.ctx_fc, s_ptr)
                rc = lib.mk_dflash2_rmsnorm_bf16(
                    _ptr_void(buf.ctx_fc),
                    _ptr_void(self.w_hidden_norm),
                    _ptr_void(buf.ctx_norm),
                    int(n_ctx),
                    int(self.H),
                    float(self.eps),
                    s_ptr,
                )
                self._checar_rc("mk_dflash2_rmsnorm_bf16", rc)

                for idx_camada, camada in enumerate(self.camadas):
                    self._gemm_bf16(buf.ctx_norm, camada.w_kv_ctx, buf.ctx_kv_proj, s_ptr)
                    rc = lib.mk_dflash2_kv_ctx_norm_rope_scatter_dev_bf16(
                        _ptr_void(buf.ctx_kv_proj),
                        _ptr_void(camada.w_k_norm),
                        _ptr_void(self.k_cache[idx_camada]),
                        _ptr_void(self.v_cache[idx_camada]),
                        _ptr_void(buf.pos_ctx_dev),
                        _ptr_void(buf.n_acc_dev),
                        _ptr_void(buf.slot_ids_dev),
                        int(B),
                        int(self.max_vagas),
                        int(buf.T_max_ctx),
                        int(self.janela_swa),
                        int(self.n_kv),
                        int(self.head_dim),
                        float(self.eps),
                        float(self.rope_theta),
                        s_ptr,
                    )
                    self._checar_rc("mk_dflash2_kv_ctx_norm_rope_scatter_dev_bf16", rc)

            # 2) Preparo da entrada do bloco `[ancora_dev[b], mask_id, ...] -> buf.residual [B*T, H]` sem H2D.
            rc = lib.mk_dflash2_preparar_entrada_bloco_dev(
                _ptr_void(buf.ids_ancora_dev),
                _ptr_void(peso_embed_tokens),
                _ptr_void(buf.ids_entrada),
                _ptr_void(buf.residual),
                int(B),
                int(T),
                int(self.H),
                int(self.V),
                int(self.mask_token_id),
                float(self.escala_emb),
                s_ptr,
            )
            self._checar_rc("mk_dflash2_preparar_entrada_bloco_dev", rc)

            # 3) Loop das 5 camadas DFlash2 com pós-conv + residual + próximo RMSNorm fundidos.
            rc = lib.mk_dflash2_rmsnorm_bf16(
                _ptr_void(buf.residual),
                _ptr_void(self.camadas[0].w_input_norm),
                _ptr_void(buf.normed),
                int(n_bt),
                int(self.H),
                float(self.eps),
                s_ptr,
            )
            self._checar_rc("mk_dflash2_rmsnorm_bf16", rc)

            for idx_camada, camada in enumerate(self.camadas):
                # 3a) Atenção: conv_pre -> w_qkv (skinny MFMA) -> qkv_norm_rope -> attn_swa -> w_o -> conv_pos+add+norm
                self._gemm_bf16(buf.normed, camada.w_conv_attn_proj, buf.conv_din, s_ptr)
                rc = lib.mk_dflash2_conv_pre_bf16(
                    _ptr_void(buf.normed),
                    _ptr_void(buf.conv_din),
                    _ptr_void(camada.base_attn_pre),
                    _ptr_void(buf.conv_pre_out),
                    int(B),
                    int(T),
                    int(self.H),
                    s_ptr,
                )
                self._checar_rc("mk_dflash2_conv_pre_bf16", rc)

                self._gemm_bf16(buf.conv_pre_out, camada.w_qkv, buf.qkv, s_ptr)
                rc = lib.mk_dflash2_qkv_norm_rope_dev_bf16(
                    _ptr_void(buf.qkv),
                    _ptr_void(camada.w_q_norm),
                    _ptr_void(camada.w_k_norm),
                    _ptr_void(buf.q),
                    _ptr_void(buf.k_ruido),
                    _ptr_void(buf.v_ruido),
                    _ptr_void(buf.pos_bloco_dev),
                    int(B),
                    int(T),
                    int(self.n_q),
                    int(self.n_kv),
                    int(self.head_dim),
                    float(self.eps),
                    float(self.rope_theta),
                    s_ptr,
                )
                self._checar_rc("mk_dflash2_qkv_norm_rope_dev_bf16", rc)

                rc = lib.mk_dflash2_attn_swa_splitkv_dev_bf16(
                    _ptr_void(buf.q),
                    _ptr_void(buf.k_ruido),
                    _ptr_void(buf.v_ruido),
                    _ptr_void(self.k_cache[idx_camada]),
                    _ptr_void(self.v_cache[idx_camada]),
                    _ptr_void(buf.attn_out),
                    _ptr_void(buf.attn_split_o),
                    _ptr_void(buf.attn_split_ml),
                    _ptr_void(buf.pos_bloco_dev),
                    _ptr_void(buf.slot_ids_dev),
                    int(B),
                    int(self.max_vagas),
                    int(T),
                    int(self.janela_swa),
                    int(self.n_q),
                    int(self.n_kv),
                    int(self.head_dim),
                    int(self.is_causal_int),
                    int(buf.attn_max_splits),
                    float(self.escala_attn),
                    s_ptr,
                )
                self._checar_rc("mk_dflash2_attn_swa_splitkv_dev_bf16", rc)

                self._gemm_bf16(buf.attn_out, camada.w_o, buf.sub_out, s_ptr)
                rc = lib.mk_dflash2_conv_pos_add_rmsnorm_bf16(
                    _ptr_void(buf.sub_out),
                    _ptr_void(buf.conv_din),
                    _ptr_void(camada.base_attn_pos),
                    _ptr_void(buf.residual),
                    _ptr_void(camada.w_post_attn_norm),
                    _ptr_void(buf.normed),
                    int(B),
                    int(T),
                    int(self.H),
                    float(self.eps),
                    s_ptr,
                )
                self._checar_rc("mk_dflash2_conv_pos_add_rmsnorm_bf16", rc)

                # 3b) MLP: conv_pre -> gate_up+SwiGLU fundido (0 `buf.gate_up` HBM3) -> w_down -> conv_pos+add+norm
                self._gemm_bf16(buf.normed, camada.w_conv_mlp_proj, buf.conv_din, s_ptr)
                rc = lib.mk_dflash2_conv_pre_bf16(
                    _ptr_void(buf.normed),
                    _ptr_void(buf.conv_din),
                    _ptr_void(camada.base_mlp_pre),
                    _ptr_void(buf.conv_pre_out),
                    int(B),
                    int(T),
                    int(self.H),
                    s_ptr,
                )
                self._checar_rc("mk_dflash2_conv_pre_bf16", rc)

                rc = lib.mk_dflash2_gemm_gate_up_swiglu_bf16(
                    _ptr_void(buf.conv_pre_out),
                    _ptr_void(camada.w_gate_up),
                    _ptr_void(buf.mlp_mid),
                    int(n_bt),
                    int(self.I),
                    int(self.H),
                    s_ptr,
                )
                self._checar_rc("mk_dflash2_gemm_gate_up_swiglu_bf16", rc)

                self._gemm_bf16(buf.mlp_mid, camada.w_down, buf.sub_out, s_ptr)
                prox_norm = (
                    self.camadas[idx_camada + 1].w_input_norm
                    if (idx_camada + 1) < self.num_camadas
                    else self.w_norm_final
                )
                rc = lib.mk_dflash2_conv_pos_add_rmsnorm_bf16(
                    _ptr_void(buf.sub_out),
                    _ptr_void(buf.conv_din),
                    _ptr_void(camada.base_mlp_pos),
                    _ptr_void(buf.residual),
                    _ptr_void(prox_norm),
                    _ptr_void(buf.normed),
                    int(B),
                    int(T),
                    int(self.H),
                    float(self.eps),
                    s_ptr,
                )
                self._checar_rc("mk_dflash2_conv_pos_add_rmsnorm_bf16", rc)

            # 4) `lm_head + topk16` fundido (0 `buf.logits` na HBM3) -> `hidden_proj` -> `seletor_walk`.
            # Em `B == 1`, `buf.oculto_mascaras` já é a view contígua `buf.normed[1:]`: elimina 100% do `copyBuffer` in-graph!
            if B > 1:
                buf.oculto_mascaras.view(B, T - 1, self.H).copy_(buf.normed.view(B, T, self.H)[:, 1:, :])
            oculto_m = buf.oculto_mascaras
            softcap = self.config.final_logit_softcapping
            softcap_f = float(softcap) if (softcap is not None and softcap > 0.0) else 0.0
            out_mult_f = float(self.config.output_multiplier)

            if self._poda2_lm_head_obj is None or _identidade_tensor_poda2(peso_lm_head) != self._poda2_lm_head_id:
                raise RuntimeError("DFlash2 lm_head does not match its poda2 tables; call vincular_poda2_lm_head with this lm_head.")
            rc = lib.mk_dflash2_lm_head_poda2_topk16_bf16(
                _ptr_void(oculto_m),
                _ptr_void(peso_lm_head),
                _ptr_void(self._poda2_w_q8),
                _ptr_void(self._poda2_w_escala),
                _ptr_void(self._poda2_w_cota),
                _ptr_void(buf.lm_poda_tile_sup),
                _ptr_void(buf.lm_poda_blk_ltop16),
                _ptr_void(buf.lm_poda_cand_tiles),
                _ptr_void(buf.lm_poda_cand_cnt),
                _ptr_void(buf.lm_topk_chaves),
                _ptr_void(buf.lm_topk_erro_blks),
                _ptr_void(buf.cand_ids),
                _ptr_void(buf.cand_vals),
                _ptr_void(buf.erro_topk),
                int(n_mask),
                int(self.V),
                int(self.H),
                int(buf.max_blks_lm),
                int(buf.lm_poda_cap_tiles),
                int(self._poda2_layout_q8),
                out_mult_f,
                softcap_f,
                s_ptr,
            )
            self._checar_rc("mk_dflash2_lm_head_poda2_topk16_bf16", rc)

            self._gemm_bf16(oculto_m, self.w_hidden_proj, buf.h_proj, s_ptr)
            rc = lib.mk_dflash2_seletor_walk_dev(
                _ptr_void(buf.ids_ancora_dev),
                _ptr_void(buf.cand_ids),
                _ptr_void(buf.cand_vals),
                _ptr_void(buf.h_proj),
                _ptr_void(self.predecessor_codebook),
                _ptr_void(self.successor_codebook),
                _ptr_void(buf.temps_dev),
                _ptr_void(buf.uniforms_dev),
                _ptr_void(buf.greedy_mask_dev),
                _ptr_void(buf.ids_bloco_out),
                _ptr_void(buf.q_probs_out),
                int(B),
                int(T),
                int(self.V),
                int(self.selector_rank),
                int(self.selector_top_k),
                s_ptr,
            )
            self._checar_rc("mk_dflash2_seletor_walk_dev", rc)

    def capturar_grafo(
        self,
        B: int,
        T: int,
        *,
        peso_embed_tokens: Tensor | None = None,
        peso_lm_head: Tensor | None = None,
        passos_warmup: int = 2,
    ) -> Any:
        """Captura um HIP Graph (`torch.cuda.CUDAGraph`) para o par `(B, T)` sem poluir o cache KV.

        @param B Tamanho de lote (`1 <= B <= max_vagas`).
        @param T Largura do bloco (`2 <= T <= 8`, ex.: `4` ou `8`).
        @param peso_embed_tokens Opcional se já vinculado via `vincular_tabelas_alvo`.
        @param peso_lm_head Opcional se já vinculado via `vincular_tabelas_alvo`.
        @param passos_warmup Quantidade de execuções eager antes da captura (padrão `2`).
        @return Instância do grafo capturado.
        @llmdoc Inicializa `n_acc_dev = 0` e `pos_bloco_dev = 0` durante warmup e captura, garantindo
                zero escrita no cache KV real enquanto todos os kernels e GEMMs entram no HIP Graph.
        """
        self._validar_bucket(B, T)
        if peso_embed_tokens is not None or peso_lm_head is not None:
            if peso_embed_tokens is None or peso_lm_head is None:
                raise ValueError("Informe peso_embed_tokens e peso_lm_head juntos.")
            self.vincular_tabelas_alvo(peso_embed_tokens, peso_lm_head)
        emb, lm = self._resolver_tabelas_alvo(None, None)
        buf = self.obter_buffers_grafo(B, T)

        with torch.inference_mode(False), torch.no_grad():
            # Estado neutro seguro: `n_acc_dev = 0` (0 escrita no KV) e `pos_bloco_dev = 0`.
            buf.n_acc_dev.zero_()
            buf.pos_ctx_dev.zero_()
            buf.pos_bloco_dev.zero_()
            buf.slot_ids_dev.copy_(self._arange_slots_dev[:B])
            buf.ids_ancora_dev.zero_()
            buf.temps_dev.zero_()
            buf.greedy_mask_dev.fill_(1)
            buf.uniforms_dev.fill_(0.5)

            if self._fabrica_grafo is not None:
                def _corpo_passo() -> None:
                    self._executar_corpo_passo_hip(B, T, buf, emb, lm, atualizar_ctx=True)

                for _ in range(max(1, int(passos_warmup))):
                    _corpo_passo()
                grafo = self._fabrica_grafo()
                if hasattr(grafo, "gravar_callable"):
                    grafo.gravar_callable(_corpo_passo)
                else:
                    with grafo.capturar():
                        _corpo_passo()
            else:
                if self.dispositivo.type != "cuda":
                    raise RuntimeError(
                        "torch.cuda.CUDAGraph capture requires a CUDA/ROCm device "
                        "(or an injected fabrica_grafo for CPU simulation)."
                    )
                if self._stream_captura is None:
                    self._stream_captura = torch.cuda.Stream(device=self.dispositivo)
                stream_cap = self._stream_captura
                torch.cuda.synchronize(self.dispositivo)
                with torch.cuda.stream(stream_cap):
                    for _ in range(max(1, int(passos_warmup))):
                        self._executar_corpo_passo_hip(B, T, buf, emb, lm, atualizar_ctx=True)
                stream_cap.synchronize()

                grafo = torch.cuda.CUDAGraph()
                with torch.cuda.graph(grafo, stream=stream_cap):
                    self._executar_corpo_passo_hip(B, T, buf, emb, lm, atualizar_ctx=True)
                stream_cap.synchronize()

        chave = (int(B), int(T))
        self._grafos_capturados[chave] = grafo
        self._ptrs_tabelas_capturadas[chave] = (_identidade_tensor_poda2(emb), _identidade_tensor_poda2(lm))
        return grafo

    def executar_passo_rascunho_hip(
        self,
        B: int,
        T: int | None = None,
        *,
        ids_ancora_dev: Tensor | None = None,
        pos_bloco_dev: Tensor | None = None,
        slot_ids_dev: Tensor | None = None,
        taps_aceitos_dev: Tensor | None = None,
        pos_ctx_dev: Tensor | None = None,
        n_acc_dev: Tensor | None = None,
        temps_dev: Tensor | None = None,
        uniforms_dev: Tensor | None = None,
        greedy_mask_dev: Tensor | None = None,
        peso_embed_tokens: Tensor | None = None,
        peso_lm_head: Tensor | None = None,
        usar_grafo: bool = True,
        copiar_entradas: bool = True,
        atualizar_ctx: bool = True,
    ) -> ResultadoPassoDFlash2HIP:
        """Executa 1 passo completo de rascunho DFlash2 (reproduzindo HIP Graph capturado quando disponível).

        @param B Tamanho do lote (`1 <= B <= max_vagas`).
        @param T Largura do bloco (`2..8`; quando `None`, usa `config.tamanho_bloco_adaptativo(B)`).
        @param ids_ancora_dev Tensor `[B]` int32 com os tokens âncora de cada vaga.
        @param pos_bloco_dev Tensor `[B]` int32 com a posição absoluta de cada âncora (após os `n_acc_dev`).
        @param slot_ids_dev Tensor `[B]` int32 com o índice da vaga no pool KV (padrão `0..B-1`).
        @param taps_aceitos_dev Tensor `[B * T_max, 5*H]` ou `[B, t_in, 5*H]` BF16 dos taps aceitos no passo anterior.
        @param pos_ctx_dev Tensor `[B]` int32 com a posição inicial de gravação dos taps aceitos.
        @param n_acc_dev Tensor `[B]` int32 com a contagem de tokens aceitos (`0` pula a gravação no kernel).
        @param temps_dev Tensor `[B]` float32 de temperatura (`0.0` = greedy).
        @param uniforms_dev Tensor `[B * (T - 1)]` ou `[B, T - 1]` float32 de uniformes `[0, 1)` para amostragem.
        @param greedy_mask_dev Tensor `[B]` int32 (`1` = greedy, `0` = estocástico).
        @param usar_grafo Se `True` e houver grafo capturado para `(B, T)`, dispara `grafo.replay()` (0 sync de host).
        @param copiar_entradas Se `False`, assume que o chamador já gravou diretamente nos buffers estáticos de
                               `obter_buffers_grafo(B, T)` (modo zero-copy puro).
        @param atualizar_ctx Se `True` (padrão), executa a atualização incremental de KV no início do passo.
        @return `ResultadoPassoDFlash2HIP` apontando para os buffers de saída fixos (`ids_bloco`, `cand_ids`, `q_probs`).
        """
        t_ef = self.config.tamanho_bloco_adaptativo(B) if T is None else int(T)
        self._validar_bucket(B, t_ef)
        buf = self.obter_buffers_grafo(B, t_ef)
        chave = (int(B), int(t_ef))

        with torch.inference_mode(False), torch.no_grad():
            if copiar_entradas:
                self._copiar_entradas_para_buffer(
                    buf,
                    ids_ancora_dev=ids_ancora_dev,
                    pos_bloco_dev=pos_bloco_dev,
                    slot_ids_dev=slot_ids_dev,
                    taps_aceitos_dev=taps_aceitos_dev,
                    pos_ctx_dev=pos_ctx_dev,
                    n_acc_dev=n_acc_dev,
                    temps_dev=temps_dev,
                    uniforms_dev=uniforms_dev,
                    greedy_mask_dev=greedy_mask_dev,
                )

            grafo = self._grafos_capturados.get(chave) if (usar_grafo and atualizar_ctx) else None
            if grafo is not None:
                emb_chk, lm_chk = self._resolver_tabelas_alvo(peso_embed_tokens, peso_lm_head)
                ids_cap = self._ptrs_tabelas_capturadas[chave]
                if (_identidade_tensor_poda2(emb_chk), _identidade_tensor_poda2(lm_chk)) != ids_cap:
                    raise RuntimeError(
                        f"Target tables diverge from the captured HIP Graph for {chave}: "
                        "call vincular_tabelas_alvo(...) and recapture the graphs."
                    )
                grafo.replay()
                return ResultadoPassoDFlash2HIP(
                    ids_bloco=buf.ids_bloco_out,
                    cand_ids=buf.cand_ids_out,
                    q_probs=buf.q_probs_out,
                    erro_topk=buf.erro_topk,
                    usou_grafo=True,
                )

            emb, lm = self._resolver_tabelas_alvo(peso_embed_tokens, peso_lm_head)
            self._executar_corpo_passo_hip(B, t_ef, buf, emb, lm, atualizar_ctx=atualizar_ctx)
            return ResultadoPassoDFlash2HIP(
                ids_bloco=buf.ids_bloco_out,
                cand_ids=buf.cand_ids_out,
                q_probs=buf.q_probs_out,
                erro_topk=buf.erro_topk,
                usou_grafo=False,
            )

    def _copiar_entradas_para_buffer(
        self,
        buf: BuffersGrafoDFlash2HIP,
        *,
        ids_ancora_dev: Tensor | None,
        pos_bloco_dev: Tensor | None,
        slot_ids_dev: Tensor | None,
        taps_aceitos_dev: Tensor | None,
        pos_ctx_dev: Tensor | None,
        n_acc_dev: Tensor | None,
        temps_dev: Tensor | None,
        uniforms_dev: Tensor | None,
        greedy_mask_dev: Tensor | None,
    ) -> None:
        if n_acc_dev is not None and pos_ctx_dev is None:
            raise ValueError("pos_ctx_dev is required when n_acc_dev is provided")

        nb = self.dispositivo.type == "cuda"
        B = buf.B
        T = buf.T
        t_max = buf.T_max_ctx

        if ids_ancora_dev is not None:
            buf.ids_ancora_dev.copy_(ids_ancora_dev.reshape(B).to(dtype=torch.int32), non_blocking=nb)
        if pos_bloco_dev is not None:
            buf.pos_bloco_dev.copy_(pos_bloco_dev.reshape(B).to(dtype=torch.int32), non_blocking=nb)
        if slot_ids_dev is not None:
            buf.slot_ids_dev.copy_(slot_ids_dev.reshape(B).to(dtype=torch.int32), non_blocking=nb)
        else:
            buf.slot_ids_dev.copy_(self._arange_slots_dev[:B], non_blocking=nb)

        if taps_aceitos_dev is not None:
            if taps_aceitos_dev.ndim == 2:
                if tuple(taps_aceitos_dev.shape) != (B * t_max, self.dim_ctx):
                    raise ValueError(
                        f"2D taps_aceitos_dev must have shape {(B * t_max, self.dim_ctx)}, "
                        f"got {tuple(taps_aceitos_dev.shape)}."
                    )
                buf.taps_aceitos_dev.copy_(taps_aceitos_dev.to(dtype=self.dtype), non_blocking=nb)
            elif taps_aceitos_dev.ndim == 3:
                b_in, t_in, d_in = tuple(int(x) for x in taps_aceitos_dev.shape)
                if b_in != B or t_in > t_max or d_in != self.dim_ctx:
                    raise ValueError(
                        f"Incompatible 3D taps_aceitos_dev: got {(b_in, t_in, d_in)}, "
                        f"expected ({B}, <= {t_max}, {self.dim_ctx})."
                    )
                if t_in > 0:
                    buf.taps_aceitos_dev.view(B, t_max, self.dim_ctx)[:, :t_in, :].copy_(
                        taps_aceitos_dev.to(dtype=self.dtype), non_blocking=nb
                    )
            else:
                raise ValueError(
                    f"taps_aceitos_dev must be 2D or 3D, got shape {tuple(taps_aceitos_dev.shape)}."
                )

        if pos_ctx_dev is not None:
            buf.pos_ctx_dev.copy_(pos_ctx_dev.reshape(B).to(dtype=torch.int32), non_blocking=nb)
        else:
            buf.pos_ctx_dev.zero_()

        if n_acc_dev is not None:
            buf.n_acc_dev.copy_(n_acc_dev.reshape(B).to(dtype=torch.int32), non_blocking=nb)
        else:
            buf.n_acc_dev.zero_()

        if temps_dev is not None:
            buf.temps_dev.copy_(temps_dev.reshape(B).to(dtype=torch.float32), non_blocking=nb)
            if greedy_mask_dev is None:
                buf.greedy_mask_dev.copy_((buf.temps_dev <= 0.0).to(dtype=torch.int32), non_blocking=nb)
        elif greedy_mask_dev is None:
            buf.temps_dev.zero_()
            buf.greedy_mask_dev.fill_(1)

        if greedy_mask_dev is not None:
            buf.greedy_mask_dev.copy_(greedy_mask_dev.reshape(B).to(dtype=torch.int32), non_blocking=nb)

        if uniforms_dev is not None:
            n_mask = B * (T - 1)
            buf.uniforms_dev.copy_(uniforms_dev.reshape(n_mask).to(dtype=torch.float32), non_blocking=nb)

    # -- Verificação especulativa 100% GPU + HIP Graph (ABI v3, `δ = 0`) ----

    def obter_buffers_verificacao(self, B: int, T: int) -> BuffersVerificacaoDFlash2HIP:
        """Aloca (uma única vez, fora de `inference_mode()`) buffers scratch e saídas de verificação para `(B, T)`."""
        self._validar_bucket(B, T)
        chave = (int(B), int(T))
        existente = self._buffers_verificacao.get(chave)
        if existente is not None:
            return existente

        disp = self.dispositivo
        n_bt = B * T
        k_sel = self.selector_top_k
        with torch.inference_mode(False), torch.no_grad():
            hist = torch.empty((n_bt, 65536), device=disp, dtype=torch.int32)
            if (int(hist.data_ptr()) & 15) != 0:
                # Garante alinhamento estrito de 16 B mesmo em alocadores CPU exóticos.
                raw_hist = torch.empty((n_bt * 65536 + 4,), device=disp, dtype=torch.int32)
                off_i32 = (4 - ((int(raw_hist.data_ptr()) >> 2) & 3)) & 3
                hist = raw_hist[off_i32 : off_i32 + n_bt * 65536].view(n_bt, 65536)
            vbuf = BuffersVerificacaoDFlash2HIP(
                B=int(B),
                T=int(T),
                K=int(k_sel),
                top_p_dev=torch.ones((B,), device=disp, dtype=torch.float32),
                top_k_dev=torch.zeros((B,), device=disp, dtype=torch.int32),
                min_p_dev=torch.zeros((B,), device=disp, dtype=torch.float32),
                uniforms_verif_dev=torch.full((B, 2 * T), 0.5, device=disp, dtype=torch.float32),
                hist_bf16_scratch=hist,
                aux_p_cand_scratch=torch.empty((n_bt, k_sel), device=disp, dtype=torch.float32),
                aux_tok_scratch=torch.full((n_bt, 4), -1, device=disp, dtype=torch.int32),
                aux_p_draft_scratch=torch.empty((n_bt,), device=disp, dtype=torch.float32),
                tokens_aceitos_out=torch.full((B, T), -1, device=disp, dtype=torch.int32),
                num_aceitos_out=torch.zeros((B,), device=disp, dtype=torch.int32),
                ids_ancora_prox_out=torch.full((B,), -1, device=disp, dtype=torch.int32),
                pos_ctx_prox_out=torch.zeros((B,), device=disp, dtype=torch.int32),
                pos_bloco_prox_out=torch.zeros((B,), device=disp, dtype=torch.int32),
                n_acc_prox_out=torch.zeros((B,), device=disp, dtype=torch.int32),
                erro_verif_out=torch.zeros((1,), device=disp, dtype=torch.int32),
                pacote_d2h_dev=torch.zeros((2 * n_bt + int(B) + 2,), device=disp, dtype=torch.int32),
            )
        self._buffers_verificacao[chave] = vbuf
        return vbuf

    def verificar_bloco_hip(
        self,
        logits_alvo_bf16: Tensor,
        *,
        B: int | None = None,
        T: int | None = None,
        ids_bloco_draft: Tensor | None = None,
        cand_ids_draft: Tensor | None = None,
        q_probs_draft: Tensor | None = None,
        temps_dev: Tensor | None = None,
        top_p_dev: Tensor | None = None,
        top_k_dev: Tensor | None = None,
        min_p_dev: Tensor | None = None,
        greedy_mask_dev: Tensor | None = None,
        uniforms_verif_dev: Tensor | None = None,
        pos_bloco_atual_dev: Tensor | None = None,
        tokens_aceitos_out: Tensor | None = None,
        num_aceitos_out: Tensor | None = None,
        ids_ancora_prox_out: Tensor | None = None,
        pos_ctx_prox_out: Tensor | None = None,
        pos_bloco_prox_out: Tensor | None = None,
        n_acc_prox_out: Tensor | None = None,
        erro_verif_out: Tensor | None = None,
        modo_verif: int = 1,
        stream_ptr: int | ctypes.c_void_p | None = None,
    ) -> ResultadoVerificacaoDFlash2HIP:
        """Executa verificação especulativa 100% GPU + HIP Graph via `mk_dflash2_verificar_bloco_dev` (`δ = 0`).

        @param logits_alvo_bf16 Tensor BF16 contíguo `[B * T, V]` ou `[B, T, V]` com logits do modelo alvo.
        @param ids_bloco_draft Tensor int32 `[B, T]` (`[:, 0]` âncora, `[:, 1..T-1]` rascunhos). Padrão: `buf.ids_bloco_out`.
        @param cand_ids_draft Tensor int32 `[B, T - 1, K]` (`K <= 16`). Padrão: `buf.cand_ids_out`.
        @param q_probs_draft Tensor float32 `[B, T - 1, K]`. Padrão: `buf.q_probs_out`.
        @param temps_dev Tensor float32 `[B]` (`<= 0` = greedy). Padrão: `buf.temps_dev`.
        @param top_p_dev,top_k_dev,min_p_dev Parâmetros de núcleo por vaga (`(0,1]`, `>=0`, `>=0`).
        @param greedy_mask_dev Tensor int32 `[B]` (`1` = greedy, `0` = estocástico). Padrão: `buf.greedy_mask_dev`.
        @param uniforms_verif_dev Tensor float32 `[B, 2 * T]` (`[0..T-2]` aceitação, `[T-1..2*T-1]` bônus/resíduo).
        @param pos_bloco_atual_dev Opcional int32 `[B]`; quando fornecido, atualiza `pos_ctx_prox_out`,
                                   `pos_bloco_prox_out` e `n_acc_prox_out` na GPU sem sync de host.
        @param modo_verif `0` = Leviathan `δ = 0`, `1` = Block Verification Sun et al. Alg. 2 `δ = 0`.
        @param stream_ptr Stream HIP opcional (padrão: stream corrente do dispositivo).
        @return `ResultadoVerificacaoDFlash2HIP` apontando para os tensores device de saída (0 sync de host).
        """
        if logits_alvo_bf16.dtype != torch.bfloat16 or not logits_alvo_bf16.is_contiguous():
            raise ValueError(
                f"logits_alvo_bf16 must be contiguous BF16; got dtype={logits_alvo_bf16.dtype}, "
                f"contiguous={logits_alvo_bf16.is_contiguous()}."
            )
        if logits_alvo_bf16.ndim == 3:
            b_inf, t_inf, v_inf = (int(x) for x in logits_alvo_bf16.shape)
            b_ef = b_inf if B is None else int(B)
            t_ef = t_inf if T is None else int(T)
            if b_ef != b_inf or t_ef != t_inf:
                raise ValueError(
                    f"3D logits_alvo_bf16 {tuple(logits_alvo_bf16.shape)} differs from B={b_ef}, T={t_ef}."
                )
        elif logits_alvo_bf16.ndim == 2:
            if B is None:
                if ids_bloco_draft is not None and ids_bloco_draft.ndim == 2:
                    b_ef, t_ef = int(ids_bloco_draft.shape[0]), int(ids_bloco_draft.shape[1])
                else:
                    raise ValueError("Provide B and T (or a 3D logits_alvo_bf16 [B, T, V]).")
            else:
                b_ef = int(B)
                t_ef = self.config.tamanho_bloco_adaptativo(b_ef) if T is None else int(T)
            v_inf = int(logits_alvo_bf16.shape[1])
            if int(logits_alvo_bf16.shape[0]) != b_ef * t_ef:
                raise ValueError(
                    f"2D logits_alvo_bf16 {tuple(logits_alvo_bf16.shape)} incompatible with B*T={b_ef * t_ef}."
                )
        else:
            raise ValueError(
                f"logits_alvo_bf16 must be 2D [B*T, V] or 3D [B, T, V]; got {tuple(logits_alvo_bf16.shape)}."
            )

        self._validar_bucket(b_ef, t_ef)
        if int(v_inf) != int(self.V):
            raise ValueError(
                f"Vocabulary of logits_alvo_bf16 ({v_inf}) differs from self.V ({self.V})."
            )
        if int(modo_verif) not in (0, 1):
            raise ValueError(f"modo_verif must be 0 (Leviathan) or 1 (Block Verification), got {modo_verif}.")

        vbuf = self.obter_buffers_verificacao(b_ef, t_ef)
        gbuf = self._buffers_grafos.get((b_ef, t_ef))

        ids_blk = gbuf.ids_bloco_out if (ids_bloco_draft is None and gbuf is not None) else ids_bloco_draft
        cands = gbuf.cand_ids_out if (cand_ids_draft is None and gbuf is not None) else cand_ids_draft
        q_pr = gbuf.q_probs_out if (q_probs_draft is None and gbuf is not None) else q_probs_draft
        temps = gbuf.temps_dev if (temps_dev is None and gbuf is not None) else temps_dev
        gmask = gbuf.greedy_mask_dev if (greedy_mask_dev is None and gbuf is not None) else greedy_mask_dev
        if ids_blk is None or cands is None or q_pr is None or temps is None or gmask is None:
            raise ValueError(
                "Provide ids_bloco_draft, cand_ids_draft, q_probs_draft, temps_dev and greedy_mask_dev "
                "(or run obter_buffers_grafo(B, T) first)."
            )

        top_p_t = vbuf.top_p_dev if top_p_dev is None else top_p_dev
        top_k_t = vbuf.top_k_dev if top_k_dev is None else top_k_dev
        min_p_t = vbuf.min_p_dev if min_p_dev is None else min_p_dev
        unifs_t = vbuf.uniforms_verif_dev if uniforms_verif_dev is None else uniforms_verif_dev

        k_ef = int(cands.shape[-1])
        if not (1 <= k_ef <= self.selector_top_k):
            raise ValueError(f"K ({k_ef}) out of range [1, {self.selector_top_k}].")

        toks_out = vbuf.tokens_aceitos_out if tokens_aceitos_out is None else tokens_aceitos_out
        nacc_out = vbuf.num_aceitos_out if num_aceitos_out is None else num_aceitos_out
        anc_out = vbuf.ids_ancora_prox_out if ids_ancora_prox_out is None else ids_ancora_prox_out
        err_out = vbuf.erro_verif_out if erro_verif_out is None else erro_verif_out

        if pos_bloco_atual_dev is not None:
            pctx_out = vbuf.pos_ctx_prox_out if pos_ctx_prox_out is None else pos_ctx_prox_out
            pblk_out = vbuf.pos_bloco_prox_out if pos_bloco_prox_out is None else pos_bloco_prox_out
            np_out = vbuf.n_acc_prox_out if n_acc_prox_out is None else n_acc_prox_out
        else:
            if pos_ctx_prox_out is not None or pos_bloco_prox_out is not None or n_acc_prox_out is not None:
                raise ValueError(
                    "pos_ctx_prox_out/pos_bloco_prox_out/n_acc_prox_out exigem pos_bloco_atual_dev."
                )
            pctx_out = None
            pblk_out = None
            np_out = None

        for nome, tensor, dtype_esp, min_elems in (
            ("ids_bloco_draft", ids_blk, torch.int32, b_ef * t_ef),
            ("cand_ids_draft", cands, torch.int32, b_ef * (t_ef - 1) * k_ef),
            ("q_probs_draft", q_pr, torch.float32, b_ef * (t_ef - 1) * k_ef),
            ("temps_dev", temps, torch.float32, b_ef),
            ("top_p_dev", top_p_t, torch.float32, b_ef),
            ("top_k_dev", top_k_t, torch.int32, b_ef),
            ("min_p_dev", min_p_t, torch.float32, b_ef),
            ("greedy_mask_dev", gmask, torch.int32, b_ef),
            ("uniforms_verif_dev", unifs_t, torch.float32, b_ef * 2 * t_ef),
            ("tokens_aceitos_out", toks_out, torch.int32, b_ef * t_ef),
            ("num_aceitos_out", nacc_out, torch.int32, b_ef),
            ("ids_ancora_prox_out", anc_out, torch.int32, b_ef),
            ("erro_verif_out", err_out, torch.int32, 1),
        ):
            if tensor.dtype != dtype_esp:
                raise ValueError(f"{nome} must have dtype {dtype_esp}; got {tensor.dtype}.")
            if not tensor.is_contiguous():
                raise ValueError(f"{nome} must be contiguous in memory for HIP Graph capture.")
            if int(tensor.numel()) < int(min_elems):
                raise ValueError(
                    f"{nome} has insufficient numel={int(tensor.numel())} (expected >= {int(min_elems)}, shape={tuple(tensor.shape)})."
                )
        if cands.shape != q_pr.shape:
            raise ValueError(
                f"cand_ids_draft {tuple(cands.shape)} and q_probs_draft {tuple(q_pr.shape)} must have the same shape."
            )
        if unifs_t.ndim == 2 and (int(unifs_t.shape[0]) < b_ef or int(unifs_t.shape[1]) < 2 * t_ef):
            raise ValueError(
                f"2D uniforms_verif_dev {tuple(unifs_t.shape)} incompatible with [B={b_ef}, 2T={2 * t_ef}]."
            )
        if pos_bloco_atual_dev is not None:
            for nome_p, ten_p in (
                ("pos_bloco_atual_dev", pos_bloco_atual_dev),
                ("pos_ctx_prox_out", pctx_out),
                ("pos_bloco_prox_out", pblk_out),
                ("n_acc_prox_out", np_out),
            ):
                assert ten_p is not None
                if ten_p.dtype != torch.int32 or not ten_p.is_contiguous() or int(ten_p.numel()) < b_ef:
                    raise ValueError(
                        f"{nome_p} must be contiguous int32 with numel >= {b_ef}; got dtype={ten_p.dtype}, "
                        f"contiguous={ten_p.is_contiguous()}, shape={tuple(ten_p.shape)}."
                    )

        s_ptr = _normalizar_stream_ptr(stream_ptr, self.dispositivo)
        rc = self.lib_hip.mk_dflash2_verificar_bloco_dev(
            _ptr_void(logits_alvo_bf16),
            _ptr_void(ids_blk),
            _ptr_void(cands),
            _ptr_void(q_pr),
            _ptr_void(temps),
            _ptr_void(top_p_t),
            _ptr_void(top_k_t),
            _ptr_void(min_p_t),
            _ptr_void(gmask),
            _ptr_void(unifs_t),
            _ptr_void(pos_bloco_atual_dev),
            _ptr_void(vbuf.hist_bf16_scratch),
            _ptr_void(vbuf.aux_p_cand_scratch),
            _ptr_void(vbuf.aux_tok_scratch),
            _ptr_void(vbuf.aux_p_draft_scratch),
            _ptr_void(toks_out),
            _ptr_void(nacc_out),
            _ptr_void(anc_out),
            _ptr_void(pctx_out),
            _ptr_void(pblk_out),
            _ptr_void(np_out),
            _ptr_void(err_out),
            int(b_ef),
            int(t_ef),
            int(v_inf),
            int(k_ef),
            int(modo_verif),
            s_ptr,
        )
        self._checar_rc("mk_dflash2_verificar_bloco_dev", rc)
        return ResultadoVerificacaoDFlash2HIP(
            tokens_aceitos=toks_out,
            num_aceitos=nacc_out,
            ids_ancora_prox=anc_out,
            pos_ctx_prox=pctx_out,
            pos_bloco_prox=pblk_out,
            n_acc_prox=np_out,
            erro_verif=err_out,
        )

    def verificar_greedy_hip(
        self,
        alvos_argmax_dev: Tensor,
        *,
        B: int | None = None,
        T: int | None = None,
        ids_bloco_draft: Tensor | None = None,
        pos_bloco_atual_dev: Tensor | None = None,
        linhas_invalidas_dev: Tensor | None = None,
        tokens_aceitos_out: Tensor | None = None,
        num_aceitos_out: Tensor | None = None,
        ids_ancora_prox_out: Tensor | None = None,
        pos_ctx_prox_out: Tensor | None = None,
        pos_bloco_prox_out: Tensor | None = None,
        n_acc_prox_out: Tensor | None = None,
        erro_verif_out: Tensor | None = None,
        stream_ptr: int | ctypes.c_void_p | None = None,
    ) -> ResultadoVerificacaoDFlash2HIP:
        """Executa verificação greedy 100% GPU via `mk_dflash2_verificar_greedy_dev` (ABI v4, `< 5 µs`).

        @param alvos_argmax_dev Tensor int32 contíguo `[B * T]` ou `[B, T]` com `argmax` exato do target (`poda2`).
        @param B Tamanho do lote (`1..max_vagas`).
        @param T Largura do bloco (`2..8`).
        @param ids_bloco_draft Tensor int32 `[B, T]` proposto pelo DFlash2 (padrão `gbuf.ids_bloco_out`).
        @param pos_bloco_atual_dev Opcional int32 `[B]` para atualizar `(pos_ctx, pos_bloco, n_acc)` na GPU.
        @param linhas_invalidas_dev Int32 `[B * T]` gravado pela cabeça gulosa: 1 na linha cujo vencedor não é finito.
        @return `ResultadoVerificacaoDFlash2HIP` 100% bit-idêntico ao ramo greedy de `verificar_bloco_hip`.
        @llmdoc Elimina leitura de logits BF16 completos (`303 µs`) e Fases 1..3 (`50 µs`) no caminho greedy `T = 0.0`,
                mantendo `verificar_bloco_hip` (logits BF16 completos) obrigatório para qualquer vaga `T > 0`.
        """
        if alvos_argmax_dev.dtype != torch.int32 or not alvos_argmax_dev.is_contiguous():
            raise ValueError(
                f"alvos_argmax_dev must be contiguous int32; got dtype={alvos_argmax_dev.dtype}, "
                f"contiguous={alvos_argmax_dev.is_contiguous()}."
            )
        if alvos_argmax_dev.ndim == 2:
            b_inf, t_inf = int(alvos_argmax_dev.shape[0]), int(alvos_argmax_dev.shape[1])
            b_ef = b_inf if B is None else int(B)
            t_ef = t_inf if T is None else int(T)
            if b_ef != b_inf or t_ef != t_inf:
                raise ValueError(
                    f"2D alvos_argmax_dev {tuple(alvos_argmax_dev.shape)} differs from B={b_ef}, T={t_ef}."
                )
        elif alvos_argmax_dev.ndim == 1:
            if B is None:
                if ids_bloco_draft is not None and ids_bloco_draft.ndim == 2:
                    b_ef, t_ef = int(ids_bloco_draft.shape[0]), int(ids_bloco_draft.shape[1])
                else:
                    raise ValueError("Provide B and T (or a 2D alvos_argmax_dev [B, T]).")
            else:
                b_ef = int(B)
                t_ef = self.config.tamanho_bloco_adaptativo(b_ef) if T is None else int(T)
            if int(alvos_argmax_dev.shape[0]) != b_ef * t_ef:
                raise ValueError(
                    f"1D alvos_argmax_dev {tuple(alvos_argmax_dev.shape)} incompatible with B*T={b_ef * t_ef}."
                )
        else:
            raise ValueError(
                f"alvos_argmax_dev must be 1D [B*T] or 2D [B, T]; got {tuple(alvos_argmax_dev.shape)}."
            )

        self._validar_bucket(b_ef, t_ef)
        vbuf = self.obter_buffers_verificacao(b_ef, t_ef)
        gbuf = self._buffers_grafos.get((b_ef, t_ef))
        ids_blk = gbuf.ids_bloco_out if (ids_bloco_draft is None and gbuf is not None) else ids_bloco_draft
        if ids_blk is None:
            raise ValueError("Provide ids_bloco_draft (or run obter_buffers_grafo(B, T) first).")

        toks_out = vbuf.tokens_aceitos_out if tokens_aceitos_out is None else tokens_aceitos_out
        nacc_out = vbuf.num_aceitos_out if num_aceitos_out is None else num_aceitos_out
        anc_out = vbuf.ids_ancora_prox_out if ids_ancora_prox_out is None else ids_ancora_prox_out
        err_out = vbuf.erro_verif_out if erro_verif_out is None else erro_verif_out

        if pos_bloco_atual_dev is not None:
            pctx_out = vbuf.pos_ctx_prox_out if pos_ctx_prox_out is None else pos_ctx_prox_out
            pblk_out = vbuf.pos_bloco_prox_out if pos_bloco_prox_out is None else pos_bloco_prox_out
            np_out = vbuf.n_acc_prox_out if n_acc_prox_out is None else n_acc_prox_out
        else:
            if pos_ctx_prox_out is not None or pos_bloco_prox_out is not None or n_acc_prox_out is not None:
                raise ValueError("pos_ctx_prox_out/pos_bloco_prox_out/n_acc_prox_out exigem pos_bloco_atual_dev.")
            pctx_out = None
            pblk_out = None
            np_out = None

        for nome, tensor, min_elems in (
            ("ids_bloco_draft", ids_blk, b_ef * t_ef),
            ("tokens_aceitos_out", toks_out, b_ef * t_ef),
            ("num_aceitos_out", nacc_out, b_ef),
            ("ids_ancora_prox_out", anc_out, b_ef),
            ("erro_verif_out", err_out, 1),
        ):
            if tensor.dtype != torch.int32:
                raise ValueError(f"{nome} must have dtype torch.int32; got {tensor.dtype}.")
            if not tensor.is_contiguous():
                raise ValueError(f"{nome} must be contiguous in memory for HIP Graph capture.")
            if int(tensor.numel()) < int(min_elems):
                raise ValueError(
                    f"{nome} has insufficient numel={int(tensor.numel())} (expected >= {int(min_elems)}, shape={tuple(tensor.shape)})."
                )
        if pos_bloco_atual_dev is not None:
            for nome_p, ten_p in (
                ("pos_bloco_atual_dev", pos_bloco_atual_dev),
                ("pos_ctx_prox_out", pctx_out),
                ("pos_bloco_prox_out", pblk_out),
                ("n_acc_prox_out", np_out),
            ):
                assert ten_p is not None
                if ten_p.dtype != torch.int32 or not ten_p.is_contiguous() or int(ten_p.numel()) < b_ef:
                    raise ValueError(
                        f"{nome_p} must be contiguous int32 with numel >= {b_ef}; got dtype={ten_p.dtype}, "
                        f"contiguous={ten_p.is_contiguous()}, shape={tuple(ten_p.shape)}."
                    )

        s_ptr = _normalizar_stream_ptr(stream_ptr, self.dispositivo)
        rc = self.lib_hip.mk_dflash2_verificar_greedy_dev(
            _ptr_void(alvos_argmax_dev),
            *placa_ativa().ponteiros_linhas_invalidas(_ptr_void(linhas_invalidas_dev)),
            _ptr_void(ids_blk),
            _ptr_void(pos_bloco_atual_dev),
            _ptr_void(toks_out),
            _ptr_void(nacc_out),
            _ptr_void(anc_out),
            _ptr_void(pctx_out),
            _ptr_void(pblk_out),
            _ptr_void(np_out),
            _ptr_void(err_out),
            int(b_ef),
            int(t_ef),
            int(self.V),
            s_ptr,
        )
        self._checar_rc("mk_dflash2_verificar_greedy_dev", rc)
        return ResultadoVerificacaoDFlash2HIP(
            tokens_aceitos=toks_out,
            num_aceitos=nacc_out,
            ids_ancora_prox=anc_out,
            pos_ctx_prox=pctx_out,
            pos_bloco_prox=pblk_out,
            n_acc_prox=np_out,
            erro_verif=err_out,
        )

    def empacotar_d2h_hip(
        self,
        tokens_aceitos: Tensor,
        num_aceitos: Tensor,
        erro_verif: Tensor,
        ids_bloco_out: Tensor,
        erro_topk: Tensor,
        pacote_out: Tensor,
        *,
        B: int,
        T: int,
        stream_ptr: int | ctypes.c_void_p | None = None,
    ) -> Tensor:
        """Empacota as 5 saídas D2H em 1 buffer contíguo `pacote_out` via `mk_dflash2_empacotar_d2h_dev`."""
        s_ptr = _normalizar_stream_ptr(stream_ptr, self.dispositivo)
        rc = self.lib_hip.mk_dflash2_empacotar_d2h_dev(
            _ptr_void(tokens_aceitos),
            _ptr_void(num_aceitos),
            _ptr_void(erro_verif),
            _ptr_void(ids_bloco_out),
            _ptr_void(erro_topk),
            _ptr_void(pacote_out),
            int(B),
            int(T),
            s_ptr,
        )
        self._checar_rc("mk_dflash2_empacotar_d2h_dev", rc)
        return pacote_out

