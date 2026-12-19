"""Protótipo modular 100% lossless do rascunho paralelo **DFlash2** para MI300X (`Qwen4-35B-A3B` e `Qwen3.8-Flash-Next`).

Responsabilidades:
- Carregar a configuração `config.json` (`ConfigDFlash2`) e os 81 tensores BF16 de `model.safetensors`
  (`CarregadorDFlash2`) diretamente do disco, sem depender de `transformers`, `vLLM`, `SGLang`, `ATOM` ou `aiter`,
  validando rigorosamente nomes, shapes e dtypes (fail-loud em qualquer divergência ou ausência).
- Implementar os blocos exatos da arquitetura upstream `z-lab/dflash` (DFlash2):
  - Projeção incremental de contexto alvo `hidden_norm(fc(target_hidden))` e gravação no cache KV circular
    SWA-2048 (`CacheKVCircularDFlash2`, layout `[5, B, W=2048, n_kv, hd]`, com wrap circular exato).
  - `ConvolucaoDinamicaCausalAgrupada` (`GroupedDynamicCausalConv`, 2-tap `k=2, g=16`) envolvendo atenção e MLP
    sem nunca cruzar fronteiras de bloco.
  - `AtencaoDFlash2` GQA com `q_norm`/`k_norm`, RoPE NeoX (`rope_theta` configurável: `10_000_000` em Qwen4 e
    `10_000` em Flash-Next), máscara exata de janela deslizante `W=2048` e modo causal (`is_causal=True` em Qwen4,
    suportando truncamento adaptativo `T=4`/`T=8`) ou bidirecional no bloco (`is_causal=False` em Flash-Next).
  - `SeletorCandidatosDFlash2` (`CandidateSelector`, rank `256`, `top_k=16`): projeção `hidden_projection`,
    gather top-16 em `predecessor_codebook`/`successor_codebook`, pontuação `U_t(b) + <A(a) * H(h_t), B(b)>`
    e caminhada sequencial de `T - 1` passos retornando tanto os tokens propostos quanto as distribuições
    esparsas `q_t` top-16 exatas.
  - `ModeloRascunhoDFlash2`: orquestração completa compartilhando `embed_tokens` e `lm_head` do modelo alvo.
- Fornecer verificadores **100% lossless (`δ = 0`)**:
  - `verificar_bloco_greedy_dflash2`: verificação greedy bit-exata;
  - `verificar_bloco_leviathan_dflash2`: amostragem especulativa por rejeição exata (Leviathan et al., 2023)
    com suporte nativo à distribuição esparsa top-16 `q_t` do seletor (e densa opcional) em `temperatura > 0`,
    `top_p` e `top_k`;
  - `verificar_bloco_conjunto_dflash2`: Block Verification conjunto exato (Sun et al., 2024, Algoritmo 2, `δ = 0`)
    com redução `O(K=16)` sobre os candidatos esparsos para maximizar `AL` mantendo a distribuição alvo idêntica.

@package megakernel.runtime
@llmdoc Implementação modular e isolada do drafter DFlash2 em PyTorch puro (CPU e GPU ROCm/HIP), 100% pt-BR,
        zero dependências de frameworks externos e compatível com `Qwen4-35B-A3B-Dflash2` (`RadixArk` e `incoai`)
        e `Qwen3.8-Flash-Next-DFlash2` (`incoai`).
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import json
import math
import mmap
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

try:
    import torch as _torch_real

    if hasattr(_torch_real, "Tensor") and hasattr(_torch_real, "bfloat16"):
        _TEM_TORCH = True
        torch: Any = _torch_real
        from torch import Tensor, nn
        from torch.nn import functional as F
    else:  # pragma: no cover - pacote namespace vazio em estação CPU sem PyTorch
        raise ImportError("Pacote torch incompleto sem Tensor/bfloat16.")
except ImportError:  # pragma: no cover - estação CPU sem PyTorch instalado
    _TEM_TORCH = False

    class _ContextoSemGradStub:
        """Context manager e decorador no-op substituto de `torch.no_grad()` quando PyTorch não está instalado."""

        def __enter__(self) -> None:
            return None

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
            return False

        def __call__(self, fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn

    class _StubTorchAusente:
        """Stub leve que permite importar `dflash2_draft` e usar helpers CPU/NumPy/ctypes sem PyTorch instalado."""

        bfloat16 = "bfloat16"
        float16 = "float16"
        float32 = "float32"
        float64 = "float64"
        int64 = "int64"
        long = "int64"
        int32 = "int32"
        int16 = "int16"
        int8 = "int8"
        uint8 = "uint8"
        bool = "bool"

        @staticmethod
        def no_grad() -> _ContextoSemGradStub:
            return _ContextoSemGradStub()

        def __getattr__(self, nome: str) -> Any:
            raise RuntimeError(
                f"Operação 'torch.{nome}' indisponível: PyTorch não está instalado neste ambiente CPU. "
                "Use os helpers CPU/NumPy/ctypes ou execute em estação ROCm/MI300X com PyTorch."
            )

    class _StubNN:
        """Stub de `torch.nn` para permitir definição das classes `nn.Module` sem PyTorch instalado."""

        class Module:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                raise RuntimeError(
                    "Instanciação de módulo PyTorch requer 'torch' instalado no ambiente."
                )

    torch = _StubTorchAusente()
    Tensor = Any  # type: ignore[misc,assignment]
    nn = _StubNN()  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

if _TEM_TORCH:
    try:
        from safetensors.torch import load_file as _carregar_safetensors_lib
    except ImportError:  # pragma: no cover - fallback puro em stdlib + PyTorch
        _carregar_safetensors_lib = None
else:
    _carregar_safetensors_lib = None


CAMINHOS_CHECKPOINTS_DFLASH2_MI300: dict[str, Path] = {
    "qwen4_radixark": Path("./models/dflash2/qwen4-35b-a3b-radixark"),
    "qwen4_incoai": Path("./models/dflash2/qwen4-35b-a3b-incoai"),
    "flash_next_incoai": Path("./models/dflash2/qwen38-flash-next-incoai"),
}

ABI_VERSAO_DFLASH2_HIP: int = 6
MAX_M_SKINNY_DFLASH2_HIP: int = 32
MAX_M_LM_HEAD_DFLASH2_HIP: int = 64
MAX_M_PODA2_DFLASH2_HIP: int = 16
MAX_BLKS_LM_HEAD_DFLASH2_HIP: int = 304
MAX_SPLITS_ATTN_DFLASH2_HIP: int = 32
CAMINHO_SO_DFLASH2_PADRAO: Path = Path(
    os.environ.get("REDLINE_BUILD_DIR", "./build/gfx942")
) / "dflash2_draft.so"
MODOS_TAP_DFLASH2_VALIDOS: tuple[str, ...] = ("mixed_a", "hc_mean", "hc_stream0", "hc_sum")
VERIFICADORES_DFLASH2_VALIDOS: tuple[str, ...] = ("bloco", "leviathan")
SIMBOLOS_ABI_DFLASH2_HIP_V1: tuple[str, ...] = (
    "mk_dflash2_abi_versao",
    "mk_dflash2_extrair_hc_mean_bf16",
    "mk_dflash2_copiar_tap_bf16",
    "mk_dflash2_rmsnorm_bf16",
    "mk_dflash2_conv_pre_bf16",
    "mk_dflash2_conv_pos_add_rmsnorm_bf16",
    "mk_dflash2_kv_ctx_norm_rope_scatter_dev_bf16",
    "mk_dflash2_qkv_norm_rope_dev_bf16",
    "mk_dflash2_attn_swa_dev_bf16",
    "mk_dflash2_swiglu_bf16",
    "mk_dflash2_topk16_bf16",
    "mk_dflash2_seletor_walk_dev",
    "mk_dflash2_preparar_entrada_bloco_dev",
)
SIMBOLOS_ABI_DFLASH2_HIP_V2: tuple[str, ...] = SIMBOLOS_ABI_DFLASH2_HIP_V1 + (
    "mk_dflash2_gemm_skinny_bf16",
    "mk_dflash2_gemm_gate_up_swiglu_bf16",
    "mk_dflash2_lm_head_topk16_bf16",
)
SIMBOLOS_ABI_DFLASH2_HIP_V3: tuple[str, ...] = SIMBOLOS_ABI_DFLASH2_HIP_V2 + (
    "mk_dflash2_verificar_bloco_dev",
)
SIMBOLOS_ABI_DFLASH2_HIP_V4: tuple[str, ...] = SIMBOLOS_ABI_DFLASH2_HIP_V3 + (
    "mk_dflash2_verificar_greedy_dev",
    "mk_dflash2_empacotar_d2h_dev",
)
SIMBOLOS_ABI_DFLASH2_HIP_V5: tuple[str, ...] = SIMBOLOS_ABI_DFLASH2_HIP_V4 + (
    "mk_dflash2_attn_swa_splitkv_dev_bf16",
)
SIMBOLOS_ABI_DFLASH2_HIP_V6: tuple[str, ...] = SIMBOLOS_ABI_DFLASH2_HIP_V5 + (
    "mk_dflash2_lm_head_poda2_topk16_bf16",
)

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

    @llmdoc Unifica o formato de `config.json` de `Qwen4-35B-A3B-Dflash2` (`RadixArk`/`incoai`,
            `H=2048, I=6144, 16Q/2KV, hd=128, is_causal=True, rope_theta=10_000_000, taps=(19,23,27,31,35)`)
            e `Qwen3.8-Flash-Next-DFlash2` (`incoai`, `H=2560, I=7680, 32Q/8KV, hd=128, is_causal=False,
            rope_theta=10_000, taps=(5,15,25,35,45)`). Valida todas as invariantes no `__post_init__`.
            Offsets de captura confirmados em silício MI300X:
            - Qwen4 (`eh_qwen4=True`, `modo_tap_padrao="mixed_a"`): captura `mixed_a` (saída de
              `attn_hyper_connection.mix`, já `[N, H]`) com offset `+1` em `camadas_captura_efetivas(True)`
              -> `(20, 24, 28, 32, 36)` (equivalente à saída pós-MLP das camadas `19, 23, 27, 31, 35`;
              validado em silício com `AL=3.114` / `codigo=3.859` / `raciocinio=4.021` vs `1.766` em
              `[19..35]` e `2.15` em `hc_mean`).
            - Flash-Next (`eh_qwen4=False`, `modo_tap_padrao="hc_mean"`): captura pós-camada com média
              FP32 dos 4 ramos HC (`offset=0`) em `camadas_captura_efetivas(False)` -> `(5, 15, 25, 35, 45)`
              (validado em silício com `AL=2.991` / `codigo=4.356`).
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
                f"Dimensões ocultas inválidas: hidden_size={self.hidden_size}, "
                f"intermediate_size={self.intermediate_size}."
            )
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size deve ser positivo, recebido {self.vocab_size}.")
        if self.num_hidden_layers <= 0:
            raise ValueError(f"num_hidden_layers deve ser positivo, recebido {self.num_hidden_layers}.")
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError(
                f"Cabeças inválidas: Q={self.num_attention_heads}, KV={self.num_key_value_heads}."
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) deve ser múltiplo de "
                f"num_key_value_heads ({self.num_key_value_heads})."
            )
        if self.head_dim <= 0 or self.head_dim % 2 != 0:
            raise ValueError(f"head_dim deve ser par positivo, recebido {self.head_dim}.")
        if not (0.0 < self.partial_rotary_factor <= 1.0):
            raise ValueError(
                f"partial_rotary_factor deve estar em (0, 1], recebido {self.partial_rotary_factor}."
            )
        dim_rot = int(round(self.head_dim * self.partial_rotary_factor))
        if dim_rot <= 0 or dim_rot % 2 != 0:
            raise ValueError(f"Dimensão rotacional inválida: {dim_rot}.")
        if self.rope_theta <= 0.0:
            raise ValueError(f"rope_theta deve ser positivo, recebido {self.rope_theta}.")
        if self.rms_norm_eps <= 0.0:
            raise ValueError(f"rms_norm_eps deve ser positivo, recebido {self.rms_norm_eps}.")
        if self.sliding_window is not None and self.sliding_window <= 0:
            raise ValueError(f"sliding_window deve ser positivo ou None, recebido {self.sliding_window}.")
        if self.block_size < 2:
            raise ValueError(f"block_size deve ser >= 2, recebido {self.block_size}.")
        if len(self.target_layer_ids) == 0:
            raise ValueError("target_layer_ids não pode ser vazio.")
        if any(idx < 0 for idx in self.target_layer_ids):
            raise ValueError(f"target_layer_ids contém índice negativo: {self.target_layer_ids}.")
        if not (0 <= self.mask_token_id < self.vocab_size):
            raise ValueError(
                f"mask_token_id ({self.mask_token_id}) fora do vocabulário [0, {self.vocab_size})."
            )
        if self.conv_kernel_size <= 0:
            raise ValueError(f"conv_kernel_size deve ser positivo, recebido {self.conv_kernel_size}.")
        if self.conv_group_size <= 0 or self.hidden_size % self.conv_group_size != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) deve ser divisível por "
                f"conv_group_size ({self.conv_group_size})."
            )
        if self.selector_rank <= 0 or self.selector_top_k <= 0 or self.selector_top_k > self.vocab_size:
            raise ValueError(
                f"Parâmetros inválidos no seletor: rank={self.selector_rank}, "
                f"top_k={self.selector_top_k}, vocab_size={self.vocab_size}."
            )
        if self.final_logit_softcapping is not None and self.final_logit_softcapping <= 0.0:
            raise ValueError(
                f"final_logit_softcapping deve ser positivo ou None, recebido {self.final_logit_softcapping}."
            )
        if self.layer_types and len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"len(layer_types)={len(self.layer_types)} diverge de num_hidden_layers={self.num_hidden_layers}."
            )

    @property
    def num_grupos_conv(self) -> int:
        """Número de grupos de canais na convolução dinâmica agrupada (`H // g`)."""
        return self.hidden_size // self.conv_group_size

    @property
    def num_grupos_gqa(self) -> int:
        """Razão de cabeças Q por cabeça KV (`num_attention_heads // num_key_value_heads`)."""
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def dim_contexto_alvo(self) -> int:
        """Largura de entrada da projeção `fc` (`len(target_layer_ids) * hidden_size`)."""
        return len(self.target_layer_ids) * self.hidden_size

    @property
    def dtype_torch(self) -> torch.dtype:
        """Converte `dtype_nome` para `torch.dtype` (padrão `torch.bfloat16`)."""
        chave = self.dtype_nome.lower()
        if chave not in _MAPA_DTYPE_CONFIG:
            raise ValueError(f"dtype não suportado no config.json: {self.dtype_nome!r}.")
        return _MAPA_DTYPE_CONFIG[chave]

    @property
    def modo_tap_padrao(self) -> str:
        """Modo de captura padrão confirmado em silício para esta arquitetura (`mixed_a` em Qwen4, `hc_mean` em Flash-Next).

        @llmdoc Em Qwen4 (`is_causal=True`), `mixed_a` nas camadas `target_layer_ids + 1` (`[20,24,28,32,36]`)
                alcança `AL=3.114` / `codigo=3.859` / `raciocinio=4.021`. Em Flash-Next (`is_causal=False`),
                `hc_mean` em `[5,15,25,35,45]` alcança `AL=2.991` / `codigo=4.356`.
        """
        return "mixed_a" if self.is_causal else "hc_mean"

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
                f"modo_tap inválido: {modo!r}. Use um de {MODOS_TAP_DFLASH2_VALIDOS}."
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
            raise ValueError(f"tamanho_lote deve ser positivo, recebido {tamanho_lote}.")
        if self.is_causal and tamanho_lote >= 3:
            return min(4, self.block_size)
        return min(8, self.block_size)

    def janela_camada(self, indice_camada: int) -> int | None:
        """Retorna a janela deslizante efetiva para a camada `indice_camada`."""
        if not self.use_sliding_window or self.sliding_window is None:
            return None
        if self.layer_types and self.layer_types[indice_camada] != "sliding_attention":
            return None
        return self.sliding_window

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
            raise ValueError("Campo 'dflash_config' em config.json deve ser um objeto JSON.")

        def _obter(chave: str, padrao: Any = None, obrigatorio: bool = False) -> Any:
            if chave in dflash and dflash[chave] is not None:
                return dflash[chave]
            if chave in dados and dados[chave] is not None:
                return dados[chave]
            if obrigatorio:
                raise ValueError(f"Campo obrigatório ausente em config.json: {chave!r}.")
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
                    "config.json precisa informar 'target_layer_ids' ou 'num_target_layers'."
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
            raise FileNotFoundError(f"Arquivo config.json não encontrado: {arq_cfg}")
        with arq_cfg.open("r", encoding="utf-8") as arq:
            dados = json.load(arq)
        if not isinstance(dados, Mapping):
            raise ValueError(f"config.json inválido (esperado objeto JSON): {arq_cfg}")
        return cls.de_dicionario(dados)


def _ler_cabecalho_safetensors(caminho_safetensors: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any], int]:
    """Lê o cabeçalho JSON de um arquivo `.safetensors` em O(1) sem carregar os dados binários."""
    if not caminho_safetensors.is_file():
        raise FileNotFoundError(f"Arquivo safetensors não encontrado: {caminho_safetensors}")
    with caminho_safetensors.open("rb") as arq:
        prefixo = arq.read(8)
        if len(prefixo) != 8:
            raise ValueError(f"Arquivo safetensors truncado (cabeçalho < 8 bytes): {caminho_safetensors}")
        tam_cabecalho = struct.unpack("<Q", prefixo)[0]
        bruto = arq.read(tam_cabecalho)
        if len(bruto) != tam_cabecalho:
            raise ValueError(f"Cabeçalho JSON truncado em {caminho_safetensors}")
    cabecalho = json.loads(bruto.decode("utf-8"))
    if not isinstance(cabecalho, dict):
        raise ValueError(f"Cabeçalho safetensors malformado em {caminho_safetensors}")
    metadados = cabecalho.pop("__metadata__", {})
    return cabecalho, metadados, 8 + tam_cabecalho


def _carregar_safetensors_puro(caminho_safetensors: Path) -> dict[str, Tensor]:
    """Carrega tensores de um `.safetensors` usando apenas `mmap` + `torch.frombuffer` (zero dependência extra)."""
    cabecalho, _, inicio_dados = _ler_cabecalho_safetensors(caminho_safetensors)
    tensores: dict[str, Tensor] = {}
    with caminho_safetensors.open("rb") as arq:
        tam_arq = caminho_safetensors.stat().st_size
        with mmap.mmap(arq.fileno(), 0, access=mmap.ACCESS_READ) as mapa:
            for nome, info in cabecalho.items():
                dtype_str = str(info["dtype"])
                if dtype_str not in _MAPA_DTYPE_SAFETENSORS:
                    raise ValueError(f"dtype safetensors não suportado para {nome!r}: {dtype_str!r}.")
                dtype_t, tam_elem = _MAPA_DTYPE_SAFETENSORS[dtype_str]
                shape = tuple(int(d) for d in info["shape"])
                ini, fim = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                abs_ini = inicio_dados + ini
                abs_fim = inicio_dados + fim
                if abs_ini < inicio_dados or abs_fim > tam_arq or abs_fim < abs_ini:
                    raise ValueError(
                        f"Offsets fora dos limites para {nome!r}: [{ini}, {fim}) em arquivo de {tam_arq} bytes."
                    )
                esperado_bytes = math.prod(shape) * tam_elem if shape else tam_elem
                if (fim - ini) != esperado_bytes:
                    raise ValueError(
                        f"Tamanho em bytes incompatível para {nome!r}: "
                        f"esperado {esperado_bytes}, arquivo traz {fim - ini}."
                    )
                if esperado_bytes == 0:
                    tensores[nome] = torch.empty(shape, dtype=dtype_t)
                else:
                    visao = memoryview(mapa)[abs_ini:abs_fim]
                    tensores[nome] = torch.frombuffer(bytearray(visao), dtype=dtype_t).reshape(shape).clone()
    return tensores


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
                raise ValueError(f"Chave duplicada após normalização em {arq_pesos}: {chave!r}.")
            shape = tuple(int(d) for d in info["shape"])
            normalizados[chave] = (shape, str(info["dtype"]))

        faltando = sorted(set(esperados.keys()) - set(normalizados.keys()))
        extras = sorted(set(normalizados.keys()) - set(esperados.keys()))
        if faltando or extras:
            raise ValueError(
                f"Divergência de tensores em {arq_pesos}: "
                f"faltando={faltando[:10]} (total {len(faltando)}), "
                f"extras={extras[:10]} (total {len(extras)})."
            )

        total_params = 0
        dtypes_vistos: set[str] = set()
        for chave, shape_esp in esperados.items():
            shape_real, dtype_real = normalizados[chave]
            if shape_real != shape_esp:
                raise ValueError(
                    f"Shape divergente para {chave!r} em {arq_pesos}: "
                    f"esperado {shape_esp}, encontrado {shape_real}."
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
        if _carregar_safetensors_lib is not None:
            brutos = _carregar_safetensors_lib(str(arq_pesos), device=str(disp_alvo))
        else:
            brutos = _carregar_safetensors_puro(arq_pesos)
            if disp_alvo.type != "cpu":
                brutos = {k: v.to(device=disp_alvo) for k, v in brutos.items()}

        esperados = config.tensores_esperados()
        pesos: dict[str, Tensor] = {}
        for chave_bruta, tensor in brutos.items():
            chave = cls._normalizar_chave(chave_bruta)
            if chave not in esperados:
                raise ValueError(f"Tensor inesperado em {arq_pesos}: {chave_bruta!r}.")
            shape_esp = esperados[chave]
            if tuple(tensor.shape) != shape_esp:
                raise ValueError(
                    f"Shape divergente ao carregar {chave!r}: esperado {shape_esp}, obtido {tuple(tensor.shape)}."
                )
            if dtype is not None and tensor.dtype != dtype:
                tensor = tensor.to(dtype=dtype)
            if validar_finitude and not bool(torch.isfinite(tensor).all().item()):
                raise ValueError(f"Tensor não finito (NaN/Inf) detectado em {chave!r} ({arq_pesos}).")
            pesos[chave] = tensor.contiguous()

        faltando = sorted(set(esperados.keys()) - set(pesos.keys()))
        if faltando:
            raise ValueError(f"Tensores ausentes após carga de {arq_pesos}: {faltando[:10]}.")
        return config, pesos

    @classmethod
    def carregar_modelo(
        cls,
        pasta_checkpoint: str | Path,
        *,
        dispositivo: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        validar_finitude: bool = False,
    ) -> ModeloRascunhoDFlash2:
        """Carrega checkpoint completo e devolve `ModeloRascunhoDFlash2` em modo `eval()`."""
        config, pesos = cls.carregar_pesos(
            pasta_checkpoint,
            dispositivo=dispositivo,
            dtype=dtype,
            validar_finitude=validar_finitude,
        )
        dtype_efetivo = dtype if dtype is not None else config.dtype_torch
        modelo = ModeloRascunhoDFlash2(config, dispositivo=dispositivo, dtype=dtype_efetivo)
        modelo.carregar_pesos_validados(pesos)
        modelo.eval()
        return modelo


# ---------------------------------------------------------------------------
# Primitivas matemáticas puras (RMSNorm, RoPE, extração de taps e amostragem)
# ---------------------------------------------------------------------------


def rmsnorm_dflash2(
    x: Tensor,
    peso: Tensor,
    eps: float,
    *,
    usar_gemma_norm: bool = False,
) -> Tensor:
    """Aplica `Qwen3RMSNorm` (ou Gemma `1 + peso`) com acumulação em FP32 e retorno no dtype de entrada."""
    dtype_orig = x.dtype
    x_f32 = x.to(torch.float32)
    variancia = x_f32.pow(2).mean(dim=-1, keepdim=True)
    normalizado = (x_f32 * torch.rsqrt(variancia + eps)).to(dtype_orig)
    escala = (1.0 + peso.to(dtype_orig)) if usar_gemma_norm else peso.to(dtype_orig)
    return normalizado * escala


def rotacionar_metade(x: Tensor) -> Tensor:
    """Rotação NeoX (`rotate_half`): concatena `(-x_segunda_metade, x_primeira_metade)`."""
    meio = x.shape[-1] // 2
    return torch.cat((-x[..., meio:], x[..., :meio]), dim=-1)


def calcular_cos_sin_rope(
    posicoes: Tensor,
    head_dim: int,
    rope_theta: float,
    dtype: torch.dtype,
    *,
    partial_rotary_factor: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Calcula `(cos, sin)` NeoX idêntico ao `Qwen3RotaryEmbedding` em FP32 convertido para `dtype`.

    @param posicoes Tensor inteiro `[B, L]` ou `[L]` de posições absolutas.
    @return Par `(cos, sin)` no formato `[B, L, dim_rot]` (ou `[1, L, dim_rot]` se `posicoes` for 1D).
    """
    pos = posicoes.unsqueeze(0) if posicoes.ndim == 1 else posicoes
    dim_rot = int(round(head_dim * partial_rotary_factor))
    inv_freq = 1.0 / (
        float(rope_theta) ** (torch.arange(0, dim_rot, 2, dtype=torch.float32, device=pos.device) / dim_rot)
    )
    freqs = pos.to(torch.float32).unsqueeze(-1) * inv_freq.view(1, 1, -1)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def aplicar_rope_parcial(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Aplica RoPE NeoX sobre tensor `[B, n_cabecas, L, head_dim]` com `cos/sin` `[B, L, dim_rot]`."""
    dim_rot = cos.shape[-1]
    cos_b = cos.unsqueeze(1)
    sin_b = sin.unsqueeze(1)
    if dim_rot == x.shape[-1]:
        return (x * cos_b) + (rotacionar_metade(x) * sin_b)
    x_rot = x[..., :dim_rot]
    x_pass = x[..., dim_rot:]
    y_rot = (x_rot * cos_b) + (rotacionar_metade(x_rot) * sin_b)
    return torch.cat((y_rot, x_pass), dim=-1)


def extrair_caracteristicas_alvo(
    estados_camadas: Sequence[Tensor],
    *,
    modo_tap: str = "hc_mean",
    hc_ramos: int = 4,
    hidden_size: int | None = None,
) -> Tensor:
    """Combina os estados capturados das 5 camadas alvo (`target_layer_ids`) para entrada do `fc` do DFlash2.

    @param estados_camadas Sequência de 5 tensores `[B, L, H]` (`mixed_a`), `[L, H]`, ou `[B, L, 4*H]` (`hc_*`).
    @param modo_tap Estratégia de captura/redução dos ramos Hyper-Connections:
                    - `"mixed_a"` (padrão validado em silício para Qwen4 em `[20, 24, 28, 32, 36]`):
                      estados já misturados por `attn_hyper_connection.mix` com largura exata `H`,
                      concatenados diretamente sem redução por `hc_ramos`;
                    - `"hc_mean"` (padrão validado em silício para Flash-Next em `[5, 15, 25, 35, 45]`):
                      média nos 4 ramos (`unflatten(-1, (4, H)).mean(-2)`);
                    - `"hc_stream0"`: ramo 0 apenas (diagnóstico comparativo em silício);
                    - `"hc_sum"`: soma nos 4 ramos (diagnóstico comparativo em silício).
    @param hc_ramos Número de ramos Hyper-Connections (padrão `4`; ignorado em `modo_tap="mixed_a"`).
    @param hidden_size Dimensão oculta alvo `H` (opcional; inferida automaticamente quando omitida).
    @return Tensor `[B, L, len(estados_camadas) * H]` pronto para `ModeloRascunhoDFlash2.atualizar_contexto`
            ou `MotorRascunhoDFlash2HIP.atualizar_contexto_prefill`.
    @llmdoc Em Qwen4 (`40` camadas, `H=2048`), o modo nativo `mixed_a` captura `attn_hyper_connection.mix`
            nas camadas `[20, 24, 28, 32, 36]` (`AL=3.114` / `codigo=3.859` / `raciocinio=4.021`).
            Em Flash-Next (`48` camadas, `H=2560`), `hc_mean` captura a média dos 4 streams HC nas
            camadas `[5, 15, 25, 35, 45]` (`AL=2.991` / `codigo=4.356`).
    """
    if len(estados_camadas) == 0:
        raise ValueError("estados_camadas não pode ser vazio.")
    if modo_tap not in MODOS_TAP_DFLASH2_VALIDOS:
        raise ValueError(
            f"modo_tap inválido: {modo_tap!r}. Use um de {MODOS_TAP_DFLASH2_VALIDOS}."
        )

    reduzidos: list[Tensor] = []
    for t in estados_camadas:
        x = t.unsqueeze(0) if t.ndim == 2 else t
        if x.ndim != 3:
            raise ValueError(f"Cada estado de camada deve ser 2D [L, D] ou 3D [B, L, D]; recebido {tuple(t.shape)}.")
        largura = int(x.shape[-1])
        if modo_tap == "mixed_a":
            if hidden_size is not None and largura != hidden_size:
                raise ValueError(
                    f"Largura incompatível no tap 'mixed_a': recebido {largura}, esperado {hidden_size}."
                )
            reduzidos.append(x)
            continue

        if hidden_size is not None:
            if largura == hc_ramos * hidden_size and hc_ramos > 1:
                precisa_reduzir = True
            elif largura == hidden_size:
                precisa_reduzir = False
            else:
                raise ValueError(
                    f"Largura incompatível no tap alvo: recebido {largura}, esperado {hidden_size} ou {hc_ramos * hidden_size}."
                )
        elif hc_ramos <= 1:
            precisa_reduzir = False
        elif largura in (hc_ramos * 2048, hc_ramos * 2560):
            precisa_reduzir = True
        elif largura in (2048, 2560):
            precisa_reduzir = False
        else:
            raise ValueError(
                f"Largura ambígua ({largura}) para modo_tap={modo_tap!r} com hc_ramos={hc_ramos} sem hidden_size explícito; "
                "informe hidden_size."
            )

        if precisa_reduzir:
            h_ramo = largura // hc_ramos
            ramos = x.unflatten(-1, (hc_ramos, h_ramo))
            if modo_tap == "hc_mean":
                x = ramos.mean(dim=-2)
            elif modo_tap == "hc_stream0":
                x = ramos[..., 0, :]
            else:
                x = ramos.sum(dim=-2)
        reduzidos.append(x)
    return torch.cat(reduzidos, dim=-1)


def _validar_amostragem(temperatura: float, top_p: float, top_k: int, min_p: float = 0.0) -> None:
    if temperatura < 0.0:
        raise ValueError(f"temperatura deve ser >= 0, recebido {temperatura}.")
    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p deve estar em (0, 1], recebido {top_p}.")
    if top_k < 0:
        raise ValueError(f"top_k deve ser >= 0, recebido {top_k}.")
    if not (0.0 <= min_p < 1.0):
        raise ValueError(f"min_p deve estar em [0, 1), recebido {min_p}.")


def probabilidades_amostragem(
    logits: Tensor,
    temperatura: float,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
) -> Tensor:
    """Converte logits em distribuição de probabilidade FP32 exata com `temperatura`, `top_k`, `min_p` e `top_p`.

    @llmdoc Equivalente exato a `_sampling_probs` de `z-lab/dflash`: escala por `1 / temperatura`, aplica `top_k`
            (quando `0 < top_k < V`), aplica `softmax`, filtra opcionalmente por `min_p` e núcleo `top_p`
            preservando ao menos o token de maior massa e renormaliza em FP32.
    """
    _validar_amostragem(temperatura, top_p, top_k, min_p)
    if temperatura <= 0.0:
        raise ValueError("probabilidades_amostragem requer temperatura > 0.")

    escores = logits.to(torch.float32) / float(temperatura)
    tam_vocab = escores.shape[-1]
    indices: Tensor | None = None
    if 0 < top_k < tam_vocab:
        escores, indices = torch.topk(escores, top_k, dim=-1)

    probs = torch.softmax(escores, dim=-1)
    if min_p > 0.0:
        p_max = probs.max(dim=-1, keepdim=True).values
        manter_mp = (probs >= (p_max * float(min_p))) | (probs >= p_max)
        probs = probs * manter_mp
        soma_mp = probs.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
        probs = probs / soma_mp
    if top_p < 1.0:
        probs_ord, ordem = probs.sort(dim=-1, descending=True)
        manter = (probs_ord.cumsum(dim=-1) - probs_ord) < float(top_p)
        manter[..., 0] = True
        probs_ord = probs_ord * manter
        probs = torch.zeros_like(probs).scatter(-1, ordem, probs_ord)
        soma = probs.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
        probs = probs / soma

    if indices is not None:
        probs_cheio = torch.zeros(logits.shape, dtype=torch.float32, device=logits.device)
        probs_cheio.scatter_(-1, indices, probs)
        return probs_cheio
    return probs


def amostrar_de_probabilidades(probs: Tensor, *, gerador: torch.Generator | None = None) -> Tensor:
    """Amostra 1 índice por linha do último eixo de `probs`, preservando o shape de prefixo."""
    shape_prefixo = probs.shape[:-1]
    amostra = torch.multinomial(
        probs.reshape(-1, probs.shape[-1]),
        num_samples=1,
        generator=gerador,
    )
    return amostra.reshape(shape_prefixo)


# ---------------------------------------------------------------------------
# Convolução dinâmica causal agrupada (`GroupedDynamicCausalConv`)
# ---------------------------------------------------------------------------


def convolucao_dinamica_agrupada(
    oculto: Tensor,
    dinamico: Tensor,
    base: Tensor,
    tamanho_grupo: int,
) -> Tensor:
    """Executa a convolução causal dinâmica agrupada 2-tap dentro do bloco de rascunho.

    @param oculto Tensor `[B, L, H]` de estados ocultos do bloco atual.
    @param dinamico Tensor `[B, L, k, grupos]` de correções dinâmicas projetadas do estado de entrada.
    @param base Tensor `[k, H]` do kernel estático base (`base_kernel[0]` pré ou `base_kernel[1]` pós).
    @param tamanho_grupo Número de canais por grupo (`g = 16`).
    @return Tensor `[B, L, H]` após convolução estritamente causal dentro do bloco (zero-pad à esquerda).
    @llmdoc Reproduz exatamente `_grouped_dynamic_convolve` de `z-lab/dflash`:
            `y[t] = sum_{d=0}^{min(k, L)-1} (base[d] + dinamico[t, d]) * x[t - d]`,
            usando `addcmul` e nunca cruzando fronteiras entre blocos consecutivos.
    """
    lote, comp, tam_oculto = oculto.shape
    grupos = tam_oculto // tamanho_grupo
    k = base.shape[0]
    blocos = oculto.view(lote, comp, grupos, tamanho_grupo)
    din = dinamico.view(lote, comp, k, grupos, 1).to(oculto.dtype)
    saida = torch.zeros_like(blocos)
    for desl in range(min(k, comp)):
        if desl == 0:
            vals = blocos
        else:
            vals = F.pad(blocos[:, :-desl], (0, 0, 0, 0, desl, 0))
        kernel = base[desl].view(1, 1, grupos, tamanho_grupo).to(oculto.dtype)
        saida = saida + kernel * vals
        saida = torch.addcmul(saida, din[:, :, desl], vals)
    return saida.view_as(oculto)


class ConvolucaoDinamicaCausalAgrupada(nn.Module):
    """Módulo 2-tap `GroupedDynamicCausalConv` aplicado antes (`preparar`) e depois (`finalizar`) de atenção/MLP.

    @llmdoc Contém `base_kernel [2, k, H]` e `kernel_projection [2 * k * (H // g), H]` sem bias.
            Uma única projeção linear sobre a entrada normalizada gera tanto o kernel dinâmico de entrada
            (`indice 0`) quanto o kernel dinâmico de saída (`indice 1`), preservando causalidade local no bloco.
    """

    def __init__(
        self,
        hidden_size: int,
        tamanho_kernel: int = 2,
        tamanho_grupo: int = 16,
        *,
        dispositivo: str | torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if hidden_size % tamanho_grupo != 0:
            raise ValueError(f"hidden_size ({hidden_size}) deve ser múltiplo de tamanho_grupo ({tamanho_grupo}).")
        self.hidden_size = hidden_size
        self.tamanho_kernel = tamanho_kernel
        self.tamanho_grupo = tamanho_grupo
        self.num_grupos = hidden_size // tamanho_grupo
        self.base_kernel = nn.Parameter(
            torch.empty(2, tamanho_kernel, hidden_size, device=dispositivo, dtype=dtype),
            requires_grad=False,
        )
        self.kernel_projection = nn.Linear(
            hidden_size,
            2 * tamanho_kernel * self.num_grupos,
            bias=False,
            device=dispositivo,
            dtype=dtype,
        )

    def preparar(self, oculto: Tensor) -> tuple[Tensor, Tensor]:
        """Aplica a convolução pré-subcamada e devolve `(oculto_pre, dinamico_pos)`."""
        dinamico = self.kernel_projection(oculto).view(
            *oculto.shape[:-1], 2, self.tamanho_kernel, self.num_grupos
        )
        oculto_pre = convolucao_dinamica_agrupada(
            oculto, dinamico[..., 0, :, :], self.base_kernel[0], self.tamanho_grupo
        )
        return oculto_pre, dinamico[..., 1, :, :]

    def finalizar(self, oculto: Tensor, dinamico_pos: Tensor) -> Tensor:
        """Aplica a convolução pós-subcamada usando `dinamico_pos` produzido por `preparar`."""
        return convolucao_dinamica_agrupada(
            oculto, dinamico_pos, self.base_kernel[1], self.tamanho_grupo
        )


# ---------------------------------------------------------------------------
# Cache KV circular SWA-2048 (`[5, B, W=2048, n_kv, hd]`)
# ---------------------------------------------------------------------------


class CacheKVCircularDFlash2:
    """Cache KV circular em janela deslizante (`W = 2048`) para as 5 camadas do rascunho DFlash2.

    @llmdoc Mantém exclusivamente o contexto alvo aceito (`k_ctx`, `v_ctx`) no layout contíguo
            `[num_camadas, B, W, n_kv, hd]`. Os pares `(k_ruido, v_ruido)` do bloco especulativo
            nunca são gravados no cache, eliminando a necessidade de crop pós-forward.
            Quando `tamanho_logico` excede `W`, o índice físico faz wrap circular exato (`pos % W`),
            mantendo sempre os últimos `W` tokens cronológicos disponíveis para atenção SWA.
    """

    def __init__(
        self,
        num_camadas: int,
        tamanho_lote: int,
        capacidade_janela: int,
        num_cabecas_kv: int,
        head_dim: int,
        *,
        dispositivo: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        if capacidade_janela <= 0:
            raise ValueError(f"capacidade_janela deve ser positiva, recebido {capacidade_janela}.")
        self.num_camadas = num_camadas
        self.tamanho_lote = tamanho_lote
        self.capacidade_janela = capacidade_janela
        self.num_cabecas_kv = num_cabecas_kv
        self.head_dim = head_dim
        self.chaves = torch.zeros(
            (num_camadas, tamanho_lote, capacidade_janela, num_cabecas_kv, head_dim),
            device=dispositivo,
            dtype=dtype,
        )
        self.valores = torch.zeros(
            (num_camadas, tamanho_lote, capacidade_janela, num_cabecas_kv, head_dim),
            device=dispositivo,
            dtype=dtype,
        )
        self.tamanho_logico: int = 0

    def reiniciar(self) -> None:
        """Zera o ponteiro lógico do cache (sem realocar buffers)."""
        self.tamanho_logico = 0

    def bytes_alocados(self) -> int:
        """Retorna o total de bytes ocupados por `chaves` + `valores`."""
        return int(self.chaves.numel() * self.chaves.element_size() + self.valores.numel() * self.valores.element_size())

    def gravar_camada(
        self,
        indice_camada: int,
        k_novo: Tensor,
        v_novo: Tensor,
        pos_inicial: int,
    ) -> None:
        """Grava `(k_novo, v_novo)` de shape `[B, n_tokens, n_kv, hd]` nos slots circulares `(pos % W)`."""
        n_tokens = int(k_novo.shape[1])
        if n_tokens == 0:
            return
        w = self.capacidade_janela
        if n_tokens > w:
            descarte = n_tokens - w
            k_novo = k_novo[:, descarte:]
            v_novo = v_novo[:, descarte:]
            pos_inicial = pos_inicial + descarte
            n_tokens = w

        ini_fis = pos_inicial % w
        fim_fis = ini_fis + n_tokens
        if fim_fis <= w:
            self.chaves[indice_camada, :, ini_fis:fim_fis].copy_(k_novo)
            self.valores[indice_camada, :, ini_fis:fim_fis].copy_(v_novo)
        else:
            parte1 = w - ini_fis
            parte2 = n_tokens - parte1
            self.chaves[indice_camada, :, ini_fis:w].copy_(k_novo[:, :parte1])
            self.valores[indice_camada, :, ini_fis:w].copy_(v_novo[:, :parte1])
            self.chaves[indice_camada, :, :parte2].copy_(k_novo[:, parte1:])
            self.valores[indice_camada, :, :parte2].copy_(v_novo[:, parte1:])

    def avancar(self, n_tokens: int) -> None:
        """Avança `tamanho_logico` após gravar todas as camadas."""
        if n_tokens < 0:
            raise ValueError(f"n_tokens não pode ser negativo: {n_tokens}.")
        self.tamanho_logico += int(n_tokens)

    def obter_contexto_ordenado(
        self,
        indice_camada: int,
        limite_janela: int | None = None,
    ) -> tuple[Tensor, Tensor, int]:
        """Recupera `(k_ctx, v_ctx, pos_inicio_ctx)` em ordem cronológica crescente `[B, n_validos, n_kv, hd]`."""
        total = self.tamanho_logico
        w = self.capacidade_janela
        n_validos = min(total, w)
        if limite_janela is not None:
            n_validos = min(n_validos, int(limite_janela))
        if n_validos == 0:
            vazio_k = self.chaves[indice_camada, :, :0]
            vazio_v = self.valores[indice_camada, :, :0]
            return vazio_k, vazio_v, total

        pos_inicio = total - n_validos
        ini_fis = pos_inicio % w
        fim_fis = ini_fis + n_validos
        if fim_fis <= w:
            k_ord = self.chaves[indice_camada, :, ini_fis:fim_fis]
            v_ord = self.valores[indice_camada, :, ini_fis:fim_fis]
        else:
            parte1 = w - ini_fis
            parte2 = n_validos - parte1
            k_ord = torch.cat(
                (self.chaves[indice_camada, :, ini_fis:w], self.chaves[indice_camada, :, :parte2]),
                dim=1,
            )
            v_ord = torch.cat(
                (self.valores[indice_camada, :, ini_fis:w], self.valores[indice_camada, :, :parte2]),
                dim=1,
            )
        return k_ord, v_ord, pos_inicio


# ---------------------------------------------------------------------------
# Blocos do backbone DFlash2 (Atenção GQA SWA + MLP SwiGLU + Camada)
# ---------------------------------------------------------------------------


def construir_mascara_atencao_dflash2(
    pos_queries: Tensor,
    pos_chaves: Tensor,
    *,
    is_causal: bool,
    sliding_window: int | None,
) -> Tensor:
    """Constrói máscara booleana exata `[1, 1, L_q, L_k]` de visibilidade SWA + causalidade.

    @llmdoc Reproduz exatamente `_attention_mask` de `z-lab/dflash`:
            - Se `is_causal`: `pos_k <= pos_q` e, havendo `sliding_window = W`, `(pos_q - pos_k) < W`;
            - Se `not is_causal`: havendo `W`, `|pos_q - pos_k| < W` (atenção bidirecional dentro do bloco).
    """
    q_pos = pos_queries.view(-1, 1)
    k_pos = pos_chaves.view(1, -1)
    visivel = torch.ones((q_pos.shape[0], k_pos.shape[1]), dtype=torch.bool, device=pos_queries.device)
    if is_causal:
        visivel &= k_pos <= q_pos
    if sliding_window is not None:
        visivel &= (q_pos - k_pos) < int(sliding_window)
        if not is_causal:
            visivel &= (k_pos - q_pos) < int(sliding_window)
    return visivel.unsqueeze(0).unsqueeze(0)


class AtencaoDFlash2(nn.Module):
    """Atenção GQA do DFlash2 com `q_norm`/`k_norm`, RoPE NeoX e integração ao `CacheKVCircularDFlash2`."""

    def __init__(
        self,
        config: ConfigDFlash2,
        indice_camada: int,
        *,
        dispositivo: str | torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.config = config
        self.indice_camada = indice_camada
        self.head_dim = config.head_dim
        self.num_cabecas_q = config.num_attention_heads
        self.num_cabecas_kv = config.num_key_value_heads
        self.num_grupos_gqa = config.num_grupos_gqa
        self.escala = float(self.head_dim) ** -0.5
        self.is_causal = config.is_causal
        self.sliding_window = config.janela_camada(indice_camada)

        self.q_proj = nn.Linear(
            config.hidden_size, self.num_cabecas_q * self.head_dim, bias=config.attention_bias, device=dispositivo, dtype=dtype
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_cabecas_kv * self.head_dim, bias=config.attention_bias, device=dispositivo, dtype=dtype
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_cabecas_kv * self.head_dim, bias=config.attention_bias, device=dispositivo, dtype=dtype
        )
        self.o_proj = nn.Linear(
            self.num_cabecas_q * self.head_dim, config.hidden_size, bias=config.attention_bias, device=dispositivo, dtype=dtype
        )
        self.q_norm_peso = nn.Parameter(
            torch.ones(self.head_dim, device=dispositivo, dtype=dtype), requires_grad=False
        )
        self.k_norm_peso = nn.Parameter(
            torch.ones(self.head_dim, device=dispositivo, dtype=dtype), requires_grad=False
        )

    def projetar_kv_contexto(
        self,
        alvo_projetado: Tensor,
        cos_ctx: Tensor,
        sin_ctx: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Projeta `(k_ctx, v_ctx)` dos tokens aceitos (`[B, n_acc, H]`) retornando `[B, n_acc, n_kv, hd]`."""
        lote, comp, _ = alvo_projetado.shape
        k_ctx = self.k_proj(alvo_projetado).view(lote, comp, self.num_cabecas_kv, self.head_dim)
        k_ctx = rmsnorm_dflash2(
            k_ctx, self.k_norm_peso, self.config.rms_norm_eps, usar_gemma_norm=self.config.use_gemma_norm
        )
        k_ctx = aplicar_rope_parcial(k_ctx.transpose(1, 2), cos_ctx, sin_ctx).transpose(1, 2)
        v_ctx = self.v_proj(alvo_projetado).view(lote, comp, self.num_cabecas_kv, self.head_dim)
        return k_ctx, v_ctx

    def forward(
        self,
        oculto: Tensor,
        cos_ruido: Tensor,
        sin_ruido: Tensor,
        cache_kv: CacheKVCircularDFlash2 | None,
        pos_inicio_bloco: int,
        *,
        mascara_atencao: Tensor | None = None,
    ) -> Tensor:
        """Executa atenção do bloco de ruído `[B, T, H]` sobre o cache circular + próprio bloco."""
        lote, comp_q, _ = oculto.shape

        q = self.q_proj(oculto).view(lote, comp_q, self.num_cabecas_q, self.head_dim)
        q = rmsnorm_dflash2(
            q, self.q_norm_peso, self.config.rms_norm_eps, usar_gemma_norm=self.config.use_gemma_norm
        ).transpose(1, 2)
        q = aplicar_rope_parcial(q, cos_ruido, sin_ruido)

        k_ruido = self.k_proj(oculto).view(lote, comp_q, self.num_cabecas_kv, self.head_dim)
        k_ruido = rmsnorm_dflash2(
            k_ruido, self.k_norm_peso, self.config.rms_norm_eps, usar_gemma_norm=self.config.use_gemma_norm
        ).transpose(1, 2)
        k_ruido = aplicar_rope_parcial(k_ruido, cos_ruido, sin_ruido)

        v_ruido = self.v_proj(oculto).view(lote, comp_q, self.num_cabecas_kv, self.head_dim).transpose(1, 2)

        if cache_kv is not None and cache_kv.tamanho_logico > 0:
            limite = self.sliding_window if self.sliding_window is not None else cache_kv.capacidade_janela
            k_ctx, v_ctx, pos_inicio_ctx = cache_kv.obter_contexto_ordenado(
                self.indice_camada, limite_janela=limite
            )
            k_total = torch.cat((k_ctx.transpose(1, 2), k_ruido), dim=2)
            v_total = torch.cat((v_ctx.transpose(1, 2), v_ruido), dim=2)
            n_ctx = int(k_ctx.shape[1])
            pos_k_ctx = torch.arange(pos_inicio_ctx, pos_inicio_ctx + n_ctx, device=oculto.device, dtype=torch.long)
            pos_q = torch.arange(pos_inicio_bloco, pos_inicio_bloco + comp_q, device=oculto.device, dtype=torch.long)
            pos_k = torch.cat((pos_k_ctx, pos_q), dim=0)
        else:
            k_total = k_ruido
            v_total = v_ruido
            pos_q = torch.arange(pos_inicio_bloco, pos_inicio_bloco + comp_q, device=oculto.device, dtype=torch.long)
            pos_k = pos_q

        if mascara_atencao is None and (self.is_causal or self.sliding_window is not None):
            mascara_atencao = construir_mascara_atencao_dflash2(
                pos_q,
                pos_k,
                is_causal=self.is_causal,
                sliding_window=self.sliding_window,
            )

        if self.num_grupos_gqa > 1:
            k_exp = k_total.repeat_interleave(self.num_grupos_gqa, dim=1)
            v_exp = v_total.repeat_interleave(self.num_grupos_gqa, dim=1)
        else:
            k_exp = k_total
            v_exp = v_total

        saida_attn = F.scaled_dot_product_attention(
            q,
            k_exp,
            v_exp,
            attn_mask=mascara_atencao,
            dropout_p=0.0,
            is_causal=False,
            scale=self.escala,
        )
        saida_attn = saida_attn.transpose(1, 2).contiguous().view(lote, comp_q, self.num_cabecas_q * self.head_dim)
        return self.o_proj(saida_attn)


class MLPDFlash2(nn.Module):
    """MLP SwiGLU padrão Qwen3 (`down_proj(silu(gate_proj(x)) * up_proj(x))`)."""

    def __init__(
        self,
        config: ConfigDFlash2,
        *,
        dispositivo: str | torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False, device=dispositivo, dtype=dtype
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False, device=dispositivo, dtype=dtype
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False, device=dispositivo, dtype=dtype
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class CamadaDecodificadorDFlash2(nn.Module):
    """Uma camada decodificadora DFlash2 com conv dinâmica pré/pós atenção e pré/pós MLP."""

    def __init__(
        self,
        config: ConfigDFlash2,
        indice_camada: int,
        *,
        dispositivo: str | torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.config = config
        self.indice_camada = indice_camada
        self.input_layernorm_peso = nn.Parameter(
            torch.ones(config.hidden_size, device=dispositivo, dtype=dtype), requires_grad=False
        )
        self.post_attention_layernorm_peso = nn.Parameter(
            torch.ones(config.hidden_size, device=dispositivo, dtype=dtype), requires_grad=False
        )
        self.attention_conv = ConvolucaoDinamicaCausalAgrupada(
            config.hidden_size,
            tamanho_kernel=config.conv_kernel_size,
            tamanho_grupo=config.conv_group_size,
            dispositivo=dispositivo,
            dtype=dtype,
        )
        self.self_attn = AtencaoDFlash2(config, indice_camada, dispositivo=dispositivo, dtype=dtype)
        self.mlp_conv = ConvolucaoDinamicaCausalAgrupada(
            config.hidden_size,
            tamanho_kernel=config.conv_kernel_size,
            tamanho_grupo=config.conv_group_size,
            dispositivo=dispositivo,
            dtype=dtype,
        )
        self.mlp = MLPDFlash2(config, dispositivo=dispositivo, dtype=dtype)

    def forward(
        self,
        oculto: Tensor,
        cos_ruido: Tensor,
        sin_ruido: Tensor,
        cache_kv: CacheKVCircularDFlash2 | None,
        pos_inicio_bloco: int,
        *,
        mascara_atencao: Tensor | None = None,
    ) -> Tensor:
        residual = oculto
        h = rmsnorm_dflash2(
            oculto, self.input_layernorm_peso, self.config.rms_norm_eps, usar_gemma_norm=self.config.use_gemma_norm
        )
        h, din_attn_pos = self.attention_conv.preparar(h)
        h = self.self_attn(
            h,
            cos_ruido,
            sin_ruido,
            cache_kv,
            pos_inicio_bloco,
            mascara_atencao=mascara_atencao,
        )
        h = self.attention_conv.finalizar(h, din_attn_pos)
        oculto = residual + h

        residual = oculto
        h = rmsnorm_dflash2(
            oculto,
            self.post_attention_layernorm_peso,
            self.config.rms_norm_eps,
            usar_gemma_norm=self.config.use_gemma_norm,
        )
        h, din_mlp_pos = self.mlp_conv.preparar(h)
        h = self.mlp(h)
        h = self.mlp_conv.finalizar(h, din_mlp_pos)
        return residual + h


# ---------------------------------------------------------------------------
# Seletor de candidatos pareados (`CandidateSelector`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResultadoSelecaoDFlash2:
    """Saída da caminhada sequencial do `SeletorCandidatosDFlash2` sobre `T - 1` posições."""

    tokens_rascunho: Tensor
    indices_candidatos: Tensor
    probs_rascunho: Tensor | None
    escores_finais: Tensor


class SeletorCandidatosDFlash2(nn.Module):
    """Seletor bilinear de baixa ordem (`CandidateSelector`) com caminhada sequencial sobre top-`K`.

    @llmdoc Mantém `hidden_projection [rank, H]`, `predecessor_codebook [V, rank]` e
            `successor_codebook [V, rank]`. A partir dos logits unários `[B, T-1, V]`, extrai top-`K`
            (`K = 16`), projeta o estado oculto `H(h_t)` e pontua cada candidato `b` dado o predecessor `a`:
            `escore(b | a, h_t) = U_t(b) + <A(a) * H(h_t), B(b)>`.
            Em `temperatura > 0`, retorna a distribuição esparsa exata `q_t` sobre os `K=16` candidatos
            (usada diretamente pelos verificadores lossless Leviathan e Block Verification).
    """

    def __init__(
        self,
        config: ConfigDFlash2,
        *,
        dispositivo: str | torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.vocab_size = config.vocab_size
        self.rank = config.selector_rank
        self.top_k = config.selector_top_k
        self.hidden_projection = nn.Linear(
            config.hidden_size, config.selector_rank, bias=False, device=dispositivo, dtype=dtype
        )
        self.predecessor_codebook = nn.Parameter(
            torch.empty(config.vocab_size, config.selector_rank, device=dispositivo, dtype=dtype),
            requires_grad=False,
        )
        self.successor_codebook = nn.Parameter(
            torch.empty(config.vocab_size, config.selector_rank, device=dispositivo, dtype=dtype),
            requires_grad=False,
        )

    @torch.no_grad()
    def selecionar(
        self,
        oculto_mascaras: Tensor,
        logits_unarios: Tensor,
        ids_ancora: Tensor,
        *,
        temperatura: float = 0.0,
        gerador: torch.Generator | None = None,
    ) -> ResultadoSelecaoDFlash2:
        """Executa o walk sequencial de `T - 1` passos selecionando tokens coerentes e `q_t` top-16."""
        if temperatura < 0.0:
            raise ValueError(f"temperatura deve ser >= 0, recebido {temperatura}.")
        if oculto_mascaras.ndim != 3 or logits_unarios.ndim != 3:
            raise ValueError(
                f"oculto_mascaras e logits_unarios devem ser 3D; recebidos "
                f"{tuple(oculto_mascaras.shape)} e {tuple(logits_unarios.shape)}."
            )
        lote, gamma, _ = oculto_mascaras.shape
        if ids_ancora.ndim != 1 or int(ids_ancora.shape[0]) != lote:
            raise ValueError(
                f"ids_ancora deve ter shape [{lote}], recebido {tuple(ids_ancora.shape)}."
            )

        unario, candidatos = torch.topk(logits_unarios, self.top_k, dim=-1, sorted=False)
        h_proj = self.hidden_projection(oculto_mascaras)
        predecessor = ids_ancora.to(dtype=torch.long)

        caminho: list[Tensor] = []
        linhas_q: list[Tensor] = []
        linhas_escores: list[Tensor] = []

        for pos in range(gamma):
            emb_pred = F.embedding(predecessor, self.predecessor_codebook)
            emb_suc = F.embedding(candidatos[:, pos], self.successor_codebook)
            porta = (emb_pred * h_proj[:, pos]).to(torch.float32)
            transicao = torch.einsum("br,bkr->bk", porta, emb_suc.to(torch.float32))
            escores = unario[:, pos].to(torch.float32) + transicao
            linhas_escores.append(escores)

            if temperatura > 0.0:
                q_t = torch.softmax(escores / float(temperatura), dim=-1)
                idx_local = amostrar_de_probabilidades(q_t, gerador=gerador)
                linhas_q.append(q_t)
            else:
                idx_local = torch.argmax(escores, dim=-1)

            predecessor = candidatos[:, pos].gather(-1, idx_local.unsqueeze(-1)).squeeze(-1)
            caminho.append(predecessor)

        tokens_rascunho = torch.stack(caminho, dim=1) if caminho else torch.empty(
            (lote, 0), dtype=torch.long, device=oculto_mascaras.device
        )
        probs_rascunho = torch.stack(linhas_q, dim=1) if linhas_q else None
        escores_finais = torch.stack(linhas_escores, dim=1) if linhas_escores else torch.empty(
            (lote, 0, self.top_k), dtype=torch.float32, device=oculto_mascaras.device
        )
        return ResultadoSelecaoDFlash2(
            tokens_rascunho=tokens_rascunho,
            indices_candidatos=candidatos,
            probs_rascunho=probs_rascunho,
            escores_finais=escores_finais,
        )


# ---------------------------------------------------------------------------
# Modelo completo `ModeloRascunhoDFlash2`
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResultadoPropostaDFlash2:
    """Resultado de um passo completo de proposta DFlash2 para um bloco de largura `T`."""

    ids_bloco: Tensor
    tokens_rascunho: Tensor
    indices_candidatos: Tensor
    probs_rascunho: Tensor | None
    escores_finais: Tensor
    oculto_mascaras: Tensor


class ModeloRascunhoDFlash2(nn.Module):
    """Modelo rascunho paralelo DFlash2 completo (5 camadas + seletor + cache SWA-2048).

    @llmdoc Compartilha `embed_tokens` e `lm_head` do modelo alvo (`Qwen4-35B-A3B` ou `Qwen3.8-Flash-Next`)
            sem duplicar tabelas de vocabulário. Suporta `T=4` e `T=8` (truncamento adaptativo exato quando
            `config.is_causal=True`), atualização incremental do cache KV circular SWA-2048 e geração das
            distribuições esparsas `q_t` top-16 para verificação 100% lossless (`δ = 0`).
    """

    def __init__(
        self,
        config: ConfigDFlash2,
        *,
        dispositivo: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        dtype_efetivo = dtype if dtype is not None else config.dtype_torch
        self.fc = nn.Linear(
            config.dim_contexto_alvo, config.hidden_size, bias=False, device=dispositivo, dtype=dtype_efetivo
        )
        self.hidden_norm_peso = nn.Parameter(
            torch.ones(config.hidden_size, device=dispositivo, dtype=dtype_efetivo), requires_grad=False
        )
        self.layers = nn.ModuleList(
            [
                CamadaDecodificadorDFlash2(config, idx, dispositivo=dispositivo, dtype=dtype_efetivo)
                for idx in range(config.num_hidden_layers)
            ]
        )
        self.norm_peso = nn.Parameter(
            torch.ones(config.hidden_size, device=dispositivo, dtype=dtype_efetivo), requires_grad=False
        )
        self.seletor_candidatos = SeletorCandidatosDFlash2(config, dispositivo=dispositivo, dtype=dtype_efetivo)
        self.requires_grad_(False)

    @property
    def dispositivo(self) -> torch.device:
        return self.fc.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.fc.weight.dtype

    def carregar_pesos_validados(self, pesos: Mapping[str, Tensor]) -> None:
        """Copia o dicionário validado de tensores canônicos diretamente para os módulos internos."""
        esperados = self.config.tensores_esperados()
        faltando = sorted(set(esperados.keys()) - set(pesos.keys()))
        if faltando:
            raise ValueError(f"Tensores ausentes em carregar_pesos_validados: {faltando[:10]}.")

        with torch.no_grad():
            self.fc.weight.copy_(pesos["fc.weight"])
            self.hidden_norm_peso.copy_(pesos["hidden_norm.weight"])
            self.norm_peso.copy_(pesos["norm.weight"])
            self.seletor_candidatos.hidden_projection.weight.copy_(
                pesos["candidate_selector.hidden_projection.weight"]
            )
            self.seletor_candidatos.predecessor_codebook.copy_(
                pesos["candidate_selector.predecessor_codebook"]
            )
            self.seletor_candidatos.successor_codebook.copy_(
                pesos["candidate_selector.successor_codebook"]
            )
            for idx, camada in enumerate(self.layers):
                p = f"layers.{idx}"
                camada.input_layernorm_peso.copy_(pesos[f"{p}.input_layernorm.weight"])
                camada.post_attention_layernorm_peso.copy_(pesos[f"{p}.post_attention_layernorm.weight"])
                camada.attention_conv.base_kernel.copy_(pesos[f"{p}.attention_conv.base_kernel"])
                camada.attention_conv.kernel_projection.weight.copy_(
                    pesos[f"{p}.attention_conv.kernel_projection.weight"]
                )
                camada.mlp_conv.base_kernel.copy_(pesos[f"{p}.mlp_conv.base_kernel"])
                camada.mlp_conv.kernel_projection.weight.copy_(
                    pesos[f"{p}.mlp_conv.kernel_projection.weight"]
                )
                camada.self_attn.q_proj.weight.copy_(pesos[f"{p}.self_attn.q_proj.weight"])
                camada.self_attn.k_proj.weight.copy_(pesos[f"{p}.self_attn.k_proj.weight"])
                camada.self_attn.v_proj.weight.copy_(pesos[f"{p}.self_attn.v_proj.weight"])
                camada.self_attn.o_proj.weight.copy_(pesos[f"{p}.self_attn.o_proj.weight"])
                camada.self_attn.q_norm_peso.copy_(pesos[f"{p}.self_attn.q_norm.weight"])
                camada.self_attn.k_norm_peso.copy_(pesos[f"{p}.self_attn.k_norm.weight"])
                camada.mlp.gate_proj.weight.copy_(pesos[f"{p}.mlp.gate_proj.weight"])
                camada.mlp.up_proj.weight.copy_(pesos[f"{p}.mlp.up_proj.weight"])
                camada.mlp.down_proj.weight.copy_(pesos[f"{p}.mlp.down_proj.weight"])

    def criar_cache_kv(
        self,
        tamanho_lote: int = 1,
        *,
        dispositivo: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> CacheKVCircularDFlash2:
        """Aloca `CacheKVCircularDFlash2` com janela `W = config.sliding_window` (padrão `2048`)."""
        janela = self.config.sliding_window if self.config.sliding_window is not None else 2048
        return CacheKVCircularDFlash2(
            num_camadas=self.config.num_hidden_layers,
            tamanho_lote=tamanho_lote,
            capacidade_janela=janela,
            num_cabecas_kv=self.config.num_key_value_heads,
            head_dim=self.config.head_dim,
            dispositivo=dispositivo if dispositivo is not None else self.dispositivo,
            dtype=dtype if dtype is not None else self.dtype,
        )

    @torch.no_grad()
    def atualizar_contexto(
        self,
        target_hidden: Tensor,
        cache_kv: CacheKVCircularDFlash2,
    ) -> Tensor:
        """Projeta incrementalmente os `n_acc` tokens aceitos e grava `(k_ctx, v_ctx)` no `cache_kv`.

        @param target_hidden Tensor `[B, n_acc, len(taps) * H]` com as características dos tokens aceitos.
        @param cache_kv Cache circular SWA-2048 cujo `tamanho_logico` indica a posição inicial dos novos tokens.
        @return Tensor projetado e normalizado `[B, min(n_acc, W), H]` efetivamente gravado no cache.
        @llmdoc Como `fc`, `hidden_norm`, `k_proj` e `v_proj` são estritamente ponto-a-ponto (sem convolução),
                em prefills longos (`n_acc > W`) projetamos apenas os últimos `W` tokens que sobrevivem na
                janela deslizante circular, obtendo resultado bit-exato com menor custo computacional.
        """
        if target_hidden.ndim != 3:
            raise ValueError(f"target_hidden deve ser 3D [B, n_acc, D_ctx], recebido {tuple(target_hidden.shape)}.")
        lote, n_acc, dim_ctx = target_hidden.shape
        if dim_ctx != self.config.dim_contexto_alvo:
            raise ValueError(
                f"Última dimensão de target_hidden ({dim_ctx}) difere do esperado ({self.config.dim_contexto_alvo})."
            )
        if lote != cache_kv.tamanho_lote:
            raise ValueError(f"Lote de target_hidden ({lote}) difere do cache_kv ({cache_kv.tamanho_lote}).")
        if n_acc == 0:
            return torch.empty((lote, 0, self.config.hidden_size), device=self.dispositivo, dtype=self.dtype)

        pos_inicial = cache_kv.tamanho_logico
        w = cache_kv.capacidade_janela
        if n_acc > w:
            descarte = n_acc - w
            fatia = target_hidden[:, descarte:]
            pos_gravar = pos_inicial + descarte
        else:
            fatia = target_hidden
            pos_gravar = pos_inicial

        fatia = fatia.to(device=self.dispositivo, dtype=self.dtype)
        alvo_proj = rmsnorm_dflash2(
            self.fc(fatia),
            self.hidden_norm_peso,
            self.config.rms_norm_eps,
            usar_gemma_norm=self.config.use_gemma_norm,
        )
        n_gravar = int(alvo_proj.shape[1])
        pos_ctx = torch.arange(pos_gravar, pos_gravar + n_gravar, device=self.dispositivo, dtype=torch.long)
        cos_ctx, sin_ctx = calcular_cos_sin_rope(
            pos_ctx,
            self.config.head_dim,
            self.config.rope_theta,
            self.dtype,
            partial_rotary_factor=self.config.partial_rotary_factor,
        )

        for idx, camada in enumerate(self.layers):
            k_ctx, v_ctx = camada.self_attn.projetar_kv_contexto(alvo_proj, cos_ctx, sin_ctx)
            cache_kv.gravar_camada(idx, k_ctx, v_ctx, pos_inicial=pos_gravar)

        cache_kv.avancar(n_acc)
        return alvo_proj

    @torch.no_grad()
    def avancar_bloco(
        self,
        embeddings_ruido: Tensor,
        cache_kv: CacheKVCircularDFlash2 | None,
        *,
        pos_inicio_bloco: int | None = None,
    ) -> Tensor:
        """Executa o forward paralelo das 5 camadas DFlash2 sobre o bloco `[B, T, H]` sem poluir o cache.

        @param embeddings_ruido Tensor `[B, T, H]` correspondente a `[ancora, MASK, ..., MASK]`.
        @param cache_kv Cache circular SWA-2048 contendo os tokens aceitos `[0 .. pos_inicio_bloco - 1]`.
        @param pos_inicio_bloco Posição absoluta do token âncora (padrão `cache_kv.tamanho_logico`).
        @return Tensor `[B, T, H]` normalizado pela `norm` final.
        """
        if embeddings_ruido.ndim != 3:
            raise ValueError(
                f"embeddings_ruido deve ser 3D [B, T, H], recebido {tuple(embeddings_ruido.shape)}."
            )
        _, comp_t, tam_h = embeddings_ruido.shape
        if tam_h != self.config.hidden_size:
            raise ValueError(
                f"Hidden size de embeddings_ruido ({tam_h}) difere do esperado ({self.config.hidden_size})."
            )
        if pos_inicio_bloco is None:
            pos_inicio_bloco = cache_kv.tamanho_logico if cache_kv is not None else 0

        oculto = embeddings_ruido.to(device=self.dispositivo, dtype=self.dtype)
        pos_ruido = torch.arange(pos_inicio_bloco, pos_inicio_bloco + comp_t, device=self.dispositivo, dtype=torch.long)
        cos_ruido, sin_ruido = calcular_cos_sin_rope(
            pos_ruido,
            self.config.head_dim,
            self.config.rope_theta,
            self.dtype,
            partial_rotary_factor=self.config.partial_rotary_factor,
        )

        for camada in self.layers:
            oculto = camada(
                oculto,
                cos_ruido,
                sin_ruido,
                cache_kv,
                pos_inicio_bloco,
            )

        return rmsnorm_dflash2(
            oculto,
            self.norm_peso,
            self.config.rms_norm_eps,
            usar_gemma_norm=self.config.use_gemma_norm,
        )

    @torch.no_grad()
    def calcular_logits(self, oculto: Tensor, peso_lm_head: Tensor) -> Tensor:
        """Projeta `oculto` `[B, L, H]` usando `lm_head.weight` `[V, H]` compartilhado do modelo alvo."""
        logits = F.linear(oculto.to(dtype=peso_lm_head.dtype), peso_lm_head)
        if self.config.output_multiplier != 1.0:
            logits = logits * float(self.config.output_multiplier)
        softcap = self.config.final_logit_softcapping
        if softcap is not None and softcap > 0.0:
            logits = torch.tanh(logits / float(softcap)) * float(softcap)
        return logits

    @torch.no_grad()
    def propor_bloco(
        self,
        ids_ancora: Tensor,
        peso_embed_tokens: Tensor,
        peso_lm_head: Tensor,
        cache_kv: CacheKVCircularDFlash2,
        *,
        tamanho_bloco: int | None = None,
        temperatura: float = 0.0,
        gerador: torch.Generator | None = None,
        target_hidden_novo: Tensor | None = None,
    ) -> ResultadoPropostaDFlash2:
        """Executa atualização incremental opcional + forward paralelo de largura `T` + seletor top-16.

        @param ids_ancora Tensor inteiro `[B]` com o token âncora na posição `cache_kv.tamanho_logico`.
        @param peso_embed_tokens Peso `embed_tokens.weight` `[V, H]` compartilhado do modelo alvo.
        @param peso_lm_head Peso `lm_head.weight` `[V, H]` compartilhado do modelo alvo.
        @param cache_kv Cache circular SWA-2048.
        @param tamanho_bloco Largura do bloco `T` (ex.: `4` ou `8`; padrão `config.block_size`).
        @param temperatura `0.0` para greedy determinístico ou `> 0.0` para amostragem com retorno de `q_t` top-16.
        @param gerador `torch.Generator` opcional para reprodutibilidade.
        @param target_hidden_novo Opcional `[B, n_acc, len(taps) * H]` para atualizar o cache antes de propor.
        @return `ResultadoPropostaDFlash2` contendo `ids_bloco` `[B, T]`, `tokens_rascunho` `[B, T-1]`,
                `indices_candidatos` `[B, T-1, 16]` e `probs_rascunho` `[B, T-1, 16] | None`.
        """
        t_bloco = self.config.block_size if tamanho_bloco is None else int(tamanho_bloco)
        if t_bloco < 2:
            raise ValueError(f"tamanho_bloco deve ser >= 2, recebido {t_bloco}.")

        if target_hidden_novo is not None:
            self.atualizar_contexto(target_hidden_novo, cache_kv)

        ancora = ids_ancora.to(device=self.dispositivo, dtype=torch.long)
        if ancora.ndim == 0:
            ancora = ancora.unsqueeze(0)
        lote = int(ancora.shape[0])

        ids_entrada = torch.full(
            (lote, t_bloco),
            self.config.mask_token_id,
            dtype=torch.long,
            device=self.dispositivo,
        )
        ids_entrada[:, 0] = ancora

        emb_ruido = F.embedding(ids_entrada.to(device=peso_embed_tokens.device), peso_embed_tokens)
        if self.config.input_embedding_scale != 1.0:
            emb_ruido = emb_ruido * float(self.config.input_embedding_scale)

        oculto_bloco = self.avancar_bloco(emb_ruido, cache_kv)
        oculto_mascaras = oculto_bloco[:, 1:, :]
        logits = self.calcular_logits(oculto_mascaras, peso_lm_head)
        sel = self.seletor_candidatos.selecionar(
            oculto_mascaras,
            logits,
            ancora,
            temperatura=temperatura,
            gerador=gerador,
        )
        ids_bloco = torch.cat((ancora.unsqueeze(1), sel.tokens_rascunho), dim=1)
        return ResultadoPropostaDFlash2(
            ids_bloco=ids_bloco,
            tokens_rascunho=sel.tokens_rascunho,
            indices_candidatos=sel.indices_candidatos,
            probs_rascunho=sel.probs_rascunho,
            escores_finais=sel.escores_finais,
            oculto_mascaras=oculto_mascaras,
        )


# ---------------------------------------------------------------------------
# Verificadores 100% Lossless (`δ = 0`): Greedy, Leviathan e Block Verification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResultadoVerificacaoDFlash2:
    """Resultado lossless da verificação de um bloco `[ancora, x_1, ..., x_gamma]` contra o alvo."""

    n_aceitos: Tensor
    tokens_bonus: Tensor
    tokens_emitidos: tuple[tuple[int, ...], ...]

    @property
    def comprimento_aceitacao_medio(self) -> float:
        """Comprimento médio de aceitação `AL = mean(n_aceitos + 1)` neste passo."""
        return float((self.n_aceitos.to(torch.float32) + 1.0).mean().item())


def _garantir_lote_verificacao(
    tokens_rascunho: Tensor,
    alvo_tensor: Tensor,
) -> tuple[Tensor, Tensor, bool]:
    """Padroniza entradas 1D/2D (`B=1`) para 2D/3D com eixo de lote explícito."""
    era_sem_lote = tokens_rascunho.ndim == 1
    if era_sem_lote:
        tokens_rascunho = tokens_rascunho.unsqueeze(0)
    if alvo_tensor.ndim == 2:
        alvo_tensor = alvo_tensor.unsqueeze(0)
    if tokens_rascunho.ndim != 2 or alvo_tensor.ndim != 3:
        raise ValueError(
            f"Formas inválidas na verificação: tokens_rascunho={tuple(tokens_rascunho.shape)}, "
            f"alvo={tuple(alvo_tensor.shape)}."
        )
    lote, gamma = tokens_rascunho.shape
    if int(alvo_tensor.shape[0]) != lote or int(alvo_tensor.shape[1]) != gamma + 1:
        raise ValueError(
            f"Esperado alvo com shape [{lote}, {gamma + 1}, V], recebido {tuple(alvo_tensor.shape)}."
        )
    return tokens_rascunho.to(torch.long), alvo_tensor, era_sem_lote


def _avaliar_q_no_token(
    tokens_rascunho: Tensor,
    probs_rascunho: Tensor,
    indices_rascunho: Tensor | None,
) -> Tensor:
    """Obtém `q_t(x_t)` de shape `[B, gamma]` a partir de `probs_rascunho` esparso top-`K` ou denso."""
    if indices_rascunho is None:
        return probs_rascunho.gather(-1, tokens_rascunho.unsqueeze(-1)).squeeze(-1)
    mascara = indices_rascunho == tokens_rascunho.unsqueeze(-1)
    return (probs_rascunho * mascara.to(probs_rascunho.dtype)).sum(dim=-1)


def _montar_residuo_normalizado(
    p_alvo_pos: Tensor,
    probs_rascunho_pos: Tensor,
    indices_rascunho_pos: Tensor | None,
    escala_alvo: float = 1.0,
) -> Tensor:
    """Calcula a distribuição residual `norm(max(escala_alvo * p_alvo - q_rascunho, 0))` em FP32."""
    residuo = p_alvo_pos.to(torch.float32) * float(escala_alvo)
    if indices_rascunho_pos is None:
        residuo = residuo - probs_rascunho_pos.to(torch.float32)
    else:
        residuo = residuo.clone()
        residuo.scatter_add_(0, indices_rascunho_pos.to(torch.long), -probs_rascunho_pos.to(torch.float32))
    residuo.clamp_min_(0.0)
    total = residuo.sum()
    if float(total.item()) > 0.0:
        return residuo / total
    p_norm = p_alvo_pos.to(torch.float32).clamp_min(0.0)
    soma_p = p_norm.sum()
    return p_norm / soma_p.clamp_min(torch.finfo(torch.float32).tiny)


def verificar_bloco_greedy_dflash2(
    tokens_rascunho: Tensor,
    logits_alvo: Tensor,
) -> ResultadoVerificacaoDFlash2:
    """Verificador greedy bit-exato (`δ = 0`) para bloco `[ancora, x_1, ..., x_gamma]`.

    @param tokens_rascunho Tensor inteiro `[B, gamma]` (ou `[gamma]`) com os `T - 1` tokens propostos.
    @param logits_alvo Tensor `[B, gamma + 1, V]` (ou `[gamma + 1, V]`) com logits do alvo em `0..gamma`.
    @return `ResultadoVerificacaoDFlash2` com `n_aceitos` em `[0, gamma]`, `tokens_bonus` e `tokens_emitidos`.
    """
    rascunhos, logits, _ = _garantir_lote_verificacao(tokens_rascunho, logits_alvo)
    lote, gamma = rascunhos.shape
    posterior = torch.argmax(logits, dim=-1)
    if gamma > 0:
        acertos = (rascunhos == posterior[:, :-1]).to(torch.int64)
        n_aceitos = acertos.cumprod(dim=-1).sum(dim=-1)
    else:
        n_aceitos = torch.zeros(lote, dtype=torch.int64, device=rascunhos.device)

    idx_lote = torch.arange(lote, device=rascunhos.device)
    tokens_bonus = posterior[idx_lote, n_aceitos]

    emitidos: list[tuple[int, ...]] = []
    for b in range(lote):
        na = int(n_aceitos[b].item())
        seq = [int(v) for v in rascunhos[b, :na].tolist()]
        seq.append(int(tokens_bonus[b].item()))
        emitidos.append(tuple(seq))

    return ResultadoVerificacaoDFlash2(
        n_aceitos=n_aceitos,
        tokens_bonus=tokens_bonus,
        tokens_emitidos=tuple(emitidos),
    )


def verificar_bloco_leviathan_dflash2(
    tokens_rascunho: Tensor,
    logits_alvo: Tensor | None,
    probs_rascunho: Tensor,
    *,
    indices_rascunho: Tensor | None = None,
    temperatura: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    probs_alvo: Tensor | None = None,
    gerador: torch.Generator | None = None,
) -> ResultadoVerificacaoDFlash2:
    """Amostragem especulativa por rejeição exata (Leviathan et al., 2023, `δ = 0`) com `q_t` esparso top-16.

    @param tokens_rascunho Tokens propostos `[B, gamma]` (ou `[gamma]`) amostrados sequencialmente de `q_t`.
    @param logits_alvo Logits do alvo `[B, gamma + 1, V]` (opcional se `probs_alvo` for fornecido).
    @param probs_rascunho Distribuições `q_t` `[B, gamma, K]` (esparsa com `indices_rascunho`) ou `[B, gamma, V]`.
    @param indices_rascunho Índices de vocabulário `[B, gamma, K]` dos candidatos top-`K` (`None` se denso).
    @param temperatura Temperatura do alvo (`> 0`).
    @param top_p Corte nucleus `top_p` do alvo em `(0, 1]`.
    @param top_k Corte `top_k` do alvo (`0` desliga).
    @param probs_alvo Distribuição alvo pré-calculada `[B, gamma + 1, V]` (opcional).
    @param gerador `torch.Generator` opcional para amostragem determinística.
    @return `ResultadoVerificacaoDFlash2` cuja distribuição marginal/conjunta é idêntica à do modelo alvo (`δ = 0`).
    """
    if probs_alvo is None:
        if logits_alvo is None:
            raise ValueError("Informe logits_alvo ou probs_alvo para verificar_bloco_leviathan_dflash2.")
        probs_alvo_t = probabilidades_amostragem(logits_alvo, temperatura, top_p=top_p, top_k=top_k)
    else:
        probs_alvo_t = probs_alvo.to(torch.float32)

    rascunhos, p_alvo, _ = _garantir_lote_verificacao(tokens_rascunho, probs_alvo_t)
    q_rasc = probs_rascunho.unsqueeze(0) if probs_rascunho.ndim == 2 else probs_rascunho
    q_rasc = q_rasc.to(device=p_alvo.device, dtype=torch.float32)
    idx_rasc = (
        indices_rascunho.unsqueeze(0)
        if (indices_rascunho is not None and indices_rascunho.ndim == 2)
        else indices_rascunho
    )
    if idx_rasc is not None:
        idx_rasc = idx_rasc.to(device=p_alvo.device, dtype=torch.long)

    lote, gamma = rascunhos.shape
    p_tok = p_alvo[:, :gamma].gather(-1, rascunhos.unsqueeze(-1)).squeeze(-1)
    q_tok = _avaliar_q_no_token(rascunhos, q_rasc, idx_rasc)
    uniformes = torch.rand((lote, gamma), dtype=torch.float32, device=p_alvo.device, generator=gerador)
    aceito_pos = (uniformes * q_tok < p_tok).to(torch.int64)
    n_aceitos = aceito_pos.cumprod(dim=-1).sum(dim=-1) if gamma > 0 else torch.zeros(
        lote, dtype=torch.int64, device=p_alvo.device
    )

    tokens_bonus_lista: list[int] = []
    emitidos: list[tuple[int, ...]] = []
    for b in range(lote):
        na = int(n_aceitos[b].item())
        if na == gamma:
            bonus_t = amostrar_de_probabilidades(p_alvo[b, gamma].unsqueeze(0), gerador=gerador)[0]
        else:
            residuo = _montar_residuo_normalizado(
                p_alvo[b, na],
                q_rasc[b, na],
                idx_rasc[b, na] if idx_rasc is not None else None,
                escala_alvo=1.0,
            )
            bonus_t = amostrar_de_probabilidades(residuo.unsqueeze(0), gerador=gerador)[0]
        bonus_id = int(bonus_t.item())
        tokens_bonus_lista.append(bonus_id)
        seq = [int(v) for v in rascunhos[b, :na].tolist()]
        seq.append(bonus_id)
        emitidos.append(tuple(seq))

    return ResultadoVerificacaoDFlash2(
        n_aceitos=n_aceitos,
        tokens_bonus=torch.tensor(tokens_bonus_lista, dtype=torch.long, device=p_alvo.device),
        tokens_emitidos=tuple(emitidos),
    )


def verificar_bloco_conjunto_dflash2(
    tokens_rascunho: Tensor,
    logits_alvo: Tensor | None,
    probs_rascunho: Tensor,
    *,
    indices_rascunho: Tensor | None = None,
    temperatura: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    probs_alvo: Tensor | None = None,
    gerador: torch.Generator | None = None,
) -> ResultadoVerificacaoDFlash2:
    """Block Verification conjunto exato (Sun et al., 2024, Algoritmo 2, `δ = 0`) sobre `q_t` esparso top-16.

    @llmdoc Implementa fielmente o Algoritmo 2 + Equações (3) e (4) de Sun et al. (arXiv:2403.10444):
            - Mantém `rho_0 = 1`, `rho_i = min(rho_{i-1} * p(X_i) / q(X_i), 1)` para `i = 1..gamma`;
            - Calcula `h_gamma = rho_gamma` e, para `i < gamma`, `h_i = S_i / (S_i + 1 - rho_i)` onde
              `S_i = sum_x max(rho_i * p_i(x) - q_i(x), 0)`;
            - Para `q_i` esparso top-`K` (`K=16`), usa a identidade exata `O(K)`:
              `S_i = rho_i * sum_x p_i(x) - sum_{k=0}^{K-1} min(rho_i * p_i(c_k), q_i(k))`;
            - Avalia TODOS os sub-blocos `i = 1..gamma` (sem interromper na primeira rejeição), escolhendo
              o maior `tau` aceito (`eta_i < h_i`), e amostra o token bônus de `p_gamma` (se `tau == gamma`)
              ou de `norm(max(rho_tau * p_tau - q_tau, 0))` (se `tau < gamma`).
            Acopla o bloco inteiro obtendo `E[AL] >= E[AL_leviathan]` com `δ = 0` exato.
    """
    if probs_alvo is None:
        if logits_alvo is None:
            raise ValueError("Informe logits_alvo ou probs_alvo para verificar_bloco_conjunto_dflash2.")
        probs_alvo_t = probabilidades_amostragem(logits_alvo, temperatura, top_p=top_p, top_k=top_k)
    else:
        probs_alvo_t = probs_alvo.to(torch.float32)

    rascunhos, p_alvo, _ = _garantir_lote_verificacao(tokens_rascunho, probs_alvo_t)
    q_rasc = probs_rascunho.unsqueeze(0) if probs_rascunho.ndim == 2 else probs_rascunho
    q_rasc = q_rasc.to(device=p_alvo.device, dtype=torch.float32)
    idx_rasc = (
        indices_rascunho.unsqueeze(0)
        if (indices_rascunho is not None and indices_rascunho.ndim == 2)
        else indices_rascunho
    )
    if idx_rasc is not None:
        idx_rasc = idx_rasc.to(device=p_alvo.device, dtype=torch.long)

    lote, gamma = rascunhos.shape
    p_tok = p_alvo[:, :gamma].gather(-1, rascunhos.unsqueeze(-1)).squeeze(-1)
    q_tok = _avaliar_q_no_token(rascunhos, q_rasc, idx_rasc)
    etas = torch.rand((lote, gamma), dtype=torch.float32, device=p_alvo.device, generator=gerador)

    n_aceitos_lista: list[int] = []
    tokens_bonus_lista: list[int] = []
    emitidos: list[tuple[int, ...]] = []

    for b in range(lote):
        tau = 0
        rhos = [1.0] * (gamma + 1)
        for i in range(1, gamma + 1):
            p_val = float(p_tok[b, i - 1].item())
            q_val = float(q_tok[b, i - 1].item())
            rho_ant = rhos[i - 1]
            if q_val > 0.0:
                rho_i = min(rho_ant * (p_val / q_val), 1.0)
            else:
                rho_i = 1.0 if (rho_ant * p_val) > 0.0 else 0.0
            rhos[i] = rho_i

            if i == gamma:
                h_i = rho_i
            else:
                if idx_rasc is not None:
                    p_cand = p_alvo[b, i].gather(0, idx_rasc[b, i])
                    q_cand = q_rasc[b, i]
                    soma_p = float(p_alvo[b, i].sum().item())
                    overlap = float(torch.minimum(rho_i * p_cand, q_cand).sum().item())
                    s_i = max(rho_i * soma_p - overlap, 0.0)
                else:
                    s_i = float(torch.clamp(rho_i * p_alvo[b, i] - q_rasc[b, i], min=0.0).sum().item())
                denom = s_i + (1.0 - rho_i)
                h_i = (s_i / denom) if denom > 0.0 else 0.0

            if float(etas[b, i - 1].item()) < h_i:
                tau = i

        n_aceitos_lista.append(tau)
        if tau == gamma:
            bonus_t = amostrar_de_probabilidades(p_alvo[b, gamma].unsqueeze(0), gerador=gerador)[0]
        else:
            residuo = _montar_residuo_normalizado(
                p_alvo[b, tau],
                q_rasc[b, tau],
                idx_rasc[b, tau] if idx_rasc is not None else None,
                escala_alvo=rhos[tau],
            )
            bonus_t = amostrar_de_probabilidades(residuo.unsqueeze(0), gerador=gerador)[0]

        bonus_id = int(bonus_t.item())
        tokens_bonus_lista.append(bonus_id)
        seq = [int(v) for v in rascunhos[b, :tau].tolist()]
        seq.append(bonus_id)
        emitidos.append(tuple(seq))

    return ResultadoVerificacaoDFlash2(
        n_aceitos=torch.tensor(n_aceitos_lista, dtype=torch.int64, device=p_alvo.device),
        tokens_bonus=torch.tensor(tokens_bonus_lista, dtype=torch.long, device=p_alvo.device),
        tokens_emitidos=tuple(emitidos),
    )


def resolver_verificador_dflash2(valor: str | None = None) -> str:
    """Resolve e valida o verificador lossless DFlash2 (`bloco` Sun et al. ou `leviathan`, `δ = 0`).

    @param valor Valor explícito; quando `None`, lê `MK_DFLASH2_VERIFICADOR` (padrão `"bloco"`).
    @return `"bloco"` ou `"leviathan"`.
    @throws ValueError Se o valor informado não estiver em `VERIFICADORES_DFLASH2_VALIDOS`.
    @llmdoc Fail-loud na configuração para impedir fallback silencioso em A/B ou produção.
    """
    bruto = os.environ.get("MK_DFLASH2_VERIFICADOR", "bloco") if valor is None else valor
    norm = str(bruto).strip().lower()
    if norm not in VERIFICADORES_DFLASH2_VALIDOS:
        raise ValueError(
            f"MK_DFLASH2_VERIFICADOR inválido: {bruto!r}. "
            f"Valores aceitos: {', '.join(VERIFICADORES_DFLASH2_VALIDOS)}."
        )
    return norm


def verificar_bloco_dflash2(
    tokens_rascunho: Tensor,
    logits_alvo: Tensor,
    probs_rascunho: Tensor | None = None,
    *,
    indices_rascunho: Tensor | None = None,
    temperatura: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    verificador: str | None = None,
    gerador: torch.Generator | None = None,
) -> ResultadoVerificacaoDFlash2:
    """Despacha a verificação 100% lossless (`δ = 0`) de um bloco DFlash2 (`greedy`, `bloco` ou `leviathan`).

    @param tokens_rascunho Tokens propostos `[B, gamma]` ou `[gamma]` (`gamma = T - 1`).
    @param logits_alvo Logits do modelo alvo `[B, gamma + 1, V]` ou `[gamma + 1, V]`.
    @param probs_rascunho Distribuição `q_t` `[B, gamma, K]` (obrigatória quando `temperatura > 0` e `top_p > 0`).
    @param indices_rascunho Índices top-`K` `[B, gamma, K]` correspondentes a `probs_rascunho`.
    @param temperatura Temperatura da requisição (`<= 0` usa greedy).
    @param top_p Nucleus sampling (`<= 0` usa greedy).
    @param top_k Limite `top_k` (`0` desabilitado).
    @param min_p Piso relativo `min_p` em `[0, 1)`.
    @param verificador `"bloco"` (Sun et al., padrão) ou `"leviathan"` (Leviathan et al.).
    @param gerador `torch.Generator` opcional para amostragem determinística.
    @return `ResultadoVerificacaoDFlash2` com `n_aceitos`, `tokens_bonus` e `tokens_emitidos`.
    @llmdoc Ponto único compartilhado por `MotorQwen4MI300` e `MotorStandaloneMI300` garantindo `δ = 0`.
    """
    if temperatura <= 0.0 or top_p <= 0.0:
        return verificar_bloco_greedy_dflash2(tokens_rascunho, logits_alvo)
    if probs_rascunho is None:
        raise ValueError("probs_rascunho é obrigatório quando temperatura > 0 e top_p > 0.")
    modo = resolver_verificador_dflash2(verificador)
    probs_alvo = probabilidades_amostragem(
        logits_alvo,
        float(temperatura),
        top_p=float(top_p),
        top_k=int(top_k),
        min_p=float(min_p),
    )
    if modo == "bloco":
        return verificar_bloco_conjunto_dflash2(
            tokens_rascunho,
            None,
            probs_rascunho,
            indices_rascunho=indices_rascunho,
            probs_alvo=probs_alvo,
            gerador=gerador,
        )
    return verificar_bloco_leviathan_dflash2(
        tokens_rascunho,
        None,
        probs_rascunho,
        indices_rascunho=indices_rascunho,
        probs_alvo=probs_alvo,
        gerador=gerador,
    )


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
            f"Modelo DFlash2 desconhecido: {modelo!r}. Esperado 'qwen4' ou 'flash'."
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
                f"Checkpoint DFlash2 explícito ausente ou incompleto (requer config.json e model.safetensors) "
                f"para {modelo!r}: {p_exp}"
            )
        return p_exp

    bruto_env = os.environ.get(var_env, "").strip()
    if bruto_env:
        p_env = Path(bruto_env)
        if not _eh_ckpt_completo(p_env):
            raise FileNotFoundError(
                f"Checkpoint DFlash2 definido em {var_env} ausente ou incompleto "
                f"(requer config.json e model.safetensors): {p_env}"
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
        f"Nenhum checkpoint DFlash2 completo (config.json + model.safetensors) encontrado para {modelo!r} "
        f"({var_env} não definida; candidatos verificados em ordem: {lista})."
    )


def resolver_caminho_so_dflash2(
    *,
    pasta_core: str | Path | None = None,
    caminho_so: str | Path | None = None,
) -> Path:
    """Resolve o caminho de `dflash2_draft.so` seguindo a precedência oficial (fail-loud se ausente).

    @param pasta_core Diretório de build core opcional (`pasta_core / "dflash2_draft.so"`).
    @param caminho_so Caminho explícito opcional (prioridade máxima quando fornecido).
    @return `Path` existente de `dflash2_draft.so`.
    @llmdoc Precedência oficial:
            1) `caminho_so` explícito;
            2) variável de ambiente `MK_DFLASH2_SO`;
            3) `pasta_core / "dflash2_draft.so"`;
            4) `CAMINHO_SO_DFLASH2_PADRAO` (`<REDLINE_BUILD_DIR>/dflash2_draft.so` ou `./build/gfx942/dflash2_draft.so`).
    """
    tentados: list[Path] = []
    if caminho_so is not None:
        p = Path(caminho_so)
        if not p.is_file():
            raise FileNotFoundError(f"Biblioteca DFlash2 HIP não encontrada em caminho_so={p}.")
        return p

    env_so = os.environ.get("MK_DFLASH2_SO", "").strip()
    if env_so:
        p_env = Path(env_so)
        if not p_env.is_file():
            raise FileNotFoundError(f"Biblioteca DFlash2 HIP não encontrada em MK_DFLASH2_SO={p_env}.")
        return p_env

    if pasta_core is not None:
        p_core = Path(pasta_core) / "dflash2_draft.so"
        tentados.append(p_core)
        if p_core.is_file():
            return p_core

    tentados.append(CAMINHO_SO_DFLASH2_PADRAO)
    if CAMINHO_SO_DFLASH2_PADRAO.is_file():
        return CAMINHO_SO_DFLASH2_PADRAO

    lista = ", ".join(str(x) for x in tentados)
    raise FileNotFoundError(
        f"Biblioteca nativa dflash2_draft.so não encontrada. Caminhos verificados (além de MK_DFLASH2_SO): {lista}."
    )


def configurar_assinaturas_dflash2_hip(
    lib: Any,
    *,
    aceitar_abi_legada: bool = False,
) -> Any:
    """Valida ABI v6 (`mk_dflash2_abi_versao() == 6`) e os 18 símbolos antes de configurar `argtypes`/`restype`.

    @param lib Objeto `ctypes.CDLL` (ou biblioteca compatível) carregado de `dflash2_draft.so`.
    @param aceitar_abi_legada Quando `True`, permite configurar bibliotecas `v1..v5` retrocompatíveis.
    @return O próprio objeto `lib` configurado.
    @throws RuntimeError Se `mk_dflash2_abi_versao` estiver ausente, retornar versão incompatível com
            `ABI_VERSAO_DFLASH2_HIP` (`6`) ou se algum símbolo exigido pela versão faltar.
    @llmdoc Cada assinatura espelha rigorosamente os `extern "C"` de `kernels/gfx942/dflash2_draft.hip`
            (ABI v6, preservando 100% dos 18 símbolos `v1..v6`).
    """
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    cf = ctypes.c_float
    cu32 = ctypes.c_uint32
    eh_cdll = isinstance(lib, ctypes.CDLL)

    mapa_simbolos_por_versao: dict[int, tuple[str, ...]] = {
        1: SIMBOLOS_ABI_DFLASH2_HIP_V1,
        2: SIMBOLOS_ABI_DFLASH2_HIP_V2,
        3: SIMBOLOS_ABI_DFLASH2_HIP_V3,
        4: SIMBOLOS_ABI_DFLASH2_HIP_V4,
        5: SIMBOLOS_ABI_DFLASH2_HIP_V5,
        6: SIMBOLOS_ABI_DFLASH2_HIP_V6,
    }

    faltando_alvo = [simb for simb in SIMBOLOS_ABI_DFLASH2_HIP_V6 if not hasattr(lib, simb)]
    if not hasattr(lib, "mk_dflash2_abi_versao"):
        raise RuntimeError(
            f"Biblioteca DFlash2 HIP incompatível: símbolo obrigatório 'mk_dflash2_abi_versao' ausente "
            f"(versão ABI esperada {ABI_VERSAO_DFLASH2_HIP}; "
            f"símbolos ABI v{ABI_VERSAO_DFLASH2_HIP} ausentes: {faltando_alvo})."
        )

    fn_abi = getattr(lib, "mk_dflash2_abi_versao")
    if eh_cdll or hasattr(fn_abi, "argtypes"):
        fn_abi.argtypes = []
        fn_abi.restype = cu32

    versao = int(fn_abi())
    if aceitar_abi_legada:
        if versao not in mapa_simbolos_por_versao:
            raise RuntimeError(
                f"Versão ABI incompatível na biblioteca DFlash2 HIP: obtida {versao}, "
                f"suportadas 1..{ABI_VERSAO_DFLASH2_HIP}."
            )
        simbolos_exigidos = mapa_simbolos_por_versao[versao]
    else:
        if versao != ABI_VERSAO_DFLASH2_HIP:
            detalhe_faltando = (
                f"; símbolos ABI v{ABI_VERSAO_DFLASH2_HIP} ausentes: {faltando_alvo}"
                if faltando_alvo
                else ""
            )
            raise RuntimeError(
                f"Versão ABI incompatível na biblioteca DFlash2 HIP: obtida {versao}, "
                f"esperada {ABI_VERSAO_DFLASH2_HIP}{detalhe_faltando}."
            )
        simbolos_exigidos = SIMBOLOS_ABI_DFLASH2_HIP_V6

    faltando = [simb for simb in simbolos_exigidos if not hasattr(lib, simb)]
    if faltando:
        raise RuntimeError(
            f"Biblioteca DFlash2 HIP incompleta (versão ABI {versao}; "
            f"símbolos ABI v{versao} ausentes): {faltando}."
        )

    todas_assinaturas: dict[str, tuple[list[Any], Any]] = {
        "mk_dflash2_abi_versao": ([], cu32),
        "mk_dflash2_extrair_hc_mean_bf16": ([vp, vp, ci, ci, ci, ci, ci, vp], ci),
        "mk_dflash2_copiar_tap_bf16": ([vp, vp, ci, ci, ci, ci, vp], ci),
        "mk_dflash2_rmsnorm_bf16": ([vp, vp, vp, ci, ci, cf, vp], ci),
        "mk_dflash2_conv_pre_bf16": ([vp, vp, vp, vp, ci, ci, ci, vp], ci),
        "mk_dflash2_conv_pos_add_rmsnorm_bf16": ([vp, vp, vp, vp, vp, vp, ci, ci, ci, cf, vp], ci),
        "mk_dflash2_kv_ctx_norm_rope_scatter_dev_bf16": (
            [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, cf, cf, vp],
            ci,
        ),
        "mk_dflash2_qkv_norm_rope_dev_bf16": (
            [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, cf, cf, vp],
            ci,
        ),
        "mk_dflash2_attn_swa_dev_bf16": (
            [vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, ci, ci, cf, vp],
            ci,
        ),
        "mk_dflash2_attn_swa_splitkv_dev_bf16": (
            [vp] * 10 + [ci] * 9 + [cf, vp],
            ci,
        ),
        "mk_dflash2_swiglu_bf16": ([vp, vp, ci, ci, vp], ci),
        "mk_dflash2_topk16_bf16": ([vp, vp, vp, vp, ci, ci, vp], ci),
        "mk_dflash2_seletor_walk_dev": (
            [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, vp],
            ci,
        ),
        "mk_dflash2_preparar_entrada_bloco_dev": (
            [vp, vp, vp, vp, ci, ci, ci, ci, ci, cf, vp],
            ci,
        ),
        "mk_dflash2_gemm_skinny_bf16": ([vp, vp, vp, ci, ci, ci, vp], ci),
        "mk_dflash2_gemm_gate_up_swiglu_bf16": ([vp, vp, vp, ci, ci, ci, vp], ci),
        "mk_dflash2_lm_head_topk16_bf16": (
            [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, cf, cf, vp],
            ci,
        ),
        "mk_dflash2_lm_head_poda2_topk16_bf16": (
            [vp] * 14 + [ci] * 6 + [cf, cf, vp],
            ci,
        ),
        "mk_dflash2_verificar_bloco_dev": (
            [vp] * 22 + [ci, ci, ci, ci, ci, vp],
            ci,
        ),
        "mk_dflash2_verificar_greedy_dev": (
            [vp] * 10 + [ci, ci, ci, vp],
            ci,
        ),
        "mk_dflash2_empacotar_d2h_dev": (
            [vp] * 6 + [ci, ci, vp],
            ci,
        ),
    }

    for nome in simbolos_exigidos:
        argtypes, restype = todas_assinaturas[nome]
        fn = getattr(lib, nome)
        if eh_cdll or hasattr(fn, "argtypes"):
            fn.argtypes = argtypes
            fn.restype = restype
    return lib


def carregar_biblioteca_dflash2_hip(
    *,
    pasta_core: str | Path | None = None,
    caminho_so: str | Path | None = None,
    lib_hip: Any | None = None,
) -> tuple[Any, Path | None]:
    """Carrega e valida `dflash2_draft.so` (ABI v6, `mk_dflash2_abi_versao() == 6`).

    @param pasta_core Diretório de build core opcional.
    @param caminho_so Caminho explícito de `dflash2_draft.so` (opcional).
    @param lib_hip Biblioteca já carregada ou mock injetado para testes CPU (opcional).
    @return Tupla `(lib, caminho_resolvido)`.
    @llmdoc Encaminha `pasta_core`/`caminho_so` para `resolver_caminho_so_dflash2` e valida os 18 símbolos ABI v6.
    """
    if lib_hip is not None:
        configurar_assinaturas_dflash2_hip(lib_hip)
        versao = int(lib_hip.mk_dflash2_abi_versao())
        if versao != ABI_VERSAO_DFLASH2_HIP:
            raise RuntimeError(
                f"Versão ABI incompatível em lib_hip: obtida {versao}, esperada {ABI_VERSAO_DFLASH2_HIP}."
            )
        return lib_hip, None

    caminho = resolver_caminho_so_dflash2(pasta_core=pasta_core, caminho_so=caminho_so)
    lib = ctypes.CDLL(str(caminho))
    configurar_assinaturas_dflash2_hip(lib)
    versao = int(lib.mk_dflash2_abi_versao())
    if versao != ABI_VERSAO_DFLASH2_HIP:
        raise RuntimeError(
            f"Versão ABI incompatível em {caminho}: obtida {versao}, esperada {ABI_VERSAO_DFLASH2_HIP}."
        )
    return lib, caminho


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
    @llmdoc Tensores criados sob `torch.inference_mode()` levantam `RuntimeError` ao acessar `._version`,
            e mutações in-place dentro de `inference_mode()` não são detectáveis por `_version`. Por isso,
            este helper devolve `versao=None` sem falhar no bind/replay, e o despacho `poda2` exige
            `versao is not None` (mesma política conservadora de `_versao_tensor_segura` em `prefill_mi300.py`).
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
    @llmdoc Mantém todas as ops PyTorch (`fill_`, `copy_`, `torch.mm` e alocações temporárias)
            alinhadas à mesma stream `s_ptr` passada aos kernels HIP, com fallback seguro em CPU/mocks
            quando `ExternalStream` não existir ou não houver contexto CUDA/HIP ativo.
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
    gate_up: Tensor
    mlp_mid: Tensor
    oculto_mascaras: Tensor
    logits: Tensor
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
    normed_mascaras_b1: Tensor | None = None
    # Scratch Split-KV da atenção SWA-2048 MFMA (ABI v5, ~2–4 MiB por bucket)
    attn_split_o: Tensor | None = None
    attn_split_ml: Tensor | None = None
    attn_max_splits: int = 1
    # Scratch CABECA-PODA (`poda2` INT8 exata Top-16, ABI v6, ~1–2,2 MiB para `n_mask <= 16`)
    lm_poda_tile_sup: Tensor | None = None
    lm_poda_blk_ltop16: Tensor | None = None
    lm_poda_cand_tiles: Tensor | None = None
    lm_poda_cand_cnt: Tensor | None = None
    lm_poda_cap_tiles: int = 0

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
    """Motor de inferência HIP + HIP Graph 100% capturável para o drafter **DFlash2** na MI300X (`gfx942`).

    @llmdoc Empacota os pesos BF16 do checkpoint para o menor número possível de GEMMs por camada
            (`w_qkv`, `w_kv_ctx` como fatia contígua sem duplicação, `w_gate_up`), mantém o pool circular
            KV SWA-2048 `[num_camadas, max_vagas, W=2048, n_kv, 128]` e pré-aloca buffers estáticos fora
            de `torch.inference_mode()` para captura e replay de `torch.cuda.CUDAGraph` por `(B, T)`.
            100% pt-BR, zero ATOM/aiter/SHA gate, zero sincronização de host no passo de rascunho.
    """

    def __init__(
        self,
        config: ConfigDFlash2,
        pesos: Mapping[str, Tensor],
        *,
        max_vagas: int = 8,
        max_taps_passo: int | None = None,
        dispositivo: str | torch.device = "cuda:0",
        pasta_core: str | Path | None = None,
        caminho_so: str | Path | None = None,
        lib_hip: Any | None = None,
        peso_embed_tokens: Tensor | None = None,
        peso_lm_head: Tensor | None = None,
        poda2_pesos: Mapping[str, Any] | None = None,
        fabrica_grafo: Callable[[], Any] | None = None,
    ) -> None:
        self._validar_config_hip(config)
        if max_vagas <= 0:
            raise ValueError(f"max_vagas deve ser positivo, recebido {max_vagas}.")

        self.config = config
        self.dispositivo = torch.device(dispositivo)
        self.dtype = torch.bfloat16
        self.max_vagas = int(max_vagas)
        self.max_taps_passo = int(config.block_size if max_taps_passo is None else max_taps_passo)
        if self.max_taps_passo <= 0:
            raise ValueError(f"max_taps_passo deve ser positivo, recebido {self.max_taps_passo}.")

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

        self.lib_hip, self.caminho_so = carregar_biblioteca_dflash2_hip(
            pasta_core=pasta_core,
            caminho_so=caminho_so,
            lib_hip=lib_hip,
        )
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
                raise ValueError("Forneça peso_embed_tokens e peso_lm_head juntos (ou omita ambos).")
            self.vincular_tabelas_alvo(peso_embed_tokens, peso_lm_head)
        if poda2_pesos is not None:
            self._vincular_poda2_de_dict(poda2_pesos)

    @staticmethod
    def _validar_config_hip(config: ConfigDFlash2) -> None:
        if config.head_dim != 128:
            raise ValueError(f"ABI v1 DFlash2 HIP exige head_dim=128, recebido {config.head_dim}.")
        if config.hidden_size % 16 != 0:
            raise ValueError(f"ABI v1 DFlash2 HIP exige hidden_size múltiplo de 16, recebido {config.hidden_size}.")
        if config.intermediate_size % 16 != 0:
            raise ValueError(
                f"ABI v1 DFlash2 HIP exige intermediate_size múltiplo de 16, recebido {config.intermediate_size}."
            )
        if config.conv_kernel_size != 2 or config.conv_group_size != 16:
            raise ValueError(
                f"ABI v1 DFlash2 HIP exige conv (k=2, g=16), recebido k={config.conv_kernel_size}, "
                f"g={config.conv_group_size}."
            )
        if config.selector_rank != 256 or config.selector_top_k != 16:
            raise ValueError(
                f"ABI v1 DFlash2 HIP exige seletor (rank=256, top_k=16), recebido rank={config.selector_rank}, "
                f"top_k={config.selector_top_k}."
            )
        if config.attention_bias:
            raise ValueError("ABI v1 DFlash2 HIP não suporta attention_bias=True.")
        if config.use_gemma_norm:
            raise ValueError("ABI v1 DFlash2 HIP não suporta use_gemma_norm=True.")
        if abs(config.partial_rotary_factor - 1.0) > 1e-6 or not config.rope_is_neox_style:
            raise ValueError("ABI v1 DFlash2 HIP exige RoPE NeoX completo (partial_rotary_factor=1.0).")

    def _mover_bf16(self, tensor: Tensor, shape_esperado: tuple[int, ...], nome: str) -> Tensor:
        if tuple(tensor.shape) != shape_esperado:
            raise ValueError(f"Shape divergente para {nome!r}: esperado {shape_esperado}, obtido {tuple(tensor.shape)}.")
        return tensor.detach().to(device=self.dispositivo, dtype=self.dtype).contiguous()

    def _empacotar_pesos(self, pesos: Mapping[str, Tensor]) -> None:
        esperados = self.config.tensores_esperados()
        faltando = sorted(set(esperados.keys()) - set(pesos.keys()))
        if faltando:
            raise ValueError(f"Pesos ausentes ao empacotar MotorRascunhoDFlash2HIP: {faltando[:10]}.")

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
        pasta_core: str | Path | None = None,
        caminho_so: str | Path | None = None,
        lib_hip: Any | None = None,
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
            pasta_core=pasta_core,
            caminho_so=caminho_so,
            lib_hip=lib_hip,
            peso_embed_tokens=peso_embed_tokens,
            peso_lm_head=peso_lm_head,
            poda2_pesos=poda2_pesos,
            fabrica_grafo=fabrica_grafo,
        )

    @classmethod
    def de_modelo_referencia(
        cls,
        modelo_ref: ModeloRascunhoDFlash2,
        *,
        max_vagas: int = 8,
        max_taps_passo: int | None = None,
        dispositivo: str | torch.device | None = None,
        pasta_core: str | Path | None = None,
        caminho_so: str | Path | None = None,
        lib_hip: Any | None = None,
        peso_embed_tokens: Tensor | None = None,
        peso_lm_head: Tensor | None = None,
        poda2_pesos: Mapping[str, Any] | None = None,
        fabrica_grafo: Callable[[], Any] | None = None,
    ) -> MotorRascunhoDFlash2HIP:
        """Constrói `MotorRascunhoDFlash2HIP` a partir de um `ModeloRascunhoDFlash2` já carregado."""
        pesos: dict[str, Tensor] = {
            "fc.weight": modelo_ref.fc.weight,
            "hidden_norm.weight": modelo_ref.hidden_norm_peso,
            "norm.weight": modelo_ref.norm_peso,
            "candidate_selector.hidden_projection.weight": modelo_ref.seletor_candidatos.hidden_projection.weight,
            "candidate_selector.predecessor_codebook": modelo_ref.seletor_candidatos.predecessor_codebook,
            "candidate_selector.successor_codebook": modelo_ref.seletor_candidatos.successor_codebook,
        }
        for i, camada in enumerate(modelo_ref.layers):
            p = f"layers.{i}"
            pesos[f"{p}.input_layernorm.weight"] = camada.input_layernorm_peso
            pesos[f"{p}.post_attention_layernorm.weight"] = camada.post_attention_layernorm_peso
            pesos[f"{p}.attention_conv.base_kernel"] = camada.attention_conv.base_kernel
            pesos[f"{p}.attention_conv.kernel_projection.weight"] = camada.attention_conv.kernel_projection.weight
            pesos[f"{p}.mlp_conv.base_kernel"] = camada.mlp_conv.base_kernel
            pesos[f"{p}.mlp_conv.kernel_projection.weight"] = camada.mlp_conv.kernel_projection.weight
            pesos[f"{p}.self_attn.q_proj.weight"] = camada.self_attn.q_proj.weight
            pesos[f"{p}.self_attn.k_proj.weight"] = camada.self_attn.k_proj.weight
            pesos[f"{p}.self_attn.v_proj.weight"] = camada.self_attn.v_proj.weight
            pesos[f"{p}.self_attn.o_proj.weight"] = camada.self_attn.o_proj.weight
            pesos[f"{p}.self_attn.q_norm.weight"] = camada.self_attn.q_norm_peso
            pesos[f"{p}.self_attn.k_norm.weight"] = camada.self_attn.k_norm_peso
            pesos[f"{p}.mlp.gate_proj.weight"] = camada.mlp.gate_proj.weight
            pesos[f"{p}.mlp.up_proj.weight"] = camada.mlp.up_proj.weight
            pesos[f"{p}.mlp.down_proj.weight"] = camada.mlp.down_proj.weight

        disp = modelo_ref.dispositivo if dispositivo is None else dispositivo
        return cls(
            modelo_ref.config,
            pesos,
            max_vagas=max_vagas,
            max_taps_passo=max_taps_passo,
            dispositivo=disp,
            pasta_core=pasta_core,
            caminho_so=caminho_so,
            lib_hip=lib_hip,
            peso_embed_tokens=peso_embed_tokens,
            peso_lm_head=peso_lm_head,
            poda2_pesos=poda2_pesos,
            fabrica_grafo=fabrica_grafo,
        )

    @property
    def poda2_vinculado(self) -> tuple[Tensor, Tensor, Tensor, int] | None:
        """Retorna `(w_q8, w_escala, w_cota, layout_q8)` vinculados para `CABECA-PODA`, ou `None`."""
        if (
            self._poda2_w_q8 is None
            or self._poda2_w_escala is None
            or self._poda2_w_cota is None
            or self._poda2_layout_q8 is None
        ):
            return None
        return (self._poda2_w_q8, self._poda2_w_escala, self._poda2_w_cota, int(self._poda2_layout_q8))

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
                "poda2_pesos deve conter w_q8/q8, w_escala/escala e w_cota/cota (nenhum ausente)."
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
                    f"Não foi possível inferir layout_q8 para H={self.H}, shape={tuple(w_q8.shape)}, dtype={w_q8.dtype}."
                )
        else:
            layout_ef = int(layout_q8)
            if layout_ef not in (0, 1):
                raise ValueError(f"layout_q8 deve ser 0 ou 1, recebido {layout_ef}.")

        if layout_ef == 1:
            if self.H != 2560 or (self.V % 16) != 0:
                raise ValueError(
                    f"layout_q8=1 (Flash-Next empacotado) exige H=2560 e V múltiplo de 16; recebido H={self.H}, V={self.V}."
                )
            if tuple(w_q8.shape) != (self.V * self.H,) or w_q8.dtype != torch.uint8:
                raise ValueError(
                    f"w_q8 (layout_q8=1) deve ter shape {(self.V * self.H,)} e dtype uint8; "
                    f"recebido shape={tuple(w_q8.shape)}, dtype={w_q8.dtype}."
                )
        else:
            if self.H != 2048:
                raise ValueError(f"layout_q8=0 (Qwen4 row-major) exige H=2048; recebido H={self.H}.")
            if tuple(w_q8.shape) != (self.V, self.H) or w_q8.dtype != torch.int8:
                raise ValueError(
                    f"w_q8 (layout_q8=0) deve ter shape {(self.V, self.H)} e dtype int8; "
                    f"recebido shape={tuple(w_q8.shape)}, dtype={w_q8.dtype}."
                )

        for nome, t in (("w_escala", w_escala), ("w_cota", w_cota)):
            if tuple(t.shape) != (self.V,) or t.dtype != torch.float32:
                raise ValueError(
                    f"{nome} deve ter shape {(self.V,)} e dtype float32; recebido shape={tuple(t.shape)}, dtype={t.dtype}."
                )
        for nome, t in (("w_q8", w_q8), ("w_escala", w_escala), ("w_cota", w_cota)):
            if t.device != self.dispositivo:
                raise ValueError(f"{nome} está em {t.device}, esperado {self.dispositivo}.")
            if not t.is_contiguous():
                raise ValueError(f"{nome} deve ser contíguo na memória para captura em HIP Graph.")

        if peso_lm_head_ref is not None:
            if (
                tuple(peso_lm_head_ref.shape) != (self.V, self.H)
                or peso_lm_head_ref.dtype != self.dtype
                or peso_lm_head_ref.device != self.dispositivo
                or not peso_lm_head_ref.is_contiguous()
            ):
                raise ValueError(
                    f"peso_lm_head_ref inválido: esperado shape {(self.V, self.H)}, dtype {self.dtype}, "
                    f"device {self.dispositivo} e contíguo; recebido shape={tuple(peso_lm_head_ref.shape)}, "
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

    def desvincular_poda2_lm_head(self) -> None:
        """Desvincula a `CABECA-PODA` INT8 ativa e limpa grafos capturados, voltando ao `lm_head` BF16 denso.

        @return None
        @llmdoc Garante que desligar `_usar_lm_head_poda2` / `_flash_hipgraph_poda2` em um motor injetado
                que já possuía `poda2` vinculada efetivamente remove o cache e invalida os HIP Graphs antigos.
        """
        tinha_poda2 = self._poda2_w_q8 is not None or self._poda2_lm_head_obj is not None
        self._poda2_w_q8 = None
        self._poda2_w_escala = None
        self._poda2_w_cota = None
        self._poda2_layout_q8 = None
        self._poda2_lm_head_obj = None
        self._poda2_lm_head_id = None
        if tinha_poda2:
            self._grafos_capturados.clear()
            self._ptrs_tabelas_capturadas.clear()

    def vincular_tabelas_alvo(self, peso_embed_tokens: Tensor, peso_lm_head: Tensor) -> None:
        """Vincula e valida `embed_tokens` e `lm_head` compartilhados do modelo alvo (`[V, H]` BF16 contíguos).

        @llmdoc Suporta ambas as ordens (`poda2 -> tabelas` e `tabelas -> poda2`). Se `poda2` já estava
                associada a outro tensor `lm_head` ou a versão in-place `_version` mudou, invalida `poda2`
                e limpa os grafos HIP capturados (A1/A2/A6).
        """
        for nome, t in (("peso_embed_tokens", peso_embed_tokens), ("peso_lm_head", peso_lm_head)):
            if tuple(t.shape) != (self.V, self.H):
                raise ValueError(f"{nome} deve ter shape {(self.V, self.H)}, recebido {tuple(t.shape)}.")
            if t.dtype != self.dtype:
                raise ValueError(f"{nome} deve ser {self.dtype}, recebido {t.dtype}.")
            if t.device != self.dispositivo:
                raise ValueError(f"{nome} está em {t.device}, esperado {self.dispositivo}.")
            if not t.is_contiguous():
                raise ValueError(f"{nome} deve ser contíguo na memória para captura em HIP Graph.")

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
            raise ValueError("CABECA-PODA DFlash2: w_escala ou w_cota contém valores não finitos.")
        if not bool((w_escala >= 0).all()) or not bool((w_cota >= 0).all()):
            raise ValueError("CABECA-PODA DFlash2: w_escala ou w_cota contém valores negativos.")

        n_am = min(int(self.V), 64)
        passo = max(1, (int(self.V) - 1) // max(1, n_am - 1))
        linhas = sorted({min(int(self.V) - 1, i * passo) for i in range(n_am)} | {0, int(self.V) - 1})
        idx_dev = torch.tensor(linhas, dtype=torch.long, device=self.dispositivo)

        w_sub = peso_lm_head.index_select(0, idx_dev).detach().to(torch.float64)
        if not bool(torch.isfinite(w_sub).all()):
            raise ValueError("CABECA-PODA DFlash2: peso_lm_head contém valor não finito.")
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
            raise ValueError("CABECA-PODA DFlash2: w_escala incompatível com peso_lm_head vinculado.")
        erro_l2 = (w_sub - s_sub[:, None] * q_sub).norm(dim=1)
        if not bool((erro_l2 <= c_sub * (1.0 + 1e-5) + 1e-12).all()):
            raise ValueError("CABECA-PODA DFlash2: w_cota viola limite L2 do erro contra peso_lm_head vinculado.")

    def bytes_cache_kv(self) -> int:
        """Retorna o total de bytes ocupados pelo pool circular KV SWA-2048 (`k_cache + v_cache`)."""
        return int(self.k_cache.numel() * self.k_cache.element_size() + self.v_cache.numel() * self.v_cache.element_size())

    def tamanho_logico_vaga(self, slot_id: int) -> int:
        """Retorna a posição lógica registrada para `slot_id`."""
        self._validar_slot_id(slot_id)
        return self._tamanhos_logicos[slot_id]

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
            raise ValueError(f"slot_id ({slot_id}) fora de [0, {self.max_vagas}).")

    @staticmethod
    def _checar_rc(nome: str, rc: int) -> None:
        if int(rc) != 0:
            raise RuntimeError(f"Kernel HIP {nome} falhou com código de retorno {int(rc)}.")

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
                f"entrada_hc e taps_cat devem ser 2D; recebidos {tuple(entrada_hc.shape)} e {tuple(taps_cat.shape)}."
            )
        n_toks = int(entrada_hc.shape[0])
        if int(entrada_hc.shape[1]) != hc_ramos * self.H:
            raise ValueError(
                f"Largura de entrada_hc ({entrada_hc.shape[1]}) difere de hc_ramos*H ({hc_ramos * self.H})."
            )
        stride_saida = int(taps_cat.shape[1])
        col_offset = int(indice_tap) * self.H
        if int(taps_cat.shape[0]) < n_toks or col_offset < 0 or col_offset + self.H > stride_saida:
            raise ValueError(
                f"taps_cat {tuple(taps_cat.shape)} incompatível com N={n_toks}, indice_tap={indice_tap}, H={self.H}."
            )
        if not (entrada_hc.is_contiguous() and taps_cat.is_contiguous()):
            raise ValueError("entrada_hc e taps_cat devem ser contíguos.")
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
                f"entrada_tap e taps_cat devem ser 2D; recebidos {tuple(entrada_tap.shape)} e {tuple(taps_cat.shape)}."
            )
        n_toks = int(entrada_tap.shape[0])
        if int(entrada_tap.shape[1]) != self.H:
            raise ValueError(f"Largura de entrada_tap ({entrada_tap.shape[1]}) difere de H ({self.H}).")
        stride_saida = int(taps_cat.shape[1])
        col_offset = int(indice_tap) * self.H
        if int(taps_cat.shape[0]) < n_toks or col_offset < 0 or col_offset + self.H > stride_saida:
            raise ValueError(
                f"taps_cat {tuple(taps_cat.shape)} incompatível com N={n_toks}, indice_tap={indice_tap}, H={self.H}."
            )
        if not (entrada_tap.is_contiguous() and taps_cat.is_contiguous()):
            raise ValueError("entrada_tap e taps_cat devem ser contíguos.")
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
            raise ValueError(f"pos_inicial não pode ser negativo: {pos_inicial}.")

        if taps_cat.ndim == 3:
            if int(taps_cat.shape[0]) != 1:
                raise ValueError(f"taps_cat 3D em prefill exige lote=1, recebido {tuple(taps_cat.shape)}.")
            taps_2d = taps_cat[0]
        elif taps_cat.ndim == 2:
            taps_2d = taps_cat
        else:
            raise ValueError(f"taps_cat deve ser 2D [N, D_ctx] ou 3D [1, N, D_ctx], recebido {tuple(taps_cat.shape)}.")

        n_total, dim = int(taps_2d.shape[0]), int(taps_2d.shape[1])
        if dim != self.dim_ctx:
            raise ValueError(f"Largura de taps_cat ({dim}) difere do esperado ({self.dim_ctx}).")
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
            raise ValueError(f"B ({B}) fora do intervalo [1, {self.max_vagas}].")
        if not (2 <= T <= 8):
            raise ValueError(f"T ({T}) fora do intervalo suportado pela ABI v1 [2, 8].")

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
        alocar_poda2 = n_mask <= MAX_M_PODA2_DFLASH2_HIP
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
                gate_up=torch.empty((n_bt, 2 * self.I), device=disp, dtype=dt),
                mlp_mid=torch.empty((n_bt, self.I), device=disp, dtype=dt),
                oculto_mascaras=(
                    normed_buf[1:]
                    if int(B) == 1
                    else torch.empty((n_mask, self.H), device=disp, dtype=dt)
                ),
                logits=torch.empty((n_mask, self.V), device=disp, dtype=dt),
                lm_topk_chaves=torch.empty((n_mask, max_blks_lm, self.selector_top_k), device=disp, dtype=torch.int64),
                lm_topk_erro_blks=torch.empty((max_blks_lm,), device=disp, dtype=torch.int32),
                max_blks_lm=int(max_blks_lm),
                cand_ids=torch.empty((n_mask, self.selector_top_k), device=disp, dtype=torch.int32),
                cand_vals=torch.empty((n_mask, self.selector_top_k), device=disp, dtype=torch.float32),
                h_proj=torch.empty((n_mask, self.selector_rank), device=disp, dtype=dt),
                erro_topk=torch.zeros((1,), device=disp, dtype=torch.int32),
                ids_bloco_out=torch.empty((B, T), device=disp, dtype=torch.int32),
                q_probs_out=torch.empty((B, T - 1, self.selector_top_k), device=disp, dtype=torch.float32),
                normed_mascaras_b1=(normed_buf[1:] if int(B) == 1 else None),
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
                lm_poda_tile_sup=(
                    torch.empty((n_mask, n_tiles_lm), device=disp, dtype=torch.float32) if alocar_poda2 else None
                ),
                lm_poda_blk_ltop16=(
                    torch.empty((n_mask, max_blks_lm, self.selector_top_k), device=disp, dtype=torch.float32)
                    if alocar_poda2
                    else None
                ),
                lm_poda_cand_tiles=(
                    torch.empty((n_mask, n_tiles_lm), device=disp, dtype=torch.int32) if alocar_poda2 else None
                ),
                lm_poda_cand_cnt=(
                    torch.empty((n_mask,), device=disp, dtype=torch.int32) if alocar_poda2 else None
                ),
                lm_poda_cap_tiles=int(n_tiles_lm) if alocar_poda2 else 0,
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
                "Tabelas alvo (peso_embed_tokens e peso_lm_head) não vinculadas. "
                "Chame vincular_tabelas_alvo(...) ou informe-as na chamada."
            )
        if (emb is not self._peso_embed_tokens) or (lm is not self._peso_lm_head):
            for nome, t in (("peso_embed_tokens", emb), ("peso_lm_head", lm)):
                if tuple(t.shape) != (self.V, self.H) or t.dtype != self.dtype or t.device != self.dispositivo or not t.is_contiguous():
                    raise ValueError(
                        f"{nome} inválido: esperado shape {(self.V, self.H)}, dtype {self.dtype}, "
                        f"device {self.dispositivo} e contíguo; recebido shape={tuple(t.shape)}, "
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

                if buf.attn_split_o is not None and buf.attn_split_ml is not None:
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
                else:
                    rc = lib.mk_dflash2_attn_swa_dev_bf16(
                        _ptr_void(buf.q),
                        _ptr_void(buf.k_ruido),
                        _ptr_void(buf.v_ruido),
                        _ptr_void(self.k_cache[idx_camada]),
                        _ptr_void(self.v_cache[idx_camada]),
                        _ptr_void(buf.attn_out),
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
                        float(self.escala_attn),
                        s_ptr,
                    )
                    self._checar_rc("mk_dflash2_attn_swa_dev_bf16", rc)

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

                if 1 <= n_bt <= MAX_M_SKINNY_DFLASH2_HIP and self.H >= 16 and (self.H % 16) == 0:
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
                else:
                    torch.mm(buf.conv_pre_out, camada.w_gate_up.t(), out=buf.gate_up)
                    rc = lib.mk_dflash2_swiglu_bf16(
                        _ptr_void(buf.gate_up),
                        _ptr_void(buf.mlp_mid),
                        int(n_bt),
                        int(self.I),
                        s_ptr,
                    )
                    self._checar_rc("mk_dflash2_swiglu_bf16", rc)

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

            lm_id_passo = _identidade_tensor_poda2(peso_lm_head)
            poda2_sem_versao = (
                self._poda2_w_q8 is not None
                and self._poda2_lm_head_obj is not None
                and peso_lm_head is self._poda2_lm_head_obj
                and self._poda2_lm_head_id is not None
                and (self._poda2_lm_head_id[3] is None or lm_id_passo[3] is None)
            )
            if poda2_sem_versao:
                self._poda2_ignorado_inference_mode = int(getattr(self, "_poda2_ignorado_inference_mode", 0)) + 1
                if self._poda2_ignorado_inference_mode == 1:
                    import warnings

                    warnings.warn(
                        "CABECA-PODA DFlash2 ignorada porque peso_lm_head é tensor de inference_mode sem _version; "
                        "usando fallback BF16 denso para preservar a guarda contra mutação in-place.",
                        RuntimeWarning,
                        stacklevel=2,
                    )

            usar_poda2 = (
                self._poda2_w_q8 is not None
                and self._poda2_w_escala is not None
                and self._poda2_w_cota is not None
                and self._poda2_layout_q8 is not None
                and self._poda2_lm_head_obj is not None
                and peso_lm_head is self._poda2_lm_head_obj
                and self._poda2_lm_head_id is not None
                and self._poda2_lm_head_id[3] is not None
                and lm_id_passo == self._poda2_lm_head_id
                and buf.lm_poda_tile_sup is not None
                and buf.lm_poda_blk_ltop16 is not None
                and buf.lm_poda_cand_tiles is not None
                and buf.lm_poda_cand_cnt is not None
                and buf.lm_poda_cap_tiles >= ((self.V + 15) // 16)
                and 1 <= n_mask <= MAX_M_PODA2_DFLASH2_HIP
                and out_mult_f > 0.0
                and (
                    (self.H == 2560 and self._poda2_layout_q8 == 1 and (self.V % 16) == 0)
                    or (self.H == 2048 and self._poda2_layout_q8 == 0)
                )
            )

            if usar_poda2:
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
            elif 1 <= n_mask <= MAX_M_LM_HEAD_DFLASH2_HIP and self.H >= 64 and (self.H % 64) == 0:
                rc = lib.mk_dflash2_lm_head_topk16_bf16(
                    _ptr_void(oculto_m),
                    _ptr_void(peso_lm_head),
                    _ptr_void(buf.lm_topk_chaves),
                    _ptr_void(buf.lm_topk_erro_blks),
                    _ptr_void(buf.cand_ids),
                    _ptr_void(buf.cand_vals),
                    _ptr_void(buf.erro_topk),
                    int(n_mask),
                    int(self.V),
                    int(self.H),
                    int(buf.max_blks_lm),
                    out_mult_f,
                    softcap_f,
                    s_ptr,
                )
                self._checar_rc("mk_dflash2_lm_head_topk16_bf16", rc)
            else:
                torch.mm(oculto_m, peso_lm_head.t(), out=buf.logits)
                if out_mult_f != 1.0:
                    buf.logits.mul_(out_mult_f)
                if softcap_f > 0.0:
                    buf.logits.div_(softcap_f).tanh_().mul_(softcap_f)
                buf.erro_topk.zero_()
                rc = lib.mk_dflash2_topk16_bf16(
                    _ptr_void(buf.logits),
                    _ptr_void(buf.cand_ids),
                    _ptr_void(buf.cand_vals),
                    _ptr_void(buf.erro_topk),
                    int(n_mask),
                    int(self.V),
                    s_ptr,
                )
                self._checar_rc("mk_dflash2_topk16_bf16", rc)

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
                        "Captura de torch.cuda.CUDAGraph requer dispositivo CUDA/ROCm "
                        "(ou fabrica_grafo injetada para simulação CPU)."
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

    def preaquecer_grafos(
        self,
        buckets: Sequence[int] = (1, 2, 3, 4, 5, 6, 7, 8),
        blocos: Sequence[int] = (4, 8),
        *,
        apenas_adaptativo: bool = False,
        peso_embed_tokens: Tensor | None = None,
        peso_lm_head: Tensor | None = None,
        passos_warmup: int = 2,
    ) -> list[tuple[int, int]]:
        """Captura HIP Graphs para todos os pares `(B, T)` solicitados (ou apenas o perfil adaptativo por `B`).

        @param buckets Tamanhos de lote `B` a pré-aquecer (padrão `1..8`, respeitando `<= max_vagas`).
        @param blocos Larguras de bloco `T` a pré-aquecer quando `apenas_adaptativo=False` (padrão `(4, 8)`).
        @param apenas_adaptativo Quando `True`, captura apenas `(B, config.tamanho_bloco_adaptativo(B))`:
                                 `T=8` em `B<=2` e `T=4` em `B>=3` para Qwen4 (`is_causal=True`),
                                 e `T=8` para Flash-Next (`is_causal=False`).
        @return Lista ordenada dos pares `(B, T)` efetivamente capturados.
        """
        if peso_embed_tokens is not None or peso_lm_head is not None:
            if peso_embed_tokens is None or peso_lm_head is None:
                raise ValueError("Informe peso_embed_tokens e peso_lm_head juntos.")
            self.vincular_tabelas_alvo(peso_embed_tokens, peso_lm_head)

        pares: list[tuple[int, int]] = []
        for b_raw in buckets:
            b = int(b_raw)
            if b > self.max_vagas:
                continue
            ts = (self.config.tamanho_bloco_adaptativo(b),) if apenas_adaptativo else tuple(int(t) for t in blocos)
            for t in ts:
                self.capturar_grafo(b, t, passos_warmup=passos_warmup)
                pares.append((b, t))
        return pares

    def tem_grafo_capturado(self, B: int, T: int) -> bool:
        """Retorna `True` se já existe HIP Graph capturado para `(B, T)`."""
        return (int(B), int(T)) in self._grafos_capturados

    def grafos_capturados(self) -> tuple[tuple[int, int], ...]:
        """Retorna a tupla ordenada de pares `(B, T)` atualmente capturados."""
        return tuple(sorted(self._grafos_capturados.keys()))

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
                        f"Tabelas alvo divergentes do HIP Graph capturado para {chave}: "
                        "chame vincular_tabelas_alvo(...) e recapture os grafos."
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
            raise ValueError("pos_ctx_dev é obrigatório quando n_acc_dev é informado")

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
                        f"taps_aceitos_dev 2D deve ter shape {(B * t_max, self.dim_ctx)}, "
                        f"recebido {tuple(taps_aceitos_dev.shape)}."
                    )
                buf.taps_aceitos_dev.copy_(taps_aceitos_dev.to(dtype=self.dtype), non_blocking=nb)
            elif taps_aceitos_dev.ndim == 3:
                b_in, t_in, d_in = tuple(int(x) for x in taps_aceitos_dev.shape)
                if b_in != B or t_in > t_max or d_in != self.dim_ctx:
                    raise ValueError(
                        f"taps_aceitos_dev 3D incompatível: recebido {(b_in, t_in, d_in)}, "
                        f"esperado ({B}, <= {t_max}, {self.dim_ctx})."
                    )
                if t_in > 0:
                    buf.taps_aceitos_dev.view(B, t_max, self.dim_ctx)[:, :t_in, :].copy_(
                        taps_aceitos_dev.to(dtype=self.dtype), non_blocking=nb
                    )
            else:
                raise ValueError(
                    f"taps_aceitos_dev deve ser 2D ou 3D, recebido shape {tuple(taps_aceitos_dev.shape)}."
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
                f"logits_alvo_bf16 deve ser BF16 contíguo; recebido dtype={logits_alvo_bf16.dtype}, "
                f"contiguous={logits_alvo_bf16.is_contiguous()}."
            )
        if logits_alvo_bf16.ndim == 3:
            b_inf, t_inf, v_inf = (int(x) for x in logits_alvo_bf16.shape)
            b_ef = b_inf if B is None else int(B)
            t_ef = t_inf if T is None else int(T)
            if b_ef != b_inf or t_ef != t_inf:
                raise ValueError(
                    f"logits_alvo_bf16 3D {tuple(logits_alvo_bf16.shape)} diverge de B={b_ef}, T={t_ef}."
                )
        elif logits_alvo_bf16.ndim == 2:
            if B is None:
                if ids_bloco_draft is not None and ids_bloco_draft.ndim == 2:
                    b_ef, t_ef = int(ids_bloco_draft.shape[0]), int(ids_bloco_draft.shape[1])
                else:
                    raise ValueError("Informe B e T (ou logits_alvo_bf16 3D [B, T, V]).")
            else:
                b_ef = int(B)
                t_ef = self.config.tamanho_bloco_adaptativo(b_ef) if T is None else int(T)
            v_inf = int(logits_alvo_bf16.shape[1])
            if int(logits_alvo_bf16.shape[0]) != b_ef * t_ef:
                raise ValueError(
                    f"logits_alvo_bf16 2D {tuple(logits_alvo_bf16.shape)} incompatível com B*T={b_ef * t_ef}."
                )
        else:
            raise ValueError(
                f"logits_alvo_bf16 deve ser 2D [B*T, V] ou 3D [B, T, V]; recebido {tuple(logits_alvo_bf16.shape)}."
            )

        self._validar_bucket(b_ef, t_ef)
        if int(v_inf) != int(self.V):
            raise ValueError(
                f"Vocabulário de logits_alvo_bf16 ({v_inf}) diverge de self.V ({self.V})."
            )
        if int(modo_verif) not in (0, 1):
            raise ValueError(f"modo_verif deve ser 0 (Leviathan) ou 1 (Block Verification), recebido {modo_verif}.")

        vbuf = self.obter_buffers_verificacao(b_ef, t_ef)
        gbuf = self._buffers_grafos.get((b_ef, t_ef))

        ids_blk = gbuf.ids_bloco_out if (ids_bloco_draft is None and gbuf is not None) else ids_bloco_draft
        cands = gbuf.cand_ids_out if (cand_ids_draft is None and gbuf is not None) else cand_ids_draft
        q_pr = gbuf.q_probs_out if (q_probs_draft is None and gbuf is not None) else q_probs_draft
        temps = gbuf.temps_dev if (temps_dev is None and gbuf is not None) else temps_dev
        gmask = gbuf.greedy_mask_dev if (greedy_mask_dev is None and gbuf is not None) else greedy_mask_dev
        if ids_blk is None or cands is None or q_pr is None or temps is None or gmask is None:
            raise ValueError(
                "Forneça ids_bloco_draft, cand_ids_draft, q_probs_draft, temps_dev e greedy_mask_dev "
                "(ou execute primeiro obter_buffers_grafo(B, T))."
            )

        top_p_t = vbuf.top_p_dev if top_p_dev is None else top_p_dev
        top_k_t = vbuf.top_k_dev if top_k_dev is None else top_k_dev
        min_p_t = vbuf.min_p_dev if min_p_dev is None else min_p_dev
        unifs_t = vbuf.uniforms_verif_dev if uniforms_verif_dev is None else uniforms_verif_dev

        k_ef = int(cands.shape[-1])
        if not (1 <= k_ef <= self.selector_top_k):
            raise ValueError(f"K ({k_ef}) fora do intervalo [1, {self.selector_top_k}].")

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
                raise ValueError(f"{nome} deve ter dtype {dtype_esp}; recebido {tensor.dtype}.")
            if not tensor.is_contiguous():
                raise ValueError(f"{nome} deve ser contíguo na memória para captura em HIP Graph.")
            if int(tensor.numel()) < int(min_elems):
                raise ValueError(
                    f"{nome} possui numel={int(tensor.numel())} insuficiente (esperado >= {int(min_elems)}, shape={tuple(tensor.shape)})."
                )
        if cands.shape != q_pr.shape:
            raise ValueError(
                f"cand_ids_draft {tuple(cands.shape)} e q_probs_draft {tuple(q_pr.shape)} devem ter a mesma forma."
            )
        if unifs_t.ndim == 2 and (int(unifs_t.shape[0]) < b_ef or int(unifs_t.shape[1]) < 2 * t_ef):
            raise ValueError(
                f"uniforms_verif_dev 2D {tuple(unifs_t.shape)} incompatível com [B={b_ef}, 2T={2 * t_ef}]."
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
                        f"{nome_p} deve ser int32 contíguo com numel >= {b_ef}; recebido dtype={ten_p.dtype}, "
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
        @return `ResultadoVerificacaoDFlash2HIP` 100% bit-idêntico ao ramo greedy de `verificar_bloco_hip`.
        @llmdoc Elimina leitura de logits BF16 completos (`303 µs`) e Fases 1..3 (`50 µs`) no caminho greedy `T = 0.0`,
                mantendo `verificar_bloco_hip` (logits BF16 completos) obrigatório para qualquer vaga `T > 0`.
        """
        if alvos_argmax_dev.dtype != torch.int32 or not alvos_argmax_dev.is_contiguous():
            raise ValueError(
                f"alvos_argmax_dev deve ser int32 contíguo; recebido dtype={alvos_argmax_dev.dtype}, "
                f"contiguous={alvos_argmax_dev.is_contiguous()}."
            )
        if alvos_argmax_dev.ndim == 2:
            b_inf, t_inf = int(alvos_argmax_dev.shape[0]), int(alvos_argmax_dev.shape[1])
            b_ef = b_inf if B is None else int(B)
            t_ef = t_inf if T is None else int(T)
            if b_ef != b_inf or t_ef != t_inf:
                raise ValueError(
                    f"alvos_argmax_dev 2D {tuple(alvos_argmax_dev.shape)} diverge de B={b_ef}, T={t_ef}."
                )
        elif alvos_argmax_dev.ndim == 1:
            if B is None:
                if ids_bloco_draft is not None and ids_bloco_draft.ndim == 2:
                    b_ef, t_ef = int(ids_bloco_draft.shape[0]), int(ids_bloco_draft.shape[1])
                else:
                    raise ValueError("Informe B e T (ou alvos_argmax_dev 2D [B, T]).")
            else:
                b_ef = int(B)
                t_ef = self.config.tamanho_bloco_adaptativo(b_ef) if T is None else int(T)
            if int(alvos_argmax_dev.shape[0]) != b_ef * t_ef:
                raise ValueError(
                    f"alvos_argmax_dev 1D {tuple(alvos_argmax_dev.shape)} incompatível com B*T={b_ef * t_ef}."
                )
        else:
            raise ValueError(
                f"alvos_argmax_dev deve ser 1D [B*T] ou 2D [B, T]; recebido {tuple(alvos_argmax_dev.shape)}."
            )

        self._validar_bucket(b_ef, t_ef)
        vbuf = self.obter_buffers_verificacao(b_ef, t_ef)
        gbuf = self._buffers_grafos.get((b_ef, t_ef))
        ids_blk = gbuf.ids_bloco_out if (ids_bloco_draft is None and gbuf is not None) else ids_bloco_draft
        if ids_blk is None:
            raise ValueError("Forneça ids_bloco_draft (ou execute primeiro obter_buffers_grafo(B, T)).")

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
                raise ValueError(f"{nome} deve ter dtype torch.int32; recebido {tensor.dtype}.")
            if not tensor.is_contiguous():
                raise ValueError(f"{nome} deve ser contíguo na memória para captura em HIP Graph.")
            if int(tensor.numel()) < int(min_elems):
                raise ValueError(
                    f"{nome} possui numel={int(tensor.numel())} insuficiente (esperado >= {int(min_elems)}, shape={tuple(tensor.shape)})."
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
                        f"{nome_p} deve ser int32 contíguo com numel >= {b_ef}; recebido dtype={ten_p.dtype}, "
                        f"contiguous={ten_p.is_contiguous()}, shape={tuple(ten_p.shape)}."
                    )

        s_ptr = _normalizar_stream_ptr(stream_ptr, self.dispositivo)
        rc = self.lib_hip.mk_dflash2_verificar_greedy_dev(
            _ptr_void(alvos_argmax_dev),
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


__all__ = [
    "ABI_VERSAO_DFLASH2_HIP",
    "MAX_BLKS_LM_HEAD_DFLASH2_HIP",
    "MAX_M_LM_HEAD_DFLASH2_HIP",
    "MAX_M_PODA2_DFLASH2_HIP",
    "MAX_M_SKINNY_DFLASH2_HIP",
    "MAX_SPLITS_ATTN_DFLASH2_HIP",
    "AtencaoDFlash2",
    "BuffersGrafoDFlash2HIP",
    "BuffersVerificacaoDFlash2HIP",
    "CAMINHOS_CHECKPOINTS_DFLASH2_MI300",
    "CAMINHO_SO_DFLASH2_PADRAO",
    "CacheKVCircularDFlash2",
    "CamadaDecodificadorDFlash2",
    "CarregadorDFlash2",
    "ConfigDFlash2",
    "ConvolucaoDinamicaCausalAgrupada",
    "MLPDFlash2",
    "MODOS_TAP_DFLASH2_VALIDOS",
    "ModeloRascunhoDFlash2",
    "MotorRascunhoDFlash2HIP",
    "PesosCamadaDFlash2HIP",
    "ResultadoPassoDFlash2HIP",
    "ResultadoPropostaDFlash2",
    "ResultadoSelecaoDFlash2",
    "ResultadoVerificacaoDFlash2",
    "ResultadoVerificacaoDFlash2HIP",
    "SIMBOLOS_ABI_DFLASH2_HIP_V1",
    "SIMBOLOS_ABI_DFLASH2_HIP_V2",
    "SIMBOLOS_ABI_DFLASH2_HIP_V3",
    "SIMBOLOS_ABI_DFLASH2_HIP_V4",
    "SIMBOLOS_ABI_DFLASH2_HIP_V5",
    "SIMBOLOS_ABI_DFLASH2_HIP_V6",
    "SeletorCandidatosDFlash2",
    "VERIFICADORES_DFLASH2_VALIDOS",
    "amostrar_de_probabilidades",
    "aplicar_rope_parcial",
    "calcular_cos_sin_rope",
    "carregar_biblioteca_dflash2_hip",
    "configurar_assinaturas_dflash2_hip",
    "construir_mascara_atencao_dflash2",
    "convolucao_dinamica_agrupada",
    "extrair_caracteristicas_alvo",
    "probabilidades_amostragem",
    "resolver_caminho_checkpoint_dflash2",
    "resolver_caminho_so_dflash2",
    "resolver_verificador_dflash2",
    "rmsnorm_dflash2",
    "rotacionar_metade",
    "verificar_bloco_conjunto_dflash2",
    "verificar_bloco_dflash2",
    "verificar_bloco_greedy_dflash2",
    "verificar_bloco_leviathan_dflash2",
]
