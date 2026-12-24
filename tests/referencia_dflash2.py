"""Modelo de referência do DFlash2 em PyTorch, usado só pelos testes de paridade; o motor roda só os kernels nativos."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from redline.engine.dflash2_draft import (
    MotorRascunhoDFlash2HIP,
    _identidade_tensor_poda2,
    ConfigDFlash2,
    MODOS_TAP_DFLASH2_VALIDOS,
)


MAX_M_LM_HEAD_DFLASH2_HIP: int = 64


def _janela_camada(config: ConfigDFlash2, indice_camada: int) -> int | None:
    """Janela deslizante da camada, ou `None` quando ela vê o contexto inteiro."""
    if not config.use_sliding_window or config.sliding_window is None:
        return None
    if config.layer_types and config.layer_types[indice_camada] != "sliding_attention":
        return None
    return config.sliding_window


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
        raise ValueError("estados_camadas cannot be empty.")
    if modo_tap not in MODOS_TAP_DFLASH2_VALIDOS:
        raise ValueError(
            f"Invalid modo_tap: {modo_tap!r}. Use one of {MODOS_TAP_DFLASH2_VALIDOS}."
        )

    reduzidos: list[Tensor] = []
    for t in estados_camadas:
        x = t.unsqueeze(0) if t.ndim == 2 else t
        if x.ndim != 3:
            raise ValueError(f"Each layer state must be 2D [L, D] or 3D [B, L, D]; got {tuple(t.shape)}.")
        largura = int(x.shape[-1])
        if modo_tap == "mixed_a":
            if hidden_size is not None and largura != hidden_size:
                raise ValueError(
                    f"Incompatible width in tap 'mixed_a': got {largura}, expected {hidden_size}."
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
                    f"Incompatible width in target tap: got {largura}, expected {hidden_size} or {hc_ramos * hidden_size}."
                )
        elif hc_ramos <= 1:
            precisa_reduzir = False
        elif largura in (hc_ramos * 2048, hc_ramos * 2560):
            precisa_reduzir = True
        elif largura in (2048, 2560):
            precisa_reduzir = False
        else:
            raise ValueError(
                f"Ambiguous width ({largura}) for modo_tap={modo_tap!r} with hc_ramos={hc_ramos} and no explicit hidden_size; "
                "provide hidden_size."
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
        raise ValueError(f"temperatura must be >= 0, got {temperatura}.")
    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0, 1], got {top_p}.")
    if top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}.")
    if not (0.0 <= min_p < 1.0):
        raise ValueError(f"min_p must be in [0, 1), got {min_p}.")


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
            raise ValueError(f"hidden_size ({hidden_size}) must be a multiple of tamanho_grupo ({tamanho_grupo}).")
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
            raise ValueError(f"capacidade_janela must be positive, got {capacidade_janela}.")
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
            raise ValueError(f"n_tokens cannot be negative: {n_tokens}.")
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
        self.num_grupos_gqa = config.num_attention_heads // config.num_key_value_heads
        self.escala = float(self.head_dim) ** -0.5
        self.is_causal = config.is_causal
        self.sliding_window = _janela_camada(config, indice_camada)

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
            raise ValueError(f"temperatura must be >= 0, got {temperatura}.")
        if oculto_mascaras.ndim != 3 or logits_unarios.ndim != 3:
            raise ValueError(
                f"oculto_mascaras and logits_unarios must be 3D; got "
                f"{tuple(oculto_mascaras.shape)} and {tuple(logits_unarios.shape)}."
            )
        lote, gamma, _ = oculto_mascaras.shape
        if ids_ancora.ndim != 1 or int(ids_ancora.shape[0]) != lote:
            raise ValueError(
                f"ids_ancora must have shape [{lote}], got {tuple(ids_ancora.shape)}."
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
        dtype_efetivo = dtype if dtype is not None else getattr(torch, config.dtype_nome.lower().removeprefix("torch."))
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
            raise ValueError(f"Tensors missing in carregar_pesos_validados: {faltando[:10]}.")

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
            raise ValueError(f"target_hidden must be 3D [B, n_acc, D_ctx], got {tuple(target_hidden.shape)}.")
        lote, n_acc, dim_ctx = target_hidden.shape
        if dim_ctx != self.config.dim_contexto_alvo:
            raise ValueError(
                f"Last dimension of target_hidden ({dim_ctx}) differs from the expected ({self.config.dim_contexto_alvo})."
            )
        if lote != cache_kv.tamanho_lote:
            raise ValueError(f"Batch of target_hidden ({lote}) differs from cache_kv ({cache_kv.tamanho_lote}).")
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
                f"embeddings_ruido must be 3D [B, T, H], got {tuple(embeddings_ruido.shape)}."
            )
        _, comp_t, tam_h = embeddings_ruido.shape
        if tam_h != self.config.hidden_size:
            raise ValueError(
                f"Hidden size of embeddings_ruido ({tam_h}) differs from the expected ({self.config.hidden_size})."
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
            raise ValueError(f"tamanho_bloco must be >= 2, got {t_bloco}.")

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
            f"Invalid shapes in verification: tokens_rascunho={tuple(tokens_rascunho.shape)}, "
            f"alvo={tuple(alvo_tensor.shape)}."
        )
    lote, gamma = tokens_rascunho.shape
    if int(alvo_tensor.shape[0]) != lote or int(alvo_tensor.shape[1]) != gamma + 1:
        raise ValueError(
            f"Expected alvo with shape [{lote}, {gamma + 1}, V], got {tuple(alvo_tensor.shape)}."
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
            raise ValueError("Provide logits_alvo or probs_alvo to verificar_bloco_leviathan_dflash2.")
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
            raise ValueError("Provide logits_alvo or probs_alvo to verificar_bloco_conjunto_dflash2.")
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
        raise ValueError("probs_rascunho is required when temperatura > 0 and top_p > 0.")
    modo = verificador or "bloco"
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


def associar_poda2_simulada(motor: MotorRascunhoDFlash2HIP) -> None:
    """Dá ao motor reduzido tabelas podadas de um elemento, que a biblioteca simulada ignora."""
    motor._poda2_w_q8 = torch.zeros(1, dtype=torch.uint8)
    motor._poda2_w_escala = motor._poda2_w_cota = torch.zeros(1)
    motor._poda2_layout_q8 = 1
    motor._poda2_lm_head_obj = motor._peso_lm_head
    motor._poda2_lm_head_id = None if motor._peso_lm_head is None else _identidade_tensor_poda2(motor._peso_lm_head)


def motor_de_referencia(modelo_ref: ModeloRascunhoDFlash2, *, lib: Any, dispositivo: Any = None, poda2_pesos: Any = None,
                        **kw: Any) -> MotorRascunhoDFlash2HIP:
    """Monta o motor nativo com os pesos do modelo de referência.

    Modelo reduzido não tem tabelas da cabeça podada: recebe tensores de um elemento, que a biblioteca simulada ignora.
    """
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

    motor = MotorRascunhoDFlash2HIP(
        modelo_ref.config,
        pesos,
        lib=lib,
        dispositivo=modelo_ref.dispositivo if dispositivo is None else dispositivo,
        poda2_pesos=poda2_pesos,
        **kw,
    )
    if poda2_pesos is None and motor.H not in (2048, 2560):
        associar_poda2_simulada(motor)
    return motor
