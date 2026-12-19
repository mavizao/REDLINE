"""Torre visual standalone (zero ATOM, zero aiter) e 3D M-RoPE para Qwen3.8-Flash-Next-FP8 e Qwen4-35B-A3B-FP8 na MI300X.

Responsabilidades:
- Carregar dinamicamente a configuração visual e de M-RoPE (`ConfigVisaoQwen.de_pasta_modelo`) diretamente
  dos arquivos oficiais do checkpoint (`config.json`, `preprocessor_config.json`, `video_preprocessor_config.json`),
  suportando tanto `out_hidden_size=2560` (`Qwen3.8-Flash-Next-FP8`) quanto `out_hidden_size=2048` (`Qwen4-35B-A3B-FP8`).
- Pré-processar imagens (PNG/JPEG/WebP/GIF/BMP via `PIL.Image` com fallback `ffmpeg`), vídeos (extração limpa via
  `ffmpeg` em `TemporaryDirectory`) e PDFs escaneados (`pdftoppm` / `pypdfium2` / `gs` com falha explícita) com
  `redimensionar_inteligente`, normalização oficial Qwen e patchificação exata na ordem `spatial_merge_size=2`.
- Calcular hashes BLAKE2b de 16 bytes (`hash_midias_blake2b`) para isolar entradas multimodais no cache de prefixo
  HBM3 / Tier 2 RAM, impedindo colisão entre mídias distintas com a mesma contagem de tokens `<|image_pad|>`.
- Expandir placeholders de mídia (`expandir_tokens_midia`), gerar coordenadas 3D `[T, H, W]` + `mrope_delta`
  (`calcular_posicoes_mrope_3d`) e montar tabelas `cos`/`sin` 3D intercaladas ou contíguas (`montar_cos_sin_mrope_3d`)
  com paridade exata contra `native/gfx942/persistente.hip:817-853` e `referencias/atom/atom/model_ops/qwen4_exp/ops/qsa.py`.
- Executar a torre ViT completa (`TorreVisualQwenMI300`) em PyTorch/ROCm BF16 (`patch_embed`, interpolação bilinear 2D
  de `pos_embed`, RoPE 2D, 27 blocos com `LayerNorm`, SDPA por segmento `cu_seqlens`, MLP `gelu_pytorch_tanh` e `merger`)
  e injetar embeddings visuais nos slots correspondentes (`mesclar_embeddings_multimodais`).

@package megakernel.runtime
@llmdoc Implementação 100% standalone (zero ATOM, zero aiter). Nomes exatos das 333 chaves `model.visual.*`
        conferidos em `referencias/checkpoint/model.safetensors.index.json` e `referencias/checkpoint/config.json`:
        `patch_embed.proj.{weight,bias}`, `pos_embed.weight`, `blocks.{0..26}.{norm1,norm2,attn.qkv,attn.proj,
        mlp.linear_fc1,mlp.linear_fc2}.{weight,bias}` e `merger.{norm,linear_fc1,linear_fc2}.{weight,bias}`.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # pragma: no cover - import opcional conforme ambiente
    from PIL import Image, ImageOps
except Exception:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]


# =================================================================================================
# 1. Configuração dinâmica do checkpoint
# =================================================================================================


@dataclass(frozen=True)
class ConfigVisaoQwen:
    """Configuração estrutural da torre visual, pré-processamento e 3D M-RoPE dos checkpoints Qwen3.8/Qwen4.

    @llmdoc Espelha exatamente `config.json["vision_config"]`, tokens especiais top-level,
            `text_config["rope_parameters"]` e parâmetros opcionais de `preprocessor_config.json` /
            `video_preprocessor_config.json`.
    """

    depth: int = 27
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_heads: int = 16
    patch_size: int = 16
    spatial_merge_size: int = 2
    temporal_patch_size: int = 2
    in_channels: int = 3
    num_position_embeddings: int = 2304
    out_hidden_size: int = 2560
    hidden_act: str = "gelu_pytorch_tanh"
    norm_eps: float = 1e-6

    vision_start_token_id: int = 248053
    vision_end_token_id: int = 248054
    image_token_id: int = 248056
    video_token_id: int = 248057

    mrope_section: tuple[int, int, int] = (11, 11, 10)
    mrope_interleaved: bool = True
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0

    image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    image_std: tuple[float, float, float] = (0.5, 0.5, 0.5)
    min_pixels_imagem: int = 65_536
    max_pixels_imagem: int = 16_777_216
    min_pixels_video: int = 65_536
    max_pixels_video: int = 16_777_216

    def __post_init__(self) -> None:
        if self.depth <= 0:
            raise ValueError(f"depth deve ser positivo, recebido {self.depth}")
        if self.hidden_size <= 0 or self.num_heads <= 0 or self.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) deve ser divisível por num_heads ({self.num_heads})"
            )
        if self.head_dim % 4 != 0:
            raise ValueError(
                f"head_dim ({self.head_dim}) deve ser múltiplo de 4 para RoPE 2D axial"
            )
        if self.patch_size <= 0 or self.spatial_merge_size <= 0 or self.temporal_patch_size <= 0:
            raise ValueError("patch_size, spatial_merge_size e temporal_patch_size devem ser positivos")
        if self.in_channels <= 0 or self.out_hidden_size <= 0:
            raise ValueError("in_channels e out_hidden_size devem ser positivos")
        lado = math.isqrt(self.num_position_embeddings)
        if lado * lado != self.num_position_embeddings or lado <= 0:
            raise ValueError(
                f"num_position_embeddings ({self.num_position_embeddings}) deve ser quadrado perfeito positivo"
            )
        if len(self.mrope_section) != 3 or any(s < 0 for s in self.mrope_section):
            raise ValueError(f"mrope_section inválido: {self.mrope_section}")
        if len(self.image_mean) != self.in_channels or len(self.image_std) != self.in_channels:
            raise ValueError("image_mean e image_std devem ter comprimento igual a in_channels")
        if any(s <= 0.0 for s in self.image_std):
            raise ValueError(f"image_std deve conter apenas valores positivos: {self.image_std}")

    @property
    def fator_espacial(self) -> int:
        """Múltiplo mínimo de altura e largura em pixels (`patch_size * spatial_merge_size`)."""
        return self.patch_size * self.spatial_merge_size

    @property
    def head_dim(self) -> int:
        """Dimensão por cabeça de atenção na torre visual."""
        return self.hidden_size // self.num_heads

    @property
    def num_grid_per_side(self) -> int:
        """Lado da grade quadrada de embeddings posicionais aprendidos (`sqrt(num_position_embeddings)`)."""
        return math.isqrt(self.num_position_embeddings)

    @property
    def unidade_merge(self) -> int:
        """Número de patches fundidos em cada token visual (`spatial_merge_size ** 2`)."""
        return self.spatial_merge_size * self.spatial_merge_size

    @property
    def dim_patch_entrada(self) -> int:
        """Dimensão de cada vetor de patch achatado (`C * T_p * P * P`)."""
        return self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size

    @property
    def dim_merger_intermediaria(self) -> int:
        """Dimensão concatenada após agrupamento espacial (`hidden_size * spatial_merge_size ** 2`)."""
        return self.hidden_size * self.unidade_merge

    @classmethod
    def de_pasta_modelo(cls, pasta_modelo: str | Path) -> "ConfigVisaoQwen":
        """Constrói `ConfigVisaoQwen` lendo `config.json` e configs opcionais de pré-processamento.

        @param pasta_modelo Caminho do diretório do checkpoint contendo `config.json`.
        @return Instância validada de `ConfigVisaoQwen`.
        @throws FileNotFoundError Se `config.json` não existir em `pasta_modelo`.
        @throws ValueError Se `vision_config` estiver ausente ou malformado.
        @llmdoc Lê `vision_config`, `text_config.rope_parameters`, tokens especiais top-level e, quando presentes,
                `preprocessor_config.json` e `video_preprocessor_config.json` (suportando tanto `min_pixels`/
                `max_pixels` quanto `size.shortest_edge`/`size.longest_edge`).
        """
        pasta = Path(pasta_modelo)
        arq_cfg = pasta / "config.json"
        if not arq_cfg.is_file():
            raise FileNotFoundError(f"config.json não encontrado em {pasta}")
        bruto = json.loads(arq_cfg.read_text(encoding="utf-8"))

        vcfg = bruto.get("vision_config")
        if not isinstance(vcfg, dict):
            raise ValueError(f"config.json em {pasta} não contém seção 'vision_config'")

        tcfg = bruto.get("text_config") if isinstance(bruto.get("text_config"), dict) else bruto
        rope_params = (
            tcfg.get("rope_parameters")
            if isinstance(tcfg.get("rope_parameters"), dict)
            else tcfg.get("rope_scaling")
            if isinstance(tcfg.get("rope_scaling"), dict)
            else {}
        )

        secao_bruta = rope_params.get("mrope_section", (11, 11, 10))
        mrope_section = (int(secao_bruta[0]), int(secao_bruta[1]), int(secao_bruta[2]))
        mrope_interleaved = bool(rope_params.get("mrope_interleaved", True))
        partial_rotary_factor = float(
            rope_params.get("partial_rotary_factor", tcfg.get("partial_rotary_factor", 0.25))
        )
        rope_theta = float(rope_params.get("rope_theta", tcfg.get("rope_theta", 10_000_000.0)))
        norm_eps = float(vcfg.get("norm_eps", tcfg.get("rms_norm_eps", 1e-6)))

        image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
        image_std: tuple[float, float, float] = (0.5, 0.5, 0.5)
        min_pixels_img = 65_536
        max_pixels_img = 16_777_216
        min_pixels_vid = 65_536
        max_pixels_vid = 16_777_216

        arq_pre = pasta / "preprocessor_config.json"
        if arq_pre.is_file():
            pre = json.loads(arq_pre.read_text(encoding="utf-8"))
            if isinstance(pre.get("image_mean"), (list, tuple)) and len(pre["image_mean"]) == 3:
                image_mean = tuple(float(v) for v in pre["image_mean"])  # type: ignore[assignment]
            if isinstance(pre.get("image_std"), (list, tuple)) and len(pre["image_std"]) == 3:
                image_std = tuple(float(v) for v in pre["image_std"])  # type: ignore[assignment]
            size_cfg = pre.get("size") if isinstance(pre.get("size"), dict) else {}
            min_pixels_img = int(pre.get("min_pixels", size_cfg.get("shortest_edge", min_pixels_img)))
            max_pixels_img = int(pre.get("max_pixels", size_cfg.get("longest_edge", max_pixels_img)))

        arq_vid = pasta / "video_preprocessor_config.json"
        if arq_vid.is_file():
            vpre = json.loads(arq_vid.read_text(encoding="utf-8"))
            vsize = vpre.get("size") if isinstance(vpre.get("size"), dict) else {}
            min_pixels_vid = int(vpre.get("min_pixels", vsize.get("shortest_edge", min_pixels_vid)))
            max_pixels_vid = int(vpre.get("max_pixels", vsize.get("longest_edge", max_pixels_vid)))

        return cls(
            depth=int(vcfg.get("depth", 27)),
            hidden_size=int(vcfg.get("hidden_size", 1152)),
            intermediate_size=int(vcfg.get("intermediate_size", 4304)),
            num_heads=int(vcfg.get("num_heads", 16)),
            patch_size=int(vcfg.get("patch_size", 16)),
            spatial_merge_size=int(vcfg.get("spatial_merge_size", 2)),
            temporal_patch_size=int(vcfg.get("temporal_patch_size", 2)),
            in_channels=int(vcfg.get("in_channels", 3)),
            num_position_embeddings=int(vcfg.get("num_position_embeddings", 2304)),
            out_hidden_size=int(vcfg.get("out_hidden_size", tcfg.get("hidden_size", 2560))),
            hidden_act=str(vcfg.get("hidden_act", "gelu_pytorch_tanh")),
            norm_eps=norm_eps,
            vision_start_token_id=int(bruto.get("vision_start_token_id", 248053)),
            vision_end_token_id=int(bruto.get("vision_end_token_id", 248054)),
            image_token_id=int(bruto.get("image_token_id", 248056)),
            video_token_id=int(bruto.get("video_token_id", 248057)),
            mrope_section=mrope_section,
            mrope_interleaved=mrope_interleaved,
            partial_rotary_factor=partial_rotary_factor,
            rope_theta=rope_theta,
            image_mean=image_mean,
            image_std=image_std,
            min_pixels_imagem=min_pixels_img,
            max_pixels_imagem=max_pixels_img,
            min_pixels_video=min_pixels_vid,
            max_pixels_video=max_pixels_vid,
        )


# =================================================================================================
# 2. Pré-processador puro de Imagens, Vídeos, PDFs e Hash BLAKE2b
# =================================================================================================


# Limites de segurança e robustez para decodificação de mídia em CPU
MAX_PIXELS_DECODIFICACAO: int = 64_000_000
MAX_DIMENSAO_SAIDA_MIDIA: int = 2048
MAX_BYTES_STDOUT_PPM: int = MAX_DIMENSAO_SAIDA_MIDIA * MAX_DIMENSAO_SAIDA_MIDIA * 3 + 4096
TIMEOUT_SUBPROCESSO_MIDIA_S: float = 30.0
TIMEOUT_FFPROBE_S: float = 15.0
MAX_DURACAO_VIDEO_SEGUNDOS: float = 86_400.0
MIN_FPS_EFETIVO_VIDEO: float = 1e-4
MAX_DPI_GS: int = 300
FORMATOS_PIL_PERMITIDOS: tuple[str, ...] = ("PNG", "JPEG", "WEBP", "GIF", "BMP")
_MODOS_PIL_ALTA_PROFUNDIDADE: tuple[str, ...] = ("I;16", "I;16B", "I;16L", "I;16N", "I", "F")
PROTOCOL_WHITELIST_FFMPEG: str = "file,pipe"
FORMAT_WHITELIST_VIDEO: str = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi"
FORMAT_WHITELIST_IMAGEM: str = "png_pipe,jpeg_pipe,mjpeg,webp_pipe,gif,bmp_pipe,image2,image2pipe"
FILTRO_ESCALA_MAXIMA_FFMPEG: str = (
    f"scale='min(iw,{MAX_DIMENSAO_SAIDA_MIDIA})':'min(ih,{MAX_DIMENSAO_SAIDA_MIDIA})'"
    ":force_original_aspect_ratio=decrease"
)
_PREFIXOS_PLAYLIST_BLOQUEADOS: tuple[bytes, ...] = (
    b"#extm3u",
    b"#ext-x-",
    b"ffconcat",
    b"[playlist]",
    b"<?xml",
    b"<mpd",
    b"<smil",
    b"<asx",
    b"http://",
    b"https://",
    b"rtsp://",
    b"rtmp://",
    b"file://",
    b"concat:",
    b"subfile:",
)


@dataclass(frozen=True)
class MidiaProcessada:
    """Resultado imutável do pré-processamento de uma imagem ou vídeo pronto para a torre visual.

    @llmdoc `pixel_values` está em float32 com shape `[N_patches, C * T_p * P * P]` na ordem exata de blocos
            `spatial_merge_size x spatial_merge_size`; `grid_thw` é `(T_grid, H_grid, W_grid)` e `num_tokens_llm`
            é `(T_grid * H_grid * W_grid) // (spatial_merge_size ** 2)`.
    """

    tipo: str
    pixel_values: np.ndarray
    grid_thw: tuple[int, int, int]
    num_tokens_llm: int
    digest_blake2b: bytes


def _recusar_playlist_ou_manifesto(dados: bytes) -> None:
    """Recusa payloads com cabeçalhos de playlist, manifesto ou indireção (`#EXTM3U`, `ffconcat`, URLs etc.)."""
    amostra = dados[:256].lstrip(b" \t\r\n\x00\xef\xbb\xbf").lower()
    for prefixo in _PREFIXOS_PLAYLIST_BLOQUEADOS:
        if amostra.startswith(prefixo):
            raise ValueError(
                "Cabeçalho de playlist ou indireção de mídia não permitido "
                f"({prefixo.decode('ascii', errors='replace')})"
            )


def _cabecalho_imagem_seguro(dados: bytes) -> bool:
    """Verifica se os magic bytes correspondem a um formato de imagem seguro permitido (PNG/JPEG/WebP/GIF/BMP)."""
    if dados.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    if dados.startswith(b"\xff\xd8\xff"):
        return True
    if dados.startswith((b"GIF87a", b"GIF89a")):
        return True
    if dados.startswith(b"BM"):
        return True
    if len(dados) >= 12 and dados[:4] == b"RIFF" and dados[8:12] == b"WEBP":
        return True
    return False


def _cabecalho_video_seguro(dados: bytes) -> bool:
    """Verifica se os magic bytes correspondem a um contêiner de vídeo seguro permitido."""
    if len(dados) >= 8 and dados[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot"):
        return True
    if dados.startswith(b"\x1a\x45\xdf\xa3"):
        return True
    if len(dados) >= 12 and dados[:4] == b"RIFF" and dados[8:12] in (b"AVI ", b"AVIX"):
        return True
    return False


def _parsear_cabecalho_ppm_p6(dados: bytes, *, max_pixels: int = MAX_PIXELS_DECODIFICACAO) -> tuple[int, int, int]:
    """Valida cabeçalho PPM P6 e retorna `(altura, largura, offset_payload)`."""
    n = len(dados)
    pos = 0
    tokens: list[bytes] = []
    while len(tokens) < 4:
        while pos < n and dados[pos] in (9, 10, 11, 12, 13, 32):
            pos += 1
        if pos >= n:
            raise ValueError("Cabeçalho PPM P6 incompleto")
        if dados[pos] == 35:  # '#' comentário até fim de linha
            while pos < n and dados[pos] != 10:
                pos += 1
            continue
        ini = pos
        while pos < n and dados[pos] not in (9, 10, 11, 12, 13, 32, 35):
            pos += 1
        tokens.append(dados[ini:pos])

    if tokens[0] != b"P6":
        raise ValueError(f"Esperado cabeçalho PPM P6, recebido {tokens[0]!r}")
    largura = int(tokens[1])
    altura = int(tokens[2])
    maxval = int(tokens[3])
    if largura <= 0 or altura <= 0 or maxval != 255:
        raise ValueError(f"Dimensões ou maxval PPM inválidos: {largura}x{altura}, maxval={maxval}")
    if largura * altura > max_pixels:
        raise ValueError("image exceeds maximum allowed pixel count")
    if pos >= n or dados[pos] not in (9, 10, 11, 12, 13, 32):
        raise ValueError("Separador ausente após cabeçalho PPM P6")
    return altura, largura, pos + 1


def _ler_ppm_p6_bytes(dados: bytes, *, max_pixels: int = MAX_PIXELS_DECODIFICACAO) -> np.ndarray:
    """Decodifica imagem PPM binária (`P6`, 8 bits/canal) diretamente de bytes sem depender de PIL.

    @param dados Conteúdo binário completo de um arquivo PPM P6.
    @param max_pixels Limite máximo permitido de pixels (`largura * altura`).
    @return Array RGB `uint8` contíguo `[H, W, 3]`.
    @throws ValueError Se o cabeçalho PPM não for P6 válido, exceder `max_pixels` ou o payload estiver truncado.
    """
    altura, largura, offset = _parsear_cabecalho_ppm_p6(dados, max_pixels=max_pixels)
    esperado = altura * largura * 3
    restante = len(dados) - offset
    if restante < esperado:
        raise ValueError(f"Payload PPM P6 truncado: esperado {esperado} bytes, obtido {restante}")
    arr = np.frombuffer(dados, dtype=np.uint8, count=esperado, offset=offset)
    return arr.reshape(altura, largura, 3).copy()


def _ler_ppm_p6_arquivo(caminho: Path, *, max_pixels: int = MAX_PIXELS_DECODIFICACAO) -> np.ndarray:
    """Valida cabeçalho PPM P6 em disco (dimensões/max_pixels) antes de carregar o payload inteiro em RAM."""
    with caminho.open("rb") as f:
        cabecalho = f.read(4096)
        altura, largura, offset = _parsear_cabecalho_ppm_p6(cabecalho, max_pixels=max_pixels)
        esperado = altura * largura * 3
        f.seek(offset)
        payload = f.read(esperado)
    if len(payload) < esperado:
        raise ValueError(
            f"Payload PPM P6 truncado em {caminho.name}: esperado {esperado} bytes, obtido {len(payload)}"
        )
    return np.frombuffer(payload, dtype=np.uint8, count=esperado).reshape(altura, largura, 3).copy()


def _escrever_ppm_p6_arquivo(caminho: Path, imagem_rgb: np.ndarray) -> None:
    """Grava array RGB `uint8` `[H, W, 3]` em formato PPM binário (`P6`) para IPC em disco."""
    arr = np.ascontiguousarray(imagem_rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Esperada imagem RGB [H, W, 3] para PPM P6, recebido {arr.shape}")
    altura, largura, _ = arr.shape
    with caminho.open("wb") as f:
        f.write(f"P6\n{largura} {altura}\n255\n".encode("ascii"))
        f.write(arr.tobytes())


def redimensionar_inteligente(
    altura: int,
    largura: int,
    *,
    fator: int = 32,
    min_pixels: int = 65_536,
    max_pixels: int = 16_777_216,
    razao_maxima: float = 200.0,
) -> tuple[int, int]:
    """Calcula `(altura_alvo, largura_alvo)` múltiplos de `fator` dentro do orçamento `[min_pixels, max_pixels]`.

    @param altura Altura original em pixels (`> 0`).
    @param largura Largura original em pixels (`> 0`).
    @param fator Múltiplo espacial obrigatório (`patch_size * spatial_merge_size`, padrão `32`).
    @param min_pixels Área mínima total em pixels.
    @param max_pixels Área máxima total em pixels.
    @param razao_maxima Razão de aspecto máxima permitida (`max(h,w)/min(h,w)`).
    @return Tupla `(h_bar, w_bar)` preservando a razão de aspecto e divisível por `fator`.
    @throws ValueError Se dimensões, fator, limites ou razão de aspecto forem inválidos.
    @llmdoc Implementa exatamente a fórmula `smart_resize` oficial dos processadores Qwen2-VL / Qwen3-VL / Qwen3.5.
    """
    if altura <= 0 or largura <= 0:
        raise ValueError(f"Dimensões inválidas para redimensionar_inteligente: {altura}x{largura}")
    if fator <= 0:
        raise ValueError(f"fator deve ser positivo, recebido {fator}")
    if min_pixels <= 0 or max_pixels < min_pixels:
        raise ValueError(f"Intervalo de pixels inválido: [{min_pixels}, {max_pixels}]")
    if max(altura, largura) / min(altura, largura) > razao_maxima:
        raise ValueError(
            f"Razão de aspecto extrema ({altura}x{largura}) excede o limite {razao_maxima}"
        )

    h_bar = max(fator, round(altura / fator) * fator)
    w_bar = max(fator, round(largura / fator) * fator)

    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((altura * largura) / float(max_pixels))
        h_bar = max(fator, math.floor(altura / beta / fator) * fator)
        w_bar = max(fator, math.floor(largura / beta / fator) * fator)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(float(min_pixels) / (altura * largura))
        h_bar = max(fator, math.ceil(altura * beta / fator) * fator)
        w_bar = max(fator, math.ceil(largura * beta / fator) * fator)

    return int(h_bar), int(w_bar)


def _sondar_dimensoes_imagem_ffprobe(dados: bytes) -> tuple[int, int]:
    """Inspeciona `(largura, altura)` de uma imagem via `ffprobe` com whitelist estrita e timeout."""
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin is None:
        raise RuntimeError("Binário 'ffprobe' não encontrado no PATH para inspeção segura de imagem")
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-protocol_whitelist",
                PROTOCOL_WHITELIST_FFMPEG,
                "-format_whitelist",
                FORMAT_WHITELIST_IMAGEM,
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "json",
                "-i",
                "pipe:0",
            ],
            input=dados,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=TIMEOUT_FFPROBE_S,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"ffprobe excedeu o timeout de {TIMEOUT_FFPROBE_S:g}s ao inspecionar imagem") from exc

    if proc.returncode != 0 or not proc.stdout:
        detalhe = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"Falha ao inspecionar imagem via ffprobe (rc={proc.returncode}): {detalhe}")
    try:
        meta = json.loads(proc.stdout.decode("utf-8", errors="replace"))
        streams = meta.get("streams") or []
        largura = int(streams[0]["width"])
        altura = int(streams[0]["height"])
    except Exception as exc:
        raise ValueError("ffprobe não retornou dimensões válidas para a imagem") from exc
    if largura <= 0 or altura <= 0:
        raise ValueError(f"Dimensões de imagem inválidas reportadas pelo ffprobe: {largura}x{altura}")
    return largura, altura


def _converter_pil_alta_profundidade_para_rgb(img: Any) -> np.ndarray:
    """Converte imagem PIL 16-bit/32-bit/float em tons de cinza para RGB `uint8` sem saturar em 255.

    @param img Instância `PIL.Image.Image` em modo `I;16*`, `I` ou `F`.
    @return Array NumPy contíguo `[H, W, 3]` (`dtype=uint8`).
    @llmdoc `img.convert('RGB')` da Pillow trunca valores >255 para 255 em modos `I;16`/`I`/`F`.
            Aqui reescalamos 16-bit via `round(clip(x, 0, 65535) / 257.0)` e normalizamos `I`/`F`
            de forma segura para `[0, 255]`, empilhando 3 canais RGB idênticos.
    """
    modo = str(getattr(img, "mode", ""))
    arr_f64 = np.asarray(img, dtype=np.float64)
    if arr_f64.ndim == 3 and arr_f64.shape[2] == 1:
        arr_f64 = arr_f64[:, :, 0]
    if arr_f64.size == 0:
        u8 = np.zeros(arr_f64.shape, dtype=np.uint8)
    elif modo in ("I;16", "I;16B", "I;16L", "I;16N"):
        arr_clip = np.clip(arr_f64, 0.0, 65535.0)
        u8 = np.rint(arr_clip / 257.0).astype(np.uint8)
    else:
        finitos = np.isfinite(arr_f64)
        if not np.any(finitos):
            u8 = np.zeros(arr_f64.shape, dtype=np.uint8)
        else:
            vmin = float(np.min(arr_f64[finitos]))
            vmax = float(np.max(arr_f64[finitos]))
            arr_limpo = np.nan_to_num(arr_f64, nan=vmin, posinf=vmax, neginf=vmin)
            if modo == "F" and vmin >= 0.0 and vmax <= 1.0:
                u8 = np.rint(np.clip(arr_limpo * 255.0, 0.0, 255.0)).astype(np.uint8)
            elif vmin >= 0.0 and vmax <= 255.0:
                u8 = np.rint(np.clip(arr_limpo, 0.0, 255.0)).astype(np.uint8)
            elif vmin >= 0.0 and vmax <= 65535.0:
                u8 = np.rint(np.clip(arr_limpo / 257.0, 0.0, 255.0)).astype(np.uint8)
            elif vmax > vmin:
                escalado = (arr_limpo - vmin) / (vmax - vmin) * 255.0
                u8 = np.rint(np.clip(escalado, 0.0, 255.0)).astype(np.uint8)
            else:
                val_const = int(np.clip(round(vmin), 0, 255))
                u8 = np.full(arr_limpo.shape, val_const, dtype=np.uint8)
    return np.ascontiguousarray(np.stack([u8, u8, u8], axis=-1), dtype=np.uint8)


def decodificar_imagem_bytes(dados: bytes) -> np.ndarray:
    """Decodifica PNG/JPEG/WebP/GIF/BMP em array RGB `uint8` `[H, W, 3]`.

    @param dados Bytes brutos do arquivo de imagem.
    @return Array NumPy contíguo `[H, W, 3]` (`dtype=uint8`, canais RGB).
    @throws ValueError Se `dados` estiver vazio, exceder `MAX_PIXELS_DECODIFICACAO`, for playlist/inválido
            ou não puder ser decodificado.
    @throws RuntimeError Se nem `PIL.Image` nem `ffmpeg`/`ffprobe` estiverem disponíveis.
    @llmdoc Valida `_cabecalho_imagem_seguro` ANTES de invocar `PIL.Image.open(..., formats=FORMATOS_PIL_PERMITIDOS)`
            para impedir acionamento de plugins inseguros (`EpsImagePlugin`/`gs`, SVG, PPM etc.); trata modos
            16-bit/32-bit/float (`I;16*`, `I`, `F`) com reescala segura para `uint8` sem saturação; nunca engole
            `DecompressionBombError` ou limite de pixels; no fallback `ffmpeg`, sonda dimensões via `ffprobe`
            (`MAX_PIXELS_DECODIFICACAO`), aplica whitelists anti-SSRF, escala máxima 2048px, `-pix_fmt rgb24`,
            timeout e limite de stdout.
    """
    if not dados:
        raise ValueError("Bytes de imagem vazios")
    _recusar_playlist_ou_manifesto(dados)
    if not _cabecalho_imagem_seguro(dados):
        raise ValueError("Cabeçalho de imagem inválido ou formato não permitido")

    erro_pil: Exception | None = None
    if Image is not None:
        import io

        decompression_bomb_cls = getattr(Image, "DecompressionBombError", None)
        try:
            with Image.open(io.BytesIO(dados), formats=FORMATOS_PIL_PERMITIDOS) as img:
                largura_img, altura_img = img.size
                if int(largura_img) * int(altura_img) > MAX_PIXELS_DECODIFICACAO:
                    raise ValueError("image exceeds maximum allowed pixel count")
                if ImageOps is not None:
                    img = ImageOps.exif_transpose(img)
                if getattr(img, "mode", None) in _MODOS_PIL_ALTA_PROFUNDIDADE:
                    return _converter_pil_alta_profundidade_para_rgb(img)
                img_rgb = img.convert("RGB")
                return np.ascontiguousarray(np.asarray(img_rgb, dtype=np.uint8))
        except Exception as exc:
            if decompression_bomb_cls is not None and isinstance(exc, decompression_bomb_cls):
                raise ValueError("image exceeds maximum allowed pixel count") from exc
            if isinstance(exc, ValueError):
                msg_low = str(exc).lower()
                if (
                    "maximum allowed pixel count" in msg_low
                    or "decompression bomb" in msg_low
                    or ("pixel" in msg_low and ("limit" in msg_low or "exceed" in msg_low or "limite" in msg_low))
                ):
                    raise ValueError("image exceeds maximum allowed pixel count") from exc
            erro_pil = exc

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        if erro_pil is not None:
            raise ValueError(f"Falha ao decodificar imagem via PIL ({erro_pil}) e ffmpeg não encontrado") from erro_pil
        raise RuntimeError("Nenhum decodificador de imagem disponível: instale Pillow ou ffmpeg")

    largura, altura = _sondar_dimensoes_imagem_ffprobe(dados)
    if largura * altura > MAX_PIXELS_DECODIFICACAO:
        raise ValueError("image exceeds maximum allowed pixel count")

    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-protocol_whitelist",
                PROTOCOL_WHITELIST_FFMPEG,
                "-format_whitelist",
                FORMAT_WHITELIST_IMAGEM,
                "-i",
                "pipe:0",
                "-frames:v",
                "1",
                "-vf",
                FILTRO_ESCALA_MAXIMA_FFMPEG,
                "-pix_fmt",
                "rgb24",
                "-fs",
                str(MAX_BYTES_STDOUT_PPM),
                "-f",
                "image2pipe",
                "-vcodec",
                "ppm",
                "pipe:1",
            ],
            input=dados,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=TIMEOUT_SUBPROCESSO_MIDIA_S,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(
            f"ffmpeg excedeu o timeout de {TIMEOUT_SUBPROCESSO_MIDIA_S:g}s ao decodificar imagem"
        ) from exc

    if proc.returncode != 0 or not proc.stdout:
        detalhe = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"Falha ao decodificar imagem via ffmpeg (rc={proc.returncode}): {detalhe}")
    if len(proc.stdout) > MAX_BYTES_STDOUT_PPM:
        raise ValueError("image exceeds maximum allowed pixel count")
    return _ler_ppm_p6_bytes(proc.stdout)


def redimensionar_imagem_rgb(imagem_rgb: np.ndarray, altura: int, largura: int) -> np.ndarray:
    """Redimensiona imagem RGB `uint8` `[H, W, 3]` para `(altura, largura)` com interpolação bicúbica.

    @param imagem_rgb Array `[H, W, 3]` em `uint8`.
    @param altura Nova altura (`> 0`).
    @param largura Nova largura (`> 0`).
    @return Array `[altura, largura, 3]` contíguo `uint8`.
    @throws ValueError Se o array não tiver formato `[H, W, 3]` ou dimensões inválidas.
    @llmdoc Usa `PIL.Image.BICUBIC` quando Pillow está presente (alinhado ao `Qwen2VLImageProcessor`), ou
            fallback `torch.nn.functional.interpolate(..., mode='bicubic', antialias=True)`.
    """
    if imagem_rgb.ndim != 3 or imagem_rgb.shape[2] != 3:
        raise ValueError(f"Esperada imagem RGB [H, W, 3], recebido shape {imagem_rgb.shape}")
    if altura <= 0 or largura <= 0:
        raise ValueError(f"Dimensões de destino inválidas: {altura}x{largura}")
    if imagem_rgb.shape[0] == altura and imagem_rgb.shape[1] == largura:
        return np.ascontiguousarray(imagem_rgb, dtype=np.uint8)

    if Image is not None:
        img = Image.fromarray(np.ascontiguousarray(imagem_rgb, dtype=np.uint8), mode="RGB")
        resample = getattr(Image, "Resampling", Image).BICUBIC
        redim = img.resize((largura, altura), resample=resample)
        return np.ascontiguousarray(np.asarray(redim, dtype=np.uint8))

    tensor = torch.from_numpy(np.ascontiguousarray(imagem_rgb, dtype=np.float32))
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
    out = F.interpolate(tensor, size=(altura, largura), mode="bicubic", align_corners=False, antialias=True)
    out_u8 = out.squeeze(0).permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).numpy()
    return np.ascontiguousarray(out_u8)


def patchificar_frames_rgb(
    frames_rgb: np.ndarray,
    cfg: ConfigVisaoQwen,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Normaliza frames RGB e gera patches na ordem exata `spatial_merge_size` do ViT Qwen3/Qwen4.

    @param frames_rgb Array `[T, H, W, 3]` (ou `[H, W, 3]` para imagem única) em `uint8` ou float `[0, 255]`.
    @param cfg Configuração visual `ConfigVisaoQwen`.
    @return Tupla `(patches_f32, grid_thw)` onde `patches_f32` tem shape
            `[grid_t * grid_h * grid_w, C * T_p * P * P]` em `float32` contíguo e
            `grid_thw = (grid_t, grid_h, grid_w)`.
    @throws ValueError Se `H` ou `W` não forem múltiplos de `cfg.fator_espacial` ou canais != `cfg.in_channels`.
    @llmdoc Duplica o último frame até que `T % temporal_patch_size == 0` (para imagem única `T=1 -> T=2`),
            aplica `(x / 255.0 - mean) / std` e executa o reshape/transpose exato
            `(0, 3, 6, 4, 7, 2, 1, 5, 8)` sobre `(grid_t, T_p, C, grid_h//M, M, P, grid_w//M, M, P)`.
    """
    arr = np.asarray(frames_rgb)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.ndim != 4 or arr.shape[0] <= 0 or arr.shape[3] != cfg.in_channels:
        raise ValueError(
            f"frames_rgb deve ter shape [T, H, W, {cfg.in_channels}] com T>0, recebido {arr.shape}"
        )

    t_orig, h, w, canais = arr.shape
    fator = cfg.fator_espacial
    if h % fator != 0 or w % fator != 0:
        raise ValueError(
            f"Altura ({h}) e largura ({w}) devem ser múltiplos de fator_espacial={fator}"
        )

    resto_t = t_orig % cfg.temporal_patch_size
    if resto_t != 0:
        faltam = cfg.temporal_patch_size - resto_t
        pad_frames = np.repeat(arr[-1:], faltam, axis=0)
        arr = np.concatenate([arr, pad_frames], axis=0)

    t_total = arr.shape[0]
    mean = np.asarray(cfg.image_mean, dtype=np.float32).reshape(1, canais, 1, 1)
    std = np.asarray(cfg.image_std, dtype=np.float32).reshape(1, canais, 1, 1)

    # [T, H, W, C] -> [T, C, H, W] normalizado
    x = arr.astype(np.float32) * (1.0 / 255.0)
    x = np.transpose(x, (0, 3, 1, 2))
    x = (x - mean) / std

    grid_t = t_total // cfg.temporal_patch_size
    grid_h = h // cfg.patch_size
    grid_w = w // cfg.patch_size
    m = cfg.spatial_merge_size
    p = cfg.patch_size

    patches = x.reshape(
        grid_t,
        cfg.temporal_patch_size,
        canais,
        grid_h // m,
        m,
        p,
        grid_w // m,
        m,
        p,
    )
    patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    patches_achatados = np.ascontiguousarray(
        patches.reshape(grid_t * grid_h * grid_w, cfg.dim_patch_entrada),
        dtype=np.float32,
    )
    return patches_achatados, (grid_t, grid_h, grid_w)


def _sondar_duracao_video_ffprobe(caminho_video: Path) -> float | None:
    """Sonda a duração real (em segundos) de um vídeo via `ffprobe` com whitelist segura e timeout."""
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin is None:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-protocol_whitelist",
                PROTOCOL_WHITELIST_FFMPEG,
                "-format_whitelist",
                FORMAT_WHITELIST_VIDEO,
                "-select_streams",
                "v:0",
                "-show_entries",
                "format=duration:stream=duration",
                "-of",
                "json",
                "-i",
                str(caminho_video),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=TIMEOUT_FFPROBE_S,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"ffprobe excedeu o timeout de {TIMEOUT_FFPROBE_S:g}s ao sondar vídeo") from exc

    if proc.returncode != 0:
        detalhe = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"Falha ao sondar vídeo via ffprobe (rc={proc.returncode}): {detalhe}")
    if not proc.stdout:
        return None
    try:
        meta = json.loads(proc.stdout.decode("utf-8", errors="replace"))
    except Exception:
        return None

    candidatos: list[Any] = []
    fmt = meta.get("format")
    if isinstance(fmt, dict):
        candidatos.append(fmt.get("duration"))
    streams = meta.get("streams")
    if isinstance(streams, list) and streams and isinstance(streams[0], dict):
        candidatos.append(streams[0].get("duration"))

    for cand in candidatos:
        if cand is None or cand == "N/A":
            continue
        try:
            dur = float(cand)
        except (TypeError, ValueError):
            continue
        if math.isfinite(dur) and 0.0 < dur <= MAX_DURACAO_VIDEO_SEGUNDOS:
            return dur
    return None


def decodificar_video_bytes(
    dados: bytes,
    *,
    fps_alvo: float = 2.0,
    max_frames: int = 32,
    temporal_patch_size: int = 2,
) -> np.ndarray:
    """Extrai frames RGB de um vídeo via `ffmpeg` em diretório temporário isolado, garantindo contagem par.

    @param dados Bytes brutos do arquivo de vídeo (MP4/WebM/MKV/MOV/AVI etc.).
    @param fps_alvo Taxa de amostragem alvo em frames por segundo (`> 0`).
    @param max_frames Limite máximo de frames extraídos (`> 0`).
    @param temporal_patch_size Múltiplo temporal exigido (padrão `2`, duplicando o último frame se necessário).
    @return Array NumPy contíguo `[T, H, W, 3]` (`dtype=uint8`), com `T % temporal_patch_size == 0`.
    @throws ValueError Se `dados` estiver vazio, for playlist/inválido, parâmetros forem inválidos ou o `ffmpeg` falhar.
    @throws RuntimeError Se `/usr/bin/ffmpeg` (ou `ffmpeg` no PATH) não estiver instalado.
    @llmdoc Usa `tempfile.TemporaryDirectory()` (zero lixo persistente), validação anti-SSRF/playlist,
            sondagem de duração via `ffprobe` para amostragem uniforme em vídeos longos (`fps_efetivo =
            max_frames / duracao_s`), escala máxima 2048px, `-pix_fmt rgb24` e timeout em todos os subprocessos.
    """
    if not dados:
        raise ValueError("Bytes de vídeo vazios")
    if fps_alvo <= 0.0:
        raise ValueError(f"fps_alvo deve ser positivo, recebido {fps_alvo}")
    if max_frames <= 0:
        raise ValueError(f"max_frames deve ser positivo, recebido {max_frames}")
    if temporal_patch_size <= 0:
        raise ValueError(f"temporal_patch_size deve ser positivo, recebido {temporal_patch_size}")

    _recusar_playlist_ou_manifesto(dados)
    if not _cabecalho_video_seguro(dados):
        raise ValueError("Cabeçalho de vídeo inválido ou formato não permitido")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("Binário 'ffmpeg' não encontrado no PATH para decodificação de vídeo")

    with tempfile.TemporaryDirectory(prefix="qwen_vid_") as tmpdir:
        tmp = Path(tmpdir)
        arq_in = tmp / "entrada_video.bin"
        arq_in.write_bytes(dados)
        padrao_out = str(tmp / "frame_%06d.ppm")

        duracao_s = _sondar_duracao_video_ffprobe(arq_in)
        fps_efetivo = float(fps_alvo)
        if (
            duracao_s is not None
            and math.isfinite(duracao_s)
            and 0.0 < duracao_s <= MAX_DURACAO_VIDEO_SEGUNDOS
            and duracao_s * fps_efetivo > float(max_frames)
        ):
            fps_efetivo = float(max_frames) / duracao_s
        fps_efetivo = max(fps_efetivo, MIN_FPS_EFETIVO_VIDEO)
        fps_str = f"{fps_efetivo:.10f}".rstrip("0").rstrip(".")

        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            PROTOCOL_WHITELIST_FFMPEG,
            "-format_whitelist",
            FORMAT_WHITELIST_VIDEO,
            "-i",
            str(arq_in),
            "-vf",
            f"fps={fps_str},{FILTRO_ESCALA_MAXIMA_FFMPEG}",
            "-frames:v",
            str(int(max_frames)),
            "-pix_fmt",
            "rgb24",
            "-f",
            "image2",
            "-vcodec",
            "ppm",
            padrao_out,
        ]
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
                timeout=TIMEOUT_SUBPROCESSO_MIDIA_S,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError(
                f"ffmpeg excedeu o timeout de {TIMEOUT_SUBPROCESSO_MIDIA_S:g}s ao extrair frames do vídeo"
            ) from exc
        if proc.returncode != 0:
            detalhe = proc.stderr.decode("utf-8", errors="replace").strip()
            raise ValueError(f"Falha ao extrair frames do vídeo via ffmpeg (rc={proc.returncode}): {detalhe}")

        arquivos = sorted(tmp.glob("frame_*.ppm"))
        if not arquivos:
            # Vídeo mais curto que 1/fps_efetivo: extrai ao menos o primeiro frame.
            cmd_fallback = [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-protocol_whitelist",
                PROTOCOL_WHITELIST_FFMPEG,
                "-format_whitelist",
                FORMAT_WHITELIST_VIDEO,
                "-i",
                str(arq_in),
                "-vf",
                FILTRO_ESCALA_MAXIMA_FFMPEG,
                "-frames:v",
                "1",
                "-pix_fmt",
                "rgb24",
                "-f",
                "image2",
                "-vcodec",
                "ppm",
                padrao_out,
            ]
            try:
                proc_fb = subprocess.run(
                    cmd_fallback,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                    timeout=TIMEOUT_SUBPROCESSO_MIDIA_S,
                )
            except subprocess.TimeoutExpired as exc:
                raise ValueError(
                    f"ffmpeg excedeu o timeout de {TIMEOUT_SUBPROCESSO_MIDIA_S:g}s no fallback de 1 frame"
                ) from exc
            if proc_fb.returncode != 0:
                detalhe = proc_fb.stderr.decode("utf-8", errors="replace").strip()
                raise ValueError(f"Falha no fallback de 1 frame via ffmpeg: {detalhe}")
            arquivos = sorted(tmp.glob("frame_*.ppm"))

        if not arquivos:
            raise ValueError("Nenhum frame de vídeo pôde ser extraído do payload fornecido")

        frames = [_ler_ppm_p6_arquivo(arq) for arq in arquivos[:max_frames]]

    while len(frames) % temporal_patch_size != 0:
        frames.append(frames[-1].copy())

    return np.ascontiguousarray(np.stack(frames, axis=0), dtype=np.uint8)


def _rasterizar_pdf_pypdfium2_em_processo(
    dados: bytes,
    *,
    max_paginas: int,
    dpi: int,
) -> list[np.ndarray]:
    """Executa a rasterização de PDF via `pypdfium2` no processo atual, convertendo erros em `ValueError`.

    @param dados Bytes brutos do arquivo PDF.
    @param max_paginas Número máximo de páginas a rasterizar (`>= 1`).
    @param dpi Resolução em pontos por polegada (`>= 36`).
    @return Lista de arrays RGB `uint8` `[H, W, 3]`, um por página.
    @throws ValueError Se o PDF estiver corrompido, vazio, exceder `MAX_PIXELS_DECODIFICACAO` ou o PDFium falhar.
    """
    try:
        import pypdfium2 as pdfium  # type: ignore[import-not-found]
    except Exception as exc:
        raise RuntimeError("Biblioteca 'pypdfium2' não disponível no processo de rasterização") from exc

    try:
        doc = pdfium.PdfDocument(dados)
    except Exception as exc:
        raise ValueError(f"pypdfium2 falhou ao abrir PDF: {exc}") from exc

    try:
        total = min(len(doc), max_paginas)
        if total == 0:
            raise ValueError("PDF não contém páginas")
        escala_base = float(dpi) / 72.0
        paginas: list[np.ndarray] = []
        for idx in range(total):
            pagina = doc[idx]
            bitmap = None
            try:
                escala = escala_base
                if hasattr(pagina, "get_size"):
                    try:
                        w_pt, h_pt = pagina.get_size()
                        maior_pt = max(float(w_pt), float(h_pt))
                        if maior_pt > 0.0 and maior_pt * escala > float(MAX_DIMENSAO_SAIDA_MIDIA):
                            escala = float(MAX_DIMENSAO_SAIDA_MIDIA) / maior_pt
                    except Exception:
                        pass
                # `rev_byteorder=True` instrui PDFium a entregar RGB/RGBA em vez do BGR/BGRA nativo.
                bitmap = pagina.render(scale=escala, rev_byteorder=True)
                arr = np.asarray(bitmap.to_numpy(), dtype=np.uint8)
                modo = str(getattr(bitmap, "mode", "") or "").upper()
                if arr.ndim == 3 and arr.shape[2] == 3:
                    if modo == "BGR":
                        arr_rgb = arr[:, :, ::-1].copy()
                    else:
                        arr_rgb = arr
                elif arr.ndim == 3 and arr.shape[2] == 4:
                    if modo in ("BGRA", "BGRX"):
                        arr_rgb = arr[:, :, 2::-1].copy()
                    elif modo in ("RGBA", "RGBX"):
                        arr_rgb = arr[:, :, :3].copy()
                    elif hasattr(bitmap, "to_pil"):
                        arr_rgb = np.asarray(bitmap.to_pil().convert("RGB"), dtype=np.uint8)
                    else:
                        arr_rgb = arr[:, :, :3].copy()
                elif arr.ndim == 2:
                    arr_rgb = np.repeat(arr[:, :, None], 3, axis=2)
                else:
                    arr_rgb = np.asarray(bitmap.to_pil().convert("RGB"), dtype=np.uint8)
                if arr_rgb.shape[0] * arr_rgb.shape[1] > MAX_PIXELS_DECODIFICACAO:
                    raise ValueError("image exceeds maximum allowed pixel count")
                paginas.append(np.ascontiguousarray(arr_rgb, dtype=np.uint8))
            finally:
                if bitmap is not None:
                    bitmap.close()
                pagina.close()
        return paginas
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"pypdfium2 falhou ao rasterizar PDF: {exc}") from exc
    finally:
        doc.close()


def _rasterizar_pdf_pypdfium2_subprocesso(
    dados: bytes,
    *,
    max_paginas: int,
    dpi: int,
) -> list[np.ndarray]:
    """Isola a execução do backend `pypdfium2` em subprocesso com timeout rígido e conversão fail-loud para `ValueError`.

    @param dados Bytes brutos do arquivo PDF.
    @param max_paginas Número máximo de páginas a rasterizar (`>= 1`).
    @param dpi Resolução em pontos por polegada (`>= 36`).
    @return Lista de arrays RGB `uint8` `[H, W, 3]`, lidos via `_ler_ppm_p6_arquivo`.
    @throws ValueError Em caso de timeout, crash/segfault (`returncode != 0`) ou `PdfiumError`.
    @llmdoc Protege o worker residente contra travamento infinito ou segfault em C++ do PDFium executando
            este próprio módulo em modo `--worker-pypdfium2` dentro de `tempfile.TemporaryDirectory()`.
    """
    with tempfile.TemporaryDirectory(prefix="qwen_pdf_pdfium_") as tmpdir:
        tmp = Path(tmpdir)
        arq_pdf = tmp / "entrada.pdf"
        arq_pdf.write_bytes(dados)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-pypdfium2",
            str(arq_pdf),
            str(tmp),
            str(int(max_paginas)),
            str(int(dpi)),
        ]
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
                timeout=TIMEOUT_SUBPROCESSO_MIDIA_S,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError(
                f"pypdfium2 excedeu o timeout de {TIMEOUT_SUBPROCESSO_MIDIA_S:g}s ao rasterizar PDF"
            ) from exc
        if proc.returncode != 0:
            detalhe = proc.stderr.decode("utf-8", errors="replace").strip()
            raise ValueError(f"pypdfium2 falhou ao rasterizar PDF (rc={proc.returncode}): {detalhe}")
        arquivos = sorted(tmp.glob("pagina_*.ppm"))
        if not arquivos:
            raise ValueError("pypdfium2 não produziu nenhuma página a partir do PDF")
        return [_ler_ppm_p6_arquivo(arq) for arq in arquivos[:max_paginas]]


def _cli_worker_pypdfium2(argv: Sequence[str]) -> int:
    """Ponto de entrada interno de subprocesso isolado para rasterização segura de PDF via `pypdfium2`."""
    if len(argv) != 5 or argv[0] != "--worker-pypdfium2":
        sys.stderr.write("Uso interno: --worker-pypdfium2 <entrada.pdf> <dir_saida> <max_paginas> <dpi>\n")
        return 2
    arq_pdf = Path(argv[1])
    dir_saida = Path(argv[2])
    try:
        max_paginas = int(argv[3])
        dpi = int(argv[4])
        dados = arq_pdf.read_bytes()
        paginas = _rasterizar_pdf_pypdfium2_em_processo(dados, max_paginas=max_paginas, dpi=dpi)
        for idx, arr_rgb in enumerate(paginas, start=1):
            _escrever_ppm_p6_arquivo(dir_saida / f"pagina_{idx:04d}.ppm", arr_rgb)
        return 0
    except Exception as exc:
        sys.stderr.write(f"{type(exc).__name__}: {exc}\n")
        return 1


def rasterizar_pdf_bytes(
    dados: bytes,
    *,
    max_paginas: int = 16,
    dpi: int = 150,
) -> list[np.ndarray]:
    """Rasteriza páginas de um PDF escaneado em imagens RGB `uint8` `[H, W, 3]`.

    @param dados Bytes brutos do arquivo PDF.
    @param max_paginas Número máximo de páginas a rasterizar (`>= 1`).
    @param dpi Resolução em pontos por polegada (`>= 36`).
    @return Lista de arrays RGB `uint8` `[H, W, 3]`, um por página rasterizada.
    @throws ValueError Se `dados` estiver vazio, parâmetros forem inválidos, houver timeout ou o PDF estiver corrompido.
    @throws RuntimeError Se nenhum backend (`pdftoppm`, `pypdfium2` ou `gs`) estiver disponível.
    @llmdoc Ordem de prioridade: `pdftoppm` (PPM nativo, `-scale-to 2048`), `pypdfium2` isolado em subprocesso
            com timeout rígido e Ghostscript `gs` (`ppmraw` preservando proporção real + redimensionamento
            proporcional para lado máximo `MAX_DIMENSAO_SAIDA_MIDIA = 2048`). Falha explicitamente (`RuntimeError`)
            se nenhuma ferramenta existir.
    """
    if not dados:
        raise ValueError("Bytes de PDF vazios")
    if max_paginas <= 0:
        raise ValueError(f"max_paginas deve ser positivo, recebido {max_paginas}")
    if dpi < 36:
        raise ValueError(f"dpi inválido (mínimo 36): {dpi}")

    pdftoppm_bin = shutil.which("pdftoppm")
    if pdftoppm_bin is not None:
        with tempfile.TemporaryDirectory(prefix="qwen_pdf_") as tmpdir:
            tmp = Path(tmpdir)
            arq_pdf = tmp / "entrada.pdf"
            arq_pdf.write_bytes(dados)
            prefixo = str(tmp / "pagina")
            try:
                proc = subprocess.run(
                    [
                        pdftoppm_bin,
                        "-r",
                        str(int(dpi)),
                        "-scale-to",
                        str(MAX_DIMENSAO_SAIDA_MIDIA),
                        "-f",
                        "1",
                        "-l",
                        str(int(max_paginas)),
                        str(arq_pdf),
                        prefixo,
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                    timeout=TIMEOUT_SUBPROCESSO_MIDIA_S,
                )
            except subprocess.TimeoutExpired as exc:
                raise ValueError(
                    f"pdftoppm excedeu o timeout de {TIMEOUT_SUBPROCESSO_MIDIA_S:g}s ao rasterizar PDF"
                ) from exc
            if proc.returncode != 0:
                detalhe = proc.stderr.decode("utf-8", errors="replace").strip()
                raise ValueError(f"pdftoppm falhou ao rasterizar PDF (rc={proc.returncode}): {detalhe}")
            arquivos = sorted(tmp.glob("pagina-*.ppm"))
            if not arquivos:
                raise ValueError("pdftoppm não produziu nenhuma página a partir do PDF")
            return [_ler_ppm_p6_arquivo(arq) for arq in arquivos[:max_paginas]]

    try:
        import pypdfium2 as pdfium  # type: ignore[import-not-found]
    except Exception:
        pdfium = None

    if pdfium is not None:
        return _rasterizar_pdf_pypdfium2_subprocesso(dados, max_paginas=max_paginas, dpi=dpi)

    gs_bin = shutil.which("gs")
    if gs_bin is not None:
        with tempfile.TemporaryDirectory(prefix="qwen_pdf_gs_") as tmpdir:
            tmp = Path(tmpdir)
            arq_pdf = tmp / "entrada.pdf"
            arq_pdf.write_bytes(dados)
            padrao_out = str(tmp / "pagina_%04d.ppm")
            dpi_efetivo = min(int(dpi), MAX_DPI_GS)
            try:
                proc = subprocess.run(
                    [
                        gs_bin,
                        "-dNOPAUSE",
                        "-dBATCH",
                        "-dSAFER",
                        "-q",
                        "-sDEVICE=ppmraw",
                        f"-r{dpi_efetivo}",
                        "-dMaxBitmap=64000000",
                        "-dFirstPage=1",
                        f"-dLastPage={int(max_paginas)}",
                        f"-sOutputFile={padrao_out}",
                        str(arq_pdf),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                    timeout=TIMEOUT_SUBPROCESSO_MIDIA_S,
                )
            except subprocess.TimeoutExpired as exc:
                raise ValueError(
                    f"Ghostscript (gs) excedeu o timeout de {TIMEOUT_SUBPROCESSO_MIDIA_S:g}s ao rasterizar PDF"
                ) from exc
            if proc.returncode != 0:
                detalhe = proc.stderr.decode("utf-8", errors="replace").strip()
                raise ValueError(f"Ghostscript (gs) falhou ao rasterizar PDF (rc={proc.returncode}): {detalhe}")
            arquivos = sorted(tmp.glob("pagina_*.ppm"))
            if not arquivos:
                raise ValueError("Ghostscript (gs) não produziu nenhuma página a partir do PDF")
            paginas_gs: list[np.ndarray] = []
            for arq in arquivos[:max_paginas]:
                img = _ler_ppm_p6_arquivo(arq)
                h_pg, w_pg = int(img.shape[0]), int(img.shape[1])
                maior = max(h_pg, w_pg)
                if maior > MAX_DIMENSAO_SAIDA_MIDIA:
                    escala = float(MAX_DIMENSAO_SAIDA_MIDIA) / float(maior)
                    h_novo = max(1, int(round(h_pg * escala)))
                    w_novo = max(1, int(round(w_pg * escala)))
                    img = redimensionar_imagem_rgb(img, h_novo, w_novo)
                paginas_gs.append(img)
            return paginas_gs

    raise RuntimeError(
        "Nenhuma ferramenta de rasterização de PDF disponível: instale 'pdftoppm' (poppler-utils), "
        "'pypdfium2' ou Ghostscript ('gs')."
    )


def hash_midias_blake2b(
    midias: Sequence[bytes | bytearray | memoryview | np.ndarray | MidiaProcessada],
) -> bytes:
    """Calcula hash BLAKE2b estável de 16 bytes dos conteúdos binários de uma lista de mídias.

    @param midias Sequência ordenada de payloads binários (`bytes`/`bytearray`/`memoryview`),
           arrays NumPy ou objetos `MidiaProcessada`.
    @return Digest `bytes` de exatamente 16 bytes para composição da chave do cache de prefixo
            HBM3 / Tier 2 RAM (evita colisão entre imagens distintas com mesma contagem de `<|image_pad|>`).
    @throws TypeError Se algum item da sequência não for de um tipo suportado.
    @llmdoc Usa separação estrutural por domínio, índice, tag de tipo, shape/dtype e tamanho em bytes
            para evitar ambiguidades de concatenação (`[b"ab", b"c"] != [b"a", b"bc"]`).
    """
    h = hashlib.blake2b(digest_size=16)
    h.update(b"qwen_visao_midias_v1|")
    h.update(len(midias).to_bytes(8, "little", signed=False))
    for item in midias:
        if isinstance(item, MidiaProcessada):
            h.update(b"M")
            tipo_b = item.tipo.encode("utf-8")
            h.update(len(tipo_b).to_bytes(4, "little"))
            h.update(tipo_b)
            for dim in item.grid_thw:
                h.update(int(dim).to_bytes(8, "little", signed=False))
            h.update(len(item.digest_blake2b).to_bytes(4, "little"))
            h.update(item.digest_blake2b)
        elif isinstance(item, (bytes, bytearray, memoryview)):
            buf = memoryview(item)
            h.update(b"B")
            h.update(len(buf).to_bytes(8, "little", signed=False))
            h.update(buf)
        elif isinstance(item, np.ndarray):
            arr = np.ascontiguousarray(item)
            h.update(b"A")
            dtype_b = arr.dtype.str.encode("ascii")
            h.update(len(dtype_b).to_bytes(4, "little"))
            h.update(dtype_b)
            h.update(len(arr.shape).to_bytes(4, "little"))
            for dim in arr.shape:
                h.update(int(dim).to_bytes(8, "little", signed=False))
            bruto = arr.view(np.uint8).ravel()
            h.update(len(bruto).to_bytes(8, "little", signed=False))
            h.update(bruto.tobytes())
        else:
            raise TypeError(f"Tipo de mídia não suportado em hash_midias_blake2b: {type(item).__name__}")
    return h.digest()


class PreprocessadorMultimodalQwen:
    """Pré-processador puro (CPU) de imagens, vídeos e PDFs escaneados para o ViT Qwen3.8/Qwen4.

    @llmdoc Não depende de `transformers`, ATOM ou GPU. Produz `MidiaProcessada` com patches prontos
            para `TorreVisualQwenMI300` e digest BLAKE2b de 16 bytes para cache de prefixo.
    """

    def __init__(self, cfg: ConfigVisaoQwen) -> None:
        self.cfg = cfg

    def processar_imagem_rgb(
        self,
        imagem_rgb: np.ndarray,
        *,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        bytes_origem: bytes | None = None,
    ) -> MidiaProcessada:
        """Redimensiona, normaliza e patchifica uma imagem RGB `[H, W, 3]`.

        @param imagem_rgb Array RGB `uint8` `[H, W, 3]`.
        @param min_pixels Sobrescrita opcional de `cfg.min_pixels_imagem`.
        @param max_pixels Sobrescrita opcional de `cfg.max_pixels_imagem`.
        @param bytes_origem Bytes brutos originais (usados no digest BLAKE2b quando fornecidos).
        @return `MidiaProcessada` com `tipo="imagem"` e `grid_thw=(1, H//patch, W//patch)`.
        """
        if imagem_rgb.ndim != 3 or imagem_rgb.shape[2] != self.cfg.in_channels:
            raise ValueError(
                f"Imagem RGB esperada [H, W, {self.cfg.in_channels}], recebido {imagem_rgb.shape}"
            )
        h_orig, w_orig = int(imagem_rgb.shape[0]), int(imagem_rgb.shape[1])
        h_novo, w_novo = redimensionar_inteligente(
            h_orig,
            w_orig,
            fator=self.cfg.fator_espacial,
            min_pixels=self.cfg.min_pixels_imagem if min_pixels is None else min_pixels,
            max_pixels=self.cfg.max_pixels_imagem if max_pixels is None else max_pixels,
        )
        img_redim = redimensionar_imagem_rgb(imagem_rgb, h_novo, w_novo)
        patches, grid_thw = patchificar_frames_rgb(img_redim[None, ...], self.cfg)
        num_tokens = (grid_thw[0] * grid_thw[1] * grid_thw[2]) // self.cfg.unidade_merge
        h_digest = hashlib.blake2b(digest_size=16)
        h_digest.update(b"img|")
        if bytes_origem is not None:
            h_digest.update(b"bytes|")
            h_digest.update(bytes_origem)
        else:
            arr_hash = np.ascontiguousarray(imagem_rgb)
            h_digest.update(f"arr|shape={arr_hash.shape}|dtype={arr_hash.dtype}|".encode("ascii"))
            h_digest.update(arr_hash.tobytes())
        digest = h_digest.digest()
        return MidiaProcessada(
            tipo="imagem",
            pixel_values=patches,
            grid_thw=grid_thw,
            num_tokens_llm=num_tokens,
            digest_blake2b=digest,
        )

    def processar_imagem_bytes(
        self,
        dados: bytes,
        *,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
    ) -> MidiaProcessada:
        """Decodifica e pré-processa uma imagem a partir de bytes brutos (PNG/JPEG/WebP/GIF/BMP)."""
        img_rgb = decodificar_imagem_bytes(dados)
        return self.processar_imagem_rgb(
            img_rgb,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            bytes_origem=dados,
        )

    def processar_video_frames(
        self,
        frames_rgb: np.ndarray,
        *,
        min_pixels_video: int | None = None,
        max_pixels_video: int | None = None,
        bytes_origem: bytes | None = None,
        fps_alvo: float | None = None,
        max_frames: int | None = None,
    ) -> MidiaProcessada:
        """Redimensiona sob orçamento de vídeo, normaliza e patchifica frames RGB `[T, H, W, 3]`.

        @param frames_rgb Array `[T, H, W, 3]` em `uint8`.
        @param min_pixels_video Orçamento mínimo total de pixels ao longo do vídeo (dividido pelos frames).
        @param max_pixels_video Orçamento máximo total de pixels ao longo do vídeo (dividido pelos frames).
        @param bytes_origem Bytes brutos originais do vídeo (quando disponíveis).
        @param fps_alvo Taxa de amostragem usada na extração (incluída no `digest_blake2b` para evitar colisão).
        @param max_frames Limite máximo de frames usado na extração (incluído no `digest_blake2b`).
        @return `MidiaProcessada` com `tipo="video"` e `grid_thw=(T_par//T_p, H//P, W//P)`.
        @llmdoc Garante contagem de frames múltipla de `temporal_patch_size` duplicando o último frame quando
                ímpar, e aplica `redimensionar_inteligente` respeitando o orçamento de pixels por frame.
        """
        arr = np.asarray(frames_rgb)
        if arr.ndim != 4 or arr.shape[0] <= 0 or arr.shape[3] != self.cfg.in_channels:
            raise ValueError(
                f"frames_rgb de vídeo esperado [T, H, W, {self.cfg.in_channels}], recebido {arr.shape}"
            )
        t_orig, h_orig, w_orig, _ = arr.shape
        resto = t_orig % self.cfg.temporal_patch_size
        if resto != 0:
            faltam = self.cfg.temporal_patch_size - resto
            arr = np.concatenate([arr, np.repeat(arr[-1:], faltam, axis=0)], axis=0)
        t_par = int(arr.shape[0])

        min_tot = self.cfg.min_pixels_video if min_pixels_video is None else min_pixels_video
        max_tot = self.cfg.max_pixels_video if max_pixels_video is None else max_pixels_video
        fator = self.cfg.fator_espacial
        area_min_fator = fator * fator
        max_frame = max(area_min_fator, max_tot // t_par)
        min_frame = min(max_frame, max(area_min_fator, min_tot // t_par))

        h_novo, w_novo = redimensionar_inteligente(
            h_orig,
            w_orig,
            fator=fator,
            min_pixels=min_frame,
            max_pixels=max_frame,
        )
        redim = np.stack([redimensionar_imagem_rgb(arr[i], h_novo, w_novo) for i in range(t_par)], axis=0)
        patches, grid_thw = patchificar_frames_rgb(redim, self.cfg)
        num_tokens = (grid_thw[0] * grid_thw[1] * grid_thw[2]) // self.cfg.unidade_merge
        h_digest = hashlib.blake2b(digest_size=16)
        h_digest.update(b"vid|")
        fps_tag = "none" if fps_alvo is None else f"{float(fps_alvo):.12g}"
        max_f_tag = "none" if max_frames is None else str(int(max_frames))
        h_digest.update(f"fps={fps_tag}|max_frames={max_f_tag}|".encode("ascii"))
        if bytes_origem is not None:
            h_digest.update(b"bytes|")
            h_digest.update(bytes_origem)
        else:
            arr_hash = np.ascontiguousarray(arr)
            h_digest.update(f"arr|shape={arr_hash.shape}|dtype={arr_hash.dtype}|".encode("ascii"))
            h_digest.update(arr_hash.tobytes())
        digest = h_digest.digest()
        return MidiaProcessada(
            tipo="video",
            pixel_values=patches,
            grid_thw=grid_thw,
            num_tokens_llm=num_tokens,
            digest_blake2b=digest,
        )

    def processar_video_bytes(
        self,
        dados: bytes,
        *,
        fps_alvo: float = 2.0,
        max_frames: int = 32,
        min_pixels_video: int | None = None,
        max_pixels_video: int | None = None,
    ) -> MidiaProcessada:
        """Extrai frames via `ffmpeg` e pré-processa um vídeo a partir de bytes brutos."""
        frames = decodificar_video_bytes(
            dados,
            fps_alvo=fps_alvo,
            max_frames=max_frames,
            temporal_patch_size=self.cfg.temporal_patch_size,
        )
        return self.processar_video_frames(
            frames,
            min_pixels_video=min_pixels_video,
            max_pixels_video=max_pixels_video,
            bytes_origem=dados,
            fps_alvo=fps_alvo,
            max_frames=max_frames,
        )

    def processar_pdf_bytes(
        self,
        dados: bytes,
        *,
        max_paginas: int = 16,
        dpi: int = 150,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
    ) -> list[MidiaProcessada]:
        """Rasteriza páginas de um PDF escaneado e retorna cada página como `MidiaProcessada` de imagem."""
        paginas = rasterizar_pdf_bytes(dados, max_paginas=max_paginas, dpi=dpi)
        saida: list[MidiaProcessada] = []
        for idx, img_rgb in enumerate(paginas):
            midia = self.processar_imagem_rgb(
                img_rgb,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                bytes_origem=hashlib.blake2b(dados + f"|pag:{idx}|dpi:{dpi}".encode("ascii"), digest_size=32).digest(),
            )
            saida.append(midia)
        return saida


# =================================================================================================
# 3. Expansão de placeholders e 3D M-RoPE
# =================================================================================================


def _validar_grid_thw(grid: tuple[int, int, int], merge: int, rotulo: str) -> tuple[int, int, int]:
    """Valida uma tupla `(t, h, w)` garantindo positividade e divisibilidade espacial por `merge`."""
    if len(grid) != 3:
        raise ValueError(f"{rotulo}: esperado (t, h, w), recebido {grid}")
    t, h, w = int(grid[0]), int(grid[1]), int(grid[2])
    if t <= 0 or h <= 0 or w <= 0:
        raise ValueError(f"{rotulo}: dimensões devem ser positivas, recebido {(t, h, w)}")
    if h % merge != 0 or w % merge != 0:
        raise ValueError(
            f"{rotulo}: h ({h}) e w ({w}) devem ser múltiplos de spatial_merge_size ({merge})"
        )
    return t, h, w


def expandir_tokens_midia(
    input_ids: Sequence[int],
    grids_imagem: Sequence[tuple[int, int, int]],
    grids_video: Sequence[tuple[int, int, int]],
    cfg: ConfigVisaoQwen,
) -> list[int]:
    """Substitui cada placeholder `image_token_id` / `video_token_id` pela contagem comprimida de tokens visuais.

    @param input_ids Sequência original de IDs de token contendo 1 token placeholder por mídia.
    @param grids_imagem Lista de `(t, h, w)` na ordem em que os placeholders de imagem aparecem.
    @param grids_video Lista de `(t, h, w)` na ordem em que os placeholders de vídeo aparecem.
    @param cfg Configuração visual `ConfigVisaoQwen`.
    @return Nova lista `list[int]` expandida pronta para embedding de texto + injeção visual.
    @throws ValueError Se o número de placeholders em `input_ids` divergir do número de grids fornecidos
            ou se qualquer grid não for divisível por `spatial_merge_size`.
    @llmdoc Cada ocorrência de `image_token_id` (248056) ou `video_token_id` (248057) vira exatamente
            `(t * h * w) // (spatial_merge_size ** 2)` tokens consecutivos do mesmo ID.
    """
    merge = cfg.spatial_merge_size
    unidade = cfg.unidade_merge
    img_id = int(cfg.image_token_id)
    vid_id = int(cfg.video_token_id)
    ids_arr = np.asarray(input_ids, dtype=np.int64).reshape(-1)
    n_ids = int(ids_arr.shape[0])
    pos_vis = np.flatnonzero((ids_arr == img_id) | (ids_arr == vid_id))

    if pos_vis.size == 0:
        if grids_imagem:
            raise ValueError(
                f"grids_imagem excedentes não consumidos: consumidos 0, fornecidos {len(grids_imagem)}"
            )
        if grids_video:
            raise ValueError(
                f"grids_video excedentes não consumidos: consumidos 0, fornecidos {len(grids_video)}"
            )
        return ids_arr.tolist()

    ids_lista = ids_arr.tolist()
    idx_img = 0
    idx_vid = 0
    cursor = 0
    expandidos: list[int] = []

    for pos_np in pos_vis.tolist():
        if pos_np > cursor:
            expandidos.extend(ids_lista[cursor:pos_np])
        tid = ids_lista[pos_np]
        if tid == img_id:
            if idx_img >= len(grids_imagem):
                raise ValueError(
                    f"Mais placeholders de imagem em input_ids do que grids_imagem ({len(grids_imagem)})"
                )
            t, h, w = _validar_grid_thw(grids_imagem[idx_img], merge, f"grids_imagem[{idx_img}]")
            idx_img += 1
            n_toks = (t * h * w) // unidade
            expandidos.extend([img_id] * n_toks)
        else:
            if idx_vid >= len(grids_video):
                raise ValueError(
                    f"Mais placeholders de vídeo em input_ids do que grids_video ({len(grids_video)})"
                )
            t, h, w = _validar_grid_thw(grids_video[idx_vid], merge, f"grids_video[{idx_vid}]")
            idx_vid += 1
            n_toks = (t * h * w) // unidade
            expandidos.extend([vid_id] * n_toks)
        cursor = pos_np + 1

    if cursor < n_ids:
        expandidos.extend(ids_lista[cursor:])

    if idx_img != len(grids_imagem):
        raise ValueError(
            f"grids_imagem excedentes não consumidos: consumidos {idx_img}, fornecidos {len(grids_imagem)}"
        )
    if idx_vid != len(grids_video):
        raise ValueError(
            f"grids_video excedentes não consumidos: consumidos {idx_vid}, fornecidos {len(grids_video)}"
        )
    return expandidos


def calcular_posicoes_mrope_3d(
    input_ids_expandidos: Sequence[int] | np.ndarray,
    grids_imagem: Sequence[tuple[int, int, int]] | None,
    grids_video: Sequence[tuple[int, int, int]] | None,
    cfg: ConfigVisaoQwen,
    *,
    inicio_pos_rope: int = 0,
) -> tuple[np.ndarray, int]:
    """Calcula posições 3D M-RoPE `[3, L]` (`[T, H, W]`, `int64`) e `mrope_delta` exatos.

    @param input_ids_expandidos Sequência já expandida de comprimento `L`.
    @param grids_imagem Grids `(t, h, w)` das imagens na ordem de aparição (ou `None`/vazio).
    @param grids_video Grids `(t, h, w)` dos vídeos na ordem de aparição (ou `None`/vazio).
    @param cfg Configuração visual `ConfigVisaoQwen`.
    @param inicio_pos_rope Posição RoPE inicial (`0` no primeiro turno; em turnos incrementais,
           `pos_anterior_max + 1 = pos_logica_inicial + mrope_delta_acumulado`).
    @return Tupla `(pos_3d, mrope_delta)` onde `pos_3d` é `np.ndarray` de forma `[3, L]` (`int64`, eixos
            `[0]=T`, `[1]=H`, `[2]=W`) e `mrope_delta = int(pos_3d.max() + 1 - (inicio_pos_rope + L))`
            (igual a `pos_3d.max() + 1 - L` quando `inicio_pos_rope == 0`, ou `0` se `L == 0`).
    @throws ValueError Se contagens de tokens de imagem/vídeo e grids divergirem ou `inicio_pos_rope < 0`.
    @llmdoc Segue exatamente a matemática oficial de `Qwen4ExpModel.get_rope_index` / `Qwen3_5Model.get_rope_index` /
            `Qwen3VLModel.get_rope_index` (`transformers`):
            - Texto puro (`sem mídia`): `pos_3d[0]==pos_3d[1]==pos_3d[2]==arange(L) + inicio_pos_rope` e `mrope_delta == 0`.
            - Tokens `<|vision_start|>` e `<|vision_end|>` recebem coordenadas 1D de texto antes/depois do bloco visual.
            - Vídeos com `grid_thw = (t, h, w)` são sempre desdobrados em `t` frames `(1, h, w)` (tanto em blocos
              separados por timestamps quanto em bloco contíguo único), com cada frame começando em `max_anterior + 1`
              (`proximo_st_idx += max(llm_h, llm_w)`) e com `T`, `H` e `W` ancorados nesse início.
    """
    if inicio_pos_rope < 0:
        raise ValueError(f"inicio_pos_rope deve ser >= 0, recebido {inicio_pos_rope}")
    ids = np.asarray(input_ids_expandidos, dtype=np.int64).reshape(-1)
    comp = int(ids.shape[0])
    lista_img = list(grids_imagem) if grids_imagem is not None else []
    lista_vid = list(grids_video) if grids_video is not None else []

    if comp == 0:
        if lista_img or lista_vid:
            raise ValueError("input_ids_expandidos vazio, mas grids de imagem/vídeo foram fornecidos")
        return np.zeros((3, 0), dtype=np.int64), 0

    img_id = int(cfg.image_token_id)
    vid_id = int(cfg.video_token_id)
    pos_vis = np.flatnonzero((ids == img_id) | (ids == vid_id))
    if not lista_img and not lista_vid:
        if pos_vis.size > 0:
            raise ValueError(
                "input_ids_expandidos contém tokens de imagem/vídeo sem grids_imagem/grids_video correspondentes"
            )
        base = np.arange(comp, dtype=np.int64) + int(inicio_pos_rope)
        pos_3d = np.stack([base, base, base], axis=0)
        return pos_3d, 0

    merge = cfg.spatial_merge_size
    grids_img_val = [_validar_grid_thw(g, merge, f"grids_imagem[{i}]") for i, g in enumerate(lista_img)]
    grids_vid_val = [_validar_grid_thw(g, merge, f"grids_video[{i}]") for i, g in enumerate(lista_vid)]

    idx_img = 0
    idx_vid = 0
    vid_frames_restantes = 0
    vid_grid_hw_atual = (0, 0)

    blocos: list[np.ndarray] = []
    proximo_st_idx = int(inicio_pos_rope)
    pos_cursor = 0

    if pos_vis.size > 0:
        vis_toks = ids[pos_vis]
        quebras = np.flatnonzero((np.diff(pos_vis) != 1) | (vis_toks[1:] != vis_toks[:-1])) + 1
        inicios_runs = np.concatenate((np.array([0], dtype=np.int64), quebras))
        fins_runs = np.concatenate((quebras, np.array([pos_vis.size], dtype=np.int64)))

        for r_ini, r_fim in zip(inicios_runs.tolist(), fins_runs.tolist()):
            run_start = int(pos_vis[r_ini])
            run_end = int(pos_vis[r_fim - 1]) + 1
            if run_start > pos_cursor:
                text_len = run_start - pos_cursor
                seg = np.arange(text_len, dtype=np.int64) + proximo_st_idx
                blocos.append(np.stack([seg, seg, seg], axis=0))
                proximo_st_idx = proximo_st_idx + text_len

            tok = int(vis_toks[r_ini])
            run_len = run_end - run_start
            if tok == img_id:
                if idx_img >= len(grids_img_val):
                    raise ValueError(
                        f"Run de image_token_id na posição {run_start} sem entrada correspondente em grids_imagem"
                    )
                t, h, w = grids_img_val[idx_img]
                idx_img += 1
                llm_t, llm_h, llm_w = t, h // merge, w // merge
                esperado = llm_t * llm_h * llm_w
                if run_len != esperado:
                    raise ValueError(
                        f"Run de imagem #{idx_img - 1} tem {run_len} tokens, mas grid {(t, h, w)} "
                        f"exige {esperado} tokens (llm_thw={(llm_t, llm_h, llm_w)})"
                    )
                t_idx = np.repeat(np.arange(llm_t, dtype=np.int64), llm_h * llm_w) + proximo_st_idx
                h_idx = np.tile(np.repeat(np.arange(llm_h, dtype=np.int64), llm_w), llm_t) + proximo_st_idx
                w_idx = np.tile(np.arange(llm_w, dtype=np.int64), llm_t * llm_h) + proximo_st_idx
                blocos.append(np.stack([t_idx, h_idx, w_idx], axis=0))
                proximo_st_idx = proximo_st_idx + max(llm_t, llm_h, llm_w)
            else:
                if vid_frames_restantes > 0:
                    llm_h, llm_w = vid_grid_hw_atual
                    esperado_frame = llm_h * llm_w
                    if run_len != esperado_frame:
                        raise ValueError(
                            f"Bloco por frame de vídeo na posição {run_start} tem {run_len} tokens, "
                            f"esperado {esperado_frame}"
                        )
                    num_frames_run = 1
                    vid_frames_restantes -= 1
                else:
                    if idx_vid >= len(grids_vid_val):
                        raise ValueError(
                            f"Run de video_token_id na posição {run_start} sem entrada correspondente em grids_video"
                        )
                    t, h, w = grids_vid_val[idx_vid]
                    idx_vid += 1
                    llm_h, llm_w = h // merge, w // merge
                    esperado_frame = llm_h * llm_w
                    esperado_total = t * esperado_frame
                    if run_len == esperado_total:
                        # Desdobra `(t, h, w)` em `t` frames `(1, h, w)` conforme Qwen3-VL / Qwen3.5 / Qwen4.
                        num_frames_run = t
                    elif t > 1 and run_len == esperado_frame:
                        # Layout Qwen3-VL / Qwen3.5 / Qwen4 com timestamps entre frames: t blocos de `(1, llm_h, llm_w)`.
                        num_frames_run = 1
                        vid_frames_restantes = t - 1
                        vid_grid_hw_atual = (llm_h, llm_w)
                    else:
                        raise ValueError(
                            f"Run de vídeo #{idx_vid - 1} tem {run_len} tokens, mas grid {(t, h, w)} "
                            f"exige {esperado_total} (bloco único) ou {esperado_frame} (por frame)"
                        )

                frame_tokens = llm_h * llm_w
                h_base = np.repeat(np.arange(llm_h, dtype=np.int64), llm_w)
                w_base = np.tile(np.arange(llm_w, dtype=np.int64), llm_h)
                passo_frame = max(llm_h, llm_w)
                for _ in range(num_frames_run):
                    t_idx = np.full(frame_tokens, proximo_st_idx, dtype=np.int64)
                    h_idx = h_base + proximo_st_idx
                    w_idx = w_base + proximo_st_idx
                    blocos.append(np.stack([t_idx, h_idx, w_idx], axis=0))
                    proximo_st_idx = proximo_st_idx + passo_frame
            pos_cursor = run_end

    if pos_cursor < comp:
        text_len = comp - pos_cursor
        seg = np.arange(text_len, dtype=np.int64) + proximo_st_idx
        blocos.append(np.stack([seg, seg, seg], axis=0))
        proximo_st_idx = proximo_st_idx + text_len

    if idx_img != len(grids_img_val):
        raise ValueError(
            f"grids_imagem não consumidos integralmente: usados {idx_img} de {len(grids_img_val)}"
        )
    if idx_vid != len(grids_vid_val) or vid_frames_restantes != 0:
        raise ValueError(
            f"grids_video não consumidos integralmente: usados {idx_vid} de {len(grids_vid_val)}, "
            f"frames restantes={vid_frames_restantes}"
        )

    pos_3d = np.ascontiguousarray(np.concatenate(blocos, axis=1), dtype=np.int64)
    mrope_delta = int(pos_3d.max()) + 1 - (int(inicio_pos_rope) + comp)
    return pos_3d, mrope_delta


def montar_cos_sin_mrope_3d(
    pos_3d: np.ndarray | torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    mrope_section: tuple[int, int, int] = (11, 11, 10),
    interleaved: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Monta `(cos, sin)` `[L, half]` combinando os 3 eixos `[T, H, W]` conforme regra exata de `persistente.hip`.

    @param pos_3d Array ou Tensor `[3, L]` (`int64`) com posições `[T, H, W]` por token.
    @param cos_cache Tabela RoPE pré-calculada `[max_pos, half]` (ex.: `[262144, 32]` BF16).
    @param sin_cache Tabela RoPE pré-calculada `[max_pos, half]` com mesmo shape/dtype/device de `cos_cache`.
    @param mrope_section Tupla `(section_t, section_h, section_w)` somando `half` (padrão `(11, 11, 10)`).
    @param interleaved Se `True`, usa intercalação `T, H, W, T, H, W, ...` idêntica a `persistente.hip:842-846`.
    @return Tupla `(cos_out, sin_out)` contíguos de shape `[L, half]`, mesmo `dtype` e `device` de `cos_cache`.
    @throws ValueError Se shapes, `mrope_section` ou limites de posição em `cos_cache` forem inválidos.
    @llmdoc Regra exata conferida contra `native/gfx942/persistente.hip:842-847` e
            `referencias/atom/atom/model_ops/qwen4_exp/ops/qsa.py:251-259`:
            - `interleaved=True`: `axis=0` (padrão); se `freq % 3 == 1 and freq < 3 * section_h` -> `axis=1`;
              se `freq % 3 == 2 and freq < 3 * section_w` -> `axis=2`.
            - `interleaved=False`: `[0, section_t) -> 0`, `[section_t, section_t + section_h) -> 1`, restante -> `2`.
    """
    if cos_cache.ndim != 2 or sin_cache.shape != cos_cache.shape:
        raise ValueError(
            f"cos_cache e sin_cache devem ser 2D com mesmo shape, recebido {cos_cache.shape} e {sin_cache.shape}"
        )
    capacidade, half = int(cos_cache.shape[0]), int(cos_cache.shape[1])
    if len(mrope_section) != 3:
        raise ValueError(f"mrope_section deve ter 3 elementos, recebido {mrope_section}")
    sec_t, sec_h, sec_w = int(mrope_section[0]), int(mrope_section[1]), int(mrope_section[2])
    if sec_t < 0 or sec_h < 0 or sec_w < 0 or (sec_t + sec_h + sec_w) != half:
        raise ValueError(
            f"Soma de mrope_section {mrope_section} ({sec_t + sec_h + sec_w}) deve igualar half={half}"
        )

    device = cos_cache.device
    if isinstance(pos_3d, torch.Tensor):
        pos_t = pos_3d.to(device=device, dtype=torch.long)
    else:
        pos_t = torch.as_tensor(pos_3d, dtype=torch.long, device=device)

    if pos_t.ndim != 2 or pos_t.shape[0] != 3:
        raise ValueError(f"pos_3d deve ter shape [3, L], recebido {tuple(pos_t.shape)}")

    comp = int(pos_t.shape[1])
    if comp == 0:
        vazio = torch.empty((0, half), dtype=cos_cache.dtype, device=device)
        return vazio, vazio.clone()

    min_pos = int(pos_t.min().item())
    max_pos = int(pos_t.max().item())
    if min_pos < 0 or max_pos >= capacidade:
        raise ValueError(
            f"Posições M-RoPE fora da capacidade da tabela RoPE [0, {capacidade}): min={min_pos}, max={max_pos}"
        )

    freqs = torch.arange(half, device=device, dtype=torch.long)
    if interleaved:
        eixo = torch.zeros(half, device=device, dtype=torch.long)
        eixo = torch.where((freqs % 3 == 1) & (freqs < 3 * sec_h), torch.ones_like(eixo), eixo)
        eixo = torch.where((freqs % 3 == 2) & (freqs < 3 * sec_w), torch.full_like(eixo, 2), eixo)
    else:
        eixo = torch.where(
            freqs < sec_t,
            torch.zeros_like(freqs),
            torch.where(freqs < sec_t + sec_h, torch.ones_like(freqs), torch.full_like(freqs, 2)),
        )

    # pos_sel[token, freq] = pos_t[eixo[freq], token]
    pos_sel = pos_t[eixo].transpose(0, 1)  # [L, half]
    cos_out = cos_cache[pos_sel, freqs.unsqueeze(0)].to(dtype=cos_cache.dtype).contiguous()
    sin_out = sin_cache[pos_sel, freqs.unsqueeze(0)].to(dtype=sin_cache.dtype).contiguous()
    return cos_out, sin_out


# =================================================================================================
# 4. Torre Visual PyTorch/ROCm standalone (zero ATOM, zero aiter)
# =================================================================================================


def _rotacionar_metade(x: torch.Tensor) -> torch.Tensor:
    """Rotaciona metades do último eixo (`[-x2, x1]`) para aplicação de RoPE NeoX 2D."""
    metade = x.shape[-1] // 2
    x1 = x[..., :metade]
    x2 = x[..., metade:]
    return torch.cat((-x2, x1), dim=-1)


def _aplicar_rope_visao(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Aplica 2D RoPE em `q` e `k` (`[N, num_heads, head_dim]`) com acumulação em FP32.

    @param q Query `[N, num_heads, head_dim]`.
    @param k Key `[N, num_heads, head_dim]`.
    @param cos Cossenos `[N, head_dim]` em FP32.
    @param sin Senos `[N, head_dim]` em FP32.
    @return Tupla `(q_rot, k_rot)` no dtype original de `q` e `k`.
    @llmdoc Idêntico a `apply_rotary_pos_emb_vision` do `modeling_qwen3_vl.py` / `modeling_qwen3_5.py`.
    """
    dtype_q = q.dtype
    dtype_k = k.dtype
    qf = q.float()
    kf = k.float()
    cos_u = cos.unsqueeze(-2).float()
    sin_u = sin.unsqueeze(-2).float()
    q_rot = (qf * cos_u + _rotacionar_metade(qf) * sin_u).to(dtype_q)
    k_rot = (kf * cos_u + _rotacionar_metade(kf) * sin_u).to(dtype_k)
    return q_rot, k_rot


def _aplicar_ativacao_visao(x: torch.Tensor, nome: str) -> torch.Tensor:
    """Aplica função de ativação configurada em `vision_config.hidden_act`."""
    if nome == "gelu_pytorch_tanh":
        return F.gelu(x, approximate="tanh")
    if nome == "gelu":
        return F.gelu(x, approximate="none")
    if nome == "silu":
        return F.silu(x)
    raise ValueError(f"Função de ativação visual não suportada: {nome!r}")


def chaves_esperadas_torre_visual(depth: int) -> list[str]:
    """Retorna a lista canônica das `12 * depth + 9` chaves `model.visual.*` do checkpoint.

    @param depth Número de blocos ViT (`27` nos checkpoints reais Qwen3.8/Qwen4 -> 333 chaves).
    @return Lista ordenada de chaves completas com prefixo `model.visual.`.
    """
    chaves = [
        "model.visual.patch_embed.proj.weight",
        "model.visual.patch_embed.proj.bias",
        "model.visual.pos_embed.weight",
        "model.visual.merger.norm.weight",
        "model.visual.merger.norm.bias",
        "model.visual.merger.linear_fc1.weight",
        "model.visual.merger.linear_fc1.bias",
        "model.visual.merger.linear_fc2.weight",
        "model.visual.merger.linear_fc2.bias",
    ]
    for i in range(depth):
        base = f"model.visual.blocks.{i}"
        chaves.extend(
            [
                f"{base}.norm1.weight",
                f"{base}.norm1.bias",
                f"{base}.attn.qkv.weight",
                f"{base}.attn.qkv.bias",
                f"{base}.attn.proj.weight",
                f"{base}.attn.proj.bias",
                f"{base}.norm2.weight",
                f"{base}.norm2.bias",
                f"{base}.mlp.linear_fc1.weight",
                f"{base}.mlp.linear_fc1.bias",
                f"{base}.mlp.linear_fc2.weight",
                f"{base}.mlp.linear_fc2.bias",
            ]
        )
    return sorted(chaves)


def carregar_pesos_visuais_checkpoint(
    pasta_modelo: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Carrega somente os tensores `model.visual.*` diretamente dos shards `.safetensors`.

    @param pasta_modelo Diretório do checkpoint contendo `model.safetensors.index.json` ou `model.safetensors`.
    @param device Dispositivo de destino (`"cpu"`, `"cuda:0"`, etc.).
    @param dtype Dtype alvo (padrão `torch.bfloat16`).
    @return Dicionário `{nome_chave_model_visual: tensor}` pronto para `TorreVisualQwenMI300`.
    @throws FileNotFoundError Se o índice ou os arquivos `.safetensors` exigidos não existirem.
    @throws RuntimeError Se `safetensors` não estiver instalado ou nenhum tensor visual for encontrado.
    @llmdoc Abre apenas os shards que efetivamente contêm chaves `model.visual.*` (nos checkpoints reais
            Qwen3.8/Qwen4, todos os 333 tensores residem no shard 1).
    """
    try:
        from safetensors import safe_open
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Pacote 'safetensors' obrigatório para carregar pesos do checkpoint") from exc

    pasta = Path(pasta_modelo)
    arq_idx = pasta / "model.safetensors.index.json"
    arq_unico = pasta / "model.safetensors"

    por_shard: dict[Path, list[str]] = {}
    if arq_idx.is_file():
        indice = json.loads(arq_idx.read_text(encoding="utf-8"))
        mapa = indice.get("weight_map", {})
        for chave, nome_shard in mapa.items():
            if chave.startswith("model.visual.") or chave.startswith("visual."):
                por_shard.setdefault(pasta / nome_shard, []).append(chave)
    elif arq_unico.is_file():
        with safe_open(str(arq_unico), framework="pt", device="cpu") as f:
            chaves_vis = [k for k in f.keys() if k.startswith("model.visual.") or k.startswith("visual.")]
        if chaves_vis:
            por_shard[arq_unico] = chaves_vis
    else:
        raise FileNotFoundError(
            f"Nenhum model.safetensors.index.json nem model.safetensors encontrado em {pasta}"
        )

    if not por_shard:
        raise RuntimeError(f"Nenhum tensor 'model.visual.*' encontrado no checkpoint em {pasta}")

    pesos: dict[str, torch.Tensor] = {}
    for caminho_shard, lista_chaves in sorted(por_shard.items()):
        if not caminho_shard.is_file():
            raise FileNotFoundError(f"Shard visual ausente: {caminho_shard}")
        with safe_open(str(caminho_shard), framework="pt", device="cpu") as f:
            for chave in lista_chaves:
                canon = chave if chave.startswith("model.visual.") else f"model.{chave}"
                pesos[canon] = f.get_tensor(chave).to(device=device, dtype=dtype).contiguous()
    return pesos


def _normalizar_mapa_pesos_visuais(pesos_brutos: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Normaliza prefixos `visual.*` -> `model.visual.*` filtrando apenas pesos da torre visual."""
    normalizados: dict[str, torch.Tensor] = {}
    for chave, tensor in pesos_brutos.items():
        if chave.startswith("model.visual."):
            normalizados[chave] = tensor
        elif chave.startswith("visual."):
            normalizados[f"model.{chave}"] = tensor
    return normalizados


class _BlocoViTQwen(nn.Module):
    """Um bloco encoder ViT da torre visual (`norm1 -> attn 2D-RoPE SDPA -> norm2 -> MLP`)."""

    def __init__(self, cfg: ConfigVisaoQwen, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.head_dim
        self.norm_eps = cfg.norm_eps
        self.hidden_act = cfg.hidden_act

        self.norm1_weight = nn.Parameter(torch.empty(cfg.hidden_size, dtype=dtype, device=device), requires_grad=False)
        self.norm1_bias = nn.Parameter(torch.empty(cfg.hidden_size, dtype=dtype, device=device), requires_grad=False)
        self.qkv_weight = nn.Parameter(
            torch.empty(3 * cfg.hidden_size, cfg.hidden_size, dtype=dtype, device=device), requires_grad=False
        )
        self.qkv_bias = nn.Parameter(torch.empty(3 * cfg.hidden_size, dtype=dtype, device=device), requires_grad=False)
        self.proj_weight = nn.Parameter(
            torch.empty(cfg.hidden_size, cfg.hidden_size, dtype=dtype, device=device), requires_grad=False
        )
        self.proj_bias = nn.Parameter(torch.empty(cfg.hidden_size, dtype=dtype, device=device), requires_grad=False)

        self.norm2_weight = nn.Parameter(torch.empty(cfg.hidden_size, dtype=dtype, device=device), requires_grad=False)
        self.norm2_bias = nn.Parameter(torch.empty(cfg.hidden_size, dtype=dtype, device=device), requires_grad=False)
        self.fc1_weight = nn.Parameter(
            torch.empty(cfg.intermediate_size, cfg.hidden_size, dtype=dtype, device=device), requires_grad=False
        )
        self.fc1_bias = nn.Parameter(
            torch.empty(cfg.intermediate_size, dtype=dtype, device=device), requires_grad=False
        )
        self.fc2_weight = nn.Parameter(
            torch.empty(cfg.hidden_size, cfg.intermediate_size, dtype=dtype, device=device), requires_grad=False
        )
        self.fc2_bias = nn.Parameter(torch.empty(cfg.hidden_size, dtype=dtype, device=device), requires_grad=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens_lista: list[int],
        comprimento_uniforme: int | None,
        cos_vis: torch.Tensor,
        sin_vis: torch.Tensor,
    ) -> torch.Tensor:
        """Executa o bloco ViT com atenção bidirecional SDPA por segmento `cu_seqlens`."""
        seq_len = int(hidden_states.shape[0])
        h_norm1 = F.layer_norm(
            hidden_states, (self.hidden_size,), self.norm1_weight, self.norm1_bias, eps=self.norm_eps
        )
        qkv = (
            F.linear(h_norm1, self.qkv_weight, self.qkv_bias)
            .reshape(seq_len, 3, self.num_heads, self.head_dim)
            .permute(1, 0, 2, 3)
        )
        q, k, v = qkv.unbind(0)  # cada um: [seq_len, num_heads, head_dim]
        q, k = _aplicar_rope_visao(q, k, cos_vis, sin_vis)

        if comprimento_uniforme is not None:
            num_segs = seq_len // comprimento_uniforme
            q_b = q.reshape(num_segs, comprimento_uniforme, self.num_heads, self.head_dim).transpose(1, 2)
            k_b = k.reshape(num_segs, comprimento_uniforme, self.num_heads, self.head_dim).transpose(1, 2)
            v_b = v.reshape(num_segs, comprimento_uniforme, self.num_heads, self.head_dim).transpose(1, 2)
            out_b = F.scaled_dot_product_attention(q_b, k_b, v_b, is_causal=False)
            attn_out = out_b.transpose(1, 2).reshape(seq_len, self.hidden_size)
        else:
            attn_out = torch.empty((seq_len, self.hidden_size), dtype=hidden_states.dtype, device=hidden_states.device)
            for idx in range(len(cu_seqlens_lista) - 1):
                ini = cu_seqlens_lista[idx]
                fim = cu_seqlens_lista[idx + 1]
                q_s = q[ini:fim].transpose(0, 1).unsqueeze(0)
                k_s = k[ini:fim].transpose(0, 1).unsqueeze(0)
                v_s = v[ini:fim].transpose(0, 1).unsqueeze(0)
                o_s = F.scaled_dot_product_attention(q_s, k_s, v_s, is_causal=False)
                attn_out[ini:fim] = o_s.squeeze(0).transpose(0, 1).reshape(fim - ini, self.hidden_size)

        hidden_states = hidden_states + F.linear(attn_out, self.proj_weight, self.proj_bias)

        h_norm2 = F.layer_norm(
            hidden_states, (self.hidden_size,), self.norm2_weight, self.norm2_bias, eps=self.norm_eps
        )
        mlp_h = _aplicar_ativacao_visao(F.linear(h_norm2, self.fc1_weight, self.fc1_bias), self.hidden_act)
        hidden_states = hidden_states + F.linear(mlp_h, self.fc2_weight, self.fc2_bias)
        return hidden_states


class TorreVisualQwenMI300(nn.Module):
    """Torre visual PyTorch/ROCm standalone (zero ATOM, zero aiter) para Qwen3.8-Flash-Next e Qwen4-35B-A3B.

    @llmdoc Implementa exatamente a arquitetura `Qwen3VisionTransformer` (`depth=27`, `hidden_size=1152`,
            `intermediate_size=4304`, `num_heads=16`, `patch_size=16`, `spatial_merge_size=2`,
            `temporal_patch_size=2`, `num_position_embeddings=2304`, `out_hidden_size=2560|2048`):
            1. `patch_embed.proj` (Conv3d kernel/stride `(T_p, P, P)` executado como projeção linear equivalente);
            2. `fast_pos_embed_interpolate` (interpolação bilinear 2D da grade `48x48` reordenada por blocos 2x2);
            3. `rot_pos_emb` (RoPE 2D axial sobre `(h, w)` com `theta=10000.0`, `dim=head_dim//2`);
            4. `depth` blocos ViT com `LayerNorm(eps=1e-6)`, SDPA por segmento `cu_seqlens` e MLP `gelu_pytorch_tanh`;
            5. `merger` (`LayerNorm -> reshape(-1, 4608) -> linear_fc1 -> GELU -> linear_fc2 -> out_hidden_size`).
    """

    def __init__(
        self,
        cfg: ConfigVisaoQwen,
        pesos_visuais: Mapping[str, torch.Tensor] | None = None,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        use_postshuffle_norm: bool | None = None,
    ) -> None:
        """Inicializa a torre visual e opcionalmente carrega os tensores `model.visual.*`.

        @param cfg Configuração `ConfigVisaoQwen`.
        @param pesos_visuais Mapa opcional `{chave: tensor}` já carregado (ex.: pelo carregador paralelo de shards).
        @param device Dispositivo de residência (`"cuda:0"`, `"cpu"`, etc.).
        @param dtype Dtype de execução (padrão `torch.bfloat16`).
        @param use_postshuffle_norm Se `None`, detecta automaticamente pelo shape de `merger.norm.weight`
               (padrão oficial Qwen3/Qwen4 é `False`, com `merger.norm.weight` de tamanho `hidden_size=1152`).
        """
        super().__init__()
        self.cfg = cfg
        self.device_alvo = torch.device(device)
        self.dtype_alvo = dtype

        # Detecta automaticamente `use_postshuffle_norm` se pesos foram fornecidos
        if use_postshuffle_norm is None and pesos_visuais is not None:
            norm_map = _normalizar_mapa_pesos_visuais(pesos_visuais)
            w_mn = norm_map.get("model.visual.merger.norm.weight")
            if w_mn is not None and w_mn.shape[0] == cfg.dim_merger_intermediaria:
                use_postshuffle_norm = True
            else:
                use_postshuffle_norm = False
        self.use_postshuffle_norm = bool(use_postshuffle_norm) if use_postshuffle_norm is not None else False

        dim_merger_norm = cfg.dim_merger_intermediaria if self.use_postshuffle_norm else cfg.hidden_size

        self.patch_proj_weight = nn.Parameter(
            torch.empty(
                cfg.hidden_size,
                cfg.in_channels,
                cfg.temporal_patch_size,
                cfg.patch_size,
                cfg.patch_size,
                dtype=dtype,
                device=self.device_alvo,
            ),
            requires_grad=False,
        )
        self.patch_proj_bias = nn.Parameter(
            torch.empty(cfg.hidden_size, dtype=dtype, device=self.device_alvo), requires_grad=False
        )
        self.pos_embed_weight = nn.Parameter(
            torch.empty(cfg.num_position_embeddings, cfg.hidden_size, dtype=dtype, device=self.device_alvo),
            requires_grad=False,
        )

        self.blocks = nn.ModuleList([_BlocoViTQwen(cfg, dtype, self.device_alvo) for _ in range(cfg.depth)])

        self.merger_norm_weight = nn.Parameter(
            torch.empty(dim_merger_norm, dtype=dtype, device=self.device_alvo), requires_grad=False
        )
        self.merger_norm_bias = nn.Parameter(
            torch.empty(dim_merger_norm, dtype=dtype, device=self.device_alvo), requires_grad=False
        )
        self.merger_fc1_weight = nn.Parameter(
            torch.empty(cfg.dim_merger_intermediaria, cfg.dim_merger_intermediaria, dtype=dtype, device=self.device_alvo),
            requires_grad=False,
        )
        self.merger_fc1_bias = nn.Parameter(
            torch.empty(cfg.dim_merger_intermediaria, dtype=dtype, device=self.device_alvo), requires_grad=False
        )
        self.merger_fc2_weight = nn.Parameter(
            torch.empty(cfg.out_hidden_size, cfg.dim_merger_intermediaria, dtype=dtype, device=self.device_alvo),
            requires_grad=False,
        )
        self.merger_fc2_bias = nn.Parameter(
            torch.empty(cfg.out_hidden_size, dtype=dtype, device=self.device_alvo), requires_grad=False
        )

        dim_rot_1d = cfg.head_dim // 2
        inv_freq = 1.0 / (
            10_000.0 ** (torch.arange(0, dim_rot_1d, 2, dtype=torch.float32, device=self.device_alvo) / float(dim_rot_1d))
        )
        self.register_buffer("inv_freq_visao", inv_freq, persistent=False)

        if pesos_visuais is not None:
            self.carregar_pesos_visuais(pesos_visuais)

    @classmethod
    def de_pasta_modelo(
        cls,
        pasta_modelo: str | Path,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "TorreVisualQwenMI300":
        """Carrega `ConfigVisaoQwen` e todos os tensores `model.visual.*` diretamente da pasta do checkpoint."""
        cfg = ConfigVisaoQwen.de_pasta_modelo(pasta_modelo)
        pesos = carregar_pesos_visuais_checkpoint(pasta_modelo, device=device, dtype=dtype)
        return cls(cfg, pesos_visuais=pesos, device=device, dtype=dtype)

    def carregar_pesos_visuais(self, pesos_visuais: Mapping[str, torch.Tensor]) -> int:
        """Valida e copia todas as `12 * depth + 9` chaves `model.visual.*` para os parâmetros residentes.

        @param pesos_visuais Dicionário contendo chaves `model.visual.*` (ou `visual.*`).
        @return Número total de tensores carregados (`12 * depth + 9`).
        @throws KeyError Se qualquer chave obrigatória estiver ausente.
        @throws ValueError Se qualquer tensor tiver shape incompatível com `self.cfg`.
        """
        mapa = _normalizar_mapa_pesos_visuais(pesos_visuais)
        esperadas = chaves_esperadas_torre_visual(self.cfg.depth)
        faltantes = [k for k in esperadas if k not in mapa]
        if faltantes:
            amostra = ", ".join(faltantes[:6])
            raise KeyError(f"Faltam {len(faltantes)} tensores visuais obrigatórios (ex.: {amostra})")

        def _copiar(param: nn.Parameter, chave: str, *, aceitar_patch_2d: bool = False) -> None:
            src = mapa[chave]
            if aceitar_patch_2d and src.ndim == 2 and src.shape == (self.cfg.hidden_size, self.cfg.dim_patch_entrada):
                src = src.reshape(param.shape)
            if tuple(src.shape) != tuple(param.shape):
                raise ValueError(
                    f"Shape incompatível em {chave}: esperado {tuple(param.shape)}, recebido {tuple(src.shape)}"
                )
            with torch.no_grad():
                param.copy_(src.to(device=param.device, dtype=param.dtype))

        _copiar(self.patch_proj_weight, "model.visual.patch_embed.proj.weight", aceitar_patch_2d=True)
        _copiar(self.patch_proj_bias, "model.visual.patch_embed.proj.bias")
        _copiar(self.pos_embed_weight, "model.visual.pos_embed.weight")

        for i, bloco in enumerate(self.blocks):
            assert isinstance(bloco, _BlocoViTQwen)
            p = f"model.visual.blocks.{i}"
            _copiar(bloco.norm1_weight, f"{p}.norm1.weight")
            _copiar(bloco.norm1_bias, f"{p}.norm1.bias")
            _copiar(bloco.qkv_weight, f"{p}.attn.qkv.weight")
            _copiar(bloco.qkv_bias, f"{p}.attn.qkv.bias")
            _copiar(bloco.proj_weight, f"{p}.attn.proj.weight")
            _copiar(bloco.proj_bias, f"{p}.attn.proj.bias")
            _copiar(bloco.norm2_weight, f"{p}.norm2.weight")
            _copiar(bloco.norm2_bias, f"{p}.norm2.bias")
            _copiar(bloco.fc1_weight, f"{p}.mlp.linear_fc1.weight")
            _copiar(bloco.fc1_bias, f"{p}.mlp.linear_fc1.bias")
            _copiar(bloco.fc2_weight, f"{p}.mlp.linear_fc2.weight")
            _copiar(bloco.fc2_bias, f"{p}.mlp.linear_fc2.bias")

        _copiar(self.merger_norm_weight, "model.visual.merger.norm.weight")
        _copiar(self.merger_norm_bias, "model.visual.merger.norm.bias")
        _copiar(self.merger_fc1_weight, "model.visual.merger.linear_fc1.weight")
        _copiar(self.merger_fc1_bias, "model.visual.merger.linear_fc1.bias")
        _copiar(self.merger_fc2_weight, "model.visual.merger.linear_fc2.weight")
        _copiar(self.merger_fc2_bias, "model.visual.merger.linear_fc2.bias")
        return len(esperadas)

    def interpolar_pos_embed_2d(self, grid_thw: torch.Tensor) -> torch.Tensor:
        """Interpola bilinearmente `pos_embed` (`48x48`) para cada `(t, h, w)` na ordem `spatial_merge_size`.

        @param grid_thw Tensor `[M, 3]` (`int64`) com `(t, h, w)` de cada mídia.
        @return Tensor `[N_patches, hidden_size]` no dtype e dispositivo da torre visual.
        @llmdoc Espelha `Qwen3VLVisionModel.fast_pos_embed_interpolate`: gera coordenadas lineares
                `linspace(0, num_grid_per_side - 1, h/w)`, mistura os 4 vizinhos bilineares e aplica
                `reshape(t, h//M, M, w//M, M, H).permute(0, 1, 3, 2, 4, 5)` para alinhar com os patches.
        """
        lado = self.cfg.num_grid_per_side
        merge = self.cfg.spatial_merge_size
        hidden = self.cfg.hidden_size
        device = self.pos_embed_weight.device
        dtype = self.pos_embed_weight.dtype
        tabela_f32 = self.pos_embed_weight.float()

        saidas: list[torch.Tensor] = []
        for linha in grid_thw.tolist():
            t, h, w = int(linha[0]), int(linha[1]), int(linha[2])
            h_idxs = torch.linspace(0.0, float(lado - 1), h, dtype=torch.float32, device=device)
            w_idxs = torch.linspace(0.0, float(lado - 1), w, dtype=torch.float32, device=device)

            h_floor = h_idxs.to(torch.long)
            w_floor = w_idxs.to(torch.long)
            h_ceil = (h_floor + 1).clamp(max=lado - 1)
            w_ceil = (w_floor + 1).clamp(max=lado - 1)

            dh = h_idxs - h_floor.to(torch.float32)
            dw = w_idxs - w_floor.to(torch.float32)

            base_h = h_floor * lado
            base_h_ceil = h_ceil * lado

            idx_00 = (base_h[:, None] + w_floor[None, :]).reshape(-1)
            idx_01 = (base_h[:, None] + w_ceil[None, :]).reshape(-1)
            idx_10 = (base_h_ceil[:, None] + w_floor[None, :]).reshape(-1)
            idx_11 = (base_h_ceil[:, None] + w_ceil[None, :]).reshape(-1)

            w_00 = ((1.0 - dh)[:, None] * (1.0 - dw)[None, :]).reshape(-1, 1)
            w_01 = ((1.0 - dh)[:, None] * dw[None, :]).reshape(-1, 1)
            w_10 = (dh[:, None] * (1.0 - dw)[None, :]).reshape(-1, 1)
            w_11 = (dh[:, None] * dw[None, :]).reshape(-1, 1)

            pos = (
                tabela_f32[idx_00] * w_00
                + tabela_f32[idx_01] * w_01
                + tabela_f32[idx_10] * w_10
                + tabela_f32[idx_11] * w_11
            ).to(dtype=dtype)

            pos = pos.reshape(1, h, w, hidden).expand(t, h, w, hidden)
            pos = (
                pos.reshape(t, h // merge, merge, w // merge, merge, hidden)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(t * h * w, hidden)
            )
            saidas.append(pos)

        return torch.cat(saidas, dim=0)

    def calcular_rope_2d_visao(self, grid_thw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Calcula `(cos_vis, sin_vis)` `[N_patches, head_dim]` em FP32 para o 2D RoPE dos blocos ViT.

        @param grid_thw Tensor `[M, 3]` (`int64`) com `(t, h, w)` de cada mídia.
        @return Tupla `(cos_vis, sin_vis)` em `float32` no dispositivo da torre visual.
        @llmdoc Espelha `Qwen3VLVisionModel.rot_pos_emb`: constrói coordenadas `(h, w)` agrupadas em blocos
                `spatial_merge_size x spatial_merge_size`, repete por `t`, indexa `freqs_1d` (`head_dim//4`
                frequências por eixo) e duplica `[freqs, freqs]` para `head_dim`.
        """
        device = self.inv_freq_visao.device
        merge = self.cfg.spatial_merge_size
        linhas = grid_thw.tolist()
        max_grid = max(max(int(l[1]), int(l[2])) for l in linhas)

        seq = torch.arange(max_grid, dtype=torch.float32, device=device)
        freqs_1d = torch.outer(seq, self.inv_freq_visao)  # [max_grid, head_dim // 4]

        pos_ids_lista: list[torch.Tensor] = []
        for linha in linhas:
            t, h, w = int(linha[0]), int(linha[1]), int(linha[2])
            hpos = torch.arange(h, device=device, dtype=torch.long).unsqueeze(1).expand(h, w)
            wpos = torch.arange(w, device=device, dtype=torch.long).unsqueeze(0).expand(h, w)

            hpos = hpos.reshape(h // merge, merge, w // merge, merge).permute(0, 2, 1, 3).flatten()
            wpos = wpos.reshape(h // merge, merge, w // merge, merge).permute(0, 2, 1, 3).flatten()

            coords = torch.stack([hpos, wpos], dim=-1).repeat(t, 1)  # [t*h*w, 2]
            pos_ids_lista.append(coords)

        pos_ids = torch.cat(pos_ids_lista, dim=0)  # [N_patches, 2]
        rotary = freqs_1d[pos_ids].flatten(1)  # [N_patches, head_dim // 2]
        emb = torch.cat((rotary, rotary), dim=-1)  # [N_patches, head_dim]
        return emb.cos(), emb.sin()

    @torch.inference_mode()
    def forward(
        self,
        pixel_values: torch.Tensor | np.ndarray,
        grid_thw: torch.Tensor | np.ndarray | Sequence[tuple[int, int, int]],
    ) -> torch.Tensor:
        """Executa o forward completo da torre visual produzindo embeddings no espaço do LLM.

        @param pixel_values Patches `[N_patches, C * T_p * P * P]` (NumPy float32 ou Tensor).
        @param grid_thw Metadados `[M, 3]` contendo `(t, h, w)` de cada imagem/vídeo empacotado em `pixel_values`.
        @return Tensor `[N_patches // (spatial_merge_size ** 2), out_hidden_size]` no `dtype` da torre (BF16).
        @throws ValueError Se `grid_thw` for inválido ou o número de patches em `pixel_values` divergir de `grid_thw`.
        @llmdoc `cu_seqlens` isola cada frame `h * w` individualmente (`repeat_interleave(h * w, t)`), impedindo
                atenção cruzada entre imagens ou frames distintos no mesmo lote.
        """
        device = self.patch_proj_weight.device
        dtype = self.patch_proj_weight.dtype

        grid_t = torch.as_tensor(grid_thw, dtype=torch.long, device="cpu")
        if grid_t.ndim != 2 or grid_t.shape[1] != 3 or grid_t.shape[0] == 0:
            raise ValueError(f"grid_thw deve ter shape [M, 3] com M>0, recebido {tuple(grid_t.shape)}")

        total_patches_esperado = 0
        seqlens: list[int] = []
        for idx, linha in enumerate(grid_t.tolist()):
            t, h, w = _validar_grid_thw((linha[0], linha[1], linha[2]), self.cfg.spatial_merge_size, f"grid_thw[{idx}]")
            total_patches_esperado += t * h * w
            area = h * w
            seqlens.extend([area] * t)

        if isinstance(pixel_values, torch.Tensor):
            px = pixel_values.to(device=device, dtype=dtype)
        else:
            px = torch.as_tensor(pixel_values, dtype=torch.float32, device=device).to(dtype=dtype)

        if px.ndim != 2 or px.shape[1] != self.cfg.dim_patch_entrada:
            raise ValueError(
                f"pixel_values deve ter shape [N_patches, {self.cfg.dim_patch_entrada}], recebido {tuple(px.shape)}"
            )
        if int(px.shape[0]) != total_patches_esperado:
            raise ValueError(
                f"pixel_values tem {px.shape[0]} patches, mas grid_thw exige {total_patches_esperado}"
            )

        # 1. Patch embedding (matematicamente equivalente a Conv3d kernel=stride=(T_p, P, P))
        w_patch_2d = self.patch_proj_weight.reshape(self.cfg.hidden_size, self.cfg.dim_patch_entrada)
        hidden_states = F.linear(px, w_patch_2d, self.patch_proj_bias)

        # 2. Interpolação bilinear 2D de pos_embed
        hidden_states = hidden_states + self.interpolar_pos_embed_2d(grid_t)

        # 3. 2D RoPE + cu_seqlens por frame
        cos_vis, sin_vis = self.calcular_rope_2d_visao(grid_t)
        cu_seqlens_lista = [0]
        acum = 0
        for comp_seg in seqlens:
            acum += comp_seg
            cu_seqlens_lista.append(acum)
        comprimento_uniforme = seqlens[0] if all(s == seqlens[0] for s in seqlens) else None

        # 4. Blocos ViT
        for bloco in self.blocks:
            hidden_states = bloco(hidden_states, cu_seqlens_lista, comprimento_uniforme, cos_vis, sin_vis)

        # 5. Patch Merger (spatial_merge_size=2 -> out_hidden_size 2560 ou 2048)
        dim_merge = self.cfg.dim_merger_intermediaria
        if self.use_postshuffle_norm:
            x = F.layer_norm(
                hidden_states.reshape(-1, dim_merge),
                (dim_merge,),
                self.merger_norm_weight,
                self.merger_norm_bias,
                eps=self.cfg.norm_eps,
            )
        else:
            x = F.layer_norm(
                hidden_states,
                (self.cfg.hidden_size,),
                self.merger_norm_weight,
                self.merger_norm_bias,
                eps=self.cfg.norm_eps,
            ).reshape(-1, dim_merge)

        x = F.linear(x, self.merger_fc1_weight, self.merger_fc1_bias)
        x = F.gelu(x, approximate="none")
        x = F.linear(x, self.merger_fc2_weight, self.merger_fc2_bias)
        return x

    @torch.inference_mode()
    def codificar_midias(self, midias: Sequence[MidiaProcessada]) -> torch.Tensor:
        """Empacota uma sequência de `MidiaProcessada` e executa `forward` em lote único.

        @param midias Lista de mídias já pré-processadas (todas de imagem ou todas de vídeo).
        @return Tensor `[sum(m.num_tokens_llm), out_hidden_size]` no dtype e dispositivo da torre.
        """
        if not midias:
            return torch.empty(
                (0, self.cfg.out_hidden_size),
                dtype=self.patch_proj_weight.dtype,
                device=self.patch_proj_weight.device,
            )
        pixels = np.concatenate([m.pixel_values for m in midias], axis=0)
        grids = [m.grid_thw for m in midias]
        return self.forward(pixels, grids)


def mesclar_embeddings_multimodais(
    emb_texto: torch.Tensor,
    input_ids: torch.Tensor | Sequence[int] | np.ndarray,
    emb_imagens: torch.Tensor | None,
    emb_videos: torch.Tensor | None,
    cfg: ConfigVisaoQwen,
    *,
    in_place: bool = False,
) -> torch.Tensor:
    """Injeta embeddings visuais de imagens e vídeos nos slots correspondentes de `emb_texto`.

    @param emb_texto Tensor `[L, H]` de embeddings de texto produzidos por `embed_tokens(input_ids)`.
    @param input_ids IDs de token expandidos `[L]` contendo placeholders `image_token_id`/`video_token_id`.
    @param emb_imagens Tensor `[N_img, H]` produzido por `TorreVisualQwenMI300` para imagens (ou `None`).
    @param emb_videos Tensor `[N_vid, H]` produzido por `TorreVisualQwenMI300` para vídeos (ou `None`).
    @param cfg Configuração visual `ConfigVisaoQwen`.
    @param in_place Se `True`, modifica `emb_texto` no lugar; padrão `False` retorna um clone seguro.
    @return Tensor `[L, H]` mesclado no mesmo `dtype` e `device` de `emb_texto`.
    @throws ValueError Se houver qualquer divergência entre quantidade de slots em `input_ids` e linhas de
            `emb_imagens` / `emb_videos` ou na dimensão oculta `H`.
    @llmdoc Validação fail-loud estrita separada para imagens e vídeos, impedindo erros silenciosos de
            broadcast ou chunking indevido de prefill multimodal.
    """
    if emb_texto.ndim != 2:
        raise ValueError(f"emb_texto deve ter shape [L, H], recebido {tuple(emb_texto.shape)}")
    comp, hidden = int(emb_texto.shape[0]), int(emb_texto.shape[1])

    if isinstance(input_ids, torch.Tensor):
        ids_t = input_ids.to(device=emb_texto.device, dtype=torch.long).reshape(-1)
    else:
        ids_t = torch.as_tensor(input_ids, dtype=torch.long, device=emb_texto.device).reshape(-1)
    if int(ids_t.shape[0]) != comp:
        raise ValueError(
            f"Comprimento de input_ids ({ids_t.shape[0]}) diverge de emb_texto ({comp})"
        )

    mask_img = ids_t == cfg.image_token_id
    mask_vid = ids_t == cfg.video_token_id
    slots_img = int(mask_img.sum().item())
    slots_vid = int(mask_vid.sum().item())

    n_img = 0 if emb_imagens is None else int(emb_imagens.shape[0])
    n_vid = 0 if emb_videos is None else int(emb_videos.shape[0])

    if slots_img != n_img:
        raise ValueError(
            f"Contagem de embeddings de imagem ({n_img}) diverge dos {slots_img} slots "
            f"image_token_id ({cfg.image_token_id}) em input_ids (L={comp})"
        )
    if slots_vid != n_vid:
        raise ValueError(
            f"Contagem de embeddings de vídeo ({n_vid}) diverge dos {slots_vid} slots "
            f"video_token_id ({cfg.video_token_id}) em input_ids (L={comp})"
        )

    if emb_imagens is not None and n_img > 0:
        if emb_imagens.ndim != 2 or int(emb_imagens.shape[1]) != hidden:
            raise ValueError(
                f"emb_imagens deve ter shape [{slots_img}, {hidden}], recebido {tuple(emb_imagens.shape)}"
            )
    if emb_videos is not None and n_vid > 0:
        if emb_videos.ndim != 2 or int(emb_videos.shape[1]) != hidden:
            raise ValueError(
                f"emb_videos deve ter shape [{slots_vid}, {hidden}], recebido {tuple(emb_videos.shape)}"
            )

    saida = emb_texto if in_place else emb_texto.clone()
    if slots_img > 0 and emb_imagens is not None:
        saida[mask_img] = emb_imagens.to(device=saida.device, dtype=saida.dtype)
    if slots_vid > 0 and emb_videos is not None:
        saida[mask_vid] = emb_videos.to(device=saida.device, dtype=saida.dtype)
    return saida


if __name__ == "__main__":  # pragma: no cover - acionado via subprocesso isolado de pypdfium2
    sys.exit(_cli_worker_pypdfium2(sys.argv[1:]))
