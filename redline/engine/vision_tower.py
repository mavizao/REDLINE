"""Torre visual standalone  e 3D M-RoPE para Qwen3.8-Flash-Next-FP8 e Qwen4-35B-A3B-FP8.

Responsabilidades:
- Pré-processar imagens (PNG/JPEG/WebP/GIF/BMP via `PIL.Image` com fallback `ffmpeg`), vídeos (`ffmpeg` em fluxo, só os
  quadros amostrados) e PDFs escaneados (página por página, `paginas_pdf.py`), com os mesmos pixels do processador oficial e patchificação na ordem `spatial_merge_size=2`. A configuração (`ConfigVisaoQwen`), os tamanhos, a
  amostragem e a contagem de tokens ficam em `contas_midia.py`, que o servidor HTTP também usa.
- Tokenizar as marcas de tempo dos vídeos (`PreprocessadorMultimodalQwen.marcas_tempo_videos`).
- Calcular hashes BLAKE2b de 16 bytes (`hash_midias_blake2b`) para isolar entradas multimodais no cache de prefixo
  HBM3 / Tier 2 RAM, impedindo colisão entre mídias distintas com a mesma contagem de tokens `<|image_pad|>`.
- Expandir placeholders de mídia (`expandir_tokens_midia`), gerar coordenadas 3D `[T, H, W]` + `mrope_delta`
  (`calcular_posicoes_mrope_3d`) e montar tabelas `cos`/`sin` 3D intercaladas ou contíguas (`montar_cos_sin_mrope_3d`)
  com paridade exata contra os kernels nativos M-RoPE.
- Executar a torre ViT completa (`TorreVisualQwenMI300`) em PyTorch/ROCm BF16 (`patch_embed`, interpolação bilinear 2D
  de `pos_embed`, RoPE 2D, 27 blocos com `LayerNorm`, SDPA por segmento `cu_seqlens`, MLP `gelu_pytorch_tanh` e `merger`),
  em blocos que o prefill pede um a um (`planejar_blocos_torre`, `codificar_bloco` e `midia_prefill.py`).

@package redline.engine.vision_tower
@llmdoc Implementação 100% standalone . Nomes exatos das 333 chaves `model.visual.*`
        conferidos em `referencias/checkpoint/model.safetensors.index.json` e `referencias/checkpoint/config.json`:
        `patch_embed.proj.{weight,bias}`, `pos_embed.weight`, `blocks.{0..26}.{norm1,norm2,attn.qkv,attn.proj,
        mlp.linear_fc1,mlp.linear_fc2}.{weight,bias}` e `merger.{norm,linear_fc1,linear_fc2}.{weight,bias}`.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from redline.engine.contas_midia import (
    _MODOS_PIL_ALTA_PROFUNDIDADE,
    FILTRO_ESCALA_MAXIMA_FFMPEG,
    FORMAT_WHITELIST_IMAGEM,
    FORMAT_WHITELIST_VIDEO,
    FORMATOS_PIL_PERMITIDOS,
    MAX_BYTES_STDOUT_PPM,
    MAX_DIMENSAO_SAIDA_MIDIA,
    MAX_PIXELS_DECODIFICACAO,
    PROTOCOL_WHITELIST_FFMPEG,
    TIMEOUT_DECODIFICACAO_VIDEO_S,
    TIMEOUT_FFPROBE_S,
    TIMEOUT_SUBPROCESSO_MIDIA_S,
    ConfigVisaoQwen,
    PlanoVideo,
    _cabecalho_imagem_seguro,
    _recusar_playlist_ou_manifesto,
    contar_tokens_paginas_pdf,
    numeros_paginas_pdf,
    exigir_programas_video,
    gravar_video,
    limites_pixels,
    medir_video,
    passo_amostragem,
    planejar_video,
    redimensionar_inteligente,
    texto_marca_tempo,
)
from redline.engine.paginas_pdf import ler_ppm_do_cano, parsear_cabecalho_ppm_p6, rasterizar_paginas_pdf

try:  # pragma: no cover - import opcional conforme ambiente
    from PIL import Image, ImageOps
except Exception:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]


# Patches que a torre visual recebe por vez: o maior vídeo do limite padrão dos checkpoints (25.165.824 pixels).
PATCHES_POR_BLOCO_TORRE: int = 98_304
# Threads do `ffmpeg` por vídeo: um vídeo longo decodifica por minutos e não pode tomar a CPU dos pedidos em geração.
THREADS_DECODIFICACAO_VIDEO: int = 4


# =================================================================================================
# 1. Pré-processador puro de Imagens, Vídeos, PDFs e Hash BLAKE2b
# =================================================================================================


@dataclass(frozen=True)
class MidiaProcessada:
    """Resultado imutável do pré-processamento de uma imagem ou vídeo pronto para a torre visual.

    @llmdoc `pixel_values` tem shape `[N_patches, C * T_p * P * P]` na ordem exata de blocos
            `spatial_merge_size x spatial_merge_size`. Numa imagem ou página, em que o quadro se repete `T_p` vezes, só o
            primeiro fica guardado (`[N_patches, C * P * P]`) e a torre o repete no dispositivo. Em `uint8` a torre normaliza no dispositivo, em ponto flutuante já
            chega normalizado. `grid_thw` é `(T_grid, H_grid, W_grid)` e `num_tokens_llm` é
            `(T_grid * H_grid * W_grid) // (spatial_merge_size ** 2)`. `instantes` só existe em vídeo: segundos de cada
            patch temporal, que viram as marcas de tempo do prompt.
    """

    tipo: str
    pixel_values: np.ndarray
    grid_thw: tuple[int, int, int]
    num_tokens_llm: int
    digest_blake2b: bytes
    instantes: tuple[float, ...] = ()


def _ler_ppm_p6_bytes(dados: bytes, *, max_pixels: int = MAX_PIXELS_DECODIFICACAO) -> np.ndarray:
    """Decodifica imagem PPM binária (`P6`, 8 bits/canal) diretamente de bytes sem depender de PIL.

    @param dados Conteúdo binário completo de um arquivo PPM P6.
    @param max_pixels Limite máximo permitido de pixels (`largura * altura`).
    @return Array RGB `uint8` contíguo `[H, W, 3]`.
    @throws ValueError Se o cabeçalho PPM não for P6 válido, exceder `max_pixels` ou o payload estiver truncado.
    """
    altura, largura, offset = parsear_cabecalho_ppm_p6(dados, max_pixels=max_pixels)
    esperado = altura * largura * 3
    restante = len(dados) - offset
    if restante < esperado:
        raise ValueError(f"Truncated PPM P6 payload: expected {esperado} bytes, got {restante}")
    arr = np.frombuffer(dados, dtype=np.uint8, count=esperado, offset=offset)
    return arr.reshape(altura, largura, 3).copy()


def _sondar_dimensoes_imagem_ffprobe(dados: bytes) -> tuple[int, int]:
    """Inspeciona `(largura, altura)` de uma imagem via `ffprobe` com whitelist estrita e timeout."""
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin is None:
        raise RuntimeError("'ffprobe' binary not found in PATH for safe image inspection")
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
        raise ValueError(f"ffprobe exceeded the {TIMEOUT_FFPROBE_S:g}s timeout while inspecting image") from exc

    if proc.returncode != 0 or not proc.stdout:
        detalhe = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"Failed to inspect image via ffprobe (rc={proc.returncode}): {detalhe}")
    try:
        meta = json.loads(proc.stdout.decode("utf-8", errors="replace"))
        streams = meta.get("streams") or []
        largura = int(streams[0]["width"])
        altura = int(streams[0]["height"])
    except Exception as exc:
        raise ValueError("ffprobe did not return valid dimensions for the image") from exc
    if largura <= 0 or altura <= 0:
        raise ValueError(f"Invalid image dimensions reported by ffprobe: {largura}x{altura}")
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


def decodificar_imagem_bytes(
    dados: bytes, *, fundo_transparente: tuple[int, int, int] | None = None
) -> np.ndarray:
    """Decodifica PNG/JPEG/WebP/GIF/BMP em array RGB `uint8` `[H, W, 3]`.

    @param dados Bytes brutos do arquivo de imagem.
    @param fundo_transparente Cor RGB pintada sob as áreas transparentes; None descarta a transparência.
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
        raise ValueError("Empty image bytes")
    _recusar_playlist_ou_manifesto(dados)
    if not _cabecalho_imagem_seguro(dados):
        raise ValueError("Invalid image header or format not allowed")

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
                if fundo_transparente is not None and (img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info):
                    img = img.convert("RGBA")
                    fundo = Image.new("RGBA", img.size, (*fundo_transparente, 255))
                    fundo.paste(img, (0, 0), img)
                    img = fundo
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
            raise ValueError(f"Failed to decode image via PIL ({erro_pil}) and ffmpeg not found") from erro_pil
        raise RuntimeError("No image decoder available: install Pillow or ffmpeg")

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
            f"ffmpeg exceeded the {TIMEOUT_SUBPROCESSO_MIDIA_S:g}s timeout while decoding image"
        ) from exc

    if proc.returncode != 0 or not proc.stdout:
        detalhe = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"Failed to decode image via ffmpeg (rc={proc.returncode}): {detalhe}")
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
    @llmdoc É a chamada que `torchvision.transforms.v2.functional.resize` faz para `uint8` no processador, usada pelos
            processadores oficiais de imagem e de vídeo; o resultado é idêntico byte a byte.
    """
    if imagem_rgb.ndim != 3 or imagem_rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB image [H, W, 3], got shape {imagem_rgb.shape}")
    if altura <= 0 or largura <= 0:
        raise ValueError(f"Invalid target dimensions: {altura}x{largura}")
    imagem_rgb = np.ascontiguousarray(imagem_rgb, dtype=np.uint8)
    if imagem_rgb.shape[0] == altura and imagem_rgb.shape[1] == largura:
        return imagem_rgb
    if not imagem_rgb.flags.writeable:
        imagem_rgb = imagem_rgb.copy()
    tensor = torch.from_numpy(imagem_rgb).permute(2, 0, 1).unsqueeze(0).contiguous()
    saida = F.interpolate(tensor, size=(altura, largura), mode="bicubic", align_corners=False, antialias=True)
    return np.ascontiguousarray(saida.squeeze(0).permute(1, 2, 0).numpy())


def patchificar_frames_rgb(
    frames_rgb: np.ndarray,
    cfg: ConfigVisaoQwen,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Corta frames RGB em patches na ordem exata `spatial_merge_size` do ViT Qwen3/Qwen4.

    @param frames_rgb Array `[T, H, W, 3]` (ou `[H, W, 3]` para imagem única) em `uint8`.
    @param cfg Configuração visual `ConfigVisaoQwen`.
    @return Tupla `(patches, grid_thw)` onde `patches` tem shape `[grid_t * grid_h * grid_w, C * T_p * P * P]` em
            `uint8` contíguo e `grid_thw = (grid_t, grid_h, grid_w)`.
    @throws ValueError Se `H` ou `W` não forem múltiplos de `cfg.fator_espacial` ou canais != `cfg.in_channels`.
    @llmdoc Duplica o último frame até que `T % temporal_patch_size == 0` (para imagem única `T=1 -> T=2`) e executa o
            reshape/transpose exato `(0, 3, 6, 4, 7, 2, 1, 5, 8)` sobre
            `(grid_t, T_p, C, grid_h//M, M, P, grid_w//M, M, P)`. A normalização fica para `normalizar_patches`, no
            dispositivo da torre: guardar `uint8` gasta um quarto da memória.
    """
    arr = np.asarray(frames_rgb, dtype=np.uint8)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.ndim != 4 or arr.shape[0] <= 0 or arr.shape[3] != cfg.in_channels:
        raise ValueError(
            f"frames_rgb must have shape [T, H, W, {cfg.in_channels}] with T>0, got {arr.shape}"
        )

    t_orig, h, w, canais = arr.shape
    fator = cfg.fator_espacial
    if h % fator != 0 or w % fator != 0:
        raise ValueError(
            f"Height ({h}) and width ({w}) must be multiples of fator_espacial={fator}"
        )

    resto_t = t_orig % cfg.temporal_patch_size
    if resto_t != 0:
        faltam = cfg.temporal_patch_size - resto_t
        pad_frames = np.repeat(arr[-1:], faltam, axis=0)
        arr = np.concatenate([arr, pad_frames], axis=0)

    grid_t = arr.shape[0] // cfg.temporal_patch_size
    grid_h = h // cfg.patch_size
    grid_w = w // cfg.patch_size
    m = cfg.spatial_merge_size
    p = cfg.patch_size
    patches = (
        arr.transpose(0, 3, 1, 2)
        .reshape(grid_t, cfg.temporal_patch_size, canais, grid_h // m, m, p, grid_w // m, m, p)
        .transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
        .reshape(grid_t * grid_h * grid_w, cfg.dim_patch_entrada)
    )
    return np.ascontiguousarray(patches), (grid_t, grid_h, grid_w)


def normalizar_patches(patches: torch.Tensor, cfg: ConfigVisaoQwen) -> torch.Tensor:
    """Aplica média e desvio do checkpoint a patches `uint8`, no dispositivo em que eles estão.

    @param patches Tensor `uint8` `[N_patches, C * T_p * P * P]`.
    @param cfg Configuração visual com `image_mean` e `image_std`.
    @return Tensor `float32` de mesma forma.
    @llmdoc Média e desvio multiplicados por 255 antes da conta, como `rescale_and_normalize` do processador oficial, para
            dar os mesmos bits em `float32`.
    """
    media = (torch.tensor(cfg.image_mean, device=patches.device) * 255.0).view(1, -1, 1)
    desvio = (torch.tensor(cfg.image_std, device=patches.device) * 255.0).view(1, -1, 1)
    canais = patches.to(torch.float32).view(patches.shape[0], cfg.in_channels, -1)
    return canais.sub_(media).div_(desvio).view(patches.shape)


def extrair_quadros_video(caminho: Path, plano: PlanoVideo) -> Iterator[np.ndarray]:
    """Decodifica o vídeo em fluxo e entrega só os quadros do plano, um por vez.

    @param caminho Arquivo gravado por `gravar_video`.
    @param plano Resultado de `planejar_video`.
    @return Iterador de arrays RGB `uint8` `[H, W, 3]` na resolução original, na ordem de `plano.indices`.
    @throws ValueError Nenhum quadro decodificado, tempo acima de `TIMEOUT_DECODIFICACAO_VIDEO_S` ou falta de mais de 10% dos
            quadros do plano (um quadro sempre é tolerado).
    @throws RuntimeError Se `ffmpeg` não estiver instalado.
    @llmdoc O plano conta pacotes, e alguns não geram imagem (quadro invisível do VP8, pacote danificado). Os que faltam no fim
            repetem o último entregue, para os tokens continuarem iguais aos contados pelo servidor HTTP.
            O filtro `select` refaz a conta de `indices_quadros` com os mesmos `double` e o mesmo arredondamento ao par, e só
            os quadros escolhidos são convertidos para RGB. A saída vai por um cano, sem arquivo intermediário, então a
            memória não cresce com a duração.
    """
    ffmpeg, _ = exigir_programas_video()
    n = len(plano.indices)
    total = plano.medidas.quadros
    if n == total:
        filtro = "null"
    elif n == 1:
        filtro = "select='eq(n,0)'"
    else:
        passo = f"{passo_amostragem(total, n):.17g}"
        filtro = (
            f"select='st(0,round(n/{passo})*{passo});st(1,floor(ld(0)));st(2,ld(0)-ld(1));"
            "eq(n,if(gt(ld(2),0.5),ld(1)+1,if(lt(ld(2),0.5),ld(1),ld(1)+mod(ld(1),2))))'"
        )
    comando = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-threads",
        str(THREADS_DECODIFICACAO_VIDEO),
        "-protocol_whitelist",
        PROTOCOL_WHITELIST_FFMPEG,
        "-format_whitelist",
        FORMAT_WHITELIST_VIDEO,
        "-i",
        str(caminho),
        "-map",
        "0:v:0",
        "-vf",
        f"{filtro},scale=flags=bicubic,format=rgb24",
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(n),
        "-f",
        "image2pipe",
        "-vcodec",
        "ppm",
        "pipe:1",
    ]
    estourou = threading.Event()
    with tempfile.TemporaryFile() as erros:
        proc = subprocess.Popen(comando, stdout=subprocess.PIPE, stderr=erros)

        def _encerrar() -> None:
            estourou.set()
            proc.kill()

        prazo = threading.Timer(TIMEOUT_DECODIFICACAO_VIDEO_S, _encerrar)
        prazo.daemon = True
        prazo.start()
        entregues = 0
        try:
            assert proc.stdout is not None
            while entregues < n:
                quadro = ler_ppm_do_cano(proc.stdout)
                if quadro is None:
                    break
                entregues += 1
                ultimo = quadro
                yield quadro
            if entregues < n:
                proc.wait()
                if estourou.is_set():
                    raise ValueError(
                        f"decoding the video took more than {TIMEOUT_DECODIFICACAO_VIDEO_S:g}s; send a shorter video or one "
                        "with a lower resolution"
                    )
                if entregues == 0 or n - entregues > max(1, n // 10):
                    erros.seek(0)
                    detalhe = erros.read(2000).decode("utf-8", errors="replace").replace(str(caminho), "video").strip()
                    raise ValueError(f"only {entregues} of the {n} sampled video frames could be decoded: {detalhe}")
                for _ in range(n - entregues):
                    yield ultimo
        finally:
            prazo.cancel()
            proc.kill()
            proc.wait()
            if proc.stdout is not None:
                proc.stdout.close()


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
            raise TypeError(f"Unsupported media type in hash_midias_blake2b: {type(item).__name__}")
    return h.digest()


class PreprocessadorMultimodalQwen:
    """Pré-processador puro (CPU) de imagens, vídeos e PDFs escaneados para o ViT Qwen3.8/Qwen4.

    @llmdoc Produz `MidiaProcessada` com patches prontos para `TorreVisualQwenMI300` e digest BLAKE2b de 16 bytes para
            cache de prefixo.
    """

    def __init__(self, cfg: ConfigVisaoQwen, *, tokenizador: Any = None, limite_tokens: int | None = None) -> None:
        """Guarda a configuração visual e o que o vídeo precisa para montar o prompt.

        @param cfg Configuração visual do checkpoint.
        @param tokenizador Tokenizador do motor, usado nas marcas de tempo. Sem ele, vídeo é recusado.
        @param limite_tokens Contexto máximo da vaga; um vídeo que não cabe nele é recusado antes de ser decodificado.
        """
        self.cfg = cfg
        self.tokenizador = tokenizador
        self.limite_tokens = limite_tokens
        especiais = getattr(tokenizador, "added_tokens_decoder", None) or {}
        self._ids_especiais = frozenset(int(tid) for tid in especiais)

    def processar_imagem_rgb(
        self,
        imagem_rgb: np.ndarray,
        *,
        opcoes: Mapping[str, Any] | None = None,
        bytes_origem: bytes | None = None,
    ) -> MidiaProcessada:
        """Redimensiona e patchifica uma imagem RGB `[H, W, 3]`.

        @param imagem_rgb Array RGB `uint8` `[H, W, 3]`.
        @param opcoes `min_pixels` e `max_pixels` do pedido (`normalizar_opcoes_midia`).
        @param bytes_origem Bytes brutos originais (usados no digest BLAKE2b quando fornecidos).
        @return `MidiaProcessada` com `tipo="imagem"` e `grid_thw=(1, H//patch, W//patch)`.
        @throws ValueError Imagem fora do formato ou limites de pixels acima do que o checkpoint aceita.
        @llmdoc As opções não entram no digest porque só mudam o tamanho final, e `grid_thw` já faz parte do registro da
                mídia no cache de prefixo.
        """
        if imagem_rgb.ndim != 3 or imagem_rgb.shape[2] != self.cfg.in_channels:
            raise ValueError(
                f"Expected RGB image [H, W, {self.cfg.in_channels}], got {imagem_rgb.shape}"
            )
        minimo, maximo = limites_pixels("imagem", opcoes or {}, self.cfg)
        h_novo, w_novo = redimensionar_inteligente(
            int(imagem_rgb.shape[0]),
            int(imagem_rgb.shape[1]),
            fator=self.cfg.fator_espacial,
            min_pixels=minimo,
            max_pixels=maximo,
        )
        img_redim = redimensionar_imagem_rgb(imagem_rgb, h_novo, w_novo)
        patches, grid_thw = patchificar_frames_rgb(img_redim[None, ...], self.cfg)
        por_quadro = (len(patches), self.cfg.in_channels, self.cfg.temporal_patch_size, -1)
        patches = np.ascontiguousarray(patches.reshape(por_quadro)[:, :, 0].reshape(len(patches), -1))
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

    def processar_imagem_bytes(self, dados: bytes, *, opcoes: Mapping[str, Any] | None = None) -> MidiaProcessada:
        """Decodifica e pré-processa uma imagem a partir de bytes brutos (PNG/JPEG/WebP/GIF/BMP)."""
        return self.processar_imagem_rgb(decodificar_imagem_bytes(dados), opcoes=opcoes, bytes_origem=dados)

    def processar_video_bytes(
        self,
        dados: bytes,
        *,
        opcoes: Mapping[str, Any] | None = None,
        limite_tokens: int | None = None,
    ) -> MidiaProcessada:
        """Amostra, decodifica e patchifica um vídeo como `Qwen3VLVideoProcessor`.

        @param dados Bytes do arquivo de vídeo.
        @param opcoes Opções do pedido (`normalizar_opcoes_midia`).
        @param limite_tokens Tokens livres no contexto; `None` não limita.
        @return `MidiaProcessada` com `tipo="video"`, `grid_thw=(T//T_p, H//P, W//P)` e os instantes de cada par.
        @throws ValueError Vídeo ilegível, opção inválida, tempo esgotado ou tokens acima de `limite_tokens`.
        @throws RuntimeError Se `ffmpeg` ou `ffprobe` não estiverem instalados.
        @llmdoc O limite é conferido antes de decodificar. Depois, cada par de quadros é redimensionado e patchificado assim
                que sai do `ffmpeg`, e só os patches finais ficam na memória.
        """
        cfg = self.cfg
        with tempfile.TemporaryDirectory(prefix="qwen_vid_") as pasta:
            caminho = gravar_video(dados, pasta)
            plano = planejar_video(medir_video(caminho), opcoes or {}, cfg)
            if limite_tokens is not None and plano.tokens > limite_tokens:
                raise ValueError(
                    f"the video needs {plano.tokens} tokens ({len(plano.indices)} frames of {plano.largura}x{plano.altura}) "
                    f"and only {max(0, limite_tokens)} fit in the context; lower fps, max_frames or max_pixels"
                )
            grid = (len(plano.instantes), plano.altura // cfg.patch_size, plano.largura // cfg.patch_size)
            por_par = grid[1] * grid[2]
            patches = np.empty((grid[0] * por_par, cfg.dim_patch_entrada), dtype=np.uint8)
            par: list[np.ndarray] = []
            prontos = 0
            for quadro in extrair_quadros_video(caminho, plano):
                par.append(redimensionar_imagem_rgb(quadro, plano.altura, plano.largura))
                if len(par) == cfg.temporal_patch_size:
                    patches[prontos : prontos + por_par] = patchificar_frames_rgb(np.stack(par), cfg)[0]
                    prontos += por_par
                    par.clear()
            if par:
                patches[prontos:] = patchificar_frames_rgb(np.stack(par), cfg)[0]

        h_digest = hashlib.blake2b(digest_size=16)
        h_digest.update(f"vid|quadros={plano.indices}|fps={plano.medidas.fps!r}|".encode("ascii"))
        h_digest.update(dados)
        return MidiaProcessada(
            tipo="video",
            pixel_values=patches,
            grid_thw=grid,
            num_tokens_llm=grid[0] * por_par // cfg.unidade_merge,
            digest_blake2b=h_digest.digest(),
            instantes=plano.instantes,
        )

    def processar_pdf_bytes(
        self,
        dados: bytes,
        *,
        opcoes: Mapping[str, Any] | None = None,
        limite_tokens: int | None = None,
    ) -> list[MidiaProcessada]:
        """Converte as páginas de um PDF digitalizado, cada uma como `MidiaProcessada` de imagem.

        @param dados Bytes do PDF.
        @param opcoes Opções do pedido (`normalizar_opcoes_midia`); sem `paginas`, entram todas.
        @param limite_tokens Tokens livres no contexto; `None` não limita.
        @return Uma mídia por página.
        @throws ValueError PDF ilegível, conversão acima do prazo ou tokens acima de `limite_tokens`.
        @throws RuntimeError Se nenhum conversor de PDF estiver instalado.
        @llmdoc O limite é conferido antes de converter. Cada página vira patches assim que sai do conversor, e só os patches
                ficam na memória.
        """
        opcoes = opcoes or {}
        tokens = contar_tokens_paginas_pdf(dados, opcoes, self.cfg)
        if limite_tokens is not None and sum(tokens) > limite_tokens:
            raise ValueError(
                f"the PDF needs {sum(tokens)} tokens ({len(tokens)} pages) and only {max(0, limite_tokens)} fit in the context; "
                "send fewer pages"
            )
        arquivo = hashlib.blake2b(dados, digest_size=32)
        saida: list[MidiaProcessada] = []
        numeros = numeros_paginas_pdf(opcoes.get("paginas", len(tokens)))
        for numero, pagina in zip(numeros, rasterizar_paginas_pdf(dados, paginas=numeros)):
            identidade = arquivo.copy()
            identidade.update(f"|pag:{numero - 1}".encode("ascii"))
            saida.append(self.processar_imagem_rgb(pagina, opcoes=opcoes, bytes_origem=identidade.digest()))
        return saida

    def marcas_tempo_videos(
        self,
        input_ids: Sequence[int],
        midias_videos: Sequence[MidiaProcessada],
    ) -> tuple[list[int], list[list[list[int]]]]:
        """Tokeniza as marcas de tempo de cada vídeo do prompt.

        @param input_ids Prompt com um marcador por mídia.
        @param midias_videos Vídeos na ordem dos marcadores.
        @return Tupla `(ids, marcas)`: `marcas[v][q]` são os tokens escritos antes do par de quadros `q` do vídeo `v`, e
                `ids` é o prompt sem os tokens de texto que passaram para dentro da primeira marca.
        @throws RuntimeError Se o preprocessador foi criado sem tokenizador.
        @llmdoc No Flash, o processador oficial troca o marcador inteiro antes de tokenizar, então a primeira marca encosta no
                texto anterior e o `<` pode se juntar ao fim dele (`Video 1: <0.3 seconds>` tem o token ` <`). Só espaços e
                pontuação se juntam a `<`; o trecho é refeito quando a tokenização isolada dele reproduz os tokens do
                prompt. No Qwen4 a marca vem depois de `<|vision_start|>` e nada se junta.
        """
        ids = [int(tid) for tid in input_ids]
        if not midias_videos:
            return ids, []
        if self.tokenizador is None:
            raise RuntimeError("video input needs the model tokenizer to write the frame timestamps")

        def _codificar(texto: str) -> list[int]:
            return [int(tid) for tid in self.tokenizador.encode(texto, add_special_tokens=False)]

        def _decodificar(trecho: list[int]) -> str:
            return self.tokenizador.decode(trecho, skip_special_tokens=False, clean_up_tokenization_spaces=False)

        marcas = [[_codificar(texto_marca_tempo(t)) for t in midia.instantes] for midia in midias_videos]
        if self.cfg.delimitador_externo_video:
            return ids, marcas

        saida: list[int] = []
        cursor = 0
        posicoes = [pos for pos, tid in enumerate(ids) if tid == self.cfg.video_token_id]
        for midia, marcas_video, pos in zip(midias_videos, marcas, posicoes):
            fim_texto = pos - 1
            inicio = fim_texto
            while (
                inicio > cursor
                and ids[inicio - 1] not in self._ids_especiais
                and re.search(r"[^\W_]", _decodificar([ids[inicio - 1]])) is None
            ):
                inicio -= 1
            trecho = ids[inicio:fim_texto]
            if trecho:
                texto = _decodificar(trecho)
                if _codificar(texto) == trecho:
                    marcas_video[0] = _codificar(texto + texto_marca_tempo(midia.instantes[0]))
                    saida.extend(ids[cursor:inicio])
                    cursor = fim_texto
        saida.extend(ids[cursor:])
        return saida, marcas


# =================================================================================================
# 2. Expansão de placeholders e 3D M-RoPE
# =================================================================================================


def _validar_grid_thw(grid: tuple[int, int, int], merge: int, rotulo: str) -> tuple[int, int, int]:
    """Valida uma tupla `(t, h, w)` garantindo positividade e divisibilidade espacial por `merge`."""
    if len(grid) != 3:
        raise ValueError(f"{rotulo}: expected (t, h, w), got {grid}")
    t, h, w = int(grid[0]), int(grid[1]), int(grid[2])
    if t <= 0 or h <= 0 or w <= 0:
        raise ValueError(f"{rotulo}: dimensions must be positive, got {(t, h, w)}")
    if h % merge != 0 or w % merge != 0:
        raise ValueError(
            f"{rotulo}: h ({h}) and w ({w}) must be multiples of spatial_merge_size ({merge})"
        )
    return t, h, w


def video_troca_marcador(ids: Sequence[int], pos: int, cfg: ConfigVisaoQwen) -> bool:
    """Diz se os blocos por quadro substituem o marcador de vídeo inteiro, delimitadores incluídos.

    @param ids Prompt com um marcador por mídia.
    @param pos Posição do `video_token_id`.
    @param cfg Configuração visual `ConfigVisaoQwen`.
    @return Verdadeiro no Flash quando o marcador está entre `<|vision_start|>` e `<|vision_end|>`.
    """
    return (
        not cfg.delimitador_externo_video
        and 0 < pos < len(ids) - 1
        and ids[pos - 1] == cfg.vision_start_token_id
        and ids[pos + 1] == cfg.vision_end_token_id
    )


def expandir_tokens_midia(
    input_ids: Sequence[int],
    grids_imagem: Sequence[tuple[int, int, int]],
    grids_video: Sequence[tuple[int, int, int]],
    cfg: ConfigVisaoQwen,
    *,
    marcas_video: Sequence[Sequence[Sequence[int]]] | None = None,
) -> list[int]:
    """Substitui cada placeholder `image_token_id` / `video_token_id` pela contagem comprimida de tokens visuais.

    @param input_ids Sequência original de IDs de token contendo 1 token placeholder por mídia.
    @param grids_imagem Lista de `(t, h, w)` na ordem em que os placeholders de imagem aparecem.
    @param grids_video Lista de `(t, h, w)` na ordem em que os placeholders de vídeo aparecem.
    @param cfg Configuração visual `ConfigVisaoQwen`.
    @param marcas_video Tokens da marca de tempo de cada patch temporal de cada vídeo
           (`PreprocessadorMultimodalQwen.marcas_tempo_videos`); sem elas, o vídeo vira um bloco único.
    @return Nova lista `list[int]` expandida pronta para embedding de texto + injeção visual.
    @throws ValueError Se o número de placeholders em `input_ids` divergir do número de grids fornecidos
            ou se qualquer grid não for divisível por `spatial_merge_size`.
    @llmdoc Cada ocorrência de `image_token_id` (248056) ou `video_token_id` (248057) vira exatamente
            `(t * h * w) // (spatial_merge_size ** 2)` tokens consecutivos do mesmo ID. Com `marcas_video`, cada patch
            temporal vira a marca de tempo seguida de `<|vision_start|>`, os tokens do quadro e `<|vision_end|>`; o par de
            delimitadores do marcador some, a não ser que `cfg.delimitador_externo_video` mande mantê-lo.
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
                f"Unconsumed surplus grids_imagem: consumed 0, provided {len(grids_imagem)}"
            )
        if grids_video:
            raise ValueError(
                f"Unconsumed surplus grids_video: consumed 0, provided {len(grids_video)}"
            )
        return ids_arr.tolist()

    ids_lista = ids_arr.tolist()
    idx_img = 0
    idx_vid = 0
    cursor = 0
    expandidos: list[int] = []

    for pos_np in pos_vis.tolist():
        tid = ids_lista[pos_np]
        troca_marcador = tid == vid_id and marcas_video is not None and video_troca_marcador(ids_lista, pos_np, cfg)
        inicio = pos_np - 1 if troca_marcador else pos_np
        if inicio > cursor:
            expandidos.extend(ids_lista[cursor:inicio])
        if tid == img_id:
            if idx_img >= len(grids_imagem):
                raise ValueError(
                    f"More image placeholders in input_ids than grids_imagem ({len(grids_imagem)})"
                )
            t, h, w = _validar_grid_thw(grids_imagem[idx_img], merge, f"grids_imagem[{idx_img}]")
            idx_img += 1
            n_toks = (t * h * w) // unidade
            expandidos.extend([img_id] * n_toks)
        else:
            if idx_vid >= len(grids_video):
                raise ValueError(
                    f"More video placeholders in input_ids than grids_video ({len(grids_video)})"
                )
            t, h, w = _validar_grid_thw(grids_video[idx_vid], merge, f"grids_video[{idx_vid}]")
            if marcas_video is None:
                expandidos.extend([vid_id] * ((t * h * w) // unidade))
            else:
                marcas = marcas_video[idx_vid]
                if len(marcas) != t:
                    raise ValueError(f"grids_video[{idx_vid}] has {t} temporal patches, but {len(marcas)} timestamps")
                quadro = [int(cfg.vision_start_token_id), *([vid_id] * ((h * w) // unidade)), int(cfg.vision_end_token_id)]
                for marca in marcas:
                    expandidos.extend(marca)
                    expandidos.extend(quadro)
            idx_vid += 1
        cursor = pos_np + (2 if troca_marcador else 1)

    if cursor < n_ids:
        expandidos.extend(ids_lista[cursor:])

    if idx_img != len(grids_imagem):
        raise ValueError(
            f"Unconsumed surplus grids_imagem: consumed {idx_img}, provided {len(grids_imagem)}"
        )
    if idx_vid != len(grids_video):
        raise ValueError(
            f"Unconsumed surplus grids_video: consumed {idx_vid}, provided {len(grids_video)}"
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
        raise ValueError(f"inicio_pos_rope must be >= 0, got {inicio_pos_rope}")
    ids = np.asarray(input_ids_expandidos, dtype=np.int64).reshape(-1)
    comp = int(ids.shape[0])
    lista_img = list(grids_imagem) if grids_imagem is not None else []
    lista_vid = list(grids_video) if grids_video is not None else []

    if comp == 0:
        if lista_img or lista_vid:
            raise ValueError("input_ids_expandidos is empty, but image/video grids were provided")
        return np.zeros((3, 0), dtype=np.int64), 0

    img_id = int(cfg.image_token_id)
    vid_id = int(cfg.video_token_id)
    pos_vis = np.flatnonzero((ids == img_id) | (ids == vid_id))
    if not lista_img and not lista_vid:
        if pos_vis.size > 0:
            raise ValueError(
                "input_ids_expandidos contains image/video tokens without matching grids_imagem/grids_video"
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
                        f"image_token_id run at position {run_start} has no matching entry in grids_imagem"
                    )
                t, h, w = grids_img_val[idx_img]
                idx_img += 1
                llm_t, llm_h, llm_w = t, h // merge, w // merge
                esperado = llm_t * llm_h * llm_w
                if run_len != esperado:
                    raise ValueError(
                        f"Image run #{idx_img - 1} has {run_len} tokens, but grid {(t, h, w)} "
                        f"requires {esperado} tokens (llm_thw={(llm_t, llm_h, llm_w)})"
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
                            f"Per-frame video block at position {run_start} has {run_len} tokens, "
                            f"expected {esperado_frame}"
                        )
                    num_frames_run = 1
                    vid_frames_restantes -= 1
                else:
                    if idx_vid >= len(grids_vid_val):
                        raise ValueError(
                            f"video_token_id run at position {run_start} has no matching entry in grids_video"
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
                            f"Video run #{idx_vid - 1} has {run_len} tokens, but grid {(t, h, w)} "
                            f"requires {esperado_total} (single block) or {esperado_frame} (per frame)"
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
            f"grids_imagem not fully consumed: used {idx_img} of {len(grids_img_val)}"
        )
    if idx_vid != len(grids_vid_val) or vid_frames_restantes != 0:
        raise ValueError(
            f"grids_video not fully consumed: used {idx_vid} of {len(grids_vid_val)}, "
            f"remaining frames={vid_frames_restantes}"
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
    """Monta `(cos, sin)` `[L, half]` combinando os 3 eixos `[T, H, W]` conforme regra canônica 3D M-RoPE.

    @param pos_3d Array ou Tensor `[3, L]` (`int64`) com posições `[T, H, W]` por token.
    @param cos_cache Tabela RoPE pré-calculada `[max_pos, half]` (ex.: `[262144, 32]` BF16).
    @param sin_cache Tabela RoPE pré-calculada `[max_pos, half]` com mesmo shape/dtype/device de `cos_cache`.
    @param mrope_section Tupla `(section_t, section_h, section_w)` somando `half` (padrão `(11, 11, 10)`).
    @param interleaved Se `True`, usa intercalação `T, H, W, T, H, W, ...` idêntica aos kernels nativos.
    @return Tupla `(cos_out, sin_out)` contíguos de shape `[L, half]`, mesmo `dtype` e `device` de `cos_cache`.
    @throws ValueError Se shapes, `mrope_section` ou limites de posição em `cos_cache` forem inválidos.
            - `interleaved=True`: `axis=0` (padrão); se `freq % 3 == 1 and freq < 3 * section_h` -> `axis=1`;
              se `freq % 3 == 2 and freq < 3 * section_w` -> `axis=2`.
            - `interleaved=False`: `[0, section_t) -> 0`, `[section_t, section_t + section_h) -> 1`, restante -> `2`.
    """
    if cos_cache.ndim != 2 or sin_cache.shape != cos_cache.shape:
        raise ValueError(
            f"cos_cache and sin_cache must be 2D with the same shape, got {cos_cache.shape} and {sin_cache.shape}"
        )
    capacidade, half = int(cos_cache.shape[0]), int(cos_cache.shape[1])
    if len(mrope_section) != 3:
        raise ValueError(f"mrope_section must have 3 elements, got {mrope_section}")
    sec_t, sec_h, sec_w = int(mrope_section[0]), int(mrope_section[1]), int(mrope_section[2])
    if sec_t < 0 or sec_h < 0 or sec_w < 0 or (sec_t + sec_h + sec_w) != half:
        raise ValueError(
            f"Sum of mrope_section {mrope_section} ({sec_t + sec_h + sec_w}) must equal half={half}"
        )

    device = cos_cache.device
    if isinstance(pos_3d, torch.Tensor):
        pos_t = pos_3d.to(device=device, dtype=torch.long)
    else:
        pos_t = torch.as_tensor(pos_3d, dtype=torch.long, device=device)

    if pos_t.ndim != 2 or pos_t.shape[0] != 3:
        raise ValueError(f"pos_3d must have shape [3, L], got {tuple(pos_t.shape)}")

    comp = int(pos_t.shape[1])
    if comp == 0:
        vazio = torch.empty((0, half), dtype=cos_cache.dtype, device=device)
        return vazio, vazio.clone()

    min_pos = int(pos_t.min().item())
    max_pos = int(pos_t.max().item())
    if min_pos < 0 or max_pos >= capacidade:
        raise ValueError(
            f"M-RoPE positions outside the RoPE table capacity [0, {capacidade}): min={min_pos}, max={max_pos}"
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
# 3. Torre Visual PyTorch/ROCm standalone 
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
    raise ValueError(f"Unsupported visual activation function: {nome!r}")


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
        raise RuntimeError("Package 'safetensors' is required to load checkpoint weights") from exc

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
            f"Neither model.safetensors.index.json nor model.safetensors found in {pasta}"
        )

    if not por_shard:
        raise RuntimeError(f"No 'model.visual.*' tensor found in the checkpoint at {pasta}")

    pesos: dict[str, torch.Tensor] = {}
    for caminho_shard, lista_chaves in sorted(por_shard.items()):
        if not caminho_shard.is_file():
            raise FileNotFoundError(f"Missing visual shard: {caminho_shard}")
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
    """Torre visual PyTorch/ROCm standalone  para Qwen3.8-Flash-Next e Qwen4-35B-A3B.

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
            raise KeyError(f"Missing {len(faltantes)} required visual tensors (e.g.: {amostra})")

        def _copiar(param: nn.Parameter, chave: str, *, aceitar_patch_2d: bool = False) -> None:
            src = mapa[chave]
            if aceitar_patch_2d and src.ndim == 2 and src.shape == (self.cfg.hidden_size, self.cfg.dim_patch_entrada):
                src = src.reshape(param.shape)
            if tuple(src.shape) != tuple(param.shape):
                raise ValueError(
                    f"Incompatible shape in {chave}: expected {tuple(param.shape)}, got {tuple(src.shape)}"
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

        @param pixel_values Patches `[N_patches, C * T_p * P * P]` (ou `[N_patches, C * P * P]` em imagens), NumPy ou Tensor: `uint8` é normalizado aqui, ponto
               flutuante já chega normalizado.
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
            raise ValueError(f"grid_thw must have shape [M, 3] with M>0, got {tuple(grid_t.shape)}")

        total_patches_esperado = 0
        seqlens: list[int] = []
        for idx, linha in enumerate(grid_t.tolist()):
            t, h, w = _validar_grid_thw((linha[0], linha[1], linha[2]), self.cfg.spatial_merge_size, f"grid_thw[{idx}]")
            total_patches_esperado += t * h * w
            area = h * w
            seqlens.extend([area] * t)

        px = torch.as_tensor(pixel_values).to(device=device)
        if px.ndim == 2 and px.shape[1] * self.cfg.temporal_patch_size == self.cfg.dim_patch_entrada:
            # Imagem: um quadro só, repetido na dimensão do tempo.
            px = px.view(px.shape[0], self.cfg.in_channels, 1, -1).expand(-1, -1, self.cfg.temporal_patch_size, -1)
            px = px.reshape(px.shape[0], -1)
        if px.ndim != 2 or px.shape[1] != self.cfg.dim_patch_entrada:
            raise ValueError(
                f"pixel_values must have shape [N_patches, {self.cfg.dim_patch_entrada}], got {tuple(px.shape)}"
            )
        if int(px.shape[0]) != total_patches_esperado:
            raise ValueError(
                f"pixel_values has {px.shape[0]} patches, but grid_thw requires {total_patches_esperado}"
            )
        if px.dtype == torch.uint8:
            px = normalizar_patches(px, self.cfg)
        px = px.to(dtype=dtype)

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
    def codificar_bloco(self, midias: Sequence[MidiaProcessada], bloco: Sequence[tuple[int, int, int]]) -> torch.Tensor:
        """Codifica um bloco de `planejar_blocos_torre` num lote só.

        @param midias A mesma sequência que gerou o plano.
        @param bloco Partes `(índice da mídia, primeiro patch temporal, fim exclusivo)`.
        @return Tensor `[tokens do bloco, out_hidden_size]` no dtype e dispositivo da torre.
        """
        pixels: list[np.ndarray] = []
        grids: list[tuple[int, int, int]] = []
        for indice, t0, t1 in bloco:
            _, h, w = midias[indice].grid_thw
            pixels.append(midias[indice].pixel_values[t0 * h * w : t1 * h * w])
            grids.append((t1 - t0, h, w))
        return self.forward(pixels[0] if len(pixels) == 1 else np.concatenate(pixels, axis=0), grids)


def planejar_blocos_torre(midias: Sequence[MidiaProcessada]) -> list[list[tuple[int, int, int]]]:
    """Divide as mídias nos blocos de até `PATCHES_POR_BLOCO_TORRE` patches que a torre roda por vez.

    @param midias Mídias na ordem do prompt (todas de imagem ou todas de vídeo).
    @return Um bloco por item, com as partes `(índice da mídia, primeiro patch temporal, fim exclusivo)`.
    @llmdoc O corte cai sempre entre patches temporais, que a atenção da torre não cruza. Um quadro maior que o limite vai
            sozinho num bloco.
    """
    blocos: list[list[tuple[int, int, int]]] = []
    atual: list[tuple[int, int, int]] = []
    no_bloco = 0
    for indice, midia in enumerate(midias):
        t, h, w = midia.grid_thw
        area = h * w
        feitos = 0
        while feitos < t:
            cabem = max(0, PATCHES_POR_BLOCO_TORRE - no_bloco) // area
            if cabem == 0 and no_bloco > 0:
                blocos.append(atual)
                atual, no_bloco = [], 0
                continue
            n = min(t - feitos, max(1, cabem))
            atual.append((indice, feitos, feitos + n))
            no_bloco += n * area
            feitos += n
    if atual:
        blocos.append(atual)
    return blocos
