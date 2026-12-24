"""Contas de mídia dos Qwen sem torch nem numpy: medidas, redimensionamento, quadros de vídeo e tokens no contexto.

O motor (`vision_tower.py`, `prefill.py`) e o servidor HTTP usam as mesmas funções daqui, então a contagem feita antes de o
pedido entrar na fila é a que o motor vai gastar. Só a biblioteca padrão é importada no topo; `PIL` (medidas de imagem) e
`pypdf` (medidas das páginas) são importados dentro das funções que precisam deles.

O vídeo segue `Qwen3VLVideoProcessor` (`transformers`): `fps` quadros por segundo entre `min_frames` e `max_frames`, quadros
igualmente espaçados, total de pixels do vídeo inteiro limitado por `size.longest_edge` e uma marca de tempo antes de cada par
de quadros.

@package redline.engine.contas_midia
"""

from __future__ import annotations

import json
import math
import re
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


# Limites de segurança e robustez para decodificação de mídia em CPU
MAX_PIXELS_DECODIFICACAO: int = 64_000_000
MAX_DIMENSAO_SAIDA_MIDIA: int = 2048
MAX_BYTES_STDOUT_PPM: int = MAX_DIMENSAO_SAIDA_MIDIA * MAX_DIMENSAO_SAIDA_MIDIA * 3 + 4096
TIMEOUT_SUBPROCESSO_MIDIA_S: float = 30.0
TIMEOUT_FFPROBE_S: float = 15.0
TIMEOUT_DECODIFICACAO_VIDEO_S: float = 240.0
MAX_DPI_GS: int = 300
DPI_PDF: int = 150
CAIXA_PADRAO_PDF: tuple[float, float, float, float] = (0.0, 0.0, 612.0, 792.0)
"""Tamanho que os conversores dão a uma página de PDF sem medida válida (carta, em pontos)."""
TOKENS_MARCADOR_MIDIA: int = 3
"""Tokens do marcador de uma mídia no prompt dos Qwen: `<|vision_start|>`, o da mídia e `<|vision_end|>`."""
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
class ConfigVisaoQwen:
    """Configuração estrutural da torre visual, pré-processamento e 3D M-RoPE dos checkpoints Qwen3.8/Qwen4.

    @llmdoc Espelha exatamente `config.json["vision_config"]`, tokens especiais top-level,
            `text_config["rope_parameters"]` e parâmetros opcionais de `preprocessor_config.json` /
            `video_preprocessor_config.json`. `delimitador_externo_video` diz se o par `<|vision_start|>`/`<|vision_end|>`
            do marcador de vídeo continua em volta dos blocos por quadro: o processador do Qwen4 (`processing_qwen4.py`)
            troca só o `<|video_pad|>`, e o do Flash (`Qwen3VLProcessor`) troca o marcador inteiro.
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
    fps_video: float = 2.0
    min_frames_video: int = 4
    max_frames_video: int = 768
    delimitador_externo_video: bool = False

    def __post_init__(self) -> None:
        if self.depth <= 0:
            raise ValueError(f"depth must be positive, got {self.depth}")
        if self.hidden_size <= 0 or self.num_heads <= 0 or self.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by num_heads ({self.num_heads})"
            )
        if self.head_dim % 4 != 0:
            raise ValueError(
                f"head_dim ({self.head_dim}) must be a multiple of 4 for axial 2D RoPE"
            )
        if self.patch_size <= 0 or self.spatial_merge_size <= 0 or self.temporal_patch_size <= 0:
            raise ValueError("patch_size, spatial_merge_size and temporal_patch_size must be positive")
        if self.in_channels <= 0 or self.out_hidden_size <= 0:
            raise ValueError("in_channels and out_hidden_size must be positive")
        lado = math.isqrt(self.num_position_embeddings)
        if lado * lado != self.num_position_embeddings or lado <= 0:
            raise ValueError(
                f"num_position_embeddings ({self.num_position_embeddings}) must be a positive perfect square"
            )
        if len(self.mrope_section) != 3 or any(s < 0 for s in self.mrope_section):
            raise ValueError(f"invalid mrope_section: {self.mrope_section}")
        if len(self.image_mean) != self.in_channels or len(self.image_std) != self.in_channels:
            raise ValueError("image_mean and image_std must have length equal to in_channels")
        if any(s <= 0.0 for s in self.image_std):
            raise ValueError(f"image_std must contain only positive values: {self.image_std}")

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
            raise FileNotFoundError(f"config.json not found in {pasta}")
        bruto = json.loads(arq_cfg.read_text(encoding="utf-8"))

        vcfg = bruto.get("vision_config")
        if not isinstance(vcfg, dict):
            raise ValueError(f"config.json in {pasta} has no 'vision_config' section")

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
        fps_vid, min_frames_vid, max_frames_vid = 2.0, 4, 768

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
            fps_vid = float(vpre.get("fps") or fps_vid)
            min_frames_vid = int(vpre.get("min_frames") or min_frames_vid)
            max_frames_vid = int(vpre.get("max_frames") or max_frames_vid)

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
            fps_video=fps_vid,
            min_frames_video=min_frames_vid,
            max_frames_video=max_frames_vid,
            delimitador_externo_video=bruto.get("model_type") == "qwen4_moe",
        )


def _recusar_playlist_ou_manifesto(dados: bytes) -> None:
    """Recusa payloads com cabeçalhos de playlist, manifesto ou indireção (`#EXTM3U`, `ffconcat`, URLs etc.)."""
    amostra = dados[:256].lstrip(b" \t\r\n\x00\xef\xbb\xbf").lower()
    for prefixo in _PREFIXOS_PLAYLIST_BLOQUEADOS:
        if amostra.startswith(prefixo):
            raise ValueError(
                "Playlist header or media indirection not allowed "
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
        raise ValueError(f"Invalid dimensions for redimensionar_inteligente: {altura}x{largura}")
    if fator <= 0:
        raise ValueError(f"fator must be positive, got {fator}")
    if min_pixels <= 0 or max_pixels < min_pixels:
        raise ValueError(f"Invalid pixel range: [{min_pixels}, {max_pixels}]")
    if max(altura, largura) / min(altura, largura) > razao_maxima:
        raise ValueError(
            f"Extreme aspect ratio ({altura}x{largura}) exceeds the limit {razao_maxima}"
        )

    h_bar = round(altura / fator) * fator
    w_bar = round(largura / fator) * fator

    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((altura * largura) / float(max_pixels))
        h_bar = max(fator, math.floor(altura / beta / fator) * fator)
        w_bar = max(fator, math.floor(largura / beta / fator) * fator)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(float(min_pixels) / (altura * largura))
        h_bar = max(fator, math.ceil(altura * beta / fator) * fator)
        w_bar = max(fator, math.ceil(largura * beta / fator) * fator)

    return int(h_bar), int(w_bar)


def redimensionar_video(
    quadros: int,
    altura: int,
    largura: int,
    *,
    fator: int,
    fator_temporal: int,
    min_pixels: int,
    max_pixels: int,
) -> tuple[int, int]:
    """Calcula o tamanho de cada quadro para o vídeo inteiro caber em `[min_pixels, max_pixels]`.

    @param quadros Quadros amostrados (`>= 1`).
    @param altura Altura original em pixels.
    @param largura Largura original em pixels.
    @param fator Múltiplo espacial obrigatório (`patch_size * spatial_merge_size`).
    @param fator_temporal Quadros por patch temporal; o total é contado já arredondado para cima.
    @param min_pixels Total mínimo de pixels somando os quadros.
    @param max_pixels Total máximo de pixels somando os quadros.
    @return Tupla `(altura_alvo, largura_alvo)` divisível por `fator`.
    @throws ValueError Se as dimensões ou a razão de aspecto forem inválidas.
    @llmdoc Fórmula `smart_resize` de `video_processing_qwen3_vl.py`, que difere da de imagem por contar os quadros e por
            ampliar primeiro o lado menor que `fator`.
    """
    if quadros <= 0 or altura <= 0 or largura <= 0:
        raise ValueError(f"Invalid video dimensions: {quadros} frames of {largura}x{altura}")
    if altura < fator or largura < fator:
        escala = max(fator / altura, fator / largura)
        altura = int(altura * escala)
        largura = int(largura * escala)
    if max(altura, largura) / min(altura, largura) > 200:
        raise ValueError(f"Extreme video aspect ratio ({largura}x{altura}) exceeds the limit 200")

    h_bar = round(altura / fator) * fator
    w_bar = round(largura / fator) * fator
    t_bar = math.ceil(quadros / fator_temporal) * fator_temporal
    if t_bar * h_bar * w_bar > max_pixels:
        beta = math.sqrt((t_bar * altura * largura) / max_pixels)
        h_bar = max(fator, math.floor(altura / beta / fator) * fator)
        w_bar = max(fator, math.floor(largura / beta / fator) * fator)
    elif t_bar * h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (t_bar * altura * largura))
        h_bar = math.ceil(altura * beta / fator) * fator
        w_bar = math.ceil(largura * beta / fator) * fator
    return h_bar, w_bar


def normalizar_opcoes_midia(tipo: str, opcoes: Mapping[str, Any] | None) -> dict[str, Any]:
    """Valida `midias[i].opcoes` e devolve só as que mudam a mídia daquele tipo.

    @param tipo `"imagem"`, `"pdf"` ou `"video"`.
    @param opcoes `fps`, `max_frames`, `do_sample_frames`, `min_pixels`, `max_pixels` e, num PDF, `paginas`; valor `None`
           equivale a ausente.
    @return Dicionário novo, vazio quando nada muda em relação ao padrão do modelo.
    @throws ValueError Opção desconhecida, valor inválido ou `min_pixels` acima de `max_pixels`.
    @llmdoc `fps`, `max_frames` e `do_sample_frames` chegam para todas as mídias do pedido quando vêm de
            `mm_processor_kwargs`; numa imagem ou num PDF são conferidos e não têm efeito. No vídeo, `min_pixels` e
            `max_pixels` valem para a soma de todos os quadros, como `size` no processador oficial. `paginas` diz quais
            páginas do PDF entram: um número são as primeiras, e uma lista crescente são aquelas, contadas a partir de 1, e
            volta como tupla. Quem decide é o servidor HTTP, que conhece a conversa.
    """
    if not opcoes:
        return {}
    conhecidas = ("fps", "max_frames", "do_sample_frames", "min_pixels", "max_pixels") + (("paginas",) if tipo == "pdf" else ())
    estranhas = sorted(str(chave) for chave in opcoes if chave not in conhecidas)
    if estranhas:
        raise ValueError(f"unknown media option(s): {', '.join(estranhas)}")
    limpas: dict[str, Any] = {}
    for chave in conhecidas:
        valor = opcoes.get(chave)
        if valor is None:
            continue
        if chave == "do_sample_frames":
            if not isinstance(valor, bool):
                raise ValueError(f"media option do_sample_frames must be a boolean, got {valor!r}")
        elif chave == "fps":
            if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not math.isfinite(valor) or valor <= 0:
                raise ValueError(f"media option fps must be a positive number, got {valor!r}")
        elif chave == "paginas" and isinstance(valor, (list, tuple)):
            valor = tuple(valor)
            if (not valor or any(isinstance(p, bool) or not isinstance(p, int) or p < 1 for p in valor)
                    or any(a >= b for a, b in zip(valor, valor[1:]))):
                raise ValueError("media option paginas must be a positive integer or a non-empty list of page numbers in "
                                 "increasing order")
        elif isinstance(valor, bool) or not isinstance(valor, int) or valor < 1:
            raise ValueError(f"media option {chave} must be a positive integer, got {valor!r}")
        limpas[chave] = valor
    if limpas.get("min_pixels", 1) > limpas.get("max_pixels", math.inf):
        raise ValueError(
            f"media option min_pixels ({limpas['min_pixels']}) is above max_pixels ({limpas['max_pixels']})"
        )
    if tipo != "video":
        return {chave: valor for chave, valor in limpas.items() if chave in ("min_pixels", "max_pixels", "paginas")}
    if limpas.get("do_sample_frames") is False:
        limpas.pop("fps", None)
        limpas.pop("max_frames", None)
    else:
        limpas.pop("do_sample_frames", None)
    return limpas


def limites_pixels(tipo: str, opcoes: Mapping[str, Any], cfg: ConfigVisaoQwen) -> tuple[int, int]:
    """Junta os limites de pixels do checkpoint com os do pedido.

    @param tipo `"video"` usa os limites de vídeo; os outros tipos, os de imagem.
    @param opcoes Resultado de `normalizar_opcoes_midia`.
    @param cfg Configuração visual do modelo.
    @return Tupla `(min_pixels, max_pixels)`. O limite que o pedido não deu cede ao que ele deu.
    @throws ValueError Imagem com limite acima do que o checkpoint declara, que é o maior segmento de atenção da torre.
    """
    padrao = (
        (cfg.min_pixels_video, cfg.max_pixels_video)
        if tipo == "video"
        else (cfg.min_pixels_imagem, cfg.max_pixels_imagem)
    )
    minimo = int(opcoes.get("min_pixels", padrao[0]))
    maximo = int(opcoes.get("max_pixels", padrao[1]))
    if tipo != "video" and max(int(opcoes.get("min_pixels", 0)), int(opcoes.get("max_pixels", 0))) > padrao[1]:
        raise ValueError(f"min_pixels and max_pixels of an image cannot exceed {padrao[1]}")
    if "max_pixels" in opcoes:
        minimo = min(minimo, maximo)
    else:
        maximo = max(minimo, maximo)
    return minimo, maximo


@dataclass(frozen=True)
class MedidasVideo:
    """Medidas do primeiro fluxo de vídeo de um arquivo.

    @llmdoc `fps` é quadros divididos pela duração dos pacotes, a mesma conta do decodificador padrão do processador oficial
            (`torchcodec` no modo exato). `altura` e `largura` já consideram a rotação gravada no arquivo.
    """

    quadros: int
    fps: float
    altura: int
    largura: int


@dataclass(frozen=True)
class PlanoVideo:
    """Quadros a extrair de um vídeo, tamanho de cada um e instante de cada par.

    @llmdoc `indices` são posições na ordem de exibição; `instantes` tem um valor por patch temporal, em segundos.
    """

    medidas: MedidasVideo
    indices: tuple[int, ...]
    instantes: tuple[float, ...]
    altura: int
    largura: int
    tokens: int


def exigir_programas_video() -> tuple[str, str]:
    """Localiza os programas externos que o vídeo usa.

    @return Caminhos de `ffmpeg` e `ffprobe`.
    @throws RuntimeError Se algum não estiver instalado no servidor.
    """
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        raise RuntimeError(
            "Video input needs the 'ffmpeg' and 'ffprobe' programs, which are not installed on this server"
        )
    return ffmpeg, ffprobe


def medir_video(caminho: Path) -> MedidasVideo:
    """Lê quadros, taxa e dimensões percorrendo os pacotes do vídeo, sem decodificar.

    @param caminho Arquivo de vídeo local.
    @return Medidas do primeiro fluxo de vídeo.
    @throws ValueError Arquivo sem vídeo legível ou leitura acima de `TIMEOUT_FFPROBE_S`.
    @throws RuntimeError Se `ffprobe` não estiver instalado.
    @llmdoc Conta pacotes em vez de confiar em `nb_frames`, que falta em WebM e Matroska. Pacotes marcados para descarte
            (corte por lista de edição) ficam fora, como no decodificador.
    """
    _, ffprobe = exigir_programas_video()
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-protocol_whitelist",
                PROTOCOL_WHITELIST_FFMPEG,
                "-format_whitelist",
                FORMAT_WHITELIST_VIDEO,
                "-select_streams",
                "v:0",
                "-show_entries",
                "packet=pts,dts,duration,flags:stream=width,height,time_base,avg_frame_rate:stream_side_data=rotation",
                "-of",
                "compact",
                "-i",
                str(caminho),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=TIMEOUT_FFPROBE_S,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"ffprobe exceeded the {TIMEOUT_FFPROBE_S:g}s timeout while probing video") from exc
    if proc.returncode != 0:
        detalhe = proc.stderr.decode("utf-8", errors="replace").replace(str(caminho), "video").strip()
        raise ValueError(f"Failed to probe video via ffprobe (rc={proc.returncode}): {detalhe}")

    quadros = 0
    inicio = math.inf
    fim = -math.inf
    fluxo = ""
    for linha in proc.stdout.decode("utf-8", errors="replace").splitlines():
        if linha.startswith("stream|"):
            fluxo = linha
        if not linha.startswith("packet|"):
            continue
        campos = dict(campo.split("=", 1) for campo in linha.split("|")[1:] if "=" in campo)
        if "D" in campos.get("flags", ""):
            continue
        quadros += 1
        pts = campos.get("pts", "N/A")
        if pts == "N/A":
            pts = campos.get("dts", "N/A")
        if pts == "N/A":
            continue
        duracao = campos.get("duration", "N/A")
        inicio = min(inicio, int(pts))
        fim = max(fim, int(pts) + (0 if duracao == "N/A" else int(duracao)))

    campos = dict(campo.split("=", 1) for campo in fluxo.split("|")[1:] if "=" in campo)
    largura = int(campos.get("width") or 0)
    altura = int(campos.get("height") or 0)
    if quadros == 0 or largura <= 0 or altura <= 0:
        raise ValueError("No video stream could be read from the provided payload")
    if largura * altura > MAX_PIXELS_DECODIFICACAO:
        raise ValueError(f"video frames of {largura}x{altura} exceed the maximum allowed pixel count")
    num, den = (int(parte) for parte in campos["time_base"].split("/"))
    segundos = fim * num / den - inicio * num / den if fim > inicio else 0.0
    if segundos > 0.0:
        fps = quadros / segundos
    else:
        num, den = (int(parte) for parte in campos.get("avg_frame_rate", "0/0").split("/"))
        fps = num / den if num > 0 and den > 0 else 24.0
    rotacao = re.search(r"rotation=(-?\d+)", fluxo)
    if rotacao is not None and abs(int(rotacao.group(1))) % 180 == 90:
        altura, largura = largura, altura
    return MedidasVideo(quadros=quadros, fps=fps, altura=altura, largura=largura)


def indices_quadros(medidas: MedidasVideo, opcoes: Mapping[str, Any], cfg: ConfigVisaoQwen) -> tuple[int, ...]:
    """Escolhe os quadros como `Qwen3VLVideoProcessor.sample_frames`.

    @param medidas Medidas do vídeo.
    @param opcoes Resultado de `normalizar_opcoes_midia`.
    @param cfg Configuração visual, com a amostragem padrão do modelo.
    @return Índices crescentes na ordem de exibição; todos os quadros quando `do_sample_frames` é falso.
    """
    total = medidas.quadros
    if opcoes.get("do_sample_frames") is False:
        return tuple(range(total))
    n = int(total / medidas.fps * float(opcoes.get("fps", cfg.fps_video)))
    n = min(max(n, cfg.min_frames_video), int(opcoes.get("max_frames", cfg.max_frames_video)), total)
    if n == 1:
        return (0,)
    passo = passo_amostragem(total, n)
    return tuple(round(k * passo) for k in range(n - 1)) + (total - 1,)


def passo_amostragem(total: int, amostrados: int) -> float:
    """Distância em quadros entre duas amostras igualmente espaçadas, com a mesma conta de `numpy.linspace`.

    @param total Quadros do vídeo.
    @param amostrados Quadros escolhidos (`>= 2`).
    @return Passo `(total - 1) / (amostrados - 1)`.
    """
    return (total - 1) / (amostrados - 1)


def texto_marca_tempo(instante: float) -> str:
    """Escreve a marca que o modelo lê antes de cada par de quadros.

    @param instante Tempo em segundos.
    @return Texto como `<2.5 seconds>`.
    """
    return f"<{instante:.1f} seconds>"


def tokens_marca_tempo(instante: float) -> int:
    """Conta os tokens de `texto_marca_tempo` sem tokenizador.

    @param instante Tempo em segundos.
    @return Um token por algarismo e pelo ponto, mais `<`, ` seconds` e `>`.
    """
    return len(f"{instante:.1f}") + 3


def planejar_video(medidas: MedidasVideo, opcoes: Mapping[str, Any], cfg: ConfigVisaoQwen) -> PlanoVideo:
    """Decide quadros, tamanho, instantes e tokens de um vídeo antes de decodificar.

    @param medidas Resultado de `medir_video`.
    @param opcoes Resultado de `normalizar_opcoes_midia`.
    @param cfg Configuração visual do modelo.
    @return Plano com os tokens que o vídeo inteiro ocupa, marcas de tempo e delimitadores incluídos.
    @throws ValueError Razão de aspecto extrema ou quadro maior que o maior segmento de atenção da torre.
    """
    indices = indices_quadros(medidas, opcoes, cfg)
    por_patch = cfg.temporal_patch_size
    minimo, maximo = limites_pixels("video", opcoes, cfg)
    altura, largura = redimensionar_video(
        len(indices),
        medidas.altura,
        medidas.largura,
        fator=cfg.fator_espacial,
        fator_temporal=por_patch,
        min_pixels=minimo,
        max_pixels=maximo,
    )
    if altura * largura > cfg.max_pixels_imagem:
        raise ValueError(
            f"each video frame would have {largura}x{altura} pixels, above the {cfg.max_pixels_imagem} the vision tower "
            "takes; lower max_pixels or min_pixels"
        )
    completos = indices + (indices[-1],) * (-len(indices) % por_patch)
    tempos = [indice / medidas.fps for indice in completos]
    instantes = tuple((tempos[i] + tempos[i + por_patch - 1]) / 2 for i in range(0, len(tempos), por_patch))
    por_quadro = (altura // cfg.fator_espacial) * (largura // cfg.fator_espacial) + 2
    tokens = sum(tokens_marca_tempo(instante) + por_quadro for instante in instantes)
    if cfg.delimitador_externo_video:
        tokens += 2
    return PlanoVideo(medidas, indices, instantes, altura, largura, tokens)


def gravar_video(dados: bytes, pasta: str | Path) -> Path:
    """Confere o cabeçalho do vídeo e o grava para `ffprobe` e `ffmpeg` lerem.

    @param dados Bytes do arquivo de vídeo.
    @param pasta Pasta temporária do chamador.
    @return Caminho do arquivo gravado.
    @throws ValueError Bytes vazios, lista de reprodução ou contêiner não permitido.
    """
    if not dados:
        raise ValueError("Empty video bytes")
    _recusar_playlist_ou_manifesto(dados)
    if not _cabecalho_video_seguro(dados):
        raise ValueError("Invalid video header or format not allowed")
    caminho = Path(pasta) / "entrada_video.bin"
    caminho.write_bytes(dados)
    return caminho


def medir_imagem(dados: bytes) -> tuple[int, int]:
    """Lê altura e largura de uma imagem pelo cabeçalho, já com a orientação EXIF aplicada.

    @param dados Bytes do arquivo de imagem.
    @return Tupla `(altura, largura)`.
    @throws ValueError Formato não permitido, arquivo ilegível ou pixels acima de `MAX_PIXELS_DECODIFICACAO`.
    """
    import io

    from PIL import Image

    if not dados:
        raise ValueError("Empty image bytes")
    _recusar_playlist_ou_manifesto(dados)
    if not _cabecalho_imagem_seguro(dados):
        raise ValueError("Invalid image header or format not allowed")
    try:
        with Image.open(io.BytesIO(dados), formats=FORMATOS_PIL_PERMITIDOS) as img:
            largura, altura = img.size
            orientacao = img.getexif().get(0x0112, 1)
    except Exception as exc:
        raise ValueError(f"Failed to read image header: {exc}") from exc
    if largura * altura > MAX_PIXELS_DECODIFICACAO:
        raise ValueError("image exceeds maximum allowed pixel count")
    return (largura, altura) if orientacao in (5, 6, 7, 8) else (altura, largura)


def _precisao_simples(valor: float) -> float:
    """Arredonda um número para 32 bits, a precisão em que os conversores de PDF guardam as medidas."""
    return struct.unpack("f", struct.pack("f", valor))[0]


def _caixa_pagina_pdf(caixa: Any) -> tuple[float, float, float, float] | None:
    """Lê uma caixa de página do `pypdf` com os cantos em ordem.

    @param caixa Retângulo de `mediabox` ou `cropbox`.
    @return Tupla `(esquerda, baixo, direita, cima)` em precisão simples, ou None quando a caixa não tem área.
    """
    x0, y0, x1, y1 = (_precisao_simples(float(valor)) for valor in caixa)
    esquerda, direita = sorted((x0, x1))
    baixo, cima = sorted((y0, y1))
    return (esquerda, baixo, direita, cima) if direita > esquerda and cima > baixo else None


def numeros_paginas_pdf(paginas: int | Sequence[int]) -> Sequence[int]:
    """Lista as páginas que a opção `paginas` escolhe.

    @param paginas Quantidade, desde a primeira, ou números das páginas.
    @return Números das páginas, a partir de 1.
    """
    return range(1, paginas + 1) if isinstance(paginas, int) else paginas


def posicao_pagina_pdf(item: Mapping[str, Any], opcoes: Mapping[str, Any]) -> int | None:
    """Acha a página que um item de `midias` mostra, quando ele mostra uma só das páginas escolhidas do PDF.

    @param item Item de `midias`. Num PDF que mistura texto e páginas digitalizadas, cada página digitalizada é um item, com o
           mesmo arquivo, a mesma opção `paginas` e o seu número em `pagina`.
    @param opcoes Resultado de `normalizar_opcoes_midia`.
    @return Posição dentro das páginas escolhidas, ou None quando o item mostra todas.
    @throws ValueError `pagina` fora das páginas escolhidas ou em mídia que não é PDF.
    @llmdoc Repetir a lista inteira em cada item deixa o motor converter o arquivo uma vez só e guardar no cache todas as
            páginas juntas, com a escolha na chave.
    """
    pagina = item.get("pagina")
    if pagina is None:
        return None
    escolhidas = numeros_paginas_pdf(opcoes.get("paginas", ()))
    if isinstance(pagina, bool) or not isinstance(pagina, int) or pagina not in escolhidas:
        raise ValueError(f"pagina must be one of the pages in the paginas option of a PDF, got {pagina!r}")
    return escolhidas.index(pagina)


def medir_paginas_pdf(
    dados: bytes, *, paginas: int | Sequence[int] | None = None, dpi: int = DPI_PDF
) -> list[tuple[int, int]]:
    """Calcula o tamanho em pixels de cada página que o motor vai rasterizar.

    @param dados Bytes do PDF.
    @param paginas Páginas medidas, como em `numeros_paginas_pdf`; None mede todas.
    @param dpi Resolução pedida ao rasterizador.
    @return Lista de `(altura, largura)`, uma por página.
    @throws ValueError PDF ilegível, sem páginas ou com menos páginas que o pedido.
    @llmdoc `rasterizar_paginas_pdf` usa `pdftoppm` quando ele existe (caixa de mídia, lado maior sempre em 2048) e `pypdfium2`
            quando não existe (caixa de corte, `dpi` com teto de 2048). A conta segue o mesmo que estiver instalado, com as
            medidas em precisão simples como as dele: em precisão dupla, uma página que cai em cima de um pixel inteiro
            sai com um pixel a mais ou a menos, e a contagem do servidor deixa de ser a do motor.
    """
    import io

    import pypdf

    try:
        leitor = pypdf.PdfReader(io.BytesIO(dados))
        total = len(leitor.pages)
        com_poppler = shutil.which("pdftoppm") is not None
        medidas: list[tuple[int, int]] = []
        numeros = numeros_paginas_pdf(total if paginas is None else paginas)
        for numero in numeros:
            if numero > total:
                break
            pagina = leitor.pages[numero - 1]
            caixa = _caixa_pagina_pdf(pagina.mediabox) or CAIXA_PADRAO_PDF
            if not com_poppler:
                corte = _caixa_pagina_pdf(pagina.cropbox) or caixa
                caixa = (max(caixa[0], corte[0]), max(caixa[1], corte[1]), min(caixa[2], corte[2]), min(caixa[3], corte[3]))
            largura, altura = _precisao_simples(caixa[2] - caixa[0]), _precisao_simples(caixa[3] - caixa[1])
            if int(pagina.rotation) % 180 == 90:
                largura, altura = altura, largura
            maior = max(largura, altura)
            escala = MAX_DIMENSAO_SAIDA_MIDIA / maior if com_poppler else min(dpi / 72.0, MAX_DIMENSAO_SAIDA_MIDIA / maior)
            medidas.append((math.ceil(altura * escala), math.ceil(largura * escala)))
    except Exception as exc:
        raise ValueError(f"Failed to read PDF pages: {exc}") from exc
    if not total:
        raise ValueError("PDF contains no pages")
    if len(medidas) < len(numeros):
        raise ValueError(f"the PDF has {total} pages, fewer than the {numeros[-1]} requested")
    return medidas


def contar_tokens_paginas_pdf(dados: bytes, opcoes: Mapping[str, Any], cfg: ConfigVisaoQwen) -> list[int]:
    """Conta os tokens de cada página de um PDF, com o par de delimitadores dela.

    @param dados Bytes do PDF.
    @param opcoes Resultado de `normalizar_opcoes_midia`; sem `paginas`, conta todas.
    @param cfg Configuração visual do modelo.
    @return Tokens de cada página, na ordem.
    @throws ValueError PDF ilegível ou página com razão de aspecto extrema.
    """
    minimo, maximo = limites_pixels("pdf", opcoes, cfg)
    fator = cfg.fator_espacial
    tokens = []
    for altura, largura in medir_paginas_pdf(dados, paginas=opcoes.get("paginas")):
        h_alvo, w_alvo = redimensionar_inteligente(altura, largura, fator=fator, min_pixels=minimo, max_pixels=maximo)
        tokens.append((h_alvo // fator) * (w_alvo // fator) + 2)
    return tokens


def contar_tokens_midia(
    tipo: str,
    dados: bytes,
    opcoes: Mapping[str, Any] | None,
    cfg: ConfigVisaoQwen,
) -> int:
    """Conta os tokens que uma mídia ocupa no contexto do modelo, com a mesma conta do motor.

    @param tipo `"imagem"`, `"pdf"` ou `"video"`.
    @param dados Bytes do arquivo.
    @param opcoes `midias[i].opcoes` do pedido.
    @param cfg Configuração visual (`ConfigVisaoQwen.de_pasta_modelo`).
    @return Tokens que substituem o marcador inteiro `<|vision_start|><|..._pad|><|vision_end|>`, delimitadores incluídos.
    @throws ValueError Mídia ilegível ou opção inválida.
    @throws RuntimeError Vídeo sem `ffprobe` e `ffmpeg` no servidor.
    @llmdoc Imagem e PDF só têm o cabeçalho lido; no vídeo, `ffprobe` percorre os pacotes sem decodificar.
    """
    limpas = normalizar_opcoes_midia(tipo, opcoes)
    if tipo == "video":
        with tempfile.TemporaryDirectory(prefix="qwen_vid_") as pasta:
            return planejar_video(medir_video(gravar_video(dados, pasta)), limpas, cfg).tokens
    if tipo == "pdf":
        return sum(contar_tokens_paginas_pdf(dados, limpas, cfg))
    if tipo != "imagem":
        raise ValueError(f"invalid tipo ({tipo!r}): expected 'imagem', 'video' or 'pdf'")
    altura, largura = medir_imagem(dados)
    minimo, maximo = limites_pixels(tipo, limpas, cfg)
    h_alvo, w_alvo = redimensionar_inteligente(
        altura, largura, fator=cfg.fator_espacial, min_pixels=minimo, max_pixels=maximo
    )
    return (h_alvo // cfg.fator_espacial) * (w_alvo // cfg.fator_espacial) + 2
