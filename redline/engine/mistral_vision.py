"""Torre visual do Mistral 5 Flash: preparação da imagem, codificador, junção de patches e projeção até o modelo de texto.

Responsabilidades:
- Preparar imagens e páginas de PDF como o `mistral-common` (fundo branco sob transparência, lado maior de até 1540 pixels,
  bicúbica do OpenCV, normalização) e cortar os patches de 14 por 14.
- Guardar os 276 tensores visuais do checkpoint (3,16 GiB, BF16) em RAM fixada e levar um bloco por vez à GPU.
- Executar os 30 blocos do codificador, a junção de 2 por 2 patches e a projeção até a largura 5632, tudo dentro de uma área
  de memória que o motor empresta: a torre não ocupa HBM entre um uso e outro.

@package redline.engine.mistral_vision
@llmdoc Arquitetura conferida nos tensores do checkpoint e no `pixtral.py` do fork oficial da Mistral para vLLM: RMSNorm
        antes da atenção e do MLP, MLP SiLU com porta, RoPE 2D em pares vizinhos (linha nas 32 primeiras frequências, coluna
        nas 32 últimas), atenção só dentro da mesma imagem e nenhuma normalização depois do último bloco.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch.nn.attention import SDPBackend, sdpa_kernel

from redline.engine.mistral_imagem import (
    ID_IMG_TEKKEN,
    LADO_MAXIMO_IMAGEM_M5,
    PIXELS_POR_TOKEN_M5,
    contar_tokens_paginas_mistral,
    grade_imagem_mistral,
)
from redline.engine.contas_midia import normalizar_opcoes_midia, posicao_pagina_pdf
from redline.engine.paginas_pdf import rasterizar_paginas_pdf
from redline.engine.vision_tower import decodificar_imagem_bytes

PREFIXOS_PESOS_VISUAIS_M5 = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")
MEDIA_RGB_M5 = (0.48145466, 0.4578275, 0.40821073)
DESVIO_RGB_M5 = (0.26862954, 0.26130258, 0.27577711)
EPS_NORMA_VISAO_M5 = 1e-5
CACHE_IMAGENS_BYTES_M5 = 512 * 1024 * 1024


@dataclass(frozen=True)
class ConfigVisaoMistral:
    """Medidas da torre visual, lidas de `vision_encoder` e `dim` em `params.json`."""

    largura: int
    intermediario: int
    camadas: int
    cabecas: int
    patch: int
    juncao: int
    lado_maximo: int
    rope_theta: float
    gelu: str
    largura_texto: int

    @classmethod
    def de_params(cls, params: dict[str, Any]) -> "ConfigVisaoMistral | None":
        """Lê a configuração visual do checkpoint.

        @param params Conteúdo de `params.json`.
        @return A configuração, ou None quando o checkpoint só tem texto.
        @throws ValueError Se o checkpoint pedir uma arquitetura visual diferente da implementada aqui.
        """
        v = params.get("vision_encoder")
        if not isinstance(v, dict):
            return None
        cfg = cls(
            largura=int(v["hidden_size"]),
            intermediario=int(v["intermediate_size"]),
            camadas=int(v["num_hidden_layers"]),
            cabecas=int(v["num_attention_heads"]),
            patch=int(v["patch_size"]),
            juncao=int(v["spatial_merge_size"]),
            lado_maximo=int(v["max_image_size"]),
            rope_theta=float(v["rope_theta"]),
            gelu="tanh" if v.get("projector_gelu_tanh_approximate") else "none",
            largura_texto=int(params["dim"]),
        )
        if (
            v.get("mm_projector_id") != "patch_merge"
            or not v.get("add_pre_mm_projector_layer_norm")
            or v.get("adapter_bias")
            or int(v["num_channels"]) != 3
            or cfg.patch * cfg.juncao != PIXELS_POR_TOKEN_M5
            or cfg.lado_maximo != LADO_MAXIMO_IMAGEM_M5
        ):
            raise ValueError(f"Unsupported vision_encoder configuration in params.json: {v}")
        return cfg

    @property
    def patches_por_lado(self) -> int:
        """Maior número de patches num lado da imagem (110)."""
        return self.lado_maximo // self.patch


@dataclass(frozen=True)
class ImagemMistral:
    """Imagem pronta para a torre: patches normalizados, grade de tokens e identidade do conteúdo.

    @llmdoc `patches` é `[4 * linhas * colunas, 588]` BF16 na CPU, em ordem de varredura. `digest` cobre a grade e os
            patches, isto é, exatamente o que a torre recebe.
    """

    linhas: int
    colunas: int
    patches: torch.Tensor
    digest: bytes

    @property
    def tokens(self) -> int:
        """Quantidade de tokens `[IMG]`, que é a de vetores que a torre devolve."""
        return self.linhas * self.colunas


def preparar_imagem_mistral(imagem_rgb: np.ndarray) -> ImagemMistral:
    """Redimensiona, normaliza e corta uma imagem em patches, como `ImageEncoder` do `mistral-common`.

    @param imagem_rgb Array RGB `uint8` `[H, W, 3]`.
    @return Imagem pronta para a torre.
    @llmdoc A referência usa `cv2.resize(INTER_CUBIC)` em FP32, sem filtro de redução. A bicúbica do PyTorch com
            `antialias=False` tem o mesmo núcleo (a = -0,75), os mesmos centros de pixel e a mesma borda repetida.
    """
    altura, largura = imagem_rgb.shape[:2]
    linhas, colunas = grade_imagem_mistral(largura, altura)
    lado_t = PIXELS_POR_TOKEN_M5
    x = torch.tensor(imagem_rgb).permute(2, 0, 1).unsqueeze(0).float()
    if (altura, largura) != (linhas * lado_t, colunas * lado_t):
        x = F.interpolate(x, size=(linhas * lado_t, colunas * lado_t), mode="bicubic", align_corners=False, antialias=False)
    media = torch.tensor(MEDIA_RGB_M5, dtype=torch.float32).view(3, 1, 1)
    desvio = torch.tensor(DESVIO_RGB_M5, dtype=torch.float32).view(3, 1, 1)
    x = (x[0] / 255.0 - media) / desvio
    p = lado_t // 2
    patches = x.view(3, 2 * linhas, p, 2 * colunas, p).permute(1, 3, 0, 2, 4).reshape(4 * linhas * colunas, 3 * p * p)
    patches = patches.to(torch.bfloat16).contiguous()
    h = hashlib.blake2b(f"{linhas}x{colunas}|".encode("ascii"), digest_size=16)
    h.update(patches.view(torch.uint8).numpy())
    return ImagemMistral(linhas=linhas, colunas=colunas, patches=patches, digest=h.digest())


class ImagensPromptMistral:
    """Liga os tokens `[IMG]` de um prompt aos vetores das suas imagens.

    @llmdoc Os vetores de todas as imagens do pedido formam uma tabela virtual, com uma linha por token `[IMG]` na ordem do
            prompt. `ids_cache` é o prompt com cada `[IMG]` trocado por um número tirado do conteúdo da imagem e da posição
            dentro dela: como chave do cache de prefixo, ele separa imagens diferentes com a mesma sequência de tokens em
            qualquer corte, inclusive no meio de uma imagem.
    """

    def __init__(self, ids_prompt: Sequence[int], imagens: Sequence[ImagemMistral]) -> None:
        """Localiza os tokens de imagem e monta a chave de cache.

        @param ids_prompt IDs do prompt final.
        @param imagens Imagens na ordem em que aparecem no prompt.
        @throws ValueError Se a quantidade de tokens `[IMG]` não for a das imagens.
        """
        ids = np.asarray(ids_prompt, dtype=np.int64)
        self.imagens = tuple(imagens)
        self.posicoes = np.flatnonzero(ids == ID_IMG_TEKKEN)
        self.inicios = np.cumsum([0, *(im.tokens for im in self.imagens)])
        if self.posicoes.size != int(self.inicios[-1]):
            raise ValueError(f"The prompt has {self.posicoes.size} image tokens for {int(self.inicios[-1])} image vectors")
        # Bit 62 ligado: nenhum destes números coincide com um token do vocabulário, e todos cabem em `int64`.
        marcas = np.concatenate(
            [np.frombuffer(hashlib.shake_128(im.digest).digest(8 * im.tokens), dtype="<u8") for im in self.imagens]
        )
        ids[self.posicoes] = ((marcas >> np.uint64(2)) | np.uint64(1 << 62)).astype(np.int64)
        self.ids_cache: list[int] = ids.tolist()
        self.linhas_lidas = 0
        # Vetores da imagem cortada entre dois chunks, `(linha inicial, linha final, vetores)`, enquanto outro prompt lê.
        self.imagem_cortada: tuple[int, int, torch.Tensor] | None = None

    def linhas(self, ini: int, fim: int) -> tuple[int, int]:
        """Diz quais linhas da tabela de vetores caem nas posições `[ini, fim)` do prompt.

        @param ini Primeira posição.
        @param fim Fim exclusivo.
        @return Faixa `[a, b)` de linhas; vazia quando não há imagem ali.
        """
        a, b = np.searchsorted(self.posicoes, (ini, fim))
        return int(a), int(b)

    def indices_imagens(self, a: int, b: int) -> tuple[int, int]:
        """Diz quais imagens cobrem uma faixa não vazia de linhas.

        @param a Primeira linha.
        @param b Fim exclusivo, maior que `a`.
        @return Faixa `[i, j)` de imagens inteiras.
        """
        i = int(np.searchsorted(self.inicios, a, side="right")) - 1
        return i, int(np.searchsorted(self.inicios, b, side="left"))


class PreparadorMidiasMistral:
    """Transforma o campo `midias` do pedido em imagens prontas, com um cache das últimas vistas.

    @llmdoc O cliente reenvia as imagens da conversa inteira a cada turno; o cache evita decodificá-las de novo. É usado
            pelas threads dos pedidos, fora da GPU.
    """

    def __init__(self, limite_tokens: int | None = None) -> None:
        """Cria o cache vazio.

        @param limite_tokens Contexto máximo da vaga; um PDF que não cabe nele é recusado antes de ser convertido.
        """
        self._limite_tokens = limite_tokens
        self._trava = threading.Lock()
        self._cache: OrderedDict[tuple[str, bytes, int | tuple[int, ...] | None], tuple[ImagemMistral, ...]] = OrderedDict()
        self._cache_bytes = 0

    def preparar(self, midias: Sequence[Any]) -> list[tuple[ImagemMistral, ...]]:
        """Decodifica cada mídia do pedido.

        @param midias Itens `{"tipo": "imagem"|"pdf", "dados_b64": str, "opcoes"?: dict, "pagina"?: int}` na ordem em que
               aparecem nas mensagens. Das opções, só `paginas` muda alguma coisa aqui.
        @return Uma tupla de imagens por mídia: uma imagem, ou uma por página de PDF. Um item com `pagina` traz só ela.
        @throws ValueError Se a mídia for vídeo ou áudio, ou se os dados forem inválidos.
        """
        saida = []
        inteiros: dict[tuple[int, Any], tuple[ImagemMistral, ...]] = {}
        livres = self._limite_tokens
        for i, item in enumerate(midias):
            if not isinstance(item, dict):
                raise ValueError(f"midias[{i}] must be a JSON object")
            tipo = str(item.get("tipo") or "").strip().lower()
            if tipo not in ("imagem", "pdf"):
                raise ValueError(f"Mistral5-Flash-422B accepts images and PDF files only, got media of type {tipo!r}")
            try:
                paginas = normalizar_opcoes_midia(tipo, item.get("opcoes")).get("paginas")
                posicao = posicao_pagina_pdf(item, {} if paginas is None else {"paginas": paginas})
            except ValueError as exc:
                raise ValueError(f"media #{i + 1}: {exc}") from exc
            chave = (id(item.get("dados_b64")), paginas)
            if posicao is not None and chave in inteiros:
                saida.append((inteiros[chave][posicao],))
                continue
            try:
                bruto = base64.b64decode("".join(str(item.get("dados_b64") or "").split()), validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError(f"media #{i + 1} is not valid base64: {exc}") from exc
            if not bruto:
                raise ValueError(f"media #{i + 1} is empty")
            try:
                imagens = self._preparar_uma(tipo, bruto, paginas, livres)
            except ValueError as exc:
                raise ValueError(f"media #{i + 1}: {exc}") from exc
            if livres is not None:
                livres -= sum(im.linhas * (im.colunas + 1) for im in imagens)
            if posicao is not None:
                inteiros[chave] = imagens
                imagens = (imagens[posicao],)
            saida.append(imagens)
        return saida

    def _preparar_uma(
        self, tipo: str, bruto: bytes, paginas: int | tuple[int, ...] | None, limite_tokens: int | None
    ) -> tuple[ImagemMistral, ...]:
        """Devolve as imagens de uma mídia, do cache ou preparadas agora.

        @param tipo `"imagem"` ou `"pdf"`.
        @param bruto Arquivo enviado pelo cliente.
        @param paginas Páginas do PDF que entram, como em `numeros_paginas_pdf`; None põe todas.
        @param limite_tokens Tokens livres no contexto; None não limita.
        @return Imagens prontas, uma por página no PDF.
        @throws ValueError Se o arquivo não puder ser lido, ou se as páginas do PDF não couberem em `limite_tokens`.
        @llmdoc O limite é conferido antes de converter, e cada página vira patches assim que sai do conversor.
        """
        chave = (tipo, hashlib.blake2b(bruto, digest_size=16).digest(), paginas)
        with self._trava:
            pronta = self._cache.get(chave)
            if pronta is not None:
                self._cache.move_to_end(chave)
                return pronta
        if tipo == "imagem":
            pronta = (preparar_imagem_mistral(decodificar_imagem_bytes(bruto, fundo_transparente=(255, 255, 255))),)
        else:
            tokens = contar_tokens_paginas_mistral(bruto, paginas)
            if limite_tokens is not None and sum(tokens) > limite_tokens:
                raise ValueError(
                    f"the PDF needs {sum(tokens)} tokens ({len(tokens)} pages) and only {max(0, limite_tokens)} fit in the "
                    "context; send fewer pages"
                )
            pronta = tuple(preparar_imagem_mistral(q) for q in rasterizar_paginas_pdf(bruto, paginas=paginas or len(tokens)))
        with self._trava:
            if chave not in self._cache:
                self._cache[chave] = pronta
                self._cache_bytes += sum(im.patches.nbytes for im in pronta)
            while self._cache_bytes > CACHE_IMAGENS_BYTES_M5 and len(self._cache) > 1:
                _, velha = self._cache.popitem(last=False)
                self._cache_bytes -= sum(im.patches.nbytes for im in velha)
        return pronta


class TorreVisualMistral:
    """Codificador visual do Mistral 5 Flash com os pesos em RAM fixada.

    @llmdoc Uma passada codifica várias imagens: cada bloco de pesos (104 MiB) sobe uma vez e serve a todas. Nada de HBM fica
            preso: pesos do bloco, estados e saídas moram na área que o motor empresta. Fora dela, o PyTorch só aloca a saída
            da atenção de uma imagem e tabelas pequenas.
    """

    def __init__(self, cfg: ConfigVisaoMistral, pasta_modelo: str | Path, device: torch.device) -> None:
        """Carrega os pesos visuais do checkpoint para a RAM.

        @param cfg Configuração visual.
        @param pasta_modelo Pasta com `consolidated.safetensors.index.json` e os shards.
        @param device Placa onde a torre executa (ou CPU, na conferência contra a referência).
        @throws RuntimeError Se faltar, sobrar ou divergir algum tensor visual no checkpoint.
        """
        self.cfg = cfg
        self.device = torch.device(device)
        d, m, t = cfg.largura, cfg.intermediario, cfg.largura_texto
        # A ordem importa: tensores vizinhos com a mesma entrada viram uma multiplicação só.
        entrada = {
            "vision_encoder.patch_conv.weight": (d, 3, cfg.patch, cfg.patch),
            "vision_encoder.ln_pre.weight": (d,),
        }
        blocos = [
            {
                f"vision_encoder.transformer.layers.{i}.{nome}.weight": forma
                for nome, forma in (
                    ("attention.wq", (d, d)), ("attention.wk", (d, d)), ("attention.wv", (d, d)), ("attention.wo", (d, d)),
                    ("feed_forward.w1", (m, d)), ("feed_forward.w3", (m, d)), ("feed_forward.w2", (d, m)),
                    ("attention_norm", (d,)), ("ffn_norm", (d,)),
                )
            }
            for i in range(cfg.camadas)
        ]
        saida = {
            "pre_mm_projector_norm.weight": (d,),
            "patch_merger.merging_layer.weight": (d, d * cfg.juncao**2),
            "vision_language_adapter.w_in.weight": (t, d),
            "vision_language_adapter.w_out.weight": (t, t),
        }
        grupos = [entrada, *blocos, saida]
        tamanhos = [sum(math.prod(f) for f in g.values()) for g in grupos]
        self._pesos_host = torch.empty((sum(tamanhos),), dtype=torch.bfloat16, pin_memory=self.device.type == "cuda")
        self._faixas: list[tuple[int, int]] = []
        destinos: dict[str, torch.Tensor] = {}
        ini = 0
        for grupo, n in zip(grupos, tamanhos):
            self._faixas.append((ini, ini + n))
            pos = ini
            for nome, forma in grupo.items():
                k = math.prod(forma)
                destinos[nome] = self._pesos_host[pos : pos + k].view(forma)
                pos += k
            ini += n
        self._maior_grupo = max(tamanhos)

        pasta = Path(pasta_modelo)
        mapa = json.loads((pasta / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        presentes = {k for k in mapa if k.startswith(PREFIXOS_PESOS_VISUAIS_M5)}
        if presentes != destinos.keys():
            raise RuntimeError(f"Vision tensors do not match the expected layout: {sorted(presentes ^ destinos.keys())[:8]}")
        for shard in sorted({mapa[k] for k in destinos}):
            with safe_open(str(pasta / shard), framework="pt", device="cpu") as f:
                for nome in destinos:
                    if mapa[nome] != shard:
                        continue
                    peso = f.get_tensor(nome)
                    if peso.dtype != torch.bfloat16 or peso.shape != destinos[nome].shape:
                        raise RuntimeError(f"Vision tensor {nome} has dtype {peso.dtype} and shape {tuple(peso.shape)}")
                    destinos[nome].copy_(peso)

        # Frequências do RoPE 2D: as de índice par giram com a linha e as de índice ímpar com a coluna.
        dim = d // cfg.cabecas
        freqs = 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2).float() / dim))
        posicoes = torch.arange(cfg.patches_por_lado)
        self._angulos_linha = torch.outer(posicoes, freqs[0::2]).float().to(self.device)
        self._angulos_coluna = torch.outer(posicoes, freqs[1::2]).float().to(self.device)

    @property
    def bytes_pesos(self) -> int:
        """Bytes dos pesos visuais guardados em RAM."""
        return self._pesos_host.nbytes

    def bytes_area(self, tokens: int) -> int:
        """Calcula a área de trabalho para codificar `tokens` vetores de imagem numa passada.

        @param tokens Soma dos tokens `[IMG]` das imagens da passada.
        @return Bytes necessários na placa.
        """
        d, m = self.cfg.largura, self.cfg.intermediario
        n = tokens * self.cfg.juncao**2
        return 2 * self._maior_grupo + 4096 + 2 * n * (3 * d + 2 * m)

    def _subir_pesos(self, grupo: int, destino: torch.Tensor) -> torch.Tensor:
        """Copia um grupo de pesos da RAM para a placa.

        @param grupo 0 para a entrada, 1 a `camadas` para os blocos e `camadas + 1` para a saída.
        @param destino Espaço BF16 na placa, reusado por todos os grupos.
        @return Fatia de `destino` com os pesos do grupo.
        """
        ini, fim = self._faixas[grupo]
        return destino[: fim - ini].copy_(self._pesos_host[ini:fim], non_blocking=True)

    @staticmethod
    def _normalizar(x: torch.Tensor, peso: torch.Tensor, saida: torch.Tensor, temp: torch.Tensor) -> None:
        """RMSNorm calculada em FP32: `saida = peso * x / sqrt(media(x²) + eps)`.

        @param x Entrada BF16 `[N, D]`.
        @param peso Escala BF16 `[D]`.
        @param saida Saída BF16 `[N, D]`; pode ser o próprio `x`.
        @param temp Espaço FP32 com ao menos `N * D` elementos.
        @return None
        """
        f = temp[: x.numel()].view_as(x).copy_(x)
        media = torch.linalg.vector_norm(f, dim=-1, keepdim=True).square_().div_(x.shape[-1])
        f.mul_(media.add_(EPS_NORMA_VISAO_M5).rsqrt_()).mul_(peso.float())
        saida.copy_(f)

    def _girar(self, x: torch.Tensor, cos: torch.Tensor, sen: torch.Tensor, temp: torch.Tensor) -> None:
        """Aplica o RoPE 2D no próprio tensor, com a conta em FP32.

        @param x Consulta ou chave BF16 `[N, cabeças, 128]`.
        @param cos Cossenos FP32 `[N, 1, 64]`.
        @param sen Senos FP32 `[N, 1, 64]`.
        @param temp Espaço FP32 com ao menos `1,5 * x.numel()` elementos.
        @return None
        """
        re, im = x[..., 0::2], x[..., 1::2]
        n = re.numel()
        a, b, c = (temp[i * n : (i + 1) * n].view(re.shape) for i in range(3))
        a.copy_(re)
        b.copy_(im)
        re.copy_(torch.mul(a, cos, out=c).addcmul_(b, sen, value=-1.0))
        im.copy_(b.mul_(cos).addcmul_(a, sen))

    @torch.no_grad()
    def codificar(self, imagens: Sequence[ImagemMistral], area: torch.Tensor) -> torch.Tensor:
        """Codifica imagens até a largura do modelo de texto.

        @param imagens Imagens prontas; a atenção nunca cruza de uma para outra.
        @param area Memória `uint8` contígua na placa, com ao menos `bytes_area(tokens)` bytes.
        @return Vetores BF16 `[tokens, 5632]`, na ordem das imagens. É uma fatia de `area`: vale até ela ser reusada.
        @throws ValueError Se a área for pequena demais.
        """
        cfg = self.cfg
        d, m, cab = cfg.largura, cfg.intermediario, cfg.cabecas
        tokens = sum(im.tokens for im in imagens)
        n = tokens * cfg.juncao**2
        precisa = self.bytes_area(tokens)
        if area.numel() < precisa:
            raise ValueError(f"Vision work area has {area.numel()} bytes, needs {precisa}")
        inicio_estados = (2 * self._maior_grupo + 4095) // 4096 * 4096
        espaco_pesos = area[: 2 * self._maior_grupo].view(torch.bfloat16)
        estados = area[inicio_estados : inicio_estados + 2 * n * (3 * d + 2 * m)].view(torch.bfloat16)
        x = estados[: n * d].view(n, d)
        y = estados[n * d : 2 * n * d].view(n, d)
        livre = estados[2 * n * d :]
        # `livre` tem 14336 elementos BF16 por patch: QKV + saída + RoPE na atenção, ou os dois ramos do MLP + saída.
        temp = livre.view(torch.float32)

        fatias: list[tuple[int, int]] = []
        cossenos: list[tuple[torch.Tensor, torch.Tensor]] = []
        ini = 0
        for im in imagens:
            h, w = im.linhas * cfg.juncao, im.colunas * cfg.juncao
            fatias.append((ini, ini + h * w))
            angulos = torch.cat(
                [
                    self._angulos_linha[:h, None, :].expand(h, w, -1),
                    self._angulos_coluna[None, :w, :].expand(h, w, -1),
                ],
                dim=-1,
            ).reshape(h * w, 1, -1)
            cossenos.append((angulos.cos(), angulos.sin()))
            ini += h * w

        pesos = self._subir_pesos(0, espaco_pesos)
        canais = 3 * cfg.patch**2
        px = livre[: n * canais].view(n, canais)
        for im, (a, b) in zip(imagens, fatias):
            px[a:b].copy_(im.patches)
        torch.mm(px, pesos[: d * canais].view(d, canais).t(), out=y)
        self._normalizar(y, pesos[d * canais :], x, temp)

        qkv = livre[: 3 * n * d].view(n, 3 * d)
        saida_atencao = livre[3 * n * d : 4 * n * d].view(n, d)
        ramos = livre[: 2 * n * m].view(n, 2 * m)
        saida_mlp = livre[2 * n * m : 2 * n * m + n * d].view(n, d)
        temp_rope = livre[4 * n * d :].view(torch.float32)
        # Sem o caminho `MATH`: ele guardaria a matriz de atenção inteira, 4,4 GiB na maior imagem.
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            for camada in range(cfg.camadas):
                pesos = self._subir_pesos(1 + camada, espaco_pesos)
                w_qkv, w_o, w_13, w_2, norma_atencao, norma_mlp = pesos.split([3 * d * d, d * d, 2 * m * d, d * m, d, d])

                self._normalizar(x, norma_atencao, y, temp)
                torch.mm(y, w_qkv.view(3 * d, d).t(), out=qkv)
                for (a, b), (cos, sen) in zip(fatias, cossenos):
                    q, k, v = (qkv[a:b, i * d : (i + 1) * d].view(b - a, cab, d // cab) for i in range(3))
                    self._girar(q, cos, sen, temp_rope)
                    self._girar(k, cos, sen, temp_rope)
                    atencao = F.scaled_dot_product_attention(*(t.transpose(0, 1).unsqueeze(0) for t in (q, k, v)))
                    y[a:b].view(b - a, cab, d // cab).copy_(atencao[0].transpose(0, 1))
                x.add_(torch.mm(y, w_o.view(d, d).t(), out=saida_atencao))

                self._normalizar(x, norma_mlp, y, temp)
                torch.mm(y, w_13.view(2 * m, d).t(), out=ramos)
                porta = F.silu(ramos[:, :m], inplace=True).mul_(ramos[:, m:])
                x.add_(torch.mm(porta, w_2.view(d, m).t(), out=saida_mlp))

        return self._projetar(imagens, fatias, x, y, livre, temp, espaco_pesos)

    def _projetar(
        self,
        imagens: Sequence[ImagemMistral],
        fatias: list[tuple[int, int]],
        x: torch.Tensor,
        y: torch.Tensor,
        livre: torch.Tensor,
        temp: torch.Tensor,
        espaco_pesos: torch.Tensor,
    ) -> torch.Tensor:
        """Junta os patches de 2 em 2 e projeta até a largura do modelo de texto.

        @param imagens Imagens da passada.
        @param fatias Faixa de patches de cada imagem.
        @param x Estados `[N, D]` do último bloco; a saída é escrita por cima.
        @param y Espaço BF16 `[N, D]`.
        @param livre Espaço BF16 restante da área.
        @param temp O mesmo espaço de `livre`, visto como FP32.
        @param espaco_pesos Espaço dos pesos.
        @return Vetores BF16 `[tokens, 5632]`.
        @llmdoc Ordem de `F.unfold` da referência: em cada canal, os patches (0,0), (0,1), (1,0) e (1,1) do quadrado.
        """
        d, t, j = self.cfg.largura, self.cfg.largura_texto, self.cfg.juncao
        tokens = x.shape[0] // j**2
        norma, w_juncao, w_in, w_out = self._subir_pesos(self.cfg.camadas + 1, espaco_pesos).split(
            [d, d * d * j**2, t * d, t * t]
        )
        self._normalizar(x, norma, y, temp)
        blocos = livre[: x.numel()].view(tokens, d * j**2)
        juntos = livre[x.numel() : x.numel() + tokens * d].view(tokens, d)
        meio = livre[x.numel() + tokens * d : x.numel() + tokens * (d + t)].view(tokens, t)
        for im, (a, b) in zip(imagens, fatias):
            grade = y[a:b].view(im.linhas, j, im.colunas, j, d).permute(0, 2, 4, 1, 3)
            blocos[a // j**2 : b // j**2].view(im.linhas, im.colunas, d, j, j).copy_(grade)
        torch.mm(blocos, w_juncao.view(d, d * j**2).t(), out=juntos)
        torch.mm(juntos, w_in.view(t, d).t(), out=meio)
        for a, b in fatias:
            parte = meio[a // j**2 : b // j**2]
            parte.copy_(F.gelu(parte, approximate=self.cfg.gelu))
        saida = x.view(-1)[: tokens * t].view(tokens, t)
        return torch.mm(meio, w_out.view(t, t).t(), out=saida)
