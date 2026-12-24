"""Embeddings do prompt com mídia, codificados sob demanda durante o prefill dos dois Qwen.

A torre visual roda um bloco por vez, só quando um pedaço do prefill vai ler as posições dele. Entre um bloco e outro o
escalonador deixa as outras vagas gerarem, como já faz entre os pedaços de texto.

@package redline.engine.midia_prefill
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from redline.engine.prefill import selecionar_midias_cauda_prefill
from redline.engine.vision_tower import ConfigVisaoQwen, MidiaProcessada, planejar_blocos_torre

# Blocos de vetores mantidos na placa por pedido, cerca de 100 MB cada. Até esse tamanho o pedido não copia nada para a RAM.
BLOCOS_NA_PLACA: int = 4


class _MidiasDeUmTipo:
    """Imagens ou vídeos da parte nova do prompt: os blocos da torre, onde cada linha entra e os vetores já prontos."""

    def __init__(self, midias: Sequence[MidiaProcessada], posicoes: np.ndarray, unidade_merge: int) -> None:
        """Planeja os blocos e calcula as linhas de cada um.

        @param midias Mídias na ordem do prompt.
        @param posicoes Posições absolutas dos tokens delas no prompt, em ordem.
        @param unidade_merge Patches por token.
        """
        self.midias = midias
        self.posicoes = posicoes
        self.blocos = planejar_blocos_torre(midias)
        linhas = [
            sum((t1 - t0) * midias[i].grid_thw[1] * midias[i].grid_thw[2] for i, t0, t1 in bloco) // unidade_merge
            for bloco in self.blocos
        ]
        self.inicios = np.concatenate(([0], np.cumsum(linhas, dtype=np.int64)))
        self.na_placa: dict[int, torch.Tensor] = {}
        self.na_ram: dict[int, torch.Tensor] = {}

    def linhas(self, ini: int, fim: int) -> tuple[int, int]:
        """Linhas de vetores que caem em `[ini, fim)` do prompt."""
        a, b = np.searchsorted(self.posicoes, (ini, fim))
        return int(a), int(b)

    def blocos_das_linhas(self, a: int, b: int) -> range:
        """Blocos que contêm as linhas `[a, b)`."""
        if a == b:
            return range(0)
        return range(int(np.searchsorted(self.inicios, a, "right")) - 1, int(np.searchsorted(self.inicios, b, "left")))


class EmbeddingsPrompt:
    """Embeddings BF16 da parte nova de um prompt com mídia, lidos por posição absoluta.

    @llmdoc Os blocos da torre vêm de `planejar_blocos_torre` e não dependem dos pedaços do prefill, então os vetores não mudam
            com o tamanho deles. Os blocos que o prefill já passou continuam necessários, porque o rascunho MTP relê o prompt
            inteiro depois do último pedaço: ficam na placa até `BLOCOS_NA_PLACA` e o excedente vai para a RAM.
    """

    def __init__(
        self,
        torre: Any,
        cfg: ConfigVisaoQwen,
        embed_w: torch.Tensor,
        prompt_ids: Sequence[int],
        inicio_pos: int,
        midias_imagens: Sequence[MidiaProcessada],
        midias_videos: Sequence[MidiaProcessada],
    ) -> None:
        """Associa as mídias às posições do prompt; não usa a placa.

        @param torre Torre visual do motor, com `codificar_bloco`.
        @param cfg Configuração visual.
        @param embed_w Tabela de embeddings `[V, H]` na placa.
        @param prompt_ids Prompt inteiro, já expandido.
        @param inicio_pos Tokens reaproveitados do cache; as posições anteriores não podem ser lidas.
        @param midias_imagens Imagens e páginas a partir de `inicio_pos`.
        @param midias_videos Vídeos a partir de `inicio_pos`.
        @throws ValueError Se a quantidade de marcadores do prompt não for a de vetores das mídias.
        """
        self._torre = torre
        self._embed_w = embed_w
        self._ids = np.asarray(prompt_ids[inicio_pos:], dtype=np.int64)
        self._inicio = int(inicio_pos)
        self._tipos: list[_MidiasDeUmTipo] = []
        for nome, midias, id_marcador in (
            ("Image", midias_imagens, cfg.image_token_id),
            ("Video", midias_videos, cfg.video_token_id),
        ):
            posicoes = np.flatnonzero(self._ids == int(id_marcador)) + self._inicio
            vetores = sum(int(m.num_tokens_llm) for m in midias)
            if len(posicoes) != vetores:
                raise ValueError(
                    f"{nome} embedding count ({vetores}) differs from the {len(posicoes)} slots of token {id_marcador} in the prompt"
                )
            if vetores:
                self._tipos.append(_MidiasDeUmTipo(midias, posicoes, cfg.unidade_merge))

    @classmethod
    def da_parte_nova(
        cls,
        torre: Any,
        cfg: ConfigVisaoQwen | None,
        embed_w: torch.Tensor,
        prompt_ids: Sequence[int],
        inicio_pos: int,
        midias_imagens: Sequence[MidiaProcessada],
        midias_videos: Sequence[MidiaProcessada],
    ) -> "EmbeddingsPrompt | None":
        """Cria os embeddings sob demanda quando há mídia fora do cache de prefixo.

        @param torre Torre visual, ou `None` quando o checkpoint não tem uma.
        @param cfg Configuração visual, ou `None`.
        @param embed_w Tabela de embeddings `[V, H]` na placa.
        @param prompt_ids Prompt inteiro, já expandido.
        @param inicio_pos Tokens reaproveitados do cache.
        @param midias_imagens Todas as imagens e páginas do pedido.
        @param midias_videos Todos os vídeos do pedido.
        @return Objeto pronto, ou `None` para o prefill seguir só com os ids.
        @throws ValueError Se `inicio_pos` cortar uma mídia ao meio ou as contagens divergirem.
        """
        if not (midias_imagens or midias_videos) or torre is None or cfg is None:
            return None
        imagens, videos = selecionar_midias_cauda_prefill(prompt_ids, inicio_pos, midias_imagens, midias_videos, cfg)
        if not (imagens or videos):
            return None
        return cls(torre, cfg, embed_w, prompt_ids, inicio_pos, imagens, videos)

    @torch.inference_mode()
    def codificar_um_bloco(self, ini: int, fim: int) -> bool:
        """Roda no máximo um bloco da torre entre os que faltam para ler `[ini, fim)`.

        @param ini Primeira posição do próximo pedaço do prefill.
        @param fim Fim exclusivo do pedaço.
        @return `True` se rodou um bloco: o chamador devolve a vez ao escalonador antes do pedaço. `False` se já dá para ler.
        """
        for tipo in self._tipos:
            for idx in tipo.blocos_das_linhas(*tipo.linhas(ini, fim)):
                if idx in tipo.na_placa or idx in tipo.na_ram:
                    continue
                self._guardar_passados(ini)
                tipo.na_placa[idx] = self._torre.codificar_bloco(tipo.midias, tipo.blocos[idx])
                return True
        return False

    def _guardar_passados(self, ini: int) -> None:
        """Abre lugar para o próximo bloco: o que passar de `BLOCOS_NA_PLACA` e já ficou todo antes de `ini` vai para a RAM.

        @param ini Primeira posição que o prefill ainda vai ler.
        @return None
        """
        for tipo in self._tipos:
            for idx in list(tipo.na_placa):
                if sum(len(x.na_placa) for x in self._tipos) < BLOCOS_NA_PLACA:
                    return
                if tipo.posicoes[tipo.inicios[idx + 1] - 1] < ini:
                    tipo.na_ram[idx] = tipo.na_placa.pop(idx).cpu()

    @torch.inference_mode()
    def trecho(self, ini: int, fim: int) -> torch.Tensor:
        """Embeddings de `[ini, fim)`, com os vetores das mídias nos lugares dos marcadores.

        @param ini Primeira posição absoluta, a partir de `inicio_pos`.
        @param fim Fim exclusivo.
        @return Tensor novo `[fim - ini, H]` no tipo e no dispositivo da tabela de embeddings.
        @throws IndexError Se o trecho sair da parte nova do prompt.
        @throws RuntimeError Se faltar rodar algum bloco do trecho.
        """
        if not self._inicio <= ini <= fim <= self._inicio + len(self._ids):
            raise IndexError(f"embeddings [{ini}, {fim}) are outside the new part of the prompt")
        disp = self._embed_w.device
        saida = self._embed_w[torch.from_numpy(self._ids[ini - self._inicio : fim - self._inicio]).to(disp)]
        for tipo in self._tipos:
            a, b = tipo.linhas(ini, fim)
            for idx in tipo.blocos_das_linhas(a, b):
                vetores = tipo.na_placa.get(idx, tipo.na_ram.get(idx))
                if vetores is None:
                    raise RuntimeError(f"vision block {idx} was not encoded before the prefill of [{ini}, {fim})")
                base = int(tipo.inicios[idx])
                de, ate = max(a, base), min(b, int(tipo.inicios[idx + 1]))
                alvo = torch.from_numpy(tipo.posicoes[de:ate] - ini).to(disp)
                saida.index_copy_(0, alvo, vetores[de - base : ate - base].to(device=disp, dtype=saida.dtype))
        return saida
