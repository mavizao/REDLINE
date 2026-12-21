"""Separação do raciocínio do modelo no texto gerado, comum aos motores e aos dois caminhos (com e sem ferramentas).

Responsabilidades:
- Separar em fluxo (`SeparadorRaciocinio`) o raciocínio do modelo, que vem antes de `</think>` quando o prompt termina
  com `<think>` aberto, da resposta que vem depois: o raciocínio sai em eventos `raciocinio`, sem a tag e sem os
  espaços em volta dela, e a resposta sai em eventos `texto`, sem os espaços com que o template a separa da tag.
- Envolver os eventos de qualquer motor (`separar_raciocinio`), trocando os eventos `texto` pelos eventos do
  separador; sem `<think>` aberto no prompt (raciocínio desligado), os eventos passam intactos.
- Medir o começo parcial de uma tag no fim do texto ainda não entregue (`sufixo_parcial`), para reter só o que pode
  virar tag no próximo pedaço.

O raciocínio nunca entra na concatenação dos deltas de `texto`: os tradutores o põem no bloco `thinking` (Anthropic) e
em `reasoning_content` (OpenAI). Geração cortada antes de `</think>` (por exemplo por `max_tokens`) termina só com
raciocínio e resposta vazia.

@package redline.server.backend
@llmdoc Ponto único da regra de `</think>` do servidor: usado pelo MotorReal e pelo MotorSimulado sobre o fluxo cru do
        motor, antes de qualquer outra interpretação do texto.
"""

from __future__ import annotations

from typing import Iterator

FIM_RACIOCINIO = "</think>"


def sufixo_parcial(texto: str, marca: str) -> int:
    """Tamanho do maior fim de `texto` que é começo de `marca` (sem a marca inteira).

    @param texto texto ainda não entregue.
    @param marca tag procurada.
    @return int de 0 a len(marca) - 1.
    @llmdoc Esse fim fica retido até o próximo pedaço dizer se a tag se completa.
    """
    for tamanho in range(min(len(marca) - 1, len(texto)), 0, -1):
        if texto.endswith(marca[:tamanho]):
            return tamanho
    return 0


class SeparadorRaciocinio:
    """Separação incremental do texto gerado em raciocínio e resposta.

    @llmdoc Começa dentro do raciocínio (o prompt abriu `<think>`). Até `</think>`, entrega eventos `raciocinio` com o
            que é seguro, retendo um começo parcial da tag e os espaços do fim; depois da tag, descarta os espaços
            iniciais da resposta e repassa o resto sem reter nada.
    """

    def __init__(self) -> None:
        """Prepara o separador dentro do raciocínio.

        @return None
        @llmdoc `_no_raciocinio` cai na primeira `</think>`; `_inicio_resposta` fica verdadeiro até sair o primeiro
                caractere não branco da resposta.
        """
        self._buffer = ""
        self._no_raciocinio = True
        self._inicio_resposta = False

    def alimentar(self, delta: str) -> list[dict]:
        """Acrescenta um pedaço de texto gerado.

        @param delta texto novo.
        @return list[dict] eventos `raciocinio` e `texto` liberados por este pedaço.
        @llmdoc Pode não liberar nada enquanto o fim do raciocínio puder ser começo de `</think>` ou espaço.
        """
        self._buffer += delta
        return self._processar(final=False)

    def concluir(self) -> list[dict]:
        """Fecha a separação no fim da geração.

        @return list[dict] eventos restantes; raciocínio sem `</think>` sai inteiro como raciocínio, sem os espaços
                do fim.
        @llmdoc Chamado no evento `fim` do motor.
        """
        return self._processar(final=True)

    def _processar(self, final: bool) -> list[dict]:
        """Avança sobre o texto retido.

        @param final verdadeiro no fim da geração (nada mais fica retido).
        @return list[dict] eventos liberados.
        @llmdoc Raciocínio vazio e resposta vazia não geram evento.
        """
        eventos: list[dict] = []
        if self._no_raciocinio:
            posicao = self._buffer.find(FIM_RACIOCINIO)
            if posicao >= 0:
                self._entregar(eventos, "raciocinio", self._buffer[:posicao].rstrip())
                self._buffer = self._buffer[posicao + len(FIM_RACIOCINIO):]
                self._no_raciocinio = False
                self._inicio_resposta = True
            elif final:
                self._entregar(eventos, "raciocinio", self._buffer.rstrip())
                self._buffer = ""
            else:
                seguro = self._buffer[:len(self._buffer) - sufixo_parcial(self._buffer, FIM_RACIOCINIO)].rstrip()
                self._entregar(eventos, "raciocinio", seguro)
                self._buffer = self._buffer[len(seguro):]
        if not self._no_raciocinio:
            if self._inicio_resposta:
                self._buffer = self._buffer.lstrip()
                self._inicio_resposta = not self._buffer
            self._entregar(eventos, "texto", self._buffer)
            self._buffer = ""
        return eventos

    @staticmethod
    def _entregar(eventos: list[dict], tipo: str, texto: str) -> None:
        """Acrescenta um evento de delta quando há texto.

        @param eventos lista de saída.
        @param tipo `raciocinio` ou `texto`.
        @param texto conteúdo do delta.
        @return None
        @llmdoc Ponto único de criação dos eventos do separador.
        """
        if texto:
            eventos.append({"tipo": tipo, "delta": texto})


def separar_raciocinio(eventos: Iterator[dict], raciocinio_aberto: bool) -> Iterator[dict]:
    """Envolve os eventos de um motor e separa o raciocínio da resposta.

    @param eventos gerador de eventos do contrato (texto cru do modelo nos eventos `texto`).
    @param raciocinio_aberto verdadeiro quando o prompt termina com `<think>` aberto.
    @return Iterator[dict] os mesmos eventos, com `texto` trocado pelos eventos `raciocinio` e `texto` do separador e o
            que ficou retido liberado antes do `fim`.
    @llmdoc Sem raciocínio aberto, repassa os eventos intactos. Fechar este gerador fecha o do motor (o motor real
            depende disso para concluir o protocolo com o residente).
    """
    if not raciocinio_aberto:
        yield from eventos
        return
    separador = SeparadorRaciocinio()
    try:
        for evento in eventos:
            tipo = evento.get("tipo")
            if tipo == "texto":
                yield from separador.alimentar(evento["delta"])
            elif tipo == "fim":
                yield from separador.concluir()
                yield evento
            else:
                yield evento
    finally:
        eventos.close()

ESFORCOS_RACIOCINIO = ('xhigh', 'medium', 'low')
