"""Manutenção da conexão SSE viva enquanto a geração não produz bloco nenhum.

Responsabilidades:
- Intercalar, num fluxo SSE de geração, o comentário SSE padrão (linha que começa com `:`) a cada
  INTERVALO_MANTER_VIVO_S de silêncio: a espera na fila do núcleo, o preparo da troca e o prefill, que no perfil de
  1.048.576 tokens do Qwen4 passa de 27 minutos (TTFT medido de 1.638 s a 1.040.999 tokens). Parsers SSE descartam o
  comentário (especificação do EventSource; os SDKs da OpenAI e da Anthropic e o `/chat` também), então nada muda no
  conteúdo do fluxo; ele só impede que um cliente, proxy ou SDK com prazo de leitura por silêncio derrube a conexão.
- Preservar o fechamento do fluxo pelo núcleo: quando o cliente desconecta, o fluxo da rota é fechado na thread que o
  iterava, como sem esta camada, e o fechamento só retorna depois disso; a exceção desse fechamento vai ao stderr
  com o traceback.

@package redline.server.core
@llmdoc Usado pelos tradutores OpenAI (`/v1/chat/completions` e `/v1/completions`) e Anthropic (`/v1/messages`) sobre
        o gerador de blocos SSE deles. O intervalo é fixo e não depende do perfil: o comentário só sai quando o fluxo
        fica calado, o que na prática é a espera antes do primeiro token.
"""

from __future__ import annotations

import queue
import sys
import threading
import traceback
from typing import Iterator

INTERVALO_MANTER_VIVO_S = 15.0
"""Silêncio máximo do fluxo SSE antes de um comentário: abaixo dos prazos de inatividade comuns (30 a 60 s em proxies
e balanceadores), sem ser frequente a ponto de pesar."""

COMENTARIO_MANTER_VIVO = ": keep-alive\n\n"
"""Comentário SSE padrão, em bloco próprio terminado em linha vazia; em inglês por ser superfície pública."""


class _FimDoFluxo:
    """Marca o fim do fluxo da rota na fila entre as threads.

    @llmdoc Carrega a exceção do fluxo, se houve, para ser relançada na thread do núcleo.
    """

    def __init__(self, erro: BaseException | None) -> None:
        """Guarda a exceção do fluxo.

        @param erro exceção levantada pelo fluxo da rota, ou None no fim normal.
        @return None
        @llmdoc Sem valor padrão: o fim sempre diz se houve erro.
        """
        self.erro = erro


def intercalar_manter_vivo(blocos: Iterator[str], intervalo_s: float | None = None) -> Iterator[str]:
    """Repassa os blocos SSE da rota e intercala COMENTARIO_MANTER_VIVO a cada `intervalo_s` de silêncio.

    @param blocos gerador de blocos SSE da rota (o fluxo do tradutor), ainda não iniciado.
    @param intervalo_s segundos de silêncio antes de cada comentário (maior que zero); None usa
           INTERVALO_MANTER_VIVO_S, lido na chamada (os tradutores não passam o valor).
    @return Iterator[str] os blocos da rota, na ordem, com o comentário nos silêncios.
    @throws ValueError `intervalo_s` não positivo (no primeiro `next()`); a exceção do fluxo da rota, relançada como
            saiu dele.
    @llmdoc Uma thread (`manter-vivo-sse`) itera o fluxo da rota e põe cada bloco numa fila; esta função espera a fila
            com prazo e, vencido o prazo, devolve o comentário. A thread só nasce no primeiro `next()`: o fluxo fechado
            antes de começar não cria thread nem chama o motor. O fluxo da rota é sempre iterado e fechado na mesma
            thread, inclusive quando o núcleo fecha este gerador (cliente desconectado): o fechamento pede a parada,
            espera a thread e ela, ao receber o bloco seguinte, fecha o fluxo da rota, que fecha a geração no motor e
            libera a fila do núcleo. Antes desta camada o núcleo também só via a desconexão ao escrever, depois do
            primeiro token; com ela vê no próximo comentário, mas a geração no motor fecha no mesmo ponto de antes
            (o protocolo do motor termina o prompt de qualquer jeito). A exceção que a thread levanta depois de o
            núcleo fechar este gerador não tem a quem subir e vai ao stderr com o traceback
            (`_registrar_excecao_perdida`), como o `handle_error` do servidor fazia antes desta camada.
    """
    intervalo = INTERVALO_MANTER_VIVO_S if intervalo_s is None else intervalo_s
    if intervalo <= 0:
        raise ValueError("intervalo_s must be positive: %r" % (intervalo,))
    entregas: queue.Queue = queue.Queue()
    parar = threading.Event()

    def bombear() -> None:
        """Itera o fluxo da rota na thread própria e entrega cada bloco, e o fim, na fila.

        @return None
        @llmdoc Para de entregar quando o consumidor pediu a parada, fecha o fluxo da rota nesta mesma thread e
                termina sempre com um `_FimDoFluxo`, com a exceção do fluxo ou do fechamento, se houve.
        """
        erro = None
        try:
            for bloco in blocos:
                if parar.is_set():
                    break
                entregas.put(bloco)
        except BaseException as excecao:  # relançada na thread do núcleo pelo consumidor
            erro = excecao
        finally:
            try:
                fechar = getattr(blocos, "close", None)
                if fechar is not None:
                    fechar()
            except BaseException as excecao:  # relançada na thread do núcleo pelo consumidor
                if erro is None:
                    erro = excecao
                else:
                    _registrar_excecao_perdida(excecao, "while closing the route stream after another failure")
            entregas.put(_FimDoFluxo(erro))

    fio = threading.Thread(target=bombear, name="manter-vivo-sse", daemon=True)
    fio.start()
    fim_lido = False
    try:
        while True:
            try:
                item = entregas.get(timeout=intervalo)
            except queue.Empty:
                yield COMENTARIO_MANTER_VIVO
                continue
            if isinstance(item, _FimDoFluxo):
                fim_lido = True
                if item.erro is not None:
                    raise item.erro
                return
            yield item
    finally:
        parar.set()
        fio.join()
        if not fim_lido:
            # Fechado pelo núcleo (cliente desconectado): a falha da thread não tem mais a quem subir.
            while not entregas.empty():
                item = entregas.get_nowait()
                if isinstance(item, _FimDoFluxo) and item.erro is not None:
                    _registrar_excecao_perdida(item.erro, "while stopping the route stream after the client disconnected")


def _registrar_excecao_perdida(erro: BaseException, quando: str) -> None:
    """Escreve no stderr, com o traceback, a exceção do fluxo da rota que não tem mais a quem subir.

    @param erro exceção levantada ao iterar ou ao fechar o fluxo da rota.
    @param quando trecho em português que diz em que momento ela saiu.
    @return None
    @llmdoc Faz o que o `handle_error` do servidor fazia antes desta camada, quando o `close()` do fluxo rodava no
            `finally` do núcleo e a exceção subia pelo manipulador: nenhuma falha do fechamento (por exemplo do
            Registro ou da fila do núcleo) some sem registro.
    """
    print("manter_vivo: exception %s:" % quando, file=sys.stderr)
    traceback.print_exception(type(erro), erro, erro.__traceback__, file=sys.stderr)
