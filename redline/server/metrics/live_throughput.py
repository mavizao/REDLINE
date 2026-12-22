"""Amostra por segundo da vazão de prefill e de decode de cada pedido em curso, para o gráfico ao vivo do painel.

Responsabilidades:
- Ler o `estado()` do motor (o mesmo que o SSE do painel publica) uma vez por intervalo, numa thread própria, e
  tirar dele, por pedido, os dois contadores que o motor já mantém: tokens de prompt calculados no prefill
  (`consumidos − base`, sem o prefixo reaproveitado) e tokens gerados no decode (`tokens_saida`).
- Com uma vaga, o pedido vem de `requisicao_atual`; no lote, de `sequencias` (um por vaga).
- Converter a variação dos contadores em tok/s por segundo. O prefill avança em blocos (2048 ou o pedaço M8B), que
  podem levar mais de um segundo: o segundo sem bloco concluído fica pendente e, quando o bloco conclui, recebe a
  mesma taxa do bloco (tokens do bloco ÷ tempo desde a mudança anterior). Nada é estimado: cada ponto é uma
  diferença de contagem medida dividida pelo tempo de parede medido.
- Somar as vagas no total por segundo e guardar os pedidos concluídos mais recentes, para o painel mostrar a curva
  do último pedido com o motor ocioso.
- Aceitar o fechamento medido pelo motor (`registrar_conclusao`, ligado ao evento `fim` pela `FilaMultiplexada`) para
  registrar a vazão real de prefill/decode de pedidos rápidos (abaixo do intervalo de sondagem) sem jamais inventar
  números.

@package redline.server.metrics.live_throughput
@llmdoc Publicado no SSE de `/api/metricas` como `vazao_ao_vivo` (formato em `AmostradorVazao.retrato`). Ponto
        ausente é None (fase errada, contador ausente ou primeira mudança sem referência), nunca zero inventado.
"""

from __future__ import annotations

import math
import sys
import threading
import time
import traceback
from collections import deque
from typing import Callable

FASES_PREFILL_LOTE = ("entrando", "lendo")
FASES_DECODE_LOTE = ("gerando", "concluindo")
JANELA_ENCERRADO_RECENTE_S = 5.0


def extrair_sequencias(estado: dict) -> list[dict]:
    """Lista os pedidos em curso no `estado()` com os contadores de prefill e decode.

    @param estado dicionário `estado()` do motor (já passado pela fila do núcleo ou não).
    @return list[dict] com `chave`, `id`, `vaga`, `fase` (`prefill`, `decode` ou None), `prefill` (tokens calculados
            no prefill, ou None sem `consumed`/`base`) e `decode` (tokens gerados, ou None sem `output_tokens`).
    @llmdoc No lote (`sequences`) a fase vem do `state` da sequência; com uma vaga, do `state` global (`lendo` =
            prefill, `gerando` = decode; `fila`, o preparo da troca, não é fase de nenhum dos dois). Com uma vaga, em
            `lendo` ou `fila` sem `output_tokens` em `current_request`, o decode conta 0 (nenhum token gerado ainda).
    """
    saida = []
    sequencias = estado.get("sequences")
    if isinstance(sequencias, list):
        for s in sequencias:
            estado_s = s.get("state")
            fase = ("prefill" if estado_s in FASES_PREFILL_LOTE else
                    "decode" if estado_s in FASES_DECODE_LOTE else None)
            decode = _inteiro(s.get("output_tokens"))
            if decode is None and estado_s in FASES_PREFILL_LOTE:
                decode = 0
            saida.append({"chave": "%s|%s" % (s.get("slot"), s.get("id")), "id": s.get("id"), "vaga": s.get("slot"),
                          "fase": fase, "prefill": _calculados(s), "decode": decode})
        return saida
    req = estado.get("current_request")
    if not isinstance(req, dict) or req.get("id") is None:
        return saida
    nome = estado.get("state")
    fase = "prefill" if nome == "lendo" else "decode" if nome == "gerando" else None
    decode = _inteiro(req.get("output_tokens"))
    if decode is None and nome in ("lendo", "fila"):
        # Antes do decode o motor de uma vaga ainda não publica `tokens_saida`, mas nenhum token foi gerado: o zero é
        # medido, e dá ao primeiro segundo do decode a referência certa.
        decode = 0
    saida.append({"chave": "0|%s" % req["id"], "id": req["id"], "vaga": 0, "fase": fase,
                  "prefill": _calculados(req), "decode": decode})
    return saida


def _inteiro(valor) -> int | None:
    """Converte um contador em int.

    @param valor valor cru do estado.
    @return int, ou None para ausente ou não numérico (bool não conta).
    @llmdoc Contador ausente não vira zero.
    """
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        return None
    return int(valor)


def _taxa_positiva(valor) -> float | None:
    """Converte uma taxa medida em tok/s para float finito e positivo.

    @param valor taxa crua reportada pelo motor no evento `fim`.
    @return float > 0.0, ou None para ausente, não numérico, bool, NaN/Inf ou <= 0.
    @llmdoc Garante que taxas ausentes ou zeradas nunca entrem como pontos no gráfico ao vivo.
    """
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        return None
    numero = float(valor)
    if not math.isfinite(numero) or numero <= 0.0:
        return None
    return numero


def _calculados(dados: dict) -> int | None:
    """Tokens de prompt calculados no prefill: `consumed − base`.

    @param dados `current_request` ou uma sequência do lote.
    @return int, ou None sem os dois campos.
    @llmdoc A base é o prefixo reaproveitado do cache (KV); ele não passa pelo prefill e não entra na vazão.
    """
    consumidos, base = _inteiro(dados.get("consumed")), _inteiro(dados.get("base"))
    if consumidos is None or base is None:
        return None
    return consumidos - base


class _Contador:
    """Estado de um contador (prefill ou decode) de um pedido entre as amostras.

    @llmdoc `mudou_em` é o instante monotônico da última mudança, ou do último segundo fora da fase (a referência
            desliza enquanto o contador não está em uso, e salta para a primeira leitura dentro da fase). `confiavel`
            falso descarta a primeira mudança depois de ver o contador já andando (pedido visto pela primeira vez no
            meio de um bloco). `ativo_antes` guarda se a leitura anterior estava na fase. Resíduo conhecido: um bloco
            de prefill que já corria antes da primeira leitura dentro da fase tem o seu tempo contado só desde essa
            leitura (no máximo um intervalo a menos).
    """

    def __init__(self) -> None:
        """Começa sem referência.

        @return None
        @llmdoc A primeira leitura só fixa a referência.
        """
        self.valor: int | None = None
        self.mudou_em = 0.0
        self.confiavel = False
        self.ativo_antes = False
        self.pendentes: list[int] = []

    def atualizar(self, valor: int | None, ativo: bool, tick: int, monotonico: float) -> list[tuple[int, float]]:
        """Recebe a leitura de um segundo e devolve as taxas dos segundos resolvidos.

        @param valor contador lido neste segundo, ou None.
        @param ativo o pedido está na fase deste contador.
        @param tick número sequencial deste segundo.
        @param monotonico instante monotônico da leitura.
        @return list[tuple[int, float]] pares (tick, tok/s) para os segundos pendentes e o atual, quando o contador
                mudou; vazio se nada se resolveu.
        @llmdoc Contador que volta para trás (outro pedido com a mesma chave) recomeça sem referência confiável. Entrada
                na fase (leitura ativa depois de uma inativa): a fase começou em algum ponto entre as duas leituras,
                então o intervalo até a leitura inativa não é tempo da fase. Se o contador ainda não andou, a
                referência passa a ser esta leitura (nada foi produzido antes dela); se já andou, a mudança é
                descartada, porque o tempo em que ela aconteceu é desconhecido. Assim o primeiro ponto do decode não
                cai por dividir pela cauda do prefill.
        """
        entrou = ativo and not self.ativo_antes
        self.ativo_antes = ativo
        if valor is None:
            self.valor, self.pendentes = None, []
            return []
        if self.valor is None or valor < self.valor:
            self.valor, self.mudou_em, self.pendentes = valor, monotonico, []
            self.confiavel = valor == 0
            return []
        if valor > self.valor:
            decorrido = monotonico - self.mudou_em
            resolvidos = []
            if self.confiavel and not entrou and decorrido > 0:
                taxa = (valor - self.valor) / decorrido
                resolvidos = [(t, taxa) for t in self.pendentes + [tick]]
            self.valor, self.mudou_em, self.pendentes, self.confiavel = valor, monotonico, [], True
            return resolvidos
        if entrou or not ativo:
            self.mudou_em, self.pendentes = monotonico, []
        else:
            self.pendentes.append(tick)
        return []


class _Pedido:
    """Acompanhamento de um pedido (uma vaga) enquanto ele aparece no estado.

    @llmdoc `pontos` guarda, por tick, `[prefill tok/s, decode tok/s]` (None onde não houve medida).
    """

    def __init__(self, dados: dict, instante: float) -> None:
        """Abre o acompanhamento.

        @param dados item de `extrair_sequencias`.
        @param instante instante Unix da primeira leitura.
        @return None
        @llmdoc Os contadores ganham referência na primeira chamada de `atualizar`.
        """
        self.id, self.vaga = dados["id"], dados["vaga"]
        self.inicio, self.fim = instante, None
        self.fase = dados["fase"]
        self.prefill, self.decode = _Contador(), _Contador()
        self.primeiro_tick: int | None = None
        self.pontos: dict[int, list] = {}

    def atualizar(self, dados: dict, tick: int, monotonico: float, limite_pontos: int) -> None:
        """Aplica a leitura de um segundo.

        @param dados item de `extrair_sequencias` deste pedido.
        @param tick número sequencial deste segundo.
        @param monotonico instante monotônico da leitura.
        @param limite_pontos número máximo de ticks guardados para o pedido (os mais antigos saem).
        @return None
        @llmdoc Os pendentes de cada contador são preenchidos quando ele muda.
        """
        if self.primeiro_tick is None:
            self.primeiro_tick = tick
        self.fase = dados["fase"]
        for indice, contador, valor, fase in ((0, self.prefill, dados["prefill"], "prefill"),
                                              (1, self.decode, dados["decode"], "decode")):
            for t, taxa in contador.atualizar(valor, self.fase == fase, tick, monotonico):
                self.pontos.setdefault(t, [None, None])[indice] = taxa
        for t in [t for t in self.pontos if t <= tick - limite_pontos]:
            del self.pontos[t]


class AmostradorVazao:
    """Amostrador por segundo da vazão de prefill e decode, por pedido e no total.

    @llmdoc Uma instância por servidor (`criar_servidor`), com thread daemon iniciada por `iniciar()` e parada por
            `parar()` (no `server_close`). `registrar` é a parte sem relógio nem thread, usada pelos testes.
    """

    def __init__(self, ler_estado: Callable[[], dict], intervalo_s: float = 1.0, janela_ticks: int = 300,
                 pontos_por_pedido: int = 180, concluidos: int = 12,
                 relogio: Callable[[], float] = time.time,
                 monotonico: Callable[[], float] = time.monotonic) -> None:
        """Configura o amostrador sem iniciar a thread.

        @param ler_estado função que devolve o `estado()` do motor (a fila do núcleo).
        @param intervalo_s intervalo entre leituras, em segundos.
        @param janela_ticks número de segundos guardados na série total.
        @param pontos_por_pedido número de segundos guardados por pedido.
        @param concluidos número de pedidos concluídos mantidos no retrato.
        @param relogio relógio Unix dos pontos publicados.
        @param monotonico relógio monotônico das taxas.
        @return None
        @throws ValueError intervalo, janela ou limites não positivos.
        @llmdoc Nenhuma leitura acontece aqui.
        """
        if intervalo_s <= 0 or janela_ticks < 1 or pontos_por_pedido < 1 or concluidos < 0:
            raise ValueError("throughput sampler requires a positive interval, window and limits")
        self._ler_estado = ler_estado
        self.intervalo_s = intervalo_s
        self._pontos_por_pedido = pontos_por_pedido
        self._relogio, self._monotonico = relogio, monotonico
        self._trava = threading.Lock()
        self._tick = 0
        self._ticks: deque[tuple[int, float]] = deque(maxlen=janela_ticks)
        self._ativos: dict[str, _Pedido] = {}
        self._concluidos: deque[_Pedido] = deque(maxlen=concluidos)
        self._encerrados_recentes: dict[str, float] = {}
        self._parar = threading.Event()
        self._fio: threading.Thread | None = None

    def iniciar(self) -> None:
        """Inicia a thread de leitura.

        @return None
        @llmdoc Idempotente; thread daemon.
        """
        if self._fio is not None and self._fio.is_alive():
            return
        self._parar.clear()
        self._fio = threading.Thread(target=self._laco, name="vazao-ao-vivo-redline", daemon=True)
        self._fio.start()

    def parar(self) -> None:
        """Para a thread de leitura.

        @return None
        @llmdoc Idempotente; espera a thread até 5 s.
        """
        self._parar.set()
        if self._fio is not None:
            self._fio.join(timeout=5)

    def _laco(self) -> None:
        """Lê o estado uma vez por intervalo até `parar()`.

        @return None
        @llmdoc Espera ancorada no relógio monotônico. Falha ao ler o estado vai ao stderr com traceback e o laço
                segue: a telemetria do painel não derruba o servidor.
        """
        proximo = self._monotonico()
        while not self._parar.is_set():
            try:
                self.registrar(self._ler_estado(), self._relogio(), self._monotonico())
            except Exception:
                traceback.print_exc(file=sys.stderr)
            proximo += self.intervalo_s
            self._parar.wait(max(0.0, proximo - self._monotonico()))

    def registrar(self, estado: dict, instante: float, monotonico: float) -> None:
        """Aplica uma leitura do estado.

        @param estado `estado()` do motor.
        @param instante instante Unix da leitura.
        @param monotonico instante monotônico da leitura.
        @return None
        @llmdoc Pedido que some do estado passa para os concluídos com `fim` = este instante.
        """
        vistos = extrair_sequencias(estado)
        with self._trava:
            self._tick += 1
            tick = self._tick
            t_tick = instante if not self._ticks or instante > self._ticks[-1][1] else self._ticks[-1][1] + 0.001
            self._ticks.append((tick, t_tick))
            expirados = [c for c, tm in self._encerrados_recentes.items()
                         if monotonico - tm >= JANELA_ENCERRADO_RECENTE_S]
            for chave in expirados:
                del self._encerrados_recentes[chave]
            presentes = set()
            for dados in vistos:
                chave = dados["chave"]
                if dados["id"] is not None and chave in self._encerrados_recentes:
                    continue
                presentes.add(chave)
                pedido = self._ativos.get(chave)
                if pedido is None:
                    pedido = self._ativos[chave] = _Pedido(dados, t_tick)
                pedido.atualizar(dados, tick, monotonico, self._pontos_por_pedido)
            for chave in [c for c in self._ativos if c not in presentes]:
                pedido = self._ativos.pop(chave)
                pedido.fim = t_tick
                self._concluidos.append(pedido)

    def registrar_conclusao(
        self,
        id_pedido: str | None,
        *,
        vaga: int | None = None,
        inicio: float | None = None,
        fim: float | None = None,
        prefill_tokens: int | None = None,
        decode_tokens: int | None = None,
        prefill_tok_s: float | None = None,
        decode_tok_s: float | None = None,
    ) -> None:
        """Registra a conclusão medida de um pedido (evento `fim`), preenchendo fases sem amostra da sondagem.

        @param id_pedido identificador do pedido concluído.
        @param vaga índice estável da vaga (0..N-1), ou None quando desconhecido.
        @param inicio instante Unix de início do pedido, ou None.
        @param fim instante Unix do término do pedido (None usa o relógio Unix do amostrador).
        @param prefill_tokens tokens de prompt efetivamente calculados (sem prefixo reaproveitado), ou None.
        @param decode_tokens tokens gerados no decode, ou None.
        @param prefill_tok_s taxa real de prefill medida pelo motor no evento `fim`, ou None.
        @param decode_tok_s taxa real de decode medida pelo motor no evento `fim`, ou None.
        @return None
        @llmdoc Garante que pedidos rápidos (menores que o intervalo de 1 s da sondagem) ou fases rápidas (prefill
                sub-segundo em MI300X) entrem no retrato com a taxa real medida pelo motor, nunca ficando com série
                vazia nem apagando o gráfico ao vivo. Fases que já têm pontos medidos pela sondagem não são alteradas.
                Quando há outros pedidos ativos (ou `fim` não avança além do último tick), reutiliza o último tick
                existente em vez de criar um tick sintético isolado: assim `total` soma todos os pedidos do instante
                sem vale falso nem timestamps duplicados. Guarda a chave em `_encerrados_recentes` por
                `JANELA_ENCERRADO_RECENTE_S` para uma leitura atrasada do laço de sondagem não ressuscitar o pedido.
        """
        pf_tokens = _inteiro(prefill_tokens)
        dc_tokens = _inteiro(decode_tokens)
        pf_taxa = _taxa_positiva(prefill_tok_s) if (pf_tokens is None or pf_tokens > 0) else None
        dc_taxa = _taxa_positiva(decode_tok_s) if (dc_tokens is None or dc_tokens > 0) else None
        with self._trava:
            agora_unix = self._relogio() if fim is None else float(fim)
            agora_mono = self._monotonico()
            pedido: _Pedido | None = None
            chave_ativa: str | None = None
            if id_pedido is not None:
                if vaga is not None:
                    candidata = f"{vaga}|{id_pedido}"
                    if candidata in self._ativos:
                        chave_ativa = candidata
                if chave_ativa is None:
                    for chave, item in self._ativos.items():
                        if item.id == id_pedido:
                            chave_ativa = chave
                            break
            if chave_ativa is not None:
                pedido = self._ativos.pop(chave_ativa)
                pedido.fim = max(agora_unix, pedido.inicio)
                self._concluidos.append(pedido)
            elif id_pedido is not None:
                for item in reversed(self._concluidos):
                    if item.id == id_pedido and (vaga is None or item.vaga is None or item.vaga == vaga):
                        pedido = item
                        break
            if pedido is None:
                vaga_final = 0 if vaga is None else int(vaga)
                t_inicio = agora_unix if inicio is None else min(float(inicio), agora_unix)
                fase_final = "decode" if (dc_tokens or 0) > 0 else "prefill"
                pedido = _Pedido({"id": id_pedido, "vaga": vaga_final, "fase": fase_final}, t_inicio)
                pedido.fim = agora_unix
                self._concluidos.append(pedido)
            if pedido.id is not None:
                self._encerrados_recentes[f"{pedido.vaga}|{pedido.id}"] = agora_mono
            if pf_tokens is not None and pf_tokens >= 0:
                if pedido.prefill.valor is None or pf_tokens > pedido.prefill.valor:
                    pedido.prefill.valor = pf_tokens
            if dc_tokens is not None and dc_tokens >= 0:
                if pedido.decode.valor is None or dc_tokens > pedido.decode.valor:
                    pedido.decode.valor = dc_tokens
            tem_prefill = any(v[0] is not None for v in pedido.pontos.values())
            tem_decode = any(v[1] is not None for v in pedido.pontos.values())
            pf_inserir = pf_taxa if not tem_prefill else None
            dc_inserir = dc_taxa if not tem_decode else None
            if pf_inserir is None and dc_inserir is None:
                return
            ticks_validos = {t for t, _ in self._ticks}
            if pf_inserir is not None and pedido.primeiro_tick is not None and pedido.primeiro_tick in ticks_validos:
                pedido.pontos.setdefault(pedido.primeiro_tick, [None, None])[0] = pf_inserir
                pf_inserir = None
            if pf_inserir is None and dc_inserir is None:
                return
            if self._ticks and (self._ativos or agora_unix <= self._ticks[-1][1]):
                tick, t_ponto = self._ticks[-1]
            else:
                self._tick += 1
                tick = self._tick
                t_ponto = agora_unix
                self._ticks.append((tick, t_ponto))
            ponto = pedido.pontos.setdefault(tick, [None, None])
            if pf_inserir is not None and ponto[0] is None:
                ponto[0] = pf_inserir
            if dc_inserir is not None and ponto[1] is None:
                ponto[1] = dc_inserir
            pedido.inicio = min(pedido.inicio, t_ponto)
            pedido.fim = max(pedido.fim or t_ponto, t_ponto)

    def retrato(self) -> dict:
        """Retrato publicado no SSE do painel.

        @return dict `{"interval_s", "total": [[t, prefill, decode, ativos]], "requests": [...]}`. Cada pedido traz
                `id`, `slot`, `active`, `phase`, `start`, `end`, `prefill_tokens`, `decode_tokens` e `series`
                (`[[t, prefill, decode]]`). O total cobre os segundos desde o início do pedido mais antigo do retrato;
                sem pedido, a lista vem vazia.
        @llmdoc Taxas em tok/s com uma casa; `t` em segundos Unix. `prefill_tokens` conta só os tokens calculados
                (sem o prefixo reaproveitado), desde a primeira leitura do pedido.
        """
        with self._trava:
            pedidos = list(self._concluidos) + list(self._ativos.values())
            horarios = dict(self._ticks)
            inicio = min((p.inicio for p in pedidos), default=None)
            total = []
            if inicio is not None:
                for tick, t in self._ticks:
                    if t < inicio:
                        continue
                    soma = [None, None]
                    ativos = 0
                    for p in pedidos:
                        ponto = p.pontos.get(tick)
                        if ponto is None:
                            continue
                        ativos += 1
                        for i in (0, 1):
                            if ponto[i] is not None:
                                soma[i] = (soma[i] or 0.0) + ponto[i]
                    total.append([round(t, 3), _arredondar(soma[0]), _arredondar(soma[1]), ativos])
            saida = []
            for p in pedidos:
                serie = [[round(horarios[t], 3), _arredondar(v[0]), _arredondar(v[1])]
                         for t, v in sorted(p.pontos.items()) if t in horarios]
                saida.append({"id": p.id, "slot": p.vaga, "active": p.fim is None, "phase": p.fase,
                              "start": round(p.inicio, 3), "end": None if p.fim is None else round(p.fim, 3),
                              "prefill_tokens": p.prefill.valor, "decode_tokens": p.decode.valor, "series": serie})
            return {"interval_s": self.intervalo_s, "total": total, "requests": saida}


def _arredondar(valor: float | None) -> float | None:
    """Arredonda uma taxa para uma casa.

    @param valor taxa em tok/s ou None.
    @return float com uma casa, ou None.
    @llmdoc Só reduz o tamanho do SSE.
    """
    return None if valor is None else round(valor, 1)
