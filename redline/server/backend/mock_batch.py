"""Motor simulado em lote: o protocolo LOTE-MUX v1 inteiro, sem GPU, para desenvolver e testar a fila de vários
clientes.

Responsabilidades:
- `ResidenteLoteSimulado`: um motor em lote falso, em processo, que responde às linhas do protocolo
  (`protocolo_lote.py`) com as conferências e as recusas que a D15 fixou para o HOST (RESPOSTA-D15.md: vaga aberta,
  limite `total + maximo <= contexto`, plano por vaga, `fim` só depois do prompt, âncora igual ao último token
  comprometido), falha fatal fora do contrato e as linhas de stderr com ` seq=<s>` no fim.
- Tokens determinísticos POR SEQUÊNCIA: o texto e a aceitação de cada passo dependem só do prompt da sequência e da
  posição, nunca da vaga nem das outras sequências do lote. É a propriedade de bits iguais por construção do lote
  justaposto, que os testes conferem comparando lote e lote 1.
- Com `prefixo_vaga` (o HOST com `lote_prefixo_reaproveitado=vaga`): prontidão com ` prefixo=vaga` no fim
  (`linha_prontidao`), `entrar ... reaproveitar=<G> fnv=<hex>` conferido contra o prefixo guardado na vaga (recusa limpa
  com G ou fnv divergentes), plano de toda requisição pelo `plano_prefill_reaproveitado` (linha cortada na guarda),
  prefixo guardado depois da linha `bloco` que termina na guarda e descartado quando a primeira linha de uma
  requisição de base 0 é aceita.
- Com `respostas` (dublê dos testes), a resposta de uma sequência pode ser fixada por uma função do prompt, para o
  motor real em lote dos testes gerar um texto escolhido (por exemplo `<tool_call>`); continua função só do prompt.
- `TokenizadorSimuladoLote`: um ID por caractere no prompt e um ID por palavra na saída.
- `MotorLoteSimulado`: `Motor` com `capacidade` N sobre o `CondutorLote`, com conferência de contexto e o plano em
  pedaços do M8B igual ao do motor real em lote e telemetria por sequência no `estado()`. Aceita o contrato de
  ferramentas (E21) como o `MotorSimulado`: valida ferramentas, escolha e histórico, põe ferramentas e prefixo forçado
  no prompt serializado e passa os eventos de cada vaga pelo `ferramentas.interpretar_eventos` da própria requisição.

@package redline.server.backend
@llmdoc Usado com `--motor simulado --vagas N` (N 2 ou 4) e nos testes da fila multiplexada. Tempo simulado:
        `escala_tempo` 0 roda instantâneo; maior que 0 dorme por linha, só para dar forma ao painel (nada aqui é
        medida nem estimativa do motor real).
"""

from __future__ import annotations

import hashlib
import random
import threading
import time
from typing import Callable, Iterator

from .base import MODELO_PADRAO, RECUSA_MOTOR, Motor, PedidoInvalido, orcamento_saida
from .condutor_lote import CondutorLote, ErroLote, conduzir_sequencia, estado_de_lote
from .tools import PreparoFerramentas, interpretar_eventos, preparar_ferramentas, validar_historico
from .prefixo_kv import SUBBLOCO_PREFIXO, fnv1a64_ids, guarda_prefixo, plano_prefill_reaproveitado
from .protocolo_lote import (LIMITE_MTP_LOTE, MARCA_PRONTO_LOTE, MARCA_PRONTO_PREFIXO, ErroProtocoloLote,
                             RecusaLinha, RecusaSequencia)
from .real import BLOCO_EXTERNO, plano_prefill
from .simulado import FRASES_EXEMPLO, MotorSimulado, serializar_prompt

EOS_SIMULADO = 0
BASE_PROMPT = 1_000_000
"""IDs do prompt simulado: BASE_PROMPT + ponto de código (fora do vocabulário da saída)."""
ACEITACOES_SIMULADAS = (1, 2, 3, 4, 4, 2, 3, 1)
"""Tokens comprometidos por passo MTP, sorteados por (prompt, posição) antes do corte pelo limite."""
CONTEXTO_VAGA = 32768
"""Contexto de cada vaga do motor em lote: `total + maximo` acima disso é recusado (RESPOSTA-D15.md item 4)."""
PEDACO_PADRAO = 8192
"""`prefill_pedaco_M8B` do motor falso quando o teste não escolhe outro."""


def _pedacos_vocabulario() -> list[str]:
    """Vocabulário da saída simulada: cada palavra das frases de exemplo, com e sem espaço à frente.

    @return list[str] pedaços; o ID de um pedaço é a posição dele mais 1 (o 0 é o EOS).
    @llmdoc Ordem fixa (ordenada) para os IDs serem estáveis entre execuções.
    """
    palavras = sorted({p for frase in FRASES_EXEMPLO for p in frase.split(" ")})
    return palavras + [" " + p for p in palavras]


PEDACOS = _pedacos_vocabulario()
_ID_DO_PEDACO = {pedaco: i + 1 for i, pedaco in enumerate(PEDACOS)}


class TokenizadorSimuladoLote:
    """Tokenizador do motor simulado em lote.

    @llmdoc Mesmo contrato do tokenizador do motor real usado pelo condutor: `decodificar(ids)` e `eos`.
    """

    eos = frozenset({EOS_SIMULADO})

    @staticmethod
    def ids_prompt(texto: str) -> list[int]:
        """IDs do prompt serializado.

        @param texto prompt serializado (`serializar_prompt`).
        @return list[int] um ID por caractere.
        @llmdoc O prompt nunca é decodificado.
        """
        return [BASE_PROMPT + ord(c) for c in texto]

    @staticmethod
    def decodificar(ids: list[int]) -> str:
        """Texto dos IDs gerados.

        @param ids IDs de saída (1..len(PEDACOS)).
        @return str texto.
        @throws IndexError ID fora do vocabulário da saída.
        @llmdoc Um pedaço por ID.
        """
        return "".join(PEDACOS[i - 1] for i in ids)


def semente_da_sequencia(ids_prompt: list[int]) -> str:
    """Semente determinística de uma sequência, só a partir do prompt.

    @param ids_prompt IDs do prompt.
    @return str hexadecimal SHA-256.
    @llmdoc Nem a vaga nem as outras sequências entram na semente.
    """
    return hashlib.sha256(",".join(map(str, ids_prompt)).encode("ascii")).hexdigest()


def resposta_da_sequencia(ids_prompt: list[int], tokens_resposta: tuple[int, int]) -> list[int]:
    """Tokens que o motor simulado gera para um prompt, terminados no EOS.

    @param ids_prompt IDs do prompt.
    @param tokens_resposta faixa (mínimo, máximo) do tamanho natural da resposta.
    @return list[int] resposta seguida de 8 EOS (folga para o MTP ler além do fim).
    @llmdoc Função só do prompt: é a referência de lote 1 dos testes de bits por sequência.
    """
    sorteio = random.Random(semente_da_sequencia(ids_prompt))
    tamanho = sorteio.randint(*tokens_resposta)
    resposta, primeiro = [], True
    while len(resposta) < tamanho:
        for palavra in sorteio.choice(FRASES_EXEMPLO).split(" "):
            resposta.append(_ID_DO_PEDACO[palavra if primeiro else " " + palavra])
            primeiro = False
            if len(resposta) >= tamanho:
                break
    return resposta + [EOS_SIMULADO] * 8


def aceitos_no_passo(semente: str, posicao: int, limite: int) -> int:
    """Tokens comprometidos num passo MTP simulado.

    @param semente semente da sequência.
    @param posicao posição da âncora.
    @param limite limite do passo (1..4).
    @return int de 1 a `limite`.
    @llmdoc Depende só da sequência e da posição, como o MTP real depende só do estado da sequência.
    """
    return min(limite, random.Random("%s:%d" % (semente, posicao)).choice(ACEITACOES_SIMULADAS))


def faltas_simuladas(semente: str, posicao: int) -> int:
    """Faltas do Engram publicadas pelo motor falso numa linha `bloco`.

    @param semente semente da sequência.
    @param posicao posição do primeiro token da linha.
    @return int de 0 a 999.
    @llmdoc Só para os testes de telemetria por vaga conferirem a soma; não representa o Engram real.
    """
    return random.Random("faltas:%s:%d" % (semente, posicao)).randrange(1000)


class _RecusaVaga(Exception):
    """Recusa limpa por vaga (`recusado_seq <s> <motivo>`) dentro do motor falso.

    @llmdoc Interna: `_responder` levanta e `comando` transforma na linha de resposta e na linha de stderr.
    """

    def __init__(self, vaga: int, motivo: str):
        """Guarda a vaga e o motivo.

        @param vaga vaga recusada.
        @param motivo texto do motivo.
        @return None
        @llmdoc Mesma forma da resposta do HOST.
        """
        super().__init__(motivo)
        self.vaga, self.motivo = vaga, motivo


class _RecusaLinhaInteira(Exception):
    """Recusa da linha inteira (`recusado <motivo>`) dentro do motor falso.

    @llmdoc Interna, como `_RecusaVaga`.
    """


class ResidenteLoteSimulado:
    """Motor em lote falso que fala o protocolo LOTE-MUX v1 em processo.

    @llmdoc `comando(linha)` faz o papel do par de pipes da troca. Recusas limpas seguem a lista da RESPOSTA-D15.md
            item 5 e a divergência 3; fora do contrato o motor "sai" (como o HOST com código 1): a falha é fatal e
            toda linha seguinte também falha. Guarda as linhas recebidas e o tamanho de cada `mtp_lote` para os
            testes; com `stderr`, publica `mtp verificado`, `engram_leitura_linhas` e `recusa_protocolo` com
            ` seq=<s>` no fim, como a D15. Com `prefixo_vaga`, `prefixos[s]` são os ids guardados na vaga s (lista
            vazia = nada guardado), lidos pelos testes.
    """

    def __init__(self, capacidade: int, tokens_resposta: tuple[int, int] = (40, 220), escala_tempo: float = 0.0,
                 taxa_prefill: float = 1500.0, passos_por_segundo: float = 16.0, recusar_acima: int | None = None,
                 falhar_em: str | None = None, contexto: int = CONTEXTO_VAGA, pedaco: int = PEDACO_PADRAO,
                 stderr: Callable[[str], None] | None = None, prefixo_vaga: bool = False,
                 respostas: Callable[[list[int]], list[int] | None] | None = None):
        """Configura o motor falso com todas as vagas livres.

        @param capacidade número de vagas.
        @param tokens_resposta faixa do tamanho natural das respostas.
        @param escala_tempo multiplicador do sono simulado (0 = instantâneo).
        @param taxa_prefill tokens por segundo simulados do prefill.
        @param passos_por_segundo passos `mtp_lote` por segundo simulados (um passo serve todas as vagas).
        @param recusar_acima recusa de admissão (`recusado_seq`, como o gancho `admitir` do HOST) de `entrar` com
               total acima deste valor; None = nunca.
        @param falhar_em prefixo de linha que derruba o motor (falha injetada); None = nunca.
        @param contexto contexto de cada vaga (`total + maximo` acima disso é recusado).
        @param pedaco `prefill_pedaco_M8B` do argv: o plano por vaga conferido é o `plano_prefill` em pedaços.
        @param stderr função que recebe cada linha de stderr (sem quebra); None = não publica.
        @param prefixo_vaga liga o prefixo reaproveitado por vaga (`lote_prefixo_reaproveitado=vaga` no argv).
        @param respostas função dos IDs do prompt que devolve os IDs fixos da resposta (sem EOS) ou None para a
               resposta sorteada (`resposta_da_sequencia`); None = sempre a sorteada.
        @return None
        @llmdoc O sono é só forma para o painel; não representa o motor real. `respostas` é dublê dos testes do tool
                use em lote: como só recebe o prompt, a resposta de cada sequência continua independente da vaga e
                das outras sequências.
        """
        self.capacidade, self.tokens_resposta, self.escala_tempo = capacidade, tokens_resposta, escala_tempo
        self.taxa_prefill, self.passos_por_segundo = taxa_prefill, passos_por_segundo
        self.recusar_acima, self.falhar_em = recusar_acima, falhar_em
        self.contexto, self.pedaco, self._stderr = contexto, pedaco, stderr
        self.prefixo_vaga = prefixo_vaga
        self._respostas = respostas
        self.prefixos: list[list[int]] = [[] for _ in range(capacidade)]
        self._vagas: list[dict | None] = [None] * capacidade
        self._trava = threading.Lock()
        self.linhas: list[str] = []
        self.tamanhos_mtp: list[int] = []
        self.recusas: list[str] = []
        self.morto: str | None = None

    def linha_prontidao(self) -> str:
        """Linha de prontidão que este motor escreveria no stderr.

        @return str `serve MTP pronto k=3 prefill_formas=0 cap=16 lote=<N>`, com ` prefixo=vaga` no fim quando o
                prefixo por vaga está ligado.
        @llmdoc Mesma forma da prontidão do HOST em lote; o residente falso dos testes a publica.
        """
        linha = "%sprefill_formas=0 cap=16 lote=%d" % (MARCA_PRONTO_LOTE, self.capacidade)
        return linha + " " + MARCA_PRONTO_PREFIXO if self.prefixo_vaga else linha

    def comando(self, linha: str) -> str:
        """Recebe uma linha do protocolo e devolve a resposta.

        @param linha linha sem a quebra.
        @return str resposta, inclusive `recusado_seq <s> <motivo>` e `recusado <motivo>`.
        @throws ErroProtocoloLote linha fora do contrato, falha injetada ou motor já morto.
        @llmdoc Duas linhas ao mesmo tempo também é fora do contrato (o canal é de um condutor só). Toda recusa fica
                em `recusas` (resposta exata) para os testes.
        """
        if not self._trava.acquire(blocking=False):
            self._morrer("two lines at the same time on the exchange channel")
        try:
            if self.morto is not None:
                raise ErroProtocoloLote("simulated engine already exited: %s" % self.morto)
            self.linhas.append(linha)
            if self.falhar_em is not None and linha.startswith(self.falhar_em):
                self._morrer("injected failure at %r" % self.falhar_em)
            try:
                return self._responder(linha.split())
            except _RecusaVaga as recusa:
                self._publicar('recusa_protocolo estado=sem_mudanca seq=%d motivo="%s"' % (recusa.vaga, recusa.motivo))
                self.recusas.append("recusado_seq %d %s" % (recusa.vaga, recusa.motivo))
            except _RecusaLinhaInteira as recusa:
                self.recusas.append("recusado %s" % recusa)
            except (ValueError, IndexError, KeyError, TypeError) as erro:
                self._morrer("line outside the contract %r: %s" % (linha[:80], erro))
            return self.recusas[-1]
        finally:
            self._trava.release()

    def _morrer(self, motivo: str):
        """Marca o motor como saído e levanta a falha.

        @param motivo texto da falha.
        @return nunca.
        @throws ErroProtocoloLote sempre.
        @llmdoc Imita o HOST que sai com código 1 e contamina o residente.
        """
        self.morto = motivo
        raise ErroProtocoloLote("simulated engine exited: %s" % motivo)

    def _publicar(self, linha: str) -> None:
        """Escreve uma linha no stderr simulado, se houver.

        @param linha linha sem a quebra.
        @return None
        @llmdoc Chamada com a trava do canal: a ordem das linhas é a das respostas.
        """
        if self._stderr is not None:
            self._stderr(linha)

    def _dormir(self, segundos: float) -> None:
        """Dorme o tempo simulado vezes a escala.

        @param segundos tempo simulado.
        @return None
        @llmdoc Escala 0 não dorme.
        """
        if self.escala_tempo > 0 and segundos > 0:
            time.sleep(segundos * self.escala_tempo)

    def _resposta(self, ids_prompt: list[int]) -> list[int]:
        """Tokens da resposta de uma sequência com o prompt completo, terminados no EOS.

        @param ids_prompt IDs do prompt inteiro da sequência.
        @return list[int] a resposta fixa de `respostas` (quando ela devolve uma lista) ou a sorteada, seguida de 8 EOS.
        @throws ValueError resposta fixa vazia ou com ID que não é inteiro positivo (fora do contrato do dublê).
        @llmdoc Os 8 EOS são a mesma folga de `resposta_da_sequencia` para o MTP ler além do fim.
        """
        fixa = self._respostas(ids_prompt) if self._respostas is not None else None
        if fixa is None:
            return resposta_da_sequencia(ids_prompt, self.tokens_resposta)
        if not fixa or not all(isinstance(i, int) and not isinstance(i, bool) and i > 0 for i in fixa):
            raise ValueError("the test double fixed response must be a non-empty list of positive IDs")
        return list(fixa) + [EOS_SIMULADO] * 8

    def _vaga_legivel(self, partes: list[str]) -> int:
        """Vaga do segundo campo, legível e dentro do lote.

        @param partes campos da linha.
        @return int vaga.
        @throws _RecusaLinhaInteira campo ausente, não inteiro ou fora de 0..N-1.
        @llmdoc Sem vaga legível a recusa é da linha inteira (RESPOSTA-D15.md item 5).
        """
        if len(partes) < 2 or not partes[1].isdecimal():
            raise _RecusaLinhaInteira("linha sem vaga legível")
        vaga = int(partes[1])
        if vaga >= self.capacidade:
            raise _RecusaLinhaInteira("vaga %d fora do lote de %d" % (vaga, self.capacidade))
        return vaga

    def _vaga_aberta(self, partes: list[str]) -> tuple[int, dict]:
        """Vaga legível e com sequência aberta (`bloco`, `passo` e `fim`).

        @param partes campos da linha.
        @return tuple (vaga, estado da vaga).
        @throws _RecusaLinhaInteira vaga ilegível; _RecusaVaga vaga livre.
        @llmdoc Auxiliar das linhas de sequência.
        """
        vaga = self._vaga_legivel(partes)
        if self._vagas[vaga] is None:
            raise _RecusaVaga(vaga, "vaga livre: falta entrar")
        return vaga, self._vagas[vaga]

    def _entrar(self, partes: list[str]) -> str:
        """Linha `entrar <s> <total> <maximo>`, com `reaproveitar=<G> fnv=<hex>` no prefixo por vaga.

        @param partes campos da linha.
        @return str `entrou <s>`.
        @throws _RecusaLinhaInteira vaga ilegível; _RecusaVaga malformada (inclusive `reaproveitar` sem o prefixo por
                vaga), vaga ocupada, total ou máximo menor que 1, total + máximo acima do contexto, recusa de admissão
                (`recusar_acima`) ou G e fnv fora do prefixo guardado (G nulo, fora de múltiplo de 2048, não menor que
                total, diferente da posição guardada ou fnv diferente do dos ids guardados).
        @llmdoc Lista do item 5 da RESPOSTA-D15.md; nada muda no motor quando recusa (nem o prefixo guardado). Com o
                prefixo por vaga, o prompt da vaga já começa com os G ids guardados e o plano é o do
                `plano_prefill_reaproveitado` a partir de G (ou de 0).
        """
        vaga = self._vaga_legivel(partes)
        reaproveitar = len(partes) == 6
        if (len(partes) not in (4, 6) or (reaproveitar and not self.prefixo_vaga)
                or not all(p.isdecimal() for p in partes[2:4])):
            raise _RecusaVaga(vaga, "entrar malformado")
        total, maximo = int(partes[2]), int(partes[3])
        base, fnv = 0, None
        if reaproveitar:
            if (not partes[4].startswith("reaproveitar=") or not partes[4][13:].isdecimal()
                    or not partes[5].startswith("fnv=") or len(partes[5]) != 20):
                raise _RecusaVaga(vaga, "entrar malformado")
            base, fnv = int(partes[4][13:]), partes[5][4:]
        if self._vagas[vaga] is not None:
            raise _RecusaVaga(vaga, "vaga ocupada")
        if total < 1 or maximo < 1:
            raise _RecusaVaga(vaga, "total e maximo precisam ser >= 1")
        if total + maximo > self.contexto:
            raise _RecusaVaga(vaga, "total+maximo=%d acima do contexto %d" % (total + maximo, self.contexto))
        if self.recusar_acima is not None and total > self.recusar_acima:
            raise _RecusaVaga(vaga, "prompt de %d tokens acima do limite simulado de %d" % (total, self.recusar_acima))
        guardados = self.prefixos[vaga]
        if reaproveitar and (base <= 0 or base % SUBBLOCO_PREFIXO or base >= total or base != len(guardados)):
            raise _RecusaVaga(vaga, "reaproveitar=%d fora do prefixo guardado (posicao=%d)" % (base, len(guardados)))
        if reaproveitar and fnv != "%016x" % fnv1a64_ids(guardados):
            raise _RecusaVaga(vaga, "fnv do reaproveitamento diferente do prefixo guardado")
        if self.prefixo_vaga:
            plano = [n for _posicao, n in plano_prefill_reaproveitado(total, base, self.pedaco)]
        else:
            plano = plano_prefill(total, BLOCO_EXTERNO, True, self.pedaco)
        self._vagas[vaga] = {"total": total, "maximo": maximo, "prompt": list(guardados[:base]), "resposta": None,
                             "linha": 0, "plano": plano, "base": base,
                             "guarda": guarda_prefixo(total) if self.prefixo_vaga else 0}
        return "entrou %d" % vaga

    def _prefill(self, partes: list[str]) -> str:
        """Linhas `bloco <s> <posicao> <ids...>` e `passo <s> <id> <posicao>`.

        @param partes campos da linha.
        @return str `argmax <s> <id>`; no último comando, o primeiro token da resposta.
        @throws _RecusaLinhaInteira vaga ilegível; _RecusaVaga vaga livre ou erro de plano/forma na primeira linha do
                prompt (a vaga volta a livre); ValueError erro de plano da segunda linha em diante (fatal).
        @llmdoc Plano conferido contra `plano_prefill(total, 2048, True, pedaco)`, a regra do `PlanoTextoLote` da D15
                (com o prefixo por vaga, contra o `plano_prefill_reaproveitado` montado no `entrar`). Comando
                intermediário responde um argmax qualquer (o condutor o descarta, como o do HOST). Cada `bloco`
                publica `engram_leitura_linhas ... faltas=N ... seq=<s>`. Prefixo por vaga: a primeira linha aceita
                de uma requisição de base 0 descarta o prefixo guardado; depois da linha `bloco` que termina na guarda
                (acima da base), o prefixo [0, G) da vaga passa a ser o desta requisição.
        """
        vaga, estado = self._vaga_aberta(partes)
        try:
            if partes[0] == "bloco":
                if len(partes) < 5 or not all(p.isdecimal() for p in partes[2:]):
                    raise ValueError("bloco malformado")
                posicao, tokens = int(partes[2]), [int(t) for t in partes[3:]]
            else:
                if len(partes) != 4 or not all(p.isdecimal() for p in partes[2:]):
                    raise ValueError("passo malformado")
                posicao, tokens = int(partes[3]), [int(partes[2])]
            indice = estado["linha"]
            if (indice >= len(estado["plano"]) or posicao != len(estado["prompt"])
                    or len(tokens) != estado["plano"][indice]):
                raise ValueError("prefill fora do plano: posição %d, %d tokens, linha %d do plano %r"
                                 % (posicao, len(tokens), indice, estado["plano"][:4]))
        except ValueError as erro:
            if estado["linha"] == 0:
                self._vagas[vaga] = None
                raise _RecusaVaga(vaga, str(erro)) from erro
            raise
        if self.prefixo_vaga and estado["linha"] == 0 and estado["base"] == 0:
            self.prefixos[vaga] = []
        estado["linha"] += 1
        estado["prompt"].extend(tokens)
        if (self.prefixo_vaga and len(tokens) > 1 and estado["guarda"] > estado["base"]
                and len(estado["prompt"]) == estado["guarda"]):
            self.prefixos[vaga] = list(estado["prompt"])
        self._dormir(len(tokens) / self.taxa_prefill)
        completo = len(estado["prompt"]) == estado["total"]
        if completo:
            estado["semente"] = semente_da_sequencia(estado["prompt"])
            estado["resposta"] = self._resposta(estado["prompt"])
        if len(tokens) > 1:
            self._publicar("engram_leitura_linhas requisicao=0 posicao=%d faltas=%d fatias=16 seq=%d"
                           % (posicao, faltas_simuladas(semente_da_sequencia(tokens), posicao), vaga))
        return "argmax %d %d" % (vaga, estado["resposta"][0] if completo else 1)

    def _mtp_lote(self, partes: list[str]) -> str:
        """Linha `mtp_lote <s> <ancora> <posicao> <limite> [...]`.

        @param partes campos da linha.
        @return str `aceitos_lote <s> <n> <ids...> [...]` na ordem do pedido.
        @throws _RecusaLinhaInteira vaga ilegível, fora do lote, livre, repetida ou com o prompt incompleto (nada
                executado, divergência 3 da D15); ValueError campos malformados, limite fora de 1..4 ou âncora
                diferente do último token (fatais).
        @llmdoc Tudo é conferido antes de executar qualquer vaga: a resposta tem todas as vagas pedidas ou nenhuma.
                Cada entrada publica `mtp verificado ... seq=<s>`.
        """
        if len(partes) < 5 or (len(partes) - 1) % 4 or not all(p.isdecimal() for p in partes[1:]):
            raise ValueError("mtp_lote sem grupos de 4 inteiros")
        numeros = [int(p) for p in partes[1:]]
        grupos, vistas = [numeros[i:i + 4] for i in range(0, len(numeros), 4)], set()
        for vaga, ancora, posicao, limite in grupos:
            if vaga >= self.capacidade:
                raise _RecusaLinhaInteira("vaga %d fora do lote no mtp_lote" % vaga)
            estado = self._vagas[vaga]
            if vaga in vistas or estado is None or estado["resposta"] is None:
                raise _RecusaLinhaInteira("vaga %d livre, repetida ou com prompt incompleto no mtp_lote" % vaga)
            vistas.add(vaga)
            indice = posicao - estado["total"]
            if not 1 <= limite <= LIMITE_MTP_LOTE or indice < 0 or estado["resposta"][indice] != ancora:
                raise ValueError("entrada do mtp_lote fora do contrato na vaga %d" % vaga)
        respostas = []
        for vaga, ancora, posicao, limite in grupos:
            estado = self._vagas[vaga]
            indice = posicao - estado["total"]
            n = aceitos_no_passo(estado["semente"], posicao, limite)
            tokens = estado["resposta"][indice + 1:indice + 1 + n]
            respostas.append("%d %d %s" % (vaga, n, " ".join(map(str, tokens))))
            self._publicar("mtp verificado posicao=%d drafts_aceitos=%d comprometidos=%d limite=%d seq=%d"
                           % (posicao, n - 1, n, limite, vaga))
        self.tamanhos_mtp.append(len(respostas))
        self._dormir(1.0 / self.passos_por_segundo)
        return "aceitos_lote " + " ".join(respostas)

    def _fim(self, partes: list[str]) -> str:
        """Linha `fim <s>`.

        @param partes campos da linha.
        @return str `fim <s>`.
        @throws _RecusaLinhaInteira vaga ilegível; _RecusaVaga argumentos a mais, vaga livre ou prompt incompleto.
        @llmdoc `fim` antecipado fica fora da v1 (RESPOSTA-D15.md item 3): a vaga continua aberta.
        """
        vaga, estado = self._vaga_aberta(partes)
        if len(partes) != 2:
            raise _RecusaVaga(vaga, "fim com argumentos a mais")
        if estado["resposta"] is None:
            raise _RecusaVaga(vaga, "fim antes de consumir o prompt")
        self._vagas[vaga] = None
        return "fim %d" % vaga

    def _responder(self, partes: list[str]) -> str:
        """Interpreta uma linha já separada.

        @param partes campos da linha.
        @return str resposta do protocolo.
        @throws _RecusaVaga/_RecusaLinhaInteira recusas limpas; ValueError/IndexError/KeyError fora do contrato (o
                chamador transforma em falha fatal).
        @llmdoc Comando desconhecido ou linha vazia recusa a linha inteira e a troca segue.
        """
        acoes = {"entrar": self._entrar, "bloco": self._prefill, "passo": self._prefill, "mtp_lote": self._mtp_lote,
                 "fim": self._fim}
        if not partes or partes[0] not in acoes:
            raise _RecusaLinhaInteira("comando desconhecido %r" % (partes[0] if partes else ""))
        return acoes[partes[0]](partes)


class MotorLoteSimulado(Motor):
    """Motor simulado com N vagas sobre o condutor em lote.

    @llmdoc O núcleo lê `capacidade` e admite até N gerações ao mesmo tempo. As recusas antes do `inicio` são as do
            motor real em lote: contexto (`orcamento_saida`); o plano é o de pedaços do M8B (`plano_prefill` com
            pedaço).
    """

    def __init__(self, capacidade: int = 2, contexto_max: int = CONTEXTO_VAGA, modelo: str = MODELO_PADRAO,
                 tokens_resposta: tuple[int, int] = (40, 220), escala_tempo: float = 0.0,
                 recusar_acima: int | None = None, pedaco: int = PEDACO_PADRAO, raciocinio_padrao: bool = False,
                 residente: ResidenteLoteSimulado | None = None):
        """Monta o motor falso, o tokenizador e o condutor.

        @param capacidade vagas do lote (>= 1).
        @param contexto_max contexto por sequência (padrão: o de uma vaga do HOST, CONTEXTO_VAGA; o motor falso usa o
               mesmo valor no limite de `entrar`).
        @param modelo nome do modelo no estado.
        @param tokens_resposta faixa do tamanho natural das respostas.
        @param escala_tempo multiplicador do sono simulado (0 = instantâneo).
        @param recusar_acima recusa de admissão no motor falso acima deste prompt (teste da recusa limpa).
        @param pedaco `prefill_pedaco_M8B` do plano por vaga (múltiplo de 2048).
        @param raciocinio_padrao prompt abre `<think>` quando o pedido não decide (mesma regra do simulado).
        @param residente motor falso injetado (testes); None cria um.
        @return None
        @throws ValueError capacidade menor que 1.
        @llmdoc O condutor sobe já no construtor (não há troca a abrir no simulado).
        """
        if capacidade < 1:
            raise ValueError("batch capacity must be >= 1")
        self.capacidade = capacidade
        self.contexto_max = int(contexto_max)
        self.modelo = modelo
        self.pedaco = pedaco
        self._regras = MotorSimulado(escala_tempo=0.0, raciocinio_padrao=raciocinio_padrao)
        self.residente = residente or ResidenteLoteSimulado(capacidade, tokens_resposta, escala_tempo,
                                                            recusar_acima=recusar_acima, contexto=self.contexto_max,
                                                            pedaco=pedaco)
        self.tokenizador = TokenizadorSimuladoLote()
        self.condutor = CondutorLote(self.residente.comando, capacidade, self.tokenizador.eos,
                                     vocabulario=len(PEDACOS) + 1)

    def _preparar(self, pedido: dict) -> tuple[list[int], int, list[int], list[str], PreparoFerramentas]:
        """Valida, tokeniza e confere o pedido.

        @param pedido dict do contrato.
        @return tuple (ids, maximo, plano, paradas, ferramentas validadas do pedido).
        @throws ValueError pedido malformado, ferramentas, escolha ou histórico inválidos; PedidoInvalido contexto
                excedido.
        @llmdoc Ponto único de `conferir_pedido` e `gerar`. A validação é a do `MotorSimulado` (`_validar_pedido`,
                que devolve o `PreparoFerramentas`); ferramentas e prefixo forçado entram no prompt serializado, como
                no simulado de uma vaga e no motor real.
        """
        preparo = self._regras._validar_pedido(pedido)
        ids = self.tokenizador.ids_prompt(serializar_prompt(pedido["mensagens"], pedido.get("sistema") or "",
                                                            preparo.ferramentas, preparo.prefixo))
        maximo = orcamento_saida(len(ids), pedido.get("max_tokens"), self.contexto_max)
        return (ids, maximo, plano_prefill(len(ids), BLOCO_EXTERNO, True, self.pedaco),
                list(pedido.get("parar") or []), preparo)

    def conferir_pedido(self, pedido: dict) -> None:
        """Confere o pedido sem ocupar vaga.

        @param pedido dict do contrato.
        @return None
        @throws ValueError pedido malformado, ferramentas, escolha ou histórico inválidos; PedidoInvalido recusa por
                tamanho.
        @llmdoc A mesma preparação de `gerar`.
        """
        self._preparar(pedido)

    def contar_tokens(self, mensagens: list[dict], sistema: str = "", ferramentas: list | None = None,
                      escolha_ferramenta: dict | None = None, variaveis_template: dict | None = None) -> int:
        """Tokens do prompt simulado (um por caractere do prompt serializado).

        @param mensagens lista de mensagens do contrato.
        @param sistema texto de sistema.
        @param ferramentas lista `ferramentas` do contrato, ou None.
        @param escolha_ferramenta `escolha_ferramenta` do contrato, ou None (automática).
        @param variaveis_template `variaveis_template` do pedido, ou None; aceito pelo contrato e sem efeito aqui.
        @return int tokens do prompt serializado com ferramentas e o prefixo forçado.
        @throws ValueError ferramentas, escolha ou histórico inválidos.
        @llmdoc Exato para este simulado: mesmo `preparar_ferramentas` e mesmo `serializar_prompt` de `_preparar`,
                que não leva template; as variáveis dele não mudam a contagem nem o `tokens_prompt` da geração.
        """
        validar_historico(mensagens)
        preparo = preparar_ferramentas({"ferramentas": ferramentas, "escolha_ferramenta": escolha_ferramenta})
        return len(self.tokenizador.ids_prompt(serializar_prompt(mensagens, sistema, preparo.ferramentas,
                                                                 preparo.prefixo)))

    def gerar(self, pedido: dict) -> Iterator[dict]:
        """Gera os eventos de um pedido numa vaga do lote.

        @param pedido dict do contrato.
        @return Iterator[dict] inicio, fase lendo, fase gerando, raciocinio, texto, chamada, fim; ou erro como último.
        @throws Nenhuma: falhas viram evento `erro`.
        @llmdoc As recusas limpas do motor falso (`recusado_seq`, `recusado`) saem como `erro` com `pedido_invalido`
                depois do `inicio`, como a `recusa_motor` do lote 1. Os eventos da vaga passam pelo
                `interpretar_eventos` com o `preparo` desta requisição (sem estado compartilhado entre vagas).
        """
        try:
            ids, maximo, plano, paradas, preparo = self._preparar(pedido)
        except PedidoInvalido as recusa:
            yield recusa.evento()
            return
        except ValueError as erro:
            yield {"tipo": "erro", "mensagem": str(erro)}
            return
        id_requisicao = str(pedido.get("id") or "req_lote")
        yield {"tipo": "inicio", "id": id_requisicao, "tokens_prompt": len(ids), "tokens_reaproveitados": 0}
        yield {"tipo": "fase", "fase": "lendo", "progresso": 0.0}
        sequencia = None
        try:
            sequencia = self.condutor.admitir(id_requisicao, ids, plano, maximo)
            yield from interpretar_eventos(conduzir_sequencia(self.condutor, sequencia, self.tokenizador, paradas),
                                           preparo, self._regras._raciocinio_aberto(pedido, preparo))
        except (RecusaSequencia, RecusaLinha) as recusa:
            yield PedidoInvalido(RECUSA_MOTOR, str(recusa)).evento()
        except ErroLote as erro:
            yield {"tipo": "erro", "mensagem": "%s: %s" % (type(erro).__name__, erro)}
        finally:
            if sequencia is not None and not sequencia.concluida:
                self.condutor.encerrar(sequencia)

    def estado(self) -> dict:
        """Estado do motor com a telemetria por sequência e do lote.

        @return dict do contrato mais `sequencias` (lista de `CondutorLote.telemetria`) e `lote`.
        @llmdoc `estado` resume as vagas: erro com falha do condutor; gerando se alguma gera; lendo se alguma lê;
                senão ocioso. `requisicao_atual` é a sequência mais antiga, para o painel de lote 1.
        """
        retrato = self.condutor.telemetria()
        return estado_de_lote(retrato, self.condutor.falha, self.contexto_max, self.modelo)
