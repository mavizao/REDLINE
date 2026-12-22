"""Fila FIFO na frente do motor, com até `capacidade` gerações simultâneas (vagas).

Responsabilidades:
- Envolver o Motor do contrato e admitir até `capacidade` gerações ao mesmo tempo (o atributo `capacidade` do motor;
  ausente, 1); as demais esperam em ordem de chegada. Com capacidade 1 é a fila de uma requisição por vez de sempre.
- Manter a métrica `fila` (requisições à espera) atualizada no Registro e refletida em `estado()`, com o número de
  vagas (`vagas`), e dar as chaves de modelo do estado sem montá-lo inteiro (`metadados_modelo`).
- Publicar no Registro as métricas do evento `fim` e gravar a linha da requisição com `registrar_requisicao`,
  inclusive quando a geração termina em erro (status 500, ou 400 quando o motor recusa o pedido, com
  `pedido_invalido`) ou é cancelada porque o cliente desconectou (status 499). No lote, a vaga e a espera pela vaga no
  motor (`lote` do evento `fim`) vão para os extras da linha; o `diagnostico_ferramentas` do `fim` (tool use) e o
  recibo `preaquecimento_engram` do `motor_real` do `fim` (E16) também, só quando existirem, em qualquer número de
  vagas.
- Repassar ao motor a conferência prévia (`conferir_pedido`) sem esperar a vez, registrando a recusa com 400, e a
  contagem de tokens (`contar_tokens`, com ferramentas e escolha) sem ocupar vaga.
- Na recusa por contexto, acrescentar à mensagem o perfil de vagas ativo e o perfil do mesmo modelo que caberia
  (`definir_dica_contexto`, ligada pelo servidor ao catálogo de perfis).
- Iniciar o motor a pedido (`iniciar_motor`, rota `POST /api/motor/iniciar`) ocupando uma vez na fila, para os
  pedidos que chegarem durante a partida esperarem atrás dela, e publicar a fase em `estado()["engine_start"]`.

@package redline.server.core.queue
@llmdoc A vez na fila é pega no primeiro `next()` do gerador, não na chamada de `gerar`; fechar o gerador
        (cliente desconectado) fecha o gerador do motor e libera a vaga para a próxima requisição. Com todas as vagas
        ocupadas a requisição espera, nunca é recusada.
"""

from __future__ import annotations

import sys
import threading
import time
import traceback
from typing import Iterator

from ..backend.base import RECUSA_CONTEXTO_EXCEDIDO, PedidoInvalido
from .model_catalog import id_modelo_ativo, modo_gdn_mxfp4_do_estado

STATUS_OK = 200
STATUS_ERRO = 500
STATUS_PEDIDO_INVALIDO = 400
STATUS_CANCELADA = 499
STATUS_TROCA_MODELO = 503


class ErroTrocaModeloEmAndamento(RuntimeError):
    """Recusa de nova geração enquanto há troca de modelo reservada na fila.

    @llmdoc Levantada sob `FilaMultiplexada._condicao` em `conferir_pedido` e `_entrar` para impedir
            que uma requisição entre entre o 202 de `/api/modelo/trocar` e o reinício do processo.
    """


class FilaMultiplexada:
    """Envoltório do Motor que admite até `capacidade` gerações simultâneas, em FIFO.

    @llmdoc Implementa a mesma interface do Motor (`gerar`, `conferir_pedido`, `estado`, `contar_tokens`); é o objeto
            entregue às rotas. `metadados_modelo` dá só as chaves de modelo do `estado()`, para o ID do modelo ativo
            de cada pedido.
    """

    def __init__(self, motor, registro) -> None:
        """Guarda o motor e o registro, lê a capacidade e zera a fila.

        @param motor Motor do contrato (simulado, simulado em lote ou real).
        @param registro Registro de métricas do contrato.
        @return None
        @throws ValueError capacidade do motor que não é inteiro maior ou igual a 1.
        @llmdoc A ordem FIFO usa senhas sequenciais: cada geração tira uma senha e entra quando todas as anteriores
                já entraram e há vaga livre. A capacidade é lida uma vez: o motor não muda de número de vagas em
                funcionamento.
        """
        capacidade = getattr(motor, "capacidade", 1)
        if isinstance(capacidade, bool) or not isinstance(capacidade, int) or capacidade < 1:
            raise ValueError("engine capacity must be an integer >= 1: %r" % (capacidade,))
        self._motor = motor
        self._registro = registro
        self.vagas = capacidade
        self._condicao = threading.Condition()
        self._proxima_senha = 0
        self._proxima_admitida = 0
        self._em_curso = 0
        self._esperando = 0
        self._bloqueada_para_troca = False
        self._partida: dict | None = None
        self._dica_contexto = None
        self._ao_concluir = None

    def definir_dica_contexto(self, dica) -> None:
        """Liga a função que explica, na recusa por contexto, o perfil ativo e o perfil que caberia.

        @param dica chamável `(estado, tokens_necessarios) -> str` (em inglês), ou None para desligar.
        @return None
        @llmdoc O servidor liga a `ControladorTrocaModelo.dica_contexto`; a fila só a chama na recusa
                `contexto_excedido` que traz `tokens_necessarios`.
        """
        self._dica_contexto = dica

    def definir_ao_concluir(self, ao_concluir) -> None:
        """Liga o retorno chamado quando uma requisição termina com evento `fim`.

        @param ao_concluir chamável compatível com `AmostradorVazao.registrar_conclusao`, ou None para desligar.
        @return None
        @llmdoc O servidor liga a `AmostradorVazao.registrar_conclusao` para pedidos rápidos (sub-segundo) entrarem
                no gráfico ao vivo com a vazão real medida pelo motor no evento `fim`.
        """
        self._ao_concluir = ao_concluir

    def iniciar_motor(self) -> dict:
        """Inicia o motor (a troca do perfil carregado) ocupando uma vez na fila, em ordem com os pedidos.

        @return dict com a fase (`phase`) devolvida por `Motor.iniciar_motor` (`ready`, `deferred`, `failed`,
                `not_applicable`), ou `switch_in_progress` com a fila reservada para uma troca de modelo ou de perfil.
        @throws Nenhuma: exceção do motor vira a fase `failed` com a mensagem.
        @llmdoc Chamada por `POST /api/motor/iniciar`, que as ferramentas de troca chamam no fim delas. Publica
                `engine_start` em `estado()`: `starting` desde antes da vez na fila até o motor responder, depois a
                fase final com o instante. Ocupa a vez como uma geração (sem linha no Registro), então um pedido que
                chega durante a partida espera na fila e entra com a troca já pronta, e uma troca de modelo pedida
                nesse meio recebe 409 (fila ocupada). Objeto de motor fora do contrato `Motor` (sem `iniciar_motor`,
                como os motores falsos dos testes de rota) não ocupa a fila e sai como `not_applicable`.
        """
        iniciar = getattr(self._motor, "iniciar_motor", None)
        if iniciar is None:
            self._partida = {"phase": "not_applicable", "reason": "the engine has no start step",
                             "timestamp": time.time()}
            return dict(self._partida)
        self._partida = {"phase": "starting", "timestamp": time.time()}
        try:
            self._entrar()
        except ErroTrocaModeloEmAndamento as erro:
            self._partida = {"phase": "switch_in_progress", "reason": str(erro), "timestamp": time.time()}
            return dict(self._partida)
        try:
            resultado = dict(iniciar())
        except Exception as erro:
            resultado = {"phase": "failed", "error": "%s: %s" % (type(erro).__name__, erro)}
        finally:
            self._sair()
        self._partida = dict(resultado, timestamp=time.time())
        return resultado

    def _explicar_recusa_contexto(self, mensagem: str, tokens_necessarios) -> str:
        """Acrescenta à mensagem de estouro de contexto o perfil ativo e o perfil do mesmo modelo que caberia.

        @param mensagem texto da recusa do motor.
        @param tokens_necessarios contexto que o pedido precisa, ou None.
        @return str a mensagem com a explicação, ou a original sem dica ligada ou sem `tokens_necessarios`.
        @llmdoc Falha da dica não troca a recusa por outro erro: vai ao stderr e a recusa sai com a mensagem do motor.
        """
        if self._dica_contexto is None or not isinstance(tokens_necessarios, int):
            return mensagem
        try:
            return "%s. %s" % (mensagem, self._dica_contexto(self.estado(), tokens_necessarios))
        except Exception:
            traceback.print_exc(file=sys.stderr)
            return mensagem

    def reservar_troca_modelo(self) -> bool:
        """Bloqueia atomicamente novas admissões na fila quando não há geração nem espera.

        @return bool True se a fila estava ociosa e ficou reservada para troca; False se ocupada ou já reservada.
        @llmdoc Usa o mesmo `self._condicao` de `_entrar`/`_sair` para eliminar corrida entre 202 e nova geração.
        """
        with self._condicao:
            if self._em_curso > 0 or self._esperando > 0 or self._bloqueada_para_troca:
                return False
            self._bloqueada_para_troca = True
            return True

    def liberar_troca_modelo(self) -> None:
        """Libera o bloqueio de troca na fila (ex.: falha ao disparar troca ou reconciliação concluída).

        @return None
        @llmdoc Acorda eventuais aguardantes sob `self._condicao`.
        """
        with self._condicao:
            self._bloqueada_para_troca = False
            self._condicao.notify_all()

    def _publicar_fila(self) -> None:
        """Publica o tamanho atual da fila no Registro.

        @return None
        @llmdoc Chamada com a condição travada, sempre que a contagem de espera muda.
        """
        self._registro.publicar("fila", float(self._esperando))

    def _livre_para(self, senha: int) -> bool:
        """Diz se a senha pode entrar agora (chamada com a condição travada).

        @param senha senha da geração.
        @return bool True quando todas as senhas anteriores já entraram e há vaga livre.
        @llmdoc Com uma vaga equivale a "a anterior já saiu", a regra da fila serializada.
        """
        return senha == self._proxima_admitida and self._em_curso < self.vagas

    def _entrar(self) -> None:
        """Tira uma senha e bloqueia até ser a vez dela com vaga livre.

        @return None
        @throws ErroTrocaModeloEmAndamento Se uma troca de modelo reservou a fila antes da admissão.
        @llmdoc Conta a requisição como esperando enquanto não pode entrar; ao entrar, acorda as seguintes, que entram
                também se ainda houver vaga.
        """
        with self._condicao:
            if self._bloqueada_para_troca:
                raise ErroTrocaModeloEmAndamento(
                    "A model switch is in progress; new generations are blocked until it finishes."
                )
            senha = self._proxima_senha
            self._proxima_senha += 1
            if not self._livre_para(senha):
                self._esperando += 1
                self._publicar_fila()
                while not self._livre_para(senha):
                    self._condicao.wait()
                self._esperando -= 1
                self._publicar_fila()
            self._proxima_admitida += 1
            self._em_curso += 1
            self._condicao.notify_all()

    def _sair(self) -> None:
        """Libera a vaga para a próxima senha.

        @return None
        @llmdoc Sempre chamada no `finally` da geração, haja fim normal, erro ou cancelamento.
        """
        with self._condicao:
            self._em_curso -= 1
            self._condicao.notify_all()

    def gerar(self, pedido: dict) -> Iterator[dict]:
        """Gera os eventos do pedido quando houver vaga para ele no motor.

        @param pedido Pedido no formato do contrato do Motor.
        @return Iterador dos eventos do motor, inalterados, salvo a recusa por contexto, cuja mensagem ganha o perfil
                ativo e o perfil que caberia.
        @throws Exception Repassa a exceção do motor, depois de registrar a requisição com status 500.
        @llmdoc Registra uma linha por requisição: 200 no evento `fim`, 500 no evento `erro` ou exceção (400 no
                `erro` com `pedido_invalido`), 499 (cliente fechou) quando o gerador é fechado antes do fim. Com a fila
                reservada para troca, o `erro` sai com `troca_modelo=True` (os tradutores respondem 503).
        """
        try:
            self._entrar()
        except ErroTrocaModeloEmAndamento as erro:
            self._registrar_linha(STATUS_TROCA_MODELO, "erro",
                                  {"id": pedido.get("id"), "tokens_prompt": 0, "tokens_reaproveitados": 0},
                                  {}, 0, time.time())
            yield {"tipo": "erro", "mensagem": str(erro), "troca_modelo": True}
            return
        inicio = time.time()
        amostragem_req = {
            chave: pedido[chave]
            for chave in ("temperatura", "top_p", "top_k", "presence_penalty")
            if pedido.get(chave) is not None
        }
        resumo = {
            "id": pedido.get("id"),
            "tokens_prompt": 0,
            "tokens_reaproveitados": 0,
            "amostragem": amostragem_req,
        }
        fechado = False
        gerador = None
        try:
            gerador = self._motor.gerar(pedido)
            for evento in gerador:
                tipo = evento.get("tipo")
                if tipo == "inicio":
                    resumo["tokens_prompt"] = evento.get("tokens_prompt", 0)
                    resumo["tokens_reaproveitados"] = evento.get("tokens_reaproveitados", 0)
                elif tipo == "fim":
                    self._concluir(resumo, evento, inicio)
                    fechado = True
                elif tipo == "erro":
                    if evento.get("recusa") == RECUSA_CONTEXTO_EXCEDIDO:
                        evento = dict(evento, mensagem=self._explicar_recusa_contexto(
                            evento.get("mensagem", ""), evento.get("tokens_necessarios")))
                    status = STATUS_PEDIDO_INVALIDO if evento.get("pedido_invalido") is True else STATUS_ERRO
                    self._registrar_linha(status, "erro", resumo, {}, 0, inicio)
                    fechado = True
                yield evento
        except GeneratorExit:
            if not fechado:
                self._registrar_linha(STATUS_CANCELADA, "cancelada", resumo, {}, 0, inicio)
                fechado = True
            raise
        except Exception:
            if not fechado:
                self._registrar_linha(STATUS_ERRO, "erro", resumo, {}, 0, inicio)
                fechado = True
            raise
        finally:
            try:
                fechar = getattr(gerador, "close", None)
                if fechar is not None:
                    fechar()
            finally:
                self._sair()

    def _concluir(self, resumo: dict, evento: dict, inicio: float) -> None:
        """Publica as métricas do evento `fim` e registra a requisição com status 200.

        @param resumo Id do pedido e contagens de prompt e reaproveitamento (previsto) do evento `inicio`.
        @param evento Evento `fim` do motor.
        @param inicio Instante (epoch) em que a requisição ganhou a vaga no motor.
        @return None
        @llmdoc Só publica valores numéricos presentes; métrica ausente não vira zero. Falha do Registro vai
                ao stderr com traceback e não derruba a resposta ao cliente. No lote, a vaga e a espera pela vaga
                no motor (`lote`) vão para os extras da linha; fora do lote a linha é a de sempre. O
                `diagnostico_ferramentas` do evento (chamadas malformadas que voltaram como texto ou descartadas por
                `chamada_unica`) também vai para os extras, só quando houver; ele só traz motivo e nomes de função e
                parâmetro, nunca valor gerado pelo modelo. O recibo `preaquecimento_engram` do `motor_real` (E16)
                também vai para os extras, só quando existir; ele não entra nas métricas publicadas. O
                `reaproveitado` da linha é a base efetiva (`motor_real.tokens_reaproveitados` do `fim`) quando o motor
                real a manda; o `inicio` só traz a base prevista, que difere se a troca foi renovada ou a vaga mudou
                entre a previsão e a admissão.
        """
        metricas = dict(evento.get("metricas") or {})
        detalhe = evento.get("motor_real") or {}
        if detalhe.get("tokens_reaproveitados") is not None:
            resumo = dict(resumo, tokens_reaproveitados=detalhe["tokens_reaproveitados"])
        for nome in ("preparo_ms", "ttft_com_preparo_ms"):
            if detalhe.get(nome) is not None:
                metricas[nome] = detalhe[nome]
        lote = evento.get("lote") or {}
        extras = {nome: lote[nome] for nome in ("vaga", "espera_entrada_ms") if lote.get(nome) is not None}
        if evento.get("diagnostico_ferramentas"):
            extras["diagnostico_ferramentas"] = evento["diagnostico_ferramentas"]
        if detalhe.get("preaquecimento_engram") is not None:
            extras["preaquecimento_engram"] = detalhe["preaquecimento_engram"]
        agora = time.time()
        for nome, valor in metricas.items():
            if isinstance(valor, (int, float)) and not isinstance(valor, bool):
                try:
                    self._registro.publicar(nome, float(valor), agora)
                except Exception:
                    traceback.print_exc(file=sys.stderr)
        self._registrar_linha(STATUS_OK, evento.get("motivo", "fim_turno"), resumo, metricas,
                              evento.get("tokens_saida", 0), inicio, extras)
        if self._ao_concluir is not None:
            uso = evento.get("uso") if isinstance(evento.get("uso"), dict) else {}
            tokens_prompt = uso.get("tokens_entrada", resumo.get("tokens_prompt"))
            tokens_reap = uso.get("tokens_reaproveitados", resumo.get("tokens_reaproveitados"))
            prefill_calc = (
                max(0, int(tokens_prompt) - int(tokens_reap))
                if isinstance(tokens_prompt, int) and not isinstance(tokens_prompt, bool)
                and isinstance(tokens_reap, int) and not isinstance(tokens_reap, bool)
                else None
            )
            try:
                self._ao_concluir(
                    resumo.get("id"),
                    vaga=lote.get("vaga"),
                    inicio=inicio,
                    fim=agora,
                    prefill_tokens=prefill_calc,
                    decode_tokens=evento.get("tokens_saida"),
                    prefill_tok_s=metricas.get("prefill_tok_s"),
                    decode_tok_s=metricas.get("decode_tok_s"),
                )
            except Exception:
                traceback.print_exc(file=sys.stderr)

    def _registrar_linha(self, status: int, motivo: str, resumo: dict, metricas: dict, saida: int,
                         inicio: float, extras: dict | None = None) -> None:
        """Grava a linha da requisição no Registro.

        @param status Código no estilo HTTP: 200 concluída, 500 erro, 400 pedido recusado pelo motor, 499 cancelada
            pelo cliente.
        @param motivo Motivo do fim (`fim_turno`, `max_tokens`, `parada`, `chamada`), `erro` ou `cancelada`.
        @param resumo Id do pedido e contagens de prompt e reaproveitamento.
        @param metricas Métricas do evento `fim` (vazio fora do fim normal).
        @param saida Tokens gerados.
        @param inicio Instante (epoch) em que a requisição ganhou a vaga no motor.
        @param extras campos extras da linha: os do lote (`vaga`, `espera_entrada_ms`), o `diagnostico_ferramentas`
               e o recibo `preaquecimento_engram` quando houver, ou None.
        @return None
        @llmdoc Sem `duracao_ms` do motor, usa a duração de parede medida aqui; métricas ausentes ficam None.
                `id`, `motivo` e os extras vão para os extras do Registro. Falha do Registro vai ao stderr com
                traceback.
        """
        duracao = metricas.get("duracao_ms")
        if duracao is None:
            duracao = (time.time() - inicio) * 1000.0
        extras_amostragem = dict(resumo.get("amostragem") or {})
        try:
            self._registro.registrar_requisicao({
                "hora": inicio,
                "status": status,
                "prompt": resumo["tokens_prompt"],
                "reaproveitado": resumo["tokens_reaproveitados"],
                "saida": saida,
                "tok_s": metricas.get("decode_tok_s"),
                "duracao_ms": duracao,
                "ttft_ms": metricas.get("ttft_ms"),
                "mtp_aceitacao": metricas.get("mtp_aceitacao"),
                **{nome: metricas[nome] for nome in ("prefill_tok_s", "engram_faltas", "engram_espera_ms",
                                                     "tempo_por_token_ms", "preparo_ms", "ttft_com_preparo_ms")
                   if metricas.get(nome) is not None},
                **extras_amostragem,
                **(extras or {}),
                "id": resumo["id"],
                "motivo": motivo,
            })
        except Exception:
            traceback.print_exc(file=sys.stderr)

    def conferir_pedido(self, pedido: dict) -> None:
        """Confere o pedido no motor sem passar pela fila e registra a recusa com 400.

        @param pedido Pedido no formato do contrato do Motor.
        @return None quando o pedido cabe no motor.
        @throws ErroTrocaModeloEmAndamento Quando a fila está reservada para troca de modelo.
        @throws PedidoInvalido Repassado do motor, depois de registrar a requisição com status 400; ValueError e
            demais exceções do motor, repassadas sem registro (o tradutor responde o erro).
        @llmdoc A conferência não ocupa vaga, então não espera a vez. A linha da recusa tem prompt e
            reaproveitamento zerados, como a recusa antes do `inicio` registrada por `gerar`. A recusa por contexto
            sai com a mensagem explicada (`_explicar_recusa_contexto`): o limite do perfil ativo e o perfil do mesmo
            modelo que caberia.
        """
        with self._condicao:
            if self._bloqueada_para_troca:
                raise ErroTrocaModeloEmAndamento(
                    "A model switch is in progress; new generations are blocked until it finishes."
                )
        try:
            self._motor.conferir_pedido(pedido)
        except PedidoInvalido as recusa:
            self._registrar_linha(STATUS_PEDIDO_INVALIDO, "erro",
                                  {"id": pedido.get("id"), "tokens_prompt": 0, "tokens_reaproveitados": 0},
                                  {}, 0, time.time())
            if recusa.recusa != RECUSA_CONTEXTO_EXCEDIDO or recusa.tokens_necessarios is None:
                raise
            raise PedidoInvalido(recusa.recusa, self._explicar_recusa_contexto(str(recusa), recusa.tokens_necessarios),
                                 tokens_necessarios=recusa.tokens_necessarios) from recusa

    def estado(self) -> dict:
        """Devolve o estado do motor com a fila do núcleo.

        @return Dicionário `estado()` do contrato, com `queue` igual às requisições à espera no núcleo, `in_flight`,
                `slots`, `gdn_mxfp4` e `gdn_mxfp4_mode` (modo `-fast`), `model_name` e `active_model` sempre
                preenchidos.
        @throws ValueError campos `gdn_mxfp4` ou `gdn_mxfp4_modo` do motor inválidos (`modo_gdn_mxfp4_do_estado`).
        @llmdoc O motor não enxerga a fila do núcleo; por isso o campo é sobrescrito aqui. Motores sem
                `active_model` (simulados/stubs) recebem fallback coerente com `model`, `slots` e `max_context`.
                Motor sem os campos do modo sai com o modo 0: só o motor real com o argv `-fast` roda os outros.
                `engine_start` é a fase da partida (`iniciar_motor`), ou None antes de ela começar.
        """
        estado = dict(self._motor.estado())
        with self._condicao:
            estado["queue"] = self._esperando
            estado["in_flight"] = self._em_curso
        estado["engine_start"] = dict(self._partida) if self._partida is not None else None
        estado["slots"] = self.vagas
        return self._completar_modelo(estado)

    def metadados_modelo(self) -> dict:
        """Campos de modelo do `estado()`, sem pedir ao motor o estado inteiro quando ele sabe dar só esses.

        @return Dicionário com `model`, `model_name`, `active_model`, `max_context`, `slots`, `gdn_mxfp4` e
                `gdn_mxfp4_mode`, completados como em `estado()`.
        @throws ValueError campos `gdn_mxfp4` ou `gdn_mxfp4_modo` do motor inválidos (`modo_gdn_mxfp4_do_estado`).
        @llmdoc Lido por `catalogo_modelos.id_modelo_ativo` a cada pedido OpenAI e a cada `/v1/messages` com
                `model: "redline"`. Usa `metadados_modelo()` do motor quando existir (o `MotorReal`, que no lote evita
                a telemetria do condutor) e `estado()` nos demais; o complemento é o mesmo `_completar_modelo` do
                `estado()`, então o ID que sai daqui é o que sairia do `estado()` completo.
        """
        obter = getattr(self._motor, "metadados_modelo", None)
        estado = dict(obter() if obter is not None else self._motor.estado())
        estado["slots"] = self.vagas
        return self._completar_modelo(estado)

    def _completar_modelo(self, estado: dict) -> dict:
        """Preenche no estado do motor o modelo real, trocando ausência e `redline` pelo ID resolvido.

        @param estado cópia do estado (ou dos metadados de modelo) do motor, já com `slots`.
        @return O mesmo dicionário, com `gdn_mxfp4_mode`, `gdn_mxfp4`, `model`, `model_name` e `active_model`
                preenchidos.
        @throws ValueError campos `gdn_mxfp4` ou `gdn_mxfp4_modo` do motor inválidos (`modo_gdn_mxfp4_do_estado`).
        @llmdoc Ponto único da regra, usado por `estado()` e por `metadados_modelo()`. Lê só `model`, `model_name`,
                `active_model`, `max_context`, `gdn_mxfp4` e `gdn_mxfp4_mode` do estado.
        """
        estado["gdn_mxfp4_mode"] = modo_gdn_mxfp4_do_estado(estado)
        estado["gdn_mxfp4"] = estado["gdn_mxfp4_mode"] != 0
        modelo_real_id = id_modelo_ativo(estado)
        if not estado.get("model") or str(estado.get("model")).lower() == "redline":
            estado["model"] = modelo_real_id
        if not estado.get("model_name") or str(estado.get("model_name")).lower() == "redline":
            estado["model_name"] = modelo_real_id
        if not isinstance(estado.get("active_model"), dict):
            estado["active_model"] = {
                "id": modelo_real_id,
                "name": estado["model_name"],
                "ui_family": modelo_real_id.lower().replace(" ", "-"),
                "slots": self.vagas,
                "max_context": estado.get("max_context"),
                "gdn_mxfp4": estado["gdn_mxfp4"],
                "gdn_mxfp4_mode": estado["gdn_mxfp4_mode"],
            }
        elif str(estado["active_model"].get("id") or "").lower() == "redline":
            estado["active_model"] = dict(estado["active_model"], id=modelo_real_id, name=estado["model_name"])
        return estado

    def contar_tokens(self, mensagens: list[dict], sistema: str = "", ferramentas: list | None = None,
                      escolha_ferramenta: dict | None = None, variaveis_template: dict | None = None) -> int:
        """Conta os tokens das mensagens sem passar pela fila.

        @param mensagens Mensagens no formato do pedido do Motor.
        @param sistema Texto de sistema opcional.
        @param ferramentas Lista `ferramentas` do contrato do Motor, ou None.
        @param escolha_ferramenta `escolha_ferramenta` do contrato do Motor, ou None (automática).
        @param variaveis_template `variaveis_template` do contrato do Motor (raciocínio do pedido), ou None.
        @return Número de tokens, com o prefixo forçado quando a escolha é obrigatória ou específica.
        @throws ValueError Repassado do motor para ferramentas, escolha, histórico ou variáveis inválidos.
        @llmdoc Contagem não ocupa vaga, então não espera a vez.
        """
        return self._motor.contar_tokens(mensagens, sistema, ferramentas, escolha_ferramenta, variaveis_template)
