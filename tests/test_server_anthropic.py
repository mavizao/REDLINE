"""Testes do tradutor da API Anthropic (`redline.server.translators.anthropic`).

Responsabilidades:
- Conferir a resposta fora de fluxo, o fluxo SSE evento a evento, `count_tokens`, erros e cabeçalhos.
- Usar um motor stub local que segue o contrato do motor, sem depender do motor simulado.
- Conferir a recusa prévia (`conferir_pedido`) como 400 JSON também em fluxo, com e sem `tools`, e o raciocínio
  em bloco `thinking` também sem ferramentas.
- Conferir o campo `thinking` do corpo: `disabled`, `enabled` e `adaptive` viram `variaveis_template` na geração e
  no `count_tokens`, valores malformados e raciocínio ligado com chamada forçada saem 400 antes do SSE, e o
  desligado tira o bloco `thinking` no motor simulado.
- Conferir a chamada de ferramentas de ponta a ponta com o motor simulado (`resposta_fixa`): blocos `tool_use`,
  `stop_reason: tool_use`, fluxo com `input_json_delta`, texto antes da chamada, duas chamadas, queda para texto,
  `tool_choice` `none`/`auto`/`tool`/`any`/nulo, `tools` validado com `none`, `disable_parallel_tool_use`,
  argumentos não finitos, histórico estruturado e `count_tokens` com ferramentas e prefixo forçado.
- Conferir os blocos `tool_addition` de mensagens `system` nas formas reais do Claude Code (`tool_definition` e
  `tool_reference`): ordem depois de `tools`, definição repetida, referência sem ferramenta e formatos recusados.
- Servir as rotas num servidor HTTP mínimo do próprio teste para validar o fio e, se o pacote
  `anthropic` existir, o SDK oficial (senão o teste é pulado com aviso).

@package testes
@llmdoc Testes unitários e de fio do tradutor Anthropic com motor stub, motor simulado e servidor HTTP mínimo.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from redline.server.backend.base import PedidoInvalido  # noqa: E402
from redline.server.backend.mock import MotorSimulado  # noqa: E402
from redline.server.translators import anthropic as tradutor  # noqa: E402


class MotorStub:
    """Motor falso que segue o contrato de eventos do motor.

    @llmdoc Devolve eventos fixos e guarda o último pedido recebido para as asserções.
    """

    def __init__(self, deltas=("Olá", ", mundo"), motivo="fim_turno", erro=None, sequencia=None,
                 raciocinio=(), recusa_previa=None):
        """Configura os eventos que o stub vai devolver.

        @param deltas Textos emitidos como eventos `texto`; um item dict é emitido como evento pronto (por exemplo,
               um evento `chamada`).
        @param motivo Motivo do evento `fim`.
        @param erro Mensagem de erro a emitir depois do início, ou None.
        @param sequencia Valor de `sequencia_parada` no evento `fim`, ou None.
        @param raciocinio Textos emitidos como eventos `raciocinio`, antes dos de texto.
        @param recusa_previa `PedidoInvalido` levantado por `conferir_pedido`, ou None para aceitar.
        @return None
        @llmdoc Construtor do stub.
        """
        self.deltas = list(deltas)
        self.motivo = motivo
        self.erro = erro
        self.sequencia = sequencia
        self.raciocinio = list(raciocinio)
        self.recusa_previa = recusa_previa
        self.ultimo_pedido = None
        self.geracoes = 0
        self.ultimas_ferramentas = None
        self.ultima_escolha = None
        self.ultimas_variaveis = None

    def conferir_pedido(self, pedido):
        """Aceita o pedido ou levanta a recusa configurada.

        @param pedido Pedido do contrato do motor.
        @return None
        @throws PedidoInvalido `recusa_previa`, quando configurada.
        @llmdoc Imita a conferência prévia do motor, chamada pelo tradutor antes de abrir a resposta.
        """
        if self.recusa_previa is not None:
            raise self.recusa_previa

    def gerar(self, pedido):
        """Emite inicio, fases, raciocínio, textos e fim (ou erro).

        @param pedido Pedido do contrato do motor.
        @return Iterator[dict] Eventos do contrato.
        @llmdoc Simula 100 tokens de prompt com 40 reaproveitados.
        """
        self.ultimo_pedido = pedido
        self.geracoes += 1
        yield {"tipo": "inicio", "id": pedido["id"], "tokens_prompt": 100, "tokens_reaproveitados": 40}
        yield {"tipo": "fase", "fase": "lendo", "progresso": 0.5}
        yield {"tipo": "fase", "fase": "gerando"}
        if self.erro:
            yield {"tipo": "erro", "mensagem": self.erro}
            return
        for delta in self.raciocinio:
            yield {"tipo": "raciocinio", "delta": delta}
        for delta in self.deltas:
            yield delta if isinstance(delta, dict) else {"tipo": "texto", "delta": delta}
        fim = {"tipo": "fim", "motivo": self.motivo, "tokens_saida": len(self.deltas), "metricas": {}}
        if self.sequencia:
            fim["sequencia_parada"] = self.sequencia
        yield fim

    def estado(self):
        """Devolve um estado ocioso fixo.

        @return dict Estado do contrato.
        @llmdoc Não usado pelo tradutor; existe para cumprir a interface.
        """
        return {"estado": "ocioso", "fila": 0, "contexto_usado": 0, "contexto_max": 131072, "modelo": "redline"}

    def contar_tokens(self, mensagens, sistema="", ferramentas=None, escolha_ferramenta=None,
                      variaveis_template=None):
        """Conta palavras como se fossem tokens, mais uma por ferramenta.

        @param mensagens Mensagens convertidas.
        @param sistema Texto do sistema.
        @param ferramentas Lista `ferramentas` do contrato, ou None.
        @param escolha_ferramenta `escolha_ferramenta` do contrato, ou None.
        @param variaveis_template `variaveis_template` do pedido (raciocínio), ou None.
        @return int Número de palavras mais o número de ferramentas.
        @llmdoc Contagem determinística para os testes; guarda as ferramentas, a escolha e as variáveis recebidas em
                `ultimas_ferramentas`, `ultima_escolha` e `ultimas_variaveis`.
        """
        self.ultimas_ferramentas = ferramentas
        self.ultima_escolha = escolha_ferramenta
        self.ultimas_variaveis = variaveis_template
        texto = sistema + " " + " ".join(m["conteudo"] for m in mensagens)
        return len(texto.split()) + len(ferramentas or [])


class RotasFalsas:
    """Roteador falso que só guarda as funções registradas.

    @llmdoc Substitui `nucleo.rotas` nos testes.
    """

    def __init__(self):
        """Cria o dicionário de rotas.

        @return None
        @llmdoc Chave `(metodo, caminho)`.
        """
        self.tabela = {}

    def registrar(self, metodo, caminho, funcao):
        """Guarda a função da rota.

        @param metodo Método HTTP.
        @param caminho Caminho da rota.
        @param funcao Função `funcao(contexto) -> Resposta`.
        @return None
        @llmdoc Mesmo contrato de `nucleo.rotas.registrar`.
        """
        self.tabela[(metodo, caminho)] = funcao


def _contexto(corpo, motor, cabecalhos=None):
    """Monta o contexto do núcleo para chamar a rota diretamente.

    @param corpo Corpo JSON decodificado.
    @param motor Motor stub.
    @param cabecalhos Cabeçalhos da requisição.
    @return dict Contexto do contrato do núcleo.
    @llmdoc Registro é None porque o tradutor não o usa.
    """
    return {"corpo": corpo, "cabecalhos": cabecalhos or {}, "consulta": {}, "motor": motor, "registro": None}


def _ler_sse(blocos):
    """Converte blocos SSE em pares (evento, dados).

    @param blocos Iterável de blocos SSE completos.
    @return list[tuple[str, dict]] Eventos decodificados.
    @llmdoc Confere também que cada bloco termina em linha vazia.
    """
    saida = []
    for bloco in blocos:
        assert bloco.endswith("\n\n"), bloco
        linhas = bloco.strip("\n").split("\n")
        assert linhas[0].startswith("event: ") and linhas[1].startswith("data: "), bloco
        saida.append((linhas[0][7:], json.loads(linhas[1][6:])))
    return saida


CORPO = {
    "model": "claude-sonnet-4-5-20250929",
    "max_tokens": 64,
    "system": [{"type": "text", "text": "Você é útil."}],
    "messages": [{"role": "user", "content": "Diga olá"}],
}


class TesteTradutorAnthropic(unittest.TestCase):
    """Testes diretos das rotas, sem HTTP.

    @llmdoc Cobre fora de fluxo, fluxo, count_tokens, ferramentas, imagens e erros.
    """

    def setUp(self):
        """Registra as rotas num roteador falso.

        @return None
        @llmdoc Executado antes de cada teste.
        """
        self.rotas = RotasFalsas()
        tradutor.registrar_rotas(self.rotas)
        self.mensagens = self.rotas.tabela[("POST", "/v1/messages")]
        self.contagem = self.rotas.tabela[("POST", "/v1/messages/count_tokens")]

    def test_rotas_registradas(self):
        """As duas rotas do contrato estão registradas.

        @return None
        @llmdoc Confere as chaves do roteador.
        """
        self.assertEqual(set(self.rotas.tabela), {("POST", "/v1/messages"), ("POST", "/v1/messages/count_tokens")})

    def test_fora_de_fluxo(self):
        """Resposta JSON completa, com eco do modelo e usage com cache.

        @return None
        @llmdoc Também confere a conversão do system em lista de blocos e os cabeçalhos ignorados.
        """
        motor = MotorStub()
        cabecalhos = {"anthropic-version": "2023-06-01", "anthropic-beta": "x", "x-api-key": "k", "authorization": "Bearer k"}
        resposta = self.mensagens(_contexto(dict(CORPO), motor, cabecalhos))
        self.assertEqual(resposta["status"], 200)
        corpo = resposta["json"]
        self.assertTrue(corpo["id"].startswith("msg_"))
        self.assertEqual(corpo["type"], "message")
        self.assertEqual(corpo["role"], "assistant")
        self.assertEqual(corpo["model"], "claude-sonnet-4-5-20250929")
        self.assertEqual(corpo["content"], [{"type": "text", "text": "Olá, mundo"}])
        self.assertEqual(corpo["stop_reason"], "end_turn")
        self.assertIsNone(corpo["stop_sequence"])
        self.assertEqual(corpo["usage"], {"input_tokens": 60, "output_tokens": 2, "cache_read_input_tokens": 40})
        self.assertEqual(motor.ultimo_pedido["sistema"], "Você é útil.")
        self.assertEqual(motor.ultimo_pedido["mensagens"], [{"papel": "user", "conteudo": "Diga olá"}])
        self.assertEqual(motor.ultimo_pedido["temperatura"], 0.7)
        self.assertEqual(motor.ultimo_pedido["top_p"], 0.80)
        self.assertEqual(motor.ultimo_pedido["top_k"], 20)
        self.assertEqual(motor.ultimo_pedido["presence_penalty"], 1.5)

    def test_mapeamento_de_motivos(self):
        """fim_turno, max_tokens e parada viram os stop_reason da Anthropic.

        @return None
        @llmdoc Com uma única stop_sequence, ela é ecoada em stop_sequence.
        """
        for motivo, esperado in (("fim_turno", "end_turn"), ("max_tokens", "max_tokens"), ("parada", "stop_sequence")):
            corpo = dict(CORPO, stop_sequences=["</fim>"], temperature=0)
            resposta = self.mensagens(_contexto(corpo, MotorStub(motivo=motivo)))
            self.assertEqual(resposta["json"]["stop_reason"], esperado)
            self.assertEqual(resposta["json"]["stop_sequence"], "</fim>" if motivo == "parada" else None)

    def test_fluxo_evento_a_evento(self):
        """A sequência SSE é exatamente a da API Anthropic.

        @return None
        @llmdoc Os dois eventos `fase` do stub viram pings extras depois do ping fixo; o bloco `text` só abre no
                primeiro delta de texto.
        """
        resposta = self.mensagens(_contexto(dict(CORPO, stream=True), MotorStub()))
        self.assertEqual(resposta["status"], 200)
        self.assertEqual(resposta["cabecalhos"]["Content-Type"], "text/event-stream")
        eventos = _ler_sse(resposta["sse"])
        self.assertEqual([nome for nome, _ in eventos], [
            "message_start", "ping", "ping", "ping", "content_block_start",
            "content_block_delta", "content_block_delta", "content_block_stop", "message_delta", "message_stop",
        ])
        for nome, dados in eventos:
            self.assertEqual(nome, dados["type"])
        inicio = eventos[0][1]["message"]
        self.assertEqual(inicio["model"], "claude-sonnet-4-5-20250929")
        self.assertEqual(inicio["content"], [])
        self.assertIsNone(inicio["stop_reason"])
        self.assertEqual(inicio["usage"], {"input_tokens": 60, "output_tokens": 0, "cache_read_input_tokens": 40})
        self.assertEqual(eventos[4][1], {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
        self.assertEqual(eventos[5][1]["delta"], {"type": "text_delta", "text": "Olá"})
        self.assertEqual(eventos[6][1]["delta"], {"type": "text_delta", "text": ", mundo"})
        self.assertEqual(eventos[7][1], {"type": "content_block_stop", "index": 0})
        self.assertEqual(eventos[8][1], {
            "type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 2},
        })
        self.assertEqual(eventos[9][1], {"type": "message_stop"})

    def test_fluxo_com_erro_do_motor(self):
        """Erro do motor no meio do fluxo vira `event: error` e encerra.

        @return None
        @llmdoc O erro chega depois do message_start, como na API real.
        """
        resposta = self.mensagens(_contexto(dict(CORPO, stream=True), MotorStub(erro="sem memória")))
        eventos = _ler_sse(resposta["sse"])
        self.assertEqual(eventos[-1][0], "error")
        self.assertEqual(eventos[-1][1]["error"]["type"], "api_error")
        self.assertIn("sem memória", eventos[-1][1]["error"]["message"])

    def test_fora_de_fluxo_com_erro_do_motor(self):
        """Erro do motor fora de fluxo vira 500 no formato Anthropic.

        @return None
        @llmdoc Confere o envelope `{type: error, error: {type, message}}`.
        """
        resposta = self.mensagens(_contexto(dict(CORPO), MotorStub(erro="falhou")))
        self.assertEqual(resposta["status"], 500)
        self.assertEqual(resposta["json"]["type"], "error")
        self.assertEqual(resposta["json"]["error"]["type"], "api_error")

    def test_recusa_previa_vira_400_json_fora_e_em_fluxo(self):
        """`PedidoInvalido` da conferência prévia vira 400 `invalid_request_error` em JSON, também com `stream: true`.

        @return None
        @llmdoc É o caso do prompt acima do contexto ou do `max_tokens` acima da saída máxima: a resposta não abre
                SSE e o motor não gera nada, com e sem `tools`.
        """
        ferramentas = [{"name": "Read", "description": "Lê", "input_schema": {"type": "object"}}]
        for fluxo in (False, True):
            for extra in ({}, {"tools": ferramentas}):
                motor = MotorStub(recusa_previa=PedidoInvalido("saida_excedida", "maximum output is 32000 tokens"))
                resposta = self.mensagens(_contexto(dict(CORPO, stream=fluxo, **extra), motor))
                self.assertEqual(resposta["status"], 400, (fluxo, extra))
                self.assertNotIn("sse", resposta)
                self.assertEqual(resposta["json"]["error"]["type"], "invalid_request_error")
                self.assertEqual(resposta["json"]["error"]["message"], "engine: maximum output is 32000 tokens")
                self.assertEqual(motor.geracoes, 0)

    def test_recusa_do_motor_antes_do_inicio_vira_400(self):
        """Erro com `pedido_invalido` antes do `inicio` vindo de `gerar` também vira `invalid_request_error` 400.

        @return None
        @llmdoc Salvaguarda: `gerar` repete a conferência; se a recusa só aparecer nele, fora de fluxo sai 400 e em
                fluxo sai o evento `error` com o mesmo tipo.
        """
        class MotorRecusa(MotorStub):
            def gerar(self, pedido):
                """Recusa o pedido sem `inicio`.

                @param pedido Pedido do contrato do motor.
                @return Iterator[dict] Só o evento `erro` com `pedido_invalido`.
                @llmdoc Mesmo evento do MotorReal para PedidoInvalido.
                """
                yield {"tipo": "erro", "mensagem": "maximum output is 32000 tokens", "pedido_invalido": True,
                       "recusa": "saida_excedida"}

        resposta = self.mensagens(_contexto(dict(CORPO), MotorRecusa()))
        self.assertEqual(resposta["status"], 400)
        self.assertEqual(resposta["json"]["error"]["type"], "invalid_request_error")
        self.assertIn("maximum output is 32000 tokens", resposta["json"]["error"]["message"])
        eventos = _ler_sse(self.mensagens(_contexto(dict(CORPO, stream=True), MotorRecusa()))["sse"])
        self.assertEqual(eventos[-1][0], "error")
        self.assertEqual(eventos[-1][1]["error"]["type"], "invalid_request_error")

    def test_raciocinio_vira_bloco_thinking(self):
        """Eventos `raciocinio` viram bloco `thinking` antes do `text`, fora e em fluxo; o texto não leva raciocínio.

        @return None
        @llmdoc Em fluxo, o bloco `thinking` (índice 0) abre com `thinking_delta` e fecha antes do `text` (índice 1).
        """
        motor = MotorStub(raciocinio=("Pensando", " bem."), deltas=("Olá",))
        conteudo = self.mensagens(_contexto(dict(CORPO), motor))["json"]["content"]
        self.assertEqual(conteudo, [{"type": "thinking", "thinking": "Pensando bem.", "signature": ""},
                                    {"type": "text", "text": "Olá"}])
        eventos = _ler_sse(self.mensagens(_contexto(dict(CORPO, stream=True), motor))["sse"])
        blocos = [(nome, dados) for nome, dados in eventos if nome.startswith("content_block")]
        self.assertEqual([(nome, dados["index"]) for nome, dados in blocos],
                         [("content_block_start", 0), ("content_block_delta", 0), ("content_block_delta", 0),
                          ("content_block_stop", 0), ("content_block_start", 1), ("content_block_delta", 1),
                          ("content_block_stop", 1)])
        self.assertEqual(blocos[0][1]["content_block"], {"type": "thinking", "thinking": "", "signature": ""})
        self.assertEqual(blocos[1][1]["delta"], {"type": "thinking_delta", "thinking": "Pensando"})
        self.assertEqual(blocos[5][1]["delta"], {"type": "text_delta", "text": "Olá"})

    def test_thinking_do_corpo_vira_variaveis_template(self):
        """`thinking` desligado, ligado e adaptativo chegam ao motor como `enable_thinking`; ausente, não chega nada.

        @return None
        @llmdoc Ausente mantém o padrão do servidor (o pedido vai sem `variaveis_template`); `disabled` é o que faz o
                template fechar `<think>` vazio e o modelo não gerar raciocínio. `count_tokens` recebe as mesmas
                variáveis, para a contagem casar com o prompt da geração.
        """
        casos = [
            (None, None),
            ({"type": "disabled"}, {"enable_thinking": False}),
            ({"type": "enabled", "budget_tokens": 1024}, {"enable_thinking": True}),
            ({"type": "adaptive"}, {"enable_thinking": True}),
        ]
        for thinking, esperado in casos:
            corpo = dict(CORPO)
            if thinking is not None:
                corpo["thinking"] = thinking
            for fluxo in (False, True):
                with self.subTest(thinking=thinking, fluxo=fluxo):
                    motor = MotorStub()
                    resposta = self.mensagens(_contexto(dict(corpo, stream=fluxo), motor))
                    if fluxo:
                        _ler_sse(resposta["sse"])
                    self.assertEqual(resposta["status"], 200, resposta)
                    self.assertEqual(motor.ultimo_pedido.get("variaveis_template"), esperado)
            with self.subTest(thinking=thinking, rota="count_tokens"):
                motor = MotorStub()
                contagem = self.contagem(_contexto({k: v for k, v in corpo.items() if k != "max_tokens"}, motor))
                self.assertEqual(contagem["status"], 200, contagem)
                self.assertEqual(motor.ultimas_variaveis, esperado)

    def test_thinking_invalido_vira_400(self):
        """`thinking` malformado sai como 400 `invalid_request_error` em JSON, também com `stream`, sem gerar.

        @return None
        @llmdoc `enabled` exige `budget_tokens` inteiro de pelo menos 1024, como a API oficial. O mesmo corpo também
                é recusado em `count_tokens`.
        """
        casos = [
            "disabled",
            {"tipo": "disabled"},
            {"type": "ligado"},
            {"type": "enabled"},
            {"type": "enabled", "budget_tokens": 512},
            {"type": "enabled", "budget_tokens": True},
            {"type": "enabled", "budget_tokens": "2048"},
        ]
        for thinking in casos:
            for fluxo in (False, True):
                with self.subTest(thinking=thinking, fluxo=fluxo):
                    motor = MotorStub()
                    resposta = self.mensagens(_contexto(dict(CORPO, thinking=thinking, stream=fluxo), motor))
                    self.assertEqual(resposta["status"], 400, resposta)
                    self.assertNotIn("sse", resposta)
                    self.assertEqual(resposta["json"]["error"]["type"], "invalid_request_error")
                    self.assertIn("thinking", resposta["json"]["error"]["message"])
                    self.assertEqual(motor.geracoes, 0)
            with self.subTest(thinking=thinking, rota="count_tokens"):
                contagem = self.contagem(_contexto(dict(CORPO, thinking=thinking), MotorStub()))
                self.assertEqual(contagem["status"], 400, contagem)

    def test_thinking_ligado_com_chamada_forcada_vira_400(self):
        """`thinking` ligado com `tool_choice` `any` ou `tool` é 400; desligado com chamada forçada passa.

        @return None
        @llmdoc A chamada forçada fecha o raciocínio no motor, então ligá-lo junto seria contraditório (a API oficial
                também recusa). `auto` aceita `thinking` ligado.
        """
        ferramentas = [{"name": "Read", "description": "Lê", "input_schema": {"type": "object"}}]
        for escolha in ({"type": "any"}, {"type": "tool", "name": "Read"}):
            for thinking in ({"type": "enabled", "budget_tokens": 2048}, {"type": "adaptive"}):
                for fluxo in (False, True):
                    with self.subTest(escolha=escolha, thinking=thinking, fluxo=fluxo):
                        motor = MotorStub()
                        corpo = dict(CORPO, tools=ferramentas, tool_choice=escolha, thinking=thinking, stream=fluxo)
                        resposta = self.mensagens(_contexto(corpo, motor))
                        self.assertEqual(resposta["status"], 400, resposta)
                        self.assertNotIn("sse", resposta)
                        self.assertIn("tool_choice", resposta["json"]["error"]["message"])
                        self.assertEqual(motor.geracoes, 0)
            with self.subTest(escolha=escolha, thinking="disabled"):
                motor = MotorStub()
                corpo = dict(CORPO, tools=ferramentas, tool_choice=escolha, thinking={"type": "disabled"})
                self.assertEqual(self.mensagens(_contexto(corpo, motor))["status"], 200)
                self.assertEqual(motor.ultimo_pedido["variaveis_template"], {"enable_thinking": False})
        motor = MotorStub()
        corpo = dict(CORPO, tools=ferramentas, tool_choice={"type": "auto"}, thinking={"type": "adaptive"})
        self.assertEqual(self.mensagens(_contexto(corpo, motor))["status"], 200)

    def test_thinking_desligado_tira_o_bloco_thinking_no_simulado(self):
        """Com o motor simulado pensando por padrão, `thinking` desligado devolve só o texto, fora e em fluxo.

        @return None
        @llmdoc Fecha o caminho inteiro do pedido até o separador de raciocínio unificado: o simulado decide
                `raciocinio_aberto` pela mesma regra do motor real (`enable_thinking` falso não abre `<think>`).
        """
        resposta = "O arquivo tem 3 linhas."
        padrao = self.mensagens(_contexto(dict(CORPO), _motor_pensando(resposta)))["json"]["content"]
        self.assertEqual(padrao[0], {"type": "thinking", "thinking": resposta, "signature": ""})
        desligado = dict(CORPO, thinking={"type": "disabled"})
        conteudo = self.mensagens(_contexto(desligado, _motor_pensando(resposta)))["json"]["content"]
        self.assertEqual(conteudo, [{"type": "text", "text": resposta}])
        eventos = _ler_sse(self.mensagens(_contexto(dict(desligado, stream=True), _motor_pensando(resposta)))["sse"])
        tipos = [dados["content_block"]["type"] for nome, dados in eventos if nome == "content_block_start"]
        self.assertEqual(tipos, ["text"])

    def test_recusa_do_motor_depois_do_inicio_vira_400(self):
        """Erro com `pedido_invalido` depois do `inicio` (recusa limpa do motor) também é `invalid_request_error`.

        @return None
        @llmdoc É o `recusado <motivo>` da primeira linha da troca, que chega depois do `inicio`.
        """
        class MotorRecusaTardia(MotorStub):
            def gerar(self, pedido):
                """Abre com `inicio` e recusa em seguida.

                @param pedido Pedido do contrato do motor.
                @return Iterator[dict] `inicio`, `fase` e o `erro` com `pedido_invalido`.
                @llmdoc Mesmo evento do MotorReal para RecusaMotor.
                """
                yield {"tipo": "inicio", "id": "req", "tokens_prompt": 3, "tokens_reaproveitados": 0}
                yield {"tipo": "fase", "fase": "lendo", "progresso": 0.0}
                yield {"tipo": "erro", "mensagem": "engine refused the first line of the exchange without changing "
                                                   "state: forma", "pedido_invalido": True,
                       "recusa": "recusa_motor"}

        resposta = self.mensagens(_contexto(dict(CORPO), MotorRecusaTardia()))
        self.assertEqual(resposta["status"], 400)
        self.assertEqual(resposta["json"]["error"]["type"], "invalid_request_error")
        eventos = _ler_sse(self.mensagens(_contexto(dict(CORPO, stream=True), MotorRecusaTardia()))["sse"])
        self.assertEqual(eventos[-1][0], "error")
        self.assertEqual(eventos[-1][1]["error"]["type"], "invalid_request_error")

    def test_historico_estruturado(self):
        """tool_use vira chamadas do assistente e tool_result vira mensagem tool, na ordem; thinking é descartado.

        @return None
        @llmdoc Também confere tools na forma do template, o prefixo de is_error e o texto depois dos resultados.
        """
        motor = MotorStub()
        corpo = dict(CORPO, tools=[{"name": "Read", "description": "Lê", "input_schema": {"type": "object"}}],
                     tool_choice={"type": "auto"}, metadata={"user_id": "u"}, messages=[
            {"role": "user", "content": [{"type": "text", "text": "leia"}]},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "hm", "signature": "s"},
                {"type": "text", "text": "Vou ler."},
                {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"file_path": "/a"}},
                {"type": "tool_use", "id": "toolu_2", "name": "Read", "input": {"file_path": "/b"}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "conteúdo"}]},
                {"type": "tool_result", "tool_use_id": "toolu_2", "content": "sumiu", "is_error": True},
                {"type": "text", "text": "e agora?"},
            ]},
        ])
        resposta = self.mensagens(_contexto(corpo, motor))
        self.assertEqual(resposta["status"], 200, resposta)
        pedido = motor.ultimo_pedido
        self.assertEqual(pedido["ferramentas"], [{"type": "function", "function": {
            "name": "Read", "description": "Lê", "parameters": {"type": "object"}}}])
        self.assertNotIn("escolha_ferramenta", pedido)
        self.assertEqual(pedido["mensagens"], [
            {"papel": "user", "conteudo": "leia"},
            {"papel": "assistant", "conteudo": "Vou ler.", "chamadas": [
                {"id": "toolu_1", "nome": "Read", "argumentos": {"file_path": "/a"}},
                {"id": "toolu_2", "nome": "Read", "argumentos": {"file_path": "/b"}}]},
            {"papel": "tool", "conteudo": "conteúdo", "id_chamada": "toolu_1"},
            {"papel": "tool", "conteudo": tradutor.PREFIXO_ERRO_FERRAMENTA + "sumiu", "id_chamada": "toolu_2"},
            {"papel": "user", "conteudo": "e agora?"},
        ])

    def test_historico_e_ferramentas_invalidos(self):
        """tool_result sem tool_use correspondente, ferramenta de servidor e tool_choice errado são 400.

        @return None
        @llmdoc O motor não é chamado em nenhum caso.
        """
        resultado_orfao = [{"role": "user", "content": "oi"}, {"role": "assistant", "content": "ok"},
                           {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_x", "content": "r"}]}]
        ferramenta = {"name": "Read", "input_schema": {"type": "object"}}
        casos = [
            dict(CORPO, messages=resultado_orfao),
            dict(CORPO, tools=[{"type": "web_search_20250305", "name": "web_search"}]),
            dict(CORPO, tools=[{"name": "Read"}]),
            dict(CORPO, tools=[ferramenta], tool_choice={"type": "tool", "name": "Outra"}),
            dict(CORPO, tool_choice={"type": "any"}),
            dict(CORPO, tools=[ferramenta], tool_choice={"type": "talvez"}),
            dict(CORPO, tools=[ferramenta, ferramenta]),
        ]
        for corpo in casos:
            with self.subTest(corpo=corpo):
                motor = MotorStub()
                resposta = self.mensagens(_contexto(corpo, motor))
                self.assertEqual(resposta["status"], 400, resposta)
                self.assertEqual(resposta["json"]["error"]["type"], "invalid_request_error")
                self.assertIsNone(motor.ultimo_pedido)

    def test_imagem_recusada(self):
        """Bloco image é recusado com 400 e mensagem clara, inclusive dentro de tool_result.

        @return None
        @llmdoc O motor não é chamado.
        """
        imagem = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}
        for conteudo in ([imagem], [{"type": "tool_result", "tool_use_id": "t", "content": [imagem]}]):
            motor = MotorStub()
            resposta = self.mensagens(_contexto(dict(CORPO, messages=[{"role": "user", "content": conteudo}]), motor))
            self.assertEqual(resposta["status"], 400)
            self.assertEqual(resposta["json"]["error"]["type"], "invalid_request_error")
            self.assertIn("image", resposta["json"]["error"]["message"])
            self.assertIsNone(motor.ultimo_pedido)

    def test_validacao_do_corpo(self):
        """Campos obrigatórios ausentes ou inválidos devolvem 400.

        @return None
        @llmdoc Cobre max_tokens, messages, role desconhecido, só mensagens system, model e corpo não objeto.
        """
        casos = [
            {k: v for k, v in CORPO.items() if k != "max_tokens"},
            dict(CORPO, messages=[]),
            dict(CORPO, messages=[{"role": "system", "content": "x"}]),
            dict(CORPO, messages=[{"role": "user", "content": "x"}, {"role": "tool", "content": "y"}]),
            {k: v for k, v in CORPO.items() if k != "model"},
            dict(CORPO, temperature=2),
            None,
        ]
        for corpo in casos:
            resposta = self.mensagens(_contexto(corpo, MotorStub()))
            self.assertEqual(resposta["status"], 400, corpo)
            self.assertEqual(resposta["json"]["type"], "error")

    def test_mensagem_system_em_messages(self):
        """Mensagem `system` inicial vai para `sistema`; `system` tardia permanece em ordem cronológica em `mensagens`.

        @return None
        @llmdoc Mensagens `system` anteriores à primeira `user`/`assistant` entram em `sistema` (depois do campo
                `system` do corpo, se existir). Mensagens `system` tardias (como `messages[1]` ou adições no meio da
                conversa do Claude Code) ficam na posição cronológica em `mensagens` com `papel="system"` sem alterar
                `sistema`, preservando o cache de prefixo KV na geração e na contagem. Bloco inválido segue 400.
        """
        iniciais = [
            {"role": "system", "content": [{"type": "text", "text": "# Header inicial"}]},
            {"role": "user", "content": [{"type": "text", "text": "Só queria dar bom dia mesmo!"}]},
        ]
        motor = MotorStub()
        resposta = self.mensagens(_contexto(dict(CORPO, messages=iniciais), motor))
        self.assertEqual(resposta["status"], 200)
        self.assertEqual(motor.ultimo_pedido["sistema"], "Você é útil.\n\n# Header inicial")
        self.assertEqual(motor.ultimo_pedido["mensagens"], [{"papel": "user", "conteudo": "Só queria dar bom dia mesmo!"}])
        so_inicial = dict(CORPO, messages=iniciais)
        del so_inicial["system"]
        motor = MotorStub()
        self.mensagens(_contexto(so_inicial, motor))
        self.assertEqual(motor.ultimo_pedido["sistema"], "# Header inicial")

        mensagens = [
            {"role": "user", "content": [{"type": "text", "text": "Só queria dar bom dia mesmo!"}]},
            {"role": "system", "content": [{"type": "text", "text": "# Environment\nPlatform: linux"}]},
        ]
        motor = MotorStub()
        resposta = self.mensagens(_contexto(dict(CORPO, messages=mensagens), motor))
        self.assertEqual(resposta["status"], 200)
        self.assertEqual(motor.ultimo_pedido["sistema"], "Você é útil.")
        self.assertEqual(
            motor.ultimo_pedido["mensagens"],
            [
                {"papel": "user", "conteudo": "Só queria dar bom dia mesmo!"},
                {"papel": "system", "conteudo": "# Environment\nPlatform: linux"},
            ],
        )
        contagem = self.contagem(_contexto(dict(CORPO, messages=mensagens), MotorStub()))
        sem_system = self.contagem(_contexto(dict(CORPO, messages=mensagens[:1]), MotorStub()))
        self.assertEqual(contagem["json"]["input_tokens"] - sem_system["json"]["input_tokens"], 4)
        so_tardia = dict(CORPO, messages=mensagens)
        del so_tardia["system"]
        motor = MotorStub()
        self.mensagens(_contexto(so_tardia, motor))
        self.assertEqual(motor.ultimo_pedido["sistema"], "")
        self.assertEqual(motor.ultimo_pedido["mensagens"][1], {"papel": "system", "conteudo": "# Environment\nPlatform: linux"})
        imagem = [{"role": "user", "content": "oi"}, {"role": "system", "content": [{"type": "image", "source": {}}]}]
        sem_conteudo = [{"role": "user", "content": "oi"}, {"role": "system"}]
        nulo = [{"role": "user", "content": "oi"}, {"role": "system", "content": None}]
        for invalidas in (imagem, sem_conteudo, nulo):
            resposta = self.mensagens(_contexto(dict(CORPO, messages=invalidas), MotorStub()))
            self.assertEqual(resposta["status"], 400, invalidas)
            self.assertIn("messages.1.content", resposta["json"]["error"]["message"])

    def test_modelos_quaisquer(self):
        """Qualquer nome de modelo vai para o motor local e é ecoado, menos o id aposentado `redline`.

        @return None
        @llmdoc Inclui os nomes que o Claude Code manda. O id antigo, em qualquer caixa e nas duas rotas
                (`/v1/messages` e `count_tokens`), sai como 404 `not_found_error` em inglês, com os ids reais do
                catálogo, sem chamar o motor.
        """
        for modelo in ("claude-haiku-4-5-20251001", "claude-opus-4-1", "Qwen3.8-Flash-Next", "Qwen4-35B-A3B", "qualquer"):
            resposta = self.mensagens(_contexto(dict(CORPO, model=modelo), MotorStub()))
            self.assertEqual(resposta["json"]["model"], modelo)
        for legado in ("legacy-retired", " LEGACY-RETIRED "):
            for rota in (self.mensagens, self.contagem):
                motor = MotorStub()
                resposta = rota(_contexto(dict(CORPO, model=legado), motor))
                self.assertEqual(resposta["status"], 404, (legado, rota))
                self.assertEqual(resposta["json"]["error"]["type"], "not_found_error")
                mensagem = resposta["json"]["error"]["message"]
                self.assertIn("retired model id", mensagem)
                self.assertIn("Qwen3.8-Flash-Next, Qwen4-35B-A3B", mensagem)
                self.assertIsNone(motor.ultimo_pedido)

    def test_count_tokens(self):
        """count_tokens usa o motor com as ferramentas e devolve input_tokens.

        @return None
        @llmdoc Sistema "Você é útil." + "Diga olá" = 5 palavras no stub, mais 1 pela ferramenta; com tool_choice
                none as ferramentas não contam.
        """
        corpo = {k: v for k, v in CORPO.items() if k != "max_tokens"}
        corpo["tools"] = [{"name": "Read", "input_schema": {"type": "object"}}]
        motor = MotorStub()
        resposta = self.contagem(_contexto(corpo, motor))
        self.assertEqual(resposta["status"], 200)
        self.assertEqual(resposta["json"], {"input_tokens": 6})
        self.assertEqual(motor.ultimas_ferramentas[0]["function"]["name"], "Read")
        resposta = self.contagem(_contexto(dict(corpo, tool_choice={"type": "none"}), motor))
        self.assertEqual(resposta["json"], {"input_tokens": 5})
        erro = self.contagem(_contexto({"model": "x", "messages": []}, MotorStub()))
        self.assertEqual(erro["status"], 400)
        simulado = MotorSimulado(escala_tempo=0)
        sem = self.contagem(_contexto({k: v for k, v in corpo.items() if k != "tools"}, simulado))["json"]["input_tokens"]
        com = self.contagem(_contexto(corpo, simulado))["json"]["input_tokens"]
        self.assertGreater(com, sem)


FERRAMENTA_READ = {
    "name": "Read", "description": "Lê um arquivo",
    "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}, "limit": {"type": "integer"}},
                     "required": ["file_path"]},
}
CHAMADA_READ = ("<tool_call>\n<function=Read>\n<parameter=file_path>\n/tmp/a.txt\n</parameter>\n"
                "<parameter=limit>\n10\n</parameter>\n</function>\n</tool_call>")
RESPOSTA_COM_TEXTO = "Vou ler o arquivo.\n\n" + CHAMADA_READ
RESPOSTA_DUAS = CHAMADA_READ + "\n" + CHAMADA_READ.replace("/tmp/a.txt", "/tmp/b.txt")
RACIOCINIO = "Need call Read with file_path /tmp/a.txt. Then answer in Portuguese."
RACIOCINIO_E_CHAMADA = RACIOCINIO + "\n</think>\n\n" + CHAMADA_READ
RACIOCINIO_E_TEXTO = RACIOCINIO + "\n</think>\n\nO arquivo tem 3 linhas."


def _motor_fixo(resposta):
    """Motor simulado instantâneo que responde sempre o mesmo texto.

    @param resposta Texto exato da resposta (pode conter `<tool_call>`).
    @return MotorSimulado
    @llmdoc Usa `resposta_fixa`, que emite 3 caracteres por token, então as tags chegam partidas entre deltas.
    """
    return MotorSimulado(escala_tempo=0, resposta_fixa=resposta)


def _motor_pensando(resposta):
    """Motor simulado instantâneo cujo prompt termina com `<think>` aberto, como o template real.

    @param resposta Texto exato da resposta, começando dentro do raciocínio (até `</think>`).
    @return MotorSimulado
    @llmdoc `raciocinio_padrao=True` imita `enable_thinking` indefinido no template do checkpoint.
    """
    return MotorSimulado(escala_tempo=0, resposta_fixa=resposta, raciocinio_padrao=True)


class TesteFerramentasAnthropic(unittest.TestCase):
    """Chamada de ferramentas pela API Anthropic com o motor simulado.

    @llmdoc Chama as rotas diretamente, como `TesteTradutorAnthropic`.
    """

    def setUp(self):
        """Registra as rotas num roteador falso.

        @return None
        @llmdoc Executado antes de cada teste.
        """
        rotas = RotasFalsas()
        tradutor.registrar_rotas(rotas)
        self.mensagens = rotas.tabela[("POST", "/v1/messages")]
        self.contagem = rotas.tabela[("POST", "/v1/messages/count_tokens")]

    def _corpo(self, **extra):
        """Corpo com a ferramenta Read e os campos extras.

        @param extra Campos substitutos ou acrescentados (inclusive `tools`).
        @return dict Corpo da requisição.
        @llmdoc Auxiliar; `max_tokens` folgado para as respostas fixas (3 caracteres por token) não serem cortadas.
        """
        return dict(CORPO, **{"tools": [FERRAMENTA_READ], "max_tokens": 1024, **extra})

    def test_texto_antes_da_chamada_fora_de_fluxo(self):
        """Texto vira bloco text, a chamada vira tool_use com input convertido pelo schema e stop_reason tool_use.

        @return None
        @llmdoc `limit` é integer no schema, então "10" vira 10; `file_path` fica texto.
        """
        resposta = self.mensagens(_contexto(self._corpo(), _motor_fixo(RESPOSTA_COM_TEXTO)))
        self.assertEqual(resposta["status"], 200, resposta)
        corpo = resposta["json"]
        self.assertEqual(corpo["stop_reason"], "tool_use")
        self.assertEqual(corpo["content"][0], {"type": "text", "text": "Vou ler o arquivo."})
        uso = corpo["content"][1]
        self.assertEqual(len(corpo["content"]), 2)
        self.assertEqual((uso["type"], uso["name"], uso["input"]),
                         ("tool_use", "Read", {"file_path": "/tmp/a.txt", "limit": 10}))
        self.assertRegex(uso["id"], r"^toolu_[0-9a-f]{24}$")

    def test_texto_antes_da_chamada_em_fluxo(self):
        """Fluxo: bloco text 0, bloco tool_use 1 com input_json_delta, e message_delta com tool_use.

        @return None
        @llmdoc Confere a ordem dos índices e que o JSON parcial reconstrói o input.
        """
        resposta = self.mensagens(_contexto(self._corpo(stream=True), _motor_fixo(RESPOSTA_COM_TEXTO)))
        eventos = _ler_sse(resposta["sse"])
        nomes = [nome for nome, _ in eventos]
        self.assertEqual(nomes[0], "message_start")
        self.assertEqual(nomes[-2:], ["message_delta", "message_stop"])
        blocos = [(nome, dados) for nome, dados in eventos if nome.startswith("content_block")]
        self.assertEqual(blocos[0][1], {"type": "content_block_start", "index": 0,
                                        "content_block": {"type": "text", "text": ""}})
        texto = "".join(d["delta"]["text"] for n, d in blocos if n == "content_block_delta" and d["index"] == 0)
        self.assertEqual(texto, "Vou ler o arquivo.")
        resto = [(n, d) for n, d in blocos if d["index"] == 1]
        self.assertEqual([n for n, _ in resto], ["content_block_start", "content_block_delta", "content_block_stop"])
        inicio = resto[0][1]["content_block"]
        self.assertEqual((inicio["type"], inicio["name"], inicio["input"]), ("tool_use", "Read", {}))
        self.assertEqual(resto[1][1]["delta"]["type"], "input_json_delta")
        self.assertEqual(json.loads(resto[1][1]["delta"]["partial_json"]), {"file_path": "/tmp/a.txt", "limit": 10})
        paradas = [d["index"] for n, d in blocos if n == "content_block_stop"]
        self.assertEqual(paradas, [0, 1])
        self.assertEqual(eventos[-2][1]["delta"]["stop_reason"], "tool_use")

    def test_duas_chamadas(self):
        """Duas chamadas seguidas viram dois tool_use, fora e dentro do fluxo, sem bloco de texto.

        @return None
        @llmdoc O espaço entre as chamadas é descartado; os IDs são distintos.
        """
        corpo = self.mensagens(_contexto(self._corpo(), _motor_fixo(RESPOSTA_DUAS)))["json"]
        self.assertEqual([b["type"] for b in corpo["content"]], ["tool_use", "tool_use"])
        self.assertEqual([b["input"]["file_path"] for b in corpo["content"]], ["/tmp/a.txt", "/tmp/b.txt"])
        self.assertNotEqual(corpo["content"][0]["id"], corpo["content"][1]["id"])
        eventos = _ler_sse(self.mensagens(_contexto(self._corpo(stream=True), _motor_fixo(RESPOSTA_DUAS)))["sse"])
        inicios = [d for n, d in eventos if n == "content_block_start"]
        self.assertEqual([(d["index"], d["content_block"]["type"]) for d in inicios], [(0, "tool_use"), (1, "tool_use")])

    def test_chamada_malformada_cai_para_texto(self):
        """Função desconhecida e valor que não converte voltam como texto, com stop_reason end_turn.

        @return None
        @llmdoc O texto devolvido é a resposta inteira, tags incluídas.
        """
        for resposta_motor in (CHAMADA_READ.replace("=Read", "=Write"), CHAMADA_READ.replace("\n10\n", "\ndez\n"),
                               "Texto " + CHAMADA_READ[:-len("</tool_call>")]):
            with self.subTest(resposta=resposta_motor):
                corpo = self.mensagens(_contexto(self._corpo(), _motor_fixo(resposta_motor)))["json"]
                self.assertEqual(corpo["content"], [{"type": "text", "text": resposta_motor}])
                self.assertEqual(corpo["stop_reason"], "end_turn")

    def test_tool_choice_none_e_auto(self):
        """`none` não interpreta a chamada (fica texto); `auto` interpreta.

        @return None
        @llmdoc Com `none`, o pedido vai sem ferramentas ao motor.
        """
        stub = MotorStub()
        self.mensagens(_contexto(self._corpo(tool_choice={"type": "none"}), stub))
        self.assertNotIn("ferramentas", stub.ultimo_pedido)
        corpo = self.mensagens(_contexto(self._corpo(tool_choice={"type": "none"}), _motor_fixo(CHAMADA_READ)))["json"]
        self.assertEqual(corpo["content"], [{"type": "text", "text": CHAMADA_READ}])
        corpo = self.mensagens(_contexto(self._corpo(tool_choice={"type": "auto"}), _motor_fixo(CHAMADA_READ)))["json"]
        self.assertEqual(corpo["content"][0]["type"], "tool_use")

    def test_tool_choice_forcado(self):
        """`tool` força `<tool_call>\\n<function=NOME>\\n` e `any` força `<tool_call>\\n`; o motor continua dali.

        @return None
        @llmdoc A resposta fixa do simulado é a continuação depois do prefixo, como no motor real.
        """
        stub = MotorStub()
        self.mensagens(_contexto(self._corpo(tool_choice={"type": "tool", "name": "Read"}), stub))
        self.assertEqual(stub.ultimo_pedido["escolha_ferramenta"], {"tipo": "especifica", "nome": "Read"})
        continuacao = "<parameter=file_path>\n/x\n</parameter>\n</function>\n</tool_call>"
        corpo = self.mensagens(_contexto(self._corpo(tool_choice={"type": "tool", "name": "Read"}),
                                         _motor_fixo(continuacao)))["json"]
        self.assertEqual(corpo["stop_reason"], "tool_use")
        self.assertEqual(corpo["content"][0]["input"], {"file_path": "/x"})
        corpo = self.mensagens(_contexto(self._corpo(tool_choice={"type": "any"}),
                                         _motor_fixo("<function=Read>\n" + continuacao)))["json"]
        self.assertEqual([b["type"] for b in corpo["content"]], ["tool_use"])

    def test_ida_e_volta_do_historico(self):
        """A resposta com tool_use, devolvida como histórico com o tool_result, chega estruturada ao motor.

        @return None
        @llmdoc A segunda requisição usa o simulado (aceita) e o stub (para conferir o pedido).
        """
        primeira = self.mensagens(_contexto(self._corpo(), _motor_fixo(RESPOSTA_COM_TEXTO)))["json"]
        uso = primeira["content"][1]
        historico = [CORPO["messages"][0], {"role": "assistant", "content": primeira["content"]},
                     {"role": "user", "content": [{"type": "tool_result", "tool_use_id": uso["id"], "content": "linha 1"}]}]
        segunda = self.mensagens(_contexto(self._corpo(messages=historico), MotorSimulado(escala_tempo=0)))
        self.assertEqual(segunda["status"], 200, segunda)
        stub = MotorStub()
        self.mensagens(_contexto(self._corpo(messages=historico), stub))
        self.assertEqual(stub.ultimo_pedido["mensagens"][1:], [
            {"papel": "assistant", "conteudo": "Vou ler o arquivo.",
             "chamadas": [{"id": uso["id"], "nome": "Read", "argumentos": {"file_path": "/tmp/a.txt", "limit": 10}}]},
            {"papel": "tool", "conteudo": "linha 1", "id_chamada": uso["id"]},
        ])

    def test_tool_choice_nulo_vale_auto(self):
        """`tool_choice: null` vale como `auto` em /v1/messages e em count_tokens (A1).

        @return None
        @llmdoc Antes da correção, os dois davam 400.
        """
        resposta = self.mensagens(_contexto(self._corpo(tool_choice=None), _motor_fixo(CHAMADA_READ)))
        self.assertEqual(resposta["status"], 200, resposta)
        self.assertEqual(resposta["json"]["stop_reason"], "tool_use")
        stub = MotorStub()
        self.mensagens(_contexto(self._corpo(tool_choice=None), stub))
        self.assertNotIn("escolha_ferramenta", stub.ultimo_pedido)
        corpo = {k: v for k, v in self._corpo(tool_choice=None).items() if k != "max_tokens"}
        self.assertEqual(self.contagem(_contexto(corpo, MotorStub()))["status"], 200)

    def test_count_tokens_inclui_prefixo_forcado(self):
        """count_tokens repassa a escolha e conta o prefixo forçado, igual ao `input_tokens` da geração (A2).

        @return None
        @llmdoc No simulado, a contagem com `tool` é a mesma do `tokens_prompt` da geração e maior que com `auto`.
        """
        corpo = {k: v for k, v in self._corpo().items() if k != "max_tokens"}
        stub = MotorStub()
        self.contagem(_contexto(dict(corpo, tool_choice={"type": "tool", "name": "Read"}), stub))
        self.assertEqual(stub.ultima_escolha, {"tipo": "especifica", "nome": "Read"})
        self.contagem(_contexto(corpo, stub))
        self.assertIsNone(stub.ultima_escolha)
        simulado = MotorSimulado(escala_tempo=0)
        forcado = dict(corpo, tool_choice={"type": "tool", "name": "Read"})
        contado = self.contagem(_contexto(forcado, simulado))["json"]["input_tokens"]
        automatico = self.contagem(_contexto(corpo, simulado))["json"]["input_tokens"]
        self.assertGreater(contado, automatico)
        simulado.limpar_cache()
        gerado = self.mensagens(_contexto(dict(forcado, max_tokens=8), simulado))["json"]["usage"]["input_tokens"]
        self.assertEqual(contado, gerado)

    def test_tools_validado_mesmo_com_none(self):
        """Com `tool_choice` `none`, `tools` malformado continua 400, em /v1/messages e em count_tokens (A3).

        @return None
        @llmdoc Nome com espaço e nome repetido são recusados por `preparar_ferramentas`.
        """
        for ferramentas in ([dict(FERRAMENTA_READ, name="Ler arquivo")], [FERRAMENTA_READ, FERRAMENTA_READ]):
            with self.subTest(ferramentas=ferramentas):
                corpo = self._corpo(tools=ferramentas, tool_choice={"type": "none"})
                resposta = self.mensagens(_contexto(corpo, MotorStub()))
                self.assertEqual(resposta["status"], 400, resposta)
                self.assertEqual(resposta["json"]["error"]["type"], "invalid_request_error")
                self.assertEqual(self.contagem(_contexto(corpo, MotorStub()))["status"], 400)

    def test_disable_parallel_tool_use(self):
        """`disable_parallel_tool_use: true` entrega só o primeiro `tool_use`, com `stop_reason` `tool_use` (A4).

        @return None
        @llmdoc Coerente fora e dentro do fluxo; valor que não é booleano é 400. O descarte vai ao diagnóstico do
                `fim` (conferido no Registro em test_nucleo).
        """
        escolha = {"type": "auto", "disable_parallel_tool_use": True}
        corpo = self.mensagens(_contexto(self._corpo(tool_choice=escolha), _motor_fixo(RESPOSTA_DUAS)))["json"]
        self.assertEqual([b["type"] for b in corpo["content"]], ["tool_use"])
        self.assertEqual(corpo["content"][0]["input"]["file_path"], "/tmp/a.txt")
        self.assertEqual(corpo["stop_reason"], "tool_use")
        eventos = _ler_sse(self.mensagens(_contexto(self._corpo(tool_choice=escolha, stream=True),
                                                    _motor_fixo(RESPOSTA_DUAS)))["sse"])
        inicios = [d["content_block"]["type"] for n, d in eventos if n == "content_block_start"]
        self.assertEqual(inicios, ["tool_use"])
        self.assertEqual(eventos[-2][1]["delta"]["stop_reason"], "tool_use")
        stub = MotorStub()
        self.mensagens(_contexto(self._corpo(tool_choice=escolha), stub))
        self.assertIs(stub.ultimo_pedido["chamada_unica"], True)
        self.mensagens(_contexto(self._corpo(), stub))
        self.assertNotIn("chamada_unica", stub.ultimo_pedido)
        invalido = self.mensagens(_contexto(self._corpo(tool_choice={"type": "auto", "disable_parallel_tool_use": 1}),
                                            MotorStub()))
        self.assertEqual(invalido["status"], 400)

    def test_argumentos_nao_finitos_viram_erro(self):
        """Argumento `NaN` vindo do motor nunca sai como JSON inválido: erro fora e dentro do fluxo (A5).

        @return None
        @llmdoc No fluxo, o erro sai antes do `content_block_start` do `tool_use`; o JSON de cada evento SSE é válido.
        """
        chamada = {"tipo": "chamada", "id": "ab" * 12, "nome": "Read", "argumentos": {"limit": float("nan")}}
        resposta = self.mensagens(_contexto(self._corpo(), MotorStub(deltas=[chamada], motivo="chamada")))
        self.assertEqual(resposta["status"], 500)
        self.assertEqual(resposta["json"]["error"]["type"], "api_error")
        blocos = list(self.mensagens(_contexto(self._corpo(stream=True),
                                               MotorStub(deltas=["Vou", chamada], motivo="chamada")))["sse"])
        self.assertTrue(all("NaN" not in bloco for bloco in blocos))
        eventos = _ler_sse(blocos)
        self.assertEqual(eventos[-1][0], "error")
        self.assertFalse(any(d.get("content_block", {}).get("type") == "tool_use" for _, d in eventos))
        nan = MotorSimulado(escala_tempo=0, resposta_fixa=CHAMADA_READ.replace("\n10\n", "\nNaN\n"))
        corpo = self.mensagens(_contexto(self._corpo(), nan))["json"]
        self.assertEqual(corpo["stop_reason"], "end_turn")
        self.assertEqual(corpo["content"][0]["type"], "text")

    def test_raciocinio_vira_bloco_thinking_fora_de_fluxo(self):
        """Com ferramentas e `<think>` aberto, o raciocínio vira bloco `thinking` e nunca entra no bloco `text`.

        @return None
        @llmdoc Mesma forma medida no teste real (resp-1 e resp-5): raciocínio terminando em "\\n</think>". Casos:
                chamada depois do raciocínio e raciocínio sem chamada, seguido de texto.
        """
        corpo = self.mensagens(_contexto(self._corpo(), _motor_pensando(RACIOCINIO_E_CHAMADA)))["json"]
        self.assertEqual(corpo["stop_reason"], "tool_use")
        self.assertEqual([b["type"] for b in corpo["content"]], ["thinking", "tool_use"])
        self.assertEqual(corpo["content"][0], {"type": "thinking", "thinking": RACIOCINIO, "signature": ""})
        self.assertEqual(corpo["content"][1]["input"], {"file_path": "/tmp/a.txt", "limit": 10})
        corpo = self.mensagens(_contexto(self._corpo(), _motor_pensando(RACIOCINIO_E_TEXTO)))["json"]
        self.assertEqual(corpo["stop_reason"], "end_turn")
        self.assertEqual(corpo["content"], [{"type": "thinking", "thinking": RACIOCINIO, "signature": ""},
                                            {"type": "text", "text": "O arquivo tem 3 linhas."}])
        self.assertNotIn("</think>", json.dumps(corpo))

    def test_raciocinio_vira_bloco_thinking_em_fluxo(self):
        """Em fluxo: bloco 0 `thinking` com `thinking_delta`, depois o `tool_use` ou o `text`, sem `</think>`.

        @return None
        @llmdoc Os blocos abrem e fecham em ordem, com índices crescentes; nenhum `text_delta` traz o raciocínio.
        """
        for resposta, segundo in ((RACIOCINIO_E_CHAMADA, "tool_use"), (RACIOCINIO_E_TEXTO, "text")):
            with self.subTest(segundo=segundo):
                blocos = list(self.mensagens(_contexto(self._corpo(stream=True), _motor_pensando(resposta)))["sse"])
                self.assertTrue(all("</think>" not in bloco for bloco in blocos))
                eventos = [(n, d) for n, d in _ler_sse(blocos) if n.startswith("content_block")]
                self.assertEqual(eventos[0][1], {"type": "content_block_start", "index": 0, "content_block": {
                    "type": "thinking", "thinking": "", "signature": ""}})
                pensado = "".join(d["delta"]["thinking"] for n, d in eventos
                                  if n == "content_block_delta" and d["index"] == 0)
                self.assertEqual(pensado, RACIOCINIO)
                self.assertTrue(all(d["delta"]["type"] == "thinking_delta" for n, d in eventos
                                    if n == "content_block_delta" and d["index"] == 0))
                inicios = [(d["index"], d["content_block"]["type"]) for n, d in eventos if n == "content_block_start"]
                self.assertEqual(inicios, [(0, "thinking"), (1, segundo)])
                self.assertEqual([d["index"] for n, d in eventos if n == "content_block_stop"], [0, 1])
                if segundo == "text":
                    texto = "".join(d["delta"]["text"] for n, d in eventos
                                    if n == "content_block_delta" and d["index"] == 1)
                    self.assertEqual(texto, "O arquivo tem 3 linhas.")

    def test_raciocinio_sem_ferramentas_e_com_chamada_forcada(self):
        """Sem ferramentas, o raciocínio também vira bloco `thinking`; com `tool_choice` forçado, fica fechado no prompt.

        @return None
        @llmdoc Sem `tools`, a separação é a mesma do caminho com ferramentas (`separar_raciocinio`). Na chamada
                forçada não há bloco `thinking`.
        """
        corpo = self.mensagens(_contexto(dict(CORPO, max_tokens=1024), _motor_pensando(RACIOCINIO_E_TEXTO)))["json"]
        self.assertEqual(corpo["content"], [{"type": "thinking", "thinking": RACIOCINIO, "signature": ""},
                                            {"type": "text", "text": "O arquivo tem 3 linhas."}])
        forcado = self._corpo(tool_choice={"type": "tool", "name": "Read"})
        prefixo = "<tool_call>\n<function=Read>\n"
        corpo = self.mensagens(_contexto(forcado, _motor_pensando(CHAMADA_READ[len(prefixo):])))["json"]
        self.assertEqual([b["type"] for b in corpo["content"]], ["tool_use"])


FERRAMENTA_META = {
    "name": "mcp__nucleo__meta_reportar",
    "description": "Meta gerenciada da LidIA: declara, ao fim de cada turno, o estado da meta desta sessão.",
    "input_schema": {"type": "object", "properties": {
        "estado": {"type": "string", "enum": ["frente-pronta", "esperando-evento", "bloqueado", "sucesso", "nada"]},
        "resumo": {"type": "string", "minLength": 1}}, "required": ["estado", "resumo"]},
    "eager_input_streaming": True,
}
"""Ferramenta que o Claude Code 2.1.321 acrescentou por `tool_addition` (`tool_definition`) num transcrito real."""

MENSAGEM_DEFINICAO = {"role": "system", "content": [
    {"type": "text", "text": "The following tools just became available and are ready to use:\n"
                             "mcp__nucleo__meta_reportar"},
    {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": FERRAMENTA_META}},
]}
"""Mensagem `system` na forma vista no transcrito (texto seguido do bloco), com o beta `inline-tools-2026-09-15`."""

MENSAGEM_REFERENCIA = {"role": "system", "content": [
    {"type": "text", "text": "The following tools just became available and are ready to use:\nSubagentHandback"},
    {"type": "tool_addition", "tool": {"type": "tool_reference", "name": "SubagentHandback"}},
]}
"""Mensagem `system` com `tool_reference`, na forma que o Claude Code mandou ao proxy GPT (sem `inline-tools`)."""

FERRAMENTAS_ADIADAS = [
    {"name": "SubagentHandback", "description": "Devolve o controle.", "input_schema": {"type": "object", "properties": {}},
     "defer_loading": True},
    {"name": "DeferredToolPlaceholder", "description": "Reserved placeholder that keeps deferred tool loading active; "
     "never call this tool.", "input_schema": {"type": "object", "properties": {}}, "defer_loading": True},
]
"""Ferramentas `defer_loading` que o Claude Code declara em `tools` (a referida e o marcador)."""


class TesteMudancaDeFerramentasAnthropic(unittest.TestCase):
    """Blocos `tool_addition` em mensagens `system` de `messages`.

    @llmdoc Usa as formas reais dos transcritos do Claude Code 2.1.321: `tool_definition` com o beta
            `inline-tools-2026-09-15` e `tool_reference` sem ele.
    """

    def setUp(self):
        """Registra as rotas num roteador falso.

        @return None
        @llmdoc Executado antes de cada teste.
        """
        rotas = RotasFalsas()
        tradutor.registrar_rotas(rotas)
        self.mensagens = rotas.tabela[("POST", "/v1/messages")]
        self.contagem = rotas.tabela[("POST", "/v1/messages/count_tokens")]

    def _corpo(self, *sistemas, **extra):
        """Corpo com uma mensagem do usuário seguida das mensagens `system` dadas.

        @param sistemas Mensagens `system` acrescentadas depois da do usuário, na ordem.
        @param extra Campos substitutos ou acrescentados (por exemplo, `tools`).
        @return dict Corpo da requisição.
        @llmdoc `tools` padrão é só a ferramenta Read; `max_tokens` folgado para as respostas fixas.
        """
        mensagens = [{"role": "user", "content": [{"type": "text", "text": "Me dá oi?"}]}, *sistemas]
        return dict(CORPO, **{"tools": [FERRAMENTA_READ], "max_tokens": 1024, "messages": mensagens, **extra})

    def _nomes(self, pedido):
        """Nomes das ferramentas de um pedido do motor, na ordem.

        @param pedido Pedido recebido pelo stub.
        @return list[str] Nomes de `ferramentas`.
        @llmdoc Auxiliar de asserção.
        """
        return [ferramenta["function"]["name"] for ferramenta in pedido["ferramentas"]]

    def test_definicao_vira_ferramenta_na_geracao_e_na_contagem(self):
        """`tool_definition` entra depois de `tools`; o texto tardio fica em ordem cronológica em `mensagens`.

        @return None
        @llmdoc Na contagem, a ferramenta nova soma 1 no stub e o texto soma as palavras dele. Sem `tools`, a
                ferramenta adicionada sozinha forma a lista. `sistema` inicial permanece imutável.
        """
        stub = MotorStub()
        resposta = self.mensagens(_contexto(self._corpo(MENSAGEM_DEFINICAO), stub))
        self.assertEqual(resposta["status"], 200, resposta)
        self.assertEqual(self._nomes(stub.ultimo_pedido), ["Read", "mcp__nucleo__meta_reportar"])
        self.assertEqual(stub.ultimo_pedido["ferramentas"][1]["function"],
                         {"name": FERRAMENTA_META["name"], "description": FERRAMENTA_META["description"],
                          "parameters": FERRAMENTA_META["input_schema"]})
        self.assertEqual(stub.ultimo_pedido["sistema"], "Você é útil.")
        self.assertEqual(
            stub.ultimo_pedido["mensagens"],
            [
                {"papel": "user", "conteudo": "Me dá oi?"},
                {"papel": "system", "conteudo": MENSAGEM_DEFINICAO["content"][0]["text"]},
            ],
        )
        contagem_stub = MotorStub()
        com = self.contagem(_contexto(self._corpo(MENSAGEM_DEFINICAO), contagem_stub))["json"]["input_tokens"]
        self.assertEqual([f["function"]["name"] for f in contagem_stub.ultimas_ferramentas],
                         ["Read", "mcp__nucleo__meta_reportar"])
        sem = self.contagem(_contexto(self._corpo(), MotorStub()))["json"]["input_tokens"]
        palavras = len(MENSAGEM_DEFINICAO["content"][0]["text"].split())
        self.assertEqual(com - sem, 1 + palavras)
        sem_tools = MotorStub()
        corpo = self._corpo(MENSAGEM_DEFINICAO)
        del corpo["tools"]
        self.assertEqual(self.mensagens(_contexto(corpo, sem_tools))["status"], 200)
        self.assertEqual(self._nomes(sem_tools.ultimo_pedido), ["mcp__nucleo__meta_reportar"])

    def test_ferramenta_adicionada_pode_ser_chamada(self):
        """O interpretador conhece o schema da ferramenta adicionada: a chamada vira `tool_use`.

        @return None
        @llmdoc Motor simulado com resposta fixa; `tool_choice` específico também aceita o nome adicionado.
        """
        chamada = ("<tool_call>\n<function=mcp__nucleo__meta_reportar>\n<parameter=estado>\nnada\n</parameter>\n"
                   "<parameter=resumo>\nok\n</parameter>\n</function>\n</tool_call>")
        corpo = self.mensagens(_contexto(self._corpo(MENSAGEM_DEFINICAO), _motor_fixo(chamada)))["json"]
        self.assertEqual(corpo["stop_reason"], "tool_use")
        self.assertEqual((corpo["content"][0]["name"], corpo["content"][0]["input"]),
                         ("mcp__nucleo__meta_reportar", {"estado": "nada", "resumo": "ok"}))
        stub = MotorStub()
        escolha = {"type": "tool", "name": "mcp__nucleo__meta_reportar"}
        resposta = self.mensagens(_contexto(self._corpo(MENSAGEM_DEFINICAO, tool_choice=escolha), stub))
        self.assertEqual(resposta["status"], 200, resposta)
        self.assertEqual(stub.ultimo_pedido["escolha_ferramenta"], {"tipo": "especifica", "nome": FERRAMENTA_META["name"]})

    def test_referencia_a_ferramenta_de_tools(self):
        """`tool_reference` a uma ferramenta de `tools` não muda a lista; nome fora de `tools` é 400.

        @return None
        @llmdoc O motor não aplica `defer_loading`, então a referida já está no prompt desde o começo.
        """
        tools = [FERRAMENTA_READ, *FERRAMENTAS_ADIADAS]
        stub = MotorStub()
        resposta = self.mensagens(_contexto(self._corpo(MENSAGEM_REFERENCIA, tools=tools), stub))
        self.assertEqual(resposta["status"], 200, resposta)
        self.assertEqual(self._nomes(stub.ultimo_pedido), ["Read", "SubagentHandback", "DeferredToolPlaceholder"])
        self.assertEqual(stub.ultimo_pedido["sistema"], "Você é útil.")
        self.assertEqual(
            stub.ultimo_pedido["mensagens"],
            [
                {"papel": "user", "conteudo": "Me dá oi?"},
                {"papel": "system", "conteudo": MENSAGEM_REFERENCIA["content"][0]["text"]},
            ],
        )
        for rota in (self.mensagens, self.contagem):
            resposta = rota(_contexto(self._corpo(MENSAGEM_REFERENCIA), MotorStub()))
            self.assertEqual(resposta["status"], 400, resposta)
            self.assertIn("messages.1.content.1.tool.name", resposta["json"]["error"]["message"])

    def test_definicao_repetida(self):
        """A mesma definição em `tools` e no bloco, ou em dois blocos, entra uma vez; outra definição é 400.

        @return None
        @llmdoc O Claude Code já mandou a mesma ferramenta em `tools` e num `tool_addition` do mesmo pedido; a
                comparação ignora `eager_input_streaming`, que não chega ao prompt, e respeita o tipo JSON
                (`{"default": true}` contra `{"default": 1}` é outra definição).
        """
        tools = [FERRAMENTA_READ, {k: v for k, v in FERRAMENTA_META.items() if k != "eager_input_streaming"}]
        for corpo in (self._corpo(MENSAGEM_DEFINICAO, tools=tools),
                      self._corpo(MENSAGEM_DEFINICAO, {"role": "assistant", "content": "oi"},
                                  {"role": "user", "content": "de novo"}, MENSAGEM_DEFINICAO)):
            with self.subTest(corpo=corpo):
                stub = MotorStub()
                resposta = self.mensagens(_contexto(corpo, stub))
                self.assertEqual(resposta["status"], 200, resposta)
                self.assertEqual(self._nomes(stub.ultimo_pedido), ["Read", "mcp__nucleo__meta_reportar"])
        outra = {"role": "system", "content": [{"type": "tool_addition", "tool": {
            "type": "tool_definition", "definition": dict(FERRAMENTA_META, description="Outra descrição.")}}]}
        for rota in (self.mensagens, self.contagem):
            resposta = rota(_contexto(self._corpo(MENSAGEM_DEFINICAO, {"role": "assistant", "content": "oi"},
                                                  {"role": "user", "content": "de novo"}, outra), MotorStub()))
            self.assertEqual(resposta["status"], 400, resposta)
            self.assertIn("messages.4.content.0.tool.definition", resposta["json"]["error"]["message"])
        lida = {"role": "system", "content": [{"type": "tool_addition", "tool": {
            "type": "tool_definition", "definition": dict(FERRAMENTA_READ, description="Outra.")}}]}
        self.assertEqual(self.mensagens(_contexto(self._corpo(lida), MotorStub()))["status"], 400)
        verdadeiro, um = ({"name": "Flag", "input_schema": {"type": "object", "properties": {
            "ativo": {"type": "boolean", "default": valor}}}} for valor in (True, 1))
        tipo_trocado = {"role": "system", "content": [{"type": "tool_addition", "tool": {
            "type": "tool_definition", "definition": um}}]}
        for rota in (self.mensagens, self.contagem):
            resposta = rota(_contexto(self._corpo(tipo_trocado, tools=[FERRAMENTA_READ, verdadeiro]), MotorStub()))
            self.assertEqual(resposta["status"], 400, resposta)
            self.assertIn("'Flag' already exists with a different definition", resposta["json"]["error"]["message"])

    def test_ordem_das_adicoes(self):
        """Adições de mensagens diferentes entram na ordem de `messages`, depois de todas as de `tools`.

        @return None
        @llmdoc Mensagem `system` com duas definições também mantém a ordem dos blocos.
        """
        def adicao(nome):
            return {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": {
                "name": nome, "input_schema": {"type": "object"}}}}

        corpo = self._corpo({"role": "system", "content": [adicao("Zeta"), adicao("Alfa")]},
                            {"role": "assistant", "content": "oi"}, {"role": "user", "content": "e agora?"},
                            {"role": "system", "content": [adicao("Beta")]},
                            tools=[FERRAMENTA_READ, dict(FERRAMENTA_READ, name="Write")])
        stub = MotorStub()
        self.assertEqual(self.mensagens(_contexto(corpo, stub))["status"], 200)
        self.assertEqual(self._nomes(stub.ultimo_pedido), ["Read", "Write", "Zeta", "Alfa", "Beta"])
        self.assertEqual([m["papel"] for m in stub.ultimo_pedido["mensagens"]], ["user", "assistant", "user"])

    def test_adicoes_invalidas(self):
        """Formatos fora do suportado são 400 em /v1/messages e em count_tokens, inclusive com `tool_choice` `none`.

        @return None
        @llmdoc Cobre `tool_removal`, `tool` ausente, referência MCP, definição sem `input_schema`, toolset MCP por
                valor, nome com espaço e definição que não é objeto. O motor não é chamado.
        """
        def sistema(bloco):
            return {"role": "system", "content": [{"type": "text", "text": "x"}, bloco]}

        casos = [
            {"type": "tool_removal", "tool": {"type": "tool_reference", "name": "Read"}},
            {"type": "tool_addition"},
            {"type": "tool_addition", "tool": {"type": "mcp_toolset_reference", "server_name": "calendario"}},
            {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": {"name": "Sem"}}},
            {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": {
                "type": "mcp_toolset", "mcp_server_name": "calendario"}}},
            {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": {
                "name": "Com espaço", "input_schema": {"type": "object"}}}},
            {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": "Read"}},
        ]
        for bloco in casos:
            for extra in ({}, {"tool_choice": {"type": "none"}}):
                with self.subTest(bloco=bloco, extra=extra):
                    stub = MotorStub()
                    resposta = self.mensagens(_contexto(self._corpo(sistema(bloco), **extra), stub))
                    self.assertEqual(resposta["status"], 400, resposta)
                    self.assertEqual(resposta["json"]["error"]["type"], "invalid_request_error")
                    self.assertIn("messages.1.content.1", resposta["json"]["error"]["message"])
                    self.assertIsNone(stub.ultimo_pedido)
                    self.assertEqual(self.contagem(_contexto(self._corpo(sistema(bloco), **extra), stub))["status"], 400)


class ManipuladorTeste(BaseHTTPRequestHandler):
    """Servidor HTTP mínimo que despacha para as rotas do tradutor.

    @llmdoc Só para os testes de fio; o núcleo real fica em `redline.server/nucleo/`.
    """

    rotas = None
    motor = None

    def log_message(self, formato, *argumentos):
        """Silencia o log de acesso.

        @param formato Formato do log.
        @param argumentos Argumentos do log.
        @return None
        @llmdoc Sobrescreve o contrato de BaseHTTPRequestHandler.
        """

    def do_POST(self):
        """Lê o corpo, chama a rota e escreve JSON ou SSE.

        @return None
        @llmdoc Ignora a query string ao procurar a rota (o SDK manda `?beta=true` em alguns casos).
        """
        caminho = self.path.split("?", 1)[0]
        funcao = self.rotas.tabela.get(("POST", caminho))
        tamanho = int(self.headers.get("Content-Length", 0))
        corpo = json.loads(self.rfile.read(tamanho) or b"null")
        if funcao is None:
            resposta = tradutor.resposta_erro("not_found_error", f"rota inexistente: {caminho}")
        else:
            resposta = funcao(_contexto(corpo, self.motor, dict(self.headers)))
        self.send_response(resposta["status"])
        for nome, valor in resposta["cabecalhos"].items():
            self.send_header(nome, valor)
        if "sse" in resposta:
            self.send_header("Connection", "close")
            self.end_headers()
            for bloco in resposta["sse"]:
                self.wfile.write(bloco.encode("utf-8"))
                self.wfile.flush()
            return
        dados = json.dumps(resposta["json"]).encode("utf-8")
        self.send_header("Content-Length", str(len(dados)))
        self.end_headers()
        self.wfile.write(dados)


class TesteFioHTTP(unittest.TestCase):
    """Testes pelo fio HTTP: urllib e, se existir, o SDK oficial.

    @llmdoc Sobe um ThreadingHTTPServer numa porta livre por classe.
    """

    @classmethod
    def setUpClass(cls):
        """Sobe o servidor de teste.

        @return None
        @llmdoc Porta 0 escolhe uma porta livre.
        """
        rotas = RotasFalsas()
        tradutor.registrar_rotas(rotas)
        ManipuladorTeste.rotas = rotas
        ManipuladorTeste.motor = MotorStub()
        cls.servidor = ThreadingHTTPServer(("127.0.0.1", 0), ManipuladorTeste)
        cls.url = f"http://127.0.0.1:{cls.servidor.server_address[1]}"
        threading.Thread(target=cls.servidor.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        """Derruba o servidor de teste.

        @return None
        @llmdoc Fecha o socket.
        """
        cls.servidor.shutdown()
        cls.servidor.server_close()

    def _post(self, caminho, corpo):
        """Faz um POST JSON com os cabeçalhos que o Claude Code manda.

        @param caminho Caminho da rota.
        @param corpo Corpo a serializar.
        @return tuple[int, bytes] Status e corpo bruto.
        @llmdoc Erros HTTP também devolvem o corpo.
        """
        pedido = urllib.request.Request(self.url + caminho, data=json.dumps(corpo).encode("utf-8"), method="POST", headers={
            "Content-Type": "application/json", "anthropic-version": "2023-06-01", "x-api-key": "qualquer",
            "anthropic-beta": "claude-code-20250219",
        })
        try:
            with urllib.request.urlopen(pedido, timeout=10) as resposta:
                return resposta.status, resposta.read()
        except urllib.error.HTTPError as erro:
            return erro.code, erro.read()

    def test_fio_fluxo_e_json(self):
        """O fluxo SSE e a resposta JSON chegam íntegros pelo fio.

        @return None
        @llmdoc Divide o corpo SSE em blocos pela linha vazia.
        """
        status, bruto = self._post("/v1/messages", dict(CORPO, stream=True))
        self.assertEqual(status, 200)
        blocos = [bloco + "\n\n" for bloco in bruto.decode("utf-8").split("\n\n") if bloco]
        nomes = [nome for nome, _ in _ler_sse(blocos)]
        self.assertEqual(nomes[0], "message_start")
        self.assertEqual(nomes[-3:], ["content_block_stop", "message_delta", "message_stop"])
        status, bruto = self._post("/v1/messages/count_tokens", {"model": "claude-haiku-4-5", "messages": CORPO["messages"]})
        self.assertEqual((status, json.loads(bruto)), (200, {"input_tokens": 2}))
        status, bruto = self._post("/v1/messages", dict(CORPO, max_tokens=0))
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(bruto)["error"]["type"], "invalid_request_error")

    def test_sdk_oficial(self):
        """O SDK oficial `anthropic` consome a resposta, o fluxo e o count_tokens.

        @return None
        @llmdoc Pulado com aviso quando o pacote `anthropic` não está instalado.
        """
        try:
            import anthropic
        except ImportError:
            self.skipTest("pacote 'anthropic' ausente neste Python; teste com o SDK oficial pulado")
        cliente = anthropic.Anthropic(base_url=self.url, api_key="qualquer")
        mensagem = cliente.messages.create(**CORPO)
        self.assertEqual(mensagem.content[0].text, "Olá, mundo")
        self.assertEqual(mensagem.stop_reason, "end_turn")
        self.assertEqual(mensagem.usage.cache_read_input_tokens, 40)
        with cliente.messages.stream(**CORPO) as fluxo:
            texto = "".join(fluxo.text_stream)
            final = fluxo.get_final_message()
        self.assertEqual(texto, "Olá, mundo")
        self.assertEqual(final.usage.output_tokens, 2)
        contagem = cliente.messages.count_tokens(model="claude-haiku-4-5", messages=CORPO["messages"])
        self.assertEqual(contagem.input_tokens, 2)


class TesteCompatibilidadeClaudeCodeF4(unittest.TestCase):
    """Regressão F4 para blocos legítimos do Claude Code 2.1.x e protocolo Anthropic Messages.

    @llmdoc Cobre `tool_reference` em `tool_result` (ToolSearch), `search_result` inline, `document` com
            `source.type == 'content'`, bloco `compaction` no assistente e `temperature: null`, garantindo
            aceitação limpa sem 400 indevido e recusa 400 fail-closed para payloads malformados ou SSRF.
    """

    def setUp(self):
        """Registra as rotas Anthropic em roteador de teste.

        @return None
        @llmdoc Executado antes de cada teste.
        """
        rotas = RotasFalsas()
        tradutor.registrar_rotas(rotas)
        self.mensagens = rotas.tabela[("POST", "/v1/messages")]
        self.contagem = rotas.tabela[("POST", "/v1/messages/count_tokens")]

    def test_tool_reference_em_tool_result_e_contagem(self):
        """`tool_reference` em `tool_result` (ToolSearch) é aceito e sanitizado; nome ausente ou em `system` dá 400.

        @return None
        @llmdoc Valida tanto `tool_name` (spec oficial Anthropic) quanto `name`, e garante que `system` não
                aceita `tool_reference` avulso fora de `tool_addition`.
        """
        mensagens = [
            {"role": "user", "content": "Busque a ferramenta WebFetch."},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_ts1", "name": "ToolSearch", "input": {"query": "WebFetch"}},
            ]},
            {"role": "user", "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_ts1",
                    "content": [
                        {"type": "tool_reference", "tool_name": "WebFetch"},
                        {"type": "tool_reference", "name": "mcp__docs__<|image_pad|>"},
                    ],
                },
            ]},
        ]
        stub = MotorStub()
        corpo = dict(CORPO, tools=[FERRAMENTA_READ], messages=mensagens)
        resp = self.mensagens(_contexto(corpo, stub))
        self.assertEqual(resp["status"], 200, resp)
        msg_tool = [m for m in stub.ultimo_pedido["mensagens"] if m["papel"] == "tool"][0]
        self.assertIn("[tool_reference: WebFetch]", msg_tool["conteudo"])
        self.assertIn("[tool_reference: mcp__docs__<\u200b|image_pad|>]", msg_tool["conteudo"])
        self.assertNotIn("<|image_pad|>", msg_tool["conteudo"])
        self.assertEqual(self.contagem(_contexto(corpo, MotorStub()))["status"], 200)

        # `tool_reference` sem nome válido continua 400.
        invalido = dict(CORPO, messages=[
            {"role": "user", "content": "oi"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_ts2", "name": "ToolSearch", "input": {}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_ts2", "content": [{"type": "tool_reference"}]},
            ]},
        ])
        resp_inv = self.mensagens(_contexto(invalido, MotorStub()))
        self.assertEqual(resp_inv["status"], 400, resp_inv)
        self.assertIn("tool_name", resp_inv["json"]["error"]["message"])

        # `system` não aceita bloco avulso `tool_reference`.
        sys_inv = dict(CORPO, system=[{"type": "tool_reference", "tool_name": "Read"}])
        self.assertEqual(self.mensagens(_contexto(sys_inv, MotorStub()))["status"], 400)

    def test_search_result_compaction_document_content_e_temperature_null(self):
        """Aceita `search_result`, `compaction`, `document(source.type=content)` e `temperature: null`.

        @return None
        @llmdoc Verifica proteção SSRF fail-closed para `image` com `source.type == 'url'` dentro de
                `document.source.content` e recusa 400 para `compaction.content` não textual.
        """
        motor_mm = MotorStub()
        motor_mm.suporta_multimodal = True
        img_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aN1sAAAAASUVORK5CYII="
        mensagens = [
            {"role": "user", "content": [
                {"type": "search_result", "title": "Guia", "source": "local://doc",
                 "content": [{"type": "text", "text": "Resumo da busca."}]},
                {"type": "document", "title": "nota.txt", "source": {
                    "type": "content",
                    "content": [
                        {"type": "text", "text": "Conteúdo do documento."},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img_b64}},
                    ],
                }},
            ]},
            {"role": "assistant", "content": [
                {"type": "compaction", "content": "Resumo compactado do contexto anterior."},
                {"type": "tool_use", "id": "toolu_sr1", "name": "Read", "input": {"file_path": "/a"}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_sr1", "content": [
                    {"type": "search_result", "title": "Trecho", "content": [{"type": "text", "text": "Linha 1"}]},
                ]},
            ]},
        ]
        corpo = dict(CORPO, tools=[FERRAMENTA_READ], messages=mensagens, temperature=None)
        resp = self.mensagens(_contexto(corpo, motor_mm))
        self.assertEqual(resp["status"], 200, resp)
        self.assertEqual(motor_mm.ultimo_pedido["temperatura"], tradutor.TEMPERATURA_PADRAO)
        self.assertEqual(len(motor_mm.ultimo_pedido["midias"]), 1)
        self.assertIn("[Search Result: Guia (local://doc)]\nResumo da busca.", motor_mm.ultimo_pedido["mensagens"][0]["conteudo"])
        self.assertIn("[Document: nota.txt]\nConteúdo do documento.", motor_mm.ultimo_pedido["mensagens"][0]["conteudo"])
        self.assertIn("Resumo compactado do contexto anterior.", motor_mm.ultimo_pedido["mensagens"][1]["conteudo"])
        self.assertIn("[Search Result: Trecho]\nLinha 1", motor_mm.ultimo_pedido["mensagens"][2]["conteudo"])

        # SSRF fail-closed continua ativo em imagem dentro de `document.source.content`.
        ssrf = dict(CORPO, messages=[{"role": "user", "content": [
            {"type": "document", "source": {"type": "content", "content": [
                {"type": "image", "source": {"type": "url", "url": "http://169.254.169.254/latest"}},
            ]}},
        ]}])
        resp_ssrf = self.mensagens(_contexto(ssrf, motor_mm))
        self.assertEqual(resp_ssrf["status"], 400, resp_ssrf)
        self.assertIn("SSRF", resp_ssrf["json"]["error"]["message"])

        # `compaction` com content inválido (não string/null) continua 400.
        comp_inv = dict(CORPO, messages=[
            {"role": "user", "content": "oi"},
            {"role": "assistant", "content": [{"type": "compaction", "content": 123}]},
        ])
        self.assertEqual(self.mensagens(_contexto(comp_inv, MotorStub()))["status"], 400)

    def test_value_error_motor_conferencia_e_contagem_vira_400(self):
        """`ValueError` do motor em `conferir_pedido` e `contar_tokens` devolve 400 `invalid_request_error` (A14).

        @return None
        @llmdoc Alinha `conferir_no_motor` e `tratar_contagem` ao contrato da fila, zerando 500 espúrio em entrada inválida.
        """
        class _MotorValueError(MotorStub):
            def conferir_pedido(self, pedido):
                raise ValueError("variavel de template invalida")

            def contar_tokens(self, mensagens, sistema=None, ferramentas=None, escolha_ferramenta=None, variaveis_template=None, midias=None):
                raise ValueError("historico invalido para contagem")

        motor_ve = _MotorValueError()
        resp_msg = self.mensagens(_contexto(dict(CORPO), motor_ve))
        self.assertEqual(resp_msg["status"], 400)
        self.assertEqual(resp_msg["json"]["error"]["type"], "invalid_request_error")

        resp_cnt = self.contagem(_contexto({"model": "claude-haiku-4-5", "messages": CORPO["messages"]}, motor_ve))
        self.assertEqual(resp_cnt["status"], 400)
        self.assertEqual(resp_cnt["json"]["error"]["type"], "invalid_request_error")

    def test_top_p_e_top_k_padroes_overrides_e_recusas_400(self):
        """Valida padrões Qwen por modo (`top_p=0.80`/`0.95`, `top_k=20`), overrides explícitos e recusas 400 (A7).

        @return None
        @llmdoc Confere o padrão Non-thinking (`top_p=0.80, top_k=20`), o padrão Thinking (`top_p=0.95, top_k=20`)
                e a recusa fail-closed de bool, NaN/Inf, negativo, >1 e float em `top_k`.
        """
        motor = MotorStub()
        ok_padrao = self.mensagens(_contexto(dict(CORPO), motor))
        self.assertEqual(ok_padrao["status"], 200)
        self.assertEqual(motor.ultimo_pedido["top_p"], 0.80)
        self.assertEqual(motor.ultimo_pedido["top_k"], 20)

        ok_thinking = self.mensagens(
            _contexto(dict(CORPO, thinking={"type": "enabled", "budget_tokens": 1024}), motor)
        )
        self.assertEqual(ok_thinking["status"], 200)
        self.assertEqual(motor.ultimo_pedido["top_p"], 0.95)
        self.assertEqual(motor.ultimo_pedido["top_k"], 20)

        ok_ov = self.mensagens(_contexto(dict(CORPO, top_p=0.8, top_k=40), motor))
        self.assertEqual(ok_ov["status"], 200)
        self.assertEqual(motor.ultimo_pedido["top_p"], 0.8)
        self.assertEqual(motor.ultimo_pedido["top_k"], 40)

        ok_zero = self.mensagens(_contexto(dict(CORPO, top_p=0.0, top_k=0), motor))
        self.assertEqual(ok_zero["status"], 200)
        self.assertEqual(motor.ultimo_pedido["top_p"], 0.0)
        self.assertEqual(motor.ultimo_pedido["top_k"], 0)

        for invalido in (
            dict(CORPO, top_p=True),
            dict(CORPO, top_p=float("nan")),
            dict(CORPO, top_p=float("inf")),
            dict(CORPO, top_p=-0.1),
            dict(CORPO, top_p=1.5),
            dict(CORPO, top_k=True),
            dict(CORPO, top_k=-1),
            dict(CORPO, top_k=20.0),
            dict(CORPO, temperature=float("nan")),
        ):
            with self.subTest(invalido=invalido):
                resp = self.mensagens(_contexto(invalido, MotorStub()))
                self.assertEqual(resp["status"], 400)
                self.assertEqual(resp["json"]["error"]["type"], "invalid_request_error")


if __name__ == "__main__":
    unittest.main()
