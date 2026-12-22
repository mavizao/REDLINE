"""Testes do tradutor OpenAI (`redline.server/tradutores/openai.py`).

Responsabilidades:
- conferir a tradução de `messages` e dos parâmetros para o pedido do motor;
- conferir as respostas com e sem fluxo de Chat Completions e Completions legado;
- conferir `/v1/models`, `/health` e o formato de erro;
- conferir a recusa prévia (`conferir_pedido`) como 400 JSON também em fluxo, com e sem `tools`, o `code` por
  motivo de recusa e o raciocínio em `reasoning_content` também sem ferramentas;
- conferir o controle do raciocínio: `reasoning_effort` no vocabulário da OpenAI (`none` desliga), `enable_thinking`
  e `chat_template_kwargs` viram `variaveis_template`, combinações contraditórias saem 400 antes do SSE e `none`
  tira o `reasoning_content` e convive com a chamada forçada;
- conferir a chamada de função com o motor simulado (`resposta_fixa`): `tool_calls` com e sem fluxo,
  `finish_reason: tool_calls`, `content` nulo, duas chamadas, queda para texto, `tool_choice`
  `none`/`auto`/`required`/função nomeada, `tools` validado com `none`, `parallel_tool_calls: false`,
  argumentos não finitos, separação do `content` em volta da chamada e o histórico estruturado de ida e volta;
- quando o pacote `openai` existir, conferir a compatibilidade com o SDK oficial
  por um servidor HTTP mínimo montado só para o teste (pulado com aviso se faltar).

Usa um motor stub próprio para os casos de tradução e o motor simulado para a chamada de função.

@package testes
@llmdoc Testes unitários do tradutor OpenAI com motor stub, motor simulado e roteador falso.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from redline.server.backend.base import PedidoInvalido  # noqa: E402
from redline.server.backend.mock import MotorSimulado  # noqa: E402
from redline.server.translators import openai as tradutor  # noqa: E402


class MotorStub:
    """Motor falso que devolve eventos fixos e guarda o último pedido.

    @llmdoc Segue a interface `Motor` do contrato; `eventos_extra` permite simular erro.
    """

    def __init__(self, deltas=("Olá", ", mundo"), motivo="fim_turno", erro=None, sem_fim=False, raciocinio=(),
                 recusa_previa=None):
        """Configura a resposta do stub.

        @param deltas Pedaços de texto a emitir; um item dict é emitido como evento pronto (por exemplo, `chamada`).
        @param motivo Motivo do evento `fim`.
        @param erro Mensagem de evento `erro` emitido depois do primeiro delta, ou None.
        @param sem_fim Se True, termina sem evento `fim`.
        @param raciocinio Pedaços emitidos como eventos `raciocinio`, antes dos de texto.
        @param recusa_previa `PedidoInvalido` levantado por `conferir_pedido`, ou None para aceitar.
        @return None
        @llmdoc Construtor do stub.
        """
        self.deltas = deltas
        self.motivo = motivo
        self.erro = erro
        self.sem_fim = sem_fim
        self.raciocinio = raciocinio
        self.recusa_previa = recusa_previa
        self.ultimo_pedido = None
        self.geracoes = 0

    def conferir_pedido(self, pedido):
        """Aceita o pedido ou levanta a recusa configurada.

        @param pedido Pedido no formato do motor.
        @return None
        @throws PedidoInvalido `recusa_previa`, quando configurada.
        @llmdoc Imita a conferência prévia do motor, chamada pelo tradutor antes de abrir a resposta.
        """
        if self.recusa_previa is not None:
            raise self.recusa_previa

    def gerar(self, pedido):
        """Emite os eventos configurados.

        @param pedido Pedido no formato do motor.
        @return Iterador de eventos.
        @llmdoc Guarda o pedido em `ultimo_pedido` para as asserções e conta as gerações em `geracoes`.
        """
        self.ultimo_pedido = pedido
        self.geracoes += 1
        yield {"tipo": "inicio", "id": pedido["id"], "tokens_prompt": 12, "tokens_reaproveitados": 5}
        yield {"tipo": "fase", "fase": "lendo", "progresso": 1.0}
        yield {"tipo": "fase", "fase": "gerando"}
        for delta in self.raciocinio:
            yield {"tipo": "raciocinio", "delta": delta}
        for indice, delta in enumerate(self.deltas):
            yield delta if isinstance(delta, dict) else {"tipo": "texto", "delta": delta}
            if self.erro and indice == 0:
                yield {"tipo": "erro", "mensagem": self.erro}
                return
        if not self.sem_fim:
            yield {"tipo": "fim", "motivo": self.motivo, "tokens_saida": 3, "metricas": {}}

    def estado(self):
        """Estado fixo de motor ocioso.

        @return Dicionário de estado do contrato.
        @llmdoc Usado por `/health`.
        """
        return {"state": "ocioso", "queue": 0, "context_used": 0, "max_context": 131072, "model": "redline"}

    def contar_tokens(self, mensagens, sistema="", ferramentas=None, escolha_ferramenta=None,
                      variaveis_template=None):
        """Contagem falsa de tokens.

        @param mensagens Mensagens do motor.
        @param sistema Texto de sistema.
        @param ferramentas Lista `ferramentas` do contrato, ou None.
        @param escolha_ferramenta `escolha_ferramenta` do contrato, ou None.
        @param variaveis_template `variaveis_template` do contrato, ou None.
        @return Número de mensagens.
        @llmdoc Não usada pelo tradutor OpenAI; existe para cumprir a interface.
        """
        return len(mensagens)


class RotasFalsas:
    """Roteador falso que guarda as rotas registradas.

    @llmdoc Imita `nucleo.rotas.registrar`.
    """

    def __init__(self):
        """Inicia o mapa vazio.

        @return None
        @llmdoc Mapa `(metodo, caminho) -> funcao`.
        """
        self.mapa = {}

    def registrar(self, metodo, caminho, funcao):
        """Guarda uma rota.

        @param metodo Método HTTP.
        @param caminho Caminho da rota.
        @param funcao Manipulador.
        @return None
        @llmdoc Mesmo contrato do núcleo.
        """
        self.mapa[(metodo, caminho)] = funcao


def _chamar(rotas, metodo, caminho, corpo=None, motor=None):
    """Chama uma rota registrada com um contexto mínimo.

    @param rotas Roteador falso.
    @param metodo Método HTTP.
    @param caminho Caminho.
    @param corpo Corpo JSON.
    @param motor Motor (stub padrão se None).
    @return `Resposta` do manipulador.
    @llmdoc Monta o `contexto` do contrato.
    """
    contexto = {"corpo": corpo, "cabecalhos": {}, "consulta": {}, "motor": motor or MotorStub(), "registro": None}
    return rotas.mapa[(metodo, caminho)](contexto)


def _blocos(resposta):
    """Lê os blocos SSE de uma resposta em fluxo.

    @param resposta `Resposta` com `sse`.
    @return Lista com o JSON de cada bloco (ou a string `[DONE]`).
    @llmdoc Confere também que cada bloco termina em linha vazia.
    """
    saida = []
    for bloco in resposta["sse"]:
        assert bloco.startswith("data: ") and bloco.endswith("\n\n"), bloco
        dado = bloco[len("data: "):-2]
        saida.append(dado if dado == "[DONE]" else json.loads(dado))
    return saida


FERRAMENTAS = [{"type": "function", "function": {
    "name": "ler", "description": "Lê um arquivo", "strict": True,
    "parameters": {"type": "object", "properties": {
        "caminho": {"type": "string"}, "linhas": {"type": "integer"}, "exato": {"type": "boolean"},
        "filtros": {"type": "object"}, "colunas": {"type": "array"}, "escala": {"type": "number"}}}}}]
CHAMADA_LER = ("<tool_call>\n<function=ler>\n<parameter=caminho>\n/tmp/a.txt\n</parameter>\n"
               "<parameter=linhas>\n10\n</parameter>\n</function>\n</tool_call>")
CHAMADA_TIPOS = ("<tool_call>\n<function=ler>\n<parameter=caminho>\n123\n</parameter>\n"
                 "<parameter=exato>\ntrue\n</parameter>\n<parameter=filtros>\n{\"a\": [1, 2]}\n</parameter>\n"
                 "<parameter=colunas>\n[\"x\", \"y\"]\n</parameter>\n<parameter=escala>\n1.5\n</parameter>\n"
                 "</function>\n</tool_call>")
RACIOCINIO = "Need call ler with caminho /tmp/a.txt. Then answer in Portuguese."
RACIOCINIO_E_CHAMADA = RACIOCINIO + "\n</think>\n\n" + CHAMADA_LER
RACIOCINIO_E_TEXTO = RACIOCINIO + "\n</think>\n\nO arquivo tem 3 linhas."


class TestTradutorOpenAI(unittest.TestCase):
    """Testes unitários do tradutor.

    @llmdoc Cobre tradução, respostas, fluxo e erros.
    """

    def setUp(self):
        """Registra as rotas num roteador falso.

        @return None
        @llmdoc Executado antes de cada teste.
        """
        self.rotas = RotasFalsas()
        tradutor.registrar_rotas(self.rotas)

    def test_rotas_registradas(self):
        """As quatro rotas do módulo são registradas.

        @return None
        @llmdoc Confere método e caminho.
        """
        self.assertEqual(set(self.rotas.mapa), {("POST", "/v1/chat/completions"), ("POST", "/v1/completions"),
                                                ("GET", "/v1/models"), ("GET", "/health")})

    def test_traducao_de_mensagens_e_parametros(self):
        """Papéis, partes de texto, ferramentas e parâmetros chegam certos ao motor.

        @return None
        @llmdoc `max_completion_tokens` vence `max_tokens`; `stop` string vira lista.
        """
        motor = MotorStub()
        corpo = {"model": "qualquer", "messages": [
            {"role": "system", "content": "S1"},
            {"role": "developer", "content": [{"type": "text", "text": "S2"}]},
            {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
            {"role": "assistant", "content": None,
             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "42"},
            {"role": "user", "content": "e então?"}],
            "max_tokens": 10, "max_completion_tokens": 20, "temperature": 0, "stop": "FIM",
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}],
            "tool_choice": "auto", "user": "u", "seed": 7, "n": 1}
        resposta = _chamar(self.rotas, "POST", "/v1/chat/completions", corpo, motor)
        self.assertEqual(resposta["status"], 200, resposta)
        pedido = motor.ultimo_pedido
        self.assertEqual(pedido["sistema"], "S1\n\nS2")
        self.assertEqual(pedido["mensagens"], [
            {"papel": "user", "conteudo": "ab"},
            {"papel": "assistant", "conteudo": "", "chamadas": [{"id": "c1", "nome": "f", "argumentos": {}}]},
            {"papel": "tool", "conteudo": "42", "id_chamada": "c1"},
            {"papel": "user", "conteudo": "e então?"}])
        self.assertEqual(pedido["ferramentas"], [{"type": "function", "function": {"name": "f", "parameters": {}}}])
        self.assertNotIn("escolha_ferramenta", pedido)
        self.assertEqual(pedido["max_tokens"], 20)
        self.assertEqual(pedido["temperatura"], 0.0)
        self.assertEqual(pedido["parar"], ["FIM"])
        self.assertEqual(pedido["modelo"], "Qwen3.8-Flash-Next")

    def test_system_e_developer_tardios_em_ordem_cronologica(self):
        """Mensagens `system`/`developer` tardias ficam em `mensagens` sem mutar `sistema` inicial.

        @return None
        @llmdoc Preserva `system`/`developer` iniciais em `sistema`, mantém os tardios em posição cronológica com
                `papel="system"` sem fundir mensagens `user` adjacentes e descarta `system` tardio vazio.
        """
        motor = MotorStub()
        corpo = {
            "model": "qualquer",
            "messages": [
                {"role": "system", "content": "S0"},
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": "a1"},
                {"role": "system", "content": "   "},
                {"role": "system", "content": "Regra tardia 1"},
                {"role": "developer", "content": [{"type": "text", "text": "Regra tardia 2"}]},
                {"role": "user", "content": "u2"},
            ],
        }
        resposta = _chamar(self.rotas, "POST", "/v1/chat/completions", corpo, motor)
        self.assertEqual(resposta["status"], 200, resposta)
        pedido = motor.ultimo_pedido
        self.assertEqual(pedido["sistema"], "S0")
        self.assertEqual(
            pedido["mensagens"],
            [
                {"papel": "user", "conteudo": "u1"},
                {"papel": "assistant", "conteudo": "a1"},
                {"papel": "system", "conteudo": "Regra tardia 1"},
                {"papel": "system", "conteudo": "Regra tardia 2"},
                {"papel": "user", "conteudo": "u2"},
            ],
        )

    def test_chat_sem_fluxo(self):
        """Resposta `chat.completion` com mensagem, motivo e uso.

        @return None
        @llmdoc `cached_tokens` vem de `tokens_reaproveitados`.
        """
        resposta = _chamar(self.rotas, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "oi"}]})
        corpo = resposta["json"]
        self.assertEqual(corpo["object"], "chat.completion")
        self.assertTrue(corpo["id"].startswith("chatcmpl-"))
        self.assertEqual(corpo["choices"][0]["message"], {"role": "assistant", "content": "Olá, mundo", "refusal": None})
        self.assertEqual(corpo["choices"][0]["finish_reason"], "stop")
        self.assertEqual(corpo["usage"], {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15,
                                          "prompt_tokens_details": {"cached_tokens": 5}})

    def test_finish_reason_length(self):
        """Motivo `max_tokens` do motor vira `length`.

        @return None
        @llmdoc Tradução de motivo.
        """
        resposta = _chamar(self.rotas, "POST", "/v1/chat/completions",
                           {"messages": [{"role": "user", "content": "oi"}]}, MotorStub(motivo="max_tokens"))
        self.assertEqual(resposta["json"]["choices"][0]["finish_reason"], "length")

    def test_chat_em_fluxo_com_uso(self):
        """Ordem dos chunks: papel, conteúdo, motivo, uso e `[DONE]`.

        @return None
        @llmdoc Com `include_usage`, os chunks comuns trazem `usage: null`.
        """
        resposta = _chamar(self.rotas, "POST", "/v1/chat/completions",
                           {"messages": [{"role": "user", "content": "oi"}], "stream": True,
                            "stream_options": {"include_usage": True}})
        blocos = _blocos(resposta)
        self.assertEqual(blocos[-1], "[DONE]")
        chunks = blocos[:-1]
        self.assertTrue(all(c["object"] == "chat.completion.chunk" for c in chunks))
        self.assertEqual(chunks[0]["choices"][0]["delta"]["role"], "assistant")
        self.assertEqual("".join(c["choices"][0]["delta"].get("content", "") for c in chunks[:-1]), "Olá, mundo")
        self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "stop")
        self.assertIsNone(chunks[-2]["usage"])
        self.assertEqual(chunks[-1]["choices"], [])
        self.assertEqual(chunks[-1]["usage"]["total_tokens"], 15)
        self.assertEqual(len({c["id"] for c in chunks}), 1)

    def test_chat_em_fluxo_sem_uso(self):
        """Sem `include_usage` não há chunk de uso nem campo `usage`.

        @return None
        @llmdoc Último chunk antes de `[DONE]` é o do motivo.
        """
        blocos = _blocos(_chamar(self.rotas, "POST", "/v1/chat/completions",
                                 {"messages": [{"role": "user", "content": "oi"}], "stream": True}))
        self.assertEqual(blocos[-2]["choices"][0]["finish_reason"], "stop")
        self.assertNotIn("usage", blocos[-2])

    def test_erro_do_motor(self):
        """Evento `erro` vira 500 fora de fluxo e bloco de erro sem `[DONE]` em fluxo.

        @return None
        @llmdoc Também cobre motor que termina sem `fim`.
        """
        corpo = {"messages": [{"role": "user", "content": "oi"}]}
        resposta = _chamar(self.rotas, "POST", "/v1/chat/completions", corpo, MotorStub(erro="pane"))
        self.assertEqual(resposta["status"], 500)
        self.assertEqual(resposta["json"]["error"]["type"], "server_error")
        self.assertIn("pane", resposta["json"]["error"]["message"])
        resposta = _chamar(self.rotas, "POST", "/v1/chat/completions", corpo, MotorStub(sem_fim=True))
        self.assertEqual(resposta["status"], 500)
        blocos = _blocos(_chamar(self.rotas, "POST", "/v1/chat/completions", dict(corpo, stream=True), MotorStub(erro="pane")))
        self.assertIn("error", blocos[-1])
        self.assertNotIn("[DONE]", blocos)

    def test_recusa_do_motor_vira_400(self):
        """Erro com `pedido_invalido` (recusa antes da troca) vira 400 `invalid_request_error` com o `code` da recusa.

        @return None
        @llmdoc `max_tokens` acima da saída máxima vira `invalid_value`; contexto excedido vira
            `context_length_exceeded`; recusa limpa do motor vira `engine_refused_request`; recusa sem motivo
            conhecido é falha do motor (500).
        """
        class MotorRecusa(MotorStub):
            def __init__(self, recusa):
                """Guarda o motivo da recusa.

                @param recusa Valor do campo `recusa` do evento.
                @return None
                @llmdoc Construtor do stub.
                """
                super().__init__()
                self.recusa = recusa

            def gerar(self, pedido):
                """Recusa o pedido sem `inicio`.

                @param pedido Pedido no formato do motor.
                @return Iterador com só o evento `erro` com `pedido_invalido`.
                @llmdoc Mesmo evento do MotorReal para PedidoInvalido.
                """
                yield {"tipo": "erro", "mensagem": "request refused", "pedido_invalido": True,
                       "recusa": self.recusa}

        corpo = {"messages": [{"role": "user", "content": "oi"}]}
        for recusa, codigo in (("saida_excedida", "invalid_value"),
                               ("contexto_excedido", "context_length_exceeded"),
                               ("recusa_motor", "engine_refused_request")):
            resposta = _chamar(self.rotas, "POST", "/v1/chat/completions", corpo, MotorRecusa(recusa))
            self.assertEqual(resposta["status"], 400)
            self.assertEqual(resposta["json"]["error"]["type"], "invalid_request_error")
            self.assertEqual(resposta["json"]["error"]["code"], codigo)
            self.assertEqual(resposta["json"]["error"]["message"], "Request refused by the engine: request refused")
        resposta = _chamar(self.rotas, "POST", "/v1/chat/completions", corpo, MotorRecusa("outra"))
        self.assertEqual(resposta["status"], 500)
        self.assertEqual(resposta["json"]["error"]["code"], "engine_error")

    def test_recusa_previa_vira_400_json_fora_e_em_fluxo(self):
        """`PedidoInvalido` da conferência prévia vira 400 JSON também com `stream: true`, nas duas rotas.

        @return None
        @llmdoc A resposta não abre SSE e o motor não gera nada, no chat com e sem `tools` e no legado; o `code`
            segue o motivo da recusa.
        """
        mensagens = [{"role": "user", "content": "oi"}]
        for caminho, corpo in (("/v1/chat/completions", {"messages": mensagens}),
                               ("/v1/chat/completions", {"messages": mensagens, "tools": FERRAMENTAS}),
                               ("/v1/completions", {"prompt": "oi"})):
            for fluxo in (False, True):
                with self.subTest(caminho=caminho, ferramentas="tools" in corpo, fluxo=fluxo):
                    motor = MotorStub(recusa_previa=PedidoInvalido("contexto_excedido", "não cabe"))
                    resposta = _chamar(self.rotas, "POST", caminho, dict(corpo, stream=fluxo), motor)
                    self.assertEqual(resposta["status"], 400)
                    self.assertNotIn("sse", resposta)
                    self.assertEqual(resposta["json"]["error"]["type"], "invalid_request_error")
                    self.assertEqual(resposta["json"]["error"]["code"], "context_length_exceeded")
                    self.assertIn("não cabe", resposta["json"]["error"]["message"])
                    self.assertEqual(motor.geracoes, 0)

    def test_raciocinio_vira_reasoning_content(self):
        """Eventos `raciocinio` viram `reasoning_content`, separado de `content`, com e sem fluxo e no legado.

        @return None
        @llmdoc Sem raciocínio, a mensagem não ganha o campo; em fluxo, os deltas de raciocínio vêm antes dos de texto.
        """
        motor = MotorStub(raciocinio=("Pensando", " bem."), deltas=("Olá",))
        corpo = {"messages": [{"role": "user", "content": "oi"}]}
        mensagem = _chamar(self.rotas, "POST", "/v1/chat/completions", corpo, motor)["json"]["choices"][0]["message"]
        self.assertEqual(mensagem, {"role": "assistant", "content": "Olá", "reasoning_content": "Pensando bem.",
                                    "refusal": None})
        chunks = _blocos(_chamar(self.rotas, "POST", "/v1/chat/completions", dict(corpo, stream=True), motor))[:-1]
        deltas = [c["choices"][0]["delta"] for c in chunks]
        self.assertEqual("".join(d.get("reasoning_content", "") for d in deltas), "Pensando bem.")
        self.assertEqual("".join(d.get("content", "") for d in deltas), "Olá")
        primeiro_texto = next(i for i, d in enumerate(deltas) if d.get("content"))
        self.assertTrue(all("reasoning_content" not in d for d in deltas[primeiro_texto:]))
        escolha = _chamar(self.rotas, "POST", "/v1/completions", {"prompt": "x"}, motor)["json"]["choices"][0]
        self.assertEqual((escolha["text"], escolha["reasoning_content"]), ("Olá", "Pensando bem."))
        blocos = _blocos(_chamar(self.rotas, "POST", "/v1/completions", {"prompt": "x", "stream": True}, motor))[:-1]
        self.assertEqual("".join(b["choices"][0].get("reasoning_content", "") for b in blocos), "Pensando bem.")
        self.assertEqual("".join(b["choices"][0]["text"] for b in blocos), "Olá")
        sem = _chamar(self.rotas, "POST", "/v1/chat/completions", corpo, MotorStub())["json"]["choices"][0]["message"]
        self.assertNotIn("reasoning_content", sem)

    def test_controle_do_raciocinio_vira_variaveis_template(self):
        """`reasoning_effort` da OpenAI, `enable_thinking` e `chat_template_kwargs` chegam ao motor como variáveis.

        @return None
        @llmdoc `none` desliga (`enable_thinking` falso, sem esforço); `minimal` vira `low` e `high` vira `xhigh`; sem
                nenhum campo, o pedido vai sem `variaveis_template` (padrão do servidor), e `chat_template_kwargs`
                nulo vale ausente. Todo esforço traduzido
                precisa existir no template (`ESFORCOS_RACIOCINIO`). Em fluxo, o mesmo pedido chega ao motor.
        """
        from redline.server.backend.reasoning import ESFORCOS_RACIOCINIO

        self.assertTrue({v for v in tradutor.ESFORCOS_OPENAI.values() if v is not None} <= set(ESFORCOS_RACIOCINIO))
        base = [{"role": "user", "content": "oi"}]
        casos = [
            ({}, None),
            ({"reasoning_effort": "none"}, {"enable_thinking": False}),
            ({"reasoning_effort": "none", "enable_thinking": False}, {"enable_thinking": False}),
            ({"reasoning_effort": "minimal"}, {"reasoning_effort": "low"}),
            ({"reasoning_effort": "medium"}, {"reasoning_effort": "medium"}),
            ({"reasoning_effort": "high"}, {"reasoning_effort": "xhigh"}),
            ({"reasoning_effort": "xhigh"}, {"reasoning_effort": "xhigh"}),
            ({"enable_thinking": False}, {"enable_thinking": False}),
            ({"enable_thinking": True, "reasoning_effort": "low"}, {"enable_thinking": True, "reasoning_effort": "low"}),
            ({"chat_template_kwargs": {"enable_thinking": False}}, {"enable_thinking": False}),
            ({"chat_template_kwargs": {"reasoning_effort": "xhigh"}, "reasoning_effort": "high"},
             {"reasoning_effort": "xhigh"}),
            ({"chat_template_kwargs": {}}, None),
            ({"chat_template_kwargs": None}, None),
            ({"chat_template_kwargs": None, "reasoning_effort": "none"}, {"enable_thinking": False}),
        ]
        for extra, esperado in casos:
            for fluxo in (False, True):
                with self.subTest(extra=extra, fluxo=fluxo):
                    motor = MotorStub()
                    resposta = _chamar(self.rotas, "POST", "/v1/chat/completions",
                                       dict(extra, messages=base, stream=fluxo), motor)
                    self.assertEqual(resposta["status"], 200, resposta)
                    if fluxo:
                        _blocos(resposta)
                    self.assertEqual(motor.ultimo_pedido.get("variaveis_template"), esperado)

    def test_controle_do_raciocinio_invalido_vira_400(self):
        """Valores fora do contrato e combinações contraditórias saem como 400 sem chegar ao motor, também em fluxo.

        @return None
        @llmdoc `chat_template_kwargs` só aceita os valores crus do template e as duas chaves conhecidas; a mesma chave
                no corpo e em `chat_template_kwargs` precisa concordar.
        """
        base = [{"role": "user", "content": "oi"}]
        casos = [
            ({"reasoning_effort": "maximo"}, "reasoning_effort"),
            ({"reasoning_effort": "none", "enable_thinking": True}, "reasoning_effort"),
            ({"reasoning_effort": "low", "enable_thinking": False}, "reasoning_effort"),
            ({"enable_thinking": "nao"}, "enable_thinking"),
            ({"chat_template_kwargs": []}, "chat_template_kwargs"),
            ({"chat_template_kwargs": {"preserve_thinking": False}}, "chat_template_kwargs.preserve_thinking"),
            ({"chat_template_kwargs": {"reasoning_effort": "high"}}, "chat_template_kwargs.reasoning_effort"),
            ({"chat_template_kwargs": {"enable_thinking": True}, "enable_thinking": False},
             "chat_template_kwargs.enable_thinking"),
            ({"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "none"},
             "chat_template_kwargs.enable_thinking"),
            ({"chat_template_kwargs": {"reasoning_effort": "low"}, "enable_thinking": False}, "reasoning_effort"),
        ]
        for extra, parametro in casos:
            for fluxo in (False, True):
                with self.subTest(extra=extra, fluxo=fluxo):
                    motor = MotorStub()
                    resposta = _chamar(self.rotas, "POST", "/v1/chat/completions",
                                       dict(extra, messages=base, stream=fluxo), motor)
                    self.assertEqual(resposta["status"], 400, resposta)
                    self.assertNotIn("sse", resposta)
                    self.assertEqual(resposta["json"]["error"]["param"], parametro)
                    self.assertEqual(motor.geracoes, 0)

    def test_max_tokens_ausente_fica_com_o_motor(self):
        """Sem `max_tokens` nem `max_completion_tokens`, o pedido vai ao motor sem `max_tokens`.

        @return None
        @llmdoc O motor aplica `orcamento_saida` (teto padrão limitado ao contexto livre).
        """
        motor = MotorStub()
        resposta = _chamar(self.rotas, "POST", "/v1/chat/completions",
                           {"messages": [{"role": "user", "content": "oi"}]}, motor)
        self.assertEqual(resposta["status"], 200, resposta)
        self.assertNotIn("max_tokens", motor.ultimo_pedido)
        self.assertEqual(motor.ultimo_pedido["temperatura"], 0.7)
        self.assertEqual(motor.ultimo_pedido["top_p"], 0.80)
        self.assertEqual(motor.ultimo_pedido["top_k"], 20)
        self.assertEqual(motor.ultimo_pedido["presence_penalty"], 1.5)

        resposta_ov = _chamar(
            self.rotas, "POST", "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "oi"}], "top_p": 0.85, "top_k": 40},
            motor,
        )
        self.assertEqual(resposta_ov["status"], 200, resposta_ov)
        self.assertEqual(motor.ultimo_pedido["top_p"], 0.85)
        self.assertEqual(motor.ultimo_pedido["top_k"], 40)

    def test_erros_de_validacao(self):
        """Parâmetros inválidos saem como 400 no formato da OpenAI.

        @return None
        @llmdoc Cada caso confere `param` e a presença de `message`, `type` e `code`.
        """
        base = [{"role": "user", "content": "oi"}]
        casos = [
            (None, None),
            ({"messages": []}, "messages"),
            ({"messages": [{"role": "robo", "content": "x"}]}, "messages[0].role"),
            ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]},
             "messages[0].content[0]"),
            ({"messages": base, "n": 2}, "n"),
            ({"messages": base, "max_tokens": 0}, "max_tokens"),
            ({"messages": base, "temperature": 3}, "temperature"),
            ({"messages": base, "temperature": float("nan")}, "temperature"),
            ({"messages": base, "top_p": True}, "top_p"),
            ({"messages": base, "top_p": float("nan")}, "top_p"),
            ({"messages": base, "top_p": float("inf")}, "top_p"),
            ({"messages": base, "top_p": 1.2}, "top_p"),
            ({"messages": base, "top_p": -0.1}, "top_p"),
            ({"messages": base, "top_k": True}, "top_k"),
            ({"messages": base, "top_k": -1}, "top_k"),
            ({"messages": base, "top_k": 20.0}, "top_k"),
            ({"messages": base, "stop": ["a", "b", "c", "d", "e"]}, "stop"),
            ({"messages": base, "stop": 5}, "stop"),
            ({"messages": base, "stream": "sim"}, "stream"),
            ({"messages": base, "tools": [{"type": "web"}]}, "tools[0]"),
            ({"messages": base, "tool_choice": "required"}, "tool_choice"),
            ({"messages": base, "tools": FERRAMENTAS, "tool_choice": {"type": "function", "function": {"name": "x"}}},
             "tool_choice"),
            ({"messages": base, "tools": FERRAMENTAS, "tool_choice": "talvez"}, "tool_choice"),
            ({"messages": base, "tools": [{"type": "function", "function": {"name": "a b"}}]}, "tools"),
            ({"messages": base, "tools": FERRAMENTAS, "tool_choice": "required", "reasoning_effort": "low"},
             "tool_choice"),
            ({"messages": [{"role": "user", "content": "oi"}, {"role": "tool", "tool_call_id": "c9", "content": "r"}]},
             "messages"),
            ({"messages": [{"role": "user", "content": "oi"}, {"role": "assistant", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "ler", "arguments": "[1]"}}]}]},
             "messages[1].tool_calls[0].function.arguments"),
            ({"messages": base, "stream": True, "n": 3}, "n"),
        ]
        for corpo, parametro in casos:
            with self.subTest(corpo=corpo):
                resposta = _chamar(self.rotas, "POST", "/v1/chat/completions", corpo)
                self.assertEqual(resposta["status"], 400)
                erro = resposta["json"]["error"]
                self.assertEqual(set(erro), {"message", "type", "param", "code"})
                self.assertEqual(erro["type"], "invalid_request_error")
                self.assertEqual(erro["param"], parametro)
        resposta = _chamar(self.rotas, "POST", "/v1/chat/completions",
                           {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]})
        self.assertIn("images are not supported", resposta["json"]["error"]["message"])

    def test_completions_legado(self):
        """Completions legado com e sem fluxo.

        @return None
        @llmdoc O prompt vira uma mensagem `user`; `echo` é recusado.
        """
        motor = MotorStub()
        resposta = _chamar(self.rotas, "POST", "/v1/completions", {"prompt": ["Era uma vez"], "max_tokens": 5}, motor)
        corpo = resposta["json"]
        self.assertEqual(corpo["object"], "text_completion")
        self.assertEqual(corpo["choices"][0]["text"], "Olá, mundo")
        self.assertEqual(corpo["choices"][0]["finish_reason"], "stop")
        self.assertEqual(motor.ultimo_pedido["mensagens"], [{"papel": "user", "conteudo": "Era uma vez"}])
        self.assertEqual(motor.ultimo_pedido["max_tokens"], 5)
        blocos = _blocos(_chamar(self.rotas, "POST", "/v1/completions",
                                 {"prompt": "x", "stream": True, "stream_options": {"include_usage": True}}))
        self.assertEqual(blocos[-1], "[DONE]")
        self.assertEqual("".join(b["choices"][0]["text"] for b in blocos[:-2]), "Olá, mundo")
        self.assertEqual(blocos[-2]["usage"]["completion_tokens"], 3)
        for corpo in ({"prompt": [1, 2]}, {"prompt": ["a", "b"]}, {"prompt": "x", "echo": True}):
            with self.subTest(corpo=corpo):
                self.assertEqual(_chamar(self.rotas, "POST", "/v1/completions", corpo)["status"], 400)

    def test_modelos_e_saude(self):
        """`/v1/models` lista os modelos filtrados por arquitetura GPU (`gfx942` vs `gfx950`) e `/health` reflete o motor.

        @return None
        @llmdoc Motor em erro responde 503; fixa `REDLINE_GPU_ARCH` em `gfx942` e `gfx950` verificando a lista exata.
        """
        from unittest import mock

        with mock.patch.dict(os.environ, {"REDLINE_GPU_ARCH": "gfx942"}):
            corpo_942 = _chamar(self.rotas, "GET", "/v1/models")["json"]
            self.assertEqual(corpo_942["object"], "list")
            ids_942 = [item["id"] for item in corpo_942["data"]]
            self.assertEqual(ids_942, ["Qwen3.8-Flash-Next", "Qwen4-35B-A3B"])
            self.assertNotIn("redline", ids_942)
            self.assertEqual(corpo_942["data"][0]["object"], "model")
            self.assertEqual(corpo_942["data"][0]["owned_by"], "qwen")
            self.assertTrue(corpo_942["data"][0]["active"])
            self.assertFalse(corpo_942["data"][1]["active"])

        with mock.patch.dict(os.environ, {"REDLINE_GPU_ARCH": "gfx950"}):
            corpo_950 = _chamar(self.rotas, "GET", "/v1/models")["json"]
            self.assertEqual(
                [item["id"] for item in corpo_950["data"]],
                ["Qwen3.8-Flash-Next", "Qwen4-35B-A3B", "Mistral5-Flash-422B"],
            )
        resposta = _chamar(self.rotas, "GET", "/health")
        self.assertEqual((resposta["status"], resposta["json"]["status"]), (200, "ok"))

        class MotorQuebrado(MotorStub):
            def estado(self):
                return {"state": "erro"}

        self.assertEqual(_chamar(self.rotas, "GET", "/health", motor=MotorQuebrado())["status"], 503)

    def test_modelos_com_estado_do_motor_falhando_responde_500(self):
        """`/v1/models` repassa a falha de `estado()` do motor, sem listar o modelo padrão como ativo.

        @return None
        @llmdoc Listar o modelo padrão como ativo com o motor sem estado seria mentir sobre o motor
                (`tradutores/openai.modelos`); a exceção sobe da rota e o núcleo responde 500.
        """

        class MotorSemEstado(MotorStub):
            """Motor dublê cujo `estado()` sempre falha."""

            def estado(self):
                """Falha sempre.

                @throws RuntimeError sempre.
                @llmdoc Imita um motor que não consegue montar o estado.
                """
                raise RuntimeError("state unavailable")

        with self.assertRaises(RuntimeError):
            _chamar(self.rotas, "GET", "/v1/models", motor=MotorSemEstado())

    def test_id_antigo_recusado_e_ids_reais(self):
        """O id aposentado `redline` é recusado com 404 e os ids reais são aceitos e ecoados com o do modelo ativo.

        @return None
        @llmdoc Chat Completions e Completions, com e sem fluxo e em qualquer caixa: 404 `model_not_found`
                (`param` nulo, como a API oficial) em inglês com os ids do catálogo, sem chamar o motor. Com um id real ou outro nome, o
                `model` da resposta é o id real do modelo ativo (o stub reporta `redline` no estado, que o catálogo
                resolve para `Qwen3.8-Flash-Next`).
        """
        for legado in ("legacy-retired", "LEGACY-RETIRED", " legacy-retired "):
            for caminho, corpo in (("/v1/chat/completions", {"messages": [{"role": "user", "content": "Oi"}]}),
                                   ("/v1/completions", {"prompt": "Oi"})):
                for fluxo in (False, True):
                    motor = MotorStub()
                    resposta = _chamar(self.rotas, "POST", caminho, dict(corpo, model=legado, stream=fluxo), motor)
                    self.assertEqual(resposta["status"], 404, (legado, caminho, fluxo))
                    self.assertNotIn("sse", resposta)
                    erro = resposta["json"]["error"]
                    self.assertEqual((erro["type"], erro["code"], erro["param"]),
                                     ("invalid_request_error", "model_not_found", None))
                    self.assertIn("retired model id", erro["message"])
                    self.assertIn("Qwen3.8-Flash-Next, Qwen4-35B-A3B",
                                  erro["message"])
                    self.assertIsNone(motor.ultimo_pedido)
        for modelo in ("Qwen3.8-Flash-Next", "Qwen4-35B-A3B", "gpt-4o"):
            resposta = _chamar(self.rotas, "POST", "/v1/chat/completions",
                               {"model": modelo, "messages": [{"role": "user", "content": "Oi"}]})
            self.assertEqual(resposta["status"], 200, modelo)
            self.assertEqual(resposta["json"]["model"], "Qwen3.8-Flash-Next")

    def test_metricas_na_extensao_x_redline(self):
        """As métricas do motor real saem em `x_redline.metrics`, com chaves em inglês, no chunk final de uso.

        @return None
        @llmdoc O evento `fim` com `motor_real` faz o tradutor juntar `metricas`, `preparo_ms` e `ttft_com_preparo_ms`.
        """
        class MotorComMetricas(MotorStub):
            def gerar(self, pedido):
                for evento in super().gerar(pedido):
                    if evento["tipo"] == "fim":
                        evento = dict(evento, metricas={"decode_tok_s": 31.6},
                                      motor_real={"preparo_ms": 40, "ttft_com_preparo_ms": 250})
                    yield evento

        blocos = _blocos(_chamar(self.rotas, "POST", "/v1/chat/completions",
                                 {"messages": [{"role": "user", "content": "Oi"}], "stream": True,
                                  "stream_options": {"include_usage": True}}, MotorComMetricas()))
        self.assertEqual(blocos[-1], "[DONE]")
        self.assertEqual(blocos[-2]["x_redline"]["metrics"],
                         {"decode_tok_s": 31.6, "prep_ms": 40, "ttft_with_prep_ms": 250})
        self.assertNotIn("x_legacy", blocos[-2])


class TestFerramentasOpenAI(unittest.TestCase):
    """Chamada de função pela API OpenAI com o motor simulado.

    @llmdoc `resposta_fixa` do simulado emite a resposta 3 caracteres por token, com as tags partidas entre deltas.
    """

    def setUp(self):
        """Registra as rotas num roteador falso.

        @return None
        @llmdoc Executado antes de cada teste.
        """
        self.rotas = RotasFalsas()
        tradutor.registrar_rotas(self.rotas)

    def _chat(self, resposta, **extra):
        """Chama `/v1/chat/completions` com as ferramentas e um motor simulado de resposta fixa.

        @param resposta Texto da resposta do motor (ou um motor pronto, se não for texto).
        @param extra Campos acrescentados ao corpo.
        @return `Resposta` do manipulador.
        @llmdoc Auxiliar.
        """
        motor = MotorSimulado(escala_tempo=0, resposta_fixa=resposta) if isinstance(resposta, str) else resposta
        corpo = {"messages": [{"role": "user", "content": "leia o arquivo"}], "tools": FERRAMENTAS, **extra}
        return _chamar(self.rotas, "POST", "/v1/chat/completions", corpo, motor)

    def test_chamada_sem_fluxo(self):
        """`tool_calls` com id `call_`, argumentos em string JSON, `content` nulo e `finish_reason: tool_calls`.

        @return None
        @llmdoc `linhas` é integer no schema e vira 10.
        """
        resposta = self._chat(CHAMADA_LER)
        self.assertEqual(resposta["status"], 200, resposta)
        escolha = resposta["json"]["choices"][0]
        self.assertEqual(escolha["finish_reason"], "tool_calls")
        self.assertIsNone(escolha["message"]["content"])
        chamada, = escolha["message"]["tool_calls"]
        self.assertRegex(chamada["id"], r"^call_[0-9a-f]{24}$")
        self.assertEqual(chamada["type"], "function")
        self.assertEqual(chamada["function"]["name"], "ler")
        self.assertEqual(json.loads(chamada["function"]["arguments"]), {"caminho": "/tmp/a.txt", "linhas": 10})

    def test_conversao_de_tipos_pelo_schema(self):
        """string fica texto mesmo com dígitos; boolean, object, array e number são lidos como JSON.

        @return None
        @llmdoc `caminho` é string no schema, então "123" continua texto.
        """
        chamada, = self._chat(CHAMADA_TIPOS)["json"]["choices"][0]["message"]["tool_calls"]
        self.assertEqual(json.loads(chamada["function"]["arguments"]), {
            "caminho": "123", "exato": True, "filtros": {"a": [1, 2]}, "colunas": ["x", "y"], "escala": 1.5})

    def test_texto_antes_e_duas_chamadas_em_fluxo(self):
        """Fluxo: conteúdo, depois duas chamadas com `index` 0 e 1, cada uma em dois chunks, e `tool_calls`.

        @return None
        @llmdoc O primeiro chunk da chamada traz id, type e name; o segundo, os argumentos.
        """
        resposta = "Vou ler os dois.\n" + CHAMADA_LER + "\n" + CHAMADA_LER.replace("a.txt", "b.txt")
        blocos = _blocos(self._chat(resposta, stream=True, max_tokens=2048))
        self.assertEqual(blocos[-1], "[DONE]")
        deltas = [b["choices"][0]["delta"] for b in blocos[:-1]]
        self.assertEqual("".join(d.get("content", "") for d in deltas), "Vou ler os dois.")
        chamadas = [d["tool_calls"][0] for d in deltas if "tool_calls" in d]
        self.assertEqual([c["index"] for c in chamadas], [0, 0, 1, 1])
        self.assertEqual(chamadas[0]["function"], {"name": "ler", "arguments": ""})
        self.assertTrue(chamadas[0]["id"].startswith("call_") and chamadas[0]["type"] == "function")
        self.assertNotIn("id", chamadas[1])
        self.assertEqual([json.loads(c["function"]["arguments"])["caminho"] for c in chamadas[1::2]],
                         ["/tmp/a.txt", "/tmp/b.txt"])
        self.assertEqual(blocos[-2]["choices"][0]["finish_reason"], "tool_calls")
        primeira_chamada = next(i for i, d in enumerate(deltas) if "tool_calls" in d)
        self.assertFalse(any("content" in d and d["content"] for d in deltas[primeira_chamada:]))

    def test_texto_antes_sem_fluxo(self):
        """Fora de fluxo, o texto antes da chamada vai em `content` e a chamada em `tool_calls`.

        @return None
        @llmdoc Os espaços entre o texto e a tag são descartados.
        """
        mensagem = self._chat("Vou ler.\n\n" + CHAMADA_LER)["json"]["choices"][0]["message"]
        self.assertEqual(mensagem["content"], "Vou ler.")
        self.assertEqual(len(mensagem["tool_calls"]), 1)

    def test_chamada_malformada_cai_para_texto(self):
        """Parâmetro fora do schema, XML quebrado e valor que não converte voltam como texto com `stop`.

        @return None
        @llmdoc O texto devolvido é a resposta inteira.
        """
        casos = (CHAMADA_LER.replace("=linhas", "=paginas"), CHAMADA_LER.replace("</parameter>\n</function>", "</function>"),
                 CHAMADA_LER.replace("\n10\n", "\n1.5\n"), CHAMADA_LER.replace("<function=ler>\n", "lixo\n<function=ler>\n"))
        for resposta in casos:
            with self.subTest(resposta=resposta):
                escolha = self._chat(resposta)["json"]["choices"][0]
                self.assertEqual(escolha["message"], {"role": "assistant", "content": resposta, "refusal": None})
                self.assertEqual(escolha["finish_reason"], "stop")

    def test_tool_choice(self):
        """`none` deixa a chamada como texto; `auto` interpreta; `required` e função nomeada forçam o prefixo.

        @return None
        @llmdoc O stub confere o pedido; o simulado confere a resposta com a continuação depois do prefixo.
        """
        escolha = self._chat(CHAMADA_LER, tool_choice="none")["json"]["choices"][0]
        self.assertEqual(escolha["message"]["content"], CHAMADA_LER)
        self.assertEqual(self._chat(CHAMADA_LER, tool_choice="auto")["json"]["choices"][0]["finish_reason"], "tool_calls")
        stub = MotorStub()
        self._chat(stub, tool_choice="none")
        self.assertNotIn("ferramentas", stub.ultimo_pedido)
        self._chat(stub, tool_choice={"type": "function", "function": {"name": "ler"}})
        self.assertEqual(stub.ultimo_pedido["escolha_ferramenta"], {"tipo": "especifica", "nome": "ler"})
        continuacao = "<parameter=caminho>\n/x\n</parameter>\n</function>\n</tool_call>"
        nomeada = self._chat(continuacao, tool_choice={"type": "function", "function": {"name": "ler"}})["json"]
        self.assertEqual(json.loads(nomeada["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]),
                         {"caminho": "/x"})
        obrigatoria = self._chat("<function=ler>\n" + continuacao, tool_choice="required")["json"]
        self.assertEqual(obrigatoria["choices"][0]["finish_reason"], "tool_calls")

    def test_ida_e_volta_do_historico(self):
        """A resposta com `tool_calls`, devolvida com a mensagem `tool`, chega estruturada ao motor.

        @return None
        @llmdoc A segunda requisição roda no simulado e, para conferir o pedido, no stub.
        """
        mensagem = self._chat(CHAMADA_LER)["json"]["choices"][0]["message"]
        chamada = mensagem["tool_calls"][0]
        historico = [{"role": "user", "content": "leia o arquivo"}, mensagem,
                     {"role": "tool", "tool_call_id": chamada["id"], "content": "linha 1"}]
        segunda = _chamar(self.rotas, "POST", "/v1/chat/completions",
                          {"messages": historico, "tools": FERRAMENTAS}, MotorSimulado(escala_tempo=0))
        self.assertEqual(segunda["status"], 200, segunda)
        stub = MotorStub()
        _chamar(self.rotas, "POST", "/v1/chat/completions", {"messages": historico, "tools": FERRAMENTAS}, stub)
        self.assertEqual(stub.ultimo_pedido["mensagens"][1:], [
            {"papel": "assistant", "conteudo": "",
             "chamadas": [{"id": chamada["id"], "nome": "ler", "argumentos": {"caminho": "/tmp/a.txt", "linhas": 10}}]},
            {"papel": "tool", "conteudo": "linha 1", "id_chamada": chamada["id"]},
        ])

    def test_content_preserva_separacao_em_volta_da_chamada(self):
        """O texto antes e o depois da chamada não ficam colados, com e sem fluxo (A8).

        @return None
        @llmdoc O separador é o que o modelo gerou entre a chamada e o texto seguinte; a soma dos deltas em fluxo
                é igual ao `content` fora de fluxo.
        """
        resposta = "Vou ler.\n" + CHAMADA_LER + "\n\nDepois resumo."
        mensagem = self._chat(resposta)["json"]["choices"][0]["message"]
        self.assertEqual(mensagem["content"], "Vou ler.\n\nDepois resumo.")
        self.assertEqual(len(mensagem["tool_calls"]), 1)
        blocos = _blocos(self._chat(resposta, stream=True))
        deltas = [b["choices"][0]["delta"] for b in blocos[:-1]]
        self.assertEqual("".join(d.get("content", "") for d in deltas), "Vou ler.\n\nDepois resumo.")

    def test_tools_validado_mesmo_com_none(self):
        """Com `tool_choice` `none`, `tools` malformado continua 400 com `param` `tools` (A3).

        @return None
        @llmdoc Nome com espaço e nome repetido são recusados por `preparar_ferramentas`.
        """
        for ferramentas in ([{"type": "function", "function": {"name": "a b"}}], FERRAMENTAS * 2):
            with self.subTest(ferramentas=ferramentas):
                resposta = self._chat(MotorStub(), tools=ferramentas, tool_choice="none")
                self.assertEqual(resposta["status"], 400, resposta)
                self.assertEqual(resposta["json"]["error"]["param"], "tools")

    def test_parallel_tool_calls_falso(self):
        """`parallel_tool_calls: false` entrega só a primeira chamada, com `finish_reason` `tool_calls` (A4).

        @return None
        @llmdoc Coerente com e sem fluxo; `true` ou ausente mantém as duas; valor não booleano é 400.
        """
        duas = CHAMADA_LER + "\n" + CHAMADA_LER.replace("a.txt", "b.txt")
        escolha = self._chat(duas, parallel_tool_calls=False, max_tokens=2048)["json"]["choices"][0]
        self.assertEqual([json.loads(c["function"]["arguments"])["caminho"] for c in escolha["message"]["tool_calls"]],
                         ["/tmp/a.txt"])
        self.assertEqual(escolha["finish_reason"], "tool_calls")
        blocos = _blocos(self._chat(duas, parallel_tool_calls=False, max_tokens=2048, stream=True))
        chamadas = [d["tool_calls"][0] for d in (b["choices"][0]["delta"] for b in blocos[:-1]) if "tool_calls" in d]
        self.assertEqual([c["index"] for c in chamadas], [0, 0])
        self.assertEqual(blocos[-2]["choices"][0]["finish_reason"], "tool_calls")
        todas = self._chat(duas, parallel_tool_calls=True, max_tokens=2048)["json"]["choices"][0]["message"]
        self.assertEqual(len(todas["tool_calls"]), 2)
        stub = MotorStub()
        self._chat(stub, parallel_tool_calls=False)
        self.assertIs(stub.ultimo_pedido["chamada_unica"], True)
        resposta = self._chat(MotorStub(), parallel_tool_calls="não")
        self.assertEqual((resposta["status"], resposta["json"]["error"]["param"]), (400, "parallel_tool_calls"))

    def test_argumentos_nao_finitos_viram_erro(self):
        """Argumento `Infinity` vindo do motor nunca sai como JSON inválido: 500 sem fluxo, bloco de erro em fluxo (A5).

        @return None
        @llmdoc Em fluxo, o erro sai antes do primeiro chunk da chamada e não há `[DONE]`.
        """
        chamada = {"tipo": "chamada", "id": "cd" * 12, "nome": "ler", "argumentos": {"escala": float("inf")}}
        resposta = self._chat(MotorStub(deltas=[chamada], motivo="chamada"))
        self.assertEqual(resposta["status"], 500)
        self.assertEqual(resposta["json"]["error"]["type"], "server_error")
        sse = list(self._chat(MotorStub(deltas=["Vou", chamada], motivo="chamada"), stream=True)["sse"])
        self.assertTrue(all("Infinity" not in bloco for bloco in sse))
        blocos = _blocos({"sse": sse})
        self.assertIn("error", blocos[-1])
        self.assertNotIn("[DONE]", blocos)
        self.assertFalse(any("tool_calls" in b.get("choices", [{}])[0].get("delta", {}) for b in blocos[:-1]))
        escolha = self._chat(CHAMADA_TIPOS.replace("\n1.5\n", "\nInfinity\n"))["json"]["choices"][0]
        self.assertEqual(escolha["finish_reason"], "stop")
        self.assertNotIn("tool_calls", escolha["message"])

    def test_raciocinio_em_reasoning_content_sem_fluxo(self):
        """Com ferramentas e `<think>` aberto, o raciocínio sai em `reasoning_content` e nunca em `content`.

        @return None
        @llmdoc Forma medida no teste real (resp-3): raciocínio terminando em "\\n</think>" antes da chamada.
                Casos: chamada depois do raciocínio (`content` nulo) e raciocínio sem chamada, seguido de texto.
        """
        pensando = MotorSimulado(escala_tempo=0, resposta_fixa=RACIOCINIO_E_CHAMADA, raciocinio_padrao=True)
        mensagem = self._chat(pensando)["json"]["choices"][0]["message"]
        self.assertEqual(mensagem["reasoning_content"], RACIOCINIO)
        self.assertIsNone(mensagem["content"])
        self.assertEqual(json.loads(mensagem["tool_calls"][0]["function"]["arguments"]),
                         {"caminho": "/tmp/a.txt", "linhas": 10})
        pensando = MotorSimulado(escala_tempo=0, resposta_fixa=RACIOCINIO_E_TEXTO, raciocinio_padrao=True)
        escolha = self._chat(pensando)["json"]["choices"][0]
        self.assertEqual(escolha["message"], {"role": "assistant", "content": "O arquivo tem 3 linhas.",
                                              "refusal": None, "reasoning_content": RACIOCINIO})
        self.assertEqual(escolha["finish_reason"], "stop")

    def test_raciocinio_em_reasoning_content_em_fluxo(self):
        """Em fluxo, o raciocínio sai em `delta.reasoning_content`, antes do `content` e das `tool_calls`.

        @return None
        @llmdoc Nenhum bloco SSE traz `</think>`; a soma dos `content` é só a resposta.
        """
        for resposta, texto, motivo in ((RACIOCINIO_E_CHAMADA, "", "tool_calls"),
                                        (RACIOCINIO_E_TEXTO, "O arquivo tem 3 linhas.", "stop")):
            with self.subTest(motivo=motivo):
                pensando = MotorSimulado(escala_tempo=0, resposta_fixa=resposta, raciocinio_padrao=True)
                sse = list(self._chat(pensando, stream=True)["sse"])
                self.assertTrue(all("</think>" not in bloco for bloco in sse))
                blocos = _blocos({"sse": sse})
                deltas = [b["choices"][0]["delta"] for b in blocos[:-1]]
                self.assertEqual("".join(d.get("reasoning_content", "") for d in deltas), RACIOCINIO)
                self.assertEqual("".join(d.get("content", "") for d in deltas), texto)
                ultimo_raciocinio = max(i for i, d in enumerate(deltas) if "reasoning_content" in d)
                self.assertFalse(any(d.get("content") or "tool_calls" in d for d in deltas[:ultimo_raciocinio]))
                self.assertEqual(blocos[-2]["choices"][0]["finish_reason"], motivo)

    def test_raciocinio_desligado_e_chamada_forcada(self):
        """`enable_thinking: false` e `tool_choice` forçado fecham o raciocínio no prompt: não há `reasoning_content`.

        @return None
        @llmdoc Com o raciocínio fechado, o texto gerado é resposta desde o começo (o modelo não emite `</think>`).
        """
        resposta = "Vou ler.\n\n" + CHAMADA_LER
        pensando = MotorSimulado(escala_tempo=0, resposta_fixa=resposta, raciocinio_padrao=True)
        mensagem = self._chat(pensando, enable_thinking=False)["json"]["choices"][0]["message"]
        self.assertNotIn("reasoning_content", mensagem)
        self.assertEqual(mensagem["content"], "Vou ler.")
        self.assertEqual(len(mensagem["tool_calls"]), 1)
        pensando = MotorSimulado(escala_tempo=0, resposta_fixa=CHAMADA_LER[len("<tool_call>\n"):],
                                 raciocinio_padrao=True)
        mensagem = self._chat(pensando, tool_choice="required")["json"]["choices"][0]["message"]
        self.assertNotIn("reasoning_content", mensagem)
        self.assertEqual(len(mensagem["tool_calls"]), 1)

    def test_reasoning_effort_none_desliga_e_aceita_chamada_forcada(self):
        """`reasoning_effort: none` tira o `reasoning_content` e, por desligar o raciocínio, passa com chamada forçada.

        @return None
        @llmdoc Mesmo caminho do `enable_thinking: false` até o separador unificado; com `required`, o `none` não
                contradiz o raciocínio fechado pela chamada forçada, ao contrário de um esforço, e a mensagem da
                recusa orienta o `reasoning_effort: "none"`.
        """
        resposta = "Vou ler.\n\n" + CHAMADA_LER
        pensando = MotorSimulado(escala_tempo=0, resposta_fixa=resposta, raciocinio_padrao=True)
        mensagem = self._chat(pensando, reasoning_effort="none")["json"]["choices"][0]["message"]
        self.assertNotIn("reasoning_content", mensagem)
        self.assertEqual(mensagem["content"], "Vou ler.")
        pensando = MotorSimulado(escala_tempo=0, resposta_fixa=CHAMADA_LER[len("<tool_call>\n"):],
                                 raciocinio_padrao=True)
        mensagem = self._chat(pensando, tool_choice="required", reasoning_effort="none")["json"]["choices"][0]
        self.assertEqual(len(mensagem["message"]["tool_calls"]), 1)
        recusa = self._chat(pensando, tool_choice="required", reasoning_effort="high")
        self.assertEqual(recusa["status"], 400)
        self.assertEqual(recusa["json"]["error"]["param"], "tool_choice")
        self.assertIn('reasoning_effort: "none"', recusa["json"]["error"]["message"])


class _ManipuladorTeste(BaseHTTPRequestHandler):
    """Servidor HTTP mínimo que aplica as rotas do tradutor, só para o teste do SDK.

    @llmdoc Não substitui o núcleo; existe para não depender dele neste teste.
    """

    rotas: RotasFalsas = None
    motor: MotorStub = None

    def _responder(self, metodo):
        """Despacha a requisição para a rota registrada.

        @param metodo Método HTTP.
        @return None
        @llmdoc Escreve JSON ou SSE conforme a `Resposta`.
        """
        caminho = self.path.split("?", 1)[0]
        tamanho = int(self.headers.get("Content-Length") or 0)
        corpo = json.loads(self.rfile.read(tamanho)) if tamanho else None
        funcao = self.rotas.mapa.get((metodo, caminho))
        if funcao is None:
            self.send_response(404)
            self.end_headers()
            return
        resposta = funcao({"corpo": corpo, "cabecalhos": dict(self.headers), "consulta": {},
                           "motor": self.motor, "registro": None})
        self.send_response(resposta["status"])
        if "sse" in resposta:
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for bloco in resposta["sse"]:
                self.wfile.write(bloco.encode("utf-8"))
            return
        dados = json.dumps(resposta["json"]).encode("utf-8")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(dados)))
        self.end_headers()
        self.wfile.write(dados)

    def do_GET(self):
        """Trata GET.

        @return None
        @llmdoc Contrato de `BaseHTTPRequestHandler`.
        """
        self._responder("GET")

    def do_POST(self):
        """Trata POST.

        @return None
        @llmdoc Contrato de `BaseHTTPRequestHandler`.
        """
        self._responder("POST")

    def log_message(self, formato, *argumentos):
        """Silencia o log de acesso.

        @param formato Formato do log.
        @param argumentos Argumentos do log.
        @return None
        @llmdoc Contrato de `BaseHTTPRequestHandler`.
        """


@unittest.skipUnless(importlib.util.find_spec("openai"), "package `openai` missing: official SDK test skipped")
class TestSDKOficial(unittest.TestCase):
    """Compatibilidade com o SDK oficial da OpenAI.

    @llmdoc Sobe um servidor HTTP mínimo numa porta livre e usa o cliente `openai`.
    """

    @classmethod
    def setUpClass(cls):
        """Sobe o servidor de teste.

        @return None
        @llmdoc Porta 0 escolhe uma porta livre.
        """
        rotas = RotasFalsas()
        tradutor.registrar_rotas(rotas)
        _ManipuladorTeste.rotas = rotas
        _ManipuladorTeste.motor = MotorStub()
        cls.servidor = ThreadingHTTPServer(("127.0.0.1", 0), _ManipuladorTeste)
        threading.Thread(target=cls.servidor.serve_forever, daemon=True).start()
        import openai as sdk
        cls.cliente = sdk.OpenAI(base_url=f"http://127.0.0.1:{cls.servidor.server_address[1]}/v1",
                                 api_key="local", max_retries=0)

    @classmethod
    def tearDownClass(cls):
        """Derruba o servidor de teste.

        @return None
        @llmdoc Fecha o socket.
        """
        cls.servidor.shutdown()
        cls.servidor.server_close()

    def test_sdk(self):
        """Modelos, chat sem fluxo, chat em fluxo com uso e erro 400 pelo SDK.

        @return None
        @llmdoc Confere que o SDK interpreta as respostas sem erro de validação.
        """
        import openai as sdk
        from redline.engine.gpu_arch import detectar_alvo_gpu

        esperado_sdk = ["Qwen3.8-Flash-Next", "Qwen4-35B-A3B"]
        try:
            if detectar_alvo_gpu() == "gfx950":
                esperado_sdk.append("Mistral5-Flash-422B")
        except RuntimeError:
            pass
        self.assertEqual(
            [m.id for m in self.cliente.models.list()],
            esperado_sdk,
        )
        resposta = self.cliente.chat.completions.create(model="Qwen3.8-Flash-Next", messages=[{"role": "user", "content": "oi"}])
        self.assertEqual(resposta.model, "Qwen3.8-Flash-Next")
        self.assertEqual(resposta.choices[0].message.content, "Olá, mundo")
        self.assertEqual(resposta.usage.prompt_tokens_details.cached_tokens, 5)
        fluxo = self.cliente.chat.completions.create(model="Qwen3.8-Flash-Next", messages=[{"role": "user", "content": "oi"}],
                                                     stream=True, stream_options={"include_usage": True})
        chunks = list(fluxo)
        self.assertEqual("".join(c.choices[0].delta.content or "" for c in chunks if c.choices), "Olá, mundo")
        self.assertEqual(chunks[-1].usage.total_tokens, 15)
        with self.assertRaises(sdk.BadRequestError):
            self.cliente.chat.completions.create(model="Qwen3.8-Flash-Next", messages=[{"role": "user", "content": "oi"}], n=2)


if __name__ == "__main__":
    unittest.main()
