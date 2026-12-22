"""Testes da API OpenAI do servidor com as peças do REDLINE (motor MI300X, catálogo e marca).

Responsabilidades:
- conferir `/v1/models` e `/health` com o catálogo do REDLINE;
- conferir a recusa do id aposentado e o id real do modelo ativo nas respostas;
- conferir os padrões de amostragem que chegam ao worker quando o cliente os omite;
- conferir as métricas do motor na extensão `x_redline`.

A tradução da API em si é do pacote `llm-http-server`, que tem os testes dela.

@package testes
@llmdoc Usa `MotorMI300` com um transporte que devolve eventos fixos, sem worker e sem GPU.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from llm_http_server.translators import openai as tradutor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from redline.server.__main__ import MARCA  # noqa: E402
from redline.server.backend.mi300_worker import MotorMI300  # noqa: E402
from redline.server.core.model_catalog import ControladorTrocaModelo  # noqa: E402

EVENTOS = (
    {"tipo": "inicio", "tokens_entrada": 12, "tokens_reaproveitados": 5},
    {"tipo": "texto", "delta": "Olá"},
    {"tipo": "texto", "delta": ", mundo"},
    {"tipo": "fim", "motivo": "fim_turno", "tokens_saida": 3, "metricas": {"decode_tok_s": 31.6, "ttft_ms": 210.0}},
)


class RotasFalsas:
    """Roteador falso que guarda as rotas registradas.

    @llmdoc Imita `llm_http_server.core.routes.Routes.register`.
    """

    def __init__(self):
        """Inicia o mapa vazio.

        @return None
        @llmdoc Mapa `(metodo, caminho) -> funcao`.
        """
        self.mapa = {}

    def register(self, method, path, function):
        """Guarda uma rota.

        @param method Método HTTP.
        @param path Caminho da rota.
        @param function Manipulador.
        @return None
        @llmdoc Mesmo contrato do núcleo.
        """
        self.mapa[(method, path)] = function


class TestOpenAIComCatalogo(unittest.TestCase):
    """Rotas da API OpenAI com o motor MI300X e o catálogo do REDLINE.

    @llmdoc `self.enviadas` guarda o que chegou ao worker.
    """

    def setUp(self):
        """Monta motor, controlador e rotas.

        @return None
        @llmdoc O estado da troca fica numa pasta temporária, para não ler o da máquina.
        """
        pasta = tempfile.TemporaryDirectory()
        self.addCleanup(pasta.cleanup)
        self.troca = ControladorTrocaModelo(caminho_estado=Path(pasta.name) / "troca.json")
        self.enviadas = []
        self.motor = MotorMI300(config_mi300={"modelo": "Qwen3.8-Flash-Next"}, transporte=self._transporte)
        self.rotas = RotasFalsas()
        tradutor.register_routes(self.rotas)

    def _transporte(self, requisicao):
        """Guarda a requisição e devolve os eventos fixos.

        @param requisicao Carga enviada ao worker.
        @return Iterador de eventos do worker.
        @llmdoc Transporte injetado no `MotorMI300`.
        """
        self.enviadas.append(requisicao)
        return iter(EVENTOS)

    def _chamar(self, metodo, caminho, corpo=None):
        """Chama uma rota com o contexto do servidor.

        @param metodo Método HTTP.
        @param caminho Caminho.
        @param corpo Corpo JSON.
        @return Resposta do manipulador.
        @llmdoc Monta o `contexto` do contrato do pacote.
        """
        return self.rotas.mapa[(metodo, caminho)]({"body": corpo, "headers": {}, "query": {}, "engine": self.motor,
                                                   "registry": None, "switch": self.troca, "brand": MARCA})

    def test_modelos_e_saude(self):
        """`/v1/models` lista os modelos filtrados por arquitetura GPU (`gfx942` vs `gfx950`) e `/health` reflete o motor.

        @return None
        @llmdoc Motor em erro responde 503; fixa `REDLINE_GPU_ARCH` em `gfx942` e `gfx950` verificando a lista exata.
        """
        with mock.patch.dict(os.environ, {"REDLINE_GPU_ARCH": "gfx942"}):
            corpo = self._chamar("GET", "/v1/models")["json"]
            self.assertEqual(corpo["object"], "list")
            self.assertEqual([item["id"] for item in corpo["data"]], ["Qwen3.8-Flash-Next", "Qwen4-35B-A3B"])
            self.assertEqual((corpo["data"][0]["object"], corpo["data"][0]["owned_by"]), ("model", "qwen"))
            self.assertEqual([item["active"] for item in corpo["data"]], [True, False])
        with mock.patch.dict(os.environ, {"REDLINE_GPU_ARCH": "gfx950"}):
            corpo = self._chamar("GET", "/v1/models")["json"]
            self.assertEqual([item["id"] for item in corpo["data"]],
                             ["Qwen3.8-Flash-Next", "Qwen4-35B-A3B", "Mistral5-Flash-422B"])
        resposta = self._chamar("GET", "/health")
        self.assertEqual((resposta["status"], resposta["json"]["status"]), (200, "ok"))
        self.motor._estado["state"] = "error"
        self.assertEqual(self._chamar("GET", "/health")["status"], 503)

    def test_id_antigo_recusado_e_ids_reais(self):
        """O id aposentado é recusado com 404 e os outros nomes são respondidos com o id do modelo ativo.

        @return None
        @llmdoc Chat Completions e Completions, com e sem fluxo e em qualquer caixa: 404 `model_not_found` (`param`
                nulo, como a API oficial) em inglês com os ids do catálogo, sem acionar o worker.
        """
        for legado in ("legacy-retired", "LEGACY-RETIRED", " legacy-retired "):
            for caminho, corpo in (("/v1/chat/completions", {"messages": [{"role": "user", "content": "Oi"}]}),
                                   ("/v1/completions", {"prompt": "Oi"})):
                for fluxo in (False, True):
                    with self.subTest(legado=legado, caminho=caminho, fluxo=fluxo):
                        resposta = self._chamar("POST", caminho, dict(corpo, model=legado, stream=fluxo))
                        self.assertEqual(resposta["status"], 404)
                        self.assertNotIn("sse", resposta)
                        erro = resposta["json"]["error"]
                        self.assertEqual((erro["type"], erro["code"], erro["param"]),
                                         ("invalid_request_error", "model_not_found", None))
                        self.assertIn("retired model id", erro["message"])
                        self.assertIn("Qwen3.8-Flash-Next, Qwen4-35B-A3B", erro["message"])
        self.assertEqual(self.enviadas, [])
        for modelo in ("Qwen3.8-Flash-Next", "Qwen4-35B-A3B", "gpt-4o"):
            resposta = self._chamar("POST", "/v1/chat/completions",
                                    {"model": modelo, "messages": [{"role": "user", "content": "Oi"}]})
            self.assertEqual(resposta["status"], 200, modelo)
            self.assertEqual(resposta["json"]["model"], "Qwen3.8-Flash-Next")

    def test_padroes_do_motor_quando_o_cliente_omite(self):
        """Sem limite nem amostragem no corpo, o worker recebe os padrões do motor; com eles, os do cliente.

        @return None
        @llmdoc Sem raciocínio, os padrões oficiais Qwen são 0.7, 0.80, 20 e 1.5.
        """
        corpo = {"messages": [{"role": "user", "content": "oi"}]}
        self.assertEqual(self._chamar("POST", "/v1/chat/completions", corpo)["status"], 200)
        enviada = self.enviadas[-1]
        self.assertEqual(enviada["max_tokens"], self.motor.capabilities.default_max_tokens)
        self.assertEqual((enviada["temperatura"], enviada["top_p"], enviada["top_k"], enviada["presence_penalty"]),
                         (0.7, 0.80, 20, 1.5))
        self.assertEqual(self._chamar("POST", "/v1/chat/completions", dict(corpo, top_p=0.85, top_k=40))["status"], 200)
        self.assertEqual((self.enviadas[-1]["top_p"], self.enviadas[-1]["top_k"]), (0.85, 40))

    def test_metricas_na_extensao_x_redline(self):
        """As métricas do motor saem em `x_redline.metrics`, com chaves em inglês, no chunk final de uso.

        @return None
        @llmdoc A chave da extensão vem da marca.
        """
        resposta = self._chamar("POST", "/v1/chat/completions",
                                {"messages": [{"role": "user", "content": "Oi"}], "stream": True,
                                 "stream_options": {"include_usage": True}})
        blocos = [bloco[len("data: "):-2] for bloco in resposta["sse"]]
        self.assertEqual(blocos[-1], "[DONE]")
        uso = json.loads(blocos[-2])
        self.assertEqual(uso["usage"]["prompt_tokens_details"], {"cached_tokens": 5})
        metricas = uso["x_redline"]["metrics"]
        self.assertEqual((metricas["decode_tok_s"], metricas["ttft_ms"]), (31.6, 210.0))
        self.assertIn("time_per_token_ms", metricas)


if __name__ == "__main__":
    unittest.main()
