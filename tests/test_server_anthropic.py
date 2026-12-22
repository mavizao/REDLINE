"""Testes da API Anthropic do servidor com as peças do REDLINE (motor MI300X, catálogo e marca).

Responsabilidades:
- conferir que qualquer nome de modelo é aceito e ecoado, menos o id aposentado, nas duas rotas;
- conferir os padrões de amostragem por modo que chegam ao worker quando o cliente os omite.

A tradução da API em si é do pacote `llm-http-server`, que tem os testes dela.

@package testes
@llmdoc Usa `MotorMI300` com um transporte que devolve eventos fixos, sem worker e sem GPU.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from llm_http_server.translators import anthropic as tradutor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from redline.server.__main__ import MARCA  # noqa: E402
from redline.server.backend.mi300_worker import MotorMI300  # noqa: E402
from redline.server.core.model_catalog import ControladorTrocaModelo  # noqa: E402

CORPO = {
    "model": "claude-sonnet-4-5-20250929",
    "max_tokens": 64,
    "system": [{"type": "text", "text": "Você é útil."}],
    "messages": [{"role": "user", "content": "Diga olá"}],
}
EVENTOS = (
    {"tipo": "inicio", "tokens_entrada": 12, "tokens_reaproveitados": 5},
    {"tipo": "texto", "delta": "Olá"},
    {"tipo": "fim", "motivo": "fim_turno", "tokens_saida": 1},
)


class TesteAnthropicComCatalogo(unittest.TestCase):
    """Rotas da API Anthropic com o motor MI300X e o catálogo do REDLINE.

    @llmdoc `self.enviadas` guarda o que chegou ao worker.
    """

    def setUp(self):
        """Monta motor e controlador.

        @return None
        @llmdoc O estado da troca fica numa pasta temporária, para não ler o da máquina.
        """
        pasta = tempfile.TemporaryDirectory()
        self.addCleanup(pasta.cleanup)
        self.troca = ControladorTrocaModelo(caminho_estado=Path(pasta.name) / "troca.json")
        self.enviadas = []
        self.motor = MotorMI300(config_mi300={"modelo": "Qwen3.8-Flash-Next"}, transporte=self._transporte)

    def _transporte(self, requisicao):
        """Guarda a requisição e devolve os eventos fixos.

        @param requisicao Carga enviada ao worker.
        @return Iterador de eventos do worker.
        @llmdoc Transporte injetado no `MotorMI300`.
        """
        self.enviadas.append(requisicao)
        return iter(EVENTOS)

    def _chamar(self, rota, **extra):
        """Chama uma rota com o contexto do servidor.

        @param rota `handle_messages` ou `handle_count`.
        @param extra Campos substitutos ou acrescentados ao corpo.
        @return Resposta do manipulador.
        @llmdoc Monta o `contexto` do contrato do pacote.
        """
        return rota({"body": dict(CORPO, **extra), "headers": {}, "query": {}, "engine": self.motor,
                     "registry": None, "switch": self.troca, "brand": MARCA})

    def test_modelos_quaisquer(self):
        """Qualquer nome de modelo vai para o motor local e é ecoado, menos o id aposentado.

        @return None
        @llmdoc Inclui os nomes que o Claude Code manda. O id antigo, em qualquer caixa e nas duas rotas
                (`/v1/messages` e `count_tokens`), sai como 404 `not_found_error` em inglês, com os ids reais do
                catálogo, sem acionar o worker.
        """
        for legado in ("legacy-retired", " LEGACY-RETIRED "):
            for rota in (tradutor.handle_messages, tradutor.handle_count):
                with self.subTest(legado=legado, rota=rota.__name__):
                    resposta = self._chamar(rota, model=legado)
                    self.assertEqual(resposta["status"], 404)
                    self.assertEqual(resposta["json"]["error"]["type"], "not_found_error")
                    mensagem = resposta["json"]["error"]["message"]
                    self.assertIn("retired model id", mensagem)
                    self.assertIn("Qwen3.8-Flash-Next, Qwen4-35B-A3B", mensagem)
        self.assertEqual(self.enviadas, [])
        for modelo in ("claude-haiku-4-5-20251001", "claude-opus-4-1", "Qwen3.8-Flash-Next", "Qwen4-35B-A3B", "qualquer"):
            self.assertEqual(self._chamar(tradutor.handle_messages, model=modelo)["json"]["model"], modelo)

    def test_padroes_por_modo_e_valores_do_cliente(self):
        """Valida os padrões Qwen por modo no pedido que chega ao worker e a precedência dos valores do cliente (A7).

        @return None
        @llmdoc Sem raciocínio, 0.7, 0.80, 20 e 1.5; com raciocínio, 1.0, 0.95, 20 e 0.0. Zero é um valor do cliente.
        """
        campos = ("temperatura", "top_p", "top_k", "presence_penalty")
        for extra, esperado in (
            ({}, (0.7, 0.80, 20, 1.5)),
            ({"temperature": None}, (0.7, 0.80, 20, 1.5)),
            ({"thinking": {"type": "enabled", "budget_tokens": 1024}}, (1.0, 0.95, 20, 0.0)),
            ({"top_p": 0.8, "top_k": 40}, (0.7, 0.8, 40, 1.5)),
            ({"top_p": 0.0, "top_k": 0}, (0.7, 0.0, 0, 1.5)),
        ):
            with self.subTest(extra=extra):
                self.assertEqual(self._chamar(tradutor.handle_messages, **extra)["status"], 200)
                self.assertEqual(tuple(self.enviadas[-1][campo] for campo in campos), esperado)


if __name__ == "__main__":
    unittest.main()
