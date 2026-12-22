"""Ponto de entrada do servidor HTTP do REDLINE, sobre o pacote `llm-http-server`.

Responsabilidades:
- Ler a linha de comando: as opções do servidor são as do pacote (`add_options`); as do motor (`--engine`,
  `--config`, `--slots`) são daqui.
- Montar a `Composition` (marca, motor, controlador de troca de modelo e leitores de métricas) e entregá-la a
  `llm_http_server.app.run`, que serve até Ctrl+C, SIGTERM ou falha.

Uso: `python -m redline.server --engine mi300 --config /etc/redline/config.json --port 8080`.

@package redline.server.__main__
@llmdoc Única composição das peças do servidor. `redline serve` sobe o worker e depois este módulo.
"""

from __future__ import annotations

import argparse
import os
import sys

from . import aviso_pacote_ausente

if (_aviso := aviso_pacote_ausente()) is not None:
    sys.exit(_aviso)

from llm_http_server.app import add_options, options_from, run
from llm_http_server.contract import MEDIA_TYPES, Brand, Capabilities, Composition
from llm_http_server.core.security import wildcard_address
from llm_http_server.metrics.linux_readers import AmdSysfsReader, LinuxHostReader
from llm_http_server.mock import SimulatedEngine

from .backend.mi300_worker import PARAMETROS_MI300, MotorMI300
from .core.model_catalog import ControladorTrocaModelo

BANCO_PADRAO = os.path.join("dados", "metricas.sqlite")
MARCA = Brand(name="REDLINE", letter="R", storage_prefix="redline", extension_key="x_redline",
              token_variables=("REDLINE_EXP_API_TOKEN", "REDLINE_API_TOKEN"))
CONTEXTO_SIMULADO = 131072


def ler_argumentos(argumentos: list[str] | None = None) -> argparse.Namespace:
    """Interpreta a linha de comando.

    @param argumentos Lista de argumentos (None usa `sys.argv`).
    @return Namespace com `engine`, `config`, `slots` e as opções do servidor.
    @throws SystemExit Opção inválida, ou `--config` com o motor simulado.
    @llmdoc O modo `mi300` aceita `--config` ou as variáveis `MK_MI300_CONFIG` / `MK_MI300_ENDPOINT`.
    """
    analisador = argparse.ArgumentParser(prog="python -m redline.server", allow_abbrev=False,
                                         description="REDLINE HTTP API server (OpenAI and Anthropic compatible).")
    motor = analisador.add_argument_group("Engine")
    motor.add_argument("--engine", choices=("simulated", "mi300"), default="simulated",
                       help="inference engine (default: simulated; mi300 talks to the GPU worker)")
    motor.add_argument("--config", metavar="FILE", help="JSON configuration of the mi300 engine")
    motor.add_argument("--slots", type=int, metavar="N", help="number of slots, instead of the one in the configuration")
    add_options(analisador, BANCO_PADRAO)
    opcoes = analisador.parse_args(argumentos)
    if opcoes.engine != "mi300" and opcoes.config is not None:
        analisador.error("--config can only be used with --engine mi300")
    return opcoes


def endereco_de_sondagem(endereco: str) -> str:
    """Endereço em que o próprio servidor responde a uma sondagem local.

    @param endereco Endereço de escuta (`--host`).
    @return O próprio endereço, sem colchetes, ou o loopback quando ele cobre todas as interfaces.
    @llmdoc Usado pelo orquestrador da troca de modelo para conferir se o servidor voltou.
    """
    if wildcard_address(endereco):
        return "::1" if ":" in endereco else "127.0.0.1"
    return endereco.strip("[]")


def montar_composicao(opcoes: argparse.Namespace) -> Composition:
    """Monta motor, controlador de troca e leitores a partir da linha de comando.

    @param opcoes Saída de `ler_argumentos`.
    @return Composição pronta para `run`.
    @throws ValueError Configuração do motor ausente ou inválida.
    @llmdoc O motor simulado não troca de modelo: não há worker para reiniciar.
    """
    leitores = (LinuxHostReader(), AmdSysfsReader())
    if opcoes.engine == "mi300":
        servidor = options_from(opcoes)
        troca = ControladorTrocaModelo(http_host=endereco_de_sondagem(servidor.address), http_porta=servidor.port)
        return Composition(brand=MARCA, engine=MotorMI300(opcoes.config, vagas=opcoes.slots), switch=troca,
                           readers=leitores)
    capacidades = Capabilities(slots=1 if opcoes.slots is None else opcoes.slots, max_context=CONTEXTO_SIMULADO,
                               media=frozenset(MEDIA_TYPES), parameters=PARAMETROS_MI300)
    return Composition(brand=MARCA, engine=SimulatedEngine(capabilities=capacidades), readers=leitores)


def principal(argumentos: list[str] | None = None) -> int:
    """Monta as peças e serve até o fim.

    @param argumentos Lista de argumentos (None usa `sys.argv`).
    @return Código de saída do processo: o de `run`, ou 2 com a configuração do motor recusada.
    @llmdoc A configuração do motor é conferida antes de abrir socket ou banco de métricas.
    """
    opcoes = ler_argumentos(argumentos)
    try:
        composicao = montar_composicao(opcoes)
    except ValueError as erro:
        print(f"{MARCA.name}: {erro}", file=sys.stderr, flush=True)
        return 2
    return run(composicao, options_from(opcoes))


if __name__ == "__main__":
    sys.exit(principal())
