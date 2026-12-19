"""Ponto de entrada do servidor HTTP do redline.

Responsabilidades:
- Ler a linha de comando, incluindo a configuração obrigatória do residente quando o motor é real, a configuração
  do motor nativo MI300X (`--motor mi300`, `--mi300-config`) e as opções de exposição externa segura
  (`--permitir-externo`, `--hosts-permitidos`, `--origens-permitidas`, `--token-arquivo`).
- Montar motor, registro de métricas e coletor de sistema, registrar as rotas dos tradutores Anthropic e OpenAI
  e as do núcleo, e servir até Ctrl+C, parando o coletor, fechando o socket e descarregando o registro na saída.

Uso: `python -m redline.server --porta 8080 --motor simulado`.

@package redline.server.__main__
@llmdoc Única composição das peças; nenhum outro módulo instancia motor, registro ou coletor.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .metrics.registry import Registro
from .metrics.system import ColetorSistema
from .backend import criar_motor
from .core import routes as rotas
from .core.server import criar_servidor
from .translators import anthropic, openai

BANCO_PADRAO = os.path.join("dados", "metricas.sqlite")
ENVS_TOKEN_API = ("REDLINE_EXP_API_TOKEN", "REDLINE_API_TOKEN")


def interpretar_lista_csv(texto: str | None) -> list[str] | None:
    """Converte um argumento CSV da linha de comando em lista limpa de itens não vazios.

    @param texto String CSV (ex.: `"127.0.0.1,localhost,203.0.113.10"`) ou None.
    @return Lista de valores normalizados, ou None quando `texto` não foi informado.
    @llmdoc Itens vazios entre vírgulas são descartados; preserva a ordem de entrada.
    """
    if texto is None:
        return None
    return [parte.strip() for parte in texto.split(",") if parte.strip()]


def carregar_token_api(token_arquivo: str | None = None) -> str | None:
    """Carrega o token de autenticação API a partir de arquivo explícito ou variáveis de ambiente.

    @param token_arquivo Caminho do arquivo passado em `--token-arquivo`, ou None.
    @return Token não vazio sem espaços laterais, ou None quando a autenticação não está habilitada.
    @throws ValueError Se o arquivo existir mas estiver vazio; OSError se o arquivo não puder ser lido.
    @llmdoc Prioriza `--token-arquivo` (fail-loud se ausente ou vazio) e depois `REDLINE_EXP_API_TOKEN` /
            `REDLINE_API_TOKEN`.
    """
    if token_arquivo is not None:
        caminho = Path(token_arquivo)
        conteudo = caminho.read_text(encoding="utf-8").strip()
        if not conteudo:
            raise ValueError(f"arquivo de token vazio: {caminho}")
        return conteudo
    for nome_env in ENVS_TOKEN_API:
        valor = os.environ.get(nome_env, "").strip()
        if valor:
            return valor
    return None


def ler_argumentos(argumentos: list[str] | None = None) -> argparse.Namespace:
    """Interpreta a linha de comando.

    @param argumentos Lista de argumentos (None usa `sys.argv`).
    @return Namespace com `porta`, `endereco`, `motor`, `motor_configuracao`, `mi300_config`, `vagas`, `banco`,
            `silencioso`, `permitir_externo`, `hosts_permitidos`, `origens_permitidas`, `token_arquivo` e
            `permitir_sem_token`.
    @throws SystemExit Opção inválida (inclusive `--vagas` fora de 1, 2 e 4) ou configuração fornecida para o
            motor errado ou ausente no modo real.
    @llmdoc Padrões do contrato: 127.0.0.1:8080, motor simulado e bind externo recusado por padrão (fail-closed).
            O modo `real` exige `--motor-configuracao`; o modo `mi300` aceita `--mi300-config` ou variáveis de
            ambiente `MK_MI300_CONFIG` / `MK_MI300_ENDPOINT`.
    """
    analisador = argparse.ArgumentParser(prog="python -m redline.server",
                                         description="REDLINE HTTP API server (OpenAI & Anthropic compatible) for MI300X.",
                                         allow_abbrev=False)
    analisador.add_argument("--porta", "--port", dest="porta", type=int, default=8080, help="TCP port (default 8080)")
    analisador.add_argument("--endereco", "--host", dest="endereco", default="127.0.0.1", help="Bind address (default 127.0.0.1)")
    analisador.add_argument("--motor", "--engine", dest="motor", choices=("simulado", "real", "mi300"), default="simulado",
                            help="Inference backend (default simulado; use mi300 for MI300X worker)")
    analisador.add_argument("--motor-configuracao", help="Resident JSON configuration (real mode)")
    analisador.add_argument("--mi300-config", "--config", dest="mi300_config", help="MI300X JSON config path (mi300 mode)")
    analisador.add_argument("--vagas", "--slots", dest="vagas", type=int, choices=(1, 2, 4),
                            help="Override slot count (1, 2, or 4)")
    analisador.add_argument("--banco", "--db", dest="banco", default=BANCO_PADRAO,
                            help="SQLite metrics path (default dados/metricas.sqlite)")
    analisador.add_argument("--silencioso", "--quiet", dest="silencioso", action="store_true", help="Disable access logging")
    analisador.add_argument("--permitir-externo", "--allow-external", dest="permitir_externo", action="store_true",
                            help="Allow binding outside loopback (requires --allowed-hosts on 0.0.0.0/::)")
    analisador.add_argument("--hosts-permitidos", "--allowed-hosts", dest="hosts_permitidos",
                            help="CSV list of allowed Host headers (e.g. 127.0.0.1,localhost,203.0.113.10)")
    analisador.add_argument("--origens-permitidas", "--allowed-origins", dest="origens_permitidas",
                            help="CSV list of allowed Origin headers")
    analisador.add_argument("--token-arquivo", "--token-file", dest="token_arquivo",
                            help="API bearer token file (or env REDLINE_API_TOKEN)")
    analisador.add_argument("--permitir-sem-token", "--allow-no-token", dest="permitir_sem_token", action="store_true",
                            help="Allow external bind without API token on firewall-isolated hosts")
    opcoes = analisador.parse_args(argumentos)
    if opcoes.motor == "real" and not opcoes.motor_configuracao:
        analisador.error("--motor real exige --motor-configuracao")
    if opcoes.motor != "real" and opcoes.motor_configuracao is not None:
        analisador.error("--motor-configuracao só pode ser usado com --motor real")
    if opcoes.motor != "mi300" and opcoes.mi300_config is not None:
        analisador.error("--mi300-config só pode ser usado com --motor mi300")
    return opcoes


def principal(argumentos: list[str] | None = None) -> int:
    """Monta as peças e serve até Ctrl+C.

    @param argumentos Lista de argumentos (None usa `sys.argv`).
    @return Código de saída do processo.
    @throws OSError Se a porta estiver ocupada; ValueError se o bind externo falhar na política fail-closed.
    @llmdoc Os tradutores registram na tabela padrão de `nucleo.rotas`, a mesma que o servidor resolve.
    """
    opcoes = ler_argumentos(argumentos)
    if opcoes.motor == "real":
        motor = criar_motor(opcoes.motor, opcoes.vagas, configuracao=opcoes.motor_configuracao)
    elif opcoes.motor == "mi300":
        motor = criar_motor(opcoes.motor, opcoes.vagas, config_mi300=opcoes.mi300_config or opcoes.motor_configuracao)
    else:
        motor = criar_motor(opcoes.motor, opcoes.vagas)
    token_api = carregar_token_api(opcoes.token_arquivo)
    hosts_permitidos = interpretar_lista_csv(opcoes.hosts_permitidos)
    origens_permitidas = interpretar_lista_csv(opcoes.origens_permitidas)
    registro = Registro(opcoes.banco)
    tabela = rotas.tabela_padrao
    anthropic.registrar_rotas(tabela)
    openai.registrar_rotas(tabela)
    coletor = ColetorSistema(registro, intervalo_s=1.0)
    servidor = criar_servidor(
        opcoes.endereco,
        opcoes.porta,
        motor,
        registro,
        tabela,
        silencioso=opcoes.silencioso,
        fontes_sistema=coletor.fontes,
        permitir_externo=opcoes.permitir_externo,
        hosts_permitidos=hosts_permitidos,
        origens_permitidas=origens_permitidas,
        token_api=token_api,
        permitir_sem_token=opcoes.permitir_sem_token,
    )
    coletor.iniciar()
    print(f"redline.server em http://{opcoes.endereco}:{servidor.server_address[1]}/ (motor {opcoes.motor})",
          flush=True)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        coletor.parar()
        servidor.server_close()
        registro.fechar()
    return 0


if __name__ == "__main__":
    sys.exit(principal())
