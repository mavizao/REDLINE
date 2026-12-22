"""Servidor HTTP do REDLINE.

Responsabilidades:
- Agrupar o que é próprio do REDLINE no servidor: o adaptador do motor MI300X (`backend`) e o catálogo com a troca de
  modelo (`core`). Rotas, APIs, fila, métricas e páginas são do pacote `llm-http-server`.
- Ser executado com `python -m redline.server --engine mi300|simulated`.

@package redline.server
@llmdoc O contrato entre o REDLINE e o servidor é `llm_http_server.contract`; a composição fica em `__main__.py`.
"""

import importlib.util
import sys
from pathlib import Path


def aviso_pacote_ausente() -> str | None:
    """Diz como instalar o pacote do servidor HTTP quando ele falta neste Python.

    @return Mensagem em inglês, ou None com o pacote instalado.
    @llmdoc Falta em quem atualizou o clone com `git pull` e não instalou as dependências de novo. Só procura o pacote,
            sem importá-lo.
    """
    if importlib.util.find_spec("llm_http_server") is not None:
        return None
    raiz = Path(__file__).resolve().parents[2]
    return ("[REDLINE][ERROR] The llm-http-server package is not installed in this Python environment. "
            f"Run {raiz}/deploy/install.sh again, or install only the Python packages: "
            f"{sys.executable} -m pip install -r {raiz}/requirements.txt")
