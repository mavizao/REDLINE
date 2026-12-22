"""Tabela de rotas HTTP do servidor redline.

Responsabilidades:
- Guardar o par (método, caminho) -> função de cada rota, com caminho exato ou prefixo terminado em `*`.
- Resolver uma requisição para a função certa, distinguindo caminho inexistente (404) de método não aceito (405).
- Oferecer a tabela padrão do módulo, para que `nucleo.rotas.registrar(metodo, caminho, funcao)` funcione
  como o contrato descreve.

A função de rota recebe `contexto = {"corpo", "cabecalhos", "consulta", "motor", "registro", "metodo", "caminho"}`
e devolve `{"status", "cabecalhos", "json"}`, `{"status", "cabecalhos", "sse"}` ou, só no núcleo,
`{"status", "cabecalhos", "bytes"}`.

@package redline.server.core.routes
@llmdoc Roteamento simples por igualdade ou prefixo; sem parâmetros de caminho, porque o contrato não usa.
"""

from __future__ import annotations

import threading
from typing import Callable


class Rotas:
    """Tabela de rotas com registro e resolução.

    @llmdoc Instância compartilhada entre o núcleo e os tradutores; é segura para leitura concorrente.
    """

    def __init__(self) -> None:
        """Cria a tabela vazia.

        @return None
        @llmdoc Rotas exatas ficam num dicionário; rotas de prefixo numa lista ordenada do prefixo mais longo ao mais curto.
        """
        self._exatas: dict[tuple[str, str], Callable] = {}
        self._prefixos: list[tuple[str, str, Callable]] = []
        self._trava = threading.Lock()

    def registrar(self, metodo: str, caminho: str, funcao: Callable) -> None:
        """Registra a função de uma rota.

        @param metodo Método HTTP (GET, POST...), sem diferença entre maiúsculas e minúsculas.
        @param caminho Caminho exato, ou prefixo terminado em `*` (por exemplo `/static/*`).
        @param funcao Função `funcao(contexto) -> Resposta`.
        @return None
        @throws ValueError Se a mesma rota for registrada duas vezes ou o caminho não começar com `/`.
        @llmdoc Registro duplicado é erro explícito, para que dois módulos não disputem a mesma rota em silêncio.
        """
        metodo = metodo.upper()
        if not caminho.startswith("/"):
            raise ValueError(f"route path must start with '/': {caminho!r}")
        with self._trava:
            if caminho.endswith("*"):
                prefixo = caminho[:-1]
                if any(m == metodo and p == prefixo for m, p, _ in self._prefixos):
                    raise ValueError(f"route already registered: {metodo} {caminho}")
                self._prefixos.append((metodo, prefixo, funcao))
                self._prefixos.sort(key=lambda item: len(item[1]), reverse=True)
            else:
                chave = (metodo, caminho)
                if chave in self._exatas:
                    raise ValueError(f"route already registered: {metodo} {caminho}")
                self._exatas[chave] = funcao

    def resolver(self, metodo: str, caminho: str) -> tuple[Callable | None, bool]:
        """Encontra a função de uma requisição.

        @param metodo Método HTTP da requisição.
        @param caminho Caminho da requisição, sem a consulta.
        @return Tupla (função ou None, caminho_existe); `caminho_existe` verdadeiro com função None indica 405.
        @llmdoc A rota exata vence a de prefixo; entre prefixos, vence o mais longo.
        """
        metodo = metodo.upper()
        funcao = self._exatas.get((metodo, caminho))
        if funcao is not None:
            return funcao, True
        for m, prefixo, f in self._prefixos:
            if m == metodo and caminho.startswith(prefixo):
                return f, True
        existe = any(c == caminho for _, c in self._exatas) or any(
            caminho.startswith(p) for _, p, _ in self._prefixos
        )
        return None, existe

    def metodos(self, caminho: str) -> list[str]:
        """Lista os métodos aceitos num caminho.

        @param caminho Caminho da requisição.
        @return Lista ordenada dos métodos registrados para o caminho.
        @llmdoc Usada no cabeçalho `Allow` das respostas 405.
        """
        encontrados = {m for m, c in self._exatas if c == caminho}
        encontrados.update(m for m, p, _ in self._prefixos if caminho.startswith(p))
        return sorted(encontrados)


tabela_padrao = Rotas()


def registrar(metodo: str, caminho: str, funcao: Callable) -> None:
    """Registra uma rota na tabela padrão do módulo.

    @param metodo Método HTTP.
    @param caminho Caminho exato ou prefixo terminado em `*`.
    @param funcao Função `funcao(contexto) -> Resposta`.
    @return None
    @throws ValueError Se a rota já existir.
    @llmdoc Atalho do contrato (`nucleo.rotas.registrar`); o `__main__` serve esta mesma tabela padrão.
    """
    tabela_padrao.registrar(metodo, caminho, funcao)
