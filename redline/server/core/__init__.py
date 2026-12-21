"""Núcleo HTTP do servidor redline.

Responsabilidades:
- Expor a tabela de rotas (`rotas`), o envoltório que serializa o motor (`fila`),
  a entrega dos arquivos estáticos (`estaticos`) e o servidor HTTP com despacho e SSE (`servidor`).

@package redline.server.core
@llmdoc Pacote do núcleo; os tradutores só dependem de `rotas.registrar(metodo, caminho, funcao)`.
"""
