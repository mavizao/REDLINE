"""Pacote de métricas do servidor HTTP do redline.

Responsabilidades:
- Agrupar o registro de métricas (`registro.py`: anel em memória, SQLite com rollups e agregados do painel).
- Agrupar o coletor de sistema (`sistema.py`, de outro dono), que publica no registro.
- Agrupar o amostrador por segundo da vazão de prefill e decode dos pedidos em curso (`vazao_ao_vivo.py`), lido
  pelo SSE do painel.

O pacote não importa os submódulos por conta própria: quem usa importa `redline.server.metrics.registry`,
`redline.server.metrics.system` ou `redline.server.metrics.live_throughput` diretamente, para que um módulo não
dependa do outro na carga.

@package redline.server.metrics
@llmdoc Pacote das métricas do servidor: registro e histórico em SQLite (`registro.Registro`), coletor de
        sistema do Windows (`sistema.ColetorSistema`) e vazão ao vivo por pedido
        (`vazao_ao_vivo.AmostradorVazao`). Sem importações implícitas.
"""
