"""Registro de métricas do servidor HTTP do redline: anel em memória, histórico SQLite e agregados do painel.

Responsabilidades:
- Receber amostras (`publicar`) e linhas de requisição (`registrar_requisicao`) sem travar o caminho do motor:
  as chamadas só tocam estruturas em memória sob uma trava curta; a gravação no SQLite é feita em lote,
  numa transação por segundo, por uma thread própria.
- Manter um anel de 120 s por nome para o `instantaneo()` (último valor e série recente).
- Persistir em SQLite amostras brutas de 1 s (retidas 24 h), rollup de 1 min (7 dias), rollup de 1 h (30 dias)
  e a tabela de requisições, com retenção configurável.
- Responder ao histórico (`historico`) escolhendo a resolução pela janela, à lista de requisições, à razão de
  tokens (última hora, 24 h e desde a carga) e aos agregados do painel (P95, requisições por minuto, cache,
  re-ingestão e aceitação do MTP).
- Medir o armazenamento (tamanho do banco, linhas por tabela e crescimento por dia).

Esquema SQLite:
- `amostras_segundo(nome, t, soma, contagem, maximo)`: um balde por nome e segundo inteiro.
- `amostras_minuto(...)` e `amostras_hora(...)`: mesmos campos, com `t` no início do balde.
- `requisicoes(id, hora, status, prompt, reaproveitado, saida, tok_s, duracao_ms, ttft_ms, mtp_aceitacao, extras)`.
- `tamanho_banco(t, bytes)`: uma amostra do tamanho do arquivo por hora, para o crescimento por dia.

@package redline.server.metrics.registry
@llmdoc Classe `Registro` do contrato do servidor (publicar, registrar_requisicao, instantaneo, historico,
        requisicoes, razao_tokens), mais `armazenamento`, `marcar_carga`, `descarregar` e `fechar`.
        Thread-safe: trava de memória curta para o motor e trava do banco para a gravação em lote e as leituras
        (ordem fixa: banco antes de memória). Relógio injetável (`relogio`) para os testes simularem 30 dias.
"""

from __future__ import annotations

import collections
import json
import logging
import math
import os
import sqlite3
import threading
import time
from typing import Callable

from ..backend.base import valor_publico_en

_registrador = logging.getLogger(__name__)

# Janela do histórico -> (tabela de origem, largura do balde em segundos, duração da janela em segundos).
_JANELAS = {
    "15m": ("amostras_segundo", 5, 15 * 60),
    "1h": ("amostras_segundo", 15, 3600),
    "6h": ("amostras_minuto", 60, 6 * 3600),
    "24h": ("amostras_minuto", 300, 24 * 3600),
    "7d": ("amostras_minuto", 1800, 7 * 86400),
    "30d": ("amostras_hora", 7200, 30 * 86400),
}

_CAMPOS_OBRIGATORIOS = ("status", "prompt", "reaproveitado", "saida")
_CAMPOS_OPCIONAIS = ("tok_s", "duracao_ms", "ttft_ms", "mtp_aceitacao")
_CAMPOS_REQUISICAO = ("hora",) + _CAMPOS_OBRIGATORIOS + _CAMPOS_OPCIONAIS
_TABELAS = ("amostras_segundo", "amostras_minuto", "amostras_hora", "requisicoes")

# Nome público (inglês) de cada métrica gravada. Os nomes internos ficam como estão porque são a coluna `nome` das
# tabelas `amostras_*` (renomear quebraria o histórico gravado) e vêm do evento `fim` do motor e do coletor de sistema;
# a tradução é feita só na saída (`instantaneo`, `historico`, `requisicoes` e `ColetorSistema.fontes`).
NOMES_METRICAS_EN = {
    "fila": "queue",
    "tempo_por_token_ms": "time_per_token_ms",
    "mtp_aceitacao": "mtp_acceptance",
    "engram_faltas": "engram_misses",
    "engram_espera_ms": "engram_wait_ms",
    "duracao_ms": "duration_ms",
    "preparo_ms": "prep_ms",
    "ttft_com_preparo_ms": "ttft_with_prep_ms",
    "gpu_uso_pct": "gpu_usage_pct",
    "gpu_mem_dedicada_gb": "gpu_mem_dedicated_gb",
    "gpu_mem_compartilhada_gb": "gpu_mem_shared_gb",
    "potencia_w": "power_w",
    "ram_usada_gb": "ram_used_gb",
    "disco_leitura_mb_s": "disk_read_mb_s",
    "disco_escrita_mb_s": "disk_write_mb_s",
    "npu_uso_pct": "npu_usage_pct",
}

# Chave pública (inglês) de cada campo da linha de requisição. As colunas da tabela `requisicoes` e as chaves já
# gravadas em `extras` continuam em português no banco; a tradução é feita na serialização de `requisicoes()`.
_CHAVES_REQUISICAO_EN = {
    **NOMES_METRICAS_EN,
    "hora": "time",
    "reaproveitado": "reused",
    "saida": "output",
    "temperatura": "temperature",
    "motivo": "reason",
    "modelo": "model",
    "vaga": "slot",
    "espera_entrada_ms": "admission_wait_ms",
    "diagnostico_ferramentas": "tool_diagnostics",
    "preaquecimento_engram": "engram_prewarm",
    "reingestao": "reingestion",
}

# Nome público (inglês) de cada tabela nos contadores de `armazenamento()`.
_TABELAS_EN = {
    "amostras_segundo": "samples_second",
    "amostras_minuto": "samples_minute",
    "amostras_hora": "samples_hour",
    "requisicoes": "requests",
}


def nome_metrica_en(nome: str) -> str:
    """Devolve o nome público (inglês) de uma métrica gravada.

    @param nome Nome interno da métrica (o mesmo do banco e do `publicar`).
    @return O nome em inglês; nomes já em inglês ou desconhecidos voltam iguais.
    @llmdoc Ponto único da tradução dos nomes de métrica nas respostas da API.
    """
    return NOMES_METRICAS_EN.get(nome, nome)


def _linha_requisicao_en(linha: dict) -> dict:
    """Converte uma linha de requisição (colunas e extras em português) para as chaves públicas em inglês.

    @param linha Linha como guardada na memória ou lida do banco.
    @return Cópia com as chaves traduzidas e o `motivo` no valor público em inglês (`reason`: `end_turn`,
            `max_tokens`, `stop_sequence`, `tool_call`, `error`, `cancelled`); os demais valores ficam como estão.
    @llmdoc Usada só na saída de `requisicoes()`; a memória e o banco continuam com os nomes das colunas e o `motivo`
            em português (`valor_publico_en("motivo_requisicao", ...)` traduz só a cópia).
    """
    return {_CHAVES_REQUISICAO_EN.get(chave, chave):
            (valor_publico_en("motivo_requisicao", valor) if chave == "motivo" else valor)
            for chave, valor in linha.items()}

# Folga para amostras atrasadas antes de fechar o rollup de um minuto.
_FOLGA_ROLLUP_S = 2
_INTERVALO_MANUTENCAO_S = 60
_INTERVALO_TAMANHO_S = 3600


class Registro:
    """Registro de métricas com anel em memória, gravação em lote no SQLite e agregados do painel.

    @llmdoc Ponto único de métricas do servidor. `publicar` e `registrar_requisicao` são baratas (só memória);
            a thread de gravação descarrega a cada `intervalo_gravacao_s`. Com `gravacao_automatica=False`
            (testes) quem chama aciona `descarregar()` manualmente.
    """

    def __init__(
        self,
        caminho: str = os.path.join("dados", "metricas.sqlite"),
        relogio: Callable[[], float] = time.time,
        janela_anel_s: float = 120.0,
        retencao_bruta_s: int = 86400,
        retencao_minuto_s: int = 7 * 86400,
        retencao_hora_s: int = 30 * 86400,
        retencao_requisicoes_s: int = 30 * 86400,
        ultimas_n: int = 100,
        intervalo_gravacao_s: float = 1.0,
        gravacao_automatica: bool = True,
    ) -> None:
        """Abre (ou cria) o banco, carrega o estado necessário e, se pedido, inicia a thread de gravação.

        @param caminho Caminho do arquivo SQLite; a pasta é criada se faltar.
        @param relogio Função que devolve o instante atual em segundos (época); injetável nos testes.
        @param janela_anel_s Duração da série em memória por nome, usada no `instantaneo()`.
        @param retencao_bruta_s Retenção das amostras de 1 s.
        @param retencao_minuto_s Retenção do rollup de 1 min.
        @param retencao_hora_s Retenção do rollup de 1 h.
        @param retencao_requisicoes_s Retenção da tabela de requisições.
        @param ultimas_n Quantidade de requisições recentes usada nos agregados do painel.
        @param intervalo_gravacao_s Intervalo entre transações da thread de gravação.
        @param gravacao_automatica Se verdadeiro, inicia a thread de gravação; se falso, use `descarregar()`.
        @return None
        @throws ValueError Se algum parâmetro numérico não for positivo.
        @llmdoc Construtor. Usa modo WAL e `check_same_thread=False`; toda operação no banco passa por `_trava_banco`.
        """
        for rotulo, valor in (
            ("janela_anel_s", janela_anel_s), ("retencao_bruta_s", retencao_bruta_s),
            ("retencao_minuto_s", retencao_minuto_s), ("retencao_hora_s", retencao_hora_s),
            ("retencao_requisicoes_s", retencao_requisicoes_s), ("ultimas_n", ultimas_n),
            ("intervalo_gravacao_s", intervalo_gravacao_s),
        ):
            if not valor > 0:
                raise ValueError(f"{rotulo} must be positive, got {valor!r}")

        self._caminho = caminho
        self._relogio = relogio
        self._janela_anel_s = float(janela_anel_s)
        self._retencao = {
            "amostras_segundo": int(retencao_bruta_s),
            "amostras_minuto": int(retencao_minuto_s),
            "amostras_hora": int(retencao_hora_s),
            "requisicoes": int(retencao_requisicoes_s),
        }
        self._ultimas_n = int(ultimas_n)
        self._intervalo_gravacao_s = float(intervalo_gravacao_s)

        self._trava_memoria = threading.Lock()
        self._trava_banco = threading.Lock()

        # Estado em memória (protegido por _trava_memoria).
        self._aneis: dict[str, collections.deque] = {}
        self._pendentes_amostras: dict[tuple[str, int], list[float]] = {}
        self._pendentes_requisicoes: list[dict] = []
        self._recentes: collections.deque = collections.deque(maxlen=self._ultimas_n)
        self._horas_ultimo_minuto: collections.deque = collections.deque()
        self._carga = float(relogio())
        self._armazenamento: dict | None = None
        self._ultimo_erro: str | None = None

        # Estado da manutenção (protegido por _trava_banco).
        self._minuto_feito: int | None = None
        self._hora_feita: int | None = None
        self._ultima_manutencao = -math.inf
        self._ultima_amostra_tamanho = -math.inf

        pasta = os.path.dirname(os.path.abspath(caminho))
        os.makedirs(pasta, exist_ok=True)
        self._conexao = sqlite3.connect(caminho, check_same_thread=False, isolation_level=None)
        self._criar_esquema()
        self._carregar_estado()

        self._parar = threading.Event()
        self._thread: threading.Thread | None = None
        if gravacao_automatica:
            self._thread = threading.Thread(target=self._laco_gravacao, name="registro-metricas", daemon=True)
            self._thread.start()

    # ------------------------------------------------------------------ contrato

    def publicar(self, nome: str, valor: float, instante: float | None = None) -> None:
        """Publica uma amostra de uma métrica.

        @param nome Nome da métrica (ver a lista do contrato).
        @param valor Valor numérico finito.
        @param instante Instante da amostra em segundos; `None` usa o relógio.
        @return None
        @throws TypeError Se o nome não for texto ou o valor não for número.
        @throws ValueError Se o nome for vazio ou o valor não for finito.
        @llmdoc Caminho quente: só memória. Agrega no balde pendente (nome, segundo) e no anel de 120 s.
        """
        if not isinstance(nome, str):
            raise TypeError(f"metric name must be text, got {type(nome).__name__}")
        if not nome:
            raise ValueError("empty metric name")
        if isinstance(valor, bool) or not isinstance(valor, (int, float)):
            raise TypeError(f"value of {nome} must be a number, got {type(valor).__name__}")
        valor = float(valor)
        if not math.isfinite(valor):
            raise ValueError(f"value of {nome} is not finite: {valor!r}")
        t = float(self._relogio()) if instante is None else float(instante)
        segundo = int(math.floor(t))
        with self._trava_memoria:
            anel = self._aneis.get(nome)
            if anel is None:
                anel = self._aneis[nome] = collections.deque()
            anel.append((t, valor))
            limite = t - self._janela_anel_s
            while anel and anel[0][0] < limite:
                anel.popleft()
            balde = self._pendentes_amostras.get((nome, segundo))
            if balde is None:
                self._pendentes_amostras[(nome, segundo)] = [valor, 1.0, valor]
            else:
                balde[0] += valor
                balde[1] += 1.0
                if valor > balde[2]:
                    balde[2] = valor

    def registrar_requisicao(self, linha: dict) -> None:
        """Registra uma requisição concluída (ou com erro).

        @param linha Dicionário com `status`, `prompt`, `reaproveitado` e `saida` (obrigatórios), `hora`
               (opcional, padrão o relógio), `tok_s`, `duracao_ms`, `ttft_ms` e `mtp_aceitacao` (opcionais,
               podem ser `None`) e, opcionalmente, `reingestao` (bool explícito do motor). Outras chaves
               (por exemplo `id`, `modelo`, `motivo`) vão para `extras` e voltam em `requisicoes()`.
        @return None
        @throws KeyError Se faltar campo obrigatório.
        @throws TypeError Se um campo numérico não for número.
        @llmdoc Caminho quente: só memória. A linha entra na fila pendente e nos agregados recentes.
        """
        normal = self._normalizar_requisicao(linha)
        with self._trava_memoria:
            self._pendentes_requisicoes.append(normal)
            self._recentes.append(normal)
            self._horas_ultimo_minuto.append(normal["hora"])

    def instantaneo(self) -> dict:
        """Devolve o retrato atual para o SSE do painel.

        @return `{"now": t, "metrics": {nome: {"last": v, "timestamp": t, "series": [[t, v], ...]}},
                 "aggregates": {...}, "storage": {...} | None, "write_error": str | None}`.
                 A série cobre os últimos `janela_anel_s` (120 s). `aggregates` vem de `_agregados()`.
                 `storage` é o último cálculo da manutenção (renovado a cada minuto). O nome de cada métrica sai
                 em inglês (`nome_metrica_en`).
        @llmdoc Só memória; não toca o banco. Seguro para chamar a cada segundo.
        """
        agora = float(self._relogio())
        limite = agora - self._janela_anel_s
        with self._trava_memoria:
            metricas = {}
            for nome, anel in self._aneis.items():
                while anel and anel[0][0] < limite:
                    anel.popleft()
                if not anel:
                    continue
                ultimo_t, ultimo_v = anel[-1]
                metricas[nome_metrica_en(nome)] = {
                    "last": ultimo_v,
                    "timestamp": ultimo_t,
                    "series": [[t, v] for t, v in anel],
                }
            agregados = self._agregados(agora)
            armazenamento = dict(self._armazenamento) if self._armazenamento is not None else None
            erro = self._ultimo_erro
        return {
            "now": agora,
            "metrics": metricas,
            "aggregates": agregados,
            "storage": armazenamento,
            "write_error": erro,
        }

    def historico(self, janela: str) -> dict:
        """Devolve o histórico agregado por balde para uma janela.

        @param janela Uma de `15m`, `1h`, `6h`, `24h`, `7d`, `30d`.
        @return `{nome: [[t_inicio_balde, media, maximo], ...]}` em ordem de tempo, com o nome da métrica em inglês
                (`nome_metrica_en`). A resolução é escolhida pela
                janela: 15m (balde 5 s) e 1h (15 s) vêm das amostras de 1 s; 6h (1 min), 24h (5 min) e 7d (30 min)
                vêm do rollup de 1 min; 30d (2 h) vem do rollup de 1 h. Amostras ainda não gravadas (menos de
                1 s) e minutos ou horas ainda abertos não entram.
        @throws ValueError Se a janela não for conhecida.
        @llmdoc Leitura sob a trava do banco. A média é ponderada pela contagem (soma/contagem).
        """
        if janela not in _JANELAS:
            raise ValueError(f"unknown window {janela!r}; use one of {', '.join(_JANELAS)}")
        tabela, balde, duracao = _JANELAS[janela]
        inicio = int(math.floor(float(self._relogio()) - duracao))
        sql = (
            f"SELECT nome, (t / {balde}) * {balde} AS b, SUM(soma) / SUM(contagem), MAX(maximo) "
            f"FROM {tabela} WHERE t >= ? GROUP BY nome, b ORDER BY nome, b"
        )
        resultado: dict[str, list] = {}
        with self._trava_banco:
            for nome, b, media, maximo in self._conexao.execute(sql, (inicio,)):
                resultado.setdefault(nome_metrica_en(nome), []).append([b, media, maximo])
        return resultado

    def requisicoes(self, limite: int = 50) -> list[dict]:
        """Devolve as requisições mais recentes, da mais nova para a mais antiga.

        @param limite Quantidade máxima de linhas.
        @return Lista de dicionários com os campos de `registrar_requisicao` (extras incluídos), com as chaves em
                inglês (`_CHAVES_REQUISICAO_EN`: `time`, `reused`, `output`, `duration_ms`, `reason`...).
        @throws ValueError Se o limite não for positivo.
        @llmdoc Junta as pendentes (ainda não gravadas) com o banco, sob as duas travas, sem duplicar. As colunas e os
                extras gravados continuam em português; só a saída é traduzida.
        """
        if not isinstance(limite, int) or limite <= 0:
            raise ValueError(f"limit must be a positive integer, got {limite!r}")
        colunas = ", ".join(_CAMPOS_REQUISICAO)
        with self._trava_banco:
            with self._trava_memoria:
                pendentes = [dict(r) for r in reversed(self._pendentes_requisicoes[-limite:])]
            faltam = limite - len(pendentes)
            linhas = []
            if faltam > 0:
                linhas = self._conexao.execute(
                    f"SELECT {colunas}, extras FROM requisicoes ORDER BY id DESC LIMIT ?", (faltam,)
                ).fetchall()
        saida = pendentes
        for linha in linhas:
            registro = dict(zip(_CAMPOS_REQUISICAO, linha[:-1]))
            if linha[-1]:
                registro.update(json.loads(linha[-1]))
            saida.append(registro)
        return [_linha_requisicao_en(linha) for linha in saida]

    def razao_tokens(self) -> dict:
        """Devolve a divisão dos tokens em gerados, prefill novo e em cache.

        @return `{"last_hour": {...}, "last_24h": {...}, "since_load": {...}, "loaded_at": t}`, cada período com
                `generated` (soma de `saida`), `new_prefill` (soma de `prompt - reaproveitado`), `cached` (soma
                de `reaproveitado`) e `requests`. A carga é a criação do registro ou o último `marcar_carga()`.
        @llmdoc Soma o banco e as pendentes sob as duas travas, para não perder nem duplicar linhas.
        """
        agora = float(self._relogio())
        with self._trava_memoria:
            carga = self._carga
        periodos = {"last_hour": agora - 3600, "last_24h": agora - 86400, "since_load": carga}
        resultado: dict = {"loaded_at": carga}
        with self._trava_banco:
            with self._trava_memoria:
                pendentes = list(self._pendentes_requisicoes)
            for rotulo, desde in periodos.items():
                gerados, novo, cache, n = self._conexao.execute(
                    "SELECT COALESCE(SUM(saida), 0), COALESCE(SUM(prompt - reaproveitado), 0), "
                    "COALESCE(SUM(reaproveitado), 0), COUNT(*) FROM requisicoes WHERE hora >= ?",
                    (desde,),
                ).fetchone()
                for r in pendentes:
                    if r["hora"] >= desde:
                        gerados += r["saida"]
                        novo += r["prompt"] - r["reaproveitado"]
                        cache += r["reaproveitado"]
                        n += 1
                resultado[rotulo] = {"generated": gerados, "new_prefill": novo, "cached": cache, "requests": n}
        return resultado

    # ------------------------------------------------------------------ extras públicos

    def marcar_carga(self, instante: float | None = None) -> None:
        """Marca o instante da carga do modelo, base do período `since_load` de `razao_tokens()`.

        @param instante Instante da carga; `None` usa o relógio.
        @return None
        @llmdoc Chamado pelo núcleo quando o motor recarrega o modelo sem recriar o registro.
        """
        t = float(self._relogio()) if instante is None else float(instante)
        with self._trava_memoria:
            self._carga = t

    def armazenamento(self) -> dict:
        """Mede o armazenamento agora (sem esperar a manutenção).

        @return `{"bytes": int, "rows": {tabela: int}, "growth_bytes_per_day": float | None,
                 "rows_last_24h": {tabela: int}, "retention_s": {tabela: int}, "measured_at": t}`, com a tabela pelo
                 nome público em inglês (`samples_second`, `samples_minute`, `samples_hour`, `requests`). O
                 crescimento por dia é `None` enquanto não houver ao menos 1 h de amostras do tamanho do arquivo.
        @llmdoc Leitura sob a trava do banco; também atualiza o valor guardado para o `instantaneo()`.
        """
        with self._trava_banco:
            medida = self._medir_armazenamento(float(self._relogio()))
        with self._trava_memoria:
            self._armazenamento = medida
        return dict(medida)

    def descarregar(self) -> None:
        """Grava as pendências numa transação e roda a manutenção devida (rollup, retenção e tamanho).

        @return None
        @throws sqlite3.Error Se a gravação falhar; as pendências voltam para a fila.
        @llmdoc Usado pela thread de gravação, pelos testes (com `gravacao_automatica=False`) e por `fechar()`.
        """
        with self._trava_banco:
            self._descarregar_sob_trava()

    def fechar(self) -> None:
        """Para a thread de gravação, descarrega o que falta e fecha o banco.

        @return None
        @llmdoc Idempotente; depois dele o registro não deve mais ser usado.
        """
        self._parar.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        with self._trava_banco:
            if self._conexao is None:
                return
            self._descarregar_sob_trava()
            self._conexao.close()
            self._conexao = None

    def __enter__(self) -> "Registro":
        """Permite usar o registro num bloco `with`.

        @return O próprio registro.
        @llmdoc Contrato de gerenciador de contexto.
        """
        return self

    def __exit__(self, *excecao) -> None:
        """Fecha o registro ao sair do bloco `with`.

        @param excecao Tipo, valor e traceback da exceção, se houver.
        @return None
        @llmdoc Contrato de gerenciador de contexto; chama `fechar()`.
        """
        self.fechar()

    # ------------------------------------------------------------------ internos

    def _criar_esquema(self) -> None:
        """Cria as tabelas e índices se faltarem e liga o modo WAL.

        @return None
        @llmdoc Chamado só no construtor.
        """
        c = self._conexao
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=NORMAL")
        for tabela in ("amostras_segundo", "amostras_minuto", "amostras_hora"):
            c.execute(
                f"CREATE TABLE IF NOT EXISTS {tabela} (nome TEXT NOT NULL, t INTEGER NOT NULL, soma REAL NOT NULL, "
                f"contagem REAL NOT NULL, maximo REAL NOT NULL, PRIMARY KEY (nome, t)) WITHOUT ROWID"
            )
            c.execute(f"CREATE INDEX IF NOT EXISTS {tabela}_t ON {tabela}(t)")
        c.execute(
            "CREATE TABLE IF NOT EXISTS requisicoes (id INTEGER PRIMARY KEY AUTOINCREMENT, hora REAL NOT NULL, "
            "status INTEGER NOT NULL, prompt INTEGER NOT NULL, reaproveitado INTEGER NOT NULL, saida INTEGER NOT NULL, "
            "tok_s REAL, duracao_ms REAL, ttft_ms REAL, mtp_aceitacao REAL, extras TEXT)"
        )
        c.execute("CREATE INDEX IF NOT EXISTS requisicoes_hora ON requisicoes(hora)")
        c.execute("CREATE TABLE IF NOT EXISTS tamanho_banco (t INTEGER PRIMARY KEY, bytes INTEGER NOT NULL)")

    def _carregar_estado(self) -> None:
        """Recupera do banco o ponto dos rollups e as últimas requisições para os agregados.

        @return None
        @llmdoc Chamado só no construtor; permite reiniciar o servidor sem perder agregados nem refazer rollups.
        """
        c = self._conexao
        (ultimo_minuto,) = c.execute("SELECT MAX(t) FROM amostras_minuto").fetchone()
        if ultimo_minuto is not None:
            self._minuto_feito = int(ultimo_minuto) + 60
        else:
            (primeiro,) = c.execute("SELECT MIN(t) FROM amostras_segundo").fetchone()
            self._minuto_feito = None if primeiro is None else (int(primeiro) // 60) * 60
        (ultima_hora,) = c.execute("SELECT MAX(t) FROM amostras_hora").fetchone()
        if ultima_hora is not None:
            self._hora_feita = int(ultima_hora) + 3600
        else:
            (primeiro,) = c.execute("SELECT MIN(t) FROM amostras_minuto").fetchone()
            self._hora_feita = None if primeiro is None else (int(primeiro) // 3600) * 3600
        colunas = ", ".join(_CAMPOS_REQUISICAO)
        linhas = c.execute(
            f"SELECT {colunas}, extras FROM requisicoes ORDER BY id DESC LIMIT ?", (self._ultimas_n,)
        ).fetchall()
        for linha in reversed(linhas):
            registro = dict(zip(_CAMPOS_REQUISICAO, linha[:-1]))
            if linha[-1]:
                registro.update(json.loads(linha[-1]))
            self._recentes.append(registro)

    def _normalizar_requisicao(self, linha: dict) -> dict:
        """Valida e normaliza uma linha de requisição.

        @param linha Linha recebida em `registrar_requisicao`.
        @return Cópia com `hora` preenchida e números convertidos.
        @throws KeyError Se faltar campo obrigatório.
        @throws TypeError Se a linha não for dicionário ou um campo numérico não for número.
        @llmdoc Não aceita valor padrão silencioso para campo obrigatório.
        """
        if not isinstance(linha, dict):
            raise TypeError(f"request row must be a dict, got {type(linha).__name__}")
        faltando = [c for c in _CAMPOS_OBRIGATORIOS if c not in linha]
        if faltando:
            raise KeyError(f"request row missing {', '.join(faltando)}")
        normal = dict(linha)
        normal["hora"] = float(self._relogio()) if linha.get("hora") is None else self._numero("hora", linha["hora"])
        for campo in _CAMPOS_OBRIGATORIOS:
            normal[campo] = int(self._numero(campo, linha[campo]))
        for campo in _CAMPOS_OPCIONAIS:
            valor = linha.get(campo)
            normal[campo] = None if valor is None else self._numero(campo, valor)
        if "reingestao" in linha and not isinstance(linha["reingestao"], bool):
            raise TypeError(f"reingestao must be a bool, got {type(linha['reingestao']).__name__}")
        return normal

    @staticmethod
    def _numero(campo: str, valor) -> float:
        """Converte um valor numérico, recusando o que não for número.

        @param campo Nome do campo, para a mensagem de erro.
        @param valor Valor recebido.
        @return O valor como float.
        @throws TypeError Se não for número (bool também é recusado).
        @llmdoc Auxiliar de `_normalizar_requisicao`.
        """
        if isinstance(valor, bool) or not isinstance(valor, (int, float)):
            raise TypeError(f"field {campo} must be a number, got {type(valor).__name__}")
        return float(valor)

    def _agregados(self, agora: float) -> dict:
        """Calcula os agregados do painel sobre as últimas N requisições (chamado com a trava de memória).

        @param agora Instante atual.
        @return `{"sample": n, "p95_total_ms", "p95_ttft_ms", "requests_per_minute",
                 "cache_reuse_rate", "reingestion_rate", "mtp_acceptance_avg"}`. Cada valor é `None`
                 quando não há dado para ele. A taxa de reaproveitamento é soma(reaproveitado)/soma(prompt).
                 A re-ingestão é a fração das requisições com prompt que leram o prompt inteiro de novo (campo
                 `reingestao` do motor, ou `reaproveitado == 0` quando ele não vier). O P95 é por posto mais próximo.
        @llmdoc Só memória. Requisições por minuto contam as horas do último minuto, sem o limite de N.
        """
        limite = agora - 60.0
        while self._horas_ultimo_minuto and self._horas_ultimo_minuto[0] < limite:
            self._horas_ultimo_minuto.popleft()
        recentes = list(self._recentes)
        soma_prompt = sum(r["prompt"] for r in recentes)
        soma_cache = sum(r["reaproveitado"] for r in recentes)
        com_prompt = [r for r in recentes if r["prompt"] > 0]
        reingestoes = sum(1 for r in com_prompt if r.get("reingestao", r["reaproveitado"] == 0))
        mtp = [r["mtp_aceitacao"] for r in recentes if r["mtp_aceitacao"] is not None]
        return {
            "sample": len(recentes),
            "p95_total_ms": _p95([r["duracao_ms"] for r in recentes if r["duracao_ms"] is not None]),
            "p95_ttft_ms": _p95([r["ttft_ms"] for r in recentes if r["ttft_ms"] is not None]),
            "requests_per_minute": sum(1 for h in self._horas_ultimo_minuto if h <= agora),
            "cache_reuse_rate": soma_cache / soma_prompt if soma_prompt > 0 else None,
            "reingestion_rate": reingestoes / len(com_prompt) if com_prompt else None,
            "mtp_acceptance_avg": sum(mtp) / len(mtp) if mtp else None,
        }

    def _laco_gravacao(self) -> None:
        """Laço da thread de gravação: descarrega a cada intervalo até `fechar()`.

        @return None
        @llmdoc Falha de gravação é registrada no log e em `write_error` do `instantaneo()`; as pendências
                voltam para a fila e são tentadas de novo no próximo ciclo.
        """
        while not self._parar.wait(self._intervalo_gravacao_s):
            try:
                self.descarregar()
            except sqlite3.Error:
                _registrador.exception("failed to write metrics to %s", self._caminho)

    def _descarregar_sob_trava(self) -> None:
        """Grava as pendências e roda a manutenção (exige a trava do banco).

        @return None
        @throws sqlite3.Error Se a gravação falhar; as pendências são devolvidas à fila.
        @llmdoc Uma transação para amostras e requisições; rollups, retenção e tamanho rodam em seguida.
        """
        with self._trava_memoria:
            amostras = self._pendentes_amostras
            requisicoes = self._pendentes_requisicoes
            self._pendentes_amostras = {}
            self._pendentes_requisicoes = []
        agora = float(self._relogio())
        c = self._conexao
        try:
            if amostras or requisicoes:
                c.execute("BEGIN")
                c.executemany(
                    "INSERT INTO amostras_segundo (nome, t, soma, contagem, maximo) VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(nome, t) DO UPDATE SET soma = soma + excluded.soma, "
                    "contagem = contagem + excluded.contagem, maximo = MAX(maximo, excluded.maximo)",
                    [(n, t, b[0], b[1], b[2]) for (n, t), b in amostras.items()],
                )
                c.executemany(
                    "INSERT INTO requisicoes (hora, status, prompt, reaproveitado, saida, tok_s, duracao_ms, "
                    "ttft_ms, mtp_aceitacao, extras) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [self._linha_banco(r) for r in requisicoes],
                )
                c.execute("COMMIT")
            self._rolar(agora, {t for (_, t) in amostras})
            if agora - self._ultima_manutencao >= _INTERVALO_MANUTENCAO_S:
                self._manter(agora)
                self._ultima_manutencao = agora
        except sqlite3.Error as erro:
            if c.in_transaction:
                c.execute("ROLLBACK")
            with self._trava_memoria:
                for chave, balde in amostras.items():
                    atual = self._pendentes_amostras.get(chave)
                    if atual is None:
                        self._pendentes_amostras[chave] = balde
                    else:
                        atual[0] += balde[0]
                        atual[1] += balde[1]
                        atual[2] = max(atual[2], balde[2])
                self._pendentes_requisicoes[:0] = requisicoes
                self._ultimo_erro = f"{type(erro).__name__}: {erro}"
            raise
        with self._trava_memoria:
            self._ultimo_erro = None

    @staticmethod
    def _linha_banco(r: dict) -> tuple:
        """Converte uma requisição normalizada na tupla do INSERT.

        @param r Requisição normalizada.
        @return Tupla na ordem das colunas, com as chaves extras em JSON (ou `None`).
        @llmdoc Auxiliar de `_descarregar_sob_trava`.
        """
        extras = {k: v for k, v in r.items() if k not in _CAMPOS_REQUISICAO}
        return tuple(r[c] for c in _CAMPOS_REQUISICAO) + (json.dumps(extras, ensure_ascii=False) if extras else None,)

    def _rolar(self, agora: float, segundos_gravados: set[int]) -> None:
        """Fecha os rollups de 1 min e 1 h devidos e refaz os baldes atingidos por amostras atrasadas.

        @param agora Instante atual.
        @param segundos_gravados Segundos das amostras que acabaram de ser gravadas.
        @return None
        @llmdoc Um minuto fecha quando `agora` passa do fim dele mais uma folga de 2 s; uma hora fecha quando todos
                os minutos dela fecharam. Amostra atrasada (antes do ponto já fechado, dentro da retenção bruta)
                faz o minuto e a hora dela serem recalculados.
        """
        c = self._conexao
        limite_minuto = (int(math.floor(agora - _FOLGA_ROLLUP_S)) // 60) * 60
        if self._minuto_feito is None:
            (primeiro,) = c.execute("SELECT MIN(t) FROM amostras_segundo").fetchone()
            self._minuto_feito = limite_minuto if primeiro is None else min((int(primeiro) // 60) * 60, limite_minuto)
        piso_bruto = agora - self._retencao["amostras_segundo"]
        minutos_refazer = sorted({
            (t // 60) * 60 for t in segundos_gravados if t < self._minuto_feito and t >= piso_bruto
        })
        c.execute("BEGIN")
        try:
            sql_minuto = (
                "INSERT OR REPLACE INTO amostras_minuto (nome, t, soma, contagem, maximo) "
                "SELECT nome, (t / 60) * 60, SUM(soma), SUM(contagem), MAX(maximo) FROM amostras_segundo "
                "WHERE t >= ? AND t < ? GROUP BY nome, (t / 60) * 60"
            )
            for m in minutos_refazer:
                c.execute(sql_minuto, (m, m + 60))
            if limite_minuto > self._minuto_feito:
                c.execute(sql_minuto, (self._minuto_feito, limite_minuto))
                self._minuto_feito = limite_minuto

            limite_hora = (self._minuto_feito // 3600) * 3600
            if self._hora_feita is None:
                (primeiro,) = c.execute("SELECT MIN(t) FROM amostras_minuto").fetchone()
                self._hora_feita = limite_hora if primeiro is None else min((int(primeiro) // 3600) * 3600, limite_hora)
            horas_refazer = sorted({(m // 3600) * 3600 for m in minutos_refazer if m < self._hora_feita})
            sql_hora = (
                "INSERT OR REPLACE INTO amostras_hora (nome, t, soma, contagem, maximo) "
                "SELECT nome, (t / 3600) * 3600, SUM(soma), SUM(contagem), MAX(maximo) FROM amostras_minuto "
                "WHERE t >= ? AND t < ? GROUP BY nome, (t / 3600) * 3600"
            )
            for h in horas_refazer:
                c.execute(sql_hora, (h, h + 3600))
            if limite_hora > self._hora_feita:
                c.execute(sql_hora, (self._hora_feita, limite_hora))
                self._hora_feita = limite_hora
            c.execute("COMMIT")
        except sqlite3.Error:
            c.execute("ROLLBACK")
            raise

    def _manter(self, agora: float) -> None:
        """Aplica a retenção de cada tabela, amostra o tamanho do arquivo e renova o cartão de armazenamento.

        @param agora Instante atual.
        @return None
        @llmdoc Roda no máximo uma vez por minuto. O tamanho do arquivo é guardado uma vez por hora e mantido pela
                maior retenção configurada.
        """
        c = self._conexao
        c.execute("BEGIN")
        try:
            for tabela in ("amostras_segundo", "amostras_minuto", "amostras_hora"):
                c.execute(f"DELETE FROM {tabela} WHERE t < ?", (int(agora - self._retencao[tabela]),))
            c.execute("DELETE FROM requisicoes WHERE hora < ?", (agora - self._retencao["requisicoes"],))
            c.execute("DELETE FROM tamanho_banco WHERE t < ?", (int(agora - max(self._retencao.values())),))
            if agora - self._ultima_amostra_tamanho >= _INTERVALO_TAMANHO_S:
                c.execute(
                    "INSERT OR REPLACE INTO tamanho_banco (t, bytes) VALUES (?, ?)",
                    (int(agora), self._bytes_arquivo()),
                )
                self._ultima_amostra_tamanho = agora
            c.execute("COMMIT")
        except sqlite3.Error:
            c.execute("ROLLBACK")
            raise
        medida = self._medir_armazenamento(agora)
        with self._trava_memoria:
            self._armazenamento = medida

    def _bytes_arquivo(self) -> int:
        """Soma o tamanho do arquivo do banco e do WAL.

        @return Tamanho em bytes.
        @llmdoc O WAL entra porque, entre checkpoints, guarda parte dos dados.
        """
        total = 0
        for sufixo in ("", "-wal"):
            caminho = self._caminho + sufixo
            if os.path.exists(caminho):
                total += os.path.getsize(caminho)
        return total

    def _medir_armazenamento(self, agora: float) -> dict:
        """Mede tamanho, linhas por tabela e crescimento por dia (exige a trava do banco).

        @param agora Instante atual.
        @return Dicionário descrito em `armazenamento()`.
        @llmdoc O crescimento compara o tamanho atual com a amostra mais antiga dos últimos 7 dias; com menos de
                1 h de distância devolve `None` em vez de extrapolar.
        """
        c = self._conexao
        linhas = {}
        ultimas_24h = {}
        for tabela in _TABELAS:
            coluna = "hora" if tabela == "requisicoes" else "t"
            (linhas[tabela],) = c.execute(f"SELECT COUNT(*) FROM {tabela}").fetchone()
            (ultimas_24h[tabela],) = c.execute(
                f"SELECT COUNT(*) FROM {tabela} WHERE {coluna} >= ?", (agora - 86400,)
            ).fetchone()
        bytes_agora = self._bytes_arquivo()
        crescimento = None
        antiga = c.execute(
            "SELECT t, bytes FROM tamanho_banco WHERE t >= ? ORDER BY t LIMIT 1", (int(agora - 7 * 86400),)
        ).fetchone()
        if antiga is not None and agora - antiga[0] >= 3600:
            crescimento = (bytes_agora - antiga[1]) * 86400.0 / (agora - antiga[0])
        return {
            "bytes": bytes_agora,
            "rows": {_TABELAS_EN[tabela]: n for tabela, n in linhas.items()},
            "rows_last_24h": {_TABELAS_EN[tabela]: n for tabela, n in ultimas_24h.items()},
            "growth_bytes_per_day": crescimento,
            "retention_s": {_TABELAS_EN[tabela]: s for tabela, s in self._retencao.items()},
            "measured_at": agora,
        }


def _p95(valores: list[float]) -> float | None:
    """Calcula o percentil 95 pelo método do posto mais próximo.

    @param valores Valores numéricos.
    @return O P95, ou `None` se a lista estiver vazia.
    @llmdoc Posto `ceil(0,95 * n)`; com uma única amostra devolve ela mesma.
    """
    if not valores:
        return None
    ordenados = sorted(valores)
    return ordenados[max(0, math.ceil(0.95 * len(ordenados)) - 1)]
