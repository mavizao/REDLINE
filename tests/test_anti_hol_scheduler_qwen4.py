"""Testes CPU do escalonador anti-Head-of-Line Blocking do Qwen4 MI300X.

Responsabilidades:
- Validar priorização na fila de prompts curtos e hits de cache (`<= 4096` tokens novos) à frente de prefills frios
  multi-chunk (`_retirar_fila_com_prioridade_curta`), preservando ordem FIFO dentro de cada classe.
- Validar garantia anti-starvation após `MAX_FURAFILA_CURTOS_POR_LONGO_QWEN4` saltos consecutivos.
- Provar no `_loop_escalonador` real em CPU a admissão de pedidos curtos/cache-hit entre chunks de um
  `prefill_em_curso` longo tanto com `ativos` vazio quanto com `ativos` não vazio (reproduzindo o cenário live de
  155k frio travando agentes curtos/cache-hit).
- Validar revalidação de estimativa ao vivo sob `_trava_gpu` quando dois pedidos disputam o mesmo slot de cache e
  dreno seguro de cancelamentos em `_admitir_curtos_entre_chunks`.

@package redline.tests.anti_hol_scheduler_qwen4
@llmdoc Roda 100% em CPU pura sem GPU nem pesos em disco, exercitando os métodos reais de `MotorQwen4MI300`.
"""
from __future__ import annotations

import queue
import threading
from collections import deque
from types import SimpleNamespace
from typing import Any

import pytest

from redline.engine.qwen4_engine import (
    LIMIAR_PREFILL_CURTO_COALESCENCIA,
    LIMIAR_PREFILL_CURTO_PRIORIDADE_QWEN4,
    MAX_FURAFILA_CURTOS_POR_LONGO_QWEN4,
    EstadoSlotQwen4,
    MotorQwen4MI300,
    _PrefillEmCursoQwen4,
    _TrabalhoQwen4,
)
from motor_simulado import motor_vazio


def _criar_motor_anti_hol_cpu(vagas: int = 8) -> MotorQwen4MI300:
    """Instancia `MotorQwen4MI300` leve em CPU com a estrutura real do escalonador e slots.

    @param vagas Número de vagas físicas simuladas.
    @return Instância pronta para testar `_retirar_fila_com_prioridade_curta`, `_admitir_curtos_entre_chunks` e
            `_loop_escalonador`.
    @llmdoc Mantém o método real `_admitir_e_prefillar_trabalho` intacto (sem sobrescrita) para exercitar o fluxo
            completo de produção no `_loop_escalonador`.
    """
    m = motor_vazio(MotorQwen4MI300)
    m.vagas = vagas
    m.contexto_max = 262144
    m._slots = [EstadoSlotQwen4(slot_id=i) for i in range(vagas)]
    m._fila_trabalhos = deque()
    m._trava_escalonador = threading.Lock()
    m._cond_escalonador = threading.Condition(m._trava_escalonador)
    m._trava_gpu = threading.Lock()
    m._encerrando = False
    m._fechado = False
    m._em_curso_gpu = 0
    m._tem_mtp = False
    m._lib_dec = object()
    m._lib_hip = object()
    m._voo_megagrafo_b1 = None
    m._voo_megagrafo_lote = None
    m._coalescer_admissao_curta = True
    m._limiar_prefill_curto_coalescencia = LIMIAR_PREFILL_CURTO_COALESCENCIA
    m._orcamento_prefill_curto_coalescencia = 4096
    m._priorizar_prefill_curto = True
    m._limiar_prefill_curto_prioridade = LIMIAR_PREFILL_CURTO_PRIORIDADE_QWEN4
    m._max_furafila_curtos_por_longo = MAX_FURAFILA_CURTOS_POR_LONGO_QWEN4
    m._total_admissoes_prioridade_curta = 0
    m._total_admissoes_entre_chunks = 0
    m._qwen4_decode_passos_por_chunk_preemptivo = 2
    m._qwen4_decode_passos_preemp_explicito = True
    m._qwen4_a6_orcamento_decode_fracao = 0.45
    m._qwen4_a6_ema_decode_ms = 5.0
    m._log = lambda _msg: None  # type: ignore[method-assign]
    m._sincronizar_gpu_defensivo = lambda: None  # type: ignore[method-assign]
    m._acumular_lookup_compartilhado_req = lambda *_a, **_kw: None  # type: ignore[method-assign]
    m._sincronizar_ple_ngram_slot = lambda *_a, **_kw: None  # type: ignore[method-assign]
    return m


def _novo_trabalho(id_req: str, prompt_ids: list[int], *, max_tokens: int = 3) -> _TrabalhoQwen4:
    """Cria `_TrabalhoQwen4` mínimo para os testes do escalonador.

    @param id_req Identificador da requisição.
    @param prompt_ids Lista de IDs de entrada.
    @param max_tokens Limite de tokens a gerar.
    @return Instância `_TrabalhoQwen4` com fila de saída pronta.
    @llmdoc Reutilizado em todos os cenários anti-HoL e anti-starvation.
    """
    return _TrabalhoQwen4(
        id_req=id_req,
        prompt_ids=prompt_ids,
        max_tokens=max_tokens,
        temperatura=1.0,
        top_p=0.95,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=False,
        fila_saida=queue.Queue(),
    )


def test_retirar_fila_prioriza_curtos_e_cache_hits_com_anti_starvation() -> None:
    """Valida priorização de curtos/cache-hit à frente de frios longos e o teto anti-starvation.

    @return None
    @llmdoc (1) Com fila `[longo_frio_60k, curto_575, hit_96k_200novos]`, `curto_575` e `hit_96k_200novos` saem
            antes do frio longo preservando FIFO interno; (2) após `max_furafila` saltos seguidos, o longo mais
            antigo é garantido em 1º lugar (anti-starvation) e o contador zera.
    """
    m = _criar_motor_anti_hol_cpu(vagas=8)
    # Slot 2 guarda prefixo de 12.000 tokens (representando cache hit 98% de um agente longo).
    prefixo_cache = [7 + (i % 97) for i in range(12000)]
    m._slots[2].definir_tokens_em_cache(prefixo_cache)
    m._slots[2].h_alvo_ultimo = object()
    m._slots[2].ocupado = False

    longo_frio = _novo_trabalho("longo_frio", [100] * 16000)
    curto_575 = _novo_trabalho("curto_575", [20] * 575)
    hit_cache = _novo_trabalho("hit_cache", prefixo_cache + [30] * 200)
    curto_3000 = _novo_trabalho("curto_3000", [40] * 3000)

    # 1. Saque de 2 itens com `somente_curtos=False`: ambos curtos/hit passam à frente de `longo_frio`.
    with m._cond_escalonador:
        m._fila_trabalhos.extend([longo_frio, curto_575, hit_cache, curto_3000])
        sel, fura = m._retirar_fila_com_prioridade_curta(2, somente_curtos=False, furafila_atual=0)
    assert [t.id_req for t in sel] == ["curto_575", "hit_cache"]
    assert fura == 2
    assert m._total_admissoes_prioridade_curta == 2
    assert [t.id_req for t in m._fila_trabalhos] == ["longo_frio", "curto_3000"]

    # 2. Anti-starvation: limite=2 já atingido -> próximo saque de 1 item DEVE escolher `longo_frio` e zerar `fura`.
    m._max_furafila_curtos_por_longo = 2
    with m._cond_escalonador:
        sel2, fura2 = m._retirar_fila_com_prioridade_curta(1, somente_curtos=False, furafila_atual=fura)
    assert [t.id_req for t in sel2] == ["longo_frio"]
    assert fura2 == 0
    assert [t.id_req for t in m._fila_trabalhos] == ["curto_3000"]

    # 3. `somente_curtos=True` durante `prefill_em_curso`: ignora longos e respeita cota anti-starvation.
    longo_2 = _novo_trabalho("longo_2", [101] * 20000)
    curto_a = _novo_trabalho("curto_a", [21] * 400)
    curto_b = _novo_trabalho("curto_b", [22] * 400)
    curto_c = _novo_trabalho("curto_c", [23] * 400)
    with m._cond_escalonador:
        m._fila_trabalhos.clear()
        m._fila_trabalhos.extend([longo_2, curto_a, curto_b, curto_c])
        sel3, fura3 = m._retirar_fila_com_prioridade_curta(4, somente_curtos=True, furafila_atual=0)
    assert [t.id_req for t in sel3] == ["curto_a", "curto_b"]
    assert fura3 == 2
    assert [t.id_req for t in m._fila_trabalhos] == ["longo_2", "curto_c"]


def test_admissao_entre_chunks_com_ativos_vazio_elimina_hol_155k() -> None:
    """Prova no `_loop_escalonador` que agentes curtos/cache-hit entram após o chunk 1 mesmo com `ativos` vazio.

    @return None
    @llmdoc Reproduz exatamente o cenário observado na MI300X: um prefill frio multi-chunk (6 chunks) começa
            sozinho (`ativos` vazio); durante o chunk 1 chegam 1 pedido curto (`575` tokens) e 1 pedido com cache
            hit (`12k` prefixo + `200` novos). Ambos são admitidos imediatamente após o chunk 1 (NÃO após o chunk 6)
            e decodificam em `B=2` em paralelo aos chunks 2..6 do prefill longo.
    """
    m = _criar_motor_anti_hol_cpu(vagas=6)
    prefixo_cache = [11 + (i % 89) for i in range(12000)]
    m._slots[2].definir_tokens_em_cache(prefixo_cache)
    m._slots[2].h_alvo_ultimo = object()

    eventos: list[str] = []
    erros: list[BaseException] = []

    longo = _novo_trabalho("longo_155k", [9] * 24576, max_tokens=2)
    curto = _novo_trabalho("curto_575", [5] * 575, max_tokens=3)
    hit = _novo_trabalho("hit_96k", prefixo_cache + [6] * 200, max_tokens=3)
    injetou = {"ok": False}

    def _iniciar_fake(trab: _TrabalhoQwen4) -> tuple[_PrefillEmCursoQwen4 | None, bool]:
        if trab.id_req == "hit_96k":
            st = m._slots[2]
            st.ocupado = True
            inicio = len(prefixo_cache)
            limites = [(inicio, len(trab.prompt_ids))]
        else:
            st = next(s for s in m._slots if not s.ocupado and s.slot_id != 2)
            st.ocupado = True
            inicio = 0
            n = len(trab.prompt_ids)
            if n > 4096:
                limites = [(i, min(n, i + 4096)) for i in range(0, n, 4096)]
            else:
                limites = [(0, n)]
        trab.estado = st
        ctx = _PrefillEmCursoQwen4(
            estado=st,
            prompt_ids=trab.prompt_ids,
            inicio_pos=inicio,
            limites_chunks=limites,
            pos_ckpt_alvo=None,
            paginas_gpu=None,
            hist_ple_conv=None,
            estados_gdn_S={},
            hists_gdn_conv={},
            trab=trab,
        )
        eventos.append(f"init:{trab.id_req}")
        return ctx, False

    def _chunk_fake(ctx: _PrefillEmCursoQwen4) -> bool:
        assert ctx.trab is not None
        idx_agora = ctx.idx_chunk
        eventos.append(f"chunk:{ctx.trab.id_req}:{idx_agora}")
        ctx.idx_chunk += 1
        # Enquanto `longo_155k` executa o chunk 0 (sozinho, `ativos` vazio!), chegam `curto_575` e `hit_96k`.
        if ctx.trab.id_req == "longo_155k" and idx_agora == 0 and not injetou["ok"]:
            injetou["ok"] = True
            with m._cond_escalonador:
                m._fila_trabalhos.append(curto)
                m._fila_trabalhos.append(hit)
                m._cond_escalonador.notify()
        return ctx.idx_chunk < len(ctx.limites_chunks)

    def _finalizar_prefill_fake(ctx: _PrefillEmCursoQwen4) -> dict[str, Any]:
        assert ctx.trab is not None
        eventos.append(f"fin_pre:{ctx.trab.id_req}")
        return {"greedy_token": 42, "draft_tokens": []}

    def _concluir_fake(trab: _TrabalhoQwen4, st: EstadoSlotQwen4, _ini: int, _res: dict[str, Any]) -> bool:
        trab.estado = st
        trab.gerados.append(42)
        eventos.append(f"admitido:{trab.id_req}")
        return True

    def _passo_b1_fake(trab: _TrabalhoQwen4) -> None:
        eventos.append(f"dec_b1:{trab.id_req}")
        trab.gerados.append(43)
        if len(trab.gerados) >= trab.max_tokens:
            trab.concluido = True

    def _passo_lote_fake(trabs: list[_TrabalhoQwen4]) -> None:
        ids_lote = ",".join(t.id_req for t in trabs)
        eventos.append(f"dec_b{len(trabs)}:{ids_lote}")
        for tr in trabs:
            tr.gerados.append(43)
            if len(tr.gerados) >= tr.max_tokens:
                tr.concluido = True

    def _finalizar_trab_fake(trab: _TrabalhoQwen4) -> None:
        if trab.estado is not None:
            trab.estado.ocupado = False
            trab.estado = None
        trab.finalizado_saida = True
        trab.fila_saida.put(None)
        eventos.append(f"fim:{trab.id_req}")

    m._iniciar_prefill_trabalho = _iniciar_fake  # type: ignore[method-assign]
    m._executar_um_chunk_prefill_slot = _chunk_fake  # type: ignore[method-assign]
    m._finalizar_prefill_slot = _finalizar_prefill_fake  # type: ignore[method-assign]
    m._concluir_admissao_trabalho = _concluir_fake  # type: ignore[method-assign]
    m._executar_passo_b1_trabalho = _passo_b1_fake  # type: ignore[method-assign]
    m._executar_passo_lote_batched = _passo_lote_fake  # type: ignore[method-assign]
    m._finalizar_trabalho = _finalizar_trab_fake  # type: ignore[method-assign]

    def _rodar() -> None:
        try:
            m._loop_escalonador()
        except BaseException as exc:  # pragma: no cover
            erros.append(exc)

    th = threading.Thread(target=_rodar, daemon=True)
    th.start()
    try:
        with m._cond_escalonador:
            m._fila_trabalhos.append(longo)
            m._cond_escalonador.notify()
        for tr in (curto, hit, longo):
            assert tr.fila_saida.get(timeout=5.0) is None
    finally:
        with m._cond_escalonador:
            m._encerrando = True
            m._cond_escalonador.notify_all()
        th.join(timeout=5.0)

    assert not erros, f"Scheduler error: {erros}"
    assert not th.is_alive()

    # Ambos `curto_575` e `hit_96k` foram admitidos ENTRE o chunk 0 e o chunk 2 de `longo_155k` (antes do fim de `longo`!).
    idx_ch0 = eventos.index("chunk:longo_155k:0")
    idx_ch2 = eventos.index("chunk:longo_155k:2")
    idx_adm_curto = eventos.index("admitido:curto_575")
    idx_adm_hit = eventos.index("admitido:hit_96k")
    idx_fin_longo = eventos.index("admitido:longo_155k")
    assert idx_ch0 < idx_adm_curto < idx_ch2 < idx_fin_longo
    assert idx_ch0 < idx_adm_hit < idx_ch2 < idx_fin_longo
    # E decodificaram juntos em B=2 antes de `longo_155k` terminar o prefill!
    idx_dec_b2 = next(i for i, ev in enumerate(eventos) if ev.startswith("dec_b2:"))
    assert idx_dec_b2 < idx_fin_longo
    assert m._total_admissoes_entre_chunks >= 2


def test_admissao_entre_chunks_expande_lote_com_ativos_nao_vazio() -> None:
    """Prova no `_loop_escalonador` que novos pedidos curtos expandem `B=1 -> B=3` durante um prefill longo ativo.

    @return None
    @llmdoc Com `dec_0` em decode e `longo` em `prefill_em_curso`, `curto_1` e `curto_2` chegam durante a rajada A6
            e são admitidos imediatamente na próxima fronteira de chunk sem esperar os chunks restantes de `longo`.
    """
    m = _criar_motor_anti_hol_cpu(vagas=6)
    eventos: list[str] = []
    erros: list[BaseException] = []

    dec_0 = _novo_trabalho("dec_0", [1] * 64, max_tokens=12)
    longo = _novo_trabalho("longo", [9] * 24576, max_tokens=2)
    curto_1 = _novo_trabalho("curto_1", [2] * 300, max_tokens=3)
    curto_2 = _novo_trabalho("curto_2", [3] * 300, max_tokens=3)
    injetou = {"longo": False, "curtos": False}

    def _iniciar_fake(trab: _TrabalhoQwen4) -> tuple[_PrefillEmCursoQwen4 | None, bool]:
        st = next(s for s in m._slots if not s.ocupado)
        st.ocupado = True
        trab.estado = st
        n = len(trab.prompt_ids)
        limites = [(i, min(n, i + 4096)) for i in range(0, n, 4096)] if n > 4096 else [(0, n)]
        return (
            _PrefillEmCursoQwen4(
                estado=st,
                prompt_ids=trab.prompt_ids,
                inicio_pos=0,
                limites_chunks=limites,
                pos_ckpt_alvo=None,
                paginas_gpu=None,
                hist_ple_conv=None,
                estados_gdn_S={},
                hists_gdn_conv={},
                trab=trab,
            ),
            False,
        )

    def _chunk_fake(ctx: _PrefillEmCursoQwen4) -> bool:
        assert ctx.trab is not None
        idx_agora = ctx.idx_chunk
        eventos.append(f"chunk:{ctx.trab.id_req}:{idx_agora}")
        ctx.idx_chunk += 1
        if ctx.trab.id_req == "longo" and idx_agora == 0 and not injetou["curtos"]:
            injetou["curtos"] = True
            with m._cond_escalonador:
                m._fila_trabalhos.append(curto_1)
                m._fila_trabalhos.append(curto_2)
                m._cond_escalonador.notify()
        return ctx.idx_chunk < len(ctx.limites_chunks)

    def _concluir_fake(trab: _TrabalhoQwen4, st: EstadoSlotQwen4, _ini: int, _res: dict[str, Any]) -> bool:
        trab.estado = st
        trab.gerados.append(42)
        eventos.append(f"admitido:{trab.id_req}")
        return True

    def _passo_b1_fake(trab: _TrabalhoQwen4) -> None:
        eventos.append(f"dec_b1:{trab.id_req}")
        trab.gerados.append(43)
        if trab.id_req == "dec_0" and not injetou["longo"]:
            injetou["longo"] = True
            with m._cond_escalonador:
                m._fila_trabalhos.append(longo)
                m._cond_escalonador.notify()
        if len(trab.gerados) >= trab.max_tokens:
            trab.concluido = True

    def _passo_lote_fake(trabs: list[_TrabalhoQwen4]) -> None:
        eventos.append(f"dec_b{len(trabs)}:{','.join(t.id_req for t in trabs)}")
        for tr in trabs:
            tr.gerados.append(43)
            if len(tr.gerados) >= tr.max_tokens:
                tr.concluido = True

    def _finalizar_trab_fake(trab: _TrabalhoQwen4) -> None:
        if trab.estado is not None:
            trab.estado.ocupado = False
            trab.estado = None
        trab.finalizado_saida = True
        trab.fila_saida.put(None)

    m._iniciar_prefill_trabalho = _iniciar_fake  # type: ignore[method-assign]
    m._executar_um_chunk_prefill_slot = _chunk_fake  # type: ignore[method-assign]
    m._finalizar_prefill_slot = lambda _ctx: {"greedy_token": 42, "draft_tokens": []}  # type: ignore[method-assign]
    m._concluir_admissao_trabalho = _concluir_fake  # type: ignore[method-assign]
    m._executar_passo_b1_trabalho = _passo_b1_fake  # type: ignore[method-assign]
    m._executar_passo_lote_batched = _passo_lote_fake  # type: ignore[method-assign]
    m._finalizar_trabalho = _finalizar_trab_fake  # type: ignore[method-assign]

    th = threading.Thread(target=lambda: m._loop_escalonador(), daemon=True)
    th.start()
    try:
        with m._cond_escalonador:
            m._fila_trabalhos.append(dec_0)
            m._cond_escalonador.notify()
        for tr in (curto_1, curto_2, longo, dec_0):
            assert tr.fila_saida.get(timeout=5.0) is None
    finally:
        with m._cond_escalonador:
            m._encerrando = True
            m._cond_escalonador.notify_all()
        th.join(timeout=5.0)

    assert not erros
    assert not th.is_alive()
    idx_fin_longo = eventos.index("admitido:longo")
    idx_b3 = next(i for i, ev in enumerate(eventos) if ev.startswith("dec_b3:"))
    assert idx_b3 < idx_fin_longo, f"Expected B=3 before the long request finished: {eventos}"
    assert m._total_admissoes_entre_chunks >= 2


def test_admitir_curtos_entre_chunks_revalida_slot_compartilhado_e_cancelamento() -> None:
    """Valida revalidação ao vivo de conflito de slot de cache, limite de vagas e cancelamento em `_admitir_curtos_entre_chunks`.

    @return None
    @llmdoc (1) Dois pedidos de 12k que miram o MESMO slot HBM3 ocioso: o 1º é admitido (`ocupado=True`), o 2º
            passa a estimar `12.200 > 4096` na revalidação e volta limpo em `sobras` sem tocar na GPU; (2) pedido
            cancelado recebe `None` em `fila_saida` sem consumir vaga; (3) nunca excede `max_ativos - 1` (preserva a
            vaga física do `prefill_em_curso`).
    """
    m = _criar_motor_anti_hol_cpu(vagas=4)
    prefixo = [13 + (i % 71) for i in range(12000)]
    m._slots[0].ocupado = True  # vaga reservada pelo `prefill_em_curso` longo
    m._slots[1].definir_tokens_em_cache(prefixo)
    m._slots[1].h_alvo_ultimo = object()
    m._slots[1].ocupado = False

    hit_a = _novo_trabalho("hit_a", prefixo + [1] * 150)
    hit_b = _novo_trabalho("hit_b", prefixo + [2] * 150)
    canc = _novo_trabalho("canc", [5] * 200)
    canc.cancelado.set()
    curto_ok = _novo_trabalho("curto_ok", [6] * 200)
    curto_sem_vaga = _novo_trabalho("curto_sem_vaga", [7] * 200)

    iniciados: list[str] = []

    def _iniciar_fake(trab: _TrabalhoQwen4) -> tuple[_PrefillEmCursoQwen4 | None, bool]:
        iniciados.append(trab.id_req)
        st = m._slots[1] if trab.id_req == "hit_a" else next(s for s in m._slots if not s.ocupado)
        st.ocupado = True
        trab.estado = st
        return None, True

    m._iniciar_prefill_trabalho = _iniciar_fake  # type: ignore[method-assign]

    # `max_ativos=3`: 1 vaga do `prefill_em_curso` + no máximo 2 em `ativos` (`hit_a` e `curto_ok`).
    ativos, sobras = m._admitir_curtos_entre_chunks(
        [hit_a, hit_b, canc, curto_ok, curto_sem_vaga],
        [],
        max_ativos=3,
    )
    assert [t.id_req for t in ativos] == ["hit_a", "curto_ok"]
    assert iniciados == ["hit_a", "curto_ok"]
    assert [t.id_req for t in sobras] == ["hit_b", "curto_sem_vaga"]
    assert canc.fila_saida.get_nowait() is None


def test_anti_hol_a1_a2_a3_a4_blindagens_estimativa_grade_excecao_e_pool() -> None:
    """Valida as 4 blindagens A1..A4 da revisão de código do escalonador anti-HoL.

    @return None
    @llmdoc Cobre: (A1) divergência entre estimativa CPU e admissão real (`inicio_pos=0`, `novos_real > 4096`)
            aborta sem encerrar `fila_saida`, libera vaga, marca `_desqualificado_prioridade_curta=True` e devolve
            em `sobras` sem rodar chunks síncronos; (A2) prefill longo ocioso com 2º longo na fila mantém
            `modo_preemptivo=False` em todos os chunks (preserva grade canônica `c16384`); (A3) exceção em
            `_estimar_novos_tokens_coalescencia` preserva 100% dos itens em `_fila_trabalhos`, e exceção em
            `_admitir_curtos_entre_chunks` devolve a cauda sem duplicar quem já entrou em `ativos`; (A4) pool QSA
            sob teto adia candidato curto em `sobras` sem esgotar páginas.
    """
    # --- A1: divergência estimativa curta -> miss real na admissão ---
    m1 = _criar_motor_anti_hol_cpu(vagas=4)
    prefixo = [17 + (i % 67) for i in range(12000)]
    m1._slots[0].ocupado = True  # longo pausado
    m1._slots[1].definir_tokens_em_cache(prefixo)
    m1._slots[1].h_alvo_ultimo = object()
    m1._slots[1].ocupado = False
    m1._resetar_estado_slot = lambda st, salvar_em_ram=False: None  # type: ignore[method-assign]
    m1._liberar_plano_fork_pendente = lambda _st: None  # type: ignore[method-assign]
    chunks_rodados: list[str] = []
    m1._executar_um_chunk_prefill_slot = lambda ctx: chunks_rodados.append(ctx.trab.id_req) or False  # type: ignore[method-assign]

    req_miss = _novo_trabalho("miss_real", prefixo + [9] * 150)

    def _iniciar_miss(trab: _TrabalhoQwen4) -> tuple[_PrefillEmCursoQwen4 | None, bool]:
        st = m1._slots[2]
        st.ocupado = True
        trab.estado = st
        # Simula queda para miss completo (`inicio_pos=0`, 12.150 tokens novos > 4096).
        return (
            _PrefillEmCursoQwen4(
                estado=st,
                prompt_ids=trab.prompt_ids,
                inicio_pos=0,
                limites_chunks=[(0, 4096), (4096, 8192), (8192, len(trab.prompt_ids))],
                pos_ckpt_alvo=None,
                paginas_gpu=None,
                hist_ple_conv=None,
                estados_gdn_S={},
                hists_gdn_conv={},
                trab=trab,
            ),
            False,
        )

    m1._iniciar_prefill_trabalho = _iniciar_miss  # type: ignore[method-assign]
    ativos1, sobras1 = m1._admitir_curtos_entre_chunks([req_miss], [], max_ativos=4)
    assert ativos1 == []
    assert sobras1 == [req_miss]
    assert chunks_rodados == []
    assert m1._slots[2].ocupado is False
    assert req_miss.concluido is False and req_miss.fila_saida.empty()
    assert getattr(req_miss, "_desqualificado_prioridade_curta", False) is True
    # Próxima chamada com `somente_curtos=True` não re-seleciona o desqualificado!
    with m1._cond_escalonador:
        m1._fila_trabalhos.append(req_miss)
        sel_desq, _ = m1._retirar_fila_com_prioridade_curta(2, somente_curtos=True, furafila_atual=0)
    assert sel_desq == []
    assert list(m1._fila_trabalhos) == [req_miss]

    # --- A2: prefill longo ocioso com 2º longo na fila mantém `modo_preemptivo=False` ---
    m2 = _criar_motor_anti_hol_cpu(vagas=4)
    longo_a = _novo_trabalho("longo_a", [1] * 24576, max_tokens=2)
    longo_b = _novo_trabalho("longo_b", [2] * 24576, max_tokens=2)
    modos_vistos_a: list[bool] = []
    injetou_b = {"ok": False}

    def _init_a2(trab: _TrabalhoQwen4) -> tuple[_PrefillEmCursoQwen4 | None, bool]:
        st = next(s for s in m2._slots if not s.ocupado)
        st.ocupado = True
        trab.estado = st
        return (
            _PrefillEmCursoQwen4(
                estado=st,
                prompt_ids=trab.prompt_ids,
                inicio_pos=0,
                limites_chunks=[(0, 16384), (16384, len(trab.prompt_ids))],
                pos_ckpt_alvo=None,
                paginas_gpu=None,
                hist_ple_conv=None,
                estados_gdn_S={},
                hists_gdn_conv={},
                trab=trab,
            ),
            False,
        )

    def _chunk_a2(ctx: _PrefillEmCursoQwen4) -> bool:
        assert ctx.trab is not None
        if ctx.trab.id_req == "longo_a":
            modos_vistos_a.append(bool(ctx.modo_preemptivo))
            if ctx.idx_chunk == 0 and not injetou_b["ok"]:
                injetou_b["ok"] = True
                with m2._cond_escalonador:
                    m2._fila_trabalhos.append(longo_b)
                    m2._cond_escalonador.notify()
        ctx.idx_chunk += 1
        return ctx.idx_chunk < len(ctx.limites_chunks)

    m2._iniciar_prefill_trabalho = _init_a2  # type: ignore[method-assign]
    m2._executar_um_chunk_prefill_slot = _chunk_a2  # type: ignore[method-assign]
    m2._finalizar_prefill_slot = lambda _c: {"greedy_token": 10, "draft_tokens": []}  # type: ignore[method-assign]
    m2._concluir_admissao_trabalho = lambda tr, st, _i, _r: (tr.gerados.append(10) or True)  # type: ignore[method-assign]
    m2._executar_passo_b1_trabalho = lambda tr: setattr(tr, "concluido", True)  # type: ignore[method-assign]
    m2._executar_passo_lote_batched = lambda trs: [setattr(tr, "concluido", True) for tr in trs]  # type: ignore[method-assign]

    def _fin_a2(tr: _TrabalhoQwen4) -> None:
        if tr.estado is not None:
            tr.estado.ocupado = False
            tr.estado = None
        tr.finalizado_saida = True
        tr.fila_saida.put(None)

    m2._finalizar_trabalho = _fin_a2  # type: ignore[method-assign]
    th2 = threading.Thread(target=m2._loop_escalonador, daemon=True)
    th2.start()
    try:
        with m2._cond_escalonador:
            m2._fila_trabalhos.append(longo_a)
            m2._cond_escalonador.notify()
        assert longo_a.fila_saida.get(timeout=5.0) is None
        assert longo_b.fila_saida.get(timeout=5.0) is None
    finally:
        with m2._cond_escalonador:
            m2._encerrando = True
            m2._cond_escalonador.notify_all()
        th2.join(timeout=5.0)
    assert modos_vistos_a == [False, False], f"Idle chunk wrongly reduced to 4k: {modos_vistos_a}"

    # --- A3: segurança forte contra exceção em `_retirar_fila_com_prioridade_curta` e `_admitir_curtos_entre_chunks` ---
    m3 = _criar_motor_anti_hol_cpu(vagas=4)
    p_x = _novo_trabalho("p_x", [1] * 500)
    p_y = _novo_trabalho("p_y", [2] * 500)
    m3._estimar_novos_tokens_coalescencia = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("est failure A3"))  # type: ignore[method-assign]
    with m3._cond_escalonador:
        m3._fila_trabalhos.extend([p_x, p_y])
        with pytest.raises(RuntimeError, match="est failure A3"):
            m3._retirar_fila_com_prioridade_curta(2, somente_curtos=False, furafila_atual=0)
        assert list(m3._fila_trabalhos) == [p_x, p_y]

    m3b = _criar_motor_anti_hol_cpu(vagas=4)
    c1 = _novo_trabalho("c1", [1] * 100)
    c2 = _novo_trabalho("c2", [2] * 100)
    c3 = _novo_trabalho("c3", [3] * 100)
    chamadas_m3b = [0]

    def _init_boom(tr: _TrabalhoQwen4) -> tuple[_PrefillEmCursoQwen4 | None, bool]:
        chamadas_m3b[0] += 1
        if chamadas_m3b[0] == 1:
            return None, True
        # Simula vaga já marcada como ocupada antes de estourar exceção (A5).
        m3b._slots[2].ocupado = True
        tr.estado = m3b._slots[2]
        raise RuntimeError("fatal failure c2 A3")

    m3b._iniciar_prefill_trabalho = _init_boom  # type: ignore[method-assign]
    ativos_m3b: list[_TrabalhoQwen4] = []
    with pytest.raises(RuntimeError, match="fatal failure c2 A3"):
        m3b._admitir_curtos_entre_chunks([c1, c2, c3], ativos_m3b, max_ativos=4)
    # `c1` já entrou em `ativos_m3b` (sem duplo `_falhar_trabalho`); `c2` (vaga liberada!) e `c3` voltam à fila!
    assert [t.id_req for t in ativos_m3b] == ["c1"]
    assert [t.id_req for t in m3b._fila_trabalhos] == ["c2", "c3"]
    assert m3b._slots[2].ocupado is False and c2.estado is None

    # --- A4: guarda de folga de páginas QSA sob teto (incl. crescimento `max_tokens` e sem superestimar hit) ---
    m4 = _criar_motor_anti_hol_cpu(vagas=4)
    m4._slots[0].ocupado = True
    m4._slots[0].paginas = [0, 1, 2, 3]
    # Slot 1 ocioso guarda 100 páginas exclusivas de cache (1600 tokens) que o próprio `hit_a4` vai reaproveitar!
    pref_a4 = [19 + (i % 53) for i in range(1600)]
    m4._slots[1].definir_tokens_em_cache(pref_a4)
    m4._slots[1].h_alvo_ultimo = object()
    m4._slots[1].ocupado = False
    m4._slots[1].paginas = list(range(10, 110))
    # Apenas 10 páginas livres: se contar as 100 páginas de `st1` SEM contar os 1600 tokens do prompt,
    # superestimaria folga; contando prompt+max_tokens (1600+200+512 -> 145 págs > 10+100=110), bloqueia corretamente!
    m4._alocador_qsa = SimpleNamespace(paginas_livres=10)
    chamou_init_m4 = [False]
    m4._iniciar_prefill_trabalho = lambda _tr: (chamou_init_m4.__setitem__(0, True) or (None, True))  # type: ignore[method-assign]
    hit_a4 = _novo_trabalho("hit_a4", pref_a4 + [5] * 200, max_tokens=512)
    ativos4, sobras4 = m4._admitir_curtos_entre_chunks([hit_a4], [], max_ativos=4)
    assert ativos4 == []
    assert sobras4 == [hit_a4]
    assert chamou_init_m4[0] is False

    # Também bloqueia quando o crescimento restante de `max_tokens` de um trabalho já em `ativos` excede a folga.
    ativo_grande = _novo_trabalho("ativo_grande", [1] * 64, max_tokens=4096)
    ativo_grande.pos_atual = 64
    curto_a4 = _novo_trabalho("curto_a4", [5] * 64, max_tokens=64)
    m4._alocador_qsa = SimpleNamespace(paginas_livres=20)
    assert m4._tem_folga_paginas_admissao_entre_chunks(curto_a4, [ativo_grande]) is False
    m4._alocador_qsa = SimpleNamespace(paginas_livres=400)
    assert m4._tem_folga_paginas_admissao_entre_chunks(curto_a4, [ativo_grande]) is True

    # Também contabiliza a margem de decode futura (`max_tokens`) do próprio `prefill_em_curso` longo pausado.
    longo_pausado_a4 = _novo_trabalho("longo_pausado_a4", [3] * 16000, max_tokens=4096)
    ctx_longo_a4 = _PrefillEmCursoQwen4(
        estado=m4._slots[0],
        prompt_ids=longo_pausado_a4.prompt_ids,
        inicio_pos=0,
        limites_chunks=[(0, 16000)],
        pos_ckpt_alvo=None,
        paginas_gpu=None,
        hist_ple_conv=None,
        estados_gdn_S={},
        hists_gdn_conv={},
        trab=longo_pausado_a4,
    )
    m4._slots[1].paginas = []
    m4._alocador_qsa = SimpleNamespace(paginas_livres=100)  # < 257 págs do decode futuro do longo!
    assert m4._tem_folga_paginas_admissao_entre_chunks(curto_a4, [], ctx_longo_a4) is False
    m4._alocador_qsa = SimpleNamespace(paginas_livres=300)
    assert m4._tem_folga_paginas_admissao_entre_chunks(curto_a4, [], ctx_longo_a4) is True

