"""Testes CPU de `presence_penalty`, defaults por modo (Thinking vs Non-thinking) e telemetria em `/api/requisicoes`.

Responsabilidades:
- Validar resolução de defaults oficiais Qwen por modo (`Thinking` vs `Non-thinking`) e overrides via variáveis de
  ambiente (`REDLINE_PRESENCE_PENALTY`, `REDLINE_PRESENCE_PENALTY_THINKING`, `REDLINE_PRESENCE_PENALTY_NON_THINKING`).
- Validar tradutores HTTP Anthropic (`/v1/messages`) e OpenAI (`/v1/chat/completions`), além de `MotorMI300` e `Fila`
  (registro de `temperatura`, `top_p`, `top_k` e `presence_penalty` na linha de `/api/requisicoes`).
- Validar aplicação matemática exata de `presence_penalty` (1× por token único, sem dupla contagem em drafts repetidos,
  greedy e Leviathan especulativo, D-R32-1 fail-loud, e roteamento bypass de DFlash2) em `MotorQwen4MI300` e
  `MotorStandaloneMI300` (Flash-Next).

@package tests
@llmdoc Suíte 100% CPU-only que cobre ponta a ponta HTTP -> Fila/Registro -> MotorMI300 -> Qwen4 e Flash-Next.
"""

from __future__ import annotations

import math
from pathlib import Path
import pytest

from redline.server.backend.base import (
    PRESENCE_PENALTY_PADRAO_NON_THINKING,
    PRESENCE_PENALTY_PADRAO_THINKING,
    TEMPERATURA_PADRAO_NON_THINKING,
    TEMPERATURA_PADRAO_THINKING,
    TOP_K_PADRAO_NON_THINKING,
    TOP_K_PADRAO_THINKING,
    TOP_P_PADRAO_NON_THINKING,
    TOP_P_PADRAO_THINKING,
    padroes_amostragem_modo,
    validar_presence_penalty,
)
from redline.server.core.queue import FilaMultiplexada
from redline.server.metrics.registry import Registro
from redline.server.translators import anthropic as trad_anthropic
from redline.server.translators import openai as trad_openai


def test_padroes_amostragem_modo_oficial_e_overrides_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Confere defaults oficiais Qwen (Thinking vs Non-thinking) e precedência das variáveis de ambiente."""
    for var in (
        "REDLINE_PRESENCE_PENALTY",
        "REDLINE_PRESENCE_PENALTY_THINKING",
        "REDLINE_PRESENCE_PENALTY_NON_THINKING",
    ):
        monkeypatch.delenv(var, raising=False)

    assert padroes_amostragem_modo(True) == {
        "temperatura": TEMPERATURA_PADRAO_THINKING,
        "top_p": TOP_P_PADRAO_THINKING,
        "top_k": TOP_K_PADRAO_THINKING,
        "presence_penalty": PRESENCE_PENALTY_PADRAO_THINKING,
    }
    assert padroes_amostragem_modo(True) == {
        "temperatura": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 0.0,
    }
    assert padroes_amostragem_modo(False) == {
        "temperatura": TEMPERATURA_PADRAO_NON_THINKING,
        "top_p": TOP_P_PADRAO_NON_THINKING,
        "top_k": TOP_K_PADRAO_NON_THINKING,
        "presence_penalty": PRESENCE_PENALTY_PADRAO_NON_THINKING,
    }
    assert padroes_amostragem_modo(False) == {
        "temperatura": 0.7,
        "top_p": 0.80,
        "top_k": 20,
        "presence_penalty": 1.5,
    }

    # Global override REDLINE_PRESENCE_PENALTY vale para ambos os modos quando o específico não está definido.
    monkeypatch.setenv("REDLINE_PRESENCE_PENALTY", "0.6")
    assert padroes_amostragem_modo(True)["presence_penalty"] == 0.6
    assert padroes_amostragem_modo(False)["presence_penalty"] == 0.6

    # Override específico por modo vence o global.
    monkeypatch.setenv("REDLINE_PRESENCE_PENALTY_THINKING", "0.25")
    monkeypatch.setenv("REDLINE_PRESENCE_PENALTY_NON_THINKING", "1.2")
    assert padroes_amostragem_modo(True)["presence_penalty"] == 0.25
    assert padroes_amostragem_modo(False)["presence_penalty"] == 1.2

    # Fail-loud para env inválido ou fora da faixa [-2, 2].
    monkeypatch.setenv("REDLINE_PRESENCE_PENALTY_THINKING", "3.0")
    with pytest.raises(ValueError):
        padroes_amostragem_modo(True)
    monkeypatch.setenv("REDLINE_PRESENCE_PENALTY_THINKING", "abc")
    with pytest.raises(ValueError):
        padroes_amostragem_modo(True)

    # Validador rejeita bool, NaN, Inf, overflow (10**400) e fora de [-2, 2], e normaliza -0.0 -> 0.0.
    assert validar_presence_penalty(-0.0) == 0.0
    assert validar_presence_penalty(-2.0) == -2.0
    assert validar_presence_penalty(2.0) == 2.0
    for invalido in (True, False, float("nan"), float("inf"), -2.1, 2.1, "1.0", 10**400, -(10**400)):
        with pytest.raises(ValueError):
            validar_presence_penalty(invalido)


def test_http_anthropic_e_openai_defaults_por_modo_e_presence_penalty(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida separação Thinking vs Non-thinking e validação de `presence_penalty` nos dois tradutores HTTP."""
    for var in (
        "REDLINE_PRESENCE_PENALTY",
        "REDLINE_PRESENCE_PENALTY_THINKING",
        "REDLINE_PRESENCE_PENALTY_NON_THINKING",
    ):
        monkeypatch.delenv(var, raising=False)

    # Anthropic Non-thinking (padrão quando `thinking` omitido ou `thinking.type == "disabled"`)
    p_an_padrao = trad_anthropic.converter_corpo(
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "oi"}],
        }
    )
    assert (p_an_padrao["temperatura"], p_an_padrao["top_p"], p_an_padrao["top_k"], p_an_padrao["presence_penalty"]) == (
        0.7,
        0.80,
        20,
        1.5,
    )

    p_an_th = trad_anthropic.converter_corpo(
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 64,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "messages": [{"role": "user", "content": "oi"}],
        }
    )
    assert (p_an_th["temperatura"], p_an_th["top_p"], p_an_th["top_k"], p_an_th["presence_penalty"]) == (
        1.0,
        0.95,
        20,
        0.0,
    )

    p_an_nt = trad_anthropic.converter_corpo(
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 64,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "oi"}],
        }
    )
    assert (p_an_nt["temperatura"], p_an_nt["top_p"], p_an_nt["top_k"], p_an_nt["presence_penalty"]) == (
        0.7,
        0.80,
        20,
        1.5,
    )

    # Anthropic override explícito de presence_penalty=0.5 em Non-thinking (default 1.5) e em Thinking (default 0.0),
    # além de recusa 400 fora de [-2, 2]
    p_an_ov = trad_anthropic.converter_corpo(
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 64,
            "presence_penalty": 0.5,
            "messages": [{"role": "user", "content": "oi"}],
        }
    )
    assert p_an_ov["presence_penalty"] == 0.5

    p_an_ov_th = trad_anthropic.converter_corpo(
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 64,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "presence_penalty": 0.5,
            "messages": [{"role": "user", "content": "oi"}],
        }
    )
    assert (
        p_an_ov_th["temperatura"],
        p_an_ov_th["top_p"],
        p_an_ov_th["top_k"],
        p_an_ov_th["presence_penalty"],
    ) == (1.0, 0.95, 20, 0.5)
    for pp_bad in (True, 2.5, -2.5, float("nan"), float("inf"), 10**400):
        with pytest.raises(trad_anthropic.ErroAnthropic):
            trad_anthropic.converter_corpo(
                {
                    "model": "Qwen4-35B-A3B",
                    "max_tokens": 64,
                    "presence_penalty": pp_bad,
                    "messages": [{"role": "user", "content": "oi"}],
                }
            )
    # Overflow em temperature / top_p também devolve 400 ErroAnthropic (A3)
    with pytest.raises(trad_anthropic.ErroAnthropic):
        trad_anthropic.converter_corpo(
            {"model": "Qwen4-35B-A3B", "max_tokens": 64, "temperature": 10**400, "messages": [{"role": "user", "content": "oi"}]}
        )

    # OpenAI: Thinking vs Non-thinking (`enable_thinking=False` e `reasoning_effort="none"`)
    par_oa_th = trad_openai._parametros_comuns({"messages": [{"role": "user", "content": "oi"}]}, raciocinio_ativo=True)
    assert (par_oa_th["temperatura"], par_oa_th["top_p"], par_oa_th["top_k"], par_oa_th["presence_penalty"]) == (
        1.0,
        0.95,
        20,
        0.0,
    )
    par_oa_nt = trad_openai._parametros_comuns(
        {"messages": [{"role": "user", "content": "oi"}]}, raciocinio_ativo=False
    )
    assert (par_oa_nt["temperatura"], par_oa_nt["top_p"], par_oa_nt["top_k"], par_oa_nt["presence_penalty"]) == (
        0.7,
        0.80,
        20,
        1.5,
    )
    for pp_bad in (True, 2.1, -2.1, float("nan"), float("inf"), 10**400):
        with pytest.raises(trad_openai.ErroOpenAI):
            trad_openai._parametros_comuns({"presence_penalty": pp_bad})
    with pytest.raises(trad_openai.ErroOpenAI):
        trad_openai._parametros_comuns({"temperature": 10**400})


def test_coerencia_raciocinio_padrao_motor_e_mi300_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida A1/A2/A4: coerência entre `raciocinio_padrao=False` do motor, tradutores HTTP (`/v1/messages`, `/v1/chat/completions`, `/v1/completions`) e `MotorMI300`."""
    from redline.server.backend.base import PedidoInvalido, motor_raciocinio_padrao
    from redline.server.backend.mi300_worker import MotorMI300

    for var in (
        "REDLINE_PRESENCE_PENALTY",
        "REDLINE_PRESENCE_PENALTY_THINKING",
        "REDLINE_PRESENCE_PENALTY_NON_THINKING",
    ):
        monkeypatch.delenv(var, raising=False)

    class _MotorComModo:
        def __init__(self, raciocinio_padrao: bool) -> None:
            self.raciocinio_padrao = raciocinio_padrao
            self.suporta_multimodal = False
            self.ultimo_pedido: dict | None = None

        def conferir_pedido(self, pedido: dict) -> None:
            self.ultimo_pedido = pedido

        def gerar(self, pedido: dict):
            self.ultimo_pedido = pedido
            yield {"tipo": "inicio", "id": pedido["id"], "tokens_prompt": 10, "tokens_reaproveitados": 0}
            yield {"tipo": "texto", "delta": "ok"}
            yield {"tipo": "fim", "motivo": "fim_turno", "tokens_saida": 1, "metricas": {}}

    m_nt = _MotorComModo(raciocinio_padrao=False)
    m_th = _MotorComModo(raciocinio_padrao=True)
    assert motor_raciocinio_padrao(m_nt) is False
    assert motor_raciocinio_padrao(m_th) is True
    assert motor_raciocinio_padrao(FilaMultiplexada(m_nt, Registro())) is False

    # Anthropic respeita raciocinio_padrao=False do motor quando `thinking` é omitido
    resp_an = trad_anthropic.tratar_mensagens(
        {
            "corpo": {"model": "Qwen4-35B-A3B", "max_tokens": 32, "messages": [{"role": "user", "content": "oi"}]},
            "cabecalhos": {},
            "consulta": {},
            "motor": m_nt,
            "registro": Registro(),
        }
    )
    assert resp_an["status"] == 200
    assert m_nt.ultimo_pedido is not None
    assert (
        m_nt.ultimo_pedido["temperatura"],
        m_nt.ultimo_pedido["top_p"],
        m_nt.ultimo_pedido["top_k"],
        m_nt.ultimo_pedido["presence_penalty"],
    ) == (0.7, 0.80, 20, 1.5)

    # OpenAI chat + completions legado respeitam raciocinio_padrao=False do motor
    resp_chat = trad_openai.chat_completions(
        {
            "corpo": {"messages": [{"role": "user", "content": "oi"}]},
            "cabecalhos": {},
            "consulta": {},
            "motor": m_nt,
            "registro": Registro(),
        }
    )
    assert resp_chat["status"] == 200
    assert (
        m_nt.ultimo_pedido["temperatura"],
        m_nt.ultimo_pedido["top_p"],
        m_nt.ultimo_pedido["top_k"],
        m_nt.ultimo_pedido["presence_penalty"],
    ) == (0.7, 0.80, 20, 1.5)

    resp_cmpl = trad_openai.completions(
        {
            "corpo": {"prompt": "oi"},
            "cabecalhos": {},
            "consulta": {},
            "motor": m_nt,
            "registro": Registro(),
        }
    )
    assert resp_cmpl["status"] == 200
    assert (
        m_nt.ultimo_pedido["temperatura"],
        m_nt.ultimo_pedido["top_p"],
        m_nt.ultimo_pedido["top_k"],
        m_nt.ultimo_pedido["presence_penalty"],
    ) == (0.7, 0.80, 20, 1.5)

    # A2: MotorMI300._resolver_amostragem_pedido não lê env inválida se o pedido já trouxe os 4 campos,
    #     e converte presence_penalty inválido em PedidoInvalido (HTTP 400).
    worker = object.__new__(MotorMI300)
    monkeypatch.setenv("REDLINE_PRESENCE_PENALTY_THINKING", "invalido")
    assert worker._resolver_amostragem_pedido(
        {"temperatura": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}, True
    ) == (1.0, 0.95, 20, 0.0)
    with pytest.raises(PedidoInvalido):
        worker._resolver_amostragem_pedido(
            {"temperatura": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": "1"}, True
        )
    with pytest.raises(PedidoInvalido):
        worker._resolver_amostragem_pedido({"temperatura": 1.0, "top_p": 0.95, "top_k": 20}, True)


def test_fila_registra_parametros_amostragem_em_api_requisicoes(tmp_path: Path) -> None:
    """Confirma que `Fila` grava `temperatura`, `top_p`, `top_k` e `presence_penalty` na linha de `/api/requisicoes`
    (que sai com as chaves em inglês: `temperature`, `top_p`, `top_k`, `presence_penalty`)."""

    class _MotorFake:
        capacidade = 1

        def gerar(self, pedido: dict):
            yield {"tipo": "inicio", "id": pedido["id"], "tokens_prompt": 120, "tokens_reaproveitados": 64}
            yield {"tipo": "texto", "delta": "ok"}
            yield {
                "tipo": "fim",
                "motivo": "fim_turno",
                "tokens_saida": 5,
                "metricas": {"decode_tok_s": 500.0, "ttft_ms": 20.0, "duracao_ms": 30.0},
            }

    reg = Registro(caminho=str(tmp_path / "metricas_teste.sqlite"), gravacao_automatica=False)
    try:
        fila = FilaMultiplexada(_MotorFake(), reg)
        pedido = {
            "id": "msg_teste_amostragem",
            "mensagens": [{"papel": "user", "conteudo": "oi"}],
            "temperatura": 0.7,
            "top_p": 0.80,
            "top_k": 20,
            "presence_penalty": 1.5,
        }
        list(fila.gerar(pedido))
        linhas = reg.requisicoes()
        assert len(linhas) == 1
        assert linhas[0]["id"] == "msg_teste_amostragem"
        assert linhas[0]["temperature"] == 0.7
        assert linhas[0]["top_p"] == 0.80
        assert linhas[0]["top_k"] == 20
        assert linhas[0]["presence_penalty"] == 1.5
    finally:
        reg.fechar()


def test_presence_penalty_matematica_exata_qwen4_e_flash_next() -> None:
    """Prova penalidade aditiva 1× por token único (1D + 2D especulativo com drafts repetidos, greedy e sampling) em Qwen4 e Flash-Next."""
    torch = pytest.importorskip("torch")
    from redline.engine.flash_next_engine import (
        MotorStandaloneMI300,
        _TrabalhoDecodificacao,
        _aplicar_presence_penalty_logits_flash,
    )
    from redline.engine.qwen4_engine import (
        MotorQwen4MI300,
        _TrabalhoQwen4,
        _aplicar_presence_penalty_logits,
    )

    # 1. Vetor 1D: token 3 já gerado sofre `-1.5` exatamente uma vez (mesmo aparecendo duplicado na coleção).
    logits_1d = torch.tensor([1.0, 2.0, 3.0, 4.0, 3.2], dtype=torch.float32)
    out_q4_1d = _aplicar_presence_penalty_logits(torch, logits_1d, 1.5, [3, 3, 1])
    out_fl_1d = _aplicar_presence_penalty_logits_flash(torch, logits_1d, 1.5, [3, 3, 1])
    esperado_1d = torch.tensor([1.0, 0.5, 3.0, 2.5, 3.2], dtype=torch.float32)
    assert torch.allclose(out_q4_1d, esperado_1d)
    assert torch.allclose(out_fl_1d, esperado_1d)
    # Não muta tensor original
    assert float(logits_1d[3].item()) == 4.0

    # 2. Matriz 2D especulativa L=4 (drafts=[2, 2, 4], vistos_iniciais={3}):
    #    - linha 0: apenas {3} penalizado
    #    - linha 1 (após d0=2): {3, 2} penalizados 1×
    #    - linha 2 (após d0=2, d1=2): {3, 2} penalizados 1× (NÃO 2×!)
    #    - linha 3 (após d0=2, d1=2, d2=4): {3, 2, 4} penalizados 1×
    base_2d = torch.full((4, 6), 5.0, dtype=torch.float32)
    out_q4_2d = _aplicar_presence_penalty_logits(torch, base_2d, 1.5, {3}, drafts=[2, 2, 4])
    out_fl_2d = _aplicar_presence_penalty_logits_flash(torch, base_2d, 1.5, {3}, drafts=[2, 2, 4])
    assert torch.allclose(out_q4_2d, out_fl_2d)
    assert out_q4_2d[0].tolist() == [5.0, 5.0, 5.0, 3.5, 5.0, 5.0]
    assert out_q4_2d[1].tolist() == [5.0, 5.0, 3.5, 3.5, 5.0, 5.0]
    assert out_q4_2d[2].tolist() == [5.0, 5.0, 3.5, 3.5, 5.0, 5.0]
    assert out_q4_2d[3].tolist() == [5.0, 5.0, 3.5, 3.5, 3.5, 5.0]

    # 3. _amostrar_logits e _amostrar_especulativo_t4 em ambos os motores (greedy T=0.0 com presence_penalty=1.5):
    m_q4 = object.__new__(MotorQwen4MI300)
    m_q4.torch = torch
    m_fl = object.__new__(MotorStandaloneMI300)
    m_fl.torch = torch

    # Sem penalidade -> argmax=3 (4.0); com presence_penalty=1.5 e vistos={3} -> 3 vira 2.5, argmax=4 (3.2)!
    assert m_q4._amostrar_logits(logits_1d, 0.0, 0.95) == 3
    assert m_q4._amostrar_logits(logits_1d, 0.0, 0.95, presence_penalty=1.5, tokens_vistos={3}) == 4
    assert m_fl._amostrar_logits(logits_1d, 0.0, 0.95) == 3
    assert m_fl._amostrar_logits(logits_1d, 0.0, 0.95, presence_penalty=1.5, tokens_vistos={3}) == 4

    # Especulativo T=4 greedy com drafts=[4, 2, 1]:
    # linha 0: vistos={3} -> 3(4.0->2.5), 4(3.2) vence -> aceita d0=4!
    # linha 1: vistos={3, 4} -> 4(3.2->1.7), 2(3.0) vence -> aceita d1=2!
    # linha 2: vistos={3, 4, 2} -> 2(3.0->1.5), 3(2.5) vence != d2=1 -> rejeita e emite 3!
    logits_t4 = logits_1d.unsqueeze(0).repeat(4, 1)
    toks_q4, nb_q4 = m_q4._amostrar_especulativo_t4(
        logits_t4, [4, 2, 1], 0.0, 0.95, presence_penalty=1.5, tokens_vistos={3}
    )
    toks_fl, nb_fl = m_fl._amostrar_especulativo_t4(
        logits_t4, [4, 2, 1], 0.0, 0.95, presence_penalty=1.5, tokens_vistos={3}
    )
    assert (toks_q4, nb_q4) == ([4, 2, 3], 2)
    assert (toks_fl, nb_fl) == ([4, 2, 3], 2)

    # 4. A7: DFlash2 com estado 100% elegível retorna True com pp==0.0 e False com pp!=0.0 (prova real da guarda)
    from redline.engine.flash_next_engine import EstadoSlotMI300
    from redline.engine.qwen4_engine import EstadoSlotQwen4

    m_q4._usar_dflash2 = True
    m_q4._dflash2_motor = object()
    m_q4._lib_dec = object()
    m_q4._lib_hip = object()
    m_q4._dflash2_max_b = 2
    m_q4.contexto_max = 1024
    st_q4_ok = EstadoSlotQwen4(slot_id=0)
    st_q4_ok.dflash2_valido = True
    st_q4_ok.dflash2_rebaixado = False
    st_q4_ok.dflash2_pos_sinc = 128
    st_q4_ok.dflash2_pos_base = 0
    tr_q4_zero = _TrabalhoQwen4(
        id_req="t0",
        prompt_ids=[1, 2],
        max_tokens=16,
        temperatura=1.0,
        top_p=0.95,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=False,
        presence_penalty=0.0,
        estado=st_q4_ok,
        pos_atual=128,
    )
    tr_q4_pp = _TrabalhoQwen4(
        id_req="t1",
        prompt_ids=[1, 2],
        max_tokens=16,
        temperatura=0.7,
        top_p=0.8,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=False,
        presence_penalty=1.5,
        estado=st_q4_ok,
        pos_atual=128,
    )
    assert m_q4._dflash2_elegivel_trabalhos((tr_q4_zero,), 8) is True
    assert m_q4._dflash2_elegivel_trabalhos((tr_q4_pp,), 8) is False
    # Lote misto (um slot pp==0.0 e outro pp==1.5) também desliga DFlash2 limpo
    assert m_q4._dflash2_elegivel_trabalhos((tr_q4_zero, tr_q4_pp), 8) is False

    m_fl._usar_dflash2 = True
    m_fl._dflash2_motor = object()
    m_fl._usar_hipgraph_flash = True
    m_fl._lib_flash_decode = object()
    m_fl._hg_bufs = {}
    m_fl._dflash2_max_b = 2
    m_fl.contexto_max = 1024
    st_fl_ok = EstadoSlotMI300(slot_id=0)
    st_fl_ok.dflash2_valido = True
    st_fl_ok.dflash2_rebaixado = False
    st_fl_ok.dflash2_pos_sinc = 128
    st_fl_ok.dflash2_pos_base = 0
    tr_fl_zero = _TrabalhoDecodificacao(
        id_req="t0",
        prompt_ids=[1, 2],
        max_tokens=16,
        temperatura=1.0,
        top_p=0.95,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=False,
        presence_penalty=0.0,
        estado=st_fl_ok,
        pos_atual=128,
    )
    tr_fl_pp = _TrabalhoDecodificacao(
        id_req="t1",
        prompt_ids=[1, 2],
        max_tokens=16,
        temperatura=0.7,
        top_p=0.8,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=False,
        presence_penalty=1.5,
        estado=st_fl_ok,
        pos_atual=128,
    )
    assert m_fl._dflash2_elegivel_trabalhos((tr_fl_zero,), 1, 8) is True
    assert m_fl._dflash2_elegivel_trabalhos((tr_fl_pp,), 1, 8) is False
    assert m_fl._dflash2_elegivel_trabalhos((tr_fl_zero, tr_fl_pp), 2, 8) is False

    # 5. D-R32-1 fail-loud: NaN continua falhando mesmo com presence_penalty != 0.0
    logits_nan = torch.tensor([1.0, float("nan"), 2.0], dtype=torch.float32)
    with pytest.raises(RuntimeError):
        m_q4._amostrar_logits(logits_nan, 0.7, 0.8, presence_penalty=1.5, tokens_vistos={0})
    with pytest.raises(RuntimeError):
        m_fl._amostrar_logits(logits_nan, 0.7, 0.8, presence_penalty=1.5, tokens_vistos={0})


def _f32_para_bf16_rne_cpu(x: float) -> int:
    """Espelho bit-exato em CPU de `f32_para_bf16_rne` dos kernels `qwen4_decode.hip` e `flash_decode.hip`.

    @param x Valor FP32 escalar.
    @return Palavra `uint16` BF16 arredondada via IEEE-754 RNE (NaN -> `0x7FC0`, `±Inf` preservado).
    @llmdoc Reproduz exatamente a aritmética de bits do dispositivo para auditar paridade 0-ULP e D-R32-1 em CPU.
    """
    import struct

    u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    exp = u & 0x7F800000
    mant = u & 0x007FFFFF
    if exp == 0x7F800000:
        if mant != 0:
            return 0x7FC0
        return (u >> 16) & 0xFFFF
    arred = 0x7FFF + ((u >> 16) & 1)
    return ((u + arred) >> 16) & 0xFFFF


def _bf16_para_f32_cpu(h: int) -> float:
    """Converte palavra `uint16` BF16 para `float` FP32 exato.

    @param h Palavra `uint16` BF16.
    @return Valor `float` correspondente.
    @llmdoc Par inverso de `_f32_para_bf16_rne_cpu` para espelhar `bf16_para_f32` dos kernels HIP.
    """
    import struct

    return struct.unpack("<f", struct.pack("<I", (int(h) & 0xFFFF) << 16))[0]


def _bf16_para_ord_seguro_cpu(h: int) -> int:
    """Espelho CPU de `bf16_para_ord_seguro` (`NaN -> 0xFFFFFFFF`, finitos/±Inf monotônicos).

    @param h Palavra `uint16` BF16.
    @return Chave `uint32` ordenada usada no argmax greedy GPU.
    @llmdoc Permite provar em CPU que `win_ord == 0xFFFFFFFF` aciona falha D-R32-1 (`-1`) em vez de token `0`.
    """
    h16 = int(h) & 0xFFFF
    if (h16 & 0x7FFF) > 0x7F80:
        return 0xFFFFFFFF
    return (h16 ^ 0xFFFF) if (h16 & 0x8000) else (h16 | 0x8000)


def _espelho_kernel_presence_penalty_lote_bf16(
    logits_u16: list[list[int]],
    max_vals_blks: list[list[float]] | None,
    presenca_bits: list[list[int]],
    ids_spec: list[list[int]] | None,
    slot_ids: list[int],
    pp_lote: list[float],
    n_slots: int,
    V: int,
) -> tuple[list[list[int]], list[list[float]] | None, list[int]]:
    """Espelho CPU fiel de `kernel_{q4,fn}_aplicar_presence_penalty_lote_bf16` + verificação greedy `0xFFFFFFFF`.

    @param logits_u16 Matriz `[B*L, V]` em palavras `uint16` BF16 (modificada in-place em cópia).
    @param max_vals_blks Matriz opcional `[B*L, n_blks]` de máximos por bloco.
    @param presenca_bits Bitmask `[n_slots, v_words]` em `uint32`.
    @param ids_spec Opcional `[B, L]` com `[tok_atual, d_0, d_1, ...]`.
    @param slot_ids Índices físicos de vaga por faixa `b` (`< 0` ou `>= n_slots` = dummy).
    @param pp_lote Penalidade `presence_penalty` por faixa `b`.
    @param n_slots Total de vagas físicas válidas.
    @param V Tamanho do vocabulário.
    @return Tupla `(logits_saida_u16, max_vals_saida, argmax_greedy_por_linha)` onde `-1` indica D-R32-1 (`NaN`).
    @llmdoc Audita bitmask packed, deduplicação especulativa `S_0 U {d_0..d_{l-1}}`, recomputação de `max_vals_blks`,
            early-exit em `pp==0`/dummy, envenenamento D-R32-1 em `!isfinite(pp)` e guarda `win_ord == 0xFFFFFFFF`.
    """
    out_logits = [list(row) for row in logits_u16]
    out_max = [list(row) for row in max_vals_blks] if max_vals_blks is not None else None
    B = len(slot_ids)
    L = len(out_logits) // B
    for b in range(B):
        slot = int(slot_ids[b])
        if slot < 0 or slot >= n_slots:
            continue
        pp = float(pp_lote[b])
        if pp == 0.0:
            continue
        for l in range(L):
            g = b * L + l
            row = out_logits[g]
            if not math.isfinite(pp):
                row[0] = 0x7FC0
                if out_max is not None and out_max[g]:
                    out_max[g][0] = float("nan")
                continue
            mudou = False
            bits_slot = presenca_bits[slot]
            for w, mask in enumerate(bits_slot):
                m_u = int(mask) & 0xFFFFFFFF
                while m_u:
                    lsb = m_u & -m_u
                    bit = lsb.bit_length() - 1
                    m_u ^= lsb
                    v = (w << 5) + bit
                    if v < V:
                        mudou = True
                        z = _bf16_para_f32_cpu(row[v])
                        if math.isfinite(z):
                            row[v] = _f32_para_bf16_rne_cpu(z - pp)
            if ids_spec is not None and l > 0:
                vistos_spec: list[int] = []
                for j in range(min(l, 16)):
                    dj = int(ids_spec[b][j + 1])
                    if dj < 0 or dj >= V:
                        continue
                    if (bits_slot[dj >> 5] & (1 << (dj & 31))) != 0:
                        continue
                    if dj in vistos_spec:
                        continue
                    vistos_spec.append(dj)
                    mudou = True
                    z = _bf16_para_f32_cpu(row[dj])
                    if math.isfinite(z):
                        row[dj] = _f32_para_bf16_rne_cpu(z - pp)
            if mudou and out_max is not None and out_max[g]:
                mv = float("-inf")
                for h in row:
                    vf = _bf16_para_f32_cpu(h)
                    if math.isnan(vf) or math.isnan(mv):
                        mv = float("nan")
                    elif vf > mv:
                        mv = vf
                for k_blk in range(len(out_max[g])):
                    out_max[g][k_blk] = mv

    # Espelho da verificação greedy `win_ord == 0xFFFFFFFFu` (A1 Flash-Next / A2 Qwen4).
    argmax_out: list[int] = []
    for row in out_logits:
        win_ord = 0
        win_vid = -1
        for vid, h in enumerate(row):
            ord_v = _bf16_para_ord_seguro_cpu(h)
            if ord_v > win_ord or (ord_v == win_ord and (win_vid < 0 or vid < win_vid)):
                win_ord = ord_v
                win_vid = vid
        if win_vid < 0 or win_ord == 0xFFFFFFFF:
            argmax_out.append(-1)
        else:
            argmax_out.append(win_vid)
    return out_logits, out_max, argmax_out


def test_presence_penalty_hip_nativo_contratos_megagrafo_e_dflash2() -> None:
    """Valida reabilitação de DFlash2 e Mega-Grafo `B=1..8` com `presence_penalty != 0.0` (Qwen4 e Flash-Next).

    @return None
    @llmdoc Verifica em CPU: (1) elegibilidade DFlash2 com símbolos HIP nativos + buffers temporários (A9) vs fallback;
            (2) empacotamento greedy+`pp!=0` em `_empacotar_params_amostragem_b1` e `_empacotar_params_amostragem_req`;
            (3) paridade 0-ULP entre `_aplicar_presence_penalty_logits*(..., arredondar_bf16=True)` (A4/A5) e o
            espelho CPU da especificação de `kernel_{q4,fn}_aplicar_presence_penalty_lote_bf16` (a prova direta dos
            binários `.so` compilados roda em GPU em `test_presence_penalty_hip_gpu_real_paridade_bit_exata_e_dr32_1`).
    """
    torch = pytest.importorskip("torch")
    import numpy as np
    from redline.engine.flash_next_engine import (
        EstadoSlotMI300,
        MotorStandaloneMI300,
        _TrabalhoDecodificacao,
        _aplicar_presence_penalty_logits_flash,
        _empacotar_params_amostragem_b1,
    )
    from redline.engine.qwen4_engine import (
        EstadoSlotQwen4,
        MotorQwen4MI300,
        _TrabalhoQwen4,
        _aplicar_presence_penalty_logits,
        _empacotar_params_amostragem_req,
    )

    class _LibQ4Fake:
        def mk_q4_aplicar_presence_penalty_lote_bf16(self, *args):
            return 0

        def mk_q4_marcar_presenca_aceitos_lote(self, *args):
            return 0

    class _LibFlashFake:
        def mk_fn_aplicar_presence_penalty_lote_bf16(self, *args):
            return 0

        def mk_fn_marcar_presenca_aceitos_lote(self, *args):
            return 0

    # 1. Qwen4: com símbolos HIP nativos + todos os buffers (inclusive temporários A9), DFlash2 fica elegível.
    m_q4 = object.__new__(MotorQwen4MI300)
    m_q4.torch = torch
    m_q4.vagas = 4
    m_q4.contexto_max = 1024
    m_q4._usar_dflash2 = True
    m_q4._dflash2_motor = object()
    m_q4._lib_dec = _LibQ4Fake()
    m_q4._lib_hip = object()
    m_q4._dflash2_max_b = 2
    m_q4._buf_presenca_bits_gpu = torch.zeros((4, 8), dtype=torch.int32)
    m_q4._buf_pp_b1_gpu = torch.zeros((1,), dtype=torch.float32)
    m_q4._pin_pp_b1_np = np.zeros((1,), dtype=np.float32)
    m_q4._buf_pp_lote_gpu = torch.zeros((4,), dtype=torch.float32)
    m_q4._pin_pp_lote_np = np.zeros((4,), dtype=np.float32)
    # Sem buffers temporários -> False (A9 fail-loud).
    assert m_q4._tem_presence_penalty_hip() is False
    m_q4._buf_presenca_tmp_toks_gpu = torch.zeros((16,), dtype=torch.int32)
    m_q4._buf_presenca_tmp_cnt_gpu = torch.zeros((1,), dtype=torch.int32)
    m_q4._buf_presenca_tmp_slot_gpu = torch.zeros((1,), dtype=torch.int32)
    assert m_q4._tem_presence_penalty_hip() is True

    st_q4 = EstadoSlotQwen4(slot_id=0)
    st_q4.dflash2_valido = True
    st_q4.dflash2_rebaixado = False
    st_q4.dflash2_pos_sinc = 64
    st_q4.dflash2_pos_base = 0
    tr_q4_zero = _TrabalhoQwen4(
        id_req="q0", prompt_ids=[1, 2], max_tokens=16, temperatura=1.0, top_p=0.95,
        parar=[], parar_em_eos=True, resetar_sempre=False, presence_penalty=0.0, estado=st_q4, pos_atual=64,
    )
    tr_q4_pp = _TrabalhoQwen4(
        id_req="q1", prompt_ids=[1, 2], max_tokens=16, temperatura=0.0, top_p=0.95,
        parar=[], parar_em_eos=True, resetar_sempre=False, presence_penalty=1.5, estado=st_q4, pos_atual=64,
    )
    assert m_q4._dflash2_elegivel_trabalhos((tr_q4_pp,), 8) is True
    assert m_q4._dflash2_elegivel_trabalhos((tr_q4_zero, tr_q4_pp), 8) is True

    # 2. Flash-Next: com símbolos HIP nativos + todos os buffers em `_hg_bufs` (inclusive temporários A9).
    m_fl = object.__new__(MotorStandaloneMI300)
    m_fl.torch = torch
    m_fl.vagas = 4
    m_fl.contexto_max = 1024
    m_fl._usar_dflash2 = True
    m_fl._dflash2_motor = object()
    m_fl._usar_hipgraph_flash = True
    m_fl._lib_flash_decode = _LibFlashFake()
    m_fl._dflash2_max_b = 2
    m_fl._hg_bufs = {
        "presenca_bits_gpu": torch.zeros((4, 8), dtype=torch.int32),
        "pp_lote_f32": torch.zeros((4,), dtype=torch.float32),
        "np_pp_lote_f32": np.zeros((4,), dtype=np.float32),
        "slot_ids_lote": torch.zeros((4,), dtype=torch.int32),
    }
    assert m_fl._tem_presence_penalty_hip_flash() is False
    m_fl._hg_bufs["presenca_tmp_toks_gpu"] = torch.zeros((16,), dtype=torch.int32)
    m_fl._hg_bufs["presenca_tmp_cnt_gpu"] = torch.zeros((1,), dtype=torch.int32)
    m_fl._hg_bufs["presenca_tmp_slot_gpu"] = torch.zeros((1,), dtype=torch.int32)
    assert m_fl._tem_presence_penalty_hip_flash() is True

    st_fl = EstadoSlotMI300(slot_id=0)
    st_fl.dflash2_valido = True
    st_fl.dflash2_rebaixado = False
    st_fl.dflash2_pos_sinc = 64
    st_fl.dflash2_pos_base = 0
    tr_fl_zero = _TrabalhoDecodificacao(
        id_req="f0", prompt_ids=[1, 2], max_tokens=16, temperatura=1.0, top_p=0.95,
        parar=[], parar_em_eos=True, resetar_sempre=False, presence_penalty=0.0, estado=st_fl, pos_atual=64,
    )
    tr_fl_pp = _TrabalhoDecodificacao(
        id_req="f1", prompt_ids=[1, 2], max_tokens=16, temperatura=0.0, top_p=0.95,
        parar=[], parar_em_eos=True, resetar_sempre=False, presence_penalty=0.5, estado=st_fl, pos_atual=64,
    )
    assert m_fl._dflash2_elegivel_trabalhos((tr_fl_pp,), 1, 8) is True
    assert m_fl._dflash2_elegivel_trabalhos((tr_fl_zero, tr_fl_pp), 2, 8) is True

    # 3. Empacotamento greedy + pp!=0: `params_b1[0] == 0` no Flash-Next e `modo_flags == 2` no Qwen4.
    assert _empacotar_params_amostragem_b1(0.0, 0.95) == (0, 0, 0, 0, 0, 0)
    assert _empacotar_params_amostragem_b1(1.0, 0.0) == (0, 0, 0, 0, 0, 0)
    assert _empacotar_params_amostragem_b1(0.7, 0.95, 20, 0.0, seed64=42)[0] != 0
    assert _empacotar_params_amostragem_req(0.0, 0.95, 20, 0.0, usar_spec=True)[0] == 2
    assert _empacotar_params_amostragem_req(0.7, 0.95, 20, 0.0, usar_spec=True, seed64=42)[0] == 3

    # 4. Espelho CPU bit-exato de `kernel_{q4,fn}_aplicar_presence_penalty_lote_bf16` vs host (A1/A2/A4/A5/A6):
    #    - Testa contracaso exato da revisão: `z1=20.0, z2=19.75, pp=0.3` (Qwen4 A4) e `z1=9.03, pp=1.2` (Flash A5)
    #      provando 0-ULP idêntico entre GPU kernel RNE e `_aplicar_presence_penalty_logits*(..., arredondar_bf16=True)`.
    V_mini = 64
    for pp_teste in (0.3, 0.5, 1.2, 1.5, -0.35, -2.0):
        base_f32 = torch.tensor(
            [20.0, 19.75, 9.03125, 7.8125, -4.5, 0.05] + [float(i - 30) * 0.37 for i in range(V_mini - 6)],
            dtype=torch.float32,
        )
        base_bf16 = base_f32.to(torch.bfloat16)
        u16_base = base_bf16.view(torch.uint16).tolist()
        # L=4 com S_0 = {0, 35} e drafts [d0=2, d1=2 (dup!), d2=0 (já em S_0!)]
        bits = [[0, 0], [0, 0]]
        bits[0][0] |= (1 << 0)
        bits[0][1] |= (1 << (35 - 32))
        ids_spec = [[99, 2, 2, 0], [99, 5, 6, 7]]
        logits_in = [list(u16_base) for _ in range(8)]  # B=2 (vaga 0 ativa, vaga 1 dummy slot=2)
        max_in = [[-999.0, -999.0] for _ in range(8)]
        out_u16, out_max, out_argmax = _espelho_kernel_presence_penalty_lote_bf16(
            logits_in, max_in, bits, ids_spec, slot_ids=[0, 2], pp_lote=[pp_teste, 1.5], n_slots=2, V=V_mini
        )
        # Vaga 1 é dummy (`slot=2 >= n_slots=2`): 100% intocada.
        for l_d in range(4):
            assert out_u16[4 + l_d] == u16_base
            assert out_max is not None and out_max[4 + l_d] == [-999.0, -999.0]
        # Vaga 0 (`l=0..3`): bit-exato 0-ULP contra ambos os motores host com `arredondar_bf16=True`!
        l_host_q4 = _aplicar_presence_penalty_logits(
            torch,
            base_bf16.unsqueeze(0).repeat(4, 1).to(torch.float32),
            pp_teste,
            {0, 35},
            drafts=[2, 2, 0],
            arredondar_bf16=True,
        )
        l_host_fl = _aplicar_presence_penalty_logits_flash(
            torch,
            base_bf16.unsqueeze(0).repeat(4, 1).to(torch.float32),
            pp_teste,
            {0, 35},
            drafts=[2, 2, 0],
            arredondar_bf16=True,
        )
        for l_a in range(4):
            got_gpu_f32 = torch.tensor([_bf16_para_f32_cpu(h) for h in out_u16[l_a]], dtype=torch.float32)
            assert torch.equal(got_gpu_f32, l_host_q4[l_a]), f"Qwen4 mismatch pp={pp_teste} l={l_a}"
            assert torch.equal(got_gpu_f32, l_host_fl[l_a]), f"Flash mismatch pp={pp_teste} l={l_a}"
            assert out_max is not None
            assert out_max[l_a][0] == pytest.approx(float(got_gpu_f32.max().item()))
            assert out_argmax[l_a] == int(torch.argmax(l_host_q4[l_a]).item())

    # 4b. `_amostrar_logits` e `_amostrar_especulativo_t4` em greedy com entrada BF16 devem empatar bit a bit com o kernel GPU (A4/A5).
    logits_cc = torch.tensor([20.0, 19.75, -5.0, -5.0], dtype=torch.bfloat16)
    # Em BF16 RNE: 20.0 - 0.3 = 19.7 -> 19.75 (desempate pelo menor índice => token 0, idêntico ao kernel GPU!).
    assert m_q4._amostrar_logits(logits_cc, 0.0, 0.95, presence_penalty=0.3, tokens_vistos={0}) == 0
    assert m_fl._amostrar_logits(logits_cc, 0.0, 0.95, presence_penalty=0.3, tokens_vistos={0}) == 0
    toks_q4, ac_q4 = m_q4._amostrar_especulativo_t4(
        logits_cc.unsqueeze(0).repeat(4, 1), [0, 1, 1], 0.0, 0.95, presence_penalty=0.3, tokens_vistos={0}
    )
    toks_fl, ac_fl = m_fl._amostrar_especulativo_t4(
        logits_cc.unsqueeze(0).repeat(4, 1), [0, 1, 1], 0.0, 0.95, presence_penalty=0.3, tokens_vistos={0}
    )
    assert (toks_q4, ac_q4) == (toks_fl, ac_fl) and toks_q4[0] == 0

    # 4c. D-R32-1 fail-loud (A1/A2): `!isfinite(pp)` (NaN / ±Inf) envenena `row[0]=0x7FC0`, `max_vals_blks=NaN`
    #     e a verificação greedy `win_ord == 0xFFFFFFFFu` retorna `-1` (nunca token `0`).
    row_finita = [_f32_para_bf16_rne_cpu(1.0 + 0.1 * i) for i in range(16)]
    for pp_ruim in (float("nan"), float("inf"), float("-inf")):
        out_u16_r, out_max_r, argmax_r = _espelho_kernel_presence_penalty_lote_bf16(
            [list(row_finita)],
            [[2.5, 2.5]],
            [[1]],
            None,
            slot_ids=[0],
            pp_lote=[pp_ruim],
            n_slots=1,
            V=16,
        )
        assert out_u16_r[0][0] == 0x7FC0
        assert out_max_r is not None and math.isnan(out_max_r[0][0])
        assert argmax_r == [-1], f"Greedy silently accepted NaN for pp={pp_ruim}: {argmax_r}"


def test_presence_penalty_hip_nativo_qwen4_e_flash_contratos_host_e_backup() -> None:
    """Valida contratos host/GPU de `presence_penalty` (A3/A7/A9) em Qwen4 e Flash-Next.

    @return None
    @llmdoc Cobre: (1) `_marcar_presenca_tokens_host*` normal + fail-loud `ValueError` em `slot_id` inválido (A9);
            (2) `_inicializar_presenca_slot_gpu*` zerando bitmask na readmissão da vaga e marcando `tok_inicial`;
            (3) backup/restore de `__presenca_bits_gpu__` em `_salvar_estados_recorrentes_slots`/`_restaurar_estados_recorrentes_slots`;
            (4) ordem exata de `mk_fn_aplicar_presence_penalty_lote_bf16` e `mk_fn_marcar_presenca_aceitos_lote` nos
            corpos `_corpo_megagrafo_b1_temp_hipgraph_flash` e `_corpo_megagrafo_lote_temp_hipgraph_flash`;
            (5) `_inicializar_presenca_slot_gpu` no Qwen4 executado sob `self._trava_gpu` (A3).
    """
    import inspect
    import threading
    from types import SimpleNamespace
    import numpy as np

    torch = pytest.importorskip("torch")
    from redline.engine.flash_next_engine import (
        MotorStandaloneMI300,
        T_PASSO_MTP,
        VOCAB_QWEN38,
    )
    from redline.engine.qwen4_engine import (
        MotorQwen4MI300,
        VOCAB_QWEN4,
    )

    # 1. `_marcar_presenca_tokens_host*` + `_inicializar_presenca_slot_gpu*` (Flash-Next & Qwen4) + fail-loud A9.
    chamadas_fl: list[tuple[Any, ...]] = []
    chamadas_q4: list[tuple[Any, ...]] = []

    class _LibFl:
        def mk_fn_aplicar_presence_penalty_lote_bf16(self, *args):
            return 0

        def mk_fn_marcar_presenca_aceitos_lote(self, *args):
            chamadas_fl.append(args)
            return 0

    class _LibQ4:
        def mk_q4_aplicar_presence_penalty_lote_bf16(self, *args):
            return 0

        def mk_q4_marcar_presenca_aceitos_lote(self, *args):
            chamadas_q4.append(args)
            return 0

    torch_stub = SimpleNamespace(
        inference_mode=torch.inference_mode,
        tensor=torch.tensor,
        int32=torch.int32,
        cuda=SimpleNamespace(current_stream=lambda: SimpleNamespace(cuda_stream=777)),
    )

    m_fl = object.__new__(MotorStandaloneMI300)
    m_fl.torch = torch_stub
    m_fl.vagas = 4
    m_fl._lib_flash_decode = _LibFl()
    m_fl._hg_bufs = {
        "presenca_bits_gpu": torch.full((4, 8), 0x55, dtype=torch.int32),
        "pp_lote_f32": torch.zeros((4,), dtype=torch.float32),
        "np_pp_lote_f32": np.zeros((4,), dtype=np.float32),
        "slot_ids_lote": torch.zeros((4,), dtype=torch.int32),
        "presenca_tmp_toks_gpu": torch.zeros((16,), dtype=torch.int32),
        "presenca_tmp_cnt_gpu": torch.zeros((1,), dtype=torch.int32),
        "presenca_tmp_slot_gpu": torch.zeros((1,), dtype=torch.int32),
    }
    m_fl._inicializar_presenca_slot_gpu_flash(1, 42, presence_penalty=1.5)
    assert bool((m_fl._hg_bufs["presenca_bits_gpu"][1] == 0).all().item())
    assert bool((m_fl._hg_bufs["presenca_bits_gpu"][0] == 0x55).all().item())
    assert len(chamadas_fl) == 1
    assert int(m_fl._hg_bufs["presenca_tmp_toks_gpu"][0].item()) == 42
    assert int(m_fl._hg_bufs["presenca_tmp_cnt_gpu"][0].item()) == 1
    assert int(m_fl._hg_bufs["presenca_tmp_slot_gpu"][0].item()) == 1
    assert chamadas_fl[0][4:] == (1, 16, 16, 4, VOCAB_QWEN38, 777)
    with pytest.raises(ValueError):
        m_fl._marcar_presenca_tokens_host_flash(-1, [10])
    with pytest.raises(ValueError):
        m_fl._marcar_presenca_tokens_host_flash(4, [10])

    # Backup/restore de `__presenca_bits_gpu__` no Flash-Next durante captura de HIP Graph.
    from redline.engine.flash_next_engine import CAMADAS_GDN_QWEN38

    m_fl.estados_zeraveis = []
    m_fl._garantir_gdn_comitado_slots = lambda _slots: None
    m_fl.estados_gpu = {"model.layers.1.ple.ple_conv_state": torch.zeros((4, 2), dtype=torch.bfloat16)}
    for c_gdn in CAMADAS_GDN_QWEN38:
        m_fl.estados_gpu[f"model.layers.{c_gdn}.linear_attn.conv_state"] = torch.zeros((4, 2), dtype=torch.bfloat16)
        m_fl.estados_gpu[f"model.layers.{c_gdn}.linear_attn.replayssm.ckpt"] = torch.zeros((4, 2), dtype=torch.float32)
    m_fl._hg_bufs["presenca_bits_gpu"][2].fill_(0x1234)
    bkp = m_fl._salvar_estados_recorrentes_slots([2])
    assert "__presenca_bits_gpu__" in bkp and 2 in bkp["__presenca_bits_gpu__"]
    m_fl._hg_bufs["presenca_bits_gpu"][2].fill_(0x7FFF)
    m_fl._restaurar_estados_recorrentes_slots(bkp)
    assert bool((m_fl._hg_bufs["presenca_bits_gpu"][2] == 0x1234).all().item())

    # Qwen4 `_inicializar_presenca_slot_gpu` + fail-loud A9.
    m_q4 = object.__new__(MotorQwen4MI300)
    m_q4.torch = torch_stub
    m_q4.vagas = 4
    m_q4._lib_dec = _LibQ4()
    m_q4._buf_presenca_bits_gpu = torch.full((4, 8), 0x33, dtype=torch.int32)
    m_q4._buf_pp_b1_gpu = torch.zeros((1,), dtype=torch.float32)
    m_q4._pin_pp_b1_np = np.zeros((1,), dtype=np.float32)
    m_q4._buf_pp_lote_gpu = torch.zeros((4,), dtype=torch.float32)
    m_q4._pin_pp_lote_np = np.zeros((4,), dtype=np.float32)
    m_q4._buf_presenca_tmp_toks_gpu = torch.zeros((16,), dtype=torch.int32)
    m_q4._buf_presenca_tmp_cnt_gpu = torch.zeros((1,), dtype=torch.int32)
    m_q4._buf_presenca_tmp_slot_gpu = torch.zeros((1,), dtype=torch.int32)
    m_q4._inicializar_presenca_slot_gpu(2, 99, presence_penalty=0.5)
    assert bool((m_q4._buf_presenca_bits_gpu[2] == 0).all().item())
    assert len(chamadas_q4) == 1
    assert chamadas_q4[0][4:] == (1, 16, 16, 4, VOCAB_QWEN4, 777)
    with pytest.raises(ValueError):
        m_q4._marcar_presenca_tokens_host(4, [7])

    # 2. Ordem exata dos kernels nos corpos `_corpo_megagrafo_{b1,lote}_temp_hipgraph_flash` (A7).
    ordem_ops: list[tuple[str, tuple[Any, ...]]] = []

    class _LibOrdem:
        def __getattr__(self, nome: str):
            def _fn(*args: Any) -> int:
                ordem_ops.append((nome, args))
                return 0
            return _fn

    m_ord = object.__new__(MotorStandaloneMI300)
    m_ord.vagas = 4
    m_ord.contexto_max = 4096
    m_ord._lib_flash_decode = _LibOrdem()
    m_ord.pesos_gpu = {"lm_head.weight": torch.zeros((8, 8), dtype=torch.bfloat16)}
    m_ord._taps_dest_mtp3_se_ativo = lambda *_a, **_kw: None
    m_ord._corpo_target_hipgraph_flash = lambda *_a, **_kw: ordem_ops.append(("target", ()))
    m_ord._corpo_draft_hipgraph_flash = lambda *_a, **_kw: ordem_ops.append(("draft", ()))
    bufs_ord = {
        "mixed_final": torch.zeros((16, 8), dtype=torch.bfloat16),
        "lm_logits_bf16": torch.zeros((16, 8), dtype=torch.bfloat16),
        "lm_max_vals": torch.zeros((16, 2), dtype=torch.float32),
        "lm_hist_bf16": torch.zeros((16, 8), dtype=torch.int32),
        "ids_target": torch.zeros((16,), dtype=torch.int32),
        "pos_por_req": torch.zeros((4,), dtype=torch.int32),
        "params_amostragem_b1": torch.zeros((6,), dtype=torch.int32),
        "params_amostragem_lote": torch.zeros((4, 6), dtype=torch.int32),
        "flags_vaga_lote": torch.zeros((4,), dtype=torch.int32),
        "leviathan_scratch_b1": torch.zeros((16,), dtype=torch.int32),
        "leviathan_scratch_lote": torch.zeros((4, 16), dtype=torch.int32),
        "alvos_target": torch.zeros((16,), dtype=torch.int32),
        "aceitos_por_req": torch.zeros((4,), dtype=torch.int32),
        "ids_draft_sync": torch.zeros((16,), dtype=torch.int32),
        "pos_draft_1": torch.zeros((4,), dtype=torch.int32),
        "pos_draft_2": torch.zeros((4,), dtype=torch.int32),
        "out_drafts_3": torch.zeros((3, 4), dtype=torch.int32),
        "saida_megagrafo_b1": torch.zeros((8,), dtype=torch.int32),
        "saida_megagrafo_lote": torch.zeros((4, 8), dtype=torch.int32),
        "presenca_bits_gpu": torch.zeros((4, 8), dtype=torch.int32),
        "pp_lote_f32": torch.zeros((4,), dtype=torch.float32),
        "np_pp_lote_f32": np.zeros((4,), dtype=np.float32),
        "slot_ids_lote": torch.zeros((4,), dtype=torch.int32),
        "presenca_tmp_toks_gpu": torch.zeros((16,), dtype=torch.int32),
        "presenca_tmp_cnt_gpu": torch.zeros((1,), dtype=torch.int32),
        "presenca_tmp_slot_gpu": torch.zeros((1,), dtype=torch.int32),
    }
    m_ord._hg_bufs = bufs_ord
    m_ord._corpo_megagrafo_b1_temp_hipgraph_flash(0, 0, bufs_ord, 901)
    nomes_b1 = [n for n, _ in ordem_ops]
    assert nomes_b1 == [
        "target",
        "mk_fn_lm_head_logits_bf16",
        "mk_fn_aplicar_presence_penalty_lote_bf16",
        "mk_fn_amostrar_leviathan_preparar_draft_b1",
        "mk_fn_marcar_presenca_aceitos_lote",
        "draft",
        "mk_fn_empacotar_saida_megagrafo_b1",
    ]
    assert ordem_ops[2][1][6:] == (1, T_PASSO_MTP, 4, VOCAB_QWEN38, 901)
    assert ordem_ops[4][1][4:] == (1, T_PASSO_MTP, T_PASSO_MTP, 4, VOCAB_QWEN38, 901)

    ordem_ops.clear()
    m_ord._corpo_megagrafo_lote_temp_hipgraph_flash(4, 0, 0, bufs_ord, 902)
    nomes_lote = [n for n, _ in ordem_ops]
    assert nomes_lote == [
        "target",
        "mk_fn_lm_head_logits_bf16",
        "mk_fn_aplicar_presence_penalty_lote_bf16",
        "mk_fn_amostrar_leviathan_preparar_draft_lote",
        "mk_fn_marcar_presenca_aceitos_lote",
        "draft",
        "mk_fn_empacotar_saida_megagrafo_batched",
    ]
    assert ordem_ops[2][1][6:] == (4, T_PASSO_MTP, 4, VOCAB_QWEN38, 902)
    assert ordem_ops[4][1][4:] == (4, T_PASSO_MTP, T_PASSO_MTP, 4, VOCAB_QWEN38, 902)

    # 3. Qwen4 A3 (AST estrutural): TODA chamada `self._inicializar_presenca_slot_gpu(...)` em
    #    `_executar_geracao_interna` deve estar estritamente aninhada dentro de `with self._trava_gpu:`.
    import ast
    import textwrap

    arvore = ast.parse(textwrap.dedent(inspect.getsource(MotorQwen4MI300._executar_geracao_interna)))
    chamadas_init_encontradas = 0

    def _eh_with_trava_gpu(no_with: ast.With) -> bool:
        for item in no_with.items:
            expr = item.context_expr
            if (
                isinstance(expr, ast.Attribute)
                and expr.attr == "_trava_gpu"
                and isinstance(expr.value, ast.Name)
                and expr.value.id == "self"
            ):
                return True
        return False

    def _visitar(no: ast.AST, sob_trava: bool) -> None:
        nonlocal chamadas_init_encontradas
        if isinstance(no, ast.With):
            sob_trava_filho = sob_trava or _eh_with_trava_gpu(no)
            for stmt in no.body:
                _visitar(stmt, sob_trava_filho)
            return
        if isinstance(no, ast.Call):
            fn = no.func
            if (
                isinstance(fn, ast.Attribute)
                and fn.attr == "_inicializar_presenca_slot_gpu"
                and isinstance(fn.value, ast.Name)
                and fn.value.id == "self"
            ):
                chamadas_init_encontradas += 1
                assert sob_trava, "_inicializar_presenca_slot_gpu outside `with self._trava_gpu:` (A3 regression)"
        for filho in ast.iter_child_nodes(no):
            _visitar(filho, sob_trava)

    _visitar(arvore, False)
    assert chamadas_init_encontradas >= 1


def test_presence_penalty_hip_gpu_real_paridade_bit_exata_e_dr32_1() -> None:
    """Executa os binários reais `qwen4_decode.so` e `flash_decode.so` na GPU validando 0-ULP e D-R32-1 (A1/A2/A6).

    @return None
    @llmdoc Prova direta no silício (ignorada automaticamente quando não há GPU/ROCm ou `.so` compilado):
            (1) `mk_{q4,fn}_marcar_presenca_aceitos_lote` + `mk_{q4,fn}_aplicar_presence_penalty_lote_bf16` com
            bitmask, deduplicação `S_0 U {d_0..d_{l-1}}`, dummy `slot >= n_slots` intocado, `max_vals_blks` exato e
            paridade 0-ULP contra `_aplicar_presence_penalty_logits*(..., arredondar_bf16=True)` em
            `pp in {0.3, 0.5, 1.2, 1.5, -0.35, -2.0}`; (2) `!isfinite(pp)` (`NaN`/`+Inf`/`-Inf`) envenena `row[0]`
            com `NaN` (`0x7FC0`) e faz o amostrador greedy GPU retornar `-1` (D-R32-1 A1/A2).
    """
    import ctypes
    import os
    from pathlib import Path

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("ROCm GPU unavailable in this CPU environment")

    env_build = os.environ.get("REDLINE_BUILD_DIR", "").strip()
    if env_build:
        candidatos_build = [Path(env_build)]
    else:
        candidatos_build = [
            Path(__file__).resolve().parents[1] / "build" / "gfx942",
            Path("/opt/redline/build/gfx942"),
        ]
    build_dir = candidatos_build[0]
    for cand_b in candidatos_build:
        if (cand_b / "qwen4_decode.so").is_file() and (cand_b / "flash_decode.so").is_file():
            build_dir = cand_b
            break
    so_q4 = build_dir / "qwen4_decode.so"
    so_fn = build_dir / "flash_decode.so"
    if not (so_q4.is_file() and so_fn.is_file()):
        pytest.skip(f".so binaries missing in {[str(c) for c in candidatos_build]}")

    from redline.engine.flash_next_engine import (
        _aplicar_presence_penalty_logits_flash,
        _configurar_assinaturas_flash_decode,
    )
    from redline.engine.qwen4_engine import (
        _aplicar_presence_penalty_logits,
        _carregar_lib_qwen4_decode,
    )

    lib_q4, _cam_q4 = _carregar_lib_qwen4_decode(build_dir, lambda _m: None)
    assert lib_q4 is not None
    lib_fn = ctypes.CDLL(str(so_fn))
    _configurar_assinaturas_flash_decode(lib_fn)
    assert hasattr(lib_q4, "mk_q4_aplicar_presence_penalty_lote_bf16")
    assert hasattr(lib_fn, "mk_fn_aplicar_presence_penalty_lote_bf16")

    dev = torch.device("cuda")
    stream = int(torch.cuda.current_stream().cuda_stream)
    V = 256
    v_words = (V + 31) // 32
    n_slots = 2
    B = 2
    L = 4

    for nome, eh_q4 in (("qwen4", True), ("flash", False)):
        bits_gpu = torch.zeros((n_slots, v_words), dtype=torch.int32, device=dev)
        # Marca S_0 = {0, 35} na vaga 0 via kernel real `mk_{q4,fn}_marcar_presenca_aceitos_lote`!
        toks_ini = torch.tensor([[0, 35, 99, 99], [5, 6, 7, 8]], dtype=torch.int32, device=dev)
        cnt_ini = torch.tensor([2, 4], dtype=torch.int32, device=dev)
        slots_ini = torch.tensor([0, 2], dtype=torch.int32, device=dev)  # vaga 1 é dummy (slot=2 >= n_slots)
        if eh_q4:
            rc = lib_q4.mk_q4_marcar_presenca_aceitos_lote(
                toks_ini.data_ptr(), cnt_ini.data_ptr(), slots_ini.data_ptr(), bits_gpu.data_ptr(),
                B, L, L, n_slots, V, stream,
            )
        else:
            rc = lib_fn.mk_fn_marcar_presenca_aceitos_lote(
                toks_ini.data_ptr(), cnt_ini.data_ptr(), slots_ini.data_ptr(), bits_gpu.data_ptr(),
                B, L, L, n_slots, V, stream,
            )
        assert rc == 0, f"{nome}: marcar_presenca failed rc={rc}"

        base_f32 = torch.tensor(
            [20.0, 19.75, 9.03125, 7.8125, -4.5, 0.05] + [float((i % 61) - 30) * 0.37 for i in range(V - 6)],
            dtype=torch.float32,
        )
        base_bf16 = base_f32.to(torch.bfloat16)
        ids_spec = torch.tensor(
            [[99, 2, 2, 0], [99, 5, 6, 7]],
            dtype=(torch.int64 if eh_q4 else torch.int32),
            device=dev,
        )
        for pp_val in (0.3, 0.5, 1.2, 1.5, -0.35, -2.0):
            logits_gpu = base_bf16.to(dev).unsqueeze(0).repeat(B * L, 1).contiguous()
            n_blks = max(1, min(304, (V + 511) // 512))
            max_gpu = torch.full((B * L, n_blks), -999.0, dtype=torch.float32, device=dev)
            pp_gpu = torch.tensor([pp_val, 1.5], dtype=torch.float32, device=dev)
            if eh_q4:
                rc = lib_q4.mk_q4_aplicar_presence_penalty_lote_bf16(
                    logits_gpu.data_ptr(), max_gpu.data_ptr(), bits_gpu.data_ptr(),
                    ids_spec.data_ptr(), 1, slots_ini.data_ptr(), pp_gpu.data_ptr(),
                    B, L, n_slots, V, stream,
                )
            else:
                rc = lib_fn.mk_fn_aplicar_presence_penalty_lote_bf16(
                    logits_gpu.data_ptr(), max_gpu.data_ptr(), bits_gpu.data_ptr(),
                    ids_spec.data_ptr(), slots_ini.data_ptr(), pp_gpu.data_ptr(),
                    B, L, n_slots, V, stream,
                )
            assert rc == 0
            torch.cuda.synchronize()
            got_cpu = logits_gpu.cpu().to(torch.float32)
            # Dummy slot=2 intocado!
            for l_d in range(L):
                assert torch.equal(got_cpu[L + l_d], base_bf16.to(torch.float32))
            # Vaga 0 bit-exata 0-ULP contra referência host `arredondar_bf16=True`!
            ref_fn = _aplicar_presence_penalty_logits if eh_q4 else _aplicar_presence_penalty_logits_flash
            ref = ref_fn(
                torch, base_bf16.unsqueeze(0).repeat(L, 1).to(torch.float32), pp_val, {0, 35},
                drafts=[2, 2, 0], arredondar_bf16=True,
            )
            for l_a in range(L):
                assert torch.equal(got_cpu[l_a], ref[l_a]), f"{nome} pp={pp_val} l={l_a} diverged on the GPU"
                assert float(max_gpu[l_a, 0].item()) == pytest.approx(float(ref[l_a].max().item()))

        # D-R32-1 fail-loud real em GPU: `!isfinite(pp)` envenena `row[0]=0x7FC0` e greedy devolve `-1` (A1/A2)!
        for pp_ruim in (float("nan"), float("inf"), float("-inf")):
            logits_bad = base_bf16.to(dev).unsqueeze(0).repeat(L, 1).contiguous()
            n_blks = max(1, min(304, (V + 511) // 512))
            max_bad = torch.full((L, n_blks), 20.0, dtype=torch.float32, device=dev)
            slots_1 = torch.tensor([0], dtype=torch.int32, device=dev)
            pp_bad = torch.tensor([pp_ruim], dtype=torch.float32, device=dev)
            if eh_q4:
                rc = lib_q4.mk_q4_aplicar_presence_penalty_lote_bf16(
                    logits_bad.data_ptr(), max_bad.data_ptr(), bits_gpu.data_ptr(),
                    0, 0, slots_1.data_ptr(), pp_bad.data_ptr(),
                    1, L, n_slots, V, stream,
                )
            else:
                rc = lib_fn.mk_fn_aplicar_presence_penalty_lote_bf16(
                    logits_bad.data_ptr(), max_bad.data_ptr(), bits_gpu.data_ptr(),
                    0, slots_1.data_ptr(), pp_bad.data_ptr(),
                    1, L, n_slots, V, stream,
                )
            assert rc == 0
            torch.cuda.synchronize()
            assert int(logits_bad[0, 0].view(torch.uint16).item()) == 0x7FC0
            assert math.isnan(float(max_bad[0, 0].item()))
            # Executa o kernel greedy real de verificação (A1 Flash / A2 Qwen4) sobre `logits_bad`!
            if eh_q4:
                hist_q4 = torch.zeros((L, 65536), dtype=torch.int32, device=dev)
                ids_t_q4 = torch.tensor([99, 1, 2, 3], dtype=torch.int64, device=dev)
                pos_q4 = torch.tensor([16], dtype=torch.int32, device=dev)
                params_q4 = torch.tensor([[2, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.uint32, device=dev)
                scratch_q4 = torch.zeros((8,), dtype=torch.int32, device=dev)
                alvos_q4 = torch.zeros((L,), dtype=torch.int32, device=dev)
                aceitos_q4 = torch.zeros((1,), dtype=torch.int32, device=dev)
                draft_in_q4 = torch.zeros((L,), dtype=torch.int64, device=dev)
                pos_sync_q4 = torch.zeros((1,), dtype=torch.int32, device=dev)
                pos_d1_q4 = torch.zeros((1,), dtype=torch.int32, device=dev)
                pos_d2_q4 = torch.zeros((1,), dtype=torch.int32, device=dev)
                rc_s = lib_q4.mk_q4_amostrar_leviathan_preparar_draft_lote(
                    logits_bad.data_ptr(), max_bad.data_ptr(), hist_q4.data_ptr(),
                    ids_t_q4.data_ptr(), pos_q4.data_ptr(), slots_1.data_ptr(), params_q4.data_ptr(),
                    scratch_q4.data_ptr(), alvos_q4.data_ptr(), aceitos_q4.data_ptr(),
                    draft_in_q4.data_ptr(), pos_sync_q4.data_ptr(), pos_d1_q4.data_ptr(), pos_d2_q4.data_ptr(),
                    1, n_slots, V, stream,
                )
                assert rc_s == 0
                torch.cuda.synchronize()
                assert int(aceitos_q4[0].item()) == 0 and int(alvos_q4[0].item()) == -1
            else:
                hist_fn = torch.zeros((L, 65536), dtype=torch.int32, device=dev)
                ids_t_fn = torch.tensor([99, 1, 2, 3], dtype=torch.int32, device=dev)
                pos_fn = torch.tensor([16], dtype=torch.int32, device=dev)
                params_fn = torch.zeros((6,), dtype=torch.uint32, device=dev)  # greedy (`params_u32[0]==0`)
                scratch_fn = torch.zeros((16,), dtype=torch.int32, device=dev)
                alvos_fn = torch.zeros((L,), dtype=torch.int32, device=dev)
                aceitos_fn = torch.zeros((1,), dtype=torch.int32, device=dev)
                draft_in_fn = torch.zeros((L,), dtype=torch.int32, device=dev)
                pos_d1_fn = torch.zeros((1,), dtype=torch.int32, device=dev)
                pos_d2_fn = torch.zeros((1,), dtype=torch.int32, device=dev)
                rc_s = lib_fn.mk_fn_amostrar_leviathan_preparar_draft_b1(
                    logits_bad.data_ptr(), max_bad.data_ptr(), hist_fn.data_ptr(),
                    ids_t_fn.data_ptr(), pos_fn.data_ptr(), params_fn.data_ptr(),
                    scratch_fn.data_ptr(), alvos_fn.data_ptr(), aceitos_fn.data_ptr(),
                    draft_in_fn.data_ptr(), pos_d1_fn.data_ptr(), pos_d2_fn.data_ptr(),
                    V, 1024, stream,
                )
                assert rc_s == 0
                torch.cuda.synchronize()
                assert int(aceitos_fn[0].item()) == 0 and int(alvos_fn[0].item()) == -1


def test_template_reasoning_effort_fail_loud_top_k_ipc_e_contagem_mi300() -> None:
    """Garante encaminhamento de `reasoning_effort`, fail-loud no template, `top_k=20` IPC e contagem efetiva (A1/A2/A3/A6).

    @return None
    @llmdoc Verifica sem GPU que `_formatar_prompt_ids_sanitizado` propaga `reasoning_effort` somente com raciocínio
            ativo e não engole `TypeError` descartando `enable_thinking`/`tools`, que `gerar_streaming_requisicao`
            aplica `top_k=20` quando omitido nos dois motores e que `MotorMI300.contar_tokens` normaliza
            `variaveis_template` pelo `raciocinio_padrao` efetivo do motor.
    """
    from typing import Any

    from redline.engine.flash_next_engine import MotorStandaloneMI300, _formatar_prompt_ids_sanitizado
    from redline.engine.qwen4_engine import MotorQwen4MI300
    from redline.server.backend.mi300_worker import MotorMI300

    class _TokenizadorEspiao:
        def __init__(self, falhar_type_error: bool = False) -> None:
            self.falhar_type_error = falhar_type_error
            self.ultimo_kwargs: dict[str, Any] = {}

        def apply_chat_template(self, chat: list[dict[str, Any]], **kwargs: Any) -> str:
            self.ultimo_kwargs = dict(kwargs)
            if self.falhar_type_error:
                raise TypeError("simulated template failure")
            return "|".join(f"{m['role']}:{m['content']}" for m in chat)

        def encode(self, texto: str, *, add_special_tokens: bool = False) -> list[int]:
            assert add_special_tokens is False
            return [ord(c) for c in texto]

    tok = _TokenizadorEspiao()
    _formatar_prompt_ids_sanitizado(tok, [{"papel": "user", "conteudo": "oi"}])
    assert tok.ultimo_kwargs["enable_thinking"] is False
    assert "reasoning_effort" not in tok.ultimo_kwargs

    _formatar_prompt_ids_sanitizado(
        tok,
        [{"papel": "user", "conteudo": "oi"}],
        variaveis_template={"reasoning_effort": "low"},
    )
    assert tok.ultimo_kwargs["enable_thinking"] is True
    assert tok.ultimo_kwargs["reasoning_effort"] == "low"

    _formatar_prompt_ids_sanitizado(
        tok,
        [{"papel": "user", "conteudo": "oi"}],
        variaveis_template={"enable_thinking": True, "reasoning_effort": "medium"},
        prefixo_forcado="<tool_call>\n",
    )
    assert tok.ultimo_kwargs["enable_thinking"] is False
    assert "reasoning_effort" not in tok.ultimo_kwargs

    tok_falho = _TokenizadorEspiao(falhar_type_error=True)
    with pytest.raises(TypeError, match="simulated template failure"):
        _formatar_prompt_ids_sanitizado(
            tok_falho,
            [{"papel": "user", "conteudo": "oi"}],
            ferramentas=[{"type": "function", "function": {"name": "x", "parameters": {}}}],
        )

    for cls_motor in (MotorQwen4MI300, MotorStandaloneMI300):
        m = cls_motor.__new__(cls_motor)
        m.contexto_max = 32768
        m._pool_prep = None
        m.formatar_prompt_ids = lambda *_a, **_kw: [1, 2, 3]  # type: ignore[method-assign]
        capturado: dict[str, Any] = {}

        def _exec_stub(_cap: dict[str, Any] = capturado, **kw: Any):
            _cap.update(kw)
            yield {"tipo": "fim", "motivo": "fim_turno"}

        m._executar_geracao_interna = _exec_stub  # type: ignore[method-assign]
        assert list(m.gerar_streaming_requisicao({"mensagens": [{"papel": "user", "conteudo": "oi"}]})) == [
            {"tipo": "fim", "motivo": "fim_turno"}
        ]
        assert capturado["max_tokens"] == 16384
        assert capturado["temperatura"] == pytest.approx(0.7)
        assert capturado["top_p"] == pytest.approx(0.80)
        assert capturado["top_k"] == 20

    class _TokenizadorContagemEspiao:
        def __init__(self) -> None:
            self.ultimas_variaveis: dict[str, Any] | None = None

        def contar_tokens(
            self,
            mensagens: list[dict[str, Any]],
            sistema: str = "",
            ferramentas: list[Any] | None = None,
            escolha_ferramenta: dict[str, Any] | None = None,
            variaveis_template: dict[str, Any] | None = None,
        ) -> int:
            self.ultimas_variaveis = dict(variaveis_template) if variaveis_template is not None else None
            return 10 if (variaveis_template or {}).get("enable_thinking") else 6

    espiao_cnt = _TokenizadorContagemEspiao()
    motor_th = MotorMI300(
        config_mi300={"modelo": "Qwen4-35B-A3B", "raciocinio_padrao": True},
        transporte=lambda _req: [{"tipo": "fim", "motivo": "fim_turno", "tokens_entrada": 10, "tokens_saida": 1}],
        tokenizador=espiao_cnt,
    )
    assert motor_th.estado()["default_reasoning"] is True
    assert motor_th.contar_tokens([{"papel": "user", "conteudo": "oi"}]) == 10
    assert espiao_cnt.ultimas_variaveis == {"enable_thinking": True}
