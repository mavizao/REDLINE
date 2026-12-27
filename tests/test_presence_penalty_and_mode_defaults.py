"""Testes CPU de `presence_penalty`, defaults por modo (Thinking vs Non-thinking) e telemetria em `/api/requests`.

Responsabilidades:
- Validar resolução de defaults Qwen por modo (`Thinking` vs `Non-thinking`), Mistral 5 e overrides via variáveis de
  ambiente (`REDLINE_PRESENCE_PENALTY`, `REDLINE_PRESENCE_PENALTY_THINKING`, `REDLINE_PRESENCE_PENALTY_NON_THINKING`,
  `REDLINE_PRESENCE_PENALTY_MISTRAL`).
- Validar tradutores HTTP Anthropic (`/v1/messages`) e OpenAI (`/v1/chat/completions`), além de `MotorMI300` e da fila
  (registro de `temperature`, `top_p`, `top_k` e `presence_penalty` na linha de `/api/requests`).
- Validar aplicação matemática exata de `presence_penalty` (1× por token único, sem dupla contagem em drafts repetidos,
  greedy e Leviathan especulativo, D-R32-1 fail-loud, e elegibilidade de DFlash2 com `presence_penalty`) em
  `MotorQwen4MI300` e `MotorStandaloneMI300` (Flash-Next).

@package tests
@llmdoc Suíte 100% CPU-only que cobre ponta a ponta HTTP -> Fila/Registro -> MotorMI300 -> Qwen4 e Flash-Next.
"""

from __future__ import annotations


import math
from pathlib import Path
from typing import Any

import pytest
from llm_http_server.contract import InvalidRequest
from llm_http_server.core.queue import MultiplexedQueue
from llm_http_server.metrics.registry import Registry
from llm_http_server.translators import anthropic as trad_anthropic
from llm_http_server.translators import openai as trad_openai

from redline.server.__main__ import MARCA
from redline.server.backend.mi300_worker import MotorMI300
from redline.server.backend.sampling import (
    padrao_min_p,
    padroes_amostragem_modo,
    validar_min_p,
    validar_presence_penalty,
)
from redline.server.core.model_catalog import ControladorTrocaModelo
from redline.engine.gpu_arch import carregar_biblioteca, configurar_simbolos, placa_ativa
from motor_simulado import motor_vazio


def test_padroes_amostragem_modo_oficial_e_overrides_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Confere defaults Qwen (Thinking vs Non-thinking), Mistral 5 e precedência das variáveis de ambiente."""
    for var in (
        "REDLINE_PRESENCE_PENALTY",
        "REDLINE_PRESENCE_PENALTY_THINKING",
        "REDLINE_PRESENCE_PENALTY_NON_THINKING",
        "REDLINE_PRESENCE_PENALTY_MISTRAL",
    ):
        monkeypatch.delenv(var, raising=False)

    assert padroes_amostragem_modo(True) == {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 0.0,
    }
    assert padroes_amostragem_modo(False) == {
        "temperature": 0.7,
        "top_p": 0.80,
        "top_k": 20,
        "presence_penalty": 1.5,
    }
    esperado_m5 = {
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 40,
        "min_p": 0.02,
        "presence_penalty": 0.0,
    }
    assert padroes_amostragem_modo(True, modelo="Mistral5-Flash-422B") == esperado_m5
    assert padroes_amostragem_modo(False, modelo="Mistral5-Flash-422B") == esperado_m5
    assert padrao_min_p("Mistral5-Flash-422B") == 0.02
    assert padrao_min_p("Qwen4-35B-A3B") == 0.0

    # Global override REDLINE_PRESENCE_PENALTY vale para ambos os modos quando o específico não está definido.
    monkeypatch.setenv("REDLINE_PRESENCE_PENALTY", "0.6")
    assert padroes_amostragem_modo(True)["presence_penalty"] == 0.6
    assert padroes_amostragem_modo(False)["presence_penalty"] == 0.6
    assert padroes_amostragem_modo(True, modelo="Mistral5-Flash-422B")["presence_penalty"] == 0.6

    # Override específico por modo/família vence o global.
    monkeypatch.setenv("REDLINE_PRESENCE_PENALTY_THINKING", "0.25")
    monkeypatch.setenv("REDLINE_PRESENCE_PENALTY_NON_THINKING", "1.2")
    monkeypatch.setenv("REDLINE_PRESENCE_PENALTY_MISTRAL", "0.4")
    assert padroes_amostragem_modo(True)["presence_penalty"] == 0.25
    assert padroes_amostragem_modo(False)["presence_penalty"] == 1.2
    assert padroes_amostragem_modo(True, modelo="Mistral5-Flash-422B")["presence_penalty"] == 0.4

    # Fail-loud para env inválido ou fora da faixa [-2, 2].
    monkeypatch.setenv("REDLINE_PRESENCE_PENALTY_THINKING", "3.0")
    with pytest.raises(ValueError):
        padroes_amostragem_modo(True)
    monkeypatch.setenv("REDLINE_PRESENCE_PENALTY_THINKING", "abc")
    with pytest.raises(ValueError):
        padroes_amostragem_modo(True)
    monkeypatch.setenv("REDLINE_PRESENCE_PENALTY_MISTRAL", "3.0")
    with pytest.raises(ValueError):
        padroes_amostragem_modo(True, modelo="Mistral5-Flash-422B")

    # Validador rejeita bool, NaN, Inf, overflow (10**400) e fora de [-2, 2], e normaliza -0.0 -> 0.0.
    assert validar_presence_penalty(-0.0) == 0.0
    assert validar_presence_penalty(-2.0) == -2.0
    assert validar_presence_penalty(2.0) == 2.0
    assert validar_min_p(0.0) == 0.0
    assert validar_min_p(0.5, modelo="Qwen4-35B-A3B") == 0.5
    assert validar_min_p(1.0, modelo="Mistral5-Flash-422B") == 1.0
    with pytest.raises(ValueError):
        validar_min_p(1.0)
    with pytest.raises(ValueError):
        validar_min_p(1.0, modelo="Qwen4-35B-A3B")
    with pytest.raises(ValueError):
        validar_min_p(1.0, modelo="Qwen3.8-Flash-Next")
    for invalido in (True, False, float("nan"), float("inf"), -2.1, 2.1, "1.0", 10**400, -(10**400)):
        with pytest.raises(ValueError):
            validar_presence_penalty(invalido)


MENSAGENS = [{"role": "user", "content": "oi"}]
EVENTOS_OK = (
    {"tipo": "inicio", "tokens_entrada": 10, "tokens_reaproveitados": 0},
    {"tipo": "texto", "delta": "ok"},
    {"tipo": "fim", "motivo": "fim_turno", "tokens_saida": 1},
)


def _motor_mi300(eventos=(), recebidas: list | None = None, **config):
    """Monta um `MotorMI300` sem worker.

    @param eventos Eventos que o transporte devolve em cada geração.
    @param recebidas Lista que guarda as requisições enviadas ao worker, ou None.
    @param config Campos a mais da configuração.
    @return Motor pronto para os tradutores e para a fila.
    """

    def transporte(requisicao: dict):
        if recebidas is not None:
            recebidas.append(requisicao)
        return iter(eventos)

    return MotorMI300(config_mi300={"modelo": "Qwen4-35B-A3B", **config}, transporte=transporte)


def _chamar(rota, corpo: dict, motor: MotorMI300, troca: ControladorTrocaModelo) -> dict:
    """Chama uma rota do pacote com o contexto do servidor e devolve a resposta."""
    return rota({"body": corpo, "headers": {}, "query": {}, "engine": motor, "registry": None, "switch": troca,
                 "brand": MARCA})


def _amostragem(requisicao: dict) -> tuple:
    """Lê os quatro campos de amostragem da requisição enviada ao worker."""
    return tuple(requisicao[campo] for campo in ("temperatura", "top_p", "top_k", "presence_penalty"))


def test_http_anthropic_e_openai_defaults_por_modo_e_presence_penalty(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Valida separação Thinking vs Non-thinking e validação de `presence_penalty` nos dois tradutores HTTP."""
    for var in (
        "REDLINE_PRESENCE_PENALTY",
        "REDLINE_PRESENCE_PENALTY_THINKING",
        "REDLINE_PRESENCE_PENALTY_NON_THINKING",
        "REDLINE_PRESENCE_PENALTY_MISTRAL",
    ):
        monkeypatch.delenv(var, raising=False)

    motor = _motor_mi300()

    # Anthropic Thinking por padrão quando `thinking` é omitido (`raciocinio_padrao=True`)
    p_an_padrao = trad_anthropic.convert_body(
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "oi"}],
        },
        motor,
    )
    assert (p_an_padrao["temperature"], p_an_padrao["top_p"], p_an_padrao["top_k"], p_an_padrao["presence_penalty"]) == (
        1.0,
        0.95,
        20,
        0.0,
    )

    p_an_th = trad_anthropic.convert_body(
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 64,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "messages": [{"role": "user", "content": "oi"}],
        },
        motor,
    )
    assert (p_an_th["temperature"], p_an_th["top_p"], p_an_th["top_k"], p_an_th["presence_penalty"]) == (
        1.0,
        0.95,
        20,
        0.0,
    )

    p_an_nt = trad_anthropic.convert_body(
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 64,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "oi"}],
        },
        motor,
    )
    assert (p_an_nt["temperature"], p_an_nt["top_p"], p_an_nt["top_k"], p_an_nt["presence_penalty"]) == (
        0.7,
        0.80,
        20,
        1.5,
    )

    # Anthropic override explícito de presence_penalty=0.5 em Non-thinking (default 1.5) e em Thinking (default 0.0),
    # além de recusa 400 fora de [-2, 2]
    p_an_ov = trad_anthropic.convert_body(
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 64,
            "thinking": {"type": "disabled"},
            "presence_penalty": 0.5,
            "messages": [{"role": "user", "content": "oi"}],
        },
        motor,
    )
    assert (
        p_an_ov["temperature"],
        p_an_ov["top_p"],
        p_an_ov["top_k"],
        p_an_ov["presence_penalty"],
    ) == (0.7, 0.80, 20, 0.5)

    p_an_ov_th = trad_anthropic.convert_body(
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 64,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "presence_penalty": 0.5,
            "messages": [{"role": "user", "content": "oi"}],
        },
        motor,
    )
    assert (
        p_an_ov_th["temperature"],
        p_an_ov_th["top_p"],
        p_an_ov_th["top_k"],
        p_an_ov_th["presence_penalty"],
    ) == (1.0, 0.95, 20, 0.5)
    for pp_bad in (True, 2.5, -2.5, float("nan"), float("inf"), 10**400):
        with pytest.raises(trad_anthropic.AnthropicError):
            trad_anthropic.convert_body(
                {
                    "model": "Qwen4-35B-A3B",
                    "max_tokens": 64,
                    "presence_penalty": pp_bad,
                    "messages": [{"role": "user", "content": "oi"}],
                },
                motor,
            )
    # Overflow em temperature / top_p também devolve 400 AnthropicError (A3)
    with pytest.raises(trad_anthropic.AnthropicError):
        trad_anthropic.convert_body(
            {"model": "Qwen4-35B-A3B", "max_tokens": 64, "temperature": 10**400, "messages": [{"role": "user", "content": "oi"}]},
            motor,
        )

    # OpenAI: Thinking vs Non-thinking (`enable_thinking` e `reasoning_effort="none"`), pelo pedido que chega ao worker
    recebidas: list[dict] = []
    motor = _motor_mi300(EVENTOS_OK, recebidas)
    troca = ControladorTrocaModelo(caminho_estado=tmp_path / "troca.json")
    for extra, esperado in (
        ({"enable_thinking": True}, (1.0, 0.95, 20, 0.0)),
        ({"reasoning_effort": "none"}, (0.7, 0.80, 20, 1.5)),
    ):
        assert _chamar(trad_openai.chat_completions, {"messages": MENSAGENS, **extra}, motor, troca)["status"] == 200
        assert _amostragem(recebidas[-1]) == esperado
    recebidas.clear()
    for extra in (
        *({"presence_penalty": pp_bad} for pp_bad in (True, 2.1, -2.1, float("nan"), float("inf"), 10**400)),
        {"temperature": 10**400},
        {"min_p": 1.0},
    ):
        assert _chamar(trad_openai.chat_completions, {"messages": MENSAGENS, **extra}, motor, troca)["status"] == 400
    assert recebidas == []
    assert motor.state()["state"] == "idle"
    assert motor.state()["real_engine"]["contaminated"] is False

    # Mistral 5 ponta a ponta: HTTP -> MotorMI300 -> payload do worker recebe min_p=0.02 e presence_penalty=0.0
    # nos dois modos, preservando elegibilidade CABECA-PODA2 GPU, e aceita min_p=1.0 sem erro 400.
    rec_m5: list[dict] = []
    for rac_padrao in (True, False):
        motor_m5 = _motor_mi300(EVENTOS_OK, rec_m5, modelo="Mistral5-Flash-422B", alvo="gfx950", raciocinio_padrao=rac_padrao)
        for rota, corpo in (
            (trad_anthropic.handle_messages, {"model": "Mistral5-Flash-422B", "max_tokens": 32, "messages": MENSAGENS}),
            (trad_openai.chat_completions, {"messages": MENSAGENS}),
            (trad_openai.completions, {"prompt": "oi"}),
        ):
            rec_m5.clear()
            assert _chamar(rota, corpo, motor_m5, troca)["status"] == 200
            assert len(rec_m5) == 1
            env_m5 = rec_m5[0]
            assert (
                env_m5["temperatura"],
                env_m5["top_p"],
                env_m5["top_k"],
                env_m5["min_p"],
                env_m5["presence_penalty"],
            ) == (0.7, 0.95, 40, 0.02, 0.0)
    rec_m5.clear()
    assert _chamar(trad_openai.chat_completions, {"messages": MENSAGENS, "min_p": 1.0}, motor_m5, troca)["status"] == 200
    assert rec_m5[-1]["min_p"] == 1.0


def test_coerencia_raciocinio_padrao_motor_e_mi300_worker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Valida A1/A2/A4: coerência entre `raciocinio_padrao` do motor, tradutores HTTP (`/v1/messages`, `/v1/chat/completions`, `/v1/completions`) e o pedido que chega ao worker."""
    for var in (
        "REDLINE_PRESENCE_PENALTY",
        "REDLINE_PRESENCE_PENALTY_THINKING",
        "REDLINE_PRESENCE_PENALTY_NON_THINKING",
        "REDLINE_PRESENCE_PENALTY_MISTRAL",
    ):
        monkeypatch.delenv(var, raising=False)

    recebidas: list[dict] = []
    m_nt = _motor_mi300(EVENTOS_OK, recebidas, raciocinio_padrao=False)
    m_th = _motor_mi300(EVENTOS_OK, recebidas, raciocinio_padrao=True)
    with Registry(str(tmp_path / "metricas.sqlite"), automatic_writes=False) as registro:
        assert MultiplexedQueue(m_nt, registro).capabilities.default_thinking is False
        assert MultiplexedQueue(m_th, registro).capabilities.default_thinking is True

    # As rotas de conversa respeitam o `raciocinio_padrao` do motor quando o pedido não fala de raciocínio; o prompt cru de
    # `/v1/completions` não tem raciocínio.
    troca = ControladorTrocaModelo(caminho_estado=tmp_path / "troca.json")
    for motor, esperado in ((m_nt, (0.7, 0.80, 20, 1.5)), (m_th, (1.0, 0.95, 20, 0.0))):
        for rota, corpo in (
            (trad_anthropic.handle_messages, {"model": "Qwen4-35B-A3B", "max_tokens": 32, "messages": MENSAGENS}),
            (trad_openai.chat_completions, {"messages": MENSAGENS}),
            (trad_openai.completions, {"prompt": "oi"}),
        ):
            recebidas.clear()
            if rota is trad_openai.completions:
                esperado = (0.7, 0.80, 20, 1.5)
            resposta = _chamar(rota, corpo, motor, troca)
            assert resposta["status"] == 200, resposta
            assert [_amostragem(enviada) for enviada in recebidas] == [esperado]

    # A2: MotorMI300._resolver_amostragem_pedido não lê env inválida se o pedido já trouxe os 4 campos,
    #     e converte presence_penalty inválido em InvalidRequest (HTTP 400).
    worker = motor_vazio(MotorMI300)
    worker.modelo = "Qwen4-35B-A3B"
    monkeypatch.setenv("REDLINE_PRESENCE_PENALTY_THINKING", "invalido")
    assert worker._resolver_amostragem_pedido(
        {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}, True
    ) == (1.0, 0.95, 20, 0.0)
    with pytest.raises(InvalidRequest):
        worker._resolver_amostragem_pedido(
            {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": "1"}, True
        )
    with pytest.raises(InvalidRequest):
        worker._resolver_amostragem_pedido({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, True)


def test_fila_registra_parametros_amostragem_em_api_requisicoes(tmp_path: Path) -> None:
    """Confirma que a fila grava `temperature`, `top_p`, `top_k` e `presence_penalty` do pedido na tabela de requisições."""
    motor = _motor_mi300((
        {"tipo": "inicio", "tokens_entrada": 120, "tokens_reaproveitados": 64},
        {"tipo": "texto", "delta": "ok"},
        {"tipo": "fim", "motivo": "fim_turno", "tokens_saida": 5,
         "metricas": {"decode_tok_s": 500.0, "ttft_ms": 20.0, "duracao_ms": 30.0}},
    ))
    reg = Registry(path=str(tmp_path / "metricas_teste.sqlite"), automatic_writes=False)
    try:
        fila = MultiplexedQueue(motor, reg)
        pedido = {
            "id": "msg_teste_amostragem",
            "messages": [{"role": "user", "content": "oi"}],
            "temperature": 0.7,
            "top_p": 0.80,
            "top_k": 20,
            "presence_penalty": 1.5,
        }
        list(fila.generate(pedido))
        linhas = reg.requests()
        assert len(linhas) == 1
        assert linhas[0]["id"] == "msg_teste_amostragem"
        assert linhas[0]["temperature"] == 0.7
        assert linhas[0]["top_p"] == 0.80
        assert linhas[0]["top_k"] == 20
        assert linhas[0]["presence_penalty"] == 1.5
    finally:
        reg.close()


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
    m_q4 = motor_vazio(MotorQwen4MI300)
    m_q4.torch = torch
    m_fl = motor_vazio(MotorStandaloneMI300)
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

    # 4. A7: DFlash2 com estado 100% elegível permanece elegível tanto com pp==0.0 quanto com pp!=0.0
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
    assert m_q4._dflash2_elegivel_trabalhos((tr_q4_pp,), 8) is True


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

    m_fl = motor_vazio(MotorStandaloneMI300)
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
    m_q4 = motor_vazio(MotorQwen4MI300)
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

    from redline.engine.gpu_arch import pasta_core_padrao_gpu

    build_dir = pasta_core_padrao_gpu(Path(__file__).resolve().parents[1])
    so_q4 = build_dir / "qwen4_decode.so"
    so_fn = build_dir / "flash_decode.so"
    if not (so_q4.is_file() and so_fn.is_file()):
        pytest.skip(f".so binaries missing in {build_dir}")

    from redline.engine.flash_next_engine import (
        _aplicar_presence_penalty_logits_flash,
    )
    from redline.engine.qwen4_engine import (
        _aplicar_presence_penalty_logits,
    )

    lib_q4 = carregar_biblioteca("qwen4_decode", build_dir)
    assert lib_q4 is not None
    lib_fn = ctypes.CDLL(str(so_fn))
    configurar_simbolos("flash_decode", lib_fn)
    assert hasattr(lib_q4, "mk_q4_aplicar_presence_penalty_lote_bf16")
    assert hasattr(lib_fn, "mk_fn_aplicar_presence_penalty_lote_bf16")

    dev = torch.device("cuda")
    stream = int(torch.cuda.current_stream().cuda_stream)
    V = 248320  # vocabulário real: abaixo de 4096 o kernel recusa
    v_words = (V + 31) // 32
    n_blks = placa_ativa().LIMITES.blocos_fase1_poda2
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
            aplica `top_k=20` quando omitido nos dois motores e que `MotorMI300.count_tokens` normaliza
            `template_variables` pelo `raciocinio_padrao` efetivo do motor.
    """
    from redline.engine.flash_next_engine import MotorStandaloneMI300, _formatar_prompt_ids_sanitizado
    from redline.engine.qwen4_engine import MotorQwen4MI300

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
        m = motor_vazio(cls_motor)
        m.contexto_max = 32768
        m.formatar_prompt_ids = lambda *_a, **_kw: [1, 2, 3]  # type: ignore[method-assign]
        capturado: dict[str, Any] = {}

        def _exec_stub(_cap: dict[str, Any] = capturado, **kw: Any):
            _cap.update(kw)
            yield {"tipo": "fim", "motivo": "fim_turno"}

        def _enfileirar_stub(trab: Any, _cap: dict[str, Any] = capturado) -> None:
            _cap.update({k: getattr(trab, k) for k in ("max_tokens", "temperatura", "top_p", "top_k")})
            trab.fila_saida.put({"tipo": "fim", "motivo": "fim_turno"})
            trab.fila_saida.put(None)

        # O Qwen4 gera por `_executar_geracao_interna`; o Flash põe o trabalho na fila do escalonador.
        m._executar_geracao_interna = _exec_stub  # type: ignore[method-assign]
        m._enfileirar_trabalho = _enfileirar_stub  # type: ignore[method-assign]
        eventos = list(m.gerar_streaming_requisicao({"mensagens": [{"papel": "user", "conteudo": "oi"}]}))
        assert eventos[-1]["tipo"] == "fim" and eventos[-1]["motivo"] == "fim_turno"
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
    assert motor_th.state()["default_reasoning"] is True
    assert motor_th.count_tokens({"messages": [{"role": "user", "content": "oi"}]}) == 10
    assert espiao_cnt.ultimas_variaveis == {"enable_thinking": True}
