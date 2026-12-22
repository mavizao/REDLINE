"""Testes da preservação cronológica de mensagens `system` tardias (Anthropic, OpenAI, Qwen4 e Flash-Next).

Responsabilidades:
- Provar que mensagens `system` tardias nos tradutores do pacote `llm-http-server` não alteram `system` inicial e mantêm
  o prefixo das mensagens anteriores bit-idêntico entre turnos (evitando recuos do cache de prefixo KV).
- Provar que `SimulatedEngine` e `MotorMI300.check_request` aceitam `role="system"` no contrato `ROLES`.
- Provar em `_formatar_prompt_ids_sanitizado` que:
  (a) templates que suportam `system` no meio da conversa (Qwen4) renderizam `<|im_start|>system` nativamente;
  (b) templates que recusam `system` fora da posição 0 (Flash-Next) aplicam fallback automático para
      `role="user"` com `<system-reminder>` na mesma posição cronológica e memorizam a capacidade no tokenizador
      (zero segunda tentativa nos turnos seguintes);
  (c) erros não relacionados do template continuam falhando alto (fail-loud);
  (d) o prefixo de tokens `[0..K)` antes da mensagem `system` tardia permanece 100% bit-idêntico em ambos os modelos.
- Quando os templates reais de Qwen4 e Qwen3.8-Flash-Next estão presentes em disco na MI300X, validar contra os
  arquivos `chat_template.jinja` oficiais via Jinja2.

@package tests
@llmdoc Suíte CPU pura para preservação cronológica de mensagens `system` tardias e compatibilidade entre
        `Qwen4-35B-A3B` e `Qwen3.8-Flash-Next`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from llm_http_server.contract import ROLES, Capabilities, NoSwitch
from llm_http_server.mock import SimulatedEngine
from llm_http_server.translators import anthropic as trad_anthropic
from llm_http_server.translators import openai as trad_openai
from llm_http_server.translators.media import MediaReader

from redline.server.__main__ import MARCA
from redline.server.backend.mi300_worker import MotorMI300, _serializar_prompt_mi300


class _TemplateErrorSimulada(Exception):
    """Exceção nomeada `TemplateError` para simular erro Jinja2 sem depender do pacote no teste unitário.

    @llmdoc Mantém o mesmo `__name__ == 'TemplateError'` das exceções lançadas pelo Jinja2 / transformers.
    """


_TemplateErrorSimulada.__name__ = "TemplateError"


class _TokenizadorQwen4Falso:
    """Simula o comportamento do `chat_template.jinja` do Qwen4 (suporta `role="system"` em qualquer posição).

    @llmdoc Registra o histórico de chamadas de `apply_chat_template` e codifica por `ord(c)` para comparação exata.
    """

    def __init__(self) -> None:
        """Inicializa o contador de chamadas e a lista de argumentos recebidos.

        @return None
        @llmdoc Construtor do tokenizador falso estilo Qwen4.
        """
        self.chamadas: list[list[dict[str, Any]]] = []

    def apply_chat_template(
        self,
        chat: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **_kwargs: Any,
    ) -> str:
        """Renderiza `chat` em ChatML aceitando `system` em qualquer índice.

        @param chat Lista de mensagens `{role, content}`.
        @param tokenize Ignorado (sempre retorna texto).
        @param add_generation_prompt Se True, anexa abertura `<|im_start|>assistant\n`.
        @return Texto ChatML renderizado.
        @llmdoc Espelha o ramo `role in ('system', 'user')` de `qwen4-35b-a3b-fp8/tokenizer-compat/chat_template.jinja`.
        """
        assert tokenize is False
        self.chamadas.append([dict(item) for item in chat])
        partes = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in chat]
        if add_generation_prompt:
            partes.append("<|im_start|>assistant\n")
        return "".join(partes)

    def encode(self, texto: str, *, add_special_tokens: bool = False) -> list[int]:
        """Codifica cada caractere em inteiro determinístico para asserção bit-exata de prefixo.

        @param texto Texto renderizado.
        @param add_special_tokens Ignorado.
        @return Lista de códigos Unicode.
        @llmdoc Substitui BPE nos testes unitários CPU preservando aditividade por prefixo.
        """
        assert add_special_tokens is False
        return [ord(ch) for ch in texto]


class _TokenizadorFlashNextFalso(_TokenizadorQwen4Falso):
    """Simula o comportamento do `chat_template.jinja` do Qwen3.8-Flash-Next (recusa `system` em índice `> 0`).

    @llmdoc Levanta `TemplateError('System message must be at the beginning.')` quando `role == 'system'` aparece
            fora da posição 0, e `TemplateError('No user query found in messages.')` sem mensagem `user`.
    """

    def apply_chat_template(
        self,
        chat: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> str:
        """Renderiza `chat` exigindo que `system` apareça somente no índice 0 e que exista ao menos um `user`.

        @param chat Lista de mensagens `{role, content}`.
        @param tokenize Deve ser False.
        @param add_generation_prompt Se True, anexa abertura `<|im_start|>assistant\n`.
        @return Texto ChatML renderizado.
        @throws TemplateError Se houver `system` em índice `> 0` ou ausência de mensagem `user`.
        @llmdoc Espelha exatamente as guardas de `qwen3.8-flash-next-fp8/chat_template.jinja:112-121`.
        """
        self.chamadas.append([dict(item) for item in chat])
        if not any(m.get("role") == "user" for m in chat):
            raise _TemplateErrorSimulada("No user query found in messages.")
        for idx, msg in enumerate(chat):
            if msg.get("role") == "system" and idx > 0:
                raise _TemplateErrorSimulada("System message must be at the beginning.")
        partes = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in chat]
        if add_generation_prompt:
            partes.append("<|im_start|>assistant\n")
        return "".join(partes)


def test_papeis_e_motores_aceitam_system_tardio() -> None:
    """Confirma que `ROLES`, `SimulatedEngine` e `MotorMI300.check_request` aceitam `role='system'` tardio.

    @return None
    @llmdoc Garante que a camada de backend/validação e serialização aceita o papel `system` em ordem cronológica.
    """
    assert "system" in ROLES
    mensagens = [
        {"role": "user", "content": "Analise o arquivo."},
        {"role": "assistant", "content": "Certo."},
        {"role": "system", "content": "Nova ferramenta liberada: Foo."},
        {"role": "user", "content": "Continue."},
    ]
    serializado = _serializar_prompt_mi300(mensagens, sistema="Base")
    assert serializado.index("<system>Base\n") < serializado.index("<user>Analise o arquivo.\n")
    assert serializado.index("<assistant>Certo.\n") < serializado.index("<system>Nova ferramenta liberada: Foo.\n")
    assert serializado.index("<system>Nova ferramenta liberada: Foo.\n") < serializado.index("<user>Continue.\n")

    simulado = SimulatedEngine(capabilities=Capabilities(slots=1, max_context=8192))
    pedido = {
        "id": "req_sys_1",
        "system": "Base",
        "messages": mensagens,
        "max_tokens": 16,
        "temperature": 0.0,
    }
    simulado.check_request(pedido)

    motor_mi300 = MotorMI300(
        config_mi300={
            "modelo": "Qwen4-35B-A3B",
            "endpoint": "unix:///tmp/inexistente-redline-teste.sock",
            "contexto_maximo": 131072,
            "vagas": 4,
        },
        transporte=lambda _req: iter(()),
    )
    motor_mi300.check_request(pedido)


def test_anthropic_e_openai_preservam_prefixo_entre_turnos_com_system_tardio() -> None:
    """Prova que um novo `role='system'` no turno 2 não altera `system` nem os turnos anteriores.

    @return None
    @llmdoc Reproduz o padrão real do Claude Code (`tool_reference` + texto tardio) e o equivalente OpenAI.
    """
    tools_anth = [
        {"name": "Read", "description": "Ler.", "input_schema": {"type": "object", "properties": {}}},
        {
            "name": "SubagentHandback",
            "description": "Handback.",
            "input_schema": {"type": "object", "properties": {}},
            "defer_loading": True,
        },
    ]
    msgs_t1 = [
        {"role": "user", "content": [{"type": "text", "text": "Turno 1"}]},
        {"role": "system", "content": [{"type": "text", "text": "# Environment\nPlatform: linux"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Ok 1"}]},
        {"role": "user", "content": [{"type": "text", "text": "Turno 2"}]},
    ]
    msgs_t2 = [
        *msgs_t1,
        {"role": "assistant", "content": [{"type": "text", "text": "Ok 2"}]},
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "The following tools just became available:\nSubagentHandback"},
                {"type": "tool_addition", "tool": {"type": "tool_reference", "name": "SubagentHandback"}},
            ],
        },
        {"role": "user", "content": [{"type": "text", "text": "Turno 3"}]},
    ]
    leitor = MediaReader(SimulatedEngine())
    conv1, sys1, ad1 = trad_anthropic.convert_messages(msgs_t1, leitor)
    conv2, sys2, ad2 = trad_anthropic.convert_messages(msgs_t2, leitor)
    sis1 = trad_anthropic.request_system({"system": "Prompt base"}, sys1)
    sis2 = trad_anthropic.request_system({"system": "Prompt base"}, sys2)
    assert sis1 == sis2 == "Prompt base"
    assert conv2[: len(conv1)] == conv1
    assert conv2[len(conv1) + 1] == {
        "role": "system",
        "content": "The following tools just became available:\nSubagentHandback",
    }
    assert len(ad1) == 0 and len(ad2) == 1
    campos1 = trad_anthropic.convert_tools({"tools": tools_anth}, ad1)
    campos2 = trad_anthropic.convert_tools({"tools": tools_anth}, ad2)
    assert campos1 == campos2

    oai_t1 = [
        {"role": "system", "content": "Prompt base"},
        {"role": "user", "content": "Turno 1"},
        {"role": "assistant", "content": "Ok 1"},
    ]
    oai_t2 = [
        *oai_t1,
        {"role": "developer", "content": "Lembrete tardio"},
        {"role": "user", "content": "Turno 2"},
    ]
    enviadas: list[dict[str, Any]] = []

    def _transporte(requisicao: dict[str, Any]) -> Any:
        enviadas.append(requisicao)
        return iter([{"tipo": "texto", "delta": "ok"}, {"tipo": "fim", "motivo": "fim_turno"}])

    motor = MotorMI300(config_mi300={"modelo": "Qwen4-35B-A3B"}, transporte=_transporte)
    for turno in (oai_t1, oai_t2):
        resposta = trad_openai.chat_completions({"body": {"messages": turno}, "headers": {}, "query": {}, "engine": motor,
                                                 "registry": None, "switch": NoSwitch(), "brand": MARCA})
        assert resposta["status"] == 200, resposta
    m_o1, m_o2 = (enviada["mensagens"] for enviada in enviadas)
    assert [enviada["sistema"] for enviada in enviadas] == ["Prompt base", "Prompt base"]
    assert m_o2[: len(m_o1)] == m_o1
    assert m_o2[len(m_o1)] == {"papel": "system", "conteudo": "Lembrete tardio"}


def test_formatar_prompt_qwen4_nativo_e_flash_next_fallback_com_cache_prefixo() -> None:
    """Valida suporte nativo no Qwen4, fallback `<system-reminder>` no Flash-Next e prefixo bit-idêntico.

    @return None
    @llmdoc Garante que: (1) Qwen4 usa `<|im_start|>system` nativo sem fallback; (2) Flash-Next cai para
            `<system-reminder>` em `role='user'` e memoriza `_redline_suporta_system_tardio=False` (1 chamada nos
            turnos seguintes); (3) erros alheios como `No user query found` não são mascarados; (4) o prefixo de IDs
            antes da nova mensagem `system` tardia é 100% bit-idêntico em ambos os modelos.
    """
    pytest.importorskip("torch.nn.functional")
    from redline.engine.flash_next_engine import _formatar_prompt_ids_sanitizado

    mensagens_t1 = [
        {"papel": "user", "conteudo": "Oi"},
        {"papel": "assistant", "conteudo": "Olá!"},
        {"papel": "user", "conteudo": "Faça X."},
    ]
    mensagens_t2 = [
        *mensagens_t1,
        {"papel": "assistant", "conteudo": "Feito."},
        {"papel": "system", "conteudo": "Lembrete tardio do Claude Code."},
        {"papel": "user", "conteudo": "Faça Y."},
    ]

    # 1. Qwen4: suporte nativo a role="system" tardio (sondado 1x como True) e prefixo bit-idêntico.
    tok_q4 = _TokenizadorQwen4Falso()
    ids_q4_t1 = _formatar_prompt_ids_sanitizado(tok_q4, mensagens_t1, sistema="Sistema fixo")
    ids_q4_t2 = _formatar_prompt_ids_sanitizado(tok_q4, mensagens_t2, sistema="Sistema fixo")
    # Chamadas: t1 (1x), sonda_base + sonda_tardia (2x), t2 nativo (1x) -> total 4.
    assert len(tok_q4.chamadas) == 4
    assert getattr(tok_q4, "_redline_suporta_system_tardio", None) is True
    assert tok_q4.chamadas[3][5] == {"role": "system", "content": "Lembrete tardio do Claude Code."}
    sufixo_gen = tok_q4.encode("<|im_start|>assistant\n", add_special_tokens=False)
    prefixo_t1 = ids_q4_t1[: -len(sufixo_gen)]
    assert ids_q4_t2[: len(prefixo_t1)] == prefixo_t1

    # 1b. Erro alheio no Qwen4 contendo "system"/"only" NÃO aciona fallback nem altera _redline_suporta_system_tardio (A2).
    class _TokenizadorQwen4ComErroAlheio(_TokenizadorQwen4Falso):
        def apply_chat_template(
            self,
            chat: list[dict[str, Any]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            **kwargs: Any,
        ) -> str:
            if any("GATILHO_ERRO" in str(m.get("content", "")) for m in chat):
                raise ValueError("system content must be a string only")
            return super().apply_chat_template(
                chat, tokenize=tokenize, add_generation_prompt=add_generation_prompt, **kwargs
            )

    tok_q4_err = _TokenizadorQwen4ComErroAlheio()
    with pytest.raises(ValueError, match="system content must be a string only"):
        _formatar_prompt_ids_sanitizado(
            tok_q4_err,
            [{"papel": "user", "conteudo": "oi"}, {"papel": "system", "conteudo": "GATILHO_ERRO"}],
            sistema="Sistema fixo",
        )
    assert getattr(tok_q4_err, "_redline_suporta_system_tardio", None) is True

    # 2. Flash-Next: sonda determinística memoriza False na 1ª ocorrência e aplica <system-reminder> sem re-renderizar t2.
    tok_fn = _TokenizadorFlashNextFalso()
    ids_fn_t1 = _formatar_prompt_ids_sanitizado(tok_fn, mensagens_t1, sistema="Sistema fixo")
    ids_fn_t2 = _formatar_prompt_ids_sanitizado(tok_fn, mensagens_t2, sistema="Sistema fixo")
    # Chamadas: t1 (1x), sonda_base + sonda_tardia (2x), t2 fallback direto (1x) -> total 4.
    assert len(tok_fn.chamadas) == 4
    assert getattr(tok_fn, "_redline_suporta_system_tardio", None) is False
    assert tok_fn.chamadas[3][5] == {
        "role": "user",
        "content": "<system-reminder>\nLembrete tardio do Claude Code.\n</system-reminder>",
    }
    prefixo_fn_t1 = ids_fn_t1[: -len(sufixo_gen)]
    assert ids_fn_t2[: len(prefixo_fn_t1)] == prefixo_fn_t1

    # Turno 3 com novo system tardio: vai direto ao fallback em 1 única chamada (sem nova sonda).
    mensagens_t3 = [
        *mensagens_t2,
        {"papel": "assistant", "conteudo": "Y pronto."},
        {"papel": "system", "conteudo": "Segundo lembrete tardio."},
        {"papel": "user", "conteudo": "Faça Z."},
    ]
    ids_fn_t3 = _formatar_prompt_ids_sanitizado(tok_fn, mensagens_t3, sistema="Sistema fixo")
    assert len(tok_fn.chamadas) == 5
    prefixo_fn_t2 = ids_fn_t2[: -len(sufixo_gen)]
    assert ids_fn_t3[: len(prefixo_fn_t2)] == prefixo_fn_t2

    # 3. Sem mensagem `user` real, falha alto TANTO em tokenizador novo quanto já memorizado (A1).
    for tok_sem_user in (_TokenizadorFlashNextFalso(), tok_fn):
        with pytest.raises(ValueError, match="No user query found in messages"):
            _formatar_prompt_ids_sanitizado(
                tok_sem_user,
                [{"papel": "assistant", "conteudo": "oi"}, {"papel": "system", "conteudo": "tardio"}],
                sistema="Sistema fixo",
            )


def test_templates_jinja_reais_qwen4_e_flash_next_se_disponiveis() -> None:
    """Quando os checkpoints reais existem na MI300X, valida os `AutoTokenizer` oficiais de Qwen4 e Flash-Next.

    @return None
    @llmdoc Prova ponta a ponta contra os tokenizadores e `chat_template.jinja` oficiais em disco sem usar a GPU:
            confirma `<|im_start|>system` nativo no Qwen4, fallback `<system-reminder>` no Flash-Next com cache de
            capacidade e prefixo de IDs BPE 100% bit-idêntico entre turnos.
    """
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("torch.nn.functional")
    from redline.engine.flash_next_engine import _formatar_prompt_ids_sanitizado

    raiz_modelos = Path(os.environ.get("REDLINE_MODELS_DIR", "/srv/redline/models"))
    pasta_q4 = raiz_modelos / "qwen4-35b-a3b-fp8" / "tokenizer-compat"
    pasta_fn = raiz_modelos / "qwen3.8-flash-next-fp8"
    if not ((pasta_q4 / "chat_template.jinja").is_file() and (pasta_fn / "chat_template.jinja").is_file()):
        pytest.skip("Qwen4/Flash-Next checkpoints missing on this host (validated on the MI300X).")

    tok_q4 = transformers.AutoTokenizer.from_pretrained(str(pasta_q4), local_files_only=True)
    tok_fn = transformers.AutoTokenizer.from_pretrained(str(pasta_fn), local_files_only=True)

    msgs_t1 = [
        {"papel": "user", "conteudo": "Turno 1: analise o arquivo principal."},
        {"papel": "assistant", "conteudo": "Resposta 1 concluída."},
        {"papel": "user", "conteudo": "Turno 2: prossiga."},
    ]
    msgs_t2 = [
        *msgs_t1,
        {"papel": "assistant", "conteudo": "Resposta 2 concluída."},
        {"papel": "system", "conteudo": "The following tools just became available:\nSubagentHandback"},
        {"papel": "user", "conteudo": "Turno 3: finalize."},
    ]

    ids_q4_t1 = _formatar_prompt_ids_sanitizado(
        tok_q4, msgs_t1, sistema="Sistema base fixo.", variaveis_template={"enable_thinking": True}
    )
    ids_q4_t2 = _formatar_prompt_ids_sanitizado(
        tok_q4, msgs_t2, sistema="Sistema base fixo.", variaveis_template={"enable_thinking": True}
    )
    assert getattr(tok_q4, "_redline_suporta_system_tardio", None) is True
    dec_q4_t2 = tok_q4.decode(ids_q4_t2, skip_special_tokens=False)
    assert "<|im_start|>system\nThe following tools just became available:\nSubagentHandback<|im_end|>\n" in dec_q4_t2
    # Prefixo até antes do sufixo `<|im_start|>assistant\n<think>` do Turno 1 permanece 100% bit-idêntico.
    sufixo_q4 = tok_q4.encode("<|im_start|>assistant\n<think>", add_special_tokens=False)
    assert ids_q4_t1[-len(sufixo_q4) :] == sufixo_q4
    assert ids_q4_t2[: len(ids_q4_t1) - len(sufixo_q4)] == ids_q4_t1[: -len(sufixo_q4)]

    ids_fn_t1 = _formatar_prompt_ids_sanitizado(
        tok_fn, msgs_t1, sistema="Sistema base fixo.", variaveis_template={"enable_thinking": True}
    )
    ids_fn_t2 = _formatar_prompt_ids_sanitizado(
        tok_fn, msgs_t2, sistema="Sistema base fixo.", variaveis_template={"enable_thinking": True}
    )
    assert getattr(tok_fn, "_redline_suporta_system_tardio", None) is False
    dec_fn_t2 = tok_fn.decode(ids_fn_t2, skip_special_tokens=False)
    assert (
        "<|im_start|>user\n<system-reminder>\nThe following tools just became available:\n"
        "SubagentHandback\n</system-reminder><|im_end|>\n"
    ) in dec_fn_t2
    sufixo_fn = tok_fn.encode("<|im_start|>assistant\n<think>\n", add_special_tokens=False)
    assert ids_fn_t1[-len(sufixo_fn) :] == sufixo_fn
    assert ids_fn_t2[: len(ids_fn_t1) - len(sufixo_fn)] == ids_fn_t1[: -len(sufixo_fn)]
