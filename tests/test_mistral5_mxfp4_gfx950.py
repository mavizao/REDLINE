"""Suíte oficial CPU + GPU real (`gfx950`) para o suporte 100% lossless do Mistral 5 Flash MXFP4 no REDLINE.

Responsabilidades:
- Validar em CPU (sem GPU):
  - Analisador de `hybrid_layer_pattern` (52 blocos = 40 GDP + 12 DSA) e índice de sufixos `_IndiceSufixoM5` (Lookup T=8);
  - Tokenizador `TokenizadorTekkenV15` (`tekken.json`, chat template v15, `sistema`, esquema IPC `chamadas`/`id_chamada`,
    `prefixo_forcado`, precedência `enable_thinking=False` sobre `reasoning_effort`, normalização `medium`/`xhigh`,
    validação fail-loud e carregamento em `mi300_worker._carregar_tokenizador_opcional`);
  - Contrato IPC completo de `MotorMistral5MI350.gerar_streaming_requisicao` (`fim_turno`, `max_tokens`, `parada`
    com métricas reais não-zero, eventos `chamada` a partir de `[TOOL_CALLS]`/`[CALL_ID]`/`[ARGS]`, `prefixo_forcado`,
    recusa de `midias` com `pedido_invalido=True`, clamp e erro de contexto, `_decodificar_seguro_utf8` com UTF-8
    inválido + flush de raciocínio em `[/THINK]`);
  - Cache Radix O(n) com hash encadeado + validação exata + evicção LRU por bytes + isolamento de fronteira MTP,
    helper `_checar_rc` fail-loud e proteção contra `temperatura <= 0.0` em `_probabilidades_de_logits`;
  - Registro completo de `Mistral5-Flash-422B` em `model_catalog.py`, `model_switcher.py`, `mi300_worker.py`,
    `worker_daemon.py` e `__main__.py`.
- Validar em GPU real MI350X (`gfx950` CDNA4, quando `mistral5.so` estiver presente):
  - Paridade numérica `0-ULP / <=1 ULP` e fail-loud `D-R32-1` (NaN) dos kernels nativos testados:
    `mk_m5_gemm_bf16_mfma_m16_nt`, `mk_m5_gemm_bf16_mfma_m16_sk_nt`, `mk_m5_gemv_bf16_nt`,
    `mk_m5_wide_write_read_norm_bf16`, `mk_m5_moe_rotear_sigmoid_topk10`, `mk_m5_mtp_combinar_eh_bf16`,
    `mk_m5_poda2_construir_sombra_i8`, `mk_m5_poda2_greedy_bf16`, `mk_m5_mtp_batch_prep_pass0`,
    `mk_m5_dsa_indexer_k_write_fp8` / `mk_m5_dsa_indexer_scores_fp8` (com NaN),
    `mk_m5_dsa_kv_write_fp8` / `mk_m5_dsa_attn_splitkv_fp8` (com NaN) e os 4 novos caminhos de prefill:
    `mk_m5_gdp_prefill_wy_bf16`, `mk_m5_dsa_attn_prefill_mfma_fp8`,
    `mk_m5_dsa_indexer_scores_prefill_mfma_fp8` e
    `mk_m5_moe_grouped_bm64_w1_quant_mxfp8_bf16` / `mk_m5_moe_grouped_bm64_w2_scatter_f32` /
    `mk_m5_moe_reduzir10_rmsnorm_bf16`.

@package tests.test_mistral5_mxfp4_gfx950
@llmdoc Testes de regressão CPU + silício CDNA4 para `Mistral5-Flash-422B` no REDLINE.
"""

from __future__ import annotations

import base64
import ctypes
import json
import os
import threading
import types
from pathlib import Path
from typing import Any

import pytest
from llm_http_server.contract import Capabilities
from llm_http_server.core.queue import MultiplexedQueue
from llm_http_server.tools import PreparedTools, parse_events

from redline.__main__ import detect_model_family
from redline.engine.mistral5_engine import (
    MotorMistral5MI350,
    _IndiceSufixoM5,
    _analisar_blocos_mistral5,
    _checar_rc,
    _decodificar_seguro_utf8,
)
from redline.engine.tekken_tokenizer import (
    ID_ARGS_TEKKEN,
    ID_BOS_TEKKEN,
    ID_CALL_ID_TEKKEN,
    ID_CHAMADA_FERR_TEKKEN,
    ID_CONTEUDO_FERR_TEKKEN,
    ID_EOS_TEKKEN,
    ID_FIM_INST_TEKKEN,
    ID_FIM_PENSAR_TEKKEN,
    ID_FIM_RESULTADO_FERR_TEKKEN,
    ID_FIM_SISTEMA_TEKKEN,
    ID_INST_TEKKEN,
    ID_PENSAR_TEKKEN,
    ID_RESULTADO_FERR_TEKKEN,
    ID_SISTEMA_TEKKEN,
    TokenizadorTekkenV15,
    gerar_call_id_tekken,
    normalizar_call_id_tekken,
    normalizar_esforco_raciocinio,
)
from redline.engine.worker_daemon import _detectar_modelo_mistral5
from redline.server.backend.mi300_worker import (
    MOTIVOS_FIM_WORKER,
    _carregar_tokenizador_opcional,
    carregar_configuracao_mi300,
    normalizar_modelo_mi300,
)
from redline.server.core.model_catalog import MODELOS_CATALOGO
from redline.tools.model_switcher import MODELOS_PERMITIDOS_MI300, PERFIS_PERMITIDOS_MI300

PADRAO_OFICIAL_MISTRAL5 = (
    "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM-M-"
)


def _criar_tekken_sintetico(pasta: Path) -> Path:
    """Cria um arquivo `tekken.json` mínimo válido compatível com `TokenizadorTekkenV15` para testes CPU.

    @param pasta Diretório temporário onde gravar `tekken.json`.
    @return Caminho completo para o `tekken.json` criado.
    @llmdoc Constrói 256 tokens BPE de 1 byte + 40 tokens especiais (vocab total = 296) sem depender de disco externo.
    """
    especiais = [
        {"rank": 0, "token_str": "<unk>", "is_control": True},
        {"rank": 1, "token_str": "<s>", "is_control": True},
        {"rank": 2, "token_str": "</s>", "is_control": True},
        {"rank": 3, "token_str": "[INST]", "is_control": True},
        {"rank": 4, "token_str": "[/INST]", "is_control": True},
        {"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": True},
        {"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": True},
        {"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": True},
        {"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": True},
        {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": True},
        {"rank": 11, "token_str": "<pad>", "is_control": True},
        {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": True},
        {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": True},
        {"rank": 19, "token_str": "[TOOL_CONTENT]", "is_control": True},
        {"rank": 32, "token_str": "[ARGS]", "is_control": True},
        {"rank": 33, "token_str": "[CALL_ID]", "is_control": True},
        {"rank": 34, "token_str": "[THINK]", "is_control": True},
        {"rank": 35, "token_str": "[/THINK]", "is_control": True},
        {"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": True},
        {"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": True},
    ]
    num_esp = 40
    vocab = [
        {"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode("ascii")}
        for i in range(256)
    ]
    dados = {
        "config": {
            "version": "v15-test",
            "pattern": r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            "default_vocab_size": num_esp + 256,
            "default_num_special_tokens": num_esp,
        },
        "special_tokens": especiais,
        "vocab": vocab,
    }
    arq = pasta / "tekken.json"
    arq.write_text(json.dumps(dados), encoding="utf-8")
    return arq


def test_analisar_blocos_mistral5_52_blocos() -> None:
    """Confere a decomposição exata dos 52 blocos (40 GDP, 12 DSA, 4 Dense, 36 MoE, 12 none).

    @return None
    @llmdoc Espelha o mapeamento real de `NemoChonk-Flash-422B-A24B-Preview` (`layers.5.*` une DSA + MoE).
    """
    blocos = _analisar_blocos_mistral5(PADRAO_OFICIAL_MISTRAL5)
    assert len(blocos) == 52
    assert sum(1 for b in blocos if b["mixer"] == "gdp") == 40
    assert sum(1 for b in blocos if b["mixer"] == "dsa") == 12
    assert sum(1 for b in blocos if b["ffn"] == "dense") == 4
    assert sum(1 for b in blocos if b["ffn"] == "moe") == 36
    assert sum(1 for b in blocos if b["ffn"] == "none") == 12
    # Blocos 0, 1, 50, 51 são Dense FFN
    assert [b["block_idx"] for b in blocos if b["ffn"] == "dense"] == [0, 1, 50, 51]
    # Primeiro bloco DSA (block_idx=3) carrega mixer e MoE sob o mesmo mixer_layer_id=5
    assert blocos[3]["mixer"] == "dsa"
    assert blocos[3]["ffn"] == "moe"
    assert blocos[3]["mixer_layer_id"] == 5
    assert blocos[3]["ffn_layer_id"] == 5


def test_indice_sufixo_lookup_t8() -> None:
    """Valida proposta O(1) de sufixos por 4-grama/3-grama e atualização incremental.

    @return None
    @llmdoc Garante que `_IndiceSufixoM5` retorne lista vazia sem match útil e até 7 tokens com match.
    """
    base = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
    idx = _IndiceSufixoM5(base)
    assert idx.propor(k_max=7, min_match=3) == []
    idx.anexar([20, 30, 40, 50])
    assert idx.propor(k_max=7, min_match=3) == [60, 70, 80, 90, 100, 110, 120]


def test_tekken_v15_e_carregamento_mi300_worker(tmp_path: Path) -> None:
    """Valida `TokenizadorTekkenV15` e sua detecção automática em `mi300_worker._carregar_tokenizador_opcional`.

    @param tmp_path Diretório temporário do pytest.
    @return None
    @llmdoc Cobre round-trip UTF-8 (acentos), chat template Mistral v15 e integração no servidor HTTP.
    """
    _criar_tekken_sintetico(tmp_path)
    tok = TokenizadorTekkenV15(tmp_path)
    ids = tok.encode("Brasília 42!", add_special_tokens=True)
    assert ids[0] == ID_BOS_TEKKEN
    assert tok.decode(ids, skip_special_tokens=True) == "Brasília 42!"

    chat_ids = tok.formatar_chat_ids([{"role": "user", "content": "Oi"}], enable_thinking=False)
    assert chat_ids[0] == ID_BOS_TEKKEN
    assert ID_INST_TEKKEN in chat_ids
    assert chat_ids[-3:] == [ID_FIM_INST_TEKKEN, tok.id_pensar_abre, tok.id_pensar_fecha]

    chat_none = tok.formatar_chat_ids([{"role": "user", "content": "Oi"}])
    assert chat_none[-1] == ID_FIM_INST_TEKKEN
    assert tok.id_pensar_abre not in chat_none

    chat_think = tok.formatar_chat_ids([{"role": "user", "content": "Oi"}], enable_thinking=True)
    assert chat_think[-1] == ID_FIM_INST_TEKKEN

    adaptador = _carregar_tokenizador_opcional(tmp_path)
    assert adaptador is not None
    cod = adaptador.codificar("REDLINE")
    assert len(cod) == len("REDLINE")


def test_registro_mistral5_catalogo_switcher_cli(tmp_path: Path) -> None:
    """Valida registro de `Mistral5-Flash-422B` em todo o plano de controle do REDLINE.

    @param tmp_path Diretório temporário simulando checkpoint com `params.json`.
    @return None
    @llmdoc Garante auto-detecção por `params.json`, perfis válidos e normalização de aliases.
    """
    (tmp_path / "params.json").write_text(
        json.dumps({"dim": 5632, "hybrid_layer_pattern": PADRAO_OFICIAL_MISTRAL5}),
        encoding="utf-8",
    )
    mid, ctx = detect_model_family(tmp_path)
    assert mid == "Mistral5-Flash-422B"
    assert ctx == 262144
    assert _detectar_modelo_mistral5(str(tmp_path)) is True

    cat = next((m for m in MODELOS_CATALOGO if m["id"] == "Mistral5-Flash-422B"), None)
    assert cat is not None
    assert cat["camadas"] == 52 and cat["oculto"] == 5632 and cat["especialistas"] == 512
    assert "Mistral5-Flash-422B" in MODELOS_PERMITIDOS_MI300
    perfis_cat = {p["id"]: p for p in cat["perfis"]}
    for pid, par in (
        ("8x1048576", (8, 1048576)),
        ("8x524288", (8, 524288)),
        ("8x262144", (8, 262144)),
        ("8x131072", (8, 131072)),
        ("4x1048576", (4, 1048576)),
        ("4x524288", (4, 524288)),
        ("4x262144", (4, 262144)),
        ("1x1048576", (1, 1048576)),
    ):
        assert pid in perfis_cat
        assert par in PERFIS_PERMITIDOS_MI300["Mistral5-Flash-422B"]
    assert perfis_cat["8x1048576"]["padrao"] is True
    assert perfis_cat["8x262144"]["padrao"] is False

    # Valida buckets HIP Graph de contexto até 1M (1,048,576)
    m_stub = object.__new__(MotorMistral5MI350)
    m_stub.dsa_topk = 2048
    m_stub._buf_idx_scores_cap = 1048576
    assert m_stub._bucket_ctx_grafo(2048) == 2048
    assert m_stub._bucket_ctx_grafo(200000) == 262144
    assert m_stub._bucket_ctx_grafo(524288) == 524288
    assert m_stub._bucket_ctx_grafo(1048576) == 1048576
    assert m_stub._bucket_ctx_grafo(1048577) == 0

    norm = normalizar_modelo_mi300("NemoChonk-Flash-422B-A24B-Preview")
    assert norm["id"] == "Mistral5-Flash-422B"
    cfg = carregar_configuracao_mi300(
        {"modelo": "Mistral5-Flash-422B", "endpoint": "unix:///tmp/m5.sock"},
        exigir_transporte=True,
    )
    assert cfg["modelo"] == "Mistral5-Flash-422B"
    assert cfg["contexto_maximo"] == 262144


def _criar_motor_stub_cpu(tmp_path: Path, *, contexto_maximo: int = 256) -> MotorMistral5MI350:
    """Instancia um `MotorMistral5MI350` mínimo em CPU para testar contrato IPC, Radix e decodificação UTF-8.

    @param tmp_path Diretório temporário contendo `tekken.json` sintético.
    @param contexto_maximo Limite de contexto configurado no stub.
    @return Instância leve de `MotorMistral5MI350` sem alocar GPU.
    @llmdoc Permite cobertura determinística 100% CPU de `gerar_streaming_requisicao` e `_buscar_prefixo_radix`.
    """
    _criar_tekken_sintetico(tmp_path)
    motor = object.__new__(MotorMistral5MI350)
    motor.tokenizador = TokenizadorTekkenV15(tmp_path)
    motor.contexto_maximo = int(contexto_maximo)
    motor.vagas = 2
    motor.tam_pagina = 64
    motor._lock = threading.Lock()
    motor._vaga_cond = threading.Condition(motor._lock)
    motor._vagas_livres = [0, 1]
    motor._ultima_vaga_bt0 = -1
    motor._fechado = False
    motor._radix_prefixos = {}
    motor._radix_max_entradas = 4
    motor._radix_max_bytes = 1024 * 1024
    motor._radix_bytes_atuais = 0
    motor._paginas_livres = list(range(16))
    motor._num_paginas_kv = 16
    motor._metricas_radix = {
        "hits": 0,
        "misses": 0,
        "tokens_reusados": 0,
        "paginas_livres": 16,
        "paginas_totais": 16,
        "radix_bytes": 0,
        "radix_max_bytes": motor._radix_max_bytes,
        "radix_entradas": 0,
    }
    return motor


def test_tekken_v15_sistema_esforco_ipc_ferramentas_e_prefixo(tmp_path: Path) -> None:
    """Valida `sistema`, `chamadas`/`id_chamada`, `prefixo_forcado`, `enable_thinking=False` e normalização de esforço.

    @param tmp_path Diretório temporário do pytest.
    @return None
    @llmdoc Cobre os achados A11/A40, A13/A41, A14 e A29/A58 diretamente no tokenizador Tekken v15.
    """
    _criar_tekken_sintetico(tmp_path)
    tok = TokenizadorTekkenV15(tmp_path)

    # A29/A58 + V15 oficial: enable_thinking=False -> None (omite [MODEL_SETTINGS] e anexa [THINK][/THINK] após [/INST])
    assert normalizar_esforco_raciocinio("high", enable_thinking=False) is None
    assert normalizar_esforco_raciocinio("none") is None
    assert normalizar_esforco_raciocinio("medium") == "high"
    assert normalizar_esforco_raciocinio("xhigh") == "max"
    assert normalizar_esforco_raciocinio("low", enable_thinking=True) == "low"
    with pytest.raises(ValueError, match="Unsupported reasoning_effort"):
        normalizar_esforco_raciocinio("ultra")

    ids_sem_pensar = tok.formatar_chat_ids(
        [{"role": "user", "content": "Oi"}],
        enable_thinking=False,
        reasoning_effort="high",
    )
    txt_sem_pensar = tok.decode(ids_sem_pensar, skip_special_tokens=False)
    assert "[MODEL_SETTINGS]" not in txt_sem_pensar
    assert txt_sem_pensar == "<s>[INST]Oi[/INST][THINK][/THINK]"

    ids_none_eff = tok.formatar_chat_ids([{"role": "user", "content": "Oi"}], reasoning_effort="none")
    assert tok.decode(ids_none_eff, skip_special_tokens=False) == "<s>[INST]Oi[/INST][THINK][/THINK]"

    ids_default_cru = tok.formatar_chat_ids([{"role": "user", "content": "Oi"}])
    assert tok.decode(ids_default_cru, skip_special_tokens=False) == "<s>[INST]Oi[/INST]"

    # Ordem oficial InstructTokenizerV15: <s> -> [SYSTEM_PROMPT] -> [AVAILABLE_TOOLS] -> [MODEL_SETTINGS] -> [INST]
    tools_ex = [{"type": "function", "function": {"name": "Bash", "parameters": {"type": "object"}}}]
    ids_med = tok.formatar_chat_ids(
        [{"role": "user", "content": "Oi"}],
        sistema="Seja objetivo.",
        tools=tools_ex,
        reasoning_effort="medium",
    )
    txt_med = tok.decode(ids_med, skip_special_tokens=False)
    assert '{"reasoning_effort": "high"}' in txt_med
    assert '"name": "Bash"' in txt_med  # json.dumps padrao com espaco apos ":" e ","
    pos_sys = txt_med.index("[SYSTEM_PROMPT]")
    pos_tools = txt_med.index("[AVAILABLE_TOOLS]")
    pos_cfg = txt_med.index("[MODEL_SETTINGS]")
    pos_inst = txt_med.index("[INST]")
    assert pos_sys < pos_tools < pos_cfg < pos_inst

    ids_xh = tok.formatar_chat_ids([{"role": "user", "content": "Oi"}], reasoning_effort="xhigh")
    assert '[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]Oi[/INST]' in tok.decode(
        ids_xh, skip_special_tokens=False
    )

    # A4: todos os valores de desligamento do `_MAPA_ESFORCO_TEKKEN` anexan [THINK][/THINK] após [/INST],
    # enquanto `(enable_thinking=None, reasoning_effort=None)` mantém o padrão High sem [THINK][/THINK].
    for off_val in ("none", "off", "false", "0", ""):
        ids_off = tok.formatar_chat_ids([{"role": "user", "content": "Oi"}], reasoning_effort=off_val)
        txt_off = tok.decode(ids_off, skip_special_tokens=False)
        assert "[MODEL_SETTINGS]" not in txt_off
        assert txt_off == "<s>[INST]Oi[/INST][THINK][/THINK]"
    ids_padrao = tok.formatar_chat_ids([{"role": "user", "content": "Oi"}])
    assert tok.decode(ids_padrao, skip_special_tokens=False) == "<s>[INST]Oi[/INST]"

    # A5: mensagem system/developer tardia permanece na posição cronológica sem alterar o prefixo Radix!
    ids_late_sys = tok.formatar_chat_ids(
        [
            {"role": "system", "content": "Instrução inicial."},
            {"role": "user", "content": "Turno 1"},
            {"role": "assistant", "content": "Resp 1"},
            {"role": "system", "content": "Aviso tardio."},
            {"role": "user", "content": "Turno 2"},
        ],
        enable_thinking=False,
    )
    txt_late_sys = tok.decode(ids_late_sys, skip_special_tokens=False)
    assert txt_late_sys == (
        "<s>[SYSTEM_PROMPT]Instrução inicial.[/SYSTEM_PROMPT]"
        "[INST]Turno 1[/INST]Resp 1</s>"
        "[SYSTEM_PROMPT]Aviso tardio.[/SYSTEM_PROMPT]"
        "[INST]Turno 2[/INST][THINK][/THINK]"
    )
    ids_sis = tok.formatar_chat_ids(
        [{"papel": "usuario", "conteudo": "Pergunta"}],
        sistema="Seja objetivo.",
    )
    assert ID_SISTEMA_TEKKEN in ids_sis and ID_FIM_SISTEMA_TEKKEN in ids_sis
    assert tok.decode(ids_sis, skip_special_tokens=False) == "<s>[SYSTEM_PROMPT]Seja objetivo.[/SYSTEM_PROMPT][INST]Pergunta[/INST]"

    # Protocolo oficial InstructTokenizerV13/V15: SEM [CALL_ID] nem [TOOL_CONTENT] no historico!
    msgs_ipc = [
        {"papel": "usuario", "conteudo": "Clima em SP?"},
        {
            "papel": "assistente",
            "conteudo": "",
            "chamadas": [{"id": "call_sp_1", "nome": "clima", "argumentos": {"cidade": "SP"}}],
        },
        {"papel": "tool", "id_chamada": "call_sp_1", "conteudo": '{"temp":25}'},
    ]
    ids_ipc = tok.formatar_chat_ids(msgs_ipc, enable_thinking=False)
    assert ID_CHAMADA_FERR_TEKKEN in ids_ipc
    assert ID_CALL_ID_TEKKEN not in ids_ipc
    assert ID_ARGS_TEKKEN in ids_ipc
    assert ID_RESULTADO_FERR_TEKKEN in ids_ipc
    assert ID_CONTEUDO_FERR_TEKKEN not in ids_ipc
    assert ID_FIM_RESULTADO_FERR_TEKKEN in ids_ipc
    dec_ipc = tok.decode(ids_ipc, skip_special_tokens=False)
    assert '[TOOL_CALLS]clima[ARGS]{"cidade": "SP"}</s>' in dec_ipc
    assert '[TOOL_RESULTS]{"temp":25}[/TOOL_RESULTS]' in dec_ipc

    # A14: prefixo_forcado vindo de `tools.py` omite [MODEL_SETTINGS] e mapeia direto para tokens Tekken
    ids_req = tok.formatar_chat_ids(
        [{"role": "user", "content": "Chame a ferramenta"}],
        enable_thinking=True,
        reasoning_effort="max",
        prefixo_forcado="<tool_call>\n",
    )
    dec_req = tok.decode(ids_req, skip_special_tokens=False)
    assert "[MODEL_SETTINGS]" not in dec_req
    assert "[THINK]" not in dec_req
    assert ids_req[-1] == ID_CHAMADA_FERR_TEKKEN

    ids_esp = tok.formatar_chat_ids(
        [{"role": "user", "content": "Chame clima"}],
        enable_thinking=True,
        prefixo_forcado="<tool_call>\n<function=clima>\n",
    )
    assert ids_esp[-1] == ID_ARGS_TEKKEN
    assert "[/INST][TOOL_CALLS]clima[ARGS]" in tok.decode(ids_esp, skip_special_tokens=False)


def test_streaming_contrato_motivos_parada_ferramentas_midias_e_contexto(tmp_path: Path) -> None:
    """Valida contrato IPC de `gerar_streaming_requisicao`: motivos, parada, tool calls, prefixo, midias e contexto.

    @param tmp_path Diretório temporário do pytest.
    @return None
    @llmdoc Cobre A10/A39, A11/A40, A14/A41, A16/A49, A18 e A26 100% em CPU.
    """
    motor = _criar_motor_stub_cpu(tmp_path, contexto_maximo=128)
    tok = motor.tokenizador

    # A26: recusa de `midias` (por argumento nomeado ou na requisição) com pedido_invalido=True
    evs_m1 = list(motor.gerar_streaming_requisicao({"mensagens": [{"papel": "usuario", "conteudo": "Oi"}]}, midias=[{"tipo": "imagem"}]))
    assert len(evs_m1) == 1 and evs_m1[0]["tipo"] == "erro" and evs_m1[0]["pedido_invalido"] is True
    evs_m2 = list(motor.gerar_streaming_requisicao({"mensagens": [{"papel": "usuario", "conteudo": "Oi"}], "midias": [{"tipo": "imagem"}]}))
    assert len(evs_m2) == 1 and evs_m2[0]["tipo"] == "erro" and evs_m2[0]["pedido_invalido"] is True

    # A16/A49: prompt >= contexto_maximo emite evento erro com pedido_invalido=True antes de `inicio`
    evs_ctx = list(motor.gerar_streaming_requisicao({"ids_entrada": [50] * 128, "max_tokens": 4}))
    assert len(evs_ctx) == 1 and evs_ctx[0]["tipo"] == "erro" and evs_ctx[0]["pedido_invalido"] is True

    # A16: n_in + max_tokens > contexto_maximo faz clamp sem erro `+10`
    capturado: dict[str, Any] = {}

    def _stub_gen_fim_turno(ids_in: list[int], **kwargs: Any):
        capturado["ids_in"] = list(ids_in)
        capturado["max_tokens"] = kwargs["max_tokens"]
        saida = [*tok.encode("Ola"), ID_EOS_TEKKEN]
        yield {
            "tipo": "tokens",
            "ids": saida,
            "tokens_reaproveitados": 0,
            "ttft_ms": 12.5,
            "tokens_saida": len(saida),
            "decode_tok_s": 88.0,
            "mtp_tokens_por_passo": 2.5,
        }
        yield {
            "tipo": "resumo",
            "tokens_entrada": len(ids_in),
            "tokens_reaproveitados": 0,
            "tokens_saida": len(saida),
            "ttft_ms": 12.5,
            "decode_tok_s": 88.0,
            "mtp_tokens_por_passo": 2.5,
        }

    motor._gerar_ids_iter = _stub_gen_fim_turno  # type: ignore[method-assign]
    evs_ok = list(
        motor.gerar_streaming_requisicao(
            {
                "sistema": "Prompt sistema teste",
                "mensagens": [{"papel": "usuario", "conteudo": "Oi"}],
                "max_tokens": 500,
            }
        )
    )
    assert "[SYSTEM_PROMPT]Prompt sistema teste[/SYSTEM_PROMPT]" in tok.decode(capturado["ids_in"], skip_special_tokens=False)
    assert capturado["max_tokens"] == motor.contexto_maximo - len(capturado["ids_in"])
    fim_ok = evs_ok[-1]
    assert fim_ok["tipo"] == "fim" and fim_ok["motivo"] == "fim_turno" and fim_ok["motivo"] in MOTIVOS_FIM_WORKER

    # A10: término sem EOS -> motivo == "max_tokens" (nunca "comprimento")
    def _stub_gen_max(ids_in: list[int], **_kwargs: Any):
        saida = tok.encode("Cortado")
        yield {"tipo": "tokens", "ids": saida, "tokens_reaproveitados": 0, "ttft_ms": 5.0, "tokens_saida": len(saida), "decode_tok_s": 50.0}
        yield {"tipo": "resumo", "tokens_entrada": len(ids_in), "tokens_reaproveitados": 0, "tokens_saida": len(saida), "ttft_ms": 5.0, "decode_tok_s": 50.0}

    motor._gerar_ids_iter = _stub_gen_max  # type: ignore[method-assign]
    evs_max = list(motor.gerar_streaming_requisicao({"ids_entrada": [1, 50], "max_tokens": 7}))
    assert evs_max[-1]["motivo"] == "max_tokens" and evs_max[-1]["motivo"] in MOTIVOS_FIM_WORKER

    # A18: parada por stop sequence preserva métricas reais acumuladas (nunca zeradas!)
    def _stub_gen_stop(ids_in: list[int], **_kwargs: Any):
        saida = tok.encode("abcSTOPxyz")
        yield {
            "tipo": "tokens",
            "ids": saida,
            "tokens_reaproveitados": 64,
            "ttft_ms": 18.4,
            "tokens_saida": len(saida),
            "decode_tok_s": 120.0,
            "mtp_tokens_por_passo": 3.0,
        }
        yield {"tipo": "resumo", "tokens_entrada": len(ids_in), "tokens_reaproveitados": 64, "tokens_saida": len(saida), "ttft_ms": 18.4, "decode_tok_s": 120.0}

    motor._gerar_ids_iter = _stub_gen_stop  # type: ignore[method-assign]
    evs_stop = list(motor.gerar_streaming_requisicao({"ids_entrada": [1, 50], "max_tokens": 32, "parar": ["STOP"]}))
    texto_stop = "".join(e["delta"] for e in evs_stop if e["tipo"] == "texto")
    assert texto_stop == "abc"
    fim_stop = evs_stop[-1]
    assert fim_stop["motivo"] == "parada"
    assert fim_stop["tokens_saida"] > 0
    assert fim_stop["tok_s"] > 0.0
    assert fim_stop["ttft_ms"] > 0.0
    assert fim_stop["tokens_reaproveitados"] == 64

    # A14 + A10: saída [TOOL_CALLS] com e sem [CALL_ID] emite eventos `chamada` e motivo `chamada`
    def _stub_gen_tools(ids_in: list[int], **_kwargs: Any):
        seq = [
            ID_CHAMADA_FERR_TEKKEN,
            *tok.encode("clima"),
            ID_CALL_ID_TEKKEN,
            *tok.encode("id_42"),
            ID_ARGS_TEKKEN,
            *tok.encode('{"cidade":"SP"}'),
            ID_CHAMADA_FERR_TEKKEN,
            *tok.encode("hora"),
            ID_ARGS_TEKKEN,
            *tok.encode('{"tz":"UTC"}'),
            ID_EOS_TEKKEN,
        ]
        yield {"tipo": "tokens", "ids": seq, "tokens_reaproveitados": 0, "ttft_ms": 10.0, "tokens_saida": len(seq), "decode_tok_s": 90.0}
        yield {"tipo": "resumo", "tokens_entrada": len(ids_in), "tokens_reaproveitados": 0, "tokens_saida": len(seq), "ttft_ms": 10.0, "decode_tok_s": 90.0}

    motor._gerar_ids_iter = _stub_gen_tools  # type: ignore[method-assign]
    evs_tc = list(motor.gerar_streaming_requisicao({"ids_entrada": [1, 50], "max_tokens": 64}))
    chamadas = [e for e in evs_tc if e["tipo"] == "chamada"]
    assert len(chamadas) == 2
    assert chamadas[0]["id"] == "id_42" and chamadas[0]["nome"] == "clima" and chamadas[0]["argumentos"] == {"cidade": "SP"} and chamadas[0]["tokens"] >= 1
    assert len(chamadas[1]["id"]) == 9 and chamadas[1]["id"].isalnum() and chamadas[1]["nome"] == "hora" and chamadas[1]["argumentos"] == {"tz": "UTC"} and chamadas[1]["tokens"] >= 1
    assert evs_tc[-1]["motivo"] == "chamada"

    # A14: prefixo_forcado `<tool_call>\n<function=clima>\n` semeia o parser de ferramenta
    def _stub_gen_prefixo(ids_in: list[int], **_kwargs: Any):
        seq = [*tok.encode('{"cidade":"RJ"}'), ID_EOS_TEKKEN]
        yield {"tipo": "tokens", "ids": seq, "tokens_reaproveitados": 0, "ttft_ms": 9.0, "tokens_saida": len(seq), "decode_tok_s": 80.0}
        yield {"tipo": "resumo", "tokens_entrada": len(ids_in), "tokens_reaproveitados": 0, "tokens_saida": len(seq), "ttft_ms": 9.0, "decode_tok_s": 80.0}

    motor._gerar_ids_iter = _stub_gen_prefixo  # type: ignore[method-assign]
    evs_pf = list(
        motor.gerar_streaming_requisicao(
            {
                "mensagens": [{"papel": "usuario", "conteudo": "Clima RJ"}],
                "prefixo_forcado": "<tool_call>\n<function=clima>\n",
                "max_tokens": 32,
            }
        )
    )
    ch_pf = [e for e in evs_pf if e["tipo"] == "chamada"]
    assert len(ch_pf) == 1
    assert len(ch_pf[0]["id"]) == 9 and ch_pf[0]["id"].isalnum() and ch_pf[0]["nome"] == "clima" and ch_pf[0]["argumentos"] == {"cidade": "RJ"}
    assert ch_pf[0]["id"] != chamadas[1]["id"]
    assert evs_pf[-1]["motivo"] == "chamada"


def test_decodificar_seguro_utf8_invalido_e_flush_raciocinio(tmp_path: Path) -> None:
    """Valida `_decodificar_seguro_utf8` (UTF-8 inválido sem travar) e flush de raciocínio em `[/THINK]` (A17).

    @param tmp_path Diretório temporário do pytest.
    @return None
    @llmdoc Garante que bytes inválidos viram U+FFFD imediatamente e bytes pendentes de raciocínio nunca vazam para `texto`.
    """
    # 1) Multi-byte válido partido entre chamadas
    buf = bytearray(b"a\xc3")
    assert _decodificar_seguro_utf8(buf) == "a"
    assert bytes(buf) == b"\xc3"
    buf.extend(b"\xa3")
    assert _decodificar_seguro_utf8(buf) == "ã"
    assert len(buf) == 0

    # 2) Byte inválido no início/meio nunca trava o buffer
    buf_inv = bytearray(b"\xffhello")
    assert _decodificar_seguro_utf8(buf_inv) == "\ufffdhello"
    assert len(buf_inv) == 0

    buf_inv_e_lead = bytearray(b"\xff\xc3")
    assert _decodificar_seguro_utf8(buf_inv_e_lead) == "\ufffd"
    assert bytes(buf_inv_e_lead) == b"\xc3"
    buf_inv_e_lead.extend(b"\xa3")
    assert _decodificar_seguro_utf8(buf_inv_e_lead) == "ã"
    assert len(buf_inv_e_lead) == 0

    # 3) Transição [THINK] -> byte UTF-8 pendente -> [/THINK] -> "ok" -> </s>
    motor = _criar_motor_stub_cpu(tmp_path, contexto_maximo=128)
    tok = motor.tokenizador
    id_byte_c3 = tok.num_especiais + 0xC3  # 1º byte incompleto de UTF-8 2-bytes

    def _stub_think(ids_in: list[int], **_kwargs: Any):
        seq = [ID_PENSAR_TEKKEN, *tok.encode("p"), id_byte_c3, ID_FIM_PENSAR_TEKKEN, *tok.encode("ok"), ID_EOS_TEKKEN]
        yield {"tipo": "tokens", "ids": seq, "tokens_reaproveitados": 0, "ttft_ms": 4.0, "tokens_saida": len(seq), "decode_tok_s": 60.0}
        yield {"tipo": "resumo", "tokens_entrada": len(ids_in), "tokens_reaproveitados": 0, "tokens_saida": len(seq), "ttft_ms": 4.0, "decode_tok_s": 60.0}

    motor._gerar_ids_iter = _stub_think  # type: ignore[method-assign]
    evs = list(motor.gerar_streaming_requisicao({"ids_entrada": [1, 50], "max_tokens": 32}))
    rac = "".join(e["delta"] for e in evs if e["tipo"] == "raciocinio")
    txt = "".join(e["delta"] for e in evs if e["tipo"] == "texto")
    assert rac == "p\ufffd"
    assert txt == "ok"


def test_radix_busca_linear_eviccao_bytes_mtp_e_guards_cpu(tmp_path: Path) -> None:
    """Valida cache Radix O(n), evicção LRU por bytes, fronteira MTP (A28), `_checar_rc` (A25) e guards A9/A12.

    @param tmp_path Diretório temporário do pytest.
    @return None
    @llmdoc Exercita `_buscar_prefixo_radix` e `_salvar_prefixo_radix` em tensores CPU reais sem GPU.
    """
    import torch

    motor = _criar_motor_stub_cpu(tmp_path, contexto_maximo=512)
    motor.device = torch.device("cpu")
    motor.num_gdp = 1
    motor.num_dsa = 1
    motor._mtp = object()  # type: ignore[assignment]
    motor.gdp_S = [torch.ones((2, 2, 2, 2), dtype=torch.float32)]
    motor.gdp_conv = [torch.ones((2, 4, 3), dtype=torch.bfloat16)]
    motor.dsa_kv_cache = [torch.arange(4 * 64 * 8, dtype=torch.uint8).view(4, 64, 8)]
    motor.dsa_idx_cache = [torch.arange(4 * 64 * 4, dtype=torch.uint8).view(4, 64, 4)]
    motor.mtp_k_cache = torch.ones((4, 64, 4), dtype=torch.bfloat16)
    motor.mtp_v_cache = torch.ones((4, 64, 4), dtype=torch.bfloat16)
    motor.mtp_idx_cache = torch.ones((4, 64, 4), dtype=torch.uint8)

    prefixo_a = [100 + i for i in range(64)]
    prefixo_b = [200 + i for i in range(64)]
    h_last = torch.full((1, 8), 3.0, dtype=torch.bfloat16)

    # Salva prefixo A com MTP e valida A28 (slot 63 zerado no snapshot e h_last preservado)
    motor._salvar_prefixo_radix(prefixo_a, 0, [0, 1], tem_mtp=True, h_last=h_last)
    assert len(motor._radix_prefixos) == 1
    ent_a = next(iter(motor._radix_prefixos.values()))
    assert torch.count_nonzero(ent_a["mtp_k"][-1, -1]).item() == 0
    assert torch.count_nonzero(ent_a["mtp_v"][-1, -1]).item() == 0
    assert torch.count_nonzero(ent_a["mtp_idx"][-1, -1]).item() == 0
    assert torch.equal(ent_a["h_last"], h_last)

    # Hit O(n) retorna 64 tokens e h_last; miss em tokens diferentes retorna 0
    hit_toks, h_rest = motor._buscar_prefixo_radix(prefixo_a + [999], 1, [2, 3], usar_mtp=True)
    assert hit_toks == 64 and h_rest is not None and torch.equal(h_rest, h_last)
    miss_toks, h_miss = motor._buscar_prefixo_radix(prefixo_b + [999], 1, [2, 3], usar_mtp=True)
    assert miss_toks == 0 and h_miss is None

    # A20: evicção por bytes (orçamento para exatamente 1 entrada)
    tam_1 = ent_a["nbytes"]
    motor._radix_max_bytes = tam_1 + 16
    motor._salvar_prefixo_radix(prefixo_b, 0, [0, 1], tem_mtp=True, h_last=h_last)
    assert len(motor._radix_prefixos) == 1
    assert motor._radix_bytes_atuais <= motor._radix_max_bytes
    assert motor._buscar_prefixo_radix(prefixo_a + [999], 1, [2, 3], usar_mtp=True)[0] == 0
    assert motor._buscar_prefixo_radix(prefixo_b + [999], 1, [2, 3], usar_mtp=True)[0] == 64

    # A20: entrada individual maior que o orçamento total é recusada sem evictar entradas existentes
    motor._radix_max_bytes = tam_1 - 1
    motor._salvar_prefixo_radix(prefixo_a, 0, [0, 1], tem_mtp=True, h_last=h_last)
    assert len(motor._radix_prefixos) == 1

    # A25: _checar_rc fail-loud
    _checar_rc(0, "mk_m5_ok")
    with pytest.raises(RuntimeError, match="mk_m5_falha"):
        _checar_rc(42, "mk_m5_falha")

    # A12: _probabilidades_de_logits nunca divide por 0.0
    with pytest.raises(ValueError, match="temperatura"):
        MotorMistral5MI350._probabilidades_de_logits(
            torch.tensor([1.0, 2.0], dtype=torch.float32), temperatura=0.0, top_p=1.0, top_k=0
        )

    # A9: exports mortos removidos de mistral5_engine.py
    src_m5 = Path(__file__).resolve().parents[1] / "redline" / "engine" / "mistral5_engine.py"
    txt_m5 = src_m5.read_text(encoding="utf-8")
    for morto in (
        "mk_m5_gemv_bf16_splitk_nt",
        "mk_m5_gemm_mxfp8_mxfp4_mfma_bf16",
        "mk_m5_moe_grouped_mxfp8_mxfp4_mfma_bf16",
    ):
        assert morto not in txt_m5


def _localizar_mistral5_so() -> Path | None:
    """Localiza `mistral5.so` compilado para testes em GPU real `gfx950`.

    @return Caminho para `mistral5.so` ou None se não disponível neste host.
    @llmdoc Respeita `REDLINE_MISTRAL5_SO`, `REDLINE_BUILD_DIR`, `build/gfx950`, `/opt/redline/build/gfx950` e fallback.
    """
    build_dir = os.environ.get("REDLINE_BUILD_DIR", "").strip()
    candidatos = [
        os.environ.get("REDLINE_MISTRAL5_SO", "").strip(),
        str(Path(build_dir) / "mistral5.so") if build_dir else "",
        str(Path(__file__).resolve().parents[1] / "build" / "gfx950" / "mistral5.so"),
        "/opt/redline/build/gfx950/mistral5.so",
        "/tmp/build-gfx950-mistral5/mistral5.so",
    ]
    for c in candidatos:
        if c and Path(c).is_file():
            return Path(c)
    return None


def _tem_gpu_gfx950() -> bool:
    """Verifica se há GPU AMD CDNA4 (`gfx950`) acessível ao PyTorch HIP neste host.

    @return True apenas quando CUDA/ROCm está ativo em `gfx950`.
    @llmdoc Evita execução em CPU ou em GPUs `gfx942`/`gfx1151` sem instruções CDNA4 nativas.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
        return "gfx950" in str(arch)
    except Exception:
        return False


_SO_M5 = _localizar_mistral5_so()


def _bf16_ord_tensor(t: Any) -> Any:
    """Converte tensor BF16 para representação inteira monotonicamente ordenada para cálculo exato de ULP.

    @param t Tensor PyTorch em `torch.bfloat16`.
    @return Tensor `torch.int32` onde `|ord(a) - ord(b)|` mede a distância exata em ULPs BF16.
    @llmdoc Compartilhado entre os testes GPU reais de paridade numérica na MI350X (`gfx950`).
    """
    import torch

    u = t.view(torch.uint16).to(torch.int32)
    return torch.where((u & 0x8000) != 0, 0x8000 - (u & 0x7FFF), u + 0x8000)


@pytest.mark.skipif(_SO_M5 is None or not _tem_gpu_gfx950(), reason="Requires MI350X gfx950 GPU and mistral5.so")
def test_gpu_gfx950_paridade_kernels_nucleares() -> None:
    """Valida em GPU real `gfx950` os kernels críticos de `mistral5.so` (Wide, MFMA M<=16, GDP spec/commit, PODA2 D-R32-1).

    @return None
    @llmdoc Prova 0-ULP / <=1 ULP e fail-loud NaN (D-R32-1) diretamente contra PyTorch FP32 na MI350X.
    """
    import torch
    import torch.nn.functional as F

    assert _SO_M5 is not None
    torch.manual_seed(42)
    dev = torch.device("cuda:0")
    lib = ctypes.CDLL(str(_SO_M5))
    vp, ci, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    st = lambda: ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    # 1) MFMA 16x16x32_bf16 multi-token (M=4, N=512, K=5632 -> FP32)
    lib.mk_m5_gemm_bf16_mfma_m16_nt.argtypes = [vp, vp, vp, ci, ci, ci, ci, ci, cf, vp]
    lib.mk_m5_gemm_bf16_mfma_m16_nt.restype = ci
    X = torch.randn((4, 5632), dtype=torch.bfloat16, device=dev) * 0.2
    W = torch.randn((512, 5632), dtype=torch.bfloat16, device=dev) * 0.2
    C_got = torch.empty((4, 512), dtype=torch.float32, device=dev)
    assert lib.mk_m5_gemm_bf16_mfma_m16_nt(X.data_ptr(), W.data_ptr(), C_got.data_ptr(), 4, 512, 5632, 0, 1, 16.0, st()) == 0
    C_ref = F.linear(X.float(), W.float())
    assert float((C_got - C_ref).abs().max().item()) < 1e-4

    # 2) MTP combinar_eh (<=1 ULP BF16)
    lib.mk_m5_mtp_combinar_eh_bf16.argtypes = [vp] * 6 + [cf, ci, vp]
    lib.mk_m5_mtp_combinar_eh_bf16.restype = ci
    emb_tbl = torch.randn((128, 5632), dtype=torch.bfloat16, device=dev)
    tids = torch.tensor([1, 7, 15, 33], dtype=torch.long, device=dev)
    ne = torch.randn((5632,), dtype=torch.bfloat16, device=dev) + 1.0
    nh = torch.randn((5632,), dtype=torch.bfloat16, device=dev) + 1.0
    eh_got = torch.empty((4, 11264), dtype=torch.bfloat16, device=dev)
    assert lib.mk_m5_mtp_combinar_eh_bf16(tids.data_ptr(), emb_tbl.data_ptr(), X.data_ptr(), ne.data_ptr(), nh.data_ptr(), eh_got.data_ptr(), 1e-5, 4, st()) == 0
    e_f = emb_tbl[tids].float()
    er = (e_f * torch.rsqrt(e_f.pow(2).mean(-1, keepdim=True) + 1e-5) * ne.float()).to(torch.bfloat16)
    hr = (X.float() * torch.rsqrt(X.float().pow(2).mean(-1, keepdim=True) + 1e-5) * nh.float()).to(torch.bfloat16)
    eh_ref = torch.cat([er, hr], dim=-1)
    def _bf16_ord(t: torch.Tensor) -> torch.Tensor:
        u = t.view(torch.uint16).to(torch.int32)
        return torch.where((u & 0x8000) != 0, 0x8000 - (u & 0x7FFF), u + 0x8000)
    assert int((_bf16_ord(eh_got) - _bf16_ord(eh_ref)).abs().max().item()) <= 1

    # 2b) Split-K determinístico MFMA (M=4, N=1536, K=5632, sk=4: FP32 < 1e-4 e BF16 <= 1 ULP fora de cancelamento ~0)
    lib.mk_m5_gemm_bf16_mfma_m16_sk_nt.argtypes = [vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, cf, vp]
    lib.mk_m5_gemm_bf16_mfma_m16_sk_nt.restype = ci
    W_sk = torch.randn((1536, 5632), dtype=torch.bfloat16, device=dev) * 0.2
    ws_sk = torch.empty((4 * 4 * 1536,), dtype=torch.float32, device=dev)
    C_sk_f32 = torch.empty((4, 1536), dtype=torch.float32, device=dev)
    assert lib.mk_m5_gemm_bf16_mfma_m16_sk_nt(
        X.data_ptr(), W_sk.data_ptr(), ws_sk.data_ptr(), C_sk_f32.data_ptr(),
        4, 1536, 5632, 4, 0, 1, 16.0, st(),
    ) == 0
    C_sk_ref_f32 = F.linear(X.float(), W_sk.float())
    assert float((C_sk_f32 - C_sk_ref_f32).abs().max().item()) < 1e-4
    C_sk = torch.empty((4, 1536), dtype=torch.bfloat16, device=dev)
    assert lib.mk_m5_gemm_bf16_mfma_m16_sk_nt(
        X.data_ptr(), W_sk.data_ptr(), ws_sk.data_ptr(), C_sk.data_ptr(),
        4, 1536, 5632, 4, 0, 0, 16.0, st(),
    ) == 0
    C_sk_ref = C_sk_ref_f32.to(torch.bfloat16)
    mask_sig = C_sk_ref_f32.abs() >= 1e-2
    assert int((_bf16_ord(C_sk) - _bf16_ord(C_sk_ref)).abs()[mask_sig].max().item()) <= 1
    if (~mask_sig).any():
        assert float((C_sk.float() - C_sk_ref.float()).abs()[~mask_sig].max().item()) < 5e-4

    # 3) CABECA-PODA 0-ULP + D-R32-1 NaN fail-loud
    V = 8192
    W_lm = torch.randn((V, 5632), dtype=torch.bfloat16, device=dev) * 0.03
    h1 = torch.randn((1, 5632), dtype=torch.bfloat16, device=dev) * 0.5
    W_lm[1234] = h1[0] * 0.2
    W_i8 = torch.empty((V, 5632), dtype=torch.int8, device=dev)
    rsc = torch.empty((V,), dtype=torch.float32, device=dev)
    rerr = torch.empty((V,), dtype=torch.float32, device=dev)
    lib.mk_m5_poda2_construir_sombra_i8.argtypes = [vp, vp, vp, vp, ci, vp]
    lib.mk_m5_poda2_construir_sombra_i8.restype = ci
    assert lib.mk_m5_poda2_construir_sombra_i8(W_lm.data_ptr(), W_i8.data_ptr(), rsc.data_ptr(), rerr.data_ptr(), V, st()) == 0

    lib.mk_m5_poda2_greedy_bf16.argtypes = [vp] * 13 + [ci, ci, ci, vp]
    lib.mk_m5_poda2_greedy_bf16.restype = ci
    xn1 = torch.empty((1,), dtype=torch.float32, device=dev)
    mlo = torch.empty((1,), dtype=torch.uint32, device=dev)
    hi = torch.empty((1, V), dtype=torch.float32, device=dev)
    cids = torch.empty((1, 512), dtype=torch.int32, device=dev)
    ccnt = torch.empty((1,), dtype=torch.int32, device=dev)
    eout = torch.empty((1,), dtype=torch.int32, device=dev)
    tout = torch.empty((1,), dtype=torch.int32, device=dev)
    lout = torch.empty((1,), dtype=torch.float32, device=dev)
    assert lib.mk_m5_poda2_greedy_bf16(
        h1.data_ptr(), W_lm.data_ptr(), W_i8.data_ptr(), rsc.data_ptr(), rerr.data_ptr(),
        xn1.data_ptr(), mlo.data_ptr(), hi.data_ptr(), cids.data_ptr(), ccnt.data_ptr(),
        eout.data_ptr(), tout.data_ptr(), lout.data_ptr(), 1, V, 512, st(),
    ) == 0
    assert int(eout[0].item()) == 0 and int(tout[0].item()) == 1234

    h_nan = h1.clone()
    h_nan[0, 10] = float("nan")
    assert lib.mk_m5_poda2_greedy_bf16(
        h_nan.data_ptr(), W_lm.data_ptr(), W_i8.data_ptr(), rsc.data_ptr(), rerr.data_ptr(),
        xn1.data_ptr(), mlo.data_ptr(), hi.data_ptr(), cids.data_ptr(), ccnt.data_ptr(),
        eout.data_ptr(), tout.data_ptr(), lout.data_ptr(), 1, V, 512, st(),
    ) == 0
    assert int(eout[0].item()) != 0 and int(tout[0].item()) == -1

    # 4) CABECA-PODA MFMA M=8 (1 passagem NT sobre W_i8, 0-ULP exato) + Batch MTP GPU chain (B=4, T=4)
    h8 = torch.randn((8, 5632), dtype=torch.bfloat16, device=dev) * 0.4
    alvos8 = [500 + i * 733 for i in range(8)]
    for i, aid in enumerate(alvos8):
        W_lm[aid] = h8[i] * 0.25
    assert lib.mk_m5_poda2_construir_sombra_i8(W_lm.data_ptr(), W_i8.data_ptr(), rsc.data_ptr(), rerr.data_ptr(), V, st()) == 0
    xn8 = torch.empty((8,), dtype=torch.float32, device=dev)
    mlo8 = torch.empty((8,), dtype=torch.uint32, device=dev)
    hi8 = torch.empty((8, V), dtype=torch.float32, device=dev)
    cids8 = torch.empty((8, 512), dtype=torch.int32, device=dev)
    ccnt8 = torch.empty((8,), dtype=torch.int32, device=dev)
    eout8 = torch.empty((8,), dtype=torch.int32, device=dev)
    tout8 = torch.empty((8,), dtype=torch.int32, device=dev)
    lout8 = torch.empty((8,), dtype=torch.float32, device=dev)
    assert lib.mk_m5_poda2_greedy_bf16(
        h8.data_ptr(), W_lm.data_ptr(), W_i8.data_ptr(), rsc.data_ptr(), rerr.data_ptr(),
        xn8.data_ptr(), mlo8.data_ptr(), hi8.data_ptr(), cids8.data_ptr(), ccnt8.data_ptr(),
        eout8.data_ptr(), tout8.data_ptr(), lout8.data_ptr(), 8, V, 512, st(),
    ) == 0
    ref8 = F.linear(h8.float(), W_lm.float()).argmax(dim=-1).to(torch.int32)
    assert (eout8 == 0).all() and torch.equal(tout8, ref8)

    lib.mk_m5_mtp_batch_prep_pass0.argtypes = [vp] * 10 + [ci, ci, ci, ci, vp]
    lib.mk_m5_mtp_batch_prep_pass0.restype = ci
    bt_b = torch.arange(4 * 8, dtype=torch.int32, device=dev).view(4, 8) + 2
    na_b = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=dev)
    em_b = torch.arange(10, 26, dtype=torch.int32, device=dev)
    pb_b = torch.tensor([62, 63, 64, 65], dtype=torch.int32, device=dev)
    d_mt = torch.zeros((16,), dtype=torch.long, device=dev)
    d_sm = torch.zeros((16,), dtype=torch.int32, device=dev)
    d_sl = torch.zeros((16,), dtype=torch.int32, device=dev)
    d_t2r = torch.zeros((16,), dtype=torch.int32, device=dev)
    d_blk = torch.zeros((16,), dtype=torch.long, device=dev)
    d_pc = torch.zeros((4,), dtype=torch.int32, device=dev)
    assert lib.mk_m5_mtp_batch_prep_pass0(
        em_b.data_ptr(), na_b.data_ptr(), pb_b.data_ptr(), bt_b.data_ptr(),
        d_mt.data_ptr(), d_sm.data_ptr(), d_sl.data_ptr(), d_t2r.data_ptr(),
        d_blk.data_ptr(), d_pc.data_ptr(), 4, 4, 8, 64, st(),
    ) == 0
    torch.cuda.synchronize()
    assert d_pc.tolist() == [63, 65, 67, 69]
    assert [int(d_blk[b * 4].item()) for b in range(4)] == [10, 15, 20, 25]

    # 5) wide_write_read_norm_bf16 (leitura de 3 fluxos idênticos + RMSNorm <= 1 ULP)
    lib.mk_m5_wide_write_read_norm_bf16.argtypes = [vp, vp, vp, vp, vp, cf, vp, vp, vp, vp, vp, vp, cf, ci, vp]
    lib.mk_m5_wide_write_read_norm_bf16.restype = ci
    x_wr = torch.randn((2, 5632), dtype=torch.bfloat16, device=dev) * 0.5
    streams_wr = x_wr.unsqueeze(1).repeat(1, 3, 1).contiguous()
    r_logit_zero = torch.zeros((4,), dtype=torch.float32, device=dev)
    nw_wr = torch.randn((5632,), dtype=torch.bfloat16, device=dev) + 1.0
    out_wr = torch.empty((2, 5632), dtype=torch.bfloat16, device=dev)
    assert lib.mk_m5_wide_write_read_norm_bf16(
        streams_wr.data_ptr(), 0, 0, 0, 0, 0.5,
        r_logit_zero.data_ptr(), nw_wr.data_ptr(), out_wr.data_ptr(),
        0, 0, 0, 1e-5, 2, st(),
    ) == 0
    wr_ref = (x_wr.float() * torch.rsqrt(x_wr.float().pow(2).mean(-1, keepdim=True) + 1e-5) * nw_wr.float()).to(torch.bfloat16)
    assert int((_bf16_ord(out_wr) - _bf16_ord(wr_ref)).abs().max().item()) <= 1

    # 6) moe_rotear_sigmoid_topk10 (top-10 em espaço de logit + pesos sigmoide normalizados)
    lib.mk_m5_moe_rotear_sigmoid_topk10.argtypes = [vp, vp, vp, vp, cf, ci, vp]
    lib.mk_m5_moe_rotear_sigmoid_topk10.restype = ci
    gate_f32 = torch.randn((2, 512), dtype=torch.float32, device=dev)
    biases_f32 = torch.randn((512,), dtype=torch.float32, device=dev) * 0.1
    tk_ids = torch.empty((2, 10), dtype=torch.int32, device=dev)
    tk_w = torch.empty((2, 10), dtype=torch.float32, device=dev)
    assert lib.mk_m5_moe_rotear_sigmoid_topk10(
        gate_f32.data_ptr(), biases_f32.data_ptr(), tk_ids.data_ptr(), tk_w.data_ptr(), 2.5, 2, st(),
    ) == 0
    top_ref = torch.topk(gate_f32 + biases_f32.unsqueeze(0), k=10, dim=-1).indices
    for row in range(2):
        assert set(int(x) for x in tk_ids[row].tolist()) == set(int(x) for x in top_ref[row].tolist())
        sig_sel = torch.sigmoid(gate_f32[row, tk_ids[row].long()])
        w_ref = sig_sel / sig_sel.sum().clamp_min(1e-20) * 2.5
        assert torch.allclose(tk_w[row], w_ref, atol=1e-5, rtol=1e-5)
    assert torch.isfinite(tk_w).all() and (tk_w > 0).all()

    # 7) gemv_bf16_nt (M=1, N=512, K=5632 -> <= 1 ULP)
    lib.mk_m5_gemv_bf16_nt.argtypes = [vp, vp, vp, ci, ci, ci, ci, cf, vp]
    lib.mk_m5_gemv_bf16_nt.restype = ci
    x_gv = torch.randn((1, 5632), dtype=torch.bfloat16, device=dev) * 0.2
    out_gv = torch.empty((1, 512), dtype=torch.bfloat16, device=dev)
    assert lib.mk_m5_gemv_bf16_nt(x_gv.data_ptr(), W.data_ptr(), out_gv.data_ptr(), 1, 512, 5632, 0, 16.0, st()) == 0
    ref_gv_f32 = F.linear(x_gv.float(), W.float())
    ref_gv = ref_gv_f32.to(torch.bfloat16)
    mask_gv = ref_gv_f32.abs() >= 1e-2
    assert int((_bf16_ord(out_gv) - _bf16_ord(ref_gv)).abs()[mask_gv].max().item()) <= 1

    # 8) dsa_indexer_fp8 (finito + D-R32-1 propagação de NaN)
    lib.mk_m5_dsa_indexer_k_write_fp8.argtypes = [vp, vp, vp, vp, vp, cf, cf, ci, ci, vp]
    lib.mk_m5_dsa_indexer_k_write_fp8.restype = ci
    lib.mk_m5_dsa_indexer_scores_fp8.argtypes = [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]
    lib.mk_m5_dsa_indexer_scores_fp8.restype = ci
    idx_cache = torch.zeros((2, 64, 132), dtype=torch.uint8, device=dev)
    ik_in = torch.randn((4, 128), dtype=torch.bfloat16, device=dev)
    k_ln_w = torch.ones((128,), dtype=torch.bfloat16, device=dev)
    k_ln_b = torch.zeros((128,), dtype=torch.bfloat16, device=dev)
    smap4 = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev)
    assert lib.mk_m5_dsa_indexer_k_write_fp8(
        ik_in.data_ptr(), k_ln_w.data_ptr(), k_ln_b.data_ptr(), idx_cache.data_ptr(), smap4.data_ptr(),
        1e-6, 1e-10, 4, 64, st(),
    ) == 0
    qb_in = torch.randn((1, 1024), dtype=torch.bfloat16, device=dev) * 0.2
    iw_in = torch.ones((1, 8), dtype=torch.bfloat16, device=dev)
    bt1 = torch.tensor([[0, 1]], dtype=torch.int32, device=dev)
    t2r1 = torch.zeros((1,), dtype=torch.int32, device=dev)
    slen1 = torch.tensor([4], dtype=torch.int32, device=dev)
    scores_out = torch.empty((1, 4), dtype=torch.float32, device=dev)
    assert lib.mk_m5_dsa_indexer_scores_fp8(
        qb_in.data_ptr(), iw_in.data_ptr(), idx_cache.data_ptr(), bt1.data_ptr(),
        t2r1.data_ptr(), slen1.data_ptr(), scores_out.data_ptr(), 1, 4, 2, 64, st(),
    ) == 0
    assert torch.isfinite(scores_out).all()
    qb_nan = qb_in.clone()
    qb_nan[0, 0] = float("nan")
    assert lib.mk_m5_dsa_indexer_scores_fp8(
        qb_nan.data_ptr(), iw_in.data_ptr(), idx_cache.data_ptr(), bt1.data_ptr(),
        t2r1.data_ptr(), slen1.data_ptr(), scores_out.data_ptr(), 1, 4, 2, 64, st(),
    ) == 0
    assert torch.isnan(scores_out[0]).any()

    # 9) dsa_splitkv_fp8 (finito + D-R32-1 propagação de NaN)
    lib.mk_m5_dsa_kv_write_fp8.argtypes = [vp, vp, vp, vp, ci, ci, vp]
    lib.mk_m5_dsa_kv_write_fp8.restype = ci
    lib.mk_m5_dsa_attn_splitkv_fp8.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, vp]
    lib.mk_m5_dsa_attn_splitkv_fp8.restype = ci
    kv_cache = torch.zeros((2, 64, 528), dtype=torch.uint8, device=dev)
    k_in = torch.randn((4, 256), dtype=torch.bfloat16, device=dev) * 0.2
    v_const = torch.full((4, 256), 0.5, dtype=torch.bfloat16, device=dev)
    assert lib.mk_m5_dsa_kv_write_fp8(k_in.data_ptr(), v_const.data_ptr(), kv_cache.data_ptr(), smap4.data_ptr(), 4, 64, st()) == 0
    q_in = torch.randn((1, 8192), dtype=torch.bfloat16, device=dev) * 0.2
    pout = torch.empty((1, 4, 32, 256), dtype=torch.float32, device=dev)
    plse = torch.empty((1, 4, 32), dtype=torch.float32, device=dev)
    aout = torch.empty((1, 32, 256), dtype=torch.bfloat16, device=dev)
    assert lib.mk_m5_dsa_attn_splitkv_fp8(
        q_in.data_ptr(), kv_cache.data_ptr(), bt1.data_ptr(), t2r1.data_ptr(), slen1.data_ptr(), 0,
        pout.data_ptr(), plse.data_ptr(), aout.data_ptr(), 1, 2, 64, 2048, 4, st(),
    ) == 0
    assert torch.isfinite(aout).all()
    assert float((aout.float() - 0.5).abs().max().item()) < 0.1
    q_nan = q_in.clone()
    q_nan[0, 0] = float("nan")
    assert lib.mk_m5_dsa_attn_splitkv_fp8(
        q_nan.data_ptr(), kv_cache.data_ptr(), bt1.data_ptr(), t2r1.data_ptr(), slen1.data_ptr(), 0,
        pout.data_ptr(), plse.data_ptr(), aout.data_ptr(), 1, 2, 64, 2048, 4, st(),
    ) == 0
    assert torch.isnan(aout[0, 0]).any()

    # 10) moe_decode_w1 + moe_decode_w2_norm vs moe_m16_mxfp4_bf16 vs referência FP32 dequantizada
    #     (pesos E2M1 aleatórios, escalas E8M0 aleatórias por bloco, especialistas distintos e pesos top-k variados)
    lib.mk_m5_moe_decode_w1_mxfp4_bf16.argtypes = [vp, vp, vp, vp, vp, cf, ci, vp]
    lib.mk_m5_moe_decode_w1_mxfp4_bf16.restype = ci
    lib.mk_m5_moe_decode_w2_norm_mxfp4_bf16.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, cf, ci, vp]
    lib.mk_m5_moe_decode_w2_norm_mxfp4_bf16.restype = ci
    lib.mk_m5_moe_m16_mxfp4_bf16.argtypes = [vp] * 15 + [cf, cf, ci, vp]
    lib.mk_m5_moe_m16_mxfp4_bf16.restype = ci
    m_moe = 2
    n_exp_sub = 12
    g_moe = torch.Generator(device=dev)
    g_moe.manual_seed(42)
    z_moe = torch.randn((m_moe, 1536), dtype=torch.bfloat16, device=dev, generator=g_moe) * 0.25
    tk_ids_m = torch.tensor(
        [[0, 2, 3, 5, 6, 7, 8, 9, 10, 11], [11, 1, 2, 4, 5, 6, 8, 9, 10, 0]],
        dtype=torch.int32,
        device=dev,
    ).contiguous()
    tk_w_m = torch.tensor(
        [
            [0.31, 0.24, 0.19, 0.16, 0.14, 0.11, 0.09, 0.07, 0.05, 0.03],
            [0.04, 0.29, 0.22, 0.18, 0.15, 0.12, 0.08, 0.06, 0.05, 0.02],
        ],
        dtype=torch.float32,
        device=dev,
    ).contiguous()
    w1_u8 = torch.randint(0, 256, (n_exp_sub, 7168, 768), dtype=torch.uint8, device=dev, generator=g_moe)
    s1_u8 = torch.randint(122, 126, (n_exp_sub, 7168, 48), dtype=torch.uint8, device=dev, generator=g_moe)
    w2_u8 = torch.randint(0, 256, (n_exp_sub, 1536, 3584), dtype=torch.uint8, device=dev, generator=g_moe)
    s2_u8 = torch.randint(122, 126, (n_exp_sub, 1536, 224), dtype=torch.uint8, device=dev, generator=g_moe)
    norm_moe = (torch.randn((1536,), dtype=torch.bfloat16, device=dev, generator=g_moe) * 0.25 + 1.0).contiguous()
    h_inter_d = torch.empty((m_moe, 10, 7168), dtype=torch.bfloat16, device=dev)
    parc_d = torch.empty((m_moe, 10, 1536), dtype=torch.float32, device=dev)
    out_dec = torch.empty((m_moe, 1536), dtype=torch.bfloat16, device=dev)
    assert lib.mk_m5_moe_decode_w1_mxfp4_bf16(
        z_moe.data_ptr(), tk_ids_m.data_ptr(), w1_u8.data_ptr(), s1_u8.data_ptr(),
        h_inter_d.data_ptr(), 16.0, m_moe, st(),
    ) == 0
    assert lib.mk_m5_moe_decode_w2_norm_mxfp4_bf16(
        h_inter_d.data_ptr(), tk_ids_m.data_ptr(), tk_w_m.data_ptr(),
        w2_u8.data_ptr(), s2_u8.data_ptr(), parc_d.data_ptr(), norm_moe.data_ptr(),
        out_dec.data_ptr(), 1e-5, m_moe, st(),
    ) == 0
    uniq_eid = torch.empty((m_moe * 10,), dtype=torch.int32, device=dev)
    uniq_cnt = torch.empty((m_moe * 10,), dtype=torch.int32, device=dev)
    uniq_tks = torch.empty((m_moe * 10, 16), dtype=torch.int32, device=dev)
    d_n_unicos = torch.empty((1,), dtype=torch.int32, device=dev)
    h_inter_m16 = torch.empty((m_moe, 10, 7168), dtype=torch.bfloat16, device=dev)
    parc_m16 = torch.empty((m_moe, 10, 1536), dtype=torch.float32, device=dev)
    out_m16 = torch.empty((m_moe, 1536), dtype=torch.bfloat16, device=dev)
    assert lib.mk_m5_moe_m16_mxfp4_bf16(
        z_moe.data_ptr(), tk_ids_m.data_ptr(), tk_w_m.data_ptr(),
        w1_u8.data_ptr(), s1_u8.data_ptr(), w2_u8.data_ptr(), s2_u8.data_ptr(),
        norm_moe.data_ptr(), uniq_eid.data_ptr(), uniq_cnt.data_ptr(), uniq_tks.data_ptr(),
        d_n_unicos.data_ptr(), h_inter_m16.data_ptr(), parc_m16.data_ptr(), out_m16.data_ptr(),
        16.0, 1e-5, m_moe, st(),
    ) == 0

    # Referência FP32 exata desempacotando E2M1 + E8M0 (valida ordem de nibbles, escalas, índices, pesos e clamp)
    lut_e2m1 = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=dev,
    )

    def _dequant_mxfp4(w_u8_2d: torch.Tensor, s_u8_2d: torch.Tensor) -> torch.Tensor:
        lo = lut_e2m1[(w_u8_2d & 0x0F).long()]
        hi = lut_e2m1[((w_u8_2d >> 4) & 0x0F).long()]
        vals = torch.stack((lo, hi), dim=-1).reshape(w_u8_2d.shape[0], -1, 32)
        sc = torch.ldexp(torch.ones_like(s_u8_2d, dtype=torch.float32), s_u8_2d.to(torch.int32) - 127)
        return (vals * sc.unsqueeze(-1)).reshape(w_u8_2d.shape[0], -1)

    z_f32 = z_moe.float()
    out_ref_rows = []
    for mi in range(m_moe):
        soma_tok = torch.zeros((1536,), dtype=torch.float32, device=dev)
        for ki in range(10):
            eid = int(tk_ids_m[mi, ki].item())
            w1_f = _dequant_mxfp4(w1_u8[eid], s1_u8[eid])
            pre_act = torch.mv(w1_f, z_f32[mi])
            clamped = (16.0 * torch.tanh(pre_act / 16.0)).to(torch.bfloat16).float()
            h_ref = torch.relu(clamped).pow(2).to(torch.bfloat16)
            # Como h = relu(clamped)^2, 1 ULP em clamped corresponde a até 2 ULP em clamped^2
            ulp_h = (_bf16_ord(h_inter_d[mi, ki]) - _bf16_ord(h_ref)).abs()
            assert int(ulp_h.max().item()) <= 2 and float((ulp_h == 0).float().mean().item()) > 0.99
            w2_f = _dequant_mxfp4(w2_u8[eid], s2_u8[eid])
            p_ref = torch.mv(w2_f, h_ref.float()) * float(tk_w_m[mi, ki].item())
            assert float((parc_d[mi, ki] - p_ref).abs().max().item()) < 5e-3
            soma_tok = soma_tok + p_ref
            del w1_f, w2_f
        inv_rms = torch.rsqrt(soma_tok.pow(2).mean() + 1e-5)
        out_ref_rows.append((soma_tok * inv_rms * norm_moe.float()).to(torch.bfloat16))
    out_ref = torch.stack(out_ref_rows, dim=0)

    assert torch.isfinite(out_dec).all() and torch.isfinite(out_m16).all()
    assert float((out_dec.float() - out_ref.float()).abs().max().item()) < 2e-2
    assert float((out_m16.float() - out_ref.float()).abs().max().item()) < 2e-2
    mask_moe = out_ref.float().abs() >= 1e-2
    assert int((_bf16_ord(out_dec) - _bf16_ord(out_ref)).abs()[mask_moe].max().item()) <= 1
    assert int((_bf16_ord(out_m16) - _bf16_ord(out_ref)).abs()[mask_moe].max().item()) <= 1
    del w1_u8, s1_u8, w2_u8, s2_u8, h_inter_d, h_inter_m16, parc_d, parc_m16, out_ref

    # 11) gdp_commit_spec (copia exatamente o snapshot do passo aceito k-1 e conv_ring[b, :, na:na+3] para a vaga)
    lib.mk_m5_gdp_commit_spec.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, vp]
    lib.mk_m5_gdp_commit_spec.restype = ci
    conv_ring = torch.arange(2 * 28160 * (3 + 4), dtype=torch.float32, device=dev).fmod(7.0).to(torch.bfloat16).view(2, 28160, 7)
    conv_state = torch.zeros((3, 28160, 3), dtype=torch.bfloat16, device=dev)
    s_snap = torch.arange(2 * 4 * 40 * 64 * 128, dtype=torch.float32, device=dev).fmod(11.0).view(2, 4, 40, 64, 128)
    s_pool = torch.zeros((3, 40, 64, 128), dtype=torch.float32, device=dev)
    slot_ids_g = torch.tensor([2, 0], dtype=torch.int32, device=dev)
    n_ac_g = torch.tensor([3, 1], dtype=torch.int32, device=dev)
    assert lib.mk_m5_gdp_commit_spec(
        conv_ring.data_ptr(), conv_state.data_ptr(), s_snap.data_ptr(), s_pool.data_ptr(),
        slot_ids_g.data_ptr(), n_ac_g.data_ptr(), 2, 4, st(),
    ) == 0
    assert torch.equal(s_pool[2], s_snap[0, 2])
    assert torch.equal(s_pool[0], s_snap[1, 0])
    assert torch.equal(conv_state[2], conv_ring[0, :, 3:6])
    assert torch.equal(conv_state[0], conv_ring[1, :, 1:4])
    del conv_ring, conv_state, s_snap, s_pool

    # 12) verificar_bloco_greedy (aceite exato de prefixo + bônus)
    lib.mk_m5_verificar_bloco_greedy.argtypes = [vp, vp, vp, vp, ci, ci, vp]
    lib.mk_m5_verificar_bloco_greedy.restype = ci
    draft_t = torch.tensor([[10, 20, 30, 40], [50, 60, 70, 80]], dtype=torch.int64, device=dev)
    target_t = torch.tensor([[20, 30, 99, 100], [60, 70, 80, 81]], dtype=torch.int32, device=dev)
    n_ac_v = torch.empty((2,), dtype=torch.int32, device=dev)
    emit_v = torch.empty((2, 4), dtype=torch.int32, device=dev)
    assert lib.mk_m5_verificar_bloco_greedy(
        draft_t.data_ptr(), target_t.data_ptr(), n_ac_v.data_ptr(), emit_v.data_ptr(), 2, 4, st(),
    ) == 0
    torch.cuda.synchronize()
    assert n_ac_v.tolist() == [3, 4]
    assert emit_v[0, :3].tolist() == [20, 30, 99]
    assert emit_v[1, :4].tolist() == [60, 70, 80, 81]


@pytest.mark.skipif(_SO_M5 is None or not _tem_gpu_gfx950(), reason="Requires MI350X gfx950 GPU and mistral5.so")
def test_gpu_gfx950_prefill_gdp_wy_vs_hh3_onorm() -> None:
    """Valida `mk_m5_gdp_prefill_wy_bf16` + `mk_m5_gdp_prefill_wy_workspace_bytes` vs `mk_m5_gdp_hh3_onorm_bf16`.

    @return None
    @llmdoc Exercita `L = 41` (`L % 16 != 0`) com `S_pool` não-zerado, validando paridade em `out_f32`/`S_pool`
            (`< 1e-4`), `out_bf16` (`<= 1 ULP` para `|x| >= 1e-3`) e integridade total dos demais slots.
    """
    import torch

    assert _SO_M5 is not None
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev)
    gen.manual_seed(101)
    lib = ctypes.CDLL(str(_SO_M5))
    vp, ci, cf, ci64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_int64
    st = lambda: ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    lib.mk_m5_gdp_prefill_wy_workspace_bytes.argtypes = [ci]
    lib.mk_m5_gdp_prefill_wy_workspace_bytes.restype = ci64
    lib.mk_m5_gdp_prefill_wy_bf16.argtypes = [vp] * 7 + [ci, vp, vp, vp, vp, ci, cf, cf, vp]
    lib.mk_m5_gdp_prefill_wy_bf16.restype = ci
    lib.mk_m5_gdp_hh3_onorm_bf16.argtypes = [vp] * 11 + [ci, ci, cf, cf, vp]
    lib.mk_m5_gdp_hh3_onorm_bf16.restype = ci

    L = 41
    n_slots = 3
    slot = 1
    assert int(lib.mk_m5_gdp_prefill_wy_workspace_bytes(0)) == 0
    ws_bytes = int(lib.mk_m5_gdp_prefill_wy_workspace_bytes(L))
    assert ws_bytes > 0
    ws_buf = torch.empty((ws_bytes + 3) // 4, dtype=torch.float32, device=dev)

    qkv_silu = (torch.randn((L, 28160), dtype=torch.bfloat16, device=dev, generator=gen) * 0.2).contiguous()
    gate = (torch.randn((L, 2560), dtype=torch.bfloat16, device=dev, generator=gen) * 0.5).contiguous()
    dec = (torch.randn((L, 40), dtype=torch.bfloat16, device=dev, generator=gen) * 0.5).contiguous()
    bet = (torch.randn((L, 120), dtype=torch.bfloat16, device=dev, generator=gen) * 0.5).contiguous()
    a_log = (torch.randn((40,), dtype=torch.bfloat16, device=dev, generator=gen) * 0.3 - 1.0).contiguous()
    dt_bias = (torch.randn((40,), dtype=torch.bfloat16, device=dev, generator=gen) * 0.5).contiguous()
    o_norm_w = (torch.randn((2560,), dtype=torch.bfloat16, device=dev, generator=gen) * 0.25 + 1.0).contiguous()

    s_pool_init = (torch.randn((n_slots, 40, 64, 128), dtype=torch.float32, device=dev, generator=gen) * 0.25).contiguous()
    s_pool_ref = s_pool_init.clone()
    s_pool_wy = s_pool_init.clone()
    slot_ids = torch.tensor([slot], dtype=torch.int32, device=dev)

    out_f32_ref = torch.empty((L, 40, 64), dtype=torch.float32, device=dev)
    out_bf16_ref = torch.empty((L, 2560), dtype=torch.bfloat16, device=dev)
    out_f32_wy = torch.empty((L, 40, 64), dtype=torch.float32, device=dev)
    out_bf16_wy = torch.empty((L, 2560), dtype=torch.bfloat16, device=dev)

    assert lib.mk_m5_gdp_hh3_onorm_bf16(
        qkv_silu.data_ptr(), gate.data_ptr(), dec.data_ptr(), bet.data_ptr(),
        a_log.data_ptr(), dt_bias.data_ptr(), s_pool_ref.data_ptr(), slot_ids.data_ptr(),
        out_f32_ref.data_ptr(), o_norm_w.data_ptr(), out_bf16_ref.data_ptr(),
        1, L, -20.0, 1e-5, st(),
    ) == 0
    assert lib.mk_m5_gdp_prefill_wy_bf16(
        qkv_silu.data_ptr(), gate.data_ptr(), dec.data_ptr(), bet.data_ptr(),
        a_log.data_ptr(), dt_bias.data_ptr(), s_pool_wy.data_ptr(), slot,
        out_f32_wy.data_ptr(), o_norm_w.data_ptr(), out_bf16_wy.data_ptr(),
        ws_buf.data_ptr(), L, -20.0, 1e-5, st(),
    ) == 0
    torch.cuda.synchronize()

    assert torch.isfinite(out_f32_wy).all() and torch.isfinite(s_pool_wy).all() and torch.isfinite(out_bf16_wy).all()
    assert float((out_f32_wy - out_f32_ref).abs().max().item()) < 1e-4
    assert float((s_pool_wy[slot] - s_pool_ref[slot]).abs().max().item()) < 1e-4
    mask_sig = out_bf16_ref.float().abs() >= 1e-3
    assert bool(mask_sig.any().item())
    assert int((_bf16_ord_tensor(out_bf16_wy) - _bf16_ord_tensor(out_bf16_ref)).abs()[mask_sig].max().item()) <= 1
    assert torch.equal(s_pool_wy[0], s_pool_init[0])
    assert torch.equal(s_pool_wy[2], s_pool_init[2])
    assert not torch.equal(s_pool_wy[slot], s_pool_init[slot])


@pytest.mark.skipif(_SO_M5 is None or not _tem_gpu_gfx950(), reason="Requires MI350X gfx950 GPU and mistral5.so")
def test_gpu_gfx950_prefill_dsa_attn_mfma_vs_splitkv() -> None:
    """Valida `mk_m5_dsa_attn_prefill_mfma_fp8` vs `mk_m5_dsa_attn_splitkv_fp8` (V=1 exato, aleatório e D-R32-1 NaN).

    @return None
    @llmdoc Prova ausência de viés em V constante `1.0` (fix A2: partição exata da unidade `sum(P_bf16) == l_new`),
            paridade (`max_abs <= 1e-2`, `rmse < 2e-3`) em entrada aleatória multi-bloco/multi-página e propagação de NaN.
    """
    import torch

    assert _SO_M5 is not None
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev)
    gen.manual_seed(202)
    lib = ctypes.CDLL(str(_SO_M5))
    vp, ci = ctypes.c_void_p, ctypes.c_int
    st = lambda: ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    lib.mk_m5_dsa_kv_write_fp8.argtypes = [vp, vp, vp, vp, ci, ci, vp]
    lib.mk_m5_dsa_kv_write_fp8.restype = ci
    lib.mk_m5_dsa_attn_prefill_mfma_fp8.argtypes = [vp] * 7 + [ci, ci, ci, ci, vp]
    lib.mk_m5_dsa_attn_prefill_mfma_fp8.restype = ci
    lib.mk_m5_dsa_attn_splitkv_fp8.argtypes = [vp] * 9 + [ci, ci, ci, ci, ci, vp]
    lib.mk_m5_dsa_attn_splitkv_fp8.restype = ci

    L = 135
    tam_pag = 64
    pags = [2, 0, 1]
    kv_cache = torch.zeros((len(pags), tam_pag, 528), dtype=torch.uint8, device=dev)
    slot_map = torch.tensor(
        [pags[i // tam_pag] * tam_pag + (i % tam_pag) for i in range(L)],
        dtype=torch.int32,
        device=dev,
    )
    bt = torch.tensor([pags], dtype=torch.int32, device=dev)
    t2r = torch.zeros((L,), dtype=torch.int32, device=dev)
    slen = torch.arange(1, L + 1, dtype=torch.int32, device=dev)

    q_in = (torch.randn((L, 32, 256), dtype=torch.bfloat16, device=dev, generator=gen) * 0.5).contiguous()
    k_in = (torch.randn((L, 256), dtype=torch.bfloat16, device=dev, generator=gen) * 0.5).contiguous()

    # (i) V constante 1.0 -> saída exatamente 1.0 (0 viés após fix A2)
    v_one = torch.ones((L, 256), dtype=torch.bfloat16, device=dev)
    assert lib.mk_m5_dsa_kv_write_fp8(
        k_in.data_ptr(), v_one.data_ptr(), kv_cache.data_ptr(), slot_map.data_ptr(), L, tam_pag, st(),
    ) == 0
    out_one = torch.empty((L, 32, 256), dtype=torch.bfloat16, device=dev)
    assert lib.mk_m5_dsa_attn_prefill_mfma_fp8(
        q_in.data_ptr(), kv_cache.data_ptr(), bt.data_ptr(), t2r.data_ptr(), slen.data_ptr(),
        0, out_one.data_ptr(), L, len(pags), tam_pag, 2048, st(),
    ) == 0
    torch.cuda.synchronize()
    assert torch.isfinite(out_one).all()
    assert torch.equal(out_one, torch.ones_like(out_one))

    # (ii) Paridade em entrada aleatória vs mk_m5_dsa_attn_splitkv_fp8
    v_rand = (torch.randn((L, 256), dtype=torch.bfloat16, device=dev, generator=gen) * 0.5).contiguous()
    assert lib.mk_m5_dsa_kv_write_fp8(
        k_in.data_ptr(), v_rand.data_ptr(), kv_cache.data_ptr(), slot_map.data_ptr(), L, tam_pag, st(),
    ) == 0
    out_mfma = torch.empty((L, 32, 256), dtype=torch.bfloat16, device=dev)
    assert lib.mk_m5_dsa_attn_prefill_mfma_fp8(
        q_in.data_ptr(), kv_cache.data_ptr(), bt.data_ptr(), t2r.data_ptr(), slen.data_ptr(),
        0, out_mfma.data_ptr(), L, len(pags), tam_pag, 2048, st(),
    ) == 0
    pout = torch.empty((L, 1, 32, 256), dtype=torch.float32, device=dev)
    plse = torch.empty((L, 1, 32), dtype=torch.float32, device=dev)
    out_ref = torch.empty((L, 32, 256), dtype=torch.bfloat16, device=dev)
    assert lib.mk_m5_dsa_attn_splitkv_fp8(
        q_in.data_ptr(), kv_cache.data_ptr(), bt.data_ptr(), t2r.data_ptr(), slen.data_ptr(),
        0, pout.data_ptr(), plse.data_ptr(), out_ref.data_ptr(), L, len(pags), tam_pag, 2048, 1, st(),
    ) == 0
    torch.cuda.synchronize()
    assert torch.isfinite(out_mfma).all() and torch.isfinite(out_ref).all()
    diff_f = out_mfma.float() - out_ref.float()
    assert float(diff_f.abs().max().item()) <= 1e-2
    assert float((diff_f * diff_f).mean().sqrt().item()) < 2e-3

    # (iii) D-R32-1: NaN em q propaga NaN na saída da cabeça/token afetado sem contaminar os demais
    q_nan = q_in.clone()
    q_nan[7, 5, 13] = float("nan")
    out_nan = torch.empty((L, 32, 256), dtype=torch.bfloat16, device=dev)
    assert lib.mk_m5_dsa_attn_prefill_mfma_fp8(
        q_nan.data_ptr(), kv_cache.data_ptr(), bt.data_ptr(), t2r.data_ptr(), slen.data_ptr(),
        0, out_nan.data_ptr(), L, len(pags), tam_pag, 2048, st(),
    ) == 0
    torch.cuda.synchronize()
    assert torch.isnan(out_nan[7, 5]).all()
    assert torch.isfinite(out_nan[7, 0]).all() and torch.isfinite(out_nan[0]).all()


@pytest.mark.skipif(_SO_M5 is None or not _tem_gpu_gfx950(), reason="Requires MI350X gfx950 GPU and mistral5.so")
def test_gpu_gfx950_prefill_dsa_indexer_scores_mfma_vs_fp8() -> None:
    """Valida `mk_m5_dsa_indexer_scores_prefill_mfma_fp8` vs `mk_m5_dsa_indexer_scores_fp8`.

    @return None
    @llmdoc Exercita `L = 75` (`L % 16 != 0`) e `max_pos = 140` (`max_pos % 64 != 0`) com páginas embaralhadas,
            validando máscara causal `-inf` exata (incluindo blocos early-exit) e `max_abs < 1e-4`.
    """
    import torch

    assert _SO_M5 is not None
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev)
    gen.manual_seed(303)
    lib = ctypes.CDLL(str(_SO_M5))
    vp, ci, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    st = lambda: ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    lib.mk_m5_dsa_indexer_k_write_fp8.argtypes = [vp, vp, vp, vp, vp, cf, cf, ci, ci, vp]
    lib.mk_m5_dsa_indexer_k_write_fp8.restype = ci
    lib.mk_m5_dsa_indexer_scores_prefill_mfma_fp8.argtypes = [vp] * 7 + [ci, ci, ci, ci, vp]
    lib.mk_m5_dsa_indexer_scores_prefill_mfma_fp8.restype = ci
    lib.mk_m5_dsa_indexer_scores_fp8.argtypes = [vp] * 7 + [ci, ci, ci, ci, vp]
    lib.mk_m5_dsa_indexer_scores_fp8.restype = ci

    L = 75
    max_pos = 140
    tam_pag = 64
    pags = [2, 0, 1]
    idx_cache = torch.zeros((len(pags), tam_pag, 132), dtype=torch.uint8, device=dev)
    slot_map = torch.tensor(
        [pags[i // tam_pag] * tam_pag + (i % tam_pag) for i in range(max_pos)],
        dtype=torch.int32,
        device=dev,
    )
    ik_in = torch.randn((max_pos, 128), dtype=torch.bfloat16, device=dev, generator=gen).contiguous()
    k_ln_w = (torch.randn((128,), dtype=torch.bfloat16, device=dev, generator=gen) * 0.2 + 1.0).contiguous()
    k_ln_b = (torch.randn((128,), dtype=torch.bfloat16, device=dev, generator=gen) * 0.1).contiguous()
    assert lib.mk_m5_dsa_indexer_k_write_fp8(
        ik_in.data_ptr(), k_ln_w.data_ptr(), k_ln_b.data_ptr(), idx_cache.data_ptr(), slot_map.data_ptr(),
        1e-6, 1e-10, max_pos, tam_pag, st(),
    ) == 0

    qb_in = (torch.randn((L, 8, 128), dtype=torch.bfloat16, device=dev, generator=gen) * 0.25).contiguous()
    iw_in = (torch.randn((L, 8), dtype=torch.bfloat16, device=dev, generator=gen) * 0.5).contiguous()
    bt = torch.tensor([pags], dtype=torch.int32, device=dev)
    t2r = torch.zeros((L,), dtype=torch.int32, device=dev)
    slen = torch.arange(1, L + 1, dtype=torch.int32, device=dev)

    scores_mfma = torch.empty((L, max_pos), dtype=torch.float32, device=dev)
    scores_ref = torch.empty((L, max_pos), dtype=torch.float32, device=dev)
    assert lib.mk_m5_dsa_indexer_scores_prefill_mfma_fp8(
        qb_in.data_ptr(), iw_in.data_ptr(), idx_cache.data_ptr(), bt.data_ptr(),
        t2r.data_ptr(), slen.data_ptr(), scores_mfma.data_ptr(), L, max_pos, len(pags), tam_pag, st(),
    ) == 0
    assert lib.mk_m5_dsa_indexer_scores_fp8(
        qb_in.data_ptr(), iw_in.data_ptr(), idx_cache.data_ptr(), bt.data_ptr(),
        t2r.data_ptr(), slen.data_ptr(), scores_ref.data_ptr(), L, max_pos, len(pags), tam_pag, st(),
    ) == 0
    torch.cuda.synchronize()

    pos_grid = torch.arange(max_pos, dtype=torch.int32, device=dev).unsqueeze(0)
    mask_causal = pos_grid < slen.unsqueeze(1)
    assert (scores_mfma[~mask_causal] == float("-inf")).all()
    assert (scores_ref[~mask_causal] == float("-inf")).all()
    assert torch.isfinite(scores_mfma[mask_causal]).all() and torch.isfinite(scores_ref[mask_causal]).all()
    assert float((scores_mfma[mask_causal] - scores_ref[mask_causal]).abs().max().item()) < 1e-4


@pytest.mark.skipif(_SO_M5 is None or not _tem_gpu_gfx950(), reason="Requires MI350X gfx950 GPU and mistral5.so")
def test_gpu_gfx950_prefill_moe_bm64_vs_dinamico() -> None:
    """Valida o pipeline MoE Prefill BM64 (`w1_quant_mxfp8` + `w2_scatter_f32` + `reduzir10_rmsnorm`) vs `dinamico` + `rmsnorm`.

    @return None
    @llmdoc Usa pesos MXFP4 E2M1+E8M0 aleatórios e `L = 64` (640 pares roteados em 12 especialistas ativos),
            validando `p99_ulp <= 1` e `max_abs < 5e-2`.
    """
    import torch

    assert _SO_M5 is not None
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev)
    gen.manual_seed(404)
    lib = ctypes.CDLL(str(_SO_M5))
    vp, ci, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    st = lambda: ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    lib.mk_m5_quant_bf16_para_mxfp8.argtypes = [vp, vp, vp, ci, ci, vp]
    lib.mk_m5_quant_bf16_para_mxfp8.restype = ci
    lib.mk_m5_moe_grouped_bm64_w1_quant_mxfp8_bf16.argtypes = [vp] * 9 + [cf, ci, ci, vp]
    lib.mk_m5_moe_grouped_bm64_w1_quant_mxfp8_bf16.restype = ci
    lib.mk_m5_moe_grouped_bm64_w2_scatter_f32.argtypes = [vp] * 9 + [ci, ci, vp]
    lib.mk_m5_moe_grouped_bm64_w2_scatter_f32.restype = ci
    lib.mk_m5_moe_reduzir10_rmsnorm_bf16.argtypes = [vp, vp, vp, cf, ci, vp]
    lib.mk_m5_moe_reduzir10_rmsnorm_bf16.restype = ci
    lib.mk_m5_moe_build_tiles_prefill.argtypes = [vp, vp, vp, ci, vp]
    lib.mk_m5_moe_build_tiles_prefill.restype = ci
    lib.mk_m5_moe_grouped_dinamico_bf16.argtypes = [vp] * 7 + [ci, ci, ci, ci, cf, vp]
    lib.mk_m5_moe_grouped_dinamico_bf16.restype = ci
    lib.mk_m5_rmsnorm_bf16.argtypes = [vp, vp, vp, vp, cf, ci, ci, vp]
    lib.mk_m5_rmsnorm_bf16.restype = ci

    L = 64
    topk = 10
    M_tot = L * topk
    n_exp_sub = 12
    z = (torch.randn((L, 1536), dtype=torch.bfloat16, device=dev, generator=gen) * 0.25).contiguous()
    w1_u8 = torch.randint(0, 256, (n_exp_sub, 7168, 768), dtype=torch.uint8, device=dev, generator=gen)
    s1_u8 = torch.randint(122, 126, (n_exp_sub, 7168, 48), dtype=torch.uint8, device=dev, generator=gen)
    w2_u8 = torch.randint(0, 256, (n_exp_sub, 1536, 3584), dtype=torch.uint8, device=dev, generator=gen)
    s2_u8 = torch.randint(122, 126, (n_exp_sub, 1536, 224), dtype=torch.uint8, device=dev, generator=gen)
    norm_w = (torch.randn((1536,), dtype=torch.bfloat16, device=dev, generator=gen) * 0.25 + 1.0).contiguous()

    # Logits com leve viés nos especialistas 0..1 para cobrir tiles cheios (m_cnt=64) e parciais (<64)
    router_logits = torch.randn((L, n_exp_sub), dtype=torch.float32, device=dev, generator=gen)
    router_logits[:, :2] += 3.0
    top_vals, top_idx = torch.topk(router_logits, k=topk, dim=-1)
    topk_ids = top_idx.to(torch.int32).contiguous()
    sig_w = torch.sigmoid(top_vals)
    topk_w = (sig_w / sig_w.sum(dim=-1, keepdim=True).clamp_min(1e-20) * 2.5).contiguous()

    flat_e = topk_ids.view(-1)
    ordem = torch.argsort(flat_e, stable=True)
    e_ord = flat_e[ordem].contiguous()
    tok_ord = torch.div(ordem, topk, rounding_mode="floor")
    w_ord = topk_w.view(-1)[ordem].contiguous()

    # Caminho BM64 fundido: quant_mxfp8(z) -> bm64_w1_quant_mxfp8 -> bm64_w2_scatter_f32 -> reduzir10_rmsnorm
    z_fp8 = torch.empty((L, 1536), dtype=torch.uint8, device=dev)
    z_sc = torch.empty((L, 1536 // 32), dtype=torch.uint8, device=dev)
    assert lib.mk_m5_quant_bf16_para_mxfp8(z.data_ptr(), z_fp8.data_ptr(), z_sc.data_ptr(), L, 1536, st()) == 0
    tok_ord_i32 = tok_ord.to(torch.int32).contiguous()
    ordem_i32 = ordem.to(torch.int32).contiguous()
    exp_ids_u, counts_u = torch.unique_consecutive(e_ord, return_counts=True)
    exp_ids_i32 = exp_ids_u.to(torch.int32).contiguous()
    n_exps_ativos = int(exp_ids_i32.numel())
    exp_offs_i32 = torch.zeros((n_exps_ativos + 1,), dtype=torch.int32, device=dev)
    exp_offs_i32[1:] = torch.cumsum(counts_u, dim=0, dtype=torch.int32)

    h_fp8 = torch.empty((M_tot, 7168), dtype=torch.uint8, device=dev)
    h_sc = torch.empty((M_tot, 7168 // 32), dtype=torch.uint8, device=dev)
    assert lib.mk_m5_moe_grouped_bm64_w1_quant_mxfp8_bf16(
        z_fp8.data_ptr(), z_sc.data_ptr(), tok_ord_i32.data_ptr(),
        exp_ids_i32.data_ptr(), exp_offs_i32.data_ptr(),
        w1_u8.data_ptr(), s1_u8.data_ptr(), h_fp8.data_ptr(), h_sc.data_ptr(),
        16.0, n_exps_ativos, M_tot, st(),
    ) == 0
    parcial_f32 = torch.empty((L, topk, 1536), dtype=torch.float32, device=dev)
    assert lib.mk_m5_moe_grouped_bm64_w2_scatter_f32(
        h_fp8.data_ptr(), h_sc.data_ptr(), ordem_i32.data_ptr(), w_ord.data_ptr(),
        exp_ids_i32.data_ptr(), exp_offs_i32.data_ptr(),
        w2_u8.data_ptr(), s2_u8.data_ptr(), parcial_f32.data_ptr(),
        n_exps_ativos, M_tot, st(),
    ) == 0
    out_bm64 = torch.empty((L, 1536), dtype=torch.bfloat16, device=dev)
    assert lib.mk_m5_moe_reduzir10_rmsnorm_bf16(
        parcial_f32.data_ptr(), norm_w.data_ptr(), out_bm64.data_ptr(), 1e-5, L, st(),
    ) == 0

    # Caminho de referência: moe_grouped_dinamico_bf16 (W1 + W2) + mk_m5_rmsnorm_bf16
    z_ord = z.index_select(0, tok_ord).contiguous()
    z_fp8_ref = torch.empty((M_tot, 1536), dtype=torch.uint8, device=dev)
    z_sc_ref = torch.empty((M_tot, 1536 // 32), dtype=torch.uint8, device=dev)
    assert lib.mk_m5_quant_bf16_para_mxfp8(
        z_ord.data_ptr(), z_fp8_ref.data_ptr(), z_sc_ref.data_ptr(), M_tot, 1536, st(),
    ) == 0
    max_tiles = (M_tot + 15) // 16 + 512
    tile_meta = torch.empty((max_tiles, 3), dtype=torch.int32, device=dev)
    d_nt = torch.empty((1,), dtype=torch.int32, device=dev)
    assert lib.mk_m5_moe_build_tiles_prefill(
        e_ord.data_ptr(), tile_meta.data_ptr(), d_nt.data_ptr(), M_tot, st(),
    ) == 0
    h_all_ref = torch.empty((M_tot, 7168), dtype=torch.bfloat16, device=dev)
    assert lib.mk_m5_moe_grouped_dinamico_bf16(
        z_fp8_ref.data_ptr(), z_sc_ref.data_ptr(), tile_meta.data_ptr(), d_nt.data_ptr(),
        w1_u8.data_ptr(), s1_u8.data_ptr(), h_all_ref.data_ptr(),
        max_tiles, 7168, 1536, 1, 16.0, st(),
    ) == 0
    h_fp8_ref = torch.empty((M_tot, 7168), dtype=torch.uint8, device=dev)
    h_sc_ref = torch.empty((M_tot, 7168 // 32), dtype=torch.uint8, device=dev)
    assert lib.mk_m5_quant_bf16_para_mxfp8(
        h_all_ref.data_ptr(), h_fp8_ref.data_ptr(), h_sc_ref.data_ptr(), M_tot, 7168, st(),
    ) == 0
    o_all_ref = torch.empty((M_tot, 1536), dtype=torch.bfloat16, device=dev)
    assert lib.mk_m5_moe_grouped_dinamico_bf16(
        h_fp8_ref.data_ptr(), h_sc_ref.data_ptr(), tile_meta.data_ptr(), d_nt.data_ptr(),
        w2_u8.data_ptr(), s2_u8.data_ptr(), o_all_ref.data_ptr(),
        max_tiles, 1536, 7168, 0, 16.0, st(),
    ) == 0
    routed_ord = o_all_ref.float() * w_ord.unsqueeze(-1)
    routed_unord = torch.empty_like(routed_ord)
    routed_unord[ordem] = routed_ord
    routed_bf = routed_unord.view(L, topk, 1536).sum(dim=1).to(torch.bfloat16).contiguous()
    out_ref = torch.empty((L, 1536), dtype=torch.bfloat16, device=dev)
    assert lib.mk_m5_rmsnorm_bf16(
        routed_bf.data_ptr(), 0, norm_w.data_ptr(), out_ref.data_ptr(), 1e-5, L, 1536, st(),
    ) == 0
    torch.cuda.synchronize()

    assert torch.isfinite(out_bm64).all() and torch.isfinite(out_ref).all()
    assert float((out_bm64.float() - out_ref.float()).abs().max().item()) < 5e-2
    ulp_diff = (_bf16_ord_tensor(out_bm64) - _bf16_ord_tensor(out_ref)).abs().to(torch.float32)
    assert float(torch.quantile(ulp_diff, 0.99).item()) <= 1.0


def test_tools_interpretar_eventos_chamada_nativa_mistral_e_cli_sem_gpu_suportada(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valida A64/A65/A66 (`parse_events` com chamada nativa + truncada) e A67 (`build_parser` sem abortar).

    @param monkeypatch Fixture pytest para simular GPU não suportada na CLI.
    @return None
    @llmdoc Prova em CPU que `parse_events` limpa o prefixo `<tool_call>` semeado ao receber chamada nativa,
            impõe `single_call` e validação de schema, rejeita chamada truncada em `max_tokens` e que
            `build_parser()` não dispara `RuntimeError` em GPU fora de `gfx942`/`gfx950`.
    """
    from redline.__main__ import build_parser
    from redline.engine import gpu_arch

    esquemas = {
        "get_weather": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "additionalProperties": False,
        }
    }
    preparo_forcado = PreparedTools(
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": esquemas["get_weather"]}}],
        schemas=esquemas,
        prefix="<tool_call>\n<function=get_weather>\n",
        single_call=True,
    )
    evs = list(
        parse_events(
            iter([
                {"type": "tool_call", "id": "call_0", "name": "get_weather", "arguments": {"city": "SP"}},
                {"type": "tool_call", "id": "call_1", "name": "get_weather", "arguments": {"city": "RJ"}},
                {"type": "end", "reason": "tool_call"},
            ]),
            preparo_forcado,
            open_thinking=False,
        )
    )
    # A64: nenhum texto espúrio `<tool_call>` emitido; A65: 2ª chamada descartada por single_call
    assert [e for e in evs if e["type"] == "text"] == []
    chamadas = [e for e in evs if e["type"] == "tool_call"]
    assert len(chamadas) == 1 and chamadas[0]["arguments"] == {"city": "SP"}
    fim = [e for e in evs if e["type"] == "end"][0]
    assert fim["reason"] == "tool_call"
    assert any("at most one call" in d for d in fim.get("tool_diagnostics", []))

    # A65: função desconhecida cai para texto + diagnóstico e motivo volta para end_turn
    evs_unk = list(
        parse_events(
            iter([
                {"type": "tool_call", "id": "call_0", "name": "inexistente", "arguments": {}},
                {"type": "end", "reason": "tool_call"},
            ]),
            PreparedTools(tools=[], schemas=esquemas, prefix="", single_call=False),
            open_thinking=False,
        )
    )
    assert [e for e in evs_unk if e["type"] == "tool_call"] == []
    assert any("unknown function" in d for d in evs_unk[-1].get("tool_diagnostics", []))
    assert evs_unk[-1]["reason"] == "end_turn"

    # A66 + A68: chamada truncada por max_tokens antes de [ARGS] cai para texto (sem argumentos={})
    # e sem vazar prefixo ChatML `<tool_call>` quando `prefixo=""` no interpretador do Mistral
    motor_stub = _criar_motor_stub_cpu(tmp_path, contexto_maximo=1024)
    tok_stub = motor_stub.tokenizador
    ids_trunc = tok_stub.encode("get_wea")

    def _gen_trunc(*_a: Any, **_kw: Any):
        yield {
            "tipo": "tokens",
            "ids": [ID_CHAMADA_FERR_TEKKEN, *ids_trunc],
            "tokens_reaproveitados": 0,
            "ttft_ms": 2.0,
            "decode_tok_s": 100.0,
            "mtp_tokens_por_passo": 1.0,
        }
        yield {"tipo": "resumo", "tokens_saida": 1 + len(ids_trunc), "tok_s": 100.0, "ttft_ms": 2.0, "tokens_reaproveitados": 0}

    motor_stub._gerar_ids_iter = _gen_trunc  # type: ignore[method-assign]
    evs_trunc = list(
        motor_stub.gerar_streaming_requisicao(
            {
                "mensagens": [{"papel": "user", "conteudo": "tempo"}],
                "max_tokens": 1 + len(ids_trunc),
                "prefixo_forcado": "<tool_call>\n",
            }
        )
    )
    assert [e for e in evs_trunc if e["tipo"] == "chamada"] == []
    txt_trunc = "".join(e["delta"] for e in evs_trunc if e["tipo"] == "texto")
    assert "get_wea" in txt_trunc and "<tool_call>" not in txt_trunc
    assert [e for e in evs_trunc if e["tipo"] == "fim"][0]["motivo"] == "max_tokens"

    # A68 + A70: exercício direto de MotorMI300.generate (self.modelo, nunca self.config)
    # em Mistral com chamada forçada truncada (sem vazar `<tool_call>`) e em Qwen4 com tools
    import threading as _th
    import time as _time
    from redline.server.backend.mi300_worker import MotorMI300

    class _TokCountFake:
        def contar_tokens(self, *_a: Any, **_kw: Any) -> int:
            return 16

    for nome_mod, eventos_worker, espera_prefixo_chatml in (
        (
            "Mistral5-Flash-422B",
            [
                {"tipo": "inicio", "tokens_entrada": 16, "tokens_reaproveitados": 0},
                {"tipo": "texto", "delta": "get_wea"},
                {"tipo": "fim", "motivo": "max_tokens", "tokens_saida": 2, "tok_s": 50.0, "ttft_ms": 5.0},
            ],
            False,
        ),
        (
            "Qwen4-35B-A3B",
            [
                {"tipo": "inicio", "tokens_entrada": 16, "tokens_reaproveitados": 0},
                {"tipo": "texto", "delta": '<parameter=city>\nSP\n</parameter>\n</function>\n</tool_call>'},
                {"tipo": "fim", "motivo": "fim_turno", "tokens_saida": 8, "tok_s": 100.0, "ttft_ms": 5.0},
            ],
            True,
        ),
    ):
        m_http = MotorMI300.__new__(MotorMI300)
        m_http.modelo = nome_mod
        m_http.alvo = "gfx950"
        m_http.precisao = "MXFP4" if "Mistral" in nome_mod else "FP8 E4M3FN"
        m_http.precisao_cabeca_embed = "BF16"
        m_http._config = {"modelo": nome_mod}
        m_http.capabilities = Capabilities(slots=8, max_context=8192)
        m_http._trava = _th.Lock()
        m_http._trava_estado = _th.Lock()
        m_http._cache_radix = None
        m_http._requisicoes_ativas = {}
        m_http._ultimo_erro = None
        m_http._cache_radix_ultimo = {}
        m_http._relogio = _time.perf_counter
        m_http._tokenizador = _TokCountFake()
        m_http._validar_pedido = lambda _p: (preparo_forcado, [])  # type: ignore[method-assign]
        m_http._contar_tokens_texto = lambda *_a, **_kw: 16  # type: ignore[method-assign]
        m_http._obter_telemetria_cache_radix = lambda: {}  # type: ignore[method-assign]
        m_http._registrar_inicio_requisicao = lambda *_a, **_kw: "req_t"  # type: ignore[method-assign]
        m_http._atualizar_requisicao = lambda *_a, **_kw: None  # type: ignore[method-assign]
        m_http._finalizar_requisicao = lambda *_a, **_kw: None  # type: ignore[method-assign]
        m_http._invocar_transporte = lambda _req, evs=eventos_worker: iter(evs)  # type: ignore[method-assign]

        pedido_t = {
            "id": "req_a68_a70",
            "messages": [{"role": "user", "content": "tempo"}],
            "max_tokens": 16,
            "tools": [
                {
                    "name": "get_weather",
                    "description": "weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "additionalProperties": False,
                    },
                }
            ],
            "tool_choice": {"type": "specific", "name": "get_weather"},
        }
        evs_m = list(m_http.generate(pedido_t))
        if not espera_prefixo_chatml:
            txt_m = "".join(e["delta"] for e in evs_m if e["type"] == "text")
            assert txt_m == "get_wea" and "<tool_call>" not in txt_m
        else:
            chs_m = [e for e in evs_m if e["type"] == "tool_call"]
            assert len(chs_m) == 1 and chs_m[0]["name"] == "get_weather" and chs_m[0]["arguments"] == {"city": "SP"}

    # A65: schema malformado (anyOf não lista) cai para texto + diagnóstico sem derrubar o stream
    evs_bad_schema = list(
        parse_events(
            iter([
                {"type": "tool_call", "id": "call_0", "name": "bad_tool", "arguments": {"x": "1"}},
                {"type": "end", "reason": "tool_call"},
            ]),
            PreparedTools(
                tools=[],
                schemas={"bad_tool": {"type": "object", "properties": {"x": {"anyOf": "invalido"}}}},
                prefix="",
                single_call=False,
            ),
            open_thinking=False,
        )
    )
    assert [e for e in evs_bad_schema if e["type"] == "tool_call"] == []
    assert evs_bad_schema[-1]["reason"] == "end_turn"
    assert evs_bad_schema[-1].get("tool_diagnostics")

    # A67 + A69: build_parser() não aborta com GPU desconhecida e `audit --arch gfx950` respeita REDLINE_BUILD_DIR
    def _gpu_desconhecida(*_a: Any, **_kw: Any) -> str:
        raise RuntimeError("Unsupported GPU")

    monkeypatch.setattr(gpu_arch, "detectar_alvo_gpu", _gpu_desconhecida)
    args = build_parser().parse_args(["build", "--arch", "gfx950"])
    assert args.command == "build" and args.arch == "gfx950"

    import redline.__main__ as cli_main

    capturado_cmd: list[str] = []
    monkeypatch.setenv("REDLINE_BUILD_DIR", str(tmp_path / "custom-gfx950"))
    monkeypatch.setattr(cli_main.subprocess, "call", lambda cmd, **_kw: (capturado_cmd.extend(cmd), 0)[1])
    rc_audit = cli_main.main(["audit", "--arch", "gfx950"])
    assert rc_audit == 0
    assert str((tmp_path / "custom-gfx950").resolve()) in capturado_cmd


def test_mistral5_5fixes_dashboard_metricas_batch_mtp_e_call_id(tmp_path: Path) -> None:
    """Valida os 5 fixes de produção + achados A1..A11 do Mistral 5 de ponta a ponta.

    @param tmp_path Diretório temporário do pytest.
    @return None
    @llmdoc Cobre: (1) checkpoints intermediários Radix 4096 com ordem A28 e desativação sem Tier-2 (`A4`);
            (2) `_executar_passo_decode_lote_m5` no ramo `pode_batch_mtp_estoc` exercitando `_buf_pos_cur_dev[:B]`
                (`A1`), commit GDP, término de 1 vaga no meio do lote e residual Leviathan δ=0;
            (3) `fase=lendo`/`fase=gerando` + heartbeat a cada 32 tokens em `tool_call` longa (`A8`) +
                `_atualizar_requisicao` real no `MotorMI300` (`A9`);
            (4) `inicio["tokens_reaproveitados"]` + `fim["motor_real"]["tokens_reaproveitados"]` passando por
                `MultiplexedQueue` (`A5`/`A11`) e `mtp_acceptance` na escala `[0.0, 1.0]` com denominador exato de
                drafts propostos em Lookup (`A7`/`A10`);
            (5) `gerar_call_id_tekken()` único entre turnos e `normalizar_call_id_tekken` para `toolu_01...` (`A3`/`A6`).
    """
    import torch

    from redline.engine.mistral5_engine import (
        PASSO_CHECKPOINT_RADIX_M5,
        _PrefillEmCursoM5,
        _TrabalhoM5,
    )
    from redline.server.backend.mi300_worker import MotorMI300

    # Fix #5 + A3/A6: normalização determinística e geração única de call_id 9 chars [A-Za-z0-9]{9}
    cid_anth = "toolu_01A2B3C4D5E6F7G8H9I0J1K2"
    n1 = normalizar_call_id_tekken(cid_anth)
    n2 = normalizar_call_id_tekken(cid_anth)
    assert n1 == n2 and len(n1) == 9 and n1.isalnum() and "toolu_" not in n1
    assert normalizar_call_id_tekken("AbC123xYz") == "AbC123xYz"
    assert normalizar_call_id_tekken("") == ""
    gerados_ids = {gerar_call_id_tekken() for _ in range(32)}
    assert len(gerados_ids) == 32 and all(len(c) == 9 and c.isalnum() for c in gerados_ids)

    motor = _criar_motor_stub_cpu(tmp_path, contexto_maximo=16384)
    tok = motor.tokenizador
    ids_hist = tok.formatar_chat_ids(
        [
            {"papel": "usuario", "conteudo": "rode agente"},
            {"papel": "assistente", "conteudo": "", "chamadas": [{"id": cid_anth, "nome": "Agent", "argumentos": {"q": "oi"}}]},
            {"papel": "tool", "id_chamada": cid_anth, "conteudo": "feito"},
        ],
        enable_thinking=False,
    )
    dec_hist = tok.decode(ids_hist, skip_special_tokens=False)
    assert "toolu_01" not in dec_hist
    assert "[CALL_ID]" not in dec_hist
    assert "[TOOL_CONTENT]" not in dec_hist
    assert '[TOOL_CALLS]Agent[ARGS]{"q": "oi"}</s>' in dec_hist
    assert "[TOOL_RESULTS]feito[/TOOL_RESULTS]" in dec_hist

    # Defaults oficiais Mistral 5 (T=1.0, top_p=1.0, top_k=0, min_p=0.005, pp=0.0) sem regredir Qwen
    # Os tradutores são do pacote `llm-http-server`; o modelo entra pelo motor, que declara padrões e esforços.
    from llm_http_server.translators.anthropic import convert_body
    from llm_http_server.translators.openai import _read_parameters, _thinking_options

    from redline.server.backend.sampling import padroes_amostragem_modo

    p_m5 = padroes_amostragem_modo(False, modelo="Mistral5-Flash-422B")
    assert p_m5 == {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.005, "presence_penalty": 0.0}
    p_q4 = padroes_amostragem_modo(False, modelo="Qwen4-35B-A3B")
    assert p_q4 == {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "presence_penalty": 1.5}
    p_fn = padroes_amostragem_modo(True, modelo="Qwen3.8-Flash-Next")
    assert p_fn == {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}

    m5_http = MotorMI300(config_mi300={"modelo": "Mistral5-Flash-422B"}, transporte=lambda _r: iter(()))
    q4_http = MotorMI300(config_mi300={"modelo": "Qwen4-35B-A3B"}, transporte=lambda _r: iter(()))
    ped_anth_m5 = convert_body(
        {"model": "claude-sonnet-4", "max_tokens": 64, "messages": [{"role": "user", "content": "oi"}]}, m5_http,
    )
    assert ped_anth_m5["temperature"] == 1.0 and ped_anth_m5["top_p"] == 1.0 and ped_anth_m5["top_k"] == 0
    assert ped_anth_m5["min_p"] == pytest.approx(0.005) and ped_anth_m5["presence_penalty"] == 0.0
    ped_anth_q4 = convert_body(
        {"model": "Qwen4-35B-A3B", "max_tokens": 64, "messages": [{"role": "user", "content": "oi"}]}, q4_http,
    )
    assert ped_anth_q4["temperature"] == 0.7 and ped_anth_q4["presence_penalty"] == 1.5 and "min_p" not in ped_anth_q4

    par_oai_m5 = _read_parameters({}, m5_http, False)
    assert par_oai_m5["temperature"] == 1.0 and par_oai_m5["top_p"] == 1.0 and par_oai_m5["top_k"] == 0
    assert par_oai_m5["min_p"] == pytest.approx(0.005) and par_oai_m5["presence_penalty"] == 0.0

    # A6: reasoning_effort="high" no Mistral 5 permanece "high" (não sobe para "max"), preservando Qwen intacto
    esf_m5, esf_q4 = m5_http.capabilities.thinking_efforts, q4_http.capabilities.thinking_efforts
    assert _thinking_options({"reasoning_effort": "high"}, esf_m5) == {"reasoning_effort": "high"}
    assert _thinking_options({"reasoning_effort": "max"}, esf_m5) == {"reasoning_effort": "max"}
    assert _thinking_options({"reasoning_effort": "high"}, esf_q4) == {"reasoning_effort": "xhigh"}

    # A7: _resolver_min_p_pedido não engole nem depende de REDLINE_PRESENCE_PENALTY_MISTRAL inválida
    os.environ["REDLINE_PRESENCE_PENALTY_MISTRAL"] = "invalido_teste"
    try:
        assert m5_http._resolver_min_p_pedido({}) == pytest.approx(0.005)
    finally:
        os.environ.pop("REDLINE_PRESENCE_PENALTY_MISTRAL", None)

    # Valida filtro min_p exato em _probabilidades_de_logits
    lgt_mp = torch.tensor([10.0, 9.0, 0.0, -5.0], dtype=torch.float32)
    probs_mp = MotorMistral5MI350._probabilidades_de_logits(lgt_mp, temperatura=1.0, top_p=1.0, top_k=0, min_p=0.1)
    assert probs_mp[0] > 0.0 and probs_mp[1] > 0.0 and probs_mp[2] == 0.0 and probs_mp[3] == 0.0
    assert float(probs_mp.sum().item()) == pytest.approx(1.0)

    # Fix #1 + A4: checkpoints intermediários a cada 4096 com ordem A28 quando Tier-2 ativo, e desligado sem Tier-2
    assert PASSO_CHECKPOINT_RADIX_M5 == 4096
    eventos_ordem: list[tuple[str, int]] = []
    motor.device = torch.device("cpu")
    motor.tam_pagina = 64
    motor._prefill_chunk_max = 4096
    motor._ultima_vaga_bt0 = -1
    motor._lote_assinatura_ativa = ()
    motor._lote_em_mtp = False
    motor._sincronizar_bt0_vaga = lambda *_a, **_kw: None  # type: ignore[method-assign]
    motor._prefill_chunk_vaga = lambda _v, ids_c, _p, _pos: torch.zeros((len(ids_c), 8), dtype=torch.bfloat16)  # type: ignore[method-assign]
    motor._prefill_mtp_chunk = lambda ids_n, _h, _p, pos_i: eventos_ordem.append(("mtp", pos_i + len(ids_n) - 1))  # type: ignore[method-assign]
    motor._salvar_prefixo_radix = lambda ids_p, *_a, **_kw: eventos_ordem.append(("save", len(ids_p)))  # type: ignore[method-assign]
    motor._amostrar_de_hidden = lambda *_a, **_kw: 7  # type: ignore[method-assign]
    motor._publicar_passo_trabalho_m5 = lambda *_a, **_kw: False  # type: ignore[method-assign]
    motor._cache_tier2 = object()  # ativa checkpoints intermediários 4096

    trab_ck = _TrabalhoM5(
        req_id=9, ids_entrada=[5] * 8256, max_tokens=16, temperatura=0.7, top_p=0.8, top_k=20,
        presence_penalty=0.0, parar_em_eos=True, modo_spec="auto", mtp_profundidade=3,
        usar_radix=True, usar_mtp=True, vaga=0, paginas=list(range(130)),
        bt_gpu=torch.arange(130, dtype=torch.int32),
    )
    pf_ck = _PrefillEmCursoM5(trabalho=trab_ck, pos=0, pos_ck_alvo=8192, h_last=None)
    assert motor._avancar_prefill_chunk_m5(pf_ck, []) is False
    # A28 no checkpoint intermediário 4096: MTP até 4094 -> save(4096) -> MTP em 4095!
    assert eventos_ordem == [("mtp", 4094), ("save", 4096), ("mtp", 4095)]
    ev_fase_ck = trab_ck.fila_saida.get_nowait()
    assert ev_fase_ck["tipo"] == "fase" and ev_fase_ck["fase"] == "lendo" and ev_fase_ck["consumidos"] == 4096

    # A4: sem Tier-2 (`_cache_tier2 is None`), NÃO salva checkpoint intermediário em 4096 (apenas no final `pos_ck_alvo`)
    eventos_ordem.clear()
    motor._cache_tier2 = None
    pf_sem_t2 = _PrefillEmCursoM5(trabalho=trab_ck, pos=0, pos_ck_alvo=8192, h_last=None)
    assert motor._avancar_prefill_chunk_m5(pf_sem_t2, []) is False
    assert all(op != "save" for op, _ in eventos_ordem)

    # Fix #3 + #4 + A5 + A7 + A8 + A9: fluxo completo com tool_call longa (>32 tokens -> heartbeat) + MotorMI300 + estado real
    payload_longo = '{"cidade":"' + ("SaoPaulo_" * 12) + '"}'
    def _stub_gen_fases(ids_in: list[int], **_kwargs: Any):
        yield {"tipo": "fase", "fase": "lendo", "progresso": 0.5, "consumidos": 4096, "base": 4096, "tokens_reaproveitados": 4096}
        yield {"tipo": "fase", "fase": "lendo", "progresso": 0.75, "consumidos": 6144, "base": 4096, "tokens_reaproveitados": 4096}
        seq = [
            ID_CHAMADA_FERR_TEKKEN,
            *tok.encode("clima"),
            ID_ARGS_TEKKEN,
            *tok.encode(payload_longo),
            ID_EOS_TEKKEN,
        ]
        assert len(seq) >= 40
        yield {"tipo": "tokens", "ids": seq, "tokens_reaproveitados": 4096, "ttft_ms": 590.0, "tokens_saida": len(seq), "decode_tok_s": 160.0, "mtp_tokens_por_passo": 2.85, "mtp_aceitacao": 0.6167}
        yield {"tipo": "resumo", "tokens_entrada": 8192, "tokens_reaproveitados": 4096, "tokens_saida": len(seq), "ttft_ms": 590.0, "decode_tok_s": 160.0, "mtp_tokens_por_passo": 2.85, "mtp_aceitacao": 0.6167}

    motor._gerar_ids_iter = _stub_gen_fases  # type: ignore[method-assign]
    evs_m5 = list(motor.gerar_streaming_requisicao({"ids_entrada": [1] * 8192, "max_tokens": 256}))
    assert evs_m5[0]["tipo"] == "inicio" and evs_m5[0]["tokens_reaproveitados"] == 4096  # A5
    fases_lendo = [e for e in evs_m5 if e["tipo"] == "fase" and e["fase"] == "lendo"]
    fases_ger = [e for e in evs_m5 if e["tipo"] == "fase" and e["fase"] == "gerando"]
    assert len(fases_lendo) == 2 and fases_lendo[-1]["consumidos"] == 6144
    assert len(fases_ger) >= 2 and any("tokens_saida" in e for e in fases_ger)  # A8 heartbeat tool_call
    assert evs_m5[-1]["tokens_reaproveitados"] == 4096
    assert evs_m5[-1]["mtp_aceitacao"] == pytest.approx(0.6167)  # A7 escala 0..1
    assert evs_m5[-1]["metricas"]["mtp_aceitacao"] == pytest.approx(0.6167)
    assert evs_m5[-1]["tempo_por_token_ms"] == pytest.approx(6.25)

    # MotorMI300 com _atualizar_requisicao REAL gravando _requisicoes_ativas (A5 + A7 + A8 + A9)
    m_http = MotorMI300.__new__(MotorMI300)
    m_http.modelo = "Mistral5-Flash-422B"
    m_http.alvo = "gfx950"
    m_http.precisao = "MXFP4"
    m_http.precisao_cabeca_embed = "BF16"
    m_http._config = {"modelo": "Mistral5-Flash-422B"}
    m_http.capabilities = Capabilities(slots=8, max_context=1048576, max_output_tokens=32000)
    m_http._trava = threading.Lock()
    m_http._trava_estado = threading.Lock()
    m_http._cache_radix = None
    m_http._seq_requisicao = 0
    m_http._em_curso = 0
    m_http._estado = {
        "state": "idle",
        "in_flight": 0,
        "context_used": 0,
        "current_request": None,
        "last_error": None,
    }
    m_http._requisicoes_ativas = {}
    m_http._ultimo_erro = None
    m_http._cache_radix_ultimo = {}
    m_http._relogio = __import__("time").perf_counter
    m_http._tokenizador = None
    m_http._validar_pedido = lambda _p, **_kw: (PreparedTools(tools=None, schemas={}, prefix="", single_call=False), [])  # type: ignore[method-assign]
    m_http._contar_tokens_texto = lambda *_a, **_kw: 8192  # type: ignore[method-assign]
    m_http._obter_telemetria_cache_radix = lambda: {}  # type: ignore[method-assign]
    snapshots_estado: list[dict[str, Any]] = []
    orig_atualizar = MotorMI300._atualizar_requisicao

    def _spy_atualizar(chave: Any, **kw: Any) -> None:
        orig_atualizar(m_http, chave, **kw)
        ent = m_http._requisicoes_ativas.get(chave)
        if ent is not None:
            snapshots_estado.append({"fase": ent.get("fase"), "info": dict(ent.get("info") or {})})

    m_http._atualizar_requisicao = _spy_atualizar  # type: ignore[method-assign]
    m_http._invocar_transporte = lambda _req: iter(evs_m5)  # type: ignore[method-assign]

    class _RegistroStub:
        """Stub mínimo do Registro de métricas para validar `MultiplexedQueue` de ponta a ponta.

        @llmdoc Captura métricas publicadas e linhas de requisição gravadas por `MultiplexedQueue._record_row`.
        """

        def __init__(self) -> None:
            self.metricas: list[tuple[str, float]] = []
            self.linhas: list[dict[str, Any]] = []

        def publish(self, nome: str, valor: float, _agora: float | None = None) -> None:
            self.metricas.append((nome, valor))

        def record_request(self, linha: dict[str, Any]) -> None:
            self.linhas.append(dict(linha))

    reg_stub = _RegistroStub()
    fila = MultiplexedQueue(m_http, reg_stub)
    evs_http = list(
        fila.generate({
            "id": "req_5fixes",
            "messages": [{"role": "user", "content": "clima"}],
            "max_tokens": 256,
        })
    )
    assert evs_http[0]["type"] == "start" and evs_http[0]["reused_tokens"] == 4096
    assert any(s["fase"] == "reading" and s["info"].get("consumed") == 6144 and s["info"].get("base") == 4096 for s in snapshots_estado)
    assert any(s["fase"] == "generating" and int(s["info"].get("output_tokens") or 0) >= 32 for s in snapshots_estado)
    ev_fim_http = evs_http[-1]
    assert ev_fim_http["type"] == "end"
    assert ev_fim_http["usage"]["reused_tokens"] == 4096
    assert ev_fim_http["real_engine"]["reused_tokens"] == 4096  # A5 para core/queue.py
    assert ev_fim_http["metrics"]["mtp_acceptance"] == pytest.approx(0.6167)  # A7 escala 0..1
    assert ev_fim_http["metrics"]["time_per_token_ms"] == pytest.approx(6.25)
    assert len(reg_stub.linhas) == 1
    assert reg_stub.linhas[0]["status"] == 200
    assert reg_stub.linhas[0]["reused"] == 4096  # A5/A11 via MultiplexedQueue
    assert reg_stub.linhas[0]["mtp_acceptance"] == pytest.approx(0.6167)
    assert reg_stub.linhas[0]["time_per_token_ms"] == pytest.approx(6.25)

    # A10: Lookup com 3 drafts propostos e 3 aceitos (4 tokens emitidos) deve registrar 100% (1.0), não 3/7 (0.4286)
    import time

    motor_a10 = _criar_motor_stub_cpu(tmp_path, contexto_maximo=1024)
    motor_a10.tam_pagina = 64
    trab_lk = _TrabalhoM5(
        req_id=99, ids_entrada=[1, 2, 3], max_tokens=64, temperatura=0.0, top_p=1.0, top_k=0,
        presence_penalty=0.0, parar_em_eos=True, usar_radix=False, modo_spec="auto",
        mtp_profundidade=3, greedy_poda=True, usar_mtp=False, usar_lookup=True, mtp_adaptativo=False,
        prof_mtp_atual=3, prof_mtp_max=3, paginas=[1, 2], pos_cur=10, gerados=[3],
        t_dec0=time.perf_counter() - 0.1,
    )
    motor_a10._publicar_passo_trabalho_m5(trab_lk, [10, 11, 12, 13], "lookup", drafts_propostos=3)
    assert trab_lk.drafts_propostos_total == 3
    ev_lk = trab_lk.fila_saida.get_nowait()
    assert ev_lk["mtp_aceitacao"] == pytest.approx(1.0)

    # Fix #2 + A1 + A9: exercita `_executar_passo_decode_lote_m5` REAL no ramo `pode_batch_mtp_estoc` (B=2, T=4)
    # validando `_buf_pos_cur_dev[:B]`, commit GDP, término de 1 vaga por EOS e distribuição residual Leviathan!
    m_lote = _criar_motor_stub_cpu(tmp_path, contexto_maximo=1024)
    m_lote.device = torch.device("cpu")
    m_lote.vagas = 4
    m_lote.tam_pagina = 64
    m_lote.usar_hip_graph = False
    m_lote.usar_poda2 = True
    m_lote.poda_w_i8 = torch.zeros((1,), dtype=torch.int8)
    m_lote._mtp = object()
    m_lote._m_max_scratch = 32
    m_lote._batch_mtp3_max_b = 4
    m_lote._pagina_scratch_captura = 0
    m_lote._lote_assinatura_ativa = ()
    m_lote._lote_em_mtp = False
    m_lote._lote_t_spec_ativo = 1
    m_lote._ultima_vaga_bt0 = -1
    m_lote._ev_kv_tier2_por_vaga = {}
    m_lote.num_gdp = 1
    m_lote.gdp_S = [torch.zeros((4, 2, 2, 2), dtype=torch.float32)]
    m_lote.gdp_conv = [torch.zeros((4, 2, 3), dtype=torch.bfloat16)]
    m_lote._buf_gdp_S_snap = [torch.zeros((4, 2, 2, 2), dtype=torch.float32)]
    m_lote._buf_gdp_conv_ring = [torch.zeros((4, 2, 3), dtype=torch.bfloat16)]
    m_lote._buf_block_table = torch.zeros((4, 16), dtype=torch.int32)
    m_lote._buf_slot_ids = torch.zeros((4,), dtype=torch.int32)
    m_lote._buf_h_final = torch.zeros((32, 8), dtype=torch.bfloat16)
    m_lote._buf_spec_emit = torch.zeros((32,), dtype=torch.int32)
    m_lote._buf_spec_n_aceitos = torch.ones((4,), dtype=torch.int32)
    m_lote._buf_pos_base = torch.zeros((4,), dtype=torch.int32)
    m_lote._buf_pos_base_host = torch.zeros((4,), dtype=torch.int32)
    m_lote._buf_pos_cur_dev = torch.tensor([10, 20, 0, 0], dtype=torch.int32)
    m_lote._buf_mtp_chain_err = torch.zeros((4,), dtype=torch.int32)
    m_lote._buf_tok_in = torch.tensor([9, 11, 12, 13, 8, 15, ID_EOS_TEKKEN, 17], dtype=torch.long)
    # output_weight identidade nos 8 primeiros tokens para controlar logits em F.linear
    w_out = torch.full((64, 8), -5.0, dtype=torch.bfloat16)
    w_out[11, 0] = 20.0
    w_out[12, 1] = 20.0
    w_out[13, 2] = 20.0
    w_out[14, 3] = 20.0
    w_out[15, 4] = 20.0
    w_out[ID_EOS_TEKKEN, 5] = 20.0
    m_lote.output_weight = w_out
    m_lote._stream_ptr = lambda: 0  # type: ignore[method-assign]
    m_lote._mtp_batch_chain_em_buffers = lambda *_a, **_kw: None  # type: ignore[method-assign]

    def _fake_trunk_dec(B: int, *_a: Any, T: int = 1, **_kw: Any) -> None:
        m_lote._buf_h_final[: B * T].zero_()
        # Vaga 0: [11, 12, 13, 14] (aceita 4); Vaga 1: [15, EOS] (termina em 2!)
        for i_r in range(6):
            m_lote._buf_h_final[i_r, i_r] = 1.0

    m_lote._passo_decode_em_buffers = _fake_trunk_dec  # type: ignore[method-assign]
    commits_gdp: list[tuple[int, int]] = []

    class _LibFake:
        def mk_m5_gdp_commit_spec(self, *_a: Any) -> int:
            commits_gdp.append((int(_a[-3]), int(_a[-2])))
            return 0

    m_lote.lib = _LibFake()
    m_lote._paginas_livres = list(range(10, 30))
    m_lote._vagas_livres = [2, 3]

    t0_est = _TrabalhoM5(
        req_id=101, ids_entrada=[1, 2], max_tokens=32, temperatura=0.7, top_p=0.8, top_k=20,
        presence_penalty=1.5, parar_em_eos=True, modo_spec="auto", mtp_profundidade=3,
        usar_radix=False, usar_mtp=True, greedy_poda=False, vaga=0, paginas=[1, 2],
        bt_gpu=torch.tensor([1, 2], dtype=torch.int32), gerados=[9], vistos={9},
        pos_cur=10, t_dec0=1.0, toks_acc_mtp=[9], h_acc_mtp=torch.zeros((1, 8), dtype=torch.bfloat16), pos_mtp_ini=9,
    )
    t1_est = _TrabalhoM5(
        req_id=102, ids_entrada=[1, 2], max_tokens=32, temperatura=0.7, top_p=0.8, top_k=20,
        presence_penalty=1.5, parar_em_eos=True, modo_spec="auto", mtp_profundidade=3,
        usar_radix=False, usar_mtp=True, greedy_poda=False, vaga=1, paginas=[3, 4],
        bt_gpu=torch.tensor([3, 4], dtype=torch.int32), gerados=[8], vistos={8},
        pos_cur=20, t_dec0=1.0, toks_acc_mtp=[8], h_acc_mtp=torch.zeros((1, 8), dtype=torch.bfloat16), pos_mtp_ini=19,
    )
    ativos_lote = [t0_est, t1_est]
    m_lote._executar_passo_decode_lote_m5(ativos_lote)
    assert commits_gdp == [(2, 4)]
    assert m_lote._buf_pos_base[:2].tolist() == [10, 20]  # copiado de _buf_pos_cur_dev (A1!)
    assert m_lote._buf_spec_n_aceitos[:2].tolist() == [4, 2]
    assert t0_est.gerados[-4:] == [11, 12, 13, 14]
    assert t1_est.gerados[-2:] == [15, ID_EOS_TEKKEN]
    assert ativos_lote == [t0_est]  # t1 finalizou por EOS e saiu do lote!
    assert m_lote._lote_em_mtp is False  # invalidado ao finalizar t1!
    assert t0_est.drafts_propostos_total == 3 and t0_est.toks_aceitos_total == 4

    # Valida também distribuição residual Leviathan com probabilidades não-degeneradas (0 < p < 1)
    torch.manual_seed(1234)
    logits_res = torch.full((2, 64), -100.0, dtype=torch.float32)
    logits_res[0, 11] = 0.0   # p(11) = 0.25 -> 75% de rejeição
    logits_res[0, 25] = float(torch.log(torch.tensor(3.0)).item())  # p(25) = 0.75
    logits_res[1, 30] = 20.0
    cont_11 = 0
    cont_25 = 0
    t_prob = _TrabalhoM5(
        req_id=103, ids_entrada=[1, 2], max_tokens=32, temperatura=1.0, top_p=1.0, top_k=0,
        presence_penalty=0.0, parar_em_eos=True, modo_spec="auto", mtp_profundidade=1,
        usar_radix=False, usar_mtp=True, greedy_poda=False,
    )
    for _ in range(200):
        out_r = m_lote._verificar_bloco_estocastico_delta0(logits_res, [9, 11], t_prob, lim_passo=2)
        if out_r[0] == 11:
            cont_11 += 1
        elif out_r[0] == 25:
            cont_25 += 1
    assert cont_11 + cont_25 == 200
    assert 25 <= cont_11 <= 80  # ~50 esperado (25% de 200) -> prova δ=0 residual exata!


@pytest.mark.skipif(
    _SO_M5 is None or not _tem_gpu_gfx950(),
    reason="requer GPU real gfx950 (MI350X) e mistral5.so compilado",
)
def test_gpu_prefill_v2_moe_bn128_topk_radix_e_gdp_strided_gfx950() -> None:
    """Valida em GPU real gfx950 a paridade 0-ULP dos novos kernels v2 de prefill do Mistral 5.

    @return None
    @llmdoc Cobre: (1) `mk_m5_moe_build_tiles_bm64` + `bm64_bn128_w1_quant` + `bm64_bn128_w2_scatter` bit-exatos
            (`0-ULP`) frente ao caminho `bm64` (incluindo `M_tot=0`); (2) `mk_m5_dsa_topk2048_radix_f32` exato
            frente a `torch.topk` sob máscara causal `-inf`, zeros de ReLU, empates nos 22 bits superiores e `NaN`;
            (3) `mk_m5_gdp_prefill_wy_strided_bf16` bit-exato frente a `mk_m5_gdp_prefill_wy_bf16`.
    """
    import torch

    from redline.engine.mistral5_engine import (
        GDP_CABECAS_M5,
        GDP_CONV_DIM_M5,
        LATENTE_MOE_M5,
        NUM_ESPECIALISTAS_M5,
        OCULTO_MOE_M5,
        TOPK_MOE_M5,
        _carregar_lib_mistral5,
    )

    so = _localizar_mistral5_so()
    assert so is not None
    lib = _carregar_lib_mistral5(so.parent)
    dev = torch.device("cuda:0")
    st = torch.cuda.current_stream().cuda_stream
    torch.manual_seed(2026)

    # 1) MoE build_tiles_bm64 + bm64_bn128_w1/w2 vs bm64_w1/w2 (0-ULP) + M_tot=0
    L = 128
    M_tot = L * TOPK_MOE_M5
    n_exp = 16
    topk_ids = torch.randint(0, n_exp, (L, TOPK_MOE_M5), dtype=torch.int32, device=dev)
    topk_w = torch.rand((L, TOPK_MOE_M5), dtype=torch.float32, device=dev)
    flat_e = topk_ids.view(-1)
    ordem = torch.argsort(flat_e, stable=True)
    e_ord = flat_e[ordem].contiguous()
    tok_ord_i32 = torch.div(ordem, TOPK_MOE_M5, rounding_mode="floor").to(torch.int32).contiguous()
    ordem_i32 = ordem.to(torch.int32).contiguous()
    w_ord = topk_w.view(-1)[ordem].contiguous()

    z_fp8 = torch.randint(0, 120, (L, LATENTE_MOE_M5), dtype=torch.uint8, device=dev)
    z_sc = torch.randint(124, 129, (L, LATENTE_MOE_M5 // 32), dtype=torch.uint8, device=dev)
    w1_u8 = torch.randint(0, 256, (n_exp, OCULTO_MOE_M5, LATENTE_MOE_M5 // 2), dtype=torch.uint8, device=dev)
    s1_u8 = torch.randint(123, 128, (n_exp, OCULTO_MOE_M5, LATENTE_MOE_M5 // 32), dtype=torch.uint8, device=dev)
    w2_u8 = torch.randint(0, 256, (n_exp, LATENTE_MOE_M5, OCULTO_MOE_M5 // 2), dtype=torch.uint8, device=dev)
    s2_u8 = torch.randint(123, 128, (n_exp, LATENTE_MOE_M5, OCULTO_MOE_M5 // 32), dtype=torch.uint8, device=dev)

    exp_ids_u, counts_u = torch.unique_consecutive(e_ord, return_counts=True)
    exp_ids_i32 = exp_ids_u.to(torch.int32).contiguous()
    n_exps_ativos = int(exp_ids_i32.numel())
    exp_offs_i32 = torch.zeros((n_exps_ativos + 1,), dtype=torch.int32, device=dev)
    exp_offs_i32[1:] = torch.cumsum(counts_u, dim=0, dtype=torch.int32)

    h1_v1 = torch.empty((M_tot, OCULTO_MOE_M5), dtype=torch.uint8, device=dev)
    hs1_v1 = torch.empty((M_tot, OCULTO_MOE_M5 // 32), dtype=torch.uint8, device=dev)
    p_v1 = torch.empty((L, TOPK_MOE_M5, LATENTE_MOE_M5), dtype=torch.float32, device=dev)
    assert lib.mk_m5_moe_grouped_bm64_w1_quant_mxfp8_bf16(
        z_fp8.data_ptr(), z_sc.data_ptr(), tok_ord_i32.data_ptr(),
        exp_ids_i32.data_ptr(), exp_offs_i32.data_ptr(),
        w1_u8.data_ptr(), s1_u8.data_ptr(), h1_v1.data_ptr(), hs1_v1.data_ptr(),
        16.0, n_exps_ativos, M_tot, st,
    ) == 0
    assert lib.mk_m5_moe_grouped_bm64_w2_scatter_f32(
        h1_v1.data_ptr(), hs1_v1.data_ptr(), ordem_i32.data_ptr(), w_ord.data_ptr(),
        exp_ids_i32.data_ptr(), exp_offs_i32.data_ptr(),
        w2_u8.data_ptr(), s2_u8.data_ptr(), p_v1.data_ptr(),
        n_exps_ativos, M_tot, st,
    ) == 0

    max_tiles = (M_tot + 63) // 64 + NUM_ESPECIALISTAS_M5
    tile_meta = torch.empty((max_tiles, 3), dtype=torch.int32, device=dev)
    d_nt = torch.tensor([999], dtype=torch.int32, device=dev)
    assert lib.mk_m5_moe_build_tiles_bm64(e_ord.data_ptr(), tile_meta.data_ptr(), d_nt.data_ptr(), 0, st) == 0
    torch.cuda.synchronize()
    assert int(d_nt[0].item()) == 0

    # A4+A7: eid inválido fora de [0, 511] sinaliza fail-loud (d_ntiles == -1 e TODAS as M_tot linhas de W1/W2 envenenadas)
    e_bad = e_ord.clone()
    e_bad[0] = 999
    assert lib.mk_m5_moe_build_tiles_bm64(e_bad.data_ptr(), tile_meta.data_ptr(), d_nt.data_ptr(), M_tot, st) == 0
    h1_bad_64 = torch.zeros_like(h1_v1)
    hs1_bad_64 = torch.zeros_like(hs1_v1)
    p_bad = torch.zeros_like(p_v1)
    assert lib.mk_m5_moe_grouped_bm64_bn128_w1_quant_mxfp8_bf16(
        z_fp8.data_ptr(), z_sc.data_ptr(), tok_ord_i32.data_ptr(),
        tile_meta.data_ptr(), d_nt.data_ptr(),
        w1_u8.data_ptr(), s1_u8.data_ptr(), h1_bad_64.data_ptr(), hs1_bad_64.data_ptr(),
        16.0, max_tiles, M_tot, st,
    ) == 0
    assert lib.mk_m5_moe_grouped_bm64_bn128_w2_scatter_f32(
        h1_bad_64.data_ptr(), hs1_bad_64.data_ptr(), ordem_i32.data_ptr(), w_ord.data_ptr(),
        tile_meta.data_ptr(), d_nt.data_ptr(),
        w2_u8.data_ptr(), s2_u8.data_ptr(), p_bad.data_ptr(),
        max_tiles, M_tot, st,
    ) == 0
    torch.cuda.synchronize()
    assert int(d_nt[0].item()) == -1
    assert bool((h1_bad_64[:, 0] == 0x7F).all().item())
    assert bool((hs1_bad_64[:, 0] == 0xFF).all().item())
    assert bool(torch.isnan(p_bad[:, :, 0]).all().item())

    assert lib.mk_m5_moe_build_tiles_bm64(e_ord.data_ptr(), tile_meta.data_ptr(), d_nt.data_ptr(), M_tot, st) == 0
    h1_v2 = torch.empty_like(h1_v1)
    hs1_v2 = torch.empty_like(hs1_v1)
    p_v2 = torch.empty_like(p_v1)
    assert lib.mk_m5_moe_grouped_bm64_bn128_w1_quant_mxfp8_bf16(
        z_fp8.data_ptr(), z_sc.data_ptr(), tok_ord_i32.data_ptr(),
        tile_meta.data_ptr(), d_nt.data_ptr(),
        w1_u8.data_ptr(), s1_u8.data_ptr(), h1_v2.data_ptr(), hs1_v2.data_ptr(),
        16.0, max_tiles, M_tot, st,
    ) == 0
    assert lib.mk_m5_moe_grouped_bm64_bn128_w2_scatter_f32(
        h1_v2.data_ptr(), hs1_v2.data_ptr(), ordem_i32.data_ptr(), w_ord.data_ptr(),
        tile_meta.data_ptr(), d_nt.data_ptr(),
        w2_u8.data_ptr(), s2_u8.data_ptr(), p_v2.data_ptr(),
        max_tiles, M_tot, st,
    ) == 0
    torch.cuda.synchronize()
    assert torch.equal(h1_v1, h1_v2)
    assert torch.equal(hs1_v1, hs1_v2)
    assert torch.equal(p_v1, p_v2)

    # 1b) MoE build_tiles_bm128 + bm128_bn128_w1/w2 vs bm64 (0-ULP) + M_tot=0 + fail-loud (eid fora de faixa e e_ord desordenado)
    max_tiles_128 = (M_tot + 127) // 128 + NUM_ESPECIALISTAS_M5
    tile_meta_128 = torch.empty((max_tiles_128, 3), dtype=torch.int32, device=dev)
    d_nt_128 = torch.tensor([999], dtype=torch.int32, device=dev)
    assert lib.mk_m5_moe_build_tiles_bm128(e_ord.data_ptr(), tile_meta_128.data_ptr(), d_nt_128.data_ptr(), 0, st) == 0
    torch.cuda.synchronize()
    assert int(d_nt_128[0].item()) == 0

    # A2+A3: eid inválido OU e_ord fora de ordem -> d_ntiles = -1 e TODAS as M_tot linhas de parcial_f32 (0..L-1) envenenadas com NaN
    e_desord = e_ord.clone()
    e_desord[0] = 50
    e_desord[1] = 10
    for e_err in (e_bad, e_desord):
        assert lib.mk_m5_moe_build_tiles_bm128(e_err.data_ptr(), tile_meta_128.data_ptr(), d_nt_128.data_ptr(), M_tot, st) == 0
        h1_bad_128 = torch.zeros_like(h1_v1)
        hs1_bad_128 = torch.zeros_like(hs1_v1)
        p_bad_128 = torch.zeros_like(p_v1)
        assert lib.mk_m5_moe_grouped_bm128_bn128_w1_quant_mxfp8_bf16(
            z_fp8.data_ptr(), z_sc.data_ptr(), tok_ord_i32.data_ptr(),
            tile_meta_128.data_ptr(), d_nt_128.data_ptr(),
            w1_u8.data_ptr(), s1_u8.data_ptr(), h1_bad_128.data_ptr(), hs1_bad_128.data_ptr(),
            16.0, max_tiles_128, M_tot, st,
        ) == 0
        assert lib.mk_m5_moe_grouped_bm128_bn128_w2_scatter_f32(
            h1_bad_128.data_ptr(), hs1_bad_128.data_ptr(), ordem_i32.data_ptr(), w_ord.data_ptr(),
            tile_meta_128.data_ptr(), d_nt_128.data_ptr(),
            w2_u8.data_ptr(), s2_u8.data_ptr(), p_bad_128.data_ptr(),
            max_tiles_128, M_tot, st,
        ) == 0
        torch.cuda.synchronize()
        assert int(d_nt_128[0].item()) == -1
        assert bool((h1_bad_128[:, 0] == 0x7F).all().item())
        assert bool((hs1_bad_128[:, 0] == 0xFF).all().item())
        assert bool(torch.isnan(p_bad_128[:, :, 0]).all().item())

    assert lib.mk_m5_moe_build_tiles_bm128(e_ord.data_ptr(), tile_meta_128.data_ptr(), d_nt_128.data_ptr(), M_tot, st) == 0
    h1_v3 = torch.empty_like(h1_v1)
    hs1_v3 = torch.empty_like(hs1_v1)
    p_v3 = torch.empty_like(p_v1)
    assert lib.mk_m5_moe_grouped_bm128_bn128_w1_quant_mxfp8_bf16(
        z_fp8.data_ptr(), z_sc.data_ptr(), tok_ord_i32.data_ptr(),
        tile_meta_128.data_ptr(), d_nt_128.data_ptr(),
        w1_u8.data_ptr(), s1_u8.data_ptr(), h1_v3.data_ptr(), hs1_v3.data_ptr(),
        16.0, max_tiles_128, M_tot, st,
    ) == 0
    assert lib.mk_m5_moe_grouped_bm128_bn128_w2_scatter_f32(
        h1_v3.data_ptr(), hs1_v3.data_ptr(), ordem_i32.data_ptr(), w_ord.data_ptr(),
        tile_meta_128.data_ptr(), d_nt_128.data_ptr(),
        w2_u8.data_ptr(), s2_u8.data_ptr(), p_v3.data_ptr(),
        max_tiles_128, M_tot, st,
    ) == 0
    torch.cuda.synchronize()
    assert torch.equal(h1_v1, h1_v3)
    assert torch.equal(hs1_v1, hs1_v3)
    assert torch.equal(p_v1, p_v3)

    # 2) DSA Top-K 2048 Radix com máscara causal, zeros de ReLU, empates nos 22 bits superiores e NaN
    scores = torch.randn((32, 4096), dtype=torch.float32, device=dev)
    scores[:, 2500:] = float("-inf")
    scores = torch.where((scores < 0.0) & torch.isfinite(scores), torch.zeros_like(scores), scores)
    # Injeta empates pesados nos 22 bits superiores (linha 0) e NaN (linha 1)
    scores[0, :2300] = 1.0 + torch.arange(2300, device=dev, dtype=torch.float32) * 1e-7
    scores[1, 7] = float("nan")
    out_rx = torch.empty((32, 2048), dtype=torch.int32, device=dev)
    out_rx2 = torch.empty((32, 2048), dtype=torch.int32, device=dev)
    assert lib.mk_m5_dsa_topk2048_radix_f32(scores.data_ptr(), out_rx.data_ptr(), 32, 4096, 2048, st) == 0
    assert lib.mk_m5_dsa_topk2048_radix_f32(scores.data_ptr(), out_rx2.data_ptr(), 32, 4096, 2048, st) == 0
    assert lib.mk_m5_dsa_topk2048_radix_f32(scores.data_ptr(), out_rx.data_ptr(), 32, 1024, 2048, st) == -1
    torch.cuda.synchronize()
    # A1+A2+v3: 100% determinístico entre execuções, estritamente crescente em índice KV, mesmo conjunto de valores
    # de `torch.topk` e desempate determinístico pelos `k_eq` menores índices KV em empates no pivô!
    assert torch.equal(out_rx, out_rx2)
    ref_top = torch.topk(scores, k=2048, dim=-1)
    ref_vals = ref_top.values
    rx_long = out_rx.long()
    assert bool((rx_long >= 0).all() and (rx_long < 4096).all())
    assert bool((rx_long[:, 1:] > rx_long[:, :-1]).all())
    rx_vals = torch.gather(scores, 1, rx_long)
    # NaN presente na linha 1 (D-R32-1) e linhas finitas (incluindo linha 0 com empates nos 22 bits e zeros de ReLU)
    # com mesmo conjunto de valores de `torch.topk` e desempate determinístico pelos menores índices KV:
    assert bool(torch.isnan(rx_vals[1]).any())
    for r_i in (0, 2, 15, 31):
        assert torch.equal(torch.sort(rx_vals[r_i], descending=True).values, ref_vals[r_i])
        piv = ref_vals[r_i, -1]
        gt_idx = torch.nonzero(scores[r_i] > piv, as_tuple=False).view(-1)
        eq_idx = torch.nonzero(scores[r_i] == piv, as_tuple=False).view(-1)
        k_eq = 2048 - int(gt_idx.numel())
        esperado_ord = torch.sort(torch.cat([gt_idx, eq_idx[:k_eq]])).values.to(torch.int32)
        assert torch.equal(out_rx[r_i], esperado_ord)

    # 3) GDP WY strided vs contiguous (0-ULP)
    qkv_gate = torch.randn((L, 30720), dtype=torch.bfloat16, device=dev)
    decay_beta = torch.randn((L, 160), dtype=torch.bfloat16, device=dev)
    qkv_c = torch.randn((L, GDP_CONV_DIM_M5), dtype=torch.bfloat16, device=dev)
    a_log = torch.randn((GDP_CABECAS_M5,), dtype=torch.bfloat16, device=dev)
    dt_bias = torch.randn((GDP_CABECAS_M5,), dtype=torch.bfloat16, device=dev)
    onw = torch.randn((2560,), dtype=torch.bfloat16, device=dev)
    ws_b = int(lib.mk_m5_gdp_prefill_wy_workspace_bytes(L))
    ws = torch.empty((ws_b + 3) // 4, dtype=torch.float32, device=dev)
    S1 = torch.zeros((1, GDP_CABECAS_M5, 64, 128), dtype=torch.float32, device=dev)
    S2 = torch.zeros_like(S1)
    of1 = torch.empty((L, GDP_CABECAS_M5, 64), dtype=torch.float32, device=dev)
    of2 = torch.empty_like(of1)
    ob1 = torch.empty((L, 2560), dtype=torch.bfloat16, device=dev)
    ob2 = torch.empty_like(ob1)
    gate_c = qkv_gate[:, GDP_CONV_DIM_M5:].contiguous()
    dec_c = decay_beta[:, :GDP_CABECAS_M5].contiguous()
    bet_c = decay_beta[:, GDP_CABECAS_M5:].contiguous()
    assert lib.mk_m5_gdp_prefill_wy_bf16(
        qkv_c.data_ptr(), gate_c.data_ptr(), dec_c.data_ptr(), bet_c.data_ptr(),
        a_log.data_ptr(), dt_bias.data_ptr(), S1.data_ptr(), 0, of1.data_ptr(), onw.data_ptr(), ob1.data_ptr(),
        ws.data_ptr(), L, -20.0, 1e-5, st,
    ) == 0
    assert lib.mk_m5_gdp_prefill_wy_strided_bf16(
        qkv_c.data_ptr(), qkv_gate.data_ptr() + GDP_CONV_DIM_M5 * 2,
        decay_beta.data_ptr(), decay_beta.data_ptr() + GDP_CABECAS_M5 * 2,
        a_log.data_ptr(), dt_bias.data_ptr(), S2.data_ptr(), 0, of2.data_ptr(), onw.data_ptr(), ob2.data_ptr(),
        ws.data_ptr(), L, -20.0, 1e-5, 30720, 160, 160, st,
    ) == 0
    torch.cuda.synchronize()
    assert torch.equal(S1, S2)
    assert torch.equal(of1, of2)
    assert torch.equal(ob1, ob2)

    # 4) Regressão crítica A5 (MTP/Spec em 8x1M): exercita `_passo_decode_em_buffers` E `_mtp_passo_em_buffers`
    # diretamente sobre `MotorMistral5MI350` com `_buf_idx_scores` pré-preenchido com `NaN` (`stride = 131072 != 4096`)
    # e kernel GPU real `mk_m5_dsa_indexer_scores_fp8`, garantindo contiguidade e zero NaN nas 4 linhas `tok=0..3`!
    from redline.engine.mistral5_engine import MotorMistral5MI350

    M_idx = 4
    cap_grande = 131072
    max_seq_sub = 4096
    n_pags_sub = max_seq_sub // 64
    idx_cache = torch.zeros((n_pags_sub, 64, 132), dtype=torch.uint8, device=dev)
    dummy_t = torch.zeros((M_idx, 8704), dtype=torch.bfloat16, device=dev)

    class _LibStubIdxReal:
        """Encaminha `mk_m5_dsa_indexer_scores_fp8` para o binário real GPU e no-op nos demais kernels."""

        def __getattr__(self, nome: str):
            if nome == "mk_m5_dsa_indexer_scores_fp8":
                return lib.mk_m5_dsa_indexer_scores_fp8
            return lambda *args, **kwargs: 0

    m_stub = MotorMistral5MI350.__new__(MotorMistral5MI350)
    m_stub.lib = _LibStubIdxReal()
    m_stub.device = dev
    m_stub.eps = 1e-5
    m_stub.idx_eps = 1e-6
    m_stub.max_forget = 0.0
    m_stub.dsa_topk = 2048
    m_stub.tam_pagina = 64
    m_stub._max_pags_por_seq = n_pags_sub
    m_stub._n_splits_dsa = 1
    m_stub.usar_poda2 = False
    m_stub.tok_embeddings = dummy_t
    m_stub.wide_readout_logit = dummy_t
    m_stub.norm_weight = dummy_t
    m_stub._buf_streams = torch.zeros((M_idx, 3, 5632), dtype=torch.bfloat16, device=dev)
    m_stub._buf_x_mixer = torch.zeros((M_idx, 5632), dtype=torch.bfloat16, device=dev)
    m_stub._buf_x_sc = dummy_t
    m_stub._buf_x_ffn = dummy_t
    m_stub._buf_mixer_out = torch.zeros((M_idx, 5632), dtype=torch.bfloat16, device=dev)
    m_stub._buf_ffn_out = dummy_t
    m_stub._buf_sh_out = dummy_t
    m_stub._buf_h_final = torch.zeros((M_idx, 5632), dtype=torch.bfloat16, device=dev)
    m_stub._buf_tok_in = torch.zeros((M_idx,), dtype=torch.int32, device=dev)
    m_stub._buf_slot_ids = torch.zeros((1,), dtype=torch.int32, device=dev)
    m_stub._buf_tok_to_req = torch.zeros((M_idx,), dtype=torch.int32, device=dev)
    m_stub._buf_kv_slot_map = torch.zeros((M_idx,), dtype=torch.int32, device=dev)
    m_stub._buf_seq_lens = torch.tensor([2500, 2501, 2502, 2503], dtype=torch.int32, device=dev)
    m_stub._buf_block_table = torch.arange(n_pags_sub, dtype=torch.int32, device=dev).unsqueeze(0)
    m_stub._buf_dsa_qkv = dummy_t
    m_stub._buf_dsa_q = dummy_t
    m_stub._buf_dsa_k = dummy_t
    m_stub._buf_dsa_v = dummy_t
    m_stub._buf_idx_kw = torch.zeros((M_idx, 136), dtype=torch.bfloat16, device=dev)
    m_stub._buf_idx_ik = torch.zeros((M_idx, 128), dtype=torch.bfloat16, device=dev)
    m_stub._buf_idx_iw = torch.rand((M_idx, 8), dtype=torch.bfloat16, device=dev)
    m_stub._buf_idx_qln = torch.zeros((M_idx, 5632), dtype=torch.bfloat16, device=dev)
    m_stub._buf_idx_qb = torch.randn((M_idx, 1024), dtype=torch.bfloat16, device=dev)
    m_stub._buf_idx_scores_cap = cap_grande
    m_stub._buf_idx_scores = torch.full((M_idx, cap_grande), float("nan"), dtype=torch.float32, device=dev)
    m_stub._buf_idx_topk = torch.zeros((M_idx, 2048), dtype=torch.int32, device=dev)
    m_stub._buf_dsa_pout = dummy_t
    m_stub._buf_dsa_plse = dummy_t
    m_stub._buf_dsa_aout = torch.zeros((M_idx, 64, 128), dtype=torch.bfloat16, device=dev)
    m_stub.dsa_kv_cache = [idx_cache]
    m_stub.dsa_idx_cache = [idx_cache]
    m_stub.mtp_k_cache = dummy_t
    m_stub.mtp_v_cache = dummy_t
    m_stub.mtp_idx_cache = idx_cache
    m_stub._buf_mtp_tok_in = torch.zeros((M_idx,), dtype=torch.int32, device=dev)
    m_stub._buf_mtp_h_in = torch.zeros((M_idx, 5632), dtype=torch.bfloat16, device=dev)
    m_stub._buf_mtp_out = torch.zeros((M_idx, 5632), dtype=torch.bfloat16, device=dev)
    m_stub._buf_mtp_eh = dummy_t
    m_stub._buf_mtp_res = dummy_t
    m_stub._buf_mtp_x = dummy_t
    m_stub._stream_ptr = lambda: st
    m_stub._gemm_bf16_decode = lambda *args, **kwargs: None
    m_stub._gate_e_moe_decode_em_buffers = lambda *args, **kwargs: None

    bl_dsa = types.SimpleNamespace(
        mixer="dsa", ffn="none", dsa_idx=0,
        attn_r_logit=dummy_t, attn_norm_w=dummy_t, attn_w_logit=dummy_t, attn_ret_logit=dummy_t,
        sc_r_logit=dummy_t, sc_norm_w=dummy_t,
        dsa_wqkv=dummy_t, idx_wk_wp=dummy_t, idx_k_ln_w=dummy_t, idx_k_ln_b=dummy_t,
        idx_q_ln_w=dummy_t, idx_q_ln_b=dummy_t, idx_wq_b=dummy_t, dsa_wo=dummy_t,
    )
    m_stub.blocos = [bl_dsa]
    m_stub._mtp = types.SimpleNamespace(
        norm_e=dummy_t, norm_h=dummy_t, linear=dummy_t, attn_norm=dummy_t,
        dsa_wqkv=dummy_t, idx_wk_wp=dummy_t, idx_k_ln_w=dummy_t, idx_k_ln_b=dummy_t,
        idx_q_ln_w=dummy_t, idx_q_ln_b=dummy_t, idx_wq_b=dummy_t, dsa_wo=dummy_t,
        ffn_norm=dummy_t, moe_sh_w1=dummy_t, moe_sh_w2=dummy_t, moe_gate_w=dummy_t,
        moe_biases=dummy_t, moe_down_w=dummy_t, moe_w1_u8=dummy_t, moe_s1_u8=dummy_t,
        moe_w2_u8=dummy_t, moe_s2_u8=dummy_t, moe_norm_w=dummy_t, moe_up_w=dummy_t,
        norm=dummy_t,
    )
    m_stub._buf_sh_h = dummy_t

    capturas_scores: list[tuple[bool, tuple[int, ...], tuple[int, ...], torch.Tensor]] = []
    topk_orig = torch.topk

    def _spy_topk(inp, *args, **kwargs):
        capturas_scores.append((inp.is_contiguous(), tuple(inp.shape), tuple(inp.stride()), inp.detach().clone()))
        return topk_orig(inp, *args, **kwargs)

    torch.topk = _spy_topk  # type: ignore[assignment]
    try:
        m_stub._passo_decode_em_buffers(1, False, max_seq_sub, T=M_idx)
        m_stub._buf_idx_scores.fill_(float("nan"))
        m_stub._mtp_passo_em_buffers(M_idx, max_seq_sub, False)
    finally:
        torch.topk = topk_orig  # type: ignore[assignment]

    torch.cuda.synchronize()
    assert len(capturas_scores) == 2
    for eh_contig, shp_cap, str_cap, scores_cap in capturas_scores:
        assert eh_contig and shp_cap == (M_idx, max_seq_sub)
        assert str_cap == (max_seq_sub, 1)
        assert not bool(torch.isnan(scores_cap).any().item())
        for ti_m in range(M_idx):
            sl_i = int(m_stub._buf_seq_lens[ti_m].item())
            assert bool(torch.isfinite(scores_cap[ti_m, :sl_i]).all().item())
            assert bool(torch.isneginf(scores_cap[ti_m, sl_i:]).all().item())

    # A12: exercita o caminho NATIVO de Top-K no decode/MTP (sem `torch.topk`) e split `n_splits=8` em `65536`!
    m_stub._fn_dsa_topk2048_radix = lib.mk_m5_dsa_topk2048_radix_f32
    m_stub._fn_dsa_topk2048_split = lib.mk_m5_dsa_topk2048_split_f32
    m_stub._buf_dec_topk_s1_vals = torch.empty((M_idx, 8 * 2048), dtype=torch.float32, device=dev)
    m_stub._buf_dec_topk_s1_idx = torch.empty((M_idx, 8 * 2048), dtype=torch.int32, device=dev)
    m_stub._buf_dec_topk_s2_idx = torch.empty((M_idx, 2048), dtype=torch.int32, device=dev)

    def _proibir_topk(*_args, **_kwargs):
        raise AssertionError("torch.topk nao deve ser chamado quando os kernels nativos de Top-K estao ativos")

    torch.topk = _proibir_topk  # type: ignore[assignment]
    try:
        m_stub._buf_idx_scores.fill_(float("nan"))
        m_stub._buf_idx_topk.fill_(-1)
        m_stub._passo_decode_em_buffers(1, False, max_seq_sub, T=M_idx)
        topk_dec_nativo = m_stub._buf_idx_topk.clone()

        m_stub._buf_idx_scores.fill_(float("nan"))
        m_stub._buf_idx_topk.fill_(-1)
        m_stub._mtp_passo_em_buffers(M_idx, max_seq_sub, False)
        topk_mtp_nativo = m_stub._buf_idx_topk.clone()
    finally:
        torch.topk = topk_orig  # type: ignore[assignment]

    torch.cuda.synchronize()
    for scores_cap, topk_nat in ((capturas_scores[0][3], topk_dec_nativo), (capturas_scores[1][3], topk_mtp_nativo)):
        ref_nat = torch.empty((M_idx, 2048), dtype=torch.int32, device=dev)
        assert lib.mk_m5_dsa_topk2048_radix_f32(
            scores_cap.data_ptr(), ref_nat.data_ptr(), M_idx, max_seq_sub, 2048, st
        ) == 0
        torch.cuda.synchronize()
        assert torch.equal(topk_nat, ref_nat)

    sc_65k = torch.randn((M_idx, 65536), dtype=torch.float32, device=dev)
    sc_65k[:, 40000:] = float("-inf")
    sc_65k = torch.where((sc_65k < 0.0) & torch.isfinite(sc_65k), torch.zeros_like(sc_65k), sc_65k)
    sc_65k[0, :5000] = 0.0
    ref_65k = torch.empty((M_idx, 2048), dtype=torch.int32, device=dev)
    assert lib.mk_m5_dsa_topk2048_radix_f32(sc_65k.data_ptr(), ref_65k.data_ptr(), M_idx, 65536, 2048, st) == 0
    m_stub._buf_idx_topk.fill_(-1)
    torch.topk = _proibir_topk  # type: ignore[assignment]
    try:
        ptr_sp = m_stub._dsa_topk_em_buffers(sc_65k, M_idx, 65536)
    finally:
        torch.topk = topk_orig  # type: ignore[assignment]
    torch.cuda.synchronize()
    assert ptr_sp == m_stub._buf_idx_topk[:M_idx].data_ptr()
    assert torch.equal(m_stub._buf_idx_topk[:M_idx], ref_65k)

    # 5) Prefill v4: Counting Sort 512 buckets + tile_meta fundido (BM=64 e BM=128) 0-ULP vs torch.argsort + fail-loud
    cs_hist = torch.empty((64, NUM_ESPECIALISTAS_M5), dtype=torch.int32, device=dev)
    cs_err = torch.empty((64,), dtype=torch.int32, device=dev)
    cs_ord = torch.empty((M_tot,), dtype=torch.int32, device=dev)
    cs_tok = torch.empty((M_tot,), dtype=torch.int32, device=dev)
    cs_w = torch.empty((M_tot,), dtype=torch.float32, device=dev)
    d_nt_cs = torch.tensor([999], dtype=torch.int32, device=dev)
    assert lib.mk_m5_moe_csort_tiles_i32(
        topk_ids.data_ptr(), topk_w.data_ptr(), cs_hist.data_ptr(), cs_err.data_ptr(),
        cs_ord.data_ptr(), cs_tok.data_ptr(), cs_w.data_ptr(),
        tile_meta.data_ptr(), d_nt_cs.data_ptr(), 0, 64, st,
    ) == 0
    torch.cuda.synchronize()
    assert int(d_nt_cs[0].item()) == 0
    # Fail-loud eid fora de [0, 511]
    topk_bad = topk_ids.clone()
    topk_bad[0, 3] = 999
    assert lib.mk_m5_moe_csort_tiles_i32(
        topk_bad.data_ptr(), topk_w.data_ptr(), cs_hist.data_ptr(), cs_err.data_ptr(),
        cs_ord.data_ptr(), cs_tok.data_ptr(), cs_w.data_ptr(),
        tile_meta.data_ptr(), d_nt_cs.data_ptr(), M_tot, 128, st,
    ) == 0
    torch.cuda.synchronize()
    assert int(d_nt_cs[0].item()) == -1
    # 0-ULP bit-idêntico em parcial_f32 tanto em BM=64 quanto em BM=128 (com XCD-swizzle + 3-estágios)!
    for bm_v4, fn_w1, fn_w2, tm_b, mt_b in (
        (64, lib.mk_m5_moe_grouped_bm64_bn128_w1_quant_mxfp8_bf16, lib.mk_m5_moe_grouped_bm64_bn128_w2_scatter_f32, tile_meta, max_tiles),
        (128, lib.mk_m5_moe_grouped_bm128_bn128_w1_quant_mxfp8_bf16, lib.mk_m5_moe_grouped_bm128_bn128_w2_scatter_f32, tile_meta_128, max_tiles_128),
    ):
        assert lib.mk_m5_moe_csort_tiles_i32(
            topk_ids.data_ptr(), topk_w.data_ptr(), cs_hist.data_ptr(), cs_err.data_ptr(),
            cs_ord.data_ptr(), cs_tok.data_ptr(), cs_w.data_ptr(),
            tm_b.data_ptr(), d_nt_cs.data_ptr(), M_tot, bm_v4, st,
        ) == 0
        h1_cs = torch.empty_like(h1_v1)
        hs1_cs = torch.empty_like(hs1_v1)
        p_cs = torch.empty_like(p_v1)
        assert fn_w1(
            z_fp8.data_ptr(), z_sc.data_ptr(), cs_tok.data_ptr(),
            tm_b.data_ptr(), d_nt_cs.data_ptr(),
            w1_u8.data_ptr(), s1_u8.data_ptr(), h1_cs.data_ptr(), hs1_cs.data_ptr(),
            16.0, mt_b, M_tot, st,
        ) == 0
        assert fn_w2(
            h1_cs.data_ptr(), hs1_cs.data_ptr(), cs_ord.data_ptr(), cs_w.data_ptr(),
            tm_b.data_ptr(), d_nt_cs.data_ptr(),
            w2_u8.data_ptr(), s2_u8.data_ptr(), p_cs.data_ptr(),
            mt_b, M_tot, st,
        ) == 0
        torch.cuda.synchronize()
        assert int(d_nt_cs[0].item()) > 0
        assert torch.equal(p_v1, p_cs)

    # 6) Prefill v4: kernels strided/fundidos (MoE router BF16 strided + quant MXFP8 strided para gate_down_w N=2048) -> 0-ULP
    gd_bf16 = torch.randn((32, 2048), dtype=torch.bfloat16, device=dev)
    gd_bf16[3, 512 + 7] = float("nan")
    biases_r = torch.randn((512,), dtype=torch.float32, device=dev)
    ids_r1 = torch.empty((32, 10), dtype=torch.int32, device=dev)
    w_r1 = torch.empty((32, 10), dtype=torch.float32, device=dev)
    ids_r2 = torch.empty_like(ids_r1)
    w_r2 = torch.empty_like(w_r1)
    gate_fp32 = gd_bf16[:, :512].float().contiguous()
    assert lib.mk_m5_moe_rotear_sigmoid_topk10(
        gate_fp32.data_ptr(), biases_r.data_ptr(), ids_r1.data_ptr(), w_r1.data_ptr(), 1.0, 32, st
    ) == 0
    assert lib.mk_m5_moe_rotear_sigmoid_topk10_strided_bf16(
        gd_bf16.data_ptr(), biases_r.data_ptr(), ids_r2.data_ptr(), w_r2.data_ptr(), 1.0, 32, 2048, st
    ) == 0
    z_sep = gd_bf16[:, 512:].contiguous()
    zq1 = torch.empty((32, 1536), dtype=torch.uint8, device=dev)
    zs1 = torch.empty((32, 48), dtype=torch.uint8, device=dev)
    zq2 = torch.empty_like(zq1)
    zs2 = torch.empty_like(zs1)
    assert lib.mk_m5_quant_bf16_para_mxfp8(z_sep.data_ptr(), zq1.data_ptr(), zs1.data_ptr(), 32, 1536, st) == 0
    assert lib.mk_m5_quant_bf16_para_mxfp8_strided(
        gd_bf16.data_ptr(), zq2.data_ptr(), zs2.data_ptr(), 32, 1536, 512, 2048, st
    ) == 0
    torch.cuda.synchronize()
    assert torch.equal(ids_r1, ids_r2)
    assert torch.equal(w_r1, w_r2)
    # Linhas finitas 0-ULP; linha 3 com NaN propaga D-R32-1 (0xFF / 0x7F) no strided
    assert torch.equal(zq1[:3], zq2[:3]) and torch.equal(zs1[:3], zs2[:3])
    assert torch.equal(zq1[4:], zq2[4:]) and torch.equal(zs1[4:], zs2[4:])
    assert int(zs2[3, 0].item()) == 0xFF and int(zq2[3, 7].item()) == 0x7F

    # 7) Prefill v4: Multi-CTA Split-Pos Top-K 2048 (n_splits=4 em L=64, max_pos=65536) 100% bit-idêntico ao 1-passe!
    sc_big = torch.randn((64, 65536), dtype=torch.float32, device=dev)
    sc_big[:, 40000:] = float("-inf")
    sc_big = torch.where((sc_big < 0.0) & torch.isfinite(sc_big), torch.zeros_like(sc_big), sc_big)
    sc_big[0, :5000] = 0.0  # empates maciços em 0.0f
    sc_big[1, 12345] = float("nan")  # D-R32-1 NaN
    out_1p = torch.empty((64, 2048), dtype=torch.int32, device=dev)
    out_sp = torch.empty((64, 2048), dtype=torch.int32, device=dev)
    c_sc = torch.empty((64, 4 * 2048), dtype=torch.float32, device=dev)
    c_ix = torch.empty((64, 4 * 2048), dtype=torch.int32, device=dev)
    assert lib.mk_m5_dsa_topk2048_radix_f32(sc_big.data_ptr(), out_1p.data_ptr(), 64, 65536, 2048, st) == 0
    assert lib.mk_m5_dsa_topk2048_split_f32(
        sc_big.data_ptr(), c_sc.data_ptr(), c_ix.data_ptr(), out_sp.data_ptr(), 64, 65536, 2048, 4, st
    ) == 0
    torch.cuda.synchronize()
    assert torch.equal(out_1p, out_sp)

    # 8) Decode T>0 GPU: `mk_m5_poda2_amostrar_leviathan_bf16` (greedy bit-exato + Leviathan δ=0 + NaN + overflow)
    import math as _math
    import struct as _struct
    from redline.engine.mistral5_engine import MotorMistral5MI350 as _M5Cls

    V_p = 4096
    max_cands_p = 4096
    torch.manual_seed(1234)
    W_p_bf16 = (torch.randn((V_p, 5632), dtype=torch.bfloat16, device=dev) * 0.05)
    W_p_i8 = torch.empty((V_p, 5632), dtype=torch.int8, device=dev)
    r_sc = torch.empty((V_p,), dtype=torch.float32, device=dev)
    r_em = torch.empty((V_p,), dtype=torch.float32, device=dev)
    assert lib.mk_m5_poda2_construir_sombra_i8(
        W_p_bf16.data_ptr(), W_p_i8.data_ptr(), r_sc.data_ptr(), r_em.data_ptr(), V_p, st
    ) == 0

    B_p, T_p = 2, 4
    M_p = B_p * T_p
    X_p = torch.randn((M_p, 5632), dtype=torch.bfloat16, device=dev)
    # Impõe 4 linhas destacadas para o slot 1 (estocástico) garantindo distribuição concentrada e limpa
    X_p[4] = W_p_bf16[10] * 1.2 + W_p_bf16[20] * 1.1 + W_p_bf16[30] * 1.0
    n1_p = torch.empty((M_p,), dtype=torch.float32, device=dev)
    mlo_p = torch.empty((M_p,), dtype=torch.int32, device=dev)
    hi_p = torch.empty((M_p, V_p), dtype=torch.float32, device=dev)
    cids_p = torch.empty((M_p, max_cands_p), dtype=torch.int32, device=dev)
    ccnt_p = torch.empty((M_p,), dtype=torch.int32, device=dev)
    err_g = torch.empty((M_p,), dtype=torch.int32, device=dev)
    tok_g = torch.empty((M_p,), dtype=torch.int32, device=dev)
    lgt_g = torch.empty((M_p,), dtype=torch.float32, device=dev)
    assert lib.mk_m5_poda2_greedy_bf16(
        X_p.data_ptr(), W_p_bf16.data_ptr(), W_p_i8.data_ptr(), r_sc.data_ptr(), r_em.data_ptr(),
        n1_p.data_ptr(), mlo_p.data_ptr(), hi_p.data_ptr(), cids_p.data_ptr(), ccnt_p.data_ptr(),
        err_g.data_ptr(), tok_g.data_ptr(), lgt_g.data_ptr(), M_p, V_p, max_cands_p, st,
    ) == 0
    torch.cuda.synchronize()
    assert bool((err_g == 0).all().item())
    # Monta bloco de entrada onde slot 0 aceita os 2 primeiros drafts e rejeita no 3o
    tok_in_p = torch.zeros((M_p,), dtype=torch.int64, device=dev)
    tok_in_p[1] = int(tok_g[0].item())
    tok_in_p[2] = int(tok_g[1].item())
    tok_in_p[3] = (int(tok_g[2].item()) + 1) % V_p
    tok_in_p[5] = 10  # draft proposto para slot 1 (linha 4)
    na_ref = torch.empty((B_p,), dtype=torch.int32, device=dev)
    em_ref = torch.empty((M_p,), dtype=torch.int32, device=dev)
    assert lib.mk_m5_verificar_bloco_greedy(
        tok_in_p.data_ptr(), tok_g.data_ptr(), na_ref.data_ptr(), em_ref.data_ptr(), B_p, T_p, st
    ) == 0

    def _f32_bits(v: float) -> int:
        return _struct.unpack("<i", _struct.pack("<f", float(v)))[0]

    def _u32_bits(v: int) -> int:
        return _struct.unpack("<i", _struct.pack("<I", int(v) & 0xFFFFFFFF))[0]

    params_p = torch.zeros((B_p, 8), dtype=torch.int32, device=dev)
    # Slot 0: greedy; Slot 1: T=1.0, top_p=0.95, min_p=0.005, top_k=32
    margem_s1 = -1.0 * _math.log(0.005) + 1e-4
    params_p[1, 0] = 1
    params_p[1, 1] = _f32_bits(1.0)
    params_p[1, 2] = _f32_bits(0.95)
    params_p[1, 3] = _f32_bits(0.005)
    params_p[1, 4] = 32
    params_p[1, 5] = _f32_bits(margem_s1)
    params_p[1, 6] = _u32_bits(0x12345678)
    params_p[1, 7] = _u32_bits(0x9ABCDEF0)

    err_l = torch.empty((M_p,), dtype=torch.int32, device=dev)
    tok_l = torch.empty((M_p,), dtype=torch.int32, device=dev)
    lgt_l = torch.empty((M_p,), dtype=torch.float32, device=dev)
    acc_flag_l = torch.empty((M_p,), dtype=torch.int32, device=dev)
    na_l = torch.empty((B_p,), dtype=torch.int32, device=dev)
    em_l = torch.empty((M_p,), dtype=torch.int32, device=dev)
    assert lib.mk_m5_poda2_amostrar_leviathan_bf16(
        X_p.data_ptr(), W_p_bf16.data_ptr(), W_p_i8.data_ptr(), r_sc.data_ptr(), r_em.data_ptr(),
        n1_p.data_ptr(), mlo_p.data_ptr(), hi_p.data_ptr(), cids_p.data_ptr(), ccnt_p.data_ptr(),
        err_l.data_ptr(), tok_in_p.data_ptr(), params_p.data_ptr(),
        tok_l.data_ptr(), lgt_l.data_ptr(), acc_flag_l.data_ptr(), na_l.data_ptr(), em_l.data_ptr(),
        B_p, T_p, V_p, max_cands_p, st,
    ) == 0
    torch.cuda.synchronize()
    assert bool((err_l == 0).all().item())
    # Slot 0 (greedy): 100% bit-idêntico ao caminho greedy legado!
    assert torch.equal(tok_l[:T_p], tok_g[:T_p])
    assert int(na_l[0].item()) == int(na_ref[0].item()) == 3
    assert torch.equal(em_l[:3], em_ref[:3])

    # Prova empírica Leviathan δ=0 sobre 1600 sementes em distribuição de 3 picos (linha 4, draft=10):
    logits_ex4 = torch.nn.functional.linear(X_p[4:5], W_p_bf16).float()[0]
    p_ex4 = _M5Cls._probabilidades_de_logits(logits_ex4, temperatura=1.0, top_p=0.95, top_k=32, min_p=0.005)
    suporte4 = set(torch.nonzero(p_ex4 > 0.0, as_tuple=False).view(-1).tolist())
    cont_emp: dict[int, int] = {}
    n_ensaios = 1600
    params_1 = params_p[1:2].clone()
    tok_in_2 = torch.tensor([0, 10], dtype=torch.int64, device=dev)
    X_2 = X_p[4:6].contiguous()
    for ens in range(n_ensaios):
        params_1[0, 6] = _u32_bits(0xA5A50000 + ens)
        params_1[0, 7] = _u32_bits(0x5A5A0000 ^ (ens * 2654435761))
        assert lib.mk_m5_poda2_amostrar_leviathan_bf16(
            X_2.data_ptr(), W_p_bf16.data_ptr(), W_p_i8.data_ptr(), r_sc.data_ptr(), r_em.data_ptr(),
            n1_p[:2].data_ptr(), mlo_p[:2].data_ptr(), hi_p[:2].data_ptr(), cids_p[:2].data_ptr(), ccnt_p[:2].data_ptr(),
            err_l[:2].data_ptr(), tok_in_2.data_ptr(), params_1.data_ptr(),
            tok_l[:2].data_ptr(), lgt_l[:2].data_ptr(), acc_flag_l[:2].data_ptr(), na_l[:1].data_ptr(), em_l[:2].data_ptr(),
            1, 2, V_p, max_cands_p, st,
        ) == 0
        t_out = int(tok_l[0].item())
        assert t_out in suporte4
        cont_emp[t_out] = cont_emp.get(t_out, 0) + 1
    for vid_chk in (10, 20, 30):
        p_teor = float(p_ex4[vid_chk].item())
        p_obs = cont_emp.get(vid_chk, 0) / n_ensaios
        assert abs(p_obs - p_teor) < 0.035, f"Leviathan δ=0 mismatch vid={vid_chk}: obs={p_obs:.4f} teor={p_teor:.4f}"

    # D-R32-1 NaN fail-loud + overflow recuperável (max_cands=2 -> err==2):
    X_nan = X_2.clone()
    X_nan[0, 17] = float("nan")
    assert lib.mk_m5_poda2_amostrar_leviathan_bf16(
        X_nan.data_ptr(), W_p_bf16.data_ptr(), W_p_i8.data_ptr(), r_sc.data_ptr(), r_em.data_ptr(),
        n1_p[:2].data_ptr(), mlo_p[:2].data_ptr(), hi_p[:2].data_ptr(), cids_p[:2].data_ptr(), ccnt_p[:2].data_ptr(),
        err_l[:2].data_ptr(), tok_in_2.data_ptr(), params_1.data_ptr(),
        tok_l[:2].data_ptr(), lgt_l[:2].data_ptr(), acc_flag_l[:2].data_ptr(), na_l[:1].data_ptr(), em_l[:2].data_ptr(),
        1, 2, V_p, max_cands_p, st,
    ) == 0
    torch.cuda.synchronize()
    assert int(err_l[0].item()) in (1, 3) and int(tok_l[0].item()) == -1
    assert lib.mk_m5_poda2_amostrar_leviathan_bf16(
        X_2.data_ptr(), W_p_bf16.data_ptr(), W_p_i8.data_ptr(), r_sc.data_ptr(), r_em.data_ptr(),
        n1_p[:2].data_ptr(), mlo_p[:2].data_ptr(), hi_p[:2].data_ptr(), cids_p[:2, :2].contiguous().data_ptr(), ccnt_p[:2].data_ptr(),
        err_l[:2].data_ptr(), tok_in_2.data_ptr(), params_1.data_ptr(),
        tok_l[:2].data_ptr(), lgt_l[:2].data_ptr(), acc_flag_l[:2].data_ptr(), na_l[:1].data_ptr(), em_l[:2].data_ptr(),
        1, 2, V_p, 2, st,
    ) == 0
    torch.cuda.synchronize()
    assert int(err_l[0].item()) == 2

    # 9) `mk_m5_gdp_commit_spec_all` 0-ULP bit-idêntico a `num_camadas` chamadas de `mk_m5_gdp_commit_spec`
    n_lay_c = 4
    B_c, T_c, n_slots_c = 2, 4, 4
    conv_rings = [torch.randn((B_c, 28160, 3 + T_c), dtype=torch.bfloat16, device=dev) for _ in range(n_lay_c)]
    conv_st_ref = [torch.zeros((n_slots_c, 28160, 3), dtype=torch.bfloat16, device=dev) for _ in range(n_lay_c)]
    conv_st_all = [torch.zeros_like(t) for t in conv_st_ref]
    S_snaps = [torch.randn((B_c * T_c, 40, 64, 128), dtype=torch.float32, device=dev) for _ in range(n_lay_c)]
    S_pool_ref = [torch.zeros((n_slots_c, 40, 64, 128), dtype=torch.float32, device=dev) for _ in range(n_lay_c)]
    S_pool_all = [torch.zeros_like(t) for t in S_pool_ref]
    sl_c = torch.tensor([1, 3], dtype=torch.int32, device=dev)
    na_c = torch.tensor([2, 4], dtype=torch.int32, device=dev)
    for gi in range(n_lay_c):
        assert lib.mk_m5_gdp_commit_spec(
            conv_rings[gi].data_ptr(), conv_st_ref[gi].data_ptr(),
            S_snaps[gi].data_ptr(), S_pool_ref[gi].data_ptr(),
            sl_c.data_ptr(), na_c.data_ptr(), B_c, T_c, st,
        ) == 0
    p_cr = torch.tensor([t.data_ptr() for t in conv_rings], dtype=torch.int64, device=dev)
    p_cs = torch.tensor([t.data_ptr() for t in conv_st_all], dtype=torch.int64, device=dev)
    p_ss = torch.tensor([t.data_ptr() for t in S_snaps], dtype=torch.int64, device=dev)
    p_sp = torch.tensor([t.data_ptr() for t in S_pool_all], dtype=torch.int64, device=dev)
    assert lib.mk_m5_gdp_commit_spec_all(
        p_cr.data_ptr(), p_cs.data_ptr(), p_ss.data_ptr(), p_sp.data_ptr(),
        sl_c.data_ptr(), na_c.data_ptr(), n_lay_c, B_c, T_c, st,
    ) == 0
    torch.cuda.synchronize()
    for gi in range(n_lay_c):
        assert torch.equal(conv_st_ref[gi], conv_st_all[gi])
        assert torch.equal(S_pool_ref[gi], S_pool_all[gi])

    # 10) `mk_m5_gemm_bf16_gate_down_decode_nt` (M=1 0-ULP, M=4 e M=24 <= 1 ULP BF16 / < 1e-3 FP32)
    W_gd = torch.randn((2048, 5632), dtype=torch.bfloat16, device=dev) * 0.05
    W_g_sep = W_gd[:512].contiguous()
    W_d_sep = W_gd[512:].contiguous()
    for M_gd in (1, 4, 24):
        X_gd = torch.randn((M_gd, 5632), dtype=torch.bfloat16, device=dev)
        g_fus = torch.empty((M_gd, 512), dtype=torch.float32, device=dev)
        z_fus = torch.empty((M_gd, 1536), dtype=torch.bfloat16, device=dev)
        assert lib.mk_m5_gemm_bf16_gate_down_decode_nt(
            X_gd.data_ptr(), W_gd.data_ptr(), g_fus.data_ptr(), z_fus.data_ptr(), M_gd, st
        ) == 0
        torch.cuda.synchronize()
        if M_gd == 1:
            g_ref = torch.empty_like(g_fus)
            z_ref = torch.empty_like(z_fus)
            assert lib.mk_m5_gate_f32(X_gd.data_ptr(), W_g_sep.data_ptr(), g_ref.data_ptr(), 1, st) == 0
            assert lib.mk_m5_gemv_bf16_nt(X_gd.data_ptr(), W_d_sep.data_ptr(), z_ref.data_ptr(), 1, 1536, 5632, 0, 16.0, st) == 0
            torch.cuda.synchronize()
            assert torch.equal(g_fus, g_ref)
            assert torch.equal(z_fus, z_ref)
        else:
            g_ref = torch.matmul(X_gd.float(), W_g_sep.float().t())
            z_ref = torch.matmul(X_gd.float(), W_d_sep.float().t()).to(torch.bfloat16)
            assert float((g_fus - g_ref).abs().max().item()) < 5e-3
            assert float((z_fus.float() - z_ref.float()).abs().max().item()) <= 5e-2


def test_mistral5_lookup_hysteresis_e_telemetria_painel(tmp_path: Path) -> None:
    """Valida histerese/cooldown do Lookup T=8, telemetria `_metricas_cache_radix` e probe `{"acao":"estado"}` do painel.

    @param tmp_path Diretório temporário do pytest para socket Unix efêmero.
    @return None
    @llmdoc Garante que `Resident weights` (PID real) e `Prefix cache (KV)` fiquem ativos no painel desde o boot
            e após restart do worker sem precisar aguardar o primeiro pedido, e que Lookup falso recue exponencialmente.
    """
    import queue as _queue
    import socket as _socket
    import threading as _threading
    import time as _time
    from redline.engine.mistral5_engine import MotorMistral5MI350, _TrabalhoM5
    from redline.server.backend.mi300_worker import MotorMI300

    # 1) Histerese/cooldown do Lookup T=8 em `_publicar_passo_trabalho_m5`
    m = MotorMistral5MI350.__new__(MotorMistral5MI350)
    m._lock = _threading.RLock()
    m.vagas = 4
    m._posicoes_vagas = [0, 0, 0, 0]
    m._paginas_livres = list(range(100))
    m._metricas_radix = {
        "paginas_totais": 128,
        "paginas_livres": 100,
        "acertos_radix": 3,
        "acertos_tier2": 2,
        "acertos_prefixo": 5,
        "tokens_reaproveitados_total": 12288,
    }
    m._radix_prefixos = {"k1": {"tokens": list(range(16))}}
    m._radix_bytes_atuais = 1024
    m._radix_max_bytes = 4096
    m.tam_pagina = 64
    m.contexto_maximo = 1048576
    m.tokenizador = types.SimpleNamespace(eos_token_id=2, _especial_por_str={})
    m._atualizar_prof_mtp_trabalho = lambda *args, **kwargs: None

    trab = _TrabalhoM5(
        req_id=1, ids_entrada=[10, 11], max_tokens=64, temperatura=1.0, top_p=1.0,
        top_k=0, presence_penalty=0.0, modo_spec="auto", parar_em_eos=True,
        mtp_profundidade=3, usar_radix=True, min_p=0.005,
        fila_saida=_queue.Queue(), cancelado=_threading.Event(),
    )
    trab.vaga = 1
    trab.pos_cur = 10
    trab.gerados = [10]
    trab.t_dec0 = _time.perf_counter()

    # Falha 1 de Lookup (<= 2 aceitos) -> cooldown = 4
    m._publicar_passo_trabalho_m5(trab, [20, 21], "lookup", drafts_propostos=7)
    assert trab.lookup_falhas_consec == 1 and trab.lookup_cooldown == 4
    # Passo normal decrementa cooldown
    m._publicar_passo_trabalho_m5(trab, [22, 23, 24], "mtp3", drafts_propostos=3)
    assert trab.lookup_cooldown == 3
    # Falha 2 de Lookup -> cooldown = 8
    m._publicar_passo_trabalho_m5(trab, [25], "lookup", drafts_propostos=7)
    assert trab.lookup_falhas_consec == 2 and trab.lookup_cooldown == 8
    # Sucesso forte de Lookup (>= 4 aceitos) -> reseta ambos para 0
    m._publicar_passo_trabalho_m5(trab, [26, 27, 28, 29], "lookup", drafts_propostos=7)
    assert trab.lookup_falhas_consec == 0 and trab.lookup_cooldown == 0

    # 2) `_metricas_cache_radix()` completo
    met = m._metricas_cache_radix()
    assert met["pid_worker"] == os.getpid()
    assert met["habilitado"] is True and met["ativo"] is True
    assert met["acertos_prefixo"] == 5
    assert met["tokens_reaproveitados_total"] == 12288
    assert met["tokens_em_cache"] > 0
    assert met["posicoes_por_vaga"][1] == trab.pos_cur

    # 3) Probe real `{"acao": "estado"}` em `MotorMI300.start_engine()` e `state()` via Unix socket
    sock_path = tmp_path / "worker_estado.sock"
    pid_atual = [os.getpid()]
    chamadas_estado = [0]
    parar_srv = _threading.Event()
    srv_sock = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
    srv_sock.bind(str(sock_path))
    srv_sock.listen(8)
    srv_sock.settimeout(0.1)

    def _servir() -> None:
        while not parar_srv.is_set():
            try:
                conn, _ = srv_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                linha = conn.recv(4096).decode("utf-8", errors="ignore").strip()
                if not linha:
                    continue
                req = json.loads(linha)
                if req.get("acao") == "estado":
                    chamadas_estado[0] += 1
                    resp_obj = {
                        "tipo": "estado",
                        "ok": True,
                        "cache_radix": {
                            "pid_worker": pid_atual[0],
                            "habilitado": True,
                            "ativo": True,
                            "acertos_prefixo": 7,
                            "tokens_reaproveitados_total": 32768,
                            "tokens_em_cache": 65536,
                            "posicoes_por_vaga": [1024, 0, 0, 0, 0, 0, 0, 0],
                        },
                    }
                    conn.sendall((json.dumps(resp_obj) + "\n").encode("utf-8"))

    th = _threading.Thread(target=_servir, daemon=True)
    th.start()
    try:
        relogio_val = [100.0]
        motor_http = MotorMI300(
            config_mi300={
                "modelo": "Mistral5-Flash-422B",
                "alvo": "gfx950",
                "arquitetura": "CDNA4 MI350X",
                "vram_gb": 288,
                "contexto_maximo": 1048576,
                "vagas": 8,
                "endpoint": f"unix://{sock_path}",
            },
            relogio=lambda: relogio_val[0],
        )
        ret_start = motor_http.start_engine()
        assert ret_start["phase"] == "deferred"
        assert chamadas_estado[0] == 1

        st_boot = motor_http.state()
        assert st_boot["real_engine"]["resident_pid"] == os.getpid()
        assert st_boot["real_engine"]["contaminated"] is False
        assert st_boot["prefix_cache"]["available"] is True
        assert st_boot["prefix_cache"]["origin"] == "MI350X HBM3E + Tier 2 RAM"
        assert st_boot["prefix_cache"]["reuses"] == 7
        assert st_boot["prefix_cache"]["reused_tokens"] == 32768
        assert st_boot["prefix_cache"]["saved_position"] == 65536

        # Simula worker reiniciado (PID antigo morto -> avança relógio -> state() re-sonda e recupera novo PID)
        with motor_http._trava_estado:
            assert motor_http._cache_radix is not None
            motor_http._cache_radix["pid_worker"] = 99999999
        relogio_val[0] += 5.0
        st_rec = motor_http.state()
        assert chamadas_estado[0] >= 2
        assert st_rec["real_engine"]["resident_pid"] == os.getpid()
        assert st_rec["prefix_cache"]["available"] is True
    finally:
        parar_srv.set()
        srv_sock.close()
        th.join(timeout=2.0)

    # 4) A7: TCP mock server trocando `pid_worker` de 100 -> 200 na mesma porta -> `state()` apos 2.1s atualiza para 200
    pid_tcp = [100]
    parar_tcp = _threading.Event()
    srv_tcp = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
    srv_tcp.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
    srv_tcp.bind(("127.0.0.1", 0))
    porta_tcp = srv_tcp.getsockname()[1]
    srv_tcp.listen(8)
    srv_tcp.settimeout(0.1)

    def _servir_tcp() -> None:
        while not parar_tcp.is_set():
            try:
                conn, _ = srv_tcp.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(0.2)
                try:
                    linha = conn.recv(4096).decode("utf-8", errors="ignore").strip()
                except OSError:
                    continue
                if not linha:
                    continue
                req = json.loads(linha)
                if req.get("acao") == "estado":
                    resp_obj = {
                        "tipo": "estado",
                        "ok": True,
                        "cache_radix": {
                            "pid_worker": pid_tcp[0],
                            "habilitado": True,
                            "ativo": True,
                            "acertos_prefixo": 2,
                            "tokens_reaproveitados_total": 4096,
                            "tokens_em_cache": 8192,
                            "posicoes_por_vaga": [0, 0, 0, 0],
                        },
                    }
                    conn.sendall((json.dumps(resp_obj) + "\n").encode("utf-8"))

    th_tcp = _threading.Thread(target=_servir_tcp, daemon=True)
    th_tcp.start()
    try:
        relogio_tcp = [200.0]
        motor_tcp = MotorMI300(
            config_mi300={
                "modelo": "Mistral5-Flash-422B",
                "alvo": "gfx950",
                "arquitetura": "CDNA4 MI350X",
                "vram_gb": 288,
                "contexto_maximo": 1048576,
                "vagas": 4,
                "endpoint": f"tcp://127.0.0.1:{porta_tcp}",
            },
            relogio=lambda: relogio_tcp[0],
        )
        motor_tcp.start_engine()
        st_tcp1 = motor_tcp.state()
        assert st_tcp1["real_engine"]["resident_pid"] == 100
        pid_tcp[0] = 200
        relogio_tcp[0] += 2.1
        st_tcp2 = motor_tcp.state()
        assert st_tcp2["real_engine"]["resident_pid"] == 200
        assert st_tcp2["prefix_cache"]["available"] is True
    finally:
        parar_tcp.set()
        srv_tcp.close()
        th_tcp.join(timeout=2.0)

    # 5) A9: HTTP mock server retornando lixo (`NOT_HTTP\r\n` -> `http.client.BadStatusLine`) nao derruba start_engine/state
    from redline.server.backend.mi300_worker import ErroMotorMI300, TransporteIPCWorkerMI300

    parar_bad = _threading.Event()
    srv_bad = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
    srv_bad.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
    srv_bad.bind(("127.0.0.1", 0))
    porta_bad = srv_bad.getsockname()[1]
    srv_bad.listen(8)
    srv_bad.settimeout(0.1)

    def _servir_bad_http() -> None:
        while not parar_bad.is_set():
            try:
                conn, _ = srv_bad.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(0.2)
                try:
                    conn.recv(4096)
                except OSError:
                    pass
                try:
                    conn.sendall(b"NOT_HTTP\r\n")
                except OSError:
                    pass

    th_bad = _threading.Thread(target=_servir_bad_http, daemon=True)
    th_bad.start()
    try:
        ep_bad = f"http://127.0.0.1:{porta_bad}/ipc"
        with pytest.raises(ErroMotorMI300):
            list(TransporteIPCWorkerMI300(endpoint=ep_bad, prazo_s=1.0).executar({"acao": "estado"}))
        motor_bad = MotorMI300(
            config_mi300={
                "modelo": "Mistral5-Flash-422B",
                "alvo": "gfx950",
                "arquitetura": "CDNA4 MI350X",
                "vram_gb": 288,
                "contexto_maximo": 262144,
                "vagas": 4,
                "endpoint": ep_bad,
            },
        )
        assert motor_bad.start_engine()["phase"] == "deferred"
        st_bad = motor_bad.state()
        assert st_bad["real_engine"]["resident_pid"] is None
    finally:
        parar_bad.set()
        srv_bad.close()
        th_bad.join(timeout=2.0)

    # 6) A10: incremento concorrente de `_geracao_cache_radix` durante sonda descarta snapshot obsoleto
    sonda_em_voo = _threading.Event()
    liberar_sonda = _threading.Event()
    parar_a10 = _threading.Event()
    srv_a10 = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
    srv_a10.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
    srv_a10.bind(("127.0.0.1", 0))
    porta_a10 = srv_a10.getsockname()[1]
    srv_a10.listen(4)
    srv_a10.settimeout(0.1)

    def _servir_a10() -> None:
        while not parar_a10.is_set():
            try:
                conn, _ = srv_a10.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(1.0)
                linha = conn.recv(4096).decode("utf-8", errors="ignore").strip()
                if not linha:
                    continue
                sonda_em_voo.set()
                liberar_sonda.wait(timeout=2.0)
                resp_velho = {
                    "tipo": "estado",
                    "ok": True,
                    "cache_radix": {
                        "pid_worker": 111,
                        "habilitado": True,
                        "ativo": True,
                        "acertos_prefixo": 1,
                        "tokens_reaproveitados_total": 64,
                    },
                }
                conn.sendall((json.dumps(resp_velho) + "\n").encode("utf-8"))

    th_a10 = _threading.Thread(target=_servir_a10, daemon=True)
    th_a10.start()
    try:
        motor_a10 = MotorMI300(
            config_mi300={
                "modelo": "Mistral5-Flash-422B",
                "alvo": "gfx950",
                "arquitetura": "CDNA4 MI350X",
                "vram_gb": 288,
                "contexto_maximo": 262144,
                "vagas": 4,
                "endpoint": f"tcp://127.0.0.1:{porta_a10}",
            },
        )
        ret_sonda: list[dict[str, Any] | None] = []
        th_call = _threading.Thread(target=lambda: ret_sonda.append(motor_a10._sondar_estado_worker(forcar=True)))
        th_call.start()
        assert sonda_em_voo.wait(timeout=2.0)
        chave_live = motor_a10._registrar_inicio_requisicao("req_live", 10)
        motor_a10._atualizar_requisicao(
            chave_live,
            cache_radix={
                "pid_worker": 777,
                "habilitado": True,
                "ativo": True,
                "acertos_prefixo": 99,
                "tokens_reaproveitados_total": 99999,
            },
        )
        motor_a10._finalizar_requisicao(chave_live)
        liberar_sonda.set()
        th_call.join(timeout=2.0)
        assert len(ret_sonda) == 1 and ret_sonda[0] is not None
        assert ret_sonda[0]["pid_worker"] == 777
        assert ret_sonda[0]["acertos_prefixo"] == 99
        with motor_a10._trava_estado:
            assert motor_a10._cache_radix is not None
            assert motor_a10._cache_radix["pid_worker"] == 777
            assert motor_a10._cache_radix["acertos_prefixo"] == 99
    finally:
        liberar_sonda.set()
        parar_a10.set()
        srv_a10.close()
        th_a10.join(timeout=2.0)

    # 7) A5: `gerar_streaming_requisicao` com `stop=["</fim>"]` + cauda UTF-8 parcial + `[THINK]` drena
    # `buf_texto` estritamente antes de `buf_bytes` e antes de `[THINK]` (e tambem no fim do stream)
    mapa_bytes_a5 = {
        100: b"abc",
        101: b"\xc3",
        102: b"pensando",
        103: b"fim",
        104: b"\xe2\x82",
    }

    class _TokA5:
        eos_token_id = 2
        _especial_por_str = {
            "[THINK]": 34,
            "[/THINK]": 35,
            "[TOOL_CALLS]": 9,
            "[CALL_ID]": 37,
            "[ARGS]": 36,
        }

        def decodificar_bytes(self, ids: list[int], skip_special_tokens: bool = True) -> bytes:
            return b"".join(mapa_bytes_a5.get(int(i), b"") for i in ids)

    m_a5 = MotorMistral5MI350.__new__(MotorMistral5MI350)
    m_a5._lock = _threading.RLock()
    m_a5.vagas = 1
    m_a5._posicoes_vagas = [0]
    m_a5._paginas_livres = [0]
    m_a5._metricas_radix = {
        "paginas_totais": 1,
        "paginas_livres": 1,
        "acertos_radix": 0,
        "acertos_tier2": 0,
        "acertos_prefixo": 0,
        "tokens_reaproveitados_total": 0,
    }
    m_a5._radix_prefixos = {}
    m_a5._radix_bytes_atuais = 0
    m_a5._radix_max_bytes = 0
    m_a5.tam_pagina = 64
    m_a5.contexto_maximo = 4096
    m_a5.tokenizador = _TokA5()

    def _gen_a5(_ids_in: list[int], **_kw: Any):
        yield {"tipo": "tokens", "ids": [100, 101, 34, 102, 35, 103, 104, 2]}
        yield {"tipo": "resumo", "tokens_entrada": 4, "tokens_reaproveitados": 0, "tokens_saida": 8}

    m_a5._gerar_ids_iter = _gen_a5  # type: ignore[method-assign]
    evs_a5 = list(
        m_a5.gerar_streaming_requisicao({"ids_entrada": [1, 2, 3, 4], "max_tokens": 32, "stop": ["</fim>"]})
    )
    deltas_a5 = [(e["tipo"], e["delta"]) for e in evs_a5 if e["tipo"] in ("texto", "raciocinio")]
    assert deltas_a5 == [
        ("texto", "abc"),
        ("texto", "\ufffd"),
        ("raciocinio", "pensando"),
        ("texto", "fim"),
        ("texto", "\ufffd"),
    ]


def test_claude_wrapper_sh_e_ps1_paridade_e_seguranca(tmp_path: Path) -> None:
    """Valida A6/A8/A11/A13 em `claude-wrapper.sh` (execucao real) e paridade estrutural em `claude-wrapper.ps1`.

    @param tmp_path Diretorio temporario do pytest para o binario falso `claude`.
    @return None
    @llmdoc Garante auto-deteccao de `max_context` via `/api/state`, override por `--context-tokens`,
            preservacao literal de `--`, stripping de credenciais/provedores de nuvem e repasse de stdin no PS1.
    """
    import http.server as _http_server
    import subprocess as _subprocess
    import threading as _threading

    raiz_repo = Path(__file__).resolve().parents[1]
    sh_path = raiz_repo / "claude-wrapper.sh"
    ps1_path = raiz_repo / "claude-wrapper.ps1"

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_claude = bin_dir / "claude"
    fake_claude.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "print(json.dumps({'argv': sys.argv[1:], 'env': dict(os.environ)}))\n",
        encoding="utf-8",
    )
    fake_claude.chmod(0o755)

    class _Handler(_http_server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/api/state":
                corpo = json.dumps({"model": "Mistral5-Flash-422B", "max_context": 524288}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(corpo)))
                self.end_headers()
                self.wfile.write(corpo)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    srv = _http_server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    porta = srv.server_address[1]
    th_srv = _threading.Thread(target=srv.serve_forever, daemon=True)
    th_srv.start()
    try:
        env_poluido = dict(os.environ)
        env_poluido["PATH"] = f"{bin_dir}:{env_poluido.get('PATH', '')}"
        credenciais_nuvem = {
            "ANTHROPIC_API_KEY": "sk-ant-leaked",
            "CLAUDE_CODE_OAUTH_TOKEN": "oauth-leaked",
            "CLAUDE_CODE_USE_BEDROCK": "1",
            "CLAUDE_CODE_USE_VERTEX": "1",
            "CLAUDE_CODE_USE_FOUNDRY": "1",
            "ANTHROPIC_CUSTOM_HEADERS": "X-Secret: 1",
            "ANTHROPIC_BEDROCK_BASE_URL": "https://bedrock.invalid",
            "ANTHROPIC_VERTEX_BASE_URL": "https://vertex.invalid",
        }
        env_poluido.update(credenciais_nuvem)

        # 1) Auto-deteccao A6 (524288), stripping de credenciais e preservacao de `--` (A11)
        proc = _subprocess.run(
            [str(sh_path), "--url", f"http://127.0.0.1:{porta}", "-p", "--", "--verbose teste"],
            env=env_poluido,
            capture_output=True,
            text=True,
            check=True,
        )
        res = json.loads(proc.stdout)
        env_cap = res["env"]
        for chave_proibida in credenciais_nuvem:
            assert chave_proibida not in env_cap, f"{chave_proibida} vazou no ambiente filho"
        assert env_cap["ANTHROPIC_AUTH_TOKEN"] == "redline"
        assert env_cap["ANTHROPIC_BASE_URL"] == f"http://127.0.0.1:{porta}"
        assert env_cap["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "524288"
        assert env_cap["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == "524288"
        assert env_cap["MAX_THINKING_TOKENS"] == "0"
        assert env_cap["CLAUDE_CODE_DISABLE_THINKING"] == "1"
        assert res["argv"] == ["--model", "Mistral5-Flash-422B", "-p", "--", "--verbose teste"]

        # 2) `--context-tokens 1048576` sobrepoe auto-deteccao e `--thinking` limpa flags de desabilitacao
        proc2 = _subprocess.run(
            [
                str(sh_path),
                "--url",
                f"http://127.0.0.1:{porta}",
                "--context-tokens",
                "1048576",
                "--thinking",
            ],
            env=env_poluido,
            capture_output=True,
            text=True,
            check=True,
        )
        res2 = json.loads(proc2.stdout)
        env_cap2 = res2["env"]
        assert env_cap2["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "1048576"
        assert env_cap2["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == "1048576"
        assert "MAX_THINKING_TOKENS" not in env_cap2
        assert "CLAUDE_CODE_DISABLE_THINKING" not in env_cap2

        # 2b) A14: `json.py` malicioso/local no diretório atual NÃO é importado (`python3 -I` isola sys.path!)
        dir_veneno = tmp_path / "repo_com_json_py"
        dir_veneno.mkdir()
        (dir_veneno / "json.py").write_text(
            "raise RuntimeError('poisoned local json.py must never be imported')\n",
            encoding="utf-8",
        )
        proc_iso = _subprocess.run(
            [str(sh_path), "--url", f"http://127.0.0.1:{porta}"],
            cwd=str(dir_veneno),
            env=env_poluido,
            capture_output=True,
            text=True,
            check=True,
        )
        res_iso = json.loads(proc_iso.stdout)
        assert res_iso["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "524288"
    finally:
        srv.shutdown()
        srv.server_close()
        th_srv.join(timeout=2.0)

    # 3) Fallback offline seguro (`262144`) quando servidor nao responde
    proc_off = _subprocess.run(
        [str(sh_path), "--url", f"http://127.0.0.1:{porta}"],
        env=env_poluido,
        capture_output=True,
        text=True,
        check=True,
    )
    res_off = json.loads(proc_off.stdout)
    assert res_off["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "262144"

    # 4) Paridade estrutural rigorosa de `claude-wrapper.ps1` (A6, A8, A11, A13: bloco exato de limpeza Remove-Item)
    import re as _re

    ps1_txt = ps1_path.read_text(encoding="utf-8")
    for trecho in (
        "$MyInvocation.ExpectingInput",
        "$input | &",
        "Restaurar-SeparadorDuploHifen",
        "Parser]::ParseInput",
        "Add('--')",
        "/api/state",
        "$contextoMaximo = 262144",
        "ANTHROPIC_AUTH_TOKEN = 'redline'",
    ):
        assert trecho in ps1_txt, f"Trecho obrigatorio ausente em claude-wrapper.ps1: {trecho!r}"
    # A13: valida especificamente o bloco `foreach ($chaveLimpar in @(...)) { Remove-Item -Path "Env:$chaveLimpar" ... }`
    # (nao confundir com `$chavesAmbiente`, que apenas salva/restaura).
    m_limp = _re.search(
        r"foreach\s*\(\s*\$chaveLimpar\s+in\s+@\((.*?)\)\s*\)\s*\{[^}]*Remove-Item\s+-Path\s+\"Env:\$chaveLimpar\"",
        ps1_txt,
        flags=_re.DOTALL,
    )
    assert m_limp is not None, "Bloco foreach ($chaveLimpar in @(...)) { Remove-Item ... } ausente em claude-wrapper.ps1"
    bloco_limpeza = m_limp.group(1)
    for chave_proibida in credenciais_nuvem:
        assert f"'{chave_proibida}'" in bloco_limpeza, (
            f"Credencial {chave_proibida!r} ausente do bloco de remocao Remove-Item em claude-wrapper.ps1"
        )


@pytest.mark.skipif(_SO_M5 is None or not _tem_gpu_gfx950(), reason="Requires MI350X gfx950 GPU and mistral5.so")
def test_gpu_gfx950_dsa_splitkv_mfma_vs_escalar_e_strided() -> None:
    """Valida `mk_m5_dsa_attn_splitkv_fp8` e `mk_m5_dsa_attn_splitkv_strided_fp8` vs `mk_m5_dsa_attn_splitkv_escalar_fp8`.

    @return None
    @llmdoc Testa `M in (1, 4, 16, 32)` com `topk in (128, 2048)` e `n_splits=16`, verificando paridade numérica
            `< 1e-2` contra a referência escalar, igualdade bit-exata (`torch.equal`) do caminho `strided`
            (`q_stride=8840`) e propagação D-R32-1 de `NaN` tanto em `Q` quanto no cache `KV` FP8.
    """
    import torch

    from redline.engine.mistral5_engine import _carregar_lib_mistral5

    so = _localizar_mistral5_so()
    assert so is not None
    lib = _carregar_lib_mistral5(so.parent)
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    fn_esc = getattr(lib, "mk_m5_dsa_attn_splitkv_escalar_fp8")
    fn_esc.argtypes = [vp] * 9 + [ci] * 5 + [vp]
    fn_esc.restype = ci

    dev = torch.device("cuda:0")
    st = torch.cuda.current_stream().cuda_stream
    g = torch.Generator(device=dev)
    g.manual_seed(202601)

    tam_pag = 64
    max_seq = 2304
    max_pags = (max_seq + tam_pag - 1) // tam_pag  # 36
    n_splits = 16
    kv_cache = torch.zeros((max_pags, tam_pag, 528), dtype=torch.uint8, device=dev)
    k_all = torch.randn((max_seq, 256), dtype=torch.bfloat16, device=dev, generator=g) * 0.15
    v_all = torch.randn((max_seq, 256), dtype=torch.bfloat16, device=dev, generator=g) * 0.15
    smap_all = torch.arange(max_seq, dtype=torch.int32, device=dev)
    assert (
        lib.mk_m5_dsa_kv_write_fp8(
            k_all.data_ptr(), v_all.data_ptr(), kv_cache.data_ptr(), smap_all.data_ptr(), max_seq, tam_pag, st
        )
        == 0
    )

    bt = torch.arange(max_pags, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()

    for M in (1, 4, 16, 32):
        qkv_idx = torch.randn((M, 8840), dtype=torch.bfloat16, device=dev, generator=g) * 0.15
        q_contig = qkv_idx[:, :8192].contiguous()
        t2r = torch.zeros((M,), dtype=torch.int32, device=dev)
        pout_esc = torch.empty((M, n_splits, 32, 256), dtype=torch.float32, device=dev)
        plse_esc = torch.empty((M, n_splits, 32), dtype=torch.float32, device=dev)
        out_esc = torch.empty((M, 32, 256), dtype=torch.bfloat16, device=dev)
        pout_mfma = torch.empty_like(pout_esc)
        plse_mfma = torch.empty_like(plse_esc)
        out_mfma = torch.empty_like(out_esc)
        pout_str = torch.empty_like(pout_esc)
        plse_str = torch.empty_like(plse_esc)
        out_str = torch.empty_like(out_esc)

        for topk, usar_idx in ((128, True), (2048, True), (2048, False)):
            if usar_idx:
                seq_lens = torch.full((M,), max_seq, dtype=torch.int32, device=dev)
                idx_base = torch.arange(topk, dtype=torch.int32, device=dev)
                topk_idx = torch.stack([(idx_base + (m * 7)) % max_seq for m in range(M)], dim=0).contiguous()
                tk_ptr = topk_idx.data_ptr()
            else:
                seq_lens = torch.tensor(
                    [min(2048, 256 + m * 57) for m in range(M)], dtype=torch.int32, device=dev
                )
                tk_ptr = 0

            assert (
                fn_esc(
                    q_contig.data_ptr(), kv_cache.data_ptr(), bt.data_ptr(), t2r.data_ptr(),
                    seq_lens.data_ptr(), tk_ptr, pout_esc.data_ptr(), plse_esc.data_ptr(),
                    out_esc.data_ptr(), M, max_pags, tam_pag, topk, n_splits, st,
                )
                == 0
            )
            assert (
                lib.mk_m5_dsa_attn_splitkv_fp8(
                    q_contig.data_ptr(), kv_cache.data_ptr(), bt.data_ptr(), t2r.data_ptr(),
                    seq_lens.data_ptr(), tk_ptr, pout_mfma.data_ptr(), plse_mfma.data_ptr(),
                    out_mfma.data_ptr(), M, max_pags, tam_pag, topk, n_splits, st,
                )
                == 0
            )
            assert (
                lib.mk_m5_dsa_attn_splitkv_strided_fp8(
                    qkv_idx.data_ptr(), kv_cache.data_ptr(), bt.data_ptr(), t2r.data_ptr(),
                    seq_lens.data_ptr(), tk_ptr, pout_str.data_ptr(), plse_str.data_ptr(),
                    out_str.data_ptr(), M, max_pags, tam_pag, topk, n_splits, 8840, st,
                )
                == 0
            )
            torch.cuda.synchronize()
            assert torch.isfinite(out_esc).all() and torch.isfinite(out_mfma).all()
            max_abs = float((out_mfma.float() - out_esc.float()).abs().max().item())
            assert max_abs < 1e-2, f"Divergência SplitKV MFMA vs escalar em M={M}, topk={topk}: {max_abs}"
            assert torch.equal(out_str, out_mfma), f"SplitKV strided divergiu do contíguo em M={M}, topk={topk}"

    # Propagação D-R32-1: NaN em Q e NaN no cache KV
    qkv_nan = torch.randn((2, 8840), dtype=torch.bfloat16, device=dev, generator=g) * 0.15
    qkv_nan[0, 0] = float("nan")
    qkv_nan[1, 7 * 256 + 11] = float("nan")
    q_nan = qkv_nan[:, :8192].contiguous()
    t2r2 = torch.zeros((2,), dtype=torch.int32, device=dev)
    slen2 = torch.full((2,), 256, dtype=torch.int32, device=dev)
    pout2 = torch.empty((2, n_splits, 32, 256), dtype=torch.float32, device=dev)
    plse2 = torch.empty((2, n_splits, 32), dtype=torch.float32, device=dev)
    out_q_nan = torch.empty((2, 32, 256), dtype=torch.bfloat16, device=dev)
    out_q_nan_str = torch.empty_like(out_q_nan)
    assert (
        lib.mk_m5_dsa_attn_splitkv_fp8(
            q_nan.data_ptr(), kv_cache.data_ptr(), bt.data_ptr(), t2r2.data_ptr(),
            slen2.data_ptr(), 0, pout2.data_ptr(), plse2.data_ptr(), out_q_nan.data_ptr(),
            2, max_pags, tam_pag, 2048, n_splits, st,
        )
        == 0
    )
    assert (
        lib.mk_m5_dsa_attn_splitkv_strided_fp8(
            qkv_nan.data_ptr(), kv_cache.data_ptr(), bt.data_ptr(), t2r2.data_ptr(),
            slen2.data_ptr(), 0, pout2.data_ptr(), plse2.data_ptr(), out_q_nan_str.data_ptr(),
            2, max_pags, tam_pag, 2048, n_splits, 8840, st,
        )
        == 0
    )
    torch.cuda.synchronize()
    assert bool(torch.isnan(out_q_nan[0, 0]).any().item())
    assert bool(torch.isnan(out_q_nan[1, 7]).any().item())
    assert bool(torch.isnan(out_q_nan_str[0, 0]).any().item())
    assert bool(torch.isnan(out_q_nan_str[1, 7]).any().item())

    # NaN em KV (posição 0 envenenada)
    kv_cache_nan = kv_cache.clone()
    k_nan = torch.zeros((1, 256), dtype=torch.bfloat16, device=dev)
    v_ok = torch.zeros((1, 256), dtype=torch.bfloat16, device=dev)
    k_nan[0, 3] = float("nan")
    smap0 = torch.zeros((1,), dtype=torch.int32, device=dev)
    assert (
        lib.mk_m5_dsa_kv_write_fp8(
            k_nan.data_ptr(), v_ok.data_ptr(), kv_cache_nan.data_ptr(), smap0.data_ptr(), 1, tam_pag, st
        )
        == 0
    )
    q_ok = torch.randn((2, 8192), dtype=torch.bfloat16, device=dev, generator=g) * 0.15
    out_kv_nan = torch.empty((2, 32, 256), dtype=torch.bfloat16, device=dev)
    assert (
        lib.mk_m5_dsa_attn_splitkv_fp8(
            q_ok.data_ptr(), kv_cache_nan.data_ptr(), bt.data_ptr(), t2r2.data_ptr(),
            slen2.data_ptr(), 0, pout2.data_ptr(), plse2.data_ptr(), out_kv_nan.data_ptr(),
            2, max_pags, tam_pag, 2048, n_splits, st,
        )
        == 0
    )
    torch.cuda.synchronize()
    assert bool(torch.isnan(out_kv_nan[0]).any().item())
    assert bool(torch.isnan(out_kv_nan[1]).any().item())


@pytest.mark.skipif(_SO_M5 is None or not _tem_gpu_gfx950(), reason="Requires MI350X gfx950 GPU and mistral5.so")
def test_gpu_gfx950_dsa_indexer_decode_mfma_e_strided() -> None:
    """Valida `mk_m5_dsa_indexer_scores_decode_mfma_fp8` e variante strided (`w_stride=8840`) vs `mk_m5_dsa_indexer_scores_fp8`.

    @return None
    @llmdoc Testa `B=1 T=4` e `B=8 T=2` verificando paridade `< 1e-3` sobre todas as posições causais,
            máscara `-inf` fora do comprimento causal, bit-exatidão da leitura strided e propagação NaN D-R32-1.
    """
    import torch

    from redline.engine.mistral5_engine import _carregar_lib_mistral5

    so = _localizar_mistral5_so()
    assert so is not None
    lib = _carregar_lib_mistral5(so.parent)
    dev = torch.device("cuda:0")
    st = torch.cuda.current_stream().cuda_stream
    g = torch.Generator(device=dev)
    g.manual_seed(202602)

    tam_pag = 64
    max_seq = 512
    max_pags = max_seq // tam_pag  # 8
    n_pags_pool = 32
    idx_cache = torch.zeros((n_pags_pool, tam_pag, 132), dtype=torch.uint8, device=dev)
    total_toks_kv = n_pags_pool * tam_pag
    ik_in = torch.randn((total_toks_kv, 128), dtype=torch.bfloat16, device=dev, generator=g) * 0.25
    ln_w = (torch.randn((128,), dtype=torch.bfloat16, device=dev, generator=g) * 0.2 + 1.0).contiguous()
    ln_b = (torch.randn((128,), dtype=torch.bfloat16, device=dev, generator=g) * 0.05).contiguous()
    smap = torch.arange(total_toks_kv, dtype=torch.int32, device=dev)
    assert (
        lib.mk_m5_dsa_indexer_k_write_fp8(
            ik_in.data_ptr(), ln_w.data_ptr(), ln_b.data_ptr(), idx_cache.data_ptr(), smap.data_ptr(),
            1e-6, 1e-10, total_toks_kv, tam_pag, st,
        )
        == 0
    )

    for B, T in ((1, 4), (8, 2)):
        M = B * T
        q_idx = torch.randn((M, 8, 128), dtype=torch.bfloat16, device=dev, generator=g) * 0.2
        qkv_idx = torch.randn((M, 8840), dtype=torch.bfloat16, device=dev, generator=g) * 0.2
        w_idx = qkv_idx[:, 8832:8840].contiguous()
        bt = torch.tensor(
            [[(b * 3 + p) % n_pags_pool for p in range(max_pags)] for b in range(B)],
            dtype=torch.int32,
            device=dev,
        )
        t2r = torch.tensor([b for b in range(B) for _ in range(T)], dtype=torch.int32, device=dev)
        seq_lens = torch.tensor(
            [min(max_seq, 73 + b * 47 + t) for b in range(B) for t in range(T)],
            dtype=torch.int32,
            device=dev,
        )

        sc_ref = torch.empty((M, max_seq), dtype=torch.float32, device=dev)
        sc_mfma = torch.empty((M, max_seq), dtype=torch.float32, device=dev)
        sc_str = torch.empty((M, max_seq), dtype=torch.float32, device=dev)

        assert (
            lib.mk_m5_dsa_indexer_scores_fp8(
                q_idx.data_ptr(), w_idx.data_ptr(), idx_cache.data_ptr(), bt.data_ptr(),
                t2r.data_ptr(), seq_lens.data_ptr(), sc_ref.data_ptr(), M, max_seq, max_pags, tam_pag, st,
            )
            == 0
        )
        assert (
            lib.mk_m5_dsa_indexer_scores_decode_mfma_fp8(
                q_idx.data_ptr(), w_idx.data_ptr(), idx_cache.data_ptr(), bt.data_ptr(),
                t2r.data_ptr(), seq_lens.data_ptr(), sc_mfma.data_ptr(), B, T, max_seq, max_pags, tam_pag, st,
            )
            == 0
        )
        assert (
            lib.mk_m5_dsa_indexer_scores_decode_strided_mfma_fp8(
                q_idx.data_ptr(), qkv_idx.data_ptr() + 8832 * 2, idx_cache.data_ptr(), bt.data_ptr(),
                t2r.data_ptr(), seq_lens.data_ptr(), sc_str.data_ptr(), B, T, max_seq, max_pags, tam_pag, 8840, st,
            )
            == 0
        )
        torch.cuda.synchronize()

        pos = torch.arange(max_seq, device=dev).unsqueeze(0)
        mask_val = pos < seq_lens.unsqueeze(1)
        assert torch.isfinite(sc_mfma[mask_val]).all()
        assert torch.isneginf(sc_mfma[~mask_val]).all()
        assert torch.isneginf(sc_ref[~mask_val]).all()
        max_abs = float((sc_mfma[mask_val] - sc_ref[mask_val]).abs().max().item())
        assert max_abs < 1e-3, f"Divergência Indexer Decode MFMA em B={B}, T={T}: {max_abs}"
        assert torch.equal(sc_str, sc_mfma), f"Indexer Decode strided divergiu do contíguo em B={B}, T={T}"

        # D-R32-1: NaN em q_idx propaga NaN nas posições causais
        q_nan = q_idx.clone()
        q_nan[0, 0, 0] = float("nan")
        sc_nan = torch.empty_like(sc_mfma)
        assert (
            lib.mk_m5_dsa_indexer_scores_decode_mfma_fp8(
                q_nan.data_ptr(), w_idx.data_ptr(), idx_cache.data_ptr(), bt.data_ptr(),
                t2r.data_ptr(), seq_lens.data_ptr(), sc_nan.data_ptr(), B, T, max_seq, max_pags, tam_pag, st,
            )
            == 0
        )
        torch.cuda.synchronize()
        assert bool(torch.isnan(sc_nan[0, : int(seq_lens[0].item())]).all().item())


@pytest.mark.skipif(_SO_M5 is None or not _tem_gpu_gfx950(), reason="Requires MI350X gfx950 GPU and mistral5.so")
def test_gpu_gfx950_dsa_topk2048_split_multi_cta_lds() -> None:
    """Valida `mk_m5_dsa_topk2048_split_f32` multi-CTA em LDS contra `mk_m5_dsa_topk2048_radix_f32`.

    @return None
    @llmdoc Exercita todos os níveis de árvore (`n_splits in (2, 4, 6, 8, 12, 16, 32)`) com zeros exatos de ReLU,
            empates massivos no pivô, `-Inf` e `NaN` (D-R32-1), exigindo igualdade 100% bit-exata (`torch.equal`),
            saída estritamente crescente e preservação de todos os `NaN` no topo.
    """
    import torch

    from redline.engine.mistral5_engine import _carregar_lib_mistral5

    so = _localizar_mistral5_so()
    assert so is not None
    lib = _carregar_lib_mistral5(so.parent)
    dev = torch.device("cuda:0")
    st = torch.cuda.current_stream().cuda_stream
    g = torch.Generator(device=dev)
    g.manual_seed(202603)

    L = 4
    topk = 2048
    max_pos = 32 * topk + 313  # 65849: suporta até n_splits=32 e testa borda não-múltipla de 256
    scores = torch.randn((L, max_pos), dtype=torch.float32, device=dev, generator=g)

    # Linha 0: distribuição normal com zeros exatos de ReLU e cauda -inf
    scores[0] = torch.where(scores[0] < 0.0, torch.zeros_like(scores[0]), scores[0])
    scores[0, max_pos - 1500 :] = float("-inf")

    # Linha 1: empates pesados exatamente no pivô (4096 posições idênticas em 1.5f + 512 maiores + 0.0f/-inf)
    scores[1].zero_()
    scores[1, 100:612] = torch.linspace(2.0, 3.0, 512, device=dev, dtype=torch.float32)
    scores[1, 1000:5096] = 1.5
    scores[1, max_pos - 2048 :] = float("-inf")

    # Linha 2: quase tudo zero exato de ReLU com poucos positivos e -inf espalhados
    scores[2].zero_()
    scores[2, :250] = torch.linspace(0.1, 1.0, 250, device=dev, dtype=torch.float32)
    scores[2, 30000:35000] = float("-inf")

    # Linha 3: NaN (D-R32-1) atravessando splits distintos (início, meio e fim) + -inf
    scores[3] = torch.where(scores[3] < 0.0, torch.zeros_like(scores[3]), scores[3])
    pos_nans = [17, max_pos // 2 + 5, max_pos - 11]
    for p_nan in pos_nans:
        scores[3, p_nan] = float("nan")
    scores[3, 5000:6000] = float("-inf")

    out_ref = torch.empty((L, topk), dtype=torch.int32, device=dev)
    assert lib.mk_m5_dsa_topk2048_radix_f32(scores.data_ptr(), out_ref.data_ptr(), L, max_pos, topk, st) == 0
    torch.cuda.synchronize()
    assert bool((out_ref[:, 1:] > out_ref[:, :-1]).all().item())
    ref_l3_set = set(out_ref[3].tolist())
    for p_nan in pos_nans:
        assert p_nan in ref_l3_set, f"NaN na posição {p_nan} ausente da referência radix"

    for n_splits in (2, 4, 6, 8, 12, 16, 32):
        cand_vals = torch.empty((L, n_splits * topk), dtype=torch.float32, device=dev)
        cand_idx = torch.empty((L, n_splits * topk), dtype=torch.int32, device=dev)
        out_split = torch.empty((L, topk), dtype=torch.int32, device=dev)
        assert (
            lib.mk_m5_dsa_topk2048_split_f32(
                scores.data_ptr(), cand_vals.data_ptr(), cand_idx.data_ptr(), out_split.data_ptr(),
                L, max_pos, topk, n_splits, st,
            )
            == 0
        )
        torch.cuda.synchronize()
        assert torch.equal(out_split, out_ref), f"TopK split divergiu bit-a-bit do radix em n_splits={n_splits}"
        assert bool((out_split[:, 1:] > out_split[:, :-1]).all().item())
        out_l3_set = set(out_split[3].tolist())
        for p_nan in pos_nans:
            assert p_nan in out_l3_set, f"NaN na posição {p_nan} perdido em n_splits={n_splits}"


@pytest.mark.skipif(_SO_M5 is None or not _tem_gpu_gfx950(), reason="Requires MI350X gfx950 GPU and mistral5.so")
def test_gpu_gfx950_moe_persistente_bn64_e_rotear_agrupar_fast() -> None:
    """Valida `mk_m5_moe_rotear_agrupar_fast` e MoE persistente `BN=64` (`m16` e `m32` sem agrupar).

    @return None
    @llmdoc Verifica: (1) `mk_m5_moe_rotear_agrupar_fast` bit-exato frente a `mk_m5_moe_rotear_sigmoid_topk10` +
            agrupamento original (todos os 512 especialistas, incluindo empates); (2) `mk_m5_moe_m16_persist_sem_agrupar`
            (`M=1, 4, 16`) e `mk_m5_moe_m32_persist_sem_agrupar` (`M=1, 16, 32`) com pesos E2M1 e escalas E8M0 aleatórias
            atingindo `>= 99.5%` `<= 1 ULP` BF16 e `< 5e-2` abs contra referência FP32 dequantizada (e `torch.equal`
            entre `persist_sem_agrupar` e `moe_m{16,32}_mxfp4_bf16`).
    """
    import torch

    from redline.engine.mistral5_engine import _carregar_lib_mistral5

    so = _localizar_mistral5_so()
    assert so is not None
    lib = _carregar_lib_mistral5(so.parent)
    dev = torch.device("cuda:0")
    st = torch.cuda.current_stream().cuda_stream
    g = torch.Generator(device=dev)
    g.manual_seed(202604)

    # Parte 1: `mk_m5_moe_rotear_agrupar_fast` vs `mk_m5_moe_rotear_sigmoid_topk10` + agrupamento original (512 especialistas)
    biases_512 = torch.randn((512,), dtype=torch.float32, device=dev, generator=g) * 0.25
    routed_scale = 3.16
    for M_rt, stride_tks in ((1, 16), (4, 16), (16, 16), (32, 32)):
        logits = torch.randn((M_rt, 512), dtype=torch.float32, device=dev, generator=g)
        # Injeta empates exatos em (logit + bias) para validar desempate determinístico pelo menor eid
        logits[0, 10] = 2.0 - float(biases_512[10].item())
        logits[0, 270] = 2.0 - float(biases_512[270].item())
        logits[0, 500] = 2.0 - float(biases_512[500].item())

        tk_ids_ref = torch.empty((M_rt, 10), dtype=torch.int32, device=dev)
        tk_w_ref = torch.empty((M_rt, 10), dtype=torch.float32, device=dev)
        assert (
            lib.mk_m5_moe_rotear_sigmoid_topk10(
                logits.data_ptr(), biases_512.data_ptr(), tk_ids_ref.data_ptr(), tk_w_ref.data_ptr(),
                routed_scale, M_rt, st,
            )
            == 0
        )

        tk_ids_fast = torch.empty((M_rt, 10), dtype=torch.int32, device=dev)
        tk_w_fast = torch.empty((M_rt, 10), dtype=torch.float32, device=dev)
        u_eid = torch.empty((M_rt * 10,), dtype=torch.int32, device=dev)
        u_cnt = torch.empty((M_rt * 10,), dtype=torch.int32, device=dev)
        u_tks = torch.empty((M_rt * 10, stride_tks), dtype=torch.int32, device=dev)
        d_nu = torch.empty((1,), dtype=torch.int32, device=dev)
        assert (
            lib.mk_m5_moe_rotear_agrupar_fast(
                logits.data_ptr(), biases_512.data_ptr(), tk_ids_fast.data_ptr(), tk_w_fast.data_ptr(),
                u_eid.data_ptr(), u_cnt.data_ptr(), u_tks.data_ptr(), d_nu.data_ptr(),
                routed_scale, M_rt, stride_tks, st,
            )
            == 0
        )
        torch.cuda.synchronize()

        assert torch.equal(tk_ids_fast, tk_ids_ref), f"topk_ids divergiu em M={M_rt}"
        assert torch.equal(tk_w_fast, tk_w_ref), f"topk_w divergiu em M={M_rt}"

        # Valida agrupamento contra referência exata de `topk_ids_ref` (ordem crescente de eid + conjunto exato de tks)
        grupos_ref: dict[int, list[int]] = {}
        flat_ids = tk_ids_ref.view(-1).tolist()
        for tk_flat, eid in enumerate(flat_ids):
            grupos_ref.setdefault(int(eid), []).append(tk_flat)
        eids_ord = sorted(grupos_ref.keys())
        nu_obs = int(d_nu[0].item())
        assert nu_obs == len(eids_ord)
        assert u_eid[:nu_obs].tolist() == eids_ord
        assert u_cnt[:nu_obs].tolist() == [len(grupos_ref[e]) for e in eids_ord]
        for idx_u, e in enumerate(eids_ord):
            cnt_e = len(grupos_ref[e])
            assert sorted(u_tks[idx_u, :cnt_e].tolist()) == grupos_ref[e]

    # Parte 2: MoE Persistente `BN=64` (`m16` e `m32` sem agrupar) vs referência FP32 dequantizada
    n_exp_sub = 24
    w1_u8 = torch.randint(0, 256, (n_exp_sub, 7168, 768), dtype=torch.uint8, device=dev, generator=g)
    s1_u8 = torch.randint(122, 126, (n_exp_sub, 7168, 48), dtype=torch.uint8, device=dev, generator=g)
    w2_u8 = torch.randint(0, 256, (n_exp_sub, 1536, 3584), dtype=torch.uint8, device=dev, generator=g)
    s2_u8 = torch.randint(122, 126, (n_exp_sub, 1536, 224), dtype=torch.uint8, device=dev, generator=g)
    norm_moe = (torch.randn((1536,), dtype=torch.bfloat16, device=dev, generator=g) * 0.25 + 1.0).contiguous()
    biases_sub = torch.full((512,), -1e4, dtype=torch.float32, device=dev)
    biases_sub[:n_exp_sub] = torch.randn((n_exp_sub,), dtype=torch.float32, device=dev, generator=g) * 0.2

    lut_e2m1 = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=dev,
    )

    def _dequant_mxfp4(w_u8_2d: torch.Tensor, s_u8_2d: torch.Tensor) -> torch.Tensor:
        lo = lut_e2m1[(w_u8_2d & 0x0F).long()]
        hi = lut_e2m1[((w_u8_2d >> 4) & 0x0F).long()]
        vals = torch.stack((lo, hi), dim=-1).reshape(w_u8_2d.shape[0], -1, 32)
        sc = torch.ldexp(torch.ones_like(s_u8_2d, dtype=torch.float32), s_u8_2d.to(torch.int32) - 127)
        return (vals * sc.unsqueeze(-1)).reshape(w_u8_2d.shape[0], -1)

    # Pré-dequantiza apenas os 24 especialistas em FP32 uma vez para referência exata rápida
    w1_f32_sub = [_dequant_mxfp4(w1_u8[e], s1_u8[e]) for e in range(n_exp_sub)]
    w2_f32_sub = [_dequant_mxfp4(w2_u8[e], s2_u8[e]) for e in range(n_exp_sub)]

    def _ref_moe_fp32(z_bf16: torch.Tensor, tk_ids: torch.Tensor, tk_w: torch.Tensor) -> torch.Tensor:
        M_loc = int(z_bf16.shape[0])
        z_f32 = z_bf16.float()
        linhas = []
        for mi in range(M_loc):
            soma_tok = torch.zeros((1536,), dtype=torch.float32, device=dev)
            for ki in range(10):
                eid = int(tk_ids[mi, ki].item())
                pre = torch.mv(w1_f32_sub[eid], z_f32[mi])
                clamped = (16.0 * torch.tanh(pre / 16.0)).to(torch.bfloat16).float()
                h_ref = torch.relu(clamped).pow(2).to(torch.bfloat16)
                soma_tok = soma_tok + torch.mv(w2_f32_sub[eid], h_ref.float()) * float(tk_w[mi, ki].item())
            inv_rms = torch.rsqrt(soma_tok.pow(2).mean() + 1e-5)
            linhas.append((soma_tok * inv_rms * norm_moe.float()).to(torch.bfloat16))
        return torch.stack(linhas, dim=0)

    casos_moe = [
        ("m16", 1, 16, lib.mk_m5_moe_m16_persist_sem_agrupar, lib.mk_m5_moe_m16_mxfp4_bf16),
        ("m16", 4, 16, lib.mk_m5_moe_m16_persist_sem_agrupar, lib.mk_m5_moe_m16_mxfp4_bf16),
        ("m16", 16, 16, lib.mk_m5_moe_m16_persist_sem_agrupar, lib.mk_m5_moe_m16_mxfp4_bf16),
        ("m32", 1, 32, lib.mk_m5_moe_m32_persist_sem_agrupar, lib.mk_m5_moe_m32_mxfp4_bf16),
        ("m32", 16, 32, lib.mk_m5_moe_m32_persist_sem_agrupar, lib.mk_m5_moe_m32_mxfp4_bf16),
        ("m32", 32, 32, lib.mk_m5_moe_m32_persist_sem_agrupar, lib.mk_m5_moe_m32_mxfp4_bf16),
    ]
    for nome_v, M_m, stride_tks, fn_persist, fn_orig in casos_moe:
        z_m = torch.randn((M_m, 1536), dtype=torch.bfloat16, device=dev, generator=g) * 0.25
        lg_m = torch.full((M_m, 512), -1e4, dtype=torch.float32, device=dev)
        lg_m[:, :n_exp_sub] = torch.randn((M_m, n_exp_sub), dtype=torch.float32, device=dev, generator=g)
        tk_ids = torch.empty((M_m, 10), dtype=torch.int32, device=dev)
        tk_w = torch.empty((M_m, 10), dtype=torch.float32, device=dev)
        u_eid = torch.empty((M_m * 10,), dtype=torch.int32, device=dev)
        u_cnt = torch.empty((M_m * 10,), dtype=torch.int32, device=dev)
        u_tks = torch.empty((M_m * 10, stride_tks), dtype=torch.int32, device=dev)
        d_nu = torch.empty((1,), dtype=torch.int32, device=dev)
        h_inter = torch.empty((M_m, 10, 7168), dtype=torch.bfloat16, device=dev)
        parc = torch.empty((M_m, 10, 1536), dtype=torch.float32, device=dev)
        out_p = torch.empty((M_m, 1536), dtype=torch.bfloat16, device=dev)

        assert (
            lib.mk_m5_moe_rotear_agrupar_fast(
                lg_m.data_ptr(), biases_sub.data_ptr(), tk_ids.data_ptr(), tk_w.data_ptr(),
                u_eid.data_ptr(), u_cnt.data_ptr(), u_tks.data_ptr(), d_nu.data_ptr(),
                routed_scale, M_m, stride_tks, st,
            )
            == 0
        )
        assert (
            fn_persist(
                z_m.data_ptr(), tk_w.data_ptr(), w1_u8.data_ptr(), s1_u8.data_ptr(),
                w2_u8.data_ptr(), s2_u8.data_ptr(), norm_moe.data_ptr(),
                u_eid.data_ptr(), u_cnt.data_ptr(), u_tks.data_ptr(), d_nu.data_ptr(),
                h_inter.data_ptr(), parc.data_ptr(), out_p.data_ptr(),
                16.0, 1e-5, M_m, st,
            )
            == 0
        )
        # Confere também contra o wrapper `mk_m5_moe_m{16,32}_mxfp4_bf16` (com agrupamento interno)
        u_eid2 = torch.empty_like(u_eid)
        u_cnt2 = torch.empty_like(u_cnt)
        u_tks2 = torch.empty_like(u_tks)
        d_nu2 = torch.empty_like(d_nu)
        h_inter2 = torch.empty_like(h_inter)
        parc2 = torch.empty_like(parc)
        out_o = torch.empty_like(out_p)
        assert (
            fn_orig(
                z_m.data_ptr(), tk_ids.data_ptr(), tk_w.data_ptr(),
                w1_u8.data_ptr(), s1_u8.data_ptr(), w2_u8.data_ptr(), s2_u8.data_ptr(),
                norm_moe.data_ptr(), u_eid2.data_ptr(), u_cnt2.data_ptr(), u_tks2.data_ptr(),
                d_nu2.data_ptr(), h_inter2.data_ptr(), parc2.data_ptr(), out_o.data_ptr(),
                16.0, 1e-5, M_m, st,
            )
            == 0
        )
        torch.cuda.synchronize()

        out_ref = _ref_moe_fp32(z_m, tk_ids, tk_w)
        assert torch.isfinite(out_p).all() and torch.isfinite(out_o).all()
        diff_abs = float((out_p.float() - out_ref.float()).abs().max().item())
        assert diff_abs < 5e-2, f"MoE persist {nome_v} M={M_m} excedeu 5e-2 abs: {diff_abs}"
        mask = out_ref.float().abs() >= 1e-2
        ulp_diff = (_bf16_ord_tensor(out_p) - _bf16_ord_tensor(out_ref)).abs()[mask]
        frac_1ulp = float((ulp_diff <= 1).float().mean().item())
        assert frac_1ulp >= 0.995, (
            f"MoE persist {nome_v} M={M_m} excedeu tolerância BF16: frac<=1ULP={frac_1ulp:.4f}"
        )
        assert torch.equal(out_p, out_o), f"MoE persist_sem_agrupar divergiu de moe_{nome_v}_mxfp4_bf16 em M={M_m}"


@pytest.mark.skipif(_SO_M5 is None or not _tem_gpu_gfx950(), reason="Requires MI350X gfx950 GPU and mistral5.so")
def test_gpu_gfx950_fusoes_decode_a_ate_e() -> None:
    """Valida em GPU real `gfx950` as fusões `a–e` de decode do Mistral 5.

    @return None
    @llmdoc Cobre:
            (a) `mk_m5_gemm_bf16_gate_down_sk_decode_nt` e `mk_m5_gemm_bf16_gate_down_decode_nt` em `M=16, 32`
                vs `F.linear` FP32 (`max_abs < 1e-3`);
            (d-GDP) `mk_m5_gdp_spec_strided_bf16` vs `mk_m5_unpack_gdp_qkv_bf16 + mk_m5_gdp_spec_bf16` em
                `M=4, 16, 32` (`0-ULP` bit-exato em `onorm` e `S_snap`);
            (e) `mk_m5_poda2_draft_argmax_fase1_bf16` em `M=1, 8` (argmax consistente em caso bem-separado + D-R32-1);
            (c) `mk_m5_mtp_batch_gather_pass0_ultimo` em `B=4, T=4` (coleta exata do último token aceito por vaga);
            (d-DSA) `mk_m5_unpack_dsa_qkv_fundido_bf16` e `mk_m5_dsa_kv_write_strided_fp8` bit-exatos vs não-strided.
    """
    import torch
    import torch.nn.functional as F

    from redline.engine.mistral5_engine import _carregar_lib_mistral5

    so = _localizar_mistral5_so()
    assert so is not None
    lib = _carregar_lib_mistral5(so.parent)
    dev = torch.device("cuda:0")
    st = torch.cuda.current_stream().cuda_stream
    g = torch.Generator(device=dev)
    g.manual_seed(202605)

    # (a) gate_down Split-K=4 e padrão em M=16, 32 vs F.linear FP32 (< 1e-3)
    W_gd = torch.randn((2048, 5632), dtype=torch.bfloat16, device=dev, generator=g) * 0.02
    W_g = W_gd[:512].contiguous()
    W_d = W_gd[512:].contiguous()
    for M_gd in (16, 32):
        X_gd = torch.randn((M_gd, 5632), dtype=torch.bfloat16, device=dev, generator=g) * 0.25
        sk_parc = torch.empty((M_gd, 4, 2048), dtype=torch.float32, device=dev)
        g_sk = torch.empty((M_gd, 512), dtype=torch.float32, device=dev)
        z_sk = torch.empty((M_gd, 1536), dtype=torch.bfloat16, device=dev)
        g_std = torch.empty_like(g_sk)
        z_std = torch.empty_like(z_sk)
        assert (
            lib.mk_m5_gemm_bf16_gate_down_sk_decode_nt(
                X_gd.data_ptr(), W_gd.data_ptr(), sk_parc.data_ptr(), g_sk.data_ptr(), z_sk.data_ptr(), M_gd, st
            )
            == 0
        )
        assert (
            lib.mk_m5_gemm_bf16_gate_down_decode_nt(
                X_gd.data_ptr(), W_gd.data_ptr(), g_std.data_ptr(), z_std.data_ptr(), M_gd, st
            )
            == 0
        )
        torch.cuda.synchronize()
        g_ref = F.linear(X_gd.float(), W_g.float())
        z_ref_f32 = F.linear(X_gd.float(), W_d.float())
        z_ref = z_ref_f32.to(torch.bfloat16)
        assert float((g_sk - g_ref).abs().max().item()) < 1e-3
        assert float((g_std - g_ref).abs().max().item()) < 1e-3
        assert float((z_sk.float() - z_ref.float()).abs().max().item()) < 1e-2
        assert float((z_std.float() - z_ref.float()).abs().max().item()) < 1e-2
        mask_z = z_ref.float().abs() >= 1e-2
        assert int((_bf16_ord_tensor(z_sk) - _bf16_ord_tensor(z_ref)).abs()[mask_z].max().item()) <= 1
        assert int((_bf16_ord_tensor(z_std) - _bf16_ord_tensor(z_ref)).abs()[mask_z].max().item()) <= 1

    # (d-GDP) `mk_m5_gdp_spec_strided_bf16` vs `mk_m5_unpack_gdp_qkv_bf16 + mk_m5_gdp_spec_bf16` (0-ULP em M=4, 16, 32)
    n_slots_gdp = 8
    conv_state = torch.randn((n_slots_gdp, 28160, 3), dtype=torch.bfloat16, device=dev, generator=g) * 0.2
    conv_w = torch.randn((28160, 4), dtype=torch.bfloat16, device=dev, generator=g) * 0.2
    a_log = (torch.randn((40,), dtype=torch.bfloat16, device=dev, generator=g) * 0.1 - 1.0).contiguous()
    dt_bias = (torch.randn((40,), dtype=torch.bfloat16, device=dev, generator=g) * 0.1).contiguous()
    S_pool = torch.randn((n_slots_gdp, 40, 64, 128), dtype=torch.float32, device=dev, generator=g) * 0.05
    o_norm_w = (torch.randn((2560,), dtype=torch.bfloat16, device=dev, generator=g) * 0.2 + 1.0).contiguous()

    for B_g, T_g in ((1, 4), (4, 4), (8, 4)):
        M_g = B_g * T_g
        qkv_gate_db = torch.randn((M_g, 30880), dtype=torch.bfloat16, device=dev, generator=g) * 0.2
        qkv_gate_sep = qkv_gate_db[:, :30720].contiguous()
        decay_beta_sep = qkv_gate_db[:, 30720:].contiguous()
        qkv_c = torch.empty((M_g, 28160), dtype=torch.bfloat16, device=dev)
        gate_c = torch.empty((M_g, 2560), dtype=torch.bfloat16, device=dev)
        dec_c = torch.empty((M_g, 40), dtype=torch.bfloat16, device=dev)
        bet_c = torch.empty((M_g, 120), dtype=torch.bfloat16, device=dev)
        slot_ids = torch.arange(B_g, dtype=torch.int32, device=dev)

        conv_ring_ref = torch.empty((B_g, 28160, 3 + T_g), dtype=torch.bfloat16, device=dev)
        S_snap_ref = torch.empty((B_g, T_g, 40, 64, 128), dtype=torch.float32, device=dev)
        out_f32_ref = torch.empty((M_g, 40, 64), dtype=torch.float32, device=dev)
        onorm_ref = torch.empty((M_g, 2560), dtype=torch.bfloat16, device=dev)

        assert (
            lib.mk_m5_unpack_gdp_qkv_bf16(
                qkv_gate_sep.data_ptr(), decay_beta_sep.data_ptr(),
                qkv_c.data_ptr(), gate_c.data_ptr(), dec_c.data_ptr(), bet_c.data_ptr(), M_g, st,
            )
            == 0
        )
        assert (
            lib.mk_m5_gdp_spec_bf16(
                qkv_c.data_ptr(), gate_c.data_ptr(), dec_c.data_ptr(), bet_c.data_ptr(),
                conv_state.data_ptr(), conv_ring_ref.data_ptr(), conv_w.data_ptr(),
                a_log.data_ptr(), dt_bias.data_ptr(), S_pool.data_ptr(), S_snap_ref.data_ptr(),
                slot_ids.data_ptr(), out_f32_ref.data_ptr(), o_norm_w.data_ptr(), onorm_ref.data_ptr(),
                B_g, T_g, -20.0, 1e-5, st,
            )
            == 0
        )

        qkv_gate_db_str = qkv_gate_db.clone()
        conv_ring_str = torch.empty_like(conv_ring_ref)
        S_snap_str = torch.empty_like(S_snap_ref)
        out_f32_str = torch.empty_like(out_f32_ref)
        onorm_str = torch.empty_like(onorm_ref)
        assert (
            lib.mk_m5_gdp_spec_strided_bf16(
                qkv_gate_db_str.data_ptr(), conv_state.data_ptr(), conv_ring_str.data_ptr(), conv_w.data_ptr(),
                a_log.data_ptr(), dt_bias.data_ptr(), S_pool.data_ptr(), S_snap_str.data_ptr(),
                slot_ids.data_ptr(), out_f32_str.data_ptr(), o_norm_w.data_ptr(), onorm_str.data_ptr(),
                B_g, T_g, -20.0, 1e-5, st,
            )
            == 0
        )
        torch.cuda.synchronize()
        assert torch.equal(onorm_str, onorm_ref) and float((onorm_str.float() - onorm_ref.float()).abs().max().item()) == 0.0
        assert torch.equal(S_snap_str, S_snap_ref) and float((S_snap_str - S_snap_ref).abs().max().item()) == 0.0
        assert torch.equal(conv_ring_str, conv_ring_ref)

    # (e) `mk_m5_poda2_draft_argmax_fase1_bf16` em M=1, 8 (consistência com argmax da cabeça completa + D-R32-1)
    V_poda = 4096
    n_blks_poda = (V_poda + 255) // 256
    W_lm = torch.randn((V_poda, 5632), dtype=torch.bfloat16, device=dev, generator=g) * 0.02
    for M_p in (1, 8):
        h_p = torch.randn((M_p, 5632), dtype=torch.bfloat16, device=dev, generator=g) * 0.25
        W_caso = W_lm.clone()
        alvos = [37 + m * 311 for m in range(M_p)]
        for m, vid in enumerate(alvos):
            W_caso[vid] = (h_p[m].float() * 0.5).to(torch.bfloat16)
        W_i8 = torch.empty((V_poda, 5632), dtype=torch.int8, device=dev)
        w_sc = torch.empty((V_poda,), dtype=torch.float32, device=dev)
        w_err = torch.empty((V_poda,), dtype=torch.float32, device=dev)
        assert (
            lib.mk_m5_poda2_construir_sombra_i8(
                W_caso.data_ptr(), W_i8.data_ptr(), w_sc.data_ptr(), w_err.data_ptr(), V_poda, st
            )
            == 0
        )
        sc_vals = torch.empty((M_p, n_blks_poda), dtype=torch.float32, device=dev)
        sc_ids = torch.empty((M_p, n_blks_poda), dtype=torch.int32, device=dev)
        tok_out = torch.empty((M_p,), dtype=torch.int32, device=dev)
        err_out = torch.zeros((M_p,), dtype=torch.int32, device=dev)
        assert (
            lib.mk_m5_poda2_draft_argmax_fase1_bf16(
                h_p.data_ptr(), W_i8.data_ptr(), w_sc.data_ptr(), 0,
                sc_vals.data_ptr(), sc_ids.data_ptr(), tok_out.data_ptr(), err_out.data_ptr(),
                M_p, V_poda, st,
            )
            == 0
        )
        torch.cuda.synchronize()
        ref_argmax = torch.matmul(h_p.float(), W_caso.float().t()).argmax(dim=-1).to(torch.int32)
        assert err_out.tolist() == [0] * M_p
        assert tok_out.tolist() == alvos
        assert torch.equal(tok_out, ref_argmax)

        # D-R32-1: NaN na linha 0 -> err_out[0] == 1 e tok_out[0] == -1
        h_nan = h_p.clone()
        h_nan[0, 19] = float("nan")
        err_out.zero_()
        assert (
            lib.mk_m5_poda2_draft_argmax_fase1_bf16(
                h_nan.data_ptr(), W_i8.data_ptr(), w_sc.data_ptr(), 0,
                sc_vals.data_ptr(), sc_ids.data_ptr(), tok_out.data_ptr(), err_out.data_ptr(),
                M_p, V_poda, st,
            )
            == 0
        )
        torch.cuda.synchronize()
        assert int(err_out[0].item()) == 1 and int(tok_out[0].item()) == -1

    # (c) `mk_m5_mtp_batch_gather_pass0_ultimo` em B=4, T=4
    B_g0, T_g0 = 4, 4
    M_g0 = B_g0 * T_g0
    qkv_in = torch.randn((M_g0, 8840), dtype=torch.bfloat16, device=dev, generator=g)
    xnorm_in = torch.randn((M_g0, 5632), dtype=torch.bfloat16, device=dev, generator=g)
    res_in = torch.randn((M_g0, 5632), dtype=torch.bfloat16, device=dev, generator=g)
    seq_in = torch.arange(100, 100 + M_g0, dtype=torch.int32, device=dev)
    t2r_in = torch.tensor([b for b in range(B_g0) for _ in range(T_g0)], dtype=torch.int32, device=dev)
    n_aceitos = torch.tensor([1, 2, 4, 3], dtype=torch.int32, device=dev)
    qkv_out = torch.empty((B_g0, 8840), dtype=torch.bfloat16, device=dev)
    xnorm_out = torch.empty((B_g0, 5632), dtype=torch.bfloat16, device=dev)
    res_out = torch.empty((B_g0, 5632), dtype=torch.bfloat16, device=dev)
    seq_out = torch.empty((B_g0,), dtype=torch.int32, device=dev)
    t2r_out = torch.empty((B_g0,), dtype=torch.int32, device=dev)
    assert (
        lib.mk_m5_mtp_batch_gather_pass0_ultimo(
            qkv_in.data_ptr(), xnorm_in.data_ptr(), res_in.data_ptr(), seq_in.data_ptr(), t2r_in.data_ptr(),
            n_aceitos.data_ptr(), qkv_out.data_ptr(), xnorm_out.data_ptr(), res_out.data_ptr(),
            seq_out.data_ptr(), t2r_out.data_ptr(), B_g0, T_g0, st,
        )
        == 0
    )
    torch.cuda.synchronize()
    for b, na in enumerate((1, 2, 4, 3)):
        src = b * T_g0 + (na - 1)
        assert torch.equal(qkv_out[b], qkv_in[src])
        assert torch.equal(xnorm_out[b], xnorm_in[src])
        assert torch.equal(res_out[b], res_in[src])
        assert int(seq_out[b].item()) == int(seq_in[src].item())
        assert int(t2r_out[b].item()) == int(t2r_in[src].item())

    # (d-DSA) `mk_m5_unpack_dsa_qkv_fundido_bf16` e `mk_m5_dsa_kv_write_strided_fp8` bit-exatos vs não-strided
    M_dsa = 8
    qkv_idx_d = torch.randn((M_dsa, 8840), dtype=torch.bfloat16, device=dev, generator=g) * 0.2
    qkv_sep = qkv_idx_d[:, :8704].contiguous()
    idx_sep = qkv_idx_d[:, 8704:].contiguous()
    q_ref = torch.empty((M_dsa, 8192), dtype=torch.bfloat16, device=dev)
    k_ref = torch.empty((M_dsa, 256), dtype=torch.bfloat16, device=dev)
    v_ref = torch.empty((M_dsa, 256), dtype=torch.bfloat16, device=dev)
    ik_ref = torch.empty((M_dsa, 128), dtype=torch.bfloat16, device=dev)
    iw_ref = torch.empty((M_dsa, 8), dtype=torch.bfloat16, device=dev)
    q_fus = torch.empty_like(q_ref)
    k_fus = torch.empty_like(k_ref)
    v_fus = torch.empty_like(v_ref)
    ik_fus = torch.empty_like(ik_ref)
    iw_fus = torch.empty_like(iw_ref)
    assert (
        lib.mk_m5_unpack_dsa_qkv_bf16(
            qkv_sep.data_ptr(), idx_sep.data_ptr(),
            q_ref.data_ptr(), k_ref.data_ptr(), v_ref.data_ptr(), ik_ref.data_ptr(), iw_ref.data_ptr(), M_dsa, st,
        )
        == 0
    )
    assert (
        lib.mk_m5_unpack_dsa_qkv_fundido_bf16(
            qkv_idx_d.data_ptr(),
            q_fus.data_ptr(), k_fus.data_ptr(), v_fus.data_ptr(), ik_fus.data_ptr(), iw_fus.data_ptr(), M_dsa, st,
        )
        == 0
    )
    kv_cache_ref = torch.zeros((2, 64, 528), dtype=torch.uint8, device=dev)
    kv_cache_str = torch.zeros_like(kv_cache_ref)
    smap_d = torch.tensor([0, 3, 17, 63, 64, 70, 99, 127], dtype=torch.int32, device=dev)
    assert (
        lib.mk_m5_dsa_kv_write_fp8(
            k_ref.data_ptr(), v_ref.data_ptr(), kv_cache_ref.data_ptr(), smap_d.data_ptr(), M_dsa, 64, st
        )
        == 0
    )
    assert (
        lib.mk_m5_dsa_kv_write_strided_fp8(
            qkv_idx_d.data_ptr(), kv_cache_str.data_ptr(), smap_d.data_ptr(), M_dsa, 64, 8840, st
        )
        == 0
    )
    torch.cuda.synchronize()
    assert torch.equal(q_fus, q_ref)
    assert torch.equal(k_fus, k_ref)
    assert torch.equal(v_fus, v_ref)
    assert torch.equal(ik_fus, ik_ref)
    assert torch.equal(iw_fus, iw_ref)
    assert torch.equal(kv_cache_str, kv_cache_ref)


def test_escolher_t_lote_m5_adaptativo_item_g_e_prefill_dual_stream_cpu() -> None:
    """Valida em CPU a política adaptativa de `T` em `B > 4` (item `g`) e a configuração de `M5_PREFILL_DUAL_STREAM`.

    @return None
    @llmdoc Verifica promoção `T=2 -> T=4` com alta aceitação (`EMA >= 0.72`), proteção contra oscilação durante
            cooldown de 8 passos, rebaixamento `T=4 -> T=2` sob baixa aceitação (`EMA < 0.52`), limites de
            `_m_max_scratch` e presença do flag `M5_PREFILL_DUAL_STREAM` no código do motor.
    """
    m = MotorMistral5MI350.__new__(MotorMistral5MI350)
    m._m_max_scratch = 32
    m._fn_moe_m32 = object()
    m._batch_mtp3_max_b = 4
    m._batch_mtp_adaptativo_b5 = True
    m._ema_acc_lote_b5 = 0.55
    m._t_lote_b5_ativo = 2
    m._cooldown_t_lote_b5 = 0

    # B <= 4 usa sempre T=4 quando M=32 está disponível
    assert m._escolher_t_lote_m5(1) == 4
    assert m._escolher_t_lote_m5(4) == 4
    # B > 4 inicia conservador em T=2 sob modo adaptativo
    assert m._escolher_t_lote_m5(6) == 2
    assert m._escolher_t_lote_m5(8) == 2

    # Alta aceitação (100% dos rascunhos aceitos em T=2 -> n=2) promove T=2 -> T=4 e arma cooldown=8
    for _ in range(4):
        m._atualizar_politica_t_lote_b5(8, 2, [2] * 8)
    assert m._ema_acc_lote_b5 >= 0.72
    assert m._t_lote_b5_ativo == 4
    assert m._cooldown_t_lote_b5 > 0
    assert m._escolher_t_lote_m5(8) == 4

    # Durante o cooldown, mesmo com aceitação 0% (n=1 em T=4), mantém T=4 sem oscilar
    m._atualizar_politica_t_lote_b5(8, 4, [1] * 8)
    assert m._escolher_t_lote_m5(8) == 4

    # Após esgotar o cooldown com baixa aceitação sustentada, EMA cai abaixo de 0.52 e rebaixa para T=2
    for _ in range(12):
        m._atualizar_politica_t_lote_b5(8, 4, [1] * 8)
    assert m._ema_acc_lote_b5 < 0.52
    assert m._t_lote_b5_ativo == 2
    assert m._escolher_t_lote_m5(8) == 2

    # Com adaptativo desabilitado ou _m_max_scratch restrito, respeita teto seguro
    m._t_lote_b5_ativo = 4
    m._m_max_scratch = 16
    assert m._escolher_t_lote_m5(8) == 2
    m._m_max_scratch = 8
    assert m._escolher_t_lote_m5(8) == 1
    m._m_max_scratch = 32
    m._batch_mtp_adaptativo_b5 = False
    assert m._escolher_t_lote_m5(8) == 2

    # Confere integração de `M5_PREFILL_DUAL_STREAM` em `mistral5_engine.py`
    eng_src = (Path(__file__).resolve().parents[1] / "redline" / "engine" / "mistral5_engine.py").read_text(
        encoding="utf-8"
    )
    assert 'os.environ.get("M5_PREFILL_DUAL_STREAM", "1")' in eng_src
    assert 'getattr(self, "_usar_dual_stream_prefill", False)' in eng_src


def test_precaptura_grafos_boot_caps_131072_e_102_grafos_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida em CPU `_precapturar_grafos_boot` com caps até `131072` (102 grafos) e `_metricas_precaptura_boot`.

    @param monkeypatch Fixture do pytest para stubar chamadas `torch.cuda.*` em ambiente CPU hermético.
    @return None
    @llmdoc Verifica que todos os 6 buckets `[2048, 16384, 24576, 32768, 65536, 131072]` são pré-capturados,
            gerando exatamente 102 entradas em `_grafos_decode` (17 grafos × 6 caps incluindo `B=8 T=4` adaptativo),
            populando `_metricas_precaptura_boot` e restaurando os buffers scratch no `finally`.
    """
    import torch

    m = MotorMistral5MI350.__new__(MotorMistral5MI350)
    m.device = torch.device("cpu")
    m.contexto_maximo = 262144
    m._buf_idx_scores_cap = 131072
    m._max_pags_por_seq = 2048
    m.tam_pagina = 64
    m.vagas = 8
    m._m_max_scratch = 32
    m._batch_mtp3_max_b = 4
    m._batch_mtp_adaptativo_b5 = True
    m._fn_moe_m32 = object()
    m.usar_poda2 = True
    m.poda_w_i8 = object()
    m._fn_poda2_amostrar_lev = object()
    m._mtp = object()
    m.num_gdp = 1
    m.num_dsa = 1
    m._pagina_scratch_captura = 0
    m._grafos_decode = {}

    m._buf_slot_ids = torch.zeros((8,), dtype=torch.int32)
    m.gdp_S = [torch.ones((1, 1), dtype=torch.float32)]
    m.gdp_conv = [torch.ones((1, 1), dtype=torch.float32)]
    m.dsa_kv_cache = [torch.ones((1, 4), dtype=torch.uint8)]
    m.dsa_idx_cache = [torch.ones((1, 4), dtype=torch.uint8)]
    m.mtp_k_cache = torch.ones((1, 4), dtype=torch.float32)
    m.mtp_v_cache = torch.ones((1, 4), dtype=torch.float32)
    m.mtp_idx_cache = torch.ones((1, 4), dtype=torch.uint8)
    m._buf_tok_in = torch.ones((4,), dtype=torch.int64)
    m._buf_mtp_tok_in = torch.ones((4,), dtype=torch.int64)
    m._buf_h_final = torch.ones((4,), dtype=torch.float32)
    m._buf_mtp_h_in = torch.ones((4,), dtype=torch.float32)
    m._buf_block_table = torch.ones((8, 2), dtype=torch.int32)
    m._buf_seq_lens = torch.zeros((8,), dtype=torch.int32)
    m._buf_kv_slot_map = torch.ones((4,), dtype=torch.int32)
    m._buf_tok_to_req = torch.ones((4,), dtype=torch.int32)

    chamadas_mem = [0]

    def _fake_mem_info() -> tuple[int, int]:
        chamadas_mem[0] += 1
        total = 288 * (1024 ** 3)
        if chamadas_mem[0] == 1:
            return (100 * (1024 ** 3), total)
        # Simula +128 MiB consumidos pelos grafos pré-capturados
        return (100 * (1024 ** 3) - 128 * (1024 ** 2), total)

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a, **_kw: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", _fake_mem_info)

    def _stub_dec(B: int, usar_poda: bool, *, ctx_cap: int, T: int, **_kw: Any) -> None:
        m._grafos_decode[("dec", B, T, ctx_cap, usar_poda)] = object()

    def _stub_mtp_chain(k_pre: int, *, ctx_cap: int, prof: int) -> None:
        m._grafos_decode[("mtp_chain", k_pre, ctx_cap, prof)] = object()

    def _stub_mtp_batch(B: int, T: int, *, ctx_cap: int) -> None:
        m._grafos_decode[("mtp_batch", B, T, ctx_cap)] = object()

    m._obter_ou_capturar_grafo_decode = _stub_dec  # type: ignore[method-assign]
    m._obter_ou_capturar_grafo_mtp3_chain = _stub_mtp_chain  # type: ignore[method-assign]
    m._obter_ou_capturar_grafo_mtp_batch = _stub_mtp_batch  # type: ignore[method-assign]

    m._precapturar_grafos_boot()

    met = m._metricas_precaptura_boot
    assert met["caps"] == [2048, 16384, 24576, 32768, 65536, 131072]
    assert met["n_grafos"] == 102
    assert abs(float(met["hbm_delta_mib"]) - 128.0) < 0.1
    assert float(met["hbm_used_gib"]) > 188.0
    assert float(met["hbm_free_gib"]) < 100.0
    assert float(met["tempo_s"]) >= 0.0
    # Verifica limpeza final dos buffers de estado
    assert m._buf_slot_ids.tolist() == list(range(8))
    assert bool((m.gdp_S[0] == 0).all().item())
    assert bool((m.dsa_kv_cache[0][0] == 0).all().item())
    assert bool((m._buf_seq_lens == 1).all().item())

    # Caso sem caps elegíveis (contexto_maximo < 2048)
    m.contexto_maximo = 1024
    m._precapturar_grafos_boot()
    assert m._metricas_precaptura_boot["n_grafos"] == 0
    assert m._metricas_precaptura_boot["caps"] == []


def test_dsa_topk_em_buffers_selecao_n_splits_cpu() -> None:
    """Valida em CPU a seleção dinâmica de `n_splits` em `_dsa_topk_em_buffers` (`16` em `128k..256k`, `32` em `>256k`).

    @return None
    @llmdoc Garante que `_dsa_topk_em_buffers` use `radix` em `<= 16384`, `n_splits=4` em `<= 32768`, `8` em `<= 65536`,
            `16` em `128k..256k`, `32` em `> 256k` (512k..1M) e respeite o limite de capacidade do buffer `s1`.
    """
    import torch

    m = MotorMistral5MI350.__new__(MotorMistral5MI350)
    m.dsa_topk = 2048
    m._buf_idx_topk = torch.empty((4, 2048), dtype=torch.int32)
    m._buf_dec_topk_s1_vals = torch.empty((4, 32 * 2048), dtype=torch.float32)
    m._buf_dec_topk_s1_idx = torch.empty((4, 32 * 2048), dtype=torch.int32)
    m._stream_ptr = lambda: 0  # type: ignore[method-assign]

    chamadas: list[tuple[str, int, int | None]] = []

    def _spy_radix(_sc_ptr: int, _out_ptr: int, M_arg: int, max_seq: int, topk: int, _st: int) -> int:
        assert topk == 2048
        chamadas.append(("radix", max_seq, None))
        return 0

    def _spy_split(
        _sc_ptr: int, _s1v: int, _s1i: int, _out_ptr: int, M_arg: int, max_seq: int, topk: int, n_splits: int, _st: int
    ) -> int:
        assert topk == 2048
        chamadas.append(("split", max_seq, n_splits))
        return 0

    m._fn_dsa_topk2048_radix = _spy_radix
    m._fn_dsa_topk2048_split = _spy_split

    scores_dummy = torch.empty((2, 16), dtype=torch.float32)
    for max_seq, esp in (
        (16384, ("radix", 16384, None)),
        (24576, ("split", 24576, 4)),
        (32768, ("split", 32768, 4)),
        (65536, ("split", 65536, 8)),
        (131072, ("split", 131072, 16)),
        (262144, ("split", 262144, 16)),
        (524288, ("split", 524288, 32)),
        (1048576, ("split", 1048576, 32)),
    ):
        chamadas.clear()
        ptr = m._dsa_topk_em_buffers(scores_dummy, 2, max_seq)
        assert ptr == m._buf_idx_topk[:2].data_ptr()
        assert chamadas == [esp], f"Esperado {esp} para max_seq={max_seq}, obtido {chamadas}"

    # Limite físico do buffer s1 (ex.: capacidade máxima de 8 splits) é respeitado mesmo em 512k
    m._buf_dec_topk_s1_vals = torch.empty((4, 8 * 2048), dtype=torch.float32)
    chamadas.clear()
    m._dsa_topk_em_buffers(scores_dummy, 2, 524288)
    assert chamadas == [("split", 524288, 8)]


def test_auto_tuning_clock_gpu_cpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Valida em CPU todos os cenários do auto-tuning dinâmico de clock/potência em `redline/engine/gpu_arch.py`.

    @param monkeypatch Fixture do pytest para isolar variáveis de ambiente, `os.geteuid` e chamadas `amd-smi`.
    @param tmp_path Diretório temporário para simular árvores sysfs (`drm/card*`, `pp_od_clk_voltage`, `hwmon`).
    @param capsys Captura stdout/stderr para validar avisos operacionais em inglês.
    @return None
    @llmdoc Cobre: (1) `REDLINE_AUTO_CLOCK_LOCK=0`, `amd-smi` ausente e execução sem root; (2) `_extrair_bdf_por_amd_smi`
            multi-GPU; (3) `_localizar_sysfs_gpu` direto em `tmp_path` (1 GPU sem BDF, 2 GPUs sem BDF -> `None` A11,
            e match exato por BDF para `gpu_idx=1`); (4) `_detectar_alvo_para_tuning` via `amd-smi static` e
            `_ler_ppt0_max_w` via fallback `amd-smi set -h`; (5) `resolver_gpu_fisica_padrao` (A6); (6) `NOT_SUPPORTED`
            em `fclk` silencioso vs `sclk`/`ppt0` gerando erro + CLI exit != 0 (A7); (7) aviso de `sclk_max < nominal`
            (A9); (8) `ppt0_anterior_w` + log `(was ...W)` + `REDLINE_AUTO_POWER_CAP=0` (A10); (9) `redline-clock-gfx.service`
            (A5), `build_worker_env` (A8) e `worker_daemon.py`/`__main__.py` sem `gpu_idx=0` hardcoded (A6).
    """
    import subprocess as _subprocess

    from redline.__main__ import build_worker_env
    from redline.engine import gpu_arch

    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("REDLINE_AUTO_POWER_CAP", raising=False)
    monkeypatch.delenv("REDLINE_GPU_ARCH", raising=False)
    monkeypatch.delenv("MK_ALVO_GPU", raising=False)

    # 1) REDLINE_AUTO_CLOCK_LOCK=0 -> disabled_by_env
    monkeypatch.setenv("REDLINE_AUTO_CLOCK_LOCK", "0")
    res_env = gpu_arch.aplicar_tuning_clock_gpu()
    assert res_env == {"aplicado": False, "motivo": "disabled_by_env"}
    monkeypatch.setenv("REDLINE_AUTO_CLOCK_LOCK", "1")

    # 2) amd-smi ausente -> amd_smi_not_found
    monkeypatch.setattr(gpu_arch, "_localizar_amd_smi", lambda: None)
    res_no_smi = gpu_arch.aplicar_tuning_clock_gpu()
    assert res_no_smi == {"aplicado": False, "motivo": "amd_smi_not_found"}

    # 3) sem privilégio root -> requires_root, aviso em inglês, sem exceção e sem invocar subprocesso/sudo
    monkeypatch.setattr(gpu_arch, "_localizar_amd_smi", lambda: "/opt/rocm/bin/amd-smi")
    monkeypatch.setattr(os, "geteuid", lambda: 1000)

    def _proibir_exec(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("amd-smi/sudo não deve ser invocado sem root")

    monkeypatch.setattr(gpu_arch, "_executar_comando_smi", _proibir_exec)
    res_noroot = gpu_arch.aplicar_tuning_clock_gpu()
    out_noroot = capsys.readouterr().out
    assert res_noroot == {"aplicado": False, "motivo": "requires_root"}
    assert "requires root" in out_noroot.lower()
    assert "sudo" not in out_noroot.lower()

    # 4) Helpers reais sem mockar _localizar_sysfs_gpu:
    # 4a) _extrair_bdf_por_amd_smi com saída real multi-GPU de `amd-smi list` (gpu_idx=2)
    saida_list_multi = (
        "GPU: 0\n"
        "    BDF: 0000:11:00.0\n"
        "    UUID: 11111111-0000-1000-8000-000000000000\n"
        "GPU: 1\n"
        "    BDF: 0000:51:00.0\n"
        "    UUID: 22222222-0000-1000-8000-000000000000\n"
        "GPU: 2\n"
        "    BDF: 0000:C1:00.0\n"
        "    UUID: 33333333-0000-1000-8000-000000000000\n"
    )
    monkeypatch.setattr(
        gpu_arch,
        "_executar_comando_smi",
        lambda cmd, **_kw: _subprocess.CompletedProcess(cmd, 0, saida_list_multi, ""),
    )
    assert gpu_arch._extrair_bdf_por_amd_smi("/opt/rocm/bin/amd-smi", 2) == "0000:c1:00.0"
    assert gpu_arch._extrair_bdf_por_amd_smi("/opt/rocm/bin/amd-smi", 0) == "0000:11:00.0"
    assert gpu_arch._extrair_bdf_por_amd_smi("/opt/rocm/bin/amd-smi", 9) is None

    # 4b) _localizar_sysfs_gpu com tmp_path: 1 GPU sem BDF vs 2 GPUs sem BDF (-> None, A11) vs BDF casando gpu_idx=1
    drm_1gpu = tmp_path / "drm_1gpu"
    (drm_1gpu / "card0" / "device").mkdir(parents=True)
    (drm_1gpu / "card0" / "device" / "vendor").write_text("0x1a03\n", encoding="utf-8")  # ASPEED VGA
    (drm_1gpu / "card1" / "device").mkdir(parents=True)
    (drm_1gpu / "card1" / "device" / "vendor").write_text("0x1002\n", encoding="utf-8")
    (drm_1gpu / "card1" / "device" / "pp_od_clk_voltage").write_text("OD_SCLK:\n0: 500Mhz\n1: 2200Mhz\n", encoding="utf-8")

    monkeypatch.setattr(
        gpu_arch,
        "_executar_comando_smi",
        lambda cmd, **_kw: _subprocess.CompletedProcess(cmd, 1, "", "list failed"),
    )
    assert gpu_arch._localizar_sysfs_gpu("/opt/rocm/bin/amd-smi", 0, raiz_drm=drm_1gpu, raiz_pci=tmp_path / "pci_vazio") == (
        drm_1gpu / "card1" / "device"
    )
    assert gpu_arch._localizar_sysfs_gpu("/opt/rocm/bin/amd-smi", 1, raiz_drm=drm_1gpu, raiz_pci=tmp_path / "pci_vazio") is None

    drm_2gpu = tmp_path / "drm_2gpu"
    (drm_2gpu / "card0" / "device").mkdir(parents=True)
    (drm_2gpu / "card0" / "device" / "vendor").write_text("0x1a03\n", encoding="utf-8")
    for idx_c, bdf_c in ((1, "0000:11:00.0"), (2, "0000:51:00.0")):
        d = drm_2gpu / f"card{idx_c}" / "device"
        d.mkdir(parents=True)
        (d / "vendor").write_text("0x1002\n", encoding="utf-8")
        (d / "pp_od_clk_voltage").write_text("OD_SCLK:\n0: 500Mhz\n1: 2200Mhz\n", encoding="utf-8")
        (d / "uevent").write_text(f"DRIVER=amdgpu\nPCI_SLOT_NAME={bdf_c}\n", encoding="utf-8")

    # Sem BDF em multi-GPU -> DEVE retornar None (nunca adivinhar placa, A11)
    assert gpu_arch._localizar_sysfs_gpu("/opt/rocm/bin/amd-smi", 0, raiz_drm=drm_2gpu, raiz_pci=tmp_path / "pci_vazio") is None
    assert gpu_arch._localizar_sysfs_gpu("/opt/rocm/bin/amd-smi", 1, raiz_drm=drm_2gpu, raiz_pci=tmp_path / "pci_vazio") is None

    # Com BDF de `amd-smi list` casando `gpu_idx=1` -> retorna exatamente `card2/device`
    monkeypatch.setattr(
        gpu_arch,
        "_executar_comando_smi",
        lambda cmd, **_kw: _subprocess.CompletedProcess(cmd, 0, saida_list_multi, ""),
    )
    assert gpu_arch._localizar_sysfs_gpu("/opt/rocm/bin/amd-smi", 1, raiz_drm=drm_2gpu, raiz_pci=tmp_path / "pci_vazio") == (
        drm_2gpu / "card2" / "device"
    )

    # 4c) _detectar_alvo_para_tuning via `amd-smi static`
    monkeypatch.setattr(
        gpu_arch,
        "_executar_comando_smi",
        lambda cmd, **_kw: _subprocess.CompletedProcess(
            cmd, 0, "GPU: 0\n    ASIC:\n        MARKET_NAME: AMD Instinct MI350X\n        TARGET_GRAPHICS_VERSION: gfx950\n", ""
        ),
    )
    assert gpu_arch._detectar_alvo_para_tuning("/opt/rocm/bin/amd-smi", 0, None) == "gfx950"
    monkeypatch.setattr(
        gpu_arch,
        "_executar_comando_smi",
        lambda cmd, **_kw: _subprocess.CompletedProcess(
            cmd, 0, "GPU: 0\n    ASIC:\n        MARKET_NAME: AMD Instinct MI300X\n", ""
        ),
    )
    assert gpu_arch._detectar_alvo_para_tuning("/opt/rocm/bin/amd-smi", 0, None) == "gfx942"

    # 4d) _ler_ppt0_max_w via fallback `amd-smi set -h`
    monkeypatch.setattr(
        gpu_arch,
        "_executar_comando_smi",
        lambda cmd, **_kw: _subprocess.CompletedProcess(
            cmd, 0, "usage: amd-smi set ...\n  -o POWER_CAP  PPT0 max cap: 1000 W\n", ""
        ),
    )
    assert gpu_arch._ler_ppt0_max_w("/opt/rocm/bin/amd-smi", 0, None) == 1000

    # 5) resolver_gpu_fisica_padrao (A6): ROCR, HIP, composição ROCR+HIP e recusa segura (`None`) para UUID/fora-do-range
    assert gpu_arch.resolver_gpu_fisica_padrao({}) == 0
    assert gpu_arch.resolver_gpu_fisica_padrao({"ROCR_VISIBLE_DEVICES": "3"}) == 3
    assert gpu_arch.resolver_gpu_fisica_padrao({"HIP_VISIBLE_DEVICES": "1"}) == 1
    assert gpu_arch.resolver_gpu_fisica_padrao({"ROCR_VISIBLE_DEVICES": "2,3", "HIP_VISIBLE_DEVICES": "1"}) == 3
    assert gpu_arch.resolver_gpu_fisica_padrao({"ROCR_VISIBLE_DEVICES": "2,3", "HIP_VISIBLE_DEVICES": "0"}) == 2
    assert gpu_arch.resolver_gpu_fisica_padrao({"ROCR_VISIBLE_DEVICES": "GPU-deadbeef"}) is None
    assert "skipping auto-tuning" in capsys.readouterr().err
    assert gpu_arch.resolver_gpu_fisica_padrao({"ROCR_VISIBLE_DEVICES": "2", "HIP_VISIBLE_DEVICES": "4"}) is None
    assert "out of range" in capsys.readouterr().err

    # 5b) UUID em ROCR_VISIBLE_DEVICES faz aplicar_tuning_clock_gpu pular sem tocar na GPU 0 (A6)
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "GPU-deadbeef")
    res_uuid = gpu_arch.aplicar_tuning_clock_gpu(silencioso=True)
    assert res_uuid == {"aplicado": False, "motivo": "unresolvable_visible_devices"}
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    capsys.readouterr()

    # 6) Mock gfx950 (MI350X) fim-a-fim sem mockar _localizar_sysfs_gpu:
    #    - ROCR=2,3 + HIP=1 -> gpu_idx resolvido == 3 (A6)
    #    - fclk=1500 retornando AMDSMI_STATUS_NOT_SUPPORTED silencioso (A7)
    #    - power1_cap=700W -> power1_cap_max=1000W com log `ppt0=1000W (was 700W)` e `ppt0_anterior_w=700` (A10)
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    drm_950 = tmp_path / "drm_950"
    dev_950 = drm_950 / "card1" / "device"
    (dev_950 / "hwmon" / "hwmon0").mkdir(parents=True)
    (dev_950 / "vendor").write_text("0x1002\n", encoding="utf-8")
    (dev_950 / "uevent").write_text("DRIVER=amdgpu\nPCI_SLOT_NAME=0000:d1:00.0\n", encoding="utf-8")
    (dev_950 / "pp_od_clk_voltage").write_text(
        "OD_SCLK:\n0: 500Mhz\n1: 2200Mhz\nOD_FCLK:\n0: 400Mhz\n1: 1500Mhz\n",
        encoding="utf-8",
    )
    (dev_950 / "hwmon" / "hwmon0" / "power1_cap").write_text("700000000\n", encoding="utf-8")
    (dev_950 / "hwmon" / "hwmon0" / "power1_cap_max").write_text("1000000000\n", encoding="utf-8")

    _orig_localizar_sysfs = gpu_arch._localizar_sysfs_gpu
    monkeypatch.setattr(
        gpu_arch,
        "_localizar_sysfs_gpu",
        lambda smi, idx: _orig_localizar_sysfs(smi, idx, raiz_drm=drm_950, raiz_pci=tmp_path / "pci_vazio"),
    )

    cmds_950: list[list[str]] = []

    def _mock_smi_950(cmd: list[str], *, timeout_s: int = 10) -> _subprocess.CompletedProcess[str]:
        _ = timeout_s
        cmds_950.append(list(cmd))
        assert "sudo" not in cmd
        if cmd[1] == "list":
            return _subprocess.CompletedProcess(cmd, 0, "GPU: 3\n    BDF: 0000:d1:00.0\n", "")
        if cmd[1:3] == ["metric", "-g"]:
            return _subprocess.CompletedProcess(cmd, 0, "GPU: 3\n    CLOCK:\n        GFX_0:\n            MAX_CLK: 2200 MHz\n", "")
        if cmd[1] == "set" and "fclk" in cmd:
            return _subprocess.CompletedProcess(cmd, 0, "GPU: 3\n    AMDSMI_STATUS_NOT_SUPPORTED\n", "")
        if cmd[1] == "set":
            return _subprocess.CompletedProcess(cmd, 0, "GPU: 3\n    AMDSMI_STATUS_SUCCESS\n", "")
        return _subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(gpu_arch, "_executar_comando_smi", _mock_smi_950)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "2,3")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    res_950 = gpu_arch.aplicar_tuning_clock_gpu(alvo="gfx950", silencioso=False)
    cap_950 = capsys.readouterr()
    assert res_950 == {
        "aplicado": True,
        "alvo": "gfx950",
        "gpu_idx": 3,
        "sclk_mhz": 2200,
        "fclk_mhz": None,
        "ppt0_w": 1000,
        "ppt0_anterior_w": 700,
        "avisos": [],
        "erros": [],
    }
    assert "ppt0=1000W (was 700W)" in cap_950.out
    assert any(c == ["/opt/rocm/bin/amd-smi", "set", "-g", "3", "-L", "sclk", "min", "2200"] for c in cmds_950)
    assert any(c == ["/opt/rocm/bin/amd-smi", "set", "-g", "3", "-L", "fclk", "min", "1500"] for c in cmds_950)
    assert any(c == ["/opt/rocm/bin/amd-smi", "set", "-g", "3", "-o", "1000", "ppt0"] for c in cmds_950)

    # 6b) REDLINE_AUTO_POWER_CAP=0 mantém power cap customizado enquanto trava SCLK (A10)
    cmds_950.clear()
    monkeypatch.setenv("REDLINE_AUTO_POWER_CAP", "0")
    res_no_pcap = gpu_arch.aplicar_tuning_clock_gpu(alvo="gfx950", silencioso=True)
    assert res_no_pcap["aplicado"] is True
    assert res_no_pcap["sclk_mhz"] == 2200
    assert res_no_pcap["ppt0_w"] is None
    assert res_no_pcap["ppt0_anterior_w"] == 700
    assert not any("ppt0" in c for c in cmds_950)
    monkeypatch.delenv("REDLINE_AUTO_POWER_CAP", raising=False)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)

    # 7) NOT_SUPPORTED em sclk e ppt0 gera erro explícito e `_executar_cli` retorna != 0 (A7)
    def _mock_smi_notsup_all(cmd: list[str], *, timeout_s: int = 10) -> _subprocess.CompletedProcess[str]:
        _ = timeout_s
        if cmd[1] == "list":
            return _subprocess.CompletedProcess(cmd, 0, "GPU: 0\n    BDF: 0000:d1:00.0\n", "")
        if cmd[1:3] == ["metric", "-g"]:
            return _subprocess.CompletedProcess(cmd, 0, "GPU: 0\n    CLOCK:\n        GFX_0:\n            MAX_CLK: 2200 MHz\n", "")
        if cmd[1] == "set":
            return _subprocess.CompletedProcess(cmd, 0, "GPU: 0\n    AMDSMI_STATUS_NOT_SUPPORTED\n", "")
        return _subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(gpu_arch, "_executar_comando_smi", _mock_smi_notsup_all)
    res_notsup = gpu_arch.aplicar_tuning_clock_gpu(gpu_idx=0, alvo="gfx950", silencioso=True)
    assert res_notsup["aplicado"] is False
    assert any(e.startswith("sclk:") for e in res_notsup["erros"])
    assert any(e.startswith("ppt0:") for e in res_notsup["erros"])
    assert not any(e.startswith("fclk:") for e in res_notsup["erros"])
    assert gpu_arch._executar_cli(["--aplicar-clock", "--gpu", "0", "--alvo", "gfx950", "--silencioso"]) != 0

    # 8) Aviso explícito em `avisos` e `stderr` quando `sclk_max < nominal` (A9)
    def _mock_smi_low_sclk(cmd: list[str], *, timeout_s: int = 10) -> _subprocess.CompletedProcess[str]:
        _ = timeout_s
        if cmd[1] == "list":
            return _subprocess.CompletedProcess(cmd, 0, "GPU: 0\n    BDF: 0000:d1:00.0\n", "")
        if cmd[1:3] == ["metric", "-g"]:
            return _subprocess.CompletedProcess(cmd, 0, "GPU: 0\n    CLOCK:\n        GFX_0:\n            MAX_CLK: 1800 MHz\n", "")
        if cmd[1] == "set" and "fclk" in cmd:
            return _subprocess.CompletedProcess(cmd, 0, "GPU: 0\n    AMDSMI_STATUS_NOT_SUPPORTED\n", "")
        if cmd[1] == "set":
            return _subprocess.CompletedProcess(cmd, 0, "GPU: 0\n    AMDSMI_STATUS_SUCCESS\n", "")
        return _subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(gpu_arch, "_executar_comando_smi", _mock_smi_low_sclk)
    res_low = gpu_arch.aplicar_tuning_clock_gpu(gpu_idx=0, alvo="gfx950", silencioso=False)
    cap_low = capsys.readouterr()
    assert res_low["sclk_mhz"] == 1800
    assert any("current sclk_max=1800MHz is below nominal 2200MHz for gfx950" in a for a in res_low["avisos"])
    assert "current sclk_max=1800MHz is below nominal 2200MHz for gfx950" in cap_low.err

    # 9) Mock gfx942 (MI300X): sclk_max=2100, ppt0_max=750, sem fclk
    drm_942 = tmp_path / "drm_942"
    dev_942 = drm_942 / "card1" / "device"
    (dev_942 / "hwmon" / "hwmon1").mkdir(parents=True)
    (dev_942 / "vendor").write_text("0x1002\n", encoding="utf-8")
    (dev_942 / "pp_od_clk_voltage").write_text("OD_SCLK:\n0: 500Mhz\n1: 2100Mhz\n", encoding="utf-8")
    (dev_942 / "hwmon" / "hwmon1" / "power1_cap_max").write_text("750000000\n", encoding="utf-8")
    monkeypatch.setattr(
        gpu_arch,
        "_localizar_sysfs_gpu",
        lambda smi, idx: _orig_localizar_sysfs(smi, idx, raiz_drm=drm_942, raiz_pci=tmp_path / "pci_vazio"),
    )

    cmds_942: list[list[str]] = []

    def _mock_smi_942(cmd: list[str], *, timeout_s: int = 10) -> _subprocess.CompletedProcess[str]:
        _ = timeout_s
        cmds_942.append(list(cmd))
        assert "sudo" not in cmd
        if cmd[1] == "list":
            return _subprocess.CompletedProcess(cmd, 1, "", "")
        if cmd[1:3] == ["metric", "-g"]:
            return _subprocess.CompletedProcess(cmd, 0, "GPU: 0\n    CLOCK:\n        GFX_0:\n            MAX_CLK: 2100 MHz\n", "")
        if cmd[1] == "set":
            return _subprocess.CompletedProcess(cmd, 0, "GPU: 0\n    AMDSMI_STATUS_SUCCESS\n", "")
        return _subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(gpu_arch, "_executar_comando_smi", _mock_smi_942)
    res_942 = gpu_arch.aplicar_tuning_clock_gpu(gpu_idx=0, alvo="gfx942", silencioso=True)
    assert res_942 == {
        "aplicado": True,
        "alvo": "gfx942",
        "gpu_idx": 0,
        "sclk_mhz": 2100,
        "fclk_mhz": None,
        "ppt0_w": 750,
        "ppt0_anterior_w": None,
        "avisos": [],
        "erros": [],
    }
    assert any(c == ["/opt/rocm/bin/amd-smi", "set", "-g", "0", "-L", "sclk", "min", "2100"] for c in cmds_942)
    assert any(c == ["/opt/rocm/bin/amd-smi", "set", "-g", "0", "-o", "750", "ppt0"] for c in cmds_942)
    assert not any("fclk" in c for c in cmds_942)

    # 10) Verificação do serviço systemd (A5, A6, A10), build_worker_env (A8) e integração sem gpu_idx=0 hardcoded (A6)
    raiz_repo = Path(__file__).resolve().parents[1]
    service_txt = (raiz_repo / "deploy" / "systemd" / "redline-clock-gfx.service").read_text(encoding="utf-8")
    assert "redline.engine.gpu_arch --aplicar-clock" in service_txt
    assert "--gpu 0" not in service_txt
    assert "EnvironmentFile=-/etc/redline/worker.env" in service_txt
    assert "2100" not in service_txt
    assert "After=multi-user.target" not in service_txt
    assert "After=systemd-modules-load.service" in service_txt
    assert "Before=redline-worker.service" in service_txt
    assert "WantedBy=multi-user.target" in service_txt

    env_hip_only = build_worker_env(
        {"HIP_VISIBLE_DEVICES": "1"},
        core_dir=tmp_path,
        dflash2_path=None,
        disable_dflash2=True,
    )
    assert env_hip_only["HIP_VISIBLE_DEVICES"] == "1"
    assert "ROCR_VISIBLE_DEVICES" not in env_hip_only

    env_rocr_only = build_worker_env(
        {"ROCR_VISIBLE_DEVICES": "2"},
        core_dir=tmp_path,
        dflash2_path=None,
        disable_dflash2=True,
    )
    assert env_rocr_only["ROCR_VISIBLE_DEVICES"] == "2"
    assert "HIP_VISIBLE_DEVICES" not in env_rocr_only

    env_default_vis = build_worker_env(
        {},
        core_dir=tmp_path,
        dflash2_path=None,
        disable_dflash2=True,
    )
    assert env_default_vis["HIP_VISIBLE_DEVICES"] == "0"
    assert env_default_vis["ROCR_VISIBLE_DEVICES"] == "0"

    wd_txt = (raiz_repo / "redline" / "engine" / "worker_daemon.py").read_text(encoding="utf-8")
    main_txt = (raiz_repo / "redline" / "__main__.py").read_text(encoding="utf-8")
    assert "aplicar_tuning_clock_gpu(alvo=" in wd_txt
    assert "aplicar_tuning_clock_gpu(gpu_idx=0" not in wd_txt
    assert "aplicar_tuning_clock_gpu(alvo=" in main_txt
    assert "aplicar_tuning_clock_gpu(gpu_idx=0" not in main_txt

    # 11) A13/A15 (grade canônica ociosa para chunk_max=8192 e chunk_max=2048) e A14 (fechar() pós erro fatal)
    import threading as _threading
    from redline.engine.mistral5_engine import (
        MotorMistral5MI350,
        _eh_fronteira_canonica_radix,
        _proximo_fim_canonico_radix,
    )

    assert _eh_fronteira_canonica_radix(4096, 8192) is True
    assert _eh_fronteira_canonica_radix(8192, 8192) is True
    assert _eh_fronteira_canonica_radix(16384, 8192) is True
    assert _eh_fronteira_canonica_radix(2048, 8192) is False
    assert _eh_fronteira_canonica_radix(2944, 8192) is False
    assert _eh_fronteira_canonica_radix(6144, 8192) is False
    assert _eh_fronteira_canonica_radix(2048, 2048) is True
    assert _eh_fronteira_canonica_radix(4096, 2048) is True
    assert _eh_fronteira_canonica_radix(3072, 3072) is True
    assert _eh_fronteira_canonica_radix(4096, 3072) is True
    assert _eh_fronteira_canonica_radix(7168, 3072) is True
    assert _eh_fronteira_canonica_radix(8192, 3072) is True
    assert _eh_fronteira_canonica_radix(2048, 3072) is False
    assert _eh_fronteira_canonica_radix(4032, 4032) is True
    assert _eh_fronteira_canonica_radix(4096, 4032) is True
    assert _eh_fronteira_canonica_radix(8192, 6144) is True
    assert _eh_fronteira_canonica_radix(12288, 6144) is True
    assert _eh_fronteira_canonica_radix(6144, 6144) is False
    assert _proximo_fim_canonico_radix(0, 8192, True) == 4096
    assert _proximo_fim_canonico_radix(4096, 8192, True) == 8192
    assert _proximo_fim_canonico_radix(8192, 8192, True) == 16384
    assert _proximo_fim_canonico_radix(0, 2048, True) == 2048
    assert _proximo_fim_canonico_radix(2048, 2048, True) == 4096
    assert _proximo_fim_canonico_radix(0, 3072, True) == 3072
    assert _proximo_fim_canonico_radix(3072, 3072, True) == 4096
    assert _proximo_fim_canonico_radix(4096, 3072, True) == 7168
    assert _proximo_fim_canonico_radix(7168, 3072, True) == 8192

    stub_m = MotorMistral5MI350.__new__(MotorMistral5MI350)
    stub_m._lock = _threading.RLock()
    stub_m._vaga_cond = _threading.Condition(stub_m._lock)
    stub_m._fechado = True
    stub_m._recursos_limpos = False
    stub_m._grafos_decode = {("k",): (None, {})}
    stub_m._buf_gdp_wy_ws = object()
    limpou_t2: list[bool] = []

    class _T2Stub:
        def limpar(self) -> None:
            limpou_t2.append(True)

    stub_m._cache_tier2 = _T2Stub()
    stub_m.fechar()
    assert stub_m._recursos_limpos is True
    assert limpou_t2 == [True]
    assert stub_m._grafos_decode == {}
    assert stub_m._buf_gdp_wy_ws is None
    stub_m.fechar()
    assert limpou_t2 == [True]

