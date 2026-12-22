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
from redline.server.backend.base import MOTIVOS_FIM
from redline.server.backend.mi300_worker import (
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
    assert fim_ok["tipo"] == "fim" and fim_ok["motivo"] == "fim_turno" and fim_ok["motivo"] in MOTIVOS_FIM

    # A10: término sem EOS -> motivo == "max_tokens" (nunca "comprimento")
    def _stub_gen_max(ids_in: list[int], **_kwargs: Any):
        saida = tok.encode("Cortado")
        yield {"tipo": "tokens", "ids": saida, "tokens_reaproveitados": 0, "ttft_ms": 5.0, "tokens_saida": len(saida), "decode_tok_s": 50.0}
        yield {"tipo": "resumo", "tokens_entrada": len(ids_in), "tokens_reaproveitados": 0, "tokens_saida": len(saida), "ttft_ms": 5.0, "decode_tok_s": 50.0}

    motor._gerar_ids_iter = _stub_gen_max  # type: ignore[method-assign]
    evs_max = list(motor.gerar_streaming_requisicao({"ids_entrada": [1, 50], "max_tokens": 7}))
    assert evs_max[-1]["motivo"] == "max_tokens" and evs_max[-1]["motivo"] in MOTIVOS_FIM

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
    """Valida A64/A65/A66 (`interpretar_eventos` com chamada nativa + truncada) e A67 (`build_parser` sem abortar).

    @param monkeypatch Fixture pytest para simular GPU não suportada na CLI.
    @return None
    @llmdoc Prova em CPU que `interpretar_eventos` limpa o prefixo `<tool_call>` semeado ao receber chamada nativa,
            impõe `chamada_unica` e validação de schema, rejeita chamada truncada em `max_tokens` e que
            `build_parser()` não dispara `RuntimeError` em GPU fora de `gfx942`/`gfx950`.
    """
    from redline.__main__ import build_parser
    from redline.engine import gpu_arch
    from redline.server.backend.tools import PreparoFerramentas, interpretar_eventos

    esquemas = {
        "get_weather": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "additionalProperties": False,
        }
    }
    preparo_forcado = PreparoFerramentas(
        ferramentas=[{"type": "function", "function": {"name": "get_weather", "parameters": esquemas["get_weather"]}}],
        esquemas=esquemas,
        prefixo="<tool_call>\n<function=get_weather>\n",
        chamada_unica=True,
    )
    evs = list(
        interpretar_eventos(
            iter([
                {"tipo": "chamada", "id": "call_0", "nome": "get_weather", "argumentos": {"city": "SP"}},
                {"tipo": "chamada", "id": "call_1", "nome": "get_weather", "argumentos": {"city": "RJ"}},
                {"tipo": "fim", "motivo": "chamada"},
            ]),
            preparo_forcado,
            raciocinio_aberto=False,
        )
    )
    # A64: nenhum texto espúrio `<tool_call>` emitido; A65: 2ª chamada descartada por chamada_unica
    assert [e for e in evs if e["tipo"] == "texto"] == []
    chamadas = [e for e in evs if e["tipo"] == "chamada"]
    assert len(chamadas) == 1 and chamadas[0]["argumentos"] == {"city": "SP"}
    fim = [e for e in evs if e["tipo"] == "fim"][0]
    assert fim["motivo"] == "chamada"
    assert any("at most one call" in d for d in fim.get("diagnostico_ferramentas", []))

    # A65: função desconhecida cai para texto + diagnóstico e motivo volta para fim_turno
    evs_unk = list(
        interpretar_eventos(
            iter([
                {"tipo": "chamada", "id": "call_0", "nome": "inexistente", "argumentos": {}},
                {"tipo": "fim", "motivo": "chamada"},
            ]),
            PreparoFerramentas(ferramentas=[], esquemas=esquemas, prefixo="", chamada_unica=False),
            raciocinio_aberto=False,
        )
    )
    assert [e for e in evs_unk if e["tipo"] == "chamada"] == []
    assert any("unknown function" in d for d in evs_unk[-1].get("diagnostico_ferramentas", []))
    assert evs_unk[-1]["motivo"] == "fim_turno"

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

    # A68 + A70: exercício direto de MotorMI300.gerar_streaming (self.modelo, nunca self.config)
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
        m_http.contexto_max = 8192
        m_http.saida_maxima = 4096
        m_http.raciocinio_padrao = False
        m_http._vagas = 8
        m_http._trava = _th.Lock()
        m_http._trava_estado = _th.Lock()
        m_http._cache_radix = None
        m_http._requisicoes_ativas = {}
        m_http._ultimo_erro = None
        m_http._cache_radix_ultimo = {}
        m_http._relogio = _time.perf_counter
        m_http._tokenizador = _TokCountFake()
        m_http._validar_pedido = lambda _p, **_kw: (preparo_forcado, [], 0)  # type: ignore[method-assign]
        m_http._contar_tokens_texto = lambda *_a, **_kw: 16  # type: ignore[method-assign]
        m_http._obter_telemetria_cache_radix = lambda: {}  # type: ignore[method-assign]
        m_http._registrar_inicio_requisicao = lambda *_a, **_kw: "req_t"  # type: ignore[method-assign]
        m_http._atualizar_requisicao = lambda *_a, **_kw: None  # type: ignore[method-assign]
        m_http._finalizar_requisicao = lambda *_a, **_kw: None  # type: ignore[method-assign]
        m_http._invocar_transporte = lambda _req, evs=eventos_worker: iter(evs)  # type: ignore[method-assign]

        pedido_t = {
            "id": "req_a68_a70",
            "mensagens": [{"papel": "user", "conteudo": "tempo"}],
            "max_tokens": 16,
            "ferramentas": [
                {
                    "nome": "get_weather",
                    "descricao": "weather",
                    "parametros": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "additionalProperties": False,
                    },
                }
            ],
            "escolha_ferramenta": {"tipo": "especifica", "nome": "get_weather"},
        }
        evs_m = list(m_http.gerar_streaming(pedido_t))
        if not espera_prefixo_chatml:
            txt_m = "".join(e["delta"] for e in evs_m if e["tipo"] == "texto")
            assert txt_m == "get_wea" and "<tool_call>" not in txt_m
        else:
            chs_m = [e for e in evs_m if e["tipo"] == "chamada"]
            assert len(chs_m) == 1 and chs_m[0]["nome"] == "get_weather" and chs_m[0]["argumentos"] == {"city": "SP"}

    # A65: schema malformado (anyOf não lista) cai para texto + diagnóstico sem derrubar o stream
    evs_bad_schema = list(
        interpretar_eventos(
            iter([
                {"tipo": "chamada", "id": "call_0", "nome": "bad_tool", "argumentos": {"x": "1"}},
                {"tipo": "fim", "motivo": "chamada"},
            ]),
            PreparoFerramentas(
                ferramentas=[],
                esquemas={"bad_tool": {"type": "object", "properties": {"x": {"anyOf": "invalido"}}}},
                prefixo="",
                chamada_unica=False,
            ),
            raciocinio_aberto=False,
        )
    )
    assert [e for e in evs_bad_schema if e["tipo"] == "chamada"] == []
    assert evs_bad_schema[-1]["motivo"] == "fim_turno"
    assert evs_bad_schema[-1].get("diagnostico_ferramentas")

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
                `FilaMultiplexada` (`A5`/`A11`) e `mtp_aceitacao` na escala `[0.0, 1.0]` com denominador exato de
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
    from redline.server.backend.tools import PreparoFerramentas
    from redline.server.core.queue import FilaMultiplexada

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
    from redline.server.backend.base import padroes_amostragem_modo
    from redline.server.translators.anthropic import converter_corpo as converter_anthropic
    from redline.server.translators.openai import _parametros_comuns as params_openai

    p_m5 = padroes_amostragem_modo(False, modelo="Mistral5-Flash-422B")
    assert p_m5 == {"temperatura": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.005, "presence_penalty": 0.0}
    p_q4 = padroes_amostragem_modo(False, modelo="Qwen4-35B-A3B")
    assert p_q4 == {"temperatura": 0.7, "top_p": 0.80, "top_k": 20, "presence_penalty": 1.5}
    p_fn = padroes_amostragem_modo(True, modelo="Qwen3.8-Flash-Next")
    assert p_fn == {"temperatura": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}

    ped_anth_m5 = converter_anthropic(
        {"model": "claude-sonnet-4", "max_tokens": 64, "messages": [{"role": "user", "content": "oi"}]},
        modelo_ativo="Mistral5-Flash-422B",
    )
    assert ped_anth_m5["temperatura"] == 1.0 and ped_anth_m5["top_p"] == 1.0 and ped_anth_m5["top_k"] == 0
    assert ped_anth_m5["min_p"] == pytest.approx(0.005) and ped_anth_m5["presence_penalty"] == 0.0
    ped_anth_q4 = converter_anthropic(
        {"model": "Qwen4-35B-A3B", "max_tokens": 64, "messages": [{"role": "user", "content": "oi"}]},
        modelo_ativo="Qwen4-35B-A3B",
    )
    assert ped_anth_q4["temperatura"] == 0.7 and ped_anth_q4["presence_penalty"] == 1.5 and "min_p" not in ped_anth_q4

    par_oai_m5 = params_openai({}, raciocinio_ativo=False, modelo_ativo="Mistral5-Flash-422B")
    assert par_oai_m5["temperatura"] == 1.0 and par_oai_m5["top_p"] == 1.0 and par_oai_m5["top_k"] == 0
    assert par_oai_m5["min_p"] == pytest.approx(0.005) and par_oai_m5["presence_penalty"] == 0.0

    # A6: reasoning_effort="high" no Mistral 5 permanece "high" (não sobe para "max"), preservando Qwen intacto
    from redline.server.translators.openai import _opcoes_raciocinio as opcoes_rac_oai
    assert opcoes_rac_oai({"reasoning_effort": "high"}, modelo_ativo="Mistral5-Flash-422B") == {"reasoning_effort": "high"}
    assert opcoes_rac_oai({"reasoning_effort": "max"}, modelo_ativo="Mistral5-Flash-422B") == {"reasoning_effort": "max"}
    assert opcoes_rac_oai({"reasoning_effort": "high"}, modelo_ativo="Qwen4-35B-A3B") == {"reasoning_effort": "xhigh"}

    # A7: _resolver_min_p_pedido não engole nem depende de REDLINE_PRESENCE_PENALTY_MISTRAL inválida
    w_m5_a7 = MotorMI300.__new__(MotorMI300)
    w_m5_a7.modelo = "Mistral5-Flash-422B"
    os.environ["REDLINE_PRESENCE_PENALTY_MISTRAL"] = "invalido_teste"
    try:
        assert w_m5_a7._resolver_min_p_pedido({}, False) == pytest.approx(0.005)
    finally:
        os.environ.pop("REDLINE_PRESENCE_PENALTY_MISTRAL", None)

    # A9: ValueError em motor.estado() via id_modelo_ativo vira erro JSON no contrato Anthropic
    from redline.server.translators.anthropic import tratar_mensagens as tratar_mensagens_anth

    class _MotorEstadoFalho:
        suporta_multimodal = False
        raciocinio_padrao = False

        def estado(self) -> dict[str, Any]:
            raise ValueError("estado corrompido simulado")

    resp_a9 = tratar_mensagens_anth({
        "corpo": {"model": "Mistral5-Flash-422B", "max_tokens": 16, "messages": [{"role": "user", "content": "oi"}]},
        "motor": _MotorEstadoFalho(),
    })
    assert resp_a9["status"] == 500 and resp_a9["json"]["type"] == "error" and resp_a9["json"]["error"]["type"] == "api_error"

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
    m_http.contexto_max = 1048576
    m_http.contexto_maximo = 1048576
    m_http.saida_maxima = 32000
    m_http.raciocinio_padrao = False
    m_http._vagas = 8
    m_http._trava = threading.Lock()
    m_http._trava_estado = threading.Lock()
    m_http._cache_radix = None
    m_http._seq_requisicao = 0
    m_http._em_curso = 0
    m_http._estado = {
        "state": "ocioso",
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
    m_http._validar_pedido = lambda _p, **_kw: (PreparoFerramentas(ferramentas=None, esquemas={}, prefixo="", chamada_unica=False), [], 0)  # type: ignore[method-assign]
    m_http._contar_tokens_texto = lambda *_a, **_kw: 8192  # type: ignore[method-assign]
    m_http._obter_telemetria_cache_radix = lambda: {}  # type: ignore[method-assign]
    snapshots_estado: list[dict[str, Any]] = []
    orig_atualizar = MotorMI300._atualizar_requisicao

    def _spy_atualizar(chave: Any, **kw: Any) -> None:
        orig_atualizar(m_http, chave, **kw)
        ent = m_http._requisicoes_ativas.get(chave)
        if ent is not None:
            snapshots_estado.append({"fase": ent.get("fase"), "info": dict(ent.get("info") or {})})

    m_http.capacidade = 8
    m_http._atualizar_requisicao = _spy_atualizar  # type: ignore[method-assign]
    m_http._invocar_transporte = lambda _req: iter(evs_m5)  # type: ignore[method-assign]

    class _RegistroStub:
        """Stub mínimo do Registro de métricas para validar `FilaMultiplexada` de ponta a ponta.

        @llmdoc Captura métricas publicadas e linhas de requisição gravadas por `FilaMultiplexada._registrar_linha`.
        """

        def __init__(self) -> None:
            self.metricas: list[tuple[str, float]] = []
            self.linhas: list[dict[str, Any]] = []

        def publicar(self, nome: str, valor: float, _agora: float) -> None:
            self.metricas.append((nome, valor))

        def registrar_requisicao(self, linha: dict[str, Any]) -> None:
            self.linhas.append(dict(linha))

    reg_stub = _RegistroStub()
    fila = FilaMultiplexada(m_http, reg_stub)
    evs_http = list(
        fila.gerar({
            "id": "req_5fixes",
            "mensagens": [{"papel": "user", "conteudo": "clima"}],
            "max_tokens": 256,
        })
    )
    assert evs_http[0]["tipo"] == "inicio" and evs_http[0]["tokens_reaproveitados"] == 4096
    assert any(s["fase"] == "lendo" and s["info"].get("consumed") == 6144 and s["info"].get("base") == 4096 for s in snapshots_estado)
    assert any(s["fase"] == "gerando" and int(s["info"].get("output_tokens") or 0) >= 32 for s in snapshots_estado)
    ev_fim_http = evs_http[-1]
    assert ev_fim_http["tipo"] == "fim"
    assert ev_fim_http["uso"]["tokens_reaproveitados"] == 4096
    assert ev_fim_http["motor_real"]["tokens_reaproveitados"] == 4096  # A5 para core/queue.py
    assert ev_fim_http["metricas"]["mtp_aceitacao"] == pytest.approx(0.6167)  # A7 escala 0..1
    assert ev_fim_http["metricas"]["tempo_por_token_ms"] == pytest.approx(6.25)
    assert len(reg_stub.linhas) == 1
    assert reg_stub.linhas[0]["status"] == 200
    assert reg_stub.linhas[0]["reaproveitado"] == 4096  # A5/A11 via FilaMultiplexada
    assert reg_stub.linhas[0]["mtp_aceitacao"] == pytest.approx(0.6167)
    assert reg_stub.linhas[0]["tempo_por_token_ms"] == pytest.approx(6.25)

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
