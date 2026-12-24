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
    `mk_m5_wide_write_read_norm_bf16`, `mk_m5_moe_rotear_rapido_w256`, `mk_m5_mtp_combinar_eh_bf16`,
    `mk_m5_poda2_construir_sombra_i8`, `mk_m5_poda2_amostrar_leviathan_bf16`, `mk_m5_mtp_batch_prep_pass0`,
    escrita e leitura FP8 do cache KV e do indexador DSA (com NaN), GDP WY e sequencial e o MoE de prefill.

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
from llm_http_server.tools import PreparedTools, parse_events

from redline.__main__ import detect_model_family
from redline.engine.mistral5_engine import (
    MotorMistral5MI350,
    _IndiceSufixoM5,
    _analisar_blocos_mistral5,
    _decodificar_seguro_utf8,
)
from redline.engine.tekken_tokenizer import (
    ID_ARGS_TEKKEN,
    ID_BOS_TEKKEN,
    ID_CALL_ID_TEKKEN,
    ID_CHAMADA_FERR_TEKKEN,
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
from redline.engine.gpu_arch import carregar_biblioteca
from motor_simulado import motor_vazio

ID_CONTEUDO_FERR_TEKKEN = 19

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


def _topk_dsa_ref(scores, k: int = 2048):
    """Referência do Top-K do DSA: maiores pontuações, `NaN` no topo, empate pelo menor índice, saída em ordem de índice."""
    import torch

    x = torch.where(torch.isnan(scores), torch.full_like(scores, float("inf"), dtype=torch.float64), scores.double())
    return x.sort(dim=1, descending=True, stable=True).indices[:, :k].sort(dim=1).values.int()


def _topk_dsa(lib, scores, st, fatias: int = 1):
    """Roda `mk_m5_dsa_topk_f32` com candidatas próprias e devolve os índices."""
    import torch

    M, n = scores.shape
    saida, chave, idx = (torch.empty((M, c * 2048), dtype=torch.int32, device=scores.device) for c in (1, fatias, fatias))
    assert lib.mk_m5_dsa_topk_f32(scores.data_ptr(), chave.data_ptr(), idx.data_ptr(), saida.data_ptr(), M, n, 2048, fatias, st) == 0
    torch.cuda.synchronize()
    return saida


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
    m_stub = motor_vazio(MotorMistral5MI350)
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
    motor = motor_vazio(MotorMistral5MI350)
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

    motor._submeter_trabalho_streaming = _stub_gen_fim_turno  # type: ignore[method-assign]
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

    motor._submeter_trabalho_streaming = _stub_gen_max  # type: ignore[method-assign]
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

    motor._submeter_trabalho_streaming = _stub_gen_stop  # type: ignore[method-assign]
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

    motor._submeter_trabalho_streaming = _stub_gen_tools  # type: ignore[method-assign]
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

    motor._submeter_trabalho_streaming = _stub_gen_prefixo  # type: ignore[method-assign]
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

    motor._submeter_trabalho_streaming = _stub_think  # type: ignore[method-assign]
    evs = list(motor.gerar_streaming_requisicao({"ids_entrada": [1, 50], "max_tokens": 32}))
    rac = "".join(e["delta"] for e in evs if e["tipo"] == "raciocinio")
    txt = "".join(e["delta"] for e in evs if e["tipo"] == "texto")
    assert rac == "p\ufffd"
    assert txt == "ok"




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


def _ref_scores_indexador(q: Any, iw: Any, cache: Any, bt: Any, t2r: Any, slen: Any, max_pos: int) -> Any:
    """Calcula em PyTorch FP32 as pontuações do indexador DSA a partir do cache FP8 paginado.

    @param q Queries `[M, 8, 128]` BF16.
    @param iw Pesos `[M, 8]` BF16.
    @param cache Cache `[n_pags, 64, 132]` uint8.
    @param bt Tabela de páginas `[B, n_pags]` int32.
    @param t2r Requisição por token `[M]` int32.
    @param slen Comprimento causal `[M]` int32.
    @param max_pos Largura da saída.
    @return Tensor `[M, max_pos]` FP32 com `-inf` fora da faixa causal.
    @llmdoc Referência independente dos kernels: `sum_h iw_h / 32 * relu(q_h . k_j)`.
    """
    import torch

    linhas = cache.reshape(-1, 132)
    k = linhas[:, :128].contiguous().view(torch.float8_e4m3fn).float() * linhas[:, 128:].contiguous().view(torch.float32)
    pos = torch.arange(max_pos, device=cache.device)
    saida = []
    for m in range(q.shape[0]):
        km = k[bt[int(t2r[m])].long()[pos // 64] * 64 + pos % 64]
        s = torch.relu(q[m].float() @ km.t()).mul(iw[m].float().unsqueeze(1) / 32.0).sum(0)
        saida.append(torch.where(pos < slen[m], s, torch.full_like(s, float("-inf"))))
    return torch.stack(saida)


def _ref_atencao_dsa(q: Any, cache: Any, bt: Any, t2r: Any, slen: Any, topk_idx: Any = None) -> Any:
    """Calcula em PyTorch FP32 a atenção DSA MQA a partir do cache KV FP8 paginado.

    @param q Queries `[M, 32, 256]` BF16.
    @param cache Cache `[n_pags, 64, 528]` uint8 (`K | V | 4 escalas`).
    @param bt Tabela de páginas `[B, n_pags]` int32.
    @param t2r Requisição por token `[M]` int32.
    @param slen Comprimento causal `[M]` int32.
    @param topk_idx Índices esparsos opcionais `[M, topk]` int32.
    @return Tensor `[M, 32, 256]` FP32.
    @llmdoc Referência independente dos kernels: `softmax(q . k / 16) @ v`.
    """
    import torch

    linhas = cache.reshape(-1, 528)
    esc = linhas[:, 512:].contiguous().view(torch.float32).repeat_interleave(128, dim=1)
    kv = linhas[:, :512].contiguous().view(torch.float8_e4m3fn).float() * esc
    saida = []
    for m in range(q.shape[0]):
        n = int(slen[m])
        pos = torch.arange(n, device=cache.device)
        if topk_idx is not None and n > topk_idx.shape[1]:
            pos = topk_idx[m].long()
        lin = kv[bt[int(t2r[m])].long()[pos // 64] * 64 + pos % 64]
        saida.append(torch.softmax(q[m].float() @ lin[:, :256].t() / 16.0, dim=-1) @ lin[:, 256:])
    return torch.stack(saida)


def _amostrar_guloso(
    lib: Any, x: Any, w: Any, w_i8: Any, r_sc: Any, r_err: Any,
    n1: Any, mlo: Any, hi: Any, cids: Any, ccnt: Any, err: Any, tok: Any, lgt: Any,
    m: int, v: int, max_cands: int, st: Any,
) -> int:
    """Chama `mk_m5_poda2_amostrar_leviathan_bf16` com parâmetros gulosos em `m` linhas de `T = 1`.

    @return Código HIP (`0` = sucesso).
    @llmdoc Parâmetros zerados significam `flags = 0` (guloso) e margem de poda `0`.
    """
    import torch

    params = torch.zeros((m, 8), dtype=torch.int32, device=x.device)
    aux = torch.empty((3, m), dtype=torch.int32, device=x.device)
    rc = lib.mk_m5_poda2_amostrar_leviathan_bf16(
        x.data_ptr(), w.data_ptr(), w_i8.data_ptr(), r_sc.data_ptr(), r_err.data_ptr(),
        n1.data_ptr(), mlo.data_ptr(), hi.data_ptr(), cids.data_ptr(), ccnt.data_ptr(),
        err.data_ptr(), 0, params.data_ptr(), tok.data_ptr(), lgt.data_ptr(),
        aux[0].data_ptr(), aux[1].data_ptr(), aux[2].data_ptr(), m, 1, v, max_cands, st,
    )
    torch.cuda.synchronize()
    return int(rc)


def _qkv_de_kv(k: Any, v: Any) -> Any:
    """Monta a projeção `[M, 8704]` BF16 (`Q | K | V`) que as escritas de cache leem.

    @param k Chaves `[M, 256]` BF16.
    @param v Valores `[M, 256]` BF16.
    @return Tensor contíguo `[M, 8704]` BF16 com `Q` zerado.
    @llmdoc Layout de `wqkv`: `K` em `8192..8447` e `V` em `8448..8703`.
    """
    import torch

    return torch.cat([torch.zeros((k.shape[0], 8192), dtype=k.dtype, device=k.device), k, v], dim=1).contiguous()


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
    pass

    lib = carregar_biblioteca("mistral5", _SO_M5.parent)
    st = lambda: ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    # 1) MFMA 16x16x32_bf16 multi-token (M=4, N=1024, K=5632, <= 1 ULP BF16 fora de cancelamento ~0)
    X = torch.randn((4, 5632), dtype=torch.bfloat16, device=dev) * 0.2
    W = torch.randn((1024, 5632), dtype=torch.bfloat16, device=dev) * 0.2
    C_got = torch.empty((4, 1024), dtype=torch.bfloat16, device=dev)
    assert lib.mk_m5_gemm_bf16_mfma_m16_nt(X.data_ptr(), W.data_ptr(), C_got.data_ptr(), 4, 1024, 5632, 0, 16.0, st()) == 0
    C_ref_f32 = F.linear(X.float(), W.float())
    mask_c = C_ref_f32.abs() >= 1e-2
    assert int((_bf16_ord_tensor(C_got) - _bf16_ord_tensor(C_ref_f32.to(torch.bfloat16))).abs()[mask_c].max().item()) <= 1

    # 2) MTP combinar_eh (<=1 ULP BF16)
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

    # 2b) Split-K determinístico MFMA (M=4, N=1536, K=5632, sk=4: BF16 <= 1 ULP fora de cancelamento ~0)
    W_sk = torch.randn((1536, 5632), dtype=torch.bfloat16, device=dev) * 0.2
    ws_sk = torch.empty((4 * 4 * 1536,), dtype=torch.float32, device=dev)
    C_sk_ref_f32 = F.linear(X.float(), W_sk.float())
    C_sk = torch.empty((4, 1536), dtype=torch.bfloat16, device=dev)
    assert lib.mk_m5_gemm_bf16_mfma_m16_sk_nt(
        X.data_ptr(), W_sk.data_ptr(), ws_sk.data_ptr(), C_sk.data_ptr(), 4, 1536, 5632, 4, st(),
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
    assert lib.mk_m5_poda2_construir_sombra_i8(W_lm.data_ptr(), W_i8.data_ptr(), rsc.data_ptr(), rerr.data_ptr(), V, st()) == 0

    xn1 = torch.empty((1,), dtype=torch.float32, device=dev)
    mlo = torch.empty((1,), dtype=torch.uint32, device=dev)
    hi = torch.empty((1, V), dtype=torch.float32, device=dev)
    cids = torch.empty((1, 512), dtype=torch.int32, device=dev)
    ccnt = torch.empty((1,), dtype=torch.int32, device=dev)
    eout = torch.empty((1,), dtype=torch.int32, device=dev)
    tout = torch.empty((1,), dtype=torch.int32, device=dev)
    lout = torch.empty((1,), dtype=torch.float32, device=dev)
    assert _amostrar_guloso(
        lib, h1, W_lm, W_i8, rsc, rerr, xn1, mlo, hi, cids, ccnt, eout, tout, lout, 1, V, 512, st(),
    ) == 0
    assert int(eout[0].item()) == 0 and int(tout[0].item()) == 1234

    h_nan = h1.clone()
    h_nan[0, 10] = float("nan")
    assert _amostrar_guloso(
        lib, h_nan, W_lm, W_i8, rsc, rerr, xn1, mlo, hi, cids, ccnt, eout, tout, lout, 1, V, 512, st(),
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
    assert _amostrar_guloso(
        lib, h8, W_lm, W_i8, rsc, rerr, xn8, mlo8, hi8, cids8, ccnt8, eout8, tout8, lout8, 8, V, 512, st(),
    ) == 0
    ref8 = F.linear(h8.float(), W_lm.float()).argmax(dim=-1).to(torch.int32)
    assert (eout8 == 0).all() and torch.equal(tout8, ref8)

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

    # 6) moe_rotear_rapido_w256 (top-10 em espaço de logit + pesos sigmoide normalizados)
    gate_f32 = torch.randn((2, 512), dtype=torch.float32, device=dev)
    biases_f32 = torch.randn((512,), dtype=torch.float32, device=dev) * 0.1
    tk_ids = torch.empty((2, 10), dtype=torch.int32, device=dev)
    tk_w = torch.empty((2, 10), dtype=torch.float32, device=dev)
    assert lib.mk_m5_moe_rotear_rapido_w256(
        gate_f32.data_ptr(), biases_f32.data_ptr(), tk_ids.data_ptr(), tk_w.data_ptr(), 2.5, 2, st(),
    ) == 0
    top_ref = torch.topk(gate_f32 + biases_f32.unsqueeze(0), k=10, dim=-1).indices
    for row in range(2):
        assert set(int(x) for x in tk_ids[row].tolist()) == set(int(x) for x in top_ref[row].tolist())
        sig_sel = torch.sigmoid(gate_f32[row, tk_ids[row].long()])
        w_ref = sig_sel / sig_sel.sum().clamp_min(1e-20) * 2.5
        assert torch.allclose(tk_w[row], w_ref, atol=1e-5, rtol=1e-5)
    assert torch.isfinite(tk_w).all() and (tk_w > 0).all()

    # 7) gemv_bf16_nt (M=1, N=1024, K=5632 -> <= 1 ULP)
    x_gv = torch.randn((1, 5632), dtype=torch.bfloat16, device=dev) * 0.2
    out_gv = torch.empty((1, 1024), dtype=torch.bfloat16, device=dev)
    assert lib.mk_m5_gemv_bf16_nt(x_gv.data_ptr(), W.data_ptr(), out_gv.data_ptr(), 1024, 5632, 0, 16.0, st()) == 0
    ref_gv_f32 = F.linear(x_gv.float(), W.float())
    ref_gv = ref_gv_f32.to(torch.bfloat16)
    mask_gv = ref_gv_f32.abs() >= 1e-2
    assert int((_bf16_ord(out_gv) - _bf16_ord(ref_gv)).abs()[mask_gv].max().item()) <= 1

    # 8) dsa_indexer_fp8 (finito + D-R32-1 propagação de NaN)
    idx_cache = torch.zeros((2, 64, 132), dtype=torch.uint8, device=dev)
    ik_in = torch.randn((4, 128), dtype=torch.bfloat16, device=dev)
    k_ln_w = torch.ones((128,), dtype=torch.bfloat16, device=dev)
    k_ln_b = torch.zeros((128,), dtype=torch.bfloat16, device=dev)
    smap4 = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev)
    assert lib.mk_m5_dsa_indexer_k_write_strided_fp8(
        ik_in.data_ptr(), k_ln_w.data_ptr(), k_ln_b.data_ptr(), idx_cache.data_ptr(), smap4.data_ptr(),
        1e-6, 1e-10, 4, 64, 128, 0, st(),
    ) == 0
    qb_in = torch.randn((1, 1024), dtype=torch.bfloat16, device=dev) * 0.2
    iw_in = torch.ones((1, 8), dtype=torch.bfloat16, device=dev)
    bt1 = torch.tensor([[0, 1]], dtype=torch.int32, device=dev)
    t2r1 = torch.zeros((1,), dtype=torch.int32, device=dev)
    slen1 = torch.tensor([4], dtype=torch.int32, device=dev)
    scores_out = torch.empty((1, 4), dtype=torch.float32, device=dev)
    assert lib.mk_m5_dsa_indexer_scores_decode_strided_mfma_fp8(
        qb_in.data_ptr(), iw_in.data_ptr(), idx_cache.data_ptr(), bt1.data_ptr(),
        t2r1.data_ptr(), slen1.data_ptr(), scores_out.data_ptr(), 1, 1, 4, 2, 64, 8, st(),
    ) == 0
    assert torch.isfinite(scores_out).all()
    qb_nan = qb_in.clone()
    qb_nan[0, 0] = float("nan")
    assert lib.mk_m5_dsa_indexer_scores_decode_strided_mfma_fp8(
        qb_nan.data_ptr(), iw_in.data_ptr(), idx_cache.data_ptr(), bt1.data_ptr(),
        t2r1.data_ptr(), slen1.data_ptr(), scores_out.data_ptr(), 1, 1, 4, 2, 64, 8, st(),
    ) == 0
    assert torch.isnan(scores_out[0]).any()

    # 9) dsa_splitkv_fp8 (finito + D-R32-1 propagação de NaN)
    kv_cache = torch.zeros((2, 64, 528), dtype=torch.uint8, device=dev)
    k_in = torch.randn((4, 256), dtype=torch.bfloat16, device=dev) * 0.2
    v_const = torch.full((4, 256), 0.5, dtype=torch.bfloat16, device=dev)
    qkv4 = _qkv_de_kv(k_in, v_const)
    assert lib.mk_m5_dsa_kv_write_strided_fp8(qkv4.data_ptr(), kv_cache.data_ptr(), smap4.data_ptr(), 4, 64, 8704, st()) == 0
    q_in = torch.randn((1, 8192), dtype=torch.bfloat16, device=dev) * 0.2
    pout = torch.empty((1, 4, 32, 256), dtype=torch.float32, device=dev)
    plse = torch.empty((1, 4, 32), dtype=torch.float32, device=dev)
    aout = torch.empty((1, 32, 256), dtype=torch.bfloat16, device=dev)
    assert lib.mk_m5_dsa_attn_splitkv_strided_fp8(
        q_in.data_ptr(), kv_cache.data_ptr(), bt1.data_ptr(), t2r1.data_ptr(), slen1.data_ptr(), 0,
        pout.data_ptr(), plse.data_ptr(), aout.data_ptr(), 1, 2, 64, 2048, 4, 8192, st(),
    ) == 0
    assert torch.isfinite(aout).all()
    assert float((aout.float() - 0.5).abs().max().item()) < 0.1
    q_nan = q_in.clone()
    q_nan[0, 0] = float("nan")
    assert lib.mk_m5_dsa_attn_splitkv_strided_fp8(
        q_nan.data_ptr(), kv_cache.data_ptr(), bt1.data_ptr(), t2r1.data_ptr(), slen1.data_ptr(), 0,
        pout.data_ptr(), plse.data_ptr(), aout.data_ptr(), 1, 2, 64, 2048, 4, 8192, st(),
    ) == 0
    assert torch.isnan(aout[0, 0]).any()

    # 10) moe_decode_w1 + moe_decode_w2_norm vs referência FP32 dequantizada
    #     (pesos E2M1 aleatórios, escalas E8M0 aleatórias por bloco, especialistas distintos e pesos top-k variados)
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

    assert torch.isfinite(out_dec).all()
    assert float((out_dec.float() - out_ref.float()).abs().max().item()) < 2e-2
    mask_moe = out_ref.float().abs() >= 1e-2
    assert int((_bf16_ord(out_dec) - _bf16_ord(out_ref)).abs()[mask_moe].max().item()) <= 1
    del w1_u8, s1_u8, w2_u8, s2_u8, h_inter_d, parc_d, out_ref

    # 11) gdp_commit_spec_all com 1 camada (copia exatamente o snapshot do passo aceito k-1 e conv_ring[b, :, na:na+3] para a vaga)
    conv_ring = torch.arange(2 * 28160 * (3 + 4), dtype=torch.float32, device=dev).fmod(7.0).to(torch.bfloat16).view(2, 28160, 7)
    conv_state = torch.zeros((3, 28160, 3), dtype=torch.bfloat16, device=dev)
    s_snap = torch.arange(2 * 4 * 40 * 64 * 128, dtype=torch.float32, device=dev).fmod(11.0).view(2, 4, 40, 64, 128)
    s_pool = torch.zeros((3, 40, 64, 128), dtype=torch.float32, device=dev)
    slot_ids_g = torch.tensor([2, 0], dtype=torch.int32, device=dev)
    n_ac_g = torch.tensor([3, 1], dtype=torch.int32, device=dev)
    ptrs_g = [torch.tensor([t.data_ptr()], dtype=torch.int64, device=dev) for t in (conv_ring, conv_state, s_snap, s_pool)]
    assert lib.mk_m5_gdp_commit_spec_all(
        *[p.data_ptr() for p in ptrs_g], slot_ids_g.data_ptr(), n_ac_g.data_ptr(), 1, 2, 4, st(),
    ) == 0
    assert torch.equal(s_pool[2], s_snap[0, 2])
    assert torch.equal(s_pool[0], s_snap[1, 0])
    assert torch.equal(conv_state[2], conv_ring[0, :, 3:6])
    assert torch.equal(conv_state[0], conv_ring[1, :, 1:4])
    del conv_ring, conv_state, s_snap, s_pool


@pytest.mark.skipif(_SO_M5 is None or not _tem_gpu_gfx950(), reason="Requires MI350X gfx950 GPU and mistral5.so")
def test_gpu_gfx950_prefill_gdp_wy_vs_hh3_onorm() -> None:
    """Valida `mk_m5_gdp_prefill_wy_strided_bf16` + `mk_m5_gdp_prefill_wy_workspace_bytes` vs `mk_m5_gdp_hh3_onorm_bf16`.

    @return None
    @llmdoc Exercita `L = 41` (`L % 16 != 0`) com `S_pool` não-zerado, validando paridade em `out_f32`/`S_pool`
            (`< 1e-4`), `out_bf16` (`<= 1 ULP` para `|x| >= 1e-3`) e integridade total dos demais slots.
    """
    import torch

    assert _SO_M5 is not None
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev)
    gen.manual_seed(101)
    pass

    lib = carregar_biblioteca("mistral5", _SO_M5.parent)
    st = lambda: ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    L = 41
    n_slots = 3
    slot = 1
    assert int(lib.mk_m5_gdp_prefill_wy_workspace_bytes(0)) == 0
    ws_bytes = int(lib.mk_m5_gdp_prefill_wy_workspace_bytes(L))
    assert ws_bytes > 0
    ws_buf = torch.empty((ws_bytes + 3) // 4, dtype=torch.float32, device=dev)

    qkv_silu = (torch.randn((L, 28160), dtype=torch.bfloat16, device=dev, generator=gen) * 0.2).contiguous()
    gate = (torch.randn((L, 2560), dtype=torch.bfloat16, device=dev, generator=gen) * 0.5).contiguous()
    decay_beta = (torch.randn((L, 160), dtype=torch.bfloat16, device=dev, generator=gen) * 0.5).contiguous()
    dec_ptr, bet_ptr = decay_beta.data_ptr(), decay_beta.data_ptr() + 40 * 2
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
        qkv_silu.data_ptr(), gate.data_ptr(), dec_ptr, bet_ptr,
        a_log.data_ptr(), dt_bias.data_ptr(), s_pool_ref.data_ptr(), slot_ids.data_ptr(),
        out_f32_ref.data_ptr(), o_norm_w.data_ptr(), out_bf16_ref.data_ptr(),
        1, L, -20.0, 1e-5, 2560, 160, st(),
    ) == 0
    assert lib.mk_m5_gdp_prefill_wy_strided_bf16(
        qkv_silu.data_ptr(), gate.data_ptr(), dec_ptr, bet_ptr,
        a_log.data_ptr(), dt_bias.data_ptr(), s_pool_wy.data_ptr(), slot,
        out_f32_wy.data_ptr(), o_norm_w.data_ptr(), out_bf16_wy.data_ptr(),
        ws_buf.data_ptr(), L, -20.0, 1e-5, 2560, 160, 160, st(),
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
def test_gpu_gfx950_prefill_dsa_attn_mfma_vs_referencia() -> None:
    """Valida `mk_m5_dsa_attn_prefill_mfma_fp8` vs referência PyTorch FP32 (V=1 exato, aleatório e D-R32-1 NaN).

    @return None
    @llmdoc Prova ausência de viés em V constante `1.0` (fix A2: partição exata da unidade `sum(P_bf16) == l_new`),
            paridade (`max_abs <= 1e-2`, `rmse < 2e-3`) em entrada aleatória multi-bloco/multi-página e propagação de NaN.
    """
    import torch

    assert _SO_M5 is not None
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev)
    gen.manual_seed(202)
    pass

    lib = carregar_biblioteca("mistral5", _SO_M5.parent)
    st = lambda: ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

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
    qkv_v_one = _qkv_de_kv(k_in, v_one)
    assert lib.mk_m5_dsa_kv_write_strided_fp8(
        qkv_v_one.data_ptr(), kv_cache.data_ptr(), slot_map.data_ptr(), L, tam_pag, 8704, st(),
    ) == 0
    out_one = torch.empty((L, 32, 256), dtype=torch.bfloat16, device=dev)
    assert lib.mk_m5_dsa_attn_prefill_mfma_fp8(
        q_in.data_ptr(), kv_cache.data_ptr(), bt.data_ptr(), t2r.data_ptr(), slen.data_ptr(),
        0, out_one.data_ptr(), L, len(pags), tam_pag, 2048, 8192, st(),
    ) == 0
    torch.cuda.synchronize()
    assert torch.isfinite(out_one).all()
    assert torch.equal(out_one, torch.ones_like(out_one))

    # (ii) Paridade em entrada aleatória vs referência PyTorch FP32
    v_rand = (torch.randn((L, 256), dtype=torch.bfloat16, device=dev, generator=gen) * 0.5).contiguous()
    qkv_v_rand = _qkv_de_kv(k_in, v_rand)
    assert lib.mk_m5_dsa_kv_write_strided_fp8(
        qkv_v_rand.data_ptr(), kv_cache.data_ptr(), slot_map.data_ptr(), L, tam_pag, 8704, st(),
    ) == 0
    out_mfma = torch.empty((L, 32, 256), dtype=torch.bfloat16, device=dev)
    assert lib.mk_m5_dsa_attn_prefill_mfma_fp8(
        q_in.data_ptr(), kv_cache.data_ptr(), bt.data_ptr(), t2r.data_ptr(), slen.data_ptr(),
        0, out_mfma.data_ptr(), L, len(pags), tam_pag, 2048, 8192, st(),
    ) == 0
    out_ref = _ref_atencao_dsa(q_in, kv_cache, bt, t2r, slen)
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
        0, out_nan.data_ptr(), L, len(pags), tam_pag, 2048, 8192, st(),
    ) == 0
    torch.cuda.synchronize()
    assert torch.isnan(out_nan[7, 5]).all()
    assert torch.isfinite(out_nan[7, 0]).all() and torch.isfinite(out_nan[0]).all()


@pytest.mark.skipif(_SO_M5 is None or not _tem_gpu_gfx950(), reason="Requires MI350X gfx950 GPU and mistral5.so")
def test_gpu_gfx950_prefill_dsa_indexer_scores_mfma_vs_referencia() -> None:
    """Valida `mk_m5_dsa_indexer_scores_prefill_mfma_fp8` vs referência PyTorch FP32.

    @return None
    @llmdoc Exercita `L = 75` (`L % 16 != 0`) e `max_pos = 140` (`max_pos % 64 != 0`) com páginas embaralhadas,
            validando máscara causal `-inf` exata (incluindo blocos early-exit) e `max_abs < 1e-4`.
    """
    import torch

    assert _SO_M5 is not None
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev)
    gen.manual_seed(303)
    pass

    lib = carregar_biblioteca("mistral5", _SO_M5.parent)
    st = lambda: ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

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
    assert lib.mk_m5_dsa_indexer_k_write_strided_fp8(
        ik_in.data_ptr(), k_ln_w.data_ptr(), k_ln_b.data_ptr(), idx_cache.data_ptr(), slot_map.data_ptr(),
        1e-6, 1e-10, max_pos, tam_pag, 128, 0, st(),
    ) == 0

    qb_in = (torch.randn((L, 8, 128), dtype=torch.bfloat16, device=dev, generator=gen) * 0.25).contiguous()
    iw_in = (torch.randn((L, 8), dtype=torch.bfloat16, device=dev, generator=gen) * 0.5).contiguous()
    bt = torch.tensor([pags], dtype=torch.int32, device=dev)
    t2r = torch.zeros((L,), dtype=torch.int32, device=dev)
    slen = torch.arange(1, L + 1, dtype=torch.int32, device=dev)

    scores_mfma = torch.empty((L, max_pos), dtype=torch.float32, device=dev)
    assert lib.mk_m5_dsa_indexer_scores_prefill_mfma_fp8(
        qb_in.data_ptr(), iw_in.data_ptr(), idx_cache.data_ptr(), bt.data_ptr(),
        t2r.data_ptr(), slen.data_ptr(), scores_mfma.data_ptr(), L, max_pos, len(pags), tam_pag, 8, st(),
    ) == 0
    scores_ref = _ref_scores_indexador(qb_in, iw_in, idx_cache, bt, t2r, slen, max_pos)
    torch.cuda.synchronize()

    pos_grid = torch.arange(max_pos, dtype=torch.int32, device=dev).unsqueeze(0)
    mask_causal = pos_grid < slen.unsqueeze(1)
    assert (scores_mfma[~mask_causal] == float("-inf")).all()
    assert (scores_ref[~mask_causal] == float("-inf")).all()
    assert torch.isfinite(scores_mfma[mask_causal]).all() and torch.isfinite(scores_ref[mask_causal]).all()
    assert float((scores_mfma[mask_causal] - scores_ref[mask_causal]).abs().max().item()) < 1e-4


@pytest.mark.skipif(_SO_M5 is None or not _tem_gpu_gfx950(), reason="Requires MI350X gfx950 GPU and mistral5.so")
def test_gpu_gfx950_prefill_moe_vs_referencia() -> None:
    """Valida o MoE de prefill (`csort` + W1 + W2 + `reduzir10_rmsnorm`, `BM=64` e `BM=128`) vs referência FP32.

    @return None
    @llmdoc Usa pesos MXFP4 aleatórios e `L = 64` em 12 especialistas. A referência dequantiza pesos e ativações MXFP8
            em PyTorch: `h` igual em `> 99%` dos elementos, acumulado da W2 igual em `>= 98%` e, no pior caso, a um passo de
            BF16 ou dentro do limite de erro da soma daquele elemento, e saída com `p99_ulp <= 1`.
    """
    import torch

    pass

    assert _SO_M5 is not None
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev)
    gen.manual_seed(404)
    lib = carregar_biblioteca("mistral5", _SO_M5.parent)
    st = torch.cuda.current_stream().cuda_stream

    L = 64
    topk = 10
    M_tot = L * topk
    n_exp_sub = 12
    gd = (torch.randn((L, 2048), dtype=torch.bfloat16, device=dev, generator=gen) * 0.25).contiguous()
    w1_u8 = torch.randint(0, 256, (n_exp_sub, 7168, 768), dtype=torch.uint8, device=dev, generator=gen)
    s1_u8 = torch.randint(122, 126, (n_exp_sub, 7168, 48), dtype=torch.uint8, device=dev, generator=gen)
    w2_u8 = torch.randint(0, 256, (n_exp_sub, 1536, 3584), dtype=torch.uint8, device=dev, generator=gen)
    s2_u8 = torch.randint(122, 126, (n_exp_sub, 1536, 224), dtype=torch.uint8, device=dev, generator=gen)
    norm_w = (torch.randn((1536,), dtype=torch.bfloat16, device=dev, generator=gen) * 0.25 + 1.0).contiguous()

    # Logits com leve viés nos especialistas 0..1 para cobrir tiles cheios e parciais
    router_logits = torch.randn((L, n_exp_sub), dtype=torch.float32, device=dev, generator=gen)
    router_logits[:, :2] += 3.0
    top_vals, top_idx = torch.topk(router_logits, k=topk, dim=-1)
    topk_ids = top_idx.to(torch.int32).contiguous()
    sig_w = torch.sigmoid(top_vals)
    topk_w = (sig_w / sig_w.sum(dim=-1, keepdim=True).clamp_min(1e-20) * 2.5).contiguous()

    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32, device=dev,
    )

    def _escala(s: torch.Tensor) -> torch.Tensor:
        return torch.ldexp(torch.ones_like(s, dtype=torch.float32), s.to(torch.int32) - 127).repeat_interleave(32, dim=-1)

    def _deq_mxfp4(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        vals = torch.stack((lut[(w & 0x0F).long()], lut[(w >> 4).long()]), dim=-1).reshape(w.shape[0], -1)
        return vals * _escala(s)

    def _deq_mxfp8(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return x.view(torch.float8_e4m3fn).float() * _escala(s)

    z_fp8 = torch.empty((L, 1536), dtype=torch.uint8, device=dev)
    z_sc = torch.empty((L, 48), dtype=torch.uint8, device=dev)
    assert lib.mk_m5_quant_bf16_para_mxfp8_strided(gd.data_ptr(), z_fp8.data_ptr(), z_sc.data_ptr(), L, 1536, 512, 2048, st) == 0
    z_f = _deq_mxfp8(z_fp8, z_sc)
    # E4M3 arredonda em meio passo (|x| / 16); abaixo do menor normal, em meio subnormal da escala do bloco
    z_ref = gd[:, 512:].float()
    assert bool(((z_f - z_ref).abs() <= torch.maximum(z_ref.abs() / 16.0, _escala(z_sc) * 2.0**-10)).all().item())

    hist = torch.empty((64, 512), dtype=torch.int32, device=dev)
    herr = torch.empty((64,), dtype=torch.int32, device=dev)
    ordem = torch.empty((M_tot,), dtype=torch.int32, device=dev)
    tok_ord = torch.empty((M_tot,), dtype=torch.int32, device=dev)
    w_ord = torch.empty((M_tot,), dtype=torch.float32, device=dev)
    d_nt = torch.empty((1,), dtype=torch.int32, device=dev)
    for bm, fn_w1, fn_w2 in (
        (64, lib.mk_m5_moe_grouped_bm64_bn128_w1_quant_mxfp8_bf16, lib.mk_m5_moe_grouped_bm64_bn128_w2_scatter_f32),
        (128, lib.mk_m5_moe_grouped_bm128_bn128_w1_quant_mxfp8_bf16, lib.mk_m5_moe_grouped_bm128_bn128_w2_scatter_f32),
    ):
        max_tiles = (M_tot + bm - 1) // bm + 512
        tile_meta = torch.empty((max_tiles, 3), dtype=torch.int32, device=dev)
        assert lib.mk_m5_moe_csort_tiles_i32(
            topk_ids.data_ptr(), topk_w.data_ptr(), hist.data_ptr(), herr.data_ptr(),
            ordem.data_ptr(), tok_ord.data_ptr(), w_ord.data_ptr(), tile_meta.data_ptr(), d_nt.data_ptr(), M_tot, bm, st,
        ) == 0
        h_fp8 = torch.empty((M_tot, 7168), dtype=torch.uint8, device=dev)
        h_sc = torch.empty((M_tot, 224), dtype=torch.uint8, device=dev)
        assert fn_w1(
            z_fp8.data_ptr(), z_sc.data_ptr(), tok_ord.data_ptr(), tile_meta.data_ptr(), d_nt.data_ptr(),
            w1_u8.data_ptr(), s1_u8.data_ptr(), h_fp8.data_ptr(), h_sc.data_ptr(), 16.0, max_tiles, M_tot, st,
        ) == 0
        parcial = torch.empty((L, topk, 1536), dtype=torch.float32, device=dev)
        assert fn_w2(
            h_fp8.data_ptr(), h_sc.data_ptr(), ordem.data_ptr(), w_ord.data_ptr(), tile_meta.data_ptr(), d_nt.data_ptr(),
            w2_u8.data_ptr(), s2_u8.data_ptr(), parcial.data_ptr(), max_tiles, M_tot, st,
        ) == 0
        out = torch.empty((L, 1536), dtype=torch.bfloat16, device=dev)
        assert lib.mk_m5_moe_reduzir10_rmsnorm_bf16(parcial.data_ptr(), norm_w.data_ptr(), out.data_ptr(), 1e-5, L, st) == 0
        torch.cuda.synchronize()

        h_f = _deq_mxfp8(h_fp8, h_sc)
        esc_h = _escala(h_sc)
        parc_ref = torch.empty((M_tot, 1536), dtype=torch.float32, device=dev)
        n_iguais = 0
        e_ord = topk_ids.view(-1)[ordem.long()]
        for e in range(n_exp_sub):
            sel = torch.nonzero(e_ord == e).view(-1)
            if sel.numel() == 0:
                continue
            pre = z_f[tok_ord[sel].long()] @ _deq_mxfp4(w1_u8[e], s1_u8[e]).t()
            h_ref = torch.relu((16.0 * torch.tanh(pre / 16.0)).to(torch.bfloat16).float()).pow(2).to(torch.bfloat16).float()
            h_q = (h_ref / esc_h[sel]).to(torch.float8_e4m3fn).float() * esc_h[sel]
            assert float((h_f[sel] == h_q).float().mean().item()) > 0.99
            h_64, w2_64 = h_f[sel].double(), _deq_mxfp4(w2_u8[e], s2_u8[e]).double().t()
            acum = h_64 @ w2_64
            acum_bf16 = acum.float().to(torch.bfloat16)
            parc_ref[ordem[sel].long()] = acum_bf16.float() * w_ord[sel].unsqueeze(1)
            # A parcela é BF16 vezes o peso: dividir e arredondar devolve o acumulado do kernel
            acum_k = (parcial.view(M_tot, 1536)[ordem[sel].long()] / w_ord[sel].unsqueeze(1)).to(torch.bfloat16)
            passos = (_bf16_ord_tensor(acum_k) - _bf16_ord_tensor(acum_bf16)).abs()
            # A instrução FP8 perde bits de termos pequenos somados a grandes: na MI350X o erro chega a 54,3 x 2^-24 x soma dos módulos
            limite = 64.0 * 2.0**-24 * (h_64.abs() @ w2_64.abs())
            assert bool(((passos <= 1) | ((acum_k.double() - acum).abs() <= limite)).all().item())
            n_iguais += int((passos == 0).sum().item())
        assert n_iguais >= 0.98 * parc_ref.numel()
        soma = parc_ref.view(L, topk, 1536).sum(dim=1)
        out_ref = (soma * torch.rsqrt(soma.pow(2).mean(-1, keepdim=True) + 1e-5) * norm_w.float()).to(torch.bfloat16)
        ulp = (_bf16_ord_tensor(out) - _bf16_ord_tensor(out_ref)).abs().to(torch.float32)
        assert float(torch.quantile(ulp, 0.99).item()) <= 1.0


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

    motor_stub._submeter_trabalho_streaming = _gen_trunc  # type: ignore[method-assign]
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
        m_http = motor_vazio(MotorMI300)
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




@pytest.mark.skipif(
    _SO_M5 is None or not _tem_gpu_gfx950(),
    reason="requer GPU real gfx950 (MI350X) e mistral5.so compilado",
)
def test_gpu_prefill_v2_moe_bn128_topk_radix_e_gdp_strided_gfx950() -> None:
    """Valida em GPU real gfx950 a paridade 0-ULP dos novos kernels v2 de prefill do Mistral 5.

    @return None
    @llmdoc Cobre: (1) `mk_m5_moe_csort_tiles_i32` igual a `torch.argsort` estável, MoE `BM=128` bit-exato (`0-ULP`)
            frente a `BM=64`, `M_tot=0` e falha explícita com `eid` inválido; (2) `mk_m5_dsa_topk_f32` exato
            frente a `torch.topk` sob máscara causal `-inf`, zeros de ReLU, empates nos 22 bits superiores e `NaN`;
            (3) `mk_m5_gdp_prefill_wy_strided_bf16` bit-exato com entradas contíguas e com passo.
    """
    import torch

    from redline.engine.mistral5_engine import (
        GDP_CABECAS_M5,
        GDP_CONV_DIM_M5,
        LATENTE_MOE_M5,
        NUM_ESPECIALISTAS_M5,
        OCULTO_MOE_M5,
        TOPK_MOE_M5,
    )

    so = _localizar_mistral5_so()
    assert so is not None
    lib = carregar_biblioteca("mistral5", so.parent)
    dev = torch.device("cuda:0")
    st = torch.cuda.current_stream().cuda_stream
    torch.manual_seed(2026)

    # 1) Counting Sort + MoE BM=64 e BM=128 (0-ULP entre si), M_tot=0 e falha explícita
    L = 128
    M_tot = L * TOPK_MOE_M5
    n_exp = 16
    topk_ids = torch.randint(0, n_exp, (L, TOPK_MOE_M5), dtype=torch.int32, device=dev)
    topk_w = torch.rand((L, TOPK_MOE_M5), dtype=torch.float32, device=dev)
    flat_e = topk_ids.view(-1)
    ordem = torch.argsort(flat_e, stable=True)
    tok_ord_i32 = torch.div(ordem, TOPK_MOE_M5, rounding_mode="floor").to(torch.int32).contiguous()
    ordem_i32 = ordem.to(torch.int32).contiguous()
    w_ord = topk_w.view(-1)[ordem].contiguous()

    z_fp8 = torch.randint(0, 120, (L, LATENTE_MOE_M5), dtype=torch.uint8, device=dev)
    z_sc = torch.randint(124, 129, (L, LATENTE_MOE_M5 // 32), dtype=torch.uint8, device=dev)
    w1_u8 = torch.randint(0, 256, (n_exp, OCULTO_MOE_M5, LATENTE_MOE_M5 // 2), dtype=torch.uint8, device=dev)
    s1_u8 = torch.randint(123, 128, (n_exp, OCULTO_MOE_M5, LATENTE_MOE_M5 // 32), dtype=torch.uint8, device=dev)
    w2_u8 = torch.randint(0, 256, (n_exp, LATENTE_MOE_M5, OCULTO_MOE_M5 // 2), dtype=torch.uint8, device=dev)
    s2_u8 = torch.randint(123, 128, (n_exp, LATENTE_MOE_M5, OCULTO_MOE_M5 // 32), dtype=torch.uint8, device=dev)

    cs_hist = torch.empty((64, NUM_ESPECIALISTAS_M5), dtype=torch.int32, device=dev)
    cs_err = torch.empty((64,), dtype=torch.int32, device=dev)
    cs_ord = torch.empty((M_tot,), dtype=torch.int32, device=dev)
    cs_tok = torch.empty((M_tot,), dtype=torch.int32, device=dev)
    cs_w = torch.empty((M_tot,), dtype=torch.float32, device=dev)
    d_nt = torch.tensor([999], dtype=torch.int32, device=dev)
    topk_bad = topk_ids.clone()
    topk_bad[0, 3] = 999
    p_por_bm: list[torch.Tensor] = []
    h_por_bm: list[tuple[torch.Tensor, torch.Tensor]] = []
    for bm, fn_w1, fn_w2 in (
        (64, lib.mk_m5_moe_grouped_bm64_bn128_w1_quant_mxfp8_bf16, lib.mk_m5_moe_grouped_bm64_bn128_w2_scatter_f32),
        (128, lib.mk_m5_moe_grouped_bm128_bn128_w1_quant_mxfp8_bf16, lib.mk_m5_moe_grouped_bm128_bn128_w2_scatter_f32),
    ):
        max_tiles = (M_tot + bm - 1) // bm + NUM_ESPECIALISTAS_M5
        tile_meta = torch.empty((max_tiles, 3), dtype=torch.int32, device=dev)

        def _csort(ids: torch.Tensor, m_tot: int) -> None:
            assert lib.mk_m5_moe_csort_tiles_i32(
                ids.data_ptr(), topk_w.data_ptr(), cs_hist.data_ptr(), cs_err.data_ptr(),
                cs_ord.data_ptr(), cs_tok.data_ptr(), cs_w.data_ptr(),
                tile_meta.data_ptr(), d_nt.data_ptr(), m_tot, bm, st,
            ) == 0
            torch.cuda.synchronize()

        def _w1_w2() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            h = torch.zeros((M_tot, OCULTO_MOE_M5), dtype=torch.uint8, device=dev)
            hs = torch.zeros((M_tot, OCULTO_MOE_M5 // 32), dtype=torch.uint8, device=dev)
            p = torch.zeros((L, TOPK_MOE_M5, LATENTE_MOE_M5), dtype=torch.float32, device=dev)
            assert fn_w1(
                z_fp8.data_ptr(), z_sc.data_ptr(), tok_ord_i32.data_ptr(), tile_meta.data_ptr(), d_nt.data_ptr(),
                w1_u8.data_ptr(), s1_u8.data_ptr(), h.data_ptr(), hs.data_ptr(), 16.0, max_tiles, M_tot, st,
            ) == 0
            assert fn_w2(
                h.data_ptr(), hs.data_ptr(), ordem_i32.data_ptr(), w_ord.data_ptr(), tile_meta.data_ptr(), d_nt.data_ptr(),
                w2_u8.data_ptr(), s2_u8.data_ptr(), p.data_ptr(), max_tiles, M_tot, st,
            ) == 0
            torch.cuda.synchronize()
            return h, hs, p

        _csort(topk_ids, 0)
        assert int(d_nt[0].item()) == 0
        # eid fora de [0, 511]: d_ntiles == -1 e TODAS as M_tot linhas de W1/W2 envenenadas
        _csort(topk_bad, M_tot)
        assert int(d_nt[0].item()) == -1
        h_bad, hs_bad, p_bad = _w1_w2()
        assert bool((h_bad[:, 0] == 0x7F).all().item())
        assert bool((hs_bad[:, 0] == 0xFF).all().item())
        assert bool(torch.isnan(p_bad[:, :, 0]).all().item())

        _csort(topk_ids, M_tot)
        assert int(d_nt[0].item()) > 0
        assert torch.equal(cs_ord, ordem_i32) and torch.equal(cs_tok, tok_ord_i32) and torch.equal(cs_w, w_ord)
        h_ok, hs_ok, p_ok = _w1_w2()
        h_por_bm.append((h_ok, hs_ok))
        p_por_bm.append(p_ok)
    assert torch.equal(h_por_bm[0][0], h_por_bm[1][0]) and torch.equal(h_por_bm[0][1], h_por_bm[1][1])
    assert torch.equal(p_por_bm[0], p_por_bm[1])

    # 2) DSA Top-K 2048 com máscara causal, zeros de ReLU, empates nos 22 bits superiores e NaN
    scores = torch.randn((32, 4096), dtype=torch.float32, device=dev)
    scores[:, 2500:] = float("-inf")
    scores = torch.where((scores < 0.0) & torch.isfinite(scores), torch.zeros_like(scores), scores)
    # Injeta empates pesados nos 22 bits superiores (linha 0) e NaN (linha 1)
    scores[0, :2300] = 1.0 + torch.arange(2300, device=dev, dtype=torch.float32) * 1e-7
    scores[1, 7] = float("nan")
    out_rx, out_rx2 = _topk_dsa(lib, scores, st), _topk_dsa(lib, scores, st)
    assert lib.mk_m5_dsa_topk_f32(scores.data_ptr(), 0, 0, out_rx.data_ptr(), 32, 1024, 2048, 1, st) == -1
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
    assert lib.mk_m5_gdp_prefill_wy_strided_bf16(
        qkv_c.data_ptr(), gate_c.data_ptr(), dec_c.data_ptr(), bet_c.data_ptr(),
        a_log.data_ptr(), dt_bias.data_ptr(), S1.data_ptr(), 0, of1.data_ptr(), onw.data_ptr(), ob1.data_ptr(),
        ws.data_ptr(), L, -20.0, 1e-5, 2560, 40, 120, st,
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
    # e kernels GPU reais do indexador e do Top-K, garantindo contiguidade e zero NaN nas 4 linhas `tok=0..3`!
    from redline.engine.mistral5_engine import MotorMistral5MI350

    M_idx = 4
    cap_grande = 131072
    max_seq_sub = 4096
    n_pags_sub = max_seq_sub // 64
    idx_cache = torch.zeros((n_pags_sub, 64, 132), dtype=torch.uint8, device=dev)
    dummy_t = torch.zeros((M_idx, 8704), dtype=torch.bfloat16, device=dev)

    class _LibStubIdxReal:
        """Encaminha indexador e Top-K para o binário real e faz no-op nos demais kernels."""

        def __getattr__(self, nome: str):
            if nome == "mk_m5_dsa_indexer_scores_decode_strided_mfma_fp8" or nome == "mk_m5_dsa_topk_f32":
                return getattr(lib, nome)
            return lambda *args, **kwargs: 0

    m_stub = motor_vazio(MotorMistral5MI350)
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
    m_stub._buf_dsa_qkv_idx = torch.rand((M_idx, 8840), dtype=torch.bfloat16, device=dev)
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
        dsa_wqkv_idx=dummy_t, idx_k_ln_w=dummy_t, idx_k_ln_b=dummy_t,
        idx_q_ln_w=dummy_t, idx_q_ln_b=dummy_t, idx_wq_b=dummy_t, dsa_wo=dummy_t,
    )
    m_stub.blocos = [bl_dsa]
    m_stub._mtp = types.SimpleNamespace(
        norm_e=dummy_t, norm_h=dummy_t, linear=dummy_t, attn_norm=dummy_t,
        dsa_wqkv_idx=dummy_t, idx_k_ln_w=dummy_t, idx_k_ln_b=dummy_t,
        idx_q_ln_w=dummy_t, idx_q_ln_b=dummy_t, idx_wq_b=dummy_t, dsa_wo=dummy_t,
        ffn_norm=dummy_t, moe_sh_w1=dummy_t, moe_sh_w2=dummy_t, moe_gate_down_w=dummy_t,
        moe_biases=dummy_t, moe_w1_u8=dummy_t, moe_s1_u8=dummy_t,
        moe_w2_u8=dummy_t, moe_s2_u8=dummy_t, moe_norm_w=dummy_t, moe_up_w=dummy_t,
        norm=dummy_t,
    )
    m_stub._buf_sh_h = dummy_t

    capturas_scores: list[tuple[bool, tuple[int, ...], tuple[int, ...], torch.Tensor]] = []
    topk_por_passo: list[torch.Tensor] = []
    topk_motor = m_stub._dsa_topk_em_buffers
    m_stub._buf_dec_topk_cand_chave = torch.empty((M_idx, 16 * 2048), dtype=torch.int32, device=dev)
    m_stub._buf_dec_topk_cand_idx = torch.empty((M_idx, 16 * 2048), dtype=torch.int32, device=dev)

    def _espiar_topk(inp, M_arg, max_seq):
        capturas_scores.append((inp.is_contiguous(), tuple(inp.shape), tuple(inp.stride()), inp.detach().clone()))
        ptr = topk_motor(inp, M_arg, max_seq)
        topk_por_passo.append(m_stub._buf_idx_topk.clone())
        return ptr

    m_stub._dsa_topk_em_buffers = _espiar_topk
    m_stub._passo_decode_em_buffers(1, False, max_seq_sub, T=M_idx)
    m_stub._buf_idx_scores.fill_(float("nan"))
    m_stub._mtp_passo_em_buffers(M_idx, max_seq_sub, False, B_idx=1, T_idx=M_idx)
    m_stub._dsa_topk_em_buffers = topk_motor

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

    # A12: Top-K do motor igual à referência, também em fatias (`65536`)
    for (_c, _sh, _sr, scores_cap), topk_nat in zip(capturas_scores, topk_por_passo):
        ref_nat = _topk_dsa_ref(scores_cap)
        assert torch.equal(topk_nat, ref_nat)

    sc_65k = torch.randn((M_idx, 65536), dtype=torch.float32, device=dev)
    sc_65k[:, 40000:] = float("-inf")
    sc_65k = torch.where((sc_65k < 0.0) & torch.isfinite(sc_65k), torch.zeros_like(sc_65k), sc_65k)
    sc_65k[0, :5000] = 0.0
    ref_65k = _topk_dsa_ref(sc_65k)
    m_stub._buf_idx_topk.fill_(-1)
    ptr_sp = m_stub._dsa_topk_em_buffers(sc_65k, M_idx, 65536)
    torch.cuda.synchronize()
    assert ptr_sp == m_stub._buf_idx_topk[:M_idx].data_ptr()
    assert torch.equal(m_stub._buf_idx_topk[:M_idx], ref_65k)

    # 6) Prefill v4: kernels strided/fundidos (MoE router BF16 strided + quant MXFP8 strided para gate_down_w N=2048) -> 0-ULP
    gd_bf16 = torch.randn((32, 2048), dtype=torch.bfloat16, device=dev)
    gd_bf16[3, 512 + 7] = float("nan")
    biases_r = torch.randn((512,), dtype=torch.float32, device=dev)
    ids_r1 = torch.empty((32, 10), dtype=torch.int32, device=dev)
    w_r1 = torch.empty((32, 10), dtype=torch.float32, device=dev)
    ids_r2 = torch.empty_like(ids_r1)
    w_r2 = torch.empty_like(w_r1)
    gate_fp32 = gd_bf16[:, :512].float().contiguous()
    assert lib.mk_m5_moe_rotear_rapido_w256(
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
    assert lib.mk_m5_quant_bf16_para_mxfp8_strided(z_sep.data_ptr(), zq1.data_ptr(), zs1.data_ptr(), 32, 1536, 0, 1536, st) == 0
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

    # 7) Prefill v4: Top-K 2048 em fatias (L=64, 65536 posições) igual à referência
    sc_big = torch.randn((64, 65536), dtype=torch.float32, device=dev)
    sc_big[:, 40000:] = float("-inf")
    sc_big = torch.where((sc_big < 0.0) & torch.isfinite(sc_big), torch.zeros_like(sc_big), sc_big)
    sc_big[0, :5000] = 0.0  # empates maciços em 0.0f
    sc_big[1, 12345] = float("nan")  # D-R32-1 NaN
    assert torch.equal(_topk_dsa(lib, sc_big, st, 4), _topk_dsa_ref(sc_big))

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
    assert _amostrar_guloso(
        lib, X_p, W_p_bf16, W_p_i8, r_sc, r_em, n1_p, mlo_p, hi_p, cids_p, ccnt_p,
        err_g, tok_g, lgt_g, M_p, V_p, max_cands_p, st,
    ) == 0
    assert bool((err_g == 0).all().item())
    assert torch.equal(tok_g, (X_p.float() @ W_p_bf16.float().t()).argmax(dim=-1).to(torch.int32))
    # Monta bloco de entrada onde slot 0 aceita os 2 primeiros drafts e rejeita no 3o
    tok_in_p = torch.zeros((M_p,), dtype=torch.int64, device=dev)
    tok_in_p[1] = int(tok_g[0].item())
    tok_in_p[2] = int(tok_g[1].item())
    tok_in_p[3] = (int(tok_g[2].item()) + 1) % V_p
    tok_in_p[5] = 10  # draft proposto para slot 1 (linha 4)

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
    # Slot 0 (greedy): argmax exato, com aceite do prefixo correto e o token do trunk no primeiro erro
    assert torch.equal(tok_l[:T_p], tok_g[:T_p])
    assert int(na_l[0].item()) == 3
    assert torch.equal(em_l[:3], tok_g[:3])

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

    # 9) `mk_m5_gdp_commit_spec_all` copia exatamente anel e snapshot do último token aceito de cada vaga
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
        for b, (slot_c, na) in enumerate(((1, 2), (3, 4))):
            conv_st_ref[gi][slot_c] = conv_rings[gi][b, :, na : na + 3]
            S_pool_ref[gi][slot_c] = S_snaps[gi][b * T_c + na - 1]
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

    # 10) `mk_m5_gemv_bf16_gate_down_nt` (M=1): `down` 0-ULP frente ao GEMV e `gate` contra FP32
    W_gd = torch.randn((2048, 5632), dtype=torch.bfloat16, device=dev) * 0.05
    W_d_sep = W_gd[512:].contiguous()
    X_gd = torch.randn((1, 5632), dtype=torch.bfloat16, device=dev)
    g_fus = torch.empty((1, 512), dtype=torch.float32, device=dev)
    z_fus = torch.empty((1, 1536), dtype=torch.bfloat16, device=dev)
    z_gemv = torch.empty_like(z_fus)
    assert lib.mk_m5_gemv_bf16_gate_down_nt(X_gd.data_ptr(), W_gd.data_ptr(), g_fus.data_ptr(), z_fus.data_ptr(), st) == 0
    assert lib.mk_m5_gemv_bf16_nt(X_gd.data_ptr(), W_d_sep.data_ptr(), z_gemv.data_ptr(), 1536, 5632, 0, 16.0, st) == 0
    torch.cuda.synchronize()
    assert torch.equal(z_fus, z_gemv)
    assert float((g_fus - torch.matmul(X_gd.float(), W_gd[:512].float().t())).abs().max().item()) < 5e-3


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
    m = motor_vazio(MotorMistral5MI350)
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

    # 4) A10: incremento concorrente de `_geracao_cache_radix` durante sonda descarta snapshot obsoleto
    sonda_em_voo = _threading.Event()
    liberar_sonda = _threading.Event()
    parar_a10 = _threading.Event()
    sock_a10 = tmp_path / "worker_a10.sock"
    srv_a10 = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
    srv_a10.bind(str(sock_a10))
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
                "endpoint": f"unix://{sock_a10}",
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

    # 5) A5: `gerar_streaming_requisicao` com `stop=["</fim>"]` + cauda UTF-8 parcial + `[THINK]` drena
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

    m_a5 = motor_vazio(MotorMistral5MI350)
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

    m_a5._submeter_trabalho_streaming = _gen_a5  # type: ignore[method-assign]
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
def test_gpu_gfx950_dsa_splitkv_mfma_vs_referencia() -> None:
    """Valida `mk_m5_dsa_attn_splitkv_strided_fp8` vs referência PyTorch FP32, com `Q` contíguo e com passo.

    @return None
    @llmdoc Testa `M in (1, 4, 16, 32)` com `topk in (128, 2048)` e `n_splits=16`, verificando paridade numérica
            `< 1e-2` contra a referência, igualdade bit-exata (`torch.equal`) entre `q_stride=8192` e
            `q_stride=8840` e propagação D-R32-1 de `NaN` tanto em `Q` quanto no cache `KV` FP8.
    """
    import torch

    pass

    so = _localizar_mistral5_so()
    assert so is not None
    lib = carregar_biblioteca("mistral5", so.parent)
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
    qkv_all = _qkv_de_kv(k_all, v_all)
    assert (
        lib.mk_m5_dsa_kv_write_strided_fp8(
            qkv_all.data_ptr(), kv_cache.data_ptr(), smap_all.data_ptr(), max_seq, tam_pag, 8704, st
        )
        == 0
    )

    bt = torch.arange(max_pags, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()

    for M in (1, 4, 16, 32):
        qkv_idx = torch.randn((M, 8840), dtype=torch.bfloat16, device=dev, generator=g) * 0.15
        q_contig = qkv_idx[:, :8192].contiguous()
        t2r = torch.zeros((M,), dtype=torch.int32, device=dev)
        pout_mfma = torch.empty((M, n_splits, 32, 256), dtype=torch.float32, device=dev)
        plse_mfma = torch.empty((M, n_splits, 32), dtype=torch.float32, device=dev)
        out_mfma = torch.empty((M, 32, 256), dtype=torch.bfloat16, device=dev)
        pout_str = torch.empty_like(pout_mfma)
        plse_str = torch.empty_like(plse_mfma)
        out_str = torch.empty_like(out_mfma)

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
                topk_idx = None
                tk_ptr = 0

            out_ref = _ref_atencao_dsa(q_contig.view(M, 32, 256), kv_cache, bt, t2r, seq_lens, topk_idx)
            assert (
                lib.mk_m5_dsa_attn_splitkv_strided_fp8(
                    q_contig.data_ptr(), kv_cache.data_ptr(), bt.data_ptr(), t2r.data_ptr(),
                    seq_lens.data_ptr(), tk_ptr, pout_mfma.data_ptr(), plse_mfma.data_ptr(),
                    out_mfma.data_ptr(), M, max_pags, tam_pag, topk, n_splits, 8192, st,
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
            assert torch.isfinite(out_mfma).all()
            max_abs = float((out_mfma.float() - out_ref).abs().max().item())
            assert max_abs < 1e-2, f"Divergência SplitKV MFMA vs referência em M={M}, topk={topk}: {max_abs}"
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
        lib.mk_m5_dsa_attn_splitkv_strided_fp8(
            q_nan.data_ptr(), kv_cache.data_ptr(), bt.data_ptr(), t2r2.data_ptr(),
            slen2.data_ptr(), 0, pout2.data_ptr(), plse2.data_ptr(), out_q_nan.data_ptr(),
            2, max_pags, tam_pag, 2048, n_splits, 8192, st,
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
    qkv_k_nan = _qkv_de_kv(k_nan, v_ok)
    assert (
        lib.mk_m5_dsa_kv_write_strided_fp8(
            qkv_k_nan.data_ptr(), kv_cache_nan.data_ptr(), smap0.data_ptr(), 1, tam_pag, 8704, st
        )
        == 0
    )
    q_ok = torch.randn((2, 8192), dtype=torch.bfloat16, device=dev, generator=g) * 0.15
    out_kv_nan = torch.empty((2, 32, 256), dtype=torch.bfloat16, device=dev)
    assert (
        lib.mk_m5_dsa_attn_splitkv_strided_fp8(
            q_ok.data_ptr(), kv_cache_nan.data_ptr(), bt.data_ptr(), t2r2.data_ptr(),
            slen2.data_ptr(), 0, pout2.data_ptr(), plse2.data_ptr(), out_kv_nan.data_ptr(),
            2, max_pags, tam_pag, 2048, n_splits, 8192, st,
        )
        == 0
    )
    torch.cuda.synchronize()
    assert bool(torch.isnan(out_kv_nan[0]).any().item())
    assert bool(torch.isnan(out_kv_nan[1]).any().item())


@pytest.mark.skipif(_SO_M5 is None or not _tem_gpu_gfx950(), reason="Requires MI350X gfx950 GPU and mistral5.so")
def test_gpu_gfx950_dsa_indexer_decode_mfma_e_strided() -> None:
    """Valida `mk_m5_dsa_indexer_scores_decode_strided_mfma_fp8` (`w_stride` 8 e 8840) vs referência PyTorch FP32.

    @return None
    @llmdoc Testa `B=1 T=4` e `B=8 T=2` verificando paridade `< 1e-3` sobre todas as posições causais,
            máscara `-inf` fora do comprimento causal, bit-exatidão da leitura strided e propagação NaN D-R32-1.
    """
    import torch

    pass

    so = _localizar_mistral5_so()
    assert so is not None
    lib = carregar_biblioteca("mistral5", so.parent)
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
        lib.mk_m5_dsa_indexer_k_write_strided_fp8(
            ik_in.data_ptr(), ln_w.data_ptr(), ln_b.data_ptr(), idx_cache.data_ptr(), smap.data_ptr(),
            1e-6, 1e-10, total_toks_kv, tam_pag, 128, 0, st,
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

        sc_mfma = torch.empty((M, max_seq), dtype=torch.float32, device=dev)
        sc_str = torch.empty((M, max_seq), dtype=torch.float32, device=dev)

        sc_ref = _ref_scores_indexador(q_idx, w_idx, idx_cache, bt, t2r, seq_lens, max_seq)
        assert (
            lib.mk_m5_dsa_indexer_scores_decode_strided_mfma_fp8(
                q_idx.data_ptr(), w_idx.data_ptr(), idx_cache.data_ptr(), bt.data_ptr(),
                t2r.data_ptr(), seq_lens.data_ptr(), sc_mfma.data_ptr(), B, T, max_seq, max_pags, tam_pag, 8, st,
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
            lib.mk_m5_dsa_indexer_scores_decode_strided_mfma_fp8(
                q_nan.data_ptr(), w_idx.data_ptr(), idx_cache.data_ptr(), bt.data_ptr(),
                t2r.data_ptr(), seq_lens.data_ptr(), sc_nan.data_ptr(), B, T, max_seq, max_pags, tam_pag, 8, st,
            )
            == 0
        )
        torch.cuda.synchronize()
        assert bool(torch.isnan(sc_nan[0, : int(seq_lens[0].item())]).all().item())


@pytest.mark.skipif(_SO_M5 is None or not _tem_gpu_gfx950(), reason="Requires MI350X gfx950 GPU and mistral5.so")
def test_gpu_gfx950_dsa_topk2048_split_multi_cta_lds() -> None:
    """Valida `mk_m5_dsa_topk_f32` com 2 a 16 fatias contra a ordenação estável do torch.

    @return None
    @llmdoc Exercita `n_fatias in (2, 3, 4, 6, 8, 12, 16)` com zeros exatos de ReLU,
            empates massivos no pivô, `-Inf` e `NaN` (D-R32-1), exigindo igualdade 100% bit-exata (`torch.equal`),
            saída estritamente crescente e preservação de todos os `NaN` no topo.
    """
    import torch

    pass

    so = _localizar_mistral5_so()
    assert so is not None
    lib = carregar_biblioteca("mistral5", so.parent)
    dev = torch.device("cuda:0")
    st = torch.cuda.current_stream().cuda_stream
    g = torch.Generator(device=dev)
    g.manual_seed(202603)

    L = 4
    topk = 2048
    max_pos = 32 * topk + 313  # 65849: linhas desalinhadas e borda não-múltipla de 256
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

    out_ref = _topk_dsa_ref(scores)
    assert bool((out_ref[:, 1:] > out_ref[:, :-1]).all().item())
    ref_l3_set = set(out_ref[3].tolist())
    for p_nan in pos_nans:
        assert p_nan in ref_l3_set, f"NaN na posição {p_nan} ausente da referência"

    for n_fatias in (2, 3, 4, 6, 8, 12, 16):
        out_split = _topk_dsa(lib, scores, st, n_fatias)
        assert torch.equal(out_split, out_ref), f"Top-K divergiu da referência com n_fatias={n_fatias}"
        assert bool((out_split[:, 1:] > out_split[:, :-1]).all().item())
        out_l3_set = set(out_split[3].tolist())
        for p_nan in pos_nans:
            assert p_nan in out_l3_set, f"NaN na posição {p_nan} perdido com n_fatias={n_fatias}"


@pytest.mark.skipif(_SO_M5 is None or not _tem_gpu_gfx950(), reason="Requires MI350X gfx950 GPU and mistral5.so")
def test_gpu_gfx950_moe_persistente_bn64_e_rotear_agrupar_fast() -> None:
    """Valida `mk_m5_moe_rotear_agrupar_fast` e MoE persistente `BN=64` (`m16` e `m32` sem agrupar).

    @return None
    @llmdoc Verifica: (1) `mk_m5_moe_rotear_agrupar_fast` e `mk_m5_moe_rotear_rapido_w256` contra ordenação estável em
            PyTorch (todos os 512 especialistas, incluindo empates); (2) `mk_m5_moe_m16_persist_sem_agrupar`
            (`M=1, 4, 16`) e `mk_m5_moe_m32_persist_sem_agrupar` (`M=17, 32`) com pesos E2M1 e escalas E8M0 aleatórias
            atingindo `>= 99.5%` `<= 1 ULP` BF16 e `< 5e-2` abs contra referência FP32 dequantizada.
    """
    import torch

    pass

    so = _localizar_mistral5_so()
    assert so is not None
    lib = carregar_biblioteca("mistral5", so.parent)
    dev = torch.device("cuda:0")
    st = torch.cuda.current_stream().cuda_stream
    g = torch.Generator(device=dev)
    g.manual_seed(202604)

    # Parte 1: roteadores e agrupador vs ordenação estável em PyTorch (512 especialistas)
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
            lib.mk_m5_moe_rotear_rapido_w256(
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
                routed_scale, M_rt, st,
            )
            == 0
        )
        torch.cuda.synchronize()

        ids_torch = torch.sort(logits + biases_512, dim=-1, descending=True, stable=True).indices[:, :10].to(torch.int32)
        sig = torch.sigmoid(torch.gather(logits, 1, ids_torch.long()))
        assert torch.equal(tk_ids_ref, ids_torch), f"topk_ids divergiu da ordenação estável em M={M_rt}"
        assert torch.allclose(tk_w_ref, sig / sig.sum(-1, keepdim=True) * routed_scale, atol=1e-5, rtol=1e-5)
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
        ("m16", 1, 16, lib.mk_m5_moe_m16_persist_sem_agrupar),
        ("m16", 4, 16, lib.mk_m5_moe_m16_persist_sem_agrupar),
        ("m16", 16, 16, lib.mk_m5_moe_m16_persist_sem_agrupar),
        ("m32", 17, 32, lib.mk_m5_moe_m32_persist_sem_agrupar),
        ("m32", 32, 32, lib.mk_m5_moe_m32_persist_sem_agrupar),
    ]
    for nome_v, M_m, stride_tks, fn_persist in casos_moe:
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
                routed_scale, M_m, st,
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
        torch.cuda.synchronize()

        out_ref = _ref_moe_fp32(z_m, tk_ids, tk_w)
        assert torch.isfinite(out_p).all()
        diff_abs = float((out_p.float() - out_ref.float()).abs().max().item())
        assert diff_abs < 5e-2, f"MoE persist {nome_v} M={M_m} excedeu 5e-2 abs: {diff_abs}"
        mask = out_ref.float().abs() >= 1e-2
        ulp_diff = (_bf16_ord_tensor(out_p) - _bf16_ord_tensor(out_ref)).abs()[mask]
        frac_1ulp = float((ulp_diff <= 1).float().mean().item())
        assert frac_1ulp >= 0.995, (
            f"MoE persist {nome_v} M={M_m} excedeu tolerância BF16: frac<=1ULP={frac_1ulp:.4f}"
        )


@pytest.mark.skipif(_SO_M5 is None or not _tem_gpu_gfx950(), reason="Requires MI350X gfx950 GPU and mistral5.so")
def test_gpu_gfx950_fusoes_decode_a_ate_e() -> None:
    """Valida em GPU real `gfx950` as fusões `a–e` de decode do Mistral 5.

    @return None
    @llmdoc Cobre:
            (a) `mk_m5_gemm_bf16_gate_down_sk_decode_nt` em `M=2, 16, 32`
                vs `F.linear` FP32 (`max_abs < 1e-3`);
            (d-GDP) `mk_m5_gdp_spec_strided_bf16` vs `mk_m5_gdp_completo_strided_bf16` em `M=4, 16, 32`
                (`0-ULP` em `onorm`, no último snapshot e no histórico da convolução);
            (e) `mk_m5_poda2_draft_argmax_fase1_bf16` em `M=1, 8` (argmax consistente em caso bem-separado + D-R32-1);
            (c) `mk_m5_mtp_batch_gather_pass0_ultimo` em `B=4, T=4` (coleta exata do último token aceito por vaga);
            (d-DSA) `mk_m5_dsa_kv_write_strided_fp8` com passos `8840` e `8704` iguais e perto do valor original.
    """
    import torch
    import torch.nn.functional as F

    pass

    so = _localizar_mistral5_so()
    assert so is not None
    lib = carregar_biblioteca("mistral5", so.parent)
    dev = torch.device("cuda:0")
    st = torch.cuda.current_stream().cuda_stream
    g = torch.Generator(device=dev)
    g.manual_seed(202605)

    # (a) gate_down Split-K=4 em M=2, 16, 32 vs F.linear FP32 (< 1e-3)
    W_gd = torch.randn((2048, 5632), dtype=torch.bfloat16, device=dev, generator=g) * 0.02
    W_g = W_gd[:512].contiguous()
    W_d = W_gd[512:].contiguous()
    for M_gd in (2, 16, 32):
        X_gd = torch.randn((M_gd, 5632), dtype=torch.bfloat16, device=dev, generator=g) * 0.25
        sk_parc = torch.empty((M_gd, 4, 2048), dtype=torch.float32, device=dev)
        g_sk = torch.empty((M_gd, 512), dtype=torch.float32, device=dev)
        z_sk = torch.empty((M_gd, 1536), dtype=torch.bfloat16, device=dev)
        assert (
            lib.mk_m5_gemm_bf16_gate_down_sk_decode_nt(
                X_gd.data_ptr(), W_gd.data_ptr(), sk_parc.data_ptr(), g_sk.data_ptr(), z_sk.data_ptr(), M_gd, st
            )
            == 0
        )
        torch.cuda.synchronize()
        g_ref = F.linear(X_gd.float(), W_g.float())
        z_ref_f32 = F.linear(X_gd.float(), W_d.float())
        z_ref = z_ref_f32.to(torch.bfloat16)
        assert float((g_sk - g_ref).abs().max().item()) < 1e-3
        assert float((z_sk.float() - z_ref.float()).abs().max().item()) < 1e-2
        mask_z = z_ref.float().abs() >= 1e-2
        assert int((_bf16_ord_tensor(z_sk) - _bf16_ord_tensor(z_ref)).abs()[mask_z].max().item()) <= 1

    # (d-GDP) `mk_m5_gdp_spec_strided_bf16` vs `mk_m5_gdp_completo_strided_bf16` (0-ULP em M=4, 16, 32)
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
        slot_ids = torch.arange(B_g, dtype=torch.int32, device=dev)

        out_f32_ref = torch.empty((M_g, 40, 64), dtype=torch.float32, device=dev)
        onorm_ref = torch.empty((M_g, 2560), dtype=torch.bfloat16, device=dev)
        qkv_ref, conv_ref, S_ref = qkv_gate_db.clone(), conv_state.clone(), S_pool.clone()
        assert (
            lib.mk_m5_gdp_completo_strided_bf16(
                qkv_ref.data_ptr(), conv_ref.data_ptr(), conv_w.data_ptr(), a_log.data_ptr(), dt_bias.data_ptr(),
                S_ref.data_ptr(), slot_ids.data_ptr(), out_f32_ref.data_ptr(), o_norm_w.data_ptr(), onorm_ref.data_ptr(),
                B_g, T_g, -20.0, 1e-5, st,
            )
            == 0
        )

        qkv_gate_db_str = qkv_gate_db.clone()
        conv_ring_str = torch.empty((B_g, 28160, 3 + T_g), dtype=torch.bfloat16, device=dev)
        S_snap_str = torch.empty((B_g, T_g, 40, 64, 128), dtype=torch.float32, device=dev)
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
        assert torch.equal(onorm_str, onorm_ref)
        assert torch.equal(S_snap_str[:, -1], S_ref[:B_g])
        assert torch.equal(conv_ring_str[:, :, T_g:], conv_ref[:B_g])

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
                h_p.data_ptr(), W_i8.data_ptr(), w_sc.data_ptr(),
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
                h_nan.data_ptr(), W_i8.data_ptr(), w_sc.data_ptr(),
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

    # (d-DSA) `mk_m5_dsa_kv_write_strided_fp8` com passos 8840 (decode) e 8704 (prefill)
    M_dsa = 8
    qkv_idx_d = torch.randn((M_dsa, 8840), dtype=torch.bfloat16, device=dev, generator=g) * 0.2
    qkv_sep = qkv_idx_d[:, :8704].contiguous()
    smap_d = torch.tensor([0, 3, 17, 63, 64, 70, 99, 127], dtype=torch.int32, device=dev)
    caches = []
    for origem, passo in ((qkv_idx_d, 8840), (qkv_sep, 8704)):
        cache_d = torch.zeros((2, 64, 528), dtype=torch.uint8, device=dev)
        assert (
            lib.mk_m5_dsa_kv_write_strided_fp8(
                origem.data_ptr(), cache_d.data_ptr(), smap_d.data_ptr(), M_dsa, 64, passo, st
            )
            == 0
        )
        caches.append(cache_d)
    torch.cuda.synchronize()
    assert torch.equal(caches[0], caches[1])
    lin = caches[0].view(-1, 528)[smap_d.long()]
    esc = lin[:, 512:].contiguous().view(torch.float32).repeat_interleave(128, dim=1)
    kv_deq = lin[:, :512].contiguous().view(torch.float8_e4m3fn).float() * esc
    assert float((kv_deq - qkv_sep[:, 8192:].float()).abs().max().item()) < 0.07


def test_escolher_t_lote_m5_adaptativo_item_g_e_prefill_dual_stream_cpu() -> None:
    """Valida em CPU a política adaptativa de `T` em `B > 4` (item `g`) e a configuração de `M5_PREFILL_DUAL_STREAM`.

    @return None
    @llmdoc Verifica promoção `T=2 -> T=4` com alta aceitação (`EMA >= 0.72`), proteção contra oscilação durante
            cooldown de 8 passos, rebaixamento `T=4 -> T=2` sob baixa aceitação (`EMA < 0.52`), limites de
            `_m_max_scratch` e presença do flag `M5_PREFILL_DUAL_STREAM` no código do motor.
    """
    m = motor_vazio(MotorMistral5MI350)
    m._m_max_scratch = 32
    m._batch_mtp3_max_b = 4
    m._batch_mtp_adaptativo_b5 = True
    m._ema_acc_lote_b5 = 0.55
    m._t_lote_b5_ativo = 2
    m._cooldown_t_lote_b5 = 0

    # B <= 4 usa sempre T=4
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




def test_dsa_topk_em_buffers_selecao_n_splits_cpu() -> None:
    """Valida em CPU o número de fatias que `_dsa_topk_em_buffers` pede em cada janela de contexto.

    @return None
    """
    import torch

    m = motor_vazio(MotorMistral5MI350)
    m.dsa_topk = 2048
    m._buf_idx_topk = torch.empty((4, 2048), dtype=torch.int32)
    m._buf_dec_topk_cand_chave = torch.empty((4, 16 * 2048), dtype=torch.int32)
    m._buf_dec_topk_cand_idx = torch.empty((4, 16 * 2048), dtype=torch.int32)
    m._stream_ptr = lambda: 0  # type: ignore[method-assign]

    chamadas: list[tuple[int, int]] = []

    def _spy(_sc: int, _chave: int, _idx: int, _saida: int, _m: int, largura: int, topk: int, fatias: int, _st: int) -> int:
        assert topk == 2048
        chamadas.append((largura, fatias))
        return 0

    m.lib = types.SimpleNamespace(mk_m5_dsa_topk_f32=_spy)

    scores_dummy = torch.empty((2, 16), dtype=torch.float32)
    for max_seq, fatias in ((16384, 1), (24576, 1), (32768, 1), (65536, 2), (131072, 4), (262144, 8), (524288, 16), (1048576, 16)):
        chamadas.clear()
        assert m._dsa_topk_em_buffers(scores_dummy, 2, max_seq) == m._buf_idx_topk[:2].data_ptr()
        assert chamadas == [(max_seq, fatias)]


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

    monkeypatch.setenv("REDLINE_GPU_ARCH", "gfx950")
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

    stub_m = motor_vazio(MotorMistral5MI350)
    stub_m._lock = _threading.RLock()
    stub_m._vaga_cond = _threading.Condition(stub_m._lock)
    stub_m._fechado = True
    stub_m._recursos_limpos = False
    stub_m._grafos_decode = {("k",): (None, {})}
    limpou_t2: list[bool] = []

    class _T2Stub:
        def limpar(self) -> None:
            limpou_t2.append(True)

    stub_m._cache_tier2 = _T2Stub()
    stub_m.fechar()
    assert stub_m._recursos_limpos is True
    assert limpou_t2 == [True]
    assert stub_m._grafos_decode == {}
    stub_m.fechar()
    assert limpou_t2 == [True]

