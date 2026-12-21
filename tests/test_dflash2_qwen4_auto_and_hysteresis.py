"""Suíte de testes da Frente 1: `DFlash2` Linear `T=8` (`RadixArk`) com `MK_QWEN4_DFLASH2=auto`,
sonda rápida de 1 passo (`MK_QWEN4_DFLASH2_SONDA_1PASSO=1`), histerese anti ping-pong e coerência SWA-2048 multi-turn.

Responsabilidades:
- Validar a cadeia de precedência e a exigência de checkpoint completo (`config.json` + `model.safetensors`) em
  `resolver_caminho_checkpoint_dflash2` para `Qwen4-35B-A3B`
  (`caminho_explicito -> MK_QWEN4_DFLASH2_PATH -> qwen4-35b-a3b-radixark -> qwen4-35b-a3b-incoai`)
  e `Qwen3.8-Flash-Next` (`caminho_explicito -> FLASH_DFLASH2_PATH -> qwen38-flash-next-incoai`);
- Validar `deploy/worker.env.example` (`MK_QWEN4_DFLASH2=auto` sem fixar `MK_QWEN4_DFLASH2_PATH` descomentado,
  preservando o fallback `radixark -> incoai`) e o parser real `_resolver_flags_dflash2_qwen4_env` (`A9`, `A23`, `A25`);
- Validar o ciclo completo da histerese real de `MotorQwen4MI300` (`_atualizar_histerese_dflash2_slot`,
  `_registrar_taps_mtp3_estados`, `_preparar_repromocao_dflash2_trabalhos` e `_dflash2_flush_taps_pendentes_slot`),
  incluindo a ausência de falso aborto de 1 passo logo após re-sonda confirmada (`A5`, `A6`);
- Validar a integridade `0-ULP` de `poda2_lm_head.validar_residente_completo` em todas as linhas (`A7`) e a
  validação de pertencimento na ordem `poda2 -> tabelas` em `MotorRascunhoDFlash2HIP.vincular_tabelas_alvo` (`A8`).

@package redline.tests
@llmdoc Testes determinísticos 100% pt-BR da Frente 1 (`DFlash2 Linear T=8 + Sonda 1-Passo + Histerese + Flush SWA-2048`).
"""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

RAIZ_REPO = Path(__file__).resolve().parents[1]
if str(RAIZ_REPO) not in sys.path:
    sys.path.insert(0, str(RAIZ_REPO))

import redline.engine.dflash2_draft as mod_df  # noqa: E402
from redline.engine.dflash2_draft import (  # noqa: E402
    ABI_VERSAO_DFLASH2_HIP,
    ConfigDFlash2,
    ModeloRascunhoDFlash2,
    MotorRascunhoDFlash2HIP,
    resolver_caminho_checkpoint_dflash2,
)
from redline.engine.poda2_lm_head import (  # noqa: E402
    HIDDEN as PODA2_HIDDEN,
    LINHAS_AMOSTRA as PODA2_LINHAS_AMOSTRA,
    VOCAB as PODA2_VOCAB,
    gerar as gerar_poda2_flash,
    validar_residente_completo,
)
from redline.engine.qwen4_engine import (  # noqa: E402
    DFLASH2_EMA_AL_INICIAL,
    EstadoSlotQwen4,
    MotorQwen4MI300,
    _gerar_poda2_lm_head_q4,
    _resolver_flags_dflash2_qwen4_env,
)


def _popular_checkpoint_minimo(pasta: Path) -> None:
    """Cria `config.json` e `model.safetensors` mínimos para representar um checkpoint DFlash2 íntegro em disco.

    @param pasta Diretório do checkpoint a inicializar.
    @return None
    @llmdoc Auxiliar dos testes de resolução de caminho DFlash2 (`A9`).
    """
    pasta.mkdir(parents=True, exist_ok=True)
    (pasta / "config.json").write_text("{}", encoding="utf-8")
    (pasta / "model.safetensors").write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")


def test_resolver_caminho_checkpoint_dflash2_qwen4_e_flash_prioridade_fail_loud(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirma a prioridade `caminho_explicito -> ENV -> radixark -> incoai`, checkpoint completo e `worker.env.example`.

    @param tmp_path Diretório temporário isolado fornecido pelo `pytest`.
    @param monkeypatch Utilitário de isolamento de variáveis de ambiente e `cwd` do `pytest`.
    @return None
    @llmdoc Verifica toda a cadeia de resolução de `resolver_caminho_checkpoint_dflash2` para `"qwen4"` e `"flash"`,
            garante que diretórios vazios ou sem `model.safetensors` não quebram o fallback `auto` (`A9`), confirma
            ausência de `ControladorHistereseDFlash2` morto (`A6`) e audita `deploy/worker.env.example` (`A23`).
    """
    assert ABI_VERSAO_DFLASH2_HIP == 6
    assert not hasattr(mod_df, "ControladorHistereseDFlash2")

    trabalho_isolado = tmp_path / "cwd_vazio"
    trabalho_isolado.mkdir()
    monkeypatch.chdir(trabalho_isolado)

    dir_modelos = tmp_path / "srv_models"
    monkeypatch.setenv("REDLINE_MODELS_DIR", str(dir_modelos))
    monkeypatch.delenv("MK_QWEN4_DFLASH2_PATH", raising=False)
    monkeypatch.delenv("FLASH_DFLASH2_PATH", raising=False)

    # 1. Nenhum checkpoint presente -> FileNotFoundError fail-loud.
    with pytest.raises(FileNotFoundError):
        resolver_caminho_checkpoint_dflash2("qwen4")
    with pytest.raises(FileNotFoundError):
        resolver_caminho_checkpoint_dflash2("flash")
    with pytest.raises(ValueError):
        resolver_caminho_checkpoint_dflash2("arquitetura_inexistente")

    # 2. Diretório `radixark` vazio ou meia-carga (só `config.json`, sem `model.safetensors`) sem `incoai` -> FileNotFoundError!
    dir_radixark = dir_modelos / "dflash2" / "qwen4-35b-a3b-radixark"
    dir_radixark.mkdir(parents=True)
    (dir_radixark / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        resolver_caminho_checkpoint_dflash2("qwen4")

    # 3. Com `incoai` íntegro presente e `radixark` incompleto -> faz fallback limpo para `incoai`!
    dir_incoai = dir_modelos / "dflash2" / "qwen4-35b-a3b-incoai"
    _popular_checkpoint_minimo(dir_incoai)
    assert resolver_caminho_checkpoint_dflash2("qwen4") == dir_incoai

    # 4. Quando `radixark` também recebe `model.safetensors` -> `radixark` vence `incoai`.
    _popular_checkpoint_minimo(dir_radixark)
    assert resolver_caminho_checkpoint_dflash2("qwen4") == dir_radixark

    # 5. `qwen38-flash-next-incoai` íntegro -> resolve para `"flash"`.
    dir_flash = dir_modelos / "dflash2" / "qwen38-flash-next-incoai"
    _popular_checkpoint_minimo(dir_flash)
    assert resolver_caminho_checkpoint_dflash2("flash") == dir_flash

    # 6. Variável de ambiente explícita vence o diretório padrão, mas falha se ausente ou incompleta.
    dir_env_incompleto = tmp_path / "ckpt_env_sem_pesos"
    dir_env_incompleto.mkdir()
    (dir_env_incompleto / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("MK_QWEN4_DFLASH2_PATH", str(dir_env_incompleto))
    with pytest.raises(FileNotFoundError):
        resolver_caminho_checkpoint_dflash2("qwen4")

    dir_env = tmp_path / "ckpt_via_env"
    _popular_checkpoint_minimo(dir_env)
    monkeypatch.setenv("MK_QWEN4_DFLASH2_PATH", str(dir_env))
    assert resolver_caminho_checkpoint_dflash2("qwen4") == dir_env

    # 7. `caminho_explicito` tem prioridade máxima sobre a variável de ambiente e também exige integridade.
    with pytest.raises(FileNotFoundError):
        resolver_caminho_checkpoint_dflash2("qwen4", caminho_explicito=tmp_path / "explicito_ausente")
    dir_explicito = tmp_path / "ckpt_explicito"
    _popular_checkpoint_minimo(dir_explicito)
    assert resolver_caminho_checkpoint_dflash2("qwen4", caminho_explicito=dir_explicito) == dir_explicito

    # 8. Consistência de `deploy/worker.env.example` (A23: MK_QWEN4_DFLASH2=auto ativo e *_DFLASH2_PATH comentados como override opcional).
    arq_worker_env = RAIZ_REPO / "deploy" / "worker.env.example"
    linhas_ativas = [
        ln.strip()
        for ln in arq_worker_env.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert "FLASH_DFLASH2=auto" in linhas_ativas
    assert "FLASH_DFLASH2_MAX_B=2" in linhas_ativas
    assert "FLASH_DFLASH2_SONDA_1PASSO=1" in linhas_ativas
    assert "MK_QWEN4_DFLASH2=auto" in linhas_ativas
    assert "MK_QWEN4_DFLASH2_MAX_B=2" in linhas_ativas
    assert "MK_QWEN4_DFLASH2_SONDA_1PASSO=1" in linhas_ativas
    assert "QWEN4_LM_HEAD_PODA2_TOPK_MAX_L=16" in linhas_ativas
    assert "FLASH_LM_HEAD_PODA2_TOPK_MAX_L=8" in linhas_ativas
    assert not any(ln.startswith("MK_QWEN4_DFLASH2_PATH=") for ln in linhas_ativas)
    assert not any(ln.startswith("FLASH_DFLASH2_PATH=") for ln in linhas_ativas)


def test_flags_env_dflash2_qwen4_auto_e_sonda_1passo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valida o parser real `_resolver_flags_dflash2_qwen4_env` (`MK_QWEN4_DFLASH2=auto|0|1` e `MK_QWEN4_DFLASH2_SONDA_1PASSO`).

    @param tmp_path Diretório temporário isolado fornecido pelo `pytest`.
    @param monkeypatch Utilitário de isolamento de variáveis de ambiente do `pytest`.
    @return None
    @llmdoc Cobre o achado A25 testando diretamente a função de resolução de ambiente usada em `MotorQwen4MI300.__init__`.
    """
    trabalho_isolado = tmp_path / "cwd_auto"
    trabalho_isolado.mkdir()
    monkeypatch.chdir(trabalho_isolado)
    dir_modelos = tmp_path / "models_auto"
    monkeypatch.setenv("REDLINE_MODELS_DIR", str(dir_modelos))
    monkeypatch.delenv("MK_QWEN4_DFLASH2_PATH", raising=False)

    # 1. `auto` sem checkpoint (ou com diretório vazio) -> desativa DFlash2 limpamente mantendo MTP3!
    (dir_modelos / "dflash2" / "qwen4-35b-a3b-radixark").mkdir(parents=True)
    monkeypatch.setenv("MK_QWEN4_DFLASH2", "auto")
    monkeypatch.setenv("MK_QWEN4_DFLASH2_SONDA_1PASSO", "1")
    logs: list[str] = []
    usar_df, sonda_1p = _resolver_flags_dflash2_qwen4_env(logs.append)
    assert usar_df is False
    assert sonda_1p is True
    assert any("mantendo MTP3" in m for m in logs)

    # 2. `auto` com fallback `incoai` íntegro -> ativa DFlash2 automaticamente!
    _popular_checkpoint_minimo(dir_modelos / "dflash2" / "qwen4-35b-a3b-incoai")
    logs.clear()
    monkeypatch.setenv("MK_QWEN4_DFLASH2_SONDA_1PASSO", "0")
    usar_df2, sonda_1p2 = _resolver_flags_dflash2_qwen4_env(logs.append)
    assert usar_df2 is True
    assert sonda_1p2 is False
    assert any("qwen4-35b-a3b-incoai" in m for m in logs)

    # 3. Valores inválidos em qualquer uma das duas variáveis -> ValueError fail-loud.
    monkeypatch.setenv("MK_QWEN4_DFLASH2", "talvez")
    with pytest.raises(ValueError):
        _resolver_flags_dflash2_qwen4_env()

    monkeypatch.setenv("MK_QWEN4_DFLASH2", "0")
    monkeypatch.setenv("MK_QWEN4_DFLASH2_SONDA_1PASSO", "invalido")
    with pytest.raises(ValueError):
        _resolver_flags_dflash2_qwen4_env()


def test_motor_qwen4_ciclo_completo_histerese_resonda_sem_pingpong_e_flush_taps() -> None:
    """Valida o ciclo completo da histerese real de `MotorQwen4MI300` (A5, A6) e o flush SWA-2048 de taps pendentes.

    @return None
    @llmdoc Comprova no código real de produção (`MotorQwen4MI300`):
            1) Aborto rápido no passo 1 da abertura quando `aceitos <= 2` (`cooldown = 24`);
            2) Registro de taps durante o fallback MTP3 (`_registrar_taps_mtp3_estados`) decaindo o cooldown até `0`;
            3) Re-promoção atômica (`_preparar_repromocao_dflash2_trabalhos`) fazendo flush dos taps pendentes no
               anel SWA-2048 via `_dflash2_flush_taps_pendentes_slot` -> `atualizar_contexto_prefill`;
            4) Confirmação da re-sonda de 6 passos com `[3, 4, 2, 4, 4, 4]` (`média = 3.5 >= 2.8`), preservando
               `dflash2_passos_slot == 6` para que um passo subsequente com `aceitos = 2` (`EMA = 2.975 >= 2.8`)
               JAMAIS dispare falso aborto de 1 passo nem dobre o backoff (correção A5!).
    """
    chamadas_prefill_df: list[tuple[tuple[int, ...], int, int]] = []

    class _MotorDfStub:
        dim_ctx = 16
        dispositivo = torch.device("cpu")
        config = SimpleNamespace(block_size=8)

        def atualizar_contexto_prefill(self, taps_fatia: torch.Tensor, *, slot_id: int, pos_inicial: int) -> None:
            chamadas_prefill_df.append((tuple(taps_fatia.shape), int(slot_id), int(pos_inicial)))

        def reiniciar_vaga(self, slot_id: int, *, zerar_memoria: bool = False) -> None:
            pass

    motor = object.__new__(MotorQwen4MI300)
    motor.torch = torch
    motor.vagas = 8
    motor.contexto_max = 4096
    motor._usar_dflash2 = True
    motor._dflash2_motor = _MotorDfStub()
    motor._lib_dec = object()
    motor._lib_hip = object()
    motor._dflash2_max_b = 2
    motor._dflash2_al_min = 2.8
    motor._dflash2_histerese_passos_min = 8
    motor._dflash2_rehabilitar_cooldown_base = 4
    motor._dflash2_rehabilitar_sonda_passos = 6
    motor._dflash2_sonda_rapida_1passo = True
    motor._buf_dflash2_taps_b1 = torch.ones((8, 16), dtype=torch.bfloat16)
    motor._dflash2_taps_pend_slots = {}
    motor._dflash2_staging = {}
    motor._total_slots_dflash2_rebaixados_histerese = 0
    motor._total_repromocoes_dflash2 = 0
    motor._total_repromocoes_dflash2_sucesso = 0
    motor._total_taps_ressinc_dflash2 = 0

    slot = EstadoSlotQwen4(slot_id=0)
    slot.dflash2_valido = True
    slot.dflash2_pos_base = 100
    slot.dflash2_pos_sinc = 120
    slot.dflash2_taps_pend_n = 0
    motor._reiniciar_histerese_dflash2_slot(slot)
    assert slot.dflash2_ema_al == DFLASH2_EMA_AL_INICIAL

    # 1. Passo 1 de abertura com prosa (`aceitos = 2`) -> aborta em 1 passo com cooldown=4.
    assert motor._atualizar_histerese_dflash2_slot(slot, aceitos=2) is True
    assert slot.dflash2_rebaixado is True
    assert slot.dflash2_cooldown_mtp == 4
    assert slot.dflash2_rebaixamentos_consecutivos == 1

    # 2. Executa 4 passos em MTP3 acumulando 3 tokens/passo (12 taps pendentes) e zerando o cooldown.
    pos_cursor = 120
    for passo_mtp in range(4):
        pronto = motor._registrar_taps_mtp3_estados([slot], 1, 4, [3], [pos_cursor])
        pos_cursor += 3
        assert pronto is (passo_mtp == 3)
    assert slot.dflash2_cooldown_mtp == 0
    assert slot.dflash2_taps_pend_n == 12

    # 3. Re-promoção faz flush exato dos 12 taps na coordenada relativa `pos_inicial = 120 - 100 = 20`!
    trab = SimpleNamespace(
        estado=slot,
        pos_atual=pos_cursor,
        presence_penalty=0.0,
        dflash2_bloco_ids=[1, 2],
        dflash2_cand_ids=None,
        dflash2_q_probs=None,
    )
    assert motor._preparar_repromocao_dflash2_trabalhos([trab], 1, 8) is True
    assert chamadas_prefill_df == [((12, 16), 0, 20)]
    assert slot.dflash2_pos_sinc == 132
    assert slot.dflash2_taps_pend_n == 0
    assert slot.dflash2_sonda_ativa is True
    assert slot.dflash2_rebaixado is False
    assert motor._total_repromocoes_dflash2 == 1

    # 4. Primeira re-sonda falha no 1º passo (`passos_s == 1` e `aceitos = 2 <= 2`): aborta na hora e dobra o cooldown (4 -> 8)!
    assert motor._atualizar_histerese_dflash2_slot(slot, aceitos=2) is True
    assert slot.dflash2_sonda_ativa is False
    assert slot.dflash2_rebaixado is True
    assert slot.dflash2_rebaixamentos_consecutivos == 2
    assert slot.dflash2_cooldown_mtp == 8
    assert motor._total_repromocoes_dflash2_sucesso == 0
    pos_cursor += 2
    slot.dflash2_pos_sinc = pos_cursor

    # Cumpre os 8 passos de cooldown dobrado em MTP3 (2 tokens/passo = 16 taps pendentes) e re-entra em re-sonda real.
    for passo_mtp2 in range(8):
        pronto2 = motor._registrar_taps_mtp3_estados([slot], 1, 4, [2], [pos_cursor])
        pos_cursor += 2
        assert pronto2 is (passo_mtp2 == 7)
    assert slot.dflash2_cooldown_mtp == 0
    assert slot.dflash2_taps_pend_n == 16
    trab.pos_atual = pos_cursor
    assert motor._preparar_repromocao_dflash2_trabalhos([trab], 1, 8) is True
    assert chamadas_prefill_df[-1] == ((16, 16), 0, 34)
    assert slot.dflash2_pos_sinc == 150
    assert slot.dflash2_sonda_ativa is True
    assert motor._total_repromocoes_dflash2 == 2

    # 4b. Segunda re-sonda de 6 passos com [3, 4, 2, 4, 4, 4] (média 3.5 >= 2.8): confirma re-promoção!
    for idx_s, ac_s in enumerate((3, 4, 2, 4, 4, 4), start=1):
        reb = motor._atualizar_histerese_dflash2_slot(slot, aceitos=ac_s)
        assert reb is False
        assert slot.dflash2_sonda_ativa is (idx_s < 6)
    assert motor._total_repromocoes_dflash2_sucesso == 1
    assert slot.dflash2_passos_slot == 6

    # 5. Regressão A5: logo após confirmar a re-sonda, um passo com `aceitos = 2` NÃO pode disparar aborto de 1 passo!
    assert motor._atualizar_histerese_dflash2_slot(slot, aceitos=2) is False
    assert slot.dflash2_rebaixado is False
    assert slot.dflash2_passos_slot == 7
    assert slot.dflash2_rebaixamentos_consecutivos == 2

    # 6. Flush explícito no encerramento de turno multi-turn com taps acumulados em MTP3.
    assert motor._registrar_taps_mtp3_estados([slot], 1, 4, [2], [150]) is True
    assert slot.dflash2_taps_pend_n == 2
    assert motor._dflash2_flush_taps_pendentes_slot(slot) is True
    assert slot.dflash2_pos_sinc == 152
    assert slot.dflash2_taps_pend_n == 0
    assert chamadas_prefill_df[-1] == ((2, 16), 0, 50)


def test_integridade_0ulp_poda2_completa_e_pertencimento_dflash2() -> None:
    """Valida `validar_residente_completo` em 100% das linhas (A7) e `vincular_tabelas_alvo` na ordem `poda2 -> tabelas` (A8).

    @return None
    @llmdoc Prova que corrupção na linha `j = 5000` (fora das 16 linhas fixas antigas `LINHAS_AMOSTRA`) é detectada
            fail-loud por `validar_residente_completo`, e que `MotorRascunhoDFlash2HIP(..., poda2_pesos=X)` rejeita com
            `ValueError` um `peso_lm_head` divergente em `vincular_tabelas_alvo` e aceita o `peso_lm_head` verdadeiro.
    """
    disp = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(20261218)

    # 1. A7: validação integral sobre (248320, 2560) BF16 detecta corrupção na linha j=5000 fora de LINHAS_AMOSTRA.
    assert 5000 not in PODA2_LINHAS_AMOSTRA
    w_full = (torch.randn((PODA2_VOCAB, PODA2_HIDDEN), device=disp, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    poda_full = gerar_poda2_flash(torch, w_full, bloco=16384)
    validar_residente_completo(torch, w_full, poda_full, bloco=16384)

    poda_corrompida = dict(poda_full)
    poda_corrompida["lm_head.poda.cota"] = poda_full["lm_head.poda.cota"].clone()
    poda_corrompida["lm_head.poda.cota"][5000] = 0.0
    with pytest.raises(ValueError, match="abaixo do limite rigoroso"):
        validar_residente_completo(torch, w_full, poda_corrompida, bloco=16384)
    del w_full, poda_full, poda_corrompida

    # 2. A8: validação de pertencimento na ordem `poda2 -> vincular_tabelas_alvo` no MotorRascunhoDFlash2HIP (H=2048).
    vocab_q4, h_q4 = 256, 2048
    w_a = (torch.randn((vocab_q4, h_q4), dtype=torch.float32) * 0.08).to(torch.bfloat16)
    w_b = (torch.randn((vocab_q4, h_q4), dtype=torch.float32) * 0.08).to(torch.bfloat16)
    poda_q4_a = _gerar_poda2_lm_head_q4(torch, w_a)

    cfg = ConfigDFlash2(
        hidden_size=h_q4,
        intermediate_size=4096,
        vocab_size=vocab_q4,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=128,
        rms_norm_eps=1e-6,
        rope_theta=10_000_000.0,
        is_causal=True,
        sliding_window=2048,
        use_sliding_window=True,
        block_size=8,
        target_layer_ids=(19,),
        mask_token_id=0,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=256,
        selector_top_k=16,
    )
    modelo_ref = ModeloRascunhoDFlash2(cfg, dispositivo="cpu")

    class _LibStubDf:
        def mk_dflash2_abi_versao(self) -> int:
            return ABI_VERSAO_DFLASH2_HIP

        def __getattr__(self, nome: str) -> Any:
            if nome.startswith("mk_dflash2_"):
                return lambda *_a: 0
            raise AttributeError(nome)

    emb = torch.zeros((vocab_q4, h_q4), dtype=torch.bfloat16)
    motor_df = MotorRascunhoDFlash2HIP.de_modelo_referencia(
        modelo_ref,
        max_vagas=1,
        lib_hip=_LibStubDf(),
        poda2_pesos=poda_q4_a,
    )
    with pytest.raises(ValueError):
        motor_df.vincular_tabelas_alvo(emb, w_b)
    motor_df.vincular_tabelas_alvo(emb, w_a)
    assert motor_df.poda2_vinculado is not None


def test_gpu_real_a1_a2_a3_a4_speculative_tree_e_dflash2() -> None:
    """Valida no silício (`speculative_tree.so` e `dflash2_draft.so`) as blindagens HIP/C++ A1, A2, A3 e A4.

    @return None
    @llmdoc Prova direta via `ctypes` nos binários compilados `gfx942`:
            - A4: `mk_lookup_compartilhado_criar(0x90000000)` rejeita overflow `int32_t` retornando `NULL`;
            - A1: `mk_gdn_arvore_m16_bf16` com `acao_dfs` inválida (`slot >= 2`) falha alto `D-R32-1` emitindo `NaN`
              em `out_gated` e `s_nos`;
            - A2: `mk_qsa_arvore_m16_bf16` esparso deduplica `top_g` repetido e ignora `g_id == max_g_valido` já coberto
              pela cauda (`0-ULP` bit-exato);
            - A3: `mk_dflash2_topk16_bf16` capturado em HIP Graph limpa `erro_out` a cada replay via `hipMemsetAsync`.
    """
    import ctypes
    import os

    env_build = os.environ.get("REDLINE_BUILD_DIR", "").strip()
    candidatos = [Path(env_build)] if env_build else [RAIZ_REPO / "build" / "gfx942", Path("/opt/redline/build" / Path("gfx942"))]
    build_dir = candidatos[0]
    for cand in candidatos:
        if (cand / "speculative_tree.so").is_file() and (cand / "dflash2_draft.so").is_file():
            build_dir = cand
            break
    so_spec = build_dir / "speculative_tree.so"
    so_df = build_dir / "dflash2_draft.so"
    if not (so_spec.is_file() and so_df.is_file()):
        pytest.skip(f"Binários speculative_tree.so/dflash2_draft.so ausentes em {build_dir}")

    lib_spec = ctypes.CDLL(str(so_spec))
    lib_spec.mk_lookup_compartilhado_criar.argtypes = [ctypes.c_uint32]
    lib_spec.mk_lookup_compartilhado_criar.restype = ctypes.c_void_p
    lib_spec.mk_lookup_compartilhado_destruir.argtypes = [ctypes.c_void_p]
    lib_spec.mk_lookup_compartilhado_destruir.restype = None

    # A4: teto seguro kAnelMaxTokens < INT32_MAX / 2.
    assert lib_spec.mk_lookup_compartilhado_criar(0x90000000) is None
    h_ok = lib_spec.mk_lookup_compartilhado_criar(1024)
    assert h_ok is not None and int(h_ok) != 0
    lib_spec.mk_lookup_compartilhado_destruir(h_ok)

    if not torch.cuda.is_available():
        pytest.skip("GPU ROCm indisponível para a parte GPU de A1/A2/A3")

    dev = torch.device("cuda:0")
    stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
    u64 = ctypes.c_uint64
    i32 = ctypes.c_int32
    i64 = ctypes.c_int64
    vp = ctypes.c_void_p

    # A1: validação in-kernel D-R32-1 de ordem_dfs/acao_dfs em mk_gdn_arvore_m16_bf16.
    lib_spec.mk_gdn_arvore_m16_bf16.argtypes = [u64] * 11 + [i32, i32, vp]
    lib_spec.mk_gdn_arvore_m16_bf16.restype = i32
    n_nos, hv = 2, 32
    conv_out = torch.zeros((n_nos, 16384), dtype=torch.bfloat16, device=dev)
    qkvzba = torch.zeros((n_nos, 16384), dtype=torch.bfloat16, device=dev)
    a_log = torch.zeros((hv,), dtype=torch.bfloat16, device=dev)
    dt_bias = torch.zeros((hv,), dtype=torch.bfloat16, device=dev)
    w_norm = torch.ones((128,), dtype=torch.bfloat16, device=dev)
    s_in = torch.zeros((hv, 128, 128), dtype=torch.float32, device=dev)
    s_pilha = torch.zeros((2, hv, 128, 128), dtype=torch.float32, device=dev)
    s_nos = torch.zeros((n_nos, hv, 128, 128), dtype=torch.float32, device=dev)
    out_gated = torch.zeros((n_nos, hv, 128), dtype=torch.bfloat16, device=dev)

    ordem_ok = torch.tensor([0, 1], dtype=torch.uint8, device=dev)
    # PUSH para slot=2 inválido (`sai=1` nos bits 4..5, `slot_sai=2` nos bits 6..7 -> 0x90).
    acao_invalida = torch.tensor([0x90, 0x00], dtype=torch.uint8, device=dev)
    rc_inv = lib_spec.mk_gdn_arvore_m16_bf16(
        conv_out.data_ptr(), qkvzba.data_ptr(), a_log.data_ptr(), dt_bias.data_ptr(), w_norm.data_ptr(),
        s_in.data_ptr(), s_pilha.data_ptr(), s_nos.data_ptr(), out_gated.data_ptr(),
        ordem_ok.data_ptr(), acao_invalida.data_ptr(), n_nos, hv, stream_ptr,
    )
    torch.cuda.synchronize(dev)
    assert rc_inv == 0
    assert bool(torch.isnan(out_gated).all().item()) is True
    assert bool(torch.isnan(s_nos).all().item()) is True

    acao_ok = torch.tensor([0x00, 0x00], dtype=torch.uint8, device=dev)
    rc_ok = lib_spec.mk_gdn_arvore_m16_bf16(
        conv_out.data_ptr(), qkvzba.data_ptr(), a_log.data_ptr(), dt_bias.data_ptr(), w_norm.data_ptr(),
        s_in.data_ptr(), s_pilha.data_ptr(), s_nos.data_ptr(), out_gated.data_ptr(),
        ordem_ok.data_ptr(), acao_ok.data_ptr(), n_nos, hv, stream_ptr,
    )
    torch.cuda.synchronize(dev)
    assert rc_ok == 0
    assert bool(torch.isfinite(out_gated).all().item()) is True
    assert bool(torch.isfinite(s_nos).all().item()) is True

    # A2: deduplicação de top_g em mk_qsa_arvore_m16_bf16 esparso (0-ULP vs top_g sem duplicatas).
    lib_spec.mk_qsa_arvore_m16_bf16.argtypes = [u64] * 9 + [i32, i32, i32, i32, i64, vp]
    lib_spec.mk_qsa_arvore_m16_bf16.restype = i32
    torch.manual_seed(20261218)
    hq = 16
    pos_raiz = 34  # max_g_valido = 8, cauda_len = 2
    q_arv = (torch.randn((n_nos, hq, 256), device=dev) * 0.2).to(torch.bfloat16)
    k_arv = (torch.randn((n_nos, 2, 256), device=dev) * 0.2).to(torch.bfloat16)
    v_arv = (torch.randn((n_nos, 2, 256), device=dev) * 0.2).to(torch.bfloat16)
    anc_mask = torch.tensor([0x0001, 0x0003], dtype=torch.int16, device=dev)
    k_cache = (torch.randn((64, 2, 256), device=dev) * 0.2).to(torch.bfloat16)
    v_cache = (torch.randn((64, 2, 256), device=dev) * 0.2).to(torch.bfloat16)
    top_g_dup = torch.tensor([[3, 1, 3, 8, 1, 5], [2, 2, 4, 8, 4, -1]], dtype=torch.int64, device=dev)
    top_g_limpo = torch.tensor([[3, 1, 5, -1, -1, -1], [2, 4, -1, -1, -1, -1]], dtype=torch.int64, device=dev)
    out_dup = torch.empty((n_nos, hq, 256), dtype=torch.bfloat16, device=dev)
    out_limpo = torch.empty((n_nos, hq, 256), dtype=torch.bfloat16, device=dev)

    assert lib_spec.mk_qsa_arvore_m16_bf16(
        q_arv.data_ptr(), k_arv.data_ptr(), v_arv.data_ptr(), anc_mask.data_ptr(),
        k_cache.data_ptr(), v_cache.data_ptr(), 0, top_g_dup.data_ptr(), out_dup.data_ptr(),
        n_nos, pos_raiz, 6, hq, 0, stream_ptr,
    ) == 0
    assert lib_spec.mk_qsa_arvore_m16_bf16(
        q_arv.data_ptr(), k_arv.data_ptr(), v_arv.data_ptr(), anc_mask.data_ptr(),
        k_cache.data_ptr(), v_cache.data_ptr(), 0, top_g_limpo.data_ptr(), out_limpo.data_ptr(),
        n_nos, pos_raiz, 6, hq, 0, stream_ptr,
    ) == 0
    torch.cuda.synchronize(dev)
    assert torch.equal(out_dup.view(torch.int16), out_limpo.view(torch.int16))

    # A3: mk_dflash2_topk16_bf16 zera erro_out a cada replay de HIP Graph via nó hipMemsetAsync.
    lib_df = mod_df.configurar_assinaturas_dflash2_hip(ctypes.CDLL(str(so_df)))
    logits_g = torch.linspace(-2.0, 2.0, 128, dtype=torch.float32, device=dev).view(2, 64).to(torch.bfloat16).contiguous()
    cand_ids_g = torch.zeros((2, 16), dtype=torch.int32, device=dev)
    cand_vals_g = torch.zeros((2, 16), dtype=torch.float32, device=dev)
    erro_g = torch.zeros((1,), dtype=torch.int32, device=dev)

    s_cap = torch.cuda.Stream(device=dev)
    s_cap.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s_cap):
        assert lib_df.mk_dflash2_topk16_bf16(
            ctypes.c_void_p(logits_g.data_ptr()),
            ctypes.c_void_p(cand_ids_g.data_ptr()),
            ctypes.c_void_p(cand_vals_g.data_ptr()),
            ctypes.c_void_p(erro_g.data_ptr()),
            2, 64, ctypes.c_void_p(int(s_cap.cuda_stream)),
        ) == 0
    s_cap.synchronize()

    grafo = torch.cuda.CUDAGraph()
    with torch.cuda.graph(grafo, stream=s_cap):
        assert lib_df.mk_dflash2_topk16_bf16(
            ctypes.c_void_p(logits_g.data_ptr()),
            ctypes.c_void_p(cand_ids_g.data_ptr()),
            ctypes.c_void_p(cand_vals_g.data_ptr()),
            ctypes.c_void_p(erro_g.data_ptr()),
            2, 64, ctypes.c_void_p(int(s_cap.cuda_stream)),
        ) == 0

    # Replay 1 com NaN -> erro_g == 1 (ordenando escrita da stream padrão antes do replay em s_cap, A20).
    logits_g[0, 7] = float("nan")
    s_cap.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s_cap):
        grafo.replay()
    s_cap.synchronize()
    assert int(erro_g.item()) == 1

    # Replay 2 com valores finitos (sem zerar erro_g no host) -> erro_g volta a 0!
    logits_g[0, 7] = 1.25
    s_cap.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s_cap):
        grafo.replay()
    s_cap.synchronize()
    assert int(erro_g.item()) == 0

    # A6 (revisão consolidada): consultar_contexto_k NÃO aplica extensão periódica falsa quando o match termina em L-1.
    p_i32 = ctypes.POINTER(ctypes.c_int32)
    lib_spec.mk_lookup_compartilhado_adicionar_lote.argtypes = [vp, p_i32, i32]
    lib_spec.mk_lookup_compartilhado_adicionar_lote.restype = i32
    lib_spec.mk_lookup_compartilhado_consultar_contexto_k.argtypes = [vp, p_i32, i32, i32, i32, i32, p_i32, p_i32]
    lib_spec.mk_lookup_compartilhado_consultar_contexto_k.restype = i32
    h_anel = lib_spec.mk_lookup_compartilhado_criar(1024)
    assert h_anel
    try:
        seq_anel = (ctypes.c_int32 * 5)(10, 20, 30, 40, 50)
        assert lib_spec.mk_lookup_compartilhado_adicionar_lote(h_anel, seq_anel, 5) == 0
        # Contexto externo [30, 40, 50] casa apenas no fim do anel (pos = L - 1 = 4, sem continuação real no anel).
        ctx_cauda = (ctypes.c_int32 * 3)(30, 40, 50)
        out_props = (ctypes.c_int32 * 4)()
        out_ng = ctypes.c_int32(0)
        qtd_cauda = lib_spec.mk_lookup_compartilhado_consultar_contexto_k(
            h_anel, ctx_cauda, 3, 4, 3, 8, out_props, ctypes.byref(out_ng)
        )
        assert qtd_cauda == 0
        # Já contexto externo [10, 20, 30] casa em pos = 2 com continuação real [40, 50] para k_desejado = 2.
        ctx_meio = (ctypes.c_int32 * 3)(10, 20, 30)
        qtd_meio = lib_spec.mk_lookup_compartilhado_consultar_contexto_k(
            h_anel, ctx_meio, 3, 2, 3, 8, out_props, ctypes.byref(out_ng)
        )
        assert qtd_meio == 2
        assert [out_props[0], out_props[1]] == [40, 50]
    finally:
        lib_spec.mk_lookup_compartilhado_destruir(h_anel)

    # A3 (revisão consolidada): paridade 0-ULP bit-exata entre mk_gdn_passo_t8_bf16_q4 (speculative_tree.so)
    # e mk_gdn_passo_t_bf16_q4 (prefill.so) para o mesmo estado e L = 4.
    so_pf = so_spec.parent / "prefill.so"
    if so_pf.is_file():
        lib_pf = ctypes.CDLL(str(so_pf))
        sig_gdn_t = [u64] * 8 + [i32, vp]
        lib_spec.mk_gdn_passo_t8_bf16_q4.argtypes = sig_gdn_t
        lib_spec.mk_gdn_passo_t8_bf16_q4.restype = i32
        lib_pf.mk_gdn_passo_t_bf16_q4.argtypes = sig_gdn_t
        lib_pf.mk_gdn_passo_t_bf16_q4.restype = i32
        torch.manual_seed(20261219)
        l_gdn = 4
        conv_g = (torch.randn((l_gdn, 16384), device=dev) * 0.3).to(torch.bfloat16).contiguous()
        qkvz_g = (torch.randn((l_gdn, 16384), device=dev) * 0.6).to(torch.bfloat16).contiguous()
        alog_g = (torch.randn((32,), device=dev) * 0.1).to(torch.bfloat16).contiguous()
        dtb_g = (torch.randn((32,), device=dev) * 0.1).to(torch.bfloat16).contiguous()
        wn_g = (torch.ones((128,), device=dev) * 0.9).to(torch.bfloat16).contiguous()
        s_a = (torch.randn((32, 128, 128), device=dev) * 0.05).contiguous()
        s_b = s_a.clone()
        out_t8 = torch.empty((l_gdn, 32, 128), dtype=torch.bfloat16, device=dev)
        out_t4 = torch.empty((l_gdn, 32, 128), dtype=torch.bfloat16, device=dev)
        assert lib_spec.mk_gdn_passo_t8_bf16_q4(
            conv_g.data_ptr(), qkvz_g.data_ptr(), alog_g.data_ptr(), dtb_g.data_ptr(), wn_g.data_ptr(),
            s_a.data_ptr(), 0, out_t8.data_ptr(), l_gdn, stream_ptr,
        ) == 0
        assert lib_pf.mk_gdn_passo_t_bf16_q4(
            conv_g.data_ptr(), qkvz_g.data_ptr(), alog_g.data_ptr(), dtb_g.data_ptr(), wn_g.data_ptr(),
            s_b.data_ptr(), 0, out_t4.data_ptr(), l_gdn, stream_ptr,
        ) == 0
        torch.cuda.synchronize(dev)
        assert torch.equal(out_t8.view(torch.int16), out_t4.view(torch.int16))
        assert torch.equal(s_a.view(torch.int32), s_b.view(torch.int32))

    # A2 / A28 (revisão consolidada): quando o token residual sorteado é legítimo e coincide com `tok_fallback`
    # (`tok_bonus`, `v = 5`) havendo outro token empatado `v' = 37 > v` no mesmo balde BF16 `ord_res`, a Fase 3
    # preserva `v = 5` (sentinela `*s_tok_out = -1`) sem sobrescrevê-lo por `v' = 37`.
    cfg_a28 = mod_df.ConfigDFlash2(
        hidden_size=256,
        intermediate_size=512,
        vocab_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=128,
        rms_norm_eps=1e-6,
        rope_theta=10_000_000.0,
        is_causal=True,
        sliding_window=16,
        use_sliding_window=True,
        block_size=4,
        target_layer_ids=(19,),
        mask_token_id=63,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=256,
        selector_top_k=16,
        dtype_nome="bfloat16",
        layer_types=("sliding_attention",),
    )
    modelo_a28 = mod_df.ModeloRascunhoDFlash2(cfg_a28).to(device=dev, dtype=torch.bfloat16)
    emb_a28 = torch.zeros((64, 256), device=dev, dtype=torch.bfloat16)
    lm_a28 = torch.zeros((64, 256), device=dev, dtype=torch.bfloat16)
    motor_a28 = mod_df.MotorRascunhoDFlash2HIP.de_modelo_referencia(
        modelo_a28,
        max_vagas=2,
        dispositivo=str(dev),
        peso_embed_tokens=emb_a28,
        peso_lm_head=lm_a28,
    )
    logits_tie = torch.full((1, 4, 64), -30.0, device=dev, dtype=torch.bfloat16)
    logits_tie[:, :, 5] = 4.0
    logits_tie[:, :, 37] = 4.0
    ids_draft_tie = torch.tensor([[0, 10, 10, 10]], device=dev, dtype=torch.int32)
    cands_tie = torch.zeros((1, 3, 16), device=dev, dtype=torch.int32)
    cands_tie[:, :, 0] = 10
    q_tie = torch.zeros((1, 3, 16), device=dev, dtype=torch.float32)
    q_tie[:, :, 0] = 1.0
    temps_tie = torch.ones((1,), device=dev, dtype=torch.float32)
    gmask_tie = torch.zeros((1,), device=dev, dtype=torch.int32)
    top_p_tie = torch.ones((1,), device=dev, dtype=torch.float32)
    top_k_tie = torch.zeros((1,), device=dev, dtype=torch.int32)
    min_p_tie = torch.zeros((1,), device=dev, dtype=torch.float32)

    res_u01 = motor_a28.verificar_bloco_hip(
        logits_tie,
        ids_bloco_draft=ids_draft_tie,
        cand_ids_draft=cands_tie,
        q_probs_draft=q_tie,
        temps_dev=temps_tie,
        greedy_mask_dev=gmask_tie,
        top_p_dev=top_p_tie,
        top_k_dev=top_k_tie,
        min_p_dev=min_p_tie,
        uniforms_verif_dev=torch.full((1, 8), 0.1, device=dev, dtype=torch.float32),
        modo_verif=1,
    )
    torch.cuda.synchronize(dev)
    assert int(res_u01.erro_verif.item()) == 0
    assert int(res_u01.num_aceitos[0].item()) == 1
    assert int(res_u01.tokens_aceitos[0, 0].item()) == 5

    res_u08 = motor_a28.verificar_bloco_hip(
        logits_tie,
        ids_bloco_draft=ids_draft_tie,
        cand_ids_draft=cands_tie,
        q_probs_draft=q_tie,
        temps_dev=temps_tie,
        greedy_mask_dev=gmask_tie,
        top_p_dev=top_p_tie,
        top_k_dev=top_k_tie,
        min_p_dev=min_p_tie,
        uniforms_verif_dev=torch.full((1, 8), 0.8, device=dev, dtype=torch.float32),
        modo_verif=1,
    )
    torch.cuda.synchronize(dev)
    assert int(res_u08.erro_verif.item()) == 0
    assert int(res_u08.num_aceitos[0].item()) == 1
    assert int(res_u08.tokens_aceitos[0, 0].item()) == 37
