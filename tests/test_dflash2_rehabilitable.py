"""Testes CPU da re-habilitação contínua e histerese adaptativa de DFlash2 no Flash-Next (`B=1..2`, backoff `24->48->96`).

Cobertura sem GPU (`CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`):
1. Parsers fail-loud `DFLASH2_REHABILITAR_COOLDOWN_BASE` (padrão `24`, `0` desativa),
   `DFLASH2_REHABILITAR_COOLDOWN_MAX` (padrão `0` auto = `4*base`), `DFLASH2_REHABILITAR_SONDA_PASSOS` (padrão `6`),
   `DFLASH2_RAZAO_MTP3` (padrão `1.15`, `0` estático legado) e `DFLASH2_AL_PISO_RELATIVO` (padrão `2.25`).
2. Captura de taps `hc_mean` em MTP3 estritamente restrita a `B <= FLASH_DFLASH2_MAX_B` (`B=1..2`),
   provando retorno `None` (zero kernels extras / 0% overhead) em `B=3..8` e com `cooldown_base=0`.
3. Ciclo completo `DFlash2 -> rebaixamento -> acúmulo FIFO de taps -> pausa 1 passo de overlap ->
   micro-prefill atualizar_contexto_prefill -> sonda sem viés`:
   - Override `cooldown_base=48`: backoff exponencial exato `48 -> 96 -> 192 -> 192`.
   - Padrão `cooldown_base=24`, `sonda=6` em `T=1.0`: backoff exponencial exato `24 -> 48 -> 96 -> 96`.
   - Histerese relativa em `T=1.0`: mantém DFlash2 com `MTP3 AL=2.0` e `DFlash2 AL=2.5`, rebaixa ruído puro `AL=1.7`
     e re-promove na transição `<thinking> -> código` (`AL=3.4`).
   - Compatibilidade com `DFLASH2_REHABILITAR_COOLDOWN_BASE=0`, `FLASH_DFLASH2_AL_MIN=0` e `DFLASH2_RAZAO_MTP3=0`.
4. Auto-flush contíguo quando os taps pendentes atingem `DFLASH2_TAPS_PEND_CAP_PADRAO`.
5. Lote misto `B=2` (vaga 0 não rebaixada + vaga 1 rebaixada) retomando DFlash2 imediatamente para vaga 0
   assim que a vaga 1 encerra.
6. Invariantes fail-safe (`B >= 3`, descompasso `pos_sinc + pend != pos_ant`, telemetria `_metricas_cache_radix`).

@package tests.test_dflash2_rehabilitavel_mi300
@llmdoc Suite determinística CPU validando re-sincronização contínua de taps e histerese adaptativa reversível do DFlash2.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from redline.engine.flash_next_engine import (
    DFLASH2_AL_PISO_RELATIVO_PADRAO,
    DFLASH2_HISTERESE_TEMP_CONFIRM_PASSOS,
    DFLASH2_MIN_NOVOS_REATIVAR_PADRAO,
    DFLASH2_MTP3_EMA_INICIAL,
    DFLASH2_RAZAO_MTP3_PADRAO,
    DFLASH2_REHABILITAR_COOLDOWN_BASE_PADRAO,
    DFLASH2_REHABILITAR_COOLDOWN_MAX_PADRAO,
    DFLASH2_REHABILITAR_SONDA_PASSOS_PADRAO,
    DFLASH2_TAPS_PEND_CAP_PADRAO,
    T_PASSO_LOOKUP_T8,
    T_PASSO_MTP,
    EstadoSlotMI300,
    MotorStandaloneMI300,
    _ler_dflash2_al_piso_relativo,
    _ler_dflash2_min_novos_reativar,
    _ler_dflash2_razao_mtp3,
    _ler_dflash2_rehabilitar_cooldown_base,
    _ler_dflash2_rehabilitar_cooldown_max,
    _ler_dflash2_rehabilitar_sonda_passos,
)


class _MotorDFlash2StubRehab:
    """Stub CPU leve de `MotorRascunhoDFlash2HIP` para validar re-sync de taps sem GPU.

    @llmdoc Registra todas as chamadas de `atualizar_contexto_prefill` com cópia dos tensores recebidos
            para validar ordem, posições contíguas e integridade bit a bit dos taps acumulados.
    """

    def __init__(self, dim_ctx: int = 32, max_vagas: int = 8, janela_swa: int = 2048) -> None:
        """Inicializa o stub com dimensões reduzidas para execução instantânea em CPU.

        @param dim_ctx Largura `5 * H` dos taps concatenados.
        @param max_vagas Número máximo de vagas do pool circular.
        @param janela_swa Tamanho da janela circular SWA.
        @return None
        @llmdoc Mantém histórico completo de chamadas de prefill e reinicializações de vaga.
        """
        self.dim_ctx = int(dim_ctx)
        self.max_vagas = int(max_vagas)
        self.janela_swa = int(janela_swa)
        self.dispositivo = torch.device("cpu")
        self.dtype = torch.bfloat16
        self.chamadas_prefill: list[tuple[int, int, torch.Tensor]] = []
        self.vagas_reiniciadas: list[int] = []
        self._tamanhos_logicos: list[int] = [0] * self.max_vagas

    def atualizar_contexto_prefill(
        self,
        taps_cat: torch.Tensor,
        slot_id: int,
        pos_inicial: int = 0,
    ) -> int:
        """Registra a projeção de micro-prefill com cópia independente de `taps_cat`.

        @param taps_cat Tensor `[N, dim_ctx]` de taps acumulados.
        @param slot_id Índice da vaga destino.
        @param pos_inicial Posição lógica inicial do lote de taps.
        @return Quantidade `N` de tokens processados.
        @llmdoc Espelha o contrato de `MotorRascunhoDFlash2HIP.atualizar_contexto_prefill`.
        """
        self.chamadas_prefill.append((int(slot_id), int(pos_inicial), taps_cat.detach().clone()))
        return int(taps_cat.shape[0])

    def reiniciar_vaga(self, slot_id: int, *, zerar_memoria: bool = False) -> None:
        """Registra reinicialização fail-safe de uma vaga do cache circular DFlash2.

        @param slot_id Índice da vaga reinicializada.
        @param zerar_memoria Flag ignorada no stub CPU.
        @return None
        @llmdoc Permite verificar que invalidações chamam `reiniciar_vaga` no slot esperado.
        """
        _ = zerar_memoria
        self.vagas_reiniciadas.append(int(slot_id))


def _criar_motor_rehab(
    *,
    max_b: int = 2,
    al_min: float = 3.3,
    razao_mtp3: float = DFLASH2_RAZAO_MTP3_PADRAO,
    al_piso_relativo: float = DFLASH2_AL_PISO_RELATIVO_PADRAO,
    passos_min: int = 8,
    cooldown_base: int = DFLASH2_REHABILITAR_COOLDOWN_BASE_PADRAO,
    cooldown_max: int = 0,
    sonda_passos: int = DFLASH2_REHABILITAR_SONDA_PASSOS_PADRAO,
    dim_ctx: int = 32,
) -> tuple[MotorStandaloneMI300, _MotorDFlash2StubRehab]:
    """Constrói instância leve de `MotorStandaloneMI300` em CPU configurada para testes de re-habilitação.

    @param max_b Limite `FLASH_DFLASH2_MAX_B`.
    @param al_min Limiar `FLASH_DFLASH2_AL_MIN`.
    @param razao_mtp3 Fator relativo `DFLASH2_RAZAO_MTP3`.
    @param al_piso_relativo Piso mínimo relativo `DFLASH2_AL_PISO_RELATIVO`.
    @param passos_min Janela inicial `DFLASH2_HISTERESE_PASSOS_MIN`.
    @param cooldown_base Cooldown inicial `DFLASH2_REHABILITAR_COOLDOWN_BASE`.
    @param cooldown_max Teto de cooldown `DFLASH2_REHABILITAR_COOLDOWN_MAX` (`0` = auto `4 * cooldown_base`).
    @param sonda_passos Janela de sonda `DFLASH2_REHABILITAR_SONDA_PASSOS`.
    @param dim_ctx Dimensão sintética dos taps concatenados.
    @return Tupla `(motor, stub_dflash2)`.
    @llmdoc Evita inicialização de GPU/pesos usando `__new__` e buffers CPU compatíveis com os helpers reais.
    """
    motor = MotorStandaloneMI300.__new__(MotorStandaloneMI300)
    stub = _MotorDFlash2StubRehab(dim_ctx=dim_ctx)
    motor.torch = torch
    motor.vagas = 8
    motor.contexto_max = 262144
    motor._usar_dflash2 = True
    motor._dflash2_motor = stub
    motor._dflash2_max_b = int(max_b)
    motor._dflash2_al_min = float(al_min)
    motor._dflash2_razao_mtp3 = float(razao_mtp3)
    motor._dflash2_al_piso_relativo = float(al_piso_relativo)
    motor._dflash2_histerese_passos_min = int(passos_min)
    motor._dflash2_rehabilitar_cooldown_base = int(cooldown_base)
    motor._dflash2_rehabilitar_cooldown_max = int(cooldown_max)
    motor._dflash2_rehabilitar_sonda_passos = int(sonda_passos)
    motor._dflash2_min_novos_reativar = DFLASH2_MIN_NOVOS_REATIVAR_PADRAO
    motor._dflash2_mtp3_ema_temp = DFLASH2_MTP3_EMA_INICIAL
    motor._dflash2_mtp3_obs_temp = 0
    motor._dflash2_taps_pend_slots = {}
    motor._dflash2_staging = {}
    motor._dflash2_verificador = "bloco"
    motor._dflash2_camadas = (5, 15, 25, 35, 45)
    motor._usar_hipgraph_flash = True
    motor._lib_flash_decode = object()
    motor._flash_gdn_replay = True
    motor._buf_dflash2_taps_alvo = torch.zeros((32, dim_ctx), dtype=torch.bfloat16)
    motor._buf_dflash2_pos_atual = torch.zeros((8,), dtype=torch.int32)
    motor._hg_bufs = {
        "dflash2_taps_alvo": motor._buf_dflash2_taps_alvo,
        "dflash2_pos_atual": motor._buf_dflash2_pos_atual,
    }
    motor._total_passos_mtp = 0
    motor._total_tokens_aceitos_mtp = 0
    motor._total_passos_dflash2 = 0
    motor._total_tokens_aceitos_dflash2 = 0
    motor._total_passos_dflash2_rebaixado_histerese = 0
    motor._total_slots_dflash2_rebaixados_histerese = 0
    motor._total_repromocoes_dflash2 = 0
    motor._total_repromocoes_dflash2_sucesso = 0
    motor._total_taps_ressinc_dflash2 = 0
    motor._total_rewinds_dflash2 = 0
    motor._total_reativacoes_curtas_dflash2 = 0
    motor._passos_overlap_dflash2 = 0
    motor._total_lookup_hits = 0
    motor._total_prefix_hits = 0
    motor._total_requisicoes = 0
    motor._em_curso_gpu = 0
    motor._buckets = (1, 2, 4, 8)
    motor._passos_por_bucket = {}
    motor._slots = []
    motor._alocador_qsa = SimpleNamespace(paginas_usadas=0, paginas_livres=16, total_paginas=16)
    motor.tabela_ple = SimpleNamespace(total_bytes=0)
    return motor, stub


def _criar_slot_e_trabalho(
    slot_id: int,
    pos_atual: int,
    *,
    temperatura: float = 0.0,
) -> tuple[EstadoSlotMI300, Any]:
    """Cria um par `(EstadoSlotMI300, trabalho_stub)` sincronizado em `pos_atual` para testes CPU.

    @param slot_id Índice da vaga (`0..7`).
    @param pos_atual Posição lógica inicial sincronizada no DFlash2.
    @param temperatura Temperatura de amostragem do trabalho (`0.0` greedy, `> 0.0` sampling).
    @return Tupla `(estado, trab)`.
    @llmdoc Simula o estado logo após prefill com DFlash2 válido e sincronizado.
    """
    st = EstadoSlotMI300(slot_id=int(slot_id))
    st.dflash2_valido = True
    st.dflash2_pos_sinc = int(pos_atual)
    st.draft_pos_sinc = int(pos_atual)
    trab = SimpleNamespace(
        estado=st,
        pos_atual=int(pos_atual),
        temperatura=float(temperatura),
        dflash2_bloco_ids=[1, 2, 3, 4, 5, 6, 7, 8],
        dflash2_cand_ids=None,
        dflash2_q_probs=None,
    )
    return st, trab


def test_parsers_rehabilitar_dflash2_fail_loud() -> None:
    """Valida valores padrão e rejeição fail-loud dos parsers de cooldown, sonda e adaptação relativa ao MTP3.

    @return None
    @llmdoc Garante padrões `24`/`0(auto=96)`/`6`/`1.15`/`2.25`, aceite de `0` e `ValueError` para valores inválidos.
    """
    assert _ler_dflash2_rehabilitar_cooldown_base("") == DFLASH2_REHABILITAR_COOLDOWN_BASE_PADRAO == 24
    assert _ler_dflash2_rehabilitar_cooldown_base("0") == 0
    assert _ler_dflash2_rehabilitar_cooldown_base("96") == 96
    with pytest.raises(ValueError):
        _ler_dflash2_rehabilitar_cooldown_base("-1")
    with pytest.raises(ValueError):
        _ler_dflash2_rehabilitar_cooldown_base("abc")

    assert _ler_dflash2_rehabilitar_cooldown_max("") == 0
    assert _ler_dflash2_rehabilitar_cooldown_max("96") == 96
    with pytest.raises(ValueError):
        _ler_dflash2_rehabilitar_cooldown_max("-1")
    with pytest.raises(ValueError):
        _ler_dflash2_rehabilitar_cooldown_max("abc")

    assert _ler_dflash2_rehabilitar_sonda_passos("") == DFLASH2_REHABILITAR_SONDA_PASSOS_PADRAO == 6
    assert _ler_dflash2_rehabilitar_sonda_passos("4") == 4
    with pytest.raises(ValueError):
        _ler_dflash2_rehabilitar_sonda_passos("0")
    with pytest.raises(ValueError):
        _ler_dflash2_rehabilitar_sonda_passos("xyz")

    assert _ler_dflash2_razao_mtp3("") == pytest.approx(DFLASH2_RAZAO_MTP3_PADRAO) == pytest.approx(1.15)
    assert _ler_dflash2_razao_mtp3("0") == 0.0
    assert _ler_dflash2_razao_mtp3("1.25") == pytest.approx(1.25)
    for inv_r in ("-0.1", "4.5", "nan", "inf", "abc"):
        with pytest.raises(ValueError):
            _ler_dflash2_razao_mtp3(inv_r)

    assert _ler_dflash2_al_piso_relativo("") == pytest.approx(DFLASH2_AL_PISO_RELATIVO_PADRAO) == pytest.approx(2.25)
    assert _ler_dflash2_al_piso_relativo("0") == 0.0
    assert _ler_dflash2_al_piso_relativo("2.4") == pytest.approx(2.4)
    for inv_p in ("-0.1", "8.5", "nan", "inf", "xyz"):
        with pytest.raises(ValueError):
            _ler_dflash2_al_piso_relativo(inv_p)


def test_taps_mtp3_ativo_apenas_em_b1_b2_zero_overhead_b3_b8() -> None:
    """Comprova que `_taps_dest_mtp3_se_ativo` retorna slice só em `B<=2` e `None` em `B=3..8` ou desativado.

    @return None
    @llmdoc Prova estrutural de 0 kernels extras e 0% overhead nos grafos HIP de `B=3..8`.
    """
    motor, _ = _criar_motor_rehab(max_b=2, al_min=3.3, cooldown_base=48)
    for b_ok in (1, 2):
        taps = motor._taps_dest_mtp3_se_ativo(b_ok, T_PASSO_MTP, motor._hg_bufs)
        assert taps is not None
        assert tuple(taps.shape) == (b_ok * T_PASSO_MTP, 32)
    for b_alto in (3, 4, 5, 6, 7, 8):
        assert motor._taps_dest_mtp3_se_ativo(b_alto, T_PASSO_MTP, motor._hg_bufs) is None

    motor._dflash2_rehabilitar_cooldown_base = 0
    assert motor._taps_dest_mtp3_se_ativo(1, T_PASSO_MTP, motor._hg_bufs) is None
    assert motor._taps_dest_mtp3_se_ativo(2, T_PASSO_MTP, motor._hg_bufs) is None

    motor._dflash2_rehabilitar_cooldown_base = 48
    motor._dflash2_al_min = 0.0
    assert motor._taps_dest_mtp3_se_ativo(1, T_PASSO_MTP, motor._hg_bufs) is None


def test_ciclo_completo_backoff_exponencial_48_96_192_e_ressinc_exata() -> None:
    """Valida backoff exponencial exato `48 -> 96 -> 192 -> 192`, pausa de overlap e cópia exata dos taps.

    @return None
    @llmdoc Simula prosa contínua provocando 4 rebaixamentos consecutivos e checa bit a bit os taps
            enviados a `atualizar_contexto_prefill` e a sequência de cooldowns.
    """
    motor, stub = _criar_motor_rehab(max_b=2, al_min=3.3, passos_min=8, cooldown_base=48, sonda_passos=4)
    st, trab = _criar_slot_e_trabalho(slot_id=0, pos_atual=100)

    # 8 passos iniciais com AL baixo (2) -> rebaixa no 8º passo com cooldown=48.
    rebaixou = False
    for _ in range(8):
        rebaixou = motor._atualizar_histerese_dflash2_slot(st, aceitos=2)
    assert rebaixou is True
    assert st.dflash2_rebaixado is True
    assert st.dflash2_rebaixamentos_consecutivos == 1
    assert st.dflash2_cooldown_mtp == 48

    # Executa 48 passos MTP3 em B=1 acumulando taps distintos e conferindo pausa de overlap só no 48º passo.
    esperados: list[torch.Tensor] = []
    pos_ini_mtp = trab.pos_atual
    for passo_idx in range(48):
        ac = 2 if (passo_idx % 2 == 0) else 3
        bloco = torch.full((ac, 32), float(passo_idx + 1), dtype=torch.bfloat16)
        motor._hg_bufs["dflash2_taps_alvo"][:ac].copy_(bloco)
        esperados.append(bloco)
        pausar_ov = motor._registrar_taps_mtp3_para_dflash2([trab], 1, T_PASSO_MTP, [ac], [trab.pos_atual])
        trab.pos_atual += ac
        if passo_idx < 47:
            assert pausar_ov is False
        else:
            assert pausar_ov is True

    assert st.dflash2_cooldown_mtp == 0
    total_toks_mtp = sum(int(x.shape[0]) for x in esperados)
    assert st.dflash2_taps_pend_n == total_toks_mtp

    # Re-promoção atomicamente faz micro-prefill dos taps acumulados e ativa sonda de 4 passos.
    assert motor._preparar_repromocao_dflash2_trabalhos([trab], 1, T_PASSO_LOOKUP_T8) is True
    assert len(stub.chamadas_prefill) == 1
    s_id_pf, pos_pf, tens_pf = stub.chamadas_prefill[0]
    assert s_id_pf == 0
    assert pos_pf == pos_ini_mtp
    assert torch.equal(tens_pf, torch.cat(esperados, dim=0))
    assert st.dflash2_pos_sinc == trab.pos_atual
    assert st.dflash2_taps_pend_n == 0
    assert st.dflash2_rebaixado is False
    assert st.dflash2_sonda_ativa is True
    assert trab.dflash2_bloco_ids == []
    assert motor._total_repromocoes_dflash2 == 1
    assert motor._total_taps_ressinc_dflash2 == total_toks_mtp

    # Sonda 1 falha (4 passos com AL=2 -> média 2.0 < 3.3) -> 2º rebaixamento com cooldown=96!
    for idx_s in range(4):
        reb_s = motor._atualizar_histerese_dflash2_slot(st, aceitos=2)
        assert reb_s is (idx_s == 3)
    assert st.dflash2_rebaixado is True
    assert st.dflash2_sonda_ativa is False
    assert st.dflash2_rebaixamentos_consecutivos == 2
    assert st.dflash2_cooldown_mtp == 96

    # Simula 2ª sonda falhando -> 3º rebaixamento com cooldown=192!
    st.dflash2_cooldown_mtp = 0
    assert motor._preparar_repromocao_dflash2_trabalhos([trab], 1, T_PASSO_LOOKUP_T8) is True
    for _ in range(4):
        motor._atualizar_histerese_dflash2_slot(st, aceitos=2)
    assert st.dflash2_rebaixado is True
    assert st.dflash2_rebaixamentos_consecutivos == 3
    assert st.dflash2_cooldown_mtp == 192

    # Simula 3ª sonda falhando -> permanece no teto automático `4 * cooldown_base = 192`!
    st.dflash2_cooldown_mtp = 0
    assert motor._preparar_repromocao_dflash2_trabalhos([trab], 1, T_PASSO_LOOKUP_T8) is True
    for _ in range(4):
        motor._atualizar_histerese_dflash2_slot(st, aceitos=2)
    assert st.dflash2_rebaixado is True
    assert st.dflash2_rebaixamentos_consecutivos == 4
    assert st.dflash2_cooldown_mtp == 192
    assert motor._dflash2_cooldown_max_efetivo() == 192
    assert DFLASH2_REHABILITAR_COOLDOWN_MAX_PADRAO == 96


def test_sonda_sucesso_retoma_dflash2_e_zera_backoff_apos_estabilidade() -> None:
    """Valida transição prosa->código: sonda 4 passos com AL alto mantém DFlash2 e zera backoff após `2*passos_min`.

    @return None
    @llmdoc Garante que após provar retorno a código, uma futura prosa recomeça do cooldown base `48`.
    """
    motor, _ = _criar_motor_rehab(max_b=2, al_min=3.3, passos_min=8, cooldown_base=48, sonda_passos=4)
    st, trab = _criar_slot_e_trabalho(slot_id=1, pos_atual=50)

    # Força 2 rebaixamentos prévios prontos para re-sonda.
    st.dflash2_rebaixado = True
    st.dflash2_rebaixamentos_consecutivos = 2
    st.dflash2_cooldown_mtp = 0
    assert motor._preparar_repromocao_dflash2_trabalhos([trab], 1, T_PASSO_LOOKUP_T8) is True
    assert st.dflash2_sonda_ativa is True

    # Sonda 4 passos em código: [5, 4, 6, 5] -> média 5.0 >= 3.3 -> sucesso!
    for al in (5, 4, 6, 5):
        assert motor._atualizar_histerese_dflash2_slot(st, aceitos=al) is False
    assert st.dflash2_sonda_ativa is False
    assert st.dflash2_rebaixado is False
    assert st.dflash2_passos_slot == 0
    assert motor._total_repromocoes_dflash2_sucesso == 1
    assert st.dflash2_rebaixamentos_consecutivos == 2

    # 16 passos saudáveis (`2 * passos_min`) zeram o contador de backoff exponencial.
    for _ in range(16):
        assert motor._atualizar_histerese_dflash2_slot(st, aceitos=5) is False
    assert st.dflash2_rebaixamentos_consecutivos == 0


def test_auto_flush_quando_taps_excedem_capacidade_buffer() -> None:
    """Valida descarga automática quando `pend + ac > DFLASH2_TAPS_PEND_CAP_PADRAO`, sem perder nenhum tap.

    @return None
    @llmdoc Garante operação segura mesmo durante cooldowns longos (`192` passos MTP3 × até 4 tok/passo = 768 taps).
    """
    motor, stub = _criar_motor_rehab(max_b=2, al_min=3.3, cooldown_base=192)
    st, trab = _criar_slot_e_trabalho(slot_id=0, pos_atual=200)
    st.dflash2_rebaixado = True
    st.dflash2_cooldown_mtp = 192

    # 150 passos × 4 tokens = 600 tokens (> cap 512) -> deve disparar 1 auto-flush exato em 512 tokens.
    for passo_idx in range(150):
        motor._hg_bufs["dflash2_taps_alvo"][:4].fill_(float((passo_idx % 17) + 1))
        motor._registrar_taps_mtp3_para_dflash2([trab], 1, T_PASSO_MTP, [4], [trab.pos_atual])
        trab.pos_atual += 4

    assert len(stub.chamadas_prefill) == 1
    s_id_auto, pos_auto, tens_auto = stub.chamadas_prefill[0]
    assert s_id_auto == 0
    assert pos_auto == 200
    assert int(tens_auto.shape[0]) == DFLASH2_TAPS_PEND_CAP_PADRAO
    assert st.dflash2_pos_sinc == 200 + DFLASH2_TAPS_PEND_CAP_PADRAO
    assert st.dflash2_taps_pend_n == (600 - DFLASH2_TAPS_PEND_CAP_PADRAO)
    assert st.dflash2_pos_sinc + st.dflash2_taps_pend_n == trab.pos_atual


def test_lote_misto_b2_retoma_vaga_saudavel_imediatamente_ao_sair_parceira() -> None:
    """Valida B=2 misto (vaga 0 não rebaixada + vaga 1 rebaixada): vaga 0 retoma DFlash2 assim que fica só em B=1.

    @return None
    @llmdoc Evita que uma requisição de código perca DFlash2 permanentemente só por dividir B=2 com uma de prosa.
    """
    motor, stub = _criar_motor_rehab(max_b=2, al_min=3.3, cooldown_base=48)
    st0, trab0 = _criar_slot_e_trabalho(slot_id=0, pos_atual=300)
    st1, trab1 = _criar_slot_e_trabalho(slot_id=1, pos_atual=400)
    st1.dflash2_rebaixado = True
    st1.dflash2_cooldown_mtp = 48

    # 5 passos MTP3 em B=2: ambos acumulam taps, mas overlap NÃO pausa porque vaga 1 ainda está em cooldown.
    for _ in range(5):
        motor._hg_bufs["dflash2_taps_alvo"][:8].fill_(1.5)
        pausar = motor._registrar_taps_mtp3_para_dflash2(
            [trab0, trab1], 2, T_PASSO_MTP, [3, 2], [trab0.pos_atual, trab1.pos_atual]
        )
        assert pausar is False
        trab0.pos_atual += 3
        trab1.pos_atual += 2

    assert st0.dflash2_taps_pend_n == 15
    assert st1.dflash2_taps_pend_n == 10
    assert st1.dflash2_cooldown_mtp == 43

    # Vaga 1 encerra -> vaga 0 sozinha em B=1 faz flush dos 15 taps e retoma DFlash2 sem precisar de sonda!
    assert motor._preparar_repromocao_dflash2_trabalhos([trab0], 1, T_PASSO_LOOKUP_T8) is True
    assert len(stub.chamadas_prefill) == 1
    assert stub.chamadas_prefill[0][0] == 0
    assert stub.chamadas_prefill[0][1] == 300
    assert int(stub.chamadas_prefill[0][2].shape[0]) == 15
    assert st0.dflash2_pos_sinc == 315
    assert st0.dflash2_taps_pend_n == 0
    assert st0.dflash2_sonda_ativa is False
    assert motor._dflash2_elegivel_trabalhos([trab0], 1, T_PASSO_LOOKUP_T8) is True


def test_invariantes_fail_safe_b3_descompasso_e_telemetria() -> None:
    """Valida invalidação fail-safe em `B>=3`, em divergência de posição e campos de telemetria em `_metricas_cache_radix`.

    @return None
    @llmdoc Garante que nenhuma desincronização silenciosa de KV 5-camadas possa ocorrer.
    """
    motor, stub = _criar_motor_rehab(max_b=2, al_min=3.3, cooldown_base=48)
    st0, trab0 = _criar_slot_e_trabalho(slot_id=0, pos_atual=100)
    st1, trab1 = _criar_slot_e_trabalho(slot_id=1, pos_atual=100)
    st2, trab2 = _criar_slot_e_trabalho(slot_id=2, pos_atual=100)

    # Chegada de B=3 (> max_b=2): invalida fail-safe todas as vagas válidas.
    assert (
        motor._registrar_taps_mtp3_para_dflash2(
            [trab0, trab1, trab2], 3, T_PASSO_MTP, [2, 2, 2], [100, 100, 100]
        )
        is False
    )
    assert st0.dflash2_valido is False
    assert st1.dflash2_valido is False
    assert st2.dflash2_valido is False
    assert sorted(stub.vagas_reiniciadas) == [0, 1, 2]

    # Divergência `pos_sinc + pend != pos_ant` invalida fail-safe o slot afetado.
    st3, trab3 = _criar_slot_e_trabalho(slot_id=3, pos_atual=100)
    assert motor._registrar_taps_mtp3_para_dflash2([trab3], 1, T_PASSO_MTP, [2], [105]) is False
    assert st3.dflash2_valido is False
    assert st3.dflash2_taps_pend_n == 0

    motor._slots = [st0, st3]
    snap = motor._metricas_cache_radix()
    assert snap["dflash2_rehabilitar_cooldown_base"] == 48
    assert snap["dflash2_rehabilitar_cooldown_max"] == 192
    assert snap["dflash2_rehabilitar_sonda_passos"] == DFLASH2_REHABILITAR_SONDA_PASSOS_PADRAO == 6
    assert snap["dflash2_razao_mtp3"] == pytest.approx(1.15)
    assert snap["dflash2_al_piso_relativo"] == pytest.approx(2.25)
    assert snap["dflash2_al_min_efetivo_temp"] == pytest.approx(round(1.15 * DFLASH2_MTP3_EMA_INICIAL, 3))
    assert snap["dflash2_mtp3_ema_temp"] == pytest.approx(DFLASH2_MTP3_EMA_INICIAL)
    assert snap["dflash2_mtp3_obs_temp"] == 0
    assert len(snap["dflash2_al_min_efetivo_por_vaga"]) == 2
    assert len(snap["dflash2_mtp3_ema_por_vaga"]) == 2
    assert snap["repromocoes_dflash2"] == 0
    assert snap["repromocoes_dflash2_sucesso"] == 0
    assert snap["taps_ressinc_dflash2"] == 0
    assert snap["rewinds_dflash2"] == 0
    assert snap["reativacoes_curtas_dflash2"] == 0
    assert snap["dflash2_min_novos_reativar"] == 64


def test_parser_min_novos_reativar_fail_loud() -> None:
    """Valida padrão `64`, `0` (desativado) e rejeição fail-loud em `_ler_dflash2_min_novos_reativar`.

    @return None
    @llmdoc Garante contrato de env da reativação curta multi-turn do DFlash2.
    """
    assert _ler_dflash2_min_novos_reativar("") == 64
    assert _ler_dflash2_min_novos_reativar("0") == 0
    assert _ler_dflash2_min_novos_reativar("128") == 128
    with pytest.raises(ValueError):
        _ler_dflash2_min_novos_reativar("-1")
    with pytest.raises(ValueError):
        _ler_dflash2_min_novos_reativar("nao")


def test_flush_parcial_com_pos_base_relativo_e_elegibilidade() -> None:
    """Valida flush parcial (`max_tokens`) e coordenadas relativas `pos - dflash2_pos_base` no anel SWA-2048.

    @return None
    @llmdoc Simula reativação curta em `pos_base=100000`, acúmulo de taps em MTP3 e rewind parcial dentro da fila.
    """
    motor, stub = _criar_motor_rehab(max_b=2, al_min=3.3, cooldown_base=48)
    st, trab = _criar_slot_e_trabalho(slot_id=0, pos_atual=100500)
    st.dflash2_pos_base = 100000
    st.dflash2_pos_sinc = 100500
    st.dflash2_rebaixado = True
    st.dflash2_cooldown_mtp = 10

    # Acumula 10 taps em MTP3 (pos 100500..100510) e faz flush parcial dos 6 primeiros (rewind em 100506).
    for i in range(5):
        motor._hg_bufs["dflash2_taps_alvo"][:2].fill_(float(i + 1))
        motor._registrar_taps_mtp3_para_dflash2([trab], 1, T_PASSO_MTP, [2], [trab.pos_atual])
        trab.pos_atual += 2

    assert st.dflash2_taps_pend_n == 10
    assert motor._dflash2_flush_taps_pendentes_slot(st, max_tokens=6) is True
    assert len(stub.chamadas_prefill) == 1
    s_id, pos_kv, tens = stub.chamadas_prefill[0]
    assert s_id == 0
    assert pos_kv == 500  # 100500 - pos_base(100000) = 500!
    assert int(tens.shape[0]) == 6
    assert st.dflash2_pos_sinc == 100506
    assert st.dflash2_taps_pend_n == 0

    # Elegibilidade rejeita `pos_base > pos_atual` (invariante fail-safe).
    st.dflash2_rebaixado = False
    trab.pos_atual = 100506
    assert motor._dflash2_elegivel_trabalhos([trab], 1, T_PASSO_LOOKUP_T8) is True
    st.dflash2_pos_base = 100600
    assert motor._dflash2_elegivel_trabalhos([trab], 1, T_PASSO_LOOKUP_T8) is False


def test_condicoes_rewind_swa_2048_e_reativacao_curta_multi_turn() -> None:
    """Valida a aritmética exata de rewind SWA-2048 (3a/3b) e reativação curta (`novos >= 64`, `pos_base = reap`).

    @return None
    @llmdoc Prova que `max(base, n_entrada - W) >= max(base, pos_sinc - W)` garante 2048/2048 slots intactos
            no anel circular, enquanto rewind profundo ou slot invalidado cai limpo em `pos_base = reaproveitados`.
    """
    W = 2048

    # Caso 3b válido: turno anterior terminou em 105800 (base=0), `<think>` de 600t removido -> reap=105200, novos=1200 -> n=106400.
    pos_base, pos_sinc, reap, n_ent = 0, 105800, 105200, 106400
    assert 0 <= pos_base <= reap <= pos_sinc
    assert max(pos_base, n_ent - W) >= max(pos_base, pos_sinc - W)
    # Posição lida mais antiga: 106400 - 2048 = 104352 >= 103752 (mais antiga intacta do turno anterior).

    # Caso 3b válido sem wrap (conversa curta < 2048): pos_sinc=1000, reap=500, novos=200 -> n=700 < pos_sinc, mas sem wrap!
    assert max(0, 700 - W) >= max(0, 1000 - W)

    # Caso 3b INVÁLIDO (rewind profundo após wrap): pos_sinc=108000, reap=105000, novos=400 -> n=105400 < 108000!
    # 105400 - 2048 = 103352 < 108000 - 2048 = 105952 -> slots foram sobrescritos, cai para Caso 4 (reativação curta)!
    assert not (max(0, 105400 - W) >= max(0, 108000 - W))

    # Caso 4: reativação curta com `novos=400 >= 64` -> `pos_base_novo = reap = 105000`, `pos_kv_ini = 0`!
    pos_base_novo = 105000
    pos_jan_ini = max(105000, 105400 - W)
    pos_kv_ini = pos_jan_ini - pos_base_novo
    assert pos_kv_ini == 0
    # No decode em `pos_atual = 105400`, DFlash2 recebe `pos_rel = 105400 - 105000 = 400 <= W`:
    # o kernel lê estritamente `[0 .. 399]` (0 slots sujos/não-escritos!).
    assert (105400 - pos_base_novo) == 400 <= W


def test_histerese_adaptativa_t1_mantem_dflash2_com_mtp3_2_0_e_dflash2_2_5() -> None:
    """Caso (a): em `T=1.0` com MTP3 AL=2.0 e DFlash2 AL=2.5, deve PERMANECER em DFlash2 sem thrashing.

    @return None
    @llmdoc Valida tanto o arranque frio (`mtp3_obs=0`, sem expulsão prematura em 2.5) quanto o regime calibrado
            contra `mtp3_ema_al=2.0` (`limiar=1.15*2.0=2.30`), incluindo passos isolados com `AL=1`.
    """
    motor, _ = _criar_motor_rehab(max_b=2, al_min=2.7, passos_min=8)
    st, trab = _criar_slot_e_trabalho(slot_id=0, pos_atual=1000, temperatura=1.0)

    # Arranque frio `T=1.0`: limiar = min(2.7, max(2.25, 1.15 * 2.05)) = 2.3575 < 2.5!
    limiar_frio = motor._limiar_histerese_dflash2_efetivo(st, temperatura=1.0)
    assert limiar_frio == pytest.approx(2.3575)

    # 16 passos com média 2.5 (incluindo passos azarados `1` compensados por `4`): ZERO rebaixamentos!
    seq_t1_2_5 = (2, 3, 2, 3, 2, 3, 2, 3, 1, 4, 2, 3, 2, 3, 2, 3)
    for ac in seq_t1_2_5:
        assert motor._atualizar_histerese_dflash2_slot(st, aceitos=ac, temperatura=1.0) is False
    assert st.dflash2_rebaixado is False
    assert motor._total_slots_dflash2_rebaixados_histerese == 0

    # Após observar 12 passos MTP3 com AL médio = 2.0, o limiar do slot calibra exatamente em `1.15 * 2.0 = 2.30`.
    for ac_m in (2, 2, 1, 3, 2, 2, 1, 3, 2, 2, 2, 2):
        motor._hg_bufs["dflash2_taps_alvo"][:ac_m].fill_(1.0)
        motor._registrar_taps_mtp3_para_dflash2([trab], 1, T_PASSO_MTP, [ac_m], [trab.pos_atual])
        trab.pos_atual += ac_m
    assert st.mtp3_obs_histerese == 12
    assert st.mtp3_ema_al == pytest.approx(2.0, abs=0.05)
    assert motor._limiar_histerese_dflash2_efetivo(st, temperatura=1.0) == pytest.approx(2.30, abs=0.06)

    # Mais 16 passos em `T=1.0` com média 2.5 (incluindo `1` isolado): permanece em DFlash2 sem thrashing!
    for ac in (3, 2, 3, 2, 1, 3, 3, 2, 3, 2, 3, 2, 2, 3, 3, 2):
        assert motor._atualizar_histerese_dflash2_slot(st, aceitos=ac, temperatura=1.0) is False
    assert st.dflash2_rebaixado is False
    assert motor._total_slots_dflash2_rebaixados_histerese == 0


def test_histerese_adaptativa_t1_ruido_puro_al_1_7_rebaixa_com_backoff_24_48_96() -> None:
    """Caso (b): em `T=1.0` com DFlash2 AL=1.7 (ruído puro), rebaixa para MTP3 com cooldown `24 -> 48 -> 96`.

    @return None
    @llmdoc Valida rebaixamento no 8º passo, piso mínimo `2.25` (mesmo se MTP3 cair para `1.5`), janela de sonda
            padrão de `6` passos e teto de backoff `96`.
    """
    motor, _ = _criar_motor_rehab(max_b=2, al_min=2.7, passos_min=8)
    st, trab = _criar_slot_e_trabalho(slot_id=0, pos_atual=500, temperatura=1.0)

    # 8 passos de ruído puro (`AL = 1.75`): rebaixa exatamente no 8º passo com cooldown=24!
    seq_ruido_8 = (2, 2, 1, 2, 2, 1, 2, 2)
    for idx, ac in enumerate(seq_ruido_8, start=1):
        reb = motor._atualizar_histerese_dflash2_slot(st, aceitos=ac, temperatura=1.0)
        assert reb is (idx == 8)
    assert st.dflash2_rebaixado is True
    assert st.dflash2_rebaixamentos_consecutivos == 1
    assert st.dflash2_cooldown_mtp == 24

    # 24 passos MTP3 com AL baixo (`1.5`): piso relativo `2.25` impede limiar de cair abaixo de `2.25`!
    for passo_idx in range(24):
        ac_m = 1 if (passo_idx % 2 == 0) else 2
        motor._hg_bufs["dflash2_taps_alvo"][:ac_m].fill_(float(passo_idx + 1))
        pausar_ov = motor._registrar_taps_mtp3_para_dflash2([trab], 1, T_PASSO_MTP, [ac_m], [trab.pos_atual])
        trab.pos_atual += ac_m
        assert pausar_ov is (passo_idx == 23)
    assert st.dflash2_cooldown_mtp == 0
    assert motor._limiar_histerese_dflash2_efetivo(st, temperatura=1.0) == pytest.approx(2.25)

    # Sonda 1 (6 passos padrão com AL=1.67 < 2.25) -> 2º rebaixamento com cooldown=48!
    assert motor._preparar_repromocao_dflash2_trabalhos([trab], 1, T_PASSO_LOOKUP_T8) is True
    for idx_s, ac_s in enumerate((2, 1, 2, 2, 1, 2), start=1):
        reb_s = motor._atualizar_histerese_dflash2_slot(st, aceitos=ac_s, temperatura=1.0)
        assert reb_s is (idx_s == 6)
    assert st.dflash2_rebaixado is True
    assert st.dflash2_rebaixamentos_consecutivos == 2
    assert st.dflash2_cooldown_mtp == 48

    # Sonda 2 falha -> 3º rebaixamento com cooldown=96!
    st.dflash2_cooldown_mtp = 0
    assert motor._preparar_repromocao_dflash2_trabalhos([trab], 1, T_PASSO_LOOKUP_T8) is True
    for ac_s in (2, 1, 2, 1, 2, 2):
        motor._atualizar_histerese_dflash2_slot(st, aceitos=ac_s, temperatura=1.0)
    assert st.dflash2_rebaixado is True
    assert st.dflash2_rebaixamentos_consecutivos == 3
    assert st.dflash2_cooldown_mtp == 96

    # Sonda 3 falha -> permanece no teto de 96!
    st.dflash2_cooldown_mtp = 0
    assert motor._preparar_repromocao_dflash2_trabalhos([trab], 1, T_PASSO_LOOKUP_T8) is True
    for ac_s in (2, 1, 2, 1, 2, 2):
        motor._atualizar_histerese_dflash2_slot(st, aceitos=ac_s, temperatura=1.0)
    assert st.dflash2_rebaixado is True
    assert st.dflash2_rebaixamentos_consecutivos == 4
    assert st.dflash2_cooldown_mtp == DFLASH2_REHABILITAR_COOLDOWN_MAX_PADRAO == 96


def test_histerese_adaptativa_t1_repromocao_thinking_para_codigo_al_3_4() -> None:
    """Caso (c): transição `<thinking> -> código` em `T=1.0` re-promove DFlash2 quando AL sobe para `3.4`.

    @return None
    @llmdoc Garante aprovação na sonda de 6 passos, preservação de `dflash2_obs_ema=6` após a sonda (1 passo `AL=1`
            não derruba a EMA) e reset do contador de backoff após `2 * passos_min` passos saudáveis.
    """
    motor, _ = _criar_motor_rehab(max_b=2, al_min=2.7, passos_min=8)
    st, trab = _criar_slot_e_trabalho(slot_id=1, pos_atual=2000, temperatura=1.0)

    # Fase 1 (`<thinking>` ruidoso): rebaixa no 8º passo com cooldown=24.
    for ac in (2, 1, 2, 2, 1, 2, 1, 2):
        motor._atualizar_histerese_dflash2_slot(st, aceitos=ac, temperatura=1.0)
    assert st.dflash2_rebaixado is True
    assert st.dflash2_cooldown_mtp == 24

    # Fase 2 (24 passos MTP3 em `<thinking>`, AL=2.0): acumula taps e calibra `mtp3_ema_al = 2.0`.
    for _ in range(24):
        motor._hg_bufs["dflash2_taps_alvo"][:2].fill_(2.0)
        motor._registrar_taps_mtp3_para_dflash2([trab], 1, T_PASSO_MTP, [2], [trab.pos_atual])
        trab.pos_atual += 2
    assert st.dflash2_cooldown_mtp == 0
    assert st.mtp3_ema_al == pytest.approx(2.0)

    # Fase 3 (transição para código, AL ≈ 3.4 -> `[3, 4, 3, 4, 3, 3]` média 3.33 / `[3, 4, 4, 3, 3, 4]` média 3.5):
    assert motor._preparar_repromocao_dflash2_trabalhos([trab], 1, T_PASSO_LOOKUP_T8) is True
    assert st.dflash2_sonda_ativa is True
    for ac_cod in (3, 4, 3, 4, 3, 4):
        assert motor._atualizar_histerese_dflash2_slot(st, aceitos=ac_cod, temperatura=1.0) is False
    assert st.dflash2_sonda_ativa is False
    assert st.dflash2_rebaixado is False
    assert st.dflash2_passos_slot == 0
    assert st.dflash2_obs_ema == 6
    assert st.dflash2_ema_al == pytest.approx(3.5)
    assert motor._total_repromocoes_dflash2_sucesso == 1

    # Passo seguinte com `AL=1` isolado NÃO apaga `ema=3.5` (continua suave via `obs_ema=7`, `peso=0.15`)!
    assert motor._atualizar_histerese_dflash2_slot(st, aceitos=1, temperatura=1.0) is False
    assert st.dflash2_ema_al == pytest.approx(0.85 * 3.5 + 0.15 * 1.0)

    # Mais 15 passos saudáveis (total 16 = `2 * passos_min`) zeram o contador de backoff exponencial.
    for _ in range(15):
        assert motor._atualizar_histerese_dflash2_slot(st, aceitos=4, temperatura=1.0) is False
    assert st.dflash2_rebaixamentos_consecutivos == 0


def test_histerese_adaptativa_compatibilidade_flags_desligadas_e_legado() -> None:
    """Caso (d): compatibilidade estrita com `COOLDOWN_BASE=0`, `AL_MIN=0`, `RAZAO_MTP3=0` e `T=0.0`.

    @return None
    @llmdoc Comprova que cada toggle de desativação restaura integralmente o contrato esperado sem efeitos colaterais.
    """
    # 1) `DFLASH2_REHABILITAR_COOLDOWN_BASE=0`: re-habilitação desativada, rebaixamento de mão única (`cooldown=0`).
    m_cd0, _ = _criar_motor_rehab(max_b=2, al_min=2.7, cooldown_base=0)
    assert m_cd0._dflash2_rehabilitar_ativo() is False
    assert m_cd0._taps_dest_mtp3_se_ativo(1, T_PASSO_MTP, m_cd0._hg_bufs) is None
    assert m_cd0._dflash2_cooldown_max_efetivo() == 0
    st_cd0, _ = _criar_slot_e_trabalho(slot_id=0, pos_atual=100, temperatura=1.0)
    for _ in range(8):
        m_cd0._atualizar_histerese_dflash2_slot(st_cd0, aceitos=1, temperatura=1.0)
    assert st_cd0.dflash2_rebaixado is True
    assert st_cd0.dflash2_cooldown_mtp == 0

    # 2) `FLASH_DFLASH2_AL_MIN=0`: histerese 100% desativada mesmo em `T=1.0` com `AL=1`.
    m_al0, _ = _criar_motor_rehab(max_b=2, al_min=0.0, cooldown_base=24)
    assert m_al0._dflash2_rehabilitar_ativo() is False
    assert m_al0._limiar_histerese_dflash2_efetivo(None, temperatura=1.0) == 0.0
    st_al0, _ = _criar_slot_e_trabalho(slot_id=0, pos_atual=100, temperatura=1.0)
    for _ in range(16):
        assert m_al0._atualizar_histerese_dflash2_slot(st_al0, aceitos=1, temperatura=1.0) is False
    assert st_al0.dflash2_rebaixado is False

    # 3) `DFLASH2_RAZAO_MTP3=0`: comportamento estático legado (`limiar = al_min_base = 2.7` mesmo com `mtp3=2.0` e `T=1.0`).
    m_leg, _ = _criar_motor_rehab(max_b=2, al_min=2.7, razao_mtp3=0.0, cooldown_base=24)
    st_leg, trab_leg = _criar_slot_e_trabalho(slot_id=0, pos_atual=100, temperatura=1.0)
    for _ in range(8):
        m_leg._hg_bufs["dflash2_taps_alvo"][:2].fill_(1.0)
        m_leg._registrar_taps_mtp3_para_dflash2([trab_leg], 1, T_PASSO_MTP, [2], [trab_leg.pos_atual])
        trab_leg.pos_atual += 2
    assert m_leg._limiar_histerese_dflash2_efetivo(st_leg, temperatura=1.0) == pytest.approx(2.7)
    # Com estático 2.7 e EMA legado `0.65/0.35`, sequência média 2.38 rebaixa no 8º passo exatamente como antes.
    for idx, ac in enumerate((2, 3, 2, 2, 3, 2, 2, 3), start=1):
        reb = m_leg._atualizar_histerese_dflash2_slot(st_leg, aceitos=ac, temperatura=1.0)
        assert reb is (idx == 8)
    assert st_leg.dflash2_rebaixado is True

    # 4) `T=0.0` (greedy) código (`AL=5..6`): nunca rebaixa e `mtp3_obs=0` preserva `al_min_base`.
    m_gr, _ = _criar_motor_rehab(max_b=2, al_min=2.7, cooldown_base=24)
    st_gr, _ = _criar_slot_e_trabalho(slot_id=0, pos_atual=100, temperatura=0.0)
    assert m_gr._limiar_histerese_dflash2_efetivo(st_gr, temperatura=0.0) == pytest.approx(2.7)
    for ac in (6, 5, 6, 6, 5, 6, 6, 5, 6, 6):
        assert m_gr._atualizar_histerese_dflash2_slot(st_gr, aceitos=ac, temperatura=0.0) is False
    assert st_gr.dflash2_rebaixado is False

    # 5) Reset de histerese zera também `mtp3_ema_al`, `mtp3_obs_histerese` e `dflash2_obs_ema`.
    m_leg._reiniciar_histerese_dflash2_slot(st_leg)
    assert st_leg.mtp3_obs_histerese == 0
    assert st_leg.mtp3_ema_al == pytest.approx(DFLASH2_MTP3_EMA_INICIAL)
    assert st_leg.dflash2_obs_ema == 0
    assert st_leg.dflash2_rebaixado is False


def test_histerese_adaptativa_zero_impacto_b3_ou_maior() -> None:
    """Caso (e): prova estrutural de 0% overhead e 0 impacto em `B >= 3`.

    @return None
    @llmdoc Em `B=3..8`, `_taps_dest_mtp3_se_ativo` retorna `None`, `_dflash2_elegivel_trabalhos` e
            `_preparar_repromocao_dflash2_trabalhos` retornam `False`, e `_registrar_taps_mtp3_para_dflash2`
            sai antes do loop sem atualizar `mtp3_obs_histerese` nem `_dflash2_mtp3_obs_temp`.
    """
    motor, _ = _criar_motor_rehab(max_b=2, al_min=2.7, cooldown_base=24)
    slots_trabs = [_criar_slot_e_trabalho(slot_id=i, pos_atual=100, temperatura=1.0) for i in range(4)]
    trabs_b3 = [t for _, t in slots_trabs[:3]]
    trabs_b4 = [t for _, t in slots_trabs]

    for b_alto in (3, 4, 5, 6, 7, 8):
        assert motor._taps_dest_mtp3_se_ativo(b_alto, T_PASSO_MTP, motor._hg_bufs) is None
    assert motor._dflash2_elegivel_trabalhos(trabs_b3, 3, T_PASSO_LOOKUP_T8) is False
    assert motor._preparar_repromocao_dflash2_trabalhos(trabs_b3, 3, T_PASSO_LOOKUP_T8) is False
    assert motor._registrar_taps_mtp3_para_dflash2(trabs_b3, 3, T_PASSO_MTP, [2, 2, 2], [100, 100, 100]) is False
    assert motor._registrar_taps_mtp3_para_dflash2(trabs_b4, 4, T_PASSO_MTP, [2, 2, 2, 2], [100, 100, 100, 100]) is False

    # Zero observações MTP3 registradas em B>=3 (caminho quente intocado).
    assert motor._dflash2_mtp3_obs_temp == 0
    for st_i, _ in slots_trabs:
        assert st_i.mtp3_obs_histerese == 0


def test_histerese_adaptativa_revisao_a1_a2_a4_a5() -> None:
    """Cobre A1 (captura draft_pendente_h até passo passos_min+2 em T>0), A2 (greedy imune a mtp3_obs>0),
    A4 (sem contaminação cruzada entre requisições via EMA global) e A5 (teto automático = 4 * base).

    @return None
    @llmdoc Prova regressões reais apontadas na Rodada 1 do review pré-promoção.
    """
    motor, _ = _criar_motor_rehab(max_b=2, al_min=2.7, cooldown_base=24, sonda_passos=6)

    # A2: em greedy (T=0.0), mesmo após mtp3_obs_histerese > 0 com EMA baixa (2.0), o limiar permanece estritamente al_min_base (2.7).
    st_g, trab_g = _criar_slot_e_trabalho(slot_id=0, pos_atual=100, temperatura=0.0)
    motor._registrar_aceitos_mtp3_histerese_slot(st_g, aceitos=2, temperatura=0.0)
    assert st_g.mtp3_obs_histerese == 1
    assert motor._limiar_histerese_dflash2_efetivo(st_g, temperatura=0.0) == pytest.approx(2.7)

    # A4: EMA global alta de outra requisição (ex.: código T=0.3 com AL=3.5) NÃO contamina novo slot T=1.0 com mtp3_obs=0.
    motor._dflash2_mtp3_obs_temp = 50
    motor._dflash2_mtp3_ema_temp = 3.5
    st_novo, _ = _criar_slot_e_trabalho(slot_id=1, pos_atual=100, temperatura=1.0)
    assert st_novo.mtp3_obs_histerese == 0
    limiar_novo = motor._limiar_histerese_dflash2_efetivo(st_novo, temperatura=1.0)
    assert limiar_novo == pytest.approx(min(2.7, max(2.25, 1.15 * DFLASH2_MTP3_EMA_INICIAL)))
    assert limiar_novo < 2.40

    # A5: teto automático escala exatamente com fator 4 (cooldown_base=32 -> 128).
    motor._dflash2_rehabilitar_cooldown_base = 32
    motor._dflash2_rehabilitar_cooldown_max = 0
    assert motor._dflash2_cooldown_max_efetivo() == 128

    # A1 + A9 (chamador real `_consumir_pacote_dflash2_flash_e_overlap`):
    # 1) Rebaixamento na fronteira de confirmação em T=1.0 (passo 10 = passos_min + 2): `draft_pendente_h` segue
    #    100% contíguo de `draft_pos_sinc` até `pos_atual` sem limpeza prematura nos passos 8..9.
    # 2) Vaga saudável libera `draft_pendente_h` no passo 8 com 0 clones e 0 flushes nos passos 9..24 (0% overhead).
    import numpy as np

    motor_c = MotorStandaloneMI300.__new__(MotorStandaloneMI300)
    motor_c.torch = torch
    motor_c.contexto_max = 4096
    motor_c.eos_ids = ()
    motor_c._dflash2_al_min = 2.7
    motor_c._dflash2_razao_mtp3 = 1.15
    motor_c._dflash2_al_piso_relativo = 2.25
    motor_c._dflash2_histerese_passos_min = 8
    motor_c._dflash2_rehabilitar_cooldown_base = 24
    motor_c._dflash2_rehabilitar_cooldown_max = 0
    motor_c._dflash2_rehabilitar_sonda_passos = 6
    motor_c._flash_overlap_host_lote = False
    motor_c._dflash2_overlap_host = False
    motor_c._total_passos_mtp = 0
    motor_c._total_tokens_aceitos_mtp = 0
    motor_c._total_passos_dflash2 = 0
    motor_c._total_tokens_aceitos_dflash2 = 0
    motor_c._total_slots_dflash2_rebaixados_histerese = 0
    motor_c._passo_megagrafo_em_voo = None
    motor_c._hg_bufs = {"x_hc": torch.ones((8, 4), dtype=torch.bfloat16)}
    motor_c._dflash2_motor = SimpleNamespace(
        dispositivo="cpu",
        obter_buffers_grafo=lambda *_a: None,
        obter_buffers_verificacao=lambda *_a: None,
    )
    st_df_mock = SimpleNamespace(
        mv_erro_verif=[0],
        mv_erro_topk=[0],
        mv_num_aceitos=[1],
        np_tokens_aceitos=np.zeros((1, 8), dtype=np.int32),
        np_ids_bloco_out=np.zeros((1, 8), dtype=np.int32),
        ultima_assinatura_bloco=None,
    )
    motor_c._obter_staging_dflash2 = lambda *_a: st_df_mock  # type: ignore[method-assign]
    motor_c._enfileirar_d2h_dflash2_flash = lambda *_a: None  # type: ignore[method-assign]
    motor_c._aguardar_d2h_dflash2_flash = lambda *_a: None  # type: ignore[method-assign]
    motor_c._lookup_adicionar = lambda *_a, **_kw: None  # type: ignore[method-assign]
    motor_c._acumular_lookup_compartilhado_trabalho = lambda *_a, **_kw: None  # type: ignore[method-assign]
    motor_c._consumir_lote_tokens_trabalho = lambda tr, toks: (tr.gerados.extend(toks), False)[1]  # type: ignore[method-assign]

    flushes: list[tuple[int, int]] = []

    def _sync_stub(est: EstadoSlotMI300) -> None:
        assert est.draft_pendente_pos is not None
        flushes.append((int(est.draft_pendente_pos), len(est.draft_pendente_ids)))
        est.draft_pos_sinc = max(int(est.draft_pos_sinc), len(est.tokens_em_cache))
        est.draft_pendente_pos = None
        est.draft_pendente_h.clear()
        est.draft_pendente_ids.clear()

    motor_c._sincronizar_draft_pendente = _sync_stub  # type: ignore[method-assign]

    def _rodar_passo_chamador(st_x: EstadoSlotMI300, tr_x: Any, ac: int) -> None:
        st_df_mock.mv_num_aceitos[0] = ac
        st_df_mock.np_tokens_aceitos[0, :ac] = [100 + i for i in range(ac)]
        st_df_mock.np_ids_bloco_out[0, :] = [200 + i for i in range(8)]
        motor_c._consumir_pacote_dflash2_flash_e_overlap(
            [tr_x],
            b_exec=1,
            t_passo=8,
            entradas_por_req=[[300 + i for i in range(8)]],
            pos_antes_por_req=[tr_x.pos_atual],
            slot_pad_df=7,
            algum_temp=True,
            permitir_overlap=False,
            d2h_ja_enfileirado=True,
        )

    # Caso 1 (A1): rebaixamento na fronteira da confirmação em T=1.0 (passo 10 = passos_min + 2):
    # `draft_pendente_h` permanece 100% contíguo de `draft_pos_sinc` até `pos_atual` sem limpeza prematura nos passos 8..9.
    st_10, tr_10 = _criar_slot_e_trabalho(slot_id=0, pos_atual=100, temperatura=1.0)
    st_10.tokens_em_cache = [1] * 100
    st_10.draft_pos_sinc = 100
    tr_10.max_tokens = 500
    tr_10.gerados = []
    tr_10.drafts = []
    tr_10.passos_mtp = 0
    tr_10.tokens_mtp = 0
    tr_10.passos_dflash2 = 0
    tr_10.tokens_dflash2 = 0
    tr_10.soma_lote_exec = 0
    seq_10 = (3, 3, 3, 3, 2, 2, 1, 1, 1, 1)  # passos 1..7 EMA>=2.3575; passo 8 abaixo=1, passo 9 abaixo=2, passo 10 rebaixa
    for idx_s, ac in enumerate(seq_10, start=1):
        _rodar_passo_chamador(st_10, tr_10, ac)
        if idx_s < 10:
            assert st_10.dflash2_rebaixado is False
    assert st_10.dflash2_passos_slot == 10
    assert st_10.dflash2_rebaixado is True
    assert st_10.draft_pendente_pos == 100
    assert len(st_10.draft_pendente_ids) == sum(seq_10)
    assert int(st_10.draft_pendente_pos) + len(st_10.draft_pendente_ids) == tr_10.pos_atual

    # Caso 2 (A9): vaga saudável (AL alto) libera `draft_pendente_h` no passo 8 com ZERO clones e ZERO flushes nos passos 9..24.
    flushes.clear()
    st_long, tr_long = _criar_slot_e_trabalho(slot_id=1, pos_atual=100, temperatura=1.0)
    st_long.tokens_em_cache = [1] * 100
    st_long.draft_pos_sinc = 100
    tr_long.max_tokens = 500
    tr_long.gerados = []
    tr_long.drafts = []
    tr_long.passos_mtp = 0
    tr_long.tokens_mtp = 0
    tr_long.passos_dflash2 = 0
    tr_long.tokens_dflash2 = 0
    tr_long.soma_lote_exec = 0
    for passo_s in range(1, 25):
        _rodar_passo_chamador(st_long, tr_long, 6)
        if passo_s >= 8:
            assert st_long.draft_pendente_h == []
            assert st_long.draft_pendente_pos is None
    assert flushes == [], "Regime estacionário saudável não pode disparar flushes nem quebrar overlap (A9)"



