"""Testes de contrato CPU e paridade 0-ULP em GPU real (MI300X) para o pacote estrutural 0-ULP sem custo de ALU.

Responsabilidades:
- Validar `#1` (`CABECA-PODA Top-K` até `L <= 16` com `Block=1024`, `16` waves/CTA e `n_split=32`) em `9 <= L <= 16`;
- Validar `#2` (`DFlash2` `MAX_B = 2` padrão + override `MAX_B = 4`, `FLASH_DFLASH2=auto`, `FLASH_DFLASH2_SONDA_1PASSO=1` e histerese pós-re-sonda);
- Validar `#3` (PLE híbrido `HBM3 + Host RAM` no Flash-Next em `0%`, `50%` e `100%` HBM3 + fail-loud D-R32-1 `0x7FC0`);
- Validar `#4` (substituição do `raw_key_cache` paginado por buffer circular de cauda por slot `[n_slots, 64, 128]`
  em prefill, decode `B=1..8` e `T=1..32`, rejeição especulativa, dummy `-1`, OOB D-R32-1 e economia `-10,81%` no Tier-2).

@package tests.test_structural_0ulp_package
@llmdoc Executa os contratos CPU em qualquer ambiente e prova paridade `0-ULP` bit-a-bit diretamente nos binários
        compilados `prefill.so`, `qwen4_decode.so` e `flash_decode.so` na GPU MI300X real.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

from redline.engine.flash_next_engine import (
    DFLASH2_MAX_B_FLASH_PADRAO,
    EstadoSlotMI300,
    LM_HEAD_PODA2_TOPK_MAX_L_FLASH_PADRAO,
    MotorStandaloneMI300,
    PAGINAS_POOL_QSA_TETO,
    TabelaPLEHostRegistrada,
    _carregar_lib_flash_decode,
    _interpretar_flash_ple_config,
    _resolver_flags_dflash2_flash_env,
    _resolver_teto_paginas_qsa_flash,
)
from redline.engine.poda2_lm_head import (
    gerar_poda2_np,
    logits_esparsos_poda2_topk_pp_np,
    rne_bf16_f32_np,
    rne_bf16_u16_np,
)
from redline.engine.prefill import _aplicar_bloco_qsa, _aplicar_ple_camada1, _obter_lib_prefill_hip
from redline.engine.qwen4_engine import (
    CAMADAS_GDN_QWEN4,
    DFLASH2_MAX_B_QWEN4_PADRAO,
    EOS_PLE,
    LM_HEAD_PODA2_TOPK_MAX_L_QWEN4_PADRAO,
    MotorQwen4MI300,
    _carregar_lib_qwen4_decode,
)


RAIZ_REPO = Path(__file__).resolve().parents[1]
PASTA_BUILD_GFX942 = RAIZ_REPO / "build" / "gfx942"


def _tem_gpu_e_sos() -> bool:
    """Indica se há GPU ROCm ativa e os 3 binários `.so` compilados em `build/gfx942`.

    @return `True` quando `torch.cuda.is_available()` e `prefill.so`, `qwen4_decode.so` e `flash_decode.so` existem.
    @llmdoc Permite rodar a suíte completa na MI300X mantendo skip limpo apenas em ambiente sem GPU/binários.
    """
    if not torch.cuda.is_available():
        return False
    return all(
        (PASTA_BUILD_GFX942 / nome).is_file()
        for nome in ("prefill.so", "qwen4_decode.so", "flash_decode.so")
    )


class TestPacoteEstrutural0ULPContratosCPU(unittest.TestCase):
    """Testes determinísticos em CPU para os contratos das Frentes #1, #2, #3 e #4.

    @llmdoc Não exige GPU; verifica parsing, histerese, contabilidade de memória e paridade PyTorch eager da cauda circular.
    """

    def test_padroes_poda2_l16_e_dflash2_b4_sonda_histerese_flash(self) -> None:
        """Valida padrões `MAX_L` (`16` Qwen4 / `8` Flash), `MAX_B=2`, `FLASH_DFLASH2=auto` e preservação de `dflash2_passos_slot` na re-sonda.

        @return None
        @llmdoc Cobre os itens `#1` e `#2` em `flash_next_engine.py` e `qwen4_engine.py`.
        """
        self.assertEqual(LM_HEAD_PODA2_TOPK_MAX_L_QWEN4_PADRAO, 16)
        self.assertEqual(LM_HEAD_PODA2_TOPK_MAX_L_FLASH_PADRAO, 8)
        self.assertEqual(DFLASH2_MAX_B_QWEN4_PADRAO, 2)
        self.assertEqual(DFLASH2_MAX_B_FLASH_PADRAO, 2)

        with mock.patch.dict(os.environ, {"FLASH_DFLASH2": "0", "FLASH_DFLASH2_SONDA_1PASSO": "1"}, clear=False):
            usar, sonda = _resolver_flags_dflash2_flash_env()
            self.assertFalse(usar)
            self.assertTrue(sonda)

        with mock.patch.dict(os.environ, {"FLASH_DFLASH2": "invalido"}, clear=False):
            with self.assertRaises(ValueError):
                _resolver_flags_dflash2_flash_env()

        with mock.patch.dict(os.environ, {"FLASH_DFLASH2": "0", "FLASH_DFLASH2_SONDA_1PASSO": "invalido"}, clear=False):
            with self.assertRaises(ValueError):
                _resolver_flags_dflash2_flash_env()

        # Verifica ciclo real do Flash-Next: sonda de 1 passo -> MTP3 taps -> `_preparar_repromocao_dflash2_trabalhos`
        # -> aborto de 1 passo dentro da re-sonda com backoff dobrado (A18) -> nova re-promoção real -> preservação de `dflash2_passos_slot` (A12).
        chamadas_flush: list[tuple[tuple[int, int], int, int]] = []

        def _prefill_df_falso(taps_f: torch.Tensor, *, slot_id: int, pos_inicial: int) -> None:
            chamadas_flush.append((tuple(taps_f.shape), int(slot_id), int(pos_inicial)))

        m = MotorStandaloneMI300.__new__(MotorStandaloneMI300)
        m.torch = torch
        m.contexto_max = 4096
        m._usar_dflash2 = True
        m._usar_hipgraph_flash = True
        m._lib_flash_decode = SimpleNamespace(
            mk_fn_aplicar_presence_penalty_lote_bf16=1,
            mk_fn_marcar_presenca_aceitos_lote=1,
        )
        m._hg_bufs = {"dflash2_taps_alvo": torch.ones((8, 16), dtype=torch.bfloat16)}
        m._dflash2_motor = SimpleNamespace(
            dim_ctx=16,
            dispositivo=torch.device("cpu"),
            atualizar_contexto_prefill=_prefill_df_falso,
        )
        m._dflash2_staging = {}
        m._dflash2_max_b = 2
        m._dflash2_al_min = 2.7
        m._dflash2_razao_mtp3 = 0.0
        m._dflash2_al_piso_relativo = 0.0
        m._dflash2_sonda_rapida_1passo = True
        m._dflash2_histerese_passos_min = 4
        m._dflash2_rehabilitar_cooldown_base = 2
        m._dflash2_rehabilitar_cooldown_max = 64
        m._dflash2_rehabilitar_sonda_passos = 2
        m._total_slots_dflash2_rebaixados_histerese = 0
        m._total_repromocoes_dflash2 = 0
        m._total_repromocoes_dflash2_sucesso = 0

        S = EstadoSlotMI300(slot_id=0, dflash2_valido=True, dflash2_pos_base=100, dflash2_pos_sinc=120)
        # 1º passo ruim (aceitos=2 <= 2) -> aborta no passo 1 com cooldown_base=2!
        self.assertTrue(m._atualizar_histerese_dflash2_slot(S, 2))
        self.assertTrue(S.dflash2_rebaixado)
        self.assertEqual(S.dflash2_cooldown_mtp, 2)
        self.assertEqual(S.dflash2_rebaixamentos_consecutivos, 1)
        self.assertEqual(m._total_slots_dflash2_rebaixados_histerese, 1)

        # Cumpre 2 passos MTP3 acumulando 6 taps e chama o `_preparar_repromocao_dflash2_trabalhos` real (A12)!
        pos_cursor = 120
        trab = SimpleNamespace(
            estado=S,
            pos_atual=pos_cursor,
            temperatura=0.0,
            presence_penalty=0.0,
            dflash2_bloco_ids=[9],
            dflash2_cand_ids=None,
            dflash2_q_probs=None,
        )
        for p_idx in range(2):
            pronto = m._registrar_taps_mtp3_para_dflash2([trab], 1, 4, [3], [pos_cursor])
            pos_cursor += 3
            self.assertEqual(pronto, p_idx == 1)
        trab.pos_atual = pos_cursor
        self.assertTrue(m._preparar_repromocao_dflash2_trabalhos([trab], 1, 8))
        self.assertEqual(chamadas_flush[-1], ((6, 16), 0, 20))
        self.assertEqual(S.dflash2_pos_sinc, 126)
        self.assertEqual(S.dflash2_taps_pend_n, 0)
        self.assertTrue(S.dflash2_sonda_ativa)
        self.assertFalse(S.dflash2_rebaixado)
        self.assertEqual(S.dflash2_passos_slot, 0)
        self.assertEqual(S.dflash2_sonda_soma_al, 0)
        self.assertEqual(m._total_repromocoes_dflash2, 1)

        # A18: 1º passo da re-sonda com `aceitos=2 <= 2` aborta imediatamente no passo 1 e dobra o cooldown (`2 -> 4`)!
        self.assertTrue(m._atualizar_histerese_dflash2_slot(S, 2))
        self.assertFalse(S.dflash2_sonda_ativa)
        self.assertTrue(S.dflash2_rebaixado)
        self.assertEqual(S.dflash2_rebaixamentos_consecutivos, 2)
        self.assertEqual(S.dflash2_cooldown_mtp, 4)
        pos_cursor += 2
        S.dflash2_pos_sinc = pos_cursor

        # Cumpre os 4 passos de cooldown dobrado em MTP3 e re-promove novamente pela rotina real!
        for p_idx in range(4):
            pronto2 = m._registrar_taps_mtp3_para_dflash2([trab], 1, 4, [2], [pos_cursor])
            pos_cursor += 2
            self.assertEqual(pronto2, p_idx == 3)
        trab.pos_atual = pos_cursor
        self.assertTrue(m._preparar_repromocao_dflash2_trabalhos([trab], 1, 8))
        self.assertEqual(chamadas_flush[-1], ((8, 16), 0, 28))
        self.assertTrue(S.dflash2_sonda_ativa)
        self.assertEqual(S.dflash2_passos_slot, 0)
        self.assertEqual(m._total_repromocoes_dflash2, 2)

        # 2 passos bons na re-sonda (4 e 4 -> média 4.0 >= 2.7) -> confirma re-promoção!
        self.assertFalse(m._atualizar_histerese_dflash2_slot(S, 4))
        self.assertTrue(S.dflash2_sonda_ativa)
        self.assertFalse(m._atualizar_histerese_dflash2_slot(S, 4))
        self.assertFalse(S.dflash2_sonda_ativa)
        self.assertFalse(S.dflash2_rebaixado)
        self.assertEqual(S.dflash2_passos_slot, 2)
        self.assertEqual(m._total_repromocoes_dflash2_sucesso, 1)

        # Passo normal imediatamente seguinte com `aceitos=2` NÃO pode disparar aborto falso de 1 passo!
        self.assertFalse(m._atualizar_histerese_dflash2_slot(S, 2))
        self.assertFalse(S.dflash2_rebaixado)
        self.assertEqual(S.dflash2_passos_slot, 3)

    def test_config_ple_hibrida_e_teto_paginas_flash(self) -> None:
        """Valida parsing e limites fail-loud de `FLASH_PLE_MODO`, `FLASH_PLE_RESERVA_HBM3_GIB` e `FLASH_PAGINAS_POOL_QSA_TETO`.

        @return None
        @llmdoc Cobre os contratos de configuração da Frente `#3`.
        """
        limpo_env = {k: v for k, v in os.environ.items() if not k.startswith("FLASH_PLE_") and k != "FLASH_PAGINAS_POOL_QSA_TETO"}
        with mock.patch.dict(os.environ, limpo_env, clear=True):
            modo, res_gib, max_gib = _interpretar_flash_ple_config()
            self.assertEqual(modo, "auto")
            self.assertAlmostEqual(res_gib, 8.0)
            self.assertIsNone(max_gib)
            self.assertEqual(_resolver_teto_paginas_qsa_flash(), PAGINAS_POOL_QSA_TETO)

        with mock.patch.dict(os.environ, {"FLASH_PLE_MODO": "ram"}, clear=False):
            modo_r, _, _ = _interpretar_flash_ple_config()
            self.assertEqual(modo_r, "ram")

        with mock.patch.dict(
            os.environ,
            {
                "FLASH_PLE_MODO": "hbm3",
                "FLASH_PLE_RESERVA_HBM3_GIB": "3.0",
                "FLASH_PLE_HBM3_MAX_GIB": "24.0",
                "FLASH_PAGINAS_POOL_QSA_TETO": "24576",
            },
            clear=False,
        ):
            modo_h, res_h, max_h = _interpretar_flash_ple_config()
            self.assertEqual(modo_h, "hbm3")
            self.assertAlmostEqual(res_h, 3.0)
            self.assertAlmostEqual(max_h, 24.0)
            self.assertEqual(_resolver_teto_paginas_qsa_flash(), 24576)

        with mock.patch.dict(os.environ, {"FLASH_PLE_MODO": "foo"}, clear=False):
            with self.assertRaises(ValueError):
                _interpretar_flash_ple_config()
        with mock.patch.dict(os.environ, {"FLASH_PLE_MODO": "auto", "FLASH_PLE_RESERVA_HBM3_GIB": "0.1"}, clear=False):
            with self.assertRaises(ValueError):
                _interpretar_flash_ple_config()
        with mock.patch.dict(os.environ, {"FLASH_PAGINAS_POOL_QSA_TETO": "8"}, clear=False):
            with self.assertRaises(ValueError):
                _resolver_teto_paginas_qsa_flash()

        # A9, A10 e A11: guardas fail-loud em modo PLE híbrido parcial e pós-MADV_DONTNEED.
        tab_mock = TabelaPLEHostRegistrada(1024, 160)
        try:
            tab_mock.linhas_hbm3 = 512
            # Sem madvise confirmado, `bytes_ram_ativos` reporta o RSS integral (`total_bytes`).
            self.assertEqual(tab_mock.bytes_ram_ativos, tab_mock.total_bytes)
            with self.assertRaises(RuntimeError):
                _ = tab_mock.ponteiro_device
            tab_mock._ram_prefixo_liberada = True
            self.assertEqual(tab_mock.bytes_ram_ativos, 512 * 160)
            with self.assertRaises(RuntimeError):
                _ = tab_mock.array_u8
        finally:
            tab_mock.fechar()

        # A9: `_aplicar_ple_camada1` recusa cair em kernel legado ou NumPy quando `linhas_ple_hbm3 > 0`.
        x_cpu = torch.zeros((2, 10240), dtype=torch.bfloat16)
        with self.assertRaises(RuntimeError):
            _aplicar_ple_camada1(
                torch,
                x_cpu,
                prompt_ids=[1, 2],
                inicio_pos=0,
                fim_pos=2,
                slot=0,
                pesos_gpu={},
                buffers_gpu={},
                tabela_ple_u8=None,
                lut_ple_bf16=torch.zeros((256,), dtype=torch.bfloat16),
                mult_u64=np.ones((3,), dtype=np.uint64),
                sizes_i64=np.ones((16,), dtype=np.int64),
                offs_i64=np.zeros((16,), dtype=np.int64),
                ptr_ple_device=1234,
                ptr_ple_hbm3=5678,
                linhas_ple_hbm3=512,
                total_linhas_ple=1024,
                hist_conv_entrada=None,
                atualizar_pools=False,
            )

        # A10: `_aplicar_ple_hipgraph_flash` recusa cair em `mk_fn_ple_hash_gather_batched_bf16` quando `linhas_hbm3 > 0`.
        m_ple = MotorStandaloneMI300.__new__(MotorStandaloneMI300)
        m_ple._lib_flash_decode = SimpleNamespace(mk_fn_ple_hash_gather_batched_bf16=lambda *_a: 0)
        m_ple.pesos_gpu = {}
        m_ple.tabela_ple = SimpleNamespace(linhas_hbm3=512, total_linhas=1024, ponteiro_hbm3=1, ponteiro_device_cauda=2)
        with self.assertRaises(RuntimeError):
            m_ple._aplicar_ple_hipgraph_flash(None, 1, 1, {}, 0)

    def test_raw_key_cache_cauda_eager_0ulp_e_economia_tier2(self) -> None:
        """Prova `0-ULP` no caminho PyTorch eager de `_aplicar_bloco_qsa` entre `raw_key_cache` paginado e circular `[slots, 64, 128]`.

        @return None
        @llmdoc Verifica fronteiras não-múltiplas de 4 (`chunks = [5, 2, 7, 67, 3]`) e a redução exata de `-10,81%` por página KV.
        """
        torch.manual_seed(1234)
        p = "model.layers.3.self_attn"
        pesos = {
            f"{p}.qkv_proj.weight": torch.randn((13312, 64), dtype=torch.bfloat16) * 0.05,
            f"{p}.indexer.index_qk_proj.weight": torch.randn((640, 64), dtype=torch.bfloat16) * 0.05,
            f"{p}.q_norm.weight": torch.randn((256,), dtype=torch.bfloat16) * 0.05,
            f"{p}.k_norm.weight": torch.randn((256,), dtype=torch.bfloat16) * 0.05,
            f"{p}.indexer.q_layernorm.weight": torch.randn((128,), dtype=torch.bfloat16) * 0.05,
            f"{p}.indexer.k_layernorm.weight": torch.randn((128,), dtype=torch.bfloat16) * 0.05,
            f"{p}.o_proj.weight": torch.randn((64, 6144), dtype=torch.bfloat16) * 0.05,
        }
        cos_cache = torch.randn((128, 32), dtype=torch.bfloat16)
        sin_cache = torch.randn((128, 32), dtype=torch.bfloat16)
        paginas_slot = torch.tensor([3, 1, 4, 0, 2, 5], dtype=torch.int64)

        def _criar_bufs(usar_cauda: bool) -> dict[str, torch.Tensor]:
            return {
                f"{p}.k_cache": torch.zeros((7, 16, 2, 256), dtype=torch.bfloat16),
                f"{p}.v_cache": torch.zeros((7, 16, 2, 256), dtype=torch.bfloat16),
                f"{p}.raw_key_cache": (
                    torch.zeros((3, 64, 128), dtype=torch.bfloat16)
                    if usar_cauda
                    else torch.zeros((7, 16, 1, 128), dtype=torch.bfloat16)
                ),
                f"{p}.compressed_key_cache": torch.zeros((7, 4, 1, 128), dtype=torch.bfloat16),
            }

        bufs_pag = _criar_bufs(usar_cauda=False)
        bufs_cauda = _criar_bufs(usar_cauda=True)

        pos = 0
        for tam in (5, 2, 7, 67, 3):
            mixed = torch.randn((tam, 64), dtype=torch.bfloat16)
            out_pag = _aplicar_bloco_qsa(
                torch,
                mixed,
                prefixo_camada=p,
                inicio_pos=pos,
                pagina_base=0,
                pesos_gpu=pesos,
                buffers_gpu=bufs_pag,
                cos_cache=cos_cache,
                sin_cache=sin_cache,
                paginas_slot=paginas_slot,
                slot=1,
            )
            out_cauda = _aplicar_bloco_qsa(
                torch,
                mixed,
                prefixo_camada=p,
                inicio_pos=pos,
                pagina_base=0,
                pesos_gpu=pesos,
                buffers_gpu=bufs_cauda,
                cos_cache=cos_cache,
                sin_cache=sin_cache,
                paginas_slot=paginas_slot,
                slot=1,
            )
            self.assertTrue(
                torch.equal(out_pag.view(torch.int16), out_cauda.view(torch.int16)),
                f"Divergência em out_proj no chunk pos={pos}, tam={tam}",
            )
            self.assertTrue(
                torch.equal(
                    bufs_pag[f"{p}.compressed_key_cache"].view(torch.int16),
                    bufs_cauda[f"{p}.compressed_key_cache"].view(torch.int16),
                ),
                f"Divergência em compressed_key_cache no chunk pos={pos}, tam={tam}",
            )
            # Slots vizinhos 0 e 2 permanecem 100% intocados.
            self.assertEqual(int(bufs_cauda[f"{p}.raw_key_cache"][0].abs().sum().item()), 0)
            self.assertEqual(int(bufs_cauda[f"{p}.raw_key_cache"][2].abs().sum().item()), 0)
            pos += tam

        # Verifica separação `_mapa_kv_qsa` vs `_mapa_estados_gdn_ple` e redução exata de -10,81% (40 KiB / 37 KiB -> 33/37).
        m_q4 = MotorQwen4MI300.__new__(MotorQwen4MI300)
        m_q4._prefixos_qsa = (p,)
        m_q4._raw_key_cauda_por_slot = False
        m_q4.estados_gpu = {
            f"{p}.k_cache": torch.zeros((2, 16, 2, 256), dtype=torch.bfloat16),
            f"{p}.v_cache": torch.zeros((2, 16, 2, 256), dtype=torch.bfloat16),
            f"{p}.raw_key_cache": torch.zeros((2, 16, 128), dtype=torch.bfloat16),
            f"{p}.compressed_key_cache": torch.zeros((2, 4, 128), dtype=torch.bfloat16),
            "model.layers.1.ple.ple_ngram_state": torch.full((2, 2), EOS_PLE, dtype=torch.int64),
            "model.layers.1.ple.ple_conv_state": torch.zeros((2, 8, 9), dtype=torch.bfloat16),
        }
        for c in CAMADAS_GDN_QWEN4:
            pg = f"model.layers.{c}.linear_attn"
            m_q4.estados_gpu[f"{pg}.estado_S"] = torch.zeros((2, 1, 2, 2), dtype=torch.float32)
            m_q4.estados_gpu[f"{pg}.conv_state"] = torch.zeros((2, 8, 3), dtype=torch.bfloat16)

        bytes_pag_antes = sum(int(t[0].numel()) * int(t.element_size()) for t in m_q4._mapa_kv_qsa().values())
        self.assertEqual(bytes_pag_antes, 37888)  # 37 KiB por página por camada QSA

        m_q4._raw_key_cauda_por_slot = True
        m_q4.estados_gpu[f"{p}.raw_key_cache"] = torch.zeros((2, 64, 128), dtype=torch.bfloat16)
        bytes_pag_depois = sum(int(t[0].numel()) * int(t.element_size()) for t in m_q4._mapa_kv_qsa().values())
        self.assertEqual(bytes_pag_depois, 33792)  # 33 KiB (-4 KiB = -10,8108%!)
        self.assertNotIn(f"{p}.raw_key_cache", m_q4._mapa_kv_qsa())
        self.assertIn(f"{p}.raw_key_cache", m_q4._mapa_estados_gdn_ple(slot_id=0))


@unittest.skipUnless(_tem_gpu_e_sos(), "Requer GPU MI300X + binários compilados em build/gfx942")
class TestPacoteEstrutural0ULPSilicioMI300X(unittest.TestCase):
    """Provas diretas em silício MI300X (`0-ULP` + fail-loud D-R32-1) para `#1`, `#3` e `#4`.

    @llmdoc Invoca `prefill.so`, `qwen4_decode.so` e `flash_decode.so` reais via `ctypes` na GPU.
    """

    @classmethod
    def setUpClass(cls) -> None:
        """Carrega as 3 bibliotecas `.so` compiladas de `build/gfx942`.

        @return None
        @llmdoc Falha alto se qualquer símbolo novo do pacote estrutural estiver ausente.
        """
        cls.lib_pre = _obter_lib_prefill_hip(exigir=True)
        cls.lib_q4, _ = _carregar_lib_qwen4_decode(PASTA_BUILD_GFX942, lambda _m: None)
        cls.lib_fn, _, _ = _carregar_lib_flash_decode(PASTA_BUILD_GFX942, exigir=True)
        assert cls.lib_pre is not None and cls.lib_q4 is not None and cls.lib_fn is not None

    def test_frente1_poda2_topk_l9_a_l16_paridade_0ulp_gpu(self) -> None:
        """Prova paridade `0-ULP` bit-a-bit de `CABECA-PODA Top-K` em `L in (9, 12, 16)` com `Block=1024`, `V=20480` e `n_split=32`.

        @return None
        @llmdoc Valida Qwen4 (`H=2048`) e Flash-Next (`H=2560`) com `n_blks_lev=40 >= 32`, `max_vals_blks` exato, `top_k=20` e `pp=0.5`.
        """
        dev = torch.device("cuda:0")
        stream_vp = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        V = 20480
        n_slots = 4
        n_tiles = (V + 15) // 16
        n_blks_poda = min(n_tiles, 304)

        for nome, H in (("qwen4", 2048), ("flash", 2560)):
            rng = np.random.default_rng(901 if nome == "qwen4" else 902)
            w_np = rne_bf16_f32_np(rng.standard_normal((V, H), dtype=np.float32) * np.float32(0.08))
            poda = gerar_poda2_np(w_np, empacotar_layout=(nome == "flash"))
            w_bf16 = torch.from_numpy(rne_bf16_u16_np(w_np).view(np.int16)).to(device=dev).view(torch.bfloat16).contiguous()
            q8_gpu = torch.from_numpy(
                poda["q8_empacotado"] if nome == "flash" else poda["q8"]
            ).to(device=dev).contiguous()
            esc_gpu = torch.from_numpy(poda["escala"]).to(device=dev).contiguous()
            cota_gpu = torch.from_numpy(poda["cota"]).to(device=dev).contiguous()

            v_words = (V + 31) // 32
            pres_bits = torch.zeros((n_slots, v_words), device=dev, dtype=torch.int32)
            pres_bits[:, 0] = 0x55AA55AA
            pres_bits[:, 3] = 0x0F0F0F0F
            pres_np_u32 = pres_bits.cpu().numpy().view(np.uint32)
            vistos_slot: dict[int, set[int]] = {}
            for s_i in range(n_slots):
                vs: set[int] = set()
                for w_idx in (0, 3):
                    word = int(pres_np_u32[s_i, w_idx])
                    for bit in range(32):
                        if (word >> bit) & 1:
                            vs.add(w_idx * 32 + bit)
                vistos_slot[s_i] = vs

            for B_ef, T in ((3, 3), (3, 4), (4, 4)):
                L = B_ef * T  # L in (9, 12, 16)
                mixed_np = rne_bf16_f32_np(rng.standard_normal((L, H), dtype=np.float32) * np.float32(0.5))
                mixed = torch.from_numpy(rne_bf16_u16_np(mixed_np).view(np.int16)).to(device=dev).view(torch.bfloat16).contiguous()
                logits_ref = torch.empty((L, V), device=dev, dtype=torch.bfloat16)
                n_blks_lev = min((V + 511) // 512, 304)
                self.assertGreaterEqual(n_blks_lev, 32)
                max_blks_ref = torch.empty((L, n_blks_lev), device=dev, dtype=torch.float32)

                slot_ids = torch.arange(B_ef, device=dev, dtype=torch.int32)
                tk_g = torch.full((B_ef,), 20, device=dev, dtype=torch.int32)
                gr_g = torch.zeros((B_ef,), device=dev, dtype=torch.int32)
                pp_vals = [0.5, 0.0, -0.35, 0.5][:B_ef]
                pp_lote = torch.tensor(pp_vals, device=dev, dtype=torch.float32)

                tile_sup_g = torch.empty((L, n_tiles), device=dev, dtype=torch.float32)
                wave_lmax_g = torch.empty((L, n_blks_poda * 16), device=dev, dtype=torch.float32)
                cand_tiles_g = torch.empty((L, n_tiles), device=dev, dtype=torch.int32)
                cand_cnt_g = torch.empty((L,), device=dev, dtype=torch.int32)
                logits_poda = torch.empty((L, V), device=dev, dtype=torch.bfloat16)
                max_blks_poda = torch.empty((L, n_blks_lev), device=dev, dtype=torch.float32)
                ids_spec_np = np.arange(10, 10 + L, dtype=np.int64).reshape(B_ef, T)

                if nome == "qwen4":
                    ids_spec = torch.arange(10, 10 + L, device=dev, dtype=torch.int64)
                    self.assertEqual(
                        self.lib_q4.mk_q4_lm_head_logits_lote_bf16(
                            mixed.data_ptr(), w_bf16.data_ptr(), logits_ref.data_ptr(),
                            max_blks_ref.data_ptr(), L, V, stream_vp,
                        ),
                        0,
                    )
                    self.assertEqual(
                        self.lib_q4.mk_q4_aplicar_presence_penalty_lote_bf16(
                            logits_ref.data_ptr(), max_blks_ref.data_ptr(), pres_bits.data_ptr(),
                            ids_spec.data_ptr(), 1, slot_ids.data_ptr(), pp_lote.data_ptr(),
                            B_ef, T, n_slots, V, stream_vp,
                        ),
                        0,
                    )
                    rc_p = self.lib_q4.mk_q4_lm_head_poda2_topk_logits_bf16(
                        mixed.data_ptr(), w_bf16.data_ptr(), q8_gpu.data_ptr(),
                        esc_gpu.data_ptr(), cota_gpu.data_ptr(),
                        tile_sup_g.data_ptr(), wave_lmax_g.data_ptr(),
                        cand_tiles_g.data_ptr(), cand_cnt_g.data_ptr(),
                        logits_poda.data_ptr(), max_blks_poda.data_ptr(),
                        slot_ids.data_ptr(), 0, tk_g.data_ptr(), gr_g.data_ptr(),
                        pres_bits.data_ptr(), ids_spec.data_ptr(),
                        1, T, 1, pp_lote.data_ptr(), B_ef, T, n_slots, V, stream_vp,
                    )
                else:
                    ids_spec_i32 = torch.arange(10, 10 + L, device=dev, dtype=torch.int32)
                    self.assertEqual(
                        self.lib_fn.mk_fn_lm_head_logits_bf16(
                            ctypes.c_void_p(mixed.data_ptr()), ctypes.c_void_p(w_bf16.data_ptr()),
                            ctypes.c_void_p(logits_ref.data_ptr()), ctypes.c_void_p(max_blks_ref.data_ptr()),
                            L, V, stream_vp,
                        ),
                        0,
                    )
                    self.assertEqual(
                        self.lib_fn.mk_fn_aplicar_presence_penalty_lote_bf16(
                            ctypes.c_void_p(logits_ref.data_ptr()), ctypes.c_void_p(max_blks_ref.data_ptr()),
                            ctypes.c_void_p(pres_bits.data_ptr()), ctypes.c_void_p(ids_spec_i32.data_ptr()),
                            ctypes.c_void_p(slot_ids.data_ptr()), ctypes.c_void_p(pp_lote.data_ptr()),
                            B_ef, T, n_slots, V, stream_vp,
                        ),
                        0,
                    )
                    rc_p = self.lib_fn.mk_fn_lm_head_poda2_topk_logits_bf16(
                        ctypes.c_void_p(mixed.data_ptr()), ctypes.c_void_p(q8_gpu.data_ptr()),
                        ctypes.c_void_p(esc_gpu.data_ptr()), ctypes.c_void_p(cota_gpu.data_ptr()),
                        ctypes.c_void_p(w_bf16.data_ptr()), ctypes.c_void_p(tile_sup_g.data_ptr()),
                        ctypes.c_void_p(wave_lmax_g.data_ptr()), ctypes.c_void_p(cand_tiles_g.data_ptr()),
                        ctypes.c_void_p(cand_cnt_g.data_ptr()), ctypes.c_void_p(logits_poda.data_ptr()),
                        ctypes.c_void_p(max_blks_poda.data_ptr()), ctypes.c_void_p(slot_ids.data_ptr()),
                        None, None, ctypes.c_void_p(tk_g.data_ptr()), ctypes.c_void_p(gr_g.data_ptr()),
                        ctypes.c_void_p(pres_bits.data_ptr()), ctypes.c_void_p(ids_spec_i32.data_ptr()),
                        T, 1, ctypes.c_void_p(pp_lote.data_ptr()), B_ef, T, n_slots, V, stream_vp,
                    )

                self.assertEqual(rc_p, 0)
                torch.cuda.synchronize()

                ref_cpu = logits_esparsos_poda2_topk_pp_np(
                    mixed_np,
                    w_np,
                    poda["q8"],
                    poda["escala"],
                    poda["cota"],
                    np.full((B_ef,), 20, dtype=np.int32),
                    np.asarray(pp_vals, dtype=np.float32),
                    greedy_por_req=np.zeros((B_ef,), dtype=bool),
                    slot_ids_por_req=np.arange(B_ef, dtype=np.int32),
                    n_slots=n_slots,
                    tokens_vistos_por_req=[vistos_slot[b] for b in range(B_ef)],
                    ids_spec_por_req=ids_spec_np,
                    t_passo=T,
                    usar_ancora_zero=True,
                    n_blks=n_blks_lev if nome == "qwen4" else n_blks_poda,
                    n_split=32,
                    n_blks_lev=n_blks_lev,
                    modo_particao=nome,
                )
                np.testing.assert_array_equal(max_blks_poda.cpu().numpy(), ref_cpu["max_vals_blks"])

                for l_i in range(L):
                    vals_ref, idx_top20 = torch.topk(logits_ref[l_i].float(), k=20, largest=True, sorted=True)
                    vals_poda, _ = torch.topk(logits_poda[l_i].float(), k=20, largest=True, sorted=True)
                    self.assertTrue(
                        torch.equal(
                            logits_ref[l_i, idx_top20].view(torch.int16),
                            logits_poda[l_i, idx_top20].view(torch.int16),
                        ),
                        f"{nome} L={L} linha={l_i}: divergência > 0-ULP nos top-20 logits!",
                    )
                    self.assertTrue(torch.equal(vals_ref, vals_poda), f"{nome} L={L} linha={l_i}: top-20 valores divergem!")

    def test_frente3_ple_hibrido_hbm3_ram_0ulp_e_dr32_1_gpu(self) -> None:
        """Prova paridade `0-ULP` bit-exata de PLE híbrido (`0%`, `50%` e `100%` HBM3) em decode e prefill + OOB `0x7FC0`.

        @return None
        @llmdoc Testa `TabelaPLEHostRegistrada.configurar_hibrido_hbm3`, `mk_fn_ple_hash_gather_hibrido_batched_bf16`
                e `mk_ple_hash_gather_hibrido_dequant_bf16`.
        """
        dev = torch.device("cuda:0")
        stream_i = torch.cuda.current_stream().cuda_stream
        stream_vp = ctypes.c_void_p(stream_i)
        rng = np.random.default_rng(20261218)

        total_linhas = 4 * 131072  # 524.288 linhas (80 MiB) múltiplas do bloco de 20 MiB (16 cabeças × 32.768)
        arr_orig = rng.integers(0, 127, size=(total_linhas, 160), dtype=np.uint8)
        lut = (torch.arange(256, device=dev, dtype=torch.float32) * 0.01 - 1.28).to(torch.bfloat16).contiguous()
        mult_np = np.array([131, 137, 149], dtype=np.uint64)
        sizes_np = np.array([32768] * 16, dtype=np.int64)
        offs_np = np.array([i * 32768 for i in range(16)], dtype=np.int64)

        mult_gpu = torch.from_numpy(mult_np.view(np.int64)).to(device=dev).contiguous()
        sizes_gpu = torch.from_numpy(sizes_np).to(device=dev).contiguous()
        offs_gpu = torch.from_numpy(offs_np).to(device=dev).contiguous()

        B, T = 4, 4
        L = B * T
        ids_ext_dec = torch.randint(0, 50000, (B, T + 2), device=dev, dtype=torch.int64)
        ids_ext_pre = torch.randint(0, 50000, (L + 2,), device=dev, dtype=torch.int64)

        # Referência 100% RAM mapped (16 cabeças × 160 colunas = 2560 BF16 por token).
        tab_ref = TabelaPLEHostRegistrada(total_linhas, 160)
        np.copyto(tab_ref.array_u8, arr_orig)
        out_dec_ref = torch.empty((L, 2560), device=dev, dtype=torch.bfloat16)
        out_pre_ref = torch.empty((L, 2560), device=dev, dtype=torch.bfloat16)
        try:
            tab_ref.registrar_gpu()
            rc_dr = self.lib_fn.mk_fn_ple_hash_gather_batched_bf16(
                ctypes.c_void_p(ids_ext_dec.data_ptr()),
                ctypes.c_void_p(tab_ref.ponteiro_device),
                ctypes.c_void_p(lut.data_ptr()),
                ctypes.c_void_p(mult_gpu.data_ptr()),
                ctypes.c_void_p(sizes_gpu.data_ptr()),
                ctypes.c_void_p(offs_gpu.data_ptr()),
                ctypes.c_void_p(out_dec_ref.data_ptr()),
                B,
                T,
                stream_vp,
            )
            self.assertEqual(rc_dr, 0)
            rc_pr = self.lib_pre.mk_ple_hash_gather_dequant_bf16(
                ids_ext_pre.data_ptr(),
                tab_ref.ponteiro_device,
                lut.data_ptr(),
                mult_gpu.data_ptr(),
                sizes_gpu.data_ptr(),
                offs_gpu.data_ptr(),
                out_pre_ref.data_ptr(),
                L,
                stream_i,
            )
            self.assertEqual(rc_pr, 0)
            torch.cuda.synchronize()

            # Caso A: 50% HBM3 (262.144 linhas = 40 MiB HBM3 + 40 MiB cauda RAM) e Caso B: 100% HBM3 (80 MiB HBM3 + 0 RAM).
            for alvo_linhas_hbm3, esp_linhas_hbm3 in ((262144, 262144), (total_linhas, total_linhas)):
                tab_h = TabelaPLEHostRegistrada(total_linhas, 160)
                np.copyto(tab_h.array_u8, arr_orig)
                try:
                    tab_h.configurar_hibrido_hbm3(torch, alvo_linhas_hbm3)
                    self.assertEqual(tab_h.linhas_hbm3, esp_linhas_hbm3)
                    if esp_linhas_hbm3 == total_linhas:
                        self.assertEqual(tab_h.ponteiro_device_cauda, 0)
                        self.assertEqual(tab_h.bytes_ram_ativos, 0)
                    else:
                        self.assertNotEqual(tab_h.ponteiro_device_cauda, 0)

                    out_dec_h = torch.empty_like(out_dec_ref)
                    rc_dh = self.lib_fn.mk_fn_ple_hash_gather_hibrido_batched_bf16(
                        ctypes.c_void_p(ids_ext_dec.data_ptr()),
                        ctypes.c_void_p(tab_h.ponteiro_hbm3),
                        ctypes.c_void_p(tab_h.ponteiro_device_cauda),
                        ctypes.c_void_p(lut.data_ptr()),
                        ctypes.c_void_p(mult_gpu.data_ptr()),
                        ctypes.c_void_p(sizes_gpu.data_ptr()),
                        ctypes.c_void_p(offs_gpu.data_ptr()),
                        ctypes.c_void_p(out_dec_h.data_ptr()),
                        ctypes.c_uint64(tab_h.total_linhas),
                        ctypes.c_uint64(tab_h.linhas_hbm3),
                        B,
                        T,
                        stream_vp,
                    )
                    self.assertEqual(rc_dh, 0)

                    out_pre_h = torch.empty_like(out_pre_ref)
                    rc_ph = self.lib_pre.mk_ple_hash_gather_hibrido_dequant_bf16(
                        ids_ext_pre.data_ptr(),
                        tab_h.ponteiro_hbm3,
                        tab_h.ponteiro_device_cauda,
                        lut.data_ptr(),
                        mult_gpu.data_ptr(),
                        sizes_gpu.data_ptr(),
                        offs_gpu.data_ptr(),
                        out_pre_h.data_ptr(),
                        tab_h.total_linhas,
                        tab_h.linhas_hbm3,
                        L,
                        stream_i,
                    )
                    self.assertEqual(rc_ph, 0)
                    torch.cuda.synchronize()

                    self.assertTrue(torch.equal(out_dec_ref.view(torch.int16), out_dec_h.view(torch.int16)))
                    self.assertTrue(torch.equal(out_pre_ref.view(torch.int16), out_pre_h.view(torch.int16)))

                    if esp_linhas_hbm3 < total_linhas:
                        # A10/A11: `ponteiro_device` e `array_u8` falham alto na tabela híbrida parcial pós-madvise.
                        with self.assertRaises(RuntimeError):
                            _ = tab_h.ponteiro_device
                        if tab_h._ram_prefixo_liberada:
                            with self.assertRaises(RuntimeError):
                                _ = tab_h.array_u8

                        # A16: fronteira exata `row_idx == linhas_hbm3 - 1` (cabeça 0) vs `row_idx == linhas_hbm3` (cabeça 1)!
                        sizes_borda = torch.ones_like(sizes_gpu)
                        offs_borda = torch.full_like(offs_gpu, esp_linhas_hbm3)
                        offs_borda[0] = esp_linhas_hbm3 - 1
                        offs_borda[1] = esp_linhas_hbm3
                        out_dec_b_ref = torch.empty_like(out_dec_ref)
                        out_dec_b_hib = torch.empty_like(out_dec_ref)
                        self.assertEqual(
                            self.lib_fn.mk_fn_ple_hash_gather_batched_bf16(
                                ctypes.c_void_p(ids_ext_dec.data_ptr()),
                                ctypes.c_void_p(tab_ref.ponteiro_device),
                                ctypes.c_void_p(lut.data_ptr()),
                                ctypes.c_void_p(mult_gpu.data_ptr()),
                                ctypes.c_void_p(sizes_borda.data_ptr()),
                                ctypes.c_void_p(offs_borda.data_ptr()),
                                ctypes.c_void_p(out_dec_b_ref.data_ptr()),
                                B, T, stream_vp,
                            ),
                            0,
                        )
                        self.assertEqual(
                            self.lib_fn.mk_fn_ple_hash_gather_hibrido_batched_bf16(
                                ctypes.c_void_p(ids_ext_dec.data_ptr()),
                                ctypes.c_void_p(tab_h.ponteiro_hbm3),
                                ctypes.c_void_p(tab_h.ponteiro_device_cauda),
                                ctypes.c_void_p(lut.data_ptr()),
                                ctypes.c_void_p(mult_gpu.data_ptr()),
                                ctypes.c_void_p(sizes_borda.data_ptr()),
                                ctypes.c_void_p(offs_borda.data_ptr()),
                                ctypes.c_void_p(out_dec_b_hib.data_ptr()),
                                ctypes.c_uint64(tab_h.total_linhas),
                                ctypes.c_uint64(tab_h.linhas_hbm3),
                                B, T, stream_vp,
                            ),
                            0,
                        )
                        out_pre_b_ref = torch.empty_like(out_pre_ref)
                        out_pre_b_hib = torch.empty_like(out_pre_ref)
                        self.assertEqual(
                            self.lib_pre.mk_ple_hash_gather_dequant_bf16(
                                ids_ext_pre.data_ptr(), tab_ref.ponteiro_device, lut.data_ptr(),
                                mult_gpu.data_ptr(), sizes_borda.data_ptr(), offs_borda.data_ptr(),
                                out_pre_b_ref.data_ptr(), L, stream_i,
                            ),
                            0,
                        )
                        self.assertEqual(
                            self.lib_pre.mk_ple_hash_gather_hibrido_dequant_bf16(
                                ids_ext_pre.data_ptr(), tab_h.ponteiro_hbm3, tab_h.ponteiro_device_cauda,
                                lut.data_ptr(), mult_gpu.data_ptr(), sizes_borda.data_ptr(), offs_borda.data_ptr(),
                                out_pre_b_hib.data_ptr(), tab_h.total_linhas, tab_h.linhas_hbm3, L, stream_i,
                            ),
                            0,
                        )
                        torch.cuda.synchronize()
                        self.assertTrue(torch.equal(out_dec_b_ref.view(torch.int16), out_dec_b_hib.view(torch.int16)))
                        self.assertTrue(torch.equal(out_pre_b_ref.view(torch.int16), out_pre_b_hib.view(torch.int16)))

                        # A16: Fail-loud D-R32-1 (`0x7FC0`) com tabela parcialmente promovida (`linhas_hbm3 > 0`) em decode E prefill!
                        offs_oob_h = offs_gpu + total_linhas
                        out_oob_dec_h = torch.zeros_like(out_dec_ref)
                        out_oob_pre_h = torch.zeros_like(out_pre_ref)
                        self.assertEqual(
                            self.lib_fn.mk_fn_ple_hash_gather_hibrido_batched_bf16(
                                ctypes.c_void_p(ids_ext_dec.data_ptr()),
                                ctypes.c_void_p(tab_h.ponteiro_hbm3),
                                ctypes.c_void_p(tab_h.ponteiro_device_cauda),
                                ctypes.c_void_p(lut.data_ptr()),
                                ctypes.c_void_p(mult_gpu.data_ptr()),
                                ctypes.c_void_p(sizes_gpu.data_ptr()),
                                ctypes.c_void_p(offs_oob_h.data_ptr()),
                                ctypes.c_void_p(out_oob_dec_h.data_ptr()),
                                ctypes.c_uint64(tab_h.total_linhas),
                                ctypes.c_uint64(tab_h.linhas_hbm3),
                                B, T, stream_vp,
                            ),
                            0,
                        )
                        self.assertEqual(
                            self.lib_pre.mk_ple_hash_gather_hibrido_dequant_bf16(
                                ids_ext_pre.data_ptr(), tab_h.ponteiro_hbm3, tab_h.ponteiro_device_cauda,
                                lut.data_ptr(), mult_gpu.data_ptr(), sizes_gpu.data_ptr(), offs_oob_h.data_ptr(),
                                out_oob_pre_h.data_ptr(), tab_h.total_linhas, tab_h.linhas_hbm3, L, stream_i,
                            ),
                            0,
                        )
                        torch.cuda.synchronize()
                        self.assertTrue(torch.isnan(out_oob_dec_h.float()).all())
                        self.assertTrue(torch.isnan(out_oob_pre_h.float()).all())
                finally:
                    tab_h.fechar()

            # Fail-loud D-R32-1: `offs` empurrando `row_idx >= total_linhas` -> `0x7FC0` (`qNaN` BF16).
            offs_oob = offs_gpu + total_linhas
            out_oob = torch.zeros_like(out_dec_ref)
            rc_oob = self.lib_fn.mk_fn_ple_hash_gather_hibrido_batched_bf16(
                ctypes.c_void_p(ids_ext_dec.data_ptr()),
                ctypes.c_void_p(0),
                ctypes.c_void_p(tab_ref.ponteiro_device),
                ctypes.c_void_p(lut.data_ptr()),
                ctypes.c_void_p(mult_gpu.data_ptr()),
                ctypes.c_void_p(sizes_gpu.data_ptr()),
                ctypes.c_void_p(offs_oob.data_ptr()),
                ctypes.c_void_p(out_oob.data_ptr()),
                ctypes.c_uint64(total_linhas),
                ctypes.c_uint64(0),
                B,
                T,
                stream_vp,
            )
            self.assertEqual(rc_oob, 0)
            torch.cuda.synchronize()
            self.assertTrue(torch.isnan(out_oob.float()).all())
        finally:
            tab_ref.fechar()

    def test_frente4_raw_key_cache_cauda_gpu_prefill_e_decode_0ulp_e_dr32_1(self) -> None:
        """Prova `0-ULP` bit-exato na GPU entre `raw_key_cache` paginado e circular `[n_slots, 64, 128]` em prefill + decode Qwen4/Flash.

        @return None
        @llmdoc Testa fronteiras `pos % 4 != 0`, `L = 71 > 64` no anel, `B = 1, T = 32` (`A1..A3`), `A4/A5` (`rc == -1`),
                rejeição especulativa (`aceitos < T`), `comp`/`qr`/`iq`/`k`/`v` `0-ULP` (`A13`), dummy `-1` e OOB `0x7FC0`.
        """
        dev = torch.device("cuda:0")
        stream_i = torch.cuda.current_stream().cuda_stream
        stream_vp = ctypes.c_void_p(stream_i)
        torch.manual_seed(404)

        # 1) Prefill HIP (`mk_qsa_prefill_norm_rope_scatter_bf16` + `mk_qsa_prefill_pool_comp_cauda_bf16`).
        HQ = 16
        d_qkv = (2 * HQ + 4) * 256
        n_pags = 32
        n_slots = 4
        slot_alvo = 2
        paginas_slot = torch.tensor([5, 2, 7, 0, 4, 1, 6, 3], device=dev, dtype=torch.int64)
        w_qn = (torch.randn((256,), device=dev) * 0.05).to(torch.bfloat16).contiguous()
        w_kn = (torch.randn((256,), device=dev) * 0.05).to(torch.bfloat16).contiguous()
        w_iqn = (torch.randn((128,), device=dev) * 0.05).to(torch.bfloat16).contiguous()
        w_ikn = (torch.randn((128,), device=dev) * 0.05).to(torch.bfloat16).contiguous()
        cos_c = torch.randn((256, 32), device=dev, dtype=torch.bfloat16).contiguous()
        sin_c = torch.randn((256, 32), device=dev, dtype=torch.bfloat16).contiguous()

        k_pag = torch.zeros((n_pags, 16, 2, 256), device=dev, dtype=torch.bfloat16)
        v_pag = torch.zeros((n_pags, 16, 2, 256), device=dev, dtype=torch.bfloat16)
        raw_pag = torch.zeros((n_pags, 16, 128), device=dev, dtype=torch.bfloat16)
        comp_pag = torch.zeros((n_pags, 4, 128), device=dev, dtype=torch.bfloat16)

        k_cau = torch.zeros_like(k_pag)
        v_cau = torch.zeros_like(v_pag)
        raw_cau = torch.zeros((n_slots, 64, 128), device=dev, dtype=torch.bfloat16)
        comp_cau = torch.zeros_like(comp_pag)

        # A4 & A5: validação fail-loud (`-1`) de `g_ini < (inicio_pos >> 2)` e `g_fim * 4 > inicio_pos + L`.
        idx_dummy = torch.zeros((8, 640), device=dev, dtype=torch.bfloat16)
        self.assertEqual(
            self.lib_pre.mk_qsa_prefill_pool_comp_cauda_bf16(
                raw_cau.data_ptr(), idx_dummy.data_ptr(), w_ikn.data_ptr(), cos_c.data_ptr(), sin_c.data_ptr(),
                paginas_slot.data_ptr(), comp_cau.data_ptr(), 0, 26, 100, 8, 640,
                slot_alvo, n_slots, 0, 1, 0, stream_i,
            ),
            -1,
        )
        self.assertEqual(
            self.lib_pre.mk_qsa_prefill_pool_comp_cauda_bf16(
                raw_cau.data_ptr(), idx_dummy.data_ptr(), w_ikn.data_ptr(), cos_c.data_ptr(), sin_c.data_ptr(),
                paginas_slot.data_ptr(), comp_cau.data_ptr(), 0, 2, 0, 5, 640,
                slot_alvo, n_slots, 0, 1, 0, stream_i,
            ),
            -1,
        )

        pos = 0
        # Soma = 3 + 2 + 7 + 71 + 2 = 85 (`85 % 4 == 1`, deixando `pos=84` pendente no anel para fechar no decode!).
        for L in (3, 2, 7, 71, 2):
            qkv = torch.randn((L, d_qkv), device=dev, dtype=torch.bfloat16).contiguous()
            idx_qk = torch.randn((L, 640), device=dev, dtype=torch.bfloat16).contiguous()
            q_pag = torch.empty((L, HQ, 256), device=dev, dtype=torch.bfloat16)
            iq_pag = torch.empty((L, 4, 128), device=dev, dtype=torch.bfloat16)
            q_cau = torch.empty_like(q_pag)
            iq_cau = torch.empty_like(iq_pag)

            g_ini = pos // 4
            g_fim = (pos + L) // 4

            self.assertEqual(
                self.lib_pre.mk_qsa_prefill_norm_rope_scatter_bf16(
                    qkv.data_ptr(), w_qn.data_ptr(), w_kn.data_ptr(),
                    cos_c[pos : pos + L].data_ptr(), sin_c[pos : pos + L].data_ptr(),
                    paginas_slot.data_ptr(), q_pag.data_ptr(), k_pag.data_ptr(), v_pag.data_ptr(),
                    idx_qk.data_ptr(), w_iqn.data_ptr(), raw_pag.data_ptr(), iq_pag.data_ptr(),
                    L, HQ, pos, 0, stream_i,
                ),
                0,
            )
            if g_fim > g_ini:
                self.assertEqual(
                    self.lib_pre.mk_qsa_prefill_pool_comp_bf16(
                        raw_pag.data_ptr(), w_ikn.data_ptr(), cos_c.data_ptr(), sin_c.data_ptr(),
                        paginas_slot.data_ptr(), comp_pag.data_ptr(), g_ini, g_fim, 0, 1, 0, stream_i,
                    ),
                    0,
                )

            self.assertEqual(
                self.lib_pre.mk_qsa_prefill_norm_rope_scatter_bf16(
                    qkv.data_ptr(), w_qn.data_ptr(), w_kn.data_ptr(),
                    cos_c[pos : pos + L].data_ptr(), sin_c[pos : pos + L].data_ptr(),
                    paginas_slot.data_ptr(), q_cau.data_ptr(), k_cau.data_ptr(), v_cau.data_ptr(),
                    idx_qk.data_ptr(), w_iqn.data_ptr(), 0, iq_cau.data_ptr(),
                    L, HQ, pos, 0, stream_i,
                ),
                0,
            )
            self.assertEqual(
                self.lib_pre.mk_qsa_prefill_pool_comp_cauda_bf16(
                    raw_cau.data_ptr(), idx_qk.data_ptr(), w_ikn.data_ptr(), cos_c.data_ptr(), sin_c.data_ptr(),
                    paginas_slot.data_ptr(), comp_cau.data_ptr(), g_ini, g_fim, pos, L, 640,
                    slot_alvo, n_slots, 0, 1, 0, stream_i,
                ),
                0,
            )
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(q_pag.view(torch.int16), q_cau.view(torch.int16)))
            self.assertTrue(torch.equal(iq_pag.view(torch.int16), iq_cau.view(torch.int16)))
            self.assertTrue(torch.equal(comp_pag.view(torch.int16), comp_cau.view(torch.int16)))
            # A17: verifica explicitamente que `raw_cau[slot_alvo]` recebeu os últimos `min(L, 64)` tokens em `(p & 63)`.
            n_c = min(L, 64)
            idx_anel = torch.arange(pos + L - n_c, pos + L, device=dev, dtype=torch.long) & 63
            self.assertTrue(
                torch.equal(
                    raw_cau[slot_alvo, idx_anel].view(torch.int16),
                    idx_qk[L - n_c : L, 512:640].view(torch.int16),
                )
            )
            pos += L

        # 2) Decode Qwen4 Batched + Rejeição especulativa (`aceitos = 1` de `T = 4` seguido de novo passo `T = 4`) + Dummy `-1`.
        # Páginas físicas disjuntas por faixa (0..7, 8..15, 16..23 e dummy 24) para não colidir escritas concorrentes!
        B = 4
        T = 4
        pag_stride = 8
        paginas_lote = torch.tensor(
            [
                [5, 2, 7, 0, 4, 1, 6, 3],
                [8, 9, 10, 11, 12, 13, 14, 15],
                [23, 22, 21, 20, 19, 18, 17, 16],
                [24, 24, 24, 24, 24, 24, 24, 24],
            ],
            device=dev,
            dtype=torch.int64,
        )
        mrope_zero = torch.zeros((B,), device=dev, dtype=torch.int32)
        slot_ids = torch.tensor([2, 0, 1, -1], device=dev, dtype=torch.int32)
        # Reaproveita o estado de `pos = 85` (`85 % 4 == 1`) no slot 2 (faixa 0), e posições não alinhadas a 4 nas faixas 1 e 2.
        for slot_s, pag_r, p_ini in ((0, paginas_lote[1], 5), (1, paginas_lote[2], 7)):
            for p_k in range(p_ini):
                vec_k = torch.randn((128,), device=dev, dtype=torch.bfloat16)
                sf = int(pag_r[p_k >> 4].item()) * 16 + (p_k & 15)
                raw_pag.view(-1, 128)[sf] = vec_k
                raw_cau[slot_s, p_k & 63] = vec_k

        k_cau.copy_(k_pag)
        v_cau.copy_(v_pag)
        comp_cau.copy_(comp_pag)
        raw_slot3_antes = raw_cau[3].clone()

        for pos_passo in ([85, 5, 7, 0], [86, 6, 9, 0], [87, 10, 11, 0]):
            pos_t = torch.tensor(pos_passo, device=dev, dtype=torch.int32)
            qkv_b = (torch.randn((B * T, 9216), device=dev) * 0.2).to(torch.bfloat16).contiguous()
            idx_b = (torch.randn((B * T, 640), device=dev) * 0.2).to(torch.bfloat16).contiguous()
            qr_p = torch.empty((B * T, 16, 256), device=dev, dtype=torch.bfloat16)
            iq_p = torch.empty((B * T, 4, 128), device=dev, dtype=torch.bfloat16)
            to_p = torch.empty((B * T, 16, 64, 256), device=dev, dtype=torch.float32)
            tm_p = torch.empty((B * T, 16, 64, 2), device=dev, dtype=torch.float32)
            out_p = torch.empty((B * T, 4096), device=dev, dtype=torch.bfloat16)

            qr_c = torch.empty_like(qr_p)
            iq_c = torch.empty_like(iq_p)
            to_c = torch.empty_like(to_p)
            tm_c = torch.empty_like(tm_p)
            out_c = torch.empty_like(out_p)

            self.assertEqual(
                self.lib_q4.mk_q4_qsa_batched_bf16(
                    qkv_b.data_ptr(), idx_b.data_ptr(), w_qn.data_ptr(), w_kn.data_ptr(),
                    w_iqn.data_ptr(), w_ikn.data_ptr(), cos_c.data_ptr(), sin_c.data_ptr(),
                    paginas_lote.data_ptr(), pos_t.data_ptr(), mrope_zero.data_ptr(),
                    qr_p.data_ptr(), iq_p.data_ptr(), k_pag.data_ptr(), v_pag.data_ptr(),
                    raw_pag.data_ptr(), comp_pag.data_ptr(), 0, 0,
                    to_p.data_ptr(), tm_p.data_ptr(), out_p.data_ptr(),
                    0, 256, pag_stride, 0, 0, 0, B, T, stream_vp,
                ),
                0,
            )
            self.assertEqual(
                self.lib_q4.mk_q4_qsa_batched_cauda_bf16(
                    qkv_b.data_ptr(), idx_b.data_ptr(), w_qn.data_ptr(), w_kn.data_ptr(),
                    w_iqn.data_ptr(), w_ikn.data_ptr(), cos_c.data_ptr(), sin_c.data_ptr(),
                    paginas_lote.data_ptr(), pos_t.data_ptr(), mrope_zero.data_ptr(),
                    qr_c.data_ptr(), iq_c.data_ptr(), k_cau.data_ptr(), v_cau.data_ptr(),
                    raw_cau.data_ptr(), comp_cau.data_ptr(), 0, 0,
                    to_c.data_ptr(), tm_c.data_ptr(), out_c.data_ptr(),
                    0, 256, pag_stride, 0, 0, 0, B, T,
                    slot_ids.data_ptr(), n_slots, stream_vp,
                ),
                0,
            )
            torch.cuda.synchronize()
            # A13: faixas ativas 0, 1, 2 (primeiras 3*T linhas e páginas 0..23) 100% 0-ULP em `out`, `qr`, `iq`, `k`, `v` e `comp`!
            self.assertTrue(torch.equal(out_p[: 3 * T].view(torch.int16), out_c[: 3 * T].view(torch.int16)))
            self.assertTrue(torch.equal(qr_p[: 3 * T].view(torch.int16), qr_c[: 3 * T].view(torch.int16)))
            self.assertTrue(torch.equal(iq_p[: 3 * T].view(torch.int16), iq_c[: 3 * T].view(torch.int16)))
            self.assertTrue(torch.equal(k_pag[:24].view(torch.int16), k_cau[:24].view(torch.int16)))
            self.assertTrue(torch.equal(v_pag[:24].view(torch.int16), v_cau[:24].view(torch.int16)))
            self.assertTrue(torch.equal(comp_pag[:24].view(torch.int16), comp_cau[:24].view(torch.int16)))
            self.assertTrue(torch.equal(raw_cau[3].view(torch.int16), raw_slot3_antes.view(torch.int16)))

        # 2b) A1 & A2: Qwen4 `B = 1, L = T = 32` com `pos_ini = 89` (`89 % 4 == 1`) provando zero corrida cross-CTA em `t = 29..31`!
        L32 = 32
        pos_b1 = torch.tensor([89], device=dev, dtype=torch.int32)
        slot_b1 = torch.tensor([2], device=dev, dtype=torch.int32)
        qkv_32 = (torch.randn((L32, 9216), device=dev) * 0.2).to(torch.bfloat16).contiguous()
        idx_32 = (torch.randn((L32, 640), device=dev) * 0.2).to(torch.bfloat16).contiguous()
        qr_32p = torch.empty((L32, 16, 256), device=dev, dtype=torch.bfloat16)
        iq_32p = torch.empty((L32, 4, 128), device=dev, dtype=torch.bfloat16)
        qr_32c = torch.empty_like(qr_32p)
        iq_32c = torch.empty_like(iq_32p)
        k_32p, v_32p, raw_32p, comp_32p = k_pag.clone(), v_pag.clone(), raw_pag.clone(), comp_pag.clone()
        k_32c, v_32c, raw_32c, comp_32c = k_cau.clone(), v_cau.clone(), raw_cau.clone(), comp_cau.clone()
        self.assertEqual(
            self.lib_q4.mk_q4_qsa_norm_rope_scatter_pool_cauda_bf16(
                qkv_32.data_ptr(), idx_32.data_ptr(), w_qn.data_ptr(), w_kn.data_ptr(),
                w_iqn.data_ptr(), w_ikn.data_ptr(), cos_c.data_ptr(), sin_c.data_ptr(),
                paginas_lote[0].data_ptr(), pos_b1.data_ptr(), 0,
                qr_32c.data_ptr(), iq_32c.data_ptr(), k_32c.data_ptr(), v_32c.data_ptr(),
                raw_32c.data_ptr(), comp_32c.data_ptr(), 0, 256, 61, slot_b1.data_ptr(), n_slots, stream_vp,
            ),
            -1,
        )
        self.assertEqual(
            self.lib_q4.mk_q4_qsa_norm_rope_scatter_pool_bf16(
                qkv_32.data_ptr(), idx_32.data_ptr(), w_qn.data_ptr(), w_kn.data_ptr(),
                w_iqn.data_ptr(), w_ikn.data_ptr(), cos_c.data_ptr(), sin_c.data_ptr(),
                paginas_lote[0].data_ptr(), pos_b1.data_ptr(), 0,
                qr_32p.data_ptr(), iq_32p.data_ptr(), k_32p.data_ptr(), v_32p.data_ptr(),
                raw_32p.data_ptr(), comp_32p.data_ptr(), 0, 256, L32, stream_vp,
            ),
            0,
        )
        self.assertEqual(
            self.lib_q4.mk_q4_qsa_norm_rope_scatter_pool_cauda_bf16(
                qkv_32.data_ptr(), idx_32.data_ptr(), w_qn.data_ptr(), w_kn.data_ptr(),
                w_iqn.data_ptr(), w_ikn.data_ptr(), cos_c.data_ptr(), sin_c.data_ptr(),
                paginas_lote[0].data_ptr(), pos_b1.data_ptr(), 0,
                qr_32c.data_ptr(), iq_32c.data_ptr(), k_32c.data_ptr(), v_32c.data_ptr(),
                raw_32c.data_ptr(), comp_32c.data_ptr(), 0, 256, L32, slot_b1.data_ptr(), n_slots, stream_vp,
            ),
            0,
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(qr_32p.view(torch.int16), qr_32c.view(torch.int16)))
        self.assertTrue(torch.equal(iq_32p.view(torch.int16), iq_32c.view(torch.int16)))
        self.assertTrue(torch.equal(k_32p[:8].view(torch.int16), k_32c[:8].view(torch.int16)))
        self.assertTrue(torch.equal(v_32p[:8].view(torch.int16), v_32c[:8].view(torch.int16)))
        self.assertTrue(torch.equal(comp_32p[:8].view(torch.int16), comp_32c[:8].view(torch.int16)))

        # A2: `mk_q4_qsa_batched_cauda_bf16` com `B = 1, T = 32` e `pos_ini = 89` (`0-ULP` em `out` e `comp`)!
        k_b32p, v_b32p, raw_b32p, comp_b32p = k_pag.clone(), v_pag.clone(), raw_pag.clone(), comp_pag.clone()
        k_b32c, v_b32c, raw_b32c, comp_b32c = k_cau.clone(), v_cau.clone(), raw_cau.clone(), comp_cau.clone()
        to_32p = torch.empty((L32, 16, 64, 256), device=dev, dtype=torch.float32)
        tm_32p = torch.empty((L32, 16, 64, 2), device=dev, dtype=torch.float32)
        out_32p = torch.empty((L32, 4096), device=dev, dtype=torch.bfloat16)
        to_32c, tm_32c, out_32c = torch.empty_like(to_32p), torch.empty_like(tm_32p), torch.empty_like(out_32p)
        self.assertEqual(
            self.lib_q4.mk_q4_qsa_batched_bf16(
                qkv_32.data_ptr(), idx_32.data_ptr(), w_qn.data_ptr(), w_kn.data_ptr(),
                w_iqn.data_ptr(), w_ikn.data_ptr(), cos_c.data_ptr(), sin_c.data_ptr(),
                paginas_lote[0].data_ptr(), pos_b1.data_ptr(), mrope_zero[:1].data_ptr(),
                qr_32p.data_ptr(), iq_32p.data_ptr(), k_b32p.data_ptr(), v_b32p.data_ptr(),
                raw_b32p.data_ptr(), comp_b32p.data_ptr(), 0, 0,
                to_32p.data_ptr(), tm_32p.data_ptr(), out_32p.data_ptr(),
                0, 256, pag_stride, 0, 0, 0, 1, L32, stream_vp,
            ),
            0,
        )
        self.assertEqual(
            self.lib_q4.mk_q4_qsa_batched_cauda_bf16(
                qkv_32.data_ptr(), idx_32.data_ptr(), w_qn.data_ptr(), w_kn.data_ptr(),
                w_iqn.data_ptr(), w_ikn.data_ptr(), cos_c.data_ptr(), sin_c.data_ptr(),
                paginas_lote[0].data_ptr(), pos_b1.data_ptr(), mrope_zero[:1].data_ptr(),
                qr_32c.data_ptr(), iq_32c.data_ptr(), k_b32c.data_ptr(), v_b32c.data_ptr(),
                raw_b32c.data_ptr(), comp_b32c.data_ptr(), 0, 0,
                to_32c.data_ptr(), tm_32c.data_ptr(), out_32c.data_ptr(),
                0, 256, pag_stride, 0, 0, 0, 1, L32,
                slot_b1.data_ptr(), n_slots, stream_vp,
            ),
            0,
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out_32p.view(torch.int16), out_32c.view(torch.int16)))
        self.assertTrue(torch.equal(comp_b32p[:8].view(torch.int16), comp_b32c[:8].view(torch.int16)))

        # 3) Decode Flash-Next (`mk_fn_qsa_batched_cauda_bf16`) + `B = 1, T = 32` (`A3`) + fail-loud D-R32-1 em `slot_id` OOB.
        qkv_fn = (torch.randn((B * T, 13312), device=dev) * 0.2).to(torch.bfloat16).contiguous()
        idx_fn = (torch.randn((B * T, 640), device=dev) * 0.2).to(torch.bfloat16).contiguous()
        pos_fn = torch.tensor([6, 9, 11, -1], device=dev, dtype=torch.int32)
        k_fn_p = k_pag.clone()
        v_fn_p = v_pag.clone()
        raw_fn_p = raw_pag.clone()
        comp_fn_p = comp_pag.clone()
        k_fn_c = k_pag.clone()
        v_fn_c = v_pag.clone()
        raw_fn_c = torch.zeros((n_slots, 64, 128), device=dev, dtype=torch.bfloat16)
        comp_fn_c = comp_pag.clone()
        for r_i, (slot_s, p_ini) in enumerate(((2, 6), (0, 9), (1, 11))):
            for p_k in range(p_ini):
                sf = int(paginas_lote[r_i, p_k >> 4].item()) * 16 + (p_k & 15)
                raw_fn_c[slot_s, p_k & 63] = raw_fn_p.view(-1, 128)[sf]

        qr_fp = torch.empty((B * T, 24, 256), device=dev, dtype=torch.bfloat16)
        iq_fp = torch.empty((B * T, 4, 128), device=dev, dtype=torch.bfloat16)
        to_fp = torch.empty((B * T, 24, 64, 256), device=dev, dtype=torch.float32)
        tm_fp = torch.empty((B * T, 24, 64, 2), device=dev, dtype=torch.float32)
        out_fp = torch.empty((B * T, 6144), device=dev, dtype=torch.bfloat16)

        qr_fc = torch.empty_like(qr_fp)
        iq_fc = torch.empty_like(iq_fp)
        to_fc = torch.empty_like(to_fp)
        tm_fc = torch.empty_like(tm_fp)
        out_fc = torch.empty_like(out_fp)

        self.assertEqual(
            self.lib_fn.mk_fn_qsa_batched_bf16(
                ctypes.c_void_p(qkv_fn.data_ptr()), ctypes.c_void_p(idx_fn.data_ptr()),
                ctypes.c_void_p(w_qn.data_ptr()), ctypes.c_void_p(w_kn.data_ptr()),
                ctypes.c_void_p(w_iqn.data_ptr()), ctypes.c_void_p(w_ikn.data_ptr()),
                ctypes.c_void_p(cos_c.data_ptr()), ctypes.c_void_p(sin_c.data_ptr()),
                ctypes.c_void_p(paginas_lote.data_ptr()), ctypes.c_void_p(pos_fn.data_ptr()),
                ctypes.c_void_p(mrope_zero.data_ptr()),
                ctypes.c_void_p(qr_fp.data_ptr()), ctypes.c_void_p(iq_fp.data_ptr()),
                ctypes.c_void_p(k_fn_p.data_ptr()), ctypes.c_void_p(v_fn_p.data_ptr()),
                ctypes.c_void_p(raw_fn_p.data_ptr()), ctypes.c_void_p(comp_fn_p.data_ptr()),
                ctypes.c_void_p(0), ctypes.c_void_p(0),
                ctypes.c_void_p(to_fp.data_ptr()), ctypes.c_void_p(tm_fp.data_ptr()),
                ctypes.c_void_p(out_fp.data_ptr()),
                ctypes.c_int32(0), ctypes.c_int32(256), pag_stride, 0, 0, 0, B, T, stream_vp,
            ),
            0,
        )
        self.assertEqual(
            self.lib_fn.mk_fn_qsa_batched_cauda_bf16(
                ctypes.c_void_p(qkv_fn.data_ptr()), ctypes.c_void_p(idx_fn.data_ptr()),
                ctypes.c_void_p(w_qn.data_ptr()), ctypes.c_void_p(w_kn.data_ptr()),
                ctypes.c_void_p(w_iqn.data_ptr()), ctypes.c_void_p(w_ikn.data_ptr()),
                ctypes.c_void_p(cos_c.data_ptr()), ctypes.c_void_p(sin_c.data_ptr()),
                ctypes.c_void_p(paginas_lote.data_ptr()), ctypes.c_void_p(pos_fn.data_ptr()),
                ctypes.c_void_p(mrope_zero.data_ptr()),
                ctypes.c_void_p(qr_fc.data_ptr()), ctypes.c_void_p(iq_fc.data_ptr()),
                ctypes.c_void_p(k_fn_c.data_ptr()), ctypes.c_void_p(v_fn_c.data_ptr()),
                ctypes.c_void_p(raw_fn_c.data_ptr()), ctypes.c_void_p(comp_fn_c.data_ptr()),
                ctypes.c_void_p(0), ctypes.c_void_p(0),
                ctypes.c_void_p(to_fc.data_ptr()), ctypes.c_void_p(tm_fc.data_ptr()),
                ctypes.c_void_p(out_fc.data_ptr()),
                ctypes.c_int32(0), ctypes.c_int32(256), pag_stride, 0, 0, 0, B, T,
                ctypes.c_void_p(slot_ids.data_ptr()), n_slots, stream_vp,
            ),
            0,
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out_fp[: 3 * T].view(torch.int16), out_fc[: 3 * T].view(torch.int16)))
        self.assertTrue(torch.equal(comp_fn_p.view(torch.int16), comp_fn_c.view(torch.int16)))

        # A3: Flash-Next `mk_fn_qsa_batched_cauda_bf16` com `B = 1, T = 32` e `pos_ini = 9` (`9 % 4 == 1`, zero corrida em `t=29..31`)!
        qkv_fn32 = (torch.randn((L32, 13312), device=dev) * 0.2).to(torch.bfloat16).contiguous()
        idx_fn32 = (torch.randn((L32, 640), device=dev) * 0.2).to(torch.bfloat16).contiguous()
        pos_fn32 = torch.tensor([9], device=dev, dtype=torch.int32)
        slot_fn32 = torch.tensor([0], device=dev, dtype=torch.int32)
        k_f32p, v_f32p, raw_f32p, comp_f32p = k_fn_p.clone(), v_fn_p.clone(), raw_fn_p.clone(), comp_fn_p.clone()
        k_f32c, v_f32c, raw_f32c, comp_f32c = k_fn_p.clone(), v_fn_p.clone(), raw_fn_c.clone(), comp_fn_p.clone()
        for p_k in range(9):
            sf = int(paginas_lote[1, p_k >> 4].item()) * 16 + (p_k & 15)
            raw_f32c[0, p_k & 63] = raw_f32p.view(-1, 128)[sf]
        qr_f32p = torch.empty((L32, 24, 256), device=dev, dtype=torch.bfloat16)
        iq_f32p = torch.empty((L32, 4, 128), device=dev, dtype=torch.bfloat16)
        to_f32p = torch.empty((L32, 24, 64, 256), device=dev, dtype=torch.float32)
        tm_f32p = torch.empty((L32, 24, 64, 2), device=dev, dtype=torch.float32)
        out_f32p = torch.empty((L32, 6144), device=dev, dtype=torch.bfloat16)
        qr_f32c, iq_f32c = torch.empty_like(qr_f32p), torch.empty_like(iq_f32p)
        to_f32c, tm_f32c, out_f32c = torch.empty_like(to_f32p), torch.empty_like(tm_f32p), torch.empty_like(out_f32p)
        self.assertEqual(
            self.lib_fn.mk_fn_qsa_batched_bf16(
                ctypes.c_void_p(qkv_fn32.data_ptr()), ctypes.c_void_p(idx_fn32.data_ptr()),
                ctypes.c_void_p(w_qn.data_ptr()), ctypes.c_void_p(w_kn.data_ptr()),
                ctypes.c_void_p(w_iqn.data_ptr()), ctypes.c_void_p(w_ikn.data_ptr()),
                ctypes.c_void_p(cos_c.data_ptr()), ctypes.c_void_p(sin_c.data_ptr()),
                ctypes.c_void_p(paginas_lote[1].data_ptr()), ctypes.c_void_p(pos_fn32.data_ptr()),
                ctypes.c_void_p(mrope_zero[:1].data_ptr()),
                ctypes.c_void_p(qr_f32p.data_ptr()), ctypes.c_void_p(iq_f32p.data_ptr()),
                ctypes.c_void_p(k_f32p.data_ptr()), ctypes.c_void_p(v_f32p.data_ptr()),
                ctypes.c_void_p(raw_f32p.data_ptr()), ctypes.c_void_p(comp_f32p.data_ptr()),
                ctypes.c_void_p(0), ctypes.c_void_p(0),
                ctypes.c_void_p(to_f32p.data_ptr()), ctypes.c_void_p(tm_f32p.data_ptr()),
                ctypes.c_void_p(out_f32p.data_ptr()),
                ctypes.c_int32(0), ctypes.c_int32(256), pag_stride, 0, 0, 0, 1, L32, stream_vp,
            ),
            0,
        )
        self.assertEqual(
            self.lib_fn.mk_fn_qsa_batched_cauda_bf16(
                ctypes.c_void_p(qkv_fn32.data_ptr()), ctypes.c_void_p(idx_fn32.data_ptr()),
                ctypes.c_void_p(w_qn.data_ptr()), ctypes.c_void_p(w_kn.data_ptr()),
                ctypes.c_void_p(w_iqn.data_ptr()), ctypes.c_void_p(w_ikn.data_ptr()),
                ctypes.c_void_p(cos_c.data_ptr()), ctypes.c_void_p(sin_c.data_ptr()),
                ctypes.c_void_p(paginas_lote[1].data_ptr()), ctypes.c_void_p(pos_fn32.data_ptr()),
                ctypes.c_void_p(mrope_zero[:1].data_ptr()),
                ctypes.c_void_p(qr_f32c.data_ptr()), ctypes.c_void_p(iq_f32c.data_ptr()),
                ctypes.c_void_p(k_f32c.data_ptr()), ctypes.c_void_p(v_f32c.data_ptr()),
                ctypes.c_void_p(raw_f32c.data_ptr()), ctypes.c_void_p(comp_f32c.data_ptr()),
                ctypes.c_void_p(0), ctypes.c_void_p(0),
                ctypes.c_void_p(to_f32c.data_ptr()), ctypes.c_void_p(tm_f32c.data_ptr()),
                ctypes.c_void_p(out_f32c.data_ptr()),
                ctypes.c_int32(0), ctypes.c_int32(256), pag_stride, 0, 0, 0, 1, L32,
                ctypes.c_void_p(slot_fn32.data_ptr()), n_slots, stream_vp,
            ),
            0,
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out_f32p.view(torch.int16), out_f32c.view(torch.int16)))
        self.assertTrue(torch.equal(comp_f32p.view(torch.int16), comp_f32c.view(torch.int16)))

        # Fail-loud D-R32-1: `slot_id = 99 >= n_slots` na faixa 0 envenena `q_rope` / `out` da faixa 0 com `NaN`.
        slot_ids_oob = torch.tensor([99, 0, 1, -1], device=dev, dtype=torch.int32)
        self.assertEqual(
            self.lib_fn.mk_fn_qsa_batched_cauda_bf16(
                ctypes.c_void_p(qkv_fn.data_ptr()), ctypes.c_void_p(idx_fn.data_ptr()),
                ctypes.c_void_p(w_qn.data_ptr()), ctypes.c_void_p(w_kn.data_ptr()),
                ctypes.c_void_p(w_iqn.data_ptr()), ctypes.c_void_p(w_ikn.data_ptr()),
                ctypes.c_void_p(cos_c.data_ptr()), ctypes.c_void_p(sin_c.data_ptr()),
                ctypes.c_void_p(paginas_lote.data_ptr()), ctypes.c_void_p(pos_fn.data_ptr()),
                ctypes.c_void_p(mrope_zero.data_ptr()),
                ctypes.c_void_p(qr_fc.data_ptr()), ctypes.c_void_p(iq_fc.data_ptr()),
                ctypes.c_void_p(k_fn_c.data_ptr()), ctypes.c_void_p(v_fn_c.data_ptr()),
                ctypes.c_void_p(raw_fn_c.data_ptr()), ctypes.c_void_p(comp_fn_c.data_ptr()),
                ctypes.c_void_p(0), ctypes.c_void_p(0),
                ctypes.c_void_p(to_fc.data_ptr()), ctypes.c_void_p(tm_fc.data_ptr()),
                ctypes.c_void_p(out_fc.data_ptr()),
                ctypes.c_int32(0), ctypes.c_int32(256), pag_stride, 0, 0, 0, B, T,
                ctypes.c_void_p(slot_ids_oob.data_ptr()), n_slots, stream_vp,
            ),
            0,
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.isnan(qr_fc[:T].float()).all())


if __name__ == "__main__":
    unittest.main()
