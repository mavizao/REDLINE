"""Testes CPU da Onda 1: dedup KV CoW compartilhado, `tocar_se_existe` via `mv_u32` e propagação `tag_prefill_puro`.

Responsabilidades:
- Provar que `CachePrefixoTier2RAM.salvar_slot_assincrono` deduplica 100% dos blocos KV cheios compartilhados
  sob `tag_cow_compartilhado` / `pos_cow_compartilhado` entre filhos Fork H2H CoW sem cruzar slots sem o mesmo UID.
- Provar que `CachePrefixoTier2RAM.tocar_se_existe` acerta em O(1) via `mv_u32` inclusive quando
  `pos_prefill_puro < len(tokens)` e preserva isolamento por `pos_prefill_puro_min` / `tag_caminho_dedup`.
- Provar que `_alocar_dict_ckpt_prompt_pinned` cria views contíguas alinhadas sem aliasing entre estados.

@package redline.tests
@llmdoc Suíte 100% CPU pura (zero GPU) validando invariantes lossless da Onda 1 de otimização `B=8` contexto longo.
"""

from __future__ import annotations

import array
import unittest

import torch

from redline.engine.host_resources import CachePrefixoTier2RAM
from redline.engine.qwen4_engine import MotorQwen4MI300
from motor_simulado import motor_vazio


class TestOnda1Tier2CowDedup(unittest.TestCase):
    """Valida deduplicação CoW no Tier 2, `tocar_se_existe` com `mv_u32` e alocação contígua de `ckpt_prompt`."""

    def test_dedup_cow_compartilhado_e_isolamento_de_uid(self) -> None:
        """Blocos KV cheios dentro de `pos_cow_compartilhado` deduplicam sob mesmo UID CoW e isolam UIDs distintos."""
        cache = CachePrefixoTier2RAM(
            orcamento_bytes=512 * 1024 * 1024,
            bloco_paginas_kv=4,
            tokens_por_pagina=16,
        )
        # 128 tokens compartilhados (2 blocos cheios de 64 tokens) + 16 tokens de sufixo distinto por filho.
        base = list(range(10, 138))
        toks_a = base + list(range(500, 516))
        toks_b = base + list(range(600, 616))
        kv_gpu = {"k_0": torch.arange(9 * 8, dtype=torch.float32).reshape(9, 8)}
        est = {"s_0": torch.ones((4, 4), dtype=torch.float32)}

        ent_a = cache.salvar_slot_assincrono(
            tokens=toks_a,
            kv_paginas=kv_gpu,
            estados_gdn_ple=est,
            paginas_usadas=list(range(9)),
            pos_prefill_puro=64,
            tag_caminho_dedup="c4096_c16384",
            tag_cow_compartilhado="q4cow_1",
            pos_cow_compartilhado=128,
        )
        self.assertIsNotNone(ent_a)
        assert ent_a is not None
        self.assertIsNotNone(ent_a.mv_u32)
        hits_antes = cache._dedup_hits

        # Filho B com mesmo UID CoW: bloco 0 bate global (`pos_prefill_puro=64`), bloco 1 bate em `cow::q4cow_1`!
        ent_b = cache.salvar_slot_assincrono(
            tokens=toks_b,
            kv_paginas=kv_gpu,
            estados_gdn_ple=est,
            paginas_usadas=list(range(9)),
            pos_prefill_puro=64,
            tag_caminho_dedup="c4096_c16384",
            tag_cow_compartilhado="q4cow_1",
            pos_cow_compartilhado=128,
        )
        self.assertIsNotNone(ent_b)
        self.assertEqual(cache._dedup_hits - hits_antes, 2)

        # Slot C com UID CoW diferente: bloco 0 bate global, mas bloco 1 (64..128) NÃO cruza com `q4cow_1`!
        hits_c0 = cache._dedup_hits
        toks_c = base + list(range(700, 716))
        ent_c = cache.salvar_slot_assincrono(
            tokens=toks_c,
            kv_paginas=kv_gpu,
            estados_gdn_ple=est,
            paginas_usadas=list(range(9)),
            pos_prefill_puro=64,
            tag_caminho_dedup="c4096_c16384",
            tag_cow_compartilhado="q4cow_2",
            pos_cow_compartilhado=128,
        )
        self.assertIsNotNone(ent_c)
        self.assertEqual(cache._dedup_hits - hits_c0, 1)

    def test_tocar_se_existe_mv_u32_com_sufixo_alem_pos_puro(self) -> None:
        """`tocar_se_existe` com `mv_tokens` acerta mesmo quando `pos_prefill_puro < len(tokens)` e rejeita divergência."""
        cache = CachePrefixoTier2RAM(
            orcamento_bytes=128 * 1024 * 1024,
            bloco_paginas_kv=4,
            tokens_por_pagina=16,
        )
        toks = list(range(100, 260))
        mv = memoryview(array.array("I", toks))
        kv = {"k_0": torch.zeros((10, 4), dtype=torch.float32)}
        est = {"s_0": torch.zeros((2, 2), dtype=torch.float32)}
        cache.salvar_slot_assincrono(
            tokens=toks,
            kv_paginas=kv,
            estados_gdn_ple=est,
            paginas_usadas=list(range(10)),
            pos_prefill_puro=128,
            tag_caminho_dedup="c4096_c16384",
        )
        self.assertTrue(
            cache.tocar_se_existe(
                toks,
                pos_prefill_puro_min=128,
                tag_caminho_dedup="c4096_c16384",
                mv_tokens=mv,
            )
        )
        self.assertFalse(
            cache.tocar_se_existe(
                toks,
                pos_prefill_puro_min=160,
                tag_caminho_dedup="c4096_c16384",
                mv_tokens=mv,
            )
        )
        self.assertFalse(
            cache.tocar_se_existe(
                toks,
                pos_prefill_puro_min=128,
                tag_caminho_dedup="c16384",
                mv_tokens=mv,
            )
        )

    def test_alocar_dict_ckpt_prompt_pinned_sem_aliasing(self) -> None:
        """Views fatiadas do slab contíguo em `_alocar_dict_ckpt_prompt_pinned` preservam shapes, dtypes, alinhamento e isolamento."""
        motor = motor_vazio(MotorQwen4MI300)
        motor.torch = torch
        fontes = {
            "a": torch.empty((4, 8), dtype=torch.float32),
            "b": torch.empty((3, 5), dtype=torch.bfloat16),
            "c": torch.empty((9,), dtype=torch.int64),
        }
        bufs = motor._alocar_dict_ckpt_prompt_pinned(fontes, usar_pinned=False)
        self.assertEqual(set(bufs.keys()), {"a", "b", "c"})
        intervalos: list[tuple[int, int]] = []
        for nome, src in fontes.items():
            dst = bufs[nome]
            self.assertEqual(tuple(dst.shape), tuple(src.shape))
            self.assertEqual(dst.dtype, src.dtype)
            self.assertTrue(dst.is_contiguous())
            ptr = int(dst.data_ptr())
            self.assertEqual(ptr % max(dst.element_size(), 16), 0)
            nbytes = int(dst.numel() * dst.element_size())
            intervalos.append((ptr, ptr + nbytes))
        intervalos.sort()
        for (_, fim_prev), (ini_cur, _) in zip(intervalos, intervalos[1:]):
            self.assertLessEqual(fim_prev, ini_cur)
        bufs["a"].fill_(1.5)
        bufs["b"].fill_(2.0)
        bufs["c"].fill_(42)
        self.assertTrue(torch.all(bufs["a"] == 1.5))
        self.assertTrue(torch.all(bufs["b"] == 2.0))
        self.assertTrue(torch.all(bufs["c"] == 42))


if __name__ == "__main__":
    unittest.main()
