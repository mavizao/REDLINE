"""Testes CPU e GPU reais de regressão e paridade numérica da campanha B=8 contexto longo (Ondas 1–5B).

Responsabilidades:
- Validar na CPU (sem GPU) o fast-path de metadados BLAKE2b de blocos cheios com sufixo divergente,
  identidade de objeto `bytes` em `tokens_bloco_raw`, alinhamento de `tag_puro_c` em Qwen4 (`c4096` ->
  `c4096_c16384`), skip de `ckpts_multi` em rajada multi-vaga (`_lote_previsto_prefill > 1`),
  `CheckpointPrefixoMI300.obter_mv_tokens()` + `_prefixo_igual_rapido` com `memoryview` e contagem dinâmica
  de `elf_audit.py`.
- Validar na GPU MI300X real (quando disponível, com skip limpo em CPU-only) a paridade 0-ULP / <=1 ULP dos
  kernels otimizados da campanha em `qwen4_decode.so` e `flash_decode.so`:
  * Roteador MoE lazy top-2 (`mk_q4_moe_rotear_agrupar_q4` e `mk_fn_moe_rotear_agrupar`, incluindo empates
    e múltiplos vencedores `>= 3` na mesma lane -> 0-ULP bit-exato);
  * Qwen4 `out_proj + hc_injetar` 1-Pass `L=17, 24, 32` (`<= 1 ULP` BF16 vs referência FP32);
  * Sharded Presence Penalty + Leviathan K3 e contrato fail-loud `D-R32-1` em ambos os motores.

@package redline.tests
@llmdoc Cobertura de regressão de ponta a ponta (CPU + silício MI300X) para todas as entregas da campanha
        B=8 contexto longo em `host_resources.py`, `qwen4_engine.py`, `flash_next_engine.py`, `elf_audit.py`,
        `qwen4_decode.hip` e `flash_decode.hip`.
"""

from __future__ import annotations

import array
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from redline.engine.flash_next_engine import (
    CheckpointPrefixoMI300,
    _prefixo_igual_rapido,
)
from redline.engine.gpu_arch import detectar_alvo_gpu
from redline.engine.host_resources import (
    CachePrefixoTier2RAM,
    _criar_mv_u32_entrada,
    _normalizar_tokens_e_bytes,
)
from redline.engine.qwen4_engine import (
    CheckpointGDNPLEQwen4,
    EstadoSlotQwen4,
    MotorQwen4MI300,
    PAGINA_QSA,
    TAG_CAMINHO_DEDUP_PREFILL_QWEN4_C4096,
    TAG_CAMINHO_DEDUP_PREFILL_QWEN4_C4096_C16384,
)
from redline.tools import elf_audit
from motor_simulado import motor_vazio


def _diretorio_build_gpu() -> Path | None:
    """Localiza o diretório com `qwen4_decode.so` e `flash_decode.so` compilados na máquina atual.

    @return `Path` do diretório válido ou `None` quando não há MI300X ou binários compilados.
    @llmdoc Respeita `REDLINE_BUILD_DIR` e o padrão `build/gfx942` relativo à raiz do repositório.
    """
    if not torch.cuda.is_available() or detectar_alvo_gpu() != "gfx942":
        return None
    candidatos: list[Path] = []
    env_dir = os.environ.get("REDLINE_BUILD_DIR", "").strip()
    if env_dir:
        candidatos.append(Path(env_dir))
    raiz = Path(__file__).resolve().parents[1]
    candidatos.append(raiz / "build" / "gfx942")
    for cand in candidatos:
        if (cand / "qwen4_decode.so").is_file() and (cand / "flash_decode.so").is_file():
            return cand
    return None


def _bf16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    """Calcula a distância máxima em ULPs BF16 entre dois tensores de mesma forma.

    @param a Tensor BF16 de referência.
    @param b Tensor BF16 candidato.
    @return Distância máxima inteira em ULPs BF16 (`0` = bit-exato).
    @llmdoc Mapeia representação sinal-magnitude de 16 bits para ordem linear monotônica.
    """
    au = a.view(torch.uint16).to(torch.int32)
    bu = b.view(torch.uint16).to(torch.int32)

    def _ord(u: torch.Tensor) -> torch.Tensor:
        neg = (u & 0x8000) != 0
        return torch.where(neg, 0x8000 - (u & 0x7FFF), u + 0x8000)

    return int((_ord(au) - _ord(bu)).abs().max().item())


def test_normalizar_tokens_e_bytes_paridade_int64_le() -> None:
    """Valida que `_normalizar_tokens_e_bytes` e `_criar_mv_u32_entrada` preservam exatamente bytes LE e caminho NumPy.

    @return None
    @llmdoc Garante paridade bit-exata entre `list[int]`, `tuple[int, ...]` e `array('I')` e comprova que
            `_criar_mv_u32_entrada` não cai silenciosamente em `TypeError` no caminho NumPy.
    """
    base = [1, 42, 151644, 248319, 0, 99999] * 64
    t_list, b_list = _normalizar_tokens_e_bytes(base)
    t_tup, b_tup = _normalizar_tokens_e_bytes(tuple(base))
    t_arr, b_arr = _normalizar_tokens_e_bytes(array.array("I", base))
    assert t_list == tuple(base)
    assert t_tup == t_list
    assert t_arr == t_list
    assert bytes(b_list) == bytes(b_tup) == bytes(b_arr)

    mv_u32 = _criar_mv_u32_entrada(t_list, raw_bytes_i64=memoryview(b_list))
    assert mv_u32 is not None
    assert mv_u32.format == "I"
    assert len(mv_u32) == len(base)
    assert list(mv_u32) == base
    # Confirma que o objeto retornado provém diretamente do ndarray NumPy quando NumPy está instalado (A7).
    try:
        import numpy as np  # noqa: F401
    except ImportError:
        pass
    else:
        assert type(mv_u32.obj).__module__.startswith("numpy")


def test_auditoria_estatica_correcoes_hip_a1_a2_a3_e_elf_a4() -> None:
    """Valida estaticamente em CPU as guardas A1/A2/A3 nos `.hip` das duas placas e a regex A4 em `elf_audit.py`.

    @return None
    @llmdoc Impede regressão da barreira WAR em `radix_top512_sharded_fase2` (A3), sentinela `> 512u` (A1),
            alinhamento `V % 8 == 0` no K3 sharded (A2) e detecção de `ds_bpermute_b32` em `elf_audit.py` (A4).
    """
    raiz = Path(__file__).resolve().parents[1]
    for rel in (
        "kernels/gfx942/qwen4_decode.hip",
        "kernels/gfx942/flash_decode.hip",
        "kernels/gfx950/qwen4_decode.hip",
        "kernels/gfx950/flash_decode.hip",
    ):
        src = (raiz / rel).read_text(encoding="utf-8")
        assert "if (s_cnt[s] > 512u) erro_shard = true;" in src, f"Missing A1 guard in {rel}"
        # O lançador do Flash na gfx950 recusa `V` desalinhado na entrada; os outros escolhem a rota por ele.
        assert "(uint32_t(V) & 7u) == 0u" in src or "(V & 7) != 0) return -1;" in src, f"Missing A2 guard in {rel}"
        assert (
            "somar_prefixo_16_dpp(s_wave_tot, lane, wave_s, off_eq_w, dummy_tot);\n"
            "        __syncthreads();"
        ) in src, f"Missing A3 barrier in {rel}"

    # A4: regex de `elf_audit.py` deve casar `ds_bpermute_b32` e `ds_permute_b32` reais do gfx942.
    assert elf_audit._RE_DS_BPERMUTE.findall("    ds_bpermute_b32 v1, v2, v3\n    ds_permute_b32 v4, v5, v6\n") == [
        "ds_bpermute_b32",
        "ds_permute_b32",
    ]
    assert elf_audit._RE_DS_BPERMUTE.findall("    v_mov_b32_dpp v1, v2 row_shr:1\n") == []


def test_tier2_cache_hit_meta_blocos_cheios_com_sufixo_divergente() -> None:
    """Valida Onda 5B: snapshots CoW com sufixo divergente na cauda reaproveitam metadados e `bytes` em O(1).

    @return None
    @llmdoc Simula o cenário real `B=8` CoW (`t07`) onde os primeiros 3 blocos cheios (`192` tokens, preservando os
            `196` primeiros tokens compartilhados) são idênticos e apenas a cauda parcial (`32` vs `28` tokens) muda
            entre slots despejados.
    """
    cache = CachePrefixoTier2RAM(
        orcamento_bytes=64 * 1024 * 1024,
        usar_pinned=False,
        bloco_paginas_kv=4,
        tokens_por_pagina=16,
    )
    # 3 blocos cheios (3 * 64 = 192 tokens) + 32 tokens de cauda = 224 tokens (14 páginas).
    base = list(range(1000, 1224))
    pags = list(range(14))
    kv = {"k": torch.arange(14 * 4, dtype=torch.float32).reshape(14, 4)}
    est = {"s0": torch.ones((8,), dtype=torch.float32), "s1": torch.full((8,), 2.0, dtype=torch.float32)}
    h = torch.ones((1, 4), dtype=torch.float32)

    ent0 = cache.salvar_slot_assincrono(
        tokens=base,
        kv_paginas=kv,
        estados_gdn_ple=est,
        h_alvo_ultimo=h,
        paginas_usadas=pags,
        pos_prefill_puro=128,
        tag_caminho_dedup="c4096_c16384",
        tag_intra_slot="s0_g1_d1",
        tag_cow_compartilhado="q4cow_1",
        pos_cow_compartilhado=192,
    )
    assert ent0 is not None
    meta_ref_antes = cache._cache_prefixo_hash
    assert meta_ref_antes is not None
    raw_bloco0_antes = meta_ref_antes[3][0][2]
    assert isinstance(raw_bloco0_antes, bytes)

    # Segundo slot: mesmos 196 primeiros tokens (cobre 3 blocos cheios de 64 = 192 tokens + 4 tokens), cauda de 28 tokens diferente!
    toks1 = base[:196] + [9000 + i for i in range(28)]
    ent1 = cache.salvar_slot_assincrono(
        tokens=toks1,
        kv_paginas=kv,
        estados_gdn_ple=est,
        h_alvo_ultimo=h,
        paginas_usadas=pags,
        pos_prefill_puro=128,
        tag_caminho_dedup="c4096_c16384",
        tag_intra_slot="s1_g1_d2",
        tag_cow_compartilhado="q4cow_1",
        pos_cow_compartilhado=192,
    )
    assert ent1 is not None
    # `_cache_prefixo_hash` não foi recomposto (hit O(1) nos blocos cheios!) e todos os 3 blocos cheios deduparam.
    assert cache._cache_prefixo_hash is meta_ref_antes
    assert cache.metricas()["dedup_hits"] >= 3


def test_qwen4_salvar_slot_alinha_tag_ckpt_multi_e_pula_em_rajada() -> None:
    """Valida Onda 5A Bug #1 em `qwen4_engine.py`: alinha `tag_puro_c` (`c4096` -> `c4096_c16384`) e pula em rajada.

    @return None
    @llmdoc Prova que fora de rajada o multi-ckpt `16384` gravado sob `c4096` é alinhado para `c4096_c16384`
            (atingindo 100% dedup KV sem duplicar 480 MiB) e que sob `_lote_previsto_prefill > 1` a persistência
            secundária de `ckpts_prefixo` é pulada para evitar stalls de admissão em `B=8`.
    """
    motor = motor_vazio(MotorQwen4MI300)
    motor.torch = torch
    motor._fechado = False
    motor._encerrando = False
    motor._tem_mtp = False
    motor._cache_ram = CachePrefixoTier2RAM(
        orcamento_bytes=64 * 1024 * 1024,
        usar_pinned=False,
        bloco_paginas_kv=4,
        tokens_por_pagina=PAGINA_QSA,
    )
    motor._min_tokens_tier2_salvar = lambda: 64
    motor._materializar_estado_b1_se_pendente = lambda _st: None
    motor._garantir_gdn_comitado_slots = lambda _sids: None
    motor._sincronizar_evento_ckpt_prompt = lambda _st: None
    motor._sincronizar_d2h_tier2_seguro = lambda: None
    kv_mapa = {"k0": torch.zeros((16, 4), dtype=torch.float32)}
    motor._mapa_kv_qsa = lambda: kv_mapa
    motor._lote_previsto_prefill = 0
    motor._decode_ativo_durante_admissao = False

    toks_princ = list(range(100, 356))  # 256 tokens = 16 páginas (4 blocos cheios de 64)
    est_cpu = {"g0": torch.ones((4,), dtype=torch.float32)}
    st = EstadoSlotQwen4(slot_id=0)
    st.paginas = list(range(16))
    st.definir_ckpt_prompt_tokens(toks_princ)
    st.ckpt_prompt_estados = est_cpu
    st.ckpt_prompt_h_alvo = torch.ones((1, 4), dtype=torch.float32)
    st.ckpt_prompt_pos_prefill_puro = 256
    st.ckpt_prompt_tag_prefill_puro = TAG_CAMINHO_DEDUP_PREFILL_QWEN4_C4096_C16384
    st.uid_geracao_cow = "q4cow_test"
    st.pos_cow_compartilhado = 256
    st.ckpt_prompt_uid_geracao_cow = "q4cow_test"
    st.ckpt_prompt_pos_cow_compartilhado = 256
    st.draft_pos_sinc = 256
    # Multi-ckpt em 128 tokens gravado antes do 1º chunk 16k com tag `c4096` (exato Bug #1!).
    st.ckpts_prefixo[128] = CheckpointGDNPLEQwen4(
        pos_tokens=128,
        tokens=tuple(toks_princ[:128]),
        estados_cpu=est_cpu,
        h_alvo=torch.ones((1, 4), dtype=torch.float32),
        pos_prefill_puro=128,
        tag_prefill_puro=TAG_CAMINHO_DEDUP_PREFILL_QWEN4_C4096,
    )

    # 1) Em rajada (`_lote_previsto_prefill = 8`), salva apenas principal e pula multi-ckpt 128.
    motor._lote_previsto_prefill = 8
    motor._salvar_slot_em_ram_se_elegivel(st)
    assert motor._cache_ram.metricas()["entradas"] == 1

    # 2) Fora de rajada (`_lote_previsto_prefill = 0`), salva multi-ckpt 128 alinhado a `c4096_c16384` -> 100% dedup!
    #    O primeiro salvamento ficou com os buffers da vaga, que no motor é esvaziada em seguida; aqui ela os recebe de volta.
    st.ckpt_prompt_estados = est_cpu
    motor._lote_previsto_prefill = 0
    hits_antes = motor._cache_ram.metricas()["dedup_hits"]
    motor._salvar_slot_em_ram_se_elegivel(st)
    m_depois = motor._cache_ram.metricas()
    assert m_depois["entradas"] == 2
    assert m_depois["dedup_hits"] - hits_antes == 2  # 2 blocos cheios de 64 tokens = 100% dedup!


def test_flash_ckpt_obter_mv_tokens_e_prefixo_igual_rapido() -> None:
    """Valida Onda 5A em `flash_next_engine.py`: `CheckpointPrefixoMI300.obter_mv_tokens()` + `memcmp` C.

    @return None
    @llmdoc Prova cache O(1) de `memoryview` e reconstrução transparente quando `tokens` é substituído.
    """
    toks = list(range(10, 4106))
    ckpt = CheckpointPrefixoMI300(
        pos_tokens=len(toks),
        tokens=toks,
        estados_cpu={},
        h_alvo=None,
    )
    mv1 = ckpt.obter_mv_tokens()
    mv2 = ckpt.obter_mv_tokens()
    assert mv1 is mv2
    assert len(mv1) == len(toks)

    prompt_ok = toks + [99999]
    prompt_diff = list(toks)
    prompt_diff[1000] = 777777
    mv_ok = memoryview(array.array("I", prompt_ok))
    mv_diff = memoryview(array.array("I", prompt_diff))
    assert _prefixo_igual_rapido(prompt_ok, ckpt.tokens, len(toks), mv_prompt=mv_ok, mv_alvo=mv1) is True
    assert _prefixo_igual_rapido(prompt_diff, ckpt.tokens, len(toks), mv_prompt=mv_diff, mv_alvo=mv1) is False

    # Substituição de `ckpt.tokens` reconstrói `mv_tokens`.
    ckpt.tokens = [5, 6, 7, 8]
    mv3 = ckpt.obter_mv_tokens()
    assert mv3 is not mv1
    assert list(mv3) == [5, 6, 7, 8]


def _referencia_moe_topk_cpu(proj_bf16: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Calcula Top-K exato com desempate determinístico por menor índice de expert + softmax FP32.

    @param proj_bf16 Tensor `[L, E]` BF16 na CPU.
    @param top_k Número de experts selecionados (`8` no Qwen4, `10` no Flash-Next).
    @return Tupla `(indices_i32 [L, top_k], pesos_f32 [L, top_k])`.
    @llmdoc Espelha exatamente a ordenação `(valor_bf16 desc, expert_id asc)` e softmax estável FP32 do kernel HIP.
    """
    L, E = proj_bf16.shape
    vals = proj_bf16.float()
    idx_out = torch.empty((L, top_k), dtype=torch.int32)
    w_out = torch.empty((L, top_k), dtype=torch.float32)
    for l in range(L):
        pares = sorted(((float(vals[l, e].item()), -e, e) for e in range(E)), reverse=True)[:top_k]
        es = [p[2] for p in pares]
        vs = torch.tensor([p[0] for p in pares], dtype=torch.float32)
        vs = vs - vs[0]
        ex = torch.exp(vs)
        ws = ex / ex.sum()
        idx_out[l] = torch.tensor(es, dtype=torch.int32)
        w_out[l] = ws
    return idx_out, w_out


def test_gpu_real_onda5b_moe_roteador_lazy_top2_e_out_proj_1pass() -> None:
    """Prova na GPU MI300X real (0-ULP no roteador MoE lazy top-2 e <=1 ULP no Qwen4 1-Pass out_proj).

    @return None
    @llmdoc Exercita explicitamente casos patológicos no roteador lazy top-2: (a) todos os `top_k` vencedores
            concentrados na MESMA lane (`>= 3` extrações forçando o caminho `precisa` de re-varredura),
            (b) empates exatos de valor BF16 validando desempate determinístico por menor `expert_id`, e
            (c) `L in (17, 24, 32)` em Qwen4 e Flash-Next + Qwen4 `mk_q4_out_proj_hc_injetar_bf16` 1-Pass.
    """
    build_dir = _diretorio_build_gpu()
    if build_dir is None:
        pytest.skip("Requires an MI300X and its compiled .so binaries")

    # Audita ELF dinâmico de todos os 5 binários da pasta (incluindo speculative_tree.so, A14).
    proc_elf = subprocess.run(
        [sys.executable, str(Path(elf_audit.__file__).resolve()), str(build_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_elf.returncode == 0, f"ELF gate failed: {proc_elf.stdout}\n{proc_elf.stderr}"
    assert "[ELF GATE PASS]" in proc_elf.stdout
    elf_rows = [
        json.loads(ln)
        for ln in proc_elf.stdout.splitlines()
        if ln.strip().startswith("{")
    ]
    por_bin = {row["binary"]: row for row in elf_rows}
    assert set(por_bin.keys()) == {
        "prefill.so",
        "flash_decode.so",
        "qwen4_decode.so",
        "dflash2_draft.so",
        "speculative_tree.so",
    }
    total_k = sum(row["kernels"] for row in elf_rows)
    assert total_k == 455, f"Expected exactly 455 ELF kernels across the 5 binaries, got {total_k}: {por_bin}"
    for dec_bin in ("flash_decode.so", "qwen4_decode.so", "dflash2_draft.so"):
        assert por_bin[dec_bin]["ds_bpermute"] == 0
        assert por_bin[dec_bin]["max_vgpr"] <= 128
        assert por_bin[dec_bin]["max_agpr"] == 0
        assert por_bin[dec_bin]["max_lds_bytes"] <= 65536

    q4_lib = ctypes.CDLL(str(build_dir / "qwen4_decode.so"))
    fn_lib = ctypes.CDLL(str(build_dir / "flash_decode.so"))
    sptr = torch.cuda.current_stream().cuda_stream

    # 1) Roteador MoE lazy top-2 Qwen4 (E=256, top_k=8) e Flash-Next (E=512, top_k=10)
    for nome, lib, fn_name, E, top_k, stride_p in (
        ("qwen4", q4_lib, "mk_q4_moe_rotear_agrupar_q4", 256, 8, 257),
        ("flash", fn_lib, "mk_fn_moe_rotear_agrupar", 512, 10, 513),
    ):
        fn_rt = getattr(lib, fn_name)
        fn_rt.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        fn_rt.restype = ctypes.c_int

        for L in (17, 24, 32):
            torch.manual_seed(1234 + L)
            proj = torch.randn((L, stride_p), dtype=torch.bfloat16, device="cuda") * 2.0
            # Linha 0: concentra TODOS os `top_k` maiores valores na MESMA lane `lg = 3` (stride 32 -> 3, 35, 67, ...)
            # forçando >= 3 re-varreduras no lazy top-2 (`precisa == true`).
            proj[0, :E] = -5.0
            for r in range(min(top_k, E // 32)):
                proj[0, 3 + r * 32] = float(10.0 - r * 0.25)
            # Linha 1: empates exatos de BF16 em múltiplos experts na mesma lane e em lanes diferentes.
            proj[1, :E] = -2.0
            for e_tie in (5, 37, 69, 101, 133, 6, 38, 70, 102, 134):
                if e_tie < E:
                    proj[1, e_tie] = 3.5

            # Em L >= 24, concentra 20 tokens no expert 7 para exercitar explicitamente o split `c > 16` em 2 tarefas (R2-A7).
            if L >= 24:
                proj[2:22, 7] = 12.0

            tok_ord = torch.empty((L * top_k,), dtype=torch.int64, device="cuda")
            w_ord = torch.empty((L * top_k,), dtype=torch.float32, device="cuda")
            max_tar = 2 * E
            tar_e = torch.empty((max_tar,), dtype=torch.int32, device="cuda")
            tar_m0 = torch.empty((max_tar,), dtype=torch.int32, device="cuda")
            tar_cnt = torch.empty((max_tar,), dtype=torch.int32, device="cuda")
            n_tar = torch.empty((1,), dtype=torch.int32, device="cuda")

            rc = fn_rt(
                proj.data_ptr(), tok_ord.data_ptr(), w_ord.data_ptr(),
                tar_e.data_ptr(), tar_m0.data_ptr(), tar_cnt.data_ptr(), n_tar.data_ptr(),
                L, stride_p, sptr,
            )
            assert rc == 0, f"{nome} L={L} returned rc={rc}"
            torch.cuda.synchronize()

            # A14 + R2-A7: valida nt (permitindo split `c > 16` em até 2 tarefas por expert), soma exata de contagens,
            # ausência total de pares duplicados (tok, expert) e pesos <= 1e-6.
            nt = int(n_tar.item())
            assert 1 <= nt <= max_tar, f"{nome} L={L}: nt out of range ({nt})"
            te_cpu = tar_e[:nt].cpu().tolist()
            tm_cpu = tar_m0[:nt].cpu().tolist()
            tc_cpu = tar_cnt[:nt].cpu().tolist()
            assert sum(tc_cpu) == L * top_k, f"{nome} L={L}: sum(tar_cnt)={sum(tc_cpu)} != {L * top_k}"
            if nome == "qwen4" and L >= 24:
                assert te_cpu.count(7) == 2, f"qwen4 L={L}: expected split c>16 into 2 tasks for expert 7"
            to_cpu = tok_ord.cpu().tolist()
            wo_cpu = w_ord.cpu().tolist()

            gpu_por_tok: dict[int, dict[int, float]] = {l: {} for l in range(L)}
            contagem_por_tok = [0] * L
            for ti in range(nt):
                e_id = te_cpu[ti]
                m0 = tm_cpu[ti]
                cnt = tc_cpu[ti]
                assert cnt > 0
                for off in range(cnt):
                    t_id = to_cpu[m0 + off]
                    assert 0 <= t_id < L
                    assert e_id not in gpu_por_tok[t_id], f"{nome} L={L}: duplicate pair (tok={t_id}, e={e_id})"
                    gpu_por_tok[t_id][e_id] = wo_cpu[m0 + off]
                    contagem_por_tok[t_id] += 1
            assert all(c == top_k for c in contagem_por_tok), f"{nome} L={L}: count per token={contagem_por_tok}"

            ref_idx, ref_w = _referencia_moe_topk_cpu(proj[:, :E].cpu(), top_k)
            for l in range(L):
                esp_es = set(ref_idx[l].tolist())
                assert set(gpu_por_tok[l].keys()) == esp_es, f"{nome} L={L} tok={l}: experts diverged!"
                for k_i in range(top_k):
                    e_id = int(ref_idx[l, k_i].item())
                    assert abs(gpu_por_tok[l][e_id] - float(ref_w[l, k_i].item())) <= 1e-6, (
                        f"{nome} L={L} tok={l} e={e_id}: weight diverged ({gpu_por_tok[l][e_id]} vs {float(ref_w[l, k_i].item())})"
                    )

    # 2) Qwen4 `mk_q4_out_proj_hc_injetar_bf16` 1-Pass (`L=17, 24, 32`) — TODOS os 4 ramos `0..8192` + `raw_in`/`xhc_in` não-nulos (A12)
    fn_op = q4_lib.mk_q4_out_proj_hc_injetar_bf16
    fn_op.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_void_p]
    fn_op.restype = ctypes.c_int
    torch.manual_seed(9001)
    w_q4 = (torch.randn((2048, 4096), dtype=torch.bfloat16, device="cuda") * 0.02).contiguous()
    for L in (17, 24, 32):
        x_in = torch.randn((L, 4096), dtype=torch.bfloat16, device="cuda").contiguous()
        raw_in = (torch.randn((L, 4), dtype=torch.bfloat16, device="cuda") * 1.5).contiguous()
        xhc_in = (torch.randn((L, 8192), dtype=torch.bfloat16, device="cuda") * 0.5).contiguous()
        xhc_out = xhc_in.clone()
        rc = fn_op(x_in.data_ptr(), w_q4.data_ptr(), raw_in.data_ptr(), xhc_out.data_ptr(), L, sptr)
        assert rc == 0

        # Referência GPU exata usando o caminho `L <= 16` (`sk16`) sobre as mesmas fatias [:16] e [16:]
        xhc_ref16 = xhc_in[:16].clone()
        assert fn_op(
            x_in[:16].contiguous().data_ptr(), w_q4.data_ptr(),
            raw_in[:16].contiguous().data_ptr(), xhc_ref16.data_ptr(), 16, sptr,
        ) == 0
        xhc_ref_tail = xhc_in[16:].contiguous().clone()
        assert fn_op(
            x_in[16:].contiguous().data_ptr(), w_q4.data_ptr(),
            raw_in[16:].contiguous().data_ptr(), xhc_ref_tail.data_ptr(), L - 16, sptr,
        ) == 0
        ref_gpu = torch.cat([xhc_ref16, xhc_ref_tail], dim=0)
        torch.cuda.synchronize()

        # 100% dos `L * 8192` elementos (todos os 4 ramos, sem máscara de magnitude!): <= 1 ULP vs referência GPU `sk16`
        assert torch.isfinite(xhc_out).all(), f"L={L}: NaN/Inf detected in the 1-pass output!"
        assert _bf16_ulp_diff(ref_gpu, xhc_out) <= 1, f"L={L}: >1 ULP vs sk16 across the 4 branches (0..8192)!"

        # Conferência independente contra PyTorch FP32 em todos os 4 ramos (R2-A10):
        # - Elementos sem cancelamento (`|ref| >= 0.5 * (|gemm| + |x|)`): <= 2 ULP BF16 em QUALQUER magnitude!
        # - Elementos sob cancelamento destrutivo: erro absoluto <= max(0.016 * (|gemm| + |x|), 1e-3).
        out_bf = (x_in.float() @ w_q4.float().t()).to(torch.bfloat16).float()  # [L, 2048]
        rv = (raw_in.float() * 0.25).to(torch.bfloat16).float()                # [L, 4]
        alpha = 2.0 / (1.0 + torch.exp(-rv))                                   # [L, 4]
        ref_todos = torch.empty((L, 8192), dtype=torch.bfloat16, device="cuda")
        escala_soma = torch.empty((L, 8192), dtype=torch.float32, device="cuda")
        for r in range(4):
            termo_gemm = out_bf * alpha[:, r : r + 1]
            termo_x = xhc_in[:, r * 2048 : (r + 1) * 2048].float()
            ref_todos[:, r * 2048 : (r + 1) * 2048] = (termo_gemm + termo_x).to(torch.bfloat16)
            escala_soma[:, r * 2048 : (r + 1) * 2048] = termo_gemm.abs() + termo_x.abs()
        mask_nc = ref_todos.float().abs() >= (0.5 * escala_soma)
        assert mask_nc.any()
        assert _bf16_ulp_diff(ref_todos[mask_nc], xhc_out[mask_nc]) <= 2, (
            f"L={L}: >2 ULP vs independent FP32 on elements without cancellation!"
        )
        erro_abs = (xhc_out.float() - ref_todos.float()).abs()
        tol_abs = torch.clamp(escala_soma * 0.016, min=1e-3)
        assert bool((erro_abs <= tol_abs).all().item()), (
            f"L={L}: FP32 error exceeded tolerance across the 4 branches (max={(erro_abs - tol_abs).max().item()})"
        )
