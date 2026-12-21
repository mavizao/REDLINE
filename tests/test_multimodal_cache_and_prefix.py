"""Pure-CPU unit tests for REDLINE v1.0.7 multimodal LRU cache, HTTP tokenization dedup, and Qwen4 prefix matching.

@package tests.test_multimodal_cache_and_prefix
@llmdoc Prova 100% em CPU: (1) cache LRU por BLAKE2b de mídias em `prefill.py` sem reprocessamento em turnos
        repetidos; (2) eliminação da 2ª tokenização redundante entre `conferir_pedido` e `gerar_streaming` em
        `mi300_worker.py`; (3) hit de prefixo multimodal por `digest_midias_ate` e multi-checkpoints `16k` em
        `qwen4_engine.py` quando novas mídias tardias são anexadas, preservando isolamento criptográfico total.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any

import numpy as np

from redline.engine.prefill import (
    CACHE_MIDIA_LRU_MAX_ENTRADAS,
    _obter_ou_processar_midia_lru,
    digest_midias_ate,
    preparar_entrada_multimodal,
)
from redline.engine.vision_tower import ConfigVisaoQwen, MidiaProcessada
from redline.server.backend.mi300_worker import MotorMI300


class _FakePrepVisao:
    """Stub leve de `PreprocessadorMultimodalQwen` que conta chamadas reais de imagem/PDF."""

    def __init__(self) -> None:
        self.cfg = ConfigVisaoQwen(
            depth=2,
            hidden_size=16,
            out_hidden_size=16,
            num_heads=2,
            intermediate_size=32,
            patch_size=16,
            temporal_patch_size=2,
            spatial_merge_size=2,
            in_channels=3,
            num_position_embeddings=64,
            image_token_id=151655,
            video_token_id=151656,
            vision_start_token_id=151652,
            vision_end_token_id=151653,
        )
        self.chamadas_img = 0
        self.chamadas_pdf = 0

    def _fazer_midia(self, tag: int) -> MidiaProcessada:
        # grid_thw = (1, 4, 4) com spatial_merge_size=2 -> unidade_merge=4 -> 4 tokens visuais
        return MidiaProcessada(
            tipo="imagem",
            pixel_values=np.full((16, 16), float(tag), dtype=np.float32),
            grid_thw=(1, 4, 4),
            num_tokens_llm=4,
            digest_blake2b=bytes([tag % 256]) * 16,
        )

    def processar_imagem_bytes(self, bruto: bytes) -> MidiaProcessada:
        self.chamadas_img += 1
        return self._fazer_midia(bruto[0] if bruto else 1)

    def processar_pdf_bytes(self, bruto: bytes) -> list[MidiaProcessada]:
        self.chamadas_pdf += 1
        return [self._fazer_midia(bruto[0] if bruto else 2), self._fazer_midia(99)]


def test_multimodal_lru_cache_hits_and_evicts_and_base64_fastpath() -> None:
    prep = _FakePrepVisao()
    img_bytes = b"\x89PNG\r\n\x1a\n" + b"A" * 256
    b64_clean = base64.b64encode(img_bytes).decode("ascii")
    b64_ws = b64_clean[:40] + "\n  " + b64_clean[40:]

    prompt_bruto = [10, 151652, 151655, 151653, 20, 30]
    r1 = preparar_entrada_multimodal(
        prompt_bruto, [{"tipo": "imagem", "mime": "image/png", "dados_b64": b64_clean}], prep
    )
    r2 = preparar_entrada_multimodal(
        prompt_bruto, [{"tipo": "imagem", "mime": "image/png", "dados_b64": b64_ws}], prep
    )
    assert prep.chamadas_img == 1, "Mesma imagem em turnos consecutivos não deve reprocessar Pillow/patchify"
    assert r1.prompt_ids == r2.prompt_ids
    assert r1.digest_midia == r2.digest_midia
    assert r1.faixas_midias == r2.faixas_midias
    assert r1.mrope_delta == r2.mrope_delta

    # PDF multi-página também é cacheado por BLAKE2b
    pdf_bytes = b"%PDF-1.7\n" + b"B" * 200
    b64_pdf = base64.b64encode(pdf_bytes).decode("ascii")
    p1 = preparar_entrada_multimodal(prompt_bruto, [{"tipo": "pdf", "mime": "application/pdf", "dados_b64": b64_pdf}], prep)
    p2 = preparar_entrada_multimodal(prompt_bruto, [{"tipo": "pdf", "mime": "application/pdf", "dados_b64": b64_pdf}], prep)
    assert prep.chamadas_pdf == 1
    assert p1.digest_midia == p2.digest_midia

    # Evicção LRU limitada a CACHE_MIDIA_LRU_MAX_ENTRADAS
    for i in range(CACHE_MIDIA_LRU_MAX_ENTRADAS + 5):
        _obter_ou_processar_midia_lru(prep, "imagem", bytes([i % 251]) + f"payload-{i}".encode())
    assert len(getattr(prep, "_cache_midias_lru")) == CACHE_MIDIA_LRU_MAX_ENTRADAS


def test_mi300_worker_deduplicates_second_tokenization_between_check_and_stream() -> None:
    class _TokContador:
        def __init__(self) -> None:
            self.chamadas = 0

        def codificar(self, texto: str) -> list[int]:
            self.chamadas += 1
            return list(range(max(1, len(texto) // 4)))

    tok = _TokContador()
    motor = MotorMI300(
        config_mi300={
            "modelo": "Qwen4-35B-A3B",
            "endpoint": "unix:///tmp/fake-redline-test.sock",
            "contexto_maximo": 262144,
            "vagas": 8,
            "prazo_s": 30.0,
        },
        transporte=lambda _req: iter([
            {"tipo": "inicio", "tokens_entrada": 100},
            {"tipo": "texto", "delta": "OK"},
            {"tipo": "fim", "tokens_entrada": 100, "tokens_saida": 1, "motivo": "fim_turno"},
        ]),
        tokenizador=tok,
    )

    pedido = {
        "id": "req_dedup_1",
        "sistema": "You are a helpful assistant.",
        "mensagens": [{"papel": "user", "conteudo": "hello world " * 500}],
        "max_tokens": 64,
        "temperatura": 0.0,
    }
    motor.conferir_pedido(pedido)
    assert tok.chamadas == 1

    eventos = list(motor.gerar_streaming(pedido))
    assert any(ev.get("tipo") == "fim" for ev in eventos)
    assert tok.chamadas == 1, "gerar_streaming deve reutilizar a contagem de conferir_pedido sem re-tokenizar"

    # Prompt diferente não deve dar falso hit
    pedido2 = dict(pedido, mensagens=[{"papel": "user", "conteudo": "different prompt " * 500}])
    motor.conferir_pedido(pedido2)
    assert tok.chamadas == 2
    list(motor.gerar_streaming(pedido2))
    assert tok.chamadas == 2


def test_qwen4_multimodal_prefix_hit_and_multi_ckpt_with_late_image() -> None:
    """Valida em CPU pura `_selecionar_slot`, `_calcular_pos_ckpt_prompt` e `_calcular_posicoes_ckpt_multi` no Qwen4."""
    from redline.engine.qwen4_engine import (
        EstadoSlotQwen4,
        MotorQwen4MI300,
        PoolCheckpointsGDNPLE,
        _criar_mv_tokens_u32,
    )

    motor = object.__new__(MotorQwen4MI300)
    motor._tem_mtp = False
    motor._fork_h2h_cow = True
    motor._passo_ckpt_multi = 16384
    motor.estados_gpu = {"dummy": True}
    motor._cfg_visao = None
    motor._cache_ram = None
    motor._pool_ckpts_gdn = PoolCheckpointsGDNPLE(max_entradas=16, max_bytes=1024 * 1024 * 1024)

    st0 = EstadoSlotQwen4(slot_id=0)
    st1 = EstadoSlotQwen4(slot_id=1)
    motor._slots = [st0, st1]

    # Turno 1: 40.000 tokens com imagem A em [1000, 1256) e imagem B tardia em [38000, 38256)
    prompt1 = [((i * 17) % 10000) + 1 for i in range(40000)]
    reg_a = b"IMG_A_HASH_16B!!"
    reg_b = b"IMG_B_HASH_16B!!"
    faixas1 = ((1000, 1256, reg_a), (38000, 38256, reg_b))
    dig1 = digest_midias_ate(faixas1, len(prompt1))
    assert dig1 is not None and len(dig1) == 16

    # Multi-checkpoints antecipados (4k/8k/12k) + 16k/32k DEVEM ser liberados mesmo com imagem B em 38000
    pos_multi = motor._calcular_posicoes_ckpt_multi(
        prompt1, inicio_pos=0, resetar_sempre=False, digest_midia=dig1, faixas_midias=faixas1
    )
    assert pos_multi == [4096, 8192, 12288, 16384, 32768]

    # Com QWEN4_CKPT_CEDO_PREFILL_FRIO=0 (atributo False), volta apenas a 16k/32k
    motor._qwen4_ckpt_cedo_prefill_frio = False
    assert motor._calcular_posicoes_ckpt_multi(
        prompt1, inicio_pos=0, resetar_sempre=False, digest_midia=dig1, faixas_midias=faixas1
    ) == [16384, 32768]
    motor._qwen4_ckpt_cedo_prefill_frio = True

    # ckpt_prompt pré-sufixo também deve ser encontrado fora da imagem B (recuando em múltiplos de 64 se necessário)
    pos_cp = motor._calcular_pos_ckpt_prompt(
        prompt1, inicio_pos=0, resetar_sempre=False, digest_midia=dig1, faixas_midias=faixas1
    )
    assert pos_cp is not None and pos_cp % 64 == 0
    assert digest_midias_ate(faixas1, pos_cp) is not None

    # Simula slot 0 preenchido após Turno 1
    st0.definir_tokens_em_cache(list(prompt1))
    st0.digest_midia = dig1
    st0.ocupado = False
    st0.ultimo_acesso = 10.0

    # Turno 2: estende Turno 1 para 44.000 tokens e anexa NOVA imagem C em [41000, 41256)
    prompt2 = list(prompt1) + [((i * 31) % 10000) + 1 for i in range(4000)]
    reg_c = b"IMG_C_HASH_16B!!"
    faixas2 = ((1000, 1256, reg_a), (38000, 38256, reg_b), (41000, 41256, reg_c))
    dig2 = digest_midias_ate(faixas2, len(prompt2))
    assert dig2 is not None and dig2 != dig1

    escolhido, reap, _ram = motor._selecionar_slot(
        prompt2,
        resetar_sempre=False,
        digest_midia=dig2,
        mv_prompt=_criar_mv_tokens_u32(prompt2),
        faixas_midias=faixas2,
    )
    assert escolhido is st0
    assert reap == 40000, "Nova imagem após 40k não pode invalidar o prefixo idêntico [0, 40000)"

    # Segurança: se a imagem A DENTRO de [0, 40000) mudou, mesmo com prompt_ids idênticos, DEVE recusar hit!
    st0.ocupado = False
    faixas_mod = ((1000, 1256, b"IMG_A_MODIFICADA"), (38000, 38256, reg_b), (41000, 41256, reg_c))
    dig_mod = digest_midias_ate(faixas_mod, len(prompt2))
    assert dig_mod is not None
    _est_mod, reap_mod, _ = motor._selecionar_slot(
        prompt2,
        resetar_sempre=False,
        digest_midia=dig_mod,
        mv_prompt=_criar_mv_tokens_u32(prompt2),
        faixas_midias=faixas_mod,
    )
    assert reap_mod == 0, "Imagem alterada dentro do prefixo deve impedir reuso silencioso"


def test_segment_tokenizer_cache_bit_exact_and_hits() -> None:
    """Valida `_CacheTokenizacaoSegmentosImStart` bit-exato, hits em turno seguinte e isolamento de stubs."""
    from types import SimpleNamespace
    from redline.engine.flash_next_engine import _CacheTokenizacaoSegmentosImStart

    class _TokFakeQwen:
        def __init__(self) -> None:
            self.chamadas_encode: list[str] = []

        def get_vocab(self) -> dict[str, int]:
            return {"<|im_start|>": 248045, "<|im_end|>": 248046}

        @property
        def added_tokens_decoder(self) -> dict[int, Any]:
            return {
                248045: SimpleNamespace(
                    content="<|im_start|>", lstrip=False, rstrip=False, single_word=False, normalized=False
                )
            }

        def encode(self, texto: str, add_special_tokens: bool = False) -> list[int]:
            self.chamadas_encode.append(texto)
            return [ord(c) for c in texto]

    tok = _TokFakeQwen()
    cache = _CacheTokenizacaoSegmentosImStart(tok)
    assert cache._ativo is True
    chamadas_pos_init = len(tok.chamadas_encode)

    bloco = "x" * 600
    t1 = (
        f"<|im_start|>system\n{bloco}<|im_end|>\n"
        f"<|im_start|>user\n{bloco}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    ids1 = cache.codificar(tok, t1)
    assert ids1 == [ord(c) for c in t1]
    chamadas_t1 = len(tok.chamadas_encode) - chamadas_pos_init
    assert chamadas_t1 == 3

    # Turno 2 reutiliza system e user do turno 1, tokenizando só a resposta nova e a nova pergunta
    t2 = (
        f"<|im_start|>system\n{bloco}<|im_end|>\n"
        f"<|im_start|>user\n{bloco}<|im_end|>\n"
        f"<|im_start|>assistant\nresposta nova<|im_end|>\n"
        f"<|im_start|>user\npergunta nova<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    antes_t2 = len(tok.chamadas_encode)
    ids2 = cache.codificar(tok, t2)
    assert ids2 == [ord(c) for c in t2]
    # Apenas os 2 segmentos inéditos ("assistant\nresposta nova..." e "user\npergunta nova...") foram tokenizados!
    assert len(tok.chamadas_encode) - antes_t2 == 2


def test_selecionar_midias_cauda_prefill_e_vetorizacao_mrope() -> None:
    """Valida `selecionar_midias_cauda_prefill`, `expandir_marcadores_pdf_em_ids` e M-RoPE vetorizado."""
    from redline.engine.prefill import (
        _calcular_faixas_midias_expandidas,
        expandir_marcadores_pdf_em_ids,
        selecionar_midias_cauda_prefill,
    )
    from redline.engine.vision_tower import (
        ConfigVisaoQwen,
        MidiaProcessada,
        calcular_posicoes_mrope_3d,
        expandir_tokens_midia,
    )

    cfg = ConfigVisaoQwen(
        image_token_id=248056,
        video_token_id=248057,
        vision_start_token_id=248053,
        vision_end_token_id=248054,
        spatial_merge_size=2,
    )
    # 1 imagem (grid 1,4,4 -> 4 toks) + 1 PDF 2 páginas (grid 1,2,4 -> 2 toks cada) + 1 vídeo (grid 2,2,2 -> 2 toks)
    m_img = MidiaProcessada("imagem", np.zeros((16, 4), dtype=np.float32), (1, 4, 4), 4, b"\x01" * 16)
    m_pdf1 = MidiaProcessada("imagem", np.zeros((8, 4), dtype=np.float32), (1, 2, 4), 2, b"\x02" * 16)
    m_pdf2 = MidiaProcessada("imagem", np.zeros((8, 4), dtype=np.float32), (1, 2, 4), 2, b"\x03" * 16)
    m_vid = MidiaProcessada("video", np.zeros((8, 4), dtype=np.float32), (2, 2, 2), 2, b"\x04" * 16)

    bruto = [10, 11, 248053, 248056, 248054, 12, 248053, 248056, 248054, 13, 248053, 248057, 248054, 14]
    com_pags = expandir_marcadores_pdf_em_ids(bruto, [1, 2], cfg)
    assert com_pags.count(248056) == 3

    grids_img = [m_img.grid_thw, m_pdf1.grid_thw, m_pdf2.grid_thw]
    grids_vid = [m_vid.grid_thw]
    exp = expandir_tokens_midia(com_pags, grids_img, grids_vid, cfg)
    faixas = _calcular_faixas_midias_expandidas(com_pags, [m_img, m_pdf1, m_pdf2], [m_vid], cfg)
    pos_3d, delta = calcular_posicoes_mrope_3d(exp, grids_img, grids_vid, cfg)

    assert len(faixas) == 4
    assert pos_3d.shape == (3, len(exp))
    assert delta == int(pos_3d.max()) + 1 - len(exp)

    # Reaproveitando até logo após m_img (pos = faixas[0][1] + 1), só m_pdf1, m_pdf2 e m_vid entram na cauda
    corte = faixas[0][1] + 1
    imgs_c, vids_c = selecionar_midias_cauda_prefill(exp, corte, [m_img, m_pdf1, m_pdf2], [m_vid], cfg)
    assert imgs_c == (m_pdf1, m_pdf2)
    assert vids_c == (m_vid,)

    # Corte no meio de m_img deve falhar explicitamente (fail-loud)
    try:
        selecionar_midias_cauda_prefill(exp, faixas[0][0] + 1, [m_img, m_pdf1, m_pdf2], [m_vid], cfg)
        raise AssertionError("Esperava ValueError ao cortar imagem ao meio")
    except ValueError:
        pass


def test_qwen4_ckpt_refcount_and_adaptive_a6() -> None:
    """Valida refcount de herança Fork H2H em multi-ckpts e dimensionamento adaptativo A6 do Qwen4."""
    from redline.engine.qwen4_engine import (
        CheckpointGDNPLEQwen4,
        EstadoSlotQwen4,
        MotorQwen4MI300,
        PoolCheckpointsGDNPLE,
    )

    motor = object.__new__(MotorQwen4MI300)
    pool = PoolCheckpointsGDNPLE(max_entradas=4, max_bytes=1024 * 1024 * 1024)
    motor._pool_ckpts_gdn = pool
    st0 = EstadoSlotQwen4(slot_id=0)
    st1 = EstadoSlotQwen4(slot_id=1)
    motor._slots = [st0, st1]

    ck = CheckpointGDNPLEQwen4(
        pos_tokens=8192,
        tokens=tuple(range(8192)),
        estados_cpu={"s": np.zeros((2,), dtype=np.float32)},
        h_alvo=np.zeros((1, 4), dtype=np.float32),
        do_pool=True,
        bytes_estimados=16,
        refcount=2,
    )
    st0.ckpts_prefixo[8192] = ck
    st1.ckpts_prefixo[8192] = ck

    # Liberar st0 decrementa refcount para 1 e mantém ck vivo em st1
    motor._liberar_ckpts_multi_slot(st0)
    assert ck.refcount == 1
    assert ck.invalidado is False
    assert 8192 in st1.ckpts_prefixo

    # Liberar st1 leva refcount a 0 e invalida/devolve ao pool
    motor._liberar_ckpts_multi_slot(st1)
    assert ck.refcount == 0
    assert ck.invalidado is True

    # Validação A6 adaptativo
    motor._qwen4_decode_passos_preemp_explicito = False
    motor._qwen4_decode_passos_por_chunk_preemptivo = 6
    motor._qwen4_a6_orcamento_decode_fracao = 0.45
    motor._qwen4_a6_ema_decode_ms = 5.0
    assert motor._calcular_passos_decode_preemptivo_a6(120.0) == 11  # ceil(0.45 * 120 / 5) = 11
    assert motor._calcular_passos_decode_preemptivo_a6(400.0) == 16  # clamp max 16
    assert motor._calcular_passos_decode_preemptivo_a6(20.0) == 6    # piso 6

    # Override explícito deve prevalecer
    motor._qwen4_decode_passos_preemp_explicito = True
    motor._qwen4_decode_passos_por_chunk_preemptivo = 2
    assert motor._calcular_passos_decode_preemptivo_a6(400.0) == 2


def test_a6_digest_midia_cache_h_fail_closed_tail_only_e_a7_a8_worker_hashes() -> None:
    """Valida A6 (fail-closed tail-only em `_digest_midia_cache_h`), A7 (hash integral base64 sem `id()`) e A8 (hash integral das mensagens)."""
    from redline.engine.prefill import _digest_midia_cache_h
    from redline.server.backend.mi300_worker import (
        MotorMI300,
        PreparoFerramentas,
        _assinatura_b64_compacta,
    )

    # A6: inputs_embeds com offset > 0 sem faixas_midias/digest_midia NUNCA pode retornar b"" (texto puro)
    fake_emb = object()
    assert _digest_midia_cache_h(fake_emb, None, (), 64, 128, inputs_embeds_offset=64) is None
    assert _digest_midia_cache_h(None, None, (), 64, 128, inputs_embeds_offset=0) == b""

    # A7: mesmas bordas de 4 KiB mas miolo diferente devem produzir assinaturas distintas (hash integral, sem id())
    borda = "A" * 5000
    s1 = borda + "BBBB" + borda
    s2 = borda + "CCCC" + borda
    s1_copia = "".join([borda, "BBBB", borda])
    assert _assinatura_b64_compacta(s1) != _assinatura_b64_compacta(s2)
    assert _assinatura_b64_compacta(s1) == _assinatura_b64_compacta(s1_copia)
    assert len(_assinatura_b64_compacta(s1)) == 2  # (len, blake2b_16), sem id()

    # A8: campos extras em mensagens alteram o digest de contagem de tokens
    prep = PreparoFerramentas(ferramentas=[], esquemas={}, prefixo="", chamada_unica=False)
    d1 = MotorMI300._assinatura_contagem_texto(
        [{"papel": "user", "conteudo": "oi", "nome": "alice"}], "", prep, None, None
    )
    d2 = MotorMI300._assinatura_contagem_texto(
        [{"papel": "user", "conteudo": "oi", "nome": "bob"}], "", prep, None, None
    )
    assert d1 != d2


def test_checkpoints_incrementais_desalinhados_qwen4_e_flash_next() -> None:
    """Valida captura de `ckpt_prompt` e multi-checkpoints `4k/8k/12k/16k+` em crescimento incremental com `inicio_pos % 64 != 0`."""
    from types import SimpleNamespace

    from redline.engine.flash_next_engine import MotorStandaloneMI300
    from redline.engine.qwen4_engine import MotorQwen4MI300, PoolCheckpointsGDNPLE

    # 1. Qwen4: _calcular_pos_ckpt_prompt com inicio_pos % 16 != 0 e % 64 != 0
    m_q4 = object.__new__(MotorQwen4MI300)
    m_q4.estados_gpu = {"dummy": True}
    m_q4._cfg_visao = None
    m_q4._passo_ckpt_multi = 16384
    m_q4._qwen4_ckpt_cedo_prefill_frio = True
    m_q4._pool_ckpts_gdn = PoolCheckpointsGDNPLE(max_entradas=64, max_bytes=1024 * 1024 * 1024)

    prompt_73k = [1] * 73500
    pos_cp = m_q4._calcular_pos_ckpt_prompt(prompt_73k, inicio_pos=72618, resetar_sempre=False)
    assert pos_cp == 73472
    assert pos_cp % 64 == 0
    assert pos_cp % 16 == 0
    assert 72618 < pos_cp <= len(prompt_73k) - 24

    # Incremento pequeno que não cruza nova fronteira de 64 antes dos últimos 24 tokens -> None
    assert m_q4._calcular_pos_ckpt_prompt([1] * 72650, inicio_pos=72618, resetar_sempre=False) is None

    # Com imagem tardia em [73450, 73490), recua em múltiplos de 64 mantendo > inicio_pos
    faixas_tarde = ((73450, 73490, b"IMG_TARDE_16B!!!"),)
    dig_tarde = digest_midias_ate(faixas_tarde, len(prompt_73k))
    assert dig_tarde is not None
    pos_cp_img = m_q4._calcular_pos_ckpt_prompt(
        prompt_73k, inicio_pos=72618, resetar_sempre=False, digest_midia=dig_tarde, faixas_midias=faixas_tarde
    )
    assert pos_cp_img == 73408
    assert pos_cp_img % 64 == 0

    # 2. Qwen4: _calcular_posicoes_ckpt_multi durante crescimento incremental com inicio_pos % 64 != 0
    assert m_q4._calcular_posicoes_ckpt_multi([1] * 50000, inicio_pos=24106, resetar_sempre=False) == [32768, 49152]
    assert m_q4._calcular_posicoes_ckpt_multi([1] * 17000, inicio_pos=5003, resetar_sempre=False) == [
        8192,
        12288,
        16384,
    ]
    # Imagem cobrindo 32768 bloqueia apenas 32768 e preserva 49152
    faixas_32k = ((32700, 32900, b"IMG_32K_HASH16B!"),)
    dig_32k = digest_midias_ate(faixas_32k, 50000)
    assert dig_32k is not None
    assert m_q4._calcular_posicoes_ckpt_multi(
        [1] * 50000, inicio_pos=24106, resetar_sempre=False, digest_midia=dig_32k, faixas_midias=faixas_32k
    ) == [49152]

    # 3. Flash-Next: _calcular_posicoes_ckpt_multi_flash durante crescimento incremental com reaproveitados % 64 != 0
    m_fl = object.__new__(MotorStandaloneMI300)
    m_fl._estados_slot_gpu = {"dummy": True}
    m_fl._flash_max_ckpts_prefixo = 64
    m_fl._flash_ckpt_cedo_prefill_frio = True

    trab_50k = SimpleNamespace(prompt_ids=[1] * 50000, resetar_sempre=False, digest_midia=b"", faixas_midias=())
    assert m_fl._calcular_posicoes_ckpt_multi_flash(trab_50k, reaproveitados=24106, pos_ckpt_alvo=49920) == [
        32768,
        49152,
    ]
    trab_17k = SimpleNamespace(prompt_ids=[1] * 17000, resetar_sempre=False, digest_midia=b"", faixas_midias=())
    assert m_fl._calcular_posicoes_ckpt_multi_flash(trab_17k, reaproveitados=5003, pos_ckpt_alvo=16960) == [
        8192,
        12288,
        16384,
    ]


def test_qwen4_selecionar_slot_log_recuo_prefixo_longo() -> None:
    """Valida busca binária `O(log N)` e log enxuto de divergência em `_selecionar_slot` quando prompt `> 32k` recua `< 50%`."""
    from redline.engine.qwen4_engine import (
        CheckpointGDNPLEQwen4,
        EstadoSlotQwen4,
        MotorQwen4MI300,
        _criar_mv_tokens_u32,
    )

    # 1. Busca binária exata de 1º token divergente
    mv_base = _criar_mv_tokens_u32([10, 20, 30, 40, 50])
    assert MotorQwen4MI300._encontrar_primeiro_token_divergente_mv(mv_base, _criar_mv_tokens_u32([99, 20, 30, 40, 50])) == 0
    assert MotorQwen4MI300._encontrar_primeiro_token_divergente_mv(mv_base, _criar_mv_tokens_u32([10, 20, 99, 40, 50])) == 2
    assert MotorQwen4MI300._encontrar_primeiro_token_divergente_mv(mv_base, _criar_mv_tokens_u32([10, 20, 30, 40, 99])) == 4
    assert MotorQwen4MI300._encontrar_primeiro_token_divergente_mv(mv_base, _criar_mv_tokens_u32([10, 20, 30, 40, 50])) == 5

    # 2. Cenário real de recuo >32k (<50% reuso): slot 0 em 70k com multi-ckpt em 32768; prompt altera token 34218
    logs: list[str] = []
    motor = object.__new__(MotorQwen4MI300)
    motor._tem_mtp = False
    motor._cache_ram = None
    motor._log = logs.append

    base_70k = [((i * 13) % 50000) + 1 for i in range(70000)]
    st0 = EstadoSlotQwen4(slot_id=0)
    st0.definir_tokens_em_cache(list(base_70k))
    st0.paginas = list(range(70000 // 16 + 1))
    st0.ocupado = False
    st0.ultimo_acesso = 1.0
    ck32 = CheckpointGDNPLEQwen4(
        pos_tokens=32768,
        tokens=list(base_70k[:32768]),
        estados_cpu={"s": object()},
        h_alvo=object(),
        do_pool=True,
        bytes_estimados=16,
    )
    st0.ckpts_prefixo[32768] = ck32
    motor._slots = [st0]

    prompt_div = list(base_70k)
    prompt_div[34218] = 99999
    escolhido, reap, _ = motor._selecionar_slot(prompt_div, resetar_sempre=False)
    assert escolhido is st0
    assert reap == 32768
    assert len(logs) == 1
    assert "recuo_prefixo:" in logs[0]
    assert "n_prompt=70000" in logs[0]
    assert "reap=32768" in logs[0]
    assert "slot_cand=0(len=70000)" in logs[0]
    assert "primeiro_tok_div=34218" in logs[0]
    assert f"prompt=99999 cache={base_70k[34218]}" in logs[0]

    # 3. NÃO deve logar quando reuso >= 50% (ex.: prompt 40k com hit em 32768 = 81.9%)
    logs.clear()
    st0.ocupado = False
    prompt_40k_ok = list(base_70k[:40000])
    prompt_40k_ok[34218] = 88888
    _, reap_ok, _ = motor._selecionar_slot(prompt_40k_ok, resetar_sempre=False)
    assert reap_ok == 32768
    assert logs == []

    # 4. NÃO deve logar quando n_prompt <= 32768 mesmo com reuso 0%
    logs.clear()
    st0.ocupado = False
    prompt_curto = [777] * 32768
    _, reap_curto, _ = motor._selecionar_slot(prompt_curto, resetar_sempre=False)
    assert reap_curto == 0
    assert logs == []

    # 5. NÃO deve logar quando resetar_sempre=True
    logs.clear()
    st0.ocupado = False
    _, reap_reset, _ = motor._selecionar_slot(prompt_div, resetar_sempre=True)
    assert reap_reset == 0
    assert logs == []

    # 6. Recuo via fork_h2h (slot 0 ocupado, slot 1 livre) e via miss frio (divergência no token 1200)
    st0.ocupado = True
    st1 = EstadoSlotQwen4(slot_id=1)
    st1.ocupado = False
    st1.ultimo_acesso = 2.0
    motor._slots = [st0, st1]
    logs.clear()
    esc_fk, reap_fk, _ = motor._selecionar_slot(prompt_div, resetar_sempre=False)
    assert esc_fk is st1
    assert reap_fk == 32768
    assert len(logs) == 1
    assert "modo=fork_h2h" in logs[0]
    assert "primeiro_tok_div=34218" in logs[0]

    st1.ocupado = False
    logs.clear()
    prompt_frio = list(base_70k)
    prompt_frio[1200] = 55555
    esc_fr, reap_fr, _ = motor._selecionar_slot(prompt_frio, resetar_sempre=False)
    assert esc_fr is st1
    assert reap_fr == 0
    assert len(logs) == 1
    assert "modo=frio" in logs[0]
    assert "primeiro_tok_div=1200" in logs[0]

    # 7. Robustez (A2): exceção em `_log` ou em `tokens_em_cache` corrompido não pode abortar `_selecionar_slot`
    st1.ocupado = False
    motor._log = lambda _msg: (_ for _ in ()).throw(RuntimeError("log falhou"))
    esc_rob, reap_rob, _ = motor._selecionar_slot(prompt_frio, resetar_sempre=False)
    assert esc_rob is st1
    assert reap_rob == 0





