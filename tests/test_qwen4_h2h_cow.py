"""Testes CPU-only do porte de Fork H2H CoW QSA para `MotorQwen4MI300`.

Valida sem tocar em GPU:
1. `AlocadorPaginasQSAQwen4`: `refcount`, `compartilhar_paginas_cow` (`4×138k` usando `1×` páginas com `0` alocação
   extra), `isolar_pagina_cow` (cópia de tensores KV reais das 4 caches QSA, bit-idêntica, `slot_src` intacto após
   mutação em `estado_dst`, rollback sem vazamento em erro), liberação, `truncar_paginas_slot`/`encolher_paginas_slot`,
   quarentena D2H somente quando `refcount == 0`, `evictar_lru` respeitando `ocupado=True` e páginas compartilhadas,
   e isolamento automático em `garantir_paginas` / `_garantir_paginas_slot` para escrita não-alinhada.
2. Atomicidade de `_validar_decremento_refcount_lote` (R1/R2/R3):
   - `_decrementar_refcount_lote` atômico sob underflow (zero mutação parcial);
   - `compartilhar_paginas_cow` Cenário A (página antiga com `rc=0`) e Cenário B (página em comum com `rc=1` ->
     fail-loud sem mascarar corrupção via `+1/-1`);
   - `liberar_paginas_slot` fail-loud antes de enfileirar quarentena D2H;
   - `drenar_quarentena` preservando entradas pendentes anteriores (`E1`) quando `E2` falha com underflow.
3. `bt_versao_prefixo` em TODAS as mutações não-append (`compartilhar_paginas_cow`, `isolar_pagina_cow`,
   `truncar_paginas_slot`/`encolher_paginas_slot`, `liberar_paginas_slot`, `_restaurar_slot_de_ram`) e commit
   pós-`.copy_()` nos caminhos HIP Graph B=1 (`_sincronizar_buf_paginas_slot`), Lote (`_sincronizar_paginas_lote`,
   `_sincronizar_paginas_lote_em_bloco` com faixas reais e dummy `None`) e Overlap Host-GPU.
4. `_copiar_fork_h2h_slot` / `_executar_fork_h2h`: proteção `slot_src.ocupado` em `try/finally`, modo CoW padrão
   (`QWEN4_FORK_H2H_COW=1`, `0` cópias em `[0, n-1)`, `1` página isolada na fronteira `n-1`, `0` `cuda.synchronize()`
   bloqueante), fallback `QWEN4_FORK_H2H_COW=0` por runs contíguos + blocos `<= BLOCO_COPIA_H2H_AVULSOS`, validação
   fail-loud da flag, isolamento de lookup compartilhado e telemetria `paginas_compartilhadas_total`.
5. Integração ponta-a-ponta com `CachePrefixoTier2RAM` (quarentena D2H mantendo `refcount` vivo enquanto DMA lê +
   restauração via `_restaurar_slot_de_ram` com runs contíguos e `bt_versao_prefixo += 1`).
6. Coalescência de admissão por sufixo líquido (`_estimar_novos_tokens_coalescencia` + `_loop_escalonador`):
   coalesce `4×128k` com sufixo curto em `B=4` antes do 1º decode e bloqueia prefill frio `> 2048` preservando A6.
7. Regressões pós-review R1:
   - `_preparar_paginas_livres` jamais corta folga de slots `ocupado=True` em lote `B=2`, corta apenas ociosos
     (`ocupado=False`), e `paginas_min_uso` é atualizado mesmo no retorno antecipado de `_garantir_paginas_decode`;
   - Fork H2H CoW com tensores pinned registra evento CUDA de leitura (`evento_leitura_fork` /
     `ckpt_prompt_evento_fork`), não bloqueia forks consecutivos e sincroniza em `PoolCheckpointsGDNPLE.devolver()`
     e `_sincronizar_evento_ckpt_prompt()` antes de reutilizar/sobrescrever o buffer pinned (com fallback para
     `cuda.synchronize()` quando `cuda.Event` inexiste);
   - Caminho `B=1` com `draft_pendente_x` isola páginas a partir de `min(pos_atual, draft_pos_sinc)` e recarrega
     `paginas_gpu` pós-isolamento antes de `_gerar_rascunhos_mtp_e_arvore` e `_executar_camada_draft_mtp_q4`.

@package megakernel.tests
@llmdoc Suite determinística CPU-only validando integralmente o porte do CoW de páginas QSA no `MotorQwen4MI300`.
"""

from __future__ import annotations

from collections import deque
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from redline.engine.qwen4_engine import (
    AlocadorPaginasQSAQwen4,
    CAMADAS_GDN_QWEN4,
    CheckpointGDNPLEQwen4,
    EOS_PLE,
    EstadoSlotQwen4,
    LIMIAR_PREFILL_CURTO_COALESCENCIA,
    MotorQwen4MI300,
    PAGINA_QSA,
    PoolCheckpointsGDNPLE,
    _PlanoForkH2HQwen4,
    _PrefillEmCursoQwen4,
    _TrabalhoQwen4,
    _criar_mv_tokens_u32,
)
from redline.engine.host_resources import CachePrefixoTier2RAM
from motor_simulado import motor_vazio, torch_parcial


class _EventoFakeD2H:
    """Evento sintético CUDA/ROCm para validar quarentena assíncrona com `refcount` CoW em CPU.

    @llmdoc Controla explicitamente `query()` e contabiliza sincronizações forçadas (`synchronize()`).
    """

    def __init__(self, concluido: bool = False) -> None:
        self.concluido = bool(concluido)
        self.syncs = 0

    def query(self) -> bool:
        """Retorna se o evento sintético já concluiu."""
        return self.concluido

    def synchronize(self) -> None:
        """Marca o evento como concluído incrementando o contador de sincronizações."""
        self.syncs += 1
        self.concluido = True


class _MonitorTensorCopia:
    """Envoltório de tensor CPU que registra cada `.copy_()` (fatia e quantidade) e opcionalmente injeta falha.

    @llmdoc Permite comprovar cópia incremental vs reenvio completo `[0:n_pags]` e atomicidade pós-`.copy_()` em CPU.
    """

    def __init__(
        self,
        tensor: torch.Tensor,
        registro: list[tuple[Any, int]],
        *,
        falhar_na_chamada: int | None = None,
        contador: list[int] | None = None,
    ) -> None:
        self._t = tensor
        self._reg = registro
        self._falhar = falhar_na_chamada
        self._cnt = contador if contador is not None else [0]
        self._item: Any = None

    def __getitem__(self, item: Any) -> "_MonitorTensorCopia":
        sub = _MonitorTensorCopia(
            self._t[item],
            self._reg,
            falhar_na_chamada=self._falhar,
            contador=self._cnt,
        )
        sub._item = item
        return sub

    def copy_(self, src: Any, non_blocking: bool = False) -> "_MonitorTensorCopia":
        """Registra a cópia e dispara erro sintético quando `falhar_na_chamada` é atingido."""
        self._cnt[0] += 1
        if self._falhar is not None and self._cnt[0] == self._falhar:
            raise RuntimeError("simulated failure in .copy_()")
        self._reg.append((self._item, int(self._t.numel())))
        self._t.copy_(src._t if isinstance(src, _MonitorTensorCopia) else src, non_blocking=non_blocking)
        return self

    def fill_(self, val: Any) -> "_MonitorTensorCopia":
        """Preenche a fatia subjacente com `val`."""
        self._t.fill_(val)
        return self


def _criar_motor_qwen4_cpu(
    *,
    vagas: int = 4,
    total_paginas: int = 256,
    kv_shape: tuple[int, ...] = (16, 4),
) -> MotorQwen4MI300:
    """Monta uma instância leve de `MotorQwen4MI300` em CPU sem carregar pesos nem tocar em GPU.

    @param vagas Quantidade de slots independentes.
    @param total_paginas Capacidade física do pool `AlocadorPaginasQSAQwen4`.
    @param kv_shape Forma por página dos tensores KV sintéticos QSA.
    @return Instância configurada para testes unitários determinísticos em CPU.
    @llmdoc Reproduz os atributos exigidos por `_copiar_fork_h2h_slot`, `_executar_fork_h2h`, `_restaurar_slot_de_ram`,
            `_salvar_slot_em_ram_se_elegivel`, `_resetar_estado_slot`, `_metricas_cache_radix` e `_loop_escalonador`,
            incluindo as 30 camadas GDN e 2 buffers PLE esperados por `_resetar_estado_slot` e Tier-2 RAM.
    """
    m = motor_vazio(MotorQwen4MI300)
    m.torch = torch
    m.vagas = vagas
    m.contexto_max = max(262144, total_paginas * PAGINA_QSA)
    m.paginas_qsa = total_paginas
    m._teto_paginas_qsa = total_paginas
    m._buckets_lote = (1, 2, 4) if vagas >= 4 else (1, 2)
    m._b_max_lote = max(m._buckets_lote)
    m._slot_pad = vagas
    m._pagina_pad = total_paginas
    m._trava_gpu = threading.Lock()
    m._cond_slots = threading.Condition(m._trava_gpu)
    m._cond_escalonador = threading.Condition()
    m._fila_trabalhos = deque()
    m._fechado = False
    m._encerrando = False
    m._em_curso_gpu = 0
    m._lote_previsto_prefill = 0
    m._tem_mtp = True
    m._usar_dflash2 = False
    m._usar_hip_graph = False
    m._usar_megagrafo_b1 = False
    m._usar_megagrafo_lote = False
    m._usar_megagrafo_temp = False
    m._usar_overlap_host_lote = False
    m._usar_lote_otimizar_copias = True
    m._coalescer_admissao_curta = True
    m._fork_h2h_cow = True
    m._lib_hip = None
    m._lib_dec = None
    m._lib_spec = None
    m._lib_lookup = None
    m._lookup_compartilhado = None
    m._cache_ram = SimpleNamespace(metricas=lambda: {"habilitado": False})
    m._pool_prep = SimpleNamespace(metricas=lambda: {"ativo": False})
    m._perfil_host = SimpleNamespace(para_dict=lambda: {"cpu_nucleos": 1})
    m._metricas_carga_shards = {}
    m.tabela_ple_gpu = torch.zeros((1,), dtype=torch.uint8)
    m._grafos_target = {}
    m._grafos_draft_sync = {}
    m._grafos_draft_cadeia = {}
    m._voo_megagrafo_b1 = None
    m._voo_megagrafo_lote = None
    m._estado_megagrafo_b1_pendente = None
    m._buf_paginas_chave = None
    m._buf_paginas_prefixo_versao_hg = -1
    m._buf_paginas_lote_chaves = [None] * m._b_max_lote
    m._buf_paginas_lote_prefixo_versao_hg = [-1] * m._b_max_lote
    m._total_requisicoes = 0
    m._total_prefix_hits = 0
    m._total_tokens_reaproveitados = 0
    m._total_forks_h2h = 0
    m._total_tokens_fork_h2h = 0
    m._total_tier2_restores = 0
    m._total_ckpts_multi_hits = 0
    m._total_passos_mtp = 0
    m._total_tokens_aceitos_mtp = 0
    m._total_lookup_hits = 0
    m._total_passos_lookup_t8 = 0
    m._total_tokens_aceitos_lookup_t8 = 0
    m._total_passos_arvore_m16 = 0
    m._total_tokens_aceitos_arvore_m16 = 0
    m._total_passos_dflash2 = 0
    m._total_tokens_aceitos_dflash2 = 0
    m._passos_por_bucket = {b: 0 for b in m._buckets_lote}
    m._log = lambda _msg: None
    m.eos_ids = {EOS_PLE}
    m.tokenizador = SimpleNamespace(decode=lambda ids, **_kw: "".join(f"t{i}" for i in ids))
    m._alocador_qsa = AlocadorPaginasQSAQwen4(total_paginas, torch)
    m._slots = [EstadoSlotQwen4(slot_id=i) for i in range(vagas)]

    # Prefixos QSA sintéticos (target + draft) com as 4 chaves reais de `_mapa_kv_qsa()`.
    m._prefixos_qsa = ("model.layers.3.self_attn", "mtp.layers.0.self_attn")
    estados_gpu: dict[str, torch.Tensor] = {}
    for pref in m._prefixos_qsa:
        for suf in ("k_cache", "v_cache", "raw_key_cache", "compressed_key_cache"):
            estados_gpu[f"{pref}.{suf}"] = torch.zeros((total_paginas + 2, *kv_shape), dtype=torch.float32)

    for c in CAMADAS_GDN_QWEN4:
        p = f"model.layers.{c}.linear_attn"
        estados_gpu[f"{p}.estado_S"] = torch.zeros((vagas + 1, 2, 2), dtype=torch.float32)
        estados_gpu[f"{p}.conv_state"] = torch.zeros((vagas + 1, 2, 3), dtype=torch.float32)
    estados_gpu["model.layers.1.ple.ple_ngram_state"] = torch.full((vagas + 1, 2), EOS_PLE, dtype=torch.int64)
    estados_gpu["model.layers.1.ple.ple_conv_state"] = torch.zeros((vagas + 1, 2, 9), dtype=torch.float32)
    m.estados_gpu = estados_gpu

    m._zerar_gdn_replay_slots = lambda _slots_ids: None  # type: ignore[method-assign]
    m._materializar_estado_b1_se_pendente = lambda *_a, **_kw: None  # type: ignore[method-assign]
    m._garantir_gdn_comitado_slots = lambda *_a, **_kw: None  # type: ignore[method-assign]
    m._sincronizar_ple_ngram_slot = lambda *_a, **_kw: None  # type: ignore[method-assign]
    m._sincronizar_evento_ckpt_prompt = lambda *_a, **_kw: None  # type: ignore[method-assign]
    m._sincronizar_d2h_tier2_seguro = lambda *_a, **_kw: None  # type: ignore[method-assign]
    m._invalidar_dflash2_slot = lambda *_a, **_kw: None  # type: ignore[method-assign]
    return m


def _preparar_origem_fork_q4(
    m: MotorQwen4MI300,
    st_src: EstadoSlotQwen4,
    *,
    pos_tokens: int,
    ocupado: bool = True,
) -> tuple[list[int], _PlanoForkH2HQwen4]:
    """Popula `st_src` com `pos_tokens` e KV reais e devolve `(toks, plano)` pronto para Fork H2H.

    @param m Motor Qwen4 sintético CPU.
    @param st_src Slot de origem.
    @param pos_tokens Comprimento do prefixo em tokens (múltiplo de `PAGINA_QSA`).
    @param ocupado Flag inicial de `st_src.ocupado`.
    @return Tupla `(tokens, plano)`.
    @llmdoc Preenche os 4 tensores QSA (`k_cache`, `v_cache`, `raw_key_cache`, `compressed_key_cache`) com valores
            distintos por página para detectar qualquer omissão ou corrupção na cópia CoW/fallback.
    """
    toks = [100 + (i % 251) for i in range(pos_tokens)]
    n_pags = (pos_tokens + PAGINA_QSA - 1) // PAGINA_QSA
    m._alocador_qsa.garantir_paginas(st_src, pos_tokens, m._slots, m._resetar_estado_slot)
    for idx_p, pag_fis in enumerate(st_src.paginas[:n_pags]):
        for idx_k, (nome_kv, t_kv) in enumerate(m._mapa_kv_qsa().items()):
            t_kv[pag_fis].fill_(float((idx_k + 1) * 1000 + idx_p))

    st_src.ocupado = ocupado
    st_src.definir_tokens_em_cache(toks)
    st_src.draft_pos_sinc = pos_tokens
    st_src.h_alvo_ultimo = torch.ones((1, 8), dtype=torch.bfloat16) * 4.0
    estados_ckpt = {
        "model.layers.0.linear_attn.estado_S": torch.ones((2, 2), dtype=torch.float32) * 7.0,
        "model.layers.0.linear_attn.conv_state": torch.ones((2, 3), dtype=torch.float32) * 3.0,
        "model.layers.1.ple.ple_ngram_state": torch.tensor([11, 22], dtype=torch.int64),
        "model.layers.1.ple.ple_conv_state": torch.ones((2, 9), dtype=torch.float32) * 2.0,
    }
    ckpt = CheckpointGDNPLEQwen4(
        pos_tokens=pos_tokens,
        tokens=tuple(toks),
        estados_cpu=estados_ckpt,
        h_alvo=torch.ones((1, 8), dtype=torch.bfloat16) * 5.0,
        digest_midia=b"",
        mrope_delta=0,
        do_pool=True,
        pos_prefill_puro=pos_tokens,
    )
    st_src.ckpts_prefixo[pos_tokens] = ckpt
    plano = _PlanoForkH2HQwen4(
        slot_origem=st_src,
        geracao_origem=st_src.geracao,
        pos_tokens=pos_tokens,
        num_paginas=n_pags,
        paginas_origem_snapshot=tuple(int(p) for p in st_src.paginas[:n_pags]),
        ckpt=ckpt,
        digest_midia=b"",
        mrope_delta=0,
    )
    return toks, plano


# ---------------------------------------------------------------------------
# 1. AlocadorPaginasQSAQwen4: CoW 4×138k, isolamento KV real, quarentena e LRU
# ---------------------------------------------------------------------------


def test_qwen4_alocador_cow_4x138k_zero_paginas_extras_e_refcount_exato() -> None:
    """4 slots de 138k tokens compartilhando prefixo via CoW consomem exatamente 1× páginas (0 alocação extra)."""
    tokens_138k = 138_000
    n_pags_138k = (tokens_138k + PAGINA_QSA - 1) // PAGINA_QSA  # 8.625 páginas
    total_pool = n_pags_138k + 32  # 8.657 páginas (impossível comportar 4× = 34.500 sem CoW!)
    aloc = AlocadorPaginasQSAQwen4(total_pool, torch)
    slots = [EstadoSlotQwen4(slot_id=i) for i in range(4)]

    aloc.garantir_paginas(slots[0], tokens_138k, slots, lambda *_a: None)
    assert len(slots[0].paginas) == n_pags_138k
    assert aloc.paginas_usadas == n_pags_138k
    assert aloc.paginas_livres == 32
    assert aloc.paginas_compartilhadas_total == 0
    assert aloc.refcount_pagina(slots[0].paginas[0]) == 1
    assert aloc.refcount_pagina(aloc._livres[0]) == 0
    # Append puro não incrementa `bt_versao` nem `bt_versao_prefixo`.
    assert slots[0].bt_versao == 0
    assert slots[0].bt_versao_prefixo == 0

    # Compartilha o prefixo 138k para 3 slots adicionais (4×138k) com ZERO páginas novas alocadas!
    for idx_dst in (1, 2, 3):
        aloc.compartilhar_paginas_cow(slots[idx_dst], slots[0].paginas)
        assert slots[idx_dst].paginas == slots[0].paginas
        assert slots[idx_dst].paginas is not slots[0].paginas
        assert slots[idx_dst].bt_versao == 1
        assert slots[idx_dst].bt_versao_prefixo == 1

    assert aloc.paginas_usadas == n_pags_138k
    assert aloc.paginas_livres == 32
    assert aloc.paginas_compartilhadas_total == n_pags_138k
    assert aloc.refcount_pagina(slots[0].paginas[0]) == 4
    assert aloc.refcount_pagina(slots[0].paginas[-1]) == 4

    # Fail-loud: não pode compartilhar página livre (`refcount == 0`) nem fora do pool.
    pag_livre = aloc._livres[0]
    with pytest.raises(ValueError, match="refcount=0"):
        aloc.compartilhar_paginas_cow(slots[1], [pag_livre])
    with pytest.raises(ValueError, match="out of valid range"):
        aloc.compartilhar_paginas_cow(slots[1], [total_pool])




def test_qwen4_liberacao_truncar_quarentena_d2h_e_evictar_lru() -> None:
    """Páginas só retornam a `_livres` quando `refcount == 0` (incl. quarentena D2H) e `evictar_lru` respeita `ocupado`."""
    aloc = AlocadorPaginasQSAQwen4(32, torch)
    st0, st1, st2 = EstadoSlotQwen4(slot_id=0), EstadoSlotQwen4(slot_id=1), EstadoSlotQwen4(slot_id=2)
    slots = [st0, st1, st2]

    aloc.garantir_paginas(st0, 8 * PAGINA_QSA, slots, lambda v: aloc.liberar_paginas_slot(v))
    pags = list(st0.paginas)
    aloc.compartilhar_paginas_cow(st1, pags)
    aloc.compartilhar_paginas_cow(st2, pags)
    assert aloc.paginas_livres == 24
    assert aloc.paginas_compartilhadas_total == 8

    # Libera st0 -> refcount 3 -> 2; zero páginas voltam a `_livres`.
    aloc.liberar_paginas_slot(st0)
    assert aloc.paginas_livres == 24
    assert all(aloc.refcount_pagina(p) == 2 for p in pags)

    # Encolhe/trunca st1 para 4 páginas -> [4..7] caem 2 -> 1; zero páginas voltam a `_livres`.
    v_pref_ant = st1.bt_versao_prefixo
    aloc.encolher_paginas_slot(st1, 4)
    assert st1.bt_versao_prefixo == v_pref_ant + 1
    assert aloc.paginas_livres == 24
    assert aloc.paginas_compartilhadas_total == 4
    assert all(aloc.refcount_pagina(p) == 1 for p in pags[4:])

    # Libera st1 com evento D2H pendente -> quarentena segura o refcount de [0..3] enquanto DMA lê!
    ev_d2h = _EventoFakeD2H(concluido=False)
    aloc.liberar_paginas_slot(st1, evento_d2h=ev_d2h)
    assert aloc.paginas_em_quarentena == 4
    assert all(aloc.refcount_pagina(p) == 2 for p in pags[:4])

    # Libera st2 -> [4..7] atingem rc=0 e voltam; [0..3] seguem protegidas pela quarentena (rc=1)!
    aloc.liberar_paginas_slot(st2)
    assert aloc.paginas_livres == 28
    assert all(aloc.refcount_pagina(p) == 1 for p in pags[:4])
    assert all(aloc.refcount_pagina(p) == 0 for p in pags[4:])
    assert set(pags[:4]).isdisjoint(aloc._livres)

    # Conclui DMA e drena -> [0..3] finalmente retornam a `_livres`.
    ev_d2h.concluido = True
    assert aloc.drenar_quarentena(forcar_sync=False) == 4
    assert aloc.paginas_em_quarentena == 0
    assert aloc.paginas_livres == 32
    assert aloc.paginas_compartilhadas_total == 0
    assert len(aloc._refcount) == 0

    # `evictar_lru`: nunca expulsa `ocupado=True` e continua quando vítima compartilha páginas com slot ocupado.
    aloc2 = AlocadorPaginasQSAQwen4(20, torch)
    a0 = EstadoSlotQwen4(slot_id=0, ocupado=True, ultimo_acesso=0.1)
    a1 = EstadoSlotQwen4(slot_id=1, ocupado=False, ultimo_acesso=1.0)
    a2 = EstadoSlotQwen4(slot_id=2, ocupado=False, ultimo_acesso=2.0)
    a3 = EstadoSlotQwen4(slot_id=3, ocupado=True, ultimo_acesso=3.0)
    lista_a = [a0, a1, a2, a3]

    aloc2.garantir_paginas(a0, 10 * PAGINA_QSA, lista_a, lambda v: aloc2.liberar_paginas_slot(v))
    pags_a0 = list(a0.paginas)
    aloc2.compartilhar_paginas_cow(a1, pags_a0[:9])
    aloc2.garantir_paginas(a1, 10 * PAGINA_QSA, lista_a, lambda v: aloc2.liberar_paginas_slot(v))
    aloc2.garantir_paginas(a2, 9 * PAGINA_QSA, lista_a, lambda v: aloc2.liberar_paginas_slot(v))
    assert aloc2.paginas_livres == 0

    evictados: list[int] = []

    def _reset_a(vit: EstadoSlotQwen4) -> None:
        evictados.append(vit.slot_id)
        aloc2.liberar_paginas_slot(vit)

    aloc2.garantir_paginas(a3, 5 * PAGINA_QSA, lista_a, _reset_a)
    assert evictados == [1, 2]
    assert a0.paginas == pags_a0
    assert len(a3.paginas) == 5
    assert aloc2.paginas_livres == 5

    # Pool esgotado com único ocioso só contendo páginas compartilhadas com `a0` ocupado -> RuntimeError fail-loud!
    a1.ocupado = False
    a1.ultimo_acesso = 0.5
    aloc2.compartilhar_paginas_cow(a1, pags_a0[:8])
    a4 = EstadoSlotQwen4(slot_id=4, ocupado=True)
    with pytest.raises(RuntimeError, match="Qwen4 QSA paged pool exhausted"):
        aloc2.garantir_paginas(a4, 6 * PAGINA_QSA, [a0, a1, a3, a4], _reset_a)
    assert a0.paginas == pags_a0


# ---------------------------------------------------------------------------
# 2. Atomicidade R1/R2/R3: _validar_decremento_refcount_lote, Cenários A/B, E1/E2
# ---------------------------------------------------------------------------


def test_qwen4_atomicidade_refcount_lote_cenarios_a_b_quarentena_e_drenar_e1() -> None:
    """Valida atomicidade de `_validar_decremento_refcount_lote`, Cenários A/B, fail-loud em quarentena e preservação E1."""
    m = _criar_motor_qwen4_cpu(vagas=2, total_paginas=16)
    aloc = m._alocador_qsa
    st0, st1 = m._slots[0], m._slots[1]
    aloc.garantir_paginas(st0, 48, m._slots, m._resetar_estado_slot)
    kv_t = torch.arange(16 * 4, dtype=torch.float32).reshape(16, 4)
    p0 = st0.paginas[0]
    aloc.compartilhar_paginas_cow(st1, st0.paginas)
    assert st1.bt_versao_prefixo == 1

    # 1) `isolar_pagina_cow` copia KV real e incrementa `bt_versao_prefixo`.
    v_pref_antes = st1.bt_versao_prefixo
    p_nova = aloc.isolar_pagina_cow(st1, 0, [kv_t], m._slots, m._resetar_estado_slot)
    assert p_nova != p0
    assert torch.equal(kv_t[p_nova], kv_t[p0])
    assert st1.bt_versao_prefixo == v_pref_antes + 1

    # 2) `truncar_paginas_slot` incrementa `bt_versao_prefixo`.
    v_pref_t = st1.bt_versao_prefixo
    aloc.truncar_paginas_slot(st1, 2)
    assert st1.bt_versao_prefixo == v_pref_t + 1

    # 3) `_decrementar_refcount_lote` atômico: underflow no 2º item não muta o 1º item!
    p_valida = st1.paginas[1]
    rc_antes = aloc.refcount_pagina(p_valida)
    assert aloc._decrementar_refcount(p_nova) is True
    with pytest.raises(RuntimeError, match="double free / refcount underflow"):
        aloc._decrementar_refcount_lote([p_valida, p_nova])
    assert aloc.refcount_pagina(p_valida) == rc_antes
    # Página fora do pool (ex.: `_pagina_pad`) é ignorada sem underflow.
    assert aloc._decrementar_refcount(m._pagina_pad) is False

    # 4) `liberar_paginas_slot` valida fail-loud ANTES de enfileirar na quarentena D2H!
    ev_pend = _EventoFakeD2H(concluido=False)
    with pytest.raises(RuntimeError, match="double free / refcount underflow"):
        aloc.liberar_paginas_slot(st1, evento_d2h=ev_pend)
    assert len(aloc._paginas_em_voo_d2h) == 0
    assert aloc.paginas_em_quarentena == 0

    # Restaura `p_nova` para liberar `st1` normalmente e conferir incremento de `bt_versao_prefixo`.
    aloc._refcount[p_nova] = 1
    v_pref_l = st1.bt_versao_prefixo
    aloc.liberar_paginas_slot(st1)
    assert st1.bt_versao_prefixo == v_pref_l + 1

    # 5) `compartilhar_paginas_cow`: Cenário A (página antiga com rc=0) -> 0 vazamento na origem!
    rc_src_antes = {p: aloc.refcount_pagina(p) for p in st0.paginas}
    st1.paginas = [p_nova]
    with pytest.raises(RuntimeError, match="double free / refcount underflow"):
        aloc.compartilhar_paginas_cow(st1, st0.paginas)
    assert {p: aloc.refcount_pagina(p) for p in st0.paginas} == rc_src_antes
    assert st1.paginas == [p_nova]

    # 6) `compartilhar_paginas_cow`: Cenário B (página em comum com rc=1) -> fail-loud sem mascarar por +1/-1!
    st1.paginas = [st0.paginas[0]]
    assert aloc.refcount_pagina(st0.paginas[0]) == 1
    with pytest.raises(RuntimeError, match="insufficient refcount"):
        aloc.compartilhar_paginas_cow(st1, st0.paginas)
    assert {p: aloc.refcount_pagina(p) for p in st0.paginas} == rc_src_antes
    st1.paginas.clear()

    # 7) `drenar_quarentena`: preserva `E1` (pendente) quando `E2` (pronta) falha com underflow!
    ev1 = _EventoFakeD2H(concluido=False)
    ev2 = _EventoFakeD2H(concluido=True)
    p_q1 = st0.paginas[0]
    p_q2 = p_nova  # rc=0 -> underflow ao drenar E2
    aloc._paginas_em_voo_d2h.append((ev1, [p_q1]))
    aloc._paginas_em_voo_d2h.append((ev2, [p_q2]))
    aloc._total_paginas_quarentena = 2
    with pytest.raises(RuntimeError, match="double free / refcount underflow"):
        aloc.drenar_quarentena()
    assert len(aloc._paginas_em_voo_d2h) == 2
    assert aloc._paginas_em_voo_d2h[0] == (ev1, [p_q1])
    assert aloc._paginas_em_voo_d2h[1] == (ev2, [p_q2])
    aloc._paginas_em_voo_d2h.clear()
    aloc._total_paginas_quarentena = 0


# ---------------------------------------------------------------------------
# 3. bt_versao_prefixo e commit pós-.copy_() nos caminhos HIP Graph do Qwen4
# ---------------------------------------------------------------------------


def test_qwen4_bt_versao_prefixo_e_commit_pos_copy_hip_graph_b1_e_lote() -> None:
    """Confere cópia incremental em append, reenvio completo sob `bt_versao_prefixo`, faixas dummy e commit pós-`.copy_()`."""
    b_max = 3
    pag_stride = 16
    m = _criar_motor_qwen4_cpu(vagas=2, total_paginas=32)
    m._b_max_lote = b_max
    m._pagina_pad = 999
    m._buf_paginas_lote_chaves = [None] * b_max
    m._buf_paginas_lote_prefixo_versao_hg = [-1] * b_max

    # --- A) Caminho B=1 (`_sincronizar_buf_paginas_slot`) ---
    reg_b1: list[tuple[Any, int]] = []
    raw_b1 = torch.full((pag_stride,), 999, dtype=torch.int64)
    m._buf_paginas_gpu = _MonitorTensorCopia(raw_b1, reg_b1)
    m._pin_paginas_b1 = torch.full((4, pag_stride), 999, dtype=torch.int64)
    m._pin_paginas_b1_np = m._pin_paginas_b1.numpy()

    st0, st1 = m._slots[0], m._slots[1]
    m._alocador_qsa.garantir_paginas(st0, 3 * PAGINA_QSA, m._slots, m._resetar_estado_slot)
    m._alocador_qsa.compartilhar_paginas_cow(st1, st0.paginas)

    # 1ª sync de st1: envia todas as 3 páginas e commita `_buf_paginas_prefixo_versao_hg`.
    m._sincronizar_buf_paginas_slot(st1)
    assert reg_b1[-1][1] == 3
    assert raw_b1[:3].tolist() == st1.paginas
    assert m._buf_paginas_prefixo_versao_hg == st1.bt_versao_prefixo

    # Append puro (4ª página): `bt_versao_prefixo` inalterado -> cópia incremental de apenas 1 elemento!
    m._alocador_qsa.garantir_paginas(st1, 4 * PAGINA_QSA, m._slots, m._resetar_estado_slot)
    m._sincronizar_buf_paginas_slot(st1)
    assert reg_b1[-1][1] == 1
    assert raw_b1[:4].tolist() == st1.paginas

    # Isolamento CoW na página 0 (mutação de prefixo): `bt_versao_prefixo` sobe -> força reenvio completo `[0:4]`!
    m._alocador_qsa.isolar_pagina_cow(st1, 0, m._mapa_kv_qsa(), m._slots, m._resetar_estado_slot)
    m._sincronizar_buf_paginas_slot(st1)
    assert reg_b1[-1][1] == 4
    assert raw_b1[:4].tolist() == st1.paginas
    assert m._buf_paginas_prefixo_versao_hg == st1.bt_versao_prefixo

    # Mesmo se apenas `bt_versao_prefixo` for mutado (sem mudar `bt_versao`), força reenvio completo!
    st1.bt_versao_prefixo += 1
    assert m._pagina_b1_dessincronizada(st1) is True
    m._sincronizar_buf_paginas_slot(st1)
    assert reg_b1[-1][1] == 4
    assert m._buf_paginas_prefixo_versao_hg == st1.bt_versao_prefixo

    # Falha em `.copy_()` NÃO commita `_buf_paginas_chave` nem `_buf_paginas_prefixo_versao_hg`!
    m._buf_paginas_gpu = _MonitorTensorCopia(raw_b1, reg_b1, falhar_na_chamada=1)
    st1.bt_versao_prefixo += 1
    with pytest.raises(RuntimeError, match="simulated failure"):
        m._sincronizar_buf_paginas_slot(st1)
    assert m._buf_paginas_chave is None
    assert m._buf_paginas_prefixo_versao_hg == -1

    # --- B) Caminho Lote (`_sincronizar_paginas_lote` e `_sincronizar_paginas_lote_em_bloco` com dummy `None`) ---
    reg_lote: list[tuple[Any, int]] = []
    raw_lote = torch.full((b_max, pag_stride), 999, dtype=torch.int64)
    m._buf_paginas_lote_gpu = _MonitorTensorCopia(raw_lote, reg_lote)
    m._pin_paginas_lote = torch.full((b_max, pag_stride), 999, dtype=torch.int64)
    m._pin_paginas_lote_np = m._pin_paginas_lote.numpy()

    # Sync em bloco com 2 slots reais + 1 faixa dummy (`None`) -> 5-tuplas consistentes, dummy recebe pref_v = -1!
    m._sincronizar_paginas_lote_em_bloco([(0, st0), (1, st1), (2, None)])
    assert raw_lote[0, : len(st0.paginas)].tolist() == st0.paginas
    assert raw_lote[1, : len(st1.paginas)].tolist() == st1.paginas
    assert int(raw_lote[2, 0].item()) == 999
    assert m._buf_paginas_lote_prefixo_versao_hg == [st0.bt_versao_prefixo, st1.bt_versao_prefixo, -1]

    # Append puro em st0 + st1 -> cópia incremental de 1 página por faixa!
    reg_lote.clear()
    m._alocador_qsa.garantir_paginas(st0, 4 * PAGINA_QSA, m._slots, m._resetar_estado_slot)
    m._alocador_qsa.garantir_paginas(st1, 5 * PAGINA_QSA, m._slots, m._resetar_estado_slot)
    m._sincronizar_paginas_lote_em_bloco([(0, st0), (1, st1)])
    assert [n for _it, n in reg_lote] == [1, 1]

    # Isolamento CoW na página 1 de st1 -> faixa 1 reenvia todas as 5 páginas!
    reg_lote.clear()
    m._alocador_qsa.isolar_pagina_cow(st1, 1, m._mapa_kv_qsa(), m._slots, m._resetar_estado_slot)
    assert m._pagina_lote_dessincronizada(1, st1) is True
    m._sincronizar_paginas_lote(1, st1)
    assert reg_lote[-1][1] == 5
    assert raw_lote[1, :5].tolist() == st1.paginas
    assert m._buf_paginas_lote_prefixo_versao_hg[1] == st1.bt_versao_prefixo

    # Falha na 2ª cópia de `_sincronizar_paginas_lote_em_bloco`: faixa 0 commita (já copiou), faixa 1 fica invalidada!
    st0.bt_versao_prefixo += 1
    st1.bt_versao_prefixo += 1
    m._buf_paginas_lote_gpu = _MonitorTensorCopia(raw_lote, reg_lote, falhar_na_chamada=2)
    with pytest.raises(RuntimeError, match="simulated failure"):
        m._sincronizar_paginas_lote_em_bloco([(0, st0), (1, st1)])
    assert m._buf_paginas_lote_chaves[0] is not None
    assert m._buf_paginas_lote_prefixo_versao_hg[0] == st0.bt_versao_prefixo
    assert m._buf_paginas_lote_chaves[1] is None
    assert m._buf_paginas_lote_prefixo_versao_hg[1] == -1


def test_qwen4_overlap_mg_b1_e_lote_isola_cow_e_atualiza_block_table_antes_do_replay() -> None:
    """Overlap Host-GPU em B=1 e Lote detecta página compartilhada na faixa de escrita, isola via CoW e sincroniza GPU."""
    # Verifica via `_precisa_isolar_cow_faixa` + `_isolar_paginas_escrita_cow` + `_sincronizar_buf_paginas_slot`
    # e `_sincronizar_paginas_lote_em_bloco` no mesmo fluxo chamado pelo launch-ahead de B=1 e Lote.
    m = _criar_motor_qwen4_cpu(vagas=2, total_paginas=32)
    st0, st1 = m._slots[0], m._slots[1]
    st0.ocupado = True
    st1.ocupado = True
    m._alocador_qsa.garantir_paginas(st0, 4 * PAGINA_QSA, m._slots, m._resetar_estado_slot)
    for idx_p, pf in enumerate(st0.paginas):
        for t_kv in m._mapa_kv_qsa().values():
            t_kv[pf].fill_(float(500 + idx_p))
    m._alocador_qsa.compartilhar_paginas_cow(st1, st0.paginas)

    # Setup buffers GPU de B=1 e Lote sincronizados antes da escrita.
    raw_b1 = torch.full((16,), 999, dtype=torch.int64)
    raw_lote = torch.full((2, 16), 999, dtype=torch.int64)
    m._buf_paginas_gpu = raw_b1
    m._pin_paginas_b1 = torch.full((4, 16), 999, dtype=torch.int64)
    m._pin_paginas_b1_np = m._pin_paginas_b1.numpy()
    m._buf_paginas_lote_gpu = raw_lote
    m._pin_paginas_lote = torch.full((2, 16), 999, dtype=torch.int64)
    m._pin_paginas_lote_np = m._pin_paginas_lote.numpy()
    m._buf_paginas_lote_chaves = [None, None]
    m._buf_paginas_lote_prefixo_versao_hg = [-1, -1]

    m._sincronizar_buf_paginas_slot(st1)
    m._sincronizar_paginas_lote_em_bloco([(0, st0), (1, st1)])
    assert m._pagina_b1_dessincronizada(st1) is False
    assert m._pagina_lote_dessincronizada(1, st1) is False

    # Escrita em `pos_next = 48` (página lógica 3 compartilhada com st0!):
    assert m._precisa_isolar_cow_faixa(st1, 48, 54) is True
    p3_ant = st1.paginas[3]
    assert m._isolar_paginas_escrita_cow(st1, 48, 54) is True
    assert st1.paginas[3] != p3_ant
    assert m._alocador_qsa.refcount_pagina(st1.paginas[3]) == 1
    assert m._alocador_qsa.refcount_pagina(p3_ant) == 1
    # Tanto B=1 quanto Lote detectam dessincronização por `bt_versao_prefixo` e reenviam a página isolada!
    assert m._pagina_b1_dessincronizada(st1) is True
    assert m._pagina_lote_dessincronizada(1, st1) is True
    m._sincronizar_buf_paginas_slot(st1)
    m._sincronizar_paginas_lote_em_bloco([(1, st1)])
    assert raw_b1[:4].tolist() == st1.paginas
    assert raw_lote[1, :4].tolist() == st1.paginas
    assert m._precisa_isolar_cow_faixa(st1, 48, 54) is False


# ---------------------------------------------------------------------------
# 4. Fork H2H no MotorQwen4MI300: CoW, proteção st_src, fallback runs, lookup
# ---------------------------------------------------------------------------


def test_qwen4_fork_h2h_cow_padrao_zero_copias_prefixo_e_isolamento_ultima_pagina(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Modo CoW (`QWEN4_FORK_H2H_COW=1`): 0 cópias em `[0, n-1)`, 1 página isolada em `n-1`, 0 `cuda.synchronize()`."""
    monkeypatch.setenv("QWEN4_FORK_H2H_COW", "1")
    m = _criar_motor_qwen4_cpu(vagas=4, total_paginas=96)
    st0, st1, st2, st3 = m._slots
    _, plano = _preparar_origem_fork_q4(m, st0, pos_tokens=64 * PAGINA_QSA, ocupado=True)
    # 64 páginas em st0 -> restam 32 livres (impossível copiar 3×64=192 sem CoW!).
    assert m._alocador_qsa.paginas_livres == 32

    if hasattr(torch, "cuda") and hasattr(torch.cuda, "synchronize"):
        monkeypatch.setattr(
            torch.cuda,
            "synchronize",
            lambda: (_ for _ in ()).throw(AssertionError("cuda.synchronize forbidden in the H2H CoW Fork!")),
        )

    chamadas_compartilhado: list[int] = []
    m._lookup_compartilhado = SimpleNamespace(
        registrar_assincrono=lambda toks, **_kw: chamadas_compartilhado.append(len(toks)),
        metricas=lambda: {"habilitado": True},
    )

    for st_dst in (st1, st2, st3):
        st_dst.ocupado = True
        st_dst.fork_h2h_pendente = plano
        plano.ckpt.em_uso_fork += 1
        ok = m._executar_fork_h2h(st_dst)
        assert ok is True
        assert len(st_dst.paginas) == 64
        # Primeiras 63 páginas compartilhadas (mesmos IDs físicos!).
        assert st_dst.paginas[:63] == st0.paginas[:63]
        # Última página (`63`) isolada exclusivamente para fronteira draft KV / cauda!
        assert st_dst.paginas[63] != st0.paginas[63]
        assert m._alocador_qsa.refcount_pagina(st_dst.paginas[63]) == 1
        assert m._alocador_qsa.refcount_pagina(st0.paginas[63]) == 1
        for t_kv in m._mapa_kv_qsa().values():
            assert torch.equal(t_kv[st_dst.paginas[63]], t_kv[st0.paginas[63]])

    assert chamadas_compartilhado == []
    # Total alocado para 4×64 páginas: apenas 64 + 3 = 67 páginas (29 livres)!
    assert m._alocador_qsa.paginas_usadas == 67
    assert m._alocador_qsa.paginas_livres == 29
    assert m._alocador_qsa.paginas_compartilhadas_total == 63
    assert m._metricas_cache_radix()["paginas_compartilhadas_total"] == 63
    assert all(m._alocador_qsa.refcount_pagina(p) == 4 for p in st0.paginas[:63])

    # Mutar a última página isolada de `st1` não corrompe `st0`, `st2` nem `st3`!
    chave_draft_k = "mtp.layers.0.self_attn.k_cache"
    val_orig = float(m.estados_gpu[chave_draft_k][st0.paginas[63]][0, 0].item())
    m.estados_gpu[chave_draft_k][st1.paginas[63]].fill_(-99.0)
    assert float(m.estados_gpu[chave_draft_k][st0.paginas[63]][0, 0].item()) == val_orig
    assert float(m.estados_gpu[chave_draft_k][st2.paginas[63]][0, 0].item()) == val_orig


def test_qwen4_fork_h2h_protege_slot_src_ocupado_e_restaura_em_finally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`slot_src.ocupado` é travado em `True` durante o fork (evita evicção da origem ociosa) e restaurado em `finally`."""
    monkeypatch.setenv("QWEN4_FORK_H2H_COW", "1")
    m = _criar_motor_qwen4_cpu(vagas=4, total_paginas=24)
    st_src, st_outro, st_dst, st_dst2 = m._slots
    _, plano = _preparar_origem_fork_q4(m, st_src, pos_tokens=16 * PAGINA_QSA, ocupado=False)
    st_src.ultimo_acesso = 0.1
    st_outro.ocupado = False
    st_outro.ultimo_acesso = 5.0
    m._alocador_qsa.garantir_paginas(st_outro, 8 * PAGINA_QSA, m._slots, m._resetar_estado_slot)
    assert m._alocador_qsa.paginas_livres == 0

    ocupado_visto_no_reset: list[tuple[int, bool]] = []
    reset_orig = m._resetar_estado_slot

    def _reset_espiao(st: EstadoSlotQwen4, *, salvar_em_ram: bool = True) -> None:
        if st is not st_dst and st is not st_dst2:
            ocupado_visto_no_reset.append((st.slot_id, bool(st_src.ocupado)))
        reset_orig(st, salvar_em_ram=salvar_em_ram)

    m._resetar_estado_slot = _reset_espiao  # type: ignore[method-assign]
    st_dst.ocupado = True
    m._copiar_fork_h2h_slot(st_dst, plano)
    assert ocupado_visto_no_reset == [(1, True)]
    assert st_src.ocupado is False
    assert len(st_src.paginas) == 16

    # Mesmo sob exceção (pool esgotado com todos os outros ocupados), restaura `st_src.ocupado` sem vazar refcount!
    st_outro.ocupado = True
    m._alocador_qsa.garantir_paginas(st_outro, 7 * PAGINA_QSA, m._slots, reset_orig)
    assert m._alocador_qsa.paginas_livres == 0
    st_src.ocupado = False
    st_dst2.ocupado = True
    with pytest.raises(RuntimeError, match="Qwen4 QSA paged pool exhausted"):
        m._copiar_fork_h2h_slot(st_dst2, plano)
    assert st_src.ocupado is False
    assert st_dst2.paginas == []




# ---------------------------------------------------------------------------
# 5. Integração com CachePrefixoTier2RAM + quarentena D2H sob CoW
# ---------------------------------------------------------------------------


def test_qwen4_integracao_tier2_ram_com_cow_e_quarentena_d2h() -> None:
    """Salvar slot CoW em `CachePrefixoTier2RAM`, proteger via quarentena D2H e restaurar em outro slot via runs contíguos."""
    m = _criar_motor_qwen4_cpu(vagas=3, total_paginas=64, kv_shape=(4, 2))
    m._cache_ram = CachePrefixoTier2RAM(
        orcamento_bytes=64 * 1024 * 1024,
        usar_pinned=False,
        tokens_por_pagina=PAGINA_QSA,
        torch_mod=torch,
    )
    m._min_tokens_tier2_salvar = lambda: 64  # type: ignore[method-assign]

    st0, st1, st2 = m._slots
    toks, _plano = _preparar_origem_fork_q4(m, st0, pos_tokens=8 * PAGINA_QSA, ocupado=False)
    m._alocador_qsa.compartilhar_paginas_cow(st1, st0.paginas)
    st1.ocupado = True
    st1.definir_tokens_em_cache(toks)
    st1.h_alvo_ultimo = st0.h_alvo_ultimo.clone()
    st1.draft_pos_sinc = len(toks)
    pags_orig = list(st0.paginas)

    # Salva `st0` no Tier-2 RAM (dedup + runs contíguos) e simula evento D2H pendente ao resetar `st0`.
    ev_salvo = _EventoFakeD2H(concluido=False)
    salvar_orig = m._cache_ram.salvar_slot_assincrono

    def _salvar_com_ev(**kw: Any) -> Any:
        ent = salvar_orig(**kw)
        if ent is not None:
            ent.evento_copia = ev_salvo
        return ent

    m._cache_ram.salvar_slot_assincrono = _salvar_com_ev  # type: ignore[method-assign]
    m._resetar_estado_slot(st0, salvar_em_ram=True)
    assert m._alocador_qsa.paginas_em_quarentena == 8
    # Enquanto DMA não conclui, `st1` ainda vê `refcount == 2` (quarentena + st1), obrigando CoW antes de escrever!
    assert all(m._alocador_qsa.refcount_pagina(p) == 2 for p in pags_orig)
    assert m._precisa_isolar_cow_faixa(st1, 0, PAGINA_QSA) is True

    # Conclui DMA e drena quarentena -> `st1` torna-se dono exclusivo (`refcount == 1`).
    ev_salvo.concluido = True
    m._alocador_qsa.drenar_quarentena(forcar_sync=False)
    assert m._alocador_qsa.paginas_em_quarentena == 0
    assert all(m._alocador_qsa.refcount_pagina(p) == 1 for p in pags_orig)

    # Busca no Tier-2 RAM e restaura em `st2` via `_restaurar_slot_de_ram`: incrementa `bt_versao_prefixo` e bate 100% KV!
    ent_ram = m._cache_ram.buscar_melhor_prefixo(toks + [9999])
    assert ent_ram is not None
    v_pref_antes = st2.bt_versao_prefixo
    ok = m._restaurar_slot_de_ram(st2, ent_ram)
    assert ok is True
    assert st2.bt_versao_prefixo > v_pref_antes
    assert st2.tokens_em_cache == toks
    assert len(st2.paginas) == 8
    for idx_p in range(8):
        for t_kv in m._mapa_kv_qsa().values():
            assert torch.equal(t_kv[st2.paginas[idx_p]], t_kv[pags_orig[idx_p]])


# ---------------------------------------------------------------------------
# 6. Coalescência por sufixo líquido (4×128k coalescido vs frio A6 bloqueado)
# ---------------------------------------------------------------------------


def test_qwen4_coalescencia_sufixo_liquido_4x128k_e_preservacao_a6(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Coalesce `4×128k` com sufixo curto antes do 1º decode e bloqueia prefill frio `> 2048` preservando A6."""
    if hasattr(torch, "cuda") and hasattr(torch.cuda, "synchronize"):
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    pos_128k = 131_072
    n_pags_128k = pos_128k // PAGINA_QSA
    prefixo_128k = [100 + (i % 251) for i in range(pos_128k)]

    # 1) Teste unitário direto de `_estimar_novos_tokens_coalescencia` (incl. `digest_midia` e `resetar_sempre`).
    m_est = _criar_motor_qwen4_cpu(vagas=4, total_paginas=n_pags_128k + 64, kv_shape=(1,))
    st0 = m_est._slots[0]
    m_est._alocador_qsa.garantir_paginas(st0, pos_128k, m_est._slots, m_est._resetar_estado_slot)
    st0.ocupado = True
    st0.draft_pos_sinc = pos_128k
    st0.definir_ckpt_prompt_tokens(prefixo_128k)
    st0.ckpt_prompt_estados = {"k": torch.zeros(1)}
    st0.ckpt_prompt_h_alvo = torch.zeros(1)

    trab_hit = _TrabalhoQwen4(
        id_req="hit_128k",
        prompt_ids=prefixo_128k + [5001] * 200,
        max_tokens=4,
        temperatura=0.0,
        top_p=1.0,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=False,
        mv_prompt=_criar_mv_tokens_u32(prefixo_128k + [5001] * 200),
    )
    trab_frio = _TrabalhoQwen4(
        id_req="frio_128k",
        prompt_ids=[999] + prefixo_128k[1:] + [5001] * 200,
        max_tokens=4,
        temperatura=0.0,
        top_p=1.0,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=False,
    )
    trab_reset = _TrabalhoQwen4(
        id_req="reset_128k",
        prompt_ids=prefixo_128k + [5001] * 200,
        max_tokens=4,
        temperatura=0.0,
        top_p=1.0,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=True,
    )
    trab_midia_diff = _TrabalhoQwen4(
        id_req="midia_128k",
        prompt_ids=prefixo_128k + [5001] * 200,
        max_tokens=4,
        temperatura=0.0,
        top_p=1.0,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=False,
        digest_midia=b"midia_diferente!",
    )
    assert m_est._estimar_novos_tokens_coalescencia(trab_hit) == 200
    assert m_est._estimar_novos_tokens_coalescencia(trab_frio) == pos_128k + 200
    assert m_est._estimar_novos_tokens_coalescencia(trab_reset) == pos_128k + 200
    assert m_est._estimar_novos_tokens_coalescencia(trab_midia_diff) == pos_128k + 200

    # 2) End-to-end em `_loop_escalonador`: 4×128k com sufixo 128 coalescem em B=4 ANTES do 1º passo de decode!
    m = _criar_motor_qwen4_cpu(vagas=4, total_paginas=n_pags_128k + 128, kv_shape=(1,))
    m._lib_dec = object()
    m._lib_hip = object()
    m._lookup_adicionar = lambda *_a, **_kw: None  # type: ignore[method-assign]
    m._acumular_lookup_compartilhado_req = lambda *_a, **_kw: None  # type: ignore[method-assign]
    m._consultar_lookup = lambda *_a, **_kw: None  # type: ignore[method-assign]

    s0 = m._slots[0]
    m._alocador_qsa.garantir_paginas(s0, pos_128k, m._slots, m._resetar_estado_slot)
    s0.ocupado = False
    s0.draft_pos_sinc = pos_128k
    s0.definir_ckpt_prompt_tokens(prefixo_128k)
    s0.ckpt_prompt_estados = {"k": torch.zeros(1)}
    s0.ckpt_prompt_h_alvo = torch.zeros(1)

    tamanhos_decode: list[int] = []
    prefills_admitidos: list[str] = []

    def _iniciar_128k(trab: _TrabalhoQwen4) -> tuple[_PrefillEmCursoQwen4 | None, bool]:
        st = next(s for s in m._slots if not s.ocupado)
        st.ocupado = True
        trab.estado = st
        trab.t_inicio = time.monotonic()
        reap = pos_128k if trab.prompt_ids[:pos_128k] == prefixo_128k else 0
        ctx = _PrefillEmCursoQwen4(
            estado=st,
            prompt_ids=trab.prompt_ids,
            inicio_pos=reap,
            limites_chunks=[(reap, len(trab.prompt_ids))],
            pos_ckpt_alvo=None,
            paginas_gpu=None,
            hist_ple_conv=None,
            estados_gdn_S={},
            hists_gdn_conv={},
            trab=trab,
        )
        return ctx, False

    def _chunk_128k(ctx: _PrefillEmCursoQwen4) -> bool:
        assert ctx.trab is not None
        prefills_admitidos.append(ctx.trab.id_req)
        return False

    def _fin_128k(_ctx: _PrefillEmCursoQwen4) -> dict[str, Any]:
        return {"greedy_token": 7, "draft_tokens": [1, 2, 3], "_sincronizado_gpu": True}

    def _decode_lote(ativos: list[_TrabalhoQwen4]) -> None:
        tamanhos_decode.append(len(ativos))
        for tr in ativos:
            tr.passos_mtp += 1
            tr.tokens_mtp += 1
            tr.gerados.append(7)
            if len(tr.gerados) >= tr.max_tokens:
                tr.concluido = True
                m._finalizar_trabalho(tr)

    def _decode_b1(tr: _TrabalhoQwen4) -> None:
        _decode_lote([tr])

    m._iniciar_prefill_trabalho = _iniciar_128k  # type: ignore[method-assign]
    m._executar_um_chunk_prefill_slot = _chunk_128k  # type: ignore[method-assign]
    m._finalizar_prefill_slot = _fin_128k  # type: ignore[method-assign]
    m._executar_passo_lote_batched = _decode_lote  # type: ignore[method-assign]
    m._executar_passo_b1_trabalho = _decode_b1  # type: ignore[method-assign]

    reqs_4x128k = [
        _TrabalhoQwen4(
            id_req=f"q4_h2h_128k_{i}",
            prompt_ids=prefixo_128k + [7000 + i] * 128,
            max_tokens=2,
            temperatura=0.0,
            top_p=1.0,
            parar=[],
            parar_em_eos=True,
            resetar_sempre=False,
        )
        for i in range(4)
    ]
    with m._cond_escalonador:
        for r in reqs_4x128k:
            m._fila_trabalhos.append(r)
        m._cond_escalonador.notify_all()

    th = threading.Thread(target=m._loop_escalonador, daemon=True)
    th.start()
    try:
        for r in reqs_4x128k:
            while True:
                ev = r.fila_saida.get(timeout=5.0)
                if ev is None:
                    break
    finally:
        m._fechado = True
        with m._cond_escalonador:
            m._cond_escalonador.notify_all()
        th.join(timeout=5.0)

    assert len(prefills_admitidos) == 4
    assert tamanhos_decode[0] == 4, f"Expected direct coalescing for B=4, got {tamanhos_decode}"

    # 3) Proteção A6: 1 curta + 1 longa fria (> 2048 novos) NÃO coalesce a longa antes do 1º decode da curta!
    m_a6 = _criar_motor_qwen4_cpu(vagas=2, total_paginas=64, kv_shape=(1,))
    m_a6._lib_dec = object()
    m_a6._lib_hip = object()
    m_a6._lookup_adicionar = lambda *_a, **_kw: None  # type: ignore[method-assign]
    m_a6._acumular_lookup_compartilhado_req = lambda *_a, **_kw: None  # type: ignore[method-assign]
    m_a6._consultar_lookup = lambda *_a, **_kw: None  # type: ignore[method-assign]

    ordem_eventos: list[str] = []

    def _iniciar_a6(trab: _TrabalhoQwen4) -> tuple[_PrefillEmCursoQwen4 | None, bool]:
        st = next(s for s in m_a6._slots if not s.ocupado)
        st.ocupado = True
        trab.estado = st
        trab.t_inicio = time.monotonic()
        n = len(trab.prompt_ids)
        limites = [(0, 1024), (1024, 2048), (2048, n)] if n > LIMIAR_PREFILL_CURTO_COALESCENCIA else [(0, n)]
        ctx = _PrefillEmCursoQwen4(
            estado=st,
            prompt_ids=trab.prompt_ids,
            inicio_pos=0,
            limites_chunks=limites,
            pos_ckpt_alvo=None,
            paginas_gpu=None,
            hist_ple_conv=None,
            estados_gdn_S={},
            hists_gdn_conv={},
            trab=trab,
        )
        return ctx, False

    def _chunk_a6(ctx: _PrefillEmCursoQwen4) -> bool:
        assert ctx.trab is not None
        ordem_eventos.append(f"chunk:{ctx.trab.id_req}")
        ctx.idx_chunk += 1
        return ctx.idx_chunk < len(ctx.limites_chunks)

    def _fin_a6(_ctx: _PrefillEmCursoQwen4) -> dict[str, Any]:
        return {"greedy_token": 7, "draft_tokens": [1, 2, 3], "_sincronizado_gpu": True}

    def _decode_a6_lote(ativos: list[_TrabalhoQwen4]) -> None:
        ordem_eventos.append(f"decode:{len(ativos)}")
        for tr in ativos:
            tr.passos_mtp += 1
            tr.tokens_mtp += 1
            tr.gerados.append(7)
            if len(tr.gerados) >= tr.max_tokens:
                tr.concluido = True
                m_a6._finalizar_trabalho(tr)

    def _decode_a6_b1(tr: _TrabalhoQwen4) -> None:
        _decode_a6_lote([tr])

    m_a6._iniciar_prefill_trabalho = _iniciar_a6  # type: ignore[method-assign]
    m_a6._executar_um_chunk_prefill_slot = _chunk_a6  # type: ignore[method-assign]
    m_a6._finalizar_prefill_slot = _fin_a6  # type: ignore[method-assign]
    m_a6._executar_passo_lote_batched = _decode_a6_lote  # type: ignore[method-assign]
    m_a6._executar_passo_b1_trabalho = _decode_a6_b1  # type: ignore[method-assign]

    req_curta = _TrabalhoQwen4(
        id_req="curta",
        prompt_ids=[1, 2, 3, 4] * 16,
        max_tokens=2,
        temperatura=0.0,
        top_p=1.0,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=False,
    )
    req_longa_fria = _TrabalhoQwen4(
        id_req="longa_fria",
        prompt_ids=[9] * (LIMIAR_PREFILL_CURTO_COALESCENCIA + 1024),
        max_tokens=1,
        temperatura=0.0,
        top_p=1.0,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=False,
    )
    with m_a6._cond_escalonador:
        m_a6._fila_trabalhos.append(req_curta)
        m_a6._fila_trabalhos.append(req_longa_fria)
        m_a6._cond_escalonador.notify_all()

    th_a6 = threading.Thread(target=m_a6._loop_escalonador, daemon=True)
    th_a6.start()
    try:
        for r in (req_curta, req_longa_fria):
            while True:
                ev = r.fila_saida.get(timeout=5.0)
                if ev is None:
                    break
    finally:
        m_a6._fechado = True
        with m_a6._cond_escalonador:
            m_a6._cond_escalonador.notify_all()
        th_a6.join(timeout=5.0)

    idx_dec1 = ordem_eventos.index("decode:1")
    idx_chunk_longa = ordem_eventos.index("chunk:longa_fria")
    assert idx_dec1 < idx_chunk_longa, f"A6 violated: {ordem_eventos}"


# ---------------------------------------------------------------------------
# 7. Regressões pós-review R1: folga sob pressão B=2, evento H2D pinned e draft pendente B=1
# ---------------------------------------------------------------------------


def test_qwen4_pool_pressao_lote_b2_nunca_corta_folga_ocupado_e_paginas_min_uso_retorno_antecipado() -> None:
    """Pool sob pressão em lote `B=2` jamais corta folga de slot `ocupado=True`, e `_garantir_paginas_decode` atualiza `paginas_min_uso` no retorno antecipado."""
    m = _criar_motor_qwen4_cpu(vagas=3, total_paginas=16)
    aloc = m._alocador_qsa
    st_a, st_b, st_ocioso = m._slots

    # 1) Retorno antecipado de `_garantir_paginas_decode`: atualiza `paginas_min_uso` mesmo sem crescer!
    st_a.ocupado = True
    aloc.garantir_paginas(st_a, 8 * PAGINA_QSA, m._slots, m._resetar_estado_slot)
    st_a.definir_tokens_em_cache([10] * (2 * PAGINA_QSA))
    st_a.paginas_min_uso = 2  # simula 6 páginas de folga
    assert len(st_a.paginas) == 8

    m._garantir_paginas_decode(st_a, 4 * PAGINA_QSA)
    assert len(st_a.paginas) == 8
    assert st_a.paginas_min_uso == 4

    # 2) Lote `B=2` sob pressão (pool esgotado, 0 livres): `st_b` pede mais 1 página ->
    #    `_preparar_paginas_livres` NÃO pode cortar as 4 páginas de folga de `st_a` (`ocupado=True`)!
    st_b.ocupado = True
    aloc.garantir_paginas(st_b, 8 * PAGINA_QSA, m._slots, m._resetar_estado_slot)
    assert aloc.paginas_livres == 0
    pags_a_antes = list(st_a.paginas)
    bt_v_a_antes = st_a.bt_versao
    bt_pref_a_antes = st_a.bt_versao_prefixo

    with pytest.raises(RuntimeError, match="Qwen4 QSA paged pool exhausted"):
        m._garantir_paginas_decode(st_b, 9 * PAGINA_QSA)

    assert st_a.paginas == pags_a_antes
    assert st_a.bt_versao == bt_v_a_antes
    assert st_a.bt_versao_prefixo == bt_pref_a_antes

    # 3) Com um 3º slot ocioso (`ocupado=False`) contendo folga, `_preparar_paginas_livres` corta APENAS o ocioso,
    #    preservando integralmente a folga de `st_a` (`ocupado=True`)!
    aloc.liberar_paginas_slot(st_b)
    st_b.ocupado = True
    aloc.garantir_paginas(st_b, 4 * PAGINA_QSA, m._slots, m._resetar_estado_slot)
    st_ocioso.ocupado = False
    aloc.garantir_paginas(st_ocioso, 4 * PAGINA_QSA, m._slots, m._resetar_estado_slot)
    st_ocioso.definir_tokens_em_cache([20] * (2 * PAGINA_QSA))
    st_ocioso.paginas_min_uso = 2  # 2 páginas de folga no slot ocioso
    assert aloc.paginas_livres == 0

    m._garantir_paginas_decode(st_b, 6 * PAGINA_QSA)
    assert len(st_b.paginas) == 6
    assert len(st_ocioso.paginas) == 2
    assert st_a.paginas == pags_a_antes
    assert st_a.bt_versao == bt_v_a_antes
    assert st_a.bt_versao_prefixo == bt_pref_a_antes


def test_qwen4_fork_cow_pinned_registra_evento_cuda_e_devolver_ou_ckpt_prompt_sincronizam(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fork CoW com tensores pinned registra `cuda.Event` de proteção em `ckpt_multi` e `ckpt_prompt`, e `devolver()`/`_sincronizar_evento_ckpt_prompt()` sincronizam antes de reusar."""
    monkeypatch.setenv("QWEN4_FORK_H2H_COW", "1")

    class _FakeCudaEvent:
        def __init__(self) -> None:
            self.gravado = 0
            self.syncs = 0

        def record(self) -> None:
            self.gravado += 1

        def synchronize(self) -> None:
            self.syncs += 1

    class _TensorPinnedFake:
        """Envolve um tensor CPU reportando `is_pinned() == True` sem exigir CUDA real."""

        def __init__(self, dados: torch.Tensor) -> None:
            self._dados = dados

        def is_pinned(self) -> bool:
            return True

        def __getattr__(self, nome: str) -> Any:
            return getattr(self._dados, nome)

    class _SlotTensorDstFake:
        """Aceita `.copy_(snap_cpu, non_blocking=...)` mesmo com `_TensorPinnedFake`."""

        def __init__(self, base: torch.Tensor) -> None:
            self._base = base

        def __getitem__(self, idx: Any) -> Any:
            fatia = self._base[idx]

            class _FatiaCopy:
                def copy_(self, src: Any, non_blocking: bool = False) -> Any:
                    src_real = src._dados if isinstance(src, _TensorPinnedFake) else src
                    return fatia.copy_(src_real, non_blocking=non_blocking)

                def __getattr__(self, nome: str) -> Any:
                    return getattr(fatia, nome)

            return _FatiaCopy()

    # --- Caso A: `ckpt_multi` (`do_pool=True`) ---
    eventos_criados: list[_FakeCudaEvent] = []
    syncs_globais: list[int] = []

    def _criar_evento() -> _FakeCudaEvent:
        ev = _FakeCudaEvent()
        eventos_criados.append(ev)
        return ev

    cuda_fake = SimpleNamespace(
        Event=_criar_evento,
        synchronize=lambda: syncs_globais.append(1),
    )
    torch_fake = SimpleNamespace(
        inference_mode=torch.inference_mode,
        as_tensor=torch.as_tensor,
        tensor=torch.tensor,
        long=torch.long,
        int64=torch.int64,
        cuda=cuda_fake,
    )

    m = _criar_motor_qwen4_cpu(vagas=4, total_paginas=64)
    m.torch = torch_fake
    # Restaura o método real `_sincronizar_evento_ckpt_prompt` (sem o stub no-op do helper).
    m._sincronizar_evento_ckpt_prompt = MotorQwen4MI300._sincronizar_evento_ckpt_prompt.__get__(m, MotorQwen4MI300)  # type: ignore[method-assign]
    for k_est in (
        "model.layers.0.linear_attn.estado_S",
        "model.layers.0.linear_attn.conv_state",
        "model.layers.1.ple.ple_ngram_state",
        "model.layers.1.ple.ple_conv_state",
    ):
        m.estados_gpu[k_est] = _SlotTensorDstFake(m.estados_gpu[k_est])  # type: ignore[assignment]

    st0, st1, st2, st3 = m._slots
    _, plano_multi = _preparar_origem_fork_q4(m, st0, pos_tokens=4 * PAGINA_QSA, ocupado=True)
    ckpt_multi = plano_multi.ckpt
    ckpt_multi.estados_cpu = {k: _TensorPinnedFake(v) for k, v in ckpt_multi.estados_cpu.items()}
    pool = PoolCheckpointsGDNPLE(max_entradas=4, max_bytes=1024 * 1024)
    m._pool_ckpts_gdn = pool

    # 2 forks consecutivos a partir do mesmo `ckpt_multi`: nenhum bloqueia em `cuda.synchronize()` nem no evento do 1º fork!
    for st_dst in (st1, st2):
        st_dst.ocupado = True
        st_dst.fork_h2h_pendente = plano_multi
        ckpt_multi.em_uso_fork += 1
        assert m._executar_fork_h2h(st_dst) is True

    assert syncs_globais == []
    assert len(eventos_criados) == 2
    ev1, ev2 = eventos_criados
    assert ev1.gravado == 1 and ev1.syncs == 0
    assert ev2.gravado == 1 and ev2.syncs == 0
    assert ckpt_multi.evento_leitura_fork is ev2

    # Invalida e devolve ao pool -> `pool.devolver()` sincroniza `ev2` antes de devolver os buffers a `_livres`!
    ckpt_multi.invalidado = True
    pool.devolver(ckpt_multi)
    assert ev2.syncs == 1
    assert ckpt_multi.evento_leitura_fork is None
    assert len(pool._livres) == 1

    # --- Caso B: `ckpt_prompt` (`do_pool=False`) ---
    eventos_criados.clear()
    st0.ckpt_prompt_estados = {
        "model.layers.0.linear_attn.estado_S": _TensorPinnedFake(torch.ones((2, 2), dtype=torch.float32) * 9.0),
        "model.layers.1.ple.ple_ngram_state": _TensorPinnedFake(torch.tensor([31, 32], dtype=torch.int64)),
    }
    st0.definir_ckpt_prompt_tokens(st0.tokens_em_cache)
    ckpt_prompt_wrap = CheckpointGDNPLEQwen4(
        pos_tokens=4 * PAGINA_QSA,
        tokens=tuple(st0.tokens_em_cache),
        estados_cpu=dict(st0.ckpt_prompt_estados),
        h_alvo=st0.h_alvo_ultimo,
        do_pool=False,
    )
    plano_prompt = _PlanoForkH2HQwen4(
        slot_origem=st0,
        geracao_origem=st0.geracao,
        pos_tokens=4 * PAGINA_QSA,
        num_paginas=4,
        paginas_origem_snapshot=tuple(st0.paginas[:4]),
        ckpt=ckpt_prompt_wrap,
        digest_midia=b"",
        mrope_delta=0,
    )
    st3.ocupado = True
    st3.fork_h2h_pendente = plano_prompt
    ckpt_prompt_wrap.em_uso_fork += 1
    st0.ckpt_prompt_em_uso_fork += 1
    assert m._executar_fork_h2h(st3) is True

    assert syncs_globais == []
    assert len(eventos_criados) == 1
    ev_prompt = eventos_criados[0]
    assert ev_prompt.gravado == 1 and ev_prompt.syncs == 0
    assert st0.ckpt_prompt_evento_fork is ev_prompt

    # `_sincronizar_evento_ckpt_prompt(st0)` aguarda `ev_prompt` antes de sobrescrever/limpar `ckpt_prompt_estados`!
    m._sincronizar_evento_ckpt_prompt(st0)
    assert ev_prompt.syncs == 1
    assert st0.ckpt_prompt_evento_fork is None

    # --- Caso C: fallback seguro para `cuda.synchronize()` quando `cuda.Event` não existe em mock ---
    syncs_fallback: list[int] = []
    m.torch = torch_parcial(
        inference_mode=torch.inference_mode,
        as_tensor=torch.as_tensor,
        tensor=torch.tensor,
        long=torch.long,
        int64=torch.int64,
        cuda=SimpleNamespace(synchronize=lambda: syncs_fallback.append(1)),
    )
    st2.ocupado = True
    st2.fork_h2h_pendente = plano_prompt
    ckpt_prompt_wrap.em_uso_fork += 1
    st0.ckpt_prompt_em_uso_fork += 1
    assert m._executar_fork_h2h(st2) is True
    assert len(syncs_fallback) == 1


