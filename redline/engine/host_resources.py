"""Motor dinâmico de aproveitamento de CPU e RAM do host para inferência MI300X (`gfx942`).

Responsabilidades:
- Detectar dinamicamente recursos reais do host (`PerfilRecursosHost`) respeitando cota de cgroup v2
  (`/sys/fs/cgroup/cpu.max`) e memória livre real (`/proc/meminfo`, com fallback fora de Linux), dimensionando
  threads de carga de pesos, tokenização, lookup CPU e orçamento de RAM para cache Tier 2 sem valores fixos de máquina.
- Gerenciar cache LRU multi-prefixo em RAM do host (`CachePrefixoTier2RAM`) com verificação exata de tokens
  (`(blake2b(tokens), len(tokens))` + comparação exata de tupla), busca pelo maior prefixo comum exato,
  compactação de páginas KV usadas (`0..n_pags-1`) e cópia DMA assíncrona em stream dedicada (`torch.cuda.Stream`)
  com `pin_memory=True` em GPU e fallback transparente para CPU pura em testes unitários.
- Paralelizar a leitura de shards `.safetensors` (`CarregadorShardsParalelo`) em `ThreadPoolExecutor` com trava
  fina de alocação/H2D na GPU, suporte a buffer pinned reutilizável (`non_blocking=True`) e propagação fail-loud
  de exceções com cancelamento imediato de pendentes.
- Isolar tokenização e aplicação de `chat_template` fora da thread do escalonador GPU (`PoolPreprocessamentoCPU`),
  incluindo divisão segura em blocos alinhados para textos longos (`> 64 KiB`).
- Compartilhar um índice O(1) de Prompt/Suffix Lookup entre múltiplas conversas/subagentes
  (`IndiceLookupCompartilhadoCPU`), envolvendo `spec_arvore_mi300.so` (`mk_lookup_compartilhado_*`) quando
  disponível e fornecendo fallback puro Python O(1) thread-safe com anel limitado e ingestão assíncrona em
  segundo plano.

@package megakernel.runtime
@llmdoc Módulo 100% autocontido e dinâmico para aproveitamento de CPU e RAM do host no servidor MI300X (`gfx942`),
        sem constantes fixas de máquina, sem macros experimentais e sem SHA gate. Toda a telemetria é exportada em
        dicionários JSON-compatíveis para `/api/estado`.
"""

from __future__ import annotations

import array
import concurrent.futures
import contextlib
import ctypes
import hashlib
import itertools
import os
import struct
import sys
import threading
import time
from collections import OrderedDict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

try:
    import numpy as _np
except Exception:
    _np = None  # type: ignore[assignment]


GIB = 1024 ** 3
MIB = 1024 ** 2
LIMIAR_TEXTO_LONGO_PADRAO_BYTES = 64 * 1024
TAMANHO_BLOCO_TEXTO_PADRAO_BYTES = 32 * 1024
LOOKUP_MAX_CADEIA = 32
LOOKUP_SENTINELA = -1
CAMINHO_SPEC_ARVORE_SO_PADRAO = Path(
    os.environ.get("REDLINE_BUILD_DIR", "./build/gfx942")
) / "speculative_tree.so"


def _ler_cota_cpus_cgroup_v2(caminho_cpu_max: str | Path = "/sys/fs/cgroup/cpu.max") -> int | None:
    """Lê o limite de CPUs imposto pelo cgroup v2 (`cpu.max`), quando presente e finito.

    @param caminho_cpu_max Caminho do arquivo `cpu.max` do cgroup v2.
    @return Inteiro `>= 1` com a cota inteira de CPUs ou `None` quando ilimitado (`max`) ou ausente.
    @llmdoc Usa divisão inteira (`quota // periodo`, mínimo 1) para nunca exceder a cota do container/cgroup.
    """
    try:
        conteudo = Path(caminho_cpu_max).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    partes = conteudo.split()
    if len(partes) < 2 or partes[0] == "max":
        return None
    try:
        cota = int(partes[0])
        periodo = int(partes[1])
    except ValueError:
        return None
    if cota <= 0 or periodo <= 0:
        return None
    return max(1, cota // periodo)


def _dir_cgroup_v2_processo(caminho_proc_cgroup: str | Path = "/proc/self/cgroup") -> Path | None:
    """Resolve o diretório cgroup v2 real do processo atual a partir de `/proc/self/cgroup`.

    @param caminho_proc_cgroup Caminho para `/proc/self/cgroup`.
    @return `Path` do diretório sob `/sys/fs/cgroup` ou `None` se indisponível.
    @llmdoc Cobre containers com cgroups aninhados (A12), evitando ler apenas a raiz `/sys/fs/cgroup`.
    """
    try:
        linhas = Path(caminho_proc_cgroup).read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for linha in linhas:
        partes = linha.split(":", 2)
        if len(partes) == 3 and partes[0] == "0" and partes[1] == "":
            rel = partes[2].strip().lstrip("/")
            cand = Path("/sys/fs/cgroup") / rel if rel else Path("/sys/fs/cgroup")
            if cand.is_dir():
                return cand
    return None


def _ler_ram_livre_cgroup_v2(dir_cgroup: Path | None = None) -> tuple[int | None, int | None]:
    """Lê `(memory.max, memory.max - memory.current)` do cgroup v2 quando há teto explícito.

    @param dir_cgroup Diretório do cgroup v2 (detectado automaticamente se `None`).
    @return Tupla `(limite_bytes, disponivel_cgroup_bytes)` ou `(None, None)` quando sem limite (`max`).
    @llmdoc Evita OOM-kill de container ao limitar o orçamento Tier 2 pelo teto real do cgroup (A12).
    """
    alvo = dir_cgroup if dir_cgroup is not None else _dir_cgroup_v2_processo()
    if alvo is None:
        return None, None
    try:
        txt_max = (alvo / "memory.max").read_text(encoding="utf-8").strip()
    except OSError:
        return None, None
    if not txt_max or txt_max == "max":
        return None, None
    try:
        lim = int(txt_max)
    except ValueError:
        return None, None
    if lim <= 0:
        return None, None
    atual = 0
    try:
        txt_cur = (alvo / "memory.current").read_text(encoding="utf-8").strip()
        atual = max(0, int(txt_cur))
    except (OSError, ValueError):
        atual = 0
    return lim, max(0, lim - atual)


def _bytes_alocados_pinned(nbytes: int) -> int:
    """Estima o consumo real em RAM pinada considerando arredondamento potência-de-2 do CachingHostAllocator (A7).

    @param nbytes Tamanho exato do tensor em bytes (`>= 0`).
    @return Bytes contabilizados no orçamento do cache Tier 2 (próxima potência de 2 para blocos `>= 512` B).
    @llmdoc Impede subestimação de até 2x na RAM travada do host pelo alocador cacheado do PyTorch.
    """
    nb = max(0, int(nbytes))
    if nb < 512:
        return nb
    return 1 << (nb - 1).bit_length()


def _ler_meminfo_bytes(caminho_meminfo: str | Path = "/proc/meminfo") -> tuple[int, int]:
    """Lê `MemTotal` e `MemAvailable` em bytes de `/proc/meminfo`, com fallback seguro fora de Linux.

    @param caminho_meminfo Caminho do arquivo `/proc/meminfo`.
    @return Tupla `(ram_total_bytes, ram_disponivel_bytes)` com inteiros não negativos.
    @llmdoc Quando `MemAvailable` não existir no arquivo, estima por `MemFree + Buffers + Cached`. Fora de Linux,
            tenta `os.sysconf` (`SC_PHYS_PAGES * SC_PAGE_SIZE`) e, em último caso, retorna `(0, 0)` sem falhar.
    """
    valores_kb: dict[str, int] = {}
    try:
        with Path(caminho_meminfo).open("r", encoding="utf-8") as arq:
            for linha in arq:
                if ":" not in linha:
                    continue
                chave, resto = linha.split(":", 1)
                pedacos = resto.strip().split()
                if not pedacos:
                    continue
                try:
                    valores_kb[chave.strip()] = int(pedacos[0])
                except ValueError:
                    continue
    except OSError:
        # Fallback seguro fora de Linux ou em ambientes sem procfs montado.
        try:
            paginas = int(os.sysconf("SC_PHYS_PAGES"))
            tam_pag = int(os.sysconf("SC_PAGE_SIZE"))
            if paginas > 0 and tam_pag > 0:
                total = paginas * tam_pag
                try:
                    pags_disp = int(os.sysconf("SC_AVPHYS_PAGES"))
                    disp = max(0, pags_disp * tam_pag) if pags_disp > 0 else 0
                except (ValueError, OSError, AttributeError):
                    disp = 0
                return total, disp
        except (ValueError, OSError, AttributeError):
            pass
        return 0, 0

    total_kb = max(0, valores_kb.get("MemTotal", 0))
    if "MemAvailable" in valores_kb:
        disp_kb = max(0, valores_kb["MemAvailable"])
    else:
        disp_kb = max(
            0,
            valores_kb.get("MemFree", 0)
            + valores_kb.get("Buffers", 0)
            + valores_kb.get("Cached", 0),
        )
    return total_kb * 1024, disp_kb * 1024


@dataclass(frozen=True)
class PerfilRecursosHost:
    """Perfil dinâmico de CPU e RAM do host para dimensionamento de pools e cache Tier 2.

    @llmdoc Todos os limites (`threads_carga_pesos`, `threads_tokenizacao`, `threads_lookup_cpu` e
            `orcamento_cache_ram_bytes`) derivam diretamente do hardware/cgroup detectado em tempo de subida,
            sem números fixos de máquina.
    """

    cpus: int
    cpus_host: int
    cgroup_limitado: bool
    ram_total_bytes: int
    ram_disponivel_bytes: int
    reserva_ram_bytes: int
    fracao_ram_cache: float
    threads_carga_pesos: int
    threads_tokenizacao: int
    threads_lookup_cpu: int
    orcamento_cache_ram_bytes: int

    @classmethod
    def detectar(
        cls,
        reserva_ram_gb: float = 24.0,
        fracao_ram_cache: float = 0.65,
        override_cpus: int | None = None,
        override_ram_disp_bytes: int | None = None,
        *,
        override_ram_total_bytes: int | None = None,
        caminho_cgroup_cpu_max: str | Path = "/sys/fs/cgroup/cpu.max",
        caminho_meminfo: str | Path = "/proc/meminfo",
    ) -> PerfilRecursosHost:
        """Detecta CPUs e RAM disponíveis do host e calcula o perfil dinâmico de execução.

        @param reserva_ram_gb Quantidade de RAM (em GiB) preservada para SO, driver e buffers gerais.
        @param fracao_ram_cache Fração (`0.0..1.0`) da RAM livre excedente destinada ao cache Tier 2.
        @param override_cpus Sobrescrita explícita do total de CPUs efetivos (útil para testes/configuração).
        @param override_ram_disp_bytes Sobrescrita explícita de `MemAvailable` em bytes.
        @param override_ram_total_bytes Sobrescrita opcional de `MemTotal` em bytes.
        @param caminho_cgroup_cpu_max Caminho de `cpu.max` do cgroup v2.
        @param caminho_meminfo Caminho de `/proc/meminfo`.
        @return Instância imutável de `PerfilRecursosHost`.
        @throws ValueError Se `reserva_ram_gb < 0`, `fracao_ram_cache` fora de `[0, 1]` ou overrides negativos.
        @llmdoc Fórmulas determinísticas:
                - `threads_carga_pesos = 1` se `cpus <= 2`, senão `min(16, max(2, cpus - 4))`;
                - `threads_tokenizacao = 1` se `cpus <= 2`, senão `min(8, max(2, cpus // 3))`;
                - `threads_lookup_cpu = min(4, max(1, cpus // 5))`;
                - `orcamento_cache_ram_bytes = int(max(0, ram_disponivel_bytes - reserva_ram_bytes) * fracao_ram_cache)`.
        """
        if reserva_ram_gb < 0.0:
            raise ValueError(f"reserva_ram_gb não pode ser negativa: {reserva_ram_gb!r}")
        if not (0.0 <= fracao_ram_cache <= 1.0):
            raise ValueError(f"fracao_ram_cache deve estar em [0.0, 1.0]: {fracao_ram_cache!r}")

        cpus_host = max(1, int(os.cpu_count() or 1))
        cgroup_limitado = False
        if override_cpus is not None:
            if int(override_cpus) < 1:
                raise ValueError(f"override_cpus deve ser >= 1: {override_cpus!r}")
            cpus = int(override_cpus)
            cpus_host = max(cpus_host, cpus)
        else:
            cpus = cpus_host
            # Respeita afinidade de processo (`taskset` / cpuset) quando menor que `os.cpu_count()` (A12).
            if hasattr(os, "sched_getaffinity"):
                try:
                    afin = len(os.sched_getaffinity(0))
                    if 0 < afin < cpus:
                        cpus = afin
                        cgroup_limitado = True
                except OSError:
                    pass
            # Consulta `cpu.max` do caminho explícito e do cgroup v2 aninhado do processo (A12).
            caminhos_cpu: list[str | Path] = [caminho_cgroup_cpu_max]
            if str(caminho_cgroup_cpu_max) == "/sys/fs/cgroup/cpu.max":
                dir_cg = _dir_cgroup_v2_processo()
                if dir_cg is not None:
                    cand_cpu = dir_cg / "cpu.max"
                    if cand_cpu != Path(caminho_cgroup_cpu_max):
                        caminhos_cpu.append(cand_cpu)
            for cam_cpu in caminhos_cpu:
                cota_cg = _ler_cota_cpus_cgroup_v2(cam_cpu)
                if cota_cg is not None and cota_cg < cpus:
                    cpus = cota_cg
                    cgroup_limitado = True

        ram_total_lida, ram_disp_lida = _ler_meminfo_bytes(caminho_meminfo)
        if override_ram_disp_bytes is not None:
            if int(override_ram_disp_bytes) < 0:
                raise ValueError(
                    f"override_ram_disp_bytes não pode ser negativo: {override_ram_disp_bytes!r}"
                )
            ram_disp = int(override_ram_disp_bytes)
        else:
            ram_disp = ram_disp_lida
            if str(caminho_meminfo) == "/proc/meminfo":
                lim_cg, disp_cg = _ler_ram_livre_cgroup_v2()
                if disp_cg is not None and disp_cg < ram_disp:
                    ram_disp = disp_cg
                if lim_cg is not None and (ram_total_lida == 0 or lim_cg < ram_total_lida):
                    ram_total_lida = lim_cg

        if override_ram_total_bytes is not None:
            if int(override_ram_total_bytes) < 0:
                raise ValueError(
                    f"override_ram_total_bytes não pode ser negativo: {override_ram_total_bytes!r}"
                )
            ram_total = int(override_ram_total_bytes)
        else:
            ram_total = max(ram_total_lida, ram_disp)

        if cpus <= 2:
            threads_carga = 1
            threads_tok = 1
        else:
            threads_carga = min(16, max(2, cpus - 4))
            threads_tok = min(8, max(2, cpus // 3))
        threads_lookup = min(4, max(1, cpus // 5))

        reserva_bytes = int(float(reserva_ram_gb) * GIB)
        orcamento_cache = int(max(0, ram_disp - reserva_bytes) * float(fracao_ram_cache))

        return cls(
            cpus=cpus,
            cpus_host=cpus_host,
            cgroup_limitado=cgroup_limitado,
            ram_total_bytes=ram_total,
            ram_disponivel_bytes=ram_disp,
            reserva_ram_bytes=reserva_bytes,
            fracao_ram_cache=float(fracao_ram_cache),
            threads_carga_pesos=threads_carga,
            threads_tokenizacao=threads_tok,
            threads_lookup_cpu=threads_lookup,
            orcamento_cache_ram_bytes=orcamento_cache,
        )

    def resumo_log(self) -> str:
        """Formata uma linha legível de log descrevendo o dimensionamento detectado do host.

        @return String de resumo em pt-BR pronta para log de inicialização do motor.
        @llmdoc Exibe CPUs efetivos (sinalizando cgroup se houver), RAM disponível/total em GiB, orçamento Tier 2
                e paralelismo calculado para carga, tokenização e lookup.
        """
        suf_cg = f" (cgroup de {self.cpus_host})" if self.cgroup_limitado else ""
        return (
            f"[recursos-host] CPUs={self.cpus}{suf_cg} | "
            f"RAM livre={self.ram_disponivel_bytes / GIB:.2f}/{self.ram_total_bytes / GIB:.2f} GiB | "
            f"Cache Tier2={self.orcamento_cache_ram_bytes / GIB:.2f} GiB "
            f"(reserva={self.reserva_ram_bytes / GIB:.1f} GiB, fracao={self.fracao_ram_cache:.2f}) | "
            f"threads: carga={self.threads_carga_pesos}, tok={self.threads_tokenizacao}, "
            f"lookup={self.threads_lookup_cpu}"
        )

    def para_dict(self) -> dict[str, Any]:
        """Serializa o perfil de recursos em dicionário JSON-compatível para `/api/estado`.

        @return Dicionário com métricas brutas (bytes) e derivadas (GiB) para telemetria.
        @llmdoc Contrato estável consumido pelos endpoints de observabilidade do servidor MI300X.
        """
        return {
            "cpus": self.cpus,
            "cpus_host": self.cpus_host,
            "cgroup_limitado": self.cgroup_limitado,
            "ram_total_bytes": self.ram_total_bytes,
            "ram_total_gib": round(self.ram_total_bytes / GIB, 3),
            "ram_disponivel_bytes": self.ram_disponivel_bytes,
            "ram_disponivel_gib": round(self.ram_disponivel_bytes / GIB, 3),
            "reserva_ram_bytes": self.reserva_ram_bytes,
            "reserva_ram_gib": round(self.reserva_ram_bytes / GIB, 3),
            "fracao_ram_cache": self.fracao_ram_cache,
            "threads_carga_pesos": self.threads_carga_pesos,
            "threads_tokenizacao": self.threads_tokenizacao,
            "threads_lookup_cpu": self.threads_lookup_cpu,
            "orcamento_cache_ram_bytes": self.orcamento_cache_ram_bytes,
            "orcamento_cache_ram_gib": round(self.orcamento_cache_ram_bytes / GIB, 3),
        }


def _chave_prefixo_tokens(tokens: Sequence[int]) -> tuple[bytes, int]:
    """Calcula a chave `(blake2b(tokens), len(tokens))` para indexação rápida de prefixos.

    @param tokens Sequência de IDs inteiros de tokens.
    @return Tupla `(digest_16_bytes, quantidade_tokens)`.
    @llmdoc Usa `array('q')` (int64 nativo) em little-endian com `blake2b(digest_size=16)`. A chave é sempre
            combinada com comparação exata `entrada.tokens == tuple(prompt_ids[:n])` para risco zero de colisão.
    """
    buf = array.array("q", (int(x) for x in tokens))
    if buf.itemsize != 8:
        # Garantia de portabilidade caso 'q' não tenha 8 bytes em alguma plataforma incomum.
        dados = b"".join(int(x).to_bytes(8, byteorder="little", signed=True) for x in tokens)
    else:
        if sys.byteorder != "little":
            buf.byteswap()
        dados = buf.tobytes()
    return hashlib.blake2b(dados, digest_size=16).digest(), len(buf)


_CHAVE_PREFIXO_PADRAO = _chave_prefixo_tokens


def _nbytes_tensor(tensor: Any) -> int:
    """Retorna o tamanho exato em bytes de um tensor PyTorch ou array compatível.

    @param tensor Tensor PyTorch (`element_size() * nelement()`) ou objeto com `nbytes`.
    @return Quantidade inteira de bytes (`>= 0`).
    @llmdoc Compatível com tensores reais do PyTorch e tensores simulados em testes unitários.
    """
    if hasattr(tensor, "element_size") and hasattr(tensor, "nelement"):
        return int(tensor.element_size()) * int(tensor.nelement())
    if hasattr(tensor, "nbytes"):
        return int(tensor.nbytes)
    raise TypeError(f"Objeto não possui tamanho em bytes compatível com tensor: {type(tensor)!r}")


def _eh_tensor_cuda(tensor: Any) -> bool:
    """Indica com segurança se um tensor reside em dispositivo CUDA/ROCm.

    @param tensor Tensor PyTorch ou simulado.
    @return `True` se `tensor.is_cuda` for verdadeiro, `False` caso contrário.
    @llmdoc Evita inicializar runtime CUDA/ROCm ao inspecionar tensores puramente de CPU.
    """
    return bool(getattr(tensor, "is_cuda", False))


@dataclass(eq=False)
class _BlocoKVCompartilhado:
    """Bloco KV imutável compartilhado entre entradas Tier 2 via contagem de referência (`refcount`).

    @llmdoc Cada bloco representa exatamente `bloco_paginas_kv` páginas cheias identificadas por chave
            determinística de prefixo (`blake2b` 256 bits encadeado + comparação exata dos tokens do bloco e
            do hash anterior para risco zero de colisão). Mantém `leitores_ativos` e eventos DMA próprios
            para impedir reciclagem no pool pinned enquanto qualquer restauração concorrente estiver em voo.
    """

    chave_conteudo: tuple[Any, ...]
    chave_pool: tuple[tuple[int, ...], Any]
    hash_prev: bytes
    tokens_bloco: tuple[int, ...]
    tensor: Any
    custo_bytes: int
    pinned: bool
    refcount: int = 1
    leitores_ativos: int = 0
    evento_copia: Any | None = None
    evento_estados_copia: Any | None = None
    evento_leitura: Any | None = None
    pendente_liberar: bool = False
    tokens_bloco_raw: bytes = b""


def _tokens_bloco_iguais(
    bloco: _BlocoKVCompartilhado,
    toks_loc: tuple[int, ...],
    toks_raw: bytes,
) -> bool:
    """Compara exatamente os tokens de um bloco compartilhado usando `bytes` (`memcmp` C) com fallback para tupla.

    @param bloco Bloco compartilhado já indexado no cache Tier 2.
    @param toks_loc Tupla de tokens do bloco candidato (vazia no caminho rápido em bytes).
    @param toks_raw Representação `int64` little-endian contígua em `bytes` do bloco candidato (`b""` no legado).
    @return `True` se os tokens do bloco coincidirem integralmente.
    @llmdoc Mantém garantia de risco zero de colisão trocando `2,8M` comparações Python de `tuple` por `memcmp` C.
    """
    if bloco.tokens_bloco_raw and toks_raw:
        return bloco.tokens_bloco_raw is toks_raw or bloco.tokens_bloco_raw == toks_raw
    if bloco.tokens_bloco and toks_loc:
        return bloco.tokens_bloco == toks_loc
    if bloco.tokens_bloco and toks_raw:
        buf = array.array("q", bloco.tokens_bloco)
        if sys.byteorder != "little":
            buf.byteswap()
        return buf.tobytes() == toks_raw
    if bloco.tokens_bloco_raw and toks_loc:
        buf = array.array("q", toks_loc)
        if sys.byteorder != "little":
            buf.byteswap()
        return bloco.tokens_bloco_raw == buf.tobytes()
    return bloco.tokens_bloco == toks_loc


@dataclass
class EntradaPrefixoRAM:
    """Snapshot completo de um slot armazenado em RAM do host (Tier 2).

    @llmdoc Mantém páginas KV compactadas (`0..num_paginas-1`), estados GDN/PLE do slot, último estado oculto
            `h_alvo_ultimo`, tokens exatos do prefixo e metadados de continuidade (`gdn_write_pos`,
            `num_accepted_prev`). Blocos KV cheios idênticos são compartilhados por `refcount` em
            `blocos_kv_compartilhados`, evitando duplicação em RAM e cópias D2H redundantes entre subagentes.
    """

    chave: tuple[bytes, int]
    tokens: tuple[int, ...]
    kv_paginas: dict[str, Any]
    estados_gdn_ple: dict[str, Any]
    h_alvo_ultimo: Any | None
    gdn_write_pos: int
    num_accepted_prev: int
    num_paginas: int
    nbytes: int
    criado_em: float = field(default_factory=time.monotonic)
    evento_copia: Any | None = None
    evento_estados_copia: Any | None = None
    evento_leitura: Any | None = None
    kv_blocos_pool: dict[str, list[Any]] = field(default_factory=dict)
    kv_num_paginas_por_tensor: dict[str, int] = field(default_factory=dict)
    blocos_fixos_pool: list[tuple[tuple[tuple[int, ...], Any], Any]] = field(default_factory=list)
    blocos_kv_compartilhados: list[_BlocoKVCompartilhado] = field(default_factory=list)
    nbytes_privados: int | None = None
    pinned: bool = False
    pos_prefill_puro: int = 0
    tag_caminho_dedup: str = ""
    leitores_ativos: int = 0
    expulsa: bool = False
    mv_u32: memoryview | None = field(default=None, repr=False)


BLOCO_PAGINAS_KV_TIER2_PADRAO = 64
TOKENS_POR_PAGINA_TIER2_PADRAO = 16
TAMANHO_SLAB_U8_TIER2_PADRAO = 32 * MIB
RESERVA_SLABS_U8_MAX_BYTES_PADRAO = 6 * GIB
PREAQUECER_SLABS_U8_STARTUP_BYTES_PADRAO = 4096 * MIB
ALINHAMENTO_FATIA_SLAB_U8 = 256


def _registrar_stream_seguro(tensor: Any, stream: Any) -> None:
    """Registra `stream` no alocador de `tensor` quando suportado, tolerando streams simuladas em testes CPU.

    @param tensor Tensor GPU (ou simulado) que será lido assincronamente em `stream`.
    @param stream Stream CUDA/ROCm (ou simulada) que consome `tensor`.
    @return None
    @llmdoc Impede reciclagem precoce de temporários GPU (ex.: `index_select`) no `CachingAllocator` quando o
            chamador não sincroniza imediatamente a stream principal com a stream de cópia D2H.
    """
    rec = getattr(tensor, "record_stream", None)
    if callable(rec):
        try:
            rec(stream)
        except (RuntimeError, TypeError):
            pass


def _criar_mv_u32_entrada(tokens: Sequence[int], raw_bytes_i64: memoryview | None = None) -> memoryview | None:
    """Constrói visão `memoryview` 1D `uint32` contígua de `tokens` para `memcmp` O(N) em C no `tocar_se_existe`.

    @param tokens Sequência de IDs inteiros de tokens.
    @param raw_bytes_i64 Visão `memoryview` opcional em bytes `int64` little-endian já materializada.
    @return `memoryview` 1D `format == 'I'` quando todos os IDs cabem em `uint32`, ou `None` fora da faixa.
    @llmdoc Evita reconstrução de `tuple(tokens)` e comparação elemento a elemento em Python durante verificações
            repetidas de existência em Tier 2 RAM (ex.: despejo de 8 slots `64k/128k` CoW).
    """
    n_tok = len(tokens)
    if n_tok == 0:
        return memoryview(array.array("I"))
    if _np is not None:
        try:
            if raw_bytes_i64 is not None and len(raw_bytes_i64) >= n_tok * 8:
                arr64 = _np.frombuffer(raw_bytes_i64, dtype="<i8", count=n_tok)
            else:
                arr64 = _np.asarray(tokens, dtype="<i8")
            if int(arr64.min()) >= 0 and int(arr64.max()) <= 0xFFFFFFFF:
                arr32 = _np.ascontiguousarray(arr64, dtype=_np.uint32)
                mv32 = memoryview(arr32)
                return mv32 if mv32.format == "I" else mv32.cast("B").cast("I")
            return None
        except Exception:
            pass
    try:
        arr_py = array.array("I", tokens)
        if arr_py.itemsize == 4:
            return memoryview(arr_py)
    except (OverflowError, TypeError, ValueError):
        pass
    return None


def _hash_mv_u32_para_chave(mv_tokens: memoryview, n_tok: int) -> tuple[bytes, int]:
    """Calcula a chave `(blake2b_16(int64_le), n_tok)` diretamente a partir de um `memoryview` `uint32`.

    @param mv_tokens `memoryview` 1D `uint32` contíguo de comprimento `n_tok`.
    @param n_tok Comprimento de `mv_tokens`.
    @return Chave idêntica a `_CHAVE_PREFIXO_PADRAO(tuple(mv_tokens))`.
    @llmdoc Usa conversão vetorizada em C via NumPy quando disponível (~0,04 ms em 65k tokens vs ~2,5 ms em
            `array('q', mv_tokens)` puro Python), preservando 100% de compatibilidade bit-a-bit da chave BLAKE2b.
    """
    if _np is not None:
        arr32 = _np.frombuffer(mv_tokens, dtype=_np.uint32, count=n_tok)
        raw_b = memoryview(_np.ascontiguousarray(arr32, dtype="<i8")).cast("B")
        return (hashlib.blake2b(raw_b, digest_size=16).digest(), n_tok)
    buf64 = array.array("q", mv_tokens)
    if buf64.itemsize == 8:
        if sys.byteorder != "little":
            buf64.byteswap()
        raw_b = memoryview(buf64).cast("B")
    else:
        raw_b = memoryview(struct.pack(f"<{n_tok}q", *mv_tokens))
    return (hashlib.blake2b(raw_b, digest_size=16).digest(), n_tok)


def _normalizar_tokens_e_bytes(tokens: Sequence[int]) -> tuple[tuple[int, ...], memoryview]:
    """Converte `tokens` em `(tokens_tupla, raw_bytes_int64_le)` em passada única a velocidade C.

    @param tokens Sequência de IDs inteiros de tokens.
    @return Tupla `(tokens_tupla, raw_bytes)` onde `raw_bytes` é um `memoryview` de bytes `int64` little-endian.
    @llmdoc Reutiliza `tuple(tokens)` sem realocar 65k–128k `PyLongObject`s via `tuple(array('q'))` quando
            `tokens` já contém `int` nativos (11× mais rápido) e converte para `int64` LE em C.
    """
    try:
        buf = array.array("q", tokens)
        if isinstance(tokens, tuple) and (not tokens or type(tokens[0]) is int):
            tokens_tupla = tokens
        elif isinstance(tokens, list) and (not tokens or (type(tokens[0]) is int and type(tokens[-1]) is int)):
            tokens_tupla = tuple(tokens)
        else:
            tokens_tupla = tuple(buf)
    except TypeError:
        buf = array.array("q", (int(x) for x in tokens))
        tokens_tupla = tuple(buf)
    if buf.itemsize == 8:
        if sys.byteorder != "little":
            buf.byteswap()
        raw_bytes = memoryview(buf).cast("B")
    else:
        raw_bytes = memoryview(
            b"".join(int(x).to_bytes(8, byteorder="little", signed=True) for x in tokens_tupla)
        )
    return tokens_tupla, raw_bytes


def _calcular_metadados_blocos_prefixo(
    tokens_tupla: tuple[int, ...],
    *,
    bloco_paginas_kv: int,
    tokens_por_pagina: int,
    _raw_bytes: memoryview | None = None,
    _em_bytes_brutos: bool = False,
) -> tuple[list[tuple[bytes, bytes, Any]], list[tuple[bytes, bytes, Any]]]:
    """Calcula em passada única O(N) os digests BLAKE2b-256 encadeados para cada bloco cheio de prefixo.

    @param tokens_tupla Tupla imutável de IDs de tokens do prefixo.
    @param bloco_paginas_kv Quantidade fixa de páginas KV por bloco deduplicável.
    @param tokens_por_pagina Quantidade de tokens por página KV (`16` no QSA Qwen3.8/Qwen4).
    @param _raw_bytes Visão `memoryview` opcional em bytes `int64` little-endian já materializada pelo chamador.
    @param _em_bytes_brutos Se `True`, retorna `bytes` (`int64` LE) como 3º elemento para comparação em `memcmp` C.
    @return Tupla `(blocos_target, blocos_draft)` onde cada item `bi` contém
            `(digest_atual_32b, digest_anterior_32b, tokens_do_bloco_ou_bytes)`.
    @llmdoc Para tensores `draft::`, o bloco `bi` depende também do token lookahead `fim_tok` (`pos + 1`),
            exigindo `fim_tok + 1 <= len(tokens_tupla)` e incluindo esse token no digest e na payload local.
    """
    toks_por_bloco = max(1, int(bloco_paginas_kv)) * max(1, int(tokens_por_pagina))
    n_tok = len(tokens_tupla)
    max_blocos_alvo = n_tok // toks_por_bloco
    if max_blocos_alvo <= 0:
        return [], []
    max_blocos_draft = max(0, (n_tok - 1) // toks_por_bloco)

    if _raw_bytes is not None and len(_raw_bytes) >= n_tok * 8:
        raw_bytes = _raw_bytes
    else:
        buf = array.array("q", tokens_tupla)
        if buf.itemsize == 8:
            if sys.byteorder != "little":
                buf.byteswap()
            raw_bytes = memoryview(buf).cast("B")
        else:
            raw_bytes = memoryview(
                b"".join(int(x).to_bytes(8, byteorder="little", signed=True) for x in tokens_tupla)
            )

    hasher = hashlib.blake2b(digest_size=32)
    blocos_alvo: list[tuple[bytes, bytes, Any]] = []
    blocos_draft: list[tuple[bytes, bytes, Any]] = []
    digest_prev = b""

    for bi in range(max_blocos_alvo):
        ini_t = bi * toks_por_bloco
        fim_t = ini_t + toks_por_bloco
        fatia_b = raw_bytes[ini_t * 8 : fim_t * 8]
        hasher.update(fatia_b)
        dig_cur = hasher.digest()
        payload_loc: Any = fatia_b.tobytes() if _em_bytes_brutos else tokens_tupla[ini_t:fim_t]
        blocos_alvo.append((dig_cur, digest_prev, payload_loc))
        if bi < max_blocos_draft:
            fatia_extra = raw_bytes[fim_t * 8 : (fim_t + 1) * 8]
            h_d = hasher.copy()
            h_d.update(fatia_extra)
            payload_d: Any = (
                raw_bytes[ini_t * 8 : (fim_t + 1) * 8].tobytes()
                if _em_bytes_brutos
                else tokens_tupla[ini_t : fim_t + 1]
            )
            blocos_draft.append((h_d.digest(), digest_prev, payload_d))
        digest_prev = dig_cur

    return blocos_alvo, blocos_draft


_MAX_RUNS_D2H_DIRETO = 8
_MIN_MEDIA_RUN_D2H_DIRETO = 8
_MAX_RUNS_RESTORE_DIRETO = 16
_MIN_MEDIA_RUN_RESTORE_DIRETO = 8


def _agrupar_runs_contiguos(paginas: Sequence[int]) -> list[tuple[int, int, int]]:
    """Agrupa índices de páginas consecutivos em runs contíguos `(offset_local, pag_fis_ini, qtd)`.

    @param paginas Sequência ordenada de índices físicos de páginas KV.
    @return Lista de tuplas `(offset_local, pag_fis_ini, qtd)` cobrindo todas as páginas na ordem original.
    @llmdoc Reduz até `O(N)` cópias página-a-página em Python para `O(num_runs)` fatias contíguas zero-copy
            tanto no salvamento D2H quanto na restauração H2D do cache Tier 2.
    """
    n = len(paginas)
    if n == 0:
        return []
    runs: list[tuple[int, int, int]] = []
    off_ini = 0
    pag_ini = int(paginas[0])
    pag_ant = pag_ini
    for i in range(1, n):
        p = int(paginas[i])
        if p == pag_ant + 1:
            pag_ant = p
        else:
            runs.append((off_ini, pag_ini, i - off_ini))
            off_ini = i
            pag_ini = p
            pag_ant = p
    runs.append((off_ini, pag_ini, n - off_ini))
    return runs


class CachePrefixoTier2RAM:
    """Cache LRU multi-prefixo em RAM do host com deduplicação de blocos KV por hash/refcount, pool fixo pinned e DMA.

    @llmdoc Dimensionado dinamicamente por `orcamento_bytes` (de `PerfilRecursosHost`). Quando `orcamento_bytes <= 0`,
            opera em modo desabilitado sem alocar memória. Deduplica blocos KV cheios (`bloco_paginas_kv` páginas)
            entre entradas que compartilham o mesmo prefixo de tokens via contagem de referência (`refcount`) segura
            sob trava + `leitores_ativos`, preservando estritamente `self._bytes_pool_alocados <= self._orcamento_bytes`
            no pool fixo pinned (`self._pool_blocos_livres`, A7/A21).
    """

    def __init__(
        self,
        orcamento_bytes: int,
        *,
        usar_pinned: bool = True,
        bloco_paginas_kv: int = BLOCO_PAGINAS_KV_TIER2_PADRAO,
        tokens_por_pagina: int = TOKENS_POR_PAGINA_TIER2_PADRAO,
        torch_mod: Any | None = None,
        reserva_slabs_u8_bytes: int | None = None,
        tamanho_slab_u8_bytes: int = TAMANHO_SLAB_U8_TIER2_PADRAO,
    ) -> None:
        """Inicializa o cache Tier 2 em RAM respeitando o orçamento dinâmico.

        @param orcamento_bytes Limite máximo em bytes que o cache pode ocupar na RAM do host (`<= 0` desabilita).
        @param usar_pinned Se `True`, usa pool próprio de blocos fixos `pin_memory=True` e stream dedicada quando
                           tensores CUDA estiverem presentes.
        @param bloco_paginas_kv Quantidade fixa de páginas KV por bloco reciclável e deduplicável (padrão `64`).
        @param tokens_por_pagina Quantidade de tokens por página KV para hash de prefixo dos blocos (padrão `16`).
        @param torch_mod Módulo `torch` opcional (importado sob demanda se omitido).
        @param reserva_slabs_u8_bytes Reserva alvo em bytes de slabs genéricos `uint8` pinados pré-aquecidos em
                                      thread de fundo. Padrão `None` -> `0` (desabilitado durante serviço ao vivo:
                                      medição em silício MI300X mostrou que `hipHostMalloc` em thread de fundo durante
                                      prefill ativo disputa a trava KFD e eleva o TTFT inicial de `499 ms` para
                                      `1.324 ms`; informe valor explícito `> 0` apenas para pré-aquecimento controlado
                                      fora do caminho quente ou em testes).
        @param tamanho_slab_u8_bytes Tamanho potência-de-2 de cada slab genérico `uint8` pinado (padrão `32 MiB`).
        @return None
        @llmdoc Não inicializa o contexto CUDA no construtor; stream, pinagem e o worker de pré-aquecimento em fundo
                só são ativados sob demanda após o contexto CUDA já estar inicializado.
        """
        self._orcamento_bytes = max(0, int(orcamento_bytes))
        self._usar_pinned = bool(usar_pinned)
        self._bloco_paginas_kv = max(1, int(bloco_paginas_kv))
        self._tokens_por_pagina = max(1, int(tokens_por_pagina))
        self._torch = torch_mod
        self._trava = threading.RLock()

        # Estruturas LRU + índice por chave de hash com suporte seguro a colisões.
        self._seq_id = 0
        self._lru: OrderedDict[int, EntradaPrefixoRAM] = OrderedDict()
        self._indice: dict[tuple[bytes, int], list[int]] = {}
        self._contagem_tamanhos: dict[int, int] = {}

        # Pool próprio de blocos fixos pinned (A7): chave = (forma, dtype) -> lista de tensores prontos para reuso.
        self._pool_blocos_livres: dict[tuple[tuple[int, ...], Any], list[Any]] = {}
        self._bytes_pool_alocados = 0
        self._blocos_reusados_pool = 0
        # Rastreamento real de slabs pinned (A11):
        # `_slabs_pinned[slab_id] = [custo_real_slab_bytes, views_vivas]` e `_bloco_para_slab[id(view)] = slab_id`.
        # `_bloco_para_meta_slab[id(view)] = (slab_typed, idx_k)` habilita fusão DMA D2H também em blocos reciclados/pré-aquecidos.
        # O custo real do slab (potência de 2 do total do slab) só é descontado quando `views_vivas == 0`.
        self._slabs_pinned: dict[int, list[int]] = {}
        self._bloco_para_slab: dict[int, int] = {}
        self._bloco_para_meta_slab: dict[int, tuple[Any, int]] = {}

        # Pool opcional de slabs genéricos `uint8` pinados (32 MiB): desabilitado por padrão (`0`) durante serviço
        # ao vivo porque medição em silício MI300X comprovou contenção na trava KFD (`hipHostMalloc` concorrente
        # degradando `fill_ttfts[0]` de 499 ms para 1.324 ms). Ativo apenas quando `reserva_slabs_u8_bytes > 0`.
        self._tamanho_slab_u8 = _bytes_alocados_pinned(max(4096, int(tamanho_slab_u8_bytes)))
        if reserva_slabs_u8_bytes is None:
            alvo_res_bytes = 0
        else:
            alvo_res_bytes = (
                max(0, min(int(reserva_slabs_u8_bytes), self._orcamento_bytes // 2))
                if self._usar_pinned
                else 0
            )
        self._reserva_slabs_u8_alvo_bytes = alvo_res_bytes
        self._reserva_slabs_u8_alvo_qtd = alvo_res_bytes // self._tamanho_slab_u8 if alvo_res_bytes > 0 else 0
        self._slabs_u8_prontos: list[tuple[int, Any]] = []
        self._slab_u8_parcial: list[Any] | None = None  # [slab_u8, slab_id, offset_atual, capacidade]
        self._slabs_u8_em_alocacao = 0
        self._slabs_u8_preaquecidos_total = 0
        self._slabs_u8_consumidos_total = 0
        self._geracao_pool = 0
        self._encerrado = False
        self._cond_preaquecer = threading.Condition(self._trava)
        self._thread_preaquecer: threading.Thread | None = None

        # Cache O(1) de último prefixo hasheado (evita re-hashear 7–10 multi-checkpoints `16k..112k` do mesmo slot).
        self._cache_prefixo_hash: tuple[tuple[int, ...], memoryview, int, list[Any], list[Any]] | None = None

        # Índice de deduplicação de blocos KV cheios por conteúdo/prefixo (refcount seguro sob `_trava`).
        self._blocos_compartilhados: dict[tuple[Any, ...], _BlocoKVCompartilhado] = {}
        self._dedup_hits = 0
        self._bytes_economizados_dedup_total = 0

        # Stream dedicada para DMA assíncrono H2D/D2H (criada sob demanda).
        self._stream_copia: Any | None = None

        # Telemetria acumulada.
        self._bytes_usados = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._ultimo_restore_ms = 0.0
        self._bytes_transferidos_h2d = 0
        self._bytes_transferidos_d2h = 0

    def _obter_torch(self) -> Any:
        """Obtém o módulo `torch` configurado ou realiza importação tardia.

        @return Módulo `torch`.
        @llmdoc Permite injeção de mock em testes unitários sem acoplamento rígido.
        """
        if self._torch is None:
            import torch as _torch

            self._torch = _torch
        return self._torch

    def _usar_dma_cuda(self, tensores: Sequence[Any]) -> bool:
        """Determina se a transferência deve usar DMA assíncrono CUDA/pinned.

        @param tensores Coleção de tensores envolvidos na cópia.
        @return `True` somente quando `usar_pinned=True`, há tensor CUDA e `torch.cuda.is_available()` é `True`.
        @llmdoc Garante fallback 100% transparente para CPU pura em testes unitários sem tocar na GPU local.
        """
        if not self._usar_pinned:
            return False
        if not any(_eh_tensor_cuda(t) for t in tensores if t is not None):
            return False
        t = self._obter_torch()
        cuda = getattr(t, "cuda", None)
        return bool(cuda is not None and cuda.is_available())

    def _obter_stream_copia(self) -> Any:
        """Retorna (criando sob demanda) a `torch.cuda.Stream` dedicada às cópias H2D/D2H.

        @return Instância de `torch.cuda.Stream`.
        @llmdoc Isola as transferências DMA da stream principal de compute/decode.
        """
        if self._stream_copia is None:
            t = self._obter_torch()
            self._stream_copia = t.cuda.Stream()
        return self._stream_copia

    def sincronizar_stream_copia(self) -> bool:
        """Sincroniza a stream dedicada de cópias Tier-2 se ela já tiver sido inicializada.

        @return `True` se a stream existia e foi sincronizada; `False` caso contrário.
        @llmdoc Usado nos caminhos de erro ou fallback de `_resetar_estado_slot` / `_salvar_slot_em_ram_se_elegivel`
                para garantir que nenhuma página QSA nem buffer de staging HBM3 seja reutilizado enquanto
                um D2H parcial ainda esteja em voo na stream DMA (`77eab502` #3).
        """
        stream = self._stream_copia
        if stream is None:
            return False
        sinc = getattr(stream, "synchronize", None)
        if callable(sinc):
            sinc()
            return True
        return False

    def _alocar_host_direto(self, t: Any, forma: tuple[int, ...], dtype: Any, pinned: bool) -> Any:
        """Aloca um tensor em RAM do host assumindo que o contexto `inference_mode(False)` já está ativo.

        @param t Módulo `torch` já resolvido.
        @param forma Tupla de dimensões do tensor.
        @param dtype Tipo de dado PyTorch.
        @param pinned Se `True`, tenta alocar em memória pinned.
        @return Tensor recém-alocado na CPU.
        @llmdoc Evita reentrar em `torch.inference_mode(False)` milhares de vezes em alocações de lote/slab.
        """
        if pinned:
            try:
                return t.empty(forma, dtype=dtype, device="cpu", pin_memory=True)
            except (RuntimeError, TypeError):
                return t.empty(forma, dtype=dtype, device="cpu")
        return t.empty(forma, dtype=dtype, device="cpu")

    def _alocar_host(self, forma: tuple[int, ...], dtype: Any, pinned: bool) -> Any:
        """Aloca um tensor em RAM do host (`pin_memory=pinned` quando suportado).

        @param forma Tupla de dimensões do tensor.
        @param dtype Tipo de dado PyTorch.
        @param pinned Se `True`, tenta alocar em memória pinned.
        @return Tensor recém-alocado na CPU.
        @llmdoc Em caso de `RuntimeError` ao pinar (ex.: limite de memória travada), degrada para CPU normal.
        """
        t = self._obter_torch()
        inf_mode = getattr(t, "inference_mode", None)
        ctx_aloc = inf_mode(False) if callable(inf_mode) else contextlib.nullcontext()
        with ctx_aloc:
            return self._alocar_host_direto(t, forma, dtype, pinned)

    def sincronizar_entrada(self, entrada: EntradaPrefixoRAM) -> None:
        """Sincroniza eventos DMA pendentes (D2H de gravação e eventual H2D de leitura) da entrada e blocos compartilhados.

        @param entrada Entrada de cache cujo evento DMA pode ainda estar em voo.
        @return None
        @llmdoc Nunca chama `torch.cuda.synchronize()` global; sincroniza exclusivamente os eventos desta entrada
                e os eventos D2H ainda pendentes de seus blocos KV compartilhados.
        """
        evento_est = entrada.evento_estados_copia
        evento = entrada.evento_copia
        if evento is not None:
            evento.synchronize()
            entrada.evento_copia = None
            entrada.evento_estados_copia = None
            for blk in entrada.blocos_kv_compartilhados:
                if blk.evento_copia is evento:
                    blk.evento_copia = None
        elif evento_est is not None:
            evento_est.synchronize()
            entrada.evento_estados_copia = None
        for blk in entrada.blocos_kv_compartilhados:
            ev_b = blk.evento_copia
            if ev_b is not None:
                ev_b.synchronize()
                blk.evento_copia = None
        evento_lei = entrada.evento_leitura
        if evento_lei is not None:
            evento_lei.synchronize()
            entrada.evento_leitura = None

    def _custo_bloco_pinned(self, forma: tuple[int, ...], dtype: Any, elem_size: int) -> int:
        """Calcula o custo real em bytes de um bloco fixo pinado (incluindo arredondamento potência-de-2).

        @param forma Forma exata do bloco fixo.
        @param dtype Tipo de dado PyTorch.
        @param elem_size Tamanho em bytes de cada elemento.
        @return Quantidade inteira de bytes contabilizados no teto do pool pinned.
        @llmdoc Mantém a invariante `self._bytes_pool_alocados <= self._orcamento_bytes` (A7).
        """
        nelem = 1
        for d in forma:
            nelem *= int(d)
        return _bytes_alocados_pinned(nelem * int(elem_size))

    def _devolver_blocos_pool_locked(
        self,
        blocos: Sequence[tuple[tuple[tuple[int, ...], Any], Any]],
    ) -> None:
        """Devolve blocos fixos pinados ao pool livre interno sem devolvê-los ao `CachingHostAllocator` (A7).

        @param blocos Lista de pares `((forma, dtype), tensor_bloco)` a reciclar.
        @return None
        @llmdoc Deve ser chamada sob `self._trava` somente após a sincronização do evento DMA da entrada.
                Empilha em ordem invertida para que `.pop()` devolva views consecutivas do mesmo slab em ordem
                crescente `[0, 1, ...]`, preservando fusão DMA D2H de 32 blocos em reuso.
        """
        for chave_bloco, bloco in reversed(blocos):
            self._pool_blocos_livres.setdefault(chave_bloco, []).append(bloco)

    def _descontar_bloco_descartado_locked(self, bloco: Any) -> int:
        """Contabiliza o descarte de um bloco/view do pool pinned respeitando o ciclo de vida real do slab (A11).

        @param bloco Tensor removido de `self._pool_blocos_livres`.
        @return Bytes efetivamente liberados de `self._bytes_pool_alocados` (`0` enquanto restarem views vivas do slab).
        @llmdoc Deve ser chamada sob `self._trava`. Para blocos individuais (`slab_id is None`), desconta a potência de 2
                do bloco; para views de slab, só desconta o custo real do slab (`_bytes_alocados_pinned(slab_bytes)`)
                quando `views_vivas` atingir `0`.
        """
        self._bloco_para_meta_slab.pop(id(bloco), None)
        slab_id = self._bloco_para_slab.pop(id(bloco), None)
        if slab_id is None:
            custo = _bytes_alocados_pinned(_nbytes_tensor(bloco))
            self._bytes_pool_alocados = max(0, self._bytes_pool_alocados - custo)
            return custo
        info = self._slabs_pinned.get(slab_id)
        if info is None:
            return 0
        info[1] -= 1
        if info[1] <= 0:
            self._slabs_pinned.pop(slab_id, None)
            custo_slab = int(info[0])
            self._bytes_pool_alocados = max(0, self._bytes_pool_alocados - custo_slab)
            return custo_slab
        return 0

    def _fechar_slab_u8_parcial_locked(self) -> int:
        """Encerra o cursor aberto de `_slab_u8_parcial` liberando o slab se nenhuma view estiver viva.

        @return Bytes liberados de `self._bytes_pool_alocados` (`0` enquanto houver views vivas).
        @llmdoc Deve ser chamada sob `self._trava`.
        """
        parcial = self._slab_u8_parcial
        if parcial is None:
            return 0
        self._slab_u8_parcial = None
        slab_id = int(parcial[1])
        info = self._slabs_pinned.get(slab_id)
        if info is None:
            return 0
        info[1] -= 1
        if info[1] <= 0:
            self._slabs_pinned.pop(slab_id, None)
            custo_slab = int(info[0])
            self._bytes_pool_alocados = max(0, self._bytes_pool_alocados - custo_slab)
            return custo_slab
        return 0

    def _bytes_slabs_u8_disponiveis_locked(self) -> int:
        """Retorna quantos bytes prontos já existem em `_slabs_u8_prontos` e na cauda livre de `_slab_u8_parcial`.

        @return Total de bytes prontos para fatiamento imediato sem nova syscall `hipHostMalloc`.
        @llmdoc Deve ser chamada sob `self._trava`.
        """
        disp = sum(c for c, _ in self._slabs_u8_prontos)
        if self._slab_u8_parcial is not None:
            disp += max(0, int(self._slab_u8_parcial[3]) - int(self._slab_u8_parcial[2]))
        return disp

    def _carvar_de_slab_u8_locked(
        self,
        forma: tuple[int, ...],
        dtype: Any,
        bytes_lote: int,
        lote_n: int,
    ) -> tuple[Any, int, list[Any]] | None:
        """Fatia `lote_n` blocos contíguos `(lote_n,) + forma` (ou `forma`) de um slab `uint8` pré-aquecido.

        @param forma Forma de um bloco unitário.
        @param dtype Tipo de dado PyTorch alvo.
        @param bytes_lote Tamanho exato em bytes de `lote_n` blocos contíguos.
        @param lote_n Quantidade de blocos no lote (`>= 1`).
        @return Tupla `(slab_typed, slab_id, views)` ou `None` se não houver slab `uint8` pronto compatível.
        @llmdoc Zero novas syscalls `hipHostMalloc`, zero acréscimo em `_bytes_pool_alocados` (já contabilizado na
                pré-alocação) e alinhamento de `256 B` para compatibilidade DMA e tipos escalares/vetoriais.
        """
        if bytes_lote <= 0 or bytes_lote > self._tamanho_slab_u8:
            return None
        forma_lote = ((lote_n,) + forma) if lote_n >= 2 else forma

        # Caso 1: consumo exato de um slab `uint8` inteiro (ex.: 32 blocos x 1 MiB = 32 MiB exatos).
        if bytes_lote == self._tamanho_slab_u8:
            if not self._slabs_u8_prontos:
                return None
            custo_sl, slab_u8 = self._slabs_u8_prontos.pop()
            try:
                slab_typed = slab_u8.view(dtype).view(forma_lote)
            except Exception:
                self._slabs_u8_prontos.append((custo_sl, slab_u8))
                return None
            slab_id = id(slab_u8)
            self._slabs_pinned[slab_id] = [custo_sl, lote_n]
            views = [slab_typed[idx_k] for idx_k in range(lote_n)] if lote_n >= 2 else [slab_typed]
            self._slabs_u8_consumidos_total += 1
            return slab_typed, slab_id, views

        # Caso 2: sub-alocação bump-aligned em `_slab_u8_parcial` (empacota formas menores com ~99% de densidade).
        if self._slab_u8_parcial is None or (int(self._slab_u8_parcial[3]) - int(self._slab_u8_parcial[2])) < bytes_lote:
            if not self._slabs_u8_prontos:
                return None
            self._fechar_slab_u8_parcial_locked()
            custo_sl, slab_u8_novo = self._slabs_u8_prontos.pop()
            slab_id_novo = id(slab_u8_novo)
            self._slabs_pinned[slab_id_novo] = [custo_sl, 1]  # +1 representa o cursor aberto `_slab_u8_parcial`
            self._slab_u8_parcial = [slab_u8_novo, slab_id_novo, 0, custo_sl]

        slab_u8, slab_id, off, cap = self._slab_u8_parcial
        try:
            slab_typed = slab_u8[off : off + bytes_lote].view(dtype).view(forma_lote)
        except Exception:
            return None
        novo_off = (
            (off + bytes_lote + ALINHAMENTO_FATIA_SLAB_U8 - 1) // ALINHAMENTO_FATIA_SLAB_U8
        ) * ALINHAMENTO_FATIA_SLAB_U8
        self._slabs_pinned[slab_id][1] += lote_n
        if novo_off >= cap:
            self._fechar_slab_u8_parcial_locked()
        else:
            self._slab_u8_parcial[2] = novo_off
        views = [slab_typed[idx_k] for idx_k in range(lote_n)] if lote_n >= 2 else [slab_typed]
        self._slabs_u8_consumidos_total += 1
        return slab_typed, slab_id, views

    def _cuda_ja_inicializada_para_preaquecer(self) -> bool:
        """Verifica se CUDA/ROCm já está pronta para pré-alocar slabs `uint8` sem inicializar o contexto.

        @return `True` somente quando CUDA já foi inicializada pelo motor (ou mock explícito está disponível).
        @llmdoc Garante que testes puramente CPU nunca acionem inicialização de runtime CUDA/HIP.
        """
        if self._torch is not None:
            cuda = getattr(self._torch, "cuda", None)
            if cuda is None or not cuda.is_available():
                return False
            is_init = getattr(cuda, "is_initialized", None)
            return bool(is_init()) if callable(is_init) else True
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            return False
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is None:
            return False
        is_init = getattr(cuda, "is_initialized", None)
        if not callable(is_init) or not is_init():
            return False
        return bool(cuda.is_available())

    def _iniciar_ou_acordar_worker_preaquecer_locked(self) -> None:
        """Inicia sob demanda (ou acorda) a thread daemon de pré-aquecimento de slabs `uint8` pinados.

        @return None
        @llmdoc Deve ser chamada sob `self._trava`. Nunca bloqueia o chamador.
        """
        if self._encerrado or self._reserva_slabs_u8_alvo_qtd <= 0:
            return
        if self._thread_preaquecer is None or not self._thread_preaquecer.is_alive():
            th = threading.Thread(
                target=self._loop_worker_preaquecer,
                name="tier2-ram-preaquecer-pinned",
                daemon=True,
            )
            self._thread_preaquecer = th
            th.start()
        self._cond_preaquecer.notify()

    def _disparar_preaquecimento_se_pronto(self) -> None:
        """Dispara ou reabastece o pool assíncrono de slabs `uint8` quando CUDA já estiver inicializada.

        @return None
        @llmdoc Caminho rápido O(1) sem contenção de trava quando a reserva já está cheia ou desabilitada.
        """
        if self._encerrado or self._reserva_slabs_u8_alvo_qtd <= 0:
            return
        if (
            self._thread_preaquecer is not None
            and self._thread_preaquecer.is_alive()
            and (len(self._slabs_u8_prontos) + self._slabs_u8_em_alocacao) >= self._reserva_slabs_u8_alvo_qtd
        ):
            return
        if not self._cuda_ja_inicializada_para_preaquecer():
            return
        with self._trava:
            if (
                not self._encerrado
                and (len(self._slabs_u8_prontos) + self._slabs_u8_em_alocacao) < self._reserva_slabs_u8_alvo_qtd
            ):
                self._iniciar_ou_acordar_worker_preaquecer_locked()

    def _loop_worker_preaquecer(self) -> None:
        """Loop da thread daemon que pré-aloca e reabastece slabs `uint8` pinados fora de `self._trava`.

        @return None
        @llmdoc Reserva o orçamento sob trava antes de `hipHostMalloc`, executa a alocação/pinamento fora da trava
                para nunca bloquear `salvar_slot_assincrono` nem `buscar_melhor_prefixo`, e descarta de forma segura
                caso `limpar()` ou `fechar()` avance `self._geracao_pool` durante a alocação.
        """
        while True:
            with self._cond_preaquecer:
                while not self._encerrado:
                    total_res = len(self._slabs_u8_prontos) + self._slabs_u8_em_alocacao
                    folga = self._orcamento_bytes - self._bytes_pool_alocados
                    if total_res < self._reserva_slabs_u8_alvo_qtd and folga >= self._tamanho_slab_u8:
                        break
                    self._cond_preaquecer.wait(timeout=0.5)
                if self._encerrado:
                    return
                geracao_ini = self._geracao_pool
                custo_sl = self._tamanho_slab_u8
                self._bytes_pool_alocados += custo_sl
                self._slabs_u8_em_alocacao += 1
                t = self._obter_torch()

            slab_novo: Any | None = None
            erro_aloc = False
            try:
                dtype_u8 = getattr(t, "uint8", None)
                if dtype_u8 is None:
                    erro_aloc = True
                else:
                    inf_mode = getattr(t, "inference_mode", None)
                    ctx_aloc = inf_mode(False) if callable(inf_mode) else contextlib.nullcontext()
                    with ctx_aloc:
                        slab_novo = self._alocar_host_direto(t, (custo_sl,), dtype_u8, pinned=True)
                    if slab_novo is None or not hasattr(slab_novo, "view"):
                        slab_novo = None
                        erro_aloc = True
            except Exception:
                slab_novo = None
                erro_aloc = True

            descartar_cache = False
            with self._cond_preaquecer:
                self._slabs_u8_em_alocacao = max(0, self._slabs_u8_em_alocacao - 1)
                if erro_aloc or slab_novo is None or self._encerrado or geracao_ini != self._geracao_pool:
                    self._bytes_pool_alocados = max(0, self._bytes_pool_alocados - custo_sl)
                    if slab_novo is not None:
                        slab_novo = None
                        descartar_cache = True
                    self._cond_preaquecer.notify_all()
                    if erro_aloc and not self._encerrado:
                        self._cond_preaquecer.wait(timeout=1.0)
                else:
                    self._slabs_u8_prontos.append((custo_sl, slab_novo))
                    self._slabs_u8_preaquecidos_total += 1
                    self._cond_preaquecer.notify_all()
            if descartar_cache:
                self._liberar_cache_host_pinned()

    def pre_aquecer_slabs_u8(self, *, alvo_bytes: int | None = None, assincrono: bool = True) -> int:
        """Pré-aquece explicitamente a reserva de slabs `uint8` pinados (síncrono ou em thread de fundo).

        @param alvo_bytes Novo alvo de reserva em bytes (limitado a `orcamento_bytes // 2`); se `None`, usa o atual.
        @param assincrono Se `True`, inicia/acorda a thread daemon e retorna imediatamente; se `False`, aguarda atingir.
        @return Quantidade alvo de slabs `uint8` configurada na reserva.
        @llmdoc Permite pré-aquecimento explícito no boot do motor ou em testes determinísticos sem GPU real.
        """
        with self._trava:
            if not self._usar_pinned or self._orcamento_bytes <= 0 or self._encerrado:
                return 0
            if alvo_bytes is not None:
                lim = max(0, min(int(alvo_bytes), self._orcamento_bytes // 2))
                self._reserva_slabs_u8_alvo_bytes = lim
                self._reserva_slabs_u8_alvo_qtd = lim // self._tamanho_slab_u8 if lim > 0 else 0
            alvo_qtd = self._reserva_slabs_u8_alvo_qtd
            if alvo_qtd <= 0:
                return 0
            if self._cuda_ja_inicializada_para_preaquecer():
                self._iniciar_ou_acordar_worker_preaquecer_locked()
        if not assincrono:
            self.aguardar_preaquecimento(timeout=30.0)
        return alvo_qtd

    def pre_aquecer_slabs_u8_startup(self, *, alvo_bytes: int | None = None) -> int:
        """Pré-aloca slabs `uint8` pinados 1 única vez no startup sem iniciar thread de fundo (C6C).

        @param alvo_bytes Quantidade alvo em bytes a pré-alocar no startup (padrão
                          `PREAQUECER_SLABS_U8_STARTUP_BYTES_PADRAO = 4096 MiB`, limitado a
                          `orcamento_bytes // 4` e à folga disponível em `_orcamento_bytes`).
        @return Quantidade de slabs `uint8` efetivamente pré-alocados nesta chamada.
        @llmdoc Elimina os `~350–500 ms` de `hipHostMalloc` síncrono frio na 1ª evicção Tier-2 (ex.: `B4_T00`),
                preservando `reserva_slabs_u8_bytes == 0` e ZERO thread background concorrente disputando a
                trava KFD durante prefills ao vivo. Não inicializa o runtime CUDA em testes puramente CPU.
        """
        if not self._usar_pinned or self._orcamento_bytes <= 0 or self._encerrado:
            return 0
        if not self._cuda_ja_inicializada_para_preaquecer():
            return 0

        alvo_bruto = PREAQUECER_SLABS_U8_STARTUP_BYTES_PADRAO if alvo_bytes is None else int(alvo_bytes)
        if alvo_bruto <= 0:
            return 0

        alocados_nesta = 0
        with self._trava:
            if self._encerrado or not self._usar_pinned or self._orcamento_bytes <= 0:
                return 0
            lim = max(0, min(alvo_bruto, self._orcamento_bytes // 4))
            alvo_qtd = lim // self._tamanho_slab_u8 if lim > 0 else 0
            if alvo_qtd <= len(self._slabs_u8_prontos):
                return 0
            t = self._obter_torch()
            dtype_u8 = getattr(t, "uint8", None)
            if dtype_u8 is None:
                return 0

        inf_mode = getattr(t, "inference_mode", None)
        ctx_aloc = inf_mode(False) if callable(inf_mode) else contextlib.nullcontext()
        custo_sl = self._tamanho_slab_u8

        while True:
            with self._trava:
                if self._encerrado:
                    break
                if len(self._slabs_u8_prontos) >= alvo_qtd:
                    break
                if (self._orcamento_bytes - self._bytes_pool_alocados) < custo_sl:
                    break
                geracao_ini = self._geracao_pool
                self._bytes_pool_alocados += custo_sl
                self._slabs_u8_em_alocacao += 1

            slab_novo: Any | None = None
            erro_aloc = False
            try:
                with ctx_aloc:
                    slab_novo = self._alocar_host_direto(t, (custo_sl,), dtype_u8, pinned=True)
                if slab_novo is None or not hasattr(slab_novo, "view"):
                    slab_novo = None
                    erro_aloc = True
            except Exception:
                slab_novo = None
                erro_aloc = True

            descartar_cache = False
            with self._trava:
                self._slabs_u8_em_alocacao = max(0, self._slabs_u8_em_alocacao - 1)
                if erro_aloc or slab_novo is None or self._encerrado or geracao_ini != self._geracao_pool:
                    self._bytes_pool_alocados = max(0, self._bytes_pool_alocados - custo_sl)
                    if slab_novo is not None:
                        slab_novo = None
                        descartar_cache = True
                    self._cond_preaquecer.notify_all()
                    break
                self._slabs_u8_prontos.append((custo_sl, slab_novo))
                self._slabs_u8_preaquecidos_total += 1
                alocados_nesta += 1
                self._cond_preaquecer.notify_all()
            if descartar_cache:
                self._liberar_cache_host_pinned()

        return alocados_nesta

    def aguardar_preaquecimento(self, timeout: float | None = 5.0) -> bool:
        """Aguarda a thread de pré-aquecimento atingir a reserva alvo (ou o limite de orçamento disponível).

        @param timeout Tempo máximo em segundos (`None` aguarda sem limite).
        @return `True` se a reserva atingiu a meta ou esgotou a folga de orçamento; `False` em timeout.
        @llmdoc Útil em testes determinísticos e benchmarks; nunca é chamada no caminho quente do servidor.
        """
        prazo = None if timeout is None else (time.monotonic() + max(0.0, float(timeout)))
        with self._cond_preaquecer:
            while not self._encerrado:
                prontos = len(self._slabs_u8_prontos)
                folga = self._orcamento_bytes - self._bytes_pool_alocados
                if prontos >= self._reserva_slabs_u8_alvo_qtd:
                    return True
                if self._slabs_u8_em_alocacao == 0 and folga < self._tamanho_slab_u8:
                    return True
                if self._thread_preaquecer is None or not self._thread_preaquecer.is_alive():
                    return prontos >= self._reserva_slabs_u8_alvo_qtd
                restante = None if prazo is None else (prazo - time.monotonic())
                if restante is not None and restante <= 0.0:
                    return False
                self._cond_preaquecer.wait(timeout=min(0.1, restante) if restante is not None else 0.1)
            return True

    def fechar(self, wait: bool = True) -> None:
        """Encerra a thread de pré-aquecimento em fundo e libera slabs `uint8` ociosos não utilizados.

        @param wait Se `True`, aguarda o encerramento limpo da thread daemon.
        @return None
        @llmdoc Idempotente e segura para múltiplas chamadas no encerramento do motor.
        """
        descartou = False
        with self._cond_preaquecer:
            self._encerrado = True
            self._geracao_pool += 1
            if self._fechar_slab_u8_parcial_locked() > 0:
                descartou = True
            while self._slabs_u8_prontos:
                custo_sl, _sl = self._slabs_u8_prontos.pop()
                self._bytes_pool_alocados = max(0, self._bytes_pool_alocados - custo_sl)
                descartou = True
            self._cond_preaquecer.notify_all()
            th = self._thread_preaquecer
            self._thread_preaquecer = None
        if wait and th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=5.0)
        if descartou:
            self._liberar_cache_host_pinned()

    def _descartar_blocos_livres_pool_locked(
        self,
        bytes_alvo: int,
        *,
        preservar_por_chave: dict[tuple[tuple[int, ...], Any], int] | None = None,
    ) -> bool:
        """Libera blocos livres ociosos de formas excedentes quando necessário para respeitar o orçamento (A7/A11).

        @param bytes_alvo Quantidade de bytes que precisa ficar livre abaixo de `self._orcamento_bytes`.
        @param preservar_por_chave Mapa opcional `{(forma, dtype): qtd_minima}` de blocos que devem permanecer
               no pool livre para reuso imediato na aquisição atual (descartando primeiro apenas excedentes/outras formas).
        @return `True` se pelo menos um bloco livre foi descartado; `False` caso contrário.
        @llmdoc Prioriza primeiro slabs `uint8` pré-aquecidos ociosos, depois blocos individuais e slabs cujas todas
                as views vivas estão descartáveis no pool (liberando RAM real imediatamente); só depois descarta
                views soltas de slabs parcialmente compartilhados.
        """
        descartou = False
        if self._bytes_pool_alocados + bytes_alvo <= self._orcamento_bytes:
            return False

        # Passada 0: libera slabs `uint8` pré-aquecidos ociosos antes de tocar em blocos tipados ou entradas LRU.
        while self._slabs_u8_prontos and (self._bytes_pool_alocados + bytes_alvo > self._orcamento_bytes):
            custo_sl, _sl = self._slabs_u8_prontos.pop()
            self._bytes_pool_alocados = max(0, self._bytes_pool_alocados - custo_sl)
            descartou = True
        if self._bytes_pool_alocados + bytes_alvo > self._orcamento_bytes and self._slab_u8_parcial is not None:
            if self._fechar_slab_u8_parcial_locked() > 0:
                descartou = True
        if self._bytes_pool_alocados + bytes_alvo <= self._orcamento_bytes:
            if descartou:
                self._liberar_cache_host_pinned()
            return descartou

        # Mapeia quantas views descartáveis de cada slab existem atualmente no pool livre (respeitando `minimo_manter`).
        contagem_desc_slab: dict[int, int] = {}
        for chave_bloco, fila in self._pool_blocos_livres.items():
            minimo_manter = int(preservar_por_chave.get(chave_bloco, 0)) if preservar_por_chave is not None else 0
            excedente = max(0, len(fila) - minimo_manter)
            if excedente <= 0:
                continue
            for blk in fila[minimo_manter:]:
                sid = self._bloco_para_slab.get(id(blk))
                if sid is not None:
                    contagem_desc_slab[sid] = contagem_desc_slab.get(sid, 0) + 1

        slabs_completos: set[int] = {
            sid
            for sid, qtd_desc in contagem_desc_slab.items()
            if sid in self._slabs_pinned and qtd_desc >= self._slabs_pinned[sid][1]
        }

        # Passada 1: descarta blocos individuais (`sid is None`) e slabs 100% descartáveis (liberam bytes reais agora).
        for chave_bloco in list(self._pool_blocos_livres.keys()):
            if self._bytes_pool_alocados + bytes_alvo <= self._orcamento_bytes:
                break
            minimo_manter = int(preservar_por_chave.get(chave_bloco, 0)) if preservar_por_chave is not None else 0
            fila = self._pool_blocos_livres[chave_bloco]
            if len(fila) <= minimo_manter:
                continue
            manter: list[Any] = list(fila[:minimo_manter])
            restantes: list[Any] = []
            for blk in fila[minimo_manter:]:
                sid = self._bloco_para_slab.get(id(blk))
                pode_liberar_agora = sid is None or sid in slabs_completos
                if pode_liberar_agora and (self._bytes_pool_alocados + bytes_alvo > self._orcamento_bytes):
                    self._descontar_bloco_descartado_locked(blk)
                    descartou = True
                else:
                    restantes.append(blk)
            nova_fila = manter + restantes
            if nova_fila:
                self._pool_blocos_livres[chave_bloco] = nova_fila
            else:
                self._pool_blocos_livres.pop(chave_bloco, None)

        # Passada 2: se ainda excede o orçamento, descarta views excedentes de slabs parciais para que o slab
        # seja liberado integralmente assim que suas views compartilhadas saírem do LRU (`views_vivas -> 0`).
        for chave_bloco in list(self._pool_blocos_livres.keys()):
            if self._bytes_pool_alocados + bytes_alvo <= self._orcamento_bytes:
                break
            minimo_manter = int(preservar_por_chave.get(chave_bloco, 0)) if preservar_por_chave is not None else 0
            fila = self._pool_blocos_livres[chave_bloco]
            while len(fila) > minimo_manter and (self._bytes_pool_alocados + bytes_alvo > self._orcamento_bytes):
                bloco = fila.pop()
                self._descontar_bloco_descartado_locked(bloco)
                descartou = True
            if not fila:
                self._pool_blocos_livres.pop(chave_bloco, None)

        if descartou:
            self._liberar_cache_host_pinned()
        return descartou

    def _liberar_cache_host_pinned(self) -> None:
        """Libera blocos soltos do `CachingHostAllocator` pinned sem sincronizar a GPU (A11).

        @return None
        @llmdoc Invoca exclusivamente `_C._host_emptyCache()` (ou `_C._accelerator_emptyHostCache()`) para devolver
                RAM pinned liberada ao SO sem chamar `torch.cuda.empty_cache()`, evitando qualquer sincronização
                global de GPU durante operações de cache host.
        """
        try:
            t = self._obter_torch()
            c_mod = getattr(t, "_C", None)
            host_empty = getattr(c_mod, "_host_emptyCache", None) if c_mod is not None else None
            if callable(host_empty):
                host_empty()
            else:
                accel_host_empty = getattr(c_mod, "_accelerator_emptyHostCache", None) if c_mod is not None else None
                if callable(accel_host_empty):
                    accel_host_empty()
        except Exception:
            pass

    def _estimar_demanda_extra_sem_u8_locked(
        self,
        requisicoes_blocos: Sequence[tuple[tuple[int, ...], Any, int]],
        saldo_livre: dict[tuple[tuple[int, ...], Any], int],
    ) -> int:
        """Estima conservadoramente quantos bytes extras de alocação direta serão exigidos após reuso e slabs `uint8`.

        @param requisicoes_blocos Sequência de `(forma, dtype, elem_size)` solicitados nesta aquisição.
        @param saldo_livre Cópia do saldo disponível em `self._pool_blocos_livres` por `(forma, dtype)`.
        @return Total em bytes que não pode ser atendido pelo pool livre nem pelos slabs `uint8` prontos/parcial,
                respeitando alinhamento de `256 B`, cauda não aproveitável de `_slab_u8_parcial` e blocos maiores
                que `_tamanho_slab_u8`.
        @llmdoc Corrige subestimativa de `demanda_nova - disp_u8` que ignorava alinhamento/cauda e podia pular
                eviction LRU (achado revisão `53c06522` #4). Deve ser chamada sob `self._trava`.
        """
        faltantes_bytes: list[tuple[int, int]] = []
        for forma, dtype, elem_size in requisicoes_blocos:
            chave_b = (forma, dtype)
            disp = saldo_livre.get(chave_b, 0)
            if disp > 0:
                saldo_livre[chave_b] = disp - 1
                continue
            nelem_b = 1
            for d_f in forma:
                nelem_b *= int(d_f)
            bytes_bruto_b = max(1, nelem_b * int(elem_size))
            custo_b = self._custo_bloco_pinned(forma, dtype, elem_size)
            faltantes_bytes.append((bytes_bruto_b, custo_b))

        if not faltantes_bytes:
            return 0

        cap_parcial = (
            max(0, int(self._slab_u8_parcial[3]) - int(self._slab_u8_parcial[2]))
            if self._slab_u8_parcial is not None
            else 0
        )
        prontos_caps = [int(c) for c, _ in self._slabs_u8_prontos]
        demanda_extra = 0

        for bytes_bruto_b, custo_b in faltantes_bytes:
            if bytes_bruto_b > self._tamanho_slab_u8:
                demanda_extra += custo_b
                continue
            if bytes_bruto_b == self._tamanho_slab_u8:
                if prontos_caps:
                    prontos_caps.pop()
                else:
                    demanda_extra += custo_b
                continue
            alinhado = (
                (bytes_bruto_b + ALINHAMENTO_FATIA_SLAB_U8 - 1) // ALINHAMENTO_FATIA_SLAB_U8
            ) * ALINHAMENTO_FATIA_SLAB_U8
            if cap_parcial >= bytes_bruto_b:
                cap_parcial = max(0, cap_parcial - alinhado)
            elif prontos_caps:
                cap_parcial = max(0, prontos_caps.pop() - alinhado)
            else:
                demanda_extra += custo_b

        return demanda_extra

    def _adquirir_blocos_pinned_locked(
        self,
        requisicoes_blocos: Sequence[tuple[tuple[int, ...], Any, int]],
        *,
        meta_slab_out: dict[int, tuple[Any, int]] | None = None,
    ) -> list[tuple[tuple[tuple[int, ...], Any], Any]] | None:
        """Adquire todos os blocos fixos pinados de uma entrada respeitando estritamente `self._orcamento_bytes` (A7).

        @param requisicoes_blocos Sequência de `(forma, dtype, elem_size)` para cada bloco fixo necessário.
        @param meta_slab_out Mapa opcional preenchido com `{id(bloco): (tensor_slab, idx_no_slab)}` para blocos
               alocados em lote contíguo (novos, reciclados ou fatiados de slabs `uint8` pré-aquecidos), permitindo
               fundir cópias DMA D2H na Fase 2.
        @return Lista de pares `((forma, dtype), tensor)` ou `None` se não couber no orçamento.
        @llmdoc Ordem de prioridade sem syscall bloqueante: (1) reuso em `self._pool_blocos_livres`, (2) fatiamento
                em O(1) de slabs `uint8` pré-aquecidos em fundo (`_slabs_u8_prontos` / `_slab_u8_parcial`), e apenas
                como fallback (3) alocação direta em slabs contíguos (até 64 blocos / 32 MiB) sob um único contexto
                `inference_mode(False)`, garantindo rollback atômico e `_bytes_pool_alocados <= _orcamento_bytes`.
        """
        if not requisicoes_blocos:
            return []
        # Verifica se o conjunto inteiro de blocos cabe no orçamento total.
        custo_total = sum(self._custo_bloco_pinned(f, dt, es) for f, dt, es in requisicoes_blocos)
        if custo_total > self._orcamento_bytes:
            return None

        necessario_por_chave: dict[tuple[tuple[int, ...], Any], int] = {}
        for forma, dtype, _elem_size in requisicoes_blocos:
            chave_b = (forma, dtype)
            necessario_por_chave[chave_b] = necessario_por_chave.get(chave_b, 0) + 1

        # Estima demanda efetiva por chave de forma respeitando pool livre, alinhamento 256 B e cauda real dos slabs
        # `uint8` (sem jamais liberar `self._trava` via `wait()` no meio da Fase 1 — achado revisão `53c06522` #4).
        while True:
            saldo_livre: dict[tuple[tuple[int, ...], Any], int] = {
                k: len(v) for k, v in self._pool_blocos_livres.items()
            }
            demanda_efetiva = self._estimar_demanda_extra_sem_u8_locked(requisicoes_blocos, saldo_livre)
            if self._bytes_pool_alocados + demanda_efetiva <= self._orcamento_bytes:
                break
            if self._descartar_blocos_livres_pool_locked(
                demanda_efetiva, preservar_por_chave=necessario_por_chave
            ):
                saldo_pos = {k: len(v) for k, v in self._pool_blocos_livres.items()}
                dem_pos = self._estimar_demanda_extra_sem_u8_locked(requisicoes_blocos, saldo_pos)
                if self._bytes_pool_alocados + dem_pos <= self._orcamento_bytes:
                    break
            if self._lru:
                eid_antigo = next(iter(self._lru))
                self._remover_entrada_id_locked(eid_antigo, contar_eviction=True)
                continue
            self._descartar_blocos_livres_pool_locked(demanda_efetiva)
            saldo_fim = {k: len(v) for k, v in self._pool_blocos_livres.items()}
            dem_fim = self._estimar_demanda_extra_sem_u8_locked(requisicoes_blocos, saldo_fim)
            if self._bytes_pool_alocados + dem_fim > self._orcamento_bytes:
                return None
            break

        # Conta exatamente quantos blocos novos faltam por chave `(forma, dtype)` e seu custo unitário após o pool livre.
        faltantes_por_chave: dict[tuple[tuple[int, ...], Any], int] = {}
        custo_unit_por_chave: dict[tuple[tuple[int, ...], Any], int] = {}
        for forma_u, dt_u, es_u in requisicoes_blocos:
            ch_u = (forma_u, dt_u)
            if ch_u not in custo_unit_por_chave:
                custo_unit_por_chave[ch_u] = self._custo_bloco_pinned(forma_u, dt_u, es_u)
        for chave_b, qtd_nec in necessario_por_chave.items():
            disp_liv = len(self._pool_blocos_livres.get(chave_b, ()))
            if qtd_nec > disp_liv:
                faltantes_por_chave[chave_b] = qtd_nec - disp_liv

        adquiridos: list[tuple[tuple[tuple[int, ...], Any], Any]] = []
        # Fila local de views fatiadas de slabs recém-alocados/carvados por chave `(forma, dtype)`.
        slab_filas: dict[tuple[tuple[int, ...], Any], list[Any]] = {}
        t = self._obter_torch()
        inf_mode = getattr(t, "inference_mode", None)
        ctx_aloc = inf_mode(False) if callable(inf_mode) else contextlib.nullcontext()
        max_slab_bytes = max(32 * 1024 * 1024, self._tamanho_slab_u8)
        max_slab_blocos = 64
        consumiu_slab_u8 = False

        def _devolver_nao_consumidos() -> None:
            for chave_s, fila_s in slab_filas.items():
                if fila_s:
                    self._devolver_blocos_pool_locked([(chave_s, b) for b in fila_s])
                    fila_s.clear()

        try:
            with ctx_aloc:
                for forma, dtype, elem_size in requisicoes_blocos:
                    chave_b = (forma, dtype)
                    fila = self._pool_blocos_livres.get(chave_b)
                    if fila:
                        bloco = fila.pop()
                        if not fila:
                            self._pool_blocos_livres.pop(chave_b, None)
                        self._blocos_reusados_pool += 1
                        if meta_slab_out is not None:
                            meta_sl = self._bloco_para_meta_slab.get(id(bloco))
                            if meta_sl is not None:
                                meta_slab_out[id(bloco)] = meta_sl
                        adquiridos.append((chave_b, bloco))
                        continue

                    fila_slab = slab_filas.get(chave_b)
                    if fila_slab:
                        bloco = fila_slab.pop()
                        adquiridos.append((chave_b, bloco))
                        continue

                    custo_b = self._custo_bloco_pinned(forma, dtype, elem_size)
                    falt = faltantes_por_chave.get(chave_b, 1)
                    nelem_b = 1
                    for d_f in forma:
                        nelem_b *= int(d_f)
                    bytes_bruto_b = max(1, nelem_b * int(elem_size))
                    cap_lote = max(1, min(max_slab_blocos, max_slab_bytes // bytes_bruto_b))
                    lote_n = min(falt, cap_lote)

                    # Caminho rápido sem `hipHostMalloc`: fatia de slab `uint8` pré-aquecido (startup ou fundo)!
                    if self._slabs_u8_prontos or self._slab_u8_parcial is not None:
                        cap_u8 = max(1, min(max_slab_blocos, self._tamanho_slab_u8 // bytes_bruto_b))
                        lote_u8 = min(falt, cap_u8)
                        if not self._slabs_u8_prontos and self._slab_u8_parcial is not None:
                            sobra_parcial = max(0, int(self._slab_u8_parcial[3]) - int(self._slab_u8_parcial[2]))
                            lote_parcial = sobra_parcial // bytes_bruto_b
                            if lote_parcial > 0:
                                lote_u8 = min(lote_u8, lote_parcial)
                        bytes_lote_u8 = bytes_bruto_b * lote_u8
                        carvado = self._carvar_de_slab_u8_locked(forma, dtype, bytes_lote_u8, lote_u8)
                        if carvado is not None:
                            slab_typed, slab_id, views = carvado
                            consumiu_slab_u8 = True
                            for idx_k, vw in enumerate(views):
                                self._bloco_para_slab[id(vw)] = slab_id
                                if lote_u8 >= 2:
                                    self._bloco_para_meta_slab[id(vw)] = (slab_typed, idx_k)
                                    if meta_slab_out is not None:
                                        meta_slab_out[id(vw)] = (slab_typed, idx_k)
                            faltantes_por_chave[chave_b] = max(0, falt - lote_u8)
                            bloco = views[0]
                            if lote_u8 > 1:
                                slab_filas[chave_b] = list(reversed(views[1:]))
                            adquiridos.append((chave_b, bloco))
                            continue

                    # Fallback direto: garante que o custo REAL do slab (`_bytes_alocados_pinned`, potência de 2)
                    # + reserva dos blocos ainda pendentes respeite `_orcamento_bytes` (A11).
                    cap_direto = max(1, min(max_slab_blocos, (32 * 1024 * 1024) // bytes_bruto_b))
                    lote_n = min(falt, cap_direto)
                    folga_orc = self._orcamento_bytes - self._bytes_pool_alocados
                    demanda_outras = sum(
                        q_f * custo_unit_por_chave.get(ch_f, 0)
                        for ch_f, q_f in faltantes_por_chave.items()
                        if ch_f != chave_b and q_f > 0
                    )
                    while lote_n > 1:
                        custo_sl_cand = _bytes_alocados_pinned(bytes_bruto_b * lote_n)
                        demanda_rest_chave = max(0, falt - lote_n) * custo_b
                        if custo_sl_cand + demanda_rest_chave + demanda_outras <= folga_orc:
                            break
                        lote_n = 1 << ((lote_n - 1).bit_length() - 1) if lote_n > 2 else 1
                    custo_lote = _bytes_alocados_pinned(bytes_bruto_b * lote_n) if lote_n >= 2 else custo_b
                    if lote_n <= 0 or custo_lote > folga_orc:
                        _devolver_nao_consumidos()
                        self._devolver_blocos_pool_locked(adquiridos)
                        return None

                    if lote_n >= 2:
                        slab = self._alocar_host_direto(t, (lote_n,) + forma, dtype, pinned=True)
                        # Mantém a ordem crescente `[0, 1, ..., lote_n - 1]` ao fazer `.pop()` (empilhando invertido).
                        views = [slab[idx_k] for idx_k in range(lote_n)]
                        slab_id = id(slab)
                        self._slabs_pinned[slab_id] = [custo_lote, lote_n]
                        for idx_k, vw in enumerate(views):
                            self._bloco_para_slab[id(vw)] = slab_id
                            self._bloco_para_meta_slab[id(vw)] = (slab, idx_k)
                            if meta_slab_out is not None:
                                meta_slab_out[id(vw)] = (slab, idx_k)
                        self._bytes_pool_alocados += custo_lote
                        faltantes_por_chave[chave_b] = max(0, falt - lote_n)
                        bloco = views[0]
                        if lote_n > 1:
                            slab_filas[chave_b] = list(reversed(views[1:]))
                        adquiridos.append((chave_b, bloco))
                    else:
                        bloco = self._alocar_host_direto(t, forma, dtype, pinned=True)
                        self._bytes_pool_alocados += custo_b
                        faltantes_por_chave[chave_b] = max(0, falt - 1)
                        adquiridos.append((chave_b, bloco))
        except Exception:
            _devolver_nao_consumidos()
            self._devolver_blocos_pool_locked(adquiridos)
            raise
        if consumiu_slab_u8 and self._reserva_slabs_u8_alvo_qtd > 0:
            self._iniciar_ou_acordar_worker_preaquecer_locked()
        return adquiridos

    def _sincronizar_bloco_compartilhado(self, bloco: _BlocoKVCompartilhado) -> None:
        """Sincroniza eventos DMA pendentes (D2H de gravação e eventual H2D de leitura) de um bloco compartilhado.

        @param bloco Instância `_BlocoKVCompartilhado` cujos eventos podem ainda estar em voo.
        @return None
        @llmdoc Garante que a gravação D2H original concluiu antes de qualquer restauração ou reciclagem do bloco.
        """
        ev_c = bloco.evento_copia
        if ev_c is not None:
            ev_c.synchronize()
            bloco.evento_copia = None
        ev_l = bloco.evento_leitura
        if ev_l is not None:
            ev_l.synchronize()
            bloco.evento_leitura = None

    def _liberar_bloco_compartilhado_locked(self, bloco: _BlocoKVCompartilhado) -> None:
        """Decrementa `refcount` de `bloco` e recicla seu buffer quando `refcount == 0` e `leitores_ativos == 0`.

        @param bloco Bloco compartilhado referenciado por uma entrada removida ou em rollback.
        @return None
        @llmdoc Deve ser chamada sob `self._trava`. Se `bloco.leitores_ativos > 0` quando `refcount` chega a zero,
                remove do índice `_blocos_compartilhados` e marca `pendente_liberar=True` adiando a devolução ao
                pool pinned até o último leitor encerrar (A21).
        """
        bloco.refcount = max(0, bloco.refcount - 1)
        if bloco.refcount > 0:
            return
        if self._blocos_compartilhados.get(bloco.chave_conteudo) is bloco:
            del self._blocos_compartilhados[bloco.chave_conteudo]
            self._bytes_usados = max(0, self._bytes_usados - bloco.custo_bytes)
        if bloco.leitores_ativos == 0:
            self._sincronizar_bloco_compartilhado(bloco)
            if bloco.pinned and bloco.tensor is not None:
                self._devolver_blocos_pool_locked([(bloco.chave_pool, bloco.tensor)])
            bloco.tensor = None
            bloco.pendente_liberar = False
        else:
            bloco.pendente_liberar = True

    def _liberar_blocos_entrada_locked(self, entrada: EntradaPrefixoRAM) -> None:
        """Sincroniza eventos DMA da entrada e devolve seus blocos fixos pinados privados ao pool livre (A7/A21).

        @param entrada Entrada já removida do LRU e sem leitores ativos (`leitores_ativos == 0`).
        @return None
        @llmdoc Deve ser chamada sob `self._trava` somente quando `entrada.leitores_ativos == 0`.
        """
        self.sincronizar_entrada(entrada)
        if entrada.pinned and entrada.blocos_fixos_pool:
            self._devolver_blocos_pool_locked(entrada.blocos_fixos_pool)
            entrada.blocos_fixos_pool = []
            entrada.kv_blocos_pool = {}

    def _remover_entrada_id_locked(self, eid: int, *, contar_eviction: bool) -> None:
        """Remove a entrada `eid` de todas as estruturas internas, atualiza `refcount` e recicla blocos (A7/A21).

        @param eid Identificador interno da entrada no `OrderedDict` LRU.
        @param contar_eviction Se `True`, incrementa o contador `self._evictions`.
        @return None
        @llmdoc Blocos KV compartilhados têm seu `refcount` decrementado imediatamente (liberando RAM somente
                quando `refcount == 0` e `leitores_ativos == 0`); blocos privados aguardam `entrada.leitores_ativos == 0`
                para impedir qualquer use-after-recycle concorrente (A21).
        """
        entrada = self._lru.pop(eid)
        entrada.expulsa = True
        bytes_priv = entrada.nbytes if entrada.nbytes_privados is None else entrada.nbytes_privados
        self._bytes_usados = max(0, self._bytes_usados - bytes_priv)
        if entrada.blocos_kv_compartilhados:
            for blk in entrada.blocos_kv_compartilhados:
                self._liberar_bloco_compartilhado_locked(blk)
        if entrada.leitores_ativos == 0:
            self._liberar_blocos_entrada_locked(entrada)

        lista_ids = self._indice.get(entrada.chave)
        if lista_ids is not None:
            try:
                lista_ids.remove(eid)
            except ValueError:
                pass
            if not lista_ids:
                del self._indice[entrada.chave]

        tam = len(entrada.tokens)
        restante = self._contagem_tamanhos.get(tam, 0) - 1
        if restante <= 0:
            self._contagem_tamanhos.pop(tam, None)
        else:
            self._contagem_tamanhos[tam] = restante

        if contar_eviction:
            self._evictions += 1

    def _garantir_espaco_locked(self, bytes_necessarios: int) -> bool:
        """Expulsa entradas LRU até caber `bytes_necessarios` dentro de `self._orcamento_bytes`.

        @param bytes_necessarios Tamanho incremental em bytes do novo snapshot.
        @return `True` se houver orçamento para armazenar o snapshot; `False` se exceder o orçamento total.
        @llmdoc Se `bytes_necessarios > self._orcamento_bytes`, não expulsa entradas válidas existentes.
        """
        if bytes_necessarios > self._orcamento_bytes:
            return False
        while self._lru and (self._bytes_usados + bytes_necessarios > self._orcamento_bytes):
            eid_antigo = next(iter(self._lru))
            self._remover_entrada_id_locked(eid_antigo, contar_eviction=True)
        return (self._bytes_usados + bytes_necessarios) <= self._orcamento_bytes

    def _compactar_kv_fonte(
        self,
        tensor_kv: Any,
        paginas_usadas: Sequence[int] | None,
    ) -> tuple[Any, int]:
        """Seleciona apenas as páginas usadas de `tensor_kv` formando um tensor `[n_pags, ...]`.

        @param tensor_kv Tensor KV fonte (`[total_paginas, ...]` ou já compactado `[n_pags, ...]`).
        @param paginas_usadas Índices físicos das páginas usadas pelo slot, ou `None` se já compactado.
        @return Tupla `(tensor_compacto, n_pags)`.
        @throws ValueError Se algum índice de página estiver fora dos limites de `tensor_kv`.
        @llmdoc Quando `paginas_usadas` é faixa contígua, faz fatiamento zero-copy antes do DMA; caso contrário,
                usa `index_select(0, ...)` para copiar somente as páginas ativas do slot.
        """
        if paginas_usadas is None:
            n_pags = int(tensor_kv.shape[0]) if getattr(tensor_kv, "ndim", 0) >= 1 else 0
            return tensor_kv, n_pags

        pags = [int(p) for p in paginas_usadas]
        n_pags = len(pags)
        total_disp = int(tensor_kv.shape[0])
        for p in pags:
            if p < 0 or p >= total_disp:
                raise ValueError(f"Índice de página fora da faixa [0, {total_disp}): {p}")
        if n_pags == 0:
            return tensor_kv[:0], 0

        # Caminho rápido sem cópia extra quando as páginas são contíguas.
        inicio = pags[0]
        if all(pags[i] == inicio + i for i in range(n_pags)):
            return tensor_kv[inicio : inicio + n_pags], n_pags

        t = self._obter_torch()
        idx_t = t.as_tensor(pags, dtype=t.long, device=tensor_kv.device)
        return tensor_kv.index_select(0, idx_t), n_pags

    def tocar_se_existe(
        self,
        tokens: Sequence[int],
        *,
        pos_prefill_puro_min: int = 0,
        tag_caminho_dedup: str = "",
        exigir_h_alvo: bool = False,
        mv_tokens: memoryview | None = None,
    ) -> bool:
        """Verifica em O(1) se já existe entrada válida para `tokens` e atualiza seu LRU sem copiar buffers.

        @param tokens Sequência exata de IDs de tokens do prefixo.
        @param pos_prefill_puro_min Mínimo `pos_prefill_puro` exigido na entrada existente.
        @param tag_caminho_dedup Tag canônica de prefill esperada (quando não vazia).
        @param exigir_h_alvo Se `True`, exige que a entrada existente tenha `h_alvo_ultimo` não-nulo.
        @param mv_tokens `memoryview` `uint32` (`array('I')`) opcional para hash BLAKE2b zero-copy sem reconstruir `array('q')`.
        @return `True` se a entrada idêntica já existe (e teve seu LRU renovado); `False` caso contrário.
        @llmdoc Evita recópias CPU redundantes de ~117–160 MiB de estados GDN/PLE e varreduras de milhares de blocos KV
                quando múltiplos slots forked de um mesmo prefixo longo (ex.: `B=4 128k` CoW) são despejados com
                checkpoints idênticos já presentes em Tier 2 RAM.
        """
        if self._orcamento_bytes <= 0 or len(tokens) == 0:
            return False
        n_tok = len(tokens)
        mv_valido = (
            mv_tokens is not None
            and isinstance(mv_tokens, memoryview)
            and mv_tokens.format == "I"
            and mv_tokens.ndim == 1
            and mv_tokens.c_contiguous
            and len(mv_tokens) == n_tok
        )
        tokens_tupla: tuple[int, ...] | None = None
        if _chave_prefixo_tokens is _CHAVE_PREFIXO_PADRAO:
            if mv_valido:
                assert mv_tokens is not None
                chave = _hash_mv_u32_para_chave(mv_tokens, n_tok)
            else:
                tokens_tupla, raw_b = _normalizar_tokens_e_bytes(tokens)
                chave = (hashlib.blake2b(raw_b, digest_size=16).digest(), n_tok)
        else:
            tokens_tupla = tuple(int(x) for x in tokens)
            chave = _chave_prefixo_tokens(tokens_tupla)

        tag_req = str(tag_caminho_dedup or "")
        pos_min = max(0, int(pos_prefill_puro_min))
        with self._trava:
            eids = self._indice.get(chave)
            if not eids:
                return False
            for eid in eids:
                ent = self._lru.get(eid)
                if ent is None or ent.expulsa:
                    continue
                if ent.pos_prefill_puro < pos_min:
                    continue
                if tag_req and ent.tag_caminho_dedup != tag_req:
                    continue
                if exigir_h_alvo and ent.h_alvo_ultimo is None:
                    continue
                if len(ent.tokens) != n_tok:
                    continue
                if mv_valido and ent.mv_u32 is not None and len(ent.mv_u32) == n_tok:
                    assert mv_tokens is not None
                    if (
                        ent.mv_u32[0] != mv_tokens[0]
                        or ent.mv_u32[n_tok - 1] != mv_tokens[n_tok - 1]
                        or ent.mv_u32[n_tok >> 1] != mv_tokens[n_tok >> 1]
                    ):
                        continue
                    if ent.mv_u32 == mv_tokens:
                        self._lru.move_to_end(eid)
                        return True
                    continue
                if n_tok > 0 and (
                    ent.tokens[0] != int(tokens[0])
                    or ent.tokens[-1] != int(tokens[-1])
                    or ent.tokens[n_tok >> 1] != int(tokens[n_tok >> 1])
                ):
                    continue
                if tokens_tupla is None:
                    tokens_tupla = tuple(tokens) if isinstance(tokens, list) else tuple(int(x) for x in tokens)
                if ent.tokens == tokens_tupla:
                    self._lru.move_to_end(eid)
                    return True
        return False

    def salvar_slot_assincrono(
        self,
        *,
        tokens: Sequence[int],
        kv_paginas: Mapping[str, Any],
        estados_gdn_ple: Mapping[str, Any],
        h_alvo_ultimo: Any | None = None,
        gdn_write_pos: int = 0,
        num_accepted_prev: int = 1,
        paginas_usadas: Sequence[int] | None = None,
        pos_prefill_puro: int = 0,
        tag_caminho_dedup: str = "",
        registrar_evento_estados: bool = False,
        tag_intra_slot: str = "",
        tag_cow_compartilhado: str = "",
        pos_cow_compartilhado: int = 0,
    ) -> EntradaPrefixoRAM | None:
        """Salva snapshot completo de um slot em RAM (Tier 2) com deduplicação KV por hash/refcount, LRU e DMA.

        @param tokens Sequência exata de IDs de tokens comprometidos do prefixo.
        @param kv_paginas Mapa `{nome: tensor}` das páginas KV (compactado para `0..n_pags-1` via `paginas_usadas`).
        @param estados_gdn_ple Mapa `{nome: tensor}` dos estados recorrentes GDN e PLE do slot.
        @param h_alvo_ultimo Tensor opcional `[1, H]` do último estado oculto do modelo alvo.
        @param gdn_write_pos Posição de escrita no anel da convolução GDN.
        @param num_accepted_prev Quantidade de tokens aceitos no passo anterior (`1..4`).
        @param paginas_usadas Lista opcional dos índices de páginas físicas usadas no pool KV.
        @param pos_prefill_puro Quantidade de tokens iniciais produzidos por prefill puro determinístico na grade
                                canônica de chunks completos (`16.384`, `4.096` preemptivo A6 ou `4.096->16.384`,
                                antes de qualquer corte fora da grade, chunk final curto ou token de decode).
                                Apenas blocos inteiros contidos estritamente em `[0, pos_prefill_puro)` são
                                elegíveis a deduplicação global cross-slot; `0` desabilita a deduplicação global.
        @param tag_caminho_dedup Identificador opcional do caminho canônico determinístico de prefill (incluindo
                                 grade de chunk, bloco WY e limiar esparso) embutido na chave de deduplicação para
                                 impedir mistura entre caminhos numéricos distintos.
        @param registrar_evento_estados Se `True`, registra evento CUDA dedicado ao fim da cópia D2H dos estados.
        @param tag_intra_slot Identificador único por despejo/geração do mesmo slot (`""` desabilitado). Quando
                              informado, blocos cheios fora de `[0, pos_prefill_puro)` são deduplicados apenas
                              dentro desse escopo isolado (100% bit-idênticos entre `ckpt_prompt` e seus
                              `ckpts_multi` lidos das mesmas páginas físicas HBM3), cortando uso de RAM e D2H
                              sem jamais cruzar com outros slots.
        @param tag_cow_compartilhado Identificador único de geração CoW (`""` desabilitado) herdado por filhos de
                                     Fork H2H CoW que compartilham exatamente as mesmas páginas físicas imutáveis em
                                     HBM3 no intervalo `[0, pos_cow_compartilhado)`.
        @param pos_cow_compartilhado Limite em tokens do prefixo CoW fisicamente compartilhado sob
                                     `tag_cow_compartilhado`. Blocos cheios estritamente contidos nesse intervalo
                                     são deduplicados sob namespace isolado `"cow::" + tag_cow_compartilhado`.
        @return `EntradaPrefixoRAM` armazenada ou `None` quando o cache está desabilitado, sem tokens ou excede o
                orçamento total.
        @llmdoc Invariante de grade canônica e escopo intra-slot: todo bloco KV cheio (`bloco_paginas_kv` páginas)
                compartilhado globalmente precisa estar contido estritamente em `[0, pos_prefill_puro)` com a
                mesma `tag_caminho_dedup` (`c16384`, `c4096` ou `c4096_c16384`). Blocos cheios além de
                `pos_prefill_puro` só podem ser deduplicados quando `tag_intra_slot` está preenchido com um
                identificador único da mesma geração/despejo de slot (mesmas páginas físicas imutáveis), sob
                namespace isolado `"intra::" + tag_intra_slot`, mantendo `EntradaPrefixoRAM.pos_prefill_puro`
                restrito ao limite global. Blocos novos e estados recorrentes são copiados via stream dedicada
                com `non_blocking=True` em GPU, preservando `_bytes_pool_alocados <= _orcamento_bytes`.
        """
        if self._orcamento_bytes <= 0:
            return None
        if len(tokens) == 0:
            return None

        bloco_p = self._bloco_paginas_kv
        toks_por_bloco = max(1, bloco_p) * max(1, self._tokens_por_pagina)
        tag_intra = str(tag_intra_slot or "")
        tag_cow = str(tag_cow_compartilhado or "")
        raw_bytes_toks: memoryview | None = None
        meta_alvo: list[tuple[bytes, bytes, Any]] = []
        meta_draft: list[tuple[bytes, bytes, Any]] = []
        usar_caminho_hash_rapido = _chave_prefixo_tokens is _CHAVE_PREFIXO_PADRAO
        if usar_caminho_hash_rapido:
            tokens_tupla, raw_bytes_toks = _normalizar_tokens_e_bytes(tokens)
            n_tok_total = len(tokens_tupla)
            limite_dedup = max(0, min(n_tok_total, int(pos_prefill_puro)))
            limite_cow = max(0, min(n_tok_total, int(pos_cow_compartilhado))) if tag_cow else 0
            limite_meta = n_tok_total if tag_intra else max(limite_dedup, limite_cow)
            chave = (hashlib.blake2b(raw_bytes_toks, digest_size=16).digest(), n_tok_total)
            # Reaproveita em O(1) os digests encadeados já calculados quando todos os blocos cheios coincidem
            # com o último snapshot (caso de multi-checkpoints e de rajadas Fork H2H CoW com sufixo curto diferente,
            # onde apenas a cauda fora de blocos cheios muda — mantendo também identidade `is` nos `bytes` dos blocos!).
            cache_hit_meta = False
            if limite_meta > 0:
                max_b_alvo_need = limite_meta // toks_por_bloco
                max_b_draft_need = max(0, (limite_meta - 1) // toks_por_bloco)
                toks_need_meta = max(
                    max_b_alvo_need * toks_por_bloco,
                    (max_b_draft_need * toks_por_bloco + 1) if max_b_draft_need > 0 else 0,
                )
                if toks_need_meta == 0:
                    cache_hit_meta = True
                else:
                    with self._trava:
                        cache_pref = self._cache_prefixo_hash
                    if (
                        cache_pref is not None
                        and toks_need_meta <= cache_pref[2]
                        and len(cache_pref[1]) >= toks_need_meta * 8
                        and cache_pref[1][: toks_need_meta * 8] == raw_bytes_toks[: toks_need_meta * 8]
                    ):
                        meta_alvo = cache_pref[3][:max_b_alvo_need]
                        meta_draft = cache_pref[4][:max_b_draft_need]
                        cache_hit_meta = True
            if limite_meta > 0 and not cache_hit_meta:
                meta_alvo, meta_draft = _calcular_metadados_blocos_prefixo(
                    tokens_tupla[:limite_meta],
                    bloco_paginas_kv=bloco_p,
                    tokens_por_pagina=self._tokens_por_pagina,
                    _raw_bytes=raw_bytes_toks[: limite_meta * 8],
                    _em_bytes_brutos=True,
                )
                with self._trava:
                    self._cache_prefixo_hash = (
                        tokens_tupla,
                        raw_bytes_toks,
                        limite_meta,
                        meta_alvo,
                        meta_draft,
                    )
        else:
            tokens_tupla = tuple(int(x) for x in tokens)
            n_tok_total = len(tokens_tupla)
            limite_dedup = max(0, min(n_tok_total, int(pos_prefill_puro)))
            limite_cow = max(0, min(n_tok_total, int(pos_cow_compartilhado))) if tag_cow else 0
            limite_meta = n_tok_total if tag_intra else max(limite_dedup, limite_cow)
            chave = _chave_prefixo_tokens(tokens_tupla)
            if limite_meta > 0:
                meta_alvo, meta_draft = _calcular_metadados_blocos_prefixo(
                    tokens_tupla[:limite_meta],
                    bloco_paginas_kv=bloco_p,
                    tokens_por_pagina=self._tokens_por_pagina,
                    _em_bytes_brutos=True,
                )

        todos_fontes: list[Any] = list(kv_paginas.values()) + list(estados_gdn_ple.values())
        if h_alvo_ultimo is not None:
            todos_fontes.append(h_alvo_ultimo)
        usar_dma = self._usar_dma_cuda(todos_fontes)

        pags_norm: list[int] | None = None
        n_p_norm = 0
        min_pag = 0
        max_pag = -1
        inicio_pag_global = 0
        eh_contiguo_global = True
        num_paginas = 0
        if paginas_usadas is not None:
            if isinstance(paginas_usadas, list) and (
                not paginas_usadas or (type(paginas_usadas[0]) is int and type(paginas_usadas[-1]) is int)
            ):
                pags_norm = list(paginas_usadas)
            else:
                pags_norm = [int(p) for p in paginas_usadas]
            n_p_norm = len(pags_norm)
            num_paginas = n_p_norm
            if n_p_norm > 0:
                min_pag = min(pags_norm)
                max_pag = max(pags_norm)
                inicio_pag_global = pags_norm[0]
                eh_contiguo_global = (n_p_norm <= 1) or (
                    min_pag == inicio_pag_global
                    and max_pag == inicio_pag_global + n_p_norm - 1
                    and pags_norm == list(range(inicio_pag_global, inicio_pag_global + n_p_norm))
                )

        bytes_brutos_est_h = 0
        for tensor_est in estados_gdn_ple.values():
            bytes_brutos_est_h += _nbytes_tensor(tensor_est)
        if h_alvo_ultimo is not None:
            bytes_brutos_est_h += _nbytes_tensor(h_alvo_ultimo)

        tag_dedup = str(tag_caminho_dedup or "")
        tag_cow_chave = f"cow::{tag_cow}" if (tag_cow and limite_cow > 0) else ""
        tag_intra_chave = f"intra::{tag_intra}" if tag_intra else ""
        max_dedup_global_alvo = limite_dedup // toks_por_bloco
        max_dedup_global_draft = max(0, (limite_dedup - 1) // toks_por_bloco)
        max_dedup_cow_alvo = limite_cow // toks_por_bloco if tag_cow_chave else 0
        max_dedup_cow_draft = max(0, (limite_cow - 1) // toks_por_bloco) if tag_cow_chave else 0

        # Monta plano de blocos por tensor KV usando somente metadados (shape/dtype/bounds), adiando
        # qualquer slice ou `index_select` GPU para a Fase 2 APENAS sobre blocos não deduplicados!
        # Cada item de `blocos_tensor`: (bi, p_ini, p_fim, qtd, forma_b, dtype, elem_sz, custo_b, chave_dedup, dig_prev, toks_loc)
        plano_kv_meta: list[
            tuple[
                str,
                Any,
                tuple[int, ...],
                int,
                list[tuple[int, int, int, int, tuple[int, ...], Any, int, int, tuple[Any, ...] | None, bytes, tuple[int, ...]]],
            ]
        ] = []
        bytes_logicos_entrada = 0
        for nome, tensor_kv in kv_paginas.items():
            forma_raw = tuple(int(d) for d in tensor_kv.shape)
            if pags_norm is None:
                n_p = forma_raw[0] if len(forma_raw) >= 1 else 0
                if n_p > num_paginas:
                    num_paginas = n_p
                forma_src = forma_raw
            else:
                total_disp = forma_raw[0] if len(forma_raw) >= 1 else 0
                if n_p_norm > 0 and (min_pag < 0 or max_pag >= total_disp):
                    p_err = min_pag if min_pag < 0 else max_pag
                    raise ValueError(f"Índice de página fora da faixa [0, {total_disp}): {p_err}")
                n_p = n_p_norm
                forma_src = (n_p,) + forma_raw[1:]
            elem_sz = int(tensor_kv.element_size()) if hasattr(tensor_kv, "element_size") else 4
            nelem_por_pagina = 1
            for dim_c in forma_src[1:]:
                nelem_por_pagina *= dim_c
            eh_draft = "draft::" in nome
            dt_str_kv = str(tensor_kv.dtype)
            meta_lista = meta_draft if eh_draft else meta_alvo
            max_dedup = len(meta_lista)
            max_dedup_global = max_dedup_global_draft if eh_draft else max_dedup_global_alvo
            max_dedup_cow = max_dedup_cow_draft if eh_draft else max_dedup_cow_alvo
            blocos_tensor: list[tuple[int, int, int, int, tuple[int, ...], Any, int, int, tuple[Any, ...] | None, bytes, Any, tuple[tuple[int, ...], int] | None]] = []
            if n_p > 0:
                if usar_dma or (n_p >= bloco_p and max_dedup > 0):
                    n_blocos = (n_p + bloco_p - 1) // bloco_p
                    forma_cheia = (bloco_p,) + forma_src[1:]
                    custo_cheio = (
                        self._custo_bloco_pinned(forma_cheia, tensor_kv.dtype, elem_sz)
                        if usar_dma
                        else int(bloco_p * elem_sz * nelem_por_pagina)
                    )
                    for bi in range(n_blocos):
                        p_ini = bi * bloco_p
                        p_fim = min(n_p, p_ini + bloco_p)
                        qtd = p_fim - p_ini
                        cauda_fallback_cheia: tuple[tuple[int, ...], int] | None = None
                        if qtd == bloco_p:
                            forma_b = forma_cheia
                            custo_b = custo_cheio
                        else:
                            forma_b = (qtd,) + forma_src[1:]
                            custo_b = (
                                self._custo_bloco_pinned(forma_b, tensor_kv.dtype, elem_sz)
                                if usar_dma
                                else int(qtd * elem_sz * nelem_por_pagina)
                            )
                            if usar_dma:
                                # Decisão exata vs forma_cheia para cauda DMA é resolvida atomicamente sob `self._trava`
                                # na Fase 1 conforme a disponibilidade real de slabs `uint8` / pool livre.
                                cauda_fallback_cheia = (forma_cheia, custo_cheio)
                        if qtd == bloco_p and bi < max_dedup_global and bi < max_dedup:
                            dig_cur, dig_prev, toks_loc = meta_lista[bi]
                            chave_dedup: tuple[Any, ...] | None = (
                                nome,
                                forma_b,
                                dt_str_kv,
                                bi,
                                dig_cur,
                                eh_draft,
                                tag_dedup,
                            )
                        elif qtd == bloco_p and tag_cow_chave and bi < max_dedup_cow and bi < max_dedup:
                            dig_cur, dig_prev, toks_loc = meta_lista[bi]
                            chave_dedup = (
                                nome,
                                forma_b,
                                dt_str_kv,
                                bi,
                                dig_cur,
                                eh_draft,
                                tag_cow_chave,
                            )
                        elif qtd == bloco_p and tag_intra_chave and bi < max_dedup:
                            dig_cur, dig_prev, toks_loc = meta_lista[bi]
                            chave_dedup = (
                                nome,
                                forma_b,
                                dt_str_kv,
                                bi,
                                dig_cur,
                                eh_draft,
                                tag_intra_chave,
                            )
                        else:
                            dig_prev = b""
                            toks_loc = ()
                            chave_dedup = None
                        blocos_tensor.append(
                            (bi, p_ini, p_fim, qtd, forma_b, tensor_kv.dtype, elem_sz, custo_b, chave_dedup, dig_prev, toks_loc, cauda_fallback_cheia)
                        )
                        bytes_logicos_entrada += custo_b
                else:
                    custo_u = int(n_p * nelem_por_pagina * elem_sz)
                    blocos_tensor.append((0, 0, n_p, n_p, forma_src, tensor_kv.dtype, elem_sz, custo_u, None, b"", (), None))
                    bytes_logicos_entrada += custo_u
            plano_kv_meta.append((nome, tensor_kv, forma_src, n_p, blocos_tensor))

        plano_est: list[tuple[str, Any, tuple[int, ...], Any, int, int, bool]] = []
        bytes_priv_est_h = 0
        tem_est_cuda = False
        for nome, src_est in estados_gdn_ple.items():
            forma_e = tuple(int(d) for d in src_est.shape)
            elem_sz = int(src_est.element_size()) if hasattr(src_est, "element_size") else 4
            eh_cuda_e = bool(usar_dma and _eh_tensor_cuda(src_est))
            if eh_cuda_e:
                tem_est_cuda = True
            custo_e = self._custo_bloco_pinned(forma_e, src_est.dtype, elem_sz) if eh_cuda_e else _nbytes_tensor(src_est)
            plano_est.append((nome, src_est, forma_e, src_est.dtype, elem_sz, custo_e, eh_cuda_e))
            bytes_priv_est_h += custo_e

        custo_h = 0
        eh_cuda_h = False
        forma_h: tuple[int, ...] = ()
        elem_sz_h = 4
        if h_alvo_ultimo is not None:
            forma_h = tuple(int(d) for d in h_alvo_ultimo.shape)
            elem_sz_h = int(h_alvo_ultimo.element_size()) if hasattr(h_alvo_ultimo, "element_size") else 4
            eh_cuda_h = bool(usar_dma and _eh_tensor_cuda(h_alvo_ultimo))
            custo_h = self._custo_bloco_pinned(forma_h, h_alvo_ultimo.dtype, elem_sz_h) if eh_cuda_h else _nbytes_tensor(h_alvo_ultimo)
            bytes_priv_est_h += custo_h

        bytes_logicos_entrada += bytes_priv_est_h
        if bytes_logicos_entrada > self._orcamento_bytes:
            return None

        kv_ram: dict[str, Any] = {}
        kv_blocos_pool: dict[str, list[Any]] = {}
        estados_ram: dict[str, Any] = {}
        h_ram: Any | None = None
        evento_copia: Any | None = None
        evento_estados_copia: Any | None = None
        blocos_fixos_privados: list[tuple[tuple[tuple[int, ...], Any], Any]] = []
        blocos_reusados_pin: list[_BlocoKVCompartilhado] = []
        blocos_novos_dedup_info: list[tuple[str, int, tuple[Any, ...], tuple[tuple[int, ...], Any], bytes, tuple[int, ...], Any, int]] = []
        bytes_privados_entrada = bytes_priv_est_h
        bytes_copiados_d2h_reais = bytes_brutos_est_h

        # Fase 1 (sob trava): identifica hits de deduplicação (incrementando `refcount` antes de eviction!),
        # remove eventual duplicata de mesma chave exata, garante espaço incremental e adquire blocos novos.
        decisoes_kv: dict[tuple[str, int], tuple[str, Any]] = {}  # (nome, bi) -> ("reuso", blk) | ("novo", (chave_pool, tensor))
        adquiridos_pinned_todos: list[tuple[tuple[tuple[int, ...], Any], Any]] = []
        # Destinos quentes (reuso/slab pré-aquecido) opcionais para estados já em CPU (evita cold `hipHostMalloc`).
        est_cpu_warm_dst: dict[str, tuple[tuple[tuple[int, ...], Any], Any]] = {}
        h_cpu_warm_dst: tuple[tuple[tuple[int, ...], Any], Any] | None = None
        meta_slab_pinned: dict[int, tuple[Any, int]] = {}
        with self._trava:
            # 1a. Fixa refcount dos blocos compartilhados já existentes antes de remover duplicata ou evictar LRU.
            requisicoes_pinned_novas: list[tuple[tuple[int, ...], Any, int]] = []
            novos_indices_kv: list[tuple[str, int, tuple[Any, ...] | None, tuple[tuple[int, ...], Any], bytes, tuple[int, ...], int]] = []
            bytes_novos_necessarios = bytes_priv_est_h
            bytes_slab_u8_disp = len(self._slabs_u8_prontos) * self._tamanho_slab_u8
            if self._slab_u8_parcial is not None:
                bytes_slab_u8_disp += max(0, int(self._slab_u8_parcial[3]) - int(self._slab_u8_parcial[2]))
            reservas_pool_exato: dict[tuple[tuple[int, ...], Any], int] = {}

            for nome, _tensor_kv, _forma_src, n_p, blocos_tensor in plano_kv_meta:
                for bi, p_ini, p_fim, qtd, forma_b, dt_b, es_b, custo_b, chave_dedup, dig_prev, toks_loc, cauda_fallback_cheia in blocos_tensor:
                    blk_hit: _BlocoKVCompartilhado | None = None
                    if chave_dedup is not None:
                        cand = self._blocos_compartilhados.get(chave_dedup)
                        if cand is not None and cand.pinned == bool(usar_dma) and cand.hash_prev == dig_prev:
                            if isinstance(toks_loc, bytes) and cand.tokens_bloco_raw:
                                if cand.tokens_bloco_raw is toks_loc or cand.tokens_bloco_raw == toks_loc:
                                    blk_hit = cand
                            else:
                                toks_raw_cand = toks_loc if isinstance(toks_loc, bytes) else b""
                                toks_tup_cand = () if isinstance(toks_loc, bytes) else toks_loc
                                if _tokens_bloco_iguais(cand, toks_tup_cand, toks_raw_cand):
                                    blk_hit = cand
                    if blk_hit is not None:
                        blk_hit.refcount += 1
                        blocos_reusados_pin.append(blk_hit)
                        decisoes_kv[(nome, bi)] = ("reuso", blk_hit)
                    else:
                        if usar_dma and cauda_fallback_cheia is not None:
                            chave_ex = (forma_b, dt_b)
                            disp_pool_ex = len(self._pool_blocos_livres.get(chave_ex, ())) - reservas_pool_exato.get(chave_ex, 0)
                            if disp_pool_ex > 0:
                                reservas_pool_exato[chave_ex] = reservas_pool_exato.get(chave_ex, 0) + 1
                            elif (
                                custo_b <= self._tamanho_slab_u8
                                and bytes_slab_u8_disp >= custo_b
                                and (self._bytes_pool_alocados + bytes_novos_necessarios + custo_b) <= self._orcamento_bytes
                            ):
                                bytes_slab_u8_disp -= custo_b
                            else:
                                forma_ch, custo_ch = cauda_fallback_cheia
                                bytes_logicos_entrada += (custo_ch - custo_b)
                                forma_b = forma_ch
                                custo_b = custo_ch
                        elif usar_dma:
                            chave_ch_p = (forma_b, dt_b)
                            disp_pool_ch = len(self._pool_blocos_livres.get(chave_ch_p, ())) - reservas_pool_exato.get(chave_ch_p, 0)
                            if disp_pool_ch > 0:
                                reservas_pool_exato[chave_ch_p] = reservas_pool_exato.get(chave_ch_p, 0) + 1
                            elif bytes_slab_u8_disp >= custo_b:
                                bytes_slab_u8_disp -= custo_b
                        bytes_novos_necessarios += custo_b
                        chave_pool = (forma_b, dt_b)
                        novos_indices_kv.append((nome, bi, chave_dedup, chave_pool, dig_prev, toks_loc, custo_b))
                        if usar_dma:
                            requisicoes_pinned_novas.append((forma_b, dt_b, es_b))
                        if chave_dedup is None:
                            bytes_privados_entrada += custo_b

            # 1b. Remove entrada duplicada com os mesmos tokens (blocos compartilhados seguem vivos via refcount!).
            existentes = list(self._indice.get(chave, ()))
            for eid_exist in existentes:
                if self._lru[eid_exist].tokens == tokens_tupla:
                    self._remover_entrada_id_locked(eid_exist, contar_eviction=False)

            if usar_dma:
                for _nome, _src_est, forma_e, dt_e, es_e, _ce, eh_cuda_e in plano_est:
                    if eh_cuda_e:
                        requisicoes_pinned_novas.append((forma_e, dt_e, es_e))
                if h_alvo_ultimo is not None and eh_cuda_h:
                    requisicoes_pinned_novas.append((forma_h, h_alvo_ultimo.dtype, elem_sz_h))

            def _rollback_fase1_locked() -> None:
                for blk_r in blocos_reusados_pin:
                    self._liberar_bloco_compartilhado_locked(blk_r)
                blocos_reusados_pin.clear()
                if adquiridos_pinned_todos:
                    self._devolver_blocos_pool_locked(adquiridos_pinned_todos)
                    adquiridos_pinned_todos.clear()
                if est_cpu_warm_dst:
                    self._devolver_blocos_pool_locked(list(est_cpu_warm_dst.values()))
                    est_cpu_warm_dst.clear()
                if h_cpu_warm_dst is not None:
                    self._devolver_blocos_pool_locked([h_cpu_warm_dst])

            if bytes_logicos_entrada > self._orcamento_bytes or not self._garantir_espaco_locked(bytes_novos_necessarios):
                _rollback_fase1_locked()
                return None

            if usar_dma and requisicoes_pinned_novas:
                adquiridos = self._adquirir_blocos_pinned_locked(
                    requisicoes_pinned_novas, meta_slab_out=meta_slab_pinned
                )
                if adquiridos is None:
                    _rollback_fase1_locked()
                    return None
                adquiridos_pinned_todos = adquiridos

            # Para estados já em CPU (`ckpt_prompt_estados`, multi-checkpoints `16k`), aproveita blocos quentes
            # já disponíveis em `_pool_blocos_livres` sem jamais disparar `hipHostMalloc` frio na thread crítica.
            if usar_dma:
                for nome_e, _src_est, forma_e, dt_e, _es_e, _ce, eh_cuda_e in plano_est:
                    if eh_cuda_e:
                        continue
                    chave_e = (forma_e, dt_e)
                    fila_e = self._pool_blocos_livres.get(chave_e)
                    if fila_e:
                        bl_e = fila_e.pop()
                        if not fila_e:
                            self._pool_blocos_livres.pop(chave_e, None)
                        self._blocos_reusados_pool += 1
                        est_cpu_warm_dst[nome_e] = (chave_e, bl_e)
                if h_alvo_ultimo is not None and not eh_cuda_h:
                    chave_h_p = (forma_h, h_alvo_ultimo.dtype)
                    fila_h = self._pool_blocos_livres.get(chave_h_p)
                    if fila_h:
                        bl_h = fila_h.pop()
                        if not fila_h:
                            self._pool_blocos_livres.pop(chave_h_p, None)
                        self._blocos_reusados_pool += 1
                        h_cpu_warm_dst = (chave_h_p, bl_h)

        # Fase 2 (fora da trava): copia apenas os blocos novos + estados recorrentes (zero `index_select` e zero D2H
        # em blocos reusados!). Quando `paginas_usadas` é não-contígua, fatia zero-copy para blocos/runs contíguos e
        # dispara `index_select` sob demanda APENAS sobre intervalos não deduplicados e fragmentados.
        stream_copia: Any | None = None
        precisa_stream_gpu = bool(usar_dma and (len(novos_indices_kv) > 0 or tem_est_cuda or eh_cuda_h))
        idx_d2h_por_device: dict[Any, Any] = {}
        runs_d2h_cache: dict[tuple[int, int], list[tuple[int, int, int]]] = {}

        def _copiar_intervalo_kv(
            src_det: Any,
            dst_alvo: Any,
            p_ini: int,
            p_fim: int,
            *,
            non_blocking: bool,
            stream_alvo: Any | None,
        ) -> int:
            qtd = p_fim - p_ini
            if qtd <= 0:
                return 0
            if pags_norm is None:
                fatia = src_det[p_ini:p_fim]
                dst_alvo.copy_(fatia, non_blocking=non_blocking)
                return _nbytes_tensor(fatia)
            if eh_contiguo_global:
                pag_ini = inicio_pag_global + p_ini
                fatia = src_det[pag_ini : pag_ini + qtd]
                dst_alvo.copy_(fatia, non_blocking=non_blocking)
                return _nbytes_tensor(fatia)
            chave_run = (p_ini, p_fim)
            runs = runs_d2h_cache.get(chave_run)
            if runs is None:
                runs = _agrupar_runs_contiguos(pags_norm[p_ini:p_fim])
                runs_d2h_cache[chave_run] = runs
            if len(runs) == 1:
                _off_r, pag_base, qtd_r = runs[0]
                fatia = src_det[pag_base : pag_base + qtd_r]
                dst_alvo.copy_(fatia, non_blocking=non_blocking)
                return _nbytes_tensor(fatia)
            if len(runs) <= _MAX_RUNS_D2H_DIRETO and qtd >= len(runs) * _MIN_MEDIA_RUN_D2H_DIRETO:
                total_b = 0
                for off_r, pag_r, qtd_r in runs:
                    fatia_r = src_det[pag_r : pag_r + qtd_r]
                    dst_alvo[off_r : off_r + qtd_r].copy_(fatia_r, non_blocking=non_blocking)
                    total_b += _nbytes_tensor(fatia_r)
                return total_b
            dev_kv = src_det.device
            idx_total = idx_d2h_por_device.get(dev_kv)
            if idx_total is None:
                t_idx = self._obter_torch()
                idx_total = t_idx.as_tensor(pags_norm, dtype=t_idx.long, device=dev_kv)
                if stream_alvo is not None and _eh_tensor_cuda(idx_total):
                    _registrar_stream_seguro(idx_total, stream_alvo)
                idx_d2h_por_device[dev_kv] = idx_total
            idx_sub = idx_total[p_ini:p_fim]
            fatia = src_det.index_select(0, idx_sub)
            if stream_alvo is not None and _eh_tensor_cuda(fatia):
                _registrar_stream_seguro(fatia, stream_alvo)
            dst_alvo.copy_(fatia, non_blocking=non_blocking)
            return _nbytes_tensor(fatia)

        try:
            if usar_dma:
                t = self._obter_torch()
                n_kv_novos = len(novos_indices_kv)
                pos_est_cuda = n_kv_novos

                if precisa_stream_gpu:
                    stream_copia = self._obter_stream_copia()
                    stream_copia.wait_stream(t.cuda.current_stream())
                    with t.cuda.stream(stream_copia):
                        def _copiar_estados_gpu_locked_stream() -> bool:
                            nonlocal pos_est_cuda, h_ram
                            copiou_est = False
                            for nome, src_est, _fe, _de, _ee, _ce, eh_cuda_e in plano_est:
                                if not eh_cuda_e:
                                    continue
                                chave_pool, dst = adquiridos_pinned_todos[pos_est_cuda]
                                pos_est_cuda += 1
                                dst.copy_(src_est.detach(), non_blocking=True)
                                estados_ram[nome] = dst
                                blocos_fixos_privados.append((chave_pool, dst))
                                copiou_est = True
                            if h_alvo_ultimo is not None and eh_cuda_h:
                                chave_pool, h_ram = adquiridos_pinned_todos[pos_est_cuda]
                                pos_est_cuda += 1
                                h_det = h_alvo_ultimo.detach()
                                _registrar_stream_seguro(h_det, stream_copia)
                                h_ram.copy_(h_det, non_blocking=True)
                                blocos_fixos_privados.append((chave_pool, h_ram))
                                copiou_est = True
                            return copiou_est

                        # 2a. Quando o chamador solicita `registrar_evento_estados=True` (quarentena de páginas QSA),
                        # copia primeiro estados GDN/PLE+h em GPU (~62 MiB) e registra `evento_estados_copia` antes do KV.
                        if registrar_evento_estados:
                            if _copiar_estados_gpu_locked_stream():
                                evento_estados_copia = t.cuda.Event()
                                evento_estados_copia.record(stream_copia)

                        # 2b. Copia blocos KV novos (fundindo até 64 blocos consecutivos do mesmo slab em 1 DMA D2H).
                        # `index_select` só é disparado sob demanda dentro de `_copiar_intervalo_kv` para blocos novos!
                        pos_b = 0
                        for nome, tensor_kv, forma_src, n_p, blocos_tensor in plano_kv_meta:
                            if n_p == 0:
                                kv_ram[nome] = self._alocar_host(forma_src, tensor_kv.dtype, pinned=False)
                                kv_blocos_pool[nome] = []
                                continue
                            lista_bl: list[Any] = []
                            src_det = tensor_kv.detach()
                            tensor_cls = getattr(t, "Tensor", None)
                            src_eh_tensor_real = tensor_cls is not None and isinstance(src_det, tensor_cls)
                            forma_cauda = forma_src[1:]
                            run_slab: Any = None
                            run_idx0 = -1
                            run_cnt = 0
                            run_p_ini = 0
                            run_p_fim = 0

                            def _descarregar_run_slab() -> None:
                                nonlocal run_slab, run_idx0, run_cnt, run_p_ini, run_p_fim, bytes_copiados_d2h_reais
                                if run_cnt <= 0 or run_slab is None:
                                    return
                                dst_run = run_slab[run_idx0 : run_idx0 + run_cnt].reshape(
                                    (run_cnt * bloco_p,) + forma_cauda
                                )
                                bytes_copiados_d2h_reais += _copiar_intervalo_kv(
                                    src_det,
                                    dst_run,
                                    run_p_ini,
                                    run_p_fim,
                                    non_blocking=True,
                                    stream_alvo=stream_copia,
                                )
                                run_slab = None
                                run_idx0 = -1
                                run_cnt = 0

                            for bi, p_ini, p_fim, qtd, _fb, _dt, _es, custo_b, chave_dedup, dig_prev, toks_loc, _cauda_fb in blocos_tensor:
                                dec = decisoes_kv.get((nome, bi))
                                if dec is not None and dec[0] == "reuso":
                                    _descarregar_run_slab()
                                    blk_hit = dec[1]
                                    lista_bl.append(blk_hit.tensor)
                                else:
                                    chave_pool, bloco_dst = adquiridos_pinned_todos[pos_b]
                                    pos_b += 1
                                    info_sl = meta_slab_pinned.get(id(bloco_dst))
                                    pode_fundir = (
                                        src_eh_tensor_real
                                        and info_sl is not None
                                        and qtd == bloco_p
                                        and hasattr(info_sl[0], "reshape")
                                    )
                                    if pode_fundir:
                                        assert info_sl is not None
                                        sl_t, idx_sl = info_sl
                                        if (
                                            run_slab is sl_t
                                            and idx_sl == run_idx0 + run_cnt
                                            and p_ini == run_p_fim
                                        ):
                                            run_cnt += 1
                                            run_p_fim = p_fim
                                        else:
                                            _descarregar_run_slab()
                                            run_slab = sl_t
                                            run_idx0 = idx_sl
                                            run_cnt = 1
                                            run_p_ini = p_ini
                                            run_p_fim = p_fim
                                    else:
                                        _descarregar_run_slab()
                                        bytes_copiados_d2h_reais += _copiar_intervalo_kv(
                                            src_det,
                                            bloco_dst[:qtd],
                                            p_ini,
                                            p_fim,
                                            non_blocking=True,
                                            stream_alvo=stream_copia,
                                        )
                                    lista_bl.append(bloco_dst)
                                    if chave_dedup is not None:
                                        blocos_novos_dedup_info.append(
                                            (nome, bi, chave_dedup, chave_pool, dig_prev, toks_loc, bloco_dst, custo_b)
                                        )
                                    else:
                                        blocos_fixos_privados.append((chave_pool, bloco_dst))
                            _descarregar_run_slab()
                            kv_blocos_pool[nome] = lista_bl
                            kv_ram[nome] = lista_bl[0][:n_p] if len(lista_bl) == 1 else lista_bl

                        if not registrar_evento_estados:
                            _copiar_estados_gpu_locked_stream()

                        evento_copia = t.cuda.Event()
                        evento_copia.record(stream_copia)
                else:
                    # Todos os blocos KV foram 100% deduplicados (zero `index_select`, zero D2H KV, zero stream GPU).
                    for nome, tensor_kv, forma_src, n_p, blocos_tensor in plano_kv_meta:
                        if n_p == 0:
                            kv_ram[nome] = self._alocar_host(forma_src, tensor_kv.dtype, pinned=False)
                            kv_blocos_pool[nome] = []
                            continue
                        lista_bl = [decisoes_kv[(nome, bi)][1].tensor for bi, *_rest in blocos_tensor]
                        kv_blocos_pool[nome] = lista_bl
                        kv_ram[nome] = lista_bl[0][:n_p] if len(lista_bl) == 1 else lista_bl

                # 2d. Copia estados já residentes em CPU fora da stream GPU (em paralelo ao SDMA D2H já disparado!).
                tem_est_ou_h_cpu = any(not eh_cuda_e for *_r, eh_cuda_e in plano_est) or (
                    h_alvo_ultimo is not None and not eh_cuda_h
                )
                if tem_est_ou_h_cpu:
                    inf_mode_cpu = getattr(t, "inference_mode", None)
                    ctx_cpu = inf_mode_cpu(False) if callable(inf_mode_cpu) else contextlib.nullcontext()
                    with ctx_cpu:
                        # Empacota todos os estados CPU sem destino quente em 1 único slab `uint8` contíguo
                        # (elimina ~60 syscalls `mmap` + page faults separados: 7,9 ms -> 2,2 ms!).
                        frios_cpu: list[tuple[str, Any, tuple[int, ...], Any, int]] = []
                        for nome, src_est, forma_e, dt_e, es_e, _ce, eh_cuda_e in plano_est:
                            if eh_cuda_e:
                                continue
                            par_warm = est_cpu_warm_dst.get(nome)
                            if par_warm is not None:
                                chave_pool, dst = par_warm
                                dst.copy_(src_est.detach(), non_blocking=False)
                                estados_ram[nome] = dst
                                blocos_fixos_privados.append((chave_pool, dst))
                            else:
                                frios_cpu.append((nome, src_est, forma_e, dt_e, es_e))

                        if frios_cpu:
                            dtype_u8_cpu = getattr(t, "uint8", None)
                            usou_slab_cpu = False
                            if dtype_u8_cpu is not None and len(frios_cpu) >= 2:
                                meta_frios: list[tuple[str, Any, tuple[int, ...], Any, int, int]] = []
                                off_sl = 0
                                for nome, src_est, forma_e, dt_e, es_e in frios_cpu:
                                    ne_f = 1
                                    for d_f in forma_e:
                                        ne_f *= int(d_f)
                                    nb_f = max(1, ne_f * max(1, int(es_e)))
                                    alinh = (off_sl + 255) & ~255
                                    meta_frios.append((nome, src_est, forma_e, dt_e, alinh, nb_f))
                                    off_sl = alinh + nb_f
                                try:
                                    slab_cpu = self._alocar_host_direto(t, (off_sl,), dtype_u8_cpu, pinned=False)
                                    if hasattr(slab_cpu, "view"):
                                        for nome, src_est, forma_e, dt_e, off_i, nb_i in meta_frios:
                                            dst = slab_cpu[off_i : off_i + nb_i].view(dt_e).reshape(forma_e)
                                            dst.copy_(src_est.detach(), non_blocking=False)
                                            estados_ram[nome] = dst
                                        usou_slab_cpu = True
                                except (RuntimeError, TypeError, AttributeError):
                                    usou_slab_cpu = False
                            if not usou_slab_cpu:
                                for nome, src_est, forma_e, dt_e, _es_e in frios_cpu:
                                    dst = self._alocar_host_direto(t, forma_e, dt_e, pinned=False)
                                    dst.copy_(src_est.detach(), non_blocking=False)
                                    estados_ram[nome] = dst

                        if h_alvo_ultimo is not None and not eh_cuda_h:
                            if h_cpu_warm_dst is not None:
                                chave_pool, h_ram = h_cpu_warm_dst
                                h_ram.copy_(h_alvo_ultimo.detach(), non_blocking=False)
                                blocos_fixos_privados.append((chave_pool, h_ram))
                            else:
                                h_ram = self._alocar_host_direto(t, forma_h, h_alvo_ultimo.dtype, pinned=False)
                                h_ram.copy_(h_alvo_ultimo.detach(), non_blocking=False)
            else:
                for nome, tensor_kv, forma_src, n_p, blocos_tensor in plano_kv_meta:
                    if n_p == 0:
                        kv_ram[nome] = self._alocar_host(forma_src, tensor_kv.dtype, pinned=False)
                        continue
                    src_det = tensor_kv.detach()
                    if len(blocos_tensor) == 1 and blocos_tensor[0][8] is None:
                        # Caminho CPU direto sem deduplicação de blocos (100% compatível com layout legado).
                        dst = self._alocar_host(forma_src, tensor_kv.dtype, pinned=False)
                        bytes_copiados_d2h_reais += _copiar_intervalo_kv(
                            src_det, dst, 0, n_p, non_blocking=False, stream_alvo=None
                        )
                        kv_ram[nome] = dst
                        continue
                    lista_bl_cpu: list[Any] = []
                    for bi, p_ini, p_fim, qtd, forma_b, dt_b, _es, custo_b, chave_dedup, dig_prev, toks_loc, _cauda_fb in blocos_tensor:
                        dec = decisoes_kv.get((nome, bi))
                        if dec is not None and dec[0] == "reuso":
                            blk_hit = dec[1]
                            lista_bl_cpu.append(blk_hit.tensor)
                        else:
                            dst_b = self._alocar_host(forma_b, dt_b, pinned=False)
                            bytes_copiados_d2h_reais += _copiar_intervalo_kv(
                                src_det, dst_b[:qtd], p_ini, p_fim, non_blocking=False, stream_alvo=None
                            )
                            lista_bl_cpu.append(dst_b)
                            if chave_dedup is not None:
                                blocos_novos_dedup_info.append(
                                    (nome, bi, chave_dedup, (forma_b, dt_b), dig_prev, toks_loc, dst_b, custo_b)
                                )
                    kv_blocos_pool[nome] = lista_bl_cpu
                    kv_ram[nome] = lista_bl_cpu[0][:n_p] if len(lista_bl_cpu) == 1 else lista_bl_cpu

                for nome, src_est, forma_e, dt_e, _ee, _ce, _eh_c in plano_est:
                    dst = self._alocar_host(forma_e, dt_e, pinned=False)
                    dst.copy_(src_est.detach(), non_blocking=False)
                    estados_ram[nome] = dst
                if h_alvo_ultimo is not None:
                    h_ram = self._alocar_host(
                        tuple(h_alvo_ultimo.shape), h_alvo_ultimo.dtype, pinned=False
                    )
                    h_ram.copy_(h_alvo_ultimo.detach(), non_blocking=False)
        except Exception:
            if stream_copia is not None:
                try:
                    stream_copia.synchronize()
                except Exception:
                    pass
            with self._trava:
                for blk_r in blocos_reusados_pin:
                    self._liberar_bloco_compartilhado_locked(blk_r)
                devolver_exc = list(adquiridos_pinned_todos) + list(est_cpu_warm_dst.values())
                if h_cpu_warm_dst is not None:
                    devolver_exc.append(h_cpu_warm_dst)
                if devolver_exc:
                    self._devolver_blocos_pool_locked(devolver_exc)
            raise

        # Fase 3 (sob trava): registra novos blocos compartilhados no índice global (resolvendo eventual corrida),
        # contabiliza telemetria de deduplicação e insere a entrada no LRU.
        with self._trava:
            existentes2 = list(self._indice.get(chave, ()))
            for eid_exist in existentes2:
                if self._lru[eid_exist].tokens == tokens_tupla:
                    self._remover_entrada_id_locked(eid_exist, contar_eviction=False)

            kv_num_paginas_por_tensor = {nome: int(n_p) for nome, _tkv, _fsrc, n_p, _blocos in plano_kv_meta}
            blocos_comp_finais: list[_BlocoKVCompartilhado] = list(blocos_reusados_pin)
            novos_blks_inseridos: list[_BlocoKVCompartilhado] = []
            blocos_redundantes_devolver: list[tuple[tuple[tuple[int, ...], Any], Any]] = []
            bytes_novos_comp_final = 0
            dedup_hits_nesta = len(blocos_reusados_pin)
            bytes_econ_nesta = sum(blk.custo_bytes for blk in blocos_reusados_pin)

            for nome, bi, chave_dedup, chave_pool, dig_prev, toks_loc, tensor_b, custo_b in blocos_novos_dedup_info:
                existente_blk = self._blocos_compartilhados.get(chave_dedup)
                toks_raw_n = toks_loc if isinstance(toks_loc, bytes) else b""
                toks_tup_n = () if isinstance(toks_loc, bytes) else toks_loc
                if (
                    existente_blk is not None
                    and existente_blk.pinned == bool(usar_dma)
                    and existente_blk.hash_prev == dig_prev
                    and _tokens_bloco_iguais(existente_blk, toks_tup_n, toks_raw_n)
                ):
                    # Outra thread registrou o mesmo bloco durante nossa cópia: reutiliza e devolve nosso buffer.
                    existente_blk.refcount += 1
                    blocos_comp_finais.append(existente_blk)
                    dedup_hits_nesta += 1
                    bytes_econ_nesta += existente_blk.custo_bytes
                    if nome in kv_blocos_pool and bi < len(kv_blocos_pool[nome]):
                        kv_blocos_pool[nome][bi] = existente_blk.tensor
                        if len(kv_blocos_pool[nome]) == 1:
                            kv_ram[nome] = existente_blk.tensor[: kv_num_paginas_por_tensor[nome]]
                    if usar_dma:
                        blocos_redundantes_devolver.append((chave_pool, tensor_b))
                elif existente_blk is not None:
                    # Colisão artificial de chave com conteúdo distinto: mantém bloco privado sem sobrescrever índice.
                    bytes_privados_entrada += custo_b
                    if usar_dma:
                        blocos_fixos_privados.append((chave_pool, tensor_b))
                else:
                    novo_blk = _BlocoKVCompartilhado(
                        chave_conteudo=chave_dedup,
                        chave_pool=chave_pool,
                        hash_prev=dig_prev,
                        tokens_bloco=toks_tup_n,
                        tensor=tensor_b,
                        custo_bytes=custo_b,
                        pinned=bool(usar_dma),
                        refcount=1,
                        evento_copia=evento_copia,
                        tokens_bloco_raw=toks_raw_n,
                    )
                    novos_blks_inseridos.append(novo_blk)
                    blocos_comp_finais.append(novo_blk)
                    bytes_novos_comp_final += custo_b

            bytes_incrementais_final = bytes_privados_entrada + bytes_novos_comp_final
            if not self._garantir_espaco_locked(bytes_incrementais_final):
                if evento_copia is not None:
                    evento_copia.synchronize()
                for blk_r in blocos_comp_finais:
                    if not any(b is blk_r for b in novos_blks_inseridos):
                        self._liberar_bloco_compartilhado_locked(blk_r)
                if usar_dma:
                    devolver = list(blocos_fixos_privados) + list(blocos_redundantes_devolver)
                    for nb in novos_blks_inseridos:
                        devolver.append((nb.chave_pool, nb.tensor))
                    self._devolver_blocos_pool_locked(devolver)
                return None

            if blocos_redundantes_devolver:
                if evento_copia is not None:
                    evento_copia.synchronize()
                self._devolver_blocos_pool_locked(blocos_redundantes_devolver)

            for novo_blk in novos_blks_inseridos:
                self._blocos_compartilhados[novo_blk.chave_conteudo] = novo_blk

            entrada = EntradaPrefixoRAM(
                chave=chave,
                tokens=tokens_tupla,
                kv_paginas=kv_ram,
                estados_gdn_ple=estados_ram,
                h_alvo_ultimo=h_ram,
                gdn_write_pos=int(gdn_write_pos),
                num_accepted_prev=int(num_accepted_prev),
                num_paginas=int(num_paginas),
                nbytes=int(bytes_logicos_entrada),
                evento_copia=evento_copia,
                evento_estados_copia=evento_estados_copia,
                kv_blocos_pool=kv_blocos_pool,
                kv_num_paginas_por_tensor=kv_num_paginas_por_tensor,
                blocos_fixos_pool=blocos_fixos_privados,
                blocos_kv_compartilhados=blocos_comp_finais,
                nbytes_privados=int(bytes_privados_entrada),
                pinned=bool(usar_dma),
                pos_prefill_puro=limite_dedup,
                tag_caminho_dedup=tag_dedup,
                mv_u32=_criar_mv_u32_entrada(tokens_tupla, raw_bytes_toks),
            )

            self._seq_id += 1
            eid = self._seq_id
            self._lru[eid] = entrada
            self._indice.setdefault(chave, []).append(eid)
            tam = len(tokens_tupla)
            self._contagem_tamanhos[tam] = self._contagem_tamanhos.get(tam, 0) + 1
            self._bytes_usados += bytes_incrementais_final
            self._bytes_transferidos_d2h += bytes_copiados_d2h_reais
            self._dedup_hits += dedup_hits_nesta
            self._bytes_economizados_dedup_total += bytes_econ_nesta

        if usar_dma:
            self._disparar_preaquecimento_se_pronto()
        return entrada

    def buscar_melhor_prefixo(
        self,
        prompt_ids: Sequence[int],
        min_tokens: int = 0,
        contar_miss: bool = True,
    ) -> EntradaPrefixoRAM | None:
        """Busca a entrada em RAM com o maior prefixo comum exato em `(min_tokens, len(prompt_ids))`.

        @param prompt_ids Sequência completa de IDs de tokens do prompt recebido.
        @param min_tokens Limite inferior exclusivo (`0` por padrão); apenas entradas com
                          `min_tokens < len(entrada.tokens) < len(prompt_ids)` são consideradas.
        @param contar_miss Se `True` (padrão), contabiliza em `self._misses` quando não houver acerto;
                           passe `False` em sondagens oportunistas após acerto HBM3 para evitar misses espúrios.
        @return `EntradaPrefixoRAM` com maior `min_tokens < len(entrada.tokens) < len(prompt_ids)` satisfazendo
                `list(entrada.tokens) == list(prompt_ids[:len(entrada.tokens)])`, ou `None` em caso de miss.
        @llmdoc Curto-circuita em O(1) antes de converter `prompt_ids` quando o cache está vazio ou sem prefixos
                em `(min_tokens, len(prompt_ids))`, converte apenas o prefixo `[:max_n]` necessário e calcula
                `blake2b` incremental O(max_n) fora da trava (A13). Dispara de forma não-bloqueante o pré-aquecimento
                de slabs `uint8` em thread de fundo assim que CUDA já estiver inicializada pelo motor.
        """
        self._disparar_preaquecimento_se_pronto()
        tam_prompt = len(prompt_ids)
        piso_tokens = max(0, int(min_tokens))
        with self._trava:
            if self._orcamento_bytes <= 0 or not self._lru or tam_prompt <= piso_tokens + 1:
                if contar_miss:
                    self._misses += 1
                return None
            tamanhos_asc = sorted(tam for tam in self._contagem_tamanhos if piso_tokens < tam < tam_prompt)
            if not tamanhos_asc:
                if contar_miss:
                    self._misses += 1
                return None

        max_n = tamanhos_asc[-1]

        # Passada incremental O(max_n) fora da trava: converte int64 uma única vez via `islice` (sem fatiar
        # `list` nem criar `tuple` intermediária de até 2M tokens sob trava do chamador) e acumula blake2b (A13/A4).
        chaves_por_tam: list[tuple[int, tuple[bytes, int]]] = []
        buf_q: array.array | None = None
        prompt_pref: tuple[int, ...] | None = None
        if _chave_prefixo_tokens is _CHAVE_PREFIXO_PADRAO:
            buf = array.array("q", itertools.islice(prompt_ids, max_n))
            buf_q = buf
            if buf.itemsize == 8:
                if sys.byteorder != "little":
                    buf_le = array.array("q", buf)
                    buf_le.byteswap()
                    raw_bytes = memoryview(buf_le).cast("B")
                else:
                    raw_bytes = memoryview(buf).cast("B")
            else:
                raw_bytes = memoryview(
                    b"".join(int(x).to_bytes(8, byteorder="little", signed=True) for x in buf)
                )
            hasher = hashlib.blake2b(digest_size=16)
            pos_ant = 0
            for n in tamanhos_asc:
                hasher.update(raw_bytes[pos_ant * 8 : n * 8])
                chaves_por_tam.append((n, (hasher.digest(), n)))
                pos_ant = n
        else:
            prompt_pref = tuple(int(x) for x in itertools.islice(prompt_ids, max_n))
            for n in tamanhos_asc:
                chaves_por_tam.append((n, _chave_prefixo_tokens(prompt_pref[:n])))

        with self._trava:
            for n, chave in reversed(chaves_por_tam):
                ids = self._indice.get(chave)
                if not ids:
                    continue
                if buf_q is not None:
                    for eid in ids:
                        entrada = self._lru[eid]
                        if len(entrada.tokens) == n and all(a == b for a, b in zip(entrada.tokens, buf_q)):
                            self._lru.move_to_end(eid)
                            self._hits += 1
                            return entrada
                else:
                    assert prompt_pref is not None
                    prefixo = prompt_pref[:n]
                    for eid in ids:
                        entrada = self._lru[eid]
                        if entrada.tokens == prefixo:
                            self._lru.move_to_end(eid)
                            self._hits += 1
                            return entrada

            if contar_miss:
                self._misses += 1
            return None

    def restaurar_slot_gpu(
        self,
        entrada: EntradaPrefixoRAM,
        *,
        kv_destino: Mapping[str, Any],
        estados_gdn_ple_destino: Mapping[str, Any],
        paginas_destino: Sequence[int] | None = None,
        slot_id: int | None = None,
        h_alvo_destino: Any | None = None,
        sincronizar: bool = True,
    ) -> dict[str, Any]:
        """Restaura um snapshot da RAM (Tier 2) para o slot de destino (HBM3 ou CPU) medindo latência.

        @param entrada Snapshot previamente retornado por `buscar_melhor_prefixo` ou `salvar_slot_assincrono`.
        @param kv_destino Mapa `{nome: tensor}` de destino das páginas KV do pool/slot.
        @param estados_gdn_ple_destino Mapa `{nome: tensor}` de destino dos estados GDN/PLE.
        @param paginas_destino Índices físicos das páginas alocadas ao slot para espalhamento KV, ou `None`.
        @param slot_id Índice do slot no eixo 0 de `estados_gdn_ple_destino`, quando este representar o pool inteiro.
        @param h_alvo_destino Tensor opcional já alocado para receber `h_alvo_ultimo`.
        @param sincronizar Se `True`, aguarda o término da transferência H2D antes de retornar (para medição exata).
        @return Dicionário com `tokens`, `num_tokens`, `num_paginas`, `gdn_write_pos`, `num_accepted_prev`,
                `h_alvo_ultimo`, `restore_ms` e `bytes_transferidos`.
        @throws KeyError Se algum tensor salvo não existir nos mapas de destino.
        @throws ValueError Se `paginas_destino` possuir menos páginas do que `entrada.num_paginas`.
        @llmdoc Garante sincronização prévia de eventual D2H pendente em `entrada`, realiza H2D via `non_blocking=True`
                na stream dedicada quando em CUDA/ROCm e atualiza `ultimo_restore_ms` e `bytes_transferidos_h2d`.
        """
        # Fixa a entrada e todos os seus blocos KV compartilhados como em leitura sob trava ANTES de tocar nos buffers (A21):
        # se ela já foi expulsa entre `buscar_melhor_prefixo` e aqui, falha com `LookupError` sem ler blocos reciclados.
        blocos_comp_fixados: list[_BlocoKVCompartilhado] = []
        with self._trava:
            if entrada.expulsa:
                raise LookupError("Entrada Tier 2 expulsa antes da restauração; trate como miss")
            entrada.leitores_ativos += 1
            if entrada.blocos_kv_compartilhados:
                blocos_comp_fixados = list(entrada.blocos_kv_compartilhados)
                for blk in blocos_comp_fixados:
                    blk.leitores_ativos += 1

        evento_h2d_pendente: Any | None = None
        try:
            # Garante que a gravação D2H original da entrada foi concluída antes de lê-la.
            self.sincronizar_entrada(entrada)

            pags_dst: list[int] | None = None
            if paginas_destino is not None:
                pags_dst = [int(p) for p in paginas_destino]
                if len(pags_dst) < entrada.num_paginas:
                    raise ValueError(
                        f"paginas_destino insuficientes: recebidas {len(pags_dst)}, "
                        f"necessárias {entrada.num_paginas}"
                    )
                pags_dst = pags_dst[: entrada.num_paginas]
                if pags_dst and min(pags_dst) < 0:
                    raise ValueError(f"paginas_destino contém índice negativo: {min(pags_dst)}")

            max_pag_dst = max(pags_dst) if pags_dst else -1
            for nome in entrada.kv_paginas:
                if nome not in kv_destino:
                    raise KeyError(f"Tensor KV de destino ausente na restauração Tier 2: {nome!r}")
                if pags_dst is not None and max_pag_dst >= int(kv_destino[nome].shape[0]):
                    raise ValueError(
                        f"paginas_destino fora dos limites para {nome!r}: "
                        f"max={max_pag_dst} >= shape[0]={kv_destino[nome].shape[0]}"
                    )
            for nome in entrada.estados_gdn_ple:
                if nome not in estados_gdn_ple_destino:
                    raise KeyError(f"Tensor GDN/PLE de destino ausente na restauração Tier 2: {nome!r}")

            destinos_checar: list[Any] = [kv_destino[n] for n in entrada.kv_paginas] + [
                estados_gdn_ple_destino[n] for n in entrada.estados_gdn_ple
            ]
            if h_alvo_destino is not None:
                destinos_checar.append(h_alvo_destino)
            usar_dma = self._usar_dma_cuda(destinos_checar)

            t0 = time.perf_counter()
            bytes_copiados = 0
            h_restaurado: Any | None = None

            def _executar_copias(non_blocking: bool, stream_alvo: Any | None = None) -> Any:
                nonlocal bytes_copiados
                runs_cache: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
                idx_dst_por_device: dict[Any, Any] = {}

                def _restaurar_fatia_kv_em_paginas(
                    dst_kv: Any,
                    fatia_src: Any,
                    p_ini: int,
                    p_fim: int,
                ) -> None:
                    assert pags_dst is not None
                    qtd_f = p_fim - p_ini
                    if qtd_f <= 0:
                        return
                    chave_run = (p_ini, p_fim)
                    runs = runs_cache.get(chave_run)
                    if runs is None:
                        runs = _agrupar_runs_contiguos(pags_dst[p_ini:p_fim])
                        runs_cache[chave_run] = runs
                    if (
                        len(runs) <= _MAX_RUNS_RESTORE_DIRETO
                        or qtd_f >= len(runs) * _MIN_MEDIA_RUN_RESTORE_DIRETO
                        or not hasattr(dst_kv, "index_copy_")
                    ):
                        for off_r, pag_r, qtd_r in runs:
                            dst_kv[pag_r : pag_r + qtd_r].copy_(
                                fatia_src[off_r : off_r + qtd_r],
                                non_blocking=non_blocking,
                            )
                        return
                    dev_dst = dst_kv.device
                    idx_total = idx_dst_por_device.get(dev_dst)
                    if idx_total is None:
                        t_idx = self._obter_torch()
                        idx_total = t_idx.as_tensor(pags_dst, dtype=t_idx.long, device=dev_dst)
                        if stream_alvo is not None and _eh_tensor_cuda(idx_total):
                            _registrar_stream_seguro(idx_total, stream_alvo)
                        idx_dst_por_device[dev_dst] = idx_total
                    idx_sub = idx_total[p_ini:p_fim]
                    if fatia_src.device != dev_dst or fatia_src.dtype != dst_kv.dtype:
                        fatia_gpu = fatia_src.to(
                            device=dev_dst,
                            dtype=dst_kv.dtype,
                            non_blocking=non_blocking,
                        )
                    else:
                        fatia_gpu = fatia_src
                    dst_kv.index_copy_(0, idx_sub, fatia_gpu)

                for nome, src_kv in entrada.kv_paginas.items():
                    dst_kv = kv_destino[nome]
                    blocos_pool = entrada.kv_blocos_pool.get(nome) if entrada.kv_blocos_pool else None
                    if blocos_pool is not None and len(blocos_pool) > 1:
                        # A14: limita ao número real de páginas salvas daquele tensor (nunca copia lixo de `empty`).
                        n_p_tensor = entrada.kv_num_paginas_por_tensor.get(nome)
                        if n_p_tensor is not None:
                            n_p = min(int(entrada.num_paginas), int(n_p_tensor))
                        else:
                            n_p = min(
                                int(entrada.num_paginas),
                                sum(int(b.shape[0]) for b in blocos_pool if getattr(b, "ndim", 0) >= 1),
                            )
                        bloco_p = self._bloco_paginas_kv
                        for bi, bloco_src in enumerate(blocos_pool):
                            p_ini = bi * bloco_p
                            p_fim = min(n_p, p_ini + bloco_p)
                            qtd = p_fim - p_ini
                            if qtd <= 0:
                                break
                            if getattr(bloco_src, "ndim", 0) >= 1:
                                qtd = min(qtd, int(bloco_src.shape[0]))
                                p_fim = p_ini + qtd
                            fatia_src = bloco_src[:qtd]
                            if pags_dst is None:
                                dst_kv[p_ini:p_fim].copy_(fatia_src, non_blocking=non_blocking)
                            else:
                                _restaurar_fatia_kv_em_paginas(dst_kv, fatia_src, p_ini, p_fim)
                            bytes_copiados += _nbytes_tensor(fatia_src)
                    else:
                        n_p = int(src_kv.shape[0]) if getattr(src_kv, "ndim", 0) >= 1 else 0
                        if n_p > 0:
                            if pags_dst is None:
                                alvo = dst_kv[:n_p] if int(dst_kv.shape[0]) > n_p else dst_kv
                                alvo.copy_(src_kv, non_blocking=non_blocking)
                            else:
                                _restaurar_fatia_kv_em_paginas(dst_kv, src_kv, 0, n_p)
                        bytes_copiados += _nbytes_tensor(src_kv)

                for nome, src_est in entrada.estados_gdn_ple.items():
                    dst_raw = estados_gdn_ple_destino[nome]
                    if slot_id is not None:
                        if getattr(dst_raw, "ndim", 0) != getattr(src_est, "ndim", 0) + 1:
                            raise ValueError(
                                f"Dimensão incompatível ao restaurar estado {nome!r} no slot {slot_id}: "
                                f"destino={tuple(dst_raw.shape)}, origem={tuple(src_est.shape)}"
                            )
                        slot_i = int(slot_id)
                        if slot_i < 0 or slot_i >= int(dst_raw.shape[0]):
                            raise ValueError(
                                f"slot_id={slot_i} fora da faixa [0, {int(dst_raw.shape[0])}) para {nome!r}"
                            )
                        dst_est = dst_raw[slot_i]
                    else:
                        if tuple(dst_raw.shape) != tuple(src_est.shape):
                            raise ValueError(
                                f"Forma incompatível ao restaurar estado {nome!r}: "
                                f"destino={tuple(dst_raw.shape)}, origem={tuple(src_est.shape)}"
                            )
                        dst_est = dst_raw
                    dst_est.copy_(src_est, non_blocking=non_blocking)
                    bytes_copiados += _nbytes_tensor(src_est)

                if entrada.h_alvo_ultimo is None:
                    return None
                bytes_copiados += _nbytes_tensor(entrada.h_alvo_ultimo)
                if h_alvo_destino is not None:
                    h_alvo_destino.copy_(entrada.h_alvo_ultimo, non_blocking=non_blocking)
                    return h_alvo_destino

                # Infere dispositivo a partir dos destinos disponíveis e devolve cópia isolada.
                dispositivo = None
                for cand in destinos_checar:
                    if cand is not None and hasattr(cand, "device"):
                        dispositivo = cand.device
                        break
                if dispositivo is not None and str(dispositivo) != "cpu":
                    return entrada.h_alvo_ultimo.to(device=dispositivo, non_blocking=non_blocking)
                return entrada.h_alvo_ultimo.clone()

            if usar_dma:
                t = self._obter_torch()
                stream_copia = self._obter_stream_copia()
                stream_copia.wait_stream(t.cuda.current_stream())
                with t.cuda.stream(stream_copia):
                    h_restaurado = _executar_copias(non_blocking=True, stream_alvo=stream_copia)
                    evento_h2d = t.cuda.Event()
                    evento_h2d.record(stream_copia)
                if sincronizar:
                    evento_h2d.synchronize()
                else:
                    evento_h2d_pendente = evento_h2d
                    t.cuda.current_stream().wait_event(evento_h2d)
            else:
                h_restaurado = _executar_copias(non_blocking=False, stream_alvo=None)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._trava:
                self._ultimo_restore_ms = elapsed_ms
                self._bytes_transferidos_h2d += bytes_copiados

            return {
                "tokens": entrada.tokens,
                "num_tokens": len(entrada.tokens),
                "num_paginas": entrada.num_paginas,
                "gdn_write_pos": entrada.gdn_write_pos,
                "num_accepted_prev": entrada.num_accepted_prev,
                "h_alvo_ultimo": h_restaurado,
                "restore_ms": elapsed_ms,
                "bytes_transferidos": bytes_copiados,
            }
        finally:
            with self._trava:
                if evento_h2d_pendente is not None:
                    entrada.evento_leitura = evento_h2d_pendente
                for blk in blocos_comp_fixados:
                    if evento_h2d_pendente is not None:
                        blk.evento_leitura = evento_h2d_pendente
                    blk.leitores_ativos = max(0, blk.leitores_ativos - 1)
                    if blk.refcount == 0 and blk.leitores_ativos == 0 and blk.pendente_liberar:
                        blk.pendente_liberar = False
                        self._sincronizar_bloco_compartilhado(blk)
                        if blk.pinned and blk.tensor is not None:
                            self._devolver_blocos_pool_locked([(blk.chave_pool, blk.tensor)])
                        blk.tensor = None
                entrada.leitores_ativos = max(0, entrada.leitores_ativos - 1)
                if entrada.expulsa and entrada.leitores_ativos == 0:
                    self._liberar_blocos_entrada_locked(entrada)

    def limpar(self) -> None:
        """Esvazia completamente o cache Tier 2 e descarta o pool interno de blocos pinados livres (A7).

        @return None
        @llmdoc Sincroniza eventos pendentes antes de descartar as entradas, invalida slabs `uint8` pré-aquecidos
                (inclusive eventual alocação em voo via `_geracao_pool`) e limpa `_pool_blocos_livres` preservando
                blocos ainda protegidos por `leitores_ativos > 0` em voo.
        """
        descartou_host = False
        with self._trava:
            self._geracao_pool += 1
            self._cache_prefixo_hash = None
            for eid in list(self._lru.keys()):
                self._remover_entrada_id_locked(eid, contar_eviction=False)
            if self._fechar_slab_u8_parcial_locked() > 0:
                descartou_host = True
            while self._slabs_u8_prontos:
                custo_sl, _sl = self._slabs_u8_prontos.pop()
                self._bytes_pool_alocados = max(0, self._bytes_pool_alocados - custo_sl)
                descartou_host = True
            if self._pool_blocos_livres:
                for fila in self._pool_blocos_livres.values():
                    for bloco in fila:
                        self._descontar_bloco_descartado_locked(bloco)
                self._pool_blocos_livres.clear()
                descartou_host = True
            if descartou_host:
                self._liberar_cache_host_pinned()

    def metricas(self) -> dict[str, Any]:
        """Retorna telemetria completa do cache Tier 2 (incluindo deduplicação KV e slabs pré-aquecidos) para `/api/estado`.

        @return Dicionário com `habilitado`, `orcamento_bytes`, `bytes_usados`, `bytes_pool_pinned`,
                `blocos_reusados_pool`, `blocos_compartilhados`, `blocos_unicos_dedup`, `dedup_hits`,
                `bytes_economizados_dedup`, `bytes_economizados_dedup_total`, `entradas`, `tokens_em_ram`,
                `hits`, `misses`, `evictions`, `ultimo_restore_ms`, `bytes_transferidos_h2d`,
                `bytes_transferidos_d2h`, `slabs_u8_prontos`, `slabs_u8_preaquecidos_total`,
                `slabs_u8_consumidos_total` e `bytes_reserva_slabs_u8`.
        @llmdoc Seguro para leitura concorrente por threads HTTP de monitoramento.
        """
        with self._trava:
            tokens_em_ram = sum(len(e.tokens) for e in self._lru.values())
            blocos_comp = sum(1 for blk in self._blocos_compartilhados.values() if blk.refcount > 1)
            bytes_econ_ativos = sum(
                max(0, blk.refcount - 1) * blk.custo_bytes
                for blk in self._blocos_compartilhados.values()
            )
            bytes_res_u8 = sum(c for c, _ in self._slabs_u8_prontos)
            return {
                "habilitado": self._orcamento_bytes > 0,
                "orcamento_bytes": self._orcamento_bytes,
                "bytes_usados": self._bytes_usados,
                "bytes_pool_pinned": self._bytes_pool_alocados,
                "blocos_reusados_pool": self._blocos_reusados_pool,
                "blocos_compartilhados": blocos_comp,
                "blocos_unicos_dedup": len(self._blocos_compartilhados),
                "dedup_hits": self._dedup_hits,
                "bytes_economizados_dedup": bytes_econ_ativos,
                "bytes_economizados_dedup_total": self._bytes_economizados_dedup_total,
                "entradas": len(self._lru),
                "tokens_em_ram": tokens_em_ram,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "ultimo_restore_ms": round(self._ultimo_restore_ms, 4),
                "bytes_transferidos_h2d": self._bytes_transferidos_h2d,
                "bytes_transferidos_d2h": self._bytes_transferidos_d2h,
                "slabs_u8_prontos": len(self._slabs_u8_prontos),
                "slabs_u8_preaquecidos_total": self._slabs_u8_preaquecidos_total,
                "slabs_u8_consumidos_total": self._slabs_u8_consumidos_total,
                "bytes_reserva_slabs_u8": bytes_res_u8,
            }

    def estatisticas(self) -> dict[str, Any]:
        """Retorna telemetria completa do cache Tier 2 (alias explícito para `metricas()`).

        @return Mesmo dicionário de `metricas()`, incluindo `blocos_compartilhados` e `bytes_economizados_dedup`.
        @llmdoc Mantém compatibilidade com consumidores que consultam `estatisticas()` ou `metricas()`.
        """
        return self.metricas()


class CarregadorShardsParalelo:
    """Carregador paralelo de shards `.safetensors` com trava fina de envio H2D e propagação fail-loud.

    @llmdoc Lê múltiplos shards em paralelo do disco/page-cache nas `max_workers` threads de CPU enquanto
            coordena alocações/cópias para a GPU sob uma trava fina (`secao_gpu()`), com suporte opcional a
            buffer pinned reutilizável (`non_blocking=True`). Qualquer falha cancela pendentes e re-lança a
            exceção original.
    """

    def __init__(
        self,
        max_workers: int | None = None,
        *,
        perfil: PerfilRecursosHost | None = None,
        usar_buffer_pinned: bool = False,
        torch_mod: Any | None = None,
    ) -> None:
        """Inicializa o carregador paralelo de shards.

        @param max_workers Número de threads de leitura paralela (sobrepõe `perfil.threads_carga_pesos`).
        @param perfil Perfil de recursos do host (detectado automaticamente se `max_workers` e `perfil` forem `None`).
        @param usar_buffer_pinned Se `True`, reutiliza um buffer staging pinned em cópias `copiar_h2d_seguro`.
        @param torch_mod Módulo `torch` opcional para injeção em testes.
        @return None
        @throws ValueError Se `max_workers < 1`.
        @llmdoc Mantém trava fina `self._trava_gpu` exclusiva para operações de alocação/H2D na GPU.
        """
        if max_workers is not None:
            if int(max_workers) < 1:
                raise ValueError(f"max_workers deve ser >= 1: {max_workers!r}")
            workers = int(max_workers)
        elif perfil is not None:
            workers = int(perfil.threads_carga_pesos)
        else:
            workers = PerfilRecursosHost.detectar().threads_carga_pesos

        self.max_workers = max(1, workers)
        self._usar_buffer_pinned = bool(usar_buffer_pinned)
        self._torch = torch_mod
        self._trava_gpu = threading.RLock()
        self._buffer_pinned_u8: Any | None = None
        self._evento_staging: Any | None = None
        self._trava_metricas = threading.Lock()
        self._shards_carregados = 0
        self._falhas = 0
        self._ultimo_tempo_s = 0.0

    @contextmanager
    def secao_gpu(self) -> Iterator[None]:
        """Context manager que adquire a trava fina de alocação/H2D na GPU.

        @return Iterador de contexto sincronizado.
        @llmdoc Permite que callbacks de leitura paralela realizem E/S em disco livremente e serializem apenas o
                trecho curto de cópia/registro na GPU.
        """
        with self._trava_gpu:
            yield

    def copiar_h2d_seguro(
        self,
        tensor_cpu: Any,
        destino: Any,
        *,
        non_blocking: bool = True,
    ) -> Any:
        """Copia `tensor_cpu` para `destino` sob trava fina GPU, usando buffer pinned reutilizável quando ativo.

        @param tensor_cpu Tensor fonte na CPU.
        @param destino Tensor destino (HBM3 GPU ou CPU).
        @param non_blocking Habilita DMA assíncrono quando `destino` residir em GPU e origem estiver pinada.
        @return O próprio tensor `destino`.
        @llmdoc Se `usar_buffer_pinned=True` e `destino.is_cuda`, reutiliza um único buffer byte pinned crescendo
                apenas sob demanda para acelerar H2D sem fragmentar memória travada do host.
        """
        with self._trava_gpu:
            eh_gpu = _eh_tensor_cuda(destino)
            if eh_gpu and self._usar_buffer_pinned and not bool(getattr(tensor_cpu, "is_pinned", lambda: False)()):
                t = self._torch
                if t is None:
                    import torch as _torch

                    self._torch = _torch
                    t = _torch
                src_cont = tensor_cpu.contiguous()
                nbytes = _nbytes_tensor(src_cont)
                # Aguarda eventual transferência DMA anterior do staging antes de sobrescrevê-lo (A6).
                if self._evento_staging is not None:
                    self._evento_staging.synchronize()
                    self._evento_staging = None
                if self._buffer_pinned_u8 is None or int(self._buffer_pinned_u8.numel()) < nbytes:
                    self._buffer_pinned_u8 = t.empty(nbytes, dtype=t.uint8, device="cpu", pin_memory=True)
                vista_u8 = self._buffer_pinned_u8[:nbytes]
                vista_u8.copy_(src_cont.view(t.uint8).reshape(-1), non_blocking=False)
                vista_tipada = vista_u8.view(src_cont.dtype).reshape(src_cont.shape)
                destino.copy_(vista_tipada, non_blocking=bool(non_blocking))
                if non_blocking and getattr(t, "cuda", None) is not None and t.cuda.is_available():
                    ev = t.cuda.Event()
                    ev.record(t.cuda.current_stream())
                    self._evento_staging = ev
                return destino

            destino.copy_(tensor_cpu, non_blocking=bool(non_blocking and eh_gpu))
            return destino

    def carregar_shards(
        self,
        shards: Sequence[Any],
        processar_shard: Callable[[int, Any], Any],
        *,
        callback_progresso: Callable[[int, int, float], None] | None = None,
    ) -> list[Any]:
        """Executa `processar_shard(idx, shard)` em paralelo preservando ordem de retorno e fail-loud estrito.

        @param shards Sequência de caminhos ou descritores de shards `.safetensors`.
        @param processar_shard Callback `(idx, shard) -> resultado` executado nas threads de carga.
        @param callback_progresso Callback opcional `(concluidos, total, tempo_s)` chamado a cada shard concluído.
        @return Lista com os resultados na ordem exata de `shards`.
        @throws BaseException Re-lança imediatamente a exceção original do primeiro shard que falhar.
        @llmdoc Cancela futuros pendentes e sinaliza aborto cooperativo assim que qualquer worker levantar exceção.
        """
        total = len(shards)
        if total == 0:
            return []

        t0 = time.monotonic()
        resultados: list[Any] = [None] * total
        cancelado = threading.Event()
        concluidos = 0

        def _executar_um(idx: int, item: Any) -> tuple[int, Any]:
            if cancelado.is_set():
                return idx, None
            res = processar_shard(idx, item)
            return idx, res

        workers = min(self.max_workers, total)
        pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="mk-shard",
        )
        futuros: dict[concurrent.futures.Future[tuple[int, Any]], int] = {}
        try:
            for idx, item in enumerate(shards):
                fut = pool.submit(_executar_um, idx, item)
                futuros[fut] = idx

            for fut in concurrent.futures.as_completed(futuros):
                try:
                    idx_ok, valor = fut.result()
                except BaseException:
                    cancelado.set()
                    for pendente in futuros:
                        if not pendente.done():
                            pendente.cancel()
                    with self._trava_metricas:
                        self._falhas += 1
                    raise

                resultados[idx_ok] = valor
                concluidos += 1
                if callback_progresso is not None:
                    callback_progresso(concluidos, total, time.monotonic() - t0)
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

        decorrido = time.monotonic() - t0
        with self._trava_metricas:
            self._shards_carregados += total
            self._ultimo_tempo_s = decorrido
        return resultados

    def ler_e_despachar_shards(
        self,
        shards: Sequence[Any],
        ler_shard: Callable[[int, Any], Any],
        despachar_gpu: Callable[[int, Any, Any], Any],
        *,
        callback_progresso: Callable[[int, int, float], None] | None = None,
    ) -> list[Any]:
        """Pipeline de dois estágios: leitura paralela em CPU/RAM + despacho serializado sob `secao_gpu()`.

        @param shards Sequência de shards `.safetensors`.
        @param ler_shard Callback paralelo `(idx, shard) -> dados_cpu` para leitura de disco/page-cache.
        @param despachar_gpu Callback `(idx, shard, dados_cpu) -> resultado` executado sob trava fina GPU.
        @param callback_progresso Callback opcional `(concluidos, total, tempo_s)`.
        @return Lista de resultados de `despachar_gpu` na ordem exata de `shards`.
        @throws BaseException Re-lança a exceção original caso leitura ou despacho falhe.
        @llmdoc Maximiza sobreposição entre E/S de disco em N threads e transferências H2D coordenadas na GPU.
        """

        def _processar(idx: int, shard: Any) -> Any:
            dados_cpu = ler_shard(idx, shard)
            with self._trava_gpu:
                return despachar_gpu(idx, shard, dados_cpu)

        return self.carregar_shards(shards, _processar, callback_progresso=callback_progresso)

    def metricas(self) -> dict[str, Any]:
        """Retorna métricas operacionais do carregador paralelo de shards.

        @return Dicionário com `max_workers`, `shards_carregados`, `falhas`, `ultimo_tempo_s` e `usar_buffer_pinned`.
        @llmdoc Usado na telemetria de inicialização e `/api/estado`.
        """
        with self._trava_metricas:
            return {
                "max_workers": self.max_workers,
                "shards_carregados": self._shards_carregados,
                "falhas": self._falhas,
                "ultimo_tempo_s": round(self._ultimo_tempo_s, 4),
                "usar_buffer_pinned": self._usar_buffer_pinned,
            }


def dividir_texto_em_blocos_seguros(
    texto: str,
    tamanho_bloco_bytes: int = TAMANHO_BLOCO_TEXTO_PADRAO_BYTES,
) -> list[str]:
    """Divide um texto longo em blocos alinhados a quebras de linha dupla, simples ou espaços seguros.

    @param texto Texto completo a segmentar.
    @param tamanho_bloco_bytes Tamanho alvo aproximado de cada bloco em bytes UTF-8 (`>= 64`).
    @return Lista de trechos não vazios cuja concatenação `"".join(blocos)` reproduz `texto` exatamente.
    @throws ValueError Se `tamanho_bloco_bytes < 64`.
    @llmdoc Busca o ponto de corte preferindo `\\n\\n`, depois `\\n`, depois espaço/tabulação, garantindo zero perda
            de caracteres e preservando fronteiras léxicas naturais.
    """
    if tamanho_bloco_bytes < 64:
        raise ValueError(f"tamanho_bloco_bytes deve ser >= 64: {tamanho_bloco_bytes!r}")
    if not texto:
        return []
    if len(texto.encode("utf-8")) <= tamanho_bloco_bytes:
        return [texto]

    # Estima passo em caracteres proporcional à densidade UTF-8 do texto.
    total_chars = len(texto)
    total_bytes = len(texto.encode("utf-8"))
    fator_bytes_char = max(1.0, total_bytes / max(1, total_chars))
    passo_chars = max(32, int(tamanho_bloco_bytes / fator_bytes_char))
    janela_min = max(16, passo_chars // 2)

    blocos: list[str] = []
    pos = 0
    while pos < total_chars:
        fim_alvo = min(total_chars, pos + passo_chars)
        if fim_alvo >= total_chars:
            blocos.append(texto[pos:])
            break

        # Ajusta se o trecho em UTF-8 ultrapassar muito o alvo (caracteres multibyte).
        while fim_alvo > pos + 16 and len(texto[pos:fim_alvo].encode("utf-8")) > int(tamanho_bloco_bytes * 1.25):
            fim_alvo = pos + max(16, (fim_alvo - pos) * 3 // 4)

        limite_busca_ini = min(fim_alvo, pos + janela_min)
        corte = -1

        # 1. Quebra de linha dupla (\n\n) — inclui o separador no bloco anterior.
        idx_nn = texto.rfind("\n\n", limite_busca_ini, fim_alvo)
        if idx_nn >= pos:
            corte = idx_nn + 2

        # 2. Quebra de linha simples (\n).
        if corte < 0:
            idx_n = texto.rfind("\n", limite_busca_ini, fim_alvo)
            if idx_n >= pos:
                corte = idx_n + 1

        # 3. Espaço ou tabulação.
        if corte < 0:
            idx_sp = max(
                texto.rfind(" ", limite_busca_ini, fim_alvo),
                texto.rfind("\t", limite_busca_ini, fim_alvo),
            )
            if idx_sp >= pos:
                corte = idx_sp + 1

        # 4. Fallback seguro caso o trecho seja um único bloco contínuo sem separadores.
        if corte <= pos:
            corte = fim_alvo

        blocos.append(texto[pos:corte])
        pos = corte

    return blocos


def _codificar_trecho_tokenizador(
    tokenizador: Any,
    texto: str,
    *,
    add_special_tokens: bool,
) -> list[int]:
    """Executa a codificação de um trecho aceitando tokenizadores HuggingFace ou callables simples.

    @param tokenizador Objeto com `.encode(...)` ou callable `(texto) -> list[int] | dict`.
    @param texto Trecho textual a tokenizar.
    @param add_special_tokens Flag repassada a `.encode()` quando suportada.
    @return Lista de IDs inteiros de tokens.
    @throws TypeError Se o tokenizador não expuser `.encode` nem for invocável.
    @llmdoc Uniformiza testes unitários com tokenizadores leves e tokenizadores reais `transformers`/`tokenizers`.
    """
    if hasattr(tokenizador, "encode") and callable(tokenizador.encode):
        try:
            saida = tokenizador.encode(texto, add_special_tokens=add_special_tokens)
        except TypeError:
            saida = tokenizador.encode(texto)
    elif callable(tokenizador):
        try:
            saida = tokenizador(texto, add_special_tokens=add_special_tokens)
        except TypeError:
            saida = tokenizador(texto)
    else:
        raise TypeError(f"Tokenizador incompatível (sem método .encode nem callable): {type(tokenizador)!r}")

    if isinstance(saida, Mapping) and "input_ids" in saida:
        saida = saida["input_ids"]
    return [int(x) for x in saida]


class PoolPreprocessamentoCPU:
    """Pool dedicado de CPU para tokenização e `chat_template` fora da thread do escalonador GPU.

    @llmdoc Dimensionado dinamicamente por `perfil.threads_tokenizacao`. Evita que prompts extensos (16k–262k)
            ou aplicação de templates bloqueiem o loop de continuous batching da GPU.
    """

    LIMIAR_TEXTO_LONGO_BYTES = LIMIAR_TEXTO_LONGO_PADRAO_BYTES

    def __init__(
        self,
        max_workers: int | None = None,
        *,
        perfil: PerfilRecursosHost | None = None,
        limiar_texto_longo_bytes: int = LIMIAR_TEXTO_LONGO_PADRAO_BYTES,
    ) -> None:
        """Inicializa o `ThreadPoolExecutor` dedicado ao pré-processamento textual.

        @param max_workers Número de threads de tokenização (sobrepõe `perfil.threads_tokenizacao`).
        @param perfil Perfil dinâmico do host (detectado automaticamente se omitido junto com `max_workers`).
        @param limiar_texto_longo_bytes Limiar em bytes acima do qual `dividir_seguro=True` segmenta o texto.
        @return None
        @throws ValueError Se `max_workers < 1` ou `limiar_texto_longo_bytes < 64`.
        @llmdoc Suporta uso como context manager (`with PoolPreprocessamentoCPU(...) as pool:`).
        """
        if max_workers is not None:
            if int(max_workers) < 1:
                raise ValueError(f"max_workers deve ser >= 1: {max_workers!r}")
            workers = int(max_workers)
        elif perfil is not None:
            workers = int(perfil.threads_tokenizacao)
        else:
            workers = PerfilRecursosHost.detectar().threads_tokenizacao

        if limiar_texto_longo_bytes < 64:
            raise ValueError(
                f"limiar_texto_longo_bytes deve ser >= 64: {limiar_texto_longo_bytes!r}"
            )

        self.max_workers = max(1, workers)
        self.limiar_texto_longo_bytes = int(limiar_texto_longo_bytes)
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix="mk-tok",
        )
        self._trava = threading.Lock()
        self._fechado = False
        self._tarefas_submetidas = 0
        self._tarefas_concluidas = 0
        self._textos_longos_divididos = 0
        self._fallbacks_fronteira_bpe = 0
        self._ultimo_tempo_ms = 0.0

    def __enter__(self) -> PoolPreprocessamentoCPU:
        """Permite uso em bloco `with` garantindo `fechar()` ao sair.

        @return A própria instância de `PoolPreprocessamentoCPU`.
        """
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Encerra o pool de forma limpa ao sair do bloco `with`.

        @param exc_type Tipo da exceção, se houver.
        @param exc Instância da exceção, se houver.
        @param tb Traceback, se houver.
        @return None
        """
        self.fechar(wait=True)

    def tokenizar_async(
        self,
        fn_tokenizar: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> concurrent.futures.Future[Any]:
        """Submete uma função arbitrária de tokenização ou `chat_template` ao pool CPU.

        @param fn_tokenizar Função a executar fora da thread principal/GPU.
        @param args Argumentos posicionais repassados a `fn_tokenizar`.
        @param kwargs Argumentos nomeados repassados a `fn_tokenizar`.
        @return `concurrent.futures.Future` com o resultado da execução.
        @throws RuntimeError Se o pool já tiver sido fechado via `fechar()`.
        @llmdoc Não bloqueia o chamador e contabiliza tempo e conclusões para telemetria.
        """
        with self._trava:
            if self._fechado:
                raise RuntimeError("PoolPreprocessamentoCPU já foi fechado.")
            self._tarefas_submetidas += 1

        def _envolver() -> Any:
            t0 = time.perf_counter()
            try:
                return fn_tokenizar(*args, **kwargs)
            finally:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                with self._trava:
                    self._tarefas_concluidas += 1
                    self._ultimo_tempo_ms = dt_ms

        return self._pool.submit(_envolver)

    def aplicar_template_async(
        self,
        tokenizador: Any,
        mensagens: Any,
        **kwargs: Any,
    ) -> concurrent.futures.Future[Any]:
        """Executa `tokenizador.apply_chat_template(mensagens, **kwargs)` no pool CPU.

        @param tokenizador Tokenizador com método `apply_chat_template`.
        @param mensagens Lista de mensagens no formato chat.
        @param kwargs Parâmetros extras encaminhados para `apply_chat_template`.
        @return `Future` com o texto formatado ou IDs retornados pelo template.
        @throws RuntimeError Se o pool estiver fechado.
        @llmdoc Mantém a montagem de prompts multi-turno fora do loop da GPU.
        """
        return self.tokenizar_async(tokenizador.apply_chat_template, mensagens, **kwargs)

    @staticmethod
    def _fronteiras_bpe_invariantes(
        tokenizador: Any,
        blocos: Sequence[str],
        *,
        janela_chars: int = 64,
    ) -> bool:
        """Verifica se cortar `blocos` nas fronteiras produz exatamente os mesmos IDs BPE do texto inteiro (A8).

        @param tokenizador Tokenizador com `.encode(...)` ou callable compatível.
        @param blocos Sequência de `>= 2` blocos contíguos do texto original.
        @param janela_chars Largura da janela de contexto (em caracteres) testada de cada lado da fronteira.
        @return `True` somente se todas as fronteiras preservarem `encode(cauda) + encode(cabeca) == encode(cauda + cabeca)`.
        @llmdoc Garante paridade exata de IDs BPE (`δ = 0`) quando `dividir_seguro=True`, detectando merges BPE
                entre espaços, quebras de linha ou palavras divididas para recuar à codificação em passada única.
        """
        for i in range(len(blocos) - 1):
            cauda = blocos[i][-janela_chars:]
            cabeca = blocos[i + 1][:janela_chars]
            if not cauda or not cabeca:
                continue
            ids_sep = _codificar_trecho_tokenizador(tokenizador, cauda, add_special_tokens=False)
            ids_sep.extend(_codificar_trecho_tokenizador(tokenizador, cabeca, add_special_tokens=False))
            ids_junto = _codificar_trecho_tokenizador(tokenizador, cauda + cabeca, add_special_tokens=False)
            if ids_sep != ids_junto:
                return False
        return True

    def tokenizar_texto_longo(
        self,
        tokenizador: Any,
        texto: str,
        *,
        dividir_seguro: bool = False,
        tamanho_bloco_bytes: int = TAMANHO_BLOCO_TEXTO_PADRAO_BYTES,
        add_special_tokens: bool = False,
        retornar_future: bool = False,
    ) -> list[int] | concurrent.futures.Future[list[int]]:
        """Tokeniza textos grandes (`> 64 KiB`) fora do loop GPU, com divisão paralela segura com guarda BPE `δ = 0`.

        @param tokenizador Tokenizador com `.encode(...)` ou callable compatível.
        @param texto Texto de entrada.
        @param dividir_seguro Se `True` e o texto ultrapassar `limiar_texto_longo_bytes`, divide em blocos alinhados
                              em `\\n\\n` / `\\n` / espaços e verifica invariância BPE em cada fronteira (`64` chars de
                              cada lado); se qualquer fronteira fundir/alterar IDs BPE, recua automaticamente para
                              codificação em passada única no pool CPU garantindo paridade exata (`δ = 0`, A8).
        @param tamanho_bloco_bytes Tamanho alvo de cada bloco em bytes quando `dividir_seguro=True`.
        @param add_special_tokens Flag repassada ao tokenizador (aplicada só ao 1º bloco quando dividido).
        @param retornar_future Se `True`, retorna um `Future[list[int]]` não-bloqueante em vez de aguardar.
        @return Lista de token IDs (`list[int]`) ou `Future[list[int]]` quando `retornar_future=True`.
        @throws RuntimeError Se o pool já estiver fechado.
        @llmdoc Quando `dividir_seguro=True` e `retornar_future=True`, combina os sub-futuros por callback
                (`add_done_callback`), garantindo ausência total de deadlock mesmo com `max_workers == 1`.
        """
        if not texto:
            if retornar_future:
                fut_vazio: concurrent.futures.Future[list[int]] = concurrent.futures.Future()
                fut_vazio.set_result([])
                return fut_vazio
            return []

        usar_divisao = (
            bool(dividir_seguro)
            and len(texto.encode("utf-8")) > self.limiar_texto_longo_bytes
        )
        if not usar_divisao:
            fut = self.tokenizar_async(
                _codificar_trecho_tokenizador,
                tokenizador,
                texto,
                add_special_tokens=add_special_tokens,
            )
            return fut if retornar_future else fut.result()

        blocos = dividir_texto_em_blocos_seguros(texto, tamanho_bloco_bytes=tamanho_bloco_bytes)
        if len(blocos) <= 1 or not self._fronteiras_bpe_invariantes(tokenizador, blocos):
            if len(blocos) > 1:
                with self._trava:
                    self._fallbacks_fronteira_bpe += 1
            fut = self.tokenizar_async(
                _codificar_trecho_tokenizador,
                tokenizador,
                texto,
                add_special_tokens=add_special_tokens,
            )
            return fut if retornar_future else fut.result()

        with self._trava:
            if self._fechado:
                raise RuntimeError("PoolPreprocessamentoCPU já foi fechado.")
            self._textos_longos_divididos += 1

        sub_futuros = [
            self.tokenizar_async(
                _codificar_trecho_tokenizador,
                tokenizador,
                bloco,
                add_special_tokens=(add_special_tokens if i == 0 else False),
            )
            for i, bloco in enumerate(blocos)
        ]

        if not retornar_future:
            saida: list[int] = []
            for sf in sub_futuros:
                saida.extend(sf.result())
            return saida

        # Agrega os sub-futuros via callback sem ocupar nenhuma thread do pool (zero deadlock).
        fut_agregado: concurrent.futures.Future[list[int]] = concurrent.futures.Future()
        estado_agreg = {"restantes": len(sub_futuros), "falhou": False}
        partes: list[list[int] | None] = [None] * len(sub_futuros)
        trava_agreg = threading.Lock()

        def _ao_concluir(indice: int, f_sub: concurrent.futures.Future[list[int]]) -> None:
            with trava_agreg:
                if estado_agreg["falhou"]:
                    return
                exc = f_sub.exception()
                if exc is not None:
                    estado_agreg["falhou"] = True
                    fut_agregado.set_exception(exc)
                    return
                partes[indice] = f_sub.result()
                estado_agreg["restantes"] -= 1
                if estado_agreg["restantes"] == 0:
                    combinado: list[int] = []
                    for parte in partes:
                        if parte:
                            combinado.extend(parte)
                    fut_agregado.set_result(combinado)

        for idx_b, sf in enumerate(sub_futuros):
            sf.add_done_callback(lambda f_done, i=idx_b: _ao_concluir(i, f_done))

        return fut_agregado

    def fechar(self, wait: bool = True) -> None:
        """Encerra o pool de pré-processamento de forma idempotente e limpa.

        @param wait Se `True`, aguarda a conclusão das tarefas em andamento.
        @return None
        @llmdoc Chamadas repetidas a `fechar()` são seguras e não geram exceção.
        """
        with self._trava:
            if self._fechado:
                return
            self._fechado = True
        self._pool.shutdown(wait=wait)

    def metricas(self) -> dict[str, Any]:
        """Retorna telemetria atual do pool de pré-processamento CPU.

        @return Dicionário com `max_workers`, `fechado`, `tarefas_submetidas`, `tarefas_concluidas`,
                `textos_longos_divididos` e `ultimo_tempo_ms`.
        @llmdoc Compatível com serialização JSON em `/api/estado`.
        """
        with self._trava:
            return {
                "max_workers": self.max_workers,
                "fechado": self._fechado,
                "tarefas_submetidas": self._tarefas_submetidas,
                "tarefas_concluidas": self._tarefas_concluidas,
                "textos_longos_divididos": self._textos_longos_divididos,
                "fallbacks_fronteira_bpe": self._fallbacks_fronteira_bpe,
                "ultimo_tempo_ms": round(self._ultimo_tempo_ms, 4),
            }


def _carregar_lib_lookup_compartilhado(caminho_so: str | Path | None) -> Any | None:
    """Tenta carregar `spec_arvore_mi300.so` e validar os símbolos C `mk_lookup_compartilhado_*`.

    @param caminho_so Caminho da biblioteca compartilhada ou `None`.
    @return Instância `ctypes.CDLL` configurada com `argtypes`/`restype`, ou `None` quando indisponível.
    @llmdoc Exige todos os símbolos essenciais (`criar`, `destruir`, `registrar`, `consultar_k`,
            `consultar_multi_ramo`) antes de habilitar o backend nativo; na ausência, retorna `None` para fallback
            puro Python O(1).
    """
    if caminho_so is None:
        return None
    arq = Path(caminho_so)
    if not arq.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(arq))
    except OSError:
        return None

    simbolos = (
        "mk_lookup_compartilhado_criar",
        "mk_lookup_compartilhado_destruir",
        "mk_lookup_compartilhado_adicionar_lote",
        "mk_lookup_compartilhado_consultar_k",
        "mk_lookup_compartilhado_consultar_contexto_k",
        "mk_lookup_compartilhado_consultar_multi_ramo",
        "mk_lookup_compartilhado_consultar_contexto_multi_ramo",
        "mk_lookup_compartilhado_estatisticas_anel",
    )
    if not all(hasattr(lib, nome) for nome in simbolos):
        return None

    i32_ptr = ctypes.POINTER(ctypes.c_int32)
    u64_ptr = ctypes.POINTER(ctypes.c_uint64)
    lib.mk_lookup_compartilhado_criar.argtypes = [ctypes.c_uint32]
    lib.mk_lookup_compartilhado_criar.restype = ctypes.c_void_p

    lib.mk_lookup_compartilhado_destruir.argtypes = [ctypes.c_void_p]
    lib.mk_lookup_compartilhado_destruir.restype = None

    if hasattr(lib, "mk_lookup_compartilhado_limpar"):
        lib.mk_lookup_compartilhado_limpar.argtypes = [ctypes.c_void_p]
        lib.mk_lookup_compartilhado_limpar.restype = None

    lib.mk_lookup_compartilhado_adicionar_lote.argtypes = [ctypes.c_void_p, i32_ptr, ctypes.c_int]
    lib.mk_lookup_compartilhado_adicionar_lote.restype = ctypes.c_int

    if hasattr(lib, "mk_lookup_compartilhado_adicionar_lote_conversa"):
        lib.mk_lookup_compartilhado_adicionar_lote_conversa.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            i32_ptr,
            ctypes.c_int,
        ]
        lib.mk_lookup_compartilhado_adicionar_lote_conversa.restype = ctypes.c_int

    lib.mk_lookup_compartilhado_consultar_k.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        i32_ptr,
        i32_ptr,
    ]
    lib.mk_lookup_compartilhado_consultar_k.restype = ctypes.c_int

    lib.mk_lookup_compartilhado_consultar_multi_ramo.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        i32_ptr,
        i32_ptr,
        i32_ptr,
    ]
    lib.mk_lookup_compartilhado_consultar_multi_ramo.restype = ctypes.c_int

    lib.mk_lookup_compartilhado_consultar_contexto_k.argtypes = [
        ctypes.c_void_p,
        i32_ptr,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        i32_ptr,
        i32_ptr,
    ]
    lib.mk_lookup_compartilhado_consultar_contexto_k.restype = ctypes.c_int

    lib.mk_lookup_compartilhado_consultar_contexto_multi_ramo.argtypes = [
        ctypes.c_void_p,
        i32_ptr,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        i32_ptr,
        i32_ptr,
        i32_ptr,
    ]
    lib.mk_lookup_compartilhado_consultar_contexto_multi_ramo.restype = ctypes.c_int

    if hasattr(lib, "mk_lookup_compartilhado_consultar_contexto_multi_ramo_ng"):
        lib.mk_lookup_compartilhado_consultar_contexto_multi_ramo_ng.argtypes = [
            ctypes.c_void_p,
            i32_ptr,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            i32_ptr,
            i32_ptr,
            i32_ptr,
            i32_ptr,
        ]
        lib.mk_lookup_compartilhado_consultar_contexto_multi_ramo_ng.restype = ctypes.c_int

    lib.mk_lookup_compartilhado_estatisticas_anel.argtypes = [
        ctypes.c_void_p,
        u64_ptr,
        u64_ptr,
        u64_ptr,
        u64_ptr,
    ]
    lib.mk_lookup_compartilhado_estatisticas_anel.restype = ctypes.c_int
    return lib


class IndiceLookupCompartilhadoCPU:
    """Índice O(1) compartilhado entre conversas/subagentes para Prompt/Suffix Lookup em CPU.

    @llmdoc Envolve `spec_arvore_mi300.so` (`mk_lookup_compartilhado_*`) quando presente, com fallback puro Python
            O(1) thread-safe baseado em anel circular limitado (`max_tokens_anel`) + tabela de trigramas com
            eviction automática (zero vazamento de memória). Mantém pool dedicado de threads
            (`perfil.threads_lookup_cpu`) para ingestão em segundo plano sem bloquear o decode da GPU.
    """

    def __init__(
        self,
        max_tokens_anel: int = 524_288,
        *,
        max_workers: int | None = None,
        perfil: PerfilRecursosHost | None = None,
        caminho_so: str | Path | None = None,
        usar_nativo: bool = True,
    ) -> None:
        """Inicializa o índice compartilhado e seu pool assíncrono de ingestão.

        @param max_tokens_anel Capacidade fixa do anel circular de tokens (`>= 16`).
        @param max_workers Número de threads para ingestão em segundo plano (sobrepõe `perfil.threads_lookup_cpu`).
        @param perfil Perfil dinâmico do host (detectado automaticamente se omitido junto com `max_workers`).
        @param caminho_so Caminho opcional para `spec_arvore_mi300.so` (padrão busca no build MI300 se `usar_nativo=True`).
        @param usar_nativo Se `True`, tenta carregar `spec_arvore_mi300.so` antes de usar o fallback Python O(1).
        @return None
        @throws ValueError Se `max_tokens_anel < 16` ou `max_workers < 1`.
        @llmdoc Separa lotes de conversas distintas por sentinela interna (`-1`), impedindo casamentos falsos entre
                conversas diferentes ao mesmo tempo em que permite reuso cross-conversa com latência `< 1 ms`.
        """
        if int(max_tokens_anel) < 16:
            raise ValueError(f"max_tokens_anel deve ser >= 16: {max_tokens_anel!r}")
        if max_workers is not None:
            if int(max_workers) < 1:
                raise ValueError(f"max_workers deve ser >= 1: {max_workers!r}")
            workers = int(max_workers)
        elif perfil is not None:
            workers = int(perfil.threads_lookup_cpu)
        else:
            workers = PerfilRecursosHost.detectar().threads_lookup_cpu

        self.max_tokens_anel = int(max_tokens_anel)
        self.max_workers = max(1, workers)
        self._trava = threading.RLock()
        # Trava externa de serialização de ingestão (A12): permite fatiar lotes grandes em janelas curtas
        # de `self._trava` (<10 us por fatia) sem intercalar conversas distintas, mantendo `consultar_k`
        # bloqueante (100% determinístico) com latência desprezível.
        self._trava_ingestao = threading.Lock()
        self._fechado = False

        # Tenta backend nativo C (`spec_arvore_mi300.so`) se solicitado e disponível.
        self._lib_nativa: Any | None = None
        self._handle_nativo: int | None = None
        if usar_nativo:
            alvo_so = caminho_so if caminho_so is not None else CAMINHO_SPEC_ARVORE_SO_PADRAO
            lib = _carregar_lib_lookup_compartilhado(alvo_so)
            if lib is not None:
                handle = lib.mk_lookup_compartilhado_criar(self.max_tokens_anel)
                if handle:
                    self._lib_nativa = lib
                    self._handle_nativo = int(handle)

        # Fallback puro Python O(1) com anel limitado e eviction exata de trigramas.
        self._anel: list[int] = [LOOKUP_SENTINELA] * self.max_tokens_anel
        self._anel_chaves: list[tuple[int, int, int] | None] = [None] * self.max_tokens_anel
        self._trigrama_pos: dict[tuple[int, int, int], deque[int]] = {}
        self._total_inseridos = 0
        self._tokens_ativos_python = 0
        self._ultima_origem: int | None = None

        # Pool dedicado de ingestão serializada (`max_workers=1`) para preservar ordem contígua por conversa (A9).
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="mk-lookup",
        )
        self._futuros_pendentes: deque[concurrent.futures.Future[int]] = deque()

        # Buffers ctypes pré-alocados para o caminho quente de consulta nativa (evita alocação dinâmica/passo em B=8).
        self._buf_sufixo_c = (ctypes.c_int32 * 32)()
        self._buf_props_c = (ctypes.c_int32 * 16)()
        self._buf_ng_c = ctypes.c_int32(0)

        # Telemetria.
        self._tokens_ingeridos = 0
        self._lotes_ingeridos = 0
        self._consultas = 0
        self._hits = 0
        self._misses = 0
        self._ultimo_consulta_ms = 0.0

    def __enter__(self) -> IndiceLookupCompartilhadoCPU:
        """Suporta uso em bloco `with`.

        @return A própria instância de `IndiceLookupCompartilhadoCPU`.
        """
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Fecha o pool e libera eventual handle nativo ao sair do bloco `with`.

        @param exc_type Tipo da exceção, se houver.
        @param exc Instância da exceção, se houver.
        @param tb Traceback, se houver.
        @return None
        """
        self.fechar(wait=True)

    @property
    def backend(self) -> str:
        """Retorna o nome do backend ativo (`'nativo'` ou `'python'`).

        @return String `'nativo'` ou `'python'`.
        """
        return "nativo" if self._handle_nativo is not None else "python"

    def _inserir_um_python_locked(self, token: int) -> None:
        """Insere um token (ou sentinela `-1`) no anel Python em O(1) mantendo memória estritamente limitada.

        @param token ID inteiro do token ou `LOOKUP_SENTINELA`.
        @return None
        @llmdoc Antes de sobrescrever `slot = pos % cap`, remove do dicionário o trigrama expirado que residia naquele
                slot, garantindo `len(self._trigrama_pos) <= self.max_tokens_anel` para sempre.
        """
        cap = self.max_tokens_anel
        pos = self._total_inseridos
        slot = pos % cap

        chave_antiga = self._anel_chaves[slot]
        if chave_antiga is not None:
            dq_antiga = self._trigrama_pos.get(chave_antiga)
            if dq_antiga is not None:
                limite_expirado = pos - cap
                while dq_antiga and dq_antiga[0] <= limite_expirado:
                    dq_antiga.popleft()
                if not dq_antiga:
                    del self._trigrama_pos[chave_antiga]
            self._anel_chaves[slot] = None

        antigo = self._anel[slot]
        if antigo != LOOKUP_SENTINELA:
            self._tokens_ativos_python = max(0, self._tokens_ativos_python - 1)
        self._anel[slot] = token
        if token != LOOKUP_SENTINELA:
            self._tokens_ativos_python += 1
        if token != LOOKUP_SENTINELA and pos >= 2:
            t2 = self._anel[(pos - 2) % cap]
            t1 = self._anel[(pos - 1) % cap]
            if t2 != LOOKUP_SENTINELA and t1 != LOOKUP_SENTINELA:
                chave = (t2, t1, token)
                dq = self._trigrama_pos.get(chave)
                if dq is None:
                    dq = deque(maxlen=LOOKUP_MAX_CADEIA)
                    self._trigrama_pos[chave] = dq
                dq.append(pos)
                self._anel_chaves[slot] = chave

        self._total_inseridos = pos + 1

    @staticmethod
    def _normalizar_id_origem(id_origem: str | int | None) -> int:
        """Converte `id_origem` opcional em inteiro não-nulo (`0` = fronteira explícita entre conversas)."""
        if id_origem is None:
            return 0
        if isinstance(id_origem, int) and not isinstance(id_origem, bool):
            return (id_origem & 0xFFFFFFFFFFFFFFFF) or 1
        dig = hashlib.blake2b(str(id_origem).encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(dig, byteorder="little", signed=False)
        return val or 1

    @staticmethod
    def _normalizar_tokens_lookup(
        tokens: Sequence[int],
        *,
        isolar_mutavel: bool,
    ) -> Sequence[int]:
        """Normaliza e isola uma sequência de tokens para ingestão no índice compartilhado.

        @param tokens Sequência de IDs inteiros de tokens (`list`, `tuple`, `array.array`, `bytes`, `np.ndarray`, etc.).
        @param isolar_mutavel Quando `True` (ingestão assíncrona), copia contêineres mutáveis em C (`array.array` /
                              `bytes`) para impedir corrida caso o chamador altere `tokens` após o retorno; quando
                              `False` (ingestão síncrona), evita cópia desnecessária em contêineres já compactos.
        @return Sequência segura e compacta (`array.array('I'|'i')`, `tuple[int, ...]` ou `bytes`).
        @llmdoc Substitui `tuple(int(x) for x in tokens)` no caminho quente da thread chamadora por `array.array('I')`
                em velocidade C (~6-8x mais rápido e ~4x menor em RAM) ou zero-copy em imutáveis (`tuple`/`bytes`).
        """
        if isinstance(tokens, bytes):
            return tokens
        if isinstance(tokens, bytearray):
            return bytes(tokens) if isolar_mutavel else tokens
        if isinstance(tokens, array.array):
            if tokens.typecode in ("I", "i"):
                return tokens[:] if isolar_mutavel else tokens
            if len(tokens) == 0:
                return ()
            try:
                return array.array("I", tokens)
            except OverflowError:
                try:
                    return array.array("i", tokens)
                except (OverflowError, TypeError):
                    return tuple(int(x) for x in tokens)
        if isinstance(tokens, tuple):
            if not tokens or type(tokens[0]) is int:
                return tokens
            return tuple(int(x) for x in tokens)
        if hasattr(tokens, "__array_interface__") and getattr(tokens, "ndim", None) == 1:
            if len(tokens) == 0:
                return ()
            dt_nome = str(getattr(tokens, "dtype", ""))
            if dt_nome == "uint32":
                arr_u = array.array("I")
                if arr_u.itemsize == 4:
                    arr_u.frombytes(tokens.tobytes())
                    return arr_u
            elif dt_nome == "int32":
                arr_i = array.array("i")
                if arr_i.itemsize == 4:
                    arr_i.frombytes(tokens.tobytes())
                    return arr_i
            elif dt_nome in ("int8", "uint8", "int16", "uint16"):
                arr_i = array.array("i")
                if arr_i.itemsize == 4:
                    arr_i.frombytes(tokens.astype("=i4", copy=False).tobytes())
                    return arr_i
            elif dt_nome in ("int64", "uint64"):
                min_v = int(tokens.min())
                max_v = int(tokens.max())
                if 0 <= min_v and max_v <= 0xFFFFFFFF:
                    arr_u = array.array("I")
                    if arr_u.itemsize == 4:
                        arr_u.frombytes(tokens.astype("=u4", copy=False).tobytes())
                        return arr_u
                if -0x80000000 <= min_v and max_v <= 0x7FFFFFFF:
                    arr_i = array.array("i")
                    if arr_i.itemsize == 4:
                        arr_i.frombytes(tokens.astype("=i4", copy=False).tobytes())
                        return arr_i
            return tuple(int(x) for x in tokens.tolist())
        if isinstance(tokens, memoryview):
            if tokens.ndim == 1 and tokens.format in ("I", "i"):
                arr_mv = array.array(tokens.format)
                arr_mv.frombytes(tokens.tobytes())
                return arr_mv
        try:
            return array.array("I", tokens)
        except OverflowError:
            try:
                return array.array("i", tokens)
            except (OverflowError, TypeError):
                return tuple(int(x) for x in tokens)
        except TypeError:
            return tuple(int(x) for x in tokens)

    def _ingerir_tupla(self, tokens: Sequence[int], id_origem: str | int | None = None) -> int:
        """Ingere uma sequência isolada de tokens no backend ativo em fatias curtas sob `self._trava` (A12).

        @param tokens Sequência compacta/isolada (`array.array('I'|'i')`, `tuple[int, ...]` ou `bytes`) de IDs de tokens.
        @param id_origem Identificador da conversa/requisição (`None` insere fronteira sentinela obrigatória;
               o mesmo `id_origem` seguido concatena contiguamente para formar n-grams >= 5 no decode — A9/A10).
        @return Quantidade de tokens efetivamente ingeridos.
        @llmdoc Garante isolamento de fronteira entre conversas distintas (`-1`) nos dois backends (nativo e Python)
                sem fragmentar tokens da mesma conversa e cedendo `self._trava` a cada 512 tokens para manter
                consultas determinísticas (`nao_bloqueante=False`) com latência de microssegundos.
        """
        if not tokens:
            return 0
        id_u64 = self._normalizar_id_origem(id_origem)
        fatia_max = 512
        total_ing = 0
        sz_c_int32 = ctypes.sizeof(ctypes.c_int32)

        def _para_c_int32(seq: Sequence[int]) -> Any:
            if isinstance(seq, array.array) and seq.typecode in ("i", "I") and seq.itemsize == sz_c_int32:
                return (ctypes.c_int32 * len(seq)).from_buffer(seq)
            return (ctypes.c_int32 * len(seq))(*seq)

        with self._trava_ingestao:
            n_toks = len(tokens)
            for ini in range(0, n_toks, fatia_max):
                fatia = tokens[ini : ini + fatia_max]
                primeira_fatia = ini == 0
                ultima_fatia = (ini + fatia_max) >= n_toks
                with self._trava:
                    if self._fechado:
                        return total_ing
                    precisa_sentinela = primeira_fatia and (
                        self._tokens_ingeridos > 0 and (id_u64 == 0 or id_u64 != self._ultima_origem)
                    )
                    if self._handle_nativo is not None and self._lib_nativa is not None:
                        if hasattr(self._lib_nativa, "mk_lookup_compartilhado_adicionar_lote_conversa"):
                            # Nas fatias seguintes de `id_u64 == 0`, usa sentinela apenas na 1ª fatia.
                            if primeira_fatia:
                                arr_c = _para_c_int32(fatia)
                                self._lib_nativa.mk_lookup_compartilhado_adicionar_lote_conversa(
                                    self._handle_nativo, ctypes.c_uint64(id_u64), arr_c, len(fatia)
                                )
                            else:
                                arr_c = _para_c_int32(fatia)
                                self._lib_nativa.mk_lookup_compartilhado_adicionar_lote(
                                    self._handle_nativo, arr_c, len(fatia)
                                )
                        else:
                            if precisa_sentinela:
                                lote_nat = (LOOKUP_SENTINELA, *fatia)
                                arr_c = (ctypes.c_int32 * len(lote_nat))(*lote_nat)
                                n_lote = len(lote_nat)
                            else:
                                arr_c = _para_c_int32(fatia)
                                n_lote = len(fatia)
                            self._lib_nativa.mk_lookup_compartilhado_adicionar_lote(
                                self._handle_nativo, arr_c, n_lote
                            )
                    else:
                        if precisa_sentinela:
                            self._inserir_um_python_locked(LOOKUP_SENTINELA)
                        for tk in fatia:
                            if tk >= 0:
                                self._inserir_um_python_locked(tk)
                    self._ultima_origem = id_u64
                    self._tokens_ingeridos += len(fatia)
                    if ultima_fatia:
                        self._lotes_ingeridos += 1
                    total_ing += len(fatia)
        return total_ing

    def registrar(self, tokens: Sequence[int], *, id_origem: str | int | None = None) -> int:
        """Registra sincronamente uma sequência de tokens comprometidos no índice compartilhado.

        @param tokens Sequência de IDs inteiros de tokens.
        @param id_origem Identificador opcional da conversa (mantém contiguidade entre passos da mesma conversa).
        @return Quantidade de tokens ingeridos.
        @throws RuntimeError Se o índice já tiver sido fechado.
        @llmdoc Útil em inicializações síncronas ou testes determinísticos; evita conversão redundante quando
                `tokens` já chega como `array.array('I'|'i')`, `tuple[int, ...]` ou `bytes`.
        """
        with self._trava:
            if self._fechado:
                raise RuntimeError("IndiceLookupCompartilhadoCPU já foi fechado.")
        seq_norm = self._normalizar_tokens_lookup(tokens, isolar_mutavel=False)
        return self._ingerir_tupla(seq_norm, id_origem=id_origem)

    def registrar_assincrono(
        self, tokens: Sequence[int], *, id_origem: str | int | None = None
    ) -> concurrent.futures.Future[int]:
        """Agenda a ingestão de tokens comprometidos em segundo plano sem bloquear o decode da GPU.

        @param tokens Sequência de IDs inteiros de tokens de qualquer conversa/subagente.
        @param id_origem Identificador opcional da conversa (evita fragmentação de passos da mesma conversa — A9).
        @return `Future[int]` com a quantidade de tokens ingeridos.
        @throws RuntimeError Se o índice já tiver sido fechado via `fechar()`.
        @llmdoc Isola `tokens` imediatamente na thread chamadora em `array.array('I'|'i')` (cópia C sem expor o buffer)
                ou reaproveita `tuple`/`bytes` imutáveis sem cópia extra, impedindo corrida caso o chamador altere
                a sequência original logo após o retorno.
        """
        if self._fechado:
            raise RuntimeError("IndiceLookupCompartilhadoCPU já foi fechado.")
        snapshot = self._normalizar_tokens_lookup(tokens, isolar_mutavel=True)
        with self._trava:
            if self._fechado:
                raise RuntimeError("IndiceLookupCompartilhadoCPU já foi fechado.")
            fut = self._pool.submit(self._ingerir_tupla, snapshot, id_origem)
            # Limpa futuros já concluídos da fila de rastreamento para não acumular referências.
            while self._futuros_pendentes and self._futuros_pendentes[0].done():
                self._futuros_pendentes.popleft()
            self._futuros_pendentes.append(fut)
            return fut

    def aguardar_pendentes(self, timeout: float | None = None) -> None:
        """Aguarda a conclusão de todas as ingestões assíncronas atualmente enfileiradas.

        @param timeout Tempo máximo de espera em segundos (ou `None` para sem limite).
        @return None
        @llmdoc Não é necessário no caminho quente da GPU; útil em testes e encerramento gracioso.
        """
        with self._trava:
            pendentes = list(self._futuros_pendentes)
        if not pendentes:
            return
        concurrent.futures.wait(pendentes, timeout=timeout)

    def _resolver_sufixo_consulta_locked(
        self,
        tok_ancora: int | Sequence[int],
        max_ngram: int,
        contexto: Sequence[int] | None,
    ) -> list[int]:
        """Normaliza `tok_ancora` (sequência de contexto ou inteiro único) no sufixo de consulta.

        @param tok_ancora Sequência de tokens terminando na âncora, ou token âncora inteiro único.
        @param max_ngram Comprimento máximo do sufixo relevante.
        @param contexto Histórico opcional anterior quando `tok_ancora` for inteiro único.
        @return Lista de tokens representando o sufixo `[..., t_{-2}, t_{-1}, ancora]`.
        @llmdoc Quando `tok_ancora` é inteiro único sem `contexto`, aproveita a cauda mais recente do próprio anel
                (até encontrar sentinela), preservando compatibilidade com consultas por âncora simples.
        """
        if isinstance(tok_ancora, (list, tuple)):
            seq = [int(x) for x in tok_ancora[-max_ngram:]]
            return seq
        if hasattr(tok_ancora, "__len__") and not isinstance(tok_ancora, (str, bytes)):
            seq_full = [int(x) for x in tok_ancora]
            return seq_full[-max_ngram:]

        ancora_int = int(tok_ancora)
        if contexto is not None:
            hist = [int(x) for x in contexto[-(max_ngram - 1) :]] if max_ngram > 1 else []
            hist.append(ancora_int)
            return hist

        # Extrai a cauda contígua (antes de qualquer sentinela) do anel Python.
        cap = self.max_tokens_anel
        total = self._total_inseridos
        pos_min = max(0, total - cap)
        cauda_rev: list[int] = []
        limite = max(pos_min, total - (max_ngram - 1))
        for pos in range(total - 1, limite - 1, -1):
            tk = self._anel[pos % cap]
            if tk == LOOKUP_SENTINELA:
                break
            cauda_rev.append(tk)
        cauda_rev.reverse()
        cauda_rev.append(ancora_int)
        return cauda_rev

    def _coletar_candidatos_python_locked(
        self,
        sufixo: list[int],
        *,
        max_k: int,
        min_ngram: int,
        max_ngram: int,
        vocab: int | None,
    ) -> list[tuple[int, int, int, list[int]]]:
        """Coleta candidatos `(ngram_match, len_propostas, pos_match, propostas)` em O(1) no anel Python.

        @param sufixo Sufixo de consulta `[..., t_{-2}, t_{-1}, ancora]`.
        @param max_k Comprimento máximo da continuação extraída.
        @param min_ngram Comprimento mínimo do casamento aceito.
        @param max_ngram Comprimento máximo verificado.
        @param vocab Tamanho opcional do vocabulário para validação `[0, vocab)`.
        @return Lista de candidatos válidos ainda não deduplicados.
        @llmdoc Examina no máximo `LOOKUP_MAX_CADEIA = 32` ocorrências recentes do trigrama final, validando
                limites do anel circular e sentinelas de separação entre conversas.
        """
        lq = len(sufixo)
        if lq < min_ngram or max_k < 1 or self._total_inseridos < min_ngram:
            return []

        cap = self.max_tokens_anel
        total = self._total_inseridos
        pos_min = max(0, total - cap)
        anel = self._anel

        candidatos: list[tuple[int, int, int, list[int]]] = []

        if lq >= 3 and max_ngram >= 3:
            t_m2, t_m1, t_0 = sufixo[-3], sufixo[-2], sufixo[-1]
            dq = self._trigrama_pos.get((t_m2, t_m1, t_0))
            if dq:
                for pos in reversed(dq):
                    if pos < pos_min + 2 or pos >= total:
                        continue
                    if (
                        anel[pos % cap] != t_0
                        or anel[(pos - 1) % cap] != t_m1
                        or anel[(pos - 2) % cap] != t_m2
                    ):
                        continue
                    lim_d = min(max_ngram, lq, pos - pos_min + 1)
                    n = 3
                    while n < lim_d:
                        tk_anel = anel[(pos - n) % cap]
                        if tk_anel == LOOKUP_SENTINELA or tk_anel != sufixo[lq - 1 - n]:
                            break
                        n += 1
                    if n < min_ngram:
                        continue

                    propostas: list[int] = []
                    for j in range(1, max_k + 1):
                        idx = pos + j
                        if idx >= total:
                            break
                        tk = anel[idx % cap]
                        if tk == LOOKUP_SENTINELA:
                            break
                        if vocab is not None and (tk < 0 or tk >= vocab):
                            break
                        propostas.append(tk)

                    if propostas:
                        candidatos.append((n, len(propostas), pos, propostas))

        elif min_ngram == 2 and lq >= 2:
            t_m1, t_0 = sufixo[-2], sufixo[-1]
            ini = max(pos_min + 1, total - 4096)
            for pos in range(total - 2, ini - 1, -1):
                if anel[pos % cap] == t_0 and anel[(pos - 1) % cap] == t_m1:
                    propostas = []
                    for j in range(1, max_k + 1):
                        idx = pos + j
                        if idx >= total:
                            break
                        tk = anel[idx % cap]
                        if tk == LOOKUP_SENTINELA:
                            break
                        if vocab is not None and (tk < 0 or tk >= vocab):
                            break
                        propostas.append(tk)
                    if propostas:
                        candidatos.append((2, len(propostas), pos, propostas))
                        break

        return candidatos

    def consultar_k(
        self,
        tok_ancora: int | Sequence[int],
        max_k: int = 7,
        min_ngram: int = 5,
        max_ngram: int = 8,
        *,
        contexto: Sequence[int] | None = None,
        vocab: int | None = None,
        nao_bloqueante: bool = False,
    ) -> tuple[list[int], int]:
        """Consulta O(1) pela melhor continuação de até `max_k` tokens no índice compartilhado.

        @param tok_ancora Sequência de tokens recentes (terminando na âncora) ou ID inteiro da âncora.
        @param max_k Quantidade máxima de tokens propostos (padrão `7`).
        @param min_ngram Comprimento mínimo do casamento de sufixo (padrão `5`).
        @param max_ngram Comprimento máximo do casamento de sufixo (padrão `8`).
        @param contexto Histórico opcional anterior quando `tok_ancora` for um inteiro único.
        @param vocab Tamanho opcional do vocabulário para validação `[0, vocab)`.
        @param nao_bloqueante Opt-in não-determinístico: quando `False` (padrão recomendado e determinístico),
               aguarda brevemente a trava curta (<10 us por fatia de ingestão); se `True`, usa
               `acquire(blocking=False)` e retorna `([], 0)` se a trava estiver ocupada (pode variar drafts sob contenção).
        @return Tupla `(propostas, ngram_match)`; devolve `([], 0)` em caso de miss ou trava ocupada.
        @llmdoc Prefere maior `ngram_match`, depois maior quantidade de propostas e posição mais recente.
        """
        if max_k < 1:
            return [], 0
        min_ng = max(2, int(min_ngram))
        max_ng = max(min_ng, int(max_ngram))
        if nao_bloqueante:
            if self._tokens_ingeridos < min_ng:
                return [], 0
            if not self._trava.acquire(blocking=False):
                return [], 0
        else:
            self._trava.acquire()
        t0 = time.perf_counter()
        try:
            self._consultas += 1
            # Fast-path sob trava quando nenhum lote suficiente foi ingerido ainda (pula ctypes e chamada nativa).
            if self._tokens_ingeridos < min_ng:
                self._misses += 1
                self._ultimo_consulta_ms = 0.0
                return [], 0
            ancora_sozinha = isinstance(tok_ancora, int) and not isinstance(tok_ancora, bool) and contexto is None

            propostas_melhor: list[int] = []
            ngram_melhor = 0

            if self._handle_nativo is not None and self._lib_nativa is not None:
                out_props = self._buf_props_c if max_k <= 16 else (ctypes.c_int32 * max_k)()
                out_ng = self._buf_ng_c
                out_ng.value = 0
                if ancora_sozinha:
                    qtd = int(
                        self._lib_nativa.mk_lookup_compartilhado_consultar_k(
                            self._handle_nativo,
                            int(tok_ancora),
                            int(max_k),
                            min_ng,
                            max_ng,
                            out_props,
                            ctypes.byref(out_ng),
                        )
                    )
                    if qtd > 0:
                        cand = [int(out_props[i]) for i in range(min(qtd, max_k))]
                        if vocab is None or all(0 <= tk < vocab for tk in cand):
                            propostas_melhor = cand
                            ngram_melhor = int(out_ng.value)
                else:
                    sufixo = self._resolver_sufixo_consulta_locked(tok_ancora, max_ng, contexto)
                    n_suf = len(sufixo)
                    if n_suf >= min_ng:
                        if n_suf <= 32:
                            arr_suf = self._buf_sufixo_c
                            for i_s, tk_s in enumerate(sufixo):
                                arr_suf[i_s] = int(tk_s)
                        else:
                            arr_suf = (ctypes.c_int32 * n_suf)(*sufixo)
                        qtd = int(
                            self._lib_nativa.mk_lookup_compartilhado_consultar_contexto_k(
                                self._handle_nativo,
                                arr_suf,
                                n_suf,
                                int(max_k),
                                min_ng,
                                max_ng,
                                out_props,
                                ctypes.byref(out_ng),
                            )
                        )
                        if qtd > 0:
                            cand = [int(out_props[i]) for i in range(min(qtd, max_k))]
                            if vocab is None or all(0 <= tk < vocab for tk in cand):
                                propostas_melhor = cand
                                ngram_melhor = int(out_ng.value)
            else:
                sufixo = self._resolver_sufixo_consulta_locked(tok_ancora, max_ng, contexto)
                cands = self._coletar_candidatos_python_locked(
                    sufixo,
                    max_k=int(max_k),
                    min_ngram=min_ng,
                    max_ngram=max_ng,
                    vocab=vocab,
                )
                if cands:
                    cands.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
                    ngram_melhor, _, _, propostas_melhor = cands[0]

            dt_ms = (time.perf_counter() - t0) * 1000.0
            self._ultimo_consulta_ms = dt_ms
            if propostas_melhor:
                self._hits += 1
            else:
                self._misses += 1
            return propostas_melhor, ngram_melhor
        finally:
            self._trava.release()

    def consultar_multi_ramo(
        self,
        tok_ancora: int | Sequence[int],
        max_ramos: int = 4,
        max_prof: int = 6,
        min_ngram: int = 3,
        *,
        max_ngram: int = 16,
        contexto: Sequence[int] | None = None,
        vocab: int | None = None,
    ) -> list[tuple[list[int], int]]:
        """Consulta multi-ramo O(1) devolvendo até `max_ramos` continuações distintas ordenadas por prioridade.

        @param tok_ancora Sequência de tokens recentes (terminando na âncora) ou ID inteiro da âncora.
        @param max_ramos Quantidade máxima de ramos distintos (padrão `4`).
        @param max_prof Profundidade máxima (tokens por ramo, padrão `6`).
        @param min_ngram Comprimento mínimo do N-gram aceito (padrão `3`).
        @param max_ngram Comprimento máximo do N-gram verificado (padrão `16`).
        @param contexto Histórico opcional anterior quando `tok_ancora` for inteiro único.
        @param vocab Tamanho opcional do vocabulário para validação `[0, vocab)`.
        @return Lista de tuplas `(propostas, ngram_match)` deduplicadas e ordenadas por
                `(ngram_match desc, len(propostas) desc, posicao_match desc)`.
        @llmdoc Garante paridade com `consultar_k`: quando há ramos, `ramos[0]` corresponde ao melhor casamento.
        """
        t0 = time.perf_counter()
        if max_ramos < 1 or max_prof < 1:
            return []
        min_ng = max(3, int(min_ngram))
        max_ng = max(min_ng, int(max_ngram))

        with self._trava:
            self._consultas += 1
            ancora_sozinha = isinstance(tok_ancora, int) and not isinstance(tok_ancora, bool) and contexto is None
            ramos_saida: list[tuple[list[int], int]] = []

            if self._handle_nativo is not None and self._lib_nativa is not None:
                prof_ef = min(int(max_prof), 16)
                out_num_ramos = ctypes.c_int32(0)
                out_lens = (ctypes.c_int32 * max_ramos)()
                out_ngs = (ctypes.c_int32 * max_ramos)()
                out_props = (ctypes.c_int32 * (max_ramos * prof_ef))()
                qtd_r = 0
                usar_ngs_reais = False
                if ancora_sozinha:
                    qtd_r = int(
                        self._lib_nativa.mk_lookup_compartilhado_consultar_multi_ramo(
                            self._handle_nativo,
                            int(tok_ancora),
                            int(max_ramos),
                            prof_ef,
                            min_ng,
                            ctypes.byref(out_num_ramos),
                            out_lens,
                            out_props,
                        )
                    )
                else:
                    sufixo = self._resolver_sufixo_consulta_locked(tok_ancora, max_ng, contexto)
                    if len(sufixo) >= min_ng:
                        arr_suf = (ctypes.c_int32 * len(sufixo))(*sufixo)
                        if hasattr(self._lib_nativa, "mk_lookup_compartilhado_consultar_contexto_multi_ramo_ng"):
                            qtd_r = int(
                                self._lib_nativa.mk_lookup_compartilhado_consultar_contexto_multi_ramo_ng(
                                    self._handle_nativo,
                                    arr_suf,
                                    len(sufixo),
                                    int(max_ramos),
                                    prof_ef,
                                    min_ng,
                                    max_ng,
                                    ctypes.byref(out_num_ramos),
                                    out_lens,
                                    out_ngs,
                                    out_props,
                                )
                            )
                            usar_ngs_reais = True
                        else:
                            qtd_r = int(
                                self._lib_nativa.mk_lookup_compartilhado_consultar_contexto_multi_ramo(
                                    self._handle_nativo,
                                    arr_suf,
                                    len(sufixo),
                                    int(max_ramos),
                                    prof_ef,
                                    min_ng,
                                    ctypes.byref(out_num_ramos),
                                    out_lens,
                                    out_props,
                                )
                            )
                for r in range(min(max(qtd_r, 0), int(max_ramos))):
                    comp = min(int(out_lens[r]), prof_ef)
                    if comp > 0:
                        base = r * prof_ef
                        props = [int(out_props[base + j]) for j in range(comp)]
                        ng_r = int(out_ngs[r]) if usar_ngs_reais else min_ng
                        if vocab is None or all(0 <= tk < vocab for tk in props):
                            ramos_saida.append((props, ng_r))
            else:
                sufixo = self._resolver_sufixo_consulta_locked(tok_ancora, max_ng, contexto)
                cands = self._coletar_candidatos_python_locked(
                    sufixo,
                    max_k=int(max_prof),
                    min_ngram=min_ng,
                    max_ngram=max_ng,
                    vocab=vocab,
                )
                # Deduplica por sequência exata de propostas preservando a melhor pontuação.
                melhor_por_seq: dict[tuple[int, ...], tuple[int, int, int, list[int]]] = {}
                for item in cands:
                    chave_seq = tuple(item[3])
                    atual = melhor_por_seq.get(chave_seq)
                    if atual is None or (item[0], item[1], item[2]) > (atual[0], atual[1], atual[2]):
                        melhor_por_seq[chave_seq] = item

                ordenados = sorted(
                    melhor_por_seq.values(),
                    key=lambda item: (item[0], item[1], item[2]),
                    reverse=True,
                )
                for ngram_m, _, _, props in ordenados[: int(max_ramos)]:
                    ramos_saida.append((props, ngram_m))

            dt_ms = (time.perf_counter() - t0) * 1000.0
            self._ultimo_consulta_ms = dt_ms
            if ramos_saida:
                self._hits += 1
            else:
                self._misses += 1
            return ramos_saida

    def limpar(self) -> None:
        """Esvazia completamente o índice compartilhado preservando o pool ativo.

        @return None
        @throws RuntimeError Se o backend nativo estiver ativo sem exportar `mk_lookup_compartilhado_limpar`
                (fail-loud antes de alterar qualquer contador local, preservando coerência das métricas).
        @llmdoc Limpa tanto o backend nativo (se houver) quanto o anel, a tabela de trigramas e os contadores
                de ingestão (`_tokens_ingeridos`, `_lotes_ingeridos`, `_ultima_origem`) em Python. Caso existam
                ingestões assíncronas pendentes em segundo plano, o chamador deve drenar antes se quiser
                garantir que tarefas em voo não voltem a popular o anel após a limpeza.
        """
        with self._trava:
            if self._handle_nativo is not None and self._lib_nativa is not None:
                if not hasattr(self._lib_nativa, "mk_lookup_compartilhado_limpar"):
                    raise RuntimeError(
                        "Backend nativo não exporta mk_lookup_compartilhado_limpar; "
                        "limpeza abortada para manter coerência entre anel nativo e métricas."
                    )
                self._lib_nativa.mk_lookup_compartilhado_limpar(self._handle_nativo)
            self._anel = [LOOKUP_SENTINELA] * self.max_tokens_anel
            self._anel_chaves = [None] * self.max_tokens_anel
            self._trigrama_pos.clear()
            self._total_inseridos = 0
            self._tokens_ativos_python = 0
            self._tokens_ingeridos = 0
            self._lotes_ingeridos = 0
            self._ultima_origem = None

    def fechar(self, wait: bool = True) -> None:
        """Encerra o pool de ingestão em segundo plano e libera eventual handle nativo.

        @param wait Se `True`, aguarda a conclusão das ingestões já submetidas antes de liberar recursos.
        @return None
        @llmdoc Idempotente; seguro para chamar múltiplas vezes no desligamento do servidor.
        """
        with self._trava:
            if self._fechado:
                return
            self._fechado = True

        self._pool.shutdown(wait=wait)

        with self._trava:
            self._futuros_pendentes.clear()
            if self._handle_nativo is not None and self._lib_nativa is not None:
                self._lib_nativa.mk_lookup_compartilhado_destruir(self._handle_nativo)
                self._handle_nativo = None

    def metricas(self) -> dict[str, Any]:
        """Retorna telemetria completa do índice compartilhado para `/api/estado`.

        @return Dicionário com backend ativo, ocupação do anel, trigramas indexados, ingestões, hits/misses e latência.
        @llmdoc Quando o backend nativo (`spec_arvore_mi300.so`) está ativo e exporta
                `mk_lookup_compartilhado_estatisticas_anel`, consulta os contadores reais (`tokens_ativos_anel` e
                `trigramas_indexados`) em O(1) sob trava compartilhada C++; no backend Python, usa os contadores
                locais do anel.
        """
        with self._trava:
            if self._handle_nativo is not None and self._lib_nativa is not None:
                c_tokens = ctypes.c_uint64(0)
                c_trigramas = ctypes.c_uint64(0)
                c_consultas = ctypes.c_uint64(0)
                c_hits = ctypes.c_uint64(0)
                rc = int(
                    self._lib_nativa.mk_lookup_compartilhado_estatisticas_anel(
                        self._handle_nativo,
                        ctypes.byref(c_tokens),
                        ctypes.byref(c_trigramas),
                        ctypes.byref(c_consultas),
                        ctypes.byref(c_hits),
                    )
                )
                if rc != 0:
                    raise RuntimeError(
                        f"mk_lookup_compartilhado_estatisticas_anel falhou com rc={rc}"
                    )
                tokens_ativos = int(c_tokens.value)
                trigramas = int(c_trigramas.value)
            else:
                tokens_ativos = self._tokens_ativos_python
                trigramas = len(self._trigrama_pos)
            return {
                "backend": self.backend,
                "max_tokens_anel": self.max_tokens_anel,
                "tokens_ativos_anel": tokens_ativos,
                "trigramas_indexados": trigramas,
                "tokens_ingeridos": self._tokens_ingeridos,
                "lotes_ingeridos": self._lotes_ingeridos,
                "consultas": self._consultas,
                "hits": self._hits,
                "misses": self._misses,
                "ultimo_consulta_ms": round(self._ultimo_consulta_ms, 4),
                "threads_lookup": self.max_workers,
                "fechado": self._fechado,
            }


__all__ = [
    "GIB",
    "MIB",
    "PerfilRecursosHost",
    "EntradaPrefixoRAM",
    "CachePrefixoTier2RAM",
    "CarregadorShardsParalelo",
    "PoolPreprocessamentoCPU",
    "IndiceLookupCompartilhadoCPU",
    "dividir_texto_em_blocos_seguros",
]
