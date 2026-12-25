"""CPU e RAM do host a serviço dos motores.

- `PerfilRecursosHost`: núcleos e memória livres, respeitando o cgroup.
- `CachePrefixoTier2RAM`: cache de prefixos em RAM, com cópia DMA em stream própria.
- `CarregadorShardsParalelo`: leitura paralela dos shards `.safetensors`.
- `PoolPreprocessamentoCPU`: chat template e tokenização fora da thread da GPU.
- `IndiceLookupCompartilhadoCPU`: índice nativo de lookup entre conversas.

@package redline.engine.host_resources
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
import types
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


def travar_ram_do_processo() -> str:
    """Trava na RAM as páginas que o processo já usa e as que vier a usar.

    @return Linha de log em inglês, com aviso quando a trava falha ou quando o kernel ainda pode mover as páginas.
    @llmdoc O HIP não impede o kernel de mudar de lugar a memória fixada que a GPU lê. Quando ele move uma página para juntar
            espaço livre, o driver `amdgpu` suspende todas as filas do processo até refazer o mapa. Página travada só fica
            no lugar com `vm.compact_unevictable_allowed=0`. Chamar depois da carga: com os pesos ainda mapeados, os
            arquivos inteiros ficariam presos. A trava some com o processo.
    """
    t0 = time.perf_counter()
    # MCL_CURRENT | MCL_FUTURE | MCL_ONFAULT: trava cada página quando ela é usada, sem ocupar o que só está reservado.
    if ctypes.CDLL(None, use_errno=True).mlockall(1 | 2 | 4) != 0:
        return (
            f"WARNING: could not lock the host RAM of the worker ({os.strerror(ctypes.get_errno())}); raise the memlock limit, "
            "or generation can stall when the kernel moves memory"
        )
    linha = f"Host RAM locked in {time.perf_counter() - t0:.1f} s"
    try:
        movel = Path("/proc/sys/vm/compact_unevictable_allowed").read_text(encoding="ascii").strip() != "0"
    except OSError:
        movel = False  # kernel sem compactação de memória
    if movel:
        linha += (
            " | WARNING: the kernel can still move it and stall generation; "
            "set vm.compact_unevictable_allowed=0 with sysctl (see DEPLOY.md)"
        )
    return linha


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
            raise ValueError(f"reserva_ram_gb cannot be negative: {reserva_ram_gb!r}")
        if not (0.0 <= fracao_ram_cache <= 1.0):
            raise ValueError(f"fracao_ram_cache must be in [0.0, 1.0]: {fracao_ram_cache!r}")

        cpus_host = max(1, int(os.cpu_count() or 1))
        cgroup_limitado = False
        if override_cpus is not None:
            if int(override_cpus) < 1:
                raise ValueError(f"override_cpus must be >= 1: {override_cpus!r}")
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
                    f"override_ram_disp_bytes cannot be negative: {override_ram_disp_bytes!r}"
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
                    f"override_ram_total_bytes cannot be negative: {override_ram_total_bytes!r}"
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
        suf_cg = f" (cgroup of {self.cpus_host})" if self.cgroup_limitado else ""
        return (
            f"[host-resources] CPUs={self.cpus}{suf_cg} | "
            f"RAM free={self.ram_disponivel_bytes / GIB:.2f}/{self.ram_total_bytes / GIB:.2f} GiB | "
            f"Cache Tier2={self.orcamento_cache_ram_bytes / GIB:.2f} GiB "
            f"(reserve={self.reserva_ram_bytes / GIB:.1f} GiB, fraction={self.fracao_ram_cache:.2f}) | "
            f"threads: load={self.threads_carga_pesos}, tok={self.threads_tokenizacao}, "
            f"lookup={self.threads_lookup_cpu}"
        )

    def para_dict(self) -> dict[str, Any]:
        """Serializa o perfil de recursos em dicionário JSON-compatível para `/api/state`.

        @return Dicionário com métricas brutas (bytes) e derivadas (GiB) para telemetria.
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
    raise TypeError(f"Object has no tensor-compatible byte size: {type(tensor)!r}")


def _id_armazem(tensor: Any) -> int:
    """Identifica o armazenamento de um tensor, comum a todas as vistas dele.

    @param tensor Tensor PyTorch.
    @return Endereço do `StorageImpl`, válido enquanto alguma vista viver.
    """
    return int(tensor.untyped_storage()._cdata)


def _usos_do_armazem(tensor: Any) -> int:
    """Conta quantos tensores vivos apontam para o armazenamento de `tensor`, ele incluído.

    @param tensor Tensor PyTorch.
    @return Contagem de referências do `StorageImpl`; só serve comparada com outra leitura feita do mesmo jeito.
    """
    import torch

    return int(torch._C._storage_Use_Count(_id_armazem(tensor)))


@dataclass(eq=False)
class _SlabEmprestado:
    """Slab da reserva cedido a um checkpoint.

    @llmdoc `usos_base` é a contagem no empréstimo, sem nenhuma vista. `eventos` existe a partir do momento em que a última
            vista morreu.
    """

    slab: Any
    usos_base: int
    eventos: list[Any] | None = None

    def em_uso(self) -> bool:
        """Indica se alguma vista do slab ainda vive.

        @return `True` enquanto um motor ou uma entrada do cache guarda algum estado dele.
        """
        return self.eventos is None and _usos_do_armazem(self.slab) > self.usos_base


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
    em_conferencia: int = 0  # dono da gravação ainda não conferida; 0 = visível a todos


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
    em_conferencia: int = 0  # dono da gravação ainda não conferida; 0 = visível a todos
    mv_u32: memoryview | None = field(default=None, repr=False)
    slabs_emprestados: tuple[int, ...] = ()


BLOCO_PAGINAS_KV_TIER2_PADRAO = 64
TOKENS_POR_PAGINA_TIER2_PADRAO = 16
TAMANHO_SLAB_U8_TIER2_PADRAO = 32 * MIB
RESERVA_SLABS_U8_BYTES = 16 * GIB  # Formada na carga.
ALVO_OCIOSO_SLABS_U8_BYTES = 64 * GIB  # Slabs prontos que o motor ocioso acumula: em rajada quase não há folga.
ESPERA_OCIOSO_S = 0.02  # Sem pedido por este tempo, o motor está ocioso; em pedidos colados a reserva não cresce.
ALINHAMENTO_FATIA_SLAB_U8 = 256


def _alinhar_fatia_slab(nbytes: int) -> int:
    """Arredonda `nbytes` para cima até o alinhamento das fatias de slab.

    @param nbytes Quantidade de bytes.
    @return Múltiplo de `ALINHAMENTO_FATIA_SLAB_U8`.
    """
    return -(-nbytes // ALINHAMENTO_FATIA_SLAB_U8) * ALINHAMENTO_FATIA_SLAB_U8


@dataclass(eq=False)
class _SlabPinned:
    """Slab de memória fixada em uso: os bytes já fatiados, os blocos que saíram dele e quantos estão livres."""

    tensor: Any
    usado: int = 0
    blocos: int = 0
    livres: int = 0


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

    # Área na GPU por onde passam os lotes da volta da RAM: cabe um slab de KV ou os estados recorrentes do Qwen4.
    ESTAGIO_RESTAURACAO_BYTES = 64 * 1024 * 1024

    def __init__(
        self,
        orcamento_bytes: int,
        *,
        usar_pinned: bool = True,
        bloco_paginas_kv: int = BLOCO_PAGINAS_KV_TIER2_PADRAO,
        tokens_por_pagina: int = TOKENS_POR_PAGINA_TIER2_PADRAO,
        torch_mod: Any | None = None,
        tamanho_slab_u8_bytes: int = TAMANHO_SLAB_U8_TIER2_PADRAO,
    ) -> None:
        """Inicializa o cache Tier 2 em RAM respeitando o orçamento dinâmico.

        @param orcamento_bytes Limite máximo em bytes que o cache pode ocupar na RAM do host (`<= 0` desabilita).
        @param usar_pinned Se `True`, usa pool próprio de blocos fixos `pin_memory=True` e stream dedicada quando
                           tensores CUDA estiverem presentes.
        @param bloco_paginas_kv Quantidade fixa de páginas KV por bloco reciclável e deduplicável (padrão `64`).
        @param tokens_por_pagina Quantidade de tokens por página KV para hash de prefixo dos blocos (padrão `16`).
        @param torch_mod Módulo `torch` opcional (importado sob demanda se omitido).
        @param tamanho_slab_u8_bytes Tamanho de cada slab genérico `uint8` pinado (padrão `32 MiB`).
        @return None
        @llmdoc Não inicializa o contexto CUDA no construtor; stream e pinagem
                só são ativadas sob demanda após o contexto CUDA já estar inicializado.
        """
        self._orcamento_bytes = max(0, int(orcamento_bytes))
        self._usar_pinned = bool(usar_pinned)
        self._bloco_paginas_kv = max(1, int(bloco_paginas_kv))
        self._tokens_por_pagina = max(1, int(tokens_por_pagina))
        self._torch = torch_mod
        self._trava = threading.RLock()

        # Estruturas LRU + índice por chave de hash com suporte seguro a colisões.
        self._seq_id = 0
        self._geracao_indice = 0
        self._lru: OrderedDict[int, EntradaPrefixoRAM] = OrderedDict()
        self._indice: dict[tuple[bytes, int], list[int]] = {}
        self._contagem_tamanhos: dict[int, int] = {}

        # Memória fixada do cache. `_slabs_u8_prontos` é a reserva ainda inteira; `_slabs_em_uso` são os slabs já
        # fatiados em blocos; `_pool_blocos_livres` guarda, por `(forma, dtype)`, os blocos devolvidos.
        # `_origem_bloco[id(bloco)] = (slab, tensor_tipado, idx)` permite recompor slabs e fundir cópias D2H.
        # `_bytes_pool_alocados` cresce na carga, com o motor ocioso e, com a reserva seca, no próprio pedido.
        self._tamanho_slab_u8 = max(4096, int(tamanho_slab_u8_bytes))
        self._reserva_slabs = RESERVA_SLABS_U8_BYTES // self._tamanho_slab_u8
        self._alvo_ocioso_slabs = ALVO_OCIOSO_SLABS_U8_BYTES // self._tamanho_slab_u8
        self._max_slabs = 0
        self._bytes_pool_alocados = 0
        self._slabs_u8_prontos: list[Any] = []
        self._slabs_em_uso: dict[int, _SlabPinned] = {}
        self._slab_aberto: _SlabPinned | None = None
        self._pool_blocos_livres: dict[tuple[tuple[int, ...], Any], list[Any]] = {}
        self._origem_bloco: dict[int, tuple[_SlabPinned, Any, int]] = {}
        # Slabs emprestados a checkpoints dos motores, por identidade do armazenamento. A reserva os mantém consigo e os
        # retoma quando a última vista morre; `_slabs_em_entradas` conta os que já pertencem a entradas do cache.
        self._slabs_emprestados: dict[int, _SlabEmprestado] = {}
        self._slabs_em_entradas = 0
        self._blocos_reusados_pool = 0
        self._slabs_u8_preaquecidos_total = 0
        self._slabs_u8_consumidos_total = 0
        self._encerrado = False

        # Cache O(1) de último prefixo hasheado (evita re-hashear 7–10 multi-checkpoints `16k..112k` do mesmo slot).
        self._cache_prefixo_hash: tuple[tuple[int, ...], memoryview, int, list[Any], list[Any]] | None = None

        # Índice de deduplicação de blocos KV cheios por conteúdo/prefixo (refcount seguro sob `_trava`).
        self._blocos_compartilhados: dict[tuple[Any, ...], _BlocoKVCompartilhado] = {}
        self._dedup_hits = 0
        self._bytes_economizados_dedup_total = 0
        self._eids_em_conferencia: list[int] = []

        # Stream dedicada para DMA assíncrono H2D/D2H (criada sob demanda) e anel pré-fixado de índices de páginas.
        self._stream_copia: Any | None = None
        self._estagio_restauracao: Any | None = None
        self._trava_estagio = threading.Lock()
        self._ring_idx_paginas_pin: dict[str, Any] | None = None
        self._trava_ring_idx = threading.Lock()

        # Telemetria acumulada.
        self._bytes_usados = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._ultimo_restore_ms = 0.0
        self._eventos_restore_pendentes: deque[tuple[Any, Any, float]] = deque(maxlen=8)
        self._bytes_transferidos_h2d = 0
        self._bytes_transferidos_d2h = 0

    @property
    def geracao_indice(self) -> int:
        """Contador monotônico incrementado a cada mutação na visibilidade do índice de prefixos Tier 2.

        @return Inteiro `>= 0` para invalidação O(1) de sondagens memoizadas pelo escalonador.
        @llmdoc Incrementado sob `self._trava` em inserções, remoções/expulsões e confirmações de conferência.
        """
        return self._geracao_indice

    def _atualizar_ultimo_restore_pendente_locked(self) -> None:
        """Resolve sem bloquear o tempo real de DMA H2D de restaurações assíncronas já concluídas na GPU.

        @return None
        @llmdoc Deve ser chamada sob `self._trava`. Consulta `ev_fim.query()` na fila `_eventos_restore_pendentes`
                e atualiza `self._ultimo_restore_ms` com `prep_ms + ev_ini.elapsed_time(ev_fim)` assim que o DMA
                PCIe termina, evitando reportar apenas a latência de enfileiramento na CPU em `sincronizar=False`.
        """
        while self._eventos_restore_pendentes:
            ev_ini, ev_fim, prep_ms = self._eventos_restore_pendentes[0]
            try:
                fn_query = getattr(ev_fim, "query", None)
                if callable(fn_query) and not bool(fn_query()):
                    break
                self._eventos_restore_pendentes.popleft()
                fn_elapsed = getattr(ev_ini, "elapsed_time", None)
                if callable(fn_elapsed):
                    gpu_ms = max(0.0, float(fn_elapsed(ev_fim)))
                    self._ultimo_restore_ms = prep_ms + gpu_ms
            except Exception:
                self._eventos_restore_pendentes.popleft()

    def _obter_torch(self) -> Any:
        """Obtém o módulo `torch` configurado ou realiza importação tardia.

        @return Módulo `torch`.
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

    def _criar_indice_paginas_gpu(
        self,
        paginas: Sequence[int],
        dispositivo: Any,
        stream_alvo: Any | None = None,
    ) -> Any:
        """Materializa um tensor `int64` de índices de páginas em `dispositivo` via anel pré-fixado na carga (`0` `hipHostMalloc` em runtime).

        @param paginas Sequência de índices físicos de páginas KV.
        @param dispositivo Dispositivo de destino (`torch.device` CUDA/ROCm ou CPU).
        @param stream_alvo Stream CUDA/ROCm opcional que consumirá o tensor de índices.
        @return Tensor 1D `torch.long` em `dispositivo`.
        @llmdoc Copia os índices para o anel CPU pré-fixado em `reservar_na_carga` (`8 × 65.536` `int64` = `4 MiB`,
                protegido por `cuda.Event` por slot) e transfere com `non_blocking=True` na stream ativa, eliminando
                tanto `hipMemcpy` H2D síncrono quanto `hipHostMalloc`/`hipHostFree` em tempo de execução.
        """
        t = self._obter_torch()
        n = len(paginas)
        ring = self._ring_idx_paginas_pin
        if (
            ring is not None
            and 0 < n <= int(ring["cap"])
            and str(dispositivo) != "cpu"
        ):
            cuda = getattr(t, "cuda", None)
            if cuda is not None and callable(getattr(cuda, "current_stream", None)):
                with self._trava_ring_idx:
                    ring_cur = self._ring_idx_paginas_pin
                    if ring_cur is not None and n <= int(ring_cur["cap"]):
                        n_slots = int(ring_cur["n_slots"])
                        slot = int(ring_cur["cursor"])
                        ring_cur["cursor"] = (slot + 1) % n_slots
                        ev_prev = ring_cur["eventos"][slot]
                        if ev_prev is not None:
                            q_fn = getattr(ev_prev, "query", None)
                            if not (callable(q_fn) and bool(q_fn())):
                                sync_fn = getattr(ev_prev, "synchronize", None)
                                if callable(sync_fn):
                                    sync_fn()
                        ring_cur["pin_np"][slot, :n] = paginas
                        fatia_pin = ring_cur["pin"][slot, :n]
                        st_eff = stream_alvo if stream_alvo is not None else cuda.current_stream()
                        with cuda.stream(st_eff):
                            idx_gpu = t.empty((n,), dtype=t.long, device=dispositivo)
                            idx_gpu.copy_(fatia_pin, non_blocking=True)
                            ev_novo = ring_cur["pool_eventos"][slot]
                            if ev_novo is not None:
                                ev_novo.record(st_eff)
                                ring_cur["eventos"][slot] = ev_novo
                        if stream_alvo is not None and _eh_tensor_cuda(idx_gpu):
                            _registrar_stream_seguro(idx_gpu, stream_alvo)
                        return idx_gpu
        idx_gpu = t.as_tensor(paginas, dtype=t.long, device=dispositivo)
        if stream_alvo is not None and _eh_tensor_cuda(idx_gpu):
            _registrar_stream_seguro(idx_gpu, stream_alvo)
        return idx_gpu

    def _copiar_pares_d2h_coalescidos(
        self,
        pares: Sequence[tuple[Any, Any]],
        stream: Any,
    ) -> None:
        """Executa cópias D2H `non_blocking=True` em `stream` fundindo fatias vizinhas de slabs contíguos.

        @param pares Sequência de pares `(destino_cpu_pinned, origem_gpu)` já associados a `stream`.
        @param stream Stream CUDA/ROCm ativa onde as cópias serão enfileiradas.
        @return None
        @llmdoc Colapsa 60+ tensores recorrentes adjacentes (staging HBM3 contíguo -> slabs pinados `32 MiB`) em
                1–3 transferências D2H contíguas, reduzindo drasticamente lançamentos `__amd_rocclr_copyBuffer` com
                `HSA_ENABLE_SDMA=0` e mantendo fallback individual transparente para tensores avulsos ou mocks.
        """
        if not pares:
            return
        t = self._obter_torch()
        itens_fundiveis: list[tuple[int, int, int, int, int, Any, Any, Any, Any]] = []
        pares_avulsos: list[tuple[Any, Any]] = []
        tensor_cls = getattr(t, "Tensor", None)
        for destino, origem in pares:
            _registrar_stream_seguro(origem, stream)
            pode_inspecionar = (
                tensor_cls is not None
                and isinstance(destino, tensor_cls)
                and isinstance(origem, tensor_cls)
                and destino.is_contiguous()
                and origem.is_contiguous()
            )
            if not pode_inspecionar:
                pares_avulsos.append((destino, origem))
                continue
            nb_d = _nbytes_tensor(destino)
            nb_o = _nbytes_tensor(origem)
            if nb_d <= 0 or nb_d != nb_o:
                pares_avulsos.append((destino, origem))
                continue
            arm_d = destino.untyped_storage()
            arm_o = origem.untyped_storage()
            ini_arm_d = int(arm_d.data_ptr())
            ini_arm_o = int(arm_o.data_ptr())
            ptr_d = int(destino.data_ptr())
            ptr_o = int(origem.data_ptr())
            itens_fundiveis.append((ini_arm_d, ptr_d, ini_arm_o, ptr_o, nb_d, arm_d, arm_o, destino, origem))

        if itens_fundiveis:
            itens_fundiveis.sort(key=lambda x: (x[0], x[1]))
            inf_mode = getattr(t, "inference_mode", None)
            i = 0
            n_it = len(itens_fundiveis)
            while i < n_it:
                ini_d, base_d, ini_o, base_o, nb0, arm_d0, arm_o0, dst0, orig0 = itens_fundiveis[i]
                fim_d = base_d + nb0
                fim_o = base_o + nb0
                j = i + 1
                while j < n_it:
                    ini_dj, ptr_dj, ini_oj, ptr_oj, nbj, _ad, _ao, _dj, _oj = itens_fundiveis[j]
                    gap_d = ptr_dj - fim_d
                    gap_o = ptr_oj - fim_o
                    if (
                        ini_dj == ini_d
                        and ini_oj == ini_o
                        and gap_d == gap_o
                        and 0 <= gap_d < ALINHAMENTO_FATIA_SLAB_U8
                    ):
                        fim_d = ptr_dj + nbj
                        fim_o = ptr_oj + nbj
                        j += 1
                    else:
                        break
                if j - i == 1:
                    dst0.copy_(orig0, non_blocking=True)
                else:
                    tam_lote = fim_d - base_d
                    with inf_mode(False) if callable(inf_mode) else contextlib.nullcontext():
                        fatia_dst = t.empty((0,), dtype=t.uint8, device="cpu").set_(
                            arm_d0, base_d - ini_d, (tam_lote,)
                        )
                        fatia_orig = t.empty((0,), dtype=t.uint8, device=orig0.device).set_(
                            arm_o0, base_o - ini_o, (tam_lote,)
                        )
                    _registrar_stream_seguro(fatia_orig, stream)
                    fatia_dst.copy_(fatia_orig, non_blocking=True)
                i = j
        for destino, origem in pares_avulsos:
            destino.copy_(origem, non_blocking=True)

    def copiar_para_ram(
        self,
        pares: Sequence[tuple[Any, Any]],
        *,
        evento_espera: Any | None = None,
    ) -> Any:
        """Copia tensores da GPU para memória fixada na stream de cópia, sem parar a stream corrente.

        @param pares Pares `(destino na RAM, origem na GPU)`. A origem não pode mudar até o evento: quem chama passa um
               buffer de staging, ou um tensor que ninguém mais escreve.
        @param evento_espera Evento CUDA/ROCm opcional já gravado na stream produtora; quando omitido (`None`),
               sincroniza a stream de cópia com `torch.cuda.current_stream()`.
        @return Evento que marca o fim das cópias.
        @llmdoc Funde automaticamente fatias vizinhas que compartilham o mesmo armazenamento contíguo tanto na RAM
                (slabs de `emprestar_estados`) quanto no buffer de staging HBM3, colapsando dezenas de micro-DMAs D2H
                em 1–2 transferências PCIe contíguas sem bloquear a stream principal.
        """
        t = self._obter_torch()
        stream = self._obter_stream_copia()
        if evento_espera is not None:
            stream.wait_event(evento_espera)
        else:
            stream.wait_stream(t.cuda.current_stream())

        with t.cuda.stream(stream):
            self._copiar_pares_d2h_coalescidos(pares, stream)
        evento = t.cuda.Event()
        evento.record(stream)
        return evento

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

    def _alocar_host(self, forma: tuple[int, ...], dtype: Any) -> Any:
        """Aloca um tensor em RAM comum do host, fora do modo de inferência.

        @param forma Tupla de dimensões do tensor.
        @param dtype Tipo de dado PyTorch.
        @return Tensor recém-alocado na CPU.
        """
        t = self._obter_torch()
        inf_mode = getattr(t, "inference_mode", None)
        with inf_mode(False) if callable(inf_mode) else contextlib.nullcontext():
            return t.empty(forma, dtype=dtype, device="cpu")

    @staticmethod
    def _fontes_entrada_todas_fixadas(entrada: EntradaPrefixoRAM) -> bool:
        """Verifica se 100% dos tensores CPU de `entrada` estão em memória fixada (`is_pinned() == True`).

        @param entrada Snapshot em RAM Tier 2 prestes a ser restaurado via DMA.
        @return `True` somente quando todos os blocos KV, estados recorrentes e `h_alvo_ultimo` são `pinned`.
        @llmdoc Garante segurança estrita para substituir `sincronizar_entrada` bloqueante na CPU por `wait_event`
                na `stream_copia` durante `restaurar_slot_gpu(..., sincronizar=False)`.
        """
        def _eh_fixado(obj: Any) -> bool:
            fn = getattr(obj, "is_pinned", None)
            return bool(callable(fn) and fn())

        for nome, src_kv in entrada.kv_paginas.items():
            blocos = (entrada.kv_blocos_pool.get(nome) if entrada.kv_blocos_pool else None) or [src_kv]
            for b in blocos:
                if not _eh_fixado(b):
                    return False
        for src_est in entrada.estados_gdn_ple.values():
            if not _eh_fixado(src_est):
                return False
        if entrada.h_alvo_ultimo is not None and not _eh_fixado(entrada.h_alvo_ultimo):
            return False
        return True

    @staticmethod
    def _encadear_espera_entrada_em_stream(entrada: EntradaPrefixoRAM, stream_alvo: Any) -> None:
        """Ordena `stream_alvo` após todos os eventos D2H/H2D pendentes de `entrada` sem bloquear a CPU.

        @param entrada Entrada de cache Tier 2 fixada para leitura.
        @param stream_alvo Stream CUDA/ROCm (`stream_copia`) onde as leituras H2D serão enfileiradas.
        @return None
        @llmdoc Limpa eventos já concluídos (`ev.query() == True`) e encadeia `stream_alvo.wait_event(ev)` nos que
                ainda estão em voo, preservando ordenação D2H->H2D e dominância de `evento_leitura` com 0 ms de stall CPU.
        """
        wait_fn = getattr(stream_alvo, "wait_event", None)
        if not callable(wait_fn):
            return

        def _aguardar_ou_limpar(ev: Any) -> bool:
            if ev is None:
                return True
            q_fn = getattr(ev, "query", None)
            if callable(q_fn) and bool(q_fn()):
                return True
            wait_fn(ev)
            return False

        ev_princ = entrada.evento_copia
        if ev_princ is not None:
            if _aguardar_ou_limpar(ev_princ):
                entrada.evento_copia = None
                entrada.evento_estados_copia = None
                for blk in entrada.blocos_kv_compartilhados:
                    if blk.evento_copia is ev_princ:
                        blk.evento_copia = None
        elif entrada.evento_estados_copia is not None:
            if _aguardar_ou_limpar(entrada.evento_estados_copia):
                entrada.evento_estados_copia = None
        for blk in entrada.blocos_kv_compartilhados:
            if blk.evento_copia is not None and _aguardar_ou_limpar(blk.evento_copia):
                blk.evento_copia = None
            if blk.evento_leitura is not None and _aguardar_ou_limpar(blk.evento_leitura):
                blk.evento_leitura = None
        if entrada.evento_leitura is not None and _aguardar_ou_limpar(entrada.evento_leitura):
            entrada.evento_leitura = None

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

    def _custo_bloco_pinned(self, forma: tuple[int, ...], elem_size: int) -> int:
        """Calcula os bytes que um bloco ocupa dentro de um slab, com o alinhamento de `256 B`.

        @param forma Forma exata do bloco fixo.
        @param elem_size Tamanho em bytes de cada elemento.
        @return Quantidade inteira de bytes contabilizados no orçamento.
        """
        nbytes = int(elem_size)
        for d in forma:
            nbytes *= int(d)
        return _alinhar_fatia_slab(max(1, nbytes))

    def _devolver_blocos_pool_locked(
        self,
        blocos: Sequence[tuple[tuple[tuple[int, ...], Any], Any]],
    ) -> None:
        """Devolve blocos ao pool livre interno, prontos para reuso na mesma forma (A7).

        @param blocos Lista de pares `((forma, dtype), tensor_bloco)` a reciclar.
        @return None
        @llmdoc Deve ser chamada sob `self._trava` somente após a sincronização do evento DMA da entrada.
                Empilha em ordem invertida para que `.pop()` devolva views consecutivas do mesmo slab em ordem
                crescente `[0, 1, ...]`, preservando fusão DMA D2H de 32 blocos em reuso.
        """
        for chave_bloco, bloco in reversed(blocos):
            self._pool_blocos_livres.setdefault(chave_bloco, []).append(bloco)
            origem = self._origem_bloco.get(id(bloco))
            if origem is not None:
                origem[0].livres += 1

    def _tirar_do_pool_locked(self, chave_bloco: tuple[tuple[int, ...], Any]) -> Any | None:
        """Retira do pool livre um bloco da forma pedida.

        @param chave_bloco Par `(forma, dtype)`.
        @return Tensor do bloco ou `None` quando não há bloco livre dessa forma.
        @llmdoc Deve ser chamada sob `self._trava`.
        """
        fila = self._pool_blocos_livres.get(chave_bloco)
        if not fila:
            return None
        bloco = fila.pop()
        if not fila:
            del self._pool_blocos_livres[chave_bloco]
        origem = self._origem_bloco.get(id(bloco))
        if origem is not None:
            origem[0].livres -= 1
        self._blocos_reusados_pool += 1
        return bloco

    def _posicao_no_slab(self, bloco: Any) -> tuple[int, int]:
        """Chave de ordenação que junta os blocos do mesmo lote, na ordem em que estão no slab.

        @param bloco Bloco fatiado de um slab.
        @return Par `(identidade do lote, índice no lote)`.
        """
        _slab, tipado, idx_k = self._origem_bloco[id(bloco)]
        return id(tipado), idx_k

    def _recompor_slabs_livres_locked(self) -> bool:
        """Devolve à reserva os slabs cujos blocos estão todos livres, para servirem a qualquer forma.

        @return `True` se pelo menos um slab voltou à reserva.
        @llmdoc Deve ser chamada sob `self._trava`. Não aloca nem libera memória do host.
        """
        livres = {sid for sid, slab in self._slabs_em_uso.items() if slab.livres == slab.blocos}
        if not livres:
            return False
        for chave_bloco, fila in list(self._pool_blocos_livres.items()):
            ficam: list[Any] = []
            for bloco in fila:
                origem = self._origem_bloco.get(id(bloco))
                if origem is not None and id(origem[0]) in livres:
                    del self._origem_bloco[id(bloco)]
                else:
                    ficam.append(bloco)
            if ficam:
                self._pool_blocos_livres[chave_bloco] = ficam
            else:
                del self._pool_blocos_livres[chave_bloco]
        for sid in livres:
            slab = self._slabs_em_uso.pop(sid)
            if self._slab_aberto is slab:
                self._slab_aberto = None
            self._slabs_u8_prontos.append(slab.tensor)
        return True

    def _bytes_na_reserva_locked(self) -> int:
        """Soma os bytes ainda não fatiados: slabs prontos e a sobra do slab aberto.

        @return Bytes disponíveis sem expulsar entradas.
        @llmdoc Deve ser chamada sob `self._trava`.
        """
        sobra = self._tamanho_slab_u8 - self._slab_aberto.usado if self._slab_aberto is not None else 0
        return len(self._slabs_u8_prontos) * self._tamanho_slab_u8 + sobra

    def emprestar_estados(self, formas: Mapping[str, tuple[tuple[int, ...], Any, int]]) -> dict[str, Any] | None:
        """Empresta memória fixada da reserva para os estados recorrentes de um checkpoint.

        @param formas Mapa `{nome: (forma, dtype, bytes)}` dos estados.
        @return Mapa `{nome: tensor}` sobre slabs inteiros da reserva, ou `None` se não há como liberar o bastante.
        @llmdoc Ninguém devolve os slabs: quando a última vista morre, `_recolher_emprestados_locked` os recupera.
                Com a reserva seca, cresce até o teto do cache; no teto, expulsa as entradas mais antigas.
        """
        cap = self._tamanho_slab_u8
        lugares: list[tuple[str, tuple[int, ...], Any, int, int, int]] = []
        qtd_slabs, usado = 0, cap
        for nome, (forma, dtype, nbytes) in formas.items():
            if nbytes > cap:
                return None
            if cap - usado < nbytes:
                qtd_slabs += 1
                usado = 0
            lugares.append((nome, forma, dtype, nbytes, qtd_slabs - 1, usado))
            usado = _alinhar_fatia_slab(usado + nbytes)
        with self._trava:
            if qtd_slabs * cap > self._bytes_ao_alcance_locked():
                return None
            while len(self._slabs_u8_prontos) < qtd_slabs:
                if (
                    self._recolher_emprestados_locked()
                    or self._recompor_slabs_livres_locked()
                    or self._crescer_ate_o_teto_locked()
                ):
                    continue
                if not self._lru:
                    return None
                self._remover_entrada_id_locked(next(iter(self._lru)), contar_eviction=True)
            slabs = [self._slabs_u8_prontos.pop() for _ in range(qtd_slabs)]
            for slab in slabs:
                self._slabs_emprestados[_id_armazem(slab)] = _SlabEmprestado(slab, _usos_do_armazem(slab))
        with self._obter_torch().inference_mode(False):
            return {
                nome: slabs[k][ini : ini + nbytes].view(dtype).reshape(forma)
                for nome, forma, dtype, nbytes, k, ini in lugares
            }

    def _recolher_emprestados_locked(self) -> bool:
        """Traz de volta à reserva os slabs emprestados que ninguém mais usa.

        @return `True` se pelo menos um slab voltou.
        @llmdoc Deve ser chamada sob `self._trava`. O motor solta um checkpoint sem avisar, talvez com cópia ainda na fila
                da GPU: o slab solto só volta depois que a stream corrente e a de cópia passam do ponto em que ele foi visto.
        """
        voltou = False
        for cdata, emprestimo in list(self._slabs_emprestados.items()):
            if emprestimo.eventos is None:
                if emprestimo.em_uso():
                    continue
                cuda = self._obter_torch().cuda
                emprestimo.eventos = []
                for stream in (cuda.current_stream(), self._stream_copia):
                    if stream is not None:
                        evento = cuda.Event()
                        evento.record(stream)
                        emprestimo.eventos.append(evento)
            if all(evento.query() for evento in emprestimo.eventos):
                del self._slabs_emprestados[cdata]
                self._slabs_u8_prontos.append(emprestimo.slab)
                voltou = True
        return voltou

    def _bytes_ao_alcance_locked(self) -> int:
        """Soma a memória que o cache consegue juntar crescendo até o teto e expulsando entradas.

        @return Bytes do teto, menos os slabs emprestados que ainda estão com as vagas.
        @llmdoc Deve ser chamada sob `self._trava`. Impede esvaziar o cache por um pedido que não caberia mesmo assim.
        """
        nas_vagas = max(0, sum(e.em_uso() for e in self._slabs_emprestados.values()) - self._slabs_em_entradas)
        return (self._max_slabs - nas_vagas) * self._tamanho_slab_u8

    def _alocar_slab_locked(self) -> bool:
        """Aloca um slab de memória fixada e o põe na reserva.

        @return `True` em sucesso; `False` quando o sistema recusa mais memória fixada, e o teto passa a ser o atual.
        @llmdoc Único ponto do cache que chama `hipHostMalloc`, cerca de 6 ms por slab com a GPU parada. A carga e o motor
                ocioso alocam adiantado; um pedido só chega aqui com a reserva seca e o cache abaixo do teto.
        """
        t = self._obter_torch()
        inf_mode = getattr(t, "inference_mode", None)
        try:
            with inf_mode(False) if callable(inf_mode) else contextlib.nullcontext():
                slab = t.empty((self._tamanho_slab_u8,), dtype=t.uint8, device="cpu", pin_memory=True)
        except RuntimeError:
            self._max_slabs = self._bytes_pool_alocados // self._tamanho_slab_u8
            return False
        self._slabs_u8_prontos.append(slab)
        self._slabs_u8_preaquecidos_total += 1
        self._bytes_pool_alocados += self._tamanho_slab_u8
        return True

    def _crescer_ate_o_teto_locked(self) -> bool:
        """Aloca um slab se o cache ainda está abaixo do teto.

        @return `True` se alocou; `False` no teto, quando só resta expulsar.
        @llmdoc Deve ser chamada sob `self._trava`.
        """
        return self._bytes_pool_alocados // self._tamanho_slab_u8 < self._max_slabs and self._alocar_slab_locked()

    def reservar_na_carga(self, perfil: PerfilRecursosHost) -> str:
        """Forma a reserva de memória fixada do cache, uma vez, antes do primeiro pedido.

        @param perfil Perfil do host lido agora; a folga é a RAM disponível menos a preservada para o sistema.
        @return Linha de log em inglês, com aviso quando a reserva fica menor que `RESERVA_SLABS_U8_BYTES`.
        @llmdoc Sem folga para a reserva inteira, o teto do cache também cai para a folga.
        """
        t0 = time.perf_counter()
        folga = max(0, perfil.ram_disponivel_bytes - perfil.reserva_ram_bytes)
        aviso_ring_idx_pin = ""
        with self._trava:
            self._max_slabs = min(self._orcamento_bytes, folga) // self._tamanho_slab_u8
            alvo = min(self._reserva_slabs, self._max_slabs)
            while len(self._slabs_u8_prontos) < alvo and self._alocar_slab_locked():
                pass
            reservado = self._bytes_pool_alocados
            if self._usar_pinned and self._ring_idx_paginas_pin is None and self._max_slabs > 0:
                t = self._obter_torch()
                cuda = getattr(t, "cuda", None)
                if (
                    isinstance(t, types.ModuleType)
                    and cuda is not None
                    and callable(getattr(cuda, "is_available", None))
                    and cuda.is_available()
                ):
                    inf_mode = getattr(t, "inference_mode", None)
                    try:
                        n_slots_idx = 8
                        cap_idx = 65536
                        with inf_mode(False) if callable(inf_mode) else contextlib.nullcontext():
                            pin_idx = t.empty((n_slots_idx, cap_idx), dtype=t.long, device="cpu", pin_memory=True)
                        ev_cls = getattr(cuda, "Event", None)
                        pool_evs = [ev_cls() if callable(ev_cls) else None for _ in range(n_slots_idx)]
                        with self._trava_ring_idx:
                            self._ring_idx_paginas_pin = {
                                "n_slots": n_slots_idx,
                                "cap": cap_idx,
                                "cursor": 0,
                                "pin": pin_idx,
                                "pin_np": pin_idx.numpy(),
                                "pool_eventos": pool_evs,
                                "eventos": [None] * n_slots_idx,
                            }
                            self._aviso_ring_idx_pin = ""
                    except (RuntimeError, MemoryError, OSError, TypeError, ValueError) as exc:
                        aviso_ring_idx_pin = f"{type(exc).__name__}: {exc}"
                        self._aviso_ring_idx_pin = aviso_ring_idx_pin
        linha = f"Tier-2 RAM reserve: {reservado / GIB:.1f} GiB pinned in {time.perf_counter() - t0:.1f} s"
        if reservado < RESERVA_SLABS_U8_BYTES:
            linha += (
                f" | WARNING: wanted {RESERVA_SLABS_U8_BYTES / GIB:.0f} GiB, "
                f"host has {folga / GIB:.1f} GiB to spare; older prefixes will be evicted sooner"
            )
        if aviso_ring_idx_pin:
            linha += (
                f" | WARNING: failed to pin page-index ring ({aviso_ring_idx_pin}); "
                "falling back to synchronous unpinned index copies"
            )
        return linha

    def crescer_no_ocioso(self) -> bool:
        """Aloca um slab adiantado, até `ALVO_OCIOSO_SLABS_U8_BYTES` prontos ou o teto; só o escalonador ocioso chama.

        @return `True` se alocou um slab e ainda pode haver outro a repor.
        @llmdoc Confere que a stream do escalonador e a de cópia terminaram, para nunca mapear memória com a GPU em uso.
                Um slab leva cerca de 6 ms, que é o atraso máximo de um pedido que chegue no meio da alocação.
        """
        with self._trava:
            total = self._bytes_pool_alocados // self._tamanho_slab_u8
            if self._encerrado or total >= self._max_slabs:
                return False
            if len(self._slabs_u8_prontos) < self._alvo_ocioso_slabs:
                self._recolher_emprestados_locked()
                self._recompor_slabs_livres_locked()
            if len(self._slabs_u8_prontos) >= self._alvo_ocioso_slabs:
                return False
            if not self._obter_torch().cuda.current_stream().query():
                return False
            if self._stream_copia is not None and not self._stream_copia.query():
                return False
            return self._alocar_slab_locked()

    def _descartar_reserva_locked(self) -> None:
        """Libera de volta ao sistema os slabs sem bloco em uso.

        @return None
        @llmdoc Só no encerramento do motor: desmapear memória fixada com pedido em andamento é proibido.
        """
        self._recompor_slabs_livres_locked()
        # Os emprestados saem da conta: o PyTorch os libera quando a última vista morrer.
        self._bytes_pool_alocados -= len(self._slabs_emprestados) * self._tamanho_slab_u8
        self._slabs_emprestados.clear()
        with self._trava_ring_idx:
            teve_ring_idx = self._ring_idx_paginas_pin is not None
            self._ring_idx_paginas_pin = None
        if self._slabs_u8_prontos or teve_ring_idx:
            self._bytes_pool_alocados -= len(self._slabs_u8_prontos) * self._tamanho_slab_u8
            self._slabs_u8_prontos.clear()
            self._liberar_cache_host_pinned()

    def fechar(self) -> None:
        """Encerra a reserva e libera os slabs sem bloco em uso.

        @return None
        @llmdoc Idempotente e segura para múltiplas chamadas no encerramento do motor.
        """
        with self._trava:
            self._encerrado = True
            self._atualizar_ultimo_restore_pendente_locked()
            self._eventos_restore_pendentes.clear()
            self._descartar_reserva_locked()

    def _liberar_cache_host_pinned(self) -> None:
        """Libera blocos soltos do `CachingHostAllocator` pinned sem sincronizar a GPU (A11).

        @return None
        @llmdoc Invoca exclusivamente `_C._host_emptyCache()` (ou `_C._accelerator_emptyHostCache()`) para devolver
                RAM pinned liberada ao SO sem chamar `torch.cuda.empty_cache()`.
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

    def _planejar_blocos_locked(
        self,
        grupos: Mapping[tuple[tuple[int, ...], Any], tuple[int, int]],
    ) -> dict[tuple[tuple[int, ...], Any], tuple[int, list[tuple[bool, int]]]] | None:
        """Decide de onde sai cada bloco, sem alterar nada: pool livre da forma, slab aberto ou slab pronto.

        @param grupos Mapa `{(forma, dtype): (quantidade, bytes_por_bloco)}`.
        @return `{(forma, dtype): (do_pool, [(abre_slab, blocos_no_lote), ...])}` ou `None` se a reserva não basta.
        @llmdoc Deve ser chamada sob `self._trava`. `_adquirir_blocos_pinned_locked` executa o plano na mesma ordem.
        """
        cap = self._tamanho_slab_u8
        usado = self._slab_aberto.usado if self._slab_aberto is not None else cap
        prontos = len(self._slabs_u8_prontos)
        plano: dict[tuple[tuple[int, ...], Any], tuple[int, list[tuple[bool, int]]]] = {}
        for chave_b, (qtd, bytes_b) in grupos.items():
            do_pool = min(qtd, len(self._pool_blocos_livres.get(chave_b, ())))
            falta = qtd - do_pool
            lotes: list[tuple[bool, int]] = []
            while falta > 0:
                abre = (cap - usado) < bytes_b
                if abre:
                    if prontos == 0:
                        return None
                    prontos -= 1
                    usado = 0
                lote = min(falta, (cap - usado) // bytes_b)
                usado = _alinhar_fatia_slab(usado + lote * bytes_b)
                lotes.append((abre, lote))
                falta -= lote
            plano[chave_b] = (do_pool, lotes)
        return plano

    def _fatiar_slab_locked(
        self, chave_bloco: tuple[tuple[int, ...], Any], bytes_bloco: int, abre: bool, lote: int
    ) -> list[Any]:
        """Fatia `lote` blocos contíguos do slab aberto, abrindo antes um slab da reserva quando pedido.

        @param chave_bloco Par `(forma, dtype)` dos blocos.
        @param bytes_bloco Bytes exatos de um bloco.
        @param abre Se `True`, tira um slab da reserva e passa a fatiar nele.
        @param lote Quantidade de blocos.
        @return Views na ordem do slab.
        @llmdoc Deve ser chamada sob `self._trava`, com o lote já conferido por `_planejar_blocos_locked`.
        """
        if abre:
            self._slab_aberto = _SlabPinned(self._slabs_u8_prontos.pop())
            self._slabs_em_uso[id(self._slab_aberto)] = self._slab_aberto
        slab = self._slab_aberto
        assert slab is not None
        forma, dtype = chave_bloco
        fim = slab.usado + lote * bytes_bloco
        tipado = slab.tensor[slab.usado : fim].view(dtype).view((lote,) + forma)
        slab.usado = _alinhar_fatia_slab(fim)
        slab.blocos += lote
        self._slabs_u8_consumidos_total += 1
        views = [tipado[k] for k in range(lote)]
        for k, vw in enumerate(views):
            self._origem_bloco[id(vw)] = (slab, tipado, k)
        return views

    def _adquirir_blocos_pinned_locked(
        self,
        requisicoes_blocos: Sequence[tuple[tuple[int, ...], Any, int]],
        *,
        meta_slab_out: dict[int, tuple[Any, int]] | None = None,
    ) -> list[tuple[tuple[tuple[int, ...], Any], Any]] | None:
        """Adquire todos os blocos fixados de uma entrada.

        @param requisicoes_blocos Sequência de `(forma, dtype, elem_size)` para cada bloco necessário.
        @param meta_slab_out Mapa opcional preenchido com `{id(bloco): (tensor_slab, idx_no_slab)}`, para fundir cópias
               DMA D2H de blocos vizinhos na Fase 2.
        @return Lista de pares `((forma, dtype), tensor)` na ordem pedida, ou `None` se a entrada não cabe no teto.
        @llmdoc Ordem: blocos livres da mesma forma, slabs da reserva, slabs recompostos, memória nova até o teto e só
                então expulsão. Refazer o prefill de uma conversa expulsa custa segundos; um slab, cerca de 6 ms.
        """
        grupos: dict[tuple[tuple[int, ...], Any], tuple[int, int]] = {}
        for forma, dtype, elem_size in requisicoes_blocos:
            bytes_b = int(elem_size)
            for d in forma:
                bytes_b *= int(d)
            qtd, _ = grupos.get((forma, dtype), (0, 0))
            grupos[(forma, dtype)] = (qtd + 1, max(1, bytes_b))
        # Entrada que não cabe nem com o cache vazio não pode expulsar as outras.
        if any(b > self._tamanho_slab_u8 for _q, b in grupos.values()) or (
            sum(q * b for q, b in grupos.values()) > self._bytes_ao_alcance_locked()
        ):
            return None

        plano = self._planejar_blocos_locked(grupos)
        while plano is None:
            if not (
                self._recolher_emprestados_locked()
                or self._recompor_slabs_livres_locked()
                or self._crescer_ate_o_teto_locked()
            ):
                if not self._lru:
                    return None
                self._remover_entrada_id_locked(next(iter(self._lru)), contar_eviction=True)
            plano = self._planejar_blocos_locked(grupos)

        inf_mode = getattr(self._obter_torch(), "inference_mode", None)
        filas: dict[tuple[tuple[int, ...], Any], list[Any]] = {}
        with inf_mode(False) if callable(inf_mode) else contextlib.nullcontext():
            for chave_b, (do_pool, lotes) in plano.items():
                fila = [self._tirar_do_pool_locked(chave_b) for _ in range(do_pool)]
                # Blocos expulsos voltam um a um; na ordem do slab, os vizinhos saem de novo em uma cópia D2H só.
                fila.sort(key=self._posicao_no_slab)
                for abre, lote in lotes:
                    fila += self._fatiar_slab_locked(chave_b, grupos[chave_b][1], abre, lote)
                fila.reverse()
                filas[chave_b] = fila
        adquiridos: list[tuple[tuple[tuple[int, ...], Any], Any]] = []
        for forma, dtype, _elem_size in requisicoes_blocos:
            bloco = filas[(forma, dtype)].pop()
            if meta_slab_out is not None:
                _slab, tipado, idx_k = self._origem_bloco[id(bloco)]
                meta_slab_out[id(bloco)] = (tipado, idx_k)
            adquiridos.append(((forma, dtype), bloco))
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
        if entrada.slabs_emprestados:
            # `sincronizar_entrada` já esperou as cópias: sem outra vista viva, o slab serve na hora.
            entrada.estados_gdn_ple = {}
            for cdata in entrada.slabs_emprestados:
                emprestimo = self._slabs_emprestados.get(cdata)
                if emprestimo is not None and emprestimo.eventos is None and not emprestimo.em_uso():
                    del self._slabs_emprestados[cdata]
                    self._slabs_u8_prontos.append(emprestimo.slab)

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
        self._geracao_indice += 1
        self._slabs_em_entradas -= len(entrada.slabs_emprestados)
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
        if mv_valido:
            assert mv_tokens is not None
            chave = _hash_mv_u32_para_chave(mv_tokens, n_tok)
        else:
            tokens_tupla, raw_b = _normalizar_tokens_e_bytes(tokens)
            chave = (hashlib.blake2b(raw_b, digest_size=16).digest(), n_tok)

        tag_req = str(tag_caminho_dedup or "")
        pos_min = max(0, int(pos_prefill_puro_min))
        with self._trava:
            eids = self._indice.get(chave)
            if not eids:
                return False
            for eid in eids:
                ent = self._lru.get(eid)
                if ent is None or ent.expulsa or ent.em_conferencia:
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
        em_conferencia: int = 0,
    ) -> EntradaPrefixoRAM | None:
        """Salva snapshot completo de um slot em RAM (Tier 2) com deduplicação KV por hash/refcount, LRU e DMA.

        @param tokens Sequência exata de IDs de tokens comprometidos do prefixo.
        @param kv_paginas Mapa `{nome: tensor}` das páginas KV (compactado para `0..n_pags-1` via `paginas_usadas`).
        @param estados_gdn_ple Mapa `{nome: tensor}` dos estados recorrentes GDN e PLE do slot. Com páginas KV na GPU,
                               os estados que já estão na CPU são retidos por referência, sem cópia: o chamador não
                               pode mais escrever neles.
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
        @param em_conferencia Número do dono, maior que zero, quando o prefill ainda não foi conferido: a entrada e os
                              blocos novos ficam fora das buscas e da deduplicação dos outros até ele chamar
                              `confirmar_conferencia`. Com `0`, valem para todos na hora.
        @return `EntradaPrefixoRAM` armazenada ou `None` quando o cache está desabilitado, sem tokens ou excede o
                orçamento total.
        @llmdoc Invariante de grade canônica e escopo intra-slot: todo bloco KV cheio (`bloco_paginas_kv` páginas)
                compartilhado globalmente precisa estar contido estritamente em `[0, pos_prefill_puro)` com a
                mesma `tag_caminho_dedup` (`c16384`, `c4096` ou `c4096_c16384`). Blocos cheios além de
                `pos_prefill_puro` só podem ser deduplicados quando `tag_intra_slot` está preenchido com um
                identificador único da mesma geração/despejo de slot (mesmas páginas físicas imutáveis), sob
                namespace isolado `"intra::" + tag_intra_slot`, mantendo `EntradaPrefixoRAM.pos_prefill_puro`
                restrito ao limite global. Blocos novos e estados recorrentes são copiados via stream dedicada
                com `non_blocking=True` em GPU, para blocos da reserva fixada.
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
                    raise ValueError(f"Page index out of range [0, {total_disp}): {p_err}")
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
                        self._custo_bloco_pinned(forma_cheia, elem_sz)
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
                                self._custo_bloco_pinned(forma_b, elem_sz)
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
            custo_e = self._custo_bloco_pinned(forma_e, elem_sz) if eh_cuda_e else _nbytes_tensor(src_est)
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
            custo_h = self._custo_bloco_pinned(forma_h, elem_sz_h) if eh_cuda_h else _nbytes_tensor(h_alvo_ultimo)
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
        meta_slab_pinned: dict[int, tuple[Any, int]] = {}
        with self._trava:
            # 1a. Fixa refcount dos blocos compartilhados já existentes antes de remover duplicata ou evictar LRU.
            requisicoes_pinned_novas: list[tuple[tuple[int, ...], Any, int]] = []
            novos_indices_kv: list[tuple[str, int, tuple[Any, ...] | None, tuple[tuple[int, ...], Any], bytes, tuple[int, ...], int]] = []
            bytes_novos_necessarios = bytes_priv_est_h
            bytes_slab_u8_disp = self._bytes_na_reserva_locked()
            reservas_pool_exato: dict[tuple[tuple[int, ...], Any], int] = {}

            for nome, _tensor_kv, _forma_src, n_p, blocos_tensor in plano_kv_meta:
                for bi, p_ini, p_fim, qtd, forma_b, dt_b, es_b, custo_b, chave_dedup, dig_prev, toks_loc, cauda_fallback_cheia in blocos_tensor:
                    blk_hit: _BlocoKVCompartilhado | None = None
                    if chave_dedup is not None:
                        cand = self._blocos_compartilhados.get(chave_dedup)
                        if (
                            cand is not None
                            and cand.pinned == bool(usar_dma)
                            and cand.hash_prev == dig_prev
                            and cand.em_conferencia in (0, em_conferencia)
                        ):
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
                            elif bytes_slab_u8_disp >= custo_b:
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
                idx_total = self._criar_indice_paginas_gpu(pags_norm, dev_kv, stream_alvo)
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
                            pares_est_d2h: list[tuple[Any, Any]] = []
                            for nome, src_est, _fe, _de, _ee, _ce, eh_cuda_e in plano_est:
                                if not eh_cuda_e:
                                    continue
                                chave_pool, dst = adquiridos_pinned_todos[pos_est_cuda]
                                pos_est_cuda += 1
                                pares_est_d2h.append((dst, src_est.detach()))
                                estados_ram[nome] = dst
                                blocos_fixos_privados.append((chave_pool, dst))
                            if h_alvo_ultimo is not None and eh_cuda_h:
                                chave_pool, h_ram = adquiridos_pinned_todos[pos_est_cuda]
                                pos_est_cuda += 1
                                h_det = h_alvo_ultimo.detach()
                                pares_est_d2h.append((h_ram, h_det))
                                blocos_fixos_privados.append((chave_pool, h_ram))
                            if not pares_est_d2h:
                                return False
                            self._copiar_pares_d2h_coalescidos(pares_est_d2h, stream_copia)
                            return True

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
                                kv_ram[nome] = self._alocar_host(forma_src, tensor_kv.dtype)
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
                                nonlocal run_slab, run_idx0, run_cnt, bytes_copiados_d2h_reais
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
                            kv_ram[nome] = self._alocar_host(forma_src, tensor_kv.dtype)
                            kv_blocos_pool[nome] = []
                            continue
                        lista_bl = [decisoes_kv[(nome, bi)][1].tensor for bi, *_rest in blocos_tensor]
                        kv_blocos_pool[nome] = lista_bl
                        kv_ram[nome] = lista_bl[0][:n_p] if len(lista_bl) == 1 else lista_bl

                # 2d. Estados que já estão na CPU (checkpoints do slot) passam a ser da entrada, sem cópia.
                for nome, src_est, _fe, _de, _ee, _ce, eh_cuda_e in plano_est:
                    if not eh_cuda_e:
                        estados_ram[nome] = src_est.detach()
                if h_alvo_ultimo is not None and not eh_cuda_h:
                    h_ram = h_alvo_ultimo.detach()
            else:
                for nome, tensor_kv, forma_src, n_p, blocos_tensor in plano_kv_meta:
                    if n_p == 0:
                        kv_ram[nome] = self._alocar_host(forma_src, tensor_kv.dtype)
                        continue
                    src_det = tensor_kv.detach()
                    if len(blocos_tensor) == 1 and blocos_tensor[0][8] is None:
                        # Caminho CPU direto sem deduplicação de blocos (100% compatível com layout legado).
                        dst = self._alocar_host(forma_src, tensor_kv.dtype)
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
                            dst_b = self._alocar_host(forma_b, dt_b)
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
                    dst = self._alocar_host(forma_e, dt_e)
                    dst.copy_(src_est.detach(), non_blocking=False)
                    estados_ram[nome] = dst
                if h_alvo_ultimo is not None:
                    h_ram = self._alocar_host(
                        tuple(h_alvo_ultimo.shape), h_alvo_ultimo.dtype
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
                if adquiridos_pinned_todos:
                    self._devolver_blocos_pool_locked(adquiridos_pinned_todos)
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
                    and existente_blk.em_conferencia in (0, em_conferencia)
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
                        em_conferencia=em_conferencia,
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
                em_conferencia=em_conferencia,
                mv_u32=_criar_mv_u32_entrada(tokens_tupla, raw_bytes_toks),
            )

            if self._slabs_emprestados:
                armazens = {_id_armazem(e) for e in estados_ram.values()}
                entrada.slabs_emprestados = tuple(armazens & self._slabs_emprestados.keys())
                self._slabs_em_entradas += len(entrada.slabs_emprestados)
            self._seq_id += 1
            eid = self._seq_id
            self._lru[eid] = entrada
            self._geracao_indice += 1
            if em_conferencia:
                self._eids_em_conferencia.append(eid)
            self._indice.setdefault(chave, []).append(eid)
            tam = len(tokens_tupla)
            self._contagem_tamanhos[tam] = self._contagem_tamanhos.get(tam, 0) + 1
            self._bytes_usados += bytes_incrementais_final
            self._bytes_transferidos_d2h += bytes_copiados_d2h_reais
            self._dedup_hits += dedup_hits_nesta
            self._bytes_economizados_dedup_total += bytes_econ_nesta

        return entrada

    def confirmar_conferencia(self, dono: int) -> None:
        """Torna visíveis as entradas que `dono` gravou com `em_conferencia` e os blocos KV que elas criaram.

        @param dono O mesmo número passado em `em_conferencia` ao gravar.
        @return None
        @llmdoc Chamada pelo motor depois de conferir que o prefill terminou com estado finito. O que outro prefill gravou, e
                ainda está parado entre dois pedaços, continua em conferência.
        """
        with self._trava:
            restantes: list[int] = []
            confirmou = False
            for eid in self._eids_em_conferencia:
                entrada = self._lru.get(eid)
                if entrada is None:
                    continue
                if entrada.em_conferencia != dono:
                    restantes.append(eid)
                    continue
                entrada.em_conferencia = 0
                confirmou = True
                for bloco in entrada.blocos_kv_compartilhados:
                    bloco.em_conferencia = 0
            self._eids_em_conferencia = restantes
            if confirmou:
                self._geracao_indice += 1

    def descartar_prefixos(self, prompt_ids: Sequence[int]) -> int:
        """Remove toda entrada cujos tokens são prefixo de `prompt_ids`, inclusive as que estão em conferência.

        @param prompt_ids Tokens do pedido que falhou.
        @return Quantidade de entradas removidas.
        @llmdoc O pedido repetido recomeça do zero: nem o que ele gravou nem o prefixo de onde ele partiu sobram. Blocos
                KV que outras entradas também usam continuam vivos pelo `refcount`.
        """
        prompt = tuple(prompt_ids)
        with self._trava:
            eids = [
                eid
                for eid, ent in self._lru.items()
                if len(ent.tokens) <= len(prompt)
                and ent.tokens[-1] == prompt[len(ent.tokens) - 1]
                and ent.tokens == prompt[: len(ent.tokens)]
            ]
            for eid in eids:
                self._remover_entrada_id_locked(eid, contar_eviction=False)
            self._eids_em_conferencia = [eid for eid in self._eids_em_conferencia if eid in self._lru]
        return len(eids)

    def confirmar_hit_sondado(
        self,
        entrada: EntradaPrefixoRAM | None,
        *,
        contar_hit: bool = True,
        atualizar_lru: bool = True,
    ) -> bool:
        """Confirma em O(1) uma entrada previamente sondada sem repetir conversão, hash ou comparação de tokens.

        @param entrada Entrada devolvida por uma sondagem recente de `buscar_melhor_prefixo`.
        @param contar_hit Se `True`, contabiliza o acerto em `self._hits`.
        @param atualizar_lru Se `True`, promove a entrada ao fim do `OrderedDict` LRU.
        @return `True` se a entrada continua viva e visível no cache; `False` se foi expulsa ou está em conferência.
        @llmdoc Permite que `_selecionar_slot` reaproveite em O(1) o resultado já validado pela sondagem de
                coalescência do escalonador sem re-hashear nem recomparar prefixos de até 128k+ tokens.
        """
        if entrada is None:
            return False
        with self._trava:
            if entrada.expulsa or entrada.em_conferencia:
                return False
            eids = self._indice.get(entrada.chave)
            if not eids:
                return False
            for eid in eids:
                if self._lru.get(eid) is entrada:
                    if atualizar_lru:
                        self._lru.move_to_end(eid)
                    self._hits += contar_hit
                    return True
            return False

    def buscar_melhor_prefixo(
        self,
        prompt_ids: Sequence[int],
        min_tokens: int = 0,
        contar_miss: bool = True,
        contar_hit: bool = True,
        atualizar_lru: bool = True,
        mv_prompt_u32: memoryview | None = None,
    ) -> EntradaPrefixoRAM | None:
        """Busca a entrada em RAM com o maior prefixo comum exato em `(min_tokens, len(prompt_ids))`.

        @param prompt_ids Sequência completa de IDs de tokens do prompt recebido.
        @param min_tokens Limite inferior exclusivo (`0` por padrão); apenas entradas com
                          `min_tokens < len(entrada.tokens) < len(prompt_ids)` são consideradas.
        @param contar_miss Se `True` (padrão), contabiliza em `self._misses` quando não houver acerto;
                           passe `False` em sondagens oportunistas após acerto HBM3 para evitar misses espúrios.
        @param contar_hit Passe `False` quando a busca só estima o tamanho da leitura e outra virá na admissão.
        @param atualizar_lru Se `True` (padrão), move a entrada encontrada para o fim do LRU; passe `False` em
                             sondagens somente-leitura do escalonador para não perturbar a ordem de expulsão.
        @param mv_prompt_u32 `memoryview` `uint32` (`format == 'I'`) opcional do prompt para conversão e `memcmp` em C.
        @return `EntradaPrefixoRAM` com maior `min_tokens < len(entrada.tokens) < len(prompt_ids)` satisfazendo
                `list(entrada.tokens) == list(prompt_ids[:len(entrada.tokens)])`, ou `None` em caso de miss.
        @llmdoc Curto-circuita em O(1) antes de converter `prompt_ids` quando o cache está vazio ou sem prefixos
                em `(min_tokens, len(prompt_ids))`, converte apenas o prefixo `[:max_n]` necessário a velocidade C
                (NumPy/`memoryview` quando disponível) e compara em `memcmp` C via `entrada.mv_u32` (A12/A13).
        """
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

        # Passada incremental O(max_n) fora da trava: usa conversão vetorizada em C quando `mv_prompt_u32` ou NumPy
        # está disponível, mantendo fallback `array('q')` 100% compatível com iteráveis arbitrários e IDs 64-bit.
        mv_u32_valido = (
            mv_prompt_u32 is not None
            and isinstance(mv_prompt_u32, memoryview)
            and mv_prompt_u32.format == "I"
            and mv_prompt_u32.ndim == 1
            and mv_prompt_u32.c_contiguous
            and len(mv_prompt_u32) >= max_n
        )
        arr64_np: Any = None
        buf_q: Any = None
        if mv_u32_valido and _np is not None:
            assert mv_prompt_u32 is not None
            arr32 = _np.frombuffer(mv_prompt_u32, dtype=_np.uint32, count=max_n)
            arr64_np = _np.ascontiguousarray(arr32, dtype="<i8")
            raw_bytes = memoryview(arr64_np).cast("B")
        elif _np is not None and isinstance(prompt_ids, (list, tuple)):
            try:
                fatia_seq = prompt_ids if len(prompt_ids) == max_n else prompt_ids[:max_n]
                cand64 = _np.ascontiguousarray(_np.asarray(fatia_seq, dtype="<i8"))
                if cand64.ndim == 1 and cand64.shape[0] == max_n:
                    arr64_np = cand64
                    raw_bytes = memoryview(arr64_np).cast("B")
                else:
                    raw_bytes = memoryview(b"")
            except (OverflowError, TypeError, ValueError):
                arr64_np = None
                raw_bytes = memoryview(b"")
        else:
            raw_bytes = memoryview(b"")

        if arr64_np is None:
            fatia_iter = prompt_ids[:max_n] if isinstance(prompt_ids, (list, tuple)) else itertools.islice(prompt_ids, max_n)
            buf_q = buf = array.array("q", fatia_iter)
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
        chaves_por_tam: list[tuple[int, tuple[bytes, int]]] = []
        pos_ant = 0
        for n in tamanhos_asc:
            hasher.update(raw_bytes[pos_ant * 8 : n * 8])
            chaves_por_tam.append((n, (hasher.digest(), n)))
            pos_ant = n

        mv_u32_lazy: memoryview | None = mv_prompt_u32 if mv_u32_valido else None
        mv_u32_tentado = mv_u32_valido

        def _prefixo_igual_entrada(entrada: EntradaPrefixoRAM, n_cmp: int) -> bool:
            nonlocal mv_u32_lazy, mv_u32_tentado
            ent_mv = entrada.mv_u32
            if ent_mv is not None and len(ent_mv) == n_cmp:
                if not mv_u32_tentado:
                    mv_u32_tentado = True
                    if arr64_np is not None and _np is not None:
                        if int(arr64_np.min()) >= 0 and int(arr64_np.max()) <= 0xFFFFFFFF:
                            arr32_c = _np.ascontiguousarray(arr64_np, dtype=_np.uint32)
                            mv_c = memoryview(arr32_c)
                            mv_u32_lazy = mv_c if mv_c.format == "I" else mv_c.cast("B").cast("I")
                    elif buf_q is not None:
                        try:
                            arr_u = array.array("I", buf_q)
                            if arr_u.itemsize == 4:
                                mv_u32_lazy = memoryview(arr_u)
                        except (OverflowError, TypeError, ValueError):
                            mv_u32_lazy = None
                if mv_u32_lazy is not None:
                    return (
                        ent_mv[0] == mv_u32_lazy[0]
                        and ent_mv[n_cmp - 1] == mv_u32_lazy[n_cmp - 1]
                        and ent_mv[n_cmp >> 1] == mv_u32_lazy[n_cmp >> 1]
                        and ent_mv == mv_u32_lazy[:n_cmp]
                    )
            if isinstance(prompt_ids, tuple):
                return entrada.tokens == prompt_ids[:n_cmp]
            if buf_q is not None:
                return all(a == b for a, b in zip(entrada.tokens, buf_q))
            assert arr64_np is not None
            return entrada.tokens == tuple(arr64_np[:n_cmp].tolist())

        with self._trava:
            for n, chave in reversed(chaves_por_tam):
                ids = self._indice.get(chave)
                if not ids:
                    continue
                for eid in ids:
                    entrada = self._lru[eid]
                    if entrada.em_conferencia:
                        continue
                    if len(entrada.tokens) == n and _prefixo_igual_entrada(entrada, n):
                        if atualizar_lru:
                            self._lru.move_to_end(eid)
                        self._hits += contar_hit
                        return entrada

            if contar_miss:
                self._misses += 1
            return None

    def reservar_estagio_restauracao(self) -> None:
        """Reserva na GPU, na carga, a área por onde passam os lotes da restauração H2D.

        @return None
        @llmdoc Feita uma vez: em serviço, um pedido de HBM que não coubesse faria o ROCr mexer nas filas em uso.
        """
        if self._estagio_restauracao is not None or self._orcamento_bytes <= 0 or not self._usar_pinned:
            return
        t = self._obter_torch()
        cuda = getattr(t, "cuda", None)
        if cuda is not None and cuda.is_available():
            inf_mode = getattr(t, "inference_mode", None)
            with inf_mode(False) if callable(inf_mode) else contextlib.nullcontext():
                self._estagio_restauracao = t.empty((self.ESTAGIO_RESTAURACAO_BYTES,), dtype=t.uint8, device="cuda:0")

    def _copiar_lotes_h2d(self, pecas: list[tuple[Any, Any]]) -> None:
        """Leva peças da RAM para a GPU juntando as vizinhas na memória do host em uma cópia só.

        @param pecas Pares `(origem, gravar)`: tensor contíguo na CPU, de até `ESTAGIO_RESTAURACAO_BYTES`, e a função que
               recebe a mesma peça já na GPU e a grava no destino.
        @return None
        @llmdoc Cada cópia H2D custa de 20 a 50 us de despacho, qualquer que seja o tamanho. Aqui a quantidade delas depende
                dos blocos contíguos na RAM, e não da fragmentação das páginas de destino. Chamar dentro da stream de cópia:
                a ordem dela permite reusar o estágio de um lote para o outro, e a trava impede que duas voltas se misturem.
        """
        t = self._obter_torch()
        self.reservar_estagio_restauracao()
        estagio = self._estagio_restauracao
        cap = int(estagio.numel())
        fila = sorted(((int(src.data_ptr()), _nbytes_tensor(src), src, gravar) for src, gravar in pecas), key=lambda x: x[0])
        with self._trava_estagio:
            i = 0
            while i < len(fila):
                base, nb, src, _ = fila[i]
                arm = src.untyped_storage()
                ini_arm = int(arm.data_ptr())
                fim = base + nb
                j = i + 1
                while (
                    j < len(fila)
                    and fila[j][0] - fim < 4096
                    and fila[j][0] + fila[j][1] - base <= cap
                    and int(fila[j][2].untyped_storage().data_ptr()) == ini_arm
                ):
                    fim = max(fim, fila[j][0] + fila[j][1])
                    j += 1
                lote = t.empty((0,), dtype=t.uint8).set_(arm, base - ini_arm, (fim - base,))
                estagio[: fim - base].copy_(lote, non_blocking=True)
                for ptr, nb_p, src_p, gravar in fila[i:j]:
                    gravar(estagio[ptr - base : ptr - base + nb_p].view(src_p.dtype).view(src_p.shape))
                i = j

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
                raise LookupError("Tier 2 entry evicted before restore; treat as a miss")
            entrada.leitores_ativos += 1
            if entrada.blocos_kv_compartilhados:
                blocos_comp_fixados = list(entrada.blocos_kv_compartilhados)
                for blk in blocos_comp_fixados:
                    blk.leitores_ativos += 1

        evento_h2d_pendente: Any | None = None
        try:
            pags_dst: list[int] | None = None
            if paginas_destino is not None:
                pags_dst = [int(p) for p in paginas_destino]
                if len(pags_dst) < entrada.num_paginas:
                    raise ValueError(
                        f"insufficient paginas_destino: got {len(pags_dst)}, "
                        f"required {entrada.num_paginas}"
                    )
                pags_dst = pags_dst[: entrada.num_paginas]
                if pags_dst and min(pags_dst) < 0:
                    raise ValueError(f"paginas_destino contains a negative index: {min(pags_dst)}")

            max_pag_dst = max(pags_dst) if pags_dst else -1
            for nome in entrada.kv_paginas:
                if nome not in kv_destino:
                    raise KeyError(f"Destination KV tensor missing in Tier 2 restore: {nome!r}")
                if pags_dst is not None and max_pag_dst >= int(kv_destino[nome].shape[0]):
                    raise ValueError(
                        f"paginas_destino out of bounds for {nome!r}: "
                        f"max={max_pag_dst} >= shape[0]={kv_destino[nome].shape[0]}"
                    )
            for nome in entrada.estados_gdn_ple:
                if nome not in estados_gdn_ple_destino:
                    raise KeyError(f"Destination GDN/PLE tensor missing in Tier 2 restore: {nome!r}")

            destinos_checar: list[Any] = [kv_destino[n] for n in entrada.kv_paginas] + [
                estados_gdn_ple_destino[n] for n in entrada.estados_gdn_ple
            ]
            if h_alvo_destino is not None:
                destinos_checar.append(h_alvo_destino)
            usar_dma = self._usar_dma_cuda(destinos_checar)
            esperar_d2h_na_gpu = bool(
                usar_dma and not sincronizar and self._fontes_entrada_todas_fixadas(entrada)
            )
            if not esperar_d2h_na_gpu:
                # Garante na CPU que a gravação D2H original da entrada foi concluída antes de lê-la.
                self.sincronizar_entrada(entrada)

            t0 = time.perf_counter()
            bytes_copiados = 0
            h_restaurado: Any | None = None

            def _copias_na_cpu() -> Any:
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
                                fatia_src[off_r : off_r + qtd_r]
                            )
                        return
                    dev_dst = dst_kv.device
                    idx_total = idx_dst_por_device.get(dev_dst)
                    if idx_total is None:
                        t_idx = self._obter_torch()
                        idx_total = t_idx.as_tensor(pags_dst, dtype=t_idx.long, device=dev_dst)
                        idx_dst_por_device[dev_dst] = idx_total
                    idx_sub = idx_total[p_ini:p_fim]
                    if fatia_src.device != dev_dst or fatia_src.dtype != dst_kv.dtype:
                        fatia_gpu = fatia_src.to(
                            device=dev_dst,
                            dtype=dst_kv.dtype,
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
                                dst_kv[p_ini:p_fim].copy_(fatia_src)
                            else:
                                _restaurar_fatia_kv_em_paginas(dst_kv, fatia_src, p_ini, p_fim)
                            bytes_copiados += _nbytes_tensor(fatia_src)
                    else:
                        n_p = int(src_kv.shape[0]) if getattr(src_kv, "ndim", 0) >= 1 else 0
                        if n_p > 0:
                            if pags_dst is None:
                                alvo = dst_kv[:n_p] if int(dst_kv.shape[0]) > n_p else dst_kv
                                alvo.copy_(src_kv)
                            else:
                                _restaurar_fatia_kv_em_paginas(dst_kv, src_kv, 0, n_p)
                        bytes_copiados += _nbytes_tensor(src_kv)

                for nome, src_est in entrada.estados_gdn_ple.items():
                    dst_raw = estados_gdn_ple_destino[nome]
                    if slot_id is not None:
                        if getattr(dst_raw, "ndim", 0) != getattr(src_est, "ndim", 0) + 1:
                            raise ValueError(
                                f"Incompatible dimension when restoring state {nome!r} in slot {slot_id}: "
                                f"destination={tuple(dst_raw.shape)}, source={tuple(src_est.shape)}"
                            )
                        slot_i = int(slot_id)
                        if slot_i < 0 or slot_i >= int(dst_raw.shape[0]):
                            raise ValueError(
                                f"slot_id={slot_i} out of range [0, {int(dst_raw.shape[0])}) for {nome!r}"
                            )
                        dst_est = dst_raw[slot_i]
                    else:
                        if tuple(dst_raw.shape) != tuple(src_est.shape):
                            raise ValueError(
                                f"Incompatible shape when restoring state {nome!r}: "
                                f"destination={tuple(dst_raw.shape)}, source={tuple(src_est.shape)}"
                            )
                        dst_est = dst_raw
                    dst_est.copy_(src_est)
                    bytes_copiados += _nbytes_tensor(src_est)

                if entrada.h_alvo_ultimo is None:
                    return None
                bytes_copiados += _nbytes_tensor(entrada.h_alvo_ultimo)
                if h_alvo_destino is not None:
                    h_alvo_destino.copy_(entrada.h_alvo_ultimo)
                    return h_alvo_destino

                # Infere dispositivo a partir dos destinos disponíveis e devolve cópia isolada.
                dispositivo = None
                for cand in destinos_checar:
                    if cand is not None and hasattr(cand, "device"):
                        dispositivo = cand.device
                        break
                if dispositivo is not None and str(dispositivo) != "cpu":
                    return entrada.h_alvo_ultimo.to(device=dispositivo)
                return entrada.h_alvo_ultimo.clone()

            def _copias_em_lotes(stream_alvo: Any) -> Any:
                """Monta as peças da entrada (KV por trecho contíguo na RAM e um estado por peça) e as envia em lotes."""
                nonlocal bytes_copiados
                t = self._obter_torch()
                cap = self.ESTAGIO_RESTAURACAO_BYTES
                pecas: list[tuple[Any, Any]] = []
                idx_dst: Any = None
                runs_h2d_cache: dict[tuple[int, int], list[tuple[int, int, int]]] = {}

                def _gravar_kv(dst_kv: Any, p_ini: int, p_fim: int) -> Any:
                    nonlocal idx_dst
                    qtd_f = p_fim - p_ini
                    if pags_dst is None:
                        return dst_kv[p_ini:p_fim].copy_
                    chave_r = (p_ini, p_fim)
                    runs = runs_h2d_cache.get(chave_r)
                    if runs is None:
                        runs = _agrupar_runs_contiguos(pags_dst[p_ini:p_fim])
                        runs_h2d_cache[chave_r] = runs
                    if len(runs) == 1:
                        _off0, pag0, qtd0 = runs[0]
                        return dst_kv[pag0 : pag0 + qtd0].copy_
                    if (
                        len(runs) <= _MAX_RUNS_RESTORE_DIRETO
                        or qtd_f >= len(runs) * _MIN_MEDIA_RUN_RESTORE_DIRETO
                        or not hasattr(dst_kv, "index_copy_")
                    ):
                        runs_tup = tuple(runs)

                        def _copiar_runs(peca: Any, rs: tuple[tuple[int, int, int], ...] = runs_tup) -> None:
                            for off_r, pag_r, qtd_r in rs:
                                dst_kv[pag_r : pag_r + qtd_r].copy_(peca[off_r : off_r + qtd_r])

                        return _copiar_runs
                    if idx_dst is None:
                        idx_dst = self._criar_indice_paginas_gpu(pags_dst, dst_kv.device, stream_alvo)
                    idx = idx_dst[p_ini:p_fim]
                    return lambda peca, ix=idx: dst_kv.index_copy_(0, ix, peca)

                for nome, src_kv in entrada.kv_paginas.items():
                    blocos = (entrada.kv_blocos_pool.get(nome) if entrada.kv_blocos_pool else None) or [src_kv]
                    # A14: só as páginas salvas daquele tensor; o resto do último bloco nunca foi escrito.
                    resta = sum(int(b.shape[0]) for b in blocos)
                    if len(blocos) > 1:
                        resta = min(resta, int(entrada.num_paginas), int(entrada.kv_num_paginas_por_tensor.get(nome, resta)))
                    else:
                        resta = min(resta, int(src_kv.shape[0]))
                    trechos: list[list[int]] = []  # [bloco, primeira página no bloco, ponteiro, páginas]
                    for bi, b in enumerate(blocos):
                        qtd = min(resta, int(b.shape[0]))
                        if qtd <= 0:
                            break
                        resta -= qtd
                        nb_pag = _nbytes_tensor(b) // int(b.shape[0])
                        max_pag = cap // nb_pag
                        ptr, arm = int(b.data_ptr()), int(b.untyped_storage().data_ptr())
                        if trechos:
                            b_ant, _o, ptr_ant, n_ant = trechos[-1]
                            if (
                                ptr == ptr_ant + n_ant * nb_pag
                                and n_ant + qtd <= max_pag
                                and int(blocos[b_ant].untyped_storage().data_ptr()) == arm
                            ):
                                trechos[-1][3] += qtd
                                continue
                        for o in range(0, qtd, max_pag):
                            trechos.append([bi, o, ptr + o * nb_pag, min(max_pag, qtd - o)])
                    p_ini = 0
                    dst_kv = kv_destino[nome]
                    for bi, o, _ptr, n in trechos:
                        b = blocos[bi]
                        por_pag = int(b.numel()) // int(b.shape[0])
                        origem = t.empty((0,), dtype=b.dtype).set_(
                            b.untyped_storage(), int(b.storage_offset()) + o * por_pag, (n, *b.shape[1:])
                        )
                        pecas.append((origem, _gravar_kv(dst_kv, p_ini, p_ini + n)))
                        bytes_copiados += _nbytes_tensor(origem)
                        p_ini += n

                for nome, src_est in entrada.estados_gdn_ple.items():
                    dst_est = estados_gdn_ple_destino[nome]
                    if slot_id is not None:
                        dst_est = dst_est[int(slot_id)]
                    if tuple(dst_est.shape) != tuple(src_est.shape):
                        raise ValueError(
                            f"Incompatible shape when restoring state {nome!r} in slot {slot_id}: "
                            f"destination={tuple(dst_est.shape)}, source={tuple(src_est.shape)}"
                        )
                    pecas.append((src_est, dst_est.copy_))
                    bytes_copiados += _nbytes_tensor(src_est)
                self._copiar_lotes_h2d(pecas)

                h_ram = entrada.h_alvo_ultimo
                if h_ram is None:
                    return None
                bytes_copiados += _nbytes_tensor(h_ram)
                if h_alvo_destino is not None:
                    return h_alvo_destino.copy_(h_ram, non_blocking=True)
                return h_ram.to(device=destinos_checar[0].device, non_blocking=True)

            evento_ini_h2d_async: Any | None = None
            prep_ms_async = 0.0
            if usar_dma:
                t = self._obter_torch()
                stream_copia = self._obter_stream_copia()
                if esperar_d2h_na_gpu:
                    self._encadear_espera_entrada_em_stream(entrada, stream_copia)
                stream_copia.wait_stream(t.cuda.current_stream())
                prep_ms_async = (time.perf_counter() - t0) * 1000.0
                with t.cuda.stream(stream_copia):
                    if not sincronizar:
                        try:
                            evento_ini_h2d_async = t.cuda.Event(enable_timing=True)
                        except TypeError:
                            evento_ini_h2d_async = t.cuda.Event()
                        evento_ini_h2d_async.record(stream_copia)
                    h_restaurado = _copias_em_lotes(stream_copia)
                    if not sincronizar:
                        try:
                            evento_h2d = t.cuda.Event(enable_timing=True)
                        except TypeError:
                            evento_h2d = t.cuda.Event()
                    else:
                        evento_h2d = t.cuda.Event()
                    evento_h2d.record(stream_copia)
                if sincronizar:
                    evento_h2d.synchronize()
                else:
                    evento_h2d_pendente = evento_h2d
                    t.cuda.current_stream().wait_event(evento_h2d)
            else:
                h_restaurado = _copias_na_cpu()

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._trava:
                self._atualizar_ultimo_restore_pendente_locked()
                if usar_dma and not sincronizar and evento_ini_h2d_async is not None and evento_h2d_pendente is not None:
                    self._eventos_restore_pendentes.append((evento_ini_h2d_async, evento_h2d_pendente, prep_ms_async))
                    self._atualizar_ultimo_restore_pendente_locked()
                    if self._ultimo_restore_ms <= 0.0 and not callable(getattr(evento_ini_h2d_async, "elapsed_time", None)):
                        self._ultimo_restore_ms = elapsed_ms
                else:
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

    def restaurar_estados_lote_gpu(
        self,
        estados_cpu: Mapping[str, Any],
        estados_gpu: Mapping[str, Any],
        *,
        slot_id: int | None = None,
        sincronizar: bool = False,
        torch_mod: Any | None = None,
    ) -> Any | None:
        """Restaura estados recorrentes da RAM fixada para um slot na GPU consolidando slabs vizinhos em lotes H2D.

        @param estados_cpu Mapa `{nome: tensor_cpu}` dos snapshots em RAM (ex.: `ckpt_prompt_estados` ou `ckpt.estados_cpu`).
        @param estados_gpu Mapa `{nome: tensor_gpu}` dos estados do motor (indexados por `slot_id` quando fornecido).
        @param slot_id Índice opcional da vaga no eixo 0 de cada tensor em `estados_gpu`.
        @param sincronizar Se `True`, aguarda na CPU o término da cópia H2D; se `False` (padrão), encadeia via
                           `current_stream().wait_event(ev)` sem bloquear a thread do escalonador.
        @param torch_mod Módulo `torch` opcional do motor chamador (preserva substituições por mocks em testes CPU).
        @return Evento CUDA/ROCm gravado na `stream_copia` quando assíncrono (`sincronizar=False` em DMA CUDA), ou `None`.
        @llmdoc Substitui 60+ chamadas `copy_` PCIe fragmentadas por 1–2 DMAs H2D contíguos de 32 MiB via
                `_copiar_lotes_h2d` + espalhamento D2D em HBM3E, preservando fallback direto para testes CPU/mocks.
        """
        pares_validos: list[tuple[Any, Any]] = []
        destinos_checar: list[Any] = []
        for nome_est, snap_cpu in estados_cpu.items():
            tensor_gpu = estados_gpu.get(nome_est)
            if tensor_gpu is None or snap_cpu is None:
                continue
            dst_est = tensor_gpu[int(slot_id)] if slot_id is not None else tensor_gpu
            pares_validos.append((snap_cpu, dst_est))
            destinos_checar.append(dst_est)
        if not pares_validos:
            return None

        t = torch_mod if torch_mod is not None else self._obter_torch()
        cuda_t = getattr(t, "cuda", None)
        tensor_cls = getattr(t, "Tensor", None)
        cap = self.ESTAGIO_RESTAURACAO_BYTES
        pode_lotes_dma = (
            (t is self._obter_torch())
            and self._usar_dma_cuda(destinos_checar)
            and cuda_t is not None
            and callable(getattr(cuda_t, "is_available", None))
            and cuda_t.is_available()
            and tensor_cls is not None
            and all(
                isinstance(src_c, tensor_cls)
                and isinstance(dst_g, tensor_cls)
                and src_c.is_contiguous()
                and 0 < _nbytes_tensor(src_c) <= cap
                and tuple(dst_g.shape) == tuple(src_c.shape)
                for src_c, dst_g in pares_validos
            )
        )
        if pode_lotes_dma:
            stream_copia = self._obter_stream_copia()
            stream_copia.wait_stream(t.cuda.current_stream())
            pecas = [
                (src_c, (lambda peca, d=dst_g: d.copy_(peca, non_blocking=True)))
                for src_c, dst_g in pares_validos
            ]
            with t.cuda.stream(stream_copia):
                self._copiar_lotes_h2d(pecas)
                ev_h2d = t.cuda.Event()
                ev_h2d.record(stream_copia)
            if sincronizar:
                ev_h2d.synchronize()
                return None
            t.cuda.current_stream().wait_event(ev_h2d)
            return ev_h2d

        teve_assinc = False
        for src_c, dst_g in pares_validos:
            eh_cuda = _eh_tensor_cuda(dst_g)
            fn_pin = getattr(src_c, "is_pinned", None)
            if eh_cuda or bool(callable(fn_pin) and fn_pin()):
                teve_assinc = True
            dst_g.copy_(src_c, non_blocking=eh_cuda)
        if not teve_assinc:
            return None
        cuda = getattr(t, "cuda", None)
        if sincronizar:
            if cuda is not None and callable(getattr(cuda, "synchronize", None)):
                cuda.synchronize()
            return None
        if cuda is not None and callable(getattr(cuda, "Event", None)):
            ev_cur = cuda.Event()
            ev_cur.record()
            return ev_cur
        if cuda is not None and callable(getattr(cuda, "synchronize", None)):
            cuda.synchronize()
        return None

    def limpar(self) -> None:
        """Esvazia o cache Tier 2 e libera a memória fixada sem bloco em uso (A7).

        @return None
        @llmdoc Só no encerramento do motor. Sincroniza eventos pendentes antes de descartar as entradas e preserva os
                slabs com blocos ainda protegidos por `leitores_ativos > 0`.
        """
        with self._trava:
            self._atualizar_ultimo_restore_pendente_locked()
            self._eventos_restore_pendentes.clear()
            self._cache_prefixo_hash = None
            for eid in list(self._lru.keys()):
                self._remover_entrada_id_locked(eid, contar_eviction=False)
            self._descartar_reserva_locked()

    def metricas(self) -> dict[str, Any]:
        """Retorna telemetria completa do cache Tier 2 (incluindo deduplicação KV e slabs pré-aquecidos) para `/api/state`.

        @return Dicionário com `habilitado`, `orcamento_bytes`, `bytes_usados`, `bytes_pool_pinned`,
                `blocos_reusados_pool`, `blocos_compartilhados`, `blocos_unicos_dedup`, `dedup_hits`,
                `bytes_economizados_dedup`, `bytes_economizados_dedup_total`, `entradas`, `tokens_em_ram`,
                `hits`, `misses`, `evictions`, `ultimo_restore_ms`, `bytes_transferidos_h2d`,
                `bytes_transferidos_d2h`, `slabs_u8_prontos`, `slabs_u8_preaquecidos_total`,
                `slabs_u8_consumidos_total` e `bytes_reserva_slabs_u8`.
        @llmdoc Seguro para leitura concorrente por threads HTTP de monitoramento.
        """
        with self._trava:
            self._atualizar_ultimo_restore_pendente_locked()
            tokens_em_ram = sum(len(e.tokens) for e in self._lru.values())
            blocos_comp = sum(1 for blk in self._blocos_compartilhados.values() if blk.refcount > 1)
            bytes_econ_ativos = sum(
                max(0, blk.refcount - 1) * blk.custo_bytes
                for blk in self._blocos_compartilhados.values()
            )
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
                "bytes_reserva_slabs_u8": self._bytes_na_reserva_locked(),
            }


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
                raise ValueError(f"max_workers must be >= 1: {max_workers!r}")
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

    def metricas(self) -> dict[str, Any]:
        """Retorna métricas operacionais do carregador paralelo de shards.

        @return Dicionário com `max_workers`, `shards_carregados`, `falhas`, `ultimo_tempo_s` e `usar_buffer_pinned`.
        @llmdoc Usado na telemetria de inicialização e `/api/state`.
        """
        with self._trava_metricas:
            return {
                "max_workers": self.max_workers,
                "shards_carregados": self._shards_carregados,
                "falhas": self._falhas,
                "ultimo_tempo_s": round(self._ultimo_tempo_s, 4),
                "usar_buffer_pinned": self._usar_buffer_pinned,
            }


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
                raise ValueError(f"max_workers must be >= 1: {max_workers!r}")
            workers = int(max_workers)
        elif perfil is not None:
            workers = int(perfil.threads_tokenizacao)
        else:
            workers = PerfilRecursosHost.detectar().threads_tokenizacao

        if limiar_texto_longo_bytes < 64:
            raise ValueError(
                f"limiar_texto_longo_bytes must be >= 64: {limiar_texto_longo_bytes!r}"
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
                raise RuntimeError("PoolPreprocessamentoCPU has already been closed.")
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
        @llmdoc Compatível com serialização JSON em `/api/state`.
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


class IndiceLookupCompartilhadoCPU:
    """Índice O(1) compartilhado entre conversas/subagentes para Prompt/Suffix Lookup em CPU.

    @llmdoc Mantém pool dedicado de threads (`perfil.threads_lookup_cpu`) para ingestão em segundo plano sem bloquear
            o decode da GPU.
    """

    def __init__(
        self,
        max_tokens_anel: int = 524_288,
        *,
        lib: Any,
        perfil: PerfilRecursosHost,
    ) -> None:
        """Inicializa o índice compartilhado e seu pool assíncrono de ingestão.

        @param max_tokens_anel Capacidade fixa do anel circular de tokens (`>= 16`).
        @param lib `speculative_tree.so` já carregada pelo motor.
        @param perfil Perfil do host, usado na telemetria de threads.
        @return None
        @throws ValueError Se `max_tokens_anel < 16`.
        @throws RuntimeError Se o índice nativo não puder ser criado.
        @llmdoc Separa lotes de conversas distintas por sentinela interna (`-1`), impedindo casamentos falsos entre
                conversas diferentes ao mesmo tempo em que permite reuso cross-conversa com latência `< 1 ms`.
        """
        if int(max_tokens_anel) < 16:
            raise ValueError(f"max_tokens_anel must be >= 16: {max_tokens_anel!r}")
        self.max_tokens_anel = int(max_tokens_anel)
        self.max_workers = max(1, int(perfil.threads_lookup_cpu))
        self._trava = threading.RLock()
        # Trava externa de serialização de ingestão (A12): permite fatiar lotes grandes em janelas curtas
        # de `self._trava` (<10 us por fatia) sem intercalar conversas distintas, mantendo `consultar_k`
        # bloqueante (100% determinístico) com latência desprezível.
        self._trava_ingestao = threading.Lock()
        self._fechado = False

        self._lib_nativa = lib
        self._handle_nativo: int | None = lib.mk_lookup_compartilhado_criar(self.max_tokens_anel)
        if not self._handle_nativo:
            raise RuntimeError(f"mk_lookup_compartilhado_criar({self.max_tokens_anel}) returned no handle.")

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
        """Retorna o nome do backend do índice, que é sempre o nativo.

        @return String `'nativo'`.
        """
        return "nativo"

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
                    self._tokens_ingeridos += len(fatia)
                    if ultima_fatia:
                        self._lotes_ingeridos += 1
                    total_ing += len(fatia)
        return total_ing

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
            raise RuntimeError("IndiceLookupCompartilhadoCPU has already been closed.")
        snapshot = self._normalizar_tokens_lookup(tokens, isolar_mutavel=True)
        with self._trava:
            if self._fechado:
                raise RuntimeError("IndiceLookupCompartilhadoCPU has already been closed.")
            fut = self._pool.submit(self._ingerir_tupla, snapshot, id_origem)
            # Limpa futuros já concluídos da fila de rastreamento para não acumular referências.
            while self._futuros_pendentes and self._futuros_pendentes[0].done():
                self._futuros_pendentes.popleft()
            self._futuros_pendentes.append(fut)
            return fut

    def consultar_k(
        self,
        tok_ancora: int,
        max_k: int,
        min_ngram: int,
        max_ngram: int,
        *,
        contexto: Sequence[int],
        vocab: int,
    ) -> tuple[list[int], int]:
        """Busca a melhor continuação de até `max_k` tokens para `contexto + [tok_ancora]`.

        @param tok_ancora ID do último token, ainda fora de `contexto`.
        @param max_k Máximo de tokens propostos (`1..16`).
        @param min_ngram Menor casamento de sufixo aceito.
        @param max_ngram Maior casamento de sufixo procurado (até 32).
        @param contexto Tokens que antecedem a âncora.
        @param vocab Tamanho do vocabulário; proposta fora de `[0, vocab)` é descartada.
        @return Tupla `(propostas, ngram_match)`, ou `([], 0)` quando nada casa.
        """
        sufixo = [*contexto[-(max_ngram - 1) :], tok_ancora]
        n_suf = len(sufixo)
        with self._trava:
            self._consultas += 1
            if self._tokens_ingeridos < min_ngram or n_suf < min_ngram:
                self._misses += 1
                return [], 0
            t0 = time.perf_counter()
            self._buf_sufixo_c[:n_suf] = sufixo
            self._buf_ng_c.value = 0
            qtd = self._lib_nativa.mk_lookup_compartilhado_consultar_contexto_k(
                self._handle_nativo,
                self._buf_sufixo_c,
                n_suf,
                max_k,
                min_ngram,
                max_ngram,
                self._buf_props_c,
                ctypes.byref(self._buf_ng_c),
            )
            propostas = self._buf_props_c[: min(qtd, max_k)] if qtd > 0 else []
            self._ultimo_consulta_ms = (time.perf_counter() - t0) * 1000.0
            if not propostas or not all(0 <= tk < vocab for tk in propostas):
                self._misses += 1
                return [], 0
            self._hits += 1
            return propostas, self._buf_ng_c.value

    def limpar(self) -> None:
        """Esvazia completamente o índice compartilhado preservando o pool ativo.

        @return None
        @llmdoc Zera o anel nativo, a tabela de trigramas e os contadores de ingestão. Ingestões ainda pendentes voltam a
                popular o anel; quem precisar dele vazio deve drená-las antes.
        """
        with self._trava:
            self._lib_nativa.mk_lookup_compartilhado_limpar(self._handle_nativo)
            self._tokens_ingeridos = 0
            self._lotes_ingeridos = 0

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
            self._lib_nativa.mk_lookup_compartilhado_destruir(self._handle_nativo)
            self._handle_nativo = None

    def metricas(self) -> dict[str, Any]:
        """Retorna telemetria completa do índice compartilhado para `/api/state`.

        @return Dicionário com backend ativo, ocupação do anel, trigramas indexados, ingestões, hits/misses e latência.
        @llmdoc Quando o backend nativo está ativo e exporta `mk_lookup_compartilhado_estatisticas_anel`, consulta os
                contadores reais (`tokens_ativos_anel` e `trigramas_indexados`) em O(1) sob trava compartilhada C++;
                no backend Python, usa os contadores locais do anel.
        """
        with self._trava:
            c_tokens = ctypes.c_uint64(0)
            c_trigramas = ctypes.c_uint64(0)
            c_consultas = ctypes.c_uint64(0)
            c_hits = ctypes.c_uint64(0)
            # Depois de `fechar` não há anel nativo: a telemetria sai com zero.
            rc = 0 if self._fechado else int(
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
                    f"mk_lookup_compartilhado_estatisticas_anel failed with rc={rc}"
                )
            tokens_ativos = int(c_tokens.value)
            trigramas = int(c_trigramas.value)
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
]
