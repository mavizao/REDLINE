#!/usr/bin/env python3
"""Auditoria empírica de entropia lossless (`DFloat11` / `ZipServ`) e blindagem `Non-Temporal` do MALL (`256 MiB`).

Responsabilidades:
- Módulo A — Auditoria Empírica de Compressão Lossless (`δ = 0`, `0-ULP`) em `.safetensors` (`FP8 E4M3FNUZ` / `F8_E4M3` e `BF16`):
  1. Leitura zero-copy via `mmap` + cabeçalho JSON de `.safetensors` (`BF16`, `F8_E4M3`, `F8_E4M3FNUZ`, `U8`, `I8`, `F32`),
     com amostragem estratificada configurável de blocos por tensor para auditar `35B–80B` parâmetros em `< 15 s` na MI300X
     sem depender de `torch`.
  2. Classificação automática de tensores por família arquitetural (`MoE_FP8`, `GDN_FP8`, `QSA_FP8`, `PLE_FP8`,
     `OutProj_BF16`, `LMHead_BF16`, `DFlash2_BF16`, `Outros`).
  3. Cálculo de `bits/peso` e `%` de economia de HBM3 (VRAM residente + tráfego por passo de decode `B=1` e `B=8`) para:
     - Bruto (`16.00 b/p` em BF16; `8.00 b/p` em FP8);
     - Limite teórico de Shannon `H0` (símbolo completo) e `DFloat11` teórico (`H0(expoente_com_zero)` + bits reais de
       sinal/mantissa para não-zeros, colapsando zero exato `0x0000`/`0x00` em 1 símbolo sem bit de sinal/mantissa);
     - Codec `DFloat11` Real (`codificar_dfloat11_bloco` / `decodificar_dfloat11_bloco`): Huffman canônico prefix-free
       sobre o expoente com símbolo dedicado para `0x0000`/`0x00` + empacotamento exato de sinal+mantissa e tabela canônica;
     - Codec `ZipServ` GPU Bitplane (`codificar_zipserv_bitmap32` / `decodificar_zipserv_bitmap32`, estilo ASPLOS'26
       `TCA-TBE` SIMT): por grupo de 32 pesos, `1 uint32_t` bitmap (`Top-7` `3 bits` vs cauda `8 bits` BF16 / `4 bits` FP8,
       e variante `Top-3` `2 bits` para FP8) + bitplane de sinal/mantissa alinhado em bytes.
- Módulo B — Auditoria Estática de Poluição do MALL de `256 MiB` (`auditar_kernels_hip_mall`):
  1. Analisa todos os kernels `__global__` nos `.hip` de `kernels/gfx942/`, classificando parâmetros ponteiro em pesos de
     streaming, pesos compactos L1/L2, ativações temporais produtor->consumidor, estados e metadados.
  2. Aplica a regra física de CDNA3 (`gfx942`):
     - Exige/recomenda `NT` (`carregar_u4_nt` / `carregar_f4_nt` / `carregar_ll_nt` / `carregar_u32_nt` /
       `__builtin_nontemporal_load`) somente onde cada byte de peso de streaming é lido por 1 único CTA no lançamento
       (`grid_m == 1`, reuso inter-CTA = 0);
     - Proíbe como **ERRO GRAVE** qualquer `NT` em pesos de GEMMs 2D tiled com `grid_m > 1` (onde múltiplos CTAs
       compartilham o mesmo tile de peso via L2 de `4 MiB/XCD` e MALL de `256 MiB`);
     - Proíbe como **ERRO GRAVE** qualquer `__builtin_nontemporal_store` em ativações produtor->consumidor ou
       `__builtin_nontemporal_load` em ativações intermediárias vivas reutilizadas (proteção contra a regressão `P9.3` de `+57 ms`).

@package redline.tools.weight_entropy_and_mall_audit
@llmdoc Ferramenta CLI e biblioteca 100% `numpy` + `mmap` + `struct` (zero dependência de `torch` ou GPU) para auditoria
        lossless `0-ULP` de pesos `.safetensors` e verificação estática CDNA3 de blindagem Non-Temporal do MALL de `256 MiB`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import heapq
import json
import math
import mmap
import os
from pathlib import Path
import re
import struct
import sys
import time
from collections.abc import Mapping, Sequence, Set as AbstractSet
from typing import Any

import numpy as np

FAMILIAS_CANONICAS: tuple[str, ...] = (
    "MoE_FP8",
    "GDN_FP8",
    "QSA_FP8",
    "PLE_FP8",
    "OutProj_BF16",
    "LMHead_BF16",
    "DFlash2_BF16",
    "Outros",
)

# Mapa de dtypes `.safetensors` -> `(dtype NumPy little-endian bruto, bytes_por_elemento, bits_por_elemento)`.
MAPA_DTYPES_SAFETENSORS: dict[str, tuple[str, int, int]] = {
    "BF16": ("<u2", 2, 16),
    "F16": ("<u2", 2, 16),
    "F8_E4M3": ("|u1", 1, 8),
    "F8_E4M3FN": ("|u1", 1, 8),
    "F8_E4M3FNUZ": ("|u1", 1, 8),
    "F8_E5M2": ("|u1", 1, 8),
    "F8_E5M2FNUZ": ("|u1", 1, 8),
    "U8": ("|u1", 1, 8),
    "I8": ("|u1", 1, 8),
    "F32": ("<u4", 4, 32),
    "I32": ("<u4", 4, 32),
    "U32": ("<u4", 4, 32),
    "F64": ("<u8", 8, 64),
    "I64": ("<u8", 8, 64),
    "U64": ("<u8", 8, 64),
    "BOOL": ("|u1", 1, 8),
}

DTYPES_8BIT_FP8: frozenset[str] = frozenset({"F8_E4M3", "F8_E4M3FN", "F8_E4M3FNUZ"})
DTYPES_8BIT_E5M2: frozenset[str] = frozenset({"F8_E5M2", "F8_E5M2FNUZ"})
DTYPES_16BIT_BF16: frozenset[str] = frozenset({"BF16"})
DTYPES_16BIT_F16: frozenset[str] = frozenset({"F16"})

MAGICA_DFLOAT11 = b"DF11"
MAGICA_ZIPSERV = b"ZS32"
COMPRIMENTO_MAX_HUFFMAN = 15


# =================================================================================================
# MÓDULO A — LEITOR SAFETENSORS ZERO-COPY + ENTROPIA + CODECS LOSSLESS DFLOAT11 & ZIPSERV (0-ULP)
# =================================================================================================


def ler_cabecalho_safetensors(caminho: str | Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any], int]:
    """Lê e valida o cabeçalho JSON de um arquivo `.safetensors` sem carregar tensores na RAM.

    @param caminho Caminho do arquivo `.safetensors`.
    @return Tupla `(tensores, metadados, offset_dados)` onde `tensores` mapeia nome -> `{dtype, shape, data_offsets}`,
            `metadados` contém o objeto `__metadata__` (ou `{}`) e `offset_dados = 8 + tam_cabecalho`.
    @throws FileNotFoundError Se o arquivo não existir.
    @throws ValueError Se o cabeçalho estiver truncado, malformado ou exceder o tamanho do arquivo.
    @llmdoc Operação O(tam_cabecalho) pura via `struct.unpack("<Q")` + `json.loads`.
    """
    arq_path = Path(caminho)
    if not arq_path.is_file():
        raise FileNotFoundError(f"Arquivo .safetensors não encontrado: {arq_path}")
    tam_total = arq_path.stat().st_size
    if tam_total < 8:
        raise ValueError(f"Arquivo .safetensors truncado (< 8 bytes): {arq_path}")
    with arq_path.open("rb") as arq:
        prefixo = arq.read(8)
        tam_cab = int(struct.unpack("<Q", prefixo)[0])
        if tam_cab <= 0 or 8 + tam_cab > tam_total:
            raise ValueError(
                f"Tamanho de cabeçalho inválido ({tam_cab} bytes) em arquivo de {tam_total} bytes: {arq_path}"
            )
        bruto_json = arq.read(tam_cab)
        if len(bruto_json) != tam_cab:
            raise ValueError(f"Cabeçalho JSON truncado em: {arq_path}")
    cabecalho = json.loads(bruto_json.decode("utf-8"))
    if not isinstance(cabecalho, dict):
        raise ValueError(f"Cabeçalho JSON não é um objeto válido em: {arq_path}")
    metadados = cabecalho.pop("__metadata__", {})
    if not isinstance(metadados, dict):
        metadados = {}
    return cabecalho, metadados, 8 + tam_cab


def amostrar_tensor_safetensors_mmap(
    mapa: mmap.mmap,
    offset_dados: int,
    info_tensor: Mapping[str, Any],
    *,
    blocos_amostra: int = 16,
    tamanho_bloco: int = 16384,
) -> tuple[np.ndarray, int, int]:
    """Lê um tensor (integral ou amostragem estratificada zero-copy) diretamente de um `mmap` `.safetensors`.

    @param mapa Objeto `mmap.mmap` aberto em modo leitura sobre o arquivo `.safetensors`.
    @param offset_dados Offset em bytes do início da seção de dados binários (`8 + tam_cabecalho`).
    @param info_tensor Entrada do cabeçalho do tensor contendo `dtype`, `shape` e `data_offsets`.
    @param blocos_amostra Quantidade de blocos estratificados por tensor (`<= 0` lê 100% do tensor).
    @param tamanho_bloco Quantidade de elementos por bloco estratificado (múltiplo de 32 recomendado).
    @return Tupla `(amostra_1d_bruta, total_elementos, bytes_por_elemento)`.
    @throws ValueError Se o `dtype` não for suportado ou `data_offsets` violar os limites do arquivo.
    @llmdoc Toca exclusivamente as páginas de memória dos blocos amostrados no `mmap`, permitindo auditar
            modelos de `35B–80B` parâmetros em poucos segundos sem copiar dezenas de GiB para a RAM.
    """
    dtype_str = str(info_tensor["dtype"]).upper()
    if dtype_str not in MAPA_DTYPES_SAFETENSORS:
        raise ValueError(f"Dtype .safetensors não suportado: {dtype_str!r}")
    dtype_np, bytes_elem, _ = MAPA_DTYPES_SAFETENSORS[dtype_str]
    shape = tuple(int(d) for d in info_tensor["shape"])
    ini_rel, fim_rel = int(info_tensor["data_offsets"][0]), int(info_tensor["data_offsets"][1])
    abs_ini = offset_dados + ini_rel
    abs_fim = offset_dados + fim_rel
    if abs_ini < offset_dados or abs_fim < abs_ini or abs_fim > len(mapa):
        raise ValueError(f"Offsets fora dos limites [{ini_rel}, {fim_rel}) no mmap de {len(mapa)} bytes")

    total_elem = int(math.prod(shape)) if shape else 1
    bytes_esperados = total_elem * bytes_elem
    if (fim_rel - ini_rel) != bytes_esperados:
        raise ValueError(
            f"Tamanho em bytes divergente para shape {shape} ({dtype_str}): "
            f"esperado {bytes_esperados}, encontrado {fim_rel - ini_rel}"
        )
    if total_elem == 0:
        return np.empty(0, dtype=dtype_np), 0, bytes_elem

    limite_amostra = blocos_amostra * tamanho_bloco
    if blocos_amostra <= 0 or tamanho_bloco <= 0 or total_elem <= limite_amostra:
        visao = np.frombuffer(mapa, dtype=dtype_np, count=total_elem, offset=abs_ini).copy()
        return visao, total_elem, bytes_elem

    inicios_elem = np.linspace(0, total_elem - tamanho_bloco, num=blocos_amostra, dtype=np.int64)
    fatias = [
        np.frombuffer(
            mapa,
            dtype=dtype_np,
            count=tamanho_bloco,
            offset=abs_ini + int(pos_e) * bytes_elem,
        )
        for pos_e in inicios_elem
    ]
    return np.concatenate(fatias), total_elem, bytes_elem


def classificar_familia_tensor(nome_tensor: str, dtype_safetensors: str, contexto_caminho: str = "") -> str:
    """Classifica um tensor `.safetensors` em uma das 8 famílias arquiteturais canônicas da REDLINE.

    @param nome_tensor Nome completo da chave do tensor no cabeçalho `.safetensors`.
    @param dtype_safetensors String de dtype do `.safetensors` (ex.: `'BF16'`, `'F8_E4M3'`, `'U8'`, `'F32'`).
    @param contexto_caminho Caminho/nome do diretório ou arquivo para desambiguação (ex.: pasta `dflash2`).
    @return Uma das famílias em `FAMILIAS_CANONICAS` (`MoE_FP8`, `GDN_FP8`, `QSA_FP8`, `PLE_FP8`,
            `OutProj_BF16`, `LMHead_BF16`, `DFlash2_BF16`, `Outros`).
    @llmdoc Segue a nomenclatura real dos carregadores `qwen4_engine.py`, `flash_next_engine.py` e `dflash2_draft.py`.
    """
    nome = nome_tensor.lower()
    ctx = contexto_caminho.lower()
    dt = dtype_safetensors.upper()
    eh_8bit = dt in DTYPES_8BIT_FP8
    eh_16bit = dt in DTYPES_16BIT_BF16

    # Escalas e estatísticas escalares/1D auxiliares não são matrizes principais das famílias FP8/BF16.
    if "scale" in nome or nome.endswith((".a_log", ".dt_bias", "layer_multipliers", "vocab_sizes", "offsets")):
        return "Outros"

    eh_dflash2 = (
        "dflash" in nome
        or "dflash" in ctx
        or nome.startswith(("candidate_selector.", "hidden_norm.", "fc.weight"))
        or ".attention_conv." in nome
        or ".mlp_conv." in nome
        or (nome.startswith("layers.") and not nome.startswith("model."))
    )
    if eh_dflash2 and eh_16bit:
        return "DFlash2_BF16"

    if "lm_head" in nome and eh_16bit:
        return "LMHead_BF16"

    if (".out_proj." in nome or ".o_proj." in nome or nome.startswith(("out_proj.", "o_proj."))) and eh_16bit:
        return "OutProj_BF16"

    if (".ple." in nome or "ple_embedding" in nome or "ngram_embedding" in nome or "tabela_ple" in nome) and (
        eh_8bit or dt == "U8"
    ):
        return "PLE_FP8"

    eh_moe_roteado = (
        (
            ".mlp.experts." in nome
            or "experts.w13" in nome
            or "experts.w2" in nome
            or (".moe." in nome and not nome.endswith(("gate.weight", "router.weight")))
        )
        and "shared_expert" not in nome
    )
    if eh_moe_roteado and eh_8bit:
        return "MoE_FP8"

    if ("linear_attn." in nome or ".gdn." in nome or "in_proj_qkv" in nome or "in_proj_z" in nome) and eh_8bit:
        return "GDN_FP8"

    if ("self_attn." in nome or ".qsa." in nome or "index_qk_proj" in nome or "qkv_proj" in nome) and eh_8bit:
        return "QSA_FP8"

    return "Outros"


def _entropia_shannon_contagens(contagens: np.ndarray, total: int) -> float:
    """Calcula a entropia de Shannon `H0` em bits/símbolo a partir de um vetor de contagens não negativas.

    @param contagens Array NumPy com frequências absolutas de cada símbolo.
    @param total Soma total de elementos (`total > 0`).
    @return Entropia `H0` em bits por símbolo (`0.0` se `total <= 0` ou distribuição degenerada).
    @llmdoc Filtra `contagens > 0` antes de aplicar `p * log2(p)` em `float64` para estabilidade numérica exata.
    """
    if total <= 0:
        return 0.0
    positivos = contagens[contagens > 0].astype(np.float64)
    if positivos.size <= 1:
        return 0.0
    probs = positivos / float(total)
    return float(-np.sum(probs * np.log2(probs)))


def calcular_entropias_teoricas(amostra_bruta: np.ndarray, dtype_safetensors: str) -> dict[str, float]:
    """Calcula bits brutos, limite de Shannon `H0` e limite teórico `DFloat11` sobre palavras binárias brutas.

    @param amostra_bruta Array NumPy de inteiros sem sinal (`uint16` para BF16, `uint8` para FP8, `uint32` para F32).
    @param dtype_safetensors Nome do dtype `.safetensors` correspondente (`'BF16'`, `'F8_E4M3'`, `'F8_E4M3FNUZ'`, etc.).
    @return Dicionário com `bits_brutos`, `shannon_h0`, `dfloat11_teorico`, `h0_expoente` e `fracao_zero_exato`.
    @throws ValueError Se o dtype não for suportado.
    @llmdoc No modelo `DFloat11`, o zero positivo exato (`0x0000` em BF16, `0x00` em FP8) recebe um símbolo dedicado
            no alfabeto de expoentes (`256` em BF16, `16` em FP8) que omite completamente sinal e mantissa (`0` bits
            de payload), enquanto todo valor `!= 0` (incluindo `-0.0` e subnormais) carrega `8` bits (BF16) ou `4` bits
            (FP8) exatos de sinal+mantissa, garantindo reversibilidade `0-ULP` bit-a-bit.
    """
    dt = dtype_safetensors.upper()
    if dt not in MAPA_DTYPES_SAFETENSORS:
        raise ValueError(f"Dtype não suportado em calcular_entropias_teoricas: {dtype_safetensors!r}")
    _, _, bits_brutos_int = MAPA_DTYPES_SAFETENSORS[dt]
    bits_brutos = float(bits_brutos_int)
    plano = amostra_bruta.ravel()
    n = int(plano.size)
    if n == 0:
        return {
            "bits_brutos": bits_brutos,
            "shannon_h0": 0.0,
            "dfloat11_teorico": 0.0,
            "h0_expoente": 0.0,
            "fracao_zero_exato": 0.0,
        }

    if dt == "BF16":
        u16 = plano.view(np.uint16)
        cont_simbolo = np.bincount(u16, minlength=65536)
        h0_completo = _entropia_shannon_contagens(cont_simbolo, n)
        eh_zero = u16 == 0
        simb_exp = np.where(eh_zero, 256, (u16 >> 7) & 0xFF)
        cont_exp = np.bincount(simb_exp, minlength=257)
        h0_exp = _entropia_shannon_contagens(cont_exp, n)
        frac_zero = float(np.count_nonzero(eh_zero)) / float(n)
        dfloat11_teo = h0_exp + (1.0 - frac_zero) * 8.0
    elif dt in DTYPES_16BIT_F16:
        u16 = plano.view(np.uint16)
        cont_simbolo = np.bincount(u16, minlength=65536)
        h0_completo = _entropia_shannon_contagens(cont_simbolo, n)
        eh_zero = u16 == 0
        simb_exp = np.where(eh_zero, 32, (u16 >> 10) & 0x1F)
        cont_exp = np.bincount(simb_exp, minlength=33)
        h0_exp = _entropia_shannon_contagens(cont_exp, n)
        frac_zero = float(np.count_nonzero(eh_zero)) / float(n)
        dfloat11_teo = h0_exp + (1.0 - frac_zero) * 11.0
    elif dt in DTYPES_8BIT_FP8:
        u8 = plano.view(np.uint8)
        cont_simbolo = np.bincount(u8, minlength=256)
        h0_completo = _entropia_shannon_contagens(cont_simbolo, n)
        eh_zero = u8 == 0
        simb_exp = np.where(eh_zero, 16, (u8 >> 3) & 0x0F)
        cont_exp = np.bincount(simb_exp, minlength=17)
        h0_exp = _entropia_shannon_contagens(cont_exp, n)
        frac_zero = float(np.count_nonzero(eh_zero)) / float(n)
        dfloat11_teo = h0_exp + (1.0 - frac_zero) * 4.0
    elif dt in DTYPES_8BIT_E5M2:
        u8 = plano.view(np.uint8)
        cont_simbolo = np.bincount(u8, minlength=256)
        h0_completo = _entropia_shannon_contagens(cont_simbolo, n)
        eh_zero = u8 == 0
        simb_exp = np.where(eh_zero, 32, (u8 >> 2) & 0x1F)
        cont_exp = np.bincount(simb_exp, minlength=33)
        h0_exp = _entropia_shannon_contagens(cont_exp, n)
        frac_zero = float(np.count_nonzero(eh_zero)) / float(n)
        dfloat11_teo = h0_exp + (1.0 - frac_zero) * 3.0
    elif dt == "F32":
        u32 = plano.view(np.uint32)
        _, cont_simbolo = np.unique(u32, return_counts=True)
        h0_completo = _entropia_shannon_contagens(cont_simbolo, n)
        eh_zero = u32 == 0
        simb_exp = np.where(eh_zero, 256, (u32 >> 23) & 0xFF)
        cont_exp = np.bincount(simb_exp, minlength=257)
        h0_exp = _entropia_shannon_contagens(cont_exp, n)
        frac_zero = float(np.count_nonzero(eh_zero)) / float(n)
        dfloat11_teo = h0_exp + (1.0 - frac_zero) * 24.0
    elif dt == "F64":
        u64 = plano.view(np.uint64)
        _, cont_simbolo = np.unique(u64, return_counts=True)
        h0_completo = _entropia_shannon_contagens(cont_simbolo, n)
        eh_zero = u64 == 0
        simb_exp = np.where(eh_zero, 2048, (u64 >> 52) & 0x7FF)
        cont_exp = np.bincount(simb_exp.astype(np.int64), minlength=2049)
        h0_exp = _entropia_shannon_contagens(cont_exp, n)
        frac_zero = float(np.count_nonzero(eh_zero)) / float(n)
        dfloat11_teo = h0_exp + (1.0 - frac_zero) * 53.0
    else:
        # Inteiros / booleanos (U8, I8, I32, U32, I64, U64, BOOL): sem decomposição IEEE de expoente.
        if bits_brutos_int == 8:
            u_int = plano.view(np.uint8)
            cont_simbolo = np.bincount(u_int, minlength=256)
            frac_zero = float(np.count_nonzero(u_int == 0)) / float(n)
        elif bits_brutos_int == 32:
            u_int32 = plano.view(np.uint32)
            _, cont_simbolo = np.unique(u_int32, return_counts=True)
            frac_zero = float(np.count_nonzero(u_int32 == 0)) / float(n)
        else:
            u_int64 = plano.view(np.uint64)
            _, cont_simbolo = np.unique(u_int64, return_counts=True)
            frac_zero = float(np.count_nonzero(u_int64 == 0)) / float(n)
        h0_completo = _entropia_shannon_contagens(cont_simbolo, n)
        h0_exp = h0_completo
        dfloat11_teo = bits_brutos

    return {
        "bits_brutos": bits_brutos,
        "shannon_h0": h0_completo,
        "dfloat11_teorico": dfloat11_teo,
        "h0_expoente": h0_exp,
        "fracao_zero_exato": frac_zero,
    }


def _inferir_formato_bloco(pesos_brutos: np.ndarray, formato: str) -> str:
    """Resolve e valida o formato binário (`'BF16'` ou `'FP8'`) de um array NumPy para os codecs lossless.

    @param pesos_brutos Array NumPy de `uint16` (`itemsize == 2`) ou `uint8` (`itemsize == 1`).
    @param formato `'auto'`, `'BF16'` ou `'FP8'` (aceita aliases `'F8_E4M3'`, `'F8_E4M3FNUZ'`).
    @return `'BF16'` ou `'FP8'`.
    @throws ValueError Se o formato ou `itemsize` do array for incompatível.
    @llmdoc Garante correspondência estrita entre `itemsize == 2` (BF16) e `itemsize == 1` (FP8).
    """
    fmt = formato.strip().upper()
    if fmt == "AUTO":
        if pesos_brutos.dtype.itemsize == 2:
            return "BF16"
        if pesos_brutos.dtype.itemsize == 1:
            return "FP8"
        raise ValueError(
            f"Formato 'auto' suporta apenas arrays de 1 byte (FP8) ou 2 bytes (BF16), recebido {pesos_brutos.dtype}"
        )
    if fmt in ("BF16", "BFLOAT16"):
        if pesos_brutos.dtype.itemsize != 2:
            raise ValueError(f"Formato BF16 exige array de 2 bytes/elemento, recebido {pesos_brutos.dtype}")
        return "BF16"
    if fmt in ("FP8", "F8_E4M3", "F8_E4M3FN", "F8_E4M3FNUZ"):
        if pesos_brutos.dtype.itemsize != 1:
            raise ValueError(f"Formato FP8 exige array de 1 byte/elemento, recebido {pesos_brutos.dtype}")
        return "FP8"
    raise ValueError(f"Formato desconhecido para codec lossless: {formato!r}")


def _construir_comprimentos_huffman_limitados(frequencias: np.ndarray, max_bits: int = COMPRIMENTO_MAX_HUFFMAN) -> np.ndarray:
    """Constrói comprimentos de código de Huffman canônico prefix-free limitados a `max_bits` (`<= 15`).

    @param frequencias Vetor 1D de contagens inteiras por símbolo (`len <= 257`).
    @param max_bits Comprimento máximo permitido em bits (`1 <= L_i <= max_bits`, padrão `15`).
    @return Array `uint8` do mesmo tamanho de `frequencias` com o comprimento em bits de cada símbolo (`0` se inativo).
    @throws ValueError Se o número de símbolos ativos exceder `1 << max_bits`.
    @llmdoc Combina fila de prioridades de Huffman padrão com reequilíbrio exato da soma de Kraft-McMillan
            (`sum 2^{-L_i} == 1`) quando a árvore bruta ultrapassa `max_bits`, viabilizando decodificação O(1) por LUT.
    """
    n_simb = int(frequencias.size)
    comprimentos = np.zeros(n_simb, dtype=np.uint8)
    ativos = [int(i) for i in range(n_simb) if int(frequencias[i]) > 0]
    if len(ativos) <= 1:
        return comprimentos
    teto_kraft = 1 << max_bits
    if len(ativos) > teto_kraft:
        raise ValueError(f"Quantidade de símbolos ativos ({len(ativos)}) excede 2^{max_bits} ({teto_kraft})")

    # Árvore de Huffman padrão: cada nó na heap é `(peso_total, menor_simbolo, filhos_ou_folha)`.
    fila: list[tuple[int, int, Any]] = [(int(frequencias[s]), s, s) for s in ativos]
    heapq.heapify(fila)
    while len(fila) > 1:
        f1, m1, no1 = heapq.heappop(fila)
        f2, m2, no2 = heapq.heappop(fila)
        heapq.heappush(fila, (f1 + f2, min(m1, m2), (no1, no2)))

    pilha: list[tuple[Any, int]] = [(fila[0][2], 0)]
    precisa_ajuste = False
    while pilha:
        no, prof = pilha.pop()
        if isinstance(no, int):
            tam = max(1, prof)
            if tam > max_bits:
                precisa_ajuste = True
                tam = max_bits
            comprimentos[no] = tam
        else:
            pilha.append((no[0], prof + 1))
            pilha.append((no[1], prof + 1))

    if not precisa_ajuste:
        return comprimentos

    # Reequilíbrio exato de Kraft-McMillan em inteiros escalados por `2^max_bits`.
    soma_kraft = sum(1 << (max_bits - int(comprimentos[s])) for s in ativos)
    while soma_kraft > teto_kraft:
        # Escolhe símbolo ativo com maior comprimento `< max_bits` (menor degrau de redução) e menor frequência.
        candidatos = [s for s in ativos if int(comprimentos[s]) < max_bits]
        escolhido = max(candidatos, key=lambda s: (int(comprimentos[s]), -int(frequencias[s]), -s))
        antigo = int(comprimentos[escolhido])
        comprimentos[escolhido] = antigo + 1
        soma_kraft -= 1 << (max_bits - antigo - 1)

    while soma_kraft < teto_kraft:
        deficit = teto_kraft - soma_kraft
        candidatos = [
            s
            for s in ativos
            if int(comprimentos[s]) > 1 and (1 << (max_bits - int(comprimentos[s]))) <= deficit
        ]
        escolhido = max(candidatos, key=lambda s: (int(frequencias[s]), int(comprimentos[s]), -s))
        antigo = int(comprimentos[escolhido])
        soma_kraft += 1 << (max_bits - antigo)
        comprimentos[escolhido] = antigo - 1

    return comprimentos


def _codigos_canonicos_huffman(comprimentos: np.ndarray) -> np.ndarray:
    """Deriva os códigos inteiros MSB-first do Huffman canônico a partir dos comprimentos por símbolo.

    @param comprimentos Array `uint8` com comprimento em bits (`0` = símbolo ausente, `1..15` = ativo).
    @return Array `uint16` do mesmo tamanho com o código canônico MSB-first de cada símbolo ativo.
    @llmdoc Ordena estritamente por `(comprimento, indice_simbolo)` conforme RFC 1951 / DFloat11.
    """
    codigos = np.zeros(comprimentos.size, dtype=np.uint16)
    pares = sorted((int(comprimentos[s]), int(s)) for s in range(comprimentos.size) if int(comprimentos[s]) > 0)
    if not pares:
        return codigos
    codigo_atual = 0
    comp_ant = pares[0][0]
    for comp, simb in pares:
        codigo_atual <<= comp - comp_ant
        codigos[simb] = codigo_atual
        codigo_atual += 1
        comp_ant = comp
    return codigos


def _empacotar_nibbles_u8(nibbles: np.ndarray) -> bytes:
    """Empacota um vetor 1D de nibbles (`0..15`, `uint8`) em bytes MSB-first (2 nibbles por byte).

    @param nibbles Array 1D `uint8` com valores em `0..15`.
    @return Sequência `bytes` de comprimento `(len(nibbles) + 1) // 2`.
    @llmdoc Operação 100% vetorizada em NumPy sem laços Python.
    """
    n = int(nibbles.size)
    if n == 0:
        return b""
    if (n & 1) != 0:
        par = np.empty(n + 1, dtype=np.uint8)
        par[:n] = nibbles
        par[n] = 0
    else:
        par = nibbles
    return ((par[0::2] << 4) | (par[1::2] & 0x0F)).astype(np.uint8).tobytes()


def _desempacotar_nibbles_u8(dados: memoryview | bytes, quantidade: int) -> np.ndarray:
    """Desempacota `quantidade` nibbles (`0..15`, `uint8`) de um buffer de bytes MSB-first.

    @param dados Buffer contendo pelo menos `(quantidade + 1) // 2` bytes.
    @param quantidade Número exato de nibbles a extrair.
    @return Array 1D `uint8` de tamanho `quantidade`.
    @llmdoc Inversa exata e 100% vetorizada de `_empacotar_nibbles_u8`.
    """
    if quantidade <= 0:
        return np.empty(0, dtype=np.uint8)
    n_bytes = (quantidade + 1) >> 1
    bruto = np.frombuffer(dados, dtype=np.uint8, count=n_bytes)
    saida = np.empty(n_bytes * 2, dtype=np.uint8)
    saida[0::2] = bruto >> 4
    saida[1::2] = bruto & 0x0F
    return saida[:quantidade]


def _serializar_shape_cabecalho(shape: tuple[int, ...]) -> tuple[bool, bytes]:
    """Serializa a geometria do tensor de forma compacta (`uint32` para 1D; `ndim + uint32*ndim` para N-D).

    @param shape Tupla de dimensões do array original.
    @return Tupla `(eh_nd, bytes_shape)` onde `eh_nd` indica se o formato N-D foi utilizado.
    @throws ValueError Se `ndim > 255` ou alguma dimensão exceder `uint32`.
    @llmdoc Preserva 100% do `shape` original com apenas 4 bytes de cabeçalho no caso comum 1D.
    """
    if len(shape) == 1:
        return False, struct.pack("<I", int(shape[0]))
    if len(shape) > 255:
        raise ValueError(f"Número de dimensões ({len(shape)}) excede 255")
    return True, struct.pack("<B" + "I" * len(shape), len(shape), *(int(d) for d in shape))


def _desserializar_shape_cabecalho(buf: memoryview, cursor: int, eh_nd: bool) -> tuple[tuple[int, ...], int, int]:
    """Lê a geometria serializada por `_serializar_shape_cabecalho`.

    @param buf `memoryview` do bloco comprimido.
    @param cursor Posição atual de leitura em bytes.
    @param eh_nd `True` se a flag N-D estiver ativa no cabeçalho.
    @return Tupla `(shape, total_elementos, novo_cursor)`.
    @throws ValueError Se o buffer estiver truncado.
    @llmdoc Reconstrói inclusive tensores escalares `()` e arrays vazios `(0, ...)`.
    """
    if not eh_nd:
        if cursor + 4 > len(buf):
            raise ValueError("Cabeçalho truncado ao ler comprimento 1D")
        (n_elem,) = struct.unpack_from("<I", buf, cursor)
        return (int(n_elem),), int(n_elem), cursor + 4
    if cursor + 1 > len(buf):
        raise ValueError("Cabeçalho truncado ao ler ndim")
    (ndim,) = struct.unpack_from("<B", buf, cursor)
    cursor += 1
    fim_dims = cursor + 4 * int(ndim)
    if fim_dims > len(buf):
        raise ValueError("Cabeçalho truncado ao ler dimensões N-D")
    dims = tuple(int(d) for d in struct.unpack_from("<" + "I" * int(ndim), buf, cursor)) if ndim > 0 else ()
    total_elem = int(math.prod(dims)) if dims else 1
    return dims, total_elem, fim_dims


def codificar_dfloat11_bloco(pesos_brutos: np.ndarray, formato: str = "auto") -> bytes:
    """Codifica um bloco de pesos `BF16` (`uint16`) ou `FP8 E4M3FNUZ` (`uint8`) com o codec lossless `DFloat11` (`0-ULP`).

    @param pesos_brutos Array NumPy contendo os padrões binários brutos (`uint16` para BF16; `uint8` para FP8).
    @param formato `'auto'`, `'BF16'` ou `'FP8'`.
    @return Bytes do bloco comprimido incluindo cabeçalho, tabela Huffman canônica, bitstream de expoentes e payloads.
    @throws ValueError Se o dtype/formato for inválido.
    @llmdoc Implementa Huffman canônico prefix-free (`1..15` bits) sobre o expoente com símbolo dedicado para o zero
            positivo exato (`0x0000` -> símbolo `256` em BF16; `0x00` -> símbolo `16` em FP8) que omite sinal e
            mantissa (`0` bits extras), empacotando os códigos variáveis em tempo linear via acumulação disjunta
            `np.bincount` em C puro (sem loops Python por elemento).
    """
    arr = np.asarray(pesos_brutos)
    fmt = _inferir_formato_bloco(arr, formato)
    eh_fp8 = fmt == "FP8"
    eh_nd, bytes_shape = _serializar_shape_cabecalho(arr.shape)

    plano = arr.view(np.uint8 if eh_fp8 else np.uint16).ravel()
    n_elem = int(plano.size)

    if n_elem == 0:
        flags = (1 if eh_fp8 else 0) | (2 if eh_nd else 0)
        return MAGICA_DFLOAT11 + struct.pack("<B", flags) + bytes_shape

    if eh_fp8:
        n_simbolos = 17
        simb_zero = 16
        eh_zero = plano == 0
        simbolos = np.where(eh_zero, simb_zero, (plano >> 3) & 0x0F).astype(np.uint16)
        nao_zeros = plano[~eh_zero]
        nibbles_payload = (((nao_zeros >> 7) << 3) | (nao_zeros & 0x07)).astype(np.uint8)
        bytes_payload = _empacotar_nibbles_u8(nibbles_payload)
    else:
        n_simbolos = 257
        simb_zero = 256
        eh_zero = plano == 0
        simbolos = np.where(eh_zero, simb_zero, (plano >> 7) & 0xFF).astype(np.uint16)
        nao_zeros = plano[~eh_zero]
        bytes_payload = ((((nao_zeros >> 15) << 7) | (nao_zeros & 0x7F)).astype(np.uint8)).tobytes()

    freq = np.bincount(simbolos, minlength=n_simbolos)
    ativos = np.flatnonzero(freq > 0)

    # Bloco degenerado (1 único símbolo de expoente em todo o tensor -> 0 bits no stream Huffman).
    if ativos.size == 1:
        simbolo_unico = int(ativos[0])
        flags = (1 if eh_fp8 else 0) | (2 if eh_nd else 0) | 4
        return (
            MAGICA_DFLOAT11
            + struct.pack("<B", flags)
            + bytes_shape
            + struct.pack("<H", simbolo_unico)
            + bytes_payload
        )

    comprimentos = _construir_comprimentos_huffman_limitados(freq, COMPRIMENTO_MAX_HUFFMAN)
    codigos = _codigos_canonicos_huffman(comprimentos)

    # Serialização adaptativa da tabela canônica: esparsa `(simbolo, comp)` se compacta, ou densa em nibbles (4 bits/símbolo).
    bytes_tab_densa = _empacotar_nibbles_u8(comprimentos)
    usar_tab_esparsa = (not eh_fp8) and (1 + int(ativos.size) * 2 < len(bytes_tab_densa))
    if usar_tab_esparsa:
        partes_tab = [struct.pack("<B", int(ativos.size))]
        for s in ativos.tolist():
            # `s` em `0..256` (9 bits) + `comp` em `1..15` (4 bits) cabem em `1 uint16`!
            partes_tab.append(struct.pack("<H", (int(s) & 0x1FF) | ((int(comprimentos[s]) & 0x0F) << 9)))
        bytes_tabela = b"".join(partes_tab)
    else:
        bytes_tabela = bytes_tab_densa

    # Empacotamento vetorizado MSB-first dos códigos de comprimento variável (`1..15` bits) via `np.bincount`.
    lens_elem = comprimentos[simbolos].astype(np.int64)
    vals_elem = codigos[simbolos].astype(np.uint64)
    bit_fim = np.cumsum(lens_elem, dtype=np.int64)
    total_bits = int(bit_fim[-1])
    bit_ini = bit_fim - lens_elem

    w_idx = bit_ini >> 5
    shift64 = (64 - (bit_ini & 31) - lens_elem).astype(np.uint64)
    chunk64 = vals_elem << shift64
    hi32 = (chunk64 >> np.uint64(32)).astype(np.float64)
    lo32 = (chunk64 & np.uint64(0xFFFFFFFF)).astype(np.float64)

    n_palavras = int((total_bits + 31) >> 5) + 1
    acc_hi = np.bincount(w_idx, weights=hi32, minlength=n_palavras).astype(np.uint32)
    acc_lo = np.bincount(w_idx + 1, weights=lo32, minlength=n_palavras).astype(np.uint32)
    n_bytes_huff = (total_bits + 7) >> 3
    bytes_huff = (acc_hi | acc_lo).astype(">u4").tobytes()[:n_bytes_huff]

    flags = (1 if eh_fp8 else 0) | (2 if eh_nd else 0) | (8 if usar_tab_esparsa else 0)
    return (
        MAGICA_DFLOAT11
        + struct.pack("<B", flags)
        + bytes_shape
        + bytes_tabela
        + struct.pack("<Q", total_bits)
        + bytes_huff
        + bytes_payload
    )


def decodificar_dfloat11_bloco(dados: bytes | bytearray | memoryview) -> np.ndarray:
    """Decodifica um bloco `DFloat11` restaurando os bits `uint16` (`BF16`) ou `uint8` (`FP8`) com `0-ULP` exato.

    @param dados Buffer comprimido produzido por `codificar_dfloat11_bloco`.
    @return Array NumPy (`uint16` para BF16; `uint8` para FP8) com `shape` e padrões binários idênticos ao original.
    @throws ValueError Se o cabeçalho mágico, tabela canônica ou tamanho do bitstream for inválido.
    @llmdoc Utiliza tabela de lookup direta `2^{L_max}` (`L_max <= 15`) em janela deslizante de 64 bits para decodificar
            cada expoente em O(1), seguida de recomposição algébrica vetorizada de sinal, expoente e mantissa.
    """
    buf = memoryview(dados)
    if len(buf) < 5 or bytes(buf[:4]) != MAGICA_DFLOAT11:
        raise ValueError("Cabeçalho mágico DFloat11 ('DF11') ausente ou corrompido")
    (flags,) = struct.unpack_from("<B", buf, 4)
    eh_fp8 = (flags & 1) != 0
    eh_nd = (flags & 2) != 0
    eh_constante = (flags & 4) != 0
    tab_esparsa = (flags & 8) != 0

    dtype_saida = np.uint8 if eh_fp8 else np.uint16
    n_simbolos = 17 if eh_fp8 else 257
    simb_zero = 16 if eh_fp8 else 256

    shape, n_elem, cursor = _desserializar_shape_cabecalho(buf, 5, eh_nd)
    if n_elem == 0:
        return np.empty(shape, dtype=dtype_saida)

    if eh_constante:
        if cursor + 2 > len(buf):
            raise ValueError("Bloco DFloat11 constante truncado")
        (simbolo_unico,) = struct.unpack_from("<H", buf, cursor)
        cursor += 2
        if simbolo_unico >= n_simbolos:
            raise ValueError(f"Símbolo constante inválido ({simbolo_unico}) para alfabeto de {n_simbolos}")
        simbolos = np.full(n_elem, simbolo_unico, dtype=np.uint16)
    else:
        if tab_esparsa:
            if cursor + 1 > len(buf):
                raise ValueError("Tabela Huffman esparsa truncada")
            (qtd_ativos,) = struct.unpack_from("<B", buf, cursor)
            cursor += 1
            fim_tab = cursor + 2 * int(qtd_ativos)
            if fim_tab > len(buf):
                raise ValueError("Entradas da tabela Huffman esparsa truncadas")
            comprimentos = np.zeros(n_simbolos, dtype=np.uint8)
            entradas = struct.unpack_from("<" + "H" * int(qtd_ativos), buf, cursor)
            cursor = fim_tab
            for item in entradas:
                s = int(item) & 0x1FF
                comp = (int(item) >> 9) & 0x0F
                if s >= n_simbolos or comp == 0:
                    raise ValueError("Entrada inválida na tabela Huffman esparsa")
                comprimentos[s] = comp
        else:
            n_bytes_tab = (n_simbolos + 1) >> 1
            if cursor + n_bytes_tab > len(buf):
                raise ValueError("Tabela Huffman densa truncada")
            comprimentos = _desempacotar_nibbles_u8(buf[cursor : cursor + n_bytes_tab], n_simbolos)
            cursor += n_bytes_tab

        if cursor + 8 > len(buf):
            raise ValueError("Comprimento em bits do stream Huffman truncado")
        (total_bits,) = struct.unpack_from("<Q", buf, cursor)
        cursor += 8
        n_bytes_huff = int((total_bits + 7) >> 3)
        if cursor + n_bytes_huff > len(buf):
            raise ValueError("Bitstream Huffman truncado no bloco DFloat11")

        codigos = _codigos_canonicos_huffman(comprimentos)
        l_max = int(comprimentos.max())
        if l_max <= 0 or l_max > COMPRIMENTO_MAX_HUFFMAN:
            raise ValueError(f"Comprimento máximo Huffman inválido: {l_max}")
        if int(np.count_nonzero(comprimentos > 0)) < 2:
            raise ValueError("Tabela Huffman não-constante exige ao menos 2 símbolos ativos")
        tam_lut = 1 << l_max
        soma_kraft = sum(1 << (l_max - int(comp)) for comp in comprimentos if int(comp) > 0)
        if soma_kraft != tam_lut:
            raise ValueError(
                f"Tabela Huffman viola igualdade de Kraft (soma={soma_kraft}, esperado={tam_lut})"
            )
        mascara_lut = tam_lut - 1
        lut_simb = np.zeros(tam_lut, dtype=np.uint16)
        lut_comp = np.zeros(tam_lut, dtype=np.uint8)
        for s in range(n_simbolos):
            comp = int(comprimentos[s])
            if comp > 0:
                desl = l_max - comp
                ini_l = int(codigos[s]) << desl
                fim_l = (int(codigos[s]) + 1) << desl
                if ini_l < 0 or fim_l > tam_lut:
                    raise ValueError("Código canônico Huffman fora dos limites da LUT")
                lut_simb[ini_l:fim_l] = s
                lut_comp[ini_l:fim_l] = comp
        if bool((lut_comp == 0).any()):
            raise ValueError("Tabela de lookup Huffman incompleta (entradas com comprimento zero)")

        lut_simb_lista = lut_simb.tolist()
        lut_comp_lista = lut_comp.tolist()

        # Preenche folga de 8 bytes alinhada a 4 bytes para recarga de 32 bits com verificação explícita de limite.
        resto4 = (-n_bytes_huff) & 3
        bloco_huff_pad = bytes(buf[cursor : cursor + n_bytes_huff]) + (b"\x00" * (resto4 + 8))
        palavras_u32 = np.frombuffer(bloco_huff_pad, dtype=">u4").tolist()
        n_palavras_u32 = len(palavras_u32)
        cursor += n_bytes_huff

        simbolos_lista = [0] * n_elem
        acc = 0
        disp = 0
        idx_w = 0
        bits_lidos = 0
        for i in range(n_elem):
            if disp < l_max:
                if idx_w >= n_palavras_u32:
                    raise ValueError("Bitstream Huffman esgotado prematuramente no bloco DFloat11")
                acc = ((acc << 32) | palavras_u32[idx_w]) & 0xFFFFFFFFFFFFFFFF
                disp += 32
                idx_w += 1
            chave = (acc >> (disp - l_max)) & mascara_lut
            simbolos_lista[i] = lut_simb_lista[chave]
            passo = lut_comp_lista[chave]
            disp -= passo
            bits_lidos += passo

        if bits_lidos != int(total_bits):
            raise ValueError(
                f"Contagem de bits Huffman divergente na decodificação: lidos {bits_lidos}, esperado {total_bits}"
            )
        simbolos = np.asarray(simbolos_lista, dtype=np.uint16)

    mascara_nz = simbolos != simb_zero
    qtd_nz = int(np.count_nonzero(mascara_nz))

    if eh_fp8:
        n_bytes_pay = (qtd_nz + 1) >> 1
        if cursor + n_bytes_pay != len(buf):
            raise ValueError("Tamanho da seção de payload FP8 divergente no bloco DFloat11")
        saida_u8 = np.zeros(n_elem, dtype=np.uint8)
        if qtd_nz > 0:
            pay_nib = _desempacotar_nibbles_u8(buf[cursor : cursor + n_bytes_pay], qtd_nz)
            exp_nz = simbolos[mascara_nz].astype(np.uint8)
            saida_u8[mascara_nz] = (((pay_nib >> 3) & 1) << 7) | ((exp_nz & 0x0F) << 3) | (pay_nib & 0x07)
        return saida_u8.reshape(shape)

    if cursor + qtd_nz != len(buf):
        raise ValueError("Tamanho da seção de payload BF16 divergente no bloco DFloat11")
    saida_u16 = np.zeros(n_elem, dtype=np.uint16)
    if qtd_nz > 0:
        pay_u8 = np.frombuffer(buf[cursor : cursor + qtd_nz], dtype=np.uint8, count=qtd_nz).astype(np.uint16)
        exp_nz = simbolos[mascara_nz]
        saida_u16[mascara_nz] = (((pay_u8 >> 7) & 1) << 15) | ((exp_nz & 0xFF) << 7) | (pay_u8 & 0x7F)
    return saida_u16.reshape(shape)


def _empacotar_codigos_fixos(codigos: np.ndarray, bits_por_codigo: int) -> bytes:
    """Empacota códigos inteiros de largura fixa (`2` ou `3` bits) em bytes MSB-first alinhados.

    @param codigos Array 1D `uint8` com valores em `[0, 2^bits_por_codigo)`.
    @param bits_por_codigo Largura fixa em bits (`2` para `Top-3`, `3` para `Top-7`).
    @return Sequência `bytes` de tamanho exato `ceil(len(codigos) * bits_por_codigo / 8)`.
    @throws ValueError Se `bits_por_codigo` não for `2` ou `3`.
    @llmdoc Vetorizado em blocos de 4 códigos (1 byte para 2 bits) ou 8 códigos (24 bits = 3 bytes para 3 bits).
    """
    n = int(codigos.size)
    if n == 0:
        return b""
    if bits_por_codigo == 2:
        resto = (-n) & 3
        c = np.pad(codigos, (0, resto)) if resto else codigos
        emp = ((c[0::4] << 6) | (c[1::4] << 4) | (c[2::4] << 2) | (c[3::4] & 3)).astype(np.uint8)
        return emp.tobytes()
    if bits_por_codigo == 3:
        n_bytes = (n * 3 + 7) >> 3
        resto = (-n) & 7
        c = (np.pad(codigos, (0, resto)) if resto else codigos).astype(np.uint32).reshape(-1, 8)
        v24 = (
            (c[:, 0] << 21)
            | (c[:, 1] << 18)
            | (c[:, 2] << 15)
            | (c[:, 3] << 12)
            | (c[:, 4] << 9)
            | (c[:, 5] << 6)
            | (c[:, 6] << 3)
            | (c[:, 7] & 7)
        )
        trios = np.empty((v24.size, 3), dtype=np.uint8)
        trios[:, 0] = (v24 >> 16) & 0xFF
        trios[:, 1] = (v24 >> 8) & 0xFF
        trios[:, 2] = v24 & 0xFF
        return trios.ravel()[:n_bytes].tobytes()
    raise ValueError(f"Largura de código fixo não suportada no ZipServ: {bits_por_codigo}")


def _desempacotar_codigos_fixos(dados: memoryview | bytes, quantidade: int, bits_por_codigo: int) -> np.ndarray:
    """Desempacota `quantidade` códigos de `2` ou `3` bits a partir de um buffer MSB-first alinhado em bytes.

    @param dados Buffer de entrada.
    @param quantidade Número de códigos a extrair.
    @param bits_por_codigo Largura em bits (`2` ou `3`).
    @return Array 1D `uint8` de tamanho `quantidade`.
    @throws ValueError Se `bits_por_codigo` não for `2` ou `3`.
    @llmdoc Inversa exata e 100% vetorizada de `_empacotar_codigos_fixos`.
    """
    if quantidade <= 0:
        return np.empty(0, dtype=np.uint8)
    if bits_por_codigo == 2:
        n_bytes = (quantidade + 3) >> 2
        b = np.frombuffer(dados, dtype=np.uint8, count=n_bytes)
        out = np.empty(n_bytes * 4, dtype=np.uint8)
        out[0::4] = (b >> 6) & 3
        out[1::4] = (b >> 4) & 3
        out[2::4] = (b >> 2) & 3
        out[3::4] = b & 3
        return out[:quantidade]
    if bits_por_codigo == 3:
        n_bytes = (quantidade * 3 + 7) >> 3
        pad_b = (-n_bytes) % 3
        bruto = bytes(dados[:n_bytes]) + (b"\x00" * pad_b) if pad_b else dados[:n_bytes]
        trios = np.frombuffer(bruto, dtype=np.uint8).reshape(-1, 3).astype(np.uint32)
        v24 = (trios[:, 0] << 16) | (trios[:, 1] << 8) | trios[:, 2]
        deslocamentos = np.array([21, 18, 15, 12, 9, 6, 3, 0], dtype=np.uint32)
        cods = ((v24[:, None] >> deslocamentos) & 7).astype(np.uint8).ravel()
        return cods[:quantidade]
    raise ValueError(f"Largura de código fixo não suportada no ZipServ: {bits_por_codigo}")


def codificar_zipserv_bitmap32(
    pesos_brutos: np.ndarray,
    *,
    formato: str = "auto",
    top_k: int | None = None,
) -> bytes:
    """Codifica um bloco `BF16` ou `FP8` no formato GPU Bitplane `ZipServ Bitmap32` (`TCA-TBE`, `0-ULP`).

    @param pesos_brutos Array NumPy com padrões binários brutos (`uint16` para BF16; `uint8` para FP8).
    @param formato `'auto'`, `'BF16'` ou `'FP8'`.
    @param top_k Cardinalidade da tabela de expoentes frequentes: `7` (`3 bits` hit, padrão BF16) ou
                 `3` (`2 bits` hit, padrão FP8 quando `None`).
    @return Bytes alinhados fisicamente contendo cabeçalho, tabela `Top-K`, bitmaps `uint32_t` por grupo de 32 pesos,
            bitplane compacto de índices frequentes, cauda de expoentes raros e bitplane de sinal+mantissa.
    @throws ValueError Se `top_k` não for `7` ou `3`, ou se `formato` for incompatível.
    @llmdoc Reproduz a decomposição SIMT constante de ASPLOS'26 (`ZipServ TCA-TBE`): 1 `uint32_t` bitmap a cada 32
            pesos separa hits `Top-7` (`3 bits`) / `Top-3` (`2 bits`) da cauda bruta (`8 bits` BF16 / `4 bits` FP8),
            preservando 100% dos bits de sinal e mantissa (incluindo `-0.0`, `+0.0`, subnormais e NaNs).
    """
    arr = np.asarray(pesos_brutos)
    fmt = _inferir_formato_bloco(arr, formato)
    eh_fp8 = fmt == "FP8"
    k_efetivo = (3 if eh_fp8 else 7) if top_k is None else int(top_k)
    if k_efetivo not in (3, 7):
        raise ValueError(f"top_k no ZipServ Bitmap32 deve ser 7 (3 bits) ou 3 (2 bits), recebido {k_efetivo}")
    bits_hit = 2 if k_efetivo == 3 else 3
    eh_nd, bytes_shape = _serializar_shape_cabecalho(arr.shape)

    plano = arr.view(np.uint8 if eh_fp8 else np.uint16).ravel()
    n_elem = int(plano.size)
    flags = (1 if eh_fp8 else 0) | (2 if eh_nd else 0) | ((k_efetivo & 0x0F) << 2)
    if n_elem == 0:
        return MAGICA_ZIPSERV + struct.pack("<B", flags) + bytes_shape

    if eh_fp8:
        n_exp_dom = 16
        expoentes = ((plano >> 3) & 0x0F).astype(np.uint8)
        sinal_mant = (((plano >> 7) << 3) | (plano & 0x07)).astype(np.uint8)
        bytes_sinal_mant = _empacotar_nibbles_u8(sinal_mant)
    else:
        n_exp_dom = 256
        expoentes = ((plano >> 7) & 0xFF).astype(np.uint8)
        sinal_mant = (((plano >> 15) << 7) | (plano & 0x7F)).astype(np.uint8)
        bytes_sinal_mant = sinal_mant.tobytes()

    freq_exp = np.bincount(expoentes, minlength=n_exp_dom)
    # Ordena por maior frequência e desempata pelo menor valor de expoente (100% determinístico).
    ordem_top = sorted(range(n_exp_dom), key=lambda e: (-int(freq_exp[e]), e))[:k_efetivo]
    tabela_top = np.asarray(ordem_top, dtype=np.uint8)

    lut_rank = np.full(n_exp_dom, -1, dtype=np.int8)
    lut_rank[tabela_top] = np.arange(k_efetivo, dtype=np.int8)
    ranks = lut_rank[expoentes]
    mascara_hit = ranks >= 0

    # Agrupa em blocos de 32 pesos gerando 1 `uint32_t` bitmap por grupo (`4 * n_grupos` bytes exatos).
    n_grupos = (n_elem + 31) >> 5
    n_pad = (n_grupos << 5) - n_elem
    mascara_pad = np.pad(mascara_hit, (0, n_pad), constant_values=False) if n_pad else mascara_hit
    pesos_bits = (np.uint32(1) << np.arange(32, dtype=np.uint32))
    bitmaps_u32 = np.sum(mascara_pad.reshape(n_grupos, 32).astype(np.uint32) * pesos_bits[None, :], axis=1, dtype=np.uint32)
    bytes_bitmaps = bitmaps_u32.astype("<u4").tobytes()

    codigos_hit = ranks[mascara_hit].astype(np.uint8)
    bytes_hits = _empacotar_codigos_fixos(codigos_hit, bits_hit)

    cauda_miss = expoentes[~mascara_hit]
    bytes_cauda = _empacotar_nibbles_u8(cauda_miss) if eh_fp8 else cauda_miss.tobytes()

    return (
        MAGICA_ZIPSERV
        + struct.pack("<B", flags)
        + bytes_shape
        + tabela_top.tobytes()
        + bytes_bitmaps
        + bytes_hits
        + bytes_cauda
        + bytes_sinal_mant
    )


def decodificar_zipserv_bitmap32(dados: bytes | bytearray | memoryview) -> np.ndarray:
    """Decodifica um bloco `ZipServ Bitmap32` restaurando os bits `uint16` (`BF16`) ou `uint8` (`FP8`) com `0-ULP` exato.

    @param dados Buffer comprimido produzido por `codificar_zipserv_bitmap32`.
    @return Array NumPy (`uint16` para BF16; `uint8` para FP8) idêntico bit a bit ao tensor original.
    @throws ValueError Se o cabeçalho mágico, flags ou tamanho físico dos bitplanes estiver inválido.
    @llmdoc Decodificação 100% vetorizada em NumPy sem nenhum laço Python sobre os elementos.
    """
    buf = memoryview(dados)
    if len(buf) < 5 or bytes(buf[:4]) != MAGICA_ZIPSERV:
        raise ValueError("Cabeçalho mágico ZipServ ('ZS32') ausente ou corrompido")
    (flags,) = struct.unpack_from("<B", buf, 4)
    eh_fp8 = (flags & 1) != 0
    eh_nd = (flags & 2) != 0
    k_efetivo = (flags >> 2) & 0x0F
    if k_efetivo not in (3, 7):
        raise ValueError(f"Cardinalidade Top-K inválida no cabeçalho ZipServ: {k_efetivo}")
    bits_hit = 2 if k_efetivo == 3 else 3
    dtype_saida = np.uint8 if eh_fp8 else np.uint16

    shape, n_elem, cursor = _desserializar_shape_cabecalho(buf, 5, eh_nd)
    if n_elem == 0:
        return np.empty(shape, dtype=dtype_saida)

    if cursor + k_efetivo > len(buf):
        raise ValueError("Tabela Top-K truncada no bloco ZipServ")
    tabela_top = np.frombuffer(buf, dtype=np.uint8, count=k_efetivo, offset=cursor)
    if eh_fp8 and bool((tabela_top >= 16).any()):
        raise ValueError("Entrada de expoente FP8 fora de faixa (>= 16) na tabela Top-K ZipServ")
    cursor += k_efetivo

    n_grupos = (n_elem + 31) >> 5
    bytes_bm = n_grupos * 4
    if cursor + bytes_bm > len(buf):
        raise ValueError("Seção de bitmaps uint32 truncada no bloco ZipServ")
    bitmaps_u32 = np.frombuffer(buf, dtype="<u4", count=n_grupos, offset=cursor)
    cursor += bytes_bm

    desl32 = np.arange(32, dtype=np.uint32)
    mascara_hit = (((bitmaps_u32[:, None] >> desl32[None, :]) & 1) != 0).ravel()[:n_elem]
    qtd_hits = int(np.count_nonzero(mascara_hit))
    qtd_miss = n_elem - qtd_hits

    n_bytes_hits = ((qtd_hits + 3) >> 2) if bits_hit == 2 else ((qtd_hits * 3 + 7) >> 3)
    if cursor + n_bytes_hits > len(buf):
        raise ValueError("Bitplane de índices Top-K truncado no bloco ZipServ")
    ranks_hit = _desempacotar_codigos_fixos(buf[cursor : cursor + n_bytes_hits], qtd_hits, bits_hit)
    cursor += n_bytes_hits

    n_bytes_cauda = ((qtd_miss + 1) >> 1) if eh_fp8 else qtd_miss
    if cursor + n_bytes_cauda > len(buf):
        raise ValueError("Bitplane de cauda de expoentes truncado no bloco ZipServ")
    if eh_fp8:
        exp_miss = _desempacotar_nibbles_u8(buf[cursor : cursor + n_bytes_cauda], qtd_miss)
    else:
        exp_miss = np.frombuffer(buf, dtype=np.uint8, count=qtd_miss, offset=cursor)
    cursor += n_bytes_cauda

    expoentes = np.empty(n_elem, dtype=np.uint8)
    if qtd_hits > 0:
        if int(ranks_hit.max()) >= k_efetivo:
            raise ValueError(
                f"Índice de rank Top-K fora de faixa no bloco ZipServ: max={int(ranks_hit.max())} >= {k_efetivo}"
            )
        expoentes[mascara_hit] = tabela_top[ranks_hit]
    if qtd_miss > 0:
        expoentes[~mascara_hit] = exp_miss

    if eh_fp8:
        n_bytes_sm = (n_elem + 1) >> 1
        if cursor + n_bytes_sm != len(buf):
            raise ValueError("Bitplane de sinal+mantissa FP8 divergente no bloco ZipServ")
        sm = _desempacotar_nibbles_u8(buf[cursor : cursor + n_bytes_sm], n_elem)
        saida_u8 = (((sm >> 3) & 1) << 7) | ((expoentes & 0x0F) << 3) | (sm & 0x07)
        return saida_u8.astype(np.uint8).reshape(shape)

    if cursor + n_elem != len(buf):
        raise ValueError("Bitplane de sinal+mantissa BF16 divergente no bloco ZipServ")
    sm16 = np.frombuffer(buf, dtype=np.uint8, count=n_elem, offset=cursor).astype(np.uint16)
    exp16 = expoentes.astype(np.uint16)
    saida_u16 = (((sm16 >> 7) & 1) << 15) | ((exp16 & 0xFF) << 7) | (sm16 & 0x7F)
    return saida_u16.reshape(shape)


def _fracao_trafego_decode_familia(
    familia: str,
    lote_b: int,
    *,
    num_experts: int,
    top_k_moe: int,
    bytes_familia: int,
    colunas_ple: int = 160,
    num_tabelas_ple: int = 1,
) -> float:
    """Estima a fração física de bytes lidos da HBM3 por passo unário de decode para uma família de pesos.

    @param familia Nome da família canônica (`MoE_FP8`, `GDN_FP8`, `OutProj_BF16`, etc.).
    @param lote_b Tamanho do lote ativo no decode (`B=1` ou `B=8`).
    @param num_experts Número total de experts roteados por camada (`E=256` Qwen4, `E=512` Flash-Next).
    @param top_k_moe Experts selecionados por token (`K=8` Qwen4, `K=10` Flash-Next).
    @param bytes_familia Volume total residente da família em bytes.
    @param colunas_ple Largura em bytes de cada linha da tabela Engram PLE (`128` ou `160`).
    @param num_tabelas_ple Quantidade de tabelas PLE consultadas por passo (`>= 1`).
    @return Fração esperada em `[0.0, 1.0]` lida por passo de decode.
    @llmdoc Matrizes densas são lidas integralmente (`1.0`) independentemente de `B`; `MoE_FP8` segue a cobertura
            probabilística `1 - (1 - K/E)^B`; `PLE_FP8` lê `16 * B * num_tabelas_ple` linhas esparsas por passo.
    """
    if bytes_familia <= 0:
        return 0.0
    if familia == "MoE_FP8":
        if num_experts <= 0 or top_k_moe <= 0:
            return 1.0
        p_um_token = min(1.0, float(top_k_moe) / float(num_experts))
        return 1.0 - ((1.0 - p_um_token) ** max(1, int(lote_b)))
    if familia == "PLE_FP8":
        n_tabs = max(1, int(num_tabelas_ple))
        bytes_lidos = float(max(1, int(lote_b)) * 16 * colunas_ple * n_tabs)
        return min(1.0, bytes_lidos / float(bytes_familia))
    return 1.0


def _detectar_hiperparametros_moe_pasta(pasta: Path) -> tuple[int, int, int]:
    """Extrai `(num_experts, top_k_moe, colunas_ple)` procurando `config.json` em `pasta` e ancestrais próximos.

    @param pasta Diretório do modelo ou pai do arquivo `.safetensors` (inclusive subpastas `shards/`).
    @return Tupla `(num_experts, top_k_moe, colunas_ple)` com fallback `(256, 8, 128)`.
    @llmdoc Suporta `config.json` direto ou aninhado em `text_config` (Qwen3.8-Flash-Next e Qwen4-35B-A3B).
    """
    pasta_res = pasta.resolve()
    arq_cfg: Path | None = None
    for cand_dir in (pasta_res, *pasta_res.parents[:3]):
        cand_arq = cand_dir / "config.json"
        if cand_arq.is_file():
            arq_cfg = cand_arq
            break
    if arq_cfg is None:
        return 256, 8, 128
    try:
        bruto = json.loads(arq_cfg.read_text(encoding="utf-8"))
        cfg = bruto.get("text_config") if isinstance(bruto, dict) and isinstance(bruto.get("text_config"), dict) else bruto
        if not isinstance(cfg, dict):
            return 256, 8, 128
        raw_exp = cfg.get("num_experts") if cfg.get("num_experts") is not None else cfg.get("moe_num_experts")
        raw_topk = cfg.get("num_experts_per_tok") if cfg.get("num_experts_per_tok") is not None else cfg.get("moe_top_k")
        num_exp = int(raw_exp) if raw_exp is not None else 0
        top_k = int(raw_topk) if raw_topk is not None else (8 if num_exp > 0 else 0)
        oculto = int(cfg.get("hidden_size") or 2048)
        col_ple = 160 if oculto >= 2560 else 128
        return num_exp, top_k, col_ple
    except Exception:
        return 256, 8, 128


def auditar_safetensors(
    caminhos: Sequence[str | Path],
    *,
    blocos_amostra: int = 16,
    tamanho_bloco: int = 16384,
    max_tensores_amostra_grupo: int = 128,
    num_experts_padrao: int | None = None,
    top_k_moe_padrao: int | None = None,
) -> dict[str, Any]:
    """Executa a auditoria empírica completa (Módulo A) sobre arquivos ou diretórios `.safetensors`.

    @param caminhos Lista de caminhos de arquivos `.safetensors` ou diretórios contendo checkpoints.
    @param blocos_amostra Número de blocos estratificados amostrados por tensor grande (`<= 0` = integral em 100% dos tensores).
    @param tamanho_bloco Quantidade de elementos por bloco amostrado (padrão `16.384`).
    @param max_tensores_amostra_grupo Teto de tensores medidos por codecs em cada grupo `(pasta, familia, dtype)` quando
                                      `blocos_amostra > 0` (`<= 0` mede 100% dos tensores; padrão `128` mantém `< 15 s`
                                      mesmo em checkpoints MoE com `> 70.000` matrizes individuais por expert).
    @param num_experts_padrao Sobrescrita opcional de `E` para estimativa de tráfego MoE em `B=1`/`B=8`.
    @param top_k_moe_padrao Sobrescrita opcional de `K` para estimativa de tráfego MoE em `B=1`/`B=8`.
    @return Dicionário estruturado com métricas por família, resumo global de VRAM e tráfego `B=1`/`B=8` e tempo gasto.
    @throws FileNotFoundError Se um caminho informado não existir.
    @throws ValueError Se um arquivo não for `.safetensors`, não houver tensores válidos ou houver dtype desconhecido.
    @llmdoc Inventaria 100% dos cabeçalhos `.safetensors` (contagem exata de tensores, pesos, bytes de VRAM e fração de
            tráfego `B=1`/`B=8` usando o `config.json` de cada modelo) e mede os codecs `DFloat11` e `ZipServ Bitmap32`
            via `mmap` (100% integral quando `blocos_amostra <= 0`, ou amostragem estratificada por grupo quando `> 0`).
    """
    t0 = time.monotonic()
    arquivos: list[Path] = []
    for item in caminhos:
        p = Path(item)
        if not p.exists():
            raise FileNotFoundError(f"Caminho para auditoria .safetensors não existe: {p}")
        if p.is_file():
            if p.suffix != ".safetensors":
                raise ValueError(f"Arquivo inválido para auditoria .safetensors (esperado sufixo .safetensors): {p}")
            arquivos.append(p)
        elif p.is_dir():
            encontrados = sorted(p.rglob("*.safetensors"))
            if not encontrados:
                raise ValueError(f"Nenhum arquivo .safetensors encontrado no diretório: {p}")
            arquivos.extend(encontrados)

    if not arquivos:
        raise ValueError("Nenhum arquivo .safetensors fornecido para auditoria")

    def _novo_acum_familia() -> dict[str, float]:
        return {
            "tensores": 0.0,
            "pesos_totais": 0.0,
            "pesos_amostrados": 0.0,
            "bits_brutos_totais": 0.0,
            "bits_shannon_h0_totais": 0.0,
            "bits_dfloat11_teorico_totais": 0.0,
            "bits_dfloat11_real_totais": 0.0,
            "bits_zipserv_real_totais": 0.0,
            "bits_zipserv_top7_totais": 0.0,
            "trafego_b1_bruto_bytes": 0.0,
            "trafego_b1_df11_bytes": 0.0,
            "trafego_b1_zs_bytes": 0.0,
            "trafego_b8_bruto_bytes": 0.0,
            "trafego_b8_df11_bytes": 0.0,
            "trafego_b8_zs_bytes": 0.0,
        }

    acum_familias: dict[str, dict[str, float]] = {fam: _novo_acum_familia() for fam in FAMILIAS_CANONICAS}
    acum_por_pasta: dict[Path, dict[str, float]] = {}

    cache_hiper_pasta: dict[Path, tuple[int, int, int]] = {}
    info_arquivos: list[tuple[Path, int, int]] = []
    # Cada registro: (idx_arq, nome_t, info_t, dt_str, familia, n_total, bits_brutos_bp, f_t_b1, f_t_b8)
    registros_tensores: list[tuple[int, str, dict[str, Any], str, str, int, float, float, float]] = []
    indices_por_grupo: dict[tuple[Path, str, str], list[int]] = {}

    ultimo_e = 256
    ultimo_k = 8

    # Passo 1: inventário integral e validação fail-loud de 100% dos cabeçalhos `.safetensors`.
    for idx_arq, arq_st in enumerate(arquivos):
        pasta_arq_bruta = arq_st.parent.resolve()
        pasta_arq = next(
            (cand for cand in (pasta_arq_bruta, *pasta_arq_bruta.parents[:3]) if (cand / "config.json").is_file()),
            pasta_arq_bruta,
        )
        if pasta_arq not in cache_hiper_pasta:
            cache_hiper_pasta[pasta_arq] = _detectar_hiperparametros_moe_pasta(pasta_arq)
        e_det, k_det, ple_cols_arq = cache_hiper_pasta[pasta_arq]
        e_arq = int(num_experts_padrao) if num_experts_padrao is not None else e_det
        k_arq = int(top_k_moe_padrao) if top_k_moe_padrao is not None else k_det
        ultimo_e, ultimo_k = e_arq, k_arq

        tam_arq = arq_st.stat().st_size
        cabecalho, _, offset_dados = ler_cabecalho_safetensors(arq_st)
        info_arquivos.append((arq_st, offset_dados, tam_arq))

        for nome_t, info_t in cabecalho.items():
            dt_str = str(info_t.get("dtype", "")).upper()
            if dt_str not in MAPA_DTYPES_SAFETENSORS:
                raise ValueError(f"Dtype .safetensors não suportado no tensor {nome_t!r} ({arq_st}): {dt_str!r}")
            _, bytes_elem, bits_elem = MAPA_DTYPES_SAFETENSORS[dt_str]
            shape = tuple(int(d) for d in info_t["shape"])
            ini_rel, fim_rel = int(info_t["data_offsets"][0]), int(info_t["data_offsets"][1])
            abs_ini = offset_dados + ini_rel
            abs_fim = offset_dados + fim_rel
            if abs_ini < offset_dados or abs_fim < abs_ini or abs_fim > tam_arq:
                raise ValueError(f"Offsets fora dos limites [{ini_rel}, {fim_rel}) em {arq_st} ({tam_arq} bytes)")
            n_total = int(math.prod(shape)) if shape else 1
            if (fim_rel - ini_rel) != n_total * bytes_elem:
                raise ValueError(
                    f"Tamanho em bytes divergente para {nome_t!r} shape {shape} ({dt_str}): "
                    f"esperado {n_total * bytes_elem}, encontrado {fim_rel - ini_rel}"
                )
            if n_total <= 0:
                continue

            familia = classificar_familia_tensor(nome_t, dt_str, str(arq_st))
            bits_brutos_bp = float(bits_elem)
            bytes_t_bruto = (float(n_total) * bits_brutos_bp) / 8.0
            eh_tab_ple = familia == "PLE_FP8" and (
                "embedding" in nome_t.lower() or "tabela_ple" in nome_t.lower() or n_total >= 1_000_000
            )
            if familia == "PLE_FP8" and not eh_tab_ple:
                f_t_b1, f_t_b8 = 1.0, 1.0
            else:
                f_t_b1 = _fracao_trafego_decode_familia(
                    familia,
                    1,
                    num_experts=e_arq,
                    top_k_moe=k_arq,
                    bytes_familia=max(1, int(round(bytes_t_bruto))),
                    colunas_ple=ple_cols_arq,
                    num_tabelas_ple=1,
                )
                f_t_b8 = _fracao_trafego_decode_familia(
                    familia,
                    8,
                    num_experts=e_arq,
                    top_k_moe=k_arq,
                    bytes_familia=max(1, int(round(bytes_t_bruto))),
                    colunas_ple=ple_cols_arq,
                    num_tabelas_ple=1,
                )

            idx_reg = len(registros_tensores)
            registros_tensores.append(
                (idx_arq, nome_t, info_t, dt_str, familia, n_total, bits_brutos_bp, f_t_b1, f_t_b8)
            )
            indices_por_grupo.setdefault((pasta_arq, familia, dt_str), []).append(idx_reg)

    total_tensores = len(registros_tensores)
    if total_tensores == 0:
        raise ValueError("Nenhum tensor válido encontrado nos arquivos .safetensors auditados")

    # Seleciona quais tensores de cada grupo `(pasta, familia, dtype)` serão medidos via mmap + codecs.
    usar_subamostra_grupo = (blocos_amostra > 0) and (max_tensores_amostra_grupo > 0)
    selecionados_por_arq: dict[int, list[int]] = {}
    for idxs_g in indices_por_grupo.values():
        if usar_subamostra_grupo and len(idxs_g) > max_tensores_amostra_grupo:
            pos_esc = np.linspace(0, len(idxs_g) - 1, num=max_tensores_amostra_grupo, dtype=np.int64)
            escolhidos = [idxs_g[int(i)] for i in np.unique(pos_esc)]
        else:
            escolhidos = idxs_g
        for idx_r in escolhidos:
            idx_a = registros_tensores[idx_r][0]
            selecionados_por_arq.setdefault(idx_a, []).append(idx_r)

    # Passo 2: leitura zero-copy `mmap` e medição `0-ULP` dos tensores selecionados agrupados por arquivo.
    medicoes_reg: dict[int, tuple[int, float, float, float, float, float]] = {}
    for idx_a, lista_idxs in selecionados_por_arq.items():
        arq_st, offset_dados, _ = info_arquivos[idx_a]
        with arq_st.open("rb") as f_bin, mmap.mmap(f_bin.fileno(), 0, access=mmap.ACCESS_READ) as mapa:
            for idx_r in lista_idxs:
                _, _, info_t, dt_str, familia_r, _, bits_brutos_bp, _, _ = registros_tensores[idx_r]
                amostra, _, _ = amostrar_tensor_safetensors_mmap(
                    mapa,
                    offset_dados,
                    info_t,
                    blocos_amostra=blocos_amostra,
                    tamanho_bloco=tamanho_bloco,
                )
                n_amostra = int(amostra.size)
                if n_amostra <= 0:
                    continue
                eh_ple_u8 = familia_r == "PLE_FP8" and dt_str == "U8"
                dt_entropia = "F8_E4M3FNUZ" if eh_ple_u8 else dt_str
                teo = calcular_entropias_teoricas(amostra, dt_entropia)
                if dt_str in DTYPES_16BIT_BF16:
                    blob_df11 = codificar_dfloat11_bloco(amostra.view(np.uint16), formato="BF16")
                    blob_zs_otimo = codificar_zipserv_bitmap32(amostra.view(np.uint16), formato="BF16", top_k=7)
                    bp_df11_real = (len(blob_df11) * 8.0) / float(n_amostra)
                    bp_zs_real = (len(blob_zs_otimo) * 8.0) / float(n_amostra)
                    bp_zs_top7 = bp_zs_real
                elif dt_str in DTYPES_8BIT_FP8 or eh_ple_u8:
                    blob_df11 = codificar_dfloat11_bloco(amostra.view(np.uint8), formato="FP8")
                    blob_zs_top3 = codificar_zipserv_bitmap32(amostra.view(np.uint8), formato="FP8", top_k=3)
                    blob_zs_top7 = codificar_zipserv_bitmap32(amostra.view(np.uint8), formato="FP8", top_k=7)
                    bp_df11_real = (len(blob_df11) * 8.0) / float(n_amostra)
                    bp_zs_real = (len(blob_zs_top3) * 8.0) / float(n_amostra)
                    bp_zs_top7 = (len(blob_zs_top7) * 8.0) / float(n_amostra)
                else:
                    bp_df11_real = bits_brutos_bp
                    bp_zs_real = bits_brutos_bp
                    bp_zs_top7 = bits_brutos_bp

                medicoes_reg[idx_r] = (
                    n_amostra,
                    float(teo["shannon_h0"]),
                    float(teo["dfloat11_teorico"]),
                    bp_df11_real,
                    bp_zs_real,
                    bp_zs_top7,
                )

    # Passo 3: agregação exata ponderada por peso em cada grupo `(pasta, familia, dtype)` e família canônica.
    trafego_b1 = {"bruto_bytes": 0.0, "dfloat11_bytes": 0.0, "zipserv_bytes": 0.0}
    trafego_b8 = {"bruto_bytes": 0.0, "dfloat11_bytes": 0.0, "zipserv_bytes": 0.0}

    for (pasta_g, familia, _), idxs_g in indices_por_grupo.items():
        peso_med_g = 0.0
        soma_h0_g = 0.0
        soma_dft_g = 0.0
        soma_dfr_g = 0.0
        soma_zsr_g = 0.0
        soma_zs7_g = 0.0
        for idx_r in idxs_g:
            med = medicoes_reg.get(idx_r)
            if med is None:
                continue
            n_tot_r = float(registros_tensores[idx_r][5])
            peso_med_g += n_tot_r
            soma_h0_g += n_tot_r * med[1]
            soma_dft_g += n_tot_r * med[2]
            soma_dfr_g += n_tot_r * med[3]
            soma_zsr_g += n_tot_r * med[4]
            soma_zs7_g += n_tot_r * med[5]

        bits_bruto_g = registros_tensores[idxs_g[0]][6]
        media_h0_g = (soma_h0_g / peso_med_g) if peso_med_g > 0 else bits_bruto_g
        media_dft_g = (soma_dft_g / peso_med_g) if peso_med_g > 0 else bits_bruto_g
        media_dfr_g = (soma_dfr_g / peso_med_g) if peso_med_g > 0 else bits_bruto_g
        media_zsr_g = (soma_zsr_g / peso_med_g) if peso_med_g > 0 else bits_bruto_g
        media_zs7_g = (soma_zs7_g / peso_med_g) if peso_med_g > 0 else bits_bruto_g

        ac = acum_familias[familia]
        ac_pasta = acum_por_pasta.setdefault(pasta_g, _novo_acum_familia())
        for idx_r in idxs_g:
            _, _, _, _, _, n_total, bits_brutos_bp, f_t_b1, f_t_b8 = registros_tensores[idx_r]
            med = medicoes_reg.get(idx_r)
            if med is not None:
                n_amostra, bp_h0, bp_dft, bp_dfr, bp_zsr, bp_zs7 = med
            else:
                n_amostra = 0
                bp_h0, bp_dft, bp_dfr, bp_zsr, bp_zs7 = media_h0_g, media_dft_g, media_dfr_g, media_zsr_g, media_zs7_g

            nf = float(n_total)
            bytes_t_bruto = (nf * bits_brutos_bp) / 8.0
            bytes_t_df11 = (nf * bp_dfr) / 8.0
            bytes_t_zs = (nf * bp_zsr) / 8.0
            for destino_ac in (ac, ac_pasta):
                destino_ac["tensores"] += 1.0
                destino_ac["pesos_totais"] += nf
                destino_ac["pesos_amostrados"] += float(n_amostra)
                destino_ac["bits_brutos_totais"] += nf * bits_brutos_bp
                destino_ac["bits_shannon_h0_totais"] += nf * bp_h0
                destino_ac["bits_dfloat11_teorico_totais"] += nf * bp_dft
                destino_ac["bits_dfloat11_real_totais"] += nf * bp_dfr
                destino_ac["bits_zipserv_real_totais"] += nf * bp_zsr
                destino_ac["bits_zipserv_top7_totais"] += nf * bp_zs7
                destino_ac["trafego_b1_bruto_bytes"] += bytes_t_bruto * f_t_b1
                destino_ac["trafego_b1_df11_bytes"] += bytes_t_df11 * f_t_b1
                destino_ac["trafego_b1_zs_bytes"] += bytes_t_zs * f_t_b1
                destino_ac["trafego_b8_bruto_bytes"] += bytes_t_bruto * f_t_b8
                destino_ac["trafego_b8_df11_bytes"] += bytes_t_df11 * f_t_b8
                destino_ac["trafego_b8_zs_bytes"] += bytes_t_zs * f_t_b8

    relatorio_familias: dict[str, dict[str, Any]] = {}
    tot_pesos = 0.0
    tot_bits_brutos = 0.0
    tot_bits_h0 = 0.0
    tot_bits_df11_teo = 0.0
    tot_bits_df11_real = 0.0
    tot_bits_zs_real = 0.0

    for fam in FAMILIAS_CANONICAS:
        ac = acum_familias[fam]
        n_p = ac["pesos_totais"]
        if n_p <= 0:
            continue
        b_bruto = ac["bits_brutos_totais"]
        b_h0 = ac["bits_shannon_h0_totais"]
        b_df_teo = ac["bits_dfloat11_teorico_totais"]
        b_df_real = ac["bits_dfloat11_real_totais"]
        b_zs_real = ac["bits_zipserv_real_totais"]
        b_zs_top7 = ac["bits_zipserv_top7_totais"]

        bytes_brutos_fam = b_bruto / 8.0
        bytes_df_fam = b_df_real / 8.0
        bytes_zs_fam = b_zs_real / 8.0

        trafego_b1["bruto_bytes"] += ac["trafego_b1_bruto_bytes"]
        trafego_b1["dfloat11_bytes"] += ac["trafego_b1_df11_bytes"]
        trafego_b1["zipserv_bytes"] += ac["trafego_b1_zs_bytes"]
        trafego_b8["bruto_bytes"] += ac["trafego_b8_bruto_bytes"]
        trafego_b8["dfloat11_bytes"] += ac["trafego_b8_df11_bytes"]
        trafego_b8["zipserv_bytes"] += ac["trafego_b8_zs_bytes"]

        tot_pesos += n_p
        tot_bits_brutos += b_bruto
        tot_bits_h0 += b_h0
        tot_bits_df11_teo += b_df_teo
        tot_bits_df11_real += b_df_real
        tot_bits_zs_real += b_zs_real

        relatorio_familias[fam] = {
            "tensores": int(ac["tensores"]),
            "pesos": int(n_p),
            "pesos_amostrados": int(ac["pesos_amostrados"]),
            "bits_por_peso_bruto": b_bruto / n_p,
            "bits_por_peso_shannon_h0": b_h0 / n_p,
            "bits_por_peso_dfloat11_teorico": b_df_teo / n_p,
            "bits_por_peso_dfloat11_real": b_df_real / n_p,
            "bits_por_peso_zipserv_real": b_zs_real / n_p,
            "bits_por_peso_zipserv_top7": b_zs_top7 / n_p,
            "economia_pct_shannon_h0": 100.0 * (1.0 - b_h0 / b_bruto) if b_bruto > 0 else 0.0,
            "economia_pct_dfloat11_teorico": 100.0 * (1.0 - b_df_teo / b_bruto) if b_bruto > 0 else 0.0,
            "economia_pct_dfloat11_real": 100.0 * (1.0 - b_df_real / b_bruto) if b_bruto > 0 else 0.0,
            "economia_pct_zipserv_real": 100.0 * (1.0 - b_zs_real / b_bruto) if b_bruto > 0 else 0.0,
            "vram_bruta_mib": bytes_brutos_fam / (1024.0 * 1024.0),
            "vram_dfloat11_mib": bytes_df_fam / (1024.0 * 1024.0),
            "vram_zipserv_mib": bytes_zs_fam / (1024.0 * 1024.0),
            "trafego_decode_b1_bruto_mib": ac["trafego_b1_bruto_bytes"] / (1024.0 * 1024.0),
            "trafego_decode_b1_dfloat11_mib": ac["trafego_b1_df11_bytes"] / (1024.0 * 1024.0),
            "trafego_decode_b1_zipserv_mib": ac["trafego_b1_zs_bytes"] / (1024.0 * 1024.0),
            "trafego_decode_b8_bruto_mib": ac["trafego_b8_bruto_bytes"] / (1024.0 * 1024.0),
            "trafego_decode_b8_dfloat11_mib": ac["trafego_b8_df11_bytes"] / (1024.0 * 1024.0),
            "trafego_decode_b8_zipserv_mib": ac["trafego_b8_zs_bytes"] / (1024.0 * 1024.0),
        }

    def _pct_econ(novo: float, base: float) -> float:
        return 100.0 * (1.0 - novo / base) if base > 0 else 0.0

    vram_bruta_bytes = tot_bits_brutos / 8.0
    vram_df11_bytes = tot_bits_df11_real / 8.0
    vram_zs_bytes = tot_bits_zs_real / 8.0

    por_modelo: dict[str, dict[str, Any]] = {}
    nomes_usados: set[str] = set()
    for pasta_m, ac_m in sorted(acum_por_pasta.items(), key=lambda kv: str(kv[0])):
        nome_m = pasta_m.name or str(pasta_m)
        if nome_m in nomes_usados:
            nome_m = f"{pasta_m.parent.name}/{nome_m}" if pasta_m.parent else str(pasta_m)
        nomes_usados.add(nome_m)
        e_det_m, k_det_m, ple_m = cache_hiper_pasta[pasta_m]
        e_m = int(num_experts_padrao) if num_experts_padrao is not None else e_det_m
        k_m = int(top_k_moe_padrao) if top_k_moe_padrao is not None else k_det_m
        np_m = ac_m["pesos_totais"]
        vb_m = ac_m["bits_brutos_totais"] / 8.0
        vd_m = ac_m["bits_dfloat11_real_totais"] / 8.0
        vz_m = ac_m["bits_zipserv_real_totais"] / 8.0
        por_modelo[nome_m] = {
            "diretorio": str(pasta_m),
            "tensores_auditados": int(ac_m["tensores"]),
            "pesos_totais": int(np_m),
            "parametros_moe_decode": {"num_experts": e_m, "top_k": k_m, "colunas_ple": ple_m},
            "resumo_hbm3": {
                "bits_por_peso_bruto": (ac_m["bits_brutos_totais"] / np_m) if np_m > 0 else 0.0,
                "bits_por_peso_shannon_h0": (ac_m["bits_shannon_h0_totais"] / np_m) if np_m > 0 else 0.0,
                "bits_por_peso_dfloat11_teorico": (ac_m["bits_dfloat11_teorico_totais"] / np_m) if np_m > 0 else 0.0,
                "bits_por_peso_dfloat11_real": (ac_m["bits_dfloat11_real_totais"] / np_m) if np_m > 0 else 0.0,
                "bits_por_peso_zipserv_real": (ac_m["bits_zipserv_real_totais"] / np_m) if np_m > 0 else 0.0,
                "vram_residente_bruta_gib": vb_m / (1024.0**3),
                "vram_residente_dfloat11_gib": vd_m / (1024.0**3),
                "vram_residente_zipserv_gib": vz_m / (1024.0**3),
                "economia_vram_dfloat11_pct": _pct_econ(vd_m, vb_m),
                "economia_vram_zipserv_pct": _pct_econ(vz_m, vb_m),
                "decode_b1_bruto_mib": ac_m["trafego_b1_bruto_bytes"] / (1024.0**2),
                "decode_b1_dfloat11_mib": ac_m["trafego_b1_df11_bytes"] / (1024.0**2),
                "decode_b1_zipserv_mib": ac_m["trafego_b1_zs_bytes"] / (1024.0**2),
                "economia_decode_b1_dfloat11_pct": _pct_econ(ac_m["trafego_b1_df11_bytes"], ac_m["trafego_b1_bruto_bytes"]),
                "economia_decode_b1_zipserv_pct": _pct_econ(ac_m["trafego_b1_zs_bytes"], ac_m["trafego_b1_bruto_bytes"]),
                "decode_b8_bruto_mib": ac_m["trafego_b8_bruto_bytes"] / (1024.0**2),
                "decode_b8_dfloat11_mib": ac_m["trafego_b8_df11_bytes"] / (1024.0**2),
                "decode_b8_zipserv_mib": ac_m["trafego_b8_zs_bytes"] / (1024.0**2),
                "economia_decode_b8_dfloat11_pct": _pct_econ(ac_m["trafego_b8_df11_bytes"], ac_m["trafego_b8_bruto_bytes"]),
                "economia_decode_b8_zipserv_pct": _pct_econ(ac_m["trafego_b8_zs_bytes"], ac_m["trafego_b8_bruto_bytes"]),
            },
        }

    if len(por_modelo) == 1:
        nome_unico, dados_unico = next(iter(por_modelo.items()))
        unico_m = dados_unico["parametros_moe_decode"]
        params_moe_topo: dict[str, Any] = {"num_experts": unico_m["num_experts"], "top_k": unico_m["top_k"]}
        resumo_topo = dict(dados_unico["resumo_hbm3"])
        resumo_topo["escopo_residente"] = "modelo_unico"
        resumo_topo["modelo_referencia_residente"] = nome_unico
    else:
        nome_pico, dados_pico = max(
            por_modelo.items(),
            key=lambda kv: float(kv[1]["resumo_hbm3"]["vram_residente_bruta_gib"]),
        )
        rm_pico = dados_pico["resumo_hbm3"]
        params_moe_topo = {
            "multiplos_modelos": True,
            "modelo_pico_residente": nome_pico,
            "por_modelo": {
                nm: {"num_experts": dm["parametros_moe_decode"]["num_experts"], "top_k": dm["parametros_moe_decode"]["top_k"]}
                for nm, dm in por_modelo.items()
            },
        }
        resumo_topo = {
            "escopo_residente": "pico_modelo_unico",
            "modelo_referencia_residente": nome_pico,
            "bits_por_peso_bruto": (tot_bits_brutos / tot_pesos) if tot_pesos > 0 else 0.0,
            "bits_por_peso_shannon_h0": (tot_bits_h0 / tot_pesos) if tot_pesos > 0 else 0.0,
            "bits_por_peso_dfloat11_teorico": (tot_bits_df11_teo / tot_pesos) if tot_pesos > 0 else 0.0,
            "bits_por_peso_dfloat11_real": (tot_bits_df11_real / tot_pesos) if tot_pesos > 0 else 0.0,
            "bits_por_peso_zipserv_real": (tot_bits_zs_real / tot_pesos) if tot_pesos > 0 else 0.0,
            "vram_residente_bruta_gib": rm_pico["vram_residente_bruta_gib"],
            "vram_residente_dfloat11_gib": rm_pico["vram_residente_dfloat11_gib"],
            "vram_residente_zipserv_gib": rm_pico["vram_residente_zipserv_gib"],
            "economia_vram_dfloat11_pct": rm_pico["economia_vram_dfloat11_pct"],
            "economia_vram_zipserv_pct": rm_pico["economia_vram_zipserv_pct"],
            "decode_b1_bruto_mib": rm_pico["decode_b1_bruto_mib"],
            "decode_b1_dfloat11_mib": rm_pico["decode_b1_dfloat11_mib"],
            "decode_b1_zipserv_mib": rm_pico["decode_b1_zipserv_mib"],
            "economia_decode_b1_dfloat11_pct": rm_pico["economia_decode_b1_dfloat11_pct"],
            "economia_decode_b1_zipserv_pct": rm_pico["economia_decode_b1_zipserv_pct"],
            "decode_b8_bruto_mib": rm_pico["decode_b8_bruto_mib"],
            "decode_b8_dfloat11_mib": rm_pico["decode_b8_dfloat11_mib"],
            "decode_b8_zipserv_mib": rm_pico["decode_b8_zipserv_mib"],
            "economia_decode_b8_dfloat11_pct": rm_pico["economia_decode_b8_dfloat11_pct"],
            "economia_decode_b8_zipserv_pct": rm_pico["economia_decode_b8_zipserv_pct"],
            "disco_total_checkpoints_bruto_gib": vram_bruta_bytes / (1024.0**3),
            "disco_total_checkpoints_dfloat11_gib": vram_df11_bytes / (1024.0**3),
            "disco_total_checkpoints_zipserv_gib": vram_zs_bytes / (1024.0**3),
            "economia_disco_total_dfloat11_pct": _pct_econ(vram_df11_bytes, vram_bruta_bytes),
            "economia_disco_total_zipserv_pct": _pct_econ(vram_zs_bytes, vram_bruta_bytes),
        }

    return {
        "arquivos_auditados": len(arquivos),
        "modelos_auditados": len(por_modelo),
        "tensores_auditados": total_tensores,
        "pesos_totais": int(tot_pesos),
        "tempo_auditoria_s": round(time.monotonic() - t0, 4),
        "parametros_moe_decode": params_moe_topo,
        "por_modelo": por_modelo,
        "familias": relatorio_familias,
        "resumo_hbm3": resumo_topo,
    }


# =================================================================================================
# MÓDULO B — AUDITORIA ESTÁTICA CDNA3 DE POLUIÇÃO DO MALL DE 256 MiB (`auditar_kernels_hip_mall`)
# =================================================================================================

_FUNCOES_LOAD_NT_PADRAO: frozenset[str] = frozenset(
    {
        "__builtin_nontemporal_load",
        "carregar_u4_nt",
        "carregar_f4_nt",
        "carregar_ll_nt",
        "carregar_u2_nt",
        "carregar_u32_nt",
    }
)
_FUNCOES_STORE_NT_PADRAO: frozenset[str] = frozenset(
    {
        "__builtin_nontemporal_store",
        "armazenar_f4_nt",
        "armazenar_u4_nt",
    }
)

# Kernels genéricos multi-L BF16 de fallback (não despachados no caminho quente de decode `grid_m=1` quando
# as variantes especializadas `sk4*`/`sk8*`/`sk16*`/`1pass` estão ativas) que mantêm leitura temporal L2.
_KERNELS_FALLBACK_TEMPORAL_PERMITIDOS: frozenset[str] = frozenset(
    {
        "kernel_fn_gemm_skinny_mfma_bf16",
        "kernel_fn_gemm_skinny_duplo_mfma_bf16",
        "kernel_q4_gemm_skinny_mfma_bf16",
        "kernel_q4_gemm_skinny_duplo_mfma_bf16",
    }
)

# Kernels de prefill longo (`L=8192..16384`) com dead-input streaming 1-para-1 validado em silício (Ciclo 8B / v19),
# onde o buffer efêmero (`160–335 MiB > MALL 256 MiB`) é lido por 1 único CTA no ponto de morte e a saída viva é
# gravada 100% temporalmente no MALL. Qualquer ativação fora deste conjunto ou com escrita NT dispara ERRO GRAVE.
_DEAD_INPUTS_PREFILL_PERMITIDOS: dict[str, frozenset[str]] = {
    "kernel_hc_mix_bf16": frozenset({"normed", "up"}),
    "kernel_gdn_wy_prep_inv_attn_bf16": frozenset({"kk_bf16", "qk_bf16"}),
    "kernel_gdn_preparar_chunks_bf16": frozenset({"conv_out"}),
    "kernel_gdn_escalar_wy_bf16": frozenset({"q_in", "k_in", "v_in"}),
    "kernel_gdn_conv1d_silu_bf16_vec8": frozenset({"qkvzba"}),
    "kernel_gdn_gate_rmsnorm_bf16": frozenset({"core_bf16", "qkvzba"}),
}


@dataclass
class ViolacaoMALL:
    """Representa uma violação grave de política de cache L2/MALL CDNA3 detectada estaticamente em um kernel HIP.

    @llmdoc Usada para sinalizar regressões tipo `P9.3` (`NT` em ativações produtor->consumidor) ou bypass indevido de
            L2/MALL em GEMMs 2D tiled com `grid_m > 1`.
    """

    arquivo: str
    kernel: str
    linha: int
    codigo: str
    parametro: str
    mensagem: str


@dataclass
class AuditoriaKernelMALL:
    """Resultado estático detalhado da auditoria de acessos temporais vs non-temporais de um kernel `__global__`.

    @llmdoc Consolida a classificação de todos os parâmetros ponteiro, a geometria `grid_m` inferida e os loads/stores NT.
    """

    arquivo: str
    nome: str
    linha: int
    pesos_streaming: list[str] = field(default_factory=list)
    pesos_compactos_l2: list[str] = field(default_factory=list)
    ativacoes: list[str] = field(default_factory=list)
    estados: list[str] = field(default_factory=list)
    metadados: list[str] = field(default_factory=list)
    loads_nt_em: list[str] = field(default_factory=list)
    stores_nt_em: list[str] = field(default_factory=list)
    reuso_peso_inter_cta: bool = False
    regime_mall: str = "TEMPORAL_PADRAO"


def _remover_comentarios_preservando_linhas(codigo_cpp: str) -> str:
    """Remove comentários `/* ... */` e `// ...` preservando todas as quebras de linha `\n`.

    @param codigo_cpp Código-fonte C++/HIP original.
    @return Código-fonte sem comentários com numeração de linhas 100% idêntica ao original.
    @llmdoc Substitui blocos multi-linha pelo mesmo número de `\n` para manter diagnósticos de linha exatos.
    """
    sem_bloco = re.sub(
        r"/\*.*?\*/",
        lambda m: "\n" * m.group(0).count("\n"),
        codigo_cpp,
        flags=re.S,
    )
    return re.sub(r"//[^\n]*", "", sem_bloco)


def _encontrar_fechamento_balanceado(texto: str, pos_abertura: int, abre: str, fecha: str) -> int:
    """Encontra o índice do delimitador de fechamento correspondente a `texto[pos_abertura] == abre`.

    @param texto String de código já limpa de comentários.
    @param pos_abertura Índice exato onde ocorre o caractere `abre`.
    @param abre Caractere de abertura (`'('` ou `'{'`).
    @param fecha Caractere de fechamento (`')'` ou `'}'`).
    @return Índice do caractere `fecha` correspondente, ou `-1` se desbalanceado.
    @llmdoc Suporta expressões aninhadas arbitrárias (como ternários dentro de `__launch_bounds__(...)`).
    """
    prof = 0
    for idx in range(pos_abertura, len(texto)):
        ch = texto[idx]
        if ch == abre:
            prof += 1
        elif ch == fecha:
            prof -= 1
            if prof == 0:
                return idx
    return -1


def _extrair_kernels_globais_hip(codigo_limpo: str) -> list[tuple[str, int, list[tuple[str, str]], str]]:
    """Extrai todos os kernels `__global__` (`nome`, `linha`, `[(tipo_decl, nome_param)]`, `corpo`) de um fonte `.hip`.

    @param codigo_limpo Código C++/HIP sem comentários (com quebras de linha preservadas).
    @return Lista de tuplas `(nome_kernel, linha_1based, parametros, corpo_kernel)`.
    @llmdoc Faz parsing estrutural balanceado de `__launch_bounds__(...)`, lista de parâmetros `(...)` e corpo `{...}`.
    """
    kernels: list[tuple[str, int, list[tuple[str, str]], str]] = []
    padrao_global = re.compile(r"\b__global__\b")
    pos_busca = 0
    while True:
        m = padrao_global.search(codigo_limpo, pos_busca)
        if m is None:
            break
        linha = codigo_limpo.count("\n", 0, m.start()) + 1
        cursor = m.end()

        # Avança sobre `__launch_bounds__(...)` ou atributos opcionais antes do tipo de retorno `void`.
        while cursor < len(codigo_limpo):
            resto = codigo_limpo[cursor:]
            m_esp = re.match(r"\s+", resto)
            if m_esp:
                cursor += m_esp.end()
                continue
            if resto.startswith("__launch_bounds__"):
                p_abre = codigo_limpo.find("(", cursor)
                if p_abre < 0:
                    break
                p_fecha = _encontrar_fechamento_balanceado(codigo_limpo, p_abre, "(", ")")
                if p_fecha < 0:
                    break
                cursor = p_fecha + 1
                continue
            if resto.startswith("__attribute__"):
                p_abre = codigo_limpo.find("(", cursor)
                if p_abre < 0:
                    break
                p_fecha = _encontrar_fechamento_balanceado(codigo_limpo, p_abre, "(", ")")
                if p_fecha < 0:
                    break
                cursor = p_fecha + 1
                continue
            break

        m_nome = re.match(r"void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", codigo_limpo[cursor:])
        if m_nome is None:
            pos_busca = m.end()
            continue

        nome_kernel = m_nome.group(1)
        pos_abre_par = cursor + m_nome.end() - 1
        pos_fecha_par = _encontrar_fechamento_balanceado(codigo_limpo, pos_abre_par, "(", ")")
        if pos_fecha_par < 0:
            pos_busca = m.end()
            continue

        texto_params = codigo_limpo[pos_abre_par + 1 : pos_fecha_par]
        pos_abre_corpo = codigo_limpo.find("{", pos_fecha_par + 1)
        pos_ponto_virg = codigo_limpo.find(";", pos_fecha_par + 1)
        # Ignora protótipos sem corpo `{ ... }`.
        if pos_abre_corpo < 0 or (0 <= pos_ponto_virg < pos_abre_corpo):
            pos_busca = pos_fecha_par + 1
            continue

        pos_fecha_corpo = _encontrar_fechamento_balanceado(codigo_limpo, pos_abre_corpo, "{", "}")
        if pos_fecha_corpo < 0:
            pos_busca = pos_abre_corpo + 1
            continue

        parametros = _parsear_parametros_cpp(texto_params)
        corpo = codigo_limpo[pos_abre_corpo : pos_fecha_corpo + 1]
        kernels.append((nome_kernel, linha, parametros, corpo))
        pos_busca = pos_fecha_corpo + 1

    return kernels


def _parsear_parametros_cpp(texto_params: str) -> list[tuple[str, str]]:
    """Separa a lista de argumentos de um kernel C++/HIP em pares `(declaracao_tipo, nome_identificador)`.

    @param texto_params Substring interna aos parênteses `(...)` da assinatura do kernel.
    @return Lista de tuplas `(declaracao_completa, nome_parametro)`.
    @llmdoc Respeita vírgulas internas a templates `<A, B>` na assinatura.
    """
    partes: list[str] = []
    prof_ang = 0
    ini = 0
    for i, ch in enumerate(texto_params):
        if ch == "<":
            prof_ang += 1
        elif ch == ">":
            prof_ang = max(0, prof_ang - 1)
        elif ch == "," and prof_ang == 0:
            partes.append(texto_params[ini:i].strip())
            ini = i + 1
    ultimo = texto_params[ini:].strip()
    if ultimo:
        partes.append(ultimo)

    resultado: list[tuple[str, str]] = []
    for decl in partes:
        if not decl or decl == "void":
            continue
        decl_sem_default = decl.split("=", 1)[0].strip()
        m_id = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?\s*$", decl_sem_default)
        if m_id:
            resultado.append((decl_sem_default, m_id.group(1)))
    return resultado


def _eh_parametro_ponteiro(decl_tipo: str) -> bool:
    """Indica se a declaração C++/HIP de um parâmetro corresponde a um ponteiro de memória global.

    @param decl_tipo Declaração completa do parâmetro (ex.: `'const uint16_t* __restrict__ x'`).
    @return `True` se for ponteiro (`*` ou `PtrGlobal*`).
    @llmdoc Reconhece tanto ponteiros brutos `T*` quanto typedefs `PtrGlobal<T>` / `PtrGlobalConst<T>`.
    """
    return "*" in decl_tipo or "PtrGlobal" in decl_tipo


def _classificar_ponteiro_kernel_hip(nome_kernel: str, decl_tipo: str, nome_param: str) -> str:
    """Classifica um parâmetro ponteiro de kernel HIP nas categorias de auditoria do MALL de `256 MiB`.

    @param nome_kernel Nome da função `__global__`.
    @param decl_tipo Declaração C++ completa do parâmetro (usada para distinguir `const` input vs output mutável).
    @param nome_param Identificador do parâmetro.
    @return Uma entre `'peso_streaming'`, `'peso_compacto_l2'`, `'ativacao'`, `'estado'`, `'metadados'`.
    @llmdoc Distingue matrizes grandes de pesos (`w_down`, `w13_banco`, `w_lm`, `peso_lm_head`, `tabela_ple_dev`,
            `codebook`, `out_proj`) de pesos 1D/conv1d compactos residentes em L1/L2 (`w_norm`, `w_conv`), estados
            persistentes (`k_cache`, `v_cache`, `estado_S`, `s_snaps`), metadados (`tok_ord`, `w_ord`, escalas `s13`)
            e ativações temporais produtor->consumidor (`x`, `mixed`, `norm`, `inter`, `out`, `residuo`, `taps`, `qkv`).
    """
    p = nome_param.lower()
    k = nome_kernel.lower()
    eh_const = "const " in f" {decl_tipo} " or "PtrGlobalConst" in decl_tipo

    # 1. Estados persistentes (KV cache, SSM/GDN state S, conv history, rollback snapshots, replay rings).
    padroes_estado = (
        "k_cache",
        "v_cache",
        "raw_key_cache",
        "comp_key_cache",
        "comp_cache",
        "comp_all",
        "estado_s",
        "s_pool",
        "s_snaps",
        "s_pilha",
        "s_nos",
        "s_ptrs",
        "conv_ptrs",
        "conv_state",
        "conv_pool",
        "conv_slot",
        "hist_in",
        "hist_out",
        "ple_conv",
        "ple_ngram",
        "replay",
        "presenca",
        "presence",
        "freq_tokens",
    )
    eh_s_gdn_exato = p in ("s_in", "s_out", "s_base") or p.startswith(("s_in_", "s_out_"))
    if (
        eh_s_gdn_exato
        or any(tok in p for tok in padroes_estado)
        or (("rollback" in k or "espalhar_estados" in k) and p in ("src", "dst", "s_base"))
    ):
        return "estado"

    # 2. Metadados, índices, contadores, tabelas RoPE/LUT pequenas e escalas de quantização FP8/INT8.
    if p == "w_ord":
        return "metadados"
    padroes_meta = (
        "pos_",
        "ids",
        "tok_ord",
        "ordem_e",
        "tarefas_",
        "n_tarefas",
        "n_ativos",
        "cnts",
        "e_unicos",
        "contagens",
        "inicios",
        "paginas_slot",
        "tab_pag",
        "cos_",
        "sin_",
        "lut_",
        "mult_i64",
        "sizes_i64",
        "offs_i64",
        "s13_banco",
        "s2_banco",
        "s_banco",
        "s_mixed",
        "s_inter",
        "sa_ord",
        "escala",
        "scale",
        "cota",
        "anc_mask",
        "pai",
        "prof",
        "aceitos",
        "rng",
        "semente",
        "temp",
        "top_k",
        "top_p",
        "top_g",
        "cand_",
        "n_cand",
        "sobreviventes",
        "d2h",
        "saida_d2h",
        "contagem",
        "mascara",
        "alvo",
        "offsets",
        "tamanhos",
        "slots",
        "roteamento",
    )
    if any(tok in p for tok in padroes_meta):
        return "metadados"

    # Ponteiros `int32_t*` / `int64_t*` / `uint32_t*` / `uint64_t*` de índices ou tabelas de ponteiros de slot.
    if re.search(r"\b(?:u?int(?:32|64)_t|long\s+long)\b", decl_tipo) and not any(
        w in p for w in ("w_", "peso", "lm_head", "tabela_ple", "codebook")
    ):
        return "metadados"

    # 3. Exceção algorítmica GDN WY (`w_all`, `u_all`) e buffers parciais Split-K (`parcial_*`) são ativações.
    if ("gdn_wy_interchunk" in k and p in ("w_all", "u_all")) or p.startswith("parcial_"):
        return "ativacao"

    # 4. Pesos 1D / conv1d / Hyper-Connection compactos (`<= 80 KiB`) residentes em L1/L2 com alto reuso intra-passo.
    if (
        ("norm" in p and (p.startswith(("w_", "peso")) or p in ("w", "g_norm", "rms_w")))
        or p in ("w_conv", "w_k_ln", "a_log", "a_log_bf16", "dt_bias", "dt_bias_bf16", "bias")
        or ("norm" in k and p == "w")
        or ("hc_" in k and p in ("w_down", "w_up", "w_inject"))
    ):
        return "peso_compacto_l2"

    # 5. Pesos de streaming (matrizes 2D/3D grandes, codebooks, tabelas PLE/embedding e sombras INT8 PODA-2).
    if eh_const:
        eh_peso_explicito = (
            p.startswith(("w_", "peso"))
            or p in ("w", "w1", "w2", "w13", "qt_ptr", "q8_ptr")
            or any(
                chave in p
                for chave in (
                    "lm_head",
                    "tabela_ple",
                    "codebook",
                    "w13_banco",
                    "w2_banco",
                    "w_banco",
                    "out_proj",
                    "w_qkv",
                    "peso_qkv",
                    "w_gate_up",
                    "peso_gate_up",
                    "w_down",
                    "peso_down",
                    "embed_weight",
                    "tabela_embed",
                    "embed_tab",
                )
            )
        )
        if eh_peso_explicito:
            return "peso_streaming"

    # 6. Demais ponteiros (incluindo `x`, `mixed`, `normed`, `inter`, `out`, `residuo`, `taps`, `qkv`, `qkvzba`,
    #    `sh_down_bf16`, `parcial_down`, `sh_gu`, `scores`, `attn_out`, `gated_out`) são ativações produtor->consumidor.
    return "ativacao"


def _remover_indices_colchetes_cpp(expr: str) -> str:
    """Substitui o conteúdo interno de subscritos `[...]` por `[]` preservando o identificador base do ponteiro.

    @param expr Expressão C++/HIP sem comentários.
    @return Expressão onde cada `[indice]` (inclusive aninhado até 4 níveis) foi reduzido a `[]`.
    @llmdoc Impede que variáveis escalares usadas apenas como índice (`ptr_w[v]`, `out[idx]`) sejam confundidas com o
            ponteiro base da operação non-temporal.
    """
    atual = expr
    for _ in range(4):
        novo = re.sub(r"\[[^\[\]]*\]", "[]", atual)
        if novo == atual:
            break
        atual = novo
    return atual


def _extrair_identificadores_livres_cpp(expr: str) -> list[str]:
    """Extrai identificadores C++/HIP livres, ignorando acessos a campos de struct/vetor (`.x`, `->y`).

    @param expr Expressão C++/HIP sem comentários.
    @return Lista de identificadores que não são precedidos por `.` nem `->`.
    @llmdoc Elimina falsos-positivos entre parâmetros de kernel (`x`, `y`, `w`) e membros built-in (`blockIdx.x`,
            `threadIdx.x`, `va.x`, `lds.pais`).
    """
    return re.findall(r"(?<!\.)(?<!->)\b[A-Za-z_][A-Za-z0-9_]*\b", expr)


def _dividir_argumentos_topo_cpp(trecho_args: str) -> list[str]:
    """Divide uma lista de argumentos C++ nas vírgulas de nível zero, respeitando `()`, `[]`, `{}` e `<>` de casts.

    @param trecho_args Substring interna aos parênteses de uma chamada `fn(...)`.
    @return Lista dos argumentos de topo na ordem posicional.
    @llmdoc Trata templates/casts `reinterpret_cast<const uint4*>(ptr)` sem quebrar em vírgulas internas.
    """
    args_lista: list[str] = []
    prof_par = 0
    prof_ang = 0
    ini_a = 0
    for idx_c, ch_a in enumerate(trecho_args):
        if ch_a in "([{":
            prof_par += 1
        elif ch_a in ")]}":
            prof_par = max(0, prof_par - 1)
        elif ch_a == "<" and prof_par == 0:
            prof_ang += 1
        elif ch_a == ">" and prof_par == 0 and prof_ang > 0:
            prof_ang -= 1
        elif ch_a == "," and prof_par == 0 and prof_ang == 0:
            args_lista.append(trecho_args[ini_a:idx_c])
            ini_a = idx_c + 1
    ultimo = trecho_args[ini_a:]
    if ultimo.strip() or args_lista:
        args_lista.append(ultimo)
    return args_lista


def _normalizar_mapa_helpers_nt(
    helpers: Mapping[str, set[int] | None] | AbstractSet[str],
    *,
    eh_store: bool,
) -> dict[str, set[int] | None]:
    """Normaliza especificação de helpers Non-Temporal para um dicionário `nome_funcao -> indices_arg_ponteiro`.

    @param helpers Mapeamento `nome -> conjunto_de_indices` (ou `None` = qualquer arg) ou conjunto legado de nomes.
    @param eh_store `True` para helpers de escrita NT (`__builtin_nontemporal_store` usa índice `1`, demais `{0}`).
    @return Dicionário normalizado `dict[str, set[int] | None]`.
    @llmdoc Preserva retrocompatibilidade com chamadas que passem `frozenset[str]` enquanto permite rastrear a posição
            exata do argumento ponteiro em wrappers customizados como `gravar_nt(valor, ptr)` (`{1}`).
    """
    if isinstance(helpers, Mapping):
        return {str(k): (None if v is None else set(v)) for k, v in helpers.items()}
    if eh_store:
        return {
            str(fn): ({1} if fn == "__builtin_nontemporal_store" else {0})
            for fn in helpers
        }
    return {str(fn): None for fn in helpers}


def _mapear_uso_nt_por_parametro(
    corpo_kernel: str,
    nomes_ponteiros: Sequence[str],
    helpers_load_nt: Mapping[str, set[int] | None] | AbstractSet[str],
    helpers_store_nt: Mapping[str, set[int] | None] | AbstractSet[str],
    *,
    tipos_ponteiro_extras: AbstractSet[str] = frozenset(),
) -> tuple[list[str], list[str]]:
    """Rastreia estaticamente quais parâmetros ponteiro do kernel sofrem loads ou stores non-temporais.

    @param corpo_kernel Corpo `{ ... }` do kernel `__global__` (ou função `__device__`) sem comentários.
    @param nomes_ponteiros Lista de nomes dos parâmetros ponteiro a rastrear.
    @param helpers_load_nt Mapa `funcao -> indices_arg_ponteiro` (ou conjunto) de helpers que emitem load NT.
    @param helpers_store_nt Mapa `funcao -> indices_arg_ponteiro` (ou conjunto) de helpers que emitem store NT.
    @param tipos_ponteiro_extras Identificadores de tipos template que representam ponteiros no escopo atual.
    @return Tupla `(parametros_com_load_nt, parametros_com_store_nt)`.
    @llmdoc Propaga estritamente aliases locais de ponteiros (`const uint4* w_u4 = reinterpret_cast<...>(w + ...);`,
            `PtrGlobal<...>`, `auto p = w + ...`), ignorando variáveis escalares/vetoriais por valor, campos `.x`/`->y`
            e operadores relacionais `==`/`!=`/`<=`/`>=`, além de rastrear parâmetros ponteiro de lambdas locais e
            respeitar a posição exata do argumento ponteiro em cada helper `__device__`.
    """
    if not nomes_ponteiros:
        return [], []

    mapa_loads = _normalizar_mapa_helpers_nt(helpers_load_nt, eh_store=False)
    mapa_stores = _normalizar_mapa_helpers_nt(helpers_store_nt, eh_store=True)

    # Grafo de derivação estritamente entre variáveis PONTEIRO (`var_ptr_local -> {param_raiz}`).
    origens: dict[str, set[str]] = {p: {p} for p in nomes_ponteiros}
    sentencas = re.split(r"[;{}]", corpo_kernel)
    padrao_atrib = re.compile(
        r"^\s*([^=]*?)\b([A-Za-z_][A-Za-z0-9_]*)\s*(?<![=!<>+\-*/%&|^])=(?!=)\s*(.+)$",
        flags=re.S,
    )
    for _ in range(4):
        mudou = False
        for sent in sentencas:
            m_at = padrao_atrib.match(sent)
            if m_at is None:
                continue
            prefixo_lhs = m_at.group(1).strip()
            var_dst = m_at.group(2)
            expr_rhs = m_at.group(3).strip()

            # Evita confundir retorno por valor de `carregar_*_nt(...)` ou lambda `[&](...)` com alias de ponteiro.
            if expr_rhs.startswith("[") or any(
                re.search(rf"\b{re.escape(fn)}\s*\(", expr_rhs) for fn in mapa_loads
            ):
                continue
            # Ignora escritas em elemento/membro/desreferência no LHS (`arr[i] = ...`, `*p = ...`, `s.x = ...`).
            if prefixo_lhs.endswith(("]", ".", "->", "*")) and not any(
                kw in prefixo_lhs for kw in ("const", "uint", "int", "float", "double", "void", "char", "auto", "PtrGlobal")
            ) and not any(
                re.search(rf"\b{re.escape(tp)}\b", prefixo_lhs) for tp in tipos_ponteiro_extras
            ):
                continue

            if not prefixo_lhs:
                # Reatribuição simples `p = p + step;`: só propaga se `var_dst` já era um ponteiro rastreado.
                eh_lhs_ponteiro = var_dst in origens
            elif (
                "*" in prefixo_lhs
                or "PtrGlobal" in prefixo_lhs
                or any(re.search(rf"\b{re.escape(tp)}\b", prefixo_lhs) for tp in tipos_ponteiro_extras)
            ):
                eh_lhs_ponteiro = True
            elif re.search(r"\bauto\b", prefixo_lhs) and "&" not in prefixo_lhs:
                # `auto p = w + off;` é ponteiro somente se o RHS não for desreferência `*...` nem leitura `arr[i]`.
                rhs_sem_idx = _remover_indices_colchetes_cpp(expr_rhs)
                eh_desref_valor = expr_rhs.startswith("*") or bool(
                    re.search(r"(?<!&)\b[A-Za-z_][A-Za-z0-9_]*\s*\[\]", rhs_sem_idx)
                )
                eh_lhs_ponteiro = not eh_desref_valor
            else:
                # Declaração escalar/vetorial por valor (`const uint32_t idx`, `const uint4 va`, `float acc`, etc.).
                eh_lhs_ponteiro = False

            if not eh_lhs_ponteiro:
                continue

            rhs_limpo = _remover_indices_colchetes_cpp(expr_rhs)
            raizes: set[str] = set()
            for tok in _extrair_identificadores_livres_cpp(rhs_limpo):
                if tok in origens:
                    raizes.update(origens[tok])
            if raizes:
                atual = origens.setdefault(var_dst, set())
                if not raizes.issubset(atual):
                    atual.update(raizes)
                    mudou = True
        if not mudou:
            break

    # Rastreia parâmetros ponteiro de lambdas locais (`auto fn_lam = [&](const uint8_t* p_lam, uint4 (&dst)[2]) { ... }`)
    # usando parênteses balanceados (suporta referências a arrays `(&dst)[2]`) que sofrem load/store NT no corpo da lambda.
    lambdas_indices_load_nt: dict[str, set[int] | None] = {}
    lambdas_indices_store_nt: dict[str, set[int] | None] = {}
    padrao_ini_lambda = re.compile(r"\bauto\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\[[^\]]*\]\s*\(")
    for m_lam in padrao_ini_lambda.finditer(corpo_kernel):
        nome_lam = m_lam.group(1)
        pos_abre_par = m_lam.end() - 1
        pos_fecha_par = _encontrar_fechamento_balanceado(corpo_kernel, pos_abre_par, "(", ")")
        if pos_fecha_par < 0:
            continue
        params_lam = _parsear_parametros_cpp(corpo_kernel[pos_abre_par + 1 : pos_fecha_par])
        if not params_lam:
            continue
        m_abre_corpo = re.match(
            r"\s*(?:mutable\b\s*)?(?:noexcept\b\s*)?(?:->\s*[^;{]+)?\{",
            corpo_kernel[pos_fecha_par + 1 :],
        )
        if m_abre_corpo is None:
            continue
        pos_abre = pos_fecha_par + 1 + m_abre_corpo.end() - 1
        pos_fecha = _encontrar_fechamento_balanceado(corpo_kernel, pos_abre, "{", "}")
        if pos_fecha < 0:
            continue
        corpo_lam = corpo_kernel[pos_abre : pos_fecha + 1]
        ptrs_lam = [nome_p for decl_t, nome_p in params_lam if _eh_parametro_ponteiro(decl_t)]
        if not ptrs_lam:
            continue
        ld_lam, st_lam = _mapear_uso_nt_por_parametro(
            corpo_lam,
            ptrs_lam,
            mapa_loads,
            mapa_stores,
            tipos_ponteiro_extras=tipos_ponteiro_extras,
        )
        if ld_lam:
            lambdas_indices_load_nt[nome_lam] = {
                idx_p for idx_p, (_, nome_p) in enumerate(params_lam) if nome_p in ld_lam
            }
        if st_lam:
            lambdas_indices_store_nt[nome_lam] = {
                idx_p for idx_p, (_, nome_p) in enumerate(params_lam) if nome_p in st_lam
            }

    def _coletar_origens_em_trecho(trecho: str) -> set[str]:
        limpo = _remover_indices_colchetes_cpp(trecho)
        achados: set[str] = set()
        for tok in _extrair_identificadores_livres_cpp(limpo):
            if tok in origens:
                achados.update(origens[tok])
        return achados

    def _coletar_argumentos_por_mapa(mapa_fn: Mapping[str, set[int] | None]) -> set[str]:
        atingidos: set[str] = set()
        for fn, indices_arg_alvo in mapa_fn.items():
            for m_ch in re.finditer(rf"\b{re.escape(fn)}\s*\(", corpo_kernel):
                p_abre = m_ch.end() - 1
                p_fecha = _encontrar_fechamento_balanceado(corpo_kernel, p_abre, "(", ")")
                if p_fecha < 0:
                    continue
                trecho_args = corpo_kernel[p_abre + 1 : p_fecha]
                if indices_arg_alvo is None:
                    atingidos |= _coletar_origens_em_trecho(trecho_args)
                else:
                    args_lista = _dividir_argumentos_topo_cpp(trecho_args)
                    for idx_alvo in indices_arg_alvo:
                        if 0 <= idx_alvo < len(args_lista):
                            atingidos |= _coletar_origens_em_trecho(args_lista[idx_alvo])
        return atingidos

    loads_set = _coletar_argumentos_por_mapa(mapa_loads)
    if lambdas_indices_load_nt:
        loads_set |= _coletar_argumentos_por_mapa(lambdas_indices_load_nt)

    stores_set = _coletar_argumentos_por_mapa(mapa_stores)
    if lambdas_indices_store_nt:
        stores_set |= _coletar_argumentos_por_mapa(lambdas_indices_store_nt)

    loads_ordenados = [p for p in nomes_ponteiros if p in loads_set]
    stores_ordenados = [p for p in nomes_ponteiros if p in stores_set]
    return loads_ordenados, stores_ordenados


def _detectar_reuso_inter_cta_peso_gemm2d(nome_kernel: str, corpo_kernel: str, pesos_streaming: Sequence[str]) -> bool:
    """Identifica se um kernel com pesos de streaming é um GEMM 2D tiled (`grid_m > 1`) onde múltiplos CTAs leem o mesmo peso.

    @param nome_kernel Nome do kernel `__global__`.
    @param corpo_kernel Corpo `{ ... }` do kernel sem comentários.
    @param pesos_streaming Lista de parâmetros classificados como `peso_streaming`.
    @return `True` quando múltiplos CTAs (`blockIdx.y`/`z` -> `m_tile` / `bloco_linha`) compartilham o mesmo tile de peso via L2/MALL.
    @llmdoc Em CDNA3 (`gfx942`), GEMMs 2D de prefill (`moe_grouped_*` `BM=64` com `tar_idx = blockIdx.y`, ou GEMMs 2D
            com tile `M >= 16` distribuído em `blockIdx.y`/`z`, inclusive atribuído em variável intermediária e
            multiplicado por `16..256`/`BM`/`TILE_M` linhas adiante) reutilizam o mesmo peso entre CTAs no L2/MALL;
            aplicar `NT` ali destruiria o reuso inter-CTA no MALL de `256 MiB`. Kernels Split-K/Split-N de decode
            (`sk4`, `sk8`, `sk16`, `poda2_fase`, `skinny` onde `blockIdx.y` indexa fatias disjuntas de `K` ou `L <= 32`)
            não compartilham o mesmo byte de peso ou operam em regime `L <= 32`.
    """
    if not pesos_streaming:
        return False
    k = nome_kernel.lower()
    if "moe_grouped_" in k or "_splitl_" in k:
        return True
    if "fase3_refinar" in k:
        return False

    padrao_nomes_m = (
        r"\b(?:m_blk|tile_m|m_tile|cta_m|grid_m|bloco_m|bloco_linha|row_blk|row_tile|m_block|bm_idx|tar_idx|l_base|m_base)\b"
    )
    padrao_macros_tile_m = r"\b(?:BM|TILE_M|M_TILE|BLOCK_M|kTileM|TILE_LINHAS)\b"
    padrao_fator_tile = rf"(?:\b(?:16|32|64|128|256)u?\b|{padrao_macros_tile_m})"

    # 1. Variável explicitamente nomeada como bloco/tile de linhas M derivada de blockIdx.y/z (antes de qualquer filtro por nome).
    if re.search(rf"{padrao_nomes_m}\s*=\s*[^;]*\bblockIdx\.[yz]\b", corpo_kernel, flags=re.S):
        return True
    # 2. Multiplicação direta de blockIdx.y/z por macro explícita de tile M (`BM`, `TILE_M`, etc.).
    if re.search(
        rf"\bblockIdx\.[yz]\b\s*\*\s*{padrao_macros_tile_m}|{padrao_macros_tile_m}\s*\*\s*\bblockIdx\.[yz]\b",
        corpo_kernel,
        flags=re.S,
    ):
        return True

    # 3. Propagação multi-hop desde `blockIdx.[xyz]` / `swizzle_xcd8_linear` até variáveis de tile M:
    #    cobre tanto `var = blockIdx.y; ... var * 64u` quanto `wg_lin = blockIdx.y * gx + blockIdx.x -> swz -> m_tile = swz / gx; m0 = m_tile * 64u`
    #    e `swz = swizzle_xcd8_linear(blockIdx.x, ...); l_half = swz & 1u; l_base = l_half * 16u` (`out_proj_1pass_l32`).
    tokens_eixo_nao_m = (
        "k_",
        "_k",
        "kb",
        "kt",
        "sk",
        "split",
        "n_blk",
        "sub_n",
        "n_sub",
        "nb",
        "col",
        "c0",
        "head",
        "h_idx",
        "hkv",
        "slot",
        "batch",
        "expert",
        "eid",
        "b_idx",
        "g_i",
        "g_h",
        "tid_bloco",
        "wave",
        "lane",
        "tid",
    )
    vars_grid: set[str] = {"blockIdx.x", "blockIdx.y", "blockIdx.z"}
    vars_grid_y: set[str] = {"blockIdx.y", "blockIdx.z"}
    sentencas_g = re.split(r"[;{}]", corpo_kernel)
    padrao_atrib_g = re.compile(r"^\s*[^=]*?\b([A-Za-z_][A-Za-z0-9_]*)\s*(?<![=!<>+\-*/%&|^])=(?!=)\s*(.+)$", flags=re.S)
    for _ in range(3):
        mudou_g = False
        for sent_g in sentencas_g:
            m_g = padrao_atrib_g.match(sent_g)
            if m_g is None:
                continue
            lhs_g = m_g.group(1)
            # Remove subscritos `arr[idx]` para não propagar coordenadas de grid através de leituras de memória (`cand_cnt[tok]`).
            rhs_g = _remover_indices_colchetes_cpp(m_g.group(2))
            if any(re.search(rf"\b{re.escape(vg)}\b", rhs_g) for vg in vars_grid):
                if lhs_g not in vars_grid:
                    vars_grid.add(lhs_g)
                    mudou_g = True
            if any(re.search(rf"\b{re.escape(vgy)}\b", rhs_g) for vgy in vars_grid_y):
                if lhs_g not in vars_grid_y:
                    vars_grid_y.add(lhs_g)
                    mudou_g = True
        if not mudou_g:
            break

    # 3a. Se uma variável explicitamente nomeada `m_blk`/`m_tile`/`l_base`/... deriva do grid (inclusive pós-swizzle)
    #     e particiona linhas (`/` ou `&` ou `* 16..256`), há reuso inter-CTA do mesmo peso!
    for vg in vars_grid:
        if vg.startswith("blockIdx."):
            continue
        if re.fullmatch(padrao_nomes_m, vg):
            vg_esc = re.escape(vg)
            # Confirma que `l_base`/`m_tile` vem de partição multi-CTA (`* 16..256`, `<< 4..8`, `/` ou `blockIdx.y/z`).
            if vg in vars_grid_y or re.search(
                rf"\b{vg_esc}\b\s*=\s*[^;]*(?:\*\s*{padrao_fator_tile}|<<\s*[4-8]u?\b|/)",
                corpo_kernel,
                flags=re.S,
            ) or re.search(
                rf"\b{vg_esc}\b\s*(?:\*\s*{padrao_fator_tile}|<<\s*[4-8]u?\b)",
                corpo_kernel,
                flags=re.S,
            ):
                return True

    # 3b. Variável derivada de `blockIdx.y/z` (1 ou 2 saltos, inclusive pós-swizzle `wg_lin -> swz -> blk`),
    #     desde que não seja eixo K/N/batch/head nem o próprio `wg_id`/`wg_lin`/`swz` linearizado, multiplicada por tile `16..256`/`BM`.
    nomes_linearizados = {"wg_id", "wg_lin", "lin", "swz", "swz_id"}
    for vgy in vars_grid_y:
        if vgy.startswith("blockIdx.") or vgy.lower() in nomes_linearizados:
            continue
        v_low = vgy.lower()
        if v_low.endswith("_n") or any(tok in v_low for tok in tokens_eixo_nao_m):
            continue
        v_esc = re.escape(vgy)
        if re.search(
            rf"\b{v_esc}\b\s*(?:\*\s*{padrao_fator_tile}|<<\s*[4-8]u?\b)|{padrao_fator_tile}\s*\*\s*\b{v_esc}\b",
            corpo_kernel,
            flags=re.S,
        ):
            return True

    # 4. Multiplicação literal direta `blockIdx.y * 64u` (quando o kernel não é Split-K onde `blockIdx.y` fatia K).
    eh_splitk_nome = any(
        tag in k for tag in ("_sk2", "_sk4", "_sk8", "_sk16", "splitk", "split_k", "poda2_fase", "hc_norm_down_", "hc_up_mix_")
    )
    if not eh_splitk_nome and (
        re.search(rf"\bblockIdx\.[yz]\b\s*(?:\*\s*{padrao_fator_tile}|<<\s*[4-8]u?\b)", corpo_kernel, flags=re.S)
        or re.search(rf"{padrao_fator_tile}\s*\*\s*\bblockIdx\.[yz]\b", corpo_kernel, flags=re.S)
    ):
        return True
    return False


def _coletar_codigos_includes_locais_hip(
    codigo_limpo: str,
    pasta_base: Path | None,
    visitados: set[Path] | None = None,
) -> list[str]:
    """Lê recursivamente headers locais `#include "..."` relativos a `pasta_base`, sem comentários.

    @param codigo_limpo Código C++/HIP sem comentários.
    @param pasta_base Diretório do arquivo `.hip` (ou do header pai) para resolver includes relativos.
    @param visitados Conjunto de caminhos reais já visitados (evita ciclos de `#include`).
    @return Lista de conteúdos limpos dos headers locais encontrados.
    @llmdoc Garante que wrappers `__device__` Non-Temporal declarados em headers `.h`/`.hpp`/`.cuh` sejam auditados.
    """
    if pasta_base is None:
        return []
    if visitados is None:
        visitados = set()
    conteudos: list[str] = []
    for m_inc in re.finditer(r'^\s*#\s*include\s*"([^"]+)"', codigo_limpo, flags=re.M):
        rel = m_inc.group(1).strip()
        cand = (pasta_base / rel).resolve()
        if not cand.is_file() or cand in visitados:
            continue
        visitados.add(cand)
        limpo_inc = _remover_comentarios_preservando_linhas(cand.read_text(encoding="utf-8"))
        conteudos.extend(_coletar_codigos_includes_locais_hip(limpo_inc, cand.parent, visitados))
        conteudos.append(limpo_inc)
    return conteudos


def _extrair_funcoes_device_hip(
    codigo_limpo: str,
) -> list[tuple[str, list[tuple[str, str]], set[str], str]]:
    """Extrai todas as funções `__device__` (não-`__global__`) com assinatura completa, tipos template e corpo `{ ... }`.

    @param codigo_limpo Código C++/HIP sem comentários.
    @return Lista de tuplas `(nome_funcao, parametros, tipos_template, corpo)`.
    @llmdoc Aceita qualquer combinação/ordem de qualificadores (`__device__`, `__host__`, `static`, `inline`,
            `__forceinline__`, `constexpr`, `__attribute__((...))`), tipos de retorno compostos (`const uint4`,
            `unsigned int`, templates, ponteiros/referências) e `template<typename T>`.
    """
    palavras_reservadas = {
        "if",
        "for",
        "while",
        "switch",
        "return",
        "sizeof",
        "alignas",
        "decltype",
        "__attribute__",
        "__launch_bounds__",
    }
    funcoes: list[tuple[str, list[tuple[str, str]], set[str], str]] = []
    pos_busca = 0
    for m_dev in re.finditer(r"\b__device__\b", codigo_limpo):
        if m_dev.start() < pos_busca:
            continue
        # Procura cláusula `template<...>` imediatamente anterior à declaração atual.
        ini_ctx = max(0, codigo_limpo.rfind(";", 0, m_dev.start()), codigo_limpo.rfind("}", 0, m_dev.start()))
        prefixo_decl = codigo_limpo[ini_ctx : m_dev.start()]
        if re.search(r"\b__global__\b", prefixo_decl):
            continue
        tipos_tpl: set[str] = set()
        for m_tpl in re.finditer(r"\btemplate\s*<([^>]*)>", prefixo_decl):
            tipos_tpl.update(re.findall(r"\b(?:typename|class)\s+([A-Za-z_][A-Za-z0-9_]*)", m_tpl.group(1)))

        # Avança até o `(` da lista de parâmetros da função, pulando `__attribute__((...))` e `<...>`.
        cursor = m_dev.end()
        prof_ang = 0
        p_abre_par = -1
        while cursor < len(codigo_limpo):
            if prof_ang == 0 and codigo_limpo[cursor:].startswith(("__attribute__", "__launch_bounds__")):
                p_a = codigo_limpo.find("(", cursor)
                if p_a < 0:
                    break
                p_f = _encontrar_fechamento_balanceado(codigo_limpo, p_a, "(", ")")
                if p_f < 0:
                    break
                cursor = p_f + 1
                continue
            ch = codigo_limpo[cursor]
            if ch in ";{}=":
                break
            if ch == "<":
                prof_ang += 1
            elif ch == ">" and prof_ang > 0:
                prof_ang -= 1
            elif ch == "(" and prof_ang == 0:
                p_abre_par = cursor
                break
            cursor += 1

        if p_abre_par < 0:
            continue
        cabecalho_fn = codigo_limpo[m_dev.end() : p_abre_par]
        if re.search(r"\b__global__\b", cabecalho_fn):
            continue
        m_nome = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", cabecalho_fn)
        if m_nome is None:
            continue
        nome_fn = m_nome.group(1)
        if nome_fn in palavras_reservadas:
            continue

        p_fecha_par = _encontrar_fechamento_balanceado(codigo_limpo, p_abre_par, "(", ")")
        if p_fecha_par < 0:
            continue
        p_abre_c = codigo_limpo.find("{", p_fecha_par + 1)
        p_pv = codigo_limpo.find(";", p_fecha_par + 1)
        if p_abre_c < 0 or (0 <= p_pv < p_abre_c):
            continue
        p_fecha_c = _encontrar_fechamento_balanceado(codigo_limpo, p_abre_c, "{", "}")
        if p_fecha_c < 0:
            continue

        params_fn = _parsear_parametros_cpp(codigo_limpo[p_abre_par + 1 : p_fecha_par])
        corpo_fn = codigo_limpo[p_abre_c : p_fecha_c + 1]
        funcoes.append((nome_fn, params_fn, tipos_tpl, corpo_fn))
        pos_busca = p_fecha_c + 1
    return funcoes


def _descobrir_helpers_nt_arquivo(
    codigo_limpo: str,
    pasta_base: Path | None = None,
) -> tuple[dict[str, set[int] | None], dict[str, set[int] | None]]:
    """Descobre transitivamente funções `__device__` (no `.hip` e em `#include "..."`) que emitem load/store NT.

    @param codigo_limpo Código C++/HIP sem comentários.
    @param pasta_base Diretório opcional do arquivo `.hip` para resolver `#include "..."` locais.
    @return Tupla `(mapa_helpers_load_nt, mapa_helpers_store_nt)` mapeando `nome_funcao -> indices_arg_ponteiro`.
    @llmdoc Resolve transitividade em ponto fixo (ex.: `ld_nt -> ler_bloco -> carregar_u4_nt`) e determina a posição
            exata do argumento ponteiro na assinatura do wrapper (ex.: `gravar_nt(valor, ptr)` -> `{1}`,
            `armazenar_f4_nt(ptr, valor)` -> `{0}`).
    """
    mapa_loads: dict[str, set[int] | None] = {fn: {0} for fn in _FUNCOES_LOAD_NT_PADRAO}
    mapa_stores: dict[str, set[int] | None] = {
        fn: ({1} if fn == "__builtin_nontemporal_store" else {0})
        for fn in _FUNCOES_STORE_NT_PADRAO
    }

    unidades = _coletar_codigos_includes_locais_hip(codigo_limpo, pasta_base) + [codigo_limpo]
    funcoes_device: list[tuple[str, list[tuple[str, str]], set[str], str]] = []
    for unid in unidades:
        funcoes_device.extend(_extrair_funcoes_device_hip(unid))

    if not funcoes_device:
        return mapa_loads, mapa_stores

    for _ in range(8):
        mudou = False
        for nome_fn, params_fn, tipos_tpl, corpo_fn in funcoes_device:
            if not params_fn:
                continue
            ptrs_fn: list[str] = []
            mapa_idx_param: dict[str, int] = {}
            for idx_p, (decl_t, nome_p) in enumerate(params_fn):
                eh_tpl_ptr = bool(tipos_tpl) and any(
                    re.search(rf"\b{re.escape(tp)}\b", decl_t) for tp in tipos_tpl
                )
                if _eh_parametro_ponteiro(decl_t) or eh_tpl_ptr:
                    ptrs_fn.append(nome_p)
                    mapa_idx_param[nome_p] = idx_p
            if not ptrs_fn:
                continue

            ld_params, st_params = _mapear_uso_nt_por_parametro(
                corpo_fn,
                ptrs_fn,
                mapa_loads,
                mapa_stores,
                tipos_ponteiro_extras=tipos_tpl,
            )
            if ld_params:
                novos_idxs_ld = {mapa_idx_param[p] for p in ld_params}
                atuais_ld = mapa_loads.get(nome_fn)
                if atuais_ld is not None or nome_fn not in mapa_loads:
                    unidos_ld = set(atuais_ld or set()) | novos_idxs_ld
                    if unidos_ld != atuais_ld:
                        mapa_loads[nome_fn] = unidos_ld
                        mudou = True
            if st_params:
                novos_idxs_st = {mapa_idx_param[p] for p in st_params}
                atuais_st = mapa_stores.get(nome_fn)
                if atuais_st is not None or nome_fn not in mapa_stores:
                    unidos_st = set(atuais_st or set()) | novos_idxs_st
                    if unidos_st != atuais_st:
                        mapa_stores[nome_fn] = unidos_st
                        mudou = True
        if not mudou:
            break

    return mapa_loads, mapa_stores


def auditar_kernels_hip_mall(diretorio_ou_arquivos: str | Path | Sequence[str | Path]) -> dict[str, Any]:
    """Audita estaticamente todos os kernels `__global__` dos arquivos `.hip` quanto à política Non-Temporal do MALL (`256 MiB`).

    @param diretorio_ou_arquivos Diretório contendo `.hip` (ex.: `kernels/gfx942`) ou sequência de caminhos `.hip`.
    @return Dicionário com contagem de arquivos/kernels, lista de `violacoes_graves`, cobertura `NT` em pesos de
            streaming `grid_m == 1`, kernels `grid_m > 1` protegidos contra `NT`, e detalhes por kernel.
    @throws FileNotFoundError Se o diretório ou arquivo informado não existir.
    @llmdoc Regras físicas CDNA3 (`gfx942`) aplicadas:
            1. **ERRO GRAVE (`VIOLACAO_NT_STORE_ATIVACAO`)**: `__builtin_nontemporal_store` / `armazenar_*_nt` em
               qualquer ativação produtor->consumidor (`x`, `mixed`, `norm`, `inter`, `out`, `residuo`, `taps`, etc.);
            2. **ERRO GRAVE (`VIOLACAO_NT_LOAD_ATIVACAO`)**: `__builtin_nontemporal_load` / `carregar_*_nt` em
               ativações intermediárias produtor->consumidor (exceto tensor terminal `logits` 1-CTA em `topk16` e os
               6 dead-inputs efêmeros `> 256 MiB` de prefill longo `L=16384` com saída 100% temporal);
            3. **ERRO GRAVE (`VIOLACAO_NT_PESO_REUSO_INTER_CTA`)**: `__builtin_nontemporal_load` / `carregar_*_nt` em
               pesos de GEMMs 2D tiled onde `grid_m > 1` CTAs compartilham o mesmo tile de peso via L2/MALL.
    """
    if isinstance(diretorio_ou_arquivos, (str, Path)):
        alvo = Path(diretorio_ou_arquivos)
        if not alvo.exists():
            raise FileNotFoundError(f"Caminho HIP não encontrado: {alvo}")
        arquivos_hip = sorted(alvo.glob("*.hip")) if alvo.is_dir() else [alvo]
    else:
        arquivos_hip = []
        for item in diretorio_ou_arquivos:
            p = Path(item)
            if not p.exists():
                raise FileNotFoundError(f"Caminho HIP não encontrado: {p}")
            if p.is_dir():
                arquivos_hip.extend(sorted(p.glob("*.hip")))
            else:
                arquivos_hip.append(p)

    if not arquivos_hip:
        raise ValueError(f"Nenhum arquivo .hip encontrado para auditoria MALL em: {diretorio_ou_arquivos}")
    for arq_chk in arquivos_hip:
        if arq_chk.suffix != ".hip":
            raise ValueError(f"Arquivo inválido para auditoria HIP (esperado sufixo .hip): {arq_chk}")

    violacoes: list[ViolacaoMALL] = []
    relatorios_kernels: list[AuditoriaKernelMALL] = []
    contagem_por_arquivo: dict[str, dict[str, int]] = {}

    kernels_peso_streaming_nt = 0
    kernels_peso_reuso_inter_cta_protegidos = 0
    kernels_peso_draft_compacto_mall = 0

    for arq_hip in arquivos_hip:
        nome_arq = arq_hip.name
        eh_prefill = nome_arq == "prefill.hip"
        eh_draft_compacto = nome_arq == "dflash2_draft.hip"
        codigo_bruto = arq_hip.read_text(encoding="utf-8")
        codigo_limpo = _remover_comentarios_preservando_linhas(codigo_bruto)
        helpers_load_nt, helpers_store_nt = _descobrir_helpers_nt_arquivo(codigo_limpo, arq_hip.parent)
        kernels_extraidos = _extrair_kernels_globais_hip(codigo_limpo)
        if not kernels_extraidos:
            raise ValueError(f"Nenhum kernel __global__ extraído do arquivo HIP: {arq_hip}")

        stats_arq = {
            "kernels_total": len(kernels_extraidos),
            "kernels_com_peso_streaming_nt": 0,
            "kernels_gemm2d_reuso_l2_mall": 0,
            "violacoes_graves": 0,
        }

        for nome_k, linha_k, params_k, corpo_k in kernels_extraidos:
            pesos_stream: list[str] = []
            pesos_l2: list[str] = []
            ativacoes: list[str] = []
            estados: list[str] = []
            metadados: list[str] = []
            nomes_ptrs: list[str] = []

            for decl_t, nome_p in params_k:
                if not _eh_parametro_ponteiro(decl_t):
                    continue
                nomes_ptrs.append(nome_p)
                cat = _classificar_ponteiro_kernel_hip(nome_k, decl_t, nome_p)
                if cat == "peso_streaming":
                    pesos_stream.append(nome_p)
                elif cat == "peso_compacto_l2":
                    pesos_l2.append(nome_p)
                elif cat == "ativacao":
                    ativacoes.append(nome_p)
                elif cat == "estado":
                    estados.append(nome_p)
                else:
                    metadados.append(nome_p)

            loads_nt, stores_nt = _mapear_uso_nt_por_parametro(
                corpo_k, nomes_ptrs, helpers_load_nt, helpers_store_nt
            )
            reuso_inter_cta = _detectar_reuso_inter_cta_peso_gemm2d(nome_k, corpo_k, pesos_stream)

            # 1. Verificação de ERRO GRAVE: Non-Temporal Store em ativações produtor->consumidor (Regressão P9.3!).
            for p_st in stores_nt:
                if p_st in ativacoes:
                    violacoes.append(
                        ViolacaoMALL(
                            arquivo=nome_arq,
                            kernel=nome_k,
                            linha=linha_k,
                            codigo="VIOLACAO_NT_STORE_ATIVACAO",
                            parametro=p_st,
                            mensagem=(
                                f"ERRO GRAVE (P9.3): __builtin_nontemporal_store aplicado à ativação "
                                f"intermediária '{p_st}' em {nome_k}, forçando miss na HBM3 no consumidor seguinte."
                            ),
                        )
                    )
                    stats_arq["violacoes_graves"] += 1

            # 2. Verificação de ERRO GRAVE: Non-Temporal Load em ativações intermediárias produtor->consumidor.
            dead_inputs_ok = _DEAD_INPUTS_PREFILL_PERMITIDOS.get(nome_k, frozenset()) if eh_prefill else frozenset()
            for p_ld in loads_nt:
                if p_ld in ativacoes:
                    eh_logits_terminal_1cta = ("topk16" in nome_k.lower()) and ("logits" in p_ld.lower())
                    if p_ld in dead_inputs_ok or eh_logits_terminal_1cta:
                        continue
                    violacoes.append(
                        ViolacaoMALL(
                            arquivo=nome_arq,
                            kernel=nome_k,
                            linha=linha_k,
                            codigo="VIOLACAO_NT_LOAD_ATIVACAO",
                            parametro=p_ld,
                            mensagem=(
                                f"ERRO GRAVE (P9.3): __builtin_nontemporal_load aplicado à ativação "
                                f"produtor->consumidor '{p_ld}' em {nome_k}, destruindo localidade L2/MALL."
                            ),
                        )
                    )
                    stats_arq["violacoes_graves"] += 1

            # 3. Verificação de ERRO GRAVE: Non-Temporal Load em pesos de GEMM 2D com reuso inter-CTA (`grid_m > 1`).
            if reuso_inter_cta:
                pesos_nt_indevidos = [p for p in pesos_stream if p in loads_nt]
                if pesos_nt_indevidos:
                    for p_w in pesos_nt_indevidos:
                        violacoes.append(
                            ViolacaoMALL(
                                arquivo=nome_arq,
                                kernel=nome_k,
                                linha=linha_k,
                                codigo="VIOLACAO_NT_PESO_REUSO_INTER_CTA",
                                parametro=p_w,
                                mensagem=(
                                    f"ERRO GRAVE (CDNA3 grid_m > 1): load non-temporal aplicado ao peso '{p_w}' "
                                    f"em GEMM 2D tiled {nome_k}, destruindo o reuso inter-CTA no L2/MALL de 256 MiB."
                                ),
                            )
                        )
                        stats_arq["violacoes_graves"] += 1
                    regime = "VIOLACAO_GEMM2D_NT"
                else:
                    kernels_peso_reuso_inter_cta_protegidos += 1
                    stats_arq["kernels_gemm2d_reuso_l2_mall"] += 1
                    regime = "TEMPORAL_REUSO_INTER_CTA_OK"
            elif pesos_stream:
                eh_gather_esparso = any(
                    tag in nome_k.lower() for tag in ("embed", "ple_hash_gather", "seletor_walk", "fallback")
                )
                if all(p in loads_nt for p in pesos_stream):
                    kernels_peso_streaming_nt += 1
                    stats_arq["kernels_com_peso_streaming_nt"] += 1
                    regime = "STREAMING_PESO_NT_OK"
                elif eh_draft_compacto or eh_gather_esparso:
                    if any(p in loads_nt for p in pesos_stream):
                        kernels_peso_streaming_nt += 1
                        stats_arq["kernels_com_peso_streaming_nt"] += 1
                        regime = "STREAMING_PESO_NT_OK"
                    else:
                        kernels_peso_draft_compacto_mall += 1
                        regime = "RESIDENTE_MALL_OU_FALLBACK_OK"
                elif nome_k in _KERNELS_FALLBACK_TEMPORAL_PERMITIDOS:
                    kernels_peso_draft_compacto_mall += 1
                    regime = "PESO_TEMPORAL_FALLBACK_PERMITIDO"
                else:
                    faltando_nt = [p for p in pesos_stream if p not in loads_nt]
                    for p_miss in faltando_nt:
                        violacoes.append(
                            ViolacaoMALL(
                                arquivo=nome_arq,
                                kernel=nome_k,
                                linha=linha_k,
                                codigo="VIOLACAO_PESO_STREAMING_SEM_NT",
                                parametro=p_miss,
                                mensagem=(
                                    f"ERRO GRAVE (MALL 256 MiB): peso de streaming '{p_miss}' em kernel grid_m == 1 "
                                    f"{nome_k} lido sem __builtin_nontemporal_load / carregar_*_nt, poluindo o MALL."
                                ),
                            )
                        )
                        stats_arq["violacoes_graves"] += 1
                    regime = "VIOLACAO_PESO_STREAMING_SEM_NT"
            elif any(p in dead_inputs_ok for p in loads_nt):
                regime = "DEAD_INPUT_STREAMING_PREFILL_OK"
            elif any(p in estados for p in (set(loads_nt) | set(stores_nt))):
                regime = "ESTADO_STREAMING_NT_OK"
            else:
                regime = "TEMPORAL_ATIVACOES_OK"

            relatorios_kernels.append(
                AuditoriaKernelMALL(
                    arquivo=nome_arq,
                    nome=nome_k,
                    linha=linha_k,
                    pesos_streaming=pesos_stream,
                    pesos_compactos_l2=pesos_l2,
                    ativacoes=ativacoes,
                    estados=estados,
                    metadados=metadados,
                    loads_nt_em=loads_nt,
                    stores_nt_em=stores_nt,
                    reuso_peso_inter_cta=reuso_inter_cta,
                    regime_mall=regime,
                )
            )

        contagem_por_arquivo[nome_arq] = stats_arq

    return {
        "arquivos_hip_auditados": len(arquivos_hip),
        "total_kernels_globais": len(relatorios_kernels),
        "total_violacoes_graves": len(violacoes),
        "aprovado_sem_violacoes": len(violacoes) == 0,
        "kernels_peso_streaming_nt": kernels_peso_streaming_nt,
        "kernels_gemm2d_reuso_inter_cta_protegidos": kernels_peso_reuso_inter_cta_protegidos,
        "kernels_peso_residente_mall_ou_fallback": kernels_peso_draft_compacto_mall,
        "por_arquivo": contagem_por_arquivo,
        "violacoes_graves": [
            {
                "arquivo": v.arquivo,
                "kernel": v.kernel,
                "linha": v.linha,
                "codigo": v.codigo,
                "parametro": v.parametro,
                "mensagem": v.mensagem,
            }
            for v in violacoes
        ],
        "kernels": [
            {
                "arquivo": rk.arquivo,
                "nome": rk.nome,
                "linha": rk.linha,
                "pesos_streaming": rk.pesos_streaming,
                "pesos_compactos_l2": rk.pesos_compactos_l2,
                "ativacoes": rk.ativacoes,
                "estados": rk.estados,
                "metadados": rk.metadados,
                "loads_nt_em": rk.loads_nt_em,
                "stores_nt_em": rk.stores_nt_em,
                "reuso_peso_inter_cta": rk.reuso_peso_inter_cta,
                "regime_mall": rk.regime_mall,
            }
            for rk in relatorios_kernels
        ],
    }


# =================================================================================================
# FORMATAÇÃO DE RELATÓRIO MARKDOWN E INTERFACE DE LINHA DE COMANDO (`main`)
# =================================================================================================


def formatar_relatorio_markdown(
    resultado_mall: Mapping[str, Any] | None,
    resultado_pesos: Mapping[str, Any] | None,
) -> str:
    """Gera o relatório consolidado em tabelas Markdown para os Módulos A (`.safetensors`) e B (`MALL 256 MiB`).

    @param resultado_mall Dicionário retornado por `auditar_kernels_hip_mall` (ou `None`).
    @param resultado_pesos Dicionário retornado por `auditar_safetensors` (ou `None`).
    @return Texto Markdown formatado pronto para exibição no terminal ou gravação em relatório.
    @llmdoc Apresenta `bits/peso`, `% economia`, `VRAM GiB`, tráfego `B=1`/`B=8` e status do portão estático CDNA3.
    """
    linhas: list[str] = ["# Auditoria REDLINE — Entropia Lossless (`0-ULP`) & Blindagem `MALL 256 MiB` (`gfx942`)", ""]

    if resultado_mall is not None:
        status_str = "APROVADO (`0` violações)" if resultado_mall["aprovado_sem_violacoes"] else "REPROVADO"
        linhas.append(f"## Módulo B — Auditoria Estática `Non-Temporal` do MALL (`256 MiB`) — {status_str}")
        linhas.append("")
        linhas.append("| Arquivo `.hip` | Kernels `__global__` | Streaming Peso `NT` (`grid_m=1`) | GEMM 2D `grid_m>1` (Temporal L2/MALL) | Violações Graves (`P9.3`) |")
        linhas.append("| :--- | ---: | ---: | ---: | ---: |")
        for arq, st in resultado_mall["por_arquivo"].items():
            linhas.append(
                f"| `{arq}` | {st['kernels_total']} | {st['kernels_com_peso_streaming_nt']} | "
                f"{st['kernels_gemm2d_reuso_l2_mall']} | {st['violacoes_graves']} |"
            )
        linhas.append(
            f"| **TOTAL** | **{resultado_mall['total_kernels_globais']}** | "
            f"**{resultado_mall['kernels_peso_streaming_nt']}** | "
            f"**{resultado_mall['kernels_gemm2d_reuso_inter_cta_protegidos']}** | "
            f"**{resultado_mall['total_violacoes_graves']}** |"
        )
        linhas.append("")
        if resultado_mall["violacoes_graves"]:
            linhas.append("### Violações Graves Detectadas")
            for v in resultado_mall["violacoes_graves"]:
                linhas.append(f"- `{v['arquivo']}:{v['linha']}` (`{v['kernel']}`, `{v['codigo']}`): {v['mensagem']}")
            linhas.append("")

    if resultado_pesos is not None and resultado_pesos.get("tensores_auditados", 0) > 0:
        res = resultado_pesos["resumo_hbm3"]
        linhas.append(
            f"## Módulo A — Compressão Lossless `0-ULP` em `.safetensors` "
            f"({resultado_pesos['tensores_auditados']} tensores, {resultado_pesos['pesos_totais']:,} pesos em "
            f"{resultado_pesos['tempo_auditoria_s']:.2f} s)"
        )
        linhas.append("")
        linhas.append(
            "| Família | Tensores | Bruto (b/p) | Shannon `H0` (b/p) | `DFloat11` Teo. (b/p) | "
            "`DFloat11` Real (b/p / Econ.) | `ZipServ` Real (b/p / Econ.) | VRAM Bruta (MiB) |"
        )
        linhas.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for fam, d in resultado_pesos["familias"].items():
            linhas.append(
                f"| `{fam}` | {d['tensores']} | {d['bits_por_peso_bruto']:.2f} | "
                f"{d['bits_por_peso_shannon_h0']:.2f} | {d['bits_por_peso_dfloat11_teorico']:.2f} | "
                f"{d['bits_por_peso_dfloat11_real']:.2f} ({d['economia_pct_dfloat11_real']:+.1f}%) | "
                f"{d['bits_por_peso_zipserv_real']:.2f} ({d['economia_pct_zipserv_real']:+.1f}%) | "
                f"{d['vram_bruta_mib']:.1f} |"
            )
        linhas.append("")
        linhas.append("### Economia Consolidada de HBM3 (VRAM Residente & Tráfego por Passo de Decode)")
        if resultado_pesos.get("modelos_auditados", 1) > 1:
            linhas.append("")
            linhas.append(
                "| Modelo Independente | Experts (`E` / `Top-K`) | VRAM Bruta (GiB) | `DFloat11` (GiB / Econ.) | "
                "Decode `B=1` Bruto -> `DFloat11` (MiB) | Decode `B=8` Bruto -> `DFloat11` (MiB) |"
            )
            linhas.append("| :--- | :---: | ---: | ---: | ---: | ---: |")
            for nome_m, dm in resultado_pesos.get("por_modelo", {}).items():
                pm = dm["parametros_moe_decode"]
                rm = dm["resumo_hbm3"]
                rotulo_exp = f"{pm['num_experts']} / {pm['top_k']}" if pm["num_experts"] > 0 else "Denso"
                linhas.append(
                    f"| `{nome_m}` | {rotulo_exp} | {rm['vram_residente_bruta_gib']:.3f} | "
                    f"{rm['vram_residente_dfloat11_gib']:.3f} ({rm['economia_vram_dfloat11_pct']:+.2f}%) | "
                    f"{rm['decode_b1_bruto_mib']:.1f} -> {rm['decode_b1_dfloat11_mib']:.1f} ({rm['economia_decode_b1_dfloat11_pct']:+.2f}%) | "
                    f"{rm['decode_b8_bruto_mib']:.1f} -> {rm['decode_b8_dfloat11_mib']:.1f} ({rm['economia_decode_b8_dfloat11_pct']:+.2f}%) |"
                )
        linhas.append("")
        rotulo_vram = (
            f"VRAM Residente Pico (`{res['modelo_referencia_residente']}`, GiB)"
            if resultado_pesos.get("modelos_auditados", 1) > 1 and "modelo_referencia_residente" in res
            else "VRAM Residente (GiB)"
        )
        linhas.append("| Métrica HBM3 | Bruto | `DFloat11` Real (`0-ULP`) | Economia `DFloat11` | `ZipServ Bitmap32` (`0-ULP`) | Economia `ZipServ` |")
        linhas.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        linhas.append(
            f"| {rotulo_vram} | {res['vram_residente_bruta_gib']:.3f} | "
            f"{res['vram_residente_dfloat11_gib']:.3f} | {res['economia_vram_dfloat11_pct']:+.2f}% | "
            f"{res['vram_residente_zipserv_gib']:.3f} | {res['economia_vram_zipserv_pct']:+.2f}% |"
        )
        if "disco_total_checkpoints_bruto_gib" in res:
            linhas.append(
                f"| Inventário em Disco ({resultado_pesos['modelos_auditados']} modelos, GiB) | {res['disco_total_checkpoints_bruto_gib']:.3f} | "
                f"{res['disco_total_checkpoints_dfloat11_gib']:.3f} | {res['economia_disco_total_dfloat11_pct']:+.2f}% | "
                f"{res['disco_total_checkpoints_zipserv_gib']:.3f} | {res['economia_disco_total_zipserv_pct']:+.2f}% |"
            )
        linhas.append(
            f"| Tráfego Decode `B=1` (MiB/passo) | {res['decode_b1_bruto_mib']:.2f} | "
            f"{res['decode_b1_dfloat11_mib']:.2f} | {res['economia_decode_b1_dfloat11_pct']:+.2f}% | "
            f"{res['decode_b1_zipserv_mib']:.2f} | {res['economia_decode_b1_zipserv_pct']:+.2f}% |"
        )
        linhas.append(
            f"| Tráfego Decode `B=8` (MiB/passo) | {res['decode_b8_bruto_mib']:.2f} | "
            f"{res['decode_b8_dfloat11_mib']:.2f} | {res['economia_decode_b8_dfloat11_pct']:+.2f}% | "
            f"{res['decode_b8_zipserv_mib']:.2f} | {res['economia_decode_b8_zipserv_pct']:+.2f}% |"
        )
        linhas.append("")

    return "\n".join(linhas)


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada CLI `python3 -m redline.tools.weight_entropy_and_mall_audit`.

    @param argv Lista opcional de argumentos CLI (usa `sys.argv[1:]` quando `None`).
    @return `0` quando a auditoria conclui sem violações graves de MALL; `1` se houver violação grave.
    @throws FileNotFoundError Se `--hip-dir` não existir, se `--models-dir` informado não existir, ou se
                              `--exigir-modelos` for passado sem diretório de modelos válido.
    @throws ValueError Se `--hip-dir` não contiver `.hip` com kernels `__global__` ou `--models-dir` não contiver
                       `.safetensors` com tensores válidos.
    @llmdoc Suporta `--hip-dir`, `--models-dir` (fail-loud caso informado e inexistente/vazio), `--exigir-modelos`
            (exige auditoria de `.safetensors` usando `--models-dir` ou `REDLINE_MODELS_DIR`/`/srv/redline/models`),
            `--blocos-amostra`, `--tamanho-bloco` e `--json-out`.
    """
    parser = argparse.ArgumentParser(
        description="Auditoria REDLINE de entropia lossless (DFloat11/ZipServ) e blindagem Non-Temporal do MALL 256 MiB."
    )
    parser.add_argument(
        "--hip-dir",
        type=Path,
        default=Path("kernels/gfx942"),
        help="Diretório (ou arquivo .hip) contendo os kernels gfx942 a auditar.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Diretório ou arquivo .safetensors para auditoria empírica de entropia lossless (ex.: /srv/redline/models).",
    )
    parser.add_argument(
        "--exigir-modelos",
        action="store_true",
        help="Exige que os modelos .safetensors estejam disponíveis (via --models-dir ou REDLINE_MODELS_DIR) e falha alto se ausentes.",
    )
    parser.add_argument(
        "--blocos-amostra",
        type=int,
        default=16,
        help="Blocos estratificados amostrados por tensor grande via mmap (<= 0 audita 100%% dos elementos).",
    )
    parser.add_argument(
        "--tamanho-bloco",
        type=int,
        default=16384,
        help="Elementos por bloco estratificado na amostragem mmap (padrão: 16384).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Caminho opcional para salvar o relatório estruturado completo em JSON.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    resultado_mall: dict[str, Any] | None = None
    if args.hip_dir is not None:
        resultado_mall = auditar_kernels_hip_mall(args.hip_dir)

    caminho_modelos: Path | None = args.models_dir
    if caminho_modelos is None and args.exigir_modelos:
        caminho_modelos = Path(os.environ.get("REDLINE_MODELS_DIR", "/srv/redline/models"))

    resultado_pesos: dict[str, Any] | None = None
    if caminho_modelos is not None:
        if not caminho_modelos.exists():
            raise FileNotFoundError(f"Caminho de modelos .safetensors não encontrado: {caminho_modelos}")
        resultado_pesos = auditar_safetensors(
            [caminho_modelos],
            blocos_amostra=args.blocos_amostra,
            tamanho_bloco=args.tamanho_bloco,
        )

    markdown = formatar_relatorio_markdown(resultado_mall, resultado_pesos)
    print(markdown)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        carga_json = {
            "mall_audit": resultado_mall,
            "weight_entropy": resultado_pesos,
        }
        args.json_out.write_text(json.dumps(carga_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if resultado_mall is not None and not resultado_mall["aprovado_sem_violacoes"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
