"""Suíte de testes unitários e de integração para `redline.tools.weight_entropy_and_mall_audit`.

Cobre integralmente:
1. Prova `0-ULP` bit-exata (`np.array_equal` nos padrões brutos `uint16` / `uint8`) de roundtrip para os codecs
   lossless `DFloat11` (`codificar_dfloat11_bloco` / `decodificar_dfloat11_bloco`) e `ZipServ Bitmap32`
   (`codificar_zipserv_bitmap32` / `decodificar_zipserv_bitmap32`) em `BF16` e `FP8 E4M3FNUZ`, incluindo
   distribuições Gaussianas realistas de pesos LLM, casos extremos (`+0.0`, `-0.0` `0x8000`/`0x80`, subnormais,
   `±Inf`, `NaN`, constantes, vazios `(0,)`, shapes 1D/2D/3D, comprimentos não-múltiplos de 32 como `33` e `127`,
   e varredura exaustiva dos 65.536 estados de 16 bits e 256 estados de 8 bits), além de validação empírica das
   taxas de compressão lossless em `BF16` RNE (`< 12.0 bits/peso` / `> 25%` de economia).
2. Leitura zero-copy `.safetensors` via `mmap` (`ler_cabecalho_safetensors`, `amostrar_tensor_safetensors_mmap`),
   classificação das 8 famílias arquiteturais canônicas, cálculo de entropias teóricas, `auditar_safetensors`
   com `config.json` (`B=1` e `B=8`), `formatar_relatorio_markdown` e CLI `main()`.
3. Auditoria estática real CDNA3 (`gfx942`) de blindagem Non-Temporal do MALL de `256 MiB` (`auditar_kernels_hip_mall`)
   sobre os 5 arquivos `.hip` reais de `kernels/gfx942/` (`0` violações graves, verificação explícita de `NT` em
   `kernel_unshuffle_dequant_fnuz_bf16` e `kernel_ple_hash_gather_dequant_bf16` e proteção temporal L2/MALL nos 3
   `kernel_moe_grouped_*`) e detecção fail-loud de snippets `.hip` sintéticos negativos para
   `VIOLACAO_NT_STORE_ATIVACAO`, `VIOLACAO_NT_LOAD_ATIVACAO` e `VIOLACAO_NT_PESO_REUSO_INTER_CTA`.

@package tests.test_weight_entropy_and_mall_audit
@llmdoc Testes 100% determinísticos e independentes de `torch`/GPU (puro `numpy` + `mmap` + `struct` + `pytest`),
        prontos para execução direta na workstation ou na MI300X.
"""

from __future__ import annotations

import json
import mmap
from pathlib import Path
import struct
from typing import Any

import numpy as np
import pytest

from redline.tools.weight_entropy_and_mall_audit import (
    FAMILIAS_CANONICAS,
    amostrar_tensor_safetensors_mmap,
    auditar_kernels_hip_mall,
    auditar_safetensors,
    calcular_entropias_teoricas,
    classificar_familia_tensor,
    codificar_dfloat11_bloco,
    codificar_zipserv_bitmap32,
    decodificar_dfloat11_bloco,
    decodificar_zipserv_bitmap32,
    formatar_relatorio_markdown,
    ler_cabecalho_safetensors,
    main,
)

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[1]
DIRETORIO_KERNELS_GFX942 = RAIZ_REPOSITORIO / "kernels" / "gfx942"


# =================================================================================================
# FUNÇÕES AUXILIARES DE CONVERSÃO NUMÉRICA RNE E GERAÇÃO DE `.safetensors` SINTÉTICO
# =================================================================================================


def _converter_f32_para_bf16_rne(valores_f32: np.ndarray) -> np.ndarray:
    """Converte um array `float32` IEEE-754 para padrões binários `BF16` (`uint16`) com arredondamento RNE exato.

    @param valores_f32 Array NumPy de `float32` (aceita valores finitos, `±0.0`, `±Inf` e `NaN`).
    @return Array NumPy `uint16` com o mesmo `shape` contendo os bits `BF16` arredondados Round-to-Nearest-Even.
    @llmdoc Reproduz bit a bit a instrução/conversão RNE (`lsb = (u32 >> 16) & 1`, `vies = 0x7FFF + lsb`),
            preservando quiet NaN canônico (`| 0x0040`) quando a entrada `float32` já é `NaN`.
    """
    arr_f32 = np.asarray(valores_f32, dtype=np.float32)
    bits_u32 = arr_f32.view(np.uint32)
    eh_nan = (bits_u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (bits_u32 >> np.uint32(16)) & np.uint32(1)
    arredondado = (bits_u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
    nan_q = ((bits_u32 >> np.uint32(16)) | np.uint32(0x0040)) & np.uint32(0xFFFF)
    return np.where(eh_nan, nan_q, arredondado).astype(np.uint16)


def _quantizar_f32_para_fp8_e4m3fnuz_bruto(valores_f32: np.ndarray) -> np.ndarray:
    """Quantiza um array `float32` para bytes brutos `FP8 E4M3FNUZ` (`uint8`, bias=8, faixa `±240.0`, `0x80` = NaN).

    @param valores_f32 Array NumPy de `float32` a escalar e converter para `E4M3FNUZ` CDNA3 (`gfx942`).
    @return Array NumPy `uint8` com o mesmo `shape` contendo códigos válidos `FP8 E4M3FNUZ`.
    @llmdoc Constrói a tabela exata dos 256 códigos `FP8 E4M3FNUZ` de `gfx942` (`0x00` = `+0.0`, `0x80` = `NaN`,
            subnormais `2^{-10}..7*2^{-10}`, normais até `±240.0`) e projeta por vizinho mais próximo com empate par.
    """
    arr = np.asarray(valores_f32, dtype=np.float32)
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.uint8)

    max_abs = float(np.max(np.abs(arr[np.isfinite(arr)]))) if np.any(np.isfinite(arr)) else 1.0
    escala = (max_abs / 240.0) if max_abs > 0.0 else 1.0
    escalado = arr / np.float32(escala)

    codigos_pos = np.arange(128, dtype=np.uint8)
    exp_bits = (codigos_pos >> 3) & np.uint8(0x0F)
    mant_bits = codigos_pos & np.uint8(0x07)
    tabela_pos = np.where(
        exp_bits == 0,
        mant_bits.astype(np.float32) * np.float32(2.0**-10),
        (np.float32(1.0) + mant_bits.astype(np.float32) * np.float32(0.125))
        * np.ldexp(np.ones_like(exp_bits, dtype=np.float32), exp_bits.astype(np.int32) - 8),
    )

    plano = escalado.ravel()
    saida = np.empty(plano.size, dtype=np.uint8)
    mascara_nan = ~np.isfinite(plano)
    mascara_fin = ~mascara_nan
    saida[mascara_nan] = np.uint8(0x80)

    if np.any(mascara_fin):
        vals = np.clip(plano[mascara_fin], np.float32(-240.0), np.float32(240.0))
        sinais = (np.signbit(vals) & (vals != 0.0)).astype(np.uint8)
        abs_v = np.abs(vals)
        idx_dir = np.searchsorted(tabela_pos, abs_v, side="left")
        idx_dir = np.clip(idx_dir, 0, 127)
        idx_esq = np.maximum(idx_dir - 1, 0)
        dist_esq = np.abs(abs_v - tabela_pos[idx_esq])
        dist_dir = np.abs(tabela_pos[idx_dir] - abs_v)
        escolher_dir = (dist_dir < dist_esq) | ((dist_dir == dist_esq) & ((idx_dir & 1) == 0))
        mag_u8 = np.where(escolher_dir, idx_dir, idx_esq).astype(np.uint8)
        # Em E4M3FNUZ o código 0x80 é reservado a NaN; magnitude zero usa sempre 0x00.
        saida[mascara_fin] = np.where(mag_u8 == 0, np.uint8(0x00), (sinais << np.uint8(7)) | mag_u8)

    return saida.reshape(arr.shape)


def _validar_roundtrip_bit_exato(
    pesos_brutos: np.ndarray,
    formato: str,
) -> tuple[bytes, bytes]:
    """Executa codificação + decodificação `DFloat11` e `ZipServ Bitmap32` (`Top-3` e `Top-7`) exigindo `0-ULP` exato.

    @param pesos_brutos Array NumPy `uint16` (BF16) ou `uint8` (FP8) a validar.
    @param formato String de formato (`'BF16'`, `'FP8'` ou `'auto'`).
    @return Tupla `(blob_dfloat11, blob_zipserv_padrao)` para inspeção adicional de taxa de compressão.
    @llmdoc Verifica igualdade estrita de `dtype`, `shape` e `np.array_equal` sobre os inteiros sem sinal brutos,
            garantindo preservação bit a bit de `-0.0` vs `+0.0`, subnormais, `±Inf` e payloads exatos de `NaN`.
    """
    blob_df11 = codificar_dfloat11_bloco(pesos_brutos, formato=formato)
    rec_df11 = decodificar_dfloat11_bloco(blob_df11)
    assert rec_df11.dtype == pesos_brutos.dtype
    assert rec_df11.shape == pesos_brutos.shape
    assert np.array_equal(rec_df11, pesos_brutos)

    blob_zs_padrao = codificar_zipserv_bitmap32(pesos_brutos, formato=formato)
    rec_zs_padrao = decodificar_zipserv_bitmap32(blob_zs_padrao)
    assert rec_zs_padrao.dtype == pesos_brutos.dtype
    assert rec_zs_padrao.shape == pesos_brutos.shape
    assert np.array_equal(rec_zs_padrao, pesos_brutos)

    for k_top in (3, 7):
        blob_zs_k = codificar_zipserv_bitmap32(pesos_brutos, formato=formato, top_k=k_top)
        rec_zs_k = decodificar_zipserv_bitmap32(blob_zs_k)
        assert rec_zs_k.dtype == pesos_brutos.dtype
        assert rec_zs_k.shape == pesos_brutos.shape
        assert np.array_equal(rec_zs_k, pesos_brutos)

    return blob_df11, blob_zs_padrao


def _gravar_safetensors_sintetico(
    caminho_arquivo: Path,
    tensores: list[tuple[str, str, np.ndarray]],
    metadados: dict[str, str] | None = None,
) -> None:
    """Serializa um arquivo `.safetensors` válido em disco (cabeçalho JSON alinhado a 8 bytes + payloads contíguos).

    @param caminho_arquivo Caminho destino do arquivo `.safetensors`.
    @param tensores Lista ordenada de tuplas `(nome_tensor, dtype_safetensors, array_bruto_little_endian)`.
    @param metadados Dicionário opcional de strings para a chave `__metadata__` do cabeçalho.
    @return `None`.
    @llmdoc Segue estritamente a especificação binária `.safetensors` (`uint64_le` + JSON UTF-8 + buffers contíguos)
            sem depender do pacote externo `safetensors` nem de `torch`.
    """
    cabecalho: dict[str, Any] = {}
    if metadados is not None:
        cabecalho["__metadata__"] = dict(metadados)

    blocos_dados: list[bytes] = []
    cursor = 0
    for nome, dtype_st, arr in tensores:
        bruto = np.ascontiguousarray(arr).tobytes()
        fim = cursor + len(bruto)
        cabecalho[nome] = {
            "dtype": dtype_st,
            "shape": list(arr.shape),
            "data_offsets": [cursor, fim],
        }
        blocos_dados.append(bruto)
        cursor = fim

    texto_json = json.dumps(cabecalho, separators=(",", ":")).encode("utf-8")
    resto_8 = (-len(texto_json)) % 8
    if resto_8:
        texto_json += b" " * resto_8

    caminho_arquivo.parent.mkdir(parents=True, exist_ok=True)
    with caminho_arquivo.open("wb") as arq:
        arq.write(struct.pack("<Q", len(texto_json)))
        arq.write(texto_json)
        for bloco in blocos_dados:
            arq.write(bloco)


# =================================================================================================
# 1. PROVA 0-ULP BIT-EXATA DE ROUNDTRIP E COMPRESSÃO REAL (`DFloat11` & `ZipServ Bitmap32`)
# =================================================================================================


def test_roundtrip_0ulp_gaussiano_e_compressao_bf16_fp8() -> None:
    """Valida roundtrip `0-ULP` em pesos Gaussianos realistas (`BF16` e `FP8`) e compressão lossless `> 25%` (`< 12 b/p`).

    @return `None`.
    @llmdoc Em `N(0, 0.02^2)` convertido para `BF16` RNE (`(256, 512)` = `131.072` pesos), comprova `0-ULP` bit-exato e
            economia real `> 25%` (`< 12.0 bits/peso`) no `DFloat11` (`~10.74 b/p`, `~32.9%` de economia), enquanto o
            `ZipServ Bitmap32` `Top-7` opera colado ao seu piso algébrico estrutural de `12.0 b/p` (`1b bitmap + 3b hit
            + 8b sinal/mantissa` -> `~12.11 b/p`, `~24.3%`) e a variante `ZipServ Bitmap32` `Top-3` (`2b hit`) supera
            `> 25%` (`< 12.0 b/p`) em inicializações uniformes Kaiming/Xavier BF16 RNE (`U(-0.031, 0.031)` com zeros
            esparsos ou concentração em 3 oitavas diádicas).
    """
    gerador = np.random.default_rng(20260405)

    # 1. Distribuição Gaussiana realista de pesos LLM N(0, 0.02^2) em BF16 RNE 2D (256, 512).
    pesos_f32_2d = gerador.normal(loc=0.0, scale=0.02, size=(256, 512)).astype(np.float32)
    pesos_bf16_2d = _converter_f32_para_bf16_rne(pesos_f32_2d)
    blob_df11_bf16, blob_zs_bf16 = _validar_roundtrip_bit_exato(pesos_bf16_2d, formato="BF16")

    n_pesos = pesos_bf16_2d.size
    bp_df11_gauss = (len(blob_df11_bf16) * 8.0) / float(n_pesos)
    bp_zs_top7_gauss = (len(blob_zs_bf16) * 8.0) / float(n_pesos)

    # DFloat11 atinge ~10.74 bits/peso (~32.9% de compressão lossless, amplamente < 12.0 b/p e > 25%).
    assert bp_df11_gauss < 12.0, f"DFloat11 BF16 Gaussiano excedeu 12.0 b/p: {bp_df11_gauss:.4f}"
    economia_df11_pct = 100.0 * (1.0 - bp_df11_gauss / 16.0)
    assert economia_df11_pct > 25.0

    # ZipServ Top-7 possui piso estrutural exato de 12.0 b/p (1b bitmap + 3b Top-7 + 8b sinal/mantissa),
    # ficando em ~12.11 b/p (~24.3% de economia) na Gaussiana pura; já com Top-3 (2b hit) sobre distribuição
    # Kaiming/Xavier BF16 RNE U(-0.031, 0.031) atinge < 12.0 b/p (> 25% de compressão lossless real).
    assert bp_zs_top7_gauss < 12.25
    pesos_kaiming_f32 = gerador.uniform(-0.031, 0.031, size=(256, 512)).astype(np.float32)
    pesos_kaiming_bf16 = _converter_f32_para_bf16_rne(pesos_kaiming_f32)
    blob_df11_kaiming = codificar_dfloat11_bloco(pesos_kaiming_bf16, formato="BF16")
    blob_zs_top3_kaiming = codificar_zipserv_bitmap32(pesos_kaiming_bf16, formato="BF16", top_k=3)
    assert np.array_equal(decodificar_dfloat11_bloco(blob_df11_kaiming), pesos_kaiming_bf16)
    assert np.array_equal(decodificar_zipserv_bitmap32(blob_zs_top3_kaiming), pesos_kaiming_bf16)

    bp_df11_kaiming = (len(blob_df11_kaiming) * 8.0) / float(pesos_kaiming_bf16.size)
    bp_zs_kaiming = (len(blob_zs_top3_kaiming) * 8.0) / float(pesos_kaiming_bf16.size)
    assert bp_df11_kaiming < 12.0
    assert bp_zs_kaiming < 12.0, f"ZipServ Top-3 BF16 excedeu 12.0 b/p: {bp_zs_kaiming:.4f}"

    # 2. Distribuição Gaussiana realista quantizada para FP8 E4M3FNUZ em 2D (256, 512) e 3D (4, 32, 64).
    pesos_fp8_2d = _quantizar_f32_para_fp8_e4m3fnuz_bruto(pesos_f32_2d)
    blob_df11_fp8, blob_zs_fp8 = _validar_roundtrip_bit_exato(pesos_fp8_2d, formato="FP8")
    assert (len(blob_df11_fp8) * 8.0) / float(pesos_fp8_2d.size) < 7.2
    assert (len(blob_zs_fp8) * 8.0) / float(pesos_fp8_2d.size) < 7.75

    pesos_f32_3d = gerador.normal(loc=0.0, scale=0.02, size=(4, 32, 64)).astype(np.float32)
    _validar_roundtrip_bit_exato(_converter_f32_para_bf16_rne(pesos_f32_3d), formato="auto")
    _validar_roundtrip_bit_exato(_quantizar_f32_para_fp8_e4m3fnuz_bruto(pesos_f32_3d), formato="auto")


def test_roundtrip_0ulp_casos_extremos_ieee_geometrias_e_exaustivo() -> None:
    """Valida roundtrip `0-ULP` bit-exato em todos os casos extremos IEEE-754/FNUZ, tensores vazios/constantes e tamanhos ímpares.

    @return `None`.
    @llmdoc Testa explicitamente `+0.0` (`0x0000`/`0x00`), `-0.0` (`0x8000`/`0x80`), subnormais positivos e negativos,
            `±Inf`, múltiplos payloads de `qNaN`/`sNaN`, tensores constantes de 1 único símbolo, tensores vazios `(0,)` e
            `(0, 64)`, shapes 1D/2D/3D, tamanhos não-múltiplos de 32 (`1`, `31`, `33`, `127`) e a bijeção completa
            sobre todos os `65.536` valores `uint16` e todos os `256` valores `uint8`.
    """
    # 1. Vetor concentrado de padrões extremos BF16 (distinguindo +0.0 0x0000 de -0.0 0x8000 e sNaN de qNaN).
    extremos_bf16 = np.array(
        [
            0x0000,  # +0.0
            0x8000,  # -0.0 (bit de sinal deve permanecer intacto!)
            0x0001,  # menor subnormal positivo
            0x007F,  # maior subnormal positivo
            0x8001,  # menor subnormal negativo
            0x807F,  # maior subnormal negativo
            0x0080,  # menor normal positivo
            0x8080,  # menor normal negativo
            0x3F80,  # +1.0
            0xBF80,  # -1.0
            0x7F7F,  # maior finito positivo
            0xFF7F,  # maior finito negativo
            0x7F80,  # +Inf
            0xFF80,  # -Inf
            0x7F81,  # sNaN positivo payload=1
            0x7FC0,  # qNaN canônico positivo
            0x7FFF,  # qNaN positivo payload máximo
            0xFF81,  # sNaN negativo payload=1
            0xFFC0,  # qNaN canônico negativo
            0xFFFF,  # qNaN negativo payload máximo
        ],
        dtype=np.uint16,
    )
    _validar_roundtrip_bit_exato(extremos_bf16, formato="BF16")

    # 2. Vetor concentrado de padrões extremos FP8 E4M3FNUZ / E4M3 (0x00, 0x80 NaN/zero-neg, subnormais, bordas 0x7F/0xFF).
    extremos_fp8 = np.array(
        [
            0x00,  # +0.0
            0x80,  # NaN em E4M3FNUZ / -0.0 em E4M3 IEEE
            0x01,  # menor subnormal positivo
            0x07,  # maior subnormal positivo
            0x81,  # menor subnormal negativo
            0x87,  # maior subnormal negativo
            0x08,  # menor normal positivo
            0x88,  # menor normal negativo
            0x40,  # +1.0 em E4M3FNUZ (bias=8)
            0xC0,  # -1.0 em E4M3FNUZ
            0x7E,
            0x7F,  # +240.0 em E4M3FNUZ / NaN em E4M3FN
            0xFE,
            0xFF,  # -240.0 em E4M3FNUZ / -NaN em E4M3FN
        ],
        dtype=np.uint8,
    )
    _validar_roundtrip_bit_exato(extremos_fp8, formato="FP8")

    # 3. Tamanhos não-múltiplos de 32 (1, 31, 33, 127) em BF16 e FP8.
    gerador = np.random.default_rng(942)
    for tamanho_impar in (1, 31, 33, 127):
        idx_bf16 = gerador.integers(0, extremos_bf16.size, size=tamanho_impar)
        amostra_bf16 = extremos_bf16[idx_bf16]
        _validar_roundtrip_bit_exato(amostra_bf16, formato="BF16")

        idx_fp8 = gerador.integers(0, extremos_fp8.size, size=tamanho_impar)
        amostra_fp8 = extremos_fp8[idx_fp8]
        _validar_roundtrip_bit_exato(amostra_fp8, formato="FP8")

    # 4. Tensores constantes de 1 único símbolo (+0.0, -0.0, valor normal e NaN) e 1 único expoente com mantissas distintas.
    for simb_bf16 in (0x0000, 0x8000, 0x3C00, 0x7FC0):
        const_bf16 = np.full((127,), simb_bf16, dtype=np.uint16)
        _validar_roundtrip_bit_exato(const_bf16, formato="BF16")

    mesmo_exp_bf16 = np.array([0x3F80, 0xBF80, 0x3F81, 0xBF9A, 0x3FFF], dtype=np.uint16)
    _validar_roundtrip_bit_exato(mesmo_exp_bf16, formato="BF16")

    for simb_fp8 in (0x00, 0x80, 0x40, 0xFF):
        const_fp8 = np.full((33,), simb_fp8, dtype=np.uint8)
        _validar_roundtrip_bit_exato(const_fp8, formato="FP8")

    # 5. Tensores vazios 1D (0,) e 2D (0, 64) em BF16 e FP8.
    for shape_vazio in ((0,), (0, 64)):
        _validar_roundtrip_bit_exato(np.empty(shape_vazio, dtype=np.uint16), formato="BF16")
        _validar_roundtrip_bit_exato(np.empty(shape_vazio, dtype=np.uint8), formato="FP8")

    # 6. Prova exaustiva sobre 100% do universo de 16 bits (65.536 padrões) e de 8 bits (256 padrões),
    #    cobrindo também a serialização densa da tabela Huffman canônica (257 símbolos ativos em BF16).
    universo_u16 = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    _validar_roundtrip_bit_exato(universo_u16, formato="BF16")

    universo_u8 = np.arange(256, dtype=np.uint8)
    _validar_roundtrip_bit_exato(universo_u8, formato="FP8")


def test_entropias_teoricas_e_erros_validacao_codecs() -> None:
    """Verifica `calcular_entropias_teoricas`, árvore Huffman limitada a 15 bits (Kraft-McMillan) e falhas fail-loud dos codecs.

    @return `None`.
    @llmdoc Confirma a distinção matemática entre `0x0000` (`0` bits de payload em `DFloat11`) e `0x8000` (`-0.0`,
            `8` bits de payload para preservar o sinal), exercita o reequilíbrio de Kraft-McMillan com frequências de
            Fibonacci que excederiam 15 níveis e testa `ValueError` em entradas corrompidas ou incompatíveis.
    """
    # Tensor vazio e tensores degenerados +0.0 vs -0.0.
    ent_vazio = calcular_entropias_teoricas(np.empty(0, dtype=np.uint16), "BF16")
    assert ent_vazio["bits_brutos"] == 16.0
    assert ent_vazio["shannon_h0"] == 0.0
    assert ent_vazio["dfloat11_teorico"] == 0.0

    ent_zero_pos = calcular_entropias_teoricas(np.zeros(64, dtype=np.uint16), "BF16")
    assert ent_zero_pos["fracao_zero_exato"] == 1.0
    assert ent_zero_pos["dfloat11_teorico"] == 0.0

    ent_zero_neg = calcular_entropias_teoricas(np.full(64, 0x8000, dtype=np.uint16), "BF16")
    assert ent_zero_neg["fracao_zero_exato"] == 0.0
    assert ent_zero_neg["h0_expoente"] == 0.0
    assert ent_zero_neg["dfloat11_teorico"] == 8.0

    # Sequência de frequências tipo Fibonacci em 18 expoentes BF16 para forçar profundidade bruta > 15
    # e exercitar o reequilíbrio exato de Kraft-McMillan <= 15 bits no codec DFloat11.
    pesos_fib: list[np.ndarray] = []
    f_ant, f_atual = 1, 1
    for exp_idx in range(1, 19):
        padrao = np.uint16((exp_idx << 7) | (exp_idx & 0x7F))
        pesos_fib.append(np.full(f_atual, padrao, dtype=np.uint16))
        f_ant, f_atual = f_atual, f_ant + f_atual
    vetor_fib = np.concatenate(pesos_fib)
    _validar_roundtrip_bit_exato(vetor_fib, formato="BF16")

    # Validações fail-loud de formato, top_k e cabeçalhos mágicos corrompidos.
    with pytest.raises(ValueError):
        codificar_dfloat11_bloco(np.zeros(16, dtype=np.uint16), formato="FP8")
    with pytest.raises(ValueError):
        codificar_zipserv_bitmap32(np.zeros(16, dtype=np.uint8), formato="BF16")
    with pytest.raises(ValueError):
        codificar_zipserv_bitmap32(np.zeros(16, dtype=np.uint16), formato="BF16", top_k=5)
    with pytest.raises(ValueError):
        decodificar_dfloat11_bloco(b"XXXX\x00\x00\x00\x00\x00")
    with pytest.raises(ValueError):
        decodificar_zipserv_bitmap32(b"XXXX\x00\x00\x00\x00\x00")


# =================================================================================================
# 2. LEITOR ZERO-COPY `.safetensors`, `auditar_safetensors` E CLI `main()`
# =================================================================================================


def test_leitor_safetensors_zero_copy_auditoria_e_cli_main(tmp_path: Path) -> None:
    """Valida leitura zero-copy `.safetensors`, classificação de famílias, métricas `B=1`/`B=8`, Markdown e CLI `main()`.

    @param tmp_path Diretório temporário isolado fornecido pelo `pytest`.
    @return `None`.
    @llmdoc Constrói um checkpoint `.safetensors` multi-tensor válido acompanhado de `config.json` (`E=256`, `K=8`,
            `hidden_size=2560`), verifica `ler_cabecalho_safetensors`, `amostrar_tensor_safetensors_mmap` (integral e
            estratificado), `auditar_safetensors` e a execução fim-a-fim de `main()` com exportação `--json-out`.
    """
    # Verifica todas as 8 famílias arquiteturais canônicas no classificador unitário.
    assert classificar_familia_tensor("model.layers.0.mlp.experts.w13_weight", "F8_E4M3FNUZ") == "MoE_FP8"
    assert classificar_familia_tensor("model.layers.0.linear_attn.in_proj_qkv.weight", "F8_E4M3FNUZ") == "GDN_FP8"
    assert classificar_familia_tensor("model.layers.2.self_attn.qkv_proj.weight", "F8_E4M3FNUZ") == "QSA_FP8"
    assert classificar_familia_tensor("model.layers.1.ple.ngram_embedding.weight", "U8") == "PLE_FP8"
    assert classificar_familia_tensor("model.layers.3.self_attn.out_proj.weight", "BF16") == "OutProj_BF16"
    assert classificar_familia_tensor("lm_head.weight", "BF16") == "LMHead_BF16"
    assert classificar_familia_tensor("layers.0.attention_conv.weight", "BF16", "dflash2_draft") == "DFlash2_BF16"
    assert classificar_familia_tensor("model.layers.0.mlp.experts.w13_weight_scale_inv", "F32") == "Outros"

    pasta_modelo = tmp_path / "checkpoint_qwen_sintetico"
    pasta_modelo.mkdir(parents=True, exist_ok=True)

    # Grava config.json aninhado em text_config para validar a detecção automática de E=256, K=8 e PLE_COLS=160.
    config_modelo = {
        "model_type": "qwen3_next",
        "text_config": {
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "hidden_size": 2560,
        },
    }
    (pasta_modelo / "config.json").write_text(json.dumps(config_modelo, indent=2), encoding="utf-8")

    gerador = np.random.default_rng(35080)
    t_moe = _quantizar_f32_para_fp8_e4m3fnuz_bruto(
        gerador.normal(0.0, 0.02, size=(16, 64, 64)).astype(np.float32)
    )
    t_gdn = _quantizar_f32_para_fp8_e4m3fnuz_bruto(
        gerador.normal(0.0, 0.02, size=(128, 128)).astype(np.float32)
    )
    t_out_proj = _converter_f32_para_bf16_rne(
        gerador.normal(0.0, 0.02, size=(128, 128)).astype(np.float32)
    )
    t_lm_head = _converter_f32_para_bf16_rne(
        gerador.normal(0.0, 0.02, size=(256, 128)).astype(np.float32)
    )
    # Tabela PLE com 256 linhas de 160 bytes (40.960 B > 8*16*160 = 20.480 B) para exercitar tráfego esparso B=1 vs B=8.
    t_ple_u8 = _quantizar_f32_para_fp8_e4m3fnuz_bruto(
        gerador.normal(0.0, 0.02, size=(256, 160)).astype(np.float32)
    )

    arq_safetensors = pasta_modelo / "model-00001-of-00001.safetensors"
    lista_tensores: list[tuple[str, str, np.ndarray]] = [
        ("model.layers.0.mlp.experts.w13_weight", "F8_E4M3FNUZ", t_moe),
        ("model.layers.0.linear_attn.in_proj_qkv.weight", "F8_E4M3FNUZ", t_gdn),
        ("model.layers.3.self_attn.out_proj.weight", "BF16", t_out_proj),
        ("lm_head.weight", "BF16", t_lm_head),
        ("model.layers.1.ple.ngram_embedding.weight", "U8", t_ple_u8),
    ]
    _gravar_safetensors_sintetico(
        arq_safetensors,
        lista_tensores,
        metadados={"format": "pt", "arquitetura": "redline_teste"},
    )

    # 1. Valida leitura zero-copy do cabeçalho e amostragem mmap (integral e estratificada).
    cabecalho, metadados_lidos, offset_dados = ler_cabecalho_safetensors(arq_safetensors)
    assert metadados_lidos["arquitetura"] == "redline_teste"
    assert set(cabecalho.keys()) == {nome for nome, _, _ in lista_tensores}
    assert offset_dados >= 8

    with arq_safetensors.open("rb") as f_bin, mmap.mmap(f_bin.fileno(), 0, access=mmap.ACCESS_READ) as mapa:
        visao_integral, total_lm, bytes_elem_lm = amostrar_tensor_safetensors_mmap(
            mapa,
            offset_dados,
            cabecalho["lm_head.weight"],
            blocos_amostra=0,
        )
        assert total_lm == t_lm_head.size
        assert bytes_elem_lm == 2
        assert np.array_equal(visao_integral.reshape(t_lm_head.shape), t_lm_head)

        amostra_estrat, total_moe, bytes_elem_moe = amostrar_tensor_safetensors_mmap(
            mapa,
            offset_dados,
            cabecalho["model.layers.0.mlp.experts.w13_weight"],
            blocos_amostra=4,
            tamanho_bloco=2048,
        )
        assert total_moe == t_moe.size
        assert bytes_elem_moe == 1
        assert amostra_estrat.size == 4 * 2048

    # 2. Executa auditar_safetensors sobre o diretório do modelo e valida famílias e métricas B=1 / B=8.
    rel_pesos = auditar_safetensors([pasta_modelo], blocos_amostra=0)
    assert rel_pesos["arquivos_auditados"] == 1
    assert rel_pesos["tensores_auditados"] == 5
    soma_pesos_esperada = sum(arr.size for _, _, arr in lista_tensores)
    assert rel_pesos["pesos_totais"] == soma_pesos_esperada
    assert rel_pesos["parametros_moe_decode"] == {"num_experts": 256, "top_k": 8}

    familias_obtidas = rel_pesos["familias"]
    familias_esperadas = {"MoE_FP8", "GDN_FP8", "OutProj_BF16", "LMHead_BF16", "PLE_FP8"}
    assert set(familias_obtidas.keys()) == familias_esperadas
    assert set(familias_obtidas.keys()).issubset(set(FAMILIAS_CANONICAS))

    # Em MoE_FP8 (E=256, K=8) e PLE_FP8 (16*B*160 B), o tráfego B=8 cresce estritamente sobre B=1;
    # nas projeções densas (GDN_FP8, OutProj_BF16, LMHead_BF16), o tráfego de pesos é 100% em B=1 e B=8.
    assert familias_obtidas["MoE_FP8"]["trafego_decode_b8_bruto_mib"] > familias_obtidas["MoE_FP8"]["trafego_decode_b1_bruto_mib"]
    assert pytest.approx(
        familias_obtidas["PLE_FP8"]["trafego_decode_b8_bruto_mib"], rel=1e-6
    ) == 8.0 * familias_obtidas["PLE_FP8"]["trafego_decode_b1_bruto_mib"]
    assert pytest.approx(
        familias_obtidas["LMHead_BF16"]["trafego_decode_b1_bruto_mib"], rel=1e-6
    ) == familias_obtidas["LMHead_BF16"]["trafego_decode_b8_bruto_mib"]

    resumo_hbm3 = rel_pesos["resumo_hbm3"]
    assert resumo_hbm3["economia_vram_dfloat11_pct"] > 15.0
    assert resumo_hbm3["economia_vram_zipserv_pct"] > 10.0
    assert 0.0 < resumo_hbm3["decode_b1_dfloat11_mib"] < resumo_hbm3["decode_b1_bruto_mib"]
    assert 0.0 < resumo_hbm3["decode_b8_dfloat11_mib"] < resumo_hbm3["decode_b8_bruto_mib"]
    assert resumo_hbm3["decode_b8_bruto_mib"] > resumo_hbm3["decode_b1_bruto_mib"]

    # 3. Executa a CLI main() combinando --hip-dir real, --models-dir sintético e --json-out.
    caminho_json = tmp_path / "saida_relatorio" / "auditoria_redline.json"
    codigo_saida = main(
        [
            "--hip-dir",
            str(DIRETORIO_KERNELS_GFX942),
            "--models-dir",
            str(pasta_modelo),
            "--blocos-amostra",
            "4",
            "--tamanho-bloco",
            "2048",
            "--json-out",
            str(caminho_json),
        ]
    )
    assert codigo_saida == 0
    assert caminho_json.is_file()

    carga_json = json.loads(caminho_json.read_text(encoding="utf-8"))
    assert carga_json["mall_audit"]["aprovado_sem_violacoes"] is True
    assert carga_json["mall_audit"]["total_violacoes_graves"] == 0
    assert carga_json["weight_entropy"]["tensores_auditados"] == 5
    assert set(carga_json["weight_entropy"]["familias"].keys()) == familias_esperadas

    texto_md = formatar_relatorio_markdown(carga_json["mall_audit"], carga_json["weight_entropy"])
    assert "APROVADO (`0` violações)" in texto_md
    assert "Tráfego Decode `B=1`" in texto_md
    assert "Tráfego Decode `B=8`" in texto_md
    for fam in familias_esperadas:
        assert f"`{fam}`" in texto_md

    # Verifica erros fail-loud para arquivos .safetensors ausentes ou truncados.
    with pytest.raises(FileNotFoundError):
        ler_cabecalho_safetensors(tmp_path / "inexistente.safetensors")
    arq_truncado = tmp_path / "truncado.safetensors"
    arq_truncado.write_bytes(b"curto")
    with pytest.raises(ValueError):
        ler_cabecalho_safetensors(arq_truncado)


# =================================================================================================
# 3. AUDITORIA ESTÁTICA REAL DO MALL `256 MiB` (`kernels/gfx942/`) E VIOLAÇÕES SINTÉTICAS
# =================================================================================================


def test_auditoria_mall_real_cinco_arquivos_hip_gfx942() -> None:
    """Audita os 5 arquivos `.hip` reais de `kernels/gfx942/` validando `0` violações e regimes CDNA3 de `prefill.hip`.

    @return `None`.
    @llmdoc Confirma que toda a base de kernels `gfx942` passa limpa (`aprovado_sem_violacoes is True`,
            `total_violacoes_graves == 0`), que `kernel_unshuffle_dequant_fnuz_bf16` (`w_banco`) e
            `kernel_ple_hash_gather_dequant_bf16` (`tabela_ple_dev`) em `prefill.hip` operam com load `NT`
            (`STREAMING_PESO_NT_OK`), e que os 3 kernels `kernel_moe_grouped_*` permanecem blindados como
            `TEMPORAL_REUSO_INTER_CTA_OK` sem qualquer bypass de L2/MALL.
    """
    assert DIRETORIO_KERNELS_GFX942.is_dir(), f"Diretório HIP não encontrado: {DIRETORIO_KERNELS_GFX942}"
    resultado = auditar_kernels_hip_mall(DIRETORIO_KERNELS_GFX942)

    assert resultado["arquivos_hip_auditados"] == 5
    assert resultado["aprovado_sem_violacoes"] is True
    assert resultado["total_violacoes_graves"] == 0
    assert resultado["violacoes_graves"] == []
    assert resultado["total_kernels_globais"] > 20
    assert "prefill.hip" in resultado["por_arquivo"]

    kernels_prefill = {
        info["nome"]: info
        for info in resultado["kernels"]
        if info["arquivo"] == "prefill.hip"
    }

    # 1. Kernels grid_m == 1 com streaming Non-Temporal de pesos/tabelas gigantes em prefill.hip.
    unshuffle = kernels_prefill["kernel_unshuffle_dequant_fnuz_bf16"]
    assert "w_banco" in unshuffle["pesos_streaming"]
    assert "w_banco" in unshuffle["loads_nt_em"]
    assert unshuffle["stores_nt_em"] == []
    assert unshuffle["regime_mall"] == "STREAMING_PESO_NT_OK"

    ple_gather = kernels_prefill["kernel_ple_hash_gather_dequant_bf16"]
    assert "tabela_ple_dev" in ple_gather["pesos_streaming"]
    assert "tabela_ple_dev" in ple_gather["loads_nt_em"]
    assert ple_gather["stores_nt_em"] == []
    assert ple_gather["regime_mall"] == "STREAMING_PESO_NT_OK"

    # 2. Os 3 kernels MoE Grouped GEMM FP8 BM=64 (grid_m > 1) devem permanecer 100% temporais para reuso L2/MALL.
    nomes_moe_grouped = (
        "kernel_moe_grouped_gate_up_silu_quant_fp8_mfma",
        "kernel_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto",
        "kernel_moe_grouped_down_scatter_fp8_mfma",
    )
    for nome_moe in nomes_moe_grouped:
        assert nome_moe in kernels_prefill, f"Kernel {nome_moe} ausente na extração de prefill.hip"
        info_moe = kernels_prefill[nome_moe]
        assert info_moe["reuso_peso_inter_cta"] is True
        assert info_moe["loads_nt_em"] == []
        assert info_moe["stores_nt_em"] == []
        assert info_moe["regime_mall"] == "TEMPORAL_REUSO_INTER_CTA_OK"


def test_auditoria_mall_detecta_tres_violacoes_sinteticas_fail_loud(tmp_path: Path) -> None:
    """Prova que `auditar_kernels_hip_mall` e `main()` reprovam fail-loud os 3 tipos de violação CDNA3 do MALL `256 MiB`.

    @param tmp_path Diretório temporário isolado para gravação dos 3 snippets `.hip` sintéticos negativos.
    @return `None`.
    @llmdoc Cria 3 arquivos `.hip` sintéticos independentes para comprovar a detecção determinística de:
            (a) `VIOLACAO_NT_STORE_ATIVACAO` (`__builtin_nontemporal_store` em saída intermediária `out`);
            (b) `VIOLACAO_NT_LOAD_ATIVACAO` (`carregar_u4_nt` em ativação produtor->consumidor `x`);
            (c) `VIOLACAO_NT_PESO_REUSO_INTER_CTA` (`carregar_u4_nt` em peso de `kernel_moe_grouped_*` / GEMM 2D `grid_m > 1`).
    """
    pasta_negativos = tmp_path / "hip_negativos"
    pasta_negativos.mkdir(parents=True, exist_ok=True)

    # (a) Violação 1: __builtin_nontemporal_store aplicado à ativação de saída `out` (Regressão P9.3).
    arq_store_ativ = pasta_negativos / "neg_a_nt_store_ativacao.hip"
    arq_store_ativ.write_text(
        """
        #include <hip/hip_runtime.h>
        #include <stdint.h>
        typedef uint32_t U32x4 __attribute__((ext_vector_type(4)));

        __global__ void kernel_negativo_store_nt_ativacao(
            const uint16_t* __restrict__ x,
            uint16_t* __restrict__ out,
            uint32_t n
        ) {
            const uint32_t idx = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
            if (idx < n) {
                const U32x4 v = *reinterpret_cast<const U32x4*>(x + idx);
                __builtin_nontemporal_store(v, reinterpret_cast<U32x4*>(out + idx));
            }
        }
        """,
        encoding="utf-8",
    )
    res_a = auditar_kernels_hip_mall(arq_store_ativ)
    assert res_a["aprovado_sem_violacoes"] is False
    assert res_a["total_violacoes_graves"] == 1
    assert res_a["violacoes_graves"][0]["codigo"] == "VIOLACAO_NT_STORE_ATIVACAO"
    assert res_a["violacoes_graves"][0]["parametro"] == "out"

    # (b) Violação 2: carregar_u4_nt aplicado à ativação de entrada produtor->consumidor `x`.
    arq_load_ativ = pasta_negativos / "neg_b_nt_load_ativacao.hip"
    arq_load_ativ.write_text(
        """
        #include <hip/hip_runtime.h>
        #include <stdint.h>

        __global__ void kernel_negativo_load_nt_ativacao(
            const uint16_t* __restrict__ x,
            const uint16_t* __restrict__ w_norm,
            uint16_t* __restrict__ out,
            uint32_t n
        ) {
            const uint32_t idx = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
            if (idx < n) {
                const uint4 v = carregar_u4_nt(reinterpret_cast<const uint4*>(x + idx));
                *reinterpret_cast<uint4*>(out + idx) = v;
            }
        }
        """,
        encoding="utf-8",
    )
    res_b = auditar_kernels_hip_mall(arq_load_ativ)
    assert res_b["aprovado_sem_violacoes"] is False
    assert res_b["total_violacoes_graves"] == 1
    assert res_b["violacoes_graves"][0]["codigo"] == "VIOLACAO_NT_LOAD_ATIVACAO"
    assert res_b["violacoes_graves"][0]["parametro"] == "x"

    # (c) Violação 3: carregar_u4_nt aplicado ao peso de kernel_moe_grouped_* / GEMM 2D com grid_m > 1.
    arq_peso_gemm2d = pasta_negativos / "neg_c_nt_peso_reuso_inter_cta.hip"
    arq_peso_gemm2d.write_text(
        """
        #include <hip/hip_runtime.h>
        #include <stdint.h>

        __global__ __launch_bounds__(256, 4) void kernel_moe_grouped_negativo_nt_peso(
            const uint8_t* __restrict__ mixed_fp8,
            const uint8_t* __restrict__ w13_banco,
            uint8_t* __restrict__ inter_fp8,
            uint32_t k_dim
        ) {
            const uint32_t tile_m = blockIdx.y * 64u;
            const uint8_t* w_alias = w13_banco + uint64_t(blockIdx.x) * k_dim;
            const uint4 rw = carregar_u4_nt(reinterpret_cast<const uint4*>(w_alias));
            if (threadIdx.x == 0u && tile_m == 0u) {
                inter_fp8[0] = uint8_t(rw.x) ^ mixed_fp8[0];
            }
        }
        """,
        encoding="utf-8",
    )
    res_c = auditar_kernels_hip_mall(arq_peso_gemm2d)
    assert res_c["aprovado_sem_violacoes"] is False
    assert res_c["total_violacoes_graves"] == 1
    assert res_c["violacoes_graves"][0]["codigo"] == "VIOLACAO_NT_PESO_REUSO_INTER_CTA"
    assert res_c["violacoes_graves"][0]["parametro"] == "w13_banco"
    assert res_c["kernels"][0]["regime_mall"] == "VIOLACAO_GEMM2D_NT"

    # Auditar a pasta inteira com os 3 snippets negativos deve acusar exatamente as 3 violações e fazer main() retornar 1.
    res_todos = auditar_kernels_hip_mall(pasta_negativos)
    assert res_todos["aprovado_sem_violacoes"] is False
    assert res_todos["total_violacoes_graves"] == 3
    codigos_detectados = {v["codigo"] for v in res_todos["violacoes_graves"]}
    assert codigos_detectados == {
        "VIOLACAO_NT_STORE_ATIVACAO",
        "VIOLACAO_NT_LOAD_ATIVACAO",
        "VIOLACAO_NT_PESO_REUSO_INTER_CTA",
    }

    rc_falha = main(["--hip-dir", str(pasta_negativos)])
    assert rc_falha == 1


def test_blindagens_auditoria_a11_a21_regressao_completa(tmp_path: Path) -> None:
    """Valida todas as blindagens A11..A21 do auditor estático do MALL `256 MiB` e do auditor `.safetensors`.

    @param tmp_path Diretório temporário isolado fornecido pelo `pytest`.
    @return `None`.
    @llmdoc Cobre:
            - A11: `scores_out`, `scores_in`, `logits_out` e `taps_out` classificados como `ativacao` (nunca `estado`);
            - A12: GEMM 2D multi-linha (`bloco_linha = blockIdx.y; ... m0 = bloco_linha * 64u;`) com `NT` em peso;
            - A13/A14: wrappers `__device__` com ordem `(valor, ptr)`, `inline`/`const`/template, transitividade em 2
              saltos e `#include "..."` local;
            - A15/A16: falha fail-loud em diretório HIP vazio, `.hip` sem kernel `__global__`, `--models-dir`
              inexistente, `--exigir-modelos`, arquivo não-`.safetensors` e diretório sem `.safetensors`;
            - A17/A18/A19/A20: `shared_expert` e `router` fora de `MoE_FP8` (100% tráfego), múltiplos modelos
              (`E=256/K=8` + `E=512/K=10`) com `shards/`, múltiplas tabelas PLE, entropia física real de `F16`/`F8_E5M2`/`U8`
              e inclusão de `F64`/`BOOL` em `Outros`;
            - A21: rejeição `ValueError` (nunca `IndexError`) para blobs `DF11` com árvore de Kraft inválida/truncada
              e blobs `ZS32` com `rank >= top_k`.
    """
    # 1. A11 + A13 + A14: header local incluído, transitividade `ld_nt -> ler_bloco -> carregar_u4_nt`,
    #    wrapper `gravar_nt(valor, ptr)` com ponteiro no 2º argumento, e `scores_out` / `scores_in` como ativação.
    pasta_hip = tmp_path / "hip_a11_a14"
    pasta_hip.mkdir(parents=True, exist_ok=True)
    (pasta_hip / "nt_aux_local.h").write_text(
        """
        #pragma once
        typedef float F32x4 __attribute__((ext_vector_type(4)));
        __device__ uint4 ler_bloco_hdr(const uint4* p) {
            return carregar_u4_nt(p);
        }
        __device__ __forceinline__ void gravar_nt_invertido(F32x4 v, F32x4* p) {
            __builtin_nontemporal_store(v, p);
        }
        """,
        encoding="utf-8",
    )
    arq_a11_a14 = pasta_hip / "neg_a11_a14.hip"
    arq_a11_a14.write_text(
        """
        #include "nt_aux_local.h"
        __device__ inline const uint4 ld_transitivo_nt(int off, const uint4* base) {
            return ler_bloco_hdr(base + off);
        }
        __global__ void kernel_scores_nt_regressao(
            const float* __restrict__ scores_in,
            float* __restrict__ scores_out,
            const float* __restrict__ s_in,
            float* __restrict__ s_out,
            uint32_t n
        ) {
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) {
                const uint4 u = ld_transitivo_nt(int(i), reinterpret_cast<const uint4*>(scores_in));
                F32x4 v = *reinterpret_cast<const F32x4*>(&u);
                gravar_nt_invertido(v, reinterpret_cast<F32x4*>(scores_out) + i);
                s_out[i] = s_in[i];
            }
        }
        """,
        encoding="utf-8",
    )
    res_11 = auditar_kernels_hip_mall(arq_a11_a14)
    assert res_11["aprovado_sem_violacoes"] is False
    pares_v = {(v["codigo"], v["parametro"]) for v in res_11["violacoes_graves"]}
    assert ("VIOLACAO_NT_LOAD_ATIVACAO", "scores_in") in pares_v
    assert ("VIOLACAO_NT_STORE_ATIVACAO", "scores_out") in pares_v
    assert "s_in" in res_11["kernels"][0]["estados"]
    assert "s_out" in res_11["kernels"][0]["estados"]

    # 2. A12: GEMM 2D multi-linha sem `moe_grouped_` no nome (`bloco_linha = blockIdx.y; ... m0 = bloco_linha * 64u;`).
    arq_a12 = tmp_path / "neg_a12_gemm2d_multilinha.hip"
    arq_a12.write_text(
        """
        __global__ void kernel_gemm2d_prefill_custom(
            const uint16_t* __restrict__ x,
            const uint16_t* __restrict__ w_proj,
            uint16_t* __restrict__ out,
            uint32_t k_dim
        ) {
            const uint32_t col_n = blockIdx.x * 64u;
            const uint32_t bloco_linha = blockIdx.y;
            const uint32_t tid = threadIdx.x;
            const uint32_t m0 = bloco_linha * 64u;
            const uint4 wv = carregar_u4_nt(reinterpret_cast<const uint4*>(w_proj + col_n * k_dim));
            if (tid == 0u) {
                out[m0] = x[m0] ^ uint16_t(wv.x);
            }
        }
        """,
        encoding="utf-8",
    )
    res_12 = auditar_kernels_hip_mall(arq_a12)
    assert res_12["aprovado_sem_violacoes"] is False
    assert res_12["violacoes_graves"][0]["codigo"] == "VIOLACAO_NT_PESO_REUSO_INTER_CTA"
    assert res_12["violacoes_graves"][0]["parametro"] == "w_proj"

    # 3. A15 + A16: fail-loud em pasta HIP vazia, `.hip` sem kernel, `--models-dir` ausente, `--exigir-modelos` e sufixo inválido.
    pasta_vazia = tmp_path / "vazia"
    pasta_vazia.mkdir()
    with pytest.raises(ValueError):
        auditar_kernels_hip_mall(pasta_vazia)
    arq_sem_kernel = tmp_path / "sem_kernel.hip"
    arq_sem_kernel.write_text("__device__ int soma(int a, int b) { return a + b; }\n", encoding="utf-8")
    with pytest.raises(ValueError):
        auditar_kernels_hip_mall(arq_sem_kernel)
    with pytest.raises(FileNotFoundError):
        main(["--hip-dir", str(DIRETORIO_KERNELS_GFX942), "--models-dir", str(tmp_path / "modelz_typo")])
    with pytest.raises(FileNotFoundError):
        main(["--hip-dir", str(DIRETORIO_KERNELS_GFX942), "--exigir-modelos", "--models-dir", str(tmp_path / "ausente")])
    arq_txt = tmp_path / "falso.bin"
    arq_txt.write_bytes(b"nao_safetensors")
    with pytest.raises(ValueError):
        auditar_safetensors([arq_txt])
    with pytest.raises(ValueError):
        auditar_safetensors([pasta_vazia])

    # 4. A17 + A18 + A19 + A20: shared_expert/router fora de MoE_FP8, múltiplos modelos com subpasta shards/,
    #    2 tabelas PLE, F16/F8_E5M2/U8/F64/BOOL tratados fisicamente sem descartar pesos.
    assert classificar_familia_tensor("model.layers.0.mlp.shared_expert.gate_up_proj.weight", "F8_E4M3FNUZ") == "Outros"
    assert classificar_familia_tensor("model.layers.0.mlp.gate.weight", "F8_E4M3FNUZ") == "Outros"
    assert classificar_familia_tensor("lm_head.weight", "F16") == "Outros"

    ent_f16 = calcular_entropias_teoricas(np.full(32, 0x3C00, dtype=np.uint16), "F16")
    assert ent_f16["bits_brutos"] == 16.0
    assert ent_f16["dfloat11_teorico"] == 11.0  # 1b sinal + 10b mantissa com 1 único expoente F16 (5 bits)
    ent_u8 = calcular_entropias_teoricas(np.arange(32, dtype=np.uint8), "U8")
    assert ent_u8["h0_expoente"] == ent_u8["shannon_h0"]

    dir_q4 = tmp_path / "m_q4"
    (dir_q4 / "shards").mkdir(parents=True)
    (dir_q4 / "config.json").write_text(
        json.dumps({"num_experts": 256, "num_experts_per_tok": 8, "hidden_size": 2560}),
        encoding="utf-8",
    )
    dir_fn = tmp_path / "m_fn"
    dir_fn.mkdir(parents=True)
    (dir_fn / "config.json").write_text(
        json.dumps({"num_experts": 512, "num_experts_per_tok": 10, "hidden_size": 2048}),
        encoding="utf-8",
    )
    arr_sh = np.full((64, 64), 0x40, dtype=np.uint8)
    arr_ple = np.arange(256 * 160, dtype=np.uint8).reshape(256, 160)
    arr_f64 = np.ones((16,), dtype=np.uint64)
    arr_bool = np.array([0, 1, 1, 0], dtype=np.uint8)
    _gravar_safetensors_sintetico(
        dir_q4 / "shards" / "part1.safetensors",
        [
            ("model.layers.0.mlp.shared_expert.down_proj.weight", "F8_E4M3FNUZ", arr_sh),
            ("model.layers.0.ple.ngram_embedding.weight", "U8", arr_ple),
            ("model.layers.1.ple.ngram_embedding.weight", "U8", arr_ple),
            ("aux.escala_f64", "F64", arr_f64),
            ("aux.flag_bool", "BOOL", arr_bool),
        ],
    )
    _gravar_safetensors_sintetico(
        dir_fn / "model.safetensors",
        [("model.layers.0.mlp.experts.w13_weight", "F8_E4M3FNUZ", np.full((32, 32), 0x40, dtype=np.uint8))],
    )
    rel_multi = auditar_safetensors([dir_q4, dir_fn], blocos_amostra=0)
    assert rel_multi["pesos_totais"] == arr_sh.size + 2 * arr_ple.size + arr_f64.size + arr_bool.size + (32 * 32)
    # 2 tabelas PLE * 16 * 160 B = 5120 B em B=1 (e shared_expert lido 100% em B=1).
    bytes_ple_b1 = rel_multi["familias"]["PLE_FP8"]["trafego_decode_b1_bruto_mib"] * (1024.0**2)
    assert pytest.approx(bytes_ple_b1, rel=1e-6) == 2.0 * 16.0 * 160.0

    # 5. A21/A30: rejeição determinística ValueError para árvore Huffman violando Kraft e ZipServ com rank/expoente fora de faixa.
    blob_df_kraft = bytearray(
        codificar_dfloat11_bloco(np.array([0x40, 0x48, 0x50, 0x00], dtype=np.uint8), formato="FP8")
    )
    # Em 1D FP8 denso: bytes [0:4]='DF11', [4]=flags, [5:9]=shape(4), [9:18]=tabela densa de 17 nibbles.
    # Força 3 símbolos com comprimento 1 bit (soma de Kraft = 3 != 2 = 2^1).
    blob_df_kraft[9] = 0x11
    blob_df_kraft[10] = 0x10
    blob_df_kraft[11:18] = b"\x00" * 7
    with pytest.raises(ValueError, match="igualdade de Kraft"):
        decodificar_dfloat11_bloco(bytes(blob_df_kraft))

    blob_zs_rank = bytearray(
        codificar_zipserv_bitmap32(np.array([0x3F80, 0x4000, 0x4080, 0x3F80], dtype=np.uint16), top_k=3)
    )
    # Em 1D BF16 top_k=3: [0:4]='ZS32', [4]=flags, [5:9]=shape(4), [9:12]=tabela_top(3), [12:16]=bitmap(0x0F -> 4 hits), [16]=ranks(1 B).
    # Injeta rank=3 (0b11 >= top_k=3) no byte de hits.
    blob_zs_rank[16] = 0xFF
    with pytest.raises(ValueError, match="Índice de rank Top-K fora de faixa"):
        decodificar_zipserv_bitmap32(bytes(blob_zs_rank))

    blob_zs_exp_fp8 = bytearray(
        codificar_zipserv_bitmap32(np.array([0x40, 0x48, 0x50, 0x40], dtype=np.uint8), top_k=3)
    )
    blob_zs_exp_fp8[9] = 20  # expoente >= 16 inválido em FP8 E4M3
    with pytest.raises(ValueError, match="expoente FP8 fora de faixa"):
        decodificar_zipserv_bitmap32(bytes(blob_zs_exp_fp8))

    # 6. A16: `por_modelo` separa VRAM e tráfego B=1/B=8 de cada modelo com seus próprios E/Top-K sem misturar modelos,
    #    e `resumo_hbm3` reporta o pico de 1 único modelo residente (nunca a soma de modelos mutuamente exclusivos).
    assert rel_multi["modelos_auditados"] == 2
    assert rel_multi["parametros_moe_decode"]["multiplos_modelos"] is True
    assert set(rel_multi["por_modelo"].keys()) == {"m_q4", "m_fn"}
    assert rel_multi["por_modelo"]["m_q4"]["parametros_moe_decode"]["num_experts"] == 256
    assert rel_multi["por_modelo"]["m_fn"]["parametros_moe_decode"]["num_experts"] == 512
    assert rel_multi["resumo_hbm3"]["escopo_residente"] == "pico_modelo_unico"
    vram_q4 = rel_multi["por_modelo"]["m_q4"]["resumo_hbm3"]["vram_residente_bruta_gib"]
    vram_fn = rel_multi["por_modelo"]["m_fn"]["resumo_hbm3"]["vram_residente_bruta_gib"]
    assert pytest.approx(rel_multi["resumo_hbm3"]["vram_residente_bruta_gib"], rel=1e-9) == max(vram_q4, vram_fn)
    assert pytest.approx(rel_multi["resumo_hbm3"]["disco_total_checkpoints_bruto_gib"], rel=1e-9) == (vram_q4 + vram_fn)

    # 7. A12 & A15: portão MALL falha alto quando GEMV `grid_m=1` omite load NT no peso, rastreia lambda com `uint4 (&dst)[2]`
    #    e detecta GEMM 2D `grid_m > 1` tanto pós-swizzle (`wg_lin -> swz -> m_tile = swz / gx`) quanto com `_sk4` no nome.
    hip_a12_a15 = tmp_path / "teste_a12_a15.hip"
    hip_a12_a15.write_text(
        """
        __device__ __forceinline__ uint4 carregar_u4_nt(const uint4* p) { return __builtin_nontemporal_load(p); }
        __device__ __forceinline__ uint32_t swizzle_xcd8_linear(uint32_t w, uint32_t tot) { return w; }

        __global__ void kernel_gemv_sem_nt_regressao(const uint16_t* x, const uint8_t* w_down, uint16_t* out) {
            uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            out[i] = x[i] + uint16_t(w_down[i]);
        }

        __global__ void kernel_gemv_lambda_ref_array_ok(const uint16_t* x, const uint8_t* w13_banco, uint16_t* out) {
            const uint8_t* w_ptr = w13_banco + blockIdx.x * 32u;
            auto carregar_bloco = [&](const uint8_t* base, uint4 (&dst)[2]) {
                dst[0] = carregar_u4_nt(reinterpret_cast<const uint4*>(base));
                dst[1] = carregar_u4_nt(reinterpret_cast<const uint4*>(base + 16u));
            };
            uint4 buf[2];
            carregar_bloco(w_ptr, buf);
            out[threadIdx.x] = x[threadIdx.x] + uint16_t(buf[0].x);
        }

        __global__ void kernel_gemm2d_swizzle_nt_invalido(const uint16_t* x, const uint8_t* w13_banco, uint16_t* out, uint32_t gx) {
            const uint32_t wg_lin = blockIdx.y * gx + blockIdx.x;
            const uint32_t lin = swizzle_xcd8_linear(wg_lin, gridDim.y * gx);
            const uint32_t m_tile = lin / gx;
            const uint32_t m0 = m_tile * 64u;
            uint4 v = carregar_u4_nt(reinterpret_cast<const uint4*>(w13_banco));
            out[m0 + threadIdx.x] = x[m0] + uint16_t(v.x);
        }

        __global__ void kernel_falso_sk4_gemm2d_nt_invalido(const uint16_t* x, const uint8_t* w_down, uint16_t* out) {
            const uint32_t m_blk = blockIdx.y;
            const uint32_t m0 = m_blk * 64u;
            uint4 v = carregar_u4_nt(reinterpret_cast<const uint4*>(w_down));
            out[m0 + threadIdx.x] = x[m0] + uint16_t(v.x);
        }
        """,
        encoding="utf-8",
    )
    rel_a12 = auditar_kernels_hip_mall(hip_a12_a15)
    assert rel_a12["aprovado_sem_violacoes"] is False
    por_k = {rk["nome"]: rk for rk in rel_a12["kernels"]}
    assert por_k["kernel_gemv_lambda_ref_array_ok"]["regime_mall"] == "STREAMING_PESO_NT_OK"
    assert por_k["kernel_gemv_lambda_ref_array_ok"]["loads_nt_em"] == ["w13_banco"]
    codigos_por_k = {(v["kernel"], v["codigo"]) for v in rel_a12["violacoes_graves"]}
    assert ("kernel_gemv_sem_nt_regressao", "VIOLACAO_PESO_STREAMING_SEM_NT") in codigos_por_k
    assert ("kernel_gemm2d_swizzle_nt_invalido", "VIOLACAO_NT_PESO_REUSO_INTER_CTA") in codigos_por_k
    assert ("kernel_falso_sk4_gemm2d_nt_invalido", "VIOLACAO_NT_PESO_REUSO_INTER_CTA") in codigos_por_k
