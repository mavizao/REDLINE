"""Testes de `redline.tools.mall_audit`, a auditoria estática da política Non-Temporal dos kernels HIP.

Cobre:
1. os 5 arquivos `.hip` de `kernels/gfx942/` sem violações, com os regimes esperados em `prefill.hip`;
2. as violações `VIOLACAO_NT_STORE_ATIVACAO`, `VIOLACAO_NT_LOAD_ATIVACAO`, `VIOLACAO_NT_PESO_REUSO_INTER_CTA` e
   `VIOLACAO_PESO_STREAMING_SEM_NT` em trechos sintéticos;
3. os erros para pasta vazia e `.hip` sem kernel.

@package tests.test_mall_audit
@llmdoc Determinísticos, sem `torch` e sem GPU.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from redline.tools.mall_audit import auditar_kernels_hip_mall, main

DIRETORIO_KERNELS_GFX942 = Path(__file__).resolve().parents[1] / "kernels" / "gfx942"
DIRETORIO_KERNELS_GFX950 = Path(__file__).resolve().parents[1] / "kernels" / "gfx950"


def test_auditoria_mall_real_cinco_arquivos_hip_gfx942() -> None:
    """Audita os 5 arquivos `.hip` reais de `kernels/gfx942/` validando `0` violações e regimes CDNA3 de `prefill.hip`.

    @return `None`.
    @llmdoc Confirma que toda a base de kernels `gfx942` passa limpa (`aprovado_sem_violacoes is True`,
            `total_violacoes_graves == 0`), que `kernel_unshuffle_dequant_fnuz_bf16` (`w_banco`) e
            `kernel_ple_hash_gather_dequant_bf16` (`tabela_ple_dev`) em `prefill.hip` operam com load `NT`
            (`STREAMING_PESO_NT_OK`), e que os 3 kernels `kernel_moe_grouped_*` permanecem blindados como
            `TEMPORAL_REUSO_INTER_CTA_OK` sem qualquer bypass de L2/MALL.
    """
    assert DIRETORIO_KERNELS_GFX942.is_dir(), f"HIP directory not found: {DIRETORIO_KERNELS_GFX942}"
    resultado = auditar_kernels_hip_mall(DIRETORIO_KERNELS_GFX942)

    assert resultado["audited_hip_files"] == 5
    assert resultado["passed_without_violations"] is True
    assert resultado["total_severe_violations"] == 0
    assert resultado["severe_violations"] == []
    assert resultado["total_global_kernels"] > 20
    assert "prefill.hip" in resultado["per_file"]

    kernels_prefill = {
        info["name"]: info
        for info in resultado["kernels"]
        if info["file"] == "prefill.hip"
    }

    # 1. Kernels grid_m == 1 com streaming Non-Temporal de pesos/tabelas gigantes em prefill.hip.
    unshuffle = kernels_prefill["kernel_unshuffle_dequant_fnuz_bf16"]
    assert "w_banco" in unshuffle["streaming_weights"]
    assert "w_banco" in unshuffle["loads_nt_in"]
    assert unshuffle["stores_nt_in"] == []
    assert unshuffle["mall_regime"] == "STREAMING_PESO_NT_OK"

    ple_gather = kernels_prefill["kernel_ple_hash_gather_dequant_bf16"]
    assert "tabela_ple_dev" in ple_gather["streaming_weights"]
    assert "tabela_ple_dev" in ple_gather["loads_nt_in"]
    assert ple_gather["stores_nt_in"] == []
    assert ple_gather["mall_regime"] == "STREAMING_PESO_NT_OK"

    # 2. Os 3 kernels MoE Grouped GEMM FP8 BM=64 (grid_m > 1) devem permanecer 100% temporais para reuso L2/MALL.
    nomes_moe_grouped = (
        "kernel_moe_grouped_gate_up_silu_quant_fp8_mfma",
        "kernel_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto",
        "kernel_moe_grouped_down_scatter_fp8_mfma",
    )
    for nome_moe in nomes_moe_grouped:
        assert nome_moe in kernels_prefill, f"Kernel {nome_moe} missing in the prefill.hip extraction"
        info_moe = kernels_prefill[nome_moe]
        assert info_moe["inter_cta_weight_reuse"] is True
        assert info_moe["loads_nt_in"] == []
        assert info_moe["stores_nt_in"] == []
        assert info_moe["mall_regime"] == "TEMPORAL_REUSO_INTER_CTA_OK"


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
    assert res_a["passed_without_violations"] is False
    assert res_a["total_severe_violations"] == 1
    assert res_a["severe_violations"][0]["code"] == "VIOLACAO_NT_STORE_ATIVACAO"
    assert res_a["severe_violations"][0]["parameter"] == "out"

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
    assert res_b["passed_without_violations"] is False
    assert res_b["total_severe_violations"] == 1
    assert res_b["severe_violations"][0]["code"] == "VIOLACAO_NT_LOAD_ATIVACAO"
    assert res_b["severe_violations"][0]["parameter"] == "x"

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
    assert res_c["passed_without_violations"] is False
    assert res_c["total_severe_violations"] == 1
    assert res_c["severe_violations"][0]["code"] == "VIOLACAO_NT_PESO_REUSO_INTER_CTA"
    assert res_c["severe_violations"][0]["parameter"] == "w13_banco"
    assert res_c["kernels"][0]["mall_regime"] == "VIOLACAO_GEMM2D_NT"

    # Auditar a pasta inteira com os 3 snippets negativos deve acusar exatamente as 3 violações e fazer main() retornar 1.
    res_todos = auditar_kernels_hip_mall(pasta_negativos)
    assert res_todos["passed_without_violations"] is False
    assert res_todos["total_severe_violations"] == 3
    codigos_detectados = {v["code"] for v in res_todos["severe_violations"]}
    assert codigos_detectados == {
        "VIOLACAO_NT_STORE_ATIVACAO",
        "VIOLACAO_NT_LOAD_ATIVACAO",
        "VIOLACAO_NT_PESO_REUSO_INTER_CTA",
    }

    rc_falha = main(["--hip-dir", str(pasta_negativos)])
    assert rc_falha == 1


def test_blindagens_auditoria_a11_a15_regressao(tmp_path: Path) -> None:
    """Valida os casos que já escaparam do auditor.

    @param tmp_path Diretório temporário isolado fornecido pelo `pytest`.
    @return `None`.
    @llmdoc Cobre:
            - A11: `scores_out` e `scores_in` classificados como `ativacao` (nunca `estado`);
            - A12: GEMM 2D multi-linha (`bloco_linha = blockIdx.y; ... m0 = bloco_linha * 64u;`) com `NT` em peso;
            - A13/A14: wrappers `__device__` com ordem `(valor, ptr)`, transitividade em 2 saltos e `#include "..."` local;
            - A15: diretório HIP vazio e `.hip` sem kernel `__global__`.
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
    assert res_11["passed_without_violations"] is False
    pares_v = {(v["code"], v["parameter"]) for v in res_11["severe_violations"]}
    assert ("VIOLACAO_NT_LOAD_ATIVACAO", "scores_in") in pares_v
    assert ("VIOLACAO_NT_STORE_ATIVACAO", "scores_out") in pares_v
    assert "s_in" in res_11["kernels"][0]["states"]
    assert "s_out" in res_11["kernels"][0]["states"]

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
    assert res_12["passed_without_violations"] is False
    assert res_12["severe_violations"][0]["code"] == "VIOLACAO_NT_PESO_REUSO_INTER_CTA"
    assert res_12["severe_violations"][0]["parameter"] == "w_proj"

    # 3. A15: pasta HIP vazia e `.hip` sem kernel.
    pasta_vazia = tmp_path / "vazia"
    pasta_vazia.mkdir()
    with pytest.raises(ValueError):
        auditar_kernels_hip_mall(pasta_vazia)
    arq_sem_kernel = tmp_path / "sem_kernel.hip"
    arq_sem_kernel.write_text("__device__ int soma(int a, int b) { return a + b; }\n", encoding="utf-8")
    with pytest.raises(ValueError):
        auditar_kernels_hip_mall(arq_sem_kernel)

    # 4. A12 & A15: portão MALL falha alto quando GEMV `grid_m=1` omite load NT no peso, rastreia lambda com `uint4 (&dst)[2]`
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
    assert rel_a12["passed_without_violations"] is False
    por_k = {rk["name"]: rk for rk in rel_a12["kernels"]}
    assert por_k["kernel_gemv_lambda_ref_array_ok"]["mall_regime"] == "STREAMING_PESO_NT_OK"
    assert por_k["kernel_gemv_lambda_ref_array_ok"]["loads_nt_in"] == ["w13_banco"]
    codigos_por_k = {(v["kernel"], v["code"]) for v in rel_a12["severe_violations"]}
    assert ("kernel_gemv_sem_nt_regressao", "VIOLACAO_PESO_STREAMING_SEM_NT") in codigos_por_k
    assert ("kernel_gemm2d_swizzle_nt_invalido", "VIOLACAO_NT_PESO_REUSO_INTER_CTA") in codigos_por_k
    assert ("kernel_falso_sk4_gemm2d_nt_invalido", "VIOLACAO_NT_PESO_REUSO_INTER_CTA") in codigos_por_k

    # 5. Árvore real `kernels/gfx950` (6 arquivos `.hip` + `.cuh` incluídos), CLI padrão (gfx942 + gfx950)
    #    e blindagens fail-loud de `S_snap`, caches quentes (`k_cache`/`v_cache`) e `__global__` malformado.
    assert DIRETORIO_KERNELS_GFX950.is_dir(), f"HIP directory not found: {DIRETORIO_KERNELS_GFX950}"
    res_950 = auditar_kernels_hip_mall(DIRETORIO_KERNELS_GFX950)
    assert res_950["audited_hip_files"] == 6
    assert res_950["passed_without_violations"] is True
    assert res_950["total_severe_violations"] == 0
    por_k_950 = {rk["name"]: rk for rk in res_950["kernels"]}
    assert "S_snap" in por_k_950["kernel_m5_gdp_hh3_spec_strided_fp32"]["stores_nt_in"]
    assert "W_bf16" in por_k_950["kernel_m5_poda2_refinar_eval_cands_bf16"]["loads_nt_in"]
    assert main([]) == 0

    hip_snap_e_cache = tmp_path / "neg_snap_e_cache_quente.hip"
    hip_snap_e_cache.write_text(
        """
        __device__ __forceinline__ uint4 carregar_u4_nt(const uint4* p) { return __builtin_nontemporal_load(p); }
        __global__ void kernel_snap_sem_nt(const float* S_pool, float* S_snap, uint32_t n) {
            uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) S_snap[i] = S_pool[i];
        }
        __global__ void kernel_kv_cache_com_nt(const uint16_t* k_cache, uint16_t* out) {
            uint4 v = carregar_u4_nt(reinterpret_cast<const uint4*>(k_cache));
            out[threadIdx.x] = uint16_t(v.x);
        }
        """,
        encoding="utf-8",
    )
    res_snap = auditar_kernels_hip_mall(hip_snap_e_cache)
    assert res_snap["passed_without_violations"] is False
    cods_snap = {(v["kernel"], v["code"], v["parameter"]) for v in res_snap["severe_violations"]}
    assert ("kernel_snap_sem_nt", "VIOLACAO_ESTADO_SNAP_SEM_NT", "S_snap") in cods_snap
    assert ("kernel_kv_cache_com_nt", "VIOLACAO_NT_ESTADO_QUENTE", "k_cache") in cods_snap

    hip_global_invalido = tmp_path / "neg_global_nao_parseado.hip"
    hip_global_invalido.write_text(
        """
        __global__ void kernel_valido(const float* x, float* y) { y[threadIdx.x] = x[threadIdx.x]; }
        __global__ int kernel_retorno_nao_void(float* y) { return int(y != nullptr); }
        """,
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unparsed __global__"):
        auditar_kernels_hip_mall(hip_global_invalido)
