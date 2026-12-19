"""Testes unitários CPU das otimizações Prefill v11/v12 (Wave 3C + Wave 5C ABI v6).

Valida, 100% em CPU (zero GPU):
1. Fusão GEMM `w_down + w_inject` em `_hc_misturar` (`PREFILL_HC_FUNDIR_DOWN_INJECT=1` vs `=0`):
   - Equivalência numérica em CPU (`torch.equal` em BF16 e `torch.allclose` em FP32);
   - Apenas 1 chamada `F.linear` para `w_down + w_inject` (vs 2 no legado), tanto no caminho CPU quanto no HIP;
   - Preservação do caso `w_inject=None` (mixer final).
2. Desacoplamento QSA 2-pass em `_aplicar_bloco_qsa` (`PREFILL_QSA_DESACOPLAR_MALL=1` vs `=0`):
   - Com `=1`, executa todos os sub-blocos de `mk_qsa_indexer_radix_top512` gravando em fatias contíguas
     `top_g_all[q0:q1]` antes de chamar `mk_qsa_atencao_esparsa_prefill_bf16` 1 única vez com `nb == L`;
   - Com `=0`, mantém o laço intercalado legado (1 chamada de atenção por sub-bloco).
3. Fusão zero-copy `qkv + index_qk` em `_aplicar_bloco_qsa` (Wave 5C ABI v6, `PREFILL_QSA_FUNDIR_QKV_IDX`):
   - Padrão OFF (`padrao=False`) preservando orçamento HBM3 e despacho ABI v5;
   - Com `=1` em CPU: paridade bit-exata BF16 de saída + 4 caches KV/raw/comp, 1 GEMM `(13952, 2560)` e
     `torch.cat` chamado apenas 1× em cache entre múltiplos chunks (nunca por chunk);
   - Com `=1` em HIP ABI v6 simulado: chama `mk_qsa_prefill_norm_rope_scatter_strided_bf16` com
     `stride_qkv == stride_idx_qk == 13952` e `idx_qk_ptr == qkv_ptr + 13312 * 2` (100% zero-copy, sem `.contiguous()`),
     e `mk_qsa_prefill_attn_gate_bf16` com `stride_gate == 13952`;
   - Com `=1` em HIP ABI v5 (sem símbolo `strided`): recua com segurança para 2 GEMMs + símbolo ABI v5.
4. Helpers de contiguidade/flags e validação da saída real de `_aplicar_bloco_moe` usando `TOPK_MOE_QWEN38`.

@package tests
@llmdoc Suite 100% CPU para A/B e regressão das Waves 3C e 5C (`redline/engine/prefill.py`).
"""

from __future__ import annotations

import logging
import types
from typing import Any
from unittest import mock

import pytest

from redline.engine import prefill as prefill_mod


class _TensorCudaFalso:
    """Wrapper fino sobre tensor CPU que simula `.is_cuda == True` para testar caminhos HIP em CPU.

    @llmdoc Delega todas as operações PyTorch ao tensor CPU real mantendo `data_ptr()` e geometria exatas,
            sem alocar nem tocar nenhuma GPU.
    """

    def __init__(self, tensor: object) -> None:
        """Inicializa o wrapper preservando o tensor CPU subjacente.

        @param tensor Tensor PyTorch real na CPU.
        @llmdoc Usado apenas em testes unitários CPU que validam despacho de kernels HIP via mocks.
        """
        self._t = tensor

    @property
    def is_cuda(self) -> bool:
        """Retorna `True` para ativar o ramo HIP de `prefill_mi300.py` em testes CPU."""
        return True

    def contiguous(self) -> _TensorCudaFalso:
        """Retorna novo wrapper sobre `.contiguous()` do tensor CPU."""
        return _TensorCudaFalso(self._t.contiguous())

    def to(self, *args: object, **kwargs: object) -> _TensorCudaFalso:
        """Encaminha `.to(...)` ao tensor CPU preservando o wrapper."""
        return _TensorCudaFalso(self._t.to(*args, **kwargs))

    def __getitem__(self, item: object) -> _TensorCudaFalso:
        """Encaminha fatiamento preservando offset real de `data_ptr()` no tensor subjacente."""
        return _TensorCudaFalso(self._t[item])

    def __getattr__(self, nome: str) -> object:
        """Delega atributos (`shape`, `dtype`, `device`, `data_ptr`, `numel`, `is_contiguous`, etc.) ao tensor real."""
        return getattr(self._t, nome)


def test_flag_env_ativa_e_helpers_contiguo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida parsing de flags env A/B e ausência de cópia em `_garantir_contiguo`/`_garantir_bf16_contiguo`.

    @param monkeypatch Fixture pytest para manipular variáveis de ambiente isoladamente.
    @llmdoc Confirma padrão ON, desligamento por `"0"`/`"false"`/`"off"` e retorno sem cópia quando já contíguo.
    """
    torch = pytest.importorskip("torch")

    monkeypatch.delenv("PREFILL_TESTE_FLAG", raising=False)
    assert prefill_mod._flag_env_ativa("PREFILL_TESTE_FLAG", padrao=True) is True
    assert prefill_mod._flag_env_ativa("PREFILL_TESTE_FLAG", padrao=False) is False

    for falso in ("0", "false", "FALSE", "off", "nao", "não", "no"):
        monkeypatch.setenv("PREFILL_TESTE_FLAG", falso)
        assert prefill_mod._flag_env_ativa("PREFILL_TESTE_FLAG", padrao=True) is False

    for verdadeiro in ("1", "true", "on", "sim"):
        monkeypatch.setenv("PREFILL_TESTE_FLAG", verdadeiro)
        assert prefill_mod._flag_env_ativa("PREFILL_TESTE_FLAG", padrao=False) is True

    t_bf = torch.randn((4, 8), dtype=torch.bfloat16)
    assert prefill_mod._garantir_contiguo(t_bf) is t_bf
    assert prefill_mod._garantir_bf16_contiguo(torch, t_bf) is t_bf

    t_transp = t_bf.t()
    assert not t_transp.is_contiguous()
    t_c = prefill_mod._garantir_contiguo(t_transp)
    assert t_c.is_contiguous() and torch.equal(t_c, t_transp)

    t_f32 = torch.randn((4, 8), dtype=torch.float32)
    t_conv = prefill_mod._garantir_bf16_contiguo(torch, t_f32)
    assert t_conv.dtype == torch.bfloat16 and t_conv.is_contiguous()


@pytest.mark.parametrize("dtype_nome", ["bfloat16", "float32"])
def test_hc_misturar_fusao_down_inject_paridade_e_contagem_cpu(
    dtype_nome: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Valida paridade exata e redução de chamadas `F.linear` em `_hc_misturar` (CPU BF16 e FP32).

    @param dtype_nome Dtype testado (`"bfloat16"` ou `"float32"`).
    @param monkeypatch Fixture pytest para controlar `PREFILL_HC_FUNDIR_DOWN_INJECT` e espionar `F.linear`.
    @llmdoc Garante que `PREFILL_HC_FUNDIR_DOWN_INJECT=1` produz a mesma saída que `=0`, executa apenas
            1 `F.linear` para `w_down + w_inject` (2 no total com `w_up`, vs 3 no legado) e preserva `w_inject=None`.
    """
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(prefill_mod, "_obter_lib_prefill_hip", lambda *a, **kw: None)

    torch.manual_seed(42)
    dt = getattr(torch, dtype_nome)
    L = 6
    hc_dim = prefill_mod.HC_RAMOS * prefill_mod.OCULTO_QWEN38
    x = torch.randn((L, hc_dim), dtype=dt) * 0.1
    w_norm = torch.randn((hc_dim,), dtype=dt) * 0.05
    w_down = torch.randn((320, hc_dim), dtype=dt) * 0.02
    w_up = torch.randn((hc_dim, 320), dtype=dt) * 0.02
    w_inject = torch.randn((4, hc_dim), dtype=dt) * 0.02

    # Em BF16 executa 100% sem mock; em FP32 preserva saída FP32 da norma para exercitar `F.linear` em FP32 puro.
    if dt == torch.float32:
        def _gemma_f32(_torch: object, inp: object, peso: object, eps: float = 1e-6) -> object:
            xf = inp.float()
            inv = _torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
            return (xf * inv) * (1.0 + peso.float())

        monkeypatch.setattr(prefill_mod, "_gemma_rmsnorm", _gemma_f32)
        # Mantém `silu_down` no mesmo dtype de `w_up` (FP32) na via FP32 de teste.
        monkeypatch.setattr(
            torch.Tensor,
            "to",
            lambda self, *a, _orig=torch.Tensor.to, **kw: (
                _orig(self, *a, **{**kw, "dtype": torch.float32})
                if kw.get("dtype") == torch.bfloat16
                else _orig(self, *a, **kw)
            ),
        )
    w_down_in, w_up_in, w_inject_in = w_down, w_up, w_inject

    linear_orig = torch.nn.functional.linear
    shapes_fundido: list[tuple[int, int]] = []
    shapes_legado: list[tuple[int, int]] = []

    def _linear_espiao(dest: list[tuple[int, int]]):
        def _fn(inp: object, peso: object, bias: object = None) -> object:
            dest.append(tuple(int(d) for d in peso.shape))
            return linear_orig(inp, peso, bias)

        return _fn

    monkeypatch.setenv("PREFILL_HC_FUNDIR_DOWN_INJECT", "1")
    with mock.patch.object(torch.nn.functional, "linear", side_effect=_linear_espiao(shapes_fundido)):
        mixed_1, raw_1 = prefill_mod._hc_misturar(torch, x, w_norm, w_down_in, w_up_in, w_inject_in)

    monkeypatch.setenv("PREFILL_HC_FUNDIR_DOWN_INJECT", "0")
    with mock.patch.object(torch.nn.functional, "linear", side_effect=_linear_espiao(shapes_legado)):
        mixed_0, raw_0 = prefill_mod._hc_misturar(torch, x, w_norm, w_down_in, w_up_in, w_inject_in)

    assert shapes_fundido == [(324, hc_dim), (hc_dim, 320)]
    assert shapes_legado == [(320, hc_dim), (4, hc_dim), (hc_dim, 320)]
    assert raw_1 is not None and raw_0 is not None
    assert raw_1.is_contiguous()
    if dt == torch.bfloat16:
        assert torch.equal(mixed_1, mixed_0)
        assert torch.equal(raw_1, raw_0)
    else:
        assert torch.allclose(mixed_1, mixed_0, atol=1e-5, rtol=1e-5)
        assert torch.allclose(raw_1, raw_0, atol=1e-5, rtol=1e-5)

    # Caso w_inject=None (mixer final): não tenta concatenar nem retorna raw_inject.
    monkeypatch.setenv("PREFILL_HC_FUNDIR_DOWN_INJECT", "1")
    shapes_sem_inj: list[tuple[int, int]] = []
    with mock.patch.object(torch.nn.functional, "linear", side_effect=_linear_espiao(shapes_sem_inj)):
        mixed_fim, raw_fim = prefill_mod._hc_misturar(torch, x, w_norm, w_down_in, w_up_in, None)
    assert raw_fim is None
    assert mixed_fim.shape == (L, prefill_mod.OCULTO_QWEN38)
    assert shapes_sem_inj == [(320, hc_dim), (hc_dim, 320)]


def test_hc_misturar_fusao_down_inject_caminho_hip_simulado(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida que o caminho HIP de `_hc_misturar` funde `w_down + w_inject` em 1 `F.linear` e preserva `silu_div4`.

    @param monkeypatch Fixture pytest para simular stream/kernels HIP em CPU sem tocar GPU.
    @llmdoc Garante que `mk_hc_silu_div4_inplace_bf16` recebe exatamente `L * 320` elementos (não `L * 324`)
            e que `PREFILL_HC_FUNDIR_DOWN_INJECT=0` restaura o caminho legado de 3 GEMMs.
    """
    torch = pytest.importorskip("torch")
    torch.manual_seed(11)
    L = 4
    hc_dim = prefill_mod.HC_RAMOS * prefill_mod.OCULTO_QWEN38
    x_cpu = torch.randn((L, hc_dim), dtype=torch.bfloat16) * 0.1
    w_norm = torch.randn((hc_dim,), dtype=torch.bfloat16) * 0.05
    w_down = torch.randn((320, hc_dim), dtype=torch.bfloat16) * 0.02
    w_up = torch.randn((hc_dim, 320), dtype=torch.bfloat16) * 0.02
    w_inject = torch.randn((4, hc_dim), dtype=torch.bfloat16) * 0.02

    registro_hip: list[tuple[str, tuple[object, ...]]] = []
    lib_falsa = types.SimpleNamespace(
        mk_hc_norm_bf16=lambda *args: (registro_hip.append(("norm", args)), 0)[1],
        mk_hc_silu_div4_inplace_bf16=lambda *args: (registro_hip.append(("silu_div4", args)), 0)[1],
        mk_hc_mix_bf16=lambda *args: (registro_hip.append(("mix", args)), 0)[1],
    )
    monkeypatch.setattr(prefill_mod, "_obter_lib_prefill_hip", lambda *a, **kw: lib_falsa)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda: types.SimpleNamespace(cuda_stream=0x1234),
    )

    linear_orig = torch.nn.functional.linear
    empty_like_orig = torch.empty_like

    def _empty_like_fake(t: object, *args: object, **kwargs: object) -> object:
        base = t._t if isinstance(t, _TensorCudaFalso) else t
        return empty_like_orig(base, *args, **kwargs)

    shapes_1: list[tuple[int, int]] = []
    monkeypatch.setenv("PREFILL_HC_FUNDIR_DOWN_INJECT", "1")
    with (
        mock.patch.object(torch, "empty_like", side_effect=_empty_like_fake),
        mock.patch.object(
            torch.nn.functional,
            "linear",
            side_effect=lambda inp, w, b=None: (shapes_1.append(tuple(int(d) for d in w.shape)), linear_orig(inp, w, b))[1],
        ),
    ):
        mixed_1, raw_1 = prefill_mod._hc_misturar(
            torch, _TensorCudaFalso(x_cpu), w_norm, w_down, w_up, w_inject
        )

    assert shapes_1 == [(324, hc_dim), (hc_dim, 320)]
    assert mixed_1.shape == (L, prefill_mod.OCULTO_QWEN38)
    assert raw_1 is not None and raw_1.shape == (L, 4) and raw_1.is_contiguous()
    chamadas_silu = [args for nome, args in registro_hip if nome == "silu_div4"]
    assert len(chamadas_silu) == 1
    assert chamadas_silu[0][1] == L * 320  # Apenas colunas de `down`, nunca `raw_inject`!

    registro_hip.clear()
    shapes_0: list[tuple[int, int]] = []
    monkeypatch.setenv("PREFILL_HC_FUNDIR_DOWN_INJECT", "0")
    with (
        mock.patch.object(torch, "empty_like", side_effect=_empty_like_fake),
        mock.patch.object(
            torch.nn.functional,
            "linear",
            side_effect=lambda inp, w, b=None: (shapes_0.append(tuple(int(d) for d in w.shape)), linear_orig(inp, w, b))[1],
        ),
    ):
        _, raw_0 = prefill_mod._hc_misturar(
            torch, _TensorCudaFalso(x_cpu), w_norm, w_down, w_up, w_inject
        )

    assert shapes_0 == [(320, hc_dim), (hc_dim, 320), (4, hc_dim)]
    assert raw_0 is not None and raw_0.shape == (L, 4)


def test_qsa_desacoplamento_mall_2pass_e_legado_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida que `PREFILL_QSA_DESACOPLAR_MALL=1` desacopla QSA em 2 passadas (1 lançamento de atenção com `nb=L`).

    @param monkeypatch Fixture pytest para simular os kernels HIP em CPU na geometria real de 128k (`sub_q=1024`).
    @llmdoc Usa geometria `fim_pos=131072` (`n_comp_total=32768`, `sub_q=1024`) com `L=2560` (3 sub-blocos:
            `1024`, `1024`, `512`) e páginas físicas compartilhadas (memória CPU mínima). Confirma:
            - Modo `=1`: sequência `["idx", "idx", "idx", "attn"]`, ponteiros `top_g_all[q0:q1]` exatamente
              alinhados ao buffer único `top_g_all` e 1 única chamada `mk_qsa_atencao_esparsa_prefill_bf16` com `nb=2560`;
            - Modo `=0`: sequência intercalada legada `["idx", "attn", "idx", "attn", "idx", "attn"]`.
    """
    torch = pytest.importorskip("torch")

    L = 2560
    fim_pos = 131072
    inicio_pos = fim_pos - L
    n_comp_total = fim_pos // prefill_mod.RATIO_QSA  # 32768 -> sub_q = 1024 (3 sub-blocos: 1024, 1024, 512)
    k_top = prefill_mod.BUDGET_QSA_GRUPOS  # 512
    n_pags_uso = (fim_pos + prefill_mod.PAGINA_QSA - 1) // prefill_mod.PAGINA_QSA
    p = "model.layers.3.self_attn"

    pesos = {
        f"{p}.qkv_proj.weight": torch.zeros((13312, 2560), dtype=torch.bfloat16),
        f"{p}.q_norm.weight": torch.zeros((256,), dtype=torch.bfloat16),
        f"{p}.k_norm.weight": torch.zeros((256,), dtype=torch.bfloat16),
        f"{p}.o_proj.weight": torch.zeros((2560, 6144), dtype=torch.bfloat16),
        f"{p}.indexer.index_qk_proj.weight": torch.zeros((640, 2560), dtype=torch.bfloat16),
        f"{p}.indexer.q_layernorm.weight": torch.zeros((128,), dtype=torch.bfloat16),
        f"{p}.indexer.k_layernorm.weight": torch.zeros((128,), dtype=torch.bfloat16),
    }
    # Todas as páginas lógicas apontam para a página física 0 (mantém RAM de teste < 150 MiB).
    buffers = {
        f"{p}.k_cache": torch.zeros((1, 16, 2, 256), dtype=torch.bfloat16),
        f"{p}.v_cache": torch.zeros((1, 16, 2, 256), dtype=torch.bfloat16),
        f"{p}.raw_key_cache": torch.zeros((1, 16, 128), dtype=torch.bfloat16),
        f"{p}.compressed_key_cache": torch.zeros((1, 4, 128), dtype=torch.bfloat16),
    }
    paginas_slot = torch.zeros((n_pags_uso,), dtype=torch.int64)
    cos_cache = torch.ones((fim_pos + 16, 32), dtype=torch.bfloat16)
    sin_cache = torch.zeros((fim_pos + 16, 32), dtype=torch.bfloat16)
    mixed_cpu = torch.zeros((L, 2560), dtype=torch.bfloat16)

    def _rodar_modo(valor_env: str) -> tuple[list[str], list[dict[str, int]], list[dict[str, int]]]:
        ordem: list[str] = []
        chamadas_idx: list[dict[str, int]] = []
        chamadas_attn: list[dict[str, int]] = []

        def _mock_pre(*args: object) -> int:
            return 0

        def _mock_pool(*args: object) -> int:
            return 0

        def _mock_idx(
            iq_ptr: int,
            comp_ptr: int,
            scores_ptr: int,
            top_g_ptr: int,
            nb: int,
            pos0: int,
            n_comp: int,
            kt: int,
            stream: int,
        ) -> int:
            ordem.append("idx")
            chamadas_idx.append(
                {
                    "iq_ptr": int(iq_ptr),
                    "comp_ptr": int(comp_ptr),
                    "scores_ptr": int(scores_ptr),
                    "top_g_ptr": int(top_g_ptr),
                    "nb": int(nb),
                    "pos0": int(pos0),
                    "n_comp": int(n_comp),
                    "k_top": int(kt),
                }
            )
            return 0

        def _mock_attn(
            q_ptr: int,
            k_ptr: int,
            v_ptr: int,
            pag_ptr: int,
            top_g_ptr: int,
            out_ptr: int,
            nb: int,
            pos0: int,
            fpos: int,
            kt: int,
            hq: int,
            pbase: int,
            stream: int,
        ) -> int:
            ordem.append("attn")
            chamadas_attn.append(
                {
                    "q_ptr": int(q_ptr),
                    "top_g_ptr": int(top_g_ptr),
                    "out_ptr": int(out_ptr),
                    "nb": int(nb),
                    "pos0": int(pos0),
                    "fim_pos": int(fpos),
                    "k_top": int(kt),
                    "hq": int(hq),
                }
            )
            return 0

        def _mock_gate(*args: object) -> int:
            return 0

        lib_falsa = types.SimpleNamespace(
            mk_qsa_prefill_norm_rope_scatter_bf16=_mock_pre,
            mk_qsa_prefill_pool_comp_bf16=_mock_pool,
            mk_qsa_indexer_radix_top512=_mock_idx,
            mk_qsa_atencao_esparsa_prefill_bf16=_mock_attn,
            mk_qsa_prefill_attn_gate_bf16=_mock_gate,
        )

        # Mock de `torch.empty` para marcar apenas `q_rope` e `attn_out` como `is_cuda=True` no teste CPU,
        # preservando ponteiros/fatias reais de `top_g_all` e `scores_scratch`.
        empty_orig = torch.empty

        def _empty_mock(shape: tuple[int, ...], *args: object, **kwargs: object) -> object:
            t = empty_orig(shape, *args, **kwargs)
            if tuple(shape) == (L, 24, 256):
                return _TensorCudaFalso(t)
            return t

        def _linear_rapido(inp: object, peso: object, bias: object = None) -> object:
            return empty_orig((int(inp.shape[0]), int(peso.shape[0])), dtype=torch.bfloat16)

        monkeypatch.setenv("PREFILL_QSA_DESACOPLAR_MALL", valor_env)
        monkeypatch.setattr(prefill_mod, "_obter_lib_prefill_hip", lambda *a, **kw: lib_falsa)
        monkeypatch.setattr(
            torch.cuda,
            "current_stream",
            lambda: types.SimpleNamespace(cuda_stream=0x5678),
        )
        with (
            mock.patch.object(torch, "empty", side_effect=_empty_mock),
            mock.patch.object(torch.nn.functional, "linear", side_effect=_linear_rapido),
        ):
            saida = prefill_mod._aplicar_bloco_qsa(
                torch,
                _TensorCudaFalso(mixed_cpu),
                prefixo_camada=p,
                inicio_pos=inicio_pos,
                pagina_base=0,
                pesos_gpu=pesos,
                buffers_gpu=buffers,
                cos_cache=cos_cache,
                sin_cache=sin_cache,
                paginas_slot=paginas_slot,
            )
        assert saida.shape == (L, 2560)
        return ordem, chamadas_idx, chamadas_attn

    # 1. Desacoplamento MALL ligado (padrão): Passada 1 completa -> Passada 2 em 1 único lançamento (nb == L).
    ordem_1, idx_1, attn_1 = _rodar_modo("1")
    assert ordem_1 == ["idx", "idx", "idx", "attn"]
    assert [c["nb"] for c in idx_1] == [1024, 1024, 512]
    assert [c["pos0"] for c in idx_1] == [inicio_pos, inicio_pos + 1024, inicio_pos + 2048]
    assert all(c["n_comp"] == n_comp_total and c["k_top"] == k_top for c in idx_1)
    assert len(attn_1) == 1
    assert attn_1[0]["nb"] == L
    assert attn_1[0]["pos0"] == inicio_pos
    assert attn_1[0]["fim_pos"] == fim_pos
    assert attn_1[0]["k_top"] == k_top
    assert attn_1[0]["hq"] == 24

    # Verifica que `mk_qsa_indexer_radix_top512` gravou diretamente em `top_g_all[q0:q1]`
    # e que `mk_qsa_atencao_esparsa_prefill_bf16` recebeu a base exata `top_g_all.data_ptr()`.
    base_top_g = attn_1[0]["top_g_ptr"]
    stride_linha_bytes = k_top * 8  # int64 = 8 bytes
    assert idx_1[0]["top_g_ptr"] == base_top_g
    assert idx_1[1]["top_g_ptr"] == base_top_g + 1024 * stride_linha_bytes
    assert idx_1[2]["top_g_ptr"] == base_top_g + 2048 * stride_linha_bytes
    # Os 3 sub-blocos reutilizam o mesmo `scores_scratch`.
    assert len({c["scores_ptr"] for c in idx_1}) == 1

    # 2. Modo legado (`PREFILL_QSA_DESACOPLAR_MALL=0`): intercalado 1:1 por sub-bloco.
    ordem_0, idx_0, attn_0 = _rodar_modo("0")
    assert ordem_0 == ["idx", "attn", "idx", "attn", "idx", "attn"]
    assert [c["nb"] for c in idx_0] == [1024, 1024, 512]
    assert [c["nb"] for c in attn_0] == [1024, 1024, 512]
    assert [c["pos0"] for c in attn_0] == [inicio_pos, inicio_pos + 1024, inicio_pos + 2048]


def test_moe_tok_ord_sem_flat_tok_equivalente(monkeypatch: pytest.MonkeyPatch) -> None:
    """Executa `_aplicar_bloco_moe` real em CPU e compara a saída final contra referência por token/expert.

    @llmdoc Exercita `_aplicar_bloco_moe` com pesos sintéticos pequenos (sem GPU) garantindo que a constante
            única `TOPK_MOE_QWEN38` governa `topk`, `tok_ord = ordem_e // TOPK_MOE_QWEN38` e a saída final.
    """
    torch = pytest.importorskip("torch")
    F = torch.nn.functional

    k = prefill_mod.TOPK_MOE_QWEN38
    assert k == 10
    L = 6
    E = 16
    H = 32
    I = 16
    torch.manual_seed(99)

    monkeypatch.setattr(prefill_mod, "EXPERTS_QWEN38", E)
    monkeypatch.setattr(prefill_mod, "OCULTO_QWEN38", H)
    monkeypatch.setattr(prefill_mod, "INTERMEDIARIO_MOE", I)
    monkeypatch.setattr(prefill_mod, "LIMIAR_EXPERT_QUENTE", 4)
    monkeypatch.setattr(prefill_mod, "BLOCO_EXPERTS_BMM", 8)
    monkeypatch.setattr(prefill_mod, "_SCRATCH_W13_BF16", None)
    monkeypatch.setattr(prefill_mod, "_SCRATCH_W2_BF16", None)
    monkeypatch.setattr(prefill_mod, "_obter_lib_prefill_hip", lambda *a, **kw: None)

    w13_ref = torch.randn(E, 2 * I, H, dtype=torch.bfloat16) * 0.1
    w2_ref = torch.randn(E, H, I, dtype=torch.bfloat16) * 0.1

    def _unshuffle_fake(_torch: Any, banco: Any, _escala: Any, e_lote: Any, _scratch: Any) -> Any:
        return banco[e_lote]

    monkeypatch.setattr(prefill_mod, "_unshuffle_dequant_experts", _unshuffle_fake)

    p = "model.layers.0.mlp"
    mixed = torch.randn(L, H, dtype=torch.bfloat16)
    pesos = {
        f"{p}.gate.weight": torch.randn(E + 1, H, dtype=torch.bfloat16) * 0.2,
        f"{p}.shared_expert.gate_up_proj.weight": torch.randn(2 * I, H, dtype=torch.bfloat16) * 0.1,
        f"{p}.shared_expert.down_proj.weight": torch.randn(H, I, dtype=torch.bfloat16) * 0.1,
        f"{p}.experts.w13_weight": w13_ref,
        f"{p}.experts.w13_weight_scale": torch.ones(E, dtype=torch.float32),
        f"{p}.experts.w2_weight": w2_ref,
        f"{p}.experts.w2_weight_scale": torch.ones(E, dtype=torch.float32),
    }

    saida_real = prefill_mod._aplicar_bloco_moe(torch, mixed, prefixo_camada=p, pesos_gpu=pesos)

    # Referência independente explícita por token e expert (sem `// TOPK_MOE_QWEN38`)
    proj_gate = F.linear(mixed, pesos[f"{p}.gate.weight"])
    topk_vals, topk_ids = torch.topk(proj_gate[:, :E].float(), k=k, dim=-1, largest=True, sorted=True)
    topk_w = torch.softmax(topk_vals, dim=-1)
    sh_gu = F.linear(mixed, pesos[f"{p}.shared_expert.gate_up_proj.weight"])
    sh_act = (F.silu(sh_gu[:, :I].float()) * sh_gu[:, I:].float()).to(dtype=torch.bfloat16)
    sh_down = F.linear(sh_act, pesos[f"{p}.shared_expert.down_proj.weight"])
    ref_acc = sh_down.float() * torch.sigmoid(proj_gate[:, E : E + 1].float())
    for t in range(L):
        for r in range(k):
            e_id = int(topk_ids[t, r].item())
            w_r = float(topk_w[t, r].item())
            h13 = F.linear(mixed[t : t + 1], w13_ref[e_id])
            act = (F.silu(h13[:, :I].float()) * h13[:, I:].float()).to(dtype=torch.bfloat16)
            y_e = F.linear(act, w2_ref[e_id])
            ref_acc[t] += y_e[0].float() * w_r
    saida_ref = ref_acc.to(dtype=torch.bfloat16)

    assert saida_real.shape == (L, H)
    assert saida_real.dtype == torch.bfloat16
    assert torch.allclose(saida_real.float(), saida_ref.float(), atol=1e-3, rtol=1e-3)


def test_qsa_fusao_qkv_idx_paridade_cpu_e_cache_peso(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida paridade exata BF16 em CPU, 1 único `F.linear` fundido e cache 1× de `W_qkv_idx` entre chunks.

    @param monkeypatch Fixture pytest para isolar `PREFILL_QSA_FUNDIR_QKV_IDX` e `_CACHE_W_QKV_IDX`.
    @llmdoc Garante que `PREFILL_QSA_FUNDIR_QKV_IDX=1` produz exatamente a mesma saída e caches KV/raw/comp
            que `=0`, reduz `qkv + idx_qk` para 1 GEMM `(13952, 2560)` e executa `torch.cat` somente 1×
            mesmo ao longo de 2 chunks consecutivos (nunca `torch.cat` por chunk).
    """
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(prefill_mod, "_obter_lib_prefill_hip", lambda *a, **kw: None)
    monkeypatch.setattr(prefill_mod, "_CACHE_W_QKV_IDX", {})

    torch.manual_seed(123)
    L = 8
    p = "model.layers.3.self_attn"
    pesos = {
        f"{p}.qkv_proj.weight": torch.randn((13312, 2560), dtype=torch.bfloat16) * 0.02,
        f"{p}.q_norm.weight": torch.randn((256,), dtype=torch.bfloat16) * 0.05,
        f"{p}.k_norm.weight": torch.randn((256,), dtype=torch.bfloat16) * 0.05,
        f"{p}.o_proj.weight": torch.randn((2560, 6144), dtype=torch.bfloat16) * 0.02,
        f"{p}.indexer.index_qk_proj.weight": torch.randn((640, 2560), dtype=torch.bfloat16) * 0.02,
        f"{p}.indexer.q_layernorm.weight": torch.randn((128,), dtype=torch.bfloat16) * 0.05,
        f"{p}.indexer.k_layernorm.weight": torch.randn((128,), dtype=torch.bfloat16) * 0.05,
    }

    def _criar_bufs() -> dict[str, Any]:
        return {
            f"{p}.k_cache": torch.zeros((4, 16, 2, 256), dtype=torch.bfloat16),
            f"{p}.v_cache": torch.zeros((4, 16, 2, 256), dtype=torch.bfloat16),
            f"{p}.raw_key_cache": torch.zeros((4, 16, 128), dtype=torch.bfloat16),
            f"{p}.compressed_key_cache": torch.zeros((4, 4, 128), dtype=torch.bfloat16),
        }

    cos_cache = torch.cos(torch.linspace(0.0, 1.0, 32 * 32).view(32, 32)).to(dtype=torch.bfloat16)
    sin_cache = torch.sin(torch.linspace(0.0, 1.0, 32 * 32).view(32, 32)).to(dtype=torch.bfloat16)
    mixed_0 = torch.randn((L, 2560), dtype=torch.bfloat16) * 0.1
    mixed_1 = torch.randn((L, 2560), dtype=torch.bfloat16) * 0.1

    bufs_legado = _criar_bufs()
    bufs_fundido = _criar_bufs()

    linear_orig = torch.nn.functional.linear
    cat_orig = torch.cat
    shapes_legado: list[tuple[int, int]] = []
    shapes_fundido: list[tuple[int, int]] = []
    chamadas_cat = 0

    def _cat_espiao(*args: object, **kwargs: object) -> object:
        nonlocal chamadas_cat
        chamadas_cat += 1
        return cat_orig(*args, **kwargs)

    # Padrão (env ausente) deve ser OFF (2 GEMMs: qkv e idx_qk, + o_proj).
    monkeypatch.delenv(prefill_mod.ENV_QSA_FUNDIR_QKV_IDX, raising=False)
    with mock.patch.object(
        torch.nn.functional,
        "linear",
        side_effect=lambda inp, w, b=None: (shapes_legado.append(tuple(int(d) for d in w.shape)), linear_orig(inp, w, b))[1],
    ):
        out_leg_0 = prefill_mod._aplicar_bloco_qsa(
            torch, mixed_0, prefixo_camada=p, inicio_pos=0, pagina_base=0,
            pesos_gpu=pesos, buffers_gpu=bufs_legado, cos_cache=cos_cache, sin_cache=sin_cache,
        )
        out_leg_1 = prefill_mod._aplicar_bloco_qsa(
            torch, mixed_1, prefixo_camada=p, inicio_pos=L, pagina_base=0,
            pesos_gpu=pesos, buffers_gpu=bufs_legado, cos_cache=cos_cache, sin_cache=sin_cache,
        )

    monkeypatch.setenv(prefill_mod.ENV_QSA_FUNDIR_QKV_IDX, "1")
    with (
        mock.patch.object(torch, "cat", side_effect=_cat_espiao),
        mock.patch.object(
            torch.nn.functional,
            "linear",
            side_effect=lambda inp, w, b=None: (shapes_fundido.append(tuple(int(d) for d in w.shape)), linear_orig(inp, w, b))[1],
        ),
    ):
        out_fun_0 = prefill_mod._aplicar_bloco_qsa(
            torch, mixed_0, prefixo_camada=p, inicio_pos=0, pagina_base=0,
            pesos_gpu=pesos, buffers_gpu=bufs_fundido, cos_cache=cos_cache, sin_cache=sin_cache,
        )
        out_fun_1 = prefill_mod._aplicar_bloco_qsa(
            torch, mixed_1, prefixo_camada=p, inicio_pos=L, pagina_base=0,
            pesos_gpu=pesos, buffers_gpu=bufs_fundido, cos_cache=cos_cache, sin_cache=sin_cache,
        )

    assert shapes_legado == [(13312, 2560), (640, 2560), (2560, 6144)] * 2
    assert shapes_fundido == [(13952, 2560), (2560, 6144)] * 2
    assert chamadas_cat == 1, f"W_qkv_idx deve ser concatenado 1× em cache, não por chunk (cat={chamadas_cat})"
    assert torch.equal(out_fun_0, out_leg_0)
    assert torch.equal(out_fun_1, out_leg_1)
    for k_buf in bufs_legado:
        assert torch.equal(bufs_fundido[k_buf], bufs_legado[k_buf])


def test_qsa_fusao_qkv_idx_strided_zero_copy_hip_e_fallback_v5(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida despacho zero-copy ABI v6 (`mk_qsa_prefill_norm_rope_scatter_strided_bf16`) e fallback seguro em ABI v5.

    @param monkeypatch Fixture pytest para simular kernels HIP ABI v6 e ABI v5 em CPU sem tocar GPU.
    @llmdoc Confirma que:
            - Em ABI v6 com `PREFILL_QSA_FUNDIR_QKV_IDX=1`, chama `strided` com `stride_qkv == stride_idx_qk == 13952`,
              `idx_qk_ptr == qkv_ptr + 13312 * 2`, `attn_gate` com `gate_ptr == qkv_ptr` e `stride_gate == 13952`,
              e ZERO chamadas a `mk_qsa_prefill_norm_rope_scatter_bf16` (zero `.contiguous()` nas fatias);
            - Em ABI v5 (sem símbolo `strided`) mesmo com `PREFILL_QSA_FUNDIR_QKV_IDX=1`, recua para 2 GEMMs
              + `mk_qsa_prefill_norm_rope_scatter_bf16`, impedindo a regressão 12,6× de `.contiguous()`.
    """
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(prefill_mod, "_CACHE_W_QKV_IDX", {})

    L = 16
    fim_pos = 4096
    inicio_pos = fim_pos - L
    p = "model.layers.3.self_attn"
    pesos = {
        f"{p}.qkv_proj.weight": torch.zeros((13312, 2560), dtype=torch.bfloat16),
        f"{p}.q_norm.weight": torch.zeros((256,), dtype=torch.bfloat16),
        f"{p}.k_norm.weight": torch.zeros((256,), dtype=torch.bfloat16),
        f"{p}.o_proj.weight": torch.zeros((2560, 6144), dtype=torch.bfloat16),
        f"{p}.indexer.index_qk_proj.weight": torch.zeros((640, 2560), dtype=torch.bfloat16),
        f"{p}.indexer.q_layernorm.weight": torch.zeros((128,), dtype=torch.bfloat16),
        f"{p}.indexer.k_layernorm.weight": torch.zeros((128,), dtype=torch.bfloat16),
    }
    n_pags_uso = (fim_pos + prefill_mod.PAGINA_QSA - 1) // prefill_mod.PAGINA_QSA
    buffers = {
        f"{p}.k_cache": torch.zeros((1, 16, 2, 256), dtype=torch.bfloat16),
        f"{p}.v_cache": torch.zeros((1, 16, 2, 256), dtype=torch.bfloat16),
        f"{p}.raw_key_cache": torch.zeros((1, 16, 128), dtype=torch.bfloat16),
        f"{p}.compressed_key_cache": torch.zeros((1, 4, 128), dtype=torch.bfloat16),
    }
    paginas_slot = torch.zeros((n_pags_uso,), dtype=torch.int64)
    cos_cache = torch.ones((fim_pos + 16, 32), dtype=torch.bfloat16)
    sin_cache = torch.zeros((fim_pos + 16, 32), dtype=torch.bfloat16)
    mixed_cpu = torch.zeros((L, 2560), dtype=torch.bfloat16)

    def _executar(com_strided: bool) -> tuple[list[tuple[int, int]], list[tuple[str, tuple[object, ...]]]]:
        reg: list[tuple[str, tuple[object, ...]]] = []
        shapes: list[tuple[int, int]] = []
        empty_orig = torch.empty

        def _empty_mock(shape: tuple[int, ...], *args: object, **kwargs: object) -> object:
            t = empty_orig(shape, *args, **kwargs)
            if tuple(shape) == (L, 24, 256):
                return _TensorCudaFalso(t)
            return t

        def _linear_rapido(inp: object, peso: object, bias: object = None) -> object:
            shapes.append(tuple(int(d) for d in peso.shape))
            return empty_orig((int(inp.shape[0]), int(peso.shape[0])), dtype=torch.bfloat16)

        attrs: dict[str, object] = {
            "mk_qsa_prefill_norm_rope_scatter_bf16": lambda *a: (reg.append(("pre_v5", a)), 0)[1],
            "mk_qsa_prefill_pool_comp_bf16": lambda *a: (reg.append(("pool", a)), 0)[1],
            "mk_qsa_indexer_radix_top512": lambda *a: 0,
            "mk_qsa_atencao_esparsa_prefill_bf16": lambda *a: 0,
            "mk_qsa_prefill_attn_gate_bf16": lambda *a: (reg.append(("gate", a)), 0)[1],
        }
        if com_strided:
            attrs["mk_qsa_prefill_norm_rope_scatter_strided_bf16"] = lambda *a: (reg.append(("pre_v6", a)), 0)[1]

        lib_falsa = types.SimpleNamespace(**attrs)
        monkeypatch.setenv(prefill_mod.ENV_QSA_FUNDIR_QKV_IDX, "1")
        monkeypatch.setattr(prefill_mod, "_obter_lib_prefill_hip", lambda *a, **kw: lib_falsa)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda: types.SimpleNamespace(cuda_stream=0x9999))
        with (
            mock.patch.object(torch, "empty", side_effect=_empty_mock),
            mock.patch.object(torch.nn.functional, "linear", side_effect=_linear_rapido),
        ):
            prefill_mod._aplicar_bloco_qsa(
                torch, _TensorCudaFalso(mixed_cpu), prefixo_camada=p, inicio_pos=inicio_pos, pagina_base=0,
                pesos_gpu=pesos, buffers_gpu=buffers, cos_cache=cos_cache, sin_cache=sin_cache,
                paginas_slot=paginas_slot,
            )
        return shapes, reg

    # 1. ABI v6 com `strided`: 1 GEMM fundido + despacho strided zero-copy + attn_gate com stride=13952.
    shapes_v6, reg_v6 = _executar(com_strided=True)
    assert shapes_v6 == [(13952, 2560), (2560, 6144)]
    pre_v6 = [a for nome, a in reg_v6 if nome == "pre_v6"]
    pre_v5 = [a for nome, a in reg_v6 if nome == "pre_v5"]
    gate_v6 = [a for nome, a in reg_v6 if nome == "gate"]
    assert len(pre_v6) == 1 and len(pre_v5) == 0 and len(gate_v6) == 1
    args_pre = pre_v6[0]
    qkv_ptr, idx_ptr = int(args_pre[0]), int(args_pre[9])
    stride_qkv, stride_idx = int(args_pre[17]), int(args_pre[18])
    assert stride_qkv == 13952 and stride_idx == 13952
    assert idx_ptr == qkv_ptr + 13312 * 2  # Offset BF16 exato zero-copy!
    args_gate = gate_v6[0]
    assert int(args_gate[1]) == qkv_ptr and int(args_gate[5]) == 13952

    # 2. ABI v5 sem `strided`: mesmo com flag=1, recua com segurança para 2 GEMMs + v5 contíguo.
    shapes_v5, reg_v5 = _executar(com_strided=False)
    assert shapes_v5 == [(13312, 2560), (640, 2560), (2560, 6144)]
    assert len([a for nome, a in reg_v5 if nome == "pre_v5"]) == 1
    assert len([a for nome, a in reg_v5 if nome == "pre_v6"]) == 0
    gate_v5 = [a for nome, a in reg_v5 if nome == "gate"]
    assert len(gate_v5) == 1 and int(gate_v5[0][5]) == 13312


def test_cache_w_qkv_idx_invalidacao_copy_inplace(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida que `_obter_w_qkv_idx_cache` invalida a entrada e purga a antiga quando há `.copy_()` in-place.

    @param monkeypatch Fixture pytest para isolar `_CACHE_W_QKV_IDX` e `_obter_lib_prefill_hip`.
    @llmdoc Garante que mutação in-place em `w_qkv` ou `w_idx` (preservando `data_ptr()` e identidade do objeto,
            incrementando `_version`) nunca serve concatenação obsoleta nem acumula entradas antigas em memória,
            e produz paridade exata em `_aplicar_bloco_qsa` com `PREFILL_QSA_FUNDIR_QKV_IDX=1` vs `=0`.
    """
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(prefill_mod, "_CACHE_W_QKV_IDX", {})
    monkeypatch.setattr(prefill_mod, "_obter_lib_prefill_hip", lambda *a, **kw: None)

    torch.manual_seed(321)
    w_qkv = torch.randn((32, 16), dtype=torch.bfloat16)
    w_idx = torch.randn((8, 16), dtype=torch.bfloat16)
    ptr_qkv_ini = int(w_qkv.data_ptr())
    ptr_idx_ini = int(w_idx.data_ptr())

    cat_orig = torch.cat
    n_cat = 0

    def _cat_espiao(*args: object, **kwargs: object) -> object:
        nonlocal n_cat
        n_cat += 1
        return cat_orig(*args, **kwargs)

    with mock.patch.object(torch, "cat", side_effect=_cat_espiao):
        w_cat_0 = prefill_mod._obter_w_qkv_idx_cache(torch, w_qkv, w_idx)
        w_cat_hit = prefill_mod._obter_w_qkv_idx_cache(torch, w_qkv, w_idx)
        assert w_cat_hit is w_cat_0
        assert n_cat == 1 and len(prefill_mod._CACHE_W_QKV_IDX) == 1

        # Mutação in-place em `w_qkv` (mesmo `data_ptr()` e mesmo objeto, `_version` incrementado).
        novo_qkv = torch.randn_like(w_qkv) + 2.0
        w_qkv.copy_(novo_qkv)
        assert int(w_qkv.data_ptr()) == ptr_qkv_ini
        w_cat_1 = prefill_mod._obter_w_qkv_idx_cache(torch, w_qkv, w_idx)
        assert w_cat_1 is not w_cat_0
        assert n_cat == 2 and len(prefill_mod._CACHE_W_QKV_IDX) == 1
        assert torch.equal(w_cat_1[:32], novo_qkv)
        assert torch.equal(w_cat_1[32:], w_idx)

        # Mutação in-place em `w_idx` (mesmo `data_ptr()` e mesmo objeto, `_version` incrementado).
        novo_idx = torch.randn_like(w_idx) - 3.0
        w_idx.copy_(novo_idx)
        assert int(w_idx.data_ptr()) == ptr_idx_ini
        w_cat_2 = prefill_mod._obter_w_qkv_idx_cache(torch, w_qkv, w_idx)
        assert w_cat_2 is not w_cat_1
        assert n_cat == 3 and len(prefill_mod._CACHE_W_QKV_IDX) == 1
        assert torch.equal(w_cat_2[:32], novo_qkv)
        assert torch.equal(w_cat_2[32:], novo_idx)

    # Validação fim-a-fim em `_aplicar_bloco_qsa`: após `.copy_()` nos pesos, `FUNDIR=1` deve igualar `FUNDIR=0`.
    prefill_mod._CACHE_W_QKV_IDX.clear()
    L = 4
    p = "model.layers.3.self_attn"
    pesos = {
        f"{p}.qkv_proj.weight": torch.randn((13312, 2560), dtype=torch.bfloat16) * 0.02,
        f"{p}.q_norm.weight": torch.randn((256,), dtype=torch.bfloat16) * 0.05,
        f"{p}.k_norm.weight": torch.randn((256,), dtype=torch.bfloat16) * 0.05,
        f"{p}.o_proj.weight": torch.randn((2560, 6144), dtype=torch.bfloat16) * 0.02,
        f"{p}.indexer.index_qk_proj.weight": torch.randn((640, 2560), dtype=torch.bfloat16) * 0.02,
        f"{p}.indexer.q_layernorm.weight": torch.randn((128,), dtype=torch.bfloat16) * 0.05,
        f"{p}.indexer.k_layernorm.weight": torch.randn((128,), dtype=torch.bfloat16) * 0.05,
    }
    cos_cache = torch.cos(torch.linspace(0.0, 1.0, 16 * 32).view(16, 32)).to(dtype=torch.bfloat16)
    sin_cache = torch.sin(torch.linspace(0.0, 1.0, 16 * 32).view(16, 32)).to(dtype=torch.bfloat16)
    mixed = torch.randn((L, 2560), dtype=torch.bfloat16) * 0.1

    def _bufs() -> dict[str, Any]:
        return {
            f"{p}.k_cache": torch.zeros((2, 16, 2, 256), dtype=torch.bfloat16),
            f"{p}.v_cache": torch.zeros((2, 16, 2, 256), dtype=torch.bfloat16),
            f"{p}.raw_key_cache": torch.zeros((2, 16, 128), dtype=torch.bfloat16),
            f"{p}.compressed_key_cache": torch.zeros((2, 4, 128), dtype=torch.bfloat16),
        }

    # Aquece cache com os pesos originais.
    monkeypatch.setenv(prefill_mod.ENV_QSA_FUNDIR_QKV_IDX, "1")
    out_antes = prefill_mod._aplicar_bloco_qsa(
        torch, mixed, prefixo_camada=p, inicio_pos=0, pagina_base=0,
        pesos_gpu=pesos, buffers_gpu=_bufs(), cos_cache=cos_cache, sin_cache=sin_cache,
    )

    # Recarrega pesos in-place via `.copy_()`.
    pesos[f"{p}.qkv_proj.weight"].copy_(torch.randn((13312, 2560), dtype=torch.bfloat16) * 0.03)
    pesos[f"{p}.indexer.index_qk_proj.weight"].copy_(torch.randn((640, 2560), dtype=torch.bfloat16) * 0.03)

    out_fund_apos = prefill_mod._aplicar_bloco_qsa(
        torch, mixed, prefixo_camada=p, inicio_pos=0, pagina_base=0,
        pesos_gpu=pesos, buffers_gpu=_bufs(), cos_cache=cos_cache, sin_cache=sin_cache,
    )
    monkeypatch.setenv(prefill_mod.ENV_QSA_FUNDIR_QKV_IDX, "0")
    out_ref_apos = prefill_mod._aplicar_bloco_qsa(
        torch, mixed, prefixo_camada=p, inicio_pos=0, pagina_base=0,
        pesos_gpu=pesos, buffers_gpu=_bufs(), cos_cache=cos_cache, sin_cache=sin_cache,
    )
    assert not torch.equal(out_fund_apos, out_antes)
    assert torch.equal(out_fund_apos, out_ref_apos)


def test_cache_w_qkv_idx_inference_mode_recua_sem_fusao(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Valida que tensores sem versionamento (`is_inference()`, `RuntimeError` ou `AttributeError`) recuam com recibo.

    @param monkeypatch Fixture pytest para isolar `_CACHE_W_QKV_IDX`, contadores/flags, `_obter_lib_prefill_hip` e A/B.
    @param caplog Fixture pytest para capturar avisos de logging.
    @llmdoc Garante que `_versao_tensor_segura` trata `is_inference()`, `RuntimeError` e `AttributeError` retornando
            `None`, que `_obter_w_qkv_idx_cache` incrementa `_RECUSAS_CACHE_W_QKV_IDX_INFERENCIA` e emite warning
            explícito 1× por processo (nunca recuo silencioso), não insere entrada no cache e faz `_aplicar_bloco_qsa`
            recuar de forma limpa para o caminho de duas GEMMs com paridade bit-exata.
    """
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(prefill_mod, "_CACHE_W_QKV_IDX", {})
    monkeypatch.setattr(prefill_mod, "_RECUSAS_CACHE_W_QKV_IDX_INFERENCIA", 0)
    monkeypatch.setattr(prefill_mod, "_AVISO_RECUSA_CACHE_W_QKV_IDX_EMITIDO", False)
    monkeypatch.setattr(prefill_mod, "_obter_lib_prefill_hip", lambda *a, **kw: None)

    torch.manual_seed(77)
    with torch.inference_mode():
        w_qkv_inf = torch.randn((13312, 2560), dtype=torch.bfloat16) * 0.02
        w_idx_inf = torch.randn((640, 2560), dtype=torch.bfloat16) * 0.02
        mixed = torch.randn((4, 2560), dtype=torch.bfloat16) * 0.1

    assert w_qkv_inf.is_inference() and w_idx_inf.is_inference()
    assert prefill_mod._versao_tensor_segura(w_qkv_inf) is None
    with caplog.at_level(logging.WARNING, logger=prefill_mod.__name__):
        assert prefill_mod._obter_w_qkv_idx_cache(torch, w_qkv_inf, w_idx_inf) is None
    assert len(prefill_mod._CACHE_W_QKV_IDX) == 0
    assert prefill_mod._RECUSAS_CACHE_W_QKV_IDX_INFERENCIA == 1
    assert prefill_mod._AVISO_RECUSA_CACHE_W_QKV_IDX_EMITIDO is True
    assert len(caplog.records) == 1
    assert "PREFILL_QSA_FUNDIR_QKV_IDX=1" in caplog.records[0].getMessage()
    assert "2 GEMMs separados" in caplog.records[0].getMessage()

    # Também cobre objeto que não implementa `is_inference()` mas lança `RuntimeError` em `_version`
    # e objeto sem atributo `_version` (`AttributeError`).
    class _TensorVersaoQuebrada:
        @property
        def _version(self) -> int:
            raise RuntimeError("sem contador de versao")

    class _TensorSemVersao:
        pass

    assert prefill_mod._versao_tensor_segura(_TensorVersaoQuebrada()) is None
    assert prefill_mod._versao_tensor_segura(_TensorSemVersao()) is None
    with caplog.at_level(logging.WARNING, logger=prefill_mod.__name__):
        assert prefill_mod._obter_w_qkv_idx_cache(torch, _TensorVersaoQuebrada(), w_idx_inf) is None
        assert prefill_mod._obter_w_qkv_idx_cache(torch, _TensorSemVersao(), w_idx_inf) is None
    # Contador cresce em cada recusa, mas o aviso no log continua emitido apenas 1× por processo.
    assert prefill_mod._RECUSAS_CACHE_W_QKV_IDX_INFERENCIA == 3
    assert len(caplog.records) == 1

    # Validação fim-a-fim em `_aplicar_bloco_qsa` com `PREFILL_QSA_FUNDIR_QKV_IDX=1` recebendo pesos `is_inference()`.
    p = "model.layers.3.self_attn"
    pesos = {
        f"{p}.qkv_proj.weight": w_qkv_inf,
        f"{p}.q_norm.weight": torch.randn((256,), dtype=torch.bfloat16) * 0.05,
        f"{p}.k_norm.weight": torch.randn((256,), dtype=torch.bfloat16) * 0.05,
        f"{p}.o_proj.weight": torch.randn((2560, 6144), dtype=torch.bfloat16) * 0.02,
        f"{p}.indexer.index_qk_proj.weight": w_idx_inf,
        f"{p}.indexer.q_layernorm.weight": torch.randn((128,), dtype=torch.bfloat16) * 0.05,
        f"{p}.indexer.k_layernorm.weight": torch.randn((128,), dtype=torch.bfloat16) * 0.05,
    }
    cos_cache = torch.cos(torch.linspace(0.0, 1.0, 16 * 32).view(16, 32)).to(dtype=torch.bfloat16)
    sin_cache = torch.sin(torch.linspace(0.0, 1.0, 16 * 32).view(16, 32)).to(dtype=torch.bfloat16)

    def _bufs() -> dict[str, Any]:
        return {
            f"{p}.k_cache": torch.zeros((2, 16, 2, 256), dtype=torch.bfloat16),
            f"{p}.v_cache": torch.zeros((2, 16, 2, 256), dtype=torch.bfloat16),
            f"{p}.raw_key_cache": torch.zeros((2, 16, 128), dtype=torch.bfloat16),
            f"{p}.compressed_key_cache": torch.zeros((2, 4, 128), dtype=torch.bfloat16),
        }

    linear_orig = torch.nn.functional.linear
    shapes_1: list[tuple[int, int]] = []
    monkeypatch.setenv(prefill_mod.ENV_QSA_FUNDIR_QKV_IDX, "1")
    with mock.patch.object(
        torch.nn.functional,
        "linear",
        side_effect=lambda inp, w, b=None: (shapes_1.append(tuple(int(d) for d in w.shape)), linear_orig(inp, w, b))[1],
    ):
        out_1 = prefill_mod._aplicar_bloco_qsa(
            torch, mixed, prefixo_camada=p, inicio_pos=0, pagina_base=0,
            pesos_gpu=pesos, buffers_gpu=_bufs(), cos_cache=cos_cache, sin_cache=sin_cache,
        )

    monkeypatch.setenv(prefill_mod.ENV_QSA_FUNDIR_QKV_IDX, "0")
    out_0 = prefill_mod._aplicar_bloco_qsa(
        torch, mixed, prefixo_camada=p, inicio_pos=0, pagina_base=0,
        pesos_gpu=pesos, buffers_gpu=_bufs(), cos_cache=cos_cache, sin_cache=sin_cache,
    )
    assert shapes_1 == [(13312, 2560), (640, 2560), (2560, 6144)]
    assert len(prefill_mod._CACHE_W_QKV_IDX) == 0
    assert prefill_mod._RECUSAS_CACHE_W_QKV_IDX_INFERENCIA == 4
    assert torch.equal(out_1, out_0)


def test_cache_w_qkv_idx_eviccao_automatica_weakref_finalize(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida que `weakref.finalize` libera `w_cat` de `_CACHE_W_QKV_IDX` assim que `w_qkv` ou `w_idx` é coletado.

    @param monkeypatch Fixture pytest para isolar `_CACHE_W_QKV_IDX`.
    @llmdoc Garante que uma troca de modelo não retém ~885 MiB em `_CACHE_W_QKV_IDX` esperando uma nova chamada:
            assim que qualquer um dos pesos de origem (`w_qkv` ou `w_idx`) sai de escopo, a entrada é removida e
            o tensor concatenado `w_cat` é coletado pelo GC mesmo com o outro peso ainda vivo.
    """
    import gc
    import weakref

    torch = pytest.importorskip("torch")
    monkeypatch.setattr(prefill_mod, "_CACHE_W_QKV_IDX", {})

    # Caso 1: `w_qkv` coletado enquanto `w_idx` permanece vivo.
    w_qkv_1 = torch.randn((32, 16), dtype=torch.bfloat16)
    w_idx_1 = torch.randn((8, 16), dtype=torch.bfloat16)
    w_cat_1 = prefill_mod._obter_w_qkv_idx_cache(torch, w_qkv_1, w_idx_1)
    assert w_cat_1 is not None and len(prefill_mod._CACHE_W_QKV_IDX) == 1
    ref_cat_1 = weakref.ref(w_cat_1)
    del w_cat_1
    del w_qkv_1
    gc.collect()
    assert len(prefill_mod._CACHE_W_QKV_IDX) == 0
    assert ref_cat_1() is None
    assert w_idx_1.shape == (8, 16)

    # Caso 2: `w_idx` coletado enquanto `w_qkv` permanece vivo.
    w_qkv_2 = torch.randn((32, 16), dtype=torch.bfloat16)
    w_idx_2 = torch.randn((8, 16), dtype=torch.bfloat16)
    w_cat_2 = prefill_mod._obter_w_qkv_idx_cache(torch, w_qkv_2, w_idx_2)
    assert w_cat_2 is not None and len(prefill_mod._CACHE_W_QKV_IDX) == 1
    ref_cat_2 = weakref.ref(w_cat_2)
    del w_cat_2
    del w_idx_2
    gc.collect()
    assert len(prefill_mod._CACHE_W_QKV_IDX) == 0
    assert ref_cat_2() is None
    assert w_qkv_2.shape == (32, 16)


def test_cache_w_qkv_idx_sem_vazamento_finalizers_em_copy_repetidos(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida zero vazamento de `weakref.finalize` após múltiplos `.copy_()` repetidos no mesmo par de pesos.

    @param monkeypatch Fixture pytest para isolar `_CACHE_W_QKV_IDX`.
    @llmdoc Garante que a purga de entradas invalidadas por `.copy_()` chama `.detach()` nos finalizers antigos
            (mantendo exatamente 2 finalizers ativos para o par vivo, e 0 após a coleta de qualquer peso),
            sem acúmulo ilimitado em `weakref.finalize._registry`.
    """
    import gc
    import weakref

    torch = pytest.importorskip("torch")
    monkeypatch.setattr(prefill_mod, "_CACHE_W_QKV_IDX", {})

    def _contar_finalizers_evict() -> int:
        return sum(
            1
            for fin, info in list(weakref.finalize._registry.items())
            if fin.alive and info.func is prefill_mod._evict_w_qkv_idx_cache
        )

    base_finalizers = _contar_finalizers_evict()
    w_qkv = torch.randn((32, 16), dtype=torch.bfloat16)
    w_idx = torch.randn((8, 16), dtype=torch.bfloat16)
    finalizers_vistos: list[tuple[weakref.finalize, weakref.finalize]] = []

    for i in range(15):
        if i > 0:
            w_qkv.copy_(torch.randn((32, 16), dtype=torch.bfloat16))
            w_idx.copy_(torch.randn((8, 16), dtype=torch.bfloat16))
        w_cat = prefill_mod._obter_w_qkv_idx_cache(torch, w_qkv, w_idx)
        assert w_cat is not None
        assert len(prefill_mod._CACHE_W_QKV_IDX) == 1
        entrada = next(iter(prefill_mod._CACHE_W_QKV_IDX.values()))
        finalizers_vistos.append((entrada[6], entrada[7]))
        assert _contar_finalizers_evict() == base_finalizers + 2

    # Todos os finalizers de iterações anteriores devem estar desanexados (`alive is False`).
    for fq, fi in finalizers_vistos[:-1]:
        assert not fq.alive and not fi.alive
    assert finalizers_vistos[-1][0].alive and finalizers_vistos[-1][1].alive

    # Ao coletar `w_qkv`, o callback desanexa também o finalizer irmão preso em `w_idx`.
    del w_cat, entrada, w_qkv
    gc.collect()
    assert len(prefill_mod._CACHE_W_QKV_IDX) == 0
    assert not finalizers_vistos[-1][0].alive and not finalizers_vistos[-1][1].alive
    assert _contar_finalizers_evict() == base_finalizers
    assert w_idx.shape == (8, 16)


def test_invariantes_matematicos_prefill_v13_swizzle_e_xor_lds() -> None:
    """Valida bijeção de `swizzle_xcd8_linear`, involução XOR 1-bit de `lds.w128` e layout de `lds_q` v13.

    @llmdoc Prova em CPU que os esquemas de endereçamento introduzidos no Prefill v13 são 100% bijetivos,
            preservam `LDS <= 16.384 B` (`Occ=4`), eliminam conflitos de banco em `lds.w128`/`lds_w2` (32/32
            bancos distintos por quarter-wave) e distribuem os 4 grupos de `lds_q` em bancos iniciais distintos
            `{0, 24, 16, 8}` com coluna sentinela `[GQA]=0` para `ds_read2_b64` branchless (Flash-Next `GQA=12`
            e Qwen4 `GQA=8`).
    """
    # 1. `swizzle_xcd8_linear` deve ser bijeção exata em `[0, total)` e manter blocos contíguos no mesmo XCD.
    def _swizzle_xcd8(wg_id: int, total: int) -> int:
        xcd = wg_id & 7
        slot = wg_id >> 3
        base = total >> 3
        rem = total & 7
        return xcd * base + (xcd if xcd < rem else rem) + slot

    for total in (1, 4, 5, 7, 8, 9, 15, 16, 20, 127, 256, 2048, 7680):
        mapeados = [_swizzle_xcd8(i, total) for i in range(total)]
        assert sorted(mapeados) == list(range(total)), f"Não bijetivo para total={total}"
        if total >= 16:
            # Workgroups consecutivos no mesmo XCD (`wg`, `wg+8`) devem mapear para posições adjacentes (`+1`).
            assert _swizzle_xcd8(8, total) == _swizzle_xcd8(0, total) + 1

    # 2. Involução XOR 1-bit em `lds.w128` / `lds_w2` (`64` `long long`s = 512 B):
    # escrita `gravar_w128_lds_swz` + leitura `idx_ll_swz` deve recuperar o elemento exato com 32/32 bancos distintos.
    tile = [-1] * 64
    for vec_ld in range(32):
        lo_id = 2 * vec_ld
        hi_id = 2 * vec_ld + 1
        if vec_ld & 8:
            tile[2 * vec_ld] = hi_id
            tile[2 * vec_ld + 1] = lo_id
        else:
            tile[2 * vec_ld] = lo_id
            tile[2 * vec_ld + 1] = hi_id
    for grupo in range(4):
        bancos_usados: set[int] = set()
        for off16 in range(16):
            idx_orig = ((grupo >> 1) << 5) | (off16 << 1) | (grupo & 1)
            idx_swz = ((grupo >> 1) << 5) | (off16 << 1) | ((grupo & 1) ^ (off16 >> 3))
            assert tile[idx_swz] == idx_orig
            b0 = (idx_swz * 2) % 32
            b1 = (idx_swz * 2 + 1) % 32
            bancos_usados.add(b0)
            bancos_usados.add(b1)
        assert len(bancos_usados) == 32, f"Conflito de banco detectado em grupo={grupo}"

    # 3. `lds_q` v13 (`GQA=12` Flash-Next -> 14.336 B e `GQA=8` Qwen4 -> 10.240 B):
    # padding `Q_LDS_GRP_STRIDE = 8*(GQA+1)+4` coloca os 4 grupos em bancos iniciais `{0, 24, 16, 8}` e a coluna
    # sentinela zerada `[GQA]=0` elimina o ramo `if (off16 >= GQA)` habilitando `ds_read2_b64` branchless.
    for gqa, lds_esperada in ((12, 14336), (8, 10240)):
        row = gqa + 1
        grp_stride = 8 * row + 4
        lds_total = 4 * 4 * grp_stride * 8 + 512  # lds_q + lds_m(256 B) + lds_l(256 B)
        assert lds_total == lds_esperada <= 16384
        bancos_inicio_grupo = [((g * grp_stride * 8) // 4) % 32 for g in range(4)]
        assert bancos_inicio_grupo == [0, 24, 16, 8], (
            f"Bancos iniciais inesperados para GQA={gqa}: {bancos_inicio_grupo}"
        )


def test_prefill_v14_invariantes_swizzle_2d_v_u32x4_e_split_branchless() -> None:
    """Valida em CPU as invariantes matemáticas da Prefill v14 (swizzle XCD-8 2D, `V` `U32x4_a8` e `f32_split`)."""
    import math
    import struct

    def swizzle_xcd8(wg_id: int, total_wg: int) -> int:
        xcd = wg_id & 7
        local = wg_id >> 3
        base = total_wg >> 3
        resto = total_wg & 7
        inicio = xcd * base + min(xcd, resto)
        return inicio + local

    # 1. Swizzle XCD-8 2D da QSA `(gx, 2)`: bijeção exata e separação de `hkv=0` (XCDs 0..3) vs `hkv=1` (XCDs 4..7).
    for gx in (1, 7, 15, 64, 2048):
        total = gx * 2
        vistos = set()
        hkv_por_xcd: dict[int, set[int]] = {x: set() for x in range(8)}
        for by in range(2):
            for bx in range(gx):
                wg_id = by * gx + bx
                lin = swizzle_xcd8(wg_id, total)
                hkv = 1 if lin >= gx else 0
                bx_swz = lin - (gx if hkv else 0)
                assert 0 <= bx_swz < gx
                vistos.add((hkv, bx_swz))
                hkv_por_xcd[wg_id & 7].add(hkv)
        assert len(vistos) == total
        if gx % 4 == 0:
            for xcd in range(4):
                assert hkv_por_xcd[xcd] == {0}
            for xcd in range(4, 8):
                assert hkv_por_xcd[xcd] == {1}

    # 2. Swizzle XCD-8 2D do GDN interchunk `(8, H)`: bijeção exata e TODAS as 8 fatias `dv` da mesma cabeça `h` no mesmo XCD!
    for H in (32, 48):
        total = 8 * H
        vistos = set()
        xcd_por_cabeca: dict[int, set[int]] = {h: set() for h in range(H)}
        for by in range(H):
            for bx in range(8):
                wg_id = (by << 3) + bx
                lin = swizzle_xcd8(wg_id, total)
                fatia = lin & 7
                h = lin >> 3
                assert 0 <= h < H
                vistos.add((h, fatia))
                xcd_por_cabeca[h].add(wg_id & 7)
        assert len(vistos) == total
        for h in range(H):
            assert len(xcd_por_cabeca[h]) == 1, f"Cabeça {h} (H={H}) espalhada em {xcd_por_cabeca[h]}"

    # 3. Contrato real no fonte HIP: `V` e epílogo da QSA em `U32x4_a8` + alinhamento 8 B preservado.
    from pathlib import Path

    fonte_hip = (Path(__file__).resolve().parents[1] / "kernels" / "gfx942" / "prefill.hip").read_text(encoding="utf-8")
    assert "using U32x2_a8 = uint32_t __attribute__((ext_vector_type(2), aligned(8)));" in fonte_hip
    assert "using U32x4_a8 = uint32_t __attribute__((ext_vector_type(4), aligned(8)));" in fonte_hip
    assert "alinhado_8b(v_cache)" in fonte_hip and "alinhado_8b(attn_out)" in fonte_hip
    assert "reinterpret_cast<const U32x2_a8*>" in fonte_hip or "reinterpret_cast<const U32x4_a8*>" in fonte_hip
    assert "reinterpret_cast<uint64_t*>(dst + qv * 64u)" in fonte_hip or "reinterpret_cast<U32x4_a8*>" in fonte_hip
    cols = []
    for half_v in range(2):
        for off16 in range(16):
            off_bytes = (off16 * 8 + half_v * 128) * 2
            assert off_bytes % 8 == 0
            for e in range(8):
                cols.append(half_v * 128 + off16 * 8 + e)
    assert sorted(cols) == list(range(256))

    # 4. Contrato real no fonte HIP de `f32_split_bf16_hi_lo` branchless (Ciclo 6A: 0 `v_cmp_class_f32`,
    #    resíduo finito direto) e equivalência numérica em casos extremos (`±FLT_MAX`, `±inf`, `NaN`).
    ini_split = fonte_hip.index("f32_split_bf16_hi_lo(")
    corpo_split = fonte_hip[ini_split : ini_split + 900]
    assert "const bool x_fin = (au < 0x7f800000u);" in corpo_split
    assert (
        "const float res = x_fin ? (x - __uint_as_float(uint32_t(hi_bf) << 16)) : 0.0f;" in corpo_split
        or "const float res = x_fin ? (x - __uint_as_float(hi_u << 16)) : 0.0f;" in corpo_split
    )
    def f32_para_bf16_rne(x: float) -> int:
        bits = struct.unpack("<I", struct.pack("<f", x))[0]
        if (bits & 0x7FFFFFFF) > 0x7F800000:
            return 0x7FC0
        lsb = (bits >> 16) & 1
        bits = (bits + 0x7FFF + lsb) & 0xFFFFFFFF
        return (bits >> 16) & 0xFFFF

    def bf16_para_f32(b: int) -> float:
        return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]

    def split_branchless(x: float) -> tuple[int, int]:
        hi_raw = f32_para_bf16_rne(x)
        hi_f = bf16_para_f32(hi_raw)
        x_fin = math.isfinite(x)
        clamp_max = x_fin and math.isinf(hi_f)
        hi_lim = 0xFF7F if x < 0.0 else 0x7F7F
        hi_bf = hi_lim if clamp_max else hi_raw
        hi_ef = bf16_para_f32(hi_bf)
        res = (x - hi_ef) if x_fin else 0.0
        lo_raw = f32_para_bf16_rne(res)
        return hi_bf, (lo_raw if x_fin else 0)

    flt_max = struct.unpack("<f", struct.pack("<I", 0x7F7FFFFF))[0]
    for x in (0.0, -0.0, 1.0, -3.1415927, 1e-20, 3.3962e38, -3.3962e38, flt_max, -flt_max):
        hi_bf, lo_bf = split_branchless(x)
        rec = bf16_para_f32(hi_bf) + bf16_para_f32(lo_bf)
        assert math.isfinite(rec)
        if x != 0.0:
            assert abs(rec - x) <= abs(x) * 1e-4
    for x_nf in (float("inf"), float("-inf"), float("nan")):
        _hi_nf, lo_nf = split_branchless(x_nf)
        assert lo_nf == 0, f"Valor não finito {x_nf} precisa zerar lo_bf"


def test_prefill_v16_qsa_par_q8_merge_2ponteiros_e_paridade_cpu() -> None:
    """Valida a exatidão matemática da união 2-ponteiros e dupla máscara do kernel QSA `par_q8` (Qwen4 GQA=8).

    @llmdoc Simula exatamente o laço de merge ordenado em SGPRs + cauda (todos os 4 restos `pos_q0 % 4`,
            `q1 >= L`, `top_g` ordenado com sobreposição, disjunto, desordenado, duplicado/inválido `-1` e `k_top == 0`),
            conferindo paridade numérica exata (`< 1e-5` em FP32) contra atenção esparsa single-query independente.
    """
    import numpy as np

    rng = np.random.default_rng(20261212)
    D = 32  # projeção compacta preservando toda a geometria de máscara/softmax/merge
    GQA = 8
    escala = 1.0 / (256.0 ** 0.5)

    def atencao_single_ref(
        q_mat: np.ndarray,
        k_toks: np.ndarray,
        v_toks: np.ndarray,
        top_g_q: list[int],
        pos_q: int,
        fim_pos: int,
    ) -> np.ndarray:
        """Referência exata de 1 query: grupos válidos em `top_g_q` + cauda não comprimida `(pos_q+1)//4*4 .. pos_q`."""
        lim_g = (pos_q + 1) // 4
        posicoes: list[int] = []
        for g in top_g_q:
            if 0 <= g < lim_g:
                for off in range(4):
                    t = g * 4 + off
                    if t <= pos_q and t < fim_pos:
                        posicoes.append(t)
        cauda_ini = lim_g * 4
        for t in range(cauda_ini, min(pos_q + 1, fim_pos)):
            posicoes.append(t)
        if not posicoes:
            return np.zeros((GQA, D), dtype=np.float32)
        ks = k_toks[posicoes]  # [M, D]
        vs = v_toks[posicoes]  # [M, D]
        logits = (q_mat @ ks.T) * escala  # [GQA, M]
        m = logits.max(axis=-1, keepdims=True)
        w = np.exp(logits - m)
        return (w @ vs) / w.sum(axis=-1, keepdims=True)

    def atencao_par_q8_sim(
        q0_mat: np.ndarray,
        q1_mat: np.ndarray | None,
        k_toks: np.ndarray,
        v_toks: np.ndarray,
        top_g0: list[int],
        top_g1: list[int] | None,
        pos_q0: int,
        fim_pos: int,
    ) -> tuple[np.ndarray, np.ndarray | None, int]:
        """Simulação fiel do merge 2-ponteiros e blocos de 4 grupos (16 tokens) de `kernel_qsa_atencao_esparsa_prefill_bf16_par_q8`."""
        tem_q1 = q1_mat is not None and top_g1 is not None
        pos_q1 = pos_q0 + 1
        lim_g0 = (pos_q0 + 1) // 4
        lim_g1 = ((pos_q1 + 1) // 4) if tem_q1 else 0
        k_top = len(top_g0)

        i0 = 0
        i1 = 0
        blocos: list[list[tuple[int, int]]] = []  # lista de blocos de até 4 (tok_idx, mask_2bit)

        def emitir_grupo(g_cur: int, m_q: int, buf_tok: list[tuple[int, int]]) -> None:
            for off in range(4):
                t = g_cur * 4 + off
                m_eff = 0
                if (m_q & 1) and t <= pos_q0 and t < fim_pos:
                    m_eff |= 1
                if (m_q & 2) and tem_q1 and t <= pos_q1 and t < fim_pos:
                    m_eff |= 2
                if m_eff:
                    buf_tok.append((t, m_eff))

        # 1) Merge 2-ponteiros exato (idêntico ao C++ em `par_q8`).
        buf_atual: list[tuple[int, int]] = []
        n_grupos_emitidos = 0
        while i0 < k_top or (tem_q1 and i1 < k_top):
            while i0 < k_top:
                g_tst = top_g0[i0]
                if 0 <= g_tst < lim_g0:
                    break
                i0 += 1
            while tem_q1 and i1 < k_top:
                g_tst = top_g1[i1]
                if 0 <= g_tst < lim_g1:
                    break
                i1 += 1
            ok0 = i0 < k_top
            ok1 = tem_q1 and i1 < k_top
            if not ok0 and not ok1:
                break
            g0 = top_g0[i0] if ok0 else -1
            g1 = top_g1[i1] if ok1 else -1
            if ok0 and ok1:
                if g0 == g1:
                    g_cur, m_q = g0, 3
                    i0 += 1
                    i1 += 1
                elif g0 < g1:
                    g_cur, m_q = g0, 1
                    i0 += 1
                else:
                    g_cur, m_q = g1, 2
                    i1 += 1
            elif ok0:
                g_cur, m_q = g0, 1
                i0 += 1
            else:
                g_cur, m_q = g1, 2
                i1 += 1
            emitir_grupo(g_cur, m_q, buf_atual)
            n_grupos_emitidos += 1
            if len(buf_atual) >= 16:
                blocos.append(buf_atual[:16])
                buf_atual = buf_atual[16:]
        if buf_atual:
            blocos.append(buf_atual)

        # 2) Bloco de cauda (idêntico ao C++ em `par_q8`: cobre os 4 casos `pos_q0 % 4 in {0, 1, 2, 3}`).
        cauda_ini0 = lim_g0 * 4
        cauda_ini1 = lim_g1 * 4
        t_min = cauda_ini0 if (not tem_q1 or cauda_ini0 <= cauda_ini1) else cauda_ini1
        t_max = pos_q1 if tem_q1 else pos_q0
        cauda_blk: list[tuple[int, int]] = []
        for t in range(t_min, min(t_max + 1, fim_pos)):
            m_eff = 0
            if t >= cauda_ini0 and t <= pos_q0:
                m_eff |= 1
            if tem_q1 and t >= cauda_ini1 and t <= pos_q1:
                m_eff |= 2
            if m_eff:
                cauda_blk.append((t, m_eff))
        if cauda_blk:
            blocos.append(cauda_blk)

        # Online softmax independente para q0 e q1 sobre a mesma sequência de blocos K/V.
        def rodar_online(q_mat: np.ndarray, bit_q: int) -> np.ndarray:
            o = np.zeros((GQA, D), dtype=np.float32)
            m = np.full((GQA, 1), -1e30, dtype=np.float32)
            l = np.zeros((GQA, 1), dtype=np.float32)
            for blk in blocos:
                ts = [t for t, mk in blk if (mk & bit_q)]
                if not ts:
                    continue
                ks = k_toks[ts]
                vs = v_toks[ts]
                s = (q_mat @ ks.T) * escala
                m_blk = s.max(axis=-1, keepdims=True)
                m_new = np.maximum(m, m_blk)
                resc = np.exp(m - m_new)
                p = np.exp(s - m_new)
                o = o * resc + p @ vs
                l = l * resc + p.sum(axis=-1, keepdims=True)
                m = m_new
            return np.where(l > 0.0, o / np.maximum(l, 1e-30), 0.0)

        out0 = rodar_online(q0_mat, 1)
        out1 = rodar_online(q1_mat, 2) if tem_q1 else None
        return out0, out1, n_grupos_emitidos

    fim_pos = 128
    k_toks = rng.standard_normal((fim_pos, D)).astype(np.float32)
    v_toks = rng.standard_normal((fim_pos, D)).astype(np.float32)

    # Testa TODOS os 4 restos de cauda (`pos_q0 % 4 in {0, 1, 2, 3}`), sobreposição alta, disjunto, desordenado,
    # duplicados/inválidos `-1`, `q1 == None` (L ímpar) e `k_top == 0`.
    cenarios = [
        ("ordenado_sobreposto_r0", 80, [0, 2, 5, 7, 10, 12, 15, 19], [0, 2, 5, 8, 10, 12, 16, 19]),
        ("ordenado_sobreposto_r1", 81, [1, 3, 6, 9, 11, 14], [1, 3, 6, 9, 13, 14]),
        ("ordenado_sobreposto_r2", 82, [0, 4, 8, 12, 16, 19], [0, 4, 8, 12, 16, 19]),
        # Caso crítico `pos_q0 % 4 == 3`: `pos_q0=83` (`lim_g0=21`, cauda vazia!) e `pos_q1=84` (`lim_g1=21`, cauda={84})!
        ("ordenado_borda_grupo_r3", 83, [0, 5, 10, 15, 20], [0, 5, 10, 15, 20]),
        # Caso crítico `pos_q0 % 4 == 2`: `pos_q0=82` (`lim_g0=20`, cauda={80,81,82}) e `pos_q1=83` (`lim_g1=21`, g=20 válido para q1!)
        ("grupo_novo_em_q1_r2", 82, [2, 7, 11, 19, -1], [2, 7, 11, 19, 20]),
        ("disjunto_ordenado", 84, [0, 2, 4, 6, 8], [1, 3, 5, 7, 9]),
        ("desordenado_com_duplicados_e_invalidos", 85, [15, -1, 3, 15, 99, 7, 0], [7, 15, -1, 0, 20, 3, 88]),
        ("k_top_vazio_r0", 0, [], []),
        ("k_top_vazio_r3", 3, [], []),
    ]
    for nome, pos_q0, tg0, tg1 in cenarios:
        q0 = rng.standard_normal((GQA, D)).astype(np.float32)
        q1 = rng.standard_normal((GQA, D)).astype(np.float32)
        out0, out1, n_g = atencao_par_q8_sim(q0, q1, k_toks, v_toks, tg0, tg1, pos_q0, fim_pos)
        ref0 = atencao_single_ref(q0, k_toks, v_toks, tg0, pos_q0, fim_pos)
        ref1 = atencao_single_ref(q1, k_toks, v_toks, tg1, pos_q0 + 1, fim_pos)
        assert out1 is not None
        assert np.max(np.abs(out0 - ref0)) < 1e-5, f"Falha paridade q0 em {nome}"
        assert np.max(np.abs(out1 - ref1)) < 1e-5, f"Falha paridade q1 em {nome}"
        if nome == "ordenado_sobreposto_r2":
            # 100% de sobreposição -> 6 grupos emitidos (50% menos leituras K/V vs 12 isolados!).
            assert n_g == 6

    # Caso `L` ímpar (`q1` ausente / `tem_q1=False`)
    q0_imp = rng.standard_normal((GQA, D)).astype(np.float32)
    tg0_imp = [1, 4, 9, 14, 18]
    out0_imp, out1_imp, _ = atencao_par_q8_sim(q0_imp, None, k_toks, v_toks, tg0_imp, None, 79, fim_pos)
    ref0_imp = atencao_single_ref(q0_imp, k_toks, v_toks, tg0_imp, 79, fim_pos)
    assert out1_imp is None
    assert np.max(np.abs(out0_imp - ref0_imp)) < 1e-5


def test_prefill_v16_preaquecer_roteamento_moe_idempotente_e_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida `preaquecer_roteamento_moe_prefill` (no-op CPU, flag env, idempotência e formas rocPRIM/GEMM)."""
    import types

    import torch

    monkeypatch.setattr(prefill_mod, "_ROCPRIM_PREAQUECIDO_DEVICES", set())

    # 1. Em CPU é no-op imediato.
    assert prefill_mod.preaquecer_roteamento_moe_prefill(torch, torch.device("cpu")) is False

    # 2. Com env desabilitada (`PREFILL_PREAQUECER_ROCPRIM=0`) é no-op mesmo em device CUDA simulado.
    dev_fake = types.SimpleNamespace(type="cuda", __str__=lambda self: "cuda:0")
    monkeypatch.setenv(prefill_mod.ENV_PREAQUECER_ROCPRIM, "0")
    assert prefill_mod.preaquecer_roteamento_moe_prefill(torch, dev_fake) is False

    # 3. Com env ativa em device CUDA simulado: executa rocPRIM (`topk`/`argsort`/`bincount`/`cumsum`) +
    #    `F.linear` BF16 exatamente 1 vez e fica idempotente na 2ª chamada.
    monkeypatch.setenv(prefill_mod.ENV_PREAQUECER_ROCPRIM, "1")
    chamadas_topk: list[tuple[int, int]] = []
    chamadas_argsort: list[int] = []
    chamadas_linear: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    class _FakeTorch:
        float32 = torch.float32
        bfloat16 = torch.bfloat16

        @staticmethod
        def no_grad():
            return torch.no_grad()

        @staticmethod
        def zeros(shape, dtype=None, device=None):
            return torch.zeros(shape, dtype=dtype, device="cpu")

        @staticmethod
        def topk(x, k, dim=-1, largest=True, sorted=True):
            chamadas_topk.append((int(x.shape[0]), int(k)))
            return torch.topk(x, k=k, dim=dim, largest=largest, sorted=sorted)

        @staticmethod
        def argsort(x, stable=False):
            chamadas_argsort.append(int(x.numel()))
            return torch.argsort(x, stable=stable)

        @staticmethod
        def bincount(x, minlength=0):
            return torch.bincount(x, minlength=minlength)

        @staticmethod
        def cumsum(x, dim=0):
            return torch.cumsum(x, dim=dim)

        class nn:
            class functional:
                @staticmethod
                def linear(x, w):
                    chamadas_linear.append((tuple(x.shape), tuple(w.shape)))
                    return None

    ok1 = prefill_mod.preaquecer_roteamento_moe_prefill(
        _FakeTorch,
        dev_fake,
        tamanhos_l=(32, 64),
        aquecer_gemm_bf16=True,
    )
    assert ok1 is True
    assert chamadas_topk == [(32, prefill_mod.TOPK_MOE_QWEN38), (64, prefill_mod.TOPK_MOE_QWEN38)]
    assert chamadas_argsort == [32 * prefill_mod.TOPK_MOE_QWEN38, 64 * prefill_mod.TOPK_MOE_QWEN38]
    assert len(chamadas_linear) == 22
    assert ((8192, 2560), (16480, 2560)) in chamadas_linear
    assert ((8192, 6144), (2560, 6144)) in chamadas_linear
    assert ((16384, 2560), (16480, 2560)) in chamadas_linear
    assert ((16384, 2560), (13312, 2560)) in chamadas_linear
    assert ((16384, 6144), (2560, 6144)) in chamadas_linear
    assert ((16384, 10240), (324, 10240)) in chamadas_linear
    assert ((16384, 320), (10240, 320)) in chamadas_linear

    # 2ª chamada no mesmo dispositivo deve ser idempotente (nenhuma nova chamada).
    ok2 = prefill_mod.preaquecer_roteamento_moe_prefill(
        _FakeTorch,
        dev_fake,
        tamanhos_l=(32, 64),
        aquecer_gemm_bf16=True,
    )
    assert ok2 is False
    assert len(chamadas_topk) == 2
    assert len(chamadas_linear) == 22


def test_prefill_v18_qsa_despacho_real_hq24_gqa12_e_par_q8_cpu() -> None:
    """Valida em CPU os caminhos realmente compilados e despachados por `mk_qsa_atencao_esparsa_prefill_bf16`:
    - Flash-Next (`HQ=24, HKV=2, GQA=12`): `kernel_qsa_atencao_esparsa_prefill_bf16<12u>` com `grid = ((L+3)//4, 2)`;
    - Qwen4 (`HQ=16, HKV=2, GQA=8`): `kernel_qsa_atencao_esparsa_prefill_bf16_par<8u>` com `grid = ((L+7)//8, 2)`.

    @llmdoc Modelo CPU puro alinhado ao despacho real em `kernels/gfx942/prefill.hip` (sem simular `par<6u>`,
            que não é instanciado nem compilado). Valida bijeção/localidade XCD-8 em `grid.y=2`, orçamento LDS
            real (`Q_LDS_N=8` -> `13.824 B` em `<12u>` e `14.848 B` em `par<8u>`, ambos `<= 16 KiB`) e paridade
            numérica `< 1e-5` de `<12u>` em `HQ=24` sobre entradas finitas. A limitação de `par<8u>` para `v_cache`
            não-finito em `m0 ^ m1` (A2, mantido com `127` VGPRs / `0` spill) está documentada em `prefill_aux.hip`.
    """
    from pathlib import Path
    import numpy as np

    rng = np.random.default_rng(20261218)
    D = 32
    escala = 1.0 / (256.0 ** 0.5)

    # 1. Prova de bijeção e localidade XCD-8 para `grid = (gx, 2)` (`<12u>` em HQ=24 e `par<8u>` em HQ=16) + LDS <= 16 KiB.
    def swizzle_xcd8(wg_id: int, total_wg: int) -> int:
        xcd = wg_id & 7
        slot = wg_id >> 3
        base = total_wg >> 3
        rem = total_wg & 7
        return xcd * base + (xcd if xcd < rem else rem) + slot

    for gx in (1, 3, 7, 16, 64, 4096):
        total_wg = gx * 2
        vistos: set[tuple[int, int]] = set()
        hkv_por_xcd: dict[int, set[int]] = {x: set() for x in range(8)}
        for by in range(2):
            for bx in range(gx):
                wg_id = by * gx + bx
                lin_swz = swizzle_xcd8(wg_id, total_wg)
                hkv = 1 if lin_swz >= gx else 0
                bx_swz = lin_swz - (gx if hkv else 0)
                assert 0 <= hkv < 2 and 0 <= bx_swz < gx
                vistos.add((hkv, bx_swz))
                hkv_por_xcd[wg_id & 7].add(hkv)
        assert len(vistos) == total_wg
        if gx % 8 == 0:
            for xcd in range(4):
                assert hkv_por_xcd[xcd] == {0}
            for xcd in range(4, 8):
                assert hkv_por_xcd[xcd] == {1}

    # Parâmetros LDS conferidos no fonte real `prefill_aux.hip`: Q_REG_N=8 -> Q_LDS_N=8 em `<12u>`.
    fonte_prefill = (Path(__file__).resolve().parents[1] / "kernels" / "gfx942" / "prefill.hip").read_text(encoding="utf-8")
    assert "constexpr uint32_t Q_REG_B = 4u;" in fonte_prefill
    assert "constexpr uint32_t Q_LDS_N = 16u - Q_REG_N;" in fonte_prefill
    lds_q12_bytes = 4 * 4 * (8 * 13 + 4) * 8  # Q_LDS_N=8, Q_LDS_ROW=13, +4 pad
    lds_par_q8_bytes = (4 * 4 * 7 * 16 * 8) + (4 * 32 * 4)
    assert lds_q12_bytes == 13824 <= 16384
    assert lds_par_q8_bytes == 14848 <= 16384

    # 2. Modelo CPU do caminho compilado `<12u>` para Flash-Next (`HQ=24, HKV=2, GQA=12`, `grid.y=2`).
    HQ_FN, HKV, GQA_FN = 24, 2, 12

    def atencao_ref(
        q_all: np.ndarray,
        k_all: np.ndarray,
        v_all: np.ndarray,
        top_g: list[list[int]],
        inicio_pos: int,
        fim_pos: int,
    ) -> np.ndarray:
        L_loc, hq_loc = q_all.shape[0], q_all.shape[1]
        gqa_loc = hq_loc // HKV
        out = np.zeros((L_loc, hq_loc, D), dtype=np.float32)
        for q_idx in range(L_loc):
            pos_q = inicio_pos + q_idx
            lim_g = (pos_q + 1) // 4
            posicoes: list[int] = []
            for g in top_g[q_idx]:
                if 0 <= g < lim_g:
                    for off in range(4):
                        t = g * 4 + off
                        if t <= pos_q and t < fim_pos:
                            posicoes.append(t)
            for t in range(lim_g * 4, min(pos_q + 1, fim_pos)):
                posicoes.append(t)
            if not posicoes:
                continue
            for h in range(hq_loc):
                hkv = h // gqa_loc
                ks = k_all[posicoes, hkv, :]
                vs = v_all[posicoes, hkv, :]
                logits = (q_all[q_idx, h] @ ks.T) * escala
                m = logits.max()
                w = np.exp(logits - m)
                out[q_idx, h] = (w @ vs) / w.sum()
        return out

    def simular_q12_grid_completo(
        q_all: np.ndarray,
        k_all: np.ndarray,
        v_all: np.ndarray,
        top_g: list[list[int]],
        inicio_pos: int,
        fim_pos: int,
    ) -> np.ndarray:
        L_loc = q_all.shape[0]
        k_top = len(top_g[0]) if L_loc > 0 else 0
        gx = (L_loc + 3) // 4
        total_wg = gx * 2
        out = np.full((L_loc, HQ_FN, D), np.nan, dtype=np.float32)
        escritas = np.zeros((L_loc, HQ_FN), dtype=np.int32)
        for by in range(2):
            for bx in range(gx):
                lin_swz = swizzle_xcd8(by * gx + bx, total_wg)
                hkv = 1 if lin_swz >= gx else 0
                bx_swz = lin_swz - (gx if hkv else 0)
                h_ini = hkv * GQA_FN
                for wave in range(4):
                    q_idx = (bx_swz << 2) + wave
                    if q_idx >= L_loc:
                        continue
                    pos_q = inicio_pos + q_idx
                    max_g = (pos_q + 1) >> 2
                    cauda_ini = max_g << 2
                    cauda_len = (pos_q + 1) - cauda_ini
                    tem_cauda = (cauda_len > 0) and (cauda_ini < fim_pos)
                    grupos = [g for g in top_g[q_idx][:k_top] if 0 <= g < max_g]
                    o_acc = np.zeros((GQA_FN, D), dtype=np.float32)
                    m_vec = np.full((GQA_FN,), -np.inf, dtype=np.float32)
                    l_vec = np.zeros((GQA_FN,), dtype=np.float32)

                    blocos: list[tuple[list[int], int]] = []
                    for i in range(0, len(grupos), 4):
                        fat = grupos[i : i + 4]
                        mask = (1 << (len(fat) * 4)) - 1
                        blocos.append((fat + [0] * (4 - len(fat)), mask))
                    if tem_cauda:
                        c_ef = min(cauda_len, fim_pos - cauda_ini)
                        if c_ef > 0:
                            blocos.append(([max_g, 0, 0, 0], (1 << c_ef) - 1))

                    q12 = q_all[q_idx, h_ini : h_ini + GQA_FN]
                    for gids, valid_mask in blocos:
                        k_blk = np.zeros((16, D), dtype=np.float32)
                        v_blk = np.zeros((16, D), dtype=np.float32)
                        for tok in range(16):
                            if (valid_mask >> tok) & 1:
                                slot = (gids[tok >> 2] << 2) + (tok & 3)
                                k_blk[tok] = k_all[slot, hkv]
                                v_blk[tok] = v_all[slot, hkv]
                        s12 = (q12 @ k_blk.T) * escala
                        valid_cols = np.array([bool((valid_mask >> tok) & 1) for tok in range(16)])
                        sv = np.where(valid_cols[None, :], s12, -np.inf)
                        mt = sv.max(axis=1)
                        mn = np.maximum(m_vec, mt)
                        rs = np.where(l_vec != 0.0, np.exp(m_vec - mn), 0.0)
                        pv = np.where(valid_cols[None, :], np.exp(sv - mn[:, None]), 0.0)
                        l_vec = l_vec * rs + pv.sum(axis=1)
                        m_vec = mn
                        o_acc = o_acc * rs[:, None] + pv @ v_blk
                    inv_l = np.where(l_vec > 0.0, 1.0 / l_vec, 0.0)
                    out[q_idx, h_ini : h_ini + GQA_FN] = o_acc * inv_l[:, None]
                    escritas[q_idx, h_ini : h_ini + GQA_FN] += 1
        assert np.all(escritas == 1), "Cada par (q, h) de 0..23 deve ser escrito exatamente 1 vez!"
        return out

    fim_pos = 160
    k_all = rng.standard_normal((fim_pos, HKV, D)).astype(np.float32)
    v_all = rng.standard_normal((fim_pos, HKV, D)).astype(np.float32)
    k_all[:, 1, :] += 3.0
    v_all[:, 1, :] -= 5.0

    cenarios_flash = [
        ("L10_r0_sobreposto", 10, 80, [[0, 2, 5, 10, 15, 19]] * 10),
        ("L9_impar_r1_variado", 9, 81, [
            [0, 3, 6, 11, 18], [0, 3, 7, 11, 18], [0, 3, 7, 12, 20],
            [1, 4, 8, 13, 20], [1, 4, 8, 14, 21], [2, 5, 9, 15, 21],
            [2, 5, 10, 16, 21], [2, 5, 10, 17, 22], [3, 6, 11, 18, 22],
        ]),
        ("L5_impar_r3_cauda_vazia", 5, 83, [
            [0, 5, 10, 15, 20], [0, 5, 10, 15, 20], [0, 5, 10, 16, 21],
            [0, 5, 10, 16, 21], [0, 5, 10, 17, 21],
        ]),
        ("L3_k_top_vazio", 3, 0, [[], [], []]),
        ("L1_unico_token", 1, 83, [[0, 4, 12, 19]]),
    ]
    for nome, L_loc, ini_pos, tgs in cenarios_flash:
        q_all = rng.standard_normal((L_loc, HQ_FN, D)).astype(np.float32)
        got = simular_q12_grid_completo(q_all, k_all, v_all, tgs, ini_pos, fim_pos)
        ref = atencao_ref(q_all, k_all, v_all, tgs, ini_pos, fim_pos)
        assert np.isfinite(got).all(), f"NaN/Inf detectado em {nome}"
        assert np.max(np.abs(got - ref)) < 1e-5, f"Divergência <12u> HQ=24 em {nome}"


def test_prefill_v17_hc_injetar_norm_paridade_e_despacho_hip(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida fusão `HC_INJETAR + HC_NORM` (`_hc_injetar_e_norm`), despacho HIP e `_obter_peso_bf16_pequeno_cache`.

    @param monkeypatch Fixture pytest para simular `prefill_aux.so` com e sem `mk_hc_injetar_norm_bf16`.
    @llmdoc Confirma paridade bit-exata entre `hc_injetar` + `hc_norm` e `hc_injetar_norm`, despacho fundido
            eliminando `mk_hc_norm_bf16` nas transições internas, recuo limpo quando o símbolo aditivo está ausente
            (retrocompatibilidade ABI v5/v6) e cache `weakref.finalize` de `A_log`/`dt_bias`.
    """
    import gc
    import types
    import weakref

    torch = pytest.importorskip("torch")
    torch.manual_seed(20261217)
    L = 6
    H = prefill_mod.OCULTO_QWEN38
    R = prefill_mod.HC_RAMOS

    x_ini = torch.randn((L, R * H), dtype=torch.bfloat16)
    out_bloco = torch.randn((L, H), dtype=torch.bfloat16)
    raw = torch.randn((L, R), dtype=torch.bfloat16)
    w_norm = torch.randn((R * H,), dtype=torch.bfloat16) * 0.1
    w_down = torch.randn((320, R * H), dtype=torch.bfloat16) * 0.02
    w_up = torch.randn((R * H, 320), dtype=torch.bfloat16) * 0.02
    w_inj = torch.randn((R, R * H), dtype=torch.bfloat16) * 0.02

    # 1. Paridade CPU exata entre `_hc_injetar` + `_hc_misturar` padrão vs `normed_precomputado`.
    monkeypatch.setattr(prefill_mod, "_obter_lib_prefill_hip", lambda *a, **kw: None)
    x_ref = prefill_mod._hc_injetar(torch, x_ini.clone(), out_bloco, raw)
    mixed_ref, raw_ref = prefill_mod._hc_misturar(torch, x_ref, w_norm, w_down, w_up, w_inj)
    normed_pre = prefill_mod._gemma_rmsnorm(torch, x_ref.view(L, R, H), w_norm.view(1, R, H)).view(L, R * H)
    mixed_pre, raw_pre = prefill_mod._hc_misturar(
        torch, x_ref, w_norm, w_down, w_up, w_inj, normed_precomputado=normed_pre
    )
    assert torch.equal(mixed_ref, mixed_pre)
    assert raw_ref is not None and raw_pre is not None and torch.equal(raw_ref, raw_pre)

    # 2. Despacho HIP simulado: com `mk_hc_injetar_norm_bf16`, `_hc_injetar_e_norm` chama o kernel fundido
    #    e `_hc_misturar(..., normed_precomputado=normed_prox)` pula 100% `mk_hc_norm_bf16`!
    class _FakeCudaTensor:
        def __init__(self, t: Any) -> None:
            self._t = t
            self.shape = t.shape
            self.dtype = t.dtype
            self.device = t.device
            self.ndim = t.ndim
            self.is_cuda = True

        def is_contiguous(self) -> bool:
            return True

        def contiguous(self) -> _FakeCudaTensor:
            return self

        def data_ptr(self) -> int:
            return int(self._t.data_ptr())

        def numel(self) -> int:
            return int(self._t.numel())

    chamadas: list[str] = []
    lib_com_fusao = types.SimpleNamespace(
        mk_hc_injetar_norm_bf16=lambda *a: (chamadas.append("injetar_norm"), 0)[1],
        mk_hc_injetar_inplace_bf16=lambda *a: (chamadas.append("injetar"), 0)[1],
        mk_hc_norm_bf16=lambda *a: (chamadas.append("norm"), 0)[1],
        mk_hc_silu_div4_inplace_bf16=lambda *a: (chamadas.append("silu"), 0)[1],
        mk_hc_mix_bf16=lambda *a: (chamadas.append("mix"), 0)[1],
    )
    lib_legada = types.SimpleNamespace(
        mk_hc_injetar_inplace_bf16=lambda *a: (chamadas.append("injetar"), 0)[1],
        mk_hc_norm_bf16=lambda *a: (chamadas.append("norm"), 0)[1],
        mk_hc_silu_div4_inplace_bf16=lambda *a: (chamadas.append("silu"), 0)[1],
        mk_hc_mix_bf16=lambda *a: (chamadas.append("mix"), 0)[1],
    )
    fake_stream = types.SimpleNamespace(cuda_stream=0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: fake_stream)
    empty_like_orig = torch.empty_like
    empty_orig = torch.empty
    linear_orig = torch.nn.functional.linear
    cat_orig = torch.cat

    def _desembrulhar(t: Any) -> Any:
        return t._t if isinstance(t, _FakeCudaTensor) else t

    with (
        mock.patch.object(torch, "empty_like", side_effect=lambda t: _FakeCudaTensor(empty_like_orig(_desembrulhar(t)))),
        mock.patch.object(torch, "empty", side_effect=lambda *a, **kw: _FakeCudaTensor(empty_orig(*a, **kw))),
        mock.patch.object(torch, "cat", side_effect=lambda ts, dim=0: _FakeCudaTensor(cat_orig([_desembrulhar(x) for x in ts], dim=dim))),
        mock.patch.object(
            torch.nn.functional,
            "linear",
            side_effect=lambda inp, w, b=None: _FakeCudaTensor(linear_orig(_desembrulhar(inp), _desembrulhar(w), b)),
        ),
    ):
        fx = _FakeCudaTensor(x_ini.clone())
        fo = _FakeCudaTensor(out_bloco)
        fr = _FakeCudaTensor(raw)
        fwn = _FakeCudaTensor(w_norm)
        fwd = _FakeCudaTensor(w_down)
        fwu = _FakeCudaTensor(w_up)
        fwi = _FakeCudaTensor(w_inj)
        # Habilita slicing em `_FakeCudaTensor` para `down_inj[:, :n_down]`
        _FakeCudaTensor.__getitem__ = lambda self, idx: _FakeCudaTensor(self._t[idx])  # type: ignore[method-assign]

        monkeypatch.setattr(prefill_mod, "_obter_lib_prefill_hip", lambda *a, **kw: lib_com_fusao)
        x_f, normed_f = prefill_mod._hc_injetar_e_norm(torch, fx, fo, fr, fwn)
        assert normed_f is not None
        _ = prefill_mod._hc_misturar(torch, x_f, fwn, fwd, fwu, fwi, normed_precomputado=normed_f)
        assert chamadas == ["injetar_norm", "silu", "mix"]

        # Sem o export aditivo (ABI v5/v6 legada): recua para `injetar` + `norm` normalmente.
        chamadas.clear()
        monkeypatch.setattr(prefill_mod, "_obter_lib_prefill_hip", lambda *a, **kw: lib_legada)
        x_l, normed_l = prefill_mod._hc_injetar_e_norm(torch, fx, fo, fr, fwn)
        assert normed_l is None
        _ = prefill_mod._hc_misturar(torch, x_l, fwn, fwd, fwu, fwi, normed_precomputado=normed_l)
        assert chamadas == ["injetar", "norm", "silu", "mix"]

    # 3. Cache `_obter_peso_bf16_pequeno_cache` (`A_log`/`dt_bias` `[48]`): reuso, invalidação `.copy_()` e evicção GC.
    monkeypatch.setattr(prefill_mod, "_CACHE_PESO_BF16_PEQUENO", {})
    w_f32 = torch.randn((48,), dtype=torch.float32)
    b1 = prefill_mod._obter_peso_bf16_pequeno_cache(torch, w_f32)
    b2 = prefill_mod._obter_peso_bf16_pequeno_cache(torch, w_f32)
    assert b1 is b2 and b1.dtype == torch.bfloat16
    assert torch.equal(b1, w_f32.to(dtype=torch.bfloat16))
    novo = torch.randn((48,), dtype=torch.float32) + 5.0
    w_f32.copy_(novo)
    b3 = prefill_mod._obter_peso_bf16_pequeno_cache(torch, w_f32)
    assert b3 is not b1 and torch.equal(b3, novo.to(dtype=torch.bfloat16))
    ref_b3 = weakref.ref(b3)
    del b1, b2, b3, w_f32
    gc.collect()
    assert len(prefill_mod._CACHE_PESO_BF16_PEQUENO) == 0
    assert ref_b3() is None


def test_prefill_v17_gdn_prep_swizzle_e_conv1d_vec8_paridade_cpu() -> None:
    """Valida swizzle 0-conflito de `gdn_wy_prep_inv_attn_bf16` (16 KiB `Occ=4`) e `conv1d_silu_bf16_vec8`.

    @llmdoc Prova em CPU:
            1) `swz_col(r, c) = (c ^ (r & 15)) ^ (((c ^ (r >> 2)) & 1) << 4)` é bijeção em `0..63`, sem conflito
               de banco em TODOS os acessos de linha (Passo 2), coluna (`off16=0..15`, Estágios 1..4) e leitura
               MFMA `lds[row][swz_col(row, col)]`, preservando inversão unitária exata 64×64 e `CS < 64` sem `lds_tmp`;
            2) `kernel_gdn_conv1d_silu_bf16_vec8` (`T_BLK=32`, `uint4` 8 canais/lane) produz exatamente a mesma
               saída e `hist_out` da referência escalar para `L in {1, 2, 3, 4, 33, 64}`.
    """
    import numpy as np

    def swz_col(r: int, c: int) -> int:
        return (c ^ (r & 15)) ^ (((c ^ (r >> 2)) & 1) << 4)

    # 1a. Bijeção por linha e 0 conflito de banco em acesso por linha (`c=0..63`) e por coluna (`r=b+0..15`, `c` fixo).
    for r in range(64):
        cols = [swz_col(r, c) for c in range(64)]
        assert sorted(cols) == list(range(64)), f"swz_col não bijetivo na linha {r}"
        # Quarter-wave (16 lanes consecutivas em c): 16 bancos distintos.
        for g in range(4):
            bancos = {(r * 64 + swz_col(r, g * 16 + i)) % 32 for i in range(16)}
            assert len(bancos) == 16
    for c in range(64):
        # 16 linhas consecutivas (qualquer bloco 16×16): 16 bancos distintos!
        for b0 in (0, 16, 32, 48):
            bancos_col = {(r * 64 + swz_col(r, c)) % 32 for r in range(b0, b0 + 16)}
            assert len(bancos_col) == 16, f"Conflito de banco na coluna c={c}, b0={b0}"

    # 1b. Simulação do staging in-place em `lds[64][64]` (ZERO `lds_tmp`) para `CS=64` e `CS=37` (cauda < 64).
    rng = np.random.default_rng(1702)
    for CS in (64, 37, 17):
        L_mat = np.eye(64, dtype=np.float32)
        for i in range(1, CS):
            for j in range(i):
                L_mat[i, j] = rng.uniform(-0.15, 0.15)
        lds = np.zeros((64, 64), dtype=np.float32)
        for i in range(64):
            for j in range(i + 1):
                lds[i, swz_col(i, j)] = L_mat[i, j]
        # Estágio 1: inversão dos 4 blocos diagonais 16×16 (armazena transposto no triângulo superior do bloco).
        for s in range(4):
            b0 = s * 16
            for i_loc in range(1, 16):
                gi = b0 + i_loc
                for off16 in range(i_loc):
                    gj = b0 + off16
                    acc = lds[gi, swz_col(gi, gj)]
                    for k in range(off16 + 1, i_loc):
                        gk = b0 + k
                        acc += lds[gi, swz_col(gi, gk)] * lds[gj, swz_col(gj, gk)]
                    lds[gj, swz_col(gj, gi)] = -acc

        def extrair_t(bi: int, bj: int) -> np.ndarray:
            M = np.zeros((16, 16), dtype=np.float32)
            for i in range(16):
                for j in range(16):
                    if bi == bj:
                        M[i, j] = 1.0 if i == j else (lds[bj * 16 + j, swz_col(bj * 16 + j, bi * 16 + i)] if i > j else 0.0)
                    else:
                        M[i, j] = lds[bj * 16 + j, swz_col(bj * 16 + j, bi * 16 + i)]
            return M

        def extrair_l(bi: int, bj: int) -> np.ndarray:
            return np.array(
                [[lds[bi * 16 + i, swz_col(bi * 16 + i, bj * 16 + j)] for j in range(16)] for i in range(16)],
                dtype=np.float32,
            )

        def gravar_t_upper(bi: int, bj: int, M: np.ndarray) -> None:
            # Grava M^T no bloco superior `(bj, bi)` sem colidir com a metade inferior `(bi, bj)`!
            for i in range(16):
                for j in range(16):
                    lds[bj * 16 + j, swz_col(bj * 16 + j, bi * 16 + i)] = M[i, j]

        # Estágio 2: subdiagonais `(1,0)`, `(2,1)`, `(3,2)`.
        for br, bc in ((1, 0), (2, 1), (3, 2)):
            m_acc = -(extrair_l(br, bc) @ extrair_t(bc, bc))
            gravar_t_upper(br, bc, extrair_t(br, br) @ m_acc)
        # Estágio 3: distância 2 `(2,0)` e `(3,1)`.
        for br, bc in ((2, 0), (3, 1)):
            m_acc = -(extrair_l(br, bc) @ extrair_t(bc, bc) + extrair_l(br, bc + 1) @ extrair_t(bc + 1, bc))
            gravar_t_upper(br, bc, extrair_t(br, br) @ m_acc)
        # Estágio 4: bloco `(3,0)`.
        m_acc = -(
            extrair_l(3, 0) @ extrair_t(0, 0)
            + extrair_l(3, 1) @ extrair_t(1, 0)
            + extrair_l(3, 2) @ extrair_t(2, 0)
        )
        gravar_t_upper(3, 0, extrair_t(3, 3) @ m_acc)

        T_rec = np.eye(CS, dtype=np.float32)
        for i in range(1, CS):
            for j in range(i):
                T_rec[i, j] = lds[j, swz_col(j, i)]
        prod = T_rec @ L_mat[:CS, :CS]
        assert np.max(np.abs(prod - np.eye(CS, dtype=np.float32))) < 1e-5, f"Inversão incorreta em CS={CS}"

    # 2. Paridade `conv1d_silu_bf16_vec8` (`T_BLK=32`, 8 canais/lane) vs referência escalar em `L in {1, 2, 3, 4, 33, 64}`.
    C = 32  # múltiplo de 8 canais
    STRIDE = 48
    w_conv = rng.standard_normal((C, 4)).astype(np.float32) * 0.2
    for L in (1, 2, 3, 4, 33, 64):
        qkvzba = rng.standard_normal((L, STRIDE)).astype(np.float32)
        hist_in = rng.standard_normal((C, 3)).astype(np.float32)
        # Referência escalar
        out_ref = np.zeros((L, C), dtype=np.float32)
        for t in range(L):
            for c in range(C):
                s = 0.0
                for k in range(4):
                    idx = t - (3 - k)
                    v = hist_in[c, 3 + idx] if idx < 0 else qkvzba[idx, c]
                    s += v * w_conv[c, k]
                out_ref[t, c] = s / (1.0 + np.exp(-s))
        hist_ref = np.zeros((C, 3), dtype=np.float32)
        for c in range(C):
            for k in range(3):
                idx = L - 3 + k
                hist_ref[c, k] = hist_in[c, 3 + idx] if idx < 0 else qkvzba[idx, c]

        # Simulação `vec8` em blocos `T_BLK=32` com janela deslizante `x0, x1, x2, x3` por grupo de 8 canais.
        out_v8 = np.zeros((L, C), dtype=np.float32)
        hist_v8 = np.zeros((C, 3), dtype=np.float32)
        for t_blk in range(0, L, 32):
            t_fim = min(t_blk + 32, L)
            for c0 in range(0, C, 8):
                sl = slice(c0, c0 + 8)
                x0 = hist_in[sl, 0].copy() if t_blk < 3 else qkvzba[t_blk - 3, sl].copy()
                x1 = hist_in[sl, 1].copy() if t_blk < 2 else qkvzba[t_blk - 2, sl].copy()
                x2 = hist_in[sl, 2].copy() if t_blk < 1 else qkvzba[t_blk - 1, sl].copy()
                if t_blk == 1:
                    x0 = hist_in[sl, 1].copy()
                    x1 = hist_in[sl, 2].copy()
                    x2 = qkvzba[0, sl].copy()
                elif t_blk == 2:
                    x0 = hist_in[sl, 2].copy()
                    x1 = qkvzba[0, sl].copy()
                    x2 = qkvzba[1, sl].copy()
                for t in range(t_blk, t_fim):
                    x3 = qkvzba[t, sl]
                    acc = x0 * w_conv[sl, 0] + x1 * w_conv[sl, 1] + x2 * w_conv[sl, 2] + x3 * w_conv[sl, 3]
                    out_v8[t, sl] = acc / (1.0 + np.exp(-acc))
                    x0, x1, x2 = x1, x2, x3
                if t_fim == L:
                    hist_v8[sl, 0] = x0
                    hist_v8[sl, 1] = x1
                    hist_v8[sl, 2] = x2
        assert np.max(np.abs(out_v8 - out_ref)) < 1e-6, f"Falha paridade conv1d_vec8 em L={L}"
        assert np.max(np.abs(hist_v8 - hist_ref)) == 0.0, f"Falha paridade hist_out em L={L}"


def test_prefill_v19_alavanca1_pack2_bf16_e_reducao_wave64_dpp_cpu() -> None:
    """Valida paridade bit-exata de `pack2_f32_para_bf16_rne` e `reduzir_soma_wave64` DPP+readlane (Alavanca 1).

    @llmdoc Prova em CPU (zero GPU) que:
            1) `pack2_f32_para_bf16_rne(f0, f1)` coincide bit a bit com `f32_para_bf16_rne(f0) | (f32_para_bf16_rne(f1)<<16)`
               em normais, subnormais, ±0, ±inf, NaNs (sNaN/qNaN negativos e positivos) e empates exatos RNE;
            2) `reduzir_soma_wave64` via `reduzir_soma_16` + `(g0+g2)+(g1+g3)` coincide com a soma FP32 exata de 64 lanes.
    """
    import math
    import struct
    import numpy as np

    def f32_para_bf16_rne(x: float) -> int:
        bits = struct.unpack("<I", struct.pack("<f", x))[0]
        if (bits & 0x7FFFFFFF) > 0x7F800000:
            return 0x7FC0
        lsb = (bits >> 16) & 1
        bits = (bits + 0x7FFF + lsb) & 0xFFFFFFFF
        return (bits >> 16) & 0xFFFF

    def pack2_f32_para_bf16_rne(f0: float, f1: float) -> int:
        u0 = struct.unpack("<I", struct.pack("<f", f0))[0]
        u1 = struct.unpack("<I", struct.pack("<f", f1))[0]
        u0 = (u0 + 0x7FFF + ((u0 >> 16) & 1)) & 0xFFFFFFFF
        u1 = (u1 + 0x7FFF + ((u1 >> 16) & 1)) & 0xFFFFFFFF
        if math.isnan(f0):
            u0 = 0x7FC00000
        if math.isnan(f1):
            u1 = 0x7FC00000
        # __builtin_amdgcn_perm(u1, u0, 0x07060302u) extrai bytes [3:2] de u0 nos bits 0..15 e [3:2] de u1 nos bits 16..31.
        return ((u0 >> 16) & 0xFFFF) | (((u1 >> 16) & 0xFFFF) << 16)

    def bits_to_f32(u: int) -> float:
        return struct.unpack("<f", struct.pack("<I", u))[0]

    especiais = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        float("inf"),
        float("-inf"),
        float("nan"),
        bits_to_f32(0x7FC00001),
        bits_to_f32(0xFFC00001),
        bits_to_f32(0x7F800001),  # sNaN
        bits_to_f32(0xFFFFFFFF),  # -qNaN máximo
        bits_to_f32(0x3F808000),  # empate exato RNE -> par (0)
        bits_to_f32(0x3F818000),  # empate exato RNE -> par (+1)
        bits_to_f32(0x3F808001),  # logo acima do meio
        bits_to_f32(0x3F807FFF),  # logo abaixo do meio
        bits_to_f32(0x00000001),  # menor subnormal
        bits_to_f32(0x7F7FFFFF),  # FLT_MAX -> overflow BF16 (+inf)
        bits_to_f32(0xFF7FFFFF),  # -FLT_MAX -> overflow BF16 (-inf)
    ]
    rng = np.random.default_rng(1901)
    especiais.extend(float(v) for v in rng.standard_normal(64).astype(np.float32))
    for i, f0 in enumerate(especiais):
        f1 = especiais[(i * 7 + 3) % len(especiais)]
        ref = f32_para_bf16_rne(f0) | (f32_para_bf16_rne(f1) << 16)
        got = pack2_f32_para_bf16_rne(f0, f1)
        assert got == ref, f"Divergência pack2 em ({f0}, {f1}): got={got:#x} ref={ref:#x}"

    # Validação da árvore `reduzir_soma_wave64` DPP+readlane sobre 64 lanes.
    xs = rng.standard_normal((16, 64)).astype(np.float32)
    for row in xs:
        g = [np.float32(row[k * 16 : (k + 1) * 16].sum()) for k in range(4)]
        got_tot = np.float32(np.float32(g[0] + g[2]) + np.float32(g[1] + g[3]))
        ref_tot = np.float32(row.sum())
        assert abs(float(got_tot) - float(ref_tot)) < 1e-5


def test_prefill_v19_alavanca2_swizzle_xcd8_e_lds_p_xor_zero_conflito_cpu() -> None:
    """Prova exaustiva da bijeção XCD-8 contígua por `(hkv, q)` e do transposto `lds_p` XOR 0-conflito (Alavanca 2).

    @llmdoc Valida em CPU:
            1) Bijeção exata e localidade contígua XCD-8 em `kernel_qsa_atencao_esparsa_prefill_bf16<12u>` e `_par<8u>`
               para comprimentos `L` ímpares, primos, pequenos e longos (até `16384`);
            2) Transposto `lds_p[16][16]` com `p_col_swz = off16 ^ (grupo << 2)` e `p_blk_swz = grupo ^ (off16 >> 2)`:
               100% bit-exato contra os 8 `__shfl` anteriores, 32/32 bancos LDS distintos em `ds_read_b64` (0 conflito)
               e orçamento total LDS `13824 + 512 + 2048 == 16384 B` (`Occ=4`).
    """
    def swizzle_xcd8(wg_id: int, total_wg: int) -> int:
        xcd = wg_id & 7
        slot = wg_id >> 3
        base = total_wg >> 3
        rem = total_wg & 7
        return xcd * base + (xcd if xcd < rem else rem) + slot

    # 1. Prova exaustiva de bijeção e contiguidade por XCD para <12u> (4 q/CTA) e _par<8u> (8 q/CTA).
    for q_por_cta in (4, 8):
        for L in (1, 3, 5, 7, 13, 31, 32, 65, 128, 513, 4096, 8192, 16384):
            gx = (L + q_por_cta - 1) // q_por_cta
            total_wg = gx * 2
            vistos: set[tuple[int, int]] = set()
            por_xcd: dict[int, list[tuple[int, int]]] = {x: [] for x in range(8)}
            for by in range(2):
                for bx in range(gx):
                    wg_id = by * gx + bx
                    lin = swizzle_xcd8(wg_id, total_wg)
                    hkv = 1 if lin >= gx else 0
                    bx_swz = lin - (gx if hkv else 0)
                    assert 0 <= hkv < 2 and 0 <= bx_swz < gx
                    vistos.add((hkv, bx_swz))
                    por_xcd[wg_id & 7].append((hkv, bx_swz))
            assert len(vistos) == total_wg
            # Em todos os múltiplos de 8 (`gx % 8 == 0`), cada XCD processa 1 único `hkv` e uma faixa estritamente contígua de `bx_swz`!
            if gx % 8 == 0:
                for xcd in range(8):
                    itens = por_xcd[xcd]
                    hkvs = {h for h, _ in itens}
                    bxs = [b for _, b in itens]
                    assert len(hkvs) == 1
                    assert bxs == list(range(bxs[0], bxs[0] + len(bxs)))

    # 2. Prova bit-exata e 0-conflito de banco do transposto `lds_p[16][16]` em `<12u>`.
    # Matriz P[row=0..15][col=0..15] com valores únicos identificáveis `row*256 + col`.
    P = [[row * 256 + col for col in range(16)] for row in range(16)]
    lds_p = [[0 for _ in range(16)] for _ in range(16)]

    # Escrita pelo produtor (`lane = grupo*16 + off16`): `p_bf[r] = P[4*grupo + r][off16]`.
    for lane in range(64):
        grupo = lane >> 4
        off16 = lane & 15
        p_col_swz = off16 ^ (grupo << 2)
        for r in range(4):
            lds_p[4 * grupo + r][p_col_swz] = P[4 * grupo + r][off16]

    # Leitura pelo consumidor (`lane = grupo*16 + off16`): `a_p = [P[off16][4*grupo + 0..3]]`.
    for grupo in range(4):
        bancos_lidos: set[int] = set()
        for off16 in range(16):
            p_blk_swz = grupo ^ (off16 >> 2)
            # Cada bloco `uint64_t` ocupa 4 halfs = 8 bytes = 2 bancos consecutivos de 4 bytes.
            byte_off = (off16 * 16 + p_blk_swz * 4) * 2
            dw_off = byte_off // 4
            bancos_lidos.add(dw_off % 32)
            bancos_lidos.add((dw_off + 1) % 32)
            lido = lds_p[off16][p_blk_swz * 4 : p_blk_swz * 4 + 4]
            esperado = [P[off16][4 * grupo + c] for c in range(4)]
            assert lido == esperado, f"Divergência lds_p em grupo={grupo}, off16={off16}: {lido} != {esperado}"
        assert len(bancos_lidos) == 32, f"Conflito de banco em ds_read_b64 (grupo={grupo}): {len(bancos_lidos)}/32 bancos"

    # Confirma orçamento total LDS de `<12u>` <= 16.384 B (`Occ=4`).
    lds_total_q12 = (4 * 4 * (8 * 13 + 4) * 8) + (4 * 16 * 4) + (4 * 16 * 4) + (4 * 16 * 16 * 2)
    assert lds_total_q12 == 16384


def test_prefill_v19_alavanca3_roteamento_moe_abi7_paridade_e_fallback_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida paridade exata de `topk_softmax_hist_bf16`, `mapear_ordem_fp32`, `construir_tarefas_hist_i32` e despacho ABI v7 vs v6.

    @param monkeypatch Fixture pytest para simular `prefill_aux.so` ABI v7 e ABI v6 sem tocar GPU.
    @llmdoc Prova em CPU:
            1) Bijeção/monotonicidade de `bf16_para_ord16_topk` e `ord16_topk_para_f32` em TODOS os 65.536 valores BF16;
            2) Paridade 100% exata de `topk_ids` (incluindo empates, `-0.0/+0.0`, `±inf`), `topk_w` (`< 1e-6`),
               `cnts_E`, `tok_ord`, `w_ord` e tarefas `BM=64` contra PyTorch para Flash (`E=512,K=10,stride=513`) e
               Qwen4 (`E=256,K=8,stride=1281`);
            3) Despacho simulado em `_aplicar_bloco_moe`: ABI v7 usa os 3 símbolos fundidos (0 `torch.topk`/`bincount`/
               `cumsum`), enquanto ABI v6 recua automaticamente para o caminho legado.
    """
    import math
    import struct
    import types
    import numpy as np

    torch = pytest.importorskip("torch")

    def bf16_to_f32(b: int) -> float:
        return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]

    def bf16_para_ord16_topk(b: int) -> int:
        if (b & 0x7FFF) > 0x7F80:
            return 0xFFFF
        if b == 0x8000:
            b = 0x0000
        return ((~b) & 0xFFFF) if (b & 0x8000) else ((b ^ 0x8000) & 0xFFFF)

    def ord16_topk_para_f32(ord16: int) -> float:
        if ord16 == 0xFFFF:
            return float("nan")
        b = ((ord16 ^ 0x8000) & 0xFFFF) if ord16 >= 0x8000 else ((~ord16) & 0xFFFF)
        return bf16_to_f32(b)

    # 1. Prova exaustiva sobre TODOS os 65.536 padrões de 16 bits BF16.
    finitos_e_inf: list[tuple[float, int]] = []
    for b in range(65536):
        ord16 = bf16_para_ord16_topk(b)
        assert ord16 > 0, f"ord16 colidiu com sentinela 0 em b={b:#06x}"
        val = bf16_to_f32(b)
        rec = ord16_topk_para_f32(ord16)
        if math.isnan(val):
            assert ord16 == 0xFFFF and math.isnan(rec)
        else:
            assert rec == val, f"Inversa incorreta para b={b:#06x}: {rec} != {val}"
            finitos_e_inf.append((val, ord16))
    # Verifica monotonicidade estrita entre valores distintos (`val1 < val2 => ord1 < ord2`, `val1 == val2 => ord1 == ord2`).
    finitos_e_inf.sort(key=lambda par: (par[0], par[1]))
    for (v1, o1), (v2, o2) in zip(finitos_e_inf, finitos_e_inf[1:]):
        if v1 < v2:
            assert o1 < o2, f"Quebra de monotonicidade: {v1} ({o1:#x}) vs {v2} ({o2:#x})"
        else:
            assert o1 == o2, f"Valores iguais com ord16 distintos: {v1} ({o1:#x} vs {o2:#x})"

    # 2. Modelo fiel de `kernel_moe_prefill_topk_softmax_hist_bf16` + `mapear_ordem` + `construir_tarefas_hist_i32`.
    def simular_roteamento_abi7(proj_bf16: Any, E: int, K: int) -> tuple[Any, Any, Any, Any, Any, list[tuple[int, int, int]]]:
        L_loc = int(proj_bf16.shape[0])
        bruto_u16 = proj_bf16[:, :E].contiguous().view(torch.uint16).numpy()
        ids_out = np.zeros((L_loc, K), dtype=np.int32)
        w_out = np.zeros((L_loc, K), dtype=np.float32)
        cnts_out = np.zeros((E,), dtype=np.int32)
        for tok in range(L_loc):
            chaves = [(bf16_para_ord16_topk(int(bruto_u16[tok, e])) << 16) | (0xFFFF - e) for e in range(E)]
            sel_ids: list[int] = []
            sel_vals: list[float] = []
            for _ in range(K):
                best = max(chaves)
                best_eid = 0xFFFF - (best & 0xFFFF)
                sel_ids.append(best_eid)
                sel_vals.append(ord16_topk_para_f32(best >> 16))
                chaves[best_eid] = 0
            max_v = sel_vals[0]
            exps = np.exp(np.array(sel_vals, dtype=np.float32) - np.float32(max_v))
            ws = exps / np.float32(exps.sum())
            ids_out[tok] = sel_ids
            w_out[tok] = ws
            for eid in sel_ids:
                cnts_out[eid] += 1

        topk_ids_t = torch.from_numpy(ids_out)
        topk_w_t = torch.from_numpy(w_out)
        cnts_t = torch.from_numpy(cnts_out)
        ordem_e = torch.argsort(topk_ids_t.reshape(-1), stable=False)
        flat_w = topk_w_t.reshape(-1)
        tok_ord = torch.tensor([int(idx) // K for idx in ordem_e.tolist()], dtype=torch.int64)
        w_ord = torch.tensor([float(flat_w[int(idx)]) for idx in ordem_e.tolist()], dtype=torch.float32)

        tarefas: list[tuple[int, int, int]] = []
        acc_ini = 0
        for e in range(E):
            c = int(cnts_out[e])
            if c > 0:
                nb = (c + 63) >> 6
                for b in range(nb):
                    m0 = acc_ini + b * 64
                    rem = c - b * 64
                    tarefas.append((e, m0, min(64, rem)))
                acc_ini += c
        return topk_ids_t, topk_w_t, cnts_t, tok_ord, w_ord, tarefas

    torch.manual_seed(20261219)
    for E, K, stride in ((512, 10, 513), (256, 8, 1281)):
        L_loc = 19
        proj = torch.randn((L_loc, stride), dtype=torch.bfloat16)
        # Injeta empates deliberados, -0.0/+0.0 e -inf para estressar desempate por menor índice.
        proj[0, 5] = torch.tensor(1.5, dtype=torch.bfloat16)
        proj[0, 17] = torch.tensor(1.5, dtype=torch.bfloat16)
        proj[0, 130] = torch.tensor(1.5, dtype=torch.bfloat16)
        proj[1, :E] = torch.tensor(-0.0, dtype=torch.bfloat16)
        proj[1, 3] = torch.tensor(0.0, dtype=torch.bfloat16)
        proj[2, :E] = torch.tensor(float("-inf"), dtype=torch.bfloat16)
        proj[2, 100] = torch.tensor(-2.0, dtype=torch.bfloat16)
        proj[2, 20] = torch.tensor(-2.0, dtype=torch.bfloat16)

        ref_logits = proj[:, :E].float()
        # `torch.topk` em CPU usa `nth_element` instável em empates; a ordem canônica determinística de `router.h:63-88`
        # (maior valor; em empate, menor índice) corresponde a `argsort(..., descending=True, stable=True)[:, :K]`.
        ref_ids_estavel = torch.argsort(ref_logits, dim=-1, descending=True, stable=True)[:, :K]
        ref_vals_estavel = torch.gather(ref_logits, 1, ref_ids_estavel)
        ref_vals_topk, _ = torch.topk(ref_logits, k=K, dim=-1, largest=True, sorted=True)
        ref_w = torch.softmax(ref_vals_estavel, dim=-1)
        ref_flat_e = ref_ids_estavel.reshape(-1)
        ref_cnts = torch.bincount(ref_flat_e, minlength=E)
        ref_inis = torch.cumsum(ref_cnts, dim=0) - ref_cnts

        got_ids, got_w, got_cnts, got_tok_ord, got_w_ord, got_tarefas = simular_roteamento_abi7(proj, E, K)
        assert torch.equal(got_ids.to(torch.int64), ref_ids_estavel), f"Divergência topk_ids determinístico em E={E}, K={K}"
        got_vals_chk = torch.gather(ref_logits, 1, got_ids.to(torch.int64))
        assert torch.equal(got_vals_chk, ref_vals_topk), f"Divergência topk_vals vs torch.topk em E={E}, K={K}"
        assert torch.equal(got_cnts.to(torch.int64), ref_cnts), f"Divergência cnts em E={E}, K={K}"
        # Confirma desempate exato por menor índice nas linhas injetadas.
        assert got_ids[1].tolist() == list(range(K))
        assert got_ids[2, 0].item() == 20 and got_ids[2, 1].item() == 100
        # Compara pesos softmax (ignorando posições NaN caso existam em linhas só -inf).
        mask_fin = torch.isfinite(ref_w)
        assert torch.equal(torch.isnan(got_w), torch.isnan(ref_w))
        if mask_fin.any():
            assert float(torch.max(torch.abs(got_w[mask_fin] - ref_w[mask_fin]))) < 1e-6

        # Em entradas sem empates no top-K, `got_ids` coincide 100% diretamente com `torch.topk(..., largest=True, sorted=True)`.
        proj_unicos = torch.zeros((4, stride), dtype=torch.bfloat16)
        top_vals_unicos = torch.tensor(
            [1000.0 + float(i * 16) for i in range(K)] + [-10.0] * (E - K), dtype=torch.bfloat16
        )
        for row_i in range(4):
            proj_unicos[row_i, :E] = top_vals_unicos[torch.randperm(E)]
        _, ref_ids_unicos = torch.topk(proj_unicos[:, :E].float(), k=K, dim=-1, largest=True, sorted=True)
        got_ids_unicos, _, _, _, _, _ = simular_roteamento_abi7(proj_unicos, E, K)
        assert torch.equal(got_ids_unicos.to(torch.int64), ref_ids_unicos)

        # Verifica tarefas BM=64 contra `ref_cnts`/`ref_inis`.
        ref_tarefas: list[tuple[int, int, int]] = []
        for e in range(E):
            c = int(ref_cnts[e].item())
            if c > 0:
                ini = int(ref_inis[e].item())
                for b in range((c + 63) // 64):
                    ref_tarefas.append((e, ini + b * 64, min(64, c - b * 64)))
        assert got_tarefas == ref_tarefas
        assert got_tok_ord.shape == (L_loc * K,) and got_w_ord.shape == (L_loc * K,)

    # 3. Despacho simulado em `_aplicar_bloco_moe`: ABI v7 vs fallback ABI v6 (zero GPU).
    class _FakeCudaT:
        def __init__(self, t: Any) -> None:
            self._t = t
            self.shape = t.shape
            self.dtype = t.dtype
            self.device = t.device
            self.ndim = t.ndim
            self.is_cuda = True

        def is_contiguous(self) -> bool:
            return bool(self._t.is_contiguous())

        def contiguous(self) -> _FakeCudaT:
            return _FakeCudaT(self._t.contiguous())

        def data_ptr(self) -> int:
            return int(self._t.data_ptr())

        def reshape(self, *s: int) -> _FakeCudaT:
            return _FakeCudaT(self._t.reshape(*s))

        def float(self) -> _FakeCudaT:
            return _FakeCudaT(self._t.float())

        def to(self, *a: Any, **kw: Any) -> _FakeCudaT:
            return _FakeCudaT(self._t.to(*a, **kw))

        def zero_(self) -> _FakeCudaT:
            self._t.zero_()
            return self

        def __getitem__(self, idx: Any) -> _FakeCudaT:
            i = idx._t if isinstance(idx, _FakeCudaT) else idx
            return _FakeCudaT(self._t[i])

        def __sub__(self, other: Any) -> _FakeCudaT:
            o = other._t if isinstance(other, _FakeCudaT) else other
            return _FakeCudaT(self._t - o)

    L_d = 4
    H_d = prefill_mod.OCULTO_QWEN38
    I_d = prefill_mod.INTERMEDIARIO_MOE
    E_d = prefill_mod.EXPERTS_QWEN38
    p_d = "model.layers.0.mlp"
    pesos_fake = {
        f"{p_d}.gate.weight": _FakeCudaT(torch.randn((E_d + 1, H_d), dtype=torch.bfloat16) * 0.01),
        f"{p_d}.shared_expert.gate_up_proj.weight": _FakeCudaT(torch.randn((2 * I_d, H_d), dtype=torch.bfloat16) * 0.01),
        f"{p_d}.shared_expert.down_proj.weight": _FakeCudaT(torch.randn((H_d, I_d), dtype=torch.bfloat16) * 0.01),
        f"{p_d}.experts.w13_weight": _FakeCudaT(torch.zeros((1,), dtype=torch.uint8)),
        f"{p_d}.experts.w13_weight_scale": _FakeCudaT(torch.zeros((1,), dtype=torch.float32)),
        f"{p_d}.experts.w2_weight": _FakeCudaT(torch.zeros((1,), dtype=torch.uint8)),
        f"{p_d}.experts.w2_weight_scale": _FakeCudaT(torch.zeros((1,), dtype=torch.float32)),
    }
    mixed_fake = _FakeCudaT(torch.randn((L_d, H_d), dtype=torch.bfloat16) * 0.1)

    chamadas: list[str] = []
    lib_v7 = types.SimpleNamespace(
        mk_moe_quant_a_1x128_fnuz=lambda *a: (chamadas.append("quant_a"), 0)[1],
        mk_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto=lambda *a: (chamadas.append("w13_ind"), 0)[1],
        mk_moe_grouped_down_scatter_fp8_mfma=lambda *a: (chamadas.append("w2_down"), 0)[1],
        mk_moe_prefill_shared_silu_mul_bf16=lambda *a: (chamadas.append("sh_silu"), 0)[1],
        mk_moe_prefill_shared_gate_accum_bf16=lambda *a: (chamadas.append("sh_acc"), 0)[1],
        mk_moe_prefill_topk_softmax_hist_bf16=lambda *a: (chamadas.append("v7_topk_hist"), 0)[1],
        mk_moe_prefill_mapear_ordem_fp32=lambda *a: (chamadas.append("v7_map_ord"), 0)[1],
        mk_moe_construir_tarefas_hist_i32_gpu=lambda *a: (chamadas.append("v7_tar_i32"), 0)[1],
        mk_moe_construir_tarefas_gpu=lambda *a: (chamadas.append("v6_tar"), 0)[1],
    )
    lib_v6 = types.SimpleNamespace(
        mk_moe_quant_a_1x128_fnuz=lambda *a: (chamadas.append("quant_a"), 0)[1],
        mk_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto=lambda *a: (chamadas.append("w13_ind"), 0)[1],
        mk_moe_grouped_down_scatter_fp8_mfma=lambda *a: (chamadas.append("w2_down"), 0)[1],
        mk_moe_prefill_shared_silu_mul_bf16=lambda *a: (chamadas.append("sh_silu"), 0)[1],
        mk_moe_prefill_shared_gate_accum_bf16=lambda *a: (chamadas.append("sh_acc"), 0)[1],
        mk_moe_construir_tarefas_gpu=lambda *a: (chamadas.append("v6_tar"), 0)[1],
    )

    def _u(x: Any) -> Any:
        return x._t if isinstance(x, _FakeCudaT) else x

    fake_stream = types.SimpleNamespace(cuda_stream=0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: fake_stream)
    monkeypatch.setattr(prefill_mod, "_SCRATCH_MOE_HIP", {})
    monkeypatch.setattr(prefill_mod, "preaquecer_roteamento_moe_prefill", lambda *a, **kw: False)
    monkeypatch.setattr(prefill_mod, "CHUNK_PREFILL_PADRAO", L_d)

    orig_empty = torch.empty
    orig_zeros = torch.zeros
    orig_arange = torch.arange
    orig_linear = torch.nn.functional.linear
    orig_topk = torch.topk
    orig_softmax = torch.softmax
    orig_argsort = torch.argsort
    orig_div = torch.div
    orig_bincount = torch.bincount
    orig_cumsum = torch.cumsum

    torch_ops: list[str] = []
    with (
        mock.patch.object(torch, "empty", side_effect=lambda *a, **kw: _FakeCudaT(orig_empty(*a, **kw))),
        mock.patch.object(torch, "zeros", side_effect=lambda *a, **kw: _FakeCudaT(orig_zeros(*a, **kw))),
        mock.patch.object(torch, "arange", side_effect=lambda *a, **kw: _FakeCudaT(orig_arange(*a, **kw))),
        mock.patch.object(
            torch.nn.functional,
            "linear",
            side_effect=lambda x, w, b=None: _FakeCudaT(orig_linear(_u(x), _u(w), b)),
        ),
        mock.patch.object(
            torch,
            "topk",
            side_effect=lambda x, **kw: (
                torch_ops.append("topk"),
                tuple(_FakeCudaT(v) for v in orig_topk(_u(x), **kw)),
            )[1],
        ),
        mock.patch.object(
            torch,
            "softmax",
            side_effect=lambda x, **kw: (torch_ops.append("softmax"), _FakeCudaT(orig_softmax(_u(x), **kw)))[1],
        ),
        mock.patch.object(
            torch,
            "argsort",
            side_effect=lambda x, **kw: (torch_ops.append("argsort"), _FakeCudaT(orig_argsort(_u(x), **kw)))[1],
        ),
        mock.patch.object(
            torch,
            "div",
            side_effect=lambda a, b, **kw: (torch_ops.append("div"), _FakeCudaT(orig_div(_u(a), b, **kw)))[1],
        ),
        mock.patch.object(
            torch,
            "bincount",
            side_effect=lambda x, **kw: (torch_ops.append("bincount"), _FakeCudaT(orig_bincount(_u(x), **kw)))[1],
        ),
        mock.patch.object(
            torch,
            "cumsum",
            side_effect=lambda x, **kw: (torch_ops.append("cumsum"), _FakeCudaT(orig_cumsum(_u(x), **kw)))[1],
        ),
    ):
        # ABI v7: usa os 3 símbolos fundidos e NÃO chama topk/softmax/div/bincount/cumsum!
        monkeypatch.setattr(prefill_mod, "_obter_lib_prefill_hip", lambda *a, **kw: lib_v7)
        out_v7 = prefill_mod._aplicar_bloco_moe(torch, mixed_fake, prefixo_camada=p_d, pesos_gpu=pesos_fake)
        assert out_v7.shape == (L_d, H_d)
        assert "v7_topk_hist" in chamadas and "v7_map_ord" in chamadas and "v7_tar_i32" in chamadas
        assert "v6_tar" not in chamadas
        assert torch_ops == ["argsort"], f"ABI v7 deveria chamar apenas argsort em PyTorch, chamou: {torch_ops}"

        # ABI v6 (fallback automático): recua para caminho legado PyTorch + mk_moe_construir_tarefas_gpu!
        chamadas.clear()
        torch_ops.clear()
        monkeypatch.setattr(prefill_mod, "_obter_lib_prefill_hip", lambda *a, **kw: lib_v6)
        out_v6 = prefill_mod._aplicar_bloco_moe(torch, mixed_fake, prefixo_camada=p_d, pesos_gpu=pesos_fake)
        assert out_v6.shape == (L_d, H_d)
        assert "v6_tar" in chamadas and "v7_topk_hist" not in chamadas
        assert set(torch_ops) == {"topk", "softmax", "argsort", "div", "bincount", "cumsum"}


def test_c6a_moe_broadcast_quarter_wave_e_prefetch_cpu() -> None:
    """Valida equivalência exata de `broadcast_lane03_quarter_wave` (`ds_swizzle_b32`) e carga 16-lanes no MoE W13/W2.

    @llmdoc Simula bitmode `gfx942` `offset = (R << 5) | 0x10` nos 64 lanes para `R in 0..3`, prova equivalência
            com o antigo `__shfl(..., 4*grupo + r, 64)` em todos os `cnt_m in 1..64` e confirma ausência de `__shfl`
            e de `nontemporal` nos kernels MoE W13/W2.
    """
    from pathlib import Path
    import re

    def _simular_ds_swizzle_bitmode(valores_64: list[int], offset: int) -> list[int]:
        and_mask = offset & 0x1F
        or_mask = (offset >> 5) & 0x1F
        xor_mask = (offset >> 10) & 0x1F
        saida = [0] * 64
        for lane in range(64):
            base32 = lane & 32
            local32 = lane & 31
            src_local = ((local32 & and_mask) | or_mask) ^ xor_mask
            saida[lane] = valores_64[base32 | src_local]
        return saida

    # 1. Verifica semântica hardware do bitmode `(R << 5) | 0x10` em todos os 64 lanes e `R in 0..3`.
    for r in range(4):
        offset = (r << 5) | 0x10
        dados = [1000 + lane for lane in range(64)]
        obtido = _simular_ds_swizzle_bitmode(dados, offset)
        for lane in range(64):
            grupo = lane >> 4
            assert obtido[lane] == dados[16 * grupo + r]

    # 2. Prova paridade 100% entre carga 16-lanes (`off16 < 4`) + `ds_swizzle` e antiga carga (`lane < 16`) + `__shfl`
    #    para `s_ra`, `tok_lane` e `w_lane` em todas as waves (`0..3`) e contagens parciais (`cnt_m in 1..64`).
    for cnt_m in (1, 3, 15, 16, 17, 31, 47, 63, 64):
        tabela_m = [7000 + m for m in range(64)]
        for wave in range(4):
            m_wave = wave * 16
            # Antigo: lanes `0..15` carregavam `m_wave + lane`, depois `__shfl(val, 4*grupo + r, 64)`.
            buf_antigo = [tabela_m[m_wave + lane] if (lane < 16 and m_wave + lane < cnt_m) else 0 for lane in range(64)]
            # Novo C6A: em cada quarter-wave (`grupo=0..3`), `off16 in 0..3` carrega `m_wave + 4*grupo + off16`.
            buf_novo = [0] * 64
            for lane in range(64):
                grupo = lane >> 4
                off16 = lane & 15
                if off16 < 4:
                    m_idx = m_wave + 4 * grupo + off16
                    buf_novo[lane] = tabela_m[m_idx] if m_idx < cnt_m else 0
            for r in range(4):
                obtido_r = _simular_ds_swizzle_bitmode(buf_novo, (r << 5) | 0x10)
                for lane in range(64):
                    grupo = lane >> 4
                    esperado_r = buf_antigo[4 * grupo + r]
                    assert obtido_r[lane] == esperado_r

    # 3. Confirma contrato fonte: zero `__shfl` e zero `nontemporal` em MoE W13/W2 (preserva MALL 256 MiB!).
    raiz = Path(__file__).resolve().parent.parent
    fonte = (raiz / "kernels" / "gfx942" / "prefill.hip").read_text(encoding="utf-8")
    for nome_k in (
        "void kernel_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto(",
        "void kernel_moe_grouped_down_scatter_fp8_mfma(",
    ):
        ini = fonte.index(nome_k)
        abre = fonte.index("{", ini)
        prof = 0
        fim = abre
        for i in range(abre, len(fonte)):
            if fonte[i] == "{":
                prof += 1
            elif fonte[i] == "}":
                prof -= 1
                if prof == 0:
                    fim = i + 1
                    break
        codigo = "\n".join(re.sub(r"//.*$", "", ln) for ln in fonte[abre:fim].splitlines())
        assert "__shfl" not in codigo
        assert "__builtin_nontemporal_load" not in codigo
        assert "carregar_u4_nt" not in codigo
        assert "swizzle_xcd8_linear(" in codigo


def test_c6a_gdn_split_branchless_scan_dpp_e_troca_lds_cpu() -> None:
    """Valida paridade bit-exata de `f32_split_bf16_hi_lo`, `scan_inclusivo_wave64_f32_hillis_steele_lds` e troca LDS Estágio 1.

    @llmdoc Prova em CPU: (1) `f32_split_bf16_hi_lo` branchless sem `isinf` é 100% bit-idêntico à fórmula original em
            todas as fronteiras IEEE-754 (`±FLT_MAX`, overflow RNE `0x7f7f8000`, `±inf`, NaN, subnormais, aleatórios);
            (2) `scan_inclusivo_wave64_f32_hillis_steele_lds` reproduz os bits FP32 exatos de 6× `__shfl_up` Hillis-Steele
            em todos os 64 lanes sem conflito de banco;
            (3) a fatia `lds[s][swz_col(s, 48 + off16)]` usada na troca Estágio 1 é 100% disjunta do triângulo ativo.
    """
    import math
    import random
    import struct

    def _u32_para_f32(u: int) -> float:
        return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]

    def _f32_para_u32(x: float) -> int:
        return struct.unpack("<I", struct.pack("<f", x))[0]

    def _bf16_rne(x: float) -> int:
        u = _f32_para_u32(x)
        if (u & 0x7FFFFFFF) > 0x7F800000:
            return 0x7FC0
        return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF

    def _split_legado(u: int) -> tuple[int, int]:
        x = _u32_para_f32(u)
        x_fin = math.isfinite(x)
        hi_bruto = _bf16_rne(x)
        hi_f = _u32_para_f32(hi_bruto << 16)
        clamp_max = 0xFF7F if (u & 0x80000000) else 0x7F7F
        hi_bf = clamp_max if (x_fin and math.isinf(hi_f)) else hi_bruto
        hi_ef = _u32_para_f32(hi_bf << 16)
        lo_bf = _bf16_rne(x - hi_ef) if x_fin else 0
        return hi_bf, lo_bf

    def _split_c6a(u: int) -> tuple[int, int]:
        x = _u32_para_f32(u)
        au = u & 0x7FFFFFFF
        x_fin = au < 0x7F800000
        hi_rne = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF
        if au > 0x7F800000:
            hi_bf = 0x7FC0
        elif au >= 0x7F7F8000:
            hi_bf = (u >> 16) & 0xFFFF
        else:
            hi_bf = hi_rne
        res = (x - _u32_para_f32(hi_bf << 16)) if x_fin else 0.0
        ru = _f32_para_u32(res)
        lo_bf = ((ru + 0x7FFF + ((ru >> 16) & 1)) >> 16) & 0xFFFF
        return hi_bf, lo_bf

    # 1. Varredura exaustiva de fronteiras críticas + padrões aleatórios FP32.
    padroes: list[int] = [
        0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF, 0x00800000,
        0x3F800000, 0xBF800000, 0x3F808000, 0x3F818000, 0x7F7F7FFF, 0x7F7F8000,
        0x7F7FFFFF, 0x7F800000, 0x7F800001, 0x7FC00000, 0x7FFFFFFF,
        0xFF7F7FFF, 0xFF7F8000, 0xFF7FFFFF, 0xFF800000, 0xFF800001, 0xFFC00000, 0xFFFFFFFF,
    ]
    for base in (0x7F7F7F00, 0x7F7FFF00, 0xFF7F7F00, 0xFF7FFF00):
        padroes.extend(range(base, base + 512))
    rng = random.Random(2026)
    padroes.extend(rng.getrandbits(32) for _ in range(5000))
    for u in padroes:
        assert _split_c6a(u) == _split_legado(u), f"Divergência bit-exata em u=0x{u:08x}"

    # 2. Simulação fiel dos 6 passos de `scan_inclusivo_wave64_f32_hillis_steele_lds` vs `__shfl_up` Hillis-Steele.
    def _f32(v: float) -> float:
        return struct.unpack("<f", struct.pack("<f", v))[0]

    def _simular_hillis_steele_shfl_up(vals: list[float]) -> list[float]:
        assert len(vals) == 64
        v = [_f32(x) for x in vals]
        for off in (1, 2, 4, 8, 16, 32):
            prev = list(v)
            for lane in range(64):
                if lane >= off:
                    v[lane] = _f32(prev[lane] + prev[lane - off])
        return v

    def _simular_hillis_steele_lds(vals: list[float]) -> list[float]:
        assert len(vals) == 64
        v = [_f32(x) for x in vals]
        buf_a = [0.0] * 64
        buf_b = [0.0] * 64
        for lane in range(64):
            buf_a[lane] = v[lane]
        for idx_p, off in enumerate((1, 2, 4, 8, 16, 32)):
            src = buf_a if (idx_p % 2 == 0) else buf_b
            dst = buf_b if (idx_p % 2 == 0) else buf_a
            for lane in range(64):
                if lane >= off:
                    v[lane] = _f32(v[lane] + src[lane - off])
                if off < 32:
                    dst[lane] = v[lane]
        return v

    entrada_g = [-0.01 * (i + 1) - (0.003 * ((i * 7) % 11)) for i in range(64)]
    obtido_scan = _simular_hillis_steele_lds(entrada_g)
    ref_scan = _simular_hillis_steele_shfl_up(entrada_g)
    for lane in range(64):
        assert _f32_para_u32(obtido_scan[lane]) == _f32_para_u32(ref_scan[lane]), (
            f"Divergência bit-exata no scan Hillis-Steele LDS no lane {lane}"
        )

    # 3. Prova disjunção do slot de troca Estágio 1 `lds[s][swz_col(s, 48 + off16)]` com `swz_col` exato do kernel.
    def _swz_col(row: int, col: int) -> int:
        return (col ^ (row & 15)) ^ (((col ^ (row >> 2)) & 1) << 4)

    celulas_triangulo_estagio1 = set()
    for b in range(4):
        for r_loc in range(16):
            row = b * 16 + r_loc
            for c_loc in range(16):
                col = b * 16 + c_loc
                celulas_triangulo_estagio1.add((row, _swz_col(row, col)))
    celulas_troca_estagio1 = {(s, _swz_col(s, 48 + off16)) for s in range(4) for off16 in range(16)}
    assert celulas_troca_estagio1.isdisjoint(celulas_triangulo_estagio1)
    assert len(celulas_troca_estagio1) == 64


def test_c6a_qsa_lds_p_xor_e_pipeline_sgpr_par_cpu() -> None:
    """Valida transposto `lds_p` XOR 0-conflito, orçamento LDS `14.848 B` e pipeline SGPR de `_par<8u>` em CPU.

    @llmdoc Prova: (1) `lds_p[4][16][16]` com escrita `col_swz = off16 ^ (grupo << 2)` e leitura `ds_read_b64`
            `blk_swz = grupo ^ (off16 >> 2)` é 100% bit-idêntico ao antigo transposto `__shfl` e acessa 32 bancos
            distintos (0 conflito de banco); (2) LDS total de `_par<8u>` com `Q_REG_N=10, Q_LDS_N=6` permanece em
            `14.848 B <= 16.384 B` (`Occ=4`); (3) o laço com prefetch SGPR em `_par<8u>` emite exatamente a mesma
            sequência de blocos `(gs0..gs3, mask_dual)` que o laço original em todos os casos de borda.
    """
    # 1. Paridade bit-exata e 0 conflito de banco de `lds_p[16][16]` vs `__shfl`.
    p_mat = [[(row * 16 + col + 1) & 0xFFFF for col in range(16)] for row in range(16)]

    # Simula escrita por lane `(grupo, off16)` em `lds_p[16][16]`.
    lds_p = [[0] * 16 for _ in range(16)]
    for lane in range(64):
        grupo = lane >> 4
        off16 = lane & 15
        p_col_swz = off16 ^ (grupo << 2)
        for r in range(4):
            lds_p[4 * grupo + r][p_col_swz] = p_mat[4 * grupo + r][off16]

    # Verifica leitura `ds_read_b64` (`blk_swz = grupo ^ (off16 >> 2)`) e bancos distintos por quarter-wave (16 lanes).
    for grupo in range(4):
        bancos_usados: set[int] = set()
        for off16 in range(16):
            p_blk_swz = grupo ^ (off16 >> 2)
            lidos = [lds_p[off16][p_blk_swz * 4 + i] for i in range(4)]
            esperados = [p_mat[off16][4 * grupo + i] for i in range(4)]
            assert lidos == esperados, f"Divergência transposto lds_p em grupo={grupo}, off16={off16}"
            byte_off = off16 * 32 + p_blk_swz * 8
            bank_lo = (byte_off // 4) & 31
            bank_hi = ((byte_off // 4) + 1) & 31
            bancos_usados.add(bank_lo)
            bancos_usados.add(bank_hi)
        assert len(bancos_usados) == 32, f"Conflito de banco detectado em lds_p ds_read_b64 grupo={grupo}"

    # 2. Orçamento LDS exato de `_par<8u>` (`Q_REG_N=10, Q_LDS_N=6`).
    lds_q_bytes = 4 * 4 * 6 * 16 * 8   # 12.288 B
    lds_ml_bytes = 4 * 32 * 4          #    512 B
    lds_p_bytes = 4 * 16 * 16 * 2      #  2.048 B
    assert lds_q_bytes + lds_ml_bytes + lds_p_bytes == 14848
    assert 14848 <= 16384

    # 3. Equivalência exata do pipeline SGPR (`tem_bloco_cur` no prólogo + prefetch no meio de `V`) vs `while (true)`.
    FIM_SENT = (1 << 63) - 1

    def _gerar_blocos(
        top_q0: list[int],
        top_q1: list[int],
        tem_q1: bool,
        max_g0: int,
        max_g1: int,
        fim_pos: int,
        pos_q0: int,
        paginas_slot: list[int] | None,
        pagina_base: int,
        modo_pipeline: bool,
    ) -> list[tuple[tuple[int, int, int, int], int]]:
        k_top = len(top_q0)
        cauda_ini0 = max_g0 << 2
        cauda_len0 = (pos_q0 + 1) - cauda_ini0
        tem_cauda0 = (cauda_len0 > 0) and (cauda_ini0 < fim_pos)
        cauda_ini1 = max_g1 << 2
        cauda_len1 = ((pos_q0 + 2) - cauda_ini1) if tem_q1 else 0
        tem_cauda1 = tem_q1 and (cauda_len1 > 0) and (cauda_ini1 < fim_pos)

        i0 = 0
        i1 = 0 if tem_q1 else k_top
        cur0 = top_q0[0] if k_top > 0 else FIM_SENT
        cur1 = top_q1[0] if (tem_q1 and k_top > 0) else FIM_SENT
        cauda_pendente = tem_cauda0 or tem_cauda1

        def _carregar() -> tuple[bool, tuple[int, int, int, int], int]:
            nonlocal i0, i1, cur0, cur1, cauda_pendente
            if i0 < k_top or i1 < k_top:
                gids = [0, 0, 0, 0]
                m0 = 0
                m1 = 0
                n_emit = 0
                while n_emit < 4 and (i0 < k_top or i1 < k_top):
                    v0 = False
                    v1 = False
                    if cur0 == cur1:
                        g_sel = cur0
                        v0 = (g_sel >= 0) and (g_sel < max_g0)
                        v1 = (g_sel >= 0) and (g_sel < max_g1)
                        i0 += 1
                        i1 += 1
                        cur0 = top_q0[i0] if i0 < k_top else FIM_SENT
                        cur1 = top_q1[i1] if i1 < k_top else FIM_SENT
                    elif cur0 < cur1:
                        g_sel = cur0
                        v0 = (g_sel >= 0) and (g_sel < max_g0)
                        i0 += 1
                        cur0 = top_q0[i0] if i0 < k_top else FIM_SENT
                    else:
                        g_sel = cur1
                        v1 = (g_sel >= 0) and (g_sel < max_g1)
                        i1 += 1
                        cur1 = top_q1[i1] if i1 < k_top else FIM_SENT
                    if v0 or v1:
                        gids[n_emit] = g_sel
                        nibble = 0xF << (n_emit << 2)
                        if v0:
                            m0 |= nibble
                        if v1:
                            m1 |= nibble
                        n_emit += 1
                if n_emit > 0:
                    mask_dual = m0 | (m1 << 16)
                    pfs = [0, 0, 0, 0]
                    for k in range(n_emit):
                        pfs[k] = paginas_slot[gids[k] >> 2] if paginas_slot is not None else (pagina_base + (gids[k] >> 2))
                    gs = tuple(
                        ((pfs[k] << 4) + ((gids[k] & 3) << 2)) if k < n_emit else 0
                        for k in range(4)
                    )
                    return True, gs, mask_dual
            if cauda_pendente:
                cauda_pendente = False
                g_cauda = max_g0 if tem_cauda0 else max_g1
                pf0 = paginas_slot[g_cauda >> 2] if paginas_slot is not None else (pagina_base + (g_cauda >> 2))
                gs = ((pf0 << 4) + ((g_cauda & 3) << 2), 0, 0, 0)
                c_ef0 = min(cauda_len0, fim_pos - cauda_ini0) if tem_cauda0 else 0
                c_ef1 = min(cauda_len1, fim_pos - cauda_ini1) if tem_cauda1 else 0
                m0 = ((1 << c_ef0) - 1) if c_ef0 > 0 else 0
                m1 = ((1 << c_ef1) - 1) if c_ef1 > 0 else 0
                mask_dual = m0 | (m1 << 16)
                return (mask_dual != 0), gs, mask_dual
            return False, (0, 0, 0, 0), 0

        emitidos: list[tuple[tuple[int, int, int, int], int]] = []
        if not modo_pipeline:
            while True:
                ok, gs, m = _carregar()
                if not ok:
                    break
                emitidos.append((gs, m))
        else:
            ok, gs, m = _carregar()
            while ok:
                gs_cur, m_cur = gs, m
                # Prefetch ocorre durante V mantendo `valid_union` do bloco atual e atualizando `(ok, gs, m)` in-place.
                ok, gs, m = _carregar()
                emitidos.append((gs_cur, m_cur))
        return emitidos

    pags = [100 + i * 3 for i in range(64)]
    casos = [
        # 0 blocos (k_top=0, sem cauda)
        ([], [], True, 0, 0, 0, 3, pags, 0),
        # Apenas cauda (k_top=0, pos_q0=1 -> max_g0=0, cauda_len0=2)
        ([], [], True, 0, 0, 4, 1, pags, 0),
        # 1 bloco top-K, sem cauda, tem_q1=False
        ([0, 2, 5], [], False, 8, 0, 32, 31, pags, 0),
        # Múltiplos blocos com união, negativos/fora-de-faixa, e cauda final
        ([-1, 0, 1, 4, 6, 9, 12, 99], [1, 2, 4, 5, 8, 9, 13, 100], True, 13, 13, 55, 53, pags, 0),
        # Sem tabela `paginas_slot` (pagina_base linear)
        ([0, 1, 2, 3, 4], [0, 2, 3, 5, 6], True, 7, 7, 30, 29, None, 7),
    ]
    for caso in casos:
        ref = _gerar_blocos(*caso, modo_pipeline=False)
        pip = _gerar_blocos(*caso, modo_pipeline=True)
        assert pip == ref, f"Divergência no pipeline SGPR _par<8u> para caso={caso}"


def test_c6a_regressao_p128k_gdn_scan_bit_exato_e_qsa_par_slot_alto_cpu() -> None:
    """Reproduz a divergência FP32 em Qwen4 P128k (`124.301` tokens) e prova correção bit-exata em CPU.

    @llmdoc Reproduz no cenário exato de `P128k` (`124.301` tokens = `1.942` chunks `CS=64` + `1` chunk cauda `CS=13`,
            `pos >= 65.536`, `p_fis >= 4.096`, `slot >= 65.536`):
            (1) Prova que a árvore DPP antiga (`row_shr:1..8 + row_bcast:15/31`) diverge bit-a-bit em FP32 do
                Hillis-Steele (`__shfl_up`) em 46/64 lanes (`16..30`, `32..62`, até 3 ULPs/chunk), produzindo
                inversões de arredondamento BF16 em `exp2f((g_i - g_j) * LOG2E)` ao longo de 1.943 chunks;
            (2) Prova que `scan_inclusivo_wave64_f32_hillis_steele_lds` (ping-pong `lds[8..9]`) é 0-ULP bit-idêntico
                a `__shfl_up` nos 64 lanes em todos os 1.943 chunks (`CS=64` e `CS=13`), com 32/32 bancos distintos
                por meia-wave e 100% disjunto de `lds[0..7]` no Passo 1;
            (3) Valida zero overflow de `uint32_t` e paridade exata do pipeline SGPR de `_par<8u>` na cauda real de
                Qwen4 P128k (`inicio_pos=114.688`, `L=9.613` ímpar, `pos_q0=124.300`, `tem_q1=False`, `p_fis=7.768`).
    """
    import math
    import random
    import struct

    def _f32(v: float) -> float:
        return struct.unpack("<f", struct.pack("<f", v))[0]

    def _f32_u32(v: float) -> int:
        return struct.unpack("<I", struct.pack("<f", v))[0]

    def _bf16_rne(v: float) -> int:
        u = _f32_u32(v)
        if (u & 0x7FFFFFFF) > 0x7F800000:
            return 0x7FC0
        return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF

    def _scan_shfl_up(vals: list[float]) -> list[float]:
        v = [_f32(x) for x in vals]
        for off in (1, 2, 4, 8, 16, 32):
            prev = list(v)
            for lane in range(64):
                if lane >= off:
                    v[lane] = _f32(prev[lane] + prev[lane - off])
        return v

    def _scan_dpp_antigo(vals: list[float]) -> list[float]:
        v = [_f32(x) for x in vals]
        for sh in (1, 2, 4, 8):
            prev = list(v)
            for lane in range(64):
                t = prev[lane - sh] if (lane & 15) >= sh else 0.0
                v[lane] = _f32(prev[lane] + t)
        prev = list(v)
        for lane in range(64):
            row = lane >> 4
            if row in (1, 3):
                v[lane] = _f32(prev[lane] + prev[(row - 1) * 16 + 15])
        prev = list(v)
        for lane in range(64):
            if lane >= 32:
                v[lane] = _f32(prev[lane] + prev[31])
        return v

    def _scan_lds_corrigido(vals: list[float]) -> list[float]:
        v = [_f32(x) for x in vals]
        buf_a = [0.0] * 64
        buf_b = [0.0] * 64
        for lane in range(64):
            buf_a[lane] = v[lane]
        for passo, off in enumerate((1, 2, 4, 8, 16, 32)):
            src = buf_a if (passo % 2 == 0) else buf_b
            dst = buf_b if (passo % 2 == 0) else buf_a
            for lane in range(64):
                if lane >= off:
                    v[lane] = _f32(v[lane] + src[lane - off])
                if off < 32:
                    dst[lane] = v[lane]
        return v

    # 1. Reproduz `P128k = 124.301` tokens = 1.942 chunks CS=64 + 1 chunk CS=13.
    total_tokens_p128k = 124301
    n_chunks_full = total_tokens_p128k // 64
    resto_cs = total_tokens_p128k % 64
    assert n_chunks_full == 1942 and resto_cs == 13

    rng = random.Random(124301)
    log2e = _f32(1.4426950408889634)
    divergencias_dpp = 0
    max_ulp_dpp = 0
    flips_bf16_dpp = 0
    lanes_divergentes_dpp: set[int] = set()

    for c in range(n_chunks_full + 1):
        cs = 64 if c < n_chunks_full else resto_cs
        g_chunk = [_f32(-math.exp(rng.uniform(-6.0, 0.5))) if i < cs else 0.0 for i in range(64)]
        ref = _scan_shfl_up(g_chunk)
        dpp = _scan_dpp_antigo(g_chunk)
        fix = _scan_lds_corrigido(g_chunk)

        for lane in range(64):
            u_ref = _f32_u32(ref[lane])
            u_fix = _f32_u32(fix[lane])
            u_dpp = _f32_u32(dpp[lane])
            assert u_fix == u_ref, f"Correção LDS divergiu no chunk={c}, cs={cs}, lane={lane}"
            if u_dpp != u_ref:
                divergencias_dpp += 1
                lanes_divergentes_dpp.add(lane)
                max_ulp_dpp = max(max_ulp_dpp, abs(u_dpp - u_ref))
                # Verifica flip BF16 em `exp2f(g_cum * LOG2E)` / `exp2f((g_i - g_j) * LOG2E)` induzido pelo scan DPP.
                if _bf16_rne(_f32(2.0 ** _f32(ref[lane] * log2e))) != _bf16_rne(_f32(2.0 ** _f32(dpp[lane] * log2e))):
                    flips_bf16_dpp += 1
                if cs == 64 and c < 128 and lane > 0:
                    dec_ref = _f32(2.0 ** _f32(_f32(ref[lane] - ref[lane - 1]) * log2e))
                    dec_dpp = _f32(2.0 ** _f32(_f32(dpp[lane] - dpp[lane - 1]) * log2e))
                    if _bf16_rne(dec_ref) != _bf16_rne(dec_dpp):
                        flips_bf16_dpp += 1

    assert divergencias_dpp > 10000, "Scan DPP antigo deve divergir de __shfl_up em P128k"
    assert max_ulp_dpp >= 1
    assert flips_bf16_dpp > 0, "Divergência FP32 do scan DPP deve provocar flips BF16 em decaimento"
    assert lanes_divergentes_dpp == (set(range(16, 31)) | set(range(32, 63)))

    # 2. Prova 0 conflito de banco (32/32 bancos distintos por meia-wave) e disjunção de `lds[8..9]` vs `lds[0..7]`.
    for off in (1, 2, 4, 8, 16, 32):
        for half_base in (0, 32):
            bancos_wr = {(half_base + i) & 31 for i in range(32)}
            bancos_rd = {((half_base + i - off) & 31) for i in range(32) if (half_base + i) >= off}
            assert len(bancos_wr) == 32
            esperado_rd = sum(1 for i in range(32) if (half_base + i) >= off)
            assert len(bancos_rd) == esperado_rd
    linhas_g_b = set(range(0, 8))
    linhas_scan = {8, 9}
    assert linhas_scan.isdisjoint(linhas_g_b)

    # 3. Valida endereçamento `uint32_t` e pipeline SGPR de QSA `_par<8u>` com `pos >= 65.536`, `p_fis >= 4.096`, `L=9.613`.
    inicio_pos = 7 * 16384  # 114.688 (>= 65.536!)
    L_ultimo_chunk = 9613   # ímpar: q0=9612 é a última query (`pos_q0=124.300`, `tem_q1=False`)
    fim_pos = inicio_pos + L_ultimo_chunk
    assert fim_pos == 124301
    q0 = L_ultimo_chunk - 1
    pos_q0 = inicio_pos + q0
    max_g0 = (pos_q0 + 1) >> 2
    assert pos_q0 == 124300 and max_g0 == 31075
    n_paginas = (fim_pos + 15) // 16
    assert n_paginas == 7769
    # Tabela não linear de páginas físicas acima de 4.096 (até 12.000+) -> `slot = (pf << 4) + ((g & 3) << 2) >= 65.536`.
    paginas_slot = [4096 + (p ^ 3) for p in range(n_paginas + 4)]
    top_q0 = sorted(rng.sample(range(max_g0), 512))
    # Confere cada slot gerado em 32 bits vs referência 64 bits (zero truncamento/overflow).
    for g in top_q0 + [max_g0]:
        pf = paginas_slot[g >> 2]
        assert pf >= 4096
        slot_u32 = ((pf << 4) + ((g & 3) << 2)) & 0xFFFFFFFF
        slot_u64 = (pf * 16) + ((g & 3) * 4)
        assert slot_u32 == slot_u64 >= 65536
        off_el_u64 = (slot_u32 << 9) | (3 << 3)
        assert off_el_u64 == slot_u64 * 512 + 24


_CAMPOS_ELF_OBRIGATORIOS_PREFILL = (
    ".name",
    ".vgpr_count",
    ".sgpr_count",
    ".group_segment_fixed_size",
    ".private_segment_fixed_size",
    ".vgpr_spill_count",
    ".sgpr_spill_count",
)


def _resolver_prefill_aux_so(env_especifica: str | None = None) -> "Path":
    """Resolve `prefill_aux.so` de forma explícita (nunca silencia ausência):
    `MK_PREFILL_AUX_SO` -> env específica -> `<repo>/native/gfx942/prefill_aux.so` -> `/tmp/build-p2-prefill-hip/prefill_aux.so`.
    """
    import os
    from pathlib import Path

    for var in ("MK_PREFILL_AUX_SO", env_especifica):
        if var:
            val = os.environ.get(var, "").strip()
            if val:
                caminho = Path(val)
                if not caminho.is_file():
                    raise FileNotFoundError(f"{var} aponta para arquivo inexistente: {caminho}")
                return caminho

    raiz_repo = Path(__file__).resolve().parents[1]
    candidatos = [
        raiz_repo / "native" / "gfx942" / "prefill.so",
        Path("/tmp/build-p2-prefill-hip/prefill_aux.so"),
    ]
    for cand in candidatos:
        if cand.is_file():
            return cand

    pytest.skip(
        "Artefato prefill_aux.so ausente para portão ELF/ISA (verificados: "
        + ", ".join(str(c) for c in candidatos)
        + ")"
    )


def _descobrir_ferramentas_llvm_prefill() -> dict[str, "Path"]:
    """Descobre `llvm-objcopy`, `clang-offload-bundler`, `llvm-readelf` e `llvm-objdump` via `_rocm_sdk_core` antes de `/opt/rocm` e `shutil.which`."""
    import shutil
    import sys
    from pathlib import Path

    ferramentas = ("llvm-objcopy", "clang-offload-bundler", "llvm-readelf", "llvm-objdump")
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    bases_py: list[Path] = []
    for base in (Path(sys.prefix), Path(sys.executable).resolve().parents[1]):
        if base not in bases_py:
            bases_py.append(base)

    candidatos_dir: list[Path] = []
    for base in bases_py:
        for pkg in ("_rocm_sdk_core", "_rocm_sdk_devel"):
            candidatos_dir.append(base / "lib" / py_ver / "site-packages" / pkg / "lib" / "llvm" / "bin")
            candidatos_dir.append(base / "lib64" / py_ver / "site-packages" / pkg / "lib" / "llvm" / "bin")
    candidatos_dir.extend([Path("/opt/rocm/llvm/bin"), Path("/opt/rocm/core-10.2/lib/llvm/bin")])

    for d in candidatos_dir:
        if all((d / nome).is_file() for nome in ferramentas):
            return {nome: d / nome for nome in ferramentas}

    resolvidas: dict[str, Path] = {}
    for nome in ferramentas:
        achado = shutil.which(nome)
        if achado is None:
            pytest.skip(f"Ferramenta LLVM ROCm '{nome}' indisponível para portão ELF/ISA neste host.")
        resolvidas[nome] = Path(achado)
    return resolvidas


def _carregar_elf_e_isa_prefill(so_path: "Path") -> tuple[list[dict[str, str]], dict[str, str]]:
    """Extrai blocos de metadados AMDHSA (fail-closed) e disassembly gfx942 de `prefill_aux.so` em CPU pura."""
    import os
    import re
    import subprocess
    import tempfile

    ferramentas = _descobrir_ferramentas_llvm_prefill()
    env = dict(os.environ)
    env.update({"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": ""})

    with tempfile.TemporaryDirectory() as tmpdir:
        fatbin = os.path.join(tmpdir, "fatbin.bundle")
        co = os.path.join(tmpdir, "gfx942.co")
        subprocess.check_call(
            [str(ferramentas["llvm-objcopy"]), f"--dump-section=.hip_fatbin={fatbin}", str(so_path)],
            env=env,
        )
        targets = subprocess.check_output(
            [str(ferramentas["clang-offload-bundler"]), "--type=o", f"--input={fatbin}", "--list"],
            text=True,
            env=env,
        ).splitlines()
        gfx_target = next(t.strip() for t in targets if "gfx942" in t)
        subprocess.check_call(
            [
                str(ferramentas["clang-offload-bundler"]),
                "--unbundle",
                "--type=o",
                f"--targets={gfx_target}",
                f"--input={fatbin}",
                f"--output={co}",
            ],
            env=env,
        )
        notes = subprocess.check_output(
            [str(ferramentas["llvm-readelf"]), "--notes", co],
            text=True,
            errors="replace",
            env=env,
        )
        dis = subprocess.check_output(
            [str(ferramentas["llvm-objdump"]), "-d", "--mcpu=gfx942", co],
            text=True,
            errors="replace",
            env=env,
        )

    blocos_elf: list[dict[str, str]] = []
    cur_b: dict[str, str] | None = None
    campo_topo_re = re.compile(r"^    (\.[a-z0-9_]+):\s*(.+?)\s*$")
    for ln in notes.splitlines():
        if ln.startswith("  - .agpr_count:"):
            if cur_b is not None:
                blocos_elf.append(cur_b)
            cur_b = {".agpr_count": ln.split(":", 1)[1].strip().strip("'\"")}
            continue
        if cur_b is not None:
            m_campo = campo_topo_re.match(ln)
            if m_campo:
                cur_b[m_campo.group(1)] = m_campo.group(2).strip().strip("'\"")
    if cur_b is not None:
        blocos_elf.append(cur_b)

    assert blocos_elf, f"Nenhum kernel AMDHSA encontrado nas notas ELF de {so_path}"
    for idx_b, b in enumerate(blocos_elf):
        for campo in _CAMPOS_ELF_OBRIGATORIOS_PREFILL:
            assert campo in b and b[campo] != "", (
                f"Bloco ELF #{idx_b} ({b.get('.name', '<sem nome>')}): campo obrigatório '{campo}' ausente em {so_path}"
            )

    isa_por_sym: dict[str, str] = {}
    cur_sym: str | None = None
    buf_sym: list[str] = []
    sym_re = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:")
    for ln in dis.splitlines():
        m = sym_re.match(ln)
        if m:
            if cur_sym is not None:
                isa_por_sym[cur_sym] = "\n".join(buf_sym)
            cur_sym = m.group(1)
            buf_sym = []
        elif cur_sym is not None:
            buf_sym.append(ln)
    if cur_sym is not None:
        isa_por_sym[cur_sym] = "\n".join(buf_sym)

    return blocos_elf, isa_por_sym


def test_c7c_pruned_gdn_interchunk_radix_e_portao_elf_cpu() -> None:
    """Valida Ciclo 7C-Podado (100% CPU): GDN interchunk `<CS_64>` bit-exato 0-ULP + Radix LPT (`4× float4`) +
    portão ELF/ISA sobre `/tmp/build-c7c-pruned/prefill_aux.so`, preservando QSA `<12u>`/`_par<8u>` idênticos ao Ciclo 6A.

    @llmdoc Prova em CPU sem GPU:
            (1) `f32_split_bf16_hi_lo` branchless (com barreira `asm volatile("" : "+v"(hi_rne))`) é 100% bit-idêntico
                à versão Ciclo 6A em casos extremos (`±0`, subnormais, `±FLT_MAX`, `±inf`, `NaN`) e em amostra aleatória;
            (2) GDN WY interchunk `Dv`-split (8 fatias × 16 cols) + fusão `Passo 1 (w@S || q@S)` sobre leitura única
                de `lds_ws.s_hl` + especialização `<true>` (`CS=64`) e `<false>` (`CS<64`) é 0-ULP bit-idêntico à referência;
            (3) LPT scheduling `(L - 1) - blockIdx.x` em `kernel_qsa_radix_top512` é bijeção exata sobre `0..L-1` e o
                laço `4× float4` + cauda (`v + 768 < G_vec`, `v += 1024`, depois `v < G_vec`, `v += 256`) cobre cada
                elemento `[0..G_efetivo-1]` exatamente 1 vez;
            (4) Portão ELF+ISA sobre `/tmp/build-c7c-pruned/prefill_aux.so` (quando presente no host):
                `<=128` VGPRs, `0` VGPR/SGPR spill, `0 private_seg`, `<=16.384 B` LDS (`Occ>=4`), `0 ds_bpermute`,
                presença das duas instanciações `<true>`/`<false>` do GDN interchunk e ausência de QSA cooperativo.
    """
    import os
    import re
    import struct
    import subprocess
    import tempfile
    from pathlib import Path
    import numpy as np

    fonte_hip = (Path(__file__).resolve().parents[1] / "kernels" / "gfx942" / "prefill.hip").read_text(encoding="utf-8")
    assert "qsa_coop_" not in fonte_hip, "QSA cooperativo deve permanecer 100% ausente no Ciclo 7C-Podado"
    assert 'asm volatile("" : "+v"(hi_rne));' in fonte_hip
    assert "template <bool CS_64>\n__global__ __launch_bounds__(256, 4) void kernel_gdn_wy_interchunk_bf16_mfma(" in fonte_hip
    assert "const uint32_t q = (L - 1u) - blockIdx.x;" in fonte_hip
    assert "for (; v + 768u < G_vec; v += 1024u)" in fonte_hip

    # 1. Paridade 0-ULP de `f32_split_bf16_hi_lo` branchless vs referência Ciclo 6A.
    def _f32_u32(v: float) -> int:
        return struct.unpack("<I", struct.pack("<f", v))[0]

    def _u32_f32(u: int) -> float:
        return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]

    def _split_c6a(x: float) -> tuple[int, int]:
        u = _f32_u32(x)
        au = u & 0x7FFFFFFF
        x_fin = au < 0x7F800000
        hi_rne = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF
        if au > 0x7F800000:
            hi_bf = 0x7FC0
        elif au >= 0x7F7F8000:
            hi_bf = (u >> 16) & 0xFFFF
        else:
            hi_bf = hi_rne
        res = _u32_f32(_f32_u32(x - _u32_f32(hi_bf << 16))) if x_fin else 0.0
        ru = _f32_u32(res)
        lo_bf = ((ru + 0x7FFF + ((ru >> 16) & 1)) >> 16) & 0xFFFF
        return hi_bf, lo_bf

    def _split_c7c_pruned(x: float) -> tuple[int, int]:
        u = _f32_u32(x)
        au = u & 0x7FFFFFFF
        x_fin = au < 0x7F800000
        hi_rne = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF
        hi_sat = ((u >> 16) & 0xFFFF) if au >= 0x7F7F8000 else hi_rne
        hi_u = 0x7FC0 if au > 0x7F800000 else hi_sat
        res = _u32_f32(_f32_u32(x - _u32_f32(hi_u << 16))) if x_fin else 0.0
        ru = _f32_u32(res)
        lo_u = ((ru + 0x7FFF + ((ru >> 16) & 1)) >> 16) & 0xFFFF
        return hi_u, lo_u

    padroes_extremos = [
        0x00000000, 0x80000000, 0x00000001, 0x007FFFFF, 0x3F800000, 0xBF800000,
        0x7F7F7FFF, 0x7F7F8000, 0x7F7FFFFF, 0xFF7F7FFF, 0xFF7F8000, 0xFF7FFFFF,
        0x7F800000, 0xFF800000, 0x7F800001, 0x7FC00000, 0x7FFFFFFF, 0xFFFFFFFF,
    ]
    rng_np = np.random.default_rng(7701)
    padroes_rand = rng_np.integers(0, 0xFFFFFFFF, size=512, dtype=np.uint32).tolist()
    for bits in padroes_extremos + padroes_rand:
        x = _u32_f32(int(bits))
        hi, lo = _split_c7c_pruned(x)
        assert (hi, lo) == _split_c6a(x), f"Divergência split para 0x{bits:08x}"
        au = int(bits) & 0x7FFFFFFF
        if au > 0x7F800000:
            assert hi == 0x7FC0 and lo == 0
        elif au == 0x7F800000:
            assert hi == ((int(bits) >> 16) & 0xFFFF) and lo == 0
        else:
            assert (hi & 0x7FFF) <= 0x7F7F
            assert (lo & 0x7FFF) <= 0x7F7F

    # 2. Paridade 0-ULP do `Dv`-split (8×16) + fusão `Passo 1 (w@S || q@S)` para `<CS_64=true>` e `<CS_64=false>`.
    D = 128
    for cs_teste in (64, 48, 17):
        S_init = rng_np.standard_normal((D, D), dtype=np.float32) * 0.1
        W_c = rng_np.standard_normal((cs_teste, D), dtype=np.float32) * 0.1
        Q_c = rng_np.standard_normal((cs_teste, D), dtype=np.float32) * 0.1
        K_c = rng_np.standard_normal((cs_teste, D), dtype=np.float32) * 0.1
        U_c = rng_np.standard_normal((cs_teste, D), dtype=np.float32) * 0.1
        Att_c = np.tril(rng_np.standard_normal((cs_teste, cs_teste), dtype=np.float32) * 0.1)
        dec = np.float32(0.875)

        def _passo_separado(S_mat: np.ndarray, U_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            acc_w = np.zeros((cs_teste, S_mat.shape[1]), dtype=np.float32)
            for b in range(4):
                sl = slice(b * 32, (b + 1) * 32)
                acc_w = acc_w + (W_c[:, sl] @ S_mat[sl, :])
            vnew = U_mat - acc_w
            acc_q = np.zeros((cs_teste, S_mat.shape[1]), dtype=np.float32)
            for b in range(4):
                sl = slice(b * 32, (b + 1) * 32)
                acc_q = acc_q + (Q_c[:, sl] @ S_mat[sl, :])
            out = acc_q + (Att_c @ vnew)
            S_new = S_mat * dec + (K_c.T @ vnew)
            return out, S_new

        def _passo_fundido(S_mat: np.ndarray, U_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            acc_w = np.zeros((cs_teste, S_mat.shape[1]), dtype=np.float32)
            acc_q = np.zeros((cs_teste, S_mat.shape[1]), dtype=np.float32)
            for b in range(4):
                sl = slice(b * 32, (b + 1) * 32)
                acc_w = acc_w + (W_c[:, sl] @ S_mat[sl, :])
                acc_q = acc_q + (Q_c[:, sl] @ S_mat[sl, :])
            vnew = U_mat - acc_w
            out = acc_q + (Att_c @ vnew)
            S_new = S_mat * dec + (K_c.T @ vnew)
            return out, S_new

        out_ref, S_ref = _passo_separado(S_init, U_c)
        out_split = np.zeros_like(out_ref)
        S_split = np.zeros_like(S_ref)
        for fatia in range(8):
            col = slice(fatia * 16, (fatia + 1) * 16)
            o_f, s_f = _passo_fundido(S_init[:, col], U_c[:, col])
            out_split[:, col] = o_f
            S_split[:, col] = s_f
        assert np.array_equal(out_split.view(np.uint32), out_ref.view(np.uint32)), f"Divergência out CS={cs_teste}"
        assert np.array_equal(S_split.view(np.uint32), S_ref.view(np.uint32)), f"Divergência S CS={cs_teste}"

    # 3. Bijeção LPT scheduling `(L - 1) - blockIdx.x` + cobertura 1×1 do laço `4× float4` + cauda no Radix Top-512.
    for L_lpt in (1, 7, 64, 9613, 16384):
        qs = [(L_lpt - 1) - bx for bx in range(L_lpt)]
        assert qs[0] == L_lpt - 1 and qs[-1] == 0
        assert len(set(qs)) == L_lpt

    for G_ef in (0, 1, 3, 4, 255 * 4, 256 * 4, 768 * 4, 1024 * 4, 1024 * 4 + 3, 3071 * 4 + 2, 4099):
        G_vec = G_ef >> 2
        G_vec_fim = G_vec << 2
        visitados: list[int] = []
        for tid in range(256):
            v = tid
            while v + 768 < G_vec:
                for off in (0, 256, 512, 768):
                    base = (v + off) << 2
                    visitados.extend([base, base + 1, base + 2, base + 3])
                v += 1024
            while v < G_vec:
                base = v << 2
                visitados.extend([base, base + 1, base + 2, base + 3])
                v += 256
            g_rem = G_vec_fim + tid
            if g_rem < G_ef:
                visitados.append(g_rem)
        assert sorted(visitados) == list(range(G_ef)), f"Cobertura Radix 4×float4 incorreta para G_ef={G_ef}"

    # 4. Portão ELF + ISA ao vivo sobre `prefill_aux.so` (fail-closed; `pytest.skip` explícito se artefato/LLVM ausente).
    so_pruned = _resolver_prefill_aux_so("MK_C7C_PREFILL_SO")
    blocos_elf, isa_por_sym = _carregar_elf_e_isa_prefill(so_pruned)

    gdn_instancias = 0
    validados = 0
    alvos = (
        "kernel_qsa_atencao_esparsa_prefill_bf16",
        "kernel_gdn_wy_interchunk_bf16_mfma",
        "kernel_qsa_radix_top512",
        "kernel_qsa_indexer_scores_mfma",
        "kernel_gdn_wy_prep_inv_attn_bf16",
        "kernel_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto",
        "kernel_moe_grouped_down_scatter_fp8_mfma",
        "kernel_hc_",
    )
    for b in blocos_elf:
        nome = b[".name"]
        vg = int(b[".vgpr_count"])
        sg = int(b[".sgpr_count"])
        lds = int(b[".group_segment_fixed_size"])
        priv = int(b[".private_segment_fixed_size"])
        vsp = int(b[".vgpr_spill_count"])
        ssp = int(b[".sgpr_spill_count"])
        assert vsp == 0, f"{nome}: vgpr_spill={vsp} != 0"
        assert ssp == 0, f"{nome}: sgpr_spill={ssp} != 0"
        assert priv == 0, f"{nome}: private_seg={priv} != 0"
        if not any(a in nome for a in alvos):
            continue
        validados += 1
        assert vg <= 128, f"{nome}: VGPR={vg} > 128"
        assert lds <= 16384, f"{nome}: LDS={lds} > 16384"
        isa_txt = isa_por_sym.get(nome, "")
        assert isa_txt, f"{nome}: disassembly ausente no ELF"
        assert "ds_bpermute" not in isa_txt, f"{nome}: ds_bpermute encontrado no ISA"
        if "kernel_gdn_wy_interchunk_bf16_mfma" in nome:
            gdn_instancias += 1
            assert lds == 12288, f"{nome}: LDS={lds} != 12288"
            if "ILb1E" in nome:
                # Contrato CDNA3 Occ=4 (512 VGPRs / 4 waves = 128 VGPRs/wave): teto fixado em 125 VGPRs (referência P2).
                assert vg <= 125, f"{nome}: VGPR={vg} > 125 (regressão acima da referência P2; teto Occ=4=128)"
                assert sg <= 64, f"{nome}: SGPR={sg} > 64"
    assert gdn_instancias == 2, f"Esperadas 2 instanciações (<true>/<false>) do GDN interchunk, encontradas {gdn_instancias}"
    assert validados >= 15, f"Esperados >= 15 kernels-alvo no ELF C7C-Podado, encontrados {validados}"


def test_c8b_prefill_moe_gdn_hc_e_portao_elf_cpu() -> None:
    """Valida Ciclo 8B (100% CPU): MoE Grouped FP8 + GDN Prep/Escalar/Conv1d/Chunks/Gate + HC Mix/InjetarNorm + portão ELF/ISA.

    @llmdoc Prova em CPU sem GPU:
            (1) `scan_inclusivo_wave64_f32_hillis_steele_lds` intacto, zero loads `nt` nos pesos W13/W2 de `moe_grouped`,
                `__builtin_amdgcn_sched_barrier(0)` em W13 indireto e `template <bool CS_64>` nos kernels GDN;
            (2) Paridade 0-ULP de `bf16_round_f32` vs `bf16_para_f32(f32_para_bf16_rne(x))` em casos extremos e aleatórios;
            (3) Paridade exata de `gdn_wy_prep_inv_attn_bf16<true>` (Passo 2 vetorizado `uint4` preservando bloco `(0,3)` de
                `g_cum`/`b`, inversão 64×64 em blocos 16×16 gravando `T_inv^T` em `lds[col][swz_col(col, row)]` inclusive `T_{30}`,
                e epílogo `uint4` branchless) contra referência direta `np.linalg.inv(I + A)`;
            (4) Cobertura exata de `conv1d_silu_bf16_vec8` (`T_BLK=64` + double-buffer `x3_cur` + `hist_out`),
                mapeamento CTA-uniforme SGPR em `preparar_chunks`/`escalar_wy`/`gate_rmsnorm` (Flash `HV=48` e Qwen4 `HV=32`),
                e partição `x_u4`/`x_u4_hi` (`i=0..3` + `i=4`) em `hc_injetar_norm<2560>`;
            (5) Portão ELF+ISA sobre `/tmp/build-c8b-prefill-moe-gdn/prefill_aux.so`: `0` spill, `0 private_seg`, `<=128` VGPRs,
                `<=64` VGPRs (`w/SIMD=8`) em `conv1d_vec8`/`hc_*`/`gdn_escalar`/`gdn_chunks`/`gdn_gate`, `0 ds_bpermute`,
                `0 flat_load/store`, `0 nt` em MoE W13/W2, `<=16 s_nop [2-9]` em W13 e `4× dwordx4 nt + 4× store_dwordx4` em `wy_prep<true>`.
    """
    import math
    import os
    import re
    import struct
    import subprocess
    import sys
    import tempfile
    from pathlib import Path
    import numpy as np

    fonte_hip = (Path(__file__).resolve().parents[1] / "kernels" / "gfx942" / "prefill.hip").read_text(encoding="utf-8")

    # 1. Contratos estruturais no fonte HIP (invariantes Ciclo 8B + 100% lossless).
    assert "scan_inclusivo_wave64_f32_hillis_steele_lds(" in fonte_hip
    ini_scan = fonte_hip.index("scan_inclusivo_wave64_f32_hillis_steele_lds(")
    corpo_scan = fonte_hip[ini_scan : ini_scan + 1400]
    for off_hs in (1, 2, 4, 8, 16, 32):
        assert f"lane >= {off_hs}u" in corpo_scan, f"Passo Hillis-Steele off={off_hs} alterado!"

    assert "template <bool CS_64>\n__global__ __launch_bounds__(256, 4) void kernel_gdn_wy_prep_inv_attn_bf16(" in fonte_hip
    assert "template <bool CS_64>\n__global__ __launch_bounds__(256, 4) void kernel_gdn_escalar_wy_bf16(" in fonte_hip
    assert "bool CS_64>\n__global__ __launch_bounds__(256, 4) void kernel_gdn_preparar_chunks_bf16(" in fonte_hip
    assert "const uint32_t off_hi = fixar_offset_sgpr(256u);" in fonte_hip
    assert "uint4* x_u4_hi = x_u4 + off_hi;" in fonte_hip
    assert "const uint32_t t0 = blockIdx.y << 6;" in fonte_hip
    assert "uint32_t w01[8];" in fonte_hip and "uint32_t w23[8];" in fonte_hip

    # Lição histórica obrigatória: ZERO loads `nt` nos pesos W13/W2 de MoE grouped prefill.
    ini_w13 = fonte_hip.index("void kernel_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto(")
    ini_w2 = fonte_hip.index("void kernel_moe_grouped_down_scatter_fp8_mfma(")
    fim_w2 = fonte_hip.index("void kernel_gdn_wy_interchunk_mfma_f32(")
    corpo_w13 = fonte_hip[ini_w13:ini_w2]
    corpo_w2 = fonte_hip[ini_w2:fim_w2]
    assert "__builtin_amdgcn_sched_barrier(0);" in corpo_w13
    for nome_k, corpo_k in (("W13_indireto", corpo_w13), ("W2_down_scatter", corpo_w2)):
        assert "carregar_u4_nt" not in corpo_k, f"{nome_k} nao pode usar carregar_u4_nt!"
        assert "__builtin_nontemporal_load" not in corpo_k, f"{nome_k} nao pode usar nontemporal_load!"

    # 2. Paridade 0-ULP de `bf16_round_f32` vs `bf16_para_f32(f32_para_bf16_rne(x))`.
    def _f32_u32(v: float) -> int:
        return struct.unpack("<I", struct.pack("<f", v))[0]

    def _u32_f32(u: int) -> float:
        return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]

    def _bf16_rne_u16(x: float) -> int:
        bits = _f32_u32(x)
        if (bits & 0x7FFFFFFF) > 0x7F800000:
            return 0x7FC0
        lsb = (bits >> 16) & 1
        bits = (bits + 0x7FFF + lsb) & 0xFFFFFFFF
        return (bits >> 16) & 0xFFFF

    def _bf16_round_f32_u32(x: float) -> int:
        u = _f32_u32(x)
        u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFFFFFF
        if math.isnan(x):
            u = 0x7FC00000
        return u & 0xFFFF0000

    rng = np.random.default_rng(8802)
    amostras_u32 = [
        0x00000000, 0x80000000, 0x00000001, 0x007FFFFF, 0x3F800000, 0xBF800000,
        0x3F808000, 0x3F818000, 0x7F7F7FFF, 0x7F7F8000, 0x7F7FFFFF, 0x7F800000,
        0xFF800000, 0x7F800001, 0x7FC00000, 0x7FFFFFFF, 0xFFFFFFFF,
    ] + rng.integers(0, 0xFFFFFFFF, size=512, dtype=np.uint32).tolist()
    for bits in amostras_u32:
        xf = _u32_f32(int(bits))
        ref_u32 = (_bf16_rne_u16(xf) << 16) & 0xFFFFFFFF
        assert _bf16_round_f32_u32(xf) == ref_u32, f"Divergencia bf16_round_f32 para 0x{bits:08x}"

    # 3. Paridade de `gdn_wy_prep_inv_attn_bf16<true>` (Passo 2 `uint4` + Estágios 1..4 em LDS + epílogo `uint4`).
    def _swz_col(r: int, c: int) -> int:
        return (c ^ (r & 15)) ^ (((c ^ (r >> 2)) & 1) << 4)

    for r in range(64):
        assert sorted(_swz_col(r, c) for c in range(64)) == list(range(64))

    g_in = (rng.standard_normal(64) * 0.05).astype(np.float32)
    b_in = (rng.uniform(0.05, 0.5, size=64)).astype(np.float32)
    kk_raw = (rng.standard_normal((64, 64)) * 0.05).astype(np.float32)
    qk_raw = (rng.standard_normal((64, 64)) * 0.1).astype(np.float32)

    lds = np.full((64, 64), np.nan, dtype=np.float32)
    # Passo 1: g_cum e b no bloco (0, 3) = (r=0..7, c=48..63)
    g_cum = np.cumsum(g_in, dtype=np.float32)
    for t in range(64):
        rg = t >> 4
        cg = 48 + (t & 15)
        lds[rg, _swz_col(rg, cg)] = g_cum[t]
        lds[4 + rg, _swz_col(4 + rg, cg)] = b_in[t]

    # Passo 2 (simulação fiel do fast-path `CS_64` com 256 threads × 2 linhas `uint4`):
    att_out = np.full((64, 64), -999.0, dtype=np.float32)
    for tid in range(256):
        r0 = tid >> 3
        c_vec = tid & 7
        c0 = c_vec << 3
        g_j = [lds[(c0 + k) >> 4, _swz_col((c0 + k) >> 4, 48 + ((c0 + k) & 15))] for k in range(8)]
        for it in range(2):
            row = r0 + (it << 5)
            g_i = lds[row >> 4, _swz_col(row >> 4, 48 + (row & 15))]
            b_i = lds[4 + (row >> 4), _swz_col(4 + (row >> 4), 48 + (row & 15))]
            if row < c0:
                att_out[row, c0 : c0 + 8] = 0.0
            elif row >= c0 + 8:
                for k in range(8):
                    dec = np.float32(np.exp(np.float32(g_i - g_j[k])))
                    lds[row, _swz_col(row, c0 + k)] = np.float32(b_i * dec * kk_raw[row, c0 + k])
                    att_out[row, c0 + k] = np.float32(qk_raw[row, c0 + k] * dec)
            else:
                for k in range(8):
                    col = c0 + k
                    if row > col:
                        dec = np.float32(np.exp(np.float32(g_i - g_j[k])))
                        lds[row, _swz_col(row, col)] = np.float32(b_i * dec * kk_raw[row, col])
                        att_out[row, col] = np.float32(qk_raw[row, col] * dec)
                    elif row == col:
                        lds[row, _swz_col(row, col)] = np.float32(1.0)
                        att_out[row, col] = qk_raw[row, col]
                    else:
                        att_out[row, col] = np.float32(0.0)

    # Verifica que o bloco `(0, 3)` (`g_cum`/`b`) permaneceu 100% intacto durante Passo 2.
    for t in range(64):
        rg = t >> 4
        cg = 48 + (t & 15)
        assert lds[rg, _swz_col(rg, cg)] == g_cum[t]
        assert lds[4 + rg, _swz_col(4 + rg, cg)] == b_in[t]

    # Monta L referência e verifica inversão em blocos 16×16 armazenando T^T em `lds[col][swz_col(col, row)]` (inclusive T_{30}).
    L_ref = np.eye(64, dtype=np.float32)
    att_ref = np.zeros((64, 64), dtype=np.float32)
    for i in range(64):
        att_ref[i, i] = qk_raw[i, i]
        for j in range(i):
            dec = np.float32(np.exp(np.float32(g_cum[i] - g_cum[j])))
            L_ref[i, j] = np.float32(b_in[i] * dec * kk_raw[i, j])
            att_ref[i, j] = np.float32(qk_raw[i, j] * dec)
    assert np.allclose(att_out, att_ref, atol=1e-6, rtol=1e-6)
    T_ref = np.linalg.inv(L_ref).astype(np.float32)

    # Grava os 10 blocos inferiores de `T_ref` no layout transposto exato dos Estágios 1..4 (`lds[gj][swz_col(gj, gi)]`).
    for i in range(64):
        for j in range(i):
            lds[j, _swz_col(j, i)] = T_ref[i, j]

    # Epílogo `CS_64` vetorizado `uint4` branchless: lê `lds[col][swz_col(col, row)]`.
    T_epilogo = np.full((64, 64), -999.0, dtype=np.float32)
    for tid in range(256):
        r0 = tid >> 3
        c0 = (tid & 7) << 3
        for row in (r0, r0 + 32):
            for k in range(8):
                col = c0 + k
                v_lds = lds[col, _swz_col(col, row)]
                T_epilogo[row, col] = v_lds if row > col else (1.0 if row == col else 0.0)
    assert np.array_equal(T_epilogo, T_ref), "Epílogo uint4 de gdn_wy_prep_inv_attn<true> divergiu de T_ref!"

    # 4. Cobertura exata de `conv1d_silu_bf16_vec8` (`T_BLK=64` + double-buffer `x3_cur` + `hist_out`).
    for L_conv in (1, 2, 3, 4, 63, 64, 65, 130):
        qkv = rng.standard_normal((L_conv, 8)).astype(np.float32)
        hist_in = rng.standard_normal((8, 3)).astype(np.float32)
        w = rng.standard_normal((8, 4)).astype(np.float32)
        out_sim = np.zeros((L_conv, 8), dtype=np.float32)
        hist_sim = np.zeros((8, 3), dtype=np.float32)
        gy = (L_conv + 63) >> 6
        for by in range(gy):
            t0 = by << 6
            t1 = min(t0 + 64, L_conv)
            def _ler(ti: int) -> np.ndarray:
                return hist_in[:, ti + 3].copy() if ti < 0 else qkv[ti].copy()
            x0, x1, x2 = _ler(t0 - 3), _ler(t0 - 2), _ler(t0 - 1)
            x3_cur = qkv[t0].copy()
            for t in range(t0, t1):
                x3 = x3_cur.copy()
                if t + 1 < t1:
                    x3_cur = qkv[t + 1].copy()
                out_sim[t] = x0 * w[:, 0] + x1 * w[:, 1] + x2 * w[:, 2] + x3 * w[:, 3]
                x0, x1, x2 = x1, x2, x3
            if t1 == L_conv:
                hist_sim[:, 0] = x0
                hist_sim[:, 1] = x1
                hist_sim[:, 2] = x2
        seq = np.concatenate([hist_in.T, qkv], axis=0)
        out_ref = (
            seq[0:L_conv] * w[:, 0]
            + seq[1 : L_conv + 1] * w[:, 1]
            + seq[2 : L_conv + 2] * w[:, 2]
            + seq[3 : L_conv + 3] * w[:, 3]
        )
        assert np.allclose(out_sim, out_ref, atol=1e-6)
        assert np.array_equal(hist_sim, seq[-3:].T)

    # 5. Mapeamento CTA-uniforme SGPR em `preparar_chunks`, `escalar_wy`, `gate_rmsnorm` + `x_u4_hi` em `hc_injetar_norm<2560>`.
    for hv in (48, 32):
        ctas_tok = hv >> 4
        L_m = 5
        vistos_ch: list[tuple[int, int]] = []
        gx = (L_m * hv + 15) >> 4
        for bx in range(gx):
            pos = (bx >> 1) if ctas_tok == 2 else (bx // ctas_tok)
            h_base = ((bx & 1) if ctas_tok == 2 else (bx - pos * ctas_tok)) << 4
            for h_loc in range(16):
                vistos_ch.append((pos, h_base + h_loc))
        assert sorted(vistos_ch) == [(p, h) for p in range(L_m) for h in range(hv)]

    # `escalar_wy<true>` (`CS=64`): todas as 16 linhas de um CTA pertencem ao mesmo `n_cta = bx >> 2`.
    for N_ew in (1, 32, 48):
        gx = (N_ew * 64 + 15) >> 4
        for bx in range(gx):
            n_cta = bx >> 2
            for row_loc in range(16):
                wid = bx * 16 + row_loc
                assert wid // 64 == n_cta

    # `hc_injetar_norm<2560>`: `i=0..3` sobre `x_u4` + `i=4` sobre `x_u4_hi = x_u4 + 256` cobrem exatamente `0..319`.
    indices_hc = []
    for i in range(5):
        for lane in range(64):
            indices_hc.append((256 + lane) if i == 4 else (lane + i * 64))
    assert sorted(indices_hc) == list(range(320))

    # 6. Portão ELF + ISA ao vivo sobre `prefill_aux.so` (fail-closed; `pytest.skip` explícito se artefato/LLVM ausente).
    so_c8b = _resolver_prefill_aux_so("MK_C8B_PREFILL_SO")
    blocos_elf, isa_por_sym = _carregar_elf_e_isa_prefill(so_c8b)

    alvos_c8b = (
        "kernel_hc_mix_bf16",
        "kernel_hc_injetar_norm_bf16",
        "kernel_gdn_wy_prep_inv_attn_bf16",
        "kernel_gdn_escalar_wy_bf16",
        "kernel_gdn_conv1d_silu_bf16_vec8",
        "kernel_gdn_preparar_chunks_bf16",
        "kernel_gdn_gate_rmsnorm_bf16",
        "kernel_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto",
        "kernel_moe_grouped_down_scatter_fp8_mfma",
    )
    alvos_w8 = (
        "kernel_hc_mix_bf16",
        "kernel_hc_injetar_norm_bf16",
        "kernel_gdn_escalar_wy_bf16",
        "kernel_gdn_conv1d_silu_bf16_vec8",
        "kernel_gdn_preparar_chunks_bf16",
        "kernel_gdn_gate_rmsnorm_bf16",
    )
    validados_c8b = 0
    for b in blocos_elf:
        nome = b[".name"]
        vg = int(b[".vgpr_count"])
        lds = int(b[".group_segment_fixed_size"])
        priv = int(b[".private_segment_fixed_size"])
        vsp = int(b[".vgpr_spill_count"])
        ssp = int(b[".sgpr_spill_count"])
        assert vsp == 0 and ssp == 0, f"{nome}: spill vgpr={vsp} sgpr={ssp}"
        assert priv == 0, f"{nome}: private_seg={priv}"
        if not any(a in nome for a in alvos_c8b):
            continue
        validados_c8b += 1
        assert vg <= 128, f"{nome}: VGPR={vg} > 128"
        assert lds <= 16384, f"{nome}: LDS={lds} > 16384"
        isa_txt = isa_por_sym.get(nome, "")
        assert isa_txt, f"{nome}: disassembly ausente no ELF"
        assert "ds_bpermute" not in isa_txt, f"{nome}: ds_bpermute encontrado!"
        assert "flat_load" not in isa_txt and "flat_store" not in isa_txt, f"{nome}: flat load/store encontrado!"
        if any(a in nome for a in alvos_w8):
            assert vg <= 64, f"{nome}: VGPR={vg} > 64 (perde w/SIMD=8)"
        if "kernel_gdn_wy_prep_inv_attn_bf16ILb1E" in nome:
            gld4_nt = sum(1 for ln in isa_txt.splitlines() if "global_load_dwordx4" in ln and " nt" in ln)
            gst4 = sum(1 for ln in isa_txt.splitlines() if "global_store_dwordx4" in ln)
            svx = sum(1 for ln in isa_txt.splitlines() if "saveexec" in ln)
            assert gld4_nt >= 4, f"{nome}: esperado >=4 global_load_dwordx4 nt, obtido {gld4_nt}"
            assert gst4 >= 4, f"{nome}: esperado >=4 global_store_dwordx4, obtido {gst4}"
            assert svx <= 30, f"{nome}: saveexec={svx} > 30 (regressão)"
        if "kernel_gdn_escalar_wy_bf16ILb1E" in nome:
            assert "saveexec" not in isa_txt, f"{nome}: saveexec inesperado no fast-path CS=64"
            assert "v_div_" not in isa_txt, f"{nome}: v_div inesperado no fast-path CS=64"
            gld4_nt = sum(1 for ln in isa_txt.splitlines() if "global_load_dwordx4" in ln and " nt" in ln)
            assert gld4_nt == 3, f"{nome}: esperado 3 global_load_dwordx4 nt, obtido {gld4_nt}"
        if (
            "kernel_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto" in nome
            or "kernel_moe_grouped_down_scatter_fp8_mfma" in nome
        ):
            gld_nt = sum(1 for ln in isa_txt.splitlines() if "global_load" in ln and (" nt" in ln or "sc1" in ln))
            assert gld_nt == 0, f"{nome}: load nt proibido nos pesos W13/W2 ({gld_nt} encontrados)"
        if "kernel_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto" in nome:
            nop2 = sum(1 for ln in isa_txt.splitlines() if re.search(r"s_nop [2-9]", ln))
            assert nop2 <= 16, f"{nome}: s_nop [2-9]={nop2} > 16"
    assert validados_c8b == 20, f"Esperados 20 kernels-alvo C8B no ELF, encontrados {validados_c8b}"


def test_p2_prefill_hip_qsa_splitd_gdn_hc_radix_e_portao_elf_cpu() -> None:
    """Valida otimizações P2 Prefill HIP (100% CPU): QSA `par_splitd<12u>`, GDN interchunk, HC, Radix e portão ELF/ISA.

    @llmdoc Prova em CPU sem tocar GPU:
            (1) Paridade exata de `kernel_qsa_atencao_esparsa_prefill_bf16_par_splitd<12u>` (4 waves cooperativas
                split-D128 pareadas `(q0, q1)` com máscara exata `own_mask` imune a `0*inf` em `m0 ^ m1`, `L` par/ímpar,
                `k_top=0` e cauda);
            (2) Paridade 0-ULP bit-exata de `empacotar_split_bf16x4_u64` (`f32_split_bf16_hi_lo_top`) vs `f32_split_bf16_hi_lo`;
            (3) Paridade 0-ULP bit-exata de `uint_float_para_chave_radix_ord` e coalescência `acumular_hist4_wave` sob
                EXEC completo e parcial;
            (4) Portão ELF+ISA sobre `/tmp/build-p2-prefill-hip/prefill_aux.so` (quando presente): `0` spill,
                `0 private_seg`, `<=128` VGPRs em todos os alvos, `<=64` VGPRs em `hc_*`/`radix`, `0 ds_bpermute`,
                `0 flat_load/store`, `0 v_add_co_u32` em `par_splitd`/`hc_mix`/`hc_injetar_norm`/`radix` e `ds_read_b128` em `par_splitd`.
    """
    import math
    import os
    import re
    import struct
    import subprocess
    import sys
    import tempfile
    from pathlib import Path
    import numpy as np

    fonte_hip = (Path(__file__).resolve().parents[1] / "kernels" / "gfx942" / "prefill.hip").read_text(encoding="utf-8")

    # 1. Contratos estruturais P2 no fonte HIP (`gdn_wy_interchunk`, `hc_*`, `radix_top512`; `HQ=24` mantido em `<12u>`).
    assert "kernel_qsa_atencao_esparsa_prefill_bf16<12u>" in fonte_hip
    assert "empacotar_split_bf16x4_u64(" in fonte_hip
    assert "fixar_offset_sgpr(" in fonte_hip
    assert "uint_float_para_chave_radix_ord(" in fonte_hip
    assert "acumular_hist4_wave" in fonte_hip

    # 2. Paridade 0-ULP bit-exata de `f32_split_bf16_hi_lo_top` + `perm` vs `f32_split_bf16_hi_lo`.
    def _f32_u32(v: float) -> int:
        return struct.unpack("<I", struct.pack("<f", v))[0]

    def _u32_f32(u: int) -> float:
        return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]

    def _split_ref(x: float) -> tuple[int, int]:
        u = _f32_u32(x)
        au = u & 0x7FFFFFFF
        x_fin = au < 0x7F800000
        hi_rne = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFFFFFF) >> 16
        hi_sat = (u >> 16) if au >= 0x7F7F8000 else hi_rne
        hi_u = 0x7FC0 if au > 0x7F800000 else hi_sat
        res = (np.float32(x) - np.float32(_u32_f32(hi_u << 16))) if x_fin else np.float32(0.0)
        ru = _f32_u32(float(res))
        lo_u = ((ru + 0x7FFF + ((ru >> 16) & 1)) & 0xFFFFFFFF) >> 16
        return hi_u & 0xFFFF, lo_u & 0xFFFF

    def _split_top(x: float) -> tuple[int, int]:
        u = _f32_u32(x)
        au = u & 0x7FFFFFFF
        x_fin = au < 0x7F800000
        hi_rne = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
        hi_sat = (u & 0xFFFF0000) if au >= 0x7F7F8000 else hi_rne
        hi_u = 0x7FC00000 if au > 0x7F800000 else hi_sat
        res = (np.float32(x) - np.float32(_u32_f32(hi_u))) if x_fin else np.float32(0.0)
        ru = _f32_u32(float(res))
        lo_top = (ru + 0x7FFF + ((ru >> 16) & 1)) & 0xFFFFFFFF
        return (hi_u >> 16) & 0xFFFF, (lo_top >> 16) & 0xFFFF

    rng = np.random.default_rng(202604)
    casos_u32 = [
        0x00000000, 0x80000000, 0x00000001, 0x007FFFFF, 0x3F800000, 0xBF800000,
        0x3F808000, 0x3F818000, 0x7F7F7FFF, 0x7F7F8000, 0x7F7FFFFF, 0xFF7F7FFF,
        0xFF7F8000, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7F800001, 0x7FC00000,
        0x7FFFFFFF, 0xFFC00042, 0xFFFFFFFF,
    ] + rng.integers(0, 0xFFFFFFFF, size=1024, dtype=np.uint32).tolist()
    for bits in casos_u32:
        xf = _u32_f32(int(bits))
        assert _split_top(xf) == _split_ref(xf), f"Divergencia split_top para 0x{bits:08x}"

    # 3. Paridade 0-ULP de `uint_float_para_chave_radix_ord` e `acumular_hist4_wave` (EXEC completo e parcial).
    def _chave_ref(u: int) -> int:
        if (u & 0x7FFFFFFF) > 0x7F800000:
            return 0xFFFFFFFF
        if u == 0x80000000:
            u = 0
        return (~u & 0xFFFFFFFF) if (u & 0x80000000) else (u ^ 0x80000000)

    def _chave_branchless(u: int) -> int:
        eh_nan = (u & 0x7FFFFFFF) > 0x7F800000
        if u == 0x80000000:
            u = 0
        sinal = 0xFFFFFFFF if (u & 0x80000000) else 0
        masc = sinal | 0x80000000
        return 0xFFFFFFFF if eh_nan else (u ^ masc)

    for bits in casos_u32:
        assert _chave_branchless(int(bits)) == _chave_ref(int(bits))

    for n_ativas in (64, 37, 1):
        buckets = rng.integers(0, 8, size=(n_ativas, 4), dtype=np.uint32)
        buckets[: max(1, n_ativas // 2), 0] = 3  # bucket quente dominante
        h_ref = np.zeros(8, dtype=np.uint32)
        for lane in range(n_ativas):
            for k in range(4):
                h_ref[buckets[lane, k]] += 1
        h_wave = np.zeros(8, dtype=np.uint32)
        quente = int(buckets[0, 0])
        m = [sum((1 << lane) for lane in range(n_ativas) if int(buckets[lane, k]) == quente) for k in range(4)]
        lider = (m[0] & -m[0]).bit_length() - 1
        tot_q = sum(bin(mk).count("1") for mk in m)
        assert lider == 0
        h_wave[quente] += tot_q
        for lane in range(n_ativas):
            for k in range(4):
                bk = int(buckets[lane, k])
                if bk != quente:
                    h_wave[bk] += 1
        assert np.array_equal(h_wave, h_ref)

    # 4. Paridade funcional de `par_splitd<12u>` em CPU (split-D128, união `(q0, q1)`, cauda e imunidade a `0*inf`).
    D = 256
    GQA = 12
    escala = np.float32(1.0 / math.sqrt(D))
    for L_teste, inicio_pos in ((3, 18), (2, 0)):
        fim_pos = inicio_pos + L_teste
        n_toks = fim_pos + 8
        Q = (rng.standard_normal((L_teste, GQA, D)) * 0.1).astype(np.float32)
        K = (rng.standard_normal((n_toks, D)) * 0.1).astype(np.float32)
        V = (rng.standard_normal((n_toks, D)) * 0.1).astype(np.float32)
        # Injeta `inf` em tokens fora do conjunto ativo de q0 (mas ativos em q1) para testar imunidade a `0*inf`.
        top_g_list: list[list[int]] = []
        for q_idx in range(L_teste):
            max_g = (inicio_pos + q_idx + 1) >> 2
            if max_g == 0:
                top_g_list.append([])
            elif q_idx % 2 == 0:
                top_g_list.append([g for g in range(max_g) if g % 2 == 0])
            else:
                top_g_list.append([g for g in range(max_g) if g % 2 == 1])
        if L_teste >= 2 and inicio_pos >= 16:
            V[4:8, :] = np.inf  # grupo 1 pertence só a q1; q0 tem `own_mask` zerada ali e NÃO pode produzir NaN!

        for bx in range((L_teste + 1) >> 1):
            q0, q1 = bx * 2, bx * 2 + 1
            tem_q1 = q1 < L_teste
            t0 = top_g_list[q0]
            t1 = top_g_list[q1] if tem_q1 else []
            uniao = sorted(set(t0) | set(t1))
            for q_loc, q_id, t_own in ((0, q0, set(t0)), (1, q1, set(t1))):
                if q_loc == 1 and not tem_q1:
                    continue
                pos_q = inicio_pos + q_id
                max_g = (pos_q + 1) >> 2
                cauda_ini = max_g << 2
                cauda_len = (pos_q + 1) - cauda_ini
                toks_ativos = [g * 4 + j for g in sorted(t_own) for j in range(4)] + [
                    cauda_ini + j for j in range(cauda_len) if cauda_ini + j < fim_pos
                ]
                # Referência direta sobre os tokens ativos da query.
                if toks_ativos:
                    s_ref = (Q[q_id] @ K[toks_ativos].T) * escala
                    s_ref = s_ref - np.max(s_ref, axis=-1, keepdims=True)
                    p_ref = np.exp(s_ref)
                    p_ref = p_ref / np.sum(p_ref, axis=-1, keepdims=True)
                    o_ref = p_ref @ V[toks_ativos]
                else:
                    o_ref = np.zeros((GQA, D), dtype=np.float32)

                # Simulação Split-D128 cooperativa sobre blocos da união + cauda (com máscara exata `own_mask`).
                o_lo = np.zeros((GQA, 128), dtype=np.float32)
                o_hi = np.zeros((GQA, 128), dtype=np.float32)
                m_r = np.full((GQA,), -np.inf, dtype=np.float32)
                l_r = np.zeros((GQA,), dtype=np.float32)
                blocos_kv: list[tuple[list[int], list[bool]]] = []
                for i in range(0, len(uniao), 4):
                    grps = uniao[i : i + 4]
                    slots = [g * 4 + j for g in grps for j in range(4)]
                    mask = [(g in t_own) for g in grps for _ in range(4)]
                    blocos_kv.append((slots, mask))
                if cauda_len > 0 and cauda_ini < fim_pos:
                    blocos_kv.append(([cauda_ini + j for j in range(cauda_len)], [True] * cauda_len))
                for slots, mask in blocos_kv:
                    if not any(mask):
                        continue
                    s_lo = Q[q_id, :, :128] @ K[slots, :128].T
                    s_hi = Q[q_id, :, 128:] @ K[slots, 128:].T
                    s_tot = (s_lo + s_hi) * escala
                    for col, ok in enumerate(mask):
                        if not ok:
                            s_tot[:, col] = -np.inf
                    mt = np.max(s_tot, axis=-1)
                    mn = np.maximum(m_r, mt)
                    rs = np.where(l_r != 0.0, np.exp(m_r - mn), 0.0)
                    pv = np.where(np.array(mask)[None, :], np.exp(s_tot - mn[:, None]), 0.0)
                    l_r = l_r * rs + np.sum(pv, axis=-1)
                    m_r = mn
                    o_lo = o_lo * rs[:, None]
                    o_hi = o_hi * rs[:, None]
                    v_blk = np.where(np.array(mask)[:, None], V[slots], 0.0)
                    o_lo += pv @ v_blk[:, :128]
                    o_hi += pv @ v_blk[:, 128:]
                inv_l = np.where(l_r > 0.0, 1.0 / l_r, 0.0)[:, None]
                o_got = np.concatenate([o_lo * inv_l, o_hi * inv_l], axis=-1)
                if q_id == 0 and L_teste >= 2 and inicio_pos >= 16:
                    assert np.isfinite(o_got).all(), "par_splitd nao pode propagar 0*inf em m0 ^ m1!"
                if np.isfinite(o_ref).all():
                    assert np.allclose(o_got, o_ref, atol=1e-5, rtol=1e-5)

    # 5. Portão ELF + ISA ao vivo sobre `prefill_aux.so` (fail-closed; `pytest.skip` explícito se artefato/LLVM ausente).
    so_p2 = _resolver_prefill_aux_so("MK_P2_PREFILL_SO")
    blocos_elf, isa_por_sym = _carregar_elf_e_isa_prefill(so_p2)

    alvos_p2 = (
        "kernel_qsa_atencao_esparsa_prefill_bf16ILj12E",
        "kernel_gdn_wy_interchunk_bf16_mfma",
        "kernel_hc_injetar_norm_bf16",
        "kernel_hc_mix_bf16",
        "kernel_qsa_radix_top512",
    )
    alvos_sem_add_co = (
        "kernel_hc_injetar_norm_bf16",
        "kernel_hc_mix_bf16",
        "kernel_qsa_radix_top512",
    )
    validados_p2 = 0
    for b in blocos_elf:
        nome = b[".name"]
        vg = int(b[".vgpr_count"])
        lds = int(b[".group_segment_fixed_size"])
        priv = int(b[".private_segment_fixed_size"])
        vsp = int(b[".vgpr_spill_count"])
        ssp = int(b[".sgpr_spill_count"])
        assert vsp == 0 and ssp == 0, f"{nome}: spill vgpr={vsp} sgpr={ssp}"
        assert priv == 0, f"{nome}: private_seg={priv}"
        if not any(a in nome for a in alvos_p2):
            continue
        validados_p2 += 1
        assert vg <= 128, f"{nome}: VGPR={vg} > 128"
        assert lds <= 16384, f"{nome}: LDS={lds} > 16384"
        isa_txt = isa_por_sym.get(nome, "")
        assert isa_txt, f"{nome}: disassembly ausente no ELF"
        assert "ds_bpermute" not in isa_txt, f"{nome}: ds_bpermute encontrado!"
        assert "flat_load" not in isa_txt and "flat_store" not in isa_txt, f"{nome}: flat load/store encontrado!"
        if any(a in nome for a in alvos_sem_add_co):
            assert "v_add_co_u32" not in isa_txt, f"{nome}: v_add_co_u32 inesperado!"
    assert validados_p2 == 8, f"Esperados 8 kernels-alvo P2 no ELF, encontrados {validados_p2}"


def test_k2_prefill_qsa_esparso_splitkv_contrato_e_despacho() -> None:
    """Valida contrato estático D-R32-1/ABI de `mk_qsa_atencao_esparsa_prefill_splitkv_bf16` (Campanha K2)
    e despacho em `prefill.py` + `qwen4_engine.py` para sufixos curtos (`L <= 256`, `k_top >= 64`)."""
    from pathlib import Path

    fonte_hip = (Path(__file__).resolve().parents[1] / "kernels" / "gfx942" / "prefill.hip").read_text(encoding="utf-8")
    for marcador in (
        "void kernel_qsa_prefill_esparso_splitkv_fase1_mfma(",
        "void kernel_qsa_prefill_esparso_splitkv_combinar_bf16(",
        'extern "C" int mk_qsa_atencao_esparsa_prefill_splitkv_bf16(',
        "fmax_propagar_nan_prefill_f32(",
        "reduzir_max_16_prop_nan_prefill(",
        "L <= 0 || L > 256",
        "lancar_qsa_prefill_splitkv_impl<8u, 64u>",
        "lancar_qsa_prefill_splitkv_impl<8u, 2u>",
        "lancar_qsa_prefill_splitkv_impl<12u, 64u>",
        "lancar_qsa_prefill_splitkv_impl<12u, 2u>",
    ):
        assert marcador in fonte_hip, f"Marcador K2 ausente em prefill.hip: {marcador}"

    # Verifica invariante de orçamento de scratch `L * NSPLIT <= 512` em todo L in [1, 256].
    for L_val in range(1, 257):
        ns = 64 if L_val <= 8 else (32 if L_val <= 16 else (16 if L_val <= 32 else (8 if L_val <= 64 else (4 if L_val <= 128 else 2))))
        assert L_val * ns <= 512, f"Estourou 512 slices para L={L_val}, NSPLIT={ns}"

    fonte_pre = (Path(__file__).resolve().parents[1] / "redline" / "engine" / "prefill.py").read_text(encoding="utf-8")
    fonte_q4 = (Path(__file__).resolve().parents[1] / "redline" / "engine" / "qwen4_engine.py").read_text(encoding="utf-8")
    assert "mk_qsa_atencao_esparsa_prefill_splitkv_bf16" in fonte_pre
    assert "mk_qsa_atencao_esparsa_prefill_splitkv_bf16" in fonte_q4


