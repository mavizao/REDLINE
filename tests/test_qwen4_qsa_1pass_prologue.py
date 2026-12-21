#!/usr/bin/env python3
"""Testes CPU do vencedor `T6-Qwen4` (Onda 2 Vales HBM3: QSA Curto 1-Pass em `B<=2` + Prólogo MTP3 Fundido).

Responsabilidades:
- Validar o contrato estático ABI v17 consolidado (`T5b` + `T6-Qwen4` + `presence_penalty` = `59` exports `mk_q4_*`, poda total
  de `T2a`/`T2b`, zero itens proibidos, zero `ds_bpermute`, `__launch_bounds__(512, 2)` / `(256, 4)` e
  bijeção `swizzle_xcd8_linear`);
- Validar o carregamento ABI v17 em `_carregar_lib_qwen4_decode` (rejeição de ABI v16 obsoleta e paridade 1:1
  das assinaturas `ctypes` dos 3 novos símbolos `T6-Qwen4` + `T5b` contra `kernels/gfx942/qwen4_decode.hip`);
- Validar em CPU o contrato matemático independente contra PyTorch FP32 (`<= 1 ULP BF16` + D-R32-1 `NaN`/`+Inf`/`-Inf`
  e `RMSNorm` Gemma em `D=2048` e `D=8192`) e a ancoragem estática literal no fonte vivo de `qwen4_decode_aux.hip`
  (prova 0-ULP bit-exata em GPU é validada em silício `EXACT(512t)`);
- Validar as flags fail-loud (`QWEN4_QSA_CURTO_1PASS`, `QWEN4_MTP_PROLOGO_FUNDIDO`), o contrato real de produção
  (padrão desligado usando `K1` Split-KV denso MFMA, com `QSA curto 1-pass` opt-in via `QWEN4_QSA_CURTO_1PASS=1`
  em `eh_longo=False`, `pos <= 2048`, `B <= 2`, preservando Split-KV em `eh_longo=True` ou `B >= 3`) e a composição
  simultânea `T5b + T6-Qwen4` no prólogo MTP3 (`mk_q4_draft_prologo_norm_bf16` + `mk_q4_gemm_skinny_bf16`).

@package megakernel.tests.test_b1_t6_qwen4_qsa_prologo_mi300
@llmdoc Suíte 100% CPU para `T6-Qwen4` consolidado sobre `T5b`, sem tocar em GPU local ou remota.
"""

from __future__ import annotations

import ctypes
import math
import pathlib
import re
from typing import Any

import pytest
import torch

from redline.engine.qwen4_engine import (
    HC_LARGURA_QWEN4,
    HC_RAMOS,
    OCULTO_QWEN4,
    QWEN4_DECODE_ABI_VERSAO,
    MotorQwen4MI300,
    _carregar_lib_qwen4_decode,
    _interpretar_flag_bool_qwen4,
)

RAIZ_REPO = pathlib.Path(__file__).resolve().parents[1]
CAMINHO_HIP_DECODE = RAIZ_REPO / "kernels" / "gfx942" / "qwen4_decode.hip"

SIMBOLOS_T5B_T6_ABI_V17: tuple[str, ...] = (
    "mk_q4_gemm_skinny_duplo_bf16",
    "mk_q4_qsa_atencao_decode_curto_1pass_bf16",
    "mk_q4_qsa_batched_curto_1pass_bf16",
    "mk_q4_draft_prologo_norm_bf16",
)


def _remover_comentarios_cpp(codigo: str) -> str:
    """Remove comentários `//` e `/* ... */` preservando o código C++/HIP executável."""
    sem_bloco = re.sub(r"/\*.*?\*/", "", codigo, flags=re.S)
    return re.sub(r"//[^\n]*", "", sem_bloco)


def _extrair_corpo_funcao(codigo: str, assinatura: str) -> str:
    """Extrai o corpo delimitado por chaves de uma função no código HIP."""
    ini = codigo.index(assinatura)
    abre = codigo.index("{", ini)
    prof = 0
    for pos in range(abre, len(codigo)):
        ch = codigo[pos]
        if ch == "{":
            prof += 1
        elif ch == "}":
            prof -= 1
            if prof == 0:
                return codigo[ini : pos + 1]
    raise AssertionError(f"Chave de fechamento não encontrada para {assinatura}")


def _swizzle_xcd8_linear(wg_id: int, total: int) -> int:
    """Replica `swizzle_xcd8_linear(wg_id, total)` de `qwen4_decode_aux.hip`."""
    xcd = wg_id & 7
    slot = wg_id >> 3
    base = total >> 3
    rem = total & 7
    return xcd * base + (xcd if xcd < rem else rem) + slot


def _dist_ulp_bf16(u1: int, u2: int) -> int:
    """Calcula a distância em ULPs BF16 entre dois padrões finitos `uint16` (tratando `+0.0 == -0.0`)."""
    if (u1 & 0x7FFF) == 0 and (u2 & 0x7FFF) == 0:
        return 0
    s1 = (0x8000 - (u1 & 0x7FFF)) if (u1 & 0x8000) else (0x8000 + (u1 & 0x7FFF))
    s2 = (0x8000 - (u2 & 0x7FFF)) if (u2 & 0x8000) else (0x8000 + (u2 & 0x7FFF))
    return abs(s1 - s2)


def _assert_paridade_bf16_1ulp(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    piso_cancelamento: float = 1e-3,
    atol_cancelamento: float = 1e-5,
) -> None:
    """Valida divergência `<= 1 ULP BF16` em todo o domínio não-cancelado (`max(|a|, |b|) >= 1e-3`)
    e erro absoluto `<= 1e-5` em termos com cancelamento próximo de zero (`|x| < 1e-3`)."""
    fa = a.contiguous().float().reshape(-1)
    fb = b.contiguous().float().reshape(-1)
    ua = a.contiguous().view(torch.uint16).reshape(-1).tolist()
    ub = b.contiguous().view(torch.uint16).reshape(-1).tolist()
    assert len(ua) == len(ub)
    for x_u, y_u, x_f, y_f in zip(ua, ub, fa.tolist(), fb.tolist()):
        if max(abs(x_f), abs(y_f)) >= piso_cancelamento:
            assert _dist_ulp_bf16(x_u, y_u) <= 1, (
                f"Divergência > 1 ULP BF16: {x_f} (0x{x_u:04x}) vs {y_f} (0x{y_u:04x}), "
                f"ulp={_dist_ulp_bf16(x_u, y_u)}"
            )
        else:
            assert abs(x_f - y_f) <= atol_cancelamento, (
                f"Erro absoluto > {atol_cancelamento} próximo de zero: {x_f} vs {y_f}"
            )


def _reduzir_soma_wave64_f32(vals_256: torch.Tensor) -> torch.Tensor:
    """Emula `reduzir_soma_wave64` sobre 4 waves64 em FP32, retornando `lds_sq[4]`."""
    w = vals_256.to(torch.float32).view(4, 64)
    for _ in range(6):
        w = w[:, 0::2] + w[:, 1::2]
    return w.squeeze(-1)


class _FnSpy:
    """Stub de função C que captura `argtypes`, `restype` e lista de chamadas."""

    def __init__(self, retorno: int = 0) -> None:
        self.argtypes: list[Any] | None = None
        self.restype: Any = None
        self.retorno = retorno
        self.chamadas: list[tuple[Any, ...]] = []

    def __call__(self, *args: Any) -> int:
        self.chamadas.append(args)
        return self.retorno


def _criar_lib_stub_v17(abi: int = 17) -> Any:
    """Constrói stub completo com todos os 59 símbolos da ABI v17 extraídos do `.hip`."""
    codigo = _remover_comentarios_cpp(CAMINHO_HIP_DECODE.read_text(encoding="utf-8"))
    exports_int = re.findall(r'extern\s+"C"\s+int\s+(mk_q4_[a-zA-Z0-9_]+)\s*\(', codigo)

    class _Stub:
        pass

    stub = _Stub()
    stub.mk_q4_decode_abi_versao = _FnSpy(retorno=abi)
    for nome in exports_int:
        setattr(stub, nome, _FnSpy(retorno=0))
    return stub


# =================================================================================================
# 1. Contrato estático ABI v17 (`T5b` + `T6-Qwen4` + `presence_penalty` = 59 exports, sem `T2a`/`T2b`), pureza e ctypes
# =================================================================================================


def test_t6_qwen4_contrato_estatico_abi_v17_e_marcadores() -> None:
    """Valida ABI v17 (59 exports), poda de T2a/T2b, zero itens proibidos, zero `ds_bpermute` e `launch_bounds`."""
    assert QWEN4_DECODE_ABI_VERSAO == 17

    codigo = CAMINHO_HIP_DECODE.read_text(encoding="utf-8")
    codigo_puro = _remover_comentarios_cpp(codigo)

    assert "constexpr uint32_t kQwen4DecodeAbiVersao = 17u;" in codigo_puro
    exports = re.findall(r'extern\s+"C"\s+(?:uint32_t|int)\s+(mk_q4_[a-zA-Z0-9_]+)\s*\(', codigo_puro)
    assert len(exports) == 59
    assert len(set(exports)) == 59
    for nome in SIMBOLOS_T5B_T6_ABI_V17:
        assert nome in exports

    # Perdedores podados (`T2a`/`T2b`) ausentes do `.hip`
    for podado in (
        "kernel_q4_hc_norm_down_mfma_w8_l8_bf16",
        "kernel_q4_hc_up_mix_inject_mfma_sk4_n8_w8_bf16",
        "mk_q4_hc_norm_down_silu_l8_bf16",
        "mk_q4_hc_up_mix_inject_256cta_bf16",
    ):
        assert podado not in codigo_puro

    # Zero frameworks/macros proibidos.
    for proibido in ("REDLINE_EXP_", "aiter", "vllm", "ATOM_", "-ffast-math"):
        assert proibido not in codigo

    # Seção 13 (`T6-Qwen4`) tem zero `ds_bpermute`, `ds_permute` e `bpermute`.
    sec13 = _remover_comentarios_cpp(codigo[codigo.index("// 13. ONDA 2 VALES HBM3") :])
    assert "ds_bpermute" not in sec13
    assert "ds_permute" not in sec13
    assert "bpermute" not in sec13
    assert not re.search(r"ds_b?permute", sec13)

    c_qsa_core = _remover_comentarios_cpp(_extrair_corpo_funcao(codigo, "void qsa_curto_1pass_executar_core("))
    assert "float lds_o[kQsaNSplit][256];" in c_qsa_core
    assert "float lds_ml[kQsaNSplit][2];" in c_qsa_core
    assert c_qsa_core.count("__syncthreads();") == 1
    assert "__launch_bounds__(512, 2) void kernel_q4_qsa_curto_1pass_bf16(" in codigo_puro
    assert "__launch_bounds__(512, 2) void kernel_q4_qsa_curto_1pass_batched_bf16(" in codigo_puro

    c_prologo = _remover_comentarios_cpp(_extrair_corpo_funcao(codigo, "void kernel_q4_draft_prologo_norm_bf16("))
    assert "if (bid < L)" in c_prologo
    assert "__builtin_trap();" in c_prologo
    assert "__launch_bounds__(256, 4) void kernel_q4_draft_prologo_norm_bf16(" in codigo_puro


def test_t6_qwen4_swizzle_xcd8_bijecao() -> None:
    """Prova bijeção exata de `swizzle_xcd8_linear` em todos os grids `16 * L` do QSA curto 1-pass."""
    for total in (16, 32, 64, 128, 256, 512):
        mapeados = [_swizzle_xcd8_linear(w, total) for w in range(total)]
        assert sorted(mapeados) == list(range(total))


def test_t6_qwen4_carregar_abi_v17_e_assinaturas_ctypes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Valida rejeição de ABI v16 obsoleta e registro exato dos símbolos `T5b` + `T6-Qwen4` na ABI v17."""
    so_falso = tmp_path / "qwen4_decode.so"
    so_falso.write_bytes(b"ELF-mock-v17")
    logs: list[str] = []

    stub_v16 = _criar_lib_stub_v17(abi=16)
    monkeypatch.setattr(ctypes, "CDLL", lambda _p: stub_v16)
    lib_rej, arq_rej = _carregar_lib_qwen4_decode(tmp_path, logs.append)
    assert lib_rej is None and arq_rej is None
    assert any("ABI=16 (esperada=17)" in m for m in logs)

    stub_v17 = _criar_lib_stub_v17(abi=17)
    monkeypatch.setattr(ctypes, "CDLL", lambda _p: stub_v17)
    lib_ok, arq_ok = _carregar_lib_qwen4_decode(tmp_path, logs.append)
    assert lib_ok is stub_v17
    assert arq_ok == so_falso.resolve()

    i32 = ctypes.c_int32
    u64 = ctypes.c_uint64
    vp = ctypes.c_void_p

    assert stub_v17.mk_q4_gemm_skinny_duplo_bf16.argtypes == [u64] * 5 + [i32, i32, i32, i32, vp]
    assert stub_v17.mk_q4_gemm_skinny_duplo_bf16.restype is i32
    assert stub_v17.mk_q4_qsa_atencao_decode_curto_1pass_bf16.argtypes == [u64] * 7 + [i32, vp]
    assert stub_v17.mk_q4_qsa_atencao_decode_curto_1pass_bf16.restype is i32
    assert stub_v17.mk_q4_qsa_batched_curto_1pass_bf16.argtypes == [u64] * 18 + [i32] * 5 + [vp]
    assert stub_v17.mk_q4_qsa_batched_curto_1pass_bf16.restype is i32
    assert stub_v17.mk_q4_draft_prologo_norm_bf16.argtypes == [u64, i32] + [u64] * 6 + [i32, i32, vp]
    assert stub_v17.mk_q4_draft_prologo_norm_bf16.restype is i32


# =================================================================================================
# 2. Contrato numérico CPU (vs PyTorch FP32 `<= 1 ULP BF16` + D-R32-1) e ancoragem estática `.hip`
# =================================================================================================


def _emular_qsa_curto_1pass_qwen4(
    q_rope: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    paginas: list[int],
    pos_atual: int,
    qkv: torch.Tensor,
) -> torch.Tensor:
    """Emula em CPU o núcleo `qsa_curto_1pass_executar_core` (16 splits intra-CTA em FP32, `exp2f`, D-R32-1 e gate)."""
    L = q_rope.shape[0]
    escala_log2e = 0.0625 * math.log2(math.e)
    gated_out = torch.empty((L, 4096), dtype=torch.bfloat16)

    for q in range(L):
        total_toks = max(0, pos_atual + q + 1)
        n_splits_ativos = (
            0
            if total_toks == 0
            else (
                1
                if total_toks < 16
                else (2 if total_toks < 32 else (4 if total_toks < 64 else (8 if total_toks < 128 else 16)))
            )
        )
        for head in range(16):
            hkv = head // 8
            qf = q_rope[q, head].float() * escala_log2e
            ms = [float("-inf")] * 16
            ls = [0.0] * 16
            os_buf = [torch.full((256,), float("nan"), dtype=torch.float32) for _ in range(16)]

            for sp in range(16):
                if sp >= n_splits_ativos:
                    continue
                tok_ini = (total_toks * sp) // n_splits_ativos
                tok_fim = (total_toks * (sp + 1)) // n_splits_ativos
                if tok_ini >= tok_fim:
                    continue
                m_reg = float("-inf")
                l_reg = 0.0
                o_reg = torch.zeros(256, dtype=torch.float32)
                for tok in range(tok_ini, tok_fim):
                    p_fis = paginas[tok >> 4]
                    slot = (p_fis << 4) + (tok & 15)
                    kf = k_cache[slot, hkv].float()
                    vf = v_cache[slot, hkv].float()
                    dot = float(torch.dot(qf, kf).item())
                    m_prev = m_reg
                    m_new = float("nan") if (math.isnan(m_prev) or math.isnan(dot)) else max(m_prev, dot)
                    if math.isnan(m_new) or (math.isinf(dot) and dot > 0.0):
                        m_reg = float("nan")
                        l_reg = float("nan")
                        o_reg.fill_(float("nan"))
                    elif dot > m_prev:
                        r_sc = (2.0 ** (m_prev - dot)) if l_reg > 0.0 else 0.0
                        m_reg = dot
                        l_reg = l_reg * r_sc + 1.0
                        o_reg = o_reg * r_sc + vf
                    else:
                        p = (2.0 ** (dot - m_prev)) if dot > float("-inf") else 0.0
                        if math.isnan(p):
                            m_reg = float("nan")
                            l_reg = float("nan")
                            o_reg.fill_(float("nan"))
                        else:
                            l_reg += p
                            o_reg = o_reg + vf * p
                ms[sp] = m_reg
                ls[sp] = l_reg
                if math.isnan(l_reg) or l_reg > 0.0:
                    os_buf[sp] = o_reg

            algum_nan = any(math.isnan(ms[s]) or math.isnan(ls[s]) for s in range(16))
            ativos = [ls[s] > 0.0 for s in range(16)]
            m_glob = float("-inf")
            for s in range(16):
                v_s = ms[s] if ativos[s] else float("-inf")
                m_glob = float("nan") if (math.isnan(m_glob) or math.isnan(v_s)) else max(m_glob, v_s)
            w = [(2.0 ** (ms[s] - m_glob)) if ativos[s] else 0.0 for s in range(16)]
            algum_w_nan = any(ativos[s] and math.isnan(w[s]) for s in range(16))
            l_tot = 0.0
            for s in range(16):
                if ativos[s]:
                    l_tot = w[s] * ls[s] + l_tot
            tem_nan = algum_nan or algum_w_nan or math.isnan(m_glob) or math.isnan(l_tot) or (l_tot == 0.0)
            o_tot = torch.zeros(256, dtype=torch.float32)
            if not tem_nan:
                for s in range(16):
                    if ativos[s]:
                        o_tot = o_tot + w[s] * os_buf[s]
            inv_l = float("nan") if tem_nan else (1.0 / l_tot)
            a_bf = (o_tot * inv_l).to(torch.bfloat16).float()
            g_raw = qkv[q, head * 256 : (head + 1) * 256].float()
            sig = 1.0 / (1.0 + torch.exp(-g_raw))
            gated_out[q, head * 256 : (head + 1) * 256] = (a_bf * sig).to(torch.bfloat16)
    return gated_out


def _referencia_qsa_qwen4_pytorch_fp32(
    q_rope: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    paginas: list[int],
    pos_atual: int,
    qkv: torch.Tensor,
) -> torch.Tensor:
    """Referência independente PyTorch FP32 (`Q @ K.T * 0.0625 -> softmax -> @ V * sigmoid(gate)` + D-R32-1)."""
    L = q_rope.shape[0]
    out = torch.empty((L, 4096), dtype=torch.bfloat16)
    nan_vec = torch.full((256,), float("nan"), dtype=torch.bfloat16)
    for q in range(L):
        total_toks = max(0, pos_atual + q + 1)
        if total_toks == 0:
            out[q].fill_(float("nan"))
            continue
        slots = torch.tensor([(paginas[t >> 4] << 4) + (t & 15) for t in range(total_toks)], dtype=torch.int64)
        for head in range(16):
            hkv = head // 8
            qf = q_rope[q, head].float()
            kf = k_cache[slots, hkv].float()
            vf = v_cache[slots, hkv].float()
            scores = torch.matmul(kf, qf) * 0.0625
            if torch.isnan(scores).any() or torch.isposinf(scores).any():
                out[q, head * 256 : (head + 1) * 256] = nan_vec
                continue
            probs = torch.softmax(scores, dim=0)
            if torch.isnan(probs).any():
                out[q, head * 256 : (head + 1) * 256] = nan_vec
                continue
            a_bf = torch.matmul(probs, vf).to(torch.bfloat16).float()
            g_raw = qkv[q, head * 256 : (head + 1) * 256].float()
            out[q, head * 256 : (head + 1) * 256] = (a_bf * torch.sigmoid(g_raw)).to(torch.bfloat16)
    return out


@pytest.mark.parametrize("pos_atual", [0, 7, 15, 31, 63, 127, 256, 512])
def test_t6_qwen4_qsa_curto_1pass_paridade_bit_exata_e_nan_cpu(pos_atual: int) -> None:
    """Valida contrato matemático do QSA curto 1-pass contra referência independente PyTorch FP32
    (`<= 1 ULP BF16`) e D-R32-1 (`NaN`, `+Inf`, `-Inf`, `total_toks == 0`).

    Nota: a prova 0-ULP bit-exata em GPU entre `curto_1pass` e `splitkv_fase1 + combinar_gate<16u>` é executada
    em silício (`EXACT(512t)`); no CPU validamos aqui o contrato independente e a ancoragem estática no `.hip`.
    """
    gen = torch.Generator(device="cpu").manual_seed(40260 + pos_atual)
    L = 4 if pos_atual <= 64 else 2
    n_pags = ((pos_atual + L) + 15) // 16 + 1
    paginas = list(reversed(range(n_pags)))
    q_rope = (torch.randn((L, 16, 256), generator=gen) * 0.2).to(torch.bfloat16)
    k_cache = (torch.randn((n_pags * 16, 2, 256), generator=gen) * 0.2).to(torch.bfloat16)
    v_cache = (torch.randn((n_pags * 16, 2, 256), generator=gen) * 0.2).to(torch.bfloat16)
    qkv = (torch.randn((L, 9216), generator=gen) * 0.3).to(torch.bfloat16)

    out_1pass = _emular_qsa_curto_1pass_qwen4(q_rope, k_cache, v_cache, paginas, pos_atual, qkv)
    out_ref = _referencia_qsa_qwen4_pytorch_fp32(q_rope, k_cache, v_cache, paginas, pos_atual, qkv)
    _assert_paridade_bf16_1ulp(out_1pass, out_ref)

    if pos_atual == 31:
        q_pos = q_rope.clone()
        q_pos[0, 0, 0] = 1.0
        for val_bad in (float("inf"), float("nan")):
            k_bad = k_cache.clone()
            k_bad[(paginas[0] << 4), 0, 0] = val_bad
            o_1 = _emular_qsa_curto_1pass_qwen4(q_pos, k_bad, v_cache, paginas, pos_atual, qkv)
            o_r = _referencia_qsa_qwen4_pytorch_fp32(q_pos, k_bad, v_cache, paginas, pos_atual, qkv)
            assert torch.isnan(o_1[0, :256]).all()
            assert torch.isnan(o_r[0, :256]).all()

        k_neginf = k_cache.clone()
        k_neginf[(paginas[0] << 4), 0, 0] = float("-inf")
        o_1_ni = _emular_qsa_curto_1pass_qwen4(q_pos, k_neginf, v_cache, paginas, pos_atual, qkv)
        o_r_ni = _referencia_qsa_qwen4_pytorch_fp32(q_pos, k_neginf, v_cache, paginas, pos_atual, qkv)
        assert not torch.isnan(o_1_ni[0, :256]).any()
        _assert_paridade_bf16_1ulp(o_1_ni[0, :256], o_r_ni[0, :256])

        # `total_toks == 0` (`pos_atual = -1`, `q = 0`) -> D-R32-1 NaN
        o_vazio = _emular_qsa_curto_1pass_qwen4(q_pos[:1], k_cache, v_cache, paginas, -1, qkv[:1])
        assert torch.isnan(o_vazio[0]).all()


def test_t6_qwen4_qsa_1pass_ancoragem_estatica_hip() -> None:
    """Ancoragem estática literal em `qwen4_decode.hip`: confere que `kernel_q4_qsa_curto_1pass{,_batched}_bf16`
    chamam `qsa_curto_1pass_executar_core` com as guardas D-R32-1 e que o caminho padrão denso MFMA (`K1`)
    despacha `kernel_q4_qsa_splitkv_fase1_denso_mfma_{b1,batched}` + `combinar_gate`."""
    limpo = _remover_comentarios_cpp(CAMINHO_HIP_DECODE.read_text(encoding="utf-8"))
    c_k1 = _extrair_corpo_funcao(limpo, "void kernel_q4_qsa_curto_1pass_bf16(")
    c_kb = _extrair_corpo_funcao(limpo, "void kernel_q4_qsa_curto_1pass_batched_bf16(")
    c_core = _extrair_corpo_funcao(limpo, "void qsa_curto_1pass_executar_core(")
    c_mfma = _extrair_corpo_funcao(limpo, "void q4_qsa_splitkv_fase1_esparso_mfma_impl(")
    c_cg = _extrair_corpo_funcao(limpo, "void kernel_q4_qsa_splitkv_combinar_gate_bf16(")

    assert "qsa_curto_1pass_executar_core(" in c_k1
    assert "qsa_curto_1pass_executar_core(" in c_kb
    assert "if constexpr (kDenso)" in c_mfma

    # Guardas D-R32-1 e softmax online base-2 em `qsa_curto_1pass_executar_core`
    trechos_f1 = (
        "dot = fmaf(q_reg[d], kf[d], dot);",
        "dot = reduzir_soma_subwave32(dot);",
        "const float m_new = fmax_propagar_nan_f32(m_prev, dot);",
        "if (isnan(m_new) || (isinf(dot) && dot > 0.0f))",
        "const float r_sc = (l_reg > 0.0f) ? exp2f(m_prev - dot) : 0.0f;",
        "l_reg = fmaf(l_reg, r_sc, 1.0f);",
        "o_reg[d] = fmaf(o_reg[d], r_sc, vf[d]);",
        "const float p = (dot > -INFINITY) ? exp2f(dot - m_prev) : 0.0f;",
        "o_reg[d] = fmaf(vf[d], p, o_reg[d]);",
        "if (isnan(l_reg) || l_reg > 0.0f)",
    )
    for trecho in trechos_f1:
        assert trecho in c_core, f"Ausente em qsa_curto_1pass_executar_core: {trecho}"

    # Mesma redução serial crescente de `l_tot`, redução `o0..o3` em `s=0..15` e `aplicar_gate` de `combinar_gate<16u>`
    trechos_cg = (
        "const bool split_nan = eh_s && (isnan(ms) || isnan(ls));",
        "const bool ativo = (eh_s && ls > 0.0f);",
        "const float m_sw16 = reduzir_max_subwave16_prop_nan(ativo ? ms : -INFINITY);",
        "for (uint32_t s = 0u; s < kQsaNSplit; ++s)",
        "l_tot = fmaf(ler_lane_f32(w, int(s)), ler_lane_f32(ls, int(s)), l_tot);",
        "const bool tem_nan = algum_nan || algum_w_nan || isnan(m_glob) || isnan(l_tot) || (l_tot == 0.0f);",
        "o0 = fmaf(w0, v0.x, o0); o1 = fmaf(w0, v0.y, o1); o2 = fmaf(w0, v0.z, o2); o3 = fmaf(w0, v0.w, o3);",
        "o0 = fmaf(w3, v3.x, o0); o1 = fmaf(w3, v3.y, o1); o2 = fmaf(w3, v3.z, o2); o3 = fmaf(w3, v3.w, o3);",
        "const uint32_t s = uint32_t(__builtin_ctzll(bits));",
        "const float a_bf = bf16_para_f32(f32_para_bf16_rne(o_val * inv_l));",
        "const float sig = 1.0f / (1.0f + expf(-g_raw));",
        "return f32_para_bf16_rne(a_bf * sig);",
    )
    for trecho in trechos_cg:
        assert trecho in c_cg, f"Ausente em combinar_gate: {trecho}"
        assert trecho in c_core, f"Ausente em qsa_curto_1pass_executar_core: {trecho}"


def _emular_prologo_emb_2048_q4(x_bf16: torch.Tensor, w_bf16: torch.Tensor) -> torch.Tensor:
    """Emula ramo `bid < L` (`D=2048`, 8 BF16 contíguos/thread `uint4` + `(s0+s1)+(s2+s3)`) de `draft_prologo_norm`."""
    L, D = x_bf16.shape
    assert D == OCULTO_QWEN4 == 2048
    w_f32 = 1.0 + w_bf16.float()
    out = torch.empty((L, D), dtype=torch.bfloat16)
    inv_d = torch.tensor(1.0 / float(D), dtype=torch.float32)
    eps = torch.tensor(1e-6, dtype=torch.float32)
    for tok in range(L):
        xf = x_bf16[tok].float()
        x_blk = xf.view(256, 4, 2)
        sq = torch.zeros(256, dtype=torch.float32)
        for j in range(4):
            v0 = x_blk[:, j, 0]
            v1 = x_blk[:, j, 1]
            sq = sq + v0 * v0
            sq = sq + v1 * v1
        lds_sq = _reduzir_soma_wave64_f32(sq)
        soma_sq = (lds_sq[0] + lds_sq[1]) + (lds_sq[2] + lds_sq[3])
        inv_rms = torch.rsqrt(soma_sq * inv_d + eps)
        out[tok] = (xf * inv_rms * w_f32).to(torch.bfloat16)
    return out


def _emular_prologo_hid_8192_q4(x_bf16: torch.Tensor, w_bf16: torch.Tensor) -> torch.Tensor:
    """Emula ramo `bid >= L` (`D=8192`, passo 256 em pares + soma linear `s0+s1+s2+s3`) de `draft_prologo_norm`."""
    L, D = x_bf16.shape
    assert D == HC_LARGURA_QWEN4 == 8192
    n_it = (D // 2) // 256
    w_f32 = 1.0 + w_bf16.float()
    out = torch.empty((L, D), dtype=torch.bfloat16)
    inv_d = torch.tensor(1.0 / float(D), dtype=torch.float32)
    eps = torch.tensor(1e-6, dtype=torch.float32)
    for tok in range(L):
        xf = x_bf16[tok].float()
        x_pares = xf.view(n_it, 256, 2)
        soma_sq = torch.zeros(256, dtype=torch.float32)
        for it in range(n_it):
            v0 = x_pares[it, :, 0]
            v1 = x_pares[it, :, 1]
            soma_sq = soma_sq + v0 * v0
            soma_sq = soma_sq + v1 * v1
        lds_sq = _reduzir_soma_wave64_f32(soma_sq)
        soma_tot = ((lds_sq[0] + lds_sq[1]) + lds_sq[2]) + lds_sq[3]
        inv_rms = torch.rsqrt(soma_tot * inv_d + eps)
        out[tok] = (xf * inv_rms * w_f32).to(torch.bfloat16)
    return out


def test_t6_qwen4_prologo_mtp3_fundido_0ulp_cpu() -> None:
    """Valida emuladores fiéis do prólogo MTP3 fundido (`D=2048` e `D=8192`) contra referência independente
    `torch.nn.functional.rms_norm` FP32 (`<= 1 ULP BF16`) e ancoragem estática literal no `.hip` comparando
    `kernel_q4_draft_prologo_norm_bf16` com `kernel_q4_embed_gemma_rmsnorm_bf16` e `kernel_q4_gemma_rmsnorm_bf16`.

    Nota: a prova 0-ULP bit-exata em GPU é validada em silício (`EXACT(512t)`).
    """
    gen = torch.Generator(device="cpu").manual_seed(50260)
    L = 4
    vocab = 64
    ids = torch.tensor([3, 17, 0, 63], dtype=torch.int64)
    emb = (torch.randn((vocab, OCULTO_QWEN4), generator=gen) * 0.2).to(torch.bfloat16)
    w_emb = (torch.randn((OCULTO_QWEN4,), generator=gen) * 0.05).to(torch.bfloat16)
    x_hid = (torch.randn((L, HC_LARGURA_QWEN4), generator=gen) * 0.2).to(torch.bfloat16)
    w_hid = (torch.randn((HC_LARGURA_QWEN4,), generator=gen) * 0.05).to(torch.bfloat16)

    # 1. Referência independente PyTorch FP32 (`torch.nn.functional.rms_norm`)
    e_ref = torch.nn.functional.rms_norm(
        emb[ids].float(), (OCULTO_QWEN4,), weight=(1.0 + w_emb.float()), eps=1e-6
    ).to(torch.bfloat16)
    h_ref = torch.nn.functional.rms_norm(
        x_hid.float(), (HC_LARGURA_QWEN4,), weight=(1.0 + w_hid.float()), eps=1e-6
    ).to(torch.bfloat16)

    # 2. Emuladores fiéis à ordem exata de cada ramo de `kernel_q4_draft_prologo_norm_bf16`
    e_fus = _emular_prologo_emb_2048_q4(emb[ids], w_emb)
    h_fus = _emular_prologo_hid_8192_q4(x_hid, w_hid)
    _assert_paridade_bf16_1ulp(e_fus, e_ref)
    _assert_paridade_bf16_1ulp(h_fus, h_ref)

    # 3. Ancoragem estática literal no `.hip`: `draft_prologo_norm` vs `embed_gemma_rmsnorm` e `gemma_rmsnorm`
    limpo = _remover_comentarios_cpp(CAMINHO_HIP_DECODE.read_text(encoding="utf-8"))
    c_pro = _extrair_corpo_funcao(limpo, "void kernel_q4_draft_prologo_norm_bf16(")
    c_emb = _extrair_corpo_funcao(limpo, "void kernel_q4_embed_gemma_rmsnorm_bf16(")
    c_rms = _extrair_corpo_funcao(limpo, "void kernel_q4_gemma_rmsnorm_bf16(")

    # Ramo `bid < L` espelha literalmente `kernel_q4_embed_gemma_rmsnorm_bf16` (`D=2048 = OCULTO_QWEN4`)
    for trecho in (
        "__builtin_trap();",
        "embed_bf16 + id * 2048u",
        "sq = fmaf(v0, v0, sq);",
        "sq = fmaf(v1, v1, sq);",
        "sq = reduzir_soma_wave64(sq);",
        "const float soma_sq = (lds_sq[0] + lds_sq[1]) + (lds_sq[2] + lds_sq[3]);",
        "const float inv_rms = rsqrtf(soma_sq * (1.0f / 2048.0f) + 1e-6f);",
    ):
        assert trecho in c_emb, f"Ausente em embed_gemma_rmsnorm: {trecho}"
        assert trecho in c_pro, f"Ausente em draft_prologo_norm (ramo emb): {trecho}"

    # Ramo `bid >= L` espelha literalmente `kernel_q4_gemma_rmsnorm_bf16` usando `HC_LARGURA_QWEN4` (`8192`)
    assert f"constexpr uint32_t D_HC = {HC_LARGURA_QWEN4}u;" in c_pro
    assert "for (uint32_t idx = tid; idx < PARES_HC; idx += 256u)" in c_pro
    assert "for (uint32_t idx = tid; idx < pares; idx += 256u)" in c_rms
    for trecho in (
        "soma_sq = fmaf(v0, v0, soma_sq);",
        "soma_sq = fmaf(v1, v1, soma_sq);",
        "soma_sq = reduzir_soma_wave64(soma_sq);",
        "f32_para_bf16_rne(v0 * inv_rms * w0)",
        "f32_para_bf16_rne(v1 * inv_rms * w1)",
    ):
        assert trecho in c_rms, f"Ausente em gemma_rmsnorm: {trecho}"
        assert trecho in c_pro, f"Ausente em draft_prologo_norm (ramo hidden): {trecho}"
    assert "(lds_s[0] + lds_s[1] + lds_s[2] + lds_s[3])" in c_rms
    assert "(lds_sq[0] + lds_sq[1] + lds_sq[2] + lds_sq[3])" in c_pro


# =================================================================================================
# 3. Flags opt-out fail-loud, restrição crítica `B <= 2` e composição `T5b + T6` no `MotorQwen4MI300`
# =================================================================================================


@pytest.mark.parametrize("nome_env", ["QWEN4_QSA_CURTO_1PASS", "QWEN4_MTP_PROLOGO_FUNDIDO"])
def test_t6_qwen4_flags_optout_fail_loud(nome_env: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida padrão `True`, opt-out booleano e falha fail-loud (`ValueError`) nas flags `T6-Qwen4`."""
    monkeypatch.delenv(nome_env, raising=False)
    assert _interpretar_flag_bool_qwen4(nome_env, padrao=True) is True
    for val_false in ("0", "false", "nao", "não", "no", "off"):
        monkeypatch.setenv(nome_env, val_false)
        assert _interpretar_flag_bool_qwen4(nome_env, padrao=True) is False
    for val_true in ("1", "true", "sim", "yes", "on"):
        monkeypatch.setenv(nome_env, val_true)
        assert _interpretar_flag_bool_qwen4(nome_env, padrao=True) is True
    for val_inv in ("2", "talvez", "auto"):
        monkeypatch.setenv(nome_env, val_inv)
        with pytest.raises(ValueError, match=nome_env):
            _interpretar_flag_bool_qwen4(nome_env, padrao=True)


def test_t6_qwen4_despacho_qsa_curto_1pass_restricao_b_le_2(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida despacho QSA 1-pass SOMENTE em `B <= 2` (`B=1`, `B=2`), mantendo Split-KV em `B=3/4/8`."""
    stub = _criar_lib_stub_v17(abi=17)
    m = MotorQwen4MI300.__new__(MotorQwen4MI300)
    m.torch = torch
    m._lib_dec = stub
    m._usar_gemm_skinny = False
    m._usar_gemm_duplo_zero_rocblas = False
    m._qsa_curto_1pass = False
    m._g_stride_qsa = 512
    m._pag_stride_lote = 64

    p = "model.layers.3.self_attn"
    m.pesos_gpu = {
        f"{p}.qkv_proj.weight": torch.zeros((9216, OCULTO_QWEN4), dtype=torch.bfloat16),
        f"{p}.indexer.index_qk_proj.weight": torch.zeros((256, OCULTO_QWEN4), dtype=torch.bfloat16),
        f"{p}.q_norm.weight": torch.zeros((256,), dtype=torch.bfloat16),
        f"{p}.k_norm.weight": torch.zeros((256,), dtype=torch.bfloat16),
        f"{p}.indexer.q_layernorm.weight": torch.zeros((128,), dtype=torch.bfloat16),
        f"{p}.indexer.k_layernorm.weight": torch.zeros((128,), dtype=torch.bfloat16),
        f"{p}.o_proj.weight": torch.zeros((OCULTO_QWEN4, 4096), dtype=torch.bfloat16),
    }
    m.estados_gpu = {
        f"{p}.k_cache": torch.zeros((32, 2, 256), dtype=torch.bfloat16),
        f"{p}.v_cache": torch.zeros((32, 2, 256), dtype=torch.bfloat16),
        f"{p}.raw_key_cache": torch.zeros((32, 128), dtype=torch.bfloat16),
        f"{p}.compressed_key_cache": torch.zeros((8, 128), dtype=torch.bfloat16),
    }
    m._cos_cache = torch.zeros((1024, 128), dtype=torch.bfloat16)
    m._sin_cache = torch.zeros((1024, 128), dtype=torch.bfloat16)
    m._buf_paginas_gpu = torch.zeros((64,), dtype=torch.int64)
    m._buf_paginas_lote_gpu = torch.zeros((8, 64), dtype=torch.int64)
    m._buf_mrope_delta_lote_gpu = torch.zeros((8,), dtype=torch.int32)
    m._buf_qsa_q_rope = torch.zeros((32, 16, 256), dtype=torch.bfloat16)
    m._buf_qsa_iq_rope = torch.zeros((32, 128), dtype=torch.bfloat16)
    m._buf_qsa_scores = torch.zeros((32, 512), dtype=torch.float32)
    m._buf_qsa_top_g = torch.zeros((32, 512), dtype=torch.int64)
    m._buf_qsa_tmp_o = torch.zeros((32, 16, 16, 256), dtype=torch.float32)
    m._buf_qsa_tmp_ml = torch.zeros((32, 16, 16, 2), dtype=torch.float32)
    m._buf_qsa_gated = torch.zeros((32, 4096), dtype=torch.bfloat16)
    m._executar_out_proj_hc_injetar_q4 = lambda *_a, **_kw: None  # type: ignore[method-assign]

    pos_b1 = torch.tensor([64], dtype=torch.int32)
    pos_lote = torch.tensor([64, 128, 192, 256, 32, 48, 80, 96], dtype=torch.int32)
    mixed_32 = torch.zeros((32, OCULTO_QWEN4), dtype=torch.bfloat16)
    x_hc = torch.zeros((32, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    raw_inj = torch.zeros((32, HC_RAMOS), dtype=torch.bfloat16)

    monkeypatch.delenv("QWEN4_QSA_CURTO_1PASS", raising=False)

    # Padrão K1: Split-KV denso MFMA ativo por padrão (`QWEN4_QSA_CURTO_1PASS=0` / omitido);
    # opt-in `QWEN4_QSA_CURTO_1PASS=1` reativa 1-pass somente em `eh_longo=False` e `B <= 2`.
    assert m._usar_qsa_curto_1pass_ativo(eh_longo=False, batch_lote=1) is False
    assert m._usar_qsa_curto_1pass_ativo(eh_longo=False, batch_lote=2) is False
    monkeypatch.setenv("QWEN4_QSA_CURTO_1PASS", "1")
    assert m._usar_qsa_curto_1pass_ativo(eh_longo=False, batch_lote=1) is True
    assert m._usar_qsa_curto_1pass_ativo(eh_longo=False, batch_lote=2) is True
    assert m._usar_qsa_curto_1pass_ativo(eh_longo=False, batch_lote=3) is False
    assert m._usar_qsa_curto_1pass_ativo(eh_longo=False, batch_lote=4) is False
    assert m._usar_qsa_curto_1pass_ativo(eh_longo=False, batch_lote=8) is False
    assert m._usar_qsa_curto_1pass_ativo(eh_longo=True, batch_lote=1) is False
    assert m._usar_qsa_curto_1pass_ativo(eh_longo=True, batch_lote=2) is False

    # 1. B=1 regime denso (`eh_longo=False`, `pos <= 2048`) -> 1-pass!
    m._aplicar_qsa_decode_rapido(
        mixed_32[:4],
        prefixo_camada=p,
        pos_ptr_gpu=pos_b1,
        rope_deslocamento=0,
        L=4,
        eh_longo=False,
        stream=0,
    )
    assert len(stub.mk_q4_qsa_atencao_decode_curto_1pass_bf16.chamadas) == 1
    assert len(stub.mk_q4_qsa_atencao_decode_splitkv_bf16.chamadas) == 0

    # 2. B=1 regime esparso (`eh_longo=True`) -> preserva Split-KV esparso!
    m._aplicar_qsa_decode_rapido(
        mixed_32[:4],
        prefixo_camada=p,
        pos_ptr_gpu=pos_b1,
        rope_deslocamento=0,
        L=4,
        eh_longo=True,
        stream=0,
    )
    assert len(stub.mk_q4_qsa_atencao_decode_curto_1pass_bf16.chamadas) == 1
    assert len(stub.mk_q4_qsa_atencao_decode_splitkv_bf16.chamadas) == 1

    # 3. Lote B=2 T=4 regime denso (`B <= 2`, `eh_longo=False`, `pos <= 2048`) -> `mk_q4_qsa_batched_curto_1pass_bf16`!
    m._aplicar_qsa_lote_rapido(
        mixed_32[:8],
        x_hc[:8],
        raw_inj[:8],
        prefixo_camada=p,
        pos_ptr_gpu=pos_lote[:2],
        rope_deslocamento=0,
        B=2,
        T=4,
        eh_longo=False,
        stream=0,
    )
    assert len(stub.mk_q4_qsa_batched_curto_1pass_bf16.chamadas) == 1
    assert len(stub.mk_q4_qsa_batched_bf16.chamadas) == 0

    # 4. Lote B=2 T=4 regime esparso (`eh_longo=True`) -> Split-KV esparso!
    m._aplicar_qsa_lote_rapido(
        mixed_32[:8],
        x_hc[:8],
        raw_inj[:8],
        prefixo_camada=p,
        pos_ptr_gpu=pos_lote[:2],
        rope_deslocamento=0,
        B=2,
        T=4,
        eh_longo=True,
        stream=0,
    )
    assert len(stub.mk_q4_qsa_batched_curto_1pass_bf16.chamadas) == 1
    assert len(stub.mk_q4_qsa_batched_bf16.chamadas) == 1

    # 5. Restrição crítica: B=3, B=4 e B=8 curtos -> Split-KV `mk_q4_qsa_batched_bf16` (0% regressão em B>=3)!
    for b_grande in (3, 4, 8):
        L_g = b_grande * 4
        m._aplicar_qsa_lote_rapido(
            mixed_32[:L_g],
            x_hc[:L_g],
            raw_inj[:L_g],
            prefixo_camada=p,
            pos_ptr_gpu=pos_lote[:b_grande],
            rope_deslocamento=0,
            B=b_grande,
            T=4,
            eh_longo=False,
            stream=0,
        )
    assert len(stub.mk_q4_qsa_batched_curto_1pass_bf16.chamadas) == 1  # não incrementou para B=3/4/8!
    assert len(stub.mk_q4_qsa_batched_bf16.chamadas) == 4

    # 6. Opt-out `QWEN4_QSA_CURTO_1PASS=0` -> restaura Split-KV em B=1 e B=2!
    monkeypatch.setenv("QWEN4_QSA_CURTO_1PASS", "0")
    assert m._usar_qsa_curto_1pass_ativo(eh_longo=False, batch_lote=1) is False
    assert m._usar_qsa_curto_1pass_ativo(eh_longo=False, batch_lote=2) is False
    m._aplicar_qsa_decode_rapido(
        mixed_32[:4],
        prefixo_camada=p,
        pos_ptr_gpu=pos_b1,
        rope_deslocamento=0,
        L=4,
        eh_longo=False,
        stream=0,
    )
    m._aplicar_qsa_lote_rapido(
        mixed_32[:8],
        x_hc[:8],
        raw_inj[:8],
        prefixo_camada=p,
        pos_ptr_gpu=pos_lote[:2],
        rope_deslocamento=0,
        B=2,
        T=4,
        eh_longo=False,
        stream=0,
    )
    assert len(stub.mk_q4_qsa_atencao_decode_splitkv_bf16.chamadas) == 2
    assert len(stub.mk_q4_qsa_batched_bf16.chamadas) == 5


def test_t6_qwen4_despacho_prologo_mtp3_fundido_composto_com_t5b(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida despacho de `mk_q4_draft_prologo_norm_bf16` composto com `T5b` (`mk_q4_gemm_skinny_bf16`) e opt-out."""
    stub = _criar_lib_stub_v17(abi=17)
    m = MotorQwen4MI300.__new__(MotorQwen4MI300)
    m.torch = torch
    m._lib_dec = stub
    m._mtp_prologo_fundido = True
    m._usar_gemm_duplo_zero_rocblas = True
    m._buf_draft_en = torch.zeros((4, OCULTO_QWEN4), dtype=torch.bfloat16)
    m._buf_draft_hn = torch.zeros((4, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    m._buf_draft_efc = torch.zeros((4, OCULTO_QWEN4), dtype=torch.bfloat16)
    m._buf_draft_hfc = torch.zeros((16, OCULTO_QWEN4), dtype=torch.bfloat16)
    m._buf_draft_xd = torch.zeros((4, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    m._buf_draft_en_lote = torch.zeros((8, OCULTO_QWEN4), dtype=torch.bfloat16)
    m._buf_draft_hn_lote = torch.zeros((8, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    m._buf_draft_efc_lote = torch.zeros((8, OCULTO_QWEN4), dtype=torch.bfloat16)
    m._buf_draft_hfc_lote = torch.zeros((32, OCULTO_QWEN4), dtype=torch.bfloat16)
    m._buf_draft_xd_lote = torch.zeros((8, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    m._buf_mrope_delta_gpu = torch.zeros((1,), dtype=torch.int32)
    m.pesos_gpu = {
        "model.embed_tokens.weight": torch.zeros((16, OCULTO_QWEN4), dtype=torch.bfloat16),
        "draft::mtp.pre_fc_norm_embedding.weight": torch.zeros((OCULTO_QWEN4,), dtype=torch.bfloat16),
        "draft::mtp.fc_embedding.weight": torch.zeros((OCULTO_QWEN4, OCULTO_QWEN4), dtype=torch.bfloat16),
        "draft::mtp.pre_fc_norm_hidden.weight": torch.zeros((HC_LARGURA_QWEN4,), dtype=torch.bfloat16),
        "draft::mtp.fc_hidden.weight": torch.zeros((OCULTO_QWEN4, OCULTO_QWEN4), dtype=torch.bfloat16),
    }
    for sub in ("attn_hyper_connection", "mlp_hyper_connection"):
        base = f"draft::model.layers.0.{sub}"
        for k in ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight", "block_inject_weight.weight"):
            m.pesos_gpu[f"{base}.{k}"] = torch.zeros((4,), dtype=torch.bfloat16)
    for k in ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight"):
        m.pesos_gpu[f"draft::model.hyper_connection_mixer.{k}"] = torch.zeros((4,), dtype=torch.bfloat16)

    m._hc_misturar_decode_rapido = lambda *_a, **_kw: (
        torch.zeros((4, OCULTO_QWEN4), dtype=torch.bfloat16),
        torch.zeros((4, 4), dtype=torch.bfloat16),
    )  # type: ignore[method-assign]
    m._aplicar_qsa_decode_rapido = lambda *_a, **_kw: None  # type: ignore[method-assign]
    m._aplicar_qsa_lote_rapido = lambda *_a, **_kw: None  # type: ignore[method-assign]
    m._aplicar_moe_e_injetar_decode_rapido = lambda *_a, **_kw: None  # type: ignore[method-assign]

    x_hid = torch.zeros((4, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    ids = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
    pos = torch.tensor([10], dtype=torch.int32)

    monkeypatch.delenv("QWEN4_MTP_PROLOGO_FUNDIDO", raising=False)
    m._executar_camada_draft_decode_rapido(x_hid, ids, pos_ptr_gpu=pos, L=4, eh_longo=False, stream=0)
    assert len(stub.mk_q4_draft_prologo_norm_bf16.chamadas) == 1
    assert len(stub.mk_q4_embed_gemma_rmsnorm_bf16.chamadas) == 0
    assert len(stub.mk_q4_gemma_rmsnorm_bf16.chamadas) == 0
    # T5b preservado em conjunto com T6: `fc_embedding` e `fc_hidden` via `mk_q4_gemm_skinny_bf16` (0 rocBLAS)!
    assert len(stub.mk_q4_gemm_skinny_bf16.chamadas) == 2
    assert len(stub.mk_q4_draft_somar_h_e_bf16.chamadas) == 1

    # Lote B=2 T=2 (L=4) com prólogo fundido + T5b ativos
    pos_lote = torch.tensor([10, 20], dtype=torch.int32)
    m._executar_camada_draft_lote_rapido(x_hid, ids, pos_ptr_gpu=pos_lote, B=2, T=2, eh_longo=False, stream=0)
    assert len(stub.mk_q4_draft_prologo_norm_bf16.chamadas) == 2
    assert len(stub.mk_q4_gemm_skinny_bf16.chamadas) == 4

    # Opt-out do prólogo fundido mantém T5b e restaura os 2 launches legados de norma
    monkeypatch.setenv("QWEN4_MTP_PROLOGO_FUNDIDO", "0")
    m._executar_camada_draft_decode_rapido(x_hid, ids, pos_ptr_gpu=pos, L=4, eh_longo=False, stream=0)
    assert len(stub.mk_q4_draft_prologo_norm_bf16.chamadas) == 2
    assert len(stub.mk_q4_embed_gemma_rmsnorm_bf16.chamadas) == 1
    assert len(stub.mk_q4_gemma_rmsnorm_bf16.chamadas) == 1
    assert len(stub.mk_q4_gemm_skinny_bf16.chamadas) == 6
    assert len(stub.mk_q4_draft_somar_h_e_bf16.chamadas) == 3
