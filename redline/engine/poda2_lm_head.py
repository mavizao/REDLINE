"""Tabelas INT8 da cabeça podada (`lm_head`) do Flash-Next, geradas na GPU durante a carga.

`gerar` devolve os pesos INT8 empacotados, a escala e a cota de erro de cada linha. Com a cota, o kernel descarta os
blocos que não podem conter o maior logit e calcula só os outros em BF16, com o mesmo resultado da cabeça inteira.

@package redline.engine.poda2_lm_head
"""

VOCAB, HIDDEN, TILE = 248320, 2560, 16
JANELAS = HIDDEN // 128  # 20 janelas K128
D_ADICOES = 2562
EPS = 2.0 ** -23
GAMMA = (1.0 + EPS) ** D_ADICOES - 1.0
FOLGA_COTA = 1.0 + 2.0 ** -20
PISO_COTA = 2.0 ** -100
def _f32_acima(t, x64):
    """float64 -> float32 arredondado para cima (>= x64), elemento a elemento."""
    f = x64.to(t.float32)
    baixo = f.to(t.float64) < x64
    return t.where(baixo, t.nextafter(f, t.full_like(f, float('inf'))), f)


def empacotar(t, q):
    """q int8 [V, K] (linha = coluna do vocabulário) -> bytes no layout do core:
    off = ((tile·20 + janela)·2 + h)·1024 + lane·16 + cad·8 + e, coluna = 16·tile + lane%16,
    k = 128·janela + 64·cad + 32·h + 8·(lane/16) + e. Uma instrução de wave (tile, janela, h) lê 1 KB contíguo."""
    v, k = q.shape
    x = q.reshape(v // 16, 16, JANELAS, 2, 2, 4, 8)  # [tile, lane%16, janela, cad, h, g, e]
    x = x.permute(0, 2, 4, 5, 1, 3, 6)  # [tile, janela, h, g, lane%16, cad, e] -> lane = 16g + lane%16
    return x.contiguous().reshape(-1).view(t.uint8)


def gerar(t, W, *, bloco=8192):
    """lm_head BF16 [V, K] -> {q8 empacotado (uint8), escala f32 [V], cota f32 [V]} em float64 (CPU ou GPU)."""
    if tuple(W.shape) != (VOCAB, HIDDEN) or W.dtype != t.bfloat16:
        raise ValueError('CABECA-PODA: lm_head is not 248320 x 2560 BF16')
    q8 = t.empty((VOCAB, HIDDEN), dtype=t.int8, device=W.device)
    esc = t.empty(VOCAB, dtype=t.float32, device=W.device)
    cota = t.empty(VOCAB, dtype=t.float32, device=W.device)
    for i in range(0, VOCAB, bloco):
        w = W[i:i + bloco].to(t.float64)
        if not bool(t.isfinite(w).all()):
            raise ValueError('CABECA-PODA: lm_head has a non-finite value')
        s = (w.abs().amax(dim=1) / 127.0).to(t.float32)  # escala FP32 (qualquer valor serve: a cota mede o erro real)
        s64 = s.to(t.float64)
        q = t.where(s64[:, None] > 0, (w / s64.clamp_min(1e-300)[:, None]).round().clamp(-127, 127), t.zeros_like(w))
        e = (w - s64[:, None] * q).norm(dim=1)  # s·q exato em float64 (FP32 × int8)
        nw, nq = w.norm(dim=1), q.norm(dim=1)
        c = (e + GAMMA * (nw + s64 * nq)) * FOLGA_COTA * (1 + 1e-9) + PISO_COTA  # 1e-9: erro do float64
        q8[i:i + bloco] = q.to(t.int8)
        esc[i:i + bloco] = s
        cota[i:i + bloco] = _f32_acima(t, c)
    return {'lm_head.poda.q8': empacotar(t, q8), 'lm_head.poda.escala': esc, 'lm_head.poda.cota': cota}
