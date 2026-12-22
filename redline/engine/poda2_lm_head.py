"""CABECA-PODA (P2 §158 #1, §163): argmax exato da cabeça do draft lendo uma cópia int8 da lm_head.

Owner da cópia int8 (geração offline a partir do `lm_head.weight` BF16), do layout empacotado que o core lê
(native/<alvo>/saida_composta.h) e da emulação CPU usada na prova de ids iguais.

Conta (por linha r do mixer final do draft, h = x[r], coluna j do vocabulário):
  L_j   = acumulador FP32 da cabeça atual (cadeia MFMA BF16 LSU2), publicado como BF16 RNE e comparado pela chave
          u6_chave/u6_melhor (NaN vence, -0 == +0, desempate menor id);
  Â_j   = s_j · Ã_j, com Ã_j = acumulador FP32 (MFMA BF16) de Σ_k q_jk h_k, q_j = int8 da linha j (exato em BF16);
  B_j   = cota rigorosa de |L_j − Â_j|:
          |L_j − E_j|          ≤ γ‖w_j‖‖h‖          (E_j = Σ w h exato; produtos BF16×BF16 exatos em FP32)
          |E_j − s_j Σ q h|    ≤ ‖w_j − s_j q_j‖‖h‖ (Cauchy–Schwarz)
          |s_j Σ q h − s_j Ã_j| ≤ γ s_j‖q_j‖‖h‖
          |s_j Ã_j − Â_j|      ≤ 2^-23 |Â_j|/(1 − 2^-23)
          com γ = (1+2^-23)^d − 1, d = 2 562 adições no pior caminho de qualquer termo (K = 2 560 termos, + soma
          acc0+acc1, qualquer árvore interna da MFMA; 2^-23 cobre RNE e truncamento), mais as perdas de subnormal
          (≤ 2^-126 por operação) absorvidas por 2^-100.
  A cota por linha `cota_j = (‖w_j − s_j q_j‖ + γ(‖w_j‖ + s_j‖q_j‖)) · (1 + 2^-20)` vem daqui em float64 e é
  arredondada para cima em FP32. No device: N ≥ ‖h‖ (N = sqrt(Σh² + 2^-100)·(1 + 2^-10)) e
  B_j = (cota_j·N + 2^-20|Â_j| + 2^-100)·(1 + 2^-16), que cobre também os arredondamentos das próprias contas
  da cota e de Â ± B (ver `ARGUMENTO`).
Corte: com Lmax = max_j (Â_j − B_j) (limite inferior verdadeiro do maior L), a coluna j só pode vencer se
rne(L_j) ≥ rne(Lmax); como rne é monótono e rne(L_j) ≤ rne(Â_j + B_j), o tile de 16 colunas sai só se
rne(max_j∈tile (Â_j + B_j)) < rne(Lmax) estritamente (a chave BF16 inclui os empates, que desempatam pelo id).
Os tiles restantes são refeitos com a MESMA cadeia BF16 da cabeça atual e o argmax sai deles: id idêntico por
construção. h não finito, ‖h‖ > 2^60 ou NaN em qualquer conta: N = +inf, todos os tiles ficam (mais lento, mesmo id).

CDNA3 (`gfx942`): L_j usa a cadeia BF16 da cabeça (MFMA 16x16x16/K32 com acumulador F32 de +0) e publicação
RNE (`gdn_rne`), preservando o erro relativo <= 2^-23 por adição (pior caminho <= d = 2 562) de modo que a mesma
cota (e a mesma cópia int8 offline) mantém o argmax bit-exato com empates preservados na lista.
Frames padrão da prova CPU: lm_head dos frames R35 em dados/frames-r35 (runtime.saidas).

@package megakernel.runtime
@llmdoc Poda da cabeça (cópia int8, cotas por tile, prova CPU sobre frames reais); FRAMES_PADRAO lê
    saidas.dados('frames-r35')/workers.
"""
import json
from pathlib import Path

saidas = None

VOCAB, HIDDEN, TILE = 248320, 2560, 16
TILES = VOCAB // TILE  # 15 520
JANELAS = HIDDEN // 128  # 20 janelas K128
BYTES_TILE = TILE * HIDDEN  # 40 960 B int8 por tile (layout empacotado)
D_ADICOES = 2562
EPS = 2.0 ** -23
GAMMA = (1.0 + EPS) ** D_ADICOES - 1.0
FOLGA_COTA = 1.0 + 2.0 ** -20
LIMITE_NORMA = 2.0 ** 60
PISO_COTA = 2.0 ** -100
NOMES = ('lm_head.poda.q8', 'lm_head.poda.escala', 'lm_head.poda.cota')
FORMAS = {'lm_head.poda.q8': ((VOCAB * HIDDEN,), 'fp8'), 'lm_head.poda.escala': ((VOCAB,), 'f32'),
          'lm_head.poda.cota': ((VOCAB,), 'f32')}
LINHAS_AMOSTRA = tuple(sorted({
    0, 1, 15, 16, 17, 127, 1024, 8191,
    VOCAB // 4, VOCAB // 2 - 1, VOCAB // 2, 3 * VOCAB // 4,
    VOCAB - 1024, VOCAB - 17, VOCAB - 2, VOCAB - 1,
}))
VERSAO = 'cabeca-poda-v1'
ARGUMENTO = __doc__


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


def desempacotar(t, b):
    x = b.view(t.int8).reshape(TILES, JANELAS, 2, 4, 16, 2, 8)
    return x.permute(0, 4, 1, 5, 2, 3, 6).contiguous().reshape(VOCAB, HIDDEN)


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


# ------------------------------------------------------------------ arquivo offline (cópia int8 no disco)
def _resolver_raiz_arquivo_padrao() -> Path:
    """Resolve o diretório raiz padrão da cópia INT8 `CABECA-PODA` via `REDLINE_PODA2_DIR` ou `REDLINE_MODELS_DIR`.

    @return `Path` para armazenamento/leitura offline de `poda.safetensors`.
    @llmdoc Evita caminhos legados fixos de container, priorizando `REDLINE_PODA2_DIR` e `<REDLINE_MODELS_DIR>/poda2`.
    """
    import os
    env_poda = os.environ.get('REDLINE_PODA2_DIR', '').strip()
    if env_poda:
        return Path(env_poda)
    env_models = os.environ.get('REDLINE_MODELS_DIR', '').strip()
    if env_models:
        return Path(env_models) / 'poda2'
    return Path('/srv/redline/models/poda2')


RAIZ_ARQUIVO = _resolver_raiz_arquivo_padrao()


def caminho(tag_modelo='qwen38-flash-next'):
    """Diretório da cópia int8/podada3 para a tag do modelo (sem SHA como portão)."""
    return _resolver_raiz_arquivo_padrao() / ('%s-%s' % (VERSAO, tag_modelo))


def gravar(t, W, destino=None, *, tag_modelo='qwen38-flash-next'):
    """Gera e grava `poda.safetensors` + `manifesto.json` (metadados de forma/dtype/versão, sem portão SHA)."""
    from safetensors.torch import save_file
    destino = Path(destino) if destino else caminho(tag_modelo)
    destino.mkdir(parents=True, exist_ok=True)
    out = gerar(t, W)
    cpu = {n: v.cpu().contiguous() for n, v in out.items()}
    save_file(cpu, str(destino / 'poda.safetensors'))
    man = dict(versao=VERSAO, tag_modelo=tag_modelo, vocab=VOCAB, hidden=HIDDEN,
               gamma=GAMMA, d_adicoes=D_ADICOES,
               tensores={n: dict(forma=list(v.shape), dtype=str(v.dtype))
                         for n, v in cpu.items()})
    (destino / 'manifesto.json').write_text(json.dumps(man, indent=1, sort_keys=True))
    return destino, man


def _dtype_esperado(t, tag):
    """Mapeia o rótulo de `FORMAS` para o dtype PyTorch canônico (`fp8 -> uint8`, `f32 -> float32`).

    @param t: módulo torch
    @param tag: rótulo de dtype em FORMAS
    @return: torch.dtype esperado
    @throws ValueError: rótulo desconhecido
    @llmdoc Fonte única de conferência de dtype para carregar e carregar_residente.
    """
    if tag == 'fp8':
        return t.uint8
    if tag == 'f32':
        return t.float32
    raise ValueError('CABECA-PODA: unknown dtype in FORMAS: %r' % (tag,))


def _extrair_linha_q8(t, q8_empacotado, linha):
    """Desempacota somente a linha `linha` [0, VOCAB) de `lm_head.poda.q8` sem materializar toda a matriz.

    @param t: módulo torch
    @param q8_empacotado: tensor uint8 [VOCAB * HIDDEN] no layout empacotado do core
    @param linha: índice da linha no vocabulário
    @return: tensor int8 [HIDDEN] da linha solicitada
    @llmdoc Inverso por tile de `empacotar`, usado na checagem amostral de `carregar_residente`.
    """
    tile = linha // TILE
    col = linha % TILE
    bloco = q8_empacotado[tile * BYTES_TILE:(tile + 1) * BYTES_TILE].view(t.int8)
    bloco = bloco.reshape(JANELAS, 2, 4, TILE, 2, 8)
    return bloco[:, :, :, col, :, :].permute(0, 3, 1, 2, 4).contiguous().reshape(HIDDEN)


def validar_amostra_residente(t, W, poda, *, linhas=None):
    """Confere diretamente `s_j`, `q_j` e `cota_j` contra o `W` residente em linhas fixas amostradas (sem digest).

    @param t: módulo torch
    @param W: tensor lm_head residente [VOCAB, HIDDEN] BF16
    @param poda: dict com os tensores carregados (`q8` uint8, `escala` float32, `cota` float32)
    @param linhas: sequência de índices de linha em [0, VOCAB) a conferir (None = LINHAS_AMOSTRA)
    @return: None
    @throws ValueError: se dtype, forma, quantização ou cota rigorosa divergirem do `W` vivo
    @llmdoc Fail-loud antes da transferência H2D caso `poda.safetensors` pertença a outro peso ou esteja corrompido.
    """
    idx = [int(j) for j in (LINHAS_AMOSTRA if linhas is None else linhas)]
    if not idx or any(not 0 <= j < VOCAB for j in idx):
        raise ValueError('CABECA-PODA: invalid sample rows')
    for n in NOMES:
        forma_canonica, tag_dtype = FORMAS[n]
        dtype_canonico = _dtype_esperado(t, tag_dtype)
        v = poda[n]
        if tuple(v.shape) != forma_canonica or v.dtype != dtype_canonico:
            raise ValueError('CABECA-PODA: tensor %s incompatible (%s, %s) != (%s, %s)'
                             % (n, tuple(v.shape), v.dtype, forma_canonica, dtype_canonico))
    idx_t = t.tensor(idx, dtype=t.long)
    w = W[idx_t.to(W.device)].detach().cpu().to(t.float64)
    if not bool(t.isfinite(w).all()):
        raise ValueError('CABECA-PODA: resident lm_head has a non-finite value in the sample')
    q_lido = t.stack([_extrair_linha_q8(t, poda['lm_head.poda.q8'].cpu(), j) for j in idx], dim=0)
    s_lido = poda['lm_head.poda.escala'].cpu()[idx_t]
    cota_lido = poda['lm_head.poda.cota'].cpu()[idx_t]
    if not bool(t.isfinite(s_lido).all()) or not bool(t.isfinite(cota_lido).all()):
        raise ValueError('CABECA-PODA: non-finite scale or bound in the sample')
    if not bool((s_lido >= 0).all()) or not bool((cota_lido >= 0).all()):
        raise ValueError('CABECA-PODA: negative scale or bound in the sample')
    s_ref = (w.abs().amax(dim=1) / 127.0).to(t.float32)
    s64 = s_ref.to(t.float64)
    q_ref = t.where(s64[:, None] > 0, (w / s64.clamp_min(1e-300)[:, None]).round().clamp(-127, 127),
                    t.zeros_like(w)).to(t.int8)
    if not bool(t.equal(s_lido, s_ref)):
        raise ValueError('CABECA-PODA: poda.safetensors scale differs from the resident lm_head in the sample')
    if not bool(t.equal(q_lido, q_ref)):
        raise ValueError('CABECA-PODA: poda.safetensors q8 differs from the resident lm_head in the sample')
    q64 = q_lido.to(t.float64)
    erro = (w - s64[:, None] * q64).norm(dim=1)
    nw, nq = w.norm(dim=1), q64.norm(dim=1)
    c_min = (erro + GAMMA * (nw + s64 * nq)) * FOLGA_COTA + PISO_COTA
    c_ref = _f32_acima(t, (erro + GAMMA * (nw + s64 * nq)) * FOLGA_COTA * (1 + 1e-9) + PISO_COTA)
    c64 = cota_lido.to(t.float64)
    if not bool((erro <= c64).all()) or not bool((c64 >= c_min).all()):
        raise ValueError('CABECA-PODA: poda.safetensors bound is below the strict limit for the resident lm_head')
    if not bool((c64 <= c_ref.to(t.float64) * 1.001 + PISO_COTA * 2.0).all()):
        raise ValueError('CABECA-PODA: poda.safetensors bound is incompatible with the resident lm_head')


def carregar(t, tag_modelo='qwen38-flash-next', *, diretorio=None):
    """Lê a cópia gravada (sem portão de digest); valida existência, versão, formas e dtypes contra `FORMAS`.

    @param t: módulo torch
    @param tag_modelo: identificador do modelo para o diretório padrão
    @param diretorio: caminho explícito opcional contendo `manifesto.json` e `poda.safetensors`
    @return: dict com os três tensores da poda em CPU
    @throws ValueError: versão, forma ou dtype incompatível com `FORMAS`
    @llmdoc Valida `q8 -> uint8`, `escala -> float32` e `cota -> float32` contra `FORMAS` e o manifesto.
    """
    from safetensors import safe_open
    d = Path(diretorio) if diretorio is not None else caminho(tag_modelo)
    man = json.loads((d / 'manifesto.json').read_text())
    if man.get('versao') != VERSAO or man.get('vocab') != VOCAB or man.get('hidden') != HIDDEN:
        raise ValueError('CABECA-PODA: int8 copy incompatible with (versao=%s, V=%d, H=%d): %s' % (VERSAO, VOCAB, HIDDEN, d))
    out = {}
    with safe_open(str(d / 'poda.safetensors'), framework='pt', device='cpu') as f:
        for n in NOMES:
            v = f.get_tensor(n)
            forma_canonica, tag_dtype = FORMAS[n]
            dtype_canonico = _dtype_esperado(t, tag_dtype)
            meta_t = man.get('tensores', {}).get(n)
            if not isinstance(meta_t, dict) or meta_t.get('forma') != list(forma_canonica):
                raise ValueError('CABECA-PODA: manifest has an invalid shape for %s: %r != %r'
                                 % (n, None if not isinstance(meta_t, dict) else meta_t.get('forma'), list(forma_canonica)))
            if 'dtype' in meta_t and meta_t['dtype'] != str(dtype_canonico):
                raise ValueError('CABECA-PODA: manifest has an invalid dtype for %s: %r != %s'
                                 % (n, meta_t['dtype'], dtype_canonico))
            if tuple(v.shape) != forma_canonica:
                raise ValueError('CABECA-PODA: tensor %s has shape %s != %s' % (n, list(v.shape), list(forma_canonica)))
            if v.dtype != dtype_canonico:
                raise ValueError('CABECA-PODA: tensor %s has dtype %s != %s' % (n, v.dtype, dtype_canonico))
            out[n] = v
    return out


def validar_residente_completo(t, W, poda, *, bloco=8192):
    """Confere 100% das `VOCAB` linhas de `s_j`, `q_j` e `cota_j` contra o `W` residente por blocos (zero digest/SHA).

    @param t: módulo torch
    @param W: tensor lm_head residente [VOCAB, HIDDEN] BF16 (CPU ou GPU)
    @param poda: dict com os tensores carregados (`q8` uint8, `escala` float32, `cota` float32) no dispositivo de `W` ou CPU
    @param bloco: número de linhas por bloco de validação (múltiplo de `TILE = 16`, padrão `8192`)
    @return: None
    @throws ValueError: se qualquer linha em `[0, VOCAB)` divergir em escala, quantização `q8` ou cota rigorosa `0-ULP`
    @llmdoc Valida integralmente todas as 248.320 linhas em blocos alinhados a tiles sem portão SHA e sem materializar
            toda a matriz `float64` de uma só vez.
    """
    if bloco <= 0 or (bloco % TILE) != 0:
        raise ValueError('CABECA-PODA: validation block must be a positive multiple of %d' % TILE)
    for n in NOMES:
        forma_canonica, tag_dtype = FORMAS[n]
        dtype_canonico = _dtype_esperado(t, tag_dtype)
        v = poda[n]
        if tuple(v.shape) != forma_canonica or v.dtype != dtype_canonico:
            raise ValueError('CABECA-PODA: tensor %s incompatible (%s, %s) != (%s, %s)'
                             % (n, tuple(v.shape), v.dtype, forma_canonica, dtype_canonico))
    disp = W.device
    q8_all = poda['lm_head.poda.q8']
    s_all = poda['lm_head.poda.escala']
    c_all = poda['lm_head.poda.cota']
    for ini in range(0, VOCAB, bloco):
        fim = min(ini + bloco, VOCAB)
        n_lin = fim - ini
        n_tiles_b = n_lin // TILE
        w = W[ini:fim].detach().to(device=disp, dtype=t.float64)
        if not bool(t.isfinite(w).all()):
            raise ValueError('CABECA-PODA: resident lm_head has a non-finite value in rows [%d, %d)' % (ini, fim))
        tile0 = ini // TILE
        tile1 = fim // TILE
        q_raw = q8_all[tile0 * BYTES_TILE:tile1 * BYTES_TILE].to(device=disp)
        q_lido = (
            q_raw.view(t.int8)
            .reshape(n_tiles_b, JANELAS, 2, 4, TILE, 2, 8)
            .permute(0, 4, 1, 5, 2, 3, 6)
            .reshape(n_lin, HIDDEN)
        )
        s_lido = s_all[ini:fim].to(device=disp)
        cota_lido = c_all[ini:fim].to(device=disp)
        if not bool(t.isfinite(s_lido).all()) or not bool(t.isfinite(cota_lido).all()):
            raise ValueError('CABECA-PODA: non-finite scale or bound in rows [%d, %d)' % (ini, fim))
        if not bool((s_lido >= 0).all()) or not bool((cota_lido >= 0).all()):
            raise ValueError('CABECA-PODA: negative scale or bound in rows [%d, %d)' % (ini, fim))
        s_ref = (w.abs().amax(dim=1) / 127.0).to(t.float32)
        s64 = s_ref.to(t.float64)
        q_ref = t.where(
            s64[:, None] > 0,
            (w / s64.clamp_min(1e-300)[:, None]).round().clamp(-127, 127),
            t.zeros_like(w),
        ).to(t.int8)
        if not bool(t.equal(s_lido, s_ref)):
            raise ValueError('CABECA-PODA: poda.safetensors scale differs from the resident lm_head in [%d, %d)' % (ini, fim))
        if not bool(t.equal(q_lido, q_ref)):
            raise ValueError('CABECA-PODA: poda.safetensors q8 differs from the resident lm_head in [%d, %d)' % (ini, fim))
        q64 = q_lido.to(t.float64)
        erro = (w - s64[:, None] * q64).norm(dim=1)
        nw, nq = w.norm(dim=1), q64.norm(dim=1)
        c_min = (erro + GAMMA * (nw + s64 * nq)) * FOLGA_COTA + PISO_COTA
        c_ref = _f32_acima(t, (erro + GAMMA * (nw + s64 * nq)) * FOLGA_COTA * (1 + 1e-9) + PISO_COTA)
        c64 = cota_lido.to(t.float64)
        if not bool((erro <= c64).all()) or not bool((c64 >= c_min).all()):
            raise ValueError('CABECA-PODA: poda.safetensors bound is below the strict limit in [%d, %d)' % (ini, fim))
        if not bool((c64 <= c_ref.to(t.float64) * 1.001 + PISO_COTA * 2.0).all()):
            raise ValueError('CABECA-PODA: poda.safetensors bound is incompatible with the resident lm_head in [%d, %d)' % (ini, fim))


def carregar_residente(t, W, *, tag_modelo='qwen38-flash-next', diretorio=None):
    """Serving (Marco 3, sem portão de digest): carrega a cópia int8/escala/cota do lm_head residente para H2D.

    @param t: módulo torch
    @param W: tensor lm_head residente `[VOCAB, HIDDEN]` BF16
    @param tag_modelo: identificador do modelo para o diretório padrão
    @param diretorio: caminho explícito opcional contendo `manifesto.json` e `poda.safetensors`
    @return: tupla `(dev, recibo)` com tensores validados em `W.device`
    @throws RuntimeError: se a stream atual estiver em captura HIP Graph
    @throws FileNotFoundError: se `manifesto.json` ou `poda.safetensors` estiverem ausentes
    @throws ValueError: se qualquer linha em `[0, VOCAB)` divergir em escala, `q8` ou cota `0-ULP`
    @llmdoc Transfere para `W.device` e valida integralmente todas as `VOCAB` (248.320) linhas contra `W` (fail-loud).
    """
    cuda = getattr(t, 'cuda', None)
    if cuda is not None and cuda.is_current_stream_capturing():
        raise RuntimeError('CABECA-PODA: int8 copy loaded during capture (must happen at install time)')
    if tuple(W.shape) != (VOCAB, HIDDEN) or W.dtype != t.bfloat16:
        raise ValueError('CABECA-PODA: resident lm_head is not 248320 x 2560 BF16')
    d = Path(diretorio) if diretorio is not None else caminho(tag_modelo)
    if not (d / 'manifesto.json').is_file() or not (d / 'poda.safetensors').is_file():
        raise FileNotFoundError(
            'CABECA-PODA: int8 copy missing in %s; generate it with `python -m redline.engine.poda2_lm_head gerar --model-dir <checkpoint>`' % d
        )
    cpu = carregar(t, tag_modelo, diretorio=d)
    dev = {n: v.to(W.device) for n, v in cpu.items()}
    validar_residente_completo(t, W, dev)
    if cuda is not None:
        cuda.synchronize()
    recibo = dict(origem='arquivo-offline', diretorio=str(d), tag_modelo=tag_modelo,
                  linhas_validadas=VOCAB,
                  bytes=sum(int(v.numel()) * int(v.element_size()) for v in dev.values()))
    return dev, recibo


# ------------------------------------------------------------------ podada3 com cauda privada (corpus público)
PODADA3_BASE_PADRAO = 16384
PODADA3_CAUDA_PADRAO = 4096


def montar_podada3_cauda_privada(ids_base_publica, ids_contexto, *,
                                 limite_base=PODADA3_BASE_PADRAO,
                                 limite_cauda=PODADA3_CAUDA_PADRAO,
                                 vocab=VOCAB):
    """Monta tabela podada3 (base calibrada em corpus público + cauda privada dinâmica por contexto).

    @param ids_base_publica: sequência de IDs de tokens ordenados por frequência em corpus público (zero dados do projeto)
    @param ids_contexto: sequência de IDs recentes do prompt/contexto para preencher a cauda privada
    @param limite_base: teto da base compartilhada (padrão 16384)
    @param limite_cauda: teto da cauda privada por slot/contexto (padrão 4096)
    @param vocab: tamanho do vocabulário (248320)
    @return: dict com 'base', 'cauda', 'uniao' (lista ordenada sem duplicatas) e 'total'
    @throws ValueError: limites inválidos ou token fora de [0, vocab)
    @llmdoc Portado do contrato podada3 do APU (cabeca_podada.h) para MI300X (B1/B2/B4 draft e target).
    """
    if limite_base <= 0 or limite_cauda < 0 or limite_base + limite_cauda > vocab:
        raise ValueError('podada3: invalid limits base=%d cauda=%d vocab=%d' % (limite_base, limite_cauda, vocab))
    vistos = set()
    base = []
    for tok in ids_base_publica:
        ti = int(tok)
        if not 0 <= ti < vocab:
            raise ValueError('podada3: base token outside [0, %d): %d' % (vocab, ti))
        if ti not in vistos:
            vistos.add(ti)
            base.append(ti)
            if len(base) >= limite_base:
                break
    cauda = []
    for tok in ids_contexto:
        ti = int(tok)
        if not 0 <= ti < vocab:
            raise ValueError('podada3: context token outside [0, %d): %d' % (vocab, ti))
        if ti not in vistos:
            vistos.add(ti)
            cauda.append(ti)
            if len(cauda) >= limite_cauda:
                break
    uniao = sorted(vistos)
    return dict(base=base, cauda=cauda, uniao=uniao, total=len(uniao))


# ------------------------------------------------------------------ emulação CPU do corte (prova de ids)
def rne_bf16_chave(t, x):
    """Chave u6_chave do BF16 RNE de x (F32): ordem total do argmax (NaN máximo, -0 == +0)."""
    b = x.to(t.float32).contiguous().view(t.int32)
    # RNE de float32 para bf16 (NaN canônico): mesmo resultado de gdn_rne para finitos e inf.
    arred = ((b >> 16) & 1) + 0x7FFF
    rb = ((b + arred) >> 16) << 16
    nan = x.isnan()
    v = rb.view(t.float32)
    bits = v.view(t.int32).clone()
    bits[bits == -2147483648] = 0
    chave = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    return t.where(nan, t.full_like(chave, 0x7FFFFFFF), chave)


def corte(t, h, q8, esc, cota):
    """Emulação (float64 para Â, que só melhora Ã) do corte do device: tiles candidatos por linha.
    h [R, K] BF16; q8 int8 [V, K] (desempacotado). Devolve (máscara [R, TILES], Lmax [R])."""
    hf = h.to(t.float64)
    s = (hf * hf).sum(dim=1)
    n = (s + 2.0 ** -100).sqrt() * (1 + 2.0 ** -10)
    n = t.where(t.isfinite(n) & (n <= LIMITE_NORMA), n, t.full_like(n, float('inf')))
    a = (hf @ q8.to(t.float64).t()) * esc.to(t.float64)[None, :]
    b = (cota.to(t.float64)[None, :] * n[:, None] + 2.0 ** -20 * a.abs() + 2.0 ** -100) * (1 + 2.0 ** -16)
    sup = (a + b).to(t.float32)  # o device arredonda para baixo no pior caso; a cota já cobre (ver ARGUMENTO)
    inf = (a - b).nan_to_num(nan=float('-inf'))
    lmax = inf.max(dim=1).values.to(t.float32)
    sup_t = sup.reshape(sup.shape[0], TILES, TILE).amax(dim=2)
    mask = rne_bf16_chave(t, sup_t) >= rne_bf16_chave(t, lmax)[:, None]
    return mask, lmax


def argmax_bf16(t, logits_bf16):
    """argmax da cabeça (u6_chave, desempate menor id) sobre logits BF16 [R, V]."""
    k = rne_bf16_chave(t, logits_bf16.to(t.float32))
    mx = k.max(dim=1, keepdim=True).values
    idx = t.arange(k.shape[1]).expand_as(k)
    return t.where(k == mx, idx, t.full_like(idx, k.shape[1])).min(dim=1).values


# ------------------------------------------------------------------ Top-K Exato (1 <= K <= 64) + Presence Penalty (T > 0)
MAX_TOPK_PODA2 = 64
WAVES_POR_CTA_PODA2 = 16
MAX_BLKS_PODA2 = 304
MAX_BLKS_PODA2_GFX950 = 256


def _max_blks_poda2_alvo():
    """Retorna o limite de CTAs da Fase 1 CABECA-PODA conforme o silício ativo (`256` em `gfx950`, `304` em `gfx942`).

    @return: inteiro `256` na MI350X (`gfx950`) ou `304` na MI300X (`gfx942`) / CPU padrão.
    @llmdoc Alinha automaticamente o stride de `max_vals_out`/`blk_lmax`/`wave_lmax_out` com a grade do `.hip` ativo.
    """
    from .gpu_arch import detectar_alvo_gpu
    return MAX_BLKS_PODA2_GFX950 if detectar_alvo_gpu() == 'gfx950' else MAX_BLKS_PODA2


def _rne_bf16_f32_torch(t, x):
    """Converte tensor PyTorch para `float32` quantizado em BF16 RNE bit-exato (`NaN -> 0x7FC0`).

    @param t: módulo `torch`
    @param x: tensor numérico de entrada
    @return: tensor `torch.float32` cujos bits correspondem ao BF16 RNE exato de `x`
    @throws TypeError: se `x` não puder ser convertido para `torch.float32`
    @llmdoc Reproduz bit-a-bit `bf16_para_f32(f32_para_bf16_rne(x))` dos kernels HIP `gfx942`.
    """
    xf = x.to(t.float32).contiguous()
    u = xf.view(t.int32)
    arred = ((u >> 16) & 1) + 0x7FFF
    rb = ((u + arred) >> 16) << 16
    nan_val = t.tensor(0x7FC00000, dtype=t.int32, device=xf.device).view(t.float32)
    return t.where(xf.isnan(), nan_val.expand_as(xf), rb.view(t.float32))


def _particoes_waves_poda2(n_tiles, n_blks, *, modo_particao='flash', n_linhas=1):
    """Gera os intervalos/listas disjuntos de tiles atribuídos a cada uma das `n_blks * 16` waves da Fase 1.

    @param n_tiles: total de tiles de 16 colunas (`ceil(V / 16)`)
    @param n_blks: número de CTAs lançados na Fase 1 (`1 <= n_blks <= 256` em `gfx950`, `<= 304` em `gfx942`)
    @param modo_particao: `'flash'` (Flash-Next `H=2560`), `'qwen4'` (Qwen4 `H=2048`) ou `'linear'`
    @param n_linhas: número de linhas `L` processadas no passo (`1..32`)
    @return: lista de `n_blks * 16` objetos `slice` ou `range` estritamente disjuntos cobrindo `[0, n_tiles)`
    @throws ValueError: se `n_tiles <= 0`, `n_blks <= 0` ou `modo_particao` desconhecido
    @llmdoc Espelha exatamente o particionamento de waves de `qwen4_decode.hip` e `flash_decode.hip`.
    """
    if n_tiles <= 0 or n_blks <= 0:
        raise ValueError('CABECA-PODA Top-K: n_tiles=%d and n_blks=%d must be positive' % (n_tiles, n_blks))
    partes = []
    if modo_particao == 'linear' or (modo_particao == 'flash' and n_linhas <= 8):
        tot_w = n_blks * WAVES_POR_CTA_PODA2
        for gw in range(tot_w):
            t_ini = (n_tiles * gw) // tot_w
            t_fim = (n_tiles * (gw + 1)) // tot_w
            partes.append(slice(t_ini, t_fim))
        return partes
    if modo_particao == 'flash':
        for bid in range(n_blks):
            c_ini = (n_tiles * bid) // n_blks
            c_fim = (n_tiles * (bid + 1)) // n_blks
            c_n = c_fim - c_ini
            for w in range(WAVES_POR_CTA_PODA2):
                w_ini = c_ini + (c_n * w) // WAVES_POR_CTA_PODA2
                w_fim = c_ini + (c_n * (w + 1)) // WAVES_POR_CTA_PODA2
                partes.append(slice(w_ini, w_fim))
        return partes
    if modo_particao == 'qwen4':
        for bid in range(n_blks):
            c_ini = (n_tiles * bid) // n_blks
            c_fim = (n_tiles * (bid + 1)) // n_blks
            c_n = c_fim - c_ini
            if n_linhas == 1:
                for w in range(8):
                    partes.append(range(c_ini + w, c_fim, 8))
                for _ in range(8, WAVES_POR_CTA_PODA2):
                    partes.append(slice(0, 0))
            else:
                for w in range(WAVES_POR_CTA_PODA2):
                    w_ini = c_ini + (c_n * w) // WAVES_POR_CTA_PODA2
                    w_fim = c_ini + (c_n * (w + 1)) // WAVES_POR_CTA_PODA2
                    partes.append(slice(w_ini, w_fim))
        return partes
    raise ValueError('CABECA-PODA Top-K: invalid modo_particao: %r' % (modo_particao,))


def corte_topk_pp(t, h, q8, esc, cota, top_k, presence_penalty=0.0, *, n_blks=None, modo_particao='flash'):
    """Emula em PyTorch o corte `0-ULP` Top-K (`1 <= K <= 64`) com `presence_penalty` fundida (`wave_lmax` disjunto).

    @param t: módulo `torch`
    @param h: estados ocultos `[R, K_hid]` BF16/FP32
    @param q8: cópia quantizada `int8 [V, K_hid]` desempacotada
    @param esc: escalas `float32 [V]` por coluna do vocabulário
    @param cota: cotas rigorosas `float32 [V]` arredondadas para cima
    @param top_k: inteiro escalar ou sequência/tensor `[R]` (`1..64` podado; `<=0` ou `>64` ativa fallback `manter_tudo`)
    @param presence_penalty: float escalar ou sequência/tensor `[R]` de penalidade de presença (`NaN`/`Inf` mantém tudo)
    @param n_blks: número de CTAs da Fase 1 (padrão `min(n_tiles, max_blks_alvo)` em Flash e `min(ceil(V/512), max_blks_alvo)` em Qwen4, onde `max_blks_alvo` é `256` em `gfx950` e `304` em `gfx942`)
    @param modo_particao: `'flash'`, `'qwen4'` ou `'linear'`
    @return: tupla `(mascara_tiles [R, n_tiles] bool, lcut_bf [R] float32, inf_k [R] float32)`
    @throws ValueError: se dimensões de `h`, `q8`, `esc` ou `cota` forem incompatíveis
    @llmdoc Para cada linha `r`, extrai o `K`-ésimo maior valor finito `inf_K` das `n_blks * 16` partições
        estritamente disjuntas `wave_lmax`, calcula `lcut_bf = rne(rne(inf_K) - max(pp, 0))` e mantém o tile `m`
        sse `manter_tudo or isnan(sup_m) or not isfinite(inf_K) or rne_chave(rne(rne(sup_m) + max(-pp, 0))) >= rne_chave(lcut_bf)`.
    """
    if h.ndim != 2 or q8.ndim != 2 or h.shape[1] != q8.shape[1]:
        raise ValueError('CABECA-PODA Top-K: incompatible shapes h=%s q8=%s' % (tuple(h.shape), tuple(q8.shape)))
    r_tot = int(h.shape[0])
    vocab = int(q8.shape[0])
    if tuple(esc.shape) != (vocab,) or tuple(cota.shape) != (vocab,):
        raise ValueError('CABECA-PODA Top-K: esc/cota incompatible with V=%d' % (vocab,))
    n_tiles = (vocab + TILE - 1) // TILE
    if n_blks is None:
        max_blks_ef = _max_blks_poda2_alvo()
        if modo_particao == 'qwen4':
            n_blks_ef = min(max(1, (vocab + 511) // 512), max_blks_ef)
        else:
            n_blks_ef = min(max(1, n_tiles), max_blks_ef)
    else:
        n_blks_ef = int(n_blks)

    dev = h.device
    hf = _rne_bf16_f32_torch(t, h).to(t.float64)
    soma_sq = (hf * hf).sum(dim=1)
    n_norm = (soma_sq + PISO_COTA).sqrt() * (1.0 + 2.0 ** -10)
    n_norm = t.where(t.isfinite(n_norm) & (n_norm <= LIMITE_NORMA), n_norm, t.full_like(n_norm, float('inf')))

    a_est = (hf @ q8.to(t.float64).t()) * esc.to(t.float64)[None, :]
    b_err = (cota.to(t.float64)[None, :] * n_norm[:, None] + (2.0 ** -20) * a_est.abs() + PISO_COTA) * (1.0 + 2.0 ** -16)
    sup_col = (a_est + b_err).to(t.float32)
    sup_invalido = a_est.isnan() | b_err.isnan() | (~t.isfinite(n_norm))[:, None] | sup_col.isnan()
    sup_col = t.where(sup_invalido, t.full_like(sup_col, float('nan')), sup_col)
    inf_col = (a_est - b_err).to(t.float32)
    inf_col = t.where(inf_col.isnan(), t.full_like(inf_col, float('-inf')), inf_col)

    pad_cols = n_tiles * TILE - vocab
    if pad_cols > 0:
        sup_pad = t.cat([sup_col, t.full((r_tot, pad_cols), float('-inf'), dtype=t.float32, device=dev)], dim=1)
        inf_pad = t.cat([inf_col, t.full((r_tot, pad_cols), float('-inf'), dtype=t.float32, device=dev)], dim=1)
    else:
        sup_pad = sup_col
        inf_pad = inf_col

    sup_v = sup_pad.reshape(r_tot, n_tiles, TILE)
    tem_nan_tile = sup_v.isnan().any(dim=2)
    sup_sem_nan = t.where(sup_v.isnan(), t.full_like(sup_v, float('-inf')), sup_v).amax(dim=2)
    tile_sup = t.where(tem_nan_tile, t.full_like(sup_sem_nan, float('nan')), sup_sem_nan)
    tile_inf = inf_pad.reshape(r_tot, n_tiles, TILE).amax(dim=2)

    partes = _particoes_waves_poda2(n_tiles, n_blks_ef, modo_particao=modo_particao, n_linhas=r_tot)
    w_lista = []
    neg_inf_r = t.full((r_tot,), float('-inf'), dtype=t.float32, device=dev)
    for sl in partes:
        sub = tile_inf[:, sl] if isinstance(sl, slice) else tile_inf[:, list(sl)]
        if sub.shape[1] == 0:
            w_lista.append(neg_inf_r)
        else:
            w_lista.append(sub.amax(dim=1))
    wave_lmax = t.stack(w_lista, dim=1)

    if isinstance(top_k, int):
        k_vec = [int(top_k)] * r_tot
    elif hasattr(top_k, 'tolist'):
        raw_k = top_k.tolist()
        k_vec = [int(raw_k)] * r_tot if isinstance(raw_k, (int, float)) else [int(v) for v in raw_k]
    else:
        k_vec = [int(v) for v in top_k]
    if len(k_vec) == 1 and r_tot > 1:
        k_vec = k_vec * r_tot
    if len(k_vec) != r_tot:
        raise ValueError('CABECA-PODA Top-K: top_k size (%d) != R (%d)' % (len(k_vec), r_tot))

    if isinstance(presence_penalty, (int, float)):
        pp_vec = [float(presence_penalty)] * r_tot
    elif hasattr(presence_penalty, 'tolist'):
        raw_p = presence_penalty.tolist()
        pp_vec = [float(raw_p)] * r_tot if isinstance(raw_p, (int, float)) else [float(v) for v in raw_p]
    else:
        pp_vec = [float(v) for v in presence_penalty]
    if len(pp_vec) == 1 and r_tot > 1:
        pp_vec = pp_vec * r_tot
    if len(pp_vec) != r_tot:
        raise ValueError('CABECA-PODA Top-K: presence_penalty size (%d) != R (%d)' % (len(pp_vec), r_tot))

    wave_fin = t.where(t.isfinite(wave_lmax), wave_lmax, t.full_like(wave_lmax, float('-inf')))
    wave_ord = t.sort(wave_fin, dim=1, descending=True).values

    inf_k_vals = []
    lcut_vals = []
    mascaras = []
    for r in range(r_tot):
        kr = k_vec[r]
        ppr = float(t.tensor(pp_vec[r], dtype=t.float32).item())
        pp_finito = bool(t.isfinite(t.tensor(ppr, dtype=t.float32)).item())
        manter_tudo = (kr <= 0) or (kr > MAX_TOPK_PODA2) or (not pp_finito)
        if manter_tudo or kr > wave_ord.shape[1]:
            inf_kr = t.tensor(float('-inf'), dtype=t.float32, device=dev)
        else:
            inf_kr = wave_ord[r, kr - 1]
        inf_k_vals.append(inf_kr)

        inf_kr_finito = bool(t.isfinite(inf_kr).item())
        delta_min = max(ppr, 0.0) if pp_finito else 0.0
        delta_max = max(-ppr, 0.0) if pp_finito else 0.0
        inf_k_bf = _rne_bf16_f32_torch(t, inf_kr)
        lcut_bf = _rne_bf16_f32_torch(t, inf_k_bf - delta_min)
        lcut_vals.append(lcut_bf)

        if manter_tudo or (not inf_kr_finito):
            mascaras.append(t.ones((n_tiles,), dtype=t.bool, device=dev))
        else:
            sup_r = tile_sup[r]
            sup_bf = _rne_bf16_f32_torch(t, sup_r)
            sup_pen_bf = _rne_bf16_f32_torch(t, sup_bf + delta_max)
            manter_r = sup_r.isnan() | (rne_bf16_chave(t, sup_pen_bf) >= rne_bf16_chave(t, lcut_bf))
            mascaras.append(manter_r)

    return t.stack(mascaras, dim=0), t.stack(lcut_vals, dim=0), t.stack(inf_k_vals, dim=0)


# ------------------------------------------------------------------ Referência NumPy Pura (zero dependência de GPU/PyTorch)
def rne_bf16_u16_np(x):
    """Converte escalar ou array `float32` para bits `uint16` BF16 RNE bit-exato (`NaN -> 0x7FC0`).

    @param x: escalar ou `numpy.ndarray` conversível para `float32`
    @return: `numpy.ndarray` `uint16` com a mesma forma de `x`
    @throws TypeError: se `x` não puder ser convertido para `numpy.float32`
    @llmdoc Paridade bit-a-bit com `f32_para_bf16_rne` dos kernels HIP CDNA3 (`gfx942`).
    """
    import numpy as np
    arr = np.asarray(x, dtype=np.float32)
    forma = arr.shape
    u32 = np.ascontiguousarray(arr).view(np.uint32)
    eh_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    arred = (u32 + (np.uint32(0x7FFF) + lsb)) >> np.uint32(16)
    u16 = np.where(eh_nan, np.uint16(0x7FC0), arred.astype(np.uint16))
    return u16.reshape(forma)


def rne_bf16_f32_np(x):
    """Arredonda `x` para BF16 RNE e devolve o valor exato como `numpy.ndarray` `float32`.

    @param x: escalar ou `numpy.ndarray` conversível para `float32`
    @return: `numpy.ndarray` `float32` quantizado em BF16 RNE (`NaN -> 0x7FC00000`)
    @throws TypeError: se `x` não puder ser convertido para `numpy.float32`
    @llmdoc Equivalente NumPy puro de `bf16_para_f32(f32_para_bf16_rne(x))`.
    """
    import numpy as np
    u16 = rne_bf16_u16_np(x)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(u16.shape)


def rne_bf16_chave_np(x):
    """Calcula a chave inteira `int32` de ordem total BF16 RNE (`NaN = 0x7FFFFFFF`, `-0.0 == +0.0`).

    @param x: escalar ou `numpy.ndarray` conversível para `float32`
    @return: `numpy.ndarray` `int32` com a mesma chave monotônica de `rne_bf16_chave`
    @throws TypeError: se `x` não puder ser convertido para `numpy.float32`
    @llmdoc Paridade bit-a-bit com `rne_bf16_chave(torch, x)` e `rne_chave_bf16_poda2` em HIP.
    """
    import numpy as np
    u16 = rne_bf16_u16_np(x)
    forma = u16.shape
    u16_u32 = u16.astype(np.uint32)
    eh_nan = (u16_u32 & np.uint32(0x7FFF)) > np.uint32(0x7F80)
    rb = np.asarray((u16_u32 << np.uint32(16)).view(np.int32), dtype=np.int32)
    rb = np.where(rb == np.int32(-2147483648), np.int32(0), rb)
    masc = (rb >> np.int32(31)) & np.int32(0x7FFFFFFF)
    chave = rb ^ masc
    return np.where(eh_nan, np.int32(0x7FFFFFFF), chave).astype(np.int32).reshape(forma)


def _f32_acima_np(x64):
    """Converte `numpy.ndarray` `float64` para `float32` arredondado rigorosamente para cima (`>= x64`).

    @param x64: `numpy.ndarray` `float64`
    @return: `numpy.ndarray` `float32` cujo valor em `float64` é `>= x64` elemento a elemento
    @llmdoc Garante conservadorismo matemático estrito das cotas `w_cota` geradas em NumPy puro.
    """
    import numpy as np
    arr64 = np.asarray(x64, dtype=np.float64)
    f32 = arr64.astype(np.float32)
    abaixo = f32.astype(np.float64) < arr64
    inf32 = np.full_like(f32, np.inf, dtype=np.float32)
    return np.where(abaixo, np.nextafter(f32, inf32), f32)


def empacotar_q8_np(q8_i8):
    """Empacota `q8_i8 [V, K]` (`V % 16 == 0, K % 128 == 0`) no layout MFMA de 1 KiB/wave do Flash-Next.

    @param q8_i8: `numpy.ndarray` `int8 [V, K]`
    @return: `numpy.ndarray` `uint8 [V * K]` contíguo no layout de `kernel_fn_lm_head_poda2_*`
    @throws ValueError: se `q8_i8` não for 2D ou se `V % 16 != 0` ou `K % 128 != 0`
    @llmdoc Equivalente NumPy puro de `empacotar`, generalizado para qualquer `(V, K)` múltiplo de `(16, 128)`.
    """
    import numpy as np
    q = np.asarray(q8_i8, dtype=np.int8)
    if q.ndim != 2 or (q.shape[0] % TILE) != 0 or (q.shape[1] % 128) != 0:
        raise ValueError('CABECA-PODA: empacotar_q8_np requires [V%%16==0, K%%128==0], got %s' % (q.shape,))
    v, k = q.shape
    janelas = k // 128
    x = q.reshape(v // TILE, TILE, janelas, 2, 2, 4, 8)
    x = np.transpose(x, (0, 2, 4, 5, 1, 3, 6))
    return np.ascontiguousarray(x).reshape(-1).view(np.uint8)


def gerar_poda2_np(w_bf16, *, empacotar_layout=False, bloco=8192):
    """Gera em `float64` (NumPy puro) a cópia `int8`, `escala` FP32 e `cota` FP32 rigorosa de `w_bf16 [V, K]`.

    @param w_bf16: matriz de pesos `[V, K]` (`uint16` bits BF16 ou `float32`/`float64` que serão quantizados em BF16 RNE)
    @param empacotar_layout: se `True`, devolve `q8_empacotado` `uint8 [V * K]` no layout MFMA do Flash-Next
    @param bloco: número de linhas processadas por fatia `float64`
    @return: dicionário `{'q8': int8 [V, K], 'escala': float32 [V], 'cota': float32 [V]}` (mais `'q8_empacotado'` se solicitado)
    @throws ValueError: se `w_bf16` não for 2D, tiver dimensão vazia ou contiver valor não finito (`NaN`/`Inf`)
    @llmdoc Usa `gamma = (1 + 2^-23)^(K + 2) - 1` cobrindo tanto `K = 2048` (Qwen4) quanto `K = 2560` (Flash-Next)
        e dimensões arbitrárias `K` em testes unitários, com arredondamento para cima via `_f32_acima_np`.
    """
    import numpy as np
    arr = np.asarray(w_bf16)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError('CABECA-PODA: w_bf16 must be a non-empty 2D matrix, got %s' % (arr.shape,))
    vocab, k_hid = int(arr.shape[0]), int(arr.shape[1])
    if arr.dtype == np.uint16:
        w_f32 = (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
    else:
        w_f32 = rne_bf16_f32_np(arr)

    d_adicoes = max(k_hid + 2, 4)
    gamma_k = (1.0 + EPS) ** d_adicoes - 1.0

    q8 = np.empty((vocab, k_hid), dtype=np.int8)
    escala = np.empty((vocab,), dtype=np.float32)
    cota = np.empty((vocab,), dtype=np.float32)

    for ini in range(0, vocab, max(1, int(bloco))):
        fim = min(vocab, ini + max(1, int(bloco)))
        w64 = w_f32[ini:fim].astype(np.float64)
        if not bool(np.isfinite(w64).all()):
            raise ValueError('CABECA-PODA: w_bf16 contains a non-finite value in rows [%d, %d)' % (ini, fim))
        s32 = (np.max(np.abs(w64), axis=1) / 127.0).astype(np.float32)
        s64 = s32.astype(np.float64)
        denom = np.maximum(s64, 1e-300)[:, None]
        q64 = np.where(s64[:, None] > 0.0, np.clip(np.rint(w64 / denom), -127.0, 127.0), 0.0)
        q_i8 = q64.astype(np.int8)
        q64_exato = q_i8.astype(np.float64)
        erro = np.linalg.norm(w64 - s64[:, None] * q64_exato, axis=1)
        nw = np.linalg.norm(w64, axis=1)
        nq = np.linalg.norm(q64_exato, axis=1)
        c64 = (erro + gamma_k * (nw + s64 * nq)) * FOLGA_COTA * (1.0 + 1e-9) + PISO_COTA
        q8[ini:fim] = q_i8
        escala[ini:fim] = s32
        cota[ini:fim] = _f32_acima_np(c64)

    out = {'q8': q8, 'escala': escala, 'cota': cota}
    if empacotar_layout:
        out['q8_empacotado'] = empacotar_q8_np(q8)
    return out


def corte_topk_pp_np(h_bf16, q8_i8, escala_f32, cota_f32, top_k, presence_penalty=0.0, *,
                     n_blks=None, modo_particao='flash'):
    """Calcula em NumPy puro a máscara de tiles sobreviventes do corte Top-K (`1 <= K <= 64`) + `presence_penalty`.

    @param h_bf16: estados ocultos `[L, K]` (`uint16` BF16 ou `float32`, quantizados internamente em BF16 RNE)
    @param q8_i8: matriz `int8 [V, K]` desempacotada
    @param escala_f32: vetor `float32 [V]` de escalas
    @param cota_f32: vetor `float32 [V]` de cotas rigorosas
    @param top_k: inteiro escalar ou sequência/array `[L]` (`1..64` podado; `<=0` ou `>64` mantém todos os tiles)
    @param presence_penalty: float escalar ou sequência/array `[L]` (`NaN`/`Inf` mantém todos os tiles)
    @param n_blks: número de CTAs da Fase 1 (opcional; inferido pela convenção de `modo_particao` se `None`)
    @param modo_particao: `'flash'`, `'qwen4'` ou `'linear'`
    @return: tupla `(mascara_tiles [L, n_tiles] bool, lcut_bf [L] float32, inf_k [L] float32, wave_lmax [L, n_blks*16] float32)`
    @throws ValueError: se as formas de `h_bf16`, `q8_i8`, `escala_f32` ou `cota_f32` forem incompatíveis
    @llmdoc Implementa a mesma álgebra IEEE-754/BF16 RNE da Fase 2 (`kernel_{q4,fn}_lm_head_poda2_topk_fase2_filtrar`),
        garantindo `0` falsos cortes para todo `1 <= K <= 64` e qualquer `presence_penalty` finita ou não-finita.
    """
    import numpy as np
    h_arr = np.asarray(h_bf16)
    q8 = np.asarray(q8_i8, dtype=np.int8)
    esc = np.asarray(escala_f32, dtype=np.float32)
    cot = np.asarray(cota_f32, dtype=np.float32)
    if h_arr.ndim != 2 or q8.ndim != 2 or h_arr.shape[1] != q8.shape[1]:
        raise ValueError('CABECA-PODA Top-K NP: incompatible shapes h=%s q8=%s' % (h_arr.shape, q8.shape))
    n_linhas = int(h_arr.shape[0])
    vocab = int(q8.shape[0])
    if esc.shape != (vocab,) or cot.shape != (vocab,):
        raise ValueError('CABECA-PODA Top-K NP: scale/bound incompatible with V=%d' % (vocab,))

    if h_arr.dtype == np.uint16:
        h_f32 = (h_arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
    else:
        h_f32 = rne_bf16_f32_np(h_arr)

    n_tiles = (vocab + TILE - 1) // TILE
    if n_blks is None:
        max_blks_ef = _max_blks_poda2_alvo()
        if modo_particao == 'qwen4':
            n_blks_ef = min(max(1, (vocab + 511) // 512), max_blks_ef)
        else:
            n_blks_ef = min(max(1, n_tiles), max_blks_ef)
    else:
        n_blks_ef = int(n_blks)

    hf64 = h_f32.astype(np.float64)
    with np.errstate(over='ignore', invalid='ignore'):
        soma_sq = np.sum(hf64 * hf64, axis=1)
        n_norm = np.sqrt(soma_sq + PISO_COTA) * (1.0 + 2.0 ** -10)
    n_norm = np.where(np.isfinite(n_norm) & (n_norm <= LIMITE_NORMA), n_norm, np.inf)

    with np.errstate(over='ignore', invalid='ignore'):
        a_est = (hf64 @ q8.astype(np.float64).T) * esc.astype(np.float64)[None, :]
        b_err = (cot.astype(np.float64)[None, :] * n_norm[:, None] + (2.0 ** -20) * np.abs(a_est) + PISO_COTA) * (1.0 + 2.0 ** -16)
        sup_col = (a_est + b_err).astype(np.float32)
        inf_col = (a_est - b_err).astype(np.float32)

    sup_inv = np.isnan(a_est) | np.isnan(b_err) | (~np.isfinite(n_norm))[:, None] | np.isnan(sup_col)
    sup_col = np.where(sup_inv, np.float32(np.nan), sup_col)
    inf_col = np.where(np.isnan(inf_col), np.float32(-np.inf), inf_col)

    pad_cols = n_tiles * TILE - vocab
    if pad_cols > 0:
        pad_arr = np.full((n_linhas, pad_cols), -np.inf, dtype=np.float32)
        sup_pad = np.concatenate([sup_col, pad_arr], axis=1)
        inf_pad = np.concatenate([inf_col, pad_arr], axis=1)
    else:
        sup_pad = sup_col
        inf_pad = inf_col

    sup_tiles_3d = sup_pad.reshape(n_linhas, n_tiles, TILE)
    tem_nan_tile = np.isnan(sup_tiles_3d).any(axis=2)
    sup_limpo = np.where(np.isnan(sup_tiles_3d), np.float32(-np.inf), sup_tiles_3d)
    tile_sup = np.where(tem_nan_tile, np.float32(np.nan), np.max(sup_limpo, axis=2))
    tile_inf = np.max(inf_pad.reshape(n_linhas, n_tiles, TILE), axis=2)

    partes = _particoes_waves_poda2(n_tiles, n_blks_ef, modo_particao=modo_particao, n_linhas=n_linhas)
    tot_waves = n_blks_ef * WAVES_POR_CTA_PODA2
    wave_lmax = np.full((n_linhas, tot_waves), -np.inf, dtype=np.float32)
    for gw, sl in enumerate(partes):
        sub = tile_inf[:, sl] if isinstance(sl, slice) else tile_inf[:, list(sl)]
        if sub.shape[1] > 0:
            wave_lmax[:, gw] = np.max(sub, axis=1)

    k_arr = np.broadcast_to(np.asarray(top_k, dtype=np.int64).reshape(-1), (n_linhas,))
    pp_arr = np.broadcast_to(np.asarray(presence_penalty, dtype=np.float32).reshape(-1), (n_linhas,))

    wave_fin = np.where(np.isfinite(wave_lmax), wave_lmax, np.float32(-np.inf))
    wave_ord = -np.sort(-wave_fin, axis=1)

    mascara_tiles = np.ones((n_linhas, n_tiles), dtype=bool)
    lcut_bf = np.full((n_linhas,), -np.inf, dtype=np.float32)
    inf_k = np.full((n_linhas,), -np.inf, dtype=np.float32)

    for r in range(n_linhas):
        kr = int(k_arr[r])
        ppr = np.float32(pp_arr[r])
        pp_fin = bool(np.isfinite(ppr))
        manter_tudo = (kr <= 0) or (kr > MAX_TOPK_PODA2) or (not pp_fin)
        if (not manter_tudo) and kr <= tot_waves:
            inf_kr = np.float32(wave_ord[r, kr - 1])
        else:
            inf_kr = np.float32(-np.inf)
        inf_k[r] = inf_kr

        d_min = np.float32(max(float(ppr), 0.0)) if pp_fin else np.float32(0.0)
        d_max = np.float32(max(-float(ppr), 0.0)) if pp_fin else np.float32(0.0)
        inf_k_bf = rne_bf16_f32_np(inf_kr)
        with np.errstate(over='ignore', invalid='ignore'):
            lc = rne_bf16_f32_np(np.float32(inf_k_bf - d_min))
        lcut_bf[r] = lc

        if manter_tudo or (not bool(np.isfinite(inf_kr))):
            mascara_tiles[r, :] = True
        else:
            sup_r = tile_sup[r]
            sup_r_bf = rne_bf16_f32_np(sup_r)
            with np.errstate(over='ignore', invalid='ignore'):
                sup_pen_bf = rne_bf16_f32_np(np.float32(sup_r_bf + d_max))
            mascara_tiles[r, :] = np.isnan(sup_r) | (rne_bf16_chave_np(sup_pen_bf) >= rne_bf16_chave_np(lc))

    return mascara_tiles, lcut_bf, inf_k, wave_lmax


def logits_bf16_arvore_wave64_np(h_bf16_f32, w_bf16_f32):
    """Calcula `h @ w^T` reproduzindo bit-a-bit a árvore FP32 `dot_u4_bf16_acc + reduzir_soma_wave64` da Fase 3 HIP.

    @param h_bf16_f32: matriz `float32 [R, K]` já quantizada em BF16 RNE
    @param w_bf16_f32: matriz `float32 [M, K]` já quantizada em BF16 RNE
    @return: matriz `uint16 [R, M]` com bits BF16 RNE (`-0.0` canonicalizado para `+0.0 = 0x0000`, `NaN -> 0x7FC0`)
    @throws ValueError: se `h_bf16_f32` e `w_bf16_f32` não tiverem a mesma largura `K`
    @llmdoc Quando `K % 512 == 0` (inclui `K = 2048` Qwen4 e `K = 2560` Flash-Next), executa os mesmos `fmaf` por lane
        (`8` BF16 por `uint4`) e a mesma borboleta DPP64 (`Xor1, Xor2, MeioEspelho, Espelho` + `(r0+r1)+(r2+r3)`),
        garantindo `0-ULP` bit-a-bit contra `kernel_{q4,fn}_lm_head_poda2_topk_fase3_refinar_pp_bf16`.
    """
    import numpy as np
    h = np.asarray(h_bf16_f32, dtype=np.float32)
    w = np.asarray(w_bf16_f32, dtype=np.float32)
    if h.ndim != 2 or w.ndim != 2 or h.shape[1] != w.shape[1]:
        raise ValueError('CABECA-PODA: incompatible shapes in logits_bf16_arvore_wave64_np: %s vs %s' % (h.shape, w.shape))
    r_tot, k_hid = int(h.shape[0]), int(h.shape[1])
    m_tot = int(w.shape[0])
    if m_tot == 0 or r_tot == 0:
        return np.empty((r_tot, m_tot), dtype=np.uint16)

    out_u16 = np.empty((r_tot, m_tot), dtype=np.uint16)
    if (k_hid % 512) == 0:
        n_it = k_hid // 512
        h_v = h.reshape(r_tot, n_it, 64, 8)
        perm_xor1 = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14]
        perm_xor2 = [2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13]
        perm_meio = [7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8]
        bloco_m = max(16, min(2048, 32768 // max(1, r_tot)))
        with np.errstate(over='ignore', invalid='ignore'):
            for m0 in range(0, m_tot, bloco_m):
                m1 = min(m_tot, m0 + bloco_m)
                w_v = w[m0:m1].reshape(m1 - m0, n_it, 64, 8)
                acc = np.zeros((r_tot, m1 - m0, 64), dtype=np.float32)
                for it in range(n_it):
                    h_it = h_v[:, it, :, :]
                    w_it = w_v[:, it, :, :]
                    for j in range(8):
                        prod = (h_it[:, None, :, j] * w_it[None, :, :, j]).astype(np.float32)
                        acc = (acc + prod).astype(np.float32)
                sub = acc.reshape(r_tot, m1 - m0, 4, 16)
                sub = (sub + sub[..., perm_xor1]).astype(np.float32)
                sub = (sub + sub[..., perm_xor2]).astype(np.float32)
                sub = (sub + sub[..., perm_meio]).astype(np.float32)
                sub = (sub + sub[..., ::-1]).astype(np.float32)
                s01 = (sub[:, :, 0, 0] + sub[:, :, 1, 0]).astype(np.float32)
                s23 = (sub[:, :, 2, 0] + sub[:, :, 3, 0]).astype(np.float32)
                soma = (s01 + s23).astype(np.float32)
                u16 = rne_bf16_u16_np(soma)
                u16[u16 == np.uint16(0x8000)] = np.uint16(0x0000)
                out_u16[:, m0:m1] = u16
    else:
        with np.errstate(over='ignore', invalid='ignore'):
            acc = np.zeros((r_tot, m_tot), dtype=np.float32)
            for k in range(k_hid):
                acc = (acc + (h[:, None, k] * w[None, :, k]).astype(np.float32)).astype(np.float32)
            u16 = rne_bf16_u16_np(acc)
            u16[u16 == np.uint16(0x8000)] = np.uint16(0x0000)
            out_u16[:, :] = u16
    return out_u16


def logits_esparsos_poda2_topk_pp_np(
    h_bf16,
    w_bf16,
    q8_i8,
    escala_f32,
    cota_f32,
    top_k_por_req,
    pp_por_req=0.0,
    *,
    greedy_por_req=None,
    slot_ids_por_req=None,
    n_slots=8,
    tokens_vistos_por_req=None,
    ids_spec_por_req=None,
    t_passo=1,
    usar_ancora_zero=False,
    n_blks=None,
    n_split=32,
    n_blks_lev=None,
    modo_particao='flash',
):
    """Emula em NumPy puro o pipeline completo de Logits Esparsos Podados com Penalidade Fundida (`0-ULP`).

    @param h_bf16: estados ocultos `[B * T_passo, K]` (`uint16` BF16 ou `float32`)
    @param w_bf16: matriz `lm_head.weight` `[V, K]` (`uint16` BF16 ou `float32`)
    @param q8_i8: matriz `int8 [V, K]` desempacotada da cópia `poda2`
    @param escala_f32: escalas `float32 [V]`
    @param cota_f32: cotas rigorosas `float32 [V]`
    @param top_k_por_req: inteiro ou sequência `[B]` de `top_k` por vaga
    @param pp_por_req: float ou sequência `[B]` de `presence_penalty` por vaga
    @param greedy_por_req: booleano/int opcional `[B]` (`True`/`!= 0` usa `K = 1` para vaga greedy `T == 0`)
    @param slot_ids_por_req: sequência opcional `[B]` de IDs de slot (`< 0` ou `>= n_slots` = vaga dummy inativa)
    @param n_slots: capacidade total de vagas válidas (`> 0`)
    @param tokens_vistos_por_req: sequência opcional de `B` conjuntos/iteráveis com IDs já vistos no histórico da vaga
    @param ids_spec_por_req: matriz/sequência opcional `[B, stride_spec]` com IDs especulativos do passo atual
    @param t_passo: número de linhas por vaga (`L = B * t_passo`)
    @param usar_ancora_zero: `True` quando `ids_spec_por_req[b, 0]` é a âncora (`j in [1, l_local]`);
        `False` quando `ids_spec_por_req[b, 0]` já é o 1º rascunho (`j in [0, l_local - 1]`)
    @param n_blks: blocos da Fase 1 (opcional)
    @param n_split: splits da Fase 3 (`1 <= n_split <= n_blks_lev`)
    @param n_blks_lev: colunas de `max_vals_blks` (padrão `min(ceil(V / 512), max_blks_alvo)` — `256` em `gfx950`, `304` em `gfx942`)
    @param modo_particao: `'flash'`, `'qwen4'` ou `'linear'`
    @return: dicionário com `'logits_u16'` (`uint16 [L, V]`), `'logits_f32'` (`float32 [L, V]`),
        `'max_vals_blks'` (`float32 [L, n_blks_lev]`), `'mascara_tiles'` (`bool [L, n_tiles]`) e `'cand_cnt'` (`int32 [L]`)
    @throws ValueError: se dimensões de lote/passo ou tensores forem inválidas
    @llmdoc Reproduz exatamente Fase 1 (`wave_lmax`), Inicialização `-Inf` (`0xFF80`), Fase 2 (`corte_topk_pp`)
        e Fase 3 (`dot_u4_bf16_acc + reduzir_soma_wave64` + `presence_penalty` dedup 1x + fail-loud `D-R32-1` em `NaN`/`Inf`).
    """
    import numpy as np
    h_arr = np.asarray(h_bf16)
    w_arr = np.asarray(w_bf16)
    if h_arr.ndim != 2 or w_arr.ndim != 2 or h_arr.shape[1] != w_arr.shape[1]:
        raise ValueError('CABECA-PODA Top-K: incompatible shapes h=%s w=%s' % (h_arr.shape, w_arr.shape))
    l_tot, _ = int(h_arr.shape[0]), int(h_arr.shape[1])
    vocab = int(w_arr.shape[0])
    t_p = int(t_passo)
    if t_p <= 0 or (l_tot % t_p) != 0:
        raise ValueError('CABECA-PODA Top-K: L=%d is not a multiple of t_passo=%d' % (l_tot, t_p))
    b_lote = l_tot // t_p

    h_f32 = (h_arr.astype(np.uint32) << np.uint32(16)).view(np.float32) if h_arr.dtype == np.uint16 else rne_bf16_f32_np(h_arr)
    w_f32 = (w_arr.astype(np.uint32) << np.uint32(16)).view(np.float32) if w_arr.dtype == np.uint16 else rne_bf16_f32_np(w_arr)

    tk_b = np.broadcast_to(np.asarray(top_k_por_req, dtype=np.int64).reshape(-1), (b_lote,))
    pp_b = np.broadcast_to(np.asarray(pp_por_req, dtype=np.float32).reshape(-1), (b_lote,))
    if greedy_por_req is None:
        gr_b = np.zeros((b_lote,), dtype=bool)
    else:
        gr_b = np.broadcast_to(np.asarray(greedy_por_req).astype(bool).reshape(-1), (b_lote,))
    if slot_ids_por_req is None:
        slots_b = np.arange(b_lote, dtype=np.int32)
    else:
        slots_b = np.broadcast_to(np.asarray(slot_ids_por_req, dtype=np.int32).reshape(-1), (b_lote,))

    k_por_linha = np.empty((l_tot,), dtype=np.int64)
    pp_por_linha = np.empty((l_tot,), dtype=np.float32)
    ativa_linha = np.ones((l_tot,), dtype=bool)
    for b in range(b_lote):
        sl = int(slots_b[b])
        eh_ativa = 0 <= sl < int(n_slots)
        tk_raw = int(tk_b[b])
        tk_norm = 0 if (tk_raw <= 0 or tk_raw >= vocab) else tk_raw
        k_ef = 1 if bool(gr_b[b]) else tk_norm
        for loc in range(t_p):
            tok = b * t_p + loc
            ativa_linha[tok] = eh_ativa
            k_por_linha[tok] = k_ef
            pp_por_linha[tok] = pp_b[b]

    mascara_tiles, _, _, _ = corte_topk_pp_np(
        h_f32, q8_i8, escala_f32, cota_f32, k_por_linha, pp_por_linha,
        n_blks=n_blks, modo_particao=modo_particao,
    )

    if n_blks_lev is None:
        n_blks_lev_ef = min(max(1, (vocab + 511) // 512), _max_blks_poda2_alvo())
    else:
        n_blks_lev_ef = int(n_blks_lev)
    n_split_ef = max(1, min(int(n_split), n_blks_lev_ef))

    logits_u16 = np.full((l_tot, vocab), np.uint16(0xFF80), dtype=np.uint16)
    max_vals_blks = np.full((l_tot, n_blks_lev_ef), -np.inf, dtype=np.float32)
    cand_cnt = np.zeros((l_tot,), dtype=np.int32)

    off_anc = 1 if bool(usar_ancora_zero) else 0
    ids_spec_arr = None if ids_spec_por_req is None else np.asarray(ids_spec_por_req, dtype=np.int64)
    if ids_spec_arr is not None and ids_spec_arr.ndim == 1:
        ids_spec_arr = ids_spec_arr.reshape(b_lote, -1)

    for tok in range(l_tot):
        if not bool(ativa_linha[tok]):
            mascara_tiles[tok, :] = False
            cand_cnt[tok] = 0
            continue

        b = tok // t_p
        l_loc = tok % t_p
        ppr = np.float32(pp_por_linha[tok])
        tiles_ok = np.flatnonzero(mascara_tiles[tok]).astype(np.int32)
        cand_cnt[tok] = int(tiles_ok.size)

        if not bool(np.isfinite(ppr)):
            logits_u16[tok, 0] = np.uint16(0x7FC0)
            max_vals_blks[tok, 0] = np.float32(np.nan)
            continue

        if tiles_ok.size == 0:
            continue

        vistos_linha = set()
        if float(ppr) != 0.0:
            if tokens_vistos_por_req is not None and b < len(tokens_vistos_por_req) and tokens_vistos_por_req[b] is not None:
                for tv in tokens_vistos_por_req[b]:
                    tvi = int(tv)
                    if 0 <= tvi < vocab:
                        vistos_linha.add(tvi)
            if ids_spec_arr is not None and l_loc > 0:
                l_lim = min(l_loc, 16)
                for j in range(off_anc, l_lim + off_anc):
                    if j < ids_spec_arr.shape[1]:
                        dj = int(ids_spec_arr[b, j])
                        if 0 <= dj < vocab:
                            vistos_linha.add(dj)

        cols_lista = []
        split_da_col = []
        total_linhas_cand = int(tiles_ok.size) * TILE
        stride_linhas = n_split_ef * 4
        for sp in range(n_split_ef):
            for wave_f3 in range(4):
                for idx in range(sp * 4 + wave_f3, total_linhas_cand, stride_linhas):
                    t_id = int(tiles_ok[idx >> 4])
                    v = (t_id << 4) | (idx & 15)
                    if v < vocab:
                        cols_lista.append(v)
                        split_da_col.append(sp)

        if not cols_lista:
            continue

        cols_arr = np.asarray(cols_lista, dtype=np.int64)
        splits_arr = np.asarray(split_da_col, dtype=np.int32)
        vals_u16 = logits_bf16_arvore_wave64_np(h_f32[tok:tok + 1], w_f32[cols_arr])[0]

        if float(ppr) != 0.0 and vistos_linha:
            masc_visto = np.fromiter((int(c) in vistos_linha for c in cols_arr), dtype=bool, count=cols_arr.size)
            if bool(masc_visto.any()):
                z_visto = (vals_u16[masc_visto].astype(np.uint32) << np.uint32(16)).view(np.float32)
                eh_fin_z = np.isfinite(z_visto)
                with np.errstate(over='ignore', invalid='ignore'):
                    z_pen_u16 = rne_bf16_u16_np((z_visto - ppr).astype(np.float32))
                vals_u16[masc_visto] = np.where(eh_fin_z, z_pen_u16, vals_u16[masc_visto])

        logits_u16[tok, cols_arr] = vals_u16
        vals_f32 = (vals_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
        for sp in range(n_split_ef):
            sub_sp = vals_f32[splits_arr == sp]
            if sub_sp.size == 0:
                max_vals_blks[tok, sp] = np.float32(-np.inf)
            elif bool(np.isnan(sub_sp).any()):
                max_vals_blks[tok, sp] = np.float32(np.nan)
            else:
                max_vals_blks[tok, sp] = np.max(sub_sp)

    logits_f32 = (logits_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return {
        'logits_u16': logits_u16,
        'logits_f32': logits_f32,
        'max_vals_blks': max_vals_blks,
        'mascara_tiles': mascara_tiles,
        'cand_cnt': cand_cnt,
    }


def _frames(padrao):
    import glob
    return sorted(glob.glob(padrao))


FRAMES_PADRAO = './data/frames/lm_head-*.frame.pt'


def provar_cpu(t, W, poda, frames, saida=None):
    """Prova (a) da §163 em CPU: para cada linha real de h dos frames da lm_head, o id da cabeça completa (argmax
    u6 sobre os logits BF16 do ATOM, = Native por bits nos frames) está num tile candidato. Registra a distribuição
    de candidatos (colunas e tiles por linha, união de tiles por frame = M linhas da passada)."""
    q8 = desempacotar(t, poda['lm_head.poda.q8'])
    esc, cota = poda['lm_head.poda.escala'], poda['lm_head.poda.cota']
    por_classe, falhas, vistos, instaveis = {}, [], set(), []
    for fr in frames:
        d = t.load(fr, map_location='cpu', weights_only=False)
        ten = d['tensores']
        h, ref = ten['input'], ten['ATOM_0']
        if not t.equal(ref, ten['ATOM_1']):  # Original instável no frame (D-R28-4): fora da prova, registrado
            instaveis.append(fr)
            continue
        classe = Path(fr).name.split('-')[3]  # draft / target / preparo
        ids = argmax_bf16(t, ref)
        mask, _ = corte(t, h, q8, esc, cota)
        dentro = mask[t.arange(h.shape[0]), ids // TILE]
        # colunas candidatas por linha (tile inteiro conta 16)
        tiles_linha = mask.sum(dim=1)
        uniao = int(mask.any(dim=0).sum())
        c = por_classe.setdefault(classe, dict(frames=0, linhas=0, linhas_unicas=0, tiles_linha=[], uniao_frame=[],
                                               M=[]))
        c['frames'] += 1
        c['linhas'] += int(h.shape[0])
        c['M'].append(int(h.shape[0]))
        for r in range(h.shape[0]):
            k = h[r].contiguous().view(t.uint8).numpy().tobytes()
            if k not in vistos:
                vistos.add(k)
                c['linhas_unicas'] += 1
        c['tiles_linha'] += [int(x) for x in tiles_linha]
        c['uniao_frame'].append(uniao)
        if not bool(dentro.all()):
            falhas.append(dict(frame=fr, linhas=[int(i) for i in t.nonzero(~dentro).reshape(-1)]))
    def resumo(v):
        import statistics
        v = sorted(v)
        return dict(n=len(v), mediana=statistics.median(v), p90=v[int(0.9 * (len(v) - 1))], maximo=v[-1], minimo=v[0])
    out = dict(versao=VERSAO, frames=len(frames), falhas=falhas, ids_iguais=not falhas,
               frames_original_instavel=instaveis,
               classes={k: dict(frames=c['frames'], linhas=c['linhas'], linhas_unicas=c['linhas_unicas'],
                                M=sorted(set(c['M'])), tiles_por_linha=resumo(c['tiles_linha']),
                                uniao_tiles_por_frame=resumo(c['uniao_frame'])) for k, c in por_classe.items()})
    if saida:
        Path(saida).write_text(json.dumps(out, indent=1, sort_keys=True))
    return out


def _lm_head_checkpoint(t, modelo_dir=None):
    """Carrega `lm_head.weight` de um diretório de checkpoint safetensors (`--model-dir`, `MK_WORKER_MODELO` ou `REDLINE_MODELS_DIR`).

    @param t: módulo torch
    @param modelo_dir: diretório explícito opcional do checkpoint do modelo
    @return: tensor `lm_head.weight` em CPU
    @throws FileNotFoundError: quando nenhum checkpoint válido com `lm_head.weight` for encontrado
    @llmdoc Resolve caminhos de produção (`/srv/redline/models/qwen3.8-flash-next-fp8`) sem caminhos fixos de container.
    """
    import os
    from safetensors import safe_open
    if modelo_dir:
        raiz = Path(modelo_dir)
    elif os.environ.get('MK_WORKER_MODELO', '').strip():
        raiz = Path(os.environ['MK_WORKER_MODELO'].strip())
    else:
        base_models = Path(os.environ.get('REDLINE_MODELS_DIR', '/srv/redline/models'))
        raiz = base_models / 'qwen3.8-flash-next-fp8'
    arq_idx = raiz / 'model.safetensors.index.json'
    if arq_idx.is_file():
        idx = json.loads(arq_idx.read_text())['weight_map']
        shard = raiz / idx['lm_head.weight']
    elif (raiz / 'model.safetensors').is_file():
        shard = raiz / 'model.safetensors'
    else:
        raise FileNotFoundError(f'CABECA-PODA: safetensors checkpoint not found in {raiz}')
    with safe_open(str(shard), framework='pt', device='cpu') as f:
        return f.get_tensor('lm_head.weight')


if __name__ == '__main__':
    import argparse
    import torch
    ap = argparse.ArgumentParser(description='CABECA-PODA: int8 copy of the lm_head and CPU proof of identical ids')
    ap.add_argument('acao', choices=('gerar', 'provar-cpu'))
    ap.add_argument('--model-dir', default=None, help='safetensors checkpoint directory containing lm_head.weight')
    ap.add_argument('--destino', default=None, help='Output/read directory for poda.safetensors')
    ap.add_argument('--tag-modelo', default='qwen38-flash-next')
    ap.add_argument('--frames', default=FRAMES_PADRAO)
    ap.add_argument('--saida')
    a = ap.parse_args()
    torch.set_num_threads(16)
    W = _lm_head_checkpoint(torch, a.model_dir)
    if a.acao == 'gerar':
        d, man = gravar(torch, W, destino=a.destino, tag_modelo=a.tag_modelo)
        print(d, json.dumps(man, indent=1))
    else:
        poda = carregar(torch, tag_modelo=a.tag_modelo, diretorio=a.destino)
        r = provar_cpu(torch, W, poda, _frames(a.frames), a.saida)
        print(json.dumps(dict(r, falhas=r['falhas'][:5]), indent=1))
