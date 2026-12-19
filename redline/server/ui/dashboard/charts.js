/**
 * @file Primitivas de desenho à mão do painel do motor: sparkline, painéis empilhados no mesmo eixo de tempo (um por
 *       medida, cada um com a sua escala) e arco.
 *
 * Responsabilidades:
 * - Ajustar o canvas à densidade de pixels da tela antes de cada desenho.
 * - Ler as cores do tema atual nas variáveis CSS, para que a troca de tema valha também nos gráficos.
 * - Desenhar séries com lacunas (valor nulo ou buraco no tempo interrompe a linha), sem nunca inventar ponto.
 *
 * @package redline.server.front.painel
 * @llmdoc Exporta o objeto global `Graficos`; não conhece métricas nem rotas, só recebe pontos `{t, v}`
 *         (t em segundos Unix, v número ou null) e opções de cor e escala.
 */
'use strict';

const Graficos = (() => {
  /**
   * Lê uma variável CSS do tema atual.
   * @param {string} nome Nome da variável, com os dois hífens (ex.: `--serie-1`).
   * @returns {string} Valor da variável sem espaços.
   * @llmdoc Usado por todos os desenhos; chamado a cada quadro para acompanhar a troca de tema.
   */
  function cor(nome) {
    return getComputedStyle(document.documentElement).getPropertyValue(nome).trim();
  }

  /**
   * Aplica transparência a uma cor hexadecimal.
   * @param {string} hex Cor no formato `#rrggbb`.
   * @param {number} alfa Opacidade entre 0 e 1.
   * @returns {string} Cor `rgba(...)`; cor fora do formato hexadecimal volta como veio.
   * @llmdoc Preenchimento das áreas e das faixas de alerta.
   */
  function comAlfa(hex, alfa) {
    const m = /^#([0-9a-f]{6})$/i.exec(hex);
    if (!m) return hex;
    const n = parseInt(m[1], 16);
    return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alfa})`;
  }

  /**
   * Redimensiona o canvas ao tamanho exibido vezes a densidade de pixels e devolve o contexto 2D limpo.
   * @param {HTMLCanvasElement} canvas Canvas alvo.
   * @returns {{ctx: CanvasRenderingContext2D, largura: number, altura: number}} Contexto em pixels CSS.
   * @llmdoc Primeiro passo de todo desenho; canvas escondido (largura 0) devolve largura 0 e o chamador desiste.
   */
  function prepararCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const largura = canvas.clientWidth;
    const altura = canvas.clientHeight;
    if (canvas.width !== Math.round(largura * dpr) || canvas.height !== Math.round(altura * dpr)) {
      canvas.width = Math.round(largura * dpr);
      canvas.height = Math.round(altura * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, largura, altura);
    return { ctx, largura, altura };
  }

  /**
   * Quebra uma série em trechos contínuos, separando em valor nulo ou buraco de tempo maior que o limite.
   * @param {Array<{t:number, v:(number|null)}>} pontos Pontos em ordem de tempo.
   * @param {number} buracoMax Maior distância em segundos entre dois pontos do mesmo trecho.
   * @returns {Array<Array<{t:number, v:number}>>} Trechos com ao menos um ponto válido.
   * @llmdoc Garante que ausência de dado apareça como lacuna e não como linha ligando ou caindo a zero.
   */
  function trechos(pontos, buracoMax) {
    const saida = [];
    let atual = [];
    let anterior = null;
    for (const p of pontos) {
      const valido = p && Number.isFinite(p.v);
      if (!valido || (anterior && p.t - anterior.t > buracoMax)) {
        if (atual.length) saida.push(atual);
        atual = [];
      }
      if (valido) { atual.push(p); anterior = p; } else { anterior = null; }
    }
    if (atual.length) saida.push(atual);
    return saida;
  }

  /**
   * Calcula mínimo e máximo de várias séries, com margem e limites forçados.
   * @param {Array<Array<{t:number, v:(number|null)}>>} listas Séries.
   * @param {{min?: number, max?: number, maxFixo?: boolean}} opcoes Mínimo fixo e máximo (teto fixo com `maxFixo`,
   *        senão piso do máximo).
   * @returns {{min: number, max: number}} Escala com amplitude maior que zero.
   * @llmdoc Usado pela sparkline e por cada painel de `desenharPaineis`.
   */
  function escala(listas, opcoes) {
    let min = Infinity;
    let max = -Infinity;
    for (const lista of listas) {
      for (const p of lista) {
        if (p && Number.isFinite(p.v)) { min = Math.min(min, p.v); max = Math.max(max, p.v); }
      }
    }
    if (!Number.isFinite(min)) { min = 0; max = 1; }
    if (opcoes.min !== undefined) min = opcoes.min;
    if (opcoes.max !== undefined) max = opcoes.maxFixo ? opcoes.max : Math.max(opcoes.max, max);
    if (max - min < 1e-9) { max = min + (Math.abs(min) || 1); }
    if (opcoes.max === undefined) max += (max - min) * 0.08;
    return { min, max };
  }

  /**
   * Desenha uma sparkline de uma ou mais séries na janela de tempo dada.
   * @param {HTMLCanvasElement} canvas Canvas do cartão.
   * @param {Array<{pontos: Array<{t:number, v:(number|null)}>, cor: string, preencher?: boolean}>} series Séries.
   * @param {{agora: number, janelaS?: number, min?: number, max?: number, maxFixo?: boolean}} opcoes Janela e escala.
   * @returns {void}
   * @llmdoc Cartões de 120 s; a primeira série recebe preenchimento em gradiente e um ponto no último valor.
   */
  function desenharSparkline(canvas, series, opcoes) {
    const { ctx, largura, altura } = prepararCanvas(canvas);
    if (!largura) return;
    const janela = opcoes.janelaS || 120;
    const inicio = opcoes.agora - janela;
    const { min, max } = escala(series.map((s) => s.pontos), { min: opcoes.min, max: opcoes.max, maxFixo: opcoes.maxFixo });
    const margem = 3;
    const x = (t) => ((t - inicio) / janela) * largura;
    const y = (v) => altura - margem - ((v - min) / (max - min)) * (altura - 2 * margem);

    series.forEach((serie, indice) => {
      const visiveis = serie.pontos.filter((p) => p && p.t >= inicio - 2);
      for (const trecho of trechos(visiveis, 4)) {
        if ((serie.preencher ?? indice === 0) && trecho.length > 1) {
          const gradiente = ctx.createLinearGradient(0, 0, 0, altura);
          gradiente.addColorStop(0, comAlfa(serie.cor, 0.28));
          gradiente.addColorStop(1, comAlfa(serie.cor, 0));
          ctx.fillStyle = gradiente;
          ctx.beginPath();
          ctx.moveTo(x(trecho[0].t), altura);
          for (const p of trecho) ctx.lineTo(x(p.t), y(p.v));
          ctx.lineTo(x(trecho[trecho.length - 1].t), altura);
          ctx.closePath();
          ctx.fill();
        }
        ctx.strokeStyle = serie.cor;
        ctx.lineWidth = 1.6;
        ctx.lineJoin = 'round';
        ctx.beginPath();
        trecho.forEach((p, i) => (i ? ctx.lineTo(x(p.t), y(p.v)) : ctx.moveTo(x(p.t), y(p.v))));
        if (trecho.length === 1) ctx.arc(x(trecho[0].t), y(trecho[0].v), 1.5, 0, Math.PI * 2);
        ctx.stroke();
      }
      if (indice === 0) {
        const ultimo = [...visiveis].reverse().find((p) => Number.isFinite(p.v));
        if (ultimo) {
          ctx.fillStyle = serie.cor;
          ctx.beginPath();
          ctx.arc(Math.min(x(ultimo.t), largura - 3), y(ultimo.v), 2.6, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    });
  }

  /**
   * Formata o rótulo de tempo do eixo X conforme a amplitude da janela.
   * @param {number} t Instante em segundos Unix.
   * @param {number} amplitude Amplitude da janela em segundos.
   * @returns {string} `HH:MM:SS` até 15 min; `HH:MM` até 2 dias; `Mon DD` (inglês) acima disso.
   * @llmdoc Eixo X do gráfico de vazão e do gráfico ao vivo.
   */
  function rotuloTempo(t, amplitude) {
    const d = new Date(t * 1000);
    const doisDigitos = (n) => String(n).padStart(2, '0');
    if (amplitude > 2 * 86400) return d.toLocaleDateString('en-US', { month: 'short', day: '2-digit' });
    if (amplitude <= 900) return `${doisDigitos(d.getHours())}:${doisDigitos(d.getMinutes())}:${doisDigitos(d.getSeconds())}`;
    return `${doisDigitos(d.getHours())}:${doisDigitos(d.getMinutes())}`;
  }

  /**
   * Formata o rótulo de um eixo Y de forma compacta (k acima de mil).
   * @param {number} v Valor do eixo.
   * @returns {string} Ex.: `2k`, `1.5k`, `40`.
   * @llmdoc Eixos do gráfico de vazão e do gráfico ao vivo.
   */
  function rotuloEixo(v) {
    return v >= 1000 ? `${(v / 1000).toLocaleString('en-US', { maximumFractionDigits: 1 })}k` : v.toLocaleString('en-US', { maximumFractionDigits: 1 });
  }

  /**
   * Divisões pedidas ao `passoRedondo` no eixo Y de cada painel.
   * @llmdoc O passo arredondado fica abaixo de 2,5 vezes o bruto (máximo ÷ divisões); com 4, ele nunca passa do máximo
   *         e há sempre ao menos uma linha rotulada acima do zero (com 2, o máximo entre 4 e 5·10^k ficava só com o 0).
   */
  const DIVISOES_EIXO_Y = 4;

  /**
   * Recorta os pontos que caem na janela desenhada, com 1 s de folga em cada ponta.
   * @param {Array<{t:number, v:(number|null)}>} pontos Série completa.
   * @param {number} inicio Início da janela (segundos Unix).
   * @param {number} fim Fim da janela (segundos Unix).
   * @returns {Array<{t:number, v:(number|null)}>} Só os pontos desenhados.
   * @llmdoc Fonte única do recorte: `desenharPaineis` desenha só esses pontos e a dica do histórico procura só neles.
   */
  function pontosNaJanela(pontos, inicio, fim) {
    return pontos.filter((p) => p.t >= inicio - 1 && p.t <= fim + 1);
  }

  /**
   * Desenha painéis empilhados (um por medida, cada um com a sua escala) sobre o mesmo eixo de tempo.
   * @param {HTMLCanvasElement} canvas Canvas do gráfico.
   * @param {{inicio: number, fim: number, buracoS: number, destaqueT?: number,
   *          paineis: Array<{titulo: string, series: Array<{pontos: Array<{t:number, v:(number|null)}>, cor: string,
   *          largura?: number, tracejado?: boolean, preencher?: boolean}>}>}} dados Janela, painéis e séries
   *          (tracejada = total do lote, sem marcador no último ponto; `preencher` pinta a área sob a linha).
   * @returns {{x: Function, inicio: number, fim: number, area: {esq: number, dir: number, topo: number, base: number}}|null}
   *          Geometria para a dica do mouse; null com o canvas escondido.
   * @llmdoc Gráfico ao vivo e histórico das requisições finalizadas. Prefill e decode têm ordens de grandeza diferentes
   *         (milhares contra dezenas de tok/s): cada medida ganha o seu painel com eixo próprio (no gráfico ao vivo, em
   *         dois canvas lado a lado com `n = 1` para dobrar a altura útil e usar 5 divisões no eixo Y; no histórico,
   *         empilhados no mesmo canvas). Ponto nulo ou buraco maior que `buracoS` vira lacuna; o último ponto de cada
   *         série recebe um marcador. A ordem de desenho empilha séries ociosas (`ativo === false`) por baixo, séries
   *         ativas no meio e a linha tracejada (`tracejado`) no topo, sem alterar a ordem original de `painel.series`.
   *         O passo das marcas de tempo vai de 5 s a 7 dias, conforme a janela e a largura, com as marcas na hora local.
   *         Só os pontos de `pontosNaJanela` entram, o mesmo recorte que a dica do mouse usa.
   */
  function desenharPaineis(canvas, dados) {
    const { ctx, largura, altura } = prepararCanvas(canvas);
    if (!largura) return null;
    const area = { esq: 46, dir: largura - 10, topo: 4, base: altura - 18 };
    const separacao = 12;
    const n = dados.paineis.length;
    const alturaPainel = (area.base - area.topo - separacao * (n - 1)) / n;
    const amplitude = Math.max(1, dados.fim - dados.inicio);
    const x = (t) => area.esq + ((t - dados.inicio) / amplitude) * (area.dir - area.esq);
    ctx.font = '10.5px ' + cor('--fonte-num');
    dados.paineis.forEach((painel, i) => {
      const topo = area.topo + i * (alturaPainel + separacao);
      const base = topo + alturaPainel;
      const visiveis = painel.series.map((s) => pontosNaJanela(s.pontos, dados.inicio, dados.fim));
      const esc = escala(visiveis, { min: 0 });
      const divisoes = alturaPainel >= 140 ? 5 : DIVISOES_EIXO_Y;
      const passo = passoRedondo(esc.max, divisoes);
      const topoUtil = topo + (n === 1 ? 16 : 13);
      const y = (v) => base - (v / esc.max) * (base - topoUtil);
      ctx.lineWidth = 1;
      ctx.strokeStyle = cor('--grade');
      ctx.fillStyle = cor('--texto-3');
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (let v = 0; v <= esc.max + 1e-9; v += passo) {
        const yy = Math.round(y(v)) + 0.5;
        ctx.beginPath(); ctx.moveTo(area.esq, yy); ctx.lineTo(area.dir, yy); ctx.stroke();
        ctx.fillText(rotuloEixo(v), area.esq - 6, yy);
      }
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillStyle = cor('--texto-2');
      ctx.fillText(painel.titulo, area.esq + 4, topo);
      const ordemDesenho = painel.series
        .map((serie, indice) => ({
          serie,
          pontos: visiveis[indice],
          prioridade: serie.tracejado ? 2 : (serie.ativo === false ? 0 : 1),
          indice,
        }))
        .sort((a, b) => (a.prioridade - b.prioridade) || (a.indice - b.indice));
      ordemDesenho.forEach(({ serie, pontos }) => {
        ctx.strokeStyle = serie.cor;
        ctx.fillStyle = serie.cor;
        ctx.lineWidth = serie.largura || 2;
        ctx.lineJoin = 'round';
        ctx.setLineDash(serie.tracejado ? [5, 3] : []);
        for (const trecho of trechos(pontos, dados.buracoS)) {
          if (serie.preencher && trecho.length > 1) {
            const gradiente = ctx.createLinearGradient(0, topoUtil, 0, base);
            gradiente.addColorStop(0, comAlfa(serie.cor, 0.3));
            gradiente.addColorStop(1, comAlfa(serie.cor, 0.02));
            ctx.fillStyle = gradiente;
            ctx.beginPath();
            ctx.moveTo(x(trecho[0].t), base);
            for (const p of trecho) ctx.lineTo(x(p.t), y(p.v));
            ctx.lineTo(x(trecho[trecho.length - 1].t), base);
            ctx.closePath();
            ctx.fill();
            ctx.fillStyle = serie.cor;
          }
          ctx.beginPath();
          trecho.forEach((p, k) => (k ? ctx.lineTo(x(p.t), y(p.v)) : ctx.moveTo(x(p.t), y(p.v))));
          ctx.stroke();
          if (trecho.length === 1) { ctx.beginPath(); ctx.arc(x(trecho[0].t), y(trecho[0].v), 3.0, 0, Math.PI * 2); ctx.fill(); }
        }
        ctx.setLineDash([]);
        const ultimo = [...pontos].reverse().find((p) => Number.isFinite(p.v));
        if (ultimo && !serie.tracejado) {
          ctx.beginPath();
          ctx.arc(Math.min(x(ultimo.t), area.dir - 3), y(ultimo.v), 3.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = cor('--cartao');
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
      });
    });
    ctx.lineWidth = 1;
    ctx.fillStyle = cor('--texto-3');
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const passos = [5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400, 172800, 345600, 604800];
    const passoT = passos.find((p) => (amplitude / p) <= Math.max(2, (area.dir - area.esq) / 80)) || passos[passos.length - 1];
    // Marcas alinhadas pela hora local (meia-noite e horas cheias do navegador), não pelo epoch em UTC.
    const fusoS = new Date(dados.inicio * 1000).getTimezoneOffset() * 60;
    for (let t = Math.ceil((dados.inicio - fusoS) / passoT) * passoT + fusoS; t <= dados.fim; t += passoT) {
      ctx.fillText(rotuloTempo(t, amplitude), Math.min(Math.max(x(t), area.esq + 24), area.dir - 24), area.base + 5);
    }
    if (Number.isFinite(dados.destaqueT)) {
      const xx = Math.round(x(dados.destaqueT)) + 0.5;
      ctx.strokeStyle = cor('--texto-3');
      ctx.beginPath(); ctx.moveTo(xx, area.topo); ctx.lineTo(xx, area.base); ctx.stroke();
    }
    return { x, inicio: dados.inicio, fim: dados.fim, area };
  }

  /**
   * Arredonda o passo da grade para 1, 2 ou 5 vezes uma potência de dez.
   * @param {number} amplitude Amplitude do eixo.
   * @param {number} divisoes Número aproximado de divisões.
   * @returns {number} Passo "redondo".
   * @llmdoc Linhas horizontais de cada painel de `desenharPaineis`.
   */
  function passoRedondo(amplitude, divisoes) {
    const bruto = amplitude / divisoes;
    const potencia = Math.pow(10, Math.floor(Math.log10(bruto)));
    const fracao = bruto / potencia;
    return (fracao <= 1 ? 1 : fracao <= 2 ? 2 : fracao <= 5 ? 5 : 10) * potencia;
  }

  /**
   * Monta o caminho SVG de um arco de semicírculo entre duas frações.
   * @param {number} de Fração inicial (0 a 1).
   * @param {number} ate Fração final (0 a 1).
   * @returns {string} Atributo `d` do caminho.
   * @llmdoc Auxiliar de `desenharArco`; o arco vai da esquerda (0) à direita (1) pela parte de cima.
   */
  function caminhoArco(de, ate) {
    const cx = 100, cy = 105, r = 82;
    const ponto = (f) => [cx - r * Math.cos(Math.PI * f), cy - r * Math.sin(Math.PI * f)];
    const [x1, y1] = ponto(de);
    const [x2, y2] = ponto(ate);
    return `M ${x1.toFixed(2)} ${y1.toFixed(2)} A ${r} ${r} 0 0 1 ${x2.toFixed(2)} ${y2.toFixed(2)}`;
  }

  /**
   * Desenha o arco de ocupação em um SVG de `viewBox` 200×120.
   * @param {SVGElement} svg Elemento SVG alvo.
   * @param {number|null} fracao Ocupação entre 0 e 1; null desenha só o trilho.
   * @returns {void}
   * @llmdoc Ocupação do contexto; cor vira aviso acima de 75% e perigo acima de 90%.
   */
  function desenharArco(svg, fracao) {
    const f = Number.isFinite(fracao) ? Math.max(0, Math.min(1, fracao)) : null;
    const corArco = f === null ? cor('--texto-3') : f > 0.9 ? cor('--perigo') : f > 0.75 ? cor('--aviso') : cor('--destaque');
    let marcas = '';
    for (let i = 0; i <= 10; i++) {
      const a = Math.PI * (i / 10);
      const x1 = 100 - 94 * Math.cos(a), y1 = 105 - 94 * Math.sin(a);
      const x2 = 100 - (i % 5 ? 98 : 101) * Math.cos(a), y2 = 105 - (i % 5 ? 98 : 101) * Math.sin(a);
      marcas += `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${cor('--texto-3')}" stroke-width="1"/>`;
    }
    svg.innerHTML =
      `<path d="${caminhoArco(0, 1)}" fill="none" stroke="${cor('--grade')}" stroke-width="14" stroke-linecap="round"/>` +
      (f !== null && f > 0.001 ? `<path d="${caminhoArco(0, f)}" fill="none" stroke="${corArco}" stroke-width="14" stroke-linecap="round"/>` : '') +
      marcas;
  }

  return { cor, comAlfa, desenharSparkline, desenharPaineis, pontosNaJanela, desenharArco };
})();
