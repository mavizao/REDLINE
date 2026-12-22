/**
 * Renderizador mínimo e seguro de Markdown para o chat do REDLINE (rótulos visíveis em inglês).
 *
 * Responsabilidades:
 * - Converter o texto do modelo em HTML escapando todo o conteúdo antes de aplicar qualquer marcação,
 *   de modo que nenhuma tag vinda do modelo chegue ao DOM.
 * - Suportar blocos de código cercados (inclusive o bloco ainda aberto durante o streaming), tabelas no
 *   formato GFM com alinhamento, títulos, listas, citações, régua, parágrafos, código em linha, negrito,
 *   itálico, riscado e links http/https.
 * - Gerar o cabeçalho de cada bloco de código com a linguagem e o botão de copiar (o clique é tratado
 *   por delegação em `chat.js`).
 *
 * @package redline.server.front.chat
 * @llmdoc Expõe `window.RenderizadorMarkdown.renderizar(texto)`; sem dependências, sem `innerHTML` de texto cru.
 */
(function () {
  'use strict';

  const ICONE_COPIAR = '<svg class="icone" viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h9"/></svg>';
  const SEPARADOR_TABELA = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;

  /**
   * Escapa os caracteres especiais de HTML.
   *
   * @param {string} texto Texto cru.
   * @return {string} Texto seguro para inserir como HTML.
   * @llmdoc Base da segurança do renderizador: tudo passa por aqui antes de receber marcação.
   */
  function escaparHTML(texto) {
    return texto
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  /**
   * Aplica a marcação em linha (código, links, negrito, itálico e riscado) a um trecho de texto cru.
   *
   * @param {string} texto Trecho cru de uma linha ou parágrafo.
   * @return {string} HTML seguro do trecho.
   * @llmdoc O código em linha e os links são trocados antes por marcadores separados (`\u0000C…\u0000` e
   *         `\u0000L…\u0000`) para que a ênfase não atue dentro deles; na restauração, links voltam primeiro
   *         e o código em linha depois, permitindo código no rótulo de links sem risco de XSS.
   */
  function renderizarEmLinha(texto) {
    const trechosCodigo = [];
    const trechosLinks = [];
    let html = escaparHTML(texto).replace(/\u0000/g, '').replace(/`([^`]+)`/g, function (_, conteudo) {
      trechosCodigo.push('<code>' + conteudo + '</code>');
      return '\u0000C' + (trechosCodigo.length - 1) + '\u0000';
    });
    html = html.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)\u0000]+)\)/g, function (_, rotulo, endereco) {
      trechosLinks.push('<a href="' + endereco + '" target="_blank" rel="noopener noreferrer">' + rotulo + '</a>');
      return '\u0000L' + (trechosLinks.length - 1) + '\u0000';
    });
    html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/__([^_]+)__/g, '<strong>$1</strong>');
    html = html.replace(/~~([^~]+)~~/g, '<del>$1</del>');
    html = html.replace(/(^|[^*])\*([^*\s][^*]*)\*/g, '$1<em>$2</em>');
    html = html.replace(/(^|[^\w_])_([^_\s][^_]*)_(?!\w)/g, '$1<em>$2</em>');
    html = html.replace(/\u0000L(\d+)\u0000/g, function (_, indice) {
      return trechosLinks[Number(indice)];
    });
    return html.replace(/\u0000C(\d+)\u0000/g, function (_, indice) {
      return trechosCodigo[Number(indice)];
    });
  }

  /**
   * Monta o HTML de um bloco de código cercado com o cabeçalho e o botão de copiar.
   *
   * @param {string} linguagem Rótulo de linguagem informado após a cerca (pode ser vazio).
   * @param {string} conteudo Código cru do bloco.
   * @return {string} HTML seguro do bloco.
   * @llmdoc O botão leva a classe `copiar-codigo` e o rótulo em `.rotulo`; `chat.js` copia o texto do `<code>` irmão.
   */
  function montarBlocoCodigo(linguagem, conteudo) {
    return '<div class="bloco-codigo"><div class="cabecalho-codigo"><span class="linguagem">' +
      escaparHTML(linguagem || 'text') +
      '</span><button type="button" class="botao-mini copiar-codigo" title="Copy code">' + ICONE_COPIAR +
      '<span class="rotulo">Copy</span></button></div><pre><code>' +
      escaparHTML(conteudo) + '</code></pre></div>';
  }

  /**
   * Divide uma linha de tabela GFM nas células, aceitando barras de borda opcionais e `\|` escapado.
   *
   * @param {string} linha Linha crua da tabela.
   * @return {Array<string>} Conteúdo cru de cada célula, sem espaços nas pontas.
   * @llmdoc A barra escapada vira barra literal dentro da célula.
   */
  function dividirLinhaTabela(linha) {
    let conteudo = linha.trim();
    if (conteudo.startsWith('|')) conteudo = conteudo.slice(1);
    if (conteudo.endsWith('|') && !conteudo.endsWith('\\|')) conteudo = conteudo.slice(0, -1);
    return conteudo.split(/(?<!\\)\|/).map(function (celula) {
      return celula.trim().replace(/\\\|/g, '|');
    });
  }

  /**
   * Monta o HTML de uma tabela a partir do cabeçalho, da linha separadora e das linhas do corpo.
   *
   * @param {string} cabecalho Linha crua do cabeçalho.
   * @param {string} separador Linha crua com os traços e os dois-pontos de alinhamento.
   * @param {Array<string>} linhasCorpo Linhas cruas do corpo.
   * @return {string} HTML seguro da tabela dentro de um contêiner com rolagem horizontal.
   * @llmdoc O número de colunas é o do cabeçalho; linhas curtas recebem células vazias e as longas são cortadas.
   */
  function montarTabela(cabecalho, separador, linhasCorpo) {
    const titulos = dividirLinhaTabela(cabecalho);
    const alinhamentos = dividirLinhaTabela(separador).map(function (celula) {
      if (celula.startsWith(':') && celula.endsWith(':')) return ' class="alinhar-centro"';
      if (celula.endsWith(':')) return ' class="alinhar-direita"';
      return '';
    });
    const celulas = function (valores, marca) {
      return titulos.map(function (_, indice) {
        return '<' + marca + (alinhamentos[indice] || '') + '>' + renderizarEmLinha(valores[indice] || '') + '</' + marca + '>';
      }).join('');
    };
    const corpo = linhasCorpo.map(function (linha) {
      return '<tr>' + celulas(dividirLinhaTabela(linha), 'td') + '</tr>';
    }).join('');
    return '<div class="tabela-rolavel"><table><thead><tr>' + celulas(titulos, 'th') + '</tr></thead><tbody>' +
      corpo + '</tbody></table></div>';
  }

  /**
   * Converte um texto Markdown inteiro em HTML seguro.
   *
   * @param {string} texto Texto Markdown, possivelmente incompleto (streaming).
   * @return {string} HTML seguro.
   * @llmdoc Varre linha a linha; bloco de código sem cerca de fechamento é renderizado até o fim do texto.
   *         Tabela só é reconhecida quando a linha separadora já chegou.
   */
  function renderizar(texto) {
    const linhas = String(texto || '').replace(/\r\n?/g, '\n').split('\n');
    const saida = [];
    let paragrafo = [];
    let lista = null;

    /**
     * Emite o parágrafo acumulado, se houver.
     *
     * @return {void}
     * @llmdoc Linhas consecutivas do parágrafo viram um `<p>` com `<br>` entre elas.
     */
    function fecharParagrafo() {
      if (paragrafo.length) {
        saida.push('<p>' + paragrafo.map(renderizarEmLinha).join('<br>') + '</p>');
        paragrafo = [];
      }
    }
    /**
     * Emite a lista acumulada, se houver.
     *
     * @return {void}
     * @llmdoc Gera `<ul>` ou `<ol>` (preservando `start="N"` quando o primeiro item não começa em 1).
     */
    function fecharLista() {
      if (lista) {
        const abertura = lista.tipo === 'ol' && lista.inicio !== 1
          ? '<ol start="' + lista.inicio + '">'
          : '<' + lista.tipo + '>';
        saida.push(abertura + lista.itens.map(function (item) {
          return '<li>' + renderizarEmLinha(item) + '</li>';
        }).join('') + '</' + lista.tipo + '>');
        lista = null;
      }
    }

    for (let i = 0; i < linhas.length; i++) {
      const linha = linhas[i];
      const cerca = linha.match(/^\s*(```|~~~)\s*([\w+#.-]*)\s*$/);
      if (cerca) {
        fecharParagrafo();
        fecharLista();
        const codigo = [];
        let j = i + 1;
        while (j < linhas.length && !new RegExp('^\\s*' + cerca[1] + '\\s*$').test(linhas[j])) {
          codigo.push(linhas[j]);
          j++;
        }
        saida.push(montarBlocoCodigo(cerca[2], codigo.join('\n')));
        i = j;
        continue;
      }
      if (/^\s*$/.test(linha)) {
        fecharParagrafo();
        fecharLista();
        continue;
      }
      if (linha.includes('|') && i + 1 < linhas.length && SEPARADOR_TABELA.test(linhas[i + 1]) &&
          (linhas[i + 1].includes('|') || linha.trim().startsWith('|'))) {
        fecharParagrafo();
        fecharLista();
        const corpo = [];
        let j = i + 2;
        while (j < linhas.length && linhas[j].includes('|') && !/^\s*$/.test(linhas[j])) {
          corpo.push(linhas[j]);
          j++;
        }
        saida.push(montarTabela(linha, linhas[i + 1], corpo));
        i = j - 1;
        continue;
      }
      const titulo = linha.match(/^(#{1,6})\s+(.*)$/);
      if (titulo) {
        fecharParagrafo();
        fecharLista();
        const nivel = Math.min(titulo[1].length, 4);
        saida.push('<h' + nivel + '>' + renderizarEmLinha(titulo[2]) + '</h' + nivel + '>');
        continue;
      }
      if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(linha)) {
        fecharParagrafo();
        fecharLista();
        saida.push('<hr>');
        continue;
      }
      const citacao = linha.match(/^\s*>\s?(.*)$/);
      if (citacao) {
        fecharParagrafo();
        fecharLista();
        saida.push('<blockquote>' + renderizarEmLinha(citacao[1]) + '</blockquote>');
        continue;
      }
      const itemNaoOrdenado = linha.match(/^\s*[-*+]\s+(.*)$/);
      const itemOrdenado = linha.match(/^\s*(\d+)[.)]\s+(.*)$/);
      if (itemNaoOrdenado || itemOrdenado) {
        fecharParagrafo();
        const tipo = itemOrdenado ? 'ol' : 'ul';
        if (lista && lista.tipo !== tipo) {
          fecharLista();
        }
        if (!lista) {
          const inicio = itemOrdenado ? parseInt(itemOrdenado[1], 10) : 1;
          lista = { tipo: tipo, inicio: Number.isFinite(inicio) ? inicio : 1, itens: [] };
        }
        lista.itens.push(itemOrdenado ? itemOrdenado[2] : itemNaoOrdenado[1]);
        continue;
      }
      if (lista && /^\s{2,}\S/.test(linha)) {
        lista.itens[lista.itens.length - 1] += ' ' + linha.trim();
        continue;
      }
      fecharLista();
      paragrafo.push(linha);
    }
    fecharParagrafo();
    fecharLista();
    return saida.join('');
  }

  /**
   * Divide um texto Markdown em blocos completos fechados (prefixo imutável) e uma cauda ativa em crescimento.
   *
   * @param {string} texto Texto Markdown acumulado durante o streaming.
   * @return {{blocos: Array<string>, cauda: string}} Lista de trechos de blocos completos já fechados e o bloco
   *         final ainda aberto (que muda a cada quadro).
   * @llmdoc Permite renderização incremental `O(1)` amortizada durante o streaming em `chat.js`: blocos já fechados
   *         (fora de cercas ` ``` `/`~~~` e fora de tabelas) não são reparseados nem removidos do DOM.
   */
  function dividirBlocos(texto) {
    const linhas = String(texto || '').replace(/\r\n?/g, '\n').split('\n');
    const blocos = [];
    let inicioBloco = 0;
    let cercaAberta = null;

    for (let i = 0; i < linhas.length; i++) {
      const linha = linhas[i];
      if (cercaAberta !== null) {
        if (new RegExp('^\\s*' + cercaAberta + '\\s*$').test(linha)) {
          cercaAberta = null;
          // Se há pelo menos uma linha depois da cerca fechada, este bloco já é imutável.
          if (i + 1 < linhas.length) {
            const trecho = linhas.slice(inicioBloco, i + 1).join('\n');
            if (trecho.trim()) blocos.push(trecho);
            inicioBloco = i + 1;
          }
        }
        continue;
      }
      const mCerca = linha.match(/^\s*(```|~~~)\s*([\w+#.-]*)\s*$/);
      if (mCerca) {
        // Só fecha o bloco anterior e abre a cerca quando a linha da cerca já terminou com '\n',
        // evitando fechamento prematuro caso cheguem tokens na mesma linha parcial.
        if (i + 1 < linhas.length) {
          if (i > inicioBloco) {
            const antes = linhas.slice(inicioBloco, i).join('\n');
            if (antes.trim()) blocos.push(antes);
            inicioBloco = i;
          }
          cercaAberta = mCerca[1];
        }
        continue;
      }
      if (/^\s*$/.test(linha)) {
        // Linha em branco só fecha o bloco quando há pelo menos uma linha seguinte (`i + 1 < linhas.length`):
        // um texto parcial terminado em '\n' gera uma última linha vazia ainda em formação no streaming.
        if (i + 1 < linhas.length) {
          if (i > inicioBloco) {
            const trecho = linhas.slice(inicioBloco, i).join('\n');
            if (trecho.trim()) blocos.push(trecho);
          }
          inicioBloco = i + 1;
        }
      }
    }

    const cauda = inicioBloco < linhas.length ? linhas.slice(inicioBloco).join('\n') : '';
    return { blocos: blocos, cauda: cauda };
  }

  window.RenderizadorMarkdown = {
    renderizar: renderizar,
    dividirBlocos: dividirBlocos,
    escaparHTML: escaparHTML
  };
})();
