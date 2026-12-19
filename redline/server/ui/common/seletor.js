/**
 * @file Seletor dropdown customizado do REDLINE, comum ao painel (`GET /`) e ao chat (`GET /chat`), substituindo os
 * `<select>` nativos de modelo e de perfil por um menu acessível e estilizado na paleta dos dois temas.
 *
 * Responsabilidades:
 * - Montar o botão gatilho (`aria-haspopup="listbox"`) com ponto indicador opcional, rótulo truncado e seta.
 * - Renderizar o menu flutuante (`role="listbox"`) em portal direto no `document.body`, evitando recorte ou armadilha
 *   de `position: fixed` causada por `backdrop-filter` e `overflow: hidden` nos cabeçalhos.
 * - Suportar listas simples ou agrupadas por modelo, preservando o DOM aberto entre tiques periódicos de SSE/polling
 *   quando a assinatura das opções não mudou.
 * - Prover navegação completa por teclado (`ArrowDown`, `ArrowUp`, `Home`, `End`, `Enter`, `Space`, `Tab` e `Escape`)
 *   e fechamento automático ao clicar fora, redimensionar ou desabilitar o controle.
 *
 * @package redline.server.front.comum
 * @llmdoc Exposto em `window.SeletorREDLINE`. Textos visíveis vêm dos chamadores em inglês (superfície pública
 *         REDLINE); identificadores e comentários em português. Nenhum dado do servidor passa por `innerHTML`: tudo é
 *         criado via `document.createElement` / `createElementNS` e preenchido com `textContent`.
 */
'use strict';

(() => {
  const NS_SVG = 'http://www.w3.org/2000/svg';
  const instancias = new Set();
  let abertoAtual = null;
  let contadorMenu = 0;

  /**
   * Cria um ícone SVG vetorial da seta do gatilho.
   * @returns {SVGElement} Elemento `<svg>` da seta.
   * @llmdoc Ícone leve inline sem depender de sprite externo.
   */
  function criarIconeSeta() {
    const svg = document.createElementNS(NS_SVG, 'svg');
    svg.setAttribute('class', 'seletor-redline-seta');
    svg.setAttribute('viewBox', '0 0 12 12');
    svg.setAttribute('aria-hidden', 'true');
    const traco = document.createElementNS(NS_SVG, 'path');
    traco.setAttribute('d', 'M2.5 4.5L6 8l3.5-3.5');
    svg.appendChild(traco);
    return svg;
  }

  /**
   * Cria o ícone SVG de confirmação (`✓`) exibido ao lado da opção ativa.
   * @returns {SVGElement} Elemento `<svg>` do check.
   * @llmdoc Visibilidade controlada por CSS via `[aria-selected="true"]`.
   */
  function criarIconeMarca() {
    const svg = document.createElementNS(NS_SVG, 'svg');
    svg.setAttribute('class', 'seletor-redline-marca');
    svg.setAttribute('viewBox', '0 0 16 16');
    svg.setAttribute('aria-hidden', 'true');
    const traco = document.createElementNS(NS_SVG, 'path');
    traco.setAttribute('d', 'M3.2 8.4l3.1 3.1 6.5-6.8');
    svg.appendChild(traco);
    return svg;
  }

  /**
   * Normaliza uma entrada de opções (plana ou agrupada) no formato canônico `[{ rotulo, opcoes }]`.
   * @param {Array<Object>} entrada Lista de opções `{ valor, texto, ... }` ou grupos `{ rotulo, opcoes }`.
   * @returns {Array<{rotulo: string, opcoes: Array<{valor: string, texto: string, detalhe: string, dica: string, desligada: boolean}>}>} Grupos normalizados.
   * @llmdoc Garante strings seguras para serialização e comparação de assinatura sem mutar os objetos do chamador.
   */
  function normalizarGrupos(entrada) {
    if (!Array.isArray(entrada) || !entrada.length) return [];
    const ehAgrupado = entrada.some((item) => item && Array.isArray(item.opcoes));
    const bruto = ehAgrupado ? entrada : [{ rotulo: '', opcoes: entrada }];
    return bruto.map((grupo) => ({
      rotulo: grupo && typeof grupo.rotulo === 'string' ? grupo.rotulo : '',
      opcoes: Array.isArray(grupo && grupo.opcoes)
        ? grupo.opcoes.filter((o) => o && typeof o === 'object').map((o) => ({
          valor: o.valor !== undefined && o.valor !== null ? String(o.valor) : '',
          texto: o.texto !== undefined && o.texto !== null ? String(o.texto) : '',
          detalhe: typeof o.detalhe === 'string' ? o.detalhe : '',
          dica: typeof o.dica === 'string' ? o.dica : '',
          desligada: Boolean(o.desligada),
        }))
        : [],
    })).filter((grupo) => grupo.opcoes.length > 0);
  }

  /**
   * Fecha qualquer menu dropdown atualmente aberto na página.
   * @param {{devolverFoco?: boolean}} [opcoes] Se `devolverFoco` for verdadeiro, devolve o foco ao gatilho.
   * @returns {void}
   * @llmdoc Garante que no máximo um menu flutuante fique visível por vez.
   */
  function fecharTodos(opcoes) {
    if (abertoAtual) abertoAtual.fechar(opcoes);
  }

  /**
   * Informa se há algum menu dropdown aberto no momento.
   * @returns {boolean} `true` quando um seletor está expandido.
   * @llmdoc Permite coordenar atalhos globais como `Escape`.
   */
  function algumAberto() {
    return abertoAtual !== null;
  }

  window.addEventListener('pointerdown', (evento) => {
    if (!abertoAtual) return;
    const alvo = evento.target;
    if (abertoAtual.conteiner.contains(alvo) || abertoAtual.menu.contains(alvo)) return;
    abertoAtual.fechar({ devolverFoco: false });
  }, true);

  window.addEventListener('keydown', (evento) => {
    if (!abertoAtual) return;
    if (window.ModalREDLINE && typeof window.ModalREDLINE.aberto === 'function' && window.ModalREDLINE.aberto()) {
      abertoAtual.fechar({ devolverFoco: false });
      return;
    }
    if (evento.key === 'Escape') {
      evento.preventDefault();
      evento.stopPropagation();
      abertoAtual.fechar({ devolverFoco: true });
    }
  }, true);

  window.addEventListener('resize', () => {
    if (abertoAtual) abertoAtual.reposicionar();
  });

  window.addEventListener('scroll', (evento) => {
    if (!abertoAtual) return;
    if (evento.target && abertoAtual.menu.contains(evento.target)) return;
    abertoAtual.reposicionar();
  }, true);

  /**
   * Cria e vincula um seletor customizado dentro de `conteiner`.
   * @param {HTMLElement} conteiner Elemento hospedeiro (ex.: `#selo-modelo`, `#topo-modelo`).
   * @param {{ariaLabel?: string, comPonto?: boolean, textoVazio?: string, larguraMinMenu?: number, aoEscolher?: function(string): void}} [config] Opções do seletor.
   * @returns {{definirOpcoes: function(Array): void, definirValor: function(string, string=): void, obterValor: function(): string,
   *           definirDesabilitado: function(boolean): void, definirEstadoVisual: function(Object): void,
   *           estaAberto: function(): boolean, fechar: function(Object=): void, reposicionar: function(): void,
   *           destruir: function(): void}} Controlador da instância criada.
   * @throws {Error} Quando `conteiner` não é um elemento DOM válido.
   * @llmdoc Substitui integralmente o `<select>` nativo mantendo semântica ARIA (`listbox` / `option`).
   */
  function criar(conteiner, config = {}) {
    if (!conteiner || !(conteiner instanceof HTMLElement)) {
      throw new Error('Conteiner inválido para SeletorREDLINE.criar');
    }
    contadorMenu += 1;
    const idMenu = `seletor-redline-menu-${contadorMenu}`;
    const textoVazio = typeof config.textoVazio === 'string' ? config.textoVazio : '—';
    const comPonto = config.comPonto !== undefined ? Boolean(config.comPonto) : conteiner.dataset.comPonto === 'sim';
    const larguraMinMenu = Number.isFinite(config.larguraMinMenu) ? config.larguraMinMenu : 220;
    const aoEscolher = typeof config.aoEscolher === 'function' ? config.aoEscolher : null;

    conteiner.classList.add('seletor-redline');
    conteiner.textContent = '';

    const gatilho = document.createElement('button');
    gatilho.type = 'button';
    gatilho.className = 'seletor-redline-gatilho';
    gatilho.setAttribute('aria-haspopup', 'listbox');
    gatilho.setAttribute('aria-expanded', 'false');
    gatilho.setAttribute('aria-controls', idMenu);
    const rotuloAria = config.ariaLabel || conteiner.getAttribute('aria-label') || conteiner.dataset.ariaLabel || '';
    if (rotuloAria) {
      conteiner.removeAttribute('aria-label');
    }

    if (comPonto) {
      const ponto = document.createElement('span');
      ponto.className = 'seletor-redline-ponto';
      ponto.setAttribute('aria-hidden', 'true');
      gatilho.appendChild(ponto);
    }

    const textoGatilho = document.createElement('span');
    textoGatilho.className = 'seletor-redline-texto';
    textoGatilho.textContent = textoVazio;
    if (rotuloAria) {
      gatilho.setAttribute('aria-label', `${rotuloAria}: ${textoVazio}`);
    }
    gatilho.appendChild(textoGatilho);
    gatilho.appendChild(criarIconeSeta());
    conteiner.appendChild(gatilho);

    const menu = document.createElement('div');
    menu.id = idMenu;
    menu.className = 'seletor-redline-menu';
    menu.setAttribute('role', 'listbox');
    if (rotuloAria) menu.setAttribute('aria-label', rotuloAria);
    menu.tabIndex = -1;
    menu.hidden = true;
    document.body.appendChild(menu);

    let gruposAtuais = [];
    let opcoesPlanas = [];
    let opcoesBotoes = [];
    let assinaturaAtual = '';
    let valorAtual = '';
    let textoFallbackAtual = '';
    let aberto = false;

    /**
     * Calcula e aplica a posição fixa do menu flutuante na viewport, evitando corte nas bordas da janela.
     * @returns {void}
     * @llmdoc Abre abaixo do gatilho por padrão e inverte para cima quando falta altura inferior.
     */
    function reposicionar() {
      if (!aberto || menu.hidden) return;
      const ret = gatilho.getBoundingClientRect();
      const largJanela = window.innerWidth || document.documentElement.clientWidth || 1024;
      const altJanela = window.innerHeight || document.documentElement.clientHeight || 768;
      if (ret.width === 0 && ret.height === 0) return;
      if (ret.bottom <= 0 || ret.top >= altJanela || ret.right <= 0 || ret.left >= largJanela) {
        fechar({ devolverFoco: false });
        return;
      }

      const largMax = Math.max(160, Math.min(360, largJanela - 16));
      const largMin = Math.min(largMax, Math.max(Math.round(ret.width), larguraMinMenu));
      menu.style.minWidth = `${largMin}px`;
      menu.style.maxWidth = `${largMax}px`;
      menu.style.maxHeight = `${Math.max(140, Math.min(360, altJanela - 24))}px`;

      const medido = menu.getBoundingClientRect();
      const largMenu = medido.width || largMin;
      const altMenu = medido.height || 180;

      const espacoAbaixo = altJanela - ret.bottom - 10;
      const espacoAcima = ret.top - 10;
      const abrirAcima = espacoAbaixo < Math.min(altMenu, 220) && espacoAcima > espacoAbaixo;

      if (abrirAcima) {
        const altDisp = Math.max(120, Math.min(360, espacoAcima - 4));
        menu.style.maxHeight = `${altDisp}px`;
        const altFinal = Math.min(altMenu, altDisp);
        menu.style.top = `${Math.max(8, Math.round(ret.top - altFinal - 6))}px`;
      } else {
        const altDisp = Math.max(120, Math.min(360, espacoAbaixo - 4));
        menu.style.maxHeight = `${altDisp}px`;
        menu.style.top = `${Math.max(8, Math.round(ret.bottom + 6))}px`;
      }

      const esq = Math.max(8, Math.min(Math.round(ret.left), Math.round(largJanela - largMenu - 8)));
      menu.style.left = `${esq}px`;
    }

    /**
     * Sincroniza o rótulo do gatilho e o atributo `aria-selected` das opções com `valorAtual`.
     * @returns {void}
     * @llmdoc Nunca fecha o menu aberto, permitindo atualizações suaves durante sondagem periódica.
     */
    function sincronizarSelecaoVisual() {
      let encontrada = null;
      for (let i = 0; i < opcoesPlanas.length; i += 1) {
        const op = opcoesPlanas[i];
        const btn = opcoesBotoes[i];
        const selecionada = op.valor === valorAtual && valorAtual !== '';
        if (selecionada && !encontrada) encontrada = op;
        if (btn) btn.setAttribute('aria-selected', selecionada ? 'true' : 'false');
      }
      if (encontrada) {
        textoGatilho.textContent = encontrada.texto;
      } else if (textoFallbackAtual) {
        textoGatilho.textContent = textoFallbackAtual;
      } else if (opcoesPlanas.length === 1 && opcoesPlanas[0].valor === '') {
        textoGatilho.textContent = opcoesPlanas[0].texto || textoVazio;
      } else {
        textoGatilho.textContent = valorAtual || textoVazio;
      }
      if (rotuloAria) {
        gatilho.setAttribute('aria-label', `${rotuloAria}: ${textoGatilho.textContent}`);
      }
    }

    /**
     * Devolve os índices dos botões habilitados no menu atual.
     * @returns {Array<number>} Lista ordenada de índices navegáveis.
     * @llmdoc Filtra opções com `disabled === true`.
     */
    function indicesHabilitados() {
      const lista = [];
      for (let i = 0; i < opcoesBotoes.length; i += 1) {
        if (!opcoesBotoes[i].disabled) lista.push(i);
      }
      return lista;
    }

    /**
     * Move o foco de teclado para o botão de opção em `indice`.
     * @param {number} indice Índice em `opcoesBotoes`.
     * @returns {void}
     * @llmdoc Garante que a opção focada fique visível dentro da área rolável do menu.
     */
    function focarOpcao(indice) {
      const btn = opcoesBotoes[indice];
      if (!btn || btn.disabled) return;
      btn.focus({ preventScroll: true });
      if (typeof btn.scrollIntoView === 'function') {
        btn.scrollIntoView({ block: 'nearest' });
      }
    }

    /**
     * Fecha o menu desta instância.
     * @param {{devolverFoco?: boolean}} [opcoes] Se `devolverFoco` for verdadeiro, foca o gatilho após fechar.
     * @returns {void}
     * @llmdoc Limpa `abertoAtual` quando esta instância era a ativa.
     */
    function fechar(opcoes = {}) {
      if (!aberto) return;
      aberto = false;
      menu.hidden = true;
      delete conteiner.dataset.aberto;
      gatilho.setAttribute('aria-expanded', 'false');
      if (abertoAtual === controlador) abertoAtual = null;
      if (opcoes.devolverFoco && !gatilho.disabled) {
        gatilho.focus({ preventScroll: true });
      }
    }

    /**
     * Abre o menu flutuante desta instância e posiciona o foco na opção selecionada (ou na primeira/última).
     * @param {'selecionada'|'primeira'|'ultima'} [alvoFoco='selecionada'] Qual opção focar ao abrir.
     * @returns {void}
     * @llmdoc Fecha antes qualquer outro seletor aberto e recusa abrir se o gatilho estiver desabilitado ou vazio.
     */
    function abrir(alvoFoco = 'selecionada') {
      if (gatilho.disabled || !opcoesBotoes.length) return;
      if (window.ModalREDLINE && typeof window.ModalREDLINE.aberto === 'function' && window.ModalREDLINE.aberto()) return;
      if (abertoAtual && abertoAtual !== controlador) {
        abertoAtual.fechar({ devolverFoco: false });
      }
      aberto = true;
      abertoAtual = controlador;
      conteiner.dataset.aberto = 'sim';
      gatilho.setAttribute('aria-expanded', 'true');
      menu.hidden = false;
      reposicionar();

      const hab = indicesHabilitados();
      if (!hab.length) return;
      let idx = -1;
      if (alvoFoco === 'ultima') {
        idx = hab[hab.length - 1];
      } else if (alvoFoco === 'primeira') {
        idx = hab[0];
      } else {
        const atualIdx = opcoesPlanas.findIndex((o, i) => o.valor === valorAtual && !opcoesBotoes[i].disabled);
        idx = atualIdx >= 0 ? atualIdx : hab[0];
      }
      focarOpcao(idx);
    }

    /**
     * Trata a escolha de uma opção pelo clique ou teclado.
     * @param {number} indice Índice da opção escolhida em `opcoesPlanas`.
     * @returns {void}
     * @llmdoc Devolve sempre o foco ao gatilho antes de disparar `aoEscolher`, garantindo que o modal aberto pela ação
     *         guarde o gatilho como `focoAnterior` e devolva o foco a ele ao fechar ou cancelar.
     */
    function escolherOpcao(indice) {
      const op = opcoesPlanas[indice];
      const btn = opcoesBotoes[indice];
      if (!op || !btn || btn.disabled) return;
      const mudou = op.valor !== valorAtual;
      fechar({ devolverFoco: true });
      if (mudou && aoEscolher) {
        aoEscolher(op.valor);
      }
    }

    /**
     * Reconstrói os elementos DOM do menu a partir de `gruposAtuais`.
     * @returns {void}
     * @llmdoc Executado somente quando a assinatura serializada de `gruposAtuais` muda; se o menu estiver aberto,
     *         restaura o foco na opção correspondente (ou fecha caso nenhuma opção siga habilitada).
     */
    function reconstruirMenuDOM() {
      const focoDentroMenu = aberto && menu.contains(document.activeElement);
      const idxFocadoAntes = focoDentroMenu ? opcoesBotoes.indexOf(document.activeElement) : -1;
      const valorFocadoAntes = idxFocadoAntes >= 0 && opcoesPlanas[idxFocadoAntes]
        ? opcoesPlanas[idxFocadoAntes].valor
        : null;
      menu.textContent = '';
      opcoesPlanas = [];
      opcoesBotoes = [];

      gruposAtuais.forEach((grupo, idxGrupo) => {
        let hospedeiro = menu;
        if (grupo.rotulo) {
          const caixaGrupo = document.createElement('div');
          caixaGrupo.className = 'seletor-redline-caixa-grupo' + (idxGrupo > 0 ? ' seletor-redline-grupo-divisor' : '');
          caixaGrupo.setAttribute('role', 'group');
          const idRotulo = `${idMenu}-grp-${idxGrupo}`;
          caixaGrupo.setAttribute('aria-labelledby', idRotulo);
          const cab = document.createElement('div');
          cab.id = idRotulo;
          cab.className = 'seletor-redline-grupo';
          cab.setAttribute('role', 'presentation');
          cab.textContent = grupo.rotulo;
          caixaGrupo.appendChild(cab);
          menu.appendChild(caixaGrupo);
          hospedeiro = caixaGrupo;
        }
        grupo.opcoes.forEach((op) => {
          const idxOpcao = opcoesPlanas.length;
          opcoesPlanas.push(op);

          const btn = document.createElement('button');
          btn.type = 'button';
          btn.id = `${idMenu}-op-${idxOpcao}`;
          btn.className = 'seletor-redline-opcao';
          btn.setAttribute('role', 'option');
          btn.setAttribute('aria-selected', op.valor === valorAtual && valorAtual !== '' ? 'true' : 'false');
          btn.disabled = op.desligada;
          if (op.dica) btn.title = op.dica;

          const corpo = document.createElement('span');
          corpo.className = 'seletor-redline-opcao-corpo';
          const linhaTexto = document.createElement('span');
          linhaTexto.className = 'seletor-redline-opcao-texto';
          linhaTexto.textContent = op.texto;
          corpo.appendChild(linhaTexto);

          if (op.detalhe) {
            const linhaDetalhe = document.createElement('span');
            linhaDetalhe.className = 'seletor-redline-opcao-detalhe';
            linhaDetalhe.textContent = op.detalhe;
            corpo.appendChild(linhaDetalhe);
          }

          btn.appendChild(corpo);
          btn.appendChild(criarIconeMarca());
          btn.addEventListener('click', () => escolherOpcao(idxOpcao));
          hospedeiro.appendChild(btn);
          opcoesBotoes.push(btn);
        });
      });

      sincronizarSelecaoVisual();
      if (aberto) {
        const hab = indicesHabilitados();
        if (!hab.length) {
          fechar({ devolverFoco: false });
          return;
        }
        reposicionar();
        if (aberto && (focoDentroMenu || document.activeElement === document.body)) {
          let idxNovo = -1;
          if (valorFocadoAntes !== null) {
            idxNovo = opcoesPlanas.findIndex((o, i) => o.valor === valorFocadoAntes && !opcoesBotoes[i].disabled);
          }
          if (idxNovo < 0) {
            idxNovo = opcoesPlanas.findIndex((o, i) => o.valor === valorAtual && !opcoesBotoes[i].disabled);
          }
          focarOpcao(idxNovo >= 0 ? idxNovo : hab[0]);
        }
      }
    }

    gatilho.addEventListener('click', () => {
      if (aberto) fechar({ devolverFoco: true });
      else abrir('selecionada');
    });

    gatilho.addEventListener('keydown', (evento) => {
      if (gatilho.disabled) return;
      if (evento.key === 'ArrowDown') {
        evento.preventDefault();
        abrir('selecionada');
      } else if (evento.key === 'ArrowUp') {
        evento.preventDefault();
        abrir('ultima');
      }
    });

    menu.addEventListener('keydown', (evento) => {
      if (!aberto) return;
      const hab = indicesHabilitados();
      if (!hab.length) return;
      const atualEl = document.activeElement;
      const posAtual = hab.indexOf(opcoesBotoes.indexOf(atualEl));

      if (evento.key === 'ArrowDown') {
        evento.preventDefault();
        const prox = posAtual >= 0 ? hab[(posAtual + 1) % hab.length] : hab[0];
        focarOpcao(prox);
      } else if (evento.key === 'ArrowUp') {
        evento.preventDefault();
        const ant = posAtual >= 0 ? hab[(posAtual - 1 + hab.length) % hab.length] : hab[hab.length - 1];
        focarOpcao(ant);
      } else if (evento.key === 'Home') {
        evento.preventDefault();
        focarOpcao(hab[0]);
      } else if (evento.key === 'End') {
        evento.preventDefault();
        focarOpcao(hab[hab.length - 1]);
      } else if (evento.key === 'Tab') {
        fechar({ devolverFoco: true });
      }
    });

    /**
     * Atualiza a lista de opções (planas ou agrupadas), preservando o DOM caso a assinatura não tenha mudado.
     * @param {Array<Object>} itens Opções planas ou grupos `{ rotulo, opcoes }`.
     * @returns {void}
     * @llmdoc Seguro para ser invocado a 1 Hz pelo SSE sem piscar nem fechar o menu aberto.
     */
    function definirOpcoes(itens) {
      const normalizados = normalizarGrupos(itens);
      const assinatura = JSON.stringify(normalizados);
      if (assinatura === assinaturaAtual) return;
      assinaturaAtual = assinatura;
      gruposAtuais = normalizados;
      reconstruirMenuDOM();
    }

    /**
     * Define o valor selecionado exibido no gatilho e marcado no menu.
     * @param {string|null|undefined} valor Valor canônico da opção ativa.
     * @param {string} [textoFallback] Rótulo de contingência quando `valor` ainda não consta na lista de opções.
     * @returns {void}
     * @llmdoc Não dispara `aoEscolher` nem fecha o menu caso esteja aberto.
     */
    function definirValor(valor, textoFallback = '') {
      valorAtual = valor !== undefined && valor !== null ? String(valor) : '';
      textoFallbackAtual = typeof textoFallback === 'string' ? textoFallback : '';
      sincronizarSelecaoVisual();
    }

    /**
     * Retorna o valor selecionado atual.
     * @returns {string} Valor atual.
     * @llmdoc Leitura síncrona do estado da instância.
     */
    function obterValor() {
      return valorAtual;
    }

    /**
     * Habilita ou desabilita o botão gatilho, fechando o menu caso esteja aberto e passe a ficar desabilitado.
     * @param {boolean} desabilitado `true` para travar o controle.
     * @returns {void}
     * @llmdoc Fecha sem roubar foco (`devolverFoco: false`) quando o estado muda assincronamente via SSE.
     */
    function definirDesabilitado(desabilitado) {
      const travado = Boolean(desabilitado);
      if (travado && aberto) fechar({ devolverFoco: false });
      gatilho.disabled = travado;
      conteiner.dataset.desabilitado = travado ? 'sim' : 'nao';
    }

    /**
     * Atualiza atributos visuais auxiliares (`trocando`, `catalogado`, `ponto`, `titulo`) do seletor.
     * @param {{trocando?: boolean, catalogado?: boolean, ponto?: string, titulo?: string}} [visual] Estado visual.
     * @returns {void}
     * @llmdoc Mantém o tooltip apenas no botão gatilho para não duplicar dicas nativas.
     */
    function definirEstadoVisual(visual = {}) {
      if (visual.trocando !== undefined) {
        conteiner.dataset.trocando = visual.trocando ? 'sim' : 'nao';
      }
      if (visual.catalogado !== undefined) {
        conteiner.dataset.catalogado = visual.catalogado ? 'sim' : 'nao';
      }
      if (visual.ponto !== undefined) {
        conteiner.dataset.ponto = visual.ponto || 'padrao';
      }
      if (visual.titulo !== undefined) {
        gatilho.title = visual.titulo || '';
        conteiner.removeAttribute('title');
      }
    }

    /**
     * Informa se o menu desta instância está aberto.
     * @returns {boolean} `true` quando expandido.
     * @llmdoc Usado em testes e coordenação de UI.
     */
    function estaAberto() {
      return aberto;
    }

    /**
     * Remove o menu do `document.body` e desregistra a instância.
     * @returns {void}
     * @llmdoc Limpeza explícita caso o contêiner seja descartado dinamicamente.
     */
    function destruir() {
      fechar({ devolverFoco: false });
      menu.remove();
      instancias.delete(controlador);
    }

    const controlador = {
      conteiner,
      gatilho,
      menu,
      definirOpcoes,
      definirValor,
      obterValor,
      definirDesabilitado,
      definirEstadoVisual,
      estaAberto,
      fechar,
      reposicionar,
      destruir,
    };

    instancias.add(controlador);
    return controlador;
  }

  window.SeletorREDLINE = Object.freeze({
    criar,
    fecharTodos,
    algumAberto,
  });
})();
