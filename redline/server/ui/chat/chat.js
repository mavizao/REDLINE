/**
 * Comportamento da interface de chat do REDLINE (`GET /chat`).
 *
 * Responsabilidades:
 * - Guardar conversas múltiplas no `localStorage`, cada uma com prompt de sistema e parâmetros próprios
 *   (`max_tokens`, temperatura, sequências de parada e preferência de raciocínio), listadas na lateral por data;
 *   raciocínio e limite de saída também têm seletores rápidos abaixo do compositor.
 * - Mostrar o raciocínio recolhido à parte da resposta, no fluxo e no histórico, lendo o `reasoning_content` que o
 *   servidor já separa; ao motor volta só a resposta final de cada turno.
 * - Enviar `POST /v1/chat/completions` com `stream: true` e `stream_options.include_usage`, lendo o SSE
 *   pelo `ReadableStream` do `fetch` e renderizando o texto em Markdown seguro conforme chega.
 * - Oferecer parar (botão ou Esc; aborta o `fetch`), regenerar a última resposta e editar a última mensagem do usuário.
 * - Mostrar as taxas de prefill e decode informadas pelo motor numa linha discreta por resposta, com os detalhes
 *   recolhidos; consultar `GET /api/estado` para o estado do motor e o progresso do prefill.
 * - Rolar sozinho só enquanto o usuário está no fim da conversa, com botão para voltar às mais recentes.
 * - Fazer o compositor crescer com o texto; Enter envia e Shift+Enter quebra a linha.
 * - Alternar o tema claro e escuro.
 * - Com `?demo=1`, carregar conversas fictícias em memória e simular o fluxo SSE localmente, sem chamar o backend
 *   de geração nem gravar no `localStorage`.
 * - Mostrar todo texto visível em inglês, com números e datas no padrão `en-US` (superfície pública REDLINE).
 * - Mostrar sempre o perfil de vagas e contexto ativo ao lado do modelo e deixar trocá-lo pelo seletor de perfil (a
 *   mesma troca de produção do seletor de modelo), com confirmação e progresso no modal comum, e a partida do motor
 *   visível enquanto a troca do perfil carregado abre depois de o servidor reiniciar.
 * - Confirmar a exclusão de uma conversa no mesmo modal comum, sem caixa nativa do navegador.
 *
 * @package redline.server.front.chat
 * @llmdoc Script sem dependências além de `markdown.js` (`window.RenderizadorMarkdown`), do seletor comum
 *         `../common/seletor.js` (`window.SeletorREDLINE`) e do modal comum `../common/modal.js`
 *         (`window.ModalREDLINE`), que cuida da confirmação, do POST e do progresso da troca. As chaves do
 *         `localStorage` continuam `redline.*`, para não perder o histórico e o tema já gravados.
 */
(function () {
  'use strict';

  const CHAVE_CONVERSAS = 'redline.chat.conversas';
  const CHAVE_ATIVA = 'redline.chat.ativa';
  const CHAVE_TEMA = 'redline.tema';
  const CHAVE_VERSAO_PADROES = 'redline.chat.versao_padroes';
  const VERSAO_PADROES_ATUAL = '2';
  const SAIDA_MAXIMA = 32000;
  const MAX_TOKENS_PADRAO_LEGADO = 1024;
  const TEMPERATURA_PADRAO_LEGADA = 0.0;
  const TEMPERATURA_PADRAO_THINKING = 1.0;
  const TEMPERATURA_PADRAO_NAO_THINKING = 0.7;
  const PARAMETROS_PADRAO = {
    sistema: '',
    max_tokens: 16384,
    temperatura: TEMPERATURA_PADRAO_NAO_THINKING,
    temperatura_personalizada: false,
    parar: []
  };
  const TITULO_PADRAO = 'New chat';
  const TITULO_PADRAO_LEGADO = 'Nova conversa';
  const LOCALIDADE = 'en-US';
  const ROTULOS_MODO_MOTOR = {
    sessao_continua: 'continuous session',
    troca_por_requisicao: 'session per request',
    sessao_aberta: 'open session',
    lote: 'batch'
  };
  const ROTULO_MODO_MOTOR_DESCONHECIDO = 'other';
  // Separador entre o ID do modelo e o ID do perfil no valor das opções do seletor de perfil (`<modelo>|<perfil>`):
  // nenhum ID de modelo do catálogo nem de perfil (`<vagas>x<contexto>`) tem esse caractere.
  const SEPARADOR_MODELO_PERFIL = '|';
  const INTERVALO_ESTADO_OCIOSO_MS = 3000;
  const INTERVALO_ESTADO_ATIVO_MS = 400;
  const DISTANCIA_FIM_PX = 80;
  const LARGURA_GAVETA = window.matchMedia('(max-width: 899px)');
  const ICONES = {
    copiar: '<rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h9"/>',
    regenerar: '<path d="M20 12a8 8 0 1 1-2.34-5.66"/><path d="M20 4v5h-5"/>',
    editar: '<path d="M4 20h4L19 9l-4-4L4 16v4z"/><path d="M13.5 6.5l4 4"/>',
    apagar: '<path d="M5 7h14M10 11v6M14 11v6M6 7l1 12a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-12M9 7V4h6v3"/>',
    alerta: '<path d="M12 4l9 16H3z"/><path d="M12 10v4M12 17v.5"/>'
  };
  const SUGESTOES = [
    ['Explain a concept', 'How does prefix caching work in a language model?',
      'Explain, with a simple example, how prefix caching works in language models.'],
    ['Write code', 'Python function that summarizes a CSV',
      'Write a Python function that reads a CSV and returns the mean of each numeric column.'],
    ['Compare options', 'Table with SQLite, PostgreSQL and MySQL',
      'Build a table comparing SQLite, PostgreSQL and MySQL for a small system.'],
    ['Review a text', 'Grammar, clarity and tone',
      'Review the following text, fixing the grammar and making it clearer:\n\n']
  ];
  const LIMITES_RAPIDOS = [1024, 2048, 4096, 8192, 16384, 32000];
  const DISTANCIA_FIM_RACIOCINIO_PX = 24;

  const renderizarMarkdown = window.RenderizadorMarkdown.renderizar;
  const dividirBlocosMarkdown = window.RenderizadorMarkdown.dividirBlocos;
  const estadoIncrementalDOM = new WeakMap();
  const elementos = {
    principal: document.getElementById('area-principal'),
    zonaSoltar: document.getElementById('zona-soltar'),
    mensagens: document.getElementById('mensagens'),
    rolagem: document.getElementById('rolagem-chat'),
    irFim: document.getElementById('ir-fim'),
    painelConversas: document.getElementById('painel-conversas'),
    veuLateral: document.getElementById('veu-lateral'),
    painelParametros: document.getElementById('painel-parametros'),
    tituloConversa: document.getElementById('titulo-conversa'),
    seloDemo: document.getElementById('selo-demo'),
    seloModelo: document.getElementById('selo-modelo'),
    seloPerfil: document.getElementById('selo-perfil'),
    resumoCache: document.getElementById('resumo-cache'),
    abrirConversas: document.getElementById('abrir-conversas'),
    abrirParametros: document.getElementById('abrir-parametros'),
    resumoParametros: document.getElementById('resumo-parametros'),
    rapidoRaciocinio: document.getElementById('rapido-raciocinio'),
    rapidoMaxTokens: document.getElementById('rapido-max-tokens'),
    lista: document.getElementById('lista-conversas'),
    entrada: document.getElementById('entrada'),
    compositor: document.getElementById('compositor'),
    botaoAnexar: document.getElementById('botao-anexar'),
    entradaArquivos: document.getElementById('entrada-arquivos'),
    listaAnexos: document.getElementById('lista-anexos'),
    erroAnexo: document.getElementById('erro-anexo'),
    atalhoTeclado: document.getElementById('atalho-teclado'),
    enviar: document.getElementById('botao-enviar'),
    parar: document.getElementById('botao-parar'),
    nova: document.getElementById('botao-nova'),
    tema: document.getElementById('botao-tema'),
    estadoMotor: document.getElementById('estado-motor'),
    estadoTexto: document.getElementById('estado-texto'),
    progresso: document.getElementById('progresso-motor'),
    progressoRotulo: document.getElementById('progresso-rotulo'),
    progressoTempo: document.getElementById('progresso-tempo'),
    progressoTrilho: document.getElementById('progresso-trilho'),
    progressoBarra: document.getElementById('progresso-barra'),
    sistema: document.getElementById('param-sistema'),
    maxTokens: document.getElementById('param-max-tokens'),
    raciocinio: document.getElementById('param-raciocinio'),
    temperatura: document.getElementById('param-temperatura'),
    saidaTemperatura: document.getElementById('saida-temperatura'),
    parada: document.getElementById('param-parar')
  };
  const TEXTO_ATALHOS = elementos.atalhoTeclado.innerHTML;
  const seletorModeloUI = elementos.seloModelo ? window.SeletorREDLINE.criar(elementos.seloModelo, {
    ariaLabel: 'Active model',
    comPonto: true,
    textoVazio: 'Qwen3.8-Flash-Next',
    larguraMinMenu: 240,
    aoEscolher: function (escolhido) {
      solicitarTrocaModelo(escolhido);
    }
  }) : null;
  const seletorPerfilUI = elementos.seloPerfil ? window.SeletorREDLINE.criar(elementos.seloPerfil, {
    ariaLabel: 'Slots and context profile',
    comPonto: false,
    textoVazio: 'Profile…',
    larguraMinMenu: 260,
    aoEscolher: function (escolhido) {
      const posicao = escolhido.indexOf(SEPARADOR_MODELO_PERFIL);
      if (posicao > 0) {
        solicitarTrocaModelo(escolhido.slice(0, posicao), escolhido.slice(posicao + 1));
      }
    }
  }) : null;
  const LIMITE_ANEXO_BYTES = 25 * 1024 * 1024;
  const LIMITE_MIDIA_BYTES = 24 * 1024 * 1024;
  const LIMITE_MIDIA_TOTAL_BYTES = 42 * 1024 * 1024;
  const ORCAMENTO_MIDIA_HISTORICO_BYTES = 32 * 1024 * 1024;
  const MIMES_IMAGEM = {
    'image/png': '.png',
    'image/jpeg': '.jpg',
    'image/jpg': '.jpg',
    'image/webp': '.webp',
    'image/gif': '.gif'
  };
  const EXTS_IMAGEM = {
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.webp': 'image/webp',
    '.gif': 'image/gif'
  };
  const MIMES_VIDEO = {
    'video/mp4': '.mp4',
    'video/webm': '.webm',
    'video/quicktime': '.mov'
  };
  const EXTS_VIDEO = {
    '.mp4': 'video/mp4',
    '.webm': 'video/webm',
    '.mov': 'video/quicktime'
  };

  const estado = {
    conversas: [],
    ativaId: null,
    controlador: null,
    gerando: false,
    envio: null,
    modelo: 'Qwen3.8-Flash-Next',
    modeloNome: 'Qwen3.8-Flash-Next',
    modeloAtivo: null,
    modeloConfirmado: false,
    familiaEsforco: 'qwen',
    raciocinioPadraoServidor: false,
    suportaMultimodal: false,
    multimodal: null,
    modelosCatalogo: [],
    perfilAtivo: null,
    trocaHabilitada: false,
    trocandoModelo: null,
    anexosPendentes: [],
    arrastandoProfundidade: 0,
    cachePrefixo: null,
    temporizadorEstado: null,
    editandoIndice: -1,
    colado: true,
    demo: new URLSearchParams(window.location.search).has('demo')
  };

  /**
   * Gera um identificador curto e único para conversas.
   *
   * @return {string} Identificador aleatório com prefixo de tempo.
   * @llmdoc Não precisa ser criptográfico; só distingue conversas no `localStorage`.
   */
  function gerarId() {
    return Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
  }

  /**
   * Cria um ícone SVG de traço a partir do catálogo `ICONES`.
   *
   * @param {string} nome Chave do ícone em `ICONES`.
   * @return {SVGElement} Ícone decorativo (`aria-hidden`).
   * @throws {Error} Quando o nome não existe no catálogo.
   * @llmdoc Os desenhos são constantes do próprio script; nenhum texto externo entra no `innerHTML`.
   */
  function criarIcone(nome) {
    if (!ICONES[nome]) {
      throw new Error('Unknown icon: ' + nome);
    }
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('aria-hidden', 'true');
    svg.classList.add('icone');
    svg.innerHTML = ICONES[nome];
    return svg;
  }

  /**
   * Calcula a temperatura oficial Qwen correspondente ao modo de raciocínio informado.
   *
   * @param {string|undefined} modoRaciocinio Preferência da conversa (`desligado`, esforço ou vazio).
   * @return {number} `1.0` com raciocínio ativo; `0.7` sem raciocínio.
   * @llmdoc Respeita `estado.raciocinioPadraoServidor` quando a conversa usa o padrão do servidor.
   */
  function temperaturaPadraoModo(modoRaciocinio) {
    const pensa = modoRaciocinio === 'desligado'
      ? false
      : (modoRaciocinio ? true : Boolean(estado.raciocinioPadraoServidor));
    return pensa ? TEMPERATURA_PADRAO_THINKING : TEMPERATURA_PADRAO_NAO_THINKING;
  }

  /**
   * Normaliza `max_tokens` para inteiro válido no intervalo `[1, SAIDA_MAXIMA]`.
   *
   * @param {number|string} valor Limite bruto lido da conversa ou do campo numérico.
   * @return {number} Inteiro limitado a `SAIDA_MAXIMA` (`32000`).
   * @llmdoc Impede gravar valores acima de `SAIDA_MAXIMA` que causariam erro HTTP 400 contínuo.
   */
  function normalizarMaxTokens(valor) {
    const inteiro = Math.trunc(Number(valor));
    if (!Number.isFinite(inteiro) || inteiro <= 0) {
      return PARAMETROS_PADRAO.max_tokens;
    }
    return Math.min(SAIDA_MAXIMA, inteiro);
  }

  /**
   * Indica se o modelo ativo pertence à família Mistral (vocabulário de esforço Tekken: `low`, `high`, `max`).
   *
   * @return {boolean} Verdadeiro quando o modelo ativo contém `mistral` no identificador, nome ou família.
   * @llmdoc Usado para adaptar os seletores de raciocínio e evitar envio de esforços incompatíveis ao motor.
   */
  function ehFamiliaMistral() {
    const ativoCoerente = estado.modeloAtivo && (!estado.modeloNome || estado.modeloAtivo.id === estado.modeloNome)
      ? estado.modeloAtivo
      : null;
    const candidatos = [
      estado.modeloNome,
      estado.modelo,
      ativoCoerente && ativoCoerente.id,
      ativoCoerente && ativoCoerente.name,
      ativoCoerente && ativoCoerente.ui_family
    ];
    return candidatos.some(function (valor) { return /mistral/i.test(String(valor || '')); });
  }

  /**
   * Normaliza o nível de esforço de raciocínio para os valores canônicos aceitos por `/v1/chat/completions`
   * (`''`, `'desligado'`, `'low'`, `'medium'`, `'xhigh'`).
   *
   * @param {string|undefined} modo Valor atual de `modo_raciocinio` (`''`, `'desligado'` ou esforço).
   * @return {string} Valor canônico aceito por `ESFORCOS_OPENAI`, preservando o mapeamento 1:1 no Tekken
   *                  (`low -> low`, `medium -> high`, `xhigh -> max`).
   * @llmdoc Evita envio de valores fora de `ESFORCOS_OPENAI` (ex.: `'max'` ou `'high'` convertendo para
   *         `'xhigh'`/`'medium'`), mantendo rótulos da família ativa (Mistral `Low/High/Max` vs Qwen
   *         `Low/Medium/Extra-high`) sem nunca gerar HTTP 400.
   */
  function mapearEsforcoModelo(modo) {
    const valor = typeof modo === 'string' ? modo : '';
    if (!valor || valor === 'desligado' || valor === 'low' || valor === 'medium' || valor === 'xhigh') {
      return valor;
    }
    if (valor === 'high') return 'medium';
    if (valor === 'max') return 'xhigh';
    return 'medium';
  }

  /**
   * Sincroniza os rótulos dos seletores de esforço de raciocínio com o modelo ativo e o padrão do servidor.
   *
   * @return {void}
   * @llmdoc Mantém os valores canônicos de fio (`low`/`medium`/`xhigh`) aceitos por `ESFORCOS_OPENAI` e traduzidos
   *         1:1 para Tekken no Mistral (`low`/`high`/`max`), trocando apenas os rótulos visíveis quando a família
   *         muda (sem fechar `<select>` aberto em sondagens periódicas).
   */
  function atualizarOpcoesRaciocinio() {
    const mistral = ehFamiliaMistral();
    const familia = mistral ? 'mistral' : 'qwen';
    const ligado = Boolean(estado.raciocinioPadraoServidor);
    const rotuloPadraoRapido = ligado ? 'Default (thinking)' : 'Default (no thinking)';
    const rotuloPadraoPainel = ligado ? 'Server default (on)' : 'Server default (off)';

    if (estado.familiaEsforco !== familia) {
      estado.familiaEsforco = familia;
      const opcoesRapido = mistral ? [
        ['', rotuloPadraoRapido],
        ['desligado', 'No thinking'],
        ['low', 'Low thinking'],
        ['medium', 'High thinking'],
        ['xhigh', 'Max thinking']
      ] : [
        ['', rotuloPadraoRapido],
        ['desligado', 'No thinking'],
        ['low', 'Low thinking'],
        ['medium', 'Medium thinking'],
        ['xhigh', 'Extra-high thinking']
      ];
      const opcoesPainel = mistral ? [
        ['', rotuloPadraoPainel],
        ['desligado', 'Off'],
        ['low', 'Low (low)'],
        ['medium', 'High (high)'],
        ['xhigh', 'Max (max)']
      ] : [
        ['', rotuloPadraoPainel],
        ['desligado', 'Off'],
        ['low', 'Low (low)'],
        ['medium', 'Medium (medium)'],
        ['xhigh', 'Extra high (xhigh)']
      ];
      const preencher = function (select, opcoes) {
        if (!select) return;
        select.replaceChildren.apply(select, opcoes.map(function (par) {
          const opcao = document.createElement('option');
          opcao.value = par[0];
          opcao.textContent = par[1];
          return opcao;
        }));
      };
      preencher(elementos.rapidoRaciocinio, opcoesRapido);
      preencher(elementos.raciocinio, opcoesPainel);
    } else {
      if (elementos.rapidoRaciocinio && elementos.rapidoRaciocinio.options.length > 0 &&
          elementos.rapidoRaciocinio.options[0].textContent !== rotuloPadraoRapido) {
        elementos.rapidoRaciocinio.options[0].textContent = rotuloPadraoRapido;
      }
      if (elementos.raciocinio && elementos.raciocinio.options.length > 0 &&
          elementos.raciocinio.options[0].textContent !== rotuloPadraoPainel) {
        elementos.raciocinio.options[0].textContent = rotuloPadraoPainel;
      }
    }

    const conversa = obterConversaAtiva();
    if (conversa) {
      const atual = conversa.modo_raciocinio || '';
      const mapeado = mapearEsforcoModelo(atual);
      if (estado.modeloConfirmado && mapeado !== atual) {
        if (mapeado) {
          conversa.modo_raciocinio = mapeado;
        } else {
          delete conversa.modo_raciocinio;
        }
        salvarConversas();
      }
      if (elementos.raciocinio) elementos.raciocinio.value = mapeado;
      if (elementos.rapidoRaciocinio) elementos.rapidoRaciocinio.value = mapeado;
    }
  }

  /**
   * Carrega as conversas e a conversa ativa do `localStorage` (ou as fictícias no modo de demonstração).
   *
   * @return {void}
   * @throws {Error} Quando o conteúdo guardado não é JSON válido (o erro é mostrado e a lista começa vazia).
   * @llmdoc Sem conversa guardada, cria uma conversa nova vazia. No modo de demonstração o `localStorage` não é lido.
   *         Conversa gravada com o título padrão antigo (`TITULO_PADRAO_LEGADO`) ou com os padrões legados (`1024` / `0.0`)
   *         é migrada uma única vez para os padrões atuais (`16384` / `0.7`), preservando overrides explícitos do usuário.
   */
  function carregarConversas() {
    if (estado.demo) {
      estado.conversas = montarConversasDemo();
      estado.ativaId = estado.conversas[0].id;
      return;
    }
    const migrarLegado = localStorage.getItem(CHAVE_VERSAO_PADROES) !== VERSAO_PADROES_ATUAL;
    const bruto = localStorage.getItem(CHAVE_CONVERSAS);
    if (bruto) {
      try {
        const lido = JSON.parse(bruto);
        if (Array.isArray(lido)) {
          estado.conversas = lido
            .filter(function (c) { return c && typeof c === 'object'; })
            .map(function (c) {
              const modo = typeof c.modo_raciocinio === 'string' && c.modo_raciocinio ? c.modo_raciocinio : '';
              const tempPadrao = temperaturaPadraoModo(modo);
              const maxBruto = Number(c.max_tokens);
              const maxFinal = (migrarLegado && maxBruto === MAX_TOKENS_PADRAO_LEGADO)
                ? PARAMETROS_PADRAO.max_tokens
                : normalizarMaxTokens(c.max_tokens);
              const tempBruta = Number(c.temperatura);
              let tempPersonalizada = false;
              let tempFinal = tempPadrao;
              if (typeof c.temperatura_personalizada === 'boolean') {
                if (c.temperatura_personalizada && Number.isFinite(tempBruta)) {
                  tempFinal = Math.min(2, Math.max(0, tempBruta));
                  tempPersonalizada = true;
                }
              } else if (Number.isFinite(tempBruta)) {
                const eraZeroLegado = migrarLegado && Math.abs(tempBruta - TEMPERATURA_PADRAO_LEGADA) <= 1e-6;
                if (!eraZeroLegado && Math.abs(tempBruta - tempPadrao) > 1e-6) {
                  tempFinal = Math.min(2, Math.max(0, tempBruta));
                  tempPersonalizada = true;
                }
              }
              const normalizada = Object.assign({}, PARAMETROS_PADRAO, c, {
                id: typeof c.id === 'string' && c.id ? c.id : gerarId(),
                titulo: typeof c.titulo === 'string' && c.titulo && c.titulo !== TITULO_PADRAO_LEGADO ? c.titulo : TITULO_PADRAO,
                sistema: typeof c.sistema === 'string' ? c.sistema : '',
                max_tokens: maxFinal,
                temperatura: tempFinal,
                temperatura_personalizada: tempPersonalizada,
                parar: Array.isArray(c.parar) ? c.parar : [],
                mensagens: Array.isArray(c.mensagens) ? c.mensagens : []
              });
              if (modo) {
                normalizada.modo_raciocinio = modo;
              } else {
                delete normalizada.modo_raciocinio;
              }
              return normalizada;
            });
        } else {
          estado.conversas = [];
        }
      } catch (erro) {
        console.error('Saved chats are unreadable; starting from scratch.', erro);
        estado.conversas = [];
      }
    }
    try {
      localStorage.setItem(CHAVE_VERSAO_PADROES, VERSAO_PADROES_ATUAL);
    } catch (_erroQuota) {
      // Ignora indisponibilidade eventual de quota; salvarConversas trata compactação.
    }
    estado.ativaId = localStorage.getItem(CHAVE_ATIVA);
    if (!estado.conversas.length) {
      criarConversa();
    } else {
      if (!obterConversaAtiva()) {
        estado.ativaId = estado.conversas[0].id;
      }
      if (migrarLegado) {
        salvarConversas();
      }
    }
  }

  /**
   * Grava as conversas e a conversa ativa no `localStorage`.
   *
   * @return {void}
   * @llmdoc Chamado a cada alteração de conversa, parâmetro ou mensagem concluída. Não grava no modo de demonstração,
   *         para não misturar conversas fictícias ao histórico real.
   */
  function salvarConversas() {
    if (estado.demo) return;
    try {
      localStorage.setItem(CHAVE_CONVERSAS, JSON.stringify(estado.conversas));
      localStorage.setItem(CHAVE_ATIVA, estado.ativaId || '');
    } catch (erro) {
      try {
        const compacto = estado.conversas.map(function (c) {
          return Object.assign({}, c, {
            mensagens: (c.mensagens || []).map(function (m) {
              if (!Array.isArray(m.anexos) || !m.anexos.length) return m;
              return Object.assign({}, m, {
                anexos: m.anexos.map(function (a) {
                  if (a.categoria === 'imagem' || a.categoria === 'video' || a.categoria === 'pdf_visual') {
                    const semDados = Object.assign({}, a, { compactado: true });
                    delete semDados.data_url;
                    return semDados;
                  }
                  return Object.assign({}, a, { texto: (a.texto || '').slice(0, 8000), truncado: true });
                })
              });
            })
          });
        });
        localStorage.setItem(CHAVE_CONVERSAS, JSON.stringify(compacto));
        localStorage.setItem(CHAVE_ATIVA, estado.ativaId || '');
        mostrarErroAnexo('History exceeded the browser quota; older attachments were compacted in local storage.');
      } catch (erro2) {
        console.warn('Could not save the whole history to localStorage:', erro2);
        mostrarErroAnexo('Local browser storage is full and this chat could not be saved. Delete older chats to free space.');
      }
    }
  }

  /**
   * Devolve a conversa aberta.
   *
   * @return {Object|undefined} Conversa ativa ou `undefined` se o identificador não existir.
   * @llmdoc Procura pelo `estado.ativaId`.
   */
  function obterConversaAtiva() {
    return estado.conversas.find(function (conversa) { return conversa.id === estado.ativaId; });
  }

  /**
   * Cria uma conversa nova no topo da lista e a abre.
   *
   * @return {Object} Conversa criada.
   * @llmdoc Herda os parâmetros anteriores da conversa ativa; o raciocínio começa sem preferência explícita.
   */
  function criarConversa() {
    const base = obterConversaAtiva() || PARAMETROS_PADRAO;
    const personalizada = Boolean(base.temperatura_personalizada);
    const tempPadrao = temperaturaPadraoModo('');
    const conversa = {
      id: gerarId(),
      titulo: TITULO_PADRAO,
      criada: Date.now(),
      sistema: base.sistema,
      max_tokens: normalizarMaxTokens(base.max_tokens),
      temperatura: personalizada ? Math.min(2, Math.max(0, Number(base.temperatura))) : tempPadrao,
      temperatura_personalizada: personalizada,
      parar: base.parar.slice(),
      mensagens: []
    };
    estado.conversas.unshift(conversa);
    estado.ativaId = conversa.id;
    salvarConversas();
    return conversa;
  }

  /**
   * Apaga uma conversa e abre outra (ou cria uma nova se a lista ficar vazia).
   *
   * @param {string} id Identificador da conversa.
   * @return {void}
   * @llmdoc Recusa apagar durante a geração para não perder a resposta em curso.
   */
  function apagarConversa(id) {
    if (estado.gerando) {
      return;
    }
    estado.editandoIndice = -1;
    estado.conversas = estado.conversas.filter(function (conversa) { return conversa.id !== id; });
    if (estado.ativaId === id) {
      estado.ativaId = estado.conversas.length ? estado.conversas[0].id : null;
    }
    if (!estado.conversas.length) {
      criarConversa();
    }
    salvarConversas();
    renderizarTudo();
  }

  /**
   * Classifica a data de criação de uma conversa no grupo exibido na lateral.
   *
   * @param {number} criada Momento da criação em milissegundos desde a época.
   * @return {string} Rótulo do grupo ("Today", "Yesterday", "Previous 7 days", "Previous 30 days" ou "Older").
   * @llmdoc Conversa sem data (histórico antigo) entra em "Older".
   */
  function rotularGrupo(criada) {
    if (!Number.isFinite(criada)) return 'Older';
    const hoje = new Date();
    hoje.setHours(0, 0, 0, 0);
    const dias = Math.floor((hoje.getTime() - new Date(criada).setHours(0, 0, 0, 0)) / 86400000);
    if (dias <= 0) return 'Today';
    if (dias === 1) return 'Yesterday';
    if (dias < 7) return 'Previous 7 days';
    if (dias < 30) return 'Previous 30 days';
    return 'Older';
  }

  /**
   * Redesenha a lista lateral de conversas, agrupada por data de criação.
   *
   * @return {void}
   * @llmdoc Títulos entram como `textContent` (nunca HTML). O rótulo de grupo só aparece quando muda. Apagar pede
   *         confirmação no modal comum (`ModalREDLINE.confirmar`).
   */
  function renderizarLista() {
    elementos.lista.replaceChildren();
    elementos.tituloConversa.textContent = obterConversaAtiva()?.titulo || TITULO_PADRAO;
    document.title = (obterConversaAtiva()?.titulo || 'Chat') + ' · REDLINE';
    let grupoAnterior = '';
    estado.conversas.forEach(function (conversa) {
      const grupo = rotularGrupo(conversa.criada);
      if (grupo !== grupoAnterior) {
        const rotulo = document.createElement('li');
        rotulo.className = 'grupo-conversas';
        rotulo.setAttribute('role', 'presentation');
        rotulo.textContent = grupo;
        elementos.lista.appendChild(rotulo);
        grupoAnterior = grupo;
      }
      const item = document.createElement('li');
      item.className = 'item-conversa' + (conversa.id === estado.ativaId ? ' ativa' : '');
      const titulo = document.createElement('button');
      titulo.type = 'button';
      titulo.className = 'titulo-conversa';
      titulo.disabled = estado.gerando;
      titulo.textContent = conversa.titulo;
      titulo.title = conversa.titulo;
      if (conversa.id === estado.ativaId) titulo.setAttribute('aria-current', 'true');
      const apagar = document.createElement('button');
      apagar.type = 'button';
      apagar.className = 'apagar';
      apagar.title = 'Delete chat';
      apagar.setAttribute('aria-label', 'Delete chat: ' + conversa.titulo);
      apagar.disabled = estado.gerando;
      apagar.appendChild(criarIcone('apagar'));
      apagar.addEventListener('click', function (evento) {
        evento.stopPropagation();
        window.ModalREDLINE.confirmar({
          titulo: 'Delete chat',
          mensagem: 'Delete the chat "' + conversa.titulo + '"? Its messages are removed from this browser.',
          rotuloConfirmar: 'Delete',
          perigo: true
        }).then(function (confirmado) {
          if (confirmado) apagarConversa(conversa.id);
        });
      });
      item.append(titulo, apagar);
      titulo.addEventListener('click', function () {
        if (estado.gerando) return;
        mostrarPainel('');
        if (conversa.id === estado.ativaId) return;
        estado.ativaId = conversa.id;
        estado.editandoIndice = -1;
        salvarConversas();
        renderizarTudo();
      });
      elementos.lista.appendChild(item);
    });
  }

  /**
   * Descreve em uma linha os parâmetros que não têm seletor próprio abaixo do compositor.
   *
   * @param {Object} conversa Conversa ativa.
   * @return {string} Resumo como "temperature 0.70 · system instruction set", ou "More settings" sem nenhum fora do padrão.
   * @llmdoc Raciocínio e limite de saída ficam nos seletores rápidos; aqui só temperatura, instrução de sistema e
   *         paradas, quando fogem do padrão. O botão abre o painel completo.
   */
  function descreverParametros(conversa) {
    const partes = [];
    const tempPadrao = temperaturaPadraoModo(conversa.modo_raciocinio);
    if (conversa.temperatura_personalizada && Math.abs(Number(conversa.temperatura) - tempPadrao) > 1e-6) {
      partes.push('temperature ' + formatarNumero(conversa.temperatura, 2));
    }
    if (conversa.sistema.trim()) partes.push('system instruction set');
    if (conversa.parar.length) partes.push(conversa.parar.length + (conversa.parar.length === 1 ? ' stop sequence' : ' stop sequences'));
    return partes.length ? partes.join(' · ') : 'More settings';
  }

  /**
   * Sincroniza os seletores rápidos de raciocínio e limite de saída com a conversa.
   *
   * @param {Object} conversa Conversa ativa.
   * @return {void}
   * @llmdoc O limite de saída oferece os valores de `LIMITES_RAPIDOS`; um valor digitado no painel que não esteja na
   *         lista entra como opção própria, para o seletor nunca mostrar um número diferente do que será enviado.
   */
  function renderizarControlesRapidos(conversa) {
    elementos.rapidoRaciocinio.value = mapearEsforcoModelo(conversa.modo_raciocinio || '');
    const limites = LIMITES_RAPIDOS.includes(conversa.max_tokens)
      ? LIMITES_RAPIDOS
      : LIMITES_RAPIDOS.concat(conversa.max_tokens).sort(function (a, b) { return a - b; });
    elementos.rapidoMaxTokens.replaceChildren.apply(elementos.rapidoMaxTokens, limites.map(function (limite) {
      const opcao = document.createElement('option');
      opcao.value = String(limite);
      opcao.textContent = 'up to ' + formatarNumero(limite, 0) + ' tokens';
      return opcao;
    }));
    elementos.rapidoMaxTokens.value = String(conversa.max_tokens);
  }

  /**
   * Preenche o painel de parâmetros com os valores da conversa ativa.
   *
   * @return {void}
   * @llmdoc As sequências de parada aparecem uma por linha; o resumo abaixo do compositor acompanha.
   */
  function renderizarParametros() {
    const conversa = obterConversaAtiva();
    const modoAtual = conversa.modo_raciocinio || '';
    const modoMapeado = mapearEsforcoModelo(modoAtual);
    if (estado.modeloConfirmado && modoMapeado !== modoAtual) {
      if (modoMapeado) {
        conversa.modo_raciocinio = modoMapeado;
      } else {
        delete conversa.modo_raciocinio;
      }
      salvarConversas();
    }
    const tempPadrao = temperaturaPadraoModo(modoMapeado);
    if (!conversa.temperatura_personalizada) {
      conversa.temperatura = tempPadrao;
    }
    conversa.max_tokens = normalizarMaxTokens(conversa.max_tokens);
    elementos.sistema.value = conversa.sistema;
    elementos.maxTokens.value = conversa.max_tokens;
    elementos.raciocinio.value = modoMapeado;
    elementos.temperatura.value = conversa.temperatura;
    elementos.saidaTemperatura.textContent = Number(conversa.temperatura).toFixed(2);
    elementos.parada.value = conversa.parar.join('\n');
    elementos.resumoParametros.textContent = descreverParametros(conversa);
    renderizarControlesRapidos(conversa);
  }

  /**
   * Lê o painel de parâmetros e grava os valores na conversa ativa.
   *
   * @param {Event} [evento] Evento de entrada disparado por um dos controles do painel.
   * @return {void}
   * @llmdoc `max_tokens` é limitado a `[1, SAIDA_MAXIMA]`; a temperatura segue o padrão do modo enquanto o usuário não
   *         mover explicitamente o controle deslizante (`temperatura_personalizada`).
   */
  function lerParametros(evento) {
    const conversa = obterConversaAtiva();
    conversa.sistema = elementos.sistema.value;
    const maxTokens = parseInt(elementos.maxTokens.value, 10);
    if (Number.isFinite(maxTokens) && maxTokens > 0) {
      conversa.max_tokens = Math.min(SAIDA_MAXIMA, maxTokens);
      elementos.maxTokens.value = conversa.max_tokens;
    }
    if (elementos.raciocinio.value) {
      conversa.modo_raciocinio = elementos.raciocinio.value;
    } else {
      delete conversa.modo_raciocinio;
    }
    const tempPadrao = temperaturaPadraoModo(conversa.modo_raciocinio);
    if (evento && evento.target === elementos.temperatura) {
      const lida = parseFloat(elementos.temperatura.value);
      if (Number.isFinite(lida)) {
        conversa.temperatura = Math.min(2, Math.max(0, lida));
        conversa.temperatura_personalizada = Math.abs(conversa.temperatura - tempPadrao) > 1e-6;
      }
    } else if (!conversa.temperatura_personalizada) {
      conversa.temperatura = tempPadrao;
      elementos.temperatura.value = tempPadrao;
    }
    elementos.saidaTemperatura.textContent = Number(conversa.temperatura).toFixed(2);
    conversa.parar = elementos.parada.value.split('\n').filter(function (linha) { return linha.length > 0; });
    elementos.resumoParametros.textContent = descreverParametros(conversa);
    renderizarControlesRapidos(conversa);
    salvarConversas();
  }

  /**
   * Formata um número com casas decimais fixas no padrão `LOCALIDADE` (`en-US`: ponto decimal, vírgula de milhar).
   *
   * @param {number} valor Número a formatar.
   * @param {number} casas Casas decimais.
   * @return {string} Número formatado (ex.: "311.6", "4,096") ou travessão quando ausente.
   * @llmdoc Nunca inventa valor: ausente vira "—".
   */
  function formatarNumero(valor, casas) {
    if (valor === null || valor === undefined || !Number.isFinite(Number(valor))) {
      return '—';
    }
    return Number(valor).toLocaleString(LOCALIDADE, { minimumFractionDigits: casas, maximumFractionDigits: casas });
  }

  /**
   * Formata uma duração em milissegundos como "850 ms" ou "3.42 s".
   *
   * @param {number} ms Duração em milissegundos.
   * @return {string} Duração legível ou travessão quando ausente.
   * @llmdoc Abaixo de 1 s mostra milissegundos inteiros.
   */
  function formatarDuracao(ms) {
    if (ms === null || ms === undefined || !Number.isFinite(Number(ms))) {
      return '—';
    }
    return ms < 1000 ? formatarNumero(ms, 0) + ' ms' : formatarNumero(ms / 1000, 2) + ' s';
  }

  /**
   * Cria o trecho "Nome valor" de uma métrica na linha resumida.
   *
   * @param {string} nome Nome curto da métrica.
   * @param {string} valor Valor já formatado.
   * @param {string} explicacao Texto do `title` com o significado da medida.
   * @param {boolean} [principal=false] Destaca o valor (taxas do motor).
   * @return {HTMLElement} Elemento `span.metrica`.
   * @llmdoc Usado só por `montarMetricas`.
   */
  function criarTrechoMetrica(nome, valor, explicacao, principal = false) {
    const trecho = document.createElement('span');
    trecho.className = 'metrica' + (principal ? ' taxa-principal' : '');
    trecho.title = explicacao;
    const negrito = document.createElement('b');
    negrito.textContent = valor;
    trecho.append(nome + ' ', negrito);
    return trecho;
  }

  /**
   * Monta a linha de métricas exibida abaixo de uma resposta.
   *
   * @param {Object} metricas Métricas guardadas na mensagem.
   * @return {HTMLElement} `details` com a linha resumida no `summary` e a grade de detalhes, ou `div` sem detalhes.
   * @llmdoc Resume prefill, decode, tempo total e aceitação do MTP; tokens, TTFT e cache ficam na grade recolhida.
   *         Taxa ausente aparece como "—" com a explicação no `title`, nunca estimada.
   */
  function montarMetricas(metricas) {
    const campos = [
      ['Prompt tokens', formatarNumero(metricas.tokens_prompt, 0)],
      ['Prefix cache', metricas.cache_prefixo_disponivel === false || estado.cachePrefixo === false ? 'not available' : formatarNumero(metricas.tokens_reaproveitados, 0)],
      ['Output tokens', formatarNumero(metricas.tokens_saida, 0)],
      ['Setup', formatarDuracao(metricas.preparo_ms)],
      [metricas.medicao_separada ? 'Prefill → 1st token' : 'Initial time (legacy)', formatarDuracao(metricas.ttft_ms)],
      ['Engine → 1st token', formatarDuracao(metricas.ttft_com_preparo_ms)],
      ['Send → 1st chunk', formatarDuracao(metricas.primeiro_trecho_ms)],
      ['Send → answer shown', formatarDuracao(metricas.primeira_resposta_ms)]
    ].filter((campo) => campo[1] !== '—');
    const motivos = { stop: 'Completed', length: 'Output limit', interrompida: 'Stopped' };
    if (metricas.motivo) {
      campos.push(['Finish', motivos[metricas.motivo] || metricas.motivo]);
    }

    const recipiente = document.createElement(campos.length ? 'details' : 'div');
    recipiente.className = 'metricas';
    const linha = document.createElement(campos.length ? 'summary' : 'div');
    if (!campos.length) linha.className = 'linha-metricas';
    linha.title = 'Metrics for this response';
    for (const [nome, medida, explicacao] of [
      ['Prefill', metricas.prefill_tok_s, 'Prompt reading by the engine, without the request setup.'],
      ['Decode', metricas.decode_tok_s, 'Generation by the engine after the first token.']
    ]) {
      const disponivel = Number.isFinite(medida) && medida > 0;
      linha.appendChild(criarTrechoMetrica(nome, disponivel ? formatarNumero(medida, 1) + ' tok/s' : '—',
        disponivel ? explicacao : 'No measurement recorded for this response.', disponivel));
    }
    if (metricas.mtp_aceitacao !== undefined && metricas.mtp_aceitacao !== null) {
      linha.appendChild(criarTrechoMetrica('MTP', formatarNumero(metricas.mtp_aceitacao * 100, 0) + '%',
        'Acceptance rate of the tokens proposed by MTP.'));
    }
    if (Number.isFinite(metricas.duracao_ms) && metricas.duracao_ms >= 0) {
      linha.appendChild(criarTrechoMetrica('Total', formatarDuracao(metricas.duracao_ms), 'From sending to the end of the stream in this browser.'));
    }
    if (metricas.motivo === 'length' || metricas.motivo === 'interrompida') {
      const selo = document.createElement('span');
      selo.className = 'selo-fim';
      selo.textContent = metricas.motivo === 'length' ? 'cut at the limit' : 'stopped';
      linha.appendChild(selo);
    }
    recipiente.appendChild(linha);
    if (campos.length) {
      const grade = document.createElement('div');
      grade.className = 'grade-metricas';
      campos.forEach(function (campo) {
        const trecho = document.createElement('span');
        const valor = document.createElement('b');
        valor.textContent = campo[1];
        trecho.append(campo[0], valor);
        grade.appendChild(trecho);
      });
      recipiente.appendChild(grade);
      recipiente.addEventListener('toggle', function () {
        if (recipiente.open) grade.scrollIntoView({ block: 'nearest' });
      });
    }
    return recipiente;
  }

  /**
   * Cria um botão pequeno de ação de mensagem.
   *
   * @param {string} rotulo Texto do botão.
   * @param {Function} acao Função chamada no clique.
   * @param {string} [icone] Chave opcional de `ICONES` exibida antes do rótulo.
   * @return {HTMLButtonElement} Botão pronto, com o rótulo em `span.rotulo`.
   * @llmdoc Usado por copiar, regenerar, editar e pelas ações da edição.
   */
  function criarBotaoMini(rotulo, acao, icone) {
    const botao = document.createElement('button');
    botao.type = 'button';
    botao.className = 'botao-mini';
    if (icone) botao.appendChild(criarIcone(icone));
    const texto = document.createElement('span');
    texto.className = 'rotulo';
    texto.textContent = rotulo;
    botao.appendChild(texto);
    botao.addEventListener('click', acao);
    return botao;
  }

  /**
   * Atualiza um contêiner Markdown de forma incremental durante o streaming (O(tamanho do último bloco))
   * ou consolida integralmente ao encerrar.
   *
   * @param {HTMLElement} alvo Elemento contêiner (`.texto-raciocinio` ou `.texto-resposta`).
   * @param {string} texto Texto Markdown acumulado até o momento.
   * @param {boolean} emCurso `true` durante streaming em andamento; `false` para renderização final consolidada.
   * @return {boolean} `true` se o DOM foi alterado neste quadro, `false` se o texto não mudou.
   * @llmdoc Evita reparsear e destruir todo o `innerHTML` (`O(n^2)`) a cada quadro de `requestAnimationFrame`:
   *         blocos já fechados por `dividirBlocosMarkdown` são inseridos diretamente como filhos de `alvo` antes de
   *         um marcador de comentário (`<!--bloco-ativo-->`), mantendo os seletores CSS de filho direto (cursor,
   *         supressão em código/tabela e margens) idênticos entre o streaming e a consolidação final.
   */
  function atualizarMarkdownIncremental(alvo, texto, emCurso) {
    const bruto = String(texto || '');
    const anterior = estadoIncrementalDOM.get(alvo);

    if (!emCurso || typeof dividirBlocosMarkdown !== 'function') {
      if (anterior && anterior.ultimoTexto === bruto && anterior.consolidado) {
        return false;
      }
      alvo.innerHTML = renderizarMarkdown(bruto);
      estadoIncrementalDOM.set(alvo, { ultimoTexto: bruto, blocosRenderizados: [], consolidado: true });
      return true;
    }

    if (anterior && !anterior.consolidado && anterior.ultimoTexto === bruto) {
      return false;
    }

    if (!bruto) {
      alvo.textContent = '';
      estadoIncrementalDOM.set(alvo, {
        ultimoTexto: '',
        ultimaCauda: '',
        blocosRenderizados: [],
        marcadorAtivo: null,
        consolidado: false
      });
      return true;
    }

    const dividido = dividirBlocosMarkdown(bruto);
    const est = anterior && !anterior.consolidado ? anterior : null;
    let marcador = est ? est.marcadorAtivo : null;
    const blocosAnt = est ? est.blocosRenderizados : [];

    // Verifica se o prefixo de blocos fechados permanece idêntico (caso comum 99,9% no streaming).
    let prefixoCompativel =
      Boolean(marcador && marcador.parentNode === alvo) &&
      dividido.blocos.length >= blocosAnt.length;
    if (prefixoCompativel) {
      for (let i = 0; i < blocosAnt.length; i++) {
        if (dividido.blocos[i] !== blocosAnt[i]) {
          prefixoCompativel = false;
          break;
        }
      }
    }

    const montarFragmento = function (html) {
      const modelo = document.createElement('template');
      modelo.innerHTML = html;
      return modelo.content;
    };

    if (!prefixoCompativel) {
      alvo.textContent = '';
      if (dividido.blocos.length > 0) {
        alvo.appendChild(montarFragmento(dividido.blocos.map(renderizarMarkdown).join('')));
      }
      marcador = document.createComment('bloco-ativo');
      alvo.appendChild(marcador);
    } else if (dividido.blocos.length > blocosAnt.length) {
      let htmlNovo = '';
      for (let i = blocosAnt.length; i < dividido.blocos.length; i++) {
        htmlNovo += renderizarMarkdown(dividido.blocos[i]);
      }
      if (htmlNovo) {
        alvo.insertBefore(montarFragmento(htmlNovo), marcador);
      }
    }

    if (!est || est.ultimaCauda !== dividido.cauda || !prefixoCompativel) {
      while (marcador.nextSibling) {
        marcador.nextSibling.remove();
      }
      if (dividido.cauda) {
        alvo.appendChild(montarFragmento(renderizarMarkdown(dividido.cauda)));
      }
    }

    estadoIncrementalDOM.set(alvo, {
      ultimoTexto: bruto,
      ultimaCauda: dividido.cauda,
      blocosRenderizados: dividido.blocos,
      marcadorAtivo: marcador,
      consolidado: false
    });
    return true;
  }

  /**
   * Atualiza as regiões independentes de resposta e raciocínio.
   *
   * @param {HTMLElement} corpo Corpo da mensagem, com `details` e a região da resposta.
   * @param {{resposta: string, raciocinio: string}} partes Resposta (`content`) e raciocínio (`reasoning_content`),
   *        já separados pelo servidor.
   * @param {boolean} [emCurso=false] A resposta ainda está chegando; sem resposta final, o rótulo vira "Thinking…".
   * @return {void}
   * @llmdoc Mantém o mesmo `details` para preservar a expansão escolhida durante o fluxo. Markdown é seguro e
   *         incremental em ambas as regiões (O(1) amortizado por quadro durante streaming). Só lê `scrollHeight`
   *         da caixa de raciocínio quando ela está visível e seu conteúdo realmente mudou, evitando reflow síncrono.
   */
  function renderizarPartesResposta(corpo, partes, emCurso = false) {
    const secao = corpo.querySelector('details');
    const caixa = secao.querySelector('.texto-raciocinio');
    const temRaciocinio = Boolean(partes.raciocinio.trim());
    const pensando = emCurso && !partes.resposta.trim();
    secao.hidden = !temRaciocinio;
    secao.classList.toggle('pensando', pensando);
    secao.querySelector('summary').textContent = pensando ? 'Thinking…' : 'Thoughts';

    if (temRaciocinio || !emCurso) {
      const estAntCaixa = estadoIncrementalDOM.get(caixa);
      const raciocinioMudou = !estAntCaixa || estAntCaixa.ultimoTexto !== String(partes.raciocinio || '') ||
        Boolean(estAntCaixa.consolidado) === Boolean(emCurso);
      const colada = emCurso && temRaciocinio && raciocinioMudou && secao.open
        ? (caixa.scrollHeight - caixa.scrollTop - caixa.clientHeight < DISTANCIA_FIM_RACIOCINIO_PX)
        : false;
      if (atualizarMarkdownIncremental(caixa, partes.raciocinio, emCurso) && colada) {
        caixa.scrollTop = caixa.scrollHeight;
      }
    }

    atualizarMarkdownIncremental(corpo.querySelector('.texto-resposta'), partes.resposta, emCurso);
  }

  /**
   * Monta o elemento de uma mensagem da conversa.
   *
   * @param {Object} mensagem Mensagem `{papel, conteudo, raciocinio?, metricas?, erro?}`; no assistente, `conteudo` é
   *        a resposta final e `raciocinio` o `reasoning_content` recebido do servidor.
   * @param {number} indice Posição da mensagem na conversa.
   * @param {number} total Quantidade de mensagens da conversa.
   * @return {HTMLElement} Elemento da mensagem: avatar (assistente), coluna com o corpo e o rodapé de ações e métricas.
   * @llmdoc Só a última mensagem do usuário pode ser editada e só a última resposta pode ser regenerada.
   *         O `.corpo` é o alvo que `pedirResposta` atualiza durante o fluxo.
   */
  function montarMensagem(mensagem, indice, total) {
    const bloco = document.createElement('div');
    bloco.className = 'mensagem ' + mensagem.papel + (mensagem.erro ? ' erro' : '');
    const autor = document.createElement('div');
    autor.className = 'autor';
    autor.textContent = mensagem.papel === 'user' ? 'You' : (mensagem.erro ? 'Error' : 'REDLINE');
    bloco.appendChild(autor);
    if (mensagem.papel === 'assistant') {
      const avatar = document.createElement('span');
      avatar.className = 'avatar';
      avatar.setAttribute('aria-hidden', 'true');
      avatar.textContent = mensagem.erro ? '!' : 'N';
      bloco.appendChild(avatar);
    }
    const coluna = document.createElement('div');
    coluna.className = 'coluna-mensagem';
    const corpo = document.createElement('div');
    corpo.className = 'corpo';
    coluna.appendChild(corpo);
    bloco.appendChild(coluna);

    const ultimaUsuario = ultimoIndiceUsuario();
    if (!estado.gerando && mensagem.papel === 'user' && indice === estado.editandoIndice) {
      corpo.classList.add('edicao');
      const campo = document.createElement('textarea');
      campo.rows = 4;
      campo.value = mensagem.conteudo;
      campo.setAttribute('aria-label', 'Edit message');
      campo.addEventListener('keydown', function (evento) {
        if (evento.key === 'Enter' && !evento.shiftKey && !evento.isComposing) {
          evento.preventDefault();
          salvarEdicao(indice, campo.value);
        } else if (evento.key === 'Escape') {
          if (estado.gerando) return;
          estado.editandoIndice = -1;
          renderizarMensagens();
        }
      });
      const acoes = document.createElement('div');
      acoes.className = 'acoes';
      const salvar = criarBotaoMini('Save and resend', function () { salvarEdicao(indice, campo.value); });
      salvar.classList.add('primario');
      acoes.append(
        criarBotaoMini('Cancel', function () {
          if (estado.gerando) return;
          estado.editandoIndice = -1;
          renderizarMensagens();
        }),
        salvar
      );
      corpo.append(campo, acoes);
      setTimeout(function () { campo.focus(); campo.setSelectionRange(campo.value.length, campo.value.length); }, 0);
      return bloco;
    }

    const partes = mensagem.papel === 'assistant' && !mensagem.erro
      ? { resposta: mensagem.conteudo, raciocinio: mensagem.raciocinio || '' } : null;
    if (partes === null) {
      if (mensagem.erro) corpo.appendChild(criarIcone('alerta'));
      if (mensagem.papel === 'user' && Array.isArray(mensagem.anexos) && mensagem.anexos.length) {
        corpo.appendChild(montarAnexosMensagem(mensagem.anexos));
      }
      if (mensagem.conteudo) {
        const texto = document.createElement('span');
        texto.textContent = mensagem.conteudo;
        corpo.appendChild(texto);
      }
    } else {
      const secao = document.createElement('details');
      secao.className = 'raciocinio';
      const textoRaciocinio = document.createElement('div');
      textoRaciocinio.className = 'texto-raciocinio';
      secao.append(document.createElement('summary'), textoRaciocinio);
      secao.addEventListener('toggle', function () {
        if (secao.open && secao.closest('.em-curso')) textoRaciocinio.scrollTop = textoRaciocinio.scrollHeight;
      });
      const resposta = document.createElement('div');
      resposta.className = 'texto-resposta';
      corpo.append(secao, resposta);
      renderizarPartesResposta(corpo, partes);
      if (!partes.resposta.trim() && ['length', 'max_tokens'].includes(mensagem.metricas?.motivo)) {
        resposta.classList.add('aviso-limite');
        resposta.textContent = 'The output limit was reached before a final answer. In Settings, raise the token limit or turn thinking off. Then regenerate the response.';
      } else if (!estado.gerando && !partes.resposta.trim() && !partes.raciocinio.trim()) {
        resposta.textContent = mensagem.metricas?.motivo === 'interrompida' ? 'Stopped before the answer arrived.' : 'The engine finished without sending text.';
        resposta.classList.add('sem-resposta');
      }
    }

    const acoes = document.createElement('div');
    acoes.className = 'acoes';
    if (!estado.gerando) {
      if (mensagem.papel === 'user' && indice === ultimaUsuario) {
        acoes.appendChild(criarBotaoMini('Edit', function () {
          if (estado.gerando) return;
          estado.editandoIndice = indice;
          renderizarMensagens();
        }, 'editar'));
      }
      if (mensagem.papel === 'assistant' && indice === total - 1) {
        if (partes && partes.resposta) {
          acoes.appendChild(criarBotaoMini('Copy', function (evento) {
            copiarTexto(partes.resposta, evento.currentTarget);
          }, 'copiar'));
        }
        acoes.appendChild(criarBotaoMini('Regenerate', regenerar, 'regenerar'));
      }
    }
    if (acoes.childNodes.length || mensagem.metricas) {
      const rodape = document.createElement('div');
      rodape.className = 'rodape-mensagem';
      if (acoes.childNodes.length) rodape.appendChild(acoes);
      if (mensagem.metricas) rodape.appendChild(montarMetricas(mensagem.metricas));
      coluna.appendChild(rodape);
    }
    return bloco;
  }

  /**
   * Devolve o índice da última mensagem do usuário na conversa ativa.
   *
   * @return {number} Índice ou -1 quando não há mensagem do usuário.
   * @llmdoc Base das ações editar e regenerar.
   */
  function ultimoIndiceUsuario() {
    const mensagens = obterConversaAtiva().mensagens;
    for (let i = mensagens.length - 1; i >= 0; i--) {
      if (mensagens[i].papel === 'user') {
        return i;
      }
    }
    return -1;
  }

  /**
   * Monta o estado vazio da conversa: saudação, sugestões e atalhos.
   *
   * @return {HTMLElement} Elemento `.vazio`.
   * @llmdoc Clicar numa sugestão só preenche o compositor (atributo `data-sugestao`, tratado por delegação); nada é enviado.
   */
  function montarEstadoVazio() {
    const vazio = document.createElement('div');
    vazio.className = 'vazio';
    const avatar = document.createElement('span');
    avatar.className = 'avatar';
    avatar.setAttribute('aria-hidden', 'true');
    avatar.textContent = 'N';
    const titulo = document.createElement('h2');
    titulo.textContent = 'How can I help?';
    const texto = document.createElement('p');
    texto.textContent = 'Chat with REDLINE running on this machine. History stays only in this browser.';
    const grade = document.createElement('div');
    grade.className = 'sugestoes';
    SUGESTOES.forEach(function ([rotulo, descricao, prompt]) {
      const botao = document.createElement('button');
      botao.type = 'button';
      botao.className = 'sugestao';
      botao.dataset.sugestao = prompt;
      const forte = document.createElement('strong');
      forte.textContent = rotulo;
      const detalhe = document.createElement('span');
      detalhe.textContent = descricao;
      botao.append(forte, detalhe);
      grade.appendChild(botao);
    });
    const dica = document.createElement('p');
    dica.className = 'dica-vazio';
    dica.textContent = 'Click a suggestion to fill in the message box. In Settings you can adjust thinking and the response limit.';
    vazio.append(avatar, titulo, texto, grade, dica);
    return vazio;
  }

  /**
   * Leva a rolagem ao fim da conversa e marca o usuário como "colado" no fim.
   *
   * @return {void}
   * @llmdoc Rolagem instantânea, para não brigar com o fluxo de texto chegando.
   */
  function rolarParaFim() {
    elementos.rolagem.scrollTop = elementos.rolagem.scrollHeight;
    estado.colado = true;
    elementos.irFim.hidden = true;
  }

  /**
   * Redesenha todas as mensagens da conversa ativa.
   *
   * @param {boolean} [forcarFim=false] Rola ao fim mesmo que o usuário tenha subido (troca de conversa, envio novo).
   * @return {void}
   * @llmdoc Sem `forcarFim`, só rola se o usuário já estava no fim; conversa vazia mostra o estado vazio.
   */
  function renderizarMensagens(forcarFim = false) {
    const conversa = obterConversaAtiva();
    const posicao = elementos.rolagem.scrollTop;
    elementos.mensagens.replaceChildren();
    if (!conversa.mensagens.length) {
      elementos.mensagens.appendChild(montarEstadoVazio());
      rolarParaFim();
      return;
    }
    conversa.mensagens.forEach(function (mensagem, indice) {
      const bloco = montarMensagem(mensagem, indice, conversa.mensagens.length);
      if (estado.gerando && indice === conversa.mensagens.length - 1) {
        bloco.hidden = true;
        elementos.mensagens.appendChild(elementos.progresso);
      }
      elementos.mensagens.appendChild(bloco);
    });
    if (forcarFim || estado.colado) {
      rolarParaFim();
    } else {
      elementos.rolagem.scrollTop = posicao;
    }
  }

  /**
   * Redesenha lista, parâmetros e mensagens.
   *
   * @return {void}
   * @llmdoc Chamado ao trocar de conversa ou ao criar/apagar; sempre abre a conversa pelo fim.
   */
  function renderizarTudo() {
    renderizarLista();
    renderizarParametros();
    renderizarMensagens(true);
  }

  /**
   * Copia um texto para a área de transferência e dá retorno no botão.
   *
   * @param {string} texto Texto a copiar.
   * @param {HTMLElement} botao Botão que recebe o retorno "Copied" (no `span.rotulo`, quando houver).
   * @return {void}
   * @llmdoc Sem `navigator.clipboard` (página fora de contexto seguro), usa `execCommand('copy')`.
   */
  function copiarTexto(texto, botao) {
    const alvo = botao.querySelector('.rotulo') || botao;
    if (botao.dataset.rotuloOriginal === undefined) {
      botao.dataset.rotuloOriginal = alvo.textContent;
    }
    const original = botao.dataset.rotuloOriginal;
    const avisar = function (rotulo) {
      if (botao.dataset.timerCopia) {
        clearTimeout(Number(botao.dataset.timerCopia));
      }
      alvo.textContent = rotulo;
      botao.dataset.timerCopia = String(setTimeout(function () {
        alvo.textContent = original;
        delete botao.dataset.timerCopia;
      }, 1200));
    };
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(texto).then(
        function () { avisar('Copied'); },
        function () { avisar('Failed'); }
      );
      return;
    }
    const auxiliar = document.createElement('textarea');
    auxiliar.value = texto;
    auxiliar.style.position = 'fixed';
    auxiliar.style.opacity = '0';
    document.body.appendChild(auxiliar);
    auxiliar.select();
    const copiou = document.execCommand('copy');
    auxiliar.remove();
    avisar(copiou ? 'Copied' : 'Failed');
  }

  /**
   * Atualiza a fase visível até e durante a chegada da resposta.
   * @param {string} texto Fase observada.
   * @param {number|null} [fracao=null] Fração registrada pelo motor; null deixa o indicador indeterminado.
   * @return {void}
   * @llmdoc O relógio é o tempo corrido desde o envio nesta aba; não serve como fração de prefill.
   */
  function atualizarAndamento(texto, fracao = null) {
    if (!estado.envio) return;
    if (elementos.progressoRotulo.textContent !== texto) elementos.progressoRotulo.textContent = texto;
    elementos.progressoTempo.textContent = formatarDuracao(performance.now() - estado.envio.inicio);
    elementos.progressoTrilho.dataset.indeterminado = String(fracao === null);
    elementos.progressoBarra.style.width = fracao === null ? '' : `${Math.max(0, Math.min(1, fracao)) * 100}%`;
  }

  /**
   * Formata um tamanho em bytes de forma legível (`B`, `KB` ou `MB`).
   *
   * @param {number} bytes Quantidade de bytes.
   * @return {string} Texto formatado.
   * @llmdoc Usado nos chips de anexos pendentes e nas mensagens enviadas.
   */
  function formatarTamanhoBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes < 0) return '';
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return formatarNumero(bytes / 1024, 1) + ' KB';
    return formatarNumero(bytes / (1024 * 1024), 1) + ' MB';
  }

  /**
   * Exibe ou oculta o aviso de erro de anexo acima do compositor.
   *
   * @param {string} mensagem Texto do erro; string vazia oculta o aviso.
   * @return {void}
   * @llmdoc Permite fechar manualmente clicando no botão ×.
   */
  function mostrarErroAnexo(mensagem) {
    elementos.erroAnexo.replaceChildren();
    if (!mensagem) {
      elementos.erroAnexo.hidden = true;
      return;
    }
    const texto = document.createElement('span');
    texto.textContent = mensagem;
    const fechar = document.createElement('button');
    fechar.type = 'button';
    fechar.setAttribute('aria-label', 'Close attachment notice');
    fechar.textContent = '×';
    fechar.addEventListener('click', function () { mostrarErroAnexo(''); });
    elementos.erroAnexo.append(texto, fechar);
    elementos.erroAnexo.hidden = false;
  }

  /**
   * Classifica um `File` como mídia visual (`imagem` ou `video`) quando suportado, ou `null` para documentos/texto.
   *
   * @param {File} arquivo Arquivo selecionado, arrastado ou colado da área de transferência.
   * @return {{categoria: string, mime: string, extensao: string, nome: string}|null} Metadados da mídia ou `null`.
   * @llmdoc Normaliza `image/jpg` para `image/jpeg` e gera nome padrão para imagens coladas do clipboard sem nome.
   */
  function classificarArquivoMidia(arquivo) {
    const tipoRaw = String(arquivo.type || '').trim().toLowerCase();
    const nomeOriginal = String(arquivo.name || '').trim();
    const ext = nomeOriginal.includes('.') ? '.' + nomeOriginal.split('.').pop().toLowerCase() : '';
    if (Object.prototype.hasOwnProperty.call(MIMES_IMAGEM, tipoRaw)) {
      const mime = tipoRaw === 'image/jpg' ? 'image/jpeg' : tipoRaw;
      const extFinal = ext || MIMES_IMAGEM[tipoRaw];
      return {
        categoria: 'imagem',
        mime: mime,
        extensao: extFinal,
        nome: nomeOriginal || ('pasted-image' + extFinal)
      };
    }
    if (Object.prototype.hasOwnProperty.call(EXTS_IMAGEM, ext)) {
      return {
        categoria: 'imagem',
        mime: EXTS_IMAGEM[ext],
        extensao: ext,
        nome: nomeOriginal || ('image' + ext)
      };
    }
    if (Object.prototype.hasOwnProperty.call(MIMES_VIDEO, tipoRaw)) {
      const extFinal = ext || MIMES_VIDEO[tipoRaw];
      return {
        categoria: 'video',
        mime: tipoRaw,
        extensao: extFinal,
        nome: nomeOriginal || ('video' + extFinal)
      };
    }
    if (Object.prototype.hasOwnProperty.call(EXTS_VIDEO, ext)) {
      return {
        categoria: 'video',
        mime: EXTS_VIDEO[ext],
        extensao: ext,
        nome: nomeOriginal || ('video' + ext)
      };
    }
    return null;
  }

  /**
   * Devolve o rótulo curto de tipo para o selo visual de um anexo.
   *
   * @param {Object} anexo Metadados do anexo.
   * @return {string} Rótulo curto (`IMG`, `VIDEO`, `PDF`, linguagem ou extensão).
   * @llmdoc Compartilhado entre chips pendentes e histórico de mensagens.
   */
  function rotularTipoAnexo(anexo) {
    if (anexo.categoria === 'imagem') return 'IMG';
    if (anexo.categoria === 'video') return 'VIDEO';
    if (anexo.categoria === 'pdf' || anexo.categoria === 'pdf_visual') return 'PDF';
    return anexo.linguagem || anexo.extensao?.replace(/^\./, '') || 'FILE';
  }

  /**
   * Resume os metadados de um anexo para exibição no chip.
   *
   * @param {Object} anexo Metadados do anexo retornado pelo backend ou lido localmente.
   * @return {string} Resumo curto (ex.: `4 pages · 6,240 chars`, `scanned PDF · 1.2 MB` ou `12.4 KB`).
   * @llmdoc Mantém os chips compactos sem esconder o tamanho aproximado enviado ao contexto.
   */
  function resumirMetaAnexo(anexo) {
    const partes = [];
    if (anexo.categoria === 'pdf_visual') {
      partes.push('scanned PDF');
    } else if (anexo.categoria === 'pdf' && Number.isFinite(anexo.paginas)) {
      partes.push(anexo.paginas + (anexo.paginas === 1 ? ' page' : ' pages'));
    }
    if (Number.isFinite(anexo.caracteres)) {
      partes.push(formatarNumero(anexo.caracteres, 0) + ' chars');
    } else if (Number.isFinite(anexo.tamanho_bytes)) {
      partes.push(formatarTamanhoBytes(anexo.tamanho_bytes));
    }
    return partes.join(' · ');
  }

  /**
   * Monta os cartões de anexos (miniaturas de imagem/vídeo, PDF visual e cartões expansíveis de texto) na bolha do usuário.
   *
   * @param {Array<Object>} anexos Lista de anexos salvos na mensagem.
   * @return {HTMLElement} Contêiner `.anexos-mensagem`.
   * @llmdoc Imagens e vídeos mostram miniatura direto na bolha; anexos de texto ficam recolhidos em `<details>`.
   */
  function montarAnexosMensagem(anexos) {
    const lista = document.createElement('div');
    lista.className = 'anexos-mensagem';
    anexos.forEach(function (anexo) {
      if (anexo.categoria === 'imagem' || anexo.categoria === 'video' || anexo.categoria === 'pdf_visual') {
        const cartao = document.createElement('div');
        cartao.className = 'anexo-midia-msg';
        if (anexo.categoria === 'imagem') {
          if (anexo.data_url) {
            const img = document.createElement('img');
            img.className = 'anexo-miniatura-msg';
            img.src = anexo.data_url;
            img.alt = anexo.nome || 'Attached image';
            cartao.appendChild(img);
          } else {
            const aviso = document.createElement('span');
            aviso.className = 'anexo-midia-compactado';
            aviso.textContent = 'Image preview cleared from local storage';
            cartao.appendChild(aviso);
          }
        } else if (anexo.categoria === 'video') {
          if (anexo.data_url) {
            const vid = document.createElement('video');
            vid.className = 'anexo-miniatura-msg';
            vid.src = anexo.data_url;
            vid.controls = true;
            vid.muted = true;
            vid.playsInline = true;
            vid.preload = 'metadata';
            cartao.appendChild(vid);
          } else {
            const aviso = document.createElement('span');
            aviso.className = 'anexo-midia-compactado';
            aviso.textContent = 'Video preview cleared from local storage';
            cartao.appendChild(aviso);
          }
        }
        const legenda = document.createElement('div');
        legenda.className = 'anexo-midia-legenda';
        const selo = document.createElement('span');
        selo.className = 'chip-anexo-tipo';
        selo.textContent = rotularTipoAnexo(anexo);
        const nome = document.createElement('span');
        nome.className = 'chip-anexo-nome';
        nome.textContent = anexo.nome;
        const meta = document.createElement('span');
        meta.className = 'chip-anexo-meta';
        meta.textContent = resumirMetaAnexo(anexo);
        legenda.append(selo, nome, meta);
        cartao.appendChild(legenda);
        lista.appendChild(cartao);
        return;
      }
      const detalhe = document.createElement('details');
      detalhe.className = 'anexo-item-msg';
      const resumo = document.createElement('summary');
      const selo = document.createElement('span');
      selo.className = 'chip-anexo-tipo';
      selo.textContent = rotularTipoAnexo(anexo);
      const nome = document.createElement('span');
      nome.className = 'chip-anexo-nome';
      nome.textContent = anexo.nome;
      const meta = document.createElement('span');
      meta.className = 'chip-anexo-meta';
      meta.textContent = resumirMetaAnexo(anexo);
      resumo.append(selo, nome, meta);
      if (anexo.truncado) {
        const aviso = document.createElement('span');
        aviso.className = 'chip-anexo-aviso';
        aviso.textContent = 'truncated';
        resumo.appendChild(aviso);
      }
      const previa = document.createElement('pre');
      previa.className = 'anexo-previa';
      previa.textContent = anexo.texto || '';
      detalhe.append(resumo, previa);
      lista.appendChild(detalhe);
    });
    return lista;
  }

  /**
   * Redesenha os chips dos anexos pendentes acima do compositor (com miniatura para imagem/vídeo).
   *
   * @return {void}
   * @llmdoc Atualiza também o estado habilitado do botão de enviar.
   */
  function renderizarAnexosPendentes() {
    elementos.listaAnexos.replaceChildren();
    if (!estado.anexosPendentes.length) {
      elementos.listaAnexos.hidden = true;
      atualizarCompositor();
      return;
    }
    estado.anexosPendentes.forEach(function (anexo) {
      const chip = document.createElement('div');
      chip.className = 'chip-anexo' + (anexo.carregando ? ' carregando' : '');
      chip.dataset.categoria = anexo.categoria || 'texto';
      if (anexo.categoria === 'imagem' && anexo.data_url) {
        const thumb = document.createElement('img');
        thumb.className = 'chip-anexo-miniatura';
        thumb.src = anexo.data_url;
        thumb.alt = anexo.nome;
        chip.appendChild(thumb);
      } else if (anexo.categoria === 'video' && anexo.data_url) {
        const thumbVid = document.createElement('video');
        thumbVid.className = 'chip-anexo-miniatura';
        thumbVid.src = anexo.data_url;
        thumbVid.muted = true;
        thumbVid.playsInline = true;
        thumbVid.preload = 'metadata';
        chip.appendChild(thumbVid);
      }
      const tipo = document.createElement('span');
      tipo.className = 'chip-anexo-tipo';
      tipo.textContent = rotularTipoAnexo(anexo);
      const nome = document.createElement('span');
      nome.className = 'chip-anexo-nome';
      nome.textContent = anexo.nome;
      nome.title = anexo.nome;
      const meta = document.createElement('span');
      meta.className = 'chip-anexo-meta';
      const rotuloCarregando = (anexo.categoria === 'imagem' || anexo.categoria === 'video') ? 'Reading…' : 'Extracting…';
      meta.textContent = anexo.carregando ? rotuloCarregando : resumirMetaAnexo(anexo);
      chip.append(tipo, nome, meta);
      if (anexo.truncado) {
        const aviso = document.createElement('span');
        aviso.className = 'chip-anexo-aviso';
        aviso.title = 'Text truncated at the server limit (' + formatarNumero(anexo.caracteres_originais, 0) + ' original characters)';
        aviso.textContent = 'truncated';
        chip.appendChild(aviso);
      }
      const remover = document.createElement('button');
      remover.type = 'button';
      remover.className = 'chip-anexo-remover';
      remover.title = 'Remove attachment';
      remover.setAttribute('aria-label', 'Remove ' + anexo.nome);
      remover.textContent = '×';
      remover.addEventListener('click', function () {
        estado.anexosPendentes = estado.anexosPendentes.filter(function (item) { return item.id !== anexo.id; });
        renderizarAnexosPendentes();
      });
      chip.appendChild(remover);
      elementos.listaAnexos.appendChild(chip);
    });
    elementos.listaAnexos.hidden = false;
    atualizarCompositor();
  }

  /**
   * Lê um objeto `File` como data URI (`data:<mime>;base64,...`) usando `FileReader.readAsDataURL`.
   *
   * @param {File} arquivo Arquivo selecionado, solto ou colado pelo usuário.
   * @param {string} [mimeForcado] Tipo MIME canônico opcional para normalizar cabeçalhos genéricos do navegador.
   * @return {Promise<string>} Data URI completo pronto para preview e API OpenAI.
   * @throws {Error} Se a leitura pelo navegador falhar.
   * @llmdoc Evita depender do servidor para pré-visualizar imagens e vídeos selecionados localmente.
   */
  function lerArquivoDataURL(arquivo, mimeForcado) {
    return new Promise(function (resolver, rejeitar) {
      const leitor = new FileReader();
      leitor.onload = function () {
        let bruto = String(leitor.result || '');
        if (mimeForcado) {
          const virgula = bruto.indexOf(',');
          if (virgula >= 0) {
            bruto = 'data:' + mimeForcado + ';base64,' + bruto.slice(virgula + 1);
          }
        }
        resolver(bruto);
      };
      leitor.onerror = function () { rejeitar(new Error('Failed to read ' + (arquivo.name || 'file'))); };
      leitor.readAsDataURL(arquivo);
    });
  }

  /**
   * Lê um objeto `File` como base64 puro (sem prefixo `data:...;base64,`).
   *
   * @param {File} arquivo Arquivo selecionado ou solto pelo usuário.
   * @return {Promise<string>} Conteúdo codificado em base64.
   * @throws {Error} Se a leitura pelo navegador falhar.
   * @llmdoc Usa `lerArquivoDataURL` para suportar arquivos binários grandes (PDFs) sem estourar a pilha.
   */
  async function lerArquivoBase64(arquivo) {
    const bruto = await lerArquivoDataURL(arquivo);
    const virgula = bruto.indexOf(',');
    return virgula >= 0 ? bruto.slice(virgula + 1) : bruto;
  }

  /**
   * Converte a resposta de `POST /api/anexos/extrair` (chaves em inglês) no formato interno do anexo.
   *
   * @param {Object} dados Corpo JSON da resposta (`name`, `category`, `extension`, `language`, `size_bytes`, `pages`,
   *        `characters`, `original_characters`, `truncated`, `estimated_tokens`, `extractor`, `text`).
   * @return {Object} Os campos que vieram na resposta, nas chaves internas do anexo (`nome`, `categoria`, ...).
   * @llmdoc As chaves internas continuam em português porque os anexos ficam gravados no histórico do `localStorage`;
   *         trocá-las tornaria ilegível o histórico já salvo. Pelo mesmo motivo a `category` pública (`code`, `text`,
   *         `pdf`) volta à categoria interna (`codigo`, `texto`, `pdf`), que o chat compara e que o histórico já salvo
   *         guarda; valor já interno passa igual. Campo ausente na resposta não sobrescreve o valor local.
   */
  function converterAnexoExtraido(dados) {
    const categoriasInternas = { code: 'codigo', text: 'texto' };
    const equivalencias = {
      name: 'nome',
      category: 'categoria',
      extension: 'extensao',
      language: 'linguagem',
      size_bytes: 'tamanho_bytes',
      pages: 'paginas',
      characters: 'caracteres',
      original_characters: 'caracteres_originais',
      truncated: 'truncado',
      estimated_tokens: 'tokens_estimados',
      extractor: 'extrator',
      text: 'texto'
    };
    const convertido = {};
    Object.keys(equivalencias).forEach(function (chave) {
      if (dados && dados[chave] !== undefined) convertido[equivalencias[chave]] = dados[chave];
    });
    if (Object.prototype.hasOwnProperty.call(categoriasInternas, convertido.categoria)) {
      convertido.categoria = categoriasInternas[convertido.categoria];
    }
    return convertido;
  }

  /**
   * Processa arquivos selecionados/arrastados/colados: lê imagens/vídeos localmente via `FileReader.readAsDataURL`
   * e envia texto/código/PDF ao backend (`POST /api/anexos/extrair`), com fallback visual para PDF escaneado.
   *
   * @param {FileList|Array<File>} listaArquivos Arquivos recebidos do input, drag-and-drop ou área de transferência.
   * @return {Promise<void>} Resolve quando todos os arquivos foram processados.
   * @llmdoc Imagens e vídeos não batem em `/api/anexos/extrair`; PDFs que retornam 422 (sem texto extraível)
   *         viram `pdf_visual` em base64 automaticamente quando o motor ativo suporta multimodal.
   */
  async function anexarArquivos(listaArquivos) {
    const arquivos = Array.from(listaArquivos || []).filter(Boolean);
    if (!arquivos.length || estado.gerando) return;
    mostrarErroAnexo('');
    const erros = [];
    for (const arquivo of arquivos) {
      const midia = classificarArquivoMidia(arquivo);
      if (midia) {
        if (arquivo.size > LIMITE_MIDIA_BYTES) {
          erros.push(midia.nome + ': exceeds the 24 MiB media limit.');
          continue;
        }
        if (totalBytesMidiaPendente() + arquivo.size > LIMITE_MIDIA_TOTAL_BYTES) {
          erros.push(midia.nome + ': exceeds the 42 MiB total media limit.');
          continue;
        }
        const idMidia = gerarId();
        const itemMidia = {
          id: idMidia,
          nome: midia.nome,
          categoria: midia.categoria,
          mime: midia.mime,
          extensao: midia.extensao,
          tamanho_bytes: arquivo.size,
          data_url: '',
          carregando: true
        };
        estado.anexosPendentes.push(itemMidia);
        renderizarAnexosPendentes();
        try {
          const dataUrl = await lerArquivoDataURL(arquivo, midia.mime);
          const alvoMidia = estado.anexosPendentes.find(function (a) { return a.id === idMidia; });
          if (alvoMidia) {
            alvoMidia.data_url = dataUrl;
            alvoMidia.carregando = false;
          }
        } catch (erro) {
          estado.anexosPendentes = estado.anexosPendentes.filter(function (a) { return a.id !== idMidia; });
          erros.push(midia.nome + ': ' + (erro.message || 'failed to read media'));
        }
        renderizarAnexosPendentes();
        continue;
      }

      if (arquivo.size > LIMITE_ANEXO_BYTES) {
        erros.push(arquivo.name + ': exceeds the 25 MB limit.');
        continue;
      }
      const id = gerarId();
      const ehPdf = arquivo.name.toLowerCase().endsWith('.pdf') || arquivo.type === 'application/pdf';
      const item = {
        id: id,
        nome: arquivo.name,
        categoria: ehPdf ? 'pdf' : 'texto',
        extensao: arquivo.name.includes('.') ? '.' + arquivo.name.split('.').pop().toLowerCase() : '',
        tamanho_bytes: arquivo.size,
        carregando: true
      };
      estado.anexosPendentes.push(item);
      renderizarAnexosPendentes();
      try {
        const conteudoBase64 = await lerArquivoBase64(arquivo);
        const resposta = await fetch('/api/anexos/extrair', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            nome: arquivo.name,
            tipo_mime: arquivo.type || '',
            conteudo_base64: conteudoBase64
          })
        });
        const dados = await resposta.json().catch(function () { return {}; });
        if (!resposta.ok) {
          const mensagemErro = String(dados.error || '');
          const pdfEscaneado = ehPdf && resposta.status === 422 &&
            mensagemErro.toLowerCase().includes('without extractable text');
          if (pdfEscaneado && estado.suportaMultimodal) {
            if (arquivo.size > LIMITE_MIDIA_BYTES) {
              throw new Error('scanned PDF exceeds the 24 MiB visual limit');
            }
            if (totalBytesMidiaPendente() + arquivo.size > LIMITE_MIDIA_TOTAL_BYTES) {
              throw new Error('total media exceeds the 42 MiB request limit');
            }
            const alvoPdf = estado.anexosPendentes.find(function (a) { return a.id === id; });
            if (alvoPdf) {
              Object.assign(alvoPdf, {
                categoria: 'pdf_visual',
                mime: 'application/pdf',
                data_url: 'data:application/pdf;base64,' + conteudoBase64,
                carregando: false
              });
            }
          } else {
            throw new Error(mensagemErro || ('HTTP ' + resposta.status));
          }
        } else {
          const alvo = estado.anexosPendentes.find(function (a) { return a.id === id; });
          if (alvo) {
            Object.assign(alvo, converterAnexoExtraido(dados), { carregando: false });
          }
        }
      } catch (erro) {
        estado.anexosPendentes = estado.anexosPendentes.filter(function (a) { return a.id !== id; });
        erros.push(arquivo.name + ': ' + (erro.message || 'extraction failed'));
      }
      renderizarAnexosPendentes();
    }
    if (erros.length) {
      mostrarErroAnexo(erros.join(' · '));
    }
  }

  /**
   * Formata um anexo extraído como bloco estruturado para o prompt enviado ao modelo.
   *
   * @param {Object} anexo Metadados e texto extraído do anexo.
   * @return {string} Bloco textual com cabeçalho e cerca segura.
   * @llmdoc Escolhe uma cerca maior que qualquer sequência de crases presente no conteúdo.
   */
  function formatarAnexoParaPrompt(anexo) {
    const texto = String(anexo.texto || '');
    const crases = texto.match(/`{3,}/g) || [];
    const tamanhoCerca = crases.reduce(function (m, s) { return Math.max(m, s.length + 1); }, 3);
    const cerca = '`'.repeat(tamanhoCerca);
    const detalhes = [];
    if (anexo.categoria === 'pdf') {
      detalhes.push('PDF');
      if (Number.isFinite(anexo.paginas)) detalhes.push(anexo.paginas + (anexo.paginas === 1 ? ' page' : ' pages'));
    } else if (anexo.linguagem) {
      detalhes.push(anexo.linguagem);
    } else {
      detalhes.push('text');
    }
    if (Number.isFinite(anexo.caracteres)) detalhes.push(anexo.caracteres + ' characters');
    if (anexo.truncado) detalhes.push('truncated');
    const lang = anexo.linguagem && anexo.linguagem !== 'text' ? anexo.linguagem : '';
    return `[Attachment: ${anexo.nome} (${detalhes.join(', ')})]\n${cerca}${lang}\n${texto}\n${cerca}`;
  }

  /**
   * Indica se um anexo é mídia visual enviada inline em base64 (`imagem`, `video` ou `pdf_visual`).
   *
   * @param {Object} anexo Item de anexo.
   * @return {boolean} Verdadeiro para mídia visual.
   * @llmdoc Centraliza a classificação para controle de orçamento em `anexarArquivos` e `montarMensagensAPI`.
   */
  function ehAnexoVisual(anexo) {
    return Boolean(anexo && (anexo.categoria === 'imagem' || anexo.categoria === 'video' || anexo.categoria === 'pdf_visual'));
  }

  /**
   * Estima o tamanho decodificado em bytes de um anexo visual a partir do `data_url` (ou `tamanho_bytes`).
   *
   * @param {Object} anexo Item de anexo visual.
   * @return {number} Quantidade estimada de bytes decodificados.
   * @llmdoc Calcula a partir da carga base64 quando presente para refletir exatamente o custo no corpo HTTP.
   */
  function estimarBytesMidia(anexo) {
    if (!anexo) return 0;
    if (typeof anexo.data_url === 'string' && anexo.data_url) {
      const idx = anexo.data_url.indexOf(',');
      const b64 = idx >= 0 ? anexo.data_url.slice(idx + 1) : anexo.data_url;
      const padding = b64.endsWith('==') ? 2 : (b64.endsWith('=') ? 1 : 0);
      return Math.max(0, Math.floor((b64.length * 3) / 4) - padding);
    }
    return Number.isFinite(anexo.tamanho_bytes) && anexo.tamanho_bytes > 0 ? anexo.tamanho_bytes : 0;
  }

  /**
   * Soma os bytes de mídias visuais já pendentes no compositor atual.
   *
   * @return {number} Soma de bytes decodificados das mídias visuais pendentes.
   * @llmdoc Permite recusar antes do envio quando o turno excede `LIMITE_MIDIA_TOTAL_BYTES` (42 MiB).
   */
  function totalBytesMidiaPendente() {
    return estado.anexosPendentes.reduce(function (acc, anexo) {
      return ehAnexoVisual(anexo) ? acc + estimarBytesMidia(anexo) : acc;
    }, 0);
  }

  /**
   * Gera o marcador textual limpo para mídias omitidas do histórico por falta de `data_url` ou orçamento.
   *
   * @param {Object} anexo Anexo visual cuja carga binária foi omitida neste envio.
   * @return {string} Resumo textual `[Previously attached image/video/PDF: <nome>]`.
   * @llmdoc Evita que turnos antigos travem a conversa em 400/413 preservando contexto para o modelo.
   */
  function resumoMidiaOmitida(anexo) {
    const rotulo = anexo.categoria === 'imagem'
      ? 'image'
      : anexo.categoria === 'video'
        ? 'video'
        : anexo.categoria === 'pdf_visual'
          ? 'PDF'
          : 'media';
    return '[Previously attached ' + rotulo + ': ' + (anexo.nome || rotulo) + ']';
  }

  /**
   * Combina anexos e texto digitado no conteúdo enviado para a API de chat.
   *
   * @param {Object} mensagem Mensagem salva na conversa.
   * @param {Object|null} [midiasPermitidas] Coleção (`.has()`) de anexos visuais que couberam no orçamento do histórico.
   * @return {string|Array<Object>} String em mensagens só de texto, ou array OpenAI multimodal
   *         (`image_url`, `video_url`, `file`, `text`) quando há anexos visuais permitidos.
   * @llmdoc Mensagens sem anexos visuais (ou cujas mídias excederam o orçamento acumulado de 32 MiB) enviam
   *         `content` como `string`, preservando compatibilidade e impedindo erro permanente 400/413.
   */
  function montarConteudoUsuarioAPI(mensagem, midiasPermitidas) {
    if (!Array.isArray(mensagem.anexos) || !mensagem.anexos.length) {
      return mensagem.conteudo;
    }
    const partesMidia = [];
    const blocosTexto = [];
    mensagem.anexos.forEach(function (anexo) {
      const permitido = !midiasPermitidas || midiasPermitidas.has(anexo);
      if (anexo.categoria === 'imagem' && anexo.data_url && permitido) {
        partesMidia.push({ type: 'image_url', image_url: { url: anexo.data_url } });
      } else if (anexo.categoria === 'video' && anexo.data_url && permitido) {
        partesMidia.push({ type: 'video_url', video_url: { url: anexo.data_url } });
      } else if (anexo.categoria === 'pdf_visual' && anexo.data_url && permitido) {
        partesMidia.push({ type: 'file', file: { filename: anexo.nome, file_data: anexo.data_url } });
      } else if (ehAnexoVisual(anexo)) {
        blocosTexto.push(resumoMidiaOmitida(anexo));
      } else {
        blocosTexto.push(formatarAnexoParaPrompt(anexo));
      }
    });
    const textoUsuario = (mensagem.conteudo || '').trim();
    if (textoUsuario) {
      blocosTexto.push(textoUsuario);
    }
    if (!partesMidia.length) {
      return blocosTexto.join('\n\n');
    }
    const textoFinal = blocosTexto.join('\n\n');
    if (textoFinal) {
      partesMidia.push({ type: 'text', text: textoFinal });
    }
    return partesMidia;
  }

  /**
   * Ajusta a altura do compositor ao texto e habilita o botão de enviar com texto ou anexos prontos.
   *
   * @return {void}
   * @llmdoc A altura máxima vem do CSS (`max-height`); bloqueia envio enquanto algum anexo estiver sendo extraído.
   */
  function atualizarCompositor() {
    const entrada = elementos.entrada;
    entrada.style.height = 'auto';
    entrada.style.height = entrada.scrollHeight + 'px';
    const carregandoAnexo = estado.anexosPendentes.some(function (a) { return a.carregando; });
    const temAnexoPronto = estado.anexosPendentes.some(function (a) { return !a.carregando; });
    const bloqueado = estado.gerando || Boolean(estado.trocandoModelo);
    elementos.enviar.disabled = bloqueado || carregandoAnexo || (!entrada.value.trim() && !temAnexoPronto);
    elementos.botaoAnexar.disabled = bloqueado;
    atualizarSeletorModeloEstado();
  }

  /**
   * Liga ou desliga o modo de geração na interface.
   *
   * @param {boolean} ativo Verdadeiro durante a geração.
   * @return {void}
   * @llmdoc Alterna Enviar e Parar, troca a dica de atalhos, redesenha a lista de conversas (abrir e apagar ficam
   *         desligados durante a geração) e acelera a consulta de `/api/estado`.
   */
  function definirGerando(ativo) {
    estado.gerando = ativo;
    renderizarLista();
    elementos.enviar.hidden = ativo;
    elementos.parar.hidden = !ativo;
    elementos.nova.disabled = ativo;
    elementos.progresso.hidden = !ativo;
    document.body.classList.toggle('gerando', ativo);
    elementos.atalhoTeclado.innerHTML = ativo ? 'Generating… <kbd>Esc</kbd> to stop' : TEXTO_ATALHOS;
    if (!ativo) estado.envio = null;
    atualizarCompositor();
    agendarConsultaEstado(0);
  }

  /**
   * Monta a lista de mensagens no formato OpenAI a partir da conversa.
   *
   * @param {Object} conversa Conversa ativa.
   * @return {Array<Object>} Mensagens `{role, content}`, com o sistema na frente quando houver.
   * @llmdoc Mensagens de erro ficam fora do histórico enviado. Da resposta do assistente vai só a resposta final
   *         (`conteudo`); o raciocínio guardado em `raciocinio` não volta ao modelo.
   */
  function montarMensagensAPI(conversa) {
    const lista = [];
    if (conversa.sistema.trim()) {
      lista.push({ role: 'system', content: conversa.sistema });
    }
    const validas = conversa.mensagens.filter(function (mensagem) { return !mensagem.erro; });
    const midiasPermitidas = new Set();
    let ultimoUsuarioIdx = -1;
    for (let i = validas.length - 1; i >= 0; i -= 1) {
      if (validas[i].papel === 'user') {
        ultimoUsuarioIdx = i;
        break;
      }
    }
    let bytesAcumulados = 0;
    for (let i = validas.length - 1; i >= 0; i -= 1) {
      const mensagem = validas[i];
      if (mensagem.papel !== 'user' || !Array.isArray(mensagem.anexos) || !mensagem.anexos.length) {
        continue;
      }
      const teto = i === ultimoUsuarioIdx ? LIMITE_MIDIA_TOTAL_BYTES : ORCAMENTO_MIDIA_HISTORICO_BYTES;
      for (let j = mensagem.anexos.length - 1; j >= 0; j -= 1) {
        const anexo = mensagem.anexos[j];
        if (!ehAnexoVisual(anexo) || !anexo.data_url) continue;
        const tamanho = estimarBytesMidia(anexo);
        if (bytesAcumulados + tamanho <= teto) {
          midiasPermitidas.add(anexo);
          bytesAcumulados += tamanho;
        }
      }
    }
    validas.forEach(function (mensagem) {
      const conteudo = mensagem.papel === 'user'
        ? montarConteudoUsuarioAPI(mensagem, midiasPermitidas)
        : mensagem.conteudo;
      lista.push({ role: mensagem.papel, content: conteudo });
    });
    return lista;
  }

  /**
   * Interpreta um bloco SSE e atualiza o acumulador da resposta.
   *
   * @param {string} bloco Bloco SSE completo (sem a linha vazia final).
   * @param {Object} acumulador Estado da resposta em curso.
   * @return {boolean} Verdadeiro quando chegou `[DONE]`.
   * @throws {Error} Quando o servidor envia um objeto `error` no fluxo.
   * @llmdoc Lê `choices[0].delta.content` (resposta), `choices[0].delta.reasoning_content` (raciocínio separado
   *         pelo servidor), `finish_reason`, `usage` (com `prompt_tokens_details.cached_tokens`) e, se o servidor
   *         mandar, as métricas do motor em `x_redline.metrics` (chaves em inglês: `prep_ms`,
   *         `ttft_with_prep_ms`, `mtp_acceptance`...).
   */
  function interpretarBlocoSSE(bloco, acumulador) {
    const dados = bloco.split('\n')
      .filter(function (linha) { return linha.indexOf('data:') === 0; })
      .map(function (linha) { return linha.slice(5).replace(/^ /, ''); })
      .join('\n');
    if (!dados) {
      return false;
    }
    if (dados.trim() === '[DONE]') {
      return true;
    }
    const pedaco = JSON.parse(dados);
    if (typeof pedaco.id === 'string') acumulador.id = pedaco.id;
    if (pedaco.error) {
      throw new Error(pedaco.error.message || JSON.stringify(pedaco.error));
    }
    const escolha = pedaco.choices && pedaco.choices[0];
    if (escolha) {
      const delta = escolha.delta || {};
      if ((delta.content || delta.reasoning_content) && acumulador.primeiroTrecho === null) {
        acumulador.primeiroTrecho = performance.now();
      }
      if (delta.reasoning_content) {
        acumulador.raciocinio += delta.reasoning_content;
      }
      if (delta.content) {
        acumulador.texto += delta.content;
      }
      if (escolha.finish_reason) {
        acumulador.motivo = escolha.finish_reason;
      }
    }
    if (pedaco.usage) {
      acumulador.uso = pedaco.usage;
    }
    const metricasMotor = pedaco.x_redline && pedaco.x_redline.metrics;
    if (metricasMotor) {
      acumulador.metricasMotor = metricasMotor;
    }
    return false;
  }

  /**
   * Consolida as métricas de uma resposta a partir do `usage`, das métricas do motor e do relógio local.
   *
   * @param {Object} acumulador Estado final da resposta.
   * @return {Object} Métricas `{tokens_prompt, tokens_reaproveitados, tokens_saida, decode_tok_s, ttft_ms, duracao_ms, ...}`.
   * @llmdoc As velocidades vêm do motor; o relógio do navegador mede apenas os marcos de apresentação e a duração total.
   *         O objeto devolvido mantém as chaves internas em português porque fica gravado no histórico do
   *         `localStorage`; só as leituras de `x_redline.metrics` usam os nomes em inglês do servidor.
   */
  function consolidarMetricas(acumulador) {
    const uso = acumulador.uso || {};
    const motor = acumulador.metricasMotor || {};
    const fim = acumulador.fim;
    const detalhes = uso.prompt_tokens_details || {};
    const tokensSaida = uso.completion_tokens;
    const metricas = {
      tokens_prompt: uso.prompt_tokens,
      tokens_reaproveitados: detalhes.cached_tokens !== undefined ? detalhes.cached_tokens : motor.reused_tokens,
      tokens_saida: tokensSaida,
      medicao_separada: true,
      cache_prefixo_disponivel: estado.cachePrefixo,
      prefill_tok_s: motor.prefill_tok_s ?? null,
      decode_tok_s: motor.decode_tok_s ?? null,
      preparo_ms: motor.prep_ms ?? null,
      ttft_ms: motor.ttft_ms ?? null,
      ttft_com_preparo_ms: motor.ttft_with_prep_ms ?? null,
      primeiro_trecho_ms: acumulador.primeiroTrecho === null ? null : acumulador.primeiroTrecho - acumulador.inicio,
      primeira_resposta_ms: acumulador.primeiraResposta === null ? null : acumulador.primeiraResposta - acumulador.inicio,
      duracao_ms: fim - acumulador.inicio,
      motivo: acumulador.interrompida ? 'interrompida' : acumulador.motivo
    };
    if (motor.mtp_acceptance !== undefined) {
      metricas.mtp_aceitacao = motor.mtp_acceptance;
    }
    return metricas;
  }

  /**
   * Monta o pedido com a preferência da conversa, quando houver.
   *
   * @param {Object} conversa Conversa que será enviada.
   * @return {Object} Corpo OpenAI, sem override quando o seletor usa o padrão.
   * @llmdoc Desligar envia só `enable_thinking=false`; escolher um esforço liga o raciocínio explicitamente.
   */
  function montarPedidoAPI(conversa) {
    const corpoPedido = {
      model: estado.modeloNome || estado.modelo || 'Qwen3.8-Flash-Next',
      messages: montarMensagensAPI(conversa),
      stream: true,
      stream_options: { include_usage: true },
      max_tokens: normalizarMaxTokens(conversa.max_tokens)
    };
    if (conversa.temperatura_personalizada) {
      corpoPedido.temperature = conversa.temperatura;
    }
    if (conversa.parar.length) {
      corpoPedido.stop = conversa.parar;
    }
    const modoRaciocinio = mapearEsforcoModelo(conversa.modo_raciocinio || '');
    if (modoRaciocinio === 'desligado') {
      corpoPedido.enable_thinking = false;
    } else if (modoRaciocinio) {
      corpoPedido.enable_thinking = true;
      corpoPedido.reasoning_effort = modoRaciocinio;
    }
    return corpoPedido;
  }

  /**
   * Abre o fluxo SSE da resposta: o `fetch` real ao motor ou, no modo de demonstração, o leitor simulado.
   *
   * @param {Object} corpoPedido Corpo OpenAI montado por `montarPedidoAPI`.
   * @param {AbortSignal} sinal Sinal do `AbortController` da geração.
   * @return {Promise<{read: Function}>} Leitor no contrato de `ReadableStreamDefaultReader`.
   * @throws {Error} Quando o servidor responde com status de erro (mensagem "HTTP <status>: <detalhe>").
   * @llmdoc Único ponto do script que chama a rota de geração; o modo de demonstração nunca chega ao `fetch`.
   */
  async function abrirFluxoResposta(corpoPedido, sinal) {
    if (estado.demo) {
      return criarLeitorDemo(sinal, corpoPedido);
    }
    const resposta = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Accept': 'text/event-stream' },
      body: JSON.stringify(corpoPedido),
      signal: sinal
    });
    if (!resposta.ok) {
      const textoErro = await resposta.text();
      let detalhe = textoErro;
      try {
        const json = JSON.parse(textoErro);
        detalhe = (json.error && json.error.message) || textoErro;
      } catch (ignorado) {
        detalhe = textoErro;
      }
      throw new Error('HTTP ' + resposta.status + ': ' + detalhe);
    }
    return resposta.body.getReader();
  }

  /**
   * Pede a resposta do modelo para a conversa ativa e a exibe em streaming.
   *
   * @return {Promise<void>} Resolve quando a resposta termina, é interrompida ou falha.
   * @llmdoc A mensagem do assistente só é gravada no fim; parar guarda o texto parcial marcado como interrompido.
   *         A rolagem acompanha o texto só enquanto `estado.colado` (usuário no fim da conversa).
   */
  async function pedirResposta() {
    const conversa = obterConversaAtiva();
    lerParametros();
    const corpoPedido = montarPedidoAPI(conversa);
    const mensagem = { papel: 'assistant', conteudo: '', raciocinio: '' };
    const acumulador = {
      texto: '', raciocinio: '', motivo: null, uso: null, metricasMotor: null, id: null,
      inicio: performance.now(), primeiroTrecho: null, primeiraResposta: null, fim: null, interrompida: false
    };
    estado.editandoIndice = -1;
    estado.envio = acumulador;
    conversa.mensagens.push(mensagem);
    definirGerando(true);
    atualizarAndamento('Sending to the server…');
    renderizarMensagens(true);
    const blocoMensagem = elementos.mensagens.lastElementChild;
    blocoMensagem.classList.add('em-curso');
    const corpoVisual = blocoMensagem.querySelector('.corpo');

    let quadroPendente = false;
    const atualizarVisual = function () {
      quadroPendente = false;
      if (estado.envio !== acumulador) return;
      const partes = { resposta: acumulador.texto, raciocinio: acumulador.raciocinio };
      const temResposta = Boolean(partes.resposta.trim());
      blocoMensagem.hidden = !temResposta && !partes.raciocinio.trim();
      elementos.progresso.hidden = temResposta;
      renderizarPartesResposta(corpoVisual, partes, true);
      if (temResposta && acumulador.primeiraResposta === null) {
        acumulador.primeiraResposta = performance.now();
        atualizarAndamento('Receiving the response…');
      } else if (acumulador.primeiraResposta === null && acumulador.primeiroTrecho !== null) {
        atualizarAndamento('Generating · waiting for the final answer…');
      }
      if (estado.colado) {
        rolarParaFim();
      }
    };

    estado.controlador = new AbortController();
    try {
      const leitor = await abrirFluxoResposta(corpoPedido, estado.controlador.signal);
      const decodificador = new TextDecoder();
      let buffer = '';
      let terminou = false;
      while (!terminou) {
        const lido = await leitor.read();
        if (lido.done) {
          break;
        }
        buffer += decodificador.decode(lido.value, { stream: true }).replace(/\r\n?/g, '\n');
        let separador = buffer.indexOf('\n\n');
        while (separador !== -1) {
          const bloco = buffer.slice(0, separador);
          buffer = buffer.slice(separador + 2);
          if (interpretarBlocoSSE(bloco, acumulador)) {
            terminou = true;
            break;
          }
          separador = buffer.indexOf('\n\n');
        }
        if (acumulador.primeiraResposta === null && acumulador.texto.trim()) {
          atualizarVisual();
        } else if (!quadroPendente) {
          quadroPendente = true;
          requestAnimationFrame(atualizarVisual);
        }
      }
      const resto = decodificador.decode().replace(/\r\n?/g, '\n');
      if (resto) {
        buffer += resto;
      }
      if (!terminou && buffer.trim()) {
        if (interpretarBlocoSSE(buffer, acumulador)) {
          terminou = true;
        }
      }
      if (!terminou && !acumulador.motivo) {
        throw new Error('Connection closed before completion');
      }
    } catch (erro) {
      if (erro.name === 'AbortError') {
        acumulador.interrompida = true;
      } else {
        acumulador.fim = performance.now();
        acumulador.interrompida = true;
        mensagem.conteudo = acumulador.texto;
        mensagem.raciocinio = acumulador.raciocinio;
        if (!mensagem.conteudo && !mensagem.raciocinio) {
          conversa.mensagens.pop();
        } else {
          if (acumulador.primeiraResposta === null && mensagem.conteudo.trim()) {
            acumulador.primeiraResposta = acumulador.fim;
          }
          mensagem.metricas = consolidarMetricas(acumulador);
        }
        conversa.mensagens.push({ papel: 'assistant', conteudo: erro.message, erro: true });
        finalizarResposta(conversa);
        return;
      }
    }
    acumulador.fim = performance.now();
    mensagem.conteudo = acumulador.texto;
    mensagem.raciocinio = acumulador.raciocinio;
    if (acumulador.primeiraResposta === null && mensagem.conteudo.trim()) {
      acumulador.primeiraResposta = performance.now();
    }
    mensagem.metricas = consolidarMetricas(acumulador);
    finalizarResposta(conversa);
  }

  /**
   * Define o título assim que a primeira mensagem entra no histórico.
   * @param {Object} conversa Conversa que recebeu a mensagem.
   * @return {void}
   * @llmdoc Conversas já nomeadas não mudam quando o prompt é editado ou a resposta é regenerada.
   */
  function atualizarTitulo(conversa) {
    if (conversa.titulo !== TITULO_PADRAO) return;
    const primeira = conversa.mensagens.find(function (mensagem) { return mensagem.papel === 'user'; });
    if (!primeira) return;
    const texto = (primeira.conteudo || '').replace(/\s+/g, ' ').trim();
    if (texto) {
      conversa.titulo = texto.slice(0, 48);
    } else if (Array.isArray(primeira.anexos) && primeira.anexos.length) {
      conversa.titulo = ('Attachment: ' + primeira.anexos[0].nome).slice(0, 48);
    }
  }

  /**
   * Encerra o ciclo de uma resposta: grava e redesenha.
   * @param {Object} conversa Conversa que recebeu a resposta.
   * @return {void}
   * @llmdoc Atualiza o título também em conversas antigas que ainda ficaram com o rótulo padrão. Preserva a posição
   *         de leitura quando o usuário subiu durante a geração.
   */
  function finalizarResposta(conversa) {
    estado.controlador = null;
    atualizarTitulo(conversa);
    salvarConversas();
    definirGerando(false);
    renderizarLista();
    renderizarMensagens();
  }

  /**
   * Envia o texto do compositor como nova mensagem do usuário.
   *
   * @return {void}
   * @llmdoc Ignora envio vazio ou durante a geração.
   */
  function enviar() {
    const texto = elementos.entrada.value;
    const carregandoAnexo = estado.anexosPendentes.some(function (a) { return a.carregando; });
    const anexosProntos = estado.anexosPendentes.filter(function (a) { return !a.carregando; });
    if (estado.gerando || carregandoAnexo || (!texto.trim() && !anexosProntos.length)) {
      return;
    }
    const conversa = obterConversaAtiva();
    estado.editandoIndice = -1;
    const mensagemUsuario = { papel: 'user', conteudo: texto };
    if (anexosProntos.length) {
      mensagemUsuario.anexos = anexosProntos.map(function (a) {
        const salvo = {
          nome: a.nome,
          categoria: a.categoria,
          extensao: a.extensao,
          linguagem: a.linguagem,
          tamanho_bytes: a.tamanho_bytes,
          paginas: a.paginas ?? null,
          caracteres: a.caracteres,
          caracteres_originais: a.caracteres_originais,
          truncado: Boolean(a.truncado),
          texto: a.texto
        };
        if (a.mime) salvo.mime = a.mime;
        if (a.data_url) salvo.data_url = a.data_url;
        return salvo;
      });
    }
    conversa.mensagens.push(mensagemUsuario);
    estado.anexosPendentes = [];
    mostrarErroAnexo('');
    renderizarAnexosPendentes();
    atualizarTitulo(conversa);
    elementos.tituloConversa.textContent = conversa.titulo;
    elementos.entrada.value = '';
    atualizarCompositor();
    salvarConversas();
    renderizarLista();
    pedirResposta();
  }

  /**
   * Descarta a última resposta (ou erro) e pede outra para a mesma pergunta.
   *
   * @return {void}
   * @llmdoc Remove tudo o que vem depois da última mensagem do usuário antes de reenviar.
   */
  function regenerar() {
    if (estado.gerando) {
      return;
    }
    const conversa = obterConversaAtiva();
    const indice = ultimoIndiceUsuario();
    if (indice < 0) {
      return;
    }
    estado.editandoIndice = -1;
    conversa.mensagens.length = indice + 1;
    salvarConversas();
    pedirResposta();
  }

  /**
   * Grava a edição da última mensagem do usuário e reenvia a conversa.
   *
   * @param {number} indice Índice da mensagem editada.
   * @param {string} texto Novo conteúdo.
   * @return {void}
   * @llmdoc Corta as respostas que vinham depois da mensagem editada; ignora chamadas durante geração ativa.
   */
  function salvarEdicao(indice, texto) {
    if (estado.gerando) {
      return;
    }
    const conversa = obterConversaAtiva();
    const msgAlvo = conversa && conversa.mensagens[indice];
    if (!msgAlvo) {
      return;
    }
    const temAnexos = Boolean(Array.isArray(msgAlvo.anexos) && msgAlvo.anexos.length);
    if (!texto.trim() && !temAnexos) {
      return;
    }
    conversa.mensagens[indice].conteudo = texto;
    conversa.mensagens.length = indice + 1;
    estado.editandoIndice = -1;
    salvarConversas();
    pedirResposta();
  }

  /**
   * Aborta a requisição em curso.
   *
   * @return {void}
   * @llmdoc O `AbortError` é tratado em `pedirResposta`, que guarda o texto parcial.
   */
  function parar() {
    if (estado.controlador) {
      estado.controlador.abort();
    }
  }

  /**
   * Agenda a próxima consulta de `/api/estado`.
   *
   * @param {number} atrasoMs Atraso até a consulta.
   * @return {void}
   * @llmdoc Cancela o agendamento anterior; o intervalo é curto durante a geração e longo em repouso.
   */
  function agendarConsultaEstado(atrasoMs) {
    clearTimeout(estado.temporizadorEstado);
    estado.temporizadorEstado = setTimeout(consultarEstado, atrasoMs);
  }

  /**
   * Traduz o modo do motor real (`active_model.mode`, um de `MODOS` de motor/real.py) para o tooltip do seletor.
   *
   * @param {string} modo Modo interno do motor.
   * @return {string} Rótulo de `ROTULOS_MODO_MOTOR`, ou `ROTULO_MODO_MOTOR_DESCONHECIDO` para modo fora da tabela.
   * @llmdoc O identificador interno não aparece na interface: modo novo sem entrada na tabela sai como texto genérico.
   */
  function rotularModoMotor(modo) {
    return Object.prototype.hasOwnProperty.call(ROTULOS_MODO_MOTOR, modo) ? ROTULOS_MODO_MOTOR[modo]
      : ROTULO_MODO_MOTOR_DESCONHECIDO;
  }

  /**
   * Traduz o modo dos pesos (`gdn_mxfp4_mode` do estado, os códigos de MODOS_GDN_MXFP4 de motor/base.py) para o
   * indicador do motor e para a dica do seletor.
   *
   * @param {number|undefined} modo Código do modo (0 a 4), ou ausente.
   * @return {{curto: string, longo: string}} Rótulo curto (indicador) e descrição (dica), em inglês.
   * @llmdoc Código fora da tabela aparece como modo desconhecido, sem mostrar o número cru como se fosse um modo válido.
   */
  function rotularModoPesos(modo) {
    const rotulos = {
      0: { curto: 'standard mode', longo: 'standard (GDN projections in INT8)' },
      1: { curto: 'fast mode', longo: 'fast (GDN projections in MXFP4)' },
      2: { curto: 'fast mode (sem_ab)', longo: 'fast sem_ab (GDN projections in MXFP4, b and a gates in INT8)' },
      3: { curto: 'fast mode (out)', longo: 'fast out (only the GDN out_proj in MXFP4)' },
      4: { curto: 'fast mode (out_miolo)', longo: 'fast out_miolo (GDN out_proj in MXFP4 except the edge layers)' }
    };
    return rotulos[modo] || { curto: 'unknown weights mode', longo: 'unknown (mode ' + modo + ')' };
  }

  /**
   * Atualiza o estado habilitado/desabilitado e a seleção do seletor de modelos no cabeçalho.
   *
   * @return {void}
   * @llmdoc Mantém o seletor travado enquanto houver geração em curso, troca ativa ou sem suporte no backend.
   */
  function atualizarSeletorModeloEstado() {
    if (!seletorModeloUI) return;
    const trocando = Boolean(estado.trocandoModelo);
    seletorModeloUI.definirEstadoVisual({ trocando: trocando });
    seletorModeloUI.definirDesabilitado(
      estado.demo || estado.gerando || trocando || !estado.trocaHabilitada || estado.modelosCatalogo.length < 2
    );
    const valorDesejado = trocando ? estado.trocandoModelo.destino : estado.modeloNome;
    seletorModeloUI.definirValor(valorDesejado || '', estado.modeloNome || 'Qwen3.8-Flash-Next');
    atualizarSeletorPerfil();
  }

  /**
   * Preenche e trava o seletor de perfil (vagas × contexto) com os perfis de todos os modelos, agrupados por modelo,
   * e o perfil vivo marcado.
   *
   * @return {void}
   * @llmdoc As opções são os `profiles` de cada modelo em `/api/modelos`, num `optgroup` por modelo (o ativo primeiro,
   *         na ordem do servidor), com o valor `<modelo>|<perfil>`: escolher um perfil de outro modelo troca modelo e
   *         perfil numa troca só. O perfil vivo vem de `active_profile` do `/api/estado` (a verdade do motor), e o "fora
   *         do catálogo" é o `cataloged` dado pelo servidor, não a comparação com o catálogo do navegador, que pode
   *         estar atrasado logo depois de uma troca. Perfil vivo que nenhuma produção declara aparece como opção extra
   *         "(not in catalog)" no grupo do modelo ativo e o selo fica em aviso, para nunca esconder um perfil que subiu
   *         sem escolha. Perfil que o servidor não troca (`switchable=false`; "(in validation)" quando `under_test`, o perfil
   *         cadastrado que ainda espera a prova física) e perfil de modelo indisponível aparecem
   *         desabilitados; o seletor só destrava com pelo menos um destino trocável diferente do vivo. As opções só são
   *         refeitas quando mudam, para a consulta periódica não fechar a lista aberta.
   */
  function atualizarSeletorPerfil() {
    if (!seletorPerfilUI) return;
    const modeloAtivo = estado.modelosCatalogo.find(function (m) { return m.active; }) || null;
    const vivo = estado.perfilAtivo;
    const trocando = Boolean(estado.trocandoModelo);
    const catalogado = !vivo || !vivo.id || vivo.cataloged !== false;
    const rotuloVivo = (vivo && (vivo.label || vivo.id)) || '';
    const valorVivo = modeloAtivo && vivo && vivo.id ? modeloAtivo.id + SEPARADOR_MODELO_PERFIL + vivo.id : '';
    let destinos = 0;
    const grupos = estado.modelosCatalogo.map(function (modelo) {
      const perfis = Array.isArray(modelo.profiles) ? modelo.profiles : [];
      const opcoes = perfis.map(function (perfil) {
        const valor = modelo.id + SEPARADOR_MODELO_PERFIL + perfil.id;
        const desligada = (!perfil.switchable || (modelo.available === false && !modelo.active)) && valor !== valorVivo;
        if (!desligada && valor !== valorVivo) destinos += 1;
        return {
          valor: valor,
          texto: (perfil.label || perfil.id) + (perfil.switchable ? '' : perfil.under_test ? ' (in validation)' : ' (not switchable)'),
          detalhe: perfil.production || '',
          dica: modelo.id + ' · production ' + perfil.production + ' · ' + perfil.slots + ' concurrent requests, ' +
            formatarNumero(perfil.context, 0) + ' tokens each (prompt + output)',
          desligada: desligada
        };
      });
      if (modelo.active && valorVivo && !opcoes.some(function (o) { return o.valor === valorVivo; })) {
        opcoes.push({ valor: valorVivo, texto: rotuloVivo + (catalogado ? '' : ' (not in catalog)'), detalhe: '', dica: '', desligada: false });
      }
      return { rotulo: modelo.name + (modelo.active ? ' (active)' : ''), opcoes: opcoes };
    }).filter(function (grupo) { return grupo.opcoes.length; });
    if (!grupos.length) {
      grupos.push({ rotulo: '', opcoes: [{ valor: '', texto: rotuloVivo || 'Profile unknown', detalhe: '', dica: '', desligada: false }] });
    }
    seletorPerfilUI.definirOpcoes(grupos);
    const desejado = trocando && estado.trocandoModelo.perfil
      ? estado.trocandoModelo.destino + SEPARADOR_MODELO_PERFIL + estado.trocandoModelo.perfil : valorVivo;
    seletorPerfilUI.definirValor(desejado, rotuloVivo || 'Profile unknown');
    const tituloPerfil = rotuloVivo
      ? 'Active profile: ' + rotuloVivo + ' per slot' + (catalogado ? '' : ' (not declared by any production of this model)') +
        (destinos ? '\nSelect a profile of this model or of another model to switch (one switch).'
          : '\nNo other switchable profile is registered.')
      : 'Active profile not reported by the engine';
    seletorPerfilUI.definirEstadoVisual({
      catalogado: catalogado,
      trocando: trocando,
      titulo: tituloPerfil
    });
    seletorPerfilUI.definirDesabilitado(
      estado.demo || estado.gerando || trocando || !estado.trocaHabilitada || destinos < 1
    );
  }

  /**
   * Marca a troca em curso no estado do chat e trava seletores e compositor enquanto o modal dela está aberto.
   *
   * @param {string} destino ID do modelo de destino.
   * @param {string|null} perfil ID do perfil de destino, ou null para o perfil padrão do modelo.
   * @param {Promise} promessa Promessa do modal (`ModalREDLINE.trocarModelo` ou `acompanharTroca`).
   * @param {HTMLElement|null} [focoOrigem=null] Gatilho que abriu o modal, restaurado após reabilitar os seletores.
   * @return {Promise<void>} Resolve depois de o modal fechar e o chat reler o catálogo e o estado.
   * @llmdoc O progresso, o fim e o erro ficam no modal; aqui só fica `estado.trocandoModelo` (destino e perfil, que o
   *         seletor mostra), limpo quando o modal fecha. O tempo do aviso "Restarting HTTP" vem do próprio modal
   *         (`ModalREDLINE.trocaEmProgressoDesde`), que só existe depois do Switch e até o fim.
   */
  async function seguirTrocaNoModal(destino, perfil, promessa, focoOrigem) {
    estado.trocandoModelo = { destino: destino, perfil: perfil };
    atualizarSeletorModeloEstado();
    atualizarCompositor();
    try {
      await promessa;
    } finally {
      estado.trocandoModelo = null;
      atualizarSeletorModeloEstado();
      atualizarCompositor();
      if (focoOrigem && focoOrigem.isConnected && !focoOrigem.disabled &&
          (!document.activeElement || document.activeElement === document.body)) {
        focoOrigem.focus({ preventScroll: true });
      }
      await consultarCatalogoModelos();
      if (focoOrigem && focoOrigem.isConnected && !focoOrigem.disabled &&
          (!document.activeElement || document.activeElement === document.body)) {
        focoOrigem.focus({ preventScroll: true });
      }
      agendarConsultaEstado(0);
    }
  }

  /**
   * Abre o progresso no modal comum quando o servidor relata uma troca em andamento que este chat não pediu.
   *
   * @param {Object|undefined} troca `model_switch` do `/api/estado` ou `switch` do `/api/modelos`.
   * @return {void}
   * @llmdoc `ModalREDLINE.acompanharTroca` não abre com outro modal aberto (a troca pedida aqui já está no modal dela)
   *         nem duas vezes a mesma troca; sem efeito no modo de demonstração.
   */
  function acompanharTrocaEmCurso(troca) {
    if (estado.demo || estado.trocandoModelo || !troca || !troca.in_progress) return;
    const promessa = window.ModalREDLINE.acompanharTroca(troca);
    if (promessa) seguirTrocaNoModal(troca.model || troca.production, troca.profile || null, promessa);
  }

  /**
   * Popula o seletor customizado de modelos no cabeçalho a partir do catálogo retornado por `GET /api/modelos`.
   *
   * @param {Object} catalogo Resposta de `/api/modelos`.
   * @return {void}
   * @llmdoc Preserva apenas nomes reais dos modelos Qwen; uma troca em andamento no catálogo abre o progresso no modal
   *         (`acompanharTrocaEmCurso`).
   */
  function aplicarCatalogoModelos(catalogo) {
    if (!catalogo || !Array.isArray(catalogo.models)) return;
    estado.modelosCatalogo = catalogo.models;
    estado.trocaHabilitada = Boolean(catalogo.switch_enabled);
    if (catalogo.active_profile) estado.perfilAtivo = catalogo.active_profile;
    if (seletorModeloUI) {
      seletorModeloUI.definirOpcoes(catalogo.models.map(function (item) {
        const dims = [];
        if (item.layers) dims.push(item.layers + 'L');
        if (item.experts) dims.push(item.experts + 'E' + (item.top_k ? ' top-' + item.top_k : ''));
        if (item.precision) dims.push(item.precision);
        return {
          valor: item.id,
          texto: item.name + (item.available === false ? ' (unavailable)' : ''),
          detalhe: dims.join(' · '),
          dica: item.description || '',
          desligada: item.available === false && !item.active
        };
      }));
    }
    if (catalogo.active_model) {
      if (estado.modeloAtivo && estado.modeloAtivo.id !== catalogo.active_model) {
        estado.modeloAtivo = null;
      }
      estado.modelo = catalogo.active_model;
      estado.modeloNome = catalogo.active_model;
      estado.modeloConfirmado = true;
    }
    atualizarOpcoesRaciocinio();
    atualizarSeletorModeloEstado();
    acompanharTrocaEmCurso(catalogo.switch);
  }

  /**
   * Consulta `GET /api/modelos` para atualizar o catálogo multi-modelo e o estado da troca.
   *
   * @return {Promise<void>} Resolve após atualizar ou ignorar falha transitória.
   * @llmdoc No modo de demonstração preenche catálogo local sem chamar o backend.
   */
  async function consultarCatalogoModelos() {
    if (estado.demo) {
      aplicarCatalogoModelos({
        active_model: 'Qwen3.8-Flash-Next',
        active_profile: { id: '4x65536', slots: 4, context: 65536, label: '4 slots × 65,536 tokens', production: 'B41439RMP17', cataloged: true },
        switch_enabled: false,
        models: [
          { id: 'Qwen3.8-Flash-Next', name: 'Qwen3.8-Flash-Next', active: true, available: true, gdn_mxfp4: false, gdn_mxfp4_mode: 0,
            profiles: [{ id: '4x65536', slots: 4, context: 65536, label: '4 slots × 65,536 tokens', production: 'B41439RMP17', switchable: true }] },
          { id: 'Qwen3.8-Flash-Next-fast', name: 'Qwen3.8-Flash-Next-fast', active: false, available: true, gdn_mxfp4: true, gdn_mxfp4_mode: 1 },
          { id: 'Qwen4-35B-A3B', name: 'Qwen4-35B-A3B', active: false, available: true, gdn_mxfp4: false, gdn_mxfp4_mode: 0 },
          { id: 'Qwen4-35B-A3B-fast', name: 'Qwen4-35B-A3B-fast', active: false, available: true, gdn_mxfp4: true, gdn_mxfp4_mode: 3 }
        ],
        switch: { in_progress: false, phase: 'done' }
      });
      return;
    }
    try {
      const resposta = await fetch('/api/modelos', { cache: 'no-store' });
      if (resposta.ok) {
        aplicarCatalogoModelos(await resposta.json());
      }
    } catch (ignorado) {
      /* Erro de rede durante reinício do HTTP 8080 é tratado pela sondagem contínua. */
    }
  }

  /**
   * Abre o modal comum da troca ao escolher outro modelo ou outro perfil de vagas no cabeçalho.
   *
   * @param {string} modeloDestino ID real do modelo escolhido (ex.: `Qwen4-35B-A3B`); na troca de perfil, o ativo.
   * @param {string|null} [perfilDestino=null] ID do perfil escolhido (ex.: `1x262144`), ou null para o perfil padrão
   *        do outro modelo.
   * @return {Promise<void>} Resolve depois de o modal fechar (cancelado, recusado, concluído ou com erro).
   * @llmdoc O modal (`ModalREDLINE.trocarModelo`) confirma com origem, destino e a produção que vai subir (a do perfil
   *         escolhido, ou a do padrão do outro modelo, em `/api/modelos`), avisa que a conversa em curso perde o
   *         contexto guardado no motor, envia `POST /api/modelo/trocar` (a troca de perfil é a mesma troca de produção,
   *         só com `perfil` no corpo) e mostra recusa, progresso e fim.
   */
  async function solicitarTrocaModelo(modeloDestino, perfilDestino) {
    const perfil = perfilDestino || null;
    const mesmoModelo = modeloDestino === estado.modeloNome;
    const mesmoPerfil = !perfil || (estado.perfilAtivo && estado.perfilAtivo.id === perfil);
    if (!modeloDestino || (mesmoModelo && mesmoPerfil) || estado.gerando || estado.trocandoModelo || estado.demo ||
        window.ModalREDLINE.aberto()) {
      atualizarSeletorModeloEstado();
      return;
    }
    const modeloCatalogo = estado.modelosCatalogo.find(function (m) { return m.id === modeloDestino; }) || null;
    const perfisDestino = (modeloCatalogo && Array.isArray(modeloCatalogo.profiles)) ? modeloCatalogo.profiles : [];
    const perfilEscolhido = perfil ? perfisDestino.find(function (p) { return p.id === perfil; }) || null
      : perfisDestino.find(function (p) { return p.default; }) || null;
    const vivo = estado.perfilAtivo || {};
    const focoOrigem = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    await seguirTrocaNoModal(modeloDestino, perfil, window.ModalREDLINE.trocarModelo({
      titulo: mesmoModelo ? 'Switch profile' : 'Switch model',
      origem: { modelo: estado.modeloNome, perfilRotulo: vivo.label || vivo.id || null, producao: vivo.production || null },
      destino: { modelo: modeloDestino, perfil: perfil, perfilRotulo: perfilEscolhido ? perfilEscolhido.label : null,
        producao: perfilEscolhido ? perfilEscolhido.production : null },
      observacao: 'The context kept in the engine for this chat is dropped; the chat history in this browser stays.'
    }), focoOrigem);
  }

  /**
   * Lê `/api/estado` e atualiza o indicador do cabeçalho e o progresso do prefill.
   *
   * @return {Promise<void>} Resolve depois de atualizar a interface e reagendar.
   * @llmdoc Endpoint ausente ou fora do ar vira "Engine unavailable", sem interromper o chat; durante troca de
   *         modelo mantém sondagem curta e, só com a troca em progresso no modal (`trocaEmProgressoDesde`, depois do
   *         Switch), mostra "Restarting HTTP" no cabeçalho enquanto o HTTP 8080 não responde, contando do pedido.
   */
  async function consultarEstado() {
    try {
      const resposta = await fetch('/api/estado', { cache: 'no-store' });
      if (!resposta.ok) {
        throw new Error('HTTP ' + resposta.status);
      }
      aplicarEstadoMotor(await resposta.json());
      if (!estado.modelosCatalogo.length) {
        await consultarCatalogoModelos();
      }
    } catch (erro) {
      const trocaDesde = window.ModalREDLINE.trocaEmProgressoDesde();
      if (trocaDesde !== null) {
        const segundos = Math.max(1, Math.round((Date.now() - trocaDesde) / 1000));
        elementos.estadoMotor.dataset.estado = 'queued';
        elementos.estadoTexto.textContent = 'Restarting HTTP (' + segundos + ' s)…';
      } else {
        elementos.estadoMotor.dataset.estado = 'unavailable';
        elementos.estadoTexto.textContent = 'Engine unavailable';
        elementos.estadoMotor.title = 'Engine unavailable';
        if (!estado.demo) atualizarAndamento('No engine update; waiting for the stream…');
      }
    }
    const proximoMs = estado.gerando ? INTERVALO_ESTADO_ATIVO_MS
      : (estado.trocandoModelo ? 1500 : INTERVALO_ESTADO_OCIOSO_MS);
    agendarConsultaEstado(proximoMs);
  }

  /**
   * Aplica o dicionário de `estado()` do motor ao indicador e à barra de progresso.
   *
   * @param {Object} dados Resposta de `/api/estado` (formato do contrato).
   * @return {void}
   * @llmdoc Mostra fila, contexto usado e o modo `-fast` (`gdn_mxfp4`, também na dica do seletor); a barra só reflete
   *         o motor durante a geração desta aba. No modo de demonstração o andamento é do fluxo simulado e o motor real
   *         não o altera. Guarda o perfil vivo (`active_profile`) para o seletor de perfil e mostra a partida do motor
   *         (`engine_start`): "Engine starting" enquanto a partida pedida pelas ferramentas de troca abre a troca do
   *         perfil carregado. Uma troca de modelo ou de perfil em andamento (`model_switch`) abre o progresso no modal
   *         (`acompanharTrocaEmCurso`).
   */
  function aplicarEstadoMotor(dados) {
    const nomeEstado = dados.state || 'unknown';
    const partida = (dados.engine_start && typeof dados.engine_start === 'object') ? dados.engine_start : null;
    const iniciando = Boolean(partida && partida.phase === 'starting');
    elementos.estadoMotor.dataset.estado = iniciando ? 'queued' : nomeEstado;
    const rotulos = { idle: 'Engine ready', queued: 'Engine busy', reading: 'Reading prompt', generating: 'Generating', error: 'Engine error' };
    let texto = iniciando ? 'Engine starting' : (rotulos[nomeEstado] || 'State not reported');
    if (dados.active_profile && typeof dados.active_profile === 'object') {
      estado.perfilAtivo = dados.active_profile;
    }
    let raciocinioPadraoMudou = false;
    if (typeof dados.default_reasoning === 'boolean' && dados.default_reasoning !== estado.raciocinioPadraoServidor) {
      estado.raciocinioPadraoServidor = dados.default_reasoning;
      raciocinioPadraoMudou = true;
    }
    const modoPesos = rotularModoPesos(dados.gdn_mxfp4_mode);
    if (dados.gdn_mxfp4 === true) {
      texto += ' · ' + modoPesos.curto;
    }
    if (dados.queue) {
      texto += ' · queue ' + dados.queue;
    }
    if (Number.isFinite(dados.context_used) && dados.context_used > 0 && Number.isFinite(dados.max_context)) {
      texto += ' · context ' + formatarNumero(dados.context_used, 0) + '/' + formatarNumero(dados.max_context, 0);
    }
    const ativo = (dados.active_model && typeof dados.active_model === 'object') ? dados.active_model : null;
    const idBruto = (ativo && ativo.id) || dados.model || dados.model_name || (ativo && ativo.name) || 'Qwen3.8-Flash-Next';
    const idModelo = String(idBruto).toLowerCase() === 'redline' ? 'Qwen3.8-Flash-Next' : idBruto;
    const nomeBruto = dados.model_name || (ativo && ativo.name) || idModelo;
    const nomeModelo = String(nomeBruto).toLowerCase() === 'redline' ? idModelo : nomeBruto;
    estado.modeloNome = idModelo;
    estado.modelo = idModelo;
    estado.modeloAtivo = ativo;
    estado.modeloConfirmado = true;
    atualizarOpcoesRaciocinio();
    if (raciocinioPadraoMudou && obterConversaAtiva()) {
      renderizarParametros();
    }
    const mm = (ativo && typeof ativo.multimodal === 'object' && ativo.multimodal) ? ativo.multimodal : null;
    estado.multimodal = mm;
    estado.suportaMultimodal = Boolean(mm && (mm.images || mm.videos || mm.visual_pdf));
    if (seletorModeloUI && !estado.modelosCatalogo.length) {
      seletorModeloUI.definirOpcoes([{ valor: idModelo, texto: nomeModelo, desligada: false }]);
    }
    const familiaCss = (ativo && (ativo.ui_family || ativo.id)) || String(idModelo).toLowerCase();
    elementos.seloModelo.dataset.familia = String(familiaCss).toLowerCase();
    const linhasTooltip = ['Active model: ' + (nomeModelo !== idModelo ? nomeModelo + ' (' + idModelo + ')' : idModelo)];
    if (ativo) {
      const dims = [];
      if (ativo.layers) dims.push(ativo.layers + ' layers');
      if (ativo.hidden) dims.push('hidden=' + ativo.hidden);
      if (ativo.experts) dims.push(ativo.experts + ' experts' + (ativo.top_k ? ' top-' + ativo.top_k : ''));
      if (dims.length) linhasTooltip.push('Architecture: ' + dims.join(' · '));
      if (ativo.weights_dir) linhasTooltip.push('Weights: ' + ativo.weights_dir);
      if (ativo.dll_dir || ativo.dll) linhasTooltip.push('Build: ' + [ativo.dll_dir, ativo.dll].filter(Boolean).join('\\'));
      if (ativo.mode) linhasTooltip.push('Mode: ' + rotularModoMotor(ativo.mode) + (ativo.slots ? ' (' + ativo.slots + ' slots)' : '') + (ativo.batch_route ? ' · ' + ativo.batch_route : ''));
      if (estado.suportaMultimodal) {
        const caps = [];
        if (mm.images) caps.push('images');
        if (mm.videos) caps.push('video');
        if (mm.visual_pdf) caps.push('scanned PDF');
        if (caps.length) linhasTooltip.push('Multimodal: ' + caps.join(', '));
      }
    }
    if (Number.isInteger(dados.gdn_mxfp4_mode)) {
      linhasTooltip.push('Weights mode: ' + modoPesos.longo);
    }
    if (Number.isFinite(dados.max_context)) {
      linhasTooltip.push('Max context: ' + formatarNumero(dados.max_context, 0) + ' tokens per slot');
    }
    if (estado.perfilAtivo && estado.perfilAtivo.label) {
      linhasTooltip.push('Profile: ' + estado.perfilAtivo.label + (estado.perfilAtivo.cataloged !== false ? '' : ' (not in catalog)'));
    }
    if (partida && partida.phase === 'failed') {
      linhasTooltip.push('Engine start failed: ' + (partida.error || 'no message'));
    } else if (partida && partida.phase === 'deferred') {
      linhasTooltip.push('Engine start deferred (the GPU queue asked for the bench): ' + (partida.reason || ''));
    }
    if (seletorModeloUI) {
      seletorModeloUI.definirEstadoVisual({ titulo: linhasTooltip.join('\n') });
    }
    atualizarSeletorModeloEstado();
    acompanharTrocaEmCurso(dados.model_switch);
    elementos.entrada.placeholder = 'Message ' + nomeModelo + '…';
    const conversaAtual = obterConversaAtiva();
    const tituloBase = (conversaAtual && conversaAtual.titulo) ? conversaAtual.titulo : 'Chat';
    const tituloAba = tituloBase + ' · ' + nomeModelo;
    if (document.title !== tituloAba) {
      document.title = tituloAba;
    }
    elementos.estadoTexto.textContent = texto;
    elementos.estadoMotor.title = texto + ' · model ' + nomeModelo;
    if (dados.prefix_cache?.available === true) {
      estado.cachePrefixo = true;
      elementos.resumoCache.textContent = 'History saved in this browser. Prefix cache active in the engine.';
    } else if (dados.prefix_cache?.available === false) {
      estado.cachePrefixo = false;
      elementos.resumoCache.textContent = 'History saved only in this browser. No prefix cache between messages.';
    }
    const envio = estado.envio;
    if (!envio || estado.demo) return;
    const atual = dados.current_request;
    if (envio.primeiraResposta !== null) {
      atualizarAndamento('Receiving the response…');
    } else if (envio.primeiroTrecho !== null) {
      atualizarAndamento('Generating · waiting for the final answer…');
    } else if (!envio.id) {
      atualizarAndamento('Sending to the server…');
    } else if (iniciando) {
      atualizarAndamento('Starting the engine with ' + idModelo +
        (estado.perfilAtivo && estado.perfilAtivo.label ? ' · ' + estado.perfilAtivo.label : '') +
        ' after the server restart (weights already loaded)…');
    } else if (atual?.id !== envio.id) {
      atualizarAndamento(dados.queue > 0 ? 'In the engine queue…' : 'Waiting for inference to start…');
    } else if (dados.real_engine?.session === 'preparing' || (nomeEstado === 'queued' && dados.real_engine)) {
      atualizarAndamento('Opening the engine session for ' + idModelo +
        (estado.perfilAtivo && estado.perfilAtivo.label ? ' · ' + estado.perfilAtivo.label : '') +
        ' (no session was open: released while idle or lent to the GPU queue) · weights already loaded');
    } else if (nomeEstado === 'reading') {
      const fracao = Number.isFinite(atual.progress) ? atual.progress : null;
      atualizarAndamento(fracao === null ? 'Reading the prompt…' : `Reading the prompt · ${formatarNumero(fracao * 100, 0)}%`, fracao);
    } else if (nomeEstado === 'generating') {
      atualizarAndamento('Generating · waiting for the first chunk…');
    } else {
      atualizarAndamento('Waiting for the request stream…');
    }
  }

  /**
   * Aplica o tema guardado (ou o escuro, padrão) e prepara a alternância.
   *
   * @return {void}
   * @llmdoc A chave `redline.tema` é a mesma que o painel usa, para o tema seguir entre as páginas.
   */
  function iniciarTema() {
    const guardado = localStorage.getItem(CHAVE_TEMA);
    document.documentElement.dataset.tema = guardado === 'claro' ? 'claro' : 'escuro';
    elementos.tema.addEventListener('click', function () {
      const novo = document.documentElement.dataset.tema === 'claro' ? 'escuro' : 'claro';
      document.documentElement.dataset.tema = novo;
      localStorage.setItem(CHAVE_TEMA, novo);
    });
  }

  /**
   * Abre a gaveta de conversas (tela estreita) ou o diálogo de parâmetros, ou fecha ambos.
   * @param {string} painel `conversas`, `parametros` ou vazio para fechar.
   * @return {void}
   * @llmdoc Em tela larga a lateral fica sempre visível e não é afetada aqui (ver `alternarLateral`).
   *         O diálogo nativo mantém o foco e fecha com Escape.
   */
  function mostrarPainel(painel) {
    const gavetaAberta = painel === 'conversas' && LARGURA_GAVETA.matches;
    document.body.classList.toggle('lateral-aberta', gavetaAberta);
    if (LARGURA_GAVETA.matches) elementos.abrirConversas.setAttribute('aria-expanded', String(gavetaAberta));
    const dialogo = elementos.painelParametros;
    if (painel === 'parametros' && !dialogo.open) dialogo.showModal();
    if (painel !== 'parametros' && dialogo.open) dialogo.close();
    elementos.abrirParametros.setAttribute('aria-expanded', String(dialogo.open));
  }

  /**
   * Mostra ou oculta a lista de conversas: gaveta em tela estreita, coluna recolhível em tela larga.
   *
   * @return {void}
   * @llmdoc O `aria-expanded` do botão acompanha a visibilidade real da lista.
   */
  function alternarLateral() {
    if (LARGURA_GAVETA.matches) {
      const abrir = !document.body.classList.contains('lateral-aberta');
      if (abrir) renderizarLista();
      mostrarPainel(abrir ? 'conversas' : '');
      return;
    }
    const recolhida = document.body.classList.toggle('lateral-recolhida');
    elementos.abrirConversas.setAttribute('aria-expanded', String(!recolhida));
  }

  /**
   * Liga todos os eventos da página.
   *
   * @return {void}
   * @llmdoc Enter envia, Shift+Enter quebra a linha (e composição de IME não dispara envio); Esc para a geração
   *         ou fecha a gaveta, nunca com o modal comum aberto (a Esc ali é dele). A rolagem marca `estado.colado` e um `ResizeObserver` mantém o fim visível quando
   *         o compositor cresce.
   */
  function ligarEventos() {
    elementos.compositor.addEventListener('submit', function (evento) {
      evento.preventDefault();
      enviar();
    });
    elementos.entrada.addEventListener('keydown', function (evento) {
      if (evento.key === 'Enter' && !evento.shiftKey && !evento.isComposing) {
        evento.preventDefault();
        enviar();
      }
    });
    elementos.entrada.addEventListener('input', atualizarCompositor);
    elementos.botaoAnexar.addEventListener('click', function () {
      if (!estado.gerando) elementos.entradaArquivos.click();
    });
    elementos.entradaArquivos.addEventListener('change', function () {
      const arquivos = elementos.entradaArquivos.files;
      if (arquivos && arquivos.length) {
        anexarArquivos(arquivos);
      }
      elementos.entradaArquivos.value = '';
    });
    elementos.entrada.addEventListener('paste', function (evento) {
      const dt = evento.clipboardData;
      if (!dt) return;
      const imagensColadas = [];
      if (dt.items && dt.items.length) {
        Array.from(dt.items).forEach(function (item) {
          if (item.kind === 'file' && item.type && item.type.startsWith('image/')) {
            const arq = item.getAsFile();
            if (arq) imagensColadas.push(arq);
          }
        });
      }
      if (imagensColadas.length) {
        evento.preventDefault();
        anexarArquivos(imagensColadas);
        return;
      }
      const itens = dt.files;
      const textoPlano = dt.getData('text/plain');
      if (itens && itens.length && !textoPlano) {
        evento.preventDefault();
        anexarArquivos(itens);
      }
    });
    const contemArquivos = function (evento) {
      const tipos = evento.dataTransfer && evento.dataTransfer.types;
      return Boolean(tipos && Array.from(tipos).includes('Files'));
    };
    document.addEventListener('dragover', function (evento) {
      if (contemArquivos(evento)) {
        evento.preventDefault();
        evento.dataTransfer.dropEffect = (estado.gerando || estado.trocandoModelo) ? 'none' : 'copy';
      }
    });
    document.addEventListener('drop', function (evento) {
      if (contemArquivos(evento)) {
        evento.preventDefault();
      }
    });
    elementos.principal.addEventListener('dragenter', function (evento) {
      if (!contemArquivos(evento)) return;
      evento.preventDefault();
      if (estado.gerando || estado.trocandoModelo) return;
      estado.arrastandoProfundidade += 1;
      elementos.zonaSoltar.hidden = false;
    });
    elementos.principal.addEventListener('dragover', function (evento) {
      if (!contemArquivos(evento)) return;
      evento.preventDefault();
      evento.dataTransfer.dropEffect = (estado.gerando || estado.trocandoModelo) ? 'none' : 'copy';
    });
    elementos.principal.addEventListener('dragleave', function (evento) {
      if (!contemArquivos(evento)) return;
      estado.arrastandoProfundidade = Math.max(0, estado.arrastandoProfundidade - 1);
      if (estado.arrastandoProfundidade === 0) {
        elementos.zonaSoltar.hidden = true;
      }
    });
    elementos.principal.addEventListener('drop', function (evento) {
      if (!contemArquivos(evento)) return;
      evento.preventDefault();
      estado.arrastandoProfundidade = 0;
      elementos.zonaSoltar.hidden = true;
      if (!estado.gerando && !estado.trocandoModelo && evento.dataTransfer && evento.dataTransfer.files && evento.dataTransfer.files.length) {
        anexarArquivos(evento.dataTransfer.files);
      }
    });
    elementos.parar.addEventListener('click', parar);
    document.addEventListener('keydown', function (evento) {
      if (evento.key !== 'Escape' || evento.defaultPrevented || elementos.painelParametros.open ||
          window.ModalREDLINE.aberto()) return;
      if (document.body.classList.contains('lateral-aberta')) {
        mostrarPainel('');
      } else if (estado.gerando) {
        evento.preventDefault();
        parar();
      }
    });
    elementos.abrirConversas.addEventListener('click', alternarLateral);
    elementos.veuLateral.addEventListener('click', function () { mostrarPainel(''); });
    LARGURA_GAVETA.addEventListener('change', function () {
      document.body.classList.remove('lateral-aberta');
      elementos.abrirConversas.setAttribute('aria-expanded',
        String(!LARGURA_GAVETA.matches && !document.body.classList.contains('lateral-recolhida')));
    });
    elementos.abrirParametros.addEventListener('click', function () { mostrarPainel('parametros'); });
    elementos.resumoParametros.addEventListener('click', function () { mostrarPainel('parametros'); });
    elementos.rapidoRaciocinio.addEventListener('change', function () {
      elementos.raciocinio.value = elementos.rapidoRaciocinio.value;
      lerParametros();
    });
    elementos.rapidoMaxTokens.addEventListener('change', function () {
      elementos.maxTokens.value = elementos.rapidoMaxTokens.value;
      lerParametros();
    });
    elementos.painelParametros.addEventListener('close', function () { elementos.abrirParametros.setAttribute('aria-expanded', 'false'); });
    elementos.painelParametros.addEventListener('click', function (evento) {
      if (evento.target === elementos.painelParametros) mostrarPainel('');
    });
    elementos.nova.addEventListener('click', function () {
      if (estado.gerando) {
        return;
      }
      estado.editandoIndice = -1;
      criarConversa();
      mostrarPainel('');
      renderizarTudo();
      elementos.entrada.focus();
    });
    [elementos.sistema, elementos.maxTokens, elementos.temperatura, elementos.parada, elementos.raciocinio].forEach(function (campo) {
      campo.addEventListener('input', lerParametros);
    });
    elementos.mensagens.addEventListener('click', function (evento) {
      const botao = evento.target.closest('.copiar-codigo');
      if (botao) {
        const codigo = botao.closest('.bloco-codigo').querySelector('code');
        copiarTexto(codigo.textContent, botao);
        return;
      }
      const sugestao = evento.target.closest('[data-sugestao]');
      if (sugestao) {
        elementos.entrada.value = sugestao.dataset.sugestao;
        atualizarCompositor();
        elementos.entrada.focus();
        elementos.entrada.setSelectionRange(elementos.entrada.value.length, elementos.entrada.value.length);
      }
    });
    elementos.rolagem.addEventListener('scroll', function () {
      const rolagem = elementos.rolagem;
      estado.colado = rolagem.scrollHeight - rolagem.scrollTop - rolagem.clientHeight < DISTANCIA_FIM_PX;
      elementos.irFim.hidden = estado.colado;
    }, { passive: true });
    elementos.irFim.addEventListener('click', rolarParaFim);
    new ResizeObserver(function () {
      if (estado.colado) rolarParaFim();
    }).observe(elementos.rolagem);
  }

  /**
   * Monta as conversas fictícias do modo de demonstração.
   *
   * @return {Array<Object>} Conversas no mesmo formato das guardadas, a primeira com raciocínio, código, tabela e métricas.
   * @llmdoc Só existe para validar a interface sem gerar no motor; nada daqui é gravado.
   */
  function montarConversasDemo() {
    const agora = Date.now();
    const dia = 86400000;
    const base = {
      sistema: '',
      max_tokens: PARAMETROS_PADRAO.max_tokens,
      temperatura: PARAMETROS_PADRAO.temperatura,
      temperatura_personalizada: false,
      parar: []
    };
    const raciocinio = 'The user wants to understand prefix caching. I should explain the idea, show a short ' +
      'Python example and compare the costs in a table.';
    const resposta = 'The **prefix cache** keeps the attention state (the *K* and *V* matrices) of tokens that were already read. ' +
      'When a new message starts with the same text, the engine skips reading that part and only processes what is new.\n\n' +
      '### How it works\n\n' +
      '1. The prompt is split into fixed-size blocks.\n' +
      '2. Each block gets a key from the content of the previous tokens.\n' +
      '3. On the next request, blocks with a known key are reused.\n\n' +
      '```python\ndef reuse(prefix, cache):\n    """Return how many prefix tokens are already cached."""\n' +
      '    read = 0\n    for block in split(prefix, size=256):\n        if hash(block) not in cache:\n            break\n' +
      '        read += len(block)\n    return read\n```\n\n' +
      '| Scenario | Tokens read | Time to 1st token |\n|:--|--:|--:|\n' +
      '| No cache | 4,096 | 2.10 s |\n| Partial cache | 1,024 | 0.58 s |\n| Full cache | 12 | 0.04 s |\n\n' +
      '> The gain depends on the start of the prompt being **identical**: changing one comma at the beginning invalidates everything after it.\n\n' +
      'In long chats, this avoids rereading the history on every message; `cached_tokens` in `usage` measures the reuse.';
    const metricas = {
      tokens_prompt: 412, tokens_saida: 286, medicao_separada: true, cache_prefixo_disponivel: false,
      prefill_tok_s: 1873.4, decode_tok_s: 31.6, preparo_ms: 42, ttft_ms: 231, ttft_com_preparo_ms: 273,
      primeiro_trecho_ms: 301, primeira_resposta_ms: 2150, duracao_ms: 9310, motivo: 'stop', mtp_aceitacao: 0.71
    };
    return [
      Object.assign({ id: 'demo-1', titulo: 'How prefix caching works', criada: agora, mensagens: [
        { papel: 'user', conteudo: 'Explain, with a simple example, how prefix caching works in language models.' },
        { papel: 'assistant', conteudo: resposta, raciocinio: raciocinio, metricas: metricas },
        { papel: 'user', conteudo: 'And what is the most common block size?' },
        { papel: 'assistant', raciocinio: 'Short answer.', conteudo: 'It is usually between **16 and 256 tokens**. Smaller blocks reuse more, but cost more metadata.',
          metricas: Object.assign({}, metricas, { tokens_prompt: 734, tokens_saida: 41, prefill_tok_s: 1921.0, decode_tok_s: 33.2, duracao_ms: 1840, mtp_aceitacao: 0.74 }) }
      ] }, base),
      Object.assign({ id: 'demo-2', titulo: 'Table comparing databases', criada: agora - dia, mensagens: [] }, base),
      Object.assign({ id: 'demo-3', titulo: 'Proposal text review', criada: agora - 3 * dia, mensagens: [] }, base),
      Object.assign({ id: 'demo-4', titulo: 'PowerShell backup script', criada: agora - 40 * dia, mensagens: [] }, base)
    ];
  }

  /**
   * Espera um intervalo, rejeitando com `AbortError` se a geração for parada antes.
   *
   * @param {number} ms Intervalo em milissegundos.
   * @param {AbortSignal} sinal Sinal da geração.
   * @return {Promise<void>} Resolve ao fim do intervalo.
   * @throws {DOMException} `AbortError` quando o sinal é abortado.
   * @llmdoc Usado só pelo leitor simulado do modo de demonstração.
   */
  function esperar(ms, sinal) {
    return new Promise(function (resolver, rejeitar) {
      let temporizador = null;
      const abortar = function () {
        clearTimeout(temporizador);
        rejeitar(new DOMException('Generation stopped', 'AbortError'));
      };
      if (sinal.aborted) {
        abortar();
        return;
      }
      temporizador = setTimeout(function () {
        sinal.removeEventListener('abort', abortar);
        resolver();
      }, ms);
      sinal.addEventListener('abort', abortar, { once: true });
    });
  }

  /**
   * Cria um leitor que simula o SSE do motor no modo de demonstração.
   *
   * @param {AbortSignal} sinal Sinal da geração (parar interrompe a simulação).
   * @param {Object} corpoPedido Corpo montado por `montarPedidoAPI`; a última pergunta é citada na resposta.
   * @return {{read: Function}} Leitor no contrato de `ReadableStreamDefaultReader`, com bytes SSE.
   * @llmdoc Simula leitura do prompt com barra determinada, raciocínio em `reasoning_content` (como o servidor o
   *         separa), resposta em Markdown, `usage` e `x_redline.metrics`. Os números são fictícios e o pedido nunca
   *         sai do navegador.
   */
  function criarLeitorDemo(sinal, corpoPedido) {
    const codificador = new TextEncoder();
    const id = 'demo-' + gerarId();
    const ultimaUsuario = (corpoPedido && Array.isArray(corpoPedido.messages))
      ? corpoPedido.messages.filter(function (m) { return m && m.role === 'user'; }).pop()
      : null;
    const conteudoBruto = ultimaUsuario ? ultimaUsuario.content : '';
    const textoPergunta = Array.isArray(conteudoBruto)
      ? conteudoBruto
        .filter(function (parte) { return parte && parte.type === 'text' && typeof parte.text === 'string'; })
        .map(function (parte) { return parte.text; })
        .join(' ')
      : String(conteudoBruto || '');
    const pergunta = (textoPergunta.replace(/\s+/g, ' ').trim() || '(attachment)').slice(0, 90);
    const raciocinio = 'This is a simulated answer. I will organize the main points, give an example and close with a short table.';
    const resposta = '**Demo** answer for: _' + pergunta + '_\n\n' +
      'Nothing was sent to the engine. This text shows how the interface behaves during the stream:\n\n' +
      '- the text arrives in chunks and scrolling follows while you are at the bottom;\n' +
      '- if you scroll up, scrolling stops and the **Latest** button appears;\n' +
      '- the stop button (or `Esc`) stops and keeps the partial text.\n\n' +
      '```js\nconst rate = tokens / seconds;\nconsole.log(`${rate.toFixed(1)} tok/s`);\n```\n\n' +
      '| Phase | Simulated |\n|:--|:-:|\n| Prompt reading | yes |\n| Generation | yes |\n';
    const sse = function (objeto) { return 'data: ' + JSON.stringify(objeto) + '\n\n'; };
    const delta = function (campo, texto) {
      return sse({ id: id, choices: [{ index: 0, delta: { [campo]: texto }, finish_reason: null }] });
    };
    const pedacos = function (texto) { return texto.match(/\S+\s*|\s+/g) || []; };
    const fila = [{ atraso: 0, texto: sse({ id: id, choices: [{ index: 0, delta: { role: 'assistant' }, finish_reason: null }] }) }];
    pedacos(raciocinio).forEach(function (p, i) { fila.push({ atraso: i ? 45 : 120, texto: delta('reasoning_content', p) }); });
    pedacos(resposta).forEach(function (p, i) { fila.push({ atraso: i ? 35 : 200, texto: delta('content', p) }); });
    const saida = fila.length;
    fila.push({ atraso: 60, texto: sse({ id: id, choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] }) });
    fila.push({ atraso: 10, texto: sse({ id: id, choices: [], usage: { prompt_tokens: 128, completion_tokens: saida, prompt_tokens_details: { cached_tokens: 0 } },
      x_redline: { metrics: { prefill_tok_s: 1650.0, decode_tok_s: 28.4, prep_ms: 40, ttft_ms: 210, ttft_with_prep_ms: 250, mtp_acceptance: 0.68 } } }) });
    fila.push({ atraso: 0, texto: 'data: [DONE]\n\n' });
    let indice = 0;
    let leuPrompt = false;
    return {
      read: async function () {
        if (!leuPrompt) {
          leuPrompt = true;
          for (let passo = 0; passo <= 10; passo++) {
            atualizarAndamento('Reading the prompt · ' + passo * 10 + '% (demo)', passo / 10);
            await esperar(110, sinal);
          }
        }
        if (indice >= fila.length) return { done: true, value: undefined };
        const item = fila[indice++];
        await esperar(item.atraso, sinal);
        return { done: false, value: codificador.encode(item.texto) };
      }
    };
  }

  iniciarTema();
  carregarConversas();
  elementos.seloDemo.hidden = !estado.demo;
  elementos.abrirConversas.setAttribute('aria-expanded', String(!LARGURA_GAVETA.matches));
  ligarEventos();
  renderizarTudo();
  atualizarCompositor();
  consultarCatalogoModelos();
  agendarConsultaEstado(0);
})();
