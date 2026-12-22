/**
 * @file Modal próprio do REDLINE, comum ao painel (`GET /`) e ao chat (`GET /chat`): as confirmações e os avisos da
 * interface usam este modal, nunca as caixas nativas do navegador.
 *
 * Responsabilidades:
 * - Abrir um `<dialog>` nativo (sem biblioteca) com título, conteúdo e botões; Esc e clique fora cancelam só quando o
 *   modal está numa etapa cancelável.
 * - Confirmação simples (`confirmar`), por exemplo para apagar uma conversa do chat.
 * - Troca de modelo ou de perfil (`trocarModelo`): confirmação com origem, destino e a produção que vai subir;
 *   `POST /api/modelo/trocar`; recusa do servidor (400, 409, 501) no próprio modal; e, depois do 202, o progresso no
 *   mesmo modal pelas fases de `switch` de `GET /api/modelos`, com tempo decorrido, tolerância à queda do HTTP no
 *   reinício e fim em "done" ou em erro com o motivo.
 * - Acompanhar uma troca já em andamento que a página encontrou (`acompanharTroca`), com o mesmo progresso.
 *
 * @package redline.server.front.comum
 * @llmdoc Exposto em `window.ModalREDLINE`. Textos visíveis em inglês (superfície pública REDLINE); identificadores e
 *         comentários em português. Todo dado do servidor entra por `textContent`, nunca por `innerHTML`. Um modal por
 *         vez: pedir outro com um aberto é erro explícito, exceto `acompanharTroca`, que só não abre. As fases são as
 *         que `ControladorTrocaModelo.solicitar_troca` e o `trocar_lote_producao.sh` gravam no estado da troca.
 */
'use strict';

(() => {
  const ETAPAS_TROCA = [
    { fase: 'iniciando', rotulo: 'Request accepted' },
    { fase: 'preparando', rotulo: 'Preparing the switch' },
    { fase: 'pausando_atual', rotulo: 'Pausing the current engine' },
    { fase: 'instalando_destino', rotulo: 'Installing the new production' },
    { fase: 'subindo_destino', rotulo: 'Starting the new engine and restarting the HTTP server' },
    { fase: 'concluido', rotulo: 'Done' },
  ];
  // Fase pública (inglês) que o servidor publica em `switch.phase` mapeada à etapa visual (ids internos de
  // ETAPAS_TROCA): as do orquestrador MI300X (`model_switcher.py`) e as do roteiro antigo de troca de produção.
  // `waiting_for_health` não move o destaque, como antes.
  const ALIASES_FASE_TROCA = {
    preparing: 'preparando',
    pausing_current: 'pausando_atual',
    installing_target: 'instalando_destino',
    starting_target: 'subindo_destino',
    done: 'concluido',
    preparing_config: 'preparando',
    restarting_worker: 'pausando_atual',
    waiting_for_worker: 'instalando_destino',
    restarting_http: 'subindo_destino',
  };
  const FASES_DE_ERRO = { error: 'failed', expired: 'expired' };
  // Prazo máximo de espera pela confirmação da troca: 8 min cobre com folga o prazo do worker MI300X (420 s)
  // e segue abaixo da expiração de 600 s do servidor (EXPIRACAO_TROCA_S).
  const PRAZO_TROCA_MS = 8 * 60 * 1000;

  /**
   * Converte o nome de fase vindo do servidor (APU ou MI300X) no índice correspondente de `ETAPAS_TROCA`.
   * @param {string|null|undefined} fase Nome da fase reportada em `/api/modelos` (`switch.phase`).
   * @returns {number} Índice em `ETAPAS_TROCA`, ou `-1` se a fase for desconhecida.
   * @llmdoc Permite que as fases públicas do `model_switcher.py` (`preparing_config`, `restarting_worker`,
   *         `waiting_for_worker`, `restarting_http`, `done`) avancem o mesmo roteiro visual, junto com as do roteiro
   *         antigo (`preparing`, `pausing_current`, `installing_target`, `starting_target`). A fase local `iniciando`
   *         (pedido aceito, antes da primeira sondagem) casa direto com a primeira etapa.
   */
  function indiceEtapaPorFase(fase) {
    const canonica = Object.prototype.hasOwnProperty.call(ALIASES_FASE_TROCA, fase)
      ? ALIASES_FASE_TROCA[fase]
      : fase;
    return ETAPAS_TROCA.findIndex((e) => e.fase === canonica);
  }
  const INTERVALO_SONDAGEM_MS = 1000;
  const PRAZO_REQUISICAO_SONDAGEM_MS = 4000;
  const PRAZO_POST_TROCA_MS = 30000;
  // Tempo máximo em que o servidor, respondendo, pode não trazer esta troca no estado (arquivo sendo regravado) antes
  // de virar erro.
  const LIMITE_SEM_TROCA_MS = 15000;

  let modalAberto = null;
  let progressoDesde = null;
  const rotulosAcompanhados = new Set();

  /**
   * Cria um elemento com classe e texto opcionais.
   * @param {string} etiqueta Nome da etiqueta HTML.
   * @param {string} [classe] Classe CSS.
   * @param {string} [texto] Texto, posto por `textContent`.
   * @returns {HTMLElement} Elemento novo, ainda fora do documento.
   * @llmdoc Único caminho de texto do servidor para a tela: nada passa por `innerHTML`.
   */
  function criar(etiqueta, classe, texto) {
    const elemento = document.createElement(etiqueta);
    if (classe) elemento.className = classe;
    if (texto !== undefined && texto !== null) elemento.textContent = String(texto);
    return elemento;
  }

  /**
   * Formata uma duração em milissegundos como `m:ss`.
   * @param {number} ms Duração.
   * @returns {string} Texto como `1:05`.
   * @llmdoc Usado no tempo decorrido da troca e no aviso de servidor fora do ar.
   */
  function formatarDuracao(ms) {
    const total = Math.max(0, Math.floor(ms / 1000));
    return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`;
  }

  /**
   * Junta modelo e perfil num texto só.
   * @param {string|null} modelo ID do modelo.
   * @param {string|null} perfilRotulo Rótulo do perfil (`4 slots × 65,536 tokens`), ou null.
   * @returns {string} Texto como `Qwen4-35B-A3B · 1 slot × 262,144 tokens`.
   * @llmdoc Modelo ausente aparece como "unknown model", nunca como vazio.
   */
  function descreverModeloPerfil(modelo, perfilRotulo) {
    return (modelo || 'unknown model') + (perfilRotulo ? ` · ${perfilRotulo}` : '');
  }

  /**
   * Abre um modal novo, com título, área de conteúdo e barra de botões.
   * @param {{titulo: string, aoCancelar: (function(): void|null)}} opcoes Título e o que Esc e clique fora fazem de
   *        início (null: nada, o modal não é cancelável).
   * @returns {{dialogo: HTMLDialogElement, titulo: HTMLElement, conteudo: HTMLElement, acoes: HTMLElement,
   *           definirCancelamento: function((function(): void|null)): void, focar: function(): void,
   *           fechar: function(): void}} Partes do modal aberto.
   * @throws {Error} Quando já existe um modal aberto.
   * @llmdoc Usa `showModal`, que deixa o resto da página inerte. A Esc é tratada só aqui, num `keydown` na captura da
   *         `window` enquanto o modal existe: o `preventDefault` impede o pedido de fechamento do navegador (o
   *         CloseWatcher do Chrome) qualquer que seja o alvo, mesmo com o foco no `body`, e o `stopPropagation`
   *         impede que a tecla chegue aos atalhos da página (parar a geração, fechar a gaveta do chat); com
   *         cancelamento definido, a Esc o executa. O `cancel` que chegar por outro caminho é barrado igual, e um
   *         `close` que não veio de `fechar()` cancela (com cancelamento definido) ou reabre o modal, para o
   *         diálogo nunca sumir com a promessa pendente. O clique fora só conta quando o botão do mouse desceu e subiu
   *         no fundo, para seleção de texto arrastada não fechar. Cada etapa troca a ação com `definirCancelamento`, e
   *         `focar` devolve o foco à caixa quando o botão focado some.
   */
  function abrirModal(opcoes) {
    if (modalAberto) throw new Error('A dialog is already open.');
    const focoAnterior = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const dialogo = criar('dialog', 'modal-redline');
    const caixa = criar('div', 'modal-redline-caixa');
    caixa.tabIndex = -1;
    const titulo = criar('h2', 'modal-redline-titulo', opcoes.titulo);
    titulo.id = `modal-redline-titulo-${Date.now()}`;
    dialogo.setAttribute('aria-labelledby', titulo.id);
    const conteudo = criar('div', 'modal-redline-conteudo');
    const acoes = criar('div', 'modal-redline-acoes');
    caixa.append(titulo, conteudo, acoes);
    dialogo.appendChild(caixa);
    let aoCancelar = null;
    let desceuNoFundo = false;
    let fechando = false;
    const tratarEsc = (evento) => {
      if (evento.key !== 'Escape') return;
      evento.preventDefault();
      evento.stopPropagation();
      if (aoCancelar) aoCancelar();
    };
    window.addEventListener('keydown', tratarEsc, true);
    dialogo.addEventListener('cancel', (evento) => {
      evento.preventDefault();
      if (aoCancelar) aoCancelar();
    });
    dialogo.addEventListener('close', () => {
      if (fechando) return;
      if (aoCancelar) aoCancelar();
      else dialogo.showModal();
    });
    dialogo.addEventListener('mousedown', (evento) => { desceuNoFundo = evento.target === dialogo; });
    dialogo.addEventListener('click', (evento) => {
      if (evento.target === dialogo && desceuNoFundo && aoCancelar) aoCancelar();
      desceuNoFundo = false;
    });
    const modal = {
      dialogo, titulo, conteudo, acoes,
      definirCancelamento(acao) { aoCancelar = acao; dialogo.dataset.cancelavel = acao ? 'sim' : 'nao'; },
      focar() { caixa.focus(); },
      fechar() {
        fechando = true;
        window.removeEventListener('keydown', tratarEsc, true);
        if (modalAberto === modal) modalAberto = null;
        if (dialogo.open) dialogo.close();
        dialogo.remove();
        if (focoAnterior && focoAnterior.isConnected && !focoAnterior.disabled) {
          try {
            focoAnterior.focus({ preventScroll: true });
          } catch (ignorado) {
            /* Elemento não focável no momento do fechamento. */
          }
        }
      },
    };
    modal.definirCancelamento(opcoes.aoCancelar);
    document.body.appendChild(dialogo);
    dialogo.showModal();
    modalAberto = modal;
    return modal;
  }

  /**
   * Põe no modal o botão Close de um fim e faz Esc e clique fora fecharem também.
   * @param {Object} modal Modal aberto (`abrirModal`).
   * @param {function(): void} aoFechar O que fazer depois de fechar (entregar o resultado).
   * @returns {void}
   * @llmdoc Comum aos fins da troca (recusa, já ativo, "done" e erro).
   */
  function oferecerFechar(modal, aoFechar) {
    const fechar = () => { modal.fechar(); aoFechar(); };
    modal.acoes.textContent = '';
    const botao = criarBotao('Close', 'primario', fechar);
    modal.acoes.appendChild(botao);
    modal.definirCancelamento(fechar);
    botao.focus();
  }

  /**
   * Cria um botão do modal.
   * @param {string} rotulo Texto do botão.
   * @param {string} tipo `primario`, `perigo` ou `secundario`.
   * @param {function(): void} acao Ação do clique.
   * @returns {HTMLButtonElement} Botão pronto.
   * @llmdoc Sempre `type="button"`, para nenhum botão enviar formulário da página.
   */
  function criarBotao(rotulo, tipo, acao) {
    const botao = criar('button', `modal-redline-botao modal-redline-botao-${tipo}`, rotulo);
    botao.type = 'button';
    botao.addEventListener('click', acao);
    return botao;
  }

  /**
   * Pede uma confirmação simples.
   * @param {{titulo: string, mensagem: string, rotuloConfirmar?: string, perigo?: boolean}} opcoes Título,
   *        mensagem, texto do botão de confirmar (padrão "OK") e se a ação é destrutiva (botão em cor de perigo).
   * @returns {Promise<boolean>} Verdadeiro quando confirmado; falso em Cancel, Esc ou clique fora.
   * @throws {Error} Quando já existe um modal aberto.
   * @llmdoc O foco começa no botão de confirmar, como nas caixas de confirmação do sistema.
   */
  function confirmar(opcoes) {
    return new Promise((resolver) => {
      const modal = abrirModal({ titulo: opcoes.titulo, aoCancelar: () => responder(false) });
      /**
       * Fecha o modal e entrega a resposta.
       * @param {boolean} resposta Resposta do usuário.
       * @returns {void}
       * @llmdoc Chamado pelos dois botões e pelo cancelamento.
       */
      function responder(resposta) {
        modal.fechar();
        resolver(resposta);
      }
      modal.conteudo.appendChild(criar('p', 'modal-redline-mensagem', opcoes.mensagem));
      const confirmarBotao = criarBotao(opcoes.rotuloConfirmar || 'OK', opcoes.perigo ? 'perigo' : 'primario',
        () => responder(true));
      modal.acoes.append(criarBotao('Cancel', 'secundario', () => responder(false)), confirmarBotao);
      confirmarBotao.focus();
    });
  }

  /**
   * Faz um `fetch` e lê o corpo JSON, tudo dentro de um prazo.
   * @param {string} url Endereço.
   * @param {RequestInit} opcoes Opções do `fetch`.
   * @param {number} prazoMs Prazo em milissegundos, valendo até o fim da leitura do corpo.
   * @returns {Promise<{resposta: Response, corpo: (Object|null)}>} Resposta e corpo; `corpo` null quando o corpo
   *          chegou inteiro mas não é JSON.
   * @throws {Error} Falha de rede, ou "no response in N s" quando o prazo vence antes do corpo inteiro.
   * @llmdoc Durante o reinício do HTTP a conexão pode ficar pendurada depois dos cabeçalhos; o mesmo
   *         `AbortController` corta a leitura do corpo, e o prazo transforma isso em falha tolerada.
   */
  async function buscarJSONComPrazo(url, opcoes, prazoMs) {
    const controlador = new AbortController();
    const temporizador = setTimeout(() => controlador.abort(), prazoMs);
    try {
      const resposta = await fetch(url, { ...opcoes, signal: controlador.signal });
      const texto = await resposta.text();
      let corpo = null;
      try {
        corpo = JSON.parse(texto);
      } catch (erroJSON) {
        corpo = null;
      }
      return { resposta, corpo };
    } catch (erro) {
      if (erro && erro.name === 'AbortError') throw new Error(`no response in ${Math.round(prazoMs / 1000)} s`);
      throw erro;
    } finally {
      clearTimeout(temporizador);
    }
  }

  /**
   * Monta a lista de origem, destino e produção da confirmação da troca.
   * @param {{origem: Object, destino: Object}} opcoes Origem e destino da troca (ver `trocarModelo`).
   * @returns {HTMLElement} Lista `<dl>`.
   * @llmdoc A produção que vai subir é a do perfil escolhido em `/api/modelos` (o servidor só a informa depois do
   *         POST); perfil fora da lista aparece como "not listed by the server".
   */
  function montarRotaTroca(opcoes) {
    const lista = criar('dl', 'modal-redline-rota');
    const linhas = [
      ['From', descreverModeloPerfil(opcoes.origem.modelo, opcoes.origem.perfilRotulo),
        opcoes.origem.producao ? `production ${opcoes.origem.producao}` : 'production not identified'],
      ['To', descreverModeloPerfil(opcoes.destino.modelo, opcoes.destino.perfilRotulo), null],
      ['Loads', opcoes.destino.producao || 'not listed by the server', null],
    ];
    linhas.forEach(([rotulo, principal, detalhe]) => {
      const valor = criar('dd', '', null);
      valor.appendChild(criar('strong', '', principal));
      if (detalhe) valor.appendChild(criar('span', 'modal-redline-detalhe', detalhe));
      lista.append(criar('dt', '', rotulo), valor);
    });
    return lista;
  }

  /**
   * Confirma e pede a troca de modelo ou de perfil, e acompanha o progresso no mesmo modal.
   * @param {{titulo: string, origem: {modelo: string, perfilRotulo: (string|null), producao: (string|null)},
   *          destino: {modelo: string, perfil: (string|null), perfilRotulo: (string|null), producao: (string|null)},
   *          observacao?: string}} opcoes Título ("Switch model" ou "Switch profile"), origem viva, destino escolhido
   *        (`perfil` null pede o perfil padrão do modelo) e uma observação extra da página.
   * @returns {Promise<{resultado: string, erro?: string}>} Resolve ao fechar o modal: `cancelado`, `ja_ativo`,
   *          `recusado`, `concluido` ou `erro` (com o motivo).
   * @throws {Error} Quando já existe um modal aberto.
   * @llmdoc Esc e clique fora cancelam só na confirmação; depois do Switch o modal só fecha pelo Close do fim. A recusa
   *         do POST (400, 409, 501 e qualquer outro não 2xx) aparece no modal com a mensagem do servidor. O 202 passa
   *         ao progresso (`acompanharNoModal`) com o `label` da troca. Sem resposta confirmada (rede, prazo do POST ou
   *         202 sem `label`) o cliente não sabe se a troca começou: o progresso segue sem rótulo e decide pelo estado
   *         do servidor (adota a troca em andamento, ou termina em erro dizendo que ela não começou).
   */
  function trocarModelo(opcoes) {
    return new Promise((resolver) => {
      const desistir = () => { modal.fechar(); resolver({ resultado: 'cancelado' }); };
      const modal = abrirModal({ titulo: opcoes.titulo, aoCancelar: desistir });
      modal.conteudo.appendChild(montarRotaTroca(opcoes));
      modal.conteudo.appendChild(criar('p', 'modal-redline-aviso', 'The current engine pauses, the new production ' +
        'loads on the GPU and the HTTP server restarts (usually 1 to 2 minutes). Requests in progress must finish ' +
        'first, and new requests are refused until the switch ends.'));
      if (opcoes.observacao) modal.conteudo.appendChild(criar('p', 'modal-redline-mensagem', opcoes.observacao));
      const situacao = criar('p', 'modal-redline-situacao', null);
      situacao.setAttribute('role', 'status');
      modal.conteudo.appendChild(situacao);
      const cancelar = criarBotao('Cancel', 'secundario', desistir);
      const trocar = criarBotao('Switch', 'primario', () => pedirTroca());
      modal.acoes.append(cancelar, trocar);
      trocar.focus();

      /**
       * Troca o conteúdo do modal por um fim (recusa, já ativo ou falha do pedido) com o botão Close.
       * @param {string} titulo Título novo.
       * @param {string} mensagem Texto principal.
       * @param {string} tipo `erro` ou `sucesso`.
       * @param {{resultado: string, erro?: string}} retorno Valor entregue ao fechar.
       * @returns {void}
       * @llmdoc Depois do fim, Esc e clique fora também fecham.
       */
      function encerrarSemProgresso(titulo, mensagem, tipo, retorno) {
        modal.titulo.textContent = titulo;
        modal.conteudo.textContent = '';
        modal.conteudo.appendChild(criar('p', `modal-redline-resultado modal-redline-resultado-${tipo}`, mensagem));
        oferecerFechar(modal, () => resolver(retorno));
      }

      /**
       * Envia `POST /api/modelo/trocar` e decide o próximo passo pela resposta.
       * @returns {Promise<void>}
       * @llmdoc `perfil` só vai no corpo quando o destino escolheu um; sem ele o servidor sobe o perfil padrão.
       */
      async function pedirTroca() {
        const inicio = Date.now();
        modal.definirCancelamento(null);
        cancelar.disabled = true;
        trocar.disabled = true;
        trocar.textContent = 'Switching…';
        modal.focar();
        situacao.textContent = 'Sending the switch request to the server…';
        const corpoPedido = { modelo: opcoes.destino.modelo };
        if (opcoes.destino.perfil) corpoPedido.perfil = opcoes.destino.perfil;
        const semConfirmacao = {
          rotulo: null, modelo: opcoes.destino.modelo, perfil: opcoes.destino.perfil,
          perfilRotulo: opcoes.destino.perfilRotulo, producao: opcoes.destino.producao, fase: 'iniciando',
        };
        let resposta;
        let corpo;
        try {
          ({ resposta, corpo } = await buscarJSONComPrazo('/api/modelo/trocar', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'X-Solicitacao-Local': '1' },
            body: JSON.stringify(corpoPedido),
          }, PRAZO_POST_TROCA_MS));
        } catch (erro) {
          acompanharNoModal(modal, semConfirmacao, inicio, 'Elapsed',
            `The server did not confirm the request (${erro.message})`).then(resolver);
          return;
        }
        // O servidor devolve o rótulo, a produção e o rótulo do perfil dentro de `switch` (estado da troca); o nível de
        // cima traz só `accepted`/`already_active`, `model` e `profile`.
        const troca = (corpo && corpo.switch) || {};
        const rotuloTroca = troca.label || (corpo && corpo.label);
        const perfilRotuloTroca = troca.profile_label || (corpo && corpo.profile_label);
        if (resposta.status === 200 && corpo && corpo.already_active) {
          encerrarSemProgresso('Already active', `${descreverModeloPerfil(corpo.model, perfilRotuloTroca)} is ` +
            'already the active model and profile. Nothing was switched.', 'sucesso', { resultado: 'ja_ativo' });
          return;
        }
        if (resposta.status === 202 && !rotuloTroca) {
          acompanharNoModal(modal, semConfirmacao, inicio, 'Elapsed',
            'The server accepted the request (HTTP 202) without the switch label').then(resolver);
          return;
        }
        if (resposta.status !== 202) {
          const motivo = corpo && corpo.error ? corpo.error
            : `The server answered HTTP ${resposta.status} without a reason.`;
          encerrarSemProgresso(`Switch refused (HTTP ${resposta.status})`, motivo, 'erro',
            { resultado: 'recusado', erro: motivo });
          return;
        }
        rotulosAcompanhados.add(rotuloTroca);
        acompanharNoModal(modal, {
          rotulo: rotuloTroca, modelo: corpo.model, perfil: corpo.profile, perfilRotulo: perfilRotuloTroca,
          producao: troca.production || corpo.production, fase: 'iniciando',
        }, inicio, 'Elapsed', null).then(resolver);
      }
    });
  }

  /**
   * Abre o progresso de uma troca que a página encontrou em andamento (iniciada noutra aba, ou antes de recarregar).
   * @param {Object} troca `model_switch` do `/api/estado` ou `switch` do `/api/modelos`.
   * @returns {Promise<{resultado: string, erro?: string}>|null} Resolve ao fechar; null quando não abre (troca fora de
   *          andamento ou sem `label`, já acompanhada por esta página, ou outro modal aberto).
   * @llmdoc Cada `label` é acompanhado uma vez só: depois do Close de um erro por prazo, a mesma troca ainda em
   *         andamento no servidor não reabre o modal. O tempo conta de quando a página começou a acompanhar.
   */
  function acompanharTroca(troca) {
    if (!troca || !troca.in_progress || !troca.label || modalAberto) return null;
    if (rotulosAcompanhados.has(troca.label)) return null;
    rotulosAcompanhados.add(troca.label);
    const modal = abrirModal({ titulo: 'Switch in progress', aoCancelar: null });
    return acompanharNoModal(modal, {
      rotulo: troca.label, modelo: troca.model || null, perfil: troca.profile || null,
      perfilRotulo: troca.profile_label || null, producao: troca.production || null, fase: troca.phase,
    }, Date.now(), 'Watching for', null);
  }

  /**
   * Mostra o progresso da troca no modal e sonda `GET /api/modelos` até o fim, o erro ou o prazo.
   * @param {Object} modal Modal aberto (`abrirModal`).
   * @param {{rotulo: (string|null), modelo: (string|null), perfil: (string|null), perfilRotulo: (string|null),
   *          producao: (string|null), fase: string}} troca Troca acompanhada.
   * @param {number} inicio Instante (`Date.now()`) a partir do qual o tempo e o PRAZO_TROCA_MS contam.
   * @param {string} rotuloTempo Rótulo do tempo ("Elapsed" ou "Watching for").
   * @param {string|null} semConfirmacao Motivo de o pedido não ter sido confirmado (a troca vem sem `rotulo`), ou null.
   * @returns {Promise<{resultado: string, erro?: string}>} Resolve no Close do fim.
   * @llmdoc Fim "done" só com `switch.phase` `done` e o modelo e o perfil vivos (`active_model` e `active_profile`
   *         do mesmo `/api/modelos`) iguais ao destino; `error` e `expired` terminam com `switch.error`. Falha de rede,
   *         prazo da requisição (que vale até o fim do corpo), 5xx e corpo ilegível são o HTTP reiniciando: só acendem
   *         o aviso discreto. Um 4xx, outra troca no estado (`rotulo` ou destino diferente), a troca ausente do estado
   *         por LIMITE_SEM_TROCA_MS e o PRAZO_TROCA_MS (temporizador próprio, que dispara mesmo com uma sondagem
   *         pendurada) terminam em erro com o motivo. Sem `rotulo` (pedido não confirmado), a troca em andamento que o
   *         servidor mostrar com o mesmo destino é adotada; sem nenhuma por LIMITE_SEM_TROCA_MS, o fim é erro dizendo
   *         que ela não começou ou já terminou, com o último estado do servidor. Enquanto acompanha, `progressoDesde`
   *         guarda `inicio` para `trocaEmProgressoDesde`.
   */
  function acompanharNoModal(modal, troca, inicio, rotuloTempo, semConfirmacao) {
    return new Promise((resolver) => {
      progressoDesde = inicio;
      modal.definirCancelamento(null);
      modal.titulo.textContent = `Switching to ${descreverModeloPerfil(troca.modelo, troca.perfilRotulo)}`;
      modal.conteudo.textContent = '';
      modal.acoes.textContent = '';
      modal.focar();
      const cabecalho = criar('div', 'modal-redline-cabecalho-progresso');
      const producao = criar('span', 'modal-redline-detalhe',
        troca.producao ? `Production ${troca.producao}` : 'Production not reported');
      const tempo = criar('span', 'modal-redline-tempo');
      cabecalho.append(producao, tempo);
      const lista = criar('ol', 'modal-redline-etapas');
      const itens = ETAPAS_TROCA.map((etapa) => {
        const item = criar('li', '', null);
        item.appendChild(criar('span', 'modal-redline-marca'));
        item.appendChild(criar('span', 'modal-redline-etapa-texto', etapa.rotulo));
        lista.appendChild(item);
        return item;
      });
      const nota = criar('p', 'modal-redline-nota');
      nota.setAttribute('role', 'status');
      nota.hidden = true;
      const naoConfirmado = criar('p', 'modal-redline-nota', semConfirmacao
        ? `${semConfirmacao}; watching the server state to find out whether the switch started.` : null);
      naoConfirmado.hidden = !semConfirmacao;
      const resultado = criar('p', 'modal-redline-resultado');
      resultado.setAttribute('role', 'status');
      resultado.hidden = true;
      modal.conteudo.append(cabecalho, lista, naoConfirmado, nota, resultado);
      modal.acoes.appendChild(criar('span', 'modal-redline-dica', 'This dialog stays open until the switch ends.'));

      let indiceAtual = Math.max(0, indiceEtapaPorFase(troca.fase));
      let falhaDesde = null;
      let semTrocaDesde = null;
      let terminado = false;
      let temporizadorSondagem = null;
      const temporizadorPrazo = setTimeout(() => encerrar('erro', `No confirmation from the server after ` +
        `${formatarDuracao(PRAZO_TROCA_MS)} (last phase: ${ETAPAS_TROCA[indiceAtual].rotulo.toLowerCase()}). The ` +
        'switch may still be running; check the engine state on the dashboard.'),
      Math.max(0, PRAZO_TROCA_MS - (Date.now() - inicio)));

      /**
       * Marca as etapas: anteriores feitas, a atual destacada (ou com falha) e as seguintes pendentes.
       * @param {boolean} falhou Marca a etapa atual como a que falhou.
       * @returns {void}
       * @llmdoc No fim "done" todas ficam feitas, a última inclusive.
       */
      function marcarEtapas(falhou) {
        itens.forEach((item, indice) => {
          const ultima = indice === ETAPAS_TROCA.length - 1;
          item.dataset.situacao = indice < indiceAtual || (ultima && indice === indiceAtual) ? 'feita'
            : indice === indiceAtual ? (falhou ? 'falhou' : 'atual') : 'pendente';
          if (indice === indiceAtual && !ultima) item.setAttribute('aria-current', 'step');
          else item.removeAttribute('aria-current');
        });
      }

      /**
       * Atualiza o tempo decorrido e o aviso de servidor sem resposta.
       * @returns {void}
       * @llmdoc Roda a cada meio segundo até o fim; para junto com a sondagem.
       */
      function atualizarTempo() {
        tempo.textContent = `${rotuloTempo} ${formatarDuracao(Date.now() - inicio)}`;
        if (falhaDesde !== null) {
          nota.hidden = false;
          nota.textContent = `Server restarting… no response for ${formatarDuracao(Date.now() - falhaDesde)}. ` +
            'This is expected while the HTTP server restarts.';
        } else {
          nota.hidden = true;
        }
      }

      const relogio = setInterval(atualizarTempo, 500);
      atualizarTempo();
      marcarEtapas(false);

      /**
       * Encerra o acompanhamento com "done" ou com erro e mostra o botão Close.
       * @param {string} tipo `sucesso` ou `erro`.
       * @param {string} mensagem Texto do fim (o motivo, no erro).
       * @returns {void}
       * @llmdoc Para a sondagem, o prazo e o relógio e zera `progressoDesde`; depois disso, Esc e clique fora também
       *         fecham.
       */
      function encerrar(tipo, mensagem) {
        if (terminado) return;
        terminado = true;
        progressoDesde = null;
        clearTimeout(temporizadorSondagem);
        clearTimeout(temporizadorPrazo);
        clearInterval(relogio);
        falhaDesde = null;
        atualizarTempo();
        if (tipo === 'sucesso') indiceAtual = ETAPAS_TROCA.length - 1;
        marcarEtapas(tipo === 'erro');
        modal.titulo.textContent = tipo === 'sucesso' ? 'Switch done' : 'Switch failed';
        resultado.hidden = false;
        resultado.className = `modal-redline-resultado modal-redline-resultado-${tipo}`;
        resultado.textContent = mensagem;
        const retorno = tipo === 'sucesso' ? { resultado: 'concluido' } : { resultado: 'erro', erro: mensagem };
        oferecerFechar(modal, () => resolver(retorno));
      }

      /**
       * Aplica uma resposta boa de `/api/modelos` ao progresso.
       * @param {Object} catalogo Corpo de `/api/modelos` (`switch`, `active_model`, `active_profile`).
       * @returns {void}
       * @llmdoc As etapas só avançam (a fase vista mais adiante vale); fase fora de ETAPAS_TROCA não move o destaque.
       *         Sem `rotulo` (pedido não confirmado), só uma troca em andamento é adotada; estado parado (inclusive o fim
       *         de uma troca anterior) só conta para LIMITE_SEM_TROCA_MS.
       */
      function aplicar(catalogo) {
        const estadoTroca = catalogo && catalogo.switch;
        if (!estadoTroca || typeof estadoTroca !== 'object') {
          encerrar('erro', 'The server answered without the switch state (switch in /api/modelos).');
          return;
        }
        if (!troca.rotulo) {
          if (!(estadoTroca.in_progress && estadoTroca.label)) {
            contarSemTroca(catalogo, estadoTroca, `${semConfirmacao}, and the server reports no switch in progress ` +
              `(last switch state: "${estadoTroca.phase}"${estadoTroca.label ? `, ${estadoTroca.label}` : ''}). ` +
              'The switch did not start or already ended');
            return;
          }
          const outroModelo = String(estadoTroca.model || '').toLowerCase() !== String(troca.modelo || '').toLowerCase();
          const outroPerfil = Boolean(troca.perfil && estadoTroca.profile && estadoTroca.profile !== troca.perfil);
          if (outroModelo || outroPerfil) {
            encerrar('erro', `${semConfirmacao}, and the server reports another switch in progress (` +
              `${estadoTroca.label}, to ${descreverModeloPerfil(estadoTroca.model, estadoTroca.profile_label)}).`);
            return;
          }
          troca.rotulo = estadoTroca.label;
          troca.perfil = estadoTroca.profile || troca.perfil;
          rotulosAcompanhados.add(troca.rotulo);
          naoConfirmado.hidden = true;
        }
        if (estadoTroca.label && estadoTroca.label !== troca.rotulo) {
          encerrar('erro', `The server now reports another switch (${estadoTroca.label}, to ` +
            `${descreverModeloPerfil(estadoTroca.model, estadoTroca.profile_label)}) in place of this one.`);
          return;
        }
        const indice = indiceEtapaPorFase(estadoTroca.phase);
        if (indice > indiceAtual && estadoTroca.phase !== 'done') indiceAtual = indice;
        marcarEtapas(false);
        if (Object.prototype.hasOwnProperty.call(FASES_DE_ERRO, estadoTroca.phase)) {
          encerrar('erro', estadoTroca.error || `The switch ${FASES_DE_ERRO[estadoTroca.phase]} without a reason ` +
            'from the server.');
          return;
        }
        if (estadoTroca.phase === 'done') {
          const perfilVivo = catalogo.active_profile || {};
          const vivo = descreverModeloPerfil(catalogo.active_model, perfilVivo.label);
          const mesmoModelo = String(catalogo.active_model || '').toLowerCase() === String(troca.modelo || '').toLowerCase();
          if (mesmoModelo && (!troca.perfil || perfilVivo.id === troca.perfil)) {
            encerrar('sucesso', `Done. Now serving ${vivo}` +
              (perfilVivo.production ? ` (production ${perfilVivo.production}).` : '.'));
          } else {
            encerrar('erro', `The switch ended, but the engine now reports ${vivo} instead of ` +
              `${descreverModeloPerfil(troca.modelo, troca.perfilRotulo)}.`);
          }
          return;
        }
        if (!estadoTroca.in_progress) {
          contarSemTroca(catalogo, estadoTroca, `The server stopped reporting this switch (state ` +
            `"${estadoTroca.phase}")`);
          return;
        }
        semTrocaDesde = null;
      }

      /**
       * Conta o tempo em que o servidor responde sem esta troca em andamento e termina em erro no limite.
       * @param {Object} catalogo Corpo de `/api/modelos`.
       * @param {Object} estadoTroca `switch` desse corpo.
       * @param {string} motivo Começo do motivo do erro.
       * @returns {void}
       * @llmdoc O erro diz há quanto tempo e o que o motor serve agora; o limite é LIMITE_SEM_TROCA_MS.
       */
      function contarSemTroca(catalogo, estadoTroca, motivo) {
        if (semTrocaDesde === null) semTrocaDesde = Date.now();
        if (Date.now() - semTrocaDesde < LIMITE_SEM_TROCA_MS) return;
        encerrar('erro', `${motivo}, for ${formatarDuracao(Date.now() - semTrocaDesde)}; the engine reports ` +
          `${descreverModeloPerfil(catalogo.active_model, (catalogo.active_profile || {}).label)}.`);
      }

      /**
       * Faz uma sondagem de `/api/modelos` e agenda a próxima.
       * @returns {Promise<void>}
       * @llmdoc A requisição e a leitura do corpo têm o prazo PRAZO_REQUISICAO_SONDAGEM_MS; o PRAZO_TROCA_MS corre no
       *         temporizador próprio.
       */
      async function sondar() {
        if (terminado) return;
        try {
          const { resposta, corpo } = await buscarJSONComPrazo('/api/modelos', { cache: 'no-store' },
            PRAZO_REQUISICAO_SONDAGEM_MS);
          if (terminado) return;
          if (resposta.status >= 400 && resposta.status < 500) {
            encerrar('erro', `GET /api/modelos answered HTTP ${resposta.status} while following the switch.`);
            return;
          }
          if (!resposta.ok || corpo === null) throw new Error(`HTTP ${resposta.status}`);
          falhaDesde = null;
          aplicar(corpo);
        } catch (erro) {
          if (terminado) return;
          if (falhaDesde === null) falhaDesde = Date.now();
        }
        atualizarTempo();
        if (!terminado) temporizadorSondagem = setTimeout(sondar, INTERVALO_SONDAGEM_MS);
      }

      sondar();
    });
  }

  /**
   * Diz se há um modal aberto.
   * @returns {boolean} Verdadeiro com um modal na tela.
   * @llmdoc Para as páginas não pedirem um segundo modal.
   */
  function aberto() {
    return modalAberto !== null;
  }

  /**
   * Diz desde quando o modal acompanha uma troca pedida ou em andamento.
   * @returns {number|null} Instante (`Date.now()`) do pedido, ou do começo do acompanhamento; null fora do progresso
   *          (confirmação, recusa ou fim já mostrado).
   * @llmdoc Para a página mostrar "restarting" só enquanto há troca de fato, com o mesmo relógio do modal.
   */
  function trocaEmProgressoDesde() {
    return progressoDesde;
  }

  window.ModalREDLINE = { confirmar, trocarModelo, acompanharTroca, aberto, trocaEmProgressoDesde };
})();
