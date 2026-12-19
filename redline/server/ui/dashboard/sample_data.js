/**
 * @file Prévia do painel para desenvolvimento, habilitada apenas em arquivo local com `?exemplo=1`.
 *
 * Responsabilidades:
 * - Substituir `window.EventSource` por um emissor que manda um pacote `{instantaneo, estado, ...}` por segundo,
 *   no mesmo formato do SSE de `GET /api/metricas`.
 * - Responder `GET /api/historico?janela=` e `GET /api/requisicoes` por um `fetch` interceptado.
 * - Simular o ciclo do motor (ocioso, fila, lendo, gerando e erro raro), a temperatura da GPU sob carga,
 *   a NPU sem leitura (o cartão dela fica escondido), o cache de prefixo da sessão e a `vazao_ao_vivo` por segundo
 *   do pedido em curso (e do último concluído), no formato de `AmostradorVazao.retrato`.
 *
 * @package redline.server.front.painel
 * @llmdoc Só roda em `file:` com `?exemplo=1`. Os dados são aleatórios para validar a interface fora do serviço.
 */
'use strict';

(() => {
  if (location.protocol !== 'file:' || !/[?&]exemplo=1\b/.test(location.search)) return;
  window.REDLINE_EXP_EXEMPLO = true;

  const JANELAS_S = { '15m': 900, '1h': 3600, '6h': 21600, '24h': 86400, '7d': 604800, '30d': 2592000 };
  const inicioServidor = Date.now() / 1000 - 3 * 3600 - 17 * 60;

  /**
   * Número aleatório uniforme num intervalo.
   * @param {number} a Mínimo.
   * @param {number} b Máximo.
   * @returns {number} Valor entre a e b.
   * @llmdoc Base de todo ruído do simulador.
   */
  function entre(a, b) {
    return a + Math.random() * (b - a);
  }

  const sim = {
    fase: 'ocioso',
    restante: 3,
    fila: 0,
    req: null,
    temperatura: 47,
    contexto: 0,
    ultima: null,
    series: {},
    requisicoes: [],
    contador: 0,
    totais: { gerados: 0, prefill_novo: 0, em_cache: 0 },
    cache: { reaproveitamentos: 0, tokens_reaproveitados: 0, posicao_guardada: 0 },
    vivo: null,
    vivoAnterior: null,
  };

  /**
   * Cria uma requisição simulada com tamanho de prompt, reaproveitamento e saída aleatórios.
   * @returns {Object} Requisição em curso.
   * @llmdoc Uma em cada sete requisições tem decode lento, para disparar o alerta de queda contra a mediana.
   */
  function novaRequisicao() {
    sim.contador += 1;
    const prompt = Math.round(entre(1500, 14000));
    const reaproveitado = Math.random() < 0.6 ? Math.round(prompt * entre(0.5, 0.95)) : 0;
    return {
      id: `req_${String(sim.contador).padStart(4, '0')}`,
      prompt, reaproveitado,
      saidaAlvo: Math.round(entre(60, 420)),
      prefill: entre(1380, 1620),
      decode: sim.contador % 7 === 0 ? entre(26, 31) : entre(42, 48),
      mtp: entre(0.6, 0.78),
      lidos: 0, saida: 0, inicio: 0, ttft: null,
    };
  }

  /**
   * Fecha a requisição atual: grava a linha de requisição, as métricas de fim e os totais da razão de tokens.
   * @param {number} t Instante do fim.
   * @param {string} status `ok` ou `erro`.
   * @returns {void}
   * @llmdoc Espelha `registrar_requisicao()` do registro.
   */
  function encerrar(t, status) {
    const r = sim.req;
    const duracao = (t - r.inicio) * 1000;
    sim.ultima = {
      decode_tok_s: status === 'ok' ? r.decode : null,
      prefill_tok_s: r.prefill,
      ttft_ms: r.ttft,
      tempo_por_token_ms: status === 'ok' ? 1000 / r.decode : null,
      mtp_aceitacao: status === 'ok' ? r.mtp : null,
    };
    if (r.reaproveitado) {
      sim.cache.reaproveitamentos += 1;
      sim.cache.tokens_reaproveitados += r.reaproveitado;
    }
    sim.cache.posicao_guardada = Math.floor(r.prompt / 2048) * 2048;
    if (sim.vivo && sim.vivo.id === r.id) {
      sim.vivo.ativo = false;
      sim.vivo.fim = t;
      sim.vivoAnterior = sim.vivo;
      sim.vivo = null;
    }
    sim.requisicoes.unshift({
      id: r.id, hora: t, status, prompt: r.prompt, reaproveitado: r.reaproveitado, saida: r.saida,
      tok_s: sim.ultima.decode_tok_s, prefill_tok_s: sim.ultima.prefill_tok_s, duracao_ms: duracao, ttft_ms: r.ttft,
      mtp_aceitacao: sim.ultima.mtp_aceitacao,
    });
    sim.requisicoes.length = Math.min(sim.requisicoes.length, 50);
    sim.totais.gerados += r.saida;
    sim.totais.prefill_novo += r.prompt - r.reaproveitado;
    sim.totais.em_cache += r.reaproveitado;
    sim.contexto = r.prompt + r.saida;
    sim.req = null;
  }

  /**
   * Avança a máquina de estados do motor simulado em um segundo.
   * @param {number} t Instante simulado.
   * @returns {void}
   * @llmdoc Ocioso → (fila) → lendo → gerando → ocioso; erro raro dura 3 s.
   */
  function avancarMotor(t) {
    sim.restante -= 1;
    if (sim.fase === 'ocioso' && sim.restante <= 0) {
      sim.req = novaRequisicao();
      sim.req.inicio = t;
      sim.fase = 'lendo';
      sim.fila = Math.random() < 0.25 ? Math.ceil(entre(0, 3)) : 0;
      sim.vivo = { id: sim.req.id, vaga: 0, ativo: true, fase: 'prefill', inicio: t, fim: null, prefill_tokens: 0, decode_tokens: 0, serie: [] };
    } else if (sim.fase === 'lendo') {
      const r = sim.req;
      const antes = r.lidos;
      r.lidos = Math.min(r.prompt - r.reaproveitado, r.lidos + r.prefill);
      sim.vivo.serie.push([t, Math.round((r.lidos - antes) * 10) / 10, null]);
      sim.vivo.prefill_tokens = Math.round(r.lidos);
      if (r.lidos >= r.prompt - r.reaproveitado) {
        r.ttft = (t - r.inicio) * 1000 + entre(30, 90);
        sim.fase = Math.random() < 0.03 ? 'erro' : 'gerando';
        if (sim.fase === 'erro') { encerrar(t, 'erro'); sim.restante = 3; }
      }
    } else if (sim.fase === 'gerando') {
      const r = sim.req;
      const antes = r.saida;
      r.saida = Math.min(r.saidaAlvo, r.saida + Math.round(r.decode + entre(-2, 2)));
      sim.vivo.fase = 'decode';
      sim.vivo.serie.push([t, null, r.saida - antes]);
      sim.vivo.decode_tokens = r.saida;
      if (r.saida >= r.saidaAlvo) {
        encerrar(t, 'ok');
        if (sim.fila > 0) { sim.fila -= 1; sim.fase = 'ocioso'; sim.restante = 1; } else { sim.fase = 'ocioso'; sim.restante = Math.round(entre(3, 14)); }
      }
    } else if (sim.fase === 'erro' && sim.restante <= 0) {
      sim.fase = 'ocioso';
      sim.restante = 4;
    }
  }

  /**
   * Calcula as métricas de sistema e do motor no instante atual.
   * @returns {Object<string, (number|null)>} Valores por nome de métrica do contrato.
   * @llmdoc NPU fica sempre null, para o painel mostrar "—" com a fonte.
   */
  function medir() {
    const ocupado = sim.fase === 'lendo' || sim.fase === 'gerando';
    sim.temperatura += ((ocupado ? 70 : 45) - sim.temperatura) * (ocupado ? 0.035 : 0.05) + entre(-0.15, 0.15);
    const r = sim.req;
    const u = sim.ultima || {};
    return {
      decode_tok_s: sim.fase === 'gerando' ? r.decode + entre(-1.5, 1.5) : (u.decode_tok_s ?? null),
      prefill_tok_s: sim.fase === 'lendo' ? r.prefill + entre(-20, 20) : (u.prefill_tok_s ?? null),
      ttft_ms: u.ttft_ms ?? null,
      tempo_por_token_ms: u.tempo_por_token_ms ?? null,
      mtp_aceitacao: u.mtp_aceitacao ?? null,
      gpu_uso_pct: ocupado ? entre(92, 99) : entre(1, 5),
      gpu_mem_dedicada_gb: 0.5 + entre(0, 0.02),
      gpu_mem_compartilhada_gb: 41.8 + (ocupado ? entre(1.5, 2.2) : 0.3),
      gpu_temp_c: sim.temperatura,
      potencia_w: ocupado ? entre(82, 90) : entre(12, 18),
      cpu_pct: ocupado ? entre(9, 18) : entre(2, 6),
      ram_usada_gb: 58 + (ocupado ? 2 : 0) + entre(0, 0.3),
      ram_total_gb: 128,
      disco_leitura_mb_s: Math.random() < 0.15 ? entre(40, 900) : entre(0, 3),
      disco_escrita_mb_s: entre(0, 2) + (Math.random() < 0.1 ? entre(5, 30) : 0),
      npu_uso_pct: null,
      fila: sim.fila,
      contexto_usado: r ? r.prompt + r.saida : sim.contexto,
    };
  }

  /**
   * Monta o `estado()` simulado do motor.
   * @param {number} t Instante.
   * @returns {Object} Estado no formato do contrato, com `tempo_no_ar_s` e `cache_prefixo` da sessão.
   * @llmdoc O progresso de geração é tokens gerados sobre o alvo da requisição.
   */
  function estadoAtual(t) {
    const r = sim.req;
    let atual = null;
    if (r && sim.fase === 'lendo') {
      atual = { id: r.id, tokens: r.prompt, progresso: (r.reaproveitado + r.lidos) / r.prompt,
        consumidos: Math.round(r.reaproveitado + r.lidos), base: r.reaproveitado };
    }
    if (r && sim.fase === 'gerando') atual = { id: r.id, tokens: r.prompt, tokens_saida: r.saida, progresso: r.saida / r.saidaAlvo };
    return {
      estado: sim.fase, fila: sim.fila, contexto_usado: r ? r.prompt + r.saida : sim.contexto, contexto_max: 131072,
      modelo: 'Qwen3.8-Flash-Next', vagas: 1, gdn_mxfp4: false, gdn_mxfp4_modo: 0, requisicao_atual: atual, tempo_no_ar_s: t - inicioServidor,
      perfil_ativo: { id: '1x131072', vagas: 1, contexto: 131072, rotulo: '1 slot × 131,072 tokens', producao: null, catalogado: false },
      partida_motor: { fase: 'ready' }, troca_modelo: { em_andamento: false, fase: 'ocioso' }, modelo_ativo: { id: 'Qwen3.8-Flash-Next' },
      mensagem: sim.fase === 'erro' ? 'simulated failure launching the prefill kernel' : undefined,
      cache_prefixo: { disponivel: true, motivo: null, modo: 'sessao', origem: 'argv prefill_prefixo_reaproveitado=sessao', ...sim.cache },
    };
  }

  /**
   * Monta a `vazao_ao_vivo` simulada: o pedido em curso e o último concluído.
   * @returns {Object} `{intervalo_s, total, pedidos}` no formato de `AmostradorVazao.retrato`.
   * @llmdoc Uma vaga: o total é a série do único pedido, com `ativos` 1 nos segundos medidos.
   */
  function vazaoAtual() {
    const pedidos = [sim.vivoAnterior, sim.vivo].filter(Boolean).map((p) => ({ ...p, serie: p.serie.slice(-180) }));
    const total = pedidos.flatMap((p) => p.serie.map(([t, pf, dc]) => [t, pf, dc, 1])).sort((a, b) => a[0] - b[0]);
    return { intervalo_s: 1, total, pedidos };
  }

  /**
   * Avança um segundo e guarda as amostras na série de 120 s de cada métrica.
   * @param {number} t Instante.
   * @returns {void}
   * @llmdoc Chamado 120 vezes no início (aquecimento) e depois uma vez por segundo.
   */
  function passo(t) {
    avancarMotor(t);
    for (const [nome, v] of Object.entries(medir())) {
      const lista = sim.series[nome] || (sim.series[nome] = []);
      lista.push([t, v === null ? null : Math.round(v * 100) / 100]);
      while (lista.length && lista[0][0] < t - 120) lista.shift();
    }
  }

  /**
   * Monta o pacote SSE do instante atual.
   * @param {number} t Instante.
   * @returns {Object} `{instante, instantaneo, estado, razao_tokens, vazao_ao_vivo}`.
   * @llmdoc Forma `{nome: {valor, serie}}` do instantâneo.
   */
  function pacote(t) {
    const instantaneo = {};
    for (const [nome, lista] of Object.entries(sim.series)) instantaneo[nome] = { valor: lista[lista.length - 1][1], serie: lista };
    const fator = (f) => ({ gerados: Math.round(sim.totais.gerados * f), prefill_novo: Math.round(sim.totais.prefill_novo * f), em_cache: Math.round(sim.totais.em_cache * f) });
    return {
      instante: t, instantaneo, estado: estadoAtual(t),
      razao_tokens: { ultima_hora: fator(1), '24h': fator(9.4), desde_carga: fator(11.2) },
      vazao_ao_vivo: vazaoAtual(),
    };
  }

  /**
   * Gera o histórico agregado por balde de uma janela, com padrão diário e lacunas de inatividade.
   * @param {string} janela Janela pedida.
   * @returns {Object} `{janela, inicio, fim, balde_s, series, armazenamento}`.
   * @llmdoc Baldes sem uso (madrugada ou pausas) ficam null, para o gráfico mostrar lacuna.
   */
  function historico(janela) {
    const duracao = JANELAS_S[janela] || 3600;
    const fim = Date.now() / 1000;
    const balde = duracao / 120;
    const decode = [];
    const prefill = [];
    for (let t = fim - duracao + balde; t <= fim + 1e-6; t += balde) {
      const hora = new Date(t * 1000).getHours();
      const ativo = (hora >= 8 && hora <= 23 ? 0.85 : 0.15) > Math.random();
      decode.push([t, ativo ? 44 + Math.sin(t / 5000) * 2 + entre(-2.5, 2) - (Math.random() < 0.05 ? 12 : 0) : null]);
      prefill.push([t, ativo ? 1500 + entre(-90, 70) : null]);
    }
    return {
      janela, inicio: fim - duracao, fim, balde_s: balde,
      series: { decode_tok_s: decode, prefill_tok_s: prefill },
      armazenamento: { tamanho_bytes: 18.4 * 1048576, retencao_dias: 30, crescimento_bytes_dia: 1.9 * 1048576, caminho: 'dados/metricas.sqlite' },
    };
  }

  for (let i = 0; i < 18; i++) {
    const t = Date.now() / 1000 - 140 - i * entre(40, 160);
    const r = novaRequisicao();
    r.saida = r.saidaAlvo;
    r.ttft = (r.prompt - r.reaproveitado) / r.prefill * 1000;
    r.inicio = t - r.ttft / 1000 - r.saida / r.decode;
    sim.req = r;
    encerrar(t, 'ok');
  }
  sim.requisicoes.sort((a, b) => b.hora - a.hora);
  for (let t = Date.now() / 1000 - 120; t < Date.now() / 1000; t += 1) passo(t);

  /**
   * Substituto de `EventSource` que emite um pacote simulado por segundo.
   * @llmdoc Implementa só o que o painel usa: `onmessage`, `onerror`, `addEventListener` e `close`.
   */
  class EventSourceSimulado {
    /**
     * Começa a emitir pacotes a cada segundo.
     * @param {string} url Rota pedida (ignorada; só `/api/metricas` existe no simulador).
     * @llmdoc O primeiro pacote sai em 200 ms para o painel não esperar um segundo inteiro.
     */
    constructor(url) {
      this.url = url;
      this.onmessage = null;
      this.onerror = null;
      this.ouvintes = {};
      const emitir = () => {
        const t = Date.now() / 1000;
        passo(t);
        const evento = { data: JSON.stringify(pacote(t)) };
        if (this.onmessage) this.onmessage(evento);
      };
      this.primeiro = setTimeout(emitir, 200);
      this.relogio = setInterval(emitir, 1000);
    }

    /**
     * Registra ouvinte de evento nomeado (o simulador só emite eventos sem nome).
     * @param {string} tipo Nome do evento.
     * @param {Function} funcao Ouvinte.
     * @returns {void}
     * @llmdoc Existe para manter a interface do `EventSource`.
     */
    addEventListener(tipo, funcao) {
      (this.ouvintes[tipo] || (this.ouvintes[tipo] = [])).push(funcao);
    }

    /**
     * Para a emissão.
     * @returns {void}
     * @llmdoc Chamado pelo painel antes de reconectar.
     */
    close() {
      clearTimeout(this.primeiro);
      clearInterval(this.relogio);
    }
  }

  window.EventSource = EventSourceSimulado;
  const fetchOriginal = window.fetch ? window.fetch.bind(window) : null;

  /**
   * `fetch` interceptado: responde as rotas `/api/historico` e `/api/requisicoes` com dados simulados.
   * @param {string} url Caminho pedido.
   * @param {Object} [opcoes] Opções do `fetch`.
   * @returns {Promise<Response>} Resposta JSON simulada ou a do `fetch` original para outras rotas.
   * @throws {Error} Rota fora do simulador quando não há `fetch` original.
   * @llmdoc Atraso artificial de 80 ms para parecer rede.
   */
  window.fetch = (url, opcoes) => {
    const endereco = new URL(String(url), location.href);
    const responder = (corpo) => new Promise((ok) => setTimeout(() => ok(new Response(JSON.stringify(corpo), {
      status: 200, headers: { 'Content-Type': 'application/json' },
    })), 80));
    if (endereco.pathname === '/api/historico') return responder(historico(endereco.searchParams.get('janela') || '1h'));
    if (endereco.pathname === '/api/requisicoes') return responder(sim.requisicoes.slice(0, 50));
    if (!fetchOriginal) return Promise.reject(new Error(`Rota fora do simulador: ${endereco.pathname}`));
    return fetchOriginal(url, opcoes);
  };
})();
