/**
 * @file Prévia do painel para desenvolvimento, habilitada apenas em arquivo local com `?exemplo=1`.
 *
 * Responsabilidades:
 * - Substituir `window.EventSource` por um emissor que manda um pacote `{snapshot, state, ...}` por segundo,
 *   no mesmo formato do SSE de `GET /api/metricas`.
 * - Responder `GET /api/historico?janela=` e `GET /api/requisicoes` por um `fetch` interceptado.
 * - Simular o ciclo do motor (`idle`, fila, `reading`, `generating` e `error` raro, os valores públicos do `state`),
 *   a temperatura da GPU sob carga,
 *   a NPU sem leitura (o cartão dela fica escondido), o cache de prefixo da sessão e a `live_throughput` por segundo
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
  const BALDES_S = { '15m': 5, '1h': 15, '6h': 60, '24h': 300, '7d': 1800, '30d': 7200 };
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
    fase: 'idle',
    restante: 3,
    fila: 0,
    req: null,
    temperatura: 47,
    contexto: 0,
    ultima: null,
    series: {},
    requisicoes: [],
    contador: 0,
    totais: { generated: 0, new_prefill: 0, cached: 0 },
    cache: { reuses: 0, reused_tokens: 0, stored_position: 0 },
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
   * @param {string} status `ok` ou `erro` (só do simulador; a linha sai com o `status` numérico e o `reason` público
   *        do servidor: 200 e `end_turn`, ou 500 e `error`).
   * @returns {void}
   * @llmdoc Espelha `registrar_requisicao()` do registro e a saída de `/api/requisicoes`.
   */
  function encerrar(t, status) {
    const r = sim.req;
    const duracao = (t - r.inicio) * 1000;
    sim.ultima = {
      decode_tok_s: status === 'ok' ? r.decode : null,
      prefill_tok_s: r.prefill,
      ttft_ms: r.ttft,
      time_per_token_ms: status === 'ok' ? 1000 / r.decode : null,
      mtp_acceptance: status === 'ok' ? r.mtp : null,
    };
    if (r.reaproveitado) {
      sim.cache.reuses += 1;
      sim.cache.reused_tokens += r.reaproveitado;
    }
    sim.cache.stored_position = Math.floor(r.prompt / 2048) * 2048;
    if (sim.vivo && sim.vivo.id === r.id) {
      sim.vivo.active = false;
      sim.vivo.end = t;
      sim.vivoAnterior = sim.vivo;
      sim.vivo = null;
    }
    sim.requisicoes.unshift({
      id: r.id, time: t, status: status === 'ok' ? 200 : 500, reason: status === 'ok' ? 'end_turn' : 'error',
      prompt: r.prompt, reused: r.reaproveitado, output: r.saida,
      tok_s: sim.ultima.decode_tok_s, prefill_tok_s: sim.ultima.prefill_tok_s, duration_ms: duracao, ttft_ms: r.ttft,
      mtp_acceptance: sim.ultima.mtp_acceptance, time_per_token_ms: sim.ultima.time_per_token_ms,
    });
    sim.requisicoes.length = Math.min(sim.requisicoes.length, 50);
    sim.totais.generated += r.saida;
    sim.totais.new_prefill += r.prompt - r.reaproveitado;
    sim.totais.cached += r.reaproveitado;
    sim.contexto = r.prompt + r.saida;
    sim.req = null;
  }

  /**
   * Avança a máquina de estados do motor simulado em um segundo.
   * @param {number} t Instante simulado.
   * @returns {void}
   * @llmdoc `idle` → (fila) → `reading` → `generating` → `idle`; `error` raro dura 3 s. `sim.fase` guarda o valor
   *         público do `state` (o mesmo que o servidor publica), que vai direto ao pacote.
   */
  function avancarMotor(t) {
    sim.restante -= 1;
    if (sim.fase === 'idle' && sim.restante <= 0) {
      sim.req = novaRequisicao();
      sim.req.inicio = t;
      sim.fase = 'reading';
      sim.fila = Math.random() < 0.25 ? Math.ceil(entre(0, 3)) : 0;
      sim.vivo = { id: sim.req.id, slot: 0, active: true, phase: 'prefill', start: t, end: null, prefill_tokens: 0, decode_tokens: 0, series: [] };
    } else if (sim.fase === 'reading') {
      const r = sim.req;
      const antes = r.lidos;
      r.lidos = Math.min(r.prompt - r.reaproveitado, r.lidos + r.prefill);
      sim.vivo.series.push([t, Math.round((r.lidos - antes) * 10) / 10, null]);
      sim.vivo.prefill_tokens = Math.round(r.lidos);
      if (r.lidos >= r.prompt - r.reaproveitado) {
        r.ttft = (t - r.inicio) * 1000 + entre(30, 90);
        sim.fase = Math.random() < 0.03 ? 'error' : 'generating';
        if (sim.fase === 'error') { encerrar(t, 'erro'); sim.restante = 3; }
      }
    } else if (sim.fase === 'generating') {
      const r = sim.req;
      const antes = r.saida;
      r.saida = Math.min(r.saidaAlvo, r.saida + Math.round(r.decode + entre(-2, 2)));
      sim.vivo.phase = 'decode';
      sim.vivo.series.push([t, null, r.saida - antes]);
      sim.vivo.decode_tokens = r.saida;
      if (r.saida >= r.saidaAlvo) {
        encerrar(t, 'ok');
        if (sim.fila > 0) { sim.fila -= 1; sim.fase = 'idle'; sim.restante = 1; } else { sim.fase = 'idle'; sim.restante = Math.round(entre(3, 14)); }
      }
    } else if (sim.fase === 'error' && sim.restante <= 0) {
      sim.fase = 'idle';
      sim.restante = 4;
    }
  }

  /**
   * Calcula as métricas de sistema e do motor no instante atual.
   * @returns {Object<string, (number|null)>} Valores por nome de métrica do contrato.
   * @llmdoc NPU fica sempre null, para o painel mostrar "—" com a fonte.
   */
  function medir() {
    const ocupado = sim.fase === 'reading' || sim.fase === 'generating';
    sim.temperatura += ((ocupado ? 70 : 45) - sim.temperatura) * (ocupado ? 0.035 : 0.05) + entre(-0.15, 0.15);
    const r = sim.req;
    const u = sim.ultima || {};
    return {
      decode_tok_s: sim.fase === 'generating' ? r.decode + entre(-1.5, 1.5) : (u.decode_tok_s ?? null),
      prefill_tok_s: sim.fase === 'reading' ? r.prefill + entre(-20, 20) : (u.prefill_tok_s ?? null),
      ttft_ms: u.ttft_ms ?? null,
      time_per_token_ms: u.time_per_token_ms ?? null,
      mtp_acceptance: u.mtp_acceptance ?? null,
      gpu_usage_pct: ocupado ? entre(92, 99) : entre(1, 5),
      gpu_mem_dedicated_gb: 0.5 + entre(0, 0.02),
      gpu_mem_shared_gb: 41.8 + (ocupado ? entre(1.5, 2.2) : 0.3),
      gpu_temp_c: sim.temperatura,
      power_w: ocupado ? entre(82, 90) : entre(12, 18),
      cpu_pct: ocupado ? entre(9, 18) : entre(2, 6),
      ram_used_gb: 58 + (ocupado ? 2 : 0) + entre(0, 0.3),
      ram_total_gb: 128,
      disk_read_mb_s: Math.random() < 0.15 ? entre(40, 900) : entre(0, 3),
      disk_write_mb_s: entre(0, 2) + (Math.random() < 0.1 ? entre(5, 30) : 0),
      npu_usage_pct: null,
      queue: sim.fila,
      context_used: r ? r.prompt + r.saida : sim.contexto,
    };
  }

  /**
   * Monta o `estado()` simulado do motor.
   * @param {number} t Instante.
   * @returns {Object} Estado no formato do contrato, com o `prefix_cache` da sessão.
   * @llmdoc O progresso de geração é tokens gerados sobre o alvo da requisição.
   */
  function estadoAtual(t) {
    const r = sim.req;
    let atual = null;
    if (r && sim.fase === 'reading') {
      atual = { id: r.id, tokens: r.prompt, progress: (r.reaproveitado + r.lidos) / r.prompt,
        consumed: Math.round(r.reaproveitado + r.lidos), base: r.reaproveitado };
    }
    if (r && sim.fase === 'generating') atual = { id: r.id, tokens: r.prompt, output_tokens: r.saida, progress: r.saida / r.saidaAlvo };
    return {
      state: sim.fase, queue: sim.fila, context_used: r ? r.prompt + r.saida : sim.contexto, max_context: 131072,
      model: 'Qwen3.8-Flash-Next', model_name: 'Qwen3.8-Flash-Next', current_request: atual,
      in_flight: r && (sim.fase === 'reading' || sim.fase === 'generating') ? 1 : 0, slots: 1, gdn_mxfp4: false, gdn_mxfp4_mode: 0,
      active_profile: { id: '1x131072', slots: 1, context: 131072, label: '1 slot × 131,072 tokens', production: null, cataloged: false },
      engine_start: { phase: 'ready' }, model_switch: { in_progress: false, phase: 'done' }, active_model: { id: 'Qwen3.8-Flash-Next' },
      message: sim.fase === 'error' ? 'simulated failure launching the prefill kernel' : undefined,
      prefix_cache: { available: true, reason: null, mode: 'session', origin: 'argv prefill_prefixo_reaproveitado=sessao', ...sim.cache },
    };
  }

  /**
   * Monta a `live_throughput` simulada: o pedido em curso e o último concluído.
   * @returns {Object} `{interval_s, total, requests}` no formato de `AmostradorVazao.retrato`.
   * @llmdoc Uma vaga: o total é a série do único pedido, com 1 pedido ativo nos segundos medidos.
   */
  function vazaoAtual() {
    const pedidos = [sim.vivoAnterior, sim.vivo].filter(Boolean).map((p) => ({ ...p, series: p.series.slice(-180) }));
    const total = pedidos.flatMap((p) => p.series.map(([t, pf, dc]) => [t, pf, dc, 1])).sort((a, b) => a[0] - b[0]);
    return { interval_s: 1, total, requests: pedidos };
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
   * Calcula os agregados do instantâneo sobre as requisições simuladas.
   * @param {number} t Instante.
   * @returns {Object} `{sample, p95_total_ms, p95_ttft_ms, requests_per_minute, cache_reuse_rate, reingestion_rate,
   *          mtp_acceptance_avg}`, como `_agregados()` do registro.
   * @llmdoc Re-ingestão é a fração das requisições sem prefixo reaproveitado; P95 por posto mais próximo.
   */
  function agregados(t) {
    const lista = sim.requisicoes;
    const p95 = (valores) => {
      const v = valores.filter(Number.isFinite).sort((a, b) => a - b);
      return v.length ? v[Math.min(v.length - 1, Math.ceil(0.95 * v.length) - 1)] : null;
    };
    const somaPrompt = lista.reduce((s, r) => s + r.prompt, 0);
    const mtp = lista.map((r) => r.mtp_acceptance).filter(Number.isFinite);
    return {
      sample: lista.length,
      p95_total_ms: p95(lista.map((r) => r.duration_ms)),
      p95_ttft_ms: p95(lista.map((r) => r.ttft_ms)),
      requests_per_minute: lista.filter((r) => r.time >= t - 60).length,
      cache_reuse_rate: somaPrompt > 0 ? lista.reduce((s, r) => s + r.reused, 0) / somaPrompt : null,
      reingestion_rate: lista.length ? lista.filter((r) => r.reused === 0).length / lista.length : null,
      mtp_acceptance_avg: mtp.length ? mtp.reduce((s, v) => s + v, 0) / mtp.length : null,
    };
  }

  /**
   * Monta o bloco `storage` simulado do SQLite de métricas.
   * @param {number} t Instante da medição.
   * @returns {Object} `{bytes, rows, rows_last_24h, growth_bytes_per_day, retention_s, measured_at}`.
   * @llmdoc Valores fixos plausíveis; a retenção das requisições é de 30 dias.
   */
  function armazenamento(t) {
    const linhas = { samples_second: 86400, samples_minute: 10080, samples_hour: 720, requests: sim.contador };
    return {
      bytes: 18.4 * 1048576, rows: linhas, rows_last_24h: linhas, growth_bytes_per_day: 1.9 * 1048576,
      retention_s: { samples_second: 86400, samples_minute: 604800, samples_hour: 2592000, requests: 2592000 },
      measured_at: t,
    };
  }

  /**
   * Monta o pacote SSE do instante atual.
   * @param {number} t Instante.
   * @returns {Object} `{snapshot, state, token_split, uptime_s, live_throughput}`.
   * @llmdoc Forma `{metrics: {nome: {last, timestamp, series}}}` do `snapshot`, como `instantaneo()` do registro.
   */
  function pacote(t) {
    const metrics = {};
    for (const [nome, lista] of Object.entries(sim.series)) {
      const fimSerie = lista[lista.length - 1];
      metrics[nome] = { last: fimSerie[1], timestamp: fimSerie[0], series: lista };
    }
    const fator = (f) => ({
      generated: Math.round(sim.totais.generated * f), new_prefill: Math.round(sim.totais.new_prefill * f),
      cached: Math.round(sim.totais.cached * f), requests: Math.round(sim.contador * f),
    });
    return {
      snapshot: { now: t, metrics, aggregates: agregados(t), storage: armazenamento(t), write_error: null },
      state: estadoAtual(t),
      token_split: { loaded_at: inicioServidor, last_hour: fator(1), last_24h: fator(9.4), since_load: fator(11.2) },
      uptime_s: t - inicioServidor,
      live_throughput: vazaoAtual(),
    };
  }

  /**
   * Gera o histórico agregado por balde de uma janela, com padrão diário e lacunas de inatividade.
   * @param {string} janela Janela pedida.
   * @returns {Object} `{nome_da_metrica: [[t, média, máximo]]}`, a forma de `GET /api/historico`.
   * @llmdoc Baldes sem uso (madrugada ou pausas) ficam de fora, como no servidor, e o gráfico mostra lacuna. O balde é
   *         o mesmo que o painel presume por janela, para a lacuna não aparecer em todo ponto.
   */
  function historico(janela) {
    const duracao = JANELAS_S[janela] || 3600;
    const fim = Date.now() / 1000;
    const balde = BALDES_S[janela] || 15;
    const decode = [];
    const prefill = [];
    for (let t = fim - duracao + balde; t <= fim + 1e-6; t += balde) {
      const hora = new Date(t * 1000).getHours();
      const ativo = (hora >= 8 && hora <= 23 ? 0.85 : 0.15) > Math.random();
      const d = ativo ? 44 + Math.sin(t / 5000) * 2 + entre(-2.5, 2) - (Math.random() < 0.05 ? 12 : 0) : null;
      const p = ativo ? 1500 + entre(-90, 70) : null;
      if (d !== null) decode.push([t, d, d + entre(0, 1.5)]);
      if (p !== null) prefill.push([t, p, p + entre(0, 60)]);
    }
    return { decode_tok_s: decode, prefill_tok_s: prefill };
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
  sim.requisicoes.sort((a, b) => b.time - a.time);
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
    if (!fetchOriginal) return Promise.reject(new Error(`Route outside the simulator: ${endereco.pathname}`));
    return fetchOriginal(url, opcoes);
  };
})();
