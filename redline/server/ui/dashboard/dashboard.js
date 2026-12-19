/**
 * @file Lógica do painel de saúde do motor (REDLINE): conexão SSE, normalização dos dados e desenho de cada bloco.
 *
 * Responsabilidades:
 * - Assinar `GET /api/metricas` (SSE de 1 s com `instantaneo`, `estado` e `vazao_ao_vivo`), reconectar sozinho com
 *   espera crescente e manter o indicador "Live".
 * - Ler `GET /api/historico?janela=` e `GET /api/requisicoes` periodicamente.
 * - Normalizar as formas aceitas do registro (valor solto, objeto com `valor` e `serie`, ou `ultimos` + `series`).
 * - Preencher topo, faixa de estado, gráfico ao vivo de prefill e decode por segundo (por pedido e, no lote, por vaga
 *   e no total), última inferência, pesos residentes, cache de prefixo, cartões de hardware (escondidos sem dado),
 *   grupos avançados, gráfico de vazão, arco do contexto, tabela de requisições, mistura de tokens, armazenamento e
 *   alertas.
 * - Mostrar métrica ausente como "—" com a fonte na dica, nunca como zero (no gráfico ao vivo, as curvas de vazão
 *   plotam vagas ociosas ou fora da fase continuamente em `0 tok/s`, enquanto os indicadores numéricos `now` e o topo
 *   continuam lendo apenas amostras medidas dos pedidos ativos e exibem "—" quando ausentes).
 * - Mostrar no topo o modelo e o perfil de vagas × contexto ativos e permitir trocar qualquer um dos dois pelos
 *   seletores customizados (`SeletorREDLINE`), com confirmação e progresso no modal comum (`ModalREDLINE`), exibindo a
 *   troca ou a partida do motor em andamento no lugar do estado.
 *
 * @package redline.server.front.painel
 * @llmdoc Depende de `Graficos` (charts.js), `ModalREDLINE` (../common/modal.js) e `SeletorREDLINE`
 *         (../common/seletor.js). Textos visíveis em inglês e números no formato `en-US` (superfície
 *         pública); identificadores em português. Com `?exemplo=1`, `sample_data.js` troca `EventSource` e `fetch`
 *         por um simulador antes deste arquivo rodar; o código aqui não sabe se os dados são reais ou simulados.
 */
'use strict';

(() => {
  const IDIOMA = 'en-US';
  const SEPARADOR_MODELO_PERFIL = '|';
  const JANELA_SPARK_S = 120;
  const JANELA_VIVO_MAX_S = 180;
  const JANELA_VIVO_MIN_S = 30;
  const BALDE_HISTORICO_S = { '15m': 5, '1h': 15, '6h': 60, '24h': 300, '7d': 1800, '30d': 7200 };
  const DURACAO_JANELA_S = { '15m': 900, '1h': 3600, '6h': 21600, '24h': 86400, '7d': 604800, '30d': 2592000 };

  const FONTES = {
    decode_tok_s: 'engine: decode rate of the finished request',
    prefill_tok_s: 'engine: prefill_tok_s of the last request',
    prefill_tok_s_requisicao: 'engine: prefill_tok_s of the fim event (computed prompt tokens per second of prefill, reused ones excluded)',
    ttft_ms: 'engine: ttft_ms of the fim event',
    tempo_por_token_ms: 'engine: tempo_por_token_ms of the fim event',
    mtp_aceitacao: 'engine: mtp_aceitacao of the fim event',
    gpu_uso_pct: 'PDH: busiest GPU engine, Compute included',
    gpu_mem_dedicada_gb: 'system collector: PDH dedicated GPU memory counter (Windows only)',
    gpu_mem_compartilhada_gb: 'system collector: PDH shared GPU memory counter (Windows only)',
    gpu_temp_c: 'system collector: ADL PMLog GFX temperature (Windows only)',
    potencia_w: 'system collector: ADL PMLog ASIC power (Windows only)',
    cpu_pct: 'system collector: total processor time',
    ram_usada_gb: 'system collector: physical memory in use',
    ram_total_gb: 'system collector: total physical memory',
    disco_leitura_mb_s: 'system collector: physical disk read counter',
    disco_escrita_mb_s: 'system collector: physical disk write counter',
    npu_uso_pct: 'system collector: NPU load (Windows only, with the NPU driver)',
    fila: 'core: FIFO queue depth in estado().fila',
    contexto_usado: 'engine: estado().contexto_usado',
    vazao_ao_vivo: 'server: vazao_ao_vivo in the /api/metricas SSE (per-second token counts of each request)',
  };

  const CARTOES = [
    {
      id: 'ram', titulo: 'System RAM', principal: 'ram_usada_gb', unidade: 'GB', casas: 1,
      secundarias: [{ nome: 'ram_total_gb', rotulo: 'of', unidade: 'GB', casas: 0 }],
      series: [{ nome: 'ram_usada_gb', cor: '--serie-1' }], min: 0,
    },
    {
      id: 'gpu', titulo: 'GPU load', principal: 'gpu_uso_pct', unidade: '%', casas: 0,
      series: [{ nome: 'gpu_uso_pct', cor: '--serie-1' }], min: 0, max: 100, maxFixo: true,
    },
    {
      id: 'memoria', titulo: 'GPU memory', unidade: 'GB', casas: 1, tipo: 'memoria',
      series: [{ nome: 'gpu_mem_dedicada_gb', cor: '--serie-1' }, { nome: 'gpu_mem_compartilhada_gb', cor: '--serie-2', preencher: false }], min: 0,
    },
    {
      id: 'temperatura', titulo: 'GPU temp', principal: 'gpu_temp_c', unidade: '°C', casas: 1,
      series: [{ nome: 'gpu_temp_c', cor: '--serie-5' }],
    },
    {
      id: 'potencia', titulo: 'GPU power', principal: 'potencia_w', unidade: 'W', casas: 1,
      series: [{ nome: 'potencia_w', cor: '--serie-4' }], min: 0,
    },
    {
      id: 'cpu', titulo: 'CPU', principal: 'cpu_pct', unidade: '%', casas: 0,
      series: [{ nome: 'cpu_pct', cor: '--serie-3' }], min: 0, max: 100, maxFixo: true,
    },
    {
      id: 'disco', titulo: 'Disk read', principal: 'disco_leitura_mb_s', unidade: 'MB/s', casas: 0,
      secundarias: [{ nome: 'disco_escrita_mb_s', rotulo: 'write', unidade: 'MB/s', casas: 0 }],
      series: [{ nome: 'disco_leitura_mb_s', cor: '--serie-1' }, { nome: 'disco_escrita_mb_s', cor: '--serie-5', preencher: false }], min: 0,
    },
    {
      id: 'npu', titulo: 'NPU', principal: 'npu_uso_pct', unidade: '%', casas: 0,
      series: [{ nome: 'npu_uso_pct', cor: '--serie-2' }], min: 0, max: 100, maxFixo: true,
    },
  ];

  const GRUPOS = [
    {
      titulo: 'Last request · throughput',
      linhas: [
        { rotulo: 'Decode', obter: () => daUltima('tok_s'), unidade: 'tok/s', casas: 1, fonte: FONTES.decode_tok_s },
        { rotulo: 'Prefill', obter: () => daUltima('prefill_tok_s'), unidade: 'tok/s', casas: 0, fonte: FONTES.prefill_tok_s },
        { rotulo: 'Requests per minute', obter: () => requisicoesPorMinuto(), unidade: 'req/min', casas: 2, fonte: 'computed from /api/requisicoes: mean of the last 5 minutes' },
      ],
    },
    {
      titulo: 'Latency',
      linhas: [
        { rotulo: 'Prefill to 1st token', obter: () => daUltima('ttft_ms'), unidade: 'ms', casas: 0, fonte: FONTES.ttft_ms },
        { rotulo: 'Time per token', obter: () => daUltima('tempo_por_token_ms'), unidade: 'ms', casas: 1, fonte: FONTES.tempo_por_token_ms },
        { rotulo: 'P95 total', obter: () => percentilDuracao(0.95), unidade: 's', casas: 2, fonte: 'computed from /api/requisicoes: duracao_ms of recent requests' },
      ],
    },
    {
      titulo: 'Last request · processing',
      linhas: [
        { rotulo: 'Prompt tokens computed', obter: () => reingestaoUltima(), unidade: 'tokens', casas: 0, fonte: 'computed from /api/requisicoes: prompt minus reused prefix' },
        { rotulo: 'MTP acceptance', obter: () => emPercentual(daUltima('mtp_aceitacao')), unidade: '%', casas: 1, fonte: FONTES.mtp_aceitacao },
      ],
    },
    {
      titulo: 'Capacity',
      linhas: [
        { rotulo: 'Memory in use', obter: () => ultimo('ram_usada_gb'), unidade: () => (Number.isFinite(ultimo('ram_total_gb')) ? `of ${formatar(ultimo('ram_total_gb'), 0)} GB` : 'GB'), casas: 1, fonte: FONTES.ram_usada_gb },
        { rotulo: 'Queue depth', obter: () => profundidadeFila(), unidade: 'requests', casas: 0, fonte: FONTES.fila },
        { rotulo: 'Context in use', obter: () => numero(painel.estadoMotor && painel.estadoMotor.contexto_usado), unidade: 'tokens', casas: 0, fonte: FONTES.contexto_usado },
      ],
    },
  ];

  const ROTULOS_ESTADO = { ocioso: 'Idle', lendo: 'Prefill', gerando: 'Decode', fila: 'Queued', erro: 'Error' };

  /** Rótulo e dica do modo dos pesos por código `gdn_mxfp4_modo` (MODOS_GDN_MXFP4 de motor/base.py), em inglês. */
  const MODOS_PESOS = {
    0: ['Standard', 'Standard mode: GDN projections in INT8'],
    1: ['Fast · GDN MXFP4', 'Fast mode: GDN projections in MXFP4 (W4A16), same weights'],
    2: ['Fast · sem_ab', 'Fast sem_ab: GDN projections in MXFP4 with the b and a gates in INT8, same weights'],
    3: ['Fast · out', 'Fast out: only the GDN out_proj in MXFP4, same weights'],
    4: ['Fast · out_miolo', 'Fast out_miolo: GDN out_proj in MXFP4 except the edge layers, same weights'],
  };

  const painel = {
    fontesSistema: {},
    ultimos: {},
    seriesServidor: {},
    seriesLocais: {},
    agora: Date.now() / 1000,
    estadoMotor: null,
    catalogoModelos: null,
    seletorModelo: null,
    seletorPerfil: null,
    noAr: null,
    requisicoes: null,
    falhaRequisicoes: null,
    vistas: null,
    historico: null,
    falhaHistorico: null,
    janela: '1h',
    historicoCarregadoEm: 0,
    razao: null,
    janelaRazao: 'hora',
    armazenamento: null,
    alertas: [],
    vazao: null,
    vivo: null,
    geometriaVivo: null,
    destaqueVivo: null,
    geometriaVazao: null,
    destaqueVazao: null,
  };

  const conexao = { fonte: null, tentativas: 0, ultimaMensagem: 0, reconexao: null, estado: 'desconectado' };

  /**
   * Atalho para `document.getElementById`.
   * @param {string} id Id do elemento.
   * @returns {HTMLElement} Elemento encontrado.
   * @throws {Error} Quando o id não existe na página (erro de montagem do HTML).
   * @llmdoc Falha explícita em vez de seguir com nulo e quebrar adiante.
   */
  function el(id) {
    const elemento = document.getElementById(id);
    if (!elemento) throw new Error(`Elemento #${id} ausente no painel`);
    return elemento;
  }

  /**
   * Converte um valor em número finito ou null.
   * @param {*} v Valor bruto.
   * @returns {number|null} Número finito ou null para ausente.
   * @llmdoc Base da regra "ausente nunca vira zero"; string numérica é aceita.
   */
  function numero(v) {
    if (v === null || v === undefined || typeof v === 'boolean' || (typeof v === 'string' && !v.trim())) return null;
    const n = typeof v === 'number' ? v : Number(v);
    return Number.isFinite(n) ? n : null;
  }

  /**
   * Formata um número em inglês (en-US) com casas fixas; ausente vira "—".
   * @param {number|null} v Valor.
   * @param {number} casas Casas decimais.
   * @returns {string} Texto formatado.
   * @llmdoc Usado em todo número exibido.
   */
  function formatar(v, casas) {
    if (!Number.isFinite(v)) return '—';
    return v.toLocaleString(IDIOMA, { minimumFractionDigits: casas, maximumFractionDigits: casas });
  }

  /**
   * Formata contagens de tokens de forma compacta (k e M).
   * @param {number|null} v Contagem.
   * @returns {string} Ex.: `8.2k`, `1.30M` ou `—`.
   * @llmdoc Mistura de tokens, cache de prefixo e colunas de prompt.
   */
  function formatarTokens(v) {
    if (!Number.isFinite(v)) return '—';
    if (Math.abs(v) >= 1e6) return `${formatar(v / 1e6, 2)}M`;
    if (Math.abs(v) >= 1e4) return `${formatar(v / 1e3, 1)}k`;
    return formatar(v, 0);
  }

  /**
   * Formata bytes em B, KB, MB ou GB.
   * @param {number|null} v Bytes.
   * @returns {string} Texto com unidade ou `—`.
   * @llmdoc Bloco de armazenamento do histórico.
   */
  function formatarBytes(v) {
    if (!Number.isFinite(v)) return '—';
    const unidades = ['B', 'KB', 'MB', 'GB', 'TB'];
    let i = 0;
    let x = v;
    while (Math.abs(x) >= 1024 && i < unidades.length - 1) { x /= 1024; i += 1; }
    return `${formatar(x, i ? 1 : 0)} ${unidades[i]}`;
  }

  /**
   * Formata uma duração em segundos de forma legível.
   * @param {number|null} s Segundos.
   * @returns {string} Ex.: `3 d 4 h`, `2 h 05 min`, `12 min 30 s` ou `—`.
   * @llmdoc Tempo no ar do topo e idade do último pedido.
   */
  function formatarDuracao(s) {
    if (!Number.isFinite(s) || s < 0) return '—';
    const d = Math.floor(s / 86400);
    const h = Math.floor((s % 86400) / 3600);
    const m = Math.floor((s % 3600) / 60);
    const seg = Math.floor(s % 60);
    if (d) return `${d} d ${h} h`;
    if (h) return `${h} h ${String(m).padStart(2, '0')} min`;
    if (m) return `${m} min ${String(seg).padStart(2, '0')} s`;
    return `${seg} s`;
  }

  /**
   * Formata a hora local com segundos.
   * @param {number} t Instante em segundos Unix.
   * @returns {string} Ex.: `14:05:09`.
   * @llmdoc Dicas dos gráficos, tabela de requisições e alertas.
   */
  function formatarHora(t) {
    return new Date(t * 1000).toLocaleTimeString(IDIOMA, { hour12: false });
  }

  /**
   * Converte instante (segundos, milissegundos ou texto ISO) em segundos Unix.
   * @param {*} v Instante bruto.
   * @returns {number|null} Segundos Unix ou null.
   * @llmdoc Aceita as formas prováveis do registro sem presumir uma só.
   */
  function instante(v) {
    if (typeof v === 'string' && !/^\d+(\.\d+)?$/.test(v)) {
      const ms = Date.parse(v);
      return Number.isFinite(ms) ? ms / 1000 : null;
    }
    const n = numero(v);
    if (n === null) return null;
    return n > 1e12 ? n / 1000 : n;
  }

  /**
   * Escapa texto para inserir em HTML.
   * @param {*} v Valor.
   * @returns {string} Texto escapado.
   * @llmdoc Toda string vinda do servidor passa aqui antes de ir para `innerHTML`.
   */
  function escapar(v) {
    return String(v).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  /**
   * Monta o HTML de um número com dica de fonte quando ausente.
   * @param {number|null} v Valor.
   * @param {number} casas Casas decimais.
   * @param {string} fonte Origem da métrica, exibida na dica quando ausente.
   * @param {string} [classe] Classes extras.
   * @returns {string} `<span>` com o número ou com "—" e `title`.
   * @llmdoc Forma única de exibir número em HTML montado por texto.
   */
  function htmlNumero(v, casas, fonte, classe = '') {
    if (!Number.isFinite(v)) return `<span class="num ausente ${classe}" title="No data. Source: ${escapar(fonte)}">—</span>`;
    return `<span class="num ${classe}">${formatar(v, casas)}</span>`;
  }

  /**
   * Preenche um elemento com um número ou com "—" e a dica da fonte.
   * @param {HTMLElement} alvo Elemento.
   * @param {number|null} v Valor.
   * @param {number} casas Casas decimais.
   * @param {string} fonte Origem para a dica.
   * @returns {void}
   * @llmdoc Forma única de exibir número em elemento existente.
   */
  function definirNumero(alvo, v, casas, fonte) {
    const ausente = !Number.isFinite(v);
    alvo.textContent = ausente ? '—' : formatar(v, casas);
    alvo.classList.toggle('ausente', ausente);
    alvo.title = ausente ? `No data. Source: ${fonte}` : '';
  }

  /**
   * Converte uma série em lista de pontos `{t, v}` ordenada.
   * @param {*} lista Série bruta: pares `[t, v]`, objetos `{t|instante, v|valor|media}` ou números a 1 s.
   * @param {number} agora Instante de referência para séries só de números.
   * @returns {Array<{t:number, v:(number|null)}>} Pontos.
   * @llmdoc Aceita as formas prováveis de `instantaneo()` e `historico()`.
   */
  function normalizarSerie(lista, agora) {
    if (!Array.isArray(lista)) return [];
    const pontos = lista.map((item, i) => {
      if (Array.isArray(item)) return { t: instante(item[0]), v: numero(item[1]) };
      if (item && typeof item === 'object') {
        return {
          t: instante(item.t ?? item.instante ?? item.tempo ?? item.inicio),
          v: numero(item.v ?? item.valor ?? item.media ?? item.med),
        };
      }
      return { t: agora - (lista.length - 1 - i), v: numero(item) };
    }).filter((p) => p.t !== null);
    pontos.sort((a, b) => a.t - b.t);
    return pontos;
  }

  /**
   * Normaliza o `instantaneo()` do registro em último valor e série por nome de métrica.
   * @param {*} bruto Objeto do SSE.
   * @param {number} agora Instante de referência.
   * @returns {Object<string, {valor: (number|null), serie: Array}>} Métricas normalizadas.
   * @llmdoc Aceita `{nome: número}`, `{nome: {valor, serie}}`, `{nome: [[t, v]]}` e `{ultimos, series}`;
   *         objeto que não tem cara de métrica é ignorado.
   */
  function normalizarInstantaneo(bruto, agora) {
    const saida = {};
    if (!bruto || typeof bruto !== 'object') return saida;
    const fonte = bruto.metricas && typeof bruto.metricas === 'object' ? bruto.metricas : bruto;
    const valores = fonte.ultimos || fonte.valores;
    const series = fonte.series;
    if (valores && typeof valores === 'object' && !Array.isArray(valores)) {
      const nomes = new Set([...Object.keys(valores), ...Object.keys(series || {})]);
      for (const nome of nomes) {
        const serie = normalizarSerie(series && series[nome], agora);
        const valor = nome in valores ? numero(valores[nome]) : (serie.length ? serie[serie.length - 1].v : null);
        saida[nome] = { valor, serie };
      }
      return saida;
    }
    for (const [nome, item] of Object.entries(fonte)) {
      if (typeof item === 'number' || item === null || typeof item === 'string') {
        if (typeof item === 'string' && numero(item) === null) continue;
        saida[nome] = { valor: numero(item), serie: [] };
      } else if (Array.isArray(item)) {
        const serie = normalizarSerie(item, agora);
        saida[nome] = { valor: serie.length ? serie[serie.length - 1].v : null, serie };
      } else if (item && typeof item === 'object') {
        const temValor = ['valor', 'ultimo', 'atual', 'v'].some((c) => c in item);
        const listaSerie = item.serie ?? item.series ?? item.pontos;
        if (!temValor && !Array.isArray(listaSerie)) continue;
        const serie = normalizarSerie(listaSerie, agora);
        const valor = temValor ? numero(item.valor ?? item.ultimo ?? item.atual ?? item.v) : (serie.length ? serie[serie.length - 1].v : null);
        const medidoEm = instante(item.instante) ?? serie.at(-1)?.t ?? null;
        saida[nome] = { valor, serie, medidoEm };
      }
    }
    return saida;
  }

  /**
   * Último valor de uma métrica.
   * @param {string} nome Nome da métrica do contrato.
   * @returns {number|null} Valor ou null se ausente.
   * @llmdoc Acesso único aos valores do último pacote SSE.
   */
  function ultimo(nome) {
    return conexao.estado === 'vivo' && nome in painel.ultimos ? painel.ultimos[nome] : null;
  }

  /**
   * Série de 120 s de uma métrica: a do servidor quando tem ao menos 2 pontos, senão a acumulada no navegador.
   * @param {string} nome Nome da métrica.
   * @returns {Array<{t:number, v:(number|null)}>} Pontos.
   * @llmdoc A série local cobre o caso de o registro mandar só o último valor.
   */
  function serie(nome) {
    const doServidor = painel.seriesServidor[nome];
    if (doServidor && doServidor.length) return doServidor;
    return painel.seriesLocais[nome] || [];
  }

  /**
   * Converte fração (0 a 1) em percentual; valor já acima de 1 é tratado como percentual.
   * @param {number|null} v Fração ou percentual.
   * @returns {number|null} Percentual.
   * @llmdoc Aceitação do MTP vem como fração no contrato (0,69).
   */
  function emPercentual(v) {
    if (!Number.isFinite(v)) return null;
    return v <= 1 ? v * 100 : v;
  }

  /**
   * Lê um campo da linha de requisição aceitando nomes alternativos.
   * @param {Object} linha Linha de `/api/requisicoes`.
   * @param {string[]} nomes Nomes candidatos, em ordem de preferência.
   * @returns {*} Primeiro valor definido ou undefined.
   * @llmdoc Os nomes canônicos são os do contrato (`registrar_requisicao`).
   */
  function campo(linha, nomes) {
    for (const n of nomes) if (linha && linha[n] !== undefined) return linha[n];
    return undefined;
  }

  /**
   * Média de requisições por minuto nos últimos 5 minutos.
   * @returns {number|null} Requisições por minuto ou null sem lista carregada.
   * @llmdoc Grupo de vazão do modo avançado.
   */
  function requisicoesPorMinuto() {
    if (!painel.requisicoes) return null;
    const limite = painel.agora - 300;
    const n = painel.requisicoes.filter((r) => (instante(campo(r, ['hora', 'instante'])) ?? 0) >= limite).length;
    return n / 5;
  }

  /**
   * Percentil da duração total das requisições recentes, em segundos.
   * @param {number} p Percentil entre 0 e 1.
   * @returns {number|null} Duração em segundos ou null sem dados.
   * @llmdoc Método do vizinho mais próximo sobre a lista de `/api/requisicoes`.
   */
  function percentilDuracao(p) {
    if (!painel.requisicoes) return null;
    const duracoes = painel.requisicoes.map((r) => numero(campo(r, ['duracao_ms']))).filter(Number.isFinite).sort((a, b) => a - b);
    if (!duracoes.length) return null;
    return duracoes[Math.min(duracoes.length - 1, Math.ceil(p * duracoes.length) - 1)] / 1000;
  }

  /**
   * Tokens de prompt que a última requisição precisou calcular (prompt menos reaproveitado).
   * @returns {number|null} Tokens ou null sem dados.
   * @llmdoc Grupo de processamento do modo avançado.
   */
  function reingestaoUltima() {
    const r = ultimaConcluida();
    if (!r) return null;
    const p = numero(campo(r, ['prompt', 'tokens_prompt']));
    const a = numero(campo(r, ['reaproveitado', 'tokens_reaproveitados']));
    return p === null || a === null ? null : p - a;
  }

  /**
   * Profundidade da fila: `estado().fila`, senão a métrica `fila`.
   * @returns {number|null} Pedidos na fila.
   * @llmdoc Pílula da fila e grupo de capacidade.
   */
  function profundidadeFila() {
    const doEstado = numero(painel.estadoMotor && painel.estadoMotor.fila);
    return doEstado !== null ? doEstado : ultimo('fila');
  }

  /* ---------------- Montagem inicial ---------------- */

  /**
   * Cria os cartões de hardware a partir de `CARTOES`, todos escondidos até chegar amostra.
   * @returns {void}
   * @llmdoc Roda uma vez; `renderizarCartoes` mostra só os que têm dado.
   */
  function montarCartoes() {
    el('grade-cartoes').innerHTML = CARTOES.map((c) => `
      <article class="cartao cartao-hw" id="cartao-${c.id}" hidden>
        <h3>${escapar(c.titulo)}</h3>
        <div class="metrica-principal"><span class="valor num" data-papel="valor">—</span><span class="unidade">${escapar(c.unidade)}</span>
          <span class="metrica-secundaria" data-papel="secundaria"></span></div>
        <canvas class="sparkline" data-papel="spark"></canvas>
      </article>`).join('');
  }

  /**
   * Cria os grupos do modo avançado a partir de `GRUPOS`.
   * @returns {void}
   * @llmdoc Roda uma vez; `renderizarGrupos` atualiza os valores.
   */
  function montarGrupos() {
    el('grade-grupos').innerHTML = GRUPOS.map((g, gi) => `
      <article class="cartao">
        <h3>${escapar(g.titulo)}</h3>
        <ul class="linhas">${g.linhas.map((l, li) => `
          <li><span class="rotulo">${escapar(l.rotulo)}</span>
          <span><span class="valor num" id="grupo-${gi}-${li}">—</span><span class="unidade" id="grupo-${gi}-${li}-u"></span></span></li>`).join('')}
        </ul>
      </article>`).join('');
  }

  /* ---------------- Vazão ao vivo ---------------- */

  /**
   * Converte um pedido de `vazao_ao_vivo` em séries de prefill e decode.
   * @param {Object} bruto Pedido do retrato (`id`, `vaga`, `ativo`, `inicio`, `fim`, `serie` de `[t, prefill, decode]`).
   * @returns {Object} Pedido com `prefill` e `decode` em pontos `{t, v}`.
   * @llmdoc Ponto nulo continua nulo (lacuna no gráfico).
   */
  function normalizarPedidoVivo(bruto) {
    const serieBruta = Array.isArray(bruto.serie) ? bruto.serie : [];
    return {
      id: bruto.id, vaga: numero(bruto.vaga), ativo: bruto.ativo === true, fase: bruto.fase,
      inicio: instante(bruto.inicio), fim: instante(bruto.fim),
      prefillTokens: numero(bruto.prefill_tokens), decodeTokens: numero(bruto.decode_tokens),
      prefill: serieBruta.map((p) => ({ t: instante(p[0]), v: numero(p[1]) })).filter((p) => p.t !== null),
      decode: serieBruta.map((p) => ({ t: instante(p[0]), v: numero(p[2]) })).filter((p) => p.t !== null),
    };
  }

  /**
   * Último valor medido de uma série nos últimos segundos.
   * @param {Array<{t:number, v:(number|null)}>} pontos Série.
   * @param {number} ate Instante de referência.
   * @param {number} [idadeMax] Idade máxima aceita, em segundos.
   * @returns {number|null} Valor ou null.
   * @llmdoc "Agora" do gráfico ao vivo e decode do topo; ponto velho não conta como atual.
   */
  function valorRecente(pontos, ate, idadeMax = 3) {
    for (let i = pontos.length - 1; i >= 0; i -= 1) {
      if (ate - pontos[i].t > idadeMax) return null;
      if (Number.isFinite(pontos[i].v)) return pontos[i].v;
    }
    return null;
  }

  /**
   * Resolve cor estável e distinta para a vaga `vaga` (paleta CSS `--vaga-1..--vaga-8` e HSL determinístico acima de 8).
   * @param {number} vaga Índice físico da vaga (`>= 0`).
   * @returns {string} Expressão CSS/hex utilizável tanto em canvas quanto em estilo inline.
   * @llmdoc Evita colisão de cor entre Slot 1 e Slot 9 em perfis com mais de 8 vagas (A8).
   */
  function corVaga(vaga) {
    if (Number.isInteger(vaga) && vaga >= 0 && vaga < 8) {
      return Graficos.cor(`--vaga-${vaga + 1}`);
    }
    const idx = Math.max(0, Math.floor(Number(vaga) || 0));
    const matiz = (idx * 137.508 + 24) % 360;
    const claro = document.documentElement.dataset.tema === 'claro';
    return `hsl(${Math.round(matiz)}, 66%, ${claro ? 42 : 60}%)`;
  }

  /**
   * Encurta identificadores de pedido longos para evitar quebra de linha no cabeçalho do gráfico ao vivo.
   * @param {*} id Identificador bruto do pedido.
   * @returns {string} Id original quando curto (`<= 14` caracteres) ou prefixo com reticências.
   * @llmdoc Mantém o cabeçalho `.vivo-cabecalho` em altura estável na transição entre pedido ativo e último concluído.
   */
  function encurtarIdPedido(id) {
    const texto = String(id ?? '');
    return texto.length > 14 ? `${texto.slice(0, 12)}…` : texto;
  }

  /**
   * Agrupa pontos de prefill ou decode de todos os pedidos da janela que passaram por uma mesma vaga.
   * @param {Array<Object>} pedidos Lista normalizada de pedidos recentes (ativos e concluídos).
   * @param {number} vaga Índice físico da vaga (`0..N-1`).
   * @param {'prefill'|'decode'} medida Campo da série a extrair.
   * @param {number} inicio Instante inicial da janela visível.
   * @param {number} fim Instante final da janela visível.
   * @returns {Array<{t:number, v:number}>} Pontos finitos ordenados por tempo, somando eventuais colisões no mesmo tick.
   * @llmdoc Permite manter as séries `Slot 1..Slot N` contínuas no gráfico ao vivo mesmo quando uma vaga termina um
   *         turno e inicia outro logo em seguida; valores nulos não sobrescrevem medições finitas do mesmo instante.
   */
  function juntarPontosVaga(pedidos, vaga, medida, inicio, fim) {
    const porMs = new Map();
    for (const p of pedidos) {
      if (p.vaga !== vaga) continue;
      for (const pt of p[medida]) {
        if (pt.t < inicio - 1 || pt.t > fim + 1 || !Number.isFinite(pt.v)) continue;
        const chave = Math.round(pt.t * 1000);
        const atual = porMs.get(chave);
        porMs.set(chave, { t: atual ? atual.t : pt.t, v: (atual ? atual.v : 0) + pt.v });
      }
    }
    return [...porMs.values()].sort((a, b) => a.t - b.t);
  }

  /**
   * Constrói uma grade temporal contínua sobre `[inicio, fim]` preservando todos os ticks reais do amostrador.
   * @param {number} inicio Instante inicial da janela visível (segundos Unix).
   * @param {number} fim Instante final da janela visível (segundos Unix).
   * @param {number} intervaloS Espaçamento base do amostrador (em segundos, `>= 0.25`).
   * @param {Array<{t:number}>} totalBruto Pontos brutos de `vazao_ao_vivo.total`.
   * @param {Array<Object>} pedidos Pedidos normalizados da janela.
   * @returns {Array<number>} Lista estritamente crescente de instantes cobrindo `[inicio, fim]` sem buracos acima de `2.1 * intervaloS`.
   * @llmdoc Preserva todos os ticks reais sem inventar zeros em jitter normal do amostrador (`<= 2.1 * intervaloS`, A2),
   *         nunca sintetiza um ponto `0` artificial em `fim` quando há tick real recente (`<= 2.1 * intervaloS`, A1),
   *         e só preenche `inicio` com `0` quando há lacuna real `> 2.1 * intervaloS` antes do primeiro tick da janela
   *         (evita rampa falsa em janela móvel contínua, A3, e evita lacuna vazia após ociosidade, A7).
   */
  function construirGradeTempoVivo(inicio, fim, intervaloS, totalBruto, pedidos) {
    const passo = Number.isFinite(intervaloS) && intervaloS >= 0.25 ? intervaloS : 1;
    const porMs = new Map();
    const incluir = (t) => {
      if (!Number.isFinite(t) || t < inicio || t > fim) return;
      const chave = Math.round(t * 1000);
      if (!porMs.has(chave)) porMs.set(chave, t);
    };
    for (const p of totalBruto) incluir(p.t);
    for (const p of pedidos) {
      for (const pt of p.prefill) incluir(pt.t);
      for (const pt of p.decode) incluir(pt.t);
    }
    const reais = [...porMs.values()].sort((a, b) => a - b);
    const pontosBase = [];
    if (!reais.length) {
      pontosBase.push(inicio);
      if (fim > inicio + 0.05) pontosBase.push(fim);
    } else {
      if (reais[0] - inicio > passo * 2.1) pontosBase.push(inicio);
      for (const t of reais) pontosBase.push(t);
      if (fim - reais[reais.length - 1] > passo * 2.1) pontosBase.push(fim);
    }
    const grade = [];
    for (let i = 0; i < pontosBase.length; i += 1) {
      const atual = pontosBase[i];
      if (i > 0) {
        const anterior = pontosBase[i - 1];
        const delta = atual - anterior;
        if (delta > passo * 2.1) {
          const divisoes = Math.ceil(delta / passo);
          for (let j = 1; j < divisoes; j += 1) {
            grade.push(anterior + (delta * j) / divisoes);
          }
        }
      }
      grade.push(atual);
    }
    return grade;
  }

  /**
   * Projeta uma série esparsa sobre a grade temporal contínua, preenchendo com `0` os segundos sem atividade na fase.
   * @param {Array<{t:number, v:(number|null)}>} pontos Pontos medidos da série.
   * @param {Array<number>} gradeTempos Instantes ordenados produzidos por `construirGradeTempoVivo`.
   * @returns {Array<{t:number, v:number}>} Série contínua com um valor finito em cada instante da grade.
   * @llmdoc Usada na curva plotada do gráfico ao vivo (e na tabela/dica que espelham exatamente a curva) para manter
   *         todas as vagas visíveis inclusive em `0 tok/s`. Os indicadores numéricos (`Decode now`, `Prefill now` e
   *         topo) não usam esta série: leem apenas amostras medidas dos pedidos ativos (`prefillAtivo`/`decodeAtivo`).
   */
  function preencherSerieComZero(pontos, gradeTempos) {
    const porMs = new Map();
    for (const pt of pontos) {
      if (!pt || !Number.isFinite(pt.t) || !Number.isFinite(pt.v)) continue;
      porMs.set(Math.round(pt.t * 1000), pt.v);
    }
    return gradeTempos.map((t) => {
      const v = porMs.get(Math.round(t * 1000));
      return { t, v: Number.isFinite(v) ? v : 0 };
    });
  }

  /**
   * Sintetiza a série agregada `Total` somando valores finitos por segundo quando o SSE não traz `vazao_ao_vivo.total`.
   * @param {Array<Object>} pedidos Lista normalizada de pedidos.
   * @param {'prefill'|'decode'} medida Campo da série a somar.
   * @param {number} inicio Instante inicial da janela visível.
   * @param {number} fim Instante final da janela visível.
   * @returns {Array<{t:number, v:number}>} Série agregada ordenada por tempo.
   * @llmdoc Garante que a linha `Total`, a tabela `Show data` e as séries exclusivas de pedidos ativos (`prefillAtivo`/
   *         `decodeAtivo`) agreguem corretamente cada segundo sem misturar pedidos concluídos.
   */
  function somarSeriesPorTempo(pedidos, medida, inicio, fim) {
    const somas = new Map();
    for (const p of pedidos) {
      for (const pt of p[medida]) {
        if (pt.t < inicio - 1 || pt.t > fim + 1 || !Number.isFinite(pt.v)) continue;
        const chave = Math.round(pt.t * 1000);
        const atual = somas.get(chave);
        somas.set(chave, { t: atual ? atual.t : pt.t, v: (atual ? atual.v : 0) + pt.v });
      }
    }
    return [...somas.values()].sort((a, b) => a.t - b.t);
  }

  /**
   * Decide o que o gráfico ao vivo mostra: os pedidos em curso, o último concluído ou a linha base em 0 de todas as vagas.
   * @returns {Object|null} `{modo, pedidos, multi, vagasTotal, vagasAtivas, inicio, fim, intervaloS, prefill: [séries],
   *          decode: [séries], prefillRef, decodeRef, prefillAtivo, decodeAtivo}` ou null; `*Ref` é a série contínua
   *          plotada (Total ou pedido único) e `*Ativo` é a série medida bruta agregada exclusivamente dos pedidos
   *          ativos (`ativos`), sem concluídos nem zeros sintéticos, usada por `decodeAgora()` e pelos indicadores "now".
   * @llmdoc Motor com múltiplas vagas (`estado.vagas > 1`, ex. 8 slots): mantém SEMPRE o modo multi-vaga estável com
   *         `Total` tracejado + `Slot 1..Slot N` em suas cores fixas (`corVaga`), plotadas continuamente inclusive em
   *         `0 tok/s` sobre os ticks reais do amostrador, mesmo quando o lote está em 0 ou 1 pedido ativo entre turnos
   *         ou antes do primeiro pedido. Sem `estado.vagas`, só entra em modo multi quando há >1 pedido ativo
   *         simultâneo. `fim` inclui o tick real mais recente para não descartar medições entre `instantaneo()` e
   *         `retrato()` (A1). Sem conexão viva devolve null.
   */
  function montarVivo() {
    const v = painel.vazao;
    if (conexao.estado !== 'vivo' || !v || !Array.isArray(v.pedidos)) return null;
    const vagasMotor = Math.max(0, Math.floor(numero(painel.estadoMotor?.vagas) ?? 0));
    const multiPorVagas = vagasMotor > 1;
    if (!v.pedidos.length && !multiPorVagas) return null;
    const pedidos = v.pedidos.map(normalizarPedidoVivo);
    const ativos = pedidos.filter((p) => p.ativo).sort((a, b) => (a.vaga ?? Infinity) - (b.vaga ?? Infinity));
    const concluidos = pedidos.filter((p) => !p.ativo && p.fim !== null).sort((a, b) => b.fim - a.fim);
    const modo = ativos.length ? 'vivo' : (concluidos.length ? 'ultimo' : 'ocioso');
    const mostrar = ativos.length ? ativos : (concluidos.length ? [concluidos[0]] : []);
    if (modo !== 'ocioso' && !mostrar[0]) return null;
    const multi = multiPorVagas || mostrar.length > 1;
    const vagasTotal = multiPorVagas ? vagasMotor : mostrar.length;
    const vagasAtivas = new Set(ativos.map((p) => p.vaga).filter((idx) => Number.isInteger(idx)));
    const totalBruto = (Array.isArray(v.total) ? v.total : [])
      .map((p) => ({ t: instante(p[0]), p: numero(p[1]), d: numero(p[2]) }))
      .filter((p) => p.t !== null);
    let maxTickReal = -Infinity;
    for (const p of totalBruto) if (p.t > maxTickReal) maxTickReal = p.t;
    for (const p of pedidos) {
      for (const pt of p.prefill) if (pt.t > maxTickReal) maxTickReal = pt.t;
      for (const pt of p.decode) if (pt.t > maxTickReal) maxTickReal = pt.t;
    }
    const fimBase = modo === 'ultimo' ? Math.max(painel.agora, mostrar[0].fim) : painel.agora;
    const fim = Number.isFinite(maxTickReal) ? Math.max(fimBase, maxTickReal) : fimBase;
    const maisAntigo = mostrar.length ? Math.min(...mostrar.map((p) => p.inicio ?? fim)) : fim;
    const inicio = Math.min(fim - JANELA_VIVO_MIN_S, Math.max(maisAntigo - 1, fim - JANELA_VIVO_MAX_S));
    const intervaloS = Math.max(0.25, numero(v.intervalo_s) ?? 1);
    const totalPrefillBruto = totalBruto.length
      ? totalBruto.map((p) => ({ t: p.t, v: p.p }))
      : somarSeriesPorTempo(pedidos, 'prefill', inicio, fim);
    const totalDecodeBruto = totalBruto.length
      ? totalBruto.map((p) => ({ t: p.t, v: p.d }))
      : somarSeriesPorTempo(pedidos, 'decode', inicio, fim);
    const gradeTempos = construirGradeTempoVivo(inicio, fim, intervaloS, totalBruto, pedidos);
    const montarSeries = (medida, padrao, serieTotalBruta) => {
      if (!multi) {
        const pontosBase = serieTotalBruta.length ? serieTotalBruta : mostrar[0][medida];
        return [{
          rotulo: mostrar[0].id,
          cor: Graficos.cor(padrao),
          pontos: preencherSerieComZero(pontosBase, gradeTempos),
          largura: 2,
        }];
      }
      const series = [{
        rotulo: 'Total', cor: Graficos.cor('--texto-2'), largura: 1.8, tracejado: true, total: true,
        pontos: preencherSerieComZero(serieTotalBruta, gradeTempos),
      }];
      if (multiPorVagas) {
        for (let vaga = 0; vaga < vagasMotor; vaga += 1) {
          series.push({
            rotulo: `Slot ${vaga + 1}`,
            vaga,
            ativo: vagasAtivas.has(vaga),
            cor: corVaga(vaga),
            pontos: preencherSerieComZero(juntarPontosVaga(pedidos, vaga, medida, inicio, fim), gradeTempos),
            largura: vagasAtivas.has(vaga) ? 2.1 : 1.5,
          });
        }
        // Inclui eventual pedido ativo sem índice de vaga explícito para nunca sumir do gráfico (A4).
        mostrar.forEach((p, idxExtra) => {
          if (!Number.isInteger(p.vaga) || p.vaga < 0 || p.vaga >= vagasMotor) {
            series.push({
              rotulo: String(p.id || `Req ${idxExtra + 1}`),
              vaga: null,
              ativo: p.ativo,
              cor: corVaga(vagasMotor + idxExtra),
              pontos: preencherSerieComZero(p[medida], gradeTempos),
              largura: 2,
            });
          }
        });
      } else {
        mostrar.forEach((p, idx) => {
          const vIdx = Number.isInteger(p.vaga) && p.vaga >= 0 ? p.vaga : idx;
          series.push({
            rotulo: Number.isInteger(p.vaga) ? `Slot ${p.vaga + 1}` : String(p.id || `Request ${idx + 1}`),
            vaga: p.vaga,
            ativo: p.ativo,
            cor: corVaga(vIdx),
            pontos: preencherSerieComZero(p[medida], gradeTempos),
            largura: 2,
          });
        });
      }
      return series;
    };
    const prefill = montarSeries('prefill', '--serie-2', totalPrefillBruto);
    const decode = montarSeries('decode', '--serie-1', totalDecodeBruto);
    // Indicadores "now" e topo leem exclusivamente pedidos ativos, nunca concluídos recentes (A4).
    const prefillAtivo = somarSeriesPorTempo(ativos, 'prefill', -Infinity, Infinity);
    const decodeAtivo = somarSeriesPorTempo(ativos, 'decode', -Infinity, Infinity);
    return {
      modo, pedidos: mostrar, multi, vagasTotal, vagasAtivas, inicio, fim, intervaloS, prefill, decode,
      prefillRef: prefill[0], decodeRef: decode[0],
      prefillAtivo, decodeAtivo,
    };
  }

  /**
   * Taxa de decode atual: o total do lote ou o único pedido em curso, medido nos últimos 3 s.
   * @returns {number|null} tok/s ou null sem pedido gerando.
   * @llmdoc Topo do painel e legenda da faixa de estado; lê apenas os pedidos ativos (`decodeAtivo`), nunca concluídos.
   */
  function decodeAgora() {
    const vivo = painel.vivo;
    if (!vivo || vivo.modo !== 'vivo' || conexao.estado !== 'vivo') return null;
    return valorRecente(vivo.decodeAtivo, painel.agora);
  }

  /**
   * Desenha os gráficos ao vivo de prefill e decode lado a lado, a legenda, o "agora" e a tabela de dados.
   * @returns {void}
   * @llmdoc Dois canvas independentes (prefill à esquerda, decode à direita) na mesma janela de tempo e preservando a
   *         altura total do bloco, dando escala vertical própria e mais legível a cada medida. Sem pedido no retrato
   *         mostra "No request in flight."; sem conexão viva, "Telemetry disconnected" (nada do último pacote aparece
   *         como atual); com o motor ocioso mostra o último pedido concluído com a idade dele. Guarda a geometria de
   *         ambos os gráficos para a dica do mouse.
   */
  function renderizarVivo() {
    const vivo = painel.vivo = montarVivo();
    const canvasPrefill = el('grafico-vivo-prefill');
    const canvasDecode = el('grafico-vivo-decode');
    const vazio = el('vazio-vivo');
    if (!vivo) {
      vazio.style.display = 'grid';
      vazio.textContent = conexao.estado !== 'vivo' ? 'Telemetry disconnected: no live data.'
        : painel.vazao ? 'No request in flight.' : 'Waiting for vazao_ao_vivo from /api/metricas…';
      const subtituloVazio = el('vivo-subtitulo');
      subtituloVazio.textContent = 'per second';
      subtituloVazio.title = '';
      // Mantém placeholders estruturais em #vivo-agora e #vivo-legenda para evitar salto vertical em .vivo-cabecalho (A6).
      el('vivo-agora').innerHTML =
        `<span><i style="background: var(--serie-2)"></i>Prefill ${htmlNumero(null, 0, FONTES.vazao_ao_vivo)} <small>tok/s now</small></span>` +
        `<span><i style="background: var(--serie-1)"></i>Decode ${htmlNumero(null, 1, FONTES.vazao_ao_vivo)} <small>tok/s now</small></span>` +
        `<span class="tokens">${htmlNumero(null, 0, FONTES.vazao_ao_vivo)} <small>prompt tokens computed</small> · ` +
        `${htmlNumero(null, 0, FONTES.vazao_ao_vivo)} <small>generated</small></span>`;
      const vagasEsp = Math.max(0, Math.floor(numero(painel.estadoMotor?.vagas) ?? 0));
      el('vivo-legenda').innerHTML = vagasEsp > 1
        ? Array.from({ length: vagasEsp }, (_, idx) => `<span class="legenda-ociosa"><i style="background: ${escapar(corVaga(idx))}"></i>Slot ${idx + 1}</span>`).join('') +
          '<span><i class="marca-total"></i>Total</span>'
        : '<span><i style="background: var(--serie-2)"></i>Prefill</span><span><i style="background: var(--serie-1)"></i>Decode</span>';
      const baseVazia = { inicio: painel.agora - JANELA_VIVO_MIN_S, fim: painel.agora, buracoS: 2.2 };
      painel.geometriaVivo = {
        prefill: Graficos.desenharPaineis(canvasPrefill, { ...baseVazia, paineis: [{ titulo: 'Prefill tok/s', series: [] }] }),
        decode: Graficos.desenharPaineis(canvasDecode, { ...baseVazia, paineis: [{ titulo: 'Decode tok/s', series: [] }] }),
      };
      el('dados-vivo').innerHTML = '<tr><td colspan="3">No data.</td></tr>';
      return;
    }
    vazio.style.display = 'none';
    const n = vivo.pedidos.length;
    const subtitulo = el('vivo-subtitulo');
    if (vivo.modo === 'vivo') {
      subtitulo.textContent = `per second · ${vivo.multi ? `${n} of ${vivo.vagasTotal} slots busy` : `request ${encurtarIdPedido(vivo.pedidos[0].id)}`}`;
      subtitulo.title = vivo.multi ? '' : `request ${vivo.pedidos[0].id}`;
    } else if (vivo.modo === 'ultimo') {
      // `agora` vem do instantâneo, lido no pacote antes do retrato da vazão: o fim pode passar dele por frações de s.
      subtitulo.textContent = `last ${encurtarIdPedido(vivo.pedidos[0].id)} · ${formatarDuracao(Math.max(0, painel.agora - (vivo.pedidos[0].fim ?? vivo.fim)))} ago`;
      subtitulo.title = `last request ${vivo.pedidos[0].id}`;
    } else {
      subtitulo.textContent = `per second · 0 of ${vivo.vagasTotal} slots busy`;
      subtitulo.title = '';
    }
    const ref = vivo.modo === 'ultimo' ? (vivo.pedidos[0].fim ?? vivo.fim) : painel.agora;
    const prefillAgora = vivo.modo === 'vivo'
      ? valorRecente(vivo.prefillAtivo, ref, Infinity)
      : (vivo.modo === 'ultimo' ? valorRecente(vivo.pedidos[0].prefill, ref, Infinity) : null);
    const decodeAtual = vivo.modo === 'vivo'
      ? valorRecente(vivo.decodeAtivo, ref, 3)
      : (vivo.modo === 'ultimo' ? valorRecente(vivo.pedidos[0].decode, ref, Infinity) : null);
    const somar = (campoTokens) => (vivo.pedidos.length
      ? vivo.pedidos.reduce((s, p) => (s === null || p[campoTokens] === null ? null : s + p[campoTokens]), 0)
      : null);
    const mostrarTotalAgora = vivo.modo === 'vivo' && vivo.multi;
    const rotuloAgora = vivo.modo === 'ultimo' ? 'at end' : 'now';
    el('vivo-agora').innerHTML =
      `<span>${mostrarTotalAgora ? '<i class="marca-total"></i>' : '<i style="background: var(--serie-2)"></i>'}Prefill ${htmlNumero(prefillAgora, 0, FONTES.vazao_ao_vivo)} <small>tok/s ${rotuloAgora}${mostrarTotalAgora ? ', total' : ''}</small></span>` +
      `<span>${mostrarTotalAgora ? '<i class="marca-total"></i>' : '<i style="background: var(--serie-1)"></i>'}Decode ${htmlNumero(decodeAtual, 1, FONTES.vazao_ao_vivo)} <small>tok/s ${rotuloAgora}${mostrarTotalAgora ? ', total' : ''}</small></span>` +
      `<span class="tokens">${htmlNumero(somar('prefillTokens'), 0, FONTES.vazao_ao_vivo)} <small>prompt tokens computed</small> · ` +
      `${htmlNumero(somar('decodeTokens'), 0, FONTES.vazao_ao_vivo)} <small>generated</small></span>`;
    el('vivo-legenda').innerHTML = vivo.multi
      ? [...vivo.prefill.slice(1), vivo.prefill[0]].map((s) => (s.total
        ? `<span><i class="marca-total"></i>${escapar(s.rotulo)}</span>`
        : `<span class="${s.ativo ? '' : 'legenda-ociosa'}"><i style="background: ${escapar(s.cor)}"></i>${escapar(s.rotulo)}</span>`)).join('')
      : '<span><i style="background: var(--serie-2)"></i>Prefill</span><span><i style="background: var(--serie-1)"></i>Decode</span>';
    const base = { inicio: vivo.inicio, fim: vivo.fim, buracoS: Math.max(2.2, vivo.intervaloS * 2.2), destaqueT: painel.destaqueVivo };
    painel.geometriaVivo = {
      prefill: Graficos.desenharPaineis(canvasPrefill, { ...base, paineis: [{ titulo: 'Prefill tok/s', series: vivo.prefill }] }),
      decode: Graficos.desenharPaineis(canvasDecode, { ...base, paineis: [{ titulo: 'Decode tok/s', series: vivo.decode }] }),
    };
    if (el('dados-vivo').closest('details').open) renderizarDadosVivo();
  }

  /**
   * Preenche a tabela de dados do gráfico ao vivo (alternativa acessível ao gráfico).
   * @returns {void}
   * @llmdoc Uma linha por segundo da série principal (pedido único ou total do lote), sem coluna repetitiva de série,
   *         do mais novo ao mais antigo; só roda com o bloco aberto.
   */
  function renderizarDadosVivo() {
    const vivo = painel.vivo;
    if (!vivo) { el('dados-vivo').innerHTML = '<tr><td colspan="3">No data.</td></tr>'; return; }
    const prefill = new Map(Graficos.pontosNaJanela(vivo.prefillRef.pontos, vivo.inicio, vivo.fim).map((p) => [p.t, p.v]));
    const decode = new Map(Graficos.pontosNaJanela(vivo.decodeRef.pontos, vivo.inicio, vivo.fim).map((p) => [p.t, p.v]));
    const tempos = [...new Set([...prefill.keys(), ...decode.keys()])].sort((a, b) => b - a);
    const linhas = tempos.filter((t) => Number.isFinite(prefill.get(t)) || Number.isFinite(decode.get(t)));
    el('dados-vivo').innerHTML = linhas.map((t) => `<tr><td class="num">${formatarHora(t)}</td>` +
      `<td class="num">${formatar(prefill.get(t) ?? null, 0)}</td><td class="num">${formatar(decode.get(t) ?? null, 1)}</td></tr>`).join('') ||
      '<tr><td colspan="3">No data.</td></tr>';
  }

  /**
   * Mostra a dica do gráfico ao vivo no segundo mais próximo do mouse e sincroniza a linha guia nos dois gráficos.
   * @param {'prefill'|'decode'} lado Qual dos dois canvas recebeu o movimento do mouse.
   * @param {MouseEvent} evento Movimento do mouse sobre o canvas.
   * @returns {void}
   * @llmdoc Lista hora, prefill e decode no segundo apontado (no lote, total e cada vaga). Posiciona a dica dentro da
   *         moldura comum para não cortar nas bordas da coluna.
   */
  function mostrarDicaVivo(lado, evento) {
    const g = painel.geometriaVivo && painel.geometriaVivo[lado];
    const vivo = painel.vivo;
    const dica = el('dica-vivo');
    if (!g || !vivo) { dica.style.display = 'none'; return; }
    const canvas = evento.currentTarget;
    const caixa = canvas.getBoundingClientRect();
    const xMouse = evento.clientX - caixa.left;
    if (xMouse < g.area.esq || xMouse > g.area.dir) { esconderDicaVivo(); return; }
    const t = g.inicio + ((xMouse - g.area.esq) / (g.area.dir - g.area.esq)) * (g.fim - g.inicio);
    const perto = (pontos) => Graficos.pontosNaJanela(pontos, g.inicio, g.fim)
      .reduce((m, p) => (!m || Math.abs(p.t - t) < Math.abs(m.t - t) ? p : m), null);
    const tol = Math.max(0.6, (g.fim - g.inicio) / 60);
    const linhas = vivo.prefill.map((s, i) => {
      const pp = perto(s.pontos);
      const pd = perto(vivo.decode[i].pontos);
      const pf = pp && Math.abs(pp.t - t) <= tol ? pp.v : null;
      const dc = pd && Math.abs(pd.t - t) <= tol ? pd.v : null;
      return { s, pf, dc, tRef: (pp && Math.abs(pp.t - t) <= tol ? pp.t : null) ?? (pd && Math.abs(pd.t - t) <= tol ? pd.t : null) };
    });
    const tRef = linhas.map((l) => l.tRef).find((x) => x !== null);
    if (tRef === undefined) { esconderDicaVivo(); return; }
    painel.destaqueVivo = tRef;
    renderizarVivo();
    let htmlDica = `<div class="num" style="color: var(--texto-3)">${formatarHora(tRef)}</div>`;
    if (vivo.multi) {
      const linhaTotal = linhas.find((l) => l.s.total) || null;
      const linhasVagas = linhas.filter((l) => !l.s.total && (l.pf !== null || l.dc !== null));
      const LIMITE_VAGAS_DICA = 8;
      const vagasExibir = linhasVagas.length > LIMITE_VAGAS_DICA
        ? [...linhasVagas].sort((a, b) => ((b.dc ?? 0) + (b.pf ?? 0)) - ((a.dc ?? 0) + (a.pf ?? 0))).slice(0, LIMITE_VAGAS_DICA)
        : linhasVagas;
      const ocultas = Math.max(0, linhasVagas.length - vagasExibir.length);
      const exibidas = linhaTotal ? [linhaTotal, ...vagasExibir] : vagasExibir;
      htmlDica += exibidas
        .map((l) => `<div><span style="color: ${escapar(l.s.cor)}">●</span> ${escapar(l.s.rotulo)}: prefill ${htmlNumero(l.pf, 0, FONTES.vazao_ao_vivo)} · decode ${htmlNumero(l.dc, 1, FONTES.vazao_ao_vivo)}</div>`)
        .join('');
      if (ocultas > 0) {
        htmlDica += `<div style="color: var(--texto-3)">+${ocultas} more slots</div>`;
      }
    } else {
      htmlDica += `<div><span style="color: var(--serie-2)">●</span> Prefill ${htmlNumero(linhas[0].pf, 0, FONTES.vazao_ao_vivo)} tok/s</div>` +
        `<div><span style="color: var(--serie-1)">●</span> Decode ${htmlNumero(linhas[0].dc, 1, FONTES.vazao_ao_vivo)} tok/s</div>`;
    }
    dica.innerHTML = htmlDica;
    dica.style.display = 'block';
    const moldura = el('moldura-vivo').getBoundingClientRect();
    const xLocal = (caixa.left - moldura.left) + g.x(tRef);
    const yLocal = (caixa.top - moldura.top) + 8;
    const esquerda = xLocal + 12 + dica.offsetWidth <= moldura.width - 4
      ? xLocal + 12
      : Math.max(4, xLocal - dica.offsetWidth - 12);
    dica.style.left = `${esquerda}px`;
    dica.style.top = `${yLocal}px`;
  }

  /**
   * Esconde a dica do gráfico ao vivo e remove a linha de destaque.
   * @returns {void}
   * @llmdoc Saída do mouse do canvas.
   */
  function esconderDicaVivo() {
    el('dica-vivo').style.display = 'none';
    if (painel.destaqueVivo !== null) {
      painel.destaqueVivo = null;
      renderizarVivo();
    }
  }

  /* ---------------- Renderização ---------------- */

  /**
   * Seleciona a última inferência concluída com sucesso no histórico recebido.
   * @returns {Object|undefined} Linha mais recente com status de sucesso.
   * @llmdoc Uma tentativa com erro aparece separadamente; nunca empresta taxas à tentativa falha.
   */
  function ultimaConcluida() {
    return painel.requisicoes?.find((r) => numero(r.status) === 200 || r.status === 'ok');
  }

  /**
   * Lê um valor exclusivamente da última inferência concluída.
   * @param {string} nome Campo do registro de requisições.
   * @returns {number|null} Medição ou ausência; nunca recua para outra requisição.
   * @llmdoc O histórico prévio não contém todos os campos dos registros novos.
   */
  function daUltima(nome) {
    return numero(ultimaConcluida()?.[nome]);
  }

  /**
   * Preenche a última inferência, os pesos residentes e o cache de prefixo.
   * @returns {void}
   * @llmdoc Indicador sem valor registrado sai da faixa (em vez de "não registrado"). O cache vem de
   *         `estado().cache_prefixo` (ligado pelo perfil vigente: `modo`/`origem`) e o reaproveitamento do último
   *         pedido, da linha dele em `/api/requisicoes` (`reaproveitado` de `prompt`).
   */
  function renderizarResumo() {
    const r = ultimaConcluida();
    const h = instante(r?.hora);
    el('ultima-hora').textContent = painel.falhaRequisicoes ? 'history not updating' : r ? (h === null ? 'no time' : formatarHora(h)) : 'none yet';
    const tentativa = painel.requisicoes?.[0];
    const aviso = el('ultima-tentativa');
    aviso.hidden = !tentativa || tentativa === r;
    if (!aviso.hidden) {
      aviso.textContent = `Latest attempt ${tentativa.status === 499 ? 'was cancelled' : 'failed'}; showing the last successful one.`;
    }
    const dados = [['Decode', daUltima('tok_s'), 1, 'tok/s'], ['Prefill', daUltima('prefill_tok_s'), 0, 'tok/s'],
      ['TTFT (prefill)', daUltima('ttft_ms'), 0, 'ms'], ['Swap prep', daUltima('preparo_ms'), 0, 'ms'],
      ['TTFT (engine)', daUltima('ttft_com_preparo_ms'), 0, 'ms'], ['Output', daUltima('saida'), 0, 'tok']];
    const presentes = dados.filter(([, valor]) => valor !== null);
    el('resumo-requisicao').innerHTML = presentes.length
      ? presentes.map(([nome, valor, casas, unidade]) => `<div><span>${nome}</span><strong class="num">${formatar(valor, casas)}<small>${unidade}</small></strong></div>`).join('')
      : '<div class="vazio">No completed request yet.</div>';

    const est = painel.estadoMotor;
    const motor = est?.motor_real;
    let textoResidente;
    if (!motor) {
      textoResidente = est ? 'No resident (simulated engine)' : '—';
    } else if (motor.residente_pid === null || motor.residente_pid === undefined) {
      textoResidente = motor.contaminado === true
        ? 'Worker unavailable · held after failure'
        : 'Worker unavailable · PID pending';
    } else {
      const situacao = motor.contaminado === true
        ? 'held after failure'
        : motor.contaminado === false
          ? 'verified via channel'
          : 'channel not read yet';
      textoResidente = `PID ${motor.residente_pid} · ${situacao}`;
    }
    el('pesos-residentes').textContent = textoResidente;
    renderizarCache(est?.cache_prefixo, r);
  }

  /**
   * Preenche o cartão do cache de prefixo (KV).
   * @param {Object|undefined} cache `estado().cache_prefixo`.
   * @param {Object|undefined} r Última requisição concluída.
   * @returns {void}
   * @llmdoc Ligado: modo (Radix por vaga no lote, sessão no B1), reaproveitamento do último pedido, nós da árvore
   *         Radix, vagas com prefixo guardado e totais desde a carga. Desligado: "Off" com o motivo do servidor na dica.
   *         Sem o bloco no estado: "—" (motor que não publica o cache).
   */
  function renderizarCache(cache, r) {
    const etiqueta = el('cache-etiqueta');
    const principal = el('cache-prefixo');
    const detalhe = el('cache-detalhe');
    el('cartao-cache').title = cache?.origem ? `Enabled by ${cache.origem}` : cache?.motivo || '';
    if (!cache || typeof cache.disponivel !== 'boolean') {
      etiqueta.textContent = '—';
      etiqueta.dataset.nivel = '';
      principal.textContent = 'Not reported by the engine';
      detalhe.textContent = '';
      return;
    }
    etiqueta.textContent = cache.disponivel ? 'On' : 'Off';
    etiqueta.dataset.nivel = cache.disponivel ? 'ok' : '';
    if (!cache.disponivel) {
      principal.textContent = 'Off in the current profile';
      detalhe.textContent = 'Every request recomputes the full prompt.';
      return;
    }
    const prompt = numero(campo(r, ['prompt', 'tokens_prompt']));
    const reusado = numero(campo(r, ['reaproveitado', 'tokens_reaproveitados']));
    principal.innerHTML = r && prompt !== null && reusado !== null
      ? `Last request: <span class="num">${formatar(reusado, 0)}</span> of <span class="num">${formatar(prompt, 0)}</span> prompt tokens reused` +
        (prompt > 0 ? ` <small>(${formatar((reusado / prompt) * 100, 0)}%)</small>` : '')
      : 'Last request: —';
    const partes = [cache.modo === 'vaga' ? 'Radix tree, per slot' : cache.modo === 'sessao' ? 'Session prefix' : 'Prefix reuse'];
    const posicoes = Array.isArray(cache.posicoes_por_vaga) ? cache.posicoes_por_vaga.map(numero) : null;
    if (numero(cache.nos_radix) !== null) partes.push(`${formatar(numero(cache.nos_radix), 0)} Radix nodes`);
    if (posicoes) partes.push(`${posicoes.filter((p) => p > 0).length}/${posicoes.length} slots holding a prefix`);
    else if (numero(cache.posicao_guardada) !== null) partes.push(`${formatarTokens(numero(cache.posicao_guardada))} tokens stored`);
    if (numero(cache.reaproveitamentos) !== null) {
      partes.push(`${formatar(numero(cache.reaproveitamentos), 0)} hits · ${formatarTokens(numero(cache.tokens_reaproveitados))} tokens since load`);
    }
    detalhe.textContent = partes.join(' · ');
  }

  /**
   * Extrai o identificador canônico e o nome de exibição do modelo vivo a partir do estado do motor ou do catálogo.
   * @param {Object|null} est Objeto de estado recebido do SSE.
   * @param {Object|null} catalogo Catálogo retornado por `GET /api/modelos`.
   * @returns {{id: string, nome: string}} Par `{ id, nome }` ou strings vazias quando ausente.
   * @llmdoc Prioriza `est.modelo_ativo.id` / `est.modelo` (verdade em tempo real) e cai em `catalogo.modelo_ativo`.
   */
  function obterModeloVivoPainel(est, catalogo) {
    const ativo = est && est.modelo_ativo && typeof est.modelo_ativo === 'object' ? est.modelo_ativo : null;
    const idBruto = (ativo && ativo.id) || (est && (est.modelo || est.modelo_nome)) ||
      (catalogo && catalogo.modelo_ativo) || '';
    const id = String(idBruto).toLowerCase() === 'redline' ? '' : String(idBruto || '');
    const nomeBruto = (est && est.modelo_nome) || (ativo && ativo.nome) || id;
    const nome = String(nomeBruto).toLowerCase() === 'redline' ? id : String(nomeBruto || '');
    return { id, nome };
  }

  /**
   * Verifica se o motor ou a conexão impedem iniciar uma troca de modelo ou de perfil no momento.
   * @param {Object|null} est Estado vivo do motor recebido via SSE.
   * @returns {boolean} `true` quando os seletores devem permanecer travados.
   * @llmdoc Mantém os seletores liberados em `ocioso` e também em `erro` sem pedidos ativos (caminho de recuperação do
   *         motor), mas trava se o SSE estiver desconectado, houver pedidos em curso/fila, partida ou troca rodando.
   */
  function motorOcupadoParaTroca(est) {
    if (!est || conexao.estado !== 'vivo') return true;
    if (est.estado !== 'ocioso' && est.estado !== 'erro') return true;
    if (Number(est.em_curso) > 0 || Number(est.fila) > 0) return true;
    if (est.troca_modelo && est.troca_modelo.em_andamento) return true;
    if (est.partida_motor && est.partida_motor.fase === 'starting') return true;
    return false;
  }

  /**
   * Atualiza os seletores customizados de modelo (`#topo-modelo`) e de perfil (`#topo-perfil`) no cabeçalho do painel.
   * @returns {void}
   * @llmdoc Quando desconectado do SSE, mostra estado offline e trava ambos. Com catálogo carregado, lista todos os
   *         modelos em `#topo-modelo` e agrupa os perfis por modelo (`<modelo>|<perfil>`) em `#topo-perfil`, permitindo
   *         trocar modelo, perfil ou ambos num passo só.
   */
  function renderizarSeletoresTopo() {
    const selModelo = painel.seletorModelo;
    const selPerfil = painel.seletorPerfil;
    if (!selModelo || !selPerfil) return;

    const est = painel.estadoMotor;
    const catalogo = painel.catalogoModelos;
    const online = conexao.estado === 'vivo' || Boolean(window.REDLINE_EXP_EXEMPLO);
    const modelos = catalogo && Array.isArray(catalogo.modelos) ? catalogo.modelos : [];
    const { id: idVivo, nome: nomeVivo } = obterModeloVivoPainel(est, catalogo);
    const troca = (est && est.troca_modelo && est.troca_modelo.em_andamento ? est.troca_modelo : null) ||
      (catalogo && catalogo.troca && catalogo.troca.em_andamento ? catalogo.troca : null);
    const trocando = Boolean(troca);
    const ocupado = motorOcupadoParaTroca(est);
    const podeTrocarBase = !window.REDLINE_EXP_EXEMPLO && online && Boolean(catalogo && catalogo.troca_habilitada) && !ocupado;

    /* ---- Seletor de Modelo ---- */
    let destinosModelo = 0;
    const opcoesModelo = modelos.map((item) => {
      const dims = [];
      if (item.camadas) dims.push(`${item.camadas}L`);
      if (item.especialistas) dims.push(`${item.especialistas}E${item.top_k ? ` top-${item.top_k}` : ''}`);
      if (item.precisao) dims.push(item.precisao);
      const desligada = item.disponivel === false && item.id !== idVivo;
      if (!desligada && item.id !== idVivo) destinosModelo += 1;
      return {
        valor: item.id,
        texto: item.nome + (item.disponivel === false ? ' (unavailable)' : ''),
        detalhe: dims.join(' · '),
        dica: item.descricao || '',
        desligada,
      };
    });
    if (idVivo && !opcoesModelo.some((o) => o.valor === idVivo)) {
      opcoesModelo.unshift({ valor: idVivo, texto: nomeVivo || idVivo, detalhe: '', dica: '', desligada: false });
    }
    if (!opcoesModelo.length) {
      opcoesModelo.push({ valor: '', texto: online ? (nomeVivo || '—') : 'Offline', detalhe: '', dica: '', desligada: false });
    }
    selModelo.definirOpcoes(opcoesModelo);
    const modeloExibido = trocando && troca.modelo ? troca.modelo : idVivo;
    selModelo.definirValor(
      online ? modeloExibido : '',
      online ? (modeloExibido || nomeVivo || '—') : 'Offline'
    );
    const modeloCatAtivo = modelos.find((m) => m.id === idVivo) || modelos.find((m) => m.ativo) || null;
    const dicaModelo = !online
      ? 'Disconnected from the engine stream'
      : modeloCatAtivo && modeloCatAtivo.descricao
        ? `Active model: ${nomeVivo || idVivo}\n${modeloCatAtivo.descricao}`
        : idVivo
          ? `Active model: ${nomeVivo || idVivo}`
          : 'Active model not reported by the engine';
    selModelo.definirEstadoVisual({
      trocando,
      ponto: !online || (est && est.estado === 'erro') ? 'erro' : 'padrao',
      titulo: dicaModelo,
    });
    selModelo.definirDesabilitado(!podeTrocarBase || destinosModelo < 1);

    /* ---- Seletor de Perfil (agrupado por modelo) ---- */
    const vivo = (est && est.perfil_ativo) || (catalogo && catalogo.perfil_ativo) || null;
    const rotuloVivo = (vivo && (vivo.rotulo || vivo.id)) || '';
    const catalogado = !vivo || !vivo.id || vivo.catalogado !== false;
    const idModeloBase = idVivo || (modeloCatAtivo ? modeloCatAtivo.id : '');
    const valorVivo = idModeloBase && vivo && vivo.id ? `${idModeloBase}${SEPARADOR_MODELO_PERFIL}${vivo.id}` : '';
    let destinosPerfil = 0;

    const gruposPerfil = modelos.map((m) => {
      const ehModeloVivo = m.id === idModeloBase || (!idModeloBase && m.ativo);
      const perfis = Array.isArray(m.perfis) ? m.perfis : [];
      const opcoes = perfis.map((p) => {
        const valor = `${m.id}${SEPARADOR_MODELO_PERFIL}${p.id}`;
        const desligada = (!p.trocavel || (m.disponivel === false && !ehModeloVivo)) && valor !== valorVivo;
        if (!desligada && valor !== valorVivo) destinosPerfil += 1;
        return {
          valor,
          texto: (p.rotulo || p.id) + (p.trocavel ? '' : p.em_prova ? ' (in validation)' : ' (not switchable)'),
          detalhe: p.producao || '',
          dica: `${m.id} · production ${p.producao} · ${p.vagas} concurrent requests, ${formatar(p.contexto, 0)} tokens each`,
          desligada,
        };
      });
      if (ehModeloVivo && valorVivo && !opcoes.some((o) => o.valor === valorVivo)) {
        opcoes.push({
          valor: valorVivo,
          texto: rotuloVivo + (catalogado ? '' : ' (not in catalog)'),
          detalhe: vivo && vivo.producao ? vivo.producao : '',
          dica: '',
          desligada: false,
        });
      }
      return { rotulo: m.nome + (ehModeloVivo ? ' (active)' : ''), opcoes };
    }).filter((g) => g.opcoes.length > 0);

    if (!gruposPerfil.length) {
      gruposPerfil.push({
        rotulo: '',
        opcoes: [{
          valor: valorVivo,
          texto: online ? (rotuloVivo || '—') : 'Offline',
          detalhe: '',
          dica: '',
          desligada: false,
        }],
      });
    }
    selPerfil.definirOpcoes(gruposPerfil);
    const perfilExibido = trocando && troca.modelo && troca.perfil
      ? `${troca.modelo}${SEPARADOR_MODELO_PERFIL}${troca.perfil}`
      : valorVivo;
    selPerfil.definirValor(
      online ? perfilExibido : '',
      online ? (rotuloVivo || '—') : 'Offline'
    );
    const dicaPerfil = !online
      ? 'Disconnected from the engine stream'
      : rotuloVivo
        ? `Active profile: ${rotuloVivo} per slot${catalogado ? '' : ' (not declared by any production of this model)'}` +
          (destinosPerfil ? '\nSelect a profile of this model or of another model to switch.' : '\nNo other switchable profile is registered.')
        : 'Active profile not reported by the engine. Source: perfil_ativo of the state';
    selPerfil.definirEstadoVisual({
      catalogado: !online || catalogado,
      trocando,
      titulo: dicaPerfil,
    });
    selPerfil.definirDesabilitado(!podeTrocarBase || destinosPerfil < 1);
  }

  /**
   * Lê `GET /api/modelos` para popular os seletores de modelo e perfil do topo.
   * @returns {Promise<void>}
   * @llmdoc Falha mantém o último catálogo (o servidor pode estar reiniciando numa troca); sem dados de exemplo.
   */
  async function carregarCatalogoModelos() {
    if (window.REDLINE_EXP_EXEMPLO) return;
    try {
      painel.catalogoModelos = await buscarJSON('/api/modelos');
    } catch (erro) {
      console.error('Falha ao ler /api/modelos', erro);
    }
    renderizarSeletoresTopo();
    if (painel.catalogoModelos && painel.catalogoModelos.troca && painel.catalogoModelos.troca.em_andamento) {
      const promessa = window.ModalREDLINE.acompanharTroca(painel.catalogoModelos.troca);
      if (promessa) promessa.then(carregarCatalogoModelos);
    }
  }

  /**
   * Pede a troca de modelo e/ou de perfil pelo modal comum (`ModalREDLINE.trocarModelo`), que confirma origem, destino
   * e produção, envia `POST /api/modelo/trocar` e acompanha o progresso até a conclusão.
   * @param {string} modeloDestino ID canônico do modelo escolhido (ex.: `Qwen4-35B-A3B`).
   * @param {string|null} [perfilDestino=null] ID do perfil escolhido (ex.: `8x262144`), ou `null` para o padrão do modelo.
   * @returns {Promise<void>}
   * @llmdoc A troca no painel usa exatamente o mesmo endpoint e modal do `/chat`. Ao fechar o modal, recarrega o
   *         catálogo e ressincroniza os seletores com a verdade do servidor.
   */
  async function solicitarTrocaPainel(modeloDestino, perfilDestino = null) {
    const est = painel.estadoMotor;
    const catalogo = painel.catalogoModelos;
    const { id: modeloOrigem } = obterModeloVivoPainel(est, catalogo);
    const vivo = (est && est.perfil_ativo) || (catalogo && catalogo.perfil_ativo) || null;
    const perfil = perfilDestino || null;
    const mesmoModelo = Boolean(modeloOrigem && modeloDestino === modeloOrigem);
    const mesmoPerfil = !perfil || Boolean(vivo && vivo.id === perfil);
    if (!modeloDestino || (mesmoModelo && mesmoPerfil) || window.REDLINE_EXP_EXEMPLO ||
        motorOcupadoParaTroca(est) || window.ModalREDLINE.aberto()) {
      renderizarSeletoresTopo();
      return;
    }
    const modelos = catalogo && Array.isArray(catalogo.modelos) ? catalogo.modelos : [];
    const modeloCat = modelos.find((m) => m.id === modeloDestino) || null;
    const perfisDestino = modeloCat && Array.isArray(modeloCat.perfis) ? modeloCat.perfis : [];
    const perfilObj = perfil
      ? perfisDestino.find((p) => p.id === perfil) || null
      : perfisDestino.find((p) => p.padrao) || null;
    await window.ModalREDLINE.trocarModelo({
      titulo: mesmoModelo ? 'Switch profile' : 'Switch model',
      origem: {
        modelo: modeloOrigem || null,
        perfilRotulo: vivo ? (vivo.rotulo || vivo.id || null) : null,
        producao: vivo ? vivo.producao : null,
      },
      destino: {
        modelo: modeloDestino,
        perfil,
        perfilRotulo: perfilObj ? perfilObj.rotulo : perfil,
        producao: perfilObj ? perfilObj.producao : null,
      },
    });
    await carregarCatalogoModelos();
    renderizarSeletoresTopo();
  }

  /**
   * Abre o progresso no modal comum quando o estado traz uma troca em andamento que esta página não pediu.
   * @returns {void}
   * @llmdoc Chamado a cada pacote do SSE; `ModalREDLINE.acompanharTroca` não abre com outro modal aberto (a troca que
   *         esta página pediu já está no modal dela) nem duas vezes a mesma troca. Sem efeito com dados de exemplo.
   */
  function acompanharTrocaEmCurso() {
    const est = painel.estadoMotor;
    if (window.REDLINE_EXP_EXEMPLO || !est || !est.troca_modelo) return;
    const promessa = window.ModalREDLINE.acompanharTroca(est.troca_modelo);
    if (promessa) promessa.then(carregarCatalogoModelos);
  }

  /**
   * Atualiza topo: modelo, perfil de vagas, modo dos pesos, estado, tok/s e tempo no ar.
   * @returns {void}
   * @llmdoc O decode do topo é o do gráfico ao vivo (`vazao_ao_vivo`), medido nos últimos 3 s. O modo dos pesos vem de
   *         `gdn_mxfp4_modo` do estado (MODOS_PESOS); sem o campo, fica "—".
   */
  function renderizarTopo() {
    const est = painel.estadoMotor;
    renderizarSeletoresTopo();
    const modoPesos = el('topo-modo-pesos');
    const codigo = est ? est.gdn_mxfp4_modo : undefined;
    const modo = Number.isInteger(codigo) ? (MODOS_PESOS[codigo] || ['Unknown', `Unknown weights mode ${codigo}`]) : null;
    modoPesos.textContent = modo ? modo[0] : '—';
    modoPesos.title = modo ? modo[1] : 'No data. Source: gdn_mxfp4_modo of the state';
    modoPesos.style.color = Number.isInteger(codigo) && codigo !== 0 ? 'var(--destaque)' : '';
    const nomeEstado = est && est.estado;
    const topoEstado = el('topo-estado');
    const troca = est && est.troca_modelo && est.troca_modelo.em_andamento ? est.troca_modelo : null;
    const partida = est && est.partida_motor ? est.partida_motor : null;
    topoEstado.textContent = troca ? `Switching to ${troca.modelo || troca.producao}${troca.perfil_rotulo ? ` · ${troca.perfil_rotulo}` : ''}`
      : partida && partida.fase === 'starting' ? 'Engine starting'
        : nomeEstado ? (ROTULOS_ESTADO[nomeEstado] || nomeEstado) : '—';
    topoEstado.style.color = nomeEstado === 'erro' ? 'var(--perigo)' : nomeEstado === 'gerando' ? 'var(--destaque)' : nomeEstado === 'lendo' ? 'var(--serie-2)' : '';
    definirNumero(el('topo-tok'), decodeAgora(), 1, FONTES.vazao_ao_vivo);
    const noAr = painel.noAr ? painel.noAr.segundos + (Date.now() / 1000 - painel.noAr.recebidoEm) : null;
    el('topo-no-ar').textContent = formatarDuracao(noAr);
    el('topo-no-ar').classList.toggle('ausente', noAr === null);
    el('topo-no-ar').title = noAr === null ? 'No data. Source: core, tempo_no_ar_s or iniciado_em of the state' : '';
  }

  /**
   * Atualiza as pílulas de estado, a barra de progresso e a legenda.
   * @returns {void}
   * @llmdoc Prefill usa o progresso do prompt; decode usa o progresso de tokens quando o motor o informa, senão a barra
   *         fica indeterminada. No lote com mais de uma vaga ocupada, a legenda resume as vagas por fase.
   */
  function renderizarEstadoModelo() {
    const est = painel.estadoMotor || {};
    const nome = est.estado;
    const fila = profundidadeFila();
    document.querySelectorAll('#pilulas .pilula').forEach((p) => {
      const alvo = p.dataset.estado;
      p.classList.toggle('ativa', alvo === nome || (alvo === 'fila' && fila > 0));
    });
    el('pilula-fila').textContent = fila > 0 ? `· ${fila}` : '';
    const req = est.requisicao_atual || null;
    const sequencias = Array.isArray(est.sequencias) ? est.sequencias : [];
    const progresso = req ? numero(req.progresso) : null;
    const tokens = req ? numero(nome === 'gerando' ? req.tokens_saida : req.tokens) : null;
    const barra = el('progresso-barra');
    const caixa = el('progresso');
    const ativoProgresso = ['lendo', 'gerando', 'fila'].includes(nome);
    let legenda;
    // Mantém o trilho sempre reservado no grid para evitar salto vertical (flicker) ao alternar Idle <-> Prefill/Decode.
    caixa.hidden = false;
    caixa.dataset.ativo = ativoProgresso ? 'sim' : 'nao';
    caixa.dataset.indeterminado = 'nao';
    if ((nome === 'lendo' || nome === 'gerando') && sequencias.length > 1) {
      const lendo = sequencias.filter((s) => s.estado === 'entrando' || s.estado === 'lendo').length;
      caixa.dataset.indeterminado = 'sim';
      barra.style.width = '0';
      legenda = `${sequencias.length} of ${numero(est.vagas) ?? '—'} slots busy · ${lendo} prefill · ${sequencias.length - lendo} decode`;
    } else if (nome === 'lendo' || nome === 'gerando') {
      const taxa = nome === 'gerando' ? decodeAgora() : null;
      if (progresso === null) caixa.dataset.indeterminado = 'sim';
      barra.style.width = `${Math.round(Math.max(0, Math.min(1, progresso ?? 0)) * 100)}%`;
      legenda = (nome === 'lendo' ? 'Prefill' : 'Decode') +
        (tokens !== null ? ` · ${formatar(tokens, 0)} ${nome === 'lendo' ? 'prompt tokens' : 'tokens generated'}` : '') +
        (taxa !== null ? ` · ${formatar(taxa, 1)} tok/s` : '') +
        (progresso !== null ? ` · <span class="num">${formatar(progresso * 100, 0)}%</span>` : '');
    } else if (nome === 'fila') {
      barra.style.width = '0';
      legenda = est.motor_real?.sessao === 'preparando' ? 'Preparing the engine swap · weights already resident'
        : `Queued · ${htmlNumero(fila, 0, FONTES.fila)} waiting`;
    } else if (nome === 'erro') {
      barra.style.width = '0';
      legenda = `<span style="color: var(--perigo)">${escapar(est.motor_real?.ultimo_erro?.split('\n')[0].slice(0, 180) || est.mensagem || est.erro || 'Engine error')}</span>`;
    } else if (nome === 'ocioso') {
      barra.style.width = '0';
      legenda = `Ready${numero(est.vagas) > 1 ? ` · ${est.vagas} slots` : ''}`;
    } else {
      barra.style.width = '0';
      legenda = '<span class="ausente" title="No data. Source: estado() in the /api/metricas SSE">no engine state</span>';
    }
    const legendaEl = el('progresso-legenda');
    legendaEl.innerHTML = legenda;
    legendaEl.title = legendaEl.textContent || '';
    renderizarGradeVagas(est, sequencias);
  }

  /**
   * Renderiza a faixa fixa com todas as vagas do motor (`Slot 1..Slot N`), mantendo-as sempre visíveis.
   * @param {Object} est Estado atual do motor vindo de `/api/metricas`.
   * @param {Array<Object>} sequencias Requisições ativas por vaga em `est.sequencias`.
   * @returns {void}
   * @llmdoc Mostra continuamente todas as vagas configuradas (`est.vagas`, ex. 8 slots) com cor fixa (`corVaga`),
   *         estado vivo (`Prefill` / `Decode` / `Busy` / `Idle`), taxa atual da vaga ou tokens de KV residentes em
   *         `cache_prefixo.posicoes_por_vaga`. Sem conexão SSE viva (`conexao.estado !== 'vivo'`), nunca exibe taxas
   *         ou fases antigas do último pacote como atuais (marca `Offline` / `disconnected`). Limpa `innerHTML` ao
   *         ocultar para `vagas <= 1` (A1/A2/A5/A6/A9).
   */
  function renderizarGradeVagas(est, sequencias) {
    const grade = document.getElementById('grade-vagas');
    if (!grade) return;
    const nVagas = Math.max(0, Math.floor(numero(est.vagas) ?? 0));
    if (nVagas <= 1) {
      grade.hidden = true;
      grade.innerHTML = '';
      return;
    }
    grade.hidden = false;
    const conectado = conexao.estado === 'vivo';
    const porVaga = new Map();
    const vivoPorVaga = new Map();
    if (conectado) {
      for (const s of sequencias) {
        const idx = numero(s && s.vaga);
        if (Number.isInteger(idx) && idx >= 0 && idx < nVagas) porVaga.set(idx, s);
      }
      const pedidosVivos = Array.isArray(painel.vazao?.pedidos) ? painel.vazao.pedidos.map(normalizarPedidoVivo) : [];
      for (const p of pedidosVivos) {
        if (p.ativo && Number.isInteger(p.vaga) && p.vaga >= 0 && p.vaga < nVagas) vivoPorVaga.set(p.vaga, p);
      }
    }
    const posCache = conectado
      ? (Array.isArray(est.cache_prefixo?.posicoes_por_vaga)
        ? est.cache_prefixo.posicoes_por_vaga
        : (Array.isArray(est.modelo_ativo?.cache_radix?.posicoes_por_vaga) ? est.modelo_ativo.cache_radix.posicoes_por_vaga : []))
      : [];
    const itens = [];
    for (let i = 0; i < nVagas; i += 1) {
      const seq = porVaga.get(i) || null;
      const pv = vivoPorVaga.get(i) || null;
      const corCss = corVaga(i);
      const kvPos = numero(posCache[i]);
      let fase = 'ocioso';
      let rotuloFase = conectado ? 'Idle' : 'Offline';
      let detalhe = conectado
        ? (kvPos !== null && kvPos > 0 ? `${formatarTokens(kvPos)} KV cached` : 'empty')
        : 'disconnected';
      if (conectado && (seq || pv)) {
        const estSeq = seq?.estado || pv?.fase || '';
        const ehPrefill = estSeq === 'entrando' || estSeq === 'lendo' || estSeq === 'prefill';
        const ehDecode = estSeq === 'gerando' || estSeq === 'concluindo' || estSeq === 'decode';
        if (ehPrefill) {
          fase = 'lendo';
          rotuloFase = 'Prefill';
        } else if (ehDecode) {
          fase = 'gerando';
          rotuloFase = 'Decode';
        } else {
          fase = 'preparando';
          rotuloFase = 'Busy';
        }
        const taxaDec = pv ? valorRecente(pv.decode, painel.agora, 3) : null;
        const taxaPre = pv ? valorRecente(pv.prefill, painel.agora, 3) : null;
        const tokSaida = numero(seq?.tokens_saida) ?? pv?.decodeTokens;
        const tokPrompt = numero(seq?.tokens) ?? pv?.prefillTokens;
        const partes = [];
        if (ehPrefill) {
          if (taxaPre !== null) partes.push(`${formatar(taxaPre, 0)} tok/s`);
          if (tokPrompt !== null && tokPrompt > 0) partes.push(`${formatarTokens(tokPrompt)} prompt`);
        } else if (ehDecode) {
          if (taxaDec !== null) partes.push(`${formatar(taxaDec, 1)} tok/s`);
          if (tokSaida !== null && tokSaida > 0) partes.push(`${formatar(tokSaida, 0)} out`);
          else if (tokPrompt !== null && tokPrompt > 0) partes.push(`${formatarTokens(tokPrompt)} prompt`);
        } else {
          if (tokPrompt !== null && tokPrompt > 0) partes.push(`${formatarTokens(tokPrompt)} prompt`);
        }
        detalhe = partes.length
          ? partes.join(' · ')
          : (kvPos !== null && kvPos > 0 ? `${formatarTokens(kvPos)} KV cached` : 'active');
      }
      itens.push(
        `<div class="vaga-item" data-vaga="${i}" data-fase="${fase}" style="--vaga-cor: ${escapar(corCss)}">` +
          `<span class="vaga-ponto" aria-hidden="true"></span>` +
          `<span class="vaga-nome">Slot ${i + 1}</span>` +
          `<span class="vaga-fase">${rotuloFase}</span>` +
          `<span class="vaga-detalhe num" title="${escapar(detalhe)}">${escapar(detalhe)}</span>` +
        '</div>'
      );
    }
    grade.innerHTML = itens.join('');
  }

  /**
   * Atualiza valor, secundária e sparkline de cada cartão de hardware; esconde os cartões sem amostra.
   * @returns {void}
   * @llmdoc Cartão sem amostra recente sai da grade; o título da seção lista os escondidos, com o motivo do coletor
   *         (`fontes_sistema[].motivo`) na dica. Memória da GPU exige os dois contadores.
   */
  function renderizarCartoes() {
    const escondidos = [];
    for (const c of CARTOES) {
      const cartao = el(`cartao-${c.id}`);
      const valorEl = cartao.querySelector('[data-papel="valor"]');
      const secundaria = cartao.querySelector('[data-papel="secundaria"]');
      const principal = c.tipo === 'memoria' ? 'gpu_mem_dedicada_gb' : c.principal;
      const disponivel = c.tipo === 'memoria'
        ? Number.isFinite(ultimo(principal)) && Number.isFinite(ultimo('gpu_mem_compartilhada_gb'))
        : Number.isFinite(ultimo(principal));
      cartao.hidden = !disponivel;
      if (!disponivel) {
        const faltante = c.tipo === 'memoria' && Number.isFinite(ultimo(principal)) ? 'gpu_mem_compartilhada_gb' : principal;
        escondidos.push({ titulo: c.titulo, motivo: painel.fontesSistema[faltante]?.motivo || 'no recent sample' });
        continue;
      }
      if (c.tipo === 'memoria') {
        const dedicada = ultimo('gpu_mem_dedicada_gb');
        const compartilhada = ultimo('gpu_mem_compartilhada_gb');
        definirNumero(valorEl, dedicada + compartilhada, 1, `${FONTES.gpu_mem_dedicada_gb}; ${FONTES.gpu_mem_compartilhada_gb}`);
        secundaria.innerHTML = `ded ${htmlNumero(dedicada, 1, FONTES.gpu_mem_dedicada_gb)} · sh ${htmlNumero(compartilhada, 1, FONTES.gpu_mem_compartilhada_gb)}`;
      } else {
        const v = ultimo(c.principal);
        definirNumero(valorEl, v, c.casas, FONTES[c.principal]);
        secundaria.innerHTML = (c.secundarias || []).map((s) =>
          `${escapar(s.rotulo)} ${htmlNumero(ultimo(s.nome), s.casas, FONTES[s.nome])}${s.rotulo === 'of' ? '' : ` ${escapar(s.unidade)}`}`).join(' · ');
      }
      Graficos.desenharSparkline(cartao.querySelector('[data-papel="spark"]'), c.series.map((s) => ({
        pontos: serie(s.nome), cor: Graficos.cor(s.cor), preencher: s.preencher,
      })), {
        agora: painel.agora, janelaS: JANELA_SPARK_S, min: c.min, max: c.max, maxFixo: c.maxFixo,
      });
    }
    const nota = el('hardware-ocultos');
    if (conexao.estado !== 'vivo') {
      nota.textContent = 'telemetry disconnected';
      nota.title = '';
    } else {
      nota.textContent = escondidos.length ? `hidden, no data: ${escondidos.map((e) => e.titulo).join(', ')}` : '';
      nota.title = escondidos.map((e) => `${e.titulo}: ${e.motivo}`).join('\n');
    }
  }

  /**
   * Atualiza os valores dos grupos do modo avançado.
   * @returns {void}
   * @llmdoc Só roda no modo avançado (no básico os grupos estão escondidos).
   */
  function renderizarGrupos() {
    GRUPOS.forEach((g, gi) => g.linhas.forEach((l, li) => {
      definirNumero(el(`grupo-${gi}-${li}`), l.obter(), l.casas, l.fonte);
      el(`grupo-${gi}-${li}-u`).textContent = typeof l.unidade === 'function' ? l.unidade() : l.unidade;
    }));
  }

  /**
   * Desenha o arco de ocupação do contexto e o texto "usado de máximo".
   * @returns {void}
   * @llmdoc Usa `estado().contexto_usado` e `contexto_max`; sem eles mostra "—" e o trilho vazio.
   */
  function renderizarContexto() {
    const est = painel.estadoMotor || {};
    const usado = numero(est.contexto_usado) ?? ultimo('contexto_usado');
    const maximo = numero(est.contexto_max);
    const fracao = usado !== null && maximo ? usado / maximo : null;
    Graficos.desenharArco(el('arco-contexto'), fracao);
    definirNumero(el('contexto-pct'), fracao === null ? null : fracao * 100, 1, 'engine: estado().contexto_usado and contexto_max');
    el('contexto-detalhe').innerHTML = `${htmlNumero(usado, 0, FONTES.contexto_usado)} of ${htmlNumero(maximo, 0, 'engine: estado().contexto_max')}`;
  }

  /**
   * Desenha o gráfico de vazão das requisições finalizadas na janela escolhida.
   * @returns {void}
   * @llmdoc Dois painéis no mesmo eixo de tempo, cada um com a sua escala: prefill em cima e decode embaixo (a mesma
   *         ordem do gráfico ao vivo); buraco maior que 2,5 baldes vira lacuna. Guarda a geometria para a dica do mouse.
   */
  function renderizarVazao() {
    const vazio = el('vazio-vazao');
    const h = painel.historico;
    const canvas = el('grafico-vazao');
    const paineis = (prefill, decode) => [
      { titulo: 'Prefill tok/s', series: [{ pontos: prefill, cor: Graficos.cor('--serie-2'), preencher: true }] },
      { titulo: 'Decode tok/s', series: [{ pontos: decode, cor: Graficos.cor('--serie-1'), preencher: true }] },
    ];
    if (!h) {
      vazio.style.display = 'grid';
      vazio.textContent = painel.falhaHistorico ? `Failed to read /api/historico: ${painel.falhaHistorico}` : 'Loading history…';
      Graficos.desenharPaineis(canvas, {
        inicio: painel.agora - DURACAO_JANELA_S[painel.janela], fim: painel.agora,
        buracoS: BALDE_HISTORICO_S[painel.janela] * 2.5, paineis: paineis([], []),
      });
      painel.geometriaVazao = null;
      return;
    }
    const decode = h.series.decode_tok_s || [];
    const prefill = h.series.prefill_tok_s || [];
    const temDado = decode.some((p) => Number.isFinite(p.v)) || prefill.some((p) => Number.isFinite(p.v));
    vazio.style.display = temDado ? 'none' : 'grid';
    vazio.textContent = painel.falhaHistorico ? `Failed to read /api/historico: ${painel.falhaHistorico}` : 'No decode or prefill history in this window.';
    painel.geometriaVazao = Graficos.desenharPaineis(canvas, {
      inicio: h.inicio, fim: h.fim, buracoS: h.baldeS * 2.5, destaqueT: painel.destaqueVazao,
      paineis: paineis(prefill, decode),
    });
  }

  /**
   * Preenche a alternativa tabular do histórico com os mesmos baldes do gráfico.
   * @returns {void}
   * @llmdoc Ausências de séries no balde continuam vazias; o horário corresponde ao início do intervalo.
   */
  function renderizarDadosVazao() {
    const series = painel.historico?.series || {};
    const decode = new Map((series.decode_tok_s || []).map(({ t, v }) => [t, v]));
    const prefill = new Map((series.prefill_tok_s || []).map(({ t, v }) => [t, v]));
    const tempos = [...new Set([...decode.keys(), ...prefill.keys()])].sort((a, b) => b - a);
    el('dados-vazao').innerHTML = tempos.map((t) => `<tr><td>${new Date(t * 1000).toLocaleString(IDIOMA, { hour12: false })}</td>` +
      `<td>${formatar(decode.get(t), 1)}</td><td>${formatar(prefill.get(t), 1)}</td></tr>`).join('') ||
      '<tr><td colspan="3">No data in this window.</td></tr>';
  }

  /**
   * Preenche a tabela de requisições recentes.
   * @returns {void}
   * @llmdoc Colunas: hora, status, prompt, reaproveitado, saída, prefill tok/s, decode tok/s, TTFT, MTP e duração. O
   *         reaproveitado é o da linha (base efetiva do cache de prefixo), também no motor real. O prefill tok/s é o
   *         `prefill_tok_s` que o motor mediu no `fim` (só os tokens calculados, sem os reaproveitados); sem ele a
   *         célula fica "—" com a fonte, sem derivar de TTFT.
   */
  function renderizarRequisicoes() {
    const corpo = el('tabela-requisicoes');
    const lista = painel.requisicoes;
    el('requisicoes-contagem').textContent = lista ? String(lista.length) : '—';
    if (!lista) {
      corpo.innerHTML = `<tr><td colspan="10" class="tabela-vazia">${painel.falhaRequisicoes ? `Failed to read /api/requisicoes: ${escapar(painel.falhaRequisicoes)}` : 'Waiting for /api/requisicoes…'}</td></tr>`;
      return;
    }
    if (!lista.length) {
      corpo.innerHTML = '<tr><td colspan="10" class="tabela-vazia">No requests recorded yet.</td></tr>';
    } else {
      const fonte = 'registry: registrar_requisicao()';
      corpo.innerHTML = lista.map((r) => {
        const t = instante(campo(r, ['hora', 'instante']));
        const status = campo(r, ['status']);
        const classeStatus = status === 'ok' || status === 200 || status === '200' ? 'ok' : (status === 'erro' || Number(status) >= 400 ? 'erro' : 'outro');
        const mtp = emPercentual(numero(campo(r, ['mtp_aceitacao', 'mtp'])));
        const duracao = numero(campo(r, ['duracao_ms']));
        const ttft = numero(campo(r, ['ttft_ms']));
        return `<tr>
          <td class="num">${t === null ? '—' : formatarHora(t)}</td>
          <td><span class="status ${classeStatus}">${escapar(status ?? '—')}</span></td>
          <td>${htmlNumero(numero(campo(r, ['prompt', 'tokens_prompt'])), 0, fonte)}</td>
          <td>${htmlNumero(numero(campo(r, ['reaproveitado', 'tokens_reaproveitados'])), 0, fonte)}</td>
          <td>${htmlNumero(numero(campo(r, ['saida', 'tokens_saida'])), 0, fonte)}</td>
          <td>${htmlNumero(numero(campo(r, ['prefill_tok_s'])), 0, FONTES.prefill_tok_s_requisicao)}</td>
          <td>${htmlNumero(numero(campo(r, ['tok_s', 'decode_tok_s'])), 1, fonte)}</td>
          <td>${htmlNumero(ttft, 0, fonte)}${ttft === null ? '' : ' ms'}</td>
          <td>${htmlNumero(mtp, 0, fonte)}${Number.isFinite(mtp) ? '%' : ''}</td>
          <td>${htmlNumero(duracao === null ? null : duracao / 1000, 2, fonte)}${duracao === null ? '' : ' s'}</td>
        </tr>`;
      }).join('');
    }
  }

  /**
   * Escolhe o bloco da mistura de tokens da janela pedida, aceitando nomes alternativos de chave.
   * @param {Object|null} razao Saída de `razao_tokens()`.
   * @param {string} janela `hora`, `dia` ou `carga`.
   * @returns {Object|null} Bloco `{gerados, prefill_novo, em_cache}` ou null.
   * @llmdoc Chaves aceitas: `ultima_hora|1h|hora`, `24h|ultimas_24h|dia`, `desde_carga|carga|total`.
   */
  function blocoRazao(razao, janela) {
    if (!razao) return null;
    const chaves = { hora: ['ultima_hora', '1h', 'hora'], dia: ['24h', 'ultimas_24h', 'dia'], carga: ['desde_carga', 'carga', 'total'] }[janela];
    for (const k of chaves) if (razao[k] && typeof razao[k] === 'object') return razao[k];
    return null;
  }

  /**
   * Desenha a barra dividida e a legenda da mistura de tokens.
   * @returns {void}
   * @llmdoc Gerados, prefill calculado e prefill vindo do cache, com contagem e percentual de cada parte.
   */
  function renderizarRazao() {
    const bloco = blocoRazao(painel.razao, painel.janelaRazao);
    const partes = [
      { nome: 'Generated', valor: numero(bloco && bloco.gerados), cor: '--serie-1' },
      { nome: 'Prefill computed', valor: numero(bloco && bloco.prefill_novo), cor: '--serie-2' },
      { nome: 'Prefill from cache', valor: numero(bloco && bloco.em_cache), cor: '--serie-3' },
    ];
    const total = partes.every((p) => p.valor !== null) ? partes.reduce((s, p) => s + p.valor, 0) : null;
    const fonte = 'registry: razao_tokens() in the /api/metricas SSE or /api/historico';
    el('razao-barra').innerHTML = total ? partes.map((p) => `<span style="width:${(p.valor / total) * 100}%; background: var(${p.cor})" title="${p.nome}: ${formatar(p.valor, 0)}"></span>`).join('') : '';
    el('razao-barra').title = bloco ? '' : `No data. Source: ${fonte}`;
    el('razao-legenda').innerHTML = partes.map((p) => `<div><span><i style="background: var(${p.cor})"></i>${p.nome}</span>
      <span>${Number.isFinite(p.valor) ? `<span class="num">${formatarTokens(p.valor)}</span>` : htmlNumero(null, 0, fonte)}
      <span class="unidade">${total ? formatar((p.valor / total) * 100, 1) + '%' : ''}</span></span></div>`).join('');
  }

  /**
   * Preenche tamanho, retenção das requisições e ritmo medido de crescimento.
   * @returns {void}
   * @llmdoc Usa o agregado do SQLite, sem estimar tamanho futuro a partir da retenção.
   */
  function renderizarArmazenamento() {
    const a = painel.armazenamento || {};
    const fonte = 'registry: armazenamento field in /api/historico or the SSE';
    const tamanho = numero(a.bytes ?? a.tamanho_bytes) ?? (numero(a.tamanho_mb) !== null ? numero(a.tamanho_mb) * 1048576 : null);
    const segundosRetencao = numero(a.retencao_s?.requisicoes);
    const retencao = segundosRetencao === null ? numero(a.retencao_dias) : segundosRetencao / 86400;
    const crescimento = numero(a.crescimento_bytes_dia) ?? (numero(a.crescimento_mb_dia) !== null ? numero(a.crescimento_mb_dia) * 1048576 : null);
    const linha = (rotulo, texto, ausente) => `<li><span class="rotulo">${rotulo}</span><span class="valor num ${ausente ? 'ausente' : ''}" ${ausente ? `title="No data. Source: ${fonte}"` : ''}>${texto}</span></li>`;
    el('armazenamento').innerHTML =
      linha('Size', formatarBytes(tamanho), tamanho === null) +
      linha('Request retention', retencao === null ? '—' : `${formatar(retencao, 0)} days`, retencao === null) +
      linha('Observed growth', crescimento === null ? '—' : `${formatarBytes(crescimento)}/day`, crescimento === null) +
      (a.caminho ? `<li><span class="rotulo">File</span><span class="num" style="font-size:11px">${escapar(a.caminho)}</span></li>` : '');
  }

  /**
   * Lista os alertas recentes, do mais novo ao mais antigo.
   * @returns {void}
   * @llmdoc Alertas vivem só no navegador (últimos 30), gerados por `avaliarAlertas` e pela chegada de requisições.
   */
  function renderizarAlertas() {
    el('alertas-contagem').textContent = String(painel.alertas.length);
    el('alertas').innerHTML = painel.alertas.length
      ? painel.alertas.map((a) => `<li data-nivel="${a.nivel}"><span>${a.nivel === 'perigo' ? '⛔' : '⚠'}</span><span>${escapar(a.texto)}</span>
          <span class="quando num">${formatarHora(a.quando)}</span></li>`).join('')
      : '<li class="vazio">No alerts.</li>';
  }

  /**
   * Redesenha tudo que depende do pacote SSE.
   * @returns {void}
   * @llmdoc Chamado a cada pacote, na troca de tema, de modo e no redimensionamento. O gráfico ao vivo vem antes do
   *         topo e da faixa de estado, que leem a taxa de decode dele.
   */
  function renderizarAoVivo() {
    renderizarVivo();
    renderizarTopo();
    renderizarEstadoModelo();
    renderizarResumo();
    renderizarCartoes();
    if (document.documentElement.dataset.modo === 'avancado') renderizarGrupos();
    renderizarContexto();
    renderizarRazao();
    renderizarArmazenamento();
  }

  /**
   * Redesenha todos os blocos, inclusive os que dependem de histórico e requisições.
   * @returns {void}
   * @llmdoc Troca de tema e de modo exigem redesenho completo dos canvas.
   */
  function renderizarTudo() {
    renderizarAoVivo();
    renderizarVazao();
    renderizarRequisicoes();
    renderizarAlertas();
  }

  /* ---------------- Alertas ---------------- */

  /**
   * Registra ou renova um alerta; a mesma chave dentro de 2 minutos atualiza o existente.
   * @param {string} chave Identidade do alerta (ex.: `erro-req-<id>`).
   * @param {'aviso'|'perigo'} nivel Gravidade.
   * @param {string} texto Mensagem.
   * @returns {void}
   * @llmdoc Evita inundar a lista com o mesmo alerta a cada segundo.
   */
  function alertar(chave, nivel, texto) {
    const agora = Date.now() / 1000;
    const existente = painel.alertas.find((a) => a.chave === chave && agora - a.quando < 120);
    if (existente) {
      existente.texto = texto;
      existente.quando = agora;
      if (nivel === 'perigo') existente.nivel = 'perigo';
    } else {
      painel.alertas.unshift({ chave, nivel, texto, quando: agora });
      painel.alertas.length = Math.min(painel.alertas.length, 30);
    }
    renderizarAlertas();
  }

  /**
   * Avalia os alertas que dependem do pacote ao vivo: motor em erro.
   * @param {string|undefined} estadoAnterior Estado do motor no pacote anterior.
   * @returns {void}
   * @llmdoc Alerta uma vez na passagem para `erro`. A temperatura da GPU é só leitura no cartão, sem alerta.
   */
  function avaliarAlertas(estadoAnterior) {
    const est = painel.estadoMotor;
    if (est && est.estado === 'erro' && estadoAnterior !== 'erro') {
      alertar(`erro-motor-${Date.now()}`, 'perigo', `Engine error: ${est.mensagem || est.erro || 'state "erro" without a message'}.`);
    }
  }

  /**
   * Avalia as requisições novas: queda de tok/s contra a mediana das anteriores e requisição com erro.
   * @param {Array<Object>} lista Lista nova de `/api/requisicoes` (mais recente primeiro).
   * @returns {void}
   * @llmdoc Na primeira carga só memoriza as vistas; queda conta abaixo de 75% da mediana de ao menos 5 anteriores.
   */
  function avaliarRequisicoesNovas(lista) {
    const chave = (r) => String(campo(r, ['id']) ?? `${campo(r, ['hora', 'instante'])}|${campo(r, ['prompt'])}|${campo(r, ['saida'])}`);
    if (!painel.vistas) {
      painel.vistas = new Set(lista.map(chave));
      return;
    }
    const novas = lista.filter((r) => !painel.vistas.has(chave(r)));
    for (const r of novas.reverse()) {
      painel.vistas.add(chave(r));
      const status = campo(r, ['status']);
      if (status === 'erro' || Number(status) >= 400) {
        alertar(`erro-req-${chave(r)}`, 'perigo', `Request ended with status ${status}.`);
        continue;
      }
      const tok = numero(campo(r, ['tok_s', 'decode_tok_s']));
      const anteriores = lista.filter((x) => x !== r && painel.vistas.has(chave(x)))
        .map((x) => numero(campo(x, ['tok_s', 'decode_tok_s']))).filter(Number.isFinite).sort((a, b) => a - b);
      if (tok === null || anteriores.length < 5) continue;
      const mediana = anteriores[Math.floor(anteriores.length / 2)];
      if (tok < mediana * 0.75) {
        alertar(`queda-${chave(r)}`, 'aviso', `Decode dropped to ${formatar(tok, 1)} tok/s, ${formatar((1 - tok / mediana) * 100, 0)}% below the ${formatar(mediana, 1)} tok/s median.`);
      }
    }
  }

  /* ---------------- Dados ---------------- */

  /**
   * Processa um pacote do SSE: normaliza, acumula séries locais e redesenha.
   * @param {Object} dados Pacote `{instantaneo, estado, vazao_ao_vivo, ...}`.
   * @returns {void}
   * @llmdoc Aceita também `metricas` no lugar de `instantaneo` e campos extras `razao_tokens`, `armazenamento`,
   *         `tempo_no_ar_s` ou `iniciado_em`, no pacote ou no estado.
   */
  function processarPacote(dados) {
    const retrato = dados.instantaneo ?? dados.metricas ?? {};
    const agora = instante(retrato.agora ?? dados.instante ?? dados.t) ?? Date.now() / 1000;
    painel.agora = agora;
    painel.fontesSistema = dados.fontes_sistema || {};
    painel.vazao = dados.vazao_ao_vivo && typeof dados.vazao_ao_vivo === 'object' ? dados.vazao_ao_vivo : null;
    const metricas = normalizarInstantaneo(retrato, agora);
    const estadoAnterior = painel.estadoMotor && painel.estadoMotor.estado;
    painel.estadoMotor = dados.estado && typeof dados.estado === 'object' ? dados.estado : null;
    painel.ultimos = {};
    painel.seriesServidor = {};
    for (const [nome, m] of Object.entries(metricas)) {
      const fonte = painel.fontesSistema[nome];
      painel.ultimos[nome] = fonte?.disponivel === false || (m.medidoEm != null && agora - m.medidoEm > 4)
        ? null : m.valor;
      painel.seriesServidor[nome] = m.serie;
    }
    for (const nome of Object.keys(FONTES)) {
      const lista = painel.seriesLocais[nome] || (painel.seriesLocais[nome] = []);
      if (nome in painel.ultimos && !(nome in painel.fontesSistema) && metricas[nome].medidoEm == null) {
        lista.push({ t: agora, v: painel.ultimos[nome] });
      }
      while (lista.length && lista[0].t < agora - JANELA_SPARK_S - 2) lista.shift();
    }

    const est = painel.estadoMotor || {};
    const noAr = numero(dados.tempo_no_ar_s ?? est.tempo_no_ar_s);
    const iniciado = instante(dados.iniciado_em ?? est.iniciado_em);
    painel.noAr = noAr !== null ? { segundos: noAr, recebidoEm: Date.now() / 1000 }
      : iniciado !== null ? { segundos: agora - iniciado, recebidoEm: Date.now() / 1000 } : null;
    const razao = dados.razao_tokens ?? est.razao_tokens;
    if (razao) painel.razao = razao;
    const armazenamento = retrato.armazenamento ?? dados.armazenamento ?? est.armazenamento;
    if (armazenamento) painel.armazenamento = armazenamento;

    renderizarAoVivo();
    acompanharTrocaEmCurso();
    avaliarAlertas(estadoAnterior);
    if ((estadoAnterior === 'gerando' || estadoAnterior === 'lendo') && est.estado !== estadoAnterior && est.estado !== 'gerando') {
      carregarRequisicoes();
    }
  }

  /**
   * Normaliza a resposta de `/api/historico` em séries por nome, janela e tamanho do balde.
   * @param {*} bruto Resposta JSON.
   * @param {string} janela Janela pedida.
   * @returns {{series: Object<string, Array>, inicio: number, fim: number, baldeS: number}} Histórico normalizado.
   * @llmdoc Aceita `{series: {nome: [...]}}` ou lista de baldes `[{t, nome: valor}]` (em `baldes`, `pontos`
   *         ou na raiz); guarda `armazenamento` e `razao_tokens` se vierem junto.
   */
  function normalizarHistorico(bruto, janela) {
    const corpo = bruto && bruto.historico ? bruto.historico : bruto;
    const agora = Date.now() / 1000;
    const series = {};
    if (corpo && corpo.series && typeof corpo.series === 'object') {
      for (const [nome, lista] of Object.entries(corpo.series)) series[nome] = normalizarSerie(lista, agora);
    } else if (corpo && !Array.isArray(corpo) && !corpo.baldes && !corpo.pontos) {
      for (const [nome, lista] of Object.entries(corpo)) {
        if (Array.isArray(lista)) series[nome] = normalizarSerie(lista, agora);
      }
    } else {
      const baldes = Array.isArray(corpo) ? corpo : (corpo && (corpo.baldes || corpo.pontos)) || [];
      for (const b of baldes) {
        const t = instante(b.t ?? b.instante ?? b.inicio);
        if (t === null) continue;
        for (const [nome, v] of Object.entries(b)) {
          if (['t', 'instante', 'inicio'].includes(nome)) continue;
          const valor = v && typeof v === 'object' ? numero(v.media ?? v.valor ?? v.v) : numero(v);
          (series[nome] || (series[nome] = [])).push({ t, v: valor });
        }
      }
      for (const lista of Object.values(series)) lista.sort((a, b) => a.t - b.t);
    }
    const fim = instante(corpo && corpo.fim) ?? agora;
    const inicio = instante(corpo && corpo.inicio) ?? fim - DURACAO_JANELA_S[janela];
    const baldeS = numero(corpo && (corpo.balde_s ?? corpo.baldeS ?? corpo.balde)) ?? BALDE_HISTORICO_S[janela];
    if (corpo && corpo.armazenamento) painel.armazenamento = corpo.armazenamento;
    if (corpo && corpo.razao_tokens) painel.razao = corpo.razao_tokens;
    return { series, inicio, fim, baldeS };
  }

  /**
   * Busca JSON numa rota do servidor, com erro explícito para status HTTP ruim.
   * @param {string} url Caminho absoluto da rota.
   * @returns {Promise<*>} Corpo decodificado.
   * @throws {Error} Status fora de 2xx ou corpo que não é JSON.
   * @llmdoc Usado por histórico e requisições; quem chama mostra a falha no bloco correspondente.
   */
  async function buscarJSON(url) {
    const resposta = await fetch(url, { cache: 'no-store' });
    if (!resposta.ok) throw new Error(`HTTP ${resposta.status}`);
    return resposta.json();
  }

  /**
   * Carrega o histórico da janela atual e redesenha o gráfico de vazão.
   * @returns {Promise<void>}
   * @llmdoc Falha mantém o último histórico válido e mostra o motivo sobre o gráfico.
   */
  async function carregarHistorico() {
    const janela = painel.janela;
    painel.historicoCarregadoEm = Date.now() / 1000;
    try {
      const bruto = await buscarJSON(`/api/historico?janela=${encodeURIComponent(janela)}`);
      if (janela !== painel.janela) return;
      painel.historico = normalizarHistorico(bruto, janela);
      painel.falhaHistorico = null;
    } catch (erro) {
      painel.falhaHistorico = erro.message;
      console.error('Falha ao ler /api/historico', erro);
    }
    renderizarVazao();
    renderizarDadosVazao();
    renderizarArmazenamento();
    renderizarRazao();
  }

  /**
   * Carrega as requisições recentes, avalia alertas e redesenha a tabela.
   * @returns {Promise<void>}
   * @llmdoc Aceita lista na raiz ou em `requisicoes`; ordena da mais recente para a mais antiga.
   */
  async function carregarRequisicoes() {
    try {
      const bruto = await buscarJSON('/api/requisicoes');
      const lista = Array.isArray(bruto) ? bruto : bruto && Array.isArray(bruto.requisicoes) ? bruto.requisicoes : null;
      if (!lista) throw new Error('response without a request list');
      lista.sort((a, b) => (instante(campo(b, ['hora', 'instante'])) ?? 0) - (instante(campo(a, ['hora', 'instante'])) ?? 0));
      avaliarRequisicoesNovas(lista);
      painel.requisicoes = lista;
      painel.falhaRequisicoes = null;
    } catch (erro) {
      painel.falhaRequisicoes = erro.message;
      console.error('Falha ao ler /api/requisicoes', erro);
    }
    renderizarRequisicoes();
    renderizarResumo();
    if (document.documentElement.dataset.modo === 'avancado') renderizarGrupos();
  }

  /* ---------------- Conexão SSE ---------------- */

  /**
   * Atualiza o indicador de conexão do topo.
   * @param {'vivo'|'reconectando'|'desconectado'} estado Estado da conexão.
   * @param {string} texto Texto exibido.
   * @returns {void}
   * @llmdoc "Live" só aparece quando chegou pacote há menos de 4 s.
   */
  function indicarConexao(estado, texto) {
    const perdeuFluxo = conexao.estado === 'vivo' && estado !== 'vivo';
    conexao.estado = estado;
    el('ao-vivo').dataset.conexao = estado;
    el('ao-vivo-texto').textContent = texto;
    if (perdeuFluxo) renderizarAoVivo();
  }

  /**
   * Trata o texto de um evento SSE.
   * @param {string} texto Campo `data` do evento.
   * @returns {void}
   * @llmdoc JSON inválido é registrado no console e não derruba a conexão.
   */
  function receberEvento(texto) {
    let dados;
    try {
      dados = JSON.parse(texto);
    } catch (erro) {
      console.error('Pacote SSE inválido em /api/metricas', erro, texto);
      return;
    }
    conexao.ultimaMensagem = Date.now();
    conexao.tentativas = 0;
    if (conexao.estado !== 'vivo') indicarConexao('vivo', 'Live');
    processarPacote(dados);
  }

  /**
   * Abre (ou reabre) o `EventSource` de `/api/metricas`.
   * @returns {void}
   * @llmdoc Fecha a conexão anterior; erro agenda reconexão com espera de 1, 2, 4, 8 até 10 s.
   */
  function conectar() {
    if (conexao.fonte) conexao.fonte.close();
    clearTimeout(conexao.reconexao);
    const fonte = new EventSource('/api/metricas');
    conexao.fonte = fonte;
    conexao.ultimaMensagem = Date.now();
    fonte.onmessage = (e) => receberEvento(e.data);
    fonte.addEventListener('metricas', (e) => receberEvento(e.data));
    fonte.onerror = () => {
      if (conexao.fonte !== fonte) return;
      fonte.close();
      conexao.fonte = null;
      agendarReconexao();
    };
  }

  /**
   * Agenda uma nova tentativa de conexão com espera crescente.
   * @returns {void}
   * @llmdoc Mostra "Reconnecting in N s" no indicador.
   */
  function agendarReconexao() {
    clearTimeout(conexao.reconexao);
    const espera = Math.min(10000, 1000 * 2 ** conexao.tentativas);
    conexao.tentativas += 1;
    indicarConexao(conexao.tentativas > 4 ? 'desconectado' : 'reconectando', `Reconnecting in ${Math.round(espera / 1000)} s`);
    conexao.reconexao = setTimeout(conectar, espera);
  }

  /**
   * Vigia o silêncio do SSE: sem pacote há 4 s marca atraso; há 8 s força reconexão.
   * @returns {void}
   * @llmdoc Roda a cada segundo; também avança o relógio do tempo no ar entre pacotes.
   */
  function vigiar() {
    const silencio = (Date.now() - conexao.ultimaMensagem) / 1000;
    if (conexao.fonte && silencio > 8) {
      conexao.fonte.close();
      conexao.fonte = null;
      agendarReconexao();
    } else if (conexao.fonte && silencio > 4 && conexao.estado === 'vivo') {
      indicarConexao('reconectando', `No data for ${Math.round(silencio)} s`);
    }
    renderizarTopo();
  }

  /* ---------------- Interação ---------------- */

  /**
   * Aplica o modo Básico ou Avançado, salva a escolha e redesenha.
   * @param {'basico'|'avancado'} modo Modo escolhido.
   * @returns {void}
   * @llmdoc O CSS esconde `.so-avancado` no básico; canvas que reaparecem precisam de redesenho.
   */
  function aplicarModo(modo) {
    document.documentElement.dataset.modo = modo;
    try { localStorage.setItem('redline.modo', modo); } catch (e) { /* sem armazenamento local: vale só nesta aba */ }
    document.querySelectorAll('[data-modo-botao]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.modoBotao === modo)));
    renderizarTudo();
  }

  /**
   * Alterna entre tema escuro e claro, salva a escolha e redesenha os gráficos.
   * @returns {void}
   * @llmdoc As cores dos canvas vêm das variáveis CSS, lidas de novo no redesenho.
   */
  function alternarTema() {
    const novo = document.documentElement.dataset.tema === 'claro' ? 'escuro' : 'claro';
    document.documentElement.dataset.tema = novo;
    try { localStorage.setItem('redline.tema', novo); } catch (e) { /* sem armazenamento local: vale só nesta aba */ }
    renderizarTudo();
  }

  /**
   * Marca o botão ativo de um grupo de alternância.
   * @param {string} seletorGrupo Seletor do grupo.
   * @param {string} atributo Nome do atributo `data-*` (em camelCase do dataset).
   * @param {string} valor Valor ativo.
   * @returns {void}
   * @llmdoc Janelas da vazão e da mistura de tokens.
   */
  function marcarAtivo(seletorGrupo, atributo, valor) {
    document.querySelectorAll(`${seletorGrupo} button`).forEach((b) => b.setAttribute('aria-pressed', String(b.dataset[atributo] === valor)));
  }

  /**
   * Mostra a dica do gráfico de vazão no ponto mais próximo do mouse.
   * @param {MouseEvent} evento Movimento do mouse sobre o canvas.
   * @returns {void}
   * @llmdoc Lê a geometria guardada por `renderizarVazao`; mostra hora, decode e prefill do balde, procurado só entre os
   *         pontos desenhados (`Graficos.pontosNaJanela`).
   */
  function mostrarDicaVazao(evento) {
    const g = painel.geometriaVazao;
    const h = painel.historico;
    const dica = el('dica-vazao');
    if (!g || !h) { dica.style.display = 'none'; return; }
    const caixa = evento.currentTarget.getBoundingClientRect();
    const xMouse = evento.clientX - caixa.left;
    if (xMouse < g.area.esq || xMouse > g.area.dir) { esconderDicaVazao(); return; }
    const t = g.inicio + ((xMouse - g.area.esq) / (g.area.dir - g.area.esq)) * (g.fim - g.inicio);
    // Mesmo recorte do desenho: balde fora da janela não aparece no gráfico, então não entra na dica.
    const proximo = (lista) => Graficos.pontosNaJanela(lista || [], g.inicio, g.fim)
      .reduce((m, p) => (!m || Math.abs(p.t - t) < Math.abs(m.t - t) ? p : m), null);
    const pd = proximo(h.series.decode_tok_s);
    const pp = proximo(h.series.prefill_tok_s);
    const ref = pd || pp;
    if (!ref || Math.abs(ref.t - t) > h.baldeS * 1.5) { esconderDicaVazao(); return; }
    painel.destaqueVazao = ref.t;
    renderizarVazao();
    const quando = new Date(ref.t * 1000);
    dica.innerHTML = `<div class="num" style="color: var(--texto-3)">${quando.toLocaleDateString(IDIOMA)} ${quando.toLocaleTimeString(IDIOMA, { hour: '2-digit', minute: '2-digit', hour12: false })}</div>
      <div><span style="color: var(--serie-1)">●</span> decode ${htmlNumero(pd && Math.abs(pd.t - ref.t) < 1 ? pd.v : null, 1, FONTES.decode_tok_s)} tok/s</div>
      <div><span style="color: var(--serie-2)">●</span> prefill ${htmlNumero(pp && Math.abs(pp.t - ref.t) < 1 ? pp.v : null, 0, FONTES.prefill_tok_s)} tok/s</div>`;
    dica.style.display = 'block';
    const x = g.x(ref.t);
    dica.style.left = `${Math.min(x + 12, caixa.width - dica.offsetWidth - 4)}px`;
    dica.style.top = '12px';
  }

  /**
   * Esconde a dica do gráfico de vazão e remove a linha de destaque.
   * @returns {void}
   * @llmdoc Saída do mouse do canvas.
   */
  function esconderDicaVazao() {
    el('dica-vazao').style.display = 'none';
    if (painel.destaqueVazao !== null) {
      painel.destaqueVazao = null;
      renderizarVazao();
    }
  }

  /**
   * Liga os controles, monta os blocos, abre o SSE e agenda as leituras periódicas.
   * @returns {void}
   * @llmdoc Ponto de entrada; histórico recarrega a cada 15 s nas janelas curtas e a cada 60 s nas longas,
   *         requisições a cada 5 s e no fim de cada geração, catálogo de perfis a cada 15 s.
   */
  function iniciar() {
    montarCartoes();
    montarGrupos();
    painel.janela = (() => { try { return localStorage.getItem('redline.janela') || '1h'; } catch (e) { return '1h'; } })();
    if (!DURACAO_JANELA_S[painel.janela]) painel.janela = '1h';
    marcarAtivo('#janelas-vazao', 'janela', painel.janela);
    marcarAtivo('#janelas-razao', 'razao', painel.janelaRazao);
    document.querySelectorAll('[data-modo-botao]').forEach((b) => b.addEventListener('click', () => aplicarModo(b.dataset.modoBotao)));
    el('botao-tema').addEventListener('click', alternarTema);
    painel.seletorModelo = window.SeletorREDLINE.criar(el('topo-modelo'), {
      ariaLabel: 'Active model (select to switch)',
      comPonto: true,
      textoVazio: '—',
      larguraMinMenu: 240,
      aoEscolher: (escolhido) => { solicitarTrocaPainel(escolhido, null); },
    });
    painel.seletorPerfil = window.SeletorREDLINE.criar(el('topo-perfil'), {
      ariaLabel: 'Slots and context profile (select to switch)',
      comPonto: false,
      textoVazio: '—',
      larguraMinMenu: 260,
      aoEscolher: (escolhido) => {
        const pos = escolhido.indexOf(SEPARADOR_MODELO_PERFIL);
        if (pos > 0) solicitarTrocaPainel(escolhido.slice(0, pos), escolhido.slice(pos + 1));
      },
    });
    renderizarSeletoresTopo();
    document.querySelectorAll('#janelas-vazao button').forEach((b) => b.addEventListener('click', () => {
      painel.janela = b.dataset.janela;
      try { localStorage.setItem('redline.janela', painel.janela); } catch (e) { /* vale só nesta aba */ }
      marcarAtivo('#janelas-vazao', 'janela', painel.janela);
      painel.historico = null;
      renderizarVazao();
      carregarHistorico();
    }));
    document.querySelectorAll('#janelas-razao button').forEach((b) => b.addEventListener('click', () => {
      painel.janelaRazao = b.dataset.razao;
      marcarAtivo('#janelas-razao', 'razao', painel.janelaRazao);
      renderizarRazao();
    }));
    const canvasVazao = el('grafico-vazao');
    canvasVazao.addEventListener('mousemove', mostrarDicaVazao);
    canvasVazao.addEventListener('mouseleave', esconderDicaVazao);
    const canvasPrefill = el('grafico-vivo-prefill');
    canvasPrefill.addEventListener('mousemove', (e) => mostrarDicaVivo('prefill', e));
    canvasPrefill.addEventListener('mouseleave', esconderDicaVivo);
    const canvasDecode = el('grafico-vivo-decode');
    canvasDecode.addEventListener('mousemove', (e) => mostrarDicaVivo('decode', e));
    canvasDecode.addEventListener('mouseleave', esconderDicaVivo);
    el('dados-vivo').closest('details').addEventListener('toggle', renderizarDadosVivo);
    let espera = null;
    window.addEventListener('resize', () => { clearTimeout(espera); espera = setTimeout(renderizarTudo, 120); });
    if (window.REDLINE_EXP_EXEMPLO) el('rodape-fonte').textContent = 'sample data (simulated in the browser)';

    aplicarModo(document.documentElement.dataset.modo === 'avancado' ? 'avancado' : 'basico');
    conectar();
    setInterval(vigiar, 1000);
    carregarHistorico();
    carregarRequisicoes();
    setInterval(carregarRequisicoes, 5000);
    carregarCatalogoModelos();
    setInterval(carregarCatalogoModelos, 15000);
    setInterval(() => {
      const periodo = DURACAO_JANELA_S[painel.janela] <= 3600 ? 15 : 60;
      if (Date.now() / 1000 - painel.historicoCarregadoEm >= periodo - 1) carregarHistorico();
    }, 15000);
  }

  iniciar();
})();
