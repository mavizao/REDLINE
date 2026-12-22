# Changelog

## Unreleased

The HTTP server, the dashboard and the web chat now come from the `llm-http-server` package, shared with NAPKIN.
`redline serve` and `python -m redline.server` keep their commands, the metrics history and the conversations saved in
the browser.

### Before you update

- **Install the dependencies again after `git pull`.** Without the new package, `redline serve` and `redline.server` stop
  and say what to run. See [Updating](DEPLOY.md#updating).
- **The options of the server are in English only:** `--port`, `--host`, `--slots`, `--metrics-db`, `--quiet`,
  `--allow-external`, `--allowed-hosts`, `--allowed-origins`, `--token-file` and `--allow-no-token`. The Portuguese names
  and `--mi300-config` are gone; use `--config`. `--engine` accepts `simulated` or `mi300`.
- **Going back to an older version loses access to the history.** The metrics file and the conversations and settings saved
  in the browser are converted the first time this version opens them. Nothing is lost, but older versions cannot read
  them afterwards. To keep a way back, stop REDLINE and copy the `dados` folder, or the file of `--metrics-db`, before you
  update.
- **The `/api/*` routes have English names.** The old names no longer exist; change the scripts that use them. The routes
  under `/v1` and `/health` are the same.

  | Before | Now |
  |---|---|
  | `GET /api/estado` | `GET /api/state` |
  | `GET /api/metricas` (event `metricas`) | `GET /api/metrics` (event `metrics`) |
  | `GET /api/historico?janela=` | `GET /api/history?window=` |
  | `GET /api/requisicoes?limite=` | `GET /api/requests?limit=` |
  | `GET /api/modelos` | `GET /api/models` |
  | `GET /api/modelo/troca` | `GET /api/model/switch` |
  | `POST /api/modelo/trocar` (`modelo`, `perfil`) | `POST /api/model/switch` (`model`, `profile`) |
  | `POST /api/motor/iniciar` | `POST /api/engine/start` |
  | `POST /api/anexos/extrair` (`nome`, `conteudo_base64`, `tipo_mime`) | `POST /api/attachments/extract` (`name`, `content_base64`, `mime_type`) |
  | `GET /api/saude` | `GET /health` |
  | header `X-Solicitacao-Local` | header `X-Local-Request` |

- In `/api/state`, `tainted` is now `contaminated`, `stored_position` is `saved_position` and `under_test`, in the
  profiles, is `on_trial`. `matched_by_dll` and `gdn_mxfp4_mode` are gone.

### New

- The dashboard and the chat work with a token: they ask for it on a login page.
- OpenAI answers have `timings`.
- The metrics have the total GPU memory and the GPU clock.

### Changed

- `max_tokens` above 32,000 is reduced to it instead of being refused.
- `seed`, `thinking_budget` and `anti_loop` are validated.
- New requests are blocked as soon as a model switch starts. The OpenAI API answers 503 and the Anthropic API, 529.
- Stopping the server waits up to 30 seconds for the responses in progress, and `redline serve` stops the server before
  the worker. The systemd unit has `TimeoutStopSec=45` for that.
- A request must arrive within 60 seconds, and at most 256 connections are open at a time.
- The GPU metrics are read from sysfs, not from `amd-smi`. The temperature is the edge sensor when the board has more than
  one.
- The simulated engine is named `simulated-model` and has no model catalog.
- A model switch checks the server on its own address and port. It always used `127.0.0.1:8080`, so a switch on another
  port was undone.
- A model switch keeps the permissions and the owner of `config.json` and `worker.env`.
- A switch that stopped reporting is shown as expired even when the new model is loaded but not healthy.
- Small images are counted with their real number of tokens.
- With `comando_worker`, a worker that stops reading no longer holds a slot forever.

The changelog of the `llm-http-server` package has the complete list.
