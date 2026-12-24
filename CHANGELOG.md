# Changelog

## 2.0.0 (2026-12-24)

The HTTP server, the dashboard and the web chat now come from the `llm-http-server` package, shared with NAPKIN.
`redline serve` and `python -m redline.server` keep their commands, the metrics history and the conversations saved in
the browser.

### Before you update

- **On MI350X, update the systemd units before you start the worker.** Run
  `sudo ./deploy/install.sh --models-dir /srv/redline/models --install-systemd`, with the options of your first
  installation. The worker now needs `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0` and does not start without it: with the `amdgpu`
  driver 7.2.3, a failed memory allocation could corrupt the work in progress. `redline serve` sets it by itself.
- **On MI350X, turn off the counters of `amd-metrics-exporter`,** if the server has it. Collecting them can corrupt the
  answers. See [DEPLOY.md](DEPLOY.md#mi350x-keep-gpu-counters-off-while-serving).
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

- **On MI350X, the Flash-Next PLE table always stays in host RAM.** `FLASH_PLE_MODO`, `FLASH_PLE_RESERVA_HBM3_GIB` and
  `FLASH_PLE_HBM3_MAX_GIB` have no effect there; remove them from `/etc/redline/worker.env`. The engine statistics of that
  card keep only `ple_ram_gib`. MI300X reads the three variables as before.
- In `/api/state`, `tainted` is now `contaminated`, `stored_position` is `saved_position` and `under_test`, in the
  profiles, is `on_trial`. `matched_by_dll` and `gdn_mxfp4_mode` are gone.

### New

- `deploy/install.sh` detects the GPU, compiles only the kernels of that card and writes its architecture to the
  `systemd` units. Any other GPU, or none, is an error.
- `deploy/download_models.sh --model mistral5` downloads Mistral 5, which runs only on MI350X.
- The dashboard and the chat work with a token: they ask for it on a login page.
- The dashboard and the log of the worker show which engine is loaded, as in `REDLINE 2.0.0 (3f9c1ab)`. The code in parentheses
  changes with any change in the engine files, so two builds of the same version are told apart.
- OpenAI answers have `timings`.
- The metrics have the total GPU memory and the GPU clock.
- **Mistral 5 reads images and scanned PDFs.** No profile loses slots or context: the vision weights stay in host RAM.
- **JSON answers that always follow the schema,** on the three models: `response_format` in the OpenAI API and
  `output_config.format` in the Anthropic API. The new dependency `llguidance` does it.
- `POST /v1/responses`, the OpenAI Responses API, without stored responses.
- `seed`, `frequency_penalty`, `repetition_penalty`, `logit_bias`, `logprobs`, `thinking_budget`, `ignore_eos`,
  `cache_prompt`, several answers with `n`, raw prompts and `suffix` in `/v1/completions`. Requests that use JSON, `seed`,
  penalties, `logit_bias` or `logprobs` generate one token per step; the others keep the speculative path.
- The same request with the same `seed` gives the same answer, also with other requests in the batch. A prefix cache hit can
  change it: send `cache_prompt: false` in both requests to avoid that.
- The thinking of the previous answers goes back to the model, in the three APIs.
- **Qwen3.8-Flash-Next reaches 1,048,576 tokens on MI350X,** with the profiles `4x1048576` and `1x1048576`.
- Long videos on the Qwen models: 2 frames per second, up to 768 frames, with `fps`, `max_frames`, `do_sample_frames`,
  `min_pixels` and `max_pixels` in the request. Video needs `ffmpeg` on the server;
  `deploy/install.sh` now installs it.
- A scanned PDF takes up to 90% of the context left in the conversation, instead of 16 pages. When it does not fit, the
  model is told how many pages it received.
- A PDF that mixes text and scanned pages keeps both: the scanned pages go as images, in their place in the text. They used to
  be lost without notice.
- On the Qwen models, images, PDF pages and video are read in blocks, and the slots that are generating go on between them.
- On Qwen3.8-Flash-Next and Mistral 5 Flash, a short request that arrives while a long prompt or PDF is being read is
  answered between two pieces of that reading, as on Qwen4. It used to wait for the whole reading.

### Fixed

- **The Qwen models pick the past context with the official formula.** The attention over long conversations added the
  indexer heads before cutting the negative scores, and could pick other parts of the text. It changes the answers of
  conversations above 2,048 tokens, on MI300X and MI350X.
- **Qwen3.8-Flash-Next uses YaRN above 262,144 tokens,** as its documentation asks. All answers of the `8x524288` profile
  change, the short ones included.
- **Qwen4 has its official thinking efforts,** `xhigh`, `high` (default) and `low`, and the official conversation format.
- When Mistral 5 answers without thinking first, the answer is no longer delivered as thinking, with an empty content.
- Text of the user that looks like a control token no longer gets an invisible character on the Qwen models.
- Each pair of video frames carries its time, as the Qwen models expect. The pixels of images and videos match the official
  processor.
- **On MI350X, results could be corrupted when the GPU refused a memory allocation** or when another process read the GPU
  counters. The worker now requires `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0` and reserves the counters of the card.
- **Generation no longer stops while the kernel moves memory.** Each time Linux moved a page of the RAM that the GPU reads, the
  driver stopped all the requests until it was mapped again. The worker now locks its RAM, and
  `deploy/install.sh --install-systemd` sets `vm.compact_unevictable_allowed=0`. See [DEPLOY.md](DEPLOY.md).
- **On MI350X, a repeated greedy request gives the same text on the Qwen models.** The previous version could change it from
  one run to the next. In a batch, the text can still differ: see section 6 of
  [NUMERICAL-CONTRACT.md](NUMERICAL-CONTRACT.md).

### Changed

- **On MI350X, a conversation restored from host RAM answers sooner.** With 60k tokens of context and 3k new ones, the first
  token takes 40% less time on Qwen4, 32% less on Qwen3.8-Flash-Next and 20% less on Mistral 5.
- **On MI350X, new prompts are read faster.** With 16k tokens, the first token takes 15% less time on Qwen4,
  10% less on Qwen3.8-Flash-Next and 12% less on Mistral 5. Section 6.4 of
  [BENCHMARKS.md](BENCHMARKS.md) has all the measurements.
- **On MI350X, Mistral 5 has new kernels for reading prompts and for each decode step.** The first 8,192 tokens of a prompt are
  read in one pass, and the draft head uses a 4-bit copy of its weights when the GPU has at least 3.3 GiB free at startup.
  These gains are not in the numbers above. Greedy answers can differ from those of the previous version, and six projections
  leave the rounding bounds of the project. See section 8 of [NUMERICAL-CONTRACT.md](NUMERICAL-CONTRACT.md).
- **The Qwen models read the end of a prompt in one block.** They used to stop at the prefix checkpoint and run all the layers
  again for the last tokens. The checkpoint is now copied to host RAM while the GPU goes on working.
- On MI350X, Qwen3.8-Flash-Next has faster decode kernels, and both Qwen models share a faster prompt kernel.
- Long prompts for Qwen3.8-Flash-Next are tokenized in parallel, with the same tokens.
- **On MI350X, the worker uses 4 hardware queues instead of 8.** Mistral 5 with one user takes 22% to 39% less time per
  decode step. `deploy/install.sh` writes the value of each GPU to the systemd unit; run it again to update the unit.
- **On MI350X, the batched experts of Qwen4 take 1.4% to 3.1% less time per decode step.** Batched answers can differ from
  those of the previous version; the precision is equivalent. See section 5 of [NUMERICAL-CONTRACT.md](NUMERICAL-CONTRACT.md).
- An answer can have up to 393,216 tokens on the Qwen models and the whole context on Mistral 5. Above 32,000,
  `max_tokens` is reduced to the free context instead of being refused.
- An option the model does not support is named in the `x-ignored-parameters` header.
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
- In `config.json`, `endpoint` must be `unix:///path/to/worker.sock`, the only transport the worker serves. The `tcp://`
  and `http://` endpoints, `comando_worker`, `socket_unix`, `contexto_max`, `capacidade` and the variables
  `MK_MI300_CONFIG` and `MK_MI300_ENDPOINT` are gone; use `--config`.

The changelog of the `llm-http-server` package has the complete list.
