# Deploying REDLINE on a Bare AMD Instinct MI300X or MI350X Server

This guide takes a fresh **Ubuntu 24.04 + ROCm 10.2** server with an **AMD Instinct MI300X (`gfx942`, 192 GiB HBM3)** or **MI350X (`gfx950`, 288 GiB HBM3E)** from zero to a live **OpenAI + Anthropic** compatible API server in 3 commands.

`install.sh` detects the GPU, compiles only the kernels of that card and writes its architecture to the `systemd` units. Any other GPU, or none, stops the installation with an error.

| Model (`--model` of `download_models.sh`) | Folder | Disk | MI300X | MI350X |
|---|---|---:|:---:|:---:|
| `Qwen3.8-Flash-Next` (`flash`) | `qwen3.8-flash-next-fp8` | 173 GiB | yes | yes |
| `Qwen4-35B-A3B` (`qwen4`) | `qwen4-35b-a3b-fp8` | 57 GiB | yes | yes |
| `Mistral5-Flash-422B` (`mistral5`) | `mistral5-flash-mxfp4` | 241 GiB | no | yes |

---

## Hardware & OS Prerequisites

- **GPU:** 1× AMD Instinct MI300X (`gfx942`, 192 GiB HBM3, 304 CUs) or 1× AMD Instinct MI350X (`gfx950`, 288 GiB HBM3E, 256 CUs)
- **ROCm:** 10.2 (`rocm_agent_enumerator`, `hipcc`, `llvm-readobj`, `llvm-objdump`, `llvm-objcopy`, `clang-offload-bundler`, `amd-smi`)
- **CPU / RAM:** Linux x86_64, Python 3.11+ (3.12 validated), >= 128 GiB Host RAM (`236 GiB` recommended for `Qwen3.8-Flash-Next` 47.7 GiB PLE + 86 GiB Tier-2 KV cache)
- **Video (Qwen models):** the `ffmpeg` package, 5.1 or newer, which also has `ffprobe`. `deploy/install.sh` installs it when it runs as root on a system with `apt`; otherwise it prints the command. Without it, a request with video gets an error. Images and PDFs do not need it.
- **Kernel setting:** `vm.compact_unevictable_allowed=0`. The worker locks its RAM, and this keeps the kernel from moving it: each move stops the GPU queues, and every request with them, until the driver maps the pages again. `deploy/install.sh --install-systemd` writes it to `/etc/sysctl.d/60-redline.conf` (and excludes `redline-*.service` in `/etc/needrestart/conf.d/60-redline.conf` so `unattended-upgrades` does not restart a loaded worker). Without `systemd`, run `echo "vm.compact_unevictable_allowed = 0" | sudo tee /etc/sysctl.d/60-redline.conf && sudo sysctl -p /etc/sysctl.d/60-redline.conf` and start the worker as root or with an unlimited `memlock`; otherwise it runs with a warning in the log.
- **Disk:** ~200 GiB free for `Qwen3.8-Flash-Next` FP8, ~260 GiB with `Qwen4-35B-A3B` too, and ~500 GiB for the three models on MI350X

### MI350X: keep GPU counters off while serving

With the `amdgpu` driver 7.2.3, anything that rewrites the queues of a running process can corrupt the work in progress on MI350X. The result is wrong numbers, NaN or an illegal memory access. Two things do it:

- **ROCm reclaiming scratch memory when an allocation fails.** `redline serve` and the systemd unit turn this off with `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0`, and the worker does not start without it.
- **Any process that reads GPU performance counters**, such as `rocprofv3`, `rocpctl` or `amd-metrics-exporter`, which some server images install and start. Before serving, set `"all": false` under `ProfilerMetrics` in `/etc/metrics/config.json`. The exporter reads the file again without a restart, and the other metrics keep working.

---

## Option A — 3-Command Quick Launch (No `systemd` Required)

```bash
# 1. Clone and install (creates .venv, installs Python deps, compiles the .so libs of the detected GPU, runs ELF/ISA gate + CPU tests)
git clone https://github.com/mavizao/REDLINE.git /opt/redline
cd /opt/redline
./deploy/install.sh --models-dir /srv/redline/models

# 2. Download the weights (+ optional DFlash2 draft checkpoint for B <= 2 acceleration, Qwen models only)
./deploy/download_models.sh --model flash --dir /srv/redline/models --with-dflash2

# 3. Launch worker + HTTP API in a single command (as root it also raises the minimum GPU clock)
/opt/redline/.venv/bin/python -m redline serve \
  --model /srv/redline/models/qwen3.8-flash-next-fp8 \
  --dflash2-path /srv/redline/models/dflash2/qwen38-flash-next-incoai \
  --slots 8 --max-context 262144 --port 8080
```

> **Note:** `redline serve` runs without an external service supervisor. If the GPU undergoes a hardware or SR-IOV reset that invalidates the worker's ROCm queues, the worker and `redline serve` exit fail-loud with status `75` (`EX_TEMPFAIL`); use **Option B (`systemd`)** when you want automatic respawn (`Restart=on-failure`).

Verify the server once the model finishes loading (~72 s for Flash-Next, ~37 s for Qwen4):

```bash
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/models | jq .
curl -s -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.8-Flash-Next","messages":[{"role":"user","content":"Reply with OK"}],"max_tokens":16,"temperature":0.0}' | jq .
```

To run **Qwen4-35B-A3B** instead, simply point `--model` to `/srv/redline/models/qwen4-35b-a3b-fp8` (architecture and optional DFlash2 checkpoint under `/srv/redline/models/dflash2/qwen4-35b-a3b-*` are auto-detected via `MK_QWEN4_DFLASH2=auto` with 1-step unbiased probe; pass `--no-dflash2` to force MTP3 + Lookup only).

To run **Mistral5-Flash-422B** (MI350X only):

```bash
./deploy/download_models.sh --model mistral5 --dir /srv/redline/models
/opt/redline/.venv/bin/python -m redline serve \
  --model /srv/redline/models/mistral5-flash-mxfp4 \
  --slots 8 --max-context 1048576 --port 8080
```

---

## Option B — Production `systemd` Deployment

```bash
# 1. Install dependencies, compile the .so libs of the detected GPU, verify ELF gate, and install systemd units + /etc/redline/
sudo ./deploy/install.sh --models-dir /srv/redline/models --install-systemd

# 2. Download weights (flash, qwen4, mistral5, or all; `all` includes Mistral 5 only on MI350X)
./deploy/download_models.sh --model all --dir /srv/redline/models --with-dflash2

# 3. Review /etc/redline/config.json and /etc/redline/worker.env, then start the services
sudo systemctl start redline-worker.service redline-server.service
sudo systemctl status redline-worker.service redline-server.service --no-pager
```

### Production Units Installed

| Unit | Purpose |
|---|---|
| `redline-clock-gfx.service` | Raises the minimum GPU clock and the power cap to the limits of the card on boot (prevents VF ~1000 MHz cold-clock drops) |
| `redline-worker.service` | Persistent GPU worker (`python -u -m redline.engine.worker_daemon`) listening on `unix:///run/redline/worker-mi300.sock` |
| `redline-server.service` | OpenAI + Anthropic HTTP server + Dashboard UI (`python -m redline.server --engine mi300 --config /etc/redline/config.json`) |

### Exposing Externally Safely (Fail-Closed by Default)

By default `redline.server` binds exclusively to `127.0.0.1:8080`. To expose externally, configure an explicit API token (`--token-file /etc/redline/api.token`) and/or restrict TCP port `8080` via UFW to your client IP, and pass:

```bash
--host 0.0.0.0 --port 8080 --allow-external \
  --allowed-hosts 127.0.0.1,localhost,<YOUR_SERVER_IP> \
  --allowed-origins http://127.0.0.1:8080,http://<YOUR_SERVER_IP>:8080 \
  --token-file /etc/redline/api.token
```

Listening outside loopback without a token is refused unless you pass `--allow-no-token`. Keep `127.0.0.1` in `--allowed-hosts`: the model switcher checks the server at that address. The dashboard and the chat ask for the token on a login page. The HTTP options (`--port`, `--host`, `--metrics-db`, `--quiet`, ...) are the ones of the `llm-http-server` package and are the same in `redline serve` and `redline.server`; run either with `--help` to see them all.

---

## Updating

Stop REDLINE before updating: the installer rebuilds the native libraries the worker has loaded.

```bash
# Option A: stop `redline serve` with Ctrl+C first
cd /opt/redline
git pull
./deploy/install.sh --models-dir /srv/redline/models

# Option B: systemd (rewrites the units and keeps /etc/redline/config.json and worker.env)
cd /opt/redline
sudo systemctl stop redline-server.service redline-worker.service
sudo git pull
sudo ./deploy/install.sh --models-dir /srv/redline/models --install-systemd
sudo systemctl start redline-worker.service redline-server.service
```

Pass the same `--venv`, `--build-dir` and `--models-dir` you used in the first installation. If the server says that the `llm-http-server` package is not installed, the dependencies were not installed after `git pull`. To install only them, without rebuilding the libraries:

```bash
/opt/redline/.venv/bin/python -m pip install -r /opt/redline/requirements.txt
```

[CHANGELOG.md](CHANGELOG.md) lists what changes in each version.

---

## Rebuilding Native Kernels & Auditing the ELF/ISA Gate

```bash
# Compile the native libraries of the detected GPU: prefill, flash_decode, qwen4_decode, dflash2_draft and
# speculative_tree, plus mistral5 on MI350X
python -m redline build

# Re-run the ELF/ISA gate independently (0 warnings, 0 spill, 0 private_seg, <=128 VGPR & 0 ds_bpermute in decode)
python -m redline audit
```

---

## Switching Models Live

Switch cleanly between `Qwen3.8-Flash-Next`, `Qwen4-35B-A3B` and, on MI350X, `Mistral5-Flash-422B` via the dashboard (`http://<host>:8080/`) or CLI:

```bash
PYTHONPATH=/opt/redline /opt/redline/.venv/bin/python /opt/redline/redline/tools/model_switcher.py \
  --modelo Qwen4-35B-A3B --perfil 8x262144

# MI350X only
PYTHONPATH=/opt/redline /opt/redline/.venv/bin/python /opt/redline/redline/tools/model_switcher.py \
  --modelo Mistral5-Flash-422B --perfil 8x1048576
```

All paths are configurable via `REDLINE_CONFIG_PATH`, `REDLINE_WORKER_ENV_PATH`, `REDLINE_SWITCH_STATE_PATH`, `REDLINE_MODELS_DIR`, `REDLINE_BUILD_DIR`, `REDLINE_SOCKET_PATH`, `REDLINE_WORKER_UNIT`, and `REDLINE_HTTP_UNIT`.
