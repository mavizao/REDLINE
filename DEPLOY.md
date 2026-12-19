# Deploying REDLINE on a Bare AMD Instinct MI300X Server

This guide takes a fresh **Ubuntu 24.04 + ROCm 10.2** server with an **AMD Instinct MI300X (`gfx942`, 192 GiB HBM3)** from zero to a live **OpenAI + Anthropic** compatible API server in 3 commands.

---

## Hardware & OS Prerequisites

- **GPU:** 1× AMD Instinct MI300X (`gfx942`, 192 GiB HBM3, 304 CUs)
- **ROCm:** 10.2 (`hipcc`, `llvm-readobj`, `llvm-objdump`, `llvm-objcopy`, `clang-offload-bundler`, `amd-smi`)
- **CPU / RAM:** Linux x86_64, Python 3.11+ (3.12 validated), >= 128 GiB Host RAM (`236 GiB` recommended for `Qwen3.8-Flash-Next` 47.7 GiB PLE + 86 GiB Tier-2 KV cache)
- **Disk:** ~200 GiB free for `Qwen3.8-Flash-Next` FP8 (~260 GiB for both `Qwen3.8-Flash-Next` and `Qwen4-35B-A3B`)

---

## Option A — 3-Command Quick Launch (No `systemd` Required)

```bash
# 1. Clone and install (creates .venv, installs Python deps, compiles all 5 gfx942 .so libs, runs ELF/ISA gate + CPU tests)
git clone https://github.com/mavizao/REDLINE.git /opt/redline
cd /opt/redline
./deploy/install.sh --models-dir /srv/redline/models

# 2. Download FP8 weights (+ optional DFlash2 draft checkpoint for B <= 2 acceleration)
./deploy/download_models.sh --model flash --dir /srv/redline/models --with-dflash2

# 3. Launch worker + HTTP API in a single command (lock GFX min clock to 2100 MHz first)
amd-smi set -g 0 -L sclk min 2100 || true
/opt/redline/.venv/bin/python -m redline serve \
  --model /srv/redline/models/qwen3.8-flash-next-fp8 \
  --core /opt/redline/build/gfx942 \
  --dflash2-path /srv/redline/models/dflash2/qwen38-flash-next-incoai \
  --slots 8 --max-context 262144 --port 8080
```

Verify the server once the model finishes loading (~72 s for Flash-Next, ~37 s for Qwen4):

```bash
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/models | jq .
curl -s -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.8-Flash-Next","messages":[{"role":"user","content":"Reply with OK"}],"max_tokens":16,"temperature":0.0}' | jq .
```

To run **Qwen4-35B-A3B** instead, simply point `--model` to `/srv/redline/models/qwen4-35b-a3b-fp8` (architecture and optional DFlash2 checkpoint under `/srv/redline/models/dflash2/qwen4-35b-a3b-*` are auto-detected via `MK_QWEN4_DFLASH2=auto` with 1-step unbiased probe; pass `--no-dflash2` to force MTP3 + Lookup only).

---

## Option B — Production `systemd` Deployment

```bash
# 1. Install dependencies, compile 5 gfx942 .so libs, verify ELF gate, and install systemd units + /etc/redline/
sudo ./deploy/install.sh --models-dir /srv/redline/models --install-systemd

# 2. Download weights (flash, qwen4, or all)
./deploy/download_models.sh --model all --dir /srv/redline/models --with-dflash2

# 3. Review /etc/redline/config.json and /etc/redline/worker.env, then start the services
sudo systemctl start redline-worker.service redline-server.service
sudo systemctl status redline-worker.service redline-server.service --no-pager
```

### Production Units Installed

| Unit | Purpose |
|---|---|
| `redline-clock-gfx.service` | Locks MI300X minimum GFX clock (`amd-smi set -g 0 -L sclk min 2100`) on boot (prevents VF ~1000 MHz cold-clock drops) |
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

---

## Rebuilding Native Kernels & Auditing the ELF/ISA Gate

```bash
# Compile all 5 native gfx942 libraries (prefill, flash_decode, qwen4_decode, dflash2_draft, speculative_tree)
python -m redline build --build-dir /opt/redline/build/gfx942

# Re-run the ELF/ISA gate independently (0 warnings, 0 spill, 0 private_seg, <=128 VGPR & 0 ds_bpermute in decode)
python -m redline audit --build-dir /opt/redline/build/gfx942
```

---

## Switching Models Live

Switch cleanly between `Qwen3.8-Flash-Next` and `Qwen4-35B-A3B` via the dashboard (`http://<host>:8080/`) or CLI:

```bash
PYTHONPATH=/opt/redline /opt/redline/.venv/bin/python /opt/redline/redline/tools/model_switcher.py \
  --modelo Qwen4-35B-A3B --perfil 8x262144
```

All paths are configurable via `REDLINE_CONFIG_PATH`, `REDLINE_WORKER_ENV_PATH`, `REDLINE_SWITCH_STATE_PATH`, `REDLINE_MODELS_DIR`, `REDLINE_BUILD_DIR`, `REDLINE_SOCKET_PATH`, `REDLINE_WORKER_UNIT`, and `REDLINE_HTTP_UNIT`.
