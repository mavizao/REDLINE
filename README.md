<p align="center">
  <img alt="REDLINE" src="brand/redline.svg" width="500">
</p>

<p align="center">
  <strong>Run frontier open-weight language models on a single AMD Instinct MI300X or MI350X GPU.</strong><br>
  A bare-metal ROCm inference engine written from scratch in native HIP — no vLLM, no SGLang, no aiter, and no lossy re-quantization.
</p>

<p align="center">
  <a href="https://github.com/mavizao/REDLINE/releases/latest"><img src="https://img.shields.io/github/v/release/mavizao/REDLINE?label=release&color=ff3345" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-475569" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/ROCm%2010.2-MI300X%20%C2%B7%20MI350X-475569" alt="ROCm 10.2 MI300X and MI350X">
</p>

<p align="center">
  <a href="#speed">Speed</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#models">Models</a> ·
  <a href="#use-it">Use it</a> ·
  <a href="#updating">Updating</a> ·
  <a href="DEPLOY.md">Deploy Guide</a> ·
  <a href="ARCHITECTURE.md">Architecture</a> ·
  <a href="BENCHMARKS.md">Benchmarks</a> ·
  <a href="NUMERICAL-CONTRACT.md">Numerical Contract</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

---

REDLINE downloads a model, compiles the native HIP kernels for your GPU (`gfx942` on MI300X, `gfx950` on MI350X), and serves an **OpenAI and Anthropic compatible API**, a web chat, and a live telemetry dashboard on a single card. Every layer — prefill, decode, speculative drafting, vocabulary pruning, sampling, and KV memory management — runs directly on custom HIP kernels inside **single-launch Full-Step HIP Graphs**.

- **Original checkpoint precision & exact `δ = 0` speculation.** Runs native **FP8** (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`), native CDNA4 hardware **MXFP4** (`Mistral5-Flash-422B` on MI350X), and **BF16** heads/embeddings. Drafted tokens (`DFlash2`, `MTP`, `Lookup`) are verified by the target forward pass itself without altering its output distribution ([NUMERICAL-CONTRACT.md](NUMERICAL-CONTRACT.md)).
- **Fast on long multi-turn conversations (up to `1M` context/slot).** Shared Copy-on-Write (`CoW`) KV pages across up to **8 concurrent slots** and a **Tier-2 pinned host-RAM prefix cache** (`up to 139 GiB`) restore `60k+` conversations in tens to hundreds of milliseconds instead of re-prefilling from scratch.
- **Built directly for CDNA3 & CDNA4 silicon.** `503` native `gfx950` kernels across `6` `.so` libraries (`455` `gfx942` kernels across `5` `.so` libraries) with automated ELF/ISA and `256 MiB` MALL non-temporal gates (`0` warnings `-Werror`, `0` register spills, `0 B` private segment, `0` `ds_bpermute`, and automatic GPU clock/power locking).
- **Multimodal & structured outputs.** Images, scanned PDFs, and guaranteed schema-valid JSON on all three models (plus video up to `768` frames on the Qwen models), thinking controls, and tool calling.
- **Live zero-redeploy model switching.** Switch between `Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, and `Mistral5-Flash-422B` directly from the web UI or HTTP API.

---

## Speed

### Single AMD Instinct MI350X (`gfx950` · 288 GiB HBM3E · 8 Slots)

| Measurement | Qwen4-35B-A3B *(FP8)* | Qwen3.8-Flash-Next *(FP8)* | Mistral5-Flash-422B *(422B MXFP4)* |
| :--- | ---: | ---: | ---: |
| **First token**, new `2k` prompt | **61.9 ms** | **112 ms** | **175 ms** |
| **First token**, new `16k` prompt | **368 ms** | **680 ms** | **1,162 ms** |
| **First token**, new `60k` prompt | **1,104 ms** | **1,969 ms** | **4,417 ms** |
| **First token**, `60k` chat + `3k` new *(still in GPU HBM)* | **87.8 ms** | **154 ms** | **308 ms** |
| **First token**, `60k` chat + `3k` new *(from host RAM Tier-2)* | **169 ms** | **337 ms** | **329 ms** |
| **Cold prefill**, `64k` prompt (`0%` cache reuse) | **51,061 tok/s** | **30,289 tok/s** | **14,019 tok/s** *(14,580 at 16k)* |
| **Decode**, 1 request *(mean across 48 prompts)* | **719 tok/s** | **556 tok/s** | **247 tok/s** *(340 code edit peak)* |
| **Decode**, 5 concurrent requests at `60k` *(total output)* | **2,090 tok/s** | **1,644 tok/s** | **554 tok/s** |
| **Decode**, 8 concurrent short requests *(total output)* | **3,819 tok/s** | **2,220 tok/s** | **751 tok/s** *(1,023 shared)* |
| **Full-step latency**, `128k` context (`B=1` / `B=4`, `rocprofv3`) | **5.46** / **6.26 ms** | **7.05** / **9.60 ms** | **11.72** / **16.14 ms** *(13.41 at 64k B=4)* |
| **GPU memory used** *(with full KV pool, of `287.7 GiB`)* | **107.9 GiB** | **187.3 GiB** *(PLE in host RAM)* | **283.7 GiB** *(full `8 × 1M` pool)* |
| **Cold boot** *(weights + vision + pre-captured HIP Graphs)* | **37.6 s** | **81.5 s** | **44.0 s** *(34.2 s warm OS cache)* |

<sub>Single MI350X (`gfx950`, 256 CUs, `sclk_min=2200 MHz`, `ppt0=1000 W`, `6.87–7.01 TB/s` sustained NT HBM3E read, ROCm 10.2). First-token and multi-request rows are medians across 3 worker runs via the production socket (`8` slots configured, Section 6.4 of [BENCHMARKS.md](BENCHMARKS.md)); `64k` cold prefill peaks, `rocprofv3` Round 5 step latencies, and cold-OS-cache boots are from Sections 6.2, 6.3, and 6.6 of [BENCHMARKS.md](BENCHMARKS.md).</sub>

<p align="center">
  <img src="assets/charts/01_decode_scaling_b1_to_b8.png" alt="REDLINE Single-GPU Decode Throughput on MI350X and MI300X" width="100%">
</p>

<p align="center">
  <img src="assets/charts/02_long_context_64k_128k_cow.png" alt="REDLINE First-Token Latency and Tier-2 Host-RAM Prefix Cache Restore on MI350X" width="100%">
</p>

### Single AMD Instinct MI300X (`gfx942` · 192 GiB HBM3 · `8 × 262,144` Production)

| Measurement | Qwen4-35B-A3B *(FP8)* | Qwen3.8-Flash-Next *(FP8)* |
| :--- | ---: | ---: |
| **Cold prefill**, `64k` prompt (`0%` cache reuse) | **38,131 tok/s** *(39,063 at 8k)* | **21,610 tok/s** *(21,314 at 8k)* |
| **First token**, `64k–128k` prefix-cache hit (`B=8`) | **34 – 50 ms** | **53 – 123 ms** |
| **Decode**, 1 request *(short code `T=0.0` / `T=0.7`)* | **671.7** / **591.7 tok/s** | **571.9** / **560.0 tok/s** |
| **Decode**, 8 requests *(short code `T=0.0` / `T=0.7`)* | **1,852.6** / **1,831.1 tok/s** | **1,167.1** / **1,067.3 tok/s** |
| **Decode**, 8 requests at `128k` CoW (`T=0.7` / `T=1.0+pp`) | **1,540.5** / **1,346.7 tok/s** | **825.0** / **760.3 tok/s** |
| **Live 8-agent continuous batching** (`T=0.7..1.0, top_k=20, pp`) | **2,132.9 – 2,166.2 tok/s** *(span)* | **1,069.3 – 1,133.5 tok/s** *(span · **1,440.1** 1s burst)* |
| **GPU memory used** *(of `191.7 GiB`)* | **106.5 GiB** *(19.1 GiB PLE in HBM3)* | **183.8 GiB** *(auto hybrid HBM3 + RAM PLE)* |

<sub>Single MI300X (`gfx942`, 304 CUs, `5.3 TB/s` HBM3, `2100 MHz / 750 W`, ROCm 10.2) with all 8 slots configured at `262,144` context each and vision tower resident. Full tables, `CoW` vs independent long-context sweeps, and live `metrics.sqlite` methodology are in Sections 2–5 of [BENCHMARKS.md](BENCHMARKS.md).</sub>

<p align="center">
  <img src="assets/charts/03_hbm3_10us_trace_b1.png" alt="REDLINE CDNA4 Hardware Counter Attestation and 64k/128k Step Latency on MI350X" width="100%">
</p>

<p align="center">
  <img src="assets/charts/04_prefill_and_elf_attestation.png" alt="REDLINE Cold Prefill Throughput and Automated Native ELF/ISA Gate" width="100%">
</p>

---

## Quickstart

**Requirements:** 1× AMD Instinct **MI300X** (`gfx942`, 192 GiB) or **MI350X** (`gfx950`, 288 GiB, required for `Mistral5-Flash-422B` and `8×512k` / `8×1M` profiles), Linux x86_64 (Ubuntu 24.04 validated), **ROCm 10.2**, Python 3.11+, and at least `128 GiB` Host RAM (`236–252 GiB` recommended for Flash-Next `47.7 GiB` PLE + Tier-2 prefix cache).

```bash
# 1. Clone, create .venv, compile native HIP kernels for the detected GPU, and verify the ELF/ISA gate
git clone https://github.com/mavizao/REDLINE.git /opt/redline
cd /opt/redline
./deploy/install.sh --models-dir /srv/redline/models

# 2. Download weights: flash, qwen4, mistral5 (MI350X only), or all (+ optional DFlash2 drafters for Qwen models)
./deploy/download_models.sh --model qwen4 --dir /srv/redline/models --with-dflash2

# 3. Launch the GPU worker + OpenAI/Anthropic HTTP server, web chat, and dashboard
./.venv/bin/python -m redline serve \
  --model /srv/redline/models/qwen4-35b-a3b-fp8 \
  --slots 8 --max-context 262144 --port 8080
```

Open the web chat at **`http://127.0.0.1:8080/chat`** or the live telemetry dashboard at **`http://127.0.0.1:8080`**.

For a persistent production installation with `systemd` (`redline-clock-gfx`, `redline-worker`, and `redline-server`), pass `--install-systemd` to `deploy/install.sh` — see [**DEPLOY.md**](DEPLOY.md) (including the MI350X note on disabling external `amd-metrics-exporter` profiler counters while serving).

---

## Models

| | Qwen4-35B-A3B | Qwen3.8-Flash-Next | Mistral5-Flash-422B |
| :--- | :---: | :---: | :---: |
| **API Model ID** | `Qwen4-35B-A3B` | `Qwen3.8-Flash-Next` | `Mistral5-Flash-422B` |
| **Architecture** | 40L (`GDN` + Sparse `QSA`) · 256E Top-8 (`35B` / `3B` active) | 48L (`GDN` + Sparse `QSA` + `47.7 GiB` PLE) · 512E Top-10 | 52L Wide-Res (`40 GDP` + `12 DSA`) · 512E Top-10 (`422B` / `24B` active) |
| **Download on disk** | 57 GiB | 173 GiB | 241 GiB |
| **Supported GPUs** | MI300X & MI350X | MI300X & MI350X | **MI350X only** (`gfx950`) |
| **Checkpoint precision** | Native FP8 + BF16 | Native FP8 + BF16 | Native MXFP4 + FP8 KV + BF16 |
| **Longest context (1 slot)** | `1,048,576` | `262,144` (MI300X) · `1,048,576` (MI350X) | `1,048,576` |
| **Longest context (8 slots)** | `8 × 262,144` (MI300X) · `8 × 1,048,576` (MI350X) | `8 × 262,144` (MI300X) · `8 × 524,288` (MI350X, or `4 × 1M`) | `8 × 1,048,576` (shared `4.13M`-tok pool + `139 GiB` Tier-2) |
| **Lossless `δ = 0` speculation** | `DFlash2` (`B<=2`) + `MTP3` + `Lookup T=8` | `DFlash2` (`B<=2`) + `MTP3` + `Lookup T=8` | Adaptive Deep `MTP 3↔7` + `Lookup T=8` |
| **Images & scanned PDFs** | yes | yes | yes *(vision weights in host RAM)* |
| **Video (`<= 768` frames)** | yes | yes | no |
| **Guaranteed JSON, tools & thinking** | yes | yes | yes |

---

## Use it

**OpenAI Chat Completions (`/v1/chat/completions`)**

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Mistral5-Flash-422B",
    "messages": [{"role": "user", "content": "Explain Copy-on-Write KV paging in three sentences."}],
    "temperature": 0.7
  }'
```

**Anthropic Messages (`/v1/messages`) — drop-in for Claude Code**

```bash
curl http://127.0.0.1:8080/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "Qwen4-35B-A3B",
    "max_tokens": 512,
    "messages": [{"role": "user", "content": "Write a lock-free ring buffer in C++20."}]
  }'
```

**Switch models live without redeploying** (or switch from the `/chat` and `/` web UI):

```bash
curl -X POST http://127.0.0.1:8080/api/model/switch \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen4-35B-A3B", "profile": "8x1048576"}'
```

| Route | Purpose |
| :--- | :--- |
| `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/models` | OpenAI-compatible APIs (streaming SSE, tool calls, images/PDF/video, `response_format` JSON schema) |
| `/v1/messages`, `/v1/messages/count_tokens` | Anthropic-compatible Messages API (thinking, tool use, `output_config.format` JSON schema) |
| `/chat` | Built-in web chat with multimodal attachments, thinking view, and model/profile selector |
| `/` | Live per-slot telemetry dashboard (tok/s, TTFT, KV & Tier-2 cache hit rates, GPU clock & HBM) |
| `/health`, `/api/state`, `/api/metrics`, `/api/model/switch` | Health probe, live engine telemetry, and zero-redeploy model/profile switching |

The HTTP server, web chat, and dashboard are powered by [`llm-http-server`](https://pypi.org/project/llm-http-server/). By default, REDLINE listens on `127.0.0.1:8080` only; see [Exposing Externally Safely](DEPLOY.md#exposing-externally-safely-fail-closed-by-default) in [DEPLOY.md](DEPLOY.md) to require a bearer token outside loopback.

---

## Updating

Stop the running server/worker before updating so `install.sh` can rebuild the native `.so` libraries cleanly:

```bash
# Standalone (`redline serve` stopped first):
cd /opt/redline && git pull && ./deploy/install.sh --models-dir /srv/redline/models

# Production systemd:
cd /opt/redline
sudo systemctl stop redline-server.service redline-worker.service
sudo git pull
sudo ./deploy/install.sh --models-dir /srv/redline/models --install-systemd
sudo systemctl start redline-worker.service redline-server.service
```

---

## Documentation

- [**DEPLOY.md**](DEPLOY.md) — Bare-metal installation on MI300X and MI350X, `systemd` production units, external token security, and model switching.
- [**ARCHITECTURE.md**](ARCHITECTURE.md) — CDNA3/CDNA4 hardware architecture, 8-XCD L2 & `256 MiB` MALL locality, MFMA/LDS layouts, and Full-Step HIP Graph anatomy.
- [**BENCHMARKS.md**](BENCHMARKS.md) — Complete reproducible MI300X and MI350X tables, paired A/B sweeps, `rocprofv3` hardware counter breakdowns, and ELF/ISA stats.
- [**NUMERICAL-CONTRACT.md**](NUMERICAL-CONTRACT.md) — Lossless FP8 / MXFP4 / BF16 contract, exact `δ = 0` speculative verification, `0-ULP` pruning bounds, and per-kernel ULP attestations.
- [**CHANGELOG.md**](CHANGELOG.md) — Release notes and upgrade notices for each version.

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
