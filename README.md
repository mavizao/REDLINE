<p align="center">
  <img alt="REDLINE — ROCm Engine for Direct, Lossless Inference and Native Execution" src="brand/redline.svg" width="520">
</p>

<h3 align="center">Bare-Metal LLM Inference Engine for AMD Instinct MI300X &amp; MI350X</h3>

<p align="center">
  <strong>Native CDNA3 / CDNA4 HIP Kernels · Single-Launch Full-Step HIP Graphs · Original FP8 / MXFP4 / BF16 Checkpoint Precision · Exact δ = 0 Speculative Decoding</strong><br>
  <em>Zero vLLM · Zero SGLang · Zero aiter · Zero Lossy Re-Quantization Shortcuts</em>
</p>

---

## Overview

**REDLINE** is a standalone, bare-metal LLM inference engine written from scratch in native HIP for **AMD Instinct MI300X (`gfx942` CDNA3, 192 GiB HBM3, 5.3 TB/s)** and **AMD Instinct MI350X (`gfx950` CDNA4, 256 CUs, 288 GiB HBM3E, 160 KiB LDS/CU)** on **ROCm 10.2**. Instead of layering generic serving frameworks over multi-library dispatchers, REDLINE executes the entire decode step — target verification, speculative drafting (`DFlash2` / `MTP1..3` / `Lookup T=8`), exact INT8 `CABECA-PODA` Top-K vocabulary pruning (`0-ULP`), native GPU `presence_penalty`, exact `δ = 0` sampling, and state commit/rollback — inside **single-launch Full-Step HIP Graphs**, keeping the GPU saturated with zero per-step Python overhead.

Built for **high-concurrency, long-context production agents** on a single GPU (`8 × 262,144` on MI300X; up to **`8 × 524,288` on Flash-Next** and **`8 × 1,048,576` on Qwen4** on MI350X, plus native **422B-A24B `Mistral5-Flash-422B` MXFP4** on a single MI350X):

- **Original Checkpoint Precision & Exact `δ = 0` Speculation:** Native **FP8 (`E4M3FNUZ` on CDNA3 / OCP `E4M3FN` on CDNA4)**, native **CDNA4 hardware MXFP4 (`E2M1 + E8M0` via `mfma_scale_f32_16x16x128_f8f6f4` & `v_cvt_scalef32_pk_bf16_fp4`)** for `Mistral5-Flash-422B`, and **BF16** heads/embeddings with mathematically exact **`δ = 0`** speculative verification relative to the executing target forward pass (Leviathan & Sun et al. Block Verification), **`0-ULP`** `CABECA-PODA` Top-K vocabulary pruning at `T > 0`, and GPU-native `presence_penalty` (with Split-K FP32 tree accumulation bounds `D-R28-2` / `D-R29-2` and `QWEN4_GEMM_DUPLO_ZERO_ROCBLAS=0` `rocBLAS` fallback documented in [NUMERICAL-CONTRACT.md](NUMERICAL-CONTRACT.md)). No additional quantization, no KV compression, and speculation that does not change the distribution of the target pass. Rounding is not zero: greedy text can change with the number of requests in the batch (Section 6 of [NUMERICAL-CONTRACT.md](NUMERICAL-CONTRACT.md)), and two sets of batched kernels on MI350X are accepted exceptions to the bounds (Sections 5 and 8).
- **Direct CDNA3 & CDNA4 Silicon Saturation:** **455 hand-written HIP kernels** across **5 native `.so` libraries** on `gfx942` and **503 native HIP kernels** across **6 `.so` libraries** on `gfx950` (including **173 native CDNA4 MXFP4/GDP-WY/DSA-MFMA/Persistent-MoE/Tree-TopK/`sc1`-MALL-1Launch kernels** in `mistral5.so`) — sustaining **`97.4%` GPU busy time**, **`6.87–7.01 TB/s`** sustained HBM3E read bandwidth on MI350X (`86–88%` of `8.0 TB/s` peak), native **MFMA (`16×16×32_bf16` & `16×16×128_f8f6f4`)**, **Dual-Stream MoE || Mixer** execution inside Full-Step HIP Graphs, **8-XCD L2 cache locality**, **256 MiB MALL non-temporal bypass** (`196` streaming weight kernels audited across `616` `__global__` entry points in `gfx942` + `gfx950` with `0` violations), dynamic per-silicon clock/power auto-tuning (`MI300X: 2100 MHz / 750 W`; `MI350X: 2200 MHz / 1000 W`), and automated ELF/ISA enforcement (`0` warnings `-Werror`, `0` spill, `0 B` private segment, `0 AGPR`, and `0 ds_bpermute` across all 6 binaries on `gfx950`, with `<= 128 VGPR` Occ=4 across all decode/draft/Mistral5 binaries; audited in [BENCHMARKS.md](BENCHMARKS.md) and [NUMERICAL-CONTRACT.md](NUMERICAL-CONTRACT.md)).
- **Built for Multi-Agent Long Context (`B = 8`, up to `1M`/slot on MI350X):** Zero-copy **Copy-on-Write (`CoW`)** KV page sharing across slots paired with zero-eviction CoW fork checkpoints, per-slot circular QSA `raw_key` tail, Flash-Next **PLE table in host RAM** (MI350X) or split across **`HBM3 + RAM`** (MI300X), and a **Tier-2 pinned host RAM prefix cache** (`up to 133.5 GiB` on MI300X, **`139.2 GiB`** on MI350X Mistral 5 with `3.17 ms` bit-exact restore and `0` evictions) turns repeated `64k–128k` agent turns from multi-second cold prefills into **`34–50 ms` hit TTFT** on `Qwen4-35B-A3B` (`53–123 ms` on `Qwen3.8-Flash-Next`, **`56.5 ms`** warm `4k` Radix TTFT on `Mistral5-Flash-422B`), reaching **`2,132.9–2,166.2 tok/s`** (`MI300X` `B=8` overlap span) / **`2,371.9 tok/s`** (`MI350X` `B=8` controlled wall) on `Qwen4-35B-A3B`, **`1,069.3–1,133.5 tok/s`** (`MI300X` span, **`1,440.1 tok/s`** 1s peak) / **`1,789.4 tok/s`** (`MI350X` `B=8` decode, **`+8.9%`** CDNA4 160 KiB LDS) on `Qwen3.8-Flash-Next`, and **`1,023.02 tok/s`** (`MI350X` `B=8` shared, **`126.8×` vs PyTorch**) / **`8.84 ms` (`B=1 T=1`), `13.88 ms` (`B=1 T=4`), `19.49–20.05 ms` (`B=8 T=2`)** warmed decode step latencies (**`1.52×–1.71×`** speedup) & **`14,580 tok/s`** `16k` / **`14,019 tok/s`** `64k` / **`12,989 tok/s`** `128k` cold prefill (**`6.16×`** vs pre-WY `16k`) on `Mistral5-Flash-422B` (`422B-A24B`).
- **Drop-In Production Ready:** OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/completions`) and Anthropic (`/v1/messages`) compatible HTTP APIs, vision on the three models (images and scanned PDFs; video on the Qwen models), guaranteed JSON answers, live zero-redeploy model switching (`Qwen4-35B-A3B` ↔ `Qwen3.8-Flash-Next` ↔ `Mistral5-Flash-422B` on MI350X), real-time per-slot telemetry dashboard, and 3-command bare-metal installation.

---

## Benchmark Highlights (Single AMD Instinct MI300X · Full `8 × 262,144` Production)

Measured on quiet **single MI300X silicon** (`gfx942`, 304 CUs, 192 GiB HBM3 @ 5.3 TB/s, ROCm 10.2) in full production configuration (`8` concurrent slots × `262,144` context each, native FP8 E4M3FNUZ weights, BF16 head/embeddings, multimodal vision tower resident):

| Model | Short `B=1` Code (`T=0.0` / `T=0.7`)¹ | Short `B=8` Code (`T=0.0` / `T=0.7`)¹ | Multi-Agent `B=8` Live (`T=0.7+pp`)² | `64k` `B=8` CoW / Indep¹ | `128k` `B=8` CoW (`T=0.7` / `T=1.0+pp`)¹ | `64k`–`128k` `B=8` Hit TTFT¹ | Cold Prefill (`8k` / `64k` / `128k`)¹ | Current HBM3 Footprint² | Cold Boot |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3.8-Flash-Next**<br>*(48L · 512E Top-10 · Hybrid HBM3+RAM 47.7 GiB PLE · Vision · DFlash2)* | **571.9** / **560.0** tok/s | **1,167.1** / **1,067.3** tok/s | **1,069–1,133** *(span)*<br>**1,440.1 tok/s** *(1s peak)* | **936.0–987.0** tok/s | **825.0** / **760.3** tok/s | **53–123 ms** | **21,314** / **21,610** / **20,907** tok/s | **158.1** *(RAM PLE)* / **183.8–184.7 GiB** *(auto +25.5–26.7 GiB PLE HBM3)* | 57.6 s |
| **Qwen4-35B-A3B**<br>*(40L · 256E Top-8 · 19.1 GiB PLE HBM3 · DFlash2 + MTP3 + Lookup T=8)* | **671.7** / **591.7** tok/s | **1,852.6** / **1,831.1** tok/s | **2,133–2,166 tok/s** *(span)* | **1,528.4–1,746.0** tok/s | **1,540.5** / **1,346.7** tok/s | **34–50 ms** | **39,063** / **38,131** / **36,373** tok/s | **106.47 / 191.7 GiB** *(-5.50 GiB ring)* | 24.5 s |

*¹ Fixed-length (`256`–`512` tok/user) controlled sweeps in Sections 2–4 of [BENCHMARKS.md](BENCHMARKS.md) (`benchmark_mi300x_final_{qwen4,flash}.json`), captured on the pre-upgrade resident layout (`112.04 GiB` on Qwen4, `161.32 GiB` `100%`-RAM PLE on Flash-Next). Greedy `T=0.0` at `64k/128k B=8` measures `1,592.8 / 1,501.5 tok/s` (`50.3 / 48.3 ms` hit TTFT) on Qwen4-35B-A3B and `950.3 / 867.7 tok/s` (`100.0 / 122.9 ms` hit TTFT) on Qwen3.8-Flash-Next.*  
*² **Post-Structural `0-ULP` Upgrade & Live Multi-Agent `B=8` Continuous Batching (Section 5 of [BENCHMARKS.md](BENCHMARKS.md), `structural_0ulp_and_live_b8_mi300x.json`):** replacing the paged QSA `raw_key_cache` across all QSA layers (`11 × [131,073, 16, 128]` BF16 = **`5.50 GiB`** on Qwen4; `13 × [65,536, 16, 1, 128]` BF16 = **`3.25 GiB`** on Flash-Next) with a per-slot `[slots, 64, 128]` ring (`11 × [9, 64, 128]` = **`1.55 MiB`** on Qwen4; `13 × [11, 64, 128]` = **`2.23 MiB`** on Flash-Next) directly frees **`5.50 GiB` HBM3** on `Qwen4-35B-A3B` (observed `hipMemGetInfo` resident footprint `112.04 → 106.47 GiB`, `+4.12%` `B=4` decode) and **`3.25 GiB` HBM3** on `Qwen3.8-Flash-Next` (`-10.81%` Tier-2 RAM/PCIe per KV page); default `FLASH_PLE_MODO=auto` (`65,533` QSA pages) promotes **`25.49–26.68 GiB` (`53.5%–56.0%`)** of Flash-Next's PLE table into free HBM3 (`+13.0%` `12.5k` [`12,480`-tok] cold prefill `18,108.5 → 20,463.5 tok/s`, releasing promoted Host RAM via `MADV_DONTNEED`), while `FLASH_PLE_MODO=hbm3` (`<= 22,528` QSA pages + Tier-2) promotes **`47.68 GiB` (`100%`)** for an **`11.69×`** PLE prefill kernel speedup and **`+20.8%`** `12.5k` cold prefill (`21,876.0 tok/s`); and `Block=1024` (`n_split=32`) `0-ULP` `CABECA-PODA` Top-K up to `L <= 16` adds **`+9.83%` decode at `B=4`** (`+6.26%` `B=1` on Qwen4, **`+9.46%`** `B=1` on Flash-Next). In live 8-agent continuous batching (`T=0.7..1.0`, `top_k=20`, native HIP `presence_penalty=0.5..1.5`), simultaneous 8-slot request-span overlap in `metrics.sqlite` sustained **`2,132.9` median / `2,166.2 tok/s` peak** across `171 s` on **`Qwen4-35B-A3B`** (`27,197` `B=8` steps, `mtp_tokens_por_passo = 2.928`, `29.2 ms` min `16.5k` hit TTFT, `80.5%` hit rate, `14.39 GiB` Tier-2 CoW RAM saved) and **`1,069.3` median / `1,133.5 tok/s` peak** across `267 s` on **`Qwen3.8-Flash-Next`** — with **`1,350.0–1,440.1 tok/s`** 1-second live SSE burst peaks in `/api/metrics` (`15,356` `B=8` steps, `mtp_tokens_por_passo = 3.042`, `84.3%` hit rate, `120.30 GiB` Tier-2 CoW RAM saved).*

---

## Benchmark Highlights — Single AMD Instinct MI350X (`gfx950` CDNA4 · 288 GiB HBM3E)

Measured on quiet **single MI350X silicon** (`gfx950` CDNA4, 256 CUs, 287.69 GiB HBM3E @ **`6.87–7.01 TB/s`** sustained pure read, 160 KiB LDS/CU, 251.70 GiB Host RAM, ROCm 10.2, dynamic auto-tuned `sclk_min=2200MHz, ppt0=1000W`) with native CDNA4 `MFMA 16×16×32_bf16` + `16×16×128_f8f6f4` (OCP FP8 `E4M3FN` & hardware `MXFP4 E2M1+E8M0`), `v_cvt_pk_f32_fp8`, Chunkwise WY Strided FP32 GDP (`18.2×`), zero-sync Counting-Sort + XCD-swizzled 3-stage LDS MoE `BM=128×BN=128`, Dual-Stream MoE || Mixer (decode & prefill), DSA SplitKV-MFMA (`11.4×–16.4×`) + Indexer Decode MFMA (`6.2×–16.2×`) + Multi-CTA Parallel LDS Top-K 2048 (`13.49×` at `1M`, `torch.equal` bit-exact), Persistent MoE `BN=64` (`1024×768`/`1024×1024`), GPU Leviathan `δ = 0` sampling inside `459` boot-precaptured HIP Graphs up to `262,144` context (`6.85 s` graph capture; `44.04 s` cold-OS-page-cache boot vs `61.26 s` baseline [`-28.1%`], `34.16 s` with warm OS page cache), Adaptive Deep MTP `3 ↔ 7`, and `139.2 GiB` Tier-2 RAM CoW — see Section 6 of [BENCHMARKS.md](BENCHMARKS.md) for full tables and ELF/ISA attestation (**503 native kernels** across **6 `.so` libraries**, `0` warnings `-Werror`, `0` spill, `0 B` private segment, `0 ds_bpermute`):

| Model (CDNA4 `gfx950`) | `B=1` Code (`T=0.0` / `T=0.7–1.0`) | `B=1` Spec Peak & Step Latency | `B=4` Decode (`tok/s`) | `B=8` Decode (`tok/s` & Step Latency) | Cold Prefill (`tok/s` · TTFT) | Warm Radix TTFT | HBM3E Footprint (of `287.69 GiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mistral5-Flash-422B (MXFP4)**<br>*(52L Wide-Res · 40 GDP-WY + 12 DSA-MFMA · Dual-Stream MoE \|\| Mixer · Persistent MoE `BN=64` · 459 Boot HIP Graphs `<=262k` · `139 GiB` Tier-2 · `8×1M` capable)* | **255.6–256.5** *(Adaptive MTP `3↔7`)* / **239.6** *(Java `mtp3`, `+8.3%`)* | **340.3 tok/s** *(Edit `al=5.38`, **42.2×**)*<br>**8.84 ms** (`T=1`) / **13.88 ms** (`T=4` `16k` → **14.92 ms** `128k`) | **468.6 tok/s**<br>*(4 distinct, MTP3 `T=4`, `117.2/u`)* | **752.3** *(4×2)* / **1,023.0** *(shared, **126.8×**)*<br>**19.49–20.05 ms** (`T=2` `16k`, **1.53–1.57×**) · **21.24 ms** (`64k`) | **14,580** (`16k`, `1.12 s`, **6.16×**)<br>**14,019** (`64k`, `4.67 s`) · **12,989** (`128k`, `10.07 s`) | **56.5 ms**<br>*(`4k`, `0.0e+00` bit-exact)* | **283.71 GiB**<br>*(`3.98 GiB` free w/ full `8×1M` pool; `~229–235 GiB` base · `mistral5.so`, `173` kernels)* |
| **Qwen4-35B-A3B (OCP FP8)**<br>*(40L · 256E Top-8 · DFlash2 + MTP3 + Lookup · `8×1M` capable)* | **731.7** *(3× A/B, `4.89 ms/step`)* / **502.4** | **561.5 tok/s** *(post-64k)*<br>**604.6** *(post-16k)* | **1,857.1** *(controlled)*<br>**1,528.7** *(staggered `1k`)* | **2,371.9** *(controlled wall)*<br>**1,619.1** *(staggered `64k`)* | **42,698** (`8k`, `193 ms`)<br>**51,061** (`64k`, `1,284 ms`) | **~20 ms** *(`B=1`)* | **107.88 GiB**<br>*(`179.80 GiB` free)* |
| **Qwen3.8-Flash-Next (OCP FP8)**<br>*(48L · 512E Top-10 · `PLE=ram` · Vision · `8×512k` capable)* | **511.5** / **528.8 tok/s** | **449.1 tok/s** *(Prose `T=0.0`)*<br>**455.4** *(post-64k)* | **1,183.8** *(controlled)*<br>**1,041.9** *(staggered `1k`)* | **1,789.4** *(decode, **+8.9%**)*<br>**1,480.5** *(wall, **+7.2%**)* | **23,724** (`12.5k`, `527 ms`)<br>**30,289** (`64k`, `2,165 ms`) | **~29–32 ms** *(`B=1`)* | **191.72 GiB**<br>*(`95.96 GiB` free, `-17.6 GiB` vs auto PLE)* |

**Subsequent MI350X upgrades over the December 22, 2026 throughput sweeps above:** the throughput columns in the table above are from the December 22, 2026 baseline sweeps (Sections 6.2 & 6.3 of [BENCHMARKS.md](BENCHMARKS.md)), while Mistral 5's `459`-graph boot metadata, `173`-kernel `mistral5.so` count, and `283.71 GiB` (`3.98 GiB` free) HBM3E footprint reflect the current December 25, 2026 unified build (`503` `gfx950` kernels). On December 24, 2026 (Section 6.4 of [BENCHMARKS.md](BENCHMARKS.md)), a 60k-token conversation returning from host RAM with 3k new tokens reached the first token sooner by 40% on Qwen4, 32% on Qwen3.8-Flash-Next, and 20% on Mistral 5 (and a new 16k prompt by 15%, 10%, and 12%). On December 25, 2026, Round 3 (`G1–G5`, Section 6.5 of [BENCHMARKS.md](BENCHMARKS.md)) added `+19.4% step/s` (`37.55 → 44.84 step/s`) on Mistral 5 `132k B=4` and `+10.6%` / `+5.2%` Tier-2 burst wall `tok/s` on Flash-Next / Qwen4, and the unified Round 3 + Phases 1–3 Anti-Valley/`sc1`-MALL/`32 MiB`-Slab DMA build (Section 6.6 of [BENCHMARKS.md](BENCHMARKS.md)) measured `-28.1%` cold-OS-page-cache Mistral 5 boot (`61.26 → 44.04 s`), `+11.8%` / `+9.6%` wall `tok/s` on Qwen4 `4k/132k B=4` (`+0.2% step/s`, `+3.1%` wall `tok/s` on Mistral 5 `132k B=4`), and `-32.2%` to `+7.8%` `rocprofv3` Round 4 → Round 5 step wall across all 12 `64k/128k` decode windows (`-32.2%` / `-15.6%` on Flash-Next `B=1 64k/128k`, `-18.8%` / `-6.4%` on Qwen4 `B=1 64k/128k`, `-13.0%` / `-15.6%` on Mistral 5 `B=4 64k` / `B=1 128k`, `-10.2%` on Flash-Next `B=4 128k`, `-1.3%` to `-0.0%` on 4 windows, and `+7.8%` on Mistral 5 `B=4 128k`).

---

## Performance Visualizations

### 1. Short-Context Decode Scaling (`B = 1, 2, 4, 8` · Code & Prose · `T = 0.0` & `T = 0.7`)

<p align="center">
  <img src="assets/charts/01_decode_scaling_b1_to_b8.png" alt="REDLINE Decode Scaling B=1 to B=8 on MI300X" width="100%">
</p>

### 2. Long-Context Full-Batch Scaling (`64k` / `128k` CoW & Independent Slots) & Per-User Interactivity

<p align="center">
  <img src="assets/charts/02_long_context_64k_128k_cow.png" alt="REDLINE 64k and 128k Long Context B=8 Scaling" width="100%">
</p>

### 3. Live `rocprofv3` Silicon Trace (10 µs HBM3 Window · `97.4%` GPU Busy)

<p align="center">
  <img src="assets/charts/03_hbm3_10us_trace_b1.png" alt="REDLINE 10us HBM3 Bandwidth and Active CTAs Trace" width="100%">
</p>

### 4. Cold Prefill Throughput & Native ELF/ISA Attestation (`455` Kernels Across All `5` `.so` Libraries)

<p align="center">
  <img src="assets/charts/04_prefill_and_elf_attestation.png" alt="REDLINE Cold Prefill and ELF Attestation" width="100%">
</p>

---

## Core Architecture Highlights

1. **Full-Step Mega-Graphs (`B = 1..8`, Greedy & `T > 0` Mixed Batches + Native HIP `presence_penalty`):** Zero-padding batch buckets (`1..8`) with zero framework ops inside captured graphs, sharded 8× native GPU `presence_penalty` + Leviathan K3 exact sampling, 1-pass fused `out_proj + hc_injetar` (`L = 17..32`), 1-wave skinny FP8 GEMMs (`L = 9..32`), lazy top-2 MoE routing, and 9-barrier Flash-Next GDN (`0-ULP` bit-exact).
2. **CoW-Aware Sparse QSA Top-512 at Full Batch (`B = 8`, `64k`–`128k`):** Shared-page deduplicating indexer, 8-shard vectorized `uint4` Radix Top-512 selection, and XCD-8 L2-local Split-KV sustaining **`1,347–1,746 tok/s`** (`168–218 tok/s/u` steady-state `Agg/B`, `222–273 tok/s/u` per-user mean, `34–50 ms` hit TTFT) on Qwen4-35B-A3B and **`760–987 tok/s`** (`95–123 tok/s/u` steady-state `Agg/B`, `127–162 tok/s/u` per-user mean, `53–123 ms` hit TTFT) on Qwen3.8-Flash-Next across `>1.04M` logical context tokens (`8 × 131k` CoW slots) and `~523k` distinct physical KV tokens (`64k B=8` Independent).
3. **Exact `δ = 0` GPU Speculative Sampling & `0-ULP` `CABECA-PODA` Top-K Pruning (`L <= 16`):** Exact INT8 upper-bound vocabulary pruning (`16 waves/CTA`, `Block = 1024`, `40.1 KiB` LDS, `n_split = 32` for `1 <= top_k <= 64` at `T > 0` up to `L <= 16` on Qwen4 — **`+9.83%` at `B=4`**, **`+6.26%` at `B=1`** — and `L <= 8` on Flash-Next — **`+9.46%` at `B=1`** — with fused `presence_penalty` and `-Inf` `0xFF80` fast-skip) + LDS-parallelized 16-bit BF16 histogram & 53-bit `double` monotonic prefix-max partition (`top_k`, `top_p`, `min_p`, deterministic lowest-index tie-breaking) for both **Leviathan** and **Sun et al. Block Verification** directly inside HIP Graphs.
4. **DFlash2 Block-Diffusion Speculation (`B <= 2`, Auto-Probed on Both Models):** Native 5-layer HIP Graph draft with MFMA `16×16×16` SWA-2048 attention, zero-copy INT8 exact `PODA-2` Top-16, circular SWA-2048 rewind with end-of-turn tap flush, and 1-step unbiased probe (`FLASH_DFLASH2=auto`, `MK_QWEN4_DFLASH2=auto`, `*_DFLASH2_SONDA_1PASSO=1`) + MTP3-relative adaptive hysteresis (`AL_MIN=2.7/2.8`, `1.15× MTP3` floor `2.25`, `24->48->96` exponential backoff) preventing prose slowdown while accelerating structured/code generation.
5. **Per-Slot Circular QSA Tail (`-5.50 GiB` / `-3.25 GiB` Ring HBM3), `HBM3 + RAM` PLE on MI300X & MALL 256 MiB Non-Temporal Shield:** Replacing paged historical `raw_key_cache` across all QSA layers (`11 × [131,073, 16, 128]` = **`5.50 GiB`** on Qwen4; `13 × [65,536, 16, 1, 128]` = **`3.25 GiB`** on Flash-Next) with a race-free per-slot `[slots, 64, 128]` ring buffer (`1.55 MiB` on Qwen4, `2.23 MiB` on Flash-Next) shrinks Tier-2 KV pages by **`-10.81%`** and brings Qwen4's observed `hipMemGetInfo` resident footprint from `112.04 GiB` down to **`106.47 GiB`**; On MI300X, Flash-Next `FLASH_PLE_MODO=auto` (`65,533` QSA pages) promotes **`53.5%–56.0%` (`25.5–26.7 GiB`)** of the PLE Engram table into free HBM3 (**`+13.0%`** `12.5k` cold prefill) while `FLASH_PLE_MODO=hbm3` (`<= 22,528` QSA pages + Tier-2) promotes **`100%` (`47.7 GiB`)** (**`11.69×`** PLE prefill gather speedup, **`+20.8%`** `12.5k` cold prefill), returning promoted Host RAM via `madvise(MADV_DONTNEED)`; MI350X keeps the whole table in host RAM and leaves the HBM3E to the KV cache; paired with zero-copy Fork `CoW`, `O(removed)` suffix-lookup rollback/clone, static non-temporal enforcement (`__builtin_nontemporal_load` across `93` streaming `grid_m=1` weight kernels), `4 GiB` pre-warmed pinned host slabs (`up to 133.5 GiB` Tier-2 KV cache), and anti-Head-of-Line short-prefill prioritization.

---

## Documentation

- [**DEPLOY.md**](DEPLOY.md) — Step-by-step zero-to-serving installation for bare MI300X and MI350X Linux servers (3-command quick launch, `systemd` production units, model downloads, and live model switching).
- [**ARCHITECTURE.md**](ARCHITECTURE.md) — CDNA3 (`gfx942`) architecture, XCD-8 L2 & 256 MiB MALL locality, MFMA/LDS layouts, Mega-Graph anatomy, and hardware design principles.
- [**BENCHMARKS.md**](BENCHMARKS.md) — Complete reproducible tables for `B = 1, 2, 4, 8`, short & `64k/128k` CoW/Independent contexts, cold prefill, and ELF/ISA stats.
- [**NUMERICAL-CONTRACT.md**](NUMERICAL-CONTRACT.md) — Lossless FP8/BF16 contract, `δ = 0` sampling & `0-ULP` `CABECA-PODA` guarantees, and same-frame per-tensor ULP attestation across `125.8k` context.

---

## Requirements & Quickstart

- **GPU:** AMD Instinct MI300X (`gfx942`, 192 GiB HBM3) or AMD Instinct MI350X (`gfx950`, 288 GiB HBM3E, required for `Mistral5-Flash-422B` MXFP4 and `8×512k`/`8×1M` profiles)
- **ROCm:** 10.2 (`hipcc`, `llvm-readobj`, `llvm-objdump`, `rocprofv3`)
- **Host:** Linux x86_64 (Ubuntu 24.04 validated), Python 3.11+, PyTorch (ROCm 10.2), >= 128 GiB Host RAM (236–252 GiB recommended for Flash-Next 47.7 GiB PLE + Tier-2 RAM cache)

```bash
# 1. Bootstrap venv, install Python deps, compile native gfx942 or gfx950 libraries (auto-detected), and enforce the ELF/ISA gate
./deploy/install.sh --models-dir /srv/redline/models

# 2. Download the weights: flash, qwen4, or mistral5 on MI350X (+ optional DFlash2 draft checkpoint for B <= 2)
./deploy/download_models.sh --model flash --dir /srv/redline/models --with-dflash2

# 3. Launch the standalone worker + OpenAI/Anthropic HTTP API server in one command (--core auto-detects build/gfx942 or build/gfx950)
./.venv/bin/python -m redline serve \
  --model /srv/redline/models/qwen3.8-flash-next-fp8 \
  --dflash2-path /srv/redline/models/dflash2/qwen38-flash-next-incoai \
  --slots 8 --max-context 262144 --port 8080

# 4. (Optional) Run the CPU-only server & contract tests (no GPU required)
CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" \
  PYTHONPATH=. pytest -q tests/test_server_anthropic.py tests/test_server_openai.py tests/test_cli_zero_to_serving.py tests/test_mistral5_mxfp4_gfx950.py
```

The OpenAI and Anthropic APIs, the dashboard and the web chat come from the [`llm-http-server`](https://pypi.org/project/llm-http-server/) package, which `install.sh` installs from PyPI with the other Python dependencies. After a `git pull`, install the dependencies again: see [Updating](DEPLOY.md#updating). [CHANGELOG.md](CHANGELOG.md) lists what changes in each version.

For full production `systemd` setup (`redline-clock-gfx`, `redline-worker`, `redline-server`) and live model switching (`Qwen3.8-Flash-Next` ↔ `Qwen4-35B-A3B` ↔ `Mistral5-Flash-422B` on MI350X), see [**DEPLOY.md**](DEPLOY.md).

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
