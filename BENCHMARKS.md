# REDLINE — AMD Instinct MI300X & MI350X Definitive Benchmarks

> **Measured & Evidence Artifacts:**  
> - **Sections 1 & 5 (MI300X `gfx942` with Structural `0-ULP` Package):** December 18, 2026 (`benchmarks/evidence/mi300x/elf_stats_final_mi300x.json` + `structural_0ulp_and_live_b8_mi300x.json`)  
> - **Sections 2–4 (MI300X Controlled Fixed-Length Baseline Sweeps, Pre-Section-5 Upgrade):** `benchmarks/evidence/mi300x/benchmark_mi300x_final_{qwen4,flash}.json` (captured on the pre-upgrade resident layout: `112.04 GiB` HBM3 on Qwen4, `161.32 GiB` `100%`-RAM PLE on Flash-Next)  
> - **Sections 6.2 & 6.3 (MI350X `gfx950` CDNA4 — Qwen4, Flash-Next & Mistral 5 Flash MXFP4, previous version):** December 22, 2026 (`mi350x_bench_qwen4_cdna4.json`, `mi350x_bench_flash_cdna4_ram.json`, `cycle6_results.json`, and 3× isolated Qwen4 `B=1` Code A/B; these files are not in this repository)  
> - **Sections 6.1 & 6.4 (MI350X, current version):** December 24, 2026 (`benchmarks/evidence/mi350x/`, and the ELF/ISA gate that `deploy/install.sh` runs)  
> **Hardware:**  
> - **MI300X (`gfx942` CDNA3):** 304 CUs, 192 GiB HBM3 @ 5.3 TB/s, 64 KiB LDS/CU, 235.95 GiB Host RAM, 20 vCPUs, ROCm 10.2  
> - **MI350X (`gfx950` CDNA4):** 256 CUs, 287.69 GiB HBM3E, 160 KiB LDS/CU, 251.70 GiB Host RAM, 24 vCPUs, ROCm 10.2  
> **Stack:** 100% Native Custom HIP Kernels + Full-Step HIP Graphs (`Occ = 4`) — zero vLLM, zero SGLang, zero aiter, zero lossy shortcuts  
> **Precision:** Original checkpoint formats: FP8 (`E4M3FNUZ` on CDNA3 / OCP `E4M3FN` on CDNA4), Hardware MXFP4 (`E2M1 + E8M0` on CDNA4 for `Mistral5-Flash-422B`), and BF16 (`δ = 0` Leviathan / Sun et al. Block Verification + `0-ULP` `CABECA-PODA` Top-K at `T > 0` + native HIP `presence_penalty`)

---

## 1. Native HIP Kernel, ELF / ISA & MALL 256 MiB Attestation (`gfx942`, ROCm 10.2)

Compiled with `-O3 -shared -fPIC --offload-arch=gfx942 -Wall -Wextra -Werror -Wno-unused-parameter -std=c++17` (**`0` warnings**) and audited via `redline/tools/elf_audit.py` (`llvm-readobj --notes` + `llvm-objdump -d --mcpu=gfx942`) and `redline/tools/mall_audit.py`:

| Binary | Size | Native Kernels | Max VGPR | Max AGPR | Max SGPR | Max LDS | VGPR/SGPR Spill | Private Seg | `ds_bpermute_b32` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `flash_decode.so` | 1,312.6 KB | **148** | **126** *(reg Occ=4)* | **0** | 100 | 64 KiB | **0 / 0** | **0 B** | **0** |
| `qwen4_decode.so` | 1,553.6 KB | **173** | **128** *(reg Occ=4)* | **0** | 106 | 64 KiB | **0 / 0** | **0 B** | **0** |
| `dflash2_draft.so` | 390.7 KB | **45** | **124** *(reg Occ=4)* | **0** | 105 | 64 KiB | **0 / 0** | **0 B** | **0** |
| `prefill.so` | 644.6 KB | **84** | `<= 128` *(hot)*¹ | 82 | 95 | 16.3 KiB | **0 / 0** | **0 B** | **5** *(aux)*¹ |
| `speculative_tree.so` | 177.6 KB | **5** | 338 *(tree/lookup)*¹ | 82 | 68 | 2.8 KiB | **0 / 0** | **0 B** | 2 *(aux)*¹ |
| **Total Engine (All 5 `.so`)** | **4,079.1 KB** | **455** | **100% <=128 VGPR Decode** | **0** *(decode)* | — | `<= 64 KiB` | **0 / 0** | **0 B** | **0** *(decode)* |

¹ *`prefill.so` and `speculative_tree.so` retain auxiliary multi-stage prefill and tree/lookup verification kernels up to `338 VGPR` / `82 AGPR` with **`0` spill** and **`0 B` private segment** across all **455** compiled kernels; all **366** Mega-Graph decode/draft kernels across `flash_decode.so` (`148`), `qwen4_decode.so` (`173`), and `dflash2_draft.so` (`45`) strictly enforce `<= 128 VGPR` (CDNA3 register occupancy ceiling `Occ = 4`), `0 AGPR` extra overflow, `<= 64 KiB` LDS, `0` spill, `0 B` private segment, and `0` `ds_bpermute_b32`/`ds_permute_b32`. In addition, the static MALL 256 MiB cache-bypass gate (`redline/tools/mall_audit.py`) audits all `298` `__global__` HIP kernels (`93` non-temporal streaming `grid_m=1` weight kernels enforced via `VIOLACAO_PESO_STREAMING_SEM_NT`, `8` temporal `grid_m>1` 2D/split-L kernels, `14` MALL-resident `<1 GiB` draft / sparse-row gather / generic multi-`L` fallback kernels, **`0` violations**).*

---

## 2. Cold Prefill Performance (`0%` Prefix Cache Reuse, `8 × 262,144`)

| Model | Context Bucket | Prompt Tokens | Run 1 TTFT | Run 2 TTFT | Best TTFT | Prefill Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3.8-Flash-Next** | **8k** | 8,192 | 473.28 ms | 384.34 ms | **384.34 ms** | **21,314.4 tok/s** |
| **Qwen3.8-Flash-Next** | **64k** | 65,536 | 3,144.11 ms | 3,032.69 ms | **3,032.69 ms** | **21,609.8 tok/s** |
| **Qwen3.8-Flash-Next** | **128k** | 131,072 | 6,277.80 ms | 6,269.20 ms | **6,269.20 ms** | **20,907.3 tok/s** |
| **Qwen4-35B-A3B** | **8k** | 8,192 | 210.49 ms | 209.71 ms | **209.71 ms** | **39,063.3 tok/s** |
| **Qwen4-35B-A3B** | **64k** | 65,536 | 1,718.73 ms | 1,722.33 ms | **1,718.73 ms** | **38,130.5 tok/s** |
| **Qwen4-35B-A3B** | **128k** | 131,072 | 3,603.57 ms | 3,607.82 ms | **3,603.57 ms** | **36,372.8 tok/s** |

---

## 3. Short-Context English Decode (`512` tokens/user, `B = 1, 2, 4, 8`, `T = 0.0` & `T = 0.7`)

> **Metric Definitions (Sections 3 & 4):**
> - **`Decode Agg (tok/s)`**: `total_out_tokens / (max_end - min_first_tok)` across the batch window (`≈ B × Eff. AL / ms_per_step`). Steady-state per-user rate with all `B` slots active is `Decode Agg / B`.
> - **`Per-User Mean (tok/s/u)`**: arithmetic mean of each individual request's decode rate `out_i / (end_i - first_tok_i)` across the `B` concurrent users. Because speculative acceptance varies stochastically per request in fixed-length runs (`256` or `512` tokens), faster users finish earlier while remaining stragglers drain at smaller batch size (`B -> 1`), making `Per-User Mean` higher than the `Decode Agg / B` batch floor for `B > 1`.

### 3.1 Qwen3.8-Flash-Next (`161.32 GiB` Pre-Upgrade Baseline [`100%` RAM PLE, Paged `raw_key`] · Cold Boot `57.6 s` · DFlash2 `auto` `B <= 2`; upgraded to `183.80–184.74 GiB` Auto-Hybrid PLE in §5)

| Domain | Batch | Temp | Decode Agg (tok/s) | Per-User Mean (tok/s/u) | Wall Agg (tok/s) | ms/step | TTFT (ms) | Eff. AL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Code** | **B=1** | `0.0` | **571.93** | **575.74** | **546.57** | **8.69** | 41.5 | **4.97** |
| **Code** | **B=1** | `0.7` | **560.00** | **566.84** | **537.23** | **9.24** | 38.8 | **5.17** |
| **Code** | **B=2** | `0.0` | **547.60** | **329.64** | **536.44** | **12.72** | 58.9 | **3.48** |
| **Code** | **B=2** | `0.7` | **552.88** | **334.08** | **540.82** | **12.35** | 72.4 | **3.41** |
| **Code** | **B=4** | `0.0` | **641.94** | **269.59** | **633.51** | **18.88** | 326.9 | **3.03** |
| **Code** | **B=4** | `0.7` | **828.25** | **241.57** | **792.33** | **13.44** | 114.8 | **2.78** |
| **Code** | **B=8** | `0.0` | **1,167.14** | **179.29** | **1,132.61** | **19.72** | 112.9 | **2.88** |
| **Code** | **B=8** | `0.7` | **1,067.31** | **164.15** | **1,037.06** | **20.09** | 116.1 | **2.68** |
| **Prose** | **B=1** | `0.0` | **327.68** | **328.06** | **304.87** | **7.74** | 116.9 | **2.54** |
| **Prose** | **B=1** | `0.7` | **292.89** | **293.76** | **274.68** | **8.13** | 115.9 | **2.38** |
| **Prose** | **B=2** | `0.0` | **481.46** | **262.00** | **457.47** | **10.74** | 114.7 | **2.59** |
| **Prose** | **B=2** | `0.7` | **422.70** | **234.05** | **403.96** | **11.70** | 114.0 | **2.47** |
| **Prose** | **B=4** | `0.0` | **756.78** | **216.34** | **726.30** | **12.95** | 115.2 | **2.45** |
| **Prose** | **B=4** | `0.7` | **714.71** | **202.00** | **687.83** | **13.15** | 117.4 | **2.35** |
| **Prose** | **B=8** | `0.0` | **1,019.96** | **150.71** | **992.61** | **19.12** | 115.4 | **2.44** |
| **Prose** | **B=8** | `0.7` | **962.04** | **140.23** | **938.81** | **19.27** | 112.8 | **2.32** |

### 3.2 Qwen4-35B-A3B (`112.04 GiB` Pre-Upgrade Baseline [Paged `raw_key`] · Cold Boot `24.5 s` · DFlash2 `auto` + MTP3 + Lookup `T=8`; `106.47 GiB` post-upgrade in §5)

| Domain | Batch | Temp | Decode Agg (tok/s) | Per-User Mean (tok/s/u) | Wall Agg (tok/s) | ms/step | TTFT (ms) | Eff. AL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Code** | **B=1** | `0.0` | **671.65** | **670.61** | **649.90** | **4.79** | 25.5 | **3.22** |
| **Code** | **B=1** | `0.7` | **591.67** | **591.94** | **572.16** | **5.34** | 29.5 | **3.16** |
| **Code** | **B=2** | `0.0` | **1,050.51** | **554.84** | **1,022.15** | **6.21** | 36.1 | **3.26** |
| **Code** | **B=2** | `0.7` | **932.68** | **500.54** | **909.23** | **6.42** | 49.2 | **2.99** |
| **Code** | **B=4** | `0.0` | **996.99** | **389.41** | **980.98** | **10.22** | 181.8 | **2.55** |
| **Code** | **B=4** | `0.7` | **1,312.18** | **378.74** | **1,261.01** | **8.30** | 64.9 | **2.72** |
| **Code** | **B=8** | `0.0` | **1,852.61** | **290.23** | **1,801.33** | **11.00** | 75.0 | **2.55** |
| **Code** | **B=8** | `0.7` | **1,831.09** | **281.90** | **1,777.84** | **11.41** | 72.7 | **2.61** |
| **Prose** | **B=1** | `0.0` | **505.16** | **504.33** | **472.18** | **4.59** | 70.8 | **2.32** |
| **Prose** | **B=1** | `0.7` | **463.54** | **465.55** | **435.55** | **4.85** | 71.0 | **2.25** |
| **Prose** | **B=2** | `0.0` | **789.24** | **415.95** | **749.29** | **5.92** | 70.5 | **2.34** |
| **Prose** | **B=2** | `0.7` | **726.61** | **384.18** | **692.01** | **6.00** | 70.6 | **2.18** |
| **Prose** | **B=4** | `0.0` | **1,093.39** | **300.16** | **1,056.99** | **7.80** | 67.6 | **2.13** |
| **Prose** | **B=4** | `0.7` | **1,004.88** | **293.10** | **974.17** | **7.66** | 65.2 | **1.93** |
| **Prose** | **B=8** | `0.0` | **1,572.02** | **232.15** | **1,535.89** | **10.02** | 64.2 | **1.97** |
| **Prose** | **B=8** | `0.7` | **1,531.77** | **227.31** | **1,496.19** | **10.36** | 67.7 | **1.98** |

---

## 4. Long-Context Full-Batch Decode (`64k` & `128k`, `256` tokens/user, CoW & Independent Slots)

*`B=1 T=0.0` starts completely cold (`0%` cache reuse); subsequent `T=0.7`, `T=1.0 + pp=0.5`, and `B=2/4/8` CoW runs exercise zero-copy Copy-on-Write (`CoW`) shared-prefix caching (`~99.9%` prefix hit) with zero-eviction CoW fork checkpoints, `O(removed)` suffix-lookup rollback, CoW-aware QSA sparse attention (Top-512), 8-shard radix selection, XCD-8 Split-KV, and native HIP `presence_penalty`. `64k Indep` warms 8 distinct independent slots (`~523k` unique active KV tokens across the batch).*

### 4.1 Qwen4-35B-A3B (`64k` & `128k`)

| Context | Mode | Batch | Sampling | Prompt Tokens | Decode Agg (tok/s) | Agg / B (tok/s/u) | Per-User Mean (tok/s/u) | ms/step | TTFT (ms) | Eff. AL |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **64k** | Cold | **B=1** | `T=0.0` | 65,400 | **746.86** | 746.9 | **758.54** | **5.53** | 1,870.4 *(cold)* | **4.13** |
| **64k** | CoW Hit | **B=1** | `T=0.7` | 65,416 | **483.68** | 483.7 | **489.33** | **5.46** | **33.4** *(hit)* | **2.64** |
| **64k** | CoW Hit | **B=2** | `T=0.7` | 65,416 | **777.11** | 388.6 | **427.83** | **7.24** | **55.9** *(hit)* | **2.81** |
| **64k** | CoW Hit | **B=4** | `T=0.7` | 65,416 | **1,044.84** | 261.2 | **317.90** | **10.10** | **67.1** *(hit)* | **2.64** |
| **64k** | CoW Hit | **B=8** | `T=0.0` | 65,416 | **1,592.77** | 199.1 | **265.36** | **12.73** | **50.3** *(hit)* | **2.54** |
| **64k** | CoW Hit | **B=8** | `T=0.7` | 65,416 | **1,745.99** | 218.2 | **272.93** | **12.22** | **35.5** *(hit)* | **2.67** |
| **64k** | CoW Hit | **B=8** | `T=1.0, pp=0.5` | 65,416 | **1,641.42** | 205.2 | **255.98** | **11.88** | **35.6** *(hit)* | **2.44** |
| **64k** | **Indep (523k KV)** | **B=8** | `T=1.0, pp=0.5` | 65,416 | **1,528.40** | 191.1 | **247.22** | **11.36** | **34.0** *(hit)* | **2.17** |
| **128k** | Cold | **B=1** | `T=0.0` | 131,000 | **673.09** | 673.1 | **689.48** | **5.59** | 4,372.9 *(cold)* | **3.77** |
| **128k** | CoW Hit | **B=1** | `T=0.7` | 131,016 | **482.50** | 482.5 | **488.62** | **5.90** | **31.0** *(hit)* | **2.84** |
| **128k** | CoW Hit | **B=2** | `T=0.7` | 131,016 | **731.97** | 366.0 | **400.95** | **7.36** | **51.9** *(hit)* | **2.70** |
| **128k** | CoW Hit | **B=4** | `T=0.7` | 131,016 | **986.99** | 246.7 | **309.58** | **10.17** | **61.9** *(hit)* | **2.51** |
| **128k** | CoW Hit | **B=8** | `T=0.0` | 131,016 | **1,501.49** | 187.7 | **263.43** | **12.99** | **48.3** *(hit)* | **2.44** |
| **128k** | CoW Hit | **B=8** | `T=0.7` | 131,016 | **1,540.50** | 192.6 | **244.72** | **12.66** | **37.3** *(hit)* | **2.44** |
| **128k** | CoW Hit | **B=8** | `T=1.0, pp=0.5` | 131,016 | **1,346.67** | 168.3 | **221.51** | **11.70** | **37.6** *(hit)* | **1.97** |

### 4.2 Qwen3.8-Flash-Next (`64k` & `128k` · DFlash2 `B <= 2`, MTP3 `B >= 3`)

| Context | Mode | Batch | Sampling | Prompt Tokens | Decode Agg (tok/s) | Agg / B (tok/s/u) | Per-User Mean (tok/s/u) | ms/step | TTFT (ms) | Eff. AL |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **64k** | Cold | **B=1** | `T=0.0` | 65,400 | **495.20** | 495.2 | **500.06** | **10.14** | 3,307.1 *(cold)* | **5.02** |
| **64k** | CoW Hit | **B=1** | `T=0.7` | 65,415 | **411.81** | 411.8 | **411.99** | **9.71** | **52.1** *(hit)* | **4.00** |
| **64k** | CoW Hit | **B=2** | `T=0.7` | 65,415 | **495.71** | 247.9 | **298.11** | **17.21** | **97.6** *(hit)* | **4.27** |
| **64k** | CoW Hit | **B=4** | `T=0.7` | 65,415 | **596.10** | 149.0 | **194.21** | **17.18** | **120.5** *(hit)* | **2.56** |
| **64k** | CoW Hit | **B=8** | `T=0.0` | 65,415 | **950.26** | 118.8 | **162.18** | **23.43** | **100.0** *(hit)* | **2.78** |
| **64k** | CoW Hit | **B=8** | `T=0.7` | 65,415 | **935.99** | 117.0 | **149.33** | **21.88** | **71.6** *(hit)* | **2.56** |
| **64k** | CoW Hit | **B=8** | `T=1.0, pp=0.5` | 65,415 | **948.04** | 118.5 | **150.10** | **22.04** | **71.3** *(hit)* | **2.61** |
| **64k** | **Indep (523k KV)** | **B=8** | `T=1.0, pp=0.5` | 65,415 | **986.97** | 123.4 | **153.72** | **19.76** | **52.9** *(hit)* | **2.44** |
| **128k** | Cold | **B=1** | `T=0.0` | 131,000 | **504.25** | 504.3 | **522.23** | **9.96** | 7,430.9 *(cold)* | **5.02** |
| **128k** | CoW Hit | **B=1** | `T=0.7` | 131,015 | **352.72** | 352.7 | **353.75** | **10.22** | **56.2** *(hit)* | **3.61** |
| **128k** | CoW Hit | **B=2** | `T=0.7` | 131,015 | **490.10** | 245.1 | **293.09** | **20.48** | **108.3** *(hit)* | **5.02** |
| **128k** | CoW Hit | **B=4** | `T=0.7` | 131,015 | **591.12** | 147.8 | **186.81** | **17.15** | **132.5** *(hit)* | **2.54** |
| **128k** | CoW Hit | **B=8** | `T=0.0` | 131,015 | **867.70** | 108.5 | **148.84** | **26.52** | **122.9** *(hit)* | **2.88** |
| **128k** | CoW Hit | **B=8** | `T=0.7` | 131,015 | **824.98** | 103.1 | **135.26** | **23.87** | **103.8** *(hit)* | **2.46** |
| **128k** | CoW Hit | **B=8** | `T=1.0, pp=0.5` | 131,015 | **760.32** | 95.0 | **127.21** | **24.49** | **104.2** *(hit)* | **2.33** |

> *Raw machine-readable evidence files for Sections 1–4 are published under [`benchmarks/evidence/mi300x/`](benchmarks/evidence/mi300x/) (captured prior to the structural `0-ULP` memory/PLE/Top-K `L<=16` upgrade below, which adds zero numerical drift and strictly improves HBM3 headroom, prefill, and `B=1..4` Top-K throughput).*

---

## 5. Structural `0-ULP` Zero-ALU-Overhead Package (Quiet-Silicon A/B on MI300X)

Measured head-to-head on quiet MI300X silicon (`gfx942`, ROCm 10.2, `0-ULP` bit-exact parity across all 4 components):

### 5.1 Per-Slot Circular QSA `raw_key_cache` (`[slots, 64, 128]`) & Hybrid `HBM3 + Host RAM` PLE

| Model & Configuration | HBM3 Used (of `191.69 GiB`) | QSA `raw_key_cache` HBM3 | PLE Placement (`HBM3` / `Host RAM`) | Tier-2 KV Page Size | `12.5k` (`12,480` tok) Cold Prefill (`tok/s` / TTFT) | Decode Impact (Same-Run A/B) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen4-35B-A3B** — Paged `raw_key_cache` *(baseline, `11` QSA layers)* | `112.04 GiB` | `5.50 GiB` | `19.07 GiB` / `0 GiB` | `416,768 B` | — | `1,074.5 tok/s` (`B=4` MTP3) |
| **Qwen4-35B-A3B** — **Circular Tail (`QWEN4_RAW_KEY_CAUDA_SLOT=1`, default)** | **`106.47 GiB`** *(**-5.57 GiB** obs.²)* | **`1.55 MiB`** *(**-5.50 GiB**)* | `19.07 GiB` / `0 GiB` | **`371,712 B`** *(**-10.81%**)* | `0-ULP` bit-exact | **`1,118.8 tok/s`** *(**+4.12%**, `B=4`)* |
| **Qwen3.8-Flash-Next** — Paged `raw_key` + `100%` RAM PLE *(baseline, `13` QSA layers, `65,533` pags)* | `161.32 GiB` | `3.25 GiB` | `0 GiB` / `47.68 GiB` | `492,544 B` | `18,108.5 tok/s` (`689.2 ms`) | `458.3 tok/s` (`B=1` MTP3) |
| **Qwen3.8-Flash-Next** — **Circular Tail + `FLASH_PLE_MODO=auto` (`65,533` pags, default)** | **`183.80–184.74 GiB`** *(uses free HBM3)* | **`2.23 MiB`** *(**-3.25 GiB**)* | **`25.49–26.68 GiB` (`53.5%–56.0%`)** / **`21.00–22.20 GiB`**¹ | **`439,296 B`** *(**-10.81%**)* | **`20,463.5 tok/s`** (`609.9 ms`, **+13.0%**) | **`467.1 tok/s`** *(**+1.92%**, `B=1`)* |
| **Qwen3.8-Flash-Next** — **Circular Tail + `100%` HBM3 PLE (`FLASH_PLE_MODO=hbm3`, `<= 22,528` QSA pags + Tier-2)** | **`184.40 GiB`** | **`2.23 MiB`** *(**-3.25 GiB**)* | **`47.68 GiB` (`100%`)** / **`0 GiB`**¹ | **`439,296 B`** *(**-10.81%**)* | **`21,876.0 tok/s`** (`570.5 ms`, **+20.8%**) | PLE kernel: **`11.69×`** prefill (`1,270.7 → 108.7 µs`), **`1.44×`** decode (`6.10 → 4.24 µs`) |

¹ *Promoted PLE pages in anonymous `mmap` are immediately returned to the Linux kernel via `madvise(MADV_DONTNEED)` (`-25.49 GiB` to `-47.68 GiB` Host RSS), preserving `~98.6–100.3 GiB` of Tier-2 pinned KV RAM budget on a `236 GiB` host.*  
² *Exact `raw_key_cache` tensor allocation math (`redline/engine/qwen4_engine.py:3677-3684`, `redline/engine/flash_next_engine.py:5307-5315`): `Qwen4-35B-A3B` has `11` QSA layers (`10` target + `1` MTP draft) × `[131,073, 16, 128]` BF16 = `5,905,625,088 B` (**`5.50 GiB`**) replaced by `11 × [9, 64, 128]` BF16 = `1,622,016 B` (**`1.55 MiB`**, saving **`-5.50 GiB`** in QSA tensors plus **`-7.5 MiB`** on the `-10.81%` smaller `61.7 MiB` Tier-2 HBM3 staging buffer; the remaining `~0.06 GiB` in the observed `112.04 → 106.47 GiB` `hipMemGetInfo` daemon footprint is PyTorch `CUDACachingAllocator` reserved-pool variation across startup/HIP Graph capture). `Qwen3.8-Flash-Next` has `13` QSA layers (`12` target + `1` MTP draft) × `[65,536, 16, 1, 128]` BF16 = `3,489,660,928 B` (**`3.25 GiB`**) replaced by `13 × [11, 64, 128]` BF16 = `2,342,912 B` (**`2.23 MiB`**, saving **`-3.25 GiB`**).*

### 5.2 `0-ULP` `CABECA-PODA` Top-K Pruning (`Block = 1024`, `16 waves/CTA`, `n_split = 32`, `T = 0.7, top_k = 20, pp = 0.5`)

| Model | Default `MAX_L` | `L = 4` (`B=1` MTP3) Kernel / E2E | `L = 8` (`B=2` MTP3) Kernel | `L = 12` (`B=3` MTP3) Kernel | `L = 16` (`B=4` MTP3) Kernel / E2E | Surviving Vocab Tiles |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen4-35B-A3B** (`H = 2,048`) | **`L <= 16`** | **`1.30×`** (`273.8 → 209.9 µs`) / **`+6.26%`** (`354.9 → 377.1 tok/s`) | **`1.29×`** (`308.2 → 239.8 µs`) | **`1.06×`** (`314.9 → 296.0 µs`) | **`1.05×`** (`318.8 → 302.5 µs`) / **`+9.83%`** (`839.3 → 921.8 tok/s`) | **`0.86%–1.00%`** |
| **Qwen3.8-Flash-Next** (`H = 2,560`) | **`L <= 8`** | **`1.38×`** (`345.4 → 250.6 µs`) / **`+9.46%`** (`244.1 → 267.2 tok/s`) | **`1.31×`** (`381.0 → 291.5 µs`) | `1.18×` (`379.6 → 320.5 µs`) | *(hands off to 1-pass MFMA at `L > 8`)* | **`1.37%–1.43%`** |

### 5.3 Live Multi-Agent `B = 8` Continuous-Batching Production Bursts (`8 × 262,144`, Post-Structural `0-ULP` Upgrade)

Measured on live MI300X production serving ([`benchmarks/evidence/mi300x/structural_0ulp_and_live_b8_mi300x.json`](benchmarks/evidence/mi300x/structural_0ulp_and_live_b8_mi300x.json): `/v1/messages` & `/v1/chat/completions`, `8 × 262,144` profile, anti-Head-of-Line short/cache-hit admission, Fork H2H zero-copy `CoW`, `ckpts_multi`, Tier-2 pinned host RAM CoW deduplication, native HIP `presence_penalty` inside Full-Step HIP Graphs, circular `[slots, 64, 128]` QSA `raw_key_cache`, and `FLASH_PLE_MODO=auto` Hybrid PLE):

| Model & Active Resident Layout | Completed Workload Snapshot (`Prompts` / `Generated`) | Sampling (`T` / `top_k` / `pp`) | `B = 8` Full-Batch Steps | Speculative Acceptance (`MTP3` / `DFlash2` / `Lookup T=8`) | `B = 8` Overlap Span¹ (`Median` / `Peak` `tok/s`) | 1s Live SSE Peak² (`tok/s`) | Per-Slot Mean / `B=1` Peak (`tok/s/u`) | Prefix Cache Hit Rate & Reused Tokens | Tier-2 CoW RAM Dedup Saved & Evictions |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen4-35B-A3B**<br>*(`106.47 GiB` HBM3 · `19.07 GiB` PLE HBM3 · `131,072` QSA pages)* | **123 reqs** (`100` `200`, `23` `499`, `0` `500`)<br>`2.63M` prompt (`28–53,164`)<br>`598.1k` out (up to `32,000`/req) | `T=0.7..1.0`<br>`top_k=20`<br>`pp=0.5..1.5` | **27,197** `B=8`<br>(`30,159` `B=7..8`) | **2.928** MTP3<br>**3.095** DFlash2<br>**4.144** Lookup (`1,740` steps) | **2,132.9** / **2,166.2** *(171 s)* | *not sampled*³ | **258.8** all / **274.5** `>=10k`<br>(**505.2** `B=1` peak) | **80.5%** (`99/123`)<br>**1.04M** reused tok<br>(`38` Fork H2H · `15` Tier-2 · `29.2 ms` min `16.5k` hit) | **14.39 GiB** saved<br>**0** GDN / Tier-2 evictions |
| **Qwen3.8-Flash-Next**<br>*(`183.80 GiB` HBM3 · `25.49 GiB` [`53.45%`] PLE HBM3 + `22.20 GiB` RAM · `65,533` QSA pages)* | **306 reqs** (`299` `200`, `7` `499`, `0` `500`)<br>`10.19M` prompt (`1,728–70,640`)<br>`560.9k` out (up to `26,402`/req) | `T=0.7`<br>`top_k=20`<br>`pp=1.5` | **15,356** `B=8`<br>(`23,181` `B=7..8`) | **3.042** MTP3<br>**4.957** DFlash2 (`443` steps)<br>**4.857** Lookup (`244` steps) | **1,069.3** / **1,133.5** *(267 s)* | **1,440.1**<br>*(`1,350.0–1,440.1` top 15 s)* | **123.2** all<br>(**452.7** `B=1` peak) | **84.3%** (`258/306`)<br>**6.44M** reused completed (`6.68M` live, `85` Fork H2H · `82` Tier-2 · `45.9 ms` min hit) | **120.30 GiB** saved<br>**0** Tier-2 evictions |

¹ **`B = 8` Overlap Span (`metrics.sqlite`):** computed identically for both models from persisted request decode intervals `[start_ts + ttft_s, start_ts + duration_s]` over every 1-second wall-clock bin in which all `8` concurrent completed `HTTP 200` slots were simultaneously decoding (`171` full `B=8` seconds on `Qwen4-35B-A3B`; `267` full `B=8` seconds on `Qwen3.8-Flash-Next`), summing each active request's measured decode rate `out_tokens / decode_s`.  
² **1s Live SSE Peak (`/api/metricas` `live_throughput.total`):** direct 1-second real-time token emission counter across all `8` active slots (including in-flight streaming requests and synchronized multi-token MTP3/Lookup bursts where 8 slots accept `3–4` tokens in consecutive steps).  
³ *The 180-second rolling `/api/metricas` live buffer for the `Qwen4-35B-A3B` run had already rotated to idle before live SSE capture; operator dashboard observation during the run exceeded `2,000 tok/s`, consistent with the persisted `2,132.9 / 2,166.2 tok/s` 8-slot `metrics.sqlite` overlap span.*

---

## 6. AMD Instinct MI350X (`gfx950` CDNA4 · 288 GiB HBM3E) Definitive Benchmarks

Measured on quiet **single MI350X silicon** (`gfx950` CDNA4, `256` CUs, `287.69 GiB` HBM3E @ **`6.87–7.01 TB/s`** sustained pure non-temporal read vs `6.38 TB/s` cached [`+7.7%` NT advantage, `86–88%` of `8.0 TB/s` peak], `160 KiB` LDS/CU, `251.70 GiB` Host RAM, `24` vCPUs, ROCm 10.2, dynamic per-silicon auto-tuning `sclk_min=2200MHz, ppt0=1000W`, December 22, 2026) with native CDNA4 instructions (`MFMA 16×16×32_bf16`, `mfma_scale_f32_16x16x128_f8f6f4` for OCP FP8 `E4M3FN` and hardware `MXFP4 E2M1+E8M0`, `v_cvt_pk_f32_fp8`, and `v_cvt_scalef32_pk_bf16_fp4`), `256`-CU grids, Dual-Stream MoE || Mixer execution inside Full-Step HIP Graphs, and double-buffered `160 KiB` LDS tiles.

### 6.1 Native CDNA4 (`gfx950`) ELF / ISA Gate Attestation (All 6 `.so` Libraries)

Compiled with `-O3 -shared -fPIC --offload-arch=gfx950 -Wall -Wextra -Werror -Wno-unused-parameter -std=c++17 -mllvm -amdgpu-kernarg-preload-count=16` (**`0` warnings**) and audited via `redline/tools/elf_audit.py --arch gfx950`:

| Binary (`build/gfx950/`) | Size | Native Kernels | Max VGPR | Max AGPR | Max SGPR | Max LDS | VGPR / SGPR Spill | Private Seg | `ds_bpermute_b32` | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `flash_decode.so` | 839.4 KB | **98** | **128** *(Occ=4)* | **0** | 100 | **96.5 KiB** | **0 / 0** | **0 B** | **0** | **PASS** |
| `qwen4_decode.so` | 950.4 KB | **105** | **124** *(Occ=4)* | **0** | 106 | **104.3 KiB** | **0 / 0** | **0 B** | **0** | **PASS** |
| `dflash2_draft.so` | 278.5 KB | **30** | **124** *(Occ=4)* | **0** | 102 | **64.0 KiB** | **0 / 0** | **0 B** | **0** | **PASS** |
| `mistral5.so` | 1,227.7 KB | **138** | **128** *(Occ=4)* | **0** | 84 | **69.5 KiB** | **0 / 0** | **0 B** | **0** | **PASS** |
| `prefill.so` | 534.9 KB | **70** | 232 | **0** | 98 | **50.1 KiB** | **0 / 0** | **0 B** | `4` | **PASS** |
| `speculative_tree.so` | 48.4 KB | **1** | 178 | **0** | 106 | **2.5 KiB** | **0 / 0** | **0 B** | **0** | **PASS** |
| **Total Engine (All 6 `.so`)** | **3,879.3 KB** | **442** | **`<= 128` in decode** | **0** | — | `<= 160 KiB` | **0 / 0** | **0 B** | **0** *(decode, draft and Mistral 5)* | **PASS** |

### 6.2 Mistral 5 Flash MXFP4 (`Mistral5-Flash-422B` / `NemoChonk-Flash-422B-A24B-Preview` · ~229–235 GiB HBM3E · up to `8 × 1,048,576`)

Single-GPU native CDNA4 execution of the full `422B` (`24B` active) Wide-Residual (`52` blocks: `40` GDP Householder-3 + `12` DSA Sparse MQA `HQ=32, HKV=1, D=256, topk=2048`, `36` Shortcut Latent MoE MXFP4 `512E top-10` + `4` Dense FFN + native `mtp_layers.0`), `~229–235 GiB` HBM3E resident (shared KV pool up to `~4.16M` tokens across `8 × 1,048,576` slots + `139.2 GiB` Tier-2 RAM CoW), Tekken V15 (`InstructTokenizerV15` 1:1) with official sampling defaults (`T=1.0, top_p=1.0, top_k=0, min_p=0.005, pp=0.0`), `102` boot-precaptured Full-Step HIP Graphs (`2.28 s`, `+492.0 MiB` HBM3E, covering `caps=[2048, 16384, 24576, 32768, 65536, 131072]`), dynamic per-silicon clock/power auto-tuning (`2200 MHz` / `1000 W` PPT0 on MI350X; `2100 MHz` / `750 W` on MI300X), and `100%` lossless MXFP4 checkpoint precision (`golden_tok0_match=True`, `m4_vs_m1 argmax 4/4`, `radix_bit_exact=True` with `h_diff=0.0e+00`, `torch.equal` bit-exact across Dual-Stream Prefill, Persistent MoE, DSA SplitKV-MFMA strided, `gdp_spec_strided`, and Multi-CTA Parallel LDS Top-K 2048):

| Workload / Regime | Sampling & Speculation | Throughput (`tok/s`) | Per-User (`tok/s/u`) | Eff. AL | Parity / Speedup vs Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PyTorch Reference Baseline** | `B=1`, `T=1`, `T=0.0` | `8.07` | `8.07` | `1.00` | `1.0×` *(baseline)* |
| **`B=1` `T=1` Greedy / Stochastic** | `T=0.0` / `T=0.7` | **113.44** / **108.97** | **113.44** / **108.97** | `1.00` | **`14.1×`** vs PyTorch (`T=0.0`) |
| **`B=1` Code (Red-Black Tree)** | Adaptive Deep MTP `3 ↔ 7` (`mtp_auto` / `mtp7`), `T=0.0` | **255.6** / **256.5** | **255.6** / **256.5** | **4.54–4.82** | **`+5.5%`** vs MTP3 (`242.3`), **`31.8×`** vs PyTorch, bit-exact |
| **`B=1` Math (Prime Proof)** | Adaptive Deep MTP `3 ↔ 7` (`mtp_auto`), `T=0.0` | **233.1** | **233.1** | **3.61** | **`+5.7%`** vs MTP3 (`220.6`), **`28.9×`** vs PyTorch, bit-exact |
| **`B=1` QA (Paxos)** | Adaptive MTP (`T=0.0`) / MTP3 (`T=0.7 δ=0`) | **192.6** / **157.9–166.5** | **192.6** / **157.9–166.5** | **2.70** / **2.62–2.84** | **`0.0%`** overhead vs MTP3 (`192.3`), **`23.9×`** vs PyTorch |
| **`B=1` Java / Prose (`PODA2` Draft Argmax Fase 1)** | `mtp3`, `T=0.0` | **239.6** *(Java)* / **166.8** *(Prose)* | **239.6** / **166.8** | **2.97** / **2.07** | **`+8.3%`** vs full draft PODA2 (`221.3` / `154.0`), `0` acceptance loss |
| **`B=1` Auto Edit (Refactor)** | Lookup `T=8` + Adaptive MTP, `T=0.0` | **340.30** *(peak)* / **220.6** *(long)* | **340.30** / **220.6** | **5.378** | **`42.2×`** vs PyTorch |
| **`B=2` Diverse Batch** | MTP3 `T=4`, `T=0.0` | **370.64** | **185.32** | **3.175** | **`2.08×`** vs `T=1` (`178.62`), `2/2` bit-exact 128 tok |
| **`B=4` Diverse Batch (4 distinct)** | MTP3 `T=4`, `T=0.0` | **468.62** | **117.16** | **2.761** | **`1.59×`** vs `T=1` (`294.66`), `4/4` exact 16 tok |
| **`B=8` Diverse Batch (4×2)** | MTP1 `T=2` *(calibrated default `B>4`)*¹, `T=0.0` | **752.32** | **94.04** | **1.814** | **`1.35×`** vs `T=1` (`559.43`), `8/8` exact |
| **`B=8` Shared Batch** | MTP1 `T=2`, `T=0.0` | **1,023.02** | **127.88** | **1.954** | **`1.45×`** vs `T=1` (`705.44`), **`126.8×`** vs PyTorch, `8/8` bit-exact |
| **Continuous Batching (`B=4` / `B=8` Live Scheduler)** | Async double-buffer overlap + batch short/warm admission + **`139.2 GiB` Tier-2 RAM CoW** (`3.17 ms` restore) | **252.4** (`B=4`) / **417.2** (`B=8` wall) | **63.1** / **52.2** | — | **`+33.5%`** (`189.0 → 252.4`) / **`+36.6%`** (`305.5 → 417.2`), `B=8` avg TTFT **`728 → 206 ms`** (**`3.53×`**), `0` evictions |
| **Cold Prefill `16k` v4 + Dual-Stream (`chunk=8192` default, 1-pass `snap_gdp_em_offset`)** | Counting-Sort GPU + XCD-Swizzle 3-stage LDS MoE `BM128×BN128` + MoE \|\| Mixer (`0%` prefix reuse) | **14,580.0** | TTFT **1,123.7 ms** | — | **`6.16×`** vs pre-WY `16k` (`6.92 s`); **`+13.0%`** vs v2 `chunk=4096` (`12,906 tok/s`); Dual-Stream `-9.0 ms` (`+0.80%`, `torch.equal=True`) |
| **Cold Prefill `64k` (`65,536` tok) v4 + Dual-Stream** | `chunk = 8192`, `0%` prefix reuse | **14,019.3** | TTFT **4,674.7 ms** | — | Dual-Stream `-32.9 ms` (`+0.70%` vs `4,707.7 ms`, `torch.equal=True`) |
| **Cold Prefill `128k` (`130,800` tok) v4 + Dual-Stream** | `chunk = 8192`, Multi-CTA Parallel LDS Top-K, `0%` prefix reuse | **12,989** | TTFT **10.070 s** | — | Sustained `~13.0k tok/s` cold prefill on `422B` at `128k` context |
| **Warm Radix Prefix Cache (`4k`)** | `4,032 / 4,096` tokens reused (HBM3E + Tier-2 CoW) | Warm TTFT **56.5 ms** | — | — | **`9.6×`** vs v1 cold `4k` (`540 ms`), **`30.6×`** vs initial cold `4k` (`1,730 ms`), **`h_diff = 0.0e+00`** bit-exact |

#### 6.2.1 Mistral 5 Decode Step Latency & Long-Context Scaling (Warmed MI350X @ `2200 MHz` / `1000 W` PPT0)

Head-to-head A/B comparing `15c5416` baseline vs the Dual-Stream + DSA SplitKV-MFMA + Indexer MFMA + Persistent MoE `BN=64` (`1024×768` / `1024×1024`) + Decode Fusions (`a–g`) + GPU Leviathan `δ=0` package:

| Window (`B`, `T`, Context, Sampling) | Baseline (`15c5416`) | Dual-Stream OFF | **Dual-Stream ON (Default)** | Speedup vs Baseline | DS ON vs OFF |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`B=1, T=1, 16.7k, T=1.0, min_p=0.005`** | `13.44 ms` | `9.624 ms` | **`8.835 ms`** | **`1.52×`** | **`-8.2%`** |
| **`B=1, T=4, 16.7k, T=1.0, min_p=0.005`** | `21.48 ms` | `16.432 ms` | **`13.875 ms`** | **`1.55×`** | **`-15.6%`** |
| **`B=1, T=4, 64k / 128k, T=1.0, min_p=0.005`** | — | — | **`14.28 ms`** (`64k`) / **`14.92 ms`** (`128k`) | `+0.35 ms` (`64k`) / `+0.99 ms` (`128k`) vs `16.7k` (`13.93 ms`) | — |
| **`B=8, T=2, 16.7k, T=0.0`** | `30.54 ms` | `22.22 ms` | **`19.49 ms`** (`974 W`) | **`1.57×`** | **`-12.2%`** |
| **`B=8, T=2, 16.7k, T=1.0, min_p=0.005`** | `30.54 ms` | `22.11 ms` | **`19.96–20.05 ms`** (`969 W`) | **`1.53×`** | **`-9.7%`** |
| **`B=8, T=2, 64k, T=1.0, min_p=0.005`** | — | — | **`21.24 ms`** | `+1.19 ms` vs `16.7k` | — |
| **`B=8, T=4, 16.7k, T=1.0, min_p=0.005`** | `49.96 ms` | — | **`29.14–29.68 ms`** | **`1.68×–1.71×`** | — |

#### 6.2.2 Native CDNA4 Micro-Kernel Speedups & HBM3E Bandwidth Floor (MI350X)

| Kernel / Micro-Benchmark | Baseline | **Optimized CDNA4 (`gfx950`)** | Speedup & Numerical Attestation |
| :--- | :---: | :---: | :---: |
| **HBM3E Pure Sustained Read (`1–2 GiB`, `4096` blocks)** | `6.38 TB/s` *(cached)* | **`6.87–7.01 TB/s`** *(`uint4` non-temporal)* | **`+7.7%`** NT advantage (`86–88%` of `8.0 TB/s`; `~31 GB` `B=1 T=1` floor ≈ `4.45–4.51 ms`) |
| **DSA SplitKV-MFMA FP8 (`topk=2048, n_splits=16`)** | `411.7 / 528.0 / 821.1 µs` *(`M=1/16/32` scalar)* | **`36.2 / 40.4 / 50.2 µs`** | **`11.4× / 13.1× / 16.4×`** (`8.3×` vs `prefill_mfma` `300.1 µs` at `M=1`); strided `0-ULP` |
| **DSA Indexer Decode MFMA (`cap=32k`, strided `8840`)** | `28.6 / 126.4 / 234.8 µs` *(`B=1 T=4 / B=8 T=2 / B=8 T=4`)* | **`4.6 / 13.0 / 14.5 µs`** | **`6.17× / 9.70× / 16.19×`** |
| **Top-K 2048 Parallel Stage 2 in LDS (`L=1 / L=4 / L=16`)** | `2,743.6 µs` *(`1M, L=16`)* | **`74.5–83.0 µs`** (`64k`) · **`91.5–101.6 µs`** (`128k`) · **`177.0 / 179.2 / 203.3 µs`** (`1M`) | **`1.80–1.95×`** (`64k`), **`2.99–3.25×`** (`128k`), **`4.60–4.98×`** (`256k`), **`10.20×–13.49×`** (`1M`), **`100%` `torch.equal`** |
| **`gdp_spec_strided` vs `unpack + gdp_spec`** | `31.80 / 30.44 / 41.22 µs` *(`M=4/16/32`)* | **`25.32 / 23.20 / 34.64 µs`** | **`1.256× / 1.312× / 1.190×`** (`0-ULP` bit-exact) |
| **`gate_down` Split-K=4 (`512 CTAs`)** | `16.4 / 18.1 µs` *(`M=16/32`)* | **`11.3 / 11.6 µs`** | **`1.46× / 1.56×`** |
| **`CABECA-PODA2` MFMA (`V=262,144`)** | `rocBLAS` | **`348.8 µs`** (`M=8`) / **`407.8 µs`** (`M=16`) | **`1.32×`** / **`1.23×`** (`0-ULP` exact, Cauchy-Schwarz L2 bound) |

¹ *A/B silicon calibration on 8 distinct prompts proved `MTP1 T=2` (`640.8–644.8 tok/s`, `8/8` bit-exact) beats `MTP3 T=4` (`575.2 tok/s`, `8/8` bit-exact, even with the `1.34×` faster `M=32` grouped MoE MXFP4 kernel) by **`+12%`** at `B=8` because 512-expert routing fans out to `~240` unique experts/layer at `M=32` vs `~139` at `M=16`. Accordingly, `_batch_mtp3_max_b = 4` is the calibrated default (`M5_BATCH_MTP3_MAX_B=8` remains available for highly correlated batches).*

### 6.3 Qwen4-35B-A3B & Qwen3.8-Flash-Next on MI350X (Initial `gfx950` Port vs CDNA4 Optimized)

Head-to-head A/B on quiet MI350X silicon (`mi350x_bench_qwen4_{base,cdna4}.json`, `mi350x_bench_flash_{base,cdna4_ram}.json`, 3× isolated Qwen4 `B=1` Code A/B, and controlled `B=4..8` CDNA4 160 KiB LDS A/B). For staggered cold `B=4`/`B=8` runs, decode is reported via **`decode_interno_sum`** (`Σ out_i / decode_s_i` across the `B` slots) so staggered prefill completion never inflates batch decode numbers; controlled `B=4`/`B=8` runs measure steady-state decode and full wall throughput directly with `100%` bit-exact output verification (`4/4` and `8/8`).

| Model & Benchmark Case | Initial `gfx950` Port | **CDNA4 `gfx950` Optimized** | Delta |
| :--- | :---: | :---: | :---: |
| **Qwen4-35B-A3B** *(`107.88 / 287.69 GiB` HBM3E · `179.80 GiB` free · supports `8 × 1,048,576`)* | | | |
| — `B=1` Code `T=0.0` (3× isolated A/B) | `5.01 ms/step` · TTFT `20.74 ms` | **`4.89 ms/step`** · **`731.7 tok/s`** · TTFT **`19.90 ms`** | **`-2.4%`** ms/step, **`-4.0%`** TTFT |
| — `B=1` Cold Prefill `8k` (`8,229` tok) | `35,994.7 tok/s` (`228.6 ms`) | **`42,698.4 tok/s`** (`192.7 ms`) | **`+18.6%`** prefill |
| — `B=1` Cold Prefill `16k` (`16,421` tok) | `43,424.8 tok/s` (`378.1 ms`) | **`44,925.7 tok/s`** (`365.5 ms`) | **`+3.5%`** prefill (`604.6 tok/s` post-decode) |
| — `B=1` Cold Prefill `64k` (`65,573` tok) | `49,070.5 tok/s` (`1,336.3 ms`) | **`51,060.7 tok/s`** (`1,284.2 ms`) | **`+4.1%`** prefill |
| — `B=1` Post-Cold `64k` Decode | `499.0 tok/s` | **`561.5 tok/s`** | **`+12.5%`** decode |
| — `B=4` Controlled `160 KiB LDS` A/B / Staggered `1k` | `1,852.0` / `1,513.9 tok/s` | **`1,857.1`** (`4/4` bit-exact) / **`1,528.7 tok/s`** | `+0.3%` / **`+1.0%`** (`q4_out_proj L=16` `1.26×`) |
| — `B=8` Controlled Wall / Staggered `1k` | `2,377.3` / `2,120.2 tok/s` | **`2,371.9`** (`8/8` bit-exact) / **`2,196.8 tok/s`** | parity / **`+3.6%`** |
| — `B=8` Cold `64k` (`decode_interno_sum` / prefill) | `1,502.0` / `42,639.1 tok/s` | **`1,619.1`** / **`44,009.3 tok/s`** | **`+7.8%`** decode, **`+3.2%`** prefill |
| **Qwen3.8-Flash-Next** *(`191.72 / 287.69 GiB` HBM3E with the PLE table in host RAM, the only layout on MI350X; it was `209.27 GiB` with the former `auto` split · supports `8 × 524,288`)* | | | |
| — `B=1` Code `T=0.0` (DFlash2 `auto`) | `496.1 tok/s` (`31.7 ms` TTFT) | **`511.5 tok/s`** (`32.0 ms` TTFT) | **`+3.1%`** decode |
| — `B=1` Code `T=0.7` (DFlash2 `auto`) | `427.0 tok/s` (`31.2 ms` TTFT) | **`528.8 tok/s`** (`29.3 ms` TTFT) | **`+23.8%`** decode |
| — `B=1` Prose `T=0.0` | `448.2 tok/s` (`31.7 ms` TTFT) | **`449.1 tok/s`** (`30.7 ms` TTFT) | `+0.2%` decode |
| — `B=1` Cold Prefill `12.5k` (`12,506` tok) | `21,877.4 tok/s` (`571.6 ms`) | **`23,723.8 tok/s`** (`527.2 ms`) | **`+8.4%`** prefill *(even with 100% RAM PLE)* |
| — `B=1` Cold Prefill `64k` (`65,562` tok) | `26,525.1 tok/s` (`2,471.7 ms`) | **`30,289.4 tok/s`** (`2,164.5 ms`) | **`+14.2%`** prefill *(even with 100% RAM PLE)* |
| — `B=4` Controlled `160 KiB LDS` / Staggered `1k` | `1,011.7 tok/s` *(staggered)* | **`1,183.8`** (`4/4` bit-exact) / **`1,041.9 tok/s`** | **`+3.0%`** staggered |
| — `B=8` Controlled `160 KiB LDS` A/B (`decode` / `wall`) | `1,643.2` / `1,380.9 tok/s` | **`1,789.4`** / **`1,480.5 tok/s`** (`8/8` bit-exact) | **`+8.9%`** decode / **`+7.2%`** wall (`fn_poda2 L=16` `1.11×`, `fn_moe_shared_down L=32` `1.15×`) |
| — `B=8` Staggered `1k` (`decode_interno_sum`) | `1,361.3 tok/s` | **`1,405.0 tok/s`** | **`+3.2%`** decode |
| — `B=8` Cold `64k` (`decode_interno_sum` / prefill) | `1,088.7` / `25,466.7 tok/s` | **`1,023.2`** / **`26,082.8 tok/s`** | `-6.0%` decode (`PLE=ram` at `524k` KV), **`+2.4%`** prefill |

### 6.4 Current Version vs the Previous One (`4c74898` vs `6e2be87`)

All three models on the same MI350X, December 24, 2026 (UTC). The numbers of Sections 6.2 and 6.3 are from December 22, before this version, and their raw files are not in this repository.

- **Requests:** through the worker socket, greedy, thinking off, `8` slots. Prompts are Python standard library sources, the same for both versions. Real sizes are close to the names in the table and are in the evidence files.
- **Runs:** three worker processes per version, in the order previous, current, current, previous, previous, current. The row with 48 prompts has one process per version.
- **Numbers:** medians. The change is the mean of the paired ratios, and *inconclusive* means that its 95% interval includes zero. For times, lower is better.
- **Environment:** each version with the `GPU_MAX_HW_QUEUES` of its own systemd unit, `8` before and `4` now, and `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0` on both.

| Measure (previous → current) | Qwen4-35B-A3B | Qwen3.8-Flash-Next | Mistral5-Flash-422B |
| :--- | :---: | :---: | :---: |
| New prompt, 2k tokens: first token (ms) | `66.9` → **`61.9`** **`-8.9%`** | `117` → **`112`** **`-5.3%`** | `212` → **`175`** **`-15.3%`** |
| New prompt, 16k: first token (ms) | `430` → **`368`** **`-14.8%`** | `745` → **`680`** **`-10.4%`** | `1,291` → **`1,162`** **`-11.5%`** |
| New prompt, 60k: first token (ms) | `1,219` → **`1,104`** **`-10.1%`** | `2,127` → **`1,969`** **`-7.5%`** | `4,904` → **`4,417`** **`-9.7%`** |
| 60k conversation + 3k new tokens, still in HBM: first token (ms) | `97.4` → **`87.8`** **`-9.9%`** | `164` → **`154`** **`-7.1%`** | `371` → **`308`** **`-18.1%`** |
| 60k conversation + 3k new tokens, restored from host RAM: first token (ms) | `279` → **`169`** **`-39.5%`** | `472` → **`337`** **`-31.9%`** | `415` → **`329`** **`-20.2%`** |
| Decode step, 1 short request (ms) | `4.20` → **`4.02`** **`-2.5%`** | `7.12` → **`6.88`** **`-4.0%`** | `19.23` → **`11.11`** **`-33.6%`** |
| Decode step, 5 requests of 60k (ms) | `7.17` → **`6.68`** **`-6.8%`** | `11.15` → **`10.68`** **`-4.3%`** | `26.70` → **`23.83`** **`-10.5%`** |
| Decode step, 8 short requests (ms) | `7.51` → **`7.07`** **`-6.0%`** | `13.43` → **`12.94`** **`-3.8%`** | `32.3` → **`31.3`** **`-3.0%`** |
| Decode, 1 request, mean of 48 prompts (tok/s) | `672` → **`719`** **`+8.5%`** | `535` → **`556`** **`+4.7%`** | `161` → **`247`** **`+59.5%`** |
| Decode, 5 requests of 60k (tok/s, sum)¹ | `1,936` → **`2,090`** | `1,195` → **`1,644`** | `464` → **`554`** **`+23.9%`** |
| Decode, 8 short requests (tok/s, sum)¹ | `3,158` → **`3,819`** | `1,949` → **`2,220`** | `717` → **`751`** **`+3.6%`** |
| Answers equal in the 3 processes (previous / current) | `14` / **`70`** of `80` | `14` / **`80`** of `80` | `80` / **`80`** of `80` |

¹ *The tokens per second also depend on how many draft tokens each answer accepts. On the Qwen models the two versions do not write the same text and these cases have few different answers, so there is no percentage: compare the decode step. On Mistral 5 both versions write the same text.*

Evidence: [`current_vs_previous_qwen4.json`](benchmarks/evidence/mi350x/current_vs_previous_qwen4.json), [`current_vs_previous_flash.json`](benchmarks/evidence/mi350x/current_vs_previous_flash.json), [`current_vs_previous_mistral.json`](benchmarks/evidence/mi350x/current_vs_previous_mistral.json), [`single_request_48_prompts.json`](benchmarks/evidence/mi350x/single_request_48_prompts.json).
