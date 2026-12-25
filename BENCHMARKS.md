# REDLINE — AMD Instinct MI300X & MI350X Definitive Benchmarks

> **Measured & Evidence Artifacts:**  
> - **Sections 1 & 5 (MI300X `gfx942` with Structural `0-ULP` Package):** December 18, 2026 (`benchmarks/evidence/mi300x/elf_stats_final_mi300x.json` + `structural_0ulp_and_live_b8_mi300x.json`)  
> - **Sections 2–4 (MI300X Controlled Fixed-Length Baseline Sweeps, Pre-Section-5 Upgrade):** `benchmarks/evidence/mi300x/benchmark_mi300x_final_{qwen4,flash}.json` (captured on the pre-upgrade resident layout: `112.04 GiB` HBM3 on Qwen4, `161.32 GiB` `100%`-RAM PLE on Flash-Next)  
> - **Sections 6.2 & 6.3 (MI350X `gfx950` CDNA4 — Qwen4, Flash-Next & Mistral 5 Flash MXFP4, previous version):** December 22, 2026 (`mi350x_bench_qwen4_cdna4.json`, `mi350x_bench_flash_cdna4_ram.json`, `cycle6_results.json`, and 3× isolated Qwen4 `B=1` Code A/B; these files are not in this repository)  
> - **Section 6.4 (MI350X Multi-Turn Latency & Tier-2 RAM Return, `v2.0.0`):** December 24, 2026 (`benchmarks/evidence/mi350x/`)  
> - **Sections 6.1, 6.5 & 6.6 (MI350X `gfx950` CDNA4, current version):** December 25, 2026 (`benchmarks/evidence/mi350x/round3_g1_g5_ab_mi350x.json`, `benchmarks/evidence/mi350x/round4_5_antivalley_cdna4_mi350x.json`, and the ELF/ISA gate that `deploy/install.sh` runs)  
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
| `flash_decode.so` | 976.3 KB | **107** | **128** *(Occ=4)* | **0** | 100 | **96.5 KiB** | **0 / 0** | **0 B** | **0** | **PASS** |
| `qwen4_decode.so` | 1,210.4 KB | **122** | **128** *(Occ=4)* | **0** | 106 | **104.2 KiB** | **0 / 0** | **0 B** | **0** | **PASS** |
| `dflash2_draft.so` | 278.7 KB | **30** | **124** *(Occ=4)* | **0** | 102 | **64.0 KiB** | **0 / 0** | **0 B** | **0** | **PASS** |
| `mistral5.so` | 1,591.6 KB | **173** | **128** *(Occ=4)* | **0** | 84 | **69.5 KiB** | **0 / 0** | **0 B** | **0** | **PASS** |
| `prefill.so` | 530.7 KB | **70** | 232 | **0** | 98 | **50.1 KiB** | **0 / 0** | **0 B** | **0** | **PASS** |
| `speculative_tree.so` | 48.4 KB | **1** | 178 | **0** | 106 | **2.5 KiB** | **0 / 0** | **0 B** | **0** | **PASS** |
| **Total Engine (All 6 `.so`)** | **4,636.1 KB** | **503** | **`<= 128` in decode** | **0** | — | `<= 160 KiB` | **0 / 0** | **0 B** | **0** *(all 6 binaries)* | **PASS** |

### 6.2 Mistral 5 Flash MXFP4 (`Mistral5-Flash-422B` / `NemoChonk-Flash-422B-A24B-Preview` · `283.71 GiB` HBM3E w/ Full `8 × 1,048,576` Pool)

Single-GPU native CDNA4 execution of the full `422B` (`24B` active) Wide-Residual (`52` blocks: `40` GDP Householder-3 + `12` DSA Sparse MQA `HQ=32, HKV=1, D=256, topk=2048`, `36` Shortcut Latent MoE MXFP4 `512E top-10` + `4` Dense FFN + native `mtp_layers.0`), `283.71 GiB` HBM3E resident with the full `8 × 1,048,576` shared KV pool (`3.98 GiB` free; `~229–235 GiB` base weights + states + `139.2 GiB` Tier-2 RAM CoW), Tekken V15 (`InstructTokenizerV15` 1:1) with official sampling defaults (`T=1.0, top_p=1.0, top_k=0, min_p=0.005, pp=0.0`), `459` boot-precaptured Full-Step HIP Graphs (`6.85 s` graph capture; `44.04 s` cold-OS-page-cache boot vs `61.26 s` baseline [`-28.1%`], `34.16 s` with warm OS page cache, covering context caps up to `262,144`), dynamic per-silicon clock/power auto-tuning (`2200 MHz` / `1000 W` PPT0 on MI350X; `2100 MHz` / `750 W` on MI300X), and `100%` lossless MXFP4 checkpoint precision (`golden_tok0_match=True`, `m4_vs_m1 argmax 4/4`, `radix_bit_exact=True` with `h_diff=0.0e+00`, `torch.equal` bit-exact across Dual-Stream Prefill, Persistent MoE, DSA SplitKV-MFMA strided, `gdp_spec_strided`, and Multi-CTA Parallel LDS Top-K 2048):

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

### 6.5 Round 3 Contention, Long-Context Tree Top-K & Fast `INT8` Draft Package (`G1–G5` vs `e2b4be9`)

Paired head-to-head A/B on quiet MI350X silicon (`sclk_min=2200MHz, ppt0=1000W`, December 25, 2026 UTC, [`round3_g1_g5_ab_mi350x.json`](benchmarks/evidence/mi350x/round3_g1_g5_ab_mi350x.json); `8/8` greedy `T = 0.0` trajectories verified `0-ULP` bit-identical by `SHA-256`; `608` `__global__` kernels across `gfx942` + `gfx950` passing `mall_audit.py` with `0` violations):

- **`G1` — Asynchronous Tier-2 DMA Restore & Memoized Tier-2-Aware Arrival Coalescing (`Qwen4` & `Flash-Next`):** H2D KV/recurrent-state restore runs asynchronously on the dedicated Tier-2 DMA stream (`sincronizar=False` + stream-event handoff with GPU-timed `ultimo_restore_ms` telemetry), while `_estimar_novos_tokens_coalescencia` probes `_cache_ram` (`atualizar_lru=False`, generation-memoized and reused in `O(1)` during slot selection) so concurrent Tier-2 hits coalesce directly into full-batch steps.
- **`G2` — `262,144`-Token Boot HIP Graph Pre-Capture & Row-Isolated `err == 2` Repair (`Mistral 5`):** Extends boot pre-capture to `459` Full-Step HIP Graphs up to `262,144` context (`6.85 s` graph capture; `61.26 → 44.04 s` [`-28.1%`] with cold OS page cache on the final unified build in Section 6.6, and `60.68 s` un-cached Base → `34.16 s` warm-OS-page-cache Opt [`-43.7%`²] in the sequential Round 3 pass below), eliminating `~350 ms` on-demand graph re-captures above `131,072` tokens, and restricts `CABECA-PODA2` `err == 2` speculative overflow fallback strictly to the overflowing suffix rows (evaluated in `0-ULP` FP32 via `mk_m5_gemv_bf16_f32_nt` / single-pass 4-row-tiled `mk_m5_gemm_bf16_f32_nt` on the final build).
- **`G3` — Fused `gdp_hh3 + mamba2_onorm` & Multi-Wave `moe_rotear_agrupar_fast` (`Mistral 5`):** Fuses output RMSNorm directly into `gdp_spec_strided` / `gdp_completo_strided` (`0-ULP` bit-exact, `-40` kernel launches/step) and parallelizes Top-10 MoE routing + unique-expert grouping across waves.
- **`G4` — Multi-CTA Tree Top-K 2048 (`Mistral 5`) & Sharded QSA Radix Top-512 (`Qwen4` & `Flash-Next`):** `mk_m5_dsa_topk_seq_arvore_f32` + `mk_m5_dsa_topk_fatias_otimo` (`1..32` slices, `0-ULP` bit-exact) lifts Mistral 5 `132k B=4` decode step throughput by **`+19.4% step/s`** (`+18.0% eng_tok_s`, `+10.2% wall_tok_s`). On QSA models, `mk_q4_qsa_indexer_top512_sharded_decode` (Qwen4 `B = 1` long-context `1 <= L <= 8`) and `kernel_{q4,fn}_qsa_radix_top512_sharded_{fase1,fase2}` inside `mk_{q4,fn}_qsa_batched_cauda_bf16` (`16 <= L <= 32`) shard Radix Top-512 across `8 × L` CTAs for all buffer strides (including `1M`-context profiles with `g_stride = 262,144`, where isolated kernel micro-benchmarks in `qsa_top512_sharded_1m_stride_micro` measure **`1.36×–1.44×`** at `131k` via `rk[8]` registers and **`1.67×–1.71×`** at `786k` via `8`-shard streaming), yielding **`+3.6% step/s`** on Flash-Next `132k B=4` and **`+1.2% step/s`** on Qwen4 `132k B=4` while full-step single-slot `64k/132k B=1` throughput remains dominated by dense/MoE weights (`-6.4%` to `+0.6% step/s`, reported in full below).
- **`G5` — 2-Launch Fast Stage-1 `INT8` MTP3 Draft Argmax (`Qwen4` & `Flash-Next`):** Executes MTP3 draft heads (`mk_fn_lm_head_poda2_draft_argmax_i8_bf16` for `L >= 1` on Flash-Next, `mk_q4_lm_head_poda2_draft_argmax_i8_bf16` for `L >= 2` on Qwen4) in `2` launches (`6` vs `12` launches/step) reusing the resident `w_q8` shadow (`0 MiB` extra HBM3E). The table below reports **every scenario** in [`round3_g1_g5_ab_mi350x.json`](benchmarks/evidence/mi350x/round3_g1_g5_ab_mi350x.json) measured on the exact attested `gfx950` binaries (`4,286.8 KB` total) without omission; in stochastic `T = 1.0` rows (and adaptive `DFlash2 <-> MTP3` `4k B=1` runs), `step/s` separates hardware step speed from single-trajectory speculative acceptance (`mtp_tpp`) variance.

| Model | Scenario (`round3_g1_g5_ab_mi350x.json`) | `step/s` (Base → Opt) | `eng_tok_s` (Base → Opt) | `wall_tok_s` / Boot (Base → Opt) | `mtp_tpp` / TTFT / Parity |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Mistral5-Flash-422B** | Boot + `459` HIP Graphs (`<= 262k`)² | — | — | `60.68` → `34.16 s`² (`-43.7%`²) | `283.82 GiB` used (`3.87 GiB` free, Round 3 build) |
| **Mistral5-Flash-422B** | `e2e_b8_escalonado` (`B=8, T=0.0`) | — | `496.40` → **`513.97`** (**`+3.5%`**) | `211.43` → **`209.78`** (`-0.8%`) | `tpp 1.927 → 1.981`, E2E `3,329.6` → **`3,355.9 ms`** (`+0.8%`) |
| **Mistral5-Flash-422B** | `decode_4k_b1_t0` (`B=1, T=0.0`) | `91.80` → **`91.67`** (`-0.1%`) | `178.00` → **`177.74`** (`-0.1%`) | `178.25` → **`178.01`** (`-0.1%`) | `tpp 1.939 → 1.939`, `0-ULP SHA-256` |
| **Mistral5-Flash-422B** | `decode_64k_b1_t0` (`B=1, T=0.0`) | `83.83` → **`83.41`** (`-0.5%`) | `165.06` → **`164.23`** (`-0.5%`) | `170.84` → **`170.02`** (`-0.5%`) | `tpp 1.969 → 1.969`, `0-ULP SHA-256` |
| **Mistral5-Flash-422B** | `decode_4k_b1_temp` (`B=1, T=1.0`) | `89.18` → **`91.06`** (**`+2.1%`**) | `188.25` → **`192.22`** (**`+2.1%`**) | `188.49` → **`192.43`** (**`+2.1%`**) | `tpp 2.111 → 2.111` |
| **Mistral5-Flash-422B** | `decode_4k_b4_temp` (`B=4, T=1.0`) | `49.54` → **`51.84`** (**`+4.6%`**) | `432.75` → **`410.19`** (`-5.2%`) | `349.12` → **`343.20`** (`-1.7%`) | `tpp 2.184 → 1.978` |
| **Mistral5-Flash-422B** | `decode_64k_b1_temp` (`B=1, T=1.0`) | `80.52` → **`84.62`** (**`+5.1%`**) | `163.37` → **`166.88`** (**`+2.1%`**) | `168.54` → **`171.29`** (**`+1.6%`**) | `tpp 2.029 → 1.972` |
| **Mistral5-Flash-422B** | `decode_132k_b1_temp` (`B=1, T=1.0`) | `76.42` → **`77.93`** (**`+2.0%`**) | `155.28` → **`163.66`** (**`+5.4%`**) | `165.48` → **`175.51`** (**`+6.1%`**) | `tpp 2.032 → 2.100` |
| **Mistral5-Flash-422B** | `decode_132k_b4_temp` (`B=4, T=1.0`) | `37.55` → **`44.84`** (**`+19.4%`**) | `310.95` → **`366.96`** (**`+18.0%`**) | `232.79` → **`256.45`** (**`+10.2%`**) | `tpp 2.070 → 2.046`, `0` recaptures |
| **Qwen3.8-Flash-Next** | Boot² | — | — | `78.01` → `40.89 s`² (`-47.6%`²) | `187.31 GiB` used (`100.38 GiB` free) |
| **Qwen3.8-Flash-Next** | `e2e_rajada_tier2_b4` (`8.4k` Tier-2, `B=4, T=0.0`) | — | `1,042.97` → **`1,118.37`** (**`+7.2%`**) | `616.30` → **`681.34`** (**`+10.6%`**) | p100 TTFT `319.11` → **`271.49 ms`** (**`-14.9%`**) |
| **Qwen3.8-Flash-Next** | `e2e_b8_escalonado` (`B=8, T=0.0`) | — | `1,046.84` → **`1,069.68`** (**`+2.2%`**) | `501.13` → **`501.66`** (**`+0.1%`**) | `tpp 2.985 → 3.076`, E2E `1,404.8` → **`1,403.3 ms`** (**`-0.1%`**) |
| **Qwen3.8-Flash-Next** | `decode_4k_b1_t0` (`B=1, T=0.0`) | `145.37` → **`154.85`** (**`+6.5%`**) | `406.17` → **`412.98`** (**`+1.7%`**) | `406.26` → **`408.61`** (**`+0.6%`**) | `tpp 2.794 → 2.667`, `0-ULP SHA-256` |
| **Qwen3.8-Flash-Next** | `decode_4k_b1_mtp3_t0` (`B=1` MTP3, `T=0.0`) | `151.76` → **`154.52`** (**`+1.8%`**) | `576.68` → **`587.18`** (**`+1.8%`**) | `576.29` → **`587.07`** (**`+1.9%`**) | `tpp 3.800 → 3.800`, `0-ULP SHA-256` |
| **Qwen3.8-Flash-Next** | `decode_64k_b1_t0` (`B=1, T=0.0`) | `153.27` → **`152.28`** (`-0.6%`) | `433.15` → **`430.33`** (`-0.7%`) | `419.81` → **`417.24`** (`-0.6%`) | `tpp 2.826 → 2.826`, `0-ULP SHA-256` |
| **Qwen3.8-Flash-Next** | `decode_4k_b1_temp` (`B=1, T=1.0`) | `145.63` → **`151.13`** (**`+3.8%`**) | `329.41` → **`353.79`** (**`+7.4%`**) | `329.34` → **`350.09`** (**`+6.3%`**) | `tpp 2.262 → 2.341` |
| **Qwen3.8-Flash-Next** | `decode_4k_b1_mtp3_temp` (`B=1` MTP3, `T=1.0`) | `150.81` → **`150.68`** (`-0.1%`) | `348.36` → **`400.52`** (**`+15.0%`**) | `341.09` → **`376.71`** (**`+10.4%`**) | `tpp 2.310 → 2.658` |
| **Qwen3.8-Flash-Next** | `decode_4k_b4_temp` (`B=4, T=1.0`) | `91.29` → **`92.45`** (**`+1.3%`**) | `912.58` → **`910.45`** (`-0.2%`) | `716.07` → **`736.32`** (**`+2.8%`**) | `tpp 2.499 → 2.462` |
| **Qwen3.8-Flash-Next** | `decode_64k_b1_temp` (`B=1, T=1.0`) | `137.75` → **`138.62`** (**`+0.6%`**) | `324.39` → **`344.20`** (**`+6.1%`**) | `314.74` → **`338.44`** (**`+7.5%`**) | `tpp 2.355 → 2.483` |
| **Qwen3.8-Flash-Next** | `decode_132k_b1_temp` (`B=1, T=1.0`) | `143.51` → **`134.36`** (`-6.4%`) | `393.07` → **`373.93`** (`-4.9%`) | `391.68` → **`366.86`** (`-6.3%`) | `tpp 2.739 → 2.783` |
| **Qwen3.8-Flash-Next** | `decode_132k_b4_temp` (`B=4, T=1.0`) | `83.80` → **`86.85`** (**`+3.6%`**) | `876.85` → **`882.74`** (**`+0.7%`**) | `664.93` → **`682.29`** (**`+2.6%`**) | `tpp 2.616 → 2.541` |
| **Qwen4-35B-A3B** | Boot² | — | — | `38.53` → `22.86 s`² (`-40.7%`²) | `107.85 GiB` used (`179.84 GiB` free) |
| **Qwen4-35B-A3B** | `e2e_rajada_tier2_b4` (`8.4k` Tier-2, `B=4, T=0.0`) | — | `1,589.05` → **`1,682.19`** (**`+5.9%`**) | `1,038.33` → **`1,092.06`** (**`+5.2%`**) | p100 TTFT `173.81` → **`154.84 ms`** (**`-10.9%`**) |
| **Qwen4-35B-A3B** | `e2e_b8_escalonado` (`B=8, T=0.0`)¹ | — | `1,040.00`¹ → `1,587.07` (`+52.6%`¹) | `558.31`¹ → `836.60` (`+49.8%`¹) | `tpp 2.664 → 2.684`, E2E `1,260.9`¹ → `841.5 ms` (`-33.3%`¹; vs non-outlier base: `+1.7%` wall) |
| **Qwen4-35B-A3B** | `decode_4k_b1_t0` (`B=1, T=0.0`) | `230.89` → **`228.30`** (`-1.1%`) | `658.74` → **`651.35`** (`-1.1%`) | `645.22` → **`638.04`** (`-1.1%`) | `tpp 2.853 → 2.853`, `0-ULP SHA-256` |
| **Qwen4-35B-A3B** | `decode_4k_b1_mtp3_t0` (`B=1` MTP3, `T=0.0`) | `224.73` → **`223.58`** (`-0.5%`) | `928.15` → **`923.38`** (`-0.5%`) | `928.19` → **`923.39`** (`-0.5%`) | `tpp 4.130 → 4.130`, `0-ULP SHA-256` |
| **Qwen4-35B-A3B** | `decode_64k_b1_t0` (`B=1, T=0.0`) | `221.55` → **`217.66`** (`-1.8%`) | `634.51` → **`623.39`** (`-1.8%`) | `634.01` → **`623.01`** (`-1.7%`) | `tpp 2.864 → 2.864`, `0-ULP SHA-256` |
| **Qwen4-35B-A3B** | `decode_4k_b1_temp` (`B=1, T=1.0`) | `218.13` → **`215.56`** (`-1.2%`) | `627.99` → **`660.68`** (**`+5.2%`**) | `627.98` → **`660.69`** (**`+5.2%`**) | `tpp 2.879 → 3.065` |
| **Qwen4-35B-A3B** | `decode_4k_b1_mtp3_temp` (`B=1` MTP3, `T=1.0`) | `216.83` → **`213.14`** (`-1.7%`) | `701.00` → **`653.26`** (`-6.8%`) | `686.55` → **`653.27`** (`-4.8%`) | `tpp 3.233 → 3.065` |
| **Qwen4-35B-A3B** | `decode_4k_b4_temp` (`B=4, T=1.0`) | `148.87` → **`149.85`** (**`+0.7%`**) | `1,605.44` → **`1,590.21`** (`-0.9%`) | `1,316.79` → **`1,359.37`** (**`+3.2%`**) | `tpp 2.696 → 2.653` |
| **Qwen4-35B-A3B** | `decode_64k_b1_temp` (`B=1, T=1.0`) | `218.24` → **`207.76`** (`-4.8%`) | `541.90` → **`498.62`** (`-8.0%`) | `534.72` → **`491.93`** (`-8.0%`) | `tpp 2.483 → 2.400` |
| **Qwen4-35B-A3B** | `decode_132k_b1_temp` (`B=1, T=1.0`) | `204.28` → **`199.09`** (`-2.5%`) | `514.79` → **`588.31`** (**`+14.3%`**) | `514.56` → **`569.94`** (**`+10.8%`**) | `tpp 2.520 → 2.955` |
| **Qwen4-35B-A3B** | `decode_132k_b4_temp` (`B=4, T=1.0`) | `135.45` → **`137.07`** (**`+1.2%`**) | `1,603.24` → **`1,590.06`** (`-0.8%`) | `1,190.39` → **`1,190.01`** (`-0.0%`) | `tpp 2.959 → 2.900` |

¹ *Single-shot (`repetitions = 1`, un-warmed) `e2e_b8_escalonado` on `base_qwen4` is an unexplained single-shot outlier (cause not isolated: `1,260.9 ms`, `1,040.00 eng_tok_s`, `558.31 wall_tok_s` vs `855.4 ms`, `1,579.19 eng_tok_s`, `822.98 wall_tok_s` measured on the same `e2b4be9` commit in the prior pass); against the non-outlier `e2b4be9` baseline, `opt` (`841.5 ms`, `1,587.07 eng_tok_s`, `836.60 wall_tok_s`) measures `+0.5% eng_tok_s`, `+1.7% wall_tok_s`, and `-1.6%` E2E wall (flagged in `anomaly_note` inside `round3_g1_g5_ab_mi350x.json`).*  
² *In `round3_g1_g5_ab_mi350x.json` (captured on the intermediate Round 3 build: `480` kernels, `4,286.8 KB`, `283.82 GiB` Mistral 5 HBM3E), `Opt` booted sequentially right after `Base` with warm OS page cache for `.safetensors` shards; true cold-OS-page-cache head-to-head boot times on the final unified build (`503` kernels, `4,636.1 KB`, `283.71 GiB` Mistral 5 HBM3E) are reported in Section 6.6 (`Mistral 5`: `61.26 → 44.04 s` [`-28.1%`]; `Flash-Next`: `78.59 → 81.54 s` [`+3.8%`]; `Qwen4`: `38.03 → 37.64 s` [`-1.0%`]).*

### 6.6 Phases 1–3 Anti-Valley, `256`-CU Wave Alignment, `sc1` Coherent-MALL `1-Launch` & Async Host/DMA Package (`rocprofv3` Round 4 → Round 5)

Guided by **`rocprofv3` Round 4** hardware counter & timeline decomposition on MI350X (`sclk_min=2200MHz, ppt0=1000W`, December 25, 2026 UTC, [`round4_5_antivalley_cdna4_mi350x.json`](benchmarks/evidence/mi350x/round4_5_antivalley_cdna4_mi350x.json); `503` native `gfx950` kernels across `6` `.so` libraries = `4,636.1 KB`; `616` `__global__` kernels / `196` non-temporal streaming weight kernels across `gfx942` + `gfx950` passing `mall_audit.py` with `0` violations; `8/8` greedy `T = 0.0` `SHA-256` trajectories verified `100%` bit-identical):

- **Direct `sc1` Coherent-MALL Cross-XCD Coherence (Eliminating `buffer_wbl2` L2 Flushes) & `1-Launch` Fusions:** On 8-XCD CDNA4 (`gfx950`), `fence("agent")` / `__ATOMIC_ACQ_REL` triggers `buffer_wbl2` (`4 MiB` XCD L2 writeback/invalidation per CTA). Publishing partials directly to the shared coherent `256 MiB` MALL via `__hip_atomic_store(..., __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)` (`global_store_dword ... sc1`) + `s_waitcnt vmcnt(0)` + per-stream auto-zeroed counters (`global_atomic_add ... sc0`) and reading via `__hip_atomic_load(..., __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)` (`global_load_dword ... sc1`) enables `0-ULP` single-launch reductions:
  - **Mistral 5 (`mistral5.so`):** `mk_m5_gemm_bf16_gate_down_1launch_nt` and `mk_m5_gemm_bf16_fast_{m16,m32}_sk_1launch_nt`, `M`-CU parallel Top-10 router + last-CTA bitmap grouping `mk_m5_moe_rotear_agrupar_1launch` (`16.78 → 6.06 µs` at `M = 16`, **`2.77×`**, recorded in `kernel_microbenchmarks.mistral5_moe_router_m16_us`), `4`-CTA/head GDP recurrence `mk_m5_gdp_{completo,spec}_strided_4cta_bf16` (`160 * B` CTAs for `B <= 2 && T >= 2`, `40 * B` CTAs for `T == 1 || B >= 3`, contributing to **`-10.9%` to `-18.4%`** full-step masked CU idle reduction across `b1_4k_mtp_temp`, `b1_64k_temp`, and `b1_128k_temp`), `128 B` NT `dense_w1` + `512`-CTA `mk_m5_gemm_bf16_fast_part_nt` (`M > 16`), Dual-Stream `ABRIR_RAMO_DIVIDIDO_M_MAX_M5 = 16` (`-36` serial joins/step at `B = 4`), and calibrated `24k/32k`-slice 2-level Tree Top-K (`mk_m5_dsa_topk_fatias_otimo`).
  - **Flash-Next (`flash_decode.so`):** `mk_fn_hc_norm_down_parcial_bf16` + inline `HC K2 <16u, true, 16u>` eliminating `ACQ_REL` `buffer_wbl2` and the 10-CTA tail in `B = 4` (`1,279.74 → 1,083.79 µs` across 96 calls/step at `L = 16` = **`-196.0 µs/step`** in `CUDAGraph`, recorded in `kernel_microbenchmarks.flash_hc_96calls_l16_cudagraph_us`, `0-ULP`), `L >= 1` `8 × L` sharded `kernel_fn_qsa_radix_top512_sharded_fase1` (`b1_128k_temp` step wall `8,353.1 → 7,050.6 µs`, **`-15.6%`**, masked CU idle **`-22.7%`**), and `SPLIT_DV = 5` (`240 <= 256` CUs, 1 single wave vs `288`-CTA spill) GDN replay.
  - **Qwen4 (`qwen4_decode.so`):** `1-launch` `mk_q4_moe_gemm_rotear_silu_quant_1launch_bf16` (`2 <= L <= 8`, `Grid = 321 + 2*L <= 337`, `sc1` coherent MALL, `-40` launches/step, `0-ULP`), branchless 5-comparator `ordenar_4_chaves_desc_u32` `l1/l8/l32` (`Occ = 2`) routers, and `__noinline__` `<2u>/<8u>` register-templated `qsa_radix_top512_sharded` (`VGPR = 58`).
- **Coalesced `32 MiB`-Slab Tier-2 D2H/H2D, Boot-Pinned Page-Index Ring & In-Flight CPU Probing (`host_resources.py`, `qwen4_engine.py`, `flash_next_engine.py`):** Coalesces `60+` recurrent state slices into `1–3` contiguous `32 MiB`-slab PCIe DMAs across both `Qwen4` and `Flash-Next` (`slabs_gpu` contiguous HBM staging + `_copiar_pares_d2h_coalescidos` + `restaurar_estados_lote_gpu`), pre-pins an `8 × 65,536` `int64` page-index ring (`4 MiB`) once in `reservar_na_carga` for non-blocking scatter/gather (`0` runtime `hipHostMalloc` and `0` synchronous `hipMemcpy`, with explicit fallback warning on pin-limit exhaustion), replaces CPU `evento_copia.synchronize()` with GPU `wait_event`, and overlaps CPU BLAKE2b Tier-2 probing with in-flight Mega-Graph execution.

The first table below reports **all 33 paired A/B scenarios** (`Base` = `e2b4be9` compiled with `build_gfx950.sh`, `Opt` = unified Round 3 + Phases 1–3 package, both measured from cold OS page cache on boot and with a 3-run median on `e2e_b8_escalonado`); the second table reports **all 31 `rocprofv3` Round 4 (`G1–G5`) → Round 5 (Unified Opt) hardware windows** (`7` Mistral 5 + `12` Flash-Next + `12` Qwen4) directly from [`round4_5_antivalley_cdna4_mi350x.json`](benchmarks/evidence/mi350x/round4_5_antivalley_cdna4_mi350x.json):

| Model | Scenario (`round4_5_antivalley_cdna4_mi350x.json`) | `step/s` (Base → Opt) | `eng_tok_s` (Base → Opt) | `wall_tok_s` / Boot (Base → Opt) | `mtp_tpp` / TTFT / Parity |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Mistral5-Flash-422B** | Cold Boot *(cold OS page cache)* | — | — | `61.26` → **`44.04 s`** (**`-28.1%`**) | `283.71 GiB` used (`3.98 GiB` free) |
| **Mistral5-Flash-422B** | `decode_4k_b1_t0` (`B=1`, `T=0.0`) | `91.98` → **`91.92`** (`-0.1%`) | `198.59` → **`198.46`** (`-0.1%`) | `198.94` → **`198.76`** (`-0.1%`) | `tpp 2.159 → 2.159`, `0-ULP SHA-256` |
| **Mistral5-Flash-422B** | `decode_64k_b1_t0` (`B=1`, `T=0.0`) | `85.50` → **`86.16`** (**`+0.8%`**) | `179.54` → **`180.94`** (**`+0.8%`**) | `186.32` → **`187.58`** (**`+0.7%`**) | `tpp 2.100 → 2.100`, `0-ULP SHA-256` |
| **Mistral5-Flash-422B** | `decode_4k_b1_temp` (`B=1`, `T=1.0`) | `89.04` → **`87.40`** (`-1.8%`) | `196.68` → **`212.90`** (**`+8.2%`**) | `196.89` → **`213.18`** (**`+8.3%`**) | `tpp 2.209 → 2.436` |
| **Mistral5-Flash-422B** | `decode_4k_b4_temp` (`B=4`, `T=1.0`) | `53.86` → **`52.85`** (`-1.9%`) | `452.66` → **`429.39`** (`-5.1%`) | `356.37` → **`353.03`** (`-0.9%`) | `tpp 2.101 → 2.031` |
| **Mistral5-Flash-422B** | `e2e_b8_escalonado` (`B=8, T=0.0`, 3-run median) | — | `545.25` → **`609.51`** (**`+11.8%`**) | `210.62` → **`210.62`** (`+0.0%`) | `tpp 2.017 → 2.249`, E2E `3,342.5` → **`3,342.5 ms`** (`+0.0%`) |
| **Mistral5-Flash-422B** | `decode_64k_b1_temp` (`B=1`, `T=1.0`) | `81.34` → **`81.47`** (`+0.2%`) | `180.50` → **`186.56`** (**`+3.4%`**) | `186.38` → **`192.82`** (**`+3.5%`**) | `tpp 2.219 → 2.290` |
| **Mistral5-Flash-422B** | `decode_132k_b1_temp` (`B=1`, `T=1.0`) | `76.28` → **`78.73`** (**`+3.2%`**) | `171.64` → **`155.02`** (`-9.7%`) | `185.42` → **`166.14`** (`-10.4%`) | `tpp 2.250 → 1.969` |
| **Mistral5-Flash-422B** | `decode_132k_b4_temp` (`B=4`, `T=1.0`) | `44.58` → **`44.68`** (`+0.2%`) | `368.06` → **`366.40`** (`-0.5%`) | `253.45` → **`261.42`** (**`+3.1%`**) | `tpp 2.064 → 2.050` |
| **Qwen3.8-Flash-Next** | Cold Boot *(cold OS page cache)* | — | — | `78.59` → **`81.54 s`** (`+3.8%`) | `187.29 GiB` used (`100.39 GiB` free) |
| **Qwen3.8-Flash-Next** | `decode_4k_b1_t0` (`B=1`, `T=0.0`) | `159.33` → **`159.27`** (`-0.0%`) | `424.94` → **`424.76`** (`-0.0%`) | `420.50` → **`420.39`** (`-0.0%`) | `tpp 2.667 → 2.667`, `0-ULP SHA-256` |
| **Qwen3.8-Flash-Next** | `decode_4k_b1_mtp3_t0` (`B=1` MTP3, `T=0.0`) | `157.88` → **`158.21`** (`+0.2%`) | `599.93` → **`601.21`** (`+0.2%`) | `599.86` → **`601.18`** (`+0.2%`) | `tpp 3.800 → 3.800`, `0-ULP SHA-256` |
| **Qwen3.8-Flash-Next** | `decode_64k_b1_t0` (`B=1`, `T=0.0`) | `157.14` → **`156.51`** (`-0.4%`) | `444.08` → **`442.31`** (`-0.4%`) | `430.28` → **`428.87`** (`-0.3%`) | `tpp 2.826 → 2.826`, `0-ULP SHA-256` |
| **Qwen3.8-Flash-Next** | `decode_4k_b1_temp` (`B=1`, `T=1.0`) | `152.06` → **`155.04`** (**`+2.0%`**) | `352.32` → **`350.70`** (`-0.5%`) | `352.25` → **`350.70`** (`-0.4%`) | `tpp 2.317 → 2.262` |
| **Qwen3.8-Flash-Next** | `decode_4k_b1_mtp3_temp` (`B=1` MTP3, `T=1.0`) | `156.86` → **`146.41`** (`-6.7%`) | `382.11` → **`413.47`** (**`+8.2%`**) | `382.09` → **`409.12`** (**`+7.1%`**) | `tpp 2.436 → 2.824` |
| **Qwen3.8-Flash-Next** | `decode_4k_b4_temp` (`B=4`, `T=1.0`) | `90.28` → **`93.50`** (**`+3.6%`**) | `933.13` → **`959.68`** (**`+2.8%`**) | `795.28` → **`807.45`** (**`+1.5%`**) | `tpp 2.584 → 2.566` |
| **Qwen3.8-Flash-Next** | `e2e_rajada_tier2_b4` (`8.4k` Tier-2, `B=4, T=0.0`) | — | `1,141.20` → **`1,148.73`** (**`+0.7%`**) | `692.60` → **`704.60`** (**`+1.7%`**) | p100 TTFT `272.31` → **`275.45 ms`** (`+1.2%`) |
| **Qwen3.8-Flash-Next** | `e2e_b8_escalonado` (`B=8, T=0.0`, 3-run median) | — | `1,227.40` → **`1,165.56`** (`-5.0%`) | `532.87` → **`526.02`** (`-1.3%`) | `tpp 3.468 → 3.345`, E2E `1,321.2` → **`1,338.4 ms`** (`+1.3%`) |
| **Qwen3.8-Flash-Next** | `decode_64k_b1_temp` (`B=1`, `T=1.0`) | `145.49` → **`142.83`** (`-1.8%`) | `337.98` → **`327.09`** (`-3.2%`) | `332.44` → **`326.27`** (`-1.9%`) | `tpp 2.323 → 2.290` |
| **Qwen3.8-Flash-Next** | `decode_132k_b1_temp` (`B=1`, `T=1.0`) | `155.84` → **`155.80`** (`-0.0%`) | `350.65` → **`363.47`** (**`+3.7%`**) | `349.57` → **`362.27`** (**`+3.6%`**) | `tpp 2.250 → 2.333` |
| **Qwen3.8-Flash-Next** | `decode_132k_b4_temp` (`B=4`, `T=1.0`)¹ | `92.51` → `64.13`¹ (`-30.7%`¹) | `862.15` → `647.96`¹ (`-24.8%`¹) | `654.53` → `531.41`¹ (`-18.8%`¹) | `tpp 2.330 → 2.526` |
| **Qwen4-35B-A3B** | Cold Boot *(cold OS page cache)* | — | — | `38.03` → **`37.64 s`** (**`-1.0%`**) | `107.91 GiB` used (`179.78 GiB` free) |
| **Qwen4-35B-A3B** | `decode_4k_b1_t0` (`B=1`, `T=0.0`) | `233.79` → **`237.62`** (**`+1.6%`**) | `667.01` → **`677.92`** (**`+1.6%`**) | `653.32` → **`664.03`** (**`+1.6%`**) | `tpp 2.853 → 2.853`, `0-ULP SHA-256` |
| **Qwen4-35B-A3B** | `decode_4k_b1_mtp3_t0` (`B=1` MTP3, `T=0.0`) | `228.51` → **`232.27`** (**`+1.6%`**) | `943.75` → **`959.27`** (**`+1.6%`**) | `943.67` → **`958.84`** (**`+1.6%`**) | `tpp 4.130 → 4.130`, `0-ULP SHA-256` |
| **Qwen4-35B-A3B** | `decode_64k_b1_t0` (`B=1`, `T=0.0`) | `224.18` → **`229.05`** (**`+2.2%`**) | `642.06` → **`656.00`** (**`+2.2%`**) | `641.47` → **`655.55`** (**`+2.2%`**) | `tpp 2.864 → 2.864`, `0-ULP SHA-256` |
| **Qwen4-35B-A3B** | `decode_4k_b1_temp` (`B=1`, `T=1.0`) | `227.09` → **`231.85`** (**`+2.1%`**) | `654.46` → **`597.93`** (`-8.6%`) | `634.49` → **`579.62`** (`-8.6%`) | `tpp 2.882 → 2.579` |
| **Qwen4-35B-A3B** | `decode_4k_b1_mtp3_temp` (`B=1` MTP3, `T=1.0`) | `224.60` → **`223.44`** (`-0.5%`) | `778.03` → **`624.29`** (`-19.8%`) | `761.99` → **`624.28`** (`-18.1%`) | `tpp 3.464 → 2.794` |
| **Qwen4-35B-A3B** | `decode_4k_b4_temp` (`B=4`, `T=1.0`) | `156.34` → **`153.64`** (`-1.7%`) | `1,554.66` → **`1,732.43`** (**`+11.4%`**) | `1,260.94` → **`1,409.44`** (**`+11.8%`**) | `tpp 2.486 → 2.819` |
| **Qwen4-35B-A3B** | `e2e_rajada_tier2_b4` (`8.4k` Tier-2, `B=4, T=0.0`) | — | `1,714.21` → **`1,617.69`** (`-5.6%`) | `1,126.30` → **`1,121.70`** (`-0.4%`) | p100 TTFT `153.90` → **`147.22 ms`** (**`-4.3%`**) |
| **Qwen4-35B-A3B** | `e2e_b8_escalonado` (`B=8, T=0.0`, 3-run median) | — | `1,603.65` → **`1,743.51`** (**`+8.7%`**) | `866.63` → **`858.27`** (`-1.0%`) | `tpp 2.664 → 3.017`, E2E `812.3` → **`820.3 ms`** (`+1.0%`) |
| **Qwen4-35B-A3B** | `decode_64k_b1_temp` (`B=1`, `T=1.0`) | `214.66` → **`216.52`** (**`+0.9%`**) | `525.49` → **`614.91`** (**`+17.0%`**) | `525.74` → **`615.20`** (**`+17.0%`**) | `tpp 2.448 → 2.840` |
| **Qwen4-35B-A3B** | `decode_132k_b1_temp` (`B=1`, `T=1.0`) | `217.48` → **`214.11`** (`-1.5%`) | `535.44` → **`507.45`** (`-5.2%`) | `526.77` → **`499.25`** (`-5.2%`) | `tpp 2.462 → 2.370` |
| **Qwen4-35B-A3B** | `decode_132k_b4_temp` (`B=4`, `T=1.0`) | `139.66` → **`140.03`** (`+0.3%`) | `1,508.33` → **`1,712.30`** (**`+13.5%`**) | `1,194.04` → **`1,308.31`** (**`+9.6%`**) | `tpp 2.700 → 3.057` |

¹ *Single-shot (`repetitions = 1`) `decode_132k_b4_temp` on `opt_unified` Flash-Next (`64.13 step/s`) is an unexplained single-shot outlier at the end of the `537k`-KV + `47.7 GiB` Host-RAM PLE sweep (cause not isolated); under `rocprofv3` Round 5 below, `Qwen3.8-Flash-Next · b4_128k_temp` on the exact same `flash_decode.so` binary measures `10,692.8 → 9,597.4 µs/step` (`-10.2%`).*

| Model & `rocprofv3` Window | Step / Window Wall (R4 → R5) | Dispatches / Step (R4 → R5) | Masked CU Idle in `GPU=100%` (R4 → R5) | `0-CU` Graph Valley / Host No-Compute Block (R4 → R5) | Sustained HBM3E (`%` of `6.87 TB/s` NT Ceiling) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mistral5-Flash-422B** · `e2e_b8_escalonado` *(E2E)* | `3,477.9` → **`3,414.9 ms`** (**`-1.8%`**) | — | — | Host block `246.9` → **`238.7 ms`** (**`-3.3%`**) · `0-CU` `102.1 → 99.7 ms` | Span `199.1` → **`202.4 tok/s`** |
| **Mistral5-Flash-422B** · `b1_128k_temp` | `13,889.2` → **`11,720.2 µs`** (**`-15.6%`**) | `971.7` → **`819.8`** | `2,203.7` → **`1,797.9 µs`** (**`-18.4%`**) | `1438.7` → **`1267.3 µs`** · Geom CU `73.7% → 73.9%` | `52.0%` → **`54.4%`** (`3.57 → 3.74 TB/s`) |
| **Mistral5-Flash-422B** · `b1_4k_mtp_temp` | `10,942.8` → **`10,980.6 µs`** (`+0.3%`) | `810.2` → **`768.5`** | `1,534.3` → **`1,366.6 µs`** (**`-10.9%`**) | `1170.6` → **`1490.0 µs`** · Geom CU `75.3% → 74.0%` | `57.9%` → **`54.4%`** (`3.98 → 3.74 TB/s`) |
| **Mistral5-Flash-422B** · `b1_64k_temp` | `11,094.6` → **`11,092.5 µs`** (`-0.0%`) | `781.1` → **`748.6`** | `1,627.7` → **`1,430.6 µs`** (**`-12.1%`**) | `1169.9` → **`1360.2 µs`** · Geom CU `74.8% → 74.8%` | `53.9%` → **`53.4%`** (`3.70 → 3.67 TB/s`) |
| **Mistral5-Flash-422B** · `b4_128k_temp` | `14,971.9` → **`16,142.7 µs`** (`+7.8%`) | `624.7` → **`678.0`** | `1,526.2` → **`1,467.8 µs`** (**`-3.8%`**) | `1465.4` → **`1752.6 µs`** · Geom CU `80.0% → 80.1%` | `50.2%` → **`48.2%`** (`3.45 → 3.31 TB/s`) |
| **Mistral5-Flash-422B** · `b4_4k_mtp_temp` | `16,904.0` → **`13,677.5 µs`** (**`-19.1%`**) | `767.9` → **`628.8`** | `1,425.3` → **`1,118.8 µs`** (**`-21.5%`**) | `1411.2` → **`1382.7 µs`** · Geom CU `83.3% → 81.7%` | `57.2%` → **`55.7%`** (`3.93 → 3.83 TB/s`) |
| **Mistral5-Flash-422B** · `b4_64k_temp` | `15,411.0` → **`13,405.6 µs`** (**`-13.0%`**) | `683.5` → **`595.9`** | `1,452.3` → **`1,222.3 µs`** (**`-15.8%`**) | `1446.9` → **`1653.2 µs`** · Geom CU `81.2% → 78.6%` | `34.9%` → **`36.8%`** (`2.40 → 2.53 TB/s`) |
| **Qwen3.8-Flash-Next** · `e2e_b8_escalonado` *(E2E)* | `1,664.4` → **`1,862.9 ms`** (`+11.9%`) | — | — | Host block `387.4` → **`465.3 ms`** (`+20.1%`) · `0-CU` `59.8 → 83.1 ms` | Span `434.8` → **`389.0 tok/s`** |
| **Qwen3.8-Flash-Next** · `e2e_transicao_dflash2_b4_t0` *(E2E)* | `721.0` → **`751.5 ms`** (`+4.2%`) | — | — | Host block `183.9` → **`218.0 ms`** (`+18.5%`) · `0-CU` `26.1 → 33.6 ms` | Span `536.5` → **`521.0 tok/s`** |
| **Qwen3.8-Flash-Next** · `e2e_transicao_dflash2_b4_temp` *(E2E)* | `838.9` → **`828.3 ms`** (**`-1.3%`**) | — | — | Host block `201.0` → **`228.5 ms`** (`+13.7%`) · `0-CU` `35.1 → 38.4 ms` | Span `437.8` → **`450.8 tok/s`** |
| **Qwen3.8-Flash-Next** · `b1_128k_temp` | `8,353.1` → **`7,050.6 µs`** (**`-15.6%`**) | `870.3` → **`785.6`** | `2,088.5` → **`1,614.3 µs`** (**`-22.7%`**) | `731.0` → **`352.1 µs`** · Geom CU `66.3% → 72.1%` | `36.0%` → **`39.9%`** (`2.47 → 2.74 TB/s`) |
| **Qwen3.8-Flash-Next** · `b1_4k_dflash2_temp` | `15,009.2` → **`7,790.2 µs`** (**`-48.1%`**) | `805.5` → **`856.5`** | `1,633.7` → **`1,627.9 µs`** (`-0.4%`) | `8230.2` → **`650.2 µs`** · Geom CU `34.3% → 70.8%` | `18.3%` → **`38.0%`** (`1.26 → 2.61 TB/s`) |
| **Qwen3.8-Flash-Next** · `b1_4k_mtp3_minp` | `6,922.3` → **`9,445.5 µs`** (`+36.5%`) | `786.8` → **`996.0`** | `1,642.4` → **`1,920.7 µs`** (`+16.9%`) | `246.0` → **`1021.4 µs`** · Geom CU `72.7% → 68.9%` | `38.7%` → **`35.5%`** (`2.66 → 2.44 TB/s`) |
| **Qwen3.8-Flash-Next** · `b1_4k_mtp3_temp` | `7,908.5` → **`7,081.5 µs`** (**`-10.5%`**) | `874.8` → **`814.1`** | `1,753.5` → **`1,509.1 µs`** (**`-13.9%`**) | `571.8` → **`344.3 µs`** · Geom CU `70.6% → 73.8%` | `38.1%` → **`38.0%`** (`2.62 → 2.61 TB/s`) |
| **Qwen3.8-Flash-Next** · `b1_64k_temp` | `12,395.2` → **`8,406.4 µs`** (**`-32.2%`**) | `1213.1` → **`907.7`** | `2,637.8` → **`1,792.5 µs`** (**`-32.0%`**) | `1844.0` → **`746.0 µs`** · Geom CU `63.9% → 69.8%` | `32.2%` → **`37.7%`** (`2.21 → 2.59 TB/s`) |
| **Qwen3.8-Flash-Next** · `b4_128k_temp` | `10,692.8` → **`9,597.4 µs`** (**`-10.2%`**) | `733.6` → **`735.8`** | `1,923.2` → **`1,926.9 µs`** (`+0.2%`) | `183.5` → **`151.6 µs`** · Geom CU `80.3% → 78.4%` | `41.3%` → **`44.3%`** (`2.84 → 3.04 TB/s`) |
| **Qwen3.8-Flash-Next** · `b4_4k_mtp3_minp` | `9,639.9` → **`9,377.9 µs`** (**`-2.7%`**) | `731.6` → **`733.3`** | `1,917.9` → **`1,943.8 µs`** (`+1.4%`) | `191.9` → **`165.5 µs`** · Geom CU `78.2% → 77.5%` | `45.7%` → **`45.1%`** (`3.14 → 3.10 TB/s`) |
| **Qwen3.8-Flash-Next** · `b4_4k_mtp3_temp` | `9,355.0` → **`9,278.5 µs`** (**`-0.8%`**) | `731.5` → **`732.7`** | `1,763.6` → **`1,826.5 µs`** (`+3.6%`) | `169.8` → **`191.4 µs`** · Geom CU `79.4% → 78.3%` | `47.2%` → **`45.6%`** (`3.24 → 3.13 TB/s`) |
| **Qwen3.8-Flash-Next** · `b4_64k_temp` | `9,315.5` → **`9,278.5 µs`** (`-0.4%`) | `730.5` → **`733.9`** | `1,806.1` → **`1,879.3 µs`** (`+4.1%`) | `147.5` → **`155.6 µs`** · Geom CU `79.0% → 78.1%` | `47.0%` → **`45.3%`** (`3.23 → 3.11 TB/s`) |
| **Qwen4-35B-A3B** · `e2e_b8_escalonado` *(E2E)* | `1,051.8` → **`1,056.2 ms`** (`+0.4%`) | — | — | Host block `276.5` → **`283.6 ms`** (`+2.6%`) · `0-CU` `67.1 → 65.4 ms` | Span `679.1` → **`676.6 tok/s`** |
| **Qwen4-35B-A3B** · `e2e_transicao_dflash2_b4_t0` *(E2E)* | `455.9` → **`458.3 ms`** (`+0.5%`) | — | — | Host block `127.4` → **`130.8 ms`** (`+2.7%`) · `0-CU` `26.1 → 24.5 ms` | Span `846.3` → **`838.5 tok/s`** |
| **Qwen4-35B-A3B** · `e2e_transicao_dflash2_b4_temp` *(E2E)* | `511.6` → **`511.4 ms`** (`-0.0%`) | — | — | Host block `129.2` → **`123.3 ms`** (**`-4.5%`**) · `0-CU` `28.7 → 30.4 ms` | Span `739.2` → **`741.3 tok/s`** |
| **Qwen4-35B-A3B** · `b1_128k_temp` | `5,830.2` → **`5,458.9 µs`** (**`-6.4%`**) | `769.4` → **`681.2`** | `1,546.5` → **`1,321.2 µs`** (**`-14.6%`**) | `247.2` → **`257.5 µs`** · Geom CU `69.2% → 71.1%` | `27.8%` → **`27.5%`** (`1.91 → 1.89 TB/s`) |
| **Qwen4-35B-A3B** · `b1_4k_dflash2_temp` | `5,122.7` → **`5,073.8 µs`** (**`-1.0%`**) | `704.5` → **`662.4`** | `1,301.2` → **`1,160.1 µs`** (**`-10.8%`**) | `175.2` → **`178.9 µs`** · Geom CU `71.2% → 73.6%` | `28.5%` → **`28.2%`** (`1.96 → 1.94 TB/s`) |
| **Qwen4-35B-A3B** · `b1_4k_mtp3_minp` | `5,542.8` → **`6,119.9 µs`** (`+10.4%`) | `752.5` → **`774.6`** | `1,409.8` → **`1,331.5 µs`** (**`-5.6%`**) | `182.5` → **`405.5 µs`** · Geom CU `71.3% → 71.6%` | `27.4%` → **`25.8%`** (`1.88 → 1.77 TB/s`) |
| **Qwen4-35B-A3B** · `b1_4k_mtp3_temp` | `5,290.8` → **`5,680.2 µs`** (`+7.4%`) | `735.0` → **`733.7`** | `1,325.1` → **`1,223.6 µs`** (**`-7.7%`**) | `174.5` → **`383.2 µs`** · Geom CU `71.7% → 71.7%` | `27.8%` → **`26.3%`** (`1.91 → 1.81 TB/s`) |
| **Qwen4-35B-A3B** · `b1_64k_temp` | `12,184.6` → **`9,888.9 µs`** (**`-18.8%`**) | `1469.6` → **`1167.0`** | `2,890.2` → **`2,102.5 µs`** (**`-27.3%`**) | `1400.4` → **`826.4 µs`** · Geom CU `64.8% → 70.4%` | `24.2%` → **`25.3%`** (`1.66 → 1.74 TB/s`) |
| **Qwen4-35B-A3B** · `b4_128k_temp` | `6,267.3` → **`6,258.8 µs`** (`-0.1%`) | `662.6` → **`662.9`** | `1,060.9` → **`1,073.1 µs`** (`+1.1%`) | `205.1` → **`230.3 µs`** · Geom CU `79.8% → 79.2%` | `29.3%` → **`28.8%`** (`2.01 → 1.98 TB/s`) |
| **Qwen4-35B-A3B** · `b4_4k_mtp3_minp` | `6,237.6` → **`6,221.4 µs`** (`-0.3%`) | `658.7` → **`658.6`** | `1,065.0` → **`1,070.8 µs`** (`+0.5%`) | `186.7` → **`205.7 µs`** · Geom CU `80.0% → 79.4%` | `27.9%` → **`27.5%`** (`1.92 → 1.89 TB/s`) |
| **Qwen4-35B-A3B** · `b4_4k_mtp3_temp` | `6,053.1` → **`6,083.6 µs`** (`+0.5%`) | `659.3` → **`660.5`** | `967.7` → **`1,001.1 µs`** (`+3.5%`) | `188.0` → **`195.0 µs`** · Geom CU `80.9% → 80.4%` | `30.1%` → **`29.5%`** (`2.07 → 2.03 TB/s`) |
| **Qwen4-35B-A3B** · `b4_64k_temp` | `6,202.1` → **`6,118.7 µs`** (**`-1.3%`**) | `661.5` → **`662.8`** | `1,024.1` → **`1,035.2 µs`** (`+1.1%`) | `213.2` → **`203.2 µs`** · Geom CU `80.1% → 79.7%` | `26.3%` → **`26.3%`** (`1.81 → 1.81 TB/s`) |

Evidence: [`round4_5_antivalley_cdna4_mi350x.json`](benchmarks/evidence/mi350x/round4_5_antivalley_cdna4_mi350x.json).
