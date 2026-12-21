# REDLINE v1.0 — CDNA3 (`gfx942`) Architecture & Engineering Reference

> Technical reference for **AMD Instinct MI300X** (`gfx942`, 304 CUs, 8 XCDs, 192 GiB HBM3 @ 5.3 TB/s, ROCm 10.2) — written for ROCm compiler, kernel, and GPU architecture engineers.

---

## 1. Design Philosophy: Silicon-First, Framework-Free

Running complex hybrid LLMs (Sparse MoE + Gated DeltaNet + Sparse QSA Top-512 + Hyper-Connections + Engram PLE) at high single-GPU efficiency on CDNA3 exposes three hardware bottlenecks:
1. **Dispatch & Host Overhead:** 700–1,000+ small kernels per decode step starve the 304 CUs whenever host launch latency or dynamic metadata preparation leaks into the decode loop.
2. **XCD L2 Fragmentation:** The MI300X contains **8 independent XCDs**, each with a **4 MiB private L2 cache** connected via Infinity Fabric to a 256 MiB MALL (Infinity Cache) and 8 HBM3 stacks. Naive workgroup grids scatter shared activations across all 8 XCDs, multiplying effective traffic.
3. **Register Pressure & Occupancy Collapse:** Exceeding `128` VGPRs per thread drops occupancy below 4 waves/SIMD, exposing HBM3 latency on skinny GEMMs and sparse MoE decode.

**REDLINE v1.0** addresses all three by owning the entire vertical stack in **5 standalone HIP translation units (`448` kernels, `3.94 MB` total)** and **slot-agnostic Full-Step HIP Graphs**.

---

## 2. CDNA3 (`gfx942`) Hardware Principles Applied in REDLINE

REDLINE's kernel grid shapes, precision choices, and host-GPU overlap reflect measured CDNA3 hardware behavior on MI300X:

| Architectural Decision | Rationale on CDNA3 (`gfx942`) |
| :--- | :--- |
| **Compact `N`-grids + explicit `swizzle_xcd8_linear`** | Over-splitting `N` duplicates input activation `x` reads across the **8 private 4 MiB XCD L2 caches**. Keeping `N`-tiles aligned to XCDs (`hw_xcd = hw_wg & 7`) maximizes L2 hit rate and avoids cross-XCD traffic. |
| **BF16 weights on compact 5-layer DFlash2 draft** | For small drafts that benefit from MALL/L2 reuse, BF16 avoids software FP8 dequant VALU overhead while keeping the draft footprint compact (`< 1 GiB`). |
| **Dedicated lightweight `rmsnorm_gate` before `out_proj`** | Fusing `rmsnorm_gate` into an `N`-tiled `out_proj` prologue would recompute the norm `256–320×` across CTAs; keeping it as a single lightweight kernel is faster end-to-end. |
| **Asynchronous launch-ahead host-GPU overlap** | Replaying Full-Step HIP Graphs asynchronously while the host decodes/streams step `t-1` beats synchronous per-step event waits on low-latency `B = 1` streams. |
| **Batch-gated 1-pass vs Split-KV QSA** | Single-pass dense QSA eliminates Split-KV Phase 2 launch latency at low batch (`B == 1` on Flash-Next, `B <= 2` on Qwen4), while Split-KV scales better across 304 CUs at `B >= 3`. |

On quiet MI300X silicon (`rocprofv3` `10 µs` trace), a single `B = 1` Flash-Next DFlash2 `T = 8` step runs in **`9.19 ms`** across **`742` HIP Graph dispatches** with **`97.4%` GPU busy time** (`240 µs` total inter-kernel gaps).

---

## 3. Core Kernel & Runtime Subsystems

### 3.1 ELF / ISA Discipline (`gfx942`, ROCm 10.2)
All production libraries pass an automated post-compile ELF/ISA audit (`llvm-readobj --notes` + `llvm-objdump -d --mcpu=gfx942`):
- **100% Occ=4 Mega-Graph Decode (`VGPR <= 128`)**: `flash_decode.so` (`max_vgpr=126`, 146 kernels), `qwen4_decode.so` (`max_vgpr=128`, 171 kernels), `dflash2_draft.so` (`max_vgpr=124`, 45 kernels).
- **Zero Spill Across All 5 Production Libraries**: `0` VGPR spill, `0` SGPR spill, `0 B` private segment across all **448** kernels (`prefill.so`, `flash_decode.so`, `qwen4_decode.so`, `dflash2_draft.so`, `speculative_tree.so`).
- **Zero `ds_bpermute` in Decode & 256 MiB MALL Shield**: All **362** Mega-Graph decode/draft kernels eliminate `ds_bpermute_b32` via hardware DPP (`row_shr`, `row_bcast`) and XOR-swizzled LDS, while the fail-loud static MALL gate (`redline/tools/weight_entropy_and_mall_audit.py`) enforces `__builtin_nontemporal_load` across `90` streaming `grid_m=1` weight kernels and temporal L2/MALL reuse across `8` `grid_m>1` 2D/split-L kernels (`0` violations across `294` `__global__` kernels) to keep KV and activations resident in the 256 MiB MALL.

### 3.2 Full-Step Mega-Graphs (`B = 1..8`, Greedy & `T > 0`)
- Pre-captured at startup for every bucket `B ∈ {1, 2, 3, 4, 5, 6, 7, 8}` (eliminating batch-padding waste on `B = 3, 5, 6, 7`) and both short (`pos <= 2048`) and long (`> 2048`) regimes.
- **Zero `at::native::` inside captured graphs**: All control transitions (token selection, draft root preparation, `pos` increment, multimodal `mrope_delta`, compact D2H output packing) run as native 1-CTA HIP kernels inside the graph.

### 3.3 Sparse MoE FP8 (512E Top-10 Flash / 256E Top-8 Qwen4)
- **Heterogeneous Fused Router (`moe_rotear_silu_quant_a`)**: Computes Top-K routing, expert-grouped index packing (`atomicOr` in LDS only, `0` FP32 `atomicAdd`), shared-expert SiLU, and online FP8 E4M3FNUZ `1×128` activation quantization in a single launch.
- **MFMA `16×16×16` FP8 Gate+Up (`sn40_sk5` / `sn16_sk8` / `sk4`)**: 128-bit `carregar_u4_nt` weight loads, 6-instruction `cndmask` FP8 unpacking, double-buffered L2-before-NT prefetch, and direct `down_scatter_n64_f32_fp8` with zero intermediate quantization launch.
- **4-in-1 Epilogue (`moe_shared_down_reduce_hc_injetar`)**: Fuses shared-expert down-projection, routed-expert reduction, and Hyper-Connection residual injection in a single `Block=1024` kernel.

### 3.4 Gated DeltaNet (GDN) Deferred Register-Replay (`0-ULP`)
- Replaces speculative `S`-state snapshots and rollback kernels with a ping-pong ring of compact `S`-state deltas (`stride = 260`).
- Runs with **`0` rollback launches** in steady-state decode (`B = 1..8`, MTP3 `T=4` and DFlash2 `T=8`) and **bit-exact `0-ULP` parity** (`libm.fmaf` accumulation order preserved).

### 3.5 Sparse QSA Top-512 (Short 1-Pass + Long-Context 64k–262k)
- **Short Regime (`pos <= 2048`):** Fused 1-pass QSA + sigmoid gate (`B=1` Flash / `B<=2` Qwen4), `0-ULP` bit-exact with 2-pass Split-KV.
- **Long Regime (`64k–262k`):**
  - **2-Page NT Indexer**: Grid aligned to `304` CUs (`1216 / B`) with `float4` coalesced score writes.
  - **Register-Resident Radix Top-512 (`kRegChunks = 16`)**: Single-pass HBM3 radix selection (`G <= 65,536`) using DPP 16-lane prefix sums.
  - **2-Stage K/V Split-KV (`NSPLIT = 64` for `L <= 8`)**: Zero extra VRAM, followed by a 0-LDS, 0-barrier 1-wave64 `combinar_gate_bf16` epilogue.

### 3.6 Exact INT8 Zero-Copy `lm_head` Pruning (`PODA-2`, `0-ULP`)
- Builds a compact INT8 per-row shadow of `lm_head.weight` (`487–606 MiB` HBM3) at boot in `0.20–0.24 s`.
- **Phase 1 (MFMA INT8):** Computes exact upper/lower logit bounds for all `248,320` vocab rows (`2×` less HBM3 traffic).
- **Phase 2 (Filter):** Provably prunes `>99.5%` of impossible vocabulary candidates.
- **Phase 3 (Exact BF16 Refine & `CABECA-PODA` Top-K at `T > 0`):** Evaluates exact BF16 dot products on surviving candidates (`-Inf` on pruned rows) — **100% bit-exact (`0-ULP`)** for greedy `argmax`, DFlash2 Top-16 (`736/736` exact Top-16 IDs, `max_d = 0.00000`), and `T > 0` Top-K sampling (`1 <= top_k <= 64` with fused `presence_penalty` and `-Inf` `0xFF80` histogram fast-skip for `L <= 8`).

### 3.7 Zero-Copy Fork Copy-on-Write (`CoW`) & Tier-2 Pinned RAM Cache
- Multi-user shared prefixes share physical QSA KV pages via **refcounted Copy-on-Write (`CoW`)** with zero-eviction Fork checkpoint inheritance and `O(removed)` suffix-lookup rollback — only the trailing partial page is isolated on write (`~85%` fewer QSA pages at `128k × B=8`).
- Pre-warmed `4 GiB` pinned host slabs (`up to 133 GiB` Tier-2 RAM cache budget on Qwen4, `86 GiB` on Flash-Next) plus suffix-coalesced admission keep `64k–128k` `B=8` hit TTFT down to `34–50 ms` on Qwen4 and `53–123 ms` on Flash-Next.

---

## 4. Extensibility to Next-Gen Instinct (`MI355` / `MI455`)

Hardware constants (`model_dimensions.h`), XCD swizzle helpers (`swizzle_xcd8_linear`), explicit `16×16×16` MFMA wrappers, and the automated ELF/ISA build gate are cleanly isolated so porting REDLINE v1.0 to **CDNA4 (`MI355X`)** and future Instinct GPUs requires only updating architecture-specific CU/XCD parameters and re-running the ELF and numerical verification gates.
