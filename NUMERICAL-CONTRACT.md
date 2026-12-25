# REDLINE — Numerical Contract

> **Policy:** **Original Checkpoint Precision (`FP8` / `MXFP4` / `BF16`, no re-quantization and no lossy KV or attention compression) & Exact `δ = 0` Speculative Verification.** Weights keep the format they were published in, zero lossy KV eviction or approximate attention, zero `-fast` approximate math flags, `0-ULP` exact `CABECA-PODA` vocabulary pruning, bounded Split-K FP32 tree accumulation (`D-R28-2` / `D-R29-2` below), and zero speculative distribution distortion (`δ = 0` relative to the executing target forward pass).

---

## 1. Verification Guarantees

REDLINE v2.0 enforces four strict numerical invariants across all kernels and runtimes:

| Invariant | Scope | Requirement |
| :--- | :--- | :--- |
| **IEEE-754 Edge-Value Parity** | `NaN`, `±Inf`, `-0.0`, ties | Preserves exact PyTorch/IEEE-754 semantics: sticky `NaN` propagation (`0x7FC0` canonical BF16 qNaN and fail-loud sampling abort), empty softmax masks (`l_tot == 0 -> NaN`), and deterministic lowest-index tie-breaking in `argmax` / `topk`. |
| **BF16 GEMM FP32-Accumulation Bound (`D-R28-2` / `D-R29-2`)** | Custom Split-K / dual GEMMs | **Target primary gate (`D-R28-2`, `native_dentro`):** `max_ulp <= 1` vs `rocBLAS` and `frac(> 0 ULP) <= 0.1%`. **Near-zero destructive-cancellation adjudication (`D-R29-2`):** when a `K >= 2048` Split-K reduction exceeds `1 ULP` vs `rocBLAS` (`native_fora` under strict `D-R28-2`), promotion requires `rocBLAS` itself to exhibit `>= 10 ULP` FP32 cancellation noise (`ref_vs_fp32_max_ulp >= 10`), `frac(> 0 ULP) <= 0.1%`, `frac(> 1 ULP) <= 0.005%`, `cnt(> 4 ULP) <= 1` (`frac <= 0.002%`), and `max_abs <= 1e-3` (`2^-10`), with runtime opt-out (`QWEN4_GEMM_DUPLO_ZERO_ROCBLAS=0`) preserved. **Draft-only projections (`draft::mtp.*`):** `max_ulp <= 4` and `frac(> 1 ULP) <= 0.01%` (`D-R29-2`, verified downstream by the exact `δ = 0` target verifier). |
| **Same-Frame Verdict & Promotion Gate** | Real-weight GPU verification | Every same-frame silicon proof records the strict `D-R28-2` tag (`native_dentro` vs `native_fora` vs `baseline_instavel` when `Original × Original` is non-deterministic); any `native_fora` shape is rejected unless it satisfies every quantitative `D-R29-2` bound above and retains a documented `rocBLAS` opt-out flag. Absence of runtime error is never treated as numerical approval. The accepted exceptions are in Sections 5, 8, and 9. |
| **Exact `δ = 0` Speculative Sampling** | `T > 0` (`top_k`, `top_p`, `min_p`, `pp`) | Target marginal distribution is preserved with `δ = 0` distortion relative to non-speculative target execution for both **Leviathan** (MTP3 `B = 1..8`) and **Sun et al. Block Verification** (DFlash2 `B = 1..2`), reusing the bit-identical `W_tot` normalization across acceptance and residual phases. |

---

## 2. Verified Bit-Exact (`0-ULP`) Subsystems

Verified **bit-exact (`0-ULP`)** on AMD Instinct MI300X silicon:
- **Cold Prefill (`8k / 64k / 128k`):** `6/6` `EXACT` greedy token parity across both Qwen3.8-Flash-Next and Qwen4-35B-A3B.
- **Flash-Next Decode:** Bit-exact greedy parity (`EXACT(512t)` short code, `EXACT` short prose, `EXACT(256t)` 64k long context).
- **GDN Deferred Register-Replay & Multi-Step Tree/Lookup Verify:** `0-ULP` bit-exact (`uint32` IEEE-754 identical with `libm.fmaf` and exact FP32 sigmoid division) vs snapshot+rollback and `prefill.so` across `accepted ∈ {1, 2, 3, 4, 8}`.
- **Exact INT8 `PODA-2` & `CABECA-PODA` Top-K `lm_head`:** `736/736` bit-exact Top-16 IDs (`max_d = 0.00000`) on MI300X across `M ∈ {1, 7, 8, 14, 16}`, `0-ULP` greedy `argmax`, and `0-ULP` exact Top-K (`1 <= top_k <= 64`) at `T > 0` with fused `presence_penalty` (`±|pp|`) and `-Inf` (`0xFF80`) pruned-row fast-skip vs dense BF16.
- **Single-Pass Dense QSA, 1-Wave Dual Skinny `sk4n3_l16` & Fused MTP3 Prologue:** `0-ULP` bit-exact against 2-pass Split-KV dense, 2-wave `sk4n3_l32`, and unfused `gemma_rmsnorm`.

---

## 3. Exact Distribution-Preserving Speculative Sampling (`δ = 0`)

At `T > 0`, speculative verification runs 100% on GPU inside HIP Graphs without approximating probabilities:
1. **16-Bit Exact BF16 Histogram in L2:** Maps every finite BF16 logit bit-pattern (`0..65535`) monotonically with zero quantization error; `NaN` or `+Inf` triggers immediate fail-loud abort (`accepted = 0`, `RuntimeError` on host).
2. **53-Bit `double` Monotonic Prefix-Max Partition & Bit-Identical `W_tot` Reuse:** Guarantees strictly disjoint, contiguous CDF intervals `[p_start, p_end)` across 1,024-thread CTAs with zero 1-ULP gap or race, and reuses the exact IEEE-754 FP64 `W_tot` computed in Phase 1 during Phase 3 residual sampling.
3. **Deterministic Tie-Breaking:** Ties on `top_k` / `top_p` boundaries resolve strictly by smallest vocabulary index, matching PyTorch CPU reference.

---

## 4. Same-Frame Per-Tensor ULP Attestation (Qwen4 Dual-GEMM & Skinny Projections)

Where Qwen4 fuses `qkv_proj + idx_proj` and `PLE key_proj + value_proj` or replaces small `M <= 32` rocBLAS calls (`draft::mtp.fc_*`) with custom MFMA Split-K skinny kernels, FP32 tree accumulation order differs from `rocBLAS`'s internal tiling. Below is the exact **same-frame MI300X silicon attestation** (`benchmarks/evidence/mi300x/prova_dr28_4_t5b_qwen4.json`) measured on real Qwen4-35B-A3B weights and a real **`125,866`-token** long-context frame (`G = 31,467` compressed groups across all **10/10 QSA layers**; `Original × Original` verified deterministic `0 ULP`):

| Projection / Same-Frame Chain | Shapes Tested | `max_ulp` (vs `rocBLAS`) | `frac > 0 ULP` | `frac > 1 ULP` | Gate Verdict (Section 1 Contract) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **QSA `qkv_proj`** (dual vs single HIP) | `L = 1, 4, 8, 16, 32` | **`0`** | **`0.000%`** | **`0.0000%`** | **`PASS` (0-ULP bit-exact)** |
| **QSA `idx_proj` + Radix Top-512 + Split-KV (10/10 QSA layers, 125.8k ctx)** | `pos = 125,866, L = 4`<br>(`40` tokens × `512` = `20,480` groups) | `idx`: **`<= 1`**<br>`gated`: **`0`** | `idx`: **`<= 0.08%`**<br>`gated`: **`0.000%`** | **`0.0000%`** | **`PASS`** — **`0` Top-512 swaps (`100.0000%` overlap)** and **`0-ULP` bit-exact Split-KV output across 10/10 layers** |
| **`draft::mtp.fc_embedding`** *(draft-only, `δ = 0` target-verified)* | `M = 1, 4, 8, 16, 32` | `0..1` (`M<=16`), `3` (`M=32`) | **`0.000%..0.018%`** | `0%` (`M<=16`), `0.0015%` (`M=32`) | **`PASS`** (within draft `max_ulp <= 4`, `frac > 1 ULP <= 0.01%`; `0` impact on target `δ = 0`) |
| **`draft::mtp.fc_hidden`** *(draft-only, `δ = 0` target-verified)* | `M = 4, 8, 16, 32` | `0` (`M<=8`), `1` (`M=16`), `2` (`M=32`) | **`0.000%..0.008%`** | `0%` (`M<=16`), `0.0015%` (`M=32`) | **`PASS`** (within draft `max_ulp <= 4`, `frac > 1 ULP <= 0.01%`; `0` impact on target `δ = 0`) |
| **`PLE value_proj`** (dual vs rocBLAS) | `L = 1, 4, 8, 16, 32` | **`0..1`** | **`0.000%..0.027%`** | **`0.0000%`** | **`PASS`** across 100% of `L` |
| **`PLE key_proj` (`L = 1, 4`)** | `L = 1, 4` | **`1`** | **`0.012%..0.024%`** | **`0.0000%`** | **`PASS` (`D-R28-2` `native_dentro`)** |
| **`PLE key_proj` (`L = 8, 16, 32`)** | `L = 8, 16, 32` (`65k..262k` elems) | `5` (`L=8, 16`), `16` (`L=32`)<br>*(`max_abs = 9.77e-4 = 2^-10`)* | **`0.013%..0.024%`** (`<< 0.1%`) | `0.0015%..0.0031%` (`2` elems at `L=8,16`; `4` elems at `L=32`; `cnt_gt_4 = 1`) | **`PASS` under `D-R29-2` (`native_fora` under strict `<=1 ULP` `D-R28-2`)** — across `65,536..262,144` outputs (`K = 2048` dot product), only `2..4` near-zero cancellation elements exceed `1 ULP` (`cnt_2_a_4 = 1..3`, `cnt_gt_4 = 1`, `max_abs = 9.77e-4 <= 1e-3`), where both Split-K (`16..24 ULP` vs FP32) and `rocBLAS` itself (`12..40 ULP` vs FP32: `12` at `L=8,16`, `40` at `L=32`) experience FP32 cancellation noise. Set **`QWEN4_GEMM_DUPLO_ZERO_ROCBLAS=0`** to fall back to `F.linear` (`rocBLAS`) bit-for-bit. |

---

## 5. Accepted Exception: Qwen4 Batched MoE on MI350X

On `gfx950`, Qwen4 decode with several requests (up to `32` tokens per step) uses the same MoE route as a single request: `kernel_q4_moe_decode_gate_up_sn16_sk8_fp8` followed by `kernel_q4_moe_decode_down_scatter_f32_fp8`. The previous batched route (`sk4`) added the partial sums in another order, so the two do not meet the strict `D-R28-2` bound when compared with each other. **This exception covers only that change of route. It does not relax `D-R28-2` or `D-R29-2` for any other kernel, model or GPU.**

Measured on MI350X with the real weights and activations of Qwen4-35B-A3B, in `205` MoE calls of `32` tokens across the `41` layers (`13.4` million BF16 values):

| Compared with FP64 | Previous route | Accepted route |
| :--- | :---: | :---: |
| Mean relative error | `4.8036e-4` | `4.8054e-4` |
| Largest relative error | `7.139e-3` | `7.139e-3` |
| BF16 values that differ from FP64 | `16.019%` | `16.024%` |
| BF16 values more than `1 ULP` from FP64 | `4.051%` | `4.053%` |

- **Between the two routes:** `0.081%` of the BF16 values differ and `0.016%` (`2,192`) differ by more than `1 ULP`. The largest difference is `29,010 ULP`. These numbers are outside `D-R28-2` and also outside the `0.005%` of `D-R29-2`.
- **Why it is accepted:** the error against FP64 is equivalent. The accepted route has `0.04%` more mean error, and its error is lower or equal in `104` of the `205` calls.
- **Repeatability:** `20` repetitions of each call gave the same bits, and a repeated batch gave the same text in `40` of `40` cases.
- **Effect on the text:** batched answers can differ from those of the previous version. In `40` texts of `160` tokens, `6` were identical to the same request running alone, against `3` before.
- **Single request:** the code of the kernels it uses did not change, and the output was identical in the `22` requests tested.
- **Fallback:** there is no switch for the previous route.

---

## 6. Not Promised: The Same Greedy Text in Every Batch Size

A request that runs alone gives the same greedy text every time. On the Qwen models, the same request inside a batch can give another text.

| MI350X, `8` prompts, greedy, up to `300` tokens | Alone, repeated | In a batch of 8, equal to alone |
| :--- | :---: | :---: |
| Qwen4-35B-A3B | `8` of `8` | `0` of `40` |
| Qwen3.8-Flash-Next | `8` of `8` | `5` of `40` |
| Mistral5-Flash-422B, before version 2.0.0 | `8` of `8` | `40` of `40` |

- **Mistral 5 since version 2.0.0:** the result of the table no longer holds. A step of `1` token and a step of `2` or more add the partial sums in different orders (Section 8), so a batched answer can differ from the same request running alone. How often it does was not measured.
- **Cause:** for speed, the kernels split the work in a different way for each batch size. The partial sums are added in another order, and the last bit of some values changes.
- **`δ = 0`:** speculation is exact relative to the target pass that runs. It does not make the passes of two batch sizes equal.

Evidence: [`batch_vs_alone.json`](benchmarks/evidence/mi350x/batch_vs_alone.json).

---

## 7. What a Repeated `seed` Depends On

A request with `seed` and a temperature above `0` runs its decode steps alone, so the other requests do not change its rounding. At temperature `0` nothing is drawn, and `seed` has no effect.

- **Prompt reading:** the engine reads the prompt of a request with `seed` in chunks of a fixed size, with or without other requests: up to `4,096` tokens on Qwen4 and Flash-Next, and `2,048` on Mistral 5. A long prompt with `seed` therefore takes longer to read on an idle GPU.
- **Prefix cache:** the first request reads the whole prompt, and a repeated one can start from the cached prefix. The chunks are then different, and the answer can change. Send `cache_prompt: false` in both requests to avoid it.

---

## 8. Accepted Exception: Mistral 5 Decode on MI350X

Version 2.0.0 has faster kernels for the decode of Mistral 5. In six projections they add the partial sums in more slices (`Split-K`), and each of the six leaves `D-R28-2` and `D-R29-2`, or the draft-only bound, in at least one step size. **This exception covers only these six projections, with `2` to `32` tokens per step. It does not relax the bounds for any other kernel, model or GPU.**

**These numbers come from random Gaussian inputs, not from the weights of the model. The error of these kernels with the real weights and activations of Mistral 5 was not measured.** Each row has the worst value among steps of `4`, `8`, `16` and `32` tokens:

| Projection `[N, K]` | Slices, before → now | Largest difference vs `rocBLAS` | Values more than `1 ULP` from `rocBLAS` | Largest absolute difference | Largest error vs FP32: now / `rocBLAS` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `idx_wq_b` `[1024, 5632]` | `4 → 8` | `2 ULP` | `0.0031%` | `2.4e-4` | `1` / `2 ULP` |
| `moe_sh_w1` `[1536, 5632]` | `1 → 8` | `3 ULP` | `0.0163%` | `3.1e-5` | `3` / `0 ULP` |
| `dsa_wo` `[5632, 8192]` | `3 → 8` | `96 ULP` | `0.0039%` | `7.8e-3` | `36` / `132 ULP` |
| `dense_w2` `[5632, 22528]` | `4 → 5` | `9 ULP` | `0.0067%` | `3.9e-3` | `22` / `13 ULP` |
| `dsa_wqkv_idx` `[8840, 5632]` | `1 → 3` | `32 ULP` | `0.0035%` | `3.9e-3` | `10` / `32 ULP` |
| `mtp_linear` `[5632, 11264]` *(draft only)* | `3 → 8` | `5 ULP` | `0.0044%` | `7.8e-3` | `4` / `5 ULP` |

- **Size of the sample:** `1,697,760` BF16 values in all. In every row, at most `0.065%` of the values differ from `rocBLAS`, inside the `0.1%` of the contract.
- **Why it is accepted:** the largest differences are in sums that cancel to almost zero, where `rocBLAS` has an error of the same order against FP32. The exception is `moe_sh_w1`: its error is larger than that of `rocBLAS`, because the activation squares a difference of `1 ULP`, but its absolute difference is the smallest of the six.
- **Before this version:** Mistral 5 did not meet the bounds against `rocBLAS` everywhere either. Two projections that did not change, `dense_w1` and `gdp_wqkv_gate_db`, differ by up to `537 ULP` and `20 ULP` in the same test.
- **Inside the contract:** the new kernel that chooses the experts, `mk_m5_gemm_bf16_gate_down_fast_nt`, stays within `D-R28-2` (`1 ULP`, `0.057%` of the values), also with random inputs.
- **Draft head:** it now uses a 4-bit copy of its weights to discard candidates and the BF16 weights to choose, and gave the same token as the full BF16 product in `105` of `105` cases with real weights, over half of the vocabulary. The draft attention also has a new kernel. A draft never changes the distribution of the answer (Section 3).
- **Reading of prompts:** the first `8,192` tokens are read in one pass instead of two. The effect of this change on the error was not measured.
- **Effect on the text:** greedy answers can differ from those of the previous version. In a test with short and long prompts, `3` of `8` short ones and `4` of `8` long ones did.
- **Fallback:** there is no switch for the previous kernels.

---

## 9. CDNA4 Native MFMA (`16x16x32_bf16` / `16x16x128_fp8`), `256-CU` Grids & MALL Shield on MI350X

On `gfx950` (AMD Instinct MI350X, `256` CUs, `160 KiB` LDS/CU, `256 MiB` MALL), `prefill.so`, `qwen4_decode.so`, `flash_decode.so`, `dflash2_draft.so`, and `mistral5.so` replace the remaining CDNA3-era pairs of `v_mfma_f32_16x16x16_bf16_1k` (`K >= 32`) and `v_mfma_f32_16x16x32_fp8_fp8` + `ds_swizzle` with native CDNA4 `v_mfma_f32_16x16x32_bf16` (`2×` throughput) and `v_mfma_scale_f32_16x16x128_f8f6f4` (`4×` throughput, `0 ds_swizzle`), eliminate the last `4` `ds_bpermute` instructions in `prefill.so`, double-buffer MoE prefill `W2` in `32 KiB` LDS (`Occ = 4`), align remaining grids to `256` CUs, add exact `min_p` pruning to `CABECA-PODA2` + dense `16x16x32_bf16` `lm_head_logits` (`1 <= L <= 32`), and apply non-temporal streaming (`NT`) MALL shielding on Mistral 5 `S_snap` and `poda2_refinar`.

### 9.1 Verified Bit-Exact (`0-ULP`) Structural, Grid, LDS & MALL Upgrades on `gfx950`

Measured directly on MI350X silicon against `v2.0.0` ([`cdna4_wave2_ulp_audit.json`](benchmarks/evidence/mi350x/cdna4_wave2_ulp_audit.json): `24,745,720` elements across `27` tensor outputs, `max_ulp = 0`, `max_abs = 0.0`):
- **`prefill.so` (`22,642,688` elements):** `mk_moe_grouped_down_scatter_fp8_mfma` and `_q4` (`32 KiB` LDS double-buffer, `327,680 + 262,144 = 589,824` FP32 outputs, `bit_exact = true`), `mk_moe_quant_a_1x128_fp8` (`4096` CTA grid, `20,971,520` FP8 outputs + `163,840` FP32 scale values, `bit_exact = true`), and `mk_qsa_prefill_norm_rope_scatter_bf16` (`0 ds_bpermute` LDS half-wave exchange across `Q`, `K`, and `iq_rope`, `786,432 + 65,536 + 65,536 = 917,504` BF16 values, `0 ULP`). Cold `16.5k`-token prefill (`prefill_16k_frio`) also produced bit-identical greedy `sha256` outputs vs `v2.0.0` on Qwen4-35B-A3B, Qwen3.8-Flash-Next, and Mistral5-Flash-422B.
- **`qwen4_decode.so` (`856,312` elements):** `mk_q4_hc_norm_down_silu_bf16` + `mk_q4_hc_up_mix_inject_bf16` (`256`-CTA `L=32` + `Block=512, Occ=2` `256+L` single-wave `up_mix_inject` across `L ∈ {4, 16, 32}`, `106,704` BF16 values across `mixed` and `raw_inject`, `0 ULP`), `mk_q4_out_proj_hc_injetar_bf16` (`256`-CTA `104 KiB` LDS double-buffer across `L ∈ {4, 8, 16}`, `229,376` BF16 values, `0 ULP`), `mk_q4_gemm_skinny_bf16` (`N=1281, N_BLK=4` `321`-CTA single-wave at `L ∈ {8, 32}` and `N=12352, SN=2, Occ=2` `386`-CTA single-wave at `L=32`, `446,504` BF16 values, `0 ULP`), and `mk_q4_moe_decode_down_scatter_fp8` + `mk_q4_moe_decode_down_scatter_rotas_fp8` (`down_scatter_n64_fp8` `16x16x128_fp8`, `8,192 + 65,536 = 73,728` FP32 outputs, `bit_exact = true`).
- **`flash_decode.so` & `mistral5.so` (`1,246,720` elements + real-weight `sha256`):** `mk_fn_out_proj_hc_injetar_sk2_bf16` (`L=32` `160 → 256` CTAs, `327,680` BF16 values, `0 ULP`), `mk_fn_out_proj_hc_injetar_bf16` (`L ∈ {4, 8}` `320 → 256` CTAs, `122,880` BF16 values, `0 ULP`), `mk_fn_hc_norm_down_silu_bf16` (`L=16` MALL temporal partial, `5,120` BF16 values, `0 ULP`), `mk_fn_gemm_skinny_bf16` (`N=16480` `258 → 256` CTA fold at `L ∈ {16, 32}`, `791,040` BF16 values, `0 ULP`), and Mistral 5 NT MALL shielding (`b1_mtp_t0` and `4/4` slots of `b4_mtp_t0` greedy `sha256` identical to `v2.0.0`).

### 9.2 Native CDNA4 MFMA (`16x16x32_bf16` / `16x16x128_fp8`) Attestation & Accepted Exceptions (`gfx950`)

Fusing two sequential `v_mfma_f32_16x16x16_bf16_1k` instructions (`2` intermediate FP32 roundings per `K = 32` slice) into one native CDNA4 `v_mfma_f32_16x16x32_bf16` instruction (`1` hardware `K = 32` dot-product tree), or four `16x16x32_fp8_fp8` instructions into one `16x16x128_f8f6f4`, changes the internal summation tree within each tile. **The table below was measured on MI350X (`gfx950`) with deterministic Gaussian inputs (`seed = 20261224`, `10,916,992` elements across `35` tensor outputs in [`cdna4_wave2_ulp_audit.json`](benchmarks/evidence/mi350x/cdna4_wave2_ulp_audit.json)), comparing every custom BF16 GEMM directly against `rocBLAS` (`F.linear`) + FP32 reference (and against `v2.0.0` `gfx950` for fused attention/epilogue/FP8 kernels):**

| Kernel / Projection (`gfx950`) | Shapes Tested | Reference (`rocBLAS` or `v2.0.0`) | Largest Diff | Values `> 0 ULP` | Values `> 1 ULP` | Largest Abs Diff | Largest Error vs FP32: Now / Ref | Gate Verdict / Accepted Exception Scope |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `qwen4::gemm_duplo` (`PLE val [2048, 2048]` `L=4,16,32` & `PLE key [8192, 2048]` `L=4,16`) | `L = 4, 16, 32` (`val`), `L = 4, 16` (`key`) | `rocBLAS` *(and `v2.0.0`)* | `1 ULP` | `<= 0.0198%` (`<= 0.0244%` vs `v2.0.0`) | `0.0000%` | `2.0e-3` | `0..1` / `1 ULP` | **`PASS` (`D-R28-2` `native_dentro`)** |
| `qwen4::gemm_duplo` (`PLE key [8192, 2048]` `L=32`) | `L = 32` (`262,144` elems) | `rocBLAS` *(`3 ULP` vs `v2.0.0`)* | `2 ULP` | `0.0195%` | `0.00038%` (`1` elem, `cnt>4 = 0`) | `3.9e-3` | **`2` / `3 ULP`** *(`4` in `v2.0.0`)* | **Accepted `gfx950` `16x16x32` exception** (lower error vs FP32 than both `rocBLAS` and `v2.0.0`, but `max_abs > 1e-3`; `QWEN4_GEMM_DUPLO_ZERO_ROCBLAS=0` opt-out active) |
| `qwen4::gemm_duplo` (`QSA idx [640, 2048]` `L=4,16,32` & `QSA qkv [9216, 2048]` `L=4`) | `L = 4, 16, 32` (`idx`), `L = 4` (`qkv`) | `rocBLAS` *(and `v2.0.0`)* | `0..1 ULP` | `<= 0.0391%` | `0.0000%` | `4.9e-4` | `0..1` / `0..1 ULP` | **`PASS` (`D-R28-2` `native_dentro`)** |
| `qwen4::gemm_duplo` (`QSA qkv [9216, 2048]` `L=16,32`) | `L = 16, 32` (`442,368` elems) | `rocBLAS` *(`12 ULP` vs `v2.0.0`)* | `7 ULP` (`L=16`), `17 ULP` (`L=32`) | `<= 0.0190%` | `<= 0.00102%` (`cnt>4 = 1..2`) | `2.0e-3` | `12` / `5` (`L=16`), `11` / `13 ULP` (`L=32`) | **Accepted `gfx950` `16x16x32` exception** (`cnt>4 = 2` and `max_abs = 2.0e-3` at `L=32` exceed strict `D-R29-2`; `QWEN4_GEMM_DUPLO_ZERO_ROCBLAS=0` opt-out active) |
| `qwen4::lm_head_logits` (`[32768, 2048]`) | `L = 4, 16, 32` | `rocBLAS` | `1 ULP` (`L=4`), **`0 ULP`** (`L=16, 32`) | `0.0168%` (`L=4`), `0.0000%` (`L>=16`) | `0.0000%` | `2.0e-3` (`L=4`), `0.0` (`L>=16`) | `1` / `1` (`L=4`), `22` / `22 ULP` (`L=32`) | **`PASS` (`D-R28-2` `native_dentro`; bit-exact vs `rocBLAS` at `L = 16, 32`)** |
| `qwen4::qsa_decode_splitkv` (`Q @ K^T`) | `L = 4, HQ = 16, k = 512` | `v2.0.0` | `1 ULP` | `0.0061%` | `0.0000%` | `2.3e-10` | — | **`PASS` (`<= 1 ULP` vs `v2.0.0`)** |
| `qwen4::moe_gate_up_sk4_fp8` (`16x16x128_fp8`) | `R = 32, I = 512, K = 2048` | `v2.0.0` | `100.0000%` FP8 match | `0.0000%` (FP8) | — | `3.1e-5` (scales, `max_rel = 1.14e-7`) | — | **Accepted `gfx950` `16x16x128_fp8` tree** (indirect `> 32`-block fallback export; `16,384 / 16,384` quantized FP8 values identical) |
| `flash::gemm_duplo` (`QSA [7680+640, 2560]`) | `L = 4, 16` | `rocBLAS` *(and `v2.0.0`)* | `0..1 ULP` | `<= 0.0252%` (`<= 0.0326%` vs `v2.0.0`) | `0.0000%` | `3.9e-3` | `0..2` / `0..2 ULP` | **`PASS` (`D-R28-2` `native_dentro`)** |
| `flash::out_proj_hc_injetar` (`256` CTAs) | `L = 16, K = 6144` | `v2.0.0` | `85 ULP` | `0.0134%` | `0.00183%` (`3 / 163,840`, `cnt>4 = 1`) | `7.8e-3` | — | **Accepted `gfx950` `16x16x32` exception** (near-zero cancellation when summing `K=6144` projection into negative HC residual branch) |
| `flash::lm_head_logits` (`[32768, 2560]`) | `L = 4, 16, 32` | `rocBLAS` | `6 ULP` (`L=4`), `64 ULP` (`L=16`), **`0 ULP`** (`L=32`) | `<= 0.0309%` (`0%` at `L=32`) | `<= 0.00229%` (`cnt>4 <= 2`) | `7.8e-3` (`0.0` at `L=32`) | `10` / `16` (`L=4`), `128` / `64` (`L=16`), `80` / `80 ULP` (`L=32`) | **Accepted `gfx950` `16x16x32` exception** (`L = 32` is **`PASS` `0-ULP`** vs `rocBLAS`; `L = 4, 16` have `max_abs = 7.8e-3 > 1e-3` where `rocBLAS` itself shows `16..64 ULP` vs FP32) |
| `prefill::qsa_attn_{esparsa,splitkv}` (`Q @ K^T`) | `L = 64, 512`, `HQ = 16, 24`, `k = 512` | `v2.0.0` | `3..59,655 ULP` *(near-0)* | `0.0020%..0.0368%` | `0.00025%..0.00569%` | **`6.1e-5`** (`2^-14`) | — | **Accepted `gfx950` `16x16x32` exception** (`max_abs <= 6.1e-5`; large ULP counts occur only on near-zero outputs `~1e-7`, and real `16.5k` cold prefill greedy `sha256` is bit-identical) |
| `flash::gemm_skinny` (`draft::mtp.fc_*`) & `dflash2::{gemm_skinny, attn_swa}` | `L = 4, 16`, `M = 8`, `B=2 T=8` | `rocBLAS` (`attn` vs `v2.0.0`) | `1..2 ULP` | `<= 0.0244%` | `0.0000%..0.00977%` (`cnt>4 = 0`) | `2.0e-3` | `1..3` / `1..2 ULP` | **`PASS` (draft-only `D-R29-2` bound: `max_ulp <= 4`, `frac > 1 ULP <= 0.01%`; `δ = 0` target-verified)** |
| `dflash2::gate_up_swiglu` (`[12288, 2048]`) | `M = 8, I = 6144` (`49,152` elems) | `rocBLAS` *(`6 ULP` vs `v2.0.0`)* | `7 ULP` | `0.0387%` | `0.00814%` (`4` elems, `cnt>4 = 1`) | **`4.9e-4`** | `14` / `7 ULP` | **Accepted `gfx950` draft `16x16x32` exception** (`1` near-zero `SiLU(gate) * up` element exceeds the `4-ULP` draft gate; zero impact on target distribution under `δ = 0` verification) |

- **Scope & Effect on Greedy Text:** The accepted exceptions above apply exclusively to the listed `gfx950` CDNA4 kernels (MI300X `gfx942` kernels are untouched) and do not relax `D-R28-2` or `D-R29-2` elsewhere. Over `128`-token greedy (`T = 0`) decode trajectories on real weights, `1-ULP` boundary shifts in intermediate layers can alter tie-breaking and produce a different greedy continuation relative to `v2.0.0`, while `T > 0` speculative verification preserves `δ = 0` relative to the executing target forward pass.
- **Fallback:** Exporting `QWEN4_GEMM_DUPLO_ZERO_ROCBLAS=0` routes `MotorQwen4MI300._executar_gemm_skinny_duplo_bf16` directly to `F.linear` (`rocBLAS`) bit-for-bit; the remaining `gfx950` `16x16x32_bf16` kernels have no runtime switch back to `16x16x16_bf16_1k`.

---

## 10. Round 3 Zero-ULP Kernel Fusions, Tree Top-K & Fast `INT8` MTP3 Draft Argmax (`G1–G5`, `gfx950`)

Measured directly on MI350X (`gfx950`) silicon against `e2b4be9` ([`round3_g1_g5_ab_mi350x.json`](benchmarks/evidence/mi350x/round3_g1_g5_ab_mi350x.json)):

1. **Bit-Exact (`0-ULP`) Target & Auxiliary Kernels:**
   - **Mistral 5 (`mistral5.so`):** `mk_m5_gdp_spec_strided_bf16` and `mk_m5_gdp_completo_strided_bf16` with fused `mamba2_onorm` (`G3b`), multi-wave `mk_m5_moe_rotear_agrupar_fast` (`G3c`, deterministic lowest-index tie-breaking), `mk_m5_gemm_bf16_gate_down_1launch_nt` (`G3a` export, `CUDAGraph`-safe counter reset), and `mk_m5_dsa_topk_seq_arvore_f32` + `mk_m5_dsa_topk_fatias_otimo` (`G4` multi-CTA tree Top-K 2048 up to `32` slices across `32k..262k`) all match `e2b4be9` bit-for-bit (`torch.equal`, `0 ULP`). Row-isolated `CABECA-PODA2` `err == 2` overflow fallback (`_refazer_bloco_transbordado`, `_drenar_voo_m5`, `_amostrar_de_hidden`) and multi-row dense LM head projection (`_projetar_lm_head_f32_linhas` for `presence_penalty != 0`, `min_p == 0`, output control, and `usar_poda2=False`) project `output_weight` (`2.95 GB`) via `mk_m5_gemv_bf16_f32_nt` (`M = 1`) and single-pass 4-row-tiled `mk_m5_gemm_bf16_f32_nt` (`kernel_m5_gemm_bf16_f32_poda2_nt<{4,8,16}>`, `1.38 ms` vs `9.83 ms` for `16` GEMVs = `7.12×` at `M = 16`, `0 ULP` verified across `M ∈ {1, 3, 4, 7, 8, 12, 16, 24, 32, 35}`), preserving the exact `256`-thread FP32 accumulator (`0 ULP` vs `kernel_m5_poda2_refinar_eval_cands_bf16` without intermediate BF16 rounding) and deterministic lowest-ID tie-breaking, while keeping `err == 3` (`NaN` / `±Inf`) fail-loud.
   - **Qwen4 & Flash-Next (`qwen4_decode.so`, `flash_decode.so`):** `mk_q4_qsa_indexer_top512_sharded_decode` (`G4` Qwen4 `B = 1` across `L ∈ {1..8}` for all buffer strides up to `g_stride = 262,144` / `1M` tokens, covering both `rk[8]` register execution at `<= 512k` active tokens and `8`-shard streaming above `512k`), `kernel_{q4,fn}_qsa_radix_top512_sharded_{fase1,fase2}` inside `mk_{q4,fn}_qsa_batched_cauda_bf16` (`G4` batched QSA across `L ∈ {16..32}`), and `mk_{q4,fn}_gdn_passo_fundido_replay_1launch_bf16` (`G5b` exports) match `e2b4be9` bit-for-bit (`0 ULP`). Leviathan block verification (`kernel_{fn,q4}_consolidar_leviathan_*`) validates `D-R32-1` strictly across the accepted causal prefix `0 .. aceitos - 1` (ignoring discarded post-rejection suffix rows undone by rollback, matching greedy `vaga_invalida_t4`), and `kernel_{fn,q4}_marcar_gdn_replay_batched` clears `dev_gdn_replay_n[slot] = 0` whenever `aceitos <= 0` because the pending replay was already applied to `S` earlier in the same graph step.
2. **2-Launch Fast Stage-1 `INT8` MTP3 Draft Argmax (`G5c`):**
   - `mk_fn_lm_head_poda2_draft_argmax_i8_bf16` (`L >= 1` on Flash-Next MTP3 drafts) and `mk_q4_lm_head_poda2_draft_argmax_i8_bf16` (`L >= 2` on Qwen4 batched MTP3 drafts; `poda2_fp4_g32.cuh` `FP4` exports also retained with `FP64`-accumulated, upward-rounded `nextafterf(..., +INF)` Cauchy-Schwarz `w_cota` bounds) select draft tokens in `2` launches (`Stage-1 INT8` over the resident `w_q8` + `w_escala` shadow + `kernel_poda2_draft_reduzir_256`, `0 MiB` extra HBM3E). Direct C++ callers passing `linhas_invalidas_out != nullptr` receive sticky `D-R32-1` `NaN`/`±Inf` flags (`linhas_invalidas_out[tok] = 1, alvos_out[tok] = -1`); in MTP3 draft runtime (`linhas_invalidas_out == nullptr`), any non-finite draft row maps silently to fallback proposal token `0` so the Full-Step HIP Graph proceeds into the target pass, where the target head enforces fail-loud `D-R32-1` abort and exact `0-ULP` greedy / `δ = 0` Leviathan verification. All **`8 / 8` greedy (`T = 0.0`) `SHA-256` end-to-end trajectories** across `Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, and `Mistral5-Flash-422B` (`4k`, `4k MTP3`, and `64k`) are `100%` bit-identical to `e2b4be9`.
3. **Phases 1–2 Anti-Valley, `sc1` Coherent-MALL `1-Launch` & `4`-CTA GDP Zero-ULP Kernels ([`round4_5_antivalley_cdna4_mi350x.json`](benchmarks/evidence/mi350x/round4_5_antivalley_cdna4_mi350x.json)):**
   - **CDNA4 (`gfx950`) `sc1` Coherent-MALL Hardware Protocol:** All cross-CTA `1-launch` reductions publish payloads via `__hip_atomic_store(..., __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)` (disassembled on `gfx950` as `global_store_dword ... sc1`, writing directly to the shared coherent `256 MiB` MALL without allocating in private `4 MiB` XCD L2), execute `s_waitcnt vmcnt(0)` (awaiting MALL write acknowledgment) + `__syncthreads()` before `tid == 0` increments the counter (`global_atomic_add ... sc0` at MALL), and read payloads in the last CTA via `__hip_atomic_load(..., __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)` (`global_load_dword ... sc1`, reading directly from MALL bypassing private XCD L2 without `buffer_wbl2` / `buffer_inv`).
   - **Mistral 5 (`mistral5.so`):** `mk_m5_gemm_bf16_gate_down_1launch_nt` and `mk_m5_gemm_bf16_fast_{m16,m32}_sk_1launch_nt` sum Split-K FP32 slices `0..split_k - 1` in identical associative order and reset per-stream counters to `0` (`0 ULP` across `M ∈ {1..32}` and `10× CUDAGraph` replay); `mk_m5_moe_rotear_agrupar_1launch` parallelizes Top-10 routing across `M` CUs with deterministic lowest-`eid` tie-breaking (`0 ULP`); `mk_m5_gdp_{completo,spec}_strided_4cta_bf16` partitions `D_V = 128` into `4 × 32` independent state columns per head (`160 * B` CTAs when `B <= 2 && T >= 2`, `40 * B` CTAs when `T == 1 || B >= 3`) and accumulates the fused `mamba2_onorm` squared norm across `c_idx = 0..3` deterministically (`0 ULP`); and `mk_m5_gemm_bf16_fast_part_nt` (`512`/`1024` CTAs) matches `mk_m5_gemm_bf16_fast_m32_nt` bit-for-bit (`0 ULP`).
   - **Flash-Next (`flash_decode.so`) & Qwen4 (`qwen4_decode.so`):** `mk_fn_hc_norm_down_parcial_bf16` paired with `kernel_fn_hc_up_mix_inject_mfma_sk4_w16_bf16<16u, true, 16u>` (`2 <= L <= 16`), `L >= 1` `8 × L` sharded `kernel_fn_qsa_radix_top512_sharded_fase1`, `SPLIT_DV = 5` (`240`-CTA) Flash GDN replay, `mk_q4_moe_gemm_rotear_silu_quant_1launch_bf16` (`2 <= L <= 8`, `sc1` MALL router logits in device-singleton `g_q4_moe_rt_mall_u32` + fixed `((0+1)+(2+3))+((4+5)+(6+7))` FP32 tree sum matching `mk_q4_gemm_skinny_bf16`), and branchless 5-comparator `ordenar_4_chaves_desc_u32` `l1/l8/l32` MoE routers are all verified `0 ULP` bit-identical (`torch.equal`) on MI350X silicon, with **`8 / 8` greedy (`T = 0.0`) `SHA-256` end-to-end trajectories** matching `e2b4be9`.


