# REDLINE — Numerical Contract

> **Policy:** **Original Checkpoint Precision (`FP8` / `MXFP4` / `BF16`, no re-quantization and no lossy KV or attention compression) & Exact `δ = 0` Speculative Verification.** Weights keep the format they were published in, zero lossy KV eviction or approximate attention, zero `-fast` approximate math flags, `0-ULP` exact `CABECA-PODA` vocabulary pruning, bounded Split-K FP32 tree accumulation (`D-R28-2` / `D-R29-2` below), and zero speculative distribution distortion (`δ = 0` relative to the executing target forward pass).

---

## 1. Verification Guarantees

REDLINE v2.0 enforces four strict numerical invariants across all kernels and runtimes:

| Invariant | Scope | Requirement |
| :--- | :--- | :--- |
| **IEEE-754 Edge-Value Parity** | `NaN`, `±Inf`, `-0.0`, ties | Preserves exact PyTorch/IEEE-754 semantics: sticky `NaN` propagation (`0x7FC0` canonical BF16 qNaN and fail-loud sampling abort), empty softmax masks (`l_tot == 0 -> NaN`), and deterministic lowest-index tie-breaking in `argmax` / `topk`. |
| **BF16 GEMM FP32-Accumulation Bound (`D-R28-2` / `D-R29-2`)** | Custom Split-K / dual GEMMs | **Target primary gate (`D-R28-2`, `native_dentro`):** `max_ulp <= 1` vs `rocBLAS` and `frac(> 0 ULP) <= 0.1%`. **Near-zero destructive-cancellation adjudication (`D-R29-2`):** when a `K >= 2048` Split-K reduction exceeds `1 ULP` vs `rocBLAS` (`native_fora` under strict `D-R28-2`), promotion requires `rocBLAS` itself to exhibit `>= 10 ULP` FP32 cancellation noise (`ref_vs_fp32_max_ulp >= 10`), `frac(> 0 ULP) <= 0.1%`, `frac(> 1 ULP) <= 0.005%`, `cnt(> 4 ULP) <= 1` (`frac <= 0.002%`), and `max_abs <= 1e-3` (`2^-10`), with runtime opt-out (`QWEN4_GEMM_DUPLO_ZERO_ROCBLAS=0`) preserved. **Draft-only projections (`draft::mtp.*`):** `max_ulp <= 4` and `frac(> 1 ULP) <= 0.01%` (`D-R29-2`, verified downstream by the exact `δ = 0` target verifier). |
| **Same-Frame Verdict & Promotion Gate** | Real-weight GPU verification | Every same-frame silicon proof records the strict `D-R28-2` tag (`native_dentro` vs `native_fora` vs `baseline_instavel` when `Original × Original` is non-deterministic); any `native_fora` shape is rejected unless it satisfies every quantitative `D-R29-2` bound above and retains a documented `rocBLAS` opt-out flag. Absence of runtime error is never treated as numerical approval. The accepted exceptions are in Sections 5 and 8. |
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
