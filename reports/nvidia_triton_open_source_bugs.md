# Formal Verification, Empirical Reproduction & High-Level DSL Audit of Open-Source GPU Operators

This report documents **empirically reproduced, machine-code-verified, and Lean 4 kernel-certified (`lean=true`) bugs** across **`FlagGems`**, **`SGLang`**, **`FlashInfer`**, **`vLLM`**, and **`Liger-Kernel`**, spanning two complementary verification layers in `./.lake/build/bin/oplean`:

1. **High-Level Algorithmic, Numerical & Spatial DSL Verification (`OpLean/Tile/HighLevelSem.lean`, `OpLeanTool/HighLevelAudit.lean`, `oplean audit-dsl-hl`)**:
   - Compiles `@triton.jit` Python ASTs (`OpLeanTool/PythonAst.lean`) and Triton MLIR `TTIR` (`tt.func`) modules into cyclic `HlKernelSpec` control-flow graphs—strictly invariant under arbitrary local/parameter $\alpha$-renaming (`v0, v1, v2, ...`).
   - Proves (`@checkHlCfgTrieSafe_sound`) or constructively refutes (`@checkHlFailPath_not_safe`) four high-level semantic invariants:
     1. **Causal Dependency Cones & Online Scan Algebra (`HlCone`, `HlLogBase`)**: refutes non-causal full-slice shifts inside causal prefix scans (`HL_NONCAUSAL_SCAN_UNDERFLOW`), reverse suffix sums computed via `total - cumsum` subtraction (`HL_SCAN_SUBTRACTION_CANCELLATION`), and base-2 vs base-$e$ LSE mismatches (`HL_LOG_BASE_MISMATCH`).
     2. **IEEE-754 Finite-Precision Dynamic Range & Variance Cancellation (`HlFloatFmt`, `HlMomentKind`)**: refutes narrow `fp16`/`fp8` dynamic-width reductions before `.to(tl.float32)` (`HL_LOW_PRECISION_REDUCE_OVERFLOW`) and one-pass uncentered, unclamped `E[X^2] - E[X]^2` variance fed into `sqrt`/`rsqrt` (`HL_NAIVE_VARIANCE_CANCELLATION`).
     3. **Triton 3.x Ground-Truth Pad-Homomorphism (`HlPadVal`: $E(\text{pad}) = e_\oplus$)**: models Triton 3.9's empirically verified PTX/AMDGCN zero-fill (`mov %r, 0x0` / `cp.async` `src-size=0` / `v_mov_b32 v, 0`) on `other=None`, proving `tl.dot` and linear `tl.sum` safe while refuting non-homomorphic tail leakage (`HL_NONHOMOMORPHIC_PAD_REDUCE`, e.g., `(value == minimum)` tie-counting when `minimum == 0.0`).
     4. **Multi-CTA Symbolic Affine Store Disjointness (`HL_CROSS_CTA_STORE_ALIASING`)**: verifies via `HlPidMask` that every non-atomic `tl.store` depends on all unpinned `tl.program_id` grid axes.
2. **Low-Level Special-Value / Offset & Machine-ISA Hardware Synchronization (`oplean audit-triton`, `oplean audit-universal`)**:
   - Audits IEEE-754 `(-inf) - (-inf) = NaN` empty-split propagation, signed `int32` pointer offset overflow (`>= 2^31` elements), and machine-level PTX / AMDGPU `.s` / `.co` barrier & memory-consistency hazards (`UNIVERSAL_SHARED_EPOCH_RACE`, `UNIVERSAL_CROSS_CTA_MISSING_RELEASE_FENCE`).

> **Note on Empirical Filtering (`other=None` in Triton 3.9)**:
> Inspecting `triton.compile` output on NVIDIA `sm_80`/`sm_90` PTX (`mov.u16 %rs1, 0x0; @%p ld.global` and `cp.async` `src-size=0`) and AMD ROCm `gfx942` AMDGCN (`v_mov_b32_e32 v, 0`) confirmed that Triton 3.9 zero-initializes masked-out lanes to `0.0`. Consequently, omitted `other=0` before `tl.dot` or additive `tl.sum` (`vLLM` `triton_scaled_mm.py` `scaled_mm_kernel`, `Unsloth` `_grouped_gemm_dW_kernel`, `FlagGems` `softmax_backward_kernel_*`) does **not** corrupt runtime outputs in Triton 3.9 and is excluded from bug claims (and proved `PROVED` under `oplean audit-dsl-hl`: `scaled_mm_kernel` `6.03s`, all 6 `softmax.py` kernels `0.66s`).

---

## Part I — Empirically Reproduced & Filed Upstream GitHub Issues

| # | Upstream Issue | Repository (`HEAD`) & File | Bug Summary & Live Reproduction | OpLean Verifier Verdict |
| :- | :--- | :--- | :--- | :--- |
| **1** | [FlagGems#10871](https://github.com/flagos-ai/FlagGems/issues/10871) | `FlagOpen/FlagGems` (`199f594`)<br>`src/flag_gems/ops/logcumsumexp.py:53–56, 148–151` | Non-causal `row_max = tl.max(x)` subtracted inside `tl.cumsum`: finite `[[0.0, 110.0]]` outputs **`[[-inf, 110.0]]`** instead of `[[0.0, 110.0]]`; `[[-inf, -inf]]` outputs **`[[nan, nan]]`**. | `audit-dsl-hl`: `FAIL` (`HL_NONCAUSAL_SCAN_UNDERFLOW`, `0.77s`, `lean=true`); `logcumsumexp_backward*` **2 `PROVED`** |
| **2** | [FlagGems#10872](https://github.com/flagos-ai/FlagGems/issues/10872) | `FlagOpen/FlagGems` (`199f594`)<br>`src/flag_gems/ops/amin.py:78–80` | `amin_backward_kernel` omits `& mask` on `value == minimum`; Triton's `0.0` tail fill inflates tie `count` whenever `amin == 0.0` and `N % BLOCK_N != 0` (`[0.0, 1.0, 2.0]` -> `grad=[0.5, 0, 0]`; `N=257` -> `grad[0]=1/256`). | `audit-dsl-hl`: `FAIL` (`HL_NONHOMOMORPHIC_PAD_REDUCE`, `0.14s`, `lean=true`); forward `amin_kernel*` **4 `PROVED`** |
| **3** | [sglang#54737](https://github.com/sgl-project/sglang/issues/54737) | `sgl-project/sglang` (`063b1e1`)<br>`merge_state.py:30–59` & `decode_attention.py:351, 416, 718, 800, 1105, 1786, 1835` | `(-inf) - (-inf) = NaN` on `0`-length padded CUDA-graph slots / empty prefix+suffix KV splits (`o[1] = [nan, ...]`), plus signed `int32` `mad.lo.s32` `kv_loc * stride_buf_kbs` overflow past `2^31` KV elements. | `audit-triton`: `FAIL` (`TRITON_STORE_NAN_POISONING` & `TRITON_I32_PTR_OVERFLOW`, `lean=true`) |
| **4** | [flashinfer#10290](https://github.com/flashinfer-ai/flashinfer/issues/10290) | `flashinfer-ai/flashinfer` (`7d7a814`)<br>`include/flashinfer/comm/trtllm_allreduce.cuh:348–360, 502, 520, 940, 1035` | Divergent `block_reduce_sum` (`__syncthreads()`) inside `hidden_size` loop deadlocks CTA whenever `(hidden_size / VEC_SIZE) % 32 != 0` (e.g. `Qwen2.5-0.5B` `896`, `Gemma-3-1B` `1152` `bf16`) or `fp32` `hidden_size > 4096`, plus missing trailing `bar.sync 0` SMEM WAR race. | `audit-universal` (PTX): `FAIL` (`UNIVERSAL_SHARED_EPOCH_RACE`, `lean=true`) |
| **5** | [vllm#71346](https://github.com/vllm-project/vllm/issues/71346) | `vllm-project/vllm` (`53b5d48`)<br>`csrc/minimax_reduce_rms_kernel.cu:138, 144–167, 250, 264, 314, 763` | `comm.update(size_q * NRanks)` writes up to `24 MiB` into a `2 MiB` IPC buffer (`22 MiB` OOB GPU write), broken `TP=16` replicated-KV fallback (`block_size=48` partial-warp shuffle UB, unwritten `k_out`), and `blockReduceSumV2` SMEM WAR race. | `audit-universal` (PTX): `FAIL` (`UNIVERSAL_SHARED_EPOCH_RACE`, `lean=true`) |
| **6** | [vllm#71347](https://github.com/vllm-project/vllm/issues/71347) | `vllm-project/vllm` (`53b5d48`)<br>`csrc/quantization/marlin/marlin_template.h:421–434` & `marlin_moe_wna16/marlin_template.h:557–570` | Split-K `init_slice` (`use_atomic_add=true`) zeros global `C`, runs CTA-local `bar.sync 0`, and writes `locks[locks_off]` via relaxed `st.global.b32` without `.release.gpu` / `fence.acq_rel.gpu` while peer SMs spin on `ld.global.acquire.gpu.b32`. | `audit-universal` (PTX): `FAIL` (`UNIVERSAL_CROSS_CTA_MISSING_RELEASE_FENCE`, `lean=true`) |

---

## Part II — New High-Level Algorithmic & Numerical Bugs Found by `oplean audit-dsl-hl`

Beyond low-level synchronization and special-value edge cases, running `./.lake/build/bin/oplean audit-dsl-hl` uncovered **high-level mathematical and floating-point precision bugs** that fail deterministically on **strictly finite, well-conditioned inputs**:

| # | Upstream Issue | Repository & File | Kernel(s) | High-Level Bug Code (`lean=true`) | Live Empirical Reproduction (`PyTorch 2.15 + Triton 3.9`) | Differential Safe Siblings in Same File |
| :- | :--- | :--- | :--- | :--- | :--- | :--- |
| **H1** | [FlagGems#10875](https://github.com/flagos-ai/FlagGems/issues/10875) | `FlagOpen/FlagGems` (`199f594`)<br>`src/flag_gems/ops/cumprod.py:467, 532, 598` | `_cumprod_backward_kernel`, `_cumprod_backward_kernel_2d_batch`, `_cumprod_backward_kernel_3d_batch` | `HL_SCAN_SUBTRACTION_CANCELLATION` (`blocks=[0]`, `0.12s`) | Computes reverse suffix sum via `total_go - tl.cumsum(go, 0) + go` (`fullSlice - causalPrefix`): on `x = [1.0] + [0.5]*27` (**all inputs in `[0.5, 1.0]`**), `grad = ones(28)`, PyTorch `grad[25] = +1.043e-7`, **FlagGems `grad[25] = -1.788e-7` (`271.4%` error, inverted gradient sign!)**; on `[1e8, 2.0, 3.0]`, `grad=[1, 0, 1e-8]`, outputs `4.0` instead of `3.0`. | All **8** forward `cumprod` kernels in `cumprod.py` (`PROVED`, `0.12s`, `lean=true`) |
| **H2** | [FlagGems#10876](https://github.com/flagos-ai/FlagGems/issues/10876) | `FlagOpen/FlagGems` (`199f594`)<br>`src/flag_gems/ops/batch_norm_stats.py:90, 154` | `batch_norm_stats_kernel_multi_channel`, `batch_norm_stats_kernel` | `HL_NAIVE_VARIANCE_CANCELLATION` (`0.37s`) | Uncentered, unclamped `var = total_sum_sq / count - mean * mean` before `1.0 / tl.sqrt(var + eps)`: on constant finite `x = full((4, 1, 513), 65536.7, float32)`, PyTorch `invstd = 316.2278`, **FlagGems `invstd = NaN`**. | `_bn_fused_kernel`, `_bn_stats_kernel`, `_bn_apply_kernel` in `_batch_norm_with_update_functional.py` (all **3 `PROVED`**, `15.09s`) |
| **H3** | [sglang#54779](https://github.com/sgl-project/sglang/issues/54779) | `sgl-project/sglang` (`83fd94e`)<br>`python/sglang/kernels/ops/diffusion/norm/group_norm_silu_triton.py:47, 132` | `_group_norm_silu_contiguous_kernel` (and `_group_norm_finalize_stats_kernel`) | `HL_NAIVE_VARIANCE_CANCELLATION` (`0.34s`) | Uncentered, unclamped `var = sum_sq * inv_group - mean * mean` before `tl.rsqrt(var + eps)`: on constant finite `x = full((1, 1, 65), 12345.6, float32)`, PyTorch `0.0`, **SGLang `[nan, nan, nan]`**; on `x = 10000 + 0.01*sin(t)`, `max_abs_err = 1.978` (`2.617` vs `0.852`). | `_group_norm_stats_kernel`, `_group_norm_finalize_stats_kernel`, `_group_norm_apply_kernel`, `_group_norm_apply_scalar_affine_kernel` (all **4 `PROVED`**, `0.34s`, `lean=true`) |
| **H4** | Tracked in [Liger-Kernel#1606](https://github.com/linkedin/Liger-Kernel/issues/1606) & [#1646](https://github.com/linkedin/Liger-Kernel/issues/1646) | `linkedin/Liger-Kernel` (`1debe9d`)<br>`src/liger_kernel/ops/group_norm.py:79, 169–174` | `_group_norm_forward_kernel`, `_group_norm_backward_kernel` | `HL_NAIVE_VARIANCE_CANCELLATION` & `HL_LOW_PRECISION_REDUCE_OVERFLOW` (`0.51s`) | In `_group_norm_backward_kernel`, `tl.sum(UPSTREAM_grad * x_hat)` and `tl.sum(wdy)` reduce up to `65536` elements in 16-bit `fp16` (`46` `add.f16` PTX ops / `tt.reduce ... f16` TTIR) before `+=` to `fp32`: on `H=1024, upstream_grad=100.0` (`fp16`), PyTorch `DX = 0.0`, **Liger `DX = [-inf, -inf, ...]`, `DB = [inf, inf]`**. | Fixed `.to(tl.float32)` + clamped variance (`PROVED`, `lean=true`) |

---

## Detailed High-Level Findings

### H1. `FlagOpen/FlagGems` ([FlagGems#10875](https://github.com/flagos-ai/FlagGems/issues/10875)) — Catastrophic Suffix Cancellation & Sign Inversion in `_cumprod_backward_kernel*` (`HL_SCAN_SUBTRACTION_CANCELLATION`)

- **File**: `src/flag_gems/ops/cumprod.py`, lines `467–528`, `532–594`, `598–664` (`_cumprod_backward_kernel`, `_cumprod_backward_kernel_2d_batch`, `_cumprod_backward_kernel_3d_batch`)
- **CLI Verification**:
  ```bash
  ./.lake/build/bin/oplean audit-dsl-hl cumprod.py
  # - 8 forward cumprod / helper kernels:            PROVED (0.12s, lean=true)
  # - _cumprod_backward_kernel (line 467):            FAIL   (0.12s, lean=true) -> [HL_SCAN_SUBTRACTION_CANCELLATION] line 498
  # - _cumprod_backward_kernel_2d_batch (line 532):   FAIL   (0.12s, lean=true) -> [HL_SCAN_SUBTRACTION_CANCELLATION] line 564
  # - _cumprod_backward_kernel_3d_batch (line 598):   FAIL   (0.12s, lean=true) -> [HL_SCAN_SUBTRACTION_CANCELLATION] line 632
  ```
- **Root Cause & Fix**:
  All three backward kernels compute the reverse suffix sum $\sum_{j \ge i} \text{go}_j$ by subtracting a forward causal prefix scan from the full-row reduction (`total_go = tl.sum(go); rev_cs = total_go - tl.cumsum(go, 0) + go`). When earlier elements of `go` exceed late suffix terms by $> 2^{24}$ in `fp32` (or $> 2^{11}$ in `fp16`), low mantissa bits of suffix terms vanish in `total_go`, leaving residual cancellation error larger than the true gradient and even inverting gradient signs. Replace with `tl.cumsum(go, axis=0, reverse=True)`.

### H2 & H3. `FlagGems` ([FlagGems#10876](https://github.com/flagos-ai/FlagGems/issues/10876)) & `SGLang` ([sglang#54779](https://github.com/sgl-project/sglang/issues/54779)) — Unclamped `E[X^2] - E[X]^2` Cancellation (`HL_NAIVE_VARIANCE_CANCELLATION`)

- **Files**:
  - `FlagOpen/FlagGems`: `src/flag_gems/ops/batch_norm_stats.py:90, 154` (`batch_norm_stats_kernel_multi_channel`, `batch_norm_stats_kernel` — `0.37s`, `lean=true`)
  - `sgl-project/sglang`: `python/sglang/kernels/ops/diffusion/norm/group_norm_silu_triton.py:47, 132` (`_group_norm_silu_contiguous_kernel` — `0.34s`, `lean=true`, while the 4 split stats/apply kernels in the same file are `PROVED`)
- **Root Cause & Fix**:
  Computing uncentered `var = E[X^2] - mean * mean` without centering (`(x - mean)^2`) or clamping (`tl.maximum(var, 0.0)`) allows IEEE-754 rounding to produce `var < -eps` on well-conditioned shifted/constant finite tensors, yielding `NaN` from `1.0 / tl.sqrt(var + eps)` / `tl.rsqrt(var + eps)`. Clamp `var = tl.maximum(var, 0.0)` or use two-pass centered variance `(x - mean) * (x - mean)`.

### H4. `linkedin/Liger-Kernel` ([Liger-Kernel#1606](https://github.com/linkedin/Liger-Kernel/issues/1606), [#1646](https://github.com/linkedin/Liger-Kernel/issues/1646)) — Narrow `fp16` Backward Reduction Overflow (`HL_LOW_PRECISION_REDUCE_OVERFLOW`) & Unclamped Variance

- **File**: `src/liger_kernel/ops/group_norm.py`, lines `79` (`_group_norm_forward_kernel`) and `169–174` (`_group_norm_backward_kernel`)
- **CLI Verification & PTX/TTIR Confirmation**:
  ```bash
  ./.lake/build/bin/oplean audit-dsl-hl group_norm.py
  # - _group_norm_forward_kernel (line 29):  FAIL (0.51s, lean=true) -> [HL_NAIVE_VARIANCE_CANCELLATION] line 79
  # - _group_norm_backward_kernel (line 102): FAIL (0.51s, lean=true) -> [HL_LOW_PRECISION_REDUCE_OVERFLOW] line 169
  ```
  Even when `dX_dW_accumulator` is `float32`, `tl.sum(UPSTREAM_grad * x_hat)` and `tl.sum(wdy)` execute in the input `dtype` (`f16`, verified by `triton.compile` `sm_80` PTX emitting `add.f16` / TTIR `tt.reduce.return %... : f16`), overflowing `65504` before `+=`. Upcast `(UPSTREAM_grad.to(tl.float32) * x_hat.to(tl.float32))` and `wdy.to(tl.float32)` before `tl.sum`, and clamp variance with `tl.maximum(..., 0.0)`.
