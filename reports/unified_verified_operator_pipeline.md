# OpLean Unified 3-Line Verified Operator Pipeline

OpLean closes the full verification-to-synthesis loop across **high-level operator mathematics**, **tile/Triton DSL compilation**, and **machine-ISA hardware synchronization** (Hopper `sm_90a` PTX and AMD CDNA3 `gfx942` `.co`), with every theorem and certificate checked directly by the Lean 4 kernel (`zero sorry`, `zero native_decide`, standard axioms only).

```text
  Line 3: Verified High-Level Tile DSL (OpLean/Tile/VerifiedTileDsl.lean)
     Exact ℝ theorems + HlKernelSafe -> `oplean emit-triton` -> `.py` (@triton.jit)
          │                                                           │
          ▼ round-trip (`oplean verify-pipeline`)                     ▼ `triton.compile(sm_90)`
  Line 1: Lift & Refute (HighLevelSem.lean + TritonSem.lean)     Hopper PTX (.ptx)
     Python AST & MLIR TTIR -> cyclic CFG (`audit-dsl-hl`)            │
     9 filed upstream issues + PROVED inductive certificates          ▼
                                                                 Line 2: Machine-ISA Core
                                                                   `audit-universal` (sm_90a)
                                                                   Zero-TCB `patch-co` (gfx942)
```

---

## Line 1 — Lift & Refute: High-Level DSL & Cross-Layer Bug Discovery

OpLean lifts untouched upstream `@triton.jit` Python ASTs, Triton MLIR `.ttir` (`tt.func`) modules, and compiled `.ptx`/`.s`/`.co` machine code into formal CFGs (`audit-dsl-hl`, `audit-triton`, `audit-universal`), strictly invariant under arbitrary parameter and variable $\alpha$-renaming (`v0, v1, v2, ...`).

- **9 zero-duplicate upstream GitHub issues filed** (with live empirical reproductions and differential `PROVED` sibling kernels documented in [nvidia_triton_open_source_bugs.md](nvidia_triton_open_source_bugs.md)):
  - **High-Level Algorithmic / Numerical Bugs (`audit-dsl-hl`, `lean=true`)**:
    - [FlagGems#10871](https://github.com/flagos-ai/FlagGems/issues/10871): non-causal `row_max` inside `logcumsumexp` (`HL_NONCAUSAL_SCAN_UNDERFLOW`, `0.77s`).
    - [FlagGems#10872](https://github.com/flagos-ai/FlagGems/issues/10872): unmasked `(val == x_min)` tie-count under Triton 3.9 `0.0` tail fill in `amin_backward` (`HL_NONHOMOMORPHIC_PAD_REDUCE`, `0.14s`).
    - [FlagGems#10875](https://github.com/flagos-ai/FlagGems/issues/10875): `total_go - tl.cumsum(go) + go` cancellation and gradient sign inversion in `cumprod_backward` (`HL_SCAN_SUBTRACTION_CANCELLATION`, `0.12s`).
    - [FlagGems#10876](https://github.com/flagos-ai/FlagGems/issues/10876): uncentered unclamped `E[X^2] - E[X]^2` yielding `NaN` in `batch_norm_stats` (`HL_NAIVE_VARIANCE_CANCELLATION`, `0.37s`).
    - [sglang#54779](https://github.com/sgl-project/sglang/issues/54779): uncentered unclamped variance yielding `NaN` on constant tensors and `max_abs_err = 1.978` in `_group_norm_silu_contiguous_kernel` (`HL_NAIVE_VARIANCE_CANCELLATION`, `0.34s`).
    - **Independent rediscovery**: `linkedin/Liger-Kernel` `group_norm.py` `HL_NAIVE_VARIANCE_CANCELLATION` + `HL_LOW_PRECISION_REDUCE_OVERFLOW` (`0.51s`, already tracked by upstream [Liger-Kernel#1606](https://github.com/linkedin/Liger-Kernel/issues/1606) and [#1646](https://github.com/linkedin/Liger-Kernel/issues/1646)).
  - **Low-Level Tile & Machine-ISA Synchronization Bugs (`audit-triton`, `audit-universal`, `lean=true`)**:
    - [sglang#54737](https://github.com/sgl-project/sglang/issues/54737) (`TRITON_STORE_NAN_POISONING` & `TRITON_I32_PTR_OVERFLOW`), [flashinfer#10290](https://github.com/flashinfer-ai/flashinfer/issues/10290) (`UNIVERSAL_SHARED_EPOCH_RACE`), [vllm#71346](https://github.com/vllm-project/vllm/issues/71346) (`UNIVERSAL_SHARED_EPOCH_RACE`), [vllm#71347](https://github.com/vllm-project/vllm/issues/71347) (`UNIVERSAL_CROSS_CTA_MISSING_RELEASE_FENCE`).

---

## Line 3 — Verified High-Level Tile DSL & Certified Triton Emission

`OpLean/Tile/VerifiedTileDsl.lean` pairs exact real-number (`ℝ`) proofs (`[propext, Classical.choice, Quot.sound]`) with constructive Lean-kernel high-level certificates (`HlKernelSafe`, `[propext, Quot.sound]` via `checkHlCfgTrieSafe_sound`), gating code generation in `OpLeanTool/VerifiedTileEmit.lean` (`oplean emit-triton` / `oplean verify-pipeline`).

### Formal Theorem Provenance & Round-Trip `audit-dsl-hl` Results

| `VerifiedTileKernel` | Exact `ℝ` Mathematical Theorems (`VerifiedTileDsl.lean`) | Emitted `@triton.jit` Functions | HBM Passes (Orig → Verified) | Round-Trip `audit-dsl-hl` Verdict (`lean=true`) |
| :--- | :--- | :--- | :---: | :--- |
| `verifiedLogCumSumExp` | `onlineLseCombine_assoc`, `onlineLseCombine_invariant`, `onlineLse_eval_eq_exact`, `onlineLse_causal_shift_nonpos` | `_oplean_lse_combine` (`0.17s`), `verified_logcumsumexp_kernel` (`0.17s`) | 2 → 1 | **PROVED** (2/2 functions) |
| `verifiedCumprodBackward` | `reverseSuffixSum_nonneg`, `reverseSuffixSum_step` | `verified_cumprod_backward_kernel` (`0.76s`) | 2 → 1 | **PROVED** |
| `verifiedGroupNormSilu` | `centeredVar_nonneg`, `centeredVar_shift_invariant`, `centeredVar_const_zero` | `verified_group_norm_silu_kernel` (`2.85s`) | 3 → 2 | **PROVED** |
| `verifiedGroupNormBackward` | `gnBwdDot_split` | `verified_group_norm_backward_kernel` (`4.39s`) | 3 → 2 | **PROVED** |

All 14 `VerifiedTileDsl` theorems pass `lake env lean OpLean/AxiomsCheck.lean` with **zero `sorryAx`** and **zero `ofReduceBool`/`native_decide`**.

### Live Empirical Differential Verification (`TRITON_INTERPRET=1`, PyTorch 2.15 + Triton 3.9)

Running unmodified upstream Triton kernels vs `OpLean`-emitted kernels vs `PyTorch` eager reference on well-conditioned finite inputs:

| Case | Input Configuration | PyTorch Reference | Untouched Upstream Triton | `OpLean` Emitted Kernel |
| :--- | :--- | :--- | :--- | :--- |
| `[A1]` LogCumSumExp | `[[0.0, 110.0]]` (`fp32`) | `[[0.0, 110.0]]` | FlagGems: `[[-inf, 110.0]]` | **`[[0.0, 110.0]]`** (`max_err=0.00`) |
| `[A2]` LogCumSumExp | `[[-inf, -inf]]` (`fp32`) | `[[-inf, -inf]]` | FlagGems: `[[nan, nan]]` | **`[[-inf, -inf]]`** |
| `[B1]` Cumprod backward | `[1.0] + [0.5]*27`, `grad=ones` (`idx=25`) | `+1.043081e-7` | FlagGems: `-1.788139e-7` (sign inverted) | **`+1.043081e-7`** (`max_err=0.00e+00`) |
| `[B2]` Cumprod backward | Zero-at-0 `[0.0, 2.0, 3.0]` | `[23.0, 0.0, 0.0]` | Correct reference behavior | **`[23.0, 0.0, 0.0]`** (`max_err=0.00e+00`) |
| `[C1]` GroupNorm + SiLU | Constant `12345.6` (`fp32`) | Finite | SGLang: `[nan, nan, nan]` | **Finite (zero NaN)** |
| `[C1b]` GroupNorm + SiLU | Constant `65536.0` (`fp32`) | `[0.0, 0.0, 0.0]` | Unclamped `E[X^2]-E[X]^2` fails | **`[0.0, 0.0, 0.0]`** |
| `[C2]` GroupNorm + SiLU | `10000.0 + 0.01*sin(t)` (`fp32`) | Exact reference | SGLang: `max_abs_err = 1.9781` | **`max_abs_err = 1.1889e-2`** (**166× lower error**) |
| `[D1]` GroupNorm backward | `fp16`, `H=1024`, `UP=100.0` | Finite | Liger: `DX = [-inf, -inf, ...]` | **Finite (`DX[:4] = [-1.27e-4, ...]`)** |

---

## Line 2 — Hopper `sm_90a` Machine-ISA Certification & `ROCm/aiter` Zero-TCB Binary Optimization

### 1. Hopper `sm_90` Compilation & `audit-universal` (`nvidia_sm90a.json`)

Compiling all 4 `oplean emit-triton` kernels with `triton.compile(..., target=GPUTarget("cuda", 90, 64))` produces Hopper PTX with **zero** `add.f16` instructions and **zero** `f16` `tt.reduce` nodes, and every compiled PTX is certified `PROVED` (`lean=true`) by `./.lake/build/bin/oplean audit-universal --hw-spec specs/hardware/nvidia_sm90a.json`:

| Compiled Hopper `sm_90` PTX | PTX Lines | Narrow `f16` Reduction Ops (`PTX` / `TTIR`) | `audit-universal` (`nvidia_sm90a`) Verdict |
| :--- | :---: | :---: | :--- |
| `verified_logcumsumexp_kernel.ptx` | 1010 | `0` / `0` | **PROVED** (`lean=true, 0.55s`) |
| `verified_cumprod_backward_kernel.ptx` | 893 | `0` / `0` | **PROVED** (`lean=true, 1.14s`) |
| `verified_group_norm_silu_kernel.ptx` | 707 | `0` / `0` | **PROVED** (`lean=true, 0.48s`) |
| `verified_group_norm_backward_kernel.ptx` | 1164 | `0` / `0` | **PROVED** (`lean=true, 0.70s`) |

### 2. Zero-TCB Binary Patching (`oplean patch-co`) on Real `ROCm/aiter` `gfx942` `.co` Kernels

Running `./.lake/build/bin/oplean patch-co` on all 5 real precompiled CDNA3 binaries in `tests/corpus/aiter_gfx942/`:

| Binary (`tests/corpus/aiter_gfx942/`) | Verdict & Proof Gate | Patch Outcome | Runtime |
| :--- | :--- | :--- | :---: |
| `all_reduce.co` | `PATCH-CO PROVED` (`zero_tcb_binary=true, lean=true`) | `patches=8` (`dead=0`, `relaxed=8`) | `20.111s` |
| `allreduce_rmsnorm_N8192.co` | `PATCH-CO PROVED` (`zero_tcb_binary=true, lean=true`) | `patches=8` (`dead=0`, `relaxed=8`) | `48.036s` |
| `bf16gemm_fp32bf16_tn_32x64_bshuffle_splitk.co` | `PATCH-CO PROVED` (`zero_tcb_binary=true, lean=true`) | `patches=0` (certified optimal as-is) | `26.861s` |
| `flatmm_uk_gfx9_f16f8_128x256x128_1x4x1_16x16x32.co` | `PATCH-CO PROVED` (`zero_tcb_binary=true, lean=true`) | `patches=0` (certified optimal as-is) | `42.297s` |
| `fwd_hd128_bf16_causal_rtz.co` | Fail-closed refusal (`cfgSafe=false, cfgRegSafe=false`) | Unpatched (refused at Zero-TCB gate) | — |

---

## Reproducing the Full Closed Loop

```bash
lake build
lake test                              # 36/36 tests (includes live Line 3 -> Line 1 -> Line 2 round-trip)
lake env lean OpLean/AxiomsCheck.lean  # standard axioms only, zero sorryAx

# Closed-loop emission, AST audit, and machine-ISA verification:
./.lake/build/bin/oplean emit-triton --all --out /tmp/verified_triton
./.lake/build/bin/oplean verify-pipeline --all --out /tmp/verified_triton
./.lake/build/bin/oplean verify-pipeline --kernel verified_group_norm_silu_kernel \
  --out /tmp/verified_triton --ptx /tmp/verified_triton/verified_group_norm_silu_kernel.ptx \
  --hw-spec specs/hardware/nvidia_sm90a.json
```
