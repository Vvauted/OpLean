# OpLean v2: Formally Verified Self-Healing & Auto-Optimizing GPU Compiler

OpLean v2 upgrades OpLean from a passive verifier plus per-operator kernel library into a **closed-loop self-healing and cost-guided optimizing compiler** backed by machine-checked proofs in Lean 4 across four unified verification layers (`L3` -> `L2` -> `L1` -> `L0`). Every transformation and generated artifact compiles without `sorry`, without `admit`, without `native_decide`/`ofReduceBool`, and without identifier-name heuristics.

---

## 1. Architecture: Four-Layer Proof-Carrying Tower

1. **L3 — Exact Mathematical Tile IR & Equational Rewrites (`OpLean/Tile/TileIR.lean`, `OpLean/Tile/VerifiedRewrite.lean`)**
   - **`TileExpr` (12-combinator closed/let-bound DAG)** inside `MathTileKernel`:
     `input`, `scalarConst`, `broadcast`, `cast`, `unary`, `binary`, `whereExpr`, `reduce`, `scan`, `dot`, `letBind`, `varRef`.
   - **Three Single-Source Interpreters** over one `MathTileKernel`:
     1. Exact real mathematical denotation `TileExpr.denoteReal (env : TileRealEnv) : Fin env.n → ℝ` (over `Real.exp`, `Real.log`, `Real.sqrt`).
     2. Analytical Roofline & HBM traffic estimator `MathTileKernel.costModel : TileCost` (`hbmPasses`, `hbmReadBytes`, `hbmWriteBytes`, `totalBytes`, `reduceCount`, `scanCount`, `opCount`) ordered by `TileCost.lt`.
     3. Deterministic L2 lowering `MathTileKernel.lowerToHlSpecWithMap : HlKernelSpec × List (Nat × Nat)` with node provenance tracking.
   - **Eight Formally Proved `VerifiedTileRewrite` Rules** (all verified by `applyChain_sound` over exact ℝ in `OpLean/AxiomsCheck.lean` using only standard axioms `[propext, Classical.choice, Quot.sound]`):
     - `rw_noncausal_lse_to_online_scan` (`HL_NONCAUSAL_SCAN_UNDERFLOW`, `reducesCost = true`)
     - `rw_suffix_sub_to_reverse_scan` (`HL_SCAN_SUBTRACTION_CANCELLATION`, `reducesCost = true`)
     - `rw_naive_var_to_centered_var` (`HL_NAIVE_VARIANCE_CANCELLATION`)
     - `rw_narrow_sum_upcast_fp32` (`HL_LOW_PRECISION_REDUCE_OVERFLOW`)
     - `rw_unmasked_eq_pad_guard` (`HL_NONHOMOMORPHIC_PAD_REDUCE`)
     - `rw_fuse_map_map` (`reducesCost = true`)
     - `rw_fuse_norm_act` (`x * sigmoid(x) -> silu(x)`, `reducesCost = true`)
     - `rw_cse_let_share` (common closed subexpression hoisting into `letBind`, `reducesCost = true`)

2. **L2 — Strictly α-Invariant Lifter, Generic Recursive Codegen & CEGR (`OpLeanTool/TileLift.lean`, `OpLeanTool/TileCodegen.lean`, `OpLeanTool/AutoPipeline.lean`)**
   - **`TileLift`** parses Python `@triton.jit` ASTs (`PythonAst.lean`) and MLIR TTIR (`tt.func`) modules strictly structurally in encounter order (zero variable-name heuristics; identical lifted `MathTileKernel` under arbitrary `alphaRenamePyFunc` obfuscation).
   - **`TileCodegen`** (`emitTileKernelTriton`, `emitTileModuleTriton`, `oplean emit-triton --tileir`) compiles arbitrary `MathTileKernel` DAGs recursively into runnable `@triton.jit` Python kernels with zero operator templates.
   - **`healFile` (`oplean heal`)** runs a Counterexample-Guided Repair (CEGR) loop (up to 8 rounds) combining `solveHlCfgTriePure` + BFS counterexample localization with `rewritesForBug` until every kernel lowers cleanly (`HlKernelSafe`), then synthesizes dual Lean 4 certificates:
     - `*_eq_cert.lean` proving `opt_i.denoteReal env = orig_i.denoteReal env` via `applyChain_sound` and definitional equality `by rfl`.
     - `*_hl_cert.lean` certifying the emitted Python source via `auditHighLevelFile`.

3. **L0 Integration & Cost-Guided Beam Optimizer (`oplean optimize`)**
   - On `.co` ELF64 inputs (or `--co`), `optimize` delegates to `patchAmdgpuCo` with automatic architecture detection (`cdna3`, `rdna3`, `cdna4`) and scoreboard safety certificates.
   - On `.py`/`.ttir` inputs, `optimize` auto-heals any unsafe kernel first, then runs cost-guided beam search (`beam = 4`, configurable `--max-steps`) over `optRewrites` strictly gated at every step by `checkTileKernelL2Safe`, emitting `*_eq_cert.lean`, `*_hl_cert.lean`, and optional L0 machine-ISA verification via `--ptx` (`auditUniversalFile` against `specs/hardware/nvidia_sm90a.json` or custom `--hw-spec`).

---

## 2. Live Self-Healing & Auto-Optimization on Upstream Triton Operators

`oplean heal` and `oplean optimize` were executed live against untouched upstream Triton kernel files from `FlagGems`, `SGLang`, and `Liger-Kernel`, verifying dual Lean 4 certificates (`eq_cert` + `hl_cert`, `lean_checked = true`) and zero remaining findings on every output:

| Upstream Kernel File | Detected Bug Class(es) Before | Applied Proved Rewrites | HBM Passes Before → After | Ops Before → After | Final Verdict (`lean_checked`) |
| --- | --- | --- | --- | --- | --- |
| `FlagGems/src/flag_gems/ops/logcumsumexp.py` | `HL_NONCAUSAL_SCAN_UNDERFLOW` (lines 55, 150) | `rw_noncausal_lse_to_online_scan` | `26 -> 22` | `116 -> 98` | `HEALED` (`true`, 6.36s) |
| `FlagGems/src/flag_gems/ops/cumprod.py` | `HL_SCAN_SUBTRACTION_CANCELLATION` (lines 498, 564, 632) | `rw_suffix_sub_to_reverse_scan` | `54 -> 42` | `258 -> 219` | `HEALED` (`true`, 4.28s) |
| `FlagGems/src/flag_gems/ops/batch_norm_stats.py` | `HL_NAIVE_VARIANCE_CANCELLATION` (lines 91, 155) | `rw_naive_var_to_centered_var` | `10 -> 6` | `110 -> 98` | `HEALED` (`true`) |
| `sglang/.../group_norm_silu_triton.py` (`heal`) | `HL_NAIVE_VARIANCE_CANCELLATION` (line 48) | `rw_naive_var_to_centered_var` | `34 -> 30` | `184 -> 180` | `HEALED` (`true`, 5.46s) |
| `sglang/.../group_norm_silu_triton.py` (`optimize`) | `HL_NAIVE_VARIANCE_CANCELLATION` (line 48) | `rw_naive_var_to_centered_var`, `rw_fuse_norm_act`, `rw_cse_let_share` | `34 -> 15` (`-55.9%`) | `184 -> 114` | `PROVED` (`true`, 4.11s) |
| `Liger-Kernel/src/liger_kernel/ops/group_norm.py` | `HL_NAIVE_VARIANCE_CANCELLATION` (79), `HL_LOW_PRECISION_REDUCE_OVERFLOW` (169) | `rw_naive_var_to_centered_var`, `rw_narrow_sum_upcast_fp32` | `23 -> 19` | `112 -> 124` | `HEALED` (`true`, 4.65s) |

Numerical execution under `TRITON_INTERPRET=1` vs PyTorch confirmed syntax correctness (`py_compile` 5/5) and elimination of underflow / `NaN` failures across healed outputs:
- All 6 generic `allMathTileKernels` emitted via `emit-triton --tileir --all` passed `TRITON_INTERPRET=1` vs PyTorch (`max_err`: `0.00e+00`, `0.00e+00`, `5.96e-08`, finite FP16, `0.00e+00`, `2.98e-08`) and Hopper `sm_90` PTX `audit-universal` (`PROVED`).
- Live healed outputs eliminated finite-prefix `-inf` underflow on `logcumsumexp_kernel` (`max_err = 0.00e+00` on `[0.0, 0.0, 200.0, 0.0]`) and eliminated `NaN` on constant-shifted inputs (`10000.0`) in both `batch_norm_stats_kernel` (`mean = 10000.0`, finite `invstd = 316.2278`) and `sglang` `_group_norm_silu_contiguous_kernel` (`max_err = 0.00e+00`).

---

## 3. Regression Suite & Axiom Audit

- **`lake test` (`39/39 OK`)**, including three new OpLean v2 end-to-end live-Lean suites:
  - `#37 test_tile_ir_generic_codegen_and_six_kernels_live_lean` (`3.04s`): certifies all 6 built-in `allMathTileKernels` plus a 7th novel inline `MathTileKernel` emitted generically through `TileCodegen` and audited live by Lean 4.
  - `#38 test_cegr_heal_and_alpha_invariance_live_lean` (`6.37s`): verifies end-to-end self-healing across all 5 high-level bug classes plus mandatory `alphaRenamePyFunc` invariance of lifted DAGs, rewrite chains, costs, and verdicts.
  - `#39 test_cost_guided_optimize_and_l0_gate_live_lean` (`12.96s`): verifies strict `TileCost` improvement via beam search, `alphaRenamePyFunc` invariance, dual equational + L2 safety Lean 4 certificates, and L0 PTX `audit-universal` gating (`PROVED` on synchronized PTX, `FAIL` on RAW hazard).
- **`lake env lean OpLean/AxiomsCheck.lean`**: zero `sorryAx`, zero `Lean.ofReduceBool`/`Lean.trustCompiler`; all 12 `VerifiedRewrite` theorems and 6 `TileIR` kernel safety theorems depend strictly on `[propext, Classical.choice, Quot.sound]`.
