# OpLean

**OpLean: A Lean 4 verified GPU compiler and static verifier — separating high-level N-D tensor algorithms, exact `ℝ` mathematics, and `Complexity` proofs from automated low-level `s_waitcnt`, ABI, layout, realizability, and binary `.co` ELF64 proof discharge.**

OpLean unifies the mathematical, architectural, and binary layers of GPU kernel engineering inside a single theorem prover. Every proof across the stack is checked directly by Lean 4's kernel with **zero `sorry`**, **zero `native_decide`**, and **zero external SMT solvers**.

---

## Architecture Overview

```text
┌──────────────────────────────────────────────────────────────────────────────────┐
│ 1. Operator Mathematics & Cost Algebra  (OpLean.Core, OpLean.Kernels)            │
│    • Compositional HardwareCost (HBM bytes, 128B tx, SMEM replays, FLOPs, span)  │
│    • Exact ℝ equivalence & I/O bounds: FlashAttention (online softmax), GEMM     │
├──────────────────────────────────────────────────────────────────────────────────┤
│ 2. Tile Layouts & Memory Coalescing     (OpLean.Layout)                          │
│    • Parametric 2D affine layouts & 128-byte global sector coalescing            │
│    • 2D-injective XOR swizzling: 0 bank conflicts on row & col with 0 padding    │
├──────────────────────────────────────────────────────────────────────────────────┤
│ 3. Verified Optimization Passes         (OpLean.Opt)                             │
│    • BitVec 32 Granlund-Montgomery fast div/mod (∀ 2^32 inputs), LDG.128 (4×)    │
│    • Kernel fusion (Residual + RMSNorm) & Max-Plus async pipeline overlap        │
├──────────────────────────────────────────────────────────────────────────────────┤
│ 4. Multi-Wave DSL & .co Synthesis       (OpLean.Lang, OpLean.Examples)           │
│    • `roof_kernel` DSL + Weakest-Precondition tactics over BitVec64 & IEEE-754   │
│    • Schedule-universal multi-wave workgroup confluence (∀ NW! wave schedules)   │
│    • Proof-gated ELF64 `.co` emission (`oplean emit-co`) -> live GPU execution   │
├──────────────────────────────────────────────────────────────────────────────────┤
│ 5. Strong High-Level IR & Automated Proof-Gap Discharge (OpLean.High, AutoVerify)│
│    • N-D `StrongIR` (`TensorLayout`, `SmemTileSpec`, `forLoop`, `pipelinedLoop`) │
│    • `Lowering` + `AutoVerify`: minimal `s_waitcnt` sync, ABI, layout & wave fit │
│    • Vertical Roofline/Complexity transfer (`lowerHKernel_computeBound_iff`)     │
│    • `HighLevelSem` / `TritonSem` static Python AST & TTIR -> cyclic CFG audits  │
├──────────────────────────────────────────────────────────────────────────────────┤
│ 6. Universal Hardware & Machine Code    (OpLean.Hardware, Sync, AMDGPU, Tool)    │
│    • JSON-parameterized `UniversalAsync` core on `.ptx`/`.s`/`.co` (NVIDIA & AMD)│
│    • Zero-TCB `.co` lifter, proof-carrying `patch-co` optimizer & witness replay │
└──────────────────────────────────────────────────────────────────────────────────┘
```

---

## Core Subsystems

### 1. Operator Mathematics & Roofline Cost Algebra (`OpLean.Core`, `OpLean.Kernels`)

`HardwareCost` models HBM read/write volume, 128-byte memory transactions, shared-memory bank-conflict replays, FLOPs, barrier count, and parallel span under compositional sequential (`seq`), parallel (`par`), loop (`repeatN`), and CTA-grid (`parN`) combinators:

- **FlashAttention (`FlashAttention.lean`)** — Proves `flashAttn_online_eq_exactAttn`: over exact reals (`ℝ` with `Real.exp`), folding rescaled tile states `(m, l, acc)` across arbitrary KV tile partitions produces the exact un-tiled attention output, while eliminating all `Θ(N²)` HBM writes (`flashAttn_zero_quadratic_writes`, `flashAttn_io_strictly_less`).
- **Tiled GEMM & Transpose (`TiledGemm.lean`, `Transpose.lean`)** — Proves `tiledMatmul_eq_matmulSpec` alongside exact `B×` HBM read compression (`tiledGemm_hbmRead_reduction`) and Roofline arithmetic-intensity scaling (`tiledGemm_read_ai_gain`).

### 2. Tile Layout & XOR Swizzle Algebra (`OpLean.Layout`)

Formalizes CuTe-style 2D strided tile layouts, 32-bank shared/LDS memory conflict counting, and 128-byte global sector coalescing (`Swizzle.lean`, `LdsAudit.lean`):

- Proves universally that naive row-major `32 × 32` tiles suffer 32-way column bank conflicts (`naive_col_fullConflict`), whereas XOR swizzling (`col ^^^ row`, plus `b64`/`b128` tensor-core swizzles on CDNA3/RDNA3) achieves **zero bank conflicts** on both row and column accesses (`swizzled_col_conflictFree`), **zero padding overhead**, and 2D injectivity (`swizzled_injective_2d`).

### 3. Verified GPU Optimization Passes (`OpLean.Opt`)

Certifies low-level constant-factor transformations (`ConstantOpt.lean`) via pure arithmetic and `BitVec` reasoning:

- **Granlund-Montgomery Fast `div`/`mod`** — `fastDiv32_exact` and `fastMod32_exact` across all `2^32` unsigned inputs, paired with SIMT differential lowering (`simt_div32_to_fastDiv_certified`, `4×` warp cycle reduction).
- **Vectorized Memory & Kernel Fusion** — `LDG.128` `4×` load vectorization (`simt_ldg128_vectorize_certified`) and fused Residual + RMSNorm / 3-stage elementwise pipelines (`fused_residual_rmsnorm_certified`, exact `ℝ` equivalence + `3×`–`7×` HBM traffic reduction).
- **Async Pipelining & Overlap** — Max-Plus makespan bounds for software pipelining and multi-GPU compute-communication overlap (`pipelined_balanced_2x`, `comm_overlap_savings`).

### 4. Multi-Wave Operator DSL & Proof-Gated `.co` Compiler (`OpLean.Lang`, `OpLean.Examples`)

Operators authored in the `roof_kernel` DSL are compiled to executable AMDHSA COv5 ELF64 `.co` binaries **only** when packaged as a `VerifiedKernel` carrying five machine-checked proofs:

```lean
structure VerifiedKernel where
  kernel       : GKernel
  syncProof    : GSyncTripleArch kernel.arch emptyAbs kernel.body postSync -- FIFO scoreboard safety
  layoutProof  : GLayoutSafe kernel.body                                   -- 0 bank conflicts & coalesced HBM
  abiProof     : GAbiValid kernel                                          -- AMDHSA kernarg ABI layout
  realizeProof : GRealizable kernel minWaves                               -- 0 spill, 64KB LDS & occupancy bound
  costProof    : ∀ env, GCostBound env kernel.body (costSpec env)          -- Parametric HardwareCost bound
  specProof    : SpecProp                                                  -- BitVec64 / IEEE-754 HBM refinement
```

- **Schedule-Universal Multi-Wave Semantics (`WorkgroupSem.lean`)** — Models `NW` wavefronts × `W` lanes sharing `BitVec 64`-addressed HBM and LDS, proving barrier-epoch confluence (`wgEpoch_*_confluent`) across all `NW!` wavefront schedules, IEEE-754 BF16→FP32 `v_wmma`/`v_mfma` arithmetic, fallthrough branch elision (`elideFallthrough_preserves_bvWgExec`), and byte-exact instruction + 64-byte `.kd` encoding (`EncodeSound`, `ElfDescriptorSound`).
- **11 End-to-End Verified Kernels (`OpLean/Examples/`)** — Spanning CDNA3 (`gfx942`) and RDNA3 (`gfx1100`): `SwizzledTranspose` (single- & 4-wave `64×64`), `TiledMfmaGemm`, `FlashAttentionKernel`, `AllReduce`, `WmmaGemmRdna3`, multi-CTA ping-pong `TiledWmmaGemmRdna3` (**`7.71 TFLOPS`** bit-exact on **AMD Radeon RX 7900 XT** via [`hip_runner/`](hip_runner/README.md)), 8-wave `128×128×32` `IndustrialWmmaGemmRdna3` (`8×` HBM read sharing), and `FusedFmaReduceRdna3`.

### 5. Strong High-Level IR, Automated Proof-Gap Discharge & Static Verifiers (`OpLean.High`, `OpLean.Lang.AutoVerify`, `OpLean.Tile`, `OpLean.Hardware`, `OpLean.Sync`, `OpLean.AMDGPU`)

OpLean cleanly separates authoring from low-level hardware proof obligations ([`reports/strong_ir_automated_proof_gap.md`](reports/strong_ir_automated_proof_gap.md)):

- **Strong High-Level N-D IR & Complexity (`OpLean.High.StrongIR`, `OpLean.Kernels.NumericalLaws`, `OpLean.Lang.Complexity`)** — Kernel authors work purely with symbolic strided `TensorLayout`s, explicit staged/swizzled `SmemTileSpec`s, structured loops (`forLoop`, `pipelinedLoop`), and pure `ℝ`/`ℕ` theorems (`onlineLseCombine_assoc`, `onlineLse_eval_eq_exact`, `reverseSuffixSum_nonneg`, `centeredVar_shift_invariant`, `gnBwdDot_split`, `IsBigO_nat`, `IsLittleO_nat`, `IsBigO3`, `HIsComputeBound`).
- **Automated Low-Level Proof Gap Discharge & Compiler Refinement (`OpLean.Lang.AutoVerify`, `OpLean.High.Lowering`, `OpLean.High.Refinement`)** — `lowerHKernel` + `insertAutoSync` + `checkSyncAuto_sound` + `checkLayoutSafeBool_sound` + `checkAbiValidBool_sound` + `checkRealizableBool_sound` automatically pack AMDHSA kernargs, map registers, compute N-D/CTA/loop-stride global addresses & `2^stages` LDS butterflies, synthesize minimal hardware `s_waitcnt` schedules and `pingPong` invariants, transfer Roofline/complexity bounds (`lowerHKernel_io_flops_eq`, `lowerHKernel_ai_eq`, `lowerHKernel_computeBound_iff`), prove automated bit-exact `BvCfgExec` & schedule-universal multi-wave `BvWgExec` functional refinement (`lowerHKernel_refines_bvCfgExec`, `lowerHKernel_refines_bvWgExec`, `bSumNat_eq_range_sum`, `butterflyFloat_eq_nat`), and emit certified ELF64 `.co` binaries via zero-touch `compileToVerifiedKernel` — or report structured `LowLevelDiag` errors (`LDS_OVERFLOW`, `LAYOUT_BANK_CONFLICT`, `SYNC_HAZARD`, `ABI_INVALID`, `REGISTER_OR_OCCUPANCY`) when budgets fail (`OpLean.High.Examples`).
- **High-Level Algorithmic, Numerical & Spatial DSL Semantics (`HighLevelSem.lean`, `HighLevelAudit.lean`, `oplean audit-dsl-hl`)** — Compiles `@triton.jit` Python ASTs and MLIR `.ttir` (`tt.func`) modules into cyclic `HlKernelSpec` control-flow graphs strictly invariant under arbitrary identifier $\alpha$-renaming (`v0, v1, v2, ...`). Proves (`checkHlCfgTrieSafe_sound`) or constructively refutes (`checkHlFailPath_not_safe`) causal vs full-slice dependency cones (`HL_NONCAUSAL_SCAN_UNDERFLOW`, `HL_SCAN_SUBTRACTION_CANCELLATION`), log-base consistency (`HL_LOG_BASE_MISMATCH`), narrow `fp16`/`fp8` dynamic-width reductions (`HL_LOW_PRECISION_REDUCE_OVERFLOW`), uncentered unclamped `E[X^2] - E[X]^2` variance cancellation (`HL_NAIVE_VARIANCE_CANCELLATION`), Triton 3.x zero-fill pad-homomorphism (`HL_NONHOMOMORPHIC_PAD_REDUCE`), and multi-CTA `HlPidMask` store disjointness (`HL_CROSS_CTA_STORE_ALIASING`).

- **High-Level Tile & Triton DSL Semantics (`TritonSem.lean`, `PythonAst.lean`, `oplean audit-triton`)** — Parses `@triton.jit` Python ASTs (and Triton MLIR `.ttir` `tt.func` modules) into cyclic `TileCfg` control-flow graphs with `if/else` diamonds and `for`/`while` (`scf.for`) back-edges, verifying symbolic non-divisible tail tiles `(M, N, K)`, contracted vs outer `tl.dot` axes, reduction padding identities (`other=` vs `tl.max` / `tl.min` / `tl.sum` / `tl.prod`), IEEE-754 `{0, ±finite, ±∞, NaN, uninit}` propagation, and `int32` vs `int64` pointer offsets (`checkTileCfgGridTriesSafe_mem_sound`, `checkTileCfgFailWitness_not_safe`).
- **JSON-Parameterized Universal Hardware Core (`UniversalAsync.lean`, `oplean audit-universal`)** — Operates directly on machine-level PTX (`.ptx`), AMDGPU assembly (`.s`), and ELF64 binaries (`.co`), unifying asynchronous completion queues (`sameQueueWriteInOrderMask`), `mbarrier.arrive.expect_tx` vs predicated TMA byte balance, proxy fences, cross-warp shared-memory barrier epochs, and cross-CTA release fences (`fence.acq_rel.gpu` / `st.global.release.gpu`) across NVIDIA (`sm_90a`, `sm_100a`) and AMD (`gfx942`, `gfx1100`) under a single parameterized theorem (`checkUniversalCfgTrieSafe_sound`, `checkUniversalFailWitness_not_safe`), complementing specialized Hopper/Blackwell WGMMA/UMMA CFG verifiers (`HopperCfg.lean`, [`reports/hopper_sm90_open_source_audit.md`](reports/hopper_sm90_open_source_audit.md)).
  - *Mainstream NVIDIA & Triton validation*: Automatically audited untouched `@triton.jit` and compiled PTX kernels across `vLLM`, `SGLang`, `FlagGems`, `FlashInfer`, and `Liger-Kernel` with live Lean 4 refutations and inductive safety certificates ([`reports/nvidia_triton_open_source_bugs.md`](reports/nvidia_triton_open_source_bugs.md)).
- **AMDGPU Binary Lifting, Pruning & Patching (`FastCfgCert`, `BinaryLifters`, `BinaryPatch`, `ScalarFeasibility`, `HardwareHazards`, `Completeness`)** — Decodes precompiled `.co` binaries against official GPUOpen XML specs (CDNA3 `gfx942`, CDNA4 `gfx950`, RDNA3 `gfx1100`), lifts raw `.text` words inside Lean's kernel, prunes infeasible scalar branches (`checkScalarPathInfeasible_sound`), and rewrites redundant `s_waitcnt` words in place with Zero-TCB certificates (`oplean patch-co`, `checkPatchedBinary*TrieSafe_sound`), validated on [`ROCm/aiter`](https://github.com/ROCm/aiter) ([#8890](https://github.com/ROCm/aiter/issues/8890)–[#8894](https://github.com/ROCm/aiter/issues/8894), [`reports/mi300x_aiter_full_scan.md`](reports/mi300x_aiter_full_scan.md)).

---

## Quick Start

Requires [elan](https://github.com/leanprover/elan) (automatically selects the pinned Lean 4 toolchain from `lean-toolchain`).

```bash
lake exe cache get   # optional: fetch prebuilt Mathlib4 cache
lake build           # builds OpLean, OpLeanTool, oplean, oplean_emit, oplean_test
lake test            # runs all 37 end-to-end regression tests
lake env lean OpLean/AxiomsCheck.lean
```

### CLI Overview (`oplean`)

```bash
# 1. Audit high-level @triton.jit (.py / .ttir) kernels & machine-ISA (.ptx / .s / .co) synchronization:
.lake/build/bin/oplean audit-dsl-hl path/to/kernel.py
.lake/build/bin/oplean audit-triton path/to/kernel.py
.lake/build/bin/oplean audit-universal path/to/kernel.ptx --hw-spec specs/hardware/nvidia_sm90a.json

# 2. Emit proof-carrying CDNA3 / RDNA3 ELF64 .co binaries from VerifiedKernel specs:
.lake/build/bin/oplean emit-co --list
.lake/build/bin/oplean emit-co --all --out /tmp/verified_co --manifest /tmp/verified_co/manifest.json

# 4. Compute analytical Roofline bounds & reconcile against Nsight Compute (ncu) profiles:
.lake/build/bin/oplean bounds --kernel tiled_gemm --M 4096 --N 4096 --K 4096 --B 128
.lake/build/bin/oplean bounds --kernel flash_attention --N 4096 --d 128 --Br 64
.lake/build/bin/oplean reconcile-ncu --spec spec.json --from-csv profile.csv

# 5. Verify Hopper/Blackwell PTX & CuTe WGMMA/TMA pipelines and Granlund-Montgomery lowering:
.lake/build/bin/oplean verify-ptx tests/fixtures/hopper_gemm_ok.ptx
.lake/build/bin/oplean audit-hopper kernels/cuda_sm90/gemm_sm90.cu
.lake/build/bin/oplean verify-opt tests/fixtures/div96_naive.ptx tests/fixtures/div96_fast.ptx

# 6. Audit & binary-optimize precompiled AMDGPU (gfx942 / gfx950 / gfx1100 .co) kernels:
.lake/build/bin/oplean audit-amdgpu tests/corpus/aiter_gfx942/all_reduce.co --check-relax --certify-binary
.lake/build/bin/oplean patch-co tests/corpus/aiter_gfx942/all_reduce.co --out /tmp/all_reduce_opt.co
.lake/build/bin/oplean scan-amdgpu-corpus tests/corpus/aiter_gfx942 --check-relax --report /tmp/report.md
.lake/build/bin/oplean export-llm tests/corpus/aiter_gfx942/fwd_hd128_bf16_causal_rtz.co --out /tmp/bundle
```

---

## Repository Structure

```text
OpLean/
├── Core/          # HardwareCost algebra, Roofline arithmetic intensity, SIMT core IR
├── Layout/        # 2D affine layouts, 128B sector coalescing, XOR swizzle zero-conflict proofs
├── Kernels/       # Certified FlashAttention, Tiled GEMM, Transpose, and NumericalLaws
├── Opt/           # Granlund-Montgomery fast div/mod, LDG.128 vectorization, fusion, pipelining
├── High/          # StrongIR (N-D tensor/loop/SMEM), Lowering compiler, Refinement & Examples
├── Tile/          # High-level Triton / Tile-IR & algebraic/numerical DSL semantics & verifiers
├── Hardware/      # JSON-parameterized UniversalAsync hardware core (queues, mbarrier, epochs)
├── Sync/          # Hopper/Blackwell multi-stage TMA + WGMMA/UMMA mbarrier & cyclic CFG verifiers
├── Machine/       # Warp-level SIMT operational machine & cost-annotated execution
├── Lang/          # `roof_kernel` DSL, `AutoVerify`, Complexity, BitVec64 & multi-wave WG semantics
├── AMDGPU/        # CDNA3/CDNA4/RDNA3 ISA specs, codecs, lifters, binary patcher & scalar pruner
├── Examples/      # 11 end-to-end VerifiedKernel implementations (CDNA3 & RDNA3)
├── EmitVerified.lean # Proof-gated ELF64 `.co` emitter entrypoint (`oplean_emit`)
└── AxiomsCheck.lean  # `#print axioms` audit across all exported theorems
OpLeanTool/        # CLI (`oplean`), ELF64 `.co` emitter, Python/TTIR/ISA frontends, 37-test suite
hip_runner/        # Standalone C++17 HIP host runner for executing emitted `.co` on ROCm GPUs
kernels/           # Reference HIP & CUDA SM90 comparison kernels
specs/             # Parameterized GPU hardware specs (`hardware/`) & official XML ISA tables (`amdgpu/`)
reports/           # Mainstream NVIDIA/Triton, Hopper/Blackwell & AMDGPU corpus audit reports
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
