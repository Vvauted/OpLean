# OpLean

**A Lean 4 framework for formally verified GPU operators — from algorithmic mathematics and Roofline cost algebra down to multi-wave SIMT semantics, proof-gated `.co` compilation, and machine-code verification.**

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
│ 5. Hardware Synchronization & ISA Specs (OpLean.Sync, OpLean.AMDGPU)             │
│    • NVIDIA Hopper (sm_90a): S-stage TMA + WGMMA mbarrier parity & deadlock-free │
│    • AMD CDNA3 (gfx942) & RDNA3 (gfx1100): official XML codecs, vmcnt/lgkmcnt    │
├──────────────────────────────────────────────────────────────────────────────────┤
│ 6. Machine-Code & PTX Verification      (OpLeanTool, BinaryLifters, Completeness)│
│    • PTX pipeline/optimization verifier & Nsight Compute Roofline reconciliation │
│    • Zero-TCB .co machine-word lifter, s_nop hazards & MOP=MFP witness replay    │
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

### 5. Cross-Vendor Synchronization & Binary Auditing (`OpLean.Sync`, `OpLean.AMDGPU`, `OpLeanTool`)

OpLean's ISA and synchronization theories also power standalone static and proof-generating auditors for external GPU code:

- **NVIDIA Hopper (`sm_90a`) `mbarrier` & PTX (`MBarrier.lean`)** — Universal proofs over arbitrary stage counts `S ≥ 2` and loop bounds `K` for circular TMA (`cp.async.bulk`) + WGMMA pipelines (`parity_flips_on_stage_reuse`, `no_raw_hazard`, `no_war_hazard`, `deadlock_free_terminates`), exposed via `oplean verify-ptx` and `oplean verify-opt`.
- **AMDGPU Binary Lifting, `s_nop` & `MOP = MFP` Completeness (`FastCfgCert`, `BinaryLifters`, `HardwareHazards`, `Completeness`)** — Decodes precompiled `.co` binaries against official GPUOpen XML specs (`1,150` CDNA3 & RDNA3 instructions), lifts raw 32-bit `.text` words inside Lean's kernel (`--certify-binary`), proves constructive `[propext, Quot.sound]` safety invariants (plus `s_waitcnt` relaxation), or replays a concrete `FailWitness` path proving `¬ CfgRegSafe`.
  - *Production validation*: Audited all `1,506` MI300X (`gfx942`) `.co` binaries in [`ROCm/aiter`](https://github.com/ROCm/aiter) (`100%` decode; `1,145 / 1,145` passing kernels proved in Lean's kernel; `359 / 359` `FAIL` kernels witness-verified across `15,887` sites, uncovering 5 classes of real upstream race and `.kd` bugs — see [`reports/mi300x_aiter_full_scan.md`](reports/mi300x_aiter_full_scan.md) and [`reports/aiter_github_issues_draft.md`](reports/aiter_github_issues_draft.md)).

---

## Quick Start

Requires [elan](https://github.com/leanprover/elan) (automatically selects Lean `v4.29.0-rc2` from `lean-toolchain`).

```bash
lake exe cache get   # optional: fetch prebuilt Mathlib4 cache
lake build           # builds OpLean, OpLeanTool, oplean, oplean_emit, oplean_test
lake test            # runs all 28 end-to-end regression tests
lake env lean OpLean/AxiomsCheck.lean
```

### CLI Overview (`oplean`)

```bash
# 1. Emit proof-carrying CDNA3 / RDNA3 ELF64 .co binaries from VerifiedKernel specs:
.lake/build/bin/oplean emit-co --list
.lake/build/bin/oplean emit-co --all --out /tmp/verified_co --manifest /tmp/verified_co/manifest.json

# 2. Compute analytical Roofline bounds & reconcile against Nsight Compute (ncu) profiles:
.lake/build/bin/oplean bounds --kernel tiled_gemm --M 4096 --N 4096 --K 4096 --B 128
.lake/build/bin/oplean bounds --kernel flash_attention --N 4096 --d 128 --Br 64
.lake/build/bin/oplean reconcile-ncu --spec spec.json --from-csv profile.csv

# 3. Verify Hopper SM90 PTX mbarrier pipelines & Granlund-Montgomery lowering:
.lake/build/bin/oplean verify-ptx tests/fixtures/hopper_gemm_ok.ptx
.lake/build/bin/oplean verify-opt tests/fixtures/div96_naive.ptx tests/fixtures/div96_fast.ptx

# 4. Audit precompiled AMDGPU (.co / .s) binaries or full corpora with Live-Lean proofs:
.lake/build/bin/oplean audit-amdgpu tests/corpus/aiter_gfx942/all_reduce.co --check-relax --certify-binary
.lake/build/bin/oplean scan-amdgpu-corpus tests/corpus/aiter_gfx942 --check-relax --report /tmp/report.md
.lake/build/bin/oplean export-llm tests/corpus/aiter_gfx942/fwd_hd128_bf16_causal_rtz.co --out /tmp/bundle
```

---

## Repository Structure

```text
OpLean/
├── Core/          # HardwareCost algebra, Roofline arithmetic intensity, SIMT core IR
├── Layout/        # 2D affine layouts, 128B sector coalescing, XOR swizzle zero-conflict proofs
├── Kernels/       # Certified FlashAttention (online softmax), Tiled GEMM, and Transpose
├── Opt/           # Granlund-Montgomery fast div/mod, LDG.128 vectorization, fusion, pipelining
├── Sync/          # Hopper SM90 multi-stage TMA + WGMMA mbarrier parity & deadlock freedom
├── Machine/       # Warp-level SIMT operational machine & cost-annotated execution
├── Lang/          # `roof_kernel` DSL, WP tactics, BitVec64/IEEE-754 & multi-wave WG semantics
├── AMDGPU/        # CDNA3 (gfx942) & RDNA3 (gfx1100) ISA specs, codecs, encoders & CFG verifiers
├── Examples/      # 11 end-to-end VerifiedKernel implementations (CDNA3 & RDNA3)
├── EmitVerified.lean # Proof-gated ELF64 `.co` emitter entrypoint (`oplean_emit`)
└── AxiomsCheck.lean  # `#print axioms` audit across all exported theorems
OpLeanTool/        # CLI (`oplean`), PTX & ELF64 `.co` frontends, NCU reconciler, 28-test suite
hip_runner/        # Standalone C++17 HIP host runner for executing emitted `.co` on ROCm GPUs
kernels/           # Reference HIP & CUDA SM90 comparison kernels
specs/amdgpu/      # Machine-readable CDNA3 & RDNA3 ISA tables from official GPUOpen XML
reports/           # MI300X corpus audit reports & upstream bug analyses
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
