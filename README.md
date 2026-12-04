# OpLean

**A Lean 4 verified GPU compiler and static verifier — from high-level tensor algorithms down to executable AMD & NVIDIA machine code.**

OpLean brings mathematical correctness, performance modeling, and hardware-level verification of GPU kernels into a single proof assistant. Every proof across the stack is checked directly by Lean 4's kernel with **zero `sorry`**, **zero `native_decide`**, and **zero external SMT solvers**.

---

## Key Ideas

- **Verify at the right level of abstraction.** Write N-D tensor algorithms, numerical stability laws, and Roofline / complexity bounds at a high level; the compiler automatically discharges low-level synchronization (`s_waitcnt`), register & ABI layout, shared-memory bank safety, and bit-exact machine refinement.
- **Proof-carrying GPU compilation.** Emit executable AMDGPU ELF64 `.co` binaries (`gfx942` / `gfx1100`) only when accompanied by machine-checked safety, ABI, resource, and functional-refinement certificates — validated on real ROCm hardware (including a bit-exact `7.71 TFLOPS` multi-CTA GEMM on Radeon RX 7900 XT).
- **Static verification & refutation on real-world kernels.** Audit untouched `@triton.jit` Python kernels, MLIR `.ttir`, NVIDIA Hopper/Blackwell PTX, and precompiled AMDGPU `.co` binaries to produce either inductive safety proofs or concrete counterexample witnesses.
- **Minimal trusted computing base.** All exported theorems depend exclusively on Lean 4's standard foundational axioms (`propext`, `Classical.choice`, `Quot.sound`), audited in [`OpLean/AxiomsCheck.lean`](OpLean/AxiomsCheck.lean).

---

## What's Inside

### 1. High-Level Tensor IR & Automated Lowering
Separate algorithmic reasoning from hardware plumbing ([design & case studies](reports/strong_ir_automated_proof_gap.md)):
- **Exact operator math & Roofline bounds** — Formal proofs of FlashAttention online softmax equivalence and I/O optimality, tiled GEMM bandwidth compression, fused Residual + RMSNorm, Granlund-Montgomery fast `div`/`mod`, and asymptotic complexity bounds.
- **Automated proof-gap discharge** — Compiles structured N-D tensor programs with swizzled shared memory and software-pipelined loops into physical GPU kernels, automatically synthesizing minimal wait schedules, loop invariants, and bit-exact single-wave / schedule-universal multi-wave refinement proofs (or returning actionable diagnostics when LDS, bank-conflict, or occupancy budgets fail).

### 2. Proof-Carrying AMDGPU Compilation
Compile certified kernels directly to AMDHSA ELF64 `.co` binaries runnable via [`hip_runner/`](hip_runner/README.md):
- **Bank-conflict-free layouts** — Parametric 2D affine tile layouts, 128-byte coalescing, and zero-padding XOR swizzling.
- **Schedule-universal multi-wave semantics** — Bit-exact 64-bit addressing, IEEE-754 BF16/FP32 matrix & FMA arithmetic, and barrier-epoch confluence across all wavefront interleavings.
- **Verified binary emission** — Byte-exact instruction and `.kd` descriptor encoding validated against official GPUOpen ISA XML specifications for CDNA3 (`gfx942`) and RDNA3 (`gfx1100`).

### 3. Static Auditing for Triton, PTX & AMDGPU Binaries
Verify or refute existing GPU code without rewriting it:
- **Triton & MLIR (`.py`, `.ttir`)** — Checks non-causal scans, numerical cancellation, narrow-precision reduction overflow, padding identity bugs, non-divisible tail tiles, and cross-CTA store aliasing.
- **NVIDIA PTX (`sm_90a`, `sm_100a`)** — Verifies asynchronous TMA / WGMMA / UMMA pipelines, `mbarrier` byte balance, proxy fences, and cross-CTA release ordering.
- **AMDGPU `.co` binaries (`gfx942`, `gfx950`, `gfx1100`)** — Lifts raw `.text` machine words inside Lean, checks CFG register/waitcnt/hazard safety, and performs proof-carrying `s_waitcnt` binary relaxation.

---

## Real-World Audits & Reports

| Scope | Target | Report |
|---|---|---|
| High-level IR & automated lowering | Fusion, swizzled GEMM, RDNA3 multi-wave FMA+reduction | [`reports/strong_ir_automated_proof_gap.md`](reports/strong_ir_automated_proof_gap.md) |
| Triton & NVIDIA PTX static audits | `vLLM`, `SGLang`, `FlagGems`, `FlashInfer`, `Liger-Kernel` | [`reports/nvidia_triton_open_source_bugs.md`](reports/nvidia_triton_open_source_bugs.md) |
| Hopper `sm_90a` WGMMA/TMA audits | Open-source SM90 CUDA/PTX kernels | [`reports/hopper_sm90_open_source_audit.md`](reports/hopper_sm90_open_source_audit.md) |
| AMDGPU `.co` corpus scan & patching | [`ROCm/aiter`](https://github.com/ROCm/aiter) ([#8890](https://github.com/ROCm/aiter/issues/8890)–[#8894](https://github.com/ROCm/aiter/issues/8894)) | [`reports/mi300x_aiter_full_scan.md`](reports/mi300x_aiter_full_scan.md) |

---

## Quick Start

Requires [elan](https://github.com/leanprover/elan) (the pinned Lean 4 version in `lean-toolchain` is installed automatically).

```bash
lake exe cache get                        # optional: download prebuilt Mathlib4 cache
lake build                                # build library, CLI (`oplean`), emitter & test runner
lake test                                 # run all 38 end-to-end regression tests
lake env lean OpLean/AxiomsCheck.lean     # verify standard-axioms-only soundness
```

### Example CLI Commands

```bash
# Audit a @triton.jit kernel (high-level semantics & tile memory safety)
.lake/build/bin/oplean audit-dsl-hl path/to/kernel.py
.lake/build/bin/oplean audit-triton path/to/kernel.py

# Audit NVIDIA PTX or precompiled AMDGPU .co binaries
.lake/build/bin/oplean audit-universal path/to/kernel.ptx --hw-spec specs/hardware/nvidia_sm90a.json
.lake/build/bin/oplean audit-amdgpu tests/corpus/aiter_gfx942/all_reduce.co --check-relax --certify-binary

# Emit proof-carrying CDNA3 / RDNA3 ELF64 .co binaries & cross-vendor Hopper sm_90a PTX
.lake/build/bin/oplean emit-co --list
.lake/build/bin/oplean emit-co --all --out /tmp/verified_co --manifest /tmp/verified_co/manifest.json
.lake/build/bin/oplean emit-high-co double_buf_wmma_gemm_rdna3 --out /tmp/wmma_gemm.co
.lake/build/bin/oplean emit-high-ptx double_buf_wmma_gemm_rdna3 --out /tmp/wmma_gemm_hopper.ptx
.lake/build/bin/oplean diagnose-high double_buf_wmma_gemm_rdna3 --json
```

---

## Repository Layout

```text
OpLean/
├── Core/        # Cost algebra, Roofline arithmetic intensity, SIMT core IR
├── Layout/      # 2D affine tile layouts, coalescing, XOR swizzle proofs
├── Kernels/     # Operator proofs (FlashAttention, GEMM, Transpose, numerical laws)
├── Opt/         # Certified optimizations (fast div/mod, vectorization, fusion, pipelining)
├── High/        # High-level N-D IR, lowering compiler, automated refinement & examples
├── Lang/        # Low-level GPU DSL, AutoVerify, complexity, BitVec64 & multi-wave semantics
├── Tile/        # Triton / MLIR .ttir static semantics & refuters
├── Hardware/    # Parameterized async hardware verification core (NVIDIA & AMD)
├── Sync/        # Hopper/Blackwell TMA + WGMMA/UMMA synchronization verifiers
├── AMDGPU/      # CDNA3/CDNA4/RDNA3 ISA specs, codecs, binary lifters & patcher
├── Machine/     # Warp-level operational semantics
└── Examples/    # Certified CDNA3 & RDNA3 kernels ready for `.co` emission
OpLeanTool/      # `oplean` CLI, ELF64 `.co` emitter, frontends & regression test suite
hip_runner/      # C++17 HIP host runner for executing emitted `.co` binaries on ROCm GPUs
kernels/         # Reference HIP & CUDA comparison kernels
specs/           # Hardware JSON specs & official AMDGPU ISA tables
reports/         # Audit reports and case studies
```

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
