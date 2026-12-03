# Abstraction-Layer Separation & Automated Low-Level Proof Gap Discharge

**Summary.** OpLean separates formal GPU kernel engineering into two clean layers:

1. **Author / Agent Surface (`OpLean.High.StrongIR`, `OpLean.Kernels.NumericalLaws`, `OpLean.Lang.Complexity`)**  
   Kernel authors and proof agents work exclusively in structured N-D tensors (`TensorLayout`), explicit multi-stage/swizzled shared-memory buffers (`SmemTileSpec` with `GSwizzle`), structured grids and pipelines (`parGrid`, `forLoop`, `pipelinedLoop`), and pure `ℝ`/`ℕ` functional & asymptotic theorems (`IsBigO_nat`, `IsLittleO_nat`, `IsBigO3`, `HIsComputeBound`).

2. **Automated Lowering & Proof-Gap Discharge (`OpLean.High.Lowering`, `OpLean.Lang.AutoVerify`)**  
   Every low-level proof obligation created by changing or evolving a high-level kernel is closed automatically by verified compiler machinery:
   - `insertAutoSync`: Synthesizes minimal AMDGPU `s_waitcnt` schedules (`waitVm`, `waitLgkm`, `waitBoth`, `waitVs`) across branches, bounded/unbounded `forRange` loops, and double-buffered `pingPong` loops.
   - `insertAutoSync_preserves_io_flops`: Machine-checked theorem proving wait insertion adds **0** HBM reads/writes/transactions, **0** SMEM bank replays, **0** FLOPs, and **0** barriers.
   - `checkSyncAuto` + `checkSyncAuto_sound`: Decidable verifier synthesizing `ifScalar`/`predSplit` joins, `forRange` loop invariants, and `pingPong` (`inv0`/`inv1`) alternating invariants into full inductive `GSyncTripleArch` proofs with zero manual invariants.
   - `checkLayoutSafeBool_sound`, `checkAbiValidBool_sound`, `checkRealizableBool_sound`: Sound decidable checkers discharging `GLayoutSafe`, `GAbiValid`, and `GRealizable` (zero spills, 64KB LDS limit, register allocation, SIMD wave occupancy).
   - `lowerHKernel_io_flops_eq`, `lowerHKernel_ai_eq`, `lowerHKernel_computeBound_iff`: Vertical transfer theorems lifting high-level `hKernelCost`, Roofline arithmetic intensity, and `HIsComputeBound` proofs directly onto the lowered physical `GKernel`.
   - `compileToVerifiedKernel` & `diagnoseKernel`: Produces proof-carrying `VerifiedKernel` values ready for ELF64 `.co` emission, or crisp machine diagnostics (`LDS_OVERFLOW`, `LAYOUT_BANK_CONFLICT`, `SYNC_HAZARD`, `ABI_INVALID`, `REGISTER_OR_OCCUPANCY`) when high-level resource budgets fail.

---

## Verified Evolutions (`OpLean.High.Examples`)

| Evolution | Author / Agent Work (High Level) | Automated Proof Gap Discharge (`Lowering` + `AutoVerify`) | Binary Certification |
|---|---|---|---|
| **1. Unfused vs Fused Residual + RMSNorm** (`unfusedResidualRmsNormHK` → `fusedResidualRmsNormHK`) | High-level equivalence via `OpLean.Opt.fused_residual_rmsnorm_certified` + `7 → 3` exact HBM compression + `IsBigO_nat` (`O(N)`) + `7/3×` Roofline AI theorem (`fusedResidualRmsNorm_high_spec`) | Automatic AMDHSA kernarg packing, `s_load` prologue waits, `forRange` invariant discharge, `GLayoutSafe`, `GAbiValid`, `GRealizable` via `compileToVerifiedKernel` (`fusedResidualRmsNormVerified`) | Emitted `fused_residual_rmsnorm_verified.co` (`decodeRate = 1.0`, `scratchBytes = 0`, live `auditAmdgpu` `PROVED`) |
| **2. Naive vs Double-Buffered XOR-Swizzled MFMA GEMM** (`naiveTiledGemmHK` → `doubleBufSwizzledGemmHK`) | Functional tiling `OpLean.Kernels.tiledMatmul_eq_matmulSpec` + `IsBigO3` (`O(MT*NT*KH)`) + `IsLittleO_nat` tile vs quadratic separation + `HIsComputeBound` (`doubleBufSwizzledGemm_high_spec`) | Automatic dual-stage `xorSwizzle 3 3` LDS mapping (`0` bank replays), async `waitVm` interleaving, alternating `pingPong` `inv0`/`inv1` invariants, and `IsComputeBound` transfer (`doubleBufSwizzledGemmVerified`) | Emitted `double_buf_swizzled_gemm_verified.co` (`decodeRate = 1.0`, `scratchBytes = 0`, live `auditAmdgpu` `PROVED`) |
| **3. High-Level Budget Refutations** (`oversizedLdsGemmHK`, `linearConflictGemmHK`) | Modify high-level tile shape (`256×128`) or drop XOR swizzle (`.linear 32`) | Constructively rejected with `LDS_OVERFLOW` (`oversizedLdsGemm_diagnosed`) and `LAYOUT_BANK_CONFLICT` (`linearConflictGemm_diagnosed`) without silent miscompilation | — |

---

## Soundness & Axiom Guarantees

- All theorems across `OpLean.Lang.AutoVerify`, `OpLean.High.StrongIR`, `OpLean.High.Lowering`, `OpLean.High.Examples`, and `OpLean.Kernels.NumericalLaws` use zero `sorry`, zero `native_decide`, and only Lean's standard foundational axioms (`propext`, `Classical.choice`, `Quot.sound`) verified in `OpLean/AxiomsCheck.lean`.
- Legacy hand-written string/rule rewrite layers were removed rather than disguised as verification, leaving static refuters (`HighLevelSem`, `TritonSem`, `UniversalAsync`) purely in their verification/counterexample role.
