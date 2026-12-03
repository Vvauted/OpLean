# Abstraction-Layer Separation & Automated Low-Level Proof Gap Discharge

**Summary.** OpLean separates formal GPU kernel engineering into two clean layers:

1. **Author / Agent Surface (`OpLean.High.StrongIR`, `OpLean.Kernels.NumericalLaws`, `OpLean.Lang.Complexity`)**  
   Kernel authors and proof agents work exclusively in structured N-D tensors (`TensorLayout`), explicit multi-stage/swizzled shared-memory buffers (`SmemTileSpec` with `GSwizzle`), structured grids and pipelines (`parGrid`, `forLoop`, `pipelinedLoop`), and pure `ℝ`/`ℕ` functional & asymptotic theorems (`IsBigO_nat`, `IsLittleO_nat`, `IsBigO3`, `HIsComputeBound`).

2. **Automated Lowering, Wait-Elision & Functional Refinement (`OpLean.High.Lowering`, `OpLean.High.Refinement`, `OpLean.Lang.AutoVerify`)**  
   Every low-level proof obligation created by changing or evolving a high-level kernel is closed automatically by verified compiler machinery:
   - `insertAutoSync`: Synthesizes minimal AMDGPU `s_waitcnt` schedules (`waitVm`, `waitLgkm`, `waitBoth`, `waitVs`) across branches, bounded/unbounded `forRange` loops, and double-buffered `pingPong` loops.
   - `insertAutoSync_preserves_io_flops`, `insertAutoSync_preserves_bvExec`, `insertAutoSync_preserves_bvWgExec`: Machine-checked theorems proving wait insertion adds **0** HBM/SMEM/FLOPs/barriers and preserves exact single-wave `BvCfgExec` and schedule-universal multi-wave `BvWgExec` weakest preconditions (`bvGStmtWP_implies_bvCfgExec`, `bvWgGStmtWP_implies_bvWgExec`).
   - `checkSyncAuto` + `checkSyncAuto_sound`: Decidable verifier synthesizing `ifScalar`/`predSplit` joins, `forRange` loop invariants, and `pingPong` (`inv0`/`inv1`) alternating invariants into full inductive `GSyncTripleArch` proofs with zero manual invariants.
   - `checkLayoutSafeBool_sound`, `checkAbiValidBool_sound`, `checkRealizableBool_sound`: Sound decidable checkers discharging `GLayoutSafe`, `GAbiValid`, and `GRealizable` (zero spills, 64KB LDS limit, register allocation, SIMD wave occupancy).
   - `lowerHKernel_io_flops_eq`, `lowerHKernel_ai_eq`, `lowerHKernel_computeBound_iff`: Vertical transfer theorems lifting high-level `hKernelCost`, Roofline arithmetic intensity, and `HIsComputeBound` proofs directly onto the lowered physical `GKernel`.
   - `emitGlobalTileAddr` + `emitButterflyReduce` + `bSumNat_eq_range_sum` + `butterflyFloat_eq_nat`: Real hardware N-D/CTA/loop-stride global byte-address calculation and generalized `2 ^ stages` LDS butterfly reduction lowering over both `BitVec 32` (`sumU32`) and IEEE-754 `natToF32Bits` FMA (`v_fma_f32`).
   - `lowerHKernel_refines_bvCfgExec` & `lowerHKernel_refines_bvWgExec`: End-to-end automated compiler refinement theorems turning clean high-level `StrongIR` proofs (`HExec` / `HWgExec`, zero hardware registers or `s_waitcnt`s) directly into bit-exact `BvCfgExec` / schedule-universal `BvWgExec` theorems on compiled machine ELF64 kernels.
   - `compileToVerifiedKernel` & `diagnoseKernel`: Produces proof-carrying `VerifiedKernel` values ready for ELF64 `.co` emission, or crisp machine diagnostics (`LDS_OVERFLOW`, `LAYOUT_BANK_CONFLICT`, `SYNC_HAZARD`, `ABI_INVALID`, `REGISTER_OR_OCCUPANCY`) when high-level resource budgets fail.

---

## Verified Evolutions (`OpLean.High.Examples`)

| Evolution | Author / Agent Work (High Level) | Automated Proof Gap Discharge (`Lowering` + `Refinement` + `AutoVerify`) | Binary Certification |
|---|---|---|---|
| **1. Unfused vs Fused Residual + RMSNorm** (`unfusedResidualRmsNormHK` → `fusedResidualRmsNormHK`) | High-level equivalence via `OpLean.Opt.fused_residual_rmsnorm_certified` + `7 → 3` exact HBM compression + `IsBigO_nat` (`O(N)`) + `7/3×` Roofline AI theorem (`fusedResidualRmsNorm_high_spec`) | Automatic AMDHSA kernarg packing, `s_load` prologue waits, `forRange` invariant discharge, `GLayoutSafe`, `GAbiValid`, `GRealizable` via `compileToVerifiedKernel` (`fusedResidualRmsNormVerified`) | Emitted `fused_residual_rmsnorm_verified.co` (`decodeRate = 1.0`, `scratchBytes = 0`, live `auditAmdgpu` `PROVED`) |
| **2. Naive vs Double-Buffered XOR-Swizzled MFMA GEMM** (`naiveTiledGemmHK` → `doubleBufSwizzledGemmHK`) | Functional tiling `OpLean.Kernels.tiledMatmul_eq_matmulSpec` + `IsBigO3` (`O(MT*NT*KH)`) + `IsLittleO_nat` tile vs quadratic separation + `HIsComputeBound` (`doubleBufSwizzledGemm_high_spec`) | Automatic dual-stage `xorSwizzle 3 3` LDS mapping (`0` bank replays), async `waitVm` interleaving, alternating `pingPong` `inv0`/`inv1` invariants, and `IsComputeBound` transfer (`doubleBufSwizzledGemmVerified`) | Emitted `double_buf_swizzled_gemm_verified.co` (`decodeRate = 1.0`, `scratchBytes = 0`, live `auditAmdgpu` `PROVED`) |
| **3. High-Level Budget Refutations** (`oversizedLdsGemmHK`, `linearConflictGemmHK`) | Modify high-level tile shape (`256×128`) or drop XOR swizzle (`.linear 32`) | Constructively rejected with `LDS_OVERFLOW` (`oversizedLdsGemm_diagnosed`) and `LAYOUT_BANK_CONFLICT` (`linearConflictGemm_diagnosed`) without silent miscompilation | — |
| **4A. RDNA3 Wave32 Dual-Path + 5-Stage Butterfly** (`dualPathReduceRdna3HK`) | High-level `HExec` proof + `IsBigO_nat` (`O(N)` HBM traffic) for `condBranch` (`add`/`xor`) + 5-stage `.sumU32` `tileReduce` | Zero-touch `dualPathReduceRdna3Verified` + bit-exact `BvCfgExec` HBM theorem `dualPathReduceRdna3_bv_refines_hbm` via `lowerHKernel_refines_bvCfgExec` & `bSumNat_eq_range_sum` | Emitted `dual_path_reduce_rdna3_verified.co` (`gfx1100`, `decodeRate = 1.0`, `scratchBytes = 0`, live `auditAmdgpu` `PROVED`) |
| **4B. RDNA3 `4×Wave32` IEEE-754 FMA + 7-Stage Butterfly** (`multiWaveFmaReduceRdna3HK`) | High-level `HWgExec` proof + `IsBigO_nat` HBM/FLOPs for 128-thread `tileMap .fma` + conditional 7-stage `.sum` `tileReduce` | Zero-touch `multiWaveFmaReduceRdna3Verified` + schedule-universal `BvWgExec` HBM theorem across all `4! = 24` wave schedules (`multiWaveFmaReduceRdna3_wg_refines_hbm`) via `lowerHKernel_refines_bvWgExec`, `f32Fma_nat`, `butterflyFloat_eq_nat`, `bSumNat_eq_range_sum` | Emitted `multiwave_fma_reduce_rdna3_verified.co` (`gfx1100`, `decodeRate = 1.0`, `scratchBytes = 0`, live `auditAmdgpu` `PROVED`) |

---

## Soundness & Axiom Guarantees

- All theorems across `OpLean.Lang.AutoVerify`, `OpLean.High.StrongIR`, `OpLean.High.Lowering`, `OpLean.High.Refinement`, `OpLean.High.Examples`, and `OpLean.Kernels.NumericalLaws` use zero `sorry`, zero `native_decide`, and only Lean's standard foundational axioms (`propext`, `Classical.choice`, `Quot.sound`) verified in `OpLean/AxiomsCheck.lean`.
- Legacy hand-written string/rule rewrite layers were removed rather than disguised as verification, leaving static refuters (`HighLevelSem`, `TritonSem`, `UniversalAsync`) purely in their verification/counterexample role.
