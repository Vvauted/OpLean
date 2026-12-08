/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.AsyncLoweringDefs
public import OpLean.High.GemmAblationDefs
public import OpLean.High.MultiWaveGemmFastUnrollEnv

/-!
# Instruction-Level Barrier Checks of the Hoisted GEMM Kernels (`OpLean.High.GemmAsyncChecks`)

Shared definitions and standalone checks for the two hoisted `128×128` GEMM kernels
`multiWaveWmmaGemm128FastRdna3HK` (two-deep prefetch) and `gemm128Ablation2x4Hoisted1DeepHK`
(one-deep prefetch). The full set of instruction-level side conditions is `HKernel.asyncCheck`
(`OpLean.High.AsyncAuto`), decided per kernel in `OpLean.High.GemmAsync`; this file keeps the
standalone `HStmt.asyncOk` instances (every memory instruction of the lowered body has the shape
its tile statement prescribes and no instruction overwrites an address register), the store-site
equality of the two kernels, and negative witnesses for `HStmt.checkLoadStoreEpochs`.

`gemm128AsyncEnv` is an environment for the `128×128` store geometry (the generic replacement is
`HMatUnrollEnv.ofSingleTensor`). Its output region is "tensor 2" as a whole,
so it carries only the arithmetic store bounds of the functional theorem (`hN128`, `hBoundC`) and
no non-aliasing or buffer-size assumption: global loads and stores never share a barrier-free
segment, so their addresses need not be separated.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

/-- The address-hoisting spec shared by the two hoisted GEMM kernels. -/
def gemm128HoistSpec : MatrixAddrHoistSpec :=
  { ctaTileWaves := 8
    ldParamId := 0
    waveRowColShift := 1
    waveRowStride := 2
    waveColMask := 1
    waveColStride := 4 }

-- ===========================================================================
-- 1. Two-Deep Kernel (`multiWaveWmmaGemm128FastRdna3HK`)
-- ===========================================================================

set_option maxRecDepth 16384 in
set_option maxHeartbeats 8000000 in
theorem multiWaveWmmaGemm128FastRdna3_asyncOk :
    multiWaveWmmaGemm128FastRdna3HK.body.asyncOk multiWaveWmmaGemm128FastRdna3HK 8
      gemm128HoistSpec [] true = true := by decide

-- ===========================================================================
-- 2. One-Deep Kernel (`gemm128Ablation2x4Hoisted1DeepHK`)
-- ===========================================================================

set_option maxRecDepth 16384 in
set_option maxHeartbeats 8000000 in
theorem gemm128Ablation2x4Hoisted1Deep_asyncOk :
    gemm128Ablation2x4Hoisted1DeepHK.body.asyncOk gemm128Ablation2x4Hoisted1DeepHK 8
      gemm128HoistSpec [] true = true := by decide

/-- Both kernels store the same eight `2×4` output sub-tiles. -/
theorem gemm128Ablation2x4Hoisted1Deep_storeSites :
    gemm128Ablation2x4Hoisted1DeepHK.body.storeSites =
      multiWaveWmmaGemm128FastRdna3HK.body.storeSites := by decide

-- ===========================================================================
-- 3. Negative Witness
-- ===========================================================================

/-- A body that loads tensor `0` and stores tensor `2` without a barrier in between is rejected by
the load/store exclusion check, and accepted once a `syncThreads` separates them. -/
theorem loadStoreSameEpoch_rejected :
    (HStmt.seq (.loadMatrixTile (.vec 0 4) 0 0 0 0 0 true 256 16)
      (.storeMatrixTile (.acc 0 8) 2 1 32 32)).checkLoadStoreEpochs = false := by decide

theorem loadStoreSeparated_accepted :
    (HStmt.seq (.loadMatrixTile (.vec 0 4) 0 0 0 0 0 true 256 16)
      (.seq .syncThreads (.storeMatrixTile (.acc 0 8) 2 1 32 32))).checkLoadStoreEpochs = true := by
  decide

-- ===========================================================================
-- 4. The Environment
-- ===========================================================================

/-- Environment of the instruction-level theorems for a kernel whose store sites are among those
of the two-deep GEMM kernel. The single output region is "tensor 2", so the only obligations are
the arithmetic store bounds, which follow from `hN128` and `hBoundC`. -/
def gemm128AsyncEnv (sites : List (Nat × Nat × MatrixTileSpec))
    (hSub : ∀ x ∈ sites, x ∈ multiWaveWmmaGemm128FastRdna3HK.body.storeSites)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (wgX wgY : Nat)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    HMatUnrollEnv 8 sites where
  ptrs := ptrs
  u32s := u32s
  wgX := wgX
  wgY := wgY
  loopTrips := fun _ => 0
  branchTaken := fun _ => false
  tidRegion := fun t _ => t = 2
  tidDisjoint := fun _ _ _ hne h => hne (h.1.trans h.2.symm)
  hbmWriteBoundsOk := fun tid ld lay hSite =>
    have hS := hSub _ hSite
    have hB := gemm128Fast_hbmWriteBoundsOk ptrs u32s wgX wgY
      (fun _ => 4 * ((128 * wgY + 127) * (u32s 1).toNat + (128 * wgX + 128))) hN128 hBoundC
      (Nat.le_refl _) tid ld lay hS
    ⟨hB.1, hB.2.1, fun _ _ _ _ => (multiWaveWmmaGemm128FastRdna3_storeSites_spec hS).1⟩

end OpLean.High
