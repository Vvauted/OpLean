/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.MultiWaveGemmFastDefs

/-!
# Zero-New-Primitive Multi-Wave RDNA3 Fused GEMM + ReLU (`OpLean.High.MultiWaveGemmReluDefs`)

Defines `multiWaveWmmaGemm128ReluRdna3HK` via `mkFastGemm128HK` with `mw128ReluEpilogue`
(`.tileZero` + 8× `.tileMapElem .fmax`) and automated verification via `mkFastGemm128_complexity_spec`.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang OpLean.AMDGPU OpLean.High.Examples

/-- Fused ReLU epilogue: zeros scratch tile `v[8..15]` and applies `.fmax` to all 8 accumulators. -/
def mw128ReluEpilogue : HStmt :=
  let z : TileReg := .vec 0 8
  .seq (.tileZero z) <|
  .seq (.tileMapElem (.acc 0 8) .fmax (.reg (.acc 0 8)) (.reg z) 1) <|
  .seq (.tileMapElem (.acc 1 8) .fmax (.reg (.acc 1 8)) (.reg z) 1) <|
  .seq (.tileMapElem (.acc 2 8) .fmax (.reg (.acc 2 8)) (.reg z) 1) <|
  .seq (.tileMapElem (.acc 3 8) .fmax (.reg (.acc 3 8)) (.reg z) 1) <|
  .seq (.tileMapElem (.acc 4 8) .fmax (.reg (.acc 4 8)) (.reg z) 1) <|
  .seq (.tileMapElem (.acc 5 8) .fmax (.reg (.acc 5 8)) (.reg z) 1) <|
  .seq (.tileMapElem (.acc 6 8) .fmax (.reg (.acc 6 8)) (.reg z) 1) <|
       (.tileMapElem (.acc 7 8) .fmax (.reg (.acc 7 8)) (.reg z) 1)

def multiWaveWmmaGemm128ReluRdna3HK : HKernel :=
  mkFastGemm128HK "multi_wave_wmma_gemm128_relu_rdna3" "mw128_relu_wmma_gemm_grid"
    [] (some mw128ReluEpilogue)

theorem multiWaveWmmaGemm128ReluRdna3_wf :
    HKernel.wfForWgMatrixRefinement multiWaveWmmaGemm128ReluRdna3HK 8 = true := by
  decide

theorem multiWaveWmmaGemm128ReluRdna3_hopper_safe :
    OpLean.Sync.HopperCfgSafe (lowerHKernelToHopperCfg multiWaveWmmaGemm128ReluRdna3HK) :=
  lowerHKernelToHopper_safe multiWaveWmmaGemm128ReluRdna3HK (by decide)

abbrev multiWaveWmmaGemm128ReluRdna3Prop : Prop :=
  mkFastGemm128Prop multiWaveWmmaGemm128ReluRdna3HK

theorem multiWaveWmmaGemm128ReluRdna3_complexity_spec : multiWaveWmmaGemm128ReluRdna3Prop := by
  simpa only [multiWaveWmmaGemm128ReluRdna3Prop, multiWaveWmmaGemm128ReluRdna3HK] using
    mkFastGemm128_complexity_spec "multi_wave_wmma_gemm128_relu_rdna3"
      "mw128_relu_wmma_gemm_grid" [] (some mw128ReluEpilogue) 4096
      (fun _ => by simp [mw128ReluEpilogue, hStmtCost, HardwareCost.zero])
      (fun _ => by simp [mw128ReluEpilogue, hStmtCost, HardwareCost.seq, HardwareCost.zero, TileReg.acc])

set_option maxHeartbeats 800000 in
def multiWaveWmmaGemm128ReluRdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel multiWaveWmmaGemm128ReluRdna3HK emptyAbs
    (by decide) (by decide) (by decide) (by decide)
    multiWaveWmmaGemm128ReluRdna3Prop multiWaveWmmaGemm128ReluRdna3_complexity_spec

end OpLean.High
