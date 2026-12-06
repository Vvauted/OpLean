/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.MultiWaveGemmFastDefs

/-!
# Zero-New-Primitive Multi-Wave RDNA3 Fused GEMM + Runtime Scale (`OpLean.High.MultiWaveGemmScaleDefs`)

Defines `multiWaveWmmaGemm128ScaleRdna3HK` via `mkFastGemm128HK` with `mw128ScaleEpilogue`
(`.tileMapElem .mov` broadcasting `ALPHA` + 8× `.tileMapElem .fmul`).
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang OpLean.AMDGPU OpLean.High.Examples

/-- Fused scalar-scale epilogue: broadcasts `u32Params[3] = ALPHA` and multiplies all 8 accumulators. -/
def mw128ScaleEpilogue : HStmt :=
  let s : TileReg := .vec 0 8
  .seq (.tileMapElem s .mov (.u32Param 3) (.reg s) 0) <|
  .seq (.tileMapElem (.acc 0 8) .fmul (.reg (.acc 0 8)) (.reg s) 1) <|
  .seq (.tileMapElem (.acc 1 8) .fmul (.reg (.acc 1 8)) (.reg s) 1) <|
  .seq (.tileMapElem (.acc 2 8) .fmul (.reg (.acc 2 8)) (.reg s) 1) <|
  .seq (.tileMapElem (.acc 3 8) .fmul (.reg (.acc 3 8)) (.reg s) 1) <|
  .seq (.tileMapElem (.acc 4 8) .fmul (.reg (.acc 4 8)) (.reg s) 1) <|
  .seq (.tileMapElem (.acc 5 8) .fmul (.reg (.acc 5 8)) (.reg s) 1) <|
  .seq (.tileMapElem (.acc 6 8) .fmul (.reg (.acc 6 8)) (.reg s) 1) <|
       (.tileMapElem (.acc 7 8) .fmul (.reg (.acc 7 8)) (.reg s) 1)

def multiWaveWmmaGemm128ScaleRdna3HK : HKernel :=
  mkFastGemm128HK "multi_wave_wmma_gemm128_scale_rdna3" "mw128_scale_wmma_gemm_grid"
    ["ALPHA"] (some mw128ScaleEpilogue)

theorem multiWaveWmmaGemm128ScaleRdna3_wf :
    HKernel.wfForWgMatrixRefinement multiWaveWmmaGemm128ScaleRdna3HK 8 = true := by
  decide

theorem multiWaveWmmaGemm128ScaleRdna3_hopper_safe :
    OpLean.Sync.HopperCfgSafe (lowerHKernelToHopperCfg multiWaveWmmaGemm128ScaleRdna3HK) :=
  lowerHKernelToHopper_safe multiWaveWmmaGemm128ScaleRdna3HK (by decide)

abbrev multiWaveWmmaGemm128ScaleRdna3Prop : Prop :=
  mkFastGemm128Prop multiWaveWmmaGemm128ScaleRdna3HK

theorem multiWaveWmmaGemm128ScaleRdna3_complexity_spec : multiWaveWmmaGemm128ScaleRdna3Prop := by
  simpa only [multiWaveWmmaGemm128ScaleRdna3Prop, multiWaveWmmaGemm128ScaleRdna3HK] using
    mkFastGemm128_complexity_spec "multi_wave_wmma_gemm128_scale_rdna3"
      "mw128_scale_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleEpilogue) 4096
      (fun _ => by simp [mw128ScaleEpilogue, hStmtCost, HardwareCost.zero])
      (fun _ => by simp [mw128ScaleEpilogue, hStmtCost, HardwareCost.seq, HardwareCost.zero, TileReg.acc])

set_option maxHeartbeats 800000 in
def multiWaveWmmaGemm128ScaleRdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel multiWaveWmmaGemm128ScaleRdna3HK emptyAbs
    (by decide) (by decide) (by decide) (by decide)
    multiWaveWmmaGemm128ScaleRdna3Prop multiWaveWmmaGemm128ScaleRdna3_complexity_spec

end OpLean.High
