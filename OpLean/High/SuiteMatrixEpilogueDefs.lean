/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.MultiWaveGemmFastDefs

/-!
# StrongIR Verified Kernel Suite B: Hoisted `128×128×32` GEMM Epilogues (`OpLean.High.SuiteMatrixEpilogueDefs`)

Defines 7 additional cooperative 8-wave `128×128×32` hoisted-address 2-deep VMEM-prefetched BF16→FP32
WMMA GEMM epilogue kernels via `mkFastGemm128HK` (totaling 8 matrix epilogue kernels in Suite B alongside
`multiWaveWmmaGemm128ScaleRdna3HK`), all sharing zero-primitive compilation and `O(MT·NT·KH)` / 0-replay proofs:
1. `BiasAdd`: `C = dot(A, BT) + beta`
2. `ScaleRelu`: `C = max(dot(A, BT) * alpha, 0)`
3. `Affine`: `C = dot(A, BT) * alpha + beta`
4. `AffineRelu`: `C = max(dot(A, BT) * alpha + beta, 0)`
5. `Exp2`: `C = exp2(dot(A, BT))`
6. `Square`: `C = dot(A, BT)^2`
7. `ClampLow`: `C = max(dot(A, BT), lo)`
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang OpLean.AMDGPU OpLean.High.Examples

@[inline] def mkFastAcc8Defs (stepFn : TileReg → HStmt) : HStmt :=
  .seq (stepFn (.acc 0 8)) <|
  .seq (stepFn (.acc 1 8)) <|
  .seq (stepFn (.acc 2 8)) <|
  .seq (stepFn (.acc 3 8)) <|
  .seq (stepFn (.acc 4 8)) <|
  .seq (stepFn (.acc 5 8)) <|
  .seq (stepFn (.acc 6 8)) (stepFn (.acc 7 8))

def mw128BiasAddEpilogue : HStmt :=
  let b : TileReg := .vec 0 8
  .seq (.tileMapElem b .mov (.u32Param 3) (.reg b) 0)
    (mkFastAcc8Defs (fun acc => .tileMapElem acc .fadd (.reg acc) (.reg b) 1))

def mw128ScaleReluEpilogue : HStmt :=
  let a : TileReg := .vec 0 8
  let z : TileReg := .vec 18 8
  .seq (.tileMapElem a .mov (.u32Param 3) (.reg a) 0) <|
  .seq (.tileZero z) <|
  .seq (mkFastAcc8Defs (fun acc => .tileMapElem acc .fmul (.reg acc) (.reg a) 1))
       (mkFastAcc8Defs (fun acc => .tileMapElem acc .fmax (.reg acc) (.reg z) 1))

def mw128AffineEpilogue : HStmt :=
  let a : TileReg := .vec 0 8
  let b : TileReg := .vec 18 8
  .seq (.tileMapElem a .mov (.u32Param 3) (.reg a) 0) <|
  .seq (.tileMapElem b .mov (.u32Param 4) (.reg b) 0) <|
  .seq (mkFastAcc8Defs (fun acc => .tileMapElem acc .fmul (.reg acc) (.reg a) 1))
       (mkFastAcc8Defs (fun acc => .tileMapElem acc .fadd (.reg acc) (.reg b) 1))

def mw128AffineReluEpilogue : HStmt :=
  let a : TileReg := .vec 0 8
  let b : TileReg := .vec 18 8
  let z : TileReg := .vec 20 8
  .seq (.tileMapElem a .mov (.u32Param 3) (.reg a) 0) <|
  .seq (.tileMapElem b .mov (.u32Param 4) (.reg b) 0) <|
  .seq (.tileZero z) <|
  .seq (mkFastAcc8Defs (fun acc => .tileMapElem acc .fmul (.reg acc) (.reg a) 1)) <|
  .seq (mkFastAcc8Defs (fun acc => .tileMapElem acc .fadd (.reg acc) (.reg b) 1))
       (mkFastAcc8Defs (fun acc => .tileMapElem acc .fmax (.reg acc) (.reg z) 1))

def mw128Exp2Epilogue : HStmt :=
  mkFastAcc8Defs (fun acc => .tileMapElem acc .exp (.reg acc) (.reg acc) 1)

def mw128SquareEpilogue : HStmt :=
  mkFastAcc8Defs (fun acc => .tileMapElem acc .fmul (.reg acc) (.reg acc) 1)

def mw128ClampLowEpilogue : HStmt :=
  let lo : TileReg := .vec 0 8
  .seq (.tileMapElem lo .mov (.u32Param 3) (.reg lo) 0)
    (mkFastAcc8Defs (fun acc => .tileMapElem acc .fmax (.reg acc) (.reg lo) 1))

def multiWaveWmmaGemm128BiasAddRdna3HK : HKernel :=
  mkFastGemm128HK "multi_wave_wmma_gemm128_bias_add_rdna3" "mw128_bias_add_wmma_gemm_grid" ["BETA"] (some mw128BiasAddEpilogue)

theorem multiWaveWmmaGemm128BiasAddRdna3_wf : HKernel.wfForWgMatrixRefinement multiWaveWmmaGemm128BiasAddRdna3HK 8 = true := by decide

theorem multiWaveWmmaGemm128BiasAddRdna3_hopper_safe : OpLean.Sync.HopperCfgSafe (lowerHKernelToHopperCfg multiWaveWmmaGemm128BiasAddRdna3HK) :=
  lowerHKernelToHopper_safe multiWaveWmmaGemm128BiasAddRdna3HK (by decide)

abbrev multiWaveWmmaGemm128BiasAddRdna3Prop : Prop := mkFastGemm128Prop multiWaveWmmaGemm128BiasAddRdna3HK

theorem multiWaveWmmaGemm128BiasAddRdna3_complexity_spec : multiWaveWmmaGemm128BiasAddRdna3Prop := by
  simpa only [multiWaveWmmaGemm128BiasAddRdna3Prop, multiWaveWmmaGemm128BiasAddRdna3HK] using
    mkFastGemm128_complexity_spec "multi_wave_wmma_gemm128_bias_add_rdna3" "mw128_bias_add_wmma_gemm_grid" ["BETA"] (some mw128BiasAddEpilogue) 4096
      (fun _ => by simp [mw128BiasAddEpilogue, mkFastAcc8Defs, hStmtCost, HardwareCost.zero])
      (fun _ => by simp [mw128BiasAddEpilogue, mkFastAcc8Defs, hStmtCost, HardwareCost.seq, HardwareCost.zero, TileReg.acc])

set_option maxHeartbeats 800000 in
def multiWaveWmmaGemm128BiasAddRdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel multiWaveWmmaGemm128BiasAddRdna3HK emptyAbs (by decide) (by decide) (by decide) (by decide)
    multiWaveWmmaGemm128BiasAddRdna3Prop multiWaveWmmaGemm128BiasAddRdna3_complexity_spec

def multiWaveWmmaGemm128ScaleReluRdna3HK : HKernel :=
  mkFastGemm128HK "multi_wave_wmma_gemm128_scale_relu_rdna3" "mw128_scale_relu_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleReluEpilogue)

theorem multiWaveWmmaGemm128ScaleReluRdna3_wf : HKernel.wfForWgMatrixRefinement multiWaveWmmaGemm128ScaleReluRdna3HK 8 = true := by decide

theorem multiWaveWmmaGemm128ScaleReluRdna3_hopper_safe : OpLean.Sync.HopperCfgSafe (lowerHKernelToHopperCfg multiWaveWmmaGemm128ScaleReluRdna3HK) :=
  lowerHKernelToHopper_safe multiWaveWmmaGemm128ScaleReluRdna3HK (by decide)

abbrev multiWaveWmmaGemm128ScaleReluRdna3Prop : Prop := mkFastGemm128Prop multiWaveWmmaGemm128ScaleReluRdna3HK

theorem multiWaveWmmaGemm128ScaleReluRdna3_complexity_spec : multiWaveWmmaGemm128ScaleReluRdna3Prop := by
  simpa only [multiWaveWmmaGemm128ScaleReluRdna3Prop, multiWaveWmmaGemm128ScaleReluRdna3HK] using
    mkFastGemm128_complexity_spec "multi_wave_wmma_gemm128_scale_relu_rdna3" "mw128_scale_relu_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleReluEpilogue) 8192
      (fun _ => by simp [mw128ScaleReluEpilogue, mkFastAcc8Defs, hStmtCost, HardwareCost.zero])
      (fun _ => by simp [mw128ScaleReluEpilogue, mkFastAcc8Defs, hStmtCost, HardwareCost.seq, HardwareCost.zero, TileReg.acc])

set_option maxHeartbeats 800000 in
def multiWaveWmmaGemm128ScaleReluRdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel multiWaveWmmaGemm128ScaleReluRdna3HK emptyAbs (by decide) (by decide) (by decide) (by decide)
    multiWaveWmmaGemm128ScaleReluRdna3Prop multiWaveWmmaGemm128ScaleReluRdna3_complexity_spec

def multiWaveWmmaGemm128AffineRdna3HK : HKernel :=
  mkFastGemm128HK "multi_wave_wmma_gemm128_affine_rdna3" "mw128_affine_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineEpilogue)

theorem multiWaveWmmaGemm128AffineRdna3_wf : HKernel.wfForWgMatrixRefinement multiWaveWmmaGemm128AffineRdna3HK 8 = true := by decide

theorem multiWaveWmmaGemm128AffineRdna3_hopper_safe : OpLean.Sync.HopperCfgSafe (lowerHKernelToHopperCfg multiWaveWmmaGemm128AffineRdna3HK) :=
  lowerHKernelToHopper_safe multiWaveWmmaGemm128AffineRdna3HK (by decide)

abbrev multiWaveWmmaGemm128AffineRdna3Prop : Prop := mkFastGemm128Prop multiWaveWmmaGemm128AffineRdna3HK

theorem multiWaveWmmaGemm128AffineRdna3_complexity_spec : multiWaveWmmaGemm128AffineRdna3Prop := by
  simpa only [multiWaveWmmaGemm128AffineRdna3Prop, multiWaveWmmaGemm128AffineRdna3HK] using
    mkFastGemm128_complexity_spec "multi_wave_wmma_gemm128_affine_rdna3" "mw128_affine_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineEpilogue) 8192
      (fun _ => by simp [mw128AffineEpilogue, mkFastAcc8Defs, hStmtCost, HardwareCost.zero])
      (fun _ => by simp [mw128AffineEpilogue, mkFastAcc8Defs, hStmtCost, HardwareCost.seq, HardwareCost.zero, TileReg.acc])

set_option maxHeartbeats 800000 in
def multiWaveWmmaGemm128AffineRdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel multiWaveWmmaGemm128AffineRdna3HK emptyAbs (by decide) (by decide) (by decide) (by decide)
    multiWaveWmmaGemm128AffineRdna3Prop multiWaveWmmaGemm128AffineRdna3_complexity_spec

def multiWaveWmmaGemm128AffineReluRdna3HK : HKernel :=
  mkFastGemm128HK "multi_wave_wmma_gemm128_affine_relu_rdna3" "mw128_affine_relu_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineReluEpilogue)

theorem multiWaveWmmaGemm128AffineReluRdna3_wf : HKernel.wfForWgMatrixRefinement multiWaveWmmaGemm128AffineReluRdna3HK 8 = true := by decide

theorem multiWaveWmmaGemm128AffineReluRdna3_hopper_safe : OpLean.Sync.HopperCfgSafe (lowerHKernelToHopperCfg multiWaveWmmaGemm128AffineReluRdna3HK) :=
  lowerHKernelToHopper_safe multiWaveWmmaGemm128AffineReluRdna3HK (by decide)

abbrev multiWaveWmmaGemm128AffineReluRdna3Prop : Prop := mkFastGemm128Prop multiWaveWmmaGemm128AffineReluRdna3HK

theorem multiWaveWmmaGemm128AffineReluRdna3_complexity_spec : multiWaveWmmaGemm128AffineReluRdna3Prop := by
  simpa only [multiWaveWmmaGemm128AffineReluRdna3Prop, multiWaveWmmaGemm128AffineReluRdna3HK] using
    mkFastGemm128_complexity_spec "multi_wave_wmma_gemm128_affine_relu_rdna3" "mw128_affine_relu_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineReluEpilogue) 12288
      (fun _ => by simp [mw128AffineReluEpilogue, mkFastAcc8Defs, hStmtCost, HardwareCost.zero])
      (fun _ => by simp [mw128AffineReluEpilogue, mkFastAcc8Defs, hStmtCost, HardwareCost.seq, HardwareCost.zero, TileReg.acc])

set_option maxHeartbeats 800000 in
def multiWaveWmmaGemm128AffineReluRdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel multiWaveWmmaGemm128AffineReluRdna3HK emptyAbs (by decide) (by decide) (by decide) (by decide)
    multiWaveWmmaGemm128AffineReluRdna3Prop multiWaveWmmaGemm128AffineReluRdna3_complexity_spec

def multiWaveWmmaGemm128Exp2Rdna3HK : HKernel :=
  mkFastGemm128HK "multi_wave_wmma_gemm128_exp2_rdna3" "mw128_exp2_wmma_gemm_grid" [] (some mw128Exp2Epilogue)

theorem multiWaveWmmaGemm128Exp2Rdna3_wf : HKernel.wfForWgMatrixRefinement multiWaveWmmaGemm128Exp2Rdna3HK 8 = true := by decide

theorem multiWaveWmmaGemm128Exp2Rdna3_hopper_safe : OpLean.Sync.HopperCfgSafe (lowerHKernelToHopperCfg multiWaveWmmaGemm128Exp2Rdna3HK) :=
  lowerHKernelToHopper_safe multiWaveWmmaGemm128Exp2Rdna3HK (by decide)

abbrev multiWaveWmmaGemm128Exp2Rdna3Prop : Prop := mkFastGemm128Prop multiWaveWmmaGemm128Exp2Rdna3HK

theorem multiWaveWmmaGemm128Exp2Rdna3_complexity_spec : multiWaveWmmaGemm128Exp2Rdna3Prop := by
  simpa only [multiWaveWmmaGemm128Exp2Rdna3Prop, multiWaveWmmaGemm128Exp2Rdna3HK] using
    mkFastGemm128_complexity_spec "multi_wave_wmma_gemm128_exp2_rdna3" "mw128_exp2_wmma_gemm_grid" [] (some mw128Exp2Epilogue) 4096
      (fun _ => by simp [mw128Exp2Epilogue, mkFastAcc8Defs, hStmtCost, HardwareCost.zero])
      (fun _ => by simp [mw128Exp2Epilogue, mkFastAcc8Defs, hStmtCost, HardwareCost.seq, HardwareCost.zero, TileReg.acc])

set_option maxHeartbeats 800000 in
def multiWaveWmmaGemm128Exp2Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel multiWaveWmmaGemm128Exp2Rdna3HK emptyAbs (by decide) (by decide) (by decide) (by decide)
    multiWaveWmmaGemm128Exp2Rdna3Prop multiWaveWmmaGemm128Exp2Rdna3_complexity_spec

def multiWaveWmmaGemm128SquareRdna3HK : HKernel :=
  mkFastGemm128HK "multi_wave_wmma_gemm128_square_rdna3" "mw128_square_wmma_gemm_grid" [] (some mw128SquareEpilogue)

theorem multiWaveWmmaGemm128SquareRdna3_wf : HKernel.wfForWgMatrixRefinement multiWaveWmmaGemm128SquareRdna3HK 8 = true := by decide

theorem multiWaveWmmaGemm128SquareRdna3_hopper_safe : OpLean.Sync.HopperCfgSafe (lowerHKernelToHopperCfg multiWaveWmmaGemm128SquareRdna3HK) :=
  lowerHKernelToHopper_safe multiWaveWmmaGemm128SquareRdna3HK (by decide)

abbrev multiWaveWmmaGemm128SquareRdna3Prop : Prop := mkFastGemm128Prop multiWaveWmmaGemm128SquareRdna3HK

theorem multiWaveWmmaGemm128SquareRdna3_complexity_spec : multiWaveWmmaGemm128SquareRdna3Prop := by
  simpa only [multiWaveWmmaGemm128SquareRdna3Prop, multiWaveWmmaGemm128SquareRdna3HK] using
    mkFastGemm128_complexity_spec "multi_wave_wmma_gemm128_square_rdna3" "mw128_square_wmma_gemm_grid" [] (some mw128SquareEpilogue) 4096
      (fun _ => by simp [mw128SquareEpilogue, mkFastAcc8Defs, hStmtCost, HardwareCost.zero])
      (fun _ => by simp [mw128SquareEpilogue, mkFastAcc8Defs, hStmtCost, HardwareCost.seq, HardwareCost.zero, TileReg.acc])

set_option maxHeartbeats 800000 in
def multiWaveWmmaGemm128SquareRdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel multiWaveWmmaGemm128SquareRdna3HK emptyAbs (by decide) (by decide) (by decide) (by decide)
    multiWaveWmmaGemm128SquareRdna3Prop multiWaveWmmaGemm128SquareRdna3_complexity_spec

def multiWaveWmmaGemm128ClampLowRdna3HK : HKernel :=
  mkFastGemm128HK "multi_wave_wmma_gemm128_clamp_low_rdna3" "mw128_clamp_low_wmma_gemm_grid" ["LO"] (some mw128ClampLowEpilogue)

theorem multiWaveWmmaGemm128ClampLowRdna3_wf : HKernel.wfForWgMatrixRefinement multiWaveWmmaGemm128ClampLowRdna3HK 8 = true := by decide

theorem multiWaveWmmaGemm128ClampLowRdna3_hopper_safe : OpLean.Sync.HopperCfgSafe (lowerHKernelToHopperCfg multiWaveWmmaGemm128ClampLowRdna3HK) :=
  lowerHKernelToHopper_safe multiWaveWmmaGemm128ClampLowRdna3HK (by decide)

abbrev multiWaveWmmaGemm128ClampLowRdna3Prop : Prop := mkFastGemm128Prop multiWaveWmmaGemm128ClampLowRdna3HK

theorem multiWaveWmmaGemm128ClampLowRdna3_complexity_spec : multiWaveWmmaGemm128ClampLowRdna3Prop := by
  simpa only [multiWaveWmmaGemm128ClampLowRdna3Prop, multiWaveWmmaGemm128ClampLowRdna3HK] using
    mkFastGemm128_complexity_spec "multi_wave_wmma_gemm128_clamp_low_rdna3" "mw128_clamp_low_wmma_gemm_grid" ["LO"] (some mw128ClampLowEpilogue) 4096
      (fun _ => by simp [mw128ClampLowEpilogue, mkFastAcc8Defs, hStmtCost, HardwareCost.zero])
      (fun _ => by simp [mw128ClampLowEpilogue, mkFastAcc8Defs, hStmtCost, HardwareCost.seq, HardwareCost.zero, TileReg.acc])

set_option maxHeartbeats 800000 in
def multiWaveWmmaGemm128ClampLowRdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel multiWaveWmmaGemm128ClampLowRdna3HK emptyAbs (by decide) (by decide) (by decide) (by decide)
    multiWaveWmmaGemm128ClampLowRdna3Prop multiWaveWmmaGemm128ClampLowRdna3_complexity_spec

end OpLean.High
