/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.MultiWaveGemmFastDefs

/-!
# Controlled Hardware Ablation Kernels for `128×128` RDNA3 WMMA GEMM (`OpLean.High.GemmAblationDefs`)

Isolates the three optimizations separating `multi_wave_wmma_gemm128_rdna3` (**Variant A**: `4×2` wave
sub-tiles, unhoisted, 1-deep) from `multi_wave_wmma_gemm128_fast_rdna3` (**Variant D**):
- **Variant B** (`gemm128_ablation_2x4_unhoisted`): switches only the wave sub-tile geometry from `4×2`
  to `2×4` (`acc 0..7` in `v[16..79]`, targeting `≤ 128` VGPRs / 12 waves/SIMD).
- **Variant C** (`gemm128_ablation_2x4_hoisted_1deep`): adds `hoistMatrixAddrs` on top of Variant B
  while keeping the 1-deep loop schedule (`K/16` odd, `kh = (K/16 - 1)/2`).
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High.Examples

/-- 1-deep compute stage on `2×4` wave layout with column-interleaved LDS loads. -/
def mw128Ablation1DeepStageBody (gmemLoadA gmemLoadB gmemStageA gmemStageB
    fragA0 fragB0 fragA1 fragB1
    acc00 acc01 acc02 acc03 acc10 acc11 acc12 acc13 : TileReg)
    (iterBias stageComp stageLoad : Nat) : HStmt :=
  .seq (.loadMatrixTile gmemLoadA 0 0 0 2 iterBias true 256 16 .b128 mw128LayoutAB)
  (.seq (.loadMatrixTile gmemLoadB 1 0 0 2 iterBias false 256 16 .b128 mw128LayoutAB)
  (.seq (.loadFromSmem fragA0 0 stageComp .b128 (.waveRow 1 2 0))
  (.seq (.loadFromSmem fragB0 1 stageComp .b128 (.waveCol 1 4 0))
  (.seq (.loadFromSmem fragA1 0 stageComp .b128 (.waveRow 1 2 1))
  (.seq (.loadFromSmem fragB1 1 stageComp .b128 (.waveCol 1 4 1))
  (.seq (.stageToSmem 0 gmemStageA stageLoad .b128)
  (.seq (.stageToSmem 1 gmemStageB stageLoad .b128)
  (.seq (.tileContract acc00 fragA0 fragB0 acc00 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc10 fragA1 fragB0 acc10 (.wmmaBf16 16 16 16))
  (.seq (.loadFromSmem fragB0 1 stageComp .b128 (.waveCol 1 4 2))
  (.seq (.tileContract acc01 fragA0 fragB1 acc01 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc11 fragA1 fragB1 acc11 (.wmmaBf16 16 16 16))
  (.seq (.loadFromSmem fragB1 1 stageComp .b128 (.waveCol 1 4 3))
  (.seq (.tileContract acc02 fragA0 fragB0 acc02 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc12 fragA1 fragB0 acc12 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc03 fragA0 fragB1 acc03 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc13 fragA1 fragB1 acc13 (.wmmaBf16 16 16 16))
        .syncThreads)))))))))))))))))

def mkGemm128Ablation1DeepHK (name : String) (hoist : Option MatrixAddrHoistSpec) : HKernel where
  name := name
  arch := "gfx1100"
  dimParams := ["MT", "NT", "K", "N", "KH"]
  blockDim := (256, 1, 1)
  minWaves := 12
  tensors :=
    [ { name := "A", dims := [.param "MT", .param "K"], strides := [.param "K", .const 1],
        elemBytes := 2, readOnly := true }
    , { name := "B", dims := [.param "N", .param "K"], strides := [.param "K", .const 1],
        elemBytes := 2, readOnly := true }
    , { name := "C", dims := [.param "MT", .param "N"], strides := [.param "N", .const 1],
        elemBytes := 4, readOnly := false } ]
  u32Params := ["K", "N", "KH"]
  smemTiles := multiWaveSmemTiles128
  hoistMatrixAddrs := hoist
  body :=
    let gmemA0 : TileReg := .vec 0 4
    let gmemB0 : TileReg := .vec 1 4
    let acc00 : TileReg := .acc 0 8
    let acc01 : TileReg := .acc 1 8
    let acc02 : TileReg := .acc 2 8
    let acc03 : TileReg := .acc 3 8
    let acc10 : TileReg := .acc 4 8
    let acc11 : TileReg := .acc 5 8
    let acc12 : TileReg := .acc 6 8
    let acc13 : TileReg := .acc 7 8
    let fragA0 : TileReg := .vec 18 8
    let fragA1 : TileReg := .vec 20 8
    let fragB0 : TileReg := .vec 22 8
    let fragB1 : TileReg := .vec 24 8
    let gmemA1 : TileReg := .vec 26 4
    let gmemB1 : TileReg := .vec 27 4
    .parGrid "mw128_ablation_grid" [.param "MT", .param "NT"] 8 <|
      .seq (.tileZero acc00) <|
      .seq (.tileZero acc01) <|
      .seq (.tileZero acc02) <|
      .seq (.tileZero acc03) <|
      .seq (.tileZero acc10) <|
      .seq (.tileZero acc11) <|
      .seq (.tileZero acc12) <|
      .seq (.tileZero acc13) <|
      .seq (.pipelinedLoop "k" 0 (.param "KH")
        (.seq (.loadMatrixTile gmemA0 0 0 0 0 0 true 256 16 .b128 mw128LayoutAB)
        (.seq (.loadMatrixTile gmemB0 1 0 0 0 0 false 256 16 .b128 mw128LayoutAB)
        (.seq (.stageToSmem 0 gmemA0 0 .b128)
        (.seq (.stageToSmem 1 gmemB0 0 .b128)
          .syncThreads))))
        (mw128Ablation1DeepStageBody gmemA1 gmemB1 gmemA1 gmemB1
          fragA0 fragB0 fragA1 fragB1
          acc00 acc01 acc02 acc03 acc10 acc11 acc12 acc13 1 0 1)
        (mw128Ablation1DeepStageBody gmemA0 gmemB0 gmemA0 gmemB0
          fragA0 fragB0 fragA1 fragB1
          acc00 acc01 acc02 acc03 acc10 acc11 acc12 acc13 2 1 0)
        (mw128FastComputeStage 0 fragA0 fragB0 fragA1 fragB1
          acc00 acc01 acc02 acc03 acc10 acc11 acc12 acc13)) <|
      .seq (.storeMatrixTile acc00 2 1 32 32 .b32 (mw128FastLayoutC 0 0)) <|
      .seq (.storeMatrixTile acc01 2 1 32 32 .b32 (mw128FastLayoutC 0 1)) <|
      .seq (.storeMatrixTile acc02 2 1 32 32 .b32 (mw128FastLayoutC 0 2)) <|
      .seq (.storeMatrixTile acc03 2 1 32 32 .b32 (mw128FastLayoutC 0 3)) <|
      .seq (.storeMatrixTile acc10 2 1 32 32 .b32 (mw128FastLayoutC 1 0)) <|
      .seq (.storeMatrixTile acc11 2 1 32 32 .b32 (mw128FastLayoutC 1 1)) <|
      .seq (.storeMatrixTile acc12 2 1 32 32 .b32 (mw128FastLayoutC 1 2)) <|
      .storeMatrixTile acc13 2 1 32 32 .b32 (mw128FastLayoutC 1 3)

/-- **Ablation Variant B**: `2×4` sub-tiles (12 waves/SIMD), unhoisted, 1-deep prefetch. -/
def gemm128Ablation2x4UnhoistedHK : HKernel :=
  mkGemm128Ablation1DeepHK "gemm128_ablation_2x4_unhoisted" none

/-- **Ablation Variant C**: `2×4` sub-tiles + `hoistMatrixAddrs`, 1-deep prefetch. -/
def gemm128Ablation2x4Hoisted1DeepHK : HKernel :=
  mkGemm128Ablation1DeepHK "gemm128_ablation_2x4_hoisted_1deep"
    (some
      { ctaTileWaves := 8
        ldParamId := 0
        waveRowColShift := 1
        waveRowStride := 2
        waveColMask := 1
        waveColStride := 4 })

theorem gemm128Ablation2x4Unhoisted_wf :
    HKernel.wfForWgMatrixRefinement gemm128Ablation2x4UnhoistedHK 8 = true := by
  decide

theorem gemm128Ablation2x4Hoisted1Deep_wf :
    HKernel.wfForWgMatrixRefinement gemm128Ablation2x4Hoisted1DeepHK 8 = true := by
  decide

set_option maxHeartbeats 800000 in
def gemm128Ablation2x4UnhoistedVerified : VerifiedKernel :=
  compileToVerifiedKernel gemm128Ablation2x4UnhoistedHK emptyAbs
    (by decide) (by decide) (by decide) (by decide) True trivial

set_option maxHeartbeats 800000 in
def gemm128Ablation2x4Hoisted1DeepVerified : VerifiedKernel :=
  compileToVerifiedKernel gemm128Ablation2x4Hoisted1DeepHK emptyAbs
    (by decide) (by decide) (by decide) (by decide) True trivial

end OpLean.High
