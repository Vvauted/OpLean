/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.VerticalSoundness

/-!
# Multi-Wave High-Throughput Double-Buffered RDNA3 WMMA GEMM Definitions (`OpLean.High.MultiWaveGemmDefs`)

Defines the cooperative multi-wave register-blocked double-buffered `gfx1100` kernels authored in
high-level `StrongIR` along with their automated well-formedness, Hopper barrier safety, O(N^3)
complexity + zero-bank-replay cost proofs, and `VerifiedKernel` bundles:

1. **`multiWaveWmmaGemm64Rdna3HK`** (`64×64×16`, 4 waves = 128 threads, `2×2` C sub-tiles/wave,
   `96` VGPRs, `8 KB` double-buffered XOR-swizzled LDS, `4×` HBM reuse).
2. **`multiWaveWmmaGemm128Rdna3HK`** (`128×128×16`, 8 waves = 256 threads, `4×2` C sub-tiles/wave,
   `128` VGPRs, `16 KB` double-buffered XOR-swizzled LDS, `8×` HBM reuse).
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High.Examples

-- ===========================================================================
-- 1. Cooperative Multi-Wave GEMM Definitions (`64×64×16` & `128×128×16`)
-- ===========================================================================

def multiWaveSmemTiles64 : List SmemTileSpec :=
  [ { id := 0, name := "ldsA", rows := 16, cols := 16, elemBytes := 2, stages := 2,
      swizzle := .xorSwizzle 4 4, offsetBytes := 0, waveSlices := 4 }
  , { id := 1, name := "ldsB", rows := 16, cols := 16, elemBytes := 2, stages := 2,
      swizzle := .xorSwizzle 4 4, offsetBytes := 4096, waveSlices := 4 } ]

def multiWaveSmemTiles128 : List SmemTileSpec :=
  [ { id := 0, name := "ldsA", rows := 16, cols := 16, elemBytes := 2, stages := 2,
      swizzle := .xorSwizzle 4 4, offsetBytes := 0, waveSlices := 8 }
  , { id := 1, name := "ldsB", rows := 16, cols := 16, elemBytes := 2, stages := 2,
      swizzle := .xorSwizzle 4 4, offsetBytes := 8192, waveSlices := 8 } ]

@[inline] def mw64LayoutAB : MatrixTileSpec :=
  { ctaTileWaves := 4 }

@[inline] def mw64LayoutC (sr sc : Nat) : MatrixTileSpec :=
  { elemBytes := 4
    ctaTileWaves := 4
    waveRowDiv := 2
    waveRowsPerWave := 2
    waveColsPerWave := 2
    subTileRow := sr
    subTileCol := sc }

@[inline] def mw128LayoutAB : MatrixTileSpec :=
  { ctaTileWaves := 8 }

@[inline] def mw128LayoutC (sr sc : Nat) : MatrixTileSpec :=
  { elemBytes := 4
    ctaTileWaves := 8
    waveRowDiv := 4
    waveRowsPerWave := 4
    waveColsPerWave := 2
    subTileRow := sr
    subTileCol := sc }

def mw64ComputeStage (stageIdx : Nat)
    (fragA0 fragB0 fragA1 fragB1 acc00 acc01 acc10 acc11 : TileReg) : HStmt :=
  .seq (.loadFromSmem fragA0 0 stageIdx .b128 (.waveRow 1 2 0))
  (.seq (.loadFromSmem fragB0 1 stageIdx .b128 (.waveCol 1 2 0))
  (.seq (.loadFromSmem fragA1 0 stageIdx .b128 (.waveRow 1 2 1))
  (.seq (.loadFromSmem fragB1 1 stageIdx .b128 (.waveCol 1 2 1))
  (.seq (.tileContract acc00 fragA0 fragB0 acc00 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc01 fragA0 fragB1 acc01 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc10 fragA1 fragB0 acc10 (.wmmaBf16 16 16 16))
        (.tileContract acc11 fragA1 fragB1 acc11 (.wmmaBf16 16 16 16))))))))

def mw64StageBody (trLoadA trLoadB trStageA trStageB
    fragA0 fragB0 fragA1 fragB1 acc00 acc01 acc10 acc11 : TileReg)
    (iterBias stageComp stageLoad : Nat) : HStmt :=
  .seq (.loadMatrixTile trLoadA 0 0 0 2 iterBias true 256 16 .b128 mw64LayoutAB)
  (.seq (.loadMatrixTile trLoadB 1 0 0 2 iterBias false 256 16 .b128 mw64LayoutAB)
  (.seq (.loadFromSmem fragA0 0 stageComp .b128 (.waveRow 1 2 0))
  (.seq (.loadFromSmem fragB0 1 stageComp .b128 (.waveCol 1 2 0))
  (.seq (.loadFromSmem fragA1 0 stageComp .b128 (.waveRow 1 2 1))
  (.seq (.loadFromSmem fragB1 1 stageComp .b128 (.waveCol 1 2 1))
  (.seq (.stageToSmem 0 trStageA stageLoad .b128)
  (.seq (.stageToSmem 1 trStageB stageLoad .b128)
  (.seq (.tileContract acc00 fragA0 fragB0 acc00 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc01 fragA0 fragB1 acc01 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc10 fragA1 fragB0 acc10 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc11 fragA1 fragB1 acc11 (.wmmaBf16 16 16 16))
        .syncThreads)))))))))))

/-- Cooperative 4-wave `64×64×16` double-buffered XOR-swizzled RDNA3 BF16→FP32 WMMA GEMM. -/
def multiWaveWmmaGemm64Rdna3HK : HKernel where
  name := "multi_wave_wmma_gemm64_rdna3"
  arch := "gfx1100"
  dimParams := ["MT", "NT", "K", "N", "KH"]
  blockDim := (128, 1, 1)
  minWaves := 4
  tensors :=
    [ { name := "A", dims := [.param "MT", .param "K"], strides := [.param "K", .const 1],
        elemBytes := 2, readOnly := true }
    , { name := "B", dims := [.param "N", .param "K"], strides := [.param "K", .const 1],
        elemBytes := 2, readOnly := true }
    , { name := "C", dims := [.param "MT", .param "N"], strides := [.param "N", .const 1],
        elemBytes := 4, readOnly := false } ]
  u32Params := ["K", "N", "KH"]
  smemTiles := multiWaveSmemTiles64
  body :=
    let trA0 : TileReg := .vec 0 4
    let trB0 : TileReg := .vec 1 4
    let trA1 : TileReg := .vec 2 4
    let trB1 : TileReg := .vec 3 4
    let fragA0 : TileReg := .vec 4 8
    let fragB0 : TileReg := .vec 6 8
    let fragA1 : TileReg := .vec 8 8
    let fragB1 : TileReg := .vec 10 8
    let acc00 : TileReg := .acc 6 8
    let acc01 : TileReg := .acc 7 8
    let acc10 : TileReg := .acc 8 8
    let acc11 : TileReg := .acc 9 8
    .parGrid "mw64_wmma_gemm_grid" [.param "MT", .param "NT"] 4 <|
      .seq (.tileZero acc00) <|
      .seq (.tileZero acc01) <|
      .seq (.tileZero acc10) <|
      .seq (.tileZero acc11) <|
      .seq (.pipelinedLoop "k" 0 (.param "KH")
        (.seq (.loadMatrixTile trA0 0 0 0 0 0 true 256 16 .b128 mw64LayoutAB)
        (.seq (.loadMatrixTile trB0 1 0 0 0 0 false 256 16 .b128 mw64LayoutAB)
        (.seq (.stageToSmem 0 trA0 0 .b128)
        (.seq (.stageToSmem 1 trB0 0 .b128)
          .syncThreads))))
        (mw64StageBody trA1 trB1 trA1 trB1 fragA0 fragB0 fragA1 fragB1 acc00 acc01 acc10 acc11 1 0 1)
        (mw64StageBody trA0 trB0 trA0 trB0 fragA0 fragB0 fragA1 fragB1 acc00 acc01 acc10 acc11 2 1 0)
        (mw64ComputeStage 0 fragA0 fragB0 fragA1 fragB1 acc00 acc01 acc10 acc11)) <|
      .seq (.storeMatrixTile acc00 2 1 32 32 .b32 (mw64LayoutC 0 0)) <|
      .seq (.storeMatrixTile acc01 2 1 32 32 .b32 (mw64LayoutC 0 1)) <|
      .seq (.storeMatrixTile acc10 2 1 32 32 .b32 (mw64LayoutC 1 0)) <|
      .storeMatrixTile acc11 2 1 32 32 .b32 (mw64LayoutC 1 1)

def mw128ComputeTail (stageIdx : Nat)
    (fragA0 fragB0 fragA1 fragB1
     acc00 acc01 acc10 acc11 acc20 acc21 acc30 acc31 : TileReg) : HStmt :=
  .seq (.tileContract acc00 fragA0 fragB0 acc00 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc01 fragA0 fragB1 acc01 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc10 fragA1 fragB0 acc10 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc11 fragA1 fragB1 acc11 (.wmmaBf16 16 16 16))
  (.seq (.loadFromSmem fragA0 0 stageIdx .b128 (.waveRow 2 4 2))
  (.seq (.loadFromSmem fragA1 0 stageIdx .b128 (.waveRow 2 4 3))
  (.seq (.tileContract acc20 fragA0 fragB0 acc20 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc21 fragA0 fragB1 acc21 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc30 fragA1 fragB0 acc30 (.wmmaBf16 16 16 16))
        (.tileContract acc31 fragA1 fragB1 acc31 (.wmmaBf16 16 16 16))))))))))

def mw128ComputeStage (stageIdx : Nat)
    (fragA0 fragB0 fragA1 fragB1
     acc00 acc01 acc10 acc11 acc20 acc21 acc30 acc31 : TileReg) : HStmt :=
  .seq (.loadFromSmem fragA0 0 stageIdx .b128 (.waveRow 2 4 0))
  (.seq (.loadFromSmem fragB0 1 stageIdx .b128 (.waveCol 3 2 0))
  (.seq (.loadFromSmem fragA1 0 stageIdx .b128 (.waveRow 2 4 1))
  (.seq (.loadFromSmem fragB1 1 stageIdx .b128 (.waveCol 3 2 1))
        (mw128ComputeTail stageIdx fragA0 fragB0 fragA1 fragB1
          acc00 acc01 acc10 acc11 acc20 acc21 acc30 acc31))))

def mw128StageBody (trLoadA trLoadB trStageA trStageB
    fragA0 fragB0 fragA1 fragB1
    acc00 acc01 acc10 acc11 acc20 acc21 acc30 acc31 : TileReg)
    (iterBias stageComp stageLoad : Nat) : HStmt :=
  .seq (.loadMatrixTile trLoadA 0 0 0 2 iterBias true 256 16 .b128 mw128LayoutAB)
  (.seq (.loadMatrixTile trLoadB 1 0 0 2 iterBias false 256 16 .b128 mw128LayoutAB)
  (.seq (.loadFromSmem fragA0 0 stageComp .b128 (.waveRow 2 4 0))
  (.seq (.loadFromSmem fragB0 1 stageComp .b128 (.waveCol 3 2 0))
  (.seq (.loadFromSmem fragA1 0 stageComp .b128 (.waveRow 2 4 1))
  (.seq (.loadFromSmem fragB1 1 stageComp .b128 (.waveCol 3 2 1))
  (.seq (.stageToSmem 0 trStageA stageLoad .b128)
  (.seq (.stageToSmem 1 trStageB stageLoad .b128)
  (.seq (mw128ComputeTail stageComp fragA0 fragB0 fragA1 fragB1
          acc00 acc01 acc10 acc11 acc20 acc21 acc30 acc31)
        .syncThreads))))))))

/-- Cooperative 8-wave `128×128×16` double-buffered XOR-swizzled RDNA3 BF16→FP32 WMMA GEMM. -/
def multiWaveWmmaGemm128Rdna3HK : HKernel where
  name := "multi_wave_wmma_gemm128_rdna3"
  arch := "gfx1100"
  dimParams := ["MT", "NT", "K", "N", "KH"]
  blockDim := (256, 1, 1)
  minWaves := 8
  tensors :=
    [ { name := "A", dims := [.param "MT", .param "K"], strides := [.param "K", .const 1],
        elemBytes := 2, readOnly := true }
    , { name := "B", dims := [.param "N", .param "K"], strides := [.param "K", .const 1],
        elemBytes := 2, readOnly := true }
    , { name := "C", dims := [.param "MT", .param "N"], strides := [.param "N", .const 1],
        elemBytes := 4, readOnly := false } ]
  u32Params := ["K", "N", "KH"]
  smemTiles := multiWaveSmemTiles128
  body :=
    let trA0 : TileReg := .vec 0 4
    let trB0 : TileReg := .vec 1 4
    let trA1 : TileReg := .vec 2 4
    let trB1 : TileReg := .vec 3 4
    let fragA0 : TileReg := .vec 4 8
    let fragB0 : TileReg := .vec 6 8
    let fragA1 : TileReg := .vec 8 8
    let fragB1 : TileReg := .vec 10 8
    let acc00 : TileReg := .acc 6 8
    let acc01 : TileReg := .acc 7 8
    let acc10 : TileReg := .acc 8 8
    let acc11 : TileReg := .acc 9 8
    let acc20 : TileReg := .acc 10 8
    let acc21 : TileReg := .acc 11 8
    let acc30 : TileReg := .acc 12 8
    let acc31 : TileReg := .acc 13 8
    .parGrid "mw128_wmma_gemm_grid" [.param "MT", .param "NT"] 8 <|
      .seq (.tileZero acc00) <|
      .seq (.tileZero acc01) <|
      .seq (.tileZero acc10) <|
      .seq (.tileZero acc11) <|
      .seq (.tileZero acc20) <|
      .seq (.tileZero acc21) <|
      .seq (.tileZero acc30) <|
      .seq (.tileZero acc31) <|
      .seq (.pipelinedLoop "k" 0 (.param "KH")
        (.seq (.loadMatrixTile trA0 0 0 0 0 0 true 256 16 .b128 mw128LayoutAB)
        (.seq (.loadMatrixTile trB0 1 0 0 0 0 false 256 16 .b128 mw128LayoutAB)
        (.seq (.stageToSmem 0 trA0 0 .b128)
        (.seq (.stageToSmem 1 trB0 0 .b128)
          .syncThreads))))
        (mw128StageBody trA1 trB1 trA1 trB1 fragA0 fragB0 fragA1 fragB1
          acc00 acc01 acc10 acc11 acc20 acc21 acc30 acc31 1 0 1)
        (mw128StageBody trA0 trB0 trA0 trB0 fragA0 fragB0 fragA1 fragB1
          acc00 acc01 acc10 acc11 acc20 acc21 acc30 acc31 2 1 0)
        (mw128ComputeStage 0 fragA0 fragB0 fragA1 fragB1
          acc00 acc01 acc10 acc11 acc20 acc21 acc30 acc31)) <|
      .seq (.storeMatrixTile acc00 2 1 32 32 .b32 (mw128LayoutC 0 0)) <|
      .seq (.storeMatrixTile acc01 2 1 32 32 .b32 (mw128LayoutC 0 1)) <|
      .seq (.storeMatrixTile acc10 2 1 32 32 .b32 (mw128LayoutC 1 0)) <|
      .seq (.storeMatrixTile acc11 2 1 32 32 .b32 (mw128LayoutC 1 1)) <|
      .seq (.storeMatrixTile acc20 2 1 32 32 .b32 (mw128LayoutC 2 0)) <|
      .seq (.storeMatrixTile acc21 2 1 32 32 .b32 (mw128LayoutC 2 1)) <|
      .seq (.storeMatrixTile acc30 2 1 32 32 .b32 (mw128LayoutC 3 0)) <|
      .storeMatrixTile acc31 2 1 32 32 .b32 (mw128LayoutC 3 1)

-- ===========================================================================
-- 2. Automated Verification (`VerifiedKernel`), Hopper Safety & Complexity
-- ===========================================================================

theorem multiWaveWmmaGemm64Rdna3_wf :
    HKernel.wfForWgMatrixRefinement multiWaveWmmaGemm64Rdna3HK 4 = true := by
  decide

theorem multiWaveWmmaGemm128Rdna3_wf :
    HKernel.wfForWgMatrixRefinement multiWaveWmmaGemm128Rdna3HK 8 = true := by
  decide

theorem multiWaveWmmaGemm64Rdna3_hopper_safe :
    OpLean.Sync.HopperCfgSafe (lowerHKernelToHopperCfg multiWaveWmmaGemm64Rdna3HK) :=
  lowerHKernelToHopper_safe multiWaveWmmaGemm64Rdna3HK (by decide)

theorem multiWaveWmmaGemm128Rdna3_hopper_safe :
    OpLean.Sync.HopperCfgSafe (lowerHKernelToHopperCfg multiWaveWmmaGemm128Rdna3HK) :=
  lowerHKernelToHopper_safe multiWaveWmmaGemm128Rdna3HK (by decide)

private lemma mw64_smemExtraReplays (env : String → Nat) :
    (hKernelCost multiWaveWmmaGemm64Rdna3HK env).smemExtraReplays = 0 := by
  have hRep0 : (lookupSmemTile multiWaveSmemTiles64 0).bankReplays = 0 := by decide
  have hRep1 : (lookupSmemTile multiWaveSmemTiles64 1).bankReplays = 0 := by decide
  simp only [hKernelCost, multiWaveWmmaGemm64Rdna3HK, mw64StageBody, mw64ComputeStage,
    hStmtCost, hRep0, hRep1, HardwareCost.parN, HardwareCost.seq, HardwareCost.repeatN,
    HardwareCost.zero, Nat.add_zero, Nat.mul_zero]
  split_ifs <;> rfl

private lemma mw128_smemExtraReplays (env : String → Nat) :
    (hKernelCost multiWaveWmmaGemm128Rdna3HK env).smemExtraReplays = 0 := by
  have hRep0 : (lookupSmemTile multiWaveSmemTiles128 0).bankReplays = 0 := by decide
  have hRep1 : (lookupSmemTile multiWaveSmemTiles128 1).bankReplays = 0 := by decide
  simp only [hKernelCost, multiWaveWmmaGemm128Rdna3HK, mw128StageBody, mw128ComputeStage,
    mw128ComputeTail, hStmtCost, hRep0, hRep1, HardwareCost.parN, HardwareCost.seq,
    HardwareCost.repeatN, HardwareCost.zero, Nat.add_zero, Nat.mul_zero]
  split_ifs <;> rfl

private lemma mw64_flops (mt nt kh : Nat) :
    (hKernelCost multiWaveWmmaGemm64Rdna3HK (gemmEnv mt nt kh)).flops =
      mt * nt * (262144 * kh + 131072) := by
  have hL0 : (lookupSmemTile multiWaveSmemTiles64 0).usesMatrixFragLayout .b128 = true := by decide
  have hL1 : (lookupSmemTile multiWaveSmemTiles64 1).usesMatrixFragLayout .b128 = true := by decide
  have hF0 : (lookupSmemTile multiWaveSmemTiles64 0).loadFragCount .b128 = 2 := by decide
  have hF1 : (lookupSmemTile multiWaveSmemTiles64 1).loadFragCount .b128 = 2 := by decide
  simp only [hKernelCost, multiWaveWmmaGemm64Rdna3HK, mw64StageBody, mw64ComputeStage,
    gemmEnv, GDimExpr.eval, gridCtaCount, hStmtCost, HardwareCost.parN, HardwareCost.seq,
    HardwareCost.repeatN, HardwareCost.zero, beq_self_eq_true,
    show ("NT" == "MT") = false by decide,
    show ("KH" == "MT") = false by decide,
    show ("KH" == "NT") = false by decide,
    hL0, hL1, hF0, hF1, ↓reduceIte, Bool.false_eq_true]
  ring

private lemma mw128_flops (mt nt kh : Nat) :
    (hKernelCost multiWaveWmmaGemm128Rdna3HK (gemmEnv mt nt kh)).flops =
      mt * nt * (1048576 * kh + 524288) := by
  have hL0 : (lookupSmemTile multiWaveSmemTiles128 0).usesMatrixFragLayout .b128 = true := by decide
  have hL1 : (lookupSmemTile multiWaveSmemTiles128 1).usesMatrixFragLayout .b128 = true := by decide
  have hF0 : (lookupSmemTile multiWaveSmemTiles128 0).loadFragCount .b128 = 2 := by decide
  have hF1 : (lookupSmemTile multiWaveSmemTiles128 1).loadFragCount .b128 = 2 := by decide
  simp only [hKernelCost, multiWaveWmmaGemm128Rdna3HK, mw128StageBody, mw128ComputeStage,
    mw128ComputeTail, gemmEnv, GDimExpr.eval, gridCtaCount, hStmtCost, HardwareCost.parN,
    HardwareCost.seq, HardwareCost.repeatN, HardwareCost.zero, beq_self_eq_true,
    show ("NT" == "MT") = false by decide,
    show ("KH" == "MT") = false by decide,
    show ("KH" == "NT") = false by decide,
    hL0, hL1, hF0, hF1, ↓reduceIte, Bool.false_eq_true]
  ring

def multiWaveWmmaGemm64Rdna3Prop : Prop :=
  IsBigO3
    (fun mt nt kh => (hKernelCost multiWaveWmmaGemm64Rdna3HK (gemmEnv mt nt kh)).flops)
    (fun mt nt kh => mt * nt * kh) ∧
  (hKernelCost multiWaveWmmaGemm64Rdna3HK (gemmEnv 4 4 8)).smemExtraReplays = 0

def multiWaveWmmaGemm128Rdna3Prop : Prop :=
  IsBigO3
    (fun mt nt kh => (hKernelCost multiWaveWmmaGemm128Rdna3HK (gemmEnv mt nt kh)).flops)
    (fun mt nt kh => mt * nt * kh) ∧
  (hKernelCost multiWaveWmmaGemm128Rdna3HK (gemmEnv 4 4 8)).smemExtraReplays = 0

theorem multiWaveWmmaGemm64Rdna3_complexity_spec : multiWaveWmmaGemm64Rdna3Prop := by
  refine ⟨⟨393216, 1, by omega, fun mt nt kh hmt hnt hkh => ?_⟩, mw64_smemExtraReplays _⟩
  dsimp only
  rw [mw64_flops mt nt kh]
  have h13 : 131072 ≤ 131072 * kh := Nat.le_mul_of_pos_right 131072 (by omega)
  calc
    mt * nt * (262144 * kh + 131072) ≤ mt * nt * (262144 * kh + 131072 * kh) :=
      Nat.mul_le_mul_left _ (Nat.add_le_add_left h13 _)
    _ = 393216 * (mt * nt * kh) := by ring

theorem multiWaveWmmaGemm128Rdna3_complexity_spec : multiWaveWmmaGemm128Rdna3Prop := by
  refine ⟨⟨1572864, 1, by omega, fun mt nt kh hmt hnt hkh => ?_⟩, mw128_smemExtraReplays _⟩
  dsimp only
  rw [mw128_flops mt nt kh]
  have h52 : 524288 ≤ 524288 * kh := Nat.le_mul_of_pos_right 524288 (by omega)
  calc
    mt * nt * (1048576 * kh + 524288) ≤ mt * nt * (1048576 * kh + 524288 * kh) :=
      Nat.mul_le_mul_left _ (Nat.add_le_add_left h52 _)
    _ = 1572864 * (mt * nt * kh) := by ring

def multiWaveWmmaGemm64Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel multiWaveWmmaGemm64Rdna3HK emptyAbs
    (by decide) (by decide) (by decide) (by decide)
    multiWaveWmmaGemm64Rdna3Prop multiWaveWmmaGemm64Rdna3_complexity_spec

-- The four elaborator `decide`s together use about 190k heartbeats (185k before the `HwTarget`
-- refactor), next to the default limit of 200k.
set_option maxHeartbeats 400000 in
def multiWaveWmmaGemm128Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel multiWaveWmmaGemm128Rdna3HK emptyAbs
    (by decide) (by decide) (by decide) (by decide)
    multiWaveWmmaGemm128Rdna3Prop multiWaveWmmaGemm128Rdna3_complexity_spec

end OpLean.High
