/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.VerticalSoundness
public import OpLean.High.MultiWaveGemmDefs

/-!
# Zero-Abstraction-Tax Multi-Wave RDNA3 WMMA GEMM Definitions (`OpLean.High.MultiWaveGemmFastDefs`)

Defines `multiWaveWmmaGemm128FastRdna3HK`, a high-occupancy (`120` VGPRs, `12` waves/SIMD),
2-deep VMEM-prefetched, hoisted-address, interleaved LDS/WMMA `128×128×32` cooperative 8-wave
double-buffered RDNA3 BF16→FP32 WMMA kernel written in high-level `StrongIR`, matching
hand-written assembly throughput while retaining full formal verification.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High.Examples

-- ===========================================================================
-- 1. Hoisted-Address Cooperative 128×128×32 Fast WMMA GEMM Definition
-- ===========================================================================

@[inline] def mw128FastLayoutC (sr sc : Nat) : MatrixTileSpec :=
  { elemBytes := 4
    ctaTileWaves := 8
    waveRowDiv := 2
    waveRowsPerWave := 2
    waveColsPerWave := 4
    subTileRow := sr
    subTileCol := sc }

/-- Stage compute with interleaved LDS loads (2×4 sub-tiles/wave, column-interleaved B loads). -/
def mw128FastComputeStage (stageIdx : Nat)
    (fragA0 fragB0 fragA1 fragB1
     acc00 acc01 acc02 acc03 acc10 acc11 acc12 acc13 : TileReg) : HStmt :=
  .seq (.loadFromSmem fragA0 0 stageIdx .b128 (.waveRow 1 2 0))
  (.seq (.loadFromSmem fragB0 1 stageIdx .b128 (.waveCol 1 4 0))
  (.seq (.loadFromSmem fragA1 0 stageIdx .b128 (.waveRow 1 2 1))
  (.seq (.loadFromSmem fragB1 1 stageIdx .b128 (.waveCol 1 4 1))
  (.seq (.tileContract acc00 fragA0 fragB0 acc00 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc10 fragA1 fragB0 acc10 (.wmmaBf16 16 16 16))
  (.seq (.loadFromSmem fragB0 1 stageIdx .b128 (.waveCol 1 4 2))
  (.seq (.tileContract acc01 fragA0 fragB1 acc01 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc11 fragA1 fragB1 acc11 (.wmmaBf16 16 16 16))
  (.seq (.loadFromSmem fragB1 1 stageIdx .b128 (.waveCol 1 4 3))
  (.seq (.tileContract acc02 fragA0 fragB0 acc02 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc12 fragA1 fragB0 acc12 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc03 fragA0 fragB1 acc03 (.wmmaBf16 16 16 16))
        (.tileContract acc13 fragA1 fragB1 acc13 (.wmmaBf16 16 16 16))))))))))))))

/-- Interleaved compute-and-prefetch stage body: issues next VMEM loads, loads initial A/B fragments,
stages the previously prefetched tile into LDS (hiding VMEM latency under LDS reads), and interleaves
column-2/3 LDS reads between pairs of `v_wmma` instructions. -/
def mw128FastStageBody (gmemLoadA gmemLoadB gmemStageA gmemStageB
    fragA0 fragB0 fragA1 fragB1
    acc00 acc01 acc02 acc03 acc10 acc11 acc12 acc13 : TileReg)
    (iterBias stageComp stageLoad : Nat) : HStmt :=
  .seq (.loadMatrixTile gmemLoadA 0 0 0 2 iterBias true 256 16 .b128 mw128LayoutAB)
  (.seq (.loadMatrixTile gmemLoadB 1 0 0 2 iterBias false 256 16 .b128 mw128LayoutAB)
  (.seq (.loadFromSmem fragA0 0 stageComp .b128 (.waveRow 1 2 0))
  (.seq (.loadFromSmem fragB0 1 stageComp .b128 (.waveCol 1 4 0))
  (.seq (.loadFromSmem fragA1 0 stageComp .b128 (.waveRow 1 2 1))
  (.seq (.loadFromSmem fragB1 1 stageComp .b128 (.waveCol 1 4 1))
  (.seq (.tileContract acc00 fragA0 fragB0 acc00 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc10 fragA1 fragB0 acc10 (.wmmaBf16 16 16 16))
  (.seq (.loadFromSmem fragB0 1 stageComp .b128 (.waveCol 1 4 2))
  (.seq (.tileContract acc01 fragA0 fragB1 acc01 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc11 fragA1 fragB1 acc11 (.wmmaBf16 16 16 16))
  (.seq (.loadFromSmem fragB1 1 stageComp .b128 (.waveCol 1 4 3))
  (.seq (.stageToSmem 0 gmemStageA stageLoad .b128)
  (.seq (.stageToSmem 1 gmemStageB stageLoad .b128)
  (.seq (.tileContract acc02 fragA0 fragB0 acc02 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc12 fragA1 fragB0 acc12 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc03 fragA0 fragB1 acc03 (.wmmaBf16 16 16 16))
  (.seq (.tileContract acc13 fragA1 fragB1 acc13 (.wmmaBf16 16 16 16))
        .syncThreads)))))))))))))))))

/-- Terminal 2×4 HBM store sequence for cooperative `128×128×32` WMMA accumulators. -/
def mkFastGemm128Stores : HStmt :=
  let acc00 : TileReg := .acc 0 8
  let acc01 : TileReg := .acc 1 8
  let acc02 : TileReg := .acc 2 8
  let acc03 : TileReg := .acc 3 8
  let acc10 : TileReg := .acc 4 8
  let acc11 : TileReg := .acc 5 8
  let acc12 : TileReg := .acc 6 8
  let acc13 : TileReg := .acc 7 8
  .seq (.storeMatrixTile acc00 2 1 32 32 .b32 (mw128FastLayoutC 0 0)) <|
  .seq (.storeMatrixTile acc01 2 1 32 32 .b32 (mw128FastLayoutC 0 1)) <|
  .seq (.storeMatrixTile acc02 2 1 32 32 .b32 (mw128FastLayoutC 0 2)) <|
  .seq (.storeMatrixTile acc03 2 1 32 32 .b32 (mw128FastLayoutC 0 3)) <|
  .seq (.storeMatrixTile acc10 2 1 32 32 .b32 (mw128FastLayoutC 1 0)) <|
  .seq (.storeMatrixTile acc11 2 1 32 32 .b32 (mw128FastLayoutC 1 1)) <|
  .seq (.storeMatrixTile acc12 2 1 32 32 .b32 (mw128FastLayoutC 1 2)) <|
       (.storeMatrixTile acc13 2 1 32 32 .b32 (mw128FastLayoutC 1 3))

/-- Parameterized cooperative `128×128×32` 2-deep VMEM-prefetched GEMM + optional post-loop epilogue. -/
def mkFastGemm128Body (gridName : String) (epilogue? : Option HStmt) : HStmt :=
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
  let postLoop : HStmt :=
    match epilogue? with
    | none => mkFastGemm128Stores
    | some ep => .seq ep mkFastGemm128Stores
  .parGrid gridName [.param "MT", .param "NT"] 8 <|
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
      (.seq (.loadMatrixTile gmemA1 0 0 0 0 1 true 256 16 .b128 mw128LayoutAB)
      (.seq (.loadMatrixTile gmemB1 1 0 0 0 1 false 256 16 .b128 mw128LayoutAB)
      (.seq (.stageToSmem 0 gmemA0 0 .b128)
      (.seq (.stageToSmem 1 gmemB0 0 .b128)
        .syncThreads))))))
      (mw128FastStageBody gmemA0 gmemB0 gmemA1 gmemB1
        fragA0 fragB0 fragA1 fragB1
        acc00 acc01 acc02 acc03 acc10 acc11 acc12 acc13 2 0 1)
      (mw128FastStageBody gmemA1 gmemB1 gmemA0 gmemB0
        fragA0 fragB0 fragA1 fragB1
        acc00 acc01 acc02 acc03 acc10 acc11 acc12 acc13 3 1 0)
      (.seq (.loadFromSmem fragA0 0 0 .b128 (.waveRow 1 2 0))
      (.seq (.loadFromSmem fragB0 1 0 .b128 (.waveCol 1 4 0))
      (.seq (.loadFromSmem fragA1 0 0 .b128 (.waveRow 1 2 1))
      (.seq (.loadFromSmem fragB1 1 0 .b128 (.waveCol 1 4 1))
      (.seq (.tileContract acc00 fragA0 fragB0 acc00 (.wmmaBf16 16 16 16))
      (.seq (.tileContract acc10 fragA1 fragB0 acc10 (.wmmaBf16 16 16 16))
      (.seq (.loadFromSmem fragB0 1 0 .b128 (.waveCol 1 4 2))
      (.seq (.tileContract acc01 fragA0 fragB1 acc01 (.wmmaBf16 16 16 16))
      (.seq (.tileContract acc11 fragA1 fragB1 acc11 (.wmmaBf16 16 16 16))
      (.seq (.loadFromSmem fragB1 1 0 .b128 (.waveCol 1 4 3))
      (.seq (.stageToSmem 0 gmemA1 1 .b128)
      (.seq (.stageToSmem 1 gmemB1 1 .b128)
      (.seq (.tileContract acc02 fragA0 fragB0 acc02 (.wmmaBf16 16 16 16))
      (.seq (.tileContract acc12 fragA1 fragB0 acc12 (.wmmaBf16 16 16 16))
      (.seq (.tileContract acc03 fragA0 fragB1 acc03 (.wmmaBf16 16 16 16))
      (.seq (.tileContract acc13 fragA1 fragB1 acc13 (.wmmaBf16 16 16 16))
      (.seq .syncThreads
            (mw128FastComputeStage 1 fragA0 fragB0 fragA1 fragB1
              acc00 acc01 acc02 acc03 acc10 acc11 acc12 acc13)))))))))))))))))))
      postLoop

/-- Parameterized hoisted-address `128×128×32` GEMM + optional epilogue `HKernel` builder. -/
def mkFastGemm128HK (name gridName : String) (extraU32Params : List String)
    (epilogue? : Option HStmt) : HKernel where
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
  u32Params := ["K", "N", "KH"] ++ extraU32Params
  smemTiles := multiWaveSmemTiles128
  hoistMatrixAddrs := some
    { ctaTileWaves := 8
      ldParamId := 0
      waveRowColShift := 1
      waveRowStride := 2
      waveColMask := 1
      waveColStride := 4 }
  body := mkFastGemm128Body gridName epilogue?

/-- Cooperative 8-wave `128×128×32` hoisted-address 2-deep VMEM-prefetched RDNA3 BF16→FP32 WMMA GEMM
(`120` VGPRs, `12` waves/SIMD, `16 KB` XOR-swizzled LDS). Expects `K = 32 * (KH + 1)`. -/
def multiWaveWmmaGemm128FastRdna3HK : HKernel :=
  mkFastGemm128HK "multi_wave_wmma_gemm128_fast_rdna3" "mw128_fast_wmma_gemm_grid" [] none

/-- Generic zero-replay `O(MT·NT·KH)` hardware-cost spec helper for `mkFastGemm128HK` variants. -/
def mkFastGemm128Prop (hk : HKernel) : Prop :=
  IsBigO3
    (fun mt nt kh => (hKernelCost hk (gemmEnv mt nt kh)).flops)
    (fun mt nt kh => mt * nt * kh) ∧
  (hKernelCost hk (gemmEnv 4 4 8)).smemExtraReplays = 0

theorem mkFastGemm128_smemExtraReplays (name gridName : String) (extraU32Params : List String)
    (epilogue? : Option HStmt)
    (hEpRep : ∀ env, (match epilogue? with
      | none => 0
      | some ep => (hStmtCost env multiWaveSmemTiles128 ep).smemExtraReplays) = 0)
    (env : String → Nat) :
    (hKernelCost (mkFastGemm128HK name gridName extraU32Params epilogue?) env).smemExtraReplays = 0 := by
  have hRep0 : (lookupSmemTile multiWaveSmemTiles128 0).bankReplays = 0 := by decide
  have hRep1 : (lookupSmemTile multiWaveSmemTiles128 1).bankReplays = 0 := by decide
  have hEpE := hEpRep env
  cases epilogue? with
  | none =>
      simp only [hKernelCost, mkFastGemm128HK, mkFastGemm128Body, mkFastGemm128Stores,
        mw128FastStageBody, mw128FastComputeStage, hStmtCost, hRep0, hRep1, HardwareCost.parN,
        HardwareCost.seq, HardwareCost.repeatN, HardwareCost.zero, Nat.add_zero, Nat.mul_zero]
      split_ifs <;> rfl
  | some ep =>
      simp only [hKernelCost, mkFastGemm128HK, mkFastGemm128Body, mkFastGemm128Stores,
        mw128FastStageBody, mw128FastComputeStage, hStmtCost, hRep0, hRep1, HardwareCost.parN,
        HardwareCost.seq, HardwareCost.repeatN, HardwareCost.zero, Nat.add_zero, Nat.mul_zero]
      dsimp only at hEpE
      rw [hEpE]
      split_ifs <;> simp

theorem mkFastGemm128_complexity_spec (name gridName : String) (extraU32Params : List String)
    (epilogue? : Option HStmt) (epFlops : Nat)
    (hEpRep : ∀ env, (match epilogue? with
      | none => 0
      | some ep => (hStmtCost env multiWaveSmemTiles128 ep).smemExtraReplays) = 0)
    (hEpFlops : ∀ env, (match epilogue? with
      | none => 0
      | some ep => (hStmtCost env multiWaveSmemTiles128 ep).flops) = epFlops) :
    mkFastGemm128Prop (mkFastGemm128HK name gridName extraU32Params epilogue?) := by
  refine ⟨⟨1048576 + (1048576 + 8 * epFlops), 1, by omega, fun mt nt kh _ _ hkh => ?_⟩,
    mkFastGemm128_smemExtraReplays name gridName extraU32Params epilogue? hEpRep _⟩
  dsimp only
  have hL0 : (lookupSmemTile multiWaveSmemTiles128 0).usesMatrixFragLayout .b128 = true := by decide
  have hL1 : (lookupSmemTile multiWaveSmemTiles128 1).usesMatrixFragLayout .b128 = true := by decide
  have hEpF := hEpFlops (gemmEnv mt nt kh)
  have hFlops : (hKernelCost (mkFastGemm128HK name gridName extraU32Params epilogue?) (gemmEnv mt nt kh)).flops =
      mt * nt * (1048576 * kh + (1048576 + 8 * epFlops)) := by
    cases epilogue? with
    | none =>
        dsimp only at hEpF; subst hEpF
        simp only [hKernelCost, mkFastGemm128HK, mkFastGemm128Body, mkFastGemm128Stores,
          mw128FastStageBody, mw128FastComputeStage, gemmEnv, GDimExpr.eval, gridCtaCount,
          hStmtCost, HardwareCost.parN, HardwareCost.seq, HardwareCost.repeatN, HardwareCost.zero,
          beq_self_eq_true,
          show ("NT" == "MT") = false by decide,
          show ("KH" == "MT") = false by decide,
          show ("KH" == "NT") = false by decide,
          hL0, hL1, ↓reduceIte, Bool.false_eq_true]
        ring
    | some ep =>
        dsimp only at hEpF
        simp only [hKernelCost, mkFastGemm128HK, mkFastGemm128Body, mkFastGemm128Stores,
          mw128FastStageBody, mw128FastComputeStage, gemmEnv, GDimExpr.eval, gridCtaCount,
          hStmtCost, HardwareCost.parN, HardwareCost.seq, HardwareCost.repeatN, HardwareCost.zero,
          beq_self_eq_true,
          show ("NT" == "MT") = false by decide,
          show ("KH" == "MT") = false by decide,
          show ("KH" == "NT") = false by decide,
          hL0, hL1, ↓reduceIte, Bool.false_eq_true, hEpF]
        ring
  rw [hFlops]
  have hBase : 1048576 + 8 * epFlops ≤ (1048576 + 8 * epFlops) * kh :=
    Nat.le_mul_of_pos_right _ (by omega)
  calc
    mt * nt * (1048576 * kh + (1048576 + 8 * epFlops))
        ≤ mt * nt * (1048576 * kh + (1048576 + 8 * epFlops) * kh) :=
      Nat.mul_le_mul_left _ (Nat.add_le_add_left hBase _)
    _ = (1048576 + (1048576 + 8 * epFlops)) * (mt * nt * kh) := by ring

-- ===========================================================================
-- 2. Automated Verification (`VerifiedKernel`), Hopper Safety & Complexity
-- ===========================================================================

theorem multiWaveWmmaGemm128FastRdna3_wf :
    HKernel.wfForWgMatrixRefinement multiWaveWmmaGemm128FastRdna3HK 8 = true := by
  decide

theorem multiWaveWmmaGemm128FastRdna3_hopper_safe :
    OpLean.Sync.HopperCfgSafe (lowerHKernelToHopperCfg multiWaveWmmaGemm128FastRdna3HK) :=
  lowerHKernelToHopper_safe multiWaveWmmaGemm128FastRdna3HK (by decide)

abbrev multiWaveWmmaGemm128FastRdna3Prop : Prop :=
  mkFastGemm128Prop multiWaveWmmaGemm128FastRdna3HK

theorem multiWaveWmmaGemm128FastRdna3_complexity_spec : multiWaveWmmaGemm128FastRdna3Prop :=
  mkFastGemm128_complexity_spec "multi_wave_wmma_gemm128_fast_rdna3"
    "mw128_fast_wmma_gemm_grid" [] none 0 (fun _ => rfl) (fun _ => rfl)

set_option maxHeartbeats 800000 in
def multiWaveWmmaGemm128FastRdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel multiWaveWmmaGemm128FastRdna3HK emptyAbs
    (by decide) (by decide) (by decide) (by decide)
    multiWaveWmmaGemm128FastRdna3Prop multiWaveWmmaGemm128FastRdna3_complexity_spec

end OpLean.High
