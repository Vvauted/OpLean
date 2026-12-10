/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.IR.TheoremMix
public import OpLean.High.MultiWaveGemmDefs

/-!
# Acceptance test: a genuinely mixed IR kernel (`OpLean.Examples.IR.MixedKernel`)

`mixGemmSqSum` is ONE `HStmt` program (4 waves, `gfx1100`) that interleaves the matrix and the
scalar constructs of the IR in one workgroup, sharing the register file and LDS:

1. matrix: zero four WMMA accumulators, load the BF16 `A` / `B` tiles of the workgroup
   (`loadMatrixTile`) and stage them in LDS (`stageToSmem`, LDS bytes `1024 … 9215`);
2. scalar: load one FP32 word per lane of `X` (`loadTile`), square it (`tileMap fmul`), and sum the
   128 squares over the four waves with the LDS butterfly (`tileReduce`, LDS bytes `0 … 511`);
3. matrix: read the WMMA fragments back from LDS (`loadFromSmem`), four `16×16×16` WMMAs
   (`tileContract`), store the `64×64` FP32 tile of `C = A·Bᵀ` (`storeMatrixTile`);
4. scalar: store the sum (`storeTile` into `Y`).

The phases are separated by `syncThreads`. No dispatch on fragments: the gates (`GatesMix`) are
closed by kernel evaluation, and the end-to-end statement `mixGemmSqSum_sound` (every complete
in-flight run of the emitted binary ends in the HBM computed by `HStmt.run`) is ONE application of
`HKernel.compile_sound_mix`. Race freedom: the phase gate `phaseRaceCheck` (phases 1, 3 by the
matrix analysis, phases 2, 4 by the scalar one).
-/

@[expose] public section

namespace OpLean.Examples.IR

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.Compiler.Language OpLean.Compiler.IR

set_option linter.concreteInstances false

/-- Staging tiles above the butterfly scratch `[0, 512)`. -/
def mixSmemTiles : List SmemTileSpec :=
  [ { id := 0, name := "ldsA", rows := 16, cols := 16, elemBytes := 2, stages := 2,
      «swizzle» := .xorSwizzle 4 4, offsetBytes := 1024, waveSlices := 4 }
  , { id := 1, name := "ldsB", rows := 16, cols := 16, elemBytes := 2, stages := 2,
      «swizzle» := .xorSwizzle 4 4, offsetBytes := 5120, waveSlices := 4 } ]

/-- **The mixed kernel**: WMMA tile + scalar map + multi-wave LDS reduction in one program. -/
def mixGemmSqSumHK : HKernel where
  name := "mix_gemm_sq_sum_rdna3"
  «arch» := "gfx1100"
  dimParams := ["MT", "NT", "K", "N"]
  blockDim := (128, 1, 1)
  minWaves := 4
  tensors :=
    [ { name := "A", dims := [.param "MT", .param "K"], strides := [.param "K", .const 1],
        elemBytes := 2, readOnly := true }
    , { name := "B", dims := [.param "N", .param "K"], strides := [.param "K", .const 1],
        elemBytes := 2, readOnly := true }
    , { name := "C", dims := [.param "MT", .param "N"], strides := [.param "N", .const 1],
        elemBytes := 4, readOnly := false }
    , { name := "X", dims := [.param "MT"], strides := [.const 1], elemBytes := 4,
        readOnly := true }
    , { name := "Y", dims := [.param "MT"], strides := [.const 1], elemBytes := 4,
        readOnly := false } ]
  u32Params := ["K", "N"]
  smemTiles := mixSmemTiles
  «body» :=
    let trA : TileReg := .vec 0 4
    let trB : TileReg := .vec 1 4
    let fragA0 : TileReg := .vec 4 8
    let fragB0 : TileReg := .vec 6 8
    let fragA1 : TileReg := .vec 8 8
    let fragB1 : TileReg := .vec 10 8
    let acc00 : TileReg := .acc 6 8
    let acc01 : TileReg := .acc 7 8
    let acc10 : TileReg := .acc 8 8
    let acc11 : TileReg := .acc 9 8
    let x : TileReg := .vec 30
    let y : TileReg := .vec 31
    .parGrid "mix_grid" [.param "MT", .param "NT"] 4 <|
      -- phase 1 (matrix)
      .seq (.seq (.tileZero acc00) <| .seq (.tileZero acc01) <| .seq (.tileZero acc10) <|
            .seq (.tileZero acc11) <|
            .seq (.loadMatrixTile trA 0 0 0 0 0 true 256 16 .b128 mw64LayoutAB) <|
            .seq (.loadMatrixTile trB 1 0 0 0 0 false 256 16 .b128 mw64LayoutAB) <|
            .seq (.stageToSmem 0 trA 0 .b128) (.stageToSmem 1 trB 0 .b128)) <|
      .seq .syncThreads <|
      -- phase 2 (scalar)
      .seq (.seq (.loadTile x 3 128 1 .b32) <| .seq (.tileMap x .fmul [x, x] 1) <|
            .tileReduce y x .sum 1 7) <|
      .seq .syncThreads <|
      -- phase 3 (matrix)
      .seq (.seq (mw64ComputeStage 0 fragA0 fragB0 fragA1 fragB1 acc00 acc01 acc10 acc11) <|
            .seq (.storeMatrixTile acc00 2 1 32 32 .b32 (mw64LayoutC 0 0)) <|
            .seq (.storeMatrixTile acc01 2 1 32 32 .b32 (mw64LayoutC 0 1)) <|
            .seq (.storeMatrixTile acc10 2 1 32 32 .b32 (mw64LayoutC 1 0)) <|
            .storeMatrixTile acc11 2 1 32 32 .b32 (mw64LayoutC 1 1)) <|
      .seq .syncThreads <|
      -- phase 4 (scalar)
      .storeTile y 4 128 1 .b32

/-! ## The gates, by kernel evaluation -/

set_option maxRecDepth 100000 in
theorem mixGemmSqSum_mixKernelOk : MixKernelOk mixGemmSqSumHK 4 = true := by decide +kernel

set_option maxRecDepth 100000 in
theorem mixGemmSqSum_phaseRace : phaseRaceCheck mixGemmSqSumHK 4 = true := by decide +kernel

set_option maxRecDepth 100000 in
/-- The program lies in NO single fragment of the dispatch theorem (), and the
whole-body class race checks reject it. -/
theorem mixGemmSqSum_not_fragment :
    classify mixGemmSqSumHK 4 = none ∧ mixGemmSqSumHK.laneAsyncCheck 4 = false := by
  decide +kernel

set_option maxRecDepth 100000 in
theorem mixGemmSqSum_defUse :
    progDefUseOk (compileKernel (lowerHKernel mixGemmSqSumHK)) = true := by decide +kernel

set_option maxRecDepth 100000 in
theorem mixGemmSqSum_inflightCheck : (lowerHKernel mixGemmSqSumHK).inflightCheck 4 32 = true := by
  decide +kernel

/-- **The decidable gates of the compositional theorem.** -/
theorem mixGemmSqSum_gates : GatesMix mixGemmSqSumHK 4 :=
  ⟨mixGemmSqSum_mixKernelOk, mixGemmSqSum_defUse,
    Or.inr (Or.inr ⟨mixGemmSqSum_phaseRace, mixGemmSqSum_inflightCheck⟩)⟩

/-- The verified binary (sync, layout, ABI, realizability, emission certificates by evaluation). -/
def mixGemmSqSumVerified : VerifiedKernel :=
  compileToVerifiedKernel mixGemmSqSumHK emptyAbs
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) True trivial

theorem mixGemmSqSum_compile : mixGemmSqSumVerified.kernel = lowerHKernel mixGemmSqSumHK := rfl

section Sound

variable [OpLean.Lang.HwFp]

/-- **End-to-end theorem of the mixed kernel, from the ONE compositional theorem**: for every launch
meeting  and every  hardware launch state, every complete in-flight run
of the emitted binary ends with the HBM computed by the reference interpreter ; a run
exists; no deadlock; ELF certificate. -/
theorem mixGemmSqSum_sound (noteBytes : ByteArray) (L : KLaunch)
    (hL : LaunchOkMix mixGemmSqSumHK 4 L) (stLaunch : BvWorkgroupState 4 32)
    (hLaunch : AbiLaunchAgree mixGemmSqSumVerified.emitted.userSgprPad
      mixGemmSqSumVerified.compiled.abi L.hbm L.kernarg
      (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch) :
    InflightSound 4 mixGemmSqSumVerified noteBytes stLaunch (Spec mixGemmSqSumHK 4 L) :=
  HKernel.compile_sound_mix mixGemmSqSumHK 2 mixGemmSqSumVerified noteBytes mixGemmSqSum_compile
    mixGemmSqSum_gates L hL stLaunch hLaunch

end Sound

end OpLean.Examples.IR
