/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.SuiteAuto

/-!
# StrongIR Verified Kernel Suite A: Multi-Stage Reductions & Normalizations (`OpLean.High.SuiteNormReduce`)

Eight genuinely independent 1/2/4/8-wave reduction and normalization kernels exercising full
multi-stage FP32 butterfly reductions (`tileReduce .sum`, 5–8 stages across 32–256 threads) fused
with `tileMap` (`exp`, `frcp`, `fsub`, `fmul`, `fadd`), including dual-reduction `LayerNorm`:
1. `expSumNorm32Fp32Rdna3` (1 wave = 32 threads, 5-stage softmax normalization)
2. `expSumNorm64Wg2Fp32Rdna3` (2 waves = 64 threads, 6-stage LDS softmax normalization)
3. `expSumNorm128Wg4Fp32Rdna3` (4 waves = 128 threads, 7-stage LDS softmax normalization)
4. `rmsVarNorm64Wg2Fp32Rdna3` (2 waves = 64 threads, 6-stage LDS RMS variance normalization)
5. `rmsVarNorm128Wg4Fp32Rdna3` (4 waves = 128 threads, 7-stage LDS weighted RMS variance normalization)
6. `layerNormCore64Wg2Fp32Rdna3` (2 waves = 64 threads, dual 6-stage LDS mean + variance normalization)
7. `residualRmsVarNorm64Wg2Fp32Rdna3` (2 waves = 64 threads, residual + 6-stage weighted RMS norm)
8. `l2EnergyNorm256Wg8Fp32Rdna3` (8 waves = 256 threads, 8-stage LDS L2 energy normalization)
-/

@[expose] public section

namespace OpLean.High.Suite

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High

variable [OpLean.Lang.HwFp]

-- ---------------------------------------------------------------------------
-- 1. expSumNorm32Fp32Rdna3 (1 wave = 32 lanes, 5-stage .sum)
-- ---------------------------------------------------------------------------
def expSumNorm32Fp32Rdna3HK : HKernel where
  name := "exp_sum_norm32_fp32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors := mkTensors2
  u32Params := ["n"]
  smemTiles := []
  minWaves := 1
  blockDim := (32, 1, 1)
  body :=
    .parGrid "cta" [.param "N"] 1 <|
      .seq (.loadTile (.vec 0) 0 32 1 .b32) <|
      .seq (.loadTile (.vec 1) 1 32 1 .b32) <|
      .seq (.tileMap (.vec 2) .fsub [.vec 0, .vec 1] 1) <|
      .seq (.tileMap (.vec 3) .exp [.vec 2] 1) <|
      .seq (.tileReduce (.vec 4) (.vec 3) .sum 1 5) <|
      .seq (.tileMap (.vec 5) .frcp [.vec 4] 1) <|
      .seq (.tileMap (.vec 6) .fmul [.vec 3, .vec 5] 1) <|
           (.storeTile (.vec 6) 2 32 1 .b32)

omit [OpLean.Lang.HwFp] in
theorem expSumNorm32Fp32Rdna3_wf : expSumNorm32Fp32Rdna3HK.wfForRefinement 1 32 = true := by decide

def expSumNorm32Fp32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost expSumNorm32Fp32Rdna3HK (fun _ => m)).hbmTotalElems) (fun m => m)

omit [OpLean.Lang.HwFp] in
theorem expSumNorm32Fp32Rdna3_complexity_spec : expSumNorm32Fp32Rdna3Prop := by
  refine ⟨128, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, expSumNorm32Fp32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.zero]
  omega

def expSumNorm32Fp32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel expSumNorm32Fp32Rdna3HK emptyAbs
    (by decide) (by decide) (by decide) (by decide)
    expSumNorm32Fp32Rdna3Prop expSumNorm32Fp32Rdna3_complexity_spec

theorem expSumNorm32Fp32Rdna3_bv_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches expSumNorm32Fp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 32 + 32) < 2 ^ 32) :
    ∃ stF : BvWaveState 32,
      BvCfgExec expSumNorm32Fp32Rdna3Verified.compiled
        (abiInitBvWaveState 32 expSumNorm32Fp32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∀ l : Fin 32,
        let eVal := fun j =>
          evalHMapWord .exp (f32Sub (hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 j))
                                    (hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 j))) 0#32 0#32
        stF.hbm (hElemAddr64 (ptrs 2) wgX 32 0 l.val) =
          f32Mul (eVal l.val) (evalHMapWord .frcp (butterflyTree .sum eVal 5 l.val) 0#32 0#32) := by
  let eVal : Nat → BitVec 32 := fun j =>
    evalHMapWord .exp (f32Sub (hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 j))
                              (hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 j))) 0#32 0#32
  let Q : HWaveState 32 → Prop := fun hst =>
    ∀ l : Fin 32,
      hst.hbm (hElemAddr64 (ptrs 2) wgX 32 0 l.val) =
        f32Mul (eVal l.val) (evalHMapWord .frcp (butterflyTree .sum eVal 5 l.val) 0#32 0#32)
  have hExec : HExecWP expSumNorm32Fp32Rdna3HK 0 expSumNorm32Fp32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ => 0#32 } Q := by
    dsimp only [expSumNorm32Fp32Rdna3HK]; h_wp; intro l
    dsimp only [HKernel.ctaThreads] at *
    have hInj := @suiteElemAddr64_inj 32 (ptrs 2) wgX 32 0 hBound
    refine (bvWriteLanes_eq_of_inj _ _ _ hInj l).trans ?_
    simp only [TileReg.vec, suiteSetReg_same, suiteSetReg_ne (by decide : (3 : Nat) ≠ 5),
      suiteSetReg_ne (by decide : (3 : Nat) ≠ 4), suiteSetReg_ne (by decide : (0 : Nat) ≠ 1),
      evalHMapWord, lowerMapOp, bvEvalValuOp, List.getElem?_cons_zero, List.getElem?_cons_succ,
      Option.getD_some, show max 1 5 = 5 by decide, show max 1 (32 * 1 * 1) = 32 from rfl]
    rw [suiteButterflyTree_congr_lt .sum _ eVal 5 (fun j hj => by
      have hj32 : j < 32 := by omega
      simp only [hj32, ↓reduceDIte, evalHMapWord, lowerMapOp, bvEvalValuOp, eVal]) 5 (le_refl 5) l.val (by omega)]
    simp only [evalHMapWord, lowerMapOp, bvEvalValuOp, eVal]
  obtain ⟨stF, hBv, _, hmHbm, _, _, hQ⟩ :=
    lowerHKernel_refines_bvCfgExec_wp expSumNorm32Fp32Rdna3HK expSumNorm32Fp32Rdna3Verified rfl
      expSumNorm32Fp32Rdna3_wf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hBv, fun l => by simpa [hmHbm, Q, eVal] using hQ l⟩

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
theorem expSumNorm32Fp32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized expSumNorm32Fp32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt expSumNorm32Fp32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)

-- ---------------------------------------------------------------------------
-- 2. expSumNorm64Wg2Fp32Rdna3 (2 waves = 64 threads, 6-stage LDS .sum)
-- ---------------------------------------------------------------------------
def expSumNorm64Wg2Fp32Rdna3HK : HKernel where
  name := "exp_sum_norm64_wg2_fp32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors := mkTensors2
  u32Params := ["n"]
  smemTiles := []
  minWaves := 2
  blockDim := (64, 1, 1)
  body :=
    .parGrid "cta" [.param "N"] 2 <|
      .seq (.loadTile (.vec 0) 0 64 1 .b32) <|
      .seq (.loadTile (.vec 1) 1 64 1 .b32) <|
      .seq (.tileMap (.vec 2) .fsub [.vec 0, .vec 1] 1) <|
      .seq (.tileMap (.vec 3) .exp [.vec 2] 1) <|
      .seq (.tileReduce (.vec 4) (.vec 3) .sum 1 6) <|
      .seq (.tileMap (.vec 5) .frcp [.vec 4] 1) <|
      .seq (.tileMap (.vec 6) .fmul [.vec 3, .vec 5] 1) <|
           (.storeTile (.vec 6) 2 64 1 .b32)

omit [OpLean.Lang.HwFp] in
theorem expSumNorm64Wg2Fp32Rdna3_wf : expSumNorm64Wg2Fp32Rdna3HK.wfForRefinement 2 32 = true := by decide

def expSumNorm64Wg2Fp32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost expSumNorm64Wg2Fp32Rdna3HK (fun _ => m)).hbmTotalElems) (fun m => m)

omit [OpLean.Lang.HwFp] in
theorem expSumNorm64Wg2Fp32Rdna3_complexity_spec : expSumNorm64Wg2Fp32Rdna3Prop := by
  refine ⟨512, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, expSumNorm64Wg2Fp32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.zero]
  omega

def expSumNorm64Wg2Fp32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel expSumNorm64Wg2Fp32Rdna3HK emptyAbs
    (by decide) (by decide) (by decide) (by decide)
    expSumNorm64Wg2Fp32Rdna3Prop expSumNorm64Wg2Fp32Rdna3_complexity_spec

theorem expSumNorm64Wg2Fp32Rdna3_wg_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches expSumNorm64Wg2Fp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 64 + 64) < 2 ^ 32) :
    ∃ stF : BvWorkgroupState 2 32,
      BvWgExec expSumNorm64Wg2Fp32Rdna3Verified.compiled
        (abiInitBvWorkgroupState 2 32 expSumNorm64Wg2Fp32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∀ w : Fin 2, ∀ l : Fin 32,
        let eVal := fun j =>
          evalHMapWord .exp (f32Sub (hbmInit (hElemAddr64 (ptrs 0) wgX 64 0 j))
                                    (hbmInit (hElemAddr64 (ptrs 1) wgX 64 0 j))) 0#32 0#32
        stF.hbm (hElemAddr64 (ptrs 2) wgX 64 0 (w.val * 32 + l.val)) =
          f32Mul (eVal (w.val * 32 + l.val))
            (evalHMapWord .frcp (butterflyTree .sum eVal 6 (w.val * 32 + l.val)) 0#32 0#32) := by
  let eVal : Nat → BitVec 32 := fun j =>
    evalHMapWord .exp (f32Sub (hbmInit (hElemAddr64 (ptrs 0) wgX 64 0 j))
                              (hbmInit (hElemAddr64 (ptrs 1) wgX 64 0 j))) 0#32 0#32
  let Q : HWgState 2 32 → Prop := fun st =>
    ∀ w : Fin 2, ∀ l : Fin 32,
      st.hbm (hElemAddr64 (ptrs 2) wgX 64 0 (w.val * 32 + l.val)) =
        f32Mul (eVal (w.val * 32 + l.val))
          (evalHMapWord .frcp (butterflyTree .sum eVal 6 (w.val * 32 + l.val)) 0#32 0#32)
  have hExec : HWgExec expSumNorm64Wg2Fp32Rdna3HK 2 32 0 expSumNorm64Wg2Fp32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ _ => 0#32 } Q := by
    dsimp only [expSumNorm64Wg2Fp32Rdna3HK]; h_wg_wp
    intro outHbm hOut _ w l
    have hOut' := hOut w l
    simp only [TileReg.vec, suiteSetWgReg_same, suiteSetWgReg_ne (by decide : (4 : Nat) ≠ 3),
      suiteSetWgReg_ne (by decide : (5 : Nat) ≠ 3), evalHMapWord, lowerMapOp, bvEvalValuOp,
      List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
      show max 1 6 = 6 by decide] at hOut'
    rw [suiteWgButterfly_congr .sum _ eVal 6 (by decide) (fun j hj => by
      have hw : j / 32 < 2 := by omega
      have hdm : (j / 32) * 32 + j % 32 = j := by omega
      simp only [Nat.zero_lt_succ, hw, ↓reduceDIte, show (2 * 32 : Nat) = 64 by decide,
        suiteSetWgReg_same, suiteSetWgReg_ne (by decide : (2 : Nat) ≠ 1),
        suiteSetWgReg_ne (by decide : (2 : Nat) ≠ 0), suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 1),
        evalHMapWord, lowerMapOp, bvEvalValuOp, List.getElem?_cons_zero, List.getElem?_cons_succ,
        Option.getD_some, hdm, eVal]) w l] at hOut'
    simp only [suiteSetWgReg_ne (by decide : (2 : Nat) ≠ 1),
      suiteSetWgReg_ne (by decide : (2 : Nat) ≠ 0),
      suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 1)] at hOut'
    exact hOut'
  obtain ⟨stF, hWgExec, _, hmF, hQ⟩ :=
    lowerHKernel_refines_bvWgExec expSumNorm64Wg2Fp32Rdna3HK expSumNorm64Wg2Fp32Rdna3Verified rfl
      expSumNorm64Wg2Fp32Rdna3_wf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hWgExec, fun w l => by simpa [hmF.hbm_eq, Q, eVal] using hQ w l⟩

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
theorem expSumNorm64Wg2Fp32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized expSumNorm64Wg2Fp32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt expSumNorm64Wg2Fp32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)

-- ---------------------------------------------------------------------------
-- 3. expSumNorm128Wg4Fp32Rdna3 (4 waves = 128 threads, 7-stage LDS .sum)
-- ---------------------------------------------------------------------------
def expSumNorm128Wg4Fp32Rdna3HK : HKernel where
  name := "exp_sum_norm128_wg4_fp32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors := mkTensors2
  u32Params := ["n"]
  smemTiles := []
  minWaves := 4
  blockDim := (128, 1, 1)
  body :=
    .parGrid "cta" [.param "N"] 4 <|
      .seq (.loadTile (.vec 0) 0 128 1 .b32) <|
      .seq (.loadTile (.vec 1) 1 128 1 .b32) <|
      .seq (.tileMap (.vec 2) .fsub [.vec 0, .vec 1] 1) <|
      .seq (.tileMap (.vec 3) .exp [.vec 2] 1) <|
      .seq (.tileReduce (.vec 4) (.vec 3) .sum 1 7) <|
      .seq (.tileMap (.vec 5) .frcp [.vec 4] 1) <|
      .seq (.tileMap (.vec 6) .fmul [.vec 3, .vec 5] 1) <|
           (.storeTile (.vec 6) 2 128 1 .b32)

omit [OpLean.Lang.HwFp] in
theorem expSumNorm128Wg4Fp32Rdna3_wf : expSumNorm128Wg4Fp32Rdna3HK.wfForRefinement 4 32 = true := by decide

def expSumNorm128Wg4Fp32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost expSumNorm128Wg4Fp32Rdna3HK (fun _ => m)).hbmTotalElems) (fun m => m)

omit [OpLean.Lang.HwFp] in
theorem expSumNorm128Wg4Fp32Rdna3_complexity_spec : expSumNorm128Wg4Fp32Rdna3Prop := by
  refine ⟨2048, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, expSumNorm128Wg4Fp32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.zero]
  omega

def expSumNorm128Wg4Fp32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel expSumNorm128Wg4Fp32Rdna3HK emptyAbs
    (by decide) (by decide) (by decide) (by decide)
    expSumNorm128Wg4Fp32Rdna3Prop expSumNorm128Wg4Fp32Rdna3_complexity_spec

theorem expSumNorm128Wg4Fp32Rdna3_wg_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches expSumNorm128Wg4Fp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 128 + 128) < 2 ^ 32) :
    ∃ stF : BvWorkgroupState 4 32,
      BvWgExec expSumNorm128Wg4Fp32Rdna3Verified.compiled
        (abiInitBvWorkgroupState 4 32 expSumNorm128Wg4Fp32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∀ w : Fin 4, ∀ l : Fin 32,
        let eVal := fun j =>
          evalHMapWord .exp (f32Sub (hbmInit (hElemAddr64 (ptrs 0) wgX 128 0 j))
                                    (hbmInit (hElemAddr64 (ptrs 1) wgX 128 0 j))) 0#32 0#32
        stF.hbm (hElemAddr64 (ptrs 2) wgX 128 0 (w.val * 32 + l.val)) =
          f32Mul (eVal (w.val * 32 + l.val))
            (evalHMapWord .frcp (butterflyTree .sum eVal 7 (w.val * 32 + l.val)) 0#32 0#32) := by
  let eVal : Nat → BitVec 32 := fun j =>
    evalHMapWord .exp (f32Sub (hbmInit (hElemAddr64 (ptrs 0) wgX 128 0 j))
                              (hbmInit (hElemAddr64 (ptrs 1) wgX 128 0 j))) 0#32 0#32
  let Q : HWgState 4 32 → Prop := fun st =>
    ∀ w : Fin 4, ∀ l : Fin 32,
      st.hbm (hElemAddr64 (ptrs 2) wgX 128 0 (w.val * 32 + l.val)) =
        f32Mul (eVal (w.val * 32 + l.val))
          (evalHMapWord .frcp (butterflyTree .sum eVal 7 (w.val * 32 + l.val)) 0#32 0#32)
  have hExec : HWgExec expSumNorm128Wg4Fp32Rdna3HK 4 32 0 expSumNorm128Wg4Fp32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ _ => 0#32 } Q := by
    dsimp only [expSumNorm128Wg4Fp32Rdna3HK]; h_wg_wp
    intro outHbm hOut _ w l
    have hOut' := hOut w l
    simp only [TileReg.vec, suiteSetWgReg_same, suiteSetWgReg_ne (by decide : (4 : Nat) ≠ 3),
      suiteSetWgReg_ne (by decide : (5 : Nat) ≠ 3), evalHMapWord, lowerMapOp, bvEvalValuOp,
      List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
      show max 1 7 = 7 by decide] at hOut'
    rw [suiteWgButterfly_congr .sum _ eVal 7 (by decide) (fun j hj => by
      have hw : j / 32 < 4 := by omega
      have hdm : (j / 32) * 32 + j % 32 = j := by omega
      simp only [Nat.zero_lt_succ, hw, ↓reduceDIte, show (4 * 32 : Nat) = 128 by decide,
        suiteSetWgReg_same, suiteSetWgReg_ne (by decide : (2 : Nat) ≠ 1),
        suiteSetWgReg_ne (by decide : (2 : Nat) ≠ 0), suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 1),
        evalHMapWord, lowerMapOp, bvEvalValuOp, List.getElem?_cons_zero, List.getElem?_cons_succ,
        Option.getD_some, hdm, eVal]) w l] at hOut'
    simp only [suiteSetWgReg_ne (by decide : (2 : Nat) ≠ 1),
      suiteSetWgReg_ne (by decide : (2 : Nat) ≠ 0),
      suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 1)] at hOut'
    exact hOut'
  obtain ⟨stF, hWgExec, _, hmF, hQ⟩ :=
    lowerHKernel_refines_bvWgExec expSumNorm128Wg4Fp32Rdna3HK expSumNorm128Wg4Fp32Rdna3Verified rfl
      expSumNorm128Wg4Fp32Rdna3_wf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hWgExec, fun w l => by simpa [hmF.hbm_eq, Q, eVal] using hQ w l⟩

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
theorem expSumNorm128Wg4Fp32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized expSumNorm128Wg4Fp32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt expSumNorm128Wg4Fp32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)

-- ---------------------------------------------------------------------------
-- 4. rmsVarNorm64Wg2Fp32Rdna3 (2 waves = 64 threads, 6-stage LDS .sum)
-- ---------------------------------------------------------------------------
def rmsVarNorm64Wg2Fp32Rdna3HK : HKernel where
  name := "rms_var_norm64_wg2_fp32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors := mkTensors2
  u32Params := ["n"]
  smemTiles := []
  minWaves := 2
  blockDim := (64, 1, 1)
  body :=
    .parGrid "cta" [.param "N"] 2 <|
      .seq (.loadTile (.vec 0) 0 64 1 .b32) <|
      .seq (.loadTile (.vec 1) 1 64 1 .b32) <|
      .seq (.tileMap (.vec 2) .fmul [.vec 0, .vec 0] 1) <|
      .seq (.tileReduce (.vec 3) (.vec 2) .sum 1 6) <|
      .seq (.tileMap (.vec 4) .fadd [.vec 3, .vec 1] 1) <|
      .seq (.tileMap (.vec 5) .frcp [.vec 4] 1) <|
      .seq (.tileMap (.vec 6) .fmul [.vec 0, .vec 5] 1) <|
           (.storeTile (.vec 6) 2 64 1 .b32)

omit [OpLean.Lang.HwFp] in
theorem rmsVarNorm64Wg2Fp32Rdna3_wf : rmsVarNorm64Wg2Fp32Rdna3HK.wfForRefinement 2 32 = true := by decide

def rmsVarNorm64Wg2Fp32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost rmsVarNorm64Wg2Fp32Rdna3HK (fun _ => m)).hbmTotalElems) (fun m => m)

omit [OpLean.Lang.HwFp] in
theorem rmsVarNorm64Wg2Fp32Rdna3_complexity_spec : rmsVarNorm64Wg2Fp32Rdna3Prop := by
  refine ⟨512, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, rmsVarNorm64Wg2Fp32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.zero]
  omega

def rmsVarNorm64Wg2Fp32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel rmsVarNorm64Wg2Fp32Rdna3HK emptyAbs
    (by decide) (by decide) (by decide) (by decide)
    rmsVarNorm64Wg2Fp32Rdna3Prop rmsVarNorm64Wg2Fp32Rdna3_complexity_spec

theorem rmsVarNorm64Wg2Fp32Rdna3_wg_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches rmsVarNorm64Wg2Fp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 64 + 64) < 2 ^ 32) :
    ∃ stF : BvWorkgroupState 2 32,
      BvWgExec rmsVarNorm64Wg2Fp32Rdna3Verified.compiled
        (abiInitBvWorkgroupState 2 32 rmsVarNorm64Wg2Fp32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∀ w : Fin 2, ∀ l : Fin 32,
        let xOf := fun j => hbmInit (hElemAddr64 (ptrs 0) wgX 64 0 j)
        let sqOf := fun j => f32Mul (xOf j) (xOf j)
        let idx := w.val * 32 + l.val
        let ss := butterflyTree .sum sqOf 6 idx
        let eps := hbmInit (hElemAddr64 (ptrs 1) wgX 64 0 idx)
        stF.hbm (hElemAddr64 (ptrs 2) wgX 64 0 idx) =
          f32Mul (xOf idx) (evalHMapWord .frcp (f32Add ss eps) 0#32 0#32) := by
  let xOf : Nat → BitVec 32 := fun j => hbmInit (hElemAddr64 (ptrs 0) wgX 64 0 j)
  let sqOf : Nat → BitVec 32 := fun j => f32Mul (xOf j) (xOf j)
  let Q : HWgState 2 32 → Prop := fun st =>
    ∀ w : Fin 2, ∀ l : Fin 32,
      let idx := w.val * 32 + l.val
      st.hbm (hElemAddr64 (ptrs 2) wgX 64 0 idx) =
        f32Mul (xOf idx) (evalHMapWord .frcp (f32Add (butterflyTree .sum sqOf 6 idx)
          (hbmInit (hElemAddr64 (ptrs 1) wgX 64 0 idx))) 0#32 0#32)
  have hExec : HWgExec rmsVarNorm64Wg2Fp32Rdna3HK 2 32 0 rmsVarNorm64Wg2Fp32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ _ => 0#32 } Q := by
    dsimp only [rmsVarNorm64Wg2Fp32Rdna3HK]; h_wg_wp
    intro outHbm hOut _ w l
    have hOut' := hOut w l
    simp only [TileReg.vec, suiteSetWgReg_same,
      suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 5), suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 4),
      suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 3), suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 2),
      suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 1),
      suiteSetWgReg_ne (by decide : (1 : Nat) ≠ 3), suiteSetWgReg_ne (by decide : (1 : Nat) ≠ 2),
      evalHMapWord, lowerMapOp, bvEvalValuOp,
      List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
      show max 1 6 = 6 by decide] at hOut'
    rw [suiteWgButterfly_congr .sum _ sqOf 6 (by decide) (fun j hj => by
      have hw : j / 32 < 2 := by omega
      have hdm : (j / 32) * 32 + j % 32 = j := by omega
      simp only [Nat.zero_lt_succ, hw, ↓reduceDIte, show (2 * 32 : Nat) = 64 by decide,
        suiteSetWgReg_same, suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 1),
        evalHMapWord, lowerMapOp, bvEvalValuOp, List.getElem?_cons_zero, List.getElem?_cons_succ,
        Option.getD_some, hdm, sqOf, xOf]) w l] at hOut'
    exact hOut'
  obtain ⟨stF, hWgExec, _, hmF, hQ⟩ :=
    lowerHKernel_refines_bvWgExec rmsVarNorm64Wg2Fp32Rdna3HK rmsVarNorm64Wg2Fp32Rdna3Verified rfl
      rmsVarNorm64Wg2Fp32Rdna3_wf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hWgExec, fun w l => by simpa [hmF.hbm_eq, Q, xOf, sqOf] using hQ w l⟩

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
theorem rmsVarNorm64Wg2Fp32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized rmsVarNorm64Wg2Fp32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt rmsVarNorm64Wg2Fp32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)

-- ---------------------------------------------------------------------------
-- 5. rmsVarNorm128Wg4Fp32Rdna3 (4 waves = 128 threads, weighted 7-stage RMS norm)
-- ---------------------------------------------------------------------------
def rmsVarNorm128Wg4Fp32Rdna3HK : HKernel where
  name := "rms_var_norm128_wg4_fp32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors := mkTensors3
  u32Params := ["n"]
  smemTiles := []
  minWaves := 4
  blockDim := (128, 1, 1)
  body :=
    .parGrid "cta" [.param "N"] 4 <|
      .seq (.loadTile (.vec 0) 0 128 1 .b32) <|
      .seq (.loadTile (.vec 1) 1 128 1 .b32) <|
      .seq (.loadTile (.vec 2) 2 128 1 .b32) <|
      .seq (.tileMap (.vec 3) .fmul [.vec 0, .vec 0] 1) <|
      .seq (.tileReduce (.vec 4) (.vec 3) .sum 1 7) <|
      .seq (.tileMap (.vec 5) .fadd [.vec 4, .vec 1] 1) <|
      .seq (.tileMap (.vec 6) .frcp [.vec 5] 1) <|
      .seq (.tileMap (.vec 7) .fmul [.vec 0, .vec 6] 1) <|
      .seq (.tileMap (.vec 8) .fmul [.vec 7, .vec 2] 1) <|
           (.storeTile (.vec 8) 3 128 1 .b32)

omit [OpLean.Lang.HwFp] in
theorem rmsVarNorm128Wg4Fp32Rdna3_wf : rmsVarNorm128Wg4Fp32Rdna3HK.wfForRefinement 4 32 = true := by decide

def rmsVarNorm128Wg4Fp32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost rmsVarNorm128Wg4Fp32Rdna3HK (fun _ => m)).hbmTotalElems) (fun m => m)

omit [OpLean.Lang.HwFp] in
theorem rmsVarNorm128Wg4Fp32Rdna3_complexity_spec : rmsVarNorm128Wg4Fp32Rdna3Prop := by
  refine ⟨2048, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, rmsVarNorm128Wg4Fp32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.zero]
  omega

def rmsVarNorm128Wg4Fp32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel rmsVarNorm128Wg4Fp32Rdna3HK emptyAbs
    (by decide) (by decide) (by decide) (by decide)
    rmsVarNorm128Wg4Fp32Rdna3Prop rmsVarNorm128Wg4Fp32Rdna3_complexity_spec

theorem rmsVarNorm128Wg4Fp32Rdna3_wg_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches rmsVarNorm128Wg4Fp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 128 + 128) < 2 ^ 32) :
    ∃ stF : BvWorkgroupState 4 32,
      BvWgExec rmsVarNorm128Wg4Fp32Rdna3Verified.compiled
        (abiInitBvWorkgroupState 4 32 rmsVarNorm128Wg4Fp32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∀ w : Fin 4, ∀ l : Fin 32,
        let xOf := fun j => hbmInit (hElemAddr64 (ptrs 0) wgX 128 0 j)
        let sqOf := fun j => f32Mul (xOf j) (xOf j)
        let idx := w.val * 32 + l.val
        let ss := butterflyTree .sum sqOf 7 idx
        let eps := hbmInit (hElemAddr64 (ptrs 1) wgX 128 0 idx)
        let wt := hbmInit (hElemAddr64 (ptrs 2) wgX 128 0 idx)
        stF.hbm (hElemAddr64 (ptrs 3) wgX 128 0 idx) =
          f32Mul (f32Mul (xOf idx) (evalHMapWord .frcp (f32Add ss eps) 0#32 0#32)) wt := by
  let xOf : Nat → BitVec 32 := fun j => hbmInit (hElemAddr64 (ptrs 0) wgX 128 0 j)
  let sqOf : Nat → BitVec 32 := fun j => f32Mul (xOf j) (xOf j)
  let Q : HWgState 4 32 → Prop := fun st =>
    ∀ w : Fin 4, ∀ l : Fin 32,
      let idx := w.val * 32 + l.val
      st.hbm (hElemAddr64 (ptrs 3) wgX 128 0 idx) =
        f32Mul (f32Mul (xOf idx) (evalHMapWord .frcp (f32Add (butterflyTree .sum sqOf 7 idx)
          (hbmInit (hElemAddr64 (ptrs 1) wgX 128 0 idx))) 0#32 0#32))
          (hbmInit (hElemAddr64 (ptrs 2) wgX 128 0 idx))
  have hExec : HWgExec rmsVarNorm128Wg4Fp32Rdna3HK 4 32 0 rmsVarNorm128Wg4Fp32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ _ => 0#32 } Q := by
    dsimp only [rmsVarNorm128Wg4Fp32Rdna3HK]; h_wg_wp
    intro outHbm hOut _ w l
    have hOut' := hOut w l
    simp only [TileReg.vec, suiteSetWgReg_same,
      suiteSetWgReg_ne (by decide : (2 : Nat) ≠ 6), suiteSetWgReg_ne (by decide : (2 : Nat) ≠ 5),
      suiteSetWgReg_ne (by decide : (2 : Nat) ≠ 4), suiteSetWgReg_ne (by decide : (2 : Nat) ≠ 3),
      suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 5), suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 4),
      suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 3), suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 2),
      suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 1),
      suiteSetWgReg_ne (by decide : (1 : Nat) ≠ 3), suiteSetWgReg_ne (by decide : (1 : Nat) ≠ 2),
      evalHMapWord, lowerMapOp, bvEvalValuOp, List.getElem?_cons_zero, List.getElem?_cons_succ,
      Option.getD_some, show max 1 7 = 7 by decide] at hOut'
    rw [suiteWgButterfly_congr .sum _ sqOf 7 (by decide) (fun j hj => by
      have hw : j / 32 < 4 := by omega
      have hdm : (j / 32) * 32 + j % 32 = j := by omega
      simp only [Nat.zero_lt_succ, hw, ↓reduceDIte, show (4 * 32 : Nat) = 128 by decide,
        suiteSetWgReg_same, suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 2),
        suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 1),
        evalHMapWord, lowerMapOp, bvEvalValuOp, List.getElem?_cons_zero, List.getElem?_cons_succ,
        Option.getD_some, hdm, sqOf, xOf]) w l] at hOut'
    exact hOut'
  obtain ⟨stF, hWgExec, _, hmF, hQ⟩ :=
    lowerHKernel_refines_bvWgExec rmsVarNorm128Wg4Fp32Rdna3HK rmsVarNorm128Wg4Fp32Rdna3Verified rfl
      rmsVarNorm128Wg4Fp32Rdna3_wf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hWgExec, fun w l => by simpa [hmF.hbm_eq, Q, xOf, sqOf] using hQ w l⟩

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
theorem rmsVarNorm128Wg4Fp32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized rmsVarNorm128Wg4Fp32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt rmsVarNorm128Wg4Fp32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)

-- ---------------------------------------------------------------------------
-- 6. layerNormCore64Wg2Fp32Rdna3 (2 waves = 64 threads, DUAL 6-stage LDS .sum)
-- ---------------------------------------------------------------------------
def layerNormCore64Wg2Fp32Rdna3HK : HKernel where
  name := "layer_norm_core64_wg2_fp32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors := mkTensors3
  u32Params := ["n"]
  smemTiles := []
  minWaves := 2
  blockDim := (64, 1, 1)
  body :=
    .parGrid "cta" [.param "N"] 2 <|
      .seq (.loadTile (.vec 0) 0 64 1 .b32) <|
      .seq (.loadTile (.vec 1) 1 64 1 .b32) <|
      .seq (.loadTile (.vec 2) 2 64 1 .b32) <|
      .seq (.tileReduce (.vec 3) (.vec 0) .sum 1 6) <|
      .seq (.tileMap (.vec 4) .fmul [.vec 3, .vec 1] 1) <|
      .seq (.tileMap (.vec 5) .fsub [.vec 0, .vec 4] 1) <|
      .seq (.tileMap (.vec 6) .fmul [.vec 5, .vec 5] 1) <|
      .seq (.tileReduce (.vec 7) (.vec 6) .sum 1 6) <|
      .seq (.tileMap (.vec 8) .fadd [.vec 7, .vec 2] 1) <|
      .seq (.tileMap (.vec 9) .frcp [.vec 8] 1) <|
      .seq (.tileMap (.vec 10) .fmul [.vec 5, .vec 9] 1) <|
           (.storeTile (.vec 10) 3 64 1 .b32)

omit [OpLean.Lang.HwFp] in
theorem layerNormCore64Wg2Fp32Rdna3_wf : layerNormCore64Wg2Fp32Rdna3HK.wfForRefinement 2 32 = true := by decide

def layerNormCore64Wg2Fp32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost layerNormCore64Wg2Fp32Rdna3HK (fun _ => m)).hbmTotalElems) (fun m => m)

omit [OpLean.Lang.HwFp] in
theorem layerNormCore64Wg2Fp32Rdna3_complexity_spec : layerNormCore64Wg2Fp32Rdna3Prop := by
  refine ⟨512, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, layerNormCore64Wg2Fp32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.zero]
  omega

def layerNormCore64Wg2Fp32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel layerNormCore64Wg2Fp32Rdna3HK emptyAbs
    (by decide) (by decide) (by decide) (by decide)
    layerNormCore64Wg2Fp32Rdna3Prop layerNormCore64Wg2Fp32Rdna3_complexity_spec

theorem layerNormCore64Wg2Fp32Rdna3_wg_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches layerNormCore64Wg2Fp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 64 + 64) < 2 ^ 32) :
    ∃ stF : BvWorkgroupState 2 32,
      BvWgExec layerNormCore64Wg2Fp32Rdna3Verified.compiled
        (abiInitBvWorkgroupState 2 32 layerNormCore64Wg2Fp32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∀ w : Fin 2, ∀ l : Fin 32,
        let xOf := fun j => hbmInit (hElemAddr64 (ptrs 0) wgX 64 0 j)
        let invN := fun j => hbmInit (hElemAddr64 (ptrs 1) wgX 64 0 j)
        let xc := fun j => f32Sub (xOf j) (f32Mul (butterflyTree .sum xOf 6 j) (invN j))
        let sq := fun j => f32Mul (xc j) (xc j)
        let idx := w.val * 32 + l.val
        let eps := hbmInit (hElemAddr64 (ptrs 2) wgX 64 0 idx)
        stF.hbm (hElemAddr64 (ptrs 3) wgX 64 0 idx) =
          f32Mul (xc idx) (evalHMapWord .frcp (f32Add (butterflyTree .sum sq 6 idx) eps) 0#32 0#32) := by
  let xOf : Nat → BitVec 32 := fun j => hbmInit (hElemAddr64 (ptrs 0) wgX 64 0 j)
  let invN : Nat → BitVec 32 := fun j => hbmInit (hElemAddr64 (ptrs 1) wgX 64 0 j)
  let xc : Nat → BitVec 32 := fun j => f32Sub (xOf j) (f32Mul (butterflyTree .sum xOf 6 j) (invN j))
  let sq : Nat → BitVec 32 := fun j => f32Mul (xc j) (xc j)
  let Q : HWgState 2 32 → Prop := fun st =>
    ∀ w : Fin 2, ∀ l : Fin 32,
      let idx := w.val * 32 + l.val
      st.hbm (hElemAddr64 (ptrs 3) wgX 64 0 idx) =
        f32Mul (xc idx) (evalHMapWord .frcp (f32Add (butterflyTree .sum sq 6 idx)
          (hbmInit (hElemAddr64 (ptrs 2) wgX 64 0 idx))) 0#32 0#32)
  have hExec : HWgExec layerNormCore64Wg2Fp32Rdna3HK 2 32 0 layerNormCore64Wg2Fp32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ _ => 0#32 } Q := by
    dsimp only [layerNormCore64Wg2Fp32Rdna3HK]; h_wg_wp
    intro outHbm hOut _ w l
    have hOut' := hOut w l
    simp only [TileReg.vec, Nat.zero_lt_succ, ↓reduceDIte, suiteSetWgReg_same,
      suiteSetWgReg_ne (by decide : (5 : Nat) ≠ 9), suiteSetWgReg_ne (by decide : (5 : Nat) ≠ 8),
      suiteSetWgReg_ne (by decide : (5 : Nat) ≠ 7), suiteSetWgReg_ne (by decide : (5 : Nat) ≠ 6),
      suiteSetWgReg_ne (by decide : (2 : Nat) ≠ 7), suiteSetWgReg_ne (by decide : (2 : Nat) ≠ 6),
      suiteSetWgReg_ne (by decide : (2 : Nat) ≠ 5), suiteSetWgReg_ne (by decide : (2 : Nat) ≠ 4),
      suiteSetWgReg_ne (by decide : (2 : Nat) ≠ 3),
      suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 4), suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 3),
      suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 2), suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 1),
      suiteSetWgReg_ne (by decide : (1 : Nat) ≠ 3), suiteSetWgReg_ne (by decide : (1 : Nat) ≠ 2),
      evalHMapWord, lowerMapOp, bvEvalValuOp, List.getElem?_cons_zero, List.getElem?_cons_succ,
      Option.getD_some, show max 1 6 = 6 by decide,
      show (2 * 32 : Nat) = 64 by decide] at hOut'
    have hSum1 : ∀ k < 64, butterflyTree .sum (fun t =>
        if hw : t / 32 < 2 then
          hbmInit (hElemAddr64 (ptrs 0) wgX 64 0 (t / 32 * 32 + t % 32)) else 0#32) 6 k =
        butterflyTree .sum xOf 6 k := fun k hk =>
      suiteButterflyTree_congr_lt .sum _ xOf 6 (fun j hj => by
        have hw : j / 32 < 2 := by omega
        have hdm : j / 32 * 32 + j % 32 = j := by omega
        simp only [hw, ↓reduceDIte, hdm, xOf]) 6 (le_refl _) k (by omega)
    conv at hOut' =>
      rhs; arg 2; arg 1; arg 1
      rw [suiteWgButterfly_congr .sum _ sq 6 (by decide) (fun j hj => by
        have hw : j / 32 < 2 := by omega
        have hdm : (j / 32) * 32 + j % 32 = j := by omega
        simp only [hw, ↓reduceDIte,
          suiteSetWgReg_same,
          suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 4), suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 3),
          suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 2), suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 1),
          suiteSetWgReg_ne (by decide : (1 : Nat) ≠ 3), suiteSetWgReg_ne (by decide : (1 : Nat) ≠ 2),
          evalHMapWord, lowerMapOp, bvEvalValuOp, List.getElem?_cons_zero, List.getElem?_cons_succ,
          Option.getD_some, hdm, hSum1 j hj, sq, xc, xOf, invN]) w l]
    rw [hSum1 (w.val * 32 + l.val) (by have := w.isLt; have := l.isLt; omega)] at hOut'
    exact hOut'
  obtain ⟨stF, hWgExec, _, hmF, hQ⟩ :=
    lowerHKernel_refines_bvWgExec layerNormCore64Wg2Fp32Rdna3HK layerNormCore64Wg2Fp32Rdna3Verified rfl
      layerNormCore64Wg2Fp32Rdna3_wf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hWgExec, fun w l => by simpa [hmF.hbm_eq, Q, xOf, invN, xc, sq] using hQ w l⟩

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
theorem layerNormCore64Wg2Fp32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized layerNormCore64Wg2Fp32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt layerNormCore64Wg2Fp32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)

-- ---------------------------------------------------------------------------
-- 7. residualRmsVarNorm64Wg2Fp32Rdna3 (2 waves = 64 threads, residual + 6-stage weighted RMS norm)
-- ---------------------------------------------------------------------------
def residualRmsVarNorm64Wg2Fp32Rdna3HK : HKernel where
  name := "residual_rms_var_norm64_wg2_fp32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors := mkTensors4
  u32Params := ["n"]
  smemTiles := []
  minWaves := 2
  blockDim := (64, 1, 1)
  body :=
    .parGrid "cta" [.param "N"] 2 <|
      .seq (.loadTile (.vec 0) 0 64 1 .b32) <|
      .seq (.loadTile (.vec 1) 1 64 1 .b32) <|
      .seq (.loadTile (.vec 2) 2 64 1 .b32) <|
      .seq (.loadTile (.vec 3) 3 64 1 .b32) <|
      .seq (.tileMap (.vec 4) .fadd [.vec 0, .vec 1] 1) <|
      .seq (.tileMap (.vec 5) .fmul [.vec 4, .vec 4] 1) <|
      .seq (.tileReduce (.vec 6) (.vec 5) .sum 1 6) <|
      .seq (.tileMap (.vec 7) .fadd [.vec 6, .vec 2] 1) <|
      .seq (.tileMap (.vec 8) .frcp [.vec 7] 1) <|
      .seq (.tileMap (.vec 9) .fmul [.vec 4, .vec 8] 1) <|
      .seq (.tileMap (.vec 10) .fmul [.vec 9, .vec 3] 1) <|
           (.storeTile (.vec 10) 4 64 1 .b32)

omit [OpLean.Lang.HwFp] in
theorem residualRmsVarNorm64Wg2Fp32Rdna3_wf : residualRmsVarNorm64Wg2Fp32Rdna3HK.wfForRefinement 2 32 = true := by decide

def residualRmsVarNorm64Wg2Fp32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost residualRmsVarNorm64Wg2Fp32Rdna3HK (fun _ => m)).hbmTotalElems) (fun m => m)

omit [OpLean.Lang.HwFp] in
theorem residualRmsVarNorm64Wg2Fp32Rdna3_complexity_spec : residualRmsVarNorm64Wg2Fp32Rdna3Prop := by
  refine ⟨1024, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, residualRmsVarNorm64Wg2Fp32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.zero]
  omega

def residualRmsVarNorm64Wg2Fp32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel residualRmsVarNorm64Wg2Fp32Rdna3HK emptyAbs
    (by decide) (by decide) (by decide) (by decide)
    residualRmsVarNorm64Wg2Fp32Rdna3Prop residualRmsVarNorm64Wg2Fp32Rdna3_complexity_spec

theorem residualRmsVarNorm64Wg2Fp32Rdna3_wg_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches residualRmsVarNorm64Wg2Fp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 64 + 64) < 2 ^ 32) :
    ∃ stF : BvWorkgroupState 2 32,
      BvWgExec residualRmsVarNorm64Wg2Fp32Rdna3Verified.compiled
        (abiInitBvWorkgroupState 2 32 residualRmsVarNorm64Wg2Fp32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∀ w : Fin 2, ∀ l : Fin 32,
        let hOf := fun j => f32Add (hbmInit (hElemAddr64 (ptrs 0) wgX 64 0 j))
                                   (hbmInit (hElemAddr64 (ptrs 1) wgX 64 0 j))
        let sqOf := fun j => f32Mul (hOf j) (hOf j)
        let idx := w.val * 32 + l.val
        let eps := hbmInit (hElemAddr64 (ptrs 2) wgX 64 0 idx)
        let g := hbmInit (hElemAddr64 (ptrs 3) wgX 64 0 idx)
        stF.hbm (hElemAddr64 (ptrs 4) wgX 64 0 idx) =
          f32Mul (f32Mul (hOf idx) (evalHMapWord .frcp (f32Add (butterflyTree .sum sqOf 6 idx) eps) 0#32 0#32)) g := by
  let hOf : Nat → BitVec 32 := fun j => f32Add (hbmInit (hElemAddr64 (ptrs 0) wgX 64 0 j))
                                                (hbmInit (hElemAddr64 (ptrs 1) wgX 64 0 j))
  let sqOf : Nat → BitVec 32 := fun j => f32Mul (hOf j) (hOf j)
  let Q : HWgState 2 32 → Prop := fun st =>
    ∀ w : Fin 2, ∀ l : Fin 32,
      let idx := w.val * 32 + l.val
      st.hbm (hElemAddr64 (ptrs 4) wgX 64 0 idx) =
        f32Mul (f32Mul (hOf idx) (evalHMapWord .frcp (f32Add (butterflyTree .sum sqOf 6 idx)
          (hbmInit (hElemAddr64 (ptrs 2) wgX 64 0 idx))) 0#32 0#32))
          (hbmInit (hElemAddr64 (ptrs 3) wgX 64 0 idx))
  have hExec : HWgExec residualRmsVarNorm64Wg2Fp32Rdna3HK 2 32 0 residualRmsVarNorm64Wg2Fp32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ _ => 0#32 } Q := by
    dsimp only [residualRmsVarNorm64Wg2Fp32Rdna3HK]; h_wg_wp
    intro outHbm hOut _ w l
    have hOut' := hOut w l
    simp only [TileReg.vec, suiteSetWgReg_same,
      suiteSetWgReg_ne (by decide : (3 : Nat) ≠ 9), suiteSetWgReg_ne (by decide : (3 : Nat) ≠ 8),
      suiteSetWgReg_ne (by decide : (3 : Nat) ≠ 7), suiteSetWgReg_ne (by decide : (3 : Nat) ≠ 6),
      suiteSetWgReg_ne (by decide : (3 : Nat) ≠ 5), suiteSetWgReg_ne (by decide : (3 : Nat) ≠ 4),
      suiteSetWgReg_ne (by decide : (4 : Nat) ≠ 8), suiteSetWgReg_ne (by decide : (4 : Nat) ≠ 7),
      suiteSetWgReg_ne (by decide : (4 : Nat) ≠ 6), suiteSetWgReg_ne (by decide : (4 : Nat) ≠ 5),
      suiteSetWgReg_ne (by decide : (2 : Nat) ≠ 6), suiteSetWgReg_ne (by decide : (2 : Nat) ≠ 5),
      suiteSetWgReg_ne (by decide : (2 : Nat) ≠ 4), suiteSetWgReg_ne (by decide : (2 : Nat) ≠ 3),
      suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 3), suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 2),
      suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 1), suiteSetWgReg_ne (by decide : (1 : Nat) ≠ 3),
      suiteSetWgReg_ne (by decide : (1 : Nat) ≠ 2),
      evalHMapWord, lowerMapOp, bvEvalValuOp, List.getElem?_cons_zero, List.getElem?_cons_succ,
      Option.getD_some, show max 1 6 = 6 by decide] at hOut'
    rw [suiteWgButterfly_congr .sum _ sqOf 6 (by decide) (fun j hj => by
      have hw : j / 32 < 2 := by omega
      have hdm : (j / 32) * 32 + j % 32 = j := by omega
      simp only [Nat.zero_lt_succ, hw, ↓reduceDIte, show (2 * 32 : Nat) = 64 by decide,
        suiteSetWgReg_same,
        suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 3), suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 2),
        suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 1), suiteSetWgReg_ne (by decide : (1 : Nat) ≠ 3),
        suiteSetWgReg_ne (by decide : (1 : Nat) ≠ 2),
        evalHMapWord, lowerMapOp, bvEvalValuOp, List.getElem?_cons_zero, List.getElem?_cons_succ,
        Option.getD_some, hdm, sqOf, hOf]) w l] at hOut'
    exact hOut'
  obtain ⟨stF, hWgExec, _, hmF, hQ⟩ :=
    lowerHKernel_refines_bvWgExec residualRmsVarNorm64Wg2Fp32Rdna3HK residualRmsVarNorm64Wg2Fp32Rdna3Verified rfl
      residualRmsVarNorm64Wg2Fp32Rdna3_wf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hWgExec, fun w l => by simpa [hmF.hbm_eq, Q, hOf, sqOf] using hQ w l⟩

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
theorem residualRmsVarNorm64Wg2Fp32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized residualRmsVarNorm64Wg2Fp32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt residualRmsVarNorm64Wg2Fp32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)

-- ---------------------------------------------------------------------------
-- 8. l2EnergyNorm256Wg8Fp32Rdna3 (8 waves = 256 threads, 8-stage LDS .sum)
-- ---------------------------------------------------------------------------
def l2EnergyNorm256Wg8Fp32Rdna3HK : HKernel where
  name := "l2_energy_norm256_wg8_fp32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors := mkTensors2
  u32Params := ["n"]
  smemTiles := []
  minWaves := 8
  blockDim := (256, 1, 1)
  body :=
    .parGrid "cta" [.param "N"] 8 <|
      .seq (.loadTile (.vec 0) 0 256 1 .b32) <|
      .seq (.loadTile (.vec 1) 1 256 1 .b32) <|
      .seq (.tileMap (.vec 2) .fmul [.vec 0, .vec 0] 1) <|
      .seq (.tileReduce (.vec 3) (.vec 2) .sum 1 8) <|
      .seq (.tileMap (.vec 4) .fadd [.vec 3, .vec 1] 1) <|
      .seq (.tileMap (.vec 5) .frcp [.vec 4] 1) <|
      .seq (.tileMap (.vec 6) .fmul [.vec 0, .vec 5] 1) <|
           (.storeTile (.vec 6) 2 256 1 .b32)

omit [OpLean.Lang.HwFp] in
theorem l2EnergyNorm256Wg8Fp32Rdna3_wf : l2EnergyNorm256Wg8Fp32Rdna3HK.wfForRefinement 8 32 = true := by decide

def l2EnergyNorm256Wg8Fp32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost l2EnergyNorm256Wg8Fp32Rdna3HK (fun _ => m)).hbmTotalElems) (fun m => m)

omit [OpLean.Lang.HwFp] in
theorem l2EnergyNorm256Wg8Fp32Rdna3_complexity_spec : l2EnergyNorm256Wg8Fp32Rdna3Prop := by
  refine ⟨16384, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, l2EnergyNorm256Wg8Fp32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.zero]
  omega

def l2EnergyNorm256Wg8Fp32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel l2EnergyNorm256Wg8Fp32Rdna3HK emptyAbs
    (by decide) (by decide) (by decide) (by decide)
    l2EnergyNorm256Wg8Fp32Rdna3Prop l2EnergyNorm256Wg8Fp32Rdna3_complexity_spec

theorem l2EnergyNorm256Wg8Fp32Rdna3_wg_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches l2EnergyNorm256Wg8Fp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 256 + 256) < 2 ^ 32) :
    ∃ stF : BvWorkgroupState 8 32,
      BvWgExec l2EnergyNorm256Wg8Fp32Rdna3Verified.compiled
        (abiInitBvWorkgroupState 8 32 l2EnergyNorm256Wg8Fp32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∀ w : Fin 8, ∀ l : Fin 32,
        let xOf := fun j => hbmInit (hElemAddr64 (ptrs 0) wgX 256 0 j)
        let sqOf := fun j => f32Mul (xOf j) (xOf j)
        let idx := w.val * 32 + l.val
        let ss := butterflyTree .sum sqOf 8 idx
        let eps := hbmInit (hElemAddr64 (ptrs 1) wgX 256 0 idx)
        stF.hbm (hElemAddr64 (ptrs 2) wgX 256 0 idx) =
          f32Mul (xOf idx) (evalHMapWord .frcp (f32Add ss eps) 0#32 0#32) := by
  let xOf : Nat → BitVec 32 := fun j => hbmInit (hElemAddr64 (ptrs 0) wgX 256 0 j)
  let sqOf : Nat → BitVec 32 := fun j => f32Mul (xOf j) (xOf j)
  let Q : HWgState 8 32 → Prop := fun st =>
    ∀ w : Fin 8, ∀ l : Fin 32,
      let idx := w.val * 32 + l.val
      st.hbm (hElemAddr64 (ptrs 2) wgX 256 0 idx) =
        f32Mul (xOf idx) (evalHMapWord .frcp (f32Add (butterflyTree .sum sqOf 8 idx)
          (hbmInit (hElemAddr64 (ptrs 1) wgX 256 0 idx))) 0#32 0#32)
  have hExec : HWgExec l2EnergyNorm256Wg8Fp32Rdna3HK 8 32 0 l2EnergyNorm256Wg8Fp32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ _ => 0#32 } Q := by
    dsimp only [l2EnergyNorm256Wg8Fp32Rdna3HK]; h_wg_wp
    intro outHbm hOut _ w l
    have hOut' := hOut w l
    simp only [TileReg.vec, suiteSetWgReg_same,
      suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 5), suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 4),
      suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 3), suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 2),
      suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 1),
      suiteSetWgReg_ne (by decide : (1 : Nat) ≠ 3), suiteSetWgReg_ne (by decide : (1 : Nat) ≠ 2),
      evalHMapWord, lowerMapOp, bvEvalValuOp,
      List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
      show max 1 8 = 8 by decide] at hOut'
    rw [suiteWgButterfly_congr .sum _ sqOf 8 (by decide) (fun j hj => by
      have hw : j / 32 < 8 := by omega
      have hdm : (j / 32) * 32 + j % 32 = j := by omega
      simp only [Nat.zero_lt_succ, hw, ↓reduceDIte, show (8 * 32 : Nat) = 256 by decide,
        suiteSetWgReg_same, suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 1),
        evalHMapWord, lowerMapOp, bvEvalValuOp, List.getElem?_cons_zero, List.getElem?_cons_succ,
        Option.getD_some, hdm, sqOf, xOf]) w l] at hOut'
    exact hOut'
  obtain ⟨stF, hWgExec, _, hmF, hQ⟩ :=
    lowerHKernel_refines_bvWgExec l2EnergyNorm256Wg8Fp32Rdna3HK l2EnergyNorm256Wg8Fp32Rdna3Verified rfl
      l2EnergyNorm256Wg8Fp32Rdna3_wf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hWgExec, fun w l => by simpa [hmF.hbm_eq, Q, xOf, sqOf] using hQ w l⟩

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
theorem l2EnergyNorm256Wg8Fp32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized l2EnergyNorm256Wg8Fp32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt l2EnergyNorm256Wg8Fp32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)

end OpLean.High.Suite
