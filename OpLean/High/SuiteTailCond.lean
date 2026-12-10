/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.SuiteAuto

/-!
# StrongIR Verified Kernel Suite III: Predicated Tails & Conditionals (`OpLean.High.SuiteTailCond`)

Eight independent Wave32 kernels exercising predicated tail loads/stores (`.loadTileTail`/`.storeTileTail`)
and scalar conditional control flow (`.condBranch`), each verified end-to-end under `BvCfgExec` and
certified to elided ELF64 `.co` bytes (`VerticalElfCoCertOptimized`):
17. `tailVecAddU32Rdna3` (predicated `Z[i] = X[i] + Y[i]` with OOB frame safety)
18. `tailFmaAxpyFp32Rdna3` (predicated `Y[i] = fma(X[i], A[i], B[i])` with OOB frame safety)
19. `tailBiasReluFp32Rdna3` (predicated `Y[i] = fmax(fadd(X[i], B[i]), Z[i])` with OOB frame safety)
20. `tailDotReduceU32Rdna3` (predicated dot-product reduction `Σ_{k<32, i<N} X[i]*Y[i]`)
21. `condAddOrMulU32Rdna3` (`if mode ≠ 0 then X + Y else X * Y`)
22. `condFaddOrFsubFp32Rdna3` (`if mode ≠ 0 then fadd X Y else fsub X Y`)
23. `condFmaOrFmulFp32Rdna3` (`if mode ≠ 0 then fma X W B else fmul X W`)
24. `condReluOrPassFp32Rdna3` (`if mode ≠ 0 then fmax X Z else X`)
-/

@[expose] public section

namespace OpLean.High.Suite

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High

variable [OpLean.Lang.HwFp]

-- ---------------------------------------------------------------------------
-- 17. tailVecAddU32Rdna3
-- ---------------------------------------------------------------------------
def tailVecAddU32Rdna3HK : HKernel where
  name := "tail_vec_add_u32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors := mkCondTensors2
  u32Params := ["N"]
  smemTiles := []
  minWaves := 1
  blockDim := (32, 1, 1)
  body :=
    .parGrid "tail_grid" [.const 1, .const 1] 1 <|
      .seq (.loadTileTail (.vec 0) 0 0 32 0) <|
      .seq (.loadTileTail (.vec 1) 1 0 32 0) <|
      .seq (.tileMap (.vec 2) .add [.vec 0, .vec 1] 1) <|
           (.storeTileTail (.vec 2) 2 0 32)

omit [OpLean.Lang.HwFp] in
theorem tailVecAddU32Rdna3_wf : tailVecAddU32Rdna3HK.wfForRefinement 1 32 = true := by decide

def tailVecAddU32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost tailVecAddU32Rdna3HK (fun _ => m)).hbmTotalElems) (fun _ => 1)

omit [OpLean.Lang.HwFp] in
theorem tailVecAddU32Rdna3_complexity_spec : tailVecAddU32Rdna3Prop := by
  refine ⟨96, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, tailVecAddU32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.maxCost,
    HardwareCost.repeatN, HardwareCost.zero]
  try omega
  try decide

def tailVecAddU32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel tailVecAddU32Rdna3HK emptyAbs (by decide) (by decide) (by decide) (by decide)
    tailVecAddU32Rdna3Prop tailVecAddU32Rdna3_complexity_spec

theorem tailVecAddU32Rdna3_bv_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches tailVecAddU32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 32 + 32) < 2 ^ 32) :
    ∃ stF : BvWaveState 32,
      BvCfgExec tailVecAddU32Rdna3Verified.compiled
        (abiInitBvWaveState 32 tailVecAddU32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ l : Fin 32, wgX * 32 + l.val < (u32s 0).toNat →
        stF.hbm (hElemAddr64 (ptrs 2) wgX 32 0 l.val) =
          hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val) +
            hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 l.val)) ∧
      (∀ a : BitVec 64,
        (∀ l : Fin 32, wgX * 32 + l.val < (u32s 0).toNat →
          a ≠ hElemAddr64 (ptrs 2) wgX 32 0 l.val) →
        stF.hbm a = hbmInit a) := by
  let N := (u32s 0).toNat
  let Q : HWaveState 32 → Prop := fun hst =>
    (∀ l : Fin 32, wgX * 32 + l.val < N →
      hst.hbm (hElemAddr64 (ptrs 2) wgX 32 0 l.val) =
        hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val) +
          hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 l.val)) ∧
    (∀ a : BitVec 64, (∀ l : Fin 32, wgX * 32 + l.val < N → a ≠ hElemAddr64 (ptrs 2) wgX 32 0 l.val) →
      hst.hbm a = hbmInit a)
  have hExec : HExecWP tailVecAddU32Rdna3HK 0 tailVecAddU32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ => 0#32 } Q := by
    dsimp only [tailVecAddU32Rdna3HK]; apply HExecWP.parGrid; h_wp
    have hInj := @suiteElemAddr64_inj 32 (ptrs 2) wgX 32 0 hBound
    refine ⟨?_, ?_⟩
    · intro l hlt
      dsimp only [N, HKernel.ctaThreads] at hlt ⊢
      rw [tailWriteHbm_inBounds (W := 32) hbmInit (ptrs 2) wgX 32 (u32s 0).toNat 0 _ hInj l hlt]
      simp [TileReg.vec, hSetReg, evalHMapWord, lowerMapOp, bvEvalValuOp,
        dite_eq_left_of_eq_true (eq_true l.isLt), hlt]
    · intro a hoob
      dsimp only [N] at hoob ⊢
      exact tailWriteHbm_oob hbmInit (ptrs 2) wgX 32 (u32s 0).toNat 0 _ a hoob
  obtain ⟨stF, hBv, _, hmHbm, _, _, hQ⟩ :=
    lowerHKernel_refines_bvCfgExec_wp tailVecAddU32Rdna3HK tailVecAddU32Rdna3Verified rfl
      (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hBv, fun l hlt => by simpa [hmHbm, Q, N] using hQ.1 l hlt,
    fun a hoob => by simpa [hmHbm, Q, N] using hQ.2 a hoob⟩

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
theorem tailVecAddU32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized tailVecAddU32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt tailVecAddU32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)

-- ---------------------------------------------------------------------------
-- 18. tailFmaAxpyFp32Rdna3
-- ---------------------------------------------------------------------------
def tailFmaAxpyFp32Rdna3HK : HKernel where
  name := "tail_fma_axpy_fp32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors := mkCondTensors3
  u32Params := ["N"]
  smemTiles := []
  minWaves := 1
  blockDim := (32, 1, 1)
  body :=
    .parGrid "tail_grid" [.const 1, .const 1] 1 <|
      .seq (.loadTileTail (.vec 0) 0 0 32 0) <|
      .seq (.loadTileTail (.vec 1) 1 0 32 0) <|
      .seq (.loadTileTail (.vec 2) 2 0 32 0) <|
      .seq (.tileMap (.vec 3) .fma [.vec 0, .vec 1, .vec 2] 1) <|
           (.storeTileTail (.vec 3) 3 0 32)

omit [OpLean.Lang.HwFp] in
theorem tailFmaAxpyFp32Rdna3_wf : tailFmaAxpyFp32Rdna3HK.wfForRefinement 1 32 = true := by decide

def tailFmaAxpyFp32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost tailFmaAxpyFp32Rdna3HK (fun _ => m)).hbmTotalElems) (fun _ => 1)

omit [OpLean.Lang.HwFp] in
theorem tailFmaAxpyFp32Rdna3_complexity_spec : tailFmaAxpyFp32Rdna3Prop := by
  refine ⟨128, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, tailFmaAxpyFp32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.maxCost,
    HardwareCost.repeatN, HardwareCost.zero]
  try omega
  try decide

def tailFmaAxpyFp32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel tailFmaAxpyFp32Rdna3HK emptyAbs (by decide) (by decide) (by decide) (by decide)
    tailFmaAxpyFp32Rdna3Prop tailFmaAxpyFp32Rdna3_complexity_spec

theorem tailFmaAxpyFp32Rdna3_bv_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches tailFmaAxpyFp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 32 + 32) < 2 ^ 32) :
    ∃ stF : BvWaveState 32,
      BvCfgExec tailFmaAxpyFp32Rdna3Verified.compiled
        (abiInitBvWaveState 32 tailFmaAxpyFp32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ l : Fin 32, wgX * 32 + l.val < (u32s 0).toNat →
        stF.hbm (hElemAddr64 (ptrs 3) wgX 32 0 l.val) =
          f32Fma (hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val))
                         (hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 l.val))
                 (hbmInit (hElemAddr64 (ptrs 2) wgX 32 0 l.val))) ∧
      (∀ a : BitVec 64,
        (∀ l : Fin 32, wgX * 32 + l.val < (u32s 0).toNat →
          a ≠ hElemAddr64 (ptrs 3) wgX 32 0 l.val) →
        stF.hbm a = hbmInit a) := by
  let N := (u32s 0).toNat
  let Q : HWaveState 32 → Prop := fun hst =>
    (∀ l : Fin 32, wgX * 32 + l.val < N →
      hst.hbm (hElemAddr64 (ptrs 3) wgX 32 0 l.val) =
        f32Fma (hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val))
                       (hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 l.val))
               (hbmInit (hElemAddr64 (ptrs 2) wgX 32 0 l.val))) ∧
    (∀ a : BitVec 64, (∀ l : Fin 32, wgX * 32 + l.val < N → a ≠ hElemAddr64 (ptrs 3) wgX 32 0 l.val) →
      hst.hbm a = hbmInit a)
  have hExec : HExecWP tailFmaAxpyFp32Rdna3HK 0 tailFmaAxpyFp32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ => 0#32 } Q := by
    dsimp only [tailFmaAxpyFp32Rdna3HK]; apply HExecWP.parGrid; h_wp
    have hInj := @suiteElemAddr64_inj 32 (ptrs 3) wgX 32 0 hBound
    refine ⟨?_, ?_⟩
    · intro l hlt
      dsimp only [N, HKernel.ctaThreads] at hlt ⊢
      rw [tailWriteHbm_inBounds (W := 32) hbmInit (ptrs 3) wgX 32 (u32s 0).toNat 0 _ hInj l hlt]
      simp [TileReg.vec, hSetReg, evalHMapWord, lowerMapOp, bvEvalValuOp, Option.getD_some,
        dite_eq_left_of_eq_true (eq_true l.isLt), hlt]
    · intro a hoob
      dsimp only [N] at hoob ⊢
      exact tailWriteHbm_oob hbmInit (ptrs 3) wgX 32 (u32s 0).toNat 0 _ a hoob
  obtain ⟨stF, hBv, _, hmHbm, _, _, hQ⟩ :=
    lowerHKernel_refines_bvCfgExec_wp tailFmaAxpyFp32Rdna3HK tailFmaAxpyFp32Rdna3Verified rfl
      (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hBv, fun l hlt => by simpa [hmHbm, Q, N] using hQ.1 l hlt,
    fun a hoob => by simpa [hmHbm, Q, N] using hQ.2 a hoob⟩

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
theorem tailFmaAxpyFp32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized tailFmaAxpyFp32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt tailFmaAxpyFp32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)

-- ---------------------------------------------------------------------------
-- 19. tailBiasReluFp32Rdna3
-- ---------------------------------------------------------------------------
def tailBiasReluFp32Rdna3HK : HKernel where
  name := "tail_bias_relu_fp32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors := mkCondTensors3
  u32Params := ["N"]
  smemTiles := []
  minWaves := 1
  blockDim := (32, 1, 1)
  body :=
    .parGrid "tail_grid" [.const 1, .const 1] 1 <|
      .seq (.loadTileTail (.vec 0) 0 0 32 0) <|
      .seq (.loadTileTail (.vec 1) 1 0 32 0) <|
      .seq (.loadTileTail (.vec 2) 2 0 32 0) <|
      .seq (.tileMap (.vec 3) .fadd [.vec 0, .vec 1] 1) <|
      .seq (.tileMap (.vec 4) .fmax [.vec 3, .vec 2] 1) <|
           (.storeTileTail (.vec 4) 3 0 32)

omit [OpLean.Lang.HwFp] in
theorem tailBiasReluFp32Rdna3_wf : tailBiasReluFp32Rdna3HK.wfForRefinement 1 32 = true := by decide

def tailBiasReluFp32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost tailBiasReluFp32Rdna3HK (fun _ => m)).hbmTotalElems) (fun _ => 1)

omit [OpLean.Lang.HwFp] in
theorem tailBiasReluFp32Rdna3_complexity_spec : tailBiasReluFp32Rdna3Prop := by
  refine ⟨128, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, tailBiasReluFp32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.maxCost,
    HardwareCost.repeatN, HardwareCost.zero]
  try omega
  try decide

def tailBiasReluFp32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel tailBiasReluFp32Rdna3HK emptyAbs (by decide) (by decide) (by decide) (by decide)
    tailBiasReluFp32Rdna3Prop tailBiasReluFp32Rdna3_complexity_spec

theorem tailBiasReluFp32Rdna3_bv_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches tailBiasReluFp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 32 + 32) < 2 ^ 32) :
    ∃ stF : BvWaveState 32,
      BvCfgExec tailBiasReluFp32Rdna3Verified.compiled
        (abiInitBvWaveState 32 tailBiasReluFp32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ l : Fin 32, wgX * 32 + l.val < (u32s 0).toNat →
        stF.hbm (hElemAddr64 (ptrs 3) wgX 32 0 l.val) =
          f32Max (f32Add (hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val))
                         (hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 l.val)))
                 (hbmInit (hElemAddr64 (ptrs 2) wgX 32 0 l.val))) ∧
      (∀ a : BitVec 64,
        (∀ l : Fin 32, wgX * 32 + l.val < (u32s 0).toNat →
          a ≠ hElemAddr64 (ptrs 3) wgX 32 0 l.val) →
        stF.hbm a = hbmInit a) := by
  let N := (u32s 0).toNat
  let Q : HWaveState 32 → Prop := fun hst =>
    (∀ l : Fin 32, wgX * 32 + l.val < N →
      hst.hbm (hElemAddr64 (ptrs 3) wgX 32 0 l.val) =
        f32Max (f32Add (hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val))
                       (hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 l.val)))
               (hbmInit (hElemAddr64 (ptrs 2) wgX 32 0 l.val))) ∧
    (∀ a : BitVec 64, (∀ l : Fin 32, wgX * 32 + l.val < N → a ≠ hElemAddr64 (ptrs 3) wgX 32 0 l.val) →
      hst.hbm a = hbmInit a)
  have hExec : HExecWP tailBiasReluFp32Rdna3HK 0 tailBiasReluFp32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ => 0#32 } Q := by
    dsimp only [tailBiasReluFp32Rdna3HK]; apply HExecWP.parGrid; h_wp
    have hInj := @suiteElemAddr64_inj 32 (ptrs 3) wgX 32 0 hBound
    refine ⟨?_, ?_⟩
    · intro l hlt
      dsimp only [N, HKernel.ctaThreads] at hlt ⊢
      rw [tailWriteHbm_inBounds (W := 32) hbmInit (ptrs 3) wgX 32 (u32s 0).toNat 0 _ hInj l hlt]
      simp [TileReg.vec, hSetReg, evalHMapWord, lowerMapOp, bvEvalValuOp,
        dite_eq_left_of_eq_true (eq_true l.isLt), hlt]
    · intro a hoob
      dsimp only [N] at hoob ⊢
      exact tailWriteHbm_oob hbmInit (ptrs 3) wgX 32 (u32s 0).toNat 0 _ a hoob
  obtain ⟨stF, hBv, _, hmHbm, _, _, hQ⟩ :=
    lowerHKernel_refines_bvCfgExec_wp tailBiasReluFp32Rdna3HK tailBiasReluFp32Rdna3Verified rfl
      (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hBv, fun l hlt => by simpa [hmHbm, Q, N] using hQ.1 l hlt,
    fun a hoob => by simpa [hmHbm, Q, N] using hQ.2 a hoob⟩

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
theorem tailBiasReluFp32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized tailBiasReluFp32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt tailBiasReluFp32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)

-- ---------------------------------------------------------------------------
-- 20. tailDotReduceU32Rdna3
-- ---------------------------------------------------------------------------
def tailDotReduceU32Rdna3HK : HKernel where
  name := "tail_dot_reduce_u32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors := mkCondTensors2
  u32Params := ["N"]
  smemTiles := []
  minWaves := 1
  blockDim := (32, 1, 1)
  body :=
    .parGrid "tail_grid" [.const 1, .const 1] 1 <|
      .seq (.loadTileTail (.vec 0) 0 0 32 0) <|
      .seq (.loadTileTail (.vec 1) 1 0 32 0) <|
      .seq (.tileMap (.vec 2) .mul [.vec 0, .vec 1] 1) <|
      .seq (.tileReduce (.vec 3) (.vec 2) .sumU32 1 5) <|
           (.storeTileTail (.vec 3) 2 0 32)

omit [OpLean.Lang.HwFp] in
theorem tailDotReduceU32Rdna3_wf : tailDotReduceU32Rdna3HK.wfForRefinement 1 32 = true := by decide

def tailDotReduceU32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost tailDotReduceU32Rdna3HK (fun _ => m)).hbmTotalElems) (fun _ => 1)

omit [OpLean.Lang.HwFp] in
theorem tailDotReduceU32Rdna3_complexity_spec : tailDotReduceU32Rdna3Prop := by
  refine ⟨96, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, tailDotReduceU32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.maxCost,
    HardwareCost.zero]

def tailDotReduceU32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel tailDotReduceU32Rdna3HK emptyAbs (by decide) (by decide) (by decide) (by decide)
    tailDotReduceU32Rdna3Prop tailDotReduceU32Rdna3_complexity_spec

theorem tailDotReduceU32Rdna3_bv_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches tailDotReduceU32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 32 + 32) < 2 ^ 32) :
    ∃ stF : BvWaveState 32,
      BvCfgExec tailDotReduceU32Rdna3Verified.compiled
        (abiInitBvWaveState 32 tailDotReduceU32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ l : Fin 32, wgX * 32 + l.val < (u32s 0).toNat →
        stF.hbm (hElemAddr64 (ptrs 2) wgX 32 0 l.val) =
          BitVec.ofNat 32 ((List.range 32).foldl
            (fun s k => s + if wgX * 32 + k < (u32s 0).toNat then
              (hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 k) *
               hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 k)).toNat else 0) 0)) ∧
      (∀ a : BitVec 64,
        (∀ l : Fin 32, wgX * 32 + l.val < (u32s 0).toNat →
          a ≠ hElemAddr64 (ptrs 2) wgX 32 0 l.val) →
        stF.hbm a = hbmInit a) := by
  let N := (u32s 0).toNat
  let prodNat : Nat → Nat := fun k => if wgX * 32 + k < N then
    (hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 k) *
     hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 k)).toNat else 0
  let Q : HWaveState 32 → Prop := fun hst =>
    (∀ l : Fin 32, wgX * 32 + l.val < N →
      hst.hbm (hElemAddr64 (ptrs 2) wgX 32 0 l.val) =
        BitVec.ofNat 32 ((List.range 32).foldl (fun s k => s + prodNat k) 0)) ∧
    (∀ a : BitVec 64, (∀ l : Fin 32, wgX * 32 + l.val < N → a ≠ hElemAddr64 (ptrs 2) wgX 32 0 l.val) →
      hst.hbm a = hbmInit a)
  have hExec : HExecWP tailDotReduceU32Rdna3HK 0 tailDotReduceU32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ => 0#32 } Q := by
    dsimp only [tailDotReduceU32Rdna3HK]; apply HExecWP.parGrid; h_wp
    have hInj := @suiteElemAddr64_inj 32 (ptrs 2) wgX 32 0 hBound
    have hPow5 : (2 ^ 5 : Nat) = 32 := by decide
    refine ⟨?_, fun a hoob => ?_⟩
    · intro l hlt
      dsimp only [N, HKernel.ctaThreads] at hlt ⊢
      rw [tailWriteHbm_inBounds (W := 32) hbmInit (ptrs 2) wgX 32 (u32s 0).toNat 0 _ hInj l hlt]
      simp only [TileReg.vec, suiteSetReg_same, show max 1 5 = 5 by decide]
      rw [suiteButterflyTree_congr_lt .sumU32 _ (fun i => BitVec.ofNat 32 (prodNat i)) 5 ?hCon
            5 (le_refl 5) l.val (by rw [hPow5]; exact l.isLt),
          suiteButterflyU32_eq_ofNat_bSumNat prodNat 5 l.val,
          bSumNat_eq_range_sum prodNat 5 l.val (by omega), hPow5]
      · intro j hj
        have hj32 : j < 32 := by rw [← hPow5]; exact hj
        have hjMax : j < max 1 (32 * 1 * 1) := hj32
        simp only [HKernel.ctaThreads, hjMax, ↓reduceDIte, TileReg.vec, hSetReg,
          evalHMapWord, lowerMapOp, bvEvalValuOp,
          List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some, prodNat, N]
        by_cases hjm : wgX * 32 + j < (u32s 0).toNat
        · simp only [hjm, ↓reduceIte]
          rw [BitVec.ofNat_toNat]
          simp [beq_iff_eq]
        · simp [hjm]
    · dsimp only [N] at hoob ⊢
      exact tailWriteHbm_oob hbmInit (ptrs 2) wgX 32 (u32s 0).toNat 0 _ a hoob
  obtain ⟨stF, hBv, _, hmHbm, _, _, hQ⟩ :=
    lowerHKernel_refines_bvCfgExec_wp tailDotReduceU32Rdna3HK tailDotReduceU32Rdna3Verified rfl
      (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hBv, fun l hlt => by simpa [hmHbm, Q, prodNat, N] using hQ.1 l hlt,
    fun a hoob => by simpa [hmHbm, Q, N] using hQ.2 a hoob⟩

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
theorem tailDotReduceU32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized tailDotReduceU32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt tailDotReduceU32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)

def condAddOrMulU32Rdna3HK : HKernel where
  name := "cond_add_or_mul_u32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors := mkCondTensors2
  u32Params := ["mode", "n"]
  smemTiles := []
  minWaves := 1
  blockDim := (32, 1, 1)
  body :=
    .parGrid "cta" [.param "N"] 1 <|
      .seq (.loadTile (.vec 0) 0 32 1 .b32) <|
      .seq (.loadTile (.vec 1) 1 32 1 .b32) <|
      .seq (.condBranch "mode_branch" 0 (.tileMap (.vec 2) .add [.vec 0, .vec 1] 1) (.tileMap (.vec 2) .mul [.vec 0, .vec 1] 1)) <|
           (.storeTile (.vec 2) 2 32 1 .b32)

omit [OpLean.Lang.HwFp] in
theorem condAddOrMulU32Rdna3_wf : condAddOrMulU32Rdna3HK.wfForRefinement 1 32 = true := by decide

def condAddOrMulU32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost condAddOrMulU32Rdna3HK (fun _ => m)).hbmTotalElems) (fun m => m)

omit [OpLean.Lang.HwFp] in
theorem condAddOrMulU32Rdna3_complexity_spec : condAddOrMulU32Rdna3Prop := by
  refine ⟨96, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, condAddOrMulU32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.maxCost,
    HardwareCost.zero]
  try omega

def condAddOrMulU32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel condAddOrMulU32Rdna3HK emptyAbs (by decide) (by decide) (by decide) (by decide)
    condAddOrMulU32Rdna3Prop condAddOrMulU32Rdna3_complexity_spec

theorem condAddOrMulU32Rdna3_bv_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches condAddOrMulU32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 32 + 32) < 2 ^ 32) :
    ∃ stF : BvWaveState 32,
      BvCfgExec condAddOrMulU32Rdna3Verified.compiled
        (abiInitBvWaveState 32 condAddOrMulU32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 2) wgX 32 0 l.val) = (let x := hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val); let y := hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 l.val); if u32s 0 ≠ 0#32 then x + y else x * y) := by
  have hCta32 : condAddOrMulU32Rdna3HK.ctaThreads = 32 := rfl
  let Q : HWaveState 32 → Prop := fun st =>
    ∀ l : Fin 32, st.hbm (hElemAddr64 (ptrs 2) wgX 32 0 l.val) = (let x := hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val); let y := hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 l.val); if u32s 0 ≠ 0#32 then x + y else x * y)
  have hExec : HExecWP condAddOrMulU32Rdna3HK 0 condAddOrMulU32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ => 0#32 } Q := by
    dsimp only [condAddOrMulU32Rdna3HK]; h_wp
    · intro hMode l
      dsimp only [HKernel.ctaThreads] at *
      try rw [show max 1 (32 * 1 * 1) = 32 from rfl] at *
      have hInj := @suiteElemAddr64_inj 32 (ptrs 2) wgX 32 0 hBound
      rw [bvWriteLanes_eq_of_inj _ _ _ hInj l]
      simp [TileReg.vec, HKernel.ctaThreads, suiteSetReg_same, suiteSetReg_ne,
        evalHMapWord, lowerMapOp, bvEvalValuOp, hMode, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some]
    · intro hZero l
      dsimp only [HKernel.ctaThreads] at *
      try rw [show max 1 (32 * 1 * 1) = 32 from rfl] at *
      have hInj := @suiteElemAddr64_inj 32 (ptrs 2) wgX 32 0 hBound
      rw [bvWriteLanes_eq_of_inj _ _ _ hInj l]
      simp [TileReg.vec, HKernel.ctaThreads, suiteSetReg_same, suiteSetReg_ne,
        evalHMapWord, lowerMapOp, bvEvalValuOp, hZero, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some]
  obtain ⟨stF, hCfg, _, hmHbm, _, _, hQ⟩ :=
    lowerHKernel_refines_bvCfgExec_wp condAddOrMulU32Rdna3HK condAddOrMulU32Rdna3Verified
      rfl (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hCfg, fun l => by simpa [hmHbm] using hQ l⟩

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
theorem condAddOrMulU32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized condAddOrMulU32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt condAddOrMulU32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)

def condFaddOrFsubFp32Rdna3HK : HKernel where
  name := "cond_fadd_or_fsub_fp32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors := mkCondTensors2
  u32Params := ["mode", "n"]
  smemTiles := []
  minWaves := 1
  blockDim := (32, 1, 1)
  body :=
    .parGrid "cta" [.param "N"] 1 <|
      .seq (.loadTile (.vec 0) 0 32 1 .b32) <|
      .seq (.loadTile (.vec 1) 1 32 1 .b32) <|
      .seq (.condBranch "mode_branch" 0 (.tileMap (.vec 2) .fadd [.vec 0, .vec 1] 1) (.tileMap (.vec 2) .fsub [.vec 0, .vec 1] 1)) <|
           (.storeTile (.vec 2) 2 32 1 .b32)

omit [OpLean.Lang.HwFp] in
theorem condFaddOrFsubFp32Rdna3_wf : condFaddOrFsubFp32Rdna3HK.wfForRefinement 1 32 = true := by decide

def condFaddOrFsubFp32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost condFaddOrFsubFp32Rdna3HK (fun _ => m)).hbmTotalElems) (fun m => m)

omit [OpLean.Lang.HwFp] in
theorem condFaddOrFsubFp32Rdna3_complexity_spec : condFaddOrFsubFp32Rdna3Prop := by
  refine ⟨96, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, condFaddOrFsubFp32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.maxCost,
    HardwareCost.zero]
  try omega

def condFaddOrFsubFp32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel condFaddOrFsubFp32Rdna3HK emptyAbs (by decide) (by decide) (by decide) (by decide)
    condFaddOrFsubFp32Rdna3Prop condFaddOrFsubFp32Rdna3_complexity_spec

theorem condFaddOrFsubFp32Rdna3_bv_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches condFaddOrFsubFp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 32 + 32) < 2 ^ 32) :
    ∃ stF : BvWaveState 32,
      BvCfgExec condFaddOrFsubFp32Rdna3Verified.compiled
        (abiInitBvWaveState 32 condFaddOrFsubFp32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 2) wgX 32 0 l.val) = (let x := hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val); let y := hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 l.val); if u32s 0 ≠ 0#32 then f32Add x y else f32Sub x y) := by
  have hCta32 : condFaddOrFsubFp32Rdna3HK.ctaThreads = 32 := rfl
  let Q : HWaveState 32 → Prop := fun st =>
    ∀ l : Fin 32, st.hbm (hElemAddr64 (ptrs 2) wgX 32 0 l.val) = (let x := hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val); let y := hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 l.val); if u32s 0 ≠ 0#32 then f32Add x y else f32Sub x y)
  have hExec : HExecWP condFaddOrFsubFp32Rdna3HK 0 condFaddOrFsubFp32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ => 0#32 } Q := by
    dsimp only [condFaddOrFsubFp32Rdna3HK]; h_wp
    · intro hMode l
      dsimp only [HKernel.ctaThreads] at *
      try rw [show max 1 (32 * 1 * 1) = 32 from rfl] at *
      have hInj := @suiteElemAddr64_inj 32 (ptrs 2) wgX 32 0 hBound
      rw [bvWriteLanes_eq_of_inj _ _ _ hInj l]
      simp [TileReg.vec, HKernel.ctaThreads, suiteSetReg_same, suiteSetReg_ne,
        evalHMapWord, lowerMapOp, bvEvalValuOp, hMode, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some]
    · intro hZero l
      dsimp only [HKernel.ctaThreads] at *
      try rw [show max 1 (32 * 1 * 1) = 32 from rfl] at *
      have hInj := @suiteElemAddr64_inj 32 (ptrs 2) wgX 32 0 hBound
      rw [bvWriteLanes_eq_of_inj _ _ _ hInj l]
      simp [TileReg.vec, HKernel.ctaThreads, suiteSetReg_same, suiteSetReg_ne,
        evalHMapWord, lowerMapOp, bvEvalValuOp, hZero, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some]
  obtain ⟨stF, hCfg, _, hmHbm, _, _, hQ⟩ :=
    lowerHKernel_refines_bvCfgExec_wp condFaddOrFsubFp32Rdna3HK condFaddOrFsubFp32Rdna3Verified
      rfl (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hCfg, fun l => by simpa [hmHbm] using hQ l⟩

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
theorem condFaddOrFsubFp32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized condFaddOrFsubFp32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt condFaddOrFsubFp32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)

def condFmaOrFmulFp32Rdna3HK : HKernel where
  name := "cond_fma_or_fmul_fp32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors := mkCondTensors3
  u32Params := ["mode", "n"]
  smemTiles := []
  minWaves := 1
  blockDim := (32, 1, 1)
  body :=
    .parGrid "cta" [.param "N"] 1 <|
      .seq (.loadTile (.vec 0) 0 32 1 .b32) <|
      .seq (.loadTile (.vec 1) 1 32 1 .b32) <|
      .seq (.loadTile (.vec 2) 2 32 1 .b32) <|
      .seq (.condBranch "mode_branch" 0 (.tileMap (.vec 3) .fma [.vec 0, .vec 1, .vec 2] 1) (.tileMap (.vec 3) .fmul [.vec 0, .vec 1] 1)) <|
           (.storeTile (.vec 3) 3 32 1 .b32)

omit [OpLean.Lang.HwFp] in
theorem condFmaOrFmulFp32Rdna3_wf : condFmaOrFmulFp32Rdna3HK.wfForRefinement 1 32 = true := by decide

def condFmaOrFmulFp32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost condFmaOrFmulFp32Rdna3HK (fun _ => m)).hbmTotalElems) (fun m => m)

omit [OpLean.Lang.HwFp] in
theorem condFmaOrFmulFp32Rdna3_complexity_spec : condFmaOrFmulFp32Rdna3Prop := by
  refine ⟨128, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, condFmaOrFmulFp32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.maxCost,
    HardwareCost.zero]
  try omega

def condFmaOrFmulFp32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel condFmaOrFmulFp32Rdna3HK emptyAbs (by decide) (by decide) (by decide) (by decide)
    condFmaOrFmulFp32Rdna3Prop condFmaOrFmulFp32Rdna3_complexity_spec

theorem condFmaOrFmulFp32Rdna3_bv_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches condFmaOrFmulFp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 32 + 32) < 2 ^ 32) :
    ∃ stF : BvWaveState 32,
      BvCfgExec condFmaOrFmulFp32Rdna3Verified.compiled
        (abiInitBvWaveState 32 condFmaOrFmulFp32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 3) wgX 32 0 l.val) = (let x := hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val); let w := hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 l.val); let b := hbmInit (hElemAddr64 (ptrs 2) wgX 32 0 l.val); if u32s 0 ≠ 0#32 then f32Fma x w b else f32Mul x w) := by
  have hCta32 : condFmaOrFmulFp32Rdna3HK.ctaThreads = 32 := rfl
  let Q : HWaveState 32 → Prop := fun st =>
    ∀ l : Fin 32, st.hbm (hElemAddr64 (ptrs 3) wgX 32 0 l.val) = (let x := hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val); let w := hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 l.val); let b := hbmInit (hElemAddr64 (ptrs 2) wgX 32 0 l.val); if u32s 0 ≠ 0#32 then f32Fma x w b else f32Mul x w)
  have hExec : HExecWP condFmaOrFmulFp32Rdna3HK 0 condFmaOrFmulFp32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ => 0#32 } Q := by
    dsimp only [condFmaOrFmulFp32Rdna3HK]; h_wp
    · intro hMode l
      dsimp only [HKernel.ctaThreads] at *
      try rw [show max 1 (32 * 1 * 1) = 32 from rfl] at *
      have hInj := @suiteElemAddr64_inj 32 (ptrs 3) wgX 32 0 hBound
      rw [bvWriteLanes_eq_of_inj _ _ _ hInj l]
      simp [TileReg.vec, HKernel.ctaThreads, suiteSetReg_same, suiteSetReg_ne,
        evalHMapWord, lowerMapOp, bvEvalValuOp, hMode, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some]
    · intro hZero l
      dsimp only [HKernel.ctaThreads] at *
      try rw [show max 1 (32 * 1 * 1) = 32 from rfl] at *
      have hInj := @suiteElemAddr64_inj 32 (ptrs 3) wgX 32 0 hBound
      rw [bvWriteLanes_eq_of_inj _ _ _ hInj l]
      simp [TileReg.vec, HKernel.ctaThreads, suiteSetReg_same, suiteSetReg_ne,
        evalHMapWord, lowerMapOp, bvEvalValuOp, hZero, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some]
  obtain ⟨stF, hCfg, _, hmHbm, _, _, hQ⟩ :=
    lowerHKernel_refines_bvCfgExec_wp condFmaOrFmulFp32Rdna3HK condFmaOrFmulFp32Rdna3Verified
      rfl (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hCfg, fun l => by simpa [hmHbm] using hQ l⟩

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
theorem condFmaOrFmulFp32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized condFmaOrFmulFp32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt condFmaOrFmulFp32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)

def condReluOrPassFp32Rdna3HK : HKernel where
  name := "cond_relu_or_pass_fp32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors := mkCondTensors2
  u32Params := ["mode", "n"]
  smemTiles := []
  minWaves := 1
  blockDim := (32, 1, 1)
  body :=
    .parGrid "cta" [.param "N"] 1 <|
      .seq (.loadTile (.vec 0) 0 32 1 .b32) <|
      .seq (.loadTile (.vec 1) 1 32 1 .b32) <|
      .seq (.condBranch "mode_branch" 0 (.tileMap (.vec 2) .fmax [.vec 0, .vec 1] 1) (.tileMap (.vec 2) .mov [.vec 0] 1)) <|
           (.storeTile (.vec 2) 2 32 1 .b32)

omit [OpLean.Lang.HwFp] in
theorem condReluOrPassFp32Rdna3_wf : condReluOrPassFp32Rdna3HK.wfForRefinement 1 32 = true := by decide

def condReluOrPassFp32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost condReluOrPassFp32Rdna3HK (fun _ => m)).hbmTotalElems) (fun m => m)

omit [OpLean.Lang.HwFp] in
theorem condReluOrPassFp32Rdna3_complexity_spec : condReluOrPassFp32Rdna3Prop := by
  refine ⟨96, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, condReluOrPassFp32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.maxCost,
    HardwareCost.zero]
  try omega

def condReluOrPassFp32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel condReluOrPassFp32Rdna3HK emptyAbs (by decide) (by decide) (by decide) (by decide)
    condReluOrPassFp32Rdna3Prop condReluOrPassFp32Rdna3_complexity_spec

theorem condReluOrPassFp32Rdna3_bv_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches condReluOrPassFp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 32 + 32) < 2 ^ 32) :
    ∃ stF : BvWaveState 32,
      BvCfgExec condReluOrPassFp32Rdna3Verified.compiled
        (abiInitBvWaveState 32 condReluOrPassFp32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 2) wgX 32 0 l.val) = (let x := hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val); let z := hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 l.val); if u32s 0 ≠ 0#32 then f32Max x z else x) := by
  have hCta32 : condReluOrPassFp32Rdna3HK.ctaThreads = 32 := rfl
  let Q : HWaveState 32 → Prop := fun st =>
    ∀ l : Fin 32, st.hbm (hElemAddr64 (ptrs 2) wgX 32 0 l.val) = (let x := hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val); let z := hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 l.val); if u32s 0 ≠ 0#32 then f32Max x z else x)
  have hExec : HExecWP condReluOrPassFp32Rdna3HK 0 condReluOrPassFp32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ => 0#32 } Q := by
    dsimp only [condReluOrPassFp32Rdna3HK]; h_wp
    · intro hMode l
      dsimp only [HKernel.ctaThreads] at *
      try rw [show max 1 (32 * 1 * 1) = 32 from rfl] at *
      have hInj := @suiteElemAddr64_inj 32 (ptrs 2) wgX 32 0 hBound
      rw [bvWriteLanes_eq_of_inj _ _ _ hInj l]
      simp [TileReg.vec, HKernel.ctaThreads, suiteSetReg_same, suiteSetReg_ne,
        evalHMapWord, lowerMapOp, bvEvalValuOp, hMode, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some]
    · intro hZero l
      dsimp only [HKernel.ctaThreads] at *
      try rw [show max 1 (32 * 1 * 1) = 32 from rfl] at *
      have hInj := @suiteElemAddr64_inj 32 (ptrs 2) wgX 32 0 hBound
      rw [bvWriteLanes_eq_of_inj _ _ _ hInj l]
      simp [TileReg.vec, HKernel.ctaThreads, suiteSetReg_same, suiteSetReg_ne,
        evalHMapWord, lowerMapOp, bvEvalValuOp, hZero, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.getD_some]
  obtain ⟨stF, hCfg, _, hmHbm, _, _, hQ⟩ :=
    lowerHKernel_refines_bvCfgExec_wp condReluOrPassFp32Rdna3HK condReluOrPassFp32Rdna3Verified
      rfl (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hCfg, fun l => by simpa [hmHbm] using hQ l⟩

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
theorem condReluOrPassFp32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized condReluOrPassFp32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt condReluOrPassFp32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)


end OpLean.High.Suite
