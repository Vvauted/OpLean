/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.SuiteAuto

/-!
# StrongIR Verified Kernel Suite IV: Multi-Wave `2/4/8`-Wavefront Schedule-Universal Kernels (`OpLean.High.SuiteMultiWave`)

Eight independent multi-wave cooperative kernels (`NW ∈ {2, 4, 8}`, i.e. `64`, `128`, `256` threads)
verified across **all `NW!` wave interleavings** (`BvWgExec`) and certified to fallthrough-elided
ELF64 `.co` bytes (`VerticalElfCoCertOptimized`):
25. `wg2WaveAddU32Rdna3` (2 waves = 64 threads, `2!` schedules)
26. `wg2WaveSumReduceU32Rdna3` (2 waves = 64 threads, 6-stage LDS butterfly)
27. `wg4WaveDotReduceU32Rdna3` (4 waves = 128 threads, `4! = 24` schedules, 7-stage LDS butterfly)
28. `wg4WaveBiasReluFp32Rdna3` (4 waves = 128 threads, fused Bias + ReLU)
29. `wg4WaveCondReduceU32Rdna3` (4 waves = 128 threads, `.condBranch` + 7-stage LDS butterfly)
30. `wg8WaveAxpyFp32Rdna3` (8 waves = 256 threads, `8! = 40,320` schedules, FMA AXPY)
31. `wg8WaveSumReduceU32Rdna3` (8 waves = 256 threads, `8! = 40,320` schedules, 8-stage LDS butterfly)
32. `wg8WaveCondDotOrSumFp32Rdna3` (8 waves = 256 threads, `8! = 40,320` schedules, `.condBranch` + 8-stage FP32 butterfly dot vs sum)
-/

@[expose] public section

namespace OpLean.High.Suite

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High

variable [OpLean.Lang.HwFp]

def wg2WaveAddU32Rdna3HK : HKernel where
  name := "wg2_wave_add_u32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors := mkCondTensors2
  u32Params := ["n"]
  smemTiles := []
  minWaves := 2
  blockDim := (64, 1, 1)
  body :=
    .parGrid "cta" [.param "N"] 2 <|
      .seq (.loadTile (.vec 0) 0 64 1 .b32) <|
      .seq (.loadTile (.vec 1) 1 64 1 .b32) <|
      .seq (.tileMap (.vec 2) .add [.vec 0, .vec 1] 1) <|
           (.storeTile (.vec 2) 2 64 1 .b32)

omit [OpLean.Lang.HwFp] in
theorem wg2WaveAddU32Rdna3_wf : wg2WaveAddU32Rdna3HK.wfForRefinement 2 32 = true := by decide

def wg2WaveAddU32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost wg2WaveAddU32Rdna3HK (fun _ => m)).hbmTotalElems) (fun m => m)

omit [OpLean.Lang.HwFp] in
theorem wg2WaveAddU32Rdna3_complexity_spec : wg2WaveAddU32Rdna3Prop := by
  refine ⟨384, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, wg2WaveAddU32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.zero]
  try omega

def wg2WaveAddU32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel wg2WaveAddU32Rdna3HK emptyAbs (by decide) (by decide) (by decide) (by decide)
    wg2WaveAddU32Rdna3Prop wg2WaveAddU32Rdna3_complexity_spec

theorem wg2WaveAddU32Rdna3_wg_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches wg2WaveAddU32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 64 + 64) < 2 ^ 32) :
    ∃ stF : BvWorkgroupState 2 32,
      BvWgExec wg2WaveAddU32Rdna3Verified.compiled
        (abiInitBvWorkgroupState 2 32 wg2WaveAddU32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∀ w : Fin 2, ∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 2) wgX 64 0 (w.val * 32 + l.val)) = (hbmInit (hElemAddr64 (ptrs 0) wgX 64 0 (w.val * 32 + l.val)) + hbmInit (hElemAddr64 (ptrs 1) wgX 64 0 (w.val * 32 + l.val))) := by
  let Q : HWgState 2 32 → Prop := fun st =>
    ∀ w : Fin 2, ∀ l : Fin 32,
      st.hbm (hElemAddr64 (ptrs 2) wgX 64 0 (w.val * 32 + l.val)) = (hbmInit (hElemAddr64 (ptrs 0) wgX 64 0 (w.val * 32 + l.val)) + hbmInit (hElemAddr64 (ptrs 1) wgX 64 0 (w.val * 32 + l.val)))
  have hExec : HWgExec wg2WaveAddU32Rdna3HK 2 32 0 wg2WaveAddU32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ _ => 0#32 } Q := by
    dsimp only [wg2WaveAddU32Rdna3HK]; h_wg_wp
    intro outHbm hOut _ w l
    have hOut' := hOut w l
    simp only [TileReg.vec, suiteSetWgReg_same, suiteSetWgReg_ne, evalHMapWord, lowerMapOp,
      bvEvalValuOp, List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some] at hOut'
    simpa [TileReg.vec, suiteSetWgReg_same, suiteSetWgReg_ne, evalHMapWord, lowerMapOp,
      bvEvalValuOp] using hOut'
  obtain ⟨stF, hWgExec, _, hmF, hQ⟩ :=
    lowerHKernel_refines_bvWgExec wg2WaveAddU32Rdna3HK wg2WaveAddU32Rdna3Verified rfl wg2WaveAddU32Rdna3_wf
      ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hWgExec, fun w l => by simpa [hmF.hbm_eq] using hQ w l⟩

omit [OpLean.Lang.HwFp] in
theorem wg2WaveAddU32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized wg2WaveAddU32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt wg2WaveAddU32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)

def wg4WaveBiasReluFp32Rdna3HK : HKernel where
  name := "wg4_wave_bias_relu_fp32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors := mkCondTensors3
  u32Params := ["n"]
  smemTiles := []
  minWaves := 4
  blockDim := (128, 1, 1)
  body :=
    .parGrid "cta" [.param "N"] 4 <|
      .seq (.loadTile (.vec 0) 0 128 1 .b32) <|
      .seq (.loadTile (.vec 1) 1 128 1 .b32) <|
      .seq (.loadTile (.vec 2) 2 128 1 .b32) <|
      .seq (.tileMap (.vec 3) .fadd [.vec 0, .vec 1] 1) <|
      .seq (.tileMap (.vec 4) .fmax [.vec 3, .vec 2] 1) <|
           (.storeTile (.vec 4) 3 128 1 .b32)

omit [OpLean.Lang.HwFp] in
theorem wg4WaveBiasReluFp32Rdna3_wf : wg4WaveBiasReluFp32Rdna3HK.wfForRefinement 4 32 = true := by decide

def wg4WaveBiasReluFp32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost wg4WaveBiasReluFp32Rdna3HK (fun _ => m)).hbmTotalElems) (fun m => m)

omit [OpLean.Lang.HwFp] in
theorem wg4WaveBiasReluFp32Rdna3_complexity_spec : wg4WaveBiasReluFp32Rdna3Prop := by
  refine ⟨2048, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, wg4WaveBiasReluFp32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.zero]
  try omega

def wg4WaveBiasReluFp32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel wg4WaveBiasReluFp32Rdna3HK emptyAbs (by decide) (by decide) (by decide) (by decide)
    wg4WaveBiasReluFp32Rdna3Prop wg4WaveBiasReluFp32Rdna3_complexity_spec

theorem wg4WaveBiasReluFp32Rdna3_wg_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches wg4WaveBiasReluFp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 128 + 128) < 2 ^ 32) :
    ∃ stF : BvWorkgroupState 4 32,
      BvWgExec wg4WaveBiasReluFp32Rdna3Verified.compiled
        (abiInitBvWorkgroupState 4 32 wg4WaveBiasReluFp32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∀ w : Fin 4, ∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 3) wgX 128 0 (w.val * 32 + l.val)) = (f32Max (f32Add (hbmInit (hElemAddr64 (ptrs 0) wgX 128 0 (w.val * 32 + l.val))) (hbmInit (hElemAddr64 (ptrs 1) wgX 128 0 (w.val * 32 + l.val)))) (hbmInit (hElemAddr64 (ptrs 2) wgX 128 0 (w.val * 32 + l.val)))) := by
  let Q : HWgState 4 32 → Prop := fun st =>
    ∀ w : Fin 4, ∀ l : Fin 32,
      st.hbm (hElemAddr64 (ptrs 3) wgX 128 0 (w.val * 32 + l.val)) = (f32Max (f32Add (hbmInit (hElemAddr64 (ptrs 0) wgX 128 0 (w.val * 32 + l.val))) (hbmInit (hElemAddr64 (ptrs 1) wgX 128 0 (w.val * 32 + l.val)))) (hbmInit (hElemAddr64 (ptrs 2) wgX 128 0 (w.val * 32 + l.val))))
  have hExec : HWgExec wg4WaveBiasReluFp32Rdna3HK 4 32 0 wg4WaveBiasReluFp32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ _ => 0#32 } Q := by
    dsimp only [wg4WaveBiasReluFp32Rdna3HK]; h_wg_wp
    intro outHbm hOut _ w l
    have hOut' := hOut w l
    simp only [TileReg.vec, suiteSetWgReg_same, suiteSetWgReg_ne, evalHMapWord, lowerMapOp,
      bvEvalValuOp, List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some] at hOut'
    simpa [TileReg.vec, suiteSetWgReg_same, suiteSetWgReg_ne, evalHMapWord, lowerMapOp,
      bvEvalValuOp] using hOut'
  obtain ⟨stF, hWgExec, _, hmF, hQ⟩ :=
    lowerHKernel_refines_bvWgExec wg4WaveBiasReluFp32Rdna3HK wg4WaveBiasReluFp32Rdna3Verified rfl wg4WaveBiasReluFp32Rdna3_wf
      ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hWgExec, fun w l => by simpa [hmF.hbm_eq] using hQ w l⟩

omit [OpLean.Lang.HwFp] in
theorem wg4WaveBiasReluFp32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized wg4WaveBiasReluFp32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt wg4WaveBiasReluFp32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)

def wg8WaveAxpyFp32Rdna3HK : HKernel where
  name := "wg8_wave_axpy_fp32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors := mkCondTensors3
  u32Params := ["n"]
  smemTiles := []
  minWaves := 8
  blockDim := (256, 1, 1)
  body :=
    .parGrid "cta" [.param "N"] 8 <|
      .seq (.loadTile (.vec 0) 0 256 1 .b32) <|
      .seq (.loadTile (.vec 1) 1 256 1 .b32) <|
      .seq (.loadTile (.vec 2) 2 256 1 .b32) <|
      .seq (.tileMap (.vec 3) .fma [.vec 0, .vec 1, .vec 2] 1) <|
           (.storeTile (.vec 3) 3 256 1 .b32)

omit [OpLean.Lang.HwFp] in
theorem wg8WaveAxpyFp32Rdna3_wf : wg8WaveAxpyFp32Rdna3HK.wfForRefinement 8 32 = true := by decide

def wg8WaveAxpyFp32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost wg8WaveAxpyFp32Rdna3HK (fun _ => m)).hbmTotalElems) (fun m => m)

omit [OpLean.Lang.HwFp] in
theorem wg8WaveAxpyFp32Rdna3_complexity_spec : wg8WaveAxpyFp32Rdna3Prop := by
  refine ⟨8192, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, wg8WaveAxpyFp32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.zero]
  try omega

def wg8WaveAxpyFp32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel wg8WaveAxpyFp32Rdna3HK emptyAbs (by decide) (by decide) (by decide) (by decide)
    wg8WaveAxpyFp32Rdna3Prop wg8WaveAxpyFp32Rdna3_complexity_spec

theorem wg8WaveAxpyFp32Rdna3_wg_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches wg8WaveAxpyFp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 256 + 256) < 2 ^ 32) :
    ∃ stF : BvWorkgroupState 8 32,
      BvWgExec wg8WaveAxpyFp32Rdna3Verified.compiled
        (abiInitBvWorkgroupState 8 32 wg8WaveAxpyFp32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∀ w : Fin 8, ∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 3) wgX 256 0 (w.val * 32 + l.val)) = (f32Fma (hbmInit (hElemAddr64 (ptrs 0) wgX 256 0 (w.val * 32 + l.val))) (hbmInit (hElemAddr64 (ptrs 1) wgX 256 0 (w.val * 32 + l.val))) (hbmInit (hElemAddr64 (ptrs 2) wgX 256 0 (w.val * 32 + l.val)))) := by
  let Q : HWgState 8 32 → Prop := fun st =>
    ∀ w : Fin 8, ∀ l : Fin 32,
      st.hbm (hElemAddr64 (ptrs 3) wgX 256 0 (w.val * 32 + l.val)) = (f32Fma (hbmInit (hElemAddr64 (ptrs 0) wgX 256 0 (w.val * 32 + l.val))) (hbmInit (hElemAddr64 (ptrs 1) wgX 256 0 (w.val * 32 + l.val))) (hbmInit (hElemAddr64 (ptrs 2) wgX 256 0 (w.val * 32 + l.val))))
  have hExec : HWgExec wg8WaveAxpyFp32Rdna3HK 8 32 0 wg8WaveAxpyFp32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ _ => 0#32 } Q := by
    dsimp only [wg8WaveAxpyFp32Rdna3HK]; h_wg_wp
    intro outHbm hOut _ w l
    have hOut' := hOut w l
    simp only [TileReg.vec, suiteSetWgReg_same, suiteSetWgReg_ne, evalHMapWord, lowerMapOp,
      bvEvalValuOp, List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some] at hOut'
    simpa [TileReg.vec, suiteSetWgReg_same, suiteSetWgReg_ne, evalHMapWord, lowerMapOp,
      bvEvalValuOp] using hOut'
  obtain ⟨stF, hWgExec, _, hmF, hQ⟩ :=
    lowerHKernel_refines_bvWgExec wg8WaveAxpyFp32Rdna3HK wg8WaveAxpyFp32Rdna3Verified rfl wg8WaveAxpyFp32Rdna3_wf
      ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hWgExec, fun w l => by simpa [hmF.hbm_eq] using hQ w l⟩

omit [OpLean.Lang.HwFp] in
theorem wg8WaveAxpyFp32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized wg8WaveAxpyFp32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt wg8WaveAxpyFp32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)

-- ---------------------------------------------------------------------------
-- 26. wg2WaveSumReduceU32Rdna3 (2 waves = 64 threads, 6-stage LDS butterfly)
-- ---------------------------------------------------------------------------
def wg2WaveSumReduceU32Rdna3HK : HKernel where
  name := "wg2_wave_sum_reduce_u32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors :=
    [ { name := "x", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := true }
    , { name := "y", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := false } ]
  u32Params := ["n"]
  smemTiles := []
  minWaves := 2
  blockDim := (64, 1, 1)
  body :=
    .parGrid "cta" [.param "N"] 2 <|
      .seq (.loadTile (.vec 0) 0 64 1 .b32) <|
      .seq (.tileReduce (.vec 1) (.vec 0) .sumU32 1 6) <|
           (.storeTile (.vec 1) 1 64 1 .b32)

omit [OpLean.Lang.HwFp] in
theorem wg2WaveSumReduceU32Rdna3_wf : wg2WaveSumReduceU32Rdna3HK.wfForRefinement 2 32 = true := by decide

def wg2WaveSumReduceU32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost wg2WaveSumReduceU32Rdna3HK (fun _ => m)).hbmTotalElems) (fun m => m)

omit [OpLean.Lang.HwFp] in
theorem wg2WaveSumReduceU32Rdna3_complexity_spec : wg2WaveSumReduceU32Rdna3Prop := by
  refine ⟨256, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, wg2WaveSumReduceU32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.maxCost,
    HardwareCost.zero]
  omega

def wg2WaveSumReduceU32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel wg2WaveSumReduceU32Rdna3HK emptyAbs
    (by decide) (by decide) (by decide) (by decide)
    wg2WaveSumReduceU32Rdna3Prop wg2WaveSumReduceU32Rdna3_complexity_spec

theorem wg2WaveSumReduceU32Rdna3_wg_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches wg2WaveSumReduceU32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 64 + 64) < 2 ^ 32) :
    ∃ stF : BvWorkgroupState 2 32,
      BvWgExec wg2WaveSumReduceU32Rdna3Verified.compiled
        (abiInitBvWorkgroupState 2 32 wg2WaveSumReduceU32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∀ w : Fin 2, ∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 1) wgX 64 0 (w.val * 32 + l.val)) =
          BitVec.ofNat 32 ((List.range 64).foldl
            (fun s j => s + (hbmInit (hElemAddr64 (ptrs 0) wgX 64 0 j)).toNat) 0) := by
  let expected := BitVec.ofNat 32 ((List.range 64).foldl
    (fun s j => s + (hbmInit (hElemAddr64 (ptrs 0) wgX 64 0 j)).toNat) 0)
  let Q : HWgState 2 32 → Prop := fun st =>
    ∀ w : Fin 2, ∀ l : Fin 32, st.hbm (hElemAddr64 (ptrs 1) wgX 64 0 (w.val * 32 + l.val)) = expected
  have hExec : HWgExec wg2WaveSumReduceU32Rdna3HK 2 32 0 wg2WaveSumReduceU32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ _ => 0#32 } Q := by
    dsimp only [wg2WaveSumReduceU32Rdna3HK]; h_wg_wp
    intro outHbm hOut _ w l
    have h64 : (2 ^ 6 : Nat) = 64 := by decide
    have hOut' := hOut w l
    simp only [TileReg.vec, suiteSetWgReg_same, show max 1 6 = 6 by decide] at hOut'
    rw [suiteButterflyTree_congr_lt .sumU32 _ (fun j => BitVec.ofNat 32 (hbmInit (hElemAddr64 (ptrs 0) wgX 64 0 j)).toNat) 6
      (fun j hj => by
        have hw2 : j / 32 < 2 := by omega
        have hdm : (j / 32) * 32 + j % 32 = j := by omega
        simp only [Nat.zero_lt_succ, hw2, ↓reduceDIte, show (2 * 32 : Nat) = 64 by decide,
          hdm, BitVec.ofNat_toNat, BitVec.setWidth_eq, BitVec.setWidth_eq]) 6 (by omega) (w.val * 32 + l.val) (by omega),
      suiteButterflyU32_eq_ofNat_bSumNat, bSumNat_eq_range_sum _ 6 (w.val * 32 + l.val) (by omega), h64] at hOut'
    exact hOut'
  obtain ⟨stF, hWgExec, _, hmF, hQ⟩ :=
    lowerHKernel_refines_bvWgExec wg2WaveSumReduceU32Rdna3HK wg2WaveSumReduceU32Rdna3Verified rfl
      wg2WaveSumReduceU32Rdna3_wf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hWgExec, fun w l => by simpa [hmF.hbm_eq, expected] using hQ w l⟩

omit [OpLean.Lang.HwFp] in
theorem wg2WaveSumReduceU32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized wg2WaveSumReduceU32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt wg2WaveSumReduceU32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)

-- ---------------------------------------------------------------------------
-- 27. wg4WaveDotReduceU32Rdna3 (4 waves = 128 threads, 7-stage LDS butterfly)
-- ---------------------------------------------------------------------------
def wg4WaveDotReduceU32Rdna3HK : HKernel where
  name := "wg4_wave_dot_reduce_u32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors := mkCondTensors2
  u32Params := ["n"]
  smemTiles := []
  minWaves := 4
  blockDim := (128, 1, 1)
  body :=
    .parGrid "cta" [.param "N"] 4 <|
      .seq (.loadTile (.vec 0) 0 128 1 .b32) <|
      .seq (.loadTile (.vec 1) 1 128 1 .b32) <|
      .seq (.tileMap (.vec 2) .mul [.vec 0, .vec 1] 1) <|
      .seq (.tileReduce (.vec 3) (.vec 2) .sumU32 1 7) <|
           (.storeTile (.vec 3) 2 128 1 .b32)

omit [OpLean.Lang.HwFp] in
theorem wg4WaveDotReduceU32Rdna3_wf : wg4WaveDotReduceU32Rdna3HK.wfForRefinement 4 32 = true := by decide

def wg4WaveDotReduceU32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost wg4WaveDotReduceU32Rdna3HK (fun _ => m)).hbmTotalElems) (fun m => m)

omit [OpLean.Lang.HwFp] in
theorem wg4WaveDotReduceU32Rdna3_complexity_spec : wg4WaveDotReduceU32Rdna3Prop := by
  refine ⟨1536, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, wg4WaveDotReduceU32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.maxCost,
    HardwareCost.zero]
  omega

def wg4WaveDotReduceU32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel wg4WaveDotReduceU32Rdna3HK emptyAbs
    (by decide) (by decide) (by decide) (by decide)
    wg4WaveDotReduceU32Rdna3Prop wg4WaveDotReduceU32Rdna3_complexity_spec

theorem wg4WaveDotReduceU32Rdna3_wg_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches wg4WaveDotReduceU32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 128 + 128) < 2 ^ 32) :
    ∃ stF : BvWorkgroupState 4 32,
      BvWgExec wg4WaveDotReduceU32Rdna3Verified.compiled
        (abiInitBvWorkgroupState 4 32 wg4WaveDotReduceU32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∀ w : Fin 4, ∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 2) wgX 128 0 (w.val * 32 + l.val)) =
          BitVec.ofNat 32 ((List.range 128).foldl
            (fun s j => s + (hbmInit (hElemAddr64 (ptrs 0) wgX 128 0 j) *
                             hbmInit (hElemAddr64 (ptrs 1) wgX 128 0 j)).toNat) 0) := by
  let dotNat : Nat → Nat := fun j =>
    (hbmInit (hElemAddr64 (ptrs 0) wgX 128 0 j) *
     hbmInit (hElemAddr64 (ptrs 1) wgX 128 0 j)).toNat
  let expected := BitVec.ofNat 32 ((List.range 128).foldl (fun s j => s + dotNat j) 0)
  let Q : HWgState 4 32 → Prop := fun st =>
    ∀ w : Fin 4, ∀ l : Fin 32, st.hbm (hElemAddr64 (ptrs 2) wgX 128 0 (w.val * 32 + l.val)) = expected
  have hExec : HWgExec wg4WaveDotReduceU32Rdna3HK 4 32 0 wg4WaveDotReduceU32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ _ => 0#32 } Q := by
    dsimp only [wg4WaveDotReduceU32Rdna3HK]; h_wg_wp
    intro outHbm hOut _ w l
    have h128 : (2 ^ 7 : Nat) = 128 := by decide
    have hOut' := hOut w l
    simp only [TileReg.vec, suiteSetWgReg_same, show max 1 7 = 7 by decide] at hOut'
    rw [suiteButterflyTree_congr_lt .sumU32 _ (fun j => BitVec.ofNat 32 (dotNat j)) 7
      (fun j hj => by
        have hw4 : j / 32 < 4 := by omega
        have hdm : (j / 32) * 32 + j % 32 = j := by omega
        simp only [Nat.zero_lt_succ, hw4, ↓reduceDIte, show (4 * 32 : Nat) = 128 by decide,
          suiteSetWgReg_same, suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 1),
          evalHMapWord, lowerMapOp, bvEvalValuOp, List.getElem?_cons_zero, List.getElem?_cons_succ,
          Option.getD_some, hdm, dotNat, BitVec.ofNat_toNat, BitVec.setWidth_eq, BitVec.setWidth_eq]) 7 (by omega) (w.val * 32 + l.val) (by omega),
      suiteButterflyU32_eq_ofNat_bSumNat, bSumNat_eq_range_sum _ 7 (w.val * 32 + l.val) (by omega), h128] at hOut'
    exact hOut'
  obtain ⟨stF, hWgExec, _, hmF, hQ⟩ :=
    lowerHKernel_refines_bvWgExec wg4WaveDotReduceU32Rdna3HK wg4WaveDotReduceU32Rdna3Verified rfl
      wg4WaveDotReduceU32Rdna3_wf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hWgExec, fun w l => by simpa [hmF.hbm_eq, expected, dotNat] using hQ w l⟩

omit [OpLean.Lang.HwFp] in
theorem wg4WaveDotReduceU32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized wg4WaveDotReduceU32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt wg4WaveDotReduceU32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)

-- ---------------------------------------------------------------------------
-- 29. wg4WaveCondReduceU32Rdna3 (4 waves = 128 threads, condBranch + 7-stage butterfly)
-- ---------------------------------------------------------------------------
def wg4WaveCondReduceU32Rdna3HK : HKernel where
  name := "wg4_wave_cond_reduce_u32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors := mkCondTensors2
  u32Params := ["mode", "n"]
  smemTiles := []
  minWaves := 4
  blockDim := (128, 1, 1)
  body :=
    .parGrid "cta" [.param "N"] 4 <|
      .seq (.loadTile (.vec 0) 0 128 1 .b32) <|
      .seq (.loadTile (.vec 1) 1 128 1 .b32) <|
      .seq (.condBranch "mode_branch" 0
              (.tileMap (.vec 2) .add [.vec 0, .vec 1] 1)
              (.tileMap (.vec 2) .xor [.vec 0, .vec 1] 1)) <|
      .seq (.tileReduce (.vec 3) (.vec 2) .sumU32 1 7) <|
           (.storeTile (.vec 3) 2 128 1 .b32)

omit [OpLean.Lang.HwFp] in
theorem wg4WaveCondReduceU32Rdna3_wf : wg4WaveCondReduceU32Rdna3HK.wfForRefinement 4 32 = true := by decide

def wg4WaveCondReduceU32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost wg4WaveCondReduceU32Rdna3HK (fun _ => m)).hbmTotalElems) (fun m => m)

omit [OpLean.Lang.HwFp] in
theorem wg4WaveCondReduceU32Rdna3_complexity_spec : wg4WaveCondReduceU32Rdna3Prop := by
  refine ⟨1536, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, wg4WaveCondReduceU32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.maxCost,
    HardwareCost.zero]
  omega

def wg4WaveCondReduceU32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel wg4WaveCondReduceU32Rdna3HK emptyAbs
    (by decide) (by decide) (by decide) (by decide)
    wg4WaveCondReduceU32Rdna3Prop wg4WaveCondReduceU32Rdna3_complexity_spec

theorem wg4WaveCondReduceU32Rdna3_wg_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches wg4WaveCondReduceU32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 128 + 128) < 2 ^ 32) :
    ∃ stF : BvWorkgroupState 4 32,
      BvWgExec wg4WaveCondReduceU32Rdna3Verified.compiled
        (abiInitBvWorkgroupState 4 32 wg4WaveCondReduceU32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∀ w : Fin 4, ∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 2) wgX 128 0 (w.val * 32 + l.val)) =
          let laneVal := fun j =>
            let xj := hbmInit (hElemAddr64 (ptrs 0) wgX 128 0 j)
            let yj := hbmInit (hElemAddr64 (ptrs 1) wgX 128 0 j)
            if u32s 0 ≠ 0#32 then (xj + yj).toNat else (xj ^^^ yj).toNat
          BitVec.ofNat 32 ((List.range 128).foldl (fun s j => s + laneVal j) 0) := by
  let laneVal : Nat → Nat := fun j =>
    let xj := hbmInit (hElemAddr64 (ptrs 0) wgX 128 0 j)
    let yj := hbmInit (hElemAddr64 (ptrs 1) wgX 128 0 j)
    if u32s 0 ≠ 0#32 then (xj + yj).toNat else (xj ^^^ yj).toNat
  let expected := BitVec.ofNat 32 ((List.range 128).foldl (fun s j => s + laneVal j) 0)
  let Q : HWgState 4 32 → Prop := fun st =>
    ∀ w : Fin 4, ∀ l : Fin 32, st.hbm (hElemAddr64 (ptrs 2) wgX 128 0 (w.val * 32 + l.val)) = expected
  have hExec : HWgExec wg4WaveCondReduceU32Rdna3HK 4 32 0 wg4WaveCondReduceU32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ _ => 0#32 } Q := by
    dsimp only [wg4WaveCondReduceU32Rdna3HK]; h_wg_wp
    · intro hMode outHbm hOut _ w l
      have h128 : (2 ^ 7 : Nat) = 128 := by decide
      have hOut' := hOut w l
      simp only [TileReg.vec, suiteSetWgReg_same, show max 1 7 = 7 by decide] at hOut'
      rw [suiteButterflyTree_congr_lt .sumU32 _ (fun j => BitVec.ofNat 32 (laneVal j)) 7
        (fun j hj => by
          have hw4 : j / 32 < 4 := by omega
          have hdm : (j / 32) * 32 + j % 32 = j := by omega
          simp only [Nat.zero_lt_succ, hw4, ↓reduceDIte, show (4 * 32 : Nat) = 128 by decide,
            suiteSetWgReg_same, suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 1),
            evalHMapWord, lowerMapOp, bvEvalValuOp, List.getElem?_cons_zero, List.getElem?_cons_succ,
            Option.getD_some, hdm, laneVal, hMode, ne_eq, not_false_eq_true, ↓reduceIte,
            BitVec.ofNat_toNat, BitVec.setWidth_eq, BitVec.setWidth_eq]) 7 (by omega) (w.val * 32 + l.val) (by omega),
        suiteButterflyU32_eq_ofNat_bSumNat, bSumNat_eq_range_sum _ 7 (w.val * 32 + l.val) (by omega), h128] at hOut'
      exact hOut'
    · intro hZero outHbm hOut _ w l
      have h128 : (2 ^ 7 : Nat) = 128 := by decide
      have hOut' := hOut w l
      simp only [TileReg.vec, suiteSetWgReg_same, show max 1 7 = 7 by decide] at hOut'
      rw [suiteButterflyTree_congr_lt .sumU32 _ (fun j => BitVec.ofNat 32 (laneVal j)) 7
        (fun j hj => by
          have hw4 : j / 32 < 4 := by omega
          have hdm : (j / 32) * 32 + j % 32 = j := by omega
          simp only [Nat.zero_lt_succ, hw4, ↓reduceDIte, show (4 * 32 : Nat) = 128 by decide,
            suiteSetWgReg_same, suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 1),
            evalHMapWord, lowerMapOp, bvEvalValuOp, List.getElem?_cons_zero, List.getElem?_cons_succ,
            Option.getD_some, hdm, laneVal, hZero, ne_eq, not_true_eq_false, ↓reduceIte,
            BitVec.ofNat_toNat, BitVec.setWidth_eq, BitVec.setWidth_eq]) 7 (by omega) (w.val * 32 + l.val) (by omega),
        suiteButterflyU32_eq_ofNat_bSumNat, bSumNat_eq_range_sum _ 7 (w.val * 32 + l.val) (by omega), h128] at hOut'
      exact hOut'
  obtain ⟨stF, hWgExec, _, hmF, hQ⟩ :=
    lowerHKernel_refines_bvWgExec wg4WaveCondReduceU32Rdna3HK wg4WaveCondReduceU32Rdna3Verified rfl
      wg4WaveCondReduceU32Rdna3_wf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hWgExec, fun w l => by simpa [hmF.hbm_eq, expected, laneVal] using hQ w l⟩

omit [OpLean.Lang.HwFp] in
theorem wg4WaveCondReduceU32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized wg4WaveCondReduceU32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt wg4WaveCondReduceU32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)

-- ---------------------------------------------------------------------------
-- 31. wg8WaveSumReduceU32Rdna3 (8 waves = 256 threads, 8-stage LDS butterfly)
-- ---------------------------------------------------------------------------
def wg8WaveSumReduceU32Rdna3HK : HKernel where
  name := "wg8_wave_sum_reduce_u32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors :=
    [ { name := "x", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := true }
    , { name := "y", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := false } ]
  u32Params := ["n"]
  smemTiles := []
  minWaves := 8
  blockDim := (256, 1, 1)
  body :=
    .parGrid "cta" [.param "N"] 8 <|
      .seq (.loadTile (.vec 0) 0 256 1 .b32) <|
      .seq (.tileReduce (.vec 1) (.vec 0) .sumU32 1 8) <|
           (.storeTile (.vec 1) 1 256 1 .b32)

omit [OpLean.Lang.HwFp] in
theorem wg8WaveSumReduceU32Rdna3_wf : wg8WaveSumReduceU32Rdna3HK.wfForRefinement 8 32 = true := by decide

def wg8WaveSumReduceU32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost wg8WaveSumReduceU32Rdna3HK (fun _ => m)).hbmTotalElems) (fun m => m)

omit [OpLean.Lang.HwFp] in
theorem wg8WaveSumReduceU32Rdna3_complexity_spec : wg8WaveSumReduceU32Rdna3Prop := by
  refine ⟨4096, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, wg8WaveSumReduceU32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.maxCost,
    HardwareCost.zero]
  omega

def wg8WaveSumReduceU32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel wg8WaveSumReduceU32Rdna3HK emptyAbs
    (by decide) (by decide) (by decide) (by decide)
    wg8WaveSumReduceU32Rdna3Prop wg8WaveSumReduceU32Rdna3_complexity_spec

theorem wg8WaveSumReduceU32Rdna3_wg_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches wg8WaveSumReduceU32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 256 + 256) < 2 ^ 32) :
    ∃ stF : BvWorkgroupState 8 32,
      BvWgExec wg8WaveSumReduceU32Rdna3Verified.compiled
        (abiInitBvWorkgroupState 8 32 wg8WaveSumReduceU32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∀ w : Fin 8, ∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 1) wgX 256 0 (w.val * 32 + l.val)) =
          BitVec.ofNat 32 ((List.range 256).foldl
            (fun s j => s + (hbmInit (hElemAddr64 (ptrs 0) wgX 256 0 j)).toNat) 0) := by
  let expected := BitVec.ofNat 32 ((List.range 256).foldl
    (fun s j => s + (hbmInit (hElemAddr64 (ptrs 0) wgX 256 0 j)).toNat) 0)
  let Q : HWgState 8 32 → Prop := fun st =>
    ∀ w : Fin 8, ∀ l : Fin 32, st.hbm (hElemAddr64 (ptrs 1) wgX 256 0 (w.val * 32 + l.val)) = expected
  have hExec : HWgExec wg8WaveSumReduceU32Rdna3HK 8 32 0 wg8WaveSumReduceU32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ _ => 0#32 } Q := by
    dsimp only [wg8WaveSumReduceU32Rdna3HK]; h_wg_wp
    intro outHbm hOut _ w l
    have h256 : (2 ^ 8 : Nat) = 256 := by decide
    have hOut' := hOut w l
    simp only [TileReg.vec, suiteSetWgReg_same, show max 1 8 = 8 by decide] at hOut'
    rw [suiteButterflyTree_congr_lt .sumU32 _ (fun j => BitVec.ofNat 32 (hbmInit (hElemAddr64 (ptrs 0) wgX 256 0 j)).toNat) 8
      (fun j hj => by
        have hw8 : j / 32 < 8 := by omega
        have hdm : (j / 32) * 32 + j % 32 = j := by omega
        simp only [Nat.zero_lt_succ, hw8, ↓reduceDIte, show (8 * 32 : Nat) = 256 by decide,
          hdm, BitVec.ofNat_toNat, BitVec.setWidth_eq, BitVec.setWidth_eq]) 8 (by omega) (w.val * 32 + l.val) (by omega),
      suiteButterflyU32_eq_ofNat_bSumNat, bSumNat_eq_range_sum _ 8 (w.val * 32 + l.val) (by omega), h256] at hOut'
    exact hOut'
  obtain ⟨stF, hWgExec, _, hmF, hQ⟩ :=
    lowerHKernel_refines_bvWgExec wg8WaveSumReduceU32Rdna3HK wg8WaveSumReduceU32Rdna3Verified rfl
      wg8WaveSumReduceU32Rdna3_wf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hWgExec, fun w l => by simpa [hmF.hbm_eq, expected] using hQ w l⟩

omit [OpLean.Lang.HwFp] in
theorem wg8WaveSumReduceU32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized wg8WaveSumReduceU32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt wg8WaveSumReduceU32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)

-- ---------------------------------------------------------------------------
-- 32. wg8WaveCondDotOrSumFp32Rdna3 (8 waves = 256 threads, .condBranch + 8-stage .sum FP32)
-- ---------------------------------------------------------------------------
def wg8WaveCondDotOrSumFp32Rdna3HK : HKernel where
  name := "wg8_wave_cond_dot_or_sum_fp32_rdna3"
  arch := "gfx1100"
  dimParams := ["N"]
  tensors := mkTensors2
  u32Params := ["mode", "n"]
  smemTiles := []
  minWaves := 8
  blockDim := (256, 1, 1)
  body :=
    .parGrid "cta" [.param "N"] 8 <|
      .seq (.loadTile (.vec 0) 0 256 1 .b32) <|
      .seq (.loadTile (.vec 1) 1 256 1 .b32) <|
      .seq (.condBranch "mode_branch" 0
              (.seq (.tileMap (.vec 2) .fmul [.vec 0, .vec 1] 1)
                    (.tileReduce (.vec 3) (.vec 2) .sum 1 8))
              (.tileReduce (.vec 3) (.vec 0) .sum 1 8)) <|
           (.storeTile (.vec 3) 2 256 1 .b32)

omit [OpLean.Lang.HwFp] in
theorem wg8WaveCondDotOrSumFp32Rdna3_wf : wg8WaveCondDotOrSumFp32Rdna3HK.wfForRefinement 8 32 = true := by decide

def wg8WaveCondDotOrSumFp32Rdna3Prop : Prop :=
  IsBigO_nat (fun m => (hKernelCost wg8WaveCondDotOrSumFp32Rdna3HK (fun _ => m)).hbmTotalElems) (fun m => m)

omit [OpLean.Lang.HwFp] in
theorem wg8WaveCondDotOrSumFp32Rdna3_complexity_spec : wg8WaveCondDotOrSumFp32Rdna3Prop := by
  refine ⟨16384, 0, by omega, fun m _ => ?_⟩
  simp [hKernelCost, wg8WaveCondDotOrSumFp32Rdna3HK, GDimExpr.eval, gridCtaCount, hStmtCost,
    HardwareCost.hbmTotalElems, HardwareCost.parN, HardwareCost.seq, HardwareCost.maxCost,
    HardwareCost.zero]
  omega

def wg8WaveCondDotOrSumFp32Rdna3Verified : VerifiedKernel :=
  compileToVerifiedKernel wg8WaveCondDotOrSumFp32Rdna3HK emptyAbs
    (by decide) (by decide) (by decide) (by decide)
    wg8WaveCondDotOrSumFp32Rdna3Prop wg8WaveCondDotOrSumFp32Rdna3_complexity_spec

theorem wg8WaveCondDotOrSumFp32Rdna3_wg_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches wg8WaveCondDotOrSumFp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 256 + 256) < 2 ^ 32) :
    ∃ stF : BvWorkgroupState 8 32,
      BvWgExec wg8WaveCondDotOrSumFp32Rdna3Verified.compiled
        (abiInitBvWorkgroupState 8 32 wg8WaveCondDotOrSumFp32Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∀ w : Fin 8, ∀ l : Fin 32,
        let xOf := fun j => hbmInit (hElemAddr64 (ptrs 0) wgX 256 0 j)
        let yOf := fun j => hbmInit (hElemAddr64 (ptrs 1) wgX 256 0 j)
        let prodOf := fun j => f32Mul (xOf j) (yOf j)
        let idx := w.val * 32 + l.val
        stF.hbm (hElemAddr64 (ptrs 2) wgX 256 0 idx) =
          if u32s 0 ≠ 0#32 then butterflyTree .sum prodOf 8 idx
          else butterflyTree .sum xOf 8 idx := by
  let xOf : Nat → BitVec 32 := fun j => hbmInit (hElemAddr64 (ptrs 0) wgX 256 0 j)
  let yOf : Nat → BitVec 32 := fun j => hbmInit (hElemAddr64 (ptrs 1) wgX 256 0 j)
  let prodOf : Nat → BitVec 32 := fun j => f32Mul (xOf j) (yOf j)
  let Q : HWgState 8 32 → Prop := fun st =>
    ∀ w : Fin 8, ∀ l : Fin 32,
      let idx := w.val * 32 + l.val
      st.hbm (hElemAddr64 (ptrs 2) wgX 256 0 idx) =
        if u32s 0 ≠ 0#32 then butterflyTree .sum prodOf 8 idx
        else butterflyTree .sum xOf 8 idx
  have hExec : HWgExec wg8WaveCondDotOrSumFp32Rdna3HK 8 32 0 wg8WaveCondDotOrSumFp32Rdna3HK.body
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ _ => 0#32 } Q := by
    dsimp only [wg8WaveCondDotOrSumFp32Rdna3HK]; h_wg_wp
    · intro hMode outHbm hOut _ w l
      have hOut' := hOut w l
      simp only [TileReg.vec, suiteSetWgReg_same, show max 1 8 = 8 by decide] at hOut'
      rw [suiteWgButterfly_congr .sum _ prodOf 8 (by decide) (fun j hj => by
        have hw : j / 32 < 8 := by omega
        have hdm : (j / 32) * 32 + j % 32 = j := by omega
        simp only [Nat.zero_lt_succ, hw, ↓reduceDIte, show (8 * 32 : Nat) = 256 by decide,
          suiteSetWgReg_same, suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 1),
          evalHMapWord, lowerMapOp, bvEvalValuOp, List.getElem?_cons_zero, List.getElem?_cons_succ,
          Option.getD_some, hdm, prodOf, xOf, yOf]) w l] at hOut'
      dsimp only
      simp only [hMode, ne_eq, not_false_eq_true, ↓reduceIte]
      exact hOut'
    · intro hZero outHbm hOut _ w l
      have hOut' := hOut w l
      simp only [TileReg.vec, suiteSetWgReg_same, show max 1 8 = 8 by decide] at hOut'
      rw [suiteWgButterfly_congr .sum _ xOf 8 (by decide) (fun j hj => by
        have hw : j / 32 < 8 := by omega
        have hdm : (j / 32) * 32 + j % 32 = j := by omega
        simp only [Nat.zero_lt_succ, hw, ↓reduceDIte, show (8 * 32 : Nat) = 256 by decide,
          suiteSetWgReg_same, suiteSetWgReg_ne (by decide : (0 : Nat) ≠ 1), hdm, xOf]) w l] at hOut'
      dsimp only
      simp only [hZero, ne_eq, not_true_eq_false, ↓reduceIte]
      exact hOut'
  obtain ⟨stF, hWgExec, _, hmF, hQ⟩ :=
    lowerHKernel_refines_bvWgExec wg8WaveCondDotOrSumFp32Rdna3HK wg8WaveCondDotOrSumFp32Rdna3Verified rfl
      wg8WaveCondDotOrSumFp32Rdna3_wf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec
  exact ⟨stF, hWgExec, fun w l => by simpa [hmF.hbm_eq, Q, xOf, yOf, prodOf] using hQ w l⟩

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
theorem wg8WaveCondDotOrSumFp32Rdna3_opt_elfCo_vertical_sound (noteBytes : ByteArray) :
    Nonempty (VerticalElfCoCertOptimized wg8WaveCondDotOrSumFp32Rdna3Verified noteBytes) :=
  verifiedKernel_elfCo_sound_opt wg8WaveCondDotOrSumFp32Rdna3Verified noteBytes (by decide) (by decide) (Or.inl rfl)

end OpLean.High.Suite
