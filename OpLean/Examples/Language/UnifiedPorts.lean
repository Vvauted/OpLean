/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.Language.Unified
public import OpLean.Examples.Language.CompiledGpuPrograms
public import OpLean.High.InflightAll

/-!
# Catalogue kernels ported to the unified source AST (`OpLean.Examples.Language.UnifiedPorts`)

For each `KernelAst` shape, at least one existing catalogue kernel is written as a `KernelAst`
value, its decidable gates are discharged, and the single proved-once theorem
`KernelAst.compile_sound` is shown to **re-prove the existing hand-proved catalogue statement**
for the very same binary (`vk.emitted` of the catalogue `VerifiedKernel`), and in fact to
strengthen it from the canonical launch state to every `AbiLaunchAgree` launch state:

* shape `tileWg`   : `wg4_wave_bias_relu_fp32_rdna3` (Class S, 4 waves) —
  `wg4WaveBiasRelu_unified_reproves_catalogue`;
* shape `tileWave` : `tail_fma_axpy_fp32_rdna3` (Class W, predicated tail) —
  `tailFmaAxpy_unified_reproves_catalogue`;
* shape `lane`     : `rope_bf16_rdna3` (Class LLM) — `rope_unified_reproves_catalogue`;
* shape `word`     : the same bias+ReLU computation as `wg4_wave_bias_relu` written as a
  register-free `WordKernelAst` expression tree, compiled to a fresh 4-wave binary whose automatic
  theorem has exactly the catalogue specification (`wordBiasReluW4_unified_spec`), plus the
  existing compiled `fusedAxpySumAst` (`fusedAxpySumW2_unified`);
* shape `gemm`     : the existing compiled `gemmScaleBiasReluSquareAst` (`gemmScaleBiasReluSquare_unified`).

The fused-GEMM shape `gemmFast` is ported in `OpLean.Examples.Language.UnifiedPortsGemm`.
-/

@[expose] public section

namespace OpLean.Examples.Language

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Auto OpLean.High.Suite OpLean.High.Examples
open OpLean.Language OpLean.Compiler.Language OpLean.Llm

set_option linter.concreteInstances false

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Shape `tileWg`: `wg4_wave_bias_relu_fp32_rdna3`
-- ===========================================================================

/-- The catalogue kernel as a unified source AST. -/
def wg4BiasReluTileAst : KernelAst := .tileWg wg4WaveBiasReluFp32Rdna3HK 4

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
theorem wg4BiasReluTile_gates : wg4BiasReluTileAst.Gates wg4WaveBiasReluFp32Rdna3Verified :=
  ⟨by decide +kernel, wg4WaveBiasReluFp32Rdna3_gInflightCheck, by decide +kernel, by decide +kernel⟩

/-- **The proved-once theorem re-proves the hand-proved catalogue statement**
`wg4WaveBiasReluFp32Rdna3_emitted_inflight_refines_hbm` (same hypotheses, same conclusion). -/
theorem wg4WaveBiasRelu_unified_reproves_catalogue
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches wg4WaveBiasReluFp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 128 + 128) < 2 ^ 32)
    (hSep : LaneWindowsSeparated wg4WaveBiasReluFp32Rdna3HK 4 ptrs wgX) :
    ∀ stF : BvWorkgroupState 4 32,
      InflightFtRun wg4WaveBiasReluFp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState wg4WaveBiasReluFp32Rdna3Verified.emitted.userSgprPad 4 32
          wg4WaveBiasReluFp32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ w : Fin 4, ∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 3) wgX 128 0 (w.val * 32 + l.val)) =
          f32Max (f32Add (hbmInit (hElemAddr64 (ptrs 0) wgX 128 0 (w.val * 32 + l.val)))
                         (hbmInit (hElemAddr64 (ptrs 1) wgX 128 0 (w.val * 32 + l.val))))
                 (hbmInit (hElemAddr64 (ptrs 2) wgX 128 0 (w.val * 32 + l.val)))) ∧
      (∀ a : BitVec 64,
        (∀ (w : Fin 4) (l : Fin 32), a ≠ hElemAddr64 (ptrs 3) wgX 128 0 (w.val * 32 + l.val)) →
        stF.hbm a = hbmInit a) := by
  intro stF hRun
  let L : KLaunch := ⟨ptrs, u32s, kernarg, hbmInit, wgX, wgY, wgZ⟩
  have hU := (KernelAst.compile_sound wg4BiasReluTileAst wg4WaveBiasReluFp32Rdna3Verified
    ByteArray.empty rfl wg4BiasReluTile_gates L ⟨hka, hBound, hSep⟩ _
    (abiLaunchAgree_refl _ _ _ _ _ _ _)).1 stF hRun
  obtain ⟨hVal, hFr⟩ := KernelAst.spec_tileWg_single (by rfl) hU
  refine ⟨fun w l => ?_, fun a ha => hFr a ha⟩
  have h := hVal w l
  simp only [WE.canonWg, initEnv, evalHMapWord, lowerMapOp, bvEvalValuOp, L] at h
  exact h

-- ===========================================================================
-- 2. Shape `tileWave`: `tail_fma_axpy_fp32_rdna3` (predicated tail)
-- ===========================================================================

def tailFmaAxpyTileAst : KernelAst := .tileWave tailFmaAxpyFp32Rdna3HK

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
theorem tailFmaAxpyTile_gates : tailFmaAxpyTileAst.Gates tailFmaAxpyFp32Rdna3Verified :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, tailFmaAxpyFp32Rdna3_gInflightCheck,
    by decide +kernel⟩

/-- **Re-proof of `tailFmaAxpyFp32Rdna3_emitted_inflight_refines_hbm` by the proved-once theorem.** -/
theorem tailFmaAxpy_unified_reproves_catalogue
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches tailFmaAxpyFp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 32 + 32) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 1 32,
      InflightFtRun tailFmaAxpyFp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState tailFmaAxpyFp32Rdna3Verified.emitted.userSgprPad 1 32
          tailFmaAxpyFp32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ l : Fin 32, wgX * 32 + l.val < (u32s 0).toNat →
        stF.hbm (hElemAddr64 (ptrs 3) wgX 32 0 l.val) =
          f32Fma (hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val))
                         (hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 l.val))
                 (hbmInit (hElemAddr64 (ptrs 2) wgX 32 0 l.val))) ∧
      (∀ a : BitVec 64,
        (∀ l : Fin 32, wgX * 32 + l.val < (u32s 0).toNat →
          a ≠ hElemAddr64 (ptrs 3) wgX 32 0 l.val) →
        stF.hbm a = hbmInit a) := by
  intro stF hRun
  let L : KLaunch := ⟨ptrs, u32s, kernarg, hbmInit, wgX, wgY, wgZ⟩
  have hU := (KernelAst.compile_sound tailFmaAxpyTileAst tailFmaAxpyFp32Rdna3Verified
    ByteArray.empty rfl tailFmaAxpyTile_gates L ⟨hka, hBound⟩ _
    (abiLaunchAgree_refl _ _ _ _ _ _ _)).1 stF hRun
  obtain ⟨hVal, hFr⟩ := KernelAst.spec_tileWave_tail (by rfl) (by simpa using hBound) hU
  refine ⟨fun l hl => ?_, fun a ha => hFr a ha⟩
  have h := hVal l hl
  simp only [WE.canonWave, initEnv, evalHMapWord, lowerMapOp, bvEvalValuOp, L, hl, ↓reduceIte] at h
  exact h

-- ===========================================================================
-- 3. Shape `lane`: `rope_bf16_rdna3`
-- ===========================================================================

/-- The catalogue RoPE kernel as a unified source AST (`compileLaneAst` of it is `ropeLK`). -/
def ropeLaneAst : KernelAst :=
  .lane { name := "rope_bf16_rdna3", tensors := ropeTensors,
          u32Params := ["xs_in", "ys_in", "ys_cs", "xs_out", "ys_out", "c7fff", "sel"],
          stmt := ropeStmt }

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
theorem ropeLane_gates : ropeLaneAst.Gates ropeVerified :=
  ⟨by decide +kernel, rope_gInflightCheck, by decide +kernel⟩

omit [OpLean.Lang.HwFp] in
private theorem bv32_ofNat_toNat (x : BitVec 32) : BitVec.ofNat 32 x.toNat = x := by simp

/-- **Re-proof of `rope_emitted_inflight_functional` (`ropeLK.EmittedInflightSpec ropeVerified
ropeStmt`) by the proved-once theorem.** -/
theorem rope_unified_reproves_catalogue : ropeLK.EmittedInflightSpec ropeVerified ropeStmt := by
  intro ptrs u32s kernarg hka hbm wgX wgY wgZ stF hRun
  let L : KLaunch := ⟨ptrs, u32s, kernarg, hbm, wgX.toNat, wgY.toNat, wgZ.toNat⟩
  have hLaunch : AbiLaunchAgree ropeVerified.emitted.userSgprPad ropeVerified.compiled.abi hbm
      kernarg (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ)
      (abiLaunchBvWorkgroupState ropeVerified.emitted.userSgprPad 1 32 ropeVerified.compiled.abi hbm
        kernarg wgX wgY wgZ) := by
    simp only [L, bv32_ofNat_toNat]
    exact abiLaunchAgree_refl _ _ _ _ _ _ _
  have hU := (KernelAst.compile_sound ropeLaneAst ropeVerified ByteArray.empty rfl ropeLane_gates L
    hka _ hLaunch).1 stF hRun
  simp only [KernelAst.Spec, ropeLaneAst, L, bv32_ofNat_toNat] at hU
  exact hU

-- ===========================================================================
-- 4. Shape `word`: bias+ReLU as a register-free expression tree (fresh 4-wave binary)
-- ===========================================================================

/-- `max(a + b, c)` over three FP32 inputs — the computation of `wg4_wave_bias_relu_fp32_rdna3`
written as a `WordKernelAst` (no registers, no lane indices, no wave count). -/
def wordBiasReluAst : WordKernelAst where
  name := "word_bias_relu_fp32_rdna3"
  numInputs := 3
  u32Params := ["n"]
  expr := .bin .fmax (.bin .fadd (.input 0) (.input 1)) (.input 2)

def wordBiasReluW4Ast : KernelAst := .word wordBiasReluAst cfgWaves4 "_w4"

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
def wordBiasReluW4Verified : VerifiedKernel :=
  compileToVerifiedKernel (compileWordAst wordBiasReluAst cfgWaves4 "_w4") emptyAbs
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) True trivial

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
theorem wordBiasReluW4_gates : wordBiasReluW4Ast.Gates wordBiasReluW4Verified :=
  ⟨by decide, by decide +kernel, by decide +kernel, by decide +kernel⟩

/-- The automatic theorem for the AST-compiled binary has exactly the catalogue specification of
`wg4_wave_bias_relu_fp32_rdna3`, from every `AbiLaunchAgree` launch state, plus run existence,
deadlock freedom and the ELF certificate. -/
theorem wordBiasReluW4_unified_spec (noteBytes : ByteArray)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches (compileWordAst wordBiasReluAst cfgWaves4 "_w4") ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 128 + 128) < 2 ^ 32)
    (hSep : LaneWindowsSeparated (compileWordAst wordBiasReluAst cfgWaves4 "_w4") 4 ptrs wgX)
    (stLaunch : BvWorkgroupState 4 32)
    (hLaunch : AbiLaunchAgree wordBiasReluW4Verified.emitted.userSgprPad
      wordBiasReluW4Verified.compiled.abi hbmInit kernarg
      (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) stLaunch) :
    InflightSound 4 wordBiasReluW4Verified noteBytes stLaunch (fun h =>
      (∀ w : Fin 4, ∀ l : Fin 32,
        h (hElemAddr64 (ptrs 3) wgX 128 0 (w.val * 32 + l.val)) =
          f32Max (f32Add (hbmInit (hElemAddr64 (ptrs 0) wgX 128 0 (w.val * 32 + l.val)))
                         (hbmInit (hElemAddr64 (ptrs 1) wgX 128 0 (w.val * 32 + l.val))))
                 (hbmInit (hElemAddr64 (ptrs 2) wgX 128 0 (w.val * 32 + l.val)))) ∧
      (∀ a : BitVec 64,
        (∀ (w : Fin 4) (l : Fin 32), a ≠ hElemAddr64 (ptrs 3) wgX 128 0 (w.val * 32 + l.val)) →
        h a = hbmInit a)) := by
  let L : KLaunch := ⟨ptrs, u32s, kernarg, hbmInit, wgX, wgY, wgZ⟩
  obtain ⟨hF, hEx, hProg, hElf⟩ := KernelAst.compile_sound wordBiasReluW4Ast wordBiasReluW4Verified
    noteBytes rfl wordBiasReluW4_gates L ⟨hka, hBound, hSep⟩ stLaunch hLaunch
  refine ⟨fun stF hRun => ?_, hEx, hProg, hElf⟩
  obtain ⟨hVal, hFr⟩ := hF stF hRun
  exact ⟨fun w l => hVal w l, fun a ha => hFr a ha⟩

/-- The existing compiled `fusedAxpySumAst` (2 waves) through the unified theorem. -/
theorem fusedAxpySumW2_unified (noteBytes : ByteArray) (L : KLaunch)
    (hL : (KernelAst.word fusedAxpySumAst cfgWaves2 "_w2").LaunchOk L)
    (stLaunch : BvWorkgroupState 2 32)
    (hLaunch : AbiLaunchAgree fusedAxpySumW2Verified.emitted.userSgprPad
      fusedAxpySumW2Verified.compiled.abi L.hbm L.kernarg
      (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch) :
    InflightSound 2 fusedAxpySumW2Verified noteBytes stLaunch
      ((KernelAst.word fusedAxpySumAst cfgWaves2 "_w2").Spec L) :=
  KernelAst.compile_sound (.word fusedAxpySumAst cfgWaves2 "_w2") fusedAxpySumW2Verified noteBytes
    rfl ⟨by decide, fusedAxpySumW2_inflightCheck, fusedAxpySumW2_laneAsyncCheck,
      fusedAxpySumW2_defUseOk⟩ L hL stLaunch hLaunch

-- ===========================================================================
-- 5. Shape `gemm`: the composed-epilogue GEMM AST
-- ===========================================================================

/-- The existing compiled `gemmScaleBiasReluSquareAst` through the unified theorem. -/
theorem gemmScaleBiasReluSquare_unified (noteBytes : ByteArray) (L : KLaunch)
    (hL : (KernelAst.gemm gemmScaleBiasReluSquareAst cfgGemm2DeepHoisted "").LaunchOk L)
    (stLaunch : BvWorkgroupState 8 32)
    (hLaunch : AbiLaunchAgree gemmScaleBiasReluSquareVerified.emitted.userSgprPad
      gemmScaleBiasReluSquareVerified.compiled.abi L.hbm L.kernarg
      (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch) :
    InflightSound 8 gemmScaleBiasReluSquareVerified noteBytes stLaunch
      ((KernelAst.gemm gemmScaleBiasReluSquareAst cfgGemm2DeepHoisted "").Spec L) :=
  KernelAst.compile_sound (.gemm gemmScaleBiasReluSquareAst cfgGemm2DeepHoisted "")
    gemmScaleBiasReluSquareVerified noteBytes rfl
    ⟨rfl, gemmScaleBiasReluSquare_inflightCheck, gemmScaleBiasReluSquare_defUseOk⟩
    L hL stLaunch hLaunch

end OpLean.Examples.Language
