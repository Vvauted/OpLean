/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.InflightEmitCore
public import OpLean.High.LaneAsync
public import OpLean.High.InflightGenericChecks
public import OpLean.High.Auto.WordAuto
public import OpLean.High.Auto.Reproofs.WordExamples
public import OpLean.High.Auto.Reproofs.WordSuiteNormReduce
public import OpLean.High.Auto.Reproofs.WordSuiteMultiWave

/-!
# Emitted-Binary In-Flight Soundness for All 16 Multi-Wave Scalar/Reduction Kernels (`OpLean.High.InflightScalarWg`)

Bridges `StrongIR` multi-wave workgroup execution (`HWgExec`) and the verified symbolic word
evaluator (`symStep`) to free-running asynchronous in-flight execution (`InflightFtRun vk.emitted`)
on the emitted ELF64 `.co` program from the padded hardware launch state
`abiLaunchBvWorkgroupState vk.emitted.userSgprPad`, under the exact buffer non-aliasing condition
`LaneWindowsSeparated`, and instantiates the result across all **16** Class S multi-wave RDNA3
scalar and butterfly-reduction kernels (with full HBM frame preservation):

1. `multiWaveFmaReduceRdna3` (4 waves)
2. `expSumNorm64Wg2Fp32Rdna3` (2 waves)
3. `expSumNorm128Wg4Fp32Rdna3` (4 waves)
4. `rmsVarNorm64Wg2Fp32Rdna3` (2 waves)
5. `rmsVarNorm128Wg4Fp32Rdna3` (4 waves)
6. `layerNormCore64Wg2Fp32Rdna3` (2 waves)
7. `residualRmsVarNorm64Wg2Fp32Rdna3` (2 waves)
8. `l2EnergyNorm256Wg8Fp32Rdna3` (8 waves)
9. `wg2WaveAddU32Rdna3` (2 waves)
10. `wg4WaveBiasReluFp32Rdna3` (4 waves)
11. `wg8WaveAxpyFp32Rdna3` (8 waves)
12. `wg2WaveSumReduceU32Rdna3` (2 waves)
13. `wg4WaveDotReduceU32Rdna3` (4 waves)
14. `wg4WaveCondReduceU32Rdna3` (4 waves)
15. `wg8WaveSumReduceU32Rdna3` (8 waves)
16. `wg8WaveCondDotOrSumFp32Rdna3` (8 waves)
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Generic `HWgExec` → `LockTraceCert` → `InflightFtRun vk.emitted` Bridge
-- ===========================================================================

/-- **`HWgExec` → `LockTraceCert` for Class S multi-wave scalar/reduction kernels.** -/
theorem lockTraceCert_of_wg {hk : HKernel} {NW : Nat}
    (hC : hk.laneAsyncCheck NW = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * (NW * 32) + NW * 32) < 2 ^ 32)
    (hSep : LaneWindowsSeparated hk NW ptrs wgX)
    {Q : HWgState NW 32 → Prop}
    (hExec : HWgExec hk NW 32 0 hk.body
      ⟨hbmInit, fun _ => 0#32, wgX, ptrs, u32s, fun _ _ _ => 0#32⟩ Q) :
    LockTraceCert (lowerHKernel hk)
      (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ))
      (fun bvF => ∃ hstF : HWgState NW 32, HWgMatchesBv hk NW 32 ptrs u32s hstF bvF ∧ Q hstF) := by
  have hwf : hk.wfForRefinement NW 32 = true := by
    have h := hC
    simp only [HKernel.laneAsyncCheck, Bool.and_eq_true] at h
    exact h.1.1
  exact lockTraceCert_of_scalar_wp hC ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep
    (lowerHKernel_wg_bvWgGStmtWP hk hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hExec)

/-- **End-to-end `HWgExec` → `InflightFtRun vk.emitted` soundness for Class S kernels.** -/
theorem lowerHKernel_scalar_emitted_inflightFt {hk : HKernel} {NW : Nat}
    (vk : VerifiedKernel) (hVk : vk.kernel = lowerHKernel hk)
    (hI : (lowerHKernel hk).inflightCheck NW 32 = true)
    (hC : hk.laneAsyncCheck NW = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * (NW * 32) + NW * 32) < 2 ^ 32)
    (hSep : LaneWindowsSeparated hk NW ptrs wgX)
    {Q : HWgState NW 32 → Prop}
    (hExec : HWgExec hk NW 32 0 hk.body
      ⟨hbmInit, fun _ => 0#32, wgX, ptrs, u32s, fun _ _ _ => 0#32⟩ Q) :
    ∀ stF : BvWorkgroupState NW 32,
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW 32 vk.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      ∃ hstF : HWgState NW 32, HWgMatchesBv hk NW 32 ptrs u32s hstF stF ∧ Q hstF := by
  have hIvk : vk.kernel.inflightCheck NW 32 = true := by rwa [hVk]
  have hAbi : vk.compiled.abi = buildAbiConfig hk := by
    simp [VerifiedKernel.compiled, compileKernel, hVk, lowerHKernel]
  have hL : LockTraceCert vk.kernel
      (abiInitBvWorkgroupState NW 32 vk.compiled.abi hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ))
      (fun bvF => ∃ hstF : HWgState NW 32, HWgMatchesBv hk NW 32 ptrs u32s hstF bvF ∧ Q hstF) := by
    rw [hVk, hAbi]
    exact lockTraceCert_of_wg hC ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep hExec
  exact inflightFt_emitted_of_lockTraceCert_vk vk hIvk hbmInit kernarg
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) hL

end OpLean.High

-- ===========================================================================
-- 2. Symbolic Word Evaluator (`symStep`) → `InflightFtRun vk.emitted`
-- ===========================================================================

namespace OpLean.High.Auto

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Suite


variable [OpLean.Lang.HwFp]

/-- **Symbolic-evaluation soundness, multi-wave, emitted-binary in-flight level.** -/
theorem symWg_emitted_inflight_refines_hbm {NW : Nat} (hk : HKernel) (vk : VerifiedKernel)
    (hVk : vk.kernel = lowerHKernel hk)
    (hI : (lowerHKernel hk).inflightCheck NW 32 = true)
    (hC : hk.laneAsyncCheck NW = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * (NW * 32) + NW * 32) < 2 ^ 32)
    (hSep : LaneWindowsSeparated hk NW ptrs wgX)
    (aF : WState) (hSym : symStep true hk.body {} = some aF) :
    ∀ stF : BvWorkgroupState NW 32,
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW 32 vk.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      StoresWg NW 32 (initEnv hbmInit ptrs u32s wgX) aF.outs stF.hbm := by
  intro stF hRun
  obtain ⟨hstF, hm, hQ⟩ :=
    lowerHKernel_scalar_emitted_inflightFt
      (Q := fun st => StoresWg NW 32 (initEnv hbmInit ptrs u32s wgX) aF.outs st.hbm)
      vk hVk hI hC ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep
      (symStep_wg_sound NW 32 (initEnv hbmInit ptrs u32s wgX) hk hk.body {} aF hSym _ _
        (initAbsWg NW 32 hbmInit ptrs u32s wgX) (fun _ h => h.2.2.2.2))
      stF hRun
  rwa [hm.hbm_eq]

/-- Single-store `InflightFtRun vk.emitted` corollary with canonical spec & HBM frame. -/
theorem symWg_emitted_inflight_refines_hbm_single {NW : Nat} (hk : HKernel) (vk : VerifiedKernel)
    (hVk : vk.kernel = lowerHKernel hk)
    (hI : (lowerHKernel hk).inflightCheck NW 32 = true)
    (hC : hk.laneAsyncCheck NW = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * (NW * 32) + NW * 32) < 2 ^ 32)
    (hSep : LaneWindowsSeparated hk NW ptrs wgX)
    {tid : Nat} {v : WE} (hSym : (symStep true hk.body {}).map WState.outs = some [.full tid v])
    (spec : Fin NW → Fin 32 → BitVec 32)
    (hSpec : ∀ (w : Fin NW) (l : Fin 32),
      v.canonWg NW 32 (initEnv hbmInit ptrs u32s wgX) (w.val * 32 + l.val) = spec w l) :
    ∀ stF : BvWorkgroupState NW 32,
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW 32 vk.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ (w : Fin NW) (l : Fin 32),
        stF.hbm (hElemAddr64 (ptrs tid) wgX (NW * 32) 0 (w.val * 32 + l.val)) = spec w l) ∧
      (∀ a : BitVec 64,
        (∀ (w : Fin NW) (l : Fin 32), a ≠ hElemAddr64 (ptrs tid) wgX (NW * 32) 0 (w.val * 32 + l.val)) →
        stF.hbm a = hbmInit a) := by
  intro stF hRun
  rw [Option.map_eq_some_iff] at hSym
  obtain ⟨aF, hS, hOuts⟩ := hSym
  have hSt := symWg_emitted_inflight_refines_hbm hk vk hVk hI hC ptrs u32s kernarg hka
    hbmInit wgX wgY wgZ hBound hSep aF hS stF hRun
  rw [hOuts] at hSt
  obtain ⟨h0, hh0, hVal, hFr⟩ := hSt
  refine ⟨fun w l => ?_, fun a ha => (hFr a ha).trans (congrFun hh0 a)⟩
  rw [hVal w l, evalWg_eq_canonWg NW 32 _ (Fin.pos l), hSpec w l]

/-- Automatic prover for Class S `InflightFtRun vk.emitted` functional + HBM-frame theorems. -/
macro "oplean_word_emitted_inflight_auto" hk:term:max vk:term:max hI:term:max : tactic => `(tactic| (
  refine symWg_emitted_inflight_refines_hbm_single $hk $vk rfl $hI (by decide)
    _ _ _ (by assumption) _ _ _ _ (by assumption) (by assumption) (by rfl) _ ?_
  oplean_word_spec))

end OpLean.High.Auto

-- ===========================================================================
-- 3. Class S: All 16 Multi-Wave RDNA3 Scalar & Reduction Kernels (`vk.emitted`)
-- ===========================================================================

namespace OpLean.High.Examples

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Suite OpLean.High.Auto


variable [OpLean.Lang.HwFp]

/-- 1/16 Class S: `multi_wave_fma_reduce_rdna3` (`vk.emitted`, 4 waves, in-flight + HBM frame). -/
theorem multiWaveFmaReduceRdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveFmaReduceRdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32)
    (aNat bNat cNat : Nat → Nat)
    (haLt : ∀ i < 128, aNat i < 2 ^ 24)
    (hbLt : ∀ i < 128, bNat i < 2 ^ 24)
    (_hcLt : ∀ i < 128, cNat i < 2 ^ 24)
    (hSumLt : (List.range 128).foldl (fun s j => s + (aNat j * bNat j + cNat j)) 0 < 2 ^ 24)
    (wgX wgY wgZ : Nat)
    (hInitA : ∀ i < 128, hbmInit (hElemAddr64 (ptrs 0) wgX 128 0 i) = natToF32Bits (aNat i))
    (hInitB : ∀ i < 128, hbmInit (hElemAddr64 (ptrs 1) wgX 128 0 i) = natToF32Bits (bNat i))
    (hInitC : ∀ i < 128, hbmInit (hElemAddr64 (ptrs 2) wgX 128 0 i) = natToF32Bits (cNat i))
    (hBound : 4 * (wgX * 128 + 128) < 2 ^ 32)
    (hSep : LaneWindowsSeparated multiWaveFmaReduceRdna3HK 4 ptrs wgX) :
    ∀ stF : BvWorkgroupState 4 32,
      InflightFtRun multiWaveFmaReduceRdna3Verified.emitted
        (abiLaunchBvWorkgroupState multiWaveFmaReduceRdna3Verified.emitted.userSgprPad 4 32
          multiWaveFmaReduceRdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ w : Fin 4, ∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 3) wgX 128 0 (w.val * 32 + l.val)) =
          if u32s 0 ≠ 0#32 then
            natToF32Bits ((List.range 128).foldl (fun s j => s + (aNat j * bNat j + cNat j)) 0)
          else
            natToF32Bits (aNat (w.val * 32 + l.val) * bNat (w.val * 32 + l.val) +
              cNat (w.val * 32 + l.val))) ∧
      (∀ a : BitVec 64,
        (∀ (w : Fin 4) (l : Fin 32), a ≠ hElemAddr64 (ptrs 3) wgX 128 0 (w.val * 32 + l.val)) →
        stF.hbm a = hbmInit a) := by
  oplean_word_emitted_inflight_auto multiWaveFmaReduceRdna3HK multiWaveFmaReduceRdna3Verified
    multiWaveFmaReduceRdna3_gInflightCheck
  have hF : ∀ j < 4 * 32,
      f32Fma (hbmInit (hElemAddr64 (ptrs 0) wgX 128 0 j))
             (hbmInit (hElemAddr64 (ptrs 1) wgX 128 0 j))
             (hbmInit (hElemAddr64 (ptrs 2) wgX 128 0 j)) =
        natToF32Bits (aNat j * bNat j + cNat j) := fun j hj => by
    rw [hInitA j hj, hInitB j hj, hInitC j hj]
    exact f32Fma_nat _ _ _ (haLt j hj) (hbLt j hj)
      (Nat.lt_of_le_of_lt (foldl_add_le_self (fun j => aNat j * bNat j + cNat j) hj) hSumLt)
  by_cases hc : u32s 0 = 0#32
  · simp only [hc, ↓reduceIte]
    exact hF _ (wl_lt _ _)
  · simp only [hc, ↓reduceIte]
    exact butterflyTree_sum_nat_wl _ _ 7 _ _ (by decide) hF hSumLt

end OpLean.High.Examples

namespace OpLean.High.Suite

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Suite OpLean.High.Auto


variable [OpLean.Lang.HwFp]

/-- 2/16 Class S: `exp_sum_norm_64_wg2_fp32_rdna3` (`vk.emitted`, 2 waves, in-flight + HBM frame). -/
theorem expSumNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches expSumNorm64Wg2Fp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 64 + 64) < 2 ^ 32)
    (hSep : LaneWindowsSeparated expSumNorm64Wg2Fp32Rdna3HK 2 ptrs wgX) :
    ∀ stF : BvWorkgroupState 2 32,
      InflightFtRun expSumNorm64Wg2Fp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState expSumNorm64Wg2Fp32Rdna3Verified.emitted.userSgprPad 2 32
          expSumNorm64Wg2Fp32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ w : Fin 2, ∀ l : Fin 32,
        let eVal := fun j =>
          evalHMapWord .exp (f32Sub (hbmInit (hElemAddr64 (ptrs 0) wgX 64 0 j))
                                    (hbmInit (hElemAddr64 (ptrs 1) wgX 64 0 j))) 0#32 0#32
        stF.hbm (hElemAddr64 (ptrs 2) wgX 64 0 (w.val * 32 + l.val)) =
          f32Mul (eVal (w.val * 32 + l.val))
            (evalHMapWord .frcp (butterflyTree .sum eVal 6 (w.val * 32 + l.val)) 0#32 0#32)) ∧
      (∀ a : BitVec 64,
        (∀ (w : Fin 2) (l : Fin 32), a ≠ hElemAddr64 (ptrs 2) wgX 64 0 (w.val * 32 + l.val)) →
        stF.hbm a = hbmInit a) := by
  oplean_word_emitted_inflight_auto expSumNorm64Wg2Fp32Rdna3HK expSumNorm64Wg2Fp32Rdna3Verified
    expSumNorm64Wg2Fp32Rdna3_gInflightCheck

/-- 3/16 Class S: `exp_sum_norm_128_wg4_fp32_rdna3` (`vk.emitted`, 4 waves, in-flight + HBM frame). -/
theorem expSumNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches expSumNorm128Wg4Fp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 128 + 128) < 2 ^ 32)
    (hSep : LaneWindowsSeparated expSumNorm128Wg4Fp32Rdna3HK 4 ptrs wgX) :
    ∀ stF : BvWorkgroupState 4 32,
      InflightFtRun expSumNorm128Wg4Fp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState expSumNorm128Wg4Fp32Rdna3Verified.emitted.userSgprPad 4 32
          expSumNorm128Wg4Fp32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ w : Fin 4, ∀ l : Fin 32,
        let eVal := fun j =>
          evalHMapWord .exp (f32Sub (hbmInit (hElemAddr64 (ptrs 0) wgX 128 0 j))
                                    (hbmInit (hElemAddr64 (ptrs 1) wgX 128 0 j))) 0#32 0#32
        stF.hbm (hElemAddr64 (ptrs 2) wgX 128 0 (w.val * 32 + l.val)) =
          f32Mul (eVal (w.val * 32 + l.val))
            (evalHMapWord .frcp (butterflyTree .sum eVal 7 (w.val * 32 + l.val)) 0#32 0#32)) ∧
      (∀ a : BitVec 64,
        (∀ (w : Fin 4) (l : Fin 32), a ≠ hElemAddr64 (ptrs 2) wgX 128 0 (w.val * 32 + l.val)) →
        stF.hbm a = hbmInit a) := by
  oplean_word_emitted_inflight_auto expSumNorm128Wg4Fp32Rdna3HK expSumNorm128Wg4Fp32Rdna3Verified
    expSumNorm128Wg4Fp32Rdna3_gInflightCheck

/-- 4/16 Class S: `rms_var_norm_64_wg2_fp32_rdna3` (`vk.emitted`, 2 waves, in-flight + HBM frame). -/
theorem rmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches rmsVarNorm64Wg2Fp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 64 + 64) < 2 ^ 32)
    (hSep : LaneWindowsSeparated rmsVarNorm64Wg2Fp32Rdna3HK 2 ptrs wgX) :
    ∀ stF : BvWorkgroupState 2 32,
      InflightFtRun rmsVarNorm64Wg2Fp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState rmsVarNorm64Wg2Fp32Rdna3Verified.emitted.userSgprPad 2 32
          rmsVarNorm64Wg2Fp32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ w : Fin 2, ∀ l : Fin 32,
        let xOf := fun j => hbmInit (hElemAddr64 (ptrs 0) wgX 64 0 j)
        let sqOf := fun j => f32Mul (xOf j) (xOf j)
        let idx := w.val * 32 + l.val
        let ss := butterflyTree .sum sqOf 6 idx
        let eps := hbmInit (hElemAddr64 (ptrs 1) wgX 64 0 idx)
        stF.hbm (hElemAddr64 (ptrs 2) wgX 64 0 idx) =
          f32Mul (xOf idx) (evalHMapWord .frcp (f32Add ss eps) 0#32 0#32)) ∧
      (∀ a : BitVec 64,
        (∀ (w : Fin 2) (l : Fin 32), a ≠ hElemAddr64 (ptrs 2) wgX 64 0 (w.val * 32 + l.val)) →
        stF.hbm a = hbmInit a) := by
  oplean_word_emitted_inflight_auto rmsVarNorm64Wg2Fp32Rdna3HK rmsVarNorm64Wg2Fp32Rdna3Verified
    rmsVarNorm64Wg2Fp32Rdna3_gInflightCheck

/-- 5/16 Class S: `rms_var_norm_128_wg4_fp32_rdna3` (`vk.emitted`, 4 waves, in-flight + HBM frame). -/
theorem rmsVarNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches rmsVarNorm128Wg4Fp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 128 + 128) < 2 ^ 32)
    (hSep : LaneWindowsSeparated rmsVarNorm128Wg4Fp32Rdna3HK 4 ptrs wgX) :
    ∀ stF : BvWorkgroupState 4 32,
      InflightFtRun rmsVarNorm128Wg4Fp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState rmsVarNorm128Wg4Fp32Rdna3Verified.emitted.userSgprPad 4 32
          rmsVarNorm128Wg4Fp32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ w : Fin 4, ∀ l : Fin 32,
        let xOf := fun j => hbmInit (hElemAddr64 (ptrs 0) wgX 128 0 j)
        let sqOf := fun j => f32Mul (xOf j) (xOf j)
        let idx := w.val * 32 + l.val
        let ss := butterflyTree .sum sqOf 7 idx
        let eps := hbmInit (hElemAddr64 (ptrs 1) wgX 128 0 idx)
        let wt := hbmInit (hElemAddr64 (ptrs 2) wgX 128 0 idx)
        stF.hbm (hElemAddr64 (ptrs 3) wgX 128 0 idx) =
          f32Mul (f32Mul (xOf idx) (evalHMapWord .frcp (f32Add ss eps) 0#32 0#32)) wt) ∧
      (∀ a : BitVec 64,
        (∀ (w : Fin 4) (l : Fin 32), a ≠ hElemAddr64 (ptrs 3) wgX 128 0 (w.val * 32 + l.val)) →
        stF.hbm a = hbmInit a) := by
  oplean_word_emitted_inflight_auto rmsVarNorm128Wg4Fp32Rdna3HK rmsVarNorm128Wg4Fp32Rdna3Verified
    rmsVarNorm128Wg4Fp32Rdna3_gInflightCheck

/-- 6/16 Class S: `layer_norm_core_64_wg2_fp32_rdna3` (`vk.emitted`, 2 waves, in-flight + HBM frame). -/
theorem layerNormCore64Wg2Fp32Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches layerNormCore64Wg2Fp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 64 + 64) < 2 ^ 32)
    (hSep : LaneWindowsSeparated layerNormCore64Wg2Fp32Rdna3HK 2 ptrs wgX) :
    ∀ stF : BvWorkgroupState 2 32,
      InflightFtRun layerNormCore64Wg2Fp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState layerNormCore64Wg2Fp32Rdna3Verified.emitted.userSgprPad 2 32
          layerNormCore64Wg2Fp32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ w : Fin 2, ∀ l : Fin 32,
        let xOf := fun j => hbmInit (hElemAddr64 (ptrs 0) wgX 64 0 j)
        let invN := fun j => hbmInit (hElemAddr64 (ptrs 1) wgX 64 0 j)
        let xc := fun j => f32Sub (xOf j) (f32Mul (butterflyTree .sum xOf 6 j) (invN j))
        let sq := fun j => f32Mul (xc j) (xc j)
        let idx := w.val * 32 + l.val
        let eps := hbmInit (hElemAddr64 (ptrs 2) wgX 64 0 idx)
        stF.hbm (hElemAddr64 (ptrs 3) wgX 64 0 idx) =
          f32Mul (xc idx) (evalHMapWord .frcp (f32Add (butterflyTree .sum sq 6 idx) eps) 0#32 0#32)) ∧
      (∀ a : BitVec 64,
        (∀ (w : Fin 2) (l : Fin 32), a ≠ hElemAddr64 (ptrs 3) wgX 64 0 (w.val * 32 + l.val)) →
        stF.hbm a = hbmInit a) := by
  oplean_word_emitted_inflight_auto layerNormCore64Wg2Fp32Rdna3HK layerNormCore64Wg2Fp32Rdna3Verified
    layerNormCore64Wg2Fp32Rdna3_gInflightCheck

/-- 7/16 Class S: `residual_rms_var_norm_64_wg2_fp32_rdna3` (`vk.emitted`, 2 waves, in-flight + HBM frame). -/
theorem residualRmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches residualRmsVarNorm64Wg2Fp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 64 + 64) < 2 ^ 32)
    (hSep : LaneWindowsSeparated residualRmsVarNorm64Wg2Fp32Rdna3HK 2 ptrs wgX) :
    ∀ stF : BvWorkgroupState 2 32,
      InflightFtRun residualRmsVarNorm64Wg2Fp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState residualRmsVarNorm64Wg2Fp32Rdna3Verified.emitted.userSgprPad 2 32
          residualRmsVarNorm64Wg2Fp32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ w : Fin 2, ∀ l : Fin 32,
        let hOf := fun j => f32Add (hbmInit (hElemAddr64 (ptrs 0) wgX 64 0 j))
                                   (hbmInit (hElemAddr64 (ptrs 1) wgX 64 0 j))
        let sqOf := fun j => f32Mul (hOf j) (hOf j)
        let idx := w.val * 32 + l.val
        let eps := hbmInit (hElemAddr64 (ptrs 2) wgX 64 0 idx)
        let g := hbmInit (hElemAddr64 (ptrs 3) wgX 64 0 idx)
        stF.hbm (hElemAddr64 (ptrs 4) wgX 64 0 idx) =
          f32Mul (f32Mul (hOf idx) (evalHMapWord .frcp (f32Add (butterflyTree .sum sqOf 6 idx) eps) 0#32 0#32)) g) ∧
      (∀ a : BitVec 64,
        (∀ (w : Fin 2) (l : Fin 32), a ≠ hElemAddr64 (ptrs 4) wgX 64 0 (w.val * 32 + l.val)) →
        stF.hbm a = hbmInit a) := by
  oplean_word_emitted_inflight_auto residualRmsVarNorm64Wg2Fp32Rdna3HK
    residualRmsVarNorm64Wg2Fp32Rdna3Verified residualRmsVarNorm64Wg2Fp32Rdna3_gInflightCheck

/-- 8/16 Class S: `l2_energy_norm_256_wg8_fp32_rdna3` (`vk.emitted`, 8 waves, in-flight + HBM frame). -/
theorem l2EnergyNorm256Wg8Fp32Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches l2EnergyNorm256Wg8Fp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 256 + 256) < 2 ^ 32)
    (hSep : LaneWindowsSeparated l2EnergyNorm256Wg8Fp32Rdna3HK 8 ptrs wgX) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun l2EnergyNorm256Wg8Fp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState l2EnergyNorm256Wg8Fp32Rdna3Verified.emitted.userSgprPad 8 32
          l2EnergyNorm256Wg8Fp32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ w : Fin 8, ∀ l : Fin 32,
        let xOf := fun j => hbmInit (hElemAddr64 (ptrs 0) wgX 256 0 j)
        let sqOf := fun j => f32Mul (xOf j) (xOf j)
        let idx := w.val * 32 + l.val
        let ss := butterflyTree .sum sqOf 8 idx
        let eps := hbmInit (hElemAddr64 (ptrs 1) wgX 256 0 idx)
        stF.hbm (hElemAddr64 (ptrs 2) wgX 256 0 idx) =
          f32Mul (xOf idx) (evalHMapWord .frcp (f32Add ss eps) 0#32 0#32)) ∧
      (∀ a : BitVec 64,
        (∀ (w : Fin 8) (l : Fin 32), a ≠ hElemAddr64 (ptrs 2) wgX 256 0 (w.val * 32 + l.val)) →
        stF.hbm a = hbmInit a) := by
  oplean_word_emitted_inflight_auto l2EnergyNorm256Wg8Fp32Rdna3HK
    l2EnergyNorm256Wg8Fp32Rdna3Verified l2EnergyNorm256Wg8Fp32Rdna3_gInflightCheck

/-- 9/16 Class S: `wg2_wave_add_u32_rdna3` (`vk.emitted`, 2 waves, in-flight + HBM frame). -/
theorem wg2WaveAddU32Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches wg2WaveAddU32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 64 + 64) < 2 ^ 32)
    (hSep : LaneWindowsSeparated wg2WaveAddU32Rdna3HK 2 ptrs wgX) :
    ∀ stF : BvWorkgroupState 2 32,
      InflightFtRun wg2WaveAddU32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState wg2WaveAddU32Rdna3Verified.emitted.userSgprPad 2 32
          wg2WaveAddU32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ w : Fin 2, ∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 2) wgX 64 0 (w.val * 32 + l.val)) =
          (hbmInit (hElemAddr64 (ptrs 0) wgX 64 0 (w.val * 32 + l.val)) +
           hbmInit (hElemAddr64 (ptrs 1) wgX 64 0 (w.val * 32 + l.val)))) ∧
      (∀ a : BitVec 64,
        (∀ (w : Fin 2) (l : Fin 32), a ≠ hElemAddr64 (ptrs 2) wgX 64 0 (w.val * 32 + l.val)) →
        stF.hbm a = hbmInit a) := by
  oplean_word_emitted_inflight_auto wg2WaveAddU32Rdna3HK wg2WaveAddU32Rdna3Verified
    wg2WaveAddU32Rdna3_gInflightCheck

/-- 10/16 Class S: `wg4_wave_bias_relu_fp32_rdna3` (`vk.emitted`, 4 waves, in-flight + HBM frame). -/
theorem wg4WaveBiasReluFp32Rdna3_emitted_inflight_refines_hbm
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
  oplean_word_emitted_inflight_auto wg4WaveBiasReluFp32Rdna3HK wg4WaveBiasReluFp32Rdna3Verified
    wg4WaveBiasReluFp32Rdna3_gInflightCheck

/-- 11/16 Class S: `wg8_wave_axpy_fp32_rdna3` (`vk.emitted`, 8 waves, in-flight + HBM frame). -/
theorem wg8WaveAxpyFp32Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches wg8WaveAxpyFp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 256 + 256) < 2 ^ 32)
    (hSep : LaneWindowsSeparated wg8WaveAxpyFp32Rdna3HK 8 ptrs wgX) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun wg8WaveAxpyFp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState wg8WaveAxpyFp32Rdna3Verified.emitted.userSgprPad 8 32
          wg8WaveAxpyFp32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ w : Fin 8, ∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 3) wgX 256 0 (w.val * 32 + l.val)) =
          f32Fma (hbmInit (hElemAddr64 (ptrs 0) wgX 256 0 (w.val * 32 + l.val)))
                 (hbmInit (hElemAddr64 (ptrs 1) wgX 256 0 (w.val * 32 + l.val)))
                 (hbmInit (hElemAddr64 (ptrs 2) wgX 256 0 (w.val * 32 + l.val)))) ∧
      (∀ a : BitVec 64,
        (∀ (w : Fin 8) (l : Fin 32), a ≠ hElemAddr64 (ptrs 3) wgX 256 0 (w.val * 32 + l.val)) →
        stF.hbm a = hbmInit a) := by
  oplean_word_emitted_inflight_auto wg8WaveAxpyFp32Rdna3HK wg8WaveAxpyFp32Rdna3Verified
    wg8WaveAxpyFp32Rdna3_gInflightCheck

/-- 12/16 Class S: `wg2_wave_sum_reduce_u32_rdna3` (`vk.emitted`, 2 waves, in-flight + HBM frame). -/
theorem wg2WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches wg2WaveSumReduceU32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 64 + 64) < 2 ^ 32)
    (hSep : LaneWindowsSeparated wg2WaveSumReduceU32Rdna3HK 2 ptrs wgX) :
    ∀ stF : BvWorkgroupState 2 32,
      InflightFtRun wg2WaveSumReduceU32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState wg2WaveSumReduceU32Rdna3Verified.emitted.userSgprPad 2 32
          wg2WaveSumReduceU32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ w : Fin 2, ∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 1) wgX 64 0 (w.val * 32 + l.val)) =
          BitVec.ofNat 32 ((List.range 64).foldl
            (fun s j => s + (hbmInit (hElemAddr64 (ptrs 0) wgX 64 0 j)).toNat) 0)) ∧
      (∀ a : BitVec 64,
        (∀ (w : Fin 2) (l : Fin 32), a ≠ hElemAddr64 (ptrs 1) wgX 64 0 (w.val * 32 + l.val)) →
        stF.hbm a = hbmInit a) := by
  oplean_word_emitted_inflight_auto wg2WaveSumReduceU32Rdna3HK wg2WaveSumReduceU32Rdna3Verified
    wg2WaveSumReduceU32Rdna3_gInflightCheck

/-- 13/16 Class S: `wg4_wave_dot_reduce_u32_rdna3` (`vk.emitted`, 4 waves, in-flight + HBM frame). -/
theorem wg4WaveDotReduceU32Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches wg4WaveDotReduceU32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 128 + 128) < 2 ^ 32)
    (hSep : LaneWindowsSeparated wg4WaveDotReduceU32Rdna3HK 4 ptrs wgX) :
    ∀ stF : BvWorkgroupState 4 32,
      InflightFtRun wg4WaveDotReduceU32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState wg4WaveDotReduceU32Rdna3Verified.emitted.userSgprPad 4 32
          wg4WaveDotReduceU32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ w : Fin 4, ∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 2) wgX 128 0 (w.val * 32 + l.val)) =
          BitVec.ofNat 32 ((List.range 128).foldl
            (fun s j => s + (hbmInit (hElemAddr64 (ptrs 0) wgX 128 0 j) *
                             hbmInit (hElemAddr64 (ptrs 1) wgX 128 0 j)).toNat) 0)) ∧
      (∀ a : BitVec 64,
        (∀ (w : Fin 4) (l : Fin 32), a ≠ hElemAddr64 (ptrs 2) wgX 128 0 (w.val * 32 + l.val)) →
        stF.hbm a = hbmInit a) := by
  oplean_word_emitted_inflight_auto wg4WaveDotReduceU32Rdna3HK wg4WaveDotReduceU32Rdna3Verified
    wg4WaveDotReduceU32Rdna3_gInflightCheck

/-- 14/16 Class S: `wg4_wave_cond_reduce_u32_rdna3` (`vk.emitted`, 4 waves, in-flight + HBM frame). -/
theorem wg4WaveCondReduceU32Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches wg4WaveCondReduceU32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 128 + 128) < 2 ^ 32)
    (hSep : LaneWindowsSeparated wg4WaveCondReduceU32Rdna3HK 4 ptrs wgX) :
    ∀ stF : BvWorkgroupState 4 32,
      InflightFtRun wg4WaveCondReduceU32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState wg4WaveCondReduceU32Rdna3Verified.emitted.userSgprPad 4 32
          wg4WaveCondReduceU32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ w : Fin 4, ∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 2) wgX 128 0 (w.val * 32 + l.val)) =
          let laneVal := fun j =>
            let xj := hbmInit (hElemAddr64 (ptrs 0) wgX 128 0 j)
            let yj := hbmInit (hElemAddr64 (ptrs 1) wgX 128 0 j)
            if u32s 0 ≠ 0#32 then (xj + yj).toNat else (xj ^^^ yj).toNat
          BitVec.ofNat 32 ((List.range 128).foldl (fun s j => s + laneVal j) 0)) ∧
      (∀ a : BitVec 64,
        (∀ (w : Fin 4) (l : Fin 32), a ≠ hElemAddr64 (ptrs 2) wgX 128 0 (w.val * 32 + l.val)) →
        stF.hbm a = hbmInit a) := by
  oplean_word_emitted_inflight_auto wg4WaveCondReduceU32Rdna3HK wg4WaveCondReduceU32Rdna3Verified
    wg4WaveCondReduceU32Rdna3_gInflightCheck

/-- 15/16 Class S: `wg8_wave_sum_reduce_u32_rdna3` (`vk.emitted`, 8 waves, in-flight + HBM frame). -/
theorem wg8WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches wg8WaveSumReduceU32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 256 + 256) < 2 ^ 32)
    (hSep : LaneWindowsSeparated wg8WaveSumReduceU32Rdna3HK 8 ptrs wgX) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun wg8WaveSumReduceU32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState wg8WaveSumReduceU32Rdna3Verified.emitted.userSgprPad 8 32
          wg8WaveSumReduceU32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ w : Fin 8, ∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 1) wgX 256 0 (w.val * 32 + l.val)) =
          BitVec.ofNat 32 ((List.range 256).foldl
            (fun s j => s + (hbmInit (hElemAddr64 (ptrs 0) wgX 256 0 j)).toNat) 0)) ∧
      (∀ a : BitVec 64,
        (∀ (w : Fin 8) (l : Fin 32), a ≠ hElemAddr64 (ptrs 1) wgX 256 0 (w.val * 32 + l.val)) →
        stF.hbm a = hbmInit a) := by
  oplean_word_emitted_inflight_auto wg8WaveSumReduceU32Rdna3HK wg8WaveSumReduceU32Rdna3Verified
    wg8WaveSumReduceU32Rdna3_gInflightCheck

/-- 16/16 Class S: `wg8_wave_cond_dot_or_sum_fp32_rdna3` (`vk.emitted`, 8 waves, in-flight + HBM frame). -/
theorem wg8WaveCondDotOrSumFp32Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches wg8WaveCondDotOrSumFp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 256 + 256) < 2 ^ 32)
    (hSep : LaneWindowsSeparated wg8WaveCondDotOrSumFp32Rdna3HK 8 ptrs wgX) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun wg8WaveCondDotOrSumFp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState wg8WaveCondDotOrSumFp32Rdna3Verified.emitted.userSgprPad 8 32
          wg8WaveCondDotOrSumFp32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ w : Fin 8, ∀ l : Fin 32,
        let xOf := fun j => hbmInit (hElemAddr64 (ptrs 0) wgX 256 0 j)
        let yOf := fun j => hbmInit (hElemAddr64 (ptrs 1) wgX 256 0 j)
        let prodOf := fun j => f32Mul (xOf j) (yOf j)
        let idx := w.val * 32 + l.val
        stF.hbm (hElemAddr64 (ptrs 2) wgX 256 0 idx) =
          if u32s 0 ≠ 0#32 then butterflyTree .sum prodOf 8 idx
          else butterflyTree .sum xOf 8 idx) ∧
      (∀ a : BitVec 64,
        (∀ (w : Fin 8) (l : Fin 32), a ≠ hElemAddr64 (ptrs 2) wgX 256 0 (w.val * 32 + l.val)) →
        stF.hbm a = hbmInit a) := by
  oplean_word_emitted_inflight_auto wg8WaveCondDotOrSumFp32Rdna3HK
    wg8WaveCondDotOrSumFp32Rdna3Verified wg8WaveCondDotOrSumFp32Rdna3_gInflightCheck

end OpLean.High.Suite
