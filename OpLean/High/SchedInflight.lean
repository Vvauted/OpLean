/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.SchedEquiv
public import OpLean.High.InflightAuto
public import OpLean.High.GemmAblationHoisted1Deep

/-!
# In-Flight End-to-End Theorems for Rescheduled GEMM Kernels (`OpLean.High.SchedInflight`)

The functional (`StrongIR`) part of the in-flight theorems `…_inflight_refines_hbm_bv` of
`OpLean.High.InflightAuto` is proved for one statement order of each kernel. With
`Sched.execWP_init_of_schedEquivK` it transfers to every kernel `cand` with
`Sched.schedEquivK 8 ref cand = true`; the remaining hypotheses are the candidate's own decidable
program checks (`HKernel.inflightCheck`, scoreboard safety via `checkSyncAuto`), exactly as for
the eleven reference kernels.

* `gemm128Ablation1Deep_sched_inflight_refines_hbm_bv`: every reordering of the 1-deep hoisted
  `128×128` GEMM (`gemm128Ablation2x4Hoisted1DeepHK`, kernel C), `K = 16 * (2 * KH + 1)`;
* `gemm128Fast_sched_inflight_refines_hbm_bv`: every reordering of the 2-deep hoisted
  `128×128` GEMM (`multiWaveWmmaGemm128FastRdna3HK`, kernel D), `K = 16 * (2 * KH + 2)`;
* `cfgSafe_of_checkSyncAuto_isSome`: scoreboard safety from a `Bool` check.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High.Examples

variable [OpLean.Lang.HwFp]

/-- Scoreboard safety of the compiled program from the `Bool` form of the `checkSyncAuto`
check (`decide +kernel`-friendly). -/
theorem cfgSafe_of_checkSyncAuto_isSome {hk : HKernel}
    (h : (checkSyncAuto (lowerHKernel hk).arch emptyAbs (lowerHKernel hk).body).isSome = true) :
    CfgSafe (compileKernel (lowerHKernel hk)).toSbCfg := by
  cases hs : checkSyncAuto (lowerHKernel hk).arch emptyAbs (lowerHKernel hk).body with
  | none => rw [hs] at h; exact absurd h Bool.false_ne_true
  | some postS => exact cfgSafe_of_checkSyncAuto hs

set_option maxHeartbeats 800000 in
/-- **Rescheduled 1-deep `128×128` GEMM with in-flight memory operations.** For every kernel
`cand` schedule-equivalent to kernel C (`Sched.schedEquivK`, decidable) whose compiled program
passes `HKernel.inflightCheck` and is scoreboard safe: every complete in-flight free-running
fallthrough run of the emitted program writes `wmmaBlockDotBv Amat BmatT (2 * KH + 1)` into the
CTA's `128×128` C-tile and leaves every other HBM word unchanged. -/
theorem gemm128Ablation1Deep_sched_inflight_refines_hbm_bv {cand : HKernel}
    (hEq : Sched.schedEquivK 8 gemm128Ablation2x4Hoisted1DeepHK cand = true)
    (hI : cand.inflightCheck 8 = true)
    (hSafe : CfgSafe (compileKernel (lowerHKernel cand)).toSbCfg)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches cand ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun (elideFallthrough (compileKernel (lowerHKernel cand)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig cand) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 1) (128 * wgY + r) (128 * wgX + c)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) := by
  have hWP0 := wgGemm128Ablation1Deep_execWP "gemm128_ablation_2x4_hoisted_1deep"
    (some gemm128HoistSpec) ptrs u32s hbmInit wgX wgY Amat BmatT
    hInitA hInitB hBoundA hBoundB hN128 hBoundC
  have hWP := Sched.execWP_init_of_schedEquivK (ref := gemm128Ablation2x4Hoisted1DeepHK) hEq
    hbmInit wgX wgY ptrs u32s hWP0
  have hSites := Sched.storeSites_of_schedEquivK hEq
  intro stF hRun
  obtain ⟨hstF, hH, _, hQ⟩ := lowerHKernel_inflightFt_of_check hI hSafe
    ptrs u32s wgX wgY (gemm128_storeBounds (fun x hx => by
        rw [hSites, gemm128Ablation2x4Hoisted1Deep_storeSites] at hx; exact hx)
      u32s wgX wgY hN128 hBoundC) kernarg hka hbmInit wgZ hWP stF hRun
  exact ⟨fun r c hr hc => by rw [hH]; exact hQ.1 r c hr hc, fun a ha => by rw [hH]; exact hQ.2 a ha⟩

set_option maxHeartbeats 800000 in
/-- **Rescheduled 2-deep `128×128` GEMM with in-flight memory operations.** As
`gemm128Ablation1Deep_sched_inflight_refines_hbm_bv` for kernels schedule-equivalent to kernel D
(`multiWaveWmmaGemm128FastRdna3HK`), `K = 16 * (2 * KH + 2)`. -/
theorem gemm128Fast_sched_inflight_refines_hbm_bv {cand : HKernel}
    (hEq : Sched.schedEquivK 8 multiWaveWmmaGemm128FastRdna3HK cand = true)
    (hI : cand.inflightCheck 8 = true)
    (hSafe : CfgSafe (compileKernel (lowerHKernel cand)).toSbCfg)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches cand ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun (elideFallthrough (compileKernel (lowerHKernel cand)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig cand) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) := by
  have hWP0 := wgFastGemm128_epilogue_execWP
    "multi_wave_wmma_gemm128_fast_rdna3" "mw128_fast_wmma_gemm_grid" [] none
    ptrs u32s (fun _ h => by cases h) hbmInit wgX wgY Amat BmatT
    hInitA hInitB hBoundA hBoundB hN128 hBoundC id (fun _ _ _ _ _ _ hA => fastAccInv_to_transform hA)
  have hWP := Sched.execWP_init_of_schedEquivK (ref := multiWaveWmmaGemm128FastRdna3HK) hEq
    hbmInit wgX wgY ptrs u32s hWP0
  have hSites := Sched.storeSites_of_schedEquivK hEq
  intro stF hRun
  obtain ⟨hstF, hH, _, hQ⟩ := lowerHKernel_inflightFt_of_check hI hSafe
    ptrs u32s wgX wgY (gemm128_storeBounds (fun x hx => by rw [hSites] at hx; exact hx)
      u32s wgX wgY hN128 hBoundC) kernarg hka hbmInit wgZ hWP stF hRun
  exact ⟨fun r c hr hc => by rw [hH]; exact hQ.1 r c hr hc, fun a ha => by rw [hH]; exact hQ.2 a ha⟩

end OpLean.High
