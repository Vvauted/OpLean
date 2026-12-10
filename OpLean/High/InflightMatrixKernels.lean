/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.AsyncLoweringG
public import OpLean.High.InflightCrossCertsU
public import OpLean.High.InflightCrossCertUnhoist
public import OpLean.High.InflightCrossCertFa2
public import OpLean.High.MultiWaveGemm
public import OpLean.High.GemmAblationHoisted1Deep
public import OpLean.High.FlashAttentionRdna3

/-!
# Emitted-Binary In-Flight Soundness for Unhoisted Multi-Wave GEMM & FlashAttention-2
(`OpLean.High.InflightMatrixKernels`)

Proves `InflightFtRun vk.emitted` from the padded hardware launch state
`abiLaunchBvWorkgroupState vk.emitted.userSgprPad` for the remaining 4 high-level cooperative
matrix and attention kernels on `gfx1100`:

1. **`multiWaveWmmaGemm64Rdna3_emitted_inflight_refines_hbm`** (`64×64×16`, 4 waves = 128 threads).
2. **`multiWaveWmmaGemm128Rdna3_emitted_inflight_refines_hbm`** (`128×128×16`, 8 waves = 256 threads).
3. **`gemm128Ablation2x4Unhoisted_emitted_inflight_refines_hbm_bv`** (`128×128×16`, 8 waves, 1-deep unhoisted Variant B).
4. **`flashAttn2Rdna3_emitted_inflight_refines_hbm_bv`** (`64×64` CTA, `D = 64`, 4 waves = 128 threads, online softmax + BF16 LDS packing).
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High.Examples
open OpLean.High.CrossCertsU

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Decidable `cfgAsyncCheckG`, `progInflightWf`, and `wgpTailCheck`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm64Rdna3_cfgAsyncCheckG :
    multiWaveWmmaGemm64Rdna3HK.cfgAsyncCheckG 4 = true := by decide +kernel

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm64Rdna3_progInflightWf :
    progInflightWf (compileKernel (lowerHKernel multiWaveWmmaGemm64Rdna3HK)) = true := by
  decide +kernel

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm64Rdna3_wgpTailCheck :
    wgpTailCheck (compileKernel (lowerHKernel multiWaveWmmaGemm64Rdna3HK)) = true := by
  decide +kernel

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm128Rdna3_cfgAsyncCheckG :
    multiWaveWmmaGemm128Rdna3HK.cfgAsyncCheckG 8 = true := by decide +kernel

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm128Rdna3_progInflightWf :
    progInflightWf (compileKernel (lowerHKernel multiWaveWmmaGemm128Rdna3HK)) = true := by
  decide +kernel

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 32768 in
theorem multiWaveWmmaGemm128Rdna3_wgpTailCheck :
    wgpTailCheck (compileKernel (lowerHKernel multiWaveWmmaGemm128Rdna3HK)) = true := by
  decide +kernel

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 32768 in
theorem gemm128Ablation2x4Unhoisted_cfgAsyncCheckG :
    gemm128Ablation2x4UnhoistedHK.cfgAsyncCheckG 8 = true := by decide +kernel

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 32768 in
theorem gemm128Ablation2x4Unhoisted_progInflightWf :
    progInflightWf (compileKernel (lowerHKernel gemm128Ablation2x4UnhoistedHK)) = true := by
  decide +kernel

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 32768 in
theorem gemm128Ablation2x4Unhoisted_wgpTailCheck :
    wgpTailCheck (compileKernel (lowerHKernel gemm128Ablation2x4UnhoistedHK)) = true := by
  decide +kernel

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 32768 in
theorem flashAttn2Rdna3_cfgAsyncCheckG :
    flashAttn2Rdna3HK.cfgAsyncCheckG 4 = true := by decide +kernel

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 32768 in
theorem flashAttn2Rdna3_progInflightWf :
    progInflightWf (compileKernel (lowerHKernel flashAttn2Rdna3HK)) = true := by
  decide +kernel

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 32768 in
theorem flashAttn2Rdna3_wgpTailCheck :
    wgpTailCheck (compileKernel (lowerHKernel flashAttn2Rdna3HK)) = true := by
  decide +kernel

-- ===========================================================================
-- 2. Arithmetic Store-Site Bounds (`HStoreBoundsOk`)
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm64Rdna3_storeSites :
    multiWaveWmmaGemm64Rdna3HK.body.storeSites =
      [(2, 1, mw64LayoutC 0 0), (2, 1, mw64LayoutC 0 1),
       (2, 1, mw64LayoutC 1 0), (2, 1, mw64LayoutC 1 1)] := by decide +kernel

theorem gemm64_storeBounds (u32s : Nat → BitVec 32) (wgX wgY : Nat)
    (hN64 : 64 * wgX + 64 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((64 * wgY + 64) * (u32s 1).toNat + (64 * wgX + 64)) < 2 ^ 32) :
    HStoreBoundsOk 4 multiWaveWmmaGemm64Rdna3HK.body.storeSites u32s wgX wgY := by
  intro tid ld lay hSite
  rw [multiWaveWmmaGemm64Rdna3_storeSites] at hSite
  have hSpec : tid = 2 ∧ ld = 1 ∧ ∃ sr sc, sr < 2 ∧ sc < 2 ∧ lay = mw64LayoutC sr sc := by
    simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at hSite
    rcases hSite with h | h | h | h <;>
      obtain ⟨rfl, rfl, rfl⟩ := h <;>
      exact ⟨rfl, rfl, _, _, by decide, by decide, rfl⟩
  obtain ⟨rfl, rfl, sr, sc, hsr, hsc, rfl⟩ := hSpec
  refine ⟨fun w => ?_, fun w => ?_⟩
  · have hw := w.isLt
    simp only [mw64LayoutC, evalStoreColBase, waveGridCol]
    omega
  · have hw := w.isLt
    simp only [mw64LayoutC, evalStoreRowBase, evalStoreColBase, waveGridRow, waveGridCol]
    have hmul := Nat.mul_le_mul_right (u32s 1).toNat
      (show 16 * (4 * wgY) + 16 * (2 * (w.val / 2) + sr) + 16 ≤ 64 * wgY + 64 by omega)
    omega

omit [OpLean.Lang.HwFp] in
theorem multiWaveWmmaGemm128Rdna3_storeSites :
    multiWaveWmmaGemm128Rdna3HK.body.storeSites =
      [(2, 1, mw128LayoutC 0 0), (2, 1, mw128LayoutC 0 1),
       (2, 1, mw128LayoutC 1 0), (2, 1, mw128LayoutC 1 1),
       (2, 1, mw128LayoutC 2 0), (2, 1, mw128LayoutC 2 1),
       (2, 1, mw128LayoutC 3 0), (2, 1, mw128LayoutC 3 1)] := by decide +kernel

theorem mw128_storeBounds (u32s : Nat → BitVec 32) (wgX wgY : Nat)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    HStoreBoundsOk 8 multiWaveWmmaGemm128Rdna3HK.body.storeSites u32s wgX wgY := by
  intro tid ld lay hSite
  rw [multiWaveWmmaGemm128Rdna3_storeSites] at hSite
  have hSpec : tid = 2 ∧ ld = 1 ∧ ∃ sr sc, sr < 4 ∧ sc < 2 ∧ lay = mw128LayoutC sr sc := by
    simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at hSite
    rcases hSite with h | h | h | h | h | h | h | h <;>
      obtain ⟨rfl, rfl, rfl⟩ := h <;>
      exact ⟨rfl, rfl, _, _, by decide, by decide, rfl⟩
  obtain ⟨rfl, rfl, sr, sc, hsr, hsc, rfl⟩ := hSpec
  refine ⟨fun w => ?_, fun w => ?_⟩
  · have hw := w.isLt
    simp only [mw128LayoutC, evalStoreColBase, waveGridCol]
    omega
  · have hw := w.isLt
    simp only [mw128LayoutC, evalStoreRowBase, evalStoreColBase, waveGridRow, waveGridCol]
    have hmul := Nat.mul_le_mul_right (u32s 1).toNat
      (show 16 * (8 * wgY) + 16 * (4 * (w.val / 4) + sr) + 16 ≤ 128 * wgY + 128 by omega)
    omega

omit [OpLean.Lang.HwFp] in
theorem gemm128Ablation2x4Unhoisted_storeSites :
    gemm128Ablation2x4UnhoistedHK.body.storeSites =
      multiWaveWmmaGemm128FastRdna3HK.body.storeSites := by decide +kernel

omit [OpLean.Lang.HwFp] in
theorem flashAttn2Rdna3_storeSites :
    flashAttn2Rdna3HK.body.storeSites =
      [(3, 1, fa2LayoutO 0), (3, 1, fa2LayoutO 1),
       (3, 1, fa2LayoutO 2), (3, 1, fa2LayoutO 3)] := by decide +kernel

omit [OpLean.Lang.HwFp] in
private theorem fa2_bound_aux (X wv d : Nat) (hwv : wv < 4) (hd : d < 4)
    (hB : 4 * ((X + 64) * 64 + 64) < 2 ^ 32) :
    4 * ((X + 16 * wv + 16) * 64 + (0 + 16 * d + 16)) < 2 ^ 32 := by
  have h1 : X + 16 * wv + 16 ≤ X + 64 := by omega
  have h2 : 0 + 16 * d + 16 ≤ 64 := by omega
  exact Nat.lt_of_le_of_lt
    (Nat.mul_le_mul_left 4 (Nat.add_le_add (Nat.mul_le_mul_right 64 h1) h2)) hB

theorem fa2_storeBounds (u32s : Nat → BitVec 32) (wgX wgY : Nat)
    (hN : (u32s 0).toNat = 64 * (u32s 2).toNat)
    (hD : (u32s 1).toNat = 64)
    (hBoundO : 4 * ((64 * (wgX * (u32s 2).toNat + wgY) + 64) * 64 + 64) < 2 ^ 32) :
    HStoreBoundsOk 4 flashAttn2Rdna3HK.body.storeSites u32s wgX wgY := by
  intro tid ld lay hSite
  rw [flashAttn2Rdna3_storeSites] at hSite
  have hSpec : tid = 3 ∧ ld = 1 ∧ ∃ d, d < 4 ∧ lay = fa2LayoutO d := by
    simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at hSite
    rcases hSite with h | h | h | h <;>
      obtain ⟨rfl, rfl, rfl⟩ := h <;>
      exact ⟨rfl, rfl, _, by decide, rfl⟩
  obtain ⟨rfl, rfl, d, hd, rfl⟩ := hSpec
  have hRowB : evalStoreRowBase (fa2LayoutO d) wgX wgY 4 u32s =
      64 * (wgX * (u32s 2).toNat + wgY) := by
    simp [fa2LayoutO, evalStoreRowBase, hN]; ring
  have hColB : evalStoreColBase (fa2LayoutO d) wgX 4 = 0 := rfl
  refine ⟨fun w => ?_, fun w => ?_⟩
  · rw [hColB, hD]; simp [fa2LayoutO, waveGridCol]; omega
  · have hw := w.isLt
    rw [hRowB, hColB, hD]
    have hRG : waveGridRow w.val (fa2LayoutO d) = w.val := by
      simp [fa2LayoutO, waveGridRow]
    have hCG : waveGridCol w.val (fa2LayoutO d) = d := by
      simp [fa2LayoutO, waveGridCol]; omega
    rw [hRG, hCG]
    have hwv : w.val < 4 := hw
    generalize 64 * (wgX * (u32s 2).toNat + wgY) = X at hBoundO ⊢
    generalize w.val = wv at hwv ⊢
    exact fa2_bound_aux X wv d hwv hd hBoundO

-- ===========================================================================
-- 3. Emitted-Binary In-Flight Theorems (`InflightFtRun vk.emitted`)
-- ===========================================================================

/-- **Emitted-binary asynchronous in-flight refinement for `multiWaveWmmaGemm64Rdna3Verified`**
(`64×64×16`, 4 waves = 128 threads, double-buffered XOR-swizzled LDS). -/
theorem multiWaveWmmaGemm64Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm64Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (Amat BmatT : Nat → Nat → Nat)
    (hA_lt : ∀ r k, r < 64 → k < 16 * (2 * (u32s 2).toNat + 1) → Amat (64 * wgY + r) k < 256)
    (hB_lt : ∀ c k, c < 64 → k < 16 * (2 * (u32s 2).toNat + 1) → BmatT (64 * wgX + c) k < 256)
    (hInitA : ∀ r j, r < 64 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((64 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (natToBf16Bits (Amat (64 * wgY + r) (2 * j)))
                     (natToBf16Bits (Amat (64 * wgY + r) (2 * j + 1))))
    (hInitB : ∀ c j, c < 64 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((64 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (natToBf16Bits (BmatT (64 * wgX + c) (2 * j)))
                     (natToBf16Bits (BmatT (64 * wgX + c) (2 * j + 1))))
    (hTotLt : ∀ r c, r < 64 → c < 64 →
      (∑ k : Fin (16 * (2 * (u32s 2).toNat + 1)),
        Amat (64 * wgY + r) k.val * BmatT (64 * wgX + c) k.val) < 2 ^ 24)
    (hBoundA : 2 * ((64 * wgY + 64) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((64 * wgX + 64) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hN64 : 64 * wgX + 64 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((64 * wgY + 64) * (u32s 1).toNat + (64 * wgX + 64)) < 2 ^ 32)
    (hW : WmmaIntExact HwFp.wmmaDot) :
    ∀ stF : BvWorkgroupState 4 32,
      InflightFtRun multiWaveWmmaGemm64Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState multiWaveWmmaGemm64Rdna3Verified.emitted.userSgprPad 4 32
          multiWaveWmmaGemm64Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ r c : Nat, r < 64 → c < 64 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((64 * wgY + r) * (u32s 1).toNat + (64 * wgX + c)))) =
          natToF32Bits
            (∑ k : Fin (16 * (2 * (u32s 2).toNat + 1)),
              Amat (64 * wgY + r) k.val * BmatT (64 * wgX + c) k.val)) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 64 → c < 64 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((64 * wgY + r) * (u32s 1).toNat + (64 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a) := by
  intro stF hRun
  obtain ⟨hstF, hHbmEq, _, hQ⟩ :=
    lowerHKernel_emitted_inflightFt_of_checkG multiWaveWmmaGemm64Rdna3Verified rfl
      multiWaveWmmaGemm64Rdna3_cfgAsyncCheckG
      multiWaveWmmaGemm64Rdna3_progInflightWf
      multiWaveWmmaGemm64Rdna3_wgpTailCheck
      multiWaveWmmaGemm64Rdna3_crossCheck
      ptrs u32s wgX wgY (gemm64_storeBounds u32s wgX wgY hN64 hBoundC)
      kernarg hka hbmInit wgZ
      (multiWaveWmmaGemm64Rdna3_execWP ptrs u32s hbmInit wgX wgY Amat BmatT hA_lt hB_lt
        hInitA hInitB hTotLt hBoundA hBoundB hN64 hBoundC)
      stF hRun
  exact ⟨fun r c hr hc => by rw [hHbmEq]; exact hQ.1 r c hr hc,
         fun a ha => by rw [hHbmEq]; exact hQ.2 a ha⟩

/-- **Emitted-binary asynchronous in-flight refinement for `multiWaveWmmaGemm128Rdna3Verified`**
(`128×128×16`, 8 waves = 256 threads, `4×2` C sub-tiles, double-buffered XOR-swizzled LDS). -/
theorem multiWaveWmmaGemm128Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (Amat BmatT : Nat → Nat → Nat)
    (hA_lt : ∀ r k, r < 128 → k < 16 * (2 * (u32s 2).toNat + 1) → Amat (128 * wgY + r) k < 256)
    (hB_lt : ∀ c k, c < 128 → k < 16 * (2 * (u32s 2).toNat + 1) → BmatT (128 * wgX + c) k < 256)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (natToBf16Bits (Amat (128 * wgY + r) (2 * j)))
                     (natToBf16Bits (Amat (128 * wgY + r) (2 * j + 1))))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (natToBf16Bits (BmatT (128 * wgX + c) (2 * j)))
                     (natToBf16Bits (BmatT (128 * wgX + c) (2 * j + 1))))
    (hTotLt : ∀ r c, r < 128 → c < 128 →
      (∑ k : Fin (16 * (2 * (u32s 2).toNat + 1)),
        Amat (128 * wgY + r) k.val * BmatT (128 * wgX + c) k.val) < 2 ^ 24)
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32)
    (hW : WmmaIntExact HwFp.wmmaDot) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun multiWaveWmmaGemm128Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState multiWaveWmmaGemm128Rdna3Verified.emitted.userSgprPad 8 32
          multiWaveWmmaGemm128Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ r c : Nat, r < 128 → c < 128 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
          natToF32Bits
            (∑ k : Fin (16 * (2 * (u32s 2).toNat + 1)),
              Amat (128 * wgY + r) k.val * BmatT (128 * wgX + c) k.val)) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a) := by
  intro stF hRun
  obtain ⟨hstF, hHbmEq, _, hQ⟩ :=
    lowerHKernel_emitted_inflightFt_of_checkG multiWaveWmmaGemm128Rdna3Verified rfl
      multiWaveWmmaGemm128Rdna3_cfgAsyncCheckG
      multiWaveWmmaGemm128Rdna3_progInflightWf
      multiWaveWmmaGemm128Rdna3_wgpTailCheck
      multiWaveWmmaGemm128Rdna3_crossCheck
      ptrs u32s wgX wgY (mw128_storeBounds u32s wgX wgY hN128 hBoundC)
      kernarg hka hbmInit wgZ
      (multiWaveWmmaGemm128Rdna3_execWP ptrs u32s hbmInit wgX wgY Amat BmatT hA_lt hB_lt
        hInitA hInitB hTotLt hBoundA hBoundB hN128 hBoundC)
      stF hRun
  exact ⟨fun r c hr hc => by rw [hHbmEq]; exact hQ.1 r c hr hc,
         fun a ha => by rw [hHbmEq]; exact hQ.2 a ha⟩

/-- **Emitted-binary asynchronous in-flight refinement for `gemm128Ablation2x4UnhoistedVerified`**
(**Variant B**: `128×128×16`, 8 waves, `2×4` sub-tiles, unhoisted addresses, 1-deep prefetch). -/
theorem gemm128Ablation2x4Unhoisted_emitted_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches gemm128Ablation2x4UnhoistedHK ptrs u32s kernarg)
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
      InflightFtRun gemm128Ablation2x4UnhoistedVerified.emitted
        (abiLaunchBvWorkgroupState gemm128Ablation2x4UnhoistedVerified.emitted.userSgprPad 8 32
          gemm128Ablation2x4UnhoistedVerified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ r c : Nat, r < 128 → c < 128 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
          wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 1) (128 * wgY + r) (128 * wgX + c)) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a) := by
  intro stF hRun
  obtain ⟨hstF, hHbmEq, _, hQ⟩ :=
    lowerHKernel_emitted_inflightFt_of_checkG gemm128Ablation2x4UnhoistedVerified rfl
      gemm128Ablation2x4Unhoisted_cfgAsyncCheckG
      gemm128Ablation2x4Unhoisted_progInflightWf
      gemm128Ablation2x4Unhoisted_wgpTailCheck
      gemm128Ablation2x4Unhoisted_crossCheck
      ptrs u32s wgX wgY
      (gemm128_storeBounds (fun x hx => gemm128Ablation2x4Unhoisted_storeSites ▸ hx)
        u32s wgX wgY hN128 hBoundC)
      kernarg hka hbmInit wgZ
      (wgGemm128Ablation1Deep_execWP "gemm128_ablation_2x4_unhoisted" none
        ptrs u32s hbmInit wgX wgY Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)
      stF hRun
  exact ⟨fun r c hr hc => by rw [hHbmEq]; exact hQ.1 r c hr hc,
         fun a ha => by rw [hHbmEq]; exact hQ.2 a ha⟩

/-- **Emitted-binary asynchronous in-flight refinement for `flashAttn2Rdna3Verified`**
(`Br = 64, Bc = 64, D = 64`, 4 waves = 128 threads, online softmax + BF16 LDS packing). -/
theorem flashAttn2Rdna3_emitted_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches flashAttn2Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (Qmat Kmat VTmat : Nat → Nat → BitVec 16)
    (hN : (u32s 0).toNat = 64 * (u32s 2).toNat)
    (hD : (u32s 1).toNat = 64)
    (hInitQ : ∀ r j, r < 64 → 2 * j < 64 →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((64 * (wgX * (u32s 2).toNat + wgY) + r) * 64 + 2 * j))) =
        packBf16Pair (Qmat (64 * (wgX * (u32s 2).toNat + wgY) + r) (2 * j))
                     (Qmat (64 * (wgX * (u32s 2).toNat + wgY) + r) (2 * j + 1)))
    (hInitK : ∀ kvIdx r j, kvIdx < (u32s 2).toNat → r < 64 → 2 * j < 64 →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((64 * (wgX * (u32s 2).toNat + kvIdx) + r) * 64 + 2 * j))) =
        packBf16Pair (Kmat (64 * (wgX * (u32s 2).toNat + kvIdx) + r) (2 * j))
                     (Kmat (64 * (wgX * (u32s 2).toNat + kvIdx) + r) (2 * j + 1)))
    (hInitVT : ∀ dCol kvIdx j, dCol < 64 → kvIdx < (u32s 2).toNat →
        64 * kvIdx ≤ 2 * j → 2 * j < 64 * kvIdx + 64 →
      hbmInit (ptrs 2 + BitVec.ofNat 64 (2 * ((64 * wgX + dCol) * (64 * (u32s 2).toNat) + 2 * j))) =
        packBf16Pair (VTmat (64 * wgX + dCol) (2 * j))
                     (VTmat (64 * wgX + dCol) (2 * j + 1)))
    (hBoundQ : 2 * ((64 * (wgX * (u32s 2).toNat + wgY) + 64) * 64 + 64) < 2 ^ 32)
    (hBoundK : 2 * ((64 * (wgX * (u32s 2).toNat + (u32s 2).toNat) + 64) * 64 + 64) < 2 ^ 32)
    (hBoundVT : 2 * ((64 * wgX + 64) * (64 * (u32s 2).toNat) + (64 * (u32s 2).toNat + 16)) < 2 ^ 32)
    (hBoundO : 4 * ((64 * (wgX * (u32s 2).toNat + wgY) + 64) * 64 + 64) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 4 32,
      InflightFtRun flashAttn2Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState flashAttn2Rdna3Verified.emitted.userSgprPad 4 32
          flashAttn2Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ r c : Nat, r < 64 → c < 64 →
        stF.hbm (ptrs 3 + BitVec.ofNat 64 (4 * ((64 * (wgX * (u32s 2).toNat + wgY) + r) * 64 + c))) =
          fa2FinalOut Qmat Kmat VTmat (u32s 3) wgX wgY (u32s 2).toNat r c) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 64 → c < 64 →
          ptrs 3 + BitVec.ofNat 64 (4 * ((64 * (wgX * (u32s 2).toNat + wgY) + r) * 64 + c)) ≠ a) →
        stF.hbm a = hbmInit a) := by
  intro stF hRun
  obtain ⟨hstF, hHbmEq, _, hQ⟩ :=
    lowerHKernel_emitted_inflightFt_of_checkG flashAttn2Rdna3Verified rfl
      flashAttn2Rdna3_cfgAsyncCheckG
      flashAttn2Rdna3_progInflightWf
      flashAttn2Rdna3_wgpTailCheck
      flashAttn2Rdna3_crossCheck
      ptrs u32s wgX wgY (fa2_storeBounds u32s wgX wgY hN hD hBoundO)
      kernarg hka hbmInit wgZ
      (flashAttn2Rdna3_execWP ptrs u32s hbmInit wgX wgY Qmat Kmat VTmat hN hD
        hInitQ hInitK hInitVT hBoundQ hBoundK hBoundVT hBoundO)
      stF hRun
  exact ⟨fun r c hr hc => by rw [hHbmEq]; exact hQ.1 r c hr hc,
         fun a ha => by rw [hHbmEq]; exact hQ.2 a ha⟩

end OpLean.High
