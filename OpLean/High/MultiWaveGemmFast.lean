/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.MultiWaveGemmFastLoop

/-!
# Zero-Abstraction-Tax RDNA3 WMMA GEMM Bit-Exact Refinement (`OpLean.High.MultiWaveGemmFast`)

Instantiates `wgFastGemm128_epilogue_refines_hbm_bv` for the pure `128×128×32` GEMM kernel (`epilogue := none`)
and derives both the unrestricted `BitVec 16` refinement theorem and the exact natural-number corollary.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang OpLean.AMDGPU OpLean.High.Examples

variable [OpLean.Lang.HwFp]

set_option maxHeartbeats 800000 in
/-- **Unrestricted `BitVec 16` End-to-End Theorem for `multiWaveWmmaGemm128FastRdna3Verified`**:
Proves under schedule-universal `BvWgExec` (all `8!` wave interleavings) for arbitrary `BitVec 16`
matrices `Amat` and `BmatT` that every entry `(r, c)` inside the `128×128` CTA C-tile equals
`wmmaBlockDotBv Amat BmatT (2 * kh + 2) (128 * wgY + r) (128 * wgX + c)`, and all out-of-tile HBM
words preserve `hbmInit` unchanged. -/
theorem multiWaveWmmaGemm128FastRdna3_wg_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128FastRdna3HK ptrs u32s kernarg)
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
    ∃ stF : BvWorkgroupState 8 32,
      BvWgExec multiWaveWmmaGemm128FastRdna3Verified.compiled
        (abiInitBvWorkgroupState 8 32 multiWaveWmmaGemm128FastRdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ r c : Nat, r < 128 → c < 128 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
          wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a) :=
  wgFastGemm128_epilogue_refines_hbm_bv
    "multi_wave_wmma_gemm128_fast_rdna3" "mw128_fast_wmma_gemm_grid" [] none
    multiWaveWmmaGemm128FastRdna3Verified rfl multiWaveWmmaGemm128FastRdna3_wf
    ptrs u32s kernarg (fun _ h => by cases h) hka hbmInit wgX wgY wgZ Amat BmatT
    hInitA hInitB hBoundA hBoundB hN128 hBoundC id (fun _ _ _ _ _ _ hA => fastAccInv_to_transform hA)

theorem multiWaveWmmaGemm128FastRdna3_wg_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128FastRdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → Nat)
    (hA_lt : ∀ r k, r < 128 → k < 16 * (2 * (u32s 2).toNat + 2) → Amat (128 * wgY + r) k < 256)
    (hB_lt : ∀ c k, c < 128 → k < 16 * (2 * (u32s 2).toNat + 2) → BmatT (128 * wgX + c) k < 256)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (natToBf16Bits (Amat (128 * wgY + r) (2 * j))) (natToBf16Bits (Amat (128 * wgY + r) (2 * j + 1))))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (natToBf16Bits (BmatT (128 * wgX + c) (2 * j))) (natToBf16Bits (BmatT (128 * wgX + c) (2 * j + 1))))
    (hTotLt : ∀ r c, r < 128 → c < 128 →
      (∑ k : Fin (16 * (2 * (u32s 2).toNat + 2)), Amat (128 * wgY + r) k.val * BmatT (128 * wgX + c) k.val) < 2 ^ 24)
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32)
    (hW : WmmaIntExact HwFp.wmmaDot) :
    ∃ stF : BvWorkgroupState 8 32,
      BvWgExec multiWaveWmmaGemm128FastRdna3Verified.compiled
        (abiInitBvWorkgroupState 8 32 multiWaveWmmaGemm128FastRdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ r c : Nat, r < 128 → c < 128 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
          natToF32Bits
            (∑ k : Fin (16 * (2 * (u32s 2).toNat + 2)), Amat (128 * wgY + r) k.val * BmatT (128 * wgX + c) k.val)) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a) := by
  obtain ⟨stF, hWg, hTile, hFrame⟩ :=
    multiWaveWmmaGemm128FastRdna3_wg_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ
      (fun r k => natToBf16Bits (Amat r k)) (fun c k => natToBf16Bits (BmatT c k))
      hInitA hInitB hBoundA hBoundB hN128 hBoundC
  refine ⟨stF, hWg, fun r c hr hc => ?_, hFrame⟩
  rw [hTile r c hr hc, wmmaBlockDotBv_nat Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)
      (fun k hk => hA_lt r k hr hk) (fun k hk => hB_lt c k hc hk)
      (by rw [matNatDotSum_eq_sum]; exact hTotLt r c hr hc), matNatDotSum_eq_sum]

end OpLean.High
