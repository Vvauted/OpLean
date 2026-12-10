/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.AsyncAuto
public import OpLean.High.GemmAsyncChecks
public import OpLean.High.GemmAblationHoisted1Deep
public import OpLean.High.MultiWaveGemmFast
public import OpLean.High.GemmAblationHoisted1DeepCert
public import OpLean.High.MultiWaveGemmFastCert

/-!
# Functional Correctness of the Hoisted GEMM Kernels under Free-Running Waves
(`OpLean.High.GemmAsync`)

For the two hoisted `128×128` GEMM kernels, the instruction trace of the compiled kernel body
(`(lowerHKernel hk).body`, after wait insertion) is executed by eight waves that each run at their
own pace and synchronise only at `s_barrier` (`BvWgAsyncExec`). Every such execution that runs to
completion writes the GEMM result into the workgroup's output tile and leaves all other global
memory unchanged.

The proofs combine the kernel-specific `StrongIR` proofs (`…_execWP`) with the generic
theorem `lowerHKernel_async_of_check` of `OpLean.High.AsyncAuto`: the per-kernel side
conditions are one decidable check `HKernel.asyncCheck` per kernel, and the store bounds follow
from `hN128`/`hBoundC` (`gemm128_storeBounds`).
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
theorem gemm128Ablation2x4Hoisted1Deep_asyncCheck :
    gemm128Ablation2x4Hoisted1DeepHK.asyncCheck 8 = true := by decide

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
theorem multiWaveWmmaGemm128FastRdna3_asyncCheck :
    multiWaveWmmaGemm128FastRdna3HK.asyncCheck 8 = true := by decide

set_option maxHeartbeats 800000 in
/-- **Gemm-IR-1 (one-deep prefetch) under free-running waves.** The instruction trace `tr` of the
compiled kernel body, run from the ABI initial state by eight waves that synchronise only at
barriers, ends — whatever the interleaving — in a state whose `128×128` output tile holds
`wmmaBlockDotBv Amat BmatT (2 * KH + 1)` and whose other global memory is unchanged. -/
theorem gemm128Ablation2x4Hoisted1Deep_async_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches gemm128Ablation2x4Hoisted1DeepHK ptrs u32s kernarg)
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
    ∃ tr : MProg 32,
      GTrace (lowerHKernel gemm128Ablation2x4Hoisted1DeepHK).body
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig gemm128Ablation2x4Hoisted1DeepHK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) tr ∧
      ∀ stF : BvWorkgroupState 8 32,
        BvWgAsyncExec (MProg.toProg tr)
          ⟨abiInitBvWorkgroupState 8 32 (buildAbiConfig gemm128Ablation2x4Hoisted1DeepHK) hbmInit
            kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ), fun _ => 0⟩
          ⟨stF, fun _ => tr.length⟩ →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 1) (128 * wgY + r) (128 * wgX + c)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) := by
  have hWP := wgGemm128Ablation1Deep_execWP "gemm128_ablation_2x4_hoisted_1deep"
    (some gemm128HoistSpec) ptrs u32s hbmInit wgX wgY Amat BmatT
    hInitA hInitB hBoundA hBoundB hN128 hBoundC
  obtain ⟨tr, hT, hAll⟩ := lowerHKernel_async_of_check gemm128Ablation2x4Hoisted1Deep_asyncCheck
    ptrs u32s wgX wgY (gemm128_storeBounds (fun x hx => gemm128Ablation2x4Hoisted1Deep_storeSites ▸ hx)
      u32s wgX wgY hN128 hBoundC) kernarg hka hbmInit wgZ hWP
  refine ⟨tr, hT, fun stF hEx => ?_⟩
  obtain ⟨hstF, hH, _, hQ⟩ := hAll stF hEx
  exact ⟨fun r c hr hc => by rw [hH]; exact hQ.1 r c hr hc, fun a ha => by rw [hH]; exact hQ.2 a ha⟩

set_option maxHeartbeats 800000 in
/-- **Gemm-IR (two-deep prefetch) under free-running waves.** As
`gemm128Ablation2x4Hoisted1Deep_async_refines_hbm_bv`, for `K = 32 * (KH + 1)`. -/
theorem multiWaveWmmaGemm128FastRdna3_async_refines_hbm_bv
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
    ∃ tr : MProg 32,
      GTrace (lowerHKernel multiWaveWmmaGemm128FastRdna3HK).body
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128FastRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) tr ∧
      ∀ stF : BvWorkgroupState 8 32,
        BvWgAsyncExec (MProg.toProg tr)
          ⟨abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128FastRdna3HK) hbmInit
            kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ), fun _ => 0⟩
          ⟨stF, fun _ => tr.length⟩ →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) := by
  have hWP := wgFastGemm128_epilogue_execWP
    "multi_wave_wmma_gemm128_fast_rdna3" "mw128_fast_wmma_gemm_grid" [] none
    ptrs u32s (fun _ h => by cases h) hbmInit wgX wgY Amat BmatT
    hInitA hInitB hBoundA hBoundB hN128 hBoundC id (fun _ _ _ _ _ _ hA => fastAccInv_to_transform hA)
  obtain ⟨tr, hT, hAll⟩ := lowerHKernel_async_of_check multiWaveWmmaGemm128FastRdna3_asyncCheck
    ptrs u32s wgX wgY (gemm128_storeBounds (fun _ hx => hx) u32s wgX wgY hN128 hBoundC)
    kernarg hka hbmInit wgZ hWP
  refine ⟨tr, hT, fun stF hEx => ?_⟩
  obtain ⟨hstF, hH, _, hQ⟩ := hAll stF hEx
  exact ⟨fun r c hr hc => by rw [hH]; exact hQ.1 r c hr hc, fun a ha => by rw [hH]; exact hQ.2 a ha⟩

end OpLean.High
