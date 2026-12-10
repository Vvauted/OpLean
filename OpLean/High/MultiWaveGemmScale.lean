/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.MultiWaveGemmScaleDefs
public import OpLean.High.MultiWaveGemmFastLoop

/-!
# Zero-New-Primitive Fused GEMM + Runtime Scalar Scale Verification (`OpLean.High.MultiWaveGemmScale`)

Instantiates `wgFastGemm128_epilogue_refines_hbm_bv` with `tileBroadcast_u32Param_scratch_ok` and
`tileMapElem_acc8_binary_reg_ok`.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang OpLean.AMDGPU OpLean.High.Examples

variable [OpLean.Lang.HwFp]

set_option maxHeartbeats 800000 in
/-- The epilogue obligation (`hEp`) of `wgFastGemm128_epilogue_execWP` for `multiWaveWmmaGemm128ScaleRdna3HK`. -/
theorem multiWaveWmmaGemm128ScaleRdna3_epilogue_ok
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY : Nat) (Amat BmatT : Nat → Nat → BitVec 16) :
    ∀ stPost : HWgMatrixState 8,
      stPost.hbm = hbmInit → stPost.wgX = wgX → stPost.wgY = wgY →
      stPost.ptrs = ptrs → stPost.u32s = u32s →
      FastAccInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) stPost →
      HWgMatrixExecWP (mkFastGemm128HK "multi_wave_wmma_gemm128_scale_rdna3" "mw128_scale_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleEpilogue)) 8 mw128ScaleEpilogue stPost
        (fun stAfter =>
          stAfter.hbm = hbmInit ∧ stAfter.wgX = wgX ∧ stAfter.wgY = wgY ∧
          stAfter.ptrs = ptrs ∧ stAfter.u32s = u32s ∧
          FastAccTransformInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) (fun x => f32Mul x (u32s 3)) stAfter) :=
  fun stPost hH hX hY hP hU hAcc => by
    change HWgMatrixExecWP _ 8
      (.seq (.tileMapElem (.vec 0 8) .mov (.u32Param 3) (.reg (.vec 0 8)) 0)
        (mkFastAcc8Seq (fun acc => .tileMapElem acc .fmul (.reg acc) (.reg (.vec 0 8)) 1)))
      stPost _
    let Mid : HWgMatrixState 8 → Prop := fun s1 =>
      s1.hbm = hbmInit ∧ s1.wgX = wgX ∧ s1.wgY = wgY ∧ s1.ptrs = ptrs ∧ s1.u32s = u32s ∧
      ScratchValOk (.vec 0 8) (u32s 3) s1 ∧ FastAccTransformInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) id s1
    refine .seq Mid _ (tileBroadcast_u32Param_scratch_ok (.vec 0 8) (by decide) 3 stPost fun s1 h1 _ h3 h4 h5 h6 _ _ _ hK hSc => ?_) ?_
    · rw [hU] at hSc
      exact ⟨h1.trans hH, h3.trans hX, h4.trans hY, h5.trans hP, h6.trans hU, hSc,
        fastAcc_preserve_of_scratch (fastAccInv_to_transform hAcc) hK⟩
    · rintro s1 ⟨h1, h3, h4, h5, h6, hSc, hAcc1⟩
      exact tileMapElem_acc8_binary_reg_ok _ .fmul rfl rfl (.vec 0 8) (by decide) (u32s 3) 1
        wgX wgY (2 * (u32s 2).toNat + 2) Amat BmatT id s1 hSc hAcc1
        fun sF hF1 _ hF3 hF4 hF5 hF6 _ _ _ hFAcc =>
          ⟨hF1.trans h1, hF3.trans h3, hF4.trans h4, hF5.trans h5, hF6.trans h6,
            by simpa only [lowerMapOp, bvEvalValuOp, id_eq] using hFAcc⟩

set_option maxHeartbeats 800000 in
/-- **Unrestricted `BitVec 16` End-to-End Theorem for `multiWaveWmmaGemm128ScaleRdna3Verified`**:
Every entry `(r, c)` inside the `128×128` CTA C-tile equals `f32Mul (dot(A, BT)) alpha`,
quantified universally over all `8!` wave interleavings (`BvWgExec`). -/
theorem multiWaveWmmaGemm128ScaleRdna3_wg_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128ScaleRdna3HK ptrs u32s kernarg)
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
      BvWgExec multiWaveWmmaGemm128ScaleRdna3Verified.compiled
        (abiInitBvWorkgroupState 8 32 multiWaveWmmaGemm128ScaleRdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ r c : Nat, r < 128 → c < 128 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
          f32Mul
            (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))
            (u32s 3)) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a) :=
  wgFastGemm128_epilogue_refines_hbm_bv
    "multi_wave_wmma_gemm128_scale_rdna3" "mw128_scale_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleEpilogue)
    multiWaveWmmaGemm128ScaleRdna3Verified rfl multiWaveWmmaGemm128ScaleRdna3_wf
    ptrs u32s kernarg (fun _ h _ => by cases h; rfl) hka hbmInit wgX wgY wgZ Amat BmatT
    hInitA hInitB hBoundA hBoundB hN128 hBoundC
    (fun x => f32Mul x (u32s 3))
    (multiWaveWmmaGemm128ScaleRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT)

end OpLean.High
