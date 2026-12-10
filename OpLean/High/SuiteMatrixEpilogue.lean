/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.SuiteMatrixEpilogueDefs
public import OpLean.High.MultiWaveGemmFastLoop

/-!
# Suite B Hoisted `128×128×32` GEMM Epilogue Verification (`OpLean.High.SuiteMatrixEpilogue`)

Instantiates `wgFastGemm128_epilogue_refines_hbm_bv` with `MultiWaveGemmFastLoop`'s general
composable `.tileMapElem`/`.tileZero` epilogue combinators for all 7 additional Suite B kernels:
- `BiasAdd`: `f32Add (dot(A, BT)) beta`
- `ScaleRelu`: `max(f32Mul (dot(A, BT)) alpha, 0)`
- `Affine`: `f32Add (f32Mul (dot(A, BT)) alpha) beta`
- `AffineRelu`: `max(f32Add (f32Mul (dot(A, BT)) alpha) beta, 0)`
- `Exp2`: `bvEvalValuOp .exp (dot(A, BT)) 0 0`
- `Square`: `f32Mul (dot(A, BT)) (dot(A, BT))`
- `ClampLow`: `bvEvalValuOp .fmax (dot(A, BT)) lo 0`
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang OpLean.AMDGPU OpLean.High.Examples

variable [OpLean.Lang.HwFp]

-- ---------------------------------------------------------------------------
-- 1. BiasAdd: C = dot(A, BT) + beta
-- ---------------------------------------------------------------------------
set_option maxHeartbeats 800000 in
/-- The epilogue obligation (`hEp`) of `wgFastGemm128_epilogue_execWP` for `multiWaveWmmaGemm128BiasAddRdna3HK`. -/
theorem multiWaveWmmaGemm128BiasAddRdna3_epilogue_ok
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY : Nat) (Amat BmatT : Nat → Nat → BitVec 16) :
    ∀ stPost : HWgMatrixState 8,
      stPost.hbm = hbmInit → stPost.wgX = wgX → stPost.wgY = wgY →
      stPost.ptrs = ptrs → stPost.u32s = u32s →
      FastAccInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) stPost →
      HWgMatrixExecWP (mkFastGemm128HK "multi_wave_wmma_gemm128_bias_add_rdna3" "mw128_bias_add_wmma_gemm_grid" ["BETA"] (some mw128BiasAddEpilogue)) 8 mw128BiasAddEpilogue stPost
        (fun stAfter =>
          stAfter.hbm = hbmInit ∧ stAfter.wgX = wgX ∧ stAfter.wgY = wgY ∧
          stAfter.ptrs = ptrs ∧ stAfter.u32s = u32s ∧
          FastAccTransformInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) (fun x => f32Add x (u32s 3)) stAfter) :=
  fun stPost hH hX hY hP hU hAcc => by
    change HWgMatrixExecWP _ 8
      (.seq (.tileMapElem (.vec 0 8) .mov (.u32Param 3) (.reg (.vec 0 8)) 0)
        (mkFastAcc8Seq (fun acc => .tileMapElem acc .fadd (.reg acc) (.reg (.vec 0 8)) 1)))
      stPost _
    let Mid : HWgMatrixState 8 → Prop := fun s1 =>
      s1.hbm = hbmInit ∧ s1.wgX = wgX ∧ s1.wgY = wgY ∧ s1.ptrs = ptrs ∧ s1.u32s = u32s ∧
      ScratchValOk (.vec 0 8) (u32s 3) s1 ∧ FastAccTransformInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) id s1
    refine .seq Mid _ (tileBroadcast_u32Param_scratch_ok (.vec 0 8) (by decide) 3 stPost fun s1 h1 _ h3 h4 h5 h6 _ _ _ hK hSc => ?_) ?_
    · rw [hU] at hSc
      exact ⟨h1.trans hH, h3.trans hX, h4.trans hY, h5.trans hP, h6.trans hU, hSc,
        fastAcc_preserve_of_scratch (fastAccInv_to_transform hAcc) hK⟩
    · rintro s1 ⟨h1, h3, h4, h5, h6, hSc, hAcc1⟩
      exact tileMapElem_acc8_binary_reg_ok _ .fadd rfl rfl (.vec 0 8) (by decide) (u32s 3) 1
        wgX wgY (2 * (u32s 2).toNat + 2) Amat BmatT id s1 hSc hAcc1
        fun sF hF1 _ hF3 hF4 hF5 hF6 _ _ _ hFAcc =>
          ⟨hF1.trans h1, hF3.trans h3, hF4.trans h4, hF5.trans h5, hF6.trans h6,
            by simpa only [lowerMapOp, bvEvalValuOp, id_eq] using hFAcc⟩

set_option maxHeartbeats 800000 in
theorem multiWaveWmmaGemm128BiasAddRdna3_wg_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128BiasAddRdna3HK ptrs u32s kernarg)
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
      BvWgExec multiWaveWmmaGemm128BiasAddRdna3Verified.compiled
        (abiInitBvWorkgroupState 8 32 multiWaveWmmaGemm128BiasAddRdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ r c : Nat, r < 128 → c < 128 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
          f32Add (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3)) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a) :=
  wgFastGemm128_epilogue_refines_hbm_bv
    "multi_wave_wmma_gemm128_bias_add_rdna3" "mw128_bias_add_wmma_gemm_grid" ["BETA"] (some mw128BiasAddEpilogue)
    multiWaveWmmaGemm128BiasAddRdna3Verified rfl multiWaveWmmaGemm128BiasAddRdna3_wf
    ptrs u32s kernarg (fun _ h _ => by cases h; rfl) hka hbmInit wgX wgY wgZ Amat BmatT
    hInitA hInitB hBoundA hBoundB hN128 hBoundC
    (fun x => f32Add x (u32s 3))
    (multiWaveWmmaGemm128BiasAddRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT)

-- ---------------------------------------------------------------------------
-- 2. ScaleRelu: C = max(dot(A, BT) * alpha, 0)
-- ---------------------------------------------------------------------------
set_option maxHeartbeats 800000 in
/-- The epilogue obligation (`hEp`) of `wgFastGemm128_epilogue_execWP` for `multiWaveWmmaGemm128ScaleReluRdna3HK`. -/
theorem multiWaveWmmaGemm128ScaleReluRdna3_epilogue_ok
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY : Nat) (Amat BmatT : Nat → Nat → BitVec 16) :
    ∀ stPost : HWgMatrixState 8,
      stPost.hbm = hbmInit → stPost.wgX = wgX → stPost.wgY = wgY →
      stPost.ptrs = ptrs → stPost.u32s = u32s →
      FastAccInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) stPost →
      HWgMatrixExecWP (mkFastGemm128HK "multi_wave_wmma_gemm128_scale_relu_rdna3" "mw128_scale_relu_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleReluEpilogue)) 8 mw128ScaleReluEpilogue stPost
        (fun stAfter =>
          stAfter.hbm = hbmInit ∧ stAfter.wgX = wgX ∧ stAfter.wgY = wgY ∧
          stAfter.ptrs = ptrs ∧ stAfter.u32s = u32s ∧
          FastAccTransformInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) (fun x => bvEvalValuOp .fmax (f32Mul x (u32s 3)) 0#32 0#32) stAfter) :=
  fun stPost hH hX hY hP hU hAcc => by
    change HWgMatrixExecWP _ 8
      (.seq (.tileMapElem (.vec 0 8) .mov (.u32Param 3) (.reg (.vec 0 8)) 0) <|
       .seq (.tileZero (.vec 18 8)) <|
       .seq (mkFastAcc8Seq (fun acc => .tileMapElem acc .fmul (.reg acc) (.reg (.vec 0 8)) 1))
            (mkFastAcc8Seq (fun acc => .tileMapElem acc .fmax (.reg acc) (.reg (.vec 18 8)) 1)))
      stPost _
    let kTot := 2 * (u32s 2).toNat + 2
    let M1 : HWgMatrixState 8 → Prop := fun s1 =>
      s1.hbm = hbmInit ∧ s1.wgX = wgX ∧ s1.wgY = wgY ∧ s1.ptrs = ptrs ∧ s1.u32s = u32s ∧
      ScratchValOk (.vec 0 8) (u32s 3) s1 ∧ FastAccTransformInv wgX wgY Amat BmatT kTot id s1
    let M2 : HWgMatrixState 8 → Prop := fun s2 =>
      s2.hbm = hbmInit ∧ s2.wgX = wgX ∧ s2.wgY = wgY ∧ s2.ptrs = ptrs ∧ s2.u32s = u32s ∧
      ScratchValOk (.vec 0 8) (u32s 3) s2 ∧ ScratchValOk (.vec 18 8) 0#32 s2 ∧
      FastAccTransformInv wgX wgY Amat BmatT kTot id s2
    let M3 : HWgMatrixState 8 → Prop := fun s3 =>
      s3.hbm = hbmInit ∧ s3.wgX = wgX ∧ s3.wgY = wgY ∧ s3.ptrs = ptrs ∧ s3.u32s = u32s ∧
      ScratchValOk (.vec 18 8) 0#32 s3 ∧ FastAccTransformInv wgX wgY Amat BmatT kTot (fun x => f32Mul x (u32s 3)) s3
    refine .seq M1 _ (tileBroadcast_u32Param_scratch_ok (.vec 0 8) (by decide) 3 stPost fun s1 h1 _ h3 h4 h5 h6 _ _ _ hK hSc => ?_) ?_
    · rw [hU] at hSc
      exact ⟨h1.trans hH, h3.trans hX, h4.trans hY, h5.trans hP, h6.trans hU, hSc,
        fastAcc_preserve_of_scratch (fastAccInv_to_transform hAcc) hK⟩
    · rintro s1 ⟨h1, h3, h4, h5, h6, hSc, hAcc1⟩
      refine .seq M2 _ (tileZero_scratch_ok (.vec 18 8) (by decide) s1 fun s2 g1 _ g3 g4 g5 g6 _ _ gD gK gZ => ?_) ?_
      · exact ⟨g1.trans h1, g3.trans h3, g4.trans h4, g5.trans h5, g6.trans h6,
          fun w l ele hele => by
            rw [gD w l _ (fun d hd => by simp [tileRegBase, TileReg.vec]; omega)]
            exact hSc w l ele hele,
          gZ, fastAcc_preserve_of_scratch hAcc1 gK⟩
      · rintro s2 ⟨g1, g3, g4, g5, g6, gSc, gZ, gAcc⟩
        refine .seq M3 _ (tileMapElem_acc8_binary_reg_ok _ .fmul rfl rfl (.vec 0 8) (by decide) (u32s 3) 1
          wgX wgY kTot Amat BmatT id s2 gSc gAcc fun s3 m1 _ m3 m4 m5 m6 _ _ mK mAcc => ?_) ?_
        · exact ⟨m1.trans g1, m3.trans g3, m4.trans g4, m5.trans g5, m6.trans g6,
            fun w l ele hele => by
              have hB18 : tileRegBase (.vec 18 8) = 80 := by decide
              rw [mK w l _ (Or.inr (by rw [hB18]; omega))]; exact gZ w l ele hele,
            by simpa only [lowerMapOp, bvEvalValuOp, id_eq] using mAcc⟩
        · rintro s3 ⟨m1, m3, m4, m5, m6, mZ, mAcc⟩
          exact tileMapElem_acc8_binary_reg_ok _ .fmax rfl rfl (.vec 18 8) (by decide) 0#32 1
            wgX wgY kTot Amat BmatT (fun x => f32Mul x (u32s 3)) s3 mZ mAcc
            fun sF f1 _ f3 f4 f5 f6 _ _ _ fAcc =>
              ⟨f1.trans m1, f3.trans m3, f4.trans m4, f5.trans m5, f6.trans m6,
                by simpa only [lowerMapOp, bvEvalValuOp] using fAcc⟩

set_option maxHeartbeats 800000 in
theorem multiWaveWmmaGemm128ScaleReluRdna3_wg_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128ScaleReluRdna3HK ptrs u32s kernarg)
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
      BvWgExec multiWaveWmmaGemm128ScaleReluRdna3Verified.compiled
        (abiInitBvWorkgroupState 8 32 multiWaveWmmaGemm128ScaleReluRdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ r c : Nat, r < 128 → c < 128 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
          bvEvalValuOp .fmax
            (f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3))
            0#32 0#32) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a) :=
  wgFastGemm128_epilogue_refines_hbm_bv
    "multi_wave_wmma_gemm128_scale_relu_rdna3" "mw128_scale_relu_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleReluEpilogue)
    multiWaveWmmaGemm128ScaleReluRdna3Verified rfl multiWaveWmmaGemm128ScaleReluRdna3_wf
    ptrs u32s kernarg (fun _ h _ => by cases h; rfl) hka hbmInit wgX wgY wgZ Amat BmatT
    hInitA hInitB hBoundA hBoundB hN128 hBoundC
    (fun x => bvEvalValuOp .fmax (f32Mul x (u32s 3)) 0#32 0#32)
    (multiWaveWmmaGemm128ScaleReluRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT)

-- ---------------------------------------------------------------------------
-- 3. Affine: C = dot(A, BT) * alpha + beta
-- ---------------------------------------------------------------------------
set_option maxHeartbeats 800000 in
/-- The epilogue obligation (`hEp`) of `wgFastGemm128_epilogue_execWP` for `multiWaveWmmaGemm128AffineRdna3HK`. -/
theorem multiWaveWmmaGemm128AffineRdna3_epilogue_ok
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY : Nat) (Amat BmatT : Nat → Nat → BitVec 16) :
    ∀ stPost : HWgMatrixState 8,
      stPost.hbm = hbmInit → stPost.wgX = wgX → stPost.wgY = wgY →
      stPost.ptrs = ptrs → stPost.u32s = u32s →
      FastAccInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) stPost →
      HWgMatrixExecWP (mkFastGemm128HK "multi_wave_wmma_gemm128_affine_rdna3" "mw128_affine_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineEpilogue)) 8 mw128AffineEpilogue stPost
        (fun stAfter =>
          stAfter.hbm = hbmInit ∧ stAfter.wgX = wgX ∧ stAfter.wgY = wgY ∧
          stAfter.ptrs = ptrs ∧ stAfter.u32s = u32s ∧
          FastAccTransformInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) (fun x => f32Add (f32Mul x (u32s 3)) (u32s 4)) stAfter) :=
  fun stPost hH hX hY hP hU hAcc => by
    change HWgMatrixExecWP _ 8
      (.seq (.tileMapElem (.vec 0 8) .mov (.u32Param 3) (.reg (.vec 0 8)) 0) <|
       .seq (.tileMapElem (.vec 18 8) .mov (.u32Param 4) (.reg (.vec 18 8)) 0) <|
       .seq (mkFastAcc8Seq (fun acc => .tileMapElem acc .fmul (.reg acc) (.reg (.vec 0 8)) 1))
            (mkFastAcc8Seq (fun acc => .tileMapElem acc .fadd (.reg acc) (.reg (.vec 18 8)) 1)))
      stPost _
    let kTot := 2 * (u32s 2).toNat + 2
    let M1 : HWgMatrixState 8 → Prop := fun s1 =>
      s1.hbm = hbmInit ∧ s1.wgX = wgX ∧ s1.wgY = wgY ∧ s1.ptrs = ptrs ∧ s1.u32s = u32s ∧
      ScratchValOk (.vec 0 8) (u32s 3) s1 ∧ FastAccTransformInv wgX wgY Amat BmatT kTot id s1
    let M2 : HWgMatrixState 8 → Prop := fun s2 =>
      s2.hbm = hbmInit ∧ s2.wgX = wgX ∧ s2.wgY = wgY ∧ s2.ptrs = ptrs ∧ s2.u32s = u32s ∧
      ScratchValOk (.vec 0 8) (u32s 3) s2 ∧ ScratchValOk (.vec 18 8) (u32s 4) s2 ∧
      FastAccTransformInv wgX wgY Amat BmatT kTot id s2
    let M3 : HWgMatrixState 8 → Prop := fun s3 =>
      s3.hbm = hbmInit ∧ s3.wgX = wgX ∧ s3.wgY = wgY ∧ s3.ptrs = ptrs ∧ s3.u32s = u32s ∧
      ScratchValOk (.vec 18 8) (u32s 4) s3 ∧ FastAccTransformInv wgX wgY Amat BmatT kTot (fun x => f32Mul x (u32s 3)) s3
    refine .seq M1 _ (tileBroadcast_u32Param_scratch_ok (.vec 0 8) (by decide) 3 stPost fun s1 h1 _ h3 h4 h5 h6 _ _ _ hK hSc => ?_) ?_
    · rw [hU] at hSc
      exact ⟨h1.trans hH, h3.trans hX, h4.trans hY, h5.trans hP, h6.trans hU, hSc,
        fastAcc_preserve_of_scratch (fastAccInv_to_transform hAcc) hK⟩
    · rintro s1 ⟨h1, h3, h4, h5, h6, hSc, hAcc1⟩
      refine .seq M2 _ (tileBroadcast_u32Param_scratch_ok (.vec 18 8) (by decide) 4 s1 fun s2 g1 _ g3 g4 g5 g6 _ _ gD gK gB => ?_) ?_
      · rw [h6] at gB
        exact ⟨g1.trans h1, g3.trans h3, g4.trans h4, g5.trans h5, g6.trans h6,
          fun w l ele hele => by
            rw [gD w l _ (fun d hd => by simp [tileRegBase, TileReg.vec]; omega)]
            exact hSc w l ele hele,
          gB, fastAcc_preserve_of_scratch hAcc1 gK⟩
      · rintro s2 ⟨g1, g3, g4, g5, g6, gSc, gB, gAcc⟩
        refine .seq M3 _ (tileMapElem_acc8_binary_reg_ok _ .fmul rfl rfl (.vec 0 8) (by decide) (u32s 3) 1
          wgX wgY kTot Amat BmatT id s2 gSc gAcc fun s3 m1 _ m3 m4 m5 m6 _ _ mK mAcc => ?_) ?_
        · exact ⟨m1.trans g1, m3.trans g3, m4.trans g4, m5.trans g5, m6.trans g6,
            fun w l ele hele => by
              have hB18 : tileRegBase (.vec 18 8) = 80 := by decide
              rw [mK w l _ (Or.inr (by rw [hB18]; omega))]; exact gB w l ele hele,
            by simpa only [lowerMapOp, bvEvalValuOp, id_eq] using mAcc⟩
        · rintro s3 ⟨m1, m3, m4, m5, m6, mB, mAcc⟩
          exact tileMapElem_acc8_binary_reg_ok _ .fadd rfl rfl (.vec 18 8) (by decide) (u32s 4) 1
            wgX wgY kTot Amat BmatT (fun x => f32Mul x (u32s 3)) s3 mB mAcc
            fun sF f1 _ f3 f4 f5 f6 _ _ _ fAcc =>
              ⟨f1.trans m1, f3.trans m3, f4.trans m4, f5.trans m5, f6.trans m6,
                by simpa only [lowerMapOp, bvEvalValuOp] using fAcc⟩

set_option maxHeartbeats 800000 in
theorem multiWaveWmmaGemm128AffineRdna3_wg_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128AffineRdna3HK ptrs u32s kernarg)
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
      BvWgExec multiWaveWmmaGemm128AffineRdna3Verified.compiled
        (abiInitBvWorkgroupState 8 32 multiWaveWmmaGemm128AffineRdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ r c : Nat, r < 128 → c < 128 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
          f32Add (f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3)) (u32s 4)) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a) :=
  wgFastGemm128_epilogue_refines_hbm_bv
    "multi_wave_wmma_gemm128_affine_rdna3" "mw128_affine_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineEpilogue)
    multiWaveWmmaGemm128AffineRdna3Verified rfl multiWaveWmmaGemm128AffineRdna3_wf
    ptrs u32s kernarg (fun _ h _ => by cases h; rfl) hka hbmInit wgX wgY wgZ Amat BmatT
    hInitA hInitB hBoundA hBoundB hN128 hBoundC
    (fun x => f32Add (f32Mul x (u32s 3)) (u32s 4))
    (multiWaveWmmaGemm128AffineRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT)

-- ---------------------------------------------------------------------------
-- 4. AffineRelu: C = max(dot(A, BT) * alpha + beta, 0)
-- ---------------------------------------------------------------------------
set_option maxHeartbeats 800000 in
/-- The epilogue obligation (`hEp`) of `wgFastGemm128_epilogue_execWP` for `multiWaveWmmaGemm128AffineReluRdna3HK`. -/
theorem multiWaveWmmaGemm128AffineReluRdna3_epilogue_ok
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY : Nat) (Amat BmatT : Nat → Nat → BitVec 16) :
    ∀ stPost : HWgMatrixState 8,
      stPost.hbm = hbmInit → stPost.wgX = wgX → stPost.wgY = wgY →
      stPost.ptrs = ptrs → stPost.u32s = u32s →
      FastAccInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) stPost →
      HWgMatrixExecWP (mkFastGemm128HK "multi_wave_wmma_gemm128_affine_relu_rdna3" "mw128_affine_relu_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineReluEpilogue)) 8 mw128AffineReluEpilogue stPost
        (fun stAfter =>
          stAfter.hbm = hbmInit ∧ stAfter.wgX = wgX ∧ stAfter.wgY = wgY ∧
          stAfter.ptrs = ptrs ∧ stAfter.u32s = u32s ∧
          FastAccTransformInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) (fun x => bvEvalValuOp .fmax (f32Add (f32Mul x (u32s 3)) (u32s 4)) 0#32 0#32) stAfter) :=
  fun stPost hH hX hY hP hU hAcc => by
    change HWgMatrixExecWP _ 8
      (.seq (.tileMapElem (.vec 0 8) .mov (.u32Param 3) (.reg (.vec 0 8)) 0) <|
       .seq (.tileMapElem (.vec 18 8) .mov (.u32Param 4) (.reg (.vec 18 8)) 0) <|
       .seq (.tileZero (.vec 20 8)) <|
       .seq (mkFastAcc8Seq (fun acc => .tileMapElem acc .fmul (.reg acc) (.reg (.vec 0 8)) 1)) <|
       .seq (mkFastAcc8Seq (fun acc => .tileMapElem acc .fadd (.reg acc) (.reg (.vec 18 8)) 1))
            (mkFastAcc8Seq (fun acc => .tileMapElem acc .fmax (.reg acc) (.reg (.vec 20 8)) 1)))
      stPost _
    let kTot := 2 * (u32s 2).toNat + 2
    let M1 : HWgMatrixState 8 → Prop := fun s1 =>
      s1.hbm = hbmInit ∧ s1.wgX = wgX ∧ s1.wgY = wgY ∧ s1.ptrs = ptrs ∧ s1.u32s = u32s ∧
      ScratchValOk (.vec 0 8) (u32s 3) s1 ∧ FastAccTransformInv wgX wgY Amat BmatT kTot id s1
    let M2 : HWgMatrixState 8 → Prop := fun s2 =>
      s2.hbm = hbmInit ∧ s2.wgX = wgX ∧ s2.wgY = wgY ∧ s2.ptrs = ptrs ∧ s2.u32s = u32s ∧
      ScratchValOk (.vec 0 8) (u32s 3) s2 ∧ ScratchValOk (.vec 18 8) (u32s 4) s2 ∧
      FastAccTransformInv wgX wgY Amat BmatT kTot id s2
    let M3 : HWgMatrixState 8 → Prop := fun s3 =>
      s3.hbm = hbmInit ∧ s3.wgX = wgX ∧ s3.wgY = wgY ∧ s3.ptrs = ptrs ∧ s3.u32s = u32s ∧
      ScratchValOk (.vec 0 8) (u32s 3) s3 ∧ ScratchValOk (.vec 18 8) (u32s 4) s3 ∧
      ScratchValOk (.vec 20 8) 0#32 s3 ∧ FastAccTransformInv wgX wgY Amat BmatT kTot id s3
    let M4 : HWgMatrixState 8 → Prop := fun s4 =>
      s4.hbm = hbmInit ∧ s4.wgX = wgX ∧ s4.wgY = wgY ∧ s4.ptrs = ptrs ∧ s4.u32s = u32s ∧
      ScratchValOk (.vec 18 8) (u32s 4) s4 ∧ ScratchValOk (.vec 20 8) 0#32 s4 ∧
      FastAccTransformInv wgX wgY Amat BmatT kTot (fun x => f32Mul x (u32s 3)) s4
    let M5 : HWgMatrixState 8 → Prop := fun s5 =>
      s5.hbm = hbmInit ∧ s5.wgX = wgX ∧ s5.wgY = wgY ∧ s5.ptrs = ptrs ∧ s5.u32s = u32s ∧
      ScratchValOk (.vec 20 8) 0#32 s5 ∧
      FastAccTransformInv wgX wgY Amat BmatT kTot (fun x => f32Add (f32Mul x (u32s 3)) (u32s 4)) s5
    refine .seq M1 _ (tileBroadcast_u32Param_scratch_ok (.vec 0 8) (by decide) 3 stPost fun s1 h1 _ h3 h4 h5 h6 _ _ _ hK hSc => ?_) ?_
    · rw [hU] at hSc
      exact ⟨h1.trans hH, h3.trans hX, h4.trans hY, h5.trans hP, h6.trans hU, hSc,
        fastAcc_preserve_of_scratch (fastAccInv_to_transform hAcc) hK⟩
    · rintro s1 ⟨h1, h3, h4, h5, h6, hSc, hAcc1⟩
      refine .seq M2 _ (tileBroadcast_u32Param_scratch_ok (.vec 18 8) (by decide) 4 s1 fun s2 g1 _ g3 g4 g5 g6 _ _ gD gK gB => ?_) ?_
      · rw [h6] at gB
        exact ⟨g1.trans h1, g3.trans h3, g4.trans h4, g5.trans h5, g6.trans h6,
          fun w l ele hele => by
            rw [gD w l _ (fun d hd => by simp [tileRegBase, TileReg.vec]; omega)]
            exact hSc w l ele hele,
          gB, fastAcc_preserve_of_scratch hAcc1 gK⟩
      · rintro s2 ⟨g1, g3, g4, g5, g6, gSc, gB, gAcc⟩
        refine .seq M3 _ (tileZero_scratch_ok (.vec 20 8) (by decide) s2 fun s3 z1 _ z3 z4 z5 z6 _ _ zD zK zZ => ?_) ?_
        · exact ⟨z1.trans g1, z3.trans g3, z4.trans g4, z5.trans g5, z6.trans g6,
            fun w l ele hele => by
              rw [zD w l _ (fun d hd => by simp [tileRegBase, TileReg.vec]; omega)]
              exact gSc w l ele hele,
            fun w l ele hele => by
              rw [zD w l _ (fun d hd => by simp [tileRegBase, TileReg.vec]; omega)]
              exact gB w l ele hele,
            zZ, fastAcc_preserve_of_scratch gAcc zK⟩
        · rintro s3 ⟨z1, z3, z4, z5, z6, zA, zB, zZ, zAcc⟩
          refine .seq M4 _ (tileMapElem_acc8_binary_reg_ok _ .fmul rfl rfl (.vec 0 8) (by decide) (u32s 3) 1
            wgX wgY kTot Amat BmatT id s3 zA zAcc fun s4 m1 _ m3 m4 m5 m6 _ _ mK mAcc => ?_) ?_
          · exact ⟨m1.trans z1, m3.trans z3, m4.trans z4, m5.trans z5, m6.trans z6,
              fun w l ele hele => by
                have hB18 : tileRegBase (.vec 18 8) = 80 := by decide
                rw [mK w l _ (Or.inr (by rw [hB18]; omega))]; exact zB w l ele hele,
              fun w l ele hele => by
                have hB20 : tileRegBase (.vec 20 8) = 88 := by decide
                rw [mK w l _ (Or.inr (by rw [hB20]; omega))]; exact zZ w l ele hele,
              by simpa only [lowerMapOp, bvEvalValuOp, id_eq] using mAcc⟩
          · rintro s4 ⟨m1, m3, m4, m5, m6, mB, mZ, mAcc⟩
            refine .seq M5 _ (tileMapElem_acc8_binary_reg_ok _ .fadd rfl rfl (.vec 18 8) (by decide) (u32s 4) 1
              wgX wgY kTot Amat BmatT _ s4 mB mAcc fun s5 a1 _ a3 a4 a5 a6 _ _ aK aAcc => ?_) ?_
            · exact ⟨a1.trans m1, a3.trans m3, a4.trans m4, a5.trans m5, a6.trans m6,
                fun w l ele hele => by
                  have hB20 : tileRegBase (.vec 20 8) = 88 := by decide
                  rw [aK w l _ (Or.inr (by rw [hB20]; omega))]; exact mZ w l ele hele,
                by simpa only [lowerMapOp, bvEvalValuOp] using aAcc⟩
            · rintro s5 ⟨a1, a3, a4, a5, a6, aZ, aAcc⟩
              exact tileMapElem_acc8_binary_reg_ok _ .fmax rfl rfl (.vec 20 8) (by decide) 0#32 1
                wgX wgY kTot Amat BmatT _ s5 aZ aAcc fun sF f1 _ f3 f4 f5 f6 _ _ _ fAcc =>
                  ⟨f1.trans a1, f3.trans a3, f4.trans a4, f5.trans a5, f6.trans a6,
                    by simpa only [lowerMapOp, bvEvalValuOp] using fAcc⟩

set_option maxHeartbeats 800000 in
theorem multiWaveWmmaGemm128AffineReluRdna3_wg_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128AffineReluRdna3HK ptrs u32s kernarg)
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
      BvWgExec multiWaveWmmaGemm128AffineReluRdna3Verified.compiled
        (abiInitBvWorkgroupState 8 32 multiWaveWmmaGemm128AffineReluRdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ r c : Nat, r < 128 → c < 128 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
          bvEvalValuOp .fmax
            (f32Add (f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3)) (u32s 4))
            0#32 0#32) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a) :=
  wgFastGemm128_epilogue_refines_hbm_bv
    "multi_wave_wmma_gemm128_affine_relu_rdna3" "mw128_affine_relu_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineReluEpilogue)
    multiWaveWmmaGemm128AffineReluRdna3Verified rfl multiWaveWmmaGemm128AffineReluRdna3_wf
    ptrs u32s kernarg (fun _ h _ => by cases h; rfl) hka hbmInit wgX wgY wgZ Amat BmatT
    hInitA hInitB hBoundA hBoundB hN128 hBoundC
    (fun x => bvEvalValuOp .fmax (f32Add (f32Mul x (u32s 3)) (u32s 4)) 0#32 0#32)
    (multiWaveWmmaGemm128AffineReluRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT)

-- ---------------------------------------------------------------------------
-- 5. Exp2: C = exp2(dot(A, BT))
-- ---------------------------------------------------------------------------
set_option maxHeartbeats 800000 in
/-- The epilogue obligation (`hEp`) of `wgFastGemm128_epilogue_execWP` for `multiWaveWmmaGemm128Exp2Rdna3HK`. -/
theorem multiWaveWmmaGemm128Exp2Rdna3_epilogue_ok
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY : Nat) (Amat BmatT : Nat → Nat → BitVec 16) :
    ∀ stPost : HWgMatrixState 8,
      stPost.hbm = hbmInit → stPost.wgX = wgX → stPost.wgY = wgY →
      stPost.ptrs = ptrs → stPost.u32s = u32s →
      FastAccInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) stPost →
      HWgMatrixExecWP (mkFastGemm128HK "multi_wave_wmma_gemm128_exp2_rdna3" "mw128_exp2_wmma_gemm_grid" [] (some mw128Exp2Epilogue)) 8 mw128Exp2Epilogue stPost
        (fun stAfter =>
          stAfter.hbm = hbmInit ∧ stAfter.wgX = wgX ∧ stAfter.wgY = wgY ∧
          stAfter.ptrs = ptrs ∧ stAfter.u32s = u32s ∧
          FastAccTransformInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) (fun x => bvEvalValuOp .exp x 0#32 0#32) stAfter) :=
  fun stPost hH hX hY hP hU hAcc => by
    change HWgMatrixExecWP _ 8 (mkFastAcc8Seq (fun acc => .tileMapElem acc .exp (.reg acc) (.reg acc) 1)) stPost _
    exact tileMapElem_acc8_unary_ok _ .exp rfl 1 wgX wgY (2 * (u32s 2).toNat + 2) Amat BmatT id stPost
      (fastAccInv_to_transform hAcc)
      fun sF f1 _ f3 f4 f5 f6 _ _ _ fAcc =>
        ⟨f1.trans hH, f3.trans hX, f4.trans hY, f5.trans hP, f6.trans hU,
          by simpa only [lowerMapOp, bvEvalValuOp, id_eq] using fAcc⟩

set_option maxHeartbeats 800000 in
theorem multiWaveWmmaGemm128Exp2Rdna3_wg_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128Exp2Rdna3HK ptrs u32s kernarg)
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
      BvWgExec multiWaveWmmaGemm128Exp2Rdna3Verified.compiled
        (abiInitBvWorkgroupState 8 32 multiWaveWmmaGemm128Exp2Rdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ r c : Nat, r < 128 → c < 128 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
          bvEvalValuOp .exp (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) 0#32 0#32) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a) :=
  wgFastGemm128_epilogue_refines_hbm_bv
    "multi_wave_wmma_gemm128_exp2_rdna3" "mw128_exp2_wmma_gemm_grid" [] (some mw128Exp2Epilogue)
    multiWaveWmmaGemm128Exp2Rdna3Verified rfl multiWaveWmmaGemm128Exp2Rdna3_wf
    ptrs u32s kernarg (fun _ h _ => by cases h; rfl) hka hbmInit wgX wgY wgZ Amat BmatT
    hInitA hInitB hBoundA hBoundB hN128 hBoundC
    (fun x => bvEvalValuOp .exp x 0#32 0#32)
    (multiWaveWmmaGemm128Exp2Rdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT)

-- ---------------------------------------------------------------------------
-- 6. Square: C = dot(A, BT)^2
-- ---------------------------------------------------------------------------
set_option maxHeartbeats 800000 in
/-- The epilogue obligation (`hEp`) of `wgFastGemm128_epilogue_execWP` for `multiWaveWmmaGemm128SquareRdna3HK`. -/
theorem multiWaveWmmaGemm128SquareRdna3_epilogue_ok
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY : Nat) (Amat BmatT : Nat → Nat → BitVec 16) :
    ∀ stPost : HWgMatrixState 8,
      stPost.hbm = hbmInit → stPost.wgX = wgX → stPost.wgY = wgY →
      stPost.ptrs = ptrs → stPost.u32s = u32s →
      FastAccInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) stPost →
      HWgMatrixExecWP (mkFastGemm128HK "multi_wave_wmma_gemm128_square_rdna3" "mw128_square_wmma_gemm_grid" [] (some mw128SquareEpilogue)) 8 mw128SquareEpilogue stPost
        (fun stAfter =>
          stAfter.hbm = hbmInit ∧ stAfter.wgX = wgX ∧ stAfter.wgY = wgY ∧
          stAfter.ptrs = ptrs ∧ stAfter.u32s = u32s ∧
          FastAccTransformInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) (fun x => f32Mul x x) stAfter) :=
  fun stPost hH hX hY hP hU hAcc => by
    change HWgMatrixExecWP _ 8 (mkFastAcc8Seq (fun acc => .tileMapElem acc .fmul (.reg acc) (.reg acc) 1)) stPost _
    exact tileMapElem_acc8_binary_self_ok _ .fmul rfl rfl 1 wgX wgY (2 * (u32s 2).toNat + 2) Amat BmatT id stPost
      (fastAccInv_to_transform hAcc)
      fun sF f1 _ f3 f4 f5 f6 _ _ _ fAcc =>
        ⟨f1.trans hH, f3.trans hX, f4.trans hY, f5.trans hP, f6.trans hU,
          by simpa only [lowerMapOp, bvEvalValuOp, id_eq] using fAcc⟩

set_option maxHeartbeats 800000 in
theorem multiWaveWmmaGemm128SquareRdna3_wg_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128SquareRdna3HK ptrs u32s kernarg)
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
      BvWgExec multiWaveWmmaGemm128SquareRdna3Verified.compiled
        (abiInitBvWorkgroupState 8 32 multiWaveWmmaGemm128SquareRdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ r c : Nat, r < 128 → c < 128 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
          f32Mul
            (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))
            (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a) :=
  wgFastGemm128_epilogue_refines_hbm_bv
    "multi_wave_wmma_gemm128_square_rdna3" "mw128_square_wmma_gemm_grid" [] (some mw128SquareEpilogue)
    multiWaveWmmaGemm128SquareRdna3Verified rfl multiWaveWmmaGemm128SquareRdna3_wf
    ptrs u32s kernarg (fun _ h _ => by cases h; rfl) hka hbmInit wgX wgY wgZ Amat BmatT
    hInitA hInitB hBoundA hBoundB hN128 hBoundC
    (fun x => f32Mul x x)
    (multiWaveWmmaGemm128SquareRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT)

-- ---------------------------------------------------------------------------
-- 7. ClampLow: C = max(dot(A, BT), lo)
-- ---------------------------------------------------------------------------
set_option maxHeartbeats 800000 in
/-- The epilogue obligation (`hEp`) of `wgFastGemm128_epilogue_execWP` for `multiWaveWmmaGemm128ClampLowRdna3HK`. -/
theorem multiWaveWmmaGemm128ClampLowRdna3_epilogue_ok
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY : Nat) (Amat BmatT : Nat → Nat → BitVec 16) :
    ∀ stPost : HWgMatrixState 8,
      stPost.hbm = hbmInit → stPost.wgX = wgX → stPost.wgY = wgY →
      stPost.ptrs = ptrs → stPost.u32s = u32s →
      FastAccInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) stPost →
      HWgMatrixExecWP (mkFastGemm128HK "multi_wave_wmma_gemm128_clamp_low_rdna3" "mw128_clamp_low_wmma_gemm_grid" ["LO"] (some mw128ClampLowEpilogue)) 8 mw128ClampLowEpilogue stPost
        (fun stAfter =>
          stAfter.hbm = hbmInit ∧ stAfter.wgX = wgX ∧ stAfter.wgY = wgY ∧
          stAfter.ptrs = ptrs ∧ stAfter.u32s = u32s ∧
          FastAccTransformInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) (fun x => bvEvalValuOp .fmax x (u32s 3) 0#32) stAfter) :=
  fun stPost hH hX hY hP hU hAcc => by
    change HWgMatrixExecWP _ 8
      (.seq (.tileMapElem (.vec 0 8) .mov (.u32Param 3) (.reg (.vec 0 8)) 0)
        (mkFastAcc8Seq (fun acc => .tileMapElem acc .fmax (.reg acc) (.reg (.vec 0 8)) 1)))
      stPost _
    let Mid : HWgMatrixState 8 → Prop := fun s1 =>
      s1.hbm = hbmInit ∧ s1.wgX = wgX ∧ s1.wgY = wgY ∧ s1.ptrs = ptrs ∧ s1.u32s = u32s ∧
      ScratchValOk (.vec 0 8) (u32s 3) s1 ∧ FastAccTransformInv wgX wgY Amat BmatT (2 * (u32s 2).toNat + 2) id s1
    refine .seq Mid _ (tileBroadcast_u32Param_scratch_ok (.vec 0 8) (by decide) 3 stPost fun s1 h1 _ h3 h4 h5 h6 _ _ _ hK hSc => ?_) ?_
    · rw [hU] at hSc
      exact ⟨h1.trans hH, h3.trans hX, h4.trans hY, h5.trans hP, h6.trans hU, hSc,
        fastAcc_preserve_of_scratch (fastAccInv_to_transform hAcc) hK⟩
    · rintro s1 ⟨h1, h3, h4, h5, h6, hSc, hAcc1⟩
      exact tileMapElem_acc8_binary_reg_ok _ .fmax rfl rfl (.vec 0 8) (by decide) (u32s 3) 1
        wgX wgY (2 * (u32s 2).toNat + 2) Amat BmatT id s1 hSc hAcc1
        fun sF hF1 _ hF3 hF4 hF5 hF6 _ _ _ hFAcc =>
          ⟨hF1.trans h1, hF3.trans h3, hF4.trans h4, hF5.trans h5, hF6.trans h6,
            by simpa only [lowerMapOp, bvEvalValuOp, id_eq] using hFAcc⟩

set_option maxHeartbeats 800000 in
theorem multiWaveWmmaGemm128ClampLowRdna3_wg_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128ClampLowRdna3HK ptrs u32s kernarg)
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
      BvWgExec multiWaveWmmaGemm128ClampLowRdna3Verified.compiled
        (abiInitBvWorkgroupState 8 32 multiWaveWmmaGemm128ClampLowRdna3Verified.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ r c : Nat, r < 128 → c < 128 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
          bvEvalValuOp .fmax (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3) 0#32) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a) :=
  wgFastGemm128_epilogue_refines_hbm_bv
    "multi_wave_wmma_gemm128_clamp_low_rdna3" "mw128_clamp_low_wmma_gemm_grid" ["LO"] (some mw128ClampLowEpilogue)
    multiWaveWmmaGemm128ClampLowRdna3Verified rfl multiWaveWmmaGemm128ClampLowRdna3_wf
    ptrs u32s kernarg (fun _ h _ => by cases h; rfl) hka hbmInit wgX wgY wgZ Amat BmatT
    hInitA hInitB hBoundA hBoundB hN128 hBoundC
    (fun x => bvEvalValuOp .fmax x (u32s 3) 0#32)
    (multiWaveWmmaGemm128ClampLowRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT)

end OpLean.High
