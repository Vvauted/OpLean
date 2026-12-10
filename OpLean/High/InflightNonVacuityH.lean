/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.InflightNonVacuityCore

/-!
# Non-Vacuity of the Class H and MU + FA `vk.emitted` In-Flight Theorems
(`OpLean.High.InflightNonVacuityH`)

For each of the 11 hoisted `128×128` GEMM kernels (Class H) and the 4 unhoisted GEMM /
FlashAttention-2 kernels (Class MU + FA), re-derives the kernel's `HWgMatrixExecWP` judgment exactly
as its functional theorem does, turns it into a `LockTraceCert` (`lockTraceCert_of_asyncCheck` /
`lockTraceCert_of_asyncCheckG`), extracts a lock-step walk, and lifts it to a complete
`InflightFtRun vk.emitted` run (`lowerHKernel_emitted_inflightFt_exists_of_check{,G}`).
-/

@[expose] public section

set_option linter.concreteInstances false

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High.Examples
open OpLean.High.CrossCertsU

set_option maxHeartbeats 800000 in
/-- Non-vacuity of `gemm128Ablation2x4Hoisted1Deep_emitted_inflight_refines_hbm_bv`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem gemm128Ablation2x4Hoisted1Deep_emitted_inflight_nonvacuous :
    nonvac_of% gemm128Ablation2x4Hoisted1Deep_emitted_inflight_refines_hbm_bv := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC
  exact exists_and_of_forall
    (gemm128Ablation2x4Hoisted1Deep_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)
    (Exists.imp (fun _ h => h.1)
      (lowerHKernel_emitted_inflightFt_exists_of_check gemm128Ablation2x4Hoisted1DeepVerified rfl gemm128Ablation2x4Hoisted1Deep_inflightCheck
        ptrs u32s wgX wgY (gemm128_storeBounds (fun x hx => gemm128Ablation2x4Hoisted1Deep_storeSites ▸ hx)
          u32s wgX wgY hN128 hBoundC)
        kernarg hka hbmInit wgZ
        (wgGemm128Ablation1Deep_execWP "gemm128_ablation_2x4_hoisted_1deep"
          (some gemm128HoistSpec) ptrs u32s hbmInit wgX wgY Amat BmatT
          hInitA hInitB hBoundA hBoundB hN128 hBoundC)))

set_option maxHeartbeats 800000 in
/-- Non-vacuity of `multiWaveWmmaGemm128FastRdna3_emitted_inflight_refines_hbm_bv`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem multiWaveWmmaGemm128FastRdna3_emitted_inflight_nonvacuous :
    nonvac_of% multiWaveWmmaGemm128FastRdna3_emitted_inflight_refines_hbm_bv := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC
  exact exists_and_of_forall
    (multiWaveWmmaGemm128FastRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)
    (Exists.imp (fun _ h => h.1)
      (lowerHKernel_emitted_inflightFt_exists_of_check multiWaveWmmaGemm128FastRdna3Verified rfl multiWaveWmmaGemm128FastRdna3_inflightCheck
        ptrs u32s wgX wgY (gemm128_storeBounds (fun _ hx => hx) u32s wgX wgY hN128 hBoundC)
        kernarg hka hbmInit wgZ
        (wgFastGemm128_epilogue_execWP
          "multi_wave_wmma_gemm128_fast_rdna3" "mw128_fast_wmma_gemm_grid" [] none
          ptrs u32s (fun _ h => by cases h) hbmInit wgX wgY Amat BmatT
          hInitA hInitB hBoundA hBoundB hN128 hBoundC id
          (fun _ _ _ _ _ _ hA => fastAccInv_to_transform hA))))

set_option maxHeartbeats 800000 in
/-- Non-vacuity of `multiWaveWmmaGemm128ReluRdna3_emitted_inflight_refines_hbm_bv`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem multiWaveWmmaGemm128ReluRdna3_emitted_inflight_nonvacuous :
    nonvac_of% multiWaveWmmaGemm128ReluRdna3_emitted_inflight_refines_hbm_bv := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC
  exact exists_and_of_forall
    (multiWaveWmmaGemm128ReluRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)
    (Exists.imp (fun _ h => h.1)
      (lowerHKernel_emitted_inflightFt_exists_of_check multiWaveWmmaGemm128ReluRdna3Verified rfl multiWaveWmmaGemm128ReluRdna3_inflightCheck
        ptrs u32s wgX wgY (gemm128_storeBounds multiWaveWmmaGemm128ReluRdna3_storeSites u32s wgX wgY hN128 hBoundC)
        kernarg hka hbmInit wgZ
        (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_relu_rdna3"
          "mw128_relu_wmma_gemm_grid" [] (some mw128ReluEpilogue)
          ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
          hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => bvEvalValuOp .fmax x 0#32 0#32)
          (multiWaveWmmaGemm128ReluRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))))

set_option maxHeartbeats 800000 in
/-- Non-vacuity of `multiWaveWmmaGemm128ScaleRdna3_emitted_inflight_refines_hbm_bv`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem multiWaveWmmaGemm128ScaleRdna3_emitted_inflight_nonvacuous :
    nonvac_of% multiWaveWmmaGemm128ScaleRdna3_emitted_inflight_refines_hbm_bv := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC
  exact exists_and_of_forall
    (multiWaveWmmaGemm128ScaleRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)
    (Exists.imp (fun _ h => h.1)
      (lowerHKernel_emitted_inflightFt_exists_of_check multiWaveWmmaGemm128ScaleRdna3Verified rfl multiWaveWmmaGemm128ScaleRdna3_inflightCheck
        ptrs u32s wgX wgY (gemm128_storeBounds multiWaveWmmaGemm128ScaleRdna3_storeSites u32s wgX wgY hN128 hBoundC)
        kernarg hka hbmInit wgZ
        (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_scale_rdna3"
          "mw128_scale_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleEpilogue)
          ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
          hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => f32Mul x (u32s 3))
          (multiWaveWmmaGemm128ScaleRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))))

set_option maxHeartbeats 800000 in
/-- Non-vacuity of `multiWaveWmmaGemm128BiasAddRdna3_emitted_inflight_refines_hbm_bv`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem multiWaveWmmaGemm128BiasAddRdna3_emitted_inflight_nonvacuous :
    nonvac_of% multiWaveWmmaGemm128BiasAddRdna3_emitted_inflight_refines_hbm_bv := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC
  exact exists_and_of_forall
    (multiWaveWmmaGemm128BiasAddRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)
    (Exists.imp (fun _ h => h.1)
      (lowerHKernel_emitted_inflightFt_exists_of_check multiWaveWmmaGemm128BiasAddRdna3Verified rfl multiWaveWmmaGemm128BiasAddRdna3_inflightCheck
        ptrs u32s wgX wgY (gemm128_storeBounds multiWaveWmmaGemm128BiasAddRdna3_storeSites u32s wgX wgY hN128 hBoundC)
        kernarg hka hbmInit wgZ
        (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_bias_add_rdna3"
          "mw128_bias_add_wmma_gemm_grid" ["BETA"] (some mw128BiasAddEpilogue)
          ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
          hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => f32Add x (u32s 3))
          (multiWaveWmmaGemm128BiasAddRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))))

set_option maxHeartbeats 800000 in
/-- Non-vacuity of `multiWaveWmmaGemm128ScaleReluRdna3_emitted_inflight_refines_hbm_bv`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem multiWaveWmmaGemm128ScaleReluRdna3_emitted_inflight_nonvacuous :
    nonvac_of% multiWaveWmmaGemm128ScaleReluRdna3_emitted_inflight_refines_hbm_bv := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC
  exact exists_and_of_forall
    (multiWaveWmmaGemm128ScaleReluRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)
    (Exists.imp (fun _ h => h.1)
      (lowerHKernel_emitted_inflightFt_exists_of_check multiWaveWmmaGemm128ScaleReluRdna3Verified rfl multiWaveWmmaGemm128ScaleReluRdna3_inflightCheck
        ptrs u32s wgX wgY (gemm128_storeBounds multiWaveWmmaGemm128ScaleReluRdna3_storeSites u32s wgX wgY hN128 hBoundC)
        kernarg hka hbmInit wgZ
        (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_scale_relu_rdna3"
          "mw128_scale_relu_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleReluEpilogue)
          ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
          hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => bvEvalValuOp .fmax (f32Mul x (u32s 3)) 0#32 0#32)
          (multiWaveWmmaGemm128ScaleReluRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))))

set_option maxHeartbeats 800000 in
/-- Non-vacuity of `multiWaveWmmaGemm128AffineRdna3_emitted_inflight_refines_hbm_bv`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem multiWaveWmmaGemm128AffineRdna3_emitted_inflight_nonvacuous :
    nonvac_of% multiWaveWmmaGemm128AffineRdna3_emitted_inflight_refines_hbm_bv := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC
  exact exists_and_of_forall
    (multiWaveWmmaGemm128AffineRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)
    (Exists.imp (fun _ h => h.1)
      (lowerHKernel_emitted_inflightFt_exists_of_check multiWaveWmmaGemm128AffineRdna3Verified rfl multiWaveWmmaGemm128AffineRdna3_inflightCheck
        ptrs u32s wgX wgY (gemm128_storeBounds multiWaveWmmaGemm128AffineRdna3_storeSites u32s wgX wgY hN128 hBoundC)
        kernarg hka hbmInit wgZ
        (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_affine_rdna3"
          "mw128_affine_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineEpilogue)
          ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
          hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => f32Add (f32Mul x (u32s 3)) (u32s 4))
          (multiWaveWmmaGemm128AffineRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))))

set_option maxHeartbeats 800000 in
/-- Non-vacuity of `multiWaveWmmaGemm128AffineReluRdna3_emitted_inflight_refines_hbm_bv`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem multiWaveWmmaGemm128AffineReluRdna3_emitted_inflight_nonvacuous :
    nonvac_of% multiWaveWmmaGemm128AffineReluRdna3_emitted_inflight_refines_hbm_bv := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC
  exact exists_and_of_forall
    (multiWaveWmmaGemm128AffineReluRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)
    (Exists.imp (fun _ h => h.1)
      (lowerHKernel_emitted_inflightFt_exists_of_check multiWaveWmmaGemm128AffineReluRdna3Verified rfl multiWaveWmmaGemm128AffineReluRdna3_inflightCheck
        ptrs u32s wgX wgY (gemm128_storeBounds multiWaveWmmaGemm128AffineReluRdna3_storeSites u32s wgX wgY hN128 hBoundC)
        kernarg hka hbmInit wgZ
        (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_affine_relu_rdna3"
          "mw128_affine_relu_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineReluEpilogue)
          ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
          hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => bvEvalValuOp .fmax (f32Add (f32Mul x (u32s 3)) (u32s 4)) 0#32 0#32)
          (multiWaveWmmaGemm128AffineReluRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))))

set_option maxHeartbeats 800000 in
/-- Non-vacuity of `multiWaveWmmaGemm128Exp2Rdna3_emitted_inflight_refines_hbm_bv`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem multiWaveWmmaGemm128Exp2Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% multiWaveWmmaGemm128Exp2Rdna3_emitted_inflight_refines_hbm_bv := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC
  exact exists_and_of_forall
    (multiWaveWmmaGemm128Exp2Rdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)
    (Exists.imp (fun _ h => h.1)
      (lowerHKernel_emitted_inflightFt_exists_of_check multiWaveWmmaGemm128Exp2Rdna3Verified rfl multiWaveWmmaGemm128Exp2Rdna3_inflightCheck
        ptrs u32s wgX wgY (gemm128_storeBounds multiWaveWmmaGemm128Exp2Rdna3_storeSites u32s wgX wgY hN128 hBoundC)
        kernarg hka hbmInit wgZ
        (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_exp2_rdna3"
          "mw128_exp2_wmma_gemm_grid" [] (some mw128Exp2Epilogue)
          ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
          hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => bvEvalValuOp .exp x 0#32 0#32)
          (multiWaveWmmaGemm128Exp2Rdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))))

set_option maxHeartbeats 800000 in
/-- Non-vacuity of `multiWaveWmmaGemm128SquareRdna3_emitted_inflight_refines_hbm_bv`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem multiWaveWmmaGemm128SquareRdna3_emitted_inflight_nonvacuous :
    nonvac_of% multiWaveWmmaGemm128SquareRdna3_emitted_inflight_refines_hbm_bv := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC
  exact exists_and_of_forall
    (multiWaveWmmaGemm128SquareRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)
    (Exists.imp (fun _ h => h.1)
      (lowerHKernel_emitted_inflightFt_exists_of_check multiWaveWmmaGemm128SquareRdna3Verified rfl multiWaveWmmaGemm128SquareRdna3_inflightCheck
        ptrs u32s wgX wgY (gemm128_storeBounds multiWaveWmmaGemm128SquareRdna3_storeSites u32s wgX wgY hN128 hBoundC)
        kernarg hka hbmInit wgZ
        (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_square_rdna3"
          "mw128_square_wmma_gemm_grid" [] (some mw128SquareEpilogue)
          ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
          hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => f32Mul x x)
          (multiWaveWmmaGemm128SquareRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))))

set_option maxHeartbeats 800000 in
/-- Non-vacuity of `multiWaveWmmaGemm128ClampLowRdna3_emitted_inflight_refines_hbm_bv`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem multiWaveWmmaGemm128ClampLowRdna3_emitted_inflight_nonvacuous :
    nonvac_of% multiWaveWmmaGemm128ClampLowRdna3_emitted_inflight_refines_hbm_bv := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC
  exact exists_and_of_forall
    (multiWaveWmmaGemm128ClampLowRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)
    (Exists.imp (fun _ h => h.1)
      (lowerHKernel_emitted_inflightFt_exists_of_check multiWaveWmmaGemm128ClampLowRdna3Verified rfl multiWaveWmmaGemm128ClampLowRdna3_inflightCheck
        ptrs u32s wgX wgY (gemm128_storeBounds multiWaveWmmaGemm128ClampLowRdna3_storeSites u32s wgX wgY hN128 hBoundC)
        kernarg hka hbmInit wgZ
        (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_clamp_low_rdna3"
          "mw128_clamp_low_wmma_gemm_grid" ["LO"] (some mw128ClampLowEpilogue)
          ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
          hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => bvEvalValuOp .fmax x (u32s 3) 0#32)
          (multiWaveWmmaGemm128ClampLowRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))))

/-- Non-vacuity of `multiWaveWmmaGemm64Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem multiWaveWmmaGemm64Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% multiWaveWmmaGemm64Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hA_lt hB_lt hInitA hInitB hTotLt hBoundA hBoundB hN64 hBoundC hW
  exact exists_and_of_forall
    (multiWaveWmmaGemm64Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hA_lt hB_lt hInitA hInitB hTotLt hBoundA hBoundB hN64 hBoundC hW)
    (Exists.imp (fun _ h => h.1)
      (lowerHKernel_emitted_inflightFt_exists_of_checkG multiWaveWmmaGemm64Rdna3Verified rfl
        multiWaveWmmaGemm64Rdna3_cfgAsyncCheckG multiWaveWmmaGemm64Rdna3_progInflightWf
        multiWaveWmmaGemm64Rdna3_wgpTailCheck multiWaveWmmaGemm64Rdna3_crossCheck
        ptrs u32s wgX wgY (gemm64_storeBounds u32s wgX wgY hN64 hBoundC)
        kernarg hka hbmInit wgZ
        (multiWaveWmmaGemm64Rdna3_execWP ptrs u32s hbmInit wgX wgY Amat BmatT hA_lt hB_lt
          hInitA hInitB hTotLt hBoundA hBoundB hN64 hBoundC)))

/-- Non-vacuity of `multiWaveWmmaGemm128Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem multiWaveWmmaGemm128Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% multiWaveWmmaGemm128Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hA_lt hB_lt hInitA hInitB hTotLt hBoundA hBoundB hN128 hBoundC hW
  exact exists_and_of_forall
    (multiWaveWmmaGemm128Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hA_lt hB_lt hInitA hInitB hTotLt hBoundA hBoundB hN128 hBoundC hW)
    (Exists.imp (fun _ h => h.1)
      (lowerHKernel_emitted_inflightFt_exists_of_checkG multiWaveWmmaGemm128Rdna3Verified rfl
        multiWaveWmmaGemm128Rdna3_cfgAsyncCheckG multiWaveWmmaGemm128Rdna3_progInflightWf
        multiWaveWmmaGemm128Rdna3_wgpTailCheck multiWaveWmmaGemm128Rdna3_crossCheck
        ptrs u32s wgX wgY (mw128_storeBounds u32s wgX wgY hN128 hBoundC)
        kernarg hka hbmInit wgZ
        (multiWaveWmmaGemm128Rdna3_execWP ptrs u32s hbmInit wgX wgY Amat BmatT hA_lt hB_lt
          hInitA hInitB hTotLt hBoundA hBoundB hN128 hBoundC)))

/-- Non-vacuity of `gemm128Ablation2x4Unhoisted_emitted_inflight_refines_hbm_bv`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem gemm128Ablation2x4Unhoisted_emitted_inflight_nonvacuous :
    nonvac_of% gemm128Ablation2x4Unhoisted_emitted_inflight_refines_hbm_bv := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC
  exact exists_and_of_forall
    (gemm128Ablation2x4Unhoisted_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)
    (Exists.imp (fun _ h => h.1)
      (lowerHKernel_emitted_inflightFt_exists_of_checkG gemm128Ablation2x4UnhoistedVerified rfl
        gemm128Ablation2x4Unhoisted_cfgAsyncCheckG gemm128Ablation2x4Unhoisted_progInflightWf
        gemm128Ablation2x4Unhoisted_wgpTailCheck gemm128Ablation2x4Unhoisted_crossCheck
        ptrs u32s wgX wgY (gemm128_storeBounds (fun x hx => gemm128Ablation2x4Unhoisted_storeSites ▸ hx)
          u32s wgX wgY hN128 hBoundC)
        kernarg hka hbmInit wgZ
        (wgGemm128Ablation1Deep_execWP "gemm128_ablation_2x4_unhoisted" none
          ptrs u32s hbmInit wgX wgY Amat BmatT hInitA hInitB hBoundA hBoundB hN128 hBoundC)))

/-- Non-vacuity of `flashAttn2Rdna3_emitted_inflight_refines_hbm_bv`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem flashAttn2Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% flashAttn2Rdna3_emitted_inflight_refines_hbm_bv := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ Qmat Kmat VTmat hN hD hInitQ hInitK hInitVT hBoundQ hBoundK hBoundVT hBoundO
  exact exists_and_of_forall
    (flashAttn2Rdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit wgX wgY wgZ Qmat Kmat VTmat hN hD hInitQ hInitK hInitVT hBoundQ hBoundK hBoundVT hBoundO)
    (Exists.imp (fun _ h => h.1)
      (lowerHKernel_emitted_inflightFt_exists_of_checkG flashAttn2Rdna3Verified rfl
        flashAttn2Rdna3_cfgAsyncCheckG flashAttn2Rdna3_progInflightWf
        flashAttn2Rdna3_wgpTailCheck flashAttn2Rdna3_crossCheck
        ptrs u32s wgX wgY (fa2_storeBounds u32s wgX wgY hN hD hBoundO)
        kernarg hka hbmInit wgZ
        (flashAttn2Rdna3_execWP ptrs u32s hbmInit wgX wgY Qmat Kmat VTmat hN hD
          hInitQ hInitK hInitVT hBoundQ hBoundK hBoundVT hBoundO)))

end OpLean.High
