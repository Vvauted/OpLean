/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.InflightNonVacuityCore

/-!
# Non-Vacuity of the Single-Wave `vk.emitted` In-Flight Theorems
(`OpLean.High.InflightNonVacuityW`)

For each of the 12 Class W `StrongIR` kernels, the 4 Class LW low-level kernels and the 8 LLM lane
kernels (all single-wave), the sequential `BvCfgExec` execution that the kernel's functional theorem
produces is turned into a lock-step walk (`lockWalk_of_bvCfgExec_one`) and lifted to a complete
`InflightFtRun vk.emitted` run (`inflightFtRun_emitted_exists_one`).
-/

@[expose] public section

set_option linter.concreteInstances false

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High.Examples
open OpLean.High.Suite

/-- Non-vacuity of `doubleBufWmmaGemmRdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem doubleBufWmmaGemmRdna3_emitted_inflight_nonvacuous :
    nonvac_of% doubleBufWmmaGemmRdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hA_lt hB_lt hInitA hInitB hTotLt hBoundA hBoundB hN16 hBoundC hW
  exact exists_and_of_forall
    (doubleBufWmmaGemmRdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hA_lt hB_lt hInitA hInitB hTotLt hBoundA hBoundB hN16 hBoundC hW)
    (inflightFtRun_emitted_exists_one_of_ex doubleBufWmmaGemmRdna3Verified doubleBufWmmaGemmRdna3_gInflightCheck _ _ _ _ _
      (doubleBufWmmaGemmRdna3_bv_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ
        Amat BmatT hA_lt hB_lt hInitA hInitB hTotLt hBoundA hBoundB hN16 hBoundC))

/-- Non-vacuity of `predicatedTailReduceRdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem predicatedTailReduceRdna3_emitted_inflight_nonvacuous :
    nonvac_of% predicatedTailReduceRdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ valNat hInitX hBound
  exact exists_and_of_forall
    (predicatedTailReduceRdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ valNat hInitX hBound)
    (inflightFtRun_emitted_exists_one_of_ex predicatedTailReduceRdna3Verified predicatedTailReduceRdna3_gInflightCheck _ _ _ _ _
      (predicatedTailReduceRdna3_auto ptrs u32s kernarg hka hbmInit wgX wgY wgZ valNat hInitX hBound))

/-- Non-vacuity of `dualPathReduceRdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem dualPathReduceRdna3_emitted_inflight_nonvacuous :
    nonvac_of% dualPathReduceRdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound
  exact exists_and_of_forall
    (dualPathReduceRdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound)
    (inflightFtRun_emitted_exists_one_of_ex dualPathReduceRdna3Verified dualPathReduceRdna3_gInflightCheck _ _ _ _ _
      (dualPathReduceRdna3_auto ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound))

/-- Non-vacuity of `expSumNorm32Fp32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem expSumNorm32Fp32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% expSumNorm32Fp32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound
  exact exists_and_of_forall
    (expSumNorm32Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound)
    (inflightFtRun_emitted_exists_one_of_ex expSumNorm32Fp32Rdna3Verified expSumNorm32Fp32Rdna3_gInflightCheck _ _ _ _ _
      (expSumNorm32Fp32Rdna3_auto ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound))

/-- Non-vacuity of `tailVecAddU32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem tailVecAddU32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% tailVecAddU32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound
  exact exists_and_of_forall
    (tailVecAddU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound)
    (inflightFtRun_emitted_exists_one_of_ex tailVecAddU32Rdna3Verified tailVecAddU32Rdna3_gInflightCheck _ _ _ _ _
      (tailVecAddU32Rdna3_auto ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound))

/-- Non-vacuity of `tailFmaAxpyFp32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem tailFmaAxpyFp32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% tailFmaAxpyFp32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound
  exact exists_and_of_forall
    (tailFmaAxpyFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound)
    (inflightFtRun_emitted_exists_one_of_ex tailFmaAxpyFp32Rdna3Verified tailFmaAxpyFp32Rdna3_gInflightCheck _ _ _ _ _
      (tailFmaAxpyFp32Rdna3_auto ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound))

/-- Non-vacuity of `tailBiasReluFp32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem tailBiasReluFp32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% tailBiasReluFp32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound
  exact exists_and_of_forall
    (tailBiasReluFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound)
    (inflightFtRun_emitted_exists_one_of_ex tailBiasReluFp32Rdna3Verified tailBiasReluFp32Rdna3_gInflightCheck _ _ _ _ _
      (tailBiasReluFp32Rdna3_auto ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound))

/-- Non-vacuity of `tailDotReduceU32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem tailDotReduceU32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% tailDotReduceU32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound
  exact exists_and_of_forall
    (tailDotReduceU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound)
    (inflightFtRun_emitted_exists_one_of_ex tailDotReduceU32Rdna3Verified tailDotReduceU32Rdna3_gInflightCheck _ _ _ _ _
      (tailDotReduceU32Rdna3_auto ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound))

/-- Non-vacuity of `condAddOrMulU32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem condAddOrMulU32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% condAddOrMulU32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound
  exact exists_and_of_forall
    (condAddOrMulU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound)
    (inflightFtRun_emitted_exists_one_of_ex condAddOrMulU32Rdna3Verified condAddOrMulU32Rdna3_gInflightCheck _ _ _ _ _
      (condAddOrMulU32Rdna3_auto ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound))

/-- Non-vacuity of `condFaddOrFsubFp32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem condFaddOrFsubFp32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% condFaddOrFsubFp32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound
  exact exists_and_of_forall
    (condFaddOrFsubFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound)
    (inflightFtRun_emitted_exists_one_of_ex condFaddOrFsubFp32Rdna3Verified condFaddOrFsubFp32Rdna3_gInflightCheck _ _ _ _ _
      (condFaddOrFsubFp32Rdna3_auto ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound))

/-- Non-vacuity of `condFmaOrFmulFp32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem condFmaOrFmulFp32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% condFmaOrFmulFp32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound
  exact exists_and_of_forall
    (condFmaOrFmulFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound)
    (inflightFtRun_emitted_exists_one_of_ex condFmaOrFmulFp32Rdna3Verified condFmaOrFmulFp32Rdna3_gInflightCheck _ _ _ _ _
      (condFmaOrFmulFp32Rdna3_auto ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound))

/-- Non-vacuity of `condReluOrPassFp32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem condReluOrPassFp32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% condReluOrPassFp32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound
  exact exists_and_of_forall
    (condReluOrPassFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound)
    (inflightFtRun_emitted_exists_one_of_ex condReluOrPassFp32Rdna3Verified condReluOrPassFp32Rdna3_gInflightCheck _ _ _ _ _
      (condReluOrPassFp32Rdna3_auto ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound))

/-- Non-vacuity of `allReduceRdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem allReduceRdna3_emitted_inflight_nonvacuous :
    nonvac_of% allReduceRdna3_emitted_inflight_refines_hbm := by
  intro _ xPtr yPtr scalePtr outPtr mode n wgX wgY wgZ hwg hbmInit
  exact exists_and_of_forall
    (allReduceRdna3_emitted_inflight_refines_hbm xPtr yPtr scalePtr outPtr mode n wgX wgY wgZ hwg hbmInit)
    (inflightFtRun_emitted_exists_one_of_ex OpLean.Examples.AllReduceRdna3.verified allReduceRdna3_gInflightCheck _ _ _ _ _
      (OpLean.Examples.AllReduceRdna3.allReduce_rdna3_bv_refines_hbm xPtr yPtr scalePtr outPtr
        mode n wgX wgY wgZ hwg hbmInit))

/-- Non-vacuity of `swizzledTransposeRdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem swizzledTransposeRdna3_emitted_inflight_nonvacuous :
    nonvac_of% swizzledTransposeRdna3_emitted_inflight_refines_hbm := by
  intro _ bm bn ti tj inPtr outPtr wgZ hbm_pos hbn_pos hti htj hdim hbmInit
  exact exists_and_of_forall
    (swizzledTransposeRdna3_emitted_inflight_refines_hbm bm bn ti tj inPtr outPtr wgZ hbm_pos hbn_pos hti htj hdim hbmInit)
    (inflightFtRun_emitted_exists_one_of_ex OpLean.Examples.SwizzledTransposeRdna3.verified swizzledTransposeRdna3_gInflightCheck _ _ _ _ _
      (OpLean.Examples.SwizzledTransposeRdna3.swizzledTranspose_rdna3_bv_refines_hbm
        bm bn ti tj inPtr outPtr wgZ hbm_pos hbn_pos hti htj hdim hbmInit).1)

/-- Non-vacuity of `wmmaGemmRdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem wmmaGemmRdna3_emitted_inflight_nonvacuous :
    nonvac_of% wmmaGemmRdna3_emitted_inflight_refines_hbm := by
  intro _ aPtr bPtr dPtr wgX wgY wgZ A B hA_val hB_val hAcc hbmInit hA_mem hB_mem hW
  exact exists_and_of_forall
    (wmmaGemmRdna3_emitted_inflight_refines_hbm aPtr bPtr dPtr wgX wgY wgZ A B hA_val hB_val hAcc hbmInit hA_mem hB_mem hW)
    (inflightFtRun_emitted_exists_one_of_ex OpLean.Examples.WmmaGemmRdna3.verified wmmaGemmRdna3_gInflightCheck _ _ _ _ _
      (OpLean.Examples.WmmaGemmRdna3.wmmaGemm_rdna3_bv_refines_hbm aPtr bPtr dPtr wgX wgY wgZ
        A B hA_val hB_val hAcc hbmInit hA_mem hB_mem))

/-- Non-vacuity of `tiledWmmaGemmRdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem tiledWmmaGemmRdna3_emitted_inflight_nonvacuous :
    nonvac_of% tiledWmmaGemmRdna3_emitted_inflight_refines_hbm := by
  intro _ bm bn kLoop ti tj aPtr bPtr cPtr wgZ hbm_pos hbn_pos hti htj hDimA hDimB hDimC A B hA_val hB_val hAcc hbmInit hA_mem hB_mem hW
  exact exists_and_of_forall
    (tiledWmmaGemmRdna3_emitted_inflight_refines_hbm bm bn kLoop ti tj aPtr bPtr cPtr wgZ hbm_pos hbn_pos hti htj hDimA hDimB hDimC A B hA_val hB_val hAcc hbmInit hA_mem hB_mem hW)
    (inflightFtRun_emitted_exists_one_of_ex OpLean.Examples.TiledWmmaGemmRdna3.verified tiledWmmaGemmRdna3_gInflightCheck _ _ _ _ _
      (OpLean.Examples.TiledWmmaGemmRdna3.tiledWmmaGemm_rdna3_bv_refines_hbm bm bn kLoop ti tj aPtr bPtr cPtr wgZ hbm_pos hbn_pos hti htj hDimA hDimB hDimC
        A B hA_val hB_val hAcc hbmInit hA_mem hB_mem))

end OpLean.High

namespace OpLean.Llm

open OpLean OpLean.Lang OpLean.AMDGPU OpLean.High

/-- Non-vacuity of `packBf16_emitted_inflight_functional`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem packBf16_emitted_inflight_nonvacuous :
    nonvac_of% packBf16_emitted_inflight_functional := by
  intro _ ptrs u32s kernarg hka hbm wgX wgY wgZ
  exact exists_and_of_forall
    (packBf16_emitted_inflight_functional ptrs u32s kernarg hka hbm wgX wgY wgZ)
    (LaneKernel.emitted_inflight_exists_of_functional rfl packBf16_gInflightCheck packBf16_functional
      ptrs u32s kernarg hka hbm wgX wgY wgZ)

/-- Non-vacuity of `swiglu_emitted_inflight_functional`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem swiglu_emitted_inflight_nonvacuous :
    nonvac_of% swiglu_emitted_inflight_functional := by
  intro _ ptrs u32s kernarg hka hbm wgX wgY wgZ
  exact exists_and_of_forall
    (swiglu_emitted_inflight_functional ptrs u32s kernarg hka hbm wgX wgY wgZ)
    (LaneKernel.emitted_inflight_exists_of_functional rfl swiglu_gInflightCheck swiglu_functional
      ptrs u32s kernarg hka hbm wgX wgY wgZ)

/-- Non-vacuity of `rope_emitted_inflight_functional`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem rope_emitted_inflight_nonvacuous :
    nonvac_of% rope_emitted_inflight_functional := by
  intro _ ptrs u32s kernarg hka hbm wgX wgY wgZ
  exact exists_and_of_forall
    (rope_emitted_inflight_functional ptrs u32s kernarg hka hbm wgX wgY wgZ)
    (LaneKernel.emitted_inflight_exists_of_functional rfl rope_gInflightCheck rope_functional
      ptrs u32s kernarg hka hbm wgX wgY wgZ)

/-- Non-vacuity of `resRmsNormC2_emitted_inflight_functional`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem resRmsNormC2_emitted_inflight_nonvacuous :
    nonvac_of% resRmsNormC2_emitted_inflight_functional := by
  intro _ ptrs u32s kernarg hka hbm wgX wgY wgZ
  exact exists_and_of_forall
    (resRmsNormC2_emitted_inflight_functional ptrs u32s kernarg hka hbm wgX wgY wgZ)
    (LaneKernel.emitted_inflight_exists_of_functional rfl resRmsNormC2_gInflightCheck resRmsNormC2_functional
      ptrs u32s kernarg hka hbm wgX wgY wgZ)

/-- Non-vacuity of `resRmsNormC10_emitted_inflight_functional`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem resRmsNormC10_emitted_inflight_nonvacuous :
    nonvac_of% resRmsNormC10_emitted_inflight_functional := by
  intro _ ptrs u32s kernarg hka hbm wgX wgY wgZ
  exact exists_and_of_forall
    (resRmsNormC10_emitted_inflight_functional ptrs u32s kernarg hka hbm wgX wgY wgZ)
    (LaneKernel.emitted_inflight_exists_of_functional rfl resRmsNormC10_gInflightCheck resRmsNormC10_functional
      ptrs u32s kernarg hka hbm wgX wgY wgZ)

/-- Non-vacuity of `causalSoftmaxC2_emitted_inflight_functional`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem causalSoftmaxC2_emitted_inflight_nonvacuous :
    nonvac_of% causalSoftmaxC2_emitted_inflight_functional := by
  intro _ ptrs u32s kernarg hka hbm wgX wgY wgZ
  exact exists_and_of_forall
    (causalSoftmaxC2_emitted_inflight_functional ptrs u32s kernarg hka hbm wgX wgY wgZ)
    (LaneKernel.emitted_inflight_exists_of_functional rfl causalSoftmaxC2_gInflightCheck causalSoftmaxC2_functional
      ptrs u32s kernarg hka hbm wgX wgY wgZ)

/-- Non-vacuity of `causalSoftmaxC4_emitted_inflight_functional`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem causalSoftmaxC4_emitted_inflight_nonvacuous :
    nonvac_of% causalSoftmaxC4_emitted_inflight_functional := by
  intro _ ptrs u32s kernarg hka hbm wgX wgY wgZ
  exact exists_and_of_forall
    (causalSoftmaxC4_emitted_inflight_functional ptrs u32s kernarg hka hbm wgX wgY wgZ)
    (LaneKernel.emitted_inflight_exists_of_functional rfl causalSoftmaxC4_gInflightCheck causalSoftmaxC4_functional
      ptrs u32s kernarg hka hbm wgX wgY wgZ)

/-- Non-vacuity of `causalSoftmaxC8_emitted_inflight_functional`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem causalSoftmaxC8_emitted_inflight_nonvacuous :
    nonvac_of% causalSoftmaxC8_emitted_inflight_functional := by
  intro _ ptrs u32s kernarg hka hbm wgX wgY wgZ
  exact exists_and_of_forall
    (causalSoftmaxC8_emitted_inflight_functional ptrs u32s kernarg hka hbm wgX wgY wgZ)
    (LaneKernel.emitted_inflight_exists_of_functional rfl causalSoftmaxC8_gInflightCheck causalSoftmaxC8_functional
      ptrs u32s kernarg hka hbm wgX wgY wgZ)

/-- Non-vacuity of `packBf16_emitted_inflight_spec`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem packBf16_emitted_inflight_spec_nonvacuous :
    nonvac_of% packBf16_emitted_inflight_spec := by
  intro _ ptrs u32s kernarg hka hbm wgX wgY wgZ h7 hs hb
  exact exists_and_of_forall
    (packBf16_emitted_inflight_spec ptrs u32s kernarg hka hbm wgX wgY wgZ h7 hs hb)
    (LaneKernel.emitted_inflight_exists_of_functional rfl packBf16_gInflightCheck packBf16_functional
      ptrs u32s kernarg hka hbm wgX wgY wgZ)

end OpLean.Llm
