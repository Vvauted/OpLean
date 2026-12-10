/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.InflightNonVacuityCore

/-!
# Non-Vacuity of the Multi-Wave Scalar (Class S) and Low-Level Multi-Wave (Class LM)
`vk.emitted` In-Flight Theorems (`OpLean.High.InflightNonVacuityS`)

Class S: the symbolic word evaluation `symStep` (checked by `rfl`) gives an `HWgExec` judgment, which
`lockTraceCert_of_wg` turns into a `LockTraceCert`; Class LM: the kernels' own top-level
`*_lockTraceCert` theorems. In both cases the certificate's lock-step walk is lifted to a complete
`InflightFtRun vk.emitted` run (`inflightFtRun_emitted_exists`).
-/

@[expose] public section

set_option linter.concreteInstances false

namespace OpLean.High.Examples

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Suite OpLean.High.Auto

/-- Non-vacuity of `multiWaveFmaReduceRdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem multiWaveFmaReduceRdna3_emitted_inflight_nonvacuous :
    nonvac_of% multiWaveFmaReduceRdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit aNat bNat cNat haLt hbLt _hcLt hSumLt wgX wgY wgZ hInitA hInitB hInitC hBound hSep
  exact exists_and_of_forall
    (multiWaveFmaReduceRdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit aNat bNat cNat haLt hbLt _hcLt hSumLt wgX wgY wgZ hInitA hInitB hInitC hBound hSep)
    (symWg_emitted_inflight_exists_single multiWaveFmaReduceRdna3HK multiWaveFmaReduceRdna3Verified rfl multiWaveFmaReduceRdna3_gInflightCheck
      (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep (by rfl))

end OpLean.High.Examples

namespace OpLean.High.Suite

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Suite OpLean.High.Auto

/-- Non-vacuity of `expSumNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem expSumNorm64Wg2Fp32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% expSumNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep
  exact exists_and_of_forall
    (expSumNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep)
    (symWg_emitted_inflight_exists_single expSumNorm64Wg2Fp32Rdna3HK expSumNorm64Wg2Fp32Rdna3Verified rfl expSumNorm64Wg2Fp32Rdna3_gInflightCheck
      (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep (by rfl))

/-- Non-vacuity of `expSumNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem expSumNorm128Wg4Fp32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% expSumNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep
  exact exists_and_of_forall
    (expSumNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep)
    (symWg_emitted_inflight_exists_single expSumNorm128Wg4Fp32Rdna3HK expSumNorm128Wg4Fp32Rdna3Verified rfl expSumNorm128Wg4Fp32Rdna3_gInflightCheck
      (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep (by rfl))

/-- Non-vacuity of `rmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem rmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% rmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep
  exact exists_and_of_forall
    (rmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep)
    (symWg_emitted_inflight_exists_single rmsVarNorm64Wg2Fp32Rdna3HK rmsVarNorm64Wg2Fp32Rdna3Verified rfl rmsVarNorm64Wg2Fp32Rdna3_gInflightCheck
      (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep (by rfl))

/-- Non-vacuity of `rmsVarNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem rmsVarNorm128Wg4Fp32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% rmsVarNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep
  exact exists_and_of_forall
    (rmsVarNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep)
    (symWg_emitted_inflight_exists_single rmsVarNorm128Wg4Fp32Rdna3HK rmsVarNorm128Wg4Fp32Rdna3Verified rfl rmsVarNorm128Wg4Fp32Rdna3_gInflightCheck
      (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep (by rfl))

/-- Non-vacuity of `layerNormCore64Wg2Fp32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem layerNormCore64Wg2Fp32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% layerNormCore64Wg2Fp32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep
  exact exists_and_of_forall
    (layerNormCore64Wg2Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep)
    (symWg_emitted_inflight_exists_single layerNormCore64Wg2Fp32Rdna3HK layerNormCore64Wg2Fp32Rdna3Verified rfl layerNormCore64Wg2Fp32Rdna3_gInflightCheck
      (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep (by rfl))

/-- Non-vacuity of `residualRmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem residualRmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% residualRmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep
  exact exists_and_of_forall
    (residualRmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep)
    (symWg_emitted_inflight_exists_single residualRmsVarNorm64Wg2Fp32Rdna3HK residualRmsVarNorm64Wg2Fp32Rdna3Verified rfl residualRmsVarNorm64Wg2Fp32Rdna3_gInflightCheck
      (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep (by rfl))

/-- Non-vacuity of `l2EnergyNorm256Wg8Fp32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem l2EnergyNorm256Wg8Fp32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% l2EnergyNorm256Wg8Fp32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep
  exact exists_and_of_forall
    (l2EnergyNorm256Wg8Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep)
    (symWg_emitted_inflight_exists_single l2EnergyNorm256Wg8Fp32Rdna3HK l2EnergyNorm256Wg8Fp32Rdna3Verified rfl l2EnergyNorm256Wg8Fp32Rdna3_gInflightCheck
      (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep (by rfl))

/-- Non-vacuity of `wg2WaveAddU32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem wg2WaveAddU32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% wg2WaveAddU32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep
  exact exists_and_of_forall
    (wg2WaveAddU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep)
    (symWg_emitted_inflight_exists_single wg2WaveAddU32Rdna3HK wg2WaveAddU32Rdna3Verified rfl wg2WaveAddU32Rdna3_gInflightCheck
      (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep (by rfl))

/-- Non-vacuity of `wg4WaveBiasReluFp32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem wg4WaveBiasReluFp32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% wg4WaveBiasReluFp32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep
  exact exists_and_of_forall
    (wg4WaveBiasReluFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep)
    (symWg_emitted_inflight_exists_single wg4WaveBiasReluFp32Rdna3HK wg4WaveBiasReluFp32Rdna3Verified rfl wg4WaveBiasReluFp32Rdna3_gInflightCheck
      (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep (by rfl))

/-- Non-vacuity of `wg8WaveAxpyFp32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem wg8WaveAxpyFp32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% wg8WaveAxpyFp32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep
  exact exists_and_of_forall
    (wg8WaveAxpyFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep)
    (symWg_emitted_inflight_exists_single wg8WaveAxpyFp32Rdna3HK wg8WaveAxpyFp32Rdna3Verified rfl wg8WaveAxpyFp32Rdna3_gInflightCheck
      (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep (by rfl))

/-- Non-vacuity of `wg2WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem wg2WaveSumReduceU32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% wg2WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep
  exact exists_and_of_forall
    (wg2WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep)
    (symWg_emitted_inflight_exists_single wg2WaveSumReduceU32Rdna3HK wg2WaveSumReduceU32Rdna3Verified rfl wg2WaveSumReduceU32Rdna3_gInflightCheck
      (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep (by rfl))

/-- Non-vacuity of `wg4WaveDotReduceU32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem wg4WaveDotReduceU32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% wg4WaveDotReduceU32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep
  exact exists_and_of_forall
    (wg4WaveDotReduceU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep)
    (symWg_emitted_inflight_exists_single wg4WaveDotReduceU32Rdna3HK wg4WaveDotReduceU32Rdna3Verified rfl wg4WaveDotReduceU32Rdna3_gInflightCheck
      (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep (by rfl))

/-- Non-vacuity of `wg4WaveCondReduceU32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem wg4WaveCondReduceU32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% wg4WaveCondReduceU32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep
  exact exists_and_of_forall
    (wg4WaveCondReduceU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep)
    (symWg_emitted_inflight_exists_single wg4WaveCondReduceU32Rdna3HK wg4WaveCondReduceU32Rdna3Verified rfl wg4WaveCondReduceU32Rdna3_gInflightCheck
      (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep (by rfl))

/-- Non-vacuity of `wg8WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem wg8WaveSumReduceU32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% wg8WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep
  exact exists_and_of_forall
    (wg8WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep)
    (symWg_emitted_inflight_exists_single wg8WaveSumReduceU32Rdna3HK wg8WaveSumReduceU32Rdna3Verified rfl wg8WaveSumReduceU32Rdna3_gInflightCheck
      (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep (by rfl))

/-- Non-vacuity of `wg8WaveCondDotOrSumFp32Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem wg8WaveCondDotOrSumFp32Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% wg8WaveCondDotOrSumFp32Rdna3_emitted_inflight_refines_hbm := by
  intro _ ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep
  exact exists_and_of_forall
    (wg8WaveCondDotOrSumFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep)
    (symWg_emitted_inflight_exists_single wg8WaveCondDotOrSumFp32Rdna3HK wg8WaveCondDotOrSumFp32Rdna3Verified rfl wg8WaveCondDotOrSumFp32Rdna3_gInflightCheck
      (by decide) ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep (by rfl))

end OpLean.High.Suite

namespace OpLean.High

open OpLean.Lang OpLean.AMDGPU

/-- Non-vacuity of `fusedFmaReduceRdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem fusedFmaReduceRdna3_emitted_inflight_nonvacuous :
    nonvac_of% fusedFmaReduceRdna3_emitted_inflight_refines_hbm := by
  intro _ G wgX aPtr bPtr cPtr outPtr mode wgY wgZ hwgX hG aAt bAt cAt hbmInit hA hB hC hElemLt hSumLt hSep
  exact exists_and_of_forall
    (fusedFmaReduceRdna3_emitted_inflight_refines_hbm G wgX aPtr bPtr cPtr outPtr mode wgY wgZ hwgX hG aAt bAt cAt hbmInit hA hB hC hElemLt hSumLt hSep)
    (Exists.imp (fun _ h => h.1)
      (inflightFtRun_emitted_exists OpLean.Examples.FusedFmaReduceRdna3.verified fusedFmaReduceRdna3_gInflightCheck _ _ _ _ _
        (fusedFmaReduceRdna3_lockTraceCert G wgX aPtr bPtr cPtr outPtr mode wgY wgZ
          hwgX hG aAt bAt cAt hbmInit hA hB hC hElemLt hSumLt hSep)))

/-- Non-vacuity of `swizzledTranspose64Rdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem swizzledTranspose64Rdna3_emitted_inflight_nonvacuous :
    nonvac_of% swizzledTranspose64Rdna3_emitted_inflight_refines_hbm := by
  intro _ bm bn ti tj inPtr outPtr wgZ hbm_pos hbn_pos hti htj hdim hbmInit
  exact exists_and_of_forall
    (swizzledTranspose64Rdna3_emitted_inflight_refines_hbm bm bn ti tj inPtr outPtr wgZ hbm_pos hbn_pos hti htj hdim hbmInit)
    (Exists.imp (fun _ h => h.1)
      (inflightFtRun_emitted_exists OpLean.Examples.SwizzledTransposeMultiWaveRdna3.verified swizzledTranspose64Rdna3_gInflightCheck _ _ _ _ _
        (swizzledTranspose64Rdna3_lockTraceCert bm bn ti tj inPtr outPtr wgZ
          hbm_pos hbn_pos hti htj hdim hbmInit)))

set_option maxHeartbeats 800000 in
/-- Non-vacuity of `industrialWmmaGemmRdna3_emitted_inflight_refines_hbm`: under the same hypotheses a complete
`InflightFtRun vk.emitted` run exists, and it satisfies the postcondition. -/
theorem industrialWmmaGemmRdna3_emitted_inflight_nonvacuous :
    nonvac_of% industrialWmmaGemmRdna3_emitted_inflight_refines_hbm := by
  intro _ bm bn kLoop ti tj aPtr bPtr cPtr wgZ hbm_pos hbn_pos hti htj hDimA hDimB hDimC A B hA_val hB_val hAcc hbmInit hA_mem hB_mem hW
  exact exists_and_of_forall
    (industrialWmmaGemmRdna3_emitted_inflight_refines_hbm bm bn kLoop ti tj aPtr bPtr cPtr wgZ hbm_pos hbn_pos hti htj hDimA hDimB hDimC A B hA_val hB_val hAcc hbmInit hA_mem hB_mem hW)
    (Exists.imp (fun _ h => h.1)
      (inflightFtRun_emitted_exists OpLean.Examples.IndustrialWmmaGemmRdna3.verified industrialWmmaGemmRdna3_gInflightCheck _ _ _ _ _
        (industrialWmmaGemmRdna3_lockTraceCert bm bn kLoop ti tj aPtr bPtr cPtr wgZ
          hbm_pos hbn_pos hti htj hDimA hDimB hDimC A B hA_val hB_val hAcc
          hbmInit hA_mem hB_mem hW)))

end OpLean.High
