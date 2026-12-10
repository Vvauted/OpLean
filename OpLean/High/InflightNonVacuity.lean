/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.InflightNonVacuityH
public import OpLean.High.InflightNonVacuityW
public import OpLean.High.InflightNonVacuityS

/-!
# Non-Vacuity of the Complete 58-Kernel `gfx1100` `vk.emitted` In-Flight Catalogue
(`OpLean.High.InflightNonVacuity`)

Every field of `Gfx1100EmittedInflightSuite` (`OpLean.High.InflightAll`) for a catalogue kernel has
the shape `∀ hyps, ∀ stF, InflightFtRun vk.emitted (abiLaunchBvWorkgroupState …) stF → post stF`.
`Gfx1100EmittedInflightNonVacuity` has, for each of the **58** catalogue kernels (plus the
`pack_bf16` textbook element specification), the field `nonvac_of% thm`, i.e.
`∀ hyps, ∃ stF, InflightFtRun vk.emitted (abiLaunchBvWorkgroupState …) stF ∧ post stF` over
*exactly the same* hypotheses `hyps`: whenever the functional theorem's hypotheses hold, a complete
free-running in-flight run of the emitted binary from the padded hardware launch state exists (and
satisfies the postcondition). `oplean_gfx1100_emitted_inflight_nonvacuous` proves it, and
`oplean_gfx1100_emitted_inflight_sound_and_nonvacuous` bundles it with the soundness suite.

Proof routes (see `OpLean.High.InflightNonVacuityCore`):
* Class H (11), MU + FA (4), S (16), LM (3): the `LockTraceCert` each functional proof builds
  (re-derived the same way), its lock-step walk, lifted to `vk.emitted`
  (`inflightFtRun_emitted_exists`).
* Class W (12), LW (4), LLM (8): the sequential `BvCfgExec` execution each functional proof
  produces, realized as a lock-step walk (`lockWalk_of_bvCfgExec_one`) and lifted to `vk.emitted`
  (`inflightFtRun_emitted_exists_one`).
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High.Examples
open OpLean.High.Suite

/-- Non-vacuity record of the 58-kernel `gfx1100` catalogue: for each kernel the statement
`∀ hyps, ∃ stF, InflightFtRun vk.emitted (launch …) stF ∧ post stF` with the hypotheses of the
corresponding `Gfx1100EmittedInflightSuite` field. -/
structure Gfx1100EmittedInflightNonVacuity : Prop where
  h01_gemm128Ablation2x4Hoisted1Deep : nonvac_of% gemm128Ablation2x4Hoisted1Deep_emitted_inflight_refines_hbm_bv
  h02_multiWaveWmmaGemm128FastRdna3 : nonvac_of% multiWaveWmmaGemm128FastRdna3_emitted_inflight_refines_hbm_bv
  h03_multiWaveWmmaGemm128ReluRdna3 : nonvac_of% multiWaveWmmaGemm128ReluRdna3_emitted_inflight_refines_hbm_bv
  h04_multiWaveWmmaGemm128ScaleRdna3 : nonvac_of% multiWaveWmmaGemm128ScaleRdna3_emitted_inflight_refines_hbm_bv
  h05_multiWaveWmmaGemm128BiasAddRdna3 : nonvac_of% multiWaveWmmaGemm128BiasAddRdna3_emitted_inflight_refines_hbm_bv
  h06_multiWaveWmmaGemm128ScaleReluRdna3 : nonvac_of% multiWaveWmmaGemm128ScaleReluRdna3_emitted_inflight_refines_hbm_bv
  h07_multiWaveWmmaGemm128AffineRdna3 : nonvac_of% multiWaveWmmaGemm128AffineRdna3_emitted_inflight_refines_hbm_bv
  h08_multiWaveWmmaGemm128AffineReluRdna3 : nonvac_of% multiWaveWmmaGemm128AffineReluRdna3_emitted_inflight_refines_hbm_bv
  h09_multiWaveWmmaGemm128Exp2Rdna3 : nonvac_of% multiWaveWmmaGemm128Exp2Rdna3_emitted_inflight_refines_hbm_bv
  h10_multiWaveWmmaGemm128SquareRdna3 : nonvac_of% multiWaveWmmaGemm128SquareRdna3_emitted_inflight_refines_hbm_bv
  h11_multiWaveWmmaGemm128ClampLowRdna3 : nonvac_of% multiWaveWmmaGemm128ClampLowRdna3_emitted_inflight_refines_hbm_bv
  mu01_multiWaveWmmaGemm64Rdna3 : nonvac_of% multiWaveWmmaGemm64Rdna3_emitted_inflight_refines_hbm
  mu02_multiWaveWmmaGemm128Rdna3 : nonvac_of% multiWaveWmmaGemm128Rdna3_emitted_inflight_refines_hbm
  mu03_gemm128Ablation2x4Unhoisted : nonvac_of% gemm128Ablation2x4Unhoisted_emitted_inflight_refines_hbm_bv
  fa01_flashAttn2Rdna3 : nonvac_of% flashAttn2Rdna3_emitted_inflight_refines_hbm_bv
  w01_doubleBufWmmaGemmRdna3 : nonvac_of% doubleBufWmmaGemmRdna3_emitted_inflight_refines_hbm
  w02_predicatedTailReduceRdna3 : nonvac_of% predicatedTailReduceRdna3_emitted_inflight_refines_hbm
  w03_dualPathReduceRdna3 : nonvac_of% dualPathReduceRdna3_emitted_inflight_refines_hbm
  w04_expSumNorm32Fp32Rdna3 : nonvac_of% expSumNorm32Fp32Rdna3_emitted_inflight_refines_hbm
  w05_tailVecAddU32Rdna3 : nonvac_of% tailVecAddU32Rdna3_emitted_inflight_refines_hbm
  w06_tailFmaAxpyFp32Rdna3 : nonvac_of% tailFmaAxpyFp32Rdna3_emitted_inflight_refines_hbm
  w07_tailBiasReluFp32Rdna3 : nonvac_of% tailBiasReluFp32Rdna3_emitted_inflight_refines_hbm
  w08_tailDotReduceU32Rdna3 : nonvac_of% tailDotReduceU32Rdna3_emitted_inflight_refines_hbm
  w09_condAddOrMulU32Rdna3 : nonvac_of% condAddOrMulU32Rdna3_emitted_inflight_refines_hbm
  w10_condFaddOrFsubFp32Rdna3 : nonvac_of% condFaddOrFsubFp32Rdna3_emitted_inflight_refines_hbm
  w11_condFmaOrFmulFp32Rdna3 : nonvac_of% condFmaOrFmulFp32Rdna3_emitted_inflight_refines_hbm
  w12_condReluOrPassFp32Rdna3 : nonvac_of% condReluOrPassFp32Rdna3_emitted_inflight_refines_hbm
  s01_multiWaveFmaReduceRdna3 : nonvac_of% OpLean.High.Examples.multiWaveFmaReduceRdna3_emitted_inflight_refines_hbm
  s02_expSumNorm64Wg2Fp32Rdna3 : nonvac_of% OpLean.High.Suite.expSumNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm
  s03_expSumNorm128Wg4Fp32Rdna3 : nonvac_of% OpLean.High.Suite.expSumNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm
  s04_rmsVarNorm64Wg2Fp32Rdna3 : nonvac_of% OpLean.High.Suite.rmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm
  s05_rmsVarNorm128Wg4Fp32Rdna3 : nonvac_of% OpLean.High.Suite.rmsVarNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm
  s06_layerNormCore64Wg2Fp32Rdna3 : nonvac_of% OpLean.High.Suite.layerNormCore64Wg2Fp32Rdna3_emitted_inflight_refines_hbm
  s07_residualRmsVarNorm64Wg2Fp32Rdna3 : nonvac_of% OpLean.High.Suite.residualRmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm
  s08_l2EnergyNorm256Wg8Fp32Rdna3 : nonvac_of% OpLean.High.Suite.l2EnergyNorm256Wg8Fp32Rdna3_emitted_inflight_refines_hbm
  s09_wg2WaveAddU32Rdna3 : nonvac_of% OpLean.High.Suite.wg2WaveAddU32Rdna3_emitted_inflight_refines_hbm
  s10_wg4WaveBiasReluFp32Rdna3 : nonvac_of% OpLean.High.Suite.wg4WaveBiasReluFp32Rdna3_emitted_inflight_refines_hbm
  s11_wg8WaveAxpyFp32Rdna3 : nonvac_of% OpLean.High.Suite.wg8WaveAxpyFp32Rdna3_emitted_inflight_refines_hbm
  s12_wg2WaveSumReduceU32Rdna3 : nonvac_of% OpLean.High.Suite.wg2WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm
  s13_wg4WaveDotReduceU32Rdna3 : nonvac_of% OpLean.High.Suite.wg4WaveDotReduceU32Rdna3_emitted_inflight_refines_hbm
  s14_wg4WaveCondReduceU32Rdna3 : nonvac_of% OpLean.High.Suite.wg4WaveCondReduceU32Rdna3_emitted_inflight_refines_hbm
  s15_wg8WaveSumReduceU32Rdna3 : nonvac_of% OpLean.High.Suite.wg8WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm
  s16_wg8WaveCondDotOrSumFp32Rdna3 : nonvac_of% OpLean.High.Suite.wg8WaveCondDotOrSumFp32Rdna3_emitted_inflight_refines_hbm
  lw01_allReduceRdna3 : nonvac_of% allReduceRdna3_emitted_inflight_refines_hbm
  lw02_swizzledTransposeRdna3 : nonvac_of% swizzledTransposeRdna3_emitted_inflight_refines_hbm
  lw03_wmmaGemmRdna3 : nonvac_of% wmmaGemmRdna3_emitted_inflight_refines_hbm
  lw04_tiledWmmaGemmRdna3 : nonvac_of% tiledWmmaGemmRdna3_emitted_inflight_refines_hbm
  lm01_fusedFmaReduceRdna3 : nonvac_of% fusedFmaReduceRdna3_emitted_inflight_refines_hbm
  lm02_swizzledTranspose64Rdna3 : nonvac_of% swizzledTranspose64Rdna3_emitted_inflight_refines_hbm
  lm03_industrialWmmaGemmRdna3 : nonvac_of% industrialWmmaGemmRdna3_emitted_inflight_refines_hbm
  llm01_packBf16 : nonvac_of% OpLean.Llm.packBf16_emitted_inflight_functional
  llm01_packBf16_spec : nonvac_of% OpLean.Llm.packBf16_emitted_inflight_spec
  llm02_swiglu : nonvac_of% OpLean.Llm.swiglu_emitted_inflight_functional
  llm03_rope : nonvac_of% OpLean.Llm.rope_emitted_inflight_functional
  llm04_resRmsNormC2 : nonvac_of% OpLean.Llm.resRmsNormC2_emitted_inflight_functional
  llm05_resRmsNormC10 : nonvac_of% OpLean.Llm.resRmsNormC10_emitted_inflight_functional
  llm06_causalSoftmaxC2 : nonvac_of% OpLean.Llm.causalSoftmaxC2_emitted_inflight_functional
  llm07_causalSoftmaxC4 : nonvac_of% OpLean.Llm.causalSoftmaxC4_emitted_inflight_functional
  llm08_causalSoftmaxC8 : nonvac_of% OpLean.Llm.causalSoftmaxC8_emitted_inflight_functional

/-- **Master non-vacuity theorem for the 58-kernel `gfx1100` `vk.emitted` in-flight catalogue.** -/
theorem oplean_gfx1100_emitted_inflight_nonvacuous : Gfx1100EmittedInflightNonVacuity where
  h01_gemm128Ablation2x4Hoisted1Deep := @gemm128Ablation2x4Hoisted1Deep_emitted_inflight_nonvacuous
  h02_multiWaveWmmaGemm128FastRdna3 := @multiWaveWmmaGemm128FastRdna3_emitted_inflight_nonvacuous
  h03_multiWaveWmmaGemm128ReluRdna3 := @multiWaveWmmaGemm128ReluRdna3_emitted_inflight_nonvacuous
  h04_multiWaveWmmaGemm128ScaleRdna3 := @multiWaveWmmaGemm128ScaleRdna3_emitted_inflight_nonvacuous
  h05_multiWaveWmmaGemm128BiasAddRdna3 := @multiWaveWmmaGemm128BiasAddRdna3_emitted_inflight_nonvacuous
  h06_multiWaveWmmaGemm128ScaleReluRdna3 := @multiWaveWmmaGemm128ScaleReluRdna3_emitted_inflight_nonvacuous
  h07_multiWaveWmmaGemm128AffineRdna3 := @multiWaveWmmaGemm128AffineRdna3_emitted_inflight_nonvacuous
  h08_multiWaveWmmaGemm128AffineReluRdna3 := @multiWaveWmmaGemm128AffineReluRdna3_emitted_inflight_nonvacuous
  h09_multiWaveWmmaGemm128Exp2Rdna3 := @multiWaveWmmaGemm128Exp2Rdna3_emitted_inflight_nonvacuous
  h10_multiWaveWmmaGemm128SquareRdna3 := @multiWaveWmmaGemm128SquareRdna3_emitted_inflight_nonvacuous
  h11_multiWaveWmmaGemm128ClampLowRdna3 := @multiWaveWmmaGemm128ClampLowRdna3_emitted_inflight_nonvacuous
  mu01_multiWaveWmmaGemm64Rdna3 := @multiWaveWmmaGemm64Rdna3_emitted_inflight_nonvacuous
  mu02_multiWaveWmmaGemm128Rdna3 := @multiWaveWmmaGemm128Rdna3_emitted_inflight_nonvacuous
  mu03_gemm128Ablation2x4Unhoisted := @gemm128Ablation2x4Unhoisted_emitted_inflight_nonvacuous
  fa01_flashAttn2Rdna3 := @flashAttn2Rdna3_emitted_inflight_nonvacuous
  w01_doubleBufWmmaGemmRdna3 := @doubleBufWmmaGemmRdna3_emitted_inflight_nonvacuous
  w02_predicatedTailReduceRdna3 := @predicatedTailReduceRdna3_emitted_inflight_nonvacuous
  w03_dualPathReduceRdna3 := @dualPathReduceRdna3_emitted_inflight_nonvacuous
  w04_expSumNorm32Fp32Rdna3 := @expSumNorm32Fp32Rdna3_emitted_inflight_nonvacuous
  w05_tailVecAddU32Rdna3 := @tailVecAddU32Rdna3_emitted_inflight_nonvacuous
  w06_tailFmaAxpyFp32Rdna3 := @tailFmaAxpyFp32Rdna3_emitted_inflight_nonvacuous
  w07_tailBiasReluFp32Rdna3 := @tailBiasReluFp32Rdna3_emitted_inflight_nonvacuous
  w08_tailDotReduceU32Rdna3 := @tailDotReduceU32Rdna3_emitted_inflight_nonvacuous
  w09_condAddOrMulU32Rdna3 := @condAddOrMulU32Rdna3_emitted_inflight_nonvacuous
  w10_condFaddOrFsubFp32Rdna3 := @condFaddOrFsubFp32Rdna3_emitted_inflight_nonvacuous
  w11_condFmaOrFmulFp32Rdna3 := @condFmaOrFmulFp32Rdna3_emitted_inflight_nonvacuous
  w12_condReluOrPassFp32Rdna3 := @condReluOrPassFp32Rdna3_emitted_inflight_nonvacuous
  s01_multiWaveFmaReduceRdna3 := @OpLean.High.Examples.multiWaveFmaReduceRdna3_emitted_inflight_nonvacuous
  s02_expSumNorm64Wg2Fp32Rdna3 := @OpLean.High.Suite.expSumNorm64Wg2Fp32Rdna3_emitted_inflight_nonvacuous
  s03_expSumNorm128Wg4Fp32Rdna3 := @OpLean.High.Suite.expSumNorm128Wg4Fp32Rdna3_emitted_inflight_nonvacuous
  s04_rmsVarNorm64Wg2Fp32Rdna3 := @OpLean.High.Suite.rmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_nonvacuous
  s05_rmsVarNorm128Wg4Fp32Rdna3 := @OpLean.High.Suite.rmsVarNorm128Wg4Fp32Rdna3_emitted_inflight_nonvacuous
  s06_layerNormCore64Wg2Fp32Rdna3 := @OpLean.High.Suite.layerNormCore64Wg2Fp32Rdna3_emitted_inflight_nonvacuous
  s07_residualRmsVarNorm64Wg2Fp32Rdna3 := @OpLean.High.Suite.residualRmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_nonvacuous
  s08_l2EnergyNorm256Wg8Fp32Rdna3 := @OpLean.High.Suite.l2EnergyNorm256Wg8Fp32Rdna3_emitted_inflight_nonvacuous
  s09_wg2WaveAddU32Rdna3 := @OpLean.High.Suite.wg2WaveAddU32Rdna3_emitted_inflight_nonvacuous
  s10_wg4WaveBiasReluFp32Rdna3 := @OpLean.High.Suite.wg4WaveBiasReluFp32Rdna3_emitted_inflight_nonvacuous
  s11_wg8WaveAxpyFp32Rdna3 := @OpLean.High.Suite.wg8WaveAxpyFp32Rdna3_emitted_inflight_nonvacuous
  s12_wg2WaveSumReduceU32Rdna3 := @OpLean.High.Suite.wg2WaveSumReduceU32Rdna3_emitted_inflight_nonvacuous
  s13_wg4WaveDotReduceU32Rdna3 := @OpLean.High.Suite.wg4WaveDotReduceU32Rdna3_emitted_inflight_nonvacuous
  s14_wg4WaveCondReduceU32Rdna3 := @OpLean.High.Suite.wg4WaveCondReduceU32Rdna3_emitted_inflight_nonvacuous
  s15_wg8WaveSumReduceU32Rdna3 := @OpLean.High.Suite.wg8WaveSumReduceU32Rdna3_emitted_inflight_nonvacuous
  s16_wg8WaveCondDotOrSumFp32Rdna3 := @OpLean.High.Suite.wg8WaveCondDotOrSumFp32Rdna3_emitted_inflight_nonvacuous
  lw01_allReduceRdna3 := @allReduceRdna3_emitted_inflight_nonvacuous
  lw02_swizzledTransposeRdna3 := @swizzledTransposeRdna3_emitted_inflight_nonvacuous
  lw03_wmmaGemmRdna3 := @wmmaGemmRdna3_emitted_inflight_nonvacuous
  lw04_tiledWmmaGemmRdna3 := @tiledWmmaGemmRdna3_emitted_inflight_nonvacuous
  lm01_fusedFmaReduceRdna3 := @fusedFmaReduceRdna3_emitted_inflight_nonvacuous
  lm02_swizzledTranspose64Rdna3 := @swizzledTranspose64Rdna3_emitted_inflight_nonvacuous
  lm03_industrialWmmaGemmRdna3 := @industrialWmmaGemmRdna3_emitted_inflight_nonvacuous
  llm01_packBf16 := @OpLean.Llm.packBf16_emitted_inflight_nonvacuous
  llm01_packBf16_spec := @OpLean.Llm.packBf16_emitted_inflight_spec_nonvacuous
  llm02_swiglu := @OpLean.Llm.swiglu_emitted_inflight_nonvacuous
  llm03_rope := @OpLean.Llm.rope_emitted_inflight_nonvacuous
  llm04_resRmsNormC2 := @OpLean.Llm.resRmsNormC2_emitted_inflight_nonvacuous
  llm05_resRmsNormC10 := @OpLean.Llm.resRmsNormC10_emitted_inflight_nonvacuous
  llm06_causalSoftmaxC2 := @OpLean.Llm.causalSoftmaxC2_emitted_inflight_nonvacuous
  llm07_causalSoftmaxC4 := @OpLean.Llm.causalSoftmaxC4_emitted_inflight_nonvacuous
  llm08_causalSoftmaxC8 := @OpLean.Llm.causalSoftmaxC8_emitted_inflight_nonvacuous

/-- **Soundness + non-vacuity of the 58-kernel `gfx1100` `vk.emitted` in-flight catalogue.** -/
theorem oplean_gfx1100_emitted_inflight_sound_and_nonvacuous :
    Gfx1100EmittedInflightSuite ∧ Gfx1100EmittedInflightNonVacuity :=
  ⟨oplean_gfx1100_emitted_inflight_sound, oplean_gfx1100_emitted_inflight_nonvacuous⟩

end OpLean.High
