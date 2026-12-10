/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.Language.Unified
public import OpLean.High.InflightAll

/-!
# The catalogue as `KernelAst` values (`OpLean.Examples.Language.UnifiedCatalog`)

47 of the 58 verified `gfx1100` catalogue binaries are `KernelAst` values *verbatim* (the
`VerifiedKernel` of the catalogue entry is literally `KernelAst.compile` of the AST) and pass the
decidable gates, so the single proved-once theorem `KernelAst.compile_sound` gives each of them
the full end-to-end statement (source semantics on every in-flight run from every
`AbiLaunchAgree` launch state, run existence, deadlock freedom, ELF certificate):

* `gemm1Deep` (2): the 1-deep hoisted / unhoisted `128×128` GEMM ablations;
* `gemmFast` (10): the plain fused GEMM and every fused-epilogue `128×128×32` GEMM (relu, scale, bias, scale+relu, affine,
  affine+relu, exp2, square, clamp-low);
* `tileWave` (11): every single-wave scalar Class W kernel (predicated tails, conditionals,
  reductions);
* `tileWg`   (16): every multi-wave Class S kernel (norms, butterfly reductions, conditionals);
* `lane`      (8): every LLM kernel (pack, SwiGLU, RoPE, residual RMSNorm C2/C10, causal softmax
  C2/C4/C8).

Not covered (11): the unhoisted 4/8-wave
GEMMs, FlashAttention-2, the single-wave double-buffered WMMA GEMM, and the 7 low-level
`roof_kernel` kernels (see DESIGN §8).

`unifiedCatalog_covered` checks every entry against `gfx1100VerifiedCatalog` (slug, wave count,
binary) and `unifiedCatalog_sound` is the resulting end-to-end theorem for all 47 binaries.
-/

@[expose] public section

namespace OpLean.Examples.Language

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Auto OpLean.High.Suite OpLean.High.Examples
open OpLean.Compiler.Language OpLean.Llm OpLean.High.CrossCertsU

set_option linter.concreteInstances false

variable [OpLean.Lang.HwFp]


/-- `defUseOk` of a catalogue binary, from the catalogue audit. -/
theorem catalog_defUseOk {i : Nat} {s : String} {n : Nat} {vk : VerifiedKernel}
    (h : gfx1100VerifiedCatalog[i]? = some (s, n, vk)) : vk.defUseOk = true :=
  gfx1100VerifiedCatalog_all_defUseOk _ (List.mem_iff_getElem?.mpr ⟨i, h⟩)

theorem catalog_len : gfx1100VerifiedCatalog.length = 58 := gfx1100VerifiedCatalog_length


-- ===========================================================================
-- gemm1Deep
-- ===========================================================================

set_option maxRecDepth 100000 in
theorem gemm128Ablation2x4Hoisted1Deep_unified_gates :
    (KernelAst.gemm1Deep "gemm128_ablation_2x4_hoisted_1deep"
      gemm128Ablation2x4Hoisted1DeepHK.hoistMatrixAddrs).Gates
      gemm128Ablation2x4Hoisted1DeepVerified :=
  ⟨Or.inl gemm128Ablation2x4Hoisted1Deep_inflightCheck, catalog_defUseOk (i := 0) rfl⟩

set_option maxRecDepth 100000 in
theorem gemm128Ablation2x4Unhoisted_unified_gates :
    (KernelAst.gemm1Deep "gemm128_ablation_2x4_unhoisted" none).Gates
      gemm128Ablation2x4UnhoistedVerified :=
  ⟨Or.inr ⟨gemm128Ablation2x4Unhoisted_cfgAsyncCheckG, gemm128Ablation2x4Unhoisted_progInflightWf,
    gemm128Ablation2x4Unhoisted_wgpTailCheck, gemm128Ablation2x4Unhoisted_crossCheck⟩, catalog_defUseOk (i := 13) rfl⟩


-- ===========================================================================
-- gemmFast
-- ===========================================================================

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128FastRdna3_unified_gates :
    (KernelAst.gemmFast "multi_wave_wmma_gemm128_fast_rdna3" "mw128_fast_wmma_gemm_grid" [] none).Gates
      multiWaveWmmaGemm128FastRdna3Verified :=
  ⟨rfl, multiWaveWmmaGemm128FastRdna3_inflightCheck, catalog_defUseOk (i := 1) rfl⟩

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128ReluRdna3_unified_gates :
    (KernelAst.gemmFast "multi_wave_wmma_gemm128_relu_rdna3" "mw128_relu_wmma_gemm_grid" [] (some mw128ReluEpilogue)).Gates
      multiWaveWmmaGemm128ReluRdna3Verified :=
  ⟨by decide +kernel, multiWaveWmmaGemm128ReluRdna3_inflightCheck, catalog_defUseOk (i := 2) rfl⟩

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128ScaleRdna3_unified_gates :
    (KernelAst.gemmFast "multi_wave_wmma_gemm128_scale_rdna3" "mw128_scale_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleEpilogue)).Gates
      multiWaveWmmaGemm128ScaleRdna3Verified :=
  ⟨by decide +kernel, multiWaveWmmaGemm128ScaleRdna3_inflightCheck, catalog_defUseOk (i := 3) rfl⟩

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128BiasAddRdna3_unified_gates :
    (KernelAst.gemmFast "multi_wave_wmma_gemm128_bias_add_rdna3" "mw128_bias_add_wmma_gemm_grid" ["BETA"] (some mw128BiasAddEpilogue)).Gates
      multiWaveWmmaGemm128BiasAddRdna3Verified :=
  ⟨by decide +kernel, multiWaveWmmaGemm128BiasAddRdna3_inflightCheck, catalog_defUseOk (i := 4) rfl⟩

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128ScaleReluRdna3_unified_gates :
    (KernelAst.gemmFast "multi_wave_wmma_gemm128_scale_relu_rdna3" "mw128_scale_relu_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleReluEpilogue)).Gates
      multiWaveWmmaGemm128ScaleReluRdna3Verified :=
  ⟨by decide +kernel, multiWaveWmmaGemm128ScaleReluRdna3_inflightCheck, catalog_defUseOk (i := 5) rfl⟩

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128AffineRdna3_unified_gates :
    (KernelAst.gemmFast "multi_wave_wmma_gemm128_affine_rdna3" "mw128_affine_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineEpilogue)).Gates
      multiWaveWmmaGemm128AffineRdna3Verified :=
  ⟨by decide +kernel, multiWaveWmmaGemm128AffineRdna3_inflightCheck, catalog_defUseOk (i := 6) rfl⟩

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128AffineReluRdna3_unified_gates :
    (KernelAst.gemmFast "multi_wave_wmma_gemm128_affine_relu_rdna3" "mw128_affine_relu_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineReluEpilogue)).Gates
      multiWaveWmmaGemm128AffineReluRdna3Verified :=
  ⟨by decide +kernel, multiWaveWmmaGemm128AffineReluRdna3_inflightCheck, catalog_defUseOk (i := 7) rfl⟩

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128Exp2Rdna3_unified_gates :
    (KernelAst.gemmFast "multi_wave_wmma_gemm128_exp2_rdna3" "mw128_exp2_wmma_gemm_grid" [] (some mw128Exp2Epilogue)).Gates
      multiWaveWmmaGemm128Exp2Rdna3Verified :=
  ⟨by decide +kernel, multiWaveWmmaGemm128Exp2Rdna3_inflightCheck, catalog_defUseOk (i := 8) rfl⟩

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128SquareRdna3_unified_gates :
    (KernelAst.gemmFast "multi_wave_wmma_gemm128_square_rdna3" "mw128_square_wmma_gemm_grid" [] (some mw128SquareEpilogue)).Gates
      multiWaveWmmaGemm128SquareRdna3Verified :=
  ⟨by decide +kernel, multiWaveWmmaGemm128SquareRdna3_inflightCheck, catalog_defUseOk (i := 9) rfl⟩

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128ClampLowRdna3_unified_gates :
    (KernelAst.gemmFast "multi_wave_wmma_gemm128_clamp_low_rdna3" "mw128_clamp_low_wmma_gemm_grid" ["LO"] (some mw128ClampLowEpilogue)).Gates
      multiWaveWmmaGemm128ClampLowRdna3Verified :=
  ⟨by decide +kernel, multiWaveWmmaGemm128ClampLowRdna3_inflightCheck, catalog_defUseOk (i := 10) rfl⟩


-- ===========================================================================
-- tileWave
-- ===========================================================================

set_option maxRecDepth 100000 in
theorem predicatedTailReduceRdna3_unified_gates :
    (KernelAst.tileWave predicatedTailReduceRdna3HK).Gates predicatedTailReduceRdna3Verified :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, predicatedTailReduceRdna3_gInflightCheck, catalog_defUseOk (i := 16) rfl⟩

set_option maxRecDepth 100000 in
theorem dualPathReduceRdna3_unified_gates :
    (KernelAst.tileWave dualPathReduceRdna3HK).Gates dualPathReduceRdna3Verified :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, dualPathReduceRdna3_gInflightCheck, catalog_defUseOk (i := 17) rfl⟩

set_option maxRecDepth 100000 in
theorem expSumNorm32Fp32Rdna3_unified_gates :
    (KernelAst.tileWave expSumNorm32Fp32Rdna3HK).Gates expSumNorm32Fp32Rdna3Verified :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, expSumNorm32Fp32Rdna3_gInflightCheck, catalog_defUseOk (i := 18) rfl⟩

set_option maxRecDepth 100000 in
theorem tailVecAddU32Rdna3_unified_gates :
    (KernelAst.tileWave tailVecAddU32Rdna3HK).Gates tailVecAddU32Rdna3Verified :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, tailVecAddU32Rdna3_gInflightCheck, catalog_defUseOk (i := 19) rfl⟩

set_option maxRecDepth 100000 in
theorem tailFmaAxpyFp32Rdna3_unified_gates :
    (KernelAst.tileWave tailFmaAxpyFp32Rdna3HK).Gates tailFmaAxpyFp32Rdna3Verified :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, tailFmaAxpyFp32Rdna3_gInflightCheck, catalog_defUseOk (i := 20) rfl⟩

set_option maxRecDepth 100000 in
theorem tailBiasReluFp32Rdna3_unified_gates :
    (KernelAst.tileWave tailBiasReluFp32Rdna3HK).Gates tailBiasReluFp32Rdna3Verified :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, tailBiasReluFp32Rdna3_gInflightCheck, catalog_defUseOk (i := 21) rfl⟩

set_option maxRecDepth 100000 in
theorem tailDotReduceU32Rdna3_unified_gates :
    (KernelAst.tileWave tailDotReduceU32Rdna3HK).Gates tailDotReduceU32Rdna3Verified :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, tailDotReduceU32Rdna3_gInflightCheck, catalog_defUseOk (i := 22) rfl⟩

set_option maxRecDepth 100000 in
theorem condAddOrMulU32Rdna3_unified_gates :
    (KernelAst.tileWave condAddOrMulU32Rdna3HK).Gates condAddOrMulU32Rdna3Verified :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, condAddOrMulU32Rdna3_gInflightCheck, catalog_defUseOk (i := 23) rfl⟩

set_option maxRecDepth 100000 in
theorem condFaddOrFsubFp32Rdna3_unified_gates :
    (KernelAst.tileWave condFaddOrFsubFp32Rdna3HK).Gates condFaddOrFsubFp32Rdna3Verified :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, condFaddOrFsubFp32Rdna3_gInflightCheck, catalog_defUseOk (i := 24) rfl⟩

set_option maxRecDepth 100000 in
theorem condFmaOrFmulFp32Rdna3_unified_gates :
    (KernelAst.tileWave condFmaOrFmulFp32Rdna3HK).Gates condFmaOrFmulFp32Rdna3Verified :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, condFmaOrFmulFp32Rdna3_gInflightCheck, catalog_defUseOk (i := 25) rfl⟩

set_option maxRecDepth 100000 in
theorem condReluOrPassFp32Rdna3_unified_gates :
    (KernelAst.tileWave condReluOrPassFp32Rdna3HK).Gates condReluOrPassFp32Rdna3Verified :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, condReluOrPassFp32Rdna3_gInflightCheck, catalog_defUseOk (i := 26) rfl⟩


-- ===========================================================================
-- tileWg
-- ===========================================================================

set_option maxRecDepth 100000 in
theorem multiWaveFmaReduceRdna3_unified_gates :
    (KernelAst.tileWg multiWaveFmaReduceRdna3HK 4).Gates multiWaveFmaReduceRdna3Verified :=
  ⟨by decide +kernel, multiWaveFmaReduceRdna3_gInflightCheck, by decide +kernel, catalog_defUseOk (i := 27) rfl⟩

set_option maxRecDepth 100000 in
theorem expSumNorm64Wg2Fp32Rdna3_unified_gates :
    (KernelAst.tileWg expSumNorm64Wg2Fp32Rdna3HK 2).Gates expSumNorm64Wg2Fp32Rdna3Verified :=
  ⟨by decide +kernel, expSumNorm64Wg2Fp32Rdna3_gInflightCheck, by decide +kernel, catalog_defUseOk (i := 28) rfl⟩

set_option maxRecDepth 100000 in
theorem expSumNorm128Wg4Fp32Rdna3_unified_gates :
    (KernelAst.tileWg expSumNorm128Wg4Fp32Rdna3HK 4).Gates expSumNorm128Wg4Fp32Rdna3Verified :=
  ⟨by decide +kernel, expSumNorm128Wg4Fp32Rdna3_gInflightCheck, by decide +kernel, catalog_defUseOk (i := 29) rfl⟩

set_option maxRecDepth 100000 in
theorem rmsVarNorm64Wg2Fp32Rdna3_unified_gates :
    (KernelAst.tileWg rmsVarNorm64Wg2Fp32Rdna3HK 2).Gates rmsVarNorm64Wg2Fp32Rdna3Verified :=
  ⟨by decide +kernel, rmsVarNorm64Wg2Fp32Rdna3_gInflightCheck, by decide +kernel, catalog_defUseOk (i := 30) rfl⟩

set_option maxRecDepth 100000 in
theorem rmsVarNorm128Wg4Fp32Rdna3_unified_gates :
    (KernelAst.tileWg rmsVarNorm128Wg4Fp32Rdna3HK 4).Gates rmsVarNorm128Wg4Fp32Rdna3Verified :=
  ⟨by decide +kernel, rmsVarNorm128Wg4Fp32Rdna3_gInflightCheck, by decide +kernel, catalog_defUseOk (i := 31) rfl⟩

set_option maxRecDepth 100000 in
theorem layerNormCore64Wg2Fp32Rdna3_unified_gates :
    (KernelAst.tileWg layerNormCore64Wg2Fp32Rdna3HK 2).Gates layerNormCore64Wg2Fp32Rdna3Verified :=
  ⟨by decide +kernel, layerNormCore64Wg2Fp32Rdna3_gInflightCheck, by decide +kernel, catalog_defUseOk (i := 32) rfl⟩

set_option maxRecDepth 100000 in
theorem residualRmsVarNorm64Wg2Fp32Rdna3_unified_gates :
    (KernelAst.tileWg residualRmsVarNorm64Wg2Fp32Rdna3HK 2).Gates residualRmsVarNorm64Wg2Fp32Rdna3Verified :=
  ⟨by decide +kernel, residualRmsVarNorm64Wg2Fp32Rdna3_gInflightCheck, by decide +kernel, catalog_defUseOk (i := 33) rfl⟩

set_option maxRecDepth 100000 in
theorem l2EnergyNorm256Wg8Fp32Rdna3_unified_gates :
    (KernelAst.tileWg l2EnergyNorm256Wg8Fp32Rdna3HK 8).Gates l2EnergyNorm256Wg8Fp32Rdna3Verified :=
  ⟨by decide +kernel, l2EnergyNorm256Wg8Fp32Rdna3_gInflightCheck, by decide +kernel, catalog_defUseOk (i := 34) rfl⟩

set_option maxRecDepth 100000 in
theorem wg2WaveAddU32Rdna3_unified_gates :
    (KernelAst.tileWg wg2WaveAddU32Rdna3HK 2).Gates wg2WaveAddU32Rdna3Verified :=
  ⟨by decide +kernel, wg2WaveAddU32Rdna3_gInflightCheck, by decide +kernel, catalog_defUseOk (i := 35) rfl⟩

set_option maxRecDepth 100000 in
theorem wg4WaveBiasReluFp32Rdna3_unified_gates :
    (KernelAst.tileWg wg4WaveBiasReluFp32Rdna3HK 4).Gates wg4WaveBiasReluFp32Rdna3Verified :=
  ⟨by decide +kernel, wg4WaveBiasReluFp32Rdna3_gInflightCheck, by decide +kernel, catalog_defUseOk (i := 36) rfl⟩

set_option maxRecDepth 100000 in
theorem wg8WaveAxpyFp32Rdna3_unified_gates :
    (KernelAst.tileWg wg8WaveAxpyFp32Rdna3HK 8).Gates wg8WaveAxpyFp32Rdna3Verified :=
  ⟨by decide +kernel, wg8WaveAxpyFp32Rdna3_gInflightCheck, by decide +kernel, catalog_defUseOk (i := 37) rfl⟩

set_option maxRecDepth 100000 in
theorem wg2WaveSumReduceU32Rdna3_unified_gates :
    (KernelAst.tileWg wg2WaveSumReduceU32Rdna3HK 2).Gates wg2WaveSumReduceU32Rdna3Verified :=
  ⟨by decide +kernel, wg2WaveSumReduceU32Rdna3_gInflightCheck, by decide +kernel, catalog_defUseOk (i := 38) rfl⟩

set_option maxRecDepth 100000 in
theorem wg4WaveDotReduceU32Rdna3_unified_gates :
    (KernelAst.tileWg wg4WaveDotReduceU32Rdna3HK 4).Gates wg4WaveDotReduceU32Rdna3Verified :=
  ⟨by decide +kernel, wg4WaveDotReduceU32Rdna3_gInflightCheck, by decide +kernel, catalog_defUseOk (i := 39) rfl⟩

set_option maxRecDepth 100000 in
theorem wg4WaveCondReduceU32Rdna3_unified_gates :
    (KernelAst.tileWg wg4WaveCondReduceU32Rdna3HK 4).Gates wg4WaveCondReduceU32Rdna3Verified :=
  ⟨by decide +kernel, wg4WaveCondReduceU32Rdna3_gInflightCheck, by decide +kernel, catalog_defUseOk (i := 40) rfl⟩

set_option maxRecDepth 100000 in
theorem wg8WaveSumReduceU32Rdna3_unified_gates :
    (KernelAst.tileWg wg8WaveSumReduceU32Rdna3HK 8).Gates wg8WaveSumReduceU32Rdna3Verified :=
  ⟨by decide +kernel, wg8WaveSumReduceU32Rdna3_gInflightCheck, by decide +kernel, catalog_defUseOk (i := 41) rfl⟩

set_option maxRecDepth 100000 in
theorem wg8WaveCondDotOrSumFp32Rdna3_unified_gates :
    (KernelAst.tileWg wg8WaveCondDotOrSumFp32Rdna3HK 8).Gates wg8WaveCondDotOrSumFp32Rdna3Verified :=
  ⟨by decide +kernel, wg8WaveCondDotOrSumFp32Rdna3_gInflightCheck, by decide +kernel, catalog_defUseOk (i := 42) rfl⟩


-- ===========================================================================
-- lane
-- ===========================================================================

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
theorem packBf16_unified_gates :
    (KernelAst.lane ⟨packBf16LK.name, packBf16LK.tensors, packBf16LK.u32Params, packBf16Stmt⟩).Gates packBf16Verified :=
  ⟨by decide +kernel, packBf16_gInflightCheck, catalog_defUseOk (i := 50) rfl⟩

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
theorem swiglu_unified_gates :
    (KernelAst.lane ⟨swigluLK.name, swigluLK.tensors, swigluLK.u32Params, swigluStmt⟩).Gates swigluVerified :=
  ⟨by decide +kernel, swiglu_gInflightCheck, catalog_defUseOk (i := 51) rfl⟩

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
theorem rope_unified_gates :
    (KernelAst.lane ⟨ropeLK.name, ropeLK.tensors, ropeLK.u32Params, ropeStmt⟩).Gates ropeVerified :=
  ⟨by decide +kernel, rope_gInflightCheck, catalog_defUseOk (i := 52) rfl⟩

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
theorem resRmsNormC2_unified_gates :
    (KernelAst.lane ⟨(resRmsNormLK 2).name, (resRmsNormLK 2).tensors, (resRmsNormLK 2).u32Params, (resRmsNormStmt 2)⟩).Gates resRmsNormC2Verified :=
  ⟨by decide +kernel, resRmsNormC2_gInflightCheck, catalog_defUseOk (i := 53) rfl⟩

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
theorem resRmsNormC10_unified_gates :
    (KernelAst.lane ⟨(resRmsNormLK 10).name, (resRmsNormLK 10).tensors, (resRmsNormLK 10).u32Params, (resRmsNormStmt 10)⟩).Gates resRmsNormC10Verified :=
  ⟨by decide +kernel, resRmsNormC10_gInflightCheck, catalog_defUseOk (i := 54) rfl⟩

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
theorem causalSoftmaxC2_unified_gates :
    (KernelAst.lane ⟨(causalSoftmaxLK 2).name, (causalSoftmaxLK 2).tensors, (causalSoftmaxLK 2).u32Params, (causalSoftmaxStmt 2)⟩).Gates causalSoftmaxC2Verified :=
  ⟨by decide +kernel, causalSoftmaxC2_gInflightCheck, catalog_defUseOk (i := 55) rfl⟩

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
theorem causalSoftmaxC4_unified_gates :
    (KernelAst.lane ⟨(causalSoftmaxLK 4).name, (causalSoftmaxLK 4).tensors, (causalSoftmaxLK 4).u32Params, (causalSoftmaxStmt 4)⟩).Gates causalSoftmaxC4Verified :=
  ⟨by decide +kernel, causalSoftmaxC4_gInflightCheck, catalog_defUseOk (i := 56) rfl⟩

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
theorem causalSoftmaxC8_unified_gates :
    (KernelAst.lane ⟨(causalSoftmaxLK 8).name, (causalSoftmaxLK 8).tensors, (causalSoftmaxLK 8).u32Params, (causalSoftmaxStmt 8)⟩).Gates causalSoftmaxC8Verified :=
  ⟨by decide +kernel, causalSoftmaxC8_gInflightCheck, catalog_defUseOk (i := 57) rfl⟩


-- ===========================================================================
-- Catalogue membership of each entry
-- ===========================================================================

theorem gemm128Ablation2x4Hoisted1Deep_catalog_entry :
    gfx1100VerifiedCatalog[0]? = some ("gemm128_ablation_2x4_hoisted_1deep", 8, gemm128Ablation2x4Hoisted1DeepVerified) := rfl

set_option maxRecDepth 100000 in
theorem gemm128Ablation2x4Hoisted1Deep_unified_compile :
    gemm128Ablation2x4Hoisted1DeepVerified.kernel = KernelAst.compile (.gemm1Deep "gemm128_ablation_2x4_hoisted_1deep" gemm128Ablation2x4Hoisted1DeepHK.hoistMatrixAddrs) := rfl

theorem gemm128Ablation2x4Unhoisted_catalog_entry :
    gfx1100VerifiedCatalog[13]? = some ("gemm128_ablation_2x4_unhoisted", 8, gemm128Ablation2x4UnhoistedVerified) := rfl

set_option maxRecDepth 100000 in
theorem gemm128Ablation2x4Unhoisted_unified_compile :
    gemm128Ablation2x4UnhoistedVerified.kernel = KernelAst.compile (.gemm1Deep "gemm128_ablation_2x4_unhoisted" none) := rfl

theorem multiWaveWmmaGemm128FastRdna3_catalog_entry :
    gfx1100VerifiedCatalog[1]? = some ("multi_wave_wmma_gemm128_fast_rdna3", 8, multiWaveWmmaGemm128FastRdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128FastRdna3_unified_compile :
    multiWaveWmmaGemm128FastRdna3Verified.kernel = KernelAst.compile (.gemmFast "multi_wave_wmma_gemm128_fast_rdna3" "mw128_fast_wmma_gemm_grid" [] none) := rfl

theorem multiWaveWmmaGemm128ReluRdna3_catalog_entry :
    gfx1100VerifiedCatalog[2]? = some ("multi_wave_wmma_gemm128_relu_rdna3", 8, multiWaveWmmaGemm128ReluRdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128ReluRdna3_unified_compile :
    multiWaveWmmaGemm128ReluRdna3Verified.kernel = KernelAst.compile (.gemmFast "multi_wave_wmma_gemm128_relu_rdna3" "mw128_relu_wmma_gemm_grid" [] (some mw128ReluEpilogue)) := rfl

theorem multiWaveWmmaGemm128ScaleRdna3_catalog_entry :
    gfx1100VerifiedCatalog[3]? = some ("multi_wave_wmma_gemm128_scale_rdna3", 8, multiWaveWmmaGemm128ScaleRdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128ScaleRdna3_unified_compile :
    multiWaveWmmaGemm128ScaleRdna3Verified.kernel = KernelAst.compile (.gemmFast "multi_wave_wmma_gemm128_scale_rdna3" "mw128_scale_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleEpilogue)) := rfl

theorem multiWaveWmmaGemm128BiasAddRdna3_catalog_entry :
    gfx1100VerifiedCatalog[4]? = some ("multi_wave_wmma_gemm128_bias_add_rdna3", 8, multiWaveWmmaGemm128BiasAddRdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128BiasAddRdna3_unified_compile :
    multiWaveWmmaGemm128BiasAddRdna3Verified.kernel = KernelAst.compile (.gemmFast "multi_wave_wmma_gemm128_bias_add_rdna3" "mw128_bias_add_wmma_gemm_grid" ["BETA"] (some mw128BiasAddEpilogue)) := rfl

theorem multiWaveWmmaGemm128ScaleReluRdna3_catalog_entry :
    gfx1100VerifiedCatalog[5]? = some ("multi_wave_wmma_gemm128_scale_relu_rdna3", 8, multiWaveWmmaGemm128ScaleReluRdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128ScaleReluRdna3_unified_compile :
    multiWaveWmmaGemm128ScaleReluRdna3Verified.kernel = KernelAst.compile (.gemmFast "multi_wave_wmma_gemm128_scale_relu_rdna3" "mw128_scale_relu_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleReluEpilogue)) := rfl

theorem multiWaveWmmaGemm128AffineRdna3_catalog_entry :
    gfx1100VerifiedCatalog[6]? = some ("multi_wave_wmma_gemm128_affine_rdna3", 8, multiWaveWmmaGemm128AffineRdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128AffineRdna3_unified_compile :
    multiWaveWmmaGemm128AffineRdna3Verified.kernel = KernelAst.compile (.gemmFast "multi_wave_wmma_gemm128_affine_rdna3" "mw128_affine_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineEpilogue)) := rfl

theorem multiWaveWmmaGemm128AffineReluRdna3_catalog_entry :
    gfx1100VerifiedCatalog[7]? = some ("multi_wave_wmma_gemm128_affine_relu_rdna3", 8, multiWaveWmmaGemm128AffineReluRdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128AffineReluRdna3_unified_compile :
    multiWaveWmmaGemm128AffineReluRdna3Verified.kernel = KernelAst.compile (.gemmFast "multi_wave_wmma_gemm128_affine_relu_rdna3" "mw128_affine_relu_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineReluEpilogue)) := rfl

theorem multiWaveWmmaGemm128Exp2Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[8]? = some ("multi_wave_wmma_gemm128_exp2_rdna3", 8, multiWaveWmmaGemm128Exp2Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128Exp2Rdna3_unified_compile :
    multiWaveWmmaGemm128Exp2Rdna3Verified.kernel = KernelAst.compile (.gemmFast "multi_wave_wmma_gemm128_exp2_rdna3" "mw128_exp2_wmma_gemm_grid" [] (some mw128Exp2Epilogue)) := rfl

theorem multiWaveWmmaGemm128SquareRdna3_catalog_entry :
    gfx1100VerifiedCatalog[9]? = some ("multi_wave_wmma_gemm128_square_rdna3", 8, multiWaveWmmaGemm128SquareRdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128SquareRdna3_unified_compile :
    multiWaveWmmaGemm128SquareRdna3Verified.kernel = KernelAst.compile (.gemmFast "multi_wave_wmma_gemm128_square_rdna3" "mw128_square_wmma_gemm_grid" [] (some mw128SquareEpilogue)) := rfl

theorem multiWaveWmmaGemm128ClampLowRdna3_catalog_entry :
    gfx1100VerifiedCatalog[10]? = some ("multi_wave_wmma_gemm128_clamp_low_rdna3", 8, multiWaveWmmaGemm128ClampLowRdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128ClampLowRdna3_unified_compile :
    multiWaveWmmaGemm128ClampLowRdna3Verified.kernel = KernelAst.compile (.gemmFast "multi_wave_wmma_gemm128_clamp_low_rdna3" "mw128_clamp_low_wmma_gemm_grid" ["LO"] (some mw128ClampLowEpilogue)) := rfl

theorem predicatedTailReduceRdna3_catalog_entry :
    gfx1100VerifiedCatalog[16]? = some ("predicated_tail_reduce_rdna3", 1, predicatedTailReduceRdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem predicatedTailReduceRdna3_unified_compile :
    predicatedTailReduceRdna3Verified.kernel = KernelAst.compile (.tileWave predicatedTailReduceRdna3HK) := rfl

theorem dualPathReduceRdna3_catalog_entry :
    gfx1100VerifiedCatalog[17]? = some ("dual_path_reduce_rdna3", 1, dualPathReduceRdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem dualPathReduceRdna3_unified_compile :
    dualPathReduceRdna3Verified.kernel = KernelAst.compile (.tileWave dualPathReduceRdna3HK) := rfl

theorem expSumNorm32Fp32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[18]? = some ("exp_sum_norm32_fp32_rdna3", 1, expSumNorm32Fp32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem expSumNorm32Fp32Rdna3_unified_compile :
    expSumNorm32Fp32Rdna3Verified.kernel = KernelAst.compile (.tileWave expSumNorm32Fp32Rdna3HK) := rfl

theorem tailVecAddU32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[19]? = some ("tail_vec_add_u32_rdna3", 1, tailVecAddU32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem tailVecAddU32Rdna3_unified_compile :
    tailVecAddU32Rdna3Verified.kernel = KernelAst.compile (.tileWave tailVecAddU32Rdna3HK) := rfl

theorem tailFmaAxpyFp32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[20]? = some ("tail_fma_axpy_fp32_rdna3", 1, tailFmaAxpyFp32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem tailFmaAxpyFp32Rdna3_unified_compile :
    tailFmaAxpyFp32Rdna3Verified.kernel = KernelAst.compile (.tileWave tailFmaAxpyFp32Rdna3HK) := rfl

theorem tailBiasReluFp32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[21]? = some ("tail_bias_relu_fp32_rdna3", 1, tailBiasReluFp32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem tailBiasReluFp32Rdna3_unified_compile :
    tailBiasReluFp32Rdna3Verified.kernel = KernelAst.compile (.tileWave tailBiasReluFp32Rdna3HK) := rfl

theorem tailDotReduceU32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[22]? = some ("tail_dot_reduce_u32_rdna3", 1, tailDotReduceU32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem tailDotReduceU32Rdna3_unified_compile :
    tailDotReduceU32Rdna3Verified.kernel = KernelAst.compile (.tileWave tailDotReduceU32Rdna3HK) := rfl

theorem condAddOrMulU32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[23]? = some ("cond_add_or_mul_u32_rdna3", 1, condAddOrMulU32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem condAddOrMulU32Rdna3_unified_compile :
    condAddOrMulU32Rdna3Verified.kernel = KernelAst.compile (.tileWave condAddOrMulU32Rdna3HK) := rfl

theorem condFaddOrFsubFp32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[24]? = some ("cond_fadd_or_fsub_fp32_rdna3", 1, condFaddOrFsubFp32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem condFaddOrFsubFp32Rdna3_unified_compile :
    condFaddOrFsubFp32Rdna3Verified.kernel = KernelAst.compile (.tileWave condFaddOrFsubFp32Rdna3HK) := rfl

theorem condFmaOrFmulFp32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[25]? = some ("cond_fma_or_fmul_fp32_rdna3", 1, condFmaOrFmulFp32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem condFmaOrFmulFp32Rdna3_unified_compile :
    condFmaOrFmulFp32Rdna3Verified.kernel = KernelAst.compile (.tileWave condFmaOrFmulFp32Rdna3HK) := rfl

theorem condReluOrPassFp32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[26]? = some ("cond_relu_or_pass_fp32_rdna3", 1, condReluOrPassFp32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem condReluOrPassFp32Rdna3_unified_compile :
    condReluOrPassFp32Rdna3Verified.kernel = KernelAst.compile (.tileWave condReluOrPassFp32Rdna3HK) := rfl

theorem multiWaveFmaReduceRdna3_catalog_entry :
    gfx1100VerifiedCatalog[27]? = some ("multiwave_fma_reduce_rdna3", 4, multiWaveFmaReduceRdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem multiWaveFmaReduceRdna3_unified_compile :
    multiWaveFmaReduceRdna3Verified.kernel = KernelAst.compile (.tileWg multiWaveFmaReduceRdna3HK 4) := rfl

theorem expSumNorm64Wg2Fp32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[28]? = some ("exp_sum_norm64_wg2_fp32_rdna3", 2, expSumNorm64Wg2Fp32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem expSumNorm64Wg2Fp32Rdna3_unified_compile :
    expSumNorm64Wg2Fp32Rdna3Verified.kernel = KernelAst.compile (.tileWg expSumNorm64Wg2Fp32Rdna3HK 2) := rfl

theorem expSumNorm128Wg4Fp32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[29]? = some ("exp_sum_norm128_wg4_fp32_rdna3", 4, expSumNorm128Wg4Fp32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem expSumNorm128Wg4Fp32Rdna3_unified_compile :
    expSumNorm128Wg4Fp32Rdna3Verified.kernel = KernelAst.compile (.tileWg expSumNorm128Wg4Fp32Rdna3HK 4) := rfl

theorem rmsVarNorm64Wg2Fp32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[30]? = some ("rms_var_norm64_wg2_fp32_rdna3", 2, rmsVarNorm64Wg2Fp32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem rmsVarNorm64Wg2Fp32Rdna3_unified_compile :
    rmsVarNorm64Wg2Fp32Rdna3Verified.kernel = KernelAst.compile (.tileWg rmsVarNorm64Wg2Fp32Rdna3HK 2) := rfl

theorem rmsVarNorm128Wg4Fp32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[31]? = some ("rms_var_norm128_wg4_fp32_rdna3", 4, rmsVarNorm128Wg4Fp32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem rmsVarNorm128Wg4Fp32Rdna3_unified_compile :
    rmsVarNorm128Wg4Fp32Rdna3Verified.kernel = KernelAst.compile (.tileWg rmsVarNorm128Wg4Fp32Rdna3HK 4) := rfl

theorem layerNormCore64Wg2Fp32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[32]? = some ("layer_norm_core64_wg2_fp32_rdna3", 2, layerNormCore64Wg2Fp32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem layerNormCore64Wg2Fp32Rdna3_unified_compile :
    layerNormCore64Wg2Fp32Rdna3Verified.kernel = KernelAst.compile (.tileWg layerNormCore64Wg2Fp32Rdna3HK 2) := rfl

theorem residualRmsVarNorm64Wg2Fp32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[33]? = some ("residual_rms_var_norm64_wg2_fp32_rdna3", 2, residualRmsVarNorm64Wg2Fp32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem residualRmsVarNorm64Wg2Fp32Rdna3_unified_compile :
    residualRmsVarNorm64Wg2Fp32Rdna3Verified.kernel = KernelAst.compile (.tileWg residualRmsVarNorm64Wg2Fp32Rdna3HK 2) := rfl

theorem l2EnergyNorm256Wg8Fp32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[34]? = some ("l2_energy_norm256_wg8_fp32_rdna3", 8, l2EnergyNorm256Wg8Fp32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem l2EnergyNorm256Wg8Fp32Rdna3_unified_compile :
    l2EnergyNorm256Wg8Fp32Rdna3Verified.kernel = KernelAst.compile (.tileWg l2EnergyNorm256Wg8Fp32Rdna3HK 8) := rfl

theorem wg2WaveAddU32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[35]? = some ("wg2_wave_add_u32_rdna3", 2, wg2WaveAddU32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem wg2WaveAddU32Rdna3_unified_compile :
    wg2WaveAddU32Rdna3Verified.kernel = KernelAst.compile (.tileWg wg2WaveAddU32Rdna3HK 2) := rfl

theorem wg4WaveBiasReluFp32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[36]? = some ("wg4_wave_bias_relu_fp32_rdna3", 4, wg4WaveBiasReluFp32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem wg4WaveBiasReluFp32Rdna3_unified_compile :
    wg4WaveBiasReluFp32Rdna3Verified.kernel = KernelAst.compile (.tileWg wg4WaveBiasReluFp32Rdna3HK 4) := rfl

theorem wg8WaveAxpyFp32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[37]? = some ("wg8_wave_axpy_fp32_rdna3", 8, wg8WaveAxpyFp32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem wg8WaveAxpyFp32Rdna3_unified_compile :
    wg8WaveAxpyFp32Rdna3Verified.kernel = KernelAst.compile (.tileWg wg8WaveAxpyFp32Rdna3HK 8) := rfl

theorem wg2WaveSumReduceU32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[38]? = some ("wg2_wave_sum_reduce_u32_rdna3", 2, wg2WaveSumReduceU32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem wg2WaveSumReduceU32Rdna3_unified_compile :
    wg2WaveSumReduceU32Rdna3Verified.kernel = KernelAst.compile (.tileWg wg2WaveSumReduceU32Rdna3HK 2) := rfl

theorem wg4WaveDotReduceU32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[39]? = some ("wg4_wave_dot_reduce_u32_rdna3", 4, wg4WaveDotReduceU32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem wg4WaveDotReduceU32Rdna3_unified_compile :
    wg4WaveDotReduceU32Rdna3Verified.kernel = KernelAst.compile (.tileWg wg4WaveDotReduceU32Rdna3HK 4) := rfl

theorem wg4WaveCondReduceU32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[40]? = some ("wg4_wave_cond_reduce_u32_rdna3", 4, wg4WaveCondReduceU32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem wg4WaveCondReduceU32Rdna3_unified_compile :
    wg4WaveCondReduceU32Rdna3Verified.kernel = KernelAst.compile (.tileWg wg4WaveCondReduceU32Rdna3HK 4) := rfl

theorem wg8WaveSumReduceU32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[41]? = some ("wg8_wave_sum_reduce_u32_rdna3", 8, wg8WaveSumReduceU32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem wg8WaveSumReduceU32Rdna3_unified_compile :
    wg8WaveSumReduceU32Rdna3Verified.kernel = KernelAst.compile (.tileWg wg8WaveSumReduceU32Rdna3HK 8) := rfl

theorem wg8WaveCondDotOrSumFp32Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[42]? = some ("wg8_wave_cond_dot_or_sum_fp32_rdna3", 8, wg8WaveCondDotOrSumFp32Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem wg8WaveCondDotOrSumFp32Rdna3_unified_compile :
    wg8WaveCondDotOrSumFp32Rdna3Verified.kernel = KernelAst.compile (.tileWg wg8WaveCondDotOrSumFp32Rdna3HK 8) := rfl

theorem packBf16_catalog_entry :
    gfx1100VerifiedCatalog[50]? = some ("pack_bf16_rdna3", 1, packBf16Verified) := rfl

set_option maxRecDepth 100000 in
theorem packBf16_unified_compile :
    packBf16Verified.kernel = KernelAst.compile (.lane ⟨packBf16LK.name, packBf16LK.tensors, packBf16LK.u32Params, packBf16Stmt⟩) := rfl

theorem swiglu_catalog_entry :
    gfx1100VerifiedCatalog[51]? = some ("swiglu_bf16_rdna3", 1, swigluVerified) := rfl

set_option maxRecDepth 100000 in
theorem swiglu_unified_compile :
    swigluVerified.kernel = KernelAst.compile (.lane ⟨swigluLK.name, swigluLK.tensors, swigluLK.u32Params, swigluStmt⟩) := rfl

theorem rope_catalog_entry :
    gfx1100VerifiedCatalog[52]? = some ("rope_bf16_rdna3", 1, ropeVerified) := rfl

set_option maxRecDepth 100000 in
theorem rope_unified_compile :
    ropeVerified.kernel = KernelAst.compile (.lane ⟨ropeLK.name, ropeLK.tensors, ropeLK.u32Params, ropeStmt⟩) := rfl

theorem resRmsNormC2_catalog_entry :
    gfx1100VerifiedCatalog[53]? = some ("res_rmsnorm_bf16_c2_rdna3", 1, resRmsNormC2Verified) := rfl

set_option maxRecDepth 100000 in
theorem resRmsNormC2_unified_compile :
    resRmsNormC2Verified.kernel = KernelAst.compile (.lane ⟨(resRmsNormLK 2).name, (resRmsNormLK 2).tensors, (resRmsNormLK 2).u32Params, (resRmsNormStmt 2)⟩) := rfl

theorem resRmsNormC10_catalog_entry :
    gfx1100VerifiedCatalog[54]? = some ("res_rmsnorm_bf16_c10_rdna3", 1, resRmsNormC10Verified) := rfl

set_option maxRecDepth 100000 in
theorem resRmsNormC10_unified_compile :
    resRmsNormC10Verified.kernel = KernelAst.compile (.lane ⟨(resRmsNormLK 10).name, (resRmsNormLK 10).tensors, (resRmsNormLK 10).u32Params, (resRmsNormStmt 10)⟩) := rfl

theorem causalSoftmaxC2_catalog_entry :
    gfx1100VerifiedCatalog[55]? = some ("causal_softmax_bf16_c2_rdna3", 1, causalSoftmaxC2Verified) := rfl

set_option maxRecDepth 100000 in
theorem causalSoftmaxC2_unified_compile :
    causalSoftmaxC2Verified.kernel = KernelAst.compile (.lane ⟨(causalSoftmaxLK 2).name, (causalSoftmaxLK 2).tensors, (causalSoftmaxLK 2).u32Params, (causalSoftmaxStmt 2)⟩) := rfl

theorem causalSoftmaxC4_catalog_entry :
    gfx1100VerifiedCatalog[56]? = some ("causal_softmax_bf16_c4_rdna3", 1, causalSoftmaxC4Verified) := rfl

set_option maxRecDepth 100000 in
theorem causalSoftmaxC4_unified_compile :
    causalSoftmaxC4Verified.kernel = KernelAst.compile (.lane ⟨(causalSoftmaxLK 4).name, (causalSoftmaxLK 4).tensors, (causalSoftmaxLK 4).u32Params, (causalSoftmaxStmt 4)⟩) := rfl

theorem causalSoftmaxC8_catalog_entry :
    gfx1100VerifiedCatalog[57]? = some ("causal_softmax_bf16_c8_rdna3", 1, causalSoftmaxC8Verified) := rfl

set_option maxRecDepth 100000 in
theorem causalSoftmaxC8_unified_compile :
    causalSoftmaxC8Verified.kernel = KernelAst.compile (.lane ⟨(causalSoftmaxLK 8).name, (causalSoftmaxLK 8).tensors, (causalSoftmaxLK 8).u32Params, (causalSoftmaxStmt 8)⟩) := rfl


-- ===========================================================================
-- The unified catalogue
-- ===========================================================================

/-- A catalogue entry written in the unified source language. -/
structure UnifiedEntry where
  slug : String
  idx : Nat
  ast : KernelAst
  vk : VerifiedKernel

/-- The 47 catalogue kernels written in the unified source language. -/
def unifiedCatalog : List UnifiedEntry :=
  [ ⟨"gemm128_ablation_2x4_hoisted_1deep", 0, .gemm1Deep "gemm128_ablation_2x4_hoisted_1deep" gemm128Ablation2x4Hoisted1DeepHK.hoistMatrixAddrs, gemm128Ablation2x4Hoisted1DeepVerified⟩
  , ⟨"gemm128_ablation_2x4_unhoisted", 13, .gemm1Deep "gemm128_ablation_2x4_unhoisted" none, gemm128Ablation2x4UnhoistedVerified⟩
  , ⟨"multi_wave_wmma_gemm128_fast_rdna3", 1, .gemmFast "multi_wave_wmma_gemm128_fast_rdna3" "mw128_fast_wmma_gemm_grid" [] none, multiWaveWmmaGemm128FastRdna3Verified⟩
  , ⟨"multi_wave_wmma_gemm128_relu_rdna3", 2, .gemmFast "multi_wave_wmma_gemm128_relu_rdna3" "mw128_relu_wmma_gemm_grid" [] (some mw128ReluEpilogue), multiWaveWmmaGemm128ReluRdna3Verified⟩
  , ⟨"multi_wave_wmma_gemm128_scale_rdna3", 3, .gemmFast "multi_wave_wmma_gemm128_scale_rdna3" "mw128_scale_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleEpilogue), multiWaveWmmaGemm128ScaleRdna3Verified⟩
  , ⟨"multi_wave_wmma_gemm128_bias_add_rdna3", 4, .gemmFast "multi_wave_wmma_gemm128_bias_add_rdna3" "mw128_bias_add_wmma_gemm_grid" ["BETA"] (some mw128BiasAddEpilogue), multiWaveWmmaGemm128BiasAddRdna3Verified⟩
  , ⟨"multi_wave_wmma_gemm128_scale_relu_rdna3", 5, .gemmFast "multi_wave_wmma_gemm128_scale_relu_rdna3" "mw128_scale_relu_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleReluEpilogue), multiWaveWmmaGemm128ScaleReluRdna3Verified⟩
  , ⟨"multi_wave_wmma_gemm128_affine_rdna3", 6, .gemmFast "multi_wave_wmma_gemm128_affine_rdna3" "mw128_affine_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineEpilogue), multiWaveWmmaGemm128AffineRdna3Verified⟩
  , ⟨"multi_wave_wmma_gemm128_affine_relu_rdna3", 7, .gemmFast "multi_wave_wmma_gemm128_affine_relu_rdna3" "mw128_affine_relu_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineReluEpilogue), multiWaveWmmaGemm128AffineReluRdna3Verified⟩
  , ⟨"multi_wave_wmma_gemm128_exp2_rdna3", 8, .gemmFast "multi_wave_wmma_gemm128_exp2_rdna3" "mw128_exp2_wmma_gemm_grid" [] (some mw128Exp2Epilogue), multiWaveWmmaGemm128Exp2Rdna3Verified⟩
  , ⟨"multi_wave_wmma_gemm128_square_rdna3", 9, .gemmFast "multi_wave_wmma_gemm128_square_rdna3" "mw128_square_wmma_gemm_grid" [] (some mw128SquareEpilogue), multiWaveWmmaGemm128SquareRdna3Verified⟩
  , ⟨"multi_wave_wmma_gemm128_clamp_low_rdna3", 10, .gemmFast "multi_wave_wmma_gemm128_clamp_low_rdna3" "mw128_clamp_low_wmma_gemm_grid" ["LO"] (some mw128ClampLowEpilogue), multiWaveWmmaGemm128ClampLowRdna3Verified⟩
  , ⟨"predicated_tail_reduce_rdna3", 16, .tileWave predicatedTailReduceRdna3HK, predicatedTailReduceRdna3Verified⟩
  , ⟨"dual_path_reduce_rdna3", 17, .tileWave dualPathReduceRdna3HK, dualPathReduceRdna3Verified⟩
  , ⟨"exp_sum_norm32_fp32_rdna3", 18, .tileWave expSumNorm32Fp32Rdna3HK, expSumNorm32Fp32Rdna3Verified⟩
  , ⟨"tail_vec_add_u32_rdna3", 19, .tileWave tailVecAddU32Rdna3HK, tailVecAddU32Rdna3Verified⟩
  , ⟨"tail_fma_axpy_fp32_rdna3", 20, .tileWave tailFmaAxpyFp32Rdna3HK, tailFmaAxpyFp32Rdna3Verified⟩
  , ⟨"tail_bias_relu_fp32_rdna3", 21, .tileWave tailBiasReluFp32Rdna3HK, tailBiasReluFp32Rdna3Verified⟩
  , ⟨"tail_dot_reduce_u32_rdna3", 22, .tileWave tailDotReduceU32Rdna3HK, tailDotReduceU32Rdna3Verified⟩
  , ⟨"cond_add_or_mul_u32_rdna3", 23, .tileWave condAddOrMulU32Rdna3HK, condAddOrMulU32Rdna3Verified⟩
  , ⟨"cond_fadd_or_fsub_fp32_rdna3", 24, .tileWave condFaddOrFsubFp32Rdna3HK, condFaddOrFsubFp32Rdna3Verified⟩
  , ⟨"cond_fma_or_fmul_fp32_rdna3", 25, .tileWave condFmaOrFmulFp32Rdna3HK, condFmaOrFmulFp32Rdna3Verified⟩
  , ⟨"cond_relu_or_pass_fp32_rdna3", 26, .tileWave condReluOrPassFp32Rdna3HK, condReluOrPassFp32Rdna3Verified⟩
  , ⟨"multiwave_fma_reduce_rdna3", 27, .tileWg multiWaveFmaReduceRdna3HK 4, multiWaveFmaReduceRdna3Verified⟩
  , ⟨"exp_sum_norm64_wg2_fp32_rdna3", 28, .tileWg expSumNorm64Wg2Fp32Rdna3HK 2, expSumNorm64Wg2Fp32Rdna3Verified⟩
  , ⟨"exp_sum_norm128_wg4_fp32_rdna3", 29, .tileWg expSumNorm128Wg4Fp32Rdna3HK 4, expSumNorm128Wg4Fp32Rdna3Verified⟩
  , ⟨"rms_var_norm64_wg2_fp32_rdna3", 30, .tileWg rmsVarNorm64Wg2Fp32Rdna3HK 2, rmsVarNorm64Wg2Fp32Rdna3Verified⟩
  , ⟨"rms_var_norm128_wg4_fp32_rdna3", 31, .tileWg rmsVarNorm128Wg4Fp32Rdna3HK 4, rmsVarNorm128Wg4Fp32Rdna3Verified⟩
  , ⟨"layer_norm_core64_wg2_fp32_rdna3", 32, .tileWg layerNormCore64Wg2Fp32Rdna3HK 2, layerNormCore64Wg2Fp32Rdna3Verified⟩
  , ⟨"residual_rms_var_norm64_wg2_fp32_rdna3", 33, .tileWg residualRmsVarNorm64Wg2Fp32Rdna3HK 2, residualRmsVarNorm64Wg2Fp32Rdna3Verified⟩
  , ⟨"l2_energy_norm256_wg8_fp32_rdna3", 34, .tileWg l2EnergyNorm256Wg8Fp32Rdna3HK 8, l2EnergyNorm256Wg8Fp32Rdna3Verified⟩
  , ⟨"wg2_wave_add_u32_rdna3", 35, .tileWg wg2WaveAddU32Rdna3HK 2, wg2WaveAddU32Rdna3Verified⟩
  , ⟨"wg4_wave_bias_relu_fp32_rdna3", 36, .tileWg wg4WaveBiasReluFp32Rdna3HK 4, wg4WaveBiasReluFp32Rdna3Verified⟩
  , ⟨"wg8_wave_axpy_fp32_rdna3", 37, .tileWg wg8WaveAxpyFp32Rdna3HK 8, wg8WaveAxpyFp32Rdna3Verified⟩
  , ⟨"wg2_wave_sum_reduce_u32_rdna3", 38, .tileWg wg2WaveSumReduceU32Rdna3HK 2, wg2WaveSumReduceU32Rdna3Verified⟩
  , ⟨"wg4_wave_dot_reduce_u32_rdna3", 39, .tileWg wg4WaveDotReduceU32Rdna3HK 4, wg4WaveDotReduceU32Rdna3Verified⟩
  , ⟨"wg4_wave_cond_reduce_u32_rdna3", 40, .tileWg wg4WaveCondReduceU32Rdna3HK 4, wg4WaveCondReduceU32Rdna3Verified⟩
  , ⟨"wg8_wave_sum_reduce_u32_rdna3", 41, .tileWg wg8WaveSumReduceU32Rdna3HK 8, wg8WaveSumReduceU32Rdna3Verified⟩
  , ⟨"wg8_wave_cond_dot_or_sum_fp32_rdna3", 42, .tileWg wg8WaveCondDotOrSumFp32Rdna3HK 8, wg8WaveCondDotOrSumFp32Rdna3Verified⟩
  , ⟨"pack_bf16_rdna3", 50, .lane ⟨packBf16LK.name, packBf16LK.tensors, packBf16LK.u32Params, packBf16Stmt⟩, packBf16Verified⟩
  , ⟨"swiglu_bf16_rdna3", 51, .lane ⟨swigluLK.name, swigluLK.tensors, swigluLK.u32Params, swigluStmt⟩, swigluVerified⟩
  , ⟨"rope_bf16_rdna3", 52, .lane ⟨ropeLK.name, ropeLK.tensors, ropeLK.u32Params, ropeStmt⟩, ropeVerified⟩
  , ⟨"res_rmsnorm_bf16_c2_rdna3", 53, .lane ⟨(resRmsNormLK 2).name, (resRmsNormLK 2).tensors, (resRmsNormLK 2).u32Params, (resRmsNormStmt 2)⟩, resRmsNormC2Verified⟩
  , ⟨"res_rmsnorm_bf16_c10_rdna3", 54, .lane ⟨(resRmsNormLK 10).name, (resRmsNormLK 10).tensors, (resRmsNormLK 10).u32Params, (resRmsNormStmt 10)⟩, resRmsNormC10Verified⟩
  , ⟨"causal_softmax_bf16_c2_rdna3", 55, .lane ⟨(causalSoftmaxLK 2).name, (causalSoftmaxLK 2).tensors, (causalSoftmaxLK 2).u32Params, (causalSoftmaxStmt 2)⟩, causalSoftmaxC2Verified⟩
  , ⟨"causal_softmax_bf16_c4_rdna3", 56, .lane ⟨(causalSoftmaxLK 4).name, (causalSoftmaxLK 4).tensors, (causalSoftmaxLK 4).u32Params, (causalSoftmaxStmt 4)⟩, causalSoftmaxC4Verified⟩
  , ⟨"causal_softmax_bf16_c8_rdna3", 57, .lane ⟨(causalSoftmaxLK 8).name, (causalSoftmaxLK 8).tensors, (causalSoftmaxLK 8).u32Params, (causalSoftmaxStmt 8)⟩, causalSoftmaxC8Verified⟩
  ]

theorem unifiedCatalog_length : unifiedCatalog.length = 47 := rfl

set_option maxRecDepth 100000 in
/-- **Every unified-catalogue entry is the catalogue binary of the same slug and wave count, is
compiled by `KernelAst.compile` from its AST, and passes the decidable gates.** -/
theorem unifiedCatalog_covered : ∀ e ∈ unifiedCatalog,
    gfx1100VerifiedCatalog[e.idx]? = some (e.slug, e.ast.numWaves, e.vk) ∧
    e.vk.kernel = e.ast.compile ∧ e.ast.Gates e.vk := by
  intro e he
  simp only [unifiedCatalog, List.mem_cons, List.not_mem_nil, or_false] at he
  rcases he with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl

  · exact ⟨gemm128Ablation2x4Hoisted1Deep_catalog_entry, gemm128Ablation2x4Hoisted1Deep_unified_compile, gemm128Ablation2x4Hoisted1Deep_unified_gates⟩
  · exact ⟨gemm128Ablation2x4Unhoisted_catalog_entry, gemm128Ablation2x4Unhoisted_unified_compile, gemm128Ablation2x4Unhoisted_unified_gates⟩
  · exact ⟨multiWaveWmmaGemm128FastRdna3_catalog_entry, multiWaveWmmaGemm128FastRdna3_unified_compile, multiWaveWmmaGemm128FastRdna3_unified_gates⟩
  · exact ⟨multiWaveWmmaGemm128ReluRdna3_catalog_entry, multiWaveWmmaGemm128ReluRdna3_unified_compile, multiWaveWmmaGemm128ReluRdna3_unified_gates⟩
  · exact ⟨multiWaveWmmaGemm128ScaleRdna3_catalog_entry, multiWaveWmmaGemm128ScaleRdna3_unified_compile, multiWaveWmmaGemm128ScaleRdna3_unified_gates⟩
  · exact ⟨multiWaveWmmaGemm128BiasAddRdna3_catalog_entry, multiWaveWmmaGemm128BiasAddRdna3_unified_compile, multiWaveWmmaGemm128BiasAddRdna3_unified_gates⟩
  · exact ⟨multiWaveWmmaGemm128ScaleReluRdna3_catalog_entry, multiWaveWmmaGemm128ScaleReluRdna3_unified_compile, multiWaveWmmaGemm128ScaleReluRdna3_unified_gates⟩
  · exact ⟨multiWaveWmmaGemm128AffineRdna3_catalog_entry, multiWaveWmmaGemm128AffineRdna3_unified_compile, multiWaveWmmaGemm128AffineRdna3_unified_gates⟩
  · exact ⟨multiWaveWmmaGemm128AffineReluRdna3_catalog_entry, multiWaveWmmaGemm128AffineReluRdna3_unified_compile, multiWaveWmmaGemm128AffineReluRdna3_unified_gates⟩
  · exact ⟨multiWaveWmmaGemm128Exp2Rdna3_catalog_entry, multiWaveWmmaGemm128Exp2Rdna3_unified_compile, multiWaveWmmaGemm128Exp2Rdna3_unified_gates⟩
  · exact ⟨multiWaveWmmaGemm128SquareRdna3_catalog_entry, multiWaveWmmaGemm128SquareRdna3_unified_compile, multiWaveWmmaGemm128SquareRdna3_unified_gates⟩
  · exact ⟨multiWaveWmmaGemm128ClampLowRdna3_catalog_entry, multiWaveWmmaGemm128ClampLowRdna3_unified_compile, multiWaveWmmaGemm128ClampLowRdna3_unified_gates⟩
  · exact ⟨predicatedTailReduceRdna3_catalog_entry, predicatedTailReduceRdna3_unified_compile, predicatedTailReduceRdna3_unified_gates⟩
  · exact ⟨dualPathReduceRdna3_catalog_entry, dualPathReduceRdna3_unified_compile, dualPathReduceRdna3_unified_gates⟩
  · exact ⟨expSumNorm32Fp32Rdna3_catalog_entry, expSumNorm32Fp32Rdna3_unified_compile, expSumNorm32Fp32Rdna3_unified_gates⟩
  · exact ⟨tailVecAddU32Rdna3_catalog_entry, tailVecAddU32Rdna3_unified_compile, tailVecAddU32Rdna3_unified_gates⟩
  · exact ⟨tailFmaAxpyFp32Rdna3_catalog_entry, tailFmaAxpyFp32Rdna3_unified_compile, tailFmaAxpyFp32Rdna3_unified_gates⟩
  · exact ⟨tailBiasReluFp32Rdna3_catalog_entry, tailBiasReluFp32Rdna3_unified_compile, tailBiasReluFp32Rdna3_unified_gates⟩
  · exact ⟨tailDotReduceU32Rdna3_catalog_entry, tailDotReduceU32Rdna3_unified_compile, tailDotReduceU32Rdna3_unified_gates⟩
  · exact ⟨condAddOrMulU32Rdna3_catalog_entry, condAddOrMulU32Rdna3_unified_compile, condAddOrMulU32Rdna3_unified_gates⟩
  · exact ⟨condFaddOrFsubFp32Rdna3_catalog_entry, condFaddOrFsubFp32Rdna3_unified_compile, condFaddOrFsubFp32Rdna3_unified_gates⟩
  · exact ⟨condFmaOrFmulFp32Rdna3_catalog_entry, condFmaOrFmulFp32Rdna3_unified_compile, condFmaOrFmulFp32Rdna3_unified_gates⟩
  · exact ⟨condReluOrPassFp32Rdna3_catalog_entry, condReluOrPassFp32Rdna3_unified_compile, condReluOrPassFp32Rdna3_unified_gates⟩
  · exact ⟨multiWaveFmaReduceRdna3_catalog_entry, multiWaveFmaReduceRdna3_unified_compile, multiWaveFmaReduceRdna3_unified_gates⟩
  · exact ⟨expSumNorm64Wg2Fp32Rdna3_catalog_entry, expSumNorm64Wg2Fp32Rdna3_unified_compile, expSumNorm64Wg2Fp32Rdna3_unified_gates⟩
  · exact ⟨expSumNorm128Wg4Fp32Rdna3_catalog_entry, expSumNorm128Wg4Fp32Rdna3_unified_compile, expSumNorm128Wg4Fp32Rdna3_unified_gates⟩
  · exact ⟨rmsVarNorm64Wg2Fp32Rdna3_catalog_entry, rmsVarNorm64Wg2Fp32Rdna3_unified_compile, rmsVarNorm64Wg2Fp32Rdna3_unified_gates⟩
  · exact ⟨rmsVarNorm128Wg4Fp32Rdna3_catalog_entry, rmsVarNorm128Wg4Fp32Rdna3_unified_compile, rmsVarNorm128Wg4Fp32Rdna3_unified_gates⟩
  · exact ⟨layerNormCore64Wg2Fp32Rdna3_catalog_entry, layerNormCore64Wg2Fp32Rdna3_unified_compile, layerNormCore64Wg2Fp32Rdna3_unified_gates⟩
  · exact ⟨residualRmsVarNorm64Wg2Fp32Rdna3_catalog_entry, residualRmsVarNorm64Wg2Fp32Rdna3_unified_compile, residualRmsVarNorm64Wg2Fp32Rdna3_unified_gates⟩
  · exact ⟨l2EnergyNorm256Wg8Fp32Rdna3_catalog_entry, l2EnergyNorm256Wg8Fp32Rdna3_unified_compile, l2EnergyNorm256Wg8Fp32Rdna3_unified_gates⟩
  · exact ⟨wg2WaveAddU32Rdna3_catalog_entry, wg2WaveAddU32Rdna3_unified_compile, wg2WaveAddU32Rdna3_unified_gates⟩
  · exact ⟨wg4WaveBiasReluFp32Rdna3_catalog_entry, wg4WaveBiasReluFp32Rdna3_unified_compile, wg4WaveBiasReluFp32Rdna3_unified_gates⟩
  · exact ⟨wg8WaveAxpyFp32Rdna3_catalog_entry, wg8WaveAxpyFp32Rdna3_unified_compile, wg8WaveAxpyFp32Rdna3_unified_gates⟩
  · exact ⟨wg2WaveSumReduceU32Rdna3_catalog_entry, wg2WaveSumReduceU32Rdna3_unified_compile, wg2WaveSumReduceU32Rdna3_unified_gates⟩
  · exact ⟨wg4WaveDotReduceU32Rdna3_catalog_entry, wg4WaveDotReduceU32Rdna3_unified_compile, wg4WaveDotReduceU32Rdna3_unified_gates⟩
  · exact ⟨wg4WaveCondReduceU32Rdna3_catalog_entry, wg4WaveCondReduceU32Rdna3_unified_compile, wg4WaveCondReduceU32Rdna3_unified_gates⟩
  · exact ⟨wg8WaveSumReduceU32Rdna3_catalog_entry, wg8WaveSumReduceU32Rdna3_unified_compile, wg8WaveSumReduceU32Rdna3_unified_gates⟩
  · exact ⟨wg8WaveCondDotOrSumFp32Rdna3_catalog_entry, wg8WaveCondDotOrSumFp32Rdna3_unified_compile, wg8WaveCondDotOrSumFp32Rdna3_unified_gates⟩
  · exact ⟨packBf16_catalog_entry, packBf16_unified_compile, packBf16_unified_gates⟩
  · exact ⟨swiglu_catalog_entry, swiglu_unified_compile, swiglu_unified_gates⟩
  · exact ⟨rope_catalog_entry, rope_unified_compile, rope_unified_gates⟩
  · exact ⟨resRmsNormC2_catalog_entry, resRmsNormC2_unified_compile, resRmsNormC2_unified_gates⟩
  · exact ⟨resRmsNormC10_catalog_entry, resRmsNormC10_unified_compile, resRmsNormC10_unified_gates⟩
  · exact ⟨causalSoftmaxC2_catalog_entry, causalSoftmaxC2_unified_compile, causalSoftmaxC2_unified_gates⟩
  · exact ⟨causalSoftmaxC4_catalog_entry, causalSoftmaxC4_unified_compile, causalSoftmaxC4_unified_gates⟩
  · exact ⟨causalSoftmaxC8_catalog_entry, causalSoftmaxC8_unified_compile, causalSoftmaxC8_unified_gates⟩

/-- **End-to-end theorem for all 47 unified-catalogue binaries from the single proved-once
theorem**: each is a member of `gfx1100VerifiedCatalog`, and for every launch meeting the launch
preconditions and every `AbiLaunchAgree` hardware launch state, every complete in-flight run of
its `vk.emitted` satisfies the source semantics, a complete run exists, the machine never
deadlocks, and the ELF certificate holds. -/
theorem unifiedCatalog_sound (e : UnifiedEntry) (he : e ∈ unifiedCatalog) :
    (e.slug, e.ast.numWaves, e.vk) ∈ gfx1100VerifiedCatalog ∧
    ∀ (noteBytes : ByteArray) (L : KLaunch), e.ast.LaunchOk L →
    ∀ stLaunch : BvWorkgroupState e.ast.numWaves 32,
      AbiLaunchAgree e.vk.emitted.userSgprPad e.vk.compiled.abi L.hbm L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch →
      InflightSound e.ast.numWaves e.vk noteBytes stLaunch (e.ast.Spec L) := by
  obtain ⟨h1, h3, h4⟩ := unifiedCatalog_covered e he
  exact ⟨List.mem_iff_getElem?.mpr ⟨e.idx, h1⟩, fun noteBytes L hL stLaunch hLaunch =>
    KernelAst.compile_sound e.ast e.vk noteBytes h3 h4 L hL stLaunch hLaunch⟩

end OpLean.Examples.Language
