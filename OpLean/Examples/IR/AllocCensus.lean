/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Examples.IR.IRCatalogMix
public import OpLean.Examples.IR.IRPorts
public import OpLean.Examples.IR.MixedKernel
public import OpLean.Tile.CompileExamples
public import OpLean.Tile.CompileExamplesRow
public import OpLean.Tile.CompileExamplesVec
public import OpLean.Compiler.IR.AllocCheck

/-!
# Census of the allocation check on the catalogue (`OpLean.Examples.IR.AllocCensus`)

Stage S1 of the register-allocation design (`takeover/alloc/DESIGN.md` §5): the legacy register
map (`RegAlloc.legacy`, the fixed map of the lowering without the modulus) passes the decidable
allocation check `allocOk gfx1100 .legacy` on the body of every catalogue `HKernel`
(the 43 IR-catalogue entries, which include the FlashAttention-2 port of `IRPorts`, the mixed
kernel, and the elaborated Tile examples), checked by kernel evaluation.
-/

public section

namespace OpLean.Examples.IR

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Auto OpLean.High.Suite OpLean.High.Examples
open OpLean.Compiler.Language OpLean.Compiler.IR OpLean.Examples.Language OpLean.High.CrossCertsU
open OpLean.TileLang

/-! ## The IR catalogue (43 entries of `irCatalog`, incl. FlashAttention-2 of `IRPorts`) -/

/-- `gemm128_ablation_2x4_hoisted_1deep` (8 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.gemm1Deep "gemm128_ablation_2x4_hoisted_1deep" gemm128Ablation2x4Hoisted1DeepHK.hoistMatrixAddrs)).body = true := by decide +kernel

/-- `gemm128_ablation_2x4_unhoisted` (8 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.gemm1Deep "gemm128_ablation_2x4_unhoisted" none)).body = true := by decide +kernel

/-- `multi_wave_wmma_gemm128_fast_rdna3` (8 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_fast_rdna3" "mw128_fast_wmma_gemm_grid" [] none)).body = true := by decide +kernel

/-- `multi_wave_wmma_gemm128_relu_rdna3` (8 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_relu_rdna3" "mw128_relu_wmma_gemm_grid" [] (some mw128ReluEpilogue))).body = true := by decide +kernel

/-- `multi_wave_wmma_gemm128_scale_rdna3` (8 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_scale_rdna3" "mw128_scale_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleEpilogue))).body = true := by decide +kernel

/-- `multi_wave_wmma_gemm128_bias_add_rdna3` (8 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_bias_add_rdna3" "mw128_bias_add_wmma_gemm_grid" ["BETA"] (some mw128BiasAddEpilogue))).body = true := by decide +kernel

/-- `multi_wave_wmma_gemm128_scale_relu_rdna3` (8 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_scale_relu_rdna3" "mw128_scale_relu_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleReluEpilogue))).body = true := by decide +kernel

/-- `multi_wave_wmma_gemm128_affine_rdna3` (8 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_affine_rdna3" "mw128_affine_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineEpilogue))).body = true := by decide +kernel

/-- `multi_wave_wmma_gemm128_affine_relu_rdna3` (8 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_affine_relu_rdna3" "mw128_affine_relu_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineReluEpilogue))).body = true := by decide +kernel

/-- `multi_wave_wmma_gemm128_exp2_rdna3` (8 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_exp2_rdna3" "mw128_exp2_wmma_gemm_grid" [] (some mw128Exp2Epilogue))).body = true := by decide +kernel

/-- `multi_wave_wmma_gemm128_square_rdna3` (8 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_square_rdna3" "mw128_square_wmma_gemm_grid" [] (some mw128SquareEpilogue))).body = true := by decide +kernel

/-- `multi_wave_wmma_gemm128_clamp_low_rdna3` (8 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_clamp_low_rdna3" "mw128_clamp_low_wmma_gemm_grid" ["LO"] (some mw128ClampLowEpilogue))).body = true := by decide +kernel

/-- `multi_wave_wmma_gemm64_rdna3` (4 waves). -/
example : allocOk gfx1100 .legacy multiWaveWmmaGemm64Rdna3HK.body = true := by decide +kernel

/-- `multi_wave_wmma_gemm128_rdna3` (8 waves). -/
example : allocOk gfx1100 .legacy multiWaveWmmaGemm128Rdna3HK.body = true := by decide +kernel

/-- `flash_attn2_rdna3` (4 waves). -/
example : allocOk gfx1100 .legacy flashAttn2Rdna3HK.body = true := by decide +kernel

/-- `double_buf_wmma_gemm_rdna3` (1 waves). -/
example : allocOk gfx1100 .legacy doubleBufWmmaGemmRdna3HK.body = true := by decide +kernel

/-- `predicated_tail_reduce_rdna3` (1 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWave predicatedTailReduceRdna3HK)).body = true := by decide +kernel

/-- `dual_path_reduce_rdna3` (1 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWave dualPathReduceRdna3HK)).body = true := by decide +kernel

/-- `exp_sum_norm32_fp32_rdna3` (1 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWave expSumNorm32Fp32Rdna3HK)).body = true := by decide +kernel

/-- `tail_vec_add_u32_rdna3` (1 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWave tailVecAddU32Rdna3HK)).body = true := by decide +kernel

/-- `tail_fma_axpy_fp32_rdna3` (1 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWave tailFmaAxpyFp32Rdna3HK)).body = true := by decide +kernel

/-- `tail_bias_relu_fp32_rdna3` (1 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWave tailBiasReluFp32Rdna3HK)).body = true := by decide +kernel

/-- `tail_dot_reduce_u32_rdna3` (1 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWave tailDotReduceU32Rdna3HK)).body = true := by decide +kernel

/-- `cond_add_or_mul_u32_rdna3` (1 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWave condAddOrMulU32Rdna3HK)).body = true := by decide +kernel

/-- `cond_fadd_or_fsub_fp32_rdna3` (1 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWave condFaddOrFsubFp32Rdna3HK)).body = true := by decide +kernel

/-- `cond_fma_or_fmul_fp32_rdna3` (1 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWave condFmaOrFmulFp32Rdna3HK)).body = true := by decide +kernel

/-- `cond_relu_or_pass_fp32_rdna3` (1 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWave condReluOrPassFp32Rdna3HK)).body = true := by decide +kernel

/-- `multiwave_fma_reduce_rdna3` (4 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWg multiWaveFmaReduceRdna3HK 4)).body = true := by decide +kernel

/-- `exp_sum_norm64_wg2_fp32_rdna3` (2 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWg expSumNorm64Wg2Fp32Rdna3HK 2)).body = true := by decide +kernel

/-- `exp_sum_norm128_wg4_fp32_rdna3` (4 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWg expSumNorm128Wg4Fp32Rdna3HK 4)).body = true := by decide +kernel

/-- `rms_var_norm64_wg2_fp32_rdna3` (2 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWg rmsVarNorm64Wg2Fp32Rdna3HK 2)).body = true := by decide +kernel

/-- `rms_var_norm128_wg4_fp32_rdna3` (4 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWg rmsVarNorm128Wg4Fp32Rdna3HK 4)).body = true := by decide +kernel

/-- `layer_norm_core64_wg2_fp32_rdna3` (2 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWg layerNormCore64Wg2Fp32Rdna3HK 2)).body = true := by decide +kernel

/-- `residual_rms_var_norm64_wg2_fp32_rdna3` (2 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWg residualRmsVarNorm64Wg2Fp32Rdna3HK 2)).body = true := by decide +kernel

/-- `l2_energy_norm256_wg8_fp32_rdna3` (8 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWg l2EnergyNorm256Wg8Fp32Rdna3HK 8)).body = true := by decide +kernel

/-- `wg2_wave_add_u32_rdna3` (2 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWg wg2WaveAddU32Rdna3HK 2)).body = true := by decide +kernel

/-- `wg4_wave_bias_relu_fp32_rdna3` (4 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWg wg4WaveBiasReluFp32Rdna3HK 4)).body = true := by decide +kernel

/-- `wg8_wave_axpy_fp32_rdna3` (8 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWg wg8WaveAxpyFp32Rdna3HK 8)).body = true := by decide +kernel

/-- `wg2_wave_sum_reduce_u32_rdna3` (2 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWg wg2WaveSumReduceU32Rdna3HK 2)).body = true := by decide +kernel

/-- `wg4_wave_dot_reduce_u32_rdna3` (4 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWg wg4WaveDotReduceU32Rdna3HK 4)).body = true := by decide +kernel

/-- `wg4_wave_cond_reduce_u32_rdna3` (4 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWg wg4WaveCondReduceU32Rdna3HK 4)).body = true := by decide +kernel

/-- `wg8_wave_sum_reduce_u32_rdna3` (8 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWg wg8WaveSumReduceU32Rdna3HK 8)).body = true := by decide +kernel

/-- `wg8_wave_cond_dot_or_sum_fp32_rdna3` (8 waves). -/
example : allocOk gfx1100 .legacy (KernelAst.toHKernel (.tileWg wg8WaveCondDotOrSumFp32Rdna3HK 8)).body = true := by decide +kernel

set_option maxRecDepth 100000 in
/-- The whole IR catalogue at once. -/
theorem irCatalog_allocOk_legacy :
    irCatalog.all (fun e => allocOk gfx1100 .legacy e.hk.body) = true := by decide +kernel

/-! ## Mixed kernel and elaborated Tile examples -/

/-- mixed GEMM + square-sum kernel (`MixedKernel`). -/
example : allocOk gfx1100 .legacy mixGemmSqSumHK.body = true := by decide +kernel

/-- Tile `gemm128 .relu`. -/
example : allocOk gfx1100 .legacy tileGemmRelu_hk.body = true := by decide +kernel

/-- Tile `gemm128 .id`. -/
example : allocOk gfx1100 .legacy tileGemmId_hk.body = true := by decide +kernel

/-- Tile `gemm128` scale/bias/relu. -/
example : allocOk gfx1100 .legacy tileGemmAffine_hk.body = true := by decide +kernel

/-- Tile row `rmsNormRow256`. -/
example : allocOk gfx1100 .legacy rmsRowHk.body = true := by decide +kernel

/-- Tile row `softmaxRow256`. -/
example : allocOk gfx1100 .legacy smRowHk.body = true := by decide +kernel

/-- Tile vector-row `rmsNorm256`. -/
example : allocOk gfx1100 .legacy rmsVHk.body = true := by decide +kernel

/-- Tile vector-row `softmax256`. -/
example : allocOk gfx1100 .legacy smVHk.body = true := by decide +kernel

/-! ## The check rejects what it must

Negative examples (the check is not vacuous): a write that clobbers a live tile through the
legacy overlap of `vec 2` and `acc 0` (`v[16..]`), a key outside the VGPR file, and the
virtual layout. -/

example : allocOk gfx1100 .legacy
    (.seq (.loadTile (.vec 2) 0 32 32) (.seq (.tileZero (.acc 0 8)) (.storeTile (.vec 2) 1 32 32)))
    = false := by decide +kernel

example : allocOk gfx1100 .legacy
    (.seq (.loadTile (.vec 2) 0 32 32) (.seq (.storeTile (.vec 2) 1 32 32) (.tileZero (.acc 0 8))))
    = true := by decide +kernel

example : allocOk gfx1100 .legacy (.tileZero (.vec 62 8)) = false := by decide +kernel

example : allocOk gfx1100 (.virt 8) (.tileZero (.vec 1 8)) = false := rfl


end OpLean.Examples.IR
