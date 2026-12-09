/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.InflightGeneric
public import OpLean.High.Examples
public import OpLean.High.SuiteNormReduce
public import OpLean.High.SuiteMultiWave
public import OpLean.High.SuiteTailCond
public import OpLean.Examples.AllReduceRdna3
public import OpLean.Examples.SwizzledTransposeRdna3
public import OpLean.Examples.WmmaGemmRdna3
public import OpLean.Examples.TiledWmmaGemmRdna3
public import OpLean.Examples.IndustrialWmmaGemmRdna3
public import OpLean.Examples.SwizzledTransposeMultiWaveRdna3
public import OpLean.Examples.FusedFmaReduceRdna3

/-!
# The Generic In-Flight Check on the Non-Hoisted gfx1100 Kernels (`OpLean.High.InflightGenericChecks`)

`GKernel.inflightCheck NW 32` (`OpLean.High.InflightGeneric`) of the compiled program, by kernel
evaluation (`decide +kernel`), for the kernel launch (`NW` Wave32s filling `reqdWorkgroupSize`, which
the check itself enforces through `launchOk`), for

* the twelve single-wave high-level kernels (class W, `NW = 1`: control purity,
  `progInflightWf` and the launch only);
* the sixteen multi-wave scalar high-level kernels (class S: also `wgpOk` and `crossOk`; five of
  them, `rmsVarNorm64Wg2`, `rmsVarNorm128Wg4`, `residualRmsVarNorm64Wg2`, `l2EnergyNorm256Wg8`,
  `wg8WaveCondDotOrSum`, are rejected by the path-insensitive `crossCheck` and accepted by the
  path-sensitive `crossCheckK`);
* the seven gfx1100 low-level `VerifiedKernel`s of `OpLean.EmitVerified.verifiedCatalog` (class L;
  `swizzledTranspose64Rdna3` needs the fixpoint `wgpCheck`, `wgpTailCheck` rejects it).

These are the program-level hypotheses of `inflightFt_of_lockTraceCert` for these kernels; the
kernel-specific `LockTraceCert` is supplied by the per-class adapters.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang

-- Class W (single wave)

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 1 32` of the compiled `doubleBufWmmaGemmRdna3` (class W). -/
theorem doubleBufWmmaGemmRdna3_gInflightCheck : (lowerHKernel OpLean.High.Examples.doubleBufWmmaGemmRdna3HK).inflightCheck 1 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 1 32` of the compiled `predicatedTailReduceRdna3` (class W). -/
theorem predicatedTailReduceRdna3_gInflightCheck : (lowerHKernel OpLean.High.Examples.predicatedTailReduceRdna3HK).inflightCheck 1 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 1 32` of the compiled `dualPathReduceRdna3` (class W). -/
theorem dualPathReduceRdna3_gInflightCheck : (lowerHKernel OpLean.High.Examples.dualPathReduceRdna3HK).inflightCheck 1 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 1 32` of the compiled `expSumNorm32Fp32Rdna3` (class W). -/
theorem expSumNorm32Fp32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.expSumNorm32Fp32Rdna3HK).inflightCheck 1 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 1 32` of the compiled `tailVecAddU32Rdna3` (class W). -/
theorem tailVecAddU32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.tailVecAddU32Rdna3HK).inflightCheck 1 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 1 32` of the compiled `tailFmaAxpyFp32Rdna3` (class W). -/
theorem tailFmaAxpyFp32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.tailFmaAxpyFp32Rdna3HK).inflightCheck 1 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 1 32` of the compiled `tailBiasReluFp32Rdna3` (class W). -/
theorem tailBiasReluFp32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.tailBiasReluFp32Rdna3HK).inflightCheck 1 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 1 32` of the compiled `tailDotReduceU32Rdna3` (class W). -/
theorem tailDotReduceU32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.tailDotReduceU32Rdna3HK).inflightCheck 1 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 1 32` of the compiled `condAddOrMulU32Rdna3` (class W). -/
theorem condAddOrMulU32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.condAddOrMulU32Rdna3HK).inflightCheck 1 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 1 32` of the compiled `condFaddOrFsubFp32Rdna3` (class W). -/
theorem condFaddOrFsubFp32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.condFaddOrFsubFp32Rdna3HK).inflightCheck 1 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 1 32` of the compiled `condFmaOrFmulFp32Rdna3` (class W). -/
theorem condFmaOrFmulFp32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.condFmaOrFmulFp32Rdna3HK).inflightCheck 1 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 1 32` of the compiled `condReluOrPassFp32Rdna3` (class W). -/
theorem condReluOrPassFp32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.condReluOrPassFp32Rdna3HK).inflightCheck 1 32 = true := by
  decide +kernel

-- Class S (multi-wave scalar)

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 4 32` of the compiled `multiWaveFmaReduceRdna3` (class S). -/
theorem multiWaveFmaReduceRdna3_gInflightCheck : (lowerHKernel OpLean.High.Examples.multiWaveFmaReduceRdna3HK).inflightCheck 4 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 2 32` of the compiled `expSumNorm64Wg2Fp32Rdna3` (class S). -/
theorem expSumNorm64Wg2Fp32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.expSumNorm64Wg2Fp32Rdna3HK).inflightCheck 2 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 4 32` of the compiled `expSumNorm128Wg4Fp32Rdna3` (class S). -/
theorem expSumNorm128Wg4Fp32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.expSumNorm128Wg4Fp32Rdna3HK).inflightCheck 4 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 2 32` of the compiled `rmsVarNorm64Wg2Fp32Rdna3` (class S). -/
theorem rmsVarNorm64Wg2Fp32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.rmsVarNorm64Wg2Fp32Rdna3HK).inflightCheck 2 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 4 32` of the compiled `rmsVarNorm128Wg4Fp32Rdna3` (class S). -/
theorem rmsVarNorm128Wg4Fp32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.rmsVarNorm128Wg4Fp32Rdna3HK).inflightCheck 4 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 2 32` of the compiled `layerNormCore64Wg2Fp32Rdna3` (class S). -/
theorem layerNormCore64Wg2Fp32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.layerNormCore64Wg2Fp32Rdna3HK).inflightCheck 2 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 2 32` of the compiled `residualRmsVarNorm64Wg2Fp32Rdna3` (class S). -/
theorem residualRmsVarNorm64Wg2Fp32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.residualRmsVarNorm64Wg2Fp32Rdna3HK).inflightCheck 2 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 8 32` of the compiled `l2EnergyNorm256Wg8Fp32Rdna3` (class S). -/
theorem l2EnergyNorm256Wg8Fp32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.l2EnergyNorm256Wg8Fp32Rdna3HK).inflightCheck 8 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 2 32` of the compiled `wg2WaveAddU32Rdna3` (class S). -/
theorem wg2WaveAddU32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.wg2WaveAddU32Rdna3HK).inflightCheck 2 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 4 32` of the compiled `wg4WaveBiasReluFp32Rdna3` (class S). -/
theorem wg4WaveBiasReluFp32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.wg4WaveBiasReluFp32Rdna3HK).inflightCheck 4 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 8 32` of the compiled `wg8WaveAxpyFp32Rdna3` (class S). -/
theorem wg8WaveAxpyFp32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.wg8WaveAxpyFp32Rdna3HK).inflightCheck 8 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 2 32` of the compiled `wg2WaveSumReduceU32Rdna3` (class S). -/
theorem wg2WaveSumReduceU32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.wg2WaveSumReduceU32Rdna3HK).inflightCheck 2 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 4 32` of the compiled `wg4WaveDotReduceU32Rdna3` (class S). -/
theorem wg4WaveDotReduceU32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.wg4WaveDotReduceU32Rdna3HK).inflightCheck 4 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 4 32` of the compiled `wg4WaveCondReduceU32Rdna3` (class S). -/
theorem wg4WaveCondReduceU32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.wg4WaveCondReduceU32Rdna3HK).inflightCheck 4 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 8 32` of the compiled `wg8WaveSumReduceU32Rdna3` (class S). -/
theorem wg8WaveSumReduceU32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.wg8WaveSumReduceU32Rdna3HK).inflightCheck 8 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 8 32` of the compiled `wg8WaveCondDotOrSumFp32Rdna3` (class S). -/
theorem wg8WaveCondDotOrSumFp32Rdna3_gInflightCheck : (lowerHKernel OpLean.High.Suite.wg8WaveCondDotOrSumFp32Rdna3HK).inflightCheck 8 32 = true := by
  decide +kernel

-- Class L (low-level `VerifiedKernel`s, gfx1100)

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 1 32` of the low-level `OpLean.Examples.AllReduceRdna3.verified` (class L). -/
theorem allReduceRdna3_gInflightCheck : OpLean.Examples.AllReduceRdna3.verified.kernel.inflightCheck 1 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 1 32` of the low-level `OpLean.Examples.SwizzledTransposeRdna3.verified` (class L). -/
theorem swizzledTransposeRdna3_gInflightCheck : OpLean.Examples.SwizzledTransposeRdna3.verified.kernel.inflightCheck 1 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 1 32` of the low-level `OpLean.Examples.WmmaGemmRdna3.verified` (class L). -/
theorem wmmaGemmRdna3_gInflightCheck : OpLean.Examples.WmmaGemmRdna3.verified.kernel.inflightCheck 1 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 1 32` of the low-level `OpLean.Examples.TiledWmmaGemmRdna3.verified` (class L). -/
theorem tiledWmmaGemmRdna3_gInflightCheck : OpLean.Examples.TiledWmmaGemmRdna3.verified.kernel.inflightCheck 1 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 8 32` of the low-level `OpLean.Examples.IndustrialWmmaGemmRdna3.verified` (class L). -/
theorem industrialWmmaGemmRdna3_gInflightCheck : OpLean.Examples.IndustrialWmmaGemmRdna3.verified.kernel.inflightCheck 8 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 4 32` of the low-level `OpLean.Examples.SwizzledTransposeMultiWaveRdna3.verified` (class L). -/
theorem swizzledTranspose64Rdna3_gInflightCheck : OpLean.Examples.SwizzledTransposeMultiWaveRdna3.verified.kernel.inflightCheck 4 32 = true := by
  decide +kernel

set_option maxRecDepth 16384 in
/-- `GKernel.inflightCheck 4 32` of the low-level `OpLean.Examples.FusedFmaReduceRdna3.verified` (class L). -/
theorem fusedFmaReduceRdna3_gInflightCheck : OpLean.Examples.FusedFmaReduceRdna3.verified.kernel.inflightCheck 4 32 = true := by
  decide +kernel

end OpLean.High
