/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Grid.GridGemm
public import OpLean.Grid.GridLane

/-!
# Pointer provenance for the whole catalogue (`OpLean.Grid.GridProvAll`)

`ptrProvCheck` holds (by `decide +kernel` on the emitted program) for the 22 catalogue kernels not
covered by `OpLean.Grid.GridGemm` / `OpLean.Grid.GridLane`, so the footprint-confinement hypothesis
`hConf` of `inflightGrid_sound_of_confined` is discharged for **all 58** catalogue kernels
(`ptrProvCheck_catalogue`). For these 22 kernels the whole-grid theorem is available through
`vkGrid_sound` once a tile and the per-workgroup frame are supplied; their whole-grid instances are
not stated here (their per-workgroup theorems use other tile shapes: 64-tile and integer-WMMA
GEMMs, FlashAttention, LLM lane kernels stated as whole-HBM denotations, low-level `roof_kernel`
examples).
-/

@[expose] public section

namespace OpLean.Grid

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High
open OpLean.High.Examples
open OpLean.High.Suite

theorem multiWaveWmmaGemm64Rdna3_ptrProv : ptrProvCheck multiWaveWmmaGemm64Rdna3Verified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 20⟩ = true := by
  decide +kernel

theorem multiWaveWmmaGemm128Rdna3_ptrProv : ptrProvCheck multiWaveWmmaGemm128Rdna3Verified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 20⟩ = true := by
  decide +kernel

theorem gemm128Ablation2x4Unhoisted_ptrProv : ptrProvCheck gemm128Ablation2x4UnhoistedVerified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 20⟩ = true := by
  decide +kernel

theorem flashAttn2Rdna3_ptrProv : ptrProvCheck flashAttn2Rdna3Verified.emitted ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 124⟩ = true := by
  decide +kernel

theorem doubleBufWmmaGemmRdna3_ptrProv : ptrProvCheck doubleBufWmmaGemmRdna3Verified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 20⟩ = true := by
  decide +kernel

theorem predicatedTailReduceRdna3_ptrProv : ptrProvCheck predicatedTailReduceRdna3Verified.emitted ⟨[(4, 0)], [(6, 8)], 16⟩ = true := by
  decide +kernel

theorem multiWaveFmaReduceRdna3_ptrProv : ptrProvCheck multiWaveFmaReduceRdna3Verified.emitted ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 20⟩ = true := by
  decide +kernel

theorem allReduceRdna3_ptrProv : ptrProvCheck OpLean.Examples.AllReduceRdna3.verified.emitted ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 14⟩ = true := by
  decide +kernel

theorem swizzledTransposeRdna3_ptrProv : ptrProvCheck OpLean.Examples.SwizzledTransposeRdna3.verified.emitted ⟨[(4, 0)], [(6, 8)], 12⟩ = true := by
  decide +kernel

theorem wmmaGemmRdna3_ptrProv : ptrProvCheck OpLean.Examples.WmmaGemmRdna3.verified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 8⟩ = true := by
  decide +kernel

theorem tiledWmmaGemmRdna3_ptrProv : ptrProvCheck OpLean.Examples.TiledWmmaGemmRdna3.verified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ = true := by
  decide +kernel

theorem fusedFmaReduceRdna3_ptrProv : ptrProvCheck OpLean.Examples.FusedFmaReduceRdna3.verified.emitted ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 14⟩ = true := by
  decide +kernel

theorem swizzledTranspose64Rdna3_ptrProv : ptrProvCheck OpLean.Examples.SwizzledTransposeMultiWaveRdna3.verified.emitted ⟨[(4, 0)], [(6, 8)], 12⟩ = true := by
  decide +kernel

theorem industrialWmmaGemmRdna3_ptrProv : ptrProvCheck OpLean.Examples.IndustrialWmmaGemmRdna3.verified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ = true := by
  decide +kernel

theorem packBf16_ptrProv : ptrProvCheck OpLean.Llm.packBf16Verified.emitted ⟨[(4, 0)], [(6, 8)], 24⟩ = true := by
  decide +kernel

theorem swiglu_ptrProv : ptrProvCheck OpLean.Llm.swigluVerified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 30⟩ = true := by
  decide +kernel

theorem rope_ptrProv : ptrProvCheck OpLean.Llm.ropeVerified.emitted ⟨[(4, 0), (6, 8)], [(8, 16)], 28⟩ = true := by
  decide +kernel

theorem resRmsNormC2_ptrProv : ptrProvCheck OpLean.Llm.resRmsNormC2Verified.emitted ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24), (12, 32)], 38⟩ = true := by
  decide +kernel

theorem resRmsNormC10_ptrProv : ptrProvCheck OpLean.Llm.resRmsNormC10Verified.emitted ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24), (12, 32)], 38⟩ = true := by
  decide +kernel

theorem causalSoftmaxC2_ptrProv : ptrProvCheck OpLean.Llm.causalSoftmaxC2Verified.emitted ⟨[(4, 0)], [(6, 8)], 32⟩ = true := by
  decide +kernel

theorem causalSoftmaxC4_ptrProv : ptrProvCheck OpLean.Llm.causalSoftmaxC4Verified.emitted ⟨[(4, 0)], [(6, 8)], 32⟩ = true := by
  decide +kernel

theorem causalSoftmaxC8_ptrProv : ptrProvCheck OpLean.Llm.causalSoftmaxC8Verified.emitted ⟨[(4, 0)], [(6, 8)], 32⟩ = true := by
  decide +kernel

/-- **Every one of the 58 catalogue kernels passes the pointer-provenance check** (hence satisfies
footprint confinement at every state reachable in isolation, `ptrProv_fpConfined`). -/
theorem ptrProvCheck_catalogue :
    ∀ e ∈ gfx1100VerifiedCatalog, ∃ sp : PtrProvSpec, ptrProvCheck e.2.2.emitted sp = true := by
  intro e he
  simp only [gfx1100VerifiedCatalog, List.mem_cons, List.not_mem_nil, or_false] at he
  rcases he with
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · exact ⟨_, gemm128Ablation2x4Hoisted1Deep_ptrProv⟩
  · exact ⟨_, multiWaveWmmaGemm128FastRdna3_ptrProv⟩
  · exact ⟨_, multiWaveWmmaGemm128ReluRdna3_ptrProv⟩
  · exact ⟨_, multiWaveWmmaGemm128ScaleRdna3_ptrProv⟩
  · exact ⟨_, multiWaveWmmaGemm128BiasAddRdna3_ptrProv⟩
  · exact ⟨_, multiWaveWmmaGemm128ScaleReluRdna3_ptrProv⟩
  · exact ⟨_, multiWaveWmmaGemm128AffineRdna3_ptrProv⟩
  · exact ⟨_, multiWaveWmmaGemm128AffineReluRdna3_ptrProv⟩
  · exact ⟨_, multiWaveWmmaGemm128Exp2Rdna3_ptrProv⟩
  · exact ⟨_, multiWaveWmmaGemm128SquareRdna3_ptrProv⟩
  · exact ⟨_, multiWaveWmmaGemm128ClampLowRdna3_ptrProv⟩
  · exact ⟨_, multiWaveWmmaGemm64Rdna3_ptrProv⟩
  · exact ⟨_, multiWaveWmmaGemm128Rdna3_ptrProv⟩
  · exact ⟨_, gemm128Ablation2x4Unhoisted_ptrProv⟩
  · exact ⟨_, flashAttn2Rdna3_ptrProv⟩
  · exact ⟨_, doubleBufWmmaGemmRdna3_ptrProv⟩
  · exact ⟨_, predicatedTailReduceRdna3_ptrProv⟩
  · exact ⟨_, dualPathReduceRdna3_ptrProv⟩
  · exact ⟨_, expSumNorm32Fp32Rdna3_ptrProv⟩
  · exact ⟨_, tailVecAddU32Rdna3_ptrProv⟩
  · exact ⟨_, tailFmaAxpyFp32Rdna3_ptrProv⟩
  · exact ⟨_, tailBiasReluFp32Rdna3_ptrProv⟩
  · exact ⟨_, tailDotReduceU32Rdna3_ptrProv⟩
  · exact ⟨_, condAddOrMulU32Rdna3_ptrProv⟩
  · exact ⟨_, condFaddOrFsubFp32Rdna3_ptrProv⟩
  · exact ⟨_, condFmaOrFmulFp32Rdna3_ptrProv⟩
  · exact ⟨_, condReluOrPassFp32Rdna3_ptrProv⟩
  · exact ⟨_, multiWaveFmaReduceRdna3_ptrProv⟩
  · exact ⟨_, expSumNorm64Wg2Fp32Rdna3_ptrProv⟩
  · exact ⟨_, expSumNorm128Wg4Fp32Rdna3_ptrProv⟩
  · exact ⟨_, rmsVarNorm64Wg2Fp32Rdna3_ptrProv⟩
  · exact ⟨_, rmsVarNorm128Wg4Fp32Rdna3_ptrProv⟩
  · exact ⟨_, layerNormCore64Wg2Fp32Rdna3_ptrProv⟩
  · exact ⟨_, residualRmsVarNorm64Wg2Fp32Rdna3_ptrProv⟩
  · exact ⟨_, l2EnergyNorm256Wg8Fp32Rdna3_ptrProv⟩
  · exact ⟨_, wg2WaveAddU32Rdna3_ptrProv⟩
  · exact ⟨_, wg4WaveBiasReluFp32Rdna3_ptrProv⟩
  · exact ⟨_, wg8WaveAxpyFp32Rdna3_ptrProv⟩
  · exact ⟨_, wg2WaveSumReduceU32Rdna3_ptrProv⟩
  · exact ⟨_, wg4WaveDotReduceU32Rdna3_ptrProv⟩
  · exact ⟨_, wg4WaveCondReduceU32Rdna3_ptrProv⟩
  · exact ⟨_, wg8WaveSumReduceU32Rdna3_ptrProv⟩
  · exact ⟨_, wg8WaveCondDotOrSumFp32Rdna3_ptrProv⟩
  · exact ⟨_, allReduceRdna3_ptrProv⟩
  · exact ⟨_, swizzledTransposeRdna3_ptrProv⟩
  · exact ⟨_, wmmaGemmRdna3_ptrProv⟩
  · exact ⟨_, tiledWmmaGemmRdna3_ptrProv⟩
  · exact ⟨_, fusedFmaReduceRdna3_ptrProv⟩
  · exact ⟨_, swizzledTranspose64Rdna3_ptrProv⟩
  · exact ⟨_, industrialWmmaGemmRdna3_ptrProv⟩
  · exact ⟨_, packBf16_ptrProv⟩
  · exact ⟨_, swiglu_ptrProv⟩
  · exact ⟨_, rope_ptrProv⟩
  · exact ⟨_, resRmsNormC2_ptrProv⟩
  · exact ⟨_, resRmsNormC10_ptrProv⟩
  · exact ⟨_, causalSoftmaxC2_ptrProv⟩
  · exact ⟨_, causalSoftmaxC4_ptrProv⟩
  · exact ⟨_, causalSoftmaxC8_ptrProv⟩

end OpLean.Grid
