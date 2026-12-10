/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.IR.Theorem
public import OpLean.Examples.Language.UnifiedCatalog

/-!
# The catalogue through the single IR theorem (`OpLean.Examples.IR.IRCatalog`)

All 43 `StrongIR` (`HKernel`) binaries of the 58-kernel `gfx1100` catalogue are IR programs that
pass the decidable gates `IR.Gates`, so the ONE theorem `HKernel.compile_sound` gives each of them
the end-to-end statement w.r.t. the reference interpreter `HStmt.run` (`irCatalog_sound`):

* multi-wave matrix fragment (15): the 2 one-deep and 10 fused `128×128` GEMMs, the unhoisted
  `64×64` (4 waves) and `128×128` (8 waves) GEMMs, FlashAttention-2 (4 waves);
* single-wave matrix fragment (1): the double-buffered WMMA GEMM;
* multi-wave scalar fragment (16) and single-wave scalar fragment (11).

The four kernels stage 1 could not express (gemm64, gemm128 unhoisted, FlashAttention-2,
double-buffered WMMA GEMM) are included. The 8 LLM kernels are Lane-DSL (`LStmt`) programs, not
`HStmt`; they stay covered by the stage-1 `lane` front-end (`unifiedCatalog_sound`). The 7
low-level `roof_kernel` kernels are outside both front-ends.

Race freedom: every entry is admitted by the transitional class-specific race checks inside
`IR.Gates` (`laneAsyncCheck` for the multi-wave scalar class, `HKernel.inflightCheck` /
`cfgAsyncCheckG`+`crossCheck` for the multi-wave matrix class; single-wave classes need none).
-/

@[expose] public section

namespace OpLean.Examples.IR

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Auto OpLean.High.Suite OpLean.High.Examples
open OpLean.Compiler.Language OpLean.Compiler.IR OpLean.Examples.Language OpLean.High.CrossCertsU

set_option linter.concreteInstances false

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- Stage-1 gates imply IR gates
-- ===========================================================================

theorem defUse_of_vk {vk : VerifiedKernel} {hk : HKernel} (hVk : vk.kernel = lowerHKernel hk)
    (h : vk.defUseOk = true) : progDefUseOk (compileKernel (lowerHKernel hk)) = true := by
  have h' : progDefUseOk (compileKernel vk.kernel) = true := h
  rwa [hVk] at h'

theorem irGates_of_tileWg {hk : HKernel} {nw : Nat} {vk : VerifiedKernel}
    (hc : classify hk nw = some .scalarWg) (hVk : vk.kernel = lowerHKernel hk)
    (hG : (KernelAst.tileWg hk nw).Gates vk) : Gates hk nw := by
  obtain ⟨_, hI, hC, hDU⟩ := hG
  refine ⟨defUse_of_vk hVk hDU, ?_⟩
  rw [hc]
  exact ⟨hVk ▸ hI, hC⟩

theorem irGates_of_tileWave {hk : HKernel} {vk : VerifiedKernel}
    (hc : classify hk 1 = some .scalarWave) (hVk : vk.kernel = lowerHKernel hk)
    (hG : (KernelAst.tileWave hk).Gates vk) : Gates hk 1 := by
  obtain ⟨_, hW, hwf, hI, hDU⟩ := hG
  refine ⟨defUse_of_vk hVk hDU, ?_⟩
  rw [hc]
  exact ⟨hW, hwf, hVk ▸ hI⟩

theorem irGates_of_gemmFast {n gn : String} {ps : List String} {epi : Option HStmt}
    {vk : VerifiedKernel}
    (hc : classify (mkFastGemm128HK n gn ps epi) 8 = some .matWg)
    (hVk : vk.kernel = lowerHKernel (mkFastGemm128HK n gn ps epi))
    (hG : (KernelAst.gemmFast n gn ps epi).Gates vk) : Gates (mkFastGemm128HK n gn ps epi) 8 := by
  obtain ⟨_, hI, hDU⟩ := hG
  refine ⟨defUse_of_vk hVk hDU, ?_⟩
  rw [hc]
  exact Or.inl hI

theorem irGates_of_gemm1Deep {n : String} {hoist : Option MatrixAddrHoistSpec} {vk : VerifiedKernel}
    (hc : classify (mkGemm128Ablation1DeepHK n hoist) 8 = some .matWg)
    (hVk : vk.kernel = lowerHKernel (mkGemm128Ablation1DeepHK n hoist))
    (hG : (KernelAst.gemm1Deep n hoist).Gates vk) : Gates (mkGemm128Ablation1DeepHK n hoist) 8 := by
  obtain ⟨hMG, hDU⟩ := hG
  refine ⟨defUse_of_vk hVk hDU, ?_⟩
  rw [hc]
  exact hMG

-- ===========================================================================
-- Per-kernel facts (classification by kernel evaluation, stage-1 gates reused)
-- ===========================================================================

set_option maxRecDepth 100000 in
theorem gemm128Ablation2x4Hoisted1Deep_ir_classify : classify (KernelAst.toHKernel (.gemm1Deep "gemm128_ablation_2x4_hoisted_1deep" gemm128Ablation2x4Hoisted1DeepHK.hoistMatrixAddrs)) 8 = some .matWg := by decide +kernel

theorem gemm128Ablation2x4Hoisted1Deep_ir_compile : gemm128Ablation2x4Hoisted1DeepVerified.kernel = lowerHKernel (KernelAst.toHKernel (.gemm1Deep "gemm128_ablation_2x4_hoisted_1deep" gemm128Ablation2x4Hoisted1DeepHK.hoistMatrixAddrs)) :=
  gemm128Ablation2x4Hoisted1Deep_unified_compile

theorem gemm128Ablation2x4Hoisted1Deep_ir_gates : Gates (KernelAst.toHKernel (.gemm1Deep "gemm128_ablation_2x4_hoisted_1deep" gemm128Ablation2x4Hoisted1DeepHK.hoistMatrixAddrs)) 8 :=
  irGates_of_gemm1Deep gemm128Ablation2x4Hoisted1Deep_ir_classify gemm128Ablation2x4Hoisted1Deep_ir_compile gemm128Ablation2x4Hoisted1Deep_unified_gates

set_option maxRecDepth 100000 in
theorem gemm128Ablation2x4Unhoisted_ir_classify : classify (KernelAst.toHKernel (.gemm1Deep "gemm128_ablation_2x4_unhoisted" none)) 8 = some .matWg := by decide +kernel

theorem gemm128Ablation2x4Unhoisted_ir_compile : gemm128Ablation2x4UnhoistedVerified.kernel = lowerHKernel (KernelAst.toHKernel (.gemm1Deep "gemm128_ablation_2x4_unhoisted" none)) :=
  gemm128Ablation2x4Unhoisted_unified_compile

theorem gemm128Ablation2x4Unhoisted_ir_gates : Gates (KernelAst.toHKernel (.gemm1Deep "gemm128_ablation_2x4_unhoisted" none)) 8 :=
  irGates_of_gemm1Deep gemm128Ablation2x4Unhoisted_ir_classify gemm128Ablation2x4Unhoisted_ir_compile gemm128Ablation2x4Unhoisted_unified_gates

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128FastRdna3_ir_classify : classify (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_fast_rdna3" "mw128_fast_wmma_gemm_grid" [] none)) 8 = some .matWg := by decide +kernel

theorem multiWaveWmmaGemm128FastRdna3_ir_compile : multiWaveWmmaGemm128FastRdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_fast_rdna3" "mw128_fast_wmma_gemm_grid" [] none)) :=
  multiWaveWmmaGemm128FastRdna3_unified_compile

theorem multiWaveWmmaGemm128FastRdna3_ir_gates : Gates (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_fast_rdna3" "mw128_fast_wmma_gemm_grid" [] none)) 8 :=
  irGates_of_gemmFast multiWaveWmmaGemm128FastRdna3_ir_classify multiWaveWmmaGemm128FastRdna3_ir_compile multiWaveWmmaGemm128FastRdna3_unified_gates

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128ReluRdna3_ir_classify : classify (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_relu_rdna3" "mw128_relu_wmma_gemm_grid" [] (some mw128ReluEpilogue))) 8 = some .matWg := by decide +kernel

theorem multiWaveWmmaGemm128ReluRdna3_ir_compile : multiWaveWmmaGemm128ReluRdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_relu_rdna3" "mw128_relu_wmma_gemm_grid" [] (some mw128ReluEpilogue))) :=
  multiWaveWmmaGemm128ReluRdna3_unified_compile

theorem multiWaveWmmaGemm128ReluRdna3_ir_gates : Gates (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_relu_rdna3" "mw128_relu_wmma_gemm_grid" [] (some mw128ReluEpilogue))) 8 :=
  irGates_of_gemmFast multiWaveWmmaGemm128ReluRdna3_ir_classify multiWaveWmmaGemm128ReluRdna3_ir_compile multiWaveWmmaGemm128ReluRdna3_unified_gates

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128ScaleRdna3_ir_classify : classify (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_scale_rdna3" "mw128_scale_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleEpilogue))) 8 = some .matWg := by decide +kernel

theorem multiWaveWmmaGemm128ScaleRdna3_ir_compile : multiWaveWmmaGemm128ScaleRdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_scale_rdna3" "mw128_scale_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleEpilogue))) :=
  multiWaveWmmaGemm128ScaleRdna3_unified_compile

theorem multiWaveWmmaGemm128ScaleRdna3_ir_gates : Gates (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_scale_rdna3" "mw128_scale_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleEpilogue))) 8 :=
  irGates_of_gemmFast multiWaveWmmaGemm128ScaleRdna3_ir_classify multiWaveWmmaGemm128ScaleRdna3_ir_compile multiWaveWmmaGemm128ScaleRdna3_unified_gates

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128BiasAddRdna3_ir_classify : classify (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_bias_add_rdna3" "mw128_bias_add_wmma_gemm_grid" ["BETA"] (some mw128BiasAddEpilogue))) 8 = some .matWg := by decide +kernel

theorem multiWaveWmmaGemm128BiasAddRdna3_ir_compile : multiWaveWmmaGemm128BiasAddRdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_bias_add_rdna3" "mw128_bias_add_wmma_gemm_grid" ["BETA"] (some mw128BiasAddEpilogue))) :=
  multiWaveWmmaGemm128BiasAddRdna3_unified_compile

theorem multiWaveWmmaGemm128BiasAddRdna3_ir_gates : Gates (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_bias_add_rdna3" "mw128_bias_add_wmma_gemm_grid" ["BETA"] (some mw128BiasAddEpilogue))) 8 :=
  irGates_of_gemmFast multiWaveWmmaGemm128BiasAddRdna3_ir_classify multiWaveWmmaGemm128BiasAddRdna3_ir_compile multiWaveWmmaGemm128BiasAddRdna3_unified_gates

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128ScaleReluRdna3_ir_classify : classify (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_scale_relu_rdna3" "mw128_scale_relu_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleReluEpilogue))) 8 = some .matWg := by decide +kernel

theorem multiWaveWmmaGemm128ScaleReluRdna3_ir_compile : multiWaveWmmaGemm128ScaleReluRdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_scale_relu_rdna3" "mw128_scale_relu_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleReluEpilogue))) :=
  multiWaveWmmaGemm128ScaleReluRdna3_unified_compile

theorem multiWaveWmmaGemm128ScaleReluRdna3_ir_gates : Gates (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_scale_relu_rdna3" "mw128_scale_relu_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleReluEpilogue))) 8 :=
  irGates_of_gemmFast multiWaveWmmaGemm128ScaleReluRdna3_ir_classify multiWaveWmmaGemm128ScaleReluRdna3_ir_compile multiWaveWmmaGemm128ScaleReluRdna3_unified_gates

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128AffineRdna3_ir_classify : classify (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_affine_rdna3" "mw128_affine_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineEpilogue))) 8 = some .matWg := by decide +kernel

theorem multiWaveWmmaGemm128AffineRdna3_ir_compile : multiWaveWmmaGemm128AffineRdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_affine_rdna3" "mw128_affine_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineEpilogue))) :=
  multiWaveWmmaGemm128AffineRdna3_unified_compile

theorem multiWaveWmmaGemm128AffineRdna3_ir_gates : Gates (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_affine_rdna3" "mw128_affine_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineEpilogue))) 8 :=
  irGates_of_gemmFast multiWaveWmmaGemm128AffineRdna3_ir_classify multiWaveWmmaGemm128AffineRdna3_ir_compile multiWaveWmmaGemm128AffineRdna3_unified_gates

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128AffineReluRdna3_ir_classify : classify (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_affine_relu_rdna3" "mw128_affine_relu_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineReluEpilogue))) 8 = some .matWg := by decide +kernel

theorem multiWaveWmmaGemm128AffineReluRdna3_ir_compile : multiWaveWmmaGemm128AffineReluRdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_affine_relu_rdna3" "mw128_affine_relu_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineReluEpilogue))) :=
  multiWaveWmmaGemm128AffineReluRdna3_unified_compile

theorem multiWaveWmmaGemm128AffineReluRdna3_ir_gates : Gates (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_affine_relu_rdna3" "mw128_affine_relu_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineReluEpilogue))) 8 :=
  irGates_of_gemmFast multiWaveWmmaGemm128AffineReluRdna3_ir_classify multiWaveWmmaGemm128AffineReluRdna3_ir_compile multiWaveWmmaGemm128AffineReluRdna3_unified_gates

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128Exp2Rdna3_ir_classify : classify (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_exp2_rdna3" "mw128_exp2_wmma_gemm_grid" [] (some mw128Exp2Epilogue))) 8 = some .matWg := by decide +kernel

theorem multiWaveWmmaGemm128Exp2Rdna3_ir_compile : multiWaveWmmaGemm128Exp2Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_exp2_rdna3" "mw128_exp2_wmma_gemm_grid" [] (some mw128Exp2Epilogue))) :=
  multiWaveWmmaGemm128Exp2Rdna3_unified_compile

theorem multiWaveWmmaGemm128Exp2Rdna3_ir_gates : Gates (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_exp2_rdna3" "mw128_exp2_wmma_gemm_grid" [] (some mw128Exp2Epilogue))) 8 :=
  irGates_of_gemmFast multiWaveWmmaGemm128Exp2Rdna3_ir_classify multiWaveWmmaGemm128Exp2Rdna3_ir_compile multiWaveWmmaGemm128Exp2Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128SquareRdna3_ir_classify : classify (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_square_rdna3" "mw128_square_wmma_gemm_grid" [] (some mw128SquareEpilogue))) 8 = some .matWg := by decide +kernel

theorem multiWaveWmmaGemm128SquareRdna3_ir_compile : multiWaveWmmaGemm128SquareRdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_square_rdna3" "mw128_square_wmma_gemm_grid" [] (some mw128SquareEpilogue))) :=
  multiWaveWmmaGemm128SquareRdna3_unified_compile

theorem multiWaveWmmaGemm128SquareRdna3_ir_gates : Gates (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_square_rdna3" "mw128_square_wmma_gemm_grid" [] (some mw128SquareEpilogue))) 8 :=
  irGates_of_gemmFast multiWaveWmmaGemm128SquareRdna3_ir_classify multiWaveWmmaGemm128SquareRdna3_ir_compile multiWaveWmmaGemm128SquareRdna3_unified_gates

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128ClampLowRdna3_ir_classify : classify (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_clamp_low_rdna3" "mw128_clamp_low_wmma_gemm_grid" ["LO"] (some mw128ClampLowEpilogue))) 8 = some .matWg := by decide +kernel

theorem multiWaveWmmaGemm128ClampLowRdna3_ir_compile : multiWaveWmmaGemm128ClampLowRdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_clamp_low_rdna3" "mw128_clamp_low_wmma_gemm_grid" ["LO"] (some mw128ClampLowEpilogue))) :=
  multiWaveWmmaGemm128ClampLowRdna3_unified_compile

theorem multiWaveWmmaGemm128ClampLowRdna3_ir_gates : Gates (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_clamp_low_rdna3" "mw128_clamp_low_wmma_gemm_grid" ["LO"] (some mw128ClampLowEpilogue))) 8 :=
  irGates_of_gemmFast multiWaveWmmaGemm128ClampLowRdna3_ir_classify multiWaveWmmaGemm128ClampLowRdna3_ir_compile multiWaveWmmaGemm128ClampLowRdna3_unified_gates

set_option maxRecDepth 100000 in
theorem predicatedTailReduceRdna3_ir_classify : classify (KernelAst.toHKernel (.tileWave predicatedTailReduceRdna3HK)) 1 = some .scalarWave := by decide +kernel

theorem predicatedTailReduceRdna3_ir_compile : predicatedTailReduceRdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWave predicatedTailReduceRdna3HK)) :=
  predicatedTailReduceRdna3_unified_compile

theorem predicatedTailReduceRdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWave predicatedTailReduceRdna3HK)) 1 :=
  irGates_of_tileWave predicatedTailReduceRdna3_ir_classify predicatedTailReduceRdna3_ir_compile predicatedTailReduceRdna3_unified_gates

set_option maxRecDepth 100000 in
theorem dualPathReduceRdna3_ir_classify : classify (KernelAst.toHKernel (.tileWave dualPathReduceRdna3HK)) 1 = some .scalarWave := by decide +kernel

theorem dualPathReduceRdna3_ir_compile : dualPathReduceRdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWave dualPathReduceRdna3HK)) :=
  dualPathReduceRdna3_unified_compile

theorem dualPathReduceRdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWave dualPathReduceRdna3HK)) 1 :=
  irGates_of_tileWave dualPathReduceRdna3_ir_classify dualPathReduceRdna3_ir_compile dualPathReduceRdna3_unified_gates

set_option maxRecDepth 100000 in
theorem expSumNorm32Fp32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWave expSumNorm32Fp32Rdna3HK)) 1 = some .scalarWave := by decide +kernel

theorem expSumNorm32Fp32Rdna3_ir_compile : expSumNorm32Fp32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWave expSumNorm32Fp32Rdna3HK)) :=
  expSumNorm32Fp32Rdna3_unified_compile

theorem expSumNorm32Fp32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWave expSumNorm32Fp32Rdna3HK)) 1 :=
  irGates_of_tileWave expSumNorm32Fp32Rdna3_ir_classify expSumNorm32Fp32Rdna3_ir_compile expSumNorm32Fp32Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem tailVecAddU32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWave tailVecAddU32Rdna3HK)) 1 = some .scalarWave := by decide +kernel

theorem tailVecAddU32Rdna3_ir_compile : tailVecAddU32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWave tailVecAddU32Rdna3HK)) :=
  tailVecAddU32Rdna3_unified_compile

theorem tailVecAddU32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWave tailVecAddU32Rdna3HK)) 1 :=
  irGates_of_tileWave tailVecAddU32Rdna3_ir_classify tailVecAddU32Rdna3_ir_compile tailVecAddU32Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem tailFmaAxpyFp32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWave tailFmaAxpyFp32Rdna3HK)) 1 = some .scalarWave := by decide +kernel

theorem tailFmaAxpyFp32Rdna3_ir_compile : tailFmaAxpyFp32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWave tailFmaAxpyFp32Rdna3HK)) :=
  tailFmaAxpyFp32Rdna3_unified_compile

theorem tailFmaAxpyFp32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWave tailFmaAxpyFp32Rdna3HK)) 1 :=
  irGates_of_tileWave tailFmaAxpyFp32Rdna3_ir_classify tailFmaAxpyFp32Rdna3_ir_compile tailFmaAxpyFp32Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem tailBiasReluFp32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWave tailBiasReluFp32Rdna3HK)) 1 = some .scalarWave := by decide +kernel

theorem tailBiasReluFp32Rdna3_ir_compile : tailBiasReluFp32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWave tailBiasReluFp32Rdna3HK)) :=
  tailBiasReluFp32Rdna3_unified_compile

theorem tailBiasReluFp32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWave tailBiasReluFp32Rdna3HK)) 1 :=
  irGates_of_tileWave tailBiasReluFp32Rdna3_ir_classify tailBiasReluFp32Rdna3_ir_compile tailBiasReluFp32Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem tailDotReduceU32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWave tailDotReduceU32Rdna3HK)) 1 = some .scalarWave := by decide +kernel

theorem tailDotReduceU32Rdna3_ir_compile : tailDotReduceU32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWave tailDotReduceU32Rdna3HK)) :=
  tailDotReduceU32Rdna3_unified_compile

theorem tailDotReduceU32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWave tailDotReduceU32Rdna3HK)) 1 :=
  irGates_of_tileWave tailDotReduceU32Rdna3_ir_classify tailDotReduceU32Rdna3_ir_compile tailDotReduceU32Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem condAddOrMulU32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWave condAddOrMulU32Rdna3HK)) 1 = some .scalarWave := by decide +kernel

theorem condAddOrMulU32Rdna3_ir_compile : condAddOrMulU32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWave condAddOrMulU32Rdna3HK)) :=
  condAddOrMulU32Rdna3_unified_compile

theorem condAddOrMulU32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWave condAddOrMulU32Rdna3HK)) 1 :=
  irGates_of_tileWave condAddOrMulU32Rdna3_ir_classify condAddOrMulU32Rdna3_ir_compile condAddOrMulU32Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem condFaddOrFsubFp32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWave condFaddOrFsubFp32Rdna3HK)) 1 = some .scalarWave := by decide +kernel

theorem condFaddOrFsubFp32Rdna3_ir_compile : condFaddOrFsubFp32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWave condFaddOrFsubFp32Rdna3HK)) :=
  condFaddOrFsubFp32Rdna3_unified_compile

theorem condFaddOrFsubFp32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWave condFaddOrFsubFp32Rdna3HK)) 1 :=
  irGates_of_tileWave condFaddOrFsubFp32Rdna3_ir_classify condFaddOrFsubFp32Rdna3_ir_compile condFaddOrFsubFp32Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem condFmaOrFmulFp32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWave condFmaOrFmulFp32Rdna3HK)) 1 = some .scalarWave := by decide +kernel

theorem condFmaOrFmulFp32Rdna3_ir_compile : condFmaOrFmulFp32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWave condFmaOrFmulFp32Rdna3HK)) :=
  condFmaOrFmulFp32Rdna3_unified_compile

theorem condFmaOrFmulFp32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWave condFmaOrFmulFp32Rdna3HK)) 1 :=
  irGates_of_tileWave condFmaOrFmulFp32Rdna3_ir_classify condFmaOrFmulFp32Rdna3_ir_compile condFmaOrFmulFp32Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem condReluOrPassFp32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWave condReluOrPassFp32Rdna3HK)) 1 = some .scalarWave := by decide +kernel

theorem condReluOrPassFp32Rdna3_ir_compile : condReluOrPassFp32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWave condReluOrPassFp32Rdna3HK)) :=
  condReluOrPassFp32Rdna3_unified_compile

theorem condReluOrPassFp32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWave condReluOrPassFp32Rdna3HK)) 1 :=
  irGates_of_tileWave condReluOrPassFp32Rdna3_ir_classify condReluOrPassFp32Rdna3_ir_compile condReluOrPassFp32Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem multiWaveFmaReduceRdna3_ir_classify : classify (KernelAst.toHKernel (.tileWg multiWaveFmaReduceRdna3HK 4)) 4 = some .scalarWg := by decide +kernel

theorem multiWaveFmaReduceRdna3_ir_compile : multiWaveFmaReduceRdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWg multiWaveFmaReduceRdna3HK 4)) :=
  multiWaveFmaReduceRdna3_unified_compile

theorem multiWaveFmaReduceRdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWg multiWaveFmaReduceRdna3HK 4)) 4 :=
  irGates_of_tileWg multiWaveFmaReduceRdna3_ir_classify multiWaveFmaReduceRdna3_ir_compile multiWaveFmaReduceRdna3_unified_gates

set_option maxRecDepth 100000 in
theorem expSumNorm64Wg2Fp32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWg expSumNorm64Wg2Fp32Rdna3HK 2)) 2 = some .scalarWg := by decide +kernel

theorem expSumNorm64Wg2Fp32Rdna3_ir_compile : expSumNorm64Wg2Fp32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWg expSumNorm64Wg2Fp32Rdna3HK 2)) :=
  expSumNorm64Wg2Fp32Rdna3_unified_compile

theorem expSumNorm64Wg2Fp32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWg expSumNorm64Wg2Fp32Rdna3HK 2)) 2 :=
  irGates_of_tileWg expSumNorm64Wg2Fp32Rdna3_ir_classify expSumNorm64Wg2Fp32Rdna3_ir_compile expSumNorm64Wg2Fp32Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem expSumNorm128Wg4Fp32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWg expSumNorm128Wg4Fp32Rdna3HK 4)) 4 = some .scalarWg := by decide +kernel

theorem expSumNorm128Wg4Fp32Rdna3_ir_compile : expSumNorm128Wg4Fp32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWg expSumNorm128Wg4Fp32Rdna3HK 4)) :=
  expSumNorm128Wg4Fp32Rdna3_unified_compile

theorem expSumNorm128Wg4Fp32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWg expSumNorm128Wg4Fp32Rdna3HK 4)) 4 :=
  irGates_of_tileWg expSumNorm128Wg4Fp32Rdna3_ir_classify expSumNorm128Wg4Fp32Rdna3_ir_compile expSumNorm128Wg4Fp32Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem rmsVarNorm64Wg2Fp32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWg rmsVarNorm64Wg2Fp32Rdna3HK 2)) 2 = some .scalarWg := by decide +kernel

theorem rmsVarNorm64Wg2Fp32Rdna3_ir_compile : rmsVarNorm64Wg2Fp32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWg rmsVarNorm64Wg2Fp32Rdna3HK 2)) :=
  rmsVarNorm64Wg2Fp32Rdna3_unified_compile

theorem rmsVarNorm64Wg2Fp32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWg rmsVarNorm64Wg2Fp32Rdna3HK 2)) 2 :=
  irGates_of_tileWg rmsVarNorm64Wg2Fp32Rdna3_ir_classify rmsVarNorm64Wg2Fp32Rdna3_ir_compile rmsVarNorm64Wg2Fp32Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem rmsVarNorm128Wg4Fp32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWg rmsVarNorm128Wg4Fp32Rdna3HK 4)) 4 = some .scalarWg := by decide +kernel

theorem rmsVarNorm128Wg4Fp32Rdna3_ir_compile : rmsVarNorm128Wg4Fp32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWg rmsVarNorm128Wg4Fp32Rdna3HK 4)) :=
  rmsVarNorm128Wg4Fp32Rdna3_unified_compile

theorem rmsVarNorm128Wg4Fp32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWg rmsVarNorm128Wg4Fp32Rdna3HK 4)) 4 :=
  irGates_of_tileWg rmsVarNorm128Wg4Fp32Rdna3_ir_classify rmsVarNorm128Wg4Fp32Rdna3_ir_compile rmsVarNorm128Wg4Fp32Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem layerNormCore64Wg2Fp32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWg layerNormCore64Wg2Fp32Rdna3HK 2)) 2 = some .scalarWg := by decide +kernel

theorem layerNormCore64Wg2Fp32Rdna3_ir_compile : layerNormCore64Wg2Fp32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWg layerNormCore64Wg2Fp32Rdna3HK 2)) :=
  layerNormCore64Wg2Fp32Rdna3_unified_compile

theorem layerNormCore64Wg2Fp32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWg layerNormCore64Wg2Fp32Rdna3HK 2)) 2 :=
  irGates_of_tileWg layerNormCore64Wg2Fp32Rdna3_ir_classify layerNormCore64Wg2Fp32Rdna3_ir_compile layerNormCore64Wg2Fp32Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem residualRmsVarNorm64Wg2Fp32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWg residualRmsVarNorm64Wg2Fp32Rdna3HK 2)) 2 = some .scalarWg := by decide +kernel

theorem residualRmsVarNorm64Wg2Fp32Rdna3_ir_compile : residualRmsVarNorm64Wg2Fp32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWg residualRmsVarNorm64Wg2Fp32Rdna3HK 2)) :=
  residualRmsVarNorm64Wg2Fp32Rdna3_unified_compile

theorem residualRmsVarNorm64Wg2Fp32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWg residualRmsVarNorm64Wg2Fp32Rdna3HK 2)) 2 :=
  irGates_of_tileWg residualRmsVarNorm64Wg2Fp32Rdna3_ir_classify residualRmsVarNorm64Wg2Fp32Rdna3_ir_compile residualRmsVarNorm64Wg2Fp32Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem l2EnergyNorm256Wg8Fp32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWg l2EnergyNorm256Wg8Fp32Rdna3HK 8)) 8 = some .scalarWg := by decide +kernel

theorem l2EnergyNorm256Wg8Fp32Rdna3_ir_compile : l2EnergyNorm256Wg8Fp32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWg l2EnergyNorm256Wg8Fp32Rdna3HK 8)) :=
  l2EnergyNorm256Wg8Fp32Rdna3_unified_compile

theorem l2EnergyNorm256Wg8Fp32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWg l2EnergyNorm256Wg8Fp32Rdna3HK 8)) 8 :=
  irGates_of_tileWg l2EnergyNorm256Wg8Fp32Rdna3_ir_classify l2EnergyNorm256Wg8Fp32Rdna3_ir_compile l2EnergyNorm256Wg8Fp32Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem wg2WaveAddU32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWg wg2WaveAddU32Rdna3HK 2)) 2 = some .scalarWg := by decide +kernel

theorem wg2WaveAddU32Rdna3_ir_compile : wg2WaveAddU32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWg wg2WaveAddU32Rdna3HK 2)) :=
  wg2WaveAddU32Rdna3_unified_compile

theorem wg2WaveAddU32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWg wg2WaveAddU32Rdna3HK 2)) 2 :=
  irGates_of_tileWg wg2WaveAddU32Rdna3_ir_classify wg2WaveAddU32Rdna3_ir_compile wg2WaveAddU32Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem wg4WaveBiasReluFp32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWg wg4WaveBiasReluFp32Rdna3HK 4)) 4 = some .scalarWg := by decide +kernel

theorem wg4WaveBiasReluFp32Rdna3_ir_compile : wg4WaveBiasReluFp32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWg wg4WaveBiasReluFp32Rdna3HK 4)) :=
  wg4WaveBiasReluFp32Rdna3_unified_compile

theorem wg4WaveBiasReluFp32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWg wg4WaveBiasReluFp32Rdna3HK 4)) 4 :=
  irGates_of_tileWg wg4WaveBiasReluFp32Rdna3_ir_classify wg4WaveBiasReluFp32Rdna3_ir_compile wg4WaveBiasReluFp32Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem wg8WaveAxpyFp32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWg wg8WaveAxpyFp32Rdna3HK 8)) 8 = some .scalarWg := by decide +kernel

theorem wg8WaveAxpyFp32Rdna3_ir_compile : wg8WaveAxpyFp32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWg wg8WaveAxpyFp32Rdna3HK 8)) :=
  wg8WaveAxpyFp32Rdna3_unified_compile

theorem wg8WaveAxpyFp32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWg wg8WaveAxpyFp32Rdna3HK 8)) 8 :=
  irGates_of_tileWg wg8WaveAxpyFp32Rdna3_ir_classify wg8WaveAxpyFp32Rdna3_ir_compile wg8WaveAxpyFp32Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem wg2WaveSumReduceU32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWg wg2WaveSumReduceU32Rdna3HK 2)) 2 = some .scalarWg := by decide +kernel

theorem wg2WaveSumReduceU32Rdna3_ir_compile : wg2WaveSumReduceU32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWg wg2WaveSumReduceU32Rdna3HK 2)) :=
  wg2WaveSumReduceU32Rdna3_unified_compile

theorem wg2WaveSumReduceU32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWg wg2WaveSumReduceU32Rdna3HK 2)) 2 :=
  irGates_of_tileWg wg2WaveSumReduceU32Rdna3_ir_classify wg2WaveSumReduceU32Rdna3_ir_compile wg2WaveSumReduceU32Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem wg4WaveDotReduceU32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWg wg4WaveDotReduceU32Rdna3HK 4)) 4 = some .scalarWg := by decide +kernel

theorem wg4WaveDotReduceU32Rdna3_ir_compile : wg4WaveDotReduceU32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWg wg4WaveDotReduceU32Rdna3HK 4)) :=
  wg4WaveDotReduceU32Rdna3_unified_compile

theorem wg4WaveDotReduceU32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWg wg4WaveDotReduceU32Rdna3HK 4)) 4 :=
  irGates_of_tileWg wg4WaveDotReduceU32Rdna3_ir_classify wg4WaveDotReduceU32Rdna3_ir_compile wg4WaveDotReduceU32Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem wg4WaveCondReduceU32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWg wg4WaveCondReduceU32Rdna3HK 4)) 4 = some .scalarWg := by decide +kernel

theorem wg4WaveCondReduceU32Rdna3_ir_compile : wg4WaveCondReduceU32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWg wg4WaveCondReduceU32Rdna3HK 4)) :=
  wg4WaveCondReduceU32Rdna3_unified_compile

theorem wg4WaveCondReduceU32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWg wg4WaveCondReduceU32Rdna3HK 4)) 4 :=
  irGates_of_tileWg wg4WaveCondReduceU32Rdna3_ir_classify wg4WaveCondReduceU32Rdna3_ir_compile wg4WaveCondReduceU32Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem wg8WaveSumReduceU32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWg wg8WaveSumReduceU32Rdna3HK 8)) 8 = some .scalarWg := by decide +kernel

theorem wg8WaveSumReduceU32Rdna3_ir_compile : wg8WaveSumReduceU32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWg wg8WaveSumReduceU32Rdna3HK 8)) :=
  wg8WaveSumReduceU32Rdna3_unified_compile

theorem wg8WaveSumReduceU32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWg wg8WaveSumReduceU32Rdna3HK 8)) 8 :=
  irGates_of_tileWg wg8WaveSumReduceU32Rdna3_ir_classify wg8WaveSumReduceU32Rdna3_ir_compile wg8WaveSumReduceU32Rdna3_unified_gates

set_option maxRecDepth 100000 in
theorem wg8WaveCondDotOrSumFp32Rdna3_ir_classify : classify (KernelAst.toHKernel (.tileWg wg8WaveCondDotOrSumFp32Rdna3HK 8)) 8 = some .scalarWg := by decide +kernel

theorem wg8WaveCondDotOrSumFp32Rdna3_ir_compile : wg8WaveCondDotOrSumFp32Rdna3Verified.kernel = lowerHKernel (KernelAst.toHKernel (.tileWg wg8WaveCondDotOrSumFp32Rdna3HK 8)) :=
  wg8WaveCondDotOrSumFp32Rdna3_unified_compile

theorem wg8WaveCondDotOrSumFp32Rdna3_ir_gates : Gates (KernelAst.toHKernel (.tileWg wg8WaveCondDotOrSumFp32Rdna3HK 8)) 8 :=
  irGates_of_tileWg wg8WaveCondDotOrSumFp32Rdna3_ir_classify wg8WaveCondDotOrSumFp32Rdna3_ir_compile wg8WaveCondDotOrSumFp32Rdna3_unified_gates

theorem multiWaveWmmaGemm64Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[11]? = some ("multi_wave_wmma_gemm64_rdna3", 4, multiWaveWmmaGemm64Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm64Rdna3_ir_classify : classify multiWaveWmmaGemm64Rdna3HK 4 = some .matWg := by decide +kernel

theorem multiWaveWmmaGemm64Rdna3_ir_compile : multiWaveWmmaGemm64Rdna3Verified.kernel = lowerHKernel multiWaveWmmaGemm64Rdna3HK := rfl

theorem multiWaveWmmaGemm64Rdna3_ir_gates : Gates multiWaveWmmaGemm64Rdna3HK 4 := by
  refine ⟨defUse_of_vk multiWaveWmmaGemm64Rdna3_ir_compile (catalog_defUseOk (i := 11) rfl), ?_⟩
  rw [multiWaveWmmaGemm64Rdna3_ir_classify]
  exact Or.inr ⟨multiWaveWmmaGemm64Rdna3_cfgAsyncCheckG, multiWaveWmmaGemm64Rdna3_progInflightWf, multiWaveWmmaGemm64Rdna3_wgpTailCheck,
    multiWaveWmmaGemm64Rdna3_crossCheck⟩

theorem multiWaveWmmaGemm128Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[12]? = some ("multi_wave_wmma_gemm128_rdna3", 8, multiWaveWmmaGemm128Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem multiWaveWmmaGemm128Rdna3_ir_classify : classify multiWaveWmmaGemm128Rdna3HK 8 = some .matWg := by decide +kernel

theorem multiWaveWmmaGemm128Rdna3_ir_compile : multiWaveWmmaGemm128Rdna3Verified.kernel = lowerHKernel multiWaveWmmaGemm128Rdna3HK := rfl

theorem multiWaveWmmaGemm128Rdna3_ir_gates : Gates multiWaveWmmaGemm128Rdna3HK 8 := by
  refine ⟨defUse_of_vk multiWaveWmmaGemm128Rdna3_ir_compile (catalog_defUseOk (i := 12) rfl), ?_⟩
  rw [multiWaveWmmaGemm128Rdna3_ir_classify]
  exact Or.inr ⟨multiWaveWmmaGemm128Rdna3_cfgAsyncCheckG, multiWaveWmmaGemm128Rdna3_progInflightWf, multiWaveWmmaGemm128Rdna3_wgpTailCheck,
    multiWaveWmmaGemm128Rdna3_crossCheck⟩

theorem flashAttn2Rdna3_catalog_entry :
    gfx1100VerifiedCatalog[14]? = some ("flash_attn2_rdna3", 4, flashAttn2Rdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem flashAttn2Rdna3_ir_classify : classify flashAttn2Rdna3HK 4 = some .matWg := by decide +kernel

theorem flashAttn2Rdna3_ir_compile : flashAttn2Rdna3Verified.kernel = lowerHKernel flashAttn2Rdna3HK := rfl

theorem flashAttn2Rdna3_ir_gates : Gates flashAttn2Rdna3HK 4 := by
  refine ⟨defUse_of_vk flashAttn2Rdna3_ir_compile (catalog_defUseOk (i := 14) rfl), ?_⟩
  rw [flashAttn2Rdna3_ir_classify]
  exact Or.inr ⟨flashAttn2Rdna3_cfgAsyncCheckG, flashAttn2Rdna3_progInflightWf, flashAttn2Rdna3_wgpTailCheck,
    flashAttn2Rdna3_crossCheck⟩

theorem doubleBufWmmaGemmRdna3_catalog_entry :
    gfx1100VerifiedCatalog[15]? = some ("double_buf_wmma_gemm_rdna3", 1, doubleBufWmmaGemmRdna3Verified) := rfl

set_option maxRecDepth 100000 in
theorem doubleBufWmmaGemmRdna3_ir_classify : classify doubleBufWmmaGemmRdna3HK 1 = some .matWave := by decide +kernel

theorem doubleBufWmmaGemmRdna3_ir_compile : doubleBufWmmaGemmRdna3Verified.kernel = lowerHKernel doubleBufWmmaGemmRdna3HK := rfl

theorem doubleBufWmmaGemmRdna3_ir_gates : Gates doubleBufWmmaGemmRdna3HK 1 := by
  refine ⟨defUse_of_vk doubleBufWmmaGemmRdna3_ir_compile (catalog_defUseOk (i := 15) rfl), ?_⟩
  rw [doubleBufWmmaGemmRdna3_ir_classify]
  refine ⟨doubleBufWmmaGemmRdna3_wf, ?_⟩
  have h := gfx1100VerifiedCatalog_all_inflightCheck _
    (List.mem_iff_getElem?.mpr ⟨15, doubleBufWmmaGemmRdna3_catalog_entry⟩)
  exact doubleBufWmmaGemmRdna3_ir_compile ▸ h

-- ===========================================================================
-- The IR catalogue
-- ===========================================================================

/-- A catalogue entry as an IR kernel: an `HKernel` run with `nw` waves. -/
structure IREntry where
  slug : String
  idx : Nat
  hk : HKernel
  nw : Nat
  vk : VerifiedKernel

/-- The 43 `StrongIR` catalogue kernels as IR programs. -/
def irCatalog : List IREntry :=
  [ ⟨"gemm128_ablation_2x4_hoisted_1deep", 0, (KernelAst.toHKernel (.gemm1Deep "gemm128_ablation_2x4_hoisted_1deep" gemm128Ablation2x4Hoisted1DeepHK.hoistMatrixAddrs)), 8, gemm128Ablation2x4Hoisted1DeepVerified⟩
  , ⟨"gemm128_ablation_2x4_unhoisted", 13, (KernelAst.toHKernel (.gemm1Deep "gemm128_ablation_2x4_unhoisted" none)), 8, gemm128Ablation2x4UnhoistedVerified⟩
  , ⟨"multi_wave_wmma_gemm128_fast_rdna3", 1, (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_fast_rdna3" "mw128_fast_wmma_gemm_grid" [] none)), 8, multiWaveWmmaGemm128FastRdna3Verified⟩
  , ⟨"multi_wave_wmma_gemm128_relu_rdna3", 2, (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_relu_rdna3" "mw128_relu_wmma_gemm_grid" [] (some mw128ReluEpilogue))), 8, multiWaveWmmaGemm128ReluRdna3Verified⟩
  , ⟨"multi_wave_wmma_gemm128_scale_rdna3", 3, (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_scale_rdna3" "mw128_scale_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleEpilogue))), 8, multiWaveWmmaGemm128ScaleRdna3Verified⟩
  , ⟨"multi_wave_wmma_gemm128_bias_add_rdna3", 4, (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_bias_add_rdna3" "mw128_bias_add_wmma_gemm_grid" ["BETA"] (some mw128BiasAddEpilogue))), 8, multiWaveWmmaGemm128BiasAddRdna3Verified⟩
  , ⟨"multi_wave_wmma_gemm128_scale_relu_rdna3", 5, (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_scale_relu_rdna3" "mw128_scale_relu_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleReluEpilogue))), 8, multiWaveWmmaGemm128ScaleReluRdna3Verified⟩
  , ⟨"multi_wave_wmma_gemm128_affine_rdna3", 6, (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_affine_rdna3" "mw128_affine_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineEpilogue))), 8, multiWaveWmmaGemm128AffineRdna3Verified⟩
  , ⟨"multi_wave_wmma_gemm128_affine_relu_rdna3", 7, (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_affine_relu_rdna3" "mw128_affine_relu_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineReluEpilogue))), 8, multiWaveWmmaGemm128AffineReluRdna3Verified⟩
  , ⟨"multi_wave_wmma_gemm128_exp2_rdna3", 8, (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_exp2_rdna3" "mw128_exp2_wmma_gemm_grid" [] (some mw128Exp2Epilogue))), 8, multiWaveWmmaGemm128Exp2Rdna3Verified⟩
  , ⟨"multi_wave_wmma_gemm128_square_rdna3", 9, (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_square_rdna3" "mw128_square_wmma_gemm_grid" [] (some mw128SquareEpilogue))), 8, multiWaveWmmaGemm128SquareRdna3Verified⟩
  , ⟨"multi_wave_wmma_gemm128_clamp_low_rdna3", 10, (KernelAst.toHKernel (.gemmFast "multi_wave_wmma_gemm128_clamp_low_rdna3" "mw128_clamp_low_wmma_gemm_grid" ["LO"] (some mw128ClampLowEpilogue))), 8, multiWaveWmmaGemm128ClampLowRdna3Verified⟩
  , ⟨"multi_wave_wmma_gemm64_rdna3", 11, multiWaveWmmaGemm64Rdna3HK, 4, multiWaveWmmaGemm64Rdna3Verified⟩
  , ⟨"multi_wave_wmma_gemm128_rdna3", 12, multiWaveWmmaGemm128Rdna3HK, 8, multiWaveWmmaGemm128Rdna3Verified⟩
  , ⟨"flash_attn2_rdna3", 14, flashAttn2Rdna3HK, 4, flashAttn2Rdna3Verified⟩
  , ⟨"double_buf_wmma_gemm_rdna3", 15, doubleBufWmmaGemmRdna3HK, 1, doubleBufWmmaGemmRdna3Verified⟩
  , ⟨"predicated_tail_reduce_rdna3", 16, (KernelAst.toHKernel (.tileWave predicatedTailReduceRdna3HK)), 1, predicatedTailReduceRdna3Verified⟩
  , ⟨"dual_path_reduce_rdna3", 17, (KernelAst.toHKernel (.tileWave dualPathReduceRdna3HK)), 1, dualPathReduceRdna3Verified⟩
  , ⟨"exp_sum_norm32_fp32_rdna3", 18, (KernelAst.toHKernel (.tileWave expSumNorm32Fp32Rdna3HK)), 1, expSumNorm32Fp32Rdna3Verified⟩
  , ⟨"tail_vec_add_u32_rdna3", 19, (KernelAst.toHKernel (.tileWave tailVecAddU32Rdna3HK)), 1, tailVecAddU32Rdna3Verified⟩
  , ⟨"tail_fma_axpy_fp32_rdna3", 20, (KernelAst.toHKernel (.tileWave tailFmaAxpyFp32Rdna3HK)), 1, tailFmaAxpyFp32Rdna3Verified⟩
  , ⟨"tail_bias_relu_fp32_rdna3", 21, (KernelAst.toHKernel (.tileWave tailBiasReluFp32Rdna3HK)), 1, tailBiasReluFp32Rdna3Verified⟩
  , ⟨"tail_dot_reduce_u32_rdna3", 22, (KernelAst.toHKernel (.tileWave tailDotReduceU32Rdna3HK)), 1, tailDotReduceU32Rdna3Verified⟩
  , ⟨"cond_add_or_mul_u32_rdna3", 23, (KernelAst.toHKernel (.tileWave condAddOrMulU32Rdna3HK)), 1, condAddOrMulU32Rdna3Verified⟩
  , ⟨"cond_fadd_or_fsub_fp32_rdna3", 24, (KernelAst.toHKernel (.tileWave condFaddOrFsubFp32Rdna3HK)), 1, condFaddOrFsubFp32Rdna3Verified⟩
  , ⟨"cond_fma_or_fmul_fp32_rdna3", 25, (KernelAst.toHKernel (.tileWave condFmaOrFmulFp32Rdna3HK)), 1, condFmaOrFmulFp32Rdna3Verified⟩
  , ⟨"cond_relu_or_pass_fp32_rdna3", 26, (KernelAst.toHKernel (.tileWave condReluOrPassFp32Rdna3HK)), 1, condReluOrPassFp32Rdna3Verified⟩
  , ⟨"multiwave_fma_reduce_rdna3", 27, (KernelAst.toHKernel (.tileWg multiWaveFmaReduceRdna3HK 4)), 4, multiWaveFmaReduceRdna3Verified⟩
  , ⟨"exp_sum_norm64_wg2_fp32_rdna3", 28, (KernelAst.toHKernel (.tileWg expSumNorm64Wg2Fp32Rdna3HK 2)), 2, expSumNorm64Wg2Fp32Rdna3Verified⟩
  , ⟨"exp_sum_norm128_wg4_fp32_rdna3", 29, (KernelAst.toHKernel (.tileWg expSumNorm128Wg4Fp32Rdna3HK 4)), 4, expSumNorm128Wg4Fp32Rdna3Verified⟩
  , ⟨"rms_var_norm64_wg2_fp32_rdna3", 30, (KernelAst.toHKernel (.tileWg rmsVarNorm64Wg2Fp32Rdna3HK 2)), 2, rmsVarNorm64Wg2Fp32Rdna3Verified⟩
  , ⟨"rms_var_norm128_wg4_fp32_rdna3", 31, (KernelAst.toHKernel (.tileWg rmsVarNorm128Wg4Fp32Rdna3HK 4)), 4, rmsVarNorm128Wg4Fp32Rdna3Verified⟩
  , ⟨"layer_norm_core64_wg2_fp32_rdna3", 32, (KernelAst.toHKernel (.tileWg layerNormCore64Wg2Fp32Rdna3HK 2)), 2, layerNormCore64Wg2Fp32Rdna3Verified⟩
  , ⟨"residual_rms_var_norm64_wg2_fp32_rdna3", 33, (KernelAst.toHKernel (.tileWg residualRmsVarNorm64Wg2Fp32Rdna3HK 2)), 2, residualRmsVarNorm64Wg2Fp32Rdna3Verified⟩
  , ⟨"l2_energy_norm256_wg8_fp32_rdna3", 34, (KernelAst.toHKernel (.tileWg l2EnergyNorm256Wg8Fp32Rdna3HK 8)), 8, l2EnergyNorm256Wg8Fp32Rdna3Verified⟩
  , ⟨"wg2_wave_add_u32_rdna3", 35, (KernelAst.toHKernel (.tileWg wg2WaveAddU32Rdna3HK 2)), 2, wg2WaveAddU32Rdna3Verified⟩
  , ⟨"wg4_wave_bias_relu_fp32_rdna3", 36, (KernelAst.toHKernel (.tileWg wg4WaveBiasReluFp32Rdna3HK 4)), 4, wg4WaveBiasReluFp32Rdna3Verified⟩
  , ⟨"wg8_wave_axpy_fp32_rdna3", 37, (KernelAst.toHKernel (.tileWg wg8WaveAxpyFp32Rdna3HK 8)), 8, wg8WaveAxpyFp32Rdna3Verified⟩
  , ⟨"wg2_wave_sum_reduce_u32_rdna3", 38, (KernelAst.toHKernel (.tileWg wg2WaveSumReduceU32Rdna3HK 2)), 2, wg2WaveSumReduceU32Rdna3Verified⟩
  , ⟨"wg4_wave_dot_reduce_u32_rdna3", 39, (KernelAst.toHKernel (.tileWg wg4WaveDotReduceU32Rdna3HK 4)), 4, wg4WaveDotReduceU32Rdna3Verified⟩
  , ⟨"wg4_wave_cond_reduce_u32_rdna3", 40, (KernelAst.toHKernel (.tileWg wg4WaveCondReduceU32Rdna3HK 4)), 4, wg4WaveCondReduceU32Rdna3Verified⟩
  , ⟨"wg8_wave_sum_reduce_u32_rdna3", 41, (KernelAst.toHKernel (.tileWg wg8WaveSumReduceU32Rdna3HK 8)), 8, wg8WaveSumReduceU32Rdna3Verified⟩
  , ⟨"wg8_wave_cond_dot_or_sum_fp32_rdna3", 42, (KernelAst.toHKernel (.tileWg wg8WaveCondDotOrSumFp32Rdna3HK 8)), 8, wg8WaveCondDotOrSumFp32Rdna3Verified⟩
  ]

theorem irCatalog_length : irCatalog.length = 43 := rfl

set_option maxRecDepth 100000 in
/-- **Every IR-catalogue entry is the catalogue binary of the same slug and wave count, is
`lowerHKernel` of its IR program, and passes the decidable gates of the single theorem.** -/
theorem irCatalog_covered : ∀ e ∈ irCatalog,
    gfx1100VerifiedCatalog[e.idx]? = some (e.slug, e.nw, e.vk) ∧
    e.vk.kernel = lowerHKernel e.hk ∧ Gates e.hk e.nw := by
  intro e he
  simp only [irCatalog, List.mem_cons, List.not_mem_nil, or_false] at he
  rcases he with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · exact ⟨gemm128Ablation2x4Hoisted1Deep_catalog_entry, gemm128Ablation2x4Hoisted1Deep_ir_compile, gemm128Ablation2x4Hoisted1Deep_ir_gates⟩
  · exact ⟨gemm128Ablation2x4Unhoisted_catalog_entry, gemm128Ablation2x4Unhoisted_ir_compile, gemm128Ablation2x4Unhoisted_ir_gates⟩
  · exact ⟨multiWaveWmmaGemm128FastRdna3_catalog_entry, multiWaveWmmaGemm128FastRdna3_ir_compile, multiWaveWmmaGemm128FastRdna3_ir_gates⟩
  · exact ⟨multiWaveWmmaGemm128ReluRdna3_catalog_entry, multiWaveWmmaGemm128ReluRdna3_ir_compile, multiWaveWmmaGemm128ReluRdna3_ir_gates⟩
  · exact ⟨multiWaveWmmaGemm128ScaleRdna3_catalog_entry, multiWaveWmmaGemm128ScaleRdna3_ir_compile, multiWaveWmmaGemm128ScaleRdna3_ir_gates⟩
  · exact ⟨multiWaveWmmaGemm128BiasAddRdna3_catalog_entry, multiWaveWmmaGemm128BiasAddRdna3_ir_compile, multiWaveWmmaGemm128BiasAddRdna3_ir_gates⟩
  · exact ⟨multiWaveWmmaGemm128ScaleReluRdna3_catalog_entry, multiWaveWmmaGemm128ScaleReluRdna3_ir_compile, multiWaveWmmaGemm128ScaleReluRdna3_ir_gates⟩
  · exact ⟨multiWaveWmmaGemm128AffineRdna3_catalog_entry, multiWaveWmmaGemm128AffineRdna3_ir_compile, multiWaveWmmaGemm128AffineRdna3_ir_gates⟩
  · exact ⟨multiWaveWmmaGemm128AffineReluRdna3_catalog_entry, multiWaveWmmaGemm128AffineReluRdna3_ir_compile, multiWaveWmmaGemm128AffineReluRdna3_ir_gates⟩
  · exact ⟨multiWaveWmmaGemm128Exp2Rdna3_catalog_entry, multiWaveWmmaGemm128Exp2Rdna3_ir_compile, multiWaveWmmaGemm128Exp2Rdna3_ir_gates⟩
  · exact ⟨multiWaveWmmaGemm128SquareRdna3_catalog_entry, multiWaveWmmaGemm128SquareRdna3_ir_compile, multiWaveWmmaGemm128SquareRdna3_ir_gates⟩
  · exact ⟨multiWaveWmmaGemm128ClampLowRdna3_catalog_entry, multiWaveWmmaGemm128ClampLowRdna3_ir_compile, multiWaveWmmaGemm128ClampLowRdna3_ir_gates⟩
  · exact ⟨multiWaveWmmaGemm64Rdna3_catalog_entry, multiWaveWmmaGemm64Rdna3_ir_compile, multiWaveWmmaGemm64Rdna3_ir_gates⟩
  · exact ⟨multiWaveWmmaGemm128Rdna3_catalog_entry, multiWaveWmmaGemm128Rdna3_ir_compile, multiWaveWmmaGemm128Rdna3_ir_gates⟩
  · exact ⟨flashAttn2Rdna3_catalog_entry, flashAttn2Rdna3_ir_compile, flashAttn2Rdna3_ir_gates⟩
  · exact ⟨doubleBufWmmaGemmRdna3_catalog_entry, doubleBufWmmaGemmRdna3_ir_compile, doubleBufWmmaGemmRdna3_ir_gates⟩
  · exact ⟨predicatedTailReduceRdna3_catalog_entry, predicatedTailReduceRdna3_ir_compile, predicatedTailReduceRdna3_ir_gates⟩
  · exact ⟨dualPathReduceRdna3_catalog_entry, dualPathReduceRdna3_ir_compile, dualPathReduceRdna3_ir_gates⟩
  · exact ⟨expSumNorm32Fp32Rdna3_catalog_entry, expSumNorm32Fp32Rdna3_ir_compile, expSumNorm32Fp32Rdna3_ir_gates⟩
  · exact ⟨tailVecAddU32Rdna3_catalog_entry, tailVecAddU32Rdna3_ir_compile, tailVecAddU32Rdna3_ir_gates⟩
  · exact ⟨tailFmaAxpyFp32Rdna3_catalog_entry, tailFmaAxpyFp32Rdna3_ir_compile, tailFmaAxpyFp32Rdna3_ir_gates⟩
  · exact ⟨tailBiasReluFp32Rdna3_catalog_entry, tailBiasReluFp32Rdna3_ir_compile, tailBiasReluFp32Rdna3_ir_gates⟩
  · exact ⟨tailDotReduceU32Rdna3_catalog_entry, tailDotReduceU32Rdna3_ir_compile, tailDotReduceU32Rdna3_ir_gates⟩
  · exact ⟨condAddOrMulU32Rdna3_catalog_entry, condAddOrMulU32Rdna3_ir_compile, condAddOrMulU32Rdna3_ir_gates⟩
  · exact ⟨condFaddOrFsubFp32Rdna3_catalog_entry, condFaddOrFsubFp32Rdna3_ir_compile, condFaddOrFsubFp32Rdna3_ir_gates⟩
  · exact ⟨condFmaOrFmulFp32Rdna3_catalog_entry, condFmaOrFmulFp32Rdna3_ir_compile, condFmaOrFmulFp32Rdna3_ir_gates⟩
  · exact ⟨condReluOrPassFp32Rdna3_catalog_entry, condReluOrPassFp32Rdna3_ir_compile, condReluOrPassFp32Rdna3_ir_gates⟩
  · exact ⟨multiWaveFmaReduceRdna3_catalog_entry, multiWaveFmaReduceRdna3_ir_compile, multiWaveFmaReduceRdna3_ir_gates⟩
  · exact ⟨expSumNorm64Wg2Fp32Rdna3_catalog_entry, expSumNorm64Wg2Fp32Rdna3_ir_compile, expSumNorm64Wg2Fp32Rdna3_ir_gates⟩
  · exact ⟨expSumNorm128Wg4Fp32Rdna3_catalog_entry, expSumNorm128Wg4Fp32Rdna3_ir_compile, expSumNorm128Wg4Fp32Rdna3_ir_gates⟩
  · exact ⟨rmsVarNorm64Wg2Fp32Rdna3_catalog_entry, rmsVarNorm64Wg2Fp32Rdna3_ir_compile, rmsVarNorm64Wg2Fp32Rdna3_ir_gates⟩
  · exact ⟨rmsVarNorm128Wg4Fp32Rdna3_catalog_entry, rmsVarNorm128Wg4Fp32Rdna3_ir_compile, rmsVarNorm128Wg4Fp32Rdna3_ir_gates⟩
  · exact ⟨layerNormCore64Wg2Fp32Rdna3_catalog_entry, layerNormCore64Wg2Fp32Rdna3_ir_compile, layerNormCore64Wg2Fp32Rdna3_ir_gates⟩
  · exact ⟨residualRmsVarNorm64Wg2Fp32Rdna3_catalog_entry, residualRmsVarNorm64Wg2Fp32Rdna3_ir_compile, residualRmsVarNorm64Wg2Fp32Rdna3_ir_gates⟩
  · exact ⟨l2EnergyNorm256Wg8Fp32Rdna3_catalog_entry, l2EnergyNorm256Wg8Fp32Rdna3_ir_compile, l2EnergyNorm256Wg8Fp32Rdna3_ir_gates⟩
  · exact ⟨wg2WaveAddU32Rdna3_catalog_entry, wg2WaveAddU32Rdna3_ir_compile, wg2WaveAddU32Rdna3_ir_gates⟩
  · exact ⟨wg4WaveBiasReluFp32Rdna3_catalog_entry, wg4WaveBiasReluFp32Rdna3_ir_compile, wg4WaveBiasReluFp32Rdna3_ir_gates⟩
  · exact ⟨wg8WaveAxpyFp32Rdna3_catalog_entry, wg8WaveAxpyFp32Rdna3_ir_compile, wg8WaveAxpyFp32Rdna3_ir_gates⟩
  · exact ⟨wg2WaveSumReduceU32Rdna3_catalog_entry, wg2WaveSumReduceU32Rdna3_ir_compile, wg2WaveSumReduceU32Rdna3_ir_gates⟩
  · exact ⟨wg4WaveDotReduceU32Rdna3_catalog_entry, wg4WaveDotReduceU32Rdna3_ir_compile, wg4WaveDotReduceU32Rdna3_ir_gates⟩
  · exact ⟨wg4WaveCondReduceU32Rdna3_catalog_entry, wg4WaveCondReduceU32Rdna3_ir_compile, wg4WaveCondReduceU32Rdna3_ir_gates⟩
  · exact ⟨wg8WaveSumReduceU32Rdna3_catalog_entry, wg8WaveSumReduceU32Rdna3_ir_compile, wg8WaveSumReduceU32Rdna3_ir_gates⟩
  · exact ⟨wg8WaveCondDotOrSumFp32Rdna3_catalog_entry, wg8WaveCondDotOrSumFp32Rdna3_ir_compile, wg8WaveCondDotOrSumFp32Rdna3_ir_gates⟩

/-- **End-to-end theorem for all 43 `StrongIR` catalogue binaries from the ONE theorem
`HKernel.compile_sound`**: for every launch meeting `IR.LaunchOk` and every `AbiLaunchAgree`
hardware launch state, every complete in-flight run of `vk.emitted` ends with the HBM computed by
the reference interpreter `HStmt.run`; a run exists; no deadlock; ELF certificate. -/
theorem irCatalog_sound (e : IREntry) (he : e ∈ irCatalog) :
    (e.slug, e.nw, e.vk) ∈ gfx1100VerifiedCatalog ∧
    ∀ (noteBytes : ByteArray) (L : KLaunch), LaunchOk e.hk e.nw L →
    ∀ stLaunch : BvWorkgroupState e.nw 32,
      AbiLaunchAgree e.vk.emitted.userSgprPad e.vk.compiled.abi L.hbm L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch →
      InflightSound e.nw e.vk noteBytes stLaunch (Spec e.hk e.nw L) := by
  obtain ⟨h1, h2, h3⟩ := irCatalog_covered e he
  exact ⟨List.mem_iff_getElem?.mpr ⟨e.idx, h1⟩, fun noteBytes L hL stLaunch hLaunch =>
    HKernel.compile_sound e.hk e.nw e.vk noteBytes h2 h3 L hL stLaunch hLaunch⟩

end OpLean.Examples.IR
