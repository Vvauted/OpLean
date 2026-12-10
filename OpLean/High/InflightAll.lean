/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.InflightEmit
public import OpLean.High.InflightSingleWave
public import OpLean.High.InflightScalarWg
public import OpLean.High.InflightMatrixKernels
public import OpLean.High.InflightLowMultiWave
import Lean

/-!
# Complete 58-Kernel RDNA3 (`gfx1100`) Emitted-Binary In-Flight Soundness Catalogue
(`OpLean.High.InflightAll`)

Packages all **58** verified RDNA3 (`gfx1100`) kernels across the entire `OpLean` repository —
43 high-level `StrongIR` kernels, 7 low-level `roof_kernel` DSL kernels, and 8 LLM `LaneIR`
inference kernels, plus Track C `SchedEquiv` rescheduled GEMM candidates — under the free-running
asynchronous in-flight fallthrough semantics `InflightFtRun vk.emitted` from the padded AMDHSA
hardware launch state `abiLaunchBvWorkgroupState vk.emitted.userSgprPad` (parameterized by
`[HwFp]`):

* **Class H (11 hoisted `128×128` cooperative WMMA GEMM & epilogue kernels, 8 waves)**
* **Class MU + FA (3 unhoisted multi-wave WMMA GEMM kernels + FlashAttention-2, 4–8 waves)**
* **Class W (12 single-wave `StrongIR` matrix, reduction, tail-predicated & conditional kernels)**
* **Class S (16 multi-wave `StrongIR` elementwise, norm & butterfly-reduction kernels, 2–8 waves)**
* **Class LW (4 single-wave low-level `roof_kernel` RDNA3 kernels)**
* **Class LM (3 multi-wave low-level `roof_kernel` RDNA3 kernels: `FusedFmaReduceRdna3`,
  `SwizzledTransposeMultiWaveRdna3`, `IndustrialWmmaGemmRdna3`, 4–8 waves)**
* **Class LLM (8 LLM inference kernels: `pack_bf16`, `swiglu_bf16`, `rope_bf16`,
  `res_rmsnorm_bf16_c{2,10}`, `causal_softmax_bf16_c{2,4,8}`)**
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High.Examples
open OpLean.High.Suite

-- ===========================================================================
-- 1. Exhaustive 58-Kernel RDNA3 (`gfx1100`) `VerifiedKernel` Catalogue
-- ===========================================================================

/-- Exhaustive 58-entry catalogue `(slug, numWaves, vk)` of every verified `gfx1100` RDNA3 kernel
in `OpLean`. -/
def gfx1100VerifiedCatalog : List (String × Nat × VerifiedKernel) :=
  [ -- Class H: 11 hoisted 8-wave 128×128 WMMA GEMM & epilogue kernels
    ("gemm128_ablation_2x4_hoisted_1deep", 8, gemm128Ablation2x4Hoisted1DeepVerified)
  , ("multi_wave_wmma_gemm128_fast_rdna3", 8, multiWaveWmmaGemm128FastRdna3Verified)
  , ("multi_wave_wmma_gemm128_relu_rdna3", 8, multiWaveWmmaGemm128ReluRdna3Verified)
  , ("multi_wave_wmma_gemm128_scale_rdna3", 8, multiWaveWmmaGemm128ScaleRdna3Verified)
  , ("multi_wave_wmma_gemm128_bias_add_rdna3", 8, multiWaveWmmaGemm128BiasAddRdna3Verified)
  , ("multi_wave_wmma_gemm128_scale_relu_rdna3", 8, multiWaveWmmaGemm128ScaleReluRdna3Verified)
  , ("multi_wave_wmma_gemm128_affine_rdna3", 8, multiWaveWmmaGemm128AffineRdna3Verified)
  , ("multi_wave_wmma_gemm128_affine_relu_rdna3", 8, multiWaveWmmaGemm128AffineReluRdna3Verified)
  , ("multi_wave_wmma_gemm128_exp2_rdna3", 8, multiWaveWmmaGemm128Exp2Rdna3Verified)
  , ("multi_wave_wmma_gemm128_square_rdna3", 8, multiWaveWmmaGemm128SquareRdna3Verified)
  , ("multi_wave_wmma_gemm128_clamp_low_rdna3", 8, multiWaveWmmaGemm128ClampLowRdna3Verified)
    -- Class MU + FA: 3 unhoisted multi-wave WMMA GEMM kernels + FlashAttention-2
  , ("multi_wave_wmma_gemm64_rdna3", 4, multiWaveWmmaGemm64Rdna3Verified)
  , ("multi_wave_wmma_gemm128_rdna3", 8, multiWaveWmmaGemm128Rdna3Verified)
  , ("gemm128_ablation_2x4_unhoisted", 8, gemm128Ablation2x4UnhoistedVerified)
  , ("flash_attn2_rdna3", 4, flashAttn2Rdna3Verified)
    -- Class W: 12 single-wave StrongIR RDNA3 kernels
  , ("double_buf_wmma_gemm_rdna3", 1, doubleBufWmmaGemmRdna3Verified)
  , ("predicated_tail_reduce_rdna3", 1, predicatedTailReduceRdna3Verified)
  , ("dual_path_reduce_rdna3", 1, dualPathReduceRdna3Verified)
  , ("exp_sum_norm32_fp32_rdna3", 1, expSumNorm32Fp32Rdna3Verified)
  , ("tail_vec_add_u32_rdna3", 1, tailVecAddU32Rdna3Verified)
  , ("tail_fma_axpy_fp32_rdna3", 1, tailFmaAxpyFp32Rdna3Verified)
  , ("tail_bias_relu_fp32_rdna3", 1, tailBiasReluFp32Rdna3Verified)
  , ("tail_dot_reduce_u32_rdna3", 1, tailDotReduceU32Rdna3Verified)
  , ("cond_add_or_mul_u32_rdna3", 1, condAddOrMulU32Rdna3Verified)
  , ("cond_fadd_or_fsub_fp32_rdna3", 1, condFaddOrFsubFp32Rdna3Verified)
  , ("cond_fma_or_fmul_fp32_rdna3", 1, condFmaOrFmulFp32Rdna3Verified)
  , ("cond_relu_or_pass_fp32_rdna3", 1, condReluOrPassFp32Rdna3Verified)
    -- Class S: 16 multi-wave StrongIR scalar/norm/reduction RDNA3 kernels
  , ("multiwave_fma_reduce_rdna3", 4, multiWaveFmaReduceRdna3Verified)
  , ("exp_sum_norm64_wg2_fp32_rdna3", 2, expSumNorm64Wg2Fp32Rdna3Verified)
  , ("exp_sum_norm128_wg4_fp32_rdna3", 4, expSumNorm128Wg4Fp32Rdna3Verified)
  , ("rms_var_norm64_wg2_fp32_rdna3", 2, rmsVarNorm64Wg2Fp32Rdna3Verified)
  , ("rms_var_norm128_wg4_fp32_rdna3", 4, rmsVarNorm128Wg4Fp32Rdna3Verified)
  , ("layer_norm_core64_wg2_fp32_rdna3", 2, layerNormCore64Wg2Fp32Rdna3Verified)
  , ("residual_rms_var_norm64_wg2_fp32_rdna3", 2, residualRmsVarNorm64Wg2Fp32Rdna3Verified)
  , ("l2_energy_norm256_wg8_fp32_rdna3", 8, l2EnergyNorm256Wg8Fp32Rdna3Verified)
  , ("wg2_wave_add_u32_rdna3", 2, wg2WaveAddU32Rdna3Verified)
  , ("wg4_wave_bias_relu_fp32_rdna3", 4, wg4WaveBiasReluFp32Rdna3Verified)
  , ("wg8_wave_axpy_fp32_rdna3", 8, wg8WaveAxpyFp32Rdna3Verified)
  , ("wg2_wave_sum_reduce_u32_rdna3", 2, wg2WaveSumReduceU32Rdna3Verified)
  , ("wg4_wave_dot_reduce_u32_rdna3", 4, wg4WaveDotReduceU32Rdna3Verified)
  , ("wg4_wave_cond_reduce_u32_rdna3", 4, wg4WaveCondReduceU32Rdna3Verified)
  , ("wg8_wave_sum_reduce_u32_rdna3", 8, wg8WaveSumReduceU32Rdna3Verified)
  , ("wg8_wave_cond_dot_or_sum_fp32_rdna3", 8, wg8WaveCondDotOrSumFp32Rdna3Verified)
    -- Class LW: 4 single-wave low-level roof_kernel RDNA3 kernels
  , ("all_reduce_rdna3", 1, OpLean.Examples.AllReduceRdna3.verified)
  , ("swizzled_transpose_rdna3", 1, OpLean.Examples.SwizzledTransposeRdna3.verified)
  , ("wmma_gemm_rdna3", 1, OpLean.Examples.WmmaGemmRdna3.verified)
  , ("tiled_wmma_gemm_rdna3", 1, OpLean.Examples.TiledWmmaGemmRdna3.verified)
    -- Class LM: 3 multi-wave low-level roof_kernel RDNA3 kernels
  , ("fused_fma_reduce_rdna3", 4, OpLean.Examples.FusedFmaReduceRdna3.verified)
  , ("swizzled_transpose_64_rdna3", 4, OpLean.Examples.SwizzledTransposeMultiWaveRdna3.verified)
  , ("industrial_wmma_gemm_rdna3", 8, OpLean.Examples.IndustrialWmmaGemmRdna3.verified)
    -- Class LLM: 8 verified LLM inference kernels
  , ("pack_bf16_rdna3", 1, OpLean.Llm.packBf16Verified)
  , ("swiglu_bf16_rdna3", 1, OpLean.Llm.swigluVerified)
  , ("rope_bf16_rdna3", 1, OpLean.Llm.ropeVerified)
  , ("res_rmsnorm_bf16_c2_rdna3", 1, OpLean.Llm.resRmsNormC2Verified)
  , ("res_rmsnorm_bf16_c10_rdna3", 1, OpLean.Llm.resRmsNormC10Verified)
  , ("causal_softmax_bf16_c2_rdna3", 1, OpLean.Llm.causalSoftmaxC2Verified)
  , ("causal_softmax_bf16_c4_rdna3", 1, OpLean.Llm.causalSoftmaxC4Verified)
  , ("causal_softmax_bf16_c8_rdna3", 1, OpLean.Llm.causalSoftmaxC8Verified)
  ]

theorem gfx1100VerifiedCatalog_length : gfx1100VerifiedCatalog.length = 58 := rfl

theorem gfx1100VerifiedCatalog_slugs_nodup :
    (gfx1100VerifiedCatalog.map Prod.fst).Nodup := by decide

/-- Every entry in `gfx1100VerifiedCatalog` passes `GKernel.inflightCheck nw 32 = true`. -/
theorem gfx1100VerifiedCatalog_all_inflightCheck :
    ∀ e ∈ gfx1100VerifiedCatalog, e.2.2.kernel.inflightCheck e.2.1 32 = true := by
  letI : OpLean.Lang.HwFp := OpLean.Lang.refFp
  intro e he
  simp only [gfx1100VerifiedCatalog, List.mem_cons, List.not_mem_nil, or_false] at he
  rcases he with
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · exact HKernel.inflightCheck_gkernel gemm128Ablation2x4Hoisted1Deep_inflightCheck
  · exact HKernel.inflightCheck_gkernel multiWaveWmmaGemm128FastRdna3_inflightCheck
  · exact HKernel.inflightCheck_gkernel multiWaveWmmaGemm128ReluRdna3_inflightCheck
  · exact HKernel.inflightCheck_gkernel multiWaveWmmaGemm128ScaleRdna3_inflightCheck
  · exact HKernel.inflightCheck_gkernel multiWaveWmmaGemm128BiasAddRdna3_inflightCheck
  · exact HKernel.inflightCheck_gkernel multiWaveWmmaGemm128ScaleReluRdna3_inflightCheck
  · exact HKernel.inflightCheck_gkernel multiWaveWmmaGemm128AffineRdna3_inflightCheck
  · exact HKernel.inflightCheck_gkernel multiWaveWmmaGemm128AffineReluRdna3_inflightCheck
  · exact HKernel.inflightCheck_gkernel multiWaveWmmaGemm128Exp2Rdna3_inflightCheck
  · exact HKernel.inflightCheck_gkernel multiWaveWmmaGemm128SquareRdna3_inflightCheck
  · exact HKernel.inflightCheck_gkernel multiWaveWmmaGemm128ClampLowRdna3_inflightCheck
  · exact HKernel.cfgAsyncCheckG_gkernelInflightCheck
      multiWaveWmmaGemm64Rdna3_cfgAsyncCheckG multiWaveWmmaGemm64Rdna3_progInflightWf
      multiWaveWmmaGemm64Rdna3_wgpTailCheck CrossCertsU.multiWaveWmmaGemm64Rdna3_crossCheck
  · exact HKernel.cfgAsyncCheckG_gkernelInflightCheck
      multiWaveWmmaGemm128Rdna3_cfgAsyncCheckG multiWaveWmmaGemm128Rdna3_progInflightWf
      multiWaveWmmaGemm128Rdna3_wgpTailCheck CrossCertsU.multiWaveWmmaGemm128Rdna3_crossCheck
  · exact HKernel.cfgAsyncCheckG_gkernelInflightCheck
      gemm128Ablation2x4Unhoisted_cfgAsyncCheckG gemm128Ablation2x4Unhoisted_progInflightWf
      gemm128Ablation2x4Unhoisted_wgpTailCheck CrossCertsU.gemm128Ablation2x4Unhoisted_crossCheck
  · exact HKernel.cfgAsyncCheckG_gkernelInflightCheck
      flashAttn2Rdna3_cfgAsyncCheckG flashAttn2Rdna3_progInflightWf
      flashAttn2Rdna3_wgpTailCheck CrossCertsU.flashAttn2Rdna3_crossCheck
  · exact doubleBufWmmaGemmRdna3_gInflightCheck
  · exact predicatedTailReduceRdna3_gInflightCheck
  · exact dualPathReduceRdna3_gInflightCheck
  · exact expSumNorm32Fp32Rdna3_gInflightCheck
  · exact tailVecAddU32Rdna3_gInflightCheck
  · exact tailFmaAxpyFp32Rdna3_gInflightCheck
  · exact tailBiasReluFp32Rdna3_gInflightCheck
  · exact tailDotReduceU32Rdna3_gInflightCheck
  · exact condAddOrMulU32Rdna3_gInflightCheck
  · exact condFaddOrFsubFp32Rdna3_gInflightCheck
  · exact condFmaOrFmulFp32Rdna3_gInflightCheck
  · exact condReluOrPassFp32Rdna3_gInflightCheck
  · exact multiWaveFmaReduceRdna3_gInflightCheck
  · exact expSumNorm64Wg2Fp32Rdna3_gInflightCheck
  · exact expSumNorm128Wg4Fp32Rdna3_gInflightCheck
  · exact rmsVarNorm64Wg2Fp32Rdna3_gInflightCheck
  · exact rmsVarNorm128Wg4Fp32Rdna3_gInflightCheck
  · exact layerNormCore64Wg2Fp32Rdna3_gInflightCheck
  · exact residualRmsVarNorm64Wg2Fp32Rdna3_gInflightCheck
  · exact l2EnergyNorm256Wg8Fp32Rdna3_gInflightCheck
  · exact wg2WaveAddU32Rdna3_gInflightCheck
  · exact wg4WaveBiasReluFp32Rdna3_gInflightCheck
  · exact wg8WaveAxpyFp32Rdna3_gInflightCheck
  · exact wg2WaveSumReduceU32Rdna3_gInflightCheck
  · exact wg4WaveDotReduceU32Rdna3_gInflightCheck
  · exact wg4WaveCondReduceU32Rdna3_gInflightCheck
  · exact wg8WaveSumReduceU32Rdna3_gInflightCheck
  · exact wg8WaveCondDotOrSumFp32Rdna3_gInflightCheck
  · exact allReduceRdna3_gInflightCheck
  · exact swizzledTransposeRdna3_gInflightCheck
  · exact wmmaGemmRdna3_gInflightCheck
  · exact tiledWmmaGemmRdna3_gInflightCheck
  · exact fusedFmaReduceRdna3_gInflightCheck
  · exact swizzledTranspose64Rdna3_gInflightCheck
  · exact industrialWmmaGemmRdna3_gInflightCheck
  · exact OpLean.Llm.packBf16_gInflightCheck
  · exact OpLean.Llm.swiglu_gInflightCheck
  · exact OpLean.Llm.rope_gInflightCheck
  · exact OpLean.Llm.resRmsNormC2_gInflightCheck
  · exact OpLean.Llm.resRmsNormC10_gInflightCheck
  · exact OpLean.Llm.causalSoftmaxC2_gInflightCheck
  · exact OpLean.Llm.causalSoftmaxC4_gInflightCheck
  · exact OpLean.Llm.causalSoftmaxC8_gInflightCheck

section WithHwFp

variable [OpLean.Lang.HwFp]

/-- Every entry `(slug, nw, vk)` in the 58-kernel `gfx1100` catalogue enjoys:
1. `vk.kernel.inflightCheck nw 32 = true` (including WGP-mode coherence `wgpOk` and cross-barrier
   hazard freedom `crossOk` whenever `nw > 1`, plus `launchOk nw 32`);
2. Emitted-binary scoreboard safety (`CfgSafe` and `CfgRegSafe` on `vk.emitted.toSbCfg`),
   RDNA3 `s_waitcnt_depctr` / `v_nop` hazard safety (`Gfx11ExecHazardSafe vk.emitted`), zero
   scratch spill, and `ldsBytes ≤ 65536`;
3. An end-to-end ELF64 `.co` binary + `.kd` descriptor certificate `VerticalElfCoCertEmitted vk`
   with `USER_SGPR_COUNT = 2 + vk.emitted.userSgprPad` and `Rdna3Rsrc1ModeOk`;
4. Padded-launch-to-`vk.compiled` in-flight simulation (`InflightFtRun vk.emitted` from
   `abiLaunchBvWorkgroupState vk.emitted.userSgprPad` simulates to `InflightFtRun vk.compiledOptimized`
   and `InflightRun vk.compiled` from `abiInitBvWorkgroupState`). -/
theorem gfx1100VerifiedCatalog_emitted_binary_and_inflight_ready
    (noteBytes : ByteArray) :
    ∀ e ∈ gfx1100VerifiedCatalog,
      let nw := e.2.1
      let vk := e.2.2
      vk.kernel.inflightCheck nw 32 = true ∧
      CfgSafe vk.emitted.toSbCfg ∧
      CfgRegSafe vk.emitted.toSbCfg ∧
      Gfx11ExecHazardSafe vk.emitted ∧
      vk.emitted.scratchBytes = 0 ∧
      vk.emitted.ldsBytes ≤ 65536 ∧
      Nonempty (VerticalElfCoCertEmitted vk noteBytes) ∧
      (∀ (hbm : BitVec 64 → BitVec 32) (ka : Nat → BitVec 32)
         (wgX wgY wgZ : BitVec 32) (stF : BvWorkgroupState nw 32),
        InflightFtRun vk.emitted
          (abiLaunchBvWorkgroupState vk.emitted.userSgprPad nw 32 vk.compiled.abi
            hbm ka wgX wgY wgZ) stF →
        InflightFtRun vk.compiledOptimized
          (abiInitBvWorkgroupState nw 32 vk.compiled.abi hbm ka wgX wgY wgZ) stF ∧
        InflightRun vk.compiled
          (abiInitBvWorkgroupState nw 32 vk.compiled.abi hbm ka wgX wgY wgZ) stF) := by
  intro e he
  refine ⟨gfx1100VerifiedCatalog_all_inflightCheck e he,
    e.2.2.emitted_cfgSafe, e.2.2.emitted_cfgRegSafe, e.2.2.emitted_execHazardSafe,
    e.2.2.emitted_zeroSpill, e.2.2.emitted_ldsFit,
    verifiedKernel_elfCo_sound_emitted e.2.2 noteBytes,
    fun hbm ka wgX wgY wgZ stF hRun =>
      ⟨e.2.2.emitted_inflightFtRun hRun, e.2.2.emitted_inflightRun hRun⟩⟩

-- ===========================================================================
-- 2. Master 58-Kernel RDNA3 `vk.emitted` In-Flight Soundness Suite
-- ===========================================================================

local elab "prop_of% " id:ident : term => do
  let n ← Lean.resolveGlobalConstNoOverload id
  let c ← Lean.getConstInfo n
  return c.type

/-- Proposition record whose fields are the exact full theorem statements of all **58** RDNA3
(`gfx1100`) `InflightFtRun vk.emitted` HBM refinement theorems (universally quantified over
`[HwFp]`) plus the 2 Track C `SchedEquiv` rescheduled GEMM candidate theorems and the 58-entry
catalogue certificate theorem. Because every theorem appears as an explicit proof-field witness,
`#print axioms oplean_gfx1100_emitted_inflight_sound` transitively audits all 58 kernel proofs in
the Lean 4 kernel. -/
structure Gfx1100EmittedInflightSuite : Prop where
  catalogLen : gfx1100VerifiedCatalog.length = 58
  catalogNodup : (gfx1100VerifiedCatalog.map Prod.fst).Nodup
  catalogReady : prop_of% gfx1100VerifiedCatalog_emitted_binary_and_inflight_ready
  -- Class H (11)
  h01_gemm128Hoisted1Deep : prop_of% gemm128Ablation2x4Hoisted1Deep_emitted_inflight_refines_hbm_bv
  h02_gemm128Fast : prop_of% multiWaveWmmaGemm128FastRdna3_emitted_inflight_refines_hbm_bv
  h03_gemm128Relu : prop_of% multiWaveWmmaGemm128ReluRdna3_emitted_inflight_refines_hbm_bv
  h04_gemm128Scale : prop_of% multiWaveWmmaGemm128ScaleRdna3_emitted_inflight_refines_hbm_bv
  h05_gemm128BiasAdd : prop_of% multiWaveWmmaGemm128BiasAddRdna3_emitted_inflight_refines_hbm_bv
  h06_gemm128ScaleRelu : prop_of% multiWaveWmmaGemm128ScaleReluRdna3_emitted_inflight_refines_hbm_bv
  h07_gemm128Affine : prop_of% multiWaveWmmaGemm128AffineRdna3_emitted_inflight_refines_hbm_bv
  h08_gemm128AffineRelu : prop_of% multiWaveWmmaGemm128AffineReluRdna3_emitted_inflight_refines_hbm_bv
  h09_gemm128Exp2 : prop_of% multiWaveWmmaGemm128Exp2Rdna3_emitted_inflight_refines_hbm_bv
  h10_gemm128Square : prop_of% multiWaveWmmaGemm128SquareRdna3_emitted_inflight_refines_hbm_bv
  h11_gemm128ClampLow : prop_of% multiWaveWmmaGemm128ClampLowRdna3_emitted_inflight_refines_hbm_bv
  -- Track C SchedEquiv rescheduled candidates (2)
  sched_gemm128Hoisted1Deep : prop_of% gemm128Ablation1Deep_sched_emitted_inflight_refines_hbm_bv
  sched_gemm128Fast : prop_of% gemm128Fast_sched_emitted_inflight_refines_hbm_bv
  -- Class MU + FA (4)
  mu01_gemm64 : prop_of% multiWaveWmmaGemm64Rdna3_emitted_inflight_refines_hbm
  mu02_gemm128 : prop_of% multiWaveWmmaGemm128Rdna3_emitted_inflight_refines_hbm
  mu03_gemm128Unhoisted : prop_of% gemm128Ablation2x4Unhoisted_emitted_inflight_refines_hbm_bv
  fa01_flashAttn2 : prop_of% flashAttn2Rdna3_emitted_inflight_refines_hbm_bv
  -- Class W (12)
  w01_doubleBufWmma : prop_of% doubleBufWmmaGemmRdna3_emitted_inflight_refines_hbm
  w02_predicatedTailReduce : prop_of% predicatedTailReduceRdna3_emitted_inflight_refines_hbm
  w03_dualPathReduce : prop_of% dualPathReduceRdna3_emitted_inflight_refines_hbm
  w04_expSumNorm32 : prop_of% expSumNorm32Fp32Rdna3_emitted_inflight_refines_hbm
  w05_tailVecAdd : prop_of% tailVecAddU32Rdna3_emitted_inflight_refines_hbm
  w06_tailFmaAxpy : prop_of% tailFmaAxpyFp32Rdna3_emitted_inflight_refines_hbm
  w07_tailBiasRelu : prop_of% tailBiasReluFp32Rdna3_emitted_inflight_refines_hbm
  w08_tailDotReduce : prop_of% tailDotReduceU32Rdna3_emitted_inflight_refines_hbm
  w09_condAddOrMul : prop_of% condAddOrMulU32Rdna3_emitted_inflight_refines_hbm
  w10_condFaddOrFsub : prop_of% condFaddOrFsubFp32Rdna3_emitted_inflight_refines_hbm
  w11_condFmaOrFmul : prop_of% condFmaOrFmulFp32Rdna3_emitted_inflight_refines_hbm
  w12_condReluOrPass : prop_of% condReluOrPassFp32Rdna3_emitted_inflight_refines_hbm
  -- Class S (16)
  s01_multiWaveFmaReduce : prop_of% OpLean.High.Examples.multiWaveFmaReduceRdna3_emitted_inflight_refines_hbm
  s02_expSumNorm64Wg2 : prop_of% OpLean.High.Suite.expSumNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm
  s03_expSumNorm128Wg4 : prop_of% OpLean.High.Suite.expSumNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm
  s04_rmsVarNorm64Wg2 : prop_of% OpLean.High.Suite.rmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm
  s05_rmsVarNorm128Wg4 : prop_of% OpLean.High.Suite.rmsVarNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm
  s06_layerNormCore64Wg2 : prop_of% OpLean.High.Suite.layerNormCore64Wg2Fp32Rdna3_emitted_inflight_refines_hbm
  s07_residualRmsVarNorm64Wg2 : prop_of% OpLean.High.Suite.residualRmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm
  s08_l2EnergyNorm256Wg8 : prop_of% OpLean.High.Suite.l2EnergyNorm256Wg8Fp32Rdna3_emitted_inflight_refines_hbm
  s09_wg2WaveAdd : prop_of% OpLean.High.Suite.wg2WaveAddU32Rdna3_emitted_inflight_refines_hbm
  s10_wg4WaveBiasRelu : prop_of% OpLean.High.Suite.wg4WaveBiasReluFp32Rdna3_emitted_inflight_refines_hbm
  s11_wg8WaveAxpy : prop_of% OpLean.High.Suite.wg8WaveAxpyFp32Rdna3_emitted_inflight_refines_hbm
  s12_wg2WaveSumReduce : prop_of% OpLean.High.Suite.wg2WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm
  s13_wg4WaveDotReduce : prop_of% OpLean.High.Suite.wg4WaveDotReduceU32Rdna3_emitted_inflight_refines_hbm
  s14_wg4WaveCondReduce : prop_of% OpLean.High.Suite.wg4WaveCondReduceU32Rdna3_emitted_inflight_refines_hbm
  s15_wg8WaveSumReduce : prop_of% OpLean.High.Suite.wg8WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm
  s16_wg8WaveCondDotOrSum : prop_of% OpLean.High.Suite.wg8WaveCondDotOrSumFp32Rdna3_emitted_inflight_refines_hbm
  -- Class LW (4)
  lw01_allReduce : prop_of% allReduceRdna3_emitted_inflight_refines_hbm
  lw02_swizzledTranspose32 : prop_of% swizzledTransposeRdna3_emitted_inflight_refines_hbm
  lw03_wmmaGemm16 : prop_of% wmmaGemmRdna3_emitted_inflight_refines_hbm
  lw04_tiledWmmaGemm : prop_of% tiledWmmaGemmRdna3_emitted_inflight_refines_hbm
  -- Class LM (3)
  lm01_fusedFmaReduce : prop_of% fusedFmaReduceRdna3_emitted_inflight_refines_hbm
  lm02_swizzledTranspose64 : prop_of% swizzledTranspose64Rdna3_emitted_inflight_refines_hbm
  lm03_industrialWmmaGemm : prop_of% industrialWmmaGemmRdna3_emitted_inflight_refines_hbm
  -- Class LLM (8 + packBf16 textbook element spec)
  llm01_packBf16 : prop_of% OpLean.Llm.packBf16_emitted_inflight_functional
  llm01_packBf16_spec : prop_of% OpLean.Llm.packBf16_emitted_inflight_spec
  llm02_swiglu : prop_of% OpLean.Llm.swiglu_emitted_inflight_functional
  llm03_rope : prop_of% OpLean.Llm.rope_emitted_inflight_functional
  llm04_resRmsNormC2 : prop_of% OpLean.Llm.resRmsNormC2_emitted_inflight_functional
  llm05_resRmsNormC10 : prop_of% OpLean.Llm.resRmsNormC10_emitted_inflight_functional
  llm06_causalSoftmaxC2 : prop_of% OpLean.Llm.causalSoftmaxC2_emitted_inflight_functional
  llm07_causalSoftmaxC4 : prop_of% OpLean.Llm.causalSoftmaxC4_emitted_inflight_functional
  llm08_causalSoftmaxC8 : prop_of% OpLean.Llm.causalSoftmaxC8_emitted_inflight_functional

end WithHwFp

/-- **Master 58-Kernel RDNA3 (`gfx1100`) Emitted-Binary In-Flight Soundness Theorem.**
Proves `Gfx1100EmittedInflightSuite` across all 58 verified `gfx1100` kernels (universally
quantified over `[HwFp]`). -/
theorem oplean_gfx1100_emitted_inflight_sound : Gfx1100EmittedInflightSuite where
  catalogLen := gfx1100VerifiedCatalog_length
  catalogNodup := gfx1100VerifiedCatalog_slugs_nodup
  catalogReady := @gfx1100VerifiedCatalog_emitted_binary_and_inflight_ready
  h01_gemm128Hoisted1Deep := @gemm128Ablation2x4Hoisted1Deep_emitted_inflight_refines_hbm_bv
  h02_gemm128Fast := @multiWaveWmmaGemm128FastRdna3_emitted_inflight_refines_hbm_bv
  h03_gemm128Relu := @multiWaveWmmaGemm128ReluRdna3_emitted_inflight_refines_hbm_bv
  h04_gemm128Scale := @multiWaveWmmaGemm128ScaleRdna3_emitted_inflight_refines_hbm_bv
  h05_gemm128BiasAdd := @multiWaveWmmaGemm128BiasAddRdna3_emitted_inflight_refines_hbm_bv
  h06_gemm128ScaleRelu := @multiWaveWmmaGemm128ScaleReluRdna3_emitted_inflight_refines_hbm_bv
  h07_gemm128Affine := @multiWaveWmmaGemm128AffineRdna3_emitted_inflight_refines_hbm_bv
  h08_gemm128AffineRelu := @multiWaveWmmaGemm128AffineReluRdna3_emitted_inflight_refines_hbm_bv
  h09_gemm128Exp2 := @multiWaveWmmaGemm128Exp2Rdna3_emitted_inflight_refines_hbm_bv
  h10_gemm128Square := @multiWaveWmmaGemm128SquareRdna3_emitted_inflight_refines_hbm_bv
  h11_gemm128ClampLow := @multiWaveWmmaGemm128ClampLowRdna3_emitted_inflight_refines_hbm_bv
  sched_gemm128Hoisted1Deep := @gemm128Ablation1Deep_sched_emitted_inflight_refines_hbm_bv
  sched_gemm128Fast := @gemm128Fast_sched_emitted_inflight_refines_hbm_bv
  mu01_gemm64 := @multiWaveWmmaGemm64Rdna3_emitted_inflight_refines_hbm
  mu02_gemm128 := @multiWaveWmmaGemm128Rdna3_emitted_inflight_refines_hbm
  mu03_gemm128Unhoisted := @gemm128Ablation2x4Unhoisted_emitted_inflight_refines_hbm_bv
  fa01_flashAttn2 := @flashAttn2Rdna3_emitted_inflight_refines_hbm_bv
  w01_doubleBufWmma := @doubleBufWmmaGemmRdna3_emitted_inflight_refines_hbm
  w02_predicatedTailReduce := @predicatedTailReduceRdna3_emitted_inflight_refines_hbm
  w03_dualPathReduce := @dualPathReduceRdna3_emitted_inflight_refines_hbm
  w04_expSumNorm32 := @expSumNorm32Fp32Rdna3_emitted_inflight_refines_hbm
  w05_tailVecAdd := @tailVecAddU32Rdna3_emitted_inflight_refines_hbm
  w06_tailFmaAxpy := @tailFmaAxpyFp32Rdna3_emitted_inflight_refines_hbm
  w07_tailBiasRelu := @tailBiasReluFp32Rdna3_emitted_inflight_refines_hbm
  w08_tailDotReduce := @tailDotReduceU32Rdna3_emitted_inflight_refines_hbm
  w09_condAddOrMul := @condAddOrMulU32Rdna3_emitted_inflight_refines_hbm
  w10_condFaddOrFsub := @condFaddOrFsubFp32Rdna3_emitted_inflight_refines_hbm
  w11_condFmaOrFmul := @condFmaOrFmulFp32Rdna3_emitted_inflight_refines_hbm
  w12_condReluOrPass := @condReluOrPassFp32Rdna3_emitted_inflight_refines_hbm
  s01_multiWaveFmaReduce := @OpLean.High.Examples.multiWaveFmaReduceRdna3_emitted_inflight_refines_hbm
  s02_expSumNorm64Wg2 := @OpLean.High.Suite.expSumNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm
  s03_expSumNorm128Wg4 := @OpLean.High.Suite.expSumNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm
  s04_rmsVarNorm64Wg2 := @OpLean.High.Suite.rmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm
  s05_rmsVarNorm128Wg4 := @OpLean.High.Suite.rmsVarNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm
  s06_layerNormCore64Wg2 := @OpLean.High.Suite.layerNormCore64Wg2Fp32Rdna3_emitted_inflight_refines_hbm
  s07_residualRmsVarNorm64Wg2 := @OpLean.High.Suite.residualRmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm
  s08_l2EnergyNorm256Wg8 := @OpLean.High.Suite.l2EnergyNorm256Wg8Fp32Rdna3_emitted_inflight_refines_hbm
  s09_wg2WaveAdd := @OpLean.High.Suite.wg2WaveAddU32Rdna3_emitted_inflight_refines_hbm
  s10_wg4WaveBiasRelu := @OpLean.High.Suite.wg4WaveBiasReluFp32Rdna3_emitted_inflight_refines_hbm
  s11_wg8WaveAxpy := @OpLean.High.Suite.wg8WaveAxpyFp32Rdna3_emitted_inflight_refines_hbm
  s12_wg2WaveSumReduce := @OpLean.High.Suite.wg2WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm
  s13_wg4WaveDotReduce := @OpLean.High.Suite.wg4WaveDotReduceU32Rdna3_emitted_inflight_refines_hbm
  s14_wg4WaveCondReduce := @OpLean.High.Suite.wg4WaveCondReduceU32Rdna3_emitted_inflight_refines_hbm
  s15_wg8WaveSumReduce := @OpLean.High.Suite.wg8WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm
  s16_wg8WaveCondDotOrSum := @OpLean.High.Suite.wg8WaveCondDotOrSumFp32Rdna3_emitted_inflight_refines_hbm
  lw01_allReduce := @allReduceRdna3_emitted_inflight_refines_hbm
  lw02_swizzledTranspose32 := @swizzledTransposeRdna3_emitted_inflight_refines_hbm
  lw03_wmmaGemm16 := @wmmaGemmRdna3_emitted_inflight_refines_hbm
  lw04_tiledWmmaGemm := @tiledWmmaGemmRdna3_emitted_inflight_refines_hbm
  lm01_fusedFmaReduce := @fusedFmaReduceRdna3_emitted_inflight_refines_hbm
  lm02_swizzledTranspose64 := @swizzledTranspose64Rdna3_emitted_inflight_refines_hbm
  lm03_industrialWmmaGemm := @industrialWmmaGemmRdna3_emitted_inflight_refines_hbm
  llm01_packBf16 := @OpLean.Llm.packBf16_emitted_inflight_functional
  llm01_packBf16_spec := @OpLean.Llm.packBf16_emitted_inflight_spec
  llm02_swiglu := @OpLean.Llm.swiglu_emitted_inflight_functional
  llm03_rope := @OpLean.Llm.rope_emitted_inflight_functional
  llm04_resRmsNormC2 := @OpLean.Llm.resRmsNormC2_emitted_inflight_functional
  llm05_resRmsNormC10 := @OpLean.Llm.resRmsNormC10_emitted_inflight_functional
  llm06_causalSoftmaxC2 := @OpLean.Llm.causalSoftmaxC2_emitted_inflight_functional
  llm07_causalSoftmaxC4 := @OpLean.Llm.causalSoftmaxC4_emitted_inflight_functional
  llm08_causalSoftmaxC8 := @OpLean.Llm.causalSoftmaxC8_emitted_inflight_functional

end OpLean.High
