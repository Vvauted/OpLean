/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean

/-!
# Formal Assurance Audit (`#print axioms`)

Verifies that every main theorem in `OpLean` depends exclusively on Lean's standard
foundational axioms (`propext`, `Classical.choice`, `Quot.sound`) with zero `sorryAx`,
zero custom axioms, and zero reduction-oracle shortcuts.
-/

#print axioms OpLean.arithmeticIntensity_scale_hbm
#print axioms OpLean.swizzled_col_conflictFree
#print axioms OpLean.naive_col_fullConflict
#print axioms OpLean.swizzled_injective_2d
#print axioms OpLean.coalesced_aligned_one_tx
#print axioms OpLean.Sync.parity_flips_on_stage_reuse
#print axioms OpLean.Sync.no_raw_hazard
#print axioms OpLean.Sync.no_war_hazard
#print axioms OpLean.Sync.deadlock_free_terminates
#print axioms OpLean.Sync.overlappedTrace_valid
#print axioms OpLean.TraceExec.erase
#print axioms OpLean.TraceExec.frame_modifies
#print axioms OpLean.Kernels.swizzledTranspose_certified
#print axioms OpLean.Kernels.swizzledTranspose_zero_bank_conflicts
#print axioms OpLean.Kernels.tiledMatmul_eq_matmulSpec
#print axioms OpLean.Kernels.tiledGemm_hbmRead_reduction
#print axioms OpLean.Kernels.tiledGemm_read_ai_gain
#print axioms OpLean.Kernels.flashAttn_online_eq_exactAttn
#print axioms OpLean.Kernels.flashAttn_io_strictly_less

-- v0.2 SIMT machine, unified TraceExec kernels, and constant-factor optimization passes:
#print axioms OpLean.Machine.SimtCode.compile_sound
#print axioms OpLean.Machine.SimtProgExec.frame_modifies
#print axioms OpLean.Machine.SimtProgExec.instrCount_eq_length
#print axioms OpLean.Kernels.tiledGemmOp_certified
#print axioms OpLean.Kernels.flashAttnOp_certified
#print axioms OpLean.Opt.fastDiv32_exact
#print axioms OpLean.Opt.fastMod32_exact
#print axioms OpLean.Opt.simt_div32_to_fastDiv_certified
#print axioms OpLean.Opt.simt_ldg128_vectorize_certified
#print axioms OpLean.Opt.fused_3stage_hbm_3x
#print axioms OpLean.Opt.fused_residual_rmsnorm_certified
#print axioms OpLean.Opt.pipelined_balanced_2x
#print axioms OpLean.Opt.comm_overlap_savings

-- v0.3 Open-source AMD CDNA3 (gfx942) native ISA and scoreboard audit:
#print axioms OpLean.AMDGPU.checkScoreboard_sound
#print axioms OpLean.AMDGPU.cdna3_doublebuf_vmcnt1_safe
#print axioms OpLean.AMDGPU.cdna3_bug_vmcnt2_fails
#print axioms OpLean.AMDGPU.cdna3_vmcnt1_hides_latency
#print axioms OpLean.AMDGPU.cdna3_occupancy_4_waves
#print axioms OpLean.AMDGPU.cdna3_lds_swizzle_zero_bank_conflicts
#print axioms OpLean.AMDGPU.Cdna3ProgExec.frame_modifies
#print axioms OpLean.AMDGPU.Cdna3ProgExec.zero_spills_sound
#print axioms OpLean.AMDGPU.cdna3_fastDiv32_certified
#print axioms OpLean.AMDGPU.cdna3_global_load_dwordx4_certified

-- v0.4 Official AMD XML ISA spec, cyclic CFG scoreboard verification, and multi-width LDS audit:
#print axioms OpLean.AMDGPU.cdna3_meta_to_sb_preserves_scratch
#print axioms OpLean.AMDGPU.lookup_global_load_dwordx4_vmcnt
#print axioms OpLean.AMDGPU.checkCfgInvariant_sound
#print axioms OpLean.AMDGPU.checkCfgRegInvariant_sound
#print axioms OpLean.AMDGPU.cdna3_cfg_doublebuf_loop_safe
#print axioms OpLean.AMDGPU.cdna3_cfg_dma_pingpong_reg_safe
#print axioms OpLean.AMDGPU.cdna3_cfg_dma_lds_bug_not_safe
#print axioms OpLean.AMDGPU.cdna3_cfg_waitcnt_relax_certified
#print axioms OpLean.AMDGPU.cdna3_lds_b128_swizzle_conflict_free
#print axioms OpLean.AMDGPU.cdna3_lds_b64_swizzle_conflict_free
#print axioms OpLean.AMDGPU.cdna3_lds_padded_b32_conflict_free
#print axioms OpLean.AMDGPU.cdna3_lds_b128_naive_stride32_conflict

-- v0.5 Pure-Lean hardware bitfield decoding & Granlund-Montgomery decidability proofs:
#print axioms OpLean.AMDGPU.decodeWaitcntSimm16_zero
#print axioms OpLean.AMDGPU.decodeWaitcntSimm16_vmcnt1_only
#print axioms OpLean.AMDGPU.decodeWaitcntSimm16_nop
#print axioms OpLean.AMDGPU.decodeBranchTarget_backward_loop
#print axioms OpLean.AMDGPU.checkGranlundMontgomeryBool_sound

-- v1.0 OpLean.Lang DSL, certified CDNA3 codec & compiler soundness, and 4 VerifiedKernel examples:
#print axioms OpLean.AMDGPU.decodeWaitcntSimm16_encode
#print axioms OpLean.AMDGPU.decodeWaitcntSimm16_encode_vmOnly
#print axioms OpLean.AMDGPU.decodeWaitcntSimm16_encode_lgkmOnly
#print axioms OpLean.AMDGPU.decodeBranchTarget_encode_fwd
#print axioms OpLean.AMDGPU.decodeBranchTarget_encode_bwd
#print axioms OpLean.Lang.compileKernel_toSbCfg_safe
#print axioms OpLean.Lang.compileKernel_toSbCfg_regSafe
#print axioms OpLean.Lang.compileKernel_zero_spill
#print axioms OpLean.Lang.compileKernel_lds_within_mi300x
#print axioms OpLean.Lang.GSyncSplit.toTriple_predSplit
#print axioms OpLean.Lang.IsLittleO_nat.linear_vs_sq
#print axioms OpLean.Lang.potential_cost_bound
#print axioms OpLean.Examples.SwizzledTranspose.verified
#print axioms OpLean.Examples.SwizzledTranspose.compiled_cfgSafe
#print axioms OpLean.Examples.TiledMfmaGemm.verified
#print axioms OpLean.Examples.TiledMfmaGemm.compiled_cfgSafe
#print axioms OpLean.Examples.FlashAttentionKernel.verified
#print axioms OpLean.Examples.FlashAttentionKernel.compiled_cfgSafe
#print axioms OpLean.Examples.AllReduceKernel.verified
#print axioms OpLean.Examples.AllReduceKernel.compiled_cfgSafe

-- v2.0 Full AMDHSA ABI, real address arithmetic, and direct machine-code to HBM refinement:
#print axioms OpLean.Lang.runCdna3Program_sound
#print axioms OpLean.Lang.compileKernel_exec_of_body
#print axioms OpLean.Lang.compileKernel_exec_of_exists
#print axioms OpLean.Lang.compileStmtAux_steps_forRange
#print axioms OpLean.Lang.compileStmtAux_steps_pingPong
#print axioms OpLean.Examples.SwizzledTranspose.abi_valid
#print axioms OpLean.Examples.SwizzledTranspose.transpose_machine_refines_hbm
#print axioms OpLean.Examples.SwizzledTranspose.transpose_grid_machine_refines_hbm
#print axioms OpLean.Examples.TiledMfmaGemm.abi_valid
#print axioms OpLean.Examples.TiledMfmaGemm.gemm_machine_refines_hbm
#print axioms OpLean.Examples.FlashAttentionKernel.abi_valid
#print axioms OpLean.Examples.FlashAttentionKernel.flash_machine_refines_hbm
#print axioms OpLean.Examples.AllReduceRdna3.abi_valid
#print axioms OpLean.Examples.AllReduceRdna3.allReduce_rdna3_bv_refines_hbm
#print axioms OpLean.Examples.SwizzledTransposeRdna3.abi_valid
#print axioms OpLean.Examples.SwizzledTransposeRdna3.rdna3_swizzle_conflict_free
#print axioms OpLean.Examples.SwizzledTransposeRdna3.swizzledTranspose_rdna3_bv_refines_hbm
#print axioms OpLean.Examples.WmmaGemmRdna3.abi_valid
#print axioms OpLean.Examples.WmmaGemmRdna3.wmmaGemm_rdna3_bv_refines_hbm
#print axioms OpLean.AMDGPU.decodeWaitcntSimm16Rdna3_encode
#print axioms OpLean.AMDGPU.decodeWaitcntSimm16Rdna3_encode_vmOnly
#print axioms OpLean.AMDGPU.decodeWaitcntSimm16Rdna3_encode_lgkmOnly
#print axioms OpLean.AMDGPU.decodeWaitcntVscntRdna3_encode
#print axioms OpLean.AMDGPU.rdna3WavesPerSimd_le_96_wave32
#print axioms OpLean.AMDGPU.rdna3_meta_to_sb_preserves_scratch
#print axioms OpLean.Lang.runBvProgram_sound
#print axioms OpLean.Lang.f32Mul_nat
#print axioms OpLean.Lang.f32Add_nat
#print axioms OpLean.Lang.wmmaDot16Bf16F32_nat
#print axioms OpLean.Examples.AllReduceKernel.abi_valid
#print axioms OpLean.Examples.AllReduceKernel.allReduce_machine_refines_hbm

-- Word, ABI packing, and MemRep automation lemmas:
#print axioms OpLean.Lang.bv64_add_cancel_eq_iff
#print axioms OpLean.Lang.bv32_and_mask_ofNat
#print axioms OpLean.Lang.tile_cell_lt_2p32
#print axioms OpLean.Lang.packBvKernarg_u64_hi
#print axioms OpLean.Lang.packNatKernarg_u64_hi
#print axioms OpLean.Lang.bvWriteLanes_frame_of_sub
#print axioms OpLean.Lang.Tile2DRep.store_row_step
#print axioms OpLean.Lang.wmmaDot_of_bf16Tiles
#print axioms OpLean.Lang.bvWriteLanesNatWidth_b128_eq_of_inj
#print axioms OpLean.Lang.compileStmtAux_bv_steps_pingPong
#print axioms OpLean.Lang.SymbolicExec.BitVec.roofBvWP_pingPong
#print axioms OpLean.Lang.wmmaDot_of_loadedRegs

-- Zero-Mathlib AMDGPU ISA encoding/decoding soundness (EncodeSound):
#print axioms OpLean.AMDGPU.Rdna3DecodedWord.decodeWord_encodeWord
#print axioms OpLean.AMDGPU.Rdna3DecodedWord.decodeBytes_encodeBytes
#print axioms OpLean.AMDGPU.lowerCdna3InstrRdna3_wf
#print axioms OpLean.AMDGPU.rdna3_encode_decode_instr_sound
#print axioms OpLean.AMDGPU.rdna3_waitcnt_roundtrip
#print axioms OpLean.AMDGPU.rdna3_waitcnt_vscnt_roundtrip
#print axioms OpLean.AMDGPU.rdna3_branch_roundtrip
#print axioms OpLean.AMDGPU.Cdna3DecodedWord.decodeWord_encodeWord
#print axioms OpLean.AMDGPU.Cdna3DecodedWord.decodeBytes_encodeBytes
#print axioms OpLean.AMDGPU.lowerCdna3InstrCdna3_wf
#print axioms OpLean.AMDGPU.cdna3_encode_decode_instr_sound
#print axioms OpLean.AMDGPU.cdna3_waitcnt_roundtrip
#print axioms OpLean.AMDGPU.cdna3_branch_roundtrip

-- Verified Multi-CTA Double-Buffered RDNA3 WMMA GEMM:
#print axioms OpLean.Examples.TiledWmmaGemmRdna3.sync_safe
#print axioms OpLean.Examples.TiledWmmaGemmRdna3.layout_safe
#print axioms OpLean.Examples.TiledWmmaGemmRdna3.abi_valid
#print axioms OpLean.Examples.TiledWmmaGemmRdna3.realizable_16waves
#print axioms OpLean.Examples.TiledWmmaGemmRdna3.rdna3_wmma_lds_b128_conflict_free
#print axioms OpLean.Examples.TiledWmmaGemmRdna3.cost_bound
#print axioms OpLean.Examples.TiledWmmaGemmRdna3.tiledWmmaGemm_rdna3_bv_refines_hbm
#print axioms OpLean.Examples.TiledWmmaGemmRdna3.compiled_cfgSafe

-- Whole-program AMDGPU encoding/relocation & 64B ELF descriptor soundness:
#print axioms OpLean.AMDGPU.encodeProgramRdna3Verified_ok_sound
#print axioms OpLean.AMDGPU.encodeProgramCdna3Verified_ok_sound
#print axioms OpLean.AMDGPU.unpackKernelDescriptor_packKernelDescriptor

-- Verified fallthrough branch elision (BlockCoalesce):
#print axioms OpLean.Lang.elideFallthrough_preserves_cfgSafe
#print axioms OpLean.Lang.elideFallthrough_preserves_cfgRegSafe
#print axioms OpLean.Lang.elideFallthrough_preserves_bvCfgExec
#print axioms OpLean.Lang.runBvFallthroughProgram_sound

-- Multi-wave workgroup operational semantics & barrier-epoch confluence (WorkgroupSem):
#print axioms OpLean.Lang.wgEpoch_readOnly_confluent
#print axioms OpLean.Lang.wgEpoch_ldsWrite_confluent
#print axioms OpLean.Lang.wgEpoch_hbmWrite_confluent
#print axioms OpLean.Lang.compileStmtAux_wg_steps_pingPong
#print axioms OpLean.Lang.runBvWorkgroupProgram_sound

-- Verified Industrial 8-Wave RDNA3 128x128x32 WMMA GEMM (IndustrialWmmaGemmRdna3):
#print axioms OpLean.Examples.IndustrialWmmaGemmRdna3.sync_safe
#print axioms OpLean.Examples.IndustrialWmmaGemmRdna3.layout_safe
#print axioms OpLean.Examples.IndustrialWmmaGemmRdna3.abi_valid
#print axioms OpLean.Examples.IndustrialWmmaGemmRdna3.realizable_12waves
#print axioms OpLean.Examples.IndustrialWmmaGemmRdna3.cost_bound
#print axioms OpLean.Examples.IndustrialWmmaGemmRdna3.hbm_read_8x_reduction
#print axioms OpLean.Examples.IndustrialWmmaGemmRdna3.industrial_lds_b128_conflict_free
#print axioms OpLean.Examples.IndustrialWmmaGemmRdna3.industrialWmmaGemm_rdna3_wg_refines_hbm
#print axioms OpLean.Examples.IndustrialWmmaGemmRdna3.compiled_cfgSafe
#print axioms OpLean.Examples.IndustrialWmmaGemmRdna3.compiledOptimized_cfgSafe
#print axioms OpLean.Examples.IndustrialWmmaGemmRdna3.industrialWmmaGemm_rdna3_opt_wg_refines_hbm

-- BitVec FMA, structured workgroup WP rules, and fallthrough elision (BitVecMachineSem, WorkgroupSem, BlockCoalesceWg, Verified):
#print axioms OpLean.Lang.f32Fma_nat
#print axioms OpLean.Lang.roofWgWP_forRange
#print axioms OpLean.Lang.roofWgWP_ifScalar
#print axioms OpLean.Lang.roofWgWP_predSplit
#print axioms OpLean.Lang.roofWgWP_pingPong
#print axioms OpLean.Lang.elideFallthrough_preserves_bvWgExec
#print axioms OpLean.Lang.runBvWgFallthroughProgram_sound
#print axioms OpLean.Lang.VerifiedKernel.compiledOptimized_bvWgExec_iff

-- Verified 4-Wave RDNA3 64x64 XOR-Swizzled Transpose (SwizzledTransposeMultiWaveRdna3):
#print axioms OpLean.Examples.SwizzledTransposeMultiWaveRdna3.sync_safe
#print axioms OpLean.Examples.SwizzledTransposeMultiWaveRdna3.layout_safe
#print axioms OpLean.Examples.SwizzledTransposeMultiWaveRdna3.abi_valid
#print axioms OpLean.Examples.SwizzledTransposeMultiWaveRdna3.realizable_16waves
#print axioms OpLean.Examples.SwizzledTransposeMultiWaveRdna3.cost_bound
#print axioms OpLean.Examples.SwizzledTransposeMultiWaveRdna3.lds_conflict_free
#print axioms OpLean.Examples.SwizzledTransposeMultiWaveRdna3.swizzledTranspose64_rdna3_wg_refines_hbm
#print axioms OpLean.Examples.SwizzledTransposeMultiWaveRdna3.swizzledTranspose64_rdna3_opt_wg_refines_hbm
#print axioms OpLean.Examples.SwizzledTransposeMultiWaveRdna3.compiled_cfgSafe
#print axioms OpLean.Examples.SwizzledTransposeMultiWaveRdna3.compiledOptimized_cfgSafe

-- Verified 4-Wave RDNA3 Fused FMA + 128-Lane Butterfly Reduction (FusedFmaReduceRdna3):
#print axioms OpLean.Examples.FusedFmaReduceRdna3.sync_safe
#print axioms OpLean.Examples.FusedFmaReduceRdna3.layout_safe
#print axioms OpLean.Examples.FusedFmaReduceRdna3.abi_valid
#print axioms OpLean.Examples.FusedFmaReduceRdna3.realizable_16waves
#print axioms OpLean.Examples.FusedFmaReduceRdna3.cost_bound
#print axioms OpLean.Examples.FusedFmaReduceRdna3.lds_butterfly_conflict_free
#print axioms OpLean.Examples.FusedFmaReduceRdna3.bSum_eq_range_sum
#print axioms OpLean.Examples.FusedFmaReduceRdna3.fusedFmaReduce_rdna3_wg_refines_hbm
#print axioms OpLean.Examples.FusedFmaReduceRdna3.fusedFmaReduce_rdna3_opt_wg_refines_hbm
#print axioms OpLean.Examples.FusedFmaReduceRdna3.compiled_cfgSafe
#print axioms OpLean.Examples.FusedFmaReduceRdna3.compiledOptimized_cfgSafe

-- Accelerated Bitmask Certificates, MOP=MFP Completeness & Counterexample Witnesses,
-- CDNA3 Synchronous s_nop Hazards, and Zero-TCB Binary-to-CFG Lifters:
#print axioms OpLean.AMDGPU.checkCfgTrieSafe_sound
#print axioms OpLean.AMDGPU.checkCfgTrieRegSafe_sound
#print axioms OpLean.AMDGPU.checkCfgMaskSafe_sound
#print axioms OpLean.AMDGPU.checkCfgMaskRegSafe_sound
#print axioms OpLean.AMDGPU.slotHasReg_slotJoin
#print axioms OpLean.AMDGPU.exactQueueJoin_push
#print axioms OpLean.AMDGPU.exactQueueJoin_take
#print axioms OpLean.AMDGPU.checkRegFailWitness_not_cfgRegSafe
#print axioms OpLean.AMDGPU.checkFullFailWitness_not_cfgSafe
#print axioms OpLean.AMDGPU.checkAuditRegCertificate_dichotomy
#print axioms OpLean.AMDGPU.checkCfgNopTrieSafe_sound
#print axioms OpLean.AMDGPU.checkCfgNopSafe_sound
#print axioms OpLean.AMDGPU.cdna3_mfma_4pass_snop_exact_7_wait_states
#print axioms OpLean.AMDGPU.checkBinaryFullHardwareTrieSafe_sound
#print axioms OpLean.AMDGPU.checkBinaryRegAndNopTrieSafe_sound
#print axioms OpLean.AMDGPU.checkBinarySbTrieSafe_sound
#print axioms OpLean.AMDGPU.checkBinarySbRegTrieSafe_sound
#print axioms OpLean.AMDGPU.checkBinaryFullHardwareSafe_sound
#print axioms OpLean.AMDGPU.checkBinaryRegAndNopSafe_sound
#print axioms OpLean.AMDGPU.checkBinarySbSafe_sound
#print axioms OpLean.AMDGPU.checkBinarySbRegSafe_sound

-- Proof-Carrying In-Place Binary Optimizer (BinaryPatch), Path-Sensitive Scalar
-- Branch Pruning (ScalarFeasibility), CDNA4 gfx950 s_nop, and Hopper SM90/SM100 CFG:
#print axioms OpLean.AMDGPU.cdna3_intervening_4pass_mfma_advances_4_wait_states
#print axioms OpLean.AMDGPU.cdna4_gfx950_mfma_4pass_requires_8_wait_states
#print axioms OpLean.AMDGPU.applyVerifiedPatches_length
#print axioms OpLean.AMDGPU.checkPatchedBinaryFullHardwareTrieSafe_sound
#print axioms OpLean.AMDGPU.checkPatchedBinaryRegAndNopTrieSafe_sound
#print axioms OpLean.AMDGPU.checkPatchedBinarySbTrieSafe_sound
#print axioms OpLean.AMDGPU.checkPatchedBinarySbRegTrieSafe_sound
#print axioms OpLean.AMDGPU.checkScalarPathInfeasible_sound
#print axioms OpLean.AMDGPU.dense_fmha_bypass_infeasible_certified
#print axioms OpLean.Sync.hopperQueueJoin_wait_exact
#print axioms OpLean.Sync.checkHopperCfgTrieSafe_sound
#print axioms OpLean.Sync.checkHopperCfgSafe_sound
#print axioms OpLean.Sync.checkHopperFailWitness_not_safe
#print axioms OpLean.Sync.hopper_doublebuf_wgmma_wait1_safe
#print axioms OpLean.Sync.hopper_bug_wait1_epilog_refuted

-- High-Level Tile/Triton DSL Semantics (TritonSem) & Universal Parameterized Async Hardware Core (UniversalAsync):
#print axioms OpLean.Tile.checkTileBugWitness_refutes
#print axioms OpLean.Tile.checkTileGridSafe_mem_sound
#print axioms OpLean.Tile.checkTileCfgFailWitness_not_safe
#print axioms OpLean.Tile.checkTileCfgPointTrieSafe_sound
#print axioms OpLean.Tile.checkTileCfgGridTriesSafe_mem_sound
#print axioms OpLean.Tile.checkTileCfgGridZipSafe_mem_sound
#print axioms OpLean.Tile.checkTileCfgGridSolved_mem_sound
#print axioms OpLean.Tile.triton_bug_max_with_zero_other_refuted
#print axioms OpLean.Tile.triton_bug_i32_large_stride_overflow_refuted
#print axioms OpLean.Tile.triton_bug_all_masked_softmax_nan_refuted
#print axioms OpLean.Tile.triton_bug_mul_mask_neginf_nan_refuted
#print axioms OpLean.Tile.triton_bug_zero_row_dynamic_quant_nan_refuted
#print axioms OpLean.Hardware.checkUniversalCfgTrieSafe_sound
#print axioms OpLean.Hardware.checkUniversalFailWitness_not_safe
#print axioms OpLean.Hardware.universal_cub_temp_storage_race_refuted
#print axioms OpLean.Hardware.universal_conditional_tma_expect_tx_deadlock_refuted
#print axioms OpLean.Hardware.universal_spec_distinguishes_in_order_waw
#print axioms OpLean.Hardware.universal_cross_cta_missing_release_fence_refuted

-- High-Level Algebraic, Numerical & Spatial DSL Semantics (HighLevelSem):
#print axioms OpLean.Tile.HlCone.le_refl
#print axioms OpLean.Tile.HlCone.le_trans
#print axioms OpLean.Tile.HlCone.join_lub
#print axioms OpLean.Tile.checkHlCfgTrieSafe_sound
#print axioms OpLean.Tile.checkHlFailPath_not_safe
#print axioms OpLean.Tile.hl_noncausal_logcumsumexp_refuted
#print axioms OpLean.Tile.hl_causal_associative_logcumsumexp_proved
#print axioms OpLean.Tile.hl_cumprod_bwd_subtraction_refuted
#print axioms OpLean.Tile.hl_cumprod_bwd_reverse_scan_proved
#print axioms OpLean.Tile.hl_naive_variance_cancellation_refuted
#print axioms OpLean.Tile.hl_fp16_reduce_overflow_refuted
#print axioms OpLean.Tile.hl_fp32_upcast_reduce_proved
#print axioms OpLean.Tile.hl_zero_pad_tie_count_refuted
#print axioms OpLean.Tile.hl_triton3_zero_fill_dot_proved

-- Exact Real Numerical Stability & Algebraic Operator Laws (OpLean.Kernels.NumericalLaws):
#print axioms OpLean.Kernels.onlineLseCombine_assoc
#print axioms OpLean.Kernels.onlineLseCombine_invariant
#print axioms OpLean.Kernels.onlineLse_eval_eq_exact
#print axioms OpLean.Kernels.onlineLse_causal_shift_nonpos
#print axioms OpLean.Kernels.reverseSuffixSum_nonneg
#print axioms OpLean.Kernels.reverseSuffixSum_step
#print axioms OpLean.Kernels.centeredVar_nonneg
#print axioms OpLean.Kernels.centeredVar_shift_invariant
#print axioms OpLean.Kernels.centeredVar_const_zero
#print axioms OpLean.Kernels.gnBwdDot_split

-- Automated Low-Level Proof Gap Discharge & Strong High-Level IR (AutoVerify, Lowering, Examples):
#print axioms OpLean.Lang.insertAutoSync_preserves_io_flops
#print axioms OpLean.Lang.checkSyncAuto_sound
#print axioms OpLean.Lang.checkLayoutSafeBool_sound
#print axioms OpLean.Lang.checkAbiValidBool_sound
#print axioms OpLean.Lang.checkRealizableBool_sound
#print axioms OpLean.High.lowerHStmtRaw_io_flops_eq
#print axioms OpLean.High.lowerHKernel_io_flops_eq
#print axioms OpLean.High.lowerHKernel_ai_eq
#print axioms OpLean.High.lowerHKernel_computeBound_iff
#print axioms OpLean.High.Examples.fusedResidualRmsNorm_high_spec
#print axioms OpLean.High.Examples.fusedResidualRmsNormVerified
#print axioms OpLean.High.Examples.doubleBufSwizzledGemm_high_spec
#print axioms OpLean.High.Examples.doubleBufSwizzledGemmVerified
#print axioms OpLean.High.Examples.oversizedLdsGemm_diagnosed
#print axioms OpLean.High.Examples.linearConflictGemm_diagnosed

-- Structured Wait-Elision, Generalized Butterfly & End-to-End Refinement (OpLean.High.Refinement, Evolution 4A/4B):
#print axioms OpLean.High.insertAutoSync_preserves_bvExec
#print axioms OpLean.High.bvGStmtWP_implies_bvCfgExec
#print axioms OpLean.High.insertAutoSync_preserves_bvWgExec
#print axioms OpLean.High.bvWgGStmtWP_implies_bvWgExec
#print axioms OpLean.High.bSumNat_eq_range_sum
#print axioms OpLean.High.butterflyFloat_eq_nat
#print axioms OpLean.High.lowerHKernel_refines_bvCfgExec
#print axioms OpLean.High.lowerHKernel_refines_bvWgExec
#print axioms OpLean.High.Examples.dualPathReduceRdna3Verified
#print axioms OpLean.High.Examples.dualPathReduceRdna3_bv_refines_hbm
#print axioms OpLean.High.Examples.multiWaveFmaReduceRdna3Verified
#print axioms OpLean.High.Examples.multiWaveFmaReduceRdna3_wg_refines_hbm
#print axioms OpLean.High.lowerHKernel_matrix_refines_bvCfgExec_wp
#print axioms OpLean.High.Examples.doubleBufWmmaGemmRdna3Verified
#print axioms OpLean.High.Examples.doubleBufWmmaGemmRdna3_bv_refines_hbm
#print axioms OpLean.High.Examples.predicatedTailReduceRdna3Verified
#print axioms OpLean.High.Examples.predicatedTailReduceRdna3_bv_refines_hbm
#print axioms OpLean.High.lowerHKernelToHopper_safe
#print axioms OpLean.High.Examples.doubleBufWmmaGemmRdna3_hopper_safe
#print axioms OpLean.High.Examples.predicatedTailReduceRdna3_hopper_safe
#print axioms OpLean.AMDGPU.assembleAmdgpuCoBytes_ehdr
#print axioms OpLean.AMDGPU.assembleAmdgpuCoBytes_rodata_extract
#print axioms OpLean.AMDGPU.assembleAmdgpuCoBytes_text_extract
#print axioms OpLean.High.checkProgramEncodeBool_sound
#print axioms OpLean.High.abiInitBvWaveState_aligns_descriptor
#print axioms OpLean.High.abiInitBvWorkgroupState_aligns_descriptor
#print axioms OpLean.High.verifiedKernel_elfCo_sound
#print axioms OpLean.High.strongIR_wave_to_elfCo_sound
#print axioms OpLean.High.strongIR_wg_to_elfCo_sound
#print axioms OpLean.High.strongIR_matrix_to_elfCo_sound
#print axioms OpLean.High.doubleBufWmmaGemmRdna3_elfCo_vertical_sound
#print axioms OpLean.High.predicatedTailReduceRdna3_elfCo_vertical_sound
#print axioms OpLean.High.dualPathReduceRdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveFmaReduceRdna3_elfCo_vertical_sound
#print axioms OpLean.High.fusedResidualRmsNorm_elfCo_vertical_sound
#print axioms OpLean.High.doubleBufSwizzledGemm_elfCo_vertical_sound
#print axioms OpLean.High.lowerHKernel_wgMatrix_refines_bvWgExec_wp
#print axioms OpLean.High.strongIR_wgMatrix_to_elfCo_sound
#print axioms OpLean.High.multiWaveWmmaGemm64Rdna3_wg_refines_hbm
#print axioms OpLean.High.multiWaveWmmaGemm128Rdna3_wg_refines_hbm
#print axioms OpLean.High.multiWaveWmmaGemm64Rdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128Rdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm64Rdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128Rdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128FastRdna3_wg_refines_hbm
#print axioms OpLean.High.multiWaveWmmaGemm128FastRdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128FastRdna3_hopper_safe
#print axioms OpLean.High.wmmaBlockDotBv_nat
#print axioms OpLean.High.multiWaveWmmaGemm128FastRdna3_wg_refines_hbm_bv
#print axioms OpLean.High.flashAttn2Rdna3_hopper_safe
#print axioms OpLean.High.flashAttn2Rdna3_elfCo_vertical_sound
#print axioms OpLean.High.flashAttn2Rdna3_wg_refines_hbm_bv
#print axioms OpLean.High.verifiedKernel_elfCo_sound_opt
#print axioms OpLean.High.strongIR_wgMatrix_to_elfCo_opt_sound
#print axioms OpLean.High.multiWaveWmmaGemm64Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128FastRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.flashAttn2Rdna3_opt_elfCo_vertical_sound

#print axioms OpLean.AMDGPU.dsWrite_globalLoad_war_rejected
#print axioms OpLean.AMDGPU.dsWrite_globalLoad_fixed_safe
#print axioms OpLean.AMDGPU.smem_nonzero_lgkmcnt_oof_rejected
#print axioms OpLean.AMDGPU.smem_zero_lgkmcnt_fixed_safe
#print axioms OpLean.High.missingSyncThreads_fails_barrierDiscipline
#print axioms OpLean.Lang.bvWgBarrierDrf_reduces_async_to_lockstep
#print axioms OpLean.Lang.missingBarrier_async_race
#print axioms OpLean.Lang.withBarrier_async_deterministic
#print axioms OpLean.High.multiWaveWmmaGemm128ReluRdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128ReluRdna3_wg_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ReluRdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128ReluRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.gemm128Ablation2x4Unhoisted_wf
#print axioms OpLean.High.gemm128Ablation2x4Hoisted1Deep_wf
#print axioms OpLean.High.wgGemm128Ablation1Deep_refines_hbm_bv
#print axioms OpLean.High.gemm128Ablation2x4Hoisted1Deep_wg_refines_hbm_bv
#print axioms OpLean.High.gemm128Ablation2x4Unhoisted_wg_refines_hbm_bv
#print axioms OpLean.High.gemm128Ablation2x4Hoisted1Deep_elfCo_vertical_sound
#print axioms OpLean.High.gemm128Ablation2x4Hoisted1Deep_opt_elfCo_vertical_sound
#print axioms OpLean.High.gemm128Ablation2x4Hoisted1Deep_barrierDrf
#print axioms OpLean.High.gemm128Ablation2x4Hoisted1Deep_async_eq_lockstep
#print axioms OpLean.High.Suite.tailVecAddU32Rdna3_bv_refines_hbm
#print axioms OpLean.High.Suite.tailVecAddU32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.tailFmaAxpyFp32Rdna3_bv_refines_hbm
#print axioms OpLean.High.Suite.tailFmaAxpyFp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.tailBiasReluFp32Rdna3_bv_refines_hbm
#print axioms OpLean.High.Suite.tailBiasReluFp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.tailDotReduceU32Rdna3_bv_refines_hbm
#print axioms OpLean.High.Suite.tailDotReduceU32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.condAddOrMulU32Rdna3_bv_refines_hbm
#print axioms OpLean.High.Suite.condAddOrMulU32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.condFaddOrFsubFp32Rdna3_bv_refines_hbm
#print axioms OpLean.High.Suite.condFaddOrFsubFp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.condFmaOrFmulFp32Rdna3_bv_refines_hbm
#print axioms OpLean.High.Suite.condFmaOrFmulFp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.condReluOrPassFp32Rdna3_bv_refines_hbm
#print axioms OpLean.High.Suite.condReluOrPassFp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.wg2WaveAddU32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.wg2WaveAddU32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.wg4WaveBiasReluFp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.wg4WaveBiasReluFp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.wg8WaveAxpyFp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.wg8WaveAxpyFp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.wg2WaveSumReduceU32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.wg2WaveSumReduceU32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.wg4WaveDotReduceU32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.wg4WaveDotReduceU32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.wg4WaveCondReduceU32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.wg4WaveCondReduceU32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.wg8WaveSumReduceU32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.wg8WaveSumReduceU32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleRdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleRdna3_wg_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleRdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.AMDGPU.mixed_lds_smem_nonzero_lgkmcnt_rejected
#print axioms OpLean.AMDGPU.mixed_lds_smem_zero_lgkmcnt_fixed_safe
#print axioms OpLean.AMDGPU.dsWrite_valu_war_rejected
#print axioms OpLean.AMDGPU.dsWrite_dsLoad_war_rejected
#print axioms OpLean.AMDGPU.dsWrite_globalLoad_disjoint_safe
#print axioms OpLean.High.checkBarrierDiscipline_implies_barrierDrf
#print axioms OpLean.High.checkBarrierDiscipline_implies_async_eq_lockstep
#print axioms OpLean.High.multiWaveWmmaGemm128FastRdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128FastRdna3_async_eq_lockstep
#print axioms OpLean.High.multiWaveWmmaGemm128FastRdna3_storeSites
#print axioms OpLean.High.multiWaveWmmaGemm128FastRdna3_storeSites_spec
#print axioms OpLean.High.mw128FastLayoutC_rowBase
#print axioms OpLean.High.mw128FastLayoutC_colBase
#print axioms OpLean.High.mw128FastLayoutC_gridRow
#print axioms OpLean.High.mw128FastLayoutC_gridCol
#print axioms OpLean.High.tensorByteRegion_disjoint
#print axioms OpLean.High.gemm128Fast_hbmWriteBoundsOk
#print axioms OpLean.High.gemm128FastUnrollEnv
#print axioms OpLean.High.bv64_ofNat_add_ofNat_toNat
#print axioms OpLean.High.gemm128FastDemo_noAlias
#print axioms OpLean.High.gemm128FastDemoU32s_one
#print axioms OpLean.High.gemm128FastDemo_hN128
#print axioms OpLean.High.gemm128FastDemo_hBoundC
#print axioms OpLean.High.gemm128FastDemo_hFitC
#print axioms OpLean.High.gemm128FastDemoUnrollEnv
#print axioms OpLean.High.multiWaveWmmaGemm128FastRdna3_unrollEnv_nonempty
#print axioms OpLean.High.multiWaveWmmaGemm128FastRdna3_unrollEnv_regions_nonempty
#print axioms OpLean.High.multiWaveWmmaGemm128ReluRdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128ReluRdna3_async_eq_lockstep
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleRdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleRdna3_async_eq_lockstep
#print axioms OpLean.High.flashAttn2Rdna3_barrierDrf
#print axioms OpLean.High.flashAttn2Rdna3_async_eq_lockstep
#print axioms OpLean.High.doubleBufWmmaGemmRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.predicatedTailReduceRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.dualPathReduceRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveFmaReduceRdna3_opt_elfCo_vertical_sound

-- Suite A: Multi-Stage Reductions & Normalizations (SuiteNormReduce)
#print axioms OpLean.High.Suite.expSumNorm32Fp32Rdna3_bv_refines_hbm
#print axioms OpLean.High.Suite.expSumNorm32Fp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.expSumNorm64Wg2Fp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.expSumNorm64Wg2Fp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.expSumNorm128Wg4Fp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.expSumNorm128Wg4Fp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.rmsVarNorm64Wg2Fp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.rmsVarNorm64Wg2Fp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.rmsVarNorm128Wg4Fp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.rmsVarNorm128Wg4Fp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.layerNormCore64Wg2Fp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.layerNormCore64Wg2Fp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.residualRmsVarNorm64Wg2Fp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.residualRmsVarNorm64Wg2Fp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.l2EnergyNorm256Wg8Fp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.l2EnergyNorm256Wg8Fp32Rdna3_opt_elfCo_vertical_sound

-- Suite D 8th kernel: 8-wave conditional dot/sum FP32
#print axioms OpLean.High.Suite.wg8WaveCondDotOrSumFp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.wg8WaveCondDotOrSumFp32Rdna3_opt_elfCo_vertical_sound

-- Suite B: 7 additional hoisted 128x128x32 GEMM epilogues
#print axioms OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_wg_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_async_eq_lockstep
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_wg_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_async_eq_lockstep
#print axioms OpLean.High.multiWaveWmmaGemm128AffineRdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128AffineRdna3_wg_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128AffineRdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128AffineRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128AffineRdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128AffineRdna3_async_eq_lockstep
#print axioms OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_wg_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_async_eq_lockstep
#print axioms OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_wg_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_async_eq_lockstep
#print axioms OpLean.High.multiWaveWmmaGemm128SquareRdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128SquareRdna3_wg_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128SquareRdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128SquareRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128SquareRdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128SquareRdna3_async_eq_lockstep
#print axioms OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_wg_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_async_eq_lockstep

-- Suite A: Multi-Stage Reductions & Normalizations (SuiteNormReduce)
#print axioms OpLean.High.Suite.expSumNorm32Fp32Rdna3_bv_refines_hbm
#print axioms OpLean.High.Suite.expSumNorm32Fp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.expSumNorm64Wg2Fp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.expSumNorm64Wg2Fp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.expSumNorm128Wg4Fp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.expSumNorm128Wg4Fp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.rmsVarNorm64Wg2Fp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.rmsVarNorm64Wg2Fp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.rmsVarNorm128Wg4Fp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.rmsVarNorm128Wg4Fp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.layerNormCore64Wg2Fp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.layerNormCore64Wg2Fp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.residualRmsVarNorm64Wg2Fp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.residualRmsVarNorm64Wg2Fp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.l2EnergyNorm256Wg8Fp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.l2EnergyNorm256Wg8Fp32Rdna3_opt_elfCo_vertical_sound

-- Suite D 8th kernel: 8-wave conditional dot/sum FP32
#print axioms OpLean.High.Suite.wg8WaveCondDotOrSumFp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.wg8WaveCondDotOrSumFp32Rdna3_opt_elfCo_vertical_sound

-- Suite B: 7 additional hoisted 128x128x32 GEMM epilogues
#print axioms OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_wg_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_async_eq_lockstep
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_wg_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_async_eq_lockstep
#print axioms OpLean.High.multiWaveWmmaGemm128AffineRdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128AffineRdna3_wg_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128AffineRdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128AffineRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128AffineRdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128AffineRdna3_async_eq_lockstep
#print axioms OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_wg_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_async_eq_lockstep
#print axioms OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_wg_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_async_eq_lockstep
#print axioms OpLean.High.multiWaveWmmaGemm128SquareRdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128SquareRdna3_wg_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128SquareRdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128SquareRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128SquareRdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128SquareRdna3_async_eq_lockstep
#print axioms OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_wg_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_async_eq_lockstep

-- Suite A: Multi-Stage Reductions & Normalizations (SuiteNormReduce)
#print axioms OpLean.High.Suite.expSumNorm32Fp32Rdna3_bv_refines_hbm
#print axioms OpLean.High.Suite.expSumNorm32Fp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.expSumNorm64Wg2Fp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.expSumNorm64Wg2Fp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.expSumNorm128Wg4Fp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.expSumNorm128Wg4Fp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.rmsVarNorm64Wg2Fp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.rmsVarNorm64Wg2Fp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.rmsVarNorm128Wg4Fp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.rmsVarNorm128Wg4Fp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.layerNormCore64Wg2Fp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.layerNormCore64Wg2Fp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.residualRmsVarNorm64Wg2Fp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.residualRmsVarNorm64Wg2Fp32Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.Suite.l2EnergyNorm256Wg8Fp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.l2EnergyNorm256Wg8Fp32Rdna3_opt_elfCo_vertical_sound

-- Suite D 8th kernel: 8-wave conditional dot/sum FP32
#print axioms OpLean.High.Suite.wg8WaveCondDotOrSumFp32Rdna3_wg_refines_hbm
#print axioms OpLean.High.Suite.wg8WaveCondDotOrSumFp32Rdna3_opt_elfCo_vertical_sound

-- Suite B: 7 additional hoisted 128x128x32 GEMM epilogues
#print axioms OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_wg_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_async_eq_lockstep
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_wg_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_async_eq_lockstep
#print axioms OpLean.High.multiWaveWmmaGemm128AffineRdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128AffineRdna3_wg_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128AffineRdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128AffineRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128AffineRdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128AffineRdna3_async_eq_lockstep
#print axioms OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_wg_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_async_eq_lockstep
#print axioms OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_wg_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_async_eq_lockstep
#print axioms OpLean.High.multiWaveWmmaGemm128SquareRdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128SquareRdna3_wg_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128SquareRdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128SquareRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128SquareRdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128SquareRdna3_async_eq_lockstep
#print axioms OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_hopper_safe
#print axioms OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_wg_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_opt_elfCo_vertical_sound
#print axioms OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_barrierDrf
#print axioms OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_async_eq_lockstep
#print axioms OpLean.Lang.MProg.async_eq_lockstep
#print axioms OpLean.Lang.instrOp_local
#print axioms OpLean.High.bvWgGStmtWP_gtrace
#print axioms OpLean.High.GTrace.det
#print axioms OpLean.High.GTrace.insertAutoSync_iff
#print axioms OpLean.High.TraceTagged.drf
#print axioms OpLean.High.asyncLeaf_traced
#print axioms OpLean.High.asyncStoreLeaf_traced
#print axioms OpLean.High.HStmt.asyncOk_traced
#print axioms OpLean.High.lowerHKernelRaw_trace_drf
#print axioms OpLean.High.lowerHKernelRaw_async_refines
#print axioms OpLean.High.lowerHKernel_async_refines
#print axioms OpLean.High.lowerHKernelRaw_wgMatrix_bvWgGStmtWP
#print axioms OpLean.High.multiWaveWmmaGemm128FastRdna3_asyncOk
#print axioms OpLean.High.gemm128Ablation2x4Hoisted1Deep_asyncOk
#print axioms OpLean.High.loadStoreSameEpoch_rejected
#print axioms OpLean.High.gemm128Ablation2x4Hoisted1Deep_async_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128FastRdna3_async_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ReluRdna3_async_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleRdna3_async_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_async_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_async_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128AffineRdna3_async_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_async_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_async_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128SquareRdna3_async_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_async_refines_hbm_bv
#print axioms OpLean.High.lowerHKernel_async_of_check
#print axioms OpLean.High.strongIR_wgMatrix_to_elfCo_opt_async_sound
#print axioms OpLean.High.gemm128_storeBounds
#print axioms OpLean.Lang.cfgAsyncRun_lockWalk
#print axioms OpLean.High.GTrace.lockPath_of_checkAll
#print axioms OpLean.High.TraceRefines.drf
#print axioms OpLean.High.cfgAsyncRun_eq_lockRun
#print axioms OpLean.High.lowerHKernel_cfgAsync_of_check
#print axioms OpLean.High.strongIR_wgMatrix_to_elfCo_opt_cfgAsync_sound
#print axioms OpLean.High.gemm128Ablation2x4Hoisted1Deep_cfgAsync_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128FastRdna3_cfgAsync_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ReluRdna3_cfgAsync_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleRdna3_cfgAsync_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_cfgAsync_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_cfgAsync_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128AffineRdna3_cfgAsync_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_cfgAsync_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_cfgAsync_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128SquareRdna3_cfgAsync_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_cfgAsync_refines_hbm_bv
#print axioms OpLean.Lang.cfgFtAsyncExec_elide_sim
#print axioms OpLean.Lang.cfgFtAsyncRun_compileKernel
#print axioms OpLean.High.lowerHKernel_cfgFtAsync_of_check
#print axioms OpLean.High.strongIR_wgMatrix_to_elfCo_opt_cfgFtAsync_sound
#print axioms OpLean.High.gemm128Ablation2x4Hoisted1Deep_cfgFtAsync_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128FastRdna3_cfgFtAsync_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ReluRdna3_cfgFtAsync_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleRdna3_cfgFtAsync_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_cfgFtAsync_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_cfgFtAsync_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128AffineRdna3_cfgFtAsync_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_cfgFtAsync_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_cfgFtAsync_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128SquareRdna3_cfgFtAsync_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_cfgFtAsync_refines_hbm_bv
#print axioms OpLean.Lang.inflightSingleWaveLink'
#print axioms OpLean.Lang.inflightSingleWaveEnvLink'
#print axioms OpLean.Lang.inflightWorkgroupLink'
#print axioms OpLean.Lang.crossBarrierSufficient
#print axioms OpLean.Lang.crossCheck_sound
#print axioms OpLean.Lang.crossCheck_drfInflight
#print axioms OpLean.Lang.inflightFtExec_elide_sim
#print axioms OpLean.Lang.inflightFtRun_compileKernel
#print axioms OpLean.High.lowerHKernel_inflight_of_check
#print axioms OpLean.High.lowerHKernel_inflightFt_of_check
#print axioms OpLean.High.strongIR_wgMatrix_to_elfCo_opt_inflight_sound
#print axioms OpLean.High.gemm128Ablation2x4Hoisted1Deep_inflight_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128FastRdna3_inflight_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ReluRdna3_inflight_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleRdna3_inflight_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_inflight_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_inflight_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128AffineRdna3_inflight_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_inflight_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_inflight_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128SquareRdna3_inflight_refines_hbm_bv
#print axioms OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_inflight_refines_hbm_bv
