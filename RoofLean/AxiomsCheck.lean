/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean

/-!
# Formal Assurance Audit (`#print axioms`)

Verifies that every main theorem in `RoofLean` depends exclusively on Lean's standard
foundational axioms (`propext`, `Classical.choice`, `Quot.sound`) with zero `sorryAx`,
zero custom axioms, and zero reduction-oracle shortcuts.
-/

#print axioms RoofLean.arithmeticIntensity_scale_hbm
#print axioms RoofLean.swizzled_col_conflictFree
#print axioms RoofLean.naive_col_fullConflict
#print axioms RoofLean.swizzled_injective_2d
#print axioms RoofLean.coalesced_aligned_one_tx
#print axioms RoofLean.Sync.parity_flips_on_stage_reuse
#print axioms RoofLean.Sync.no_raw_hazard
#print axioms RoofLean.Sync.no_war_hazard
#print axioms RoofLean.Sync.deadlock_free_terminates
#print axioms RoofLean.Sync.overlappedTrace_valid
#print axioms RoofLean.TraceExec.erase
#print axioms RoofLean.TraceExec.frame_modifies
#print axioms RoofLean.Kernels.swizzledTranspose_certified
#print axioms RoofLean.Kernels.swizzledTranspose_zero_bank_conflicts
#print axioms RoofLean.Kernels.tiledMatmul_eq_matmulSpec
#print axioms RoofLean.Kernels.tiledGemm_hbmRead_reduction
#print axioms RoofLean.Kernels.tiledGemm_read_ai_gain
#print axioms RoofLean.Kernels.flashAttn_online_eq_exactAttn
#print axioms RoofLean.Kernels.flashAttn_io_strictly_less

-- v0.2 SIMT machine, unified TraceExec kernels, and constant-factor optimization passes:
#print axioms RoofLean.Machine.SimtCode.compile_sound
#print axioms RoofLean.Machine.SimtProgExec.frame_modifies
#print axioms RoofLean.Machine.SimtProgExec.instrCount_eq_length
#print axioms RoofLean.Kernels.tiledGemmOp_certified
#print axioms RoofLean.Kernels.flashAttnOp_certified
#print axioms RoofLean.Opt.fastDiv32_exact
#print axioms RoofLean.Opt.fastMod32_exact
#print axioms RoofLean.Opt.simt_div32_to_fastDiv_certified
#print axioms RoofLean.Opt.simt_ldg128_vectorize_certified
#print axioms RoofLean.Opt.fused_3stage_hbm_3x
#print axioms RoofLean.Opt.fused_residual_rmsnorm_certified
#print axioms RoofLean.Opt.pipelined_balanced_2x
#print axioms RoofLean.Opt.comm_overlap_savings

-- v0.3 Open-source AMD CDNA3 (gfx942) native ISA and scoreboard audit:
#print axioms RoofLean.AMDGPU.checkScoreboard_sound
#print axioms RoofLean.AMDGPU.cdna3_doublebuf_vmcnt1_safe
#print axioms RoofLean.AMDGPU.cdna3_bug_vmcnt2_fails
#print axioms RoofLean.AMDGPU.cdna3_vmcnt1_hides_latency
#print axioms RoofLean.AMDGPU.cdna3_occupancy_4_waves
#print axioms RoofLean.AMDGPU.cdna3_lds_swizzle_zero_bank_conflicts
#print axioms RoofLean.AMDGPU.Cdna3ProgExec.frame_modifies
#print axioms RoofLean.AMDGPU.Cdna3ProgExec.zero_spills_sound
#print axioms RoofLean.AMDGPU.cdna3_fastDiv32_certified
#print axioms RoofLean.AMDGPU.cdna3_global_load_dwordx4_certified

-- v0.4 Official AMD XML ISA spec, cyclic CFG scoreboard verification, and multi-width LDS audit:
#print axioms RoofLean.AMDGPU.cdna3_meta_to_sb_preserves_scratch
#print axioms RoofLean.AMDGPU.lookup_global_load_dwordx4_vmcnt
#print axioms RoofLean.AMDGPU.checkCfgInvariant_sound
#print axioms RoofLean.AMDGPU.checkCfgRegInvariant_sound
#print axioms RoofLean.AMDGPU.cdna3_cfg_doublebuf_loop_safe
#print axioms RoofLean.AMDGPU.cdna3_cfg_dma_pingpong_reg_safe
#print axioms RoofLean.AMDGPU.cdna3_cfg_dma_lds_bug_not_safe
#print axioms RoofLean.AMDGPU.cdna3_cfg_waitcnt_relax_certified
#print axioms RoofLean.AMDGPU.cdna3_lds_b128_swizzle_conflict_free
#print axioms RoofLean.AMDGPU.cdna3_lds_b64_swizzle_conflict_free
#print axioms RoofLean.AMDGPU.cdna3_lds_padded_b32_conflict_free
#print axioms RoofLean.AMDGPU.cdna3_lds_b128_naive_stride32_conflict

-- v0.5 Pure-Lean hardware bitfield decoding & Granlund-Montgomery decidability proofs:
#print axioms RoofLean.AMDGPU.decodeWaitcntSimm16_zero
#print axioms RoofLean.AMDGPU.decodeWaitcntSimm16_vmcnt1_only
#print axioms RoofLean.AMDGPU.decodeWaitcntSimm16_nop
#print axioms RoofLean.AMDGPU.decodeBranchTarget_backward_loop
#print axioms RoofLean.AMDGPU.checkGranlundMontgomeryBool_sound

-- v1.0 RoofLean.Lang DSL, certified CDNA3 codec & compiler soundness, and 4 VerifiedKernel examples:
#print axioms RoofLean.AMDGPU.decodeWaitcntSimm16_encode
#print axioms RoofLean.AMDGPU.decodeWaitcntSimm16_encode_vmOnly
#print axioms RoofLean.AMDGPU.decodeWaitcntSimm16_encode_lgkmOnly
#print axioms RoofLean.AMDGPU.decodeBranchTarget_encode_fwd
#print axioms RoofLean.AMDGPU.decodeBranchTarget_encode_bwd
#print axioms RoofLean.Lang.compileKernel_toSbCfg_safe
#print axioms RoofLean.Lang.compileKernel_toSbCfg_regSafe
#print axioms RoofLean.Lang.compileKernel_zero_spill
#print axioms RoofLean.Lang.compileKernel_lds_within_mi300x
#print axioms RoofLean.Lang.GSyncSplit.toTriple_predSplit
#print axioms RoofLean.Lang.IsLittleO_nat.linear_vs_sq
#print axioms RoofLean.Lang.potential_cost_bound
#print axioms RoofLean.Examples.SwizzledTranspose.verified
#print axioms RoofLean.Examples.SwizzledTranspose.compiled_cfgSafe
#print axioms RoofLean.Examples.TiledMfmaGemm.verified
#print axioms RoofLean.Examples.TiledMfmaGemm.compiled_cfgSafe
#print axioms RoofLean.Examples.FlashAttentionKernel.verified
#print axioms RoofLean.Examples.FlashAttentionKernel.compiled_cfgSafe
#print axioms RoofLean.Examples.AllReduceKernel.verified
#print axioms RoofLean.Examples.AllReduceKernel.compiled_cfgSafe

-- v2.0 Full AMDHSA ABI, real address arithmetic, and direct machine-code to HBM refinement:
#print axioms RoofLean.Lang.runCdna3Program_sound
#print axioms RoofLean.Lang.compileKernel_exec_of_body
#print axioms RoofLean.Lang.compileKernel_exec_of_exists
#print axioms RoofLean.Lang.compileStmtAux_steps_forRange
#print axioms RoofLean.Lang.compileStmtAux_steps_pingPong
#print axioms RoofLean.Examples.SwizzledTranspose.abi_valid
#print axioms RoofLean.Examples.SwizzledTranspose.transpose_machine_refines_hbm
#print axioms RoofLean.Examples.SwizzledTranspose.transpose_grid_machine_refines_hbm
#print axioms RoofLean.Examples.TiledMfmaGemm.abi_valid
#print axioms RoofLean.Examples.TiledMfmaGemm.gemm_machine_refines_hbm
#print axioms RoofLean.Examples.FlashAttentionKernel.abi_valid
#print axioms RoofLean.Examples.FlashAttentionKernel.flash_machine_refines_hbm
#print axioms RoofLean.Examples.AllReduceRdna3.abi_valid
#print axioms RoofLean.Examples.AllReduceRdna3.allReduce_rdna3_bv_refines_hbm
#print axioms RoofLean.Examples.SwizzledTransposeRdna3.abi_valid
#print axioms RoofLean.Examples.SwizzledTransposeRdna3.rdna3_swizzle_conflict_free
#print axioms RoofLean.Examples.SwizzledTransposeRdna3.swizzledTranspose_rdna3_bv_refines_hbm
#print axioms RoofLean.Examples.WmmaGemmRdna3.abi_valid
#print axioms RoofLean.Examples.WmmaGemmRdna3.wmmaGemm_rdna3_bv_refines_hbm
#print axioms RoofLean.AMDGPU.decodeWaitcntSimm16Rdna3_encode
#print axioms RoofLean.AMDGPU.decodeWaitcntSimm16Rdna3_encode_vmOnly
#print axioms RoofLean.AMDGPU.decodeWaitcntSimm16Rdna3_encode_lgkmOnly
#print axioms RoofLean.AMDGPU.decodeWaitcntVscntRdna3_encode
#print axioms RoofLean.AMDGPU.rdna3WavesPerSimd_le_96_wave32
#print axioms RoofLean.AMDGPU.rdna3_meta_to_sb_preserves_scratch
#print axioms RoofLean.Lang.runBvProgram_sound
#print axioms RoofLean.Lang.f32Mul_nat
#print axioms RoofLean.Lang.f32Add_nat
#print axioms RoofLean.Lang.wmmaDot16Bf16F32_nat
#print axioms RoofLean.Examples.AllReduceKernel.abi_valid
#print axioms RoofLean.Examples.AllReduceKernel.allReduce_machine_refines_hbm

-- Word, ABI packing, and MemRep automation lemmas:
#print axioms RoofLean.Lang.bv64_add_cancel_eq_iff
#print axioms RoofLean.Lang.bv32_and_mask_ofNat
#print axioms RoofLean.Lang.tile_cell_lt_2p32
#print axioms RoofLean.Lang.packBvKernarg_u64_hi
#print axioms RoofLean.Lang.packNatKernarg_u64_hi
#print axioms RoofLean.Lang.bvWriteLanes_frame_of_sub
#print axioms RoofLean.Lang.Tile2DRep.store_row_step
#print axioms RoofLean.Lang.wmmaDot_of_bf16Tiles
#print axioms RoofLean.Lang.bvWriteLanesNatWidth_b128_eq_of_inj
#print axioms RoofLean.Lang.compileStmtAux_bv_steps_pingPong
#print axioms RoofLean.Lang.SymbolicExec.BitVec.roofBvWP_pingPong
#print axioms RoofLean.Lang.wmmaDot_of_loadedRegs

-- Zero-Mathlib AMDGPU ISA encoding/decoding soundness (EncodeSound):
#print axioms RoofLean.AMDGPU.Rdna3DecodedWord.decodeWord_encodeWord
#print axioms RoofLean.AMDGPU.Rdna3DecodedWord.decodeBytes_encodeBytes
#print axioms RoofLean.AMDGPU.lowerCdna3InstrRdna3_wf
#print axioms RoofLean.AMDGPU.rdna3_encode_decode_instr_sound
#print axioms RoofLean.AMDGPU.rdna3_waitcnt_roundtrip
#print axioms RoofLean.AMDGPU.rdna3_waitcnt_vscnt_roundtrip
#print axioms RoofLean.AMDGPU.rdna3_branch_roundtrip
#print axioms RoofLean.AMDGPU.Cdna3DecodedWord.decodeWord_encodeWord
#print axioms RoofLean.AMDGPU.Cdna3DecodedWord.decodeBytes_encodeBytes
#print axioms RoofLean.AMDGPU.lowerCdna3InstrCdna3_wf
#print axioms RoofLean.AMDGPU.cdna3_encode_decode_instr_sound
#print axioms RoofLean.AMDGPU.cdna3_waitcnt_roundtrip
#print axioms RoofLean.AMDGPU.cdna3_branch_roundtrip

-- Verified Multi-CTA Double-Buffered RDNA3 WMMA GEMM:
#print axioms RoofLean.Examples.TiledWmmaGemmRdna3.sync_safe
#print axioms RoofLean.Examples.TiledWmmaGemmRdna3.layout_safe
#print axioms RoofLean.Examples.TiledWmmaGemmRdna3.abi_valid
#print axioms RoofLean.Examples.TiledWmmaGemmRdna3.realizable_16waves
#print axioms RoofLean.Examples.TiledWmmaGemmRdna3.rdna3_wmma_lds_b128_conflict_free
#print axioms RoofLean.Examples.TiledWmmaGemmRdna3.cost_bound
#print axioms RoofLean.Examples.TiledWmmaGemmRdna3.tiledWmmaGemm_rdna3_bv_refines_hbm
#print axioms RoofLean.Examples.TiledWmmaGemmRdna3.compiled_cfgSafe

-- Whole-program AMDGPU encoding/relocation & 64B ELF descriptor soundness:
#print axioms RoofLean.AMDGPU.encodeProgramRdna3Verified_ok_sound
#print axioms RoofLean.AMDGPU.encodeProgramCdna3Verified_ok_sound
#print axioms RoofLean.AMDGPU.unpackKernelDescriptor_packKernelDescriptor

-- Verified fallthrough branch elision (BlockCoalesce):
#print axioms RoofLean.Lang.elideFallthrough_preserves_cfgSafe
#print axioms RoofLean.Lang.elideFallthrough_preserves_cfgRegSafe
#print axioms RoofLean.Lang.elideFallthrough_preserves_bvCfgExec
#print axioms RoofLean.Lang.runBvFallthroughProgram_sound

-- Multi-wave workgroup operational semantics & barrier-epoch confluence (WorkgroupSem):
#print axioms RoofLean.Lang.wgEpoch_readOnly_confluent
#print axioms RoofLean.Lang.wgEpoch_ldsWrite_confluent
#print axioms RoofLean.Lang.wgEpoch_hbmWrite_confluent
#print axioms RoofLean.Lang.compileStmtAux_wg_steps_pingPong
#print axioms RoofLean.Lang.runBvWorkgroupProgram_sound

-- Verified Industrial 8-Wave RDNA3 128x128x32 WMMA GEMM (IndustrialWmmaGemmRdna3):
#print axioms RoofLean.Examples.IndustrialWmmaGemmRdna3.sync_safe
#print axioms RoofLean.Examples.IndustrialWmmaGemmRdna3.layout_safe
#print axioms RoofLean.Examples.IndustrialWmmaGemmRdna3.abi_valid
#print axioms RoofLean.Examples.IndustrialWmmaGemmRdna3.realizable_12waves
#print axioms RoofLean.Examples.IndustrialWmmaGemmRdna3.cost_bound
#print axioms RoofLean.Examples.IndustrialWmmaGemmRdna3.hbm_read_8x_reduction
#print axioms RoofLean.Examples.IndustrialWmmaGemmRdna3.industrial_lds_b128_conflict_free
#print axioms RoofLean.Examples.IndustrialWmmaGemmRdna3.industrialWmmaGemm_rdna3_wg_refines_hbm
#print axioms RoofLean.Examples.IndustrialWmmaGemmRdna3.compiled_cfgSafe
#print axioms RoofLean.Examples.IndustrialWmmaGemmRdna3.compiledOptimized_cfgSafe
#print axioms RoofLean.Examples.IndustrialWmmaGemmRdna3.industrialWmmaGemm_rdna3_opt_wg_refines_hbm

-- BitVec FMA, structured workgroup WP rules, and fallthrough elision (BitVecMachineSem, WorkgroupSem, BlockCoalesceWg, Verified):
#print axioms RoofLean.Lang.f32Fma_nat
#print axioms RoofLean.Lang.roofWgWP_forRange
#print axioms RoofLean.Lang.roofWgWP_ifScalar
#print axioms RoofLean.Lang.roofWgWP_predSplit
#print axioms RoofLean.Lang.roofWgWP_pingPong
#print axioms RoofLean.Lang.elideFallthrough_preserves_bvWgExec
#print axioms RoofLean.Lang.runBvWgFallthroughProgram_sound
#print axioms RoofLean.Lang.VerifiedKernel.compiledOptimized_bvWgExec_iff

-- Verified 4-Wave RDNA3 64x64 XOR-Swizzled Transpose (SwizzledTransposeMultiWaveRdna3):
#print axioms RoofLean.Examples.SwizzledTransposeMultiWaveRdna3.sync_safe
#print axioms RoofLean.Examples.SwizzledTransposeMultiWaveRdna3.layout_safe
#print axioms RoofLean.Examples.SwizzledTransposeMultiWaveRdna3.abi_valid
#print axioms RoofLean.Examples.SwizzledTransposeMultiWaveRdna3.realizable_16waves
#print axioms RoofLean.Examples.SwizzledTransposeMultiWaveRdna3.cost_bound
#print axioms RoofLean.Examples.SwizzledTransposeMultiWaveRdna3.lds_conflict_free
#print axioms RoofLean.Examples.SwizzledTransposeMultiWaveRdna3.swizzledTranspose64_rdna3_wg_refines_hbm
#print axioms RoofLean.Examples.SwizzledTransposeMultiWaveRdna3.swizzledTranspose64_rdna3_opt_wg_refines_hbm
#print axioms RoofLean.Examples.SwizzledTransposeMultiWaveRdna3.compiled_cfgSafe
#print axioms RoofLean.Examples.SwizzledTransposeMultiWaveRdna3.compiledOptimized_cfgSafe

-- Verified 4-Wave RDNA3 Fused FMA + 128-Lane Butterfly Reduction (FusedFmaReduceRdna3):
#print axioms RoofLean.Examples.FusedFmaReduceRdna3.sync_safe
#print axioms RoofLean.Examples.FusedFmaReduceRdna3.layout_safe
#print axioms RoofLean.Examples.FusedFmaReduceRdna3.abi_valid
#print axioms RoofLean.Examples.FusedFmaReduceRdna3.realizable_16waves
#print axioms RoofLean.Examples.FusedFmaReduceRdna3.cost_bound
#print axioms RoofLean.Examples.FusedFmaReduceRdna3.lds_butterfly_conflict_free
#print axioms RoofLean.Examples.FusedFmaReduceRdna3.bSum_eq_range_sum
#print axioms RoofLean.Examples.FusedFmaReduceRdna3.fusedFmaReduce_rdna3_wg_refines_hbm
#print axioms RoofLean.Examples.FusedFmaReduceRdna3.fusedFmaReduce_rdna3_opt_wg_refines_hbm
#print axioms RoofLean.Examples.FusedFmaReduceRdna3.compiled_cfgSafe
#print axioms RoofLean.Examples.FusedFmaReduceRdna3.compiledOptimized_cfgSafe

-- Accelerated Bitmask Certificates, MOP=MFP Completeness & Counterexample Witnesses,
-- CDNA3 Synchronous s_nop Hazards, and Zero-TCB Binary-to-CFG Lifters:
#print axioms RoofLean.AMDGPU.checkCfgTrieSafe_sound
#print axioms RoofLean.AMDGPU.checkCfgTrieRegSafe_sound
#print axioms RoofLean.AMDGPU.checkCfgMaskSafe_sound
#print axioms RoofLean.AMDGPU.checkCfgMaskRegSafe_sound
#print axioms RoofLean.AMDGPU.slotHasReg_slotJoin
#print axioms RoofLean.AMDGPU.exactQueueJoin_push
#print axioms RoofLean.AMDGPU.exactQueueJoin_take
#print axioms RoofLean.AMDGPU.checkRegFailWitness_not_cfgRegSafe
#print axioms RoofLean.AMDGPU.checkFullFailWitness_not_cfgSafe
#print axioms RoofLean.AMDGPU.checkAuditRegCertificate_dichotomy
#print axioms RoofLean.AMDGPU.checkCfgNopTrieSafe_sound
#print axioms RoofLean.AMDGPU.checkCfgNopSafe_sound
#print axioms RoofLean.AMDGPU.cdna3_mfma_4pass_snop_exact_7_wait_states
#print axioms RoofLean.AMDGPU.checkBinaryFullHardwareTrieSafe_sound
#print axioms RoofLean.AMDGPU.checkBinaryRegAndNopTrieSafe_sound
#print axioms RoofLean.AMDGPU.checkBinarySbTrieSafe_sound
#print axioms RoofLean.AMDGPU.checkBinarySbRegTrieSafe_sound
#print axioms RoofLean.AMDGPU.checkBinaryFullHardwareSafe_sound
#print axioms RoofLean.AMDGPU.checkBinaryRegAndNopSafe_sound
#print axioms RoofLean.AMDGPU.checkBinarySbSafe_sound
#print axioms RoofLean.AMDGPU.checkBinarySbRegSafe_sound
