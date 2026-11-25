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
