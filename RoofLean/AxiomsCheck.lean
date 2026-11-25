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
zero custom axioms, and zero `Lean.ofReduceBool`.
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
