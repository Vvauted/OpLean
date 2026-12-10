/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Grid.GridCatalog

/-!
# Whole-grid soundness of the 11 hoisted `128 × 128` GEMM kernels (`OpLean.Grid.GridGemm`)

For each hoisted GEMM of `gfx1100VerifiedCatalog` (Class H): on a `gx × gy` grid of workgroups
sharing one HBM and one kernel-argument buffer, **every complete concurrent execution** of the
emitted binary `vk.emitted` (any interleaving of the workgroups' in-flight steps) writes the
expected epilogue value of `A · B` at every element of every workgroup's `128 × 128` output tile
and leaves every other address unchanged.

Hypotheses: the per-kernel kernel-argument match, the input layout/bounds on the whole grid
(`GemmGridInputs`), and the host placement hypothesis `WindowsSeparated` (the 8 GiB windows above
the `A`/`B` pointers are disjoint from the one above `C`). The pointer-provenance check is
discharged by `decide +kernel` on the emitted program.
-/

@[expose] public section

namespace OpLean.Grid

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High
open OpLean.High.Examples

variable [HwFp]

omit [HwFp] in
theorem gemm128Ablation2x4Hoisted1Deep_ptrProv : ptrProvCheck gemm128Ablation2x4Hoisted1DeepVerified.emitted (gemmSpec 18) = true := by
  decide +kernel

theorem gemm128Ablation2x4Hoisted1Deep_grid_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches gemm128Ablation2x4Hoisted1DeepHK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (Amat BmatT : Nat → Nat → BitVec 16)
    (hIn : GemmGridInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 1) hbm₀ Amat BmatT)
    (hsep : WindowsSeparated (gemmSpec 18) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec gemm128Ablation2x4Hoisted1DeepVerified.emitted
      (gridInit (vkLaunch gemm128Ablation2x4Hoisted1DeepVerified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
      gsF.hbm (gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c) =
        wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 1) (128 * wgY + r) (128 * wgX + c)) ∧
    (∀ a, (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
        gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c ≠ a) → gsF.hbm a = hbm₀ a) :=
  hoistedGemmGrid_sound gemm128Ablation2x4Hoisted1DeepVerified (HKernel.inflightCheck_gkernel gemm128Ablation2x4Hoisted1Deep_inflightCheck) 18
    gemm128Ablation2x4Hoisted1Deep_ptrProv gemm128Ablation2x4Hoisted1DeepHK ptrs u32s kernarg hka (by decide) gx gy (2 * (u32s 2).toNat + 1) hbm₀ Amat BmatT
    (fun row col => wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 1) row col) hIn hsep
    (fun hbmInit wgX wgY wgZ => gemm128Ablation2x4Hoisted1Deep_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit
      wgX wgY wgZ Amat BmatT) hC hExec

omit [HwFp] in
theorem multiWaveWmmaGemm128FastRdna3_ptrProv : ptrProvCheck multiWaveWmmaGemm128FastRdna3Verified.emitted (gemmSpec 18) = true := by
  decide +kernel

theorem multiWaveWmmaGemm128FastRdna3_grid_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128FastRdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (Amat BmatT : Nat → Nat → BitVec 16)
    (hIn : GemmGridInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ Amat BmatT)
    (hsep : WindowsSeparated (gemmSpec 18) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128FastRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128FastRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
      gsF.hbm (gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c) =
        wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) ∧
    (∀ a, (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
        gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c ≠ a) → gsF.hbm a = hbm₀ a) :=
  hoistedGemmGrid_sound multiWaveWmmaGemm128FastRdna3Verified (HKernel.inflightCheck_gkernel multiWaveWmmaGemm128FastRdna3_inflightCheck) 18
    multiWaveWmmaGemm128FastRdna3_ptrProv multiWaveWmmaGemm128FastRdna3HK ptrs u32s kernarg hka (by decide) gx gy (2 * (u32s 2).toNat + 2) hbm₀ Amat BmatT
    (fun row col => wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) row col) hIn hsep
    (fun hbmInit wgX wgY wgZ => multiWaveWmmaGemm128FastRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit
      wgX wgY wgZ Amat BmatT) hC hExec

omit [HwFp] in
theorem multiWaveWmmaGemm128ReluRdna3_ptrProv : ptrProvCheck multiWaveWmmaGemm128ReluRdna3Verified.emitted (gemmSpec 18) = true := by
  decide +kernel

theorem multiWaveWmmaGemm128ReluRdna3_grid_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128ReluRdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (Amat BmatT : Nat → Nat → BitVec 16)
    (hIn : GemmGridInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ Amat BmatT)
    (hsep : WindowsSeparated (gemmSpec 18) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128ReluRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128ReluRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
      gsF.hbm (gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c) =
        bvEvalValuOp .fmax (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) 0#32 0#32) ∧
    (∀ a, (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
        gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c ≠ a) → gsF.hbm a = hbm₀ a) :=
  hoistedGemmGrid_sound multiWaveWmmaGemm128ReluRdna3Verified (HKernel.inflightCheck_gkernel multiWaveWmmaGemm128ReluRdna3_inflightCheck) 18
    multiWaveWmmaGemm128ReluRdna3_ptrProv multiWaveWmmaGemm128ReluRdna3HK ptrs u32s kernarg hka (by decide) gx gy (2 * (u32s 2).toNat + 2) hbm₀ Amat BmatT
    (fun row col => bvEvalValuOp .fmax (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) row col) 0#32 0#32) hIn hsep
    (fun hbmInit wgX wgY wgZ => multiWaveWmmaGemm128ReluRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit
      wgX wgY wgZ Amat BmatT) hC hExec

omit [HwFp] in
theorem multiWaveWmmaGemm128ScaleRdna3_ptrProv : ptrProvCheck multiWaveWmmaGemm128ScaleRdna3Verified.emitted (gemmSpec 20) = true := by
  decide +kernel

theorem multiWaveWmmaGemm128ScaleRdna3_grid_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128ScaleRdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (Amat BmatT : Nat → Nat → BitVec 16)
    (hIn : GemmGridInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ Amat BmatT)
    (hsep : WindowsSeparated (gemmSpec 20) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128ScaleRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128ScaleRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
      gsF.hbm (gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c) =
        f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3)) ∧
    (∀ a, (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
        gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c ≠ a) → gsF.hbm a = hbm₀ a) :=
  hoistedGemmGrid_sound multiWaveWmmaGemm128ScaleRdna3Verified (HKernel.inflightCheck_gkernel multiWaveWmmaGemm128ScaleRdna3_inflightCheck) 20
    multiWaveWmmaGemm128ScaleRdna3_ptrProv multiWaveWmmaGemm128ScaleRdna3HK ptrs u32s kernarg hka (by decide) gx gy (2 * (u32s 2).toNat + 2) hbm₀ Amat BmatT
    (fun row col => f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) row col) (u32s 3)) hIn hsep
    (fun hbmInit wgX wgY wgZ => multiWaveWmmaGemm128ScaleRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit
      wgX wgY wgZ Amat BmatT) hC hExec

omit [HwFp] in
theorem multiWaveWmmaGemm128BiasAddRdna3_ptrProv : ptrProvCheck multiWaveWmmaGemm128BiasAddRdna3Verified.emitted (gemmSpec 20) = true := by
  decide +kernel

theorem multiWaveWmmaGemm128BiasAddRdna3_grid_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128BiasAddRdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (Amat BmatT : Nat → Nat → BitVec 16)
    (hIn : GemmGridInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ Amat BmatT)
    (hsep : WindowsSeparated (gemmSpec 20) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128BiasAddRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128BiasAddRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
      gsF.hbm (gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c) =
        f32Add (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3)) ∧
    (∀ a, (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
        gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c ≠ a) → gsF.hbm a = hbm₀ a) :=
  hoistedGemmGrid_sound multiWaveWmmaGemm128BiasAddRdna3Verified (HKernel.inflightCheck_gkernel multiWaveWmmaGemm128BiasAddRdna3_inflightCheck) 20
    multiWaveWmmaGemm128BiasAddRdna3_ptrProv multiWaveWmmaGemm128BiasAddRdna3HK ptrs u32s kernarg hka (by decide) gx gy (2 * (u32s 2).toNat + 2) hbm₀ Amat BmatT
    (fun row col => f32Add (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) row col) (u32s 3)) hIn hsep
    (fun hbmInit wgX wgY wgZ => multiWaveWmmaGemm128BiasAddRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit
      wgX wgY wgZ Amat BmatT) hC hExec

omit [HwFp] in
theorem multiWaveWmmaGemm128ScaleReluRdna3_ptrProv : ptrProvCheck multiWaveWmmaGemm128ScaleReluRdna3Verified.emitted (gemmSpec 20) = true := by
  decide +kernel

theorem multiWaveWmmaGemm128ScaleReluRdna3_grid_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128ScaleReluRdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (Amat BmatT : Nat → Nat → BitVec 16)
    (hIn : GemmGridInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ Amat BmatT)
    (hsep : WindowsSeparated (gemmSpec 20) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128ScaleReluRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128ScaleReluRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
      gsF.hbm (gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c) =
        bvEvalValuOp .fmax (f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3)) 0#32 0#32) ∧
    (∀ a, (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
        gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c ≠ a) → gsF.hbm a = hbm₀ a) :=
  hoistedGemmGrid_sound multiWaveWmmaGemm128ScaleReluRdna3Verified (HKernel.inflightCheck_gkernel multiWaveWmmaGemm128ScaleReluRdna3_inflightCheck) 20
    multiWaveWmmaGemm128ScaleReluRdna3_ptrProv multiWaveWmmaGemm128ScaleReluRdna3HK ptrs u32s kernarg hka (by decide) gx gy (2 * (u32s 2).toNat + 2) hbm₀ Amat BmatT
    (fun row col => bvEvalValuOp .fmax (f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) row col) (u32s 3)) 0#32 0#32) hIn hsep
    (fun hbmInit wgX wgY wgZ => multiWaveWmmaGemm128ScaleReluRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit
      wgX wgY wgZ Amat BmatT) hC hExec

omit [HwFp] in
theorem multiWaveWmmaGemm128AffineRdna3_ptrProv : ptrProvCheck multiWaveWmmaGemm128AffineRdna3Verified.emitted (gemmSpec 22) = true := by
  decide +kernel

theorem multiWaveWmmaGemm128AffineRdna3_grid_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128AffineRdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (Amat BmatT : Nat → Nat → BitVec 16)
    (hIn : GemmGridInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ Amat BmatT)
    (hsep : WindowsSeparated (gemmSpec 22) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128AffineRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128AffineRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
      gsF.hbm (gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c) =
        f32Add (f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3)) (u32s 4)) ∧
    (∀ a, (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
        gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c ≠ a) → gsF.hbm a = hbm₀ a) :=
  hoistedGemmGrid_sound multiWaveWmmaGemm128AffineRdna3Verified (HKernel.inflightCheck_gkernel multiWaveWmmaGemm128AffineRdna3_inflightCheck) 22
    multiWaveWmmaGemm128AffineRdna3_ptrProv multiWaveWmmaGemm128AffineRdna3HK ptrs u32s kernarg hka (by decide) gx gy (2 * (u32s 2).toNat + 2) hbm₀ Amat BmatT
    (fun row col => f32Add (f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) row col) (u32s 3)) (u32s 4)) hIn hsep
    (fun hbmInit wgX wgY wgZ => multiWaveWmmaGemm128AffineRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit
      wgX wgY wgZ Amat BmatT) hC hExec

omit [HwFp] in
theorem multiWaveWmmaGemm128AffineReluRdna3_ptrProv : ptrProvCheck multiWaveWmmaGemm128AffineReluRdna3Verified.emitted (gemmSpec 22) = true := by
  decide +kernel

theorem multiWaveWmmaGemm128AffineReluRdna3_grid_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128AffineReluRdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (Amat BmatT : Nat → Nat → BitVec 16)
    (hIn : GemmGridInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ Amat BmatT)
    (hsep : WindowsSeparated (gemmSpec 22) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128AffineReluRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128AffineReluRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
      gsF.hbm (gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c) =
        bvEvalValuOp .fmax (f32Add (f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3)) (u32s 4)) 0#32 0#32) ∧
    (∀ a, (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
        gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c ≠ a) → gsF.hbm a = hbm₀ a) :=
  hoistedGemmGrid_sound multiWaveWmmaGemm128AffineReluRdna3Verified (HKernel.inflightCheck_gkernel multiWaveWmmaGemm128AffineReluRdna3_inflightCheck) 22
    multiWaveWmmaGemm128AffineReluRdna3_ptrProv multiWaveWmmaGemm128AffineReluRdna3HK ptrs u32s kernarg hka (by decide) gx gy (2 * (u32s 2).toNat + 2) hbm₀ Amat BmatT
    (fun row col => bvEvalValuOp .fmax (f32Add (f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) row col) (u32s 3)) (u32s 4)) 0#32 0#32) hIn hsep
    (fun hbmInit wgX wgY wgZ => multiWaveWmmaGemm128AffineReluRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit
      wgX wgY wgZ Amat BmatT) hC hExec

omit [HwFp] in
theorem multiWaveWmmaGemm128Exp2Rdna3_ptrProv : ptrProvCheck multiWaveWmmaGemm128Exp2Rdna3Verified.emitted (gemmSpec 18) = true := by
  decide +kernel

theorem multiWaveWmmaGemm128Exp2Rdna3_grid_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128Exp2Rdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (Amat BmatT : Nat → Nat → BitVec 16)
    (hIn : GemmGridInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ Amat BmatT)
    (hsep : WindowsSeparated (gemmSpec 18) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128Exp2Rdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128Exp2Rdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
      gsF.hbm (gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c) =
        bvEvalValuOp .exp (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) 0#32 0#32) ∧
    (∀ a, (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
        gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c ≠ a) → gsF.hbm a = hbm₀ a) :=
  hoistedGemmGrid_sound multiWaveWmmaGemm128Exp2Rdna3Verified (HKernel.inflightCheck_gkernel multiWaveWmmaGemm128Exp2Rdna3_inflightCheck) 18
    multiWaveWmmaGemm128Exp2Rdna3_ptrProv multiWaveWmmaGemm128Exp2Rdna3HK ptrs u32s kernarg hka (by decide) gx gy (2 * (u32s 2).toNat + 2) hbm₀ Amat BmatT
    (fun row col => bvEvalValuOp .exp (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) row col) 0#32 0#32) hIn hsep
    (fun hbmInit wgX wgY wgZ => multiWaveWmmaGemm128Exp2Rdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit
      wgX wgY wgZ Amat BmatT) hC hExec

omit [HwFp] in
theorem multiWaveWmmaGemm128SquareRdna3_ptrProv : ptrProvCheck multiWaveWmmaGemm128SquareRdna3Verified.emitted (gemmSpec 18) = true := by
  decide +kernel

theorem multiWaveWmmaGemm128SquareRdna3_grid_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128SquareRdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (Amat BmatT : Nat → Nat → BitVec 16)
    (hIn : GemmGridInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ Amat BmatT)
    (hsep : WindowsSeparated (gemmSpec 18) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128SquareRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128SquareRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
      gsF.hbm (gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c) =
        f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))) ∧
    (∀ a, (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
        gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c ≠ a) → gsF.hbm a = hbm₀ a) :=
  hoistedGemmGrid_sound multiWaveWmmaGemm128SquareRdna3Verified (HKernel.inflightCheck_gkernel multiWaveWmmaGemm128SquareRdna3_inflightCheck) 18
    multiWaveWmmaGemm128SquareRdna3_ptrProv multiWaveWmmaGemm128SquareRdna3HK ptrs u32s kernarg hka (by decide) gx gy (2 * (u32s 2).toNat + 2) hbm₀ Amat BmatT
    (fun row col => f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) row col) (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) row col)) hIn hsep
    (fun hbmInit wgX wgY wgZ => multiWaveWmmaGemm128SquareRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit
      wgX wgY wgZ Amat BmatT) hC hExec

omit [HwFp] in
theorem multiWaveWmmaGemm128ClampLowRdna3_ptrProv : ptrProvCheck multiWaveWmmaGemm128ClampLowRdna3Verified.emitted (gemmSpec 20) = true := by
  decide +kernel

theorem multiWaveWmmaGemm128ClampLowRdna3_grid_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128ClampLowRdna3HK ptrs u32s kernarg)
    (hbm₀ : BitVec 64 → BitVec 32) (Amat BmatT : Nat → Nat → BitVec 16)
    (hIn : GemmGridInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ Amat BmatT)
    (hsep : WindowsSeparated (gemmSpec 20) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128ClampLowRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128ClampLowRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
      gsF.hbm (gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c) =
        bvEvalValuOp .fmax (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3) 0#32) ∧
    (∀ a, (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
        gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c ≠ a) → gsF.hbm a = hbm₀ a) :=
  hoistedGemmGrid_sound multiWaveWmmaGemm128ClampLowRdna3Verified (HKernel.inflightCheck_gkernel multiWaveWmmaGemm128ClampLowRdna3_inflightCheck) 20
    multiWaveWmmaGemm128ClampLowRdna3_ptrProv multiWaveWmmaGemm128ClampLowRdna3HK ptrs u32s kernarg hka (by decide) gx gy (2 * (u32s 2).toNat + 2) hbm₀ Amat BmatT
    (fun row col => bvEvalValuOp .fmax (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) row col) (u32s 3) 0#32) hIn hsep
    (fun hbmInit wgX wgY wgZ => multiWaveWmmaGemm128ClampLowRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit
      wgX wgY wgZ Amat BmatT) hC hExec

end OpLean.Grid
