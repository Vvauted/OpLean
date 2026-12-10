/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tensor.Schedule

/-!
# Schedule correctness for the schedules realised by the catalogue kernels
(`OpLean.Tensor.ScheduleInst`)

For each of the 11 hoisted GEMMs (schedule `gemmSchedule`: `128 × 128` tiles, `wg2D`) and each of
the 11 full-tile lane-window kernels (schedule `laneSchedule`: one `1 × T` row tile per
workgroup, `wg1D`): the schedule passes its checks, the kernel's per-workgroup theorem gives the
tile contract, and `tiledSchedule_sound` yields the one-launch tensor result. (The masked `tail_*`
kernels are covered at tensor level by `LaneTensor`; their masked tiles are outside the full-tile
`TiledSchedule` notion.)
-/

@[expose] public section

namespace OpLean.Tensor

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High
open OpLean.High.Examples
open OpLean.High.Suite
open OpLean.Grid

variable [HwFp]

/-- **Schedule correctness for `gemm128Ablation2x4Hoisted1Deep`** (`gemmSchedule`, `128 × 128` tiles). -/
theorem gemm128Ablation2x4Hoisted1Deep_schedule_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches gemm128Ablation2x4Hoisted1DeepHK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 1) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 18) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec gemm128Ablation2x4Hoisted1DeepVerified.emitted
      (gridInit (vkLaunch gemm128Ablation2x4Hoisted1DeepVerified 8 kernarg (gemmSchedule ptrs u32s gx gy).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (gemmSchedule ptrs u32s gx gy).out (gemm .id A Bt (2 * (u32s 2).toNat + 1)) ∧
      (∀ a, ¬ footF32 (gemmSchedule ptrs u32s gx gy).out a → gsF.hbm a = hbm₀ a) :=
  tiledSchedule_sound (gemmSchedule ptrs u32s gx gy) (gemmSchedule_checks ptrs u32s gx gy hIn.hN hIn.hBoundC)
    gemm128Ablation2x4Hoisted1DeepVerified (HKernel.inflightCheck_gkernel gemm128Ablation2x4Hoisted1Deep_inflightCheck) (gemmSpec 18)
    gemm128Ablation2x4Hoisted1Deep_ptrProv kernarg hsep hbm₀ (gemm .id A Bt (2 * (u32s 2).toNat + 1))
    (hoistedGemm_tileContract gemm128Ablation2x4Hoisted1DeepVerified 18 gemm128Ablation2x4Hoisted1DeepHK ptrs u32s kernarg hka (by decide)
      gx gy (2 * (u32s 2).toNat + 1) hbm₀ A Bt (gemm .id A Bt (2 * (u32s 2).toNat + 1)) hIn hsep
      (fun hbmInit wgX wgY wgZ => gemm128Ablation2x4Hoisted1Deep_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit
        wgX wgY wgZ A Bt)) hC hExec

/-- **Schedule correctness for `multiWaveWmmaGemm128FastRdna3`** (`gemmSchedule`, `128 × 128` tiles). -/
theorem multiWaveWmmaGemm128FastRdna3_schedule_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128FastRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 18) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128FastRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128FastRdna3Verified 8 kernarg (gemmSchedule ptrs u32s gx gy).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (gemmSchedule ptrs u32s gx gy).out (gemm .id A Bt (2 * (u32s 2).toNat + 2)) ∧
      (∀ a, ¬ footF32 (gemmSchedule ptrs u32s gx gy).out a → gsF.hbm a = hbm₀ a) :=
  tiledSchedule_sound (gemmSchedule ptrs u32s gx gy) (gemmSchedule_checks ptrs u32s gx gy hIn.hN hIn.hBoundC)
    multiWaveWmmaGemm128FastRdna3Verified (HKernel.inflightCheck_gkernel multiWaveWmmaGemm128FastRdna3_inflightCheck) (gemmSpec 18)
    multiWaveWmmaGemm128FastRdna3_ptrProv kernarg hsep hbm₀ (gemm .id A Bt (2 * (u32s 2).toNat + 2))
    (hoistedGemm_tileContract multiWaveWmmaGemm128FastRdna3Verified 18 multiWaveWmmaGemm128FastRdna3HK ptrs u32s kernarg hka (by decide)
      gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt (gemm .id A Bt (2 * (u32s 2).toNat + 2)) hIn hsep
      (fun hbmInit wgX wgY wgZ => multiWaveWmmaGemm128FastRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit
        wgX wgY wgZ A Bt)) hC hExec

/-- **Schedule correctness for `multiWaveWmmaGemm128ReluRdna3`** (`gemmSchedule`, `128 × 128` tiles). -/
theorem multiWaveWmmaGemm128ReluRdna3_schedule_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128ReluRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 18) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128ReluRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128ReluRdna3Verified 8 kernarg (gemmSchedule ptrs u32s gx gy).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (gemmSchedule ptrs u32s gx gy).out (gemm .relu A Bt (2 * (u32s 2).toNat + 2)) ∧
      (∀ a, ¬ footF32 (gemmSchedule ptrs u32s gx gy).out a → gsF.hbm a = hbm₀ a) :=
  tiledSchedule_sound (gemmSchedule ptrs u32s gx gy) (gemmSchedule_checks ptrs u32s gx gy hIn.hN hIn.hBoundC)
    multiWaveWmmaGemm128ReluRdna3Verified (HKernel.inflightCheck_gkernel multiWaveWmmaGemm128ReluRdna3_inflightCheck) (gemmSpec 18)
    multiWaveWmmaGemm128ReluRdna3_ptrProv kernarg hsep hbm₀ (gemm .relu A Bt (2 * (u32s 2).toNat + 2))
    (hoistedGemm_tileContract multiWaveWmmaGemm128ReluRdna3Verified 18 multiWaveWmmaGemm128ReluRdna3HK ptrs u32s kernarg hka (by decide)
      gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt (gemm .relu A Bt (2 * (u32s 2).toNat + 2)) hIn hsep
      (fun hbmInit wgX wgY wgZ => multiWaveWmmaGemm128ReluRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit
        wgX wgY wgZ A Bt)) hC hExec

/-- **Schedule correctness for `multiWaveWmmaGemm128ScaleRdna3`** (`gemmSchedule`, `128 × 128` tiles). -/
theorem multiWaveWmmaGemm128ScaleRdna3_schedule_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128ScaleRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 20) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128ScaleRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128ScaleRdna3Verified 8 kernarg (gemmSchedule ptrs u32s gx gy).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (gemmSchedule ptrs u32s gx gy).out (gemm (.scale (u32s 3)) A Bt (2 * (u32s 2).toNat + 2)) ∧
      (∀ a, ¬ footF32 (gemmSchedule ptrs u32s gx gy).out a → gsF.hbm a = hbm₀ a) :=
  tiledSchedule_sound (gemmSchedule ptrs u32s gx gy) (gemmSchedule_checks ptrs u32s gx gy hIn.hN hIn.hBoundC)
    multiWaveWmmaGemm128ScaleRdna3Verified (HKernel.inflightCheck_gkernel multiWaveWmmaGemm128ScaleRdna3_inflightCheck) (gemmSpec 20)
    multiWaveWmmaGemm128ScaleRdna3_ptrProv kernarg hsep hbm₀ (gemm (.scale (u32s 3)) A Bt (2 * (u32s 2).toNat + 2))
    (hoistedGemm_tileContract multiWaveWmmaGemm128ScaleRdna3Verified 20 multiWaveWmmaGemm128ScaleRdna3HK ptrs u32s kernarg hka (by decide)
      gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt (gemm (.scale (u32s 3)) A Bt (2 * (u32s 2).toNat + 2)) hIn hsep
      (fun hbmInit wgX wgY wgZ => multiWaveWmmaGemm128ScaleRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit
        wgX wgY wgZ A Bt)) hC hExec

/-- **Schedule correctness for `multiWaveWmmaGemm128BiasAddRdna3`** (`gemmSchedule`, `128 × 128` tiles). -/
theorem multiWaveWmmaGemm128BiasAddRdna3_schedule_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128BiasAddRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 20) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128BiasAddRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128BiasAddRdna3Verified 8 kernarg (gemmSchedule ptrs u32s gx gy).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (gemmSchedule ptrs u32s gx gy).out (gemm (.bias (u32s 3)) A Bt (2 * (u32s 2).toNat + 2)) ∧
      (∀ a, ¬ footF32 (gemmSchedule ptrs u32s gx gy).out a → gsF.hbm a = hbm₀ a) :=
  tiledSchedule_sound (gemmSchedule ptrs u32s gx gy) (gemmSchedule_checks ptrs u32s gx gy hIn.hN hIn.hBoundC)
    multiWaveWmmaGemm128BiasAddRdna3Verified (HKernel.inflightCheck_gkernel multiWaveWmmaGemm128BiasAddRdna3_inflightCheck) (gemmSpec 20)
    multiWaveWmmaGemm128BiasAddRdna3_ptrProv kernarg hsep hbm₀ (gemm (.bias (u32s 3)) A Bt (2 * (u32s 2).toNat + 2))
    (hoistedGemm_tileContract multiWaveWmmaGemm128BiasAddRdna3Verified 20 multiWaveWmmaGemm128BiasAddRdna3HK ptrs u32s kernarg hka (by decide)
      gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt (gemm (.bias (u32s 3)) A Bt (2 * (u32s 2).toNat + 2)) hIn hsep
      (fun hbmInit wgX wgY wgZ => multiWaveWmmaGemm128BiasAddRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit
        wgX wgY wgZ A Bt)) hC hExec

/-- **Schedule correctness for `multiWaveWmmaGemm128ScaleReluRdna3`** (`gemmSchedule`, `128 × 128` tiles). -/
theorem multiWaveWmmaGemm128ScaleReluRdna3_schedule_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128ScaleReluRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 20) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128ScaleReluRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128ScaleReluRdna3Verified 8 kernarg (gemmSchedule ptrs u32s gx gy).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (gemmSchedule ptrs u32s gx gy).out (gemm (.scaleRelu (u32s 3)) A Bt (2 * (u32s 2).toNat + 2)) ∧
      (∀ a, ¬ footF32 (gemmSchedule ptrs u32s gx gy).out a → gsF.hbm a = hbm₀ a) :=
  tiledSchedule_sound (gemmSchedule ptrs u32s gx gy) (gemmSchedule_checks ptrs u32s gx gy hIn.hN hIn.hBoundC)
    multiWaveWmmaGemm128ScaleReluRdna3Verified (HKernel.inflightCheck_gkernel multiWaveWmmaGemm128ScaleReluRdna3_inflightCheck) (gemmSpec 20)
    multiWaveWmmaGemm128ScaleReluRdna3_ptrProv kernarg hsep hbm₀ (gemm (.scaleRelu (u32s 3)) A Bt (2 * (u32s 2).toNat + 2))
    (hoistedGemm_tileContract multiWaveWmmaGemm128ScaleReluRdna3Verified 20 multiWaveWmmaGemm128ScaleReluRdna3HK ptrs u32s kernarg hka (by decide)
      gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt (gemm (.scaleRelu (u32s 3)) A Bt (2 * (u32s 2).toNat + 2)) hIn hsep
      (fun hbmInit wgX wgY wgZ => multiWaveWmmaGemm128ScaleReluRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit
        wgX wgY wgZ A Bt)) hC hExec

/-- **Schedule correctness for `multiWaveWmmaGemm128AffineRdna3`** (`gemmSchedule`, `128 × 128` tiles). -/
theorem multiWaveWmmaGemm128AffineRdna3_schedule_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128AffineRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 22) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128AffineRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128AffineRdna3Verified 8 kernarg (gemmSchedule ptrs u32s gx gy).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (gemmSchedule ptrs u32s gx gy).out (gemm (.affine (u32s 3) (u32s 4)) A Bt (2 * (u32s 2).toNat + 2)) ∧
      (∀ a, ¬ footF32 (gemmSchedule ptrs u32s gx gy).out a → gsF.hbm a = hbm₀ a) :=
  tiledSchedule_sound (gemmSchedule ptrs u32s gx gy) (gemmSchedule_checks ptrs u32s gx gy hIn.hN hIn.hBoundC)
    multiWaveWmmaGemm128AffineRdna3Verified (HKernel.inflightCheck_gkernel multiWaveWmmaGemm128AffineRdna3_inflightCheck) (gemmSpec 22)
    multiWaveWmmaGemm128AffineRdna3_ptrProv kernarg hsep hbm₀ (gemm (.affine (u32s 3) (u32s 4)) A Bt (2 * (u32s 2).toNat + 2))
    (hoistedGemm_tileContract multiWaveWmmaGemm128AffineRdna3Verified 22 multiWaveWmmaGemm128AffineRdna3HK ptrs u32s kernarg hka (by decide)
      gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt (gemm (.affine (u32s 3) (u32s 4)) A Bt (2 * (u32s 2).toNat + 2)) hIn hsep
      (fun hbmInit wgX wgY wgZ => multiWaveWmmaGemm128AffineRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit
        wgX wgY wgZ A Bt)) hC hExec

/-- **Schedule correctness for `multiWaveWmmaGemm128AffineReluRdna3`** (`gemmSchedule`, `128 × 128` tiles). -/
theorem multiWaveWmmaGemm128AffineReluRdna3_schedule_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128AffineReluRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 22) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128AffineReluRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128AffineReluRdna3Verified 8 kernarg (gemmSchedule ptrs u32s gx gy).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (gemmSchedule ptrs u32s gx gy).out (gemm (.affineRelu (u32s 3) (u32s 4)) A Bt (2 * (u32s 2).toNat + 2)) ∧
      (∀ a, ¬ footF32 (gemmSchedule ptrs u32s gx gy).out a → gsF.hbm a = hbm₀ a) :=
  tiledSchedule_sound (gemmSchedule ptrs u32s gx gy) (gemmSchedule_checks ptrs u32s gx gy hIn.hN hIn.hBoundC)
    multiWaveWmmaGemm128AffineReluRdna3Verified (HKernel.inflightCheck_gkernel multiWaveWmmaGemm128AffineReluRdna3_inflightCheck) (gemmSpec 22)
    multiWaveWmmaGemm128AffineReluRdna3_ptrProv kernarg hsep hbm₀ (gemm (.affineRelu (u32s 3) (u32s 4)) A Bt (2 * (u32s 2).toNat + 2))
    (hoistedGemm_tileContract multiWaveWmmaGemm128AffineReluRdna3Verified 22 multiWaveWmmaGemm128AffineReluRdna3HK ptrs u32s kernarg hka (by decide)
      gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt (gemm (.affineRelu (u32s 3) (u32s 4)) A Bt (2 * (u32s 2).toNat + 2)) hIn hsep
      (fun hbmInit wgX wgY wgZ => multiWaveWmmaGemm128AffineReluRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit
        wgX wgY wgZ A Bt)) hC hExec

/-- **Schedule correctness for `multiWaveWmmaGemm128Exp2Rdna3`** (`gemmSchedule`, `128 × 128` tiles). -/
theorem multiWaveWmmaGemm128Exp2Rdna3_schedule_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128Exp2Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 18) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128Exp2Rdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128Exp2Rdna3Verified 8 kernarg (gemmSchedule ptrs u32s gx gy).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (gemmSchedule ptrs u32s gx gy).out (gemm .exp2 A Bt (2 * (u32s 2).toNat + 2)) ∧
      (∀ a, ¬ footF32 (gemmSchedule ptrs u32s gx gy).out a → gsF.hbm a = hbm₀ a) :=
  tiledSchedule_sound (gemmSchedule ptrs u32s gx gy) (gemmSchedule_checks ptrs u32s gx gy hIn.hN hIn.hBoundC)
    multiWaveWmmaGemm128Exp2Rdna3Verified (HKernel.inflightCheck_gkernel multiWaveWmmaGemm128Exp2Rdna3_inflightCheck) (gemmSpec 18)
    multiWaveWmmaGemm128Exp2Rdna3_ptrProv kernarg hsep hbm₀ (gemm .exp2 A Bt (2 * (u32s 2).toNat + 2))
    (hoistedGemm_tileContract multiWaveWmmaGemm128Exp2Rdna3Verified 18 multiWaveWmmaGemm128Exp2Rdna3HK ptrs u32s kernarg hka (by decide)
      gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt (gemm .exp2 A Bt (2 * (u32s 2).toNat + 2)) hIn hsep
      (fun hbmInit wgX wgY wgZ => multiWaveWmmaGemm128Exp2Rdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit
        wgX wgY wgZ A Bt)) hC hExec

/-- **Schedule correctness for `multiWaveWmmaGemm128SquareRdna3`** (`gemmSchedule`, `128 × 128` tiles). -/
theorem multiWaveWmmaGemm128SquareRdna3_schedule_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128SquareRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 18) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128SquareRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128SquareRdna3Verified 8 kernarg (gemmSchedule ptrs u32s gx gy).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (gemmSchedule ptrs u32s gx gy).out (gemm .square A Bt (2 * (u32s 2).toNat + 2)) ∧
      (∀ a, ¬ footF32 (gemmSchedule ptrs u32s gx gy).out a → gsF.hbm a = hbm₀ a) :=
  tiledSchedule_sound (gemmSchedule ptrs u32s gx gy) (gemmSchedule_checks ptrs u32s gx gy hIn.hN hIn.hBoundC)
    multiWaveWmmaGemm128SquareRdna3Verified (HKernel.inflightCheck_gkernel multiWaveWmmaGemm128SquareRdna3_inflightCheck) (gemmSpec 18)
    multiWaveWmmaGemm128SquareRdna3_ptrProv kernarg hsep hbm₀ (gemm .square A Bt (2 * (u32s 2).toNat + 2))
    (hoistedGemm_tileContract multiWaveWmmaGemm128SquareRdna3Verified 18 multiWaveWmmaGemm128SquareRdna3HK ptrs u32s kernarg hka (by decide)
      gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt (gemm .square A Bt (2 * (u32s 2).toNat + 2)) hIn hsep
      (fun hbmInit wgX wgY wgZ => multiWaveWmmaGemm128SquareRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit
        wgX wgY wgZ A Bt)) hC hExec

/-- **Schedule correctness for `multiWaveWmmaGemm128ClampLowRdna3`** (`gemmSchedule`, `128 × 128` tiles). -/
theorem multiWaveWmmaGemm128ClampLowRdna3_schedule_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128ClampLowRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 20) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128ClampLowRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128ClampLowRdna3Verified 8 kernarg (gemmSchedule ptrs u32s gx gy).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (gemmSchedule ptrs u32s gx gy).out (gemm (.clampLow (u32s 3)) A Bt (2 * (u32s 2).toNat + 2)) ∧
      (∀ a, ¬ footF32 (gemmSchedule ptrs u32s gx gy).out a → gsF.hbm a = hbm₀ a) :=
  tiledSchedule_sound (gemmSchedule ptrs u32s gx gy) (gemmSchedule_checks ptrs u32s gx gy hIn.hN hIn.hBoundC)
    multiWaveWmmaGemm128ClampLowRdna3Verified (HKernel.inflightCheck_gkernel multiWaveWmmaGemm128ClampLowRdna3_inflightCheck) (gemmSpec 20)
    multiWaveWmmaGemm128ClampLowRdna3_ptrProv kernarg hsep hbm₀ (gemm (.clampLow (u32s 3)) A Bt (2 * (u32s 2).toNat + 2))
    (hoistedGemm_tileContract multiWaveWmmaGemm128ClampLowRdna3Verified 20 multiWaveWmmaGemm128ClampLowRdna3HK ptrs u32s kernarg hka (by decide)
      gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt (gemm (.clampLow (u32s 3)) A Bt (2 * (u32s 2).toNat + 2)) hIn hsep
      (fun hbmInit wgX wgY wgZ => multiWaveWmmaGemm128ClampLowRdna3_emitted_inflight_refines_hbm_bv ptrs u32s kernarg hka hbmInit
        wgX wgY wgZ A Bt)) hC hExec

/-- **Schedule correctness for `expSumNorm64Wg2Fp32Rdna3`** (`laneSchedule`, one `1 × 64` row tile per workgroup). -/
theorem expSumNorm64Wg2Fp32Rdna3_schedule_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches expSumNorm64Wg2Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (hB : 4 * (gx * 64) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated expSumNorm64Wg2Fp32Rdna3HK 2 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {gsF : InflightGridState gx 2 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec expSumNorm64Wg2Fp32Rdna3Verified.emitted
      (gridInit (vkLaunch expSumNorm64Wg2Fp32Rdna3Verified 2 kernarg (laneSchedule (ptrs 2) gx 64).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneSchedule (ptrs 2) gx 64).out (softmaxShift 6 (laneRead hbm₀ (ptrs 0) 64) (laneRead hbm₀ (ptrs 1) 64)) ∧
      (∀ a, ¬ footF32 (laneSchedule (ptrs 2) gx 64).out a → gsF.hbm a = hbm₀ a) :=
  tiledSchedule_sound (laneSchedule (ptrs 2) gx 64) (laneSchedule_checks _ gx 64 hB)
    expSumNorm64Wg2Fp32Rdna3Verified expSumNorm64Wg2Fp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ expSumNorm64Wg2Fp32Rdna3_ptrProv kernarg hsep hbm₀ _
    (lane_tileContract (NW := 2) (T := 64) expSumNorm64Wg2Fp32Rdna3Verified kernarg ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ (ptrs 2) hbm₀ (softmaxShift 6 (laneRead hbm₀ (ptrs 0) 64) (laneRead hbm₀ (ptrs 1) 64))
      (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩)
      (fun g stF hRun w l => (expSumNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
        g.val 0 0 (lane_bound g.isLt hB) (hSep g.val g.isLt) stF hRun).1 w l)
      (fun g h _ stF hRun a ha => (expSumNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h
        g.val 0 0 (lane_bound g.isLt hB) (hSep g.val g.isLt) stF hRun).2 a ha))
    hC hExec

/-- **Schedule correctness for `expSumNorm128Wg4Fp32Rdna3`** (`laneSchedule`, one `1 × 128` row tile per workgroup). -/
theorem expSumNorm128Wg4Fp32Rdna3_schedule_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches expSumNorm128Wg4Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (hB : 4 * (gx * 128) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated expSumNorm128Wg4Fp32Rdna3HK 4 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {gsF : InflightGridState gx 4 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec expSumNorm128Wg4Fp32Rdna3Verified.emitted
      (gridInit (vkLaunch expSumNorm128Wg4Fp32Rdna3Verified 4 kernarg (laneSchedule (ptrs 2) gx 128).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneSchedule (ptrs 2) gx 128).out (softmaxShift 7 (laneRead hbm₀ (ptrs 0) 128) (laneRead hbm₀ (ptrs 1) 128)) ∧
      (∀ a, ¬ footF32 (laneSchedule (ptrs 2) gx 128).out a → gsF.hbm a = hbm₀ a) :=
  tiledSchedule_sound (laneSchedule (ptrs 2) gx 128) (laneSchedule_checks _ gx 128 hB)
    expSumNorm128Wg4Fp32Rdna3Verified expSumNorm128Wg4Fp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ expSumNorm128Wg4Fp32Rdna3_ptrProv kernarg hsep hbm₀ _
    (lane_tileContract (NW := 4) (T := 128) expSumNorm128Wg4Fp32Rdna3Verified kernarg ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ (ptrs 2) hbm₀ (softmaxShift 7 (laneRead hbm₀ (ptrs 0) 128) (laneRead hbm₀ (ptrs 1) 128))
      (fun (w : Fin 4) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩)
      (fun g stF hRun w l => (expSumNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
        g.val 0 0 (lane_bound g.isLt hB) (hSep g.val g.isLt) stF hRun).1 w l)
      (fun g h _ stF hRun a ha => (expSumNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h
        g.val 0 0 (lane_bound g.isLt hB) (hSep g.val g.isLt) stF hRun).2 a ha))
    hC hExec

/-- **Schedule correctness for `rmsVarNorm64Wg2Fp32Rdna3`** (`laneSchedule`, one `1 × 64` row tile per workgroup). -/
theorem rmsVarNorm64Wg2Fp32Rdna3_schedule_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches rmsVarNorm64Wg2Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (hB : 4 * (gx * 64) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated rmsVarNorm64Wg2Fp32Rdna3HK 2 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {gsF : InflightGridState gx 2 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec rmsVarNorm64Wg2Fp32Rdna3Verified.emitted
      (gridInit (vkLaunch rmsVarNorm64Wg2Fp32Rdna3Verified 2 kernarg (laneSchedule (ptrs 2) gx 64).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneSchedule (ptrs 2) gx 64).out (rmsNorm 6 (laneRead hbm₀ (ptrs 0) 64) (laneRead hbm₀ (ptrs 1) 64)) ∧
      (∀ a, ¬ footF32 (laneSchedule (ptrs 2) gx 64).out a → gsF.hbm a = hbm₀ a) :=
  tiledSchedule_sound (laneSchedule (ptrs 2) gx 64) (laneSchedule_checks _ gx 64 hB)
    rmsVarNorm64Wg2Fp32Rdna3Verified rmsVarNorm64Wg2Fp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ rmsVarNorm64Wg2Fp32Rdna3_ptrProv kernarg hsep hbm₀ _
    (lane_tileContract (NW := 2) (T := 64) rmsVarNorm64Wg2Fp32Rdna3Verified kernarg ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ (ptrs 2) hbm₀ (rmsNorm 6 (laneRead hbm₀ (ptrs 0) 64) (laneRead hbm₀ (ptrs 1) 64))
      (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩)
      (fun g stF hRun w l => (rmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
        g.val 0 0 (lane_bound g.isLt hB) (hSep g.val g.isLt) stF hRun).1 w l)
      (fun g h _ stF hRun a ha => (rmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h
        g.val 0 0 (lane_bound g.isLt hB) (hSep g.val g.isLt) stF hRun).2 a ha))
    hC hExec

/-- **Schedule correctness for `rmsVarNorm128Wg4Fp32Rdna3`** (`laneSchedule`, one `1 × 128` row tile per workgroup). -/
theorem rmsVarNorm128Wg4Fp32Rdna3_schedule_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches rmsVarNorm128Wg4Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (hB : 4 * (gx * 128) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated rmsVarNorm128Wg4Fp32Rdna3HK 4 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 4 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec rmsVarNorm128Wg4Fp32Rdna3Verified.emitted
      (gridInit (vkLaunch rmsVarNorm128Wg4Fp32Rdna3Verified 4 kernarg (laneSchedule (ptrs 3) gx 128).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneSchedule (ptrs 3) gx 128).out (rmsNormW 7 (laneRead hbm₀ (ptrs 0) 128) (laneRead hbm₀ (ptrs 1) 128) (laneRead hbm₀ (ptrs 2) 128)) ∧
      (∀ a, ¬ footF32 (laneSchedule (ptrs 3) gx 128).out a → gsF.hbm a = hbm₀ a) :=
  tiledSchedule_sound (laneSchedule (ptrs 3) gx 128) (laneSchedule_checks _ gx 128 hB)
    rmsVarNorm128Wg4Fp32Rdna3Verified rmsVarNorm128Wg4Fp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ rmsVarNorm128Wg4Fp32Rdna3_ptrProv kernarg hsep hbm₀ _
    (lane_tileContract (NW := 4) (T := 128) rmsVarNorm128Wg4Fp32Rdna3Verified kernarg ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ (ptrs 3) hbm₀ (rmsNormW 7 (laneRead hbm₀ (ptrs 0) 128) (laneRead hbm₀ (ptrs 1) 128) (laneRead hbm₀ (ptrs 2) 128))
      (fun (w : Fin 4) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩)
      (fun g stF hRun w l => (rmsVarNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
        g.val 0 0 (lane_bound g.isLt hB) (hSep g.val g.isLt) stF hRun).1 w l)
      (fun g h _ stF hRun a ha => (rmsVarNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h
        g.val 0 0 (lane_bound g.isLt hB) (hSep g.val g.isLt) stF hRun).2 a ha))
    hC hExec

/-- **Schedule correctness for `layerNormCore64Wg2Fp32Rdna3`** (`laneSchedule`, one `1 × 64` row tile per workgroup). -/
theorem layerNormCore64Wg2Fp32Rdna3_schedule_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches layerNormCore64Wg2Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (hB : 4 * (gx * 64) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated layerNormCore64Wg2Fp32Rdna3HK 2 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 2 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec layerNormCore64Wg2Fp32Rdna3Verified.emitted
      (gridInit (vkLaunch layerNormCore64Wg2Fp32Rdna3Verified 2 kernarg (laneSchedule (ptrs 3) gx 64).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneSchedule (ptrs 3) gx 64).out (layerNormCore 6 (laneRead hbm₀ (ptrs 0) 64) (laneRead hbm₀ (ptrs 1) 64) (laneRead hbm₀ (ptrs 2) 64)) ∧
      (∀ a, ¬ footF32 (laneSchedule (ptrs 3) gx 64).out a → gsF.hbm a = hbm₀ a) :=
  tiledSchedule_sound (laneSchedule (ptrs 3) gx 64) (laneSchedule_checks _ gx 64 hB)
    layerNormCore64Wg2Fp32Rdna3Verified layerNormCore64Wg2Fp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ layerNormCore64Wg2Fp32Rdna3_ptrProv kernarg hsep hbm₀ _
    (lane_tileContract (NW := 2) (T := 64) layerNormCore64Wg2Fp32Rdna3Verified kernarg ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ (ptrs 3) hbm₀ (layerNormCore 6 (laneRead hbm₀ (ptrs 0) 64) (laneRead hbm₀ (ptrs 1) 64) (laneRead hbm₀ (ptrs 2) 64))
      (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩)
      (fun g stF hRun w l => (layerNormCore64Wg2Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
        g.val 0 0 (lane_bound g.isLt hB) (hSep g.val g.isLt) stF hRun).1 w l)
      (fun g h _ stF hRun a ha => (layerNormCore64Wg2Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h
        g.val 0 0 (lane_bound g.isLt hB) (hSep g.val g.isLt) stF hRun).2 a ha))
    hC hExec

/-- **Schedule correctness for `residualRmsVarNorm64Wg2Fp32Rdna3`** (`laneSchedule`, one `1 × 64` row tile per workgroup). -/
theorem residualRmsVarNorm64Wg2Fp32Rdna3_schedule_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches residualRmsVarNorm64Wg2Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (hB : 4 * (gx * 64) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated residualRmsVarNorm64Wg2Fp32Rdna3HK 2 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16), (10, 24)], [(12, 32)], 20⟩ kernarg 0)
    {gsF : InflightGridState gx 2 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec residualRmsVarNorm64Wg2Fp32Rdna3Verified.emitted
      (gridInit (vkLaunch residualRmsVarNorm64Wg2Fp32Rdna3Verified 2 kernarg (laneSchedule (ptrs 4) gx 64).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneSchedule (ptrs 4) gx 64).out (residualRmsNorm 6 (laneRead hbm₀ (ptrs 0) 64) (laneRead hbm₀ (ptrs 1) 64) (laneRead hbm₀ (ptrs 2) 64) (laneRead hbm₀ (ptrs 3) 64)) ∧
      (∀ a, ¬ footF32 (laneSchedule (ptrs 4) gx 64).out a → gsF.hbm a = hbm₀ a) :=
  tiledSchedule_sound (laneSchedule (ptrs 4) gx 64) (laneSchedule_checks _ gx 64 hB)
    residualRmsVarNorm64Wg2Fp32Rdna3Verified residualRmsVarNorm64Wg2Fp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8), (8, 16), (10, 24)], [(12, 32)], 20⟩ residualRmsVarNorm64Wg2Fp32Rdna3_ptrProv kernarg hsep hbm₀ _
    (lane_tileContract (NW := 2) (T := 64) residualRmsVarNorm64Wg2Fp32Rdna3Verified kernarg ⟨[(4, 0), (6, 8), (8, 16), (10, 24)], [(12, 32)], 20⟩ (ptrs 4) hbm₀ (residualRmsNorm 6 (laneRead hbm₀ (ptrs 0) 64) (laneRead hbm₀ (ptrs 1) 64) (laneRead hbm₀ (ptrs 2) 64) (laneRead hbm₀ (ptrs 3) 64))
      (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩)
      (fun g stF hRun w l => (residualRmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
        g.val 0 0 (lane_bound g.isLt hB) (hSep g.val g.isLt) stF hRun).1 w l)
      (fun g h _ stF hRun a ha => (residualRmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h
        g.val 0 0 (lane_bound g.isLt hB) (hSep g.val g.isLt) stF hRun).2 a ha))
    hC hExec

/-- **Schedule correctness for `l2EnergyNorm256Wg8Fp32Rdna3`** (`laneSchedule`, one `1 × 256` row tile per workgroup). -/
theorem l2EnergyNorm256Wg8Fp32Rdna3_schedule_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches l2EnergyNorm256Wg8Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (hB : 4 * (gx * 256) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated l2EnergyNorm256Wg8Fp32Rdna3HK 8 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {gsF : InflightGridState gx 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec l2EnergyNorm256Wg8Fp32Rdna3Verified.emitted
      (gridInit (vkLaunch l2EnergyNorm256Wg8Fp32Rdna3Verified 8 kernarg (laneSchedule (ptrs 2) gx 256).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneSchedule (ptrs 2) gx 256).out (rmsNorm 8 (laneRead hbm₀ (ptrs 0) 256) (laneRead hbm₀ (ptrs 1) 256)) ∧
      (∀ a, ¬ footF32 (laneSchedule (ptrs 2) gx 256).out a → gsF.hbm a = hbm₀ a) :=
  tiledSchedule_sound (laneSchedule (ptrs 2) gx 256) (laneSchedule_checks _ gx 256 hB)
    l2EnergyNorm256Wg8Fp32Rdna3Verified l2EnergyNorm256Wg8Fp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ l2EnergyNorm256Wg8Fp32Rdna3_ptrProv kernarg hsep hbm₀ _
    (lane_tileContract (NW := 8) (T := 256) l2EnergyNorm256Wg8Fp32Rdna3Verified kernarg ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ (ptrs 2) hbm₀ (rmsNorm 8 (laneRead hbm₀ (ptrs 0) 256) (laneRead hbm₀ (ptrs 1) 256))
      (fun (w : Fin 8) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩)
      (fun g stF hRun w l => (l2EnergyNorm256Wg8Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
        g.val 0 0 (lane_bound g.isLt hB) (hSep g.val g.isLt) stF hRun).1 w l)
      (fun g h _ stF hRun a ha => (l2EnergyNorm256Wg8Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h
        g.val 0 0 (lane_bound g.isLt hB) (hSep g.val g.isLt) stF hRun).2 a ha))
    hC hExec

/-- **Schedule correctness for `wg2WaveAddU32Rdna3`** (`laneSchedule`, one `1 × 64` row tile per workgroup). -/
theorem wg2WaveAddU32Rdna3_schedule_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches wg2WaveAddU32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (hB : 4 * (gx * 64) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated wg2WaveAddU32Rdna3HK 2 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {gsF : InflightGridState gx 2 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec wg2WaveAddU32Rdna3Verified.emitted
      (gridInit (vkLaunch wg2WaveAddU32Rdna3Verified 2 kernarg (laneSchedule (ptrs 2) gx 64).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneSchedule (ptrs 2) gx 64).out (zipWith (· + ·) (laneRead hbm₀ (ptrs 0) 64) (laneRead hbm₀ (ptrs 1) 64)) ∧
      (∀ a, ¬ footF32 (laneSchedule (ptrs 2) gx 64).out a → gsF.hbm a = hbm₀ a) :=
  tiledSchedule_sound (laneSchedule (ptrs 2) gx 64) (laneSchedule_checks _ gx 64 hB)
    wg2WaveAddU32Rdna3Verified wg2WaveAddU32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ wg2WaveAddU32Rdna3_ptrProv kernarg hsep hbm₀ _
    (lane_tileContract (NW := 2) (T := 64) wg2WaveAddU32Rdna3Verified kernarg ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ (ptrs 2) hbm₀ (zipWith (· + ·) (laneRead hbm₀ (ptrs 0) 64) (laneRead hbm₀ (ptrs 1) 64))
      (fun (w : Fin 2) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩)
      (fun g stF hRun w l => (wg2WaveAddU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
        g.val 0 0 (lane_bound g.isLt hB) (hSep g.val g.isLt) stF hRun).1 w l)
      (fun g h _ stF hRun a ha => (wg2WaveAddU32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h
        g.val 0 0 (lane_bound g.isLt hB) (hSep g.val g.isLt) stF hRun).2 a ha))
    hC hExec

/-- **Schedule correctness for `wg4WaveBiasReluFp32Rdna3`** (`laneSchedule`, one `1 × 128` row tile per workgroup). -/
theorem wg4WaveBiasReluFp32Rdna3_schedule_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches wg4WaveBiasReluFp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (hB : 4 * (gx * 128) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated wg4WaveBiasReluFp32Rdna3HK 4 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 4 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec wg4WaveBiasReluFp32Rdna3Verified.emitted
      (gridInit (vkLaunch wg4WaveBiasReluFp32Rdna3Verified 4 kernarg (laneSchedule (ptrs 3) gx 128).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneSchedule (ptrs 3) gx 128).out (biasRelu (laneRead hbm₀ (ptrs 0) 128) (laneRead hbm₀ (ptrs 1) 128) (laneRead hbm₀ (ptrs 2) 128)) ∧
      (∀ a, ¬ footF32 (laneSchedule (ptrs 3) gx 128).out a → gsF.hbm a = hbm₀ a) :=
  tiledSchedule_sound (laneSchedule (ptrs 3) gx 128) (laneSchedule_checks _ gx 128 hB)
    wg4WaveBiasReluFp32Rdna3Verified wg4WaveBiasReluFp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ wg4WaveBiasReluFp32Rdna3_ptrProv kernarg hsep hbm₀ _
    (lane_tileContract (NW := 4) (T := 128) wg4WaveBiasReluFp32Rdna3Verified kernarg ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ (ptrs 3) hbm₀ (biasRelu (laneRead hbm₀ (ptrs 0) 128) (laneRead hbm₀ (ptrs 1) 128) (laneRead hbm₀ (ptrs 2) 128))
      (fun (w : Fin 4) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩)
      (fun g stF hRun w l => (wg4WaveBiasReluFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
        g.val 0 0 (lane_bound g.isLt hB) (hSep g.val g.isLt) stF hRun).1 w l)
      (fun g h _ stF hRun a ha => (wg4WaveBiasReluFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h
        g.val 0 0 (lane_bound g.isLt hB) (hSep g.val g.isLt) stF hRun).2 a ha))
    hC hExec

/-- **Schedule correctness for `wg8WaveAxpyFp32Rdna3`** (`laneSchedule`, one `1 × 256` row tile per workgroup). -/
theorem wg8WaveAxpyFp32Rdna3_schedule_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches wg8WaveAxpyFp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (hB : 4 * (gx * 256) < 2 ^ 32)
    (hSep : ∀ wgX, wgX < gx → LaneWindowsSeparated wg8WaveAxpyFp32Rdna3HK 8 ptrs wgX)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ kernarg 0)
    {gsF : InflightGridState gx 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec wg8WaveAxpyFp32Rdna3Verified.emitted
      (gridInit (vkLaunch wg8WaveAxpyFp32Rdna3Verified 8 kernarg (laneSchedule (ptrs 3) gx 256).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneSchedule (ptrs 3) gx 256).out (axpy (laneRead hbm₀ (ptrs 0) 256) (laneRead hbm₀ (ptrs 1) 256) (laneRead hbm₀ (ptrs 2) 256)) ∧
      (∀ a, ¬ footF32 (laneSchedule (ptrs 3) gx 256).out a → gsF.hbm a = hbm₀ a) :=
  tiledSchedule_sound (laneSchedule (ptrs 3) gx 256) (laneSchedule_checks _ gx 256 hB)
    wg8WaveAxpyFp32Rdna3Verified wg8WaveAxpyFp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ wg8WaveAxpyFp32Rdna3_ptrProv kernarg hsep hbm₀ _
    (lane_tileContract (NW := 8) (T := 256) wg8WaveAxpyFp32Rdna3Verified kernarg ⟨[(4, 0), (6, 8), (8, 16)], [(10, 24)], 18⟩ (ptrs 3) hbm₀ (axpy (laneRead hbm₀ (ptrs 0) 256) (laneRead hbm₀ (ptrs 1) 256) (laneRead hbm₀ (ptrs 2) 256))
      (fun (w : Fin 8) (l : Fin 32) => w.val * 32 + l.val) (fun w l => by have := w.isLt; have := l.isLt; omega) (fun c hc => ⟨⟨c / 32, by omega⟩, ⟨c % 32, Nat.mod_lt _ (by decide)⟩, by simp only; omega⟩)
      (fun g stF hRun w l => (wg8WaveAxpyFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
        g.val 0 0 (lane_bound g.isLt hB) (hSep g.val g.isLt) stF hRun).1 w l)
      (fun g h _ stF hRun a ha => (wg8WaveAxpyFp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h
        g.val 0 0 (lane_bound g.isLt hB) (hSep g.val g.isLt) stF hRun).2 a ha))
    hC hExec

/-- **Schedule correctness for `expSumNorm32Fp32Rdna3`** (`laneSchedule`, one `1 × 32` row tile per workgroup). -/
theorem expSumNorm32Fp32Rdna3_schedule_sound (gx : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches expSumNorm32Fp32Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (hB : 4 * (gx * 32) < 2 ^ 32)
    (hsep : WindowsSeparated ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ kernarg 0)
    {gsF : InflightGridState gx 1 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec expSumNorm32Fp32Rdna3Verified.emitted
      (gridInit (vkLaunch expSumNorm32Fp32Rdna3Verified 1 kernarg (laneSchedule (ptrs 2) gx 32).wg) hbm₀) gsF) :
    HoldsF32 gsF.hbm (laneSchedule (ptrs 2) gx 32).out (softmaxShift 5 (laneRead hbm₀ (ptrs 0) 32) (laneRead hbm₀ (ptrs 1) 32)) ∧
      (∀ a, ¬ footF32 (laneSchedule (ptrs 2) gx 32).out a → gsF.hbm a = hbm₀ a) :=
  tiledSchedule_sound (laneSchedule (ptrs 2) gx 32) (laneSchedule_checks _ gx 32 hB)
    expSumNorm32Fp32Rdna3Verified expSumNorm32Fp32Rdna3_gInflightCheck ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ expSumNorm32Fp32Rdna3_ptrProv kernarg hsep hbm₀ _
    (lane_tileContract (NW := 1) (T := 32) expSumNorm32Fp32Rdna3Verified kernarg ⟨[(4, 0), (6, 8)], [(8, 16)], 16⟩ (ptrs 2) hbm₀ (softmaxShift 5 (laneRead hbm₀ (ptrs 0) 32) (laneRead hbm₀ (ptrs 1) 32))
      (fun (_ : Fin 1) (l : Fin 32) => l.val) (fun _ l => l.isLt) (fun c hc => ⟨0, ⟨c, hc⟩, rfl⟩)
      (fun g stF hRun w l => (expSumNorm32Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka hbm₀
        g.val 0 0 (lane_bound g.isLt hB) stF hRun).1 l)
      (fun g h _ stF hRun a ha => (expSumNorm32Fp32Rdna3_emitted_inflight_refines_hbm ptrs u32s kernarg hka h
        g.val 0 0 (lane_bound g.isLt hB) stF hRun).2 a (fun l => ha 0 l)))
    hC hExec

end OpLean.Tensor
