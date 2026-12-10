/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tensor.Spec
public import OpLean.Grid.GridGemm

/-!
# One launch = one tensor GEMM (`OpLean.Tensor.GemmTensor`)

For each of the 11 hoisted `128 × 128`-tile WMMA GEMMs of the catalogue: if the initial HBM holds
the `bf16` tensors `A : M × K` and `Bᵀ : N × K` (`HoldsBf16`, views `gemmAView` / `gemmBView`),
then **every complete concurrent execution** of the emitted binary on a `gx × gy` grid
(`M = 128·gy`, `N = 128·gx`, `K = 16·Kt`) ends with an HBM that holds the `f32` tensor
`gemm epi A Bᵀ Kt = epi(A · B)` in the output view `gemmCView` (`HoldsF32`) and is unchanged
outside the footprint of that view.

Supported shapes (exactly those of the grid theorems): `M`, `N` any multiples of 128 with the
32-bit index bounds of `GemmTensorInputs`; `K = 32·(k + 1)` (ten kernels, `Kt = 2k + 2`) or
`K = 32·k + 16` (`gemm128Ablation2x4Hoisted1Deep`, `Kt = 2k + 1`), `k = u32s 2`; leading
dimensions `lda = ldb = u32s 0`, `ldc = u32s 1 ≥ N`.
-/

@[expose] public section

namespace OpLean.Tensor

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High
open OpLean.High.Examples
open OpLean.Grid

/-- View of `A` (`bf16x2`, `M × K`, `lda = u32s 0`). -/
def gemmAView (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (gy Kt : Nat) : MatView :=
  ⟨ptrs 0, 128 * gy, 16 * Kt, (u32s 0).toNat⟩

/-- View of `Bᵀ` (`bf16x2`, `N × K`, `ldb = u32s 0`). -/
def gemmBView (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (gx Kt : Nat) : MatView :=
  ⟨ptrs 1, 128 * gx, 16 * Kt, (u32s 0).toNat⟩

/-- View of `C` (`f32`, `M × N`, `ldc = u32s 1`). -/
def gemmCView (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (gx gy : Nat) : MatView :=
  ⟨ptrs 2, 128 * gy, 128 * gx, (u32s 1).toNat⟩

/-- Tensor-level input hypotheses of a GEMM launch: the HBM holds `A` and `Bᵀ`, plus the 32-bit
index bounds and `N ≤ ldc`. -/
structure GemmTensorInputs (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (gx gy Kt : Nat)
    (hbm₀ : HBM) (A Bt : MatBf16) : Prop where
  hA : HoldsBf16 hbm₀ (gemmAView ptrs u32s gy Kt) A
  hB : HoldsBf16 hbm₀ (gemmBView ptrs u32s gx Kt) Bt
  hBoundA : 2 * ((128 * gy) * (u32s 0).toNat + (16 * Kt + 16)) < 2 ^ 32
  hBoundB : 2 * ((128 * gx) * (u32s 0).toNat + (16 * Kt + 16)) < 2 ^ 32
  hN : 128 * gx ≤ (u32s 1).toNat
  hBoundC : 4 * ((128 * gy) * (u32s 1).toNat + 128 * gx) < 2 ^ 32

theorem GemmTensorInputs.toGrid {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32}
    {gx gy Kt : Nat} {hbm₀ : HBM} {A Bt : MatBf16}
    (h : GemmTensorInputs ptrs u32s gx gy Kt hbm₀ A Bt) :
    GemmGridInputs ptrs u32s gx gy Kt hbm₀ A Bt where
  hA := fun row j hrow hj =>
    (holdsBf16_iff_pairs hbm₀ (gemmAView ptrs u32s gy Kt) A (by simp only [gemmAView]; omega)).1
      h.hA row j hrow hj
  hB := fun col j hcol hj =>
    (holdsBf16_iff_pairs hbm₀ (gemmBView ptrs u32s gx Kt) Bt (by simp only [gemmBView]; omega)).1
      h.hB col j hcol hj
  hBoundA := h.hBoundA
  hBoundB := h.hBoundB
  hN := h.hN
  hBoundC := h.hBoundC

/-- Conversely the grid-level input hypotheses are the tensor-level ones. -/
theorem GemmTensorInputs.ofGrid {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32}
    {gx gy Kt : Nat} {hbm₀ : HBM} {A Bt : MatBf16}
    (h : GemmGridInputs ptrs u32s gx gy Kt hbm₀ A Bt) :
    GemmTensorInputs ptrs u32s gx gy Kt hbm₀ A Bt where
  hA := (holdsBf16_iff_pairs hbm₀ (gemmAView ptrs u32s gy Kt) A (by simp only [gemmAView]; omega)).2
      (fun row j hrow hj => h.hA row j hrow hj)
  hB := (holdsBf16_iff_pairs hbm₀ (gemmBView ptrs u32s gx Kt) Bt (by simp only [gemmBView]; omega)).2
      (fun col j hcol hj => h.hB col j hcol hj)
  hBoundA := h.hBoundA
  hBoundB := h.hBoundB
  hN := h.hN
  hBoundC := h.hBoundC

/-- **Tiles → tensor.** The per-tile grid conclusion (`*_grid_sound`) is exactly "the final HBM
holds `val` on the whole `128 gy × 128 gx` output view, and nothing outside its footprint
changed" (2-D tile coverage, `tile2_cover`). -/
theorem gemm_tensor_of_grid {hbm₀ hF : HBM} {ptrC : BitVec 64} {N gx gy : Nat} (val : MatF32)
    (hT : ∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
      hF (gemmCAddr ptrC N wgX wgY r c) = val (128 * wgY + r) (128 * wgX + c))
    (hFr : ∀ a, (∀ wgX wgY r c, wgX < gx → wgY < gy → r < 128 → c < 128 →
        gemmCAddr ptrC N wgX wgY r c ≠ a) → hF a = hbm₀ a) :
    HoldsF32 hF ⟨ptrC, 128 * gy, 128 * gx, N⟩ val ∧
      (∀ a, ¬ footF32 ⟨ptrC, 128 * gy, 128 * gx, N⟩ a → hF a = hbm₀ a) := by
  constructor
  · intro i j hi hj
    obtain ⟨bx, by_, r, c, hbx, hby, hr, hc, rfl, rfl⟩ :=
      tile2_cover (TM := 128) (TN := 128) (gx := gx) (gy := gy) (i := i) (j := j)
        (by simp only at hi; omega) (by simp only at hj; omega)
    exact hT bx by_ r c hbx hby hr hc
  · intro a ha
    apply hFr
    intro wgX wgY r c hX hY hr hc he
    exact ha ⟨128 * wgY + r, 128 * wgX + c, by dsimp only; omega, by dsimp only; omega, he⟩

/-- The footprint of the output view is exactly the union of the grid's output tiles. -/
theorem footF32_gemmCView_iff (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (gx gy : Nat)
    (a : BitVec 64) :
    footF32 (gemmCView ptrs u32s gx gy) a ↔ ∃ wgX wgY r c, wgX < gx ∧ wgY < gy ∧ r < 128 ∧ c < 128 ∧
      gemmCAddr (ptrs 2) (u32s 1).toNat wgX wgY r c = a := by
  constructor
  · rintro ⟨i, j, hi, hj, rfl⟩
    simp only [gemmCView] at hi hj
    obtain ⟨bx, by_, r, c, hbx, hby, hr, hc, rfl, rfl⟩ :=
      tile2_cover (TM := 128) (TN := 128) (gx := gx) (gy := gy) (i := i) (j := j) (by omega) (by omega)
    exact ⟨bx, by_, r, c, hbx, hby, hr, hc, rfl⟩
  · rintro ⟨wgX, wgY, r, c, hX, hY, hr, hc, rfl⟩
    exact ⟨128 * wgY + r, 128 * wgX + c, by simp only [gemmCView]; omega,
      by simp only [gemmCView]; omega, rfl⟩

variable [HwFp]

/-- **Tensor-level soundness of `gemm128Ablation2x4Hoisted1Deep`**: one launch on a `gx × gy` grid computes
`C = gemm .id A Bᵀ Kt` on the whole `128 gy × 128 gx` output tensor (`Kt = 2 * (u32s 2).toNat + 1`). -/
theorem gemm128Ablation2x4Hoisted1Deep_tensor_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches gemm128Ablation2x4Hoisted1DeepHK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 1) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 18) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec gemm128Ablation2x4Hoisted1DeepVerified.emitted
      (gridInit (vkLaunch gemm128Ablation2x4Hoisted1DeepVerified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    HoldsF32 gsF.hbm (gemmCView ptrs u32s gx gy) (gemm .id A Bt (2 * (u32s 2).toNat + 1)) ∧
      (∀ a, ¬ footF32 (gemmCView ptrs u32s gx gy) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := gemm128Ablation2x4Hoisted1Deep_grid_sound gx gy ptrs u32s kernarg hka hbm₀ A Bt hIn.toGrid hsep hC hExec
  exact gemm_tensor_of_grid (gemm .id A Bt (2 * (u32s 2).toNat + 1)) hT hF

/-- **Tensor-level soundness of `multiWaveWmmaGemm128FastRdna3`**: one launch on a `gx × gy` grid computes
`C = gemm .id A Bᵀ Kt` on the whole `128 gy × 128 gx` output tensor (`Kt = 2 * (u32s 2).toNat + 2`). -/
theorem multiWaveWmmaGemm128FastRdna3_tensor_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128FastRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 18) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128FastRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128FastRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    HoldsF32 gsF.hbm (gemmCView ptrs u32s gx gy) (gemm .id A Bt (2 * (u32s 2).toNat + 2)) ∧
      (∀ a, ¬ footF32 (gemmCView ptrs u32s gx gy) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := multiWaveWmmaGemm128FastRdna3_grid_sound gx gy ptrs u32s kernarg hka hbm₀ A Bt hIn.toGrid hsep hC hExec
  exact gemm_tensor_of_grid (gemm .id A Bt (2 * (u32s 2).toNat + 2)) hT hF

/-- **Tensor-level soundness of `multiWaveWmmaGemm128ReluRdna3`**: one launch on a `gx × gy` grid computes
`C = gemm .relu A Bᵀ Kt` on the whole `128 gy × 128 gx` output tensor (`Kt = 2 * (u32s 2).toNat + 2`). -/
theorem multiWaveWmmaGemm128ReluRdna3_tensor_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128ReluRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 18) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128ReluRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128ReluRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    HoldsF32 gsF.hbm (gemmCView ptrs u32s gx gy) (gemm .relu A Bt (2 * (u32s 2).toNat + 2)) ∧
      (∀ a, ¬ footF32 (gemmCView ptrs u32s gx gy) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := multiWaveWmmaGemm128ReluRdna3_grid_sound gx gy ptrs u32s kernarg hka hbm₀ A Bt hIn.toGrid hsep hC hExec
  exact gemm_tensor_of_grid (gemm .relu A Bt (2 * (u32s 2).toNat + 2)) hT hF

/-- **Tensor-level soundness of `multiWaveWmmaGemm128ScaleRdna3`**: one launch on a `gx × gy` grid computes
`C = gemm (.scale (u32s 3)) A Bᵀ Kt` on the whole `128 gy × 128 gx` output tensor (`Kt = 2 * (u32s 2).toNat + 2`). -/
theorem multiWaveWmmaGemm128ScaleRdna3_tensor_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128ScaleRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 20) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128ScaleRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128ScaleRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    HoldsF32 gsF.hbm (gemmCView ptrs u32s gx gy) (gemm (.scale (u32s 3)) A Bt (2 * (u32s 2).toNat + 2)) ∧
      (∀ a, ¬ footF32 (gemmCView ptrs u32s gx gy) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := multiWaveWmmaGemm128ScaleRdna3_grid_sound gx gy ptrs u32s kernarg hka hbm₀ A Bt hIn.toGrid hsep hC hExec
  exact gemm_tensor_of_grid (gemm (.scale (u32s 3)) A Bt (2 * (u32s 2).toNat + 2)) hT hF

/-- **Tensor-level soundness of `multiWaveWmmaGemm128BiasAddRdna3`**: one launch on a `gx × gy` grid computes
`C = gemm (.bias (u32s 3)) A Bᵀ Kt` on the whole `128 gy × 128 gx` output tensor (`Kt = 2 * (u32s 2).toNat + 2`). -/
theorem multiWaveWmmaGemm128BiasAddRdna3_tensor_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128BiasAddRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 20) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128BiasAddRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128BiasAddRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    HoldsF32 gsF.hbm (gemmCView ptrs u32s gx gy) (gemm (.bias (u32s 3)) A Bt (2 * (u32s 2).toNat + 2)) ∧
      (∀ a, ¬ footF32 (gemmCView ptrs u32s gx gy) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := multiWaveWmmaGemm128BiasAddRdna3_grid_sound gx gy ptrs u32s kernarg hka hbm₀ A Bt hIn.toGrid hsep hC hExec
  exact gemm_tensor_of_grid (gemm (.bias (u32s 3)) A Bt (2 * (u32s 2).toNat + 2)) hT hF

/-- **Tensor-level soundness of `multiWaveWmmaGemm128ScaleReluRdna3`**: one launch on a `gx × gy` grid computes
`C = gemm (.scaleRelu (u32s 3)) A Bᵀ Kt` on the whole `128 gy × 128 gx` output tensor (`Kt = 2 * (u32s 2).toNat + 2`). -/
theorem multiWaveWmmaGemm128ScaleReluRdna3_tensor_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128ScaleReluRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 20) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128ScaleReluRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128ScaleReluRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    HoldsF32 gsF.hbm (gemmCView ptrs u32s gx gy) (gemm (.scaleRelu (u32s 3)) A Bt (2 * (u32s 2).toNat + 2)) ∧
      (∀ a, ¬ footF32 (gemmCView ptrs u32s gx gy) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := multiWaveWmmaGemm128ScaleReluRdna3_grid_sound gx gy ptrs u32s kernarg hka hbm₀ A Bt hIn.toGrid hsep hC hExec
  exact gemm_tensor_of_grid (gemm (.scaleRelu (u32s 3)) A Bt (2 * (u32s 2).toNat + 2)) hT hF

/-- **Tensor-level soundness of `multiWaveWmmaGemm128AffineRdna3`**: one launch on a `gx × gy` grid computes
`C = gemm (.affine (u32s 3) (u32s 4)) A Bᵀ Kt` on the whole `128 gy × 128 gx` output tensor (`Kt = 2 * (u32s 2).toNat + 2`). -/
theorem multiWaveWmmaGemm128AffineRdna3_tensor_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128AffineRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 22) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128AffineRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128AffineRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    HoldsF32 gsF.hbm (gemmCView ptrs u32s gx gy) (gemm (.affine (u32s 3) (u32s 4)) A Bt (2 * (u32s 2).toNat + 2)) ∧
      (∀ a, ¬ footF32 (gemmCView ptrs u32s gx gy) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := multiWaveWmmaGemm128AffineRdna3_grid_sound gx gy ptrs u32s kernarg hka hbm₀ A Bt hIn.toGrid hsep hC hExec
  exact gemm_tensor_of_grid (gemm (.affine (u32s 3) (u32s 4)) A Bt (2 * (u32s 2).toNat + 2)) hT hF

/-- **Tensor-level soundness of `multiWaveWmmaGemm128AffineReluRdna3`**: one launch on a `gx × gy` grid computes
`C = gemm (.affineRelu (u32s 3) (u32s 4)) A Bᵀ Kt` on the whole `128 gy × 128 gx` output tensor (`Kt = 2 * (u32s 2).toNat + 2`). -/
theorem multiWaveWmmaGemm128AffineReluRdna3_tensor_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128AffineReluRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 22) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128AffineReluRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128AffineReluRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    HoldsF32 gsF.hbm (gemmCView ptrs u32s gx gy) (gemm (.affineRelu (u32s 3) (u32s 4)) A Bt (2 * (u32s 2).toNat + 2)) ∧
      (∀ a, ¬ footF32 (gemmCView ptrs u32s gx gy) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := multiWaveWmmaGemm128AffineReluRdna3_grid_sound gx gy ptrs u32s kernarg hka hbm₀ A Bt hIn.toGrid hsep hC hExec
  exact gemm_tensor_of_grid (gemm (.affineRelu (u32s 3) (u32s 4)) A Bt (2 * (u32s 2).toNat + 2)) hT hF

/-- **Tensor-level soundness of `multiWaveWmmaGemm128Exp2Rdna3`**: one launch on a `gx × gy` grid computes
`C = gemm .exp2 A Bᵀ Kt` on the whole `128 gy × 128 gx` output tensor (`Kt = 2 * (u32s 2).toNat + 2`). -/
theorem multiWaveWmmaGemm128Exp2Rdna3_tensor_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128Exp2Rdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 18) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128Exp2Rdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128Exp2Rdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    HoldsF32 gsF.hbm (gemmCView ptrs u32s gx gy) (gemm .exp2 A Bt (2 * (u32s 2).toNat + 2)) ∧
      (∀ a, ¬ footF32 (gemmCView ptrs u32s gx gy) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := multiWaveWmmaGemm128Exp2Rdna3_grid_sound gx gy ptrs u32s kernarg hka hbm₀ A Bt hIn.toGrid hsep hC hExec
  exact gemm_tensor_of_grid (gemm .exp2 A Bt (2 * (u32s 2).toNat + 2)) hT hF

/-- **Tensor-level soundness of `multiWaveWmmaGemm128SquareRdna3`**: one launch on a `gx × gy` grid computes
`C = gemm .square A Bᵀ Kt` on the whole `128 gy × 128 gx` output tensor (`Kt = 2 * (u32s 2).toNat + 2`). -/
theorem multiWaveWmmaGemm128SquareRdna3_tensor_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128SquareRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 18) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128SquareRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128SquareRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    HoldsF32 gsF.hbm (gemmCView ptrs u32s gx gy) (gemm .square A Bt (2 * (u32s 2).toNat + 2)) ∧
      (∀ a, ¬ footF32 (gemmCView ptrs u32s gx gy) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := multiWaveWmmaGemm128SquareRdna3_grid_sound gx gy ptrs u32s kernarg hka hbm₀ A Bt hIn.toGrid hsep hC hExec
  exact gemm_tensor_of_grid (gemm .square A Bt (2 * (u32s 2).toNat + 2)) hT hF

/-- **Tensor-level soundness of `multiWaveWmmaGemm128ClampLowRdna3`**: one launch on a `gx × gy` grid computes
`C = gemm (.clampLow (u32s 3)) A Bᵀ Kt` on the whole `128 gy × 128 gx` output tensor (`Kt = 2 * (u32s 2).toNat + 2`). -/
theorem multiWaveWmmaGemm128ClampLowRdna3_tensor_sound (gx gy : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches multiWaveWmmaGemm128ClampLowRdna3HK ptrs u32s kernarg)
    (hbm₀ : HBM) (A Bt : MatBf16)
    (hIn : GemmTensorInputs ptrs u32s gx gy (2 * (u32s 2).toNat + 2) hbm₀ A Bt)
    (hsep : WindowsSeparated (gemmSpec 20) kernarg 0)
    {gsF : InflightGridState (gx * gy) 8 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec multiWaveWmmaGemm128ClampLowRdna3Verified.emitted
      (gridInit (vkLaunch multiWaveWmmaGemm128ClampLowRdna3Verified 8 kernarg (wg2D gx)) hbm₀) gsF) :
    HoldsF32 gsF.hbm (gemmCView ptrs u32s gx gy) (gemm (.clampLow (u32s 3)) A Bt (2 * (u32s 2).toNat + 2)) ∧
      (∀ a, ¬ footF32 (gemmCView ptrs u32s gx gy) a → gsF.hbm a = hbm₀ a) := by
  obtain ⟨hT, hF⟩ := multiWaveWmmaGemm128ClampLowRdna3_grid_sound gx gy ptrs u32s kernarg hka hbm₀ A Bt hIn.toGrid hsep hC hExec
  exact gemm_tensor_of_grid (gemm (.clampLow (u32s 3)) A Bt (2 * (u32s 2).toNat + 2)) hT hF

end OpLean.Tensor
