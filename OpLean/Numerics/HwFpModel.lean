/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Numerics.HwFpLaws

/-!
# Consistency of the hardware accuracy hypotheses (`OpLean.Numerics.HwFpModel`)

A (noncomputable) model `hwModel : HwFp` whose `rcp`, `exp2` and WMMA dot product are the real
results rounded once to binary32 (`roundReal`), and the theorem `hwFpLaws_satisfiable`: it
satisfies `WmmaDotAcc` with `(u32, 2·eta32)`, `RcpAcc` with `docRcpEps = 2⁻²²` and `Exp2Acc` with
`(docExp2Eps, docExp2Eta) = (2⁻²², 2⁻¹²⁶)`. Hence the named hypotheses are jointly satisfiable
(they do not make the real-number theorems vacuous). Whether the silicon satisfies them is an
empirical question the hypotheses make explicit.
-/

@[expose] public section

namespace OpLean.Numerics

open OpLean.Lang

set_option maxRecDepth 100000

/-- Round a real number to binary32: truncate `|y|` to a multiple of `2⁻³⁰⁰`, then round once with
`f32FromDyadic` (round-to-nearest-even). -/
noncomputable def roundReal (y : ℝ) : BitVec 32 :=
  f32FromDyadic (decide (y < 0)) ⌊|y| * 2 ^ (300 : ℕ)⌋₊ (-300)

theorem roundReal_spec (y : ℝ) (hy : |y| ≤ omega32) :
    f32Fin (roundReal y) ∧ |f32Val (roundReal y) - y| ≤ u32 * |y| + 2 * eta32 ∧
      (0 ≤ y → 0 ≤ f32Val (roundReal y)) := by
  set N := ⌊|y| * 2 ^ (300 : ℕ)⌋₊ with hN
  have hp : (0 : ℝ) < 2 ^ (300 : ℕ) := by positivity
  have hfl : (N : ℝ) ≤ |y| * 2 ^ (300 : ℕ) := Nat.floor_le (by positivity)
  have hfl2 : |y| * 2 ^ (300 : ℕ) < N + 1 := Nat.lt_floor_add_one _
  have hz : (2 : ℝ) ^ (-300 : ℤ) = 1 / 2 ^ (300 : ℕ) := by rw [zpow_neg]; norm_num
  set X := (N : ℝ) * 2 ^ (-300 : ℤ) with hX
  have hX1 : X ≤ |y| := by
    rw [hX, hz, mul_one_div, div_le_iff₀ hp]; exact hfl
  have hX2 : |y| - X ≤ 1 / 2 ^ (300 : ℕ) := by
    rw [hX, hz, mul_one_div]
    have : |y| < (N + 1) / 2 ^ (300 : ℕ) := by rw [lt_div_iff₀ hp]; exact hfl2
    rw [add_div] at this
    linarith
  have hX0 : 0 ≤ X := by positivity
  obtain ⟨hfin, R, hR0, hv, herr, -⟩ := f32FromDyadic_roundSpec (decide (y < 0)) N (-300)
    (le_trans hX1 hy)
  refine ⟨hfin, ?_, ?_⟩
  · unfold roundReal
    rw [hv]
    set s := decide (y < 0) with hs
    have hys : y = sgnR s * |y| := by
      rw [hs]
      by_cases h : y < 0
      · simp [sgnR, h, abs_of_neg h]
      · simp [sgnR, h, abs_of_nonneg (not_lt.1 h)]
    have e : sgnR s * R - y = sgnR s * (R - abs y) := by
      rw [mul_sub, ← hys]
    rw [e, abs_mul, sgnR_abs, one_mul]
    have h1 : |R - abs y| ≤ |R - X| + |X - abs y| := abs_sub_le _ _ _
    have h2 : |X - abs y| ≤ 1 / 2 ^ (300 : ℕ) := by
      rw [abs_sub_comm, abs_of_nonneg (by linarith)]; exact hX2
    have h3 : (1 : ℝ) / 2 ^ (300 : ℕ) ≤ eta32 := by
      unfold eta32; apply one_div_le_one_div_of_le (by positivity)
      exact pow_le_pow_right₀ (by norm_num) (by norm_num)
    have h4 : u32 * X ≤ u32 * |y| := mul_le_mul_of_nonneg_left hX1 u32_pos.le
    linarith
  · intro hy0
    unfold roundReal
    rw [hv]
    have : decide (y < 0) = false := decide_eq_false (not_lt.2 hy0)
    rw [this]; simp [sgnR, hR0]

/-- The rounded-real hardware model. -/
@[instance_reducible] noncomputable def hwModel : HwFp where
  rcp := fun x => roundReal (f32Val x)⁻¹
  exp2 := fun x => roundReal ((2 : ℝ) ^ (f32Val x))
  wmmaDot := fun a b c => roundReal (wmmaExact a b c)

theorem abs_wmmaExact_le (a b : Fin 16 → BitVec 16) (c : BitVec 32) :
    |wmmaExact a b c| ≤ wmmaScale a b c := by
  unfold wmmaExact wmmaScale
  exact le_trans (abs_add_le _ _) (add_le_add le_rfl (Finset.abs_sum_le_sum_abs _ _))

theorem wmmaDotAcc_fused : WmmaDotAcc hwModel u32 (2 * eta32) := by
  refine ⟨u32_pos.le, by have := eta32_pos; positivity, ?_⟩
  intro a b c _ _ _ hs
  have h1 := abs_wmmaExact_le a b c
  have hr : |wmmaExact a b c| ≤ omega32 :=
    le_trans h1 (le_trans hs (by unfold wmmaRange omega32; norm_num))
  obtain ⟨hf, he, -⟩ := roundReal_spec _ hr
  refine ⟨hf, le_trans he ?_⟩
  have := mul_le_mul_of_nonneg_left h1 u32_pos.le
  linarith

theorem rcpAcc_model : RcpAcc hwModel docRcpEps := by
  refine ⟨by unfold docRcpEps; positivity, ?_⟩
  intro x _ hlo hhi
  have hx0 : 0 < |f32Val x| := lt_of_lt_of_le (by unfold minNormal32; positivity) hlo
  have hinv : |(f32Val x)⁻¹| = |f32Val x|⁻¹ := abs_inv _
  have hlo' : (1 : ℝ) / 2 ^ 126 ≤ |(f32Val x)⁻¹| := by
    rw [hinv, one_div]; exact inv_anti₀ hx0 hhi
  have hhi' : |(f32Val x)⁻¹| ≤ 2 ^ 126 := by
    rw [hinv]
    have : (1 : ℝ) / 2 ^ 126 ≤ |f32Val x| := hlo
    calc |f32Val x|⁻¹ ≤ (1 / 2 ^ 126)⁻¹ := inv_anti₀ (by positivity) this
      _ = 2 ^ 126 := by norm_num
  obtain ⟨hf, he, -⟩ := roundReal_spec (f32Val x)⁻¹
    (le_trans hhi' (by unfold omega32; norm_num))
  refine ⟨hf, le_trans he ?_⟩
  unfold docRcpEps u32 eta32
  have : (2 : ℝ) * (1 / 2 ^ 150) ≤ (1 / 2 ^ 22 - 1 / 2 ^ 24) * (1 / 2 ^ 126) := by norm_num
  have h2 : (1 / 2 ^ 22 - 1 / 2 ^ 24) * (1 / 2 ^ 126) ≤ (1 / 2 ^ 22 - 1 / 2 ^ 24) * |(f32Val x)⁻¹| :=
    mul_le_mul_of_nonneg_left hlo' (by norm_num)
  linarith

theorem exp2Acc_model : Exp2Acc hwModel docExp2Eps docExp2Eta := by
  refine ⟨by unfold docExp2Eps; positivity, by unfold docExp2Eta; positivity, ?_⟩
  intro x _ hx
  have hpos : (0 : ℝ) < (2 : ℝ) ^ (f32Val x) := Real.rpow_pos_of_pos (by norm_num) _
  have hle : (2 : ℝ) ^ (f32Val x) ≤ 2 ^ (127 : ℕ) := by
    rw [← Real.rpow_natCast]
    exact Real.rpow_le_rpow_of_exponent_le (by norm_num) (by exact_mod_cast hx)
  have hr : |(2 : ℝ) ^ (f32Val x)| ≤ omega32 := by
    rw [abs_of_pos hpos]; exact le_trans hle (by unfold omega32; norm_num)
  obtain ⟨hf, he, hnn⟩ := roundReal_spec _ hr
  refine ⟨hf, hnn hpos.le, ?_⟩
  rw [abs_of_pos hpos] at he
  refine le_trans he ?_
  unfold docExp2Eps docExp2Eta u32 eta32
  have : (2 : ℝ) * (1 / 2 ^ 150) ≤ 1 / 2 ^ 126 := by norm_num
  have h2 : (1 : ℝ) / 2 ^ 24 * (2 : ℝ) ^ (f32Val x) ≤ 1 / 2 ^ 22 * (2 : ℝ) ^ (f32Val x) :=
    mul_le_mul_of_nonneg_right (by norm_num) hpos.le
  linarith

/-- **The hardware hypotheses are jointly satisfiable** at the documented constants. -/
theorem hwFpLaws_satisfiable :
    ∃ hw : HwFp, WmmaDotAcc hw u32 (2 * eta32) ∧ RcpAcc hw docRcpEps ∧
      Exp2Acc hw docExp2Eps docExp2Eta :=
  ⟨hwModel, wmmaDotAcc_fused, rcpAcc_model, exp2Acc_model⟩

end OpLean.Numerics
