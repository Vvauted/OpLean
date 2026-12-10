/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Numerics.SumErr
public import OpLean.Numerics.GemmErr

/-!
# Forward error of the catalogue RMS-norm dataflow (`OpLean.Numerics.NormErr`)

The RMS-type norm kernels of the catalogue (`rms_var_norm_{64_wg2,128_wg4}`,
`l2_energy_norm_256_wg8`) compute, for lane `c` of a row of `2^K` elements,

  `out_c = f32Mul x_c (rcp (f32Add (butterflyTree .sum (j ↦ f32Mul x_j x_j) K c) eps_c))`
  (`rms_var_norm_128_wg4` additionally multiplies by `wt_c`),

i.e. the real reference `x_c / (Σ_j x_j² + eps_c)` (resp. `x_c · wt_c / (Σ_j x_j² + eps_c)`):
no square root and no `1/n` — those are folded into the host-supplied `eps`/`wt` tensors by the
kernel design. This file bounds the distance of the bit-level result from that real reference
stage by stage (leaves → tree → `+eps` → `rcp` → products), under the hardware hypothesis
`RcpAcc hw εr`.
-/

@[expose] public section

namespace OpLean.Numerics

open OpLean.Lang OpLean.High

set_option maxRecDepth 100000

theorem evalHMapWord_frcp [HwFp] (s a b : BitVec 32) : evalHMapWord .frcp s a b = HwFp.rcp s := rfl
theorem evalHMapWord_exp [HwFp] (s a b : BitVec 32) : evalHMapWord .exp s a b = HwFp.exp2 s := rfl

/-- An exact word approximates its own value. -/
theorem Approx.self {w : BitVec 32} (h : f32Fin w) : Approx w (f32Val w) 0 :=
  ⟨h, by simp⟩

theorem Approx.mono {C : BitVec 32} {X E E' : ℝ} (h : Approx C X E) (hE : E ≤ E') :
    Approx C X E' := ⟨h.1, le_trans h.2 hE⟩

/-- Product of two approximations through `f32Mul`. -/
theorem approx_mul {C₁ C₂ : BitVec 32} {X₁ X₂ E₁ E₂ : ℝ} (h₁ : Approx C₁ X₁ E₁) (h₂ : Approx C₂ X₂ E₂)
    (hE₁ : 0 ≤ E₁) (hR : (|X₁| + E₁) * (|X₂| + E₂) ≤ omega32) :
    Approx (f32Mul C₁ C₂) (X₁ * X₂)
      ((|X₁| * E₂ + |X₂| * E₁ + E₁ * E₂) + u32 * (|X₁ * X₂| + (|X₁| * E₂ + |X₂| * E₁ + E₁ * E₂)) +
        eta32) := by
  have ha₁ := h₁.abs_le
  have ha₂ := h₂.abs_le
  have hr : |f32Val C₁ * f32Val C₂| ≤ omega32 := by
    rw [abs_mul]; exact le_trans (mul_le_mul ha₁ ha₂ (abs_nonneg _) (by positivity)) hR
  have h := f32Mul_roundsTo C₁ C₂ h₁.1 h₂.1 hr
  refine ⟨h.fin, h.err_trans ?_⟩
  have e : f32Val C₁ * f32Val C₂ - X₁ * X₂ =
      X₁ * (f32Val C₂ - X₂) + X₂ * (f32Val C₁ - X₁) + (f32Val C₁ - X₁) * (f32Val C₂ - X₂) := by ring
  rw [e]
  have t1 : |X₁ * (f32Val C₂ - X₂)| ≤ |X₁| * E₂ := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left h₂.2 (abs_nonneg _)
  have t2 : |X₂ * (f32Val C₁ - X₁)| ≤ |X₂| * E₁ := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left h₁.2 (abs_nonneg _)
  have t3 : |(f32Val C₁ - X₁) * (f32Val C₂ - X₂)| ≤ E₁ * E₂ := by
    rw [abs_mul]; exact mul_le_mul h₁.2 h₂.2 (abs_nonneg _) hE₁
  have := abs_add_le (X₁ * (f32Val C₂ - X₂) + X₂ * (f32Val C₁ - X₁)) ((f32Val C₁ - X₁) * (f32Val C₂ - X₂))
  have := abs_add_le (X₁ * (f32Val C₂ - X₂)) (X₂ * (f32Val C₁ - X₁))
  linarith

-- ---------------------------------------------------------------------------
-- Stage bounds
-- ---------------------------------------------------------------------------

/-- Sum of squares `S = Σ_{j<2^K} x_j²`. -/
noncomputable def sumSq (x : Nat → BitVec 32) (K : Nat) : ℝ :=
  ∑ j ∈ Finset.range (2 ^ K), f32Val (x j) ^ 2

/-- Error bound of the computed sum of squares. -/
noncomputable def ssErr (K : Nat) (S : ℝ) : ℝ :=
  treeErrBound K ((1 + u32) * S + 2 ^ K * eta32) + (u32 * S + 2 ^ K * eta32)

/-- Error bound of the computed denominator `ss + eps` (exact `D = S + eps`). -/
noncomputable def denErr (K : Nat) (S D : ℝ) : ℝ := ssErr K S + u32 * (D + ssErr K S) + eta32

/-- Error bound of the computed reciprocal of the denominator. -/
noncomputable def rcpErr (εr : ℝ) (K : Nat) (S D : ℝ) : ℝ :=
  εr / (D - denErr K S D) + denErr K S D / ((D - denErr K S D) * D)

theorem sumSq_nonneg (x : Nat → BitVec 32) (K : Nat) : 0 ≤ sumSq x K :=
  Finset.sum_nonneg (fun _ _ => sq_nonneg _)

theorem treeErrBound_mono {K : Nat} {S S' : ℝ} (h : S ≤ S') : treeErrBound K S ≤ treeErrBound K S' := by
  unfold treeErrBound
  have : (0 : ℝ) ≤ (1 + u32) ^ K - 1 := by
    have := one_le_pow₀ (n := K) (by linarith [u32_pos] : (1 : ℝ) ≤ 1 + u32); linarith
  nlinarith

theorem treeErrBound_nonneg (K : Nat) {S : ℝ} (hS : 0 ≤ S) : 0 ≤ treeErrBound K S := by
  unfold treeErrBound
  have h1 := one_le_pow₀ (n := K) (by linarith [u32_pos] : (1 : ℝ) ≤ 1 + u32)
  have h2 := one_le_pow₀ (n := K) (by norm_num : (1 : ℝ) ≤ 2)
  have := eta32_pos
  have e1 : 0 ≤ ((1 + u32) ^ K - 1) * S := mul_nonneg (by linarith) hS
  have e2 : 0 ≤ (2 ^ K - 1) * (1 + u32) ^ K * eta32 := by
    apply mul_nonneg (mul_nonneg (by linarith) (by linarith)) this.le
  linarith

theorem ssErr_nonneg (K : Nat) {S : ℝ} (hS : 0 ≤ S) : 0 ≤ ssErr K S := by
  unfold ssErr
  have := u32_pos; have := eta32_pos
  have := treeErrBound_nonneg K (S := (1 + u32) * S + 2 ^ K * eta32) (by positivity)
  positivity

/-- **Sum of squares through the butterfly tree.** -/
theorem sumSq_tree_err (x : Nat → BitVec 32) (K : Nat) (hx : ∀ j, j < 2 ^ K → f32Fin (x j))
    (hsq : ∀ j, j < 2 ^ K → f32Val (x j) ^ 2 ≤ omega32)
    (hRange : (1 + u32) ^ K * ((1 + u32) * sumSq x K + 2 ^ K * eta32) +
      2 ^ K * (1 + u32) ^ K * eta32 ≤ omega32)
    (c : Nat) (hc : c < 2 ^ K) :
    Approx (butterflyTree .sum (fun j => f32Mul (x j) (x j)) K c) (sumSq x K) (ssErr K (sumSq x K)) := by
  have hq : ∀ j, j < 2 ^ K → RoundsTo (f32Mul (x j) (x j)) (f32Val (x j) ^ 2) := by
    intro j hj
    have := f32Mul_roundsTo (x j) (x j) (hx j hj) (hx j hj)
      (by rw [← sq, abs_of_nonneg (sq_nonneg _)]; exact hsq j hj)
    rwa [← sq] at this
  have habs : ∑ j ∈ Finset.range (2 ^ K), |f32Val (f32Mul (x j) (x j))| ≤
      (1 + u32) * sumSq x K + 2 ^ K * eta32 := by
    have : ∀ j ∈ Finset.range (2 ^ K), |f32Val (f32Mul (x j) (x j))| ≤
        (1 + u32) * f32Val (x j) ^ 2 + eta32 := by
      intro j hj
      have := (hq j (Finset.mem_range.1 hj)).abs_le
      rwa [abs_of_nonneg (sq_nonneg (f32Val (x j)))] at this
    refine le_trans (Finset.sum_le_sum this) (le_of_eq ?_)
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_range, sumSq]
    simp
  have hR' : (1 + u32) ^ K * (∑ j ∈ Finset.range (2 ^ K), |f32Val (f32Mul (x j) (x j))|) +
      2 ^ K * (1 + u32) ^ K * eta32 ≤ omega32 := by
    have : (1 + u32) ^ K * (∑ j ∈ Finset.range (2 ^ K), |f32Val (f32Mul (x j) (x j))|) ≤
        (1 + u32) ^ K * ((1 + u32) * sumSq x K + 2 ^ K * eta32) :=
      mul_le_mul_of_nonneg_left habs (by have := u32_pos; positivity)
    linarith
  obtain ⟨hf, he⟩ := butterflyTree_err_leaves (fun j => f32Mul (x j) (x j))
    (fun j => f32Val (x j) ^ 2) (fun j => u32 * f32Val (x j) ^ 2 + eta32) K
    (fun j hj => (hq j hj).fin)
    (fun j hj => by have := (hq j hj).err; rwa [abs_of_nonneg (sq_nonneg (f32Val (x j)))] at this) hR' c hc
  refine ⟨hf, le_trans he ?_⟩
  unfold ssErr
  have e : ∑ j ∈ Finset.range (2 ^ K), (u32 * f32Val (x j) ^ 2 + eta32) = u32 * sumSq x K + 2 ^ K * eta32 := by
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_range, sumSq]; simp
  rw [e]
  have := treeErrBound_mono (K := K) habs
  linarith

/-- **Reciprocal of the RMS denominator.** For finite inputs, `eps ≥ 0`, and a denominator
`D = Σ x_j² + eps` that stays (with its error) inside the `v_rcp_f32` accuracy domain, the
computed `rcp(ss + eps)` approximates `1/D` within `rcpErr`. -/
theorem rmsRcp_err [hw : HwFp] {εr : ℝ} (hR : RcpAcc hw εr) (x : Nat → BitVec 32) (K : Nat)
    (eps : BitVec 32) (hx : ∀ j, j < 2 ^ K → f32Fin (x j))
    (hsq : ∀ j, j < 2 ^ K → f32Val (x j) ^ 2 ≤ omega32)
    (hRange : (1 + u32) ^ K * ((1 + u32) * sumSq x K + 2 ^ K * eta32) +
      2 ^ K * (1 + u32) ^ K * eta32 ≤ omega32)
    (heps : f32Fin eps) (heps0 : 0 ≤ f32Val eps)
    (hDr : sumSq x K + f32Val eps + ssErr K (sumSq x K) ≤ omega32)
    (hLo : minNormal32 ≤ sumSq x K + f32Val eps - denErr K (sumSq x K) (sumSq x K + f32Val eps))
    (hHi : sumSq x K + f32Val eps + denErr K (sumSq x K) (sumSq x K + f32Val eps) ≤ 2 ^ 126)
    (c : Nat) (hc : c < 2 ^ K) :
    Approx (hw.rcp (f32Add (butterflyTree .sum (fun j => f32Mul (x j) (x j)) K c) eps))
      (sumSq x K + f32Val eps)⁻¹ (rcpErr εr K (sumSq x K) (sumSq x K + f32Val eps)) := by
  set S := sumSq x K with hS
  set D := S + f32Val eps with hD
  have hS0 : 0 ≤ S := sumSq_nonneg x K
  have hss := sumSq_tree_err x K hx hsq hRange c hc
  set ss := butterflyTree .sum (fun j => f32Mul (x j) (x j)) K c
  have hE0 := ssErr_nonneg K hS0
  have hu := u32_pos
  have heta := eta32_pos
  -- the denominator
  have hden : Approx (f32Add ss eps) D (denErr K S D) := by
    have hr : |f32Val ss + f32Val eps| ≤ omega32 := by
      have : |f32Val ss + f32Val eps| ≤ |D| + |f32Val ss - S| := by
        have := abs_sub_abs_le_abs_sub (f32Val ss + f32Val eps) D
        have e : f32Val ss + f32Val eps - D = f32Val ss - S := by rw [hD]; ring
        rw [e] at this; linarith
      rw [abs_of_nonneg (by linarith : 0 ≤ D)] at this
      linarith [hss.2]
    have h := f32Add_roundsTo ss eps hss.1 heps hr
    refine ⟨h.fin, ?_⟩
    have := h.err_trans (Y := D) (F := ssErr K S) (by
      have e : f32Val ss + f32Val eps - D = f32Val ss - S := by rw [hD]; ring
      rw [e]; exact hss.2)
    unfold denErr
    rwa [abs_of_nonneg (by linarith : 0 ≤ D)] at this
  set d := f32Add ss eps
  set Ed := denErr K S D
  have hmn : (0 : ℝ) < minNormal32 := by unfold minNormal32; positivity
  have hDEd : 0 < D - Ed := lt_of_lt_of_le hmn hLo
  have hd_lo : D - Ed ≤ f32Val d := by have := hden.2; rw [abs_le] at this; linarith
  have hd_hi : f32Val d ≤ D + Ed := by have := hden.2; rw [abs_le] at this; linarith
  have hd0 : 0 < f32Val d := lt_of_lt_of_le hDEd hd_lo
  have hD0 : 0 < D := by
    have : 0 ≤ Ed := by unfold Ed denErr; positivity
    linarith
  obtain ⟨hrf, hre⟩ := hR.acc d hden.1 (by rw [abs_of_pos hd0]; linarith)
    (by rw [abs_of_pos hd0]; linarith)
  refine ⟨hrf, ?_⟩
  rw [abs_inv, abs_of_pos hd0] at hre
  have h1 : |f32Val (hw.rcp d) - D⁻¹| ≤ |f32Val (hw.rcp d) - (f32Val d)⁻¹| + |(f32Val d)⁻¹ - D⁻¹| :=
    abs_sub_le _ _ _
  have h2 : εr * (f32Val d)⁻¹ ≤ εr / (D - Ed) := by
    rw [div_eq_mul_inv]
    exact mul_le_mul_of_nonneg_left (inv_anti₀ hDEd hd_lo) hR.eps_nonneg
  have h3 : |(f32Val d)⁻¹ - D⁻¹| ≤ Ed / ((D - Ed) * D) := by
    rw [inv_sub_inv hd0.ne' hD0.ne', abs_div, abs_of_pos (mul_pos hd0 hD0)]
    have hnum : |D - f32Val d| ≤ Ed := by rw [abs_sub_comm]; exact hden.2
    apply div_le_div₀ (by unfold Ed denErr; positivity) hnum (mul_pos hDEd hD0)
    exact mul_le_mul_of_nonneg_right hd_lo hD0.le
  unfold rcpErr
  linarith

/-- **RMS-norm output, kernel form without weight** (`rms_var_norm_64_wg2` with `K = 6`,
`l2_energy_norm_256_wg8` with `K = 8`): `out_c ≈ x_c / (Σ x_j² + eps_c)`. -/
theorem rmsNorm_err [hw : HwFp] {εr : ℝ} (hR : RcpAcc hw εr) (x : Nat → BitVec 32) (K : Nat)
    (eps : BitVec 32) (hx : ∀ j, j < 2 ^ K → f32Fin (x j))
    (hsq : ∀ j, j < 2 ^ K → f32Val (x j) ^ 2 ≤ omega32)
    (hRange : (1 + u32) ^ K * ((1 + u32) * sumSq x K + 2 ^ K * eta32) +
      2 ^ K * (1 + u32) ^ K * eta32 ≤ omega32)
    (heps : f32Fin eps) (heps0 : 0 ≤ f32Val eps)
    (hDr : sumSq x K + f32Val eps + ssErr K (sumSq x K) ≤ omega32)
    (hLo : minNormal32 ≤ sumSq x K + f32Val eps - denErr K (sumSq x K) (sumSq x K + f32Val eps))
    (hHi : sumSq x K + f32Val eps + denErr K (sumSq x K) (sumSq x K + f32Val eps) ≤ 2 ^ 126)
    (c : Nat) (hc : c < 2 ^ K)
    (hMul : |f32Val (x c)| * ((sumSq x K + f32Val eps)⁻¹ +
      rcpErr εr K (sumSq x K) (sumSq x K + f32Val eps)) ≤ omega32) :
    let E := rcpErr εr K (sumSq x K) (sumSq x K + f32Val eps)
    let y := f32Val (x c) / (sumSq x K + f32Val eps)
    Approx (f32Mul (x c) (hw.rcp (f32Add (butterflyTree .sum (fun j => f32Mul (x j) (x j)) K c) eps)))
      y (|f32Val (x c)| * E + u32 * (|y| + |f32Val (x c)| * E) + eta32) := by
  intro E y
  have hr := rmsRcp_err hR x K eps hx hsq hRange heps heps0 hDr hLo hHi c hc
  have hD0 : 0 < sumSq x K + f32Val eps := by
    have hmn : (0 : ℝ) < minNormal32 := by unfold minNormal32; positivity
    have : 0 ≤ denErr K (sumSq x K) (sumSq x K + f32Val eps) := by
      unfold denErr; have := ssErr_nonneg K (sumSq_nonneg x K); have := u32_pos
      have := eta32_pos; have := sumSq_nonneg x K; positivity
    linarith
  have h := approx_mul (Approx.self (hx c hc)) hr le_rfl (by
    rw [add_zero, abs_of_pos (inv_pos.2 hD0)]; exact hMul)
  have hy : f32Val (x c) * (sumSq x K + f32Val eps)⁻¹ = y := by
    show _ = f32Val (x c) / _; rw [div_eq_mul_inv]
  rw [hy] at h
  refine h.mono (le_of_eq ?_)
  simp only [E, mul_zero, add_zero, zero_mul]

/-- **RMS-norm output, kernel form with weight** (`rms_var_norm_128_wg4`, `K = 7`):
`out_c ≈ x_c · wt_c / (Σ x_j² + eps_c)`. -/
theorem rmsNormWt_err [hw : HwFp] {εr : ℝ} (hR : RcpAcc hw εr) (x : Nat → BitVec 32) (K : Nat)
    (eps wt : BitVec 32) (hx : ∀ j, j < 2 ^ K → f32Fin (x j))
    (hsq : ∀ j, j < 2 ^ K → f32Val (x j) ^ 2 ≤ omega32)
    (hRange : (1 + u32) ^ K * ((1 + u32) * sumSq x K + 2 ^ K * eta32) +
      2 ^ K * (1 + u32) ^ K * eta32 ≤ omega32)
    (heps : f32Fin eps) (heps0 : 0 ≤ f32Val eps) (hwt : f32Fin wt)
    (hDr : sumSq x K + f32Val eps + ssErr K (sumSq x K) ≤ omega32)
    (hLo : minNormal32 ≤ sumSq x K + f32Val eps - denErr K (sumSq x K) (sumSq x K + f32Val eps))
    (hHi : sumSq x K + f32Val eps + denErr K (sumSq x K) (sumSq x K + f32Val eps) ≤ 2 ^ 126)
    (c : Nat) (hc : c < 2 ^ K)
    (hMul : |f32Val (x c)| * ((sumSq x K + f32Val eps)⁻¹ +
      rcpErr εr K (sumSq x K) (sumSq x K + f32Val eps)) ≤ omega32)
    (hMul2 : (|f32Val (x c) / (sumSq x K + f32Val eps)| +
      (|f32Val (x c)| * rcpErr εr K (sumSq x K) (sumSq x K + f32Val eps) +
        u32 * (|f32Val (x c) / (sumSq x K + f32Val eps)| +
          |f32Val (x c)| * rcpErr εr K (sumSq x K) (sumSq x K + f32Val eps)) + eta32)) *
        |f32Val wt| ≤ omega32) :
    let E := rcpErr εr K (sumSq x K) (sumSq x K + f32Val eps)
    let y := f32Val (x c) / (sumSq x K + f32Val eps)
    let Em := |f32Val (x c)| * E + u32 * (|y| + |f32Val (x c)| * E) + eta32
    Approx (f32Mul (f32Mul (x c) (hw.rcp (f32Add (butterflyTree .sum (fun j => f32Mul (x j) (x j)) K c) eps))) wt)
      (y * f32Val wt) (|f32Val wt| * Em + u32 * (|y * f32Val wt| + |f32Val wt| * Em) + eta32) := by
  intro E y Em
  have hm := rmsNorm_err hR x K eps hx hsq hRange heps heps0 hDr hLo hHi c hc hMul
  exact epilogue_scale hm hwt hMul2

end OpLean.Numerics
