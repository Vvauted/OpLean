/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Tactic.Ring

/-!
# Exact Real (`ℝ`) Numerical Stability & Algebraic Operator Laws (`OpLean.Kernels.NumericalLaws`)

Pure mathematical theorems over exact reals (`ℝ`) for operator algorithm transformations
proved without `sorry` and checked directly by Lean 4's kernel:
1. Causal Online Associative LogCumSumExp (`onlineLseCombine_assoc`, `onlineLseCombine_invariant`,
   `onlineLse_eval_eq_exact`, `onlineLse_causal_shift_nonpos`);
2. Sign-Preserving Reverse Suffix Scan (`reverseSuffixSum_nonneg`, `reverseSuffixSum_step`);
3. Shift-Invariant Centered Two-Pass Variance (`centeredVar_nonneg`, `centeredVar_shift_invariant`,
   `centeredVar_const_zero`);
4. Tile-Split Dot Linearity (`gnBwdDot_split`).
-/

@[expose] public section

namespace OpLean.Kernels

/-- Shifted `(max, scaled_exp_sum)` monoid state for online causal `logcumsumexp`. -/
structure OnlineLseState where
  m : ℝ
  s : ℝ

/-- Associative monoid combiner `(m_a, s_a) ⊕ (m_b, s_b)`. -/
noncomputable def onlineLseCombine (a b : OnlineLseState) : OnlineLseState :=
  let m' := max a.m b.m
  ⟨m', a.s * Real.exp (a.m - m') + b.s * Real.exp (b.m - m')⟩

/-- Singleton element embedding `(x, exp(x - x) = 1)`. -/
noncomputable def onlineLseSingle (x : ℝ) : OnlineLseState :=
  ⟨x, 1⟩

/-- Associativity of the shifted online LogCumSumExp monoid combiner. -/
theorem onlineLseCombine_assoc (a b c : OnlineLseState) :
    onlineLseCombine (onlineLseCombine a b) c = onlineLseCombine a (onlineLseCombine b c) := by
  unfold onlineLseCombine
  dsimp only
  have hm : max (max a.m b.m) c.m = max a.m (max b.m c.m) := max_assoc a.m b.m c.m
  refine congrArg₂ OnlineLseState.mk hm ?_
  have he1 : a.m - max a.m b.m + (max a.m b.m - max (max a.m b.m) c.m) =
      a.m - max a.m (max b.m c.m) := by rw [hm]; ring
  have he2 : b.m - max a.m b.m + (max a.m b.m - max (max a.m b.m) c.m) =
      b.m - max a.m (max b.m c.m) := by rw [hm]; ring
  have he3 : b.m - max b.m c.m + (max b.m c.m - max a.m (max b.m c.m)) =
      b.m - max a.m (max b.m c.m) := by ring
  have he4 : c.m - max b.m c.m + (max b.m c.m - max a.m (max b.m c.m)) =
      c.m - max a.m (max b.m c.m) := by ring
  rw [add_mul, mul_assoc, ← Real.exp_add, he1, mul_assoc, ← Real.exp_add, he2,
      add_mul, mul_assoc, ← Real.exp_add, he3, mul_assoc, ← Real.exp_add, he4, hm]
  ring

private lemma onlineLse_rescale_sum {n : ℕ} (S : Finset (Fin n)) (x : Fin n → ℝ) (m₁ m₂ : ℝ) :
    (∑ i ∈ S, Real.exp (x i - m₁)) * Real.exp (m₁ - m₂) =
      ∑ i ∈ S, Real.exp (x i - m₂) := by
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Real.exp_add, sub_add_sub_cancel]

/-- Prefix merge invariant for disjoint index sets `S₁ ∪ S₂`. -/
theorem onlineLseCombine_invariant {n : ℕ} (S₁ S₂ : Finset (Fin n)) (hdisj : Disjoint S₁ S₂)
    (x : Fin n → ℝ) (a b : OnlineLseState)
    (ha : a.s = ∑ i ∈ S₁, Real.exp (x i - a.m))
    (hb : b.s = ∑ i ∈ S₂, Real.exp (x i - b.m)) :
    let ab := onlineLseCombine a b
    ab.s = ∑ i ∈ S₁ ∪ S₂, Real.exp (x i - ab.m) := by
  dsimp only [onlineLseCombine]
  rw [ha, hb, onlineLse_rescale_sum, onlineLse_rescale_sum, ← Finset.sum_union hdisj]

/-- Exact decoding over any non-empty causal prefix `S`: `st.m + log(st.s) = log(∑ i ∈ S, exp(x_i))`. -/
theorem onlineLse_eval_eq_exact {n : ℕ} (S : Finset (Fin n)) (hne : S.Nonempty)
    (x : Fin n → ℝ) (st : OnlineLseState)
    (hs : st.s = ∑ i ∈ S, Real.exp (x i - st.m)) :
    st.m + Real.log st.s = Real.log (∑ i ∈ S, Real.exp (x i)) := by
  have hsum_pos : 0 < ∑ i ∈ S, Real.exp (x i) :=
    Finset.sum_pos (fun i _ => Real.exp_pos (x i)) hne
  have hfac : st.s = Real.exp (-st.m) * (∑ i ∈ S, Real.exp (x i)) := by
    rw [hs, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Real.exp_add, neg_add_eq_sub]
  rw [hfac, Real.log_mul (Real.exp_ne_zero _) (ne_of_gt hsum_pos), Real.log_exp]
  ring

/-- Causal shift boundedness (`x_i - mCausal ≤ 0`) preventing overflow and prefix underflow. -/
theorem onlineLse_causal_shift_nonpos {n : ℕ} (S : Finset (Fin n)) (hne : S.Nonempty)
    (x : Fin n → ℝ) (i : Fin n) (hi : i ∈ S) :
    let mCausal := S.sup' hne x
    x i - mCausal ≤ 0 ∧ 0 < Real.exp (x i - mCausal) ∧ Real.exp (x i - mCausal) ≤ 1 := by
  dsimp only
  have hle : x i ≤ S.sup' hne x := Finset.le_sup' x hi
  have hnonpos : x i - S.sup' hne x ≤ 0 := sub_nonpos.mpr hle
  exact ⟨hnonpos, Real.exp_pos _, Real.exp_le_one_iff.mpr hnonpos⟩

/-- Exact reverse suffix sum `(∑ j ≥ i, g_j)`. -/
def reverseSuffixSum {n : ℕ} (g : Fin n → ℝ) (i : Fin n) : ℝ :=
  ∑ j ∈ Finset.univ.filter (fun j : Fin n => i.val ≤ j.val), g j

/-- Non-negativity preservation for reverse suffix scan over non-negative terms. -/
theorem reverseSuffixSum_nonneg {n : ℕ} (g : Fin n → ℝ) (hg : ∀ j, 0 ≤ g j) (i : Fin n) :
    0 ≤ reverseSuffixSum g i :=
  Finset.sum_nonneg fun j _ => hg j

/-- Exact reverse scan recurrence step. -/
theorem reverseSuffixSum_step {n : ℕ} (g : Fin n → ℝ) (i : Fin n) (hnext : i.val + 1 < n) :
    reverseSuffixSum g i = g i + reverseSuffixSum g ⟨i.val + 1, hnext⟩ := by
  unfold reverseSuffixSum
  let sNext := Finset.univ.filter (fun j : Fin n => i.val + 1 ≤ j.val)
  have hEq : Finset.univ.filter (fun j : Fin n => i.val ≤ j.val) = insert i sNext := by
    ext j
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, sNext]
    constructor
    · intro hle
      rcases Nat.eq_or_lt_of_le hle with heq | hlt
      · left; exact Fin.ext heq.symm
      · right; omega
    · intro hmem
      rcases hmem with rfl | hge
      · exact le_rfl
      · omega
  have hnotmem : i ∉ sNext := by
    simp [sNext]
  rw [hEq, Finset.sum_insert hnotmem]

/-- Sample mean `E[X]`. -/
noncomputable def meanVal {n : ℕ} (x : Fin n → ℝ) : ℝ :=
  (∑ i : Fin n, x i) / (n : ℝ)

/-- Centered two-pass variance `(1/n) * ∑ (x_i - mean(x))^2`. -/
noncomputable def centeredVar {n : ℕ} (x : Fin n → ℝ) : ℝ :=
  (∑ i : Fin n, (x i - meanVal x) ^ 2) / (n : ℝ)

/-- Non-negativity of centered variance over exact reals. -/
theorem centeredVar_nonneg {n : ℕ} (x : Fin n → ℝ) : 0 ≤ centeredVar x :=
  div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg n)

private lemma meanVal_shift {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) (c : ℝ) :
    meanVal (fun i => x i + c) = meanVal x + c := by
  unfold meanVal
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  field_simp

/-- Exact shift invariance `centeredVar (x + c) = centeredVar x`. -/
theorem centeredVar_shift_invariant {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) (c : ℝ) :
    centeredVar (fun i => x i + c) = centeredVar x := by
  unfold centeredVar
  rw [meanVal_shift hn x c]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  ring

/-- Constant tensor zero variance. -/
theorem centeredVar_const_zero {n : ℕ} (hn : 0 < n) (c : ℝ) :
    centeredVar (fun _ : Fin n => c) = 0 := by
  have hzero : centeredVar (fun _ : Fin n => (0 : ℝ)) = 0 := by
    unfold centeredVar meanVal
    simp
  have hshift := centeredVar_shift_invariant hn (fun _ : Fin n => (0 : ℝ)) c
  simpa [zero_add, hzero] using hshift

/-- Inner product `∑ w_i * dy_i * x_hat_i` accumulated in GroupNorm backward. -/
def gnBwdDot {n : ℕ} (w dy xhat : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, w i * dy i * xhat i

/-- Tile-split linearity over disjoint index sets `S₁ ∪ S₂`. -/
theorem gnBwdDot_split {n : ℕ} (S₁ S₂ : Finset (Fin n)) (hdisj : Disjoint S₁ S₂)
    (w dy xhat : Fin n → ℝ) :
    (∑ i ∈ S₁ ∪ S₂, w i * dy i * xhat i) =
      (∑ i ∈ S₁, w i * dy i * xhat i) + (∑ i ∈ S₂, w i * dy i * xhat i) :=
  Finset.sum_union hdisj

end OpLean.Kernels
