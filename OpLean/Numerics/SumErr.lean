/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Numerics.F32OpsErr
public import OpLean.High.Refinement

/-!
# Forward error of the XOR-butterfly tree sum (`OpLean.Numerics.SumErr`)

`butterflyTree .sum f k t` (the cross-lane reduction of the catalogue's norm / softmax kernels)
combines partial sums with `f32Fma partner 1 cur` (one rounding per node). Its exact real twin at
lane `t` is `xsum v k t = Σ_{j<2^k} v (t ⊕ j)`, which equals `Σ_{j<2^k} v j` for every lane
`t < 2^k` (`xsum_eq_sum`). `butterflyTree_err`:

  `|val(tree) - Σ_{j<2^k} val(f j)| ≤ ((1+u)^k - 1) Σ |val(f j)| + (2^k - 1)(1+u)^k η`

for finite leaves and a range hypothesis.
-/

@[expose] public section

namespace OpLean.Numerics

open OpLean.Lang OpLean.High

set_option maxRecDepth 100000

theorem two_pow_add_eq_xor {j k : Nat} (hj : j < 2 ^ k) : 2 ^ k + j = 2 ^ k ^^^ j := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [show 2 ^ k + j = 2 ^ k * 1 + j by ring, Nat.testBit_two_pow_mul_add _ hj, Nat.testBit_xor,
    Nat.testBit_two_pow]
  by_cases hi : i < k
  · simp [hi, show k ≠ i by omega]
  · simp only [hi, ite_false]
    have hji : j.testBit i = false :=
      Nat.testBit_lt_two_pow (lt_of_lt_of_le hj (Nat.pow_le_pow_right (by norm_num) (by omega)))
    rw [hji]
    by_cases hik : i = k
    · subst hik; simp
    · rw [Nat.testBit_lt_two_pow (Nat.one_lt_two_pow (by omega))]; simp; omega

/-- Real twin of the butterfly tree at lane `t`: `Σ_{j<2^k} g (t ⊕ j)`. -/
noncomputable def xsum (g : Nat → ℝ) (k t : Nat) : ℝ := ∑ j ∈ Finset.range (2 ^ k), g (t ^^^ j)

theorem xsum_zero (g : Nat → ℝ) (t : Nat) : xsum g 0 t = g t := by simp [xsum]

theorem xsum_succ (g : Nat → ℝ) (k t : Nat) :
    xsum g (k + 1) t = xsum g k (t ^^^ 2 ^ k) + xsum g k t := by
  unfold xsum
  rw [show 2 ^ (k + 1) = 2 ^ k + 2 ^ k by ring, Finset.sum_range_add, add_comm]
  congr 1
  apply Finset.sum_congr rfl
  intro j hj
  rw [Finset.mem_range] at hj
  rw [two_pow_add_eq_xor hj, Nat.xor_assoc]

theorem xsum_eq_sum (g : Nat → ℝ) (k t : Nat) (ht : t < 2 ^ k) :
    xsum g k t = ∑ j ∈ Finset.range (2 ^ k), g j := by
  unfold xsum
  apply Finset.sum_nbij' (fun j => t ^^^ j) (fun j => t ^^^ j)
  · intro j hj; simp at hj ⊢; exact Nat.xor_lt_two_pow ht hj
  · intro j hj; simp at hj ⊢; exact Nat.xor_lt_two_pow ht hj
  · intro j _; rw [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
  · intro j _; rw [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
  · intro j _; rfl

theorem xsum_le_total (g : Nat → ℝ) (hg : ∀ j, 0 ≤ g j) {k K t : Nat} (hk : k ≤ K)
    (ht : t < 2 ^ K) : xsum g k t ≤ ∑ j ∈ Finset.range (2 ^ K), g j := by
  unfold xsum
  have hinj : Set.InjOn (fun j => t ^^^ j) (Finset.range (2 ^ k) : Set Nat) := by
    intro a _ b _ h
    have h' : t ^^^ (t ^^^ a) = t ^^^ (t ^^^ b) := by simp only at h; rw [h]
    rwa [← Nat.xor_assoc, ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor, Nat.zero_xor] at h'
  have e : ∑ j ∈ Finset.range (2 ^ k), g (t ^^^ j) =
      ∑ x ∈ (Finset.range (2 ^ k)).image (fun j => t ^^^ j), g x :=
    (Finset.sum_image (fun a ha b hb h => hinj ha hb h)).symm
  rw [e]
  apply Finset.sum_le_sum_of_subset_of_nonneg
  · intro x hx
    simp only [Finset.mem_image, Finset.mem_range] at hx ⊢
    obtain ⟨j, hj, rfl⟩ := hx
    exact Nat.xor_lt_two_pow ht (lt_of_lt_of_le hj (Nat.pow_le_pow_right (by norm_num) hk))
  · intro _ _ _; exact hg _

theorem xsum_nonneg (g : Nat → ℝ) (hg : ∀ j, 0 ≤ g j) (k t : Nat) : 0 ≤ xsum g k t :=
  Finset.sum_nonneg (fun _ _ => hg _)

theorem abs_xsum_le (g : Nat → ℝ) (k t : Nat) : |xsum g k t| ≤ xsum (fun j => |g j|) k t :=
  Finset.abs_sum_le_sum_abs _ _

theorem butterflyStepVal_sum (p c : BitVec 32) :
    butterflyStepVal .sum p c = f32Fma p (natToF32Bits 1) c := rfl

/-- Error bound of the butterfly tree after `k` levels. -/
noncomputable def treeErrBound (k : Nat) (S : ℝ) : ℝ :=
  ((1 + u32) ^ k - 1) * S + (2 ^ k - 1) * (1 + u32) ^ k * eta32

/-- **Forward error of the butterfly tree sum.** -/
theorem butterflyTree_err (f : Nat → BitVec 32) (K : Nat)
    (hfin : ∀ j, j < 2 ^ K → f32Fin (f j))
    (hRange : (1 + u32) ^ K * (∑ j ∈ Finset.range (2 ^ K), |f32Val (f j)|) +
      2 ^ K * (1 + u32) ^ K * eta32 ≤ omega32)
    (t : Nat) (ht : t < 2 ^ K) :
    f32Fin (butterflyTree .sum f K t) ∧
      |f32Val (butterflyTree .sum f K t) - ∑ j ∈ Finset.range (2 ^ K), f32Val (f j)| ≤
        treeErrBound K (∑ j ∈ Finset.range (2 ^ K), |f32Val (f j)|) := by
  set v : Nat → ℝ := fun j => f32Val (f j) with hv
  set av : Nat → ℝ := fun j => |f32Val (f j)| with hav
  have hav0 : ∀ j, 0 ≤ av j := fun j => abs_nonneg _
  have hu := u32_pos
  have heta := eta32_pos
  have h1u : (1 : ℝ) ≤ 1 + u32 := by linarith
  set AK := ∑ j ∈ Finset.range (2 ^ K), av j with hAK
  have hAK0 : 0 ≤ AK := Finset.sum_nonneg (fun _ _ => hav0 _)
  suffices H : ∀ k, k ≤ K → ∀ t, t < 2 ^ K → f32Fin (butterflyTree .sum f k t) ∧
      |f32Val (butterflyTree .sum f k t) - xsum v k t| ≤ treeErrBound k (xsum av k t) by
    obtain ⟨h1, h2⟩ := H K le_rfl t ht
    rw [xsum_eq_sum _ _ _ ht, xsum_eq_sum _ _ _ ht] at h2
    exact ⟨h1, h2⟩
  intro k
  induction k with
  | zero =>
    intro _ t ht
    refine ⟨hfin t ht, ?_⟩
    simp [butterflyTree, xsum_zero, treeErrBound, hv]
  | succ k ih =>
    intro hk t ht
    have ht' : t ^^^ 2 ^ k < 2 ^ K :=
      Nat.xor_lt_two_pow ht (Nat.pow_lt_pow_right (by norm_num) (by omega))
    obtain ⟨hf1, he1⟩ := ih (by omega) _ ht'
    obtain ⟨hf2, he2⟩ := ih (by omega) _ ht
    simp only [butterflyTree, butterflyStepVal_sum]
    set p := butterflyTree .sum f k (t ^^^ 2 ^ k)
    set c := butterflyTree .sum f k t
    set A1 := xsum av k (t ^^^ 2 ^ k)
    set A2 := xsum av k t
    have hA1 : 0 ≤ A1 := xsum_nonneg _ hav0 _ _
    have hA2 : 0 ≤ A2 := xsum_nonneg _ hav0 _ _
    have hsplit : xsum av (k + 1) t = A1 + A2 := xsum_succ _ _ _
    have hle : A1 + A2 ≤ AK := by rw [← hsplit]; exact xsum_le_total _ hav0 hk ht
    have hX1 : |xsum v k (t ^^^ 2 ^ k)| ≤ A1 := abs_xsum_le _ _ _
    have hX2 : |xsum v k t| ≤ A2 := abs_xsum_le _ _ _
    have hpk : (1 : ℝ) ≤ (1 + u32) ^ k := one_le_pow₀ h1u
    have hpK : (1 + u32) ^ (k + 1) ≤ (1 + u32) ^ K := pow_le_pow_right₀ h1u hk
    have h2k : (1 : ℝ) ≤ 2 ^ k := one_le_pow₀ (by norm_num)
    have h2K : (2 : ℝ) ^ (k + 1) ≤ 2 ^ K := pow_le_pow_right₀ (by norm_num) hk
    unfold treeErrBound at he1 he2 ⊢
    -- magnitudes of the children
    have hp : |f32Val p| ≤ (1 + u32) ^ k * A1 + (2 ^ k - 1) * (1 + u32) ^ k * eta32 := by
      have := abs_sub_abs_le_abs_sub (f32Val p) (xsum v k (t ^^^ 2 ^ k)); nlinarith
    have hc : |f32Val c| ≤ (1 + u32) ^ k * A2 + (2 ^ k - 1) * (1 + u32) ^ k * eta32 := by
      have := abs_sub_abs_le_abs_sub (f32Val c) (xsum v k t); nlinarith
    have hpc : |f32Val p + f32Val c| ≤
        (1 + u32) ^ k * (A1 + A2) + 2 * (2 ^ k - 1) * (1 + u32) ^ k * eta32 := by
      have := abs_add_le (f32Val p) (f32Val c); nlinarith
    have hrange : |f32Val p * f32Val (natToF32Bits 1) + f32Val c| ≤ omega32 := by
      rw [f32Val_natToF32Bits_one, mul_one]
      refine le_trans hpc (le_trans ?_ hRange)
      have hpow : (1 + u32) ^ k ≤ (1 + u32) ^ K := le_trans (pow_le_pow_right₀ h1u (Nat.le_succ k)) hpK
      have e1 : (1 + u32) ^ k * (A1 + A2) ≤ (1 + u32) ^ K * AK :=
        mul_le_mul hpow hle (by positivity) (by positivity)
      have e2 : 2 * (2 ^ k - 1) * (1 + u32) ^ k * eta32 ≤ 2 ^ K * (1 + u32) ^ K * eta32 := by
        apply mul_le_mul_of_nonneg_right _ heta.le
        apply mul_le_mul _ hpow (by positivity) (by positivity)
        rw [pow_succ] at h2K; linarith
      linarith
    have hR := f32Fma_roundsTo p (natToF32Bits 1) c hf1 f32Fin_natToF32Bits_one hf2 hrange
    rw [f32Val_natToF32Bits_one, mul_one] at hR
    refine ⟨hR.fin, ?_⟩
    rw [hsplit, xsum_succ]
    have hRe := hR.err
    have htri : |f32Val (f32Fma p (natToF32Bits 1) c) - (xsum v k (t ^^^ 2 ^ k) + xsum v k t)| ≤
        |f32Val (f32Fma p (natToF32Bits 1) c) - (f32Val p + f32Val c)| +
        |f32Val p - xsum v k (t ^^^ 2 ^ k)| + |f32Val c - xsum v k t| := by
      have h1 := abs_sub_le (f32Val (f32Fma p (natToF32Bits 1) c)) (f32Val p + f32Val c)
        (xsum v k (t ^^^ 2 ^ k) + xsum v k t)
      have h2 : |f32Val p + f32Val c - (xsum v k (t ^^^ 2 ^ k) + xsum v k t)| ≤
          |f32Val p - xsum v k (t ^^^ 2 ^ k)| + |f32Val c - xsum v k t| := by
        have := abs_add_le (f32Val p - xsum v k (t ^^^ 2 ^ k)) (f32Val c - xsum v k t)
        have e : f32Val p - xsum v k (t ^^^ 2 ^ k) + (f32Val c - xsum v k t) =
          f32Val p + f32Val c - (xsum v k (t ^^^ 2 ^ k) + xsum v k t) := by ring
        rw [e] at this; exact this
      linarith
    have hpow_succ : (1 + u32) ^ (k + 1) = (1 + u32) ^ k * (1 + u32) := pow_succ _ _
    have h2succ : (2 : ℝ) ^ (k + 1) = 2 ^ k * 2 := pow_succ _ _
    rw [hpow_succ, h2succ]
    have hu_pc : u32 * |f32Val p + f32Val c| ≤
        u32 * ((1 + u32) ^ k * (A1 + A2) + 2 * (2 ^ k - 1) * (1 + u32) ^ k * eta32) :=
      mul_le_mul_of_nonneg_left hpc hu.le
    have hlast : 0 ≤ ((1 + u32) ^ k * (1 + u32) - 1) * eta32 := mul_nonneg (by nlinarith) heta.le
    nlinarith

/-- Combine the tree error with leaf errors: if the computed leaves `q j` approximate exact
`Q j` within `F j`, the tree is within `treeErrBound + Σ F` of `Σ Q`. -/
theorem butterflyTree_err_leaves (q : Nat → BitVec 32) (Q F : Nat → ℝ) (K : Nat)
    (hfin : ∀ j, j < 2 ^ K → f32Fin (q j))
    (hleaf : ∀ j, j < 2 ^ K → |f32Val (q j) - Q j| ≤ F j)
    (hRange : (1 + u32) ^ K * (∑ j ∈ Finset.range (2 ^ K), |f32Val (q j)|) +
      2 ^ K * (1 + u32) ^ K * eta32 ≤ omega32)
    (t : Nat) (ht : t < 2 ^ K) :
    f32Fin (butterflyTree .sum q K t) ∧
      |f32Val (butterflyTree .sum q K t) - ∑ j ∈ Finset.range (2 ^ K), Q j| ≤
        treeErrBound K (∑ j ∈ Finset.range (2 ^ K), |f32Val (q j)|) +
          ∑ j ∈ Finset.range (2 ^ K), F j := by
  obtain ⟨h1, h2⟩ := butterflyTree_err q K hfin hRange t ht
  refine ⟨h1, ?_⟩
  have h3 : |∑ j ∈ Finset.range (2 ^ K), f32Val (q j) - ∑ j ∈ Finset.range (2 ^ K), Q j| ≤
      ∑ j ∈ Finset.range (2 ^ K), F j := by
    rw [← Finset.sum_sub_distrib]
    refine le_trans (Finset.abs_sum_le_sum_abs _ _) (Finset.sum_le_sum fun j hj => ?_)
    exact hleaf j (Finset.mem_range.1 hj)
  have := abs_sub_le (f32Val (butterflyTree .sum q K t)) (∑ j ∈ Finset.range (2 ^ K), f32Val (q j))
    (∑ j ∈ Finset.range (2 ^ K), Q j)
  linarith

end OpLean.Numerics
