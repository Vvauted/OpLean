/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Numerics.NormErr

/-!
# Forward error of the catalogue softmax dataflow (`OpLean.Numerics.SoftmaxErr`)

The `exp_sum_norm_{32,64_wg2,128_wg4}` kernels compute, for lane `i` of a row of `2^K` elements,

  `out_i = f32Mul e_i (rcp (butterflyTree .sum e K i))`,  `e_j = exp2 (f32Sub X_j Y_j)`,

whose real reference is the shifted base-2 softmax `p_i = 2^(X_i - Y_i) / Σ_j 2^(X_j - Y_j)`
(`Y` is a host-supplied shift, e.g. the row maximum). Under `Exp2Acc hw εe ηe` and
`RcpAcc hw εr`:

* `expLeaf_err`: `exp2 (X ⊖ Y)` approximates `2^(X - Y)` within `λ · 2^(X-Y) + ηe` where
  `λ = 2τ + εe (1 + 2τ)` and `τ = u32·A + eta32` bounds the rounding of the subtraction for
  `|X - Y| ≤ A` (the relative error of a softmax term grows with the logit range `A`, through the
  subtraction's rounding);
* `treeSumRcp_err`: reciprocal of a butterfly-tree sum of approximated non-negative leaves;
* `softmax_err`: the output lane approximates `p_i`.
-/

@[expose] public section

namespace OpLean.Numerics

open OpLean.Lang OpLean.High

set_option maxRecDepth 100000

/-- `|2^s - 1| ≤ 2|s|` for `|s| ≤ 1`. -/
theorem abs_two_rpow_sub_one_le {s : ℝ} (hs : |s| ≤ 1) : |(2 : ℝ) ^ s - 1| ≤ 2 * |s| := by
  rw [Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 2)]
  have hl0 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hl1 : Real.log 2 < 1 := by
    have := Real.log_lt_sub_one_of_pos (by norm_num : (0 : ℝ) < 2) (by norm_num); linarith
  have hx : |Real.log 2 * s| ≤ |s| := by
    rw [abs_mul, abs_of_pos hl0]; nlinarith [abs_nonneg s]
  have := Real.abs_exp_sub_one_le (le_trans hx hs)
  linarith

/-- Sensitivity of `2^x`: `|2^d - 2^a| ≤ 2 |d - a| · 2^a` when `|d - a| ≤ 1`. -/
theorem two_rpow_sens {a d : ℝ} (h : |d - a| ≤ 1) :
    |(2 : ℝ) ^ d - (2 : ℝ) ^ a| ≤ 2 * |d - a| * (2 : ℝ) ^ a := by
  have hpos : (0 : ℝ) < (2 : ℝ) ^ a := Real.rpow_pos_of_pos (by norm_num) _
  have e : (2 : ℝ) ^ d = (2 : ℝ) ^ a * (2 : ℝ) ^ (d - a) := by
    rw [← Real.rpow_add (by norm_num)]; ring_nf
  rw [e, show (2 : ℝ) ^ a * (2 : ℝ) ^ (d - a) - (2 : ℝ) ^ a = (2 : ℝ) ^ a * ((2 : ℝ) ^ (d - a) - 1) by ring,
    abs_mul, abs_of_pos hpos]
  have := abs_two_rpow_sub_one_le h
  nlinarith

/-- Leaf relative error of `exp2 (f32Sub X Y)`. -/
noncomputable def expLeafRel (εe A : ℝ) : ℝ := 2 * (u32 * A + eta32) + εe * (1 + 2 * (u32 * A + eta32))

/-- **Exponential leaf.** For finite `X, Y` with `|X - Y| ≤ A`, `u32·A + eta32 ≤ 1/2` and
`X - Y ≤ 126`, `exp2 (f32Sub X Y)` is finite, non-negative and within
`expLeafRel εe A · 2^(X-Y) + ηe` of `2^(X - Y)`. -/
theorem expLeaf_err [hw : HwFp] {εe ηe : ℝ} (hE : Exp2Acc hw εe ηe) (X Y : BitVec 32)
    (hX : f32Fin X) (hY : f32Fin Y) (A : ℝ) (hA : |f32Val X - f32Val Y| ≤ A)
    (hτ : u32 * A + eta32 ≤ 1 / 2) (hhi : f32Val X - f32Val Y ≤ 126) :
    Approx (hw.exp2 (f32Sub X Y)) ((2 : ℝ) ^ (f32Val X - f32Val Y))
        (expLeafRel εe A * (2 : ℝ) ^ (f32Val X - f32Val Y) + ηe) ∧
      0 ≤ f32Val (hw.exp2 (f32Sub X Y)) := by
  have hu := u32_pos
  have hη := eta32_pos
  have hA0 : 0 ≤ A := le_trans (abs_nonneg _) hA
  have hAom : |f32Val X - f32Val Y| ≤ omega32 := by
    have : A ≤ 2 ^ 23 := by
      have : u32 * A ≤ 1 / 2 := by linarith
      unfold u32 at this
      have : A = 2 ^ 24 * (1 / 2 ^ 24 * A) := by field_simp
      nlinarith
    have : (2 : ℝ) ^ 23 ≤ omega32 := by unfold omega32; norm_num
    linarith
  have hd := f32Sub_roundsTo X Y hX hY hAom
  set a := f32Val X - f32Val Y
  set d := f32Sub X Y
  have hda : |f32Val d - a| ≤ u32 * A + eta32 := by
    have := hd.err
    have : u32 * |a| ≤ u32 * A := mul_le_mul_of_nonneg_left hA hu.le
    linarith
  have hd127 : f32Val d ≤ 127 := by
    have := (abs_le.1 hda).2; linarith
  obtain ⟨hf, hnn, he⟩ := hE.acc d hd.fin hd127
  have hpa : (0 : ℝ) < (2 : ℝ) ^ a := Real.rpow_pos_of_pos (by norm_num) _
  have hsens := two_rpow_sens (a := a) (d := f32Val d) (by linarith)
  have hτ' : 2 * |f32Val d - a| * (2 : ℝ) ^ a ≤ 2 * (u32 * A + eta32) * (2 : ℝ) ^ a := by
    apply mul_le_mul_of_nonneg_right _ hpa.le; linarith
  have h2d : (2 : ℝ) ^ (f32Val d) ≤ (1 + 2 * (u32 * A + eta32)) * (2 : ℝ) ^ a := by
    have := (abs_le.1 hsens).2; nlinarith
  refine ⟨⟨hf, ?_⟩, hnn⟩
  have h1 : |f32Val (hw.exp2 d) - (2 : ℝ) ^ a| ≤
      |f32Val (hw.exp2 d) - (2 : ℝ) ^ (f32Val d)| + |(2 : ℝ) ^ (f32Val d) - (2 : ℝ) ^ a| :=
    abs_sub_le _ _ _
  have h3 : hE.eps_nonneg = hE.eps_nonneg := rfl
  have h4 : εe * (2 : ℝ) ^ (f32Val d) ≤ εe * ((1 + 2 * (u32 * A + eta32)) * (2 : ℝ) ^ a) :=
    mul_le_mul_of_nonneg_left h2d hE.eps_nonneg
  unfold expLeafRel
  nlinarith

/-- **Reciprocal of a tree sum of approximated non-negative leaves.** -/
theorem treeSumRcp_err [hw : HwFp] {εr : ℝ} (hR : RcpAcc hw εr) (q : Nat → BitVec 32)
    (Q F : Nat → ℝ) (K : Nat) (hq : ∀ j, j < 2 ^ K → Approx (q j) (Q j) (F j))
    (hRange : (1 + u32) ^ K * (∑ j ∈ Finset.range (2 ^ K), |f32Val (q j)|) +
      2 ^ K * (1 + u32) ^ K * eta32 ≤ omega32)
    (Es : ℝ) (hEs : treeErrBound K (∑ j ∈ Finset.range (2 ^ K), |f32Val (q j)|) +
      ∑ j ∈ Finset.range (2 ^ K), F j ≤ Es)
    (hLo : minNormal32 ≤ (∑ j ∈ Finset.range (2 ^ K), Q j) - Es)
    (hHi : (∑ j ∈ Finset.range (2 ^ K), Q j) + Es ≤ 2 ^ 126)
    (t : Nat) (ht : t < 2 ^ K) :
    Approx (hw.rcp (butterflyTree .sum q K t)) (∑ j ∈ Finset.range (2 ^ K), Q j)⁻¹
      (εr / ((∑ j ∈ Finset.range (2 ^ K), Q j) - Es) +
        Es / (((∑ j ∈ Finset.range (2 ^ K), Q j) - Es) * ∑ j ∈ Finset.range (2 ^ K), Q j)) := by
  set S := ∑ j ∈ Finset.range (2 ^ K), Q j
  obtain ⟨hf, he⟩ := butterflyTree_err_leaves q Q F K (fun j hj => (hq j hj).1)
    (fun j hj => (hq j hj).2) hRange t ht
  set d := butterflyTree .sum q K t
  have hde : |f32Val d - S| ≤ Es := le_trans he hEs
  have hmn : (0 : ℝ) < minNormal32 := by unfold minNormal32; positivity
  have hSE : 0 < S - Es := lt_of_lt_of_le hmn hLo
  have hEs0 : 0 ≤ Es := le_trans (abs_nonneg _) hde
  have hS0 : 0 < S := by linarith
  have hd_lo : S - Es ≤ f32Val d := by have := (abs_le.1 hde).1; linarith
  have hd_hi : f32Val d ≤ S + Es := by have := (abs_le.1 hde).2; linarith
  have hd0 : 0 < f32Val d := lt_of_lt_of_le hSE hd_lo
  obtain ⟨hrf, hre⟩ := hR.acc d hf (by rw [abs_of_pos hd0]; linarith) (by rw [abs_of_pos hd0]; linarith)
  refine ⟨hrf, ?_⟩
  rw [abs_inv, abs_of_pos hd0] at hre
  have h1 : |f32Val (hw.rcp d) - S⁻¹| ≤ |f32Val (hw.rcp d) - (f32Val d)⁻¹| + |(f32Val d)⁻¹ - S⁻¹| :=
    abs_sub_le _ _ _
  have h2 : εr * (f32Val d)⁻¹ ≤ εr / (S - Es) := by
    rw [div_eq_mul_inv]
    exact mul_le_mul_of_nonneg_left (inv_anti₀ hSE hd_lo) hR.eps_nonneg
  have h3 : |(f32Val d)⁻¹ - S⁻¹| ≤ Es / ((S - Es) * S) := by
    rw [inv_sub_inv hd0.ne' hS0.ne', abs_div, abs_of_pos (mul_pos hd0 hS0)]
    have hnum : |S - f32Val d| ≤ Es := by rw [abs_sub_comm]; exact hde
    exact div_le_div₀ hEs0 hnum (mul_pos hSE hS0) (mul_le_mul_of_nonneg_right hd_lo hS0.le)
  linarith

/-- Exact softmax denominator `Σ_{j<2^K} 2^(X_j - Y_j)`. -/
noncomputable def softmaxDen (X Y : Nat → BitVec 32) (K : Nat) : ℝ :=
  ∑ j ∈ Finset.range (2 ^ K), (2 : ℝ) ^ (f32Val (X j) - f32Val (Y j))

/-- Error budget of the computed softmax denominator. -/
noncomputable def softmaxDenErr (εe ηe A : ℝ) (K : Nat) (S : ℝ) : ℝ :=
  treeErrBound K ((1 + expLeafRel εe A) * S + 2 ^ K * ηe) + (expLeafRel εe A * S + 2 ^ K * ηe)

/-- **Softmax output lane** (generic constants). -/
theorem softmax_err [hw : HwFp] {εe ηe εr : ℝ} (hE : Exp2Acc hw εe ηe) (hR : RcpAcc hw εr)
    (X Y : Nat → BitVec 32) (K : Nat) (A : ℝ)
    (hX : ∀ j, j < 2 ^ K → f32Fin (X j)) (hY : ∀ j, j < 2 ^ K → f32Fin (Y j))
    (hA : ∀ j, j < 2 ^ K → |f32Val (X j) - f32Val (Y j)| ≤ A)
    (hτ : u32 * A + eta32 ≤ 1 / 2)
    (hhi : ∀ j, j < 2 ^ K → f32Val (X j) - f32Val (Y j) ≤ 126)
    (hRange : (1 + u32) ^ K * ((1 + expLeafRel εe A) * softmaxDen X Y K + 2 ^ K * ηe) +
      2 ^ K * (1 + u32) ^ K * eta32 ≤ omega32)
    (hLo : minNormal32 ≤ softmaxDen X Y K - softmaxDenErr εe ηe A K (softmaxDen X Y K))
    (hHi : softmaxDen X Y K + softmaxDenErr εe ηe A K (softmaxDen X Y K) ≤ 2 ^ 126)
    (i : Nat) (hi : i < 2 ^ K)
    (hMul : (|(2 : ℝ) ^ (f32Val (X i) - f32Val (Y i))| +
        (expLeafRel εe A * (2 : ℝ) ^ (f32Val (X i) - f32Val (Y i)) + ηe)) *
      (|(softmaxDen X Y K)⁻¹| + (εr / (softmaxDen X Y K - softmaxDenErr εe ηe A K (softmaxDen X Y K)) +
        softmaxDenErr εe ηe A K (softmaxDen X Y K) /
          ((softmaxDen X Y K - softmaxDenErr εe ηe A K (softmaxDen X Y K)) * softmaxDen X Y K))) ≤
      omega32) :
    let e := fun j => hw.exp2 (f32Sub (X j) (Y j))
    let Ei := (2 : ℝ) ^ (f32Val (X i) - f32Val (Y i))
    let S := softmaxDen X Y K
    let Fi := expLeafRel εe A * Ei + ηe
    let Er := εr / (S - softmaxDenErr εe ηe A K S) +
      softmaxDenErr εe ηe A K S / ((S - softmaxDenErr εe ηe A K S) * S)
    Approx (f32Mul (e i) (hw.rcp (butterflyTree .sum e K i))) (Ei * S⁻¹)
      ((|Ei| * Er + |S⁻¹| * Fi + Fi * Er) + u32 * (|Ei * S⁻¹| + (|Ei| * Er + |S⁻¹| * Fi + Fi * Er)) +
        eta32) := by
  intro e Ei S Fi Er
  have hl := fun j (hj : j < 2 ^ K) =>
    expLeaf_err hE (X j) (Y j) (hX j hj) (hY j hj) A (hA j hj) hτ (hhi j hj)
  have hlam : 0 ≤ expLeafRel εe A := by
    unfold expLeafRel
    have hA0 : 0 ≤ A := le_trans (abs_nonneg _) (hA 0 (by positivity))
    have := hE.eps_nonneg; have := u32_pos; have := eta32_pos; positivity
  have hηe := hE.eta_nonneg
  -- leaf magnitudes
  have habs : ∑ j ∈ Finset.range (2 ^ K), |f32Val (e j)| ≤
      (1 + expLeafRel εe A) * S + 2 ^ K * ηe := by
    have : ∀ j ∈ Finset.range (2 ^ K), |f32Val (e j)| ≤
        (1 + expLeafRel εe A) * (2 : ℝ) ^ (f32Val (X j) - f32Val (Y j)) + ηe := by
      intro j hj
      have hj' := Finset.mem_range.1 hj
      have h := (hl j hj').1
      have hp : (0 : ℝ) < (2 : ℝ) ^ (f32Val (X j) - f32Val (Y j)) := Real.rpow_pos_of_pos (by norm_num) _
      have := h.abs_le
      rw [abs_of_pos hp] at this
      linarith
    refine le_trans (Finset.sum_le_sum this) (le_of_eq ?_)
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_range]
    simp [S, softmaxDen]
  have hRange' : (1 + u32) ^ K * (∑ j ∈ Finset.range (2 ^ K), |f32Val (e j)|) +
      2 ^ K * (1 + u32) ^ K * eta32 ≤ omega32 := by
    have := mul_le_mul_of_nonneg_left habs (by have := u32_pos; positivity : (0 : ℝ) ≤ (1 + u32) ^ K)
    linarith
  have hEs : treeErrBound K (∑ j ∈ Finset.range (2 ^ K), |f32Val (e j)|) +
      ∑ j ∈ Finset.range (2 ^ K), (expLeafRel εe A * (2 : ℝ) ^ (f32Val (X j) - f32Val (Y j)) + ηe) ≤
      softmaxDenErr εe ηe A K S := by
    unfold softmaxDenErr
    have e1 : ∑ j ∈ Finset.range (2 ^ K), (expLeafRel εe A * (2 : ℝ) ^ (f32Val (X j) - f32Val (Y j)) + ηe) =
        expLeafRel εe A * S + 2 ^ K * ηe := by
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_range]
      simp [S, softmaxDen]
    rw [e1]
    have := treeErrBound_mono (K := K) habs
    linarith
  have hr := treeSumRcp_err hR e (fun j => (2 : ℝ) ^ (f32Val (X j) - f32Val (Y j)))
    (fun j => expLeafRel εe A * (2 : ℝ) ^ (f32Val (X j) - f32Val (Y j)) + ηe) K
    (fun j hj => (hl j hj).1) hRange' _ hEs hLo hHi i hi
  have hFi0 : 0 ≤ Fi := by
    have : (0 : ℝ) < Ei := Real.rpow_pos_of_pos (by norm_num) _
    positivity
  exact approx_mul (hl i hi).1 hr hFi0 hMul

end OpLean.Numerics
