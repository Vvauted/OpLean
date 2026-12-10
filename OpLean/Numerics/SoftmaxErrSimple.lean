/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Numerics.SoftmaxErr
public import OpLean.Numerics.NormErrSimple

/-!
# Clean softmax accuracy corollary (`OpLean.Numerics.SoftmaxErrSimple`)

For rows of at most `2^8` elements, a shift `Y` that dominates the row (`X_j ≤ Y_j`) and is attained
(`X_{j₀} = Y_{j₀}` for some `j₀`, e.g. the row maximum), logit spread `Y_j - X_j ≤ A`,
documented-accuracy `v_rcp_f32` (`εr ≤ 2⁻²²`), `v_exp_f32` with `ηe ≤ 2⁻¹²⁶` and leaf relative
error `λ = expLeafRel εe A ≤ 2⁻⁸`, every side condition of `softmax_err` is discharged and

  `|out_i - p_i| ≤ (3λ + 2⁻¹⁹) · p_i + 2⁻¹²⁵`,  `p_i = 2^(X_i - Y_i) / Σ_j 2^(X_j - Y_j)`

(`softmax_err_simple`). With `εe = 2⁻²²`, `λ = 2(u32·A + eta32)(1 + εe) + εe ≈ 2⁻²³·A + 2⁻²²`.
-/

@[expose] public section

namespace OpLean.Numerics

open OpLean.Lang OpLean.High

set_option maxRecDepth 100000

theorem softmaxDenErr_le {εe ηe A : ℝ} {K : Nat} (hK : K ≤ 8)
    (hlam0 : 0 ≤ expLeafRel εe A) (hlam : expLeafRel εe A ≤ 1 / 2 ^ 8)
    (hηe0 : 0 ≤ ηe) (hηe : ηe ≤ 1 / 2 ^ 126) {S : ℝ} (hS : 1 ≤ S) :
    softmaxDenErr εe ηe A K S ≤ (expLeafRel εe A + 18 * u32) * S := by
  set lam := expLeafRel εe A
  have hP := pow_one_add_u32_le hK
  have hP1 : (1 : ℝ) ≤ (1 + u32) ^ K := one_le_pow₀ (by linarith [u32_pos])
  have h2 := two_pow_le_256 hK
  have h21 : (1 : ℝ) ≤ 2 ^ K := one_le_pow₀ (by norm_num)
  have hu := u32_pos
  have hη := eta32_pos
  have hS0 : 0 ≤ S := by linarith
  unfold softmaxDenErr treeErrBound
  set P := (1 + u32) ^ K
  set T := (2 : ℝ) ^ K
  have e1 : (P - 1) * ((1 + lam) * S + T * ηe) ≤ 16 * u32 * ((1 + 1 / 2 ^ 8) * S + 256 * ηe) := by
    apply mul_le_mul (by linarith) _ (by positivity) (by positivity)
    have : (1 + lam) * S ≤ (1 + 1 / 2 ^ 8) * S := mul_le_mul_of_nonneg_right (by linarith) hS0
    have : T * ηe ≤ 256 * ηe := mul_le_mul_of_nonneg_right h2 hηe0
    linarith
  have e2 : (T - 1) * P * eta32 ≤ 255 * (1 + 16 * u32) * eta32 :=
    mul_le_mul_of_nonneg_right (mul_le_mul (by linarith) hP (by linarith) (by norm_num)) hη.le
  have e3 : T * ηe ≤ 256 * ηe := mul_le_mul_of_nonneg_right h2 hηe0
  -- absolute terms are below u32 ≤ u32 * S
  have habs : 16 * u32 * (256 * ηe) + 255 * (1 + 16 * u32) * eta32 + 256 * ηe ≤ u32 * S := by
    have h16 : 16 * u32 ≤ 1 := by unfold u32; norm_num
    have : 16 * u32 * (256 * ηe) ≤ 256 * ηe := by nlinarith
    have : 255 * (1 + 16 * u32) * eta32 ≤ 510 * eta32 := by nlinarith
    have : 256 * ηe ≤ 256 * (1 / 2 ^ 126) := by linarith
    have : (512 : ℝ) * (1 / 2 ^ 126) + 510 * (1 / 2 ^ 150) ≤ 1 / 2 ^ 24 := by norm_num
    have : u32 ≤ u32 * S := le_mul_of_one_le_right hu.le hS
    unfold eta32 at *; unfold u32 at *
    linarith
  have e4 : 16 * u32 * ((1 + 1 / 2 ^ 8) * S) ≤ 17 * u32 * S := by
    have : 16 * (1 + 1 / 2 ^ 8 : ℝ) ≤ 17 := by norm_num
    have := mul_le_mul_of_nonneg_right this (mul_nonneg hu.le hS0)
    linarith [show 16 * u32 * ((1 + 1 / 2 ^ 8) * S) = 16 * (1 + 1 / 2 ^ 8) * (u32 * S) by ring,
      show 17 * u32 * S = 17 * (u32 * S) by ring]
  have e5 : 16 * u32 * ((1 + 1 / 2 ^ 8) * S + 256 * ηe) =
      16 * u32 * ((1 + 1 / 2 ^ 8) * S) + 16 * u32 * (256 * ηe) := by ring
  nlinarith

set_option maxHeartbeats 4000000 in
/-- **Softmax kernel output, clean bound.** -/
theorem softmax_err_simple [hw : HwFp] {εe ηe εr : ℝ} (hE : Exp2Acc hw εe ηe)
    (hR : RcpAcc hw εr) (hεr : εr ≤ docRcpEps) (hηe : ηe ≤ 1 / 2 ^ 126)
    (X Y : Nat → BitVec 32) (K : Nat) (hK : K ≤ 8) (A : ℝ)
    (hX : ∀ j, j < 2 ^ K → f32Fin (X j)) (hY : ∀ j, j < 2 ^ K → f32Fin (Y j))
    (hneg : ∀ j, j < 2 ^ K → f32Val (X j) ≤ f32Val (Y j))
    (hA : ∀ j, j < 2 ^ K → f32Val (Y j) - f32Val (X j) ≤ A)
    (hmax : ∃ j₀, j₀ < 2 ^ K ∧ f32Val (X j₀) = f32Val (Y j₀))
    (hlam : expLeafRel εe A ≤ 1 / 2 ^ 8)
    (i : Nat) (hi : i < 2 ^ K) :
    let out := f32Mul (hw.exp2 (f32Sub (X i) (Y i)))
      (hw.rcp (butterflyTree .sum (fun j => hw.exp2 (f32Sub (X j) (Y j))) K i))
    let p := (2 : ℝ) ^ (f32Val (X i) - f32Val (Y i)) / softmaxDen X Y K
    f32Fin out ∧ |f32Val out - p| ≤ (3 * expLeafRel εe A + 1 / 2 ^ 19) * p + 1 / 2 ^ 125 := by
  intro out p
  have hu := u32_pos
  have hη := eta32_pos
  have hηe0 := hE.eta_nonneg
  have hεe0 := hE.eps_nonneg
  have hεr0 := hR.eps_nonneg
  obtain ⟨j₀, hj₀, hj₀e⟩ := hmax
  have hA0 : 0 ≤ A := by have := hA j₀ hj₀; rw [hj₀e] at this; linarith
  have hlam0 : 0 ≤ expLeafRel εe A := by unfold expLeafRel; positivity
  set lam := expLeafRel εe A with hlamdef
  -- u32 * A + eta32 ≤ 1/2 from lam ≤ 2^-8
  have hτ : u32 * A + eta32 ≤ 1 / 2 := by
    have : 2 * (u32 * A + eta32) ≤ lam := by
      rw [hlamdef]; unfold expLeafRel
      have : 0 ≤ εe * (1 + 2 * (u32 * A + eta32)) := by positivity
      linarith
    linarith
  have hAabs : ∀ j, j < 2 ^ K → |f32Val (X j) - f32Val (Y j)| ≤ A := fun j hj => by
    rw [abs_sub_comm, abs_of_nonneg (by linarith [hneg j hj])]; exact hA j hj
  have hhi : ∀ j, j < 2 ^ K → f32Val (X j) - f32Val (Y j) ≤ 126 := fun j hj => by
    linarith [hneg j hj]
  -- the denominator lies in [1, 2^K]
  set S := softmaxDen X Y K with hSdef
  have hterm_le : ∀ j, j < 2 ^ K → (2 : ℝ) ^ (f32Val (X j) - f32Val (Y j)) ≤ 1 := fun j hj =>
    Real.rpow_le_one_of_one_le_of_nonpos (by norm_num) (by linarith [hneg j hj])
  have hterm_pos : ∀ j, (0 : ℝ) < (2 : ℝ) ^ (f32Val (X j) - f32Val (Y j)) := fun j =>
    Real.rpow_pos_of_pos (by norm_num) _
  have hS1 : 1 ≤ S := by
    have h := Finset.single_le_sum (f := fun j => (2 : ℝ) ^ (f32Val (X j) - f32Val (Y j)))
      (fun j _ => (hterm_pos j).le) (Finset.mem_range.2 hj₀)
    simp only [hj₀e, sub_self, Real.rpow_zero] at h
    exact h
  have h2K := two_pow_le_256 hK
  have hS256 : S ≤ 256 := by
    have : S ≤ ∑ j ∈ Finset.range (2 ^ K), (1 : ℝ) :=
      Finset.sum_le_sum (fun j hj => hterm_le j (Finset.mem_range.1 hj))
    simp at this
    linarith
  have hS0 : 0 < S := by linarith
  have hEs := softmaxDenErr_le hK hlam0 hlam hηe0 hηe hS1
  set Es := softmaxDenErr εe ηe A K S with hEsdef
  set θ := lam + 18 * u32 with hθ
  have h18 : 18 * u32 ≤ 1 / 2 ^ 19 := by unfold u32; norm_num
  have hθs : θ ≤ 1 / 2 ^ 7 := by
    have : (1 : ℝ) / 2 ^ 8 + 1 / 2 ^ 19 ≤ 1 / 2 ^ 7 := by norm_num
    linarith
  have hEs0 : 0 ≤ Es := by
    rw [hEsdef]; unfold softmaxDenErr
    have := treeErrBound_nonneg K (S := (1 + lam) * S + 2 ^ K * ηe) (by positivity)
    positivity
  have hEsS : Es ≤ θ * S := hEs
  have hθS : θ * S ≤ 1 / 2 ^ 7 * S := mul_le_mul_of_nonneg_right hθs hS0.le
  have hP := pow_one_add_u32_le hK
  have hηs : eta32 ≤ 1 := by unfold eta32; norm_num
  have hηes : ηe ≤ 1 := le_trans hηe (by norm_num)
  have hlam1 : lam ≤ 1 := le_trans hlam (by norm_num)
  have hRange : (1 + u32) ^ K * ((1 + lam) * S + 2 ^ K * ηe) + 2 ^ K * (1 + u32) ^ K * eta32 ≤
      omega32 := by
    have hu16 : 16 * u32 ≤ 1 := by unfold u32; norm_num
    have hP2 : (1 + u32) ^ K ≤ 2 := by linarith
    have e1 : (1 + lam) * S + 2 ^ K * ηe ≤ 2 * 256 + 256 * 1 :=
      add_le_add (mul_le_mul (by linarith) hS256 hS0.le (by norm_num))
        (mul_le_mul h2K hηes hηe0 (by norm_num))
    have e2 := mul_le_mul hP2 e1 (by positivity) (by norm_num)
    have e3 : 2 ^ K * (1 + u32) ^ K * eta32 ≤ 256 * 2 * 1 :=
      mul_le_mul (mul_le_mul h2K hP2 (by positivity) (by norm_num)) hηs hη.le (by norm_num)
    have : (2 : ℝ) * (2 * 256 + 256 * 1) + 256 * 2 * 1 ≤ omega32 := by unfold omega32; norm_num
    linarith
  have hLo : minNormal32 ≤ S - Es := by
    have : (1 : ℝ) / 2 ^ 126 ≤ 1 / 2 := by norm_num
    unfold minNormal32; linarith
  have hHi : S + Es ≤ 2 ^ 126 := by
    have : (2 : ℝ) * 256 ≤ 2 ^ 126 := by norm_num
    linarith
  -- reciprocal error
  set Er := εr / (S - Es) + Es / ((S - Es) * S) with hErdef
  have hSE : (1 - θ) * S ≤ S - Es := by nlinarith
  have hpos1 : 0 < (1 - θ) * S := by
    have : 0 < 1 - θ := by linarith
    positivity
  have hEr : Er ≤ 101 / 100 * (lam + 22 * u32) / S := by
    have t1 : εr / (S - Es) ≤ εr / ((1 - θ) * S) := div_le_div_of_nonneg_left hεr0 hpos1 hSE
    have t2 : Es / ((S - Es) * S) ≤ θ * S / (((1 - θ) * S) * S) :=
      div_le_div₀ (by positivity) hEsS (by positivity) (mul_le_mul_of_nonneg_right hSE hS0.le)
    have t3 : εr / ((1 - θ) * S) + θ * S / (((1 - θ) * S) * S) = (εr + θ) / (1 - θ) / S := by
      have : 1 - θ ≠ 0 := by linarith
      field_simp
    have t4 : (εr + θ) / (1 - θ) ≤ 101 / 100 * (lam + 22 * u32) := by
      rw [div_le_iff₀ (by linarith)]
      have hεr4 : εr ≤ 4 * u32 := by
        unfold docRcpEps at hεr; unfold u32
        linarith [show (1 : ℝ) / 2 ^ 22 = 4 * (1 / 2 ^ 24) by norm_num]
      have : 0 ≤ lam + 22 * u32 := by positivity
      nlinarith
    have t5 := div_le_div_of_nonneg_right t4 hS0.le
    rw [hErdef]; linarith
  set R := 101 / 100 * (lam + 22 * u32) with hRdef
  have hR0 : 0 ≤ R := by positivity
  have hRs : R ≤ 1 / 2 ^ 7 := by
    have : 22 * u32 ≤ 1 / 2 ^ 18 := by unfold u32; norm_num
    have : (101 : ℝ) / 100 * (1 / 2 ^ 8 + 1 / 2 ^ 18) ≤ 1 / 2 ^ 7 := by norm_num
    rw [hRdef]; nlinarith
  have hEr0 : 0 ≤ Er := by
    rw [hErdef]
    have : 0 < S - Es := by linarith
    positivity
  have hErR : Er ≤ R / S := hEr
  set Ei := (2 : ℝ) ^ (f32Val (X i) - f32Val (Y i)) with hEidef
  have hEi0 : 0 < Ei := hterm_pos i
  have hEi1 : Ei ≤ 1 := hterm_le i hi
  have hSinv : S⁻¹ ≤ 1 := inv_le_one_of_one_le₀ hS1
  have hSinv0 : 0 < S⁻¹ := inv_pos.2 hS0
  have hErle1 : Er ≤ 1 := by
    refine le_trans hErR ?_
    rw [div_le_one hS0]; linarith
  have hMul : (|Ei| + (lam * Ei + ηe)) * (|S⁻¹| + Er) ≤ omega32 := by
    rw [abs_of_pos hEi0, abs_of_pos hSinv0]
    have e1 : |Ei| + (lam * Ei + ηe) ≤ 3 := by
      rw [abs_of_pos hEi0]; nlinarith
    have : (Ei + (lam * Ei + ηe)) * (S⁻¹ + Er) ≤ 3 * 2 := by
      apply mul_le_mul (by nlinarith) (by linarith) (by positivity) (by norm_num)
    have : (3 : ℝ) * 2 ≤ omega32 := by unfold omega32; norm_num
    linarith
  have hmain := softmax_err hE hR X Y K A hX hY hAabs hτ hhi hRange hLo hHi i hi hMul
  obtain ⟨hf, he⟩ := hmain
  refine ⟨hf, ?_⟩
  have hp : p = Ei * S⁻¹ := by
    show _ / _ = _; rw [div_eq_mul_inv]
  rw [hp]
  refine le_trans he ?_
  -- assemble the constants
  rw [abs_of_pos hEi0, abs_of_pos hSinv0, abs_of_pos (mul_pos hEi0 hSinv0)]
  set q := Ei * S⁻¹ with hq
  have hq0 : 0 < q := mul_pos hEi0 hSinv0
  have hEiEr : Ei * Er ≤ R * q := by
    have := mul_le_mul_of_nonneg_left hErR hEi0.le
    rw [hq]; rw [div_eq_mul_inv] at this; linarith [show Ei * (R * S⁻¹) = R * (Ei * S⁻¹) by ring]
  have hFS : S⁻¹ * (lam * Ei + ηe) ≤ lam * q + ηe := by
    have : S⁻¹ * ηe ≤ ηe := by nlinarith
    rw [hq]; nlinarith
  have hFEr : (lam * Ei + ηe) * Er ≤ lam * R * q + ηe * (1 / 2 ^ 7) := by
    have h1 : lam * Ei * Er ≤ lam * (R * q) := mul_le_mul_of_nonneg_left hEiEr hlam0 |>.trans_eq'
      (by ring)
    have h2 : ηe * Er ≤ ηe * (1 / 2 ^ 7) := by
      apply mul_le_mul_of_nonneg_left _ hηe0
      refine le_trans hErR ?_
      rw [div_le_iff₀ hS0]; nlinarith
    nlinarith
  set B := Ei * Er + S⁻¹ * (lam * Ei + ηe) + (lam * Ei + ηe) * Er with hB
  have hBle : B ≤ (R + lam + lam * R) * q + ηe * (1 + 1 / 2 ^ 7) := by
    rw [hB]; nlinarith
  have hlR : lam * R ≤ 1 / 2 ^ 7 * lam := by nlinarith
  have hRl : R ≤ 101 / 100 * lam + 1 / 2 ^ 19 * (101 / 100) * (22 / 18) := by
    rw [hRdef]
    have : 22 * u32 ≤ 1 / 2 ^ 19 * (22 / 18) := by unfold u32; norm_num
    nlinarith
  have hcoef : R + lam + lam * R ≤ 21 / 10 * lam + 23 * u32 := by
    have : 22 * u32 * (101 / 100) ≤ 23 * u32 := by nlinarith
    rw [hRdef] at hlR ⊢
    nlinarith
  have hBq : B ≤ (21 / 10 * lam + 23 * u32) * q + ηe * (1 + 1 / 2 ^ 7) := by
    have := mul_le_mul_of_nonneg_right hcoef hq0.le
    linarith
  have hB0 : 0 ≤ B := by rw [hB]; positivity
  have huB : u32 * (q + B) ≤ u32 * q + u32 * ((21 / 10 * lam + 23 * u32) * q + ηe * (1 + 1 / 2 ^ 7)) := by
    have := mul_le_mul_of_nonneg_left hBq hu.le
    linarith [mul_add u32 q B]
  have hfin1 : u32 * ((21 / 10 * lam + 23 * u32) * q) ≤ u32 * q := by
    have : 21 / 10 * lam + 23 * u32 ≤ 1 := by
      have : 23 * u32 ≤ 1 / 2 := by unfold u32; norm_num
      nlinarith
    have := mul_le_mul_of_nonneg_right this hq0.le
    nlinarith
  have hfin2 : u32 * (ηe * (1 + 1 / 2 ^ 7)) ≤ ηe * (1 / 2 ^ 7) := by
    have : u32 * (1 + 1 / 2 ^ 7) ≤ 1 / 2 ^ 7 := by unfold u32; norm_num
    nlinarith
  have hrel : 21 / 10 * lam + 23 * u32 + 2 * u32 ≤ 3 * lam + 1 / 2 ^ 19 := by
    have : 25 * u32 ≤ 1 / 2 ^ 19 := by unfold u32; norm_num
    linarith
  have habs : ηe * (1 + 1 / 2 ^ 7) + ηe * (1 / 2 ^ 7) + eta32 ≤ 1 / 2 ^ 125 := by
    have : (1 / 2 ^ 126 : ℝ) * (1 + 2 / 2 ^ 7) + 1 / 2 ^ 150 ≤ 1 / 2 ^ 125 := by norm_num
    unfold eta32
    nlinarith
  have hrelq := mul_le_mul_of_nonneg_right hrel hq0.le
  nlinarith

end OpLean.Numerics
