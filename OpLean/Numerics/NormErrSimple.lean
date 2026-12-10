/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Numerics.NormErr

/-!
# Clean RMS-norm accuracy corollaries (`OpLean.Numerics.NormErrSimple`)

For rows of at most `2^8 = 256` elements, `v_rcp_f32` accurate to `2⁻²²` (the documented
"1 ulp", `RcpAcc hw docRcpEps`) and a denominator `D = Σ x_j² + eps` with
`2⁻¹⁰⁰ ≤ D ≤ 2¹⁰⁰`, every range side condition of `rmsNorm_err` is discharged and

  `|out_c - x_c / D| ≤ 2⁻¹⁹ · |x_c / D| + 2⁻¹⁵⁰`        (`rmsNorm_err_simple`).
-/

@[expose] public section

namespace OpLean.Numerics

open OpLean.Lang OpLean.High

set_option maxRecDepth 100000

theorem u32_val : u32 = 1 / 2 ^ 24 := rfl
theorem eta32_val : eta32 = 1 / 2 ^ 150 := rfl

theorem pow_one_add_u32_le {K : Nat} (hK : K ≤ 8) : (1 + u32) ^ K ≤ 1 + 16 * u32 := by
  have h := one_add_pow_le u32 u32_pos.le K (by
    have : (K : ℝ) ≤ 8 := by exact_mod_cast hK
    rw [u32_val]; nlinarith)
  have : (2 : ℝ) * K * u32 ≤ 16 * u32 := by
    have : (K : ℝ) ≤ 8 := by exact_mod_cast hK
    nlinarith [u32_pos]
  linarith

theorem two_pow_le_256 {K : Nat} (hK : K ≤ 8) : (2 : ℝ) ^ K ≤ 256 := by
  calc (2 : ℝ) ^ K ≤ 2 ^ 8 := pow_le_pow_right₀ (by norm_num) hK
    _ = 256 := by norm_num

theorem ssErr_le {K : Nat} (hK : K ≤ 8) {S : ℝ} (hS : 0 ≤ S) :
    ssErr K S ≤ 18 * u32 * S + 1024 * eta32 := by
  have hP := pow_one_add_u32_le hK
  have hP1 : (1 : ℝ) ≤ (1 + u32) ^ K := one_le_pow₀ (by linarith [u32_pos])
  have h2 := two_pow_le_256 hK
  have h21 : (1 : ℝ) ≤ 2 ^ K := one_le_pow₀ (by norm_num)
  have hu := u32_pos
  have hη := eta32_pos
  have hu1 : u32 ≤ 1 / 2 ^ 24 := le_rfl
  unfold ssErr treeErrBound
  set P := (1 + u32) ^ K
  set T := (2 : ℝ) ^ K
  have e1 : (P - 1) * ((1 + u32) * S + T * eta32) ≤ 16 * u32 * ((1 + u32) * S + 256 * eta32) :=
    mul_le_mul (by linarith) (by nlinarith) (by positivity) (by positivity)
  have e2 : (T - 1) * P * eta32 ≤ 255 * (1 + 16 * u32) * eta32 :=
    mul_le_mul_of_nonneg_right (mul_le_mul (by linarith) hP (by linarith) (by norm_num)) hη.le
  have e3 : T * eta32 ≤ 256 * eta32 := mul_le_mul_of_nonneg_right h2 hη.le
  have e4 : 16 * u32 * ((1 + u32) * S + 256 * eta32) ≤ 17 * u32 * S + eta32 := by
    have : u32 * u32 * S ≤ (1 / 2 ^ 24) * u32 * S := by
      apply mul_le_mul_of_nonneg_right _ hS; exact mul_le_mul_of_nonneg_right hu1 hu.le
    have : 4096 * u32 * eta32 ≤ eta32 := by
      have : 4096 * u32 ≤ 1 := by rw [u32_val]; norm_num
      nlinarith
    nlinarith
  have e5 : 255 * (1 + 16 * u32) * eta32 ≤ 511 * eta32 := by
    have : 16 * u32 ≤ 1 := by rw [u32_val]; norm_num
    nlinarith
  nlinarith

theorem denErr_le {K : Nat} (hK : K ≤ 8) {S D : ℝ} (hS : 0 ≤ S) (hSD : S ≤ D)
    (hD : 1 / 2 ^ 100 ≤ D) : denErr K S D ≤ 21 * u32 * D := by
  have h := ssErr_le hK hS
  have hu := u32_pos
  have hη := eta32_pos
  have hD0 : 0 < D := lt_of_lt_of_le (by positivity) hD
  have hηD : 2048 * eta32 ≤ u32 * D := by
    rw [eta32_val, u32_val]
    have : (2048 : ℝ) * (1 / 2 ^ 150) ≤ 1 / 2 ^ 24 * (1 / 2 ^ 100) := by norm_num
    nlinarith
  unfold denErr
  have hss0 := ssErr_nonneg K hS
  have e1 : u32 * ssErr K S ≤ u32 * (18 * u32 * S + 1024 * eta32) := mul_le_mul_of_nonneg_left h hu.le
  have e2 : u32 * (18 * u32 * S + 1024 * eta32) ≤ u32 * S + eta32 := by
    have : 18 * u32 ≤ 1 := by rw [u32_val]; norm_num
    have : 1024 * u32 ≤ 1 := by rw [u32_val]; norm_num
    nlinarith
  nlinarith

theorem rcpErr_le {K : Nat} (hK : K ≤ 8) {εr S D : ℝ} (hεr0 : 0 ≤ εr) (hεr : εr ≤ docRcpEps)
    (hS : 0 ≤ S) (hSD : S ≤ D) (hD : 1 / 2 ^ 100 ≤ D) :
    rcpErr εr K S D ≤ 26 * u32 / D := by
  have hd := denErr_le hK hS hSD hD
  have hu := u32_pos
  have hD0 : 0 < D := lt_of_lt_of_le (by positivity) hD
  have hd0 : 0 ≤ denErr K S D := by
    unfold denErr; have := ssErr_nonneg K hS; have := eta32_pos; positivity
  have h21 : 21 * u32 ≤ 1 / 2 := by rw [u32_val]; norm_num
  have hDd : (1 / 2) * D ≤ D - denErr K S D := by nlinarith
  have hDd' : (1 - 21 * u32) * D ≤ D - denErr K S D := by nlinarith
  have hpos : 0 < (1 - 21 * u32) * D := by
    have : 0 < 1 - 21 * u32 := by linarith
    positivity
  unfold rcpErr
  have t1 : εr / (D - denErr K S D) ≤ εr / ((1 - 21 * u32) * D) :=
    div_le_div_of_nonneg_left hεr0 hpos hDd'
  have t2 : denErr K S D / ((D - denErr K S D) * D) ≤ 21 * u32 * D / (((1 - 21 * u32) * D) * D) :=
    div_le_div₀ (by positivity) hd (by positivity) (mul_le_mul_of_nonneg_right hDd' hD0.le)
  have t3 : εr / ((1 - 21 * u32) * D) + 21 * u32 * D / (((1 - 21 * u32) * D) * D) =
      (εr + 21 * u32) / (1 - 21 * u32) / D := by
    field_simp
  have t4 : (εr + 21 * u32) / (1 - 21 * u32) ≤ 26 * u32 := by
    rw [div_le_iff₀ (by linarith)]
    have : εr ≤ 4 * u32 := by rw [u32_val]; unfold docRcpEps at hεr; linarith [show (1:ℝ)/2^22 = 4 * (1/2^24) by norm_num]
    have : 26 * u32 * (21 * u32) ≤ u32 := by
      have : 26 * 21 * u32 ≤ 1 := by rw [u32_val]; norm_num
      nlinarith
    nlinarith
  have t5 : (εr + 21 * u32) / (1 - 21 * u32) / D ≤ 26 * u32 / D :=
    div_le_div_of_nonneg_right t4 hD0.le
  linarith

/-- **RMS-norm kernel output, clean bound** (no weight; `K ≤ 8`, documented `v_rcp_f32`
accuracy, `2⁻¹⁰⁰ ≤ Σ x_j² + eps ≤ 2¹⁰⁰`, `eps ≥ 0`): finite and
`|out - x_c/D| ≤ 2⁻¹⁹ |x_c/D| + 2⁻¹⁵⁰`. -/
theorem rmsNorm_err_simple [hw : HwFp] {εr : ℝ} (hR : RcpAcc hw εr) (hεr : εr ≤ docRcpEps)
    (x : Nat → BitVec 32) (K : Nat) (hK : K ≤ 8) (eps : BitVec 32)
    (hx : ∀ j, j < 2 ^ K → f32Fin (x j)) (heps : f32Fin eps) (heps0 : 0 ≤ f32Val eps)
    (hDlo : 1 / 2 ^ 100 ≤ sumSq x K + f32Val eps) (hDhi : sumSq x K + f32Val eps ≤ 2 ^ 100)
    (c : Nat) (hc : c < 2 ^ K) :
    let out := f32Mul (x c) (hw.rcp (f32Add (butterflyTree .sum (fun j => f32Mul (x j) (x j)) K c) eps))
    f32Fin out ∧
      |f32Val out - f32Val (x c) / (sumSq x K + f32Val eps)| ≤
        1 / 2 ^ 19 * |f32Val (x c) / (sumSq x K + f32Val eps)| + eta32 := by
  intro out
  set S := sumSq x K with hS
  set D := S + f32Val eps with hDdef
  have hS0 : 0 ≤ S := sumSq_nonneg x K
  have hSD : S ≤ D := by linarith
  have hD0 : 0 < D := lt_of_lt_of_le (by positivity) hDlo
  have hu := u32_pos
  have hη := eta32_pos
  have hom : (2 : ℝ) ^ 102 ≤ omega32 := by unfold omega32; norm_num
  have hxj : ∀ j, j < 2 ^ K → f32Val (x j) ^ 2 ≤ S := by
    intro j hj
    exact Finset.single_le_sum (f := fun j => f32Val (x j) ^ 2) (fun _ _ => sq_nonneg _)
      (Finset.mem_range.2 hj)
  have hP := pow_one_add_u32_le hK
  have h2K := two_pow_le_256 hK
  have hP0 : (0 : ℝ) ≤ (1 + u32) ^ K := by positivity
  have hu16 : 16 * u32 ≤ 1 := by rw [u32_val]; norm_num
  have hηs : eta32 ≤ 1 := by rw [eta32_val]; norm_num
  have hsq : ∀ j, j < 2 ^ K → f32Val (x j) ^ 2 ≤ omega32 := fun j hj => by
    have := hxj j hj; nlinarith
  have hRange : (1 + u32) ^ K * ((1 + u32) * S + 2 ^ K * eta32) + 2 ^ K * (1 + u32) ^ K * eta32 ≤
      omega32 := by
    have e1 : (1 + u32) * S + 2 ^ K * eta32 ≤ 2 * 2 ^ 100 + 256 := by nlinarith
    have e2 : (1 + u32) ^ K * ((1 + u32) * S + 2 ^ K * eta32) ≤ 2 * (2 * 2 ^ 100 + 256) :=
      mul_le_mul (by linarith) e1 (by positivity) (by norm_num)
    have e3 : 2 ^ K * (1 + u32) ^ K * eta32 ≤ 256 * 2 * 1 :=
      mul_le_mul (mul_le_mul h2K (by linarith) hP0 (by norm_num)) hηs hη.le (by norm_num)
    have : (2 : ℝ) * (2 * 2 ^ 100 + 256) + 256 * 2 * 1 ≤ 2 ^ 103 := by norm_num
    have : (2 : ℝ) ^ 103 ≤ omega32 := by unfold omega32; norm_num
    linarith
  have hss := ssErr_le hK hS0
  have hden := denErr_le hK hS0 hSD hDlo
  have hrcp := rcpErr_le hK hR.eps_nonneg hεr hS0 hSD hDlo
  have hu21 : 21 * u32 ≤ 1 / 2 := by rw [u32_val]; norm_num
  have hu18 : 18 * u32 * S ≤ 1 / 2 * D := by
    have h1 : 18 * u32 * S ≤ 18 * u32 * D := mul_le_mul_of_nonneg_left hSD (by positivity)
    have h2 : 18 * u32 * D ≤ 1 / 2 * D :=
      mul_le_mul_of_nonneg_right (by rw [u32_val]; norm_num) hD0.le
    linarith
  have h1024 : 1024 * eta32 ≤ 1 / 2 * D := by
    have : (1024 : ℝ) * eta32 ≤ 1 / 2 * (1 / 2 ^ 100) := by rw [eta32_val]; norm_num
    linarith
  have h21D : 21 * u32 * D ≤ 1 / 2 * D := mul_le_mul_of_nonneg_right hu21 hD0.le
  have hDr : S + f32Val eps + ssErr K S ≤ omega32 := by
    have : (2 : ℝ) * 2 ^ 100 ≤ 2 ^ 102 := by norm_num
    linarith
  have hLo : minNormal32 ≤ D - denErr K S D := by
    have : (1 : ℝ) / 2 ^ 126 ≤ 1 / 2 * (1 / 2 ^ 100) := by norm_num
    unfold minNormal32; linarith
  have hHi : D + denErr K S D ≤ 2 ^ 126 := by
    have : (2 : ℝ) * 2 ^ 100 ≤ 2 ^ 126 := by norm_num
    linarith
  -- |x_c| ≤ 2^50 D
  have hxD : |f32Val (x c)| ≤ 2 ^ 50 * D := by
    have hsqx : f32Val (x c) ^ 2 ≤ (2 ^ 50 * D) ^ 2 := by
      have h1 := hxj c hc
      have h2 : (1 : ℝ) ≤ 2 ^ 100 * D := by
        have := mul_le_mul_of_nonneg_left hDlo (by positivity : (0 : ℝ) ≤ 2 ^ 100)
        rwa [mul_one_div_cancel (by positivity)] at this
      have h3 : D * 1 ≤ D * (2 ^ 100 * D) := mul_le_mul_of_nonneg_left h2 hD0.le
      have h4 : (2 ^ 50 * D) ^ 2 = D * (2 ^ 100 * D) := by ring
      linarith
    have := sq_le_sq.1 hsqx
    rwa [abs_of_pos (by positivity : (0 : ℝ) < 2 ^ 50 * D)] at this
  have hd0 : 0 ≤ denErr K S D := by
    unfold denErr; have := ssErr_nonneg K hS0; positivity
  have hrc0 : 0 ≤ rcpErr εr K S D := by
    have : 0 < D - denErr K S D := by linarith
    unfold rcpErr; have := hR.eps_nonneg; positivity
  have hDinv : 0 < D⁻¹ := inv_pos.2 hD0
  have hMul : |f32Val (x c)| * (D⁻¹ + rcpErr εr K S D) ≤ omega32 := by
    have e1 : rcpErr εr K S D ≤ D⁻¹ := by
      refine le_trans hrcp ?_
      rw [div_eq_mul_inv]
      have : 26 * u32 ≤ 1 := by rw [u32_val]; norm_num
      exact le_trans (mul_le_mul_of_nonneg_right this hDinv.le) (le_of_eq (one_mul _))
    have e2 : |f32Val (x c)| * (D⁻¹ + rcpErr εr K S D) ≤ 2 ^ 50 * D * (2 * D⁻¹) :=
      mul_le_mul hxD (by linarith) (by positivity) (by positivity)
    have e3 : 2 ^ 50 * D * (2 * D⁻¹) = 2 ^ 51 := by field_simp
    have : (2 : ℝ) ^ 51 ≤ 2 ^ 102 := by norm_num
    linarith
  obtain ⟨hf, he⟩ := rmsNorm_err hR x K eps hx hsq hRange heps heps0 hDr hLo hHi c hc hMul
  refine ⟨hf, le_trans he ?_⟩
  -- assemble: |x| E + u (|y| + |x| E) + η ≤ 2^-19 |y| + η
  have hy : |f32Val (x c) / D| = |f32Val (x c)| / D := by rw [abs_div, abs_of_pos hD0]
  have hxE : |f32Val (x c)| * rcpErr εr K S D ≤ 26 * u32 * |f32Val (x c) / D| := by
    rw [hy]
    calc |f32Val (x c)| * rcpErr εr K S D ≤ |f32Val (x c)| * (26 * u32 / D) :=
          mul_le_mul_of_nonneg_left hrcp (abs_nonneg _)
      _ = 26 * u32 * (|f32Val (x c)| / D) := by ring
  have hy0 : 0 ≤ |f32Val (x c) / D| := abs_nonneg _
  have h26 : u32 * (26 * u32 * |f32Val (x c) / D|) ≤ u32 * |f32Val (x c) / D| := by
    have : u32 * (26 * u32) ≤ u32 := by
      have : 26 * u32 ≤ 1 := by rw [u32_val]; norm_num
      nlinarith
    have := mul_le_mul_of_nonneg_right this hy0
    linarith [show u32 * (26 * u32 * |f32Val (x c) / D|) = u32 * (26 * u32) * |f32Val (x c) / D| by ring]
  have hB : u32 * (|f32Val (x c) / D| + |f32Val (x c)| * rcpErr εr K S D) ≤
      u32 * |f32Val (x c) / D| + u32 * (26 * u32 * |f32Val (x c) / D|) := by
    have := mul_le_mul_of_nonneg_left hxE hu.le
    linarith [mul_add u32 (|f32Val (x c) / D|) (|f32Val (x c)| * rcpErr εr K S D)]
  have h28 : 28 * u32 * |f32Val (x c) / D| ≤ 1 / 2 ^ 19 * |f32Val (x c) / D| :=
    mul_le_mul_of_nonneg_right (by rw [u32_val]; norm_num) hy0
  rw [← hS, ← hDdef]
  linarith

/-- **Weighted RMS-norm kernel output, clean bound** (`rms_var_norm_128_wg4`, `K = 7`; any
`K ≤ 8`): with additionally `|wt_c| ≤ 2⁶⁰`, finite and
`|out - x_c·wt_c/D| ≤ 2⁻¹⁸ |x_c·wt_c/D| + (2|wt_c| + 1)·2⁻¹⁵⁰`. -/
theorem rmsNormWt_err_simple [hw : HwFp] {εr : ℝ} (hR : RcpAcc hw εr) (hεr : εr ≤ docRcpEps)
    (x : Nat → BitVec 32) (K : Nat) (hK : K ≤ 8) (eps wt : BitVec 32)
    (hx : ∀ j, j < 2 ^ K → f32Fin (x j)) (heps : f32Fin eps) (heps0 : 0 ≤ f32Val eps)
    (hwt : f32Fin wt) (hwt60 : |f32Val wt| ≤ 2 ^ 60)
    (hDlo : 1 / 2 ^ 100 ≤ sumSq x K + f32Val eps) (hDhi : sumSq x K + f32Val eps ≤ 2 ^ 100)
    (c : Nat) (hc : c < 2 ^ K) :
    let out := f32Mul (f32Mul (x c)
      (hw.rcp (f32Add (butterflyTree .sum (fun j => f32Mul (x j) (x j)) K c) eps))) wt
    f32Fin out ∧
      |f32Val out - f32Val (x c) / (sumSq x K + f32Val eps) * f32Val wt| ≤
        1 / 2 ^ 18 * |f32Val (x c) / (sumSq x K + f32Val eps) * f32Val wt| +
          (2 * |f32Val wt| + 1) * eta32 := by
  intro out
  obtain ⟨hf, he⟩ := rmsNorm_err_simple hR hεr x K hK eps hx heps heps0 hDlo hDhi c hc
  set y := f32Val (x c) / (sumSq x K + f32Val eps) with hy
  set E := 1 / 2 ^ 19 * |y| + eta32 with hE
  have hu := u32_pos
  have hη := eta32_pos
  have hy0 := abs_nonneg y
  have hw0 := abs_nonneg (f32Val wt)
  have hD0 : 0 < sumSq x K + f32Val eps := lt_of_lt_of_le (by positivity) hDlo
  -- |y| ≤ 2^50
  have hyb : |y| ≤ 2 ^ 50 := by
    have hS0 := sumSq_nonneg x K
    have hxj : f32Val (x c) ^ 2 ≤ sumSq x K :=
      Finset.single_le_sum (f := fun j => f32Val (x j) ^ 2) (fun _ _ => sq_nonneg _)
        (Finset.mem_range.2 hc)
    set D := sumSq x K + f32Val eps
    have h2 : (1 : ℝ) ≤ 2 ^ 100 * D := by
      have := mul_le_mul_of_nonneg_left hDlo (by positivity : (0 : ℝ) ≤ 2 ^ 100)
      rwa [mul_one_div_cancel (by positivity)] at this
    have hsqx : f32Val (x c) ^ 2 ≤ (2 ^ 50 * D) ^ 2 := by
      have h3 : D * 1 ≤ D * (2 ^ 100 * D) := mul_le_mul_of_nonneg_left h2 hD0.le
      have h4 : (2 ^ 50 * D) ^ 2 = D * (2 ^ 100 * D) := by ring
      linarith
    have hx := sq_le_sq.1 hsqx
    rw [abs_of_pos (by positivity : (0 : ℝ) < 2 ^ 50 * D)] at hx
    rw [hy, abs_div, abs_of_pos hD0, div_le_iff₀ hD0]; exact hx
  have hEb : E ≤ 2 * 2 ^ 50 := by
    have : (1 : ℝ) / 2 ^ 19 * |y| ≤ 2 ^ 50 := by
      have := mul_le_mul_of_nonneg_left hyb (by positivity : (0 : ℝ) ≤ 1 / 2 ^ 19); nlinarith
    have : eta32 ≤ 2 ^ 50 := by rw [eta32_val]; norm_num
    linarith
  have hR2 : (|y| + E) * |f32Val wt| ≤ omega32 := by
    have := mul_le_mul (by linarith : |y| + E ≤ 3 * 2 ^ 50) hwt60 hw0 (by positivity)
    have h2 : (3 : ℝ) * 2 ^ 50 * 2 ^ 60 ≤ omega32 := by unfold omega32; norm_num
    linarith
  have h := epilogue_scale ⟨hf, he⟩ hwt hR2
  refine ⟨h.1, le_trans h.2 ?_⟩
  have hyw : |y * f32Val wt| = |y| * |f32Val wt| := abs_mul _ _
  rw [hyw]
  -- |wt| E + u (|y||wt| + |wt| E) + η ≤ 2^-18 |y||wt| + (2|wt| + 1) η
  have e1 : |f32Val wt| * E = 1 / 2 ^ 19 * (|y| * |f32Val wt|) + |f32Val wt| * eta32 := by
    rw [hE]; ring
  have hyw0 : 0 ≤ |y| * |f32Val wt| := mul_nonneg hy0 hw0
  have e2 : u32 * (|y| * |f32Val wt| + |f32Val wt| * E) ≤
      1 / 2 ^ 23 * (|y| * |f32Val wt|) + |f32Val wt| * eta32 := by
    rw [e1]
    have hu1 : u32 * (1 + 1 / 2 ^ 19) ≤ 1 / 2 ^ 23 := by rw [u32_val]; norm_num
    have : u32 * (|y| * |f32Val wt| + (1 / 2 ^ 19 * (|y| * |f32Val wt|) + |f32Val wt| * eta32)) =
        u32 * (1 + 1 / 2 ^ 19) * (|y| * |f32Val wt|) + u32 * (|f32Val wt| * eta32) := by ring
    rw [this]
    have h1 := mul_le_mul_of_nonneg_right hu1 hyw0
    have h2 : u32 * (|f32Val wt| * eta32) ≤ |f32Val wt| * eta32 := by
      have : u32 ≤ 1 := by rw [u32_val]; norm_num
      exact le_trans (mul_le_mul_of_nonneg_right this (by positivity)) (le_of_eq (one_mul _))
    linarith
  have e3 : 1 / 2 ^ 19 * (|y| * |f32Val wt|) + 1 / 2 ^ 23 * (|y| * |f32Val wt|) ≤
      1 / 2 ^ 18 * (|y| * |f32Val wt|) := by
    have : (1 : ℝ) / 2 ^ 19 + 1 / 2 ^ 23 ≤ 1 / 2 ^ 18 := by norm_num
    nlinarith
  linarith

end OpLean.Numerics
