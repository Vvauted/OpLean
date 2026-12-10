/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Numerics.SoftmaxErr

/-!
# The online-softmax (FlashAttention) recurrence over ℝ (`OpLean.Numerics.OnlineSoftmax`)

**Exact identity.** For scores `s_j` and values `v_j`, the streaming recurrence (base 2)

  `m_{t+1} = max m_t s_{t+1}`,
  `l_{t+1} = l_t · 2^(m_t - m_{t+1}) + 2^(s_{t+1} - m_{t+1})`,
  `o_{t+1} = o_t · 2^(m_t - m_{t+1}) + 2^(s_{t+1} - m_{t+1}) · v_{t+1}`

started from `(s_0, 1, v_0)` satisfies `l_t = Σ_{j≤t} 2^(s_j - m_t)`, `o_t = Σ_{j≤t} 2^(s_j - m_t) v_j`
and hence `o_t / l_t = Σ_{j≤t} softmax₂(s)_j · v_j` (`osm_ratio`).

**Error propagation.** `rescaledRec_err`: if each computed step of a rescaled linear recurrence
`X_{t+1} = a_t X_t + g_t` (`0 ≤ a_t ≤ 1`, the online-softmax rescale factors) has error at most
`c (a_t |X̂_t| + |g_t|) + η`, the accumulated error after `t` steps is at most
`((1+c)^{t+1} - 1) · X̄_t + (t+1)(1+c)^{t+1} η`, where `X̄` is the same recurrence on `|g_t|`
(for `l`, `X̄ = l`; for `o`, `X̄_t = Σ 2^(s_j - m_t) |v_j|`). `osm_output_err` turns the bounds for
`l` and `o` into a bound for the normalised output `ô/l̂`, relative to the weighted mean of `|v|`.
-/

@[expose] public section

namespace OpLean.Numerics

open OpLean.Lang

section Exact

variable (s v : Nat → ℝ)

/-- Running maximum. -/
noncomputable def osmM : Nat → ℝ
  | 0 => s 0
  | t + 1 => max (osmM t) (s (t + 1))

/-- Running (rescaled) denominator. -/
noncomputable def osmL : Nat → ℝ
  | 0 => 1
  | t + 1 => osmL t * (2 : ℝ) ^ (osmM s t - osmM s (t + 1)) + (2 : ℝ) ^ (s (t + 1) - osmM s (t + 1))

/-- Running (rescaled) numerator. -/
noncomputable def osmO : Nat → ℝ
  | 0 => v 0
  | t + 1 => osmO t * (2 : ℝ) ^ (osmM s t - osmM s (t + 1)) +
      (2 : ℝ) ^ (s (t + 1) - osmM s (t + 1)) * v (t + 1)

theorem two_rpow_sub_mul (x y z : ℝ) :
    (2 : ℝ) ^ (x - y) * (2 : ℝ) ^ (y - z) = (2 : ℝ) ^ (x - z) := by
  rw [← Real.rpow_add (by norm_num)]; ring_nf

theorem osmL_eq (t : Nat) :
    osmL s t = ∑ j ∈ Finset.range (t + 1), (2 : ℝ) ^ (s j - osmM s t) := by
  induction t with
  | zero => simp [osmL, osmM]
  | succ t ih =>
    rw [osmL, ih, Finset.sum_range_succ (n := t + 1), Finset.sum_mul]
    congr 1
    exact Finset.sum_congr rfl (fun j _ => two_rpow_sub_mul _ _ _)

theorem osmO_eq (t : Nat) :
    osmO s v t = ∑ j ∈ Finset.range (t + 1), (2 : ℝ) ^ (s j - osmM s t) * v j := by
  induction t with
  | zero => simp [osmO, osmM]
  | succ t ih =>
    rw [osmO, ih, Finset.sum_range_succ (n := t + 1), Finset.sum_mul]
    congr 1
    refine Finset.sum_congr rfl (fun j _ => ?_)
    rw [mul_right_comm, two_rpow_sub_mul]

theorem osmL_pos (t : Nat) : 0 < osmL s t := by
  rw [osmL_eq]
  exact Finset.sum_pos (fun j _ => Real.rpow_pos_of_pos (by norm_num) _) ⟨0, by simp⟩

/-- **Online-softmax identity**: the normalised streaming output equals the softmax-weighted sum. -/
theorem osm_ratio (t : Nat) :
    osmO s v t / osmL s t = ∑ j ∈ Finset.range (t + 1),
      ((2 : ℝ) ^ (s j) / ∑ k ∈ Finset.range (t + 1), (2 : ℝ) ^ (s k)) * v j := by
  rw [osmO_eq, osmL_eq]
  have hM : (0 : ℝ) < (2 : ℝ) ^ (osmM s t) := Real.rpow_pos_of_pos (by norm_num) _
  have hsub : ∀ x, (2 : ℝ) ^ (x - osmM s t) = (2 : ℝ) ^ x * ((2 : ℝ) ^ (osmM s t))⁻¹ := fun x => by
    rw [Real.rpow_sub (by norm_num), div_eq_mul_inv]
  simp only [hsub]
  set Mi := ((2 : ℝ) ^ (osmM s t))⁻¹
  have hMi : Mi ≠ 0 := inv_ne_zero hM.ne'
  have hnum : ∑ x ∈ Finset.range (t + 1), (2 : ℝ) ^ (s x) * Mi * v x =
      (∑ x ∈ Finset.range (t + 1), (2 : ℝ) ^ (s x) * v x) * Mi := by
    rw [Finset.sum_mul]; exact Finset.sum_congr rfl (fun x _ => by ring)
  have hden : ∑ x ∈ Finset.range (t + 1), (2 : ℝ) ^ (s x) * Mi =
      (∑ x ∈ Finset.range (t + 1), (2 : ℝ) ^ (s x)) * Mi := by
    rw [Finset.sum_mul]
  rw [hnum, hden, mul_div_mul_right _ _ hMi, div_eq_mul_inv, Finset.sum_mul]
  exact Finset.sum_congr rfl (fun j _ => by ring)
theorem osmM_ge (t : Nat) : ∀ j, j ≤ t → s j ≤ osmM s t := by
  induction t with
  | zero => intro j hj; have : j = 0 := by omega
            subst this; simp [osmM]
  | succ t ih =>
    intro j hj
    rcases Nat.lt_or_ge j (t + 1) with h | h
    · exact le_trans (ih j (by omega)) (le_max_left _ _)
    · have : j = t + 1 := by omega
      subst this; exact le_max_right _ _

/-- The rescale factors are at most `1`. -/
theorem osm_rescale_le_one (t : Nat) : (2 : ℝ) ^ (osmM s t - osmM s (t + 1)) ≤ 1 :=
  Real.rpow_le_one_of_one_le_of_nonpos (by norm_num) (by simp [osmM])

end Exact

section Perturbation

/-- **Error propagation through a rescaled linear recurrence.** -/
theorem rescaledRec_err (a g X Xbar Xh : Nat → ℝ) (c η : ℝ) (hc : 0 ≤ c) (hη : 0 ≤ η)
    (ha0 : ∀ t, 0 ≤ a t) (ha1 : ∀ t, a t ≤ 1)
    (hX : ∀ t, X (t + 1) = a t * X t + g t) (hXbar : ∀ t, Xbar (t + 1) = a t * Xbar t + |g t|)
    (h0 : |X 0| ≤ Xbar 0) (hh0 : |Xh 0 - X 0| ≤ c * Xbar 0 + η)
    (hstep : ∀ t, |Xh (t + 1) - (a t * Xh t + g t)| ≤ c * (a t * |Xh t| + |g t|) + η) :
    ∀ t, |Xh t - X t| ≤ ((1 + c) ^ (t + 1) - 1) * Xbar t + (t + 1) * (1 + c) ^ (t + 1) * η := by
  have h1c : (1 : ℝ) ≤ 1 + c := by linarith
  have hXX : ∀ t, |X t| ≤ Xbar t := by
    intro t
    induction t with
    | zero => exact h0
    | succ t ih =>
      rw [hX, hXbar]
      have := abs_add_le (a t * X t) (g t)
      rw [abs_mul, abs_of_nonneg (ha0 t)] at this
      nlinarith [ha0 t]
  intro t
  induction t with
  | zero =>
    simp only [zero_add, pow_one, Nat.cast_zero]
    nlinarith [abs_nonneg (X 0)]
  | succ t ih =>
    have hXb0 : 0 ≤ Xbar t := le_trans (abs_nonneg _) (hXX t)
    have hP : (1 : ℝ) ≤ (1 + c) ^ (t + 1) := one_le_pow₀ h1c
    set e := ((1 + c) ^ (t + 1) - 1) * Xbar t + (t + 1) * (1 + c) ^ (t + 1) * η with he
    have hXh : |Xh t| ≤ Xbar t + e := by
      have := abs_sub_abs_le_abs_sub (Xh t) (X t); linarith [hXX t]
    have htri : |Xh (t + 1) - X (t + 1)| ≤
        |Xh (t + 1) - (a t * Xh t + g t)| + a t * |Xh t - X t| := by
      rw [hX]
      have := abs_sub_le (Xh (t + 1)) (a t * Xh t + g t) (a t * X t + g t)
      have e2 : |a t * Xh t + g t - (a t * X t + g t)| = a t * |Xh t - X t| := by
        rw [show a t * Xh t + g t - (a t * X t + g t) = a t * (Xh t - X t) by ring, abs_mul,
          abs_of_nonneg (ha0 t)]
      linarith
    have hs := hstep t
    have h3 : c * (a t * |Xh t| + |g t|) ≤ c * (a t * (Xbar t + e) + |g t|) := by
      apply mul_le_mul_of_nonneg_left _ hc
      nlinarith [ha0 t]
    have h4 : a t * |Xh t - X t| ≤ a t * e := mul_le_mul_of_nonneg_left ih (ha0 t)
    rw [hXbar]
    push_cast
    have hP2 : (1 + c) ^ (t + 1 + 1) = (1 + c) ^ (t + 1) * (1 + c) := pow_succ _ _
    rw [hP2]
    have hae : a t * e ≤ e := by
      have he0 : 0 ≤ e := by
        rw [he]
        have : 0 ≤ ((1 + c) ^ (t + 1) - 1) * Xbar t := mul_nonneg (by linarith) hXb0
        have : 0 ≤ ((t : ℝ) + 1) * (1 + c) ^ (t + 1) * η := by positivity
        linarith
      nlinarith [ha1 t]
    have hcg : c * |g t| ≤ ((1 + c) ^ (t + 1) * (1 + c) - 1) * |g t| := by
      apply mul_le_mul_of_nonneg_right _ (abs_nonneg _); nlinarith
    -- (1+c) a e ≤ ((1+c)^(t+2) - 1 - c) a Xbar + (t+1)(1+c)^(t+2) η
    have hkey : (1 + c) * (a t * e) ≤ ((1 + c) ^ (t + 1) * (1 + c) - 1 - c) * (a t * Xbar t) +
        (t + 1) * ((1 + c) ^ (t + 1) * (1 + c)) * η := by
      rw [he]
      have h5 : (1 + c) * (a t * ((t + 1) * (1 + c) ^ (t + 1) * η)) ≤
          (t + 1) * ((1 + c) ^ (t + 1) * (1 + c)) * η := by
        have : 0 ≤ (t + 1) * ((1 + c) ^ (t + 1) * (1 + c)) * η := by positivity
        nlinarith [ha1 t, ha0 t]
      nlinarith
    have hη2 : η ≤ (1 + c) ^ (t + 1) * (1 + c) * η := le_mul_of_one_le_left hη (by nlinarith)
    nlinarith

/-- **Normalised output error**: from bounds `|ô - o| ≤ Eo` and `|l̂ - l| ≤ El < l`. -/
theorem osm_output_err {o l oh lh Eo El : ℝ} (hl : 0 < l) (hEl : El < l)
    (ho : |oh - o| ≤ Eo) (hlh : |lh - l| ≤ El) :
    |oh / lh - o / l| ≤ Eo / (l - El) + |o| * El / (l * (l - El)) := by
  have hlE : 0 < l - El := by linarith
  have hlh0 : l - El ≤ lh := by have := (abs_le.1 hlh).1; linarith
  have hlhp : 0 < lh := lt_of_lt_of_le hlE hlh0
  have e : oh / lh - o / l = (oh - o) / lh + o * (l - lh) / (l * lh) := by
    field_simp; ring
  rw [e]
  have h1 : |(oh - o) / lh| ≤ Eo / (l - El) := by
    rw [abs_div, abs_of_pos hlhp]
    exact div_le_div₀ (le_trans (abs_nonneg _) ho) ho hlE hlh0
  have h2 : |o * (l - lh) / (l * lh)| ≤ |o| * El / (l * (l - El)) := by
    rw [abs_div, abs_mul, abs_of_pos (mul_pos hl hlhp)]
    apply div_le_div₀ (mul_nonneg (abs_nonneg _) (le_trans (abs_nonneg _) hlh)) _ (mul_pos hl hlE) (mul_le_mul_of_nonneg_left hlh0 hl.le)
    exact mul_le_mul_of_nonneg_left (by rw [abs_sub_comm]; exact hlh) (abs_nonneg _)
  exact le_trans (abs_add_le _ _) (add_le_add h1 h2)

/-- Absolute-value majorant of the numerator: `Σ_{j≤t} 2^(s_j - m_t) |v_j|`. -/
noncomputable def osmObar (s v : Nat → ℝ) (t : Nat) : ℝ := osmO s (fun j => |v j|) t

/-- **Online softmax with per-step rounding.** If the computed running denominator `lh` and
numerator `oh` follow the recurrence with per-step error `c (a|·| + |g|) + η` (and the initial
values within `c · (·) + η`), the normalised output `oh_t / lh_t` is within
`Eo/(l_t - El) + |o_t| El/(l_t (l_t - El))` of the exact softmax-weighted sum, where
`El = ((1+c)^{t+1}-1) l_t + (t+1)(1+c)^{t+1} η` and
`Eo = ((1+c)^{t+1}-1) Ō_t + (t+1)(1+c)^{t+1} η`. -/
theorem osm_err (s v lh oh : Nat → ℝ) (c η : ℝ) (hc : 0 ≤ c) (hη : 0 ≤ η)
    (hl0 : |lh 0 - 1| ≤ c * 1 + η) (ho0 : |oh 0 - v 0| ≤ c * |v 0| + η)
    (hlstep : ∀ t, |lh (t + 1) - ((2 : ℝ) ^ (osmM s t - osmM s (t + 1)) * lh t +
        (2 : ℝ) ^ (s (t + 1) - osmM s (t + 1)))| ≤
      c * ((2 : ℝ) ^ (osmM s t - osmM s (t + 1)) * |lh t| +
        |(2 : ℝ) ^ (s (t + 1) - osmM s (t + 1))|) + η)
    (hostep : ∀ t, |oh (t + 1) - ((2 : ℝ) ^ (osmM s t - osmM s (t + 1)) * oh t +
        (2 : ℝ) ^ (s (t + 1) - osmM s (t + 1)) * v (t + 1))| ≤
      c * ((2 : ℝ) ^ (osmM s t - osmM s (t + 1)) * |oh t| +
        |(2 : ℝ) ^ (s (t + 1) - osmM s (t + 1)) * v (t + 1)|) + η)
    (t : Nat)
    (hsmall : ((1 + c) ^ (t + 1) - 1) * osmL s t + (t + 1) * (1 + c) ^ (t + 1) * η < osmL s t) :
    let El := ((1 + c) ^ (t + 1) - 1) * osmL s t + (t + 1) * (1 + c) ^ (t + 1) * η
    let Eo := ((1 + c) ^ (t + 1) - 1) * osmObar s v t + (t + 1) * (1 + c) ^ (t + 1) * η
    |oh t / lh t - ∑ j ∈ Finset.range (t + 1),
        ((2 : ℝ) ^ (s j) / ∑ k ∈ Finset.range (t + 1), (2 : ℝ) ^ (s k)) * v j| ≤
      Eo / (osmL s t - El) + |osmO s v t| * El / (osmL s t * (osmL s t - El)) := by
  intro El Eo
  have ha0 : ∀ t, (0 : ℝ) ≤ (2 : ℝ) ^ (osmM s t - osmM s (t + 1)) := fun t =>
    (Real.rpow_pos_of_pos (by norm_num) _).le
  have ha1 := osm_rescale_le_one s
  have hL := rescaledRec_err (fun t => (2 : ℝ) ^ (osmM s t - osmM s (t + 1)))
    (fun t => (2 : ℝ) ^ (s (t + 1) - osmM s (t + 1))) (osmL s) (osmL s) lh c η hc hη ha0 ha1
    (fun t => by simp only [osmL]; ring)
    (fun t => by
      simp only [osmL]
      rw [abs_of_pos (Real.rpow_pos_of_pos (by norm_num) _)]; ring)
    (by simp [osmL]) (by simpa [osmL] using hl0) hlstep t
  have hO := rescaledRec_err (fun t => (2 : ℝ) ^ (osmM s t - osmM s (t + 1)))
    (fun t => (2 : ℝ) ^ (s (t + 1) - osmM s (t + 1)) * v (t + 1)) (osmO s v) (osmObar s v) oh c η
    hc hη ha0 ha1
    (fun t => by simp only [osmO]; ring)
    (fun t => by
      simp only [osmObar, osmO]
      rw [abs_mul, abs_of_pos (Real.rpow_pos_of_pos (by norm_num) _)]; ring)
    (by simp [osmObar, osmO]) (by simpa [osmObar, osmO] using ho0) hostep t
  rw [← osm_ratio]
  exact osm_output_err (osmL_pos s t) hsmall hO hL

end Perturbation

end OpLean.Numerics
