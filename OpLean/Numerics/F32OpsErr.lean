/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Numerics.F32Round

/-!
# Error lemmas for the binary32 operations (`OpLean.Numerics.F32OpsErr`)

For finite operands whose exact result `x` satisfies `|x| ≤ omega32`, each of `f32Add`, `f32Sub`,
`f32Mul` and the single-rounding `f32Fma` returns a word `w` with `RoundsTo w x`:
finite, `|val w - x| ≤ u32·|x| + eta32`, `val w = x(1+δ)` with `|δ| ≤ u32` when `|x| ≥ 2⁻¹²⁶`,
and sign-preserving. `f32Max` on finite operands is exact (`f32Max_val`).
-/

@[expose] public section

namespace OpLean.Numerics

open OpLean.Lang

set_option maxRecDepth 100000

/-- `w` is a correctly rounded binary32 encoding of the real `x` (in the error-bound sense):
finite, within `u32·|x| + eta32` of `x`, relative error at most `u32` in the normal range, and
sign-preserving. -/
def RoundsTo (w : BitVec 32) (x : ℝ) : Prop :=
  f32Fin w ∧ |f32Val w - x| ≤ u32 * |x| + eta32 ∧
    (minNormal32 ≤ |x| → ∃ δ : ℝ, |δ| ≤ u32 ∧ f32Val w = x * (1 + δ)) ∧
    (0 ≤ x → 0 ≤ f32Val w) ∧ (x ≤ 0 → f32Val w ≤ 0)

theorem roundsTo_fromDyadic (s : Bool) (sig : Nat) (e : Int) (hx : |dyVal s sig e| ≤ omega32) :
    RoundsTo (f32FromDyadic s sig e) (dyVal s sig e) := by
  obtain ⟨h1, h2, h3, h4⟩ := f32FromDyadic_err s sig e hx
  exact ⟨h1, h2, fun hn => (f32FromDyadic_std s sig e hx hn).2, h3, h4⟩

theorem roundsTo_zero (w : BitVec 32) (hw : f32Fin w) (hv : f32Val w = 0) : RoundsTo w 0 := by
  refine ⟨hw, ?_, fun hn => ?_, fun _ => hv.ge, fun _ => hv.le⟩
  · rw [hv]; simp; exact eta32_pos.le
  · exfalso; simp at hn; rw [minNormal32] at hn; have : (0:ℝ) < 1 / 2 ^ 126 := by positivity
    linarith

theorem roundsTo_congr {w : BitVec 32} {x y : ℝ} (h : RoundsTo w x) (hxy : x = y) : RoundsTo w y := hxy ▸ h

theorem f32Fin_notNan {w : BitVec 32} (h : f32Fin w) : f32IsNan w = false := by
  unfold f32Fin at h; simp [f32IsNan, h]
theorem f32Fin_notInf {w : BitVec 32} (h : f32Fin w) : f32IsInf w = false := by
  unfold f32Fin at h; simp [f32IsInf, h]

theorem sgnR_xor (a b : Bool) : sgnR (xor a b) = sgnR a * sgnR b := by
  cases a <;> cases b <;> simp [sgnR]

theorem dyVal_mul (sa sb : Bool) (ma mb : Nat) (ea eb : Int) :
    dyVal (xor sa sb) (ma * mb) (ea + eb) = dyVal sa ma ea * dyVal sb mb eb := by
  unfold dyVal; rw [sgnR_xor, ← zp_add]; push_cast; ring

theorem f32Val_eq_dy (w : BitVec 32) : f32Val w = dyVal (f32ToDyadic w).1 (f32ToDyadic w).2.1 (f32ToDyadic w).2.2 := rfl

theorem dyVal_zero (s : Bool) (e : Int) : dyVal s 0 e = 0 := by simp [dyVal]

theorem f32Mul_roundsTo (a b : BitVec 32) (ha : f32Fin a) (hb : f32Fin b)
    (hr : |f32Val a * f32Val b| ≤ omega32) : RoundsTo (f32Mul a b) (f32Val a * f32Val b) := by
  rw [f32Val_eq_dy a, f32Val_eq_dy b] at hr ⊢
  unfold f32Mul
  simp only [f32Fin_notNan ha, f32Fin_notNan hb, f32Fin_notInf ha, f32Fin_notInf hb, Bool.or_false,
    Bool.false_eq_true, ite_false]
  rcases hA : f32ToDyadic a with ⟨sa, siga, ea⟩
  rcases hB : f32ToDyadic b with ⟨sb, sigb, eb⟩
  rw [hA, hB] at hr
  simp only [Bool.or_eq_true, beq_iff_eq] at hr ⊢
  by_cases h0 : siga = 0 ∨ sigb = 0
  · have hz : dyVal sa siga ea * dyVal sb sigb eb = 0 := by
      rcases h0 with h0 | h0 <;> simp [h0, dyVal_zero]
    rw [if_pos h0, hz]
    split
    · exact roundsTo_zero _ f32Fin_negZero (by simp)
    · exact roundsTo_zero _ f32Fin_zero (by simp)
  · rw [if_neg h0, ← dyVal_mul]
    rw [← dyVal_mul] at hr
    exact roundsTo_fromDyadic _ _ _ hr

theorem dyVal_align (s : Bool) (sig : Nat) (e m : Int) (h : m ≤ e) :
    dyVal s (sig <<< (e - m).toNat) m = dyVal s sig e := by
  unfold dyVal; congr 1
  rw [Nat.shiftLeft_eq]; push_cast
  rw [mul_assoc, pow_eq_zp, zp_add]; congr 2; omega

theorem sgnR_ne {a b : Bool} (h : ¬ a = b) : sgnR b = - sgnR a := by
  cases a <;> cases b <;> simp_all [sgnR]

theorem f32DyadicSum_roundsTo (sa : Bool) (siga : Nat) (ea : Int) (sb : Bool) (sigb : Nat) (eb : Int)
    (hr : |dyVal sa siga ea + dyVal sb sigb eb| ≤ omega32) :
    RoundsTo (f32DyadicSum sa siga ea sb sigb eb) (dyVal sa siga ea + dyVal sb sigb eb) := by
  unfold f32DyadicSum
  simp only [Bool.and_eq_true, beq_iff_eq]
  by_cases h00 : siga = 0 ∧ sigb = 0
  · rw [if_pos h00, h00.1, h00.2, dyVal_zero, dyVal_zero, add_zero]
    split
    · exact roundsTo_zero _ f32Fin_negZero (by simp)
    · exact roundsTo_zero _ f32Fin_zero (by simp)
  rw [if_neg h00]
  by_cases ha0 : siga = 0
  · rw [if_pos ha0]; rw [ha0, dyVal_zero, zero_add] at hr ⊢
    exact roundsTo_fromDyadic _ _ _ hr
  rw [if_neg ha0]
  by_cases hb0 : sigb = 0
  · rw [if_pos hb0]; rw [hb0, dyVal_zero, add_zero] at hr ⊢
    exact roundsTo_fromDyadic _ _ _ hr
  rw [if_neg hb0]
  rw [← dyVal_align sa siga ea (min ea eb) (min_le_left _ _),
    ← dyVal_align sb sigb eb (min ea eb) (min_le_right _ _)] at hr ⊢
  generalize siga <<< (ea - min ea eb).toNat = A at hr ⊢
  generalize sigb <<< (eb - min ea eb).toNat = B at hr ⊢
  generalize min ea eb = m at hr ⊢
  by_cases hs : sa = sb
  · rw [if_pos hs]; subst hs
    have : dyVal sa A m + dyVal sa B m = dyVal sa (A + B) m := by unfold dyVal; push_cast; ring
    rw [this] at hr ⊢
    exact roundsTo_fromDyadic _ _ _ hr
  rw [if_neg hs]
  have hsb := sgnR_ne hs
  by_cases hAB : A = B
  · rw [if_pos hAB]; subst hAB
    have : dyVal sa A m + dyVal sb A m = 0 := by unfold dyVal; rw [hsb]; ring
    rw [this]; exact roundsTo_zero _ f32Fin_zero (by simp)
  rw [if_neg hAB]
  by_cases hgt : A > B
  · rw [if_pos hgt]
    have : dyVal sa A m + dyVal sb B m = dyVal sa (A - B) m := by
      unfold dyVal; rw [hsb, Nat.cast_sub hgt.le]; ring
    rw [this] at hr ⊢
    exact roundsTo_fromDyadic _ _ _ hr
  · rw [if_neg hgt]
    have hle : A ≤ B := by omega
    have : dyVal sa A m + dyVal sb B m = dyVal sb (B - A) m := by
      unfold dyVal; rw [hsb, Nat.cast_sub hle]; ring
    rw [this] at hr ⊢
    exact roundsTo_fromDyadic _ _ _ hr

theorem f32Add_eq_dyadicSum (a b : BitVec 32) (ha : f32Fin a) (hb : f32Fin b) :
    f32Add a b = f32DyadicSum (f32ToDyadic a).1 (f32ToDyadic a).2.1 (f32ToDyadic a).2.2
      (f32ToDyadic b).1 (f32ToDyadic b).2.1 (f32ToDyadic b).2.2 := by
  unfold f32Add
  simp only [f32Fin_notNan ha, f32Fin_notNan hb, f32Fin_notInf ha, f32Fin_notInf hb, Bool.or_false,
    Bool.and_false, Bool.false_eq_true, ite_false]
  rcases f32ToDyadic a with ⟨sa, siga, ea⟩
  rcases f32ToDyadic b with ⟨sb, sigb, eb⟩
  rfl

theorem f32Add_roundsTo (a b : BitVec 32) (ha : f32Fin a) (hb : f32Fin b)
    (hr : |f32Val a + f32Val b| ≤ omega32) : RoundsTo (f32Add a b) (f32Val a + f32Val b) := by
  rw [f32Add_eq_dyadicSum a b ha hb]
  exact f32DyadicSum_roundsTo _ _ _ _ _ _ hr

theorem f32Fma_roundsTo (a b c : BitVec 32) (ha : f32Fin a) (hb : f32Fin b) (hc : f32Fin c)
    (hr : |f32Val a * f32Val b + f32Val c| ≤ omega32) :
    RoundsTo (f32Fma a b c) (f32Val a * f32Val b + f32Val c) := by
  unfold f32Fma
  simp only [f32Fin_notNan ha, f32Fin_notNan hb, f32Fin_notNan hc, f32Fin_notInf ha,
    f32Fin_notInf hb, f32Fin_notInf hc, Bool.or_false, Bool.and_false, Bool.false_and,
    Bool.false_eq_true, ite_false]
  rw [f32Val_eq_dy a, f32Val_eq_dy b, f32Val_eq_dy c, ← dyVal_mul] at hr ⊢
  exact f32DyadicSum_roundsTo _ _ _ _ _ _ hr
theorem xor_sign_nat (s r : Nat) (hr : r < 2 ^ 31) (hs : s < 2) :
    (2 ^ 31 * s + r) ^^^ 2 ^ 31 = 2 ^ 31 * (1 - s) + r := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_xor, Nat.testBit_two_pow_mul_add _ hr, Nat.testBit_two_pow_mul_add _ hr,
    Nat.testBit_two_pow]
  by_cases hi : i < 31
  · have : decide (31 = i) = false := by simp; omega
    simp [hi, this]
  · simp only [hi, ite_false]
    rcases Nat.lt_or_ge s 1 with h | h
    · have h0 : s = 0 := by omega
      subst h0; by_cases h31' : i = 31
      · subst h31'; simp
      · rw [decide_eq_false (by omega), Nat.testBit_lt_two_pow (Nat.one_lt_two_pow (by omega))]; simp
    · have h0 : s = 1 := by omega
      subst h0; by_cases h31' : i = 31
      · subst h31'; simp
      · rw [decide_eq_false (by omega), Nat.testBit_lt_two_pow (Nat.one_lt_two_pow (by omega))]; simp

theorem toNat_xor_sign (b : BitVec 32) :
    (b ^^^ 0x80000000#32).toNat = 2 ^ 31 * (1 - b.toNat / 2 ^ 31) + b.toNat % 2 ^ 31 := by
  have hb := b.isLt
  have hdec : b.toNat = 2 ^ 31 * (b.toNat / 2 ^ 31) + b.toNat % 2 ^ 31 := by omega
  have h31 : (0x80000000#32).toNat = 2 ^ 31 := by decide
  rw [BitVec.toNat_xor, h31]
  conv => lhs; rw [hdec]
  exact xor_sign_nat _ _ (Nat.mod_lt _ (by norm_num)) (by omega)

theorem f32ToDyadic_negBit (b : BitVec 32) :
    f32ToDyadic (b ^^^ 0x80000000#32) = (!(f32ToDyadic b).1, (f32ToDyadic b).2.1, (f32ToDyadic b).2.2) := by
  have hb := b.isLt
  unfold f32ToDyadic
  rw [toNat_xor_sign]
  simp only [Nat.shiftRight_eq_div_pow]
  have h1 : (2 ^ 31 * (1 - b.toNat / 2 ^ 31) + b.toNat % 2 ^ 31) / 2 ^ 23 % 256 = b.toNat / 2 ^ 23 % 256 := by omega
  have h2 : (2 ^ 31 * (1 - b.toNat / 2 ^ 31) + b.toNat % 2 ^ 31) % 2 ^ 23 = b.toNat % 2 ^ 23 := by omega
  have h3 : decide (2 ^ 31 ≤ 2 ^ 31 * (1 - b.toNat / 2 ^ 31) + b.toNat % 2 ^ 31) = !decide (2 ^ 31 ≤ b.toNat) := by
    by_cases h : 2 ^ 31 ≤ b.toNat
    · simp only [h, decide_true, Bool.not_true, decide_eq_false_iff_not]; omega
    · simp only [h, decide_false, Bool.not_false, decide_eq_true_eq]; omega
  rw [h1, h2, h3]
  split <;> rfl

theorem f32Fin_negBit (b : BitVec 32) (hb : f32Fin b) : f32Fin (b ^^^ 0x80000000#32) := by
  have := b.isLt
  unfold f32Fin at *
  rw [toNat_xor_sign, Nat.shiftRight_eq_div_pow] at *
  omega

theorem f32Val_negBit (b : BitVec 32) : f32Val (b ^^^ 0x80000000#32) = - f32Val b := by
  unfold f32Val; rw [f32ToDyadic_negBit]; unfold dyVal sgnR
  cases (f32ToDyadic b).1 <;> simp
noncomputable def magVal (m : Nat) : ℝ :=
  if m / 2 ^ 23 = 0 then ((m % 2 ^ 23 : ℕ) : ℝ) * 2 ^ (-149 : ℤ)
  else ((2 ^ 23 + m % 2 ^ 23 : ℕ) : ℝ) * 2 ^ (((m / 2 ^ 23 : ℕ) : ℤ) - 150)

theorem magVal_nonneg (m : Nat) : 0 ≤ magVal m := by
  unfold magVal; split <;> positivity

theorem magVal_zero : magVal 0 = 0 := by simp [magVal]

theorem f32Val_sign_mag (w : BitVec 32) :
    f32Val w = sgnR (decide (2 ^ 31 ≤ w.toNat)) * magVal (w.toNat % 2 ^ 31) := by
  have hw := w.isLt
  unfold f32Val f32ToDyadic magVal dyVal
  simp only [Nat.shiftRight_eq_div_pow]
  have h1 : w.toNat / 2 ^ 23 % 256 = w.toNat % 2 ^ 31 / 2 ^ 23 := by omega
  have h2 : w.toNat % 2 ^ 23 = w.toNat % 2 ^ 31 % 2 ^ 23 := by omega
  rw [h1, h2]
  split <;> simp_all

theorem magVal_lt_upper (m : Nat) :
    magVal m < 2 ^ (((m / 2 ^ 23 : ℕ) : ℤ) - 126) := by
  unfold magVal
  have hf : m % 2 ^ 23 < 2 ^ 23 := Nat.mod_lt _ (by norm_num)
  split_ifs with h
  · rw [show ((m / 2 ^ 23 : ℕ) : ℤ) - 126 = -126 by omega]
    have : ((m % 2 ^ 23 : ℕ) : ℝ) < 2 ^ (23 : ℤ) := by
      calc ((m % 2 ^ 23 : ℕ) : ℝ) < (2 : ℝ) ^ 23 := by exact_mod_cast hf
        _ = 2 ^ (23 : ℤ) := by norm_num
    have h2 : (2 : ℝ) ^ (23 : ℤ) * 2 ^ (-149 : ℤ) = 2 ^ (-126 : ℤ) := by rw [zp_add]; norm_num
    rw [← h2]
    exact mul_lt_mul_of_pos_right this (zp_pos _)
  · have : ((2 ^ 23 + m % 2 ^ 23 : ℕ) : ℝ) < 2 ^ (24 : ℤ) := by
      calc ((2 ^ 23 + m % 2 ^ 23 : ℕ) : ℝ) < (2 : ℝ) ^ 24 := by
            exact_mod_cast (by omega : 2 ^ 23 + m % 2 ^ 23 < 2 ^ 24)
        _ = 2 ^ (24 : ℤ) := by norm_num
    calc ((2 ^ 23 + m % 2 ^ 23 : ℕ) : ℝ) * 2 ^ (((m / 2 ^ 23 : ℕ) : ℤ) - 150)
        < 2 ^ (24 : ℤ) * 2 ^ (((m / 2 ^ 23 : ℕ) : ℤ) - 150) := mul_lt_mul_of_pos_right this (zp_pos _)
      _ = _ := by rw [zp_add]; apply zp_congr; omega

theorem magVal_ge_lower (m : Nat) (h : m / 2 ^ 23 ≠ 0) :
    (2 : ℝ) ^ (((m / 2 ^ 23 : ℕ) : ℤ) - 127) ≤ magVal m := by
  unfold magVal
  rw [if_neg h]
  have : (2 : ℝ) ^ (23 : ℤ) ≤ ((2 ^ 23 + m % 2 ^ 23 : ℕ) : ℝ) := by
    calc (2 : ℝ) ^ (23 : ℤ) = (2 : ℝ) ^ 23 := by norm_num
      _ ≤ _ := by exact_mod_cast (by omega : 2 ^ 23 ≤ 2 ^ 23 + m % 2 ^ 23)
  calc (2 : ℝ) ^ (((m / 2 ^ 23 : ℕ) : ℤ) - 127) = 2 ^ (23 : ℤ) * 2 ^ (((m / 2 ^ 23 : ℕ) : ℤ) - 150) := by
        rw [zp_add]; apply zp_congr; omega
    _ ≤ _ := mul_le_mul_of_nonneg_right this (zp_pos _).le

theorem magVal_mono {m m' : Nat} (h : m ≤ m') : magVal m ≤ magVal m' := by
  have hE : m / 2 ^ 23 ≤ m' / 2 ^ 23 := Nat.div_le_div_right h
  rcases Nat.lt_or_ge (m / 2 ^ 23) (m' / 2 ^ 23) with hlt | hge
  · have h1 := magVal_lt_upper m
    have h2 := magVal_ge_lower m' (by omega)
    have h3 : (2 : ℝ) ^ (((m / 2 ^ 23 : ℕ) : ℤ) - 126) ≤ 2 ^ (((m' / 2 ^ 23 : ℕ) : ℤ) - 127) :=
      zp_le (by omega)
    linarith
  · have heq : m / 2 ^ 23 = m' / 2 ^ 23 := le_antisymm hE hge
    have hF : m % 2 ^ 23 ≤ m' % 2 ^ 23 := by omega
    unfold magVal
    rw [heq]
    split_ifs
    · exact mul_le_mul_of_nonneg_right (by exact_mod_cast hF) (zp_pos _).le
    · exact mul_le_mul_of_nonneg_right
        (by exact_mod_cast (by omega : 2 ^ 23 + m % 2 ^ 23 ≤ 2 ^ 23 + m' % 2 ^ 23)) (zp_pos _).le

theorem f32Fin_notSNan {w : BitVec 32} (h : f32Fin w) : f32IsSNan w = false := by
  simp [f32IsSNan, f32Fin_notNan h]

theorem f32Sign_eq (w : BitVec 32) : f32Sign w = decide (2 ^ 31 ≤ w.toNat) := by
  have := w.isLt
  unfold f32Sign
  rw [Nat.shiftRight_eq_div_pow]
  by_cases h : 2 ^ 31 ≤ w.toNat
  · simp only [h, decide_true]; simp; omega
  · simp only [h, decide_false]; simp; omega

/-- `f32Max` on finite operands returns a finite word whose value is the real maximum. -/
theorem f32Max_val (a b : BitVec 32) (ha : f32Fin a) (hb : f32Fin b) :
    f32Fin (f32Max a b) ∧ f32Val (f32Max a b) = max (f32Val a) (f32Val b) := by
  unfold f32Max
  simp only [f32Fin_notSNan ha, f32Fin_notSNan hb, f32Fin_notNan ha, f32Fin_notNan hb,
    Bool.false_eq_true, ite_false, f32Sign_eq]
  have hva := f32Val_sign_mag a
  have hvb := f32Val_sign_mag b
  have hma := magVal_nonneg (a.toNat % 2 ^ 31)
  have hmb := magVal_nonneg (b.toNat % 2 ^ 31)
  generalize decide (2 ^ 31 ≤ a.toNat) = sa at hva ⊢
  generalize decide (2 ^ 31 ≤ b.toNat) = sb at hvb ⊢
  simp only [Bool.and_eq_true, beq_iff_eq, bne_iff_ne, ne_eq, Bool.not_eq_true']
  by_cases h00 : a.toNat % 2 ^ 31 = 0 ∧ b.toNat % 2 ^ 31 = 0
  · rw [if_pos h00, hva, hvb, h00.1, h00.2, magVal_zero]
    simp only [mul_zero, max_self]
    split
    · exact ⟨f32Fin_negZero, by simp⟩
    · exact ⟨f32Fin_zero, by simp⟩
  rw [if_neg h00]
  cases sa <;> cases sb <;> simp only [sgnR, ite_true, ite_false, Bool.false_eq_true, one_mul,
      neg_one_mul, not_true_eq_false, not_false_eq_true, Bool.true_eq_false] at hva hvb ⊢
  · split_ifs with hm
    · exact ⟨ha, by rw [hva, hvb]; exact (max_eq_left (magVal_mono hm)).symm⟩
    · exact ⟨hb, by rw [hva, hvb]; exact (max_eq_right
        (magVal_mono (m := a.toNat % 2 ^ 31) (m' := b.toNat % 2 ^ 31) (by omega))).symm⟩
  · exact ⟨ha, by rw [hva, hvb]; exact (max_eq_left (by linarith)).symm⟩
  · exact ⟨hb, by rw [hva, hvb]; exact (max_eq_right (by linarith)).symm⟩
  · split_ifs with hm
    · exact ⟨ha, by rw [hva, hvb]; exact (max_eq_left (neg_le_neg (magVal_mono hm))).symm⟩
    · exact ⟨hb, by rw [hva, hvb]; exact (max_eq_right (neg_le_neg
        (magVal_mono (m := b.toNat % 2 ^ 31) (m' := a.toNat % 2 ^ 31) (by omega)))).symm⟩

theorem f32Sub_roundsTo (a b : BitVec 32) (ha : f32Fin a) (hb : f32Fin b)
    (hr : |f32Val a - f32Val b| ≤ omega32) : RoundsTo (f32Sub a b) (f32Val a - f32Val b) := by
  unfold f32Sub
  have h := f32Add_roundsTo a (b ^^^ 0x80000000#32) ha (f32Fin_negBit b hb)
    (by rw [f32Val_negBit, ← sub_eq_add_neg]; exact hr)
  rw [f32Val_negBit, ← sub_eq_add_neg] at h
  exact h

theorem natToF32Bits_one : natToF32Bits 1 = 0x3F800000#32 := by decide
theorem f32Val_one : f32Val 0x3F800000#32 = 1 := by
  have : f32ToDyadic 0x3F800000#32 = (false, 2 ^ 23, -23) := by decide +kernel
  unfold f32Val; rw [this]; unfold dyVal sgnR
  simp only [Bool.false_eq_true, ite_false, one_mul]
  push_cast; rw [zpow_neg]; norm_num
theorem f32Val_natToF32Bits_one : f32Val (natToF32Bits 1) = 1 := by
  rw [natToF32Bits_one, f32Val_one]
theorem f32Fin_natToF32Bits_one : f32Fin (natToF32Bits 1) := by decide

/-- Error bound read off `RoundsTo`. -/
theorem RoundsTo.err {w : BitVec 32} {x : ℝ} (h : RoundsTo w x) :
    |f32Val w - x| ≤ u32 * |x| + eta32 := h.2.1

/-- Finiteness read off `RoundsTo`. -/
theorem RoundsTo.fin {w : BitVec 32} {x : ℝ} (h : RoundsTo w x) : f32Fin w := h.1

/-- Magnitude bound read off `RoundsTo`. -/
theorem RoundsTo.abs_le {w : BitVec 32} {x : ℝ} (h : RoundsTo w x) :
    |f32Val w| ≤ (1 + u32) * |x| + eta32 := by
  have := h.err
  have h2 : |f32Val w| ≤ |f32Val w - x| + |x| := by
    have := abs_sub_abs_le_abs_sub (f32Val w) x; linarith
  linarith

end OpLean.Numerics
