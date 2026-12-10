/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Numerics.F32Real

/-!
# The binary32 rounding lemma (`OpLean.Numerics.F32Round`)

`f32FromDyadic s sig e` (the single round-to-nearest-even step behind `f32Add`, `f32Mul`, `f32Fma`
and `f32Rcp` in `OpLean.Lang.BitVecMachineSem`) satisfies, for every exact value
`x = (-1)^s · sig · 2^e` with `|x| ≤ omega32`:

* the result is finite, has the sign of `x` (or is a zero), and
* `|fl(x) - x| ≤ u32 · |x| + eta32` (additive underflow term), and
* if `|x| ≥ 2⁻¹²⁶` (normal range) then `fl(x) = x (1 + δ)` with `|δ| ≤ u32 = 2⁻²⁴`
  (the standard model).
-/

@[expose] public section

namespace OpLean.Numerics

open OpLean.Lang

-- ---------------------------------------------------------------------------
-- Integer core of round-to-nearest-even
-- ---------------------------------------------------------------------------

/-- Round-up decision of RNE when dropping `sh` low bits of `sig`. -/
def rneUp (sig sh : Nat) : Bool :=
  decide (sig % 2 ^ sh > 2 ^ (sh - 1) ∨ sig % 2 ^ sh = 2 ^ (sh - 1) ∧ sig >>> sh % 2 = 1)

/-- Rounded significand. -/
def rneRound (sig sh : Nat) (up : Bool) : Nat := if up = true then sig >>> sh + 1 else sig >>> sh

theorem rne_nat (sig sh : Nat) (hsh : 1 ≤ sh) :
    rneRound sig sh (rneUp sig sh) * 2 ^ sh ≤ sig + 2 ^ (sh - 1) ∧
      sig ≤ rneRound sig sh (rneUp sig sh) * 2 ^ sh + 2 ^ (sh - 1) := by
  have hP : 2 ^ sh = 2 * 2 ^ (sh - 1) := by
    rw [← Nat.pow_succ']; congr 1; omega
  have hdm := Nat.div_add_mod sig (2 ^ sh)
  have hlt := Nat.mod_lt sig (Nat.two_pow_pos sh)
  unfold rneRound rneUp
  rw [Nat.shiftRight_eq_div_pow]
  generalize sig / 2 ^ sh = q at *
  generalize sig % 2 ^ sh = r at *
  rw [hP] at hdm hlt ⊢
  generalize 2 ^ (sh - 1) = h at *
  have e1 : (q + 1) * (2 * h) = 2 * (h * q) + 2 * h := by ring
  have e2 : q * (2 * h) = 2 * (h * q) := by ring
  have e3 : 2 * h * q = 2 * (h * q) := by ring
  rw [e3] at hdm
  by_cases hc : r > h ∨ (r = h ∧ q % 2 = 1)
  · simp only [hc, decide_true, ite_true]; rw [e1]
    generalize h * q = X at *
    omega
  · simp only [hc, decide_false, Bool.false_eq_true, ite_false]; rw [e2]
    generalize h * q = X at *
    omega

theorem rneRound_ge (sig sh : Nat) (up : Bool) : sig / 2 ^ sh ≤ rneRound sig sh up := by
  unfold rneRound; rw [Nat.shiftRight_eq_div_pow]; split <;> omega

theorem rneRound_le (sig sh : Nat) (up : Bool) : rneRound sig sh up ≤ sig / 2 ^ sh + 1 := by
  unfold rneRound; rw [Nat.shiftRight_eq_div_pow]; split <;> omega

theorem rne_real (sig sh : Nat) (hsh : 1 ≤ sh) :
    |((rneRound sig sh (rneUp sig sh) : Nat) : ℝ) * 2 ^ sh - sig| ≤ 2 ^ (sh - 1) := by
  obtain ⟨h1, h2⟩ := rne_nat sig sh hsh
  have h1' : ((rneRound sig sh (rneUp sig sh) : Nat) : ℝ) * 2 ^ sh ≤ sig + 2 ^ (sh - 1) := by
    exact_mod_cast h1
  have h2' : (sig : ℝ) ≤ ((rneRound sig sh (rneUp sig sh) : Nat) : ℝ) * 2 ^ sh + 2 ^ (sh - 1) := by
    exact_mod_cast h2
  rw [abs_le]; constructor <;> linarith

-- ---------------------------------------------------------------------------
-- Power-of-two helpers
-- ---------------------------------------------------------------------------

theorem zp_add (a b : ℤ) : (2 : ℝ) ^ a * 2 ^ b = 2 ^ (a + b) := (zpow_add₀ two_ne_zero a b).symm
theorem pow_eq_zp (n : ℕ) : (2 : ℝ) ^ n = 2 ^ (n : ℤ) := (zpow_natCast 2 n).symm
theorem zp_congr {a b : ℤ} (h : a = b) : (2 : ℝ) ^ a = 2 ^ b := by rw [h]
theorem zp_le {a b : ℤ} (h : a ≤ b) : (2 : ℝ) ^ a ≤ 2 ^ b := zpow_le_zpow_right₀ (by norm_num) h
theorem zp_lt {a b : ℤ} (h : a < b) : (2 : ℝ) ^ a < 2 ^ b := zpow_lt_zpow_right₀ (by norm_num) h
theorem zp_pos (a : ℤ) : (0 : ℝ) < 2 ^ a := zpow_pos (by norm_num) a

-- ---------------------------------------------------------------------------
-- The rounding lemma
-- ---------------------------------------------------------------------------

/-- Conclusion shape of the rounding lemma: the result is finite with value `sgn · R`, `R ≥ 0`,
`R` within `u32 · X + eta32` of the exact magnitude `X`, and within `u32 · X` if `X` is normal. -/
def RoundSpec (s : Bool) (w : BitVec 32) (X : ℝ) : Prop :=
  f32Fin w ∧ ∃ R : ℝ, 0 ≤ R ∧ f32Val w = sgnR s * R ∧ |R - X| ≤ u32 * X + eta32 ∧
    (minNormal32 ≤ X → |R - X| ≤ u32 * X)

private theorem roundSpec_exact {s : Bool} {w : BitVec 32} {X : ℝ} (hw : f32Fin w) (hX : 0 ≤ X)
    (hv : f32Val w = sgnR s * X) : RoundSpec s w X :=
  ⟨hw, X, hX, hv, by simp only [sub_self, abs_zero]; have := u32_pos; have := eta32_pos; positivity,
    fun _ => by simp only [sub_self, abs_zero]; have := u32_pos; positivity⟩

theorem f32FromDyadic_roundSpec (s : Bool) (sig : Nat) (e : Int)
    (hx : (sig : ℝ) * 2 ^ e ≤ omega32) :
    RoundSpec s (f32FromDyadic s sig e) ((sig : ℝ) * 2 ^ e) := by
  have hX0 : (0 : ℝ) ≤ (sig : ℝ) * 2 ^ e := by positivity
  by_cases h0 : sig = 0
  · subst h0
    have : f32FromDyadic s 0 e = 0#32 := by simp [f32FromDyadic]
    rw [this]
    exact roundSpec_exact f32Fin_zero hX0 (by simp)
  set k := sig.log2 with hk
  have hk1 : 2 ^ k ≤ sig := Nat.log2_self_le h0
  have hk2 : sig < 2 ^ (k + 1) := Nat.lt_log2_self
  have hkR1 : (2 : ℝ) ^ (k : ℤ) ≤ sig := by rw [← pow_eq_zp]; exact_mod_cast hk1
  have hkR2 : (sig : ℝ) < 2 ^ ((k : ℤ) + 1) := by
    have : (sig : ℝ) < 2 ^ (k + 1) := by exact_mod_cast hk2
    rw [pow_eq_zp] at this; push_cast at this; exact this
  have hXlo : (2 : ℝ) ^ ((k : ℤ) + e) ≤ (sig : ℝ) * 2 ^ e := by
    rw [← zp_add]; exact mul_le_mul_of_nonneg_right hkR1 (zp_pos e).le
  have hXhi : (sig : ℝ) * 2 ^ e < 2 ^ ((k : ℤ) + 1 + e) := by
    rw [← zp_add]; exact mul_lt_mul_of_pos_right hkR2 (zp_pos e)
  have hom : omega32 < 2 ^ (128 : ℤ) := by unfold omega32; norm_num
  unfold f32FromDyadic
  simp only [beq_iff_eq, h0, ite_false, ← rneUp.eq_1, ← rneRound.eq_1]
  rw [← hk]
  by_cases hB : 255 ≤ e + (k : ℤ) + 127
  · exfalso
    have : (2 : ℝ) ^ (128 : ℤ) ≤ 2 ^ ((k : ℤ) + e) := zp_le (by omega)
    linarith
  rw [if_neg hB]
  by_cases hL : e + (k : ℤ) + 127 ≤ 0
  · rw [if_pos hL]
    have hnorm : (sig : ℝ) * 2 ^ e < minNormal32 := by
      rw [minNormal32_eq_zpow]; exact hXhi.trans_le (zp_le (by omega))
    by_cases hC : e ≤ -149
    · rw [if_pos hC]
      set sh := (-149 - e).toNat with hsh
      have hshZ : (sh : ℤ) = -149 - e := by omega
      set r := rneRound sig sh (if sh = 0 then false else rneUp sig sh) with hr
      have hrle : r ≤ sig / 2 ^ sh + 1 := rneRound_le _ _ _
      have hq : sig / 2 ^ sh < 2 ^ 23 := by
        rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos sh), ← Nat.pow_add]
        exact lt_of_lt_of_le hk2 (Nat.pow_le_pow_right (by norm_num) (by omega))
      have hr24 : r < 2 ^ 24 := by omega
      -- the value of the result is `r · 2^-149`
      have hval : f32Fin (if r = 0 then (if s = true then 2147483648#32 else 0#32)
            else if r ≥ 2 ^ 23 then packF32Fields s 1 (r - 2 ^ 23) else packF32Fields s 0 r) ∧
          f32Val (if r = 0 then (if s = true then 2147483648#32 else 0#32)
            else if r ≥ 2 ^ 23 then packF32Fields s 1 (r - 2 ^ 23) else packF32Fields s 0 r) =
            sgnR s * ((r : ℝ) * 2 ^ (-149 : ℤ)) := by
        by_cases hr0 : r = 0
        · rw [if_pos hr0]; rw [hr0]
          cases s
          · simp [f32Fin_zero]
          · simp only [ite_true]; exact ⟨f32Fin_negZero, by simp⟩
        · rw [if_neg hr0]
          exact ⟨f32Fin_pack_sub s r hr24, f32Val_pack_sub s r hr24⟩
      refine ⟨hval.1, (r : ℝ) * 2 ^ (-149 : ℤ), by positivity, hval.2, ?_,
        fun h => absurd h (not_le.2 hnorm)⟩
      have hetaZ : eta32 = 2 ^ (-150 : ℤ) := eta32_eq_zpow
      have hu := u32_pos
      by_cases hsh0 : sh = 0
      · have hre : r = sig := by
          rw [hr, hsh0]; simp [rneRound]
        have he : e = -149 := by omega
        rw [hre, he, sub_self, abs_zero]; positivity
      · have hsh1 : 1 ≤ sh := by omega
        have hre : r = rneRound sig sh (rneUp sig sh) := by rw [hr, if_neg hsh0]
        have hb := rne_real sig sh hsh1
        rw [← hre] at hb
        have hsplit : (r : ℝ) * 2 ^ (-149 : ℤ) - sig * 2 ^ e = ((r : ℝ) * 2 ^ sh - sig) * 2 ^ e := by
          rw [sub_mul, mul_assoc, pow_eq_zp, zp_add]
          congr 2; apply zp_congr; omega
        rw [hsplit, abs_mul, abs_of_pos (zp_pos e)]
        have : (2 : ℝ) ^ (sh - 1) * 2 ^ e = eta32 := by
          rw [pow_eq_zp, zp_add, hetaZ]; apply zp_congr; omega
        have h3 : |(r : ℝ) * 2 ^ sh - sig| * 2 ^ e ≤ 2 ^ (sh - 1) * 2 ^ e :=
          mul_le_mul_of_nonneg_right hb (zp_pos e).le
        have h4 : 0 ≤ u32 * ((sig : ℝ) * 2 ^ e) := by positivity
        linarith
    · rw [if_neg hC]
      set t := (e + 149).toNat with ht
      have htZ : (t : ℤ) = e + 149 := by omega
      have hS : sig <<< t < 2 ^ 24 := by
        rw [Nat.shiftLeft_eq]
        calc sig * 2 ^ t < 2 ^ (k + 1) * 2 ^ t := Nat.mul_lt_mul_of_pos_right hk2 (Nat.two_pow_pos t)
          _ = 2 ^ (k + 1 + t) := (Nat.pow_add 2 (k + 1) t).symm
          _ ≤ 2 ^ 24 := Nat.pow_le_pow_right (by norm_num) (by omega)
      refine roundSpec_exact (f32Fin_pack_sub s _ hS) hX0 ?_
      rw [f32Val_pack_sub s _ hS]
      unfold dyVal
      congr 1
      rw [Nat.shiftLeft_eq]; push_cast
      rw [mul_assoc, pow_eq_zp, zp_add]
      congr 1; apply zp_congr; omega
  · rw [if_neg hL]
    set b := (e + (k : ℤ) + 127).toNat with hb
    have hbZ : (b : ℤ) = e + k + 127 := by omega
    by_cases hE : k ≤ 23
    · rw [if_pos hE]
      have hm1 : 2 ^ 23 ≤ sig <<< (23 - k) := by
        rw [Nat.shiftLeft_eq]
        calc 2 ^ 23 = 2 ^ k * 2 ^ (23 - k) := by rw [← Nat.pow_add]; congr 1; omega
          _ ≤ sig * 2 ^ (23 - k) := Nat.mul_le_mul_right _ hk1
      have hm2 : sig <<< (23 - k) < 2 ^ 24 := by
        rw [Nat.shiftLeft_eq]
        calc sig * 2 ^ (23 - k) < 2 ^ (k + 1) * 2 ^ (23 - k) :=
              Nat.mul_lt_mul_of_pos_right hk2 (Nat.two_pow_pos _)
          _ = 2 ^ 24 := by rw [← Nat.pow_add]; congr 1; omega
      refine roundSpec_exact (f32Fin_packF32Fields s b _ (by omega) (by omega)) hX0 ?_
      rw [f32Val_pack_norm s b _ (by omega) (by omega) hm1 hm2]
      unfold dyVal
      congr 1
      rw [Nat.shiftLeft_eq]; push_cast
      rw [mul_assoc, pow_eq_zp, zp_add]
      congr 1; apply zp_congr; omega
    · rw [if_neg hE]
      set sh := k - 23 with hsh
      have hsh1 : 1 ≤ sh := by omega
      set r := rneRound sig sh (rneUp sig sh) with hr
      have hq1 : 2 ^ 23 ≤ sig / 2 ^ sh := by
        rw [Nat.le_div_iff_mul_le (Nat.two_pow_pos sh), ← Nat.pow_add]
        exact le_trans (Nat.pow_le_pow_right (by norm_num) (by omega)) hk1
      have hq2 : sig / 2 ^ sh < 2 ^ 24 := by
        rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos sh), ← Nat.pow_add]
        exact lt_of_lt_of_le hk2 (Nat.pow_le_pow_right (by norm_num) (by omega))
      have hr1 : 2 ^ 23 ≤ r := le_trans hq1 (rneRound_ge _ _ _)
      have hr2 : r ≤ 2 ^ 24 := by have := rneRound_le sig sh (rneUp sig sh); omega
      have hbnd := rne_real sig sh hsh1
      rw [← hr] at hbnd
      have hu := u32_pos
      have heta := eta32_pos
      -- error of the magnitude `r · 2^sh · 2^e`
      have herr : |(r : ℝ) * 2 ^ ((sh : ℤ) + e) - sig * 2 ^ e| ≤ u32 * ((sig : ℝ) * 2 ^ e) := by
        have hsplit : (r : ℝ) * 2 ^ ((sh : ℤ) + e) - sig * 2 ^ e = ((r : ℝ) * 2 ^ sh - sig) * 2 ^ e := by
          rw [sub_mul, mul_assoc, pow_eq_zp, zp_add]
        rw [hsplit, abs_mul, abs_of_pos (zp_pos e)]
        have h3 : |(r : ℝ) * 2 ^ sh - sig| * 2 ^ e ≤ 2 ^ (sh - 1) * 2 ^ e :=
          mul_le_mul_of_nonneg_right hbnd (zp_pos e).le
        have h5 : (2 : ℝ) ^ (sh - 1) * 2 ^ e ≤ u32 * ((sig : ℝ) * 2 ^ e) := by
          rw [u32_eq_zpow, pow_eq_zp, zp_add, ← mul_assoc, mul_comm _ (sig : ℝ), mul_assoc, zp_add]
          calc (2 : ℝ) ^ (((sh - 1 : ℕ) : ℤ) + e) = 2 ^ (k : ℤ) * 2 ^ (-24 + e) := by
                rw [zp_add]; apply zp_congr; omega
            _ ≤ sig * 2 ^ (-24 + e) := mul_le_mul_of_nonneg_right hkR1 (zp_pos _).le
        linarith
      by_cases hR24 : r ≥ 2 ^ 24
      · rw [if_pos hR24]
        have hr24 : r = 2 ^ 24 := by omega
        by_cases hO : b + 1 ≥ 255
        · exfalso
          have h1 := (rne_nat sig sh hsh1).1
          rw [← hr, hr24] at h1
          have h1' : (2 : ℝ) ^ 24 * 2 ^ sh ≤ sig + 2 ^ (sh - 1) := by exact_mod_cast h1
          have h2 : ((2 : ℝ) ^ 24 * 2 ^ sh - 2 ^ (sh - 1)) * 2 ^ e ≤ sig * 2 ^ e :=
            mul_le_mul_of_nonneg_right (by linarith) (zp_pos e).le
          have h3 : ((2 : ℝ) ^ 24 * 2 ^ sh - 2 ^ (sh - 1)) * 2 ^ e = 2 ^ 128 - 2 ^ 103 := by
            rw [sub_mul, mul_assoc, pow_eq_zp sh, pow_eq_zp (sh - 1), zp_add, zp_add]
            rw [zp_congr (show (sh : ℤ) + e = 104 by omega),
              zp_congr (show ((sh - 1 : ℕ) : ℤ) + e = 103 by omega)]
            norm_num
          have h4 : omega32 < 2 ^ 128 - 2 ^ 103 := by unfold omega32; norm_num
          linarith
        · rw [if_neg hO]
          have hv : f32Val (packF32Fields s (b + 1) 0) = sgnR s * ((r : ℝ) * 2 ^ ((sh : ℤ) + e)) := by
            have := f32Val_pack_norm s (b + 1) (2 ^ 23) (by omega) (by omega) le_rfl (by norm_num)
            rw [Nat.sub_self] at this
            rw [this, hr24]
            unfold dyVal
            congr 1
            push_cast
            rw [show ((b : ℤ) + 1 - 150) = ((sh : ℤ) + e) + 1 by omega, zpow_add_one₀ two_ne_zero]
            ring
          exact ⟨f32Fin_packF32Fields s (b + 1) 0 (by omega) (by norm_num), _, by positivity, hv,
            by linarith, fun _ => herr⟩
      · rw [if_neg hR24]
        have hv : f32Val (packF32Fields s b (r - 2 ^ 23)) = sgnR s * ((r : ℝ) * 2 ^ ((sh : ℤ) + e)) := by
          rw [f32Val_pack_norm s b r (by omega) (by omega) hr1 (by omega)]
          unfold dyVal
          congr 2
          apply zp_congr; omega
        exact ⟨f32Fin_packF32Fields s b _ (by omega) (by omega), _, by positivity, hv,
          by linarith, fun _ => herr⟩

/-- **Rounding lemma (additive form).** For `|x| ≤ omega32`, `f32FromDyadic` returns a finite
word within `u32 · |x| + eta32` of `x`, with the sign of `x` (zero allowed). -/
theorem f32FromDyadic_err (s : Bool) (sig : Nat) (e : Int) (hx : |dyVal s sig e| ≤ omega32) :
    f32Fin (f32FromDyadic s sig e) ∧
      |f32Val (f32FromDyadic s sig e) - dyVal s sig e| ≤ u32 * |dyVal s sig e| + eta32 ∧
      (0 ≤ dyVal s sig e → 0 ≤ f32Val (f32FromDyadic s sig e)) ∧
      (dyVal s sig e ≤ 0 → f32Val (f32FromDyadic s sig e) ≤ 0) := by
  by_cases h0 : sig = 0
  · subst h0
    have : f32FromDyadic s 0 e = 0#32 := by simp [f32FromDyadic]
    rw [this]
    simp [dyVal, f32Fin_zero]; have := eta32_pos; positivity
  rw [abs_dyVal] at hx ⊢
  obtain ⟨hfin, R, hR0, hv, herr, -⟩ := f32FromDyadic_roundSpec s sig e hx
  have hX0 : (0 : ℝ) < (sig : ℝ) * 2 ^ e := by
    have : (0 : ℝ) < sig := by exact_mod_cast Nat.pos_of_ne_zero h0
    positivity
  refine ⟨hfin, ?_, ?_, ?_⟩
  · rw [hv]; unfold dyVal
    rw [← mul_sub, abs_mul, sgnR_abs, one_mul]; exact herr
  · intro h; rw [hv]; unfold dyVal at h
    cases s <;> simp only [sgnR, Bool.false_eq_true, ite_false, ite_true, one_mul, neg_one_mul] at h ⊢
    · exact hR0
    · linarith
  · intro h; rw [hv]; unfold dyVal at h
    cases s <;> simp only [sgnR, Bool.false_eq_true, ite_false, ite_true, one_mul, neg_one_mul] at h ⊢
    · linarith
    · linarith

/-- **Standard model.** If the exact value is in the normal range `2⁻¹²⁶ ≤ |x| ≤ omega32`, then
`fl(x) = x (1 + δ)` with `|δ| ≤ u32 = 2⁻²⁴`. -/
theorem f32FromDyadic_std (s : Bool) (sig : Nat) (e : Int) (hx : |dyVal s sig e| ≤ omega32)
    (hn : minNormal32 ≤ |dyVal s sig e|) :
    f32Fin (f32FromDyadic s sig e) ∧
      ∃ δ : ℝ, |δ| ≤ u32 ∧ f32Val (f32FromDyadic s sig e) = dyVal s sig e * (1 + δ) := by
  rw [abs_dyVal] at hx hn
  obtain ⟨hfin, R, hR0, hv, -, herr⟩ := f32FromDyadic_roundSpec s sig e hx
  have hX0 : (0 : ℝ) < (sig : ℝ) * 2 ^ e :=
    lt_of_lt_of_le (by rw [minNormal32]; positivity) hn
  refine ⟨hfin, (R - sig * 2 ^ e) / (sig * 2 ^ e), ?_, ?_⟩
  · rw [abs_div, abs_of_pos hX0, div_le_iff₀ hX0]; exact herr hn
  · rw [hv]; unfold dyVal
    rw [mul_assoc]; congr 1
    have hne := hX0.ne'
    generalize (sig : ℝ) * 2 ^ e = X at hne ⊢
    field_simp
    ring

end OpLean.Numerics
