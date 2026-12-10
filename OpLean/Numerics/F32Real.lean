/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.BitVecMachineSem
public import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# Real values of binary32 / bf16 bit patterns (`OpLean.Numerics.F32Real`)

The real number denoted by a finite IEEE-754 binary32 word (`f32Val`), finiteness (`f32Fin`),
the rounding constants `u32 = 2⁻²⁴` (unit roundoff), `eta32 = 2⁻¹⁵⁰` (half the smallest
subnormal), `omega32 = 2¹²⁸ - 2¹⁰⁴` (largest finite magnitude), and decoding lemmas for
`packF32Fields`, the encoder used by `f32FromDyadic`.
-/

@[expose] public section

namespace OpLean.Numerics

open OpLean.Lang

/-- Unit roundoff of binary32 round-to-nearest-even. -/
noncomputable def u32 : ℝ := 1 / 2 ^ 24
/-- Half the smallest positive binary32 subnormal (absolute underflow error). -/
noncomputable def eta32 : ℝ := 1 / 2 ^ 150
/-- Largest finite binary32 magnitude. -/
noncomputable def omega32 : ℝ := 2 ^ 128 - 2 ^ 104
/-- Smallest positive normal binary32 magnitude. -/
noncomputable def minNormal32 : ℝ := 1 / 2 ^ 126

/-- A binary32 word is finite (not an infinity and not a NaN). -/
def f32Fin (w : BitVec 32) : Prop := (w.toNat >>> 23) % 256 ≠ 255

instance (w : BitVec 32) : Decidable (f32Fin w) := inferInstanceAs (Decidable (_ ≠ _))

/-- Real sign factor. -/
noncomputable def sgnR (s : Bool) : ℝ := if s then -1 else 1

/-- Real value of the dyadic `(-1)^s · sig · 2^e`. -/
noncomputable def dyVal (s : Bool) (sig : Nat) (e : Int) : ℝ := sgnR s * ((sig : ℝ) * (2 : ℝ) ^ e)

/-- Real value of a binary32 word (meaningful for finite words). -/
noncomputable def f32Val (w : BitVec 32) : ℝ :=
  dyVal (f32ToDyadic w).1 (f32ToDyadic w).2.1 (f32ToDyadic w).2.2

/-- Real value of a bf16 word (exact widening to binary32). -/
noncomputable def bf16Val (h : BitVec 16) : ℝ := f32Val (bf16ToF32Bits h)

/-- A bf16 word is finite. -/
def bf16Fin (h : BitVec 16) : Prop := f32Fin (bf16ToF32Bits h)

theorem u32_pos : 0 < u32 := by unfold u32; positivity
theorem eta32_pos : 0 < eta32 := by unfold eta32; positivity
theorem u32_eq_zpow : u32 = (2 : ℝ) ^ (-24 : ℤ) := by
  unfold u32; rw [zpow_neg]; norm_num
theorem eta32_eq_zpow : eta32 = (2 : ℝ) ^ (-150 : ℤ) := by
  unfold eta32; rw [zpow_neg]; norm_num
theorem minNormal32_eq_zpow : minNormal32 = (2 : ℝ) ^ (-126 : ℤ) := by
  unfold minNormal32; rw [zpow_neg]; norm_num

@[simp] theorem sgnR_abs (s : Bool) : |sgnR s| = 1 := by cases s <;> simp [sgnR]
theorem sgnR_mul_self (s : Bool) : sgnR s * sgnR s = 1 := by cases s <;> simp [sgnR]

theorem abs_dyVal (s : Bool) (sig : Nat) (e : Int) : |dyVal s sig e| = (sig : ℝ) * 2 ^ e := by
  unfold dyVal
  rw [abs_mul, sgnR_abs, one_mul, abs_of_nonneg (by positivity)]

theorem toNat_packF32Fields (s : Bool) (b f : Nat) (hb : b < 256) (hf : f < 2 ^ 23) :
    (packF32Fields s b f).toNat = (if s then 2 ^ 31 else 0) + b * 2 ^ 23 + f := by
  unfold packF32Fields
  rw [BitVec.toNat_ofNat]
  apply Nat.mod_eq_of_lt
  cases s <;> simp only [Bool.false_eq_true, ite_true, ite_false] <;> omega

theorem f32ToDyadic_packF32Fields (s : Bool) (b f : Nat) (hb : b < 256) (hf : f < 2 ^ 23) :
    f32ToDyadic (packF32Fields s b f) =
      (s, if b = 0 then f else 2 ^ 23 + f, if b = 0 then (-149 : Int) else (b : Int) - 150) := by
  unfold f32ToDyadic
  rw [toNat_packF32Fields s b f hb hf]
  simp only [Nat.shiftRight_eq_div_pow]
  have h1 : ((if s then 2 ^ 31 else 0) + b * 2 ^ 23 + f) / 2 ^ 23 % 256 = b := by
    cases s <;> simp only [Bool.false_eq_true, ite_true, ite_false] <;> omega
  have h2 : ((if s then 2 ^ 31 else 0) + b * 2 ^ 23 + f) % 2 ^ 23 = f := by
    cases s <;> simp only [Bool.false_eq_true, ite_true, ite_false] <;> omega
  have h3 : decide (2 ^ 31 ≤ (if s then 2 ^ 31 else 0) + b * 2 ^ 23 + f) = s := by
    cases s <;> simp only [Bool.false_eq_true, ite_true, ite_false] <;> simp <;> omega
  rw [h1, h2, h3]
  by_cases hb0 : b = 0 <;> simp [hb0]

theorem f32Fin_packF32Fields (s : Bool) (b f : Nat) (hb : b < 255) (hf : f < 2 ^ 23) :
    f32Fin (packF32Fields s b f) := by
  unfold f32Fin
  rw [toNat_packF32Fields s b f (by omega) hf, Nat.shiftRight_eq_div_pow]
  cases s <;> simp only [Bool.false_eq_true, ite_true, ite_false] <;> omega

theorem f32Val_packF32Fields (s : Bool) (b f : Nat) (hb : b < 256) (hf : f < 2 ^ 23) :
    f32Val (packF32Fields s b f) =
      dyVal s (if b = 0 then f else 2 ^ 23 + f) (if b = 0 then (-149 : Int) else (b : Int) - 150) := by
  unfold f32Val
  rw [f32ToDyadic_packF32Fields s b f hb hf]

/-- Value of a subnormal-range encoding `m · 2⁻¹⁴⁹` (`m < 2²⁴`), in the form `f32FromDyadic`
produces it. -/
theorem f32Val_pack_sub (s : Bool) (m : Nat) (hm : m < 2 ^ 24) :
    f32Val (if m ≥ 2 ^ 23 then packF32Fields s 1 (m - 2 ^ 23) else packF32Fields s 0 m) =
      dyVal s m (-149) := by
  split_ifs with h
  · rw [f32Val_packF32Fields s 1 _ (by omega) (by omega)]
    simp only [one_ne_zero, ite_false]
    have : 2 ^ 23 + (m - 2 ^ 23) = m := by omega
    rw [this]; norm_num
  · rw [f32Val_packF32Fields s 0 _ (by omega) (by omega)]
    simp

theorem f32Fin_pack_sub (s : Bool) (m : Nat) (hm : m < 2 ^ 24) :
    f32Fin (if m ≥ 2 ^ 23 then packF32Fields s 1 (m - 2 ^ 23) else packF32Fields s 0 m) := by
  split_ifs with h
  · exact f32Fin_packF32Fields s 1 _ (by omega) (by omega)
  · exact f32Fin_packF32Fields s 0 _ (by omega) (by omega)

/-- Value of a normal encoding with biased exponent `b ∈ [1, 255)` and significand
`m ∈ [2²³, 2²⁴)`. -/
theorem f32Val_pack_norm (s : Bool) (b m : Nat) (hb1 : 1 ≤ b) (hb : b < 256) (hm1 : 2 ^ 23 ≤ m)
    (hm : m < 2 ^ 24) :
    f32Val (packF32Fields s b (m - 2 ^ 23)) = dyVal s m ((b : Int) - 150) := by
  rw [f32Val_packF32Fields s b _ hb (by omega)]
  have hb0 : b ≠ 0 := by omega
  have : 2 ^ 23 + (m - 2 ^ 23) = m := by omega
  simp only [hb0, ite_false, this]

@[simp] theorem f32ToDyadic_zero' : f32ToDyadic 0#32 = (false, 0, -149) := by decide +kernel
@[simp] theorem f32ToDyadic_negZero : f32ToDyadic 0x80000000#32 = (true, 0, -149) := by
  decide +kernel
@[simp] theorem f32Val_zero : f32Val 0#32 = 0 := by simp [f32Val, dyVal]
@[simp] theorem f32Val_negZero : f32Val 0x80000000#32 = 0 := by simp [f32Val, dyVal]
theorem f32Fin_zero : f32Fin 0#32 := by decide
theorem f32Fin_negZero : f32Fin 0x80000000#32 := by decide

/-- Finite words have magnitude at most `omega32`. -/
theorem abs_f32Val_le (w : BitVec 32) (hw : f32Fin w) : |f32Val w| ≤ omega32 := by
  unfold f32Val
  rw [abs_dyVal]
  unfold f32ToDyadic
  unfold f32Fin at hw
  rw [Nat.shiftRight_eq_div_pow] at hw
  simp only [Nat.shiftRight_eq_div_pow]
  have hfr : w.toNat % 2 ^ 23 < 2 ^ 23 := Nat.mod_lt _ (by positivity)
  split_ifs with h0
  · have h1 : ((w.toNat % 2 ^ 23 : Nat) : ℝ) ≤ 2 ^ 23 := by exact_mod_cast hfr.le
    have h2 : (2 : ℝ) ^ (-149 : ℤ) ≤ 1 := zpow_le_one_of_nonpos₀ (by norm_num) (by norm_num)
    calc ((w.toNat % 2 ^ 23 : Nat) : ℝ) * 2 ^ (-149 : ℤ) ≤ 2 ^ 23 * 1 := by
          apply mul_le_mul h1 h2 (by positivity) (by positivity)
      _ ≤ omega32 := by unfold omega32; norm_num
  · have hb : w.toNat / 2 ^ 23 % 256 ≤ 254 := by omega
    have h1n : 2 ^ 23 + w.toNat % 2 ^ 23 ≤ 2 ^ 24 - 1 := by omega
    have h1 : ((2 ^ 23 + w.toNat % 2 ^ 23 : Nat) : ℝ) ≤ 2 ^ 24 - 1 := by
      have : ((2 ^ 23 + w.toNat % 2 ^ 23 : Nat) : ℝ) ≤ ((2 ^ 24 - 1 : Nat) : ℝ) := by
        exact_mod_cast h1n
      refine this.trans (le_of_eq ?_)
      norm_num
    have h2 : (2 : ℝ) ^ (((w.toNat / 2 ^ 23 % 256 : Nat) : Int) - 150) ≤ 2 ^ (104 : ℤ) :=
      zpow_le_zpow_right₀ (by norm_num) (by omega)
    calc ((2 ^ 23 + w.toNat % 2 ^ 23 : Nat) : ℝ) *
          2 ^ (((w.toNat / 2 ^ 23 % 256 : Nat) : Int) - 150)
        ≤ (2 ^ 24 - 1) * 2 ^ (104 : ℤ) := by
          apply mul_le_mul h1 h2 (by positivity) (by norm_num)
      _ = omega32 := by unfold omega32; norm_num

end OpLean.Numerics
