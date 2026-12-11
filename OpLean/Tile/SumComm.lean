/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.ReduceLane

/-!
# The `f32` FMA-sum is commutative: sum reductions are lane-independent (`OpLean.Tile.SumComm`)

The butterfly combine of the `f32` sum (`WordRedOp.combine .fsum`, `butterflyStepVal .sum`) is
`fma(partner, 1.0, cur)`. It is commutative (`f32Fma_one_comm`), so the per-lane butterfly views
of an `f32` sum reduction coincide (`bfly_fsum_lane_indep`, `rowAllReduce_sum_lane_indep`): the
lane index of the tile semantics / tensor specification of a sum is irrelevant.

Proof: the rounding `f32FromDyadic` is invariant under re-scaling the significand
(`fromDyadic_shift`: `(sig · 2^d, e - d)` rounds as `(sig, e)`), hence the exact aligned sum
`f32DyadicSum` is invariant under re-scaling either operand (`dyadicSum_shift`) and symmetric
(`dyadicSum_comm`); `fma(a, 1.0, c)` is the exact sum of `a · 2^23 · 2^-23` and `c`, rounded once.
NaNs give the canonical NaN on both sides, infinities agree.
-/

@[expose] public section

namespace OpLean.TileLang

namespace F32Dyadic

open OpLean.Lang

theorem log2_mul_pow (sig d : Nat) (h : 0 < sig) : Nat.log2 (sig * 2 ^ d) = Nat.log2 sig + d := by
  rw [Nat.log2_eq_iff (by positivity)]
  have h1 := Nat.log2_self_le (Nat.pos_iff_ne_zero.1 h)
  have h2 := Nat.lt_log2_self (n := sig)
  constructor
  · rw [Nat.pow_add]; exact Nat.mul_le_mul_right _ h1
  · rw [show Nat.log2 sig + d + 1 = (Nat.log2 sig + 1) + d by omega, Nat.pow_add]
    exact Nat.mul_lt_mul_of_pos_right h2 (Nat.two_pow_pos d)

theorem shr_mul_pow (a s d : Nat) : (a * 2 ^ d) >>> (s + d) = a >>> s := by
  rw [Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow, Nat.pow_add,
    Nat.mul_div_mul_right _ _ (Nat.two_pow_pos d)]

theorem mod_mul_pow (a s d : Nat) : (a * 2 ^ d) % 2 ^ (s + d) = (a % 2 ^ s) * 2 ^ d := by
  rw [Nat.pow_add, Nat.mul_mod_mul_right]

theorem shr_mul_pow_le (a s d : Nat) (h : s ≤ d) : (a * 2 ^ d) >>> s = a * 2 ^ (d - s) := by
  rw [Nat.shiftRight_eq_div_pow, show d = (d - s) + s by omega, Nat.pow_add, ← Nat.mul_assoc,
    Nat.mul_div_cancel _ (Nat.two_pow_pos s), show d - s + s - s = d - s by omega]

theorem mod_mul_pow_le (a s d : Nat) (h : s ≤ d) : (a * 2 ^ d) % 2 ^ s = 0 := by
  apply Nat.mod_eq_zero_of_dvd
  exact Dvd.dvd.mul_left (Nat.pow_dvd_pow 2 h) a

theorem shl_mul_pow (a d x : Nat) : (a * 2 ^ d) <<< x = a <<< (d + x) := by
  rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.pow_add, Nat.mul_assoc]

/-- The rounding branch (shared shape of the subnormal and normal roundings). -/
def roundUpB (sig sh : Nat) : Bool :=
  decide (sig % 2 ^ sh > 2 ^ (sh - 1) ∨ (sig % 2 ^ sh = 2 ^ (sh - 1) ∧ (sig >>> sh) % 2 = 1))

theorem roundUpB_shift (sig sh d : Nat) (hsh : 0 < sh) :
    roundUpB (sig * 2 ^ d) (sh + d) = roundUpB sig sh := by
  unfold roundUpB
  rw [mod_mul_pow, shr_mul_pow, show sh + d - 1 = (sh - 1) + d by omega, Nat.pow_add]
  have hp : 0 < 2 ^ d := Nat.two_pow_pos d
  congr 1
  apply propext
  constructor
  · rintro (h | ⟨h1, h2⟩)
    · exact Or.inl (Nat.lt_of_mul_lt_mul_right h)
    · exact Or.inr ⟨Nat.eq_of_mul_eq_mul_right hp h1, h2⟩
  · rintro (h | ⟨h1, h2⟩)
    · exact Or.inl (Nat.mul_lt_mul_of_pos_right h hp)
    · exact Or.inr ⟨by rw [h1], h2⟩

theorem roundUpB_exact (sig sh d : Nat) (hsh : 0 < sh) (h : sh ≤ d) :
    roundUpB (sig * 2 ^ d) sh = false := by
  unfold roundUpB
  rw [mod_mul_pow_le _ _ _ h]
  have : 0 < 2 ^ (sh - 1) := Nat.two_pow_pos _
  simp only [decide_eq_false_iff_not, not_or, not_and]
  omega

/-- Subnormal rounding result. -/
def subR (s : Bool) (sig sh : Nat) : BitVec 32 :=
  let q := sig >>> sh
  let sigR := if (if sh == 0 then false else roundUpB sig sh) then q + 1 else q
  if sigR == 0 then (if s then 0x80000000#32 else 0#32)
  else if sigR ≥ 2 ^ 23 then packF32Fields s 1 (sigR - 2 ^ 23)
  else packF32Fields s 0 sigR

/-- Subnormal exact result. -/
def subE (s : Bool) (sigS : Nat) : BitVec 32 :=
  if sigS ≥ 2 ^ 23 then packF32Fields s 1 (sigS - 2 ^ 23) else packF32Fields s 0 sigS

/-- Normal rounding result. -/
def normR (s : Bool) (bNat sig sh : Nat) : BitVec 32 :=
  let q := sig >>> sh
  let sigR := if roundUpB sig sh then q + 1 else q
  if sigR ≥ 2 ^ 24 then
    if bNat + 1 ≥ 255 then (if s then 0xFF800000#32 else 0x7F800000#32)
    else packF32Fields s (bNat + 1) 0
  else packF32Fields s bNat (sigR - 2 ^ 23)

theorem fromDyadic_eq (s : Bool) (sig : Nat) (e : Int) (hsig : 0 < sig) :
    f32FromDyadic s sig e =
      if 255 ≤ e + (Nat.log2 sig : Int) + 127 then (if s then 0xFF800000#32 else 0x7F800000#32)
      else if e + (Nat.log2 sig : Int) + 127 ≤ 0 then
        (if e ≤ -149 then subR s sig (-149 - e).toNat else subE s (sig <<< (e + 149).toNat))
      else if Nat.log2 sig ≤ 23 then
        packF32Fields s (e + (Nat.log2 sig : Int) + 127).toNat ((sig <<< (23 - Nat.log2 sig)) - 2 ^ 23)
      else normR s (e + (Nat.log2 sig : Int) + 127).toNat sig (Nat.log2 sig - 23) := by
  unfold f32FromDyadic subR subE normR roundUpB
  have : (sig == 0) = false := by simp; omega
  simp only [this, Bool.false_eq_true, if_false]


theorem subR_shift (s : Bool) (sig sh d : Nat) : subR s (sig * 2 ^ d) (sh + d) = subR s sig sh := by
  unfold subR
  rw [shr_mul_pow]
  by_cases hsh : sh = 0
  · subst hsh
    by_cases hd : d = 0
    · subst hd; simp
    · have h1 : (0 + d == 0) = false := by simp; omega
      have h3 := roundUpB_exact sig (0 + d) d (by omega) (by omega)
      simp only [h1, Bool.false_eq_true, if_false, h3]
      simp
  · have h1 : (sh + d == 0) = false := by simp; omega
    have h2 : (sh == 0) = false := by simp; omega
    have h3 := roundUpB_shift sig sh d (by omega)
    simp only [h1, h2, Bool.false_eq_true, if_false, h3]

theorem subR_exact (s : Bool) (sig d sh : Nat) (hsh : sh ≤ d) (hsig : 0 < sig) :
    subR s (sig * 2 ^ d) sh = subE s (sig * 2 ^ (d - sh)) := by
  unfold subR subE
  rw [shr_mul_pow_le _ _ _ hsh]
  have hr : (if (sh == 0) = true then false else roundUpB (sig * 2 ^ d) sh) = false := by
    by_cases h0 : sh = 0
    · simp [h0]
    · have : (sh == 0) = false := by simp; omega
      simp only [this, Bool.false_eq_true, if_false]
      exact roundUpB_exact _ _ _ (by omega) hsh
  rw [hr]
  have hpos : 0 < sig * 2 ^ (d - sh) := Nat.mul_pos hsig (Nat.two_pow_pos _)
  have : (sig * 2 ^ (d - sh) == 0) = false := by simp; omega
  simp only [Bool.false_eq_true, if_false, this]

theorem normR_shift (s : Bool) (b sig sh d : Nat) (hsh : 0 < sh) :
    normR s b (sig * 2 ^ d) (sh + d) = normR s b sig sh := by
  unfold normR
  rw [shr_mul_pow, roundUpB_shift sig sh d hsh]

theorem normR_exact (s : Bool) (b sig d sh : Nat) (hsh0 : 0 < sh) (hsh : sh ≤ d)
    (hq : sig * 2 ^ (d - sh) < 2 ^ 24) :
    normR s b (sig * 2 ^ d) sh = packF32Fields s b (sig * 2 ^ (d - sh) - 2 ^ 23) := by
  unfold normR
  rw [shr_mul_pow_le _ _ _ hsh, roundUpB_exact _ _ _ hsh0 hsh]
  simp only [Bool.false_eq_true, if_false]
  rw [if_neg (by omega)]

/-- **Shift invariance of the dyadic rounding**: `(sig · 2^d) · 2^(e - d)` rounds as
`sig · 2^e`. -/
theorem fromDyadic_shift (s : Bool) (sig d : Nat) (e : Int) (hsig : 0 < sig) :
    f32FromDyadic s (sig * 2 ^ d) (e - d) = f32FromDyadic s sig e := by
  rw [fromDyadic_eq s _ _ (Nat.mul_pos hsig (Nat.two_pow_pos d)), fromDyadic_eq s _ _ hsig,
    log2_mul_pow sig d hsig]
  have hlo := Nat.log2_self_le (Nat.pos_iff_ne_zero.1 hsig)
  have hhi := Nat.lt_log2_self (n := sig)
  generalize Nat.log2 sig = k at hlo hhi ⊢
  have hb : e - (d : Int) + ((k + d : Nat) : Int) + 127 = e + (k : Int) + 127 := by push_cast; ring
  rw [hb]
  by_cases h1 : 255 ≤ e + (k : Int) + 127
  · simp only [if_pos h1]
  · simp only [if_neg h1]
    by_cases h2 : e + (k : Int) + 127 ≤ 0
    · simp only [if_pos h2]
      by_cases h3 : e ≤ -149
      · rw [if_pos (by omega : e - (d : Int) ≤ -149), if_pos h3,
          show (-149 - (e - (d : Int))).toNat = (-149 - e).toNat + d by omega]
        exact subR_shift s sig _ d
      · rw [if_neg h3]
        by_cases h4 : e - (d : Int) ≤ -149
        · rw [if_pos h4, subR_exact s sig d _ (by omega) hsig, Nat.shiftLeft_eq]
          congr 3
          omega
        · rw [if_neg h4, shl_mul_pow]
          congr 2
          omega
    · simp only [if_neg h2]
      by_cases h5 : k + d ≤ 23
      · rw [if_pos h5, if_pos (by omega : k ≤ 23), shl_mul_pow]
        congr 3
        omega
      · rw [if_neg h5]
        by_cases h6 : k ≤ 23
        · rw [if_pos h6, show k + d - 23 = k + d - 23 from rfl,
            normR_exact s _ sig d (k + d - 23) (by omega) (by omega) ?_, Nat.shiftLeft_eq]
          · rw [show d - (k + d - 23) = 23 - k by omega]
          · rw [show d - (k + d - 23) = 23 - k by omega]
            calc sig * 2 ^ (23 - k) < 2 ^ (k + 1) * 2 ^ (23 - k) :=
                  Nat.mul_lt_mul_of_pos_right hhi (Nat.two_pow_pos _)
              _ = 2 ^ 24 := by rw [← Nat.pow_add]; congr 1; omega
        · rw [if_neg h6, show k + d - 23 = (k - 23) + d by omega]
          exact normR_shift s _ sig (k - 23) d (by omega)

/-- The aligned exact sum is symmetric. -/
theorem dyadicSum_comm (sa : Bool) (siga : Nat) (ea : Int) (sb : Bool) (sigb : Nat) (eb : Int) :
    f32DyadicSum sa siga ea sb sigb eb = f32DyadicSum sb sigb eb sa siga ea := by
  unfold f32DyadicSum
  by_cases ha : siga = 0 <;> by_cases hb : sigb = 0
  · subst ha; subst hb; simp [Bool.and_comm]
  · subst ha; simp [hb]
  · subst hb; simp [ha]
  · have ha' : (siga == 0) = false := by simp [ha]
    have hb' : (sigb == 0) = false := by simp [hb]
    simp only [ha', hb', Bool.false_and, Bool.false_eq_true, if_false, min_comm eb ea]
    generalize siga <<< (ea - min ea eb).toNat = aa
    generalize sigb <<< (eb - min ea eb).toNat = bb
    by_cases hs : sa = sb
    · subst hs; simp [Nat.add_comm]
    · have h1 : (sa == sb) = false := by simp [hs]
      have h2 : (sb == sa) = false := by simp [Ne.symm hs]
      simp only [h1, h2, Bool.false_eq_true, if_false]
      by_cases hab : aa = bb
      · subst hab; simp
      · have h3 : (aa == bb) = false := by simp [hab]
        have h4 : (bb == aa) = false := by simp [Ne.symm hab]
        simp only [h3, h4, Bool.false_eq_true, if_false]
        by_cases hlt : aa > bb
        · rw [if_pos hlt, if_neg (by omega)]
        · rw [if_neg hlt, if_pos (by omega)]

/-- Shift invariance of the aligned exact sum in its first operand. -/
theorem dyadicSum_shift (sa : Bool) (siga d : Nat) (ea : Int) (sb : Bool) (sigb : Nat) (eb : Int) :
    f32DyadicSum sa (siga * 2 ^ d) (ea - d) sb sigb eb = f32DyadicSum sa siga ea sb sigb eb := by
  unfold f32DyadicSum
  by_cases ha : siga = 0
  · subst ha; simp
  · have hpos : 0 < siga := Nat.pos_of_ne_zero ha
    have ha1 : (siga * 2 ^ d == 0) = false := by
      have : siga * 2 ^ d ≠ 0 := by positivity
      simpa using this
    have ha2 : (siga == 0) = false := by simp [ha]
    by_cases hb : sigb = 0
    · subst hb
      simp only [ha1, ha2, Bool.false_and, Bool.false_eq_true, if_false, beq_self_eq_true, if_true]
      exact fromDyadic_shift sa siga d ea hpos
    · have hb' : (sigb == 0) = false := by simp [hb]
      simp only [ha1, ha2, hb', Bool.false_and, Bool.false_eq_true, if_false]
      -- alignment: the new common exponent is `δ` below the old one
      obtain ⟨δ, hδ⟩ : ∃ δ : Nat, (min ea eb : Int) - δ = min (ea - d) eb :=
        ⟨(min ea eb - min (ea - d) eb).toNat, by omega⟩
      have haa : (siga * 2 ^ d) <<< (ea - d - min (ea - d) eb).toNat =
          (siga <<< (ea - min ea eb).toNat) * 2 ^ δ := by
        rw [shl_mul_pow, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.mul_assoc, ← Nat.pow_add]
        congr 2; omega
      have hbb : sigb <<< (eb - min (ea - d) eb).toNat = (sigb <<< (eb - min ea eb).toNat) * 2 ^ δ := by
        rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.mul_assoc, ← Nat.pow_add]
        congr 2; omega
      rw [haa, hbb, ← hδ]
      have hA : 0 < siga <<< (ea - min ea eb).toNat := by rw [Nat.shiftLeft_eq]; positivity
      generalize siga <<< (ea - min ea eb).toNat = aa at hA ⊢
      generalize sigb <<< (eb - min ea eb).toNat = bb
      have hp : 0 < 2 ^ δ := Nat.two_pow_pos δ
      by_cases hs : sa = sb
      · subst hs
        simp only [beq_self_eq_true, if_true]
        rw [← Nat.add_mul]
        exact fromDyadic_shift sa (aa + bb) δ _ (by omega)
      · have h1 : (sa == sb) = false := by simp [hs]
        simp only [h1, Bool.false_eq_true, if_false]
        by_cases hab : aa = bb
        · subst hab; simp
        · have h3 : (aa * 2 ^ δ == bb * 2 ^ δ) = false := by
            simp only [beq_eq_false_iff_ne, ne_eq]
            intro h; exact hab (Nat.eq_of_mul_eq_mul_right hp h)
          have h4 : (aa == bb) = false := by simp [hab]
          simp only [h3, h4, Bool.false_eq_true, if_false]
          by_cases hlt : aa > bb
          · rw [if_pos (Nat.mul_lt_mul_of_pos_right hlt hp), if_pos hlt, ← Nat.sub_mul]
            exact fromDyadic_shift sa (aa - bb) δ _ (by omega)
          · have hlt' : ¬ aa * 2 ^ δ > bb * 2 ^ δ := fun h => hlt (Nat.lt_of_mul_lt_mul_right h)
            rw [if_neg hlt', if_neg hlt, ← Nat.sub_mul]
            exact fromDyadic_shift sb (bb - aa) δ _ (by omega)

/-- The bits of `1.0`. -/
theorem natToF32Bits_one : natToF32Bits 1 = 0x3F800000#32 := by decide

theorem inf_cases (a : BitVec 32) (h : f32IsInf a = true) : a = 0x7F800000#32 ∨ a = 0xFF800000#32 := by
  unfold f32IsInf at h
  simp only [Bool.and_eq_true, beq_iff_eq, Nat.shiftRight_eq_div_pow] at h
  have hlt := a.isLt
  have : a.toNat = 0x7F800000 ∨ a.toNat = 0xFF800000 := by omega
  rcases this with h1 | h1
  · left; exact BitVec.eq_of_toNat_eq (by simp [h1])
  · right; exact BitVec.eq_of_toNat_eq (by simp [h1])

/-- **`f32` FMA-sum with `1.0` is commutative**: `fma(p, 1.0, c) = fma(c, 1.0, p)` for all words
(NaNs give the canonical NaN on both sides; infinities agree; finite values are the same exact sum
rounded once — `dyadicSum_comm` after removing the `1.0` factor `2^23 · 2^-23` by
`fromDyadic_shift`). -/
theorem f32Fma_one_comm (a c : BitVec 32) :
    f32Fma a (natToF32Bits 1) c = f32Fma c (natToF32Bits 1) a := by
  rw [natToF32Bits_one]
  have n1 : f32IsNan 0x3F800000#32 = false := by decide
  have i1 : f32IsInf 0x3F800000#32 = false := by decide
  have d1 : f32ToDyadic 0x3F800000#32 = (false, 2 ^ 23, -23) := by decide
  unfold f32Fma
  simp only [n1, i1, d1, Bool.or_false, Bool.false_or, Bool.xor_false, Bool.false_and,
    Bool.and_false, Bool.not_false]
  cases hna : f32IsNan a <;> cases hnc : f32IsNan c <;> simp only [Bool.true_or, Bool.or_true,
    if_true, Bool.false_or, Bool.false_eq_true, if_false]
  -- no NaN
  have h23 : ((2 : Nat) ^ 23 == 0) = false := by decide
  simp only [h23, Bool.false_and, Bool.and_false, Bool.false_or, Bool.false_eq_true, if_false]
  cases hia : f32IsInf a <;> cases hic : f32IsInf c <;>
    simp only [Bool.false_eq_true, if_false, Bool.true_and, Bool.false_and, if_true]
  · -- both finite
    obtain ⟨sa, siga, ea⟩ := f32ToDyadic a
    obtain ⟨sc, sigc, ec⟩ := f32ToDyadic c
    simp only
    rw [show ea + -23 = ea - ((23 : Nat) : Int) by push_cast; ring,
      show ec + -23 = ec - ((23 : Nat) : Int) by push_cast; ring,
      dyadicSum_shift, dyadicSum_shift, dyadicSum_comm]
  · -- c infinite, a finite
    rcases inf_cases c hic with rfl | rfl <;> decide
  · -- a infinite, c finite
    rcases inf_cases a hia with rfl | rfl <;> decide
  · -- both infinite
    rcases inf_cases a hia with rfl | rfl <;> rcases inf_cases c hic with rfl | rfl <;> decide

end F32Dyadic

open OpLean.Lang OpLean.Language OpLean.High OpLean.Compiler.Language

/-- The `f32` sum combine is commutative. -/
theorem fsum_comb_comm (x y : Word) : (RedOp.word .fsum).comb x y = (RedOp.word .fsum).comb y x := by
  simp only [RedOp.comb, WordRedOp.combine]
  exact F32Dyadic.f32Fma_one_comm x y

/-- **Lane independence of `f32` sum reductions**: every lane of a block of `2^k` lanes holds the
view of lane `0`. -/
theorem bfly_fsum_lane_indep (f : Nat → Word) (k i : Nat) (hi : i < 2 ^ k) :
    bfly (RedOp.word .fsum).comb f k i = bfly (RedOp.word .fsum).comb f k 0 :=
  bfly_lane_zero _ fsum_comb_comm f k i hi

/-- The per-lane row sum of the tensor specification does not depend on the lane. -/
theorem rowAllReduce_sum_lane_indep (k : Nat) (X : Tensor.MatF32) (i j : Nat) (hj : j < 2 ^ k) :
    Tensor.rowAllReduce .sum k X i j = Tensor.rowAllReduce .sum k X i 0 := by
  unfold Tensor.rowAllReduce
  have h := bfly_fsum_lane_indep (X i) k j hj
  rw [bfly_eq_wordButterfly, bfly_eq_wordButterfly, wordButterfly_eq_butterflyTree,
    wordButterfly_eq_butterflyTree] at h
  exact h

end OpLean.TileLang
