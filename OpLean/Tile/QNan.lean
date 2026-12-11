/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.SumComm

/-!
# Quiet-NaN equivalence of `f32` words (`OpLean.Tile.QNan`)

The per-lane views of a butterfly reduction agree for a commutative combine
(`bfly_lane_indep`). The `f32` maximum `f32Max` (`v_max_f32`) is commutative except on two NaN
operands, where it returns the first one (quieted): the views of an `f32` max reduction agree only
**up to the payload of a quiet NaN**. This module makes that precise.

* `QEq a b`: `a = b`, or both are quiet NaNs. An equivalence relation.
* The `f32` arithmetic `f32Add`, `f32Sub`, `f32Mul`, `f32Fma` returns the canonical NaN on any NaN
  operand, hence maps `QEq`-related operands to **equal** results (`f32Add_qeq`, ...).
* `f32Max` is congruent (`f32Max_qeq`) and commutative up to `QEq` (`f32Max_comm_qeq`); exactly
  commutative on non-NaN operands (`f32Max_comm_num`).
* `bfly_lane_rel`: lane agreement of butterflies up to any congruence for which the combine is
  commutative; `bfly_fmax_lane_qeq`: the per-lane views of an `f32` max reduction are pairwise
  `QEq`.
* `f32Fma_one_eq_add`: `fma(a, 1.0, c) = a + c` bit for bit (the `f32` sum combine of the tile
  semantics is the `v_add_f32` of the hardware butterflies `tileRowReduce16 .fadd`).
* **Lane-free reductions** (the tile semantics of `reduce`): `canonNaN_of_qeq` (`QEq` words have
  the same canonical NaN form) and `finish_lane` — after `RedOp.finish` every lane of a butterfly
  holds the value of lane `0` (word reductions: `bfly_word_lane_indep`; `f32` max: canonical NaN).
* The canonicalising instruction: `f32Sub_zero_canon : f32Sub w 0 = canonNaN w`
  (`v_sub_f32 r, r, 0.0`, i.e. `f32Add_negZero : f32Add w (-0.0) = canonNaN w`), from the exact
  decode / encode round trip `f32FromDyadic_toDyadic` of finite words.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language

/-! ## Bits of the sign flip and of the quieting -/

theorem nat_xor_sign_mod (x : Nat) : (x ^^^ 2 ^ 31) % 2 ^ 31 = x % 2 ^ 31 := by
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [Nat.testBit_mod_two_pow, Nat.testBit_xor, Nat.testBit_two_pow]
  rcases Nat.lt_or_ge i 31 with h | h
  · have : (31 = i) = False := by simp; omega
    simp [h, this]
  · have : ¬ i < 31 := by omega
    simp [this]

theorem nat_or_quiet_shr (x : Nat) : (x ||| 2 ^ 22) >>> 23 = x >>> 23 := by
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [Nat.testBit_shiftRight, Nat.testBit_or, Nat.testBit_two_pow]
  have : (22 = 23 + i) = False := by simp; omega
  simp [this]

theorem nat_or_quiet_bit (x : Nat) : (x ||| 2 ^ 22).testBit 22 = true := by
  rw [Nat.testBit_or, Nat.testBit_two_pow_self, Bool.or_true]

/-- NaN-ness, sign-free part: both predicates only read the low 31 bits. -/
theorem f32IsNan_eq_low (w : BitVec 32) :
    f32IsNan w = ((w.toNat % 2 ^ 31 / 2 ^ 23 == 255) && (w.toNat % 2 ^ 31 % 2 ^ 23 != 0)) := by
  unfold f32IsNan
  rw [Nat.shiftRight_eq_div_pow]
  have h1 : w.toNat / 2 ^ 23 % 256 = w.toNat % 2 ^ 31 / 2 ^ 23 := by omega
  have h2 : w.toNat % 2 ^ 23 = w.toNat % 2 ^ 31 % 2 ^ 23 := by omega
  rw [h1, h2]

theorem f32IsSNan_eq_low (w : BitVec 32) :
    f32IsSNan w = (f32IsNan w && (w.toNat % 2 ^ 31 / 2 ^ 22 % 2 == 0)) := by
  unfold f32IsSNan
  rw [Nat.shiftRight_eq_div_pow]
  have h1 : w.toNat / 2 ^ 22 % 2 = w.toNat % 2 ^ 31 / 2 ^ 22 % 2 := by omega
  rw [h1]

theorem toNat_xor_sign_low (b : BitVec 32) :
    (b ^^^ 0x80000000#32).toNat % 2 ^ 31 = b.toNat % 2 ^ 31 := by
  rw [BitVec.toNat_xor]
  exact nat_xor_sign_mod b.toNat

theorem f32IsNan_xor_sign (b : BitVec 32) : f32IsNan (b ^^^ 0x80000000#32) = f32IsNan b := by
  rw [f32IsNan_eq_low, f32IsNan_eq_low, toNat_xor_sign_low]

theorem f32IsSNan_xor_sign (b : BitVec 32) : f32IsSNan (b ^^^ 0x80000000#32) = f32IsSNan b := by
  rw [f32IsSNan_eq_low, f32IsSNan_eq_low, toNat_xor_sign_low, f32IsNan_xor_sign]

/-- Quieting a NaN gives a quiet NaN. -/
theorem f32IsNan_quiet {a : BitVec 32} (h : f32IsNan a = true) :
    f32IsNan (a ||| 0x00400000#32) = true := by
  unfold f32IsNan at h ⊢
  rw [BitVec.toNat_or]
  have e : (0x00400000#32 : BitVec 32).toNat = 2 ^ 22 := by decide
  rw [e, nat_or_quiet_shr]
  simp only [Bool.and_eq_true, beq_iff_eq, bne_iff_ne, ne_eq] at h ⊢
  refine ⟨h.1, fun h0 => ?_⟩
  have hb := nat_or_quiet_bit a.toNat
  have : ((a.toNat ||| 2 ^ 22) % 2 ^ 23).testBit 22 = true := by
    rw [Nat.testBit_mod_two_pow, hb]; decide
  rw [h0] at this
  simp at this

theorem f32IsSNan_quiet (a : BitVec 32) : f32IsSNan (a ||| 0x00400000#32) = false := by
  unfold f32IsSNan
  rw [BitVec.toNat_or]
  have e : (0x00400000#32 : BitVec 32).toNat = 2 ^ 22 := by decide
  rw [e]
  have hb := nat_or_quiet_bit a.toNat
  rw [Nat.testBit_eq_decide_div_mod_eq] at hb
  rw [Nat.shiftRight_eq_div_pow]
  simp only [decide_eq_true_eq] at hb
  rw [hb]
  simp

/-! ## The relation -/

/-- A quiet NaN. -/
def f32IsQNan (w : BitVec 32) : Bool := f32IsNan w && !f32IsSNan w

/-- **Quiet-NaN equivalence**: equal, or both quiet NaNs. -/
def QEq (a b : BitVec 32) : Prop := a = b ∨ (f32IsQNan a = true ∧ f32IsQNan b = true)

theorem QEq.refl (a : BitVec 32) : QEq a a := Or.inl rfl

theorem QEq.symm {a b : BitVec 32} (h : QEq a b) : QEq b a :=
  h.elim (fun h => Or.inl h.symm) (fun h => Or.inr ⟨h.2, h.1⟩)

theorem QEq.trans {a b c : BitVec 32} (h1 : QEq a b) (h2 : QEq b c) : QEq a c := by
  rcases h1 with rfl | ⟨ha, hb⟩
  · exact h2
  · rcases h2 with rfl | ⟨_, hc⟩
    · exact Or.inr ⟨ha, hb⟩
    · exact Or.inr ⟨ha, hc⟩

theorem QEq.of_eq {a b : BitVec 32} (h : a = b) : QEq a b := Or.inl h

theorem f32IsQNan_nan {a : BitVec 32} (h : f32IsQNan a = true) : f32IsNan a = true := by
  simp only [f32IsQNan, Bool.and_eq_true] at h; exact h.1

theorem f32IsQNan_snan {a : BitVec 32} (h : f32IsQNan a = true) : f32IsSNan a = false := by
  simp only [f32IsQNan, Bool.and_eq_true, Bool.not_eq_true'] at h; exact h.2

theorem f32IsQNan_quiet {a : BitVec 32} (h : f32IsNan a = true) : f32IsQNan (a ||| 0x00400000#32) = true := by
  simp [f32IsQNan, f32IsNan_quiet h, f32IsSNan_quiet]

theorem f32IsNan_of_snan {a : BitVec 32} (h : f32IsSNan a = true) : f32IsNan a = true := by
  simp only [f32IsSNan, Bool.and_eq_true] at h; exact h.1

/-! ## Arithmetic canonicalises NaNs -/

theorem f32Add_nan_l {a b : BitVec 32} (h : f32IsNan a = true) : f32Add a b = 0x7FC00000#32 := by
  unfold f32Add; rw [if_pos (by simp [h])]

theorem f32Add_nan_r {a b : BitVec 32} (h : f32IsNan b = true) : f32Add a b = 0x7FC00000#32 := by
  unfold f32Add; rw [if_pos (by simp [h])]

theorem f32Mul_nan_l {a b : BitVec 32} (h : f32IsNan a = true) : f32Mul a b = 0x7FC00000#32 := by
  unfold f32Mul; rw [if_pos (by simp [h])]

theorem f32Mul_nan_r {a b : BitVec 32} (h : f32IsNan b = true) : f32Mul a b = 0x7FC00000#32 := by
  unfold f32Mul; rw [if_pos (by simp [h])]

theorem f32Fma_nan_1 {a b c : BitVec 32} (h : f32IsNan a = true) : f32Fma a b c = 0x7FC00000#32 := by
  unfold f32Fma; rw [if_pos (by simp [h])]

theorem f32Fma_nan_2 {a b c : BitVec 32} (h : f32IsNan b = true) : f32Fma a b c = 0x7FC00000#32 := by
  unfold f32Fma; rw [if_pos (by simp [h])]

theorem f32Fma_nan_3 {a b c : BitVec 32} (h : f32IsNan c = true) : f32Fma a b c = 0x7FC00000#32 := by
  unfold f32Fma; rw [if_pos (by simp [h])]

/-- A binary operation returning a fixed value on a NaN operand maps `QEq`-related operands to equal
results. -/
theorem canon2 (op : BitVec 32 → BitVec 32 → BitVec 32) (z : BitVec 32)
    (hl : ∀ a b, f32IsNan a = true → op a b = z) (hr : ∀ a b, f32IsNan b = true → op a b = z)
    {a a' b b' : BitVec 32} (ha : QEq a a') (hb : QEq b b') : op a b = op a' b' := by
  rcases ha with rfl | ⟨ha, ha'⟩
  · rcases hb with rfl | ⟨hb, hb'⟩
    · rfl
    · rw [hr _ _ (f32IsQNan_nan hb), hr _ _ (f32IsQNan_nan hb')]
  · rw [hl _ _ (f32IsQNan_nan ha), hl _ _ (f32IsQNan_nan ha')]

theorem f32Add_qeq {a a' b b' : BitVec 32} (ha : QEq a a') (hb : QEq b b') :
    f32Add a b = f32Add a' b' :=
  canon2 f32Add _ (fun _ _ h => f32Add_nan_l h) (fun _ _ h => f32Add_nan_r h) ha hb

theorem f32Mul_qeq {a a' b b' : BitVec 32} (ha : QEq a a') (hb : QEq b b') :
    f32Mul a b = f32Mul a' b' :=
  canon2 f32Mul _ (fun _ _ h => f32Mul_nan_l h) (fun _ _ h => f32Mul_nan_r h) ha hb

theorem QEq.xor_sign {b b' : BitVec 32} (h : QEq b b') : QEq (b ^^^ 0x80000000#32) (b' ^^^ 0x80000000#32) := by
  rcases h with rfl | ⟨hb, hb'⟩
  · exact QEq.refl _
  · refine Or.inr ⟨?_, ?_⟩ <;> simp only [f32IsQNan, f32IsNan_xor_sign, f32IsSNan_xor_sign] <;>
      assumption

theorem f32Sub_qeq {a a' b b' : BitVec 32} (ha : QEq a a') (hb : QEq b b') :
    f32Sub a b = f32Sub a' b' := by
  unfold f32Sub; exact f32Add_qeq ha hb.xor_sign

theorem f32Fma_qeq {a a' b b' c c' : BitVec 32} (ha : QEq a a') (hb : QEq b b') (hc : QEq c c') :
    f32Fma a b c = f32Fma a' b' c' := by
  rcases ha with rfl | ⟨ha, ha'⟩
  · rcases hb with rfl | ⟨hb, hb'⟩
    · rcases hc with rfl | ⟨hc, hc'⟩
      · rfl
      · rw [f32Fma_nan_3 (f32IsQNan_nan hc), f32Fma_nan_3 (f32IsQNan_nan hc')]
    · rw [f32Fma_nan_2 (f32IsQNan_nan hb), f32Fma_nan_2 (f32IsQNan_nan hb')]
  · rw [f32Fma_nan_1 (f32IsQNan_nan ha), f32Fma_nan_1 (f32IsQNan_nan ha')]

/-! ## The maximum -/

theorem f32Max_snan_l {a b : BitVec 32} (h : f32IsSNan a = true) : f32Max a b = a ||| 0x00400000#32 := by
  unfold f32Max; rw [if_pos h]

theorem f32Max_snan_r {a b : BitVec 32} (ha : f32IsSNan a = false) (h : f32IsSNan b = true) :
    f32Max a b = b ||| 0x00400000#32 := by
  unfold f32Max; rw [if_neg (by simp [ha]), if_pos h]

theorem f32Max_nan_l {a b : BitVec 32} (ha : f32IsSNan a = false) (hb : f32IsSNan b = false)
    (h : f32IsNan a = true) : f32Max a b = if f32IsNan b then a else b := by
  unfold f32Max; rw [if_neg (by simp [ha]), if_neg (by simp [hb]), if_pos h]

theorem f32Max_nan_r {a b : BitVec 32} (ha : f32IsSNan a = false) (hb : f32IsSNan b = false)
    (ha' : f32IsNan a = false) (h : f32IsNan b = true) : f32Max a b = a := by
  unfold f32Max; rw [if_neg (by simp [ha]), if_neg (by simp [hb]), if_neg (by simp [ha']), if_pos h]

theorem f32IsSNan_of_not_nan {a : BitVec 32} (h : f32IsNan a = false) : f32IsSNan a = false := by
  simp [f32IsSNan, h]

/-- Sign and magnitude determine the word. -/
theorem word_eq_of_sign_mag {a b : BitVec 32} (hs : f32Sign a = f32Sign b)
    (hm : a.toNat % 2 ^ 31 = b.toNat % 2 ^ 31) : a = b := by
  apply BitVec.eq_of_toNat_eq
  have ha := a.isLt
  have hb := b.isLt
  simp only [f32Sign, Nat.shiftRight_eq_div_pow] at hs
  have h31 : (2 : Nat) ^ 31 = 2147483648 := rfl
  have h32 : (2 : Nat) ^ 32 = 4294967296 := rfl
  rw [h31] at hs hm
  rw [h32] at ha hb
  have hd : a.toNat / 2147483648 = b.toNat / 2147483648 := by
    rcases Nat.lt_or_ge a.toNat 2147483648 with h1 | h1 <;>
      rcases Nat.lt_or_ge b.toNat 2147483648 with h2 | h2
    · omega
    · have e1 : a.toNat / 2147483648 = 0 := by omega
      have e2 : b.toNat / 2147483648 = 1 := by omega
      rw [e1, e2] at hs; simp at hs
    · have e1 : a.toNat / 2147483648 = 1 := by omega
      have e2 : b.toNat / 2147483648 = 0 := by omega
      rw [e1, e2] at hs; simp at hs
    · omega
  omega

/-- The numeric (non-NaN) branch of `f32Max`. -/
def maxNum (a b : BitVec 32) : BitVec 32 :=
  if (a.toNat % 2147483648 == 0 && b.toNat % 2147483648 == 0) = true then
    (if (f32Sign a && f32Sign b) = true then 0x80000000#32 else 0#32)
  else if (f32Sign a != f32Sign b) = true then (if f32Sign a = true then b else a)
  else if (!f32Sign a) = true then (if a.toNat % 2147483648 ≥ b.toNat % 2147483648 then a else b)
  else (if a.toNat % 2147483648 ≤ b.toNat % 2147483648 then a else b)

theorem f32Max_num {a b : BitVec 32} (ha : f32IsNan a = false) (hb : f32IsNan b = false) :
    f32Max a b = maxNum a b := by
  have hsa := f32IsSNan_of_not_nan ha
  have hsb := f32IsSNan_of_not_nan hb
  unfold f32Max maxNum
  simp only [hsa, hsb, ha, hb, Bool.false_eq_true, if_false]

theorem maxNum_comm (a b : BitVec 32) : maxNum a b = maxNum b a := by
  have hw : ∀ x y : BitVec 32, f32Sign x = f32Sign y → x.toNat % 2147483648 = y.toNat % 2147483648 →
      x = y := fun x y h1 h2 => word_eq_of_sign_mag h1 h2
  unfold maxNum
  cases hsa : f32Sign a <;> cases hsb : f32Sign b <;>
    simp only [Bool.and_eq_true, beq_iff_eq, bne_iff_ne, ne_eq, Bool.not_eq_true', Bool.false_eq_true,
      Bool.true_eq_false, not_false_eq_true, not_true_eq_false, Bool.and_false, Bool.and_true,
      Bool.not_false, Bool.not_true, if_true, if_false, reduceCtorEq] <;>
    split_ifs <;>
    first
    | rfl
    | (exact hw _ _ (by rw [hsa, hsb]) (by omega))
    | (exact hw _ _ (by rw [hsb, hsa]) (by omega))
    | (exfalso; omega)

/-- `f32Max` is commutative on non-NaN operands. -/
theorem f32Max_comm_num {a b : BitVec 32} (ha : f32IsNan a = false) (hb : f32IsNan b = false) :
    f32Max a b = f32Max b a := by
  rw [f32Max_num ha hb, f32Max_num hb ha, maxNum_comm]

/-- `f32Max` is congruent for `QEq`. -/
theorem f32Max_qeq {a a' b b' : BitVec 32} (ha : QEq a a') (hb : QEq b b') :
    QEq (f32Max a b) (f32Max a' b') := by
  rcases ha with rfl | ⟨ha, ha'⟩
  · rcases hb with rfl | ⟨hb, hb'⟩
    · exact QEq.refl _
    · have sb := f32IsQNan_snan hb
      have sb' := f32IsQNan_snan hb'
      have nb := f32IsQNan_nan hb
      have nb' := f32IsQNan_nan hb'
      cases hsa : f32IsSNan a
      · cases hna : f32IsNan a
        · rw [f32Max_nan_r hsa sb hna nb, f32Max_nan_r hsa sb' hna nb']; exact QEq.refl _
        · rw [f32Max_nan_l hsa sb hna, f32Max_nan_l hsa sb' hna, nb, nb']; exact QEq.refl _
      · rw [f32Max_snan_l hsa, f32Max_snan_l hsa]; exact QEq.refl _
  · have sa := f32IsQNan_snan ha
    have sa' := f32IsQNan_snan ha'
    have na := f32IsQNan_nan ha
    have na' := f32IsQNan_nan ha'
    rcases hb with rfl | ⟨hb, hb'⟩
    · cases hsb : f32IsSNan b
      · rw [f32Max_nan_l sa hsb na, f32Max_nan_l sa' hsb na']
        cases hnb : f32IsNan b
        · exact QEq.refl _
        · exact Or.inr ⟨ha, ha'⟩
      · rw [f32Max_snan_r sa hsb, f32Max_snan_r sa' hsb]; exact QEq.refl _
    · rw [f32Max_nan_l sa (f32IsQNan_snan hb) na, f32Max_nan_l sa' (f32IsQNan_snan hb') na',
        f32IsQNan_nan hb, f32IsQNan_nan hb']
      exact Or.inr ⟨ha, ha'⟩

/-- `f32Max` is commutative up to `QEq`. -/
theorem f32Max_comm_qeq (a b : BitVec 32) : QEq (f32Max a b) (f32Max b a) := by
  cases hsa : f32IsSNan a
  · cases hsb : f32IsSNan b
    · cases hna : f32IsNan a
      · cases hnb : f32IsNan b
        · exact QEq.of_eq (f32Max_comm_num hna hnb)
        · rw [f32Max_nan_r hsa hsb hna hnb, f32Max_nan_l hsb hsa hnb, hna]; exact QEq.refl _
      · cases hnb : f32IsNan b
        · rw [f32Max_nan_l hsa hsb hna, hnb, f32Max_nan_r hsb hsa hnb hna]; exact QEq.refl _
        · rw [f32Max_nan_l hsa hsb hna, hnb, f32Max_nan_l hsb hsa hnb, hna]
          exact Or.inr ⟨by simp [f32IsQNan, hna, hsa], by simp [f32IsQNan, hnb, hsb]⟩
    · rw [f32Max_snan_r hsa hsb, f32Max_snan_l hsb]; exact QEq.refl _
  · rw [f32Max_snan_l hsa]
    cases hsb : f32IsSNan b
    · rw [f32Max_snan_r hsb hsa]; exact QEq.refl _
    · rw [f32Max_snan_l hsb]
      exact Or.inr ⟨f32IsQNan_quiet (f32IsNan_of_snan hsa), f32IsQNan_quiet (f32IsNan_of_snan hsb)⟩

/-! ## Butterflies up to a congruence -/

/-- **Lane agreement up to a congruence**: if the combine is congruent and commutative up to an
equivalence `R`, the butterfly views of the lanes of a block of `2^k` lanes are `R`-related. -/
theorem bfly_lane_rel (comb : Word → Word → Word) (R : Word → Word → Prop)
    (hrefl : ∀ a, R a a) (htrans : ∀ a b c, R a b → R b c → R a c)
    (hcongr : ∀ a a' b b', R a a' → R b b' → R (comb a b) (comb a' b'))
    (hcomm : ∀ a b, R (comb a b) (comb b a))
    (f : Nat → Word) : ∀ (k i j : Nat), i >>> k = j >>> k → R (bfly comb f k i) (bfly comb f k j)
  | 0, i, j, h => by simp only [Nat.shiftRight_zero] at h; rw [h]; exact hrefl _
  | k + 1, i, j, h => by
      simp only [bfly]
      have hx : (i >>> k) >>> 1 = (j >>> k) >>> 1 := by
        rw [Nat.shiftRight_add, Nat.shiftRight_add] at h; exact h
      have IH := bfly_lane_rel comb R hrefl htrans hcongr hcomm f k
      have hij : i >>> k = j >>> k ∨ i >>> k = (j >>> k) ^^^ 1 := by
        generalize i >>> k = x at hx ⊢
        generalize j >>> k = y at hx ⊢
        rw [Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow] at hx
        simp only [pow_one] at hx
        rw [xor_one_eq]; split <;> omega
      rcases hij with hij | hij
      · exact hcongr _ _ _ _ (IH (i ^^^ 2 ^ k) (j ^^^ 2 ^ k) (by
          rw [shiftRight_xor_two_pow, shiftRight_xor_two_pow, hij])) (IH i j hij)
      · have h1 := IH i (j ^^^ 2 ^ k) (by rw [shiftRight_xor_two_pow, hij])
        have h2 := IH (i ^^^ 2 ^ k) j (by
          rw [shiftRight_xor_two_pow, hij, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero])
        exact htrans _ _ _ (hcongr _ _ _ _ h2 h1) (hcomm _ _)

/-- **The per-lane views of an `f32` max reduction agree up to quiet-NaN payloads.** -/
theorem bfly_fmax_lane_qeq (f : Nat → Word) (k i j : Nat) (hi : i < 2 ^ k) (hj : j < 2 ^ k) :
    QEq (bfly RedOp.fmax.comb f k i) (bfly RedOp.fmax.comb f k j) :=
  bfly_lane_rel _ QEq QEq.refl (fun _ _ _ h1 h2 => h1.trans h2)
    (fun _ _ _ _ h1 h2 => by simp only [RedOp.comb]; exact f32Max_qeq h1 h2)
    (fun a b => by simp only [RedOp.comb]; exact f32Max_comm_qeq a b) f k i j (by
      rw [Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt hi,
        Nat.div_eq_of_lt hj])

/-! ## The `f32` sum combine is the hardware addition -/

theorem f32Add_finite {a b : BitVec 32} (hna : f32IsNan a = false) (hnb : f32IsNan b = false)
    (hia : f32IsInf a = false) (hib : f32IsInf b = false) :
    f32Add a b = f32DyadicSum (f32ToDyadic a).1 (f32ToDyadic a).2.1 (f32ToDyadic a).2.2
      (f32ToDyadic b).1 (f32ToDyadic b).2.1 (f32ToDyadic b).2.2 := by
  unfold f32Add f32DyadicSum
  simp only [hna, hnb, hia, hib, Bool.or_false, Bool.false_and, Bool.false_eq_true, if_false]

/-- **`fma(a, 1.0, c) = a + c`** bit for bit. -/
theorem f32Fma_one_eq_add (a c : BitVec 32) : f32Fma a (natToF32Bits 1) c = f32Add a c := by
  cases hna : f32IsNan a
  · cases hnc : f32IsNan c
    · rw [F32Dyadic.natToF32Bits_one]
      have n1 : f32IsNan 0x3F800000#32 = false := by decide
      have i1 : f32IsInf 0x3F800000#32 = false := by decide
      have d1 : f32ToDyadic 0x3F800000#32 = (false, 2 ^ 23, -23) := by decide
      cases hia : f32IsInf a <;> cases hic : f32IsInf c
      · rw [f32Add_finite hna hnc hia hic]
        unfold f32Fma
        simp only [n1, i1, d1, hna, hnc, hia, hic, Bool.or_false, Bool.false_or, Bool.xor_false,
          Bool.false_and, Bool.and_false, Bool.not_false, Bool.false_eq_true, if_false]
        obtain ⟨sa, siga, ea⟩ := f32ToDyadic a
        obtain ⟨sc, sigc, ec⟩ := f32ToDyadic c
        simp only
        rw [show ea + -23 = ea - ((23 : Nat) : Int) by push_cast; ring, F32Dyadic.dyadicSum_shift]
      · -- c infinite, a finite
        unfold f32Fma f32Add
        simp only [n1, i1, d1, hna, hnc, hia, hic, Bool.or_false, Bool.false_or, Bool.xor_false,
          Bool.false_and, Bool.and_false, Bool.not_false, Bool.false_eq_true, if_false, if_true,
          Bool.true_and, Bool.and_true]
      · -- a infinite, c finite
        have h23 : ((2 : Nat) ^ 23 == 0) = false := by decide
        rcases F32Dyadic.inf_cases a hia with rfl | rfl
        · have n0 : f32IsNan 0x7F800000#32 = false := by decide
          have i0 : f32IsInf 0x7F800000#32 = true := by decide
          have s0 : (f32ToDyadic 0x7F800000#32).1 = false := by decide
          unfold f32Fma f32Add
          simp only [n0, i0, n1, i1, d1, s0, hnc, hic, h23, Bool.or_false, Bool.false_or,
            Bool.false_and, Bool.and_false, Bool.true_and, Bool.and_true, Bool.not_false,
            Bool.xor_false, Bool.false_eq_true, if_false, if_true, Bool.or_true]
        · have n0 : f32IsNan 0xFF800000#32 = false := by decide
          have i0 : f32IsInf 0xFF800000#32 = true := by decide
          have s0 : (f32ToDyadic 0xFF800000#32).1 = true := by decide
          unfold f32Fma f32Add
          simp only [n0, i0, n1, i1, d1, s0, hnc, hic, h23, Bool.or_false, Bool.false_or,
            Bool.false_and, Bool.and_false, Bool.true_and, Bool.and_true, Bool.not_false,
            Bool.xor_false, Bool.false_eq_true, if_false, if_true, Bool.or_true]
      · -- both infinite
        rcases F32Dyadic.inf_cases a hia with rfl | rfl <;>
          rcases F32Dyadic.inf_cases c hic with rfl | rfl <;> decide
    · rw [f32Fma_nan_3 hnc, f32Add_nan_r hnc]
  · rw [f32Fma_nan_1 hna, f32Add_nan_l hna]

/-- The `f32` sum combine of the tile semantics is `v_add_f32`. -/
theorem fsum_comb_eq_add (x y : Word) : (RedOp.word .fsum).comb x y = f32Add x y := by
  simp only [RedOp.comb, WordRedOp.combine]
  exact f32Fma_one_eq_add x y

/-! ## The canonical NaN and lane-free reductions -/

theorem canonNaN_of_qeq {a b : BitVec 32} (h : QEq a b) : canonNaN a = canonNaN b := by
  rcases h with rfl | ⟨ha, hb⟩
  · rfl
  · simp [canonNaN, f32IsQNan_nan ha, f32IsQNan_nan hb]

theorem canonNaN_of_not_nan {w : BitVec 32} (h : f32IsNan w = false) : canonNaN w = w := by
  simp [canonNaN, h]

theorem canonNaN_of_nan {w : BitVec 32} (h : f32IsNan w = true) : canonNaN w = 0x7FC00000#32 := by
  simp [canonNaN, h]

/-- Word reductions (`f32` sum, `u32` sum): all lanes of a block agree. -/
theorem bfly_word_lane_indep (op : WordRedOp) (f : Nat → Word) (k i : Nat) (hi : i < 2 ^ k) :
    bfly (RedOp.word op).comb f k i = bfly (RedOp.word op).comb f k 0 := by
  cases op
  · exact bfly_fsum_lane_indep f k i hi
  · exact bfly_usum_lane_indep f k i hi

/-- **Lane-free reductions**: after `RedOp.finish` (the canonical NaN for the `f32` maximum) the
butterfly view of every lane of a block of `2^k` lanes is the view of lane `0`. -/
theorem finish_lane (op : RedOp) (f : Nat → Word) (k i : Nat) (hi : i < 2 ^ k) :
    op.finish (bfly op.comb f k i) = op.finish (bfly op.comb f k 0) := by
  cases op with
  | word w =>
      show bfly (RedOp.word w).comb f k i = bfly (RedOp.word w).comb f k 0
      exact bfly_word_lane_indep w f k i hi
  | fmax =>
      show canonNaN _ = canonNaN _
      exact canonNaN_of_qeq (bfly_fmax_lane_qeq f k i 0 hi (Nat.two_pow_pos k))

/-! ## `x - (+0)` is the canonicalisation (the instruction the compiler emits) -/

theorem f32FromDyadic_subnormal (s : Bool) (frac : Nat) (h0 : frac ≠ 0) (h : frac < 2 ^ 23) :
    f32FromDyadic s frac (-149) = packF32Fields s 0 frac := by
  have hk : Nat.log2 frac < 23 := (Nat.log2_lt h0).2 h
  have c1 : (frac == 0) = false := by simp [h0]
  have c2 : ¬ ((255 : Int) ≤ -149 + (Nat.log2 frac : Int) + 127) := by omega
  have c3 : (-149 + (Nat.log2 frac : Int) + 127 ≤ 0) := by omega
  have c4 : ¬ (8388608 ≤ frac) := by omega
  have c5 : ¬ (2 ^ 23 ≤ frac) := by omega
  simp [f32FromDyadic, c1, c2, c3, c4, c5, h0]

theorem f32FromDyadic_normal (s : Bool) (e frac : Nat) (he0 : 0 < e) (he : e < 255) (h : frac < 2 ^ 23) :
    f32FromDyadic s (2 ^ 23 + frac) ((e : Int) - 150) = packF32Fields s e frac := by
  have hk : Nat.log2 (2 ^ 23 + frac) = 23 := by
    rw [Nat.log2_eq_iff (by positivity)]; constructor <;> omega
  have c1 : (2 ^ 23 + frac == 0) = false := by simp
  have c2 : ¬ ((255 : Int) ≤ (e : Int) - 150 + ((23 : Nat) : Int) + 127) := by omega
  have c3 : ¬ ((e : Int) - 150 + ((23 : Nat) : Int) + 127 ≤ 0) := by omega
  have c4 : ((e : Int) - 150 + ((23 : Nat) : Int) + 127).toNat = e := by omega
  unfold f32FromDyadic
  simp only [c1, hk, c2, c3, c4, Bool.false_eq_true, if_false, le_refl, if_true, Nat.sub_self,
    Nat.shiftLeft_zero, Nat.add_sub_cancel_left]

theorem exp_ne_255_of_finite {w : BitVec 32} (hn : f32IsNan w = false) (hi : f32IsInf w = false) :
    (w.toNat >>> 23) % 256 ≠ 255 := by
  intro h
  unfold f32IsNan at hn
  unfold f32IsInf at hi
  simp [h] at hn hi
  exact hi hn

/-- Decoding and re-encoding a finite non-zero word is the identity. -/
theorem f32FromDyadic_toDyadic (w : BitVec 32) (he : (w.toNat >>> 23) % 256 ≠ 255)
    (hs : (f32ToDyadic w).2.1 ≠ 0) :
    f32FromDyadic (f32ToDyadic w).1 (f32ToDyadic w).2.1 (f32ToDyadic w).2.2 = w := by
  have hlt := w.isLt
  rw [Nat.shiftRight_eq_div_pow] at he
  have hfr : w.toNat % 2 ^ 23 < 2 ^ 23 := Nat.mod_lt _ (by decide)
  unfold f32ToDyadic at hs ⊢
  simp only [Nat.shiftRight_eq_div_pow] at hs ⊢
  by_cases h0 : w.toNat / 2 ^ 23 % 256 = 0
  · simp only [h0, beq_self_eq_true, if_true] at hs ⊢
    rw [f32FromDyadic_subnormal _ _ hs hfr]
    apply BitVec.eq_of_toNat_eq
    simp only [packF32Fields, BitVec.toNat_ofNat]
    by_cases hsg : 2 ^ 31 ≤ w.toNat <;>
      simp only [hsg, decide_true, decide_false, if_true, if_false, Bool.false_eq_true] <;> omega
  · have hb : (w.toNat / 2 ^ 23 % 256 == 0) = false := beq_false_of_ne h0
    simp only [hb, Bool.false_eq_true, if_false] at hs ⊢
    rw [f32FromDyadic_normal _ _ _ (by omega) (by omega) hfr]
    apply BitVec.eq_of_toNat_eq
    simp only [packF32Fields, BitVec.toNat_ofNat]
    by_cases hsg : 2 ^ 31 ≤ w.toNat <;>
      simp only [hsg, decide_true, decide_false, if_true, if_false, Bool.false_eq_true] <;> omega

/-- A word with zero significand is a signed zero. -/
theorem zero_of_sig_zero (w : BitVec 32) (hs : (f32ToDyadic w).2.1 = 0) :
    w = if (f32ToDyadic w).1 then 0x80000000#32 else 0#32 := by
  have hlt := w.isLt
  unfold f32ToDyadic at hs ⊢
  simp only [Nat.shiftRight_eq_div_pow] at hs ⊢
  by_cases h0 : w.toNat / 2 ^ 23 % 256 = 0
  · simp only [h0, beq_self_eq_true, if_true] at hs ⊢
    apply BitVec.eq_of_toNat_eq
    by_cases hsg : 2 ^ 31 ≤ w.toNat
    · simp only [hsg, decide_true, if_true]
      show w.toNat = 2147483648
      omega
    · simp only [hsg, decide_false, Bool.false_eq_true, if_false]
      show w.toNat = 0
      omega
  · have hb : (w.toNat / 2 ^ 23 % 256 == 0) = false := beq_false_of_ne h0
    simp only [hb, Bool.false_eq_true, if_false] at hs
    omega

/-- **`x + (-0) = canonNaN x`** bit for bit. -/
theorem f32Add_negZero (w : BitVec 32) : f32Add w 0x80000000#32 = canonNaN w := by
  have nz : f32IsNan 0x80000000#32 = false := by decide
  have iz : f32IsInf 0x80000000#32 = false := by decide
  have dz : f32ToDyadic 0x80000000#32 = (true, 0, -149) := by decide
  cases hn : f32IsNan w
  · rw [canonNaN_of_not_nan hn]
    cases hi : f32IsInf w
    · rw [f32Add_finite hn nz hi iz, dz]
      unfold f32DyadicSum
      by_cases hs : (f32ToDyadic w).2.1 = 0
      · have hz := zero_of_sig_zero w hs
        simp only [hs, beq_self_eq_true, Bool.and_self, if_true, Bool.and_true]
        rw [hz]
        cases (f32ToDyadic w).1 <;> rfl
      · have hb : ((f32ToDyadic w).2.1 == 0) = false := by simp [hs]
        simp only [hb, Bool.false_and, Bool.false_eq_true, if_false, beq_self_eq_true, if_true]
        exact f32FromDyadic_toDyadic w (exp_ne_255_of_finite hn hi) hs
    · unfold f32Add
      simp [hn, nz, hi, iz]
  · rw [f32Add_nan_l hn, canonNaN_of_nan hn]

/-- **`x - (+0) = canonNaN x`**: the canonicalising instruction `v_sub_f32 r, r, 0.0`
(equivalently `v_add_f32 r, r, -0.0`). -/
theorem f32Sub_zero_canon (w : BitVec 32) : f32Sub w 0#32 = canonNaN w := by
  unfold f32Sub
  rw [show (0#32 ^^^ 0x80000000#32 : BitVec 32) = 0x80000000#32 by decide]
  exact f32Add_negZero w

end OpLean.TileLang
