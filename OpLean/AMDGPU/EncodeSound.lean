/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.Rdna3DecodeCore
public import OpLean.Lang.CompileCore

/-!
# Zero-Mathlib Formal Instruction Encode → Decode Soundness (`OpLean.AMDGPU.EncodeSound`)

Machine-checked Lean 4 verification closing the encoding trust gap between `Cdna3Program` /
`Cdna3Instr` and emitted 32/64-bit little-endian AMDGPU machine words for both RDNA3 (`gfx1100`)
and CDNA3 (`gfx942`):
* Universal `extractBitRanges` / `insertBitRanges` bitfield codecs algebra:
  `extractBitRanges_insertBitRanges_same`, `extractBitRanges_insertBitRanges_disjoint`,
  and `insertBitRanges_preserves_mask`.
* Exact little-endian byte serialization round-trips (`decodeU32LE_encodeU32LE`,
  `decodeU64LE_encodeU64LE`) and AMDGPU operand codec inverses (`encodeSrc512Spec`,
  `encodeValuSrcSpec`, `SBASE`/`SRSRC` alignment, 16-bit `DS` offset split/reassembly).
* Complete prefix-free binary codecs & universal round-trip theorems covering all 12 RDNA3
  (`gfx1100`) formats (`Rdna3DecodedWord.decodeWord_encodeWord`, `Rdna3DecodedWord.decodeBytes_encodeBytes`)
  and all 13 CDNA3 (`gfx942`) formats (`Cdna3DecodedWord.decodeWord_encodeWord`,
  `Cdna3DecodedWord.decodeBytes_encodeBytes`), plus instruction-level lower-and-decode soundness
  (`rdna3_encode_decode_instr_sound`, `cdna3_encode_decode_instr_sound`).
-/

@[expose] public section

namespace OpLean.AMDGPU

open OpLean.Lang

/-! ## 1. Universal `extractBitRanges` / `insertBitRanges` Bitfield Algebra -/

/-- Total width (in bits) spanned by a sequence of `(bitOffset, bitCount)` slices. -/
def totalBits (ranges : List (Nat × Nat)) : Nat :=
  ranges.foldl (fun acc r => acc + r.2) 0

/-- Membership of bit position `i` inside a single slice `(bitOff, bitCnt)`. -/
def InBitRange (r : Nat × Nat) (i : Nat) : Prop :=
  r.1 ≤ i ∧ i < r.1 + r.2

/-- Membership of bit position `i` inside any slice of `rs`. -/
def InRanges (rs : List (Nat × Nat)) (i : Nat) : Prop :=
  ∃ r ∈ rs, InBitRange r i

/-- Structural well-formedness of a bitfield slice list inside a 64-bit word:
each slice lies within bits `[0, 64)` and consecutive slices are pairwise disjoint. -/
inductive ValidBitRanges : List (Nat × Nat) → Prop where
  | nil : ValidBitRanges []
  | cons {off cnt : Nat} {rest : List (Nat × Nat)} :
      off + cnt ≤ 64 →
      (∀ i, InBitRange (off, cnt) i → ¬ InRanges rest i) →
      ValidBitRanges rest →
      ValidBitRanges ((off, cnt) :: rest)

/-- Pairwise bit-disjointness of two bitfield slice lists. -/
def DisjointBitRanges (rs₁ rs₂ : List (Nat × Nat)) : Prop :=
  ∀ i, InRanges rs₁ i → ¬ InRanges rs₂ i

theorem InRanges_nil (i : Nat) : ¬ InRanges [] i := by
  intro ⟨r, hm, _⟩
  cases hm

theorem InRanges_cons {r : Nat × Nat} {rs : List (Nat × Nat)} {i : Nat} :
    InRanges (r :: rs) i ↔ InBitRange r i ∨ InRanges rs i := by
  constructor
  · intro ⟨r', hm, hi⟩
    rcases List.mem_cons.mp hm with rfl | hrest
    · exact Or.inl hi
    · exact Or.inr ⟨r', hrest, hi⟩
  · intro h
    rcases h with hi | ⟨r', hrest, hi⟩
    · exact ⟨r, List.mem_cons_self, hi⟩
    · exact ⟨r', List.mem_cons_of_mem r hrest, hi⟩

theorem inBitRangeBool_iff (r : Nat × Nat) (i : Nat) :
    (r.1 ≤ i && i < r.1 + r.2) = true ↔ InBitRange r i := by
  simp only [InBitRange, Bool.and_eq_true, decide_eq_true_iff]

/-- Decidable check for `ValidBitRanges` when all slices fit in `[0, 64)`. -/
def checkValidBitRangesBool : List (Nat × Nat) → Bool
  | [] => true
  | (off, cnt) :: rest =>
      decide (off + cnt ≤ 64) &&
      (List.range 64).all (fun i =>
        if off ≤ i && i < off + cnt then
          !(rest.any (fun r => r.1 ≤ i && i < r.1 + r.2))
        else true) &&
      checkValidBitRangesBool rest

theorem checkValidBitRangesBool_sound :
    ∀ rs : List (Nat × Nat), checkValidBitRangesBool rs = true → ValidBitRanges rs
  | [], _ => ValidBitRanges.nil
  | (off, cnt) :: rest, h => by
      unfold checkValidBitRangesBool at h
      simp only [Bool.and_eq_true, decide_eq_true_iff, List.all_eq_true, List.mem_range] at h
      obtain ⟨⟨hoff, hall⟩, hrest⟩ := h
      refine ValidBitRanges.cons hoff ?_ (checkValidBitRangesBool_sound rest hrest)
      intro i hi ⟨r, hr, hir⟩
      have hi64 : i < 64 := by
        dsimp only [InBitRange] at hi
        omega
      have halli := hall i hi64
      dsimp only [InBitRange] at hi
      simp only [hi, and_self, ↓reduceIte, Bool.not_eq_true', List.any_eq_false] at halli
      exact False.elim ((halli r hr) ((inBitRangeBool_iff r i).mpr hir))

/-- Decidable check for `DisjointBitRanges rs₁ rs₂` provided `rs₁` fits in `[0, 64)`. -/
def checkDisjointBitRangesBool (rs₁ rs₂ : List (Nat × Nat)) : Bool :=
  rs₁.all (fun r => decide (r.1 + r.2 ≤ 64)) &&
  (List.range 64).all (fun i =>
    !(rs₁.any (fun r => r.1 ≤ i && i < r.1 + r.2) &&
      rs₂.any (fun r => r.1 ≤ i && i < r.1 + r.2)))

theorem checkDisjointBitRangesBool_sound (rs₁ rs₂ : List (Nat × Nat))
    (h : checkDisjointBitRangesBool rs₁ rs₂ = true) :
    DisjointBitRanges rs₁ rs₂ := by
  intro i ⟨r1, hr1, hi1⟩ ⟨r2, hr2, hi2⟩
  simp only [checkDisjointBitRangesBool, Bool.and_eq_true, List.all_eq_true,
    decide_eq_true_iff, List.mem_range, Bool.not_eq_true'] at h
  have hr1_64 := h.1 r1 hr1
  have hi64 : i < 64 := by dsimp only [InBitRange] at hi1; omega
  have hall := h.2 i hi64
  have h1 : (rs₁.any (fun r => r.1 ≤ i && i < r.1 + r.2)) = true :=
    List.any_eq_true.mpr ⟨r1, hr1, (inBitRangeBool_iff r1 i).mpr hi1⟩
  have h2 : (rs₂.any (fun r => r.1 ≤ i && i < r.1 + r.2)) = true :=
    List.any_eq_true.mpr ⟨r2, hr2, (inBitRangeBool_iff r2 i).mpr hi2⟩
  rw [h1, h2] at hall
  cases hall

theorem one_shiftLeft_eq_two_pow (n : Nat) : 1 <<< n = 2 ^ n := by
  rw [Nat.shiftLeft_eq, Nat.one_mul]

private theorem two_pow_pos (n : Nat) : 0 < 2 ^ n :=
  Nat.pow_pos (by omega)

theorem testBit_pow2_sub_one : ∀ (i n : Nat), (2 ^ n - 1).testBit i = decide (i < n)
  | 0, 0 => by decide
  | 0, n + 1 => by
      have hp : 1 ≤ 2 ^ n := two_pow_pos n
      have hdiv : (2 ^ (n + 1) - 1) % 2 = 1 := by
        rw [Nat.pow_succ]
        omega
      have htb : (2 ^ (n + 1) - 1).testBit 0 = true := by
        simp [Nat.testBit_zero, hdiv]
      rw [htb]
      simp
  | i + 1, 0 => by simp
  | i + 1, n + 1 => by
      have hp : 1 ≤ 2 ^ n := two_pow_pos n
      have hdiv : (2 ^ (n + 1) - 1) / 2 = 2 ^ n - 1 := by
        rw [Nat.pow_succ]
        omega
      rw [Nat.testBit_succ, hdiv, testBit_pow2_sub_one i n]
      simp

private theorem nat_lt_pow2_64_of_testBit {x : Nat}
    (h : ∀ i, 64 ≤ i → x.testBit i = false) : x < 2 ^ 64 := by
  have heq : x = x &&& (2 ^ 64 - 1) := by
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_and, testBit_pow2_sub_one]
    by_cases hi : i < 64
    · simp [hi]
    · have hi64 : 64 ≤ i := by omega
      simp [hi, h i hi64]
  have hle : x &&& (2 ^ 64 - 1) ≤ 2 ^ 64 - 1 := Nat.and_le_right
  omega

private theorem nat_xor_eq_hxor (a b : Nat) : Nat.xor a b = a ^^^ b := rfl

private theorem testBit_two_pow_64_sub_one_xor_shift
    (cnt off j : Nat) (hbound : off + cnt ≤ 64) :
    (Nat.xor (2 ^ 64 - 1) (((1 <<< cnt) - 1) <<< off)).testBit j =
      (decide (j < 64) && !(decide (off ≤ j) && decide (j < off + cnt))) := by
  rw [nat_xor_eq_hxor, Nat.testBit_xor, testBit_pow2_sub_one, Nat.testBit_shiftLeft,
    one_shiftLeft_eq_two_pow, testBit_pow2_sub_one]
  have hand : (decide (off ≤ j) && decide (j - off < cnt)) =
      (decide (off ≤ j) && decide (j < off + cnt)) := by
    by_cases ho : off ≤ j <;> by_cases hc : j < off + cnt
    · have hsub : j - off < cnt := by omega
      simp [ho, hc, hsub]
    · have hsub : ¬ (j - off < cnt) := by omega
      simp [ho, hc, hsub]
    · simp [ho]
    · simp [ho]
  rw [hand]
  by_cases hj64 : j < 64
  · rw [decide_eq_true hj64]
    by_cases hbc : (decide (off ≤ j) && decide (j < off + cnt)) = true
    · rw [hbc]; decide
    · have hbcF : (decide (off ≤ j) && decide (j < off + cnt)) = false := by
        cases h : decide (off ≤ j) && decide (j < off + cnt) <;> simp_all
      rw [hbcF]; decide
  · have h64F : ¬ (j < 64) := hj64
    have hbcF : (decide (off ≤ j) && decide (j < off + cnt)) = false := by
      by_cases h1 : off ≤ j <;> by_cases h2 : j < off + cnt <;> simp [h1, h2]; omega
    rw [decide_eq_false h64F, hbcF]; decide

/-- Single step inside `insertBitRanges`. -/
@[inline] def insertRangeStep (val : Nat) (acc : Nat × Nat) (rng : Nat × Nat) : Nat × Nat :=
  let word := acc.1
  let shift := acc.2
  let bitOff := rng.1
  let bitCnt := rng.2
  let mask := (1 <<< bitCnt) - 1
  let cleared := word &&& (Nat.xor (Nat.pow 2 64 - 1) (mask <<< bitOff))
  let slice := (val >>> shift) &&& mask
  (cleared ||| (slice <<< bitOff), shift + bitCnt)

/-- Single step inside `extractBitRanges`. -/
@[inline] def extractRangeStep (qNat : Nat) (acc : Nat × Nat) (rng : Nat × Nat) : Nat × Nat :=
  let val := acc.1
  let shift := acc.2
  let bitOff := rng.1
  let bitCnt := rng.2
  let part := (qNat >>> bitOff) &&& ((1 <<< bitCnt) - 1)
  (val ||| (part <<< shift), shift + bitCnt)

private theorem insertRangeStep_spec (val word shift off cnt : Nat)
    (hw : word < 2 ^ 64) (hb : off + cnt ≤ 64) :
    let res := insertRangeStep val (word, shift) (off, cnt)
    res.2 = shift + cnt ∧
    res.1 < 2 ^ 64 ∧
    (∀ i, InBitRange (off, cnt) i → res.1.testBit i = val.testBit (shift + (i - off))) ∧
    (∀ i, ¬ InBitRange (off, cnt) i → res.1.testBit i = word.testBit i) := by
  dsimp only [insertRangeStep]
  have hbit : ∀ i,
      (((word &&& Nat.xor (Nat.pow 2 64 - 1) (((1 <<< cnt) - 1) <<< off)) |||
        (((val >>> shift) &&& ((1 <<< cnt) - 1)) <<< off)).testBit i) =
      if off ≤ i ∧ i < off + cnt then val.testBit (shift + (i - off))
      else word.testBit i := by
    intro i
    change ((word &&& Nat.xor (2 ^ 64 - 1) (((1 <<< cnt) - 1) <<< off)) |||
        (((val >>> shift) &&& ((1 <<< cnt) - 1)) <<< off)).testBit i = _
    rw [Nat.testBit_or, Nat.testBit_and, testBit_two_pow_64_sub_one_xor_shift cnt off i hb,
      Nat.testBit_shiftLeft, Nat.testBit_and, one_shiftLeft_eq_two_pow, testBit_pow2_sub_one,
      Nat.testBit_shiftRight]
    by_cases hi64 : i < 64
    · by_cases hin : off ≤ i ∧ i < off + cnt
      · have h3 : decide (i - off < cnt) = true := decide_eq_true (by omega)
        simp [hi64, hin, h3]
      · simp only [hin, ↓reduceIte]
        have hnot : (decide (off ≤ i) && decide (i < off + cnt)) = false := by
          by_cases ho : off ≤ i <;> by_cases hc : i < off + cnt <;> simp_all
        have hsubF : (decide (off ≤ i) && decide (i - off < cnt)) = false := by
          by_cases ho : off ≤ i
          · have hlt : ¬ (i - off < cnt) := by omega
            simp [ho, hlt]
          · simp [ho]
        rw [decide_eq_true hi64, hnot]
        by_cases ho : off ≤ i
        · have hlt : ¬ (i - off < cnt) := by omega
          simp [ho, hlt]
        · simp [ho]
    · have hin : ¬ (off ≤ i ∧ i < off + cnt) := by omega
      have hw0 : word.testBit i = false :=
        Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hw (Nat.pow_le_pow_right (by omega) (by omega : 64 ≤ i)))
      have hi64f : decide (i < 64) = false := decide_eq_false hi64
      simp only [hin, ↓reduceIte, hw0, hi64f, Bool.false_and, Bool.and_false, Bool.false_or]
      by_cases ho : off ≤ i
      · have hlt : ¬ (i - off < cnt) := by omega
        simp [ho, hlt]
      · simp [ho]
  refine ⟨rfl, ?_, ?_, ?_⟩
  · apply nat_lt_pow2_64_of_testBit
    intro i hi64
    rw [hbit i]
    split
    · omega
    · exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hw (Nat.pow_le_pow_right (by omega) hi64))
  · intro i hin
    dsimp only [InBitRange] at hin
    rw [hbit i]
    split
    · rfl
    · contradiction
  · intro i hout
    rw [hbit i]
    split
    · rename_i hc
      exact False.elim (hout hc)
    · rfl

private theorem totalBits_foldl_shift (rs : List (Nat × Nat)) (s : Nat) :
    (rs.foldl (fun acc r => acc + r.2) s) = s + totalBits rs := by
  induction rs generalizing s with
  | nil => simp [totalBits]
  | cons r rest ih =>
      unfold totalBits
      simp only [List.foldl_cons, Nat.zero_add]
      rw [ih (s + r.2), ih r.2]
      omega

private theorem insertRanges_foldl_info (rs : List (Nat × Nat)) (val word shift : Nat)
    (hw : word < 2 ^ 64) (hv : ValidBitRanges rs) :
    let res := rs.foldl (insertRangeStep val) (word, shift)
    res.2 = shift + totalBits rs ∧
    res.1 < 2 ^ 64 ∧
    (∀ i, ¬ InRanges rs i → res.1.testBit i = word.testBit i) := by
  induction hv generalizing word shift with
  | nil =>
      refine ⟨by simp [totalBits], hw, fun _ _ => rfl⟩
  | @cons off cnt rest hb hdisj hvRest ih =>
      dsimp only [List.foldl_cons]
      have hs := insertRangeStep_spec val word shift off cnt hw hb
      have hRest := ih (insertRangeStep val (word, shift) (off, cnt)).1 (shift + cnt) hs.2.1
      have hsEq : insertRangeStep val (word, shift) (off, cnt) =
          ((insertRangeStep val (word, shift) (off, cnt)).1, shift + cnt) := rfl
      refine ⟨?_, ?_, ?_⟩
      · rw [hsEq, hRest.1]
        have ht : totalBits ((off, cnt) :: rest) = cnt + totalBits rest := by
          simpa [totalBits] using totalBits_foldl_shift rest cnt
        rw [ht]
        omega
      · rw [hsEq]
        exact hRest.2.1
      · intro i hnot
        have hnotRest : ¬ InRanges rest i := fun h => hnot (InRanges_cons.mpr (Or.inr h))
        have hnotHead : ¬ InBitRange (off, cnt) i := fun h => hnot (InRanges_cons.mpr (Or.inl h))
        rw [hsEq, hRest.2.2 i hnotRest, hs.2.2.2 i hnotHead]

private theorem extract_insert_aux (rs : List (Nat × Nat)) (hv : ValidBitRanges rs) :
    ∀ (val word shift v0 : Nat),
      word < 2 ^ 64 →
      (∀ j, shift ≤ j → v0.testBit j = false) →
      ∀ j,
        (rs.foldl (extractRangeStep (rs.foldl (insertRangeStep val) (word, shift)).1) (v0, shift)).1.testBit j =
          if j < shift then v0.testBit j
          else if j < shift + totalBits rs then val.testBit j
          else false := by
  induction hv with
  | nil =>
      intro val word shift v0 _ hv0 j
      simp only [List.foldl_nil, totalBits, Nat.add_zero]
      by_cases hj : j < shift
      · simp [hj]
      · have hge : shift ≤ j := by omega
        simp [hj, hv0 j hge]
  | @cons off cnt rest hb hdisj hvRest ih =>
      intro val word shift v0 hw hv0 j
      dsimp only [List.foldl_cons]
      have hs := insertRangeStep_spec val word shift off cnt hw hb
      let w1 := (insertRangeStep val (word, shift) (off, cnt)).1
      have hsEq : insertRangeStep val (word, shift) (off, cnt) = (w1, shift + cnt) := rfl
      have hinfoRest := insertRanges_foldl_info rest val w1 (shift + cnt) hs.2.1 hvRest
      let wF := (rest.foldl (insertRangeStep val) (w1, shift + cnt)).1
      have hwF_head : ∀ i, InBitRange (off, cnt) i → wF.testBit i = val.testBit (shift + (i - off)) := by
        intro i hi
        have hnotRest : ¬ InRanges rest i := hdisj i hi
        rw [hinfoRest.2.2 i hnotRest]
        exact hs.2.2.1 i hi
      let part := (wF >>> off) &&& ((1 <<< cnt) - 1)
      have hpart : ∀ k, part.testBit k = (decide (k < cnt) && val.testBit (shift + k)) := by
        intro k
        simp only [part, Nat.testBit_and, Nat.testBit_shiftRight, one_shiftLeft_eq_two_pow,
          testBit_pow2_sub_one]
        by_cases hk : k < cnt
        · have hin : InBitRange (off, cnt) (off + k) := ⟨by omega, by omega⟩
          rw [hwF_head (off + k) hin]
          simp [hk, show off + k - off = k by omega]
        · simp [hk]
      let v1 := v0 ||| (part <<< shift)
      have hv1_hi : ∀ i, shift + cnt ≤ i → v1.testBit i = false := by
        intro i hi
        simp only [v1, Nat.testBit_or, Nat.testBit_shiftLeft]
        have hv0i : v0.testBit i = false := hv0 i (by omega)
        have hlt : ¬ (i - shift < cnt) := by omega
        by_cases hsi : shift ≤ i
        · rw [hpart (i - shift)]
          simp [hv0i, hsi, hlt]
        · simp [hv0i, hsi]
      have hv1_eq : ∀ i, v1.testBit i =
          if i < shift then v0.testBit i else if i < shift + cnt then val.testBit i else false := by
        intro i
        by_cases his : i < shift
        · have hnsi : ¬ (shift ≤ i) := by omega
          simp [v1, Nat.testBit_or, Nat.testBit_shiftLeft, his, hnsi]
        · have hsi : shift ≤ i := by omega
          by_cases hic : i < shift + cnt
          · have hv0i : v0.testBit i = false := hv0 i hsi
            have hkc : i - shift < cnt := by omega
            simp only [v1, Nat.testBit_or, Nat.testBit_shiftLeft, hv0i, Bool.false_or, hsi,
              decide_true, Bool.true_and, his, ↓reduceIte, hic]
            rw [hpart (i - shift)]
            simp [hkc, show shift + (i - shift) = i by omega]
          · have hi2 : shift + cnt ≤ i := by omega
            simp [his, hic, hv1_hi i hi2]
      have hRestEq := ih val w1 (shift + cnt) v1 hs.2.1 hv1_hi j
      have ht : totalBits ((off, cnt) :: rest) = cnt + totalBits rest := by
        simpa [totalBits] using totalBits_foldl_shift rest cnt
      have hStepExtract : extractRangeStep wF (v0, shift) (off, cnt) = (v1, shift + cnt) := rfl
      have hFoldSame :
          (rest.foldl (insertRangeStep val) (insertRangeStep val (word, shift) (off, cnt))).1 = wF := rfl
      rw [hFoldSame, hStepExtract, hRestEq, hv1_eq j, ht]
      by_cases h1 : j < shift
      · have h2 : j < shift + cnt := by omega
        simp [h1, h2]
      · by_cases h2 : j < shift + cnt
        · have h3 : j < shift + (cnt + totalBits rest) := by omega
          simp [h1, h2, h3]
        · have hord : shift + cnt + totalBits rest = shift + (cnt + totalBits rest) := by omega
          rw [hord]
          simp [h1, h2]

/-- Total bitfield round-trip modulo `2 ^ totalBits rs`. -/
theorem extractBitRanges_insertBitRanges_mod (base : UInt64) (rs : List (Nat × Nat)) (val : Nat)
    (hv : ValidBitRanges rs) :
    extractBitRanges (insertBitRanges base rs val) rs = val % 2 ^ totalBits rs := by
  have hinfo := insertRanges_foldl_info rs val base.toNat 0 base.toNat_lt hv
  have hwLt : (rs.foldl (insertRangeStep val) (base.toNat, 0)).1 < 2 ^ 64 := hinfo.2.1
  have hToNat : (insertBitRanges base rs val).toNat =
      (rs.foldl (insertRangeStep val) (base.toNat, 0)).1 := by
    unfold insertBitRanges
    dsimp only
    change (UInt64.ofNat (rs.foldl (insertRangeStep val) (base.toNat, 0)).1).toNat = _
    rw [UInt64.toNat_ofNat', Nat.mod_eq_of_lt hwLt]
  unfold extractBitRanges
  dsimp only
  change (rs.foldl (extractRangeStep (insertBitRanges base rs val).toNat) (0, 0)).1 = _
  rw [hToNat]
  apply Nat.eq_of_testBit_eq
  intro j
  have haux := extract_insert_aux rs hv val base.toNat 0 0 base.toNat_lt (by simp) j
  rw [haux, Nat.zero_add, Nat.testBit_mod_two_pow]
  by_cases hj : j < totalBits rs
  · simp [hj]
  · simp [hj]

/-- Exact bitfield round-trip when `val < 2 ^ totalBits rs`. -/
theorem extractBitRanges_insertBitRanges_same (base : UInt64) (rs : List (Nat × Nat)) (val : Nat)
    (hv : ValidBitRanges rs) (hlt : val < 2 ^ totalBits rs) :
    extractBitRanges (insertBitRanges base rs val) rs = val := by
  rw [extractBitRanges_insertBitRanges_mod base rs val hv, Nat.mod_eq_of_lt hlt]

private theorem extractRanges_foldl_congr (q₁ q₂ : Nat) (rs : List (Nat × Nat))
    (hagree : ∀ i, InRanges rs i → q₁.testBit i = q₂.testBit i) :
    ∀ acc : Nat × Nat,
      rs.foldl (extractRangeStep q₁) acc = rs.foldl (extractRangeStep q₂) acc := by
  induction rs with
  | nil => intro acc; rfl
  | cons r rest ih =>
      intro acc
      simp only [List.foldl_cons]
      have hpart : ((q₁ >>> r.1) &&& ((1 <<< r.2) - 1)) = ((q₂ >>> r.1) &&& ((1 <<< r.2) - 1)) := by
        apply Nat.eq_of_testBit_eq
        intro k
        simp only [Nat.testBit_and, Nat.testBit_shiftRight, one_shiftLeft_eq_two_pow,
          testBit_pow2_sub_one]
        by_cases hk : k < r.2
        · have hin : InRanges (r :: rest) (r.1 + k) :=
            InRanges_cons.mpr (Or.inl ⟨by omega, by omega⟩)
          simp [hk, hagree (r.1 + k) hin]
        · simp [hk]
      have hstep : extractRangeStep q₁ acc r = extractRangeStep q₂ acc r := by
        unfold extractRangeStep
        dsimp only
        rw [hpart]
      rw [hstep]
      exact ih (fun i hi => hagree i (InRanges_cons.mpr (Or.inr hi))) _

/-- Non-interference: inserting into `rs₁` leaves every disjoint slice `rs₂` untouched. -/
theorem extractBitRanges_insertBitRanges_disjoint (base : UInt64)
    (rs₁ rs₂ : List (Nat × Nat)) (val : Nat)
    (hv : ValidBitRanges rs₁) (hdisj : DisjointBitRanges rs₁ rs₂) :
    extractBitRanges (insertBitRanges base rs₁ val) rs₂ = extractBitRanges base rs₂ := by
  have hinfo := insertRanges_foldl_info rs₁ val base.toNat 0 base.toNat_lt hv
  have hToNat : (insertBitRanges base rs₁ val).toNat =
      (rs₁.foldl (insertRangeStep val) (base.toNat, 0)).1 := by
    unfold insertBitRanges
    dsimp only
    change (UInt64.ofNat (rs₁.foldl (insertRangeStep val) (base.toNat, 0)).1).toNat = _
    rw [UInt64.toNat_ofNat', Nat.mod_eq_of_lt hinfo.2.1]
  unfold extractBitRanges
  have hagree : ∀ i, InRanges rs₂ i →
      (insertBitRanges base rs₁ val).toNat.testBit i = base.toNat.testBit i := by
    intro i hi2
    rw [hToNat]
    have hnot1 : ¬ InRanges rs₁ i := fun hi1 => hdisj i hi1 hi2
    exact hinfo.2.2 i hnot1
  have hfold := extractRanges_foldl_congr (insertBitRanges base rs₁ val).toNat base.toNat rs₂ hagree (0, 0)
  change (rs₂.foldl (extractRangeStep (insertBitRanges base rs₁ val).toNat) (0, 0)).1 =
      (rs₂.foldl (extractRangeStep base.toNat) (0, 0)).1
  rw [hfold]

/-- Bitmask non-interference: bits under `maskLo` outside `rs` are preserved by `insertBitRanges`. -/
theorem insertBitRanges_preserves_mask (base : UInt64) (rs : List (Nat × Nat)) (val maskLo : Nat)
    (hv : ValidBitRanges rs)
    (hdisj : ∀ i, maskLo.testBit i = true → ¬ InRanges rs i) :
    ((insertBitRanges base rs val).toNat &&& maskLo) = (base.toNat &&& maskLo) := by
  have hinfo := insertRanges_foldl_info rs val base.toNat 0 base.toNat_lt hv
  have hToNat : (insertBitRanges base rs val).toNat =
      (rs.foldl (insertRangeStep val) (base.toNat, 0)).1 := by
    unfold insertBitRanges
    dsimp only
    change (UInt64.ofNat (rs.foldl (insertRangeStep val) (base.toNat, 0)).1).toNat = _
    rw [UInt64.toNat_ofNat', Nat.mod_eq_of_lt hinfo.2.1]
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_and, Nat.testBit_and]
  by_cases hm : maskLo.testBit i = true
  · rw [hToNat, hinfo.2.2 i (hdisj i hm), hm]
  · simp [hm]

/-! ## 2. Little-Endian Word Serialization & AMDGPU Operand Codec Soundness -/

/-- Little-endian 32-bit byte encoder (matching `AmdgpuCoEmitter.pushU32LE`). -/
@[inline] def encodeU32LE (w : UInt32) : ByteArray :=
  let v := w.toNat
  ByteArray.mk
    #[ UInt8.ofNat (v &&& 0xFF)
     , UInt8.ofNat ((v >>> 8) &&& 0xFF)
     , UInt8.ofNat ((v >>> 16) &&& 0xFF)
     , UInt8.ofNat ((v >>> 24) &&& 0xFF) ]

/-- Little-endian 32-bit byte decoder (matching `AmdgpuCoDecoder.readU32LE`). -/
@[inline] def decodeU32LE (bs : ByteArray) (off : Nat) : UInt32 :=
  if off + 4 ≤ bs.size then
    let b0 := bs[off]!.toNat
    let b1 := bs[off + 1]!.toNat
    let b2 := bs[off + 2]!.toNat
    let b3 := bs[off + 3]!.toNat
    UInt32.ofNat (b0 ||| (b1 <<< 8) ||| (b2 <<< 16) ||| (b3 <<< 24))
  else 0

/-- Little-endian 64-bit word encoder (two consecutive LE dwords). -/
@[inline] def encodeU64LE (q : UInt64) : ByteArray :=
  let v := q.toNat
  let lo := v &&& 0xFFFFFFFF
  let hi := (v >>> 32) &&& 0xFFFFFFFF
  ByteArray.mk
    #[ UInt8.ofNat (lo &&& 0xFF)
     , UInt8.ofNat ((lo >>> 8) &&& 0xFF)
     , UInt8.ofNat ((lo >>> 16) &&& 0xFF)
     , UInt8.ofNat ((lo >>> 24) &&& 0xFF)
     , UInt8.ofNat (hi &&& 0xFF)
     , UInt8.ofNat ((hi >>> 8) &&& 0xFF)
     , UInt8.ofNat ((hi >>> 16) &&& 0xFF)
     , UInt8.ofNat ((hi >>> 24) &&& 0xFF) ]

/-- Little-endian 64-bit word decoder from two consecutive LE dwords. -/
@[inline] def decodeU64LE (bs : ByteArray) (off : Nat) : UInt64 :=
  if off + 8 ≤ bs.size then
    let w0 := decodeU32LE bs off
    let w1 := decodeU32LE bs (off + 4)
    w0.toUInt64 ||| (w1.toUInt64 <<< 32)
  else 0

private theorem u8_toNat_ofNat_and_ff (x : Nat) : (UInt8.ofNat (x &&& 0xFF)).toNat = x &&& 0xFF := by
  have hle : x &&& 0xFF ≤ 0xFF := Nat.and_le_right
  change (x &&& 0xFF) % 2 ^ 8 = x &&& 0xFF
  exact Nat.mod_eq_of_lt (by omega)

private theorem byteReassemble32_eq {x : Nat} (hx : x < 2 ^ 32) :
    (x &&& 0xFF) ||| (((x >>> 8) &&& 0xFF) <<< 8) |||
      (((x >>> 16) &&& 0xFF) <<< 16) ||| (((x >>> 24) &&& 0xFF) <<< 24) = x := by
  apply Nat.eq_of_testBit_eq
  intro i
  have hhi : ∀ k ≥ 32, x.testBit k = false := fun k hk =>
    Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hx (Nat.pow_le_pow_right (by omega) hk))
  have h255 : ∀ k, (255 : Nat).testBit k = decide (k < 8) := fun k => testBit_pow2_sub_one k 8
  simp only [Nat.testBit_or, Nat.testBit_shiftLeft, Nat.testBit_and, Nat.testBit_shiftRight, h255]
  by_cases h0 : i < 8
  · have h1 : ¬ (8 ≤ i) := by omega
    have h2 : ¬ (16 ≤ i) := by omega
    have h3 : ¬ (24 ≤ i) := by omega
    simp [h0, h1, h2, h3]
  · by_cases h1 : i < 16
    · have h0' : 8 ≤ i := by omega
      have h1' : i - 8 < 8 := by omega
      have h2 : ¬ (16 ≤ i) := by omega
      have h3 : ¬ (24 ≤ i) := by omega
      simp [h0, h0', h1', h2, h3, show 8 + (i - 8) = i by omega]
    · by_cases h2 : i < 24
      · have h16 : 16 ≤ i := by omega
        have h2' : i - 16 < 8 := by omega
        have h3 : ¬ (24 ≤ i) := by omega
        simp [h0, show ¬ (i - 8 < 8) by omega, h16, h2', h3, show 16 + (i - 16) = i by omega]
      · by_cases h3 : i < 32
        · have h24 : 24 ≤ i := by omega
          have h3' : i - 24 < 8 := by omega
          simp [h0, show ¬ (i - 8 < 8) by omega, show ¬ (i - 16 < 8) by omega,
            h24, h3', show 24 + (i - 24) = i by omega]
        · simp [h0, show ¬ (i - 8 < 8) by omega, show ¬ (i - 16 < 8) by omega,
            show ¬ (i - 24 < 8) by omega, hhi i (by omega)]

private theorem byteArray4_spec (b0 b1 b2 b3 : UInt8) :
    (ByteArray.mk #[b0, b1, b2, b3]).size = 4 ∧
    (ByteArray.mk #[b0, b1, b2, b3])[0]! = b0 ∧
    (ByteArray.mk #[b0, b1, b2, b3])[1]! = b1 ∧
    (ByteArray.mk #[b0, b1, b2, b3])[2]! = b2 ∧
    (ByteArray.mk #[b0, b1, b2, b3])[3]! = b3 :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

private theorem byteArray8_spec (b0 b1 b2 b3 b4 b5 b6 b7 : UInt8) :
    (ByteArray.mk #[b0, b1, b2, b3, b4, b5, b6, b7]).size = 8 ∧
    (ByteArray.mk #[b0, b1, b2, b3, b4, b5, b6, b7])[0]! = b0 ∧
    (ByteArray.mk #[b0, b1, b2, b3, b4, b5, b6, b7])[1]! = b1 ∧
    (ByteArray.mk #[b0, b1, b2, b3, b4, b5, b6, b7])[2]! = b2 ∧
    (ByteArray.mk #[b0, b1, b2, b3, b4, b5, b6, b7])[3]! = b3 ∧
    (ByteArray.mk #[b0, b1, b2, b3, b4, b5, b6, b7])[4]! = b4 ∧
    (ByteArray.mk #[b0, b1, b2, b3, b4, b5, b6, b7])[5]! = b5 ∧
    (ByteArray.mk #[b0, b1, b2, b3, b4, b5, b6, b7])[6]! = b6 ∧
    (ByteArray.mk #[b0, b1, b2, b3, b4, b5, b6, b7])[7]! = b7 :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem decodeU32LE_encodeU32LE (w : UInt32) :
    decodeU32LE (encodeU32LE w) 0 = w := by
  have hlt : w.toNat < 2 ^ 32 := w.toNat_lt
  obtain ⟨hsz, h0, h1, h2, h3⟩ := byteArray4_spec
    (UInt8.ofNat (w.toNat &&& 0xFF)) (UInt8.ofNat ((w.toNat >>> 8) &&& 0xFF))
    (UInt8.ofNat ((w.toNat >>> 16) &&& 0xFF)) (UInt8.ofNat ((w.toNat >>> 24) &&& 0xFF))
  unfold decodeU32LE encodeU32LE
  dsimp only
  have h4le4 : 0 + 4 ≤ 4 := by decide
  simp only [hsz, h4le4, ↓reduceIte, Nat.zero_add]
  rw [h0, h1, h2, h3,
    u8_toNat_ofNat_and_ff, u8_toNat_ofNat_and_ff, u8_toNat_ofNat_and_ff, u8_toNat_ofNat_and_ff,
    byteReassemble32_eq hlt]
  exact congrArg UInt32.ofBitVec (BitVec.eq_of_toNat_eq (by
    change w.toNat % 2 ^ 32 = w.toNat
    exact Nat.mod_eq_of_lt hlt))

theorem decodeU64LE_encodeU64LE (q : UInt64) :
    decodeU64LE (encodeU64LE q) 0 = q := by
  have hlt : q.toNat < 2 ^ 64 := q.toNat_lt
  have hloLt : q.toNat &&& 0xFFFFFFFF < 2 ^ 32 := by
    have := Nat.and_le_right (n := q.toNat) (m := 0xFFFFFFFF); omega
  have hhiLt : (q.toNat >>> 32) &&& 0xFFFFFFFF < 2 ^ 32 := by
    have := Nat.and_le_right (n := q.toNat >>> 32) (m := 0xFFFFFFFF); omega
  obtain ⟨hsz, h0, h1, h2, h3, h4, h5, h6, h7⟩ := byteArray8_spec
    (UInt8.ofNat ((q.toNat &&& 0xFFFFFFFF) &&& 0xFF))
    (UInt8.ofNat (((q.toNat &&& 0xFFFFFFFF) >>> 8) &&& 0xFF))
    (UInt8.ofNat (((q.toNat &&& 0xFFFFFFFF) >>> 16) &&& 0xFF))
    (UInt8.ofNat (((q.toNat &&& 0xFFFFFFFF) >>> 24) &&& 0xFF))
    (UInt8.ofNat (((q.toNat >>> 32) &&& 0xFFFFFFFF) &&& 0xFF))
    (UInt8.ofNat ((((q.toNat >>> 32) &&& 0xFFFFFFFF) >>> 8) &&& 0xFF))
    (UInt8.ofNat ((((q.toNat >>> 32) &&& 0xFFFFFFFF) >>> 16) &&& 0xFF))
    (UInt8.ofNat ((((q.toNat >>> 32) &&& 0xFFFFFFFF) >>> 24) &&& 0xFF))
  have hd0 : decodeU32LE (encodeU64LE q) 0 = UInt32.ofNat (q.toNat &&& 0xFFFFFFFF) := by
    unfold decodeU32LE encodeU64LE
    dsimp only
    rw [Nat.zero_add, hsz]
    have h4le8 : 4 ≤ 8 := by decide
    simp only [h4le8, ↓reduceIte]
    rw [h0, h1, h2, h3,
      u8_toNat_ofNat_and_ff, u8_toNat_ofNat_and_ff, u8_toNat_ofNat_and_ff, u8_toNat_ofNat_and_ff,
      byteReassemble32_eq hloLt]
  have hd1 : decodeU32LE (encodeU64LE q) 4 = UInt32.ofNat ((q.toNat >>> 32) &&& 0xFFFFFFFF) := by
    unfold decodeU32LE encodeU64LE
    dsimp only
    rw [hsz]
    have h8le8 : 4 + 4 ≤ 8 := by decide
    simp only [h8le8, ↓reduceIte]
    rw [h4, h5, h6, h7,
      u8_toNat_ofNat_and_ff, u8_toNat_ofNat_and_ff, u8_toNat_ofNat_and_ff, u8_toNat_ofNat_and_ff,
      byteReassemble32_eq hhiLt]
  have hsz8 : (encodeU64LE q).size = 8 := by unfold encodeU64LE; dsimp only; exact hsz
  unfold decodeU64LE
  have h08 : 0 + 8 ≤ 8 := by decide
  rw [Nat.zero_add, hsz8]
  simp only [h08, ↓reduceIte, hd0, hd1]
  have hloNat : (UInt32.ofNat (q.toNat &&& 0xFFFFFFFF)).toUInt64.toNat = q.toNat &&& 0xFFFFFFFF := by
    rw [UInt32.toNat_toUInt64]
    change (q.toNat &&& 0xFFFFFFFF) % 2 ^ 32 = q.toNat &&& 0xFFFFFFFF
    exact Nat.mod_eq_of_lt hloLt
  have hhiNat : (UInt32.ofNat ((q.toNat >>> 32) &&& 0xFFFFFFFF)).toUInt64.toNat =
      (q.toNat >>> 32) &&& 0xFFFFFFFF := by
    rw [UInt32.toNat_toUInt64]
    change ((q.toNat >>> 32) &&& 0xFFFFFFFF) % 2 ^ 32 = (q.toNat >>> 32) &&& 0xFFFFFFFF
    exact Nat.mod_eq_of_lt hhiLt
  have hsh : ((UInt32.ofNat ((q.toNat >>> 32) &&& 0xFFFFFFFF)).toUInt64 <<< 32).toNat =
      ((q.toNat >>> 32) &&& 0xFFFFFFFF) <<< 32 := by
    rw [UInt64.toNat_shiftLeft, hhiNat]
    simp only [show (32 : UInt64).toNat % 64 = 32 from rfl]
    rw [Nat.shiftLeft_eq]
    exact Nat.mod_eq_of_lt (by omega)
  apply congrArg UInt64.ofBitVec
  apply BitVec.eq_of_toNat_eq
  change ((UInt32.ofNat (q.toNat &&& 0xFFFFFFFF)).toUInt64 |||
    ((UInt32.ofNat ((q.toNat >>> 32) &&& 0xFFFFFFFF)).toUInt64 <<< 32)).toNat = q.toNat
  rw [UInt64.toNat_or, hloNat, hsh]
  apply Nat.eq_of_testBit_eq
  intro i
  have hhi64 : ∀ k ≥ 64, q.toNat.testBit k = false := fun k hk =>
    Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hlt (Nat.pow_le_pow_right (by omega) hk))
  have hm32 : ∀ k, (0xFFFFFFFF : Nat).testBit k = decide (k < 32) := fun k => by
    simpa using testBit_pow2_sub_one k 32
  simp only [Nat.testBit_or, Nat.testBit_shiftLeft, Nat.testBit_and, Nat.testBit_shiftRight, hm32]
  by_cases hi32 : i < 32
  · have hnot : ¬ (32 ≤ i) := by omega
    simp [hi32, hnot]
  · by_cases hi64 : i < 64
    · have hge : 32 ≤ i := by omega
      have hlt32 : i - 32 < 32 := by omega
      simp [hi32, hge, hlt32, show 32 + (i - 32) = i by omega]
    · simp [hi32, show ¬ (i - 32 < 32) by omega, hhi64 i (by omega)]

/-- Canonical 9-bit operand encoder (`encodeSrc512`: SGPR `< 256`, VGPR/AGPR `256 + base`). -/
@[inline] def encodeSrc512Spec (r : GRegSpan) : Nat :=
  match r.kind with
  | .sgpr => r.base
  | .vgpr | .agpr => 256 + r.base

/-- Canonical 9-bit operand decoder for `SRC0`/`SRC1`/`SRC2` (for vector/scalar registers). -/
@[inline] def decodeSrc512Reg? (code : Nat) : Option GRegSpan :=
  if code < 106 then some (.s code 1)
  else if 256 ≤ code ∧ code < 512 then some (.v (code - 256) 1)
  else none

theorem decodeSrc512Reg_encode_sgpr {s : Nat} (hs : s < 106) :
    decodeSrc512Reg? (encodeSrc512Spec (.s s 1)) = some (.s s 1) := by
  simp [encodeSrc512Spec, decodeSrc512Reg?, GRegSpan.s, hs]

theorem decodeSrc512Reg_encode_vgpr {v : Nat} (hv : v < 256) :
    decodeSrc512Reg? (encodeSrc512Spec (.v v 1)) = some (.v v 1) := by
  have h1 : ¬ (256 + v < 106) := by omega
  have h2 : 256 ≤ 256 + v ∧ 256 + v < 512 := by omega
  simp [encodeSrc512Spec, decodeSrc512Reg?, GRegSpan.v, h1, h2]

/-- Canonical 9-bit VALU source encoder (matching `AmdgpuCoEmitter.encodeValuSrc`). -/
@[inline] def encodeValuSrcSpec : GValuSrc → Nat
  | .reg r => encodeSrc512Spec r
  | .imm k => 128 + k

/-- Canonical 9-bit VALU source decoder distinguishing SGPR, inline constant `0..64`, and VGPR. -/
@[inline] def decodeValuSrc? (code : Nat) : Option GValuSrc :=
  if code < 106 then some (.reg (.s code 1))
  else if 128 ≤ code ∧ code ≤ 192 then some (.imm (code - 128))
  else if 256 ≤ code ∧ code < 512 then some (.reg (.v (code - 256) 1))
  else none

theorem decodeValuSrc_encode_sgpr {s : Nat} (hs : s < 106) :
    decodeValuSrc? (encodeValuSrcSpec (.reg (.s s 1))) = some (.reg (.s s 1)) := by
  simp [encodeValuSrcSpec, encodeSrc512Spec, decodeValuSrc?, GRegSpan.s, hs]

theorem decodeValuSrc_encode_vgpr {v : Nat} (hv : v < 256) :
    decodeValuSrc? (encodeValuSrcSpec (.reg (.v v 1))) = some (.reg (.v v 1)) := by
  have h1 : ¬ (256 + v < 106) := by omega
  have h2 : ¬ (256 + v ≤ 192) := by omega
  have h3 : 256 ≤ 256 + v ∧ 256 + v < 512 := by omega
  simp [encodeValuSrcSpec, encodeSrc512Spec, decodeValuSrc?, GRegSpan.v, h1, h2, h3]

theorem decodeValuSrc_encode_imm {k : Nat} (hk : k ≤ 64) :
    decodeValuSrc? (encodeValuSrcSpec (.imm k)) = some (.imm k) := by
  have h1 : ¬ (128 + k < 106) := by omega
  have h2 : 128 ≤ 128 + k ∧ 128 + k ≤ 192 := by omega
  simp [encodeValuSrcSpec, decodeValuSrc?, h1, h2]

theorem decodeSbase_encode (sbase : Nat) (heven : sbase % 2 = 0) :
    (sbase >>> 1) <<< 1 = sbase := by
  omega

theorem decodeSrsrc_encode (srsrc : Nat) (halign : srsrc % 4 = 0) :
    (srsrc >>> 2) <<< 2 = srsrc := by
  omega

theorem decodeDsOffset_encode (off : Nat) (hoff : off < 65536) :
    (((off >>> 8) &&& 0xFF) <<< 8) ||| (off &&& 0xFF) = off := by
  apply Nat.eq_of_testBit_eq
  intro i
  have hoff16 : off < 2 ^ 16 := hoff
  have hhi : ∀ k, 16 ≤ k → off.testBit k = false := fun k hk =>
    Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hoff16 (Nat.pow_le_pow_right (by omega) hk))
  have h255 : ∀ k, (255 : Nat).testBit k = decide (k < 8) := fun k => testBit_pow2_sub_one k 8
  simp only [Nat.testBit_or, Nat.testBit_shiftLeft, Nat.testBit_and, Nat.testBit_shiftRight, h255]
  by_cases hi8 : i < 8
  · have hnot : ¬ (8 ≤ i) := by omega
    simp [hi8, hnot]
  · by_cases hi16 : i < 16
    · have hge : 8 ≤ i := by omega
      have hsub : i - 8 < 8 := by omega
      simp [hi8, hge, hsub, show 8 + (i - 8) = i by omega]
    · have h16 : 16 ≤ i := by omega
      simp [hi8, show ¬ (i - 8 < 8) by omega, hhi i h16]

/-! ## 3. RDNA3 (`gfx1100`) All-12 Instruction Formats Codec & Universal Round-Trip -/

/-- Structured decoded RDNA3 (`gfx1100`) instruction word across all 12 official XML formats. -/
inductive Rdna3DecodedWord where
  | sop1 (op sdst ssrc0 : Nat)
  | sop2 (op sdst ssrc1 ssrc0 : Nat)
  | sopk (op sdst simm16 : Nat)
  | sopc (op ssrc1 ssrc0 : Nat)
  | sopp (op simm16 : Nat)
  | smem (op sbase sdata dlc glc offset soffset : Nat)
  | vop1 (op vdst src0 : Nat)
  | vop2 (op vdst vsrc1 src0 : Nat)
  | vop3 (op vdst abs opSel clamp src0 src1 src2 omod neg : Nat)
  | vop3p (op vdst negHi opSel opSelHi clamp src0 src1 src2 neg : Nat)
  | ds (op gds offset0 offset1 addr_ data0 data1 vdst : Nat)
  | flatGlobal (op seg offset dlc glc slc addr_ data saddr sve vdst : Nat)
  deriving Repr, DecidableEq, Inhabited

namespace Rdna3DecodedWord

def byteSize : Rdna3DecodedWord → Nat
  | .sop1 .. | .sop2 .. | .sopk .. | .sopc .. | .sopp .. | .vop1 .. | .vop2 .. => 4
  | .smem .. | .vop3 .. | .vop3p .. | .ds .. | .flatGlobal .. => 8

/-- Hardware field-width and non-aliasing prefix invariants for every RDNA3 encoding format. -/
def WellFormed : Rdna3DecodedWord → Prop
  | .sop1 op sdst ssrc0 => op < 256 ∧ sdst < 128 ∧ ssrc0 < 256
  | .sop2 op sdst ssrc1 ssrc0 => op < 96 ∧ sdst < 128 ∧ ssrc1 < 256 ∧ ssrc0 < 256
  | .sopk op sdst simm16 => op < 29 ∧ sdst < 128 ∧ simm16 < 65536
  | .sopc op ssrc1 ssrc0 => op < 128 ∧ ssrc1 < 256 ∧ ssrc0 < 256
  | .sopp op simm16 => op < 128 ∧ simm16 < 65536
  | .smem op sbase sdata dlc glc offset soffset =>
      op < 256 ∧ sbase < 64 ∧ sdata < 128 ∧ dlc < 2 ∧ glc < 2 ∧
      offset < 2 ^ 21 ∧ soffset < 128
  | .vop1 op vdst src0 => op < 256 ∧ vdst < 256 ∧ src0 < 512
  | .vop2 op vdst vsrc1 src0 => op < 63 ∧ vdst < 256 ∧ vsrc1 < 256 ∧ src0 < 512
  | .vop3 op vdst abs opSel clamp src0 src1 src2 omod neg =>
      op < 1024 ∧ vdst < 256 ∧ abs < 8 ∧ opSel < 16 ∧ clamp < 2 ∧
      src0 < 512 ∧ src1 < 512 ∧ src2 < 512 ∧ omod < 4 ∧ neg < 8
  | .vop3p op vdst negHi opSel opSelHi clamp src0 src1 src2 neg =>
      op < 128 ∧ vdst < 256 ∧ negHi < 8 ∧ opSel < 8 ∧ opSelHi < 8 ∧ clamp < 2 ∧
      src0 < 512 ∧ src1 < 512 ∧ src2 < 512 ∧ neg < 8
  | .ds op gds offset0 offset1 addr_ data0 data1 vdst =>
      op < 256 ∧ gds < 2 ∧ offset0 < 256 ∧ offset1 < 256 ∧
      addr_ < 256 ∧ data0 < 256 ∧ data1 < 256 ∧ vdst < 256
  | .flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst =>
      op < 128 ∧ seg = 2 ∧ offset < 8192 ∧ dlc < 2 ∧ glc < 2 ∧ slc < 2 ∧
      addr_ < 256 ∧ data < 256 ∧ saddr < 128 ∧ sve < 2 ∧ vdst < 256

/-- Pure specification-faithful RDNA3 instruction encoder using exact `specs/amdgpu/rdna3_isa_table.json` bit ranges. -/
def encodeWord : Rdna3DecodedWord → UInt64
  | .sop1 op sdst ssrc0 =>
      let q := (0xBE800000 : UInt64)
      let q := insertBitRanges q [(8, 8)] op
      let q := insertBitRanges q [(16, 7)] sdst
      insertBitRanges q [(0, 8)] ssrc0
  | .sop2 op sdst ssrc1 ssrc0 =>
      let q := (0x80000000 : UInt64)
      let q := insertBitRanges q [(23, 7)] op
      let q := insertBitRanges q [(16, 7)] sdst
      let q := insertBitRanges q [(8, 8)] ssrc1
      insertBitRanges q [(0, 8)] ssrc0
  | .sopk op sdst simm16 =>
      let q := (0xB0000000 : UInt64)
      let q := insertBitRanges q [(23, 5)] op
      let q := insertBitRanges q [(16, 7)] sdst
      insertBitRanges q [(0, 16)] simm16
  | .sopc op ssrc1 ssrc0 =>
      let q := (0xBF000000 : UInt64)
      let q := insertBitRanges q [(16, 7)] op
      let q := insertBitRanges q [(8, 8)] ssrc1
      insertBitRanges q [(0, 8)] ssrc0
  | .sopp op simm16 =>
      let q := (0xBF800000 : UInt64)
      let q := insertBitRanges q [(16, 7)] op
      insertBitRanges q [(0, 16)] simm16
  | .smem op sbase sdata dlc glc offset soffset =>
      let q := (0xF4000000 : UInt64)
      let q := insertBitRanges q [(18, 8)] op
      let q := insertBitRanges q [(0, 6)] sbase
      let q := insertBitRanges q [(6, 7)] sdata
      let q := insertBitRanges q [(13, 1)] dlc
      let q := insertBitRanges q [(14, 1)] glc
      let q := insertBitRanges q [(32, 21)] offset
      insertBitRanges q [(57, 7)] soffset
  | .vop1 op vdst src0 =>
      let q := (0x7E000000 : UInt64)
      let q := insertBitRanges q [(9, 8)] op
      let q := insertBitRanges q [(17, 8)] vdst
      insertBitRanges q [(0, 9)] src0
  | .vop2 op vdst vsrc1 src0 =>
      let q := (0x00000000 : UInt64)
      let q := insertBitRanges q [(25, 6)] op
      let q := insertBitRanges q [(17, 8)] vdst
      let q := insertBitRanges q [(9, 8)] vsrc1
      insertBitRanges q [(0, 9)] src0
  | .vop3 op vdst abs opSel clamp src0 src1 src2 omod neg =>
      let q := (0xD4000000 : UInt64)
      let q := insertBitRanges q [(16, 10)] op
      let q := insertBitRanges q [(0, 8)] vdst
      let q := insertBitRanges q [(8, 3)] abs
      let q := insertBitRanges q [(11, 4)] opSel
      let q := insertBitRanges q [(15, 1)] clamp
      let q := insertBitRanges q [(32, 9)] src0
      let q := insertBitRanges q [(41, 9)] src1
      let q := insertBitRanges q [(50, 9)] src2
      let q := insertBitRanges q [(59, 2)] omod
      insertBitRanges q [(61, 3)] neg
  | .vop3p op vdst negHi opSel opSelHi clamp src0 src1 src2 neg =>
      let q := (0xCC000000 : UInt64)
      let q := insertBitRanges q [(16, 7)] op
      let q := insertBitRanges q [(0, 8)] vdst
      let q := insertBitRanges q [(8, 3)] negHi
      let q := insertBitRanges q [(11, 3)] opSel
      let q := insertBitRanges q [(59, 2), (14, 1)] opSelHi
      let q := insertBitRanges q [(15, 1)] clamp
      let q := insertBitRanges q [(32, 9)] src0
      let q := insertBitRanges q [(41, 9)] src1
      let q := insertBitRanges q [(50, 9)] src2
      insertBitRanges q [(61, 3)] neg
  | .ds op gds offset0 offset1 addr_ data0 data1 vdst =>
      let q := (0xD8000000 : UInt64)
      let q := insertBitRanges q [(18, 8)] op
      let q := insertBitRanges q [(17, 1)] gds
      let q := insertBitRanges q [(0, 8)] offset0
      let q := insertBitRanges q [(8, 8)] offset1
      let q := insertBitRanges q [(32, 8)] addr_
      let q := insertBitRanges q [(40, 8)] data0
      let q := insertBitRanges q [(48, 8)] data1
      insertBitRanges q [(56, 8)] vdst
  | .flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst =>
      let q := (0xDC000000 : UInt64)
      let q := insertBitRanges q [(18, 7)] op
      let q := insertBitRanges q [(16, 2)] seg
      let q := insertBitRanges q [(0, 13)] offset
      let q := insertBitRanges q [(13, 1)] dlc
      let q := insertBitRanges q [(14, 1)] glc
      let q := insertBitRanges q [(15, 1)] slc
      let q := insertBitRanges q [(32, 8)] addr_
      let q := insertBitRanges q [(40, 8)] data
      let q := insertBitRanges q [(48, 7)] saddr
      let q := insertBitRanges q [(55, 1)] sve
      insertBitRanges q [(56, 8)] vdst

/-- Byte serialization of an RDNA3 instruction (`4` bytes or `8` bytes little-endian). -/
def encodeBytes (w : Rdna3DecodedWord) : ByteArray :=
  let q := w.encodeWord
  match w.byteSize with
  | 4 => encodeU32LE (UInt32.ofNat (q.toNat &&& 0xFFFFFFFF))
  | _ => encodeU64LE q

/-- Prefix-free RDNA3 machine-word decoder matching `specs/amdgpu/rdna3_isa_table.json`. -/
def decodeWord (q : UInt64) : Option Rdna3DecodedWord :=
  if extractBitRanges q [(31, 1)] == 0 then
    if extractBitRanges q [(25, 7)] == 0x3F then
      some (.vop1
        (extractBitRanges q [(9, 8)])
        (extractBitRanges q [(17, 8)])
        (extractBitRanges q [(0, 9)]))
    else
      some (.vop2
        (extractBitRanges q [(25, 6)])
        (extractBitRanges q [(17, 8)])
        (extractBitRanges q [(9, 8)])
        (extractBitRanges q [(0, 9)]))
  else if extractBitRanges q [(30, 2)] == 2 then
    if extractBitRanges q [(23, 9)] == 0x17D then
      some (.sop1
        (extractBitRanges q [(8, 8)])
        (extractBitRanges q [(16, 7)])
        (extractBitRanges q [(0, 8)]))
    else if extractBitRanges q [(23, 9)] == 0x17E then
      some (.sopc
        (extractBitRanges q [(16, 7)])
        (extractBitRanges q [(8, 8)])
        (extractBitRanges q [(0, 8)]))
    else if extractBitRanges q [(23, 9)] == 0x17F then
      some (.sopp
        (extractBitRanges q [(16, 7)])
        (extractBitRanges q [(0, 16)]))
    else if extractBitRanges q [(28, 4)] == 0xB then
      some (.sopk
        (extractBitRanges q [(23, 5)])
        (extractBitRanges q [(16, 7)])
        (extractBitRanges q [(0, 16)]))
    else
      some (.sop2
        (extractBitRanges q [(23, 7)])
        (extractBitRanges q [(16, 7)])
        (extractBitRanges q [(8, 8)])
        (extractBitRanges q [(0, 8)]))
  else if extractBitRanges q [(24, 8)] == 0xCC then
    some (.vop3p
      (extractBitRanges q [(16, 7)])
      (extractBitRanges q [(0, 8)])
      (extractBitRanges q [(8, 3)])
      (extractBitRanges q [(11, 3)])
      (extractBitRanges q [(59, 2), (14, 1)])
      (extractBitRanges q [(15, 1)])
      (extractBitRanges q [(32, 9)])
      (extractBitRanges q [(41, 9)])
      (extractBitRanges q [(50, 9)])
      (extractBitRanges q [(61, 3)]))
  else if extractBitRanges q [(26, 6)] == 0x35 then
    some (.vop3
      (extractBitRanges q [(16, 10)])
      (extractBitRanges q [(0, 8)])
      (extractBitRanges q [(8, 3)])
      (extractBitRanges q [(11, 4)])
      (extractBitRanges q [(15, 1)])
      (extractBitRanges q [(32, 9)])
      (extractBitRanges q [(41, 9)])
      (extractBitRanges q [(50, 9)])
      (extractBitRanges q [(59, 2)])
      (extractBitRanges q [(61, 3)]))
  else if extractBitRanges q [(26, 6)] == 0x36 then
    some (.ds
      (extractBitRanges q [(18, 8)])
      (extractBitRanges q [(17, 1)])
      (extractBitRanges q [(0, 8)])
      (extractBitRanges q [(8, 8)])
      (extractBitRanges q [(32, 8)])
      (extractBitRanges q [(40, 8)])
      (extractBitRanges q [(48, 8)])
      (extractBitRanges q [(56, 8)]))
  else if extractBitRanges q [(26, 6)] == 0x37 && extractBitRanges q [(16, 2)] == 2 then
    some (.flatGlobal
      (extractBitRanges q [(18, 7)])
      (extractBitRanges q [(16, 2)])
      (extractBitRanges q [(0, 13)])
      (extractBitRanges q [(13, 1)])
      (extractBitRanges q [(14, 1)])
      (extractBitRanges q [(15, 1)])
      (extractBitRanges q [(32, 8)])
      (extractBitRanges q [(40, 8)])
      (extractBitRanges q [(48, 7)])
      (extractBitRanges q [(55, 1)])
      (extractBitRanges q [(56, 8)]))
  else if extractBitRanges q [(26, 6)] == 0x3D then
    some (.smem
      (extractBitRanges q [(18, 8)])
      (extractBitRanges q [(0, 6)])
      (extractBitRanges q [(6, 7)])
      (extractBitRanges q [(13, 1)])
      (extractBitRanges q [(14, 1)])
      (extractBitRanges q [(32, 21)])
      (extractBitRanges q [(57, 7)]))
  else
    none

/-- Byte-level RDNA3 decoder reading a 32-bit or 64-bit little-endian buffer at offset `0`. -/
def decodeBytes (bs : ByteArray) : Option Rdna3DecodedWord :=
  if bs.size < 4 then none
  else
    let w0 := decodeU32LE bs 0
    let is64 :=
      let q0 : UInt64 := w0.toUInt64
      let e6 := extractBitRanges q0 [(26, 6)]
      extractBitRanges q0 [(31, 1)] == 1 &&
      extractBitRanges q0 [(30, 2)] != 2 &&
      (extractBitRanges q0 [(24, 8)] == 0xCC || e6 == 0x35 || e6 == 0x36 ||
       e6 == 0x37 || e6 == 0x3D)
    if is64 then
      if bs.size < 8 then none else decodeWord (decodeU64LE bs 0)
    else
      decodeWord w0.toUInt64

end Rdna3DecodedWord

/-! ## 4. Bitfield & Prefix Helpers + Universal RDNA3 Encode-Decode Soundness -/

theorem validBitRanges_singleton {off cnt : Nat} (h : off + cnt ≤ 64) :
    ValidBitRanges [(off, cnt)] :=
  ValidBitRanges.cons h (fun _ _ ⟨_, hm, _⟩ => by cases hm) ValidBitRanges.nil

theorem disjointBitRanges_singletons {o1 c1 o2 c2 : Nat}
    (h : o1 + c1 ≤ o2 ∨ o2 + c2 ≤ o1) :
    DisjointBitRanges [(o1, c1)] [(o2, c2)] := by
  intro i ⟨_, hm1, h1⟩ ⟨_, hm2, h2⟩
  simp only [List.mem_singleton] at hm1 hm2
  subst hm1 hm2
  dsimp only [InBitRange] at h1 h2
  omega

theorem totalBits_singleton (off cnt : Nat) : totalBits [(off, cnt)] = cnt := by
  simp [totalBits]

theorem extractBitRanges_singleton (q : UInt64) (off cnt : Nat) :
    extractBitRanges q [(off, cnt)] = (q.toNat >>> off) &&& (2 ^ cnt - 1) := by
  simp [extractBitRanges, one_shiftLeft_eq_two_pow]

private theorem extract_insert_s (base : UInt64) (off cnt val : Nat)
    (hb : off + cnt ≤ 64) (hv : val < 2 ^ cnt) :
    extractBitRanges (insertBitRanges base [(off, cnt)] val) [(off, cnt)] = val :=
  extractBitRanges_insertBitRanges_same base [(off, cnt)] val
    (validBitRanges_singleton hb) (by simpa [totalBits_singleton] using hv)

private theorem extract_insert_d (base : UInt64) (o1 c1 o2 c2 val : Nat)
    (hb : o1 + c1 ≤ 64) (hdisj : o1 + c1 ≤ o2 ∨ o2 + c2 ≤ o1) :
    extractBitRanges (insertBitRanges base [(o1, c1)] val) [(o2, c2)] =
      extractBitRanges base [(o2, c2)] :=
  extractBitRanges_insertBitRanges_disjoint base [(o1, c1)] [(o2, c2)] val
    (validBitRanges_singleton hb) (disjointBitRanges_singletons hdisj)

private theorem extract_insert_d_gen (base : UInt64) (rs₁ rs₂ : List (Nat × Nat)) (val : Nat)
    (hv : checkValidBitRangesBool rs₁ = true)
    (hdisj : checkDisjointBitRangesBool rs₁ rs₂ = true) :
    extractBitRanges (insertBitRanges base rs₁ val) rs₂ = extractBitRanges base rs₂ :=
  extractBitRanges_insertBitRanges_disjoint base rs₁ rs₂ val
    (checkValidBitRangesBool_sound rs₁ hv) (checkDisjointBitRangesBool_sound rs₁ rs₂ hdisj)

private theorem extract_insert_s_gen (base : UInt64) (rs : List (Nat × Nat)) (val : Nat)
    (hv : checkValidBitRangesBool rs = true) (hlt : val < 2 ^ totalBits rs) :
    extractBitRanges (insertBitRanges base rs val) rs = val :=
  extractBitRanges_insertBitRanges_same base rs val
    (checkValidBitRangesBool_sound rs hv) hlt

private theorem extract_mask32_lo_eq (q : UInt64) (rs : List (Nat × Nat))
    (hin32 : ∀ r ∈ rs, r.1 + r.2 ≤ 32) :
    extractBitRanges (UInt32.ofNat (q.toNat &&& 0xFFFFFFFF)).toUInt64 rs =
      extractBitRanges q rs := by
  have hloLt : q.toNat &&& 0xFFFFFFFF < 2 ^ 32 := by
    have := Nat.and_le_right (n := q.toNat) (m := 0xFFFFFFFF); omega
  have htoNat : (UInt32.ofNat (q.toNat &&& 0xFFFFFFFF)).toUInt64.toNat =
      q.toNat &&& 0xFFFFFFFF := by
    rw [UInt32.toNat_toUInt64]
    change (q.toNat &&& 0xFFFFFFFF) % 2 ^ 32 = q.toNat &&& 0xFFFFFFFF
    exact Nat.mod_eq_of_lt hloLt
  unfold extractBitRanges
  change (rs.foldl (extractRangeStep (UInt32.ofNat (q.toNat &&& 0xFFFFFFFF)).toUInt64.toNat) (0, 0)).1 =
      (rs.foldl (extractRangeStep q.toNat) (0, 0)).1
  rw [extractRanges_foldl_congr _ q.toNat rs (fun i ⟨r, hr, hi⟩ => by
    have hr32 := hin32 r hr
    have hi32 : i < 32 := by dsimp only [InBitRange] at hi; omega
    rw [htoNat, Nat.testBit_and, show (0xFFFFFFFF : Nat).testBit i = decide (i < 32) from by
      simpa using testBit_pow2_sub_one i 32, decide_eq_true hi32, Bool.and_true])]

private theorem extract_24_8_ne_CC_of_26_6_ne (q : UInt64) {v : Nat}
    (h26 : extractBitRanges q [(26, 6)] = v) (hne : v ≠ 0x33) :
    extractBitRanges q [(24, 8)] ≠ 0xCC := by
  intro heq
  rw [extractBitRanges_singleton] at h26 heq
  have hsub : ((q.toNat >>> 26) &&& (2 ^ 6 - 1)) =
      (((q.toNat >>> 24) &&& (2 ^ 8 - 1)) >>> 2) := by
    apply Nat.eq_of_testBit_eq; intro i
    simp only [Nat.testBit_and, Nat.testBit_shiftRight, testBit_pow2_sub_one]
    by_cases hi6 : i < 6
    · have hi8 : 2 + i < 8 := by omega
      have hadd : 24 + (2 + i) = 26 + i := by omega
      simp [hi6, hi8, hadd]
    · have hi8f : ¬ (2 + i < 8) := by omega
      simp [hi6, hi8f]
  rw [h26, heq] at hsub
  have hc : ((0xCC : Nat) >>> 2) = 0x33 := by decide
  rw [hc] at hsub
  exact hne hsub

private theorem extract_25_7_ne_3F_of_25_6_lt (q : UInt64)
    (h : extractBitRanges q [(25, 6)] < 63) :
    extractBitRanges q [(25, 7)] ≠ 0x3F := by
  intro heq
  rw [extractBitRanges_singleton] at h heq
  have h6 : ((q.toNat >>> 25) &&& (2 ^ 6 - 1)) =
      (((q.toNat >>> 25) &&& (2 ^ 7 - 1)) &&& (2 ^ 6 - 1)) := by
    apply Nat.eq_of_testBit_eq; intro i
    simp only [Nat.testBit_and, testBit_pow2_sub_one]
    by_cases hi6 : i < 6
    · have hi7 : i < 7 := by omega
      simp [hi6, hi7]
    · simp [hi6]
  rw [heq] at h6
  have hc : (0x3F &&& (2 ^ 6 - 1) : Nat) = 63 := by decide
  rw [hc] at h6
  omega

private theorem extract_sop2_disj_prefixes (q : UInt64) (op : Nat)
    (h23 : extractBitRanges q [(23, 7)] = op) (hop : op < 96) :
    extractBitRanges q [(23, 9)] ≠ 0x17D ∧
    extractBitRanges q [(23, 9)] ≠ 0x17E ∧
    extractBitRanges q [(23, 9)] ≠ 0x17F ∧
    extractBitRanges q [(28, 4)] ≠ 0xB := by
  rw [extractBitRanges_singleton] at h23
  have hsub9 : extractBitRanges q [(23, 9)] &&& 0x7F = op := by
    rw [extractBitRanges_singleton, ← h23]
    apply Nat.eq_of_testBit_eq; intro i
    simp only [Nat.testBit_and, testBit_pow2_sub_one,
      show (0x7F : Nat).testBit i = decide (i < 7) from by simpa using testBit_pow2_sub_one i 7]
    by_cases hi7 : i < 7
    · have hi9 : i < 9 := by omega
      simp [hi7, hi9]
    · simp [hi7]
  have hsub4 : (op >>> 5) &&& 3 = extractBitRanges q [(28, 4)] &&& 3 := by
    rw [← h23, extractBitRanges_singleton]
    apply Nat.eq_of_testBit_eq; intro i
    simp only [Nat.testBit_and, Nat.testBit_shiftRight, testBit_pow2_sub_one,
      show (3 : Nat).testBit i = decide (i < 2) from by simpa using testBit_pow2_sub_one i 2]
    by_cases hi2 : i < 2
    · have hi4 : i < 4 := by omega
      have hi7 : 5 + i < 7 := by omega
      have hadd : 28 + i = 23 + (5 + i) := by omega
      simp [hi2, hi4, hi7, hadd]
    · simp [hi2]
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro h; rw [h] at hsub9; have hc : (0x17D &&& 0x7F : Nat) = 125 := by decide
    rw [hc] at hsub9; omega
  · intro h; rw [h] at hsub9; have hc : (0x17E &&& 0x7F : Nat) = 126 := by decide
    rw [hc] at hsub9; omega
  · intro h; rw [h] at hsub9; have hc : (0x17F &&& 0x7F : Nat) = 127 := by decide
    rw [hc] at hsub9; omega
  · intro h; rw [h] at hsub4; have hc : (0xB &&& 3 : Nat) = 3 := by decide
    rw [hc] at hsub4
    rw [Nat.shiftRight_eq_div_pow, show (3 : Nat) = 2 ^ 2 - 1 by decide,
      Nat.and_two_pow_sub_one_eq_mod] at hsub4
    omega

private theorem extract_sopk_disj_prefixes (q : UInt64) (op : Nat)
    (h23 : extractBitRanges q [(23, 5)] = op) (hop : op < 29) :
    extractBitRanges q [(23, 9)] ≠ 0x17D ∧
    extractBitRanges q [(23, 9)] ≠ 0x17E ∧
    extractBitRanges q [(23, 9)] ≠ 0x17F := by
  rw [extractBitRanges_singleton] at h23
  have hsub9 : extractBitRanges q [(23, 9)] &&& 0x1F = op := by
    rw [extractBitRanges_singleton, ← h23]
    apply Nat.eq_of_testBit_eq; intro i
    simp only [Nat.testBit_and, testBit_pow2_sub_one,
      show (0x1F : Nat).testBit i = decide (i < 5) from by simpa using testBit_pow2_sub_one i 5]
    by_cases hi5 : i < 5
    · have hi9 : i < 9 := by omega
      simp [hi5, hi9]
    · simp [hi5]
  refine ⟨?_, ?_, ?_⟩
  · intro h; rw [h] at hsub9; have hc : (0x17D &&& 0x1F : Nat) = 29 := by decide
    rw [hc] at hsub9; omega
  · intro h; rw [h] at hsub9; have hc : (0x17E &&& 0x1F : Nat) = 30 := by decide
    rw [hc] at hsub9; omega
  · intro h; rw [h] at hsub9; have hc : (0x17F &&& 0x1F : Nat) = 31 := by decide
    rw [hc] at hsub9; omega

private theorem extract_cdna3_vop3_ne_mfma (q : UInt64) (op : Nat)
    (h16 : extractBitRanges q [(16, 10)] = op) (hop : op < 896) :
    extractBitRanges q [(23, 9)] ≠ 0x1A7 := by
  intro h
  rw [extractBitRanges_singleton] at h16
  have hsub : (op >>> 7) &&& 7 = extractBitRanges q [(23, 9)] &&& 7 := by
    rw [← h16, extractBitRanges_singleton]
    apply Nat.eq_of_testBit_eq; intro i
    simp only [Nat.testBit_and, Nat.testBit_shiftRight, testBit_pow2_sub_one,
      show (7 : Nat).testBit i = decide (i < 3) from by simpa using testBit_pow2_sub_one i 3]
    by_cases hi3 : i < 3
    · have hi9 : i < 9 := by omega
      have hi10 : 7 + i < 10 := by omega
      have hadd : 23 + i = 16 + (7 + i) := by omega
      simp [hi3, hi9, hi10, hadd]
    · simp [hi3]
  rw [h] at hsub
  have hc : (0x1A7 &&& 7 : Nat) = 7 := by decide
  rw [hc] at hsub
  rw [Nat.shiftRight_eq_div_pow, show (7 : Nat) = 2 ^ 3 - 1 by decide,
    Nat.and_two_pow_sub_one_eq_mod] at hsub
  omega

namespace Rdna3DecodedWord

theorem decodeWord_encodeWord (w : Rdna3DecodedWord) (hwf : w.WellFormed) :
    decodeWord w.encodeWord = some w := by
  cases w with
  | sop1 op sdst ssrc0 =>
      obtain ⟨hop, hsdst, hssrc0⟩ := hwf
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.sop1 op sdst ssrc0)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 16 7 31 1 _ (by omega) (by omega),
            extract_insert_d _ 8 8 31 1 _ (by omega) (by omega)]
        decide
      have h30 : extractBitRanges (encodeWord (.sop1 op sdst ssrc0)) [(30, 2)] = 2 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 16 7 30 2 _ (by omega) (by omega),
            extract_insert_d _ 8 8 30 2 _ (by omega) (by omega)]
        decide
      have h23 : extractBitRanges (encodeWord (.sop1 op sdst ssrc0)) [(23, 9)] = 0x17D := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 23 9 _ (by omega) (by omega),
            extract_insert_d _ 16 7 23 9 _ (by omega) (by omega),
            extract_insert_d _ 8 8 23 9 _ (by omega) (by omega)]
        decide
      have f0 : extractBitRanges (encodeWord (.sop1 op sdst ssrc0)) [(8, 8)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 8 8 _ (by omega) (by omega),
            extract_insert_d _ 16 7 8 8 _ (by omega) (by omega),
            extract_insert_s _ 8 8 op (by omega) hop]
      have f1 : extractBitRanges (encodeWord (.sop1 op sdst ssrc0)) [(16, 7)] = sdst := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 16 7 _ (by omega) (by omega),
            extract_insert_s _ 16 7 sdst (by omega) hsdst]
      have f2 : extractBitRanges (encodeWord (.sop1 op sdst ssrc0)) [(0, 8)] = ssrc0 := by
        unfold encodeWord
        rw [extract_insert_s _ 0 8 ssrc0 (by omega) hssrc0]
      unfold encodeWord at h31 h30 h23 f0 f1 f2
      dsimp only at h31 h30 h23 f0 f1 f2 ⊢
      rw [h31, h30, h23, f0, f1, f2]
      rfl
  | sop2 op sdst ssrc1 ssrc0 =>
      obtain ⟨hop, hsdst, hssrc1, hssrc0⟩ := hwf
      have hop7 : op < 128 := by omega
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.sop2 op sdst ssrc1 ssrc0)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 8 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 16 7 31 1 _ (by omega) (by omega),
            extract_insert_d _ 23 7 31 1 _ (by omega) (by omega)]
        decide
      have h30 : extractBitRanges (encodeWord (.sop2 op sdst ssrc1 ssrc0)) [(30, 2)] = 2 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 8 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 16 7 30 2 _ (by omega) (by omega),
            extract_insert_d _ 23 7 30 2 _ (by omega) (by omega)]
        decide
      have f0 : extractBitRanges (encodeWord (.sop2 op sdst ssrc1 ssrc0)) [(23, 7)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 23 7 _ (by omega) (by omega),
            extract_insert_d _ 8 8 23 7 _ (by omega) (by omega),
            extract_insert_d _ 16 7 23 7 _ (by omega) (by omega),
            extract_insert_s _ 23 7 op (by omega) hop7]
      have f1 : extractBitRanges (encodeWord (.sop2 op sdst ssrc1 ssrc0)) [(16, 7)] = sdst := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 16 7 _ (by omega) (by omega),
            extract_insert_d _ 8 8 16 7 _ (by omega) (by omega),
            extract_insert_s _ 16 7 sdst (by omega) hsdst]
      have f2 : extractBitRanges (encodeWord (.sop2 op sdst ssrc1 ssrc0)) [(8, 8)] = ssrc1 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 8 8 _ (by omega) (by omega),
            extract_insert_s _ 8 8 ssrc1 (by omega) hssrc1]
      have f3 : extractBitRanges (encodeWord (.sop2 op sdst ssrc1 ssrc0)) [(0, 8)] = ssrc0 := by
        unfold encodeWord
        rw [extract_insert_s _ 0 8 ssrc0 (by omega) hssrc0]
      obtain ⟨hn1, hn2, hn3, hn4⟩ := extract_sop2_disj_prefixes _ op f0 hop
      unfold encodeWord at h31 h30 f0 f1 f2 f3 hn1 hn2 hn3 hn4
      dsimp only at h31 h30 f0 f1 f2 f3 hn1 hn2 hn3 hn4 ⊢
      simp [h31, h30, hn1, hn2, hn3, hn4, f0, f1, f2, f3]
  | sopk op sdst simm16 =>
      obtain ⟨hop, hsdst, hsimm⟩ := hwf
      have hop5 : op < 32 := by omega
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.sopk op sdst simm16)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 16 31 1 _ (by omega) (by omega),
            extract_insert_d _ 16 7 31 1 _ (by omega) (by omega),
            extract_insert_d _ 23 5 31 1 _ (by omega) (by omega)]
        decide
      have h30 : extractBitRanges (encodeWord (.sopk op sdst simm16)) [(30, 2)] = 2 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 16 30 2 _ (by omega) (by omega),
            extract_insert_d _ 16 7 30 2 _ (by omega) (by omega),
            extract_insert_d _ 23 5 30 2 _ (by omega) (by omega)]
        decide
      have h28 : extractBitRanges (encodeWord (.sopk op sdst simm16)) [(28, 4)] = 0xB := by
        unfold encodeWord
        rw [extract_insert_d _ 0 16 28 4 _ (by omega) (by omega),
            extract_insert_d _ 16 7 28 4 _ (by omega) (by omega),
            extract_insert_d _ 23 5 28 4 _ (by omega) (by omega)]
        decide
      have f0 : extractBitRanges (encodeWord (.sopk op sdst simm16)) [(23, 5)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 0 16 23 5 _ (by omega) (by omega),
            extract_insert_d _ 16 7 23 5 _ (by omega) (by omega),
            extract_insert_s _ 23 5 op (by omega) hop5]
      have f1 : extractBitRanges (encodeWord (.sopk op sdst simm16)) [(16, 7)] = sdst := by
        unfold encodeWord
        rw [extract_insert_d _ 0 16 16 7 _ (by omega) (by omega),
            extract_insert_s _ 16 7 sdst (by omega) hsdst]
      have f2 : extractBitRanges (encodeWord (.sopk op sdst simm16)) [(0, 16)] = simm16 := by
        unfold encodeWord
        rw [extract_insert_s _ 0 16 simm16 (by omega) hsimm]
      obtain ⟨hn1, hn2, hn3⟩ := extract_sopk_disj_prefixes _ op f0 hop
      unfold encodeWord at h31 h30 h28 f0 f1 f2 hn1 hn2 hn3
      dsimp only at h31 h30 h28 f0 f1 f2 hn1 hn2 hn3 ⊢
      simp [h31, h30, h28, hn1, hn2, hn3, f0, f1, f2]
  | sopc op ssrc1 ssrc0 =>
      obtain ⟨hop, hssrc1, hssrc0⟩ := hwf
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.sopc op ssrc1 ssrc0)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 8 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 16 7 31 1 _ (by omega) (by omega)]
        decide
      have h30 : extractBitRanges (encodeWord (.sopc op ssrc1 ssrc0)) [(30, 2)] = 2 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 8 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 16 7 30 2 _ (by omega) (by omega)]
        decide
      have h23 : extractBitRanges (encodeWord (.sopc op ssrc1 ssrc0)) [(23, 9)] = 0x17E := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 23 9 _ (by omega) (by omega),
            extract_insert_d _ 8 8 23 9 _ (by omega) (by omega),
            extract_insert_d _ 16 7 23 9 _ (by omega) (by omega)]
        decide
      have f0 : extractBitRanges (encodeWord (.sopc op ssrc1 ssrc0)) [(16, 7)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 16 7 _ (by omega) (by omega),
            extract_insert_d _ 8 8 16 7 _ (by omega) (by omega),
            extract_insert_s _ 16 7 op (by omega) hop]
      have f1 : extractBitRanges (encodeWord (.sopc op ssrc1 ssrc0)) [(8, 8)] = ssrc1 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 8 8 _ (by omega) (by omega),
            extract_insert_s _ 8 8 ssrc1 (by omega) hssrc1]
      have f2 : extractBitRanges (encodeWord (.sopc op ssrc1 ssrc0)) [(0, 8)] = ssrc0 := by
        unfold encodeWord
        rw [extract_insert_s _ 0 8 ssrc0 (by omega) hssrc0]
      unfold encodeWord at h31 h30 h23 f0 f1 f2
      dsimp only at h31 h30 h23 f0 f1 f2 ⊢
      simp [h31, h30, h23, f0, f1, f2]
  | sopp op simm16 =>
      obtain ⟨hop, hsimm⟩ := hwf
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.sopp op simm16)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 16 31 1 _ (by omega) (by omega),
            extract_insert_d _ 16 7 31 1 _ (by omega) (by omega)]
        decide
      have h30 : extractBitRanges (encodeWord (.sopp op simm16)) [(30, 2)] = 2 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 16 30 2 _ (by omega) (by omega),
            extract_insert_d _ 16 7 30 2 _ (by omega) (by omega)]
        decide
      have h23 : extractBitRanges (encodeWord (.sopp op simm16)) [(23, 9)] = 0x17F := by
        unfold encodeWord
        rw [extract_insert_d _ 0 16 23 9 _ (by omega) (by omega),
            extract_insert_d _ 16 7 23 9 _ (by omega) (by omega)]
        decide
      have f0 : extractBitRanges (encodeWord (.sopp op simm16)) [(16, 7)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 0 16 16 7 _ (by omega) (by omega),
            extract_insert_s _ 16 7 op (by omega) hop]
      have f1 : extractBitRanges (encodeWord (.sopp op simm16)) [(0, 16)] = simm16 := by
        unfold encodeWord
        rw [extract_insert_s _ 0 16 simm16 (by omega) hsimm]
      unfold encodeWord at h31 h30 h23 f0 f1
      dsimp only at h31 h30 h23 f0 f1 ⊢
      simp [h31, h30, h23, f0, f1]
  | smem op sbase sdata dlc glc offset soffset =>
      obtain ⟨hop, hsbase, hsdata, hdlc, hglc, hoff, hsoff⟩ := hwf
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.smem op sbase sdata dlc glc offset soffset)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 31 1 _ (by omega) (by omega),
            extract_insert_d _ 32 21 31 1 _ (by omega) (by omega),
            extract_insert_d _ 14 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 13 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 6 7 31 1 _ (by omega) (by omega),
            extract_insert_d _ 0 6 31 1 _ (by omega) (by omega),
            extract_insert_d _ 18 8 31 1 _ (by omega) (by omega)]
        decide
      have h30 : extractBitRanges (encodeWord (.smem op sbase sdata dlc glc offset soffset)) [(30, 2)] = 3 := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 30 2 _ (by omega) (by omega),
            extract_insert_d _ 32 21 30 2 _ (by omega) (by omega),
            extract_insert_d _ 14 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 13 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 6 7 30 2 _ (by omega) (by omega),
            extract_insert_d _ 0 6 30 2 _ (by omega) (by omega),
            extract_insert_d _ 18 8 30 2 _ (by omega) (by omega)]
        decide
      have h26 : extractBitRanges (encodeWord (.smem op sbase sdata dlc glc offset soffset)) [(26, 6)] = 0x3D := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 26 6 _ (by omega) (by omega),
            extract_insert_d _ 32 21 26 6 _ (by omega) (by omega),
            extract_insert_d _ 14 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 13 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 6 7 26 6 _ (by omega) (by omega),
            extract_insert_d _ 0 6 26 6 _ (by omega) (by omega),
            extract_insert_d _ 18 8 26 6 _ (by omega) (by omega)]
        decide
      have h24 : extractBitRanges (encodeWord (.smem op sbase sdata dlc glc offset soffset)) [(24, 8)] ≠ 0xCC :=
        extract_24_8_ne_CC_of_26_6_ne _ h26 (by decide)
      have f0 : extractBitRanges (encodeWord (.smem op sbase sdata dlc glc offset soffset)) [(18, 8)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 18 8 _ (by omega) (by omega),
            extract_insert_d _ 32 21 18 8 _ (by omega) (by omega),
            extract_insert_d _ 14 1 18 8 _ (by omega) (by omega),
            extract_insert_d _ 13 1 18 8 _ (by omega) (by omega),
            extract_insert_d _ 6 7 18 8 _ (by omega) (by omega),
            extract_insert_d _ 0 6 18 8 _ (by omega) (by omega),
            extract_insert_s _ 18 8 op (by omega) hop]
      have f1 : extractBitRanges (encodeWord (.smem op sbase sdata dlc glc offset soffset)) [(0, 6)] = sbase := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 0 6 _ (by omega) (by omega),
            extract_insert_d _ 32 21 0 6 _ (by omega) (by omega),
            extract_insert_d _ 14 1 0 6 _ (by omega) (by omega),
            extract_insert_d _ 13 1 0 6 _ (by omega) (by omega),
            extract_insert_d _ 6 7 0 6 _ (by omega) (by omega),
            extract_insert_s _ 0 6 sbase (by omega) hsbase]
      have f2 : extractBitRanges (encodeWord (.smem op sbase sdata dlc glc offset soffset)) [(6, 7)] = sdata := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 6 7 _ (by omega) (by omega),
            extract_insert_d _ 32 21 6 7 _ (by omega) (by omega),
            extract_insert_d _ 14 1 6 7 _ (by omega) (by omega),
            extract_insert_d _ 13 1 6 7 _ (by omega) (by omega),
            extract_insert_s _ 6 7 sdata (by omega) hsdata]
      have f3 : extractBitRanges (encodeWord (.smem op sbase sdata dlc glc offset soffset)) [(13, 1)] = dlc := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 13 1 _ (by omega) (by omega),
            extract_insert_d _ 32 21 13 1 _ (by omega) (by omega),
            extract_insert_d _ 14 1 13 1 _ (by omega) (by omega),
            extract_insert_s _ 13 1 dlc (by omega) hdlc]
      have f4 : extractBitRanges (encodeWord (.smem op sbase sdata dlc glc offset soffset)) [(14, 1)] = glc := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 14 1 _ (by omega) (by omega),
            extract_insert_d _ 32 21 14 1 _ (by omega) (by omega),
            extract_insert_s _ 14 1 glc (by omega) hglc]
      have f5 : extractBitRanges (encodeWord (.smem op sbase sdata dlc glc offset soffset)) [(32, 21)] = offset := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 32 21 _ (by omega) (by omega),
            extract_insert_s _ 32 21 offset (by omega) hoff]
      have f6 : extractBitRanges (encodeWord (.smem op sbase sdata dlc glc offset soffset)) [(57, 7)] = soffset := by
        unfold encodeWord
        rw [extract_insert_s _ 57 7 soffset (by omega) hsoff]
      unfold encodeWord at h31 h30 h24 h26 f0 f1 f2 f3 f4 f5 f6
      dsimp only at h31 h30 h24 h26 f0 f1 f2 f3 f4 f5 f6 ⊢
      simp [h31, h30, h24, h26, f0, f1, f2, f3, f4, f5, f6]
  | vop1 op vdst src0 =>
      obtain ⟨hop, hvdst, hsrc0⟩ := hwf
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.vop1 op vdst src0)) [(31, 1)] = 0 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 9 31 1 _ (by omega) (by omega),
            extract_insert_d _ 17 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 9 8 31 1 _ (by omega) (by omega)]
        decide
      have h25 : extractBitRanges (encodeWord (.vop1 op vdst src0)) [(25, 7)] = 0x3F := by
        unfold encodeWord
        rw [extract_insert_d _ 0 9 25 7 _ (by omega) (by omega),
            extract_insert_d _ 17 8 25 7 _ (by omega) (by omega),
            extract_insert_d _ 9 8 25 7 _ (by omega) (by omega)]
        decide
      have f0 : extractBitRanges (encodeWord (.vop1 op vdst src0)) [(9, 8)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 0 9 9 8 _ (by omega) (by omega),
            extract_insert_d _ 17 8 9 8 _ (by omega) (by omega),
            extract_insert_s _ 9 8 op (by omega) hop]
      have f1 : extractBitRanges (encodeWord (.vop1 op vdst src0)) [(17, 8)] = vdst := by
        unfold encodeWord
        rw [extract_insert_d _ 0 9 17 8 _ (by omega) (by omega),
            extract_insert_s _ 17 8 vdst (by omega) hvdst]
      have f2 : extractBitRanges (encodeWord (.vop1 op vdst src0)) [(0, 9)] = src0 := by
        unfold encodeWord
        rw [extract_insert_s _ 0 9 src0 (by omega) hsrc0]
      unfold encodeWord at h31 h25 f0 f1 f2
      dsimp only at h31 h25 f0 f1 f2 ⊢
      simp [h31, h25, f0, f1, f2]
  | vop2 op vdst vsrc1 src0 =>
      obtain ⟨hop, hvdst, hvsrc1, hsrc0⟩ := hwf
      have hop6 : op < 64 := by omega
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.vop2 op vdst vsrc1 src0)) [(31, 1)] = 0 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 9 31 1 _ (by omega) (by omega),
            extract_insert_d _ 9 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 17 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 25 6 31 1 _ (by omega) (by omega)]
        decide
      have f0 : extractBitRanges (encodeWord (.vop2 op vdst vsrc1 src0)) [(25, 6)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 0 9 25 6 _ (by omega) (by omega),
            extract_insert_d _ 9 8 25 6 _ (by omega) (by omega),
            extract_insert_d _ 17 8 25 6 _ (by omega) (by omega),
            extract_insert_s _ 25 6 op (by omega) hop6]
      have f1 : extractBitRanges (encodeWord (.vop2 op vdst vsrc1 src0)) [(17, 8)] = vdst := by
        unfold encodeWord
        rw [extract_insert_d _ 0 9 17 8 _ (by omega) (by omega),
            extract_insert_d _ 9 8 17 8 _ (by omega) (by omega),
            extract_insert_s _ 17 8 vdst (by omega) hvdst]
      have f2 : extractBitRanges (encodeWord (.vop2 op vdst vsrc1 src0)) [(9, 8)] = vsrc1 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 9 9 8 _ (by omega) (by omega),
            extract_insert_s _ 9 8 vsrc1 (by omega) hvsrc1]
      have f3 : extractBitRanges (encodeWord (.vop2 op vdst vsrc1 src0)) [(0, 9)] = src0 := by
        unfold encodeWord
        rw [extract_insert_s _ 0 9 src0 (by omega) hsrc0]
      have hne3F := extract_25_7_ne_3F_of_25_6_lt _ (by rw [f0]; exact hop)
      unfold encodeWord at h31 f0 f1 f2 f3 hne3F
      dsimp only at h31 f0 f1 f2 f3 hne3F ⊢
      simp [h31, hne3F, f0, f1, f2, f3]
  | vop3 op vdst abs opSel clamp src0 src1 src2 omod neg =>
      obtain ⟨hop, hvdst, habs, hopsel, hclamp, hs0, hs1, hs2, homod, hneg⟩ := hwf
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 31 1 _ (by omega) (by omega),
            extract_insert_d _ 59 2 31 1 _ (by omega) (by omega),
            extract_insert_d _ 50 9 31 1 _ (by omega) (by omega),
            extract_insert_d _ 41 9 31 1 _ (by omega) (by omega),
            extract_insert_d _ 32 9 31 1 _ (by omega) (by omega),
            extract_insert_d _ 15 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 11 4 31 1 _ (by omega) (by omega),
            extract_insert_d _ 8 3 31 1 _ (by omega) (by omega),
            extract_insert_d _ 0 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 16 10 31 1 _ (by omega) (by omega)]
        decide
      have h30 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(30, 2)] = 3 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 30 2 _ (by omega) (by omega),
            extract_insert_d _ 59 2 30 2 _ (by omega) (by omega),
            extract_insert_d _ 50 9 30 2 _ (by omega) (by omega),
            extract_insert_d _ 41 9 30 2 _ (by omega) (by omega),
            extract_insert_d _ 32 9 30 2 _ (by omega) (by omega),
            extract_insert_d _ 15 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 11 4 30 2 _ (by omega) (by omega),
            extract_insert_d _ 8 3 30 2 _ (by omega) (by omega),
            extract_insert_d _ 0 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 16 10 30 2 _ (by omega) (by omega)]
        decide
      have h26 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(26, 6)] = 0x35 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 26 6 _ (by omega) (by omega),
            extract_insert_d _ 59 2 26 6 _ (by omega) (by omega),
            extract_insert_d _ 50 9 26 6 _ (by omega) (by omega),
            extract_insert_d _ 41 9 26 6 _ (by omega) (by omega),
            extract_insert_d _ 32 9 26 6 _ (by omega) (by omega),
            extract_insert_d _ 15 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 11 4 26 6 _ (by omega) (by omega),
            extract_insert_d _ 8 3 26 6 _ (by omega) (by omega),
            extract_insert_d _ 0 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 16 10 26 6 _ (by omega) (by omega)]
        decide
      have h24 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(24, 8)] ≠ 0xCC :=
        extract_24_8_ne_CC_of_26_6_ne _ h26 (by decide)
      have f0 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(16, 10)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 16 10 _ (by omega) (by omega),
            extract_insert_d _ 59 2 16 10 _ (by omega) (by omega),
            extract_insert_d _ 50 9 16 10 _ (by omega) (by omega),
            extract_insert_d _ 41 9 16 10 _ (by omega) (by omega),
            extract_insert_d _ 32 9 16 10 _ (by omega) (by omega),
            extract_insert_d _ 15 1 16 10 _ (by omega) (by omega),
            extract_insert_d _ 11 4 16 10 _ (by omega) (by omega),
            extract_insert_d _ 8 3 16 10 _ (by omega) (by omega),
            extract_insert_d _ 0 8 16 10 _ (by omega) (by omega),
            extract_insert_s _ 16 10 op (by omega) hop]
      have f1 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(0, 8)] = vdst := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 0 8 _ (by omega) (by omega),
            extract_insert_d _ 59 2 0 8 _ (by omega) (by omega),
            extract_insert_d _ 50 9 0 8 _ (by omega) (by omega),
            extract_insert_d _ 41 9 0 8 _ (by omega) (by omega),
            extract_insert_d _ 32 9 0 8 _ (by omega) (by omega),
            extract_insert_d _ 15 1 0 8 _ (by omega) (by omega),
            extract_insert_d _ 11 4 0 8 _ (by omega) (by omega),
            extract_insert_d _ 8 3 0 8 _ (by omega) (by omega),
            extract_insert_s _ 0 8 vdst (by omega) hvdst]
      have f2 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(8, 3)] = abs := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 8 3 _ (by omega) (by omega),
            extract_insert_d _ 59 2 8 3 _ (by omega) (by omega),
            extract_insert_d _ 50 9 8 3 _ (by omega) (by omega),
            extract_insert_d _ 41 9 8 3 _ (by omega) (by omega),
            extract_insert_d _ 32 9 8 3 _ (by omega) (by omega),
            extract_insert_d _ 15 1 8 3 _ (by omega) (by omega),
            extract_insert_d _ 11 4 8 3 _ (by omega) (by omega),
            extract_insert_s _ 8 3 abs (by omega) habs]
      have f3 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(11, 4)] = opSel := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 11 4 _ (by omega) (by omega),
            extract_insert_d _ 59 2 11 4 _ (by omega) (by omega),
            extract_insert_d _ 50 9 11 4 _ (by omega) (by omega),
            extract_insert_d _ 41 9 11 4 _ (by omega) (by omega),
            extract_insert_d _ 32 9 11 4 _ (by omega) (by omega),
            extract_insert_d _ 15 1 11 4 _ (by omega) (by omega),
            extract_insert_s _ 11 4 opSel (by omega) hopsel]
      have f4 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(15, 1)] = clamp := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 15 1 _ (by omega) (by omega),
            extract_insert_d _ 59 2 15 1 _ (by omega) (by omega),
            extract_insert_d _ 50 9 15 1 _ (by omega) (by omega),
            extract_insert_d _ 41 9 15 1 _ (by omega) (by omega),
            extract_insert_d _ 32 9 15 1 _ (by omega) (by omega),
            extract_insert_s _ 15 1 clamp (by omega) hclamp]
      have f5 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(32, 9)] = src0 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 32 9 _ (by omega) (by omega),
            extract_insert_d _ 59 2 32 9 _ (by omega) (by omega),
            extract_insert_d _ 50 9 32 9 _ (by omega) (by omega),
            extract_insert_d _ 41 9 32 9 _ (by omega) (by omega),
            extract_insert_s _ 32 9 src0 (by omega) hs0]
      have f6 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(41, 9)] = src1 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 41 9 _ (by omega) (by omega),
            extract_insert_d _ 59 2 41 9 _ (by omega) (by omega),
            extract_insert_d _ 50 9 41 9 _ (by omega) (by omega),
            extract_insert_s _ 41 9 src1 (by omega) hs1]
      have f7 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(50, 9)] = src2 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 50 9 _ (by omega) (by omega),
            extract_insert_d _ 59 2 50 9 _ (by omega) (by omega),
            extract_insert_s _ 50 9 src2 (by omega) hs2]
      have f8 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(59, 2)] = omod := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 59 2 _ (by omega) (by omega),
            extract_insert_s _ 59 2 omod (by omega) homod]
      have f9 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(61, 3)] = neg := by
        unfold encodeWord
        rw [extract_insert_s _ 61 3 neg (by omega) hneg]
      unfold encodeWord at h31 h30 h24 h26 f0 f1 f2 f3 f4 f5 f6 f7 f8 f9
      dsimp only at h31 h30 h24 h26 f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 ⊢
      simp [h31, h30, h24, h26, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9]
  | vop3p op vdst negHi opSel opSelHi clamp src0 src1 src2 neg =>
      obtain ⟨hop, hvdst, hneghi, hopsel, hopselhi, hclamp, hs0, hs1, hs2, hneg⟩ := hwf
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.vop3p op vdst negHi opSel opSelHi clamp src0 src1 src2 neg)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 31 1 _ (by omega) (by omega),
            extract_insert_d _ 50 9 31 1 _ (by omega) (by omega),
            extract_insert_d _ 41 9 31 1 _ (by omega) (by omega),
            extract_insert_d _ 32 9 31 1 _ (by omega) (by omega),
            extract_insert_d _ 15 1 31 1 _ (by omega) (by omega),
            extract_insert_d_gen _ [(59, 2), (14, 1)] [(31, 1)] _ (by decide) (by decide),
            extract_insert_d _ 11 3 31 1 _ (by omega) (by omega),
            extract_insert_d _ 8 3 31 1 _ (by omega) (by omega),
            extract_insert_d _ 0 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 16 7 31 1 _ (by omega) (by omega)]
        decide
      have h30 : extractBitRanges (encodeWord (.vop3p op vdst negHi opSel opSelHi clamp src0 src1 src2 neg)) [(30, 2)] = 3 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 30 2 _ (by omega) (by omega),
            extract_insert_d _ 50 9 30 2 _ (by omega) (by omega),
            extract_insert_d _ 41 9 30 2 _ (by omega) (by omega),
            extract_insert_d _ 32 9 30 2 _ (by omega) (by omega),
            extract_insert_d _ 15 1 30 2 _ (by omega) (by omega),
            extract_insert_d_gen _ [(59, 2), (14, 1)] [(30, 2)] _ (by decide) (by decide),
            extract_insert_d _ 11 3 30 2 _ (by omega) (by omega),
            extract_insert_d _ 8 3 30 2 _ (by omega) (by omega),
            extract_insert_d _ 0 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 16 7 30 2 _ (by omega) (by omega)]
        decide
      have h24 : extractBitRanges (encodeWord (.vop3p op vdst negHi opSel opSelHi clamp src0 src1 src2 neg)) [(24, 8)] = 0xCC := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 24 8 _ (by omega) (by omega),
            extract_insert_d _ 50 9 24 8 _ (by omega) (by omega),
            extract_insert_d _ 41 9 24 8 _ (by omega) (by omega),
            extract_insert_d _ 32 9 24 8 _ (by omega) (by omega),
            extract_insert_d _ 15 1 24 8 _ (by omega) (by omega),
            extract_insert_d_gen _ [(59, 2), (14, 1)] [(24, 8)] _ (by decide) (by decide),
            extract_insert_d _ 11 3 24 8 _ (by omega) (by omega),
            extract_insert_d _ 8 3 24 8 _ (by omega) (by omega),
            extract_insert_d _ 0 8 24 8 _ (by omega) (by omega),
            extract_insert_d _ 16 7 24 8 _ (by omega) (by omega)]
        decide
      have f0 : extractBitRanges (encodeWord (.vop3p op vdst negHi opSel opSelHi clamp src0 src1 src2 neg)) [(16, 7)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 16 7 _ (by omega) (by omega),
            extract_insert_d _ 50 9 16 7 _ (by omega) (by omega),
            extract_insert_d _ 41 9 16 7 _ (by omega) (by omega),
            extract_insert_d _ 32 9 16 7 _ (by omega) (by omega),
            extract_insert_d _ 15 1 16 7 _ (by omega) (by omega),
            extract_insert_d_gen _ [(59, 2), (14, 1)] [(16, 7)] _ (by decide) (by decide),
            extract_insert_d _ 11 3 16 7 _ (by omega) (by omega),
            extract_insert_d _ 8 3 16 7 _ (by omega) (by omega),
            extract_insert_d _ 0 8 16 7 _ (by omega) (by omega),
            extract_insert_s _ 16 7 op (by omega) hop]
      have f1 : extractBitRanges (encodeWord (.vop3p op vdst negHi opSel opSelHi clamp src0 src1 src2 neg)) [(0, 8)] = vdst := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 0 8 _ (by omega) (by omega),
            extract_insert_d _ 50 9 0 8 _ (by omega) (by omega),
            extract_insert_d _ 41 9 0 8 _ (by omega) (by omega),
            extract_insert_d _ 32 9 0 8 _ (by omega) (by omega),
            extract_insert_d _ 15 1 0 8 _ (by omega) (by omega),
            extract_insert_d_gen _ [(59, 2), (14, 1)] [(0, 8)] _ (by decide) (by decide),
            extract_insert_d _ 11 3 0 8 _ (by omega) (by omega),
            extract_insert_d _ 8 3 0 8 _ (by omega) (by omega),
            extract_insert_s _ 0 8 vdst (by omega) hvdst]
      have f2 : extractBitRanges (encodeWord (.vop3p op vdst negHi opSel opSelHi clamp src0 src1 src2 neg)) [(8, 3)] = negHi := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 8 3 _ (by omega) (by omega),
            extract_insert_d _ 50 9 8 3 _ (by omega) (by omega),
            extract_insert_d _ 41 9 8 3 _ (by omega) (by omega),
            extract_insert_d _ 32 9 8 3 _ (by omega) (by omega),
            extract_insert_d _ 15 1 8 3 _ (by omega) (by omega),
            extract_insert_d_gen _ [(59, 2), (14, 1)] [(8, 3)] _ (by decide) (by decide),
            extract_insert_d _ 11 3 8 3 _ (by omega) (by omega),
            extract_insert_s _ 8 3 negHi (by omega) hneghi]
      have f3 : extractBitRanges (encodeWord (.vop3p op vdst negHi opSel opSelHi clamp src0 src1 src2 neg)) [(11, 3)] = opSel := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 11 3 _ (by omega) (by omega),
            extract_insert_d _ 50 9 11 3 _ (by omega) (by omega),
            extract_insert_d _ 41 9 11 3 _ (by omega) (by omega),
            extract_insert_d _ 32 9 11 3 _ (by omega) (by omega),
            extract_insert_d _ 15 1 11 3 _ (by omega) (by omega),
            extract_insert_d_gen _ [(59, 2), (14, 1)] [(11, 3)] _ (by decide) (by decide),
            extract_insert_s _ 11 3 opSel (by omega) hopsel]
      have f4 : extractBitRanges (encodeWord (.vop3p op vdst negHi opSel opSelHi clamp src0 src1 src2 neg)) [(59, 2), (14, 1)] = opSelHi := by
        unfold encodeWord
        rw [extract_insert_d_gen _ [(61, 3)] [(59, 2), (14, 1)] _ (by decide) (by decide),
            extract_insert_d_gen _ [(50, 9)] [(59, 2), (14, 1)] _ (by decide) (by decide),
            extract_insert_d_gen _ [(41, 9)] [(59, 2), (14, 1)] _ (by decide) (by decide),
            extract_insert_d_gen _ [(32, 9)] [(59, 2), (14, 1)] _ (by decide) (by decide),
            extract_insert_d_gen _ [(15, 1)] [(59, 2), (14, 1)] _ (by decide) (by decide),
            extract_insert_s_gen _ [(59, 2), (14, 1)] opSelHi (by decide) (by simpa [totalBits] using hopselhi)]
      have f5 : extractBitRanges (encodeWord (.vop3p op vdst negHi opSel opSelHi clamp src0 src1 src2 neg)) [(15, 1)] = clamp := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 15 1 _ (by omega) (by omega),
            extract_insert_d _ 50 9 15 1 _ (by omega) (by omega),
            extract_insert_d _ 41 9 15 1 _ (by omega) (by omega),
            extract_insert_d _ 32 9 15 1 _ (by omega) (by omega),
            extract_insert_s _ 15 1 clamp (by omega) hclamp]
      have f6 : extractBitRanges (encodeWord (.vop3p op vdst negHi opSel opSelHi clamp src0 src1 src2 neg)) [(32, 9)] = src0 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 32 9 _ (by omega) (by omega),
            extract_insert_d _ 50 9 32 9 _ (by omega) (by omega),
            extract_insert_d _ 41 9 32 9 _ (by omega) (by omega),
            extract_insert_s _ 32 9 src0 (by omega) hs0]
      have f7 : extractBitRanges (encodeWord (.vop3p op vdst negHi opSel opSelHi clamp src0 src1 src2 neg)) [(41, 9)] = src1 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 41 9 _ (by omega) (by omega),
            extract_insert_d _ 50 9 41 9 _ (by omega) (by omega),
            extract_insert_s _ 41 9 src1 (by omega) hs1]
      have f8 : extractBitRanges (encodeWord (.vop3p op vdst negHi opSel opSelHi clamp src0 src1 src2 neg)) [(50, 9)] = src2 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 50 9 _ (by omega) (by omega),
            extract_insert_s _ 50 9 src2 (by omega) hs2]
      have f9 : extractBitRanges (encodeWord (.vop3p op vdst negHi opSel opSelHi clamp src0 src1 src2 neg)) [(61, 3)] = neg := by
        unfold encodeWord
        rw [extract_insert_s _ 61 3 neg (by omega) hneg]
      unfold encodeWord at h31 h30 h24 f0 f1 f2 f3 f4 f5 f6 f7 f8 f9
      dsimp only at h31 h30 h24 f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 ⊢
      simp [h31, h30, h24, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9]
  | ds op gds offset0 offset1 addr_ data0 data1 vdst =>
      obtain ⟨hop, hgds, ho0, ho1, haddr, hd0, hd1, hvdst⟩ := hwf
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.ds op gds offset0 offset1 addr_ data0 data1 vdst)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 48 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 40 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 8 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 0 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 17 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 18 8 31 1 _ (by omega) (by omega)]
        decide
      have h30 : extractBitRanges (encodeWord (.ds op gds offset0 offset1 addr_ data0 data1 vdst)) [(30, 2)] = 3 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 48 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 40 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 32 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 8 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 0 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 17 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 18 8 30 2 _ (by omega) (by omega)]
        decide
      have h26 : extractBitRanges (encodeWord (.ds op gds offset0 offset1 addr_ data0 data1 vdst)) [(26, 6)] = 0x36 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 48 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 40 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 32 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 8 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 0 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 17 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 18 8 26 6 _ (by omega) (by omega)]
        decide
      have h24 : extractBitRanges (encodeWord (.ds op gds offset0 offset1 addr_ data0 data1 vdst)) [(24, 8)] ≠ 0xCC :=
        extract_24_8_ne_CC_of_26_6_ne _ h26 (by decide)
      have f0 : extractBitRanges (encodeWord (.ds op gds offset0 offset1 addr_ data0 data1 vdst)) [(18, 8)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 18 8 _ (by omega) (by omega),
            extract_insert_d _ 48 8 18 8 _ (by omega) (by omega),
            extract_insert_d _ 40 8 18 8 _ (by omega) (by omega),
            extract_insert_d _ 32 8 18 8 _ (by omega) (by omega),
            extract_insert_d _ 8 8 18 8 _ (by omega) (by omega),
            extract_insert_d _ 0 8 18 8 _ (by omega) (by omega),
            extract_insert_d _ 17 1 18 8 _ (by omega) (by omega),
            extract_insert_s _ 18 8 op (by omega) hop]
      have f1 : extractBitRanges (encodeWord (.ds op gds offset0 offset1 addr_ data0 data1 vdst)) [(17, 1)] = gds := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 17 1 _ (by omega) (by omega),
            extract_insert_d _ 48 8 17 1 _ (by omega) (by omega),
            extract_insert_d _ 40 8 17 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 17 1 _ (by omega) (by omega),
            extract_insert_d _ 8 8 17 1 _ (by omega) (by omega),
            extract_insert_d _ 0 8 17 1 _ (by omega) (by omega),
            extract_insert_s _ 17 1 gds (by omega) hgds]
      have f2 : extractBitRanges (encodeWord (.ds op gds offset0 offset1 addr_ data0 data1 vdst)) [(0, 8)] = offset0 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 0 8 _ (by omega) (by omega),
            extract_insert_d _ 48 8 0 8 _ (by omega) (by omega),
            extract_insert_d _ 40 8 0 8 _ (by omega) (by omega),
            extract_insert_d _ 32 8 0 8 _ (by omega) (by omega),
            extract_insert_d _ 8 8 0 8 _ (by omega) (by omega),
            extract_insert_s _ 0 8 offset0 (by omega) ho0]
      have f3 : extractBitRanges (encodeWord (.ds op gds offset0 offset1 addr_ data0 data1 vdst)) [(8, 8)] = offset1 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 8 8 _ (by omega) (by omega),
            extract_insert_d _ 48 8 8 8 _ (by omega) (by omega),
            extract_insert_d _ 40 8 8 8 _ (by omega) (by omega),
            extract_insert_d _ 32 8 8 8 _ (by omega) (by omega),
            extract_insert_s _ 8 8 offset1 (by omega) ho1]
      have f4 : extractBitRanges (encodeWord (.ds op gds offset0 offset1 addr_ data0 data1 vdst)) [(32, 8)] = addr_ := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 32 8 _ (by omega) (by omega),
            extract_insert_d _ 48 8 32 8 _ (by omega) (by omega),
            extract_insert_d _ 40 8 32 8 _ (by omega) (by omega),
            extract_insert_s _ 32 8 addr_ (by omega) haddr]
      have f5 : extractBitRanges (encodeWord (.ds op gds offset0 offset1 addr_ data0 data1 vdst)) [(40, 8)] = data0 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 40 8 _ (by omega) (by omega),
            extract_insert_d _ 48 8 40 8 _ (by omega) (by omega),
            extract_insert_s _ 40 8 data0 (by omega) hd0]
      have f6 : extractBitRanges (encodeWord (.ds op gds offset0 offset1 addr_ data0 data1 vdst)) [(48, 8)] = data1 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 48 8 _ (by omega) (by omega),
            extract_insert_s _ 48 8 data1 (by omega) hd1]
      have f7 : extractBitRanges (encodeWord (.ds op gds offset0 offset1 addr_ data0 data1 vdst)) [(56, 8)] = vdst := by
        unfold encodeWord
        rw [extract_insert_s _ 56 8 vdst (by omega) hvdst]
      unfold encodeWord at h31 h30 h24 h26 f0 f1 f2 f3 f4 f5 f6 f7
      dsimp only at h31 h30 h24 h26 f0 f1 f2 f3 f4 f5 f6 f7 ⊢
      simp [h31, h30, h24, h26, f0, f1, f2, f3, f4, f5, f6, f7]
  | flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst =>
      obtain ⟨hop, hseg, hoff, hdlc, hglc, hslc, haddr, hdata, hsaddr, hsve, hvdst⟩ := hwf
      have hsegLt : seg < 2 ^ 2 := by rw [hseg]; omega
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 55 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 48 7 31 1 _ (by omega) (by omega),
            extract_insert_d _ 40 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 15 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 14 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 13 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 0 13 31 1 _ (by omega) (by omega),
            extract_insert_d _ 16 2 31 1 _ (by omega) (by omega),
            extract_insert_d _ 18 7 31 1 _ (by omega) (by omega)]
        decide
      have h30 : extractBitRanges (encodeWord (.flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst)) [(30, 2)] = 3 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 55 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 48 7 30 2 _ (by omega) (by omega),
            extract_insert_d _ 40 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 32 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 15 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 14 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 13 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 0 13 30 2 _ (by omega) (by omega),
            extract_insert_d _ 16 2 30 2 _ (by omega) (by omega),
            extract_insert_d _ 18 7 30 2 _ (by omega) (by omega)]
        decide
      have h26 : extractBitRanges (encodeWord (.flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst)) [(26, 6)] = 0x37 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 55 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 48 7 26 6 _ (by omega) (by omega),
            extract_insert_d _ 40 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 32 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 15 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 14 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 13 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 0 13 26 6 _ (by omega) (by omega),
            extract_insert_d _ 16 2 26 6 _ (by omega) (by omega),
            extract_insert_d _ 18 7 26 6 _ (by omega) (by omega)]
        decide
      have h24 : extractBitRanges (encodeWord (.flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst)) [(24, 8)] ≠ 0xCC :=
        extract_24_8_ne_CC_of_26_6_ne _ h26 (by decide)
      have f0 : extractBitRanges (encodeWord (.flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst)) [(18, 7)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 18 7 _ (by omega) (by omega),
            extract_insert_d _ 55 1 18 7 _ (by omega) (by omega),
            extract_insert_d _ 48 7 18 7 _ (by omega) (by omega),
            extract_insert_d _ 40 8 18 7 _ (by omega) (by omega),
            extract_insert_d _ 32 8 18 7 _ (by omega) (by omega),
            extract_insert_d _ 15 1 18 7 _ (by omega) (by omega),
            extract_insert_d _ 14 1 18 7 _ (by omega) (by omega),
            extract_insert_d _ 13 1 18 7 _ (by omega) (by omega),
            extract_insert_d _ 0 13 18 7 _ (by omega) (by omega),
            extract_insert_d _ 16 2 18 7 _ (by omega) (by omega),
            extract_insert_s _ 18 7 op (by omega) hop]
      have f1 : extractBitRanges (encodeWord (.flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst)) [(16, 2)] = seg := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 16 2 _ (by omega) (by omega),
            extract_insert_d _ 55 1 16 2 _ (by omega) (by omega),
            extract_insert_d _ 48 7 16 2 _ (by omega) (by omega),
            extract_insert_d _ 40 8 16 2 _ (by omega) (by omega),
            extract_insert_d _ 32 8 16 2 _ (by omega) (by omega),
            extract_insert_d _ 15 1 16 2 _ (by omega) (by omega),
            extract_insert_d _ 14 1 16 2 _ (by omega) (by omega),
            extract_insert_d _ 13 1 16 2 _ (by omega) (by omega),
            extract_insert_d _ 0 13 16 2 _ (by omega) (by omega),
            extract_insert_s _ 16 2 seg (by omega) hsegLt]
      have f2 : extractBitRanges (encodeWord (.flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst)) [(0, 13)] = offset := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 0 13 _ (by omega) (by omega),
            extract_insert_d _ 55 1 0 13 _ (by omega) (by omega),
            extract_insert_d _ 48 7 0 13 _ (by omega) (by omega),
            extract_insert_d _ 40 8 0 13 _ (by omega) (by omega),
            extract_insert_d _ 32 8 0 13 _ (by omega) (by omega),
            extract_insert_d _ 15 1 0 13 _ (by omega) (by omega),
            extract_insert_d _ 14 1 0 13 _ (by omega) (by omega),
            extract_insert_d _ 13 1 0 13 _ (by omega) (by omega),
            extract_insert_s _ 0 13 offset (by omega) hoff]
      have f3 : extractBitRanges (encodeWord (.flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst)) [(13, 1)] = dlc := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 13 1 _ (by omega) (by omega),
            extract_insert_d _ 55 1 13 1 _ (by omega) (by omega),
            extract_insert_d _ 48 7 13 1 _ (by omega) (by omega),
            extract_insert_d _ 40 8 13 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 13 1 _ (by omega) (by omega),
            extract_insert_d _ 15 1 13 1 _ (by omega) (by omega),
            extract_insert_d _ 14 1 13 1 _ (by omega) (by omega),
            extract_insert_s _ 13 1 dlc (by omega) hdlc]
      have f4 : extractBitRanges (encodeWord (.flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst)) [(14, 1)] = glc := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 14 1 _ (by omega) (by omega),
            extract_insert_d _ 55 1 14 1 _ (by omega) (by omega),
            extract_insert_d _ 48 7 14 1 _ (by omega) (by omega),
            extract_insert_d _ 40 8 14 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 14 1 _ (by omega) (by omega),
            extract_insert_d _ 15 1 14 1 _ (by omega) (by omega),
            extract_insert_s _ 14 1 glc (by omega) hglc]
      have f5 : extractBitRanges (encodeWord (.flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst)) [(15, 1)] = slc := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 15 1 _ (by omega) (by omega),
            extract_insert_d _ 55 1 15 1 _ (by omega) (by omega),
            extract_insert_d _ 48 7 15 1 _ (by omega) (by omega),
            extract_insert_d _ 40 8 15 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 15 1 _ (by omega) (by omega),
            extract_insert_s _ 15 1 slc (by omega) hslc]
      have f6 : extractBitRanges (encodeWord (.flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst)) [(32, 8)] = addr_ := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 32 8 _ (by omega) (by omega),
            extract_insert_d _ 55 1 32 8 _ (by omega) (by omega),
            extract_insert_d _ 48 7 32 8 _ (by omega) (by omega),
            extract_insert_d _ 40 8 32 8 _ (by omega) (by omega),
            extract_insert_s _ 32 8 addr_ (by omega) haddr]
      have f7 : extractBitRanges (encodeWord (.flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst)) [(40, 8)] = data := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 40 8 _ (by omega) (by omega),
            extract_insert_d _ 55 1 40 8 _ (by omega) (by omega),
            extract_insert_d _ 48 7 40 8 _ (by omega) (by omega),
            extract_insert_s _ 40 8 data (by omega) hdata]
      have f8 : extractBitRanges (encodeWord (.flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst)) [(48, 7)] = saddr := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 48 7 _ (by omega) (by omega),
            extract_insert_d _ 55 1 48 7 _ (by omega) (by omega),
            extract_insert_s _ 48 7 saddr (by omega) hsaddr]
      have f9 : extractBitRanges (encodeWord (.flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst)) [(55, 1)] = sve := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 55 1 _ (by omega) (by omega),
            extract_insert_s _ 55 1 sve (by omega) hsve]
      have f10 : extractBitRanges (encodeWord (.flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst)) [(56, 8)] = vdst := by
        unfold encodeWord
        rw [extract_insert_s _ 56 8 vdst (by omega) hvdst]
      have h24b : (extractBitRanges (encodeWord (.flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst)) [(24, 8)] == 0xCC) = false :=
        beq_false_of_ne h24
      unfold encodeWord at h31 h30 h24b h26 f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 f10
      dsimp only at h31 h30 h24b h26 f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 f10 ⊢
      simp [h31, h30, h24b, h26, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10]
      simp [hseg]

private theorem nat_lt_pow2_32_of_testBit {x : Nat}
    (h : ∀ i, 32 ≤ i → x.testBit i = false) : x < 2 ^ 32 := by
  have heq : x = x &&& (2 ^ 32 - 1) := by
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_and, testBit_pow2_sub_one]
    by_cases hi : i < 32
    · simp [hi]
    · have hi32 : 32 ≤ i := by omega
      simp [hi, h i hi32]
  have hle : x &&& (2 ^ 32 - 1) ≤ 2 ^ 32 - 1 := Nat.and_le_right
  omega

private theorem insert_preserves_lt32 (base : UInt64) (off cnt val : Nat)
    (hbase : base.toNat < 2 ^ 32) (h32 : off + cnt ≤ 32) :
    (insertBitRanges base [(off, cnt)] val).toNat < 2 ^ 32 := by
  have hb64 : off + cnt ≤ 64 := by omega
  have hinfo := insertRanges_foldl_info [(off, cnt)] val base.toNat 0 base.toNat_lt
    (validBitRanges_singleton hb64)
  have htoNat : (insertBitRanges base [(off, cnt)] val).toNat =
      ([(off, cnt)].foldl (insertRangeStep val) (base.toNat, 0)).1 := by
    unfold insertBitRanges; dsimp only
    change (([(off, cnt)].foldl (insertRangeStep val) (base.toNat, 0)).1 % 2 ^ 64) = _
    exact Nat.mod_eq_of_lt hinfo.2.1
  rw [htoNat]
  apply nat_lt_pow2_32_of_testBit
  intro i hi32
  have hnot : ¬ InRanges [(off, cnt)] i := by
    intro ⟨r, hm, hir⟩
    simp only [List.mem_singleton] at hm; subst hm
    dsimp only [InBitRange] at hir; omega
  rw [hinfo.2.2 i hnot]
  exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hbase (Nat.pow_le_pow_right (by omega) hi32))

private theorem decodeU32LE_encodeWord_32 (q : UInt64) (hq : q.toNat < 2 ^ 32) :
    (decodeU32LE (encodeU32LE (UInt32.ofNat (q.toNat &&& 0xFFFFFFFF))) 0).toUInt64 = q := by
  rw [decodeU32LE_encodeU32LE]
  have hm : q.toNat &&& 0xFFFFFFFF = q.toNat := by
    change q.toNat &&& (2 ^ 32 - 1) = q.toNat
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_and, testBit_pow2_sub_one]
    by_cases hi : i < 32
    · simp [hi]
    · simp [hi, Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hq (Nat.pow_le_pow_right (by omega) (by omega : 32 ≤ i)))]
  rw [hm]
  have h64 : (UInt32.ofNat q.toNat).toUInt64.toNat = q.toNat := by
    rw [UInt32.toNat_toUInt64, UInt32.toNat_ofNat', Nat.mod_eq_of_lt hq]
  apply congrArg UInt64.ofBitVec
  apply BitVec.eq_of_toNat_eq
  exact h64

private theorem decodeU32LE_encodeU64LE_0 (q : UInt64) :
    decodeU32LE (encodeU64LE q) 0 = UInt32.ofNat (q.toNat &&& 0xFFFFFFFF) := by
  have hloLt : q.toNat &&& 0xFFFFFFFF < 2 ^ 32 := by
    have := Nat.and_le_right (n := q.toNat) (m := 0xFFFFFFFF); omega
  obtain ⟨hsz, h0, h1, h2, h3, _, _, _, _⟩ := byteArray8_spec
    (UInt8.ofNat ((q.toNat &&& 0xFFFFFFFF) &&& 0xFF))
    (UInt8.ofNat (((q.toNat &&& 0xFFFFFFFF) >>> 8) &&& 0xFF))
    (UInt8.ofNat (((q.toNat &&& 0xFFFFFFFF) >>> 16) &&& 0xFF))
    (UInt8.ofNat (((q.toNat &&& 0xFFFFFFFF) >>> 24) &&& 0xFF))
    (UInt8.ofNat (((q.toNat >>> 32) &&& 0xFFFFFFFF) &&& 0xFF))
    (UInt8.ofNat ((((q.toNat >>> 32) &&& 0xFFFFFFFF) >>> 8) &&& 0xFF))
    (UInt8.ofNat ((((q.toNat >>> 32) &&& 0xFFFFFFFF) >>> 16) &&& 0xFF))
    (UInt8.ofNat ((((q.toNat >>> 32) &&& 0xFFFFFFFF) >>> 24) &&& 0xFF))
  unfold decodeU32LE encodeU64LE; dsimp only
  rw [Nat.zero_add, hsz]
  have h4le8 : 4 ≤ 8 := by decide
  simp only [h4le8, ↓reduceIte]
  rw [h0, h1, h2, h3,
    u8_toNat_ofNat_and_ff, u8_toNat_ofNat_and_ff, u8_toNat_ofNat_and_ff, u8_toNat_ofNat_and_ff,
    byteReassemble32_eq hloLt]

private theorem encodeBytes32_sound (w : Rdna3DecodedWord) (q : UInt64)
    (hsz4 : w.byteSize = 4) (hq : w.encodeWord = q) (hq32 : q.toNat < 2 ^ 32)
    (hnot64 : (extractBitRanges q [(31, 1)] == 1 && extractBitRanges q [(30, 2)] != 2) = false)
    (hdec : decodeWord q = some w) :
    decodeBytes w.encodeBytes = some w := by
  have hbs : w.encodeBytes = encodeU32LE (UInt32.ofNat (q.toNat &&& 0xFFFFFFFF)) := by
    unfold encodeBytes; rw [hsz4, hq]; rfl
  have hszBs : w.encodeBytes.size = 4 := by
    rw [hbs]; unfold encodeU32LE; simp [ByteArray.size]
  unfold decodeBytes
  simp only [hszBs, show ¬ (4 < 4) by decide, ↓reduceIte]
  rw [hbs, decodeU32LE_encodeWord_32 q hq32]
  have his64 : (extractBitRanges q [(31, 1)] == 1 && extractBitRanges q [(30, 2)] != 2 &&
      (extractBitRanges q [(24, 8)] == 0xCC || extractBitRanges q [(26, 6)] == 0x35 ||
       extractBitRanges q [(26, 6)] == 0x36 || extractBitRanges q [(26, 6)] == 0x37 ||
       extractBitRanges q [(26, 6)] == 0x3D)) = false := by
    rw [hnot64]; rfl
  rw [his64]
  simpa using hdec

private theorem encodeBytes64_sound (w : Rdna3DecodedWord) (q : UInt64)
    (hsz8 : w.byteSize = 8) (hq : w.encodeWord = q)
    (his64q : (extractBitRanges q [(31, 1)] == 1 && extractBitRanges q [(30, 2)] != 2 &&
      (extractBitRanges q [(24, 8)] == 0xCC || extractBitRanges q [(26, 6)] == 0x35 ||
       extractBitRanges q [(26, 6)] == 0x36 || extractBitRanges q [(26, 6)] == 0x37 ||
       extractBitRanges q [(26, 6)] == 0x3D)) = true)
    (hdec : decodeWord q = some w) :
    decodeBytes w.encodeBytes = some w := by
  have hbs : w.encodeBytes = encodeU64LE q := by
    unfold encodeBytes; rw [hsz8, hq]; rfl
  have hszBs : w.encodeBytes.size = 8 := by
    rw [hbs]; unfold encodeU64LE; simp [ByteArray.size]
  unfold decodeBytes
  simp only [hszBs, show ¬ (8 < 4) by decide, show ¬ (8 < 8) by decide, ↓reduceIte]
  rw [hbs, decodeU32LE_encodeU64LE_0, decodeU64LE_encodeU64LE]
  have h31 := extract_mask32_lo_eq q [(31, 1)] (by intro r hr; simp at hr; subst hr; omega)
  have h30 := extract_mask32_lo_eq q [(30, 2)] (by intro r hr; simp at hr; subst hr; omega)
  have h24 := extract_mask32_lo_eq q [(24, 8)] (by intro r hr; simp at hr; subst hr; omega)
  have h26 := extract_mask32_lo_eq q [(26, 6)] (by intro r hr; simp at hr; subst hr; omega)
  rw [h31, h30, h24, h26, his64q]
  simpa using hdec

theorem decodeBytes_encodeBytes (w : Rdna3DecodedWord) (hwf : w.WellFormed) :
    decodeBytes w.encodeBytes = some w := by
  have hdec := decodeWord_encodeWord w hwf
  cases w with
  | sop1 op sdst ssrc0 =>
      refine encodeBytes32_sound (.sop1 op sdst ssrc0) _ rfl rfl ?_ ?_ hdec
      · unfold encodeWord
        exact insert_preserves_lt32 _ 0 8 _
          (insert_preserves_lt32 _ 16 7 _
            (insert_preserves_lt32 _ 8 8 _ (by decide) (by omega)) (by omega)) (by omega)
      · have h30 : extractBitRanges (encodeWord (.sop1 op sdst ssrc0)) [(30, 2)] = 2 := by
          unfold encodeWord
          rw [extract_insert_d _ 0 8 30 2 _ (by omega) (by omega),
              extract_insert_d _ 16 7 30 2 _ (by omega) (by omega),
              extract_insert_d _ 8 8 30 2 _ (by omega) (by omega)]; decide
        simp [h30]
  | sop2 op sdst ssrc1 ssrc0 =>
      refine encodeBytes32_sound (.sop2 op sdst ssrc1 ssrc0) _ rfl rfl ?_ ?_ hdec
      · unfold encodeWord
        exact insert_preserves_lt32 _ 0 8 _
          (insert_preserves_lt32 _ 8 8 _
            (insert_preserves_lt32 _ 16 7 _
              (insert_preserves_lt32 _ 23 7 _ (by decide) (by omega)) (by omega)) (by omega)) (by omega)
      · have h30 : extractBitRanges (encodeWord (.sop2 op sdst ssrc1 ssrc0)) [(30, 2)] = 2 := by
          unfold encodeWord
          rw [extract_insert_d _ 0 8 30 2 _ (by omega) (by omega),
              extract_insert_d _ 8 8 30 2 _ (by omega) (by omega),
              extract_insert_d _ 16 7 30 2 _ (by omega) (by omega),
              extract_insert_d _ 23 7 30 2 _ (by omega) (by omega)]; decide
        simp [h30]
  | sopk op sdst simm16 =>
      refine encodeBytes32_sound (.sopk op sdst simm16) _ rfl rfl ?_ ?_ hdec
      · unfold encodeWord
        exact insert_preserves_lt32 _ 0 16 _
          (insert_preserves_lt32 _ 16 7 _
            (insert_preserves_lt32 _ 23 5 _ (by decide) (by omega)) (by omega)) (by omega)
      · have h30 : extractBitRanges (encodeWord (.sopk op sdst simm16)) [(30, 2)] = 2 := by
          unfold encodeWord
          rw [extract_insert_d _ 0 16 30 2 _ (by omega) (by omega),
              extract_insert_d _ 16 7 30 2 _ (by omega) (by omega),
              extract_insert_d _ 23 5 30 2 _ (by omega) (by omega)]; decide
        simp [h30]
  | sopc op ssrc1 ssrc0 =>
      refine encodeBytes32_sound (.sopc op ssrc1 ssrc0) _ rfl rfl ?_ ?_ hdec
      · unfold encodeWord
        exact insert_preserves_lt32 _ 0 8 _
          (insert_preserves_lt32 _ 8 8 _
            (insert_preserves_lt32 _ 16 7 _ (by decide) (by omega)) (by omega)) (by omega)
      · have h30 : extractBitRanges (encodeWord (.sopc op ssrc1 ssrc0)) [(30, 2)] = 2 := by
          unfold encodeWord
          rw [extract_insert_d _ 0 8 30 2 _ (by omega) (by omega),
              extract_insert_d _ 8 8 30 2 _ (by omega) (by omega),
              extract_insert_d _ 16 7 30 2 _ (by omega) (by omega)]; decide
        simp [h30]
  | sopp op simm16 =>
      refine encodeBytes32_sound (.sopp op simm16) _ rfl rfl ?_ ?_ hdec
      · unfold encodeWord
        exact insert_preserves_lt32 _ 0 16 _
          (insert_preserves_lt32 _ 16 7 _ (by decide) (by omega)) (by omega)
      · have h30 : extractBitRanges (encodeWord (.sopp op simm16)) [(30, 2)] = 2 := by
          unfold encodeWord
          rw [extract_insert_d _ 0 16 30 2 _ (by omega) (by omega),
              extract_insert_d _ 16 7 30 2 _ (by omega) (by omega)]; decide
        simp [h30]
  | vop1 op vdst src0 =>
      refine encodeBytes32_sound (.vop1 op vdst src0) _ rfl rfl ?_ ?_ hdec
      · unfold encodeWord
        exact insert_preserves_lt32 _ 0 9 _
          (insert_preserves_lt32 _ 17 8 _
            (insert_preserves_lt32 _ 9 8 _ (by decide) (by omega)) (by omega)) (by omega)
      · have h31 : extractBitRanges (encodeWord (.vop1 op vdst src0)) [(31, 1)] = 0 := by
          unfold encodeWord
          rw [extract_insert_d _ 0 9 31 1 _ (by omega) (by omega),
              extract_insert_d _ 17 8 31 1 _ (by omega) (by omega),
              extract_insert_d _ 9 8 31 1 _ (by omega) (by omega)]; decide
        simp [h31]
  | vop2 op vdst vsrc1 src0 =>
      refine encodeBytes32_sound (.vop2 op vdst vsrc1 src0) _ rfl rfl ?_ ?_ hdec
      · unfold encodeWord
        exact insert_preserves_lt32 _ 0 9 _
          (insert_preserves_lt32 _ 9 8 _
            (insert_preserves_lt32 _ 17 8 _
              (insert_preserves_lt32 _ 25 6 _ (by decide) (by omega)) (by omega)) (by omega)) (by omega)
      · have h31 : extractBitRanges (encodeWord (.vop2 op vdst vsrc1 src0)) [(31, 1)] = 0 := by
          unfold encodeWord
          rw [extract_insert_d _ 0 9 31 1 _ (by omega) (by omega),
              extract_insert_d _ 9 8 31 1 _ (by omega) (by omega),
              extract_insert_d _ 17 8 31 1 _ (by omega) (by omega),
              extract_insert_d _ 25 6 31 1 _ (by omega) (by omega)]; decide
        simp [h31]
  | smem op sbase sdata dlc glc offset soffset =>
      refine encodeBytes64_sound (.smem op sbase sdata dlc glc offset soffset) _ rfl rfl ?_ hdec
      have h31 : extractBitRanges (encodeWord (.smem op sbase sdata dlc glc offset soffset)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 31 1 _ (by omega) (by omega), extract_insert_d _ 32 21 31 1 _ (by omega) (by omega),
            extract_insert_d _ 14 1 31 1 _ (by omega) (by omega), extract_insert_d _ 13 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 6 7 31 1 _ (by omega) (by omega), extract_insert_d _ 0 6 31 1 _ (by omega) (by omega),
            extract_insert_d _ 18 8 31 1 _ (by omega) (by omega)]; decide
      have h30 : extractBitRanges (encodeWord (.smem op sbase sdata dlc glc offset soffset)) [(30, 2)] = 3 := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 30 2 _ (by omega) (by omega), extract_insert_d _ 32 21 30 2 _ (by omega) (by omega),
            extract_insert_d _ 14 1 30 2 _ (by omega) (by omega), extract_insert_d _ 13 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 6 7 30 2 _ (by omega) (by omega), extract_insert_d _ 0 6 30 2 _ (by omega) (by omega),
            extract_insert_d _ 18 8 30 2 _ (by omega) (by omega)]; decide
      have h26 : extractBitRanges (encodeWord (.smem op sbase sdata dlc glc offset soffset)) [(26, 6)] = 0x3D := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 26 6 _ (by omega) (by omega), extract_insert_d _ 32 21 26 6 _ (by omega) (by omega),
            extract_insert_d _ 14 1 26 6 _ (by omega) (by omega), extract_insert_d _ 13 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 6 7 26 6 _ (by omega) (by omega), extract_insert_d _ 0 6 26 6 _ (by omega) (by omega),
            extract_insert_d _ 18 8 26 6 _ (by omega) (by omega)]; decide
      simp [h31, h30, h26]
  | vop3 op vdst abs opSel clamp src0 src1 src2 omod neg =>
      refine encodeBytes64_sound (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg) _ rfl rfl ?_ hdec
      have h31 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 31 1 _ (by omega) (by omega), extract_insert_d _ 59 2 31 1 _ (by omega) (by omega),
            extract_insert_d _ 50 9 31 1 _ (by omega) (by omega), extract_insert_d _ 41 9 31 1 _ (by omega) (by omega),
            extract_insert_d _ 32 9 31 1 _ (by omega) (by omega), extract_insert_d _ 15 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 11 4 31 1 _ (by omega) (by omega), extract_insert_d _ 8 3 31 1 _ (by omega) (by omega),
            extract_insert_d _ 0 8 31 1 _ (by omega) (by omega), extract_insert_d _ 16 10 31 1 _ (by omega) (by omega)]; decide
      have h30 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(30, 2)] = 3 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 30 2 _ (by omega) (by omega), extract_insert_d _ 59 2 30 2 _ (by omega) (by omega),
            extract_insert_d _ 50 9 30 2 _ (by omega) (by omega), extract_insert_d _ 41 9 30 2 _ (by omega) (by omega),
            extract_insert_d _ 32 9 30 2 _ (by omega) (by omega), extract_insert_d _ 15 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 11 4 30 2 _ (by omega) (by omega), extract_insert_d _ 8 3 30 2 _ (by omega) (by omega),
            extract_insert_d _ 0 8 30 2 _ (by omega) (by omega), extract_insert_d _ 16 10 30 2 _ (by omega) (by omega)]; decide
      have h26 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(26, 6)] = 0x35 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 26 6 _ (by omega) (by omega), extract_insert_d _ 59 2 26 6 _ (by omega) (by omega),
            extract_insert_d _ 50 9 26 6 _ (by omega) (by omega), extract_insert_d _ 41 9 26 6 _ (by omega) (by omega),
            extract_insert_d _ 32 9 26 6 _ (by omega) (by omega), extract_insert_d _ 15 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 11 4 26 6 _ (by omega) (by omega), extract_insert_d _ 8 3 26 6 _ (by omega) (by omega),
            extract_insert_d _ 0 8 26 6 _ (by omega) (by omega), extract_insert_d _ 16 10 26 6 _ (by omega) (by omega)]; decide
      simp [h31, h30, h26]
  | vop3p op vdst negHi opSel opSelHi clamp src0 src1 src2 neg =>
      refine encodeBytes64_sound (.vop3p op vdst negHi opSel opSelHi clamp src0 src1 src2 neg) _ rfl rfl ?_ hdec
      have h31 : extractBitRanges (encodeWord (.vop3p op vdst negHi opSel opSelHi clamp src0 src1 src2 neg)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 31 1 _ (by omega) (by omega), extract_insert_d _ 50 9 31 1 _ (by omega) (by omega),
            extract_insert_d _ 41 9 31 1 _ (by omega) (by omega), extract_insert_d _ 32 9 31 1 _ (by omega) (by omega),
            extract_insert_d _ 15 1 31 1 _ (by omega) (by omega),
            extract_insert_d_gen _ [(59, 2), (14, 1)] [(31, 1)] _ (by decide) (by decide),
            extract_insert_d _ 11 3 31 1 _ (by omega) (by omega), extract_insert_d _ 8 3 31 1 _ (by omega) (by omega),
            extract_insert_d _ 0 8 31 1 _ (by omega) (by omega), extract_insert_d _ 16 7 31 1 _ (by omega) (by omega)]; decide
      have h30 : extractBitRanges (encodeWord (.vop3p op vdst negHi opSel opSelHi clamp src0 src1 src2 neg)) [(30, 2)] = 3 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 30 2 _ (by omega) (by omega), extract_insert_d _ 50 9 30 2 _ (by omega) (by omega),
            extract_insert_d _ 41 9 30 2 _ (by omega) (by omega), extract_insert_d _ 32 9 30 2 _ (by omega) (by omega),
            extract_insert_d _ 15 1 30 2 _ (by omega) (by omega),
            extract_insert_d_gen _ [(59, 2), (14, 1)] [(30, 2)] _ (by decide) (by decide),
            extract_insert_d _ 11 3 30 2 _ (by omega) (by omega), extract_insert_d _ 8 3 30 2 _ (by omega) (by omega),
            extract_insert_d _ 0 8 30 2 _ (by omega) (by omega), extract_insert_d _ 16 7 30 2 _ (by omega) (by omega)]; decide
      have h24 : extractBitRanges (encodeWord (.vop3p op vdst negHi opSel opSelHi clamp src0 src1 src2 neg)) [(24, 8)] = 0xCC := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 24 8 _ (by omega) (by omega), extract_insert_d _ 50 9 24 8 _ (by omega) (by omega),
            extract_insert_d _ 41 9 24 8 _ (by omega) (by omega), extract_insert_d _ 32 9 24 8 _ (by omega) (by omega),
            extract_insert_d _ 15 1 24 8 _ (by omega) (by omega),
            extract_insert_d_gen _ [(59, 2), (14, 1)] [(24, 8)] _ (by decide) (by decide),
            extract_insert_d _ 11 3 24 8 _ (by omega) (by omega), extract_insert_d _ 8 3 24 8 _ (by omega) (by omega),
            extract_insert_d _ 0 8 24 8 _ (by omega) (by omega), extract_insert_d _ 16 7 24 8 _ (by omega) (by omega)]; decide
      simp [h31, h30, h24]
  | ds op gds offset0 offset1 addr_ data0 data1 vdst =>
      refine encodeBytes64_sound (.ds op gds offset0 offset1 addr_ data0 data1 vdst) _ rfl rfl ?_ hdec
      have h31 : extractBitRanges (encodeWord (.ds op gds offset0 offset1 addr_ data0 data1 vdst)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 31 1 _ (by omega) (by omega), extract_insert_d _ 48 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 40 8 31 1 _ (by omega) (by omega), extract_insert_d _ 32 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 8 8 31 1 _ (by omega) (by omega), extract_insert_d _ 0 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 17 1 31 1 _ (by omega) (by omega), extract_insert_d _ 18 8 31 1 _ (by omega) (by omega)]; decide
      have h30 : extractBitRanges (encodeWord (.ds op gds offset0 offset1 addr_ data0 data1 vdst)) [(30, 2)] = 3 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 30 2 _ (by omega) (by omega), extract_insert_d _ 48 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 40 8 30 2 _ (by omega) (by omega), extract_insert_d _ 32 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 8 8 30 2 _ (by omega) (by omega), extract_insert_d _ 0 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 17 1 30 2 _ (by omega) (by omega), extract_insert_d _ 18 8 30 2 _ (by omega) (by omega)]; decide
      have h26 : extractBitRanges (encodeWord (.ds op gds offset0 offset1 addr_ data0 data1 vdst)) [(26, 6)] = 0x36 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 26 6 _ (by omega) (by omega), extract_insert_d _ 48 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 40 8 26 6 _ (by omega) (by omega), extract_insert_d _ 32 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 8 8 26 6 _ (by omega) (by omega), extract_insert_d _ 0 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 17 1 26 6 _ (by omega) (by omega), extract_insert_d _ 18 8 26 6 _ (by omega) (by omega)]; decide
      simp [h31, h30, h26]
  | flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst =>
      refine encodeBytes64_sound (.flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst) _ rfl rfl ?_ hdec
      have h31 : extractBitRanges (encodeWord (.flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 31 1 _ (by omega) (by omega), extract_insert_d _ 55 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 48 7 31 1 _ (by omega) (by omega), extract_insert_d _ 40 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 31 1 _ (by omega) (by omega), extract_insert_d _ 15 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 14 1 31 1 _ (by omega) (by omega), extract_insert_d _ 13 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 0 13 31 1 _ (by omega) (by omega), extract_insert_d _ 16 2 31 1 _ (by omega) (by omega),
            extract_insert_d _ 18 7 31 1 _ (by omega) (by omega)]; decide
      have h30 : extractBitRanges (encodeWord (.flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst)) [(30, 2)] = 3 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 30 2 _ (by omega) (by omega), extract_insert_d _ 55 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 48 7 30 2 _ (by omega) (by omega), extract_insert_d _ 40 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 32 8 30 2 _ (by omega) (by omega), extract_insert_d _ 15 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 14 1 30 2 _ (by omega) (by omega), extract_insert_d _ 13 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 0 13 30 2 _ (by omega) (by omega), extract_insert_d _ 16 2 30 2 _ (by omega) (by omega),
            extract_insert_d _ 18 7 30 2 _ (by omega) (by omega)]; decide
      have h26 : extractBitRanges (encodeWord (.flatGlobal op seg offset dlc glc slc addr_ data saddr sve vdst)) [(26, 6)] = 0x37 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 26 6 _ (by omega) (by omega), extract_insert_d _ 55 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 48 7 26 6 _ (by omega) (by omega), extract_insert_d _ 40 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 32 8 26 6 _ (by omega) (by omega), extract_insert_d _ 15 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 14 1 26 6 _ (by omega) (by omega), extract_insert_d _ 13 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 0 13 26 6 _ (by omega) (by omega), extract_insert_d _ 16 2 26 6 _ (by omega) (by omega),
            extract_insert_d _ 18 7 26 6 _ (by omega) (by omega)]; decide
      simp [h31, h30, h26]

end Rdna3DecodedWord

/-! ## 5. RDNA3 (`gfx1100`) `Cdna3Instr` Lowering & Encode-Decode Soundness -/

/-- Official RDNA3 (`gfx1100`) `ENC_VOP3P` opcode table for tensor-core WMMA instructions. -/
def rdna3WmmaOpcode? : String → Option Nat
  | "v_wmma_f32_16x16x16_f16" => some 64
  | "v_wmma_f32_16x16x16_bf16" => some 65
  | "v_wmma_f16_16x16x16_f16" => some 66
  | "v_wmma_bf16_16x16x16_bf16" => some 67
  | "v_wmma_i32_16x16x16_iu8" => some 68
  | "v_wmma_i32_16x16x16_iu4" => some 69
  | _ => none

theorem rdna3WmmaOpcode_lt {m : String} {op : Nat} (h : rdna3WmmaOpcode? m = some op) :
    op < 128 := by
  unfold rdna3WmmaOpcode? at h
  split at h <;> cases h <;> omega

/-- Canonical 512-space operand well-formedness (`SGPR < 106` or `VGPR/AGPR < 256`). -/
def GRegSpan512Ok (r : GRegSpan) : Prop :=
  (r.kind = .sgpr ∧ r.base < 106) ∨ (r.kind ≠ .sgpr ∧ r.base < 256)

/-- Canonical VALU source well-formedness (`SGPR < 106`, `imm ≤ 64`, or `VGPR/AGPR < 256`). -/
def GValuSrcOk : GValuSrc → Prop
  | .reg r => GRegSpan512Ok r
  | .imm k => k ≤ 64

/-- Second operand of `VOP2`: the 8-bit `VSRC1` field holds a VGPR index only (`< 256`). An inline
constant or SGPR cannot be encoded there (the encoder would silently emit `v[base]`/`v0`). -/
def ValuVsrc1Ok : GValuSrc → Prop
  | .reg r => r.kind = .vgpr ∧ r.base < 256
  | .imm _ => False

/-- The only `v_wmma` variant whose semantics `execBvInstr` implements
(`execWmma16x16x16Bf16`: bf16 `A`/`B`, f32 accumulator; `ENC_VOP3P` opcode 65). The other gfx11
WMMA opcodes (f16 inputs, f16/bf16 outputs, iu8/iu4) are rejected by `Cdna3InstrRdna3Ok`. -/
def rdna3WmmaBf16Mnemonic : String := "v_wmma_f32_16x16x16_bf16"

/-- An operand span that the encoder writes into an 8-bit VGPR field and that the semantics reads
from the VGPR file: `kind = .vgpr` and all `n` registers `v[base … base+n-1]` exist. gfx1100 has no
AGPR file and an SGPR span cannot be named by these fields, so any other kind would make the
semantics read a different register file than the hardware. -/
def rdna3VgprSpanOk (r : GRegSpan) (n : Nat) : Bool :=
  r.kind == .vgpr && decide (r.base + n ≤ 256)

/-- A 9-bit VALU source operand that decodes to the register the semantics reads: an SGPR below 106
(codes 106-127 are VCC, TTMP, NULL, M0 and EXEC) or a VGPR (no AGPR file on gfx11). -/
def rdna3SrcSpanOk (r : GRegSpan) : Bool :=
  (r.kind == .sgpr && decide (r.base < 106)) || (r.kind == .vgpr && decide (r.base < 256))

/-- `GValuSrc` version of `rdna3SrcSpanOk`; immediates must be inline integer constants `0 … 64`
(SSRC codes `128 … 192`), the only immediates whose encoding `128 + k` means the value `k`. -/
def rdna3ValuSrcOk : GValuSrc → Bool
  | .reg r => rdna3SrcSpanOk r
  | .imm k => decide (k ≤ 64)

/-- Number of SGPR operands among VALU sources: each one occupies the scalar constant bus. -/
def spanSgprCount (rs : List GRegSpan) : Nat := rs.countP (fun r => r.kind == .sgpr)
def valuSrcSgprCount3 (rs : List GValuSrc) : Nat :=
  rs.countP (fun s => match s with | .reg r => r.kind == .sgpr | .imm _ => false)

private theorem encodeSrc512Spec_lt512 {r : GRegSpan} (h : GRegSpan512Ok r) :
    encodeSrc512Spec r < 512 := by
  unfold encodeSrc512Spec
  rcases h with ⟨hk, hb⟩ | ⟨hk, hb⟩
  · simp [hk]; omega
  · cases hkind : r.kind with
    | sgpr => exact absurd hkind hk
    | vgpr => simp; omega
    | agpr => simp; omega

private theorem encodeValuSrcSpec_lt512 {s : GValuSrc} (h : GValuSrcOk s) :
    encodeValuSrcSpec s < 512 := by
  cases s with
  | reg r => exact encodeSrc512Spec_lt512 h
  | imm k => simp [encodeValuSrcSpec]; have : k ≤ 64 := h; omega

private theorem valuVsrc1_lt256 {s : GValuSrc} (h : ValuVsrc1Ok s) :
    (match s with | .reg r => r.base | .imm _ => 0) < 256 := by
  cases s with
  | reg r => exact h.2
  | imm _ => exact h.elim

private theorem rdna3WaitcntSimm16_lt65536 (vm lgkm : Nat) :
    encodeWaitcntSimm16Rdna3 vm lgkm 7 < 65536 := by
  unfold encodeWaitcntSimm16Rdna3
  have hexp : (if 7 ≥ 7 then 7 else 7) < 2 ^ 16 := by decide
  have hlg : (if lgkm ≥ 63 then 63 else lgkm) <<< 4 < 2 ^ 16 := by
    by_cases h : lgkm ≥ 63 <;> simp [h, Nat.shiftLeft_eq] <;> omega
  have hvm : (if vm ≥ 63 then 63 else vm) <<< 10 < 2 ^ 16 := by
    by_cases h : vm ≥ 63 <;> simp [h, Nat.shiftLeft_eq] <;> omega
  exact Nat.or_lt_two_pow (Nat.or_lt_two_pow hexp hlg) hvm

private theorem rdna3WaitcntVscnt_lt65536 (vsc : Nat) :
    encodeWaitcntVscntRdna3 vsc < 65536 := by
  unfold encodeWaitcntVscntRdna3
  split <;> omega

private theorem branchSimm16_lt65536 {pc target raw : Nat}
    (h : encodeBranchSimm16 pc target = some raw) : raw < 65536 := by
  by_cases hge : target ≥ pc + 4
  · simp only [encodeBranchSimm16, hge, ↓reduceIte] at h
    split at h
    · split at h
      · cases h; omega
      · cases h
    · cases h
  · simp only [encodeBranchSimm16, hge, ↓reduceIte] at h
    split at h
    · rename_i hmod
      split at h
      · cases h
        have hdvd : (pc + 4 - target) % 4 = 0 := by simpa using hmod
        omega
      · cases h
    · cases h

def smemCountToOp : Nat → Nat
  | 1 => 0
  | 2 => 1
  | _ => 2

private theorem smemCountToOp_lt256 (c : Nat) : smemCountToOp c < 256 := by
  rcases c with _ | c1
  · simp [smemCountToOp]
  · rcases c1 with _ | c2
    · simp [smemCountToOp]
    · rcases c2 with _ | _ <;> simp [smemCountToOp]

private theorem and_0x1FFF_lt_8192 (x : Nat) : x &&& 0x1FFF < 8192 := by
  have h := Nat.and_le_right (n := x) (m := 0x1FFF)
  omega

private theorem and_0xFF_lt_256 (x : Nat) : x &&& 0xFF < 256 := by
  have h := Nat.and_le_right (n := x) (m := 0xFF)
  omega

private theorem and_0xFFFF_lt_65536 (x : Nat) : x &&& 0xFFFF < 65536 := by
  have h := Nat.and_le_right (n := x) (m := 0xFFFF)
  omega

/-- Pure specification-faithful lowering from `Cdna3Instr` to RDNA3 (`gfx1100`) word, matching
`OpLeanTool.AmdgpuCoEmitter.encodeCdna3Instr` field-for-field. -/
def lowerCdna3InstrRdna3 (pc : Nat) (targetPc? : Option Nat) :
    Cdna3Instr → Option Rdna3DecodedWord
  | .bufferLoad .. | .bufferLoadLds .. | .bufferStore .. | .vMfma .. => none
  | .globalLoad w vdst vaddr saddr offset =>
      let op := match w with | .b32 => 20 | .b64 => 21 | .b128 => 23
      some (.flatGlobal op 2 (offset &&& 0x1FFF) 0 0 0 vaddr 0 saddr 0 vdst.base)
  | .globalStore w vsrc vaddr saddr offset =>
      let op := match w with | .b32 => 26 | .b64 => 27 | .b128 => 29
      some (.flatGlobal op 2 (offset &&& 0x1FFF) 0 0 0 vaddr vsrc.base saddr 0 0)
  | .sLoad count sdst sbase offset =>
      some (.smem (smemCountToOp count) (sbase >>> 1) sdst 0 0 offset rdna3NullSgpr)
  | .dsRead w vdst addr_ offset =>
      let op := match w with | .b32 => 54 | .b64 => 118 | .b128 => 255
      some (.ds op 0 (offset &&& 0xFF) ((offset >>> 8) &&& 0xFF) addr_ 0 0 vdst.base)
  | .dsWrite w addr_ src offset =>
      let op := match w with | .b32 => 13 | .b64 => 77 | .b128 => 223
      some (.ds op 0 (offset &&& 0xFF) ((offset >>> 8) &&& 0xFF) addr_ src.base 0 0)
  | .dsSwizzle vdst addr_ offset =>
      some (.ds 53 0 (offset &&& 0xFF) ((offset >>> 8) &&& 0xFF) addr_ 0 0 vdst.base)
  | .vWmma m vdst srcA srcB accSrc =>
      -- `NEG_HI = OPSEL = OPSEL_HI = CLMP = NEG = 0`. LLVM differs only in `OPSEL_HI`
      -- (`{[60:59],[14]}`): `llvm-mc -mcpu=gfx1100` (LLVM 18) encodes the VOP3P default
      -- `op_sel_hi:[1,1,1]`, e.g. `v_wmma_f32_16x16x16_bf16 v[16:23], v[0:7], v[8:15], v[16:23]` is
      -- `CC414010 1C421100` there and `CC410010 04421100` here; `llvm-objdump` decodes both to the
      -- same instruction, and LLVM's assembler does not even accept an explicit `op_sel_hi` on it.
      -- `0b000` is the documented value: the RDNA3 ISA guide (VOP3P field table) says
      -- "OPSEL[0] and [1] are unused for WMMA ops, and OPSEL[2] is used only with WMMA ops with
      -- 16-bit output" and, for `OPSEL_HI`, "If either the source operand or destination operand is
      -- 32bits or is a constant, the corresponding OPSEL_HI bit must set to zero"; the only WMMA
      -- accepted by `Cdna3InstrRdna3Ok` is `v_wmma_f32_16x16x16_bf16`, whose `C`/`D` are 32-bit and
      -- whose `A`/`B` are whole 8-VGPR matrices (no packed-half selection), so no `OPSEL_HI` bit
      -- has a defined effect on it. The round-trip proofs fix the field to `0`.
      (rdna3WmmaOpcode? m).map fun op =>
        .vop3p op vdst.base 0 0 0 0
          (encodeSrc512Spec srcA) (encodeSrc512Spec srcB) (encodeSrc512Spec accSrc) 0
  | .vAlu op dst srcs =>
      let s0 := encodeSrc512Spec (srcs[0]?.getD (GRegSpan.v 0))
      let s1 := srcs[1]?.getD (GRegSpan.v 0)
      let s2 := srcs[2]?.getD (GRegSpan.v 0)
      match op with
      | .mov => some (.vop1 1 dst.base s0)
      | .exp => some (.vop1 37 dst.base s0)
      | .frcp => some (.vop1 42 dst.base s0)
      | .add => some (.vop2 37 dst.base s1.base s0)
      | .fadd => some (.vop2 3 dst.base s1.base s0)
      | .fsub => some (.vop2 4 dst.base s1.base s0)
      | .fmul => some (.vop2 8 dst.base s1.base s0)
      | .fmax => some (.vop2 16 dst.base s1.base s0)
      | .xor => some (.vop2 29 dst.base s1.base s0)
      | .and_ => some (.vop2 27 dst.base s1.base s0)
      | .shr => some (.vop2 25 dst.base s1.base s0)
      | .shl => some (.vop2 24 dst.base s1.base s0)
      | .mulLo => some (.vop3 812 dst.base 0 0 0 s0 (encodeSrc512Spec s1) 0 0 0)
      | .fma => some (.vop3 531 dst.base 0 0 0 s0 (encodeSrc512Spec s1) (encodeSrc512Spec s2) 0 0)
      | .perm => some (.vop3 580 dst.base 0 0 0 s0 (encodeSrc512Spec s1) (encodeSrc512Spec s2) 0 0)
      | .lshlAdd => some (.vop3 582 dst.base 0 0 0 s0 (encodeSrc512Spec s1) (encodeSrc512Spec s2) 0 0)
      | .madU24 => some (.vop3 523 dst.base 0 0 0 s0 (encodeSrc512Spec s1) (encodeSrc512Spec s2) 0 0)
  | .vAluOp op dst srcs =>
      let s0 := encodeValuSrcSpec (srcs[0]?.getD (.imm 0))
      let s1 := srcs[1]?.getD (.imm 0)
      let s2 := srcs[2]?.getD (.imm 0)
      let v1 := match s1 with | .reg r => r.base | .imm _ => 0
      match op with
      | .mov => some (.vop1 1 dst.base s0)
      | .exp => some (.vop1 37 dst.base s0)
      | .frcp => some (.vop1 42 dst.base s0)
      | .add => some (.vop2 37 dst.base v1 s0)
      | .fadd => some (.vop2 3 dst.base v1 s0)
      | .fsub => some (.vop2 4 dst.base v1 s0)
      | .fmul => some (.vop2 8 dst.base v1 s0)
      | .fmax => some (.vop2 16 dst.base v1 s0)
      | .xor => some (.vop2 29 dst.base v1 s0)
      | .and_ => some (.vop2 27 dst.base v1 s0)
      | .shr => some (.vop2 25 dst.base v1 s0)
      | .shl => some (.vop2 24 dst.base v1 s0)
      | .mulLo => some (.vop3 812 dst.base 0 0 0 s0 (encodeValuSrcSpec s1) 0 0 0)
      | .fma => some (.vop3 531 dst.base 0 0 0 s0 (encodeValuSrcSpec s1) (encodeValuSrcSpec s2) 0 0)
      | .perm => some (.vop3 580 dst.base 0 0 0 s0 (encodeValuSrcSpec s1) (encodeValuSrcSpec s2) 0 0)
      | .lshlAdd => some (.vop3 582 dst.base 0 0 0 s0 (encodeValuSrcSpec s1) (encodeValuSrcSpec s2) 0 0)
      | .madU24 => some (.vop3 523 dst.base 0 0 0 s0 (encodeValuSrcSpec s1) (encodeValuSrcSpec s2) 0 0)
  | .sMovB32 dst src0 => some (.sop1 0 dst src0)
  | .sMovkI32 dst imm16 => some (.sopk 0 dst (imm16 &&& 0xFFFF))
  | .sAddU32 dst src0 src1 => some (.sop2 0 dst src1 src0)
  | .sAddImm1U32 dst src0 => some (.sop2 0 dst 129 src0)
  | .sAddImmU32 dst src0 imm => some (.sop2 0 dst (128 + imm) src0)
  | .sSubU32 dst src0 src1 => some (.sop2 1 dst src1 src0)
  | .sMulI32 dst src0 src1 => some (.sop2 44 dst src1 src0)
  | .sLshlB32 dst src0 imm => some (.sop2 8 dst (128 + imm) src0)
  | .sCmpLtU32 src0 src1 => some (.sopc 10 src1 src0)
  | .sCmpLgZeroU32 src0 => some (.sopc 7 128 src0)
  | .sCbranchScc1 _ =>
      targetPc?.bind fun tp => (encodeBranchSimm16 pc tp).map fun simm => .sopp 34 simm
  | .sCbranchScc0 _ =>
      targetPc?.bind fun tp => (encodeBranchSimm16 pc tp).map fun simm => .sopp 33 simm
  | .sBranch _ =>
      targetPc?.bind fun tp => (encodeBranchSimm16 pc tp).map fun simm => .sopp 32 simm
  | .sWaitcnt vm lgkm => some (.sopp 9 (encodeWaitcntSimm16Rdna3 vm lgkm 7))
  | .sWaitcntVscnt vsc => some (.sopk 24 rdna3NullSgpr (encodeWaitcntVscntRdna3 vsc))
  | .sBarrier => some (.sopp 61 0)
  | .sEndpgm => some (.sopp 48 0)
  | .sNop => some (.sopp 0 0)
  | .sWaitcntDepctr simm => some (.sopp 8 (simm &&& 0xFFFF))
  | .vNop => some (.vop1 0 0 0)

/-- Hardware field-bounds precondition ensuring `lowerCdna3InstrRdna3` produces a well-formed
non-aliasing RDNA3 instruction word whose meaning is the one `execBvInstr` gives the instruction.
Every operand field must decode on gfx1100 to exactly the register or value the semantics reads:
* scalar register operands (SALU `SSRC`/`SDST`, `s_load` `SDATA`/`SBASE`, global `SADDR`) are
  general SGPRs below 106; codes 106-127 are VCC, TTMP, NULL, M0 and EXEC, whose hardware meaning
  the semantics does not implement (with this bound the gfx11 VCC/M0/EXEC hazards are unreachable);
* SGPR pairs and quads are aligned (`SADDR`/`SBASE` even, `s_load_b64` even, `s_load_b128`
  4-aligned), since the hardware ignores the low address bits of a tuple;
* SALU inline constants are `0 … 64`; the `s_load` immediate offset is below `2^20`, because the
  gfx11 SMEM offset is a *signed* 21-bit value and the semantics adds it unsigned;
* the global immediate offset is a non-negative signed 13-bit value (`< 4096`);
* VGPR fields name VGPR spans (`rdna3VgprSpanOk`), VALU sources are SGPRs below 106, VGPRs or
  inline integers `0 … 64`, the `VOP2` `VSRC1` operand is a VGPR, and a three-source `VOP3` reads at
  most two SGPRs (the gfx11 constant-bus limit);
* `ds_swizzle_b32` uses the bit-mask mode (`offset < 0x8000`), the only mode `dsSwizzleBitMode`
  implements;
* `v_wmma` is the bf16 → f32 variant, the only one `execWmma16x16x16Bf16` implements.
The original `< 256`/`GRegSpan512Ok` conjuncts are kept so the encoder's field-width proofs apply
unchanged. -/
def Cdna3InstrRdna3Ok (pc : Nat) (targetPc? : Option Nat) : Cdna3Instr → Prop
  | .bufferLoad .. | .bufferLoadLds .. | .bufferStore .. | .vMfma .. => False
  | .globalLoad w vdst vaddr saddr offset =>
      vdst.base < 256 ∧ vaddr < 256 ∧ saddr < 106 ∧ offset < 4096 ∧
      saddr % 2 = 0 ∧ rdna3VgprSpanOk vdst w.dwords = true
  | .globalStore w vsrc vaddr saddr offset =>
      vsrc.base < 256 ∧ vaddr < 256 ∧ saddr < 106 ∧ offset < 4096 ∧
      saddr % 2 = 0 ∧ rdna3VgprSpanOk vsrc w.dwords = true
  | .sLoad count sdst sbase offset =>
      sdst < 106 ∧ sbase < 106 ∧ offset < 2 ^ 20 ∧ (count = 1 ∨ count = 2 ∨ count = 4) ∧
      sdst + count ≤ 106 ∧ sdst % count = 0 ∧ sbase % 2 = 0
  | .dsRead w vdst addr_ offset =>
      vdst.base < 256 ∧ addr_ < 256 ∧ offset < 65536 ∧ rdna3VgprSpanOk vdst w.dwords = true
  | .dsWrite w addr_ src offset =>
      addr_ < 256 ∧ src.base < 256 ∧ offset < 65536 ∧ rdna3VgprSpanOk src w.dwords = true
  | .dsSwizzle vdst addr_ offset =>
      vdst.base < 256 ∧ addr_ < 256 ∧ offset < 32768 ∧ rdna3VgprSpanOk vdst 1 = true
  | .vWmma m vdst srcA srcB accSrc =>
      m = rdna3WmmaBf16Mnemonic ∧ vdst.base < 256 ∧
      GRegSpan512Ok srcA ∧ GRegSpan512Ok srcB ∧ GRegSpan512Ok accSrc ∧
      rdna3VgprSpanOk vdst 8 = true ∧ rdna3VgprSpanOk srcA 8 = true ∧
      rdna3VgprSpanOk srcB 8 = true ∧ rdna3VgprSpanOk accSrc 8 = true
  | .vAlu op dst srcs =>
      dst.base < 256 ∧
      GRegSpan512Ok (srcs[0]?.getD (GRegSpan.v 0)) ∧
      (match op with
       | .mov | .exp | .frcp => True
       | .add | .xor | .and_ | .shr | .shl
       | .fadd | .fsub | .fmul | .fmax =>
           (srcs[1]?.getD (GRegSpan.v 0)).kind = .vgpr ∧ (srcs[1]?.getD (GRegSpan.v 0)).base < 256
       | .mulLo => GRegSpan512Ok (srcs[1]?.getD (GRegSpan.v 0))
       | .fma | .perm | .lshlAdd | .madU24 =>
           GRegSpan512Ok (srcs[1]?.getD (GRegSpan.v 0)) ∧
           GRegSpan512Ok (srcs[2]?.getD (GRegSpan.v 0))) ∧
      rdna3VgprSpanOk dst 1 = true ∧ rdna3SrcSpanOk (srcs[0]?.getD (GRegSpan.v 0)) = true ∧
      (match op with
       | .mov | .exp | .frcp | .add | .xor | .and_ | .shr | .shl
       | .fadd | .fsub | .fmul | .fmax => True
       | .mulLo => rdna3SrcSpanOk (srcs[1]?.getD (GRegSpan.v 0)) = true
       | .fma | .perm | .lshlAdd | .madU24 =>
           rdna3SrcSpanOk (srcs[1]?.getD (GRegSpan.v 0)) = true ∧
           rdna3SrcSpanOk (srcs[2]?.getD (GRegSpan.v 0)) = true ∧
           spanSgprCount [srcs[0]?.getD (GRegSpan.v 0), srcs[1]?.getD (GRegSpan.v 0),
             srcs[2]?.getD (GRegSpan.v 0)] ≤ 2)
  | .vAluOp op dst srcs =>
      dst.base < 256 ∧
      GValuSrcOk (srcs[0]?.getD (.imm 0)) ∧
      (match op with
       | .mov | .exp | .frcp => True
       | .add | .xor | .and_ | .shr | .shl
       | .fadd | .fsub | .fmul | .fmax => ValuVsrc1Ok (srcs[1]?.getD (.imm 0))
       | .mulLo => GValuSrcOk (srcs[1]?.getD (.imm 0))
       | .fma | .perm | .lshlAdd | .madU24 =>
           GValuSrcOk (srcs[1]?.getD (.imm 0)) ∧
           GValuSrcOk (srcs[2]?.getD (.imm 0))) ∧
      rdna3VgprSpanOk dst 1 = true ∧ rdna3ValuSrcOk (srcs[0]?.getD (.imm 0)) = true ∧
      (match op with
       | .mov | .exp | .frcp | .add | .xor | .and_ | .shr | .shl
       | .fadd | .fsub | .fmul | .fmax => True
       | .mulLo => rdna3ValuSrcOk (srcs[1]?.getD (.imm 0)) = true
       | .fma | .perm | .lshlAdd | .madU24 =>
           rdna3ValuSrcOk (srcs[1]?.getD (.imm 0)) = true ∧
           rdna3ValuSrcOk (srcs[2]?.getD (.imm 0)) = true ∧
           valuSrcSgprCount3 [srcs[0]?.getD (.imm 0), srcs[1]?.getD (.imm 0),
             srcs[2]?.getD (.imm 0)] ≤ 2)
  | .sMovB32 dst src0 => dst < 106 ∧ src0 < 106
  | .sMovkI32 dst _ => dst < 106
  | .sAddU32 dst src0 src1 | .sSubU32 dst src0 src1 | .sMulI32 dst src0 src1 =>
      dst < 106 ∧ src0 < 106 ∧ src1 < 106
  | .sAddImm1U32 dst src0 => dst < 106 ∧ src0 < 106
  | .sAddImmU32 dst src0 imm | .sLshlB32 dst src0 imm => dst < 106 ∧ src0 < 106 ∧ imm ≤ 64
  | .sCmpLtU32 src0 src1 => src0 < 106 ∧ src1 < 106
  | .sCmpLgZeroU32 src0 => src0 < 106
  | .sCbranchScc1 _ | .sCbranchScc0 _ | .sBranch _ =>
      ∃ tp raw, targetPc? = some tp ∧ encodeBranchSimm16 pc tp = some raw
  | .sWaitcnt _ _ | .sWaitcntVscnt _ | .sBarrier | .sEndpgm | .sNop | .vNop => True
  | .sWaitcntDepctr simm => simm < 65536

theorem lowerCdna3InstrRdna3_wf (pc : Nat) (targetPc? : Option Nat) (ins : Cdna3Instr)
    (hok : Cdna3InstrRdna3Ok pc targetPc? ins) {w : Rdna3DecodedWord}
    (hl : lowerCdna3InstrRdna3 pc targetPc? ins = some w) : w.WellFormed := by
  cases ins with
  | bufferLoad _ _ _ _ _ => exact False.elim hok
  | bufferLoadLds _ _ _ _ _ => exact False.elim hok
  | bufferStore _ _ _ _ _ => exact False.elim hok
  | vMfma _ _ _ _ _ => exact False.elim hok
  | globalLoad width vdst vaddr saddr offset =>
      obtain ⟨h1, h2, h3, _⟩ := hok
      unfold lowerCdna3InstrRdna3 at hl
      injection hl with hw; subst hw
      have ho := and_0x1FFF_lt_8192 offset
      cases width <;> simp [Rdna3DecodedWord.WellFormed] <;> omega
  | globalStore width vsrc vaddr saddr offset =>
      obtain ⟨h1, h2, h3, _⟩ := hok
      unfold lowerCdna3InstrRdna3 at hl
      injection hl with hw; subst hw
      have ho := and_0x1FFF_lt_8192 offset
      cases width <;> simp [Rdna3DecodedWord.WellFormed] <;> omega
  | sLoad count sdst sbase offset =>
      obtain ⟨h1, h2, h3, _⟩ := hok
      simp only [lowerCdna3InstrRdna3] at hl
      injection hl with hw; subst hw
      have hnull : rdna3NullSgpr < 128 := by decide
      have hop := smemCountToOp_lt256 count
      simp [Rdna3DecodedWord.WellFormed]; omega
  | dsRead width vdst addr_ offset =>
      obtain ⟨h1, h2, h3, _⟩ := hok
      unfold lowerCdna3InstrRdna3 at hl
      injection hl with hw; subst hw
      have ho0 := and_0xFF_lt_256 offset
      have ho1 := and_0xFF_lt_256 (offset >>> 8)
      cases width <;> simp [Rdna3DecodedWord.WellFormed] <;> omega
  | dsWrite width addr_ src offset =>
      obtain ⟨h1, h2, h3, _⟩ := hok
      unfold lowerCdna3InstrRdna3 at hl
      injection hl with hw; subst hw
      have ho0 := and_0xFF_lt_256 offset
      have ho1 := and_0xFF_lt_256 (offset >>> 8)
      cases width <;> simp [Rdna3DecodedWord.WellFormed] <;> omega
  | dsSwizzle vdst addr_ offset =>
      obtain ⟨h1, h2, h3, _⟩ := hok
      unfold lowerCdna3InstrRdna3 at hl
      injection hl with hw; subst hw
      have ho0 := and_0xFF_lt_256 offset
      have ho1 := and_0xFF_lt_256 (offset >>> 8)
      simp [Rdna3DecodedWord.WellFormed] <;> omega
  | vWmma m vdst srcA srcB accSrc =>
      obtain ⟨_, h1, hA, hB, hC, _⟩ := hok
      simp only [lowerCdna3InstrRdna3] at hl
      cases hm : rdna3WmmaOpcode? m with
      | none => rw [hm] at hl; simp at hl
      | some op =>
          rw [hm] at hl; simp only [Option.map_some] at hl
          injection hl with hw; subst hw
          have hop := rdna3WmmaOpcode_lt hm
          have hsA := encodeSrc512Spec_lt512 hA
          have hsB := encodeSrc512Spec_lt512 hB
          have hsC := encodeSrc512Spec_lt512 hC
          simp [Rdna3DecodedWord.WellFormed]; omega
  | vAlu op dst srcs =>
      obtain ⟨hd, hs0, hrest, _⟩ := hok
      have h0 := encodeSrc512Spec_lt512 hs0
      unfold lowerCdna3InstrRdna3 at hl
      cases op with
      | mov | exp | frcp =>
          injection hl with hw; subst hw
          simp [Rdna3DecodedWord.WellFormed]; omega
      | add | xor | and_ | shr | shl | fadd | fsub | fmul | fmax =>
          have h1 : (srcs[1]?.getD (GRegSpan.v 0)).base < 256 := hrest.2
          injection hl with hw; subst hw
          simp [Rdna3DecodedWord.WellFormed]; omega
      | mulLo =>
          have h1 := encodeSrc512Spec_lt512 hrest
          injection hl with hw; subst hw
          simp [Rdna3DecodedWord.WellFormed]; omega
      | fma | perm | lshlAdd | madU24 =>
          have h1 := encodeSrc512Spec_lt512 hrest.1
          have h2 := encodeSrc512Spec_lt512 hrest.2
          injection hl with hw; subst hw
          simp [Rdna3DecodedWord.WellFormed]; omega
  | vAluOp op dst srcs =>
      obtain ⟨hd, hs0, hrest, _⟩ := hok
      have h0 := encodeValuSrcSpec_lt512 hs0
      unfold lowerCdna3InstrRdna3 at hl
      cases op with
      | mov | exp | frcp =>
          injection hl with hw; subst hw
          simp [Rdna3DecodedWord.WellFormed]; omega
      | add | xor | and_ | shr | shl | fadd | fsub | fmul | fmax =>
          have h1 := valuVsrc1_lt256 hrest
          injection hl with hw; subst hw
          simp [Rdna3DecodedWord.WellFormed]; omega
      | mulLo =>
          have h1 := encodeValuSrcSpec_lt512 hrest
          injection hl with hw; subst hw
          simp [Rdna3DecodedWord.WellFormed]; omega
      | fma | perm | lshlAdd | madU24 =>
          have h1 := encodeValuSrcSpec_lt512 hrest.1
          have h2 := encodeValuSrcSpec_lt512 hrest.2
          injection hl with hw; subst hw
          simp [Rdna3DecodedWord.WellFormed]; omega
  | sMovB32 dst src0 =>
      obtain ⟨h1, h2⟩ := hok
      unfold lowerCdna3InstrRdna3 at hl; injection hl with hw; subst hw
      simp [Rdna3DecodedWord.WellFormed]; omega
  | sMovkI32 dst imm16 =>
      have hdst : dst < 106 := hok
      unfold lowerCdna3InstrRdna3 at hl; injection hl with hw; subst hw
      have hi := and_0xFFFF_lt_65536 imm16
      simp [Rdna3DecodedWord.WellFormed]; omega
  | sAddU32 dst src0 src1 | sSubU32 dst src0 src1 | sMulI32 dst src0 src1 =>
      obtain ⟨h1, h2, h3⟩ := hok
      unfold lowerCdna3InstrRdna3 at hl; injection hl with hw; subst hw
      simp [Rdna3DecodedWord.WellFormed]; omega
  | sAddImm1U32 dst src0 =>
      obtain ⟨h1, h2⟩ := hok
      unfold lowerCdna3InstrRdna3 at hl; injection hl with hw; subst hw
      simp [Rdna3DecodedWord.WellFormed]; omega
  | sAddImmU32 dst src0 imm | sLshlB32 dst src0 imm =>
      obtain ⟨h1, h2, h3⟩ := hok
      unfold lowerCdna3InstrRdna3 at hl; injection hl with hw; subst hw
      simp [Rdna3DecodedWord.WellFormed]; omega
  | sCmpLtU32 src0 src1 =>
      obtain ⟨h1, h2⟩ := hok
      unfold lowerCdna3InstrRdna3 at hl; injection hl with hw; subst hw
      simp [Rdna3DecodedWord.WellFormed]; omega
  | sCmpLgZeroU32 src0 =>
      have hs0 : src0 < 106 := hok
      unfold lowerCdna3InstrRdna3 at hl; injection hl with hw; subst hw
      simp [Rdna3DecodedWord.WellFormed]; omega
  | sCbranchScc1 _ | sCbranchScc0 _ | sBranch _ =>
      obtain ⟨tp, raw, htp, hbr⟩ := hok
      simp only [lowerCdna3InstrRdna3] at hl
      rw [htp] at hl; simp only [Option.bind_some] at hl
      rw [hbr] at hl; simp only [Option.map_some] at hl
      injection hl with hw; subst hw
      have hlt := branchSimm16_lt65536 hbr
      simp [Rdna3DecodedWord.WellFormed]; omega
  | sWaitcnt vm lgkm =>
      unfold lowerCdna3InstrRdna3 at hl; injection hl with hw; subst hw
      have hlt := rdna3WaitcntSimm16_lt65536 vm lgkm
      simp [Rdna3DecodedWord.WellFormed]; omega
  | sWaitcntVscnt vsc =>
      unfold lowerCdna3InstrRdna3 at hl; injection hl with hw; subst hw
      have hlt := rdna3WaitcntVscnt_lt65536 vsc
      have hnull : rdna3NullSgpr < 128 := by decide
      simp [Rdna3DecodedWord.WellFormed]; omega
  | sBarrier | sEndpgm | sNop | vNop =>
      unfold lowerCdna3InstrRdna3 at hl; injection hl with hw; subst hw
      simp [Rdna3DecodedWord.WellFormed]
  | sWaitcntDepctr simm =>
      unfold lowerCdna3InstrRdna3 at hl; injection hl with hw; subst hw
      have hi := and_0xFFFF_lt_65536 simm
      simp [Rdna3DecodedWord.WellFormed]; omega

/-- Instruction-level RDNA3 (`gfx1100`) encode → decode soundness theorem for any well-formed
`Cdna3Instr`: encoding yields `bytes` whose little-endian binary decoding recovers `w` verbatim. -/
theorem rdna3_encode_decode_instr_sound (pc : Nat) (targetPc? : Option Nat) (ins : Cdna3Instr)
    (hok : Cdna3InstrRdna3Ok pc targetPc? ins) {w : Rdna3DecodedWord}
    (hl : lowerCdna3InstrRdna3 pc targetPc? ins = some w) :
    Rdna3DecodedWord.decodeBytes w.encodeBytes = some w :=
  Rdna3DecodedWord.decodeBytes_encodeBytes w (lowerCdna3InstrRdna3_wf pc targetPc? ins hok hl)

/-- Semantic field soundness: RDNA3 `s_waitcnt` lowers, encodes to 4 bytes, decodes back to `.sopp 9 simm`,
and recovers the exact hardware wait counters `(vm, lgkm, 7)`. -/
theorem rdna3_waitcnt_roundtrip (pc : Nat) (vm lgkm : Nat) (hvm : vm < gfx1100.waitVmMax)
    (hlgkm : lgkm < gfx1100.waitLgkmMax) :
    ∃ simm,
      lowerCdna3InstrRdna3 pc none (.sWaitcnt vm lgkm) = some (.sopp 9 simm) ∧
      Rdna3DecodedWord.decodeBytes (Rdna3DecodedWord.sopp 9 simm).encodeBytes = some (.sopp 9 simm) ∧
      decodeWaitcntSimm16Rdna3 simm = (vm, lgkm, 7) := by
  refine ⟨encodeWaitcntSimm16Rdna3 vm lgkm 7, rfl, ?_, decodeWaitcntSimm16Rdna3_encode vm lgkm 7 hvm hlgkm (by omega)⟩
  exact rdna3_encode_decode_instr_sound pc none (.sWaitcnt vm lgkm) trivial rfl

/-- Semantic field soundness: RDNA3 `s_waitcnt_vscnt` recovers `vscnt` from its encoded bytes. -/
theorem rdna3_waitcnt_vscnt_roundtrip (pc vsc : Nat) (hv : vsc < 64) :
    ∃ simm,
      lowerCdna3InstrRdna3 pc none (.sWaitcntVscnt vsc) = some (.sopk 24 rdna3NullSgpr simm) ∧
      Rdna3DecodedWord.decodeBytes (Rdna3DecodedWord.sopk 24 rdna3NullSgpr simm).encodeBytes =
        some (.sopk 24 rdna3NullSgpr simm) ∧
      decodeWaitcntVscntRdna3 simm = vsc := by
  refine ⟨encodeWaitcntVscntRdna3 vsc, rfl, ?_, decodeWaitcntVscntRdna3_encode vsc hv⟩
  exact rdna3_encode_decode_instr_sound pc none (.sWaitcntVscnt vsc) trivial rfl

/-- `s_waitcnt_depctr 0x0fff` lowers to `SOPP` opcode 8 with `SIMM16 = 0x0fff` (the word `0xBF880FFF`
that `llvm-mc -mcpu=gfx1100` produces), and the word round-trips through the byte decoder. -/
theorem rdna3_depctr_roundtrip (pc : Nat) :
    lowerCdna3InstrRdna3 pc none (.sWaitcntDepctr 0x0fff) = some (.sopp 8 0x0fff) ∧
    Rdna3DecodedWord.decodeBytes (Rdna3DecodedWord.sopp 8 0x0fff).encodeBytes = some (.sopp 8 0x0fff) ∧
    (Rdna3DecodedWord.sopp 8 0x0fff).encodeBytes = ByteArray.mk #[0xFF, 0x0F, 0x88, 0xBF] := by
  refine ⟨rfl, rdna3_encode_decode_instr_sound pc none (.sWaitcntDepctr 0x0fff) (show (0x0fff : Nat) < 65536 by decide) rfl, ?_⟩
  decide

/-- `v_nop` lowers to `VOP1` opcode 0 (the word `0x7E000000`) and round-trips. -/
theorem rdna3_vnop_roundtrip (pc : Nat) :
    lowerCdna3InstrRdna3 pc none .vNop = some (.vop1 0 0 0) ∧
    Rdna3DecodedWord.decodeBytes (Rdna3DecodedWord.vop1 0 0 0).encodeBytes = some (.vop1 0 0 0) ∧
    (Rdna3DecodedWord.vop1 0 0 0).encodeBytes = ByteArray.mk #[0x00, 0x00, 0x00, 0x7E] := by
  refine ⟨rfl, rdna3_encode_decode_instr_sound pc none .vNop trivial rfl, ?_⟩
  decide

/-- Semantic field soundness: RDNA3 `s_cbranch_scc1` / `s_branch` recovers the exact byte target `tp`. -/
theorem rdna3_branch_roundtrip (pc tp raw : Nat)
    (henc : encodeBranchSimm16 pc tp = some raw) :
    lowerCdna3InstrRdna3 pc (some tp) (.sCbranchScc1 0) = some (.sopp 34 raw) ∧
    Rdna3DecodedWord.decodeBytes (Rdna3DecodedWord.sopp 34 raw).encodeBytes = some (.sopp 34 raw) ∧
    decodeBranchTarget pc raw = tp := by
  have hl : lowerCdna3InstrRdna3 pc (some tp) (.sCbranchScc1 0) = some (.sopp 34 raw) := by
    simp [lowerCdna3InstrRdna3, henc]
  have hdec := rdna3_encode_decode_instr_sound pc (some tp) (.sCbranchScc1 0)
    ⟨tp, raw, rfl, henc⟩ hl
  have htgt : decodeBranchTarget pc raw = tp := by
    by_cases hge : pc + 4 ≤ tp
    · exact decodeBranchTarget_encode_fwd pc tp raw hge henc
    · exact decodeBranchTarget_encode_bwd pc tp raw (by omega) henc
  exact ⟨hl, hdec, htgt⟩

/-! ## 6. CDNA3 (`gfx942`) All-13 Instruction Formats Codec & Universal Round-Trip -/

/-- Structured decoded CDNA3 (`gfx942`) instruction word across all 13 formats used in OpLean. -/
inductive Cdna3DecodedWord where
  | sop1 (op sdst ssrc0 : Nat)
  | sop2 (op sdst ssrc1 ssrc0 : Nat)
  | sopk (op sdst simm16 : Nat)
  | sopc (op ssrc1 ssrc0 : Nat)
  | sopp (op simm16 : Nat)
  | smem (op sbase sdata soffsetEn nv glc imm offset soffset : Nat)
  | vop1 (op vdst src0 : Nat)
  | vop2 (op vdst vsrc1 src0 : Nat)
  | vop3 (op vdst abs opSel clamp src0 src1 src2 omod neg : Nat)
  | vop3pMfma (op vdst cbsz abid accCd src0 src1 src2 acc blgp : Nat)
  | ds (op gds acc offset0 offset1 addr_ data0 data1 vdst : Nat)
  | mubuf (op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset : Nat)
  | flatGlbl (op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst : Nat)
  deriving Repr, DecidableEq, Inhabited

namespace Cdna3DecodedWord

def byteSize : Cdna3DecodedWord → Nat
  | .sop1 .. | .sop2 .. | .sopk .. | .sopc .. | .sopp .. | .vop1 .. | .vop2 .. => 4
  | .smem .. | .vop3 .. | .vop3pMfma .. | .ds .. | .mubuf .. | .flatGlbl .. => 8

/-- Hardware field-width and non-aliasing prefix invariants across all 13 CDNA3 encoding formats. -/
def WellFormed : Cdna3DecodedWord → Prop
  | .sop1 op sdst ssrc0 => op < 256 ∧ sdst < 128 ∧ ssrc0 < 256
  | .sop2 op sdst ssrc1 ssrc0 => op < 96 ∧ sdst < 128 ∧ ssrc1 < 256 ∧ ssrc0 < 256
  | .sopk op sdst simm16 => op < 29 ∧ sdst < 128 ∧ simm16 < 65536
  | .sopc op ssrc1 ssrc0 => op < 128 ∧ ssrc1 < 256 ∧ ssrc0 < 256
  | .sopp op simm16 => op < 128 ∧ simm16 < 65536
  | .smem op sbase sdata soffsetEn nv glc imm offset soffset =>
      op < 256 ∧ sbase < 64 ∧ sdata < 128 ∧ soffsetEn < 2 ∧ nv < 2 ∧ glc < 2 ∧ imm < 2 ∧
      offset < 2 ^ 21 ∧ soffset < 128
  | .vop1 op vdst src0 => op < 256 ∧ vdst < 256 ∧ src0 < 512
  | .vop2 op vdst vsrc1 src0 => op < 63 ∧ vdst < 256 ∧ vsrc1 < 256 ∧ src0 < 512
  | .vop3 op vdst abs opSel clamp src0 src1 src2 omod neg =>
      op < 896 ∧ vdst < 256 ∧ abs < 8 ∧ opSel < 16 ∧ clamp < 2 ∧
      src0 < 512 ∧ src1 < 512 ∧ src2 < 512 ∧ omod < 4 ∧ neg < 8
  | .vop3pMfma op vdst cbsz abid accCd src0 src1 src2 acc blgp =>
      op < 128 ∧ vdst < 256 ∧ cbsz < 8 ∧ abid < 16 ∧ accCd < 2 ∧
      src0 < 512 ∧ src1 < 512 ∧ src2 < 512 ∧ acc < 4 ∧ blgp < 8
  | .ds op gds acc offset0 offset1 addr_ data0 data1 vdst =>
      op < 256 ∧ gds < 2 ∧ acc < 2 ∧ offset0 < 256 ∧ offset1 < 256 ∧
      addr_ < 256 ∧ data0 < 256 ∧ data1 < 256 ∧ vdst < 256
  | .mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset =>
      op < 128 ∧ offset < 4096 ∧ offen < 2 ∧ idxen < 2 ∧ sc0 < 2 ∧ sc1 < 2 ∧
      lds < 2 ∧ nt < 2 ∧ vaddr < 256 ∧ vdata < 256 ∧ srsrc < 32 ∧ acc < 2 ∧ soffset < 256
  | .flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst =>
      op < 128 ∧ seg = 2 ∧ offset < 8192 ∧ sve < 2 ∧ sc0 < 2 ∧ sc1 < 2 ∧ nt < 2 ∧
      addr_ < 256 ∧ data < 256 ∧ saddr < 128 ∧ acc < 2 ∧ vdst < 256

/-- Pure specification-faithful CDNA3 instruction encoder using exact `specs/amdgpu/cdna3_isa_table.json` bit ranges. -/
def encodeWord : Cdna3DecodedWord → UInt64
  | .sop1 op sdst ssrc0 =>
      let q := (0xBE800000 : UInt64)
      let q := insertBitRanges q [(8, 8)] op
      let q := insertBitRanges q [(16, 7)] sdst
      insertBitRanges q [(0, 8)] ssrc0
  | .sop2 op sdst ssrc1 ssrc0 =>
      let q := (0x80000000 : UInt64)
      let q := insertBitRanges q [(23, 7)] op
      let q := insertBitRanges q [(16, 7)] sdst
      let q := insertBitRanges q [(8, 8)] ssrc1
      insertBitRanges q [(0, 8)] ssrc0
  | .sopk op sdst simm16 =>
      let q := (0xB0000000 : UInt64)
      let q := insertBitRanges q [(23, 5)] op
      let q := insertBitRanges q [(16, 7)] sdst
      insertBitRanges q [(0, 16)] simm16
  | .sopc op ssrc1 ssrc0 =>
      let q := (0xBF000000 : UInt64)
      let q := insertBitRanges q [(16, 7)] op
      let q := insertBitRanges q [(8, 8)] ssrc1
      insertBitRanges q [(0, 8)] ssrc0
  | .sopp op simm16 =>
      let q := (0xBF800000 : UInt64)
      let q := insertBitRanges q [(16, 7)] op
      insertBitRanges q [(0, 16)] simm16
  | .smem op sbase sdata soffsetEn nv glc imm offset soffset =>
      let q := (0xC0000000 : UInt64)
      let q := insertBitRanges q [(18, 8)] op
      let q := insertBitRanges q [(0, 6)] sbase
      let q := insertBitRanges q [(6, 7)] sdata
      let q := insertBitRanges q [(14, 1)] soffsetEn
      let q := insertBitRanges q [(15, 1)] nv
      let q := insertBitRanges q [(16, 1)] glc
      let q := insertBitRanges q [(17, 1)] imm
      let q := insertBitRanges q [(32, 21)] offset
      insertBitRanges q [(57, 7)] soffset
  | .vop1 op vdst src0 =>
      let q := (0x7E000000 : UInt64)
      let q := insertBitRanges q [(9, 8)] op
      let q := insertBitRanges q [(17, 8)] vdst
      insertBitRanges q [(0, 9)] src0
  | .vop2 op vdst vsrc1 src0 =>
      let q := (0x00000000 : UInt64)
      let q := insertBitRanges q [(25, 6)] op
      let q := insertBitRanges q [(17, 8)] vdst
      let q := insertBitRanges q [(9, 8)] vsrc1
      insertBitRanges q [(0, 9)] src0
  | .vop3 op vdst abs opSel clamp src0 src1 src2 omod neg =>
      let q := (0xD0000000 : UInt64)
      let q := insertBitRanges q [(16, 10)] op
      let q := insertBitRanges q [(0, 8)] vdst
      let q := insertBitRanges q [(8, 3)] abs
      let q := insertBitRanges q [(11, 4)] opSel
      let q := insertBitRanges q [(15, 1)] clamp
      let q := insertBitRanges q [(32, 9)] src0
      let q := insertBitRanges q [(41, 9)] src1
      let q := insertBitRanges q [(50, 9)] src2
      let q := insertBitRanges q [(59, 2)] omod
      insertBitRanges q [(61, 3)] neg
  | .vop3pMfma op vdst cbsz abid accCd src0 src1 src2 acc blgp =>
      let q := (0xD3800000 : UInt64)
      let q := insertBitRanges q [(16, 7)] op
      let q := insertBitRanges q [(0, 8)] vdst
      let q := insertBitRanges q [(8, 3)] cbsz
      let q := insertBitRanges q [(11, 4)] abid
      let q := insertBitRanges q [(15, 1)] accCd
      let q := insertBitRanges q [(32, 9)] src0
      let q := insertBitRanges q [(41, 9)] src1
      let q := insertBitRanges q [(50, 9)] src2
      let q := insertBitRanges q [(59, 2)] acc
      insertBitRanges q [(61, 3)] blgp
  | .ds op gds acc offset0 offset1 addr_ data0 data1 vdst =>
      let q := (0xD8000000 : UInt64)
      let q := insertBitRanges q [(17, 8)] op
      let q := insertBitRanges q [(16, 1)] gds
      let q := insertBitRanges q [(25, 1)] acc
      let q := insertBitRanges q [(0, 8)] offset0
      let q := insertBitRanges q [(8, 8)] offset1
      let q := insertBitRanges q [(32, 8)] addr_
      let q := insertBitRanges q [(40, 8)] data0
      let q := insertBitRanges q [(48, 8)] data1
      insertBitRanges q [(56, 8)] vdst
  | .mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset =>
      let q := (0xE0000000 : UInt64)
      let q := insertBitRanges q [(18, 7)] op
      let q := insertBitRanges q [(0, 12)] offset
      let q := insertBitRanges q [(12, 1)] offen
      let q := insertBitRanges q [(13, 1)] idxen
      let q := insertBitRanges q [(14, 1)] sc0
      let q := insertBitRanges q [(15, 1)] sc1
      let q := insertBitRanges q [(16, 1)] lds
      let q := insertBitRanges q [(17, 1)] nt
      let q := insertBitRanges q [(32, 8)] vaddr
      let q := insertBitRanges q [(40, 8)] vdata
      let q := insertBitRanges q [(48, 5)] srsrc
      let q := insertBitRanges q [(55, 1)] acc
      insertBitRanges q [(56, 8)] soffset
  | .flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst =>
      let q := (0xDC000000 : UInt64)
      let q := insertBitRanges q [(18, 7)] op
      let q := insertBitRanges q [(14, 2)] seg
      let q := insertBitRanges q [(0, 13)] offset
      let q := insertBitRanges q [(13, 1)] sve
      let q := insertBitRanges q [(16, 1)] sc0
      let q := insertBitRanges q [(25, 1)] sc1
      let q := insertBitRanges q [(17, 1)] nt
      let q := insertBitRanges q [(32, 8)] addr_
      let q := insertBitRanges q [(40, 8)] data
      let q := insertBitRanges q [(48, 7)] saddr
      let q := insertBitRanges q [(55, 1)] acc
      insertBitRanges q [(56, 8)] vdst

/-- Byte serialization of a CDNA3 instruction (`4` bytes or `8` bytes little-endian). -/
def encodeBytes (w : Cdna3DecodedWord) : ByteArray :=
  let q := w.encodeWord
  match w.byteSize with
  | 4 => encodeU32LE (UInt32.ofNat (q.toNat &&& 0xFFFFFFFF))
  | _ => encodeU64LE q

/-- Prefix-free CDNA3 machine-word decoder matching `specs/amdgpu/cdna3_isa_table.json`. -/
def decodeWord (q : UInt64) : Option Cdna3DecodedWord :=
  if extractBitRanges q [(31, 1)] == 0 then
    if extractBitRanges q [(25, 7)] == 0x3F then
      some (.vop1
        (extractBitRanges q [(9, 8)])
        (extractBitRanges q [(17, 8)])
        (extractBitRanges q [(0, 9)]))
    else
      some (.vop2
        (extractBitRanges q [(25, 6)])
        (extractBitRanges q [(17, 8)])
        (extractBitRanges q [(9, 8)])
        (extractBitRanges q [(0, 9)]))
  else if extractBitRanges q [(30, 2)] == 2 then
    if extractBitRanges q [(23, 9)] == 0x17D then
      some (.sop1
        (extractBitRanges q [(8, 8)])
        (extractBitRanges q [(16, 7)])
        (extractBitRanges q [(0, 8)]))
    else if extractBitRanges q [(23, 9)] == 0x17E then
      some (.sopc
        (extractBitRanges q [(16, 7)])
        (extractBitRanges q [(8, 8)])
        (extractBitRanges q [(0, 8)]))
    else if extractBitRanges q [(23, 9)] == 0x17F then
      some (.sopp
        (extractBitRanges q [(16, 7)])
        (extractBitRanges q [(0, 16)]))
    else if extractBitRanges q [(28, 4)] == 0xB then
      some (.sopk
        (extractBitRanges q [(23, 5)])
        (extractBitRanges q [(16, 7)])
        (extractBitRanges q [(0, 16)]))
    else
      some (.sop2
        (extractBitRanges q [(23, 7)])
        (extractBitRanges q [(16, 7)])
        (extractBitRanges q [(8, 8)])
        (extractBitRanges q [(0, 8)]))
  else if extractBitRanges q [(23, 9)] == 0x1A7 then
    some (.vop3pMfma
      (extractBitRanges q [(16, 7)])
      (extractBitRanges q [(0, 8)])
      (extractBitRanges q [(8, 3)])
      (extractBitRanges q [(11, 4)])
      (extractBitRanges q [(15, 1)])
      (extractBitRanges q [(32, 9)])
      (extractBitRanges q [(41, 9)])
      (extractBitRanges q [(50, 9)])
      (extractBitRanges q [(59, 2)])
      (extractBitRanges q [(61, 3)]))
  else if extractBitRanges q [(26, 6)] == 0x30 then
    some (.smem
      (extractBitRanges q [(18, 8)])
      (extractBitRanges q [(0, 6)])
      (extractBitRanges q [(6, 7)])
      (extractBitRanges q [(14, 1)])
      (extractBitRanges q [(15, 1)])
      (extractBitRanges q [(16, 1)])
      (extractBitRanges q [(17, 1)])
      (extractBitRanges q [(32, 21)])
      (extractBitRanges q [(57, 7)]))
  else if extractBitRanges q [(26, 6)] == 0x34 then
    some (.vop3
      (extractBitRanges q [(16, 10)])
      (extractBitRanges q [(0, 8)])
      (extractBitRanges q [(8, 3)])
      (extractBitRanges q [(11, 4)])
      (extractBitRanges q [(15, 1)])
      (extractBitRanges q [(32, 9)])
      (extractBitRanges q [(41, 9)])
      (extractBitRanges q [(50, 9)])
      (extractBitRanges q [(59, 2)])
      (extractBitRanges q [(61, 3)]))
  else if extractBitRanges q [(26, 6)] == 0x36 then
    some (.ds
      (extractBitRanges q [(17, 8)])
      (extractBitRanges q [(16, 1)])
      (extractBitRanges q [(25, 1)])
      (extractBitRanges q [(0, 8)])
      (extractBitRanges q [(8, 8)])
      (extractBitRanges q [(32, 8)])
      (extractBitRanges q [(40, 8)])
      (extractBitRanges q [(48, 8)])
      (extractBitRanges q [(56, 8)]))
  else if extractBitRanges q [(26, 6)] == 0x37 && extractBitRanges q [(14, 2)] == 2 then
    some (.flatGlbl
      (extractBitRanges q [(18, 7)])
      (extractBitRanges q [(14, 2)])
      (extractBitRanges q [(0, 13)])
      (extractBitRanges q [(13, 1)])
      (extractBitRanges q [(16, 1)])
      (extractBitRanges q [(25, 1)])
      (extractBitRanges q [(17, 1)])
      (extractBitRanges q [(32, 8)])
      (extractBitRanges q [(40, 8)])
      (extractBitRanges q [(48, 7)])
      (extractBitRanges q [(55, 1)])
      (extractBitRanges q [(56, 8)]))
  else if extractBitRanges q [(26, 6)] == 0x38 then
    some (.mubuf
      (extractBitRanges q [(18, 7)])
      (extractBitRanges q [(0, 12)])
      (extractBitRanges q [(12, 1)])
      (extractBitRanges q [(13, 1)])
      (extractBitRanges q [(14, 1)])
      (extractBitRanges q [(15, 1)])
      (extractBitRanges q [(16, 1)])
      (extractBitRanges q [(17, 1)])
      (extractBitRanges q [(32, 8)])
      (extractBitRanges q [(40, 8)])
      (extractBitRanges q [(48, 5)])
      (extractBitRanges q [(55, 1)])
      (extractBitRanges q [(56, 8)]))
  else
    none

/-- Byte-level CDNA3 decoder reading a 32-bit or 64-bit little-endian buffer at offset `0`. -/
def decodeBytes (bs : ByteArray) : Option Cdna3DecodedWord :=
  if bs.size < 4 then none
  else
    let w0 := decodeU32LE bs 0
    let is64 :=
      let q0 : UInt64 := w0.toUInt64
      let e6 := extractBitRanges q0 [(26, 6)]
      extractBitRanges q0 [(31, 1)] == 1 &&
      extractBitRanges q0 [(30, 2)] != 2 &&
      (extractBitRanges q0 [(23, 9)] == 0x1A7 || e6 == 0x30 || e6 == 0x34 ||
       e6 == 0x36 || e6 == 0x37 || e6 == 0x38)
    if is64 then
      if bs.size < 8 then none else decodeWord (decodeU64LE bs 0)
    else
      decodeWord w0.toUInt64

theorem decodeWord_encodeWord (w : Cdna3DecodedWord) (hwf : w.WellFormed) :
    decodeWord w.encodeWord = some w := by
  cases w with
  | sop1 op sdst ssrc0 =>
      obtain ⟨hop, hsdst, hssrc0⟩ := hwf
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.sop1 op sdst ssrc0)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 16 7 31 1 _ (by omega) (by omega),
            extract_insert_d _ 8 8 31 1 _ (by omega) (by omega)]
        decide
      have h30 : extractBitRanges (encodeWord (.sop1 op sdst ssrc0)) [(30, 2)] = 2 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 16 7 30 2 _ (by omega) (by omega),
            extract_insert_d _ 8 8 30 2 _ (by omega) (by omega)]
        decide
      have h23 : extractBitRanges (encodeWord (.sop1 op sdst ssrc0)) [(23, 9)] = 0x17D := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 23 9 _ (by omega) (by omega),
            extract_insert_d _ 16 7 23 9 _ (by omega) (by omega),
            extract_insert_d _ 8 8 23 9 _ (by omega) (by omega)]
        decide
      have f0 : extractBitRanges (encodeWord (.sop1 op sdst ssrc0)) [(8, 8)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 8 8 _ (by omega) (by omega),
            extract_insert_d _ 16 7 8 8 _ (by omega) (by omega),
            extract_insert_s _ 8 8 op (by omega) hop]
      have f1 : extractBitRanges (encodeWord (.sop1 op sdst ssrc0)) [(16, 7)] = sdst := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 16 7 _ (by omega) (by omega),
            extract_insert_s _ 16 7 sdst (by omega) hsdst]
      have f2 : extractBitRanges (encodeWord (.sop1 op sdst ssrc0)) [(0, 8)] = ssrc0 := by
        unfold encodeWord
        rw [extract_insert_s _ 0 8 ssrc0 (by omega) hssrc0]
      unfold encodeWord at h31 h30 h23 f0 f1 f2
      dsimp only at h31 h30 h23 f0 f1 f2 ⊢
      simp [h31, h30, h23, f0, f1, f2]
  | sop2 op sdst ssrc1 ssrc0 =>
      obtain ⟨hop, hsdst, h1, h0⟩ := hwf
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.sop2 op sdst ssrc1 ssrc0)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 8 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 16 7 31 1 _ (by omega) (by omega),
            extract_insert_d _ 23 7 31 1 _ (by omega) (by omega)]
        decide
      have h30 : extractBitRanges (encodeWord (.sop2 op sdst ssrc1 ssrc0)) [(30, 2)] = 2 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 8 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 16 7 30 2 _ (by omega) (by omega),
            extract_insert_d _ 23 7 30 2 _ (by omega) (by omega)]
        decide
      have f0 : extractBitRanges (encodeWord (.sop2 op sdst ssrc1 ssrc0)) [(23, 7)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 23 7 _ (by omega) (by omega),
            extract_insert_d _ 8 8 23 7 _ (by omega) (by omega),
            extract_insert_d _ 16 7 23 7 _ (by omega) (by omega),
            extract_insert_s _ 23 7 op (by omega) (by omega)]
      have f1 : extractBitRanges (encodeWord (.sop2 op sdst ssrc1 ssrc0)) [(16, 7)] = sdst := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 16 7 _ (by omega) (by omega),
            extract_insert_d _ 8 8 16 7 _ (by omega) (by omega),
            extract_insert_s _ 16 7 sdst (by omega) hsdst]
      have f2 : extractBitRanges (encodeWord (.sop2 op sdst ssrc1 ssrc0)) [(8, 8)] = ssrc1 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 8 8 _ (by omega) (by omega),
            extract_insert_s _ 8 8 ssrc1 (by omega) h1]
      have f3 : extractBitRanges (encodeWord (.sop2 op sdst ssrc1 ssrc0)) [(0, 8)] = ssrc0 := by
        unfold encodeWord
        rw [extract_insert_s _ 0 8 ssrc0 (by omega) h0]
      obtain ⟨hne1, hne2, hne3, hne4⟩ := extract_sop2_disj_prefixes _ op f0 hop
      unfold encodeWord at h31 h30 f0 f1 f2 f3 hne1 hne2 hne3 hne4
      dsimp only at h31 h30 f0 f1 f2 f3 hne1 hne2 hne3 hne4 ⊢
      simp [h31, h30, f0, f1, f2, f3, hne1, hne2, hne3, hne4]
  | sopk op sdst simm16 =>
      obtain ⟨hop, hsdst, hsimm⟩ := hwf
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.sopk op sdst simm16)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 16 31 1 _ (by omega) (by omega),
            extract_insert_d _ 16 7 31 1 _ (by omega) (by omega),
            extract_insert_d _ 23 5 31 1 _ (by omega) (by omega)]
        decide
      have h30 : extractBitRanges (encodeWord (.sopk op sdst simm16)) [(30, 2)] = 2 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 16 30 2 _ (by omega) (by omega),
            extract_insert_d _ 16 7 30 2 _ (by omega) (by omega),
            extract_insert_d _ 23 5 30 2 _ (by omega) (by omega)]
        decide
      have h28 : extractBitRanges (encodeWord (.sopk op sdst simm16)) [(28, 4)] = 0xB := by
        unfold encodeWord
        rw [extract_insert_d _ 0 16 28 4 _ (by omega) (by omega),
            extract_insert_d _ 16 7 28 4 _ (by omega) (by omega),
            extract_insert_d _ 23 5 28 4 _ (by omega) (by omega)]
        decide
      have f0 : extractBitRanges (encodeWord (.sopk op sdst simm16)) [(23, 5)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 0 16 23 5 _ (by omega) (by omega),
            extract_insert_d _ 16 7 23 5 _ (by omega) (by omega),
            extract_insert_s _ 23 5 op (by omega) (by omega)]
      have f1 : extractBitRanges (encodeWord (.sopk op sdst simm16)) [(16, 7)] = sdst := by
        unfold encodeWord
        rw [extract_insert_d _ 0 16 16 7 _ (by omega) (by omega),
            extract_insert_s _ 16 7 sdst (by omega) hsdst]
      have f2 : extractBitRanges (encodeWord (.sopk op sdst simm16)) [(0, 16)] = simm16 := by
        unfold encodeWord
        rw [extract_insert_s _ 0 16 simm16 (by omega) hsimm]
      obtain ⟨hne1, hne2, hne3⟩ := extract_sopk_disj_prefixes _ op f0 hop
      unfold encodeWord at h31 h30 h28 f0 f1 f2 hne1 hne2 hne3
      dsimp only at h31 h30 h28 f0 f1 f2 hne1 hne2 hne3 ⊢
      simp [h31, h30, h28, f0, f1, f2, hne1, hne2, hne3]
  | sopc op ssrc1 ssrc0 =>
      obtain ⟨hop, h1, h0⟩ := hwf
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.sopc op ssrc1 ssrc0)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 8 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 16 7 31 1 _ (by omega) (by omega)]
        decide
      have h30 : extractBitRanges (encodeWord (.sopc op ssrc1 ssrc0)) [(30, 2)] = 2 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 8 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 16 7 30 2 _ (by omega) (by omega)]
        decide
      have h23 : extractBitRanges (encodeWord (.sopc op ssrc1 ssrc0)) [(23, 9)] = 0x17E := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 23 9 _ (by omega) (by omega),
            extract_insert_d _ 8 8 23 9 _ (by omega) (by omega),
            extract_insert_d _ 16 7 23 9 _ (by omega) (by omega)]
        decide
      have f0 : extractBitRanges (encodeWord (.sopc op ssrc1 ssrc0)) [(16, 7)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 16 7 _ (by omega) (by omega),
            extract_insert_d _ 8 8 16 7 _ (by omega) (by omega),
            extract_insert_s _ 16 7 op (by omega) hop]
      have f1 : extractBitRanges (encodeWord (.sopc op ssrc1 ssrc0)) [(8, 8)] = ssrc1 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 8 8 8 _ (by omega) (by omega),
            extract_insert_s _ 8 8 ssrc1 (by omega) h1]
      have f2 : extractBitRanges (encodeWord (.sopc op ssrc1 ssrc0)) [(0, 8)] = ssrc0 := by
        unfold encodeWord
        rw [extract_insert_s _ 0 8 ssrc0 (by omega) h0]
      unfold encodeWord at h31 h30 h23 f0 f1 f2
      dsimp only at h31 h30 h23 f0 f1 f2 ⊢
      simp [h31, h30, h23, f0, f1, f2]
  | sopp op simm16 =>
      obtain ⟨hop, hsimm⟩ := hwf
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.sopp op simm16)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 16 31 1 _ (by omega) (by omega),
            extract_insert_d _ 16 7 31 1 _ (by omega) (by omega)]
        decide
      have h30 : extractBitRanges (encodeWord (.sopp op simm16)) [(30, 2)] = 2 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 16 30 2 _ (by omega) (by omega),
            extract_insert_d _ 16 7 30 2 _ (by omega) (by omega)]
        decide
      have h23 : extractBitRanges (encodeWord (.sopp op simm16)) [(23, 9)] = 0x17F := by
        unfold encodeWord
        rw [extract_insert_d _ 0 16 23 9 _ (by omega) (by omega),
            extract_insert_d _ 16 7 23 9 _ (by omega) (by omega)]
        decide
      have f0 : extractBitRanges (encodeWord (.sopp op simm16)) [(16, 7)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 0 16 16 7 _ (by omega) (by omega),
            extract_insert_s _ 16 7 op (by omega) hop]
      have f1 : extractBitRanges (encodeWord (.sopp op simm16)) [(0, 16)] = simm16 := by
        unfold encodeWord
        rw [extract_insert_s _ 0 16 simm16 (by omega) hsimm]
      unfold encodeWord at h31 h30 h23 f0 f1
      dsimp only at h31 h30 h23 f0 f1 ⊢
      simp [h31, h30, h23, f0, f1]
  | smem op sbase sdata soffsetEn nv glc imm offset soffset =>
      obtain ⟨hop, hsb, hsd, hse, hnv, hglc, himm, hoff, hsoff⟩ := hwf
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.smem op sbase sdata soffsetEn nv glc imm offset soffset)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 31 1 _ (by omega) (by omega),
            extract_insert_d _ 32 21 31 1 _ (by omega) (by omega),
            extract_insert_d _ 17 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 16 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 15 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 14 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 6 7 31 1 _ (by omega) (by omega),
            extract_insert_d _ 0 6 31 1 _ (by omega) (by omega),
            extract_insert_d _ 18 8 31 1 _ (by omega) (by omega)]
        decide
      have h30 : extractBitRanges (encodeWord (.smem op sbase sdata soffsetEn nv glc imm offset soffset)) [(30, 2)] = 3 := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 30 2 _ (by omega) (by omega),
            extract_insert_d _ 32 21 30 2 _ (by omega) (by omega),
            extract_insert_d _ 17 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 16 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 15 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 14 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 6 7 30 2 _ (by omega) (by omega),
            extract_insert_d _ 0 6 30 2 _ (by omega) (by omega),
            extract_insert_d _ 18 8 30 2 _ (by omega) (by omega)]
        decide
      have h23 : extractBitRanges (encodeWord (.smem op sbase sdata soffsetEn nv glc imm offset soffset)) [(23, 9)] ≠ 0x1A7 := by
        have h26 : extractBitRanges (encodeWord (.smem op sbase sdata soffsetEn nv glc imm offset soffset)) [(26, 6)] = 0x30 := by
          unfold encodeWord
          rw [extract_insert_d _ 57 7 26 6 _ (by omega) (by omega),
              extract_insert_d _ 32 21 26 6 _ (by omega) (by omega),
              extract_insert_d _ 17 1 26 6 _ (by omega) (by omega),
              extract_insert_d _ 16 1 26 6 _ (by omega) (by omega),
              extract_insert_d _ 15 1 26 6 _ (by omega) (by omega),
              extract_insert_d _ 14 1 26 6 _ (by omega) (by omega),
              extract_insert_d _ 6 7 26 6 _ (by omega) (by omega),
              extract_insert_d _ 0 6 26 6 _ (by omega) (by omega),
              extract_insert_d _ 18 8 26 6 _ (by omega) (by omega)]
          decide
        intro heq
        have hm : extractBitRanges (encodeWord (.smem op sbase sdata soffsetEn nv glc imm offset soffset)) [(26, 6)] =
            extractBitRanges (encodeWord (.smem op sbase sdata soffsetEn nv glc imm offset soffset)) [(23, 9)] >>> 3 := by
          rw [extractBitRanges_singleton, extractBitRanges_singleton]
          apply Nat.eq_of_testBit_eq; intro i
          simp only [Nat.testBit_shiftRight, Nat.testBit_and, testBit_pow2_sub_one]
          by_cases hi6 : i < 6
          · have hi9 : 3 + i < 9 := by omega
            have hadd : 23 + (3 + i) = 26 + i := by omega
            simp [hi6, hi9, hadd]
          · have hi9f : ¬ (3 + i < 9) := by omega
            simp [hi6, hi9f]
        rw [hm] at h26; rw [heq] at h26; revert h26; decide
      have h26 : extractBitRanges (encodeWord (.smem op sbase sdata soffsetEn nv glc imm offset soffset)) [(26, 6)] = 0x30 := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 26 6 _ (by omega) (by omega),
            extract_insert_d _ 32 21 26 6 _ (by omega) (by omega),
            extract_insert_d _ 17 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 16 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 15 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 14 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 6 7 26 6 _ (by omega) (by omega),
            extract_insert_d _ 0 6 26 6 _ (by omega) (by omega),
            extract_insert_d _ 18 8 26 6 _ (by omega) (by omega)]
        decide
      have f0 : extractBitRanges (encodeWord (.smem op sbase sdata soffsetEn nv glc imm offset soffset)) [(18, 8)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 18 8 _ (by omega) (by omega),
            extract_insert_d _ 32 21 18 8 _ (by omega) (by omega),
            extract_insert_d _ 17 1 18 8 _ (by omega) (by omega),
            extract_insert_d _ 16 1 18 8 _ (by omega) (by omega),
            extract_insert_d _ 15 1 18 8 _ (by omega) (by omega),
            extract_insert_d _ 14 1 18 8 _ (by omega) (by omega),
            extract_insert_d _ 6 7 18 8 _ (by omega) (by omega),
            extract_insert_d _ 0 6 18 8 _ (by omega) (by omega),
            extract_insert_s _ 18 8 op (by omega) hop]
      have f1 : extractBitRanges (encodeWord (.smem op sbase sdata soffsetEn nv glc imm offset soffset)) [(0, 6)] = sbase := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 0 6 _ (by omega) (by omega),
            extract_insert_d _ 32 21 0 6 _ (by omega) (by omega),
            extract_insert_d _ 17 1 0 6 _ (by omega) (by omega),
            extract_insert_d _ 16 1 0 6 _ (by omega) (by omega),
            extract_insert_d _ 15 1 0 6 _ (by omega) (by omega),
            extract_insert_d _ 14 1 0 6 _ (by omega) (by omega),
            extract_insert_d _ 6 7 0 6 _ (by omega) (by omega),
            extract_insert_s _ 0 6 sbase (by omega) hsb]
      have f2 : extractBitRanges (encodeWord (.smem op sbase sdata soffsetEn nv glc imm offset soffset)) [(6, 7)] = sdata := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 6 7 _ (by omega) (by omega),
            extract_insert_d _ 32 21 6 7 _ (by omega) (by omega),
            extract_insert_d _ 17 1 6 7 _ (by omega) (by omega),
            extract_insert_d _ 16 1 6 7 _ (by omega) (by omega),
            extract_insert_d _ 15 1 6 7 _ (by omega) (by omega),
            extract_insert_d _ 14 1 6 7 _ (by omega) (by omega),
            extract_insert_s _ 6 7 sdata (by omega) hsd]
      have f3 : extractBitRanges (encodeWord (.smem op sbase sdata soffsetEn nv glc imm offset soffset)) [(14, 1)] = soffsetEn := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 14 1 _ (by omega) (by omega),
            extract_insert_d _ 32 21 14 1 _ (by omega) (by omega),
            extract_insert_d _ 17 1 14 1 _ (by omega) (by omega),
            extract_insert_d _ 16 1 14 1 _ (by omega) (by omega),
            extract_insert_d _ 15 1 14 1 _ (by omega) (by omega),
            extract_insert_s _ 14 1 soffsetEn (by omega) hse]
      have f4 : extractBitRanges (encodeWord (.smem op sbase sdata soffsetEn nv glc imm offset soffset)) [(15, 1)] = nv := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 15 1 _ (by omega) (by omega),
            extract_insert_d _ 32 21 15 1 _ (by omega) (by omega),
            extract_insert_d _ 17 1 15 1 _ (by omega) (by omega),
            extract_insert_d _ 16 1 15 1 _ (by omega) (by omega),
            extract_insert_s _ 15 1 nv (by omega) hnv]
      have f5 : extractBitRanges (encodeWord (.smem op sbase sdata soffsetEn nv glc imm offset soffset)) [(16, 1)] = glc := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 16 1 _ (by omega) (by omega),
            extract_insert_d _ 32 21 16 1 _ (by omega) (by omega),
            extract_insert_d _ 17 1 16 1 _ (by omega) (by omega),
            extract_insert_s _ 16 1 glc (by omega) hglc]
      have f6 : extractBitRanges (encodeWord (.smem op sbase sdata soffsetEn nv glc imm offset soffset)) [(17, 1)] = imm := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 17 1 _ (by omega) (by omega),
            extract_insert_d _ 32 21 17 1 _ (by omega) (by omega),
            extract_insert_s _ 17 1 imm (by omega) himm]
      have f7 : extractBitRanges (encodeWord (.smem op sbase sdata soffsetEn nv glc imm offset soffset)) [(32, 21)] = offset := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 32 21 _ (by omega) (by omega),
            extract_insert_s _ 32 21 offset (by omega) hoff]
      have f8 : extractBitRanges (encodeWord (.smem op sbase sdata soffsetEn nv glc imm offset soffset)) [(57, 7)] = soffset := by
        unfold encodeWord
        rw [extract_insert_s _ 57 7 soffset (by omega) hsoff]
      have h23b : (extractBitRanges (encodeWord (.smem op sbase sdata soffsetEn nv glc imm offset soffset)) [(23, 9)] == 0x1A7) = false :=
        beq_false_of_ne h23
      unfold encodeWord at h31 h30 h23b h26 f0 f1 f2 f3 f4 f5 f6 f7 f8
      dsimp only at h31 h30 h23b h26 f0 f1 f2 f3 f4 f5 f6 f7 f8 ⊢
      simp [h31, h30, h23b, h26, f0, f1, f2, f3, f4, f5, f6, f7, f8]
  | vop1 op vdst src0 =>
      obtain ⟨hop, hvdst, hsrc0⟩ := hwf
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.vop1 op vdst src0)) [(31, 1)] = 0 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 9 31 1 _ (by omega) (by omega),
            extract_insert_d _ 17 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 9 8 31 1 _ (by omega) (by omega)]
        decide
      have h25 : extractBitRanges (encodeWord (.vop1 op vdst src0)) [(25, 7)] = 0x3F := by
        unfold encodeWord
        rw [extract_insert_d _ 0 9 25 7 _ (by omega) (by omega),
            extract_insert_d _ 17 8 25 7 _ (by omega) (by omega),
            extract_insert_d _ 9 8 25 7 _ (by omega) (by omega)]
        decide
      have f0 : extractBitRanges (encodeWord (.vop1 op vdst src0)) [(9, 8)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 0 9 9 8 _ (by omega) (by omega),
            extract_insert_d _ 17 8 9 8 _ (by omega) (by omega),
            extract_insert_s _ 9 8 op (by omega) hop]
      have f1 : extractBitRanges (encodeWord (.vop1 op vdst src0)) [(17, 8)] = vdst := by
        unfold encodeWord
        rw [extract_insert_d _ 0 9 17 8 _ (by omega) (by omega),
            extract_insert_s _ 17 8 vdst (by omega) hvdst]
      have f2 : extractBitRanges (encodeWord (.vop1 op vdst src0)) [(0, 9)] = src0 := by
        unfold encodeWord
        rw [extract_insert_s _ 0 9 src0 (by omega) hsrc0]
      unfold encodeWord at h31 h25 f0 f1 f2
      dsimp only at h31 h25 f0 f1 f2 ⊢
      simp [h31, h25, f0, f1, f2]
  | vop2 op vdst vsrc1 src0 =>
      obtain ⟨hop, hvdst, hv1, hs0⟩ := hwf
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.vop2 op vdst vsrc1 src0)) [(31, 1)] = 0 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 9 31 1 _ (by omega) (by omega),
            extract_insert_d _ 9 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 17 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 25 6 31 1 _ (by omega) (by omega)]
        decide
      have f0 : extractBitRanges (encodeWord (.vop2 op vdst vsrc1 src0)) [(25, 6)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 0 9 25 6 _ (by omega) (by omega),
            extract_insert_d _ 9 8 25 6 _ (by omega) (by omega),
            extract_insert_d _ 17 8 25 6 _ (by omega) (by omega),
            extract_insert_s _ 25 6 op (by omega) (by omega)]
      have f1 : extractBitRanges (encodeWord (.vop2 op vdst vsrc1 src0)) [(17, 8)] = vdst := by
        unfold encodeWord
        rw [extract_insert_d _ 0 9 17 8 _ (by omega) (by omega),
            extract_insert_d _ 9 8 17 8 _ (by omega) (by omega),
            extract_insert_s _ 17 8 vdst (by omega) hvdst]
      have f2 : extractBitRanges (encodeWord (.vop2 op vdst vsrc1 src0)) [(9, 8)] = vsrc1 := by
        unfold encodeWord
        rw [extract_insert_d _ 0 9 9 8 _ (by omega) (by omega),
            extract_insert_s _ 9 8 vsrc1 (by omega) hv1]
      have f3 : extractBitRanges (encodeWord (.vop2 op vdst vsrc1 src0)) [(0, 9)] = src0 := by
        unfold encodeWord
        rw [extract_insert_s _ 0 9 src0 (by omega) hs0]
      have hne25 : extractBitRanges (encodeWord (.vop2 op vdst vsrc1 src0)) [(25, 7)] ≠ 0x3F :=
        extract_25_7_ne_3F_of_25_6_lt _ (by rw [f0]; exact hop)
      unfold encodeWord at h31 f0 f1 f2 f3 hne25
      dsimp only at h31 f0 f1 f2 f3 hne25 ⊢
      simp [h31, f0, f1, f2, f3, hne25]
  | vop3 op vdst abs opSel clamp src0 src1 src2 omod neg =>
      obtain ⟨hop, hvdst, habs, hopsel, hclamp, hs0, hs1, hs2, homod, hneg⟩ := hwf
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 31 1 _ (by omega) (by omega),
            extract_insert_d _ 59 2 31 1 _ (by omega) (by omega),
            extract_insert_d _ 50 9 31 1 _ (by omega) (by omega),
            extract_insert_d _ 41 9 31 1 _ (by omega) (by omega),
            extract_insert_d _ 32 9 31 1 _ (by omega) (by omega),
            extract_insert_d _ 15 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 11 4 31 1 _ (by omega) (by omega),
            extract_insert_d _ 8 3 31 1 _ (by omega) (by omega),
            extract_insert_d _ 0 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 16 10 31 1 _ (by omega) (by omega)]
        decide
      have h30 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(30, 2)] = 3 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 30 2 _ (by omega) (by omega),
            extract_insert_d _ 59 2 30 2 _ (by omega) (by omega),
            extract_insert_d _ 50 9 30 2 _ (by omega) (by omega),
            extract_insert_d _ 41 9 30 2 _ (by omega) (by omega),
            extract_insert_d _ 32 9 30 2 _ (by omega) (by omega),
            extract_insert_d _ 15 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 11 4 30 2 _ (by omega) (by omega),
            extract_insert_d _ 8 3 30 2 _ (by omega) (by omega),
            extract_insert_d _ 0 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 16 10 30 2 _ (by omega) (by omega)]
        decide
      have h26 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(26, 6)] = 0x34 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 26 6 _ (by omega) (by omega),
            extract_insert_d _ 59 2 26 6 _ (by omega) (by omega),
            extract_insert_d _ 50 9 26 6 _ (by omega) (by omega),
            extract_insert_d _ 41 9 26 6 _ (by omega) (by omega),
            extract_insert_d _ 32 9 26 6 _ (by omega) (by omega),
            extract_insert_d _ 15 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 11 4 26 6 _ (by omega) (by omega),
            extract_insert_d _ 8 3 26 6 _ (by omega) (by omega),
            extract_insert_d _ 0 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 16 10 26 6 _ (by omega) (by omega)]
        decide
      have f0 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(16, 10)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 16 10 _ (by omega) (by omega),
            extract_insert_d _ 59 2 16 10 _ (by omega) (by omega),
            extract_insert_d _ 50 9 16 10 _ (by omega) (by omega),
            extract_insert_d _ 41 9 16 10 _ (by omega) (by omega),
            extract_insert_d _ 32 9 16 10 _ (by omega) (by omega),
            extract_insert_d _ 15 1 16 10 _ (by omega) (by omega),
            extract_insert_d _ 11 4 16 10 _ (by omega) (by omega),
            extract_insert_d _ 8 3 16 10 _ (by omega) (by omega),
            extract_insert_d _ 0 8 16 10 _ (by omega) (by omega),
            extract_insert_s _ 16 10 op (by omega) (by omega)]
      have h23 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(23, 9)] ≠ 0x1A7 :=
        extract_cdna3_vop3_ne_mfma _ op f0 hop
      have f1 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(0, 8)] = vdst := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 0 8 _ (by omega) (by omega),
            extract_insert_d _ 59 2 0 8 _ (by omega) (by omega),
            extract_insert_d _ 50 9 0 8 _ (by omega) (by omega),
            extract_insert_d _ 41 9 0 8 _ (by omega) (by omega),
            extract_insert_d _ 32 9 0 8 _ (by omega) (by omega),
            extract_insert_d _ 15 1 0 8 _ (by omega) (by omega),
            extract_insert_d _ 11 4 0 8 _ (by omega) (by omega),
            extract_insert_d _ 8 3 0 8 _ (by omega) (by omega),
            extract_insert_s _ 0 8 vdst (by omega) hvdst]
      have f2 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(8, 3)] = abs := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 8 3 _ (by omega) (by omega),
            extract_insert_d _ 59 2 8 3 _ (by omega) (by omega),
            extract_insert_d _ 50 9 8 3 _ (by omega) (by omega),
            extract_insert_d _ 41 9 8 3 _ (by omega) (by omega),
            extract_insert_d _ 32 9 8 3 _ (by omega) (by omega),
            extract_insert_d _ 15 1 8 3 _ (by omega) (by omega),
            extract_insert_d _ 11 4 8 3 _ (by omega) (by omega),
            extract_insert_s _ 8 3 abs (by omega) habs]
      have f3 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(11, 4)] = opSel := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 11 4 _ (by omega) (by omega),
            extract_insert_d _ 59 2 11 4 _ (by omega) (by omega),
            extract_insert_d _ 50 9 11 4 _ (by omega) (by omega),
            extract_insert_d _ 41 9 11 4 _ (by omega) (by omega),
            extract_insert_d _ 32 9 11 4 _ (by omega) (by omega),
            extract_insert_d _ 15 1 11 4 _ (by omega) (by omega),
            extract_insert_s _ 11 4 opSel (by omega) hopsel]
      have f4 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(15, 1)] = clamp := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 15 1 _ (by omega) (by omega),
            extract_insert_d _ 59 2 15 1 _ (by omega) (by omega),
            extract_insert_d _ 50 9 15 1 _ (by omega) (by omega),
            extract_insert_d _ 41 9 15 1 _ (by omega) (by omega),
            extract_insert_d _ 32 9 15 1 _ (by omega) (by omega),
            extract_insert_s _ 15 1 clamp (by omega) hclamp]
      have f5 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(32, 9)] = src0 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 32 9 _ (by omega) (by omega),
            extract_insert_d _ 59 2 32 9 _ (by omega) (by omega),
            extract_insert_d _ 50 9 32 9 _ (by omega) (by omega),
            extract_insert_d _ 41 9 32 9 _ (by omega) (by omega),
            extract_insert_s _ 32 9 src0 (by omega) hs0]
      have f6 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(41, 9)] = src1 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 41 9 _ (by omega) (by omega),
            extract_insert_d _ 59 2 41 9 _ (by omega) (by omega),
            extract_insert_d _ 50 9 41 9 _ (by omega) (by omega),
            extract_insert_s _ 41 9 src1 (by omega) hs1]
      have f7 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(50, 9)] = src2 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 50 9 _ (by omega) (by omega),
            extract_insert_d _ 59 2 50 9 _ (by omega) (by omega),
            extract_insert_s _ 50 9 src2 (by omega) hs2]
      have f8 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(59, 2)] = omod := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 59 2 _ (by omega) (by omega),
            extract_insert_s _ 59 2 omod (by omega) homod]
      have f9 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(61, 3)] = neg := by
        unfold encodeWord
        rw [extract_insert_s _ 61 3 neg (by omega) hneg]
      have h23b : (extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(23, 9)] == 0x1A7) = false :=
        beq_false_of_ne h23
      unfold encodeWord at h31 h30 h23b h26 f0 f1 f2 f3 f4 f5 f6 f7 f8 f9
      dsimp only at h31 h30 h23b h26 f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 ⊢
      simp [h31, h30, h23b, h26, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9]
  | vop3pMfma op vdst cbsz abid accCd src0 src1 src2 acc blgp =>
      obtain ⟨hop, hvdst, hcbsz, habid, hcd, hs0, hs1, hs2, hacc, hblgp⟩ := hwf
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.vop3pMfma op vdst cbsz abid accCd src0 src1 src2 acc blgp)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 31 1 _ (by omega) (by omega),
            extract_insert_d _ 59 2 31 1 _ (by omega) (by omega),
            extract_insert_d _ 50 9 31 1 _ (by omega) (by omega),
            extract_insert_d _ 41 9 31 1 _ (by omega) (by omega),
            extract_insert_d _ 32 9 31 1 _ (by omega) (by omega),
            extract_insert_d _ 15 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 11 4 31 1 _ (by omega) (by omega),
            extract_insert_d _ 8 3 31 1 _ (by omega) (by omega),
            extract_insert_d _ 0 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 16 7 31 1 _ (by omega) (by omega)]
        decide
      have h30 : extractBitRanges (encodeWord (.vop3pMfma op vdst cbsz abid accCd src0 src1 src2 acc blgp)) [(30, 2)] = 3 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 30 2 _ (by omega) (by omega),
            extract_insert_d _ 59 2 30 2 _ (by omega) (by omega),
            extract_insert_d _ 50 9 30 2 _ (by omega) (by omega),
            extract_insert_d _ 41 9 30 2 _ (by omega) (by omega),
            extract_insert_d _ 32 9 30 2 _ (by omega) (by omega),
            extract_insert_d _ 15 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 11 4 30 2 _ (by omega) (by omega),
            extract_insert_d _ 8 3 30 2 _ (by omega) (by omega),
            extract_insert_d _ 0 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 16 7 30 2 _ (by omega) (by omega)]
        decide
      have h23 : extractBitRanges (encodeWord (.vop3pMfma op vdst cbsz abid accCd src0 src1 src2 acc blgp)) [(23, 9)] = 0x1A7 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 23 9 _ (by omega) (by omega),
            extract_insert_d _ 59 2 23 9 _ (by omega) (by omega),
            extract_insert_d _ 50 9 23 9 _ (by omega) (by omega),
            extract_insert_d _ 41 9 23 9 _ (by omega) (by omega),
            extract_insert_d _ 32 9 23 9 _ (by omega) (by omega),
            extract_insert_d _ 15 1 23 9 _ (by omega) (by omega),
            extract_insert_d _ 11 4 23 9 _ (by omega) (by omega),
            extract_insert_d _ 8 3 23 9 _ (by omega) (by omega),
            extract_insert_d _ 0 8 23 9 _ (by omega) (by omega),
            extract_insert_d _ 16 7 23 9 _ (by omega) (by omega)]
        decide
      have f0 : extractBitRanges (encodeWord (.vop3pMfma op vdst cbsz abid accCd src0 src1 src2 acc blgp)) [(16, 7)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 16 7 _ (by omega) (by omega),
            extract_insert_d _ 59 2 16 7 _ (by omega) (by omega),
            extract_insert_d _ 50 9 16 7 _ (by omega) (by omega),
            extract_insert_d _ 41 9 16 7 _ (by omega) (by omega),
            extract_insert_d _ 32 9 16 7 _ (by omega) (by omega),
            extract_insert_d _ 15 1 16 7 _ (by omega) (by omega),
            extract_insert_d _ 11 4 16 7 _ (by omega) (by omega),
            extract_insert_d _ 8 3 16 7 _ (by omega) (by omega),
            extract_insert_d _ 0 8 16 7 _ (by omega) (by omega),
            extract_insert_s _ 16 7 op (by omega) hop]
      have f1 : extractBitRanges (encodeWord (.vop3pMfma op vdst cbsz abid accCd src0 src1 src2 acc blgp)) [(0, 8)] = vdst := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 0 8 _ (by omega) (by omega),
            extract_insert_d _ 59 2 0 8 _ (by omega) (by omega),
            extract_insert_d _ 50 9 0 8 _ (by omega) (by omega),
            extract_insert_d _ 41 9 0 8 _ (by omega) (by omega),
            extract_insert_d _ 32 9 0 8 _ (by omega) (by omega),
            extract_insert_d _ 15 1 0 8 _ (by omega) (by omega),
            extract_insert_d _ 11 4 0 8 _ (by omega) (by omega),
            extract_insert_d _ 8 3 0 8 _ (by omega) (by omega),
            extract_insert_s _ 0 8 vdst (by omega) hvdst]
      have f2 : extractBitRanges (encodeWord (.vop3pMfma op vdst cbsz abid accCd src0 src1 src2 acc blgp)) [(8, 3)] = cbsz := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 8 3 _ (by omega) (by omega),
            extract_insert_d _ 59 2 8 3 _ (by omega) (by omega),
            extract_insert_d _ 50 9 8 3 _ (by omega) (by omega),
            extract_insert_d _ 41 9 8 3 _ (by omega) (by omega),
            extract_insert_d _ 32 9 8 3 _ (by omega) (by omega),
            extract_insert_d _ 15 1 8 3 _ (by omega) (by omega),
            extract_insert_d _ 11 4 8 3 _ (by omega) (by omega),
            extract_insert_s _ 8 3 cbsz (by omega) hcbsz]
      have f3 : extractBitRanges (encodeWord (.vop3pMfma op vdst cbsz abid accCd src0 src1 src2 acc blgp)) [(11, 4)] = abid := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 11 4 _ (by omega) (by omega),
            extract_insert_d _ 59 2 11 4 _ (by omega) (by omega),
            extract_insert_d _ 50 9 11 4 _ (by omega) (by omega),
            extract_insert_d _ 41 9 11 4 _ (by omega) (by omega),
            extract_insert_d _ 32 9 11 4 _ (by omega) (by omega),
            extract_insert_d _ 15 1 11 4 _ (by omega) (by omega),
            extract_insert_s _ 11 4 abid (by omega) habid]
      have f4 : extractBitRanges (encodeWord (.vop3pMfma op vdst cbsz abid accCd src0 src1 src2 acc blgp)) [(15, 1)] = accCd := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 15 1 _ (by omega) (by omega),
            extract_insert_d _ 59 2 15 1 _ (by omega) (by omega),
            extract_insert_d _ 50 9 15 1 _ (by omega) (by omega),
            extract_insert_d _ 41 9 15 1 _ (by omega) (by omega),
            extract_insert_d _ 32 9 15 1 _ (by omega) (by omega),
            extract_insert_s _ 15 1 accCd (by omega) hcd]
      have f5 : extractBitRanges (encodeWord (.vop3pMfma op vdst cbsz abid accCd src0 src1 src2 acc blgp)) [(32, 9)] = src0 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 32 9 _ (by omega) (by omega),
            extract_insert_d _ 59 2 32 9 _ (by omega) (by omega),
            extract_insert_d _ 50 9 32 9 _ (by omega) (by omega),
            extract_insert_d _ 41 9 32 9 _ (by omega) (by omega),
            extract_insert_s _ 32 9 src0 (by omega) hs0]
      have f6 : extractBitRanges (encodeWord (.vop3pMfma op vdst cbsz abid accCd src0 src1 src2 acc blgp)) [(41, 9)] = src1 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 41 9 _ (by omega) (by omega),
            extract_insert_d _ 59 2 41 9 _ (by omega) (by omega),
            extract_insert_d _ 50 9 41 9 _ (by omega) (by omega),
            extract_insert_s _ 41 9 src1 (by omega) hs1]
      have f7 : extractBitRanges (encodeWord (.vop3pMfma op vdst cbsz abid accCd src0 src1 src2 acc blgp)) [(50, 9)] = src2 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 50 9 _ (by omega) (by omega),
            extract_insert_d _ 59 2 50 9 _ (by omega) (by omega),
            extract_insert_s _ 50 9 src2 (by omega) hs2]
      have f8 : extractBitRanges (encodeWord (.vop3pMfma op vdst cbsz abid accCd src0 src1 src2 acc blgp)) [(59, 2)] = acc := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 59 2 _ (by omega) (by omega),
            extract_insert_s _ 59 2 acc (by omega) hacc]
      have f9 : extractBitRanges (encodeWord (.vop3pMfma op vdst cbsz abid accCd src0 src1 src2 acc blgp)) [(61, 3)] = blgp := by
        unfold encodeWord
        rw [extract_insert_s _ 61 3 blgp (by omega) hblgp]
      unfold encodeWord at h31 h30 h23 f0 f1 f2 f3 f4 f5 f6 f7 f8 f9
      dsimp only at h31 h30 h23 f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 ⊢
      simp [h31, h30, h23, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9]
  | ds op gds acc offset0 offset1 addr_ data0 data1 vdst =>
      obtain ⟨hop, hgds, hacc, ho0, ho1, haddr, hd0, hd1, hvdst⟩ := hwf
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.ds op gds acc offset0 offset1 addr_ data0 data1 vdst)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 48 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 40 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 8 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 0 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 25 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 16 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 17 8 31 1 _ (by omega) (by omega)]
        decide
      have h30 : extractBitRanges (encodeWord (.ds op gds acc offset0 offset1 addr_ data0 data1 vdst)) [(30, 2)] = 3 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 48 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 40 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 32 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 8 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 0 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 25 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 16 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 17 8 30 2 _ (by omega) (by omega)]
        decide
      have h26 : extractBitRanges (encodeWord (.ds op gds acc offset0 offset1 addr_ data0 data1 vdst)) [(26, 6)] = 0x36 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 48 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 40 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 32 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 8 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 0 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 25 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 16 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 17 8 26 6 _ (by omega) (by omega)]
        decide
      have h23 : extractBitRanges (encodeWord (.ds op gds acc offset0 offset1 addr_ data0 data1 vdst)) [(23, 9)] ≠ 0x1A7 := by
        intro heq
        have hm : extractBitRanges (encodeWord (.ds op gds acc offset0 offset1 addr_ data0 data1 vdst)) [(26, 6)] =
            extractBitRanges (encodeWord (.ds op gds acc offset0 offset1 addr_ data0 data1 vdst)) [(23, 9)] >>> 3 := by
          rw [extractBitRanges_singleton, extractBitRanges_singleton]
          apply Nat.eq_of_testBit_eq; intro i
          simp only [Nat.testBit_shiftRight, Nat.testBit_and, testBit_pow2_sub_one]
          by_cases hi6 : i < 6
          · have hi9 : 3 + i < 9 := by omega
            have hadd : 23 + (3 + i) = 26 + i := by omega
            simp [hi6, hi9, hadd]
          · have hi9f : ¬ (3 + i < 9) := by omega
            simp [hi6, hi9f]
        rw [heq] at hm; rw [hm] at h26; revert h26; decide
      have f0 : extractBitRanges (encodeWord (.ds op gds acc offset0 offset1 addr_ data0 data1 vdst)) [(17, 8)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 17 8 _ (by omega) (by omega),
            extract_insert_d _ 48 8 17 8 _ (by omega) (by omega),
            extract_insert_d _ 40 8 17 8 _ (by omega) (by omega),
            extract_insert_d _ 32 8 17 8 _ (by omega) (by omega),
            extract_insert_d _ 8 8 17 8 _ (by omega) (by omega),
            extract_insert_d _ 0 8 17 8 _ (by omega) (by omega),
            extract_insert_d _ 25 1 17 8 _ (by omega) (by omega),
            extract_insert_d _ 16 1 17 8 _ (by omega) (by omega),
            extract_insert_s _ 17 8 op (by omega) hop]
      have f1 : extractBitRanges (encodeWord (.ds op gds acc offset0 offset1 addr_ data0 data1 vdst)) [(16, 1)] = gds := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 16 1 _ (by omega) (by omega),
            extract_insert_d _ 48 8 16 1 _ (by omega) (by omega),
            extract_insert_d _ 40 8 16 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 16 1 _ (by omega) (by omega),
            extract_insert_d _ 8 8 16 1 _ (by omega) (by omega),
            extract_insert_d _ 0 8 16 1 _ (by omega) (by omega),
            extract_insert_d _ 25 1 16 1 _ (by omega) (by omega),
            extract_insert_s _ 16 1 gds (by omega) hgds]
      have f2 : extractBitRanges (encodeWord (.ds op gds acc offset0 offset1 addr_ data0 data1 vdst)) [(25, 1)] = acc := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 25 1 _ (by omega) (by omega),
            extract_insert_d _ 48 8 25 1 _ (by omega) (by omega),
            extract_insert_d _ 40 8 25 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 25 1 _ (by omega) (by omega),
            extract_insert_d _ 8 8 25 1 _ (by omega) (by omega),
            extract_insert_d _ 0 8 25 1 _ (by omega) (by omega),
            extract_insert_s _ 25 1 acc (by omega) hacc]
      have f3 : extractBitRanges (encodeWord (.ds op gds acc offset0 offset1 addr_ data0 data1 vdst)) [(0, 8)] = offset0 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 0 8 _ (by omega) (by omega),
            extract_insert_d _ 48 8 0 8 _ (by omega) (by omega),
            extract_insert_d _ 40 8 0 8 _ (by omega) (by omega),
            extract_insert_d _ 32 8 0 8 _ (by omega) (by omega),
            extract_insert_d _ 8 8 0 8 _ (by omega) (by omega),
            extract_insert_s _ 0 8 offset0 (by omega) ho0]
      have f4 : extractBitRanges (encodeWord (.ds op gds acc offset0 offset1 addr_ data0 data1 vdst)) [(8, 8)] = offset1 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 8 8 _ (by omega) (by omega),
            extract_insert_d _ 48 8 8 8 _ (by omega) (by omega),
            extract_insert_d _ 40 8 8 8 _ (by omega) (by omega),
            extract_insert_d _ 32 8 8 8 _ (by omega) (by omega),
            extract_insert_s _ 8 8 offset1 (by omega) ho1]
      have f5 : extractBitRanges (encodeWord (.ds op gds acc offset0 offset1 addr_ data0 data1 vdst)) [(32, 8)] = addr_ := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 32 8 _ (by omega) (by omega),
            extract_insert_d _ 48 8 32 8 _ (by omega) (by omega),
            extract_insert_d _ 40 8 32 8 _ (by omega) (by omega),
            extract_insert_s _ 32 8 addr_ (by omega) haddr]
      have f6 : extractBitRanges (encodeWord (.ds op gds acc offset0 offset1 addr_ data0 data1 vdst)) [(40, 8)] = data0 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 40 8 _ (by omega) (by omega),
            extract_insert_d _ 48 8 40 8 _ (by omega) (by omega),
            extract_insert_s _ 40 8 data0 (by omega) hd0]
      have f7 : extractBitRanges (encodeWord (.ds op gds acc offset0 offset1 addr_ data0 data1 vdst)) [(48, 8)] = data1 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 48 8 _ (by omega) (by omega),
            extract_insert_s _ 48 8 data1 (by omega) hd1]
      have f8 : extractBitRanges (encodeWord (.ds op gds acc offset0 offset1 addr_ data0 data1 vdst)) [(56, 8)] = vdst := by
        unfold encodeWord
        rw [extract_insert_s _ 56 8 vdst (by omega) hvdst]
      have h23b : (extractBitRanges (encodeWord (.ds op gds acc offset0 offset1 addr_ data0 data1 vdst)) [(23, 9)] == 0x1A7) = false :=
        beq_false_of_ne h23
      unfold encodeWord at h31 h30 h23b h26 f0 f1 f2 f3 f4 f5 f6 f7 f8
      dsimp only at h31 h30 h23b h26 f0 f1 f2 f3 f4 f5 f6 f7 f8 ⊢
      simp [h31, h30, h23b, h26, f0, f1, f2, f3, f4, f5, f6, f7, f8]
  | mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset =>
      obtain ⟨hop, hoff, hoffen, hidxen, hsc0, hsc1, hlds, hnt, hvaddr, hvdata, hsrsrc, hacc, hsoff⟩ := hwf
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 55 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 48 5 31 1 _ (by omega) (by omega),
            extract_insert_d _ 40 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 17 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 16 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 15 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 14 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 13 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 12 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 0 12 31 1 _ (by omega) (by omega),
            extract_insert_d _ 18 7 31 1 _ (by omega) (by omega)]
        decide
      have h30 : extractBitRanges (encodeWord (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset)) [(30, 2)] = 3 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 55 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 48 5 30 2 _ (by omega) (by omega),
            extract_insert_d _ 40 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 32 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 17 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 16 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 15 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 14 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 13 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 12 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 0 12 30 2 _ (by omega) (by omega),
            extract_insert_d _ 18 7 30 2 _ (by omega) (by omega)]
        decide
      have h26 : extractBitRanges (encodeWord (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset)) [(26, 6)] = 0x38 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 55 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 48 5 26 6 _ (by omega) (by omega),
            extract_insert_d _ 40 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 32 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 17 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 16 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 15 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 14 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 13 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 12 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 0 12 26 6 _ (by omega) (by omega),
            extract_insert_d _ 18 7 26 6 _ (by omega) (by omega)]
        decide
      have h23 : extractBitRanges (encodeWord (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset)) [(23, 9)] ≠ 0x1A7 := by
        intro heq
        have hm : extractBitRanges (encodeWord (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset)) [(26, 6)] =
            extractBitRanges (encodeWord (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset)) [(23, 9)] >>> 3 := by
          rw [extractBitRanges_singleton, extractBitRanges_singleton]
          apply Nat.eq_of_testBit_eq; intro i
          simp only [Nat.testBit_shiftRight, Nat.testBit_and, testBit_pow2_sub_one]
          by_cases hi6 : i < 6
          · have hi9 : 3 + i < 9 := by omega
            have hadd : 23 + (3 + i) = 26 + i := by omega
            simp [hi6, hi9, hadd]
          · have hi9f : ¬ (3 + i < 9) := by omega
            simp [hi6, hi9f]
        rw [heq] at hm; rw [hm] at h26; revert h26; decide
      have f0 : extractBitRanges (encodeWord (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset)) [(18, 7)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 18 7 _ (by omega) (by omega),
            extract_insert_d _ 55 1 18 7 _ (by omega) (by omega),
            extract_insert_d _ 48 5 18 7 _ (by omega) (by omega),
            extract_insert_d _ 40 8 18 7 _ (by omega) (by omega),
            extract_insert_d _ 32 8 18 7 _ (by omega) (by omega),
            extract_insert_d _ 17 1 18 7 _ (by omega) (by omega),
            extract_insert_d _ 16 1 18 7 _ (by omega) (by omega),
            extract_insert_d _ 15 1 18 7 _ (by omega) (by omega),
            extract_insert_d _ 14 1 18 7 _ (by omega) (by omega),
            extract_insert_d _ 13 1 18 7 _ (by omega) (by omega),
            extract_insert_d _ 12 1 18 7 _ (by omega) (by omega),
            extract_insert_d _ 0 12 18 7 _ (by omega) (by omega),
            extract_insert_s _ 18 7 op (by omega) hop]
      have f1 : extractBitRanges (encodeWord (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset)) [(0, 12)] = offset := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 0 12 _ (by omega) (by omega),
            extract_insert_d _ 55 1 0 12 _ (by omega) (by omega),
            extract_insert_d _ 48 5 0 12 _ (by omega) (by omega),
            extract_insert_d _ 40 8 0 12 _ (by omega) (by omega),
            extract_insert_d _ 32 8 0 12 _ (by omega) (by omega),
            extract_insert_d _ 17 1 0 12 _ (by omega) (by omega),
            extract_insert_d _ 16 1 0 12 _ (by omega) (by omega),
            extract_insert_d _ 15 1 0 12 _ (by omega) (by omega),
            extract_insert_d _ 14 1 0 12 _ (by omega) (by omega),
            extract_insert_d _ 13 1 0 12 _ (by omega) (by omega),
            extract_insert_d _ 12 1 0 12 _ (by omega) (by omega),
            extract_insert_s _ 0 12 offset (by omega) hoff]
      have f2 : extractBitRanges (encodeWord (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset)) [(12, 1)] = offen := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 12 1 _ (by omega) (by omega),
            extract_insert_d _ 55 1 12 1 _ (by omega) (by omega),
            extract_insert_d _ 48 5 12 1 _ (by omega) (by omega),
            extract_insert_d _ 40 8 12 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 12 1 _ (by omega) (by omega),
            extract_insert_d _ 17 1 12 1 _ (by omega) (by omega),
            extract_insert_d _ 16 1 12 1 _ (by omega) (by omega),
            extract_insert_d _ 15 1 12 1 _ (by omega) (by omega),
            extract_insert_d _ 14 1 12 1 _ (by omega) (by omega),
            extract_insert_d _ 13 1 12 1 _ (by omega) (by omega),
            extract_insert_s _ 12 1 offen (by omega) hoffen]
      have f3 : extractBitRanges (encodeWord (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset)) [(13, 1)] = idxen := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 13 1 _ (by omega) (by omega),
            extract_insert_d _ 55 1 13 1 _ (by omega) (by omega),
            extract_insert_d _ 48 5 13 1 _ (by omega) (by omega),
            extract_insert_d _ 40 8 13 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 13 1 _ (by omega) (by omega),
            extract_insert_d _ 17 1 13 1 _ (by omega) (by omega),
            extract_insert_d _ 16 1 13 1 _ (by omega) (by omega),
            extract_insert_d _ 15 1 13 1 _ (by omega) (by omega),
            extract_insert_d _ 14 1 13 1 _ (by omega) (by omega),
            extract_insert_s _ 13 1 idxen (by omega) hidxen]
      have f4 : extractBitRanges (encodeWord (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset)) [(14, 1)] = sc0 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 14 1 _ (by omega) (by omega),
            extract_insert_d _ 55 1 14 1 _ (by omega) (by omega),
            extract_insert_d _ 48 5 14 1 _ (by omega) (by omega),
            extract_insert_d _ 40 8 14 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 14 1 _ (by omega) (by omega),
            extract_insert_d _ 17 1 14 1 _ (by omega) (by omega),
            extract_insert_d _ 16 1 14 1 _ (by omega) (by omega),
            extract_insert_d _ 15 1 14 1 _ (by omega) (by omega),
            extract_insert_s _ 14 1 sc0 (by omega) hsc0]
      have f5 : extractBitRanges (encodeWord (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset)) [(15, 1)] = sc1 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 15 1 _ (by omega) (by omega),
            extract_insert_d _ 55 1 15 1 _ (by omega) (by omega),
            extract_insert_d _ 48 5 15 1 _ (by omega) (by omega),
            extract_insert_d _ 40 8 15 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 15 1 _ (by omega) (by omega),
            extract_insert_d _ 17 1 15 1 _ (by omega) (by omega),
            extract_insert_d _ 16 1 15 1 _ (by omega) (by omega),
            extract_insert_s _ 15 1 sc1 (by omega) hsc1]
      have f6 : extractBitRanges (encodeWord (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset)) [(16, 1)] = lds := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 16 1 _ (by omega) (by omega),
            extract_insert_d _ 55 1 16 1 _ (by omega) (by omega),
            extract_insert_d _ 48 5 16 1 _ (by omega) (by omega),
            extract_insert_d _ 40 8 16 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 16 1 _ (by omega) (by omega),
            extract_insert_d _ 17 1 16 1 _ (by omega) (by omega),
            extract_insert_s _ 16 1 lds (by omega) hlds]
      have f7 : extractBitRanges (encodeWord (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset)) [(17, 1)] = nt := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 17 1 _ (by omega) (by omega),
            extract_insert_d _ 55 1 17 1 _ (by omega) (by omega),
            extract_insert_d _ 48 5 17 1 _ (by omega) (by omega),
            extract_insert_d _ 40 8 17 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 17 1 _ (by omega) (by omega),
            extract_insert_s _ 17 1 nt (by omega) hnt]
      have f8 : extractBitRanges (encodeWord (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset)) [(32, 8)] = vaddr := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 32 8 _ (by omega) (by omega),
            extract_insert_d _ 55 1 32 8 _ (by omega) (by omega),
            extract_insert_d _ 48 5 32 8 _ (by omega) (by omega),
            extract_insert_d _ 40 8 32 8 _ (by omega) (by omega),
            extract_insert_s _ 32 8 vaddr (by omega) hvaddr]
      have f9 : extractBitRanges (encodeWord (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset)) [(40, 8)] = vdata := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 40 8 _ (by omega) (by omega),
            extract_insert_d _ 55 1 40 8 _ (by omega) (by omega),
            extract_insert_d _ 48 5 40 8 _ (by omega) (by omega),
            extract_insert_s _ 40 8 vdata (by omega) hvdata]
      have f10 : extractBitRanges (encodeWord (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset)) [(48, 5)] = srsrc := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 48 5 _ (by omega) (by omega),
            extract_insert_d _ 55 1 48 5 _ (by omega) (by omega),
            extract_insert_s _ 48 5 srsrc (by omega) hsrsrc]
      have f11 : extractBitRanges (encodeWord (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset)) [(55, 1)] = acc := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 55 1 _ (by omega) (by omega),
            extract_insert_s _ 55 1 acc (by omega) hacc]
      have f12 : extractBitRanges (encodeWord (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset)) [(56, 8)] = soffset := by
        unfold encodeWord
        rw [extract_insert_s _ 56 8 soffset (by omega) hsoff]
      have h23b : (extractBitRanges (encodeWord (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset)) [(23, 9)] == 0x1A7) = false :=
        beq_false_of_ne h23
      unfold encodeWord at h31 h30 h23b h26 f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 f10 f11 f12
      dsimp only at h31 h30 h23b h26 f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 f10 f11 f12 ⊢
      simp [h31, h30, h23b, h26, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12]
  | flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst =>
      obtain ⟨hop, hseg, hoff, hsve, hsc0, hsc1, hnt, haddr, hdata, hsaddr, hacc, hvdst⟩ := hwf
      have hsegLt : seg < 2 ^ 2 := by rw [hseg]; omega
      unfold encodeWord decodeWord
      have h31 : extractBitRanges (encodeWord (.flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 55 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 48 7 31 1 _ (by omega) (by omega),
            extract_insert_d _ 40 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 17 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 25 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 16 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 13 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 0 13 31 1 _ (by omega) (by omega),
            extract_insert_d _ 14 2 31 1 _ (by omega) (by omega),
            extract_insert_d _ 18 7 31 1 _ (by omega) (by omega)]
        decide
      have h30 : extractBitRanges (encodeWord (.flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst)) [(30, 2)] = 3 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 55 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 48 7 30 2 _ (by omega) (by omega),
            extract_insert_d _ 40 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 32 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 17 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 25 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 16 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 13 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 0 13 30 2 _ (by omega) (by omega),
            extract_insert_d _ 14 2 30 2 _ (by omega) (by omega),
            extract_insert_d _ 18 7 30 2 _ (by omega) (by omega)]
        decide
      have h26 : extractBitRanges (encodeWord (.flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst)) [(26, 6)] = 0x37 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 55 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 48 7 26 6 _ (by omega) (by omega),
            extract_insert_d _ 40 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 32 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 17 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 25 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 16 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 13 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 0 13 26 6 _ (by omega) (by omega),
            extract_insert_d _ 14 2 26 6 _ (by omega) (by omega),
            extract_insert_d _ 18 7 26 6 _ (by omega) (by omega)]
        decide
      have h23 : extractBitRanges (encodeWord (.flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst)) [(23, 9)] ≠ 0x1A7 := by
        intro heq
        have hm : extractBitRanges (encodeWord (.flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst)) [(26, 6)] =
            extractBitRanges (encodeWord (.flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst)) [(23, 9)] >>> 3 := by
          rw [extractBitRanges_singleton, extractBitRanges_singleton]
          apply Nat.eq_of_testBit_eq; intro i
          simp only [Nat.testBit_shiftRight, Nat.testBit_and, testBit_pow2_sub_one]
          by_cases hi6 : i < 6
          · have hi9 : 3 + i < 9 := by omega
            have hadd : 23 + (3 + i) = 26 + i := by omega
            simp [hi6, hi9, hadd]
          · have hi9f : ¬ (3 + i < 9) := by omega
            simp [hi6, hi9f]
        rw [heq] at hm; rw [hm] at h26; revert h26; decide
      have f0 : extractBitRanges (encodeWord (.flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst)) [(18, 7)] = op := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 18 7 _ (by omega) (by omega),
            extract_insert_d _ 55 1 18 7 _ (by omega) (by omega),
            extract_insert_d _ 48 7 18 7 _ (by omega) (by omega),
            extract_insert_d _ 40 8 18 7 _ (by omega) (by omega),
            extract_insert_d _ 32 8 18 7 _ (by omega) (by omega),
            extract_insert_d _ 17 1 18 7 _ (by omega) (by omega),
            extract_insert_d _ 25 1 18 7 _ (by omega) (by omega),
            extract_insert_d _ 16 1 18 7 _ (by omega) (by omega),
            extract_insert_d _ 13 1 18 7 _ (by omega) (by omega),
            extract_insert_d _ 0 13 18 7 _ (by omega) (by omega),
            extract_insert_d _ 14 2 18 7 _ (by omega) (by omega),
            extract_insert_s _ 18 7 op (by omega) hop]
      have f1 : extractBitRanges (encodeWord (.flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst)) [(14, 2)] = seg := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 14 2 _ (by omega) (by omega),
            extract_insert_d _ 55 1 14 2 _ (by omega) (by omega),
            extract_insert_d _ 48 7 14 2 _ (by omega) (by omega),
            extract_insert_d _ 40 8 14 2 _ (by omega) (by omega),
            extract_insert_d _ 32 8 14 2 _ (by omega) (by omega),
            extract_insert_d _ 17 1 14 2 _ (by omega) (by omega),
            extract_insert_d _ 25 1 14 2 _ (by omega) (by omega),
            extract_insert_d _ 16 1 14 2 _ (by omega) (by omega),
            extract_insert_d _ 13 1 14 2 _ (by omega) (by omega),
            extract_insert_d _ 0 13 14 2 _ (by omega) (by omega),
            extract_insert_s _ 14 2 seg (by omega) hsegLt]
      have f2 : extractBitRanges (encodeWord (.flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst)) [(0, 13)] = offset := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 0 13 _ (by omega) (by omega),
            extract_insert_d _ 55 1 0 13 _ (by omega) (by omega),
            extract_insert_d _ 48 7 0 13 _ (by omega) (by omega),
            extract_insert_d _ 40 8 0 13 _ (by omega) (by omega),
            extract_insert_d _ 32 8 0 13 _ (by omega) (by omega),
            extract_insert_d _ 17 1 0 13 _ (by omega) (by omega),
            extract_insert_d _ 25 1 0 13 _ (by omega) (by omega),
            extract_insert_d _ 16 1 0 13 _ (by omega) (by omega),
            extract_insert_d _ 13 1 0 13 _ (by omega) (by omega),
            extract_insert_s _ 0 13 offset (by omega) hoff]
      have f3 : extractBitRanges (encodeWord (.flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst)) [(13, 1)] = sve := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 13 1 _ (by omega) (by omega),
            extract_insert_d _ 55 1 13 1 _ (by omega) (by omega),
            extract_insert_d _ 48 7 13 1 _ (by omega) (by omega),
            extract_insert_d _ 40 8 13 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 13 1 _ (by omega) (by omega),
            extract_insert_d _ 17 1 13 1 _ (by omega) (by omega),
            extract_insert_d _ 25 1 13 1 _ (by omega) (by omega),
            extract_insert_d _ 16 1 13 1 _ (by omega) (by omega),
            extract_insert_s _ 13 1 sve (by omega) hsve]
      have f4 : extractBitRanges (encodeWord (.flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst)) [(16, 1)] = sc0 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 16 1 _ (by omega) (by omega),
            extract_insert_d _ 55 1 16 1 _ (by omega) (by omega),
            extract_insert_d _ 48 7 16 1 _ (by omega) (by omega),
            extract_insert_d _ 40 8 16 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 16 1 _ (by omega) (by omega),
            extract_insert_d _ 17 1 16 1 _ (by omega) (by omega),
            extract_insert_d _ 25 1 16 1 _ (by omega) (by omega),
            extract_insert_s _ 16 1 sc0 (by omega) hsc0]
      have f5 : extractBitRanges (encodeWord (.flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst)) [(25, 1)] = sc1 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 25 1 _ (by omega) (by omega),
            extract_insert_d _ 55 1 25 1 _ (by omega) (by omega),
            extract_insert_d _ 48 7 25 1 _ (by omega) (by omega),
            extract_insert_d _ 40 8 25 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 25 1 _ (by omega) (by omega),
            extract_insert_d _ 17 1 25 1 _ (by omega) (by omega),
            extract_insert_s _ 25 1 sc1 (by omega) hsc1]
      have f6 : extractBitRanges (encodeWord (.flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst)) [(17, 1)] = nt := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 17 1 _ (by omega) (by omega),
            extract_insert_d _ 55 1 17 1 _ (by omega) (by omega),
            extract_insert_d _ 48 7 17 1 _ (by omega) (by omega),
            extract_insert_d _ 40 8 17 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 17 1 _ (by omega) (by omega),
            extract_insert_s _ 17 1 nt (by omega) hnt]
      have f7 : extractBitRanges (encodeWord (.flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst)) [(32, 8)] = addr_ := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 32 8 _ (by omega) (by omega),
            extract_insert_d _ 55 1 32 8 _ (by omega) (by omega),
            extract_insert_d _ 48 7 32 8 _ (by omega) (by omega),
            extract_insert_d _ 40 8 32 8 _ (by omega) (by omega),
            extract_insert_s _ 32 8 addr_ (by omega) haddr]
      have f8 : extractBitRanges (encodeWord (.flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst)) [(40, 8)] = data := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 40 8 _ (by omega) (by omega),
            extract_insert_d _ 55 1 40 8 _ (by omega) (by omega),
            extract_insert_d _ 48 7 40 8 _ (by omega) (by omega),
            extract_insert_s _ 40 8 data (by omega) hdata]
      have f9 : extractBitRanges (encodeWord (.flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst)) [(48, 7)] = saddr := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 48 7 _ (by omega) (by omega),
            extract_insert_d _ 55 1 48 7 _ (by omega) (by omega),
            extract_insert_s _ 48 7 saddr (by omega) hsaddr]
      have f10 : extractBitRanges (encodeWord (.flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst)) [(55, 1)] = acc := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 55 1 _ (by omega) (by omega),
            extract_insert_s _ 55 1 acc (by omega) hacc]
      have f11 : extractBitRanges (encodeWord (.flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst)) [(56, 8)] = vdst := by
        unfold encodeWord
        rw [extract_insert_s _ 56 8 vdst (by omega) hvdst]
      have h23b : (extractBitRanges (encodeWord (.flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst)) [(23, 9)] == 0x1A7) = false :=
        beq_false_of_ne h23
      unfold encodeWord at h31 h30 h23b h26 f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 f10 f11
      dsimp only at h31 h30 h23b h26 f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 f10 f11 ⊢
      simp [h31, h30, h23b, h26, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11]
      simp [hseg]

private theorem encodeBytes32_sound (w : Cdna3DecodedWord) (q : UInt64)
    (hsz4 : w.byteSize = 4) (hq : w.encodeWord = q) (hq32 : q.toNat < 2 ^ 32)
    (hnot64 : (extractBitRanges q [(31, 1)] == 1 && extractBitRanges q [(30, 2)] != 2) = false)
    (hdec : decodeWord q = some w) :
    decodeBytes w.encodeBytes = some w := by
  have hbs : w.encodeBytes = encodeU32LE (UInt32.ofNat (q.toNat &&& 0xFFFFFFFF)) := by
    unfold encodeBytes; rw [hsz4, hq]; rfl
  have hszBs : w.encodeBytes.size = 4 := by
    rw [hbs]; unfold encodeU32LE; simp [ByteArray.size]
  unfold decodeBytes
  simp only [hszBs, show ¬ (4 < 4) by decide, ↓reduceIte]
  rw [hbs, Rdna3DecodedWord.decodeU32LE_encodeWord_32 q hq32]
  have his64 : (extractBitRanges q [(31, 1)] == 1 && extractBitRanges q [(30, 2)] != 2 &&
      (extractBitRanges q [(23, 9)] == 0x1A7 || extractBitRanges q [(26, 6)] == 0x30 ||
       extractBitRanges q [(26, 6)] == 0x34 || extractBitRanges q [(26, 6)] == 0x36 ||
       extractBitRanges q [(26, 6)] == 0x37 || extractBitRanges q [(26, 6)] == 0x38)) = false := by
    rw [hnot64]; rfl
  rw [his64]
  simpa using hdec

private theorem encodeBytes64_sound (w : Cdna3DecodedWord) (q : UInt64)
    (hsz8 : w.byteSize = 8) (hq : w.encodeWord = q)
    (his64q : (extractBitRanges q [(31, 1)] == 1 && extractBitRanges q [(30, 2)] != 2 &&
      (extractBitRanges q [(23, 9)] == 0x1A7 || extractBitRanges q [(26, 6)] == 0x30 ||
       extractBitRanges q [(26, 6)] == 0x34 || extractBitRanges q [(26, 6)] == 0x36 ||
       extractBitRanges q [(26, 6)] == 0x37 || extractBitRanges q [(26, 6)] == 0x38)) = true)
    (hdec : decodeWord q = some w) :
    decodeBytes w.encodeBytes = some w := by
  have hbs : w.encodeBytes = encodeU64LE q := by
    unfold encodeBytes; rw [hsz8, hq]; rfl
  have hszBs : w.encodeBytes.size = 8 := by
    rw [hbs]; unfold encodeU64LE; simp [ByteArray.size]
  unfold decodeBytes
  simp only [hszBs, show ¬ (8 < 4) by decide, show ¬ (8 < 8) by decide, ↓reduceIte]
  rw [hbs, Rdna3DecodedWord.decodeU32LE_encodeU64LE_0, decodeU64LE_encodeU64LE]
  have h31 := extract_mask32_lo_eq q [(31, 1)] (by intro r hr; simp at hr; subst hr; omega)
  have h30 := extract_mask32_lo_eq q [(30, 2)] (by intro r hr; simp at hr; subst hr; omega)
  have h23 := extract_mask32_lo_eq q [(23, 9)] (by intro r hr; simp at hr; subst hr; omega)
  have h26 := extract_mask32_lo_eq q [(26, 6)] (by intro r hr; simp at hr; subst hr; omega)
  rw [h31, h30, h23, h26, his64q]
  simpa using hdec

theorem decodeBytes_encodeBytes (w : Cdna3DecodedWord) (hwf : w.WellFormed) :
    decodeBytes w.encodeBytes = some w := by
  have hdec := decodeWord_encodeWord w hwf
  cases w with
  | sop1 op sdst ssrc0 =>
      refine encodeBytes32_sound (.sop1 op sdst ssrc0) _ rfl rfl ?_ ?_ hdec
      · unfold encodeWord
        exact Rdna3DecodedWord.insert_preserves_lt32 _ 0 8 _
          (Rdna3DecodedWord.insert_preserves_lt32 _ 16 7 _
            (Rdna3DecodedWord.insert_preserves_lt32 _ 8 8 _ (by decide) (by omega)) (by omega)) (by omega)
      · have h30 : extractBitRanges (encodeWord (.sop1 op sdst ssrc0)) [(30, 2)] = 2 := by
          unfold encodeWord
          rw [extract_insert_d _ 0 8 30 2 _ (by omega) (by omega),
              extract_insert_d _ 16 7 30 2 _ (by omega) (by omega),
              extract_insert_d _ 8 8 30 2 _ (by omega) (by omega)]; decide
        simp [h30]
  | sop2 op sdst ssrc1 ssrc0 =>
      refine encodeBytes32_sound (.sop2 op sdst ssrc1 ssrc0) _ rfl rfl ?_ ?_ hdec
      · unfold encodeWord
        exact Rdna3DecodedWord.insert_preserves_lt32 _ 0 8 _
          (Rdna3DecodedWord.insert_preserves_lt32 _ 8 8 _
            (Rdna3DecodedWord.insert_preserves_lt32 _ 16 7 _
              (Rdna3DecodedWord.insert_preserves_lt32 _ 23 7 _ (by decide) (by omega)) (by omega)) (by omega)) (by omega)
      · have h30 : extractBitRanges (encodeWord (.sop2 op sdst ssrc1 ssrc0)) [(30, 2)] = 2 := by
          unfold encodeWord
          rw [extract_insert_d _ 0 8 30 2 _ (by omega) (by omega),
              extract_insert_d _ 8 8 30 2 _ (by omega) (by omega),
              extract_insert_d _ 16 7 30 2 _ (by omega) (by omega),
              extract_insert_d _ 23 7 30 2 _ (by omega) (by omega)]; decide
        simp [h30]
  | sopk op sdst simm16 =>
      refine encodeBytes32_sound (.sopk op sdst simm16) _ rfl rfl ?_ ?_ hdec
      · unfold encodeWord
        exact Rdna3DecodedWord.insert_preserves_lt32 _ 0 16 _
          (Rdna3DecodedWord.insert_preserves_lt32 _ 16 7 _
            (Rdna3DecodedWord.insert_preserves_lt32 _ 23 5 _ (by decide) (by omega)) (by omega)) (by omega)
      · have h30 : extractBitRanges (encodeWord (.sopk op sdst simm16)) [(30, 2)] = 2 := by
          unfold encodeWord
          rw [extract_insert_d _ 0 16 30 2 _ (by omega) (by omega),
              extract_insert_d _ 16 7 30 2 _ (by omega) (by omega),
              extract_insert_d _ 23 5 30 2 _ (by omega) (by omega)]; decide
        simp [h30]
  | sopc op ssrc1 ssrc0 =>
      refine encodeBytes32_sound (.sopc op ssrc1 ssrc0) _ rfl rfl ?_ ?_ hdec
      · unfold encodeWord
        exact Rdna3DecodedWord.insert_preserves_lt32 _ 0 8 _
          (Rdna3DecodedWord.insert_preserves_lt32 _ 8 8 _
            (Rdna3DecodedWord.insert_preserves_lt32 _ 16 7 _ (by decide) (by omega)) (by omega)) (by omega)
      · have h30 : extractBitRanges (encodeWord (.sopc op ssrc1 ssrc0)) [(30, 2)] = 2 := by
          unfold encodeWord
          rw [extract_insert_d _ 0 8 30 2 _ (by omega) (by omega),
              extract_insert_d _ 8 8 30 2 _ (by omega) (by omega),
              extract_insert_d _ 16 7 30 2 _ (by omega) (by omega)]; decide
        simp [h30]
  | sopp op simm16 =>
      refine encodeBytes32_sound (.sopp op simm16) _ rfl rfl ?_ ?_ hdec
      · unfold encodeWord
        exact Rdna3DecodedWord.insert_preserves_lt32 _ 0 16 _
          (Rdna3DecodedWord.insert_preserves_lt32 _ 16 7 _ (by decide) (by omega)) (by omega)
      · have h30 : extractBitRanges (encodeWord (.sopp op simm16)) [(30, 2)] = 2 := by
          unfold encodeWord
          rw [extract_insert_d _ 0 16 30 2 _ (by omega) (by omega),
              extract_insert_d _ 16 7 30 2 _ (by omega) (by omega)]; decide
        simp [h30]
  | vop1 op vdst src0 =>
      refine encodeBytes32_sound (.vop1 op vdst src0) _ rfl rfl ?_ ?_ hdec
      · unfold encodeWord
        exact Rdna3DecodedWord.insert_preserves_lt32 _ 0 9 _
          (Rdna3DecodedWord.insert_preserves_lt32 _ 17 8 _
            (Rdna3DecodedWord.insert_preserves_lt32 _ 9 8 _ (by decide) (by omega)) (by omega)) (by omega)
      · have h31 : extractBitRanges (encodeWord (.vop1 op vdst src0)) [(31, 1)] = 0 := by
          unfold encodeWord
          rw [extract_insert_d _ 0 9 31 1 _ (by omega) (by omega),
              extract_insert_d _ 17 8 31 1 _ (by omega) (by omega),
              extract_insert_d _ 9 8 31 1 _ (by omega) (by omega)]; decide
        simp [h31]
  | vop2 op vdst vsrc1 src0 =>
      refine encodeBytes32_sound (.vop2 op vdst vsrc1 src0) _ rfl rfl ?_ ?_ hdec
      · unfold encodeWord
        exact Rdna3DecodedWord.insert_preserves_lt32 _ 0 9 _
          (Rdna3DecodedWord.insert_preserves_lt32 _ 9 8 _
            (Rdna3DecodedWord.insert_preserves_lt32 _ 17 8 _
              (Rdna3DecodedWord.insert_preserves_lt32 _ 25 6 _ (by decide) (by omega)) (by omega)) (by omega)) (by omega)
      · have h31 : extractBitRanges (encodeWord (.vop2 op vdst vsrc1 src0)) [(31, 1)] = 0 := by
          unfold encodeWord
          rw [extract_insert_d _ 0 9 31 1 _ (by omega) (by omega),
              extract_insert_d _ 9 8 31 1 _ (by omega) (by omega),
              extract_insert_d _ 17 8 31 1 _ (by omega) (by omega),
              extract_insert_d _ 25 6 31 1 _ (by omega) (by omega)]; decide
        simp [h31]
  | smem op sbase sdata soffsetEn nv glc imm offset soffset =>
      refine encodeBytes64_sound (.smem op sbase sdata soffsetEn nv glc imm offset soffset) _ rfl rfl ?_ hdec
      have h31 : extractBitRanges (encodeWord (.smem op sbase sdata soffsetEn nv glc imm offset soffset)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 31 1 _ (by omega) (by omega), extract_insert_d _ 32 21 31 1 _ (by omega) (by omega),
            extract_insert_d _ 17 1 31 1 _ (by omega) (by omega), extract_insert_d _ 16 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 15 1 31 1 _ (by omega) (by omega), extract_insert_d _ 14 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 6 7 31 1 _ (by omega) (by omega), extract_insert_d _ 0 6 31 1 _ (by omega) (by omega),
            extract_insert_d _ 18 8 31 1 _ (by omega) (by omega)]; decide
      have h30 : extractBitRanges (encodeWord (.smem op sbase sdata soffsetEn nv glc imm offset soffset)) [(30, 2)] = 3 := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 30 2 _ (by omega) (by omega), extract_insert_d _ 32 21 30 2 _ (by omega) (by omega),
            extract_insert_d _ 17 1 30 2 _ (by omega) (by omega), extract_insert_d _ 16 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 15 1 30 2 _ (by omega) (by omega), extract_insert_d _ 14 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 6 7 30 2 _ (by omega) (by omega), extract_insert_d _ 0 6 30 2 _ (by omega) (by omega),
            extract_insert_d _ 18 8 30 2 _ (by omega) (by omega)]; decide
      have h26 : extractBitRanges (encodeWord (.smem op sbase sdata soffsetEn nv glc imm offset soffset)) [(26, 6)] = 0x30 := by
        unfold encodeWord
        rw [extract_insert_d _ 57 7 26 6 _ (by omega) (by omega), extract_insert_d _ 32 21 26 6 _ (by omega) (by omega),
            extract_insert_d _ 17 1 26 6 _ (by omega) (by omega), extract_insert_d _ 16 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 15 1 26 6 _ (by omega) (by omega), extract_insert_d _ 14 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 6 7 26 6 _ (by omega) (by omega), extract_insert_d _ 0 6 26 6 _ (by omega) (by omega),
            extract_insert_d _ 18 8 26 6 _ (by omega) (by omega)]; decide
      simp [h31, h30, h26]
  | vop3 op vdst abs opSel clamp src0 src1 src2 omod neg =>
      refine encodeBytes64_sound (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg) _ rfl rfl ?_ hdec
      have h31 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 31 1 _ (by omega) (by omega), extract_insert_d _ 59 2 31 1 _ (by omega) (by omega),
            extract_insert_d _ 50 9 31 1 _ (by omega) (by omega), extract_insert_d _ 41 9 31 1 _ (by omega) (by omega),
            extract_insert_d _ 32 9 31 1 _ (by omega) (by omega), extract_insert_d _ 15 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 11 4 31 1 _ (by omega) (by omega), extract_insert_d _ 8 3 31 1 _ (by omega) (by omega),
            extract_insert_d _ 0 8 31 1 _ (by omega) (by omega), extract_insert_d _ 16 10 31 1 _ (by omega) (by omega)]; decide
      have h30 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(30, 2)] = 3 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 30 2 _ (by omega) (by omega), extract_insert_d _ 59 2 30 2 _ (by omega) (by omega),
            extract_insert_d _ 50 9 30 2 _ (by omega) (by omega), extract_insert_d _ 41 9 30 2 _ (by omega) (by omega),
            extract_insert_d _ 32 9 30 2 _ (by omega) (by omega), extract_insert_d _ 15 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 11 4 30 2 _ (by omega) (by omega), extract_insert_d _ 8 3 30 2 _ (by omega) (by omega),
            extract_insert_d _ 0 8 30 2 _ (by omega) (by omega), extract_insert_d _ 16 10 30 2 _ (by omega) (by omega)]; decide
      have h26 : extractBitRanges (encodeWord (.vop3 op vdst abs opSel clamp src0 src1 src2 omod neg)) [(26, 6)] = 0x34 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 26 6 _ (by omega) (by omega), extract_insert_d _ 59 2 26 6 _ (by omega) (by omega),
            extract_insert_d _ 50 9 26 6 _ (by omega) (by omega), extract_insert_d _ 41 9 26 6 _ (by omega) (by omega),
            extract_insert_d _ 32 9 26 6 _ (by omega) (by omega), extract_insert_d _ 15 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 11 4 26 6 _ (by omega) (by omega), extract_insert_d _ 8 3 26 6 _ (by omega) (by omega),
            extract_insert_d _ 0 8 26 6 _ (by omega) (by omega), extract_insert_d _ 16 10 26 6 _ (by omega) (by omega)]; decide
      simp [h31, h30, h26]
  | vop3pMfma op vdst cbsz abid accCd src0 src1 src2 acc blgp =>
      refine encodeBytes64_sound (.vop3pMfma op vdst cbsz abid accCd src0 src1 src2 acc blgp) _ rfl rfl ?_ hdec
      have h31 : extractBitRanges (encodeWord (.vop3pMfma op vdst cbsz abid accCd src0 src1 src2 acc blgp)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 31 1 _ (by omega) (by omega), extract_insert_d _ 59 2 31 1 _ (by omega) (by omega),
            extract_insert_d _ 50 9 31 1 _ (by omega) (by omega), extract_insert_d _ 41 9 31 1 _ (by omega) (by omega),
            extract_insert_d _ 32 9 31 1 _ (by omega) (by omega), extract_insert_d _ 15 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 11 4 31 1 _ (by omega) (by omega), extract_insert_d _ 8 3 31 1 _ (by omega) (by omega),
            extract_insert_d _ 0 8 31 1 _ (by omega) (by omega), extract_insert_d _ 16 7 31 1 _ (by omega) (by omega)]; decide
      have h30 : extractBitRanges (encodeWord (.vop3pMfma op vdst cbsz abid accCd src0 src1 src2 acc blgp)) [(30, 2)] = 3 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 30 2 _ (by omega) (by omega), extract_insert_d _ 59 2 30 2 _ (by omega) (by omega),
            extract_insert_d _ 50 9 30 2 _ (by omega) (by omega), extract_insert_d _ 41 9 30 2 _ (by omega) (by omega),
            extract_insert_d _ 32 9 30 2 _ (by omega) (by omega), extract_insert_d _ 15 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 11 4 30 2 _ (by omega) (by omega), extract_insert_d _ 8 3 30 2 _ (by omega) (by omega),
            extract_insert_d _ 0 8 30 2 _ (by omega) (by omega), extract_insert_d _ 16 7 30 2 _ (by omega) (by omega)]; decide
      have h23 : extractBitRanges (encodeWord (.vop3pMfma op vdst cbsz abid accCd src0 src1 src2 acc blgp)) [(23, 9)] = 0x1A7 := by
        unfold encodeWord
        rw [extract_insert_d _ 61 3 23 9 _ (by omega) (by omega), extract_insert_d _ 59 2 23 9 _ (by omega) (by omega),
            extract_insert_d _ 50 9 23 9 _ (by omega) (by omega), extract_insert_d _ 41 9 23 9 _ (by omega) (by omega),
            extract_insert_d _ 32 9 23 9 _ (by omega) (by omega), extract_insert_d _ 15 1 23 9 _ (by omega) (by omega),
            extract_insert_d _ 11 4 23 9 _ (by omega) (by omega), extract_insert_d _ 8 3 23 9 _ (by omega) (by omega),
            extract_insert_d _ 0 8 23 9 _ (by omega) (by omega), extract_insert_d _ 16 7 23 9 _ (by omega) (by omega)]; decide
      simp [h31, h30, h23]
  | ds op gds acc offset0 offset1 addr_ data0 data1 vdst =>
      refine encodeBytes64_sound (.ds op gds acc offset0 offset1 addr_ data0 data1 vdst) _ rfl rfl ?_ hdec
      have h31 : extractBitRanges (encodeWord (.ds op gds acc offset0 offset1 addr_ data0 data1 vdst)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 31 1 _ (by omega) (by omega), extract_insert_d _ 48 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 40 8 31 1 _ (by omega) (by omega), extract_insert_d _ 32 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 8 8 31 1 _ (by omega) (by omega), extract_insert_d _ 0 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 25 1 31 1 _ (by omega) (by omega), extract_insert_d _ 16 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 17 8 31 1 _ (by omega) (by omega)]; decide
      have h30 : extractBitRanges (encodeWord (.ds op gds acc offset0 offset1 addr_ data0 data1 vdst)) [(30, 2)] = 3 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 30 2 _ (by omega) (by omega), extract_insert_d _ 48 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 40 8 30 2 _ (by omega) (by omega), extract_insert_d _ 32 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 8 8 30 2 _ (by omega) (by omega), extract_insert_d _ 0 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 25 1 30 2 _ (by omega) (by omega), extract_insert_d _ 16 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 17 8 30 2 _ (by omega) (by omega)]; decide
      have h26 : extractBitRanges (encodeWord (.ds op gds acc offset0 offset1 addr_ data0 data1 vdst)) [(26, 6)] = 0x36 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 26 6 _ (by omega) (by omega), extract_insert_d _ 48 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 40 8 26 6 _ (by omega) (by omega), extract_insert_d _ 32 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 8 8 26 6 _ (by omega) (by omega), extract_insert_d _ 0 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 25 1 26 6 _ (by omega) (by omega), extract_insert_d _ 16 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 17 8 26 6 _ (by omega) (by omega)]; decide
      simp [h31, h30, h26]
  | mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset =>
      refine encodeBytes64_sound (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset) _ rfl rfl ?_ hdec
      have h31 : extractBitRanges (encodeWord (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 31 1 _ (by omega) (by omega), extract_insert_d _ 55 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 48 5 31 1 _ (by omega) (by omega), extract_insert_d _ 40 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 31 1 _ (by omega) (by omega), extract_insert_d _ 17 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 16 1 31 1 _ (by omega) (by omega), extract_insert_d _ 15 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 14 1 31 1 _ (by omega) (by omega), extract_insert_d _ 13 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 12 1 31 1 _ (by omega) (by omega), extract_insert_d _ 0 12 31 1 _ (by omega) (by omega),
            extract_insert_d _ 18 7 31 1 _ (by omega) (by omega)]; decide
      have h30 : extractBitRanges (encodeWord (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset)) [(30, 2)] = 3 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 30 2 _ (by omega) (by omega), extract_insert_d _ 55 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 48 5 30 2 _ (by omega) (by omega), extract_insert_d _ 40 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 32 8 30 2 _ (by omega) (by omega), extract_insert_d _ 17 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 16 1 30 2 _ (by omega) (by omega), extract_insert_d _ 15 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 14 1 30 2 _ (by omega) (by omega), extract_insert_d _ 13 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 12 1 30 2 _ (by omega) (by omega), extract_insert_d _ 0 12 30 2 _ (by omega) (by omega),
            extract_insert_d _ 18 7 30 2 _ (by omega) (by omega)]; decide
      have h26 : extractBitRanges (encodeWord (.mubuf op offset offen idxen sc0 sc1 lds nt vaddr vdata srsrc acc soffset)) [(26, 6)] = 0x38 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 26 6 _ (by omega) (by omega), extract_insert_d _ 55 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 48 5 26 6 _ (by omega) (by omega), extract_insert_d _ 40 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 32 8 26 6 _ (by omega) (by omega), extract_insert_d _ 17 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 16 1 26 6 _ (by omega) (by omega), extract_insert_d _ 15 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 14 1 26 6 _ (by omega) (by omega), extract_insert_d _ 13 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 12 1 26 6 _ (by omega) (by omega), extract_insert_d _ 0 12 26 6 _ (by omega) (by omega),
            extract_insert_d _ 18 7 26 6 _ (by omega) (by omega)]; decide
      simp [h31, h30, h26]
  | flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst =>
      refine encodeBytes64_sound (.flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst) _ rfl rfl ?_ hdec
      have h31 : extractBitRanges (encodeWord (.flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst)) [(31, 1)] = 1 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 31 1 _ (by omega) (by omega), extract_insert_d _ 55 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 48 7 31 1 _ (by omega) (by omega), extract_insert_d _ 40 8 31 1 _ (by omega) (by omega),
            extract_insert_d _ 32 8 31 1 _ (by omega) (by omega), extract_insert_d _ 17 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 25 1 31 1 _ (by omega) (by omega), extract_insert_d _ 16 1 31 1 _ (by omega) (by omega),
            extract_insert_d _ 13 1 31 1 _ (by omega) (by omega), extract_insert_d _ 0 13 31 1 _ (by omega) (by omega),
            extract_insert_d _ 14 2 31 1 _ (by omega) (by omega), extract_insert_d _ 18 7 31 1 _ (by omega) (by omega)]; decide
      have h30 : extractBitRanges (encodeWord (.flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst)) [(30, 2)] = 3 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 30 2 _ (by omega) (by omega), extract_insert_d _ 55 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 48 7 30 2 _ (by omega) (by omega), extract_insert_d _ 40 8 30 2 _ (by omega) (by omega),
            extract_insert_d _ 32 8 30 2 _ (by omega) (by omega), extract_insert_d _ 17 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 25 1 30 2 _ (by omega) (by omega), extract_insert_d _ 16 1 30 2 _ (by omega) (by omega),
            extract_insert_d _ 13 1 30 2 _ (by omega) (by omega), extract_insert_d _ 0 13 30 2 _ (by omega) (by omega),
            extract_insert_d _ 14 2 30 2 _ (by omega) (by omega), extract_insert_d _ 18 7 30 2 _ (by omega) (by omega)]; decide
      have h26 : extractBitRanges (encodeWord (.flatGlbl op seg offset sve sc0 sc1 nt addr_ data saddr acc vdst)) [(26, 6)] = 0x37 := by
        unfold encodeWord
        rw [extract_insert_d _ 56 8 26 6 _ (by omega) (by omega), extract_insert_d _ 55 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 48 7 26 6 _ (by omega) (by omega), extract_insert_d _ 40 8 26 6 _ (by omega) (by omega),
            extract_insert_d _ 32 8 26 6 _ (by omega) (by omega), extract_insert_d _ 17 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 25 1 26 6 _ (by omega) (by omega), extract_insert_d _ 16 1 26 6 _ (by omega) (by omega),
            extract_insert_d _ 13 1 26 6 _ (by omega) (by omega), extract_insert_d _ 0 13 26 6 _ (by omega) (by omega),
            extract_insert_d _ 14 2 26 6 _ (by omega) (by omega), extract_insert_d _ 18 7 26 6 _ (by omega) (by omega)]; decide
      simp [h31, h30, h26]

end Cdna3DecodedWord

/-! ## 7. CDNA3 (`gfx942`) `Cdna3Instr` Lowering & Encode-Decode Soundness -/

/-- Official CDNA3 (`gfx942`) `VOP3P_MFMA` opcode table (`specs/amdgpu/cdna3_isa_table.json`). -/
def cdna3MfmaOpcode? : String → Option Nat
  | "v_mfma_f32_16x16x8_xf32" => some 62
  | "v_mfma_f32_32x32x4_xf32" => some 63
  | "v_mfma_f32_32x32x1_2b_f32" => some 64
  | "v_mfma_f32_16x16x1_4b_f32" => some 65
  | "v_mfma_f32_4x4x1_16b_f32" => some 66
  | "v_mfma_f32_32x32x2_f32" => some 68
  | "v_mfma_f32_16x16x4_f32" => some 69
  | "v_mfma_f32_32x32x4_2b_f16" => some 72
  | "v_mfma_f32_16x16x4_4b_f16" => some 73
  | "v_mfma_f32_4x4x4_16b_f16" => some 74
  | "v_mfma_f32_32x32x8_f16" => some 76
  | "v_mfma_f32_16x16x16_f16" => some 77
  | "v_mfma_i32_32x32x4_2b_i8" => some 80
  | "v_mfma_i32_16x16x4_4b_i8" => some 81
  | "v_mfma_i32_4x4x4_16b_i8" => some 82
  | "v_mfma_i32_32x32x16_i8" => some 86
  | "v_mfma_i32_16x16x32_i8" => some 87
  | "v_mfma_f32_32x32x4_2b_bf16" => some 93
  | "v_mfma_f32_16x16x4_4b_bf16" => some 94
  | "v_mfma_f32_4x4x4_16b_bf16" => some 95
  | "v_mfma_f32_32x32x8_bf16" => some 96
  | "v_mfma_f32_16x16x16_bf16" => some 97
  | "v_mfma_f64_16x16x4_f64" => some 110
  | "v_mfma_f64_4x4x4_4b_f64" => some 111
  | "v_mfma_f32_16x16x32_bf8_bf8" => some 112
  | "v_mfma_f32_16x16x32_bf8_fp8" => some 113
  | "v_mfma_f32_16x16x32_fp8_bf8" => some 114
  | "v_mfma_f32_16x16x32_fp8_fp8" => some 115
  | "v_mfma_f32_32x32x16_bf8_bf8" => some 116
  | "v_mfma_f32_32x32x16_bf8_fp8" => some 117
  | "v_mfma_f32_32x32x16_fp8_bf8" => some 118
  | "v_mfma_f32_32x32x16_fp8_fp8" => some 119
  | _ => none

theorem cdna3MfmaOpcode_lt {m : String} {op : Nat} (h : cdna3MfmaOpcode? m = some op) :
    op < 128 := by
  unfold cdna3MfmaOpcode? at h
  split at h <;> cases h <;> omega

private theorem cdna3WaitcntSimm16_lt65536 (vm lgkm : Nat) :
    encodeWaitcntSimm16 vm lgkm 7 < 65536 := by
  unfold encodeWaitcntSimm16
  have hvm4 : (if vm ≥ 63 then 63 else vm) &&& 0xF < 2 ^ 16 := by
    have := Nat.and_le_right (n := if vm ≥ 63 then 63 else vm) (m := 0xF); omega
  have hexp : (if 7 ≥ 7 then 7 else 7) <<< 4 < 2 ^ 16 := by decide
  have hlg : (if lgkm ≥ 15 then 15 else lgkm) <<< 8 < 2 ^ 16 := by
    by_cases h : lgkm ≥ 15 <;> simp [h, Nat.shiftLeft_eq] <;> omega
  have hvmhi : (((if vm ≥ 63 then 63 else vm) >>> 4) &&& 0x3) <<< 14 < 2 ^ 16 := by
    have h3 := Nat.and_le_right (n := (if vm ≥ 63 then 63 else vm) >>> 4) (m := 0x3)
    rw [Nat.shiftLeft_eq]; omega
  exact Nat.or_lt_two_pow (Nat.or_lt_two_pow (Nat.or_lt_two_pow hvm4 hexp) hlg) hvmhi

private theorem and_0xFFF_lt_4096 (x : Nat) : x &&& 0xFFF < 4096 := by
  have h := Nat.and_le_right (n := x) (m := 0xFFF)
  omega

/-- Pure specification-faithful lowering from `Cdna3Instr` to CDNA3 (`gfx942`) word, matching
`OpLeanTool.AmdgpuCoEmitter.encodeCdna3Instr` field-for-field. -/
def lowerCdna3InstrCdna3 (pc : Nat) (targetPc? : Option Nat) :
    Cdna3Instr → Option Cdna3DecodedWord
  | .vWmma .. | .sWaitcntVscnt _ | .sWaitcntDepctr _ | .vNop => none
  | .bufferLoad w vdata vaddr srsrc soffset =>
      let op := match w with | .b32 => 20 | .b64 => 21 | .b128 => 23
      let acc := if vdata.kind == .agpr then 1 else 0
      some (.mubuf op 0 1 0 0 0 0 0 vaddr vdata.base (srsrc >>> 2) acc soffset)
  | .bufferLoadLds w vaddr srsrc soffset _ =>
      let op := match w with | .b32 => 20 | .b64 => 21 | .b128 => 23
      some (.mubuf op 0 1 0 0 0 1 0 vaddr 0 (srsrc >>> 2) 0 soffset)
  | .bufferStore w vdata vaddr srsrc soffset =>
      let op := match w with | .b32 => 28 | .b64 => 29 | .b128 => 31
      let acc := if vdata.kind == .agpr then 1 else 0
      some (.mubuf op 0 1 0 0 0 0 0 vaddr vdata.base (srsrc >>> 2) acc soffset)
  | .globalLoad w vdst vaddr saddr offset =>
      let op := match w with | .b32 => 20 | .b64 => 21 | .b128 => 23
      let acc := if vdst.kind == .agpr then 1 else 0
      some (.flatGlbl op 2 (offset &&& 0x1FFF) 0 0 0 0 vaddr 0 saddr acc vdst.base)
  | .globalStore w vsrc vaddr saddr offset =>
      let op := match w with | .b32 => 28 | .b64 => 29 | .b128 => 31
      let acc := if vsrc.kind == .agpr then 1 else 0
      some (.flatGlbl op 2 (offset &&& 0x1FFF) 0 0 0 0 vaddr vsrc.base saddr acc 0)
  | .sLoad count sdst sbase offset =>
      some (.smem (smemCountToOp count) (sbase >>> 1) sdst 0 0 0 1 offset 0x7F)
  | .dsRead w vdst addr_ offset =>
      let op := match w with | .b32 => 54 | .b64 => 118 | .b128 => 255
      let acc := if vdst.kind == .agpr then 1 else 0
      some (.ds op 0 acc (offset &&& 0xFF) ((offset >>> 8) &&& 0xFF) addr_ 0 0 vdst.base)
  | .dsWrite w addr_ src offset =>
      let op := match w with | .b32 => 13 | .b64 => 77 | .b128 => 223
      let acc := if src.kind == .agpr then 1 else 0
      some (.ds op 0 acc (offset &&& 0xFF) ((offset >>> 8) &&& 0xFF) addr_ src.base 0 0)
  | .dsSwizzle vdst addr_ offset =>
      let acc := if vdst.kind == .agpr then 1 else 0
      some (.ds 61 0 acc (offset &&& 0xFF) ((offset >>> 8) &&& 0xFF) addr_ 0 0 vdst.base)
  | .vMfma m vdst srcA srcB accSrc =>
      (cdna3MfmaOpcode? m).map fun op =>
        let accCd := if vdst.kind == .agpr then 1 else 0
        let accAb := (if srcA.kind == .agpr then 1 else 0) ||| (if srcB.kind == .agpr then 2 else 0)
        .vop3pMfma op vdst.base 0 0 accCd
          (encodeSrc512Spec srcA) (encodeSrc512Spec srcB) (encodeSrc512Spec accSrc) accAb 0
  | .vAlu op dst srcs =>
      let s0 := encodeSrc512Spec (srcs[0]?.getD (GRegSpan.v 0))
      let s1 := srcs[1]?.getD (GRegSpan.v 0)
      let s2 := srcs[2]?.getD (GRegSpan.v 0)
      match op with
      | .mov => some (.vop1 1 dst.base s0)
      | .exp => some (.vop1 32 dst.base s0)
      | .frcp => some (.vop1 34 dst.base s0)
      | .add => some (.vop2 52 dst.base s1.base s0)
      | .fadd => some (.vop2 1 dst.base s1.base s0)
      | .fsub => some (.vop2 2 dst.base s1.base s0)
      | .fmul => some (.vop2 5 dst.base s1.base s0)
      | .fmax => some (.vop2 11 dst.base s1.base s0)
      | .xor => some (.vop2 21 dst.base s1.base s0)
      | .and_ => some (.vop2 19 dst.base s1.base s0)
      | .shr => some (.vop2 16 dst.base s1.base s0)
      | .shl => some (.vop2 18 dst.base s1.base s0)
      | .mulLo => some (.vop3 645 dst.base 0 0 0 s0 (encodeSrc512Spec s1) 0 0 0)
      | .fma => some (.vop3 459 dst.base 0 0 0 s0 (encodeSrc512Spec s1) (encodeSrc512Spec s2) 0 0)
      | .perm => some (.vop3 493 dst.base 0 0 0 s0 (encodeSrc512Spec s1) (encodeSrc512Spec s2) 0 0)
      | .lshlAdd => some (.vop3 509 dst.base 0 0 0 s0 (encodeSrc512Spec s1) (encodeSrc512Spec s2) 0 0)
      | .madU24 => some (.vop3 451 dst.base 0 0 0 s0 (encodeSrc512Spec s1) (encodeSrc512Spec s2) 0 0)
  | .vAluOp op dst srcs =>
      let s0 := encodeValuSrcSpec (srcs[0]?.getD (.imm 0))
      let s1 := srcs[1]?.getD (.imm 0)
      let s2 := srcs[2]?.getD (.imm 0)
      let v1 := match s1 with | .reg r => r.base | .imm _ => 0
      match op with
      | .mov => some (.vop1 1 dst.base s0)
      | .exp => some (.vop1 32 dst.base s0)
      | .frcp => some (.vop1 34 dst.base s0)
      | .add => some (.vop2 52 dst.base v1 s0)
      | .fadd => some (.vop2 1 dst.base v1 s0)
      | .fsub => some (.vop2 2 dst.base v1 s0)
      | .fmul => some (.vop2 5 dst.base v1 s0)
      | .fmax => some (.vop2 11 dst.base v1 s0)
      | .xor => some (.vop2 21 dst.base v1 s0)
      | .and_ => some (.vop2 19 dst.base v1 s0)
      | .shr => some (.vop2 16 dst.base v1 s0)
      | .shl => some (.vop2 18 dst.base v1 s0)
      | .mulLo => some (.vop3 645 dst.base 0 0 0 s0 (encodeValuSrcSpec s1) 0 0 0)
      | .fma => some (.vop3 459 dst.base 0 0 0 s0 (encodeValuSrcSpec s1) (encodeValuSrcSpec s2) 0 0)
      | .perm => some (.vop3 493 dst.base 0 0 0 s0 (encodeValuSrcSpec s1) (encodeValuSrcSpec s2) 0 0)
      | .lshlAdd => some (.vop3 509 dst.base 0 0 0 s0 (encodeValuSrcSpec s1) (encodeValuSrcSpec s2) 0 0)
      | .madU24 => some (.vop3 451 dst.base 0 0 0 s0 (encodeValuSrcSpec s1) (encodeValuSrcSpec s2) 0 0)
  | .sMovB32 dst src0 => some (.sop1 0 dst src0)
  | .sMovkI32 dst imm16 => some (.sopk 0 dst (imm16 &&& 0xFFFF))
  | .sAddU32 dst src0 src1 => some (.sop2 0 dst src1 src0)
  | .sAddImm1U32 dst src0 => some (.sop2 0 dst 129 src0)
  | .sAddImmU32 dst src0 imm => some (.sop2 0 dst (128 + imm) src0)
  | .sSubU32 dst src0 src1 => some (.sop2 1 dst src1 src0)
  | .sMulI32 dst src0 src1 => some (.sop2 36 dst src1 src0)
  | .sLshlB32 dst src0 imm => some (.sop2 28 dst (128 + imm) src0)
  | .sCmpLtU32 src0 src1 => some (.sopc 10 src1 src0)
  | .sCmpLgZeroU32 src0 => some (.sopc 7 128 src0)
  | .sCbranchScc1 _ =>
      targetPc?.bind fun tp => (encodeBranchSimm16 pc tp).map fun simm => .sopp 5 simm
  | .sCbranchScc0 _ =>
      targetPc?.bind fun tp => (encodeBranchSimm16 pc tp).map fun simm => .sopp 4 simm
  | .sBranch _ =>
      targetPc?.bind fun tp => (encodeBranchSimm16 pc tp).map fun simm => .sopp 2 simm
  | .sWaitcnt vm lgkm => some (.sopp 12 (encodeWaitcntSimm16 vm lgkm 7))
  | .sBarrier => some (.sopp 10 0)
  | .sEndpgm => some (.sopp 1 0)
  | .sNop => some (.sopp 0 0)

/-- Hardware field-bounds precondition ensuring `lowerCdna3InstrCdna3` produces a well-formed
non-aliasing CDNA3 instruction word.

`s_load_dword{,x2,x4}`: `count ∈ {1, 2, 4}` (the only counts `smemCountToOp` encodes; any other
count would silently be encoded as `x4`), the destination tuple is aligned (`sdst % count = 0`:
even for `x2`, a multiple of 4 for `x4`, as the hardware and LLVM's `SReg_64`/`SReg_128` register
classes require) and lies in the general SGPRs (`sdst + count ≤ 102`), and `sbase` is even (the
`SBASE` field holds `sbase >>> 1`, so an odd base would silently be rounded down). -/
def Cdna3InstrCdna3Ok (pc : Nat) (targetPc? : Option Nat) : Cdna3Instr → Prop
  | .vWmma .. | .sWaitcntVscnt _ | .sWaitcntDepctr _ | .vNop => False
  | .bufferLoad _ vdata vaddr srsrc soffset =>
      vdata.base < 256 ∧ vaddr < 256 ∧ srsrc < 128 ∧ soffset < 256
  | .bufferLoadLds _ vaddr srsrc soffset _ =>
      vaddr < 256 ∧ srsrc < 128 ∧ soffset < 256
  | .bufferStore _ vdata vaddr srsrc soffset =>
      vdata.base < 256 ∧ vaddr < 256 ∧ srsrc < 128 ∧ soffset < 256
  | .globalLoad _ vdst vaddr saddr _ => vdst.base < 256 ∧ vaddr < 256 ∧ saddr < 128
  | .globalStore _ vsrc vaddr saddr _ => vsrc.base < 256 ∧ vaddr < 256 ∧ saddr < 128
  | .sLoad count sdst sbase offset =>
      sdst < 102 ∧ sbase < 102 ∧ offset < 2 ^ 20 ∧ (count = 1 ∨ count = 2 ∨ count = 4) ∧
      sdst + count ≤ 102 ∧ sdst % count = 0 ∧ sbase % 2 = 0
  | .dsRead _ vdst addr_ offset => vdst.base < 256 ∧ addr_ < 256 ∧ offset < 65536
  | .dsWrite _ addr_ src offset => addr_ < 256 ∧ src.base < 256 ∧ offset < 65536
  | .dsSwizzle vdst addr_ offset => vdst.base < 256 ∧ addr_ < 256 ∧ offset < 32768
  | .vMfma m vdst srcA srcB accSrc =>
      (cdna3MfmaOpcode? m).isSome ∧ vdst.base < 256 ∧
      GRegSpan512Ok srcA ∧ GRegSpan512Ok srcB ∧ GRegSpan512Ok accSrc
  | .vAlu op dst srcs =>
      dst.base < 256 ∧
      GRegSpan512Ok (srcs[0]?.getD (GRegSpan.v 0)) ∧
      (match op with
       | .mov | .exp | .frcp => True
       | .add | .xor | .and_ | .shr | .shl
       | .fadd | .fsub | .fmul | .fmax => (srcs[1]?.getD (GRegSpan.v 0)).base < 256
       | .mulLo => GRegSpan512Ok (srcs[1]?.getD (GRegSpan.v 0))
       | .fma | .perm | .lshlAdd | .madU24 =>
           GRegSpan512Ok (srcs[1]?.getD (GRegSpan.v 0)) ∧
           GRegSpan512Ok (srcs[2]?.getD (GRegSpan.v 0)))
  | .vAluOp op dst srcs =>
      dst.base < 256 ∧
      GValuSrcOk (srcs[0]?.getD (.imm 0)) ∧
      (match op with
       | .mov | .exp | .frcp => True
       | .add | .xor | .and_ | .shr | .shl
       | .fadd | .fsub | .fmul | .fmax => ValuVsrc1Ok (srcs[1]?.getD (.imm 0))
       | .mulLo => GValuSrcOk (srcs[1]?.getD (.imm 0))
       | .fma | .perm | .lshlAdd | .madU24 =>
           GValuSrcOk (srcs[1]?.getD (.imm 0)) ∧
           GValuSrcOk (srcs[2]?.getD (.imm 0)))
  | .sMovB32 dst src0 => dst < 102 ∧ src0 < 102
  | .sMovkI32 dst _ => dst < 102
  | .sAddU32 dst src0 src1 | .sSubU32 dst src0 src1 | .sMulI32 dst src0 src1 =>
      dst < 102 ∧ src0 < 102 ∧ src1 < 102
  | .sAddImm1U32 dst src0 => dst < 102 ∧ src0 < 102
  | .sAddImmU32 dst src0 imm | .sLshlB32 dst src0 imm => dst < 102 ∧ src0 < 102 ∧ imm ≤ 64
  | .sCmpLtU32 src0 src1 => src0 < 102 ∧ src1 < 102
  | .sCmpLgZeroU32 src0 => src0 < 102
  | .sCbranchScc1 _ | .sCbranchScc0 _ | .sBranch _ =>
      ∃ tp raw, targetPc? = some tp ∧ encodeBranchSimm16 pc tp = some raw
  | .sWaitcnt _ _ | .sBarrier | .sEndpgm | .sNop => True

theorem lowerCdna3InstrCdna3_wf (pc : Nat) (targetPc? : Option Nat) (ins : Cdna3Instr)
    (hok : Cdna3InstrCdna3Ok pc targetPc? ins) {w : Cdna3DecodedWord}
    (hl : lowerCdna3InstrCdna3 pc targetPc? ins = some w) : w.WellFormed := by
  cases ins with
  | vWmma _ _ _ _ _ => exact False.elim hok
  | sWaitcntVscnt _ => exact False.elim hok
  | sWaitcntDepctr _ => exact False.elim hok
  | vNop => exact False.elim hok
  | bufferLoad width vdata vaddr srsrc soffset =>
      obtain ⟨h1, h2, h3, h4⟩ := hok
      unfold lowerCdna3InstrCdna3 at hl
      injection hl with hw; subst hw
      cases width <;> cases hkind : (vdata.kind == .agpr) <;>
        simp [Cdna3DecodedWord.WellFormed] <;> omega
  | bufferLoadLds width vaddr srsrc soffset _ =>
      obtain ⟨h1, h2, h3⟩ := hok
      unfold lowerCdna3InstrCdna3 at hl
      injection hl with hw; subst hw
      cases width <;> simp [Cdna3DecodedWord.WellFormed] <;> omega
  | bufferStore width vdata vaddr srsrc soffset =>
      obtain ⟨h1, h2, h3, h4⟩ := hok
      unfold lowerCdna3InstrCdna3 at hl
      injection hl with hw; subst hw
      cases width <;> cases hkind : (vdata.kind == .agpr) <;>
        simp [Cdna3DecodedWord.WellFormed] <;> omega
  | globalLoad width vdst vaddr saddr offset =>
      obtain ⟨h1, h2, h3⟩ := hok
      unfold lowerCdna3InstrCdna3 at hl
      injection hl with hw; subst hw
      have ho := and_0x1FFF_lt_8192 offset
      cases width <;> cases hkind : (vdst.kind == .agpr) <;>
        simp [Cdna3DecodedWord.WellFormed] <;> omega
  | globalStore width vsrc vaddr saddr offset =>
      obtain ⟨h1, h2, h3⟩ := hok
      unfold lowerCdna3InstrCdna3 at hl
      injection hl with hw; subst hw
      have ho := and_0x1FFF_lt_8192 offset
      cases width <;> cases hkind : (vsrc.kind == .agpr) <;>
        simp [Cdna3DecodedWord.WellFormed] <;> omega
  | sLoad count sdst sbase offset =>
      obtain ⟨h1, h2, h3, -⟩ := hok
      simp only [lowerCdna3InstrCdna3] at hl
      injection hl with hw; subst hw
      have hop := smemCountToOp_lt256 count
      simp [Cdna3DecodedWord.WellFormed]; omega
  | dsRead width vdst addr_ offset =>
      obtain ⟨h1, h2, h3⟩ := hok
      unfold lowerCdna3InstrCdna3 at hl
      injection hl with hw; subst hw
      have ho0 := and_0xFF_lt_256 offset
      have ho1 := and_0xFF_lt_256 (offset >>> 8)
      cases width <;> cases hkind : (vdst.kind == .agpr) <;>
        simp [Cdna3DecodedWord.WellFormed] <;> omega
  | dsWrite width addr_ src offset =>
      obtain ⟨h1, h2, h3⟩ := hok
      unfold lowerCdna3InstrCdna3 at hl
      injection hl with hw; subst hw
      have ho0 := and_0xFF_lt_256 offset
      have ho1 := and_0xFF_lt_256 (offset >>> 8)
      cases width <;> cases hkind : (src.kind == .agpr) <;>
        simp [Cdna3DecodedWord.WellFormed] <;> omega
  | dsSwizzle vdst addr_ offset =>
      obtain ⟨h1, h2, h3⟩ := hok
      unfold lowerCdna3InstrCdna3 at hl
      injection hl with hw; subst hw
      have ho0 := and_0xFF_lt_256 offset
      have ho1 := and_0xFF_lt_256 (offset >>> 8)
      cases hkind : (vdst.kind == .agpr) <;>
        simp [Cdna3DecodedWord.WellFormed] <;> omega
  | vMfma m vdst srcA srcB accSrc =>
      obtain ⟨_, h1, hA, hB, hC⟩ := hok
      simp only [lowerCdna3InstrCdna3] at hl
      cases hm : cdna3MfmaOpcode? m with
      | none => rw [hm] at hl; simp at hl
      | some op =>
          rw [hm] at hl; simp only [Option.map_some] at hl
          injection hl with hw; subst hw
          have hop := cdna3MfmaOpcode_lt hm
          have hsA := encodeSrc512Spec_lt512 hA
          have hsB := encodeSrc512Spec_lt512 hB
          have hsC := encodeSrc512Spec_lt512 hC
          by_cases hcd : vdst.kind == .agpr <;> by_cases ha : srcA.kind == .agpr <;>
            by_cases hb : srcB.kind == .agpr <;>
            simp [Cdna3DecodedWord.WellFormed, hcd, ha, hb] <;> omega
  | vAlu op dst srcs =>
      obtain ⟨hd, hs0, hrest⟩ := hok
      have h0 := encodeSrc512Spec_lt512 hs0
      unfold lowerCdna3InstrCdna3 at hl
      cases op with
      | mov | exp | frcp =>
          injection hl with hw; subst hw
          simp [Cdna3DecodedWord.WellFormed]; omega
      | add | xor | and_ | shr | shl | fadd | fsub | fmul | fmax =>
          have h1 : (srcs[1]?.getD (GRegSpan.v 0)).base < 256 := hrest
          injection hl with hw; subst hw
          simp [Cdna3DecodedWord.WellFormed]; omega
      | mulLo =>
          have h1 := encodeSrc512Spec_lt512 hrest
          injection hl with hw; subst hw
          simp [Cdna3DecodedWord.WellFormed]; omega
      | fma | perm | lshlAdd | madU24 =>
          have h1 := encodeSrc512Spec_lt512 hrest.1
          have h2 := encodeSrc512Spec_lt512 hrest.2
          injection hl with hw; subst hw
          simp [Cdna3DecodedWord.WellFormed]; omega
  | vAluOp op dst srcs =>
      obtain ⟨hd, hs0, hrest⟩ := hok
      have h0 := encodeValuSrcSpec_lt512 hs0
      unfold lowerCdna3InstrCdna3 at hl
      cases op with
      | mov | exp | frcp =>
          injection hl with hw; subst hw
          simp [Cdna3DecodedWord.WellFormed]; omega
      | add | xor | and_ | shr | shl | fadd | fsub | fmul | fmax =>
          have h1 := valuVsrc1_lt256 hrest
          injection hl with hw; subst hw
          simp [Cdna3DecodedWord.WellFormed]; omega
      | mulLo =>
          have h1 := encodeValuSrcSpec_lt512 hrest
          injection hl with hw; subst hw
          simp [Cdna3DecodedWord.WellFormed]; omega
      | fma | perm | lshlAdd | madU24 =>
          have h1 := encodeValuSrcSpec_lt512 hrest.1
          have h2 := encodeValuSrcSpec_lt512 hrest.2
          injection hl with hw; subst hw
          simp [Cdna3DecodedWord.WellFormed]; omega
  | sMovB32 dst src0 =>
      obtain ⟨h1, h2⟩ := hok
      unfold lowerCdna3InstrCdna3 at hl; injection hl with hw; subst hw
      simp [Cdna3DecodedWord.WellFormed]; omega
  | sMovkI32 dst imm16 =>
      have hdst : dst < 102 := hok
      unfold lowerCdna3InstrCdna3 at hl; injection hl with hw; subst hw
      have hi := and_0xFFFF_lt_65536 imm16
      simp [Cdna3DecodedWord.WellFormed]; omega
  | sAddU32 dst src0 src1 | sSubU32 dst src0 src1 | sMulI32 dst src0 src1 =>
      obtain ⟨h1, h2, h3⟩ := hok
      unfold lowerCdna3InstrCdna3 at hl; injection hl with hw; subst hw
      simp [Cdna3DecodedWord.WellFormed]; omega
  | sAddImm1U32 dst src0 =>
      obtain ⟨h1, h2⟩ := hok
      unfold lowerCdna3InstrCdna3 at hl; injection hl with hw; subst hw
      simp [Cdna3DecodedWord.WellFormed]; omega
  | sAddImmU32 dst src0 imm | sLshlB32 dst src0 imm =>
      obtain ⟨h1, h2, h3⟩ := hok
      unfold lowerCdna3InstrCdna3 at hl; injection hl with hw; subst hw
      simp [Cdna3DecodedWord.WellFormed]; omega
  | sCmpLtU32 src0 src1 =>
      obtain ⟨h1, h2⟩ := hok
      unfold lowerCdna3InstrCdna3 at hl; injection hl with hw; subst hw
      simp [Cdna3DecodedWord.WellFormed]; omega
  | sCmpLgZeroU32 src0 =>
      have hs0 : src0 < 102 := hok
      unfold lowerCdna3InstrCdna3 at hl; injection hl with hw; subst hw
      simp [Cdna3DecodedWord.WellFormed]; omega
  | sCbranchScc1 _ | sCbranchScc0 _ | sBranch _ =>
      obtain ⟨tp, raw, htp, hbr⟩ := hok
      simp only [lowerCdna3InstrCdna3] at hl
      rw [htp] at hl; simp only [Option.bind_some] at hl
      rw [hbr] at hl; simp only [Option.map_some] at hl
      injection hl with hw; subst hw
      have hlt := branchSimm16_lt65536 hbr
      simp [Cdna3DecodedWord.WellFormed]; omega
  | sWaitcnt vm lgkm =>
      unfold lowerCdna3InstrCdna3 at hl; injection hl with hw; subst hw
      have hlt := cdna3WaitcntSimm16_lt65536 vm lgkm
      simp [Cdna3DecodedWord.WellFormed]; omega
  | sBarrier | sEndpgm | sNop =>
      unfold lowerCdna3InstrCdna3 at hl; injection hl with hw; subst hw
      simp [Cdna3DecodedWord.WellFormed]

/-- Instruction-level CDNA3 (`gfx942`) encode → decode soundness theorem for any well-formed
`Cdna3Instr`: encoding yields `bytes` whose little-endian binary decoding recovers `w` verbatim. -/
theorem cdna3_encode_decode_instr_sound (pc : Nat) (targetPc? : Option Nat) (ins : Cdna3Instr)
    (hok : Cdna3InstrCdna3Ok pc targetPc? ins) {w : Cdna3DecodedWord}
    (hl : lowerCdna3InstrCdna3 pc targetPc? ins = some w) :
    Cdna3DecodedWord.decodeBytes w.encodeBytes = some w :=
  Cdna3DecodedWord.decodeBytes_encodeBytes w (lowerCdna3InstrCdna3_wf pc targetPc? ins hok hl)

/-- Semantic field soundness: CDNA3 `s_waitcnt` lowers, encodes to 4 bytes, decodes back to `.sopp 12 simm`,
and recovers the exact hardware wait counters `(vm, lgkm, 7)`. -/
theorem cdna3_waitcnt_roundtrip (pc : Nat) (vm lgkm : Nat) (hvm : vm < gfx942.waitVmMax)
    (hlgkm : lgkm < gfx942.waitLgkmMax) :
    ∃ simm,
      lowerCdna3InstrCdna3 pc none (.sWaitcnt vm lgkm) = some (.sopp 12 simm) ∧
      Cdna3DecodedWord.decodeBytes (Cdna3DecodedWord.sopp 12 simm).encodeBytes = some (.sopp 12 simm) ∧
      decodeWaitcntSimm16 simm = (vm, lgkm, 7) := by
  refine ⟨encodeWaitcntSimm16 vm lgkm 7, rfl, ?_, decodeWaitcntSimm16_encode vm lgkm 7 hvm hlgkm (by omega)⟩
  exact cdna3_encode_decode_instr_sound pc none (.sWaitcnt vm lgkm) trivial rfl

/-- Semantic field soundness: CDNA3 `s_cbranch_scc1` recovers the exact byte target `tp`. -/
theorem cdna3_branch_roundtrip (pc tp raw : Nat)
    (henc : encodeBranchSimm16 pc tp = some raw) :
    lowerCdna3InstrCdna3 pc (some tp) (.sCbranchScc1 0) = some (.sopp 5 raw) ∧
    Cdna3DecodedWord.decodeBytes (Cdna3DecodedWord.sopp 5 raw).encodeBytes = some (.sopp 5 raw) ∧
    decodeBranchTarget pc raw = tp := by
  have hl : lowerCdna3InstrCdna3 pc (some tp) (.sCbranchScc1 0) = some (.sopp 5 raw) := by
    simp [lowerCdna3InstrCdna3, henc]
  have hdec := cdna3_encode_decode_instr_sound pc (some tp) (.sCbranchScc1 0)
    ⟨tp, raw, rfl, henc⟩ hl
  have htgt : decodeBranchTarget pc raw = tp := by
    by_cases hge : pc + 4 ≤ tp
    · exact decodeBranchTarget_encode_fwd pc tp raw hge henc
    · exact decodeBranchTarget_encode_bwd pc tp raw (by omega) henc
  exact ⟨hl, hdec, htgt⟩

/-! ## 8. Whole-Program Byte-Stream Encoding, Relocation & Decoding Soundness -/

private theorem extractBitRanges_single_lt2 (q : UInt64) (off : Nat) :
    extractBitRanges q [(off, 1)] < 2 := by
  rw [extractBitRanges_singleton]
  have hle := Nat.and_le_right (n := q.toNat >>> off) (m := 2 ^ 1 - 1)
  omega

private theorem bool_or_eq_false {a b : Bool} (h : (a || b) = false) : a = false ∧ b = false := by
  cases a <;> cases b <;> first | exact ⟨rfl, rfl⟩ | cases h

private theorem byteArray_mk_size (l : List UInt8) :
    (ByteArray.mk l.toArray).size = l.length := by
  simp [ByteArray.size]

private theorem byteArray_mk_get? (l : List UInt8) (i : Nat) (hi : i < l.length) :
    (ByteArray.mk l.toArray)[i]! = (l[i]?).getD 0 := by
  have hsz : i < (ByteArray.mk l.toArray).size := by rw [byteArray_mk_size]; exact hi
  rw [getElem!_pos (ByteArray.mk l.toArray) i hsz, List.getElem?_eq_getElem hi]
  rfl

private theorem decodeU32LE_mk_slice (pre slice post : List UInt8) (hlen : 4 ≤ slice.length) :
    decodeU32LE (ByteArray.mk (pre ++ slice ++ post).toArray) pre.length =
      decodeU32LE (ByteArray.mk slice.toArray) 0 := by
  unfold decodeU32LE
  have hsz1 : pre.length + 4 ≤ (ByteArray.mk (pre ++ slice ++ post).toArray).size := by
    rw [byteArray_mk_size, List.length_append, List.length_append]; omega
  have hsz2 : 0 + 4 ≤ (ByteArray.mk slice.toArray).size := by
    rw [byteArray_mk_size]; omega
  simp only [hsz1, hsz2, ↓reduceIte, Nat.zero_add]
  have hb : ∀ k : Nat, k < 4 →
      (ByteArray.mk (pre ++ slice ++ post).toArray)[pre.length + k]! =
        (ByteArray.mk slice.toArray)[k]! := by
    intro k hk
    have hltF : pre.length + k < (pre ++ slice ++ post).length := by
      simp only [List.length_append]; omega
    have hltS : k < slice.length := by omega
    rw [byteArray_mk_get? (pre ++ slice ++ post) (pre.length + k) hltF,
        byteArray_mk_get? slice k hltS,
        List.append_assoc,
        List.getElem?_append_right (Nat.le_add_right _ _),
        Nat.add_sub_cancel_left,
        List.getElem?_append_left hltS]
  have hb0 : (ByteArray.mk (pre ++ slice ++ post).toArray)[pre.length]! =
      (ByteArray.mk slice.toArray)[0]! := by
    simpa only [Nat.add_zero] using hb 0 (by decide)
  rw [hb0, hb 1 (by decide), hb 2 (by decide), hb 3 (by decide)]

private theorem decodeU64LE_mk_slice (pre slice post : List UInt8) (hlen : 8 ≤ slice.length) :
    decodeU64LE (ByteArray.mk (pre ++ slice ++ post).toArray) pre.length =
      decodeU64LE (ByteArray.mk slice.toArray) 0 := by
  unfold decodeU64LE
  have hsz1 : pre.length + 8 ≤ (ByteArray.mk (pre ++ slice ++ post).toArray).size := by
    rw [byteArray_mk_size, List.length_append, List.length_append]; omega
  have hsz2 : 0 + 8 ≤ (ByteArray.mk slice.toArray).size := by
    rw [byteArray_mk_size]; omega
  simp only [hsz1, hsz2, ↓reduceIte, Nat.zero_add]
  have hd0 := decodeU32LE_mk_slice pre slice post (by omega)
  have hd1 : decodeU32LE (ByteArray.mk (pre ++ slice ++ post).toArray) (pre.length + 4) =
      decodeU32LE (ByteArray.mk slice.toArray) 4 := by
    unfold decodeU32LE
    have ha : pre.length + 4 + 4 ≤ (ByteArray.mk (pre ++ slice ++ post).toArray).size := by
      rw [byteArray_mk_size, List.length_append, List.length_append]; omega
    have hb2 : 4 + 4 ≤ (ByteArray.mk slice.toArray).size := by
      rw [byteArray_mk_size]; omega
    simp only [ha, hb2, ↓reduceIte]
    have hby : ∀ k : Nat, k < 4 →
        (ByteArray.mk (pre ++ slice ++ post).toArray)[pre.length + 4 + k]! =
          (ByteArray.mk slice.toArray)[4 + k]! := by
      intro k hk
      have hltF : pre.length + 4 + k < (pre ++ slice ++ post).length := by
        simp only [List.length_append]; omega
      have hltS : 4 + k < slice.length := by omega
      rw [byteArray_mk_get? (pre ++ slice ++ post) (pre.length + 4 + k) hltF,
          byteArray_mk_get? slice (4 + k) hltS,
          List.append_assoc,
          show pre.length + 4 + k = pre.length + (4 + k) by omega,
          List.getElem?_append_right (Nat.le_add_right _ _),
          Nat.add_sub_cancel_left,
          List.getElem?_append_left hltS]
    have hby0 : (ByteArray.mk (pre ++ slice ++ post).toArray)[pre.length + 4]! =
        (ByteArray.mk slice.toArray)[4]! := by
      simpa only [Nat.add_zero] using hby 0 (by decide)
    rw [hby0, hby 1 (by decide), hby 2 (by decide), hby 3 (by decide)]
  rw [hd0, hd1]

-- ---------------------------------------------------------------------------
-- RDNA3 (`gfx1100`) Stream Codec & Round-Trip
-- ---------------------------------------------------------------------------

def Rdna3DecodedWord.encodeByteList (w : Rdna3DecodedWord) : List UInt8 :=
  w.encodeBytes.data.toList

theorem Rdna3DecodedWord.byteSize_cases (w : Rdna3DecodedWord) :
    w.byteSize = 4 ∨ w.byteSize = 8 := by
  cases w <;> simp [Rdna3DecodedWord.byteSize]

theorem Rdna3DecodedWord.encodeByteList_length (w : Rdna3DecodedWord) :
    w.encodeByteList.length = w.byteSize := by
  unfold Rdna3DecodedWord.encodeByteList Rdna3DecodedWord.encodeBytes
  dsimp only
  rcases w.byteSize_cases with h4 | h8
  · rw [h4]; rfl
  · rw [h8]; rfl

theorem Rdna3DecodedWord.mk_encodeByteList_eq (w : Rdna3DecodedWord) :
    ByteArray.mk w.encodeByteList.toArray = w.encodeBytes := rfl

def encodeWordsRdna3 (ws : List Rdna3DecodedWord) : ByteArray :=
  ByteArray.mk (ws.flatMap Rdna3DecodedWord.encodeByteList).toArray

def Rdna3DecodedWord.is64Prefix (q0 : UInt64) : Bool :=
  let e6 := extractBitRanges q0 [(26, 6)]
  extractBitRanges q0 [(31, 1)] == 1 &&
  extractBitRanges q0 [(30, 2)] != 2 &&
  (extractBitRanges q0 [(24, 8)] == 0xCC || e6 == 0x35 || e6 == 0x36 ||
   e6 == 0x37 || e6 == 0x3D)

def Rdna3DecodedWord.decodeAt (bs : ByteArray) (off : Nat) : Option (Rdna3DecodedWord × Nat) :=
  if off + 4 ≤ bs.size then
    let w0 := decodeU32LE bs off
    let q0 : UInt64 := w0.toUInt64
    if Rdna3DecodedWord.is64Prefix q0 then
      if off + 8 ≤ bs.size then
        (Rdna3DecodedWord.decodeWord (decodeU64LE bs off)).map (·, 8)
      else none
    else
      (Rdna3DecodedWord.decodeWord q0).map (·, 4)
  else none

private theorem rdna3_decodeWord_size4_of_not_is64 {q : UInt64} {w : Rdna3DecodedWord}
    (hnot : Rdna3DecodedWord.is64Prefix q = false)
    (hdec : Rdna3DecodedWord.decodeWord q = some w) :
    w.byteSize = 4 := by
  unfold Rdna3DecodedWord.is64Prefix at hnot
  dsimp only at hnot
  unfold Rdna3DecodedWord.decodeWord at hdec
  by_cases h31 : (extractBitRanges q [(31, 1)] == 0) = true
  · simp only [h31, ↓reduceIte] at hdec
    by_cases h25 : (extractBitRanges q [(25, 7)] == 0x3F) = true
    · simp only [h25, ↓reduceIte, Option.some.injEq] at hdec; subst hdec; rfl
    · simp only [h25, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hdec; subst hdec; rfl
  · have h31_lt := extractBitRanges_single_lt2 q 31
    have h31_eq1 : (extractBitRanges q [(31, 1)] == 1) = true := by
      cases he : extractBitRanges q [(31, 1)] with
      | zero => simp [he] at h31
      | succ k =>
          cases k with
          | zero => rfl
          | succ _ => omega
    by_cases h30 : (extractBitRanges q [(30, 2)] == 2) = true
    · simp only [h31, Bool.false_eq_true, ↓reduceIte, h30] at hdec
      split at hdec
      · cases hdec; rfl
      · split at hdec
        · cases hdec; rfl
        · split at hdec
          · cases hdec; rfl
          · split at hdec <;> (cases hdec; rfl)
    · have h30ne : (extractBitRanges q [(30, 2)] != 2) = true := by
        simp [bne, h30]
      rw [h31_eq1, h30ne, Bool.true_and, Bool.true_and] at hnot
      obtain ⟨h1234, h3d⟩ := bool_or_eq_false hnot
      obtain ⟨h123, h37⟩ := bool_or_eq_false h1234
      obtain ⟨h12, h36⟩ := bool_or_eq_false h123
      obtain ⟨h24, h35⟩ := bool_or_eq_false h12
      simp only [h31, Bool.false_eq_true, ↓reduceIte, h30, h24, h35, h36, h3d] at hdec
      rw [h37] at hdec
      simp at hdec

theorem Rdna3DecodedWord.decodeAt_slice (pre post : List UInt8) (w : Rdna3DecodedWord)
    (hwf : w.WellFormed) :
    Rdna3DecodedWord.decodeAt (ByteArray.mk (pre ++ w.encodeByteList ++ post).toArray) pre.length =
      some (w, w.byteSize) := by
  have hdec := Rdna3DecodedWord.decodeBytes_encodeBytes w hwf
  have hlen := w.encodeByteList_length
  have hmk := w.mk_encodeByteList_eq
  let bsFull := ByteArray.mk (pre ++ w.encodeByteList ++ post).toArray
  have hsz4F : pre.length + 4 ≤ bsFull.size := by
    have : 4 ≤ w.byteSize := by rcases w.byteSize_cases with h | h <;> omega
    dsimp only [bsFull]
    rw [byteArray_mk_size, List.length_append, List.length_append, hlen]
    omega
  have hu32 : decodeU32LE bsFull pre.length = decodeU32LE w.encodeBytes 0 := by
    dsimp only [bsFull]
    rw [decodeU32LE_mk_slice pre w.encodeByteList post (by
      rw [hlen]; rcases w.byteSize_cases with h | h <;> omega), hmk]
  rcases w.byteSize_cases with h4 | h8
  · have hszW : w.encodeBytes.size = 4 := by
      rw [← hmk, byteArray_mk_size, hlen, h4]
    have his64False : Rdna3DecodedWord.is64Prefix (decodeU32LE w.encodeBytes 0).toUInt64 = false := by
      cases hb : Rdna3DecodedWord.is64Prefix (decodeU32LE w.encodeBytes 0).toUInt64 with
      | false => rfl
      | true =>
          exfalso
          unfold Rdna3DecodedWord.decodeBytes at hdec
          have his' : (extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(31, 1)] == 1 &&
              extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(30, 2)] != 2 &&
              (extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(24, 8)] == 0xCC ||
                extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x35 ||
                extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x36 ||
                extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x37 ||
                extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x3D)) = true := by
            simpa [Rdna3DecodedWord.is64Prefix] using hb
          simp only [hszW, show ¬ (4 < 4) by decide, ↓reduceIte, his', show (4 < 8) by decide] at hdec
          cases hdec
    have hword : Rdna3DecodedWord.decodeWord (decodeU32LE w.encodeBytes 0).toUInt64 = some w := by
      unfold Rdna3DecodedWord.decodeBytes at hdec
      have his' : (extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(31, 1)] == 1 &&
          extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(30, 2)] != 2 &&
          (extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(24, 8)] == 0xCC ||
            extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x35 ||
            extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x36 ||
            extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x37 ||
            extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x3D)) = false := by
        simpa [Rdna3DecodedWord.is64Prefix] using his64False
      simp only [hszW, show ¬ (4 < 4) by decide, ↓reduceIte, his'] at hdec
      exact hdec
    unfold Rdna3DecodedWord.decodeAt
    dsimp only [bsFull] at hsz4F hu32 ⊢
    simp only [hsz4F, ↓reduceIte, hu32, his64False, hword, h4, Option.map_some]
    simp only [Bool.false_eq_true, ↓reduceIte]
  · have hszW : w.encodeBytes.size = 8 := by
      rw [← hmk, byteArray_mk_size, hlen, h8]
    have hsz8F : pre.length + 8 ≤ bsFull.size := by
      dsimp only [bsFull]
      rw [byteArray_mk_size, List.length_append, List.length_append, hlen, h8]
      omega
    have hu64 : decodeU64LE bsFull pre.length = decodeU64LE w.encodeBytes 0 := by
      dsimp only [bsFull]
      rw [decodeU64LE_mk_slice pre w.encodeByteList post (by rw [hlen, h8]; exact Nat.le_refl _), hmk]
    have his64True : Rdna3DecodedWord.is64Prefix (decodeU32LE w.encodeBytes 0).toUInt64 = true := by
      cases hb : Rdna3DecodedWord.is64Prefix (decodeU32LE w.encodeBytes 0).toUInt64 with
      | true => rfl
      | false =>
          exfalso
          unfold Rdna3DecodedWord.decodeBytes at hdec
          have his' : (extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(31, 1)] == 1 &&
              extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(30, 2)] != 2 &&
              (extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(24, 8)] == 0xCC ||
                extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x35 ||
                extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x36 ||
                extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x37 ||
                extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x3D)) = false := by
            simpa [Rdna3DecodedWord.is64Prefix] using hb
          simp only [hszW, show ¬ (8 < 4) by decide, ↓reduceIte, his'] at hdec
          have h4' := rdna3_decodeWord_size4_of_not_is64 hb hdec
          omega
    have hword : Rdna3DecodedWord.decodeWord (decodeU64LE w.encodeBytes 0) = some w := by
      unfold Rdna3DecodedWord.decodeBytes at hdec
      have his' : (extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(31, 1)] == 1 &&
          extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(30, 2)] != 2 &&
          (extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(24, 8)] == 0xCC ||
            extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x35 ||
            extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x36 ||
            extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x37 ||
            extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x3D)) = true := by
        simpa [Rdna3DecodedWord.is64Prefix] using his64True
      simp only [hszW, show ¬ (8 < 4) by decide, show ¬ (8 < 8) by decide, ↓reduceIte, his'] at hdec
      exact hdec
    unfold Rdna3DecodedWord.decodeAt
    dsimp only [bsFull] at hsz4F hsz8F hu32 hu64 ⊢
    simp only [hsz4F, hsz8F, ↓reduceIte, hu32, hu64, his64True, hword, h8, Option.map_some]

def decodeRdna3StreamAux (bs : ByteArray) : Nat → Nat → Option (List Rdna3DecodedWord)
  | 0, off => if off == bs.size then some [] else none
  | fuel + 1, off =>
      if off == bs.size then some []
      else match Rdna3DecodedWord.decodeAt bs off with
        | some (w, sz) =>
            (decodeRdna3StreamAux bs fuel (off + sz)).map (w :: ·)
        | none => none

def decodeRdna3Stream (bs : ByteArray) : Option (List Rdna3DecodedWord) :=
  decodeRdna3StreamAux bs bs.size 0

private theorem decodeRdna3StreamAux_slice (ws : List Rdna3DecodedWord)
    (hwf : ∀ w ∈ ws, w.WellFormed) (pre : List UInt8) (fuel : Nat)
    (hfuel : (ws.flatMap Rdna3DecodedWord.encodeByteList).length ≤ fuel) :
    decodeRdna3StreamAux
      (ByteArray.mk (pre ++ ws.flatMap Rdna3DecodedWord.encodeByteList).toArray)
      fuel pre.length = some ws := by
  induction ws generalizing pre fuel with
  | nil =>
      cases fuel with
      | zero =>
          simp only [decodeRdna3StreamAux, List.flatMap_nil, List.append_nil, byteArray_mk_size,
            beq_self_eq_true, ↓reduceIte]
      | succ f =>
          simp only [decodeRdna3StreamAux, List.flatMap_nil, List.append_nil, byteArray_mk_size,
            beq_self_eq_true, ↓reduceIte]
  | cons w rest ih =>
      have hw : w.WellFormed := hwf w List.mem_cons_self
      have hrest : ∀ x ∈ rest, x.WellFormed := fun x hx => hwf x (List.mem_cons_of_mem w hx)
      have hwLen := w.encodeByteList_length
      have hwPos : 4 ≤ w.encodeByteList.length := by
        rw [hwLen]; rcases w.byteSize_cases with h | h <;> omega
      simp only [List.flatMap_cons, List.length_append] at hfuel
      cases fuel with
      | zero => omega
      | succ f =>
          let tailBytes := rest.flatMap Rdna3DecodedWord.encodeByteList
          have hne : (pre.length == (ByteArray.mk (pre ++ (w.encodeByteList ++ tailBytes)).toArray).size) = false := by
            rw [byteArray_mk_size, List.length_append, List.length_append]
            exact beq_false_of_ne (by omega)
          have hslice : Rdna3DecodedWord.decodeAt
              (ByteArray.mk (pre ++ (w.encodeByteList ++ tailBytes)).toArray) pre.length =
              some (w, w.byteSize) := by
            rw [← List.append_assoc]
            exact Rdna3DecodedWord.decodeAt_slice pre tailBytes w hw
          have hrec := ih hrest (pre ++ w.encodeByteList) f (by omega)
          have hlenCat : pre.length + w.byteSize = (pre ++ w.encodeByteList).length := by
            rw [List.length_append, hwLen]
          unfold decodeRdna3StreamAux
          rw [List.flatMap_cons]
          change (if (pre.length == (ByteArray.mk (pre ++ (w.encodeByteList ++ tailBytes)).toArray).size) then some []
            else match Rdna3DecodedWord.decodeAt (ByteArray.mk (pre ++ (w.encodeByteList ++ tailBytes)).toArray) pre.length with
              | some (w', sz) => (decodeRdna3StreamAux (ByteArray.mk (pre ++ (w.encodeByteList ++ tailBytes)).toArray) f (pre.length + sz)).map (w' :: ·)
              | none => none) = some (w :: rest)
          rw [hne]
          simp only [Bool.false_eq_true, ↓reduceIte]
          rw [hslice]
          dsimp only
          rw [hlenCat, ← List.append_assoc]
          rw [hrec]
          rfl

/-- Whole-stream RDNA3 encode → decode soundness: any list of well-formed RDNA3 instruction words
serialized with `encodeWordsRdna3` decodes verbatim via `decodeRdna3Stream`. -/
theorem decodeRdna3Stream_encodeWords (ws : List Rdna3DecodedWord)
    (hwf : ∀ w ∈ ws, w.WellFormed) :
    decodeRdna3Stream (encodeWordsRdna3 ws) = some ws := by
  unfold decodeRdna3Stream encodeWordsRdna3
  have h := decodeRdna3StreamAux_slice ws hwf [] (ws.flatMap Rdna3DecodedWord.encodeByteList).length (Nat.le_refl _)
  simpa [byteArray_mk_size] using h

-- ---------------------------------------------------------------------------
-- CDNA3 (`gfx942`) Stream Codec & Round-Trip
-- ---------------------------------------------------------------------------

def Cdna3DecodedWord.encodeByteList (w : Cdna3DecodedWord) : List UInt8 :=
  w.encodeBytes.data.toList

theorem Cdna3DecodedWord.byteSize_cases (w : Cdna3DecodedWord) :
    w.byteSize = 4 ∨ w.byteSize = 8 := by
  cases w <;> simp [Cdna3DecodedWord.byteSize]

theorem Cdna3DecodedWord.encodeByteList_length (w : Cdna3DecodedWord) :
    w.encodeByteList.length = w.byteSize := by
  unfold Cdna3DecodedWord.encodeByteList Cdna3DecodedWord.encodeBytes
  dsimp only
  rcases w.byteSize_cases with h4 | h8
  · rw [h4]; rfl
  · rw [h8]; rfl

theorem Cdna3DecodedWord.mk_encodeByteList_eq (w : Cdna3DecodedWord) :
    ByteArray.mk w.encodeByteList.toArray = w.encodeBytes := rfl

def encodeWordsCdna3 (ws : List Cdna3DecodedWord) : ByteArray :=
  ByteArray.mk (ws.flatMap Cdna3DecodedWord.encodeByteList).toArray

def Cdna3DecodedWord.is64Prefix (q0 : UInt64) : Bool :=
  let e6 := extractBitRanges q0 [(26, 6)]
  extractBitRanges q0 [(31, 1)] == 1 &&
  extractBitRanges q0 [(30, 2)] != 2 &&
  (extractBitRanges q0 [(23, 9)] == 0x1A7 || e6 == 0x30 || e6 == 0x34 ||
   e6 == 0x36 || e6 == 0x37 || e6 == 0x38)

def Cdna3DecodedWord.decodeAt (bs : ByteArray) (off : Nat) : Option (Cdna3DecodedWord × Nat) :=
  if off + 4 ≤ bs.size then
    let w0 := decodeU32LE bs off
    let q0 : UInt64 := w0.toUInt64
    if Cdna3DecodedWord.is64Prefix q0 then
      if off + 8 ≤ bs.size then
        (Cdna3DecodedWord.decodeWord (decodeU64LE bs off)).map (·, 8)
      else none
    else
      (Cdna3DecodedWord.decodeWord q0).map (·, 4)
  else none

private theorem cdna3_decodeWord_size4_of_not_is64 {q : UInt64} {w : Cdna3DecodedWord}
    (hnot : Cdna3DecodedWord.is64Prefix q = false)
    (hdec : Cdna3DecodedWord.decodeWord q = some w) :
    w.byteSize = 4 := by
  unfold Cdna3DecodedWord.is64Prefix at hnot
  dsimp only at hnot
  unfold Cdna3DecodedWord.decodeWord at hdec
  by_cases h31 : (extractBitRanges q [(31, 1)] == 0) = true
  · simp only [h31, ↓reduceIte] at hdec
    by_cases h25 : (extractBitRanges q [(25, 7)] == 0x3F) = true
    · simp only [h25, ↓reduceIte, Option.some.injEq] at hdec; subst hdec; rfl
    · simp only [h25, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hdec; subst hdec; rfl
  · have h31_lt := extractBitRanges_single_lt2 q 31
    have h31_eq1 : (extractBitRanges q [(31, 1)] == 1) = true := by
      cases he : extractBitRanges q [(31, 1)] with
      | zero => simp [he] at h31
      | succ k =>
          cases k with
          | zero => rfl
          | succ _ => omega
    by_cases h30 : (extractBitRanges q [(30, 2)] == 2) = true
    · simp only [h31, Bool.false_eq_true, ↓reduceIte, h30] at hdec
      split at hdec
      · cases hdec; rfl
      · split at hdec
        · cases hdec; rfl
        · split at hdec
          · cases hdec; rfl
          · split at hdec <;> (cases hdec; rfl)
    · have h30ne : (extractBitRanges q [(30, 2)] != 2) = true := by simp [bne, h30]
      rw [h31_eq1, h30ne, Bool.true_and, Bool.true_and] at hnot
      obtain ⟨h12345, h38⟩ := bool_or_eq_false hnot
      obtain ⟨h1234, h37⟩ := bool_or_eq_false h12345
      obtain ⟨h123, h36⟩ := bool_or_eq_false h1234
      obtain ⟨h12, h34⟩ := bool_or_eq_false h123
      obtain ⟨h1a7, h30'⟩ := bool_or_eq_false h12
      simp only [h31, Bool.false_eq_true, ↓reduceIte, h30, h1a7, h30', h34, h36, h38] at hdec
      rw [h37] at hdec
      simp at hdec

theorem Cdna3DecodedWord.decodeAt_slice (pre post : List UInt8) (w : Cdna3DecodedWord)
    (hwf : w.WellFormed) :
    Cdna3DecodedWord.decodeAt (ByteArray.mk (pre ++ w.encodeByteList ++ post).toArray) pre.length =
      some (w, w.byteSize) := by
  have hdec := Cdna3DecodedWord.decodeBytes_encodeBytes w hwf
  have hlen := w.encodeByteList_length
  have hmk := w.mk_encodeByteList_eq
  let bsFull := ByteArray.mk (pre ++ w.encodeByteList ++ post).toArray
  have hsz4F : pre.length + 4 ≤ bsFull.size := by
    have : 4 ≤ w.byteSize := by rcases w.byteSize_cases with h | h <;> omega
    dsimp only [bsFull]
    rw [byteArray_mk_size, List.length_append, List.length_append, hlen]
    omega
  have hu32 : decodeU32LE bsFull pre.length = decodeU32LE w.encodeBytes 0 := by
    dsimp only [bsFull]
    rw [decodeU32LE_mk_slice pre w.encodeByteList post (by
      rw [hlen]; rcases w.byteSize_cases with h | h <;> omega), hmk]
  rcases w.byteSize_cases with h4 | h8
  · have hszW : w.encodeBytes.size = 4 := by
      rw [← hmk, byteArray_mk_size, hlen, h4]
    have his64False : Cdna3DecodedWord.is64Prefix (decodeU32LE w.encodeBytes 0).toUInt64 = false := by
      cases hb : Cdna3DecodedWord.is64Prefix (decodeU32LE w.encodeBytes 0).toUInt64 with
      | false => rfl
      | true =>
          exfalso
          unfold Cdna3DecodedWord.decodeBytes at hdec
          have his' : (extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(31, 1)] == 1 &&
              extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(30, 2)] != 2 &&
              (extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(23, 9)] == 0x1A7 ||
                extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x30 ||
                extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x34 ||
                extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x36 ||
                extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x37 ||
                extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x38)) = true := by
            simpa [Cdna3DecodedWord.is64Prefix] using hb
          simp only [hszW, show ¬ (4 < 4) by decide, ↓reduceIte, his', show (4 < 8) by decide] at hdec
          cases hdec
    have hword : Cdna3DecodedWord.decodeWord (decodeU32LE w.encodeBytes 0).toUInt64 = some w := by
      unfold Cdna3DecodedWord.decodeBytes at hdec
      have his' : (extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(31, 1)] == 1 &&
          extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(30, 2)] != 2 &&
          (extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(23, 9)] == 0x1A7 ||
            extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x30 ||
            extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x34 ||
            extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x36 ||
            extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x37 ||
            extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x38)) = false := by
        simpa [Cdna3DecodedWord.is64Prefix] using his64False
      simp only [hszW, show ¬ (4 < 4) by decide, ↓reduceIte, his'] at hdec
      exact hdec
    unfold Cdna3DecodedWord.decodeAt
    dsimp only [bsFull] at hsz4F hu32 ⊢
    simp only [hsz4F, ↓reduceIte, hu32, his64False, hword, h4, Option.map_some]
    simp only [Bool.false_eq_true, ↓reduceIte]
  · have hszW : w.encodeBytes.size = 8 := by
      rw [← hmk, byteArray_mk_size, hlen, h8]
    have hsz8F : pre.length + 8 ≤ bsFull.size := by
      dsimp only [bsFull]
      rw [byteArray_mk_size, List.length_append, List.length_append, hlen, h8]
      omega
    have hu64 : decodeU64LE bsFull pre.length = decodeU64LE w.encodeBytes 0 := by
      dsimp only [bsFull]
      rw [decodeU64LE_mk_slice pre w.encodeByteList post (by rw [hlen, h8]; exact Nat.le_refl _), hmk]
    have his64True : Cdna3DecodedWord.is64Prefix (decodeU32LE w.encodeBytes 0).toUInt64 = true := by
      cases hb : Cdna3DecodedWord.is64Prefix (decodeU32LE w.encodeBytes 0).toUInt64 with
      | true => rfl
      | false =>
          exfalso
          unfold Cdna3DecodedWord.decodeBytes at hdec
          have his' : (extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(31, 1)] == 1 &&
              extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(30, 2)] != 2 &&
              (extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(23, 9)] == 0x1A7 ||
                extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x30 ||
                extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x34 ||
                extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x36 ||
                extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x37 ||
                extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x38)) = false := by
            simpa [Cdna3DecodedWord.is64Prefix] using hb
          simp only [hszW, show ¬ (8 < 4) by decide, ↓reduceIte, his'] at hdec
          have h4' := cdna3_decodeWord_size4_of_not_is64 hb hdec
          omega
    have hword : Cdna3DecodedWord.decodeWord (decodeU64LE w.encodeBytes 0) = some w := by
      unfold Cdna3DecodedWord.decodeBytes at hdec
      have his' : (extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(31, 1)] == 1 &&
          extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(30, 2)] != 2 &&
          (extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(23, 9)] == 0x1A7 ||
            extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x30 ||
            extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x34 ||
            extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x36 ||
            extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x37 ||
            extractBitRanges (decodeU32LE w.encodeBytes 0).toUInt64 [(26, 6)] == 0x38)) = true := by
        simpa [Cdna3DecodedWord.is64Prefix] using his64True
      simp only [hszW, show ¬ (8 < 4) by decide, show ¬ (8 < 8) by decide, ↓reduceIte, his'] at hdec
      exact hdec
    unfold Cdna3DecodedWord.decodeAt
    dsimp only [bsFull] at hsz4F hsz8F hu32 hu64 ⊢
    simp only [hsz4F, hsz8F, ↓reduceIte, hu32, hu64, his64True, hword, h8, Option.map_some]

def decodeCdna3StreamAux (bs : ByteArray) : Nat → Nat → Option (List Cdna3DecodedWord)
  | 0, off => if off == bs.size then some [] else none
  | fuel + 1, off =>
      if off == bs.size then some []
      else match Cdna3DecodedWord.decodeAt bs off with
        | some (w, sz) =>
            (decodeCdna3StreamAux bs fuel (off + sz)).map (w :: ·)
        | none => none

def decodeCdna3Stream (bs : ByteArray) : Option (List Cdna3DecodedWord) :=
  decodeCdna3StreamAux bs bs.size 0

private theorem decodeCdna3StreamAux_slice (ws : List Cdna3DecodedWord)
    (hwf : ∀ w ∈ ws, w.WellFormed) (pre : List UInt8) (fuel : Nat)
    (hfuel : (ws.flatMap Cdna3DecodedWord.encodeByteList).length ≤ fuel) :
    decodeCdna3StreamAux
      (ByteArray.mk (pre ++ ws.flatMap Cdna3DecodedWord.encodeByteList).toArray)
      fuel pre.length = some ws := by
  induction ws generalizing pre fuel with
  | nil =>
      cases fuel with
      | zero =>
          simp only [decodeCdna3StreamAux, List.flatMap_nil, List.append_nil, byteArray_mk_size,
            beq_self_eq_true, ↓reduceIte]
      | succ f =>
          simp only [decodeCdna3StreamAux, List.flatMap_nil, List.append_nil, byteArray_mk_size,
            beq_self_eq_true, ↓reduceIte]
  | cons w rest ih =>
      have hw : w.WellFormed := hwf w List.mem_cons_self
      have hrest : ∀ x ∈ rest, x.WellFormed := fun x hx => hwf x (List.mem_cons_of_mem w hx)
      have hwLen := w.encodeByteList_length
      have hwPos : 4 ≤ w.encodeByteList.length := by
        rw [hwLen]; rcases w.byteSize_cases with h | h <;> omega
      simp only [List.flatMap_cons, List.length_append] at hfuel
      cases fuel with
      | zero => omega
      | succ f =>
          let tailBytes := rest.flatMap Cdna3DecodedWord.encodeByteList
          have hne : (pre.length == (ByteArray.mk (pre ++ (w.encodeByteList ++ tailBytes)).toArray).size) = false := by
            rw [byteArray_mk_size, List.length_append, List.length_append]
            exact beq_false_of_ne (by omega)
          have hslice : Cdna3DecodedWord.decodeAt
              (ByteArray.mk (pre ++ (w.encodeByteList ++ tailBytes)).toArray) pre.length =
              some (w, w.byteSize) := by
            rw [← List.append_assoc]
            exact Cdna3DecodedWord.decodeAt_slice pre tailBytes w hw
          have hrec := ih hrest (pre ++ w.encodeByteList) f (by omega)
          have hlenCat : pre.length + w.byteSize = (pre ++ w.encodeByteList).length := by
            rw [List.length_append, hwLen]
          unfold decodeCdna3StreamAux
          rw [List.flatMap_cons]
          change (if (pre.length == (ByteArray.mk (pre ++ (w.encodeByteList ++ tailBytes)).toArray).size) then some []
            else match Cdna3DecodedWord.decodeAt (ByteArray.mk (pre ++ (w.encodeByteList ++ tailBytes)).toArray) pre.length with
              | some (w', sz) => (decodeCdna3StreamAux (ByteArray.mk (pre ++ (w.encodeByteList ++ tailBytes)).toArray) f (pre.length + sz)).map (w' :: ·)
              | none => none) = some (w :: rest)
          rw [hne]
          simp only [Bool.false_eq_true, ↓reduceIte]
          rw [hslice]
          dsimp only
          rw [hlenCat, ← List.append_assoc]
          rw [hrec]
          rfl

/-- Whole-stream CDNA3 encode → decode soundness: any list of well-formed CDNA3 instruction words
serialized with `encodeWordsCdna3` decodes verbatim via `decodeCdna3Stream`. -/
theorem decodeCdna3Stream_encodeWords (ws : List Cdna3DecodedWord)
    (hwf : ∀ w ∈ ws, w.WellFormed) :
    decodeCdna3Stream (encodeWordsCdna3 ws) = some ws := by
  unfold decodeCdna3Stream encodeWordsCdna3
  have h := decodeCdna3StreamAux_slice ws hwf [] (ws.flatMap Cdna3DecodedWord.encodeByteList).length (Nat.le_refl _)
  simpa [byteArray_mk_size] using h

-- ---------------------------------------------------------------------------
-- Pure 2-Pass Whole-Program Lowering, Block Relocation & Stream Soundness
-- ---------------------------------------------------------------------------

@[inline] def rdna3InstrByteSize (ins : Cdna3Instr) : Option Nat :=
  (lowerCdna3InstrRdna3 0 (some 0) ins).map Rdna3DecodedWord.byteSize

@[inline] def cdna3InstrByteSizePure (ins : Cdna3Instr) : Option Nat :=
  (lowerCdna3InstrCdna3 0 (some 0) ins).map Cdna3DecodedWord.byteSize

def instrListByteSize (szFn : Cdna3Instr → Option Nat) : List Cdna3Instr → Option Nat
  | [] => some 0
  | ins :: rest =>
      match szFn ins with
      | none => none
      | some s =>
          match instrListByteSize szFn rest with
          | none => none
          | some sr => some (s + sr)

def computeBlockPcsAux (szFn : Cdna3Instr → Option Nat) (off : Nat) :
    List Cdna3Block → Option (List (Nat × Nat))
  | [] => some []
  | blk :: rest =>
      match instrListByteSize szFn blk.instrs with
      | none => none
      | some s =>
          match computeBlockPcsAux szFn (off + s) rest with
          | none => none
          | some tail => some ((blk.id, off) :: tail)

def computeBlockPcsPure (szFn : Cdna3Instr → Option Nat) (blks : List Cdna3Block) :
    Option (List (Nat × Nat)) :=
  computeBlockPcsAux szFn 0 blks

def lookupBlockPc (tbl : List (Nat × Nat)) (bid : Nat) : Option Nat :=
  match tbl.find? (fun p => p.1 == bid) with
  | some (_, pc) => some pc
  | none => none

@[inline] def branchTargetId? : Cdna3Instr → Option Nat
  | .sCbranchScc1 tgt | .sCbranchScc0 tgt | .sBranch tgt => some tgt
  | _ => none

def lowerInstrsRdna3 (tbl : List (Nat × Nat)) (pc : Nat) :
    List Cdna3Instr → Option (List Rdna3DecodedWord × Nat)
  | [] => some ([], pc)
  | ins :: rest =>
      let tpOpt? : Option (Option Nat) :=
        match branchTargetId? ins with
        | some tgt => (lookupBlockPc tbl tgt).map some
        | none => some none
      match tpOpt? with
      | none => none
      | some tp? =>
          match lowerCdna3InstrRdna3 pc tp? ins with
          | none => none
          | some w =>
              match lowerInstrsRdna3 tbl (pc + w.byteSize) rest with
              | none => none
              | some (ws, pcEnd) => some (w :: ws, pcEnd)

def lowerBlocksRdna3 (tbl : List (Nat × Nat)) (pc : Nat) :
    List Cdna3Block → Option (List Rdna3DecodedWord × List (String × Nat))
  | [] => some ([], [])
  | blk :: rest =>
      match lowerInstrsRdna3 tbl pc blk.instrs with
      | none => none
      | some (ws1, pcNext) =>
          match lowerBlocksRdna3 tbl pcNext rest with
          | none => none
          | some (ws2, offs2) => some (ws1 ++ ws2, (blk.label, pc) :: offs2)

/-- Pure verified RDNA3 program encoder: 2-pass lowering + little-endian byte stream emission. -/
def encodeProgramRdna3Verified (prog : Cdna3Program) :
    Option (ByteArray × List Rdna3DecodedWord × List (String × Nat)) :=
  match computeBlockPcsPure rdna3InstrByteSize prog.blocks with
  | none => none
  | some tbl =>
      match lowerBlocksRdna3 tbl 0 prog.blocks with
      | none => none
      | some (ws, offs) => some (encodeWordsRdna3 ws, ws, offs)

def lowerInstrsCdna3 (tbl : List (Nat × Nat)) (pc : Nat) :
    List Cdna3Instr → Option (List Cdna3DecodedWord × Nat)
  | [] => some ([], pc)
  | ins :: rest =>
      let tpOpt? : Option (Option Nat) :=
        match branchTargetId? ins with
        | some tgt => (lookupBlockPc tbl tgt).map some
        | none => some none
      match tpOpt? with
      | none => none
      | some tp? =>
          match lowerCdna3InstrCdna3 pc tp? ins with
          | none => none
          | some w =>
              match lowerInstrsCdna3 tbl (pc + w.byteSize) rest with
              | none => none
              | some (ws, pcEnd) => some (w :: ws, pcEnd)

def lowerBlocksCdna3 (tbl : List (Nat × Nat)) (pc : Nat) :
    List Cdna3Block → Option (List Cdna3DecodedWord × List (String × Nat))
  | [] => some ([], [])
  | blk :: rest =>
      match lowerInstrsCdna3 tbl pc blk.instrs with
      | none => none
      | some (ws1, pcNext) =>
          match lowerBlocksCdna3 tbl pcNext rest with
          | none => none
          | some (ws2, offs2) => some (ws1 ++ ws2, (blk.label, pc) :: offs2)

/-- Pure verified CDNA3 program encoder: 2-pass lowering + little-endian byte stream emission. -/
def encodeProgramCdna3Verified (prog : Cdna3Program) :
    Option (ByteArray × List Cdna3DecodedWord × List (String × Nat)) :=
  match computeBlockPcsPure cdna3InstrByteSizePure prog.blocks with
  | none => none
  | some tbl =>
      match lowerBlocksCdna3 tbl 0 prog.blocks with
      | none => none
      | some (ws, offs) => some (encodeWordsCdna3 ws, ws, offs)

private theorem branchTargetId?_ne_none {ins : Cdna3Instr} (h : branchTargetId? ins ≠ none) :
    ∃ tgt, ins = .sCbranchScc1 tgt ∨ ins = .sCbranchScc0 tgt ∨ ins = .sBranch tgt := by
  cases ins with
  | sCbranchScc1 tgt => exact ⟨tgt, Or.inl rfl⟩
  | sCbranchScc0 tgt => exact ⟨tgt, Or.inr (Or.inl rfl)⟩
  | sBranch tgt => exact ⟨tgt, Or.inr (Or.inr rfl)⟩
  | _ => exact absurd rfl h

/-- Branch-target recovery for any RDNA3 conditional/unconditional branch lowered by `lowerCdna3InstrRdna3`. -/
theorem rdna3_any_branch_reloc_sound (pc tp op simm : Nat) (ins : Cdna3Instr)
    (htgt : branchTargetId? ins ≠ none)
    (hl : lowerCdna3InstrRdna3 pc (some tp) ins = some (.sopp op simm)) :
    (op = 34 ∨ op = 33 ∨ op = 32) ∧
    Rdna3DecodedWord.decodeBytes (Rdna3DecodedWord.sopp op simm).encodeBytes = some (.sopp op simm) ∧
    decodeBranchTarget pc simm = tp := by
  obtain ⟨tgt, rfl | rfl | rfl⟩ := branchTargetId?_ne_none htgt
  · dsimp only [lowerCdna3InstrRdna3, Option.bind_some] at hl
    cases he : encodeBranchSimm16 pc tp with
    | none => simp [he] at hl
    | some raw =>
        simp only [he, Option.map_some, Option.some.injEq, Rdna3DecodedWord.sopp.injEq] at hl
        rcases hl with ⟨rfl, rfl⟩
        have hlt := branchSimm16_lt65536 he
        have hwf : (Rdna3DecodedWord.sopp 34 raw).WellFormed := by simp [Rdna3DecodedWord.WellFormed]; omega
        refine ⟨Or.inl rfl, Rdna3DecodedWord.decodeBytes_encodeBytes (.sopp 34 raw) hwf, ?_⟩
        by_cases hge : pc + 4 ≤ tp
        · exact decodeBranchTarget_encode_fwd pc tp raw hge he
        · exact decodeBranchTarget_encode_bwd pc tp raw (by omega) he
  · dsimp only [lowerCdna3InstrRdna3, Option.bind_some] at hl
    cases he : encodeBranchSimm16 pc tp with
    | none => simp [he] at hl
    | some raw =>
        simp only [he, Option.map_some, Option.some.injEq, Rdna3DecodedWord.sopp.injEq] at hl
        rcases hl with ⟨rfl, rfl⟩
        have hlt := branchSimm16_lt65536 he
        have hwf : (Rdna3DecodedWord.sopp 33 raw).WellFormed := by simp [Rdna3DecodedWord.WellFormed]; omega
        refine ⟨Or.inr (Or.inl rfl), Rdna3DecodedWord.decodeBytes_encodeBytes (.sopp 33 raw) hwf, ?_⟩
        by_cases hge : pc + 4 ≤ tp
        · exact decodeBranchTarget_encode_fwd pc tp raw hge he
        · exact decodeBranchTarget_encode_bwd pc tp raw (by omega) he
  · dsimp only [lowerCdna3InstrRdna3, Option.bind_some] at hl
    cases he : encodeBranchSimm16 pc tp with
    | none => simp [he] at hl
    | some raw =>
        simp only [he, Option.map_some, Option.some.injEq, Rdna3DecodedWord.sopp.injEq] at hl
        rcases hl with ⟨rfl, rfl⟩
        have hlt := branchSimm16_lt65536 he
        have hwf : (Rdna3DecodedWord.sopp 32 raw).WellFormed := by simp [Rdna3DecodedWord.WellFormed]; omega
        refine ⟨Or.inr (Or.inr rfl), Rdna3DecodedWord.decodeBytes_encodeBytes (.sopp 32 raw) hwf, ?_⟩
        by_cases hge : pc + 4 ≤ tp
        · exact decodeBranchTarget_encode_fwd pc tp raw hge he
        · exact decodeBranchTarget_encode_bwd pc tp raw (by omega) he

/-- Branch-target recovery for any CDNA3 conditional/unconditional branch lowered by `lowerCdna3InstrCdna3`. -/
theorem cdna3_any_branch_reloc_sound (pc tp op simm : Nat) (ins : Cdna3Instr)
    (htgt : branchTargetId? ins ≠ none)
    (hl : lowerCdna3InstrCdna3 pc (some tp) ins = some (.sopp op simm)) :
    (op = 5 ∨ op = 4 ∨ op = 2) ∧
    Cdna3DecodedWord.decodeBytes (Cdna3DecodedWord.sopp op simm).encodeBytes = some (.sopp op simm) ∧
    decodeBranchTarget pc simm = tp := by
  obtain ⟨tgt, rfl | rfl | rfl⟩ := branchTargetId?_ne_none htgt
  · dsimp only [lowerCdna3InstrCdna3, Option.bind_some] at hl
    cases he : encodeBranchSimm16 pc tp with
    | none => simp [he] at hl
    | some raw =>
        simp only [he, Option.map_some, Option.some.injEq, Cdna3DecodedWord.sopp.injEq] at hl
        rcases hl with ⟨rfl, rfl⟩
        have hlt := branchSimm16_lt65536 he
        have hwf : (Cdna3DecodedWord.sopp 5 raw).WellFormed := by simp [Cdna3DecodedWord.WellFormed]; omega
        refine ⟨Or.inl rfl, Cdna3DecodedWord.decodeBytes_encodeBytes (.sopp 5 raw) hwf, ?_⟩
        by_cases hge : pc + 4 ≤ tp
        · exact decodeBranchTarget_encode_fwd pc tp raw hge he
        · exact decodeBranchTarget_encode_bwd pc tp raw (by omega) he
  · dsimp only [lowerCdna3InstrCdna3, Option.bind_some] at hl
    cases he : encodeBranchSimm16 pc tp with
    | none => simp [he] at hl
    | some raw =>
        simp only [he, Option.map_some, Option.some.injEq, Cdna3DecodedWord.sopp.injEq] at hl
        rcases hl with ⟨rfl, rfl⟩
        have hlt := branchSimm16_lt65536 he
        have hwf : (Cdna3DecodedWord.sopp 4 raw).WellFormed := by simp [Cdna3DecodedWord.WellFormed]; omega
        refine ⟨Or.inr (Or.inl rfl), Cdna3DecodedWord.decodeBytes_encodeBytes (.sopp 4 raw) hwf, ?_⟩
        by_cases hge : pc + 4 ≤ tp
        · exact decodeBranchTarget_encode_fwd pc tp raw hge he
        · exact decodeBranchTarget_encode_bwd pc tp raw (by omega) he
  · dsimp only [lowerCdna3InstrCdna3, Option.bind_some] at hl
    cases he : encodeBranchSimm16 pc tp with
    | none => simp [he] at hl
    | some raw =>
        simp only [he, Option.map_some, Option.some.injEq, Cdna3DecodedWord.sopp.injEq] at hl
        rcases hl with ⟨rfl, rfl⟩
        have hlt := branchSimm16_lt65536 he
        have hwf : (Cdna3DecodedWord.sopp 2 raw).WellFormed := by simp [Cdna3DecodedWord.WellFormed]; omega
        refine ⟨Or.inr (Or.inr rfl), Cdna3DecodedWord.decodeBytes_encodeBytes (.sopp 2 raw) hwf, ?_⟩
        by_cases hge : pc + 4 ≤ tp
        · exact decodeBranchTarget_encode_fwd pc tp raw hge he
        · exact decodeBranchTarget_encode_bwd pc tp raw (by omega) he

/-- Structural instruction-list precondition ensuring `lowerInstrsRdna3` emits only well-formed words. -/
def InstrsRdna3Ok (tbl : List (Nat × Nat)) : Nat → List Cdna3Instr → Prop
  | _, [] => True
  | pc, ins :: rest =>
      ∃ tp? w,
        (match branchTargetId? ins with
         | some tgt => ∃ tp, lookupBlockPc tbl tgt = some tp ∧ tp? = some tp
         | none => tp? = none) ∧
        Cdna3InstrRdna3Ok pc tp? ins ∧
        lowerCdna3InstrRdna3 pc tp? ins = some w ∧
        InstrsRdna3Ok tbl (pc + w.byteSize) rest

def BlocksRdna3Ok (tbl : List (Nat × Nat)) (pc : Nat) : List Cdna3Block → Prop
  | [] => True
  | blk :: rest =>
      InstrsRdna3Ok tbl pc blk.instrs ∧
      match lowerInstrsRdna3 tbl pc blk.instrs with
      | some (_, pcNext) => BlocksRdna3Ok tbl pcNext rest
      | none => False

theorem lowerInstrsRdna3_wf (tbl : List (Nat × Nat)) (pc : Nat) (instrs : List Cdna3Instr)
    {ws : List Rdna3DecodedWord} {pcEnd : Nat}
    (hok : InstrsRdna3Ok tbl pc instrs)
    (hl : lowerInstrsRdna3 tbl pc instrs = some (ws, pcEnd)) :
    ∀ w ∈ ws, w.WellFormed := by
  induction instrs generalizing pc ws pcEnd with
  | nil =>
      simp only [lowerInstrsRdna3, Option.some.injEq, Prod.mk.injEq] at hl
      rcases hl with ⟨rfl, _⟩
      intro _ hm; cases hm
  | cons ins rest ih =>
      obtain ⟨tp?, w₀, htp, hOk, hLw, hRestOk⟩ := hok
      unfold lowerInstrsRdna3 at hl
      cases hbr : branchTargetId? ins with
      | none =>
          rw [hbr] at htp
          subst htp
          simp only [hbr, hLw] at hl
          cases hrec : lowerInstrsRdna3 tbl (pc + w₀.byteSize) rest with
          | none => simp [hrec] at hl
          | some res =>
              simp only [hrec, Option.some.injEq, Prod.mk.injEq] at hl
              rcases hl with ⟨rfl, _⟩
              intro x hx
              rcases List.mem_cons.mp hx with rfl | hxm
              · exact lowerCdna3InstrRdna3_wf pc none ins hOk hLw
              · exact ih (pc + w₀.byteSize) hRestOk hrec x hxm
      | some tgt =>
          rw [hbr] at htp
          obtain ⟨tp, hlk, htpEq⟩ := htp
          subst htpEq
          simp only [hbr, hlk, Option.map_some, hLw] at hl
          cases hrec : lowerInstrsRdna3 tbl (pc + w₀.byteSize) rest with
          | none => simp [hrec] at hl
          | some res =>
              simp only [hrec, Option.some.injEq, Prod.mk.injEq] at hl
              rcases hl with ⟨rfl, _⟩
              intro x hx
              rcases List.mem_cons.mp hx with rfl | hxm
              · exact lowerCdna3InstrRdna3_wf pc (some tp) ins hOk hLw
              · exact ih (pc + w₀.byteSize) hRestOk hrec x hxm

theorem lowerBlocksRdna3_wf (tbl : List (Nat × Nat)) (pc : Nat) (blks : List Cdna3Block)
    {ws : List Rdna3DecodedWord} {offs : List (String × Nat)}
    (hok : BlocksRdna3Ok tbl pc blks)
    (hl : lowerBlocksRdna3 tbl pc blks = some (ws, offs)) :
    ∀ w ∈ ws, w.WellFormed := by
  induction blks generalizing pc ws offs with
  | nil =>
      simp only [lowerBlocksRdna3, Option.some.injEq, Prod.mk.injEq] at hl
      rcases hl with ⟨rfl, _⟩
      intro _ hm; cases hm
  | cons blk rest ih =>
      obtain ⟨hIns, hNextOk⟩ := hok
      unfold lowerBlocksRdna3 at hl
      cases h1 : lowerInstrsRdna3 tbl pc blk.instrs with
      | none => simp [h1] at hNextOk
      | some p1 =>
          simp only [h1] at hNextOk hl
          cases h2 : lowerBlocksRdna3 tbl p1.2 rest with
          | none => simp [h2] at hl
          | some p2 =>
              simp only [h2, Option.some.injEq, Prod.mk.injEq] at hl
              rcases hl with ⟨rfl, _⟩
              intro x hx
              rcases List.mem_append.mp hx with hm1 | hm2
              · exact lowerInstrsRdna3_wf tbl pc blk.instrs hIns h1 x hm1
              · exact ih p1.2 hNextOk h2 x hm2

/-- Structural instruction-list precondition ensuring `lowerInstrsCdna3` emits only well-formed words. -/
def InstrsCdna3Ok (tbl : List (Nat × Nat)) : Nat → List Cdna3Instr → Prop
  | _, [] => True
  | pc, ins :: rest =>
      ∃ tp? w,
        (match branchTargetId? ins with
         | some tgt => ∃ tp, lookupBlockPc tbl tgt = some tp ∧ tp? = some tp
         | none => tp? = none) ∧
        Cdna3InstrCdna3Ok pc tp? ins ∧
        lowerCdna3InstrCdna3 pc tp? ins = some w ∧
        InstrsCdna3Ok tbl (pc + w.byteSize) rest

def BlocksCdna3Ok (tbl : List (Nat × Nat)) (pc : Nat) : List Cdna3Block → Prop
  | [] => True
  | blk :: rest =>
      InstrsCdna3Ok tbl pc blk.instrs ∧
      match lowerInstrsCdna3 tbl pc blk.instrs with
      | some (_, pcNext) => BlocksCdna3Ok tbl pcNext rest
      | none => False

theorem lowerInstrsCdna3_wf (tbl : List (Nat × Nat)) (pc : Nat) (instrs : List Cdna3Instr)
    {ws : List Cdna3DecodedWord} {pcEnd : Nat}
    (hok : InstrsCdna3Ok tbl pc instrs)
    (hl : lowerInstrsCdna3 tbl pc instrs = some (ws, pcEnd)) :
    ∀ w ∈ ws, w.WellFormed := by
  induction instrs generalizing pc ws pcEnd with
  | nil =>
      simp only [lowerInstrsCdna3, Option.some.injEq, Prod.mk.injEq] at hl
      rcases hl with ⟨rfl, _⟩
      intro _ hm; cases hm
  | cons ins rest ih =>
      obtain ⟨tp?, w₀, htp, hOk, hLw, hRestOk⟩ := hok
      unfold lowerInstrsCdna3 at hl
      cases hbr : branchTargetId? ins with
      | none =>
          rw [hbr] at htp
          subst htp
          simp only [hbr, hLw] at hl
          cases hrec : lowerInstrsCdna3 tbl (pc + w₀.byteSize) rest with
          | none => simp [hrec] at hl
          | some res =>
              simp only [hrec, Option.some.injEq, Prod.mk.injEq] at hl
              rcases hl with ⟨rfl, _⟩
              intro x hx
              rcases List.mem_cons.mp hx with rfl | hxm
              · exact lowerCdna3InstrCdna3_wf pc none ins hOk hLw
              · exact ih (pc + w₀.byteSize) hRestOk hrec x hxm
      | some tgt =>
          rw [hbr] at htp
          obtain ⟨tp, hlk, htpEq⟩ := htp
          subst htpEq
          simp only [hbr, hlk, Option.map_some, hLw] at hl
          cases hrec : lowerInstrsCdna3 tbl (pc + w₀.byteSize) rest with
          | none => simp [hrec] at hl
          | some res =>
              simp only [hrec, Option.some.injEq, Prod.mk.injEq] at hl
              rcases hl with ⟨rfl, _⟩
              intro x hx
              rcases List.mem_cons.mp hx with rfl | hxm
              · exact lowerCdna3InstrCdna3_wf pc (some tp) ins hOk hLw
              · exact ih (pc + w₀.byteSize) hRestOk hrec x hxm

theorem lowerBlocksCdna3_wf (tbl : List (Nat × Nat)) (pc : Nat) (blks : List Cdna3Block)
    {ws : List Cdna3DecodedWord} {offs : List (String × Nat)}
    (hok : BlocksCdna3Ok tbl pc blks)
    (hl : lowerBlocksCdna3 tbl pc blks = some (ws, offs)) :
    ∀ w ∈ ws, w.WellFormed := by
  induction blks generalizing pc ws offs with
  | nil =>
      simp only [lowerBlocksCdna3, Option.some.injEq, Prod.mk.injEq] at hl
      rcases hl with ⟨rfl, _⟩
      intro _ hm; cases hm
  | cons blk rest ih =>
      obtain ⟨hIns, hNextOk⟩ := hok
      unfold lowerBlocksCdna3 at hl
      cases h1 : lowerInstrsCdna3 tbl pc blk.instrs with
      | none => simp [h1] at hNextOk
      | some p1 =>
          simp only [h1] at hNextOk hl
          cases h2 : lowerBlocksCdna3 tbl p1.2 rest with
          | none => simp [h2] at hl
          | some p2 =>
              simp only [h2, Option.some.injEq, Prod.mk.injEq] at hl
              rcases hl with ⟨rfl, _⟩
              intro x hx
              rcases List.mem_append.mp hx with hm1 | hm2
              · exact lowerInstrsCdna3_wf tbl pc blk.instrs hIns h1 x hm1
              · exact ih p1.2 hNextOk h2 x hm2

/-- Whole-program RDNA3 encoding soundness theorem: the serialized ELF `.text` byte stream emitted
by `encodeProgramRdna3Verified prog` decodes via `decodeRdna3Stream` to the exact lowered words `ws`. -/
theorem encodeProgramRdna3Verified_sound (prog : Cdna3Program)
    {bs : ByteArray} {ws : List Rdna3DecodedWord} {offs : List (String × Nat)}
    (hEnc : encodeProgramRdna3Verified prog = some (bs, ws, offs))
    (hWf : ∀ w ∈ ws, w.WellFormed) :
    decodeRdna3Stream bs = some ws := by
  unfold encodeProgramRdna3Verified at hEnc
  cases htbl : computeBlockPcsPure rdna3InstrByteSize prog.blocks with
  | none => simp [htbl] at hEnc
  | some tbl =>
      simp only [htbl] at hEnc
      cases hlo : lowerBlocksRdna3 tbl 0 prog.blocks with
      | none => simp [hlo] at hEnc
      | some res =>
          simp only [hlo, Option.some.injEq, Prod.mk.injEq] at hEnc
          rcases hEnc with ⟨rfl, rfl, _⟩
          exact decodeRdna3Stream_encodeWords res.1 hWf

theorem encodeProgramRdna3Verified_ok_sound (prog : Cdna3Program)
    {tbl : List (Nat × Nat)} {bs : ByteArray} {ws : List Rdna3DecodedWord} {offs : List (String × Nat)}
    (htbl : computeBlockPcsPure rdna3InstrByteSize prog.blocks = some tbl)
    (hok : BlocksRdna3Ok tbl 0 prog.blocks)
    (hEnc : encodeProgramRdna3Verified prog = some (bs, ws, offs)) :
    decodeRdna3Stream bs = some ws := by
  have hlo : lowerBlocksRdna3 tbl 0 prog.blocks = some (ws, offs) := by
    unfold encodeProgramRdna3Verified at hEnc
    rw [htbl] at hEnc
    cases hres : lowerBlocksRdna3 tbl 0 prog.blocks with
    | none => simp [hres] at hEnc
    | some res =>
        simp only [hres, Option.some.injEq, Prod.mk.injEq] at hEnc
        rcases hEnc with ⟨_, rfl, rfl⟩
        exact rfl
  exact encodeProgramRdna3Verified_sound prog hEnc (lowerBlocksRdna3_wf tbl 0 prog.blocks hok hlo)

/-- Whole-program CDNA3 encoding soundness theorem: the serialized ELF `.text` byte stream emitted
by `encodeProgramCdna3Verified prog` decodes via `decodeCdna3Stream` to the exact lowered words `ws`. -/
theorem encodeProgramCdna3Verified_sound (prog : Cdna3Program)
    {bs : ByteArray} {ws : List Cdna3DecodedWord} {offs : List (String × Nat)}
    (hEnc : encodeProgramCdna3Verified prog = some (bs, ws, offs))
    (hWf : ∀ w ∈ ws, w.WellFormed) :
    decodeCdna3Stream bs = some ws := by
  unfold encodeProgramCdna3Verified at hEnc
  cases htbl : computeBlockPcsPure cdna3InstrByteSizePure prog.blocks with
  | none => simp [htbl] at hEnc
  | some tbl =>
      simp only [htbl] at hEnc
      cases hlo : lowerBlocksCdna3 tbl 0 prog.blocks with
      | none => simp [hlo] at hEnc
      | some res =>
          simp only [hlo, Option.some.injEq, Prod.mk.injEq] at hEnc
          rcases hEnc with ⟨rfl, rfl, _⟩
          exact decodeCdna3Stream_encodeWords res.1 hWf

theorem encodeProgramCdna3Verified_ok_sound (prog : Cdna3Program)
    {tbl : List (Nat × Nat)} {bs : ByteArray} {ws : List Cdna3DecodedWord} {offs : List (String × Nat)}
    (htbl : computeBlockPcsPure cdna3InstrByteSizePure prog.blocks = some tbl)
    (hok : BlocksCdna3Ok tbl 0 prog.blocks)
    (hEnc : encodeProgramCdna3Verified prog = some (bs, ws, offs)) :
    decodeCdna3Stream bs = some ws := by
  have hlo : lowerBlocksCdna3 tbl 0 prog.blocks = some (ws, offs) := by
    unfold encodeProgramCdna3Verified at hEnc
    rw [htbl] at hEnc
    cases hres : lowerBlocksCdna3 tbl 0 prog.blocks with
    | none => simp [hres] at hEnc
    | some res =>
        simp only [hres, Option.some.injEq, Prod.mk.injEq] at hEnc
        rcases hEnc with ⟨_, rfl, rfl⟩
        exact rfl
  exact encodeProgramCdna3Verified_sound prog hEnc (lowerBlocksCdna3_wf tbl 0 prog.blocks hok hlo)

end OpLean.AMDGPU
