/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.Semantics
public import OpLean.Tensor.Spec
public import OpLean.Compiler.Language.Compile

/-!
# Tile reductions are per lane (`OpLean.Tile.ReduceLane`)

The hardware butterflies (`tileReduce`, `tileRowReduce16`) and the tensor specification
`Tensor.rowAllReduce` are per lane: lane `j` holds the butterfly fold `bfly comb (S i ·) k j`.
The tile semantics of `reduce` is **lane-free**: it stores the fold of lane `0`, finished by
`RedOp.finish` (the canonical NaN for the `f32` maximum), at every element of the row. For a commutative combine the lanes agree (`bfly_lane_indep`): every lane of a block of
`2^k` lanes holds the same value, e.g. the `u32` sum (`bfly_usum_lane_indep`). For non-commutative
combines (the `f32` maximum on two NaN operands, the `f32` FMA-sum on NaN payloads) the lanes may
disagree and the semantics keeps the lane index.

* `bfly_eq_wordButterfly`, `bfly_eq_rowAllReduce`: the tile butterfly of a word reduction is the
  word butterfly of `WordExpr.eval` and the per-lane `Tensor.rowAllReduce`.
* `exec_reduce_rows_eq_rowAllReduce`: the result of a word `reduce` along rows is
  `Tensor.rowAllReduce` of the source at lane `0` (in every lane).
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language OpLean.High OpLean.Compiler.Language

set_option linter.concreteInstances false

theorem shiftRight_xor_two_pow (i k : Nat) : (i ^^^ 2 ^ k) >>> k = (i >>> k) ^^^ 1 := by
  rw [Nat.shiftRight_xor_distrib, Nat.shiftRight_eq_div_pow (2 ^ k), Nat.div_self (Nat.two_pow_pos k)]

theorem xor_one_eq (x : Nat) : x ^^^ 1 = if x % 2 = 0 then x + 1 else x - 1 := by
  apply Nat.eq_of_testBit_eq
  intro n
  rcases Nat.mod_two_eq_zero_or_one x with h | h
  · rw [if_pos h]
    obtain ⟨y, rfl⟩ : ∃ y, x = 2 * y := ⟨x / 2, by omega⟩
    rw [show 2 * y + 1 = 1 + 2 * y by omega, Nat.testBit_xor]
    cases n with
    | zero => simp [Nat.testBit_zero]
    | succ n =>
        rw [Nat.testBit_succ, Nat.testBit_succ, Nat.testBit_succ]
        simp [Nat.mul_div_cancel_left, show (1 + 2 * y) / 2 = y by omega]
  · rw [if_neg (by omega)]
    obtain ⟨y, rfl⟩ : ∃ y, x = 2 * y + 1 := ⟨x / 2, by omega⟩
    rw [show 2 * y + 1 - 1 = 2 * y by omega, Nat.testBit_xor]
    cases n with
    | zero => simp [Nat.testBit_zero]
    | succ n =>
        rw [Nat.testBit_succ, Nat.testBit_succ, Nat.testBit_succ]
        simp [show (2 * y + 1) / 2 = y by omega]

/-- **Lanes agree for a commutative combine**: the butterfly view of lane `i` only depends on the
block `i >>> k` of `2^k` lanes. -/
theorem bfly_lane_indep (comb : Word → Word → Word) (hc : ∀ a b, comb a b = comb b a)
    (f : Nat → Word) : ∀ (k i j : Nat), i >>> k = j >>> k → bfly comb f k i = bfly comb f k j
  | 0, i, j, h => by simp only [Nat.shiftRight_zero] at h; rw [h]
  | k + 1, i, j, h => by
      simp only [bfly]
      have hx : (i >>> k) >>> 1 = (j >>> k) >>> 1 := by
        rw [Nat.shiftRight_add, Nat.shiftRight_add] at h; exact h
      have IH := bfly_lane_indep comb hc f k
      have hij : i >>> k = j >>> k ∨ i >>> k = (j >>> k) ^^^ 1 := by
        generalize i >>> k = x at hx ⊢
        generalize j >>> k = y at hx ⊢
        rw [Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow] at hx
        simp only [pow_one] at hx
        rw [xor_one_eq]; split <;> omega
      rcases hij with hij | hij
      · rw [IH i j hij, IH (i ^^^ 2 ^ k) (j ^^^ 2 ^ k) (by
          rw [shiftRight_xor_two_pow, shiftRight_xor_two_pow, hij])]
      · rw [IH i (j ^^^ 2 ^ k) (by rw [shiftRight_xor_two_pow, hij]),
          IH (i ^^^ 2 ^ k) j (by
            rw [shiftRight_xor_two_pow, hij, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]),
          hc]

/-- Every lane below `2^k` holds the view of lane `0` (commutative combine). -/
theorem bfly_lane_zero (comb : Word → Word → Word) (hc : ∀ a b, comb a b = comb b a)
    (f : Nat → Word) (k i : Nat) (hi : i < 2 ^ k) : bfly comb f k i = bfly comb f k 0 :=
  bfly_lane_indep comb hc f k i 0 (by
    rw [Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt hi, Nat.zero_div])

/-- The `u32` sum reduction: all lanes agree. -/
theorem bfly_usum_lane_indep (f : Nat → Word) (k i : Nat) (hi : i < 2 ^ k) :
    bfly (RedOp.word .usum).comb f k i = bfly (RedOp.word .usum).comb f k 0 :=
  bfly_lane_zero _ (fun a b => by simp [RedOp.comb, WordRedOp.combine, BitVec.add_comm]) f k i hi

/-- The tile butterfly of a word reduction is the word butterfly of `WordExpr.eval`. -/
theorem bfly_eq_wordButterfly (op : WordRedOp) (f : Nat → Word) :
    ∀ k i, bfly (RedOp.word op).comb f k i = wordButterfly op f k i
  | 0, _ => rfl
  | k + 1, i => by
      simp only [bfly, wordButterfly]
      rw [bfly_eq_wordButterfly op f k, bfly_eq_wordButterfly op f k]; rfl

/-- The tile butterfly of a word reduction is the per-lane row all-reduce of the tensor
specification. -/
theorem bfly_eq_rowAllReduce (op : WordRedOp) (X : Tensor.MatF32) (k i j : Nat) :
    bfly (RedOp.word op).comb (fun j' => X i j') k j =
      Tensor.rowAllReduce (wordRedOpToHReduceKind op) k X i j := by
  rw [bfly_eq_wordButterfly, wordButterfly_eq_butterflyTree]; rfl

/-- **The result of a word row reduction is `Tensor.rowAllReduce`** of the source tile (per lane). -/
theorem exec_reduce_rows_eq_rowAllReduce [HwFp] {M : ElemModel} {p : Prog} {E : Env}
    {st st' : BState} {dst src : Nat} {op : WordRedOp} {scratch : Option Nat} {Fs Fd : FBuf} {S : Tile}
    (hFs : p.frags[src]? = some Fs) (hFd : p.frags[dst]? = some Fd) (hS : st.fr src = some S)
    (h : exec M p E (.reduce dst src (.word op) .rows scratch) st = some st') :
    st'.fr dst = some (fun i _ => Tensor.rowAllReduce (wordRedOpToHReduceKind op) (Nat.log2 Fs.cols) S i 0) := by
  simp only [exec, hFs, hFd, hS] at h
  have hT : (fun i (_ : Nat) => Tensor.rowAllReduce (wordRedOpToHReduceKind op) (Nat.log2 Fs.cols) S i 0) =
      fun i _ => (RedOp.word op).finish (bfly (RedOp.word op).comb (fun j' => S i j') (Nat.log2 Fs.cols) 0) := by
    funext i j
    show _ = bfly (RedOp.word op).comb (fun j' => S i j') (Nat.log2 Fs.cols) 0
    rw [bfly_eq_rowAllReduce]
  rw [hT]
  cases scratch with
  | none => simp only [Option.some.injEq] at h; subst h; simp
  | some s => simp only [Option.some.injEq] at h; subst h; simp

end OpLean.TileLang
