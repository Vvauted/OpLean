/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Llm.Verified

/-!
# Element-level specifications of lane kernels (`OpLean.Llm.Spec`)

The functional theorems of `OpLean.Llm.Verified` state that the compiled program's final HBM is the
statement denotation. This file turns the denotation into textbook element formulas, e.g. for
`pack_bf16`: output word `l` of workgroup `(wgX, wgY)` is the bf16x2 pair of the round-to-nearest-even
conversions of input elements `2l` and `2l + 1`.
-/

@[expose] public section

namespace OpLean.Llm

open OpLean OpLean.Lang OpLean.AMDGPU OpLean.High

variable [OpLean.Lang.HwFp]

/-- Round-to-nearest-even bf16 of an fp32 bit pattern, as computed by the kernels
(`x + 0x7FFF + ((x >> 16) & 1)`, high half; finite inputs). -/
def bf16RneHi (x : BitVec 32) : BitVec 16 :=
  (x + 0x7FFF#32 + ((x >>> 16) &&& 1#32)).extractLsb' 16 16

/-- Byte address of 32-bit word index `i` (32-bit index arithmetic) of the tensor at `p`. -/
def wordAddr (p : BitVec 64) (i : BitVec 32) : BitVec 64 :=
  p + (i <<< 2).zeroExtend 64

omit [OpLean.Lang.HwFp] in
theorem wordAddr_lane_inj (p : BitVec 64) (b : BitVec 32) (hb : b.toNat + 32 ≤ 2 ^ 30) :
    ∀ l₁ l₂ : Fin 32, wordAddr p (b + BitVec.ofNat 32 l₁.val) = wordAddr p (b + BitVec.ofNat 32 l₂.val) →
      l₁ = l₂ := by
  intro l₁ l₂ h
  simp only [wordAddr, BitVec.add_right_inj] at h
  have h2 := congrArg BitVec.toNat h
  have hl₁ := l₁.isLt
  have hl₂ := l₂.isLt
  simp only [BitVec.toNat_setWidth, BitVec.toNat_shiftLeft, BitVec.toNat_add, BitVec.toNat_ofNat] at h2
  apply Fin.ext
  have e1 : (b.toNat + l₁.val % 2 ^ 32) % 2 ^ 32 = b.toNat + l₁.val := by
    rw [Nat.mod_eq_of_lt (by omega : l₁.val < 2 ^ 32)]; exact Nat.mod_eq_of_lt (by omega)
  have e2 : (b.toNat + l₂.val % 2 ^ 32) % 2 ^ 32 = b.toNat + l₂.val := by
    rw [Nat.mod_eq_of_lt (by omega : l₂.val < 2 ^ 32)]; exact Nat.mod_eq_of_lt (by omega)
  rw [e1, e2, Nat.shiftLeft_eq, Nat.shiftLeft_eq] at h2
  have m1 : (b.toNat + l₁.val) * 2 ^ 2 % 2 ^ 32 % 2 ^ 64 = (b.toNat + l₁.val) * 4 := by
    rw [Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)]; rfl
  have m2 : (b.toNat + l₂.val) * 2 ^ 2 % 2 ^ 32 % 2 ^ 64 = (b.toNat + l₂.val) * 4 := by
    rw [Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)]; rfl
  rw [m1, m2] at h2
  omega

private theorem rne_bias_eq (c x : BitVec 32) (hc : c = 0x7FFF#32) :
    bvEvalValuOp .add
      (bvEvalValuOp .and_ (BitVec.ofNat 32 1)
        (bvEvalValuOp .shr (BitVec.ofNat 32 16) x (BitVec.ofNat 32 0)) (BitVec.ofNat 32 0))
      (bvEvalValuOp .add c x (BitVec.ofNat 32 0)) (BitVec.ofNat 32 0) =
    x + 0x7FFF#32 + ((x >>> 16) &&& 1#32) := by
  subst hc
  simp only [bvEvalValuOp]
  have h16 : (BitVec.ofNat 32 16).toNat &&& 31 = 16 := by decide
  rw [h16, BitVec.and_comm]
  ac_rfl

/-- **`pack_bf16` element specification.** For constants `u32s 4 = 0x7FFF`, `u32s 5 = 0x07060302`
and output indices that do not wrap (`wgX·xsOut + wgY·ysOut + 32 ≤ 2^30`), output word `l` of
workgroup `(wgX, wgY)` is `bf16x2(bf16(IN[i]), bf16(IN[i+1]))` with `i = wgX·xsIn + wgY·ysIn + 2l`
(32-bit index arithmetic), and no other word changes. -/
theorem packBf16_den_spec (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hbm : BitVec 64 → BitVec 32) (wgX wgY : BitVec 32)
    (h7 : u32s 4 = 0x7FFF#32) (hs : u32s 5 = 0x07060302#32)
    (hb : (wgX * u32s 2 + wgY * u32s 3).toNat + 32 ≤ 2 ^ 30) :
    let den := packBf16Stmt.den ⟨ptrs, u32s, wgX, wgY⟩ [] hbm
    let inW : Fin 32 → BitVec 32 := fun l => wgX * u32s 0 + wgY * u32s 1 + (BitVec.ofNat 32 l.val <<< 1)
    (∀ l : Fin 32,
      den (wordAddr (ptrs 1) (wgX * u32s 2 + wgY * u32s 3 + BitVec.ofNat 32 l.val)) =
        packBf16Pair (bf16RneHi (hbm (wordAddr (ptrs 0) (inW l))))
          (bf16RneHi (hbm (ptrs 0 + (4#32 + (inW l <<< 2)).zeroExtend 64)))) ∧
    (∀ a : BitVec 64,
      (∀ l : Fin 32, a ≠ wordAddr (ptrs 1) (wgX * u32s 2 + wgY * u32s 3 + BitVec.ofNat 32 l.val)) →
        den a = hbm a) := by
  intro den inW
  have h1 : (BitVec.ofNat 32 1).toNat &&& 31 = 1 := by decide
  have h2 : (BitVec.ofNat 32 2).toNat &&& 31 = 2 := by decide
  have hden : den = bvWriteLanes hbm
      (fun l => wordAddr (ptrs 1) (wgX * u32s 2 + wgY * u32s 3 + BitVec.ofNat 32 l.val))
      (fun l => packBf16Pair (bf16RneHi (hbm (wordAddr (ptrs 0) (inW l))))
        (bf16RneHi (hbm (ptrs 0 + (4#32 + (inW l <<< 2)).zeroExtend 64)))) := by
    have h10 : ¬ ((1 : Nat) = 0) := by decide
    simp only [den, packBf16Stmt, storePackB, LB.run, lbind, lstore, ldone,
      LStmt.den, LExp.den, E.aff, E.ld, E.shl, E.shr, E.band, E.add, E.mul, E.c, E.v, E.rne, E.perm,
      wordAddr, inW, List.nil_append, List.cons_append, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Option.getD_some, h10, ↓reduceIte, hs]
    have hsh1 : ∀ x : BitVec 32, bvEvalValuOp .shl (BitVec.ofNat 32 1) x 0#32 = x <<< 1 := by
      intro x; simp [bvEvalValuOp, h1]
    have hsh2 : ∀ x : BitVec 32, bvEvalValuOp .shl (BitVec.ofNat 32 2) x 0#32 = x <<< 2 := by
      intro x; simp [bvEvalValuOp, h2]
    have hadd : ∀ a b : BitVec 32, bvEvalValuOp .add a b 0#32 = a + b := fun _ _ => rfl
    have hmul : ∀ a b : BitVec 32, bvEvalValuOp .mulLo a b 0#32 = a * b := fun _ _ => rfl
    have hperm : ∀ a b c : BitVec 32, bvEvalValuOp .perm a b c = vPermB32 a b c := fun _ _ _ => rfl
    congr 1
    funext l
    rw [hperm, vPermB32_packBf16Pair, rne_bias_eq _ _ h7, rne_bias_eq _ _ h7]
    simp only [hsh1, hsh2, hadd, hmul, bf16RneHi]
  refine ⟨fun l => ?_, fun a ha => ?_⟩
  · rw [hden, bvWriteLanes_eq_of_inj _ _ _ (wordAddr_lane_inj _ _ hb) l]
  · rw [hden]
    exact bvWriteLanes_outside _ _ _ (fun l h => ha l h.symm)

end OpLean.Llm
