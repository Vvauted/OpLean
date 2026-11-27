/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public meta import Lean.Elab.Tactic
public import RoofLean.Lang.BitVecMachineSem
public import RoofLean.Lang.SymbolicExec.Init

/-!
# Zero-Mathlib Word-Arithmetic & Declarative ABI Automation (`SymbolicExec.Word`)

Modeled directly on `Vvauted/Complexity`'s `Complexity/Tactic/Ram/Word.lean`, `Model.lean`,
and `ram_bindings` (adapted to strictly zero-Mathlib Lean 4 stdlib `BitVec 32 / 64`):

* **Exact-first `↓` bounded `BitVec` reduction** (`bv_toNat_add_of_lt`, `bv_toNat_sub_of_le`,
  `bv_toNat_mul_of_lt`, `bv_toNat_shl_of_lt`, `bv_toNat_zeroExtend_of_le`, `bv_toNat_ofNat_of_lt`)
  that discharges non-wrapping integer arithmetic using local range hypotheses before falling back
  to modular arithmetic.
* **Canonical `BitVec 32` / `BitVec 64` address folding** (`bv32_*_ofNat`, `bv64_add_ofNat_ofNat`,
  `bv64_add_cancel_eq_iff`, `bv32_lt_ofNat_iff`, shift/bitmask canonicalizers, `tile_cell_lt_2p32`).
* **Declarative AMDHSA kernarg packing (`packBvKernarg`)**: eliminates manual per-kernel
  `mkKernarg` definitions and `mkKernarg_0..mkKernarg_36` boilerplate lemmas via `@[roof_simps]`
  conditional reduction rules.
* **Tactics**:
  - `roof_bv_word [facts] (at loc)?`: focused unsigned `BitVec` → `Nat` normalization + `omega`.
  - `roof_bv_model [laws, facts] (at loc)?`: `roof_simps`/model rewrite followed by `roof_bv_word`.
-/

@[expose] public section

namespace RoofLean.Lang

-- ---------------------------------------------------------------------------
-- Exact-First `↓` Bounded `BitVec.toNat` Reductions
-- ---------------------------------------------------------------------------

theorem bv_toNat_ofNat_of_lt {w n : Nat} (hn : n < 2 ^ w) :
    (BitVec.ofNat w n).toNat = n := by
  simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hn]

theorem bv_toNat_add_of_lt {w : Nat} (x y : BitVec w) (h : x.toNat + y.toNat < 2 ^ w) :
    (x + y).toNat = x.toNat + y.toNat := by
  rw [BitVec.toNat_add, Nat.mod_eq_of_lt h]

theorem bv_toNat_sub_of_le {w : Nat} (x y : BitVec w) (h : y.toNat ≤ x.toNat) :
    (x - y).toNat = x.toNat - y.toNat := by
  have hx := x.isLt
  have hy := y.isLt
  rw [BitVec.toNat_sub,
    show 2 ^ w - y.toNat + x.toNat = (x.toNat - y.toNat) + 2 ^ w by omega,
    Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]

theorem bv_toNat_mul_of_lt {w : Nat} (x y : BitVec w) (h : x.toNat * y.toNat < 2 ^ w) :
    (x * y).toNat = x.toNat * y.toNat := by
  rw [BitVec.toNat_mul, Nat.mod_eq_of_lt h]

theorem bv_toNat_shl_of_lt {w : Nat} (x : BitVec w) {s : Nat} (h : x.toNat * 2 ^ s < 2 ^ w) :
    (x <<< s).toNat = x.toNat * 2 ^ s := by
  rw [BitVec.toNat_shiftLeft, Nat.shiftLeft_eq, Nat.mod_eq_of_lt h]

theorem bv_toNat_shr {w : Nat} (x : BitVec w) (s : Nat) :
    (x >>> s).toNat = x.toNat / 2 ^ s := by
  rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]

theorem bv_toNat_zeroExtend_of_le {w w' : Nat} (x : BitVec w) (hle : w ≤ w') :
    (x.zeroExtend w').toNat = x.toNat := by
  have hx := x.isLt
  have hpow : 2 ^ w ≤ 2 ^ w' := Nat.pow_le_pow_right (by decide : 0 < 2) hle
  simp only [BitVec.zeroExtend, BitVec.toNat_setWidth, Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le hx hpow)]

theorem bv_toNat_and_two_pow_sub_one {w k : Nat} (x : BitVec w) (hk : 2 ^ k - 1 < 2 ^ w) :
    (BitVec.ofNat w (2 ^ k - 1) &&& x).toNat = x.toNat % 2 ^ k := by
  rw [BitVec.toNat_and, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hk,
    Nat.and_comm, Nat.and_two_pow_sub_one_eq_mod]

-- ---------------------------------------------------------------------------
-- Canonical `BitVec 32` / `BitVec 64` Arithmetic & Pointer Algebra
-- ---------------------------------------------------------------------------

theorem bv32_add_ofNat (a b : Nat) :
    BitVec.ofNat 32 a + BitVec.ofNat 32 b = BitVec.ofNat 32 (a + b) := by
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_add, BitVec.toNat_ofNat, Nat.add_mod_mod, Nat.mod_add_mod]

theorem bv32_mul_ofNat (a b : Nat) :
    BitVec.ofNat 32 a * BitVec.ofNat 32 b = BitVec.ofNat 32 (a * b) := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_mul, BitVec.toNat_ofNat, BitVec.toNat_ofNat, ← Nat.mul_mod, BitVec.toNat_ofNat]

theorem bv32_shl_ofNat (a s : Nat) :
    BitVec.ofNat 32 a <<< s = BitVec.ofNat 32 (a * 2 ^ s) := by
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_shiftLeft, BitVec.toNat_ofNat, Nat.shiftLeft_eq]
  rw [Nat.mod_mul_mod]

theorem bv32_shr_ofNat (a s : Nat) (ha : a < 2 ^ 32) :
    BitVec.ofNat 32 a >>> s = BitVec.ofNat 32 (a / 2 ^ s) := by
  apply BitVec.eq_of_toNat_eq
  have hlt : a / 2 ^ s < 2 ^ 32 := Nat.lt_of_le_of_lt (Nat.div_le_self a (2 ^ s)) ha
  rw [BitVec.toNat_ushiftRight, BitVec.toNat_ofNat, Nat.mod_eq_of_lt ha,
    Nat.shiftRight_eq_div_pow, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt]

theorem bv32_xor_ofNat (a b : Nat) (ha : a < 2 ^ 32) (hb : b < 2 ^ 32) :
    BitVec.ofNat 32 a ^^^ BitVec.ofNat 32 b = BitVec.ofNat 32 (a ^^^ b) := by
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_xor, BitVec.toNat_ofNat, Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb]
  have hlt : a ^^^ b < 2 ^ 32 := Nat.xor_lt_two_pow (n := 32) ha hb
  exact (Nat.mod_eq_of_lt hlt).symm

theorem bv32_and_mask_ofNat (a k : Nat) (ha : a < 2 ^ 32) (hk : 2 ^ k - 1 < 2 ^ 32) :
    BitVec.ofNat 32 (2 ^ k - 1) &&& BitVec.ofNat 32 a = BitVec.ofNat 32 (a % 2 ^ k) := by
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_and, BitVec.toNat_ofNat, Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hk]
  rw [Nat.and_comm, Nat.and_two_pow_sub_one_eq_mod]
  have hpow : 0 < 2 ^ k := Nat.two_pow_pos k
  have hmod_lt : a % 2 ^ k < 2 ^ 32 := Nat.lt_of_lt_of_le (Nat.mod_lt a hpow) (by omega)
  exact (Nat.mod_eq_of_lt hmod_lt).symm

theorem bv32_and_mask_of_lt {a k : Nat} (ha : a < 2 ^ k) (hk : 2 ^ k ≤ 2 ^ 32) :
    BitVec.ofNat 32 (2 ^ k - 1) &&& BitVec.ofNat 32 a = BitVec.ofNat 32 a := by
  have ha32 : a < 2 ^ 32 := Nat.lt_of_lt_of_le ha hk
  have hk1 : 2 ^ k - 1 < 2 ^ 32 := by have := Nat.two_pow_pos k; omega
  rw [bv32_and_mask_ofNat a k ha32 hk1, Nat.mod_eq_of_lt ha]

theorem bv32_zeroExtend64_ofNat (a : Nat) (ha : a < 2 ^ 32) :
    (BitVec.ofNat 32 a).zeroExtend 64 = BitVec.ofNat 64 a := by
  apply BitVec.eq_of_toNat_eq
  rw [bv_toNat_zeroExtend_of_le _ (by omega), bv_toNat_ofNat_of_lt ha,
    bv_toNat_ofNat_of_lt (Nat.lt_trans ha (by decide : 2 ^ 32 < 2 ^ 64))]

theorem bv32_lt_ofNat_iff (a b : Nat) (ha : a < 2 ^ 32) (hb : b < 2 ^ 32) :
    BitVec.ofNat 32 a < BitVec.ofNat 32 b ↔ a < b := by
  rw [BitVec.lt_def, bv_toNat_ofNat_of_lt ha, bv_toNat_ofNat_of_lt hb]

theorem bv32_eq_ofNat_iff (a b : Nat) (ha : a < 2 ^ 32) (hb : b < 2 ^ 32) :
    BitVec.ofNat 32 a = BitVec.ofNat 32 b ↔ a = b := by
  constructor
  · intro h
    have ht := congrArg BitVec.toNat h
    rw [bv_toNat_ofNat_of_lt ha, bv_toNat_ofNat_of_lt hb] at ht
    exact ht
  · rintro rfl; rfl

theorem bv64_add_left_cancel {a b c : BitVec 64} (h : a + b = a + c) : b = c := by
  apply BitVec.eq_of_toNat_eq
  have ht := congrArg BitVec.toNat h
  simp only [BitVec.toNat_add] at ht
  omega

theorem bv64_add_ofNat_ofNat (p : BitVec 64) (a b : Nat) :
    p + BitVec.ofNat 64 a + BitVec.ofNat 64 b = p + BitVec.ofNat 64 (a + b) := by
  rw [BitVec.add_assoc, ← BitVec.ofNat_add]

theorem bv64_add_ofNat_right (p : BitVec 64) (a b c : Nat) :
    p + BitVec.ofNat 64 a + (BitVec.ofNat 64 b + BitVec.ofNat 64 c) =
      p + BitVec.ofNat 64 (a + b + c) := by
  rw [← BitVec.ofNat_add b c, BitVec.add_assoc, ← BitVec.ofNat_add a (b + c), Nat.add_assoc]

theorem bv64_add_cancel_eq_iff (p : BitVec 64) (a b : Nat)
    (ha : a < 2 ^ 64) (hb : b < 2 ^ 64) :
    p + BitVec.ofNat 64 a = p + BitVec.ofNat 64 b ↔ a = b := by
  constructor
  · intro h
    have hc := bv64_add_left_cancel h
    have ht := congrArg BitVec.toNat hc
    rw [bv_toNat_ofNat_of_lt ha, bv_toNat_ofNat_of_lt hb] at ht
    exact ht
  · rintro rfl; rfl

theorem bv64_add_zero_eq_iff (p : BitVec 64) (b : Nat) (hb : b < 2 ^ 64) :
    p = p + BitVec.ofNat 64 b ↔ 0 = b := by
  constructor
  · intro h
    have h0 : p + BitVec.ofNat 64 0 = p + BitVec.ofNat 64 b := by simpa [BitVec.add_zero] using h
    exact (bv64_add_cancel_eq_iff p 0 b (by decide) hb).mp h0
  · rintro rfl; simp

theorem bv64_ofNat_add_zero_eq_iff (p : BitVec 64) (a : Nat) (ha : a < 2 ^ 64) :
    p + BitVec.ofNat 64 a = p ↔ a = 0 := by
  constructor
  · intro h
    have h0 : p + BitVec.ofNat 64 a = p + BitVec.ofNat 64 0 := by simpa [BitVec.add_zero] using h
    exact (bv64_add_cancel_eq_iff p a 0 ha (by decide)).mp h0
  · rintro rfl; simp

-- Canonical literal shift counts & power-of-two masks produced by RDNA3/CDNA3 VALU lowering
theorem bv32_shift_mod_1 : (1#32).toNat % 32 = 1 := by decide
theorem bv32_shift_mod_2 : (2#32).toNat % 32 = 2 := by decide
theorem bv32_shift_mod_3 : (3#32).toNat % 32 = 3 := by decide
theorem bv32_shift_mod_4 : (4#32).toNat % 32 = 4 := by decide
theorem bv32_shift_mod_5 : (5#32).toNat % 32 = 5 := by decide
theorem bv32_shift_mod_6 : (6#32).toNat % 32 = 6 := by decide
theorem bv32_shift_mod_7 : (7#32).toNat % 32 = 7 := by decide
theorem bv32_shift_mod_8 : (8#32).toNat % 32 = 8 := by decide

theorem bv32_mask_1 : (1#32 : BitVec 32) = BitVec.ofNat 32 (2 ^ 1 - 1) := rfl
theorem bv32_mask_3 : (3#32 : BitVec 32) = BitVec.ofNat 32 (2 ^ 2 - 1) := rfl
theorem bv32_mask_7 : (7#32 : BitVec 32) = BitVec.ofNat 32 (2 ^ 3 - 1) := rfl
theorem bv32_mask_15 : (15#32 : BitVec 32) = BitVec.ofNat 32 (2 ^ 4 - 1) := rfl
theorem bv32_mask_31 : (31#32 : BitVec 32) = BitVec.ofNat 32 (2 ^ 5 - 1) := rfl
theorem bv32_mask_63 : (63#32 : BitVec 32) = BitVec.ofNat 32 (2 ^ 6 - 1) := rfl

/-- Reusable 32-bit byte-offset non-overflow bound for arbitrary 2D `32×32`-tiled kernels. -/
theorem tile_cell_lt_2p32 (rows cols rowTile colTile r c : Nat)
    (hrTile : rowTile < rows) (hcTile : colTile < cols)
    (hr : r < 32) (hc : c < 32) (hdim : rows * cols < 2 ^ 20) :
    4 * ((rowTile * 32 + r) * (32 * cols) + colTile * 32 + c) < 2 ^ 32 := by
  have h1 : rowTile * 32 + r + 1 ≤ 32 * rows := by omega
  have h2 : colTile * 32 + c < 32 * cols := by omega
  have hmul : (rowTile * 32 + r + 1) * (32 * cols) ≤ (32 * rows) * (32 * cols) :=
    Nat.mul_le_mul_right _ h1
  have hstep : (rowTile * 32 + r) * (32 * cols) + (32 * cols) =
      (rowTile * 32 + r + 1) * (32 * cols) := by
    simp only [Nat.add_mul, Nat.one_mul, Nat.add_assoc]
  have hflat : (32 * rows) * (32 * cols) = 1024 * (rows * cols) := by
    calc (32 * rows) * (32 * cols)
        = (32 * 32) * (rows * cols) := by
            rw [Nat.mul_assoc, Nat.mul_left_comm rows 32 cols, ← Nat.mul_assoc 32 32]
      _ = 1024 * (rows * cols) := rfl
  omega

-- ---------------------------------------------------------------------------
-- Declarative AMDHSA Kernarg ABI Packer (`ram_bindings` counterpart)
-- ---------------------------------------------------------------------------

/-- Declarative typed entry for an AMDHSA kernarg buffer (`ptr` = `u64`, scalar = `u32`). -/
inductive BvKernargVal where
  | u64 (p : BitVec 64)
  | u32 (v : BitVec 32)
  deriving Repr

/-- Declaratively packs an `(offset, BvKernargVal)` specification into a byte-indexed
`Nat → BitVec 32` kernarg reader with conditional O(1) `@[roof_simps]` lookup rules. -/
def packBvKernarg : List (Nat × BvKernargVal) → Nat → BitVec 32
  | [], _ => 0#32
  | (off, .u64 p) :: rest, a =>
      if a == off then (bvSplitPtr64 p).1
      else if a == off + 4 then (bvSplitPtr64 p).2
      else packBvKernarg rest a
  | (off, .u32 v) :: rest, a =>
      if a == off then v
      else packBvKernarg rest a

@[roof_simps, simp] theorem packBvKernarg_nil (a : Nat) :
    packBvKernarg [] a = 0#32 := rfl

@[roof_simps, simp] theorem packBvKernarg_u64_lo {off a : Nat} (p : BitVec 64)
    (rest : List (Nat × BvKernargVal)) (h : a = off) :
    packBvKernarg ((off, .u64 p) :: rest) a = (bvSplitPtr64 p).1 := by
  subst h; simp [packBvKernarg]

@[roof_simps, simp] theorem packBvKernarg_u64_hi {off a : Nat} (p : BitVec 64)
    (rest : List (Nat × BvKernargVal)) (h : a = off + 4) :
    packBvKernarg ((off, .u64 p) :: rest) a = (bvSplitPtr64 p).2 := by
  subst h
  have hne : (off + 4 == off) = false := beq_false_of_ne (by omega)
  simp [packBvKernarg, hne]

@[roof_simps, simp] theorem packBvKernarg_u64_skip {off a : Nat} (p : BitVec 64)
    (rest : List (Nat × BvKernargVal)) (h1 : a ≠ off) (h2 : a ≠ off + 4) :
    packBvKernarg ((off, .u64 p) :: rest) a = packBvKernarg rest a := by
  have hb1 : (a == off) = false := beq_false_of_ne h1
  have hb2 : (a == off + 4) = false := beq_false_of_ne h2
  simp [packBvKernarg, hb1, hb2]

@[roof_simps, simp] theorem packBvKernarg_u32_hit {off a : Nat} (v : BitVec 32)
    (rest : List (Nat × BvKernargVal)) (h : a = off) :
    packBvKernarg ((off, .u32 v) :: rest) a = v := by
  subst h; simp [packBvKernarg]

@[roof_simps, simp] theorem packBvKernarg_u32_skip {off a : Nat} (v : BitVec 32)
    (rest : List (Nat × BvKernargVal)) (h : a ≠ off) :
    packBvKernarg ((off, .u32 v) :: rest) a = packBvKernarg rest a := by
  have hb : (a == off) = false := beq_false_of_ne h
  simp [packBvKernarg, hb]

inductive NatKernargVal where
  | u64 (p : Nat)
  | u32 (v : Nat)

def packNatKernarg : List (Nat × NatKernargVal) → Nat → Nat
  | [], _ => 0
  | (off, .u64 p) :: rest, a =>
      if a == off then (splitPtr64 p).1
      else if a == off + 4 then (splitPtr64 p).2
      else packNatKernarg rest a
  | (off, .u32 v) :: rest, a =>
      if a == off then v
      else packNatKernarg rest a

@[roof_simps, simp] theorem packNatKernarg_nil (a : Nat) :
    packNatKernarg [] a = 0 := rfl

@[roof_simps, simp] theorem packNatKernarg_u64_lo {off a : Nat} (p : Nat)
    (rest : List (Nat × NatKernargVal)) (h : a = off) :
    packNatKernarg ((off, .u64 p) :: rest) a = (splitPtr64 p).1 := by
  subst h; simp [packNatKernarg]

@[roof_simps, simp] theorem packNatKernarg_u64_hi {off a : Nat} (p : Nat)
    (rest : List (Nat × NatKernargVal)) (h : a = off + 4) :
    packNatKernarg ((off, .u64 p) :: rest) a = (splitPtr64 p).2 := by
  subst h
  have hne : (off + 4 == off) = false := beq_false_of_ne (by omega)
  simp [packNatKernarg, hne]

@[roof_simps, simp] theorem packNatKernarg_u64_skip {off a : Nat} (p : Nat)
    (rest : List (Nat × NatKernargVal)) (h1 : a ≠ off) (h2 : a ≠ off + 4) :
    packNatKernarg ((off, .u64 p) :: rest) a = packNatKernarg rest a := by
  have hb1 : (a == off) = false := beq_false_of_ne h1
  have hb2 : (a == off + 4) = false := beq_false_of_ne h2
  simp [packNatKernarg, hb1, hb2]

@[roof_simps, simp] theorem packNatKernarg_u32_hit {off a : Nat} (v : Nat)
    (rest : List (Nat × NatKernargVal)) (h : a = off) :
    packNatKernarg ((off, .u32 v) :: rest) a = v := by
  subst h; simp [packNatKernarg]

@[roof_simps, simp] theorem packNatKernarg_u32_skip {off a : Nat} (v : Nat)
    (rest : List (Nat × NatKernargVal)) (h : a ≠ off) :
    packNatKernarg ((off, .u32 v) :: rest) a = packNatKernarg rest a := by
  have hb : (a == off) = false := beq_false_of_ne h
  simp [packNatKernarg, hb]

end RoofLean.Lang

public meta section

open Lean.Parser.Tactic

/-- `roof_bv_word [facts] (at loc)?`:
Translates `BitVec 32 / 64` word, shift, bitmask, zero-extension, and pointer arithmetic
into exact `Nat` arithmetic using local range hypotheses (`↓` bounded rules first, then
exact modular fallback) and discharges linear goals with `omega`. -/
syntax (name := roofBvWord) "roof_bv_word"
  (" [" (Lean.Parser.Tactic.simpStar <|> Lean.Parser.Tactic.simpErase <|>
    Lean.Parser.Tactic.simpLemma),* "]")? (location)? : tactic

macro_rules
  | `(tactic| roof_bv_word $[$loc:location]?) => `(tactic| roof_bv_word [] $[$loc]?)
  | `(tactic| roof_bv_word [$args,*] $[$loc:location]?) =>
      `(tactic|
        (simp (config := { failIfUnchanged := false })
          (disch := first | omega | rfl) only
          [RoofLean.Lang.bv32_shift_mod_1, RoofLean.Lang.bv32_shift_mod_2,
            RoofLean.Lang.bv32_shift_mod_3, RoofLean.Lang.bv32_shift_mod_4,
            RoofLean.Lang.bv32_shift_mod_5, RoofLean.Lang.bv32_shift_mod_6,
            RoofLean.Lang.bv32_shift_mod_7, RoofLean.Lang.bv32_shift_mod_8,
            RoofLean.Lang.bv32_mask_1, RoofLean.Lang.bv32_mask_3,
            RoofLean.Lang.bv32_mask_7, RoofLean.Lang.bv32_mask_15,
            RoofLean.Lang.bv32_mask_31, RoofLean.Lang.bv32_mask_63,
            RoofLean.Lang.bv32_and_mask_of_lt, RoofLean.Lang.bv32_and_mask_ofNat,
            RoofLean.Lang.bv32_add_ofNat, RoofLean.Lang.bv32_mul_ofNat,
            RoofLean.Lang.bv32_shl_ofNat, RoofLean.Lang.bv32_shr_ofNat,
            RoofLean.Lang.bv32_xor_ofNat, RoofLean.Lang.bv32_zeroExtend64_ofNat,
            RoofLean.Lang.bv64_add_ofNat_ofNat, RoofLean.Lang.bv64_add_ofNat_right,
            RoofLean.Lang.bv64_add_cancel_eq_iff, RoofLean.Lang.bv64_add_zero_eq_iff,
            RoofLean.Lang.bv64_ofNat_add_zero_eq_iff,
            RoofLean.Lang.bv32_lt_ofNat_iff, RoofLean.Lang.bv32_eq_ofNat_iff,
            BitVec.add_zero, BitVec.zero_add,
            Nat.reduceAdd, Nat.reduceSub, Nat.reduceMul, Nat.reduceDiv,
            Nat.reduceMod, Nat.reducePow, $args,*] $[$loc]?
         <;> simp (config := { failIfUnchanged := false })
          (disch := first | omega | rfl) only
          [↓RoofLean.Lang.bv_toNat_add_of_lt, ↓RoofLean.Lang.bv_toNat_sub_of_le,
            ↓RoofLean.Lang.bv_toNat_mul_of_lt, ↓RoofLean.Lang.bv_toNat_shl_of_lt,
            ↓RoofLean.Lang.bv_toNat_zeroExtend_of_le, ↓RoofLean.Lang.bv_toNat_ofNat_of_lt,
            ↓RoofLean.Lang.bv_toNat_shr, ↓RoofLean.Lang.bv_toNat_and_two_pow_sub_one,
            BitVec.toNat_eq, BitVec.lt_def, BitVec.le_def,
            BitVec.toNat_add, BitVec.toNat_sub, BitVec.toNat_mul,
            BitVec.toNat_shiftLeft, BitVec.toNat_ushiftRight,
            BitVec.zeroExtend, BitVec.toNat_setWidth,
            BitVec.toNat_and, BitVec.toNat_ofNat,
            Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow,
            Nat.and_two_pow_sub_one_eq_mod,
            Nat.reduceAdd, Nat.reduceSub, Nat.reduceMul, Nat.reduceDiv,
            Nat.reduceMod, Nat.reducePow, $args,*] $[$loc]?
         <;> simp (config := { failIfUnchanged := false })
          (disch := first | omega | rfl) only
          [Nat.mod_eq_of_lt, Nat.reduceAdd, Nat.reduceSub, Nat.reduceMul,
            Nat.reduceDiv, Nat.reduceMod, Nat.reducePow, $args,*] $[$loc]?
         <;> try omega))

/-- `roof_bv_model [laws, facts] (at loc)?`:
Rewrites state observations via `@[roof_simps]` + user model equations and then runs
`roof_bv_word` to resolve `BitVec` address and index algebra. -/
syntax (name := roofBvModel) "roof_bv_model"
  (" [" (Lean.Parser.Tactic.simpStar <|> Lean.Parser.Tactic.simpErase <|>
    Lean.Parser.Tactic.simpLemma),* "]")? (location)? : tactic

macro_rules
  | `(tactic| roof_bv_model $[$loc:location]?) => `(tactic| roof_bv_model [] $[$loc]?)
  | `(tactic| roof_bv_model [$args,*] $[$loc:location]?) =>
      `(tactic|
        (simp (config := { failIfUnchanged := false })
          (disch := first | omega | rfl) only [roof_simps, $args,*] $[$loc]?
         <;> try roof_bv_word [$args,*] $[$loc]?))

-- Regression self-checks verifying `roof_bv_word`, `roof_bv_model`, and `packBvKernarg`
example (wgX : Nat) (hwg : wgX < 2 ^ 25) (l : Fin 32) :
    ((BitVec.ofNat 32 wgX <<< 5 + BitVec.ofNat 32 l.val) <<< ((2#32).toNat % 32)).zeroExtend 64 =
      BitVec.ofNat 64 (4 * (wgX * 32 + l.val)) := by
  have hl := l.isLt
  roof_bv_word

example (l : Fin 32) :
    (BitVec.ofNat 32 l.val >>> ((4#32).toNat % 32) <<< ((6#32).toNat % 32) +
      (15#32 &&& BitVec.ofNat 32 l.val) <<< ((2#32).toNat % 32)).zeroExtend 64 =
      BitVec.ofNat 64 (64 * (l.val / 16) + 4 * (l.val % 16)) := by
  have hl := l.isLt
  roof_bv_word

example (a b : BitVec 64) (m : BitVec 32) :
    RoofLean.Lang.packBvKernarg [(0, .u64 a), (8, .u64 b), (16, .u32 m)] 12 =
      (RoofLean.Lang.bvSplitPtr64 b).2 := by
  roof_bv_model

end
