/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.VerticalSoundness
public import OpLean.High.Tactic

/-!
# General Verification Automation for StrongIR Kernel Suites (`OpLean.High.SuiteAuto`)

Provides shared, non-overfitting proof combinators across Suites A-D:
- 64-bit elementwise HBM address injectivity (`suiteElemAddr64_inj`),
- single-wave and multi-wave register framing (`suiteSetReg_*`, `suiteSetWgReg_*`),
- standard 1/2/3/4/5-tensor descriptors (`mkTensors1`..`4`, `mkCondTensors2`..`3`), and
- general butterfly reduction congruence and bit-exact `.sum` / `.sumU32` equivalence lemmas
  (`suiteButterflyTree_congr_lt`, `suiteButterflyU32_eq_ofNat_bSumNat`, `suiteButterflyU32_eq_bv`).
-/

@[expose] public section

namespace OpLean.High.Suite

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High

variable [OpLean.Lang.HwFp]

omit [OpLean.Lang.HwFp] in
lemma suiteElemAddr64_inj {W : Nat} (p : BitVec 64) (wgX ctaThreads loopOff : Nat)
    (hBound : 4 * (wgX * ctaThreads + loopOff + W) < 2 ^ 32) :
    ∀ l₁ l₂ : Fin W,
      hElemAddr64 p wgX ctaThreads loopOff l₁.val = hElemAddr64 p wgX ctaThreads loopOff l₂.val →
      l₁ = l₂ := by
  intro l₁ l₂ hEq
  unfold hElemAddr64 at hEq
  have hSub : BitVec.ofNat 64 (4 * (wgX * ctaThreads + loopOff + l₁.val)) =
      BitVec.ofNat 64 (4 * (wgX * ctaThreads + loopOff + l₂.val)) := by
    simpa using congrArg (fun x => x - p) hEq
  have hNat := congrArg BitVec.toNat hSub
  have h64 : (2 ^ 32 : Nat) < 2 ^ 64 := by decide
  have hlt1 : 4 * (wgX * ctaThreads + loopOff + l₁.val) < 2 ^ 64 := by omega
  have hlt2 : 4 * (wgX * ctaThreads + loopOff + l₂.val) < 2 ^ 64 := by omega
  simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt1, Nat.mod_eq_of_lt hlt2] at hNat
  exact Fin.ext (by omega)

omit [OpLean.Lang.HwFp] in
lemma suiteSetReg_same {W : Nat} {t : Fin W → Nat → BitVec 32}
    {r : Nat} {f : Fin W → BitVec 32} {l : Fin W} :
    hSetReg t r f l r = f l := by simp [hSetReg]

omit [OpLean.Lang.HwFp] in
lemma suiteSetReg_ne {W : Nat} {t : Fin W → Nat → BitVec 32}
    {r r' : Nat} {f : Fin W → BitVec 32} {l : Fin W} (hne : r' ≠ r) :
    hSetReg t r f l r' = t l r' := by simp [hSetReg, hne]

omit [OpLean.Lang.HwFp] in
lemma suiteSetWgReg_same {NW W : Nat} {t : Fin NW → Fin W → Nat → BitVec 32}
    {r : Nat} {f : Fin NW → Fin W → BitVec 32} {w : Fin NW} {l : Fin W} :
    hSetWgReg t r f w l r = f w l := by simp [hSetWgReg]

omit [OpLean.Lang.HwFp] in
lemma suiteSetWgReg_ne {NW W : Nat} {t : Fin NW → Fin W → Nat → BitVec 32}
    {r r' : Nat} {f : Fin NW → Fin W → BitVec 32} {w : Fin NW} {l : Fin W} (hne : r' ≠ r) :
    hSetWgReg t r f w l r' = t w l r' := by simp [hSetWgReg, hne]

def mkTensors1 : List TensorLayout :=
  [ { name := "x", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := true }
  , { name := "y", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := false } ]

def mkTensors2 : List TensorLayout :=
  [ { name := "x", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := true }
  , { name := "y", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := true }
  , { name := "z", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := false } ]

def mkTensors3 : List TensorLayout :=
  [ { name := "a", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := true }
  , { name := "b", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := true }
  , { name := "c", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := true }
  , { name := "y", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := false } ]

def mkTensors4 : List TensorLayout :=
  [ { name := "a", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := true }
  , { name := "b", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := true }
  , { name := "c", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := true }
  , { name := "d", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := true }
  , { name := "y", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := false } ]

def mkCondTensors2 : List TensorLayout := mkTensors2
def mkCondTensors3 : List TensorLayout := mkTensors3

omit [OpLean.Lang.HwFp] in
lemma suiteButterflyTree_congr_lt (kind : HReduceKind) (f g : Nat → BitVec 32) (totalStages : Nat)
    (hfg : ∀ j < 2 ^ totalStages, f j = g j) :
    ∀ k ≤ totalStages, ∀ t < 2 ^ totalStages,
      butterflyTree kind f k t = butterflyTree kind g k t := by
  intro k
  induction k with
  | zero => intro _ t ht; exact hfg t ht
  | succ k ih =>
      intro hk t ht
      have hlt : 2 ^ k < 2 ^ totalStages := Nat.pow_lt_pow_right (by omega : 1 < 2) (by omega)
      have hxor : t ^^^ 2 ^ k < 2 ^ totalStages := Nat.xor_lt_two_pow ht hlt
      simp only [butterflyTree, ih (by omega) (t ^^^ 2 ^ k) hxor, ih (by omega) t ht]

omit [OpLean.Lang.HwFp] in
lemma suiteButterflyU32_eq_ofNat_bSumNat (valNat : Nat → Nat) :
    ∀ k t : Nat,
      butterflyTree .sumU32 (fun i => BitVec.ofNat 32 (valNat i)) k t =
        BitVec.ofNat 32 (bSumNat valNat k t) := by
  intro k
  induction k with
  | zero => intro t; rfl
  | succ k ih =>
      intro t
      simp only [butterflyTree, butterflyStepVal, HReduceKind.isFloat, Bool.false_eq_true, ↓reduceIte,
        (by decide : (HReduceKind.sumU32 == HReduceKind.fmax) = false),
        bSumNat, ih, bvEvalValuOp, BitVec.ofNat_add]

omit [OpLean.Lang.HwFp] in
lemma suiteButterflyU32_eq_bv (val : Nat → BitVec 32) :
    ∀ k t : Nat, t < 2 ^ k →
      butterflyTree .sumU32 val k t =
        BitVec.ofNat 32 ((List.range (2 ^ k)).foldl (fun s i => s + (val i).toNat) 0) := by
  intro k t ht
  have heq : ∀ j, j < 2 ^ k → val j = BitVec.ofNat 32 (val j).toNat := fun j _ => by simp
  rw [suiteButterflyTree_congr_lt .sumU32 val (fun i => BitVec.ofNat 32 (val i).toNat) k heq k
      (le_refl k) t ht,
    suiteButterflyU32_eq_ofNat_bSumNat, bSumNat_eq_range_sum _ k t ht]

omit [OpLean.Lang.HwFp] in
/-- Helper collapsing linear wave+lane indexing inside `butterflyTree` congruences for arbitrary workgroup sizes `NW`. -/
lemma suiteWgButterfly_congr {NW : Nat} (kind : HReduceKind) (f g : Nat → BitVec 32)
    (stages : Nat) (hPow : 2 ^ stages = NW * 32)
    (hfg : ∀ j < NW * 32, f j = g j) (w : Fin NW) (l : Fin 32) :
    butterflyTree kind f stages (w.val * 32 + l.val) =
      butterflyTree kind g stages (w.val * 32 + l.val) :=
  suiteButterflyTree_congr_lt kind f g stages (fun j hj => hfg j (by omega)) stages (le_refl _)
    (w.val * 32 + l.val) (by have := w.isLt; have := l.isLt; omega)

end OpLean.High.Suite
