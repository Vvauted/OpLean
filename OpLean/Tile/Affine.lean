/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import Mathlib.Tactic.Ring

/-!
# Tile language: size expressions and affine indices (`OpLean.Tile.Affine`)

* `Lin` — a **size expression**: a linear form with natural coefficients over the launch
  parameters `P : ℕ → ℕ` (`[c₀, c₁, …] ↦ c₀ + Σ cᵢ₊₁ · P i`). Tensor shapes, strides, offsets,
  grid dimensions and loop trip counts are size expressions, so shapes are symbolic in the launch.
  `Lin.Le a b` (coefficient-wise `≤`) is decidable (`Lin.leB`) and implies `a ≤ b` under every
  launch (`Lin.Le.eval_le`).
* `AExpr` — an **affine index** `c + cx·bx + cy·by + Σ itsₖ·iₖ` over the block ids and the loop
  iterators, with constant natural coefficients. Tile origins in global views are affine indices.
* `AExpr.hi` — a size-expression upper bound of an affine index over the block grid and the trip
  counts of the iterators in scope; `AExpr.eval_add_slack_le` is the bound lemma used by the
  type system's in-bounds and ownership checks.
-/

@[expose] public section

namespace OpLean.TileLang

/-- Weighted sum of a coefficient list from position `k` (`Σ l[n] · w (k + n)`). -/
def wsum (w : Nat → Nat) : Nat → List Nat → Nat
  | _, [] => 0
  | k, c :: cs => c * w k + wsum w (k + 1) cs

theorem wsum_mono (w : Nat → Nat) :
    ∀ (k : Nat) (a b : List Nat), (∀ i, a.getD i 0 ≤ b.getD i 0) → wsum w k a ≤ wsum w k b
  | _, [], _, _ => Nat.zero_le _
  | k, x :: xs, [], h => by
      have hx : x = 0 := by have := h 0; simpa using this
      have hxs : ∀ i, xs.getD i 0 ≤ ([] : List Nat).getD i 0 := fun i => by
        have := h (i + 1); simpa using this
      have := wsum_mono w (k + 1) xs [] hxs
      simp only [wsum, hx, Nat.zero_mul, Nat.zero_add] at this ⊢; exact this
  | k, x :: xs, y :: ys, h => by
      have hx : x ≤ y := by have := h 0; simpa using this
      have hxs : ∀ i, xs.getD i 0 ≤ ys.getD i 0 := fun i => by have := h (i + 1); simpa using this
      have := wsum_mono w (k + 1) xs ys hxs
      simp only [wsum]
      have := Nat.mul_le_mul_right (w k) hx
      omega

/-! ## Size expressions -/

/-- A size expression: coefficient list, position 0 = constant, position `i + 1` = parameter `i`. -/
abbrev Lin := List Nat

namespace Lin

/-- Weight of coefficient position `k` under the parameter valuation `P`. -/
def wt (P : Nat → Nat) : Nat → Nat
  | 0 => 1
  | k + 1 => P k

/-- Value of a size expression under the launch parameters `P`. -/
def eval (P : Nat → Nat) (a : Lin) : Nat := wsum (wt P) 0 a

def const (n : Nat) : Lin := [n]

/-- `k · P i`. -/
def param (i : Nat) (k : Nat := 1) : Lin := 0 :: (List.replicate i 0 ++ [k])

def add : Lin → Lin → Lin
  | [], b => b
  | a, [] => a
  | x :: xs, y :: ys => (x + y) :: add xs ys

def smul (k : Nat) (a : Lin) : Lin := a.map (k * ·)

/-- Coefficient-wise `≤` (decidable form). -/
def leB : Lin → Lin → Bool
  | [], _ => true
  | x :: xs, [] => x == 0 && leB xs []
  | x :: xs, y :: ys => decide (x ≤ y) && leB xs ys

/-- Coefficient-wise `≤`. -/
def Le (a b : Lin) : Prop := ∀ i, a.getD i 0 ≤ b.getD i 0

theorem leB_iff : ∀ a b : Lin, leB a b = true ↔ Le a b
  | [], b => by simp [leB, Le]
  | x :: xs, [] => by
      rw [leB, Bool.and_eq_true, beq_iff_eq, leB_iff xs []]
      constructor
      · rintro ⟨rfl, h⟩ i
        cases i with
        | zero => simp
        | succ i => simpa using h i
      · intro h
        exact ⟨by simpa using h 0, fun i => by simpa using h (i + 1)⟩
  | x :: xs, y :: ys => by
      rw [leB, Bool.and_eq_true, decide_eq_true_iff, leB_iff xs ys]
      constructor
      · rintro ⟨h0, h⟩ i
        cases i with
        | zero => simpa using h0
        | succ i => simpa using h i
      · intro h
        exact ⟨by simpa using h 0, fun i => by simpa using h (i + 1)⟩

instance (a b : Lin) : Decidable (Le a b) := decidable_of_iff _ (leB_iff a b)

theorem Le.eval_le {a b : Lin} (h : Le a b) (P : Nat → Nat) : a.eval P ≤ b.eval P :=
  wsum_mono _ 0 a b h

theorem wsum_add (w : Nat → Nat) : ∀ (k : Nat) (a b : Lin), wsum w k (add a b) = wsum w k a + wsum w k b
  | _, [], b => by simp [add, wsum]
  | _, _ :: _, [] => by simp [add, wsum]
  | k, x :: xs, y :: ys => by
      simp only [add, wsum, wsum_add w (k + 1) xs ys, Nat.add_mul]; omega

theorem eval_add (P : Nat → Nat) (a b : Lin) : (add a b).eval P = a.eval P + b.eval P :=
  wsum_add _ 0 a b

theorem wsum_smul (w : Nat → Nat) (m : Nat) : ∀ (k : Nat) (a : Lin), wsum w k (smul m a) = m * wsum w k a
  | _, [] => by simp [smul, wsum]
  | k, x :: xs => by
      have := wsum_smul w m (k + 1) xs
      simp only [smul, List.map_cons, wsum] at this ⊢
      rw [this, Nat.mul_add, Nat.mul_assoc]

theorem eval_smul (P : Nat → Nat) (m : Nat) (a : Lin) : (smul m a).eval P = m * a.eval P :=
  wsum_smul _ m 0 a

@[simp] theorem eval_const (P : Nat → Nat) (n : Nat) : (const n).eval P = n := by
  simp [eval, const, wsum, wt]

@[simp] theorem eval_nil (P : Nat → Nat) : eval P [] = 0 := rfl

end Lin

/-! ## Affine indices -/

/-- Affine index `c + cx·bx + cy·by + Σ itsₖ·iₖ` (block ids `bx, by`, loop iterators `iₖ`). -/
structure AExpr where
  c : Nat := 0
  cx : Nat := 0
  cy : Nat := 0
  its : List Nat := []
  deriving Repr, DecidableEq, Inhabited

namespace AExpr

/-- Constant affine index. -/
def k (n : Nat) : AExpr := { c := n }

/-- `m · iterator i` (plus constant `c`). -/
def iter (i m : Nat) (c : Nat := 0) : AExpr := { c := c, its := List.replicate i 0 ++ [m] }

/-- Value under block ids `(bx, by)` and iterator valuation `I`. -/
def eval (e : AExpr) (bx by_ : Nat) (I : Nat → Nat) : Nat :=
  e.c + e.cx * bx + e.cy * by_ + wsum I 0 e.its

/-- Sum of the coefficients (the slack of `hi`). -/
def slack (e : AExpr) : Nat := e.cx + e.cy + e.its.sum

/-- Trip-count expression of every iterator coefficient position, from a scope (`none` if an
iterator with nonzero coefficient is not in scope). -/
def tripsOf (σ : List (Nat × Lin)) : Nat → List Nat → Option (List Lin)
  | _, [] => some []
  | k, c :: cs =>
      match tripsOf σ (k + 1) cs with
      | none => none
      | some ts =>
          if c = 0 then some ([] :: ts)
          else match σ.lookup k with
            | some t => some (Lin.smul c t :: ts)
            | none => none

/-- Size-expression upper bound of an affine index (plus its slack) over a `gx × gy` grid and the
iterators of scope `σ`: `c + cx·gx + cy·gy + Σ itsₖ·tripₖ`. -/
def hi (e : AExpr) (gx gy : Lin) (σ : List (Nat × Lin)) : Option Lin :=
  (tripsOf σ 0 e.its).map fun ts =>
    ts.foldl Lin.add (Lin.add (Lin.const e.c) (Lin.add (Lin.smul e.cx gx) (Lin.smul e.cy gy)))

/-- Valuations inside the grid and the scope. -/
def InRange (P : Nat → Nat) (gx gy : Lin) (σ : List (Nat × Lin)) (bx by_ : Nat)
    (I : Nat → Nat) : Prop :=
  bx < gx.eval P ∧ by_ < gy.eval P ∧ ∀ i t, σ.lookup i = some t → I i < t.eval P

theorem foldl_add_eval (P : Nat → Nat) :
    ∀ (ts : List Lin) (a : Lin), (ts.foldl Lin.add a).eval P = a.eval P + (ts.map (Lin.eval P)).sum
  | [], a => by simp
  | t :: ts, a => by
      simp only [List.foldl_cons, List.map_cons, List.sum_cons]
      rw [foldl_add_eval P ts, Lin.eval_add]; omega

theorem tripsOf_bound (P : Nat → Nat) (σ : List (Nat × Lin)) (I : Nat → Nat)
    (hI : ∀ i t, σ.lookup i = some t → I i < t.eval P) :
    ∀ (k : Nat) (cs : List Nat) (ts : List Lin), tripsOf σ k cs = some ts →
      wsum I k cs + cs.sum ≤ (ts.map (Lin.eval P)).sum
  | _, [], ts, h => by simp [tripsOf] at h; subst h; simp [wsum]
  | k, c :: cs, ts, h => by
      simp only [tripsOf] at h
      cases hr : tripsOf σ (k + 1) cs with
      | none => simp [hr] at h
      | some ts' =>
          have ih := tripsOf_bound P σ I hI (k + 1) cs ts' hr
          simp only [hr] at h
          by_cases hc : c = 0
          · simp only [hc, ↓reduceIte, Option.some.injEq] at h
            subst h; subst hc
            simp only [wsum, List.sum_cons, List.map_cons, Lin.eval_nil]; omega
          · simp only [hc, ↓reduceIte] at h
            cases hl : σ.lookup k with
            | none => simp [hl] at h
            | some t =>
                simp only [hl, Option.some.injEq] at h
                subst h
                have hlt := hI k t hl
                simp only [wsum, List.sum_cons, List.map_cons, Lin.eval_smul]
                have : c * I k + c ≤ c * t.eval P := by
                  rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left _ hlt
                omega

/-- **Bound lemma**: inside the grid and the scope, `e + slack ≤ hi`. -/
theorem eval_add_slack_le {e : AExpr} {gx gy : Lin} {σ : List (Nat × Lin)} {h : Lin}
    (hh : e.hi gx gy σ = some h) {P : Nat → Nat} {bx by_ : Nat} {I : Nat → Nat}
    (hr : InRange P gx gy σ bx by_ I) : e.eval bx by_ I + e.slack ≤ h.eval P := by
  obtain ⟨hx, hy, hI⟩ := hr
  unfold hi at hh
  cases ht : tripsOf σ 0 e.its with
  | none => simp [ht] at hh
  | some ts =>
      simp only [ht, Option.map_some, Option.some.injEq] at hh
      subst hh
      rw [foldl_add_eval, Lin.eval_add, Lin.eval_add, Lin.eval_smul, Lin.eval_smul, Lin.eval_const]
      have hb := tripsOf_bound P σ I hI 0 e.its ts ht
      have h1 : e.cx * bx + e.cx ≤ e.cx * gx.eval P := by
        rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left _ hx
      have h2 : e.cy * by_ + e.cy ≤ e.cy * gy.eval P := by
        rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left _ hy
      simp only [eval, slack]
      omega

end AExpr

end OpLean.TileLang
