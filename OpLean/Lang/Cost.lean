/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.Core
public import OpLean.Core.Cost
public import Mathlib.Algebra.BigOperators.Intervals
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Ring

/-!
# Quantitative HardwareCost Calculus & Amortized Loop Bounds (`OpLean.Lang.Cost`)

Defines:
* Partial order `c₁ ≤ₕ c₂` and join `maxCost c₁ c₂` over `HardwareCost`,
* Compositional static cost semantics `stmtCost : (String → ℕ) → GStmt → HardwareCost`,
* Compositional cost-bound rules `GCostBound` (`seq`, `ifScalar`, `predSplit`, `forRange`,
  `pingPong`, `ctaGrid`, `call`, `conseq`),
* Amortized potential sum bounds (`PotentialCostBound`, triangular causal attention sum).
-/

@[expose] public section

namespace OpLean.Lang

/-- Componentwise partial order on multi-dimensional `HardwareCost`. -/
def HardwareCost.le (c₁ c₂ : HardwareCost) : Prop :=
  c₁.hbmReadElems ≤ c₂.hbmReadElems ∧
  c₁.hbmWriteElems ≤ c₂.hbmWriteElems ∧
  c₁.hbmTransactions ≤ c₂.hbmTransactions ∧
  c₁.smemExtraReplays ≤ c₂.smemExtraReplays ∧
  c₁.flops ≤ c₂.flops ∧
  c₁.syncBarriers ≤ c₂.syncBarriers ∧
  c₁.span ≤ c₂.span

infixl:50 " ≤ₕ " => HardwareCost.le

/-- Least upper bound (branch join) of two `HardwareCost`s. -/
def HardwareCost.maxCost (c₁ c₂ : HardwareCost) : HardwareCost where
  hbmReadElems := max c₁.hbmReadElems c₂.hbmReadElems
  hbmWriteElems := max c₁.hbmWriteElems c₂.hbmWriteElems
  hbmTransactions := max c₁.hbmTransactions c₂.hbmTransactions
  smemExtraReplays := max c₁.smemExtraReplays c₂.smemExtraReplays
  flops := max c₁.flops c₂.flops
  syncBarriers := max c₁.syncBarriers c₂.syncBarriers
  span := max c₁.span c₂.span

namespace HardwareCost

theorem le_refl (c : HardwareCost) : c ≤ₕ c := by
  exact ⟨Nat.le_refl _, Nat.le_refl _, Nat.le_refl _, Nat.le_refl _,
         Nat.le_refl _, Nat.le_refl _, Nat.le_refl _⟩

theorem le_trans {a b c : HardwareCost} (hab : a ≤ₕ b) (hbc : b ≤ₕ c) : a ≤ₕ c := by
  rcases hab with ⟨h1, h2, h3, h4, h5, h6, h7⟩
  rcases hbc with ⟨k1, k2, k3, k4, k5, k6, k7⟩
  exact ⟨h1.trans k1, h2.trans k2, h3.trans k3, h4.trans k4,
         h5.trans k5, h6.trans k6, h7.trans k7⟩

theorem zero_le (c : HardwareCost) : HardwareCost.zero ≤ₕ c := by
  simp [HardwareCost.le, HardwareCost.zero]

theorem seq_mono {a₁ a₂ b₁ b₂ : HardwareCost} (ha : a₁ ≤ₕ a₂) (hb : b₁ ≤ₕ b₂) :
    HardwareCost.seq a₁ b₁ ≤ₕ HardwareCost.seq a₂ b₂ := by
  rcases ha with ⟨a1, a2, a3, a4, a5, a6, a7⟩
  rcases hb with ⟨b1, b2, b3, b4, b5, b6, b7⟩
  exact ⟨Nat.add_le_add a1 b1, Nat.add_le_add a2 b2, Nat.add_le_add a3 b3,
         Nat.add_le_add a4 b4, Nat.add_le_add a5 b5, Nat.add_le_add a6 b6,
         Nat.add_le_add a7 b7⟩

theorem par_mono {a₁ a₂ b₁ b₂ : HardwareCost} (ha : a₁ ≤ₕ a₂) (hb : b₁ ≤ₕ b₂) :
    HardwareCost.par a₁ b₁ ≤ₕ HardwareCost.par a₂ b₂ := by
  rcases ha with ⟨a1, a2, a3, a4, a5, a6, a7⟩
  rcases hb with ⟨b1, b2, b3, b4, b5, b6, b7⟩
  exact ⟨Nat.add_le_add a1 b1, Nat.add_le_add a2 b2, Nat.add_le_add a3 b3,
         Nat.add_le_add a4 b4, Nat.add_le_add a5 b5,
         max_le_max a6 b6, max_le_max a7 b7⟩

theorem repeatN_mono {k₁ k₂ : ℕ} {c₁ c₂ : HardwareCost}
    (hk : k₁ ≤ k₂) (hc : c₁ ≤ₕ c₂) :
    HardwareCost.repeatN k₁ c₁ ≤ₕ HardwareCost.repeatN k₂ c₂ := by
  rcases hc with ⟨c1, c2, c3, c4, c5, c6, c7⟩
  exact ⟨Nat.mul_le_mul hk c1, Nat.mul_le_mul hk c2, Nat.mul_le_mul hk c3,
         Nat.mul_le_mul hk c4, Nat.mul_le_mul hk c5, Nat.mul_le_mul hk c6,
         Nat.mul_le_mul hk c7⟩

theorem parN_mono {p₁ p₂ : ℕ} {c₁ c₂ : HardwareCost}
    (hp : p₁ ≤ p₂) (hc : c₁ ≤ₕ c₂) :
    HardwareCost.parN p₁ c₁ ≤ₕ HardwareCost.parN p₂ c₂ := by
  rcases hc with ⟨c1, c2, c3, c4, c5, c6, c7⟩
  exact ⟨Nat.mul_le_mul hp c1, Nat.mul_le_mul hp c2, Nat.mul_le_mul hp c3,
         Nat.mul_le_mul hp c4, Nat.mul_le_mul hp c5, c6, c7⟩

theorem le_maxCost_left (c₁ c₂ : HardwareCost) : c₁ ≤ₕ HardwareCost.maxCost c₁ c₂ :=
  ⟨le_max_left _ _, le_max_left _ _, le_max_left _ _, le_max_left _ _,
   le_max_left _ _, le_max_left _ _, le_max_left _ _⟩

theorem le_maxCost_right (c₁ c₂ : HardwareCost) : c₂ ≤ₕ HardwareCost.maxCost c₁ c₂ :=
  ⟨le_max_right _ _, le_max_right _ _, le_max_right _ _, le_max_right _ _,
   le_max_right _ _, le_max_right _ _, le_max_right _ _⟩

theorem maxCost_le {c₁ c₂ b : HardwareCost} (h₁ : c₁ ≤ₕ b) (h₂ : c₂ ≤ₕ b) :
    HardwareCost.maxCost c₁ c₂ ≤ₕ b := by
  rcases h₁ with ⟨a1, a2, a3, a4, a5, a6, a7⟩
  rcases h₂ with ⟨b1, b2, b3, b4, b5, b6, b7⟩
  exact ⟨max_le a1 b1, max_le a2 b2, max_le a3 b3, max_le a4 b4,
         max_le a5 b5, max_le a6 b6, max_le a7 b7⟩

end HardwareCost

/-- Exact compositional `HardwareCost` semantics for `GStmt` under symbolic parameter assignment `env`. -/
def stmtCost (env : String → ℕ) : GStmt → HardwareCost
  | .skip | .comment _ | .letScalar .. | .sLoad .. | .waitVm _ | .waitLgkm _ | .waitBoth .. | .waitVs _ =>
      HardwareCost.zero
  | .seq s₁ s₂ => HardwareCost.seq (stmtCost env s₁) (stmtCost env s₂)
  | .valu _ _ _ flopsPerLane =>
      { HardwareCost.zero with flops := 64 * flopsPerLane, span := 1 }
  | .valuOp _ _ _ flopsPerLane =>
      { HardwareCost.zero with flops := 64 * flopsPerLane, span := 1 }
  | .mfma _ _ _ _ m n k _ =>
      { HardwareCost.zero with flops := 2 * m * n * k, span := 1 }
  | .wmma _ _ _ _ m n k _ =>
      { HardwareCost.zero with flops := 2 * m * n * k, span := 1 }
  | .hbmLoad _ _ _ _ _ tx elems =>
      { HardwareCost.zero with hbmReadElems := elems, hbmTransactions := tx, span := 1 }
  | .hbmLoadToLds _ _ _ _ _ tx elems =>
      { HardwareCost.zero with hbmReadElems := elems, hbmTransactions := tx, span := 1 }
  | .hbmStore _ _ _ _ _ tx elems =>
      { HardwareCost.zero with hbmWriteElems := elems, hbmTransactions := tx, span := 1 }
  | .globalLoad _ _ _ _ _ tx elems =>
      { HardwareCost.zero with hbmReadElems := elems, hbmTransactions := tx, span := 1 }
  | .globalStore _ _ _ _ _ tx elems =>
      { HardwareCost.zero with hbmWriteElems := elems, hbmTransactions := tx, span := 1 }
  | .ldsRead _ _ _ _ _ replays =>
      { HardwareCost.zero with smemExtraReplays := replays, span := 1 + replays }
  | .ldsWrite _ _ _ _ _ replays =>
      { HardwareCost.zero with smemExtraReplays := replays, span := 1 + replays }
  | .dsSwizzle .. =>
      { HardwareCost.zero with span := 1 }
  | .barrier =>
      { HardwareCost.zero with syncBarriers := 1, span := 1 }
  | .ifScalar _ _ t e => HardwareCost.maxCost (stmtCost env t) (stmtCost env e)
  | .predSplit _ _ t e => HardwareCost.maxCost (stmtCost env t) (stmtCost env e)
  | .forRange _ _ _ trips body => HardwareCost.repeatN (trips.eval env) (stmtCost env body)
  | .pingPong _ _ _ halfTrips prolog p0 p1 epilog =>
      HardwareCost.seq (stmtCost env prolog)
        (HardwareCost.seq
          (HardwareCost.repeatN (halfTrips.eval env) (HardwareCost.seq (stmtCost env p0) (stmtCost env p1)))
          (stmtCost env epilog))
  | .ctaGrid _ numCtas waves body =>
      HardwareCost.parN (numCtas.eval env) (HardwareCost.parN waves (stmtCost env body))
  | .call _ body => stmtCost env body

/-- Declarative hardware resource bound judgment on a `GStmt`. -/
def GCostBound (env : String → ℕ) (s : GStmt) (bound : HardwareCost) : Prop :=
  stmtCost env s ≤ₕ bound

namespace GCostBound

theorem of_eq {env : String → ℕ} {s : GStmt} {bound : HardwareCost}
    (h : stmtCost env s = bound) : GCostBound env s bound := by
  simpa [GCostBound, h] using HardwareCost.le_refl bound

theorem conseq {env : String → ℕ} {s : GStmt} {b₁ b₂ : HardwareCost}
    (h₁ : GCostBound env s b₁) (hle : b₁ ≤ₕ b₂) : GCostBound env s b₂ :=
  HardwareCost.le_trans h₁ hle

theorem seq {env : String → ℕ} {s₁ s₂ : GStmt} {b₁ b₂ b : HardwareCost}
    (h₁ : GCostBound env s₁ b₁) (h₂ : GCostBound env s₂ b₂)
    (hle : HardwareCost.seq b₁ b₂ ≤ₕ b) : GCostBound env (.seq s₁ s₂) b :=
  HardwareCost.le_trans (HardwareCost.seq_mono h₁ h₂) hle

theorem ifScalar {env : String → ℕ} {tag : String} {c : ℕ} {t e : GStmt} {bt be b : HardwareCost}
    (ht : GCostBound env t bt) (he : GCostBound env e be)
    (hle : HardwareCost.maxCost bt be ≤ₕ b) : GCostBound env (.ifScalar tag c t e) b :=
  HardwareCost.le_trans (HardwareCost.maxCost_le
    (HardwareCost.le_trans ht (HardwareCost.le_maxCost_left bt be))
    (HardwareCost.le_trans he (HardwareCost.le_maxCost_right bt be))) hle

theorem predSplit {env : String → ℕ} {tag : String} {c : ℕ} {t e : GStmt} {bt be b : HardwareCost}
    (ht : GCostBound env t bt) (he : GCostBound env e be)
    (hle : HardwareCost.maxCost bt be ≤ₕ b) : GCostBound env (.predSplit tag c t e) b :=
  HardwareCost.le_trans (HardwareCost.maxCost_le
    (HardwareCost.le_trans ht (HardwareCost.le_maxCost_left bt be))
    (HardwareCost.le_trans he (HardwareCost.le_maxCost_right bt be))) hle

theorem forRange {env : String → ℕ} {tag : String} {it lm : ℕ} {trips : GDimExpr} {body : GStmt}
    {k : ℕ} {bBody b : HardwareCost}
    (hk : trips.eval env ≤ k) (hb : GCostBound env body bBody)
    (hle : HardwareCost.repeatN k bBody ≤ₕ b) :
    GCostBound env (.forRange tag it lm trips body) b :=
  HardwareCost.le_trans (HardwareCost.repeatN_mono hk hb) hle

theorem pingPong {env : String → ℕ} {tag : String} {it lm : ℕ} {halfTrips : GDimExpr}
    {p p0 p1 e : GStmt} {bp b0 b1 be b : HardwareCost} {k : ℕ}
    (hk : halfTrips.eval env ≤ k)
    (hp : GCostBound env p bp) (h0 : GCostBound env p0 b0)
    (h1 : GCostBound env p1 b1) (he : GCostBound env e be)
    (hle : HardwareCost.seq bp (HardwareCost.seq (HardwareCost.repeatN k (HardwareCost.seq b0 b1)) be) ≤ₕ b) :
    GCostBound env (.pingPong tag it lm halfTrips p p0 p1 e) b := by
  have hloop := HardwareCost.repeatN_mono hk (HardwareCost.seq_mono h0 h1)
  exact HardwareCost.le_trans (HardwareCost.seq_mono hp (HardwareCost.seq_mono hloop he)) hle

theorem ctaGrid {env : String → ℕ} {tag : String} {numCtas : GDimExpr} {w : ℕ} {body : GStmt}
    {p : ℕ} {bBody b : HardwareCost}
    (hp : numCtas.eval env ≤ p) (hb : GCostBound env body bBody)
    (hle : HardwareCost.parN p (HardwareCost.parN w bBody) ≤ₕ b) :
    GCostBound env (.ctaGrid tag numCtas w body) b :=
  HardwareCost.le_trans (HardwareCost.parN_mono hp (HardwareCost.parN_mono (le_refl w) hb)) hle

theorem call {env : String → ℕ} {nm : String} {body : GStmt} {b : HardwareCost}
    (hb : GCostBound env body b) : GCostBound env (.call nm body) b :=
  hb

end GCostBound

/-- Potential-method amortized bound for variable-cost loop steps (e.g., causal attention masks). -/
theorem potential_cost_bound (n : ℕ) (stepCost phi : ℕ → ℕ) (amort : ℕ)
    (h : ∀ i, i < n → stepCost i + phi (i + 1) ≤ phi i + amort) :
    (∑ i ∈ Finset.range n, stepCost i) + phi n ≤ phi 0 + n * amort := by
  induction n with
  | zero => simp
  | succ k ih =>
      have hk : (∑ i ∈ Finset.range k, stepCost i) + phi k ≤ phi 0 + k * amort :=
        ih (fun i hi => h i (Nat.lt_succ_of_lt hi))
      have hlast := h k (Nat.lt_succ_self k)
      rw [Finset.sum_range_succ, Nat.succ_mul]
      omega

/-- Triangular causal mask sum identity `2 * ∑_{i<n} (i + 1) = n * (n + 1)`. -/
theorem two_mul_sum_range_succ (n : ℕ) :
    2 * (∑ i ∈ Finset.range n, (i + 1)) = n * (n + 1) := by
  induction n with
  | zero => simp
  | succ k ih =>
      rw [Finset.sum_range_succ, Nat.mul_add, ih]
      ring

end OpLean.Lang
