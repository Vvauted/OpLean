/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Lang.Core
public import RoofLean.Core.IR

/-!
# Operational Semantics, Frame Logic, and Compositional Hoare Contracts for `RoofLean.Lang`

Connects the structured `GStmt` GPU kernel AST to:
* `GState`: explicit HBM, LDS, VGPR/AGPR vector registers, and SGPR scalar registers,
* `GFrame`: explicit HBM write-footprint isolation (`Modifies` at the language level),
* `GExec`: inductive big-step operational semantics parameterized by target op semantics,
* `GTotalContract` and `GRefinesMath`: total-correctness Hoare rules (`seq`, `ifScalar`,
  `predSplit`, `forRange`, `pingPong`, `ctaGrid`, `call`, `conseq`, `frame`) allowing authors
  to verify functional equivalence in ordinary Lean math separated from hardware complexity.
-/

@[expose] public section

namespace RoofLean.Lang

/-- Structured multi-level GPU machine state parameterized by value representation `Val`. -/
structure GState (Val : Type) where
  hbm : ℕ → Val
  lds : ℕ → Val
  regs : ℕ → Val
  scalars : ℕ → ℕ

/-- Frame invariant: HBM outside `allowed` is preserved identically. -/
def GFrame {Val : Type} (allowed : Set ℕ) (s₁ s₂ : GState Val) : Prop :=
  ∀ a, a ∉ allowed → s₂.hbm a = s₁.hbm a

namespace GFrame

variable {Val : Type}

theorem refl (allowed : Set ℕ) (s : GState Val) : GFrame allowed s s :=
  fun _ _ => rfl

theorem trans {W₁ W₂ : Set ℕ} {s₁ s₂ s₃ : GState Val}
    (h₁ : GFrame W₁ s₁ s₂) (h₂ : GFrame W₂ s₂ s₃) :
    GFrame (W₁ ∪ W₂) s₁ s₃ := by
  intro a ha
  rw [h₂ a (fun h => ha (Or.inr h)), h₁ a (fun h => ha (Or.inl h))]

theorem mono {W₁ W₂ : Set ℕ} {s₁ s₂ : GState Val}
    (hsub : W₁ ⊆ W₂) (h : GFrame W₁ s₁ s₂) : GFrame W₂ s₁ s₂ :=
  fun a ha => h a (fun hm => ha (hsub hm))

end GFrame

/-- Target semantic interpretation for atomic GPU instructions and scalar conditions. -/
structure GSemantics (Val : Type) where
  stepAtomic : GStmt → GState Val → GState Val → Prop
  evalCond : ℕ → GState Val → Bool

mutual

/-- Big-step operational semantics for `GStmt`. -/
inductive GExec {Val : Type} (sem : GSemantics Val) (env : String → ℕ) :
    GStmt → GState Val → GState Val → Prop where
  | skip (st : GState Val) : GExec sem env .skip st st
  | comment (tag : String) (st : GState Val) : GExec sem env (.comment tag) st st
  | atomic {s : GStmt} {op : RoofLean.AMDGPU.SbOp} {st st' : GState Val} :
      s.atomicSbOp? = some op →
      sem.stepAtomic s st st' →
      GExec sem env s st st'
  | seq {s₁ s₂ : GStmt} {st st₁ st₂ : GState Val} :
      GExec sem env s₁ st st₁ →
      GExec sem env s₂ st₁ st₂ →
      GExec sem env (.seq s₁ s₂) st st₂
  | ifScalar_true {tag : String} {cond : ℕ} {t e : GStmt} {st st' : GState Val} :
      sem.evalCond cond st = true →
      GExec sem env t st st' →
      GExec sem env (.ifScalar tag cond t e) st st'
  | ifScalar_false {tag : String} {cond : ℕ} {t e : GStmt} {st st' : GState Val} :
      sem.evalCond cond st = false →
      GExec sem env e st st' →
      GExec sem env (.ifScalar tag cond t e) st st'
  | predSplit_true {tag : String} {cond : ℕ} {t e : GStmt} {st st' : GState Val} :
      sem.evalCond cond st = true →
      GExec sem env t st st' →
      GExec sem env (.predSplit tag cond t e) st st'
  | predSplit_false {tag : String} {cond : ℕ} {t e : GStmt} {st st' : GState Val} :
      sem.evalCond cond st = false →
      GExec sem env e st st' →
      GExec sem env (.predSplit tag cond t e) st st'
  | forRange {tag : String} {iter lim : ℕ} {trips : GDimExpr} {body : GStmt}
      {st st' : GState Val} :
      GExecIter sem env (trips.eval env) body st st' →
      GExec sem env (.forRange tag iter lim trips body) st st'
  | pingPong {tag : String} {iter lim : ℕ} {halfTrips : GDimExpr}
      {prolog p0 p1 epilog : GStmt} {st st₁ st₂ st₃ : GState Val} :
      GExec sem env prolog st st₁ →
      GExecIter sem env (halfTrips.eval env) (.seq p0 p1) st₁ st₂ →
      GExec sem env epilog st₂ st₃ →
      GExec sem env (.pingPong tag iter lim halfTrips prolog p0 p1 epilog) st st₃
  | ctaGrid {tag : String} {numCtas : GDimExpr} {waves : ℕ} {body : GStmt}
      {st st' : GState Val} :
      GExec sem env body st st' →
      GExec sem env (.ctaGrid tag numCtas waves body) st st'
  | call {nm : String} {body : GStmt} {st st' : GState Val} :
      GExec sem env body st st' →
      GExec sem env (.call nm body) st st'

/-- Bounded `n`-iteration sequential loop semantics. -/
inductive GExecIter {Val : Type} (sem : GSemantics Val) (env : String → ℕ) :
    ℕ → GStmt → GState Val → GState Val → Prop where
  | zero (body : GStmt) (st : GState Val) : GExecIter sem env 0 body st st
  | succ {n : ℕ} {body : GStmt} {st st₁ st₂ : GState Val} :
      GExecIter sem env n body st st₁ →
      GExec sem env body st₁ st₂ →
      GExecIter sem env (n + 1) body st st₂

end

/-- Total-correctness Hoare specification: every pre-state terminates under `GExec` in `post`. -/
def GTotalContract {Val : Type} (sem : GSemantics Val) (env : String → ℕ)
    (pre : GState Val → Prop) (s : GStmt) (post : GState Val → GState Val → Prop) : Prop :=
  ∀ st, pre st → ∃ st', GExec sem env s st st' ∧ post st st'

namespace GTotalContract

variable {Val : Type} {sem : GSemantics Val} {env : String → ℕ}

theorem skip (pre : GState Val → Prop) :
    GTotalContract sem env pre .skip (fun st st' => st' = st ∧ pre st) :=
  fun st hp => ⟨st, GExec.skip st, rfl, hp⟩

theorem comment (tag : String) (pre : GState Val → Prop) :
    GTotalContract sem env pre (.comment tag) (fun st st' => st' = st ∧ pre st) :=
  fun st hp => ⟨st, GExec.comment tag st, rfl, hp⟩

theorem atomic {s : GStmt} {op : RoofLean.AMDGPU.SbOp}
    (hop : s.atomicSbOp? = some op)
    {pre : GState Val → Prop} {post : GState Val → GState Val → Prop}
    (hstep : ∀ st, pre st → ∃ st', sem.stepAtomic s st st' ∧ post st st') :
    GTotalContract sem env pre s post := by
  intro st hp
  obtain ⟨st', hs, hpo⟩ := hstep st hp
  exact ⟨st', GExec.atomic hop hs, hpo⟩

theorem seq {s₁ s₂ : GStmt} {pre : GState Val → Prop}
    {mid post : GState Val → GState Val → Prop}
    (h₁ : GTotalContract sem env pre s₁ mid)
    (h₂ : ∀ st₀, pre st₀ → GTotalContract sem env (mid st₀) s₂ (fun _ st₂ => post st₀ st₂)) :
    GTotalContract sem env pre (.seq s₁ s₂) post := by
  intro st₀ hp
  obtain ⟨st₁, he₁, hm⟩ := h₁ st₀ hp
  obtain ⟨st₂, he₂, hp2⟩ := h₂ st₀ hp st₁ hm
  exact ⟨st₂, GExec.seq he₁ he₂, hp2⟩

theorem seq_mid {s₁ s₂ : GStmt} {pre mid : GState Val → Prop}
    {post : GState Val → GState Val → Prop}
    (h₁ : GTotalContract sem env pre s₁ (fun _ st₁ => mid st₁))
    (h₂ : GTotalContract sem env mid s₂ post) :
    GTotalContract sem env pre (.seq s₁ s₂) (fun _ st₂ => ∃ st₁, mid st₁ ∧ post st₁ st₂) := by
  intro st₀ hp
  obtain ⟨st₁, he₁, hm⟩ := h₁ st₀ hp
  obtain ⟨st₂, he₂, hp2⟩ := h₂ st₁ hm
  exact ⟨st₂, GExec.seq he₁ he₂, st₁, hm, hp2⟩

theorem conseq {s : GStmt} {pre pre' : GState Val → Prop}
    {post post' : GState Val → GState Val → Prop}
    (hpre : ∀ st, pre st → pre' st)
    (h : GTotalContract sem env pre' s post')
    (hpost : ∀ st st', pre st → post' st st' → post st st') :
    GTotalContract sem env pre s post := by
  intro st hp
  obtain ⟨st', he, hpo⟩ := h st (hpre st hp)
  exact ⟨st', he, hpost st st' hp hpo⟩

theorem ifScalar {tag : String} {cond : ℕ} {t e : GStmt}
    {pre : GState Val → Prop} {post : GState Val → GState Val → Prop}
    (ht : GTotalContract sem env (fun st => pre st ∧ sem.evalCond cond st = true) t post)
    (he : GTotalContract sem env (fun st => pre st ∧ sem.evalCond cond st = false) e post) :
    GTotalContract sem env pre (.ifScalar tag cond t e) post := by
  intro st hp
  cases hc : sem.evalCond cond st
  · obtain ⟨st', hex, hpo⟩ := he st ⟨hp, hc⟩
    exact ⟨st', GExec.ifScalar_false hc hex, hpo⟩
  · obtain ⟨st', hex, hpo⟩ := ht st ⟨hp, hc⟩
    exact ⟨st', GExec.ifScalar_true hc hex, hpo⟩

theorem predSplit {tag : String} {cond : ℕ} {t e : GStmt}
    {pre : GState Val → Prop} {post : GState Val → GState Val → Prop}
    (ht : GTotalContract sem env (fun st => pre st ∧ sem.evalCond cond st = true) t post)
    (he : GTotalContract sem env (fun st => pre st ∧ sem.evalCond cond st = false) e post) :
    GTotalContract sem env pre (.predSplit tag cond t e) post := by
  intro st hp
  cases hc : sem.evalCond cond st
  · obtain ⟨st', hex, hpo⟩ := he st ⟨hp, hc⟩
    exact ⟨st', GExec.predSplit_false hc hex, hpo⟩
  · obtain ⟨st', hex, hpo⟩ := ht st ⟨hp, hc⟩
    exact ⟨st', GExec.predSplit_true hc hex, hpo⟩

theorem forRange_iter (I : ℕ → GState Val → Prop) (body : GStmt)
    (hStep : ∀ i, GTotalContract sem env (I i) body (fun _ st' => I (i + 1) st')) :
    ∀ n st, I 0 st → ∃ st', GExecIter sem env n body st st' ∧ I n st' := by
  intro n st h0
  induction n with
  | zero => exact ⟨st, GExecIter.zero body st, h0⟩
  | succ k ih =>
      obtain ⟨st₁, he₁, hk⟩ := ih
      obtain ⟨st₂, he₂, hk1⟩ := hStep k st₁ hk
      exact ⟨st₂, GExecIter.succ he₁ he₂, hk1⟩

theorem forRange {tag : String} {iter lim : ℕ} {trips : GDimExpr} {body : GStmt}
    {pre : GState Val → Prop} {I : ℕ → GState Val → Prop}
    {post : GState Val → GState Val → Prop}
    (hInit : ∀ st, pre st → I 0 st)
    (hStep : ∀ i, i < trips.eval env →
      GTotalContract sem env (I i) body (fun _ st' => I (i + 1) st'))
    (hExit : ∀ st₀ stF, pre st₀ → I (trips.eval env) stF → post st₀ stF) :
    GTotalContract sem env pre (.forRange tag iter lim trips body) post := by
  intro st₀ hp
  have haux : ∀ n, n ≤ trips.eval env → ∃ stF, GExecIter sem env n body st₀ stF ∧ I n stF := by
    intro n hn
    induction n with
    | zero => exact ⟨st₀, GExecIter.zero body st₀, hInit st₀ hp⟩
    | succ k ih =>
        obtain ⟨st₁, he₁, hk⟩ := ih (by omega)
        obtain ⟨st₂, he₂, hk1⟩ := hStep k (by omega) st₁ hk
        exact ⟨st₂, GExecIter.succ he₁ he₂, hk1⟩
  obtain ⟨stF, hit, hI⟩ := haux (trips.eval env) (le_refl _)
  exact ⟨stF, GExec.forRange hit, hExit st₀ stF hp hI⟩

theorem pingPong {tag : String} {iter lim : ℕ} {halfTrips : GDimExpr}
    {prolog p0 p1 epilog : GStmt}
    {pre : GState Val → Prop} {evenInv oddInv : ℕ → GState Val → Prop}
    {post : GState Val → GState Val → Prop}
    (hProlog : GTotalContract sem env pre prolog (fun _ st₁ => evenInv 0 st₁))
    (hPhase0 : ∀ i, i < halfTrips.eval env →
      GTotalContract sem env (evenInv i) p0 (fun _ stM => oddInv i stM))
    (hPhase1 : ∀ i, i < halfTrips.eval env →
      GTotalContract sem env (oddInv i) p1 (fun _ stN => evenInv (i + 1) stN))
    (hEpilog : ∀ st₀, pre st₀ →
      GTotalContract sem env (evenInv (halfTrips.eval env)) epilog (fun _ st₃ => post st₀ st₃)) :
    GTotalContract sem env pre (.pingPong tag iter lim halfTrips prolog p0 p1 epilog) post := by
  intro st₀ hp
  obtain ⟨st₁, hep, hev0⟩ := hProlog st₀ hp
  have hloop : ∀ n, n ≤ halfTrips.eval env →
      ∃ st₂, GExecIter sem env n (.seq p0 p1) st₁ st₂ ∧ evenInv n st₂ := by
    intro n hn
    induction n with
    | zero => exact ⟨st₁, GExecIter.zero (.seq p0 p1) st₁, hev0⟩
    | succ k ih =>
        obtain ⟨stA, heA, hEk⟩ := ih (by omega)
        obtain ⟨stM, he0, hOk⟩ := hPhase0 k (by omega) stA hEk
        obtain ⟨stB, he1, hEk1⟩ := hPhase1 k (by omega) stM hOk
        exact ⟨stB, GExecIter.succ heA (GExec.seq he0 he1), hEk1⟩
  obtain ⟨st₂, hiter, hEnd⟩ := hloop (halfTrips.eval env) (le_refl _)
  obtain ⟨st₃, hepi, hpo⟩ := hEpilog st₀ hp st₂ hEnd
  exact ⟨st₃, GExec.pingPong hep hiter hepi, hpo⟩

theorem ctaGrid {tag : String} {numCtas : GDimExpr} {waves : ℕ} {body : GStmt}
    {pre : GState Val → Prop} {post : GState Val → GState Val → Prop}
    (h : GTotalContract sem env pre body post) :
    GTotalContract sem env pre (.ctaGrid tag numCtas waves body) post := by
  intro st hp
  obtain ⟨st', he, hpo⟩ := h st hp
  exact ⟨st', GExec.ctaGrid he, hpo⟩

theorem call {nm : String} {body : GStmt}
    {pre : GState Val → Prop} {post : GState Val → GState Val → Prop}
    (h : GTotalContract sem env pre body post) :
    GTotalContract sem env pre (.call nm body) post := by
  intro st hp
  obtain ⟨st', he, hpo⟩ := h st hp
  exact ⟨st', GExec.call he, hpo⟩

end GTotalContract

/-- Mathematical refinement interface separating functional correctness from resource proofs. -/
def GRefinesMath {Val α β : Type} (sem : GSemantics Val) (env : String → ℕ)
    (decode : GState Val → α) (pre : α → Prop) (spec : α → β)
    (observe : GState Val → β) (s : GStmt) : Prop :=
  GTotalContract sem env (fun st => pre (decode st)) s
    (fun st st' => observe st' = spec (decode st))

theorem GRefinesMath.of_totalContract {Val α β : Type} (sem : GSemantics Val) (env : String → ℕ)
    (decode : GState Val → α) (pre : α → Prop) (spec : α → β)
    (observe : GState Val → β) (s : GStmt)
    {post : GState Val → GState Val → Prop}
    (hc : GTotalContract sem env (fun st => pre (decode st)) s post)
    (heq : ∀ st st', pre (decode st) → post st st' → observe st' = spec (decode st)) :
    GRefinesMath sem env decode pre spec observe s :=
  GTotalContract.conseq (fun _ h => h) hc heq

end RoofLean.Lang
