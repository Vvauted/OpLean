/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.Core
public import OpLean.AMDGPU.CfgScoreboard

/-!
# Compositional AMDGPU CDNA3 Synchronization Logic (`OpLean.Lang.Sync`)

Provides a compositional Hoare-style scoreboard judgment `GSyncTriple pre s post` over `GStmt`
plus trace-partitioned predicate splitting (`GSyncSplit`):
* Transitivity & reflexivity of `slotLe`, `absQueueLe`, and `absLe` over unbounded queues.
* Straight-line, branch (`ifScalar`), trace-partitioned split (`predSplit`), general loop
  (`forRange`), and 2-phase ping-pong double-buffered loop (`pingPong`) proof rules.
* Soundness bridge `compileKernel_toSbCfg_safe` in `OpLean.Lang.CompileSound` connects any
  `GSyncTriple emptyAbs k.body post` derivation directly to `CfgSafe (compileKernel k).toSbCfg`.
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

lemma slotHasReg_iff (r : ℕ) (p : AbsPendingOp) :
    slotHasReg r p = true ↔ r ∈ p.writtenRegs := by
  unfold slotHasReg
  simp [List.any_eq_true]

lemma slotHasLdsReadReg_iff (r : ℕ) (p : AbsPendingOp) :
    slotHasLdsReadReg r p = true ↔ r ∈ p.ldsReadRegs := by
  unfold slotHasLdsReadReg
  simp [List.any_eq_true]

theorem slotLe_refl (a : AbsPendingOp) : slotLe a a = true := by
  unfold slotLe
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', List.all_eq_true]
  refine ⟨⟨⟨fun r hr => (slotHasReg_iff r a).mpr hr, ?_⟩, ?_⟩,
    fun r hr => (slotHasLdsReadReg_iff r a).mpr hr⟩
  · cases ha : a.writesLds <;> simp
  · cases ha : a.writesHbm <;> simp

theorem slotLe_trans {a b c : AbsPendingOp}
    (hab : slotLe a b = true) (hbc : slotLe b c = true) : slotLe a c = true := by
  unfold slotLe at hab hbc ⊢
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', List.all_eq_true] at hab hbc ⊢
  rcases hab with ⟨⟨⟨hregs1, hlds1⟩, hhbm1⟩, hrregs1⟩
  rcases hbc with ⟨⟨⟨hregs2, hlds2⟩, hhbm2⟩, hrregs2⟩
  refine ⟨⟨⟨fun r hr => ?_, ?_⟩, ?_⟩, fun r hr => ?_⟩
  · have hrb : r ∈ b.writtenRegs := (slotHasReg_iff r b).mp (hregs1 r hr)
    exact hregs2 r hrb
  · cases ha : a.writesLds
    · exact Or.inl rfl
    · have hb : b.writesLds = true := by simpa [ha] using hlds1
      exact Or.inr (by simpa [hb] using hlds2)
  · cases ha : a.writesHbm
    · exact Or.inl rfl
    · have hb : b.writesHbm = true := by simpa [ha] using hhbm1
      exact Or.inr (by simpa [hb] using hhbm2)
  · have hrb : r ∈ b.ldsReadRegs := (slotHasLdsReadReg_iff r b).mp (hrregs1 r hr)
    exact hrregs2 r hrb

lemma absQueueLeTail_iff (oy ox : AbsPendingOp) (ys : List AbsPendingOp) :
    absQueueLeTail oy ox ys = true ↔ ∀ i : ℕ, slotLe ox (ys[i]?.getD oy) = true := by
  induction ys with
  | nil =>
      simp [absQueueLeTail]
  | cons y yr ih =>
      unfold absQueueLeTail
      rw [Bool.and_eq_true, ih]
      constructor
      · rintro ⟨hy, hyr⟩ i
        cases i with
        | zero => simpa using hy
        | succ k => simpa using hyr k
      · intro h
        exact ⟨by simpa using h 0, fun k => by simpa using h (k + 1)⟩

lemma absQueueLeAux_iff (xs ys : List AbsPendingOp) (ox oy : AbsPendingOp) :
    absQueueLeAux xs ys ox oy = true ↔
      ∀ i : ℕ, slotLe (xs[i]?.getD ox) (ys[i]?.getD oy) = true := by
  induction xs generalizing ys with
  | nil =>
      simpa [absQueueLeAux] using absQueueLeTail_iff oy ox ys
  | cons x xr ih =>
      cases ys with
      | nil =>
          unfold absQueueLeAux
          rw [Bool.and_eq_true, ih []]
          constructor
          · rintro ⟨hx, hxr⟩ i
            cases i with
            | zero => simpa using hx
            | succ k => simpa using hxr k
          · intro h
            exact ⟨by simpa using h 0, fun k => by simpa using h (k + 1)⟩
      | cons y yr =>
          unfold absQueueLeAux
          rw [Bool.and_eq_true, ih yr]
          constructor
          · rintro ⟨hxy, hrest⟩ i
            cases i with
            | zero => simpa using hxy
            | succ k => simpa using hrest k
          · intro h
            exact ⟨by simpa using h 0, fun k => by simpa using h (k + 1)⟩

theorem absQueueLe_iff (a b : AbsQueue) :
    absQueueLe a b = true ↔
      (∀ i : ℕ, slotLe (a.front[i]?.getD a.overflow) (b.front[i]?.getD b.overflow) = true) ∧
      (absQueueIsEmpty b = true → absQueueIsEmpty a = true) := by
  unfold absQueueLe
  rw [Bool.and_eq_true, absQueueLeAux_iff a.front b.front a.overflow b.overflow]
  apply and_congr Iff.rfl
  cases absQueueIsEmpty a <;> cases absQueueIsEmpty b <;> simp

theorem absQueueLe_refl (a : AbsQueue) : absQueueLe a a = true :=
  (absQueueLe_iff a a).mpr ⟨fun _ => slotLe_refl _, id⟩

theorem absQueueLe_trans {a b c : AbsQueue}
    (hab : absQueueLe a b = true) (hbc : absQueueLe b c = true) : absQueueLe a c = true := by
  rw [absQueueLe_iff] at hab hbc ⊢
  exact ⟨fun i => slotLe_trans (hab.1 i) (hbc.1 i), fun hc => hab.2 (hbc.2 hc)⟩

theorem absLe_refl (a : AbsScoreboard) : absLe a a = true := by
  unfold absLe
  simp only [Bool.and_eq_true]
  exact ⟨⟨absQueueLe_refl a.vm, absQueueLe_refl a.lgkm⟩, absQueueLe_refl a.vs⟩

theorem absLe_trans {a b c : AbsScoreboard}
    (hab : absLe a b = true) (hbc : absLe b c = true) : absLe a c = true := by
  unfold absLe at hab hbc ⊢
  simp only [Bool.and_eq_true] at hab hbc ⊢
  exact ⟨⟨absQueueLe_trans hab.1.1 hbc.1.1, absQueueLe_trans hab.1.2 hbc.1.2⟩,
         absQueueLe_trans hab.2 hbc.2⟩

/-- Architecture-parameterized compositional scoreboard synchronization judgment
`GSyncTripleArch arch pre s post`.
On `"gfx1100"` (RDNA3), global stores track `vscnt` via `.issueVs` and drain via `.waitVscnt`.
Every valid derivation guarantees hazard-free execution on the compiled `Cdna3Program` CFG. -/
inductive GSyncTripleArch (arch : String) : AbsScoreboard → GStmt → AbsScoreboard → Prop where
  | skip (pre : AbsScoreboard) :
      GSyncTripleArch arch pre .skip pre
  | comment (pre : AbsScoreboard) (tag : String) :
      GSyncTripleArch arch pre (.comment tag) pre
  | atomic (pre : AbsScoreboard) (s : GStmt) (op : SbOp) :
      s.atomicSbOpFor? arch = some op →
      absStepSafe pre op = true →
      GSyncTripleArch arch pre s (absStepNext pre op)
  | seq {pre mid post : AbsScoreboard} {s₁ s₂ : GStmt} :
      GSyncTripleArch arch pre s₁ mid →
      GSyncTripleArch arch mid s₂ post →
      GSyncTripleArch arch pre (.seq s₁ s₂) post
  | conseq {pre pre' post' post : AbsScoreboard} {s : GStmt} :
      absLe pre pre' = true →
      GSyncTripleArch arch pre' s post' →
      absLe post' post = true →
      GSyncTripleArch arch pre s post
  | ifScalar {pre tPost ePost post : AbsScoreboard} {tag : String} {cond : ℕ} {t e : GStmt} :
      absAnyRegPending [sbSgprOffset + cond] pre = false →
      GSyncTripleArch arch pre t tPost →
      GSyncTripleArch arch pre e ePost →
      absLe tPost post = true →
      absLe ePost post = true →
      GSyncTripleArch arch pre (.ifScalar tag cond t e) post
  | predSplit {pre tPost ePost post : AbsScoreboard} {tag : String} {cond : ℕ} {t e : GStmt} :
      absAnyRegPending [sbSgprOffset + cond] pre = false →
      GSyncTripleArch arch pre t tPost →
      GSyncTripleArch arch pre e ePost →
      absLe tPost post = true →
      absLe ePost post = true →
      GSyncTripleArch arch pre (.predSplit tag cond t e) post
  | forRange {pre inv post : AbsScoreboard} {tag : String} {iter lim : ℕ}
      {trips : GDimExpr} {body : GStmt} :
      absLe pre inv = true →
      absAnyRegPending [sbSgprOffset + iter] inv = false →
      absAnyRegPending [sbSgprOffset + lim] inv = false →
      GSyncTripleArch arch inv body inv →
      absLe inv post = true →
      GSyncTripleArch arch pre (.forRange tag iter lim trips body) post
  | pingPong {pre inv0 inv1 post : AbsScoreboard} {tag : String} {iter lim : ℕ}
      {halfTrips : GDimExpr} {prolog phase0 phase1 epilog : GStmt} :
      GSyncTripleArch arch pre prolog inv0 →
      absAnyRegPending [sbSgprOffset + iter] inv0 = false →
      absAnyRegPending [sbSgprOffset + lim] inv0 = false →
      absAnyRegPending [sbSgprOffset + iter] inv1 = false →
      GSyncTripleArch arch inv0 phase0 inv1 →
      GSyncTripleArch arch inv1 phase1 inv0 →
      GSyncTripleArch arch inv0 epilog post →
      GSyncTripleArch arch pre (.pingPong tag iter lim halfTrips prolog phase0 phase1 epilog) post
  | ctaGrid {pre post : AbsScoreboard} {tag : String} {numCtas : GDimExpr}
      {waves : ℕ} {body : GStmt} :
      GSyncTripleArch arch pre body post →
      GSyncTripleArch arch pre (.ctaGrid tag numCtas waves body) post
  | call {pre post : AbsScoreboard} {nm : String} {body : GStmt} :
      GSyncTripleArch arch pre body post →
      GSyncTripleArch arch pre (.call nm body) post

/-- Default CDNA3 (`"gfx942"`) alias for `GSyncTripleArch`. -/
abbrev GSyncTriple := GSyncTripleArch "gfx942"

/-- Trace-partitioned synchronization proof tracking separate abstract scoreboards per path predicate `Bool`. -/
structure GSyncSplitArch (arch : String) (pre : Bool → AbsScoreboard) (s : GStmt)
    (post : Bool → AbsScoreboard) : Prop where
  onTrue : GSyncTripleArch arch (pre true) s (post true)
  onFalse : GSyncTripleArch arch (pre false) s (post false)

abbrev GSyncSplit := GSyncSplitArch "gfx942"

theorem GSyncSplitArch.toTriple_predSplit {arch : String} {pre postT postE : Bool → AbsScoreboard}
    {a0 post : AbsScoreboard} {tag : String} {cond : ℕ} {t e : GStmt}
    (hcond : absAnyRegPending [sbSgprOffset + cond] a0 = false)
    (h0T : absLe a0 (pre true) = true)
    (h0F : absLe a0 (pre false) = true)
    (ht : GSyncSplitArch arch pre t postT)
    (he : GSyncSplitArch arch pre e postE)
    (hleT : absLe (postT true) post = true)
    (hleF : absLe (postE false) post = true) :
    GSyncTripleArch arch a0 (.predSplit tag cond t e) post :=
  GSyncTripleArch.predSplit hcond
    (GSyncTripleArch.conseq h0T ht.onTrue (absLe_refl _))
    (GSyncTripleArch.conseq h0F he.onFalse (absLe_refl _))
    hleT hleF

theorem GSyncSplit.toTriple_predSplit {pre postT postE : Bool → AbsScoreboard}
    {a0 post : AbsScoreboard} {tag : String} {cond : ℕ} {t e : GStmt}
    (hcond : absAnyRegPending [sbSgprOffset + cond] a0 = false)
    (h0T : absLe a0 (pre true) = true)
    (h0F : absLe a0 (pre false) = true)
    (ht : GSyncSplit pre t postT)
    (he : GSyncSplit pre e postE)
    (hleT : absLe (postT true) post = true)
    (hleF : absLe (postE false) post = true) :
    GSyncTriple a0 (.predSplit tag cond t e) post :=
  GSyncSplitArch.toTriple_predSplit hcond h0T h0F ht he hleT hleF

end OpLean.Lang
