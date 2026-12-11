/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.AutoSyncCross

/-!
# `insertAutoSync` is scoreboard-safe by construction (`OpLean.High.AutoSyncTriple`)

`checkSyncAuto` re-verifies, per program, that the body synchronised by `insertAutoSync` is
scoreboard safe (a `GSyncTripleArch` derivation). For bodies without conditionals and `pingPong`
(`syncFree`) this is a theorem: **`insertAutoSync_triple`**,
`GSyncTripleArch arch emptyAbs (insertAutoSync arch g) emptyAbs`.

The derivation follows `insertAutoSyncAux` and uses its own abstract states as the intermediate
assertions: every inserted wait is an atomic step whose abstract effect is below the state
`minimalWaitForOp` claims (`minimalWait_triple`, through the consequence rule), the event after
the wait is safe in the claimed state (`minimalWait_safe`), and every loop gets the invariant
`emptyAbs` (the loop entry and back edge are full drains, `drainAll_triple`). Overflow slots stay
blank (`NoOvf`), which is what makes the claimed states comparable.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

/-- No conditional and no `pingPong`. -/
def syncFree : GStmt → Bool
  | .seq a b => syncFree a && syncFree b
  | .ctaGrid _ _ _ b => syncFree b
  | .call _ b => syncFree b
  | .forRange _ _ _ _ b => syncFree b
  | .ifScalar .. => false
  | .predSplit .. => false
  | .pingPong .. => false
  | _ => true

theorem syncFree_of_noVm : ∀ {g : GStmt}, noVm g = true → syncFree g = true := by
  intro g
  induction g with
  | seq a b iha ihb =>
      intro h; simp only [noVm, Bool.and_eq_true] at h; simp [syncFree, iha h.1, ihb h.2]
  | ctaGrid _ _ _ b ih => intro h; exact ih h
  | call _ b ih => intro h; exact ih h
  | forRange _ _ _ _ b ih => intro h; exact ih h
  | ifScalar => intro h; simp [noVm] at h
  | predSplit => intro h; simp [noVm] at h
  | pingPong => intro h; simp [noVm] at h
  | _ => intro _; rfl

theorem syncFree_of_barClean {arch : String} : ∀ {g : GStmt} {sb : AbsScoreboard},
    barClean arch sb g = true → syncFree g = true := by
  intro g
  induction g with
  | seq a b iha ihb =>
      intro sb h
      simp only [barClean, Bool.and_eq_true] at h
      simp [syncFree, iha h.1, ihb h.2]
  | ctaGrid _ _ _ b ih => intro sb h; exact ih (by simpa [barClean] using h)
  | call _ b ih => intro sb h; exact ih (by simpa [barClean] using h)
  | forRange _ _ _ _ b ih => intro sb h; exact ih (by simpa [barClean] using h)
  | ifScalar => intro sb h; simp [barClean] at h
  | predSplit => intro sb h; simp [barClean] at h
  | pingPong => intro sb h; simp [barClean] at h
  | _ => intro _ _; rfl

/-! ## 1. The abstract order -/

theorem slotLe_refl (a : AbsPendingOp) : slotLe a a = true := by
  simp [slotLe, slotHasReg, slotHasLdsReadReg, List.all_eq_true, List.any_eq_true]

theorem slotLe_empty (a : AbsPendingOp) : slotLe emptyAbsSlot a = true := by
  simp [slotLe, emptyAbsSlot]

theorem absQueueLeTail_empty (oy : AbsPendingOp) :
    ∀ ys : List AbsPendingOp, absQueueLeTail oy emptyAbsSlot ys = true
  | [] => slotLe_empty _
  | _ :: ys => by simp [absQueueLeTail, slotLe_empty, absQueueLeTail_empty oy ys]

theorem absQueueLeAux_refl (o : AbsPendingOp) :
    ∀ xs : List AbsPendingOp, absQueueLeAux xs xs o o = true
  | [] => by simp [absQueueLeAux, absQueueLeTail, slotLe_refl]
  | x :: xs => by simp [absQueueLeAux, slotLe_refl, absQueueLeAux_refl o xs]

theorem absQueueLe_refl (a : AbsQueue) : absQueueLe a a = true := by
  simp [absQueueLe, absQueueLeAux_refl]

theorem absLe_refl (a : AbsScoreboard) : absLe a a = true := by
  simp [absLe, absQueueLe_refl]

theorem absQueueLeAux_prefix (oy : AbsPendingOp) :
    ∀ xs ys : List AbsPendingOp, xs <+: ys → absQueueLeAux xs ys emptyAbsSlot oy = true
  | [], ys, _ => by simp [absQueueLeAux, absQueueLeTail_empty]
  | x :: xs, [], h => by simp at h
  | x :: xs, y :: ys, h => by
      obtain ⟨rfl, h'⟩ := List.cons_prefix_cons.1 h
      simp [absQueueLeAux, slotLe_refl, absQueueLeAux_prefix oy xs ys h']

theorem absQueueLe_wait {k : Nat} {aq : AbsQueue} (h : aq.overflow = emptyAbsSlot) :
    absQueueLe (absWaitQueue k aq) aq = true := by
  unfold absWaitQueue
  split
  · rename_i hk
    simp only [absQueueLe, Bool.and_eq_true]
    refine ⟨absQueueLeAux_prefix _ _ _ (List.take_prefix _ _), ?_⟩
    cases hf : aq.front with
    | nil => simp [absQueueIsEmpty, emptyAbsSlot]
    | cons x xs => simp [absQueueIsEmpty, hf]
  · exact absQueueLe_refl _

theorem absQueueLe_waitLgkm {k : Nat} {aq : AbsQueue} (h : aq.overflow = emptyAbsSlot) :
    absQueueLe (absWaitLgkmQueue k aq) aq = true := by
  unfold absWaitLgkmQueue
  split
  · simp only [absQueueLe, Bool.and_eq_true]
    refine ⟨?_, by simp [absQueueIsEmpty, emptyAbsQueue, emptyAbsSlot]⟩
    simp [emptyAbsQueue, absQueueLeAux, absQueueLeTail_empty]
  · split
    · exact absQueueLe_refl _
    · exact absQueueLe_wait h

theorem absWaitQueue_zero (aq : AbsQueue) : absWaitQueue 0 aq = emptyAbsQueue := by
  simp [absWaitQueue, emptyAbsQueue]

theorem absWaitLgkmQueue_zero (aq : AbsQueue) : absWaitLgkmQueue 0 aq = emptyAbsQueue := by
  simp [absWaitLgkmQueue]

theorem absQueue_eq_empty {aq : AbsQueue} (h1 : aq.front = []) (h2 : aq.overflow = emptyAbsSlot) :
    aq = emptyAbsQueue := by
  cases aq; simp_all [emptyAbsQueue]

theorem absWaitQueue_of_empty (k : Nat) : absWaitQueue k emptyAbsQueue = emptyAbsQueue := by
  unfold absWaitQueue emptyAbsQueue; split <;> simp

theorem absWaitLgkmQueue_of_empty (k : Nat) : absWaitLgkmQueue k emptyAbsQueue = emptyAbsQueue := by
  unfold absWaitLgkmQueue
  split
  · rfl
  · split
    · rfl
    · exact absWaitQueue_of_empty k

theorem absAnyRegPending_emptyAbs (regs : List Nat) : absAnyRegPending regs emptyAbs = false := by
  simp [absAnyRegPending, emptyAbs, emptyAbsQueue, emptyAbsSlot]

theorem absStepSafe_emptyAbs (op : SbOp) : absStepSafe emptyAbs op = true := by
  cases op <;> simp [absStepSafe, absStepRegSafe, absStepLdsSafe, absAnyRegPending,
    absNonVmRegPending, absLdsReadRegPending, absLdsWritePending, absLdsPending, absBarrierSafe,
    absQueueIsEmpty, emptyAbs, emptyAbsQueue, emptyAbsSlot]

/-! ## 2. Triples of the inserted waits -/

variable {arch : String}

theorem triple_eq {pre q q' : AbsScoreboard} {s : GStmt}
    (h : GSyncTripleArch arch pre s q) (e : q = q') : GSyncTripleArch arch pre s q' :=
  e ▸ h

theorem triple_waitBoth (sb : AbsScoreboard) (a b : Nat) :
    GSyncTripleArch arch sb (.waitBoth a b) (absStepNext sb (.waitcnt a b)) :=
  .atomic sb _ _ rfl rfl

theorem triple_waitVm (sb : AbsScoreboard) (a : Nat) :
    GSyncTripleArch arch sb (.waitVm a) (absStepNext sb (.waitcnt a 65535)) :=
  .atomic sb _ _ rfl rfl

theorem triple_waitLgkm (sb : AbsScoreboard) (b : Nat) :
    GSyncTripleArch arch sb (.waitLgkm b) (absStepNext sb (.waitcnt 65535 b)) :=
  .atomic sb _ _ rfl rfl

theorem triple_waitVs (sb : AbsScoreboard) (n : Nat) :
    GSyncTripleArch arch sb (.waitVs n) (absStepNext sb (.waitVscnt n)) :=
  .atomic sb _ _ rfl rfl

theorem triple_weaken {pre q q' : AbsScoreboard} {s : GStmt}
    (h : GSyncTripleArch arch pre s q) (e : absLe q q' = true) :
    GSyncTripleArch arch pre s q' :=
  .conseq (absLe_refl pre) h e

/-- **The waits chosen by `minimalWaitForOp`** are scoreboard-safe and end below the claimed
state; a `skip` keeps the state. -/
theorem minimalWait_triple (sb : AbsScoreboard) (op : SbOp) (hO : NoOvf sb) :
    GSyncTripleArch arch sb (minimalWaitForOp sb op).1 (minimalWaitForOp sb op).2 ∧
      ((minimalWaitForOp sb op).1 = .skip → (minimalWaitForOp sb op).2 = sb) := by
  obtain ⟨o1, o2, o3⟩ := hO
  unfold minimalWaitForOp
  split
  · exact ⟨.skip sb, fun _ => rfl⟩
  dsimp only
  split
  · exact ⟨triple_waitVs sb _, fun h => by cases h⟩
  split
  · refine ⟨triple_weaken (triple_waitVm sb _) ?_, fun h => by cases h⟩
    simp [absLe, absStepNext, absQueueLe_refl, absQueueLe_waitLgkm o2]
  split
  · refine ⟨triple_weaken (triple_waitLgkm sb _) ?_, fun h => by cases h⟩
    simp [absLe, absStepNext, absQueueLe_refl, absQueueLe_wait o1]
  split
  · exact ⟨triple_waitBoth sb _ _, fun h => by cases h⟩
  split
  · refine ⟨.seq (triple_waitLgkm sb _) (triple_weaken (triple_waitVs _ 0) ?_), fun h => by cases h⟩
    simp [absLe, absStepNext, absQueueLe_refl, absQueueLe_wait o1]
  split
  · exact ⟨.seq (triple_waitBoth sb _ _) (triple_waitVs _ 0), fun h => by cases h⟩
  · split
    · refine ⟨triple_eq (.seq (triple_waitBoth sb 0 0) (triple_waitVs _ 0)) ?_, fun h => by cases h⟩
      simp [absStepNext, absWaitQueue_zero, absWaitLgkmQueue_zero, emptyAbs]
    · rename_i hvs
      refine ⟨triple_eq (triple_waitBoth sb 0 0) ?_, fun h => by cases h⟩
      have hv : sb.vs = emptyAbsQueue :=
        absQueue_eq_empty (List.eq_nil_of_length_eq_zero (by omega)) o3
      simp [absStepNext, absWaitQueue_zero, absWaitLgkmQueue_zero, emptyAbs, hv]

/-- **The full drain** (loop entry / back edge, kernel exit). -/
theorem drainAll_triple (sb : AbsScoreboard) (hO : NoOvf sb) :
    GSyncTripleArch arch sb (drainAllWait sb).1 emptyAbs ∧
      ((drainAllWait sb).1 = .skip → sb = emptyAbs) := by
  obtain ⟨⟨vf, vo⟩, ⟨lf, lo⟩, ⟨sf, so⟩⟩ := sb
  obtain ⟨o1, o2, o3⟩ := hO
  simp only at o1 o2 o3
  subst o1 o2 o3
  unfold drainAllWait
  cases vf <;> cases lf <;> cases sf <;>
    simp only [absQueueIsEmpty, emptyAbsSlot, List.isEmpty_nil, List.isEmpty_cons, Bool.and_true,
      Bool.not_true, Bool.not_false, Bool.and_false, Bool.false_and, Bool.true_and,
      Bool.false_eq_true, ite_false, ite_true, Bool.and_self, beq_iff_eq, reduceCtorEq,
      beq_self_eq_true, Bool.or_false, Bool.or_true] <;>
    first
      | exact ⟨.skip _, fun _ => rfl⟩
      | (refine ⟨triple_eq (triple_waitBoth _ 0 0) ?_, fun h => by cases h⟩
         simp [absStepNext, absWaitQueue_zero, absWaitLgkmQueue_zero, emptyAbs, emptyAbsQueue,
           emptyAbsSlot])
      | (refine ⟨triple_eq (triple_waitVm _ 0) ?_, fun h => by cases h⟩
         simp [absStepNext, absWaitQueue_zero, absWaitLgkmQueue, absWaitQueue, absQueueHasSmem,
           emptyAbs, emptyAbsQueue, emptyAbsSlot, absSlotHasSmem])
      | (refine ⟨triple_eq (triple_waitLgkm _ 0) ?_, fun h => by cases h⟩
         simp [absStepNext, absWaitQueue, absWaitLgkmQueue_zero, emptyAbs, emptyAbsQueue,
           emptyAbsSlot])
      | (refine ⟨triple_eq (triple_waitVs _ 0) ?_, fun h => by cases h⟩
         simp [absStepNext, absWaitQueue_zero, emptyAbs, emptyAbsQueue, emptyAbsSlot])
      | (refine ⟨triple_eq (.seq (triple_waitBoth _ 0 0) (triple_waitVs _ 0)) ?_,
           fun h => by cases h⟩
         simp [absStepNext, absWaitQueue_zero, absWaitLgkmQueue_zero, emptyAbs, emptyAbsQueue,
           emptyAbsSlot])
      | (refine ⟨triple_eq (.seq (triple_waitVm _ 0) (triple_waitVs _ 0)) ?_, fun h => by cases h⟩
         simp [absStepNext, absWaitQueue_zero, absWaitLgkmQueue, absWaitQueue, absQueueHasSmem,
           emptyAbs, emptyAbsQueue, emptyAbsSlot, absSlotHasSmem])
      | (refine ⟨triple_eq (.seq (triple_waitLgkm _ 0) (triple_waitVs _ 0)) ?_,
           fun h => by cases h⟩
         simp [absStepNext, absWaitQueue, absWaitLgkmQueue_zero, emptyAbs, emptyAbsQueue,
           emptyAbsSlot])

/-! ## 3. Along `insertAutoSyncAux` -/

theorem wrapSeq_eq_skip {a b : GStmt} (h : wrapSeq a b = .skip) : a = .skip ∧ b = .skip := by
  unfold wrapSeq at h
  split at h
  · exact ⟨rfl, h⟩
  · exact ⟨h, rfl⟩
  · cases h

theorem triple_wrapSeq {pre mid q : AbsScoreboard} {a b : GStmt}
    (ha : GSyncTripleArch arch pre a mid) (hb : GSyncTripleArch arch mid b q)
    (ea : a = .skip → mid = pre) (eb : b = .skip → q = mid) :
    GSyncTripleArch arch pre (wrapSeq a b) q := by
  unfold wrapSeq
  split
  · rw [← ea rfl]; exact hb
  · rw [eb rfl]; exact ha
  · exact .seq ha hb

/-- An atomic statement with the waits inserted before it. -/
theorem triple_atomic {s : GStmt} {ins : Cdna3Instr} (hc : compileAtomicInstr? s = some ins)
    {sb : AbsScoreboard} (hO : NoOvf sb) :
    GSyncTripleArch arch sb (insertAutoSyncAux arch sb s).1 (insertAutoSyncAux arch sb s).2 ∧
      NoOvf (insertAutoSyncAux arch sb s).2 ∧
      ((insertAutoSyncAux arch sb s).1 = .skip → (insertAutoSyncAux arch sb s).2 = sb) := by
  obtain ⟨op, hop⟩ := atomicSbOpFor?_isSome_of_compile (arch := arch) hc
  rw [insertAutoSyncAux_atomic hc hop]
  obtain ⟨hT, hE⟩ := minimalWait_triple (arch := arch) sb op hO
  have hS : absStepSafe (minimalWaitForOp sb op).2 op = true := by
    rcases minimalWait_safe sb op hO with h | h
    · exact h
    · rw [h]; exact absStepSafe_emptyAbs op
  have hs : s ≠ .skip := by
    rintro rfl; simp [compileAtomicInstr?] at hc
  refine ⟨triple_wrapSeq hT (.atomic _ s op hop hS) hE (fun h => absurd h hs),
    noOvf_step op (noOvf_minimalWait op hO), fun h => absurd (wrapSeq_eq_skip h).2 hs⟩

/-- **Scoreboard safety of `insertAutoSyncAux` by construction.** -/
theorem insertAutoSyncAux_triple (arch : String) :
    ∀ (g : GStmt) (sb : AbsScoreboard), syncFree g = true → NoOvf sb →
      GSyncTripleArch arch sb (insertAutoSyncAux arch sb g).1 (insertAutoSyncAux arch sb g).2 ∧
        NoOvf (insertAutoSyncAux arch sb g).2 ∧
        ((insertAutoSyncAux arch sb g).1 = .skip → (insertAutoSyncAux arch sb g).2 = sb) := by
  intro g
  induction g
  case skip => intro sb _ hO; exact ⟨.skip sb, hO, fun _ => rfl⟩
  case comment => intro sb _ hO; exact ⟨.comment sb _, hO, fun _ => rfl⟩
  case seq a b iha ihb =>
      intro sb hf hO
      simp only [syncFree, Bool.and_eq_true] at hf
      obtain ⟨t1, o1, e1⟩ := iha sb hf.1 hO
      obtain ⟨t2, o2, e2⟩ := ihb _ hf.2 o1
      rw [insertAutoSyncAux_seq]
      refine ⟨triple_wrapSeq t1 t2 e1 e2, o2, fun h => ?_⟩
      obtain ⟨h1, h2⟩ := wrapSeq_eq_skip h
      exact (e2 h2).trans (e1 h1)
  case ctaGrid tag n w b ih =>
      intro sb hf hO
      obtain ⟨t, o, -⟩ := ih sb hf hO
      exact ⟨.ctaGrid t, o, fun h => by cases h⟩
  case call nm b ih =>
      intro sb hf hO
      obtain ⟨t, o, -⟩ := ih sb hf hO
      exact ⟨.call t, o, fun h => by cases h⟩
  case ifScalar => intro sb hf; simp [syncFree] at hf
  case predSplit => intro sb hf; simp [syncFree] at hf
  case pingPong => intro sb hf; simp [syncFree] at hf
  case forRange tag iter lim trips body ih =>
      intro sb hf hO
      obtain ⟨tE, eE⟩ := drainAll_triple (arch := arch) sb hO
      have hD : (drainAllWait sb).2 = emptyAbs := rfl
      obtain ⟨tB, oB, eB⟩ := ih emptyAbs hf noOvf_emptyAbs
      obtain ⟨tW, eW⟩ := drainAll_triple (arch := arch) _ oB
      have hBody : GSyncTripleArch arch emptyAbs
          (wrapSeq (insertAutoSyncAux arch emptyAbs body).1
            (drainAllWait (insertAutoSyncAux arch emptyAbs body).2).1) emptyAbs :=
        triple_wrapSeq tB tW eB (fun h => (eW h).symm)
      have hLoop : GSyncTripleArch arch emptyAbs
          (.forRange tag iter lim trips (wrapSeq (insertAutoSyncAux arch emptyAbs body).1
            (drainAllWait (insertAutoSyncAux arch emptyAbs body).2).1)) emptyAbs :=
        .forRange (absLe_refl _) (absAnyRegPending_emptyAbs _) (absAnyRegPending_emptyAbs _) hBody
          (absLe_refl _)
      refine ⟨?_, ?_, ?_⟩
      · simp only [insertAutoSyncAux]
        rw [hD]
        exact triple_wrapSeq tE hLoop (fun h => (eE h).symm) (fun h => by cases h)
      · simp only [insertAutoSyncAux]; rw [hD]; exact noOvf_emptyAbs
      · simp only [insertAutoSyncAux]
        intro h
        exact absurd (wrapSeq_eq_skip h).2 (by simp)
  case letScalar dst sop s0 s1 =>
      intro sb _ hO
      cases sop <;> exact triple_atomic rfl hO
  all_goals
    intro sb _ hO
    exact triple_atomic rfl hO

/-- **`insertAutoSync` is scoreboard safe** for every body without conditionals and `pingPong`:
the synchronised body has a `GSyncTripleArch` derivation from and to the empty scoreboard. -/
theorem insertAutoSync_triple (arch : String) {g : GStmt} (hf : syncFree g = true) :
    GSyncTripleArch arch emptyAbs (insertAutoSync arch g) emptyAbs := by
  obtain ⟨t, o, e⟩ := insertAutoSyncAux_triple arch g emptyAbs hf noOvf_emptyAbs
  obtain ⟨tD, eD⟩ := drainAll_triple (arch := arch) _ o
  unfold insertAutoSync
  exact triple_wrapSeq t tD e (fun h => (eD h).symm)

/-- **Lowered kernels**: the scoreboard proof of the synchronised body, without `checkSyncAuto`. -/
theorem lowerHKernel_syncTriple {hk : HKernel} (hf : syncFree (lowerHKernelRaw hk) = true) :
    GSyncTripleArch (lowerHKernel hk).arch emptyAbs (lowerHKernel hk).body emptyAbs :=
  insertAutoSync_triple hk.arch hf

end OpLean.High
