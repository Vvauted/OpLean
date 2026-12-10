/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.AsyncMachineDefs
public import OpLean.High.Refinement

/-!
# Instruction Traces of Structured Programs (`OpLean.High.GTrace`)

`BvWgGStmtWP` is the weakest-precondition judgment for structured instruction-level programs
(`GStmt`) on workgroup states. `AsyncMachineDefs` executes straight-line instruction traces
(`MProg`). This file connects the two:

* `GTrace s st tr`: `tr` is the instruction trace that every wave executes when `s` runs in
  lock-step from the workgroup state `st`. Loops and conditionals are unrolled along the lock-step
  run; their control effects (setting the condition flag, incrementing the loop counter) appear as
  the wave-private pseudo-operations `privSetScc` and `privBumpIter`.
* `bvWgGStmtWP_gtrace`: a `BvWgGStmtWP` derivation determines such a trace, and the lock-step run
  of the trace satisfies the postcondition.
* `GTrace.det`: the trace is unique (for a non-empty workgroup).
* Structural lemmas: `MProg.lockRun_append`, and inversion lemmas for `GTrace` on each statement
  form.

The loop of a `pingPong` statement is traced as the same statement with prologue `skip`
(`GTrace.pingPong_iff_loop`, `GTrace.pingPongLoop_iff`), which keeps `GTrace` a single inductive
predicate.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Lock-Step Runs of Traces
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
theorem MProg.lockRun_nil {NW W : Nat} (st : BvWorkgroupState NW W) :
    MProg.lockRun ([] : MProg W) st = st := rfl

omit [OpLean.Lang.HwFp] in
theorem MProg.lockRun_cons_barrier {NW W : Nat} (tr : MProg W) (st : BvWorkgroupState NW W) :
    MProg.lockRun (MItem.barrier :: tr) st = MProg.lockRun tr st := rfl

omit [OpLean.Lang.HwFp] in
theorem MProg.lockRun_barrier {NW W : Nat} (st : BvWorkgroupState NW W) :
    MProg.lockRun ([MItem.barrier] : MProg W) st = st := rfl

omit [OpLean.Lang.HwFp] in
theorem MProg.lockRun_append {NW W : Nat} (tr₁ tr₂ : MProg W) (st : BvWorkgroupState NW W) :
    MProg.lockRun (tr₁ ++ tr₂) st = MProg.lockRun tr₂ (MProg.lockRun tr₁ st) := by
  induction tr₁ generalizing st with
  | nil => rfl
  | cons x tr ih =>
      cases x with
      | op o => exact ih (applyWaves o.lift (List.finRange NW) st)
      | barrier => exact ih st

omit [OpLean.Lang.HwFp] in
theorem MProg.lockRun_cons {NW W : Nat} (x : MItem W) (tr : MProg W)
    (st : BvWorkgroupState NW W) :
    MProg.lockRun (x :: tr) st = MProg.lockRun tr (MProg.lockRun [x] st) :=
  MProg.lockRun_append [x] tr st

omit [OpLean.Lang.HwFp] in
/-- Applying an operation wave by wave along a list is one `execWgEpoch` along that list. -/
private theorem applyWaves_lift {NW W : Nat} (o : WaveOp W) (l : List (Fin NW))
    (st : BvWorkgroupState NW W) :
    applyWaves (WaveOp.lift o) l st = execWgEpoch (fun _ => o.step) l st := by
  induction l generalizing st with
  | nil => rfl
  | cons w l ih => exact ih (applyWaveResult st w (o.step (waveView st w)))

omit [OpLean.Lang.HwFp] in
/-- The lock-step run of a single operation is one barrier epoch along the wave order
`0, …, NW - 1`. -/
theorem MProg.lockRun_op {NW W : Nat} (o : WaveOp W) (st : BvWorkgroupState NW W) :
    MProg.lockRun [MItem.op o] st = execWgEpoch (fun _ => o.step) (List.finRange NW) st :=
  applyWaves_lift o (List.finRange NW) st

omit [OpLean.Lang.HwFp] in
private theorem validWaveSchedule_finRange (NW : Nat) : ValidWaveSchedule NW (List.finRange NW) :=
  ⟨List.nodup_finRange NW, List.mem_finRange⟩

omit [OpLean.Lang.HwFp] in
/-- A wave-private pseudo-operation updates every wave's private state and nothing else. -/
theorem MProg.lockRun_privOp {NW W : Nat} (f : BvWavePriv W → BvWavePriv W)
    (st : BvWorkgroupState NW W) :
    MProg.lockRun [MItem.op (privOp f)] st = { st with waves := fun w => f (st.waves w) } := by
  rw [MProg.lockRun_op]
  exact wgEpoch_readOnly_confluent (fun _ => (privOp f).step) (fun _ _ => rfl) (fun _ _ => rfl)
    (validWaveSchedule_finRange NW) st

/-- Wave-private effect of a branch or loop header: set the condition flag. -/
def privSetScc {W : Nat} (b : Bool) (p : BvWavePriv W) : BvWavePriv W :=
  { p with scc := b }

/-- Wave-private effect of a loop latch (`s_add_u32 iter, iter, 1`): increment the loop counter
and write the carry into the condition flag. -/
def privBumpIter {W : Nat} (iter : Nat) (p : BvWavePriv W) : BvWavePriv W :=
  { p with sgprs := bvSetIdx p.sgprs iter (p.sgprs iter + 1#32)
           scc := decide (2 ^ 32 ≤ (p.sgprs iter).toNat + 1) }

omit [OpLean.Lang.HwFp] in
theorem MProg.lockRun_setScc {NW W : Nat} (b : Bool) (st : BvWorkgroupState NW W) :
    MProg.lockRun [MItem.op (privOp (privSetScc b))] st = setAllWavesScc st b :=
  MProg.lockRun_privOp (privSetScc b) st

omit [OpLean.Lang.HwFp] in
theorem MProg.lockRun_bumpIter {NW W : Nat} (iter : Nat) (st : BvWorkgroupState NW W) :
    MProg.lockRun [MItem.op (privOp (privBumpIter iter))] st = bumpAllWavesIter st iter :=
  MProg.lockRun_privOp (privBumpIter iter) st

omit [OpLean.Lang.HwFp] in
theorem MProg.lockRun_cons_setScc {NW W : Nat} (b : Bool) (tr : MProg W)
    (st : BvWorkgroupState NW W) :
    MProg.lockRun (MItem.op (privOp (privSetScc b)) :: tr) st =
      MProg.lockRun tr (setAllWavesScc st b) := by
  rw [MProg.lockRun_cons, MProg.lockRun_setScc]

omit [OpLean.Lang.HwFp] in
theorem MProg.lockRun_cons_bumpIter {NW W : Nat} (iter : Nat) (tr : MProg W)
    (st : BvWorkgroupState NW W) :
    MProg.lockRun (MItem.op (privOp (privBumpIter iter)) :: tr) st =
      MProg.lockRun tr (bumpAllWavesIter st iter) := by
  rw [MProg.lockRun_cons, MProg.lockRun_bumpIter]

-- ===========================================================================
-- 2. The Trace Relation
-- ===========================================================================

/-- `GTrace s st tr`: `tr` is the instruction trace that every wave executes when the structured
program `s` runs in lock-step from workgroup state `st`.

Wait statements leave no trace, `barrier` leaves a barrier, and every other atomic statement leaves
its compiled instruction. Branch and loop headers leave `privSetScc`, loop latches leave
`privBumpIter`. The loop of a `pingPong` is traced as the same statement with prologue `skip`. -/
inductive GTrace {NW W : Nat} : GStmt → BvWorkgroupState NW W → MProg W → Prop where
  | skip {st : BvWorkgroupState NW W} : GTrace .skip st []
  | comment {tag : String} {st : BvWorkgroupState NW W} : GTrace (.comment tag) st []
  | waitVm {k : Nat} {st : BvWorkgroupState NW W} : GTrace (.waitVm k) st []
  | waitLgkm {k : Nat} {st : BvWorkgroupState NW W} : GTrace (.waitLgkm k) st []
  | waitBoth {vm lgkm : Nat} {st : BvWorkgroupState NW W} : GTrace (.waitBoth vm lgkm) st []
  | waitVs {k : Nat} {st : BvWorkgroupState NW W} : GTrace (.waitVs k) st []
  | barrier {st : BvWorkgroupState NW W} : GTrace .barrier st [MItem.barrier]
  | atomic {s : GStmt} {op : SbOp} {ins : Cdna3Instr} {st : BvWorkgroupState NW W} :
      isWaitOnlyStmt s = false →
      s ≠ .barrier →
      s.atomicSbOp? = some op →
      compileAtomicInstr? s = some ins →
      GTrace s st [MItem.op (instrOp ins)]
  | seq {s₁ s₂ : GStmt} {st : BvWorkgroupState NW W} {tr₁ tr₂ : MProg W} :
      GTrace s₁ st tr₁ →
      GTrace s₂ (MProg.lockRun tr₁ st) tr₂ →
      GTrace (.seq s₁ s₂) st (tr₁ ++ tr₂)
  | ctaGrid {tag : String} {nc : GDimExpr} {waves : Nat} {body : GStmt}
      {st : BvWorkgroupState NW W} {tr : MProg W} :
      GTrace body st tr →
      GTrace (.ctaGrid tag nc waves body) st tr
  | call {nm : String} {body : GStmt} {st : BvWorkgroupState NW W} {tr : MProg W} :
      GTrace body st tr →
      GTrace (.call nm body) st tr
  | ifScalar_true {tag : String} {cond : Nat} {t e : GStmt}
      {st : BvWorkgroupState NW W} {tr : MProg W} :
      (∀ w : Fin NW, (st.waves w).sgprs cond ≠ 0#32) →
      GTrace t (setAllWavesScc st true) tr →
      GTrace (.ifScalar tag cond t e) st (MItem.op (privOp (privSetScc true)) :: tr)
  | ifScalar_false {tag : String} {cond : Nat} {t e : GStmt}
      {st : BvWorkgroupState NW W} {tr : MProg W} :
      (∀ w : Fin NW, (st.waves w).sgprs cond = 0#32) →
      GTrace e (setAllWavesScc st false) tr →
      GTrace (.ifScalar tag cond t e) st (MItem.op (privOp (privSetScc false)) :: tr)
  | forRange_exit {tag : String} {iter lim : Nat} {trips : GDimExpr} {body : GStmt}
      {st : BvWorkgroupState NW W} :
      (∀ w : Fin NW, ¬ (st.waves w).sgprs iter < (st.waves w).sgprs lim) →
      GTrace (.forRange tag iter lim trips body) st [MItem.op (privOp (privSetScc false))]
  | forRange_iter {tag : String} {iter lim : Nat} {trips : GDimExpr} {body : GStmt}
      {st : BvWorkgroupState NW W} {trB trRest : MProg W} :
      (∀ w : Fin NW, (st.waves w).sgprs iter < (st.waves w).sgprs lim) →
      GTrace body (setAllWavesScc st true) trB →
      GTrace (.forRange tag iter lim trips body)
        (bumpAllWavesIter (MProg.lockRun trB (setAllWavesScc st true)) iter) trRest →
      GTrace (.forRange tag iter lim trips body) st
        (MItem.op (privOp (privSetScc true)) ::
          (trB ++ MItem.op (privOp (privBumpIter iter)) :: trRest))
  | pingPong_exit {tag : String} {iter lim : Nat} {halfTrips : GDimExpr}
      {prolog p0 p1 epilog : GStmt} {st : BvWorkgroupState NW W} {trP trE : MProg W} :
      GTrace prolog st trP →
      (∀ w : Fin NW, ¬ ((MProg.lockRun trP st).waves w).sgprs iter <
        ((MProg.lockRun trP st).waves w).sgprs lim) →
      GTrace epilog (setAllWavesScc (MProg.lockRun trP st) false) trE →
      GTrace (.pingPong tag iter lim halfTrips prolog p0 p1 epilog) st
        (trP ++ MItem.op (privOp (privSetScc false)) :: trE)
  | pingPong_iter {tag : String} {iter lim : Nat} {halfTrips : GDimExpr}
      {prolog p0 p1 epilog : GStmt} {st : BvWorkgroupState NW W}
      {trP tr0 tr1 trRest : MProg W} :
      GTrace prolog st trP →
      (∀ w : Fin NW, ((MProg.lockRun trP st).waves w).sgprs iter <
        ((MProg.lockRun trP st).waves w).sgprs lim) →
      GTrace p0 (setAllWavesScc (MProg.lockRun trP st) true) tr0 →
      GTrace p1 (MProg.lockRun tr0 (setAllWavesScc (MProg.lockRun trP st) true)) tr1 →
      GTrace (.pingPong tag iter lim halfTrips .skip p0 p1 epilog)
        (bumpAllWavesIter
          (MProg.lockRun tr1 (MProg.lockRun tr0 (setAllWavesScc (MProg.lockRun trP st) true)))
          iter) trRest →
      GTrace (.pingPong tag iter lim halfTrips prolog p0 p1 epilog) st
        (trP ++ MItem.op (privOp (privSetScc true)) ::
          (tr0 ++ tr1 ++ MItem.op (privOp (privBumpIter iter)) :: trRest))

-- ===========================================================================
-- 3. Inversion Lemmas
-- ===========================================================================

theorem GTrace.skip_iff {NW W : Nat} {st : BvWorkgroupState NW W} {tr : MProg W} :
    GTrace .skip st tr ↔ tr = [] := by
  constructor
  · intro h
    cases h with
    | skip => rfl
    | atomic _ _ _ hins => exact absurd hins (by simp [compileAtomicInstr?])
  · rintro rfl; exact .skip

theorem GTrace.comment_iff {NW W : Nat} {tag : String} {st : BvWorkgroupState NW W}
    {tr : MProg W} : GTrace (.comment tag) st tr ↔ tr = [] := by
  constructor
  · intro h
    cases h with
    | comment => rfl
    | atomic _ _ _ hins => exact absurd hins (by simp [compileAtomicInstr?])
  · rintro rfl; exact .comment

theorem GTrace.waitVm_iff {NW W : Nat} {k : Nat} {st : BvWorkgroupState NW W} {tr : MProg W} :
    GTrace (.waitVm k) st tr ↔ tr = [] := by
  constructor
  · intro h
    cases h with
    | waitVm => rfl
    | atomic hw _ _ _ => exact absurd hw (by simp [isWaitOnlyStmt])
  · rintro rfl; exact .waitVm

theorem GTrace.waitLgkm_iff {NW W : Nat} {k : Nat} {st : BvWorkgroupState NW W} {tr : MProg W} :
    GTrace (.waitLgkm k) st tr ↔ tr = [] := by
  constructor
  · intro h
    cases h with
    | waitLgkm => rfl
    | atomic hw _ _ _ => exact absurd hw (by simp [isWaitOnlyStmt])
  · rintro rfl; exact .waitLgkm

theorem GTrace.waitBoth_iff {NW W : Nat} {vm lgkm : Nat} {st : BvWorkgroupState NW W}
    {tr : MProg W} : GTrace (.waitBoth vm lgkm) st tr ↔ tr = [] := by
  constructor
  · intro h
    cases h with
    | waitBoth => rfl
    | atomic hw _ _ _ => exact absurd hw (by simp [isWaitOnlyStmt])
  · rintro rfl; exact .waitBoth

theorem GTrace.waitVs_iff {NW W : Nat} {k : Nat} {st : BvWorkgroupState NW W} {tr : MProg W} :
    GTrace (.waitVs k) st tr ↔ tr = [] := by
  constructor
  · intro h
    cases h with
    | waitVs => rfl
    | atomic hw _ _ _ => exact absurd hw (by simp [isWaitOnlyStmt])
  · rintro rfl; exact .waitVs

theorem GTrace.barrier_iff {NW W : Nat} {st : BvWorkgroupState NW W} {tr : MProg W} :
    GTrace .barrier st tr ↔ tr = [MItem.barrier] := by
  constructor
  · intro h
    cases h with
    | barrier => rfl
    | atomic _ hb _ _ => exact absurd rfl hb
  · rintro rfl; exact .barrier

/-- An atomic statement other than a wait or a barrier is traced as its compiled instruction. -/
theorem GTrace.atomic_inv {NW W : Nat} {s : GStmt} {ins : Cdna3Instr}
    {st : BvWorkgroupState NW W} {tr : MProg W} (h : GTrace s st tr)
    (hw : isWaitOnlyStmt s = false) (hb : s ≠ .barrier)
    (hins : compileAtomicInstr? s = some ins) :
    tr = [MItem.op (instrOp ins)] := by
  cases h with
  | atomic _ _ _ hins' =>
      obtain rfl := Option.some.inj (hins'.symm.trans hins)
      rfl
  | barrier => exact absurd rfl hb
  | skip | waitVm | waitLgkm | waitBoth | waitVs => simp [isWaitOnlyStmt] at hw
  | _ => simp [compileAtomicInstr?] at hins

theorem GTrace.atomic_iff {NW W : Nat} {s : GStmt} {op : SbOp} {ins : Cdna3Instr}
    {st : BvWorkgroupState NW W} {tr : MProg W}
    (hw : isWaitOnlyStmt s = false) (hb : s ≠ .barrier)
    (hop : s.atomicSbOp? = some op) (hins : compileAtomicInstr? s = some ins) :
    GTrace s st tr ↔ tr = [MItem.op (instrOp ins)] := by
  constructor
  · intro h; exact h.atomic_inv hw hb hins
  · rintro rfl; exact .atomic hw hb hop hins

theorem GTrace.seq_iff {NW W : Nat} {s₁ s₂ : GStmt} {st : BvWorkgroupState NW W}
    {tr : MProg W} :
    GTrace (.seq s₁ s₂) st tr ↔
      ∃ tr₁ tr₂, GTrace s₁ st tr₁ ∧ GTrace s₂ (MProg.lockRun tr₁ st) tr₂ ∧ tr = tr₁ ++ tr₂ := by
  constructor
  · intro h
    cases h with
    | seq h₁ h₂ => exact ⟨_, _, h₁, h₂, rfl⟩
    | atomic _ _ _ hins => exact absurd hins (by simp [compileAtomicInstr?])
  · rintro ⟨tr₁, tr₂, h₁, h₂, rfl⟩; exact .seq h₁ h₂

theorem GTrace.ctaGrid_iff {NW W : Nat} {tag : String} {nc : GDimExpr} {waves : Nat}
    {body : GStmt} {st : BvWorkgroupState NW W} {tr : MProg W} :
    GTrace (.ctaGrid tag nc waves body) st tr ↔ GTrace body st tr := by
  constructor
  · intro h
    cases h with
    | ctaGrid h' => exact h'
    | atomic _ _ _ hins => exact absurd hins (by simp [compileAtomicInstr?])
  · exact .ctaGrid

theorem GTrace.call_iff {NW W : Nat} {nm : String} {body : GStmt}
    {st : BvWorkgroupState NW W} {tr : MProg W} :
    GTrace (.call nm body) st tr ↔ GTrace body st tr := by
  constructor
  · intro h
    cases h with
    | call h' => exact h'
    | atomic _ _ _ hins => exact absurd hins (by simp [compileAtomicInstr?])
  · exact .call

theorem GTrace.ifScalar_iff {NW W : Nat} {tag : String} {cond : Nat} {t e : GStmt}
    {st : BvWorkgroupState NW W} {tr : MProg W} :
    GTrace (.ifScalar tag cond t e) st tr ↔
      ((∀ w : Fin NW, (st.waves w).sgprs cond ≠ 0#32) ∧
        ∃ tr', GTrace t (setAllWavesScc st true) tr' ∧
          tr = MItem.op (privOp (privSetScc true)) :: tr') ∨
      ((∀ w : Fin NW, (st.waves w).sgprs cond = 0#32) ∧
        ∃ tr', GTrace e (setAllWavesScc st false) tr' ∧
          tr = MItem.op (privOp (privSetScc false)) :: tr') := by
  constructor
  · intro h
    cases h with
    | ifScalar_true hc h' => exact Or.inl ⟨hc, _, h', rfl⟩
    | ifScalar_false hc h' => exact Or.inr ⟨hc, _, h', rfl⟩
    | atomic _ _ _ hins => exact absurd hins (by simp [compileAtomicInstr?])
  · rintro (⟨hc, tr', h', rfl⟩ | ⟨hc, tr', h', rfl⟩)
    · exact .ifScalar_true hc h'
    · exact .ifScalar_false hc h'

theorem GTrace.forRange_iff {NW W : Nat} {tag : String} {iter lim : Nat} {trips : GDimExpr}
    {body : GStmt} {st : BvWorkgroupState NW W} {tr : MProg W} :
    GTrace (.forRange tag iter lim trips body) st tr ↔
      ((∀ w : Fin NW, ¬ (st.waves w).sgprs iter < (st.waves w).sgprs lim) ∧
        tr = [MItem.op (privOp (privSetScc false))]) ∨
      ((∀ w : Fin NW, (st.waves w).sgprs iter < (st.waves w).sgprs lim) ∧
        ∃ trB trRest, GTrace body (setAllWavesScc st true) trB ∧
          GTrace (.forRange tag iter lim trips body)
            (bumpAllWavesIter (MProg.lockRun trB (setAllWavesScc st true)) iter) trRest ∧
          tr = MItem.op (privOp (privSetScc true)) ::
            (trB ++ MItem.op (privOp (privBumpIter iter)) :: trRest)) := by
  constructor
  · intro h
    cases h with
    | forRange_exit hc => exact Or.inl ⟨hc, rfl⟩
    | forRange_iter hc hB hR => exact Or.inr ⟨hc, _, _, hB, hR, rfl⟩
    | atomic _ _ _ hins => exact absurd hins (by simp [compileAtomicInstr?])
  · rintro (⟨hc, rfl⟩ | ⟨hc, trB, trRest, hB, hR, rfl⟩)
    · exact .forRange_exit hc
    · exact .forRange_iter hc hB hR

/-- Inversion of the two `pingPong` rules. See `GTrace.pingPong_iff_loop` and
`GTrace.pingPongLoop_iff` for the decomposition into prologue and loop. -/
theorem GTrace.pingPong_iff {NW W : Nat} {tag : String} {iter lim : Nat} {halfTrips : GDimExpr}
    {prolog p0 p1 epilog : GStmt} {st : BvWorkgroupState NW W} {tr : MProg W} :
    GTrace (.pingPong tag iter lim halfTrips prolog p0 p1 epilog) st tr ↔
      (∃ trP trE, GTrace prolog st trP ∧
        (∀ w : Fin NW, ¬ ((MProg.lockRun trP st).waves w).sgprs iter <
          ((MProg.lockRun trP st).waves w).sgprs lim) ∧
        GTrace epilog (setAllWavesScc (MProg.lockRun trP st) false) trE ∧
        tr = trP ++ MItem.op (privOp (privSetScc false)) :: trE) ∨
      (∃ trP tr0 tr1 trRest, GTrace prolog st trP ∧
        (∀ w : Fin NW, ((MProg.lockRun trP st).waves w).sgprs iter <
          ((MProg.lockRun trP st).waves w).sgprs lim) ∧
        GTrace p0 (setAllWavesScc (MProg.lockRun trP st) true) tr0 ∧
        GTrace p1 (MProg.lockRun tr0 (setAllWavesScc (MProg.lockRun trP st) true)) tr1 ∧
        GTrace (.pingPong tag iter lim halfTrips .skip p0 p1 epilog)
          (bumpAllWavesIter
            (MProg.lockRun tr1 (MProg.lockRun tr0 (setAllWavesScc (MProg.lockRun trP st) true)))
            iter) trRest ∧
        tr = trP ++ MItem.op (privOp (privSetScc true)) ::
          (tr0 ++ tr1 ++ MItem.op (privOp (privBumpIter iter)) :: trRest)) := by
  constructor
  · intro h
    cases h with
    | pingPong_exit hP hc hE => exact Or.inl ⟨_, _, hP, hc, hE, rfl⟩
    | pingPong_iter hP hc h0 h1 hR => exact Or.inr ⟨_, _, _, _, hP, hc, h0, h1, hR, rfl⟩
    | atomic _ _ _ hins => exact absurd hins (by simp [compileAtomicInstr?])
  · rintro (⟨trP, trE, hP, hc, hE, rfl⟩ | ⟨trP, tr0, tr1, trRest, hP, hc, h0, h1, hR, rfl⟩)
    · exact .pingPong_exit hP hc hE
    · exact .pingPong_iter hP hc h0 h1 hR

/-- Exit rule of the `pingPong` loop (the statement with prologue `skip`): when the guard is
false for every wave, clear the condition flag and run the epilogue. -/
theorem GTrace.pingPongLoop_exit {NW W : Nat} {tag : String} {iter lim : Nat}
    {halfTrips : GDimExpr} {p0 p1 epilog : GStmt} {st : BvWorkgroupState NW W} {trE : MProg W}
    (hc : ∀ w : Fin NW, ¬ (st.waves w).sgprs iter < (st.waves w).sgprs lim)
    (hE : GTrace epilog (setAllWavesScc st false) trE) :
    GTrace (.pingPong tag iter lim halfTrips .skip p0 p1 epilog) st
      (MItem.op (privOp (privSetScc false)) :: trE) :=
  GTrace.pingPong_exit (trP := []) GTrace.skip hc hE

/-- Iteration rule of the `pingPong` loop (the statement with prologue `skip`): when the guard is
true for every wave, set the condition flag, run both phases, increment the counter, and loop. -/
theorem GTrace.pingPongLoop_iter {NW W : Nat} {tag : String} {iter lim : Nat}
    {halfTrips : GDimExpr} {p0 p1 epilog : GStmt} {st : BvWorkgroupState NW W}
    {tr0 tr1 trRest : MProg W}
    (hc : ∀ w : Fin NW, (st.waves w).sgprs iter < (st.waves w).sgprs lim)
    (h0 : GTrace p0 (setAllWavesScc st true) tr0)
    (h1 : GTrace p1 (MProg.lockRun tr0 (setAllWavesScc st true)) tr1)
    (hR : GTrace (.pingPong tag iter lim halfTrips .skip p0 p1 epilog)
      (bumpAllWavesIter (MProg.lockRun tr1 (MProg.lockRun tr0 (setAllWavesScc st true))) iter)
      trRest) :
    GTrace (.pingPong tag iter lim halfTrips .skip p0 p1 epilog) st
      (MItem.op (privOp (privSetScc true)) ::
        (tr0 ++ tr1 ++ MItem.op (privOp (privBumpIter iter)) :: trRest)) :=
  GTrace.pingPong_iter (trP := []) GTrace.skip hc h0 h1 hR

/-- The trace of a `pingPong` is the trace of its prologue followed by the trace of its loop,
where the loop is the same statement with prologue `skip`. -/
theorem GTrace.pingPong_iff_loop {NW W : Nat} {tag : String} {iter lim : Nat}
    {halfTrips : GDimExpr} {prolog p0 p1 epilog : GStmt} {st : BvWorkgroupState NW W}
    {tr : MProg W} :
    GTrace (.pingPong tag iter lim halfTrips prolog p0 p1 epilog) st tr ↔
      ∃ trP trL, GTrace prolog st trP ∧
        GTrace (.pingPong tag iter lim halfTrips .skip p0 p1 epilog) (MProg.lockRun trP st) trL ∧
        tr = trP ++ trL := by
  constructor
  · intro h
    rcases GTrace.pingPong_iff.1 h with
      ⟨trP, trE, hP, hc, hE, rfl⟩ | ⟨trP, tr0, tr1, trRest, hP, hc, h0, h1, hR, rfl⟩
    · exact ⟨trP, _, hP, GTrace.pingPongLoop_exit hc hE, rfl⟩
    · exact ⟨trP, _, hP, GTrace.pingPongLoop_iter hc h0 h1 hR, rfl⟩
  · rintro ⟨trP, trL, hP, hL, rfl⟩
    rcases GTrace.pingPong_iff.1 hL with
      ⟨trS, trE, hS, hc, hE, rfl⟩ | ⟨trS, tr0, tr1, trRest, hS, hc, h0, h1, hR, rfl⟩
    · obtain rfl := GTrace.skip_iff.1 hS
      exact GTrace.pingPong_exit hP hc hE
    · obtain rfl := GTrace.skip_iff.1 hS
      exact GTrace.pingPong_iter hP hc h0 h1 hR

/-- Unfolding of the `pingPong` loop (the statement with prologue `skip`). -/
theorem GTrace.pingPongLoop_iff {NW W : Nat} {tag : String} {iter lim : Nat}
    {halfTrips : GDimExpr} {p0 p1 epilog : GStmt} {st : BvWorkgroupState NW W} {tr : MProg W} :
    GTrace (.pingPong tag iter lim halfTrips .skip p0 p1 epilog) st tr ↔
      ((∀ w : Fin NW, ¬ (st.waves w).sgprs iter < (st.waves w).sgprs lim) ∧
        ∃ trE, GTrace epilog (setAllWavesScc st false) trE ∧
          tr = MItem.op (privOp (privSetScc false)) :: trE) ∨
      ((∀ w : Fin NW, (st.waves w).sgprs iter < (st.waves w).sgprs lim) ∧
        ∃ tr0 tr1 trRest, GTrace p0 (setAllWavesScc st true) tr0 ∧
          GTrace p1 (MProg.lockRun tr0 (setAllWavesScc st true)) tr1 ∧
          GTrace (.pingPong tag iter lim halfTrips .skip p0 p1 epilog)
            (bumpAllWavesIter (MProg.lockRun tr1 (MProg.lockRun tr0 (setAllWavesScc st true)))
              iter) trRest ∧
          tr = MItem.op (privOp (privSetScc true)) ::
            (tr0 ++ tr1 ++ MItem.op (privOp (privBumpIter iter)) :: trRest)) := by
  constructor
  · intro h
    rcases GTrace.pingPong_iff.1 h with
      ⟨trS, trE, hS, hc, hE, rfl⟩ | ⟨trS, tr0, tr1, trRest, hS, hc, h0, h1, hR, rfl⟩
    · obtain rfl := GTrace.skip_iff.1 hS
      exact Or.inl ⟨hc, trE, hE, rfl⟩
    · obtain rfl := GTrace.skip_iff.1 hS
      exact Or.inr ⟨hc, tr0, tr1, trRest, h0, h1, hR, rfl⟩
  · rintro (⟨hc, trE, hE, rfl⟩ | ⟨hc, tr0, tr1, trRest, h0, h1, hR, rfl⟩)
    · exact GTrace.pingPongLoop_exit hc hE
    · exact GTrace.pingPongLoop_iter hc h0 h1 hR

/-- A wait-only statement leaves no trace. -/
theorem GTrace.waitOnly_iff {NW W : Nat} {w : GStmt} (hw : isWaitOnlyStmt w = true)
    {st : BvWorkgroupState NW W} {tr : MProg W} :
    GTrace w st tr ↔ tr = [] := by
  induction w generalizing st tr with
  | skip => exact GTrace.skip_iff
  | waitVm k => exact GTrace.waitVm_iff
  | waitLgkm k => exact GTrace.waitLgkm_iff
  | waitBoth vm lg => exact GTrace.waitBoth_iff
  | waitVs k => exact GTrace.waitVs_iff
  | seq a b iha ihb =>
      simp only [isWaitOnlyStmt, Bool.and_eq_true] at hw
      rw [GTrace.seq_iff]
      constructor
      · rintro ⟨tr₁, tr₂, h₁, h₂, rfl⟩
        rw [(iha hw.1).1 h₁, (ihb hw.2).1 h₂]
        rfl
      · rintro rfl
        exact ⟨[], [], (iha hw.1).2 rfl, (ihb hw.2).2 rfl, rfl⟩
  | _ => simp [isWaitOnlyStmt] at hw

theorem GTrace.waitOnly {NW W : Nat} {w : GStmt} (hw : isWaitOnlyStmt w = true)
    {st : BvWorkgroupState NW W} {tr : MProg W} (h : GTrace w st tr) : tr = [] :=
  (GTrace.waitOnly_iff hw).1 h

-- ===========================================================================
-- 4. Atomic Statements: One Barrier Epoch of the Compiled Instruction
-- ===========================================================================

/-- Single-wave soundness of `BvGStmtWP` on an atomic statement: the postcondition holds after
the compiled instruction. -/
theorem bvGStmtWP_atomic_exec {W : Nat} {s : GStmt} {ins : Cdna3Instr} {ws : BvWaveState W}
    {Q : BvWaveState W → Prop} (h : BvGStmtWP s ws Q) (hins : compileAtomicInstr? s = some ins) :
    Q (execBvInstr ins ws) := by
  induction h with
  | waitVm k st hq => obtain rfl := Option.some.inj hins; exact hq
  | waitLgkm k st hq => obtain rfl := Option.some.inj hins; exact hq
  | waitBoth vm lg st hq => obtain rfl := Option.some.inj hins; exact hq
  | waitVs k st hq => obtain rfl := Option.some.inj hins; exact hq
  | barrier st hq => obtain rfl := Option.some.inj hins; exact hq
  | atomic st _ hins' hq => obtain rfl := Option.some.inj (hins'.symm.trans hins); exact hq
  | mono _ hImpl ih => exact hImpl _ (ih hins)
  | _ => exact absurd hins (by simp [compileAtomicInstr?])

/-- Invariant of one barrier epoch in which the waves write pairwise-disjoint owned regions of
global memory and LDS: the waves in `S` have run, the others have not. -/
private structure EpochInv {NW W : Nat} (st : BvWorkgroupState NW W)
    (OwnedHbm : Fin NW → BitVec 64 → Prop) (OwnedLds : Fin NW → Nat → Prop)
    (privOut : Fin NW → BvWavePriv W)
    (hbmOut : Fin NW → BitVec 64 → BitVec 32) (ldsOut : Fin NW → Nat → BitVec 32)
    (S : Fin NW → Prop) (cur : BvWorkgroupState NW W) : Prop where
  kernarg : cur.kernarg = st.kernarg
  pending : ∀ w, ¬ S w → cur.waves w = st.waves w
  done : ∀ w, S w → cur.waves w = privOut w
  hbmOwned : ∀ w a, S w → OwnedHbm w a → cur.hbm a = hbmOut w a
  hbmFrame : ∀ a, (∀ w, S w → ¬ OwnedHbm w a) → cur.hbm a = st.hbm a
  ldsOwned : ∀ w a, S w → OwnedLds w a → cur.lds a = ldsOut w a
  ldsFrame : ∀ a, (∀ w, S w → ¬ OwnedLds w a) → cur.lds a = st.lds a

omit [OpLean.Lang.HwFp] in
private theorem EpochInv.congr {NW W : Nat} {st : BvWorkgroupState NW W}
    {OwnedHbm : Fin NW → BitVec 64 → Prop} {OwnedLds : Fin NW → Nat → Prop}
    {privOut : Fin NW → BvWavePriv W}
    {hbmOut : Fin NW → BitVec 64 → BitVec 32} {ldsOut : Fin NW → Nat → BitVec 32}
    {S S' : Fin NW → Prop} {cur : BvWorkgroupState NW W} (h : ∀ u, S u ↔ S' u)
    (inv : EpochInv st OwnedHbm OwnedLds privOut hbmOut ldsOut S cur) :
    EpochInv st OwnedHbm OwnedLds privOut hbmOut ldsOut S' cur := by
  obtain rfl : S = S' := funext fun u => propext (h u)
  exact inv

omit [OpLean.Lang.HwFp] in
/-- One more wave runs: the epoch invariant is preserved. The hypothesis `hWaves` says what the
step `f` of wave `w` does from any shared memory that agrees with the initial one outside the
regions owned by the other waves. -/
private theorem EpochInv.step {NW W : Nat} {st : BvWorkgroupState NW W}
    {OwnedHbm : Fin NW → BitVec 64 → Prop} {OwnedLds : Fin NW → Nat → Prop}
    {privOut : Fin NW → BvWavePriv W}
    {hbmOut : Fin NW → BitVec 64 → BitVec 32} {ldsOut : Fin NW → Nat → BitVec 32}
    (f : BvWaveState W → BvWaveState W)
    (hDisjH : ∀ w₁ w₂ a, w₁ ≠ w₂ → OwnedHbm w₁ a → ¬ OwnedHbm w₂ a)
    (hDisjL : ∀ w₁ w₂ a, w₁ ≠ w₂ → OwnedLds w₁ a → ¬ OwnedLds w₂ a)
    (hWaves : ∀ (w : Fin NW) (hbmCur : BitVec 64 → BitVec 32) (ldsCur : Nat → BitVec 32),
      (∀ a, (∀ w', w' ≠ w → ¬ OwnedHbm w' a) → hbmCur a = st.hbm a) →
      (∀ a, (∀ w', w' ≠ w → ¬ OwnedLds w' a) → ldsCur a = st.lds a) →
      ∀ ws', ws' = f { waveView st w with hbm := hbmCur, lds := ldsCur } →
        (∀ a, ¬ OwnedHbm w a → ws'.hbm a = hbmCur a) ∧
        (∀ a, ¬ OwnedLds w a → ws'.lds a = ldsCur a) ∧
        privOfWaveState ws' = privOut w ∧
        (∀ a, OwnedHbm w a → ws'.hbm a = hbmOut w a) ∧
        (∀ a, OwnedLds w a → ws'.lds a = ldsOut w a))
    {S : Fin NW → Prop} {cur : BvWorkgroupState NW W} {w : Fin NW}
    (inv : EpochInv st OwnedHbm OwnedLds privOut hbmOut ldsOut S cur) (hw : ¬ S w) :
    EpochInv st OwnedHbm OwnedLds privOut hbmOut ldsOut (fun u => u = w ∨ S u)
      (applyWaveResult cur w (f (waveView cur w))) := by
  have hne : ∀ u, S u → u ≠ w := fun u hu h => hw (h ▸ hu)
  have hView : waveView cur w = { waveView st w with hbm := cur.hbm, lds := cur.lds } := by
    simp [waveView, inv.kernarg, inv.pending w hw]
  obtain ⟨hfH, hfL, hP, hH, hL⟩ := hWaves w cur.hbm cur.lds
    (fun a hno => inv.hbmFrame a (fun u hu => hno u (hne u hu)))
    (fun a hno => inv.ldsFrame a (fun u hu => hno u (hne u hu)))
    (f (waveView cur w)) (by rw [hView])
  refine ⟨inv.kernarg, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro u hu
    rw [applyWaveResult_waves_ne _ _ (fun h => hu (Or.inl h))]
    exact inv.pending u (fun h => hu (Or.inr h))
  · intro u hu
    rcases hu with rfl | hu
    · rw [applyWaveResult_waves_same]; exact hP
    · rw [applyWaveResult_waves_ne _ _ (hne u hu)]; exact inv.done u hu
  · intro u a hu hoa
    rcases hu with rfl | hu
    · exact hH a hoa
    · exact (hfH a (hDisjH u w a (hne u hu) hoa)).trans (inv.hbmOwned u a hu hoa)
  · intro a hno
    exact (hfH a (hno w (Or.inl rfl))).trans (inv.hbmFrame a (fun u hu => hno u (Or.inr hu)))
  · intro u a hu hoa
    rcases hu with rfl | hu
    · exact hL a hoa
    · exact (hfL a (hDisjL u w a (hne u hu) hoa)).trans (inv.ldsOwned u a hu hoa)
  · intro a hno
    exact (hfL a (hno w (Or.inl rfl))).trans (inv.ldsFrame a (fun u hu => hno u (Or.inr hu)))

omit [OpLean.Lang.HwFp] in
/-- Closed form of one barrier epoch of the single-wave step `f` under any valid wave schedule,
when the waves write pairwise-disjoint owned regions of global memory and LDS. -/
private theorem execWgEpoch_owned {NW W : Nat} (f : BvWaveState W → BvWaveState W)
    (st : BvWorkgroupState NW W)
    (OwnedHbm : Fin NW → BitVec 64 → Prop) (OwnedLds : Fin NW → Nat → Prop)
    (privOut : Fin NW → BvWavePriv W)
    (hbmOut : Fin NW → BitVec 64 → BitVec 32) (ldsOut : Fin NW → Nat → BitVec 32)
    (hDisjH : ∀ w₁ w₂ a, w₁ ≠ w₂ → OwnedHbm w₁ a → ¬ OwnedHbm w₂ a)
    (hDisjL : ∀ w₁ w₂ a, w₁ ≠ w₂ → OwnedLds w₁ a → ¬ OwnedLds w₂ a)
    (hWaves : ∀ (w : Fin NW) (hbmCur : BitVec 64 → BitVec 32) (ldsCur : Nat → BitVec 32),
      (∀ a, (∀ w', w' ≠ w → ¬ OwnedHbm w' a) → hbmCur a = st.hbm a) →
      (∀ a, (∀ w', w' ≠ w → ¬ OwnedLds w' a) → ldsCur a = st.lds a) →
      ∀ ws', ws' = f { waveView st w with hbm := hbmCur, lds := ldsCur } →
        (∀ a, ¬ OwnedHbm w a → ws'.hbm a = hbmCur a) ∧
        (∀ a, ¬ OwnedLds w a → ws'.lds a = ldsCur a) ∧
        privOfWaveState ws' = privOut w ∧
        (∀ a, OwnedHbm w a → ws'.hbm a = hbmOut w a) ∧
        (∀ a, OwnedLds w a → ws'.lds a = ldsOut w a))
    {sched : List (Fin NW)} (hsched : ValidWaveSchedule NW sched) :
    (execWgEpoch (fun _ => f) sched st).kernarg = st.kernarg ∧
    (execWgEpoch (fun _ => f) sched st).waves = privOut ∧
    (∀ w a, OwnedHbm w a → (execWgEpoch (fun _ => f) sched st).hbm a = hbmOut w a) ∧
    (∀ a, (∀ w, ¬ OwnedHbm w a) → (execWgEpoch (fun _ => f) sched st).hbm a = st.hbm a) ∧
    (∀ w a, OwnedLds w a → (execWgEpoch (fun _ => f) sched st).lds a = ldsOut w a) ∧
    (∀ a, (∀ w, ¬ OwnedLds w a) → (execWgEpoch (fun _ => f) sched st).lds a = st.lds a) := by
  have aux : ∀ (rem : List (Fin NW)) (S : Fin NW → Prop) (cur : BvWorkgroupState NW W),
      rem.Nodup → (∀ u, u ∈ rem → ¬ S u) →
      EpochInv st OwnedHbm OwnedLds privOut hbmOut ldsOut S cur →
      EpochInv st OwnedHbm OwnedLds privOut hbmOut ldsOut (fun u => u ∈ rem ∨ S u)
        (execWgEpoch (fun _ => f) rem cur) := by
    intro rem
    induction rem with
    | nil =>
        intro S cur _ _ inv
        exact inv.congr (fun u => by simp)
    | cons w rest ih =>
        intro S cur hnd hS inv
        obtain ⟨hw, hnd'⟩ := List.nodup_cons.mp hnd
        have h := ih (fun u => u = w ∨ S u) (applyWaveResult cur w (f (waveView cur w))) hnd'
          (by
            intro u hu hsu
            rcases hsu with rfl | hsu
            · exact hw hu
            · exact hS u (List.mem_cons.mpr (Or.inr hu)) hsu)
          (inv.step f hDisjH hDisjL hWaves (hS w (List.mem_cons.mpr (Or.inl rfl))))
        refine h.congr (fun u => ?_)
        constructor
        · intro hu
          rcases hu with hu | rfl | hu
          · exact Or.inl (List.mem_cons.mpr (Or.inr hu))
          · exact Or.inl (List.mem_cons.mpr (Or.inl rfl))
          · exact Or.inr hu
        · intro hu
          rcases hu with hu | hu
          · rcases List.mem_cons.mp hu with rfl | hu
            · exact Or.inr (Or.inl rfl)
            · exact Or.inl hu
          · exact Or.inr (Or.inr hu)
  have inv := aux sched (fun _ => False) st hsched.1 (fun _ _ h => h)
    ⟨rfl, fun _ _ => rfl, fun _ h => h.elim, fun _ _ h => h.elim, fun _ _ => rfl,
      fun _ _ h => h.elim, fun _ _ => rfl⟩
  have hall : ∀ u : Fin NW, u ∈ sched ∨ False := fun u => Or.inl (hsched.2 u)
  exact ⟨inv.kernarg, funext fun w => inv.done w (hall w),
    fun w a => inv.hbmOwned w a (hall w), fun a h => inv.hbmFrame a (fun w _ => h w),
    fun w a => inv.ldsOwned w a (hall w), fun a h => inv.ldsFrame a (fun w _ => h w)⟩

/-- The `readOnlyAtomic` rule of `BvWgGStmtWP` is sound for one barrier epoch of the compiled
instruction under any valid wave schedule. -/
private theorem execWgEpoch_readOnlyAtomic {NW W : Nat} {s : GStmt} {ins : Cdna3Instr}
    {st : BvWorkgroupState NW W} {P : Fin NW → BvWaveState W → Prop}
    {Q : BvWorkgroupState NW W → Prop}
    (hins : compileAtomicInstr? s = some ins)
    (hWaves : ∀ w : Fin NW,
      BvGStmtWP s (waveView st w) (fun ws => P w ws ∧ ws.hbm = st.hbm ∧ ws.lds = st.lds))
    (hPost : ∀ stepOut : Fin NW → BvWaveState W,
      (∀ w, P w (stepOut w)) → (∀ w, (stepOut w).hbm = st.hbm) → (∀ w, (stepOut w).lds = st.lds) →
      Q { st with waves := fun w => privOfWaveState (stepOut w) })
    {sched : List (Fin NW)} (hsched : ValidWaveSchedule NW sched) :
    Q (execWgEpoch (fun _ => execBvInstr ins) sched st) := by
  have hs := fun w => bvGStmtWP_atomic_exec (hWaves w) hins
  obtain ⟨hk, hw, _, hH, _, hL⟩ := execWgEpoch_owned (execBvInstr ins) st
    (fun _ _ => False) (fun _ _ => False)
    (fun w => privOfWaveState (execBvInstr ins (waveView st w)))
    (fun _ _ => 0#32) (fun _ _ => 0#32)
    (fun _ _ _ _ h => h.elim) (fun _ _ _ _ h => h.elim)
    (by
      intro w hbmCur ldsCur hH hL ws' hws
      obtain rfl : hbmCur = st.hbm := funext fun a => hH a (fun _ _ h => h)
      obtain rfl : ldsCur = st.lds := funext fun a => hL a (fun _ _ h => h)
      subst hws
      exact ⟨fun a _ => congrFun (hs w).2.1 a, fun a _ => congrFun (hs w).2.2 a, rfl,
        fun _ h => h.elim, fun _ h => h.elim⟩)
    hsched
  have heq : execWgEpoch (fun _ => execBvInstr ins) sched st =
      { st with waves := fun w => privOfWaveState (execBvInstr ins (waveView st w)) } :=
    BvWorkgroupState.ext_fields (funext fun a => hH a (fun _ h => h))
      (funext fun a => hL a (fun _ h => h)) hk hw
  rw [heq]
  exact hPost _ (fun w => (hs w).1) (fun w => (hs w).2.1) (fun w => (hs w).2.2)

/-- The `ldsWriteAtomic` rule of `BvWgGStmtWP` is sound for one barrier epoch of the compiled
instruction under any valid wave schedule. -/
private theorem execWgEpoch_ldsWriteAtomic {NW W : Nat} {s : GStmt} {ins : Cdna3Instr}
    {st : BvWorkgroupState NW W} {OwnedLds : Fin NW → Nat → Prop}
    {privOut : Fin NW → BvWavePriv W} {ldsOut : Fin NW → Nat → BitVec 32}
    {Q : BvWorkgroupState NW W → Prop}
    (hins : compileAtomicInstr? s = some ins)
    (hDisj : ∀ w₁ w₂ a, w₁ ≠ w₂ → OwnedLds w₁ a → ¬ OwnedLds w₂ a)
    (hWaves : ∀ (w : Fin NW) (ldsCur : Nat → BitVec 32),
      (∀ a, (∀ w', w' ≠ w → ¬ OwnedLds w' a) → ldsCur a = st.lds a) →
      BvGStmtWP s { waveView st w with lds := ldsCur } (fun ws' =>
        ws'.hbm = st.hbm ∧
        (∀ a, ¬ OwnedLds w a → ws'.lds a = ldsCur a) ∧
        privOfWaveState ws' = privOut w ∧
        (∀ a, OwnedLds w a → ws'.lds a = ldsOut w a)))
    (hPost : ∀ outLds : Nat → BitVec 32,
      (∀ w a, OwnedLds w a → outLds a = ldsOut w a) →
      (∀ a, (∀ w : Fin NW, ¬ OwnedLds w a) → outLds a = st.lds a) →
      Q { hbm := st.hbm, lds := outLds, kernarg := st.kernarg, waves := privOut })
    {sched : List (Fin NW)} (hsched : ValidWaveSchedule NW sched) :
    Q (execWgEpoch (fun _ => execBvInstr ins) sched st) := by
  obtain ⟨hk, hw, _, hH, hLin, hLout⟩ := execWgEpoch_owned (execBvInstr ins) st
    (fun _ _ => False) OwnedLds privOut (fun _ _ => 0#32) ldsOut
    (fun _ _ _ _ h => h.elim) hDisj
    (by
      intro w hbmCur ldsCur hH hL ws' hws
      obtain rfl : hbmCur = st.hbm := funext fun a => hH a (fun _ _ h => h)
      subst hws
      obtain ⟨h1, h2, h3, h4⟩ := bvGStmtWP_atomic_exec (hWaves w ldsCur hL) hins
      exact ⟨fun a _ => congrFun h1 a, h2, h3, fun _ h => h.elim, h4⟩)
    hsched
  have heq : execWgEpoch (fun _ => execBvInstr ins) sched st =
      { hbm := st.hbm, lds := (execWgEpoch (fun _ => execBvInstr ins) sched st).lds,
        kernarg := st.kernarg, waves := privOut } :=
    BvWorkgroupState.ext_fields (funext fun a => hH a (fun _ h => h)) rfl hk hw
  rw [heq]
  exact hPost _ hLin hLout

/-- The `hbmWriteAtomic` rule of `BvWgGStmtWP` is sound for one barrier epoch of the compiled
instruction under any valid wave schedule. -/
private theorem execWgEpoch_hbmWriteAtomic {NW W : Nat} {s : GStmt} {ins : Cdna3Instr}
    {st : BvWorkgroupState NW W} {OwnedHbm : Fin NW → BitVec 64 → Prop}
    {privOut : Fin NW → BvWavePriv W} {hbmOut : Fin NW → BitVec 64 → BitVec 32}
    {Q : BvWorkgroupState NW W → Prop}
    (hins : compileAtomicInstr? s = some ins)
    (hDisj : ∀ w₁ w₂ a, w₁ ≠ w₂ → OwnedHbm w₁ a → ¬ OwnedHbm w₂ a)
    (hWaves : ∀ (w : Fin NW) (hbmCur : BitVec 64 → BitVec 32),
      (∀ a, (∀ w', w' ≠ w → ¬ OwnedHbm w' a) → hbmCur a = st.hbm a) →
      BvGStmtWP s { waveView st w with hbm := hbmCur } (fun ws' =>
        ws'.lds = st.lds ∧
        (∀ a, ¬ OwnedHbm w a → ws'.hbm a = hbmCur a) ∧
        privOfWaveState ws' = privOut w ∧
        (∀ a, OwnedHbm w a → ws'.hbm a = hbmOut w a)))
    (hPost : ∀ outHbm : BitVec 64 → BitVec 32,
      (∀ w a, OwnedHbm w a → outHbm a = hbmOut w a) →
      (∀ a, (∀ w : Fin NW, ¬ OwnedHbm w a) → outHbm a = st.hbm a) →
      Q { hbm := outHbm, lds := st.lds, kernarg := st.kernarg, waves := privOut })
    {sched : List (Fin NW)} (hsched : ValidWaveSchedule NW sched) :
    Q (execWgEpoch (fun _ => execBvInstr ins) sched st) := by
  obtain ⟨hk, hw, hHin, hHout, _, hL⟩ := execWgEpoch_owned (execBvInstr ins) st
    OwnedHbm (fun _ _ => False) privOut hbmOut (fun _ _ => 0#32)
    hDisj (fun _ _ _ _ h => h.elim)
    (by
      intro w hbmCur ldsCur hH hL ws' hws
      obtain rfl : ldsCur = st.lds := funext fun a => hL a (fun _ _ h => h)
      subst hws
      obtain ⟨h1, h2, h3, h4⟩ := bvGStmtWP_atomic_exec (hWaves w hbmCur hH) hins
      exact ⟨h2, fun a _ => congrFun h1 a, h3, h4, fun _ h => h.elim⟩)
    hsched
  have heq : execWgEpoch (fun _ => execBvInstr ins) sched st =
      { hbm := (execWgEpoch (fun _ => execBvInstr ins) sched st).hbm, lds := st.lds,
        kernarg := st.kernarg, waves := privOut } :=
    BvWorkgroupState.ext_fields rfl (funext fun a => hL a (fun _ h => h)) hk hw
  rw [heq]
  exact hPost _ hHin hHout

omit [OpLean.Lang.HwFp] in
private theorem execWgEpoch_finRange_id {NW W : Nat} (f : BvWaveState W → BvWaveState W)
    (hf : ∀ ws, f ws = ws) (st : BvWorkgroupState NW W) :
    execWgEpoch (fun _ => f) (List.finRange NW) st = st := by
  obtain rfl : f = id := funext hf
  exact wgEpoch_readOnly_confluent (fun _ => id) (fun _ _ => rfl) (fun _ _ => rfl)
    (validWaveSchedule_finRange NW) st

/-- Every atomic statement has a trace, and its lock-step run is one barrier epoch of the compiled
instruction along the wave order `0, …, NW - 1`. For waits and `barrier` the compiled instruction
is a no-op and the trace is `[]`, respectively `[.barrier]`. -/
theorem GTrace.exists_of_atomic {NW W : Nat} {s : GStmt} {op : SbOp} {ins : Cdna3Instr}
    (hop : s.atomicSbOp? = some op) (hins : compileAtomicInstr? s = some ins)
    (st : BvWorkgroupState NW W) :
    ∃ tr : MProg W, GTrace s st tr ∧
      MProg.lockRun tr st = execWgEpoch (fun _ => execBvInstr ins) (List.finRange NW) st := by
  cases s with
  | waitVm k =>
      obtain rfl := Option.some.inj hins
      exact ⟨[], .waitVm, (execWgEpoch_finRange_id _ (fun _ => rfl) st).symm⟩
  | waitLgkm k =>
      obtain rfl := Option.some.inj hins
      exact ⟨[], .waitLgkm, (execWgEpoch_finRange_id _ (fun _ => rfl) st).symm⟩
  | waitBoth vm lgkm =>
      obtain rfl := Option.some.inj hins
      exact ⟨[], .waitBoth, (execWgEpoch_finRange_id _ (fun _ => rfl) st).symm⟩
  | waitVs k =>
      obtain rfl := Option.some.inj hins
      exact ⟨[], .waitVs, (execWgEpoch_finRange_id _ (fun _ => rfl) st).symm⟩
  | barrier =>
      obtain rfl := Option.some.inj hins
      exact ⟨[MItem.barrier], .barrier, (execWgEpoch_finRange_id _ (fun _ => rfl) st).symm⟩
  | skip | comment _ | seq _ _ | ifScalar _ _ _ _ | predSplit _ _ _ _ | forRange _ _ _ _ _
  | pingPong _ _ _ _ _ _ _ _ | ctaGrid _ _ _ _ | call _ _ =>
      exact absurd hins (by simp [compileAtomicInstr?])
  | _ =>
      exact ⟨_, .atomic rfl (by intro h; cases h) hop hins, MProg.lockRun_op _ st⟩

-- ===========================================================================
-- 5. Soundness of the Trace for the Weakest-Precondition Judgment
-- ===========================================================================

/-- **Trace soundness**: a `BvWgGStmtWP` derivation for `s` from `st` determines an instruction
trace of `s` from `st` whose lock-step run satisfies the postcondition. -/
theorem bvWgGStmtWP_gtrace {NW W : Nat} {s : GStmt} {st : BvWorkgroupState NW W}
    {Q : BvWorkgroupState NW W → Prop} (h : BvWgGStmtWP s st Q) :
    ∃ tr : MProg W, GTrace s st tr ∧ Q (MProg.lockRun tr st) := by
  induction h with
  | skip st hq => exact ⟨[], .skip, hq⟩
  | comment tag st hq => exact ⟨[], .comment, hq⟩
  | waitVm k st hq => exact ⟨[], .waitVm, hq⟩
  | waitLgkm k st hq => exact ⟨[], .waitLgkm, hq⟩
  | waitBoth vm lg st hq => exact ⟨[], .waitBoth, hq⟩
  | waitVs k st hq => exact ⟨[], .waitVs, hq⟩
  | barrier st hq => exact ⟨[MItem.barrier], .barrier, hq⟩
  | readOnlyAtomic st P hop hins hWaves hPost =>
      obtain ⟨tr, htr, hrun⟩ := GTrace.exists_of_atomic hop hins st
      refine ⟨tr, htr, ?_⟩
      rw [hrun]
      exact execWgEpoch_readOnlyAtomic hins hWaves hPost (validWaveSchedule_finRange NW)
  | ldsWriteAtomic st OwnedLds privOut ldsOut hop hins hDisj hWaves hPost =>
      obtain ⟨tr, htr, hrun⟩ := GTrace.exists_of_atomic hop hins st
      refine ⟨tr, htr, ?_⟩
      rw [hrun]
      exact execWgEpoch_ldsWriteAtomic hins hDisj hWaves hPost (validWaveSchedule_finRange NW)
  | hbmWriteAtomic st OwnedHbm privOut hbmOut hop hins hDisj hWaves hPost =>
      obtain ⟨tr, htr, hrun⟩ := GTrace.exists_of_atomic hop hins st
      refine ⟨tr, htr, ?_⟩
      rw [hrun]
      exact execWgEpoch_hbmWriteAtomic hins hDisj hWaves hPost (validWaveSchedule_finRange NW)
  | mono _ hImpl ih =>
      obtain ⟨tr, htr, hp⟩ := ih
      exact ⟨tr, htr, hImpl _ hp⟩
  | seq P Q _ _ ih₁ ih₂ =>
      obtain ⟨tr₁, h₁, hp⟩ := ih₁
      obtain ⟨tr₂, h₂, hq⟩ := ih₂ _ hp
      exact ⟨tr₁ ++ tr₂, .seq h₁ h₂, by rw [MProg.lockRun_append]; exact hq⟩
  | ctaGrid _ ih =>
      obtain ⟨tr, htr, hq⟩ := ih
      exact ⟨tr, .ctaGrid htr, hq⟩
  | call _ ih =>
      obtain ⟨tr, htr, hq⟩ := ih
      exact ⟨tr, .call htr, hq⟩
  | ifScalar_true hcond _ ih =>
      obtain ⟨tr, htr, hq⟩ := ih
      exact ⟨_, .ifScalar_true hcond htr, by rw [MProg.lockRun_cons_setScc]; exact hq⟩
  | ifScalar_false hcond _ ih =>
      obtain ⟨tr, htr, hq⟩ := ih
      exact ⟨_, .ifScalar_false hcond htr, by rw [MProg.lockRun_cons_setScc]; exact hq⟩
  | @forRange tag iter lim trips body Inv n st₀ Q hInit hCond _ hDone ih =>
      have loop : ∀ k, k ≤ n → ∀ st, Inv (n - k) st →
          ∃ tr : MProg W, GTrace (.forRange tag iter lim trips body) st tr ∧
            Q (MProg.lockRun tr st) := by
        intro k
        induction k with
        | zero =>
            intro _ st hInv
            obtain ⟨hc, hq⟩ := hDone st hInv
            exact ⟨_, .forRange_exit hc, by rw [MProg.lockRun_setScc]; exact hq⟩
        | succ k ihk =>
            intro hk st hInv
            have hi : n - (k + 1) < n := by omega
            obtain ⟨trB, hB, hInv'⟩ := ih (n - (k + 1)) hi st hInv
            have hEq : n - (k + 1) + 1 = n - k := by omega
            rw [hEq] at hInv'
            obtain ⟨trR, hR, hq⟩ := ihk (by omega) _ hInv'
            refine ⟨_, .forRange_iter (hCond _ hi st hInv) hB hR, ?_⟩
            rw [MProg.lockRun_cons_setScc, MProg.lockRun_append, MProg.lockRun_cons_bumpIter]
            exact hq
      exact loop n (Nat.le_refl n) st₀ (by rw [Nat.sub_self]; exact hInit)
  | @pingPong tag iter lim halfTrips prolog p0 p1 epilog Inv Mid n st₀ Q _ hCond _ _ hDone _
      ihPr ih0 ih1 ihEp =>
      have loop : ∀ k, k ≤ n → ∀ st, Inv (n - k) st →
          ∃ tr : MProg W, GTrace (.pingPong tag iter lim halfTrips .skip p0 p1 epilog) st tr ∧
            Q (MProg.lockRun tr st) := by
        intro k
        induction k with
        | zero =>
            intro _ st hInv
            obtain ⟨trE, hE, hq⟩ := ihEp st hInv
            exact ⟨_, GTrace.pingPongLoop_exit (hDone st hInv) hE,
              by rw [MProg.lockRun_cons_setScc]; exact hq⟩
        | succ k ihk =>
            intro hk st hInv
            have hi : n - (k + 1) < n := by omega
            obtain ⟨tr0, h0, hMid⟩ := ih0 (n - (k + 1)) hi st hInv
            obtain ⟨tr1, h1, hInv'⟩ := ih1 (n - (k + 1)) hi st _ hInv hMid
            have hEq : n - (k + 1) + 1 = n - k := by omega
            rw [hEq] at hInv'
            obtain ⟨trR, hR, hq⟩ := ihk (by omega) _ hInv'
            refine ⟨_, GTrace.pingPongLoop_iter (hCond _ hi st hInv) h0 h1 hR, ?_⟩
            rw [MProg.lockRun_cons_setScc, MProg.lockRun_append, MProg.lockRun_append,
              MProg.lockRun_cons_bumpIter]
            exact hq
      obtain ⟨trP, hP, hInv0⟩ := ihPr
      obtain ⟨trL, hL, hq⟩ := loop n (Nat.le_refl n) _ (by rw [Nat.sub_self]; exact hInv0)
      exact ⟨trP ++ trL, GTrace.pingPong_iff_loop.2 ⟨trP, trL, hP, hL, rfl⟩,
        by rw [MProg.lockRun_append]; exact hq⟩

-- ===========================================================================
-- 6. Determinism
-- ===========================================================================

/-- **Trace determinism**: a statement has at most one trace from a given state. The workgroup
must be non-empty: with no waves, the guards of both branches of a conditional or loop hold. -/
theorem GTrace.det {NW W : Nat} (hNW : 0 < NW) {s : GStmt} {st : BvWorkgroupState NW W}
    {tr₁ tr₂ : MProg W} (h₁ : GTrace s st tr₁) (h₂ : GTrace s st tr₂) : tr₁ = tr₂ := by
  induction h₁ generalizing tr₂ with
  | skip => exact (GTrace.skip_iff.1 h₂).symm
  | comment => exact (GTrace.comment_iff.1 h₂).symm
  | waitVm => exact (GTrace.waitVm_iff.1 h₂).symm
  | waitLgkm => exact (GTrace.waitLgkm_iff.1 h₂).symm
  | waitBoth => exact (GTrace.waitBoth_iff.1 h₂).symm
  | waitVs => exact (GTrace.waitVs_iff.1 h₂).symm
  | barrier => exact (GTrace.barrier_iff.1 h₂).symm
  | atomic hw hb hop hins => exact ((GTrace.atomic_iff hw hb hop hins).1 h₂).symm
  | seq _ _ ih₁ ih₂ =>
      obtain ⟨tr₁', tr₂', ha, hb, rfl⟩ := GTrace.seq_iff.1 h₂
      obtain rfl := ih₁ ha
      rw [ih₂ hb]
  | ctaGrid _ ih => exact ih (GTrace.ctaGrid_iff.1 h₂)
  | call _ ih => exact ih (GTrace.call_iff.1 h₂)
  | ifScalar_true hc _ ih =>
      rcases GTrace.ifScalar_iff.1 h₂ with ⟨_, tr', h', rfl⟩ | ⟨hc', _⟩
      · rw [ih h']
      · exact absurd (hc' ⟨0, hNW⟩) (hc ⟨0, hNW⟩)
  | ifScalar_false hc _ ih =>
      rcases GTrace.ifScalar_iff.1 h₂ with ⟨hc', _⟩ | ⟨_, tr', h', rfl⟩
      · exact absurd (hc ⟨0, hNW⟩) (hc' ⟨0, hNW⟩)
      · rw [ih h']
  | forRange_exit hc =>
      rcases GTrace.forRange_iff.1 h₂ with ⟨_, rfl⟩ | ⟨hc', _⟩
      · rfl
      · exact absurd (hc' ⟨0, hNW⟩) (hc ⟨0, hNW⟩)
  | forRange_iter hc _ _ ihB ihR =>
      rcases GTrace.forRange_iff.1 h₂ with ⟨hc', _⟩ | ⟨_, trB', trR', hB', hR', rfl⟩
      · exact absurd (hc ⟨0, hNW⟩) (hc' ⟨0, hNW⟩)
      · obtain rfl := ihB hB'
        rw [ihR hR']
  | pingPong_exit _ hc _ ihP ihE =>
      rcases GTrace.pingPong_iff.1 h₂ with
        ⟨trP', trE', hP', _, hE', rfl⟩ | ⟨trP', tr0', tr1', trR', hP', hc', _, _, _, rfl⟩
      · obtain rfl := ihP hP'
        rw [ihE hE']
      · obtain rfl := ihP hP'
        exact absurd (hc' ⟨0, hNW⟩) (hc ⟨0, hNW⟩)
  | pingPong_iter _ hc _ _ _ ihP ih0 ih1 ihR =>
      rcases GTrace.pingPong_iff.1 h₂ with
        ⟨trP', trE', hP', hc', _, rfl⟩ | ⟨trP', tr0', tr1', trR', hP', _, h0', h1', hR', rfl⟩
      · obtain rfl := ihP hP'
        exact absurd (hc ⟨0, hNW⟩) (hc' ⟨0, hNW⟩)
      · obtain rfl := ihP hP'
        obtain rfl := ih0 h0'
        obtain rfl := ih1 h1'
        rw [ihR hR']

end OpLean.High
