/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.GTrace
public import OpLean.Lang.AsyncInstr
public import OpLean.Lang.AsyncReduction

/-!
# Straight-Line Facts about Instruction Traces (`OpLean.High.AsyncStraight`)

`GTrace` gives the instruction trace of a structured program, and `AsyncReduction` reduces the
asynchronous execution of a trace to its lock-step run under data-race freedom along that run.
This file provides the tools for discharging the hypotheses of the reduction on concrete programs:

* `GStmt.checkAll P Pit`: a decidable syntactic check that every instruction a program can leave in
  a trace satisfies `P` and every loop counter register satisfies `Pit`; `GTrace.ops_checkAll`
  transfers it to every operation of every trace.
* `GTrace.ops_local`: every operation of a trace satisfies the locality contract `WaveOp.Local`.
* `WaveOp.Pres`, `MProg.lockRun_pres`, `MProg.lockAt_pres`: predicates on a wave's private state
  that every operation preserves hold along the lock-step run; `GTrace.lockAt_vgpr_frame` and
  `GTrace.lockAt_sgpr_frame` are the instances for registers that the program never writes.
* `MProg.lockRun_instrOp_private`: closed form of the lock-step run of an instruction that does
  not touch memory; traces of such instructions leave shared memory unchanged.
* `MProg.lockAt_append_left`, `MProg.lockAt_append_right`, `MProg.epochOf_append_right`, …:
  positions in appended traces.
* `GTrace.insertAutoSync_iff`: wait insertion does not change traces. The proof goes through the
  congruence lemmas `GTrace.seq_congr`, `GTrace.ifScalar_congr`, `GTrace.forRange_congr` and
  `GTrace.pingPong_congr`.
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. A Syntactic Check on Structured Programs
-- ===========================================================================

/-- Every atomic statement of `g` that leaves an instruction in a trace compiles to an instruction
satisfying `P`, and every loop counter register of `g` satisfies `Pit`. -/
def GStmt.checkAll (P : Cdna3Instr → Bool) (Pit : Nat → Bool) : GStmt → Bool
  | .skip | .comment _ | .waitVm _ | .waitLgkm _ | .waitBoth _ _ | .waitVs _ | .barrier => true
  | .seq s₁ s₂ => checkAll P Pit s₁ && checkAll P Pit s₂
  | .ctaGrid _ _ _ body => checkAll P Pit body
  | .call _ body => checkAll P Pit body
  | .ifScalar _ _ t e => checkAll P Pit t && checkAll P Pit e
  | .predSplit _ _ t e => checkAll P Pit t && checkAll P Pit e
  | .forRange _ iter _ _ body => Pit iter && checkAll P Pit body
  | .pingPong _ iter _ _ prolog p0 p1 epilog =>
      Pit iter && (checkAll P Pit prolog && (checkAll P Pit p0 &&
        (checkAll P Pit p1 && checkAll P Pit epilog)))
  | s =>
      match compileAtomicInstr? s with
      | some ins => P ins
      | none => true
termination_by structural s => s

section CheckAll

variable (P P' : Cdna3Instr → Bool) (Pit Pit' : Nat → Bool)

omit [OpLean.Lang.HwFp] in
@[simp] theorem GStmt.checkAll_skip : GStmt.skip.checkAll P Pit = true := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem GStmt.checkAll_comment (tag : String) :
    (GStmt.comment tag).checkAll P Pit = true := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem GStmt.checkAll_waitVm (k : Nat) : (GStmt.waitVm k).checkAll P Pit = true := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem GStmt.checkAll_waitLgkm (k : Nat) :
    (GStmt.waitLgkm k).checkAll P Pit = true := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem GStmt.checkAll_waitBoth (vm lgkm : Nat) :
    (GStmt.waitBoth vm lgkm).checkAll P Pit = true := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem GStmt.checkAll_waitVs (k : Nat) : (GStmt.waitVs k).checkAll P Pit = true := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem GStmt.checkAll_barrier : GStmt.barrier.checkAll P Pit = true := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem GStmt.checkAll_seq (s₁ s₂ : GStmt) :
    (GStmt.seq s₁ s₂).checkAll P Pit = (s₁.checkAll P Pit && s₂.checkAll P Pit) := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem GStmt.checkAll_ctaGrid (tag : String) (nc : GDimExpr) (waves : Nat)
    (body : GStmt) :
    (GStmt.ctaGrid tag nc waves body).checkAll P Pit = body.checkAll P Pit := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem GStmt.checkAll_call (nm : String) (body : GStmt) :
    (GStmt.call nm body).checkAll P Pit = body.checkAll P Pit := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem GStmt.checkAll_ifScalar (tag : String) (cond : Nat) (t e : GStmt) :
    (GStmt.ifScalar tag cond t e).checkAll P Pit = (t.checkAll P Pit && e.checkAll P Pit) := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem GStmt.checkAll_predSplit (tag : String) (cond : Nat) (t e : GStmt) :
    (GStmt.predSplit tag cond t e).checkAll P Pit = (t.checkAll P Pit && e.checkAll P Pit) := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem GStmt.checkAll_forRange (tag : String) (iter lim : Nat) (trips : GDimExpr)
    (body : GStmt) :
    (GStmt.forRange tag iter lim trips body).checkAll P Pit =
      (Pit iter && body.checkAll P Pit) := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem GStmt.checkAll_pingPong (tag : String) (iter lim : Nat) (halfTrips : GDimExpr)
    (prolog p0 p1 epilog : GStmt) :
    (GStmt.pingPong tag iter lim halfTrips prolog p0 p1 epilog).checkAll P Pit =
      (Pit iter && (prolog.checkAll P Pit && (p0.checkAll P Pit &&
        (p1.checkAll P Pit && epilog.checkAll P Pit)))) := rfl

variable {P P' Pit Pit'}

omit [OpLean.Lang.HwFp] in
/-- On an atomic statement that leaves an instruction in a trace, the check is `P` on that
instruction. -/
theorem GStmt.checkAll_atomic {s : GStmt} {ins : Cdna3Instr} (hw : isWaitOnlyStmt s = false)
    (hb : s ≠ .barrier) (hins : compileAtomicInstr? s = some ins) :
    s.checkAll P Pit = P ins := by
  cases s with
  | barrier => exact absurd rfl hb
  | skip | waitVm _ | waitLgkm _ | waitBoth _ _ | waitVs _ => simp [isWaitOnlyStmt] at hw
  | comment _ | seq _ _ | ifScalar _ _ _ _ | predSplit _ _ _ _ | forRange _ _ _ _ _
  | pingPong _ _ _ _ _ _ _ _ | ctaGrid _ _ _ _ | call _ _ =>
      simp [compileAtomicInstr?] at hins
  | letScalar _ op _ _ => cases op <;> (obtain rfl := Option.some.inj hins; rfl)
  | _ => obtain rfl := Option.some.inj hins; rfl

omit [OpLean.Lang.HwFp] in
/-- The check is monotone in both predicates. -/
theorem GStmt.checkAll_mono (hP : ∀ ins, P ins = true → P' ins = true)
    (hPit : ∀ i, Pit i = true → Pit' i = true) (g : GStmt) :
    g.checkAll P Pit = true → g.checkAll P' Pit' = true := by
  induction g with
  | skip | comment _ | waitVm _ | waitLgkm _ | waitBoth _ _ | waitVs _ | barrier => exact id
  | seq a b iha ihb =>
      simp only [GStmt.checkAll_seq, Bool.and_eq_true]
      exact fun h => ⟨iha h.1, ihb h.2⟩
  | ctaGrid _ _ _ body ih => exact ih
  | call _ body ih => exact ih
  | ifScalar _ _ t e iht ihe =>
      simp only [GStmt.checkAll_ifScalar, Bool.and_eq_true]
      exact fun h => ⟨iht h.1, ihe h.2⟩
  | predSplit _ _ t e iht ihe =>
      simp only [GStmt.checkAll_predSplit, Bool.and_eq_true]
      exact fun h => ⟨iht h.1, ihe h.2⟩
  | forRange _ iter _ _ body ih =>
      simp only [GStmt.checkAll_forRange, Bool.and_eq_true]
      exact fun h => ⟨hPit _ h.1, ih h.2⟩
  | pingPong _ iter _ _ p p0 p1 e ihp ih0 ih1 ihe =>
      simp only [GStmt.checkAll_pingPong, Bool.and_eq_true]
      exact fun h => ⟨hPit _ h.1, ihp h.2.1, ih0 h.2.2.1, ih1 h.2.2.2.1, ihe h.2.2.2.2⟩
  | letScalar _ op _ _ => cases op <;> exact hP _
  | _ => exact hP _

omit [OpLean.Lang.HwFp] in
/-- The check for a conjunction is the conjunction of the checks. -/
theorem GStmt.checkAll_and (P P' : Cdna3Instr → Bool) (Pit Pit' : Nat → Bool) (g : GStmt) :
    g.checkAll (fun ins => P ins && P' ins) (fun i => Pit i && Pit' i) =
      (g.checkAll P Pit && g.checkAll P' Pit') := by
  induction g with
  | skip | comment _ | waitVm _ | waitLgkm _ | waitBoth _ _ | waitVs _ | barrier => rfl
  | seq a b iha ihb =>
      simp only [GStmt.checkAll_seq, iha, ihb]
      ac_rfl
  | ctaGrid _ _ _ body ih => exact ih
  | call _ body ih => exact ih
  | ifScalar _ _ t e iht ihe =>
      simp only [GStmt.checkAll_ifScalar, iht, ihe]
      ac_rfl
  | predSplit _ _ t e iht ihe =>
      simp only [GStmt.checkAll_predSplit, iht, ihe]
      ac_rfl
  | forRange _ iter _ _ body ih =>
      simp only [GStmt.checkAll_forRange, ih]
      ac_rfl
  | pingPong _ iter _ _ p p0 p1 e ihp ih0 ih1 ihe =>
      simp only [GStmt.checkAll_pingPong, ihp, ih0, ih1, ihe]
      ac_rfl
  | letScalar _ op _ _ => cases op <;> rfl
  | _ => rfl

omit [OpLean.Lang.HwFp] in
theorem GStmt.checkAll_and_iff (P P' : Cdna3Instr → Bool) (Pit Pit' : Nat → Bool) (g : GStmt) :
    g.checkAll (fun ins => P ins && P' ins) (fun i => Pit i && Pit' i) = true ↔
      g.checkAll P Pit = true ∧ g.checkAll P' Pit' = true := by
  rw [GStmt.checkAll_and, Bool.and_eq_true]

omit [OpLean.Lang.HwFp] in
/-- The trivial check holds for every program. -/
theorem GStmt.checkAll_true (g : GStmt) : g.checkAll (fun _ => true) (fun _ => true) = true := by
  induction g with
  | skip | comment _ | waitVm _ | waitLgkm _ | waitBoth _ _ | waitVs _ | barrier => rfl
  | seq a b iha ihb => simp only [GStmt.checkAll_seq, iha, ihb, Bool.and_self]
  | ctaGrid _ _ _ body ih => exact ih
  | call _ body ih => exact ih
  | ifScalar _ _ t e iht ihe => simp only [GStmt.checkAll_ifScalar, iht, ihe, Bool.and_self]
  | predSplit _ _ t e iht ihe => simp only [GStmt.checkAll_predSplit, iht, ihe, Bool.and_self]
  | forRange _ iter _ _ body ih => simp only [GStmt.checkAll_forRange, ih, Bool.and_self]
  | pingPong _ iter _ _ p p0 p1 e ihp ih0 ih1 ihe =>
      simp only [GStmt.checkAll_pingPong, ihp, ih0, ih1, ihe, Bool.and_self]
  | letScalar _ op _ _ => cases op <;> rfl
  | _ => rfl

end CheckAll

-- ===========================================================================
-- 2. Preservation of Wave-Private Predicates by One Operation
-- ===========================================================================

/-- `o` preserves the predicate `R` on the acting wave's private state, from any view. -/
def WaveOp.Pres {W : Nat} (o : WaveOp W) (R : BvWavePriv W → Prop) : Prop :=
  ∀ v : BvWaveState W, R (privOfWaveState v) → R (privOfWaveState (o.step v))

end OpLean.Lang

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

-- ===========================================================================
-- 3. The Operations of a Trace
-- ===========================================================================


variable [OpLean.Lang.HwFp]

omit [OpLean.Lang.HwFp] in
private theorem mem_cons_op {W : Nat} {o o' : WaveOp W} {tr : MProg W}
    (h : MItem.op o ∈ MItem.op o' :: tr) : o = o' ∨ MItem.op o ∈ tr := by
  rcases List.mem_cons.mp h with h | h
  · exact Or.inl (MItem.op.inj h)
  · exact Or.inr h

/-- Every operation of a trace of `g` is an instruction satisfying `P`, a condition-flag update, or
the increment of a loop counter satisfying `Pit`, provided `g` passes the check for `P`, `Pit`. -/
theorem GTrace.ops_checkAll {NW W : Nat} {P : Cdna3Instr → Bool} {Pit : Nat → Bool} {g : GStmt}
    {st : BvWorkgroupState NW W} {tr : MProg W} (h : GTrace g st tr)
    (hP : g.checkAll P Pit = true) :
    ∀ o : WaveOp W, MItem.op o ∈ tr →
      (∃ ins, o = instrOp ins ∧ P ins = true) ∨
      (∃ b, o = privOp (privSetScc b)) ∨
      (∃ it, o = privOp (privBumpIter it) ∧ Pit it = true) := by
  induction h with
  | skip | comment | waitVm | waitLgkm | waitBoth | waitVs => intro o ho; cases ho
  | barrier => intro o ho; simp at ho
  | atomic hw hb _ hins =>
      intro o ho
      rw [GStmt.checkAll_atomic hw hb hins] at hP
      rcases mem_cons_op ho with rfl | ho
      · exact Or.inl ⟨_, rfl, hP⟩
      · cases ho
  | seq _ _ ih₁ ih₂ =>
      simp only [GStmt.checkAll_seq, Bool.and_eq_true] at hP
      intro o ho
      rcases List.mem_append.mp ho with ho | ho
      · exact ih₁ hP.1 o ho
      · exact ih₂ hP.2 o ho
  | ctaGrid _ ih => exact ih hP
  | call _ ih => exact ih hP
  | ifScalar_true _ _ ih =>
      simp only [GStmt.checkAll_ifScalar, Bool.and_eq_true] at hP
      intro o ho
      rcases mem_cons_op ho with rfl | ho
      · exact Or.inr (Or.inl ⟨true, rfl⟩)
      · exact ih hP.1 o ho
  | ifScalar_false _ _ ih =>
      simp only [GStmt.checkAll_ifScalar, Bool.and_eq_true] at hP
      intro o ho
      rcases mem_cons_op ho with rfl | ho
      · exact Or.inr (Or.inl ⟨false, rfl⟩)
      · exact ih hP.2 o ho
  | forRange_exit _ =>
      intro o ho
      rcases mem_cons_op ho with rfl | ho
      · exact Or.inr (Or.inl ⟨false, rfl⟩)
      · cases ho
  | forRange_iter _ _ _ ihB ihR =>
      have hP' := hP
      simp only [GStmt.checkAll_forRange, Bool.and_eq_true] at hP'
      intro o ho
      rcases mem_cons_op ho with rfl | ho
      · exact Or.inr (Or.inl ⟨true, rfl⟩)
      · rcases List.mem_append.mp ho with ho | ho
        · exact ihB hP'.2 o ho
        · rcases mem_cons_op ho with rfl | ho
          · exact Or.inr (Or.inr ⟨_, rfl, hP'.1⟩)
          · exact ihR hP o ho
  | pingPong_exit _ _ _ ihP ihE =>
      simp only [GStmt.checkAll_pingPong, Bool.and_eq_true] at hP
      intro o ho
      rcases List.mem_append.mp ho with ho | ho
      · exact ihP hP.2.1 o ho
      · rcases mem_cons_op ho with rfl | ho
        · exact Or.inr (Or.inl ⟨false, rfl⟩)
        · exact ihE hP.2.2.2.2 o ho
  | pingPong_iter _ _ _ _ _ ihP ih0 ih1 ihR =>
      simp only [GStmt.checkAll_pingPong, Bool.and_eq_true] at hP
      intro o ho
      rcases List.mem_append.mp ho with ho | ho
      · exact ihP hP.2.1 o ho
      · rcases mem_cons_op ho with rfl | ho
        · exact Or.inr (Or.inl ⟨true, rfl⟩)
        · rcases List.mem_append.mp ho with ho | ho
          · rcases List.mem_append.mp ho with ho | ho
            · exact ih0 hP.2.2.1 o ho
            · exact ih1 hP.2.2.2.1 o ho
          · rcases mem_cons_op ho with rfl | ho
            · exact Or.inr (Or.inr ⟨_, rfl, hP.1⟩)
            · refine ihR ?_ o ho
              simp only [GStmt.checkAll_pingPong, GStmt.checkAll_skip, Bool.and_eq_true]
              exact ⟨hP.1, trivial, hP.2.2⟩

/-- Every operation of a trace is an instruction, a condition-flag update, or a loop-counter
increment. -/
theorem GTrace.ops_cases {NW W : Nat} {g : GStmt} {st : BvWorkgroupState NW W} {tr : MProg W}
    (h : GTrace g st tr) :
    ∀ o : WaveOp W, MItem.op o ∈ tr →
      (∃ ins, o = instrOp ins) ∨ (∃ b, o = privOp (privSetScc b)) ∨
      (∃ it, o = privOp (privBumpIter it)) := by
  intro o ho
  rcases h.ops_checkAll (GStmt.checkAll_true g) o ho with ⟨ins, rfl, _⟩ | ⟨b, rfl⟩ | ⟨it, rfl, _⟩
  · exact Or.inl ⟨ins, rfl⟩
  · exact Or.inr (Or.inl ⟨b, rfl⟩)
  · exact Or.inr (Or.inr ⟨it, rfl⟩)

/-- **Locality of traces**: every operation of a trace satisfies the locality contract. -/
theorem GTrace.ops_local {NW W : Nat} {g : GStmt} {st : BvWorkgroupState NW W} {tr : MProg W}
    (h : GTrace g st tr) : ∀ o : WaveOp W, MItem.op o ∈ tr → o.Local := by
  intro o ho
  rcases h.ops_cases o ho with ⟨ins, rfl⟩ | ⟨b, rfl⟩ | ⟨it, rfl⟩
  · exact instrOp_local ins
  · exact privOp_local _
  · exact privOp_local _

-- ===========================================================================
-- 4. Preservation of Wave-Private Predicates along Lock-Step Runs
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
private theorem applyWaves_lift_pres {NW W : Nat} (o : WaveOp W) (R : BvWavePriv W → Prop)
    (h : o.Pres R) (u : Fin NW) :
    ∀ (ws : List (Fin NW)) (st : BvWorkgroupState NW W), R (st.waves u) →
      R ((applyWaves o.lift ws st).waves u) := by
  intro ws
  induction ws with
  | nil => exact fun _ h0 => h0
  | cons w ws ih =>
      intro st h0
      refine ih (applyWaveResult st w (o.step (waveView st w))) ?_
      by_cases huw : u = w
      · subst huw
        rw [applyWaveResult_waves_same]
        exact h (waveView st u) h0
      · rw [applyWaveResult_waves_ne _ _ huw]
        exact h0

omit [OpLean.Lang.HwFp] in
/-- A predicate on a wave's private state that every operation of the trace preserves holds after
the lock-step run. No data-race freedom is needed: an operation changes only the acting wave's
private state. -/
theorem MProg.lockRun_pres {NW W : Nat} (tr : MProg W) (R : BvWavePriv W → Prop)
    (h : ∀ o : WaveOp W, MItem.op o ∈ tr → o.Pres R) (st : BvWorkgroupState NW W) (u : Fin NW)
    (h0 : R (st.waves u)) : R ((MProg.lockRun tr st).waves u) := by
  induction tr generalizing st with
  | nil => exact h0
  | cons x xs ih =>
      have hxs : ∀ o : WaveOp W, MItem.op o ∈ xs → o.Pres R :=
        fun o ho => h o (List.mem_cons_of_mem _ ho)
      cases x with
      | op o =>
          exact ih hxs _ (applyWaves_lift_pres o R (h o List.mem_cons_self) u _ st h0)
      | barrier => exact ih hxs st h0

omit [OpLean.Lang.HwFp] in
/-- A predicate on a wave's private state that every operation of the trace preserves holds at
every position of the lock-step run. -/
theorem MProg.lockAt_pres {NW W : Nat} (tr : MProg W) (R : BvWavePriv W → Prop)
    (h : ∀ o : WaveOp W, MItem.op o ∈ tr → o.Pres R) (st : BvWorkgroupState NW W) (k : Nat)
    (u : Fin NW) (h0 : R (st.waves u)) : R ((MProg.lockAt tr st k).waves u) :=
  MProg.lockRun_pres (tr.take k) R (fun o ho => h o (List.mem_of_mem_take ho)) st u h0

omit [OpLean.Lang.HwFp] in
/-- A wave-private pseudo-operation preserves every predicate that its function preserves. -/
theorem privOp_pres {W : Nat} (f : BvWavePriv W → BvWavePriv W) (R : BvWavePriv W → Prop)
    (h : ∀ p, R p → R (f p)) : (privOp f).Pres R :=
  fun v hv => h (privOfWaveState v) hv

/-- An instruction preserves the value of a vector register outside its write set. -/
theorem instrOp_pres_vgpr {W : Nat} (ins : Cdna3Instr) (l : Fin W) (r : Nat) (c : BitVec 32)
    (h : instrWritesVgpr ins r = false) :
    (instrOp (W := W) ins).Pres (fun p => p.vgprs l r = c) := by
  intro v hv
  show (execBvInstr ins v).vgprs l r = c
  rw [execBvInstr_vgprs_frame ins v l r h]
  exact hv

/-- An instruction preserves the value of a scalar register outside its write set. -/
theorem instrOp_pres_sgpr {W : Nat} (ins : Cdna3Instr) (s : Nat) (c : BitVec 32)
    (h : instrWritesSgpr ins s = false) : (instrOp (W := W) ins).Pres (fun p => p.sgprs s = c) := by
  intro v hv
  show (execBvInstr ins v).sgprs s = c
  rw [execBvInstr_sgprs_frame ins v s h]
  exact hv

omit [OpLean.Lang.HwFp] in
theorem privOp_setScc_pres_vgpr {W : Nat} (b : Bool) (l : Fin W) (r : Nat) (c : BitVec 32) :
    (privOp (W := W) (privSetScc b)).Pres (fun p => p.vgprs l r = c) :=
  privOp_pres _ _ (fun _ hp => hp)

omit [OpLean.Lang.HwFp] in
theorem privOp_setScc_pres_sgpr {W : Nat} (b : Bool) (s : Nat) (c : BitVec 32) :
    (privOp (W := W) (privSetScc b)).Pres (fun p => p.sgprs s = c) :=
  privOp_pres _ _ (fun _ hp => hp)

omit [OpLean.Lang.HwFp] in
theorem privOp_bumpIter_pres_vgpr {W : Nat} (it : Nat) (l : Fin W) (r : Nat) (c : BitVec 32) :
    (privOp (W := W) (privBumpIter it)).Pres (fun p => p.vgprs l r = c) :=
  privOp_pres _ _ (fun _ hp => hp)

omit [OpLean.Lang.HwFp] in
theorem privOp_bumpIter_pres_sgpr {W : Nat} (it s : Nat) (c : BitVec 32) (h : s ≠ it) :
    (privOp (W := W) (privBumpIter it)).Pres (fun p => p.sgprs s = c) :=
  privOp_pres _ _ (fun p hp => by
    show bvSetIdx p.sgprs it (p.sgprs it + 1#32) s = c
    rw [bvSetIdx_of_ne _ _ h]
    exact hp)

/-- Every operation of a trace preserves a vector register that no instruction of the program
writes. -/
theorem GTrace.ops_pres_vgpr {NW W : Nat} {g : GStmt} {st : BvWorkgroupState NW W}
    {tr : MProg W} (h : GTrace g st tr) (r : Nat)
    (hP : g.checkAll (fun ins => !instrWritesVgpr ins r) (fun _ => true) = true)
    (l : Fin W) (c : BitVec 32) :
    ∀ o : WaveOp W, MItem.op o ∈ tr → o.Pres (fun p => p.vgprs l r = c) := by
  intro o ho
  rcases h.ops_checkAll hP o ho with ⟨ins, rfl, hins⟩ | ⟨b, rfl⟩ | ⟨it, rfl, _⟩
  · exact instrOp_pres_vgpr ins l r c (by simpa using hins)
  · exact privOp_setScc_pres_vgpr b l r c
  · exact privOp_bumpIter_pres_vgpr it l r c

/-- Every operation of a trace preserves a scalar register that no instruction of the program
writes and that is not a loop counter. -/
theorem GTrace.ops_pres_sgpr {NW W : Nat} {g : GStmt} {st : BvWorkgroupState NW W}
    {tr : MProg W} (h : GTrace g st tr) (s : Nat)
    (hP : g.checkAll (fun ins => !instrWritesSgpr ins s) (fun it => it != s) = true)
    (c : BitVec 32) :
    ∀ o : WaveOp W, MItem.op o ∈ tr → o.Pres (fun p => p.sgprs s = c) := by
  intro o ho
  rcases h.ops_checkAll hP o ho with ⟨ins, rfl, hins⟩ | ⟨b, rfl⟩ | ⟨it, rfl, hit⟩
  · exact instrOp_pres_sgpr ins s c (by simpa using hins)
  · exact privOp_setScc_pres_sgpr b s c
  · exact privOp_bumpIter_pres_sgpr it s c (fun hs => by simp [hs] at hit)

/-- **Vector-register frame.** A vector register that no instruction of the program writes keeps
its initial value at every position of the lock-step run of a trace. -/
theorem GTrace.lockAt_vgpr_frame {NW W : Nat} {g : GStmt} {st : BvWorkgroupState NW W}
    {tr : MProg W} (h : GTrace g st tr) (r : Nat)
    (hP : g.checkAll (fun ins => !instrWritesVgpr ins r) (fun _ => true) = true)
    (k : Nat) (u : Fin NW) (l : Fin W) :
    ((MProg.lockAt tr st k).waves u).vgprs l r = (st.waves u).vgprs l r :=
  MProg.lockAt_pres tr (fun p => p.vgprs l r = (st.waves u).vgprs l r)
    (h.ops_pres_vgpr r hP l _) st k u rfl

/-- **Scalar-register frame.** A scalar register that no instruction of the program writes and
that is not a loop counter keeps its initial value at every position of the lock-step run of a
trace. -/
theorem GTrace.lockAt_sgpr_frame {NW W : Nat} {g : GStmt} {st : BvWorkgroupState NW W}
    {tr : MProg W} (h : GTrace g st tr) (s : Nat)
    (hP : g.checkAll (fun ins => !instrWritesSgpr ins s) (fun it => it != s) = true)
    (k : Nat) (u : Fin NW) :
    ((MProg.lockAt tr st k).waves u).sgprs s = (st.waves u).sgprs s :=
  MProg.lockAt_pres tr (fun p => p.sgprs s = (st.waves u).sgprs s)
    (h.ops_pres_sgpr s hP _) st k u rfl

theorem GTrace.lockRun_vgpr_frame {NW W : Nat} {g : GStmt} {st : BvWorkgroupState NW W}
    {tr : MProg W} (h : GTrace g st tr) (r : Nat)
    (hP : g.checkAll (fun ins => !instrWritesVgpr ins r) (fun _ => true) = true)
    (u : Fin NW) (l : Fin W) :
    ((MProg.lockRun tr st).waves u).vgprs l r = (st.waves u).vgprs l r :=
  MProg.lockRun_pres tr (fun p => p.vgprs l r = (st.waves u).vgprs l r)
    (h.ops_pres_vgpr r hP l _) st u rfl

theorem GTrace.lockRun_sgpr_frame {NW W : Nat} {g : GStmt} {st : BvWorkgroupState NW W}
    {tr : MProg W} (h : GTrace g st tr) (s : Nat)
    (hP : g.checkAll (fun ins => !instrWritesSgpr ins s) (fun it => it != s) = true)
    (u : Fin NW) :
    ((MProg.lockRun tr st).waves u).sgprs s = (st.waves u).sgprs s :=
  MProg.lockRun_pres tr (fun p => p.sgprs s = (st.waves u).sgprs s)
    (h.ops_pres_sgpr s hP _) st u rfl

-- ===========================================================================
-- 5. Operations with Empty Footprint
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
/-- Lock-step closed form of a local operation with empty footprint: every wave computes its new
private state from its own view of the state before the step, and shared memory is unchanged. -/
theorem MProg.lockRun_op_of_fp_empty {NW W : Nat} (o : WaveOp W) (hLoc : o.Local)
    (hfp : ∀ p, o.fp p = MemFp.empty) (st : BvWorkgroupState NW W) :
    MProg.lockRun [MItem.op o] st =
      { st with waves := fun w => privOfWaveState (o.step (waveView st w)) } := by
  obtain ⟨hk, hw, _, hL, _, hH⟩ := o.applyWaves_lift_finRange hLoc st (fun u₁ u₂ _ =>
    ⟨fun a ha => by rw [hfp] at ha; exact False.elim ha,
      fun a ha => by rw [hfp] at ha; exact False.elim ha⟩)
  exact BvWorkgroupState.ext_fields
    (funext fun a => hH a (fun w hw' => by rw [hfp] at hw'; exact hw'))
    (funext fun a => hL a (fun w hw' => by rw [hfp] at hw'; exact hw')) hk (funext hw)

/-- **Lock-step closed form of a memory-free instruction.** -/
theorem MProg.lockRun_instrOp_private {NW W : Nat} (ins : Cdna3Instr)
    (h : instrTouchesMem ins = false) (st : BvWorkgroupState NW W) :
    MProg.lockRun [MItem.op (instrOp ins)] st =
      { st with waves := fun w => privOfWaveState (execBvInstr ins (waveView st w)) } :=
  MProg.lockRun_op_of_fp_empty (instrOp ins) (instrOp_local ins)
    (fun p => instrFp_of_not_touchesMem ins p h) st

omit [OpLean.Lang.HwFp] in
/-- The lock-step run of a trace of local operations with empty footprints leaves shared memory
unchanged. -/
theorem MProg.lockRun_mem_of_fp_empty {NW W : Nat} (tr : MProg W)
    (hLoc : ∀ o : WaveOp W, MItem.op o ∈ tr → o.Local)
    (hfp : ∀ o : WaveOp W, MItem.op o ∈ tr → ∀ p, o.fp p = MemFp.empty)
    (st : BvWorkgroupState NW W) :
    (MProg.lockRun tr st).hbm = st.hbm ∧ (MProg.lockRun tr st).lds = st.lds := by
  induction tr generalizing st with
  | nil => exact ⟨rfl, rfl⟩
  | cons x xs ih =>
      have ih' := ih (fun o ho => hLoc o (List.mem_cons_of_mem _ ho))
        (fun o ho => hfp o (List.mem_cons_of_mem _ ho))
      cases x with
      | op o =>
          rw [MProg.lockRun_cons, MProg.lockRun_op_of_fp_empty o (hLoc o List.mem_cons_self)
            (hfp o List.mem_cons_self)]
          exact ih' _
      | barrier => exact ih' st

/-- Every operation of a trace of a program without memory instructions has empty footprint. -/
theorem GTrace.ops_fp_empty {NW W : Nat} {g : GStmt} {st : BvWorkgroupState NW W}
    {tr : MProg W} (h : GTrace g st tr)
    (hP : g.checkAll (fun ins => !instrTouchesMem ins) (fun _ => true) = true) :
    ∀ o : WaveOp W, MItem.op o ∈ tr → ∀ p, o.fp p = MemFp.empty := by
  intro o ho p
  rcases h.ops_checkAll hP o ho with ⟨ins, rfl, hins⟩ | ⟨b, rfl⟩ | ⟨it, rfl, _⟩
  · exact instrFp_of_not_touchesMem ins p (by simpa using hins)
  · rfl
  · rfl

theorem GTrace.lockRun_hbm_of_noMem {NW W : Nat} {g : GStmt} {st : BvWorkgroupState NW W}
    {tr : MProg W} (h : GTrace g st tr)
    (hP : g.checkAll (fun ins => !instrTouchesMem ins) (fun _ => true) = true) :
    (MProg.lockRun tr st).hbm = st.hbm :=
  (MProg.lockRun_mem_of_fp_empty tr h.ops_local (h.ops_fp_empty hP) st).1

theorem GTrace.lockRun_lds_of_noMem {NW W : Nat} {g : GStmt} {st : BvWorkgroupState NW W}
    {tr : MProg W} (h : GTrace g st tr)
    (hP : g.checkAll (fun ins => !instrTouchesMem ins) (fun _ => true) = true) :
    (MProg.lockRun tr st).lds = st.lds :=
  (MProg.lockRun_mem_of_fp_empty tr h.ops_local (h.ops_fp_empty hP) st).2

theorem GTrace.lockAt_hbm_of_noMem {NW W : Nat} {g : GStmt} {st : BvWorkgroupState NW W}
    {tr : MProg W} (h : GTrace g st tr)
    (hP : g.checkAll (fun ins => !instrTouchesMem ins) (fun _ => true) = true) (k : Nat) :
    (MProg.lockAt tr st k).hbm = st.hbm :=
  (MProg.lockRun_mem_of_fp_empty (tr.take k) (fun o ho => h.ops_local o (List.mem_of_mem_take ho))
    (fun o ho => h.ops_fp_empty hP o (List.mem_of_mem_take ho)) st).1

theorem GTrace.lockAt_lds_of_noMem {NW W : Nat} {g : GStmt} {st : BvWorkgroupState NW W}
    {tr : MProg W} (h : GTrace g st tr)
    (hP : g.checkAll (fun ins => !instrTouchesMem ins) (fun _ => true) = true) (k : Nat) :
    (MProg.lockAt tr st k).lds = st.lds :=
  (MProg.lockRun_mem_of_fp_empty (tr.take k) (fun o ho => h.ops_local o (List.mem_of_mem_take ho))
    (fun o ho => h.ops_fp_empty hP o (List.mem_of_mem_take ho)) st).2

-- ===========================================================================
-- 6. Positions in Appended Traces
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
theorem MProg.lockAt_append_left {NW W : Nat} (tr₁ tr₂ : MProg W) (st : BvWorkgroupState NW W)
    {k : Nat} (hk : k ≤ tr₁.length) :
    MProg.lockAt (tr₁ ++ tr₂) st k = MProg.lockAt tr₁ st k := by
  unfold MProg.lockAt
  rw [List.take_append_of_le_length hk]

omit [OpLean.Lang.HwFp] in
theorem MProg.lockAt_append_right {NW W : Nat} (tr₁ tr₂ : MProg W) (st : BvWorkgroupState NW W)
    (k : Nat) :
    MProg.lockAt (tr₁ ++ tr₂) st (tr₁.length + k) =
      MProg.lockAt tr₂ (MProg.lockRun tr₁ st) k := by
  unfold MProg.lockAt
  rw [List.take_length_add_append, MProg.lockRun_append]

omit [OpLean.Lang.HwFp] in
theorem MProg.lockAt_cons_succ {NW W : Nat} (x : MItem W) (tr : MProg W)
    (st : BvWorkgroupState NW W) (k : Nat) :
    MProg.lockAt (x :: tr) st (k + 1) = MProg.lockAt tr (MProg.lockRun [x] st) k := by
  unfold MProg.lockAt
  rw [List.take_succ_cons, MProg.lockRun_cons]

omit [OpLean.Lang.HwFp] in
/-- At the end of a trace, the segment index is the number of barriers of the trace. -/
theorem MProg.epochOf_length {W : Nat} (tr : MProg W) :
    MProg.epochOf tr tr.length = (tr.filter MItem.isBarrier).length := by
  unfold MProg.epochOf
  rw [List.take_length]

omit [OpLean.Lang.HwFp] in
theorem MProg.epochOf_append_left {W : Nat} (tr₁ tr₂ : MProg W) {k : Nat}
    (hk : k ≤ tr₁.length) : MProg.epochOf (tr₁ ++ tr₂) k = MProg.epochOf tr₁ k := by
  unfold MProg.epochOf
  rw [List.take_append_of_le_length hk]

omit [OpLean.Lang.HwFp] in
/-- Past a prefix, the segment index is the number of barriers of the prefix plus the segment
index in the rest. -/
theorem MProg.epochOf_append_right {W : Nat} (tr₁ tr₂ : MProg W) (k : Nat) :
    MProg.epochOf (tr₁ ++ tr₂) (tr₁.length + k) =
      MProg.epochOf tr₁ tr₁.length + MProg.epochOf tr₂ k := by
  rw [MProg.epochOf_length]
  unfold MProg.epochOf
  rw [List.take_length_add_append, List.filter_append, List.length_append]

omit [OpLean.Lang.HwFp] in
theorem MProg.epochOf_cons_succ {W : Nat} (x : MItem W) (tr : MProg W) (k : Nat) :
    MProg.epochOf (x :: tr) (k + 1) = (if x.isBarrier then 1 else 0) + MProg.epochOf tr k := by
  unfold MProg.epochOf
  rw [List.take_succ_cons, List.filter_cons]
  split
  · rw [List.length_cons, Nat.add_comm]
  · rw [Nat.zero_add]

omit [OpLean.Lang.HwFp] in
/-- An operation at the head does not change segment indices. -/
theorem MProg.epochOf_cons_op_succ {W : Nat} (o : WaveOp W) (tr : MProg W) (k : Nat) :
    MProg.epochOf (MItem.op o :: tr) (k + 1) = MProg.epochOf tr k := by
  rw [MProg.epochOf_cons_succ]
  exact Nat.zero_add _

omit [OpLean.Lang.HwFp] in
/-- A barrier at the head adds one to every later segment index. -/
theorem MProg.epochOf_cons_barrier_succ {W : Nat} (tr : MProg W) (k : Nat) :
    MProg.epochOf (MItem.barrier :: tr) (k + 1) = MProg.epochOf tr k + 1 := by
  rw [MProg.epochOf_cons_succ]
  exact Nat.add_comm _ _

-- ===========================================================================
-- 7. Wait Insertion Does Not Change Traces
-- ===========================================================================

/-- `wrapSeq a b` has the traces of `seq a b`. -/
theorem GTrace.wrapSeq_iff {NW W : Nat} {a b : GStmt} {st : BvWorkgroupState NW W}
    {tr : MProg W} : GTrace (wrapSeq a b) st tr ↔ GTrace (.seq a b) st tr := by
  have hL : ∀ x : GStmt, GTrace x st tr ↔ GTrace (.seq .skip x) st tr := fun x =>
    ⟨fun h => GTrace.seq (tr₁ := []) GTrace.skip h, fun h => by
      obtain ⟨tr₁, tr₂, h₁, h₂, rfl⟩ := GTrace.seq_iff.1 h
      obtain rfl := GTrace.skip_iff.1 h₁
      exact h₂⟩
  have hR : ∀ x : GStmt, GTrace x st tr ↔ GTrace (.seq x .skip) st tr := fun x =>
    ⟨fun h => by
      have h' := GTrace.seq h (GTrace.skip (st := MProg.lockRun tr st))
      rwa [List.append_nil] at h', fun h => by
      obtain ⟨tr₁, tr₂, h₁, h₂, rfl⟩ := GTrace.seq_iff.1 h
      obtain rfl := GTrace.skip_iff.1 h₂
      rw [List.append_nil]
      exact h₁⟩
  cases a with
  | skip => exact hL b
  | _ =>
      cases b with
      | skip => exact hR _
      | _ => exact Iff.rfl

/-- A wait-only statement in front, joined by `wrapSeq`, does not change traces. -/
theorem GTrace.wrapSeq_wait_left_iff {NW W : Nat} {w s : GStmt} (hw : isWaitOnlyStmt w = true)
    {st : BvWorkgroupState NW W} {tr : MProg W} :
    GTrace (wrapSeq w s) st tr ↔ GTrace s st tr := by
  refine GTrace.wrapSeq_iff.trans ⟨fun h => ?_, fun h => ?_⟩
  · obtain ⟨tr₁, tr₂, h₁, h₂, rfl⟩ := GTrace.seq_iff.1 h
    obtain rfl := GTrace.waitOnly hw h₁
    exact h₂
  · exact GTrace.seq (tr₁ := []) ((GTrace.waitOnly_iff hw).2 rfl) h

/-- A wait-only statement behind, joined by `wrapSeq`, does not change traces. -/
theorem GTrace.wrapSeq_wait_right_iff {NW W : Nat} {s w : GStmt} (hw : isWaitOnlyStmt w = true)
    {st : BvWorkgroupState NW W} {tr : MProg W} :
    GTrace (wrapSeq s w) st tr ↔ GTrace s st tr := by
  refine GTrace.wrapSeq_iff.trans ⟨fun h => ?_, fun h => ?_⟩
  · obtain ⟨tr₁, tr₂, h₁, h₂, rfl⟩ := GTrace.seq_iff.1 h
    obtain rfl := GTrace.waitOnly hw h₂
    rw [List.append_nil]
    exact h₁
  · have h' := GTrace.seq h ((GTrace.waitOnly_iff hw (st := MProg.lockRun tr st)).2 rfl)
    rwa [List.append_nil] at h'

/-- `predSplit` has no trace. -/
theorem GTrace.predSplit_not {NW W : Nat} {tag : String} {cond : Nat} {t e : GStmt}
    {st : BvWorkgroupState NW W} {tr : MProg W} : ¬ GTrace (.predSplit tag cond t e) st tr := by
  intro h
  cases h with
  | atomic _ _ _ hins => simp [compileAtomicInstr?] at hins

private theorem GTrace.seq_mono {NW W : Nat} {a a' b b' : GStmt}
    (ha : ∀ (st : BvWorkgroupState NW W) (tr : MProg W), GTrace a st tr → GTrace a' st tr)
    (hb : ∀ (st : BvWorkgroupState NW W) (tr : MProg W), GTrace b st tr → GTrace b' st tr)
    {st : BvWorkgroupState NW W} {tr : MProg W} (h : GTrace (.seq a b) st tr) :
    GTrace (.seq a' b') st tr := by
  obtain ⟨tr₁, tr₂, h₁, h₂, rfl⟩ := GTrace.seq_iff.1 h
  exact GTrace.seq (ha _ _ h₁) (hb _ _ h₂)

private theorem GTrace.ifScalar_mono {NW W : Nat} {tag : String} {cond : Nat} {t t' e e' : GStmt}
    (ht : ∀ (st : BvWorkgroupState NW W) (tr : MProg W), GTrace t st tr → GTrace t' st tr)
    (he : ∀ (st : BvWorkgroupState NW W) (tr : MProg W), GTrace e st tr → GTrace e' st tr)
    {st : BvWorkgroupState NW W} {tr : MProg W} (h : GTrace (.ifScalar tag cond t e) st tr) :
    GTrace (.ifScalar tag cond t' e') st tr := by
  rcases GTrace.ifScalar_iff.1 h with ⟨hc, tr', h', rfl⟩ | ⟨hc, tr', h', rfl⟩
  · exact GTrace.ifScalar_true hc (ht _ _ h')
  · exact GTrace.ifScalar_false hc (he _ _ h')

private theorem GTrace.forRange_mono {NW W : Nat} {tag : String} {iter lim : Nat}
    {trips : GDimExpr} {body body' : GStmt}
    (hB : ∀ (st : BvWorkgroupState NW W) (tr : MProg W), GTrace body st tr → GTrace body' st tr)
    {s : GStmt} {st : BvWorkgroupState NW W} {tr : MProg W} (h : GTrace s st tr) :
    s = .forRange tag iter lim trips body → GTrace (.forRange tag iter lim trips body') st tr := by
  induction h with
  | forRange_exit hc =>
      intro hs
      cases hs
      exact GTrace.forRange_exit hc
  | forRange_iter hc hBody _ _ ihR =>
      intro hs
      cases hs
      exact GTrace.forRange_iter hc (hB _ _ hBody) (ihR rfl)
  | atomic _ _ _ hins =>
      intro hs
      subst hs
      simp [compileAtomicInstr?] at hins
  | _ =>
      intro hs
      cases hs

private theorem GTrace.pingPong_mono {NW W : Nat} {tag : String} {iter lim : Nat}
    {halfTrips : GDimExpr} {p0 p1 epilog p0' p1' epilog' : GStmt}
    (h0 : ∀ (st : BvWorkgroupState NW W) (tr : MProg W), GTrace p0 st tr → GTrace p0' st tr)
    (h1 : ∀ (st : BvWorkgroupState NW W) (tr : MProg W), GTrace p1 st tr → GTrace p1' st tr)
    (hE : ∀ (st : BvWorkgroupState NW W) (tr : MProg W),
      GTrace epilog st tr → GTrace epilog' st tr)
    {s : GStmt} {st : BvWorkgroupState NW W} {tr : MProg W} (h : GTrace s st tr) :
    ∀ prolog prolog' : GStmt,
      (∀ (st : BvWorkgroupState NW W) (tr : MProg W),
        GTrace prolog st tr → GTrace prolog' st tr) →
      s = .pingPong tag iter lim halfTrips prolog p0 p1 epilog →
      GTrace (.pingPong tag iter lim halfTrips prolog' p0' p1' epilog') st tr := by
  induction h with
  | pingPong_exit hPr hc hEp =>
      intro prolog prolog' hP hs
      cases hs
      exact GTrace.pingPong_exit (hP _ _ hPr) hc (hE _ _ hEp)
  | pingPong_iter hPr hc hp0 hp1 _ _ _ _ ihR =>
      intro prolog prolog' hP hs
      cases hs
      exact GTrace.pingPong_iter (hP _ _ hPr) hc (h0 _ _ hp0) (h1 _ _ hp1)
        (ihR .skip .skip (fun _ _ h => h) rfl)
  | atomic _ _ _ hins =>
      intro _ _ _ hs
      subst hs
      simp [compileAtomicInstr?] at hins
  | _ =>
      intro _ _ _ hs
      cases hs

/-- The traces of a `seq` depend only on the traces of its parts. -/
theorem GTrace.seq_congr {NW W : Nat} {a a' b b' : GStmt}
    (ha : ∀ (st : BvWorkgroupState NW W) (tr : MProg W), GTrace a st tr ↔ GTrace a' st tr)
    (hb : ∀ (st : BvWorkgroupState NW W) (tr : MProg W), GTrace b st tr ↔ GTrace b' st tr)
    {st : BvWorkgroupState NW W} {tr : MProg W} :
    GTrace (.seq a b) st tr ↔ GTrace (.seq a' b') st tr :=
  ⟨GTrace.seq_mono (fun st tr => (ha st tr).1) (fun st tr => (hb st tr).1),
    GTrace.seq_mono (fun st tr => (ha st tr).2) (fun st tr => (hb st tr).2)⟩

/-- The traces of an `ifScalar` depend only on the traces of its branches. -/
theorem GTrace.ifScalar_congr {NW W : Nat} {tag : String} {cond : Nat} {t t' e e' : GStmt}
    (ht : ∀ (st : BvWorkgroupState NW W) (tr : MProg W), GTrace t st tr ↔ GTrace t' st tr)
    (he : ∀ (st : BvWorkgroupState NW W) (tr : MProg W), GTrace e st tr ↔ GTrace e' st tr)
    {st : BvWorkgroupState NW W} {tr : MProg W} :
    GTrace (.ifScalar tag cond t e) st tr ↔ GTrace (.ifScalar tag cond t' e') st tr :=
  ⟨GTrace.ifScalar_mono (fun st tr => (ht st tr).1) (fun st tr => (he st tr).1),
    GTrace.ifScalar_mono (fun st tr => (ht st tr).2) (fun st tr => (he st tr).2)⟩

/-- The traces of a `forRange` depend only on the traces of its body. -/
theorem GTrace.forRange_congr {NW W : Nat} {tag : String} {iter lim : Nat} {trips : GDimExpr}
    {body body' : GStmt}
    (hB : ∀ (st : BvWorkgroupState NW W) (tr : MProg W),
      GTrace body st tr ↔ GTrace body' st tr)
    {st : BvWorkgroupState NW W} {tr : MProg W} :
    GTrace (.forRange tag iter lim trips body) st tr ↔
      GTrace (.forRange tag iter lim trips body') st tr :=
  ⟨fun h => GTrace.forRange_mono (fun st tr => (hB st tr).1) h rfl,
    fun h => GTrace.forRange_mono (fun st tr => (hB st tr).2) h rfl⟩

/-- The traces of a `pingPong` depend only on the traces of its four parts. -/
theorem GTrace.pingPong_congr {NW W : Nat} {tag : String} {iter lim : Nat}
    {halfTrips : GDimExpr} {prolog p0 p1 epilog prolog' p0' p1' epilog' : GStmt}
    (hP : ∀ (st : BvWorkgroupState NW W) (tr : MProg W),
      GTrace prolog st tr ↔ GTrace prolog' st tr)
    (h0 : ∀ (st : BvWorkgroupState NW W) (tr : MProg W), GTrace p0 st tr ↔ GTrace p0' st tr)
    (h1 : ∀ (st : BvWorkgroupState NW W) (tr : MProg W), GTrace p1 st tr ↔ GTrace p1' st tr)
    (hE : ∀ (st : BvWorkgroupState NW W) (tr : MProg W),
      GTrace epilog st tr ↔ GTrace epilog' st tr)
    {st : BvWorkgroupState NW W} {tr : MProg W} :
    GTrace (.pingPong tag iter lim halfTrips prolog p0 p1 epilog) st tr ↔
      GTrace (.pingPong tag iter lim halfTrips prolog' p0' p1' epilog') st tr :=
  ⟨fun h => GTrace.pingPong_mono (fun st tr => (h0 st tr).1) (fun st tr => (h1 st tr).1)
      (fun st tr => (hE st tr).1) h _ _ (fun st tr => (hP st tr).1) rfl,
    fun h => GTrace.pingPong_mono (fun st tr => (h0 st tr).2) (fun st tr => (h1 st tr).2)
      (fun st tr => (hE st tr).2) h _ _ (fun st tr => (hP st tr).2) rfl⟩

/-- Outside the structured forms, wait insertion puts at most a wait-only statement in front. -/
private theorem GTrace.insertAutoSyncAux_leaf_iff {NW W : Nat} (arch : String)
    (sb : AbsScoreboard) (s : GStmt) (st : BvWorkgroupState NW W) (tr : MProg W)
    (h : insertAutoSyncAux arch sb s =
      match s.atomicSbOpFor? arch with
      | some op =>
          (wrapSeq (minimalWaitForOp sb op).1 s, absStepNext (minimalWaitForOp sb op).2 op)
      | none => (s, sb)) :
    GTrace (insertAutoSyncAux arch sb s).1 st tr ↔ GTrace s st tr := by
  rw [h]
  cases s.atomicSbOpFor? arch with
  | none => exact Iff.rfl
  | some op => exact GTrace.wrapSeq_wait_left_iff (minimalWaitForOp_isWait sb op)

/-- Wait insertion from any scoreboard does not change traces. -/
theorem GTrace.insertAutoSyncAux_iff {NW W : Nat} (arch : String) (g : GStmt) :
    ∀ (sb : AbsScoreboard) (st : BvWorkgroupState NW W) (tr : MProg W),
      GTrace (insertAutoSyncAux arch sb g).1 st tr ↔ GTrace g st tr := by
  induction g with
  | skip => exact fun _ _ _ => Iff.rfl
  | comment _ => exact fun _ _ _ => Iff.rfl
  | seq a b iha ihb =>
      intro sb st tr
      show GTrace (wrapSeq (insertAutoSyncAux arch sb a).1
        (insertAutoSyncAux arch (insertAutoSyncAux arch sb a).2 b).1) st tr ↔ _
      exact GTrace.wrapSeq_iff.trans
        (GTrace.seq_congr (fun st tr => iha _ st tr) (fun st tr => ihb _ st tr))
  | ctaGrid tag n waves body ih =>
      intro sb st tr
      show GTrace (.ctaGrid tag n waves (insertAutoSyncAux arch sb body).1) st tr ↔ _
      exact GTrace.ctaGrid_iff.trans ((ih sb st tr).trans GTrace.ctaGrid_iff.symm)
  | call nm body ih =>
      intro sb st tr
      show GTrace (.call nm (insertAutoSyncAux arch sb body).1) st tr ↔ _
      exact GTrace.call_iff.trans ((ih sb st tr).trans GTrace.call_iff.symm)
  | ifScalar tag cond t e iht ihe =>
      intro sb st tr
      show GTrace (wrapSeq (drainIfPending [2000 + cond] sb).1
        (.ifScalar tag cond (insertAutoSyncAux arch (drainIfPending [2000 + cond] sb).2 t).1
          (insertAutoSyncAux arch (drainIfPending [2000 + cond] sb).2 e).1)) st tr ↔ _
      exact (GTrace.wrapSeq_wait_left_iff (drainIfPending_isWait _ _)).trans
        (GTrace.ifScalar_congr (fun st tr => iht _ st tr) (fun st tr => ihe _ st tr))
  | predSplit tag cond t e _ _ =>
      intro sb st tr
      show GTrace (wrapSeq (drainIfPending [2000 + cond] sb).1
        (.predSplit tag cond (insertAutoSyncAux arch (drainIfPending [2000 + cond] sb).2 t).1
          (insertAutoSyncAux arch (drainIfPending [2000 + cond] sb).2 e).1)) st tr ↔ _
      exact (GTrace.wrapSeq_wait_left_iff (drainIfPending_isWait _ _)).trans
        ⟨fun h => (GTrace.predSplit_not h).elim, fun h => (GTrace.predSplit_not h).elim⟩
  | forRange tag iter lim trips body ih =>
      intro sb st tr
      show GTrace (wrapSeq (drainAllWait sb).1
        (.forRange tag iter lim trips
          (wrapSeq (insertAutoSyncAux arch (drainAllWait sb).2 body).1
            (drainAllWait (insertAutoSyncAux arch (drainAllWait sb).2 body).2).1))) st tr ↔ _
      exact (GTrace.wrapSeq_wait_left_iff (drainAllWait_isWait _)).trans
        (GTrace.forRange_congr (fun st tr =>
          (GTrace.wrapSeq_wait_right_iff (drainAllWait_isWait _)).trans (ih _ st tr)))
  | pingPong tag iter lim halfTrips prolog p0 p1 epilog ihP ih0 ih1 ihE =>
      intro sb st tr
      dsimp only [insertAutoSyncAux]
      exact GTrace.pingPong_congr
        (fun st tr =>
          (GTrace.wrapSeq_wait_right_iff (drainIfPending_isWait _ _)).trans (ihP _ st tr))
        (fun st tr =>
          (GTrace.wrapSeq_wait_right_iff (drainIfPending_isWait _ _)).trans (ih0 _ st tr))
        (fun st tr =>
          (GTrace.wrapSeq_wait_right_iff (pingPongBackEdgeWait_isWait _ _)).trans
            (ih1 _ st tr))
        (fun st tr => ihE _ st tr)
  | _ =>
      intro sb st tr
      exact GTrace.insertAutoSyncAux_leaf_iff arch sb _ st tr rfl

/-- **Wait insertion does not change traces.** `insertAutoSync` only inserts wait-only statements,
and these leave no trace. -/
theorem GTrace.insertAutoSync_iff {NW W : Nat} (arch : String) (g : GStmt)
    (st : BvWorkgroupState NW W) (tr : MProg W) :
    GTrace (insertAutoSync arch g) st tr ↔ GTrace g st tr := by
  show GTrace (wrapSeq (insertAutoSyncAux arch emptyAbs g).1
    (drainAllWait (insertAutoSyncAux arch emptyAbs g).2).1) st tr ↔ _
  exact (GTrace.wrapSeq_wait_right_iff (drainAllWait_isWait _)).trans
    (GTrace.insertAutoSyncAux_iff arch g emptyAbs st tr)

end OpLean.High
