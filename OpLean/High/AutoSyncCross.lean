/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.CrossStruct
public import OpLean.High.Lowering

/-!
# The auto-inserted waits and the cross-barrier condition (`OpLean.High.AutoSyncCross`)

The link between the abstract scoreboard of `insertAutoSync` (`OpLean.Lang.AutoVerify`) and the
tag bookkeeping of the in-flight link (`XState`, which mirrors the lock-step tag queues exactly,
`XCorr`): along `insertAutoSyncAux`, the abstract scoreboard *reflects emptiness* of the tag
queues (`XRefl`: an abstract queue with no front slot means an empty tag queue), as long as no
join over-approximates (no conditionals / `pingPong`, so every abstract overflow slot stays blank,
`NoOvf`). Every abstract step of a statement (pushes, the waits chosen by `minimalWaitForOp`, the
drains `drainAllWait` around loops) preserves the reflection (`xRefl_qstep`,
`minimalWait_sim`, `drainAll_sim`).

Consequently, at every `s_barrier` the waits inserted before it empty the `lgkm` and `vs` tag
queues (`absBarrierSafe`), and they empty the `vm` tag queue whenever the abstract `vm` queue is
empty there. `barClean arch sb g` (computed along `insertAutoSyncAux`) states the latter at every
barrier. **`insertAutoSync_xStruct`**: `barClean` gives the structured cross-barrier check
`xG … (insertAutoSync arch g)` (`OpLean.High.CrossStruct`): nothing is in flight at any barrier,
so `crossBarrierOk` holds on every lock-step walk of the compiled kernel
(`lowerHKernel_xStructOk`).
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

/-! ## 1. Reflection of emptiness -/

/-- Every abstract overflow slot is blank (no join has over-approximated). -/
def NoOvf (sb : AbsScoreboard) : Prop :=
  sb.vm.overflow = emptyAbsSlot ∧ sb.lgkm.overflow = emptyAbsSlot ∧ sb.vs.overflow = emptyAbsSlot

/-- The abstract scoreboard reflects emptiness of the tag bookkeeping. -/
def XRefl (x : XState) (sb : AbsScoreboard) : Prop :=
  (sb.vm.front = [] → x.vm = []) ∧ (sb.lgkm.front = [] → x.lgkm = []) ∧
    (sb.vs.front = [] → x.vs = 0)

theorem noOvf_emptyAbs : NoOvf emptyAbs := ⟨rfl, rfl, rfl⟩

theorem xRefl_emptyAbs_iff {x : XState} : XRefl x emptyAbs ↔ x.vm = [] ∧ x.lgkm = [] ∧ x.vs = 0 := by
  simp [XRefl, emptyAbs, emptyAbsQueue]

theorem absWaitQueue_ovf {k : Nat} {aq : AbsQueue} (h : aq.overflow = emptyAbsSlot) :
    (absWaitQueue k aq).overflow = emptyAbsSlot := by
  unfold absWaitQueue; split <;> simp [h]

theorem absWaitLgkmQueue_ovf {k : Nat} {aq : AbsQueue} (h : aq.overflow = emptyAbsSlot) :
    (absWaitLgkmQueue k aq).overflow = emptyAbsSlot := by
  unfold absWaitLgkmQueue
  split
  · rfl
  · split
    · exact h
    · exact absWaitQueue_ovf h

theorem absWaitQueue_front_nil {k : Nat} {aq : AbsQueue} (h : (absWaitQueue k aq).front = []) :
    k = 0 ∨ aq.front = [] := by
  unfold absWaitQueue at h
  split at h
  · simp only [List.take_eq_nil_iff] at h; exact h
  · exact Or.inr h

theorem xWaitLgkm_nil (k : Nat) : xWaitLgkm k [] = [] := by
  unfold xWaitLgkm; split <;> simp

theorem wait_list {α : Type} {k : Nat} {aq : AbsQueue} {l : List α} (h : aq.front = [] → l = [])
    (h0 : (absWaitQueue k aq).front = []) : l.drop (l.length - k) = [] := by
  rcases absWaitQueue_front_nil h0 with rfl | h1
  · simp
  · simp [h h1]

theorem wait_nat {k : Nat} {aq : AbsQueue} {n : Nat} (h : aq.front = [] → n = 0)
    (h0 : (absWaitQueue k aq).front = []) : n - (n - k) = 0 := by
  rcases absWaitQueue_front_nil h0 with rfl | h1
  · omega
  · rw [h h1]; omega

theorem wait_lgkm {k : Nat} {aq : AbsQueue} {l : List Bool} (h : aq.front = [] → l = [])
    (h0 : (absWaitLgkmQueue k aq).front = []) : xWaitLgkm k l = [] := by
  unfold absWaitLgkmQueue at h0
  by_cases hk : (k == 0) = true
  · unfold xWaitLgkm; simp [hk]
  · simp only [hk, Bool.false_eq_true, ite_false] at h0
    split at h0
    · rw [h h0]; exact xWaitLgkm_nil k
    · rcases absWaitQueue_front_nil h0 with h1 | h1
      · simp [h1] at hk
      · rw [h h1]; exact xWaitLgkm_nil k

theorem drop_nil_of {α : Type} {l : List α} {n : Nat} (h : l = []) : l.drop n = [] := by
  subst h; simp

/-! ## 2. One abstract step -/

theorem xStep_fields (arch : String) (x : XState) (ins : Cdna3Instr) :
    (xStep arch x ins).vm = (xQStep arch x ins).vm ∧ (xStep arch x ins).lgkm = (xQStep arch x ins).lgkm ∧
      (xStep arch x ins).vs = (xQStep arch x ins).vs ∧
      (xStep arch x ins).dirty = if isBarrierInstr ins then !x.vm.isEmpty else x.dirty :=
  ⟨rfl, rfl, rfl, rfl⟩

/-- **One instruction**: the abstract step of the instruction's scoreboard event preserves the
reflection of emptiness. -/
theorem xRefl_qstep (arch : String) {x : XState} {sb : AbsScoreboard} (ins : Cdna3Instr)
    (hR : XRefl x sb) (hO : NoOvf sb) :
    XRefl (xQStep arch x ins) (absStepNext sb (ins.toSbOpFor arch)) ∧
      NoOvf (absStepNext sb (ins.toSbOpFor arch)) := by
  obtain ⟨h1, h2, h3⟩ := hR
  obtain ⟨o1, o2, o3⟩ := hO
  cases ins with
  | sWaitcnt a b =>
      exact ⟨⟨wait_list h1, wait_lgkm h2, h3⟩, absWaitQueue_ovf o1, absWaitLgkmQueue_ovf o2, o3⟩
  | sWaitcntVscnt n =>
      exact ⟨⟨h1, h2, wait_nat h3⟩, o1, o2, absWaitQueue_ovf o3⟩
  | bufferStore =>
      by_cases ha : (arch == "gfx1100") = true <;>
        simp [xQStep, hwQueue?, Cdna3Instr.toSbOpFor, absStepNext, XRefl, NoOvf, absPushQueue,
          ha, h1, h2, h3, o1, o2, o3] <;> tauto
  | globalStore =>
      by_cases ha : (arch == "gfx1100") = true <;>
        simp [xQStep, hwQueue?, Cdna3Instr.toSbOpFor, absStepNext, XRefl, NoOvf, absPushQueue,
          ha, h1, h2, h3, o1, o2, o3] <;> tauto
  | _ =>
      simp [xQStep, hwQueue?, Cdna3Instr.toSbOpFor, absStepNext, XRefl, NoOvf, absPushQueue,
        h1, h2, h3, o1, o2, o3] <;> tauto

/-! ## 3. The waits chosen by `minimalWaitForOp` -/

theorem maxSafeKeep_spec {len : Nat} {pred : Nat → Bool} {k : Nat}
    (h : maxSafeKeep len pred = some k) : pred k = true := by
  have key : ∀ rem, maxSafeKeep.go pred rem = some k → pred k = true := by
    intro rem
    induction rem with
    | zero =>
        intro h
        simp only [maxSafeKeep.go] at h
        split at h
        · cases h; assumption
        · cases h
    | succ n ih =>
        intro h
        simp only [maxSafeKeep.go] at h
        split at h
        · cases h; assumption
        · exact ih h
  exact key len h

theorem xG_waitBoth (arch : String) (x : XState) (a b : Nat) :
    xG arch x (.waitBoth a b) =
      some { x with vm := x.vm.drop (x.vm.length - a), lgkm := xWaitLgkm b x.lgkm } := by
  show xI arch x (.sWaitcnt a b) = _
  unfold xI
  rw [if_pos (show xOk x (.sWaitcnt a b) = true by rfl)]
  rfl

theorem xG_waitVm (arch : String) (x : XState) (a : Nat) :
    xG arch x (.waitVm a) =
      some { x with vm := x.vm.drop (x.vm.length - a), lgkm := xWaitLgkm 65535 x.lgkm } := by
  show xI arch x (.sWaitcnt a 65535) = _
  unfold xI
  rw [if_pos (show xOk x (.sWaitcnt a 65535) = true by rfl)]
  rfl

theorem xG_waitLgkm (arch : String) (x : XState) (b : Nat) :
    xG arch x (.waitLgkm b) =
      some { x with vm := x.vm.drop (x.vm.length - 65535), lgkm := xWaitLgkm b x.lgkm } := by
  exact xG_waitBoth arch x 65535 b

theorem xG_waitVs (arch : String) (x : XState) (n : Nat) :
    xG arch x (.waitVs n) = some { x with vs := x.vs - (x.vs - n) } := by
  show xI arch x (.sWaitcntVscnt n) = _
  unfold xI
  rw [if_pos (show xOk x (.sWaitcntVscnt n) = true by rfl)]
  rfl

theorem xG_skip (arch : String) (x : XState) : xG arch x .skip = some x := rfl

theorem xG_seq (arch : String) (x : XState) (a b : GStmt) :
    xG arch x (.seq a b) = (xG arch x a).bind fun y => xG arch y b := by
  simp only [xG]

theorem xG_wrapSeq (arch : String) (x : XState) (a b : GStmt) :
    xG arch x (wrapSeq a b) = (xG arch x a).bind fun y => xG arch y b := by
  unfold wrapSeq
  split
  · simp [xG]
  · simp [xG]
  · simp only [xG]

/-- **The waits before an event**: `minimalWaitForOp` keeps the reflection, keeps overflow slots
blank, and its abstract result is safe for the event (or the full drain `emptyAbs`). -/
theorem minimalWait_sim (arch : String) {x : XState} {sb : AbsScoreboard} (op : SbOp)
    (hR : XRefl x sb) (hO : NoOvf sb) :
    ∃ xw, xG arch x (minimalWaitForOp sb op).1 = some xw ∧ XRefl xw (minimalWaitForOp sb op).2 ∧
      xw.dirty = x.dirty ∧ NoOvf (minimalWaitForOp sb op).2 ∧
      (absStepSafe (minimalWaitForOp sb op).2 op = true ∨ (minimalWaitForOp sb op).2 = emptyAbs) := by
  obtain ⟨h1, h2, h3⟩ := hR
  obtain ⟨o1, o2, o3⟩ := hO
  unfold minimalWaitForOp
  split
  · rename_i hs
    exact ⟨x, rfl, ⟨h1, h2, h3⟩, rfl, ⟨o1, o2, o3⟩, Or.inl hs⟩
  dsimp only
  split
  · rename_i k hk
    exact ⟨{ x with vs := x.vs - (x.vs - k) }, xG_waitVs arch x k, ⟨h1, h2, wait_nat h3⟩, rfl,
      ⟨o1, o2, absWaitQueue_ovf o3⟩, Or.inl (maxSafeKeep_spec hk)⟩
  split
  · rename_i k hk
    exact ⟨{ x with vm := x.vm.drop (x.vm.length - k), lgkm := xWaitLgkm 65535 x.lgkm },
      xG_waitVm arch x k,
      ⟨wait_list h1, fun h => by rw [h2 h]; exact xWaitLgkm_nil 65535, h3⟩, rfl,
      ⟨absWaitQueue_ovf o1, o2, o3⟩, Or.inl (maxSafeKeep_spec hk)⟩
  split
  · rename_i k hk
    exact ⟨{ x with vm := x.vm.drop (x.vm.length - 65535), lgkm := xWaitLgkm k x.lgkm },
      xG_waitLgkm arch x k, ⟨fun h => by simp [h1 h], wait_lgkm h2, h3⟩, rfl,
      ⟨o1, absWaitLgkmQueue_ovf o2, o3⟩, Or.inl (maxSafeKeep_spec hk)⟩
  split
  · rename_i vk lk hk
    have hs : absStepSafe ({ sb with vm := absWaitQueue vk sb.vm, lgkm := absWaitLgkmQueue lk sb.lgkm } : AbsScoreboard) op = true := by
      obtain ⟨a, -, ha⟩ := List.exists_of_findSome?_eq_some hk
      simp only [Option.map_eq_some_iff, Prod.mk.injEq] at ha
      obtain ⟨b, hb, rfl, rfl⟩ := ha
      exact maxSafeKeep_spec hb
    exact ⟨{ x with vm := x.vm.drop (x.vm.length - vk), lgkm := xWaitLgkm lk x.lgkm },
      xG_waitBoth arch x vk lk, ⟨wait_list h1, wait_lgkm h2, h3⟩, rfl,
      ⟨absWaitQueue_ovf o1, absWaitLgkmQueue_ovf o2, o3⟩, Or.inl hs⟩
  split
  · rename_i lk hk
    refine ⟨{ { x with vm := x.vm.drop (x.vm.length - 65535), lgkm := xWaitLgkm lk x.lgkm } with
        vs := x.vs - (x.vs - 0) }, ?_,
      ⟨fun h => by simp [h1 h], wait_lgkm h2, fun _ => by simp⟩, rfl,
      ⟨o1, absWaitLgkmQueue_ovf o2, absWaitQueue_ovf o3⟩, Or.inl (maxSafeKeep_spec hk)⟩
    rw [xG_seq, xG_waitLgkm]
    exact xG_waitVs arch _ 0
  split
  · rename_i vk lk hk
    have hs : absStepSafe ({ sb with vs := absWaitQueue 0 sb.vs, vm := absWaitQueue vk sb.vm, lgkm := absWaitLgkmQueue lk sb.lgkm } : AbsScoreboard) op = true := by
      obtain ⟨a, -, ha⟩ := List.exists_of_findSome?_eq_some hk
      simp only [Option.map_eq_some_iff, Prod.mk.injEq] at ha
      obtain ⟨b, hb, rfl, rfl⟩ := ha
      exact maxSafeKeep_spec hb
    refine ⟨{ { x with vm := x.vm.drop (x.vm.length - vk), lgkm := xWaitLgkm lk x.lgkm } with
        vs := x.vs - (x.vs - 0) }, ?_, ⟨wait_list h1, wait_lgkm h2, fun _ => by simp⟩, rfl,
      ⟨absWaitQueue_ovf o1, absWaitLgkmQueue_ovf o2, absWaitQueue_ovf o3⟩, Or.inl hs⟩
    rw [xG_seq, xG_waitBoth]
    exact xG_waitVs arch _ 0
  · split
    · refine ⟨{ { x with vm := x.vm.drop (x.vm.length - 0), lgkm := xWaitLgkm 0 x.lgkm } with
          vs := x.vs - (x.vs - 0) }, ?_,
        xRefl_emptyAbs_iff.2 ⟨by simp, by simp [xWaitLgkm], by simp⟩, rfl, noOvf_emptyAbs, Or.inr rfl⟩
      rw [xG_seq, xG_waitBoth]
      exact xG_waitVs arch _ 0
    · rename_i hvs
      refine ⟨{ x with vm := x.vm.drop (x.vm.length - 0), lgkm := xWaitLgkm 0 x.lgkm },
        xG_waitBoth arch x 0 0,
        xRefl_emptyAbs_iff.2 ⟨by simp, by simp [xWaitLgkm], ?_⟩, rfl, noOvf_emptyAbs, Or.inr rfl⟩
      exact h3 (List.eq_nil_of_length_eq_zero (by omega))

theorem absQueueIsEmpty_front {aq : AbsQueue} (h : aq.overflow = emptyAbsSlot) :
    absQueueIsEmpty aq = aq.front.isEmpty := by
  simp [absQueueIsEmpty, h, emptyAbsSlot]

/-- **The drain around loops** empties the tag bookkeeping. -/
theorem drainAll_sim (arch : String) {x : XState} {sb : AbsScoreboard}
    (hR : XRefl x sb) (hO : NoOvf sb) :
    (∃ xd, xG arch x (drainAllWait sb).1 = some xd ∧ xd.vm = [] ∧ xd.lgkm = [] ∧ xd.vs = 0 ∧
      xd.dirty = x.dirty) ∧ (drainAllWait sb).2 = emptyAbs := by
  obtain ⟨h1, h2, h3⟩ := hR
  obtain ⟨o1, o2, o3⟩ := hO
  refine ⟨?_, rfl⟩
  unfold drainAllWait
  simp only [absQueueIsEmpty_front o1, absQueueIsEmpty_front o2, absQueueIsEmpty_front o3]
  by_cases hv : sb.vm.front = [] <;> by_cases hl : sb.lgkm.front = [] <;>
    by_cases hs : sb.vs.front = [] <;>
    simp_all [xG_seq, xG_waitBoth, xG_waitVm, xG_waitLgkm, xG_waitVs, xG_skip, xWaitLgkm]

/-! ## 4. Along `insertAutoSyncAux` -/

/-- At every barrier met by `insertAutoSyncAux`, the abstract `vm` queue after the inserted waits
is empty (`false` on conditionals and `pingPong`, whose joins are not tracked). -/
def barClean (arch : String) : AbsScoreboard → GStmt → Bool
  | _, .skip => true
  | _, .comment _ => true
  | sb, .seq a b => barClean arch sb a && barClean arch (insertAutoSyncAux arch sb a).2 b
  | sb, .ctaGrid _ _ _ b => barClean arch sb b
  | sb, .call _ b => barClean arch sb b
  | sb, .forRange _ _ _ _ b => barClean arch (drainAllWait sb).2 b
  | _, .ifScalar .. => false
  | _, .predSplit .. => false
  | _, .pingPong .. => false
  | sb, .barrier => (minimalWaitForOp sb .sBarrier).2.vm.front.isEmpty
  | _, _ => true

theorem atomicSbOpFor?_isSome_of_compile {arch : String} {s : GStmt} {ins : Cdna3Instr}
    (h : compileAtomicInstr? s = some ins) : ∃ op, s.atomicSbOpFor? arch = some op := by
  cases s with
  | letScalar _ sop _ _ => cases sop <;> exact ⟨_, rfl⟩
  | hbmStore => simp only [GStmt.atomicSbOpFor?]; split <;> exact ⟨_, rfl⟩
  | globalStore => simp only [GStmt.atomicSbOpFor?]; split <;> exact ⟨_, rfl⟩
  | _ => first | exact ⟨_, rfl⟩ | simp [compileAtomicInstr?] at h

/-- `insertAutoSyncAux` on an atomic statement. -/
theorem insertAutoSyncAux_atomic {arch : String} {sb : AbsScoreboard} {s : GStmt} {op : SbOp}
    {ins : Cdna3Instr} (hc : compileAtomicInstr? s = some ins) (h : s.atomicSbOpFor? arch = some op) :
    insertAutoSyncAux arch sb s =
      (wrapSeq (minimalWaitForOp sb op).1 s, absStepNext (minimalWaitForOp sb op).2 op) := by
  cases s <;> simp_all [insertAutoSyncAux, compileAtomicInstr?]

theorem barClean_atomic {arch : String} {sb : AbsScoreboard} {s : GStmt} {ins : Cdna3Instr}
    (hc : compileAtomicInstr? s = some ins) (hb : barClean arch sb s = true) (hbar : ins = .sBarrier) :
    s = .barrier ∧ (minimalWaitForOp sb .sBarrier).2.vm.front = [] := by
  cases s with
  | barrier => simpa [barClean] using hb
  | letScalar _ sop _ _ => cases sop <;> simp [compileAtomicInstr?] at hc <;> subst hc <;> cases hbar
  | _ => first
    | (simp [compileAtomicInstr?] at hc; subst hc; cases hbar)
    | simp [compileAtomicInstr?] at hc

/-- **An atomic statement** (with the waits inserted before it). -/
theorem sim_atomic (arch : String) {s : GStmt} {ins : Cdna3Instr} (hc : compileAtomicInstr? s = some ins)
    {sb : AbsScoreboard} {x : XState} (hO : NoOvf sb) (hR : XRefl x sb) (hD : x.dirty = false)
    (hB : barClean arch sb s = true) :
    ∃ x', xG arch x (insertAutoSyncAux arch sb s).1 = some x' ∧
      XRefl x' (insertAutoSyncAux arch sb s).2 ∧ x'.dirty = false ∧
      NoOvf (insertAutoSyncAux arch sb s).2 := by
  obtain ⟨op, hop⟩ := atomicSbOpFor?_isSome_of_compile (arch := arch) hc
  obtain ⟨ins', hc', hop'⟩ := compileAtomicInstr?_sound_for arch s op hop
  rw [hc] at hc'
  cases hc'
  rw [insertAutoSyncAux_atomic hc hop]
  obtain ⟨xw, hw, ⟨r1, r2, r3⟩, hwD, hwO, hS⟩ := minimalWait_sim arch op hR hO
  obtain ⟨q1, q2⟩ := xRefl_qstep arch ins ⟨r1, r2, r3⟩ hwO
  rw [hop'] at q1 q2
  by_cases hbar : ins = .sBarrier
  · subst hbar
    obtain ⟨-, hvm⟩ := barClean_atomic hc hB rfl
    have hopb : op = .sBarrier := hop'.symm
    subst hopb
    have hlg : ((minimalWaitForOp sb .sBarrier).2.lgkm.front = []) ∧
        ((minimalWaitForOp sb .sBarrier).2.vs.front = []) := by
      rcases hS with hS | hS
      · simp only [absStepSafe, absStepLdsSafe, absBarrierSafe, Bool.and_eq_true] at hS
        rw [absQueueIsEmpty_front hwO.2.1, absQueueIsEmpty_front hwO.2.2] at hS
        simp only [List.isEmpty_iff] at hS
        exact ⟨hS.2.1.1.1, hS.2.1.1.2⟩
      · rw [hS]; exact ⟨rfl, rfl⟩
    have xv := r1 hvm
    have xl := r2 hlg.1
    have xs := r3 hlg.2
    have hok : xOk xw .sBarrier = true := by
      simp [xOk, isBarrierInstr, isGlobalStore, xv, xl, xs]
    refine ⟨xStep arch xw .sBarrier, ?_, q1, ?_, q2⟩
    · rw [xG_wrapSeq, hw, Option.bind_some, xG_atomic hc]
      simp [xI, hok]
    · simp [xStep, isBarrierInstr, xv]
  · have hnb : isBarrierInstr ins = false := by
      cases h : isBarrierInstr ins
      · rfl
      · exact absurd ((isBarrierInstr_iff ins).1 h) hbar
    have hok : xOk xw ins = true := by
      simp [xOk, hnb, hwD, hD]
    refine ⟨xStep arch xw ins, ?_, q1, ?_, q2⟩
    · rw [xG_wrapSeq, hw, Option.bind_some, xG_atomic hc]
      simp [xI, hok]
    · simp [xStep, hnb, hwD, hD]

/-- **Simulation along `insertAutoSyncAux`.** -/
theorem insertAutoSyncAux_sim (arch : String) :
    ∀ (g : GStmt) (sb : AbsScoreboard) (x : XState), NoOvf sb → XRefl x sb → x.dirty = false →
      barClean arch sb g = true →
      ∃ x', xG arch x (insertAutoSyncAux arch sb g).1 = some x' ∧
        XRefl x' (insertAutoSyncAux arch sb g).2 ∧ x'.dirty = false ∧
        NoOvf (insertAutoSyncAux arch sb g).2 := by
  intro g
  induction g
  case skip => intro sb x hO hR hD _; exact ⟨x, by simp [insertAutoSyncAux, xG], hR, hD, hO⟩
  case comment => intro sb x hO hR hD _; exact ⟨x, by simp [insertAutoSyncAux, xG], hR, hD, hO⟩
  case seq a b iha ihb =>
      intro sb x hO hR hD hB
      simp only [barClean, Bool.and_eq_true] at hB
      obtain ⟨m, hm, hmR, hmD, hmO⟩ := iha sb x hO hR hD hB.1
      obtain ⟨y, hy, hyR, hyD, hyO⟩ := ihb _ m hmO hmR hmD hB.2
      refine ⟨y, ?_, hyR, hyD, hyO⟩
      simp only [insertAutoSyncAux]
      rw [xG_wrapSeq, hm, Option.bind_some, hy]
  case ctaGrid tag n w b ih =>
      intro sb x hO hR hD hB
      simp only [barClean] at hB
      obtain ⟨y, hy, hyR, hyD, hyO⟩ := ih sb x hO hR hD hB
      exact ⟨y, by simp only [insertAutoSyncAux, xG]; exact hy, hyR, hyD, hyO⟩
  case call nm b ih =>
      intro sb x hO hR hD hB
      simp only [barClean] at hB
      obtain ⟨y, hy, hyR, hyD, hyO⟩ := ih sb x hO hR hD hB
      exact ⟨y, by simp only [insertAutoSyncAux, xG]; exact hy, hyR, hyD, hyO⟩
  case ifScalar => intro sb x _ _ _ hB; simp [barClean] at hB
  case predSplit => intro sb x _ _ _ hB; simp [barClean] at hB
  case pingPong => intro sb x _ _ _ hB; simp [barClean] at hB
  case forRange tag iter lim trips body ih =>
      intro sb x hO hR hD hB
      simp only [barClean] at hB
      obtain ⟨⟨x0, hx0, hv0, hl0, hs0, hd0⟩, hE2⟩ := drainAll_sim arch hR hO
      rw [hE2] at hB
      have hx0R : XRefl x0 emptyAbs := xRefl_emptyAbs_iff.2 ⟨hv0, hl0, hs0⟩
      obtain ⟨y, hy, hyR, hyD, hyO⟩ := ih emptyAbs x0 noOvf_emptyAbs hx0R (hd0.trans hD) hB
      obtain ⟨⟨y0, hy0, hv1, hl1, hs1, hd1⟩, -⟩ := drainAll_sim arch hyR hyO
      have hyx : y0 = x0 := by
        cases y0; cases x0; simp_all
      refine ⟨x0, ?_, ?_, hd0.trans hD, ?_⟩
      · simp only [insertAutoSyncAux]
        rw [xG_wrapSeq, hx0, Option.bind_some]
        simp only [xG]
        rw [hE2, xG_wrapSeq, hy, Option.bind_some, hy0, hyx, if_pos rfl]
      · simp only [insertAutoSyncAux]; rw [hE2]; exact hx0R
      · simp only [insertAutoSyncAux]; rw [hE2]; exact noOvf_emptyAbs
  case letScalar dst sop s0 s1 =>
      intro sb x hO hR hD hB
      cases sop <;> exact sim_atomic arch rfl hO hR hD hB
  all_goals
    intro sb x hO hR hD hB
    exact sim_atomic arch rfl hO hR hD hB

/-- **The synchronised body passes the structured cross-barrier check** whenever every barrier
met by `insertAutoSync` has an empty abstract `vm` queue. -/
theorem insertAutoSync_xStruct (arch : String) {g : GStmt} (hb : barClean arch emptyAbs g = true) :
    (xG arch XState.init (insertAutoSync arch g)).isSome = true := by
  obtain ⟨y, hy, hyR, -, hyO⟩ :=
    insertAutoSyncAux_sim arch g emptyAbs XState.init noOvf_emptyAbs
      (xRefl_emptyAbs_iff.2 ⟨rfl, rfl, rfl⟩) rfl hb
  unfold insertAutoSync
  simp only
  obtain ⟨⟨yd, hyd, -⟩, -⟩ := drainAll_sim arch hyR hyO
  rw [xG_wrapSeq, hy, Option.bind_some, hyd]
  rfl

/-- **Lowered kernels**: `barClean` on the raw body gives `xStructOk`, hence (with the structured
trace of the in-flight theorems) `crossBarrierOk` on every lock-step walk of the compiled
kernel (`crossBarrierOk_of_xStruct`). -/
theorem lowerHKernel_xStructOk {hk : HKernel}
    (hb : barClean hk.arch emptyAbs (lowerHKernelRaw hk) = true) :
    (lowerHKernel hk).xStructOk = true :=
  insertAutoSync_xStruct hk.arch hb

/-! ## 5. Statements without vector-memory loads (`gfx1100`) -/

/-- No `vm`-queue load (`buffer_load`, `buffer_load … lds`, `global_load`) and no conditional /
`pingPong`. (On `gfx1100` stores are counted in `vs`.) -/
def noVm : GStmt → Bool
  | .seq a b => noVm a && noVm b
  | .ctaGrid _ _ _ b => noVm b
  | .call _ b => noVm b
  | .forRange _ _ _ _ b => noVm b
  | .ifScalar .. => false
  | .predSplit .. => false
  | .pingPong .. => false
  | .hbmLoad .. => false
  | .hbmLoadToLds .. => false
  | .globalLoad .. => false
  | _ => true

/-- Scoreboard events that push the `vm` queue. -/
def vmPush : SbOp → Bool
  | .issueVm .. => true
  | .issueVmLds .. => true
  | _ => false

theorem absWaitQueue_prefix {k : Nat} {aq : AbsQueue} : (absWaitQueue k aq).front <+: aq.front := by
  unfold absWaitQueue; split
  · exact List.take_prefix _ _
  · exact List.prefix_refl _

theorem minimalWait_vmPrefix (sb : AbsScoreboard) (op : SbOp) :
    (minimalWaitForOp sb op).2.vm.front <+: sb.vm.front := by
  unfold minimalWaitForOp
  dsimp only
  repeat' split
  all_goals first
    | exact List.prefix_refl _
    | exact absWaitQueue_prefix
    | exact List.nil_prefix

theorem noOvf_step {sb : AbsScoreboard} (op : SbOp) (h : NoOvf sb) : NoOvf (absStepNext sb op) := by
  obtain ⟨o1, o2, o3⟩ := h
  cases op <;> simp [absStepNext, NoOvf, absPushQueue, absWaitQueue_ovf, absWaitLgkmQueue_ovf,
    o1, o2, o3]

theorem step_vmPrefix {sb : AbsScoreboard} {op : SbOp} (h : vmPush op = false) :
    (absStepNext sb op).vm.front <+: sb.vm.front := by
  cases op <;> simp_all [absStepNext, vmPush, absWaitQueue_prefix]

theorem noOvf_minimalWait {sb : AbsScoreboard} (op : SbOp) (h : NoOvf sb) :
    NoOvf (minimalWaitForOp sb op).2 := by
  obtain ⟨_, _, _, -, hO, -⟩ := minimalWait_sim "gfx1100" op (x := ⟨[], [], 0, false⟩)
    ⟨fun _ => rfl, fun _ => rfl, fun _ => rfl⟩ h
  exact hO

theorem minimalWait_safe (sb : AbsScoreboard) (op : SbOp) (h : NoOvf sb) :
    absStepSafe (minimalWaitForOp sb op).2 op = true ∨ (minimalWaitForOp sb op).2 = emptyAbs := by
  obtain ⟨_, _, _, -, -, hS⟩ := minimalWait_sim "gfx1100" op (x := ⟨[], [], 0, false⟩)
    ⟨fun _ => rfl, fun _ => rfl, fun _ => rfl⟩ h
  exact hS

theorem vmPush_of_noVm {s : GStmt} {op : SbOp} (hn : noVm s = true)
    (h : s.atomicSbOpFor? "gfx1100" = some op) : vmPush op = false := by
  cases s with
  | letScalar _ sop _ _ => cases sop <;> simp [GStmt.atomicSbOpFor?] at h <;> subst h <;> rfl
  | hbmStore => simp [GStmt.atomicSbOpFor?] at h; subst h; rfl
  | globalStore => simp [GStmt.atomicSbOpFor?] at h; subst h; rfl
  | _ => first
    | (simp [GStmt.atomicSbOpFor?] at h <;> subst h <;> rfl)
    | (simp [noVm] at hn)

/-- An atomic statement without `vm` load. -/
theorem noVm_atomic {s : GStmt} {ins : Cdna3Instr} (hc : compileAtomicInstr? s = some ins)
    (hn : noVm s = true) {sb : AbsScoreboard} (hO : NoOvf sb)
    (hbc : barClean "gfx1100" sb s = true) :
    barClean "gfx1100" sb s = true ∧
      (insertAutoSyncAux "gfx1100" sb s).2.vm.front <+: sb.vm.front ∧
      NoOvf (insertAutoSyncAux "gfx1100" sb s).2 := by
  obtain ⟨op, hop⟩ := atomicSbOpFor?_isSome_of_compile (arch := "gfx1100") hc
  rw [insertAutoSyncAux_atomic hc hop]
  exact ⟨hbc, (step_vmPrefix (vmPush_of_noVm hn hop)).trans (minimalWait_vmPrefix sb op),
    noOvf_step op (noOvf_minimalWait op hO)⟩

/-- **Statements without `vm` loads** keep the abstract `vm` queue a prefix of its initial value;
their barriers are clean when it starts empty (or when they have no barrier). -/
theorem noVm_sim : ∀ (g : GStmt) (sb : AbsScoreboard), noVm g = true → NoOvf sb →
    (sb.vm.front = [] ∨ g.hasBarrier = false) →
    barClean "gfx1100" sb g = true ∧
      (insertAutoSyncAux "gfx1100" sb g).2.vm.front <+: sb.vm.front ∧
      NoOvf (insertAutoSyncAux "gfx1100" sb g).2 := by
  intro g
  induction g
  case skip => intro sb _ hO _; exact ⟨rfl, List.prefix_refl _, hO⟩
  case comment => intro sb _ hO _; exact ⟨rfl, List.prefix_refl _, hO⟩
  case seq a b iha ihb =>
      intro sb hn hO hB
      simp only [noVm, Bool.and_eq_true] at hn
      have hBa : sb.vm.front = [] ∨ a.hasBarrier = false := by
        rcases hB with h | h
        · exact Or.inl h
        · simp only [GStmt.hasBarrier, Bool.or_eq_false_iff] at h; exact Or.inr h.1
      obtain ⟨c1, p1, o1⟩ := iha sb hn.1 hO hBa
      have hBb : (insertAutoSyncAux "gfx1100" sb a).2.vm.front = [] ∨ b.hasBarrier = false := by
        rcases hB with h | h
        · rw [h] at p1; exact Or.inl (List.prefix_nil.1 p1)
        · simp only [GStmt.hasBarrier, Bool.or_eq_false_iff] at h; exact Or.inr h.2
      obtain ⟨c2, p2, o2⟩ := ihb _ hn.2 o1 hBb
      refine ⟨by simp [barClean, c1, c2], ?_, ?_⟩
      · simp only [insertAutoSyncAux]; exact p2.trans p1
      · simp only [insertAutoSyncAux]; exact o2
  case ctaGrid tag n w b ih =>
      intro sb hn hO hB
      simp only [noVm] at hn
      simp only [GStmt.hasBarrier] at hB
      obtain ⟨c, p, o⟩ := ih sb hn hO hB
      exact ⟨by simpa [barClean] using c, by simpa [insertAutoSyncAux] using p,
        by simpa [insertAutoSyncAux] using o⟩
  case call nm b ih =>
      intro sb hn hO hB
      simp only [noVm] at hn
      simp only [GStmt.hasBarrier] at hB
      obtain ⟨c, p, o⟩ := ih sb hn hO hB
      exact ⟨by simpa [barClean] using c, by simpa [insertAutoSyncAux] using p,
        by simpa [insertAutoSyncAux] using o⟩
  case forRange tag iter lim trips body ih =>
      intro sb hn hO _
      simp only [noVm] at hn
      obtain ⟨c, -, -⟩ := ih emptyAbs hn noOvf_emptyAbs (Or.inl rfl)
      have hD : (drainAllWait sb).2 = emptyAbs := rfl
      refine ⟨by simp only [barClean]; rw [hD]; exact c, ?_, ?_⟩
      · simp only [insertAutoSyncAux]; rw [hD]; exact List.nil_prefix
      · simp only [insertAutoSyncAux]; rw [hD]; exact noOvf_emptyAbs
  case ifScalar => intro sb hn; simp [noVm] at hn
  case predSplit => intro sb hn; simp [noVm] at hn
  case pingPong => intro sb hn; simp [noVm] at hn
  case barrier =>
      intro sb hn hO hB
      have h0 : sb.vm.front = [] := by
        rcases hB with h | h
        · exact h
        · simp [GStmt.hasBarrier] at h
      have hp := minimalWait_vmPrefix sb .sBarrier
      rw [h0, List.prefix_nil] at hp
      have hbc : barClean "gfx1100" sb .barrier = true := by simp [barClean, hp]
      exact noVm_atomic rfl hn hO hbc
  case letScalar dst sop s0 s1 =>
      intro sb hn hO _
      cases sop <;> exact noVm_atomic rfl hn hO (by simp [barClean])
  all_goals
    intro sb hn hO _
    first
      | exact noVm_atomic rfl hn hO (by simp [barClean])
      | (simp [noVm] at hn)

theorem prefix_singleton {α : Type} {l : List α} {a : α} (h : l <+: [a]) : l = [] ∨ l = [a] := by
  rcases l with _ | ⟨b, t⟩
  · exact Or.inl rfl
  · right
    obtain ⟨u, hu⟩ := h
    cases t with
    | nil => simp at hu; rw [hu.1]
    | cons c t' => simp at hu

/-- The abstract slot of a register load. -/
def loadSlot (d : GRegSpan) : AbsPendingOp := ⟨d.toSbRegs, false, false, []⟩

/-- **An LDS write reading the destination of the last `vm` load** retires it: afterwards the
abstract `vm` queue is empty. -/
theorem ldsWrite_after_load_sim {d : GRegSpan} (hd : d.toSbRegs ≠ []) (addr off rep : Nat)
    (w : GWidth) (sw : GSwizzle) {sb : AbsScoreboard} (hO : NoOvf sb)
    (hp : sb.vm.front <+: [loadSlot d]) :
    barClean "gfx1100" sb (.ldsWrite addr d off w sw rep) = true ∧
      (insertAutoSyncAux "gfx1100" sb (.ldsWrite addr d off w sw rep)).2.vm.front = [] ∧
      NoOvf (insertAutoSyncAux "gfx1100" sb (.ldsWrite addr d off w sw rep)).2 := by
  have hc : compileAtomicInstr? (GStmt.ldsWrite addr d off w sw rep) = some (.dsWrite w addr d off) :=
    rfl
  have hop : (GStmt.ldsWrite addr d off w sw rep).atomicSbOpFor? "gfx1100" =
      some (.issueLgkm (addr :: d.toSbRegs) [] false true) := rfl
  rw [insertAutoSyncAux_atomic hc hop]
  refine ⟨by simp [barClean], ?_, noOvf_step _ (noOvf_minimalWait _ hO)⟩
  have hpre := (minimalWait_vmPrefix sb (.issueLgkm (addr :: d.toSbRegs) [] false true)).trans hp
  show (minimalWaitForOp sb (.issueLgkm (addr :: d.toSbRegs) [] false true)).2.vm.front = []
  rcases prefix_singleton hpre with h | h
  · exact h
  · exfalso
    rcases minimalWait_safe sb (.issueLgkm (addr :: d.toSbRegs) [] false true) hO with hS | hS
    · obtain ⟨r, hr⟩ := List.exists_mem_of_ne_nil _ hd
      have hpend : absAnyRegPending (addr :: d.toSbRegs)
          (minimalWaitForOp sb (.issueLgkm (addr :: d.toSbRegs) [] false true)).2 = false := by
        simp only [absStepSafe, absStepRegSafe, Bool.and_eq_true, Bool.not_eq_true'] at hS
        exact hS.1.1
      have htrue : absAnyRegPending (addr :: d.toSbRegs)
          (minimalWaitForOp sb (.issueLgkm (addr :: d.toSbRegs) [] false true)).2 = true := by
        unfold absAnyRegPending
        rw [if_neg (by simp), if_neg (by simp [h])]
        simp only [List.any_eq_true, Bool.or_eq_true]
        refine ⟨r, List.mem_cons_of_mem _ hr, Or.inl (Or.inl ?_)⟩
        unfold absRegPending
        rw [if_neg (by simp [h])]
        simp [h, loadSlot, slotHasReg, hr]
      rw [hpend] at htrue; cases htrue
    · rw [hS] at h; simp [emptyAbs, emptyAbsQueue] at h

theorem insertAutoSyncAux_seq (arch : String) (sb : AbsScoreboard) (a b : GStmt) :
    insertAutoSyncAux arch sb (.seq a b) =
      (wrapSeq (insertAutoSyncAux arch sb a).1
        (insertAutoSyncAux arch (insertAutoSyncAux arch sb a).2 b).1,
       (insertAutoSyncAux arch (insertAutoSyncAux arch sb a).2 b).2) := by
  simp only [insertAutoSyncAux]

theorem barClean_seq (arch : String) (sb : AbsScoreboard) (a b : GStmt) :
    barClean arch sb (.seq a b) =
      (barClean arch sb a && barClean arch (insertAutoSyncAux arch sb a).2 b) := by
  simp only [barClean]

/-- **A `vm` load into `d` followed by an LDS write of `d`** (the lowering of a cooperative
`loadMatrixTile` + `stageToSmem` pair): from an empty abstract `vm` queue back to an empty one. -/
theorem loadStage_sim {A W : GStmt} {d : GRegSpan} (hA : noVm A = true)
    (va sa o : Nat) (w : GWidth) (tx el : Nat)
    (hW : ∀ sb', NoOvf sb' → sb'.vm.front <+: [loadSlot d] →
      barClean "gfx1100" sb' W = true ∧ (insertAutoSyncAux "gfx1100" sb' W).2.vm.front = [] ∧
        NoOvf (insertAutoSyncAux "gfx1100" sb' W).2)
    {sb : AbsScoreboard} (hO : NoOvf sb) (h0 : sb.vm.front = []) :
    barClean "gfx1100" sb (.seq (.seq A (.globalLoad d va sa o w tx el)) W) = true ∧
      (insertAutoSyncAux "gfx1100" sb (.seq (.seq A (.globalLoad d va sa o w tx el)) W)).2.vm.front
        = [] ∧
      NoOvf (insertAutoSyncAux "gfx1100" sb (.seq (.seq A (.globalLoad d va sa o w tx el)) W)).2 := by
  obtain ⟨cA, pA, oA⟩ := noVm_sim A sb hA hO (Or.inl h0)
  rw [h0, List.prefix_nil] at pA
  have hcL : compileAtomicInstr? (GStmt.globalLoad d va sa o w tx el) =
      some (.globalLoad w d va sa o) := rfl
  have hopL : (GStmt.globalLoad d va sa o w tx el).atomicSbOpFor? "gfx1100" =
      some (.issueVm [va, sbSgprOffset + sa, sbSgprOffset + sa + 1] d.toSbRegs false) := rfl
  have hL := insertAutoSyncAux_atomic (sb := (insertAutoSyncAux "gfx1100" sb A).2) hcL hopL
  have pW := minimalWait_vmPrefix (insertAutoSyncAux "gfx1100" sb A).2
    (.issueVm [va, sbSgprOffset + sa, sbSgprOffset + sa + 1] d.toSbRegs false)
  rw [pA, List.prefix_nil] at pW
  have oW := noOvf_minimalWait
    (.issueVm [va, sbSgprOffset + sa, sbSgprOffset + sa + 1] d.toSbRegs false) oA
  have hsL : (insertAutoSyncAux "gfx1100" sb (.seq A (.globalLoad d va sa o w tx el))).2.vm.front =
      [loadSlot d] := by
    rw [insertAutoSyncAux_seq]
    dsimp only
    rw [hL]
    simp only [absStepNext, absPushQueue, pW, loadSlot]
  have oL : NoOvf (insertAutoSyncAux "gfx1100" sb (.seq A (.globalLoad d va sa o w tx el))).2 := by
    rw [insertAutoSyncAux_seq]
    dsimp only
    rw [hL]
    exact noOvf_step _ oW
  have hBC1 : barClean "gfx1100" sb (.seq A (.globalLoad d va sa o w tx el)) = true := by
    rw [barClean_seq, cA]; simp [barClean]
  obtain ⟨c2, p2, o2⟩ := hW _ oL (by rw [hsL])
  refine ⟨?_, ?_, ?_⟩
  · rw [barClean_seq, hBC1, c2]; rfl
  · rw [insertAutoSyncAux_seq]; exact p2
  · rw [insertAutoSyncAux_seq]; exact o2

/-- The LDS-write part of a pair, with address setup `B` (no `vm` load, no barrier). -/
theorem addrLdsWrite_sim {B : GStmt} {d : GRegSpan} (hd : d.toSbRegs ≠ []) (hB : noVm B = true)
    (hBb : B.hasBarrier = false) (addr off rep : Nat) (w : GWidth) (sw : GSwizzle)
    (sb : AbsScoreboard) (hO : NoOvf sb) (hp : sb.vm.front <+: [loadSlot d]) :
    barClean "gfx1100" sb (.seq B (.ldsWrite addr d off w sw rep)) = true ∧
      (insertAutoSyncAux "gfx1100" sb (.seq B (.ldsWrite addr d off w sw rep))).2.vm.front = [] ∧
      NoOvf (insertAutoSyncAux "gfx1100" sb (.seq B (.ldsWrite addr d off w sw rep))).2 := by
  obtain ⟨cB, pB, oB⟩ := noVm_sim B sb hB hO (Or.inr hBb)
  obtain ⟨c2, p2, o2⟩ := ldsWrite_after_load_sim hd addr off rep w sw oB (pB.trans hp)
  refine ⟨?_, ?_, ?_⟩
  · rw [barClean_seq, cB, c2]; rfl
  · rw [insertAutoSyncAux_seq]; exact p2
  · rw [insertAutoSyncAux_seq]; exact o2

end OpLean.High
