/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.Scoreboard

/-!
# Control-Flow Graph (CFG) & Loop-Invariant Scoreboard Verification for AMD CDNA3

Extends `OpLean.AMDGPU.Scoreboard` from straight-line instruction lists to arbitrary
multi-block control-flow graphs with conditional branches and unbounded back-edge loops:

* **Concrete CFG Trace Semantics**: `CfgReachable`, `CfgSafe` (register RAW/WAW + LDS/barrier
  safety along every reachable path of unbounded length), and `CfgRegSafe` (exact register RAW/WAW
  safety along every reachable path).
* **Newest-First Bounded Abstract FIFO Domain**: `AbsPendingOp`, `AbsQueue` (exact newest `front`
  window plus sound tail `overflow` summary), `AbsScoreboard`, and widening/subsumption `absLe`.
* **Machine-Checkable Proof-Carrying Certificates**: `checkCfgInvariant` / `checkCfgRegInvariant`
  and modular per-block combinators `checkCfgInvariant_of_blocks` / `checkCfgRegInvariant_of_blocks`,
  proved sound (`checkCfgInvariant_sound`, `checkCfgRegInvariant_sound`) against concrete semantics.
* **Parametric Cyclic Certifications & Witnesses**: cyclic double-buffered GEMM loop (`CfgSafe`),
  ping-pong `buffer_load ... lds` DMA loop (`CfgRegSafe`), missing-barrier-wait bug witness
  (`¬ CfgSafe`), and over-conservative `s_waitcnt vmcnt(0)` -> `vmcnt(1)` relaxation certification.
-/

@[expose] public section

namespace OpLean.AMDGPU

/-! ## Concrete CFG Execution Model (`BasicBlock`, `SbCfg`, `CfgReachable`, `CfgSafe`, `CfgRegSafe` come from `ScoreboardCore`) -/

theorem CfgSafe.to_regSafe {cfg : SbCfg} (h : CfgSafe cfg) : CfgRegSafe cfg := by
  intro pc st bb hreach hbb
  obtain ⟨st', htr⟩ := h pc st bb hreach hbb
  exact ⟨st', htr.to_regSafe⟩

/-! ## Newest-First Queue Bridge Lemmas -/

lemma reverse_drop_sub_eq_take_reverse {α : Type} (q : List α) (k : ℕ) :
    (q.drop (q.length - k)).reverse = q.reverse.take k := by
  apply List.ext_getElem?
  intro i
  by_cases hi : i < min k q.length
  · have hlenD : i < (q.drop (q.length - k)).length := by simp; omega
    have hik : i < k := by omega
    have hiq : i < q.reverse.length := by simp; omega
    have htakeLen : i < (q.reverse.take k).length := by simp; omega
    rw [List.getElem?_eq_getElem (by simpa using hlenD), List.getElem?_eq_getElem htakeLen]
    simp only [List.getElem_reverse, List.getElem_take, List.getElem_drop, List.length_drop]
    congr 2
    omega
  · have h1 : (q.drop (q.length - k)).reverse.length ≤ i := by simp; omega
    have h2 : (q.reverse.take k).length ≤ i := by simp; omega
    rw [List.getElem?_eq_none h1, List.getElem?_eq_none h2]

/-! ## Newest-First Abstract FIFO Scoreboard Domain (Core definitions in `ScoreboardCore`) -/

def slotConcretizes (p : PendingOp) (a : AbsPendingOp) : Prop :=
  (∀ r, p.writtenRegs.any (· == r) = true → slotHasReg r a = true) ∧
  (p.writesLds = true → a.writesLds = true) ∧
  (p.writesHbm = true → a.writesHbm = true) ∧
  (∀ r, p.ldsReadRegs.any (· == r) = true → slotHasLdsReadReg r a = true)

lemma slotLe_sound {a b : AbsPendingOp} (hle : slotLe a b = true)
    {p : PendingOp} (hp : slotConcretizes p a) : slotConcretizes p b := by
  unfold slotLe at hle
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true'] at hle
  rcases hle with ⟨⟨⟨hregs, hlds⟩, hhbm⟩, hrregs⟩
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro r hr
    have ha := hp.1 r hr
    unfold slotHasReg at ha
    rw [List.any_eq_true] at ha
    obtain ⟨w, hwmem, hweq⟩ := ha
    have hball : slotHasReg w b = true := (List.all_eq_true.mp hregs) w hwmem
    have hweq' : w = r := by simpa using hweq
    simpa [hweq'] using hball
  · intro hpl
    have hal := hp.2.1 hpl
    rcases hlds with ha | hb
    · rw [ha] at hal; cases hal
    · exact hb
  · intro hph
    have hah := hp.2.2.1 hph
    rcases hhbm with ha | hb
    · rw [ha] at hah; cases hah
    · exact hb
  · intro r hr
    have ha := hp.2.2.2 r hr
    unfold slotHasLdsReadReg at ha
    rw [List.any_eq_true] at ha
    obtain ⟨w, hwmem, hweq⟩ := ha
    have hball : slotHasLdsReadReg w b = true := (List.all_eq_true.mp hrregs) w hwmem
    have hweq' : w = r := by simpa using hweq
    simpa [hweq'] using hball

/-- Concretization of a newest-first abstract queue: every concrete entry is covered by its
slot, and an abstract queue certified empty (`absQueueIsEmpty`) concretizes only `[]`. -/
def queueConcretizes (qOldestFirst : List PendingOp) (aq : AbsQueue) : Prop :=
  (∀ (i : ℕ) (p : PendingOp), qOldestFirst.reverse[i]? = some p →
    slotConcretizes p (aq.front[i]?.getD aq.overflow)) ∧
  (absQueueIsEmpty aq = true → qOldestFirst = [])

lemma queueConcretizes_empty : queueConcretizes [] emptyAbsQueue := by
  refine ⟨fun i p hi => ?_, fun _ => rfl⟩
  simp at hi

lemma absQueueLeTail_sound (ys : List AbsPendingOp) (ox oy : AbsPendingOp)
    (hle : absQueueLeTail oy ox ys = true) (i : ℕ) :
    slotLe ox (ys[i]?.getD oy) = true := by
  induction ys generalizing i with
  | nil => simpa [absQueueLeTail] using hle
  | cons y yr ih =>
      unfold absQueueLeTail at hle
      rw [Bool.and_eq_true] at hle
      cases i with
      | zero => simpa using hle.1
      | succ k => simpa using ih hle.2 k

lemma absQueueLeAux_sound (xs ys : List AbsPendingOp) (ox oy : AbsPendingOp)
    (hle : absQueueLeAux xs ys ox oy = true) (i : ℕ) :
    slotLe (xs[i]?.getD ox) (ys[i]?.getD oy) = true := by
  induction xs generalizing ys i with
  | nil =>
      exact absQueueLeTail_sound ys ox oy (by simpa [absQueueLeAux] using hle) i
  | cons x xr ihx =>
      cases ys with
      | nil =>
          unfold absQueueLeAux at hle
          rw [Bool.and_eq_true] at hle
          cases i with
          | zero => simpa using hle.1
          | succ k => simpa using ihx [] hle.2 k
      | cons y yr =>
          unfold absQueueLeAux at hle
          rw [Bool.and_eq_true] at hle
          cases i with
          | zero => simpa using hle.1
          | succ k => simpa using ihx yr hle.2 k

theorem absQueueLe_sound {a b : AbsQueue} (hle : absQueueLe a b = true)
    {q : List PendingOp} (hc : queueConcretizes q a) : queueConcretizes q b := by
  unfold absQueueLe at hle
  rw [Bool.and_eq_true] at hle
  refine ⟨fun i p hi => ?_, fun hb => ?_⟩
  · exact slotLe_sound (absQueueLeAux_sound a.front b.front a.overflow b.overflow hle.1 i) (hc.1 i p hi)
  · have h2 := hle.2
    rw [hb] at h2
    exact hc.2 (by simpa using h2)

lemma slotHasReg_nil (r : ℕ) (b1 b2 : Bool) (rr : List ℕ := []) : slotHasReg r ⟨[], b1, b2, rr⟩ = false := rfl

lemma absRegPending_sound {r : ℕ} {q : List PendingOp} {aq : AbsQueue}
    (hpend : regPendingIn r q = true) (hc : queueConcretizes q aq) :
    absRegPending r aq = true := by
  unfold regPendingIn at hpend
  rw [List.any_eq_true] at hpend
  obtain ⟨op, hopmem, hopr⟩ := hpend
  have hoprev : op ∈ q.reverse := List.mem_reverse.mpr hopmem
  obtain ⟨i, hil, hi⟩ := List.mem_iff_getElem.mp hoprev
  have hiopt : q.reverse[i]? = some op := by rw [List.getElem?_eq_getElem hil, hi]
  have hs := (hc.1 i op hiopt).1 r hopr
  unfold absRegPending
  cases hget : aq.front[i]? with
  | none =>
      rw [hget] at hs
      simp only [Option.getD_none] at hs
      have hne : aq.overflow.writtenRegs ≠ [] := by
        intro hnil
        unfold slotHasReg at hs
        rw [hnil] at hs
        cases hs
      have hneB : aq.overflow.writtenRegs.isEmpty = false := List.isEmpty_eq_false_iff.mpr hne
      simp [hneB, hs]
  | some ap =>
      rw [hget] at hs
      simp only [Option.getD_some] at hs
      have hsome : ∃ x ∈ aq.front, slotHasReg r x = true :=
        ⟨ap, List.mem_of_getElem? hget, hs⟩
      have hne : aq.front ≠ [] := by
        intro hnil
        rw [hnil] at hget
        cases hget
      have hneB : aq.front.isEmpty = false := List.isEmpty_eq_false_iff.mpr hne
      have hany : aq.front.any (slotHasReg r) = true := List.any_eq_true.mpr hsome
      simp [hneB, hany]

lemma absLdsPending_sound {q : List PendingOp} {aq : AbsQueue}
    (hlds : q.any (fun op => op.writesLds) = true) (hc : queueConcretizes q aq) :
    absLdsPending aq = true := by
  rw [List.any_eq_true] at hlds
  obtain ⟨op, hopmem, hoplds⟩ := hlds
  have hoprev : op ∈ q.reverse := List.mem_reverse.mpr hopmem
  obtain ⟨i, hil, hi⟩ := List.mem_iff_getElem.mp hoprev
  have hiopt : q.reverse[i]? = some op := by rw [List.getElem?_eq_getElem hil, hi]
  have hs := (hc.1 i op hiopt).2.1 hoplds
  unfold absLdsPending
  cases hget : aq.front[i]? with
  | none =>
      rw [hget] at hs
      simp only [Option.getD_none] at hs
      simp [hs]
  | some ap =>
      rw [hget] at hs
      simp only [Option.getD_some] at hs
      have hsome : ∃ x ∈ aq.front, x.writesLds = true :=
        ⟨ap, List.mem_of_getElem? hget, hs⟩
      have hany : aq.front.any (·.writesLds) = true := List.any_eq_true.mpr hsome
      simp [hany]

lemma absHbmPending_sound {q : List PendingOp} {aq : AbsQueue}
    (hhbm : q.any (fun op => op.writesHbm) = true) (hc : queueConcretizes q aq) :
    (aq.front.any (·.writesHbm) || aq.overflow.writesHbm) = true := by
  rw [List.any_eq_true] at hhbm
  obtain ⟨op, hopmem, hophbm⟩ := hhbm
  have hoprev : op ∈ q.reverse := List.mem_reverse.mpr hopmem
  obtain ⟨i, hil, hi⟩ := List.mem_iff_getElem.mp hoprev
  have hiopt : q.reverse[i]? = some op := by rw [List.getElem?_eq_getElem hil, hi]
  have hs := (hc.1 i op hiopt).2.2.1 hophbm
  cases hget : aq.front[i]? with
  | none =>
      rw [hget] at hs
      simp only [Option.getD_none] at hs
      simp [hs]
  | some ap =>
      rw [hget] at hs
      simp only [Option.getD_some] at hs
      have hany : aq.front.any (·.writesHbm) = true :=
        List.any_eq_true.mpr ⟨ap, List.mem_of_getElem? hget, hs⟩
      simp [hany]

lemma absPushQueue_sound {q : List PendingOp} {aq : AbsQueue}
    (hc : queueConcretizes q aq) (wRegs : List ℕ) (wLds wHbm : Bool) (rRegs : List ℕ := []) :
    queueConcretizes
      (q ++ [{ writtenRegs := wRegs, writesLds := wLds, writesHbm := wHbm, ldsReadRegs := rRegs }])
      (absPushQueue ⟨wRegs, wLds, wHbm, rRegs⟩ aq) := by
  refine ⟨fun i p hi => ?_, fun he => by simp [absQueueIsEmpty, absPushQueue] at he⟩
  rw [List.reverse_append] at hi
  simp only [List.reverse_cons, List.reverse_nil, List.nil_append, List.singleton_append] at hi
  cases i with
  | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hi
      subst hi
      exact ⟨fun _ hr => hr, fun hl => hl, fun hh => hh, fun _ hr => hr⟩
  | succ k =>
      simp only [List.getElem?_cons_succ] at hi
      exact hc.1 k p hi

theorem absWaitQueue_sound (k : ℕ) {q : List PendingOp} {aq : AbsQueue}
    (hc : queueConcretizes q aq) :
    queueConcretizes (q.drop (q.length - k)) (absWaitQueue k aq) := by
  refine ⟨fun i p hi => ?_, fun he => ?_⟩
  swap
  · unfold absWaitQueue at he
    split_ifs at he with hkle
    · have hk0 : k = 0 := by
        cases k with
        | zero => rfl
        | succ k' =>
            cases hfr : aq.front with
            | nil => rw [hfr] at hkle; simp at hkle
            | cons x xs => rw [hfr] at he; simp [absQueueIsEmpty] at he
      subst hk0
      simp
    · rw [hc.2 he]; simp
  rw [reverse_drop_sub_eq_take_reverse, List.getElem?_take] at hi
  split_ifs at hi with hik
  unfold absWaitQueue
  split_ifs with hkle
  · have hiLen : i < aq.front.length := by omega
    have htake : (aq.front.take k)[i]? = some aq.front[i] := by simp [hik, hiLen]
    have horig : aq.front[i]? = some aq.front[i] := by simp [hiLen]
    rw [htake]
    simp only [Option.getD_some]
    have hcon := hc.1 i p hi
    rw [horig] at hcon
    simp only [Option.getD_some] at hcon
    exact hcon
  · exact hc.1 i p hi

private lemma queueHasSmem_implies_absQueueHasSmem {q : List PendingOp} {aq : AbsQueue}
    (hc : queueConcretizes q aq) (hq : queueHasSmem q = true) :
    absQueueHasSmem aq = true := by
  unfold queueHasSmem pendingHasSmem at hq
  rw [List.any_eq_true] at hq
  obtain ⟨op, hopMem, hopSmem⟩ := hq
  rw [List.any_eq_true] at hopSmem
  obtain ⟨r, hrMem, hrGe⟩ := hopSmem
  have hopRev : op ∈ q.reverse := List.mem_reverse.mpr hopMem
  obtain ⟨i, hiLt, hiEq⟩ := List.mem_iff_getElem.mp hopRev
  have hiOpt : q.reverse[i]? = some op := by rw [List.getElem?_eq_getElem hiLt, hiEq]
  have hopR : op.writtenRegs.any (· == r) = true := List.any_eq_true.mpr ⟨r, hrMem, by simp⟩
  have hs := (hc.1 i op hiOpt).1 r hopR
  unfold absQueueHasSmem absSlotHasSmem
  rw [Bool.or_eq_true]
  cases hget : aq.front[i]? with
  | none =>
      rw [hget, Option.getD_none] at hs
      unfold slotHasReg at hs
      rw [List.any_eq_true] at hs
      obtain ⟨r', hr'Mem, hr'Eq⟩ := hs
      have hrr' : r' = r := by simpa using hr'Eq
      subst hrr'
      exact Or.inr (List.any_eq_true.mpr ⟨r', hr'Mem, hrGe⟩)
  | some s =>
      rw [hget, Option.getD_some] at hs
      unfold slotHasReg at hs
      rw [List.any_eq_true] at hs
      obtain ⟨r', hr'Mem, hr'Eq⟩ := hs
      have hrr' : r' = r := by simpa using hr'Eq
      subst hrr'
      exact Or.inl (List.any_eq_true.mpr ⟨s, List.mem_of_getElem? hget, List.any_eq_true.mpr ⟨r', hr'Mem, hrGe⟩⟩)

private lemma queueConcretizes_waitDrop {q : List PendingOp} {aq : AbsQueue} (k : ℕ)
    (hc : queueConcretizes q aq) :
    queueConcretizes (q.drop (q.length - k)) aq := by
  refine ⟨fun i p hi => ?_, fun he => by rw [hc.2 he]; simp⟩
  rw [reverse_drop_sub_eq_take_reverse, List.getElem?_take] at hi
  split_ifs at hi with hik
  exact hc.1 i p hi

theorem absWaitLgkmQueue_sound (k : ℕ) {q : List PendingOp} {aq : AbsQueue}
    (hc : queueConcretizes q aq) :
    queueConcretizes (waitLgkmQueue k q) (absWaitLgkmQueue k aq) := by
  unfold waitLgkmQueue absWaitLgkmQueue
  by_cases hk0 : k = 0
  · subst hk0
    simp [queueConcretizes_empty]
  · have hkeq : (k == 0) = false := beq_false_of_ne hk0
    simp only [hkeq, Bool.false_eq_true, ↓reduceIte]
    by_cases hq : queueHasSmem q = true
    · have ha := queueHasSmem_implies_absQueueHasSmem hc hq
      simp only [hq, ha, ↓reduceIte]
      exact hc
    · have hqf : queueHasSmem q = false := Bool.eq_false_iff.mpr hq
      simp only [hqf, Bool.false_eq_true, ↓reduceIte]
      split
      · exact queueConcretizes_waitDrop k hc
      · exact absWaitQueue_sound k hc
def absConcretizes (st : ScoreboardState) (a : AbsScoreboard) : Prop :=
  queueConcretizes st.vmQueue a.vm ∧
  queueConcretizes st.lgkmQueue a.lgkm ∧
  queueConcretizes st.vsQueue a.vs

theorem absConcretizes_empty : absConcretizes ⟨[], [], []⟩ emptyAbs :=
  ⟨queueConcretizes_empty, queueConcretizes_empty, queueConcretizes_empty⟩

theorem absLe_sound {a b : AbsScoreboard} (hle : absLe a b = true)
    {st : ScoreboardState} (hc : absConcretizes st a) : absConcretizes st b := by
  unfold absLe at hle
  simp only [Bool.and_eq_true] at hle
  exact ⟨absQueueLe_sound hle.1.1 hc.1, absQueueLe_sound hle.1.2 hc.2.1, absQueueLe_sound hle.2 hc.2.2⟩

lemma absAnyRegPending_sound {regs : List ℕ} {st : ScoreboardState} {a : AbsScoreboard}
    (hp : anyRegPending regs st = true) (hc : absConcretizes st a) :
    absAnyRegPending regs a = true := by
  unfold anyRegPending at hp
  rw [List.any_eq_true] at hp
  obtain ⟨r, hrmem, hrp⟩ := hp
  have hneRegs : regs ≠ [] := by
    intro hnil
    rw [hnil] at hrmem
    cases hrmem
  have hneRegsB : regs.isEmpty = false := List.isEmpty_eq_false_iff.mpr hneRegs
  have habsR : (absRegPending r a.vm || absRegPending r a.lgkm || absRegPending r a.vs) = true := by
    simp only [Bool.or_eq_true] at hrp ⊢
    rcases hrp with (hvm | hlg) | hvs
    · exact Or.inl (Or.inl (absRegPending_sound hvm hc.1))
    · exact Or.inl (Or.inr (absRegPending_sound hlg hc.2.1))
    · exact Or.inr (absRegPending_sound hvs hc.2.2)
  have hallFalse :
      ¬ (a.vm.front.isEmpty && a.vm.overflow.writtenRegs.isEmpty &&
         a.lgkm.front.isEmpty && a.lgkm.overflow.writtenRegs.isEmpty &&
         a.vs.front.isEmpty && a.vs.overflow.writtenRegs.isEmpty) = true := by
    intro ht
    simp only [Bool.and_eq_true] at ht
    rcases ht with ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩
    have hvmF : absRegPending r a.vm = false := by simp [absRegPending, h1, h2]
    have hlgF : absRegPending r a.lgkm = false := by simp [absRegPending, h3, h4]
    have hvsF : absRegPending r a.vs = false := by simp [absRegPending, h5, h6]
    rw [hvmF, hlgF, hvsF] at habsR
    cases habsR
  have hflagF :
      (a.vm.front.isEmpty && a.vm.overflow.writtenRegs.isEmpty &&
       a.lgkm.front.isEmpty && a.lgkm.overflow.writtenRegs.isEmpty &&
       a.vs.front.isEmpty && a.vs.overflow.writtenRegs.isEmpty) = false :=
    Bool.eq_false_iff.mpr hallFalse
  unfold absAnyRegPending
  simp only [hneRegsB, Bool.false_eq_true, ↓reduceIte, hflagF]
  rw [List.any_eq_true]
  exact ⟨r, hrmem, habsR⟩

lemma absNonVmRegPending_sound {regs : List ℕ} {st : ScoreboardState} {a : AbsScoreboard}
    (hp : nonVmRegPending regs st = true) (hc : absConcretizes st a) :
    absNonVmRegPending regs a = true := by
  unfold nonVmRegPending at hp
  rw [List.any_eq_true] at hp
  obtain ⟨r, hrmem, hrp⟩ := hp
  have hneRegs : regs ≠ [] := by
    intro hnil
    rw [hnil] at hrmem
    cases hrmem
  have hneRegsB : regs.isEmpty = false := List.isEmpty_eq_false_iff.mpr hneRegs
  have habsR : (absRegPending r a.lgkm || absRegPending r a.vs) = true := by
    simp only [Bool.or_eq_true] at hrp ⊢
    rcases hrp with hlg | hvs
    · exact Or.inl (absRegPending_sound hlg hc.2.1)
    · exact Or.inr (absRegPending_sound hvs hc.2.2)
  have hallFalse :
      ¬ (a.lgkm.front.isEmpty && a.lgkm.overflow.writtenRegs.isEmpty &&
         a.vs.front.isEmpty && a.vs.overflow.writtenRegs.isEmpty) = true := by
    intro ht
    simp only [Bool.and_eq_true] at ht
    rcases ht with ⟨⟨⟨h3, h4⟩, h5⟩, h6⟩
    have hlgF : absRegPending r a.lgkm = false := by simp [absRegPending, h3, h4]
    have hvsF : absRegPending r a.vs = false := by simp [absRegPending, h5, h6]
    rw [hlgF, hvsF] at habsR
    cases habsR
  have hflagF :
      (a.lgkm.front.isEmpty && a.lgkm.overflow.writtenRegs.isEmpty &&
       a.vs.front.isEmpty && a.vs.overflow.writtenRegs.isEmpty) = false :=
    Bool.eq_false_iff.mpr hallFalse
  unfold absNonVmRegPending
  simp only [hneRegsB, Bool.false_eq_true, ↓reduceIte, hflagF]
  rw [List.any_eq_true]
  exact ⟨r, hrmem, habsR⟩

lemma absLdsWritePending_sound {st : ScoreboardState} {a : AbsScoreboard}
    (hp : ldsWritePending st = true) (hc : absConcretizes st a) :
    absLdsWritePending a = true := by
  unfold ldsWritePending at hp
  unfold absLdsWritePending
  rw [Bool.or_eq_true] at hp ⊢
  rcases hp with hlg | hvm
  · exact Or.inl (absLdsPending_sound hlg hc.2.1)
  · exact Or.inr (absLdsPending_sound hvm hc.1)

theorem absStepRegSafe_sound {a : AbsScoreboard} {st : ScoreboardState} {op : SbOp}
    (hc : absConcretizes st a) (hs : absStepRegSafe a op = true) :
    stepRegSafe st op = true := by
  cases op with
  | issueVm r w _ =>
      unfold absStepRegSafe at hs
      unfold stepRegSafe
      rw [Bool.and_eq_true] at hs ⊢
      constructor
      · by_contra hbad
        have hbad' : anyRegPending r st = true := by simpa using hbad
        have h1 := absAnyRegPending_sound hbad' hc
        have hr := hs.1
        rw [h1] at hr
        cases hr
      · by_contra hbad
        have hbad' : nonVmRegPending w st = true := by simpa using hbad
        have h1 := absNonVmRegPending_sound hbad' hc
        have hw := hs.2
        rw [h1] at hw
        cases hw
  | issueVmLds r =>
      dsimp only [absStepRegSafe] at hs
      dsimp only [stepRegSafe]
      by_contra hbad
      have hbad' : anyRegPending r st = true := by simpa using hbad
      have h1 := absAnyRegPending_sound hbad' hc
      rw [h1] at hs
      cases hs
  | issueVs r =>
      dsimp only [absStepRegSafe] at hs
      dsimp only [stepRegSafe]
      by_contra hbad
      have hbad' : anyRegPending r st = true := by simpa using hbad
      have h1 := absAnyRegPending_sound hbad' hc
      rw [h1] at hs
      cases hs
  | issueLgkm r w _ _ =>
      unfold absStepRegSafe at hs
      unfold stepRegSafe
      rw [Bool.and_eq_true] at hs ⊢
      constructor
      · by_contra hbad
        have hbad' : anyRegPending r st = true := by simpa using hbad
        have h1 := absAnyRegPending_sound hbad' hc
        have hr := hs.1
        rw [h1] at hr
        cases hr
      · by_contra hbad
        have hbad' : anyRegPending (w.filter (· != kSbSmemNoDstTag)) st = true := by simpa using hbad
        have h1 := absAnyRegPending_sound hbad' hc
        have hw := hs.2
        rw [h1] at hw
        cases hw
  | valuOrMfma r w =>
      unfold absStepRegSafe at hs
      unfold stepRegSafe
      rw [Bool.and_eq_true] at hs ⊢
      constructor
      · by_contra hbad
        have hbad' : anyRegPending r st = true := by simpa using hbad
        have h1 := absAnyRegPending_sound hbad' hc
        have hr := hs.1
        rw [h1] at hr
        cases hr
      · by_contra hbad
        have hbad' : anyRegPending w st = true := by simpa using hbad
        have h1 := absAnyRegPending_sound hbad' hc
        have hw := hs.2
        rw [h1] at hw
        cases hw
  | waitcnt _ _ => rfl
  | waitVscnt _ => rfl
  | sBarrier => rfl

lemma absLdsReadRegPending_sound {regs : List ℕ} {st : ScoreboardState} {a : AbsScoreboard}
    (hpend : ldsReadRegPending regs st = true) (hc : absConcretizes st a) :
    absLdsReadRegPending regs a = true := by
  unfold ldsReadRegPending at hpend
  rw [List.any_eq_true] at hpend
  obtain ⟨r, hrMem, hrCond⟩ := hpend
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hrCond
  rcases hrCond with ⟨hrLt, hlg⟩
  rw [List.any_eq_true] at hlg
  obtain ⟨op, hopmem, hopr⟩ := hlg
  have hoprev : op ∈ st.lgkmQueue.reverse := List.mem_reverse.mpr hopmem
  obtain ⟨i, hil, hi⟩ := List.mem_iff_getElem.mp hoprev
  have hiopt : st.lgkmQueue.reverse[i]? = some op := by rw [List.getElem?_eq_getElem hil, hi]
  have hs := (hc.2.1.1 i op hiopt).2.2.2 r hopr
  have hrV : r ∈ regs.filter (· < 2000) := List.mem_filter.mpr ⟨hrMem, by simpa using hrLt⟩
  unfold absLdsReadRegPending
  dsimp only
  have hneV : (regs.filter (· < 2000)).isEmpty = false := by
    rw [List.isEmpty_eq_false_iff]
    exact List.ne_nil_of_mem hrV
  rw [hneV]
  simp only [Bool.false_eq_true, ↓reduceIte]
  cases hget : a.lgkm.front[i]? with
  | none =>
      rw [hget, Option.getD_none] at hs
      have hneOv : a.lgkm.overflow.ldsReadRegs ≠ [] := by
        intro hnil
        unfold slotHasLdsReadReg at hs
        rw [hnil] at hs
        cases hs
      have hneB : a.lgkm.overflow.ldsReadRegs.isEmpty = false := List.isEmpty_eq_false_iff.mpr hneOv
      have hrAny : (regs.filter (· < 2000)).any (fun r => a.lgkm.front.any (slotHasLdsReadReg r) || slotHasLdsReadReg r a.lgkm.overflow) = true :=
        List.any_eq_true.mpr ⟨r, hrV, by simp [hs]⟩
      split
      · next hemp => simp [hneB] at hemp
      · exact hrAny
  | some ap =>
      rw [hget, Option.getD_some] at hs
      have hneFr : a.lgkm.front ≠ [] := by
        intro hnil
        rw [hnil] at hget
        cases hget
      have hneB : a.lgkm.front.isEmpty = false := List.isEmpty_eq_false_iff.mpr hneFr
      have hfrAny : a.lgkm.front.any (slotHasLdsReadReg r) = true :=
        List.any_eq_true.mpr ⟨ap, List.mem_of_getElem? hget, hs⟩
      have hrAny : (regs.filter (· < 2000)).any (fun r => a.lgkm.front.any (slotHasLdsReadReg r) || slotHasLdsReadReg r a.lgkm.overflow) = true :=
        List.any_eq_true.mpr ⟨r, hrV, by simp [hfrAny]⟩
      split
      · next hemp => simp [hneB] at hemp
      · exact hrAny


theorem absStepLdsSafe_sound {a : AbsScoreboard} {st : ScoreboardState} {op : SbOp}
    (hc : absConcretizes st a) (hs : absStepLdsSafe a op = true) :
    stepLdsSafe st op = true := by
  cases op with
  | issueVm _ w _ =>
      unfold absStepLdsSafe at hs
      unfold stepLdsSafe
      dsimp only at hs ⊢
      by_contra hbad
      have hbad' : ldsReadRegPending w st = true := by simpa using hbad
      have h1 := absLdsReadRegPending_sound hbad' hc
      rw [h1] at hs
      cases hs
  | issueVmLds _ => rfl
  | issueVs _ => rfl
  | issueLgkm _ w rLds _ =>
      unfold absStepLdsSafe at hs
      unfold stepLdsSafe
      simp only [Bool.and_eq_true] at hs ⊢
      refine ⟨?_, ?_⟩
      · cases rLds
        · rfl
        · simp only [Bool.true_and] at hs ⊢
          by_contra hbad
          have hbad' : ldsWritePending st = true := by simpa using hbad
          have h1 := absLdsWritePending_sound hbad' hc
          rw [h1] at hs
          cases hs.1
      · by_contra hbad
        have hbad' : ldsReadRegPending w st = true := by simpa using hbad
        have h1 := absLdsReadRegPending_sound hbad' hc
        rw [h1] at hs
        cases hs.2
  | valuOrMfma _ w =>
      unfold absStepLdsSafe at hs
      unfold stepLdsSafe
      dsimp only at hs ⊢
      by_contra hbad
      have hbad' : ldsReadRegPending w st = true := by simpa using hbad
      have h1 := absLdsReadRegPending_sound hbad' hc
      rw [h1] at hs
      cases hs
  | waitcnt _ _ => rfl
  | waitVscnt _ => rfl
  | sBarrier =>
      unfold absStepLdsSafe absBarrierSafe at hs
      unfold stepLdsSafe barrierSafe
      simp only [Bool.and_eq_true] at hs ⊢
      obtain ⟨⟨⟨hlg, hvs⟩, hvm⟩, hlds⟩ := hs
      refine ⟨⟨⟨?_, ?_⟩, ?_⟩, ?_⟩
      · rw [hc.2.1.2 hlg]; rfl
      · rw [hc.2.2.2 hvs]; rfl
      · cases h : st.vmQueue.any (fun op => op.writesHbm)
        · rfl
        · rw [absHbmPending_sound h hc.1] at hvm
          cases hvm
      · cases h : ldsWritePending st
        · rfl
        · rw [absLdsWritePending_sound h hc] at hlds
          cases hlds

theorem absStepSafe_sound {a : AbsScoreboard} {st : ScoreboardState} {op : SbOp}
    (hc : absConcretizes st a) (hs : absStepSafe a op = true) :
    stepSafe st op = true := by
  unfold absStepSafe at hs
  rw [Bool.and_eq_true] at hs
  unfold stepSafe
  rw [Bool.and_eq_true]
  exact ⟨absStepRegSafe_sound hc hs.1, absStepLdsSafe_sound hc hs.2⟩

theorem absStepNext_sound {a : AbsScoreboard} {st : ScoreboardState} (op : SbOp)
    (hc : absConcretizes st a) :
    absConcretizes (stepNext st op) (absStepNext a op) := by
  cases op with
  | issueVm r w wHbm =>
      exact ⟨absPushQueue_sound hc.1 w false wHbm, hc.2.1, hc.2.2⟩
  | issueVmLds r =>
      exact ⟨absPushQueue_sound hc.1 [] true false, hc.2.1, hc.2.2⟩
  | issueVs r =>
      exact ⟨hc.1, hc.2.1, absPushQueue_sound hc.2.2 [] false true⟩
  | issueLgkm r w rLds wLds =>
      exact ⟨hc.1, absPushQueue_sound hc.2.1 w wLds false (if wLds then r else []), hc.2.2⟩
  | valuOrMfma r w => exact hc
  | waitcnt vm lgkm =>
      exact ⟨absWaitQueue_sound vm hc.1, absWaitLgkmQueue_sound lgkm hc.2.1, hc.2.2⟩
  | waitVscnt vsc =>
      exact ⟨hc.1, hc.2.1, absWaitQueue_sound vsc hc.2.2⟩
  | sBarrier => exact hc

theorem absRunBlock_sound (ops : List SbOp) {st : ScoreboardState} {a : AbsScoreboard}
    (hc : absConcretizes st a) :
    absConcretizes (ops.foldl stepNext st) (absRunBlock a ops) := by
  induction ops generalizing st a with
  | nil => exact hc
  | cons op rest ih =>
      simp only [absRunBlock, List.foldl_cons] at ih ⊢
      exact ih (absStepNext_sound op hc)

theorem absBlockSafe_sound (ops : List SbOp) {st : ScoreboardState} {a : AbsScoreboard}
    (hc : absConcretizes st a) (hs : absBlockSafe a ops = true) :
    checkScoreboardAux st ops = true := by
  induction ops generalizing st a with
  | nil => rfl
  | cons op rest ih =>
      unfold absBlockSafe at hs
      rw [Bool.and_eq_true] at hs
      unfold checkScoreboardAux
      rw [Bool.and_eq_true]
      exact ⟨absStepSafe_sound hc hs.1, ih (absStepNext_sound op hc) hs.2⟩

theorem absBlockRegSafe_sound (ops : List SbOp) {st : ScoreboardState} {a : AbsScoreboard}
    (hc : absConcretizes st a) (hs : absBlockRegSafe a ops = true) :
    checkScoreboardRegAux st ops = true := by
  induction ops generalizing st a with
  | nil => rfl
  | cons op rest ih =>
      unfold absBlockRegSafe at hs
      rw [Bool.and_eq_true] at hs
      unfold checkScoreboardRegAux
      rw [Bool.and_eq_true]
      exact ⟨absStepRegSafe_sound hc hs.1, ih (absStepNext_sound op hc) hs.2⟩

/-! ## Proof-Carrying CFG Invariant Checkers & Global Soundness (Checkers in `ScoreboardCore`) -/

lemma checkEdgeSuccs_mem {aOut : AbsScoreboard} {inv : List AbsScoreboard} {succs : List ℕ}
    (h : checkEdgeSuccs aOut inv succs = true) {s : ℕ} (hs : s ∈ succs) :
    ∃ aSucc, inv[s]? = some aSucc ∧ absLe aOut aSucc = true := by
  induction succs with
  | nil => cases hs
  | cons x xs ih =>
      unfold checkEdgeSuccs at h
      rw [Bool.and_eq_true] at h
      cases hs with
      | head =>
          cases hget : inv[s]? with
          | none =>
              have hf := h.1
              rw [hget] at hf
              cases hf
          | some aSucc =>
              have hle := h.1
              rw [hget] at hle
              exact ⟨aSucc, rfl, hle⟩
      | tail _ ht => exact ih h.2 ht

theorem checkCfgInvariant_of_blocks (cfg : SbCfg) (inv : List AbsScoreboard)
    (hEntry : checkEntryInvariant cfg inv = true)
    (hBlocks : ∀ pc, pc < cfg.length → checkBlockInvariant cfg inv pc = true) :
    CfgSafe cfg := by
  have hReachAbs : ∀ pc st, CfgReachable cfg pc st →
      ∀ bb, cfg[pc]? = some bb → ∃ aIn, inv[pc]? = some aIn ∧ absConcretizes st aIn := by
    intro pc st hr
    induction hr with
    | entry =>
        intro bb hbb0
        unfold checkEntryInvariant at hEntry
        rw [hbb0] at hEntry
        cases hinv0 : inv[0]? with
        | none =>
            rw [hinv0] at hEntry
            cases hEntry
        | some a0 =>
            rw [hinv0] at hEntry
            exact ⟨a0, rfl, absLe_sound hEntry absConcretizes_empty⟩
    | @step pcPrev succ bbPrev stPrev hprev hbbPrev hsuccMem ih =>
        intro bbSucc hbbSucc
        obtain ⟨aPrev, hinvPrev, hcPrev⟩ := ih bbPrev hbbPrev
        have hltPrev : pcPrev < cfg.length := by
          by_contra hge
          have hnone : cfg[pcPrev]? = none := List.getElem?_eq_none (by omega)
          rw [hnone] at hbbPrev
          cases hbbPrev
        have hblk := hBlocks pcPrev hltPrev
        unfold checkBlockInvariant at hblk
        rw [hbbPrev, hinvPrev] at hblk
        simp only [Bool.and_eq_true] at hblk
        obtain ⟨aSucc, hinvSucc, hleSucc⟩ := checkEdgeSuccs_mem hblk.2 hsuccMem
        exact ⟨aSucc, hinvSucc, absLe_sound hleSucc (absRunBlock_sound bbPrev.ops hcPrev)⟩
  intro pc st bb hr hbb
  obtain ⟨aIn, hinv, hc⟩ := hReachAbs pc st hr bb hbb
  have hlt : pc < cfg.length := by
    by_contra hge
    have hnone : cfg[pc]? = none := List.getElem?_eq_none (by omega)
    rw [hnone] at hbb
    cases hbb
  have hblk := hBlocks pc hlt
  unfold checkBlockInvariant at hblk
  rw [hbb, hinv] at hblk
  simp only [Bool.and_eq_true] at hblk
  exact (checkScoreboardAux_iff st bb.ops).mp (absBlockSafe_sound bb.ops hc hblk.1)

theorem checkCfgRegInvariant_of_blocks (cfg : SbCfg) (inv : List AbsScoreboard)
    (hEntry : checkEntryInvariant cfg inv = true)
    (hBlocks : ∀ pc, pc < cfg.length → checkBlockRegInvariant cfg inv pc = true) :
    CfgRegSafe cfg := by
  have hReachAbs : ∀ pc st, CfgReachable cfg pc st →
      ∀ bb, cfg[pc]? = some bb → ∃ aIn, inv[pc]? = some aIn ∧ absConcretizes st aIn := by
    intro pc st hr
    induction hr with
    | entry =>
        intro bb hbb0
        unfold checkEntryInvariant at hEntry
        rw [hbb0] at hEntry
        cases hinv0 : inv[0]? with
        | none =>
            rw [hinv0] at hEntry
            cases hEntry
        | some a0 =>
            rw [hinv0] at hEntry
            exact ⟨a0, rfl, absLe_sound hEntry absConcretizes_empty⟩
    | @step pcPrev succ bbPrev stPrev hprev hbbPrev hsuccMem ih =>
        intro bbSucc hbbSucc
        obtain ⟨aPrev, hinvPrev, hcPrev⟩ := ih bbPrev hbbPrev
        have hltPrev : pcPrev < cfg.length := by
          by_contra hge
          have hnone : cfg[pcPrev]? = none := List.getElem?_eq_none (by omega)
          rw [hnone] at hbbPrev
          cases hbbPrev
        have hblk := hBlocks pcPrev hltPrev
        unfold checkBlockRegInvariant at hblk
        rw [hbbPrev, hinvPrev] at hblk
        simp only [Bool.and_eq_true] at hblk
        obtain ⟨aSucc, hinvSucc, hleSucc⟩ := checkEdgeSuccs_mem hblk.2 hsuccMem
        exact ⟨aSucc, hinvSucc, absLe_sound hleSucc (absRunBlock_sound bbPrev.ops hcPrev)⟩
  intro pc st bb hr hbb
  obtain ⟨aIn, hinv, hc⟩ := hReachAbs pc st hr bb hbb
  have hlt : pc < cfg.length := by
    by_contra hge
    have hnone : cfg[pc]? = none := List.getElem?_eq_none (by omega)
    rw [hnone] at hbb
    cases hbb
  have hblk := hBlocks pc hlt
  unfold checkBlockRegInvariant at hblk
  rw [hbb, hinv] at hblk
  simp only [Bool.and_eq_true] at hblk
  exact (checkScoreboardRegAux_iff st bb.ops).mp (absBlockRegSafe_sound bb.ops hc hblk.1)

theorem checkCfgInvariant_sound {cfg : SbCfg} {inv : List AbsScoreboard}
    (h : checkCfgInvariant cfg inv = true) : CfgSafe cfg := by
  unfold checkCfgInvariant at h
  simp only [Bool.and_eq_true] at h
  apply checkCfgInvariant_of_blocks cfg inv h.1.2
  intro pc hlt
  exact (List.all_eq_true.mp h.2) pc (List.mem_range.mpr hlt)

theorem checkCfgRegInvariant_sound {cfg : SbCfg} {inv : List AbsScoreboard}
    (h : checkCfgRegInvariant cfg inv = true) : CfgRegSafe cfg := by
  unfold checkCfgRegInvariant at h
  simp only [Bool.and_eq_true] at h
  apply checkCfgRegInvariant_of_blocks cfg inv h.1.2
  intro pc hlt
  exact (List.all_eq_true.mp h.2) pc (List.mem_range.mpr hlt)

/-! ## Cyclic CFG Double-Buffered Pipelining, Back-Edge Bug Witness, and Waitcnt Relaxation -/

def cfgPrologueTile0 : BasicBlock where
  ops := [.issueVm [10, 11] [0, 1, 2, 3] false]
  succs := [1]

def cfgDoubleBufLoop : BasicBlock where
  ops :=
    [ .issueVm [10, 11] [4, 5, 6, 7] false
    , .waitcnt 1 0
    , .valuOrMfma [0, 1, 2, 3] [20, 21, 22, 23]
    , .issueVm [10, 11] [0, 1, 2, 3] false
    , .waitcnt 1 0
    , .valuOrMfma [4, 5, 6, 7] [20, 21, 22, 23]
    ]
  succs := [1, 2]

def cfgDoubleBufEpilogue : BasicBlock where
  ops := [.waitcnt 0 0, .valuOrMfma [0, 1, 2, 3] [20, 21, 22, 23]]
  succs := []

def cdna3DoubleBufCfg : SbCfg :=
  [cfgPrologueTile0, cfgDoubleBufLoop, cfgDoubleBufEpilogue]

def cdna3DoubleBufInv : List AbsScoreboard :=
  [ emptyAbs
  , { vm := ⟨[⟨[0, 1, 2, 3], false, false, []⟩], emptyAbsSlot⟩, lgkm := emptyAbsQueue }
  , { vm := ⟨[⟨[0, 1, 2, 3], false, false, []⟩], emptyAbsSlot⟩, lgkm := emptyAbsQueue }
  ]

/-- Machine-checked loop-invariant proof that the cyclic 3-block CDNA3 double-buffered CFG is
hazard-free across arbitrary dynamic branch outcomes and unbounded loop iterations. -/
theorem cdna3_cfg_doublebuf_loop_safe : CfgSafe cdna3DoubleBufCfg :=
  checkCfgInvariant_sound (inv := cdna3DoubleBufInv) (by decide)

def dmaPingPongPrologue : BasicBlock where
  ops := [.issueVmLds [10, 11, 12]]
  succs := [1]

def dmaPingPongLoop : BasicBlock where
  ops :=
    [ .waitcnt 0 65535
    , .sBarrier
    , .issueVmLds [10, 11, 12]
    , .issueLgkm [14] [0, 1, 2, 3] true false
    , .waitcnt 65535 0
    , .valuOrMfma [0, 1, 2, 3] [1000, 1001, 1002, 1003]
    ]
  succs := [1, 2]

def dmaPingPongEpilogue : BasicBlock where
  ops := [.waitcnt 0 0, .sBarrier]
  succs := []

def cdna3DmaPingPongCfg : SbCfg :=
  [dmaPingPongPrologue, dmaPingPongLoop, dmaPingPongEpilogue]

def cdna3DmaPingPongInv : List AbsScoreboard :=
  [ emptyAbs
  , { vm := ⟨[⟨[], true, false, []⟩], emptyAbsSlot⟩, lgkm := emptyAbsQueue }
  , { vm := ⟨[⟨[], true, false, []⟩], emptyAbsSlot⟩, lgkm := emptyAbsQueue }
  ]

/-- Cyclic ping-pong `buffer_load ... lds` DMA overlap CFG proved register RAW/WAW hazard-free
across arbitrary back-edge iterations via `checkCfgRegInvariant_sound`. -/
theorem cdna3_cfg_dma_pingpong_reg_safe : CfgRegSafe cdna3DmaPingPongCfg :=
  checkCfgRegInvariant_sound (inv := cdna3DmaPingPongInv) (by decide)

/-- Concrete cyclic CFG with missing `s_waitcnt vmcnt(0)` before `s_barrier` after `buffer_load ... lds`. -/
def cdna3BuggyDmaBarrierCfg : SbCfg :=
  [ { ops := [.issueVmLds [10, 11, 12], .sBarrier], succs := [] } ]

theorem cdna3_cfg_dma_lds_bug_not_safe : ¬ CfgSafe cdna3BuggyDmaBarrierCfg := by
  intro hsafe
  obtain ⟨st', htr⟩ :=
    hsafe 0 ⟨[], [], []⟩ { ops := [.issueVmLds [10, 11, 12], .sBarrier], succs := [] }
      CfgReachable.entry rfl
  cases htr with
  | cons h1 hrest =>
      cases hrest with
      | cons h2 _ =>
          simp [stepSafe, stepLdsSafe, barrierSafe, stepNext, ldsWritePending] at h2

/-- Relaxing over-conservative `s_waitcnt vmcnt(0)` in the cyclic loop body to `vmcnt(1)` stays
provably `CfgSafe` on CDNA3. -/
def cdna3StrictLoopCfg : SbCfg :=
  [ cfgPrologueTile0
  , { ops :=
        [ .issueVm [10, 11] [4, 5, 6, 7] false
        , .waitcnt 0 0
        , .valuOrMfma [0, 1, 2, 3] [20, 21, 22, 23]
        , .issueVm [10, 11] [0, 1, 2, 3] false
        , .waitcnt 0 0
        , .valuOrMfma [4, 5, 6, 7] [20, 21, 22, 23]
        ]
      succs := [1, 2] }
  , cfgDoubleBufEpilogue
  ]

theorem cdna3_cfg_waitcnt_relax_certified :
    CfgSafe cdna3StrictLoopCfg ∧ CfgSafe cdna3DoubleBufCfg := by
  constructor
  · exact checkCfgInvariant_sound
      (inv := [ emptyAbs
              , { vm := ⟨[⟨[0, 1, 2, 3], false, false, []⟩], emptyAbsSlot⟩, lgkm := emptyAbsQueue }
              , { vm := ⟨[⟨[0, 1, 2, 3], false, false, []⟩], emptyAbsSlot⟩, lgkm := emptyAbsQueue }
              ])
      (by decide)
  · exact cdna3_cfg_doublebuf_loop_safe


/-! ## Real-Silicon Non-FIFO RDNA3 Hazard Rejections Certified inside `CfgSafe` -/

/-- Minimal reproduction of RDNA3 real-silicon Hazard #1: issuing `global_load_b128` into staging
VGPR `v10` immediately after `ds_write_b128` (whose LGKM read of `v10` has not drained) without an
intervening `s_waitcnt lgkmcnt(0)` causes a staging-VGPR WAR race. -/
def rdna3DsWriteGlobalLoadWarCfg : SbCfg :=
  [ { ops := [.issueLgkm [10] [] false true, .issueVm [12] [10] false], succs := [] } ]

/-- Replacing the missing drain with `s_waitcnt lgkmcnt(0)` eliminates the staging-VGPR WAR hazard. -/
def rdna3DsWriteGlobalLoadFixedCfg : SbCfg :=
  [ { ops := [.issueLgkm [10] [] false true, .waitcnt 63 0, .issueVm [12] [10] false], succs := [] } ]

theorem dsWrite_globalLoad_war_rejected : ¬ CfgSafe rdna3DsWriteGlobalLoadWarCfg := by
  intro hsafe
  obtain ⟨st', htr⟩ :=
    hsafe 0 ⟨[], [], []⟩
      { ops := [.issueLgkm [10] [] false true, .issueVm [12] [10] false], succs := [] }
      CfgReachable.entry rfl
  cases htr with
  | cons _ hrest =>
      cases hrest with
      | cons h2 _ =>
          simp [stepSafe, stepLdsSafe, stepNext, ldsReadRegPending] at h2

theorem dsWrite_globalLoad_fixed_safe : CfgSafe rdna3DsWriteGlobalLoadFixedCfg :=
  checkCfgInvariant_sound (inv := [emptyAbs]) (by decide)

/-- Generalized Hazard #1 across instruction classes: overwriting `ds_write` data VGPR `v10`
with a `v_mov`/VALU instruction (`valuOrMfma`) before `lgkmcnt(0)` is rejected. -/
def rdna3DsWriteValuWarCfg : SbCfg :=
  [ { ops := [.issueLgkm [10] [] false true, .valuOrMfma [1] [10]], succs := [] } ]

/-- Overwriting `ds_write` data VGPR `v10` with an LDS read (`ds_load_b128` into `v10`) before
`lgkmcnt(0)` is rejected. -/
def rdna3DsWriteDsLoadWarCfg : SbCfg :=
  [ { ops := [.issueLgkm [10] [] false true, .issueLgkm [1] [10] false false], succs := [] } ]

/-- Writing a *disjoint* VGPR `v11` via `global_load_b128` while `ds_write` of `v10` is pending
is provably free of WAR hazards and passes `CfgSafe`. -/
def rdna3DsWriteGlobalLoadDisjointCfg : SbCfg :=
  [ { ops := [.issueLgkm [10] [] false true, .issueVm [12] [11] false], succs := [] } ]

theorem dsWrite_valu_war_rejected : ¬ CfgSafe rdna3DsWriteValuWarCfg := by
  intro hsafe
  obtain ⟨st', htr⟩ :=
    hsafe 0 ⟨[], [], []⟩
      { ops := [.issueLgkm [10] [] false true, .valuOrMfma [1] [10]], succs := [] }
      CfgReachable.entry rfl
  rcases htr with _ | ⟨_, htr⟩
  rcases htr with _ | ⟨h2, _⟩
  simp [stepSafe, stepLdsSafe, stepNext, ldsReadRegPending] at h2

theorem dsWrite_dsLoad_war_rejected : ¬ CfgSafe rdna3DsWriteDsLoadWarCfg := by
  intro hsafe
  obtain ⟨st', htr⟩ :=
    hsafe 0 ⟨[], [], []⟩
      { ops := [.issueLgkm [10] [] false true, .issueLgkm [1] [10] false false], succs := [] }
      CfgReachable.entry rfl
  rcases htr with _ | ⟨_, htr⟩
  rcases htr with _ | ⟨h2, _⟩
  simp [stepSafe, stepLdsSafe, stepNext, ldsReadRegPending] at h2

theorem dsWrite_globalLoad_disjoint_safe : CfgSafe rdna3DsWriteGlobalLoadDisjointCfg :=
  checkCfgInvariant_sound (inv := [emptyAbs]) (by decide)

/-- Minimal reproduction of RDNA3 real-silicon Hazard #2: issuing 3 SMEM `s_load`s (`s[4:5]`,
`s[6:7]`, `s[8:9]`), waiting only `s_waitcnt lgkmcnt(2)`, and consuming `s4`. Under non-FIFO SMEM
completion, non-zero `lgkmcnt(2)` leaves `s4` pending in `lgkmQueue`. -/
def rdna3SmemNonzeroLgkmcntCfg : SbCfg :=
  [ { ops :=
        [ .issueLgkm [2000] [2004, 2005] false false
        , .issueLgkm [2000] [2006, 2007] false false
        , .issueLgkm [2000] [2008, 2009] false false
        , .waitcnt 63 2
        , .valuOrMfma [2004] [0]
        ]
      succs := [] } ]

/-- Draining all SMEM loads with `s_waitcnt lgkmcnt(0)` certifies `CfgSafe`. -/
def rdna3SmemZeroLgkmcntFixedCfg : SbCfg :=
  [ { ops :=
        [ .issueLgkm [2000] [2004, 2005] false false
        , .issueLgkm [2000] [2006, 2007] false false
        , .issueLgkm [2000] [2008, 2009] false false
        , .waitcnt 63 0
        , .valuOrMfma [2004] [0]
        ]
      succs := [] } ]

theorem smem_nonzero_lgkmcnt_oof_rejected : ¬ CfgSafe rdna3SmemNonzeroLgkmcntCfg := by
  intro hsafe
  obtain ⟨st', htr⟩ :=
    hsafe 0 ⟨[], [], []⟩
      { ops :=
          [ .issueLgkm [2000] [2004, 2005] false false
          , .issueLgkm [2000] [2006, 2007] false false
          , .issueLgkm [2000] [2008, 2009] false false
          , .waitcnt 63 2
          , .valuOrMfma [2004] [0]
          ]
        succs := [] }
      CfgReachable.entry rfl
  rcases htr with _ | ⟨_, htr⟩
  rcases htr with _ | ⟨_, htr⟩
  rcases htr with _ | ⟨_, htr⟩
  rcases htr with _ | ⟨_, htr⟩
  rcases htr with _ | ⟨h5, _⟩
  simp [stepSafe, stepRegSafe, stepNext, waitLgkmQueue, queueHasSmem, pendingHasSmem, anyRegPending, regPendingIn] at h5

theorem smem_zero_lgkmcnt_fixed_safe : CfgSafe rdna3SmemZeroLgkmcntFixedCfg :=
  checkCfgInvariant_sound (inv := [emptyAbs]) (by decide)

/-- Minimal mixed LDS + SMEM queue hazard under out-of-order SMEM completion:
`[ds_write (writesLds := true), s_load s[4:5], s_load s[6:7]]`, followed by
`s_waitcnt lgkmcnt(2)` and `s_barrier`. If the younger SMEM load completes ahead of the older LDS
store, `lgkmcnt(2)` can retire early in hardware while leaving the `ds_write` unretired across the
barrier. Matching LLVM `SIInsertWaitcnts`, any pending SMEM load prevents `lgkmcnt(k > 0)` from
retiring any older LGKM operation. -/
def rdna3MixedLdsSmemNonzeroLgkmcntCfg : SbCfg :=
  [ { ops :=
        [ .issueLgkm [0] [] false true
        , .issueLgkm [2000] [2004, 2005] false false
        , .issueLgkm [2000] [2006, 2007] false false
        , .waitcnt 63 2
        , .sBarrier
        ]
      succs := [] } ]

/-- Draining the mixed LDS + SMEM queue with `s_waitcnt lgkmcnt(0)` satisfies `CfgSafe`. -/
def rdna3MixedLdsSmemZeroLgkmcntFixedCfg : SbCfg :=
  [ { ops :=
        [ .issueLgkm [0] [] false true
        , .issueLgkm [2000] [2004, 2005] false false
        , .issueLgkm [2000] [2006, 2007] false false
        , .waitcnt 63 0
        , .sBarrier
        ]
      succs := [] } ]

theorem mixed_lds_smem_nonzero_lgkmcnt_rejected :
    ¬ CfgSafe rdna3MixedLdsSmemNonzeroLgkmcntCfg := by
  intro hsafe
  obtain ⟨st', htr⟩ :=
    hsafe 0 ⟨[], [], []⟩
      { ops :=
          [ .issueLgkm [0] [] false true
          , .issueLgkm [2000] [2004, 2005] false false
          , .issueLgkm [2000] [2006, 2007] false false
          , .waitcnt 63 2
          , .sBarrier
          ]
        succs := [] }
      CfgReachable.entry rfl
  rcases htr with _ | ⟨_, htr⟩
  rcases htr with _ | ⟨_, htr⟩
  rcases htr with _ | ⟨_, htr⟩
  rcases htr with _ | ⟨_, htr⟩
  rcases htr with _ | ⟨h5, _⟩
  simp [stepSafe, stepLdsSafe, stepNext, waitLgkmQueue, queueHasSmem, pendingHasSmem,
    barrierSafe, ldsWritePending] at h5

theorem mixed_lds_smem_zero_lgkmcnt_fixed_safe :
    CfgSafe rdna3MixedLdsSmemZeroLgkmcntFixedCfg :=
  checkCfgInvariant_sound (inv := [emptyAbs]) (by decide)

end OpLean.AMDGPU
