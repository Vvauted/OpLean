/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.AMDGPU.Scoreboard

/-!
# Control-Flow Graph (CFG) & Loop-Invariant Scoreboard Verification for AMD CDNA3

Extends `RoofLean.AMDGPU.Scoreboard` from straight-line instruction lists to arbitrary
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

namespace RoofLean.AMDGPU

/-! ## Concrete CFG Execution Model -/

/-- Basic block of scoreboard events with successor block indices (`0` is kernel entry). -/
structure BasicBlock where
  ops : List SbOp
  succs : List ℕ
  deriving Repr, DecidableEq

/-- Control-flow graph represented as an indexed array/list of `BasicBlock`s. -/
abbrev SbCfg := List BasicBlock

/-- Concrete multi-path reachability from block `0` and empty hardware queues `⟨[], []⟩`. -/
inductive CfgReachable (cfg : SbCfg) : ℕ → ScoreboardState → Prop where
  | entry : CfgReachable cfg 0 ⟨[], []⟩
  | step {pc succ : ℕ} {bb : BasicBlock} {st : ScoreboardState} :
      CfgReachable cfg pc st →
      cfg[pc]? = some bb →
      succ ∈ bb.succs →
      CfgReachable cfg succ (bb.ops.foldl stepNext st)

/-- Every reachable block execution along every path and loop iteration is hazard-free (`SbTraceSafe`). -/
def CfgSafe (cfg : SbCfg) : Prop :=
  ∀ pc st bb, CfgReachable cfg pc st → cfg[pc]? = some bb → ∃ st', SbTraceSafe st bb.ops st'

/-- Every reachable block execution along every path and loop iteration is register RAW/WAW safe. -/
def CfgRegSafe (cfg : SbCfg) : Prop :=
  ∀ pc st bb, CfgReachable cfg pc st → cfg[pc]? = some bb → ∃ st', SbTraceRegSafe st bb.ops st'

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

/-! ## Newest-First Abstract FIFO Scoreboard Domain -/

/-- Abstract pending hardware queue entry. -/
structure AbsPendingOp where
  writtenRegs : List ℕ
  writesLds : Bool
  writesHbm : Bool
  deriving Repr, DecidableEq

def emptyAbsSlot : AbsPendingOp := ⟨[], false, false⟩

def slotHasReg (r : ℕ) (p : AbsPendingOp) : Bool :=
  p.writtenRegs.any (· == r)

def slotLe (a b : AbsPendingOp) : Bool :=
  a.writtenRegs.all (fun r => slotHasReg r b) &&
    (!a.writesLds || b.writesLds) &&
    (!a.writesHbm || b.writesHbm)

def slotJoin (a b : AbsPendingOp) : AbsPendingOp :=
  { writtenRegs := a.writtenRegs ++ b.writtenRegs.filter (fun r => !slotHasReg r a)
    writesLds := a.writesLds || b.writesLds
    writesHbm := a.writesHbm || b.writesHbm }

def slotConcretizes (p : PendingOp) (a : AbsPendingOp) : Prop :=
  (∀ r, p.writtenRegs.any (· == r) = true → slotHasReg r a = true) ∧
  (p.writesLds = true → a.writesLds = true) ∧
  (p.writesHbm = true → a.writesHbm = true)

lemma slotLe_sound {a b : AbsPendingOp} (hle : slotLe a b = true)
    {p : PendingOp} (hp : slotConcretizes p a) : slotConcretizes p b := by
  unfold slotLe at hle
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true'] at hle
  rcases hle with ⟨⟨hregs, hlds⟩, hhbm⟩
  refine ⟨?_, ?_, ?_⟩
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
    have hah := hp.2.2 hph
    rcases hhbm with ha | hb
    · rw [ha] at hah; cases hah
    · exact hb

/-- Newest-first abstract queue: `front[i]` over-approximates the `(i)`-th newest entry,
while `overflow` over-approximates all older entries beyond `front.length`. -/
structure AbsQueue where
  front : List AbsPendingOp
  overflow : AbsPendingOp
  deriving Repr, DecidableEq

def emptyAbsQueue : AbsQueue := ⟨[], emptyAbsSlot⟩

def queueConcretizes (qOldestFirst : List PendingOp) (aq : AbsQueue) : Prop :=
  ∀ (i : ℕ) (p : PendingOp), qOldestFirst.reverse[i]? = some p →
    slotConcretizes p (aq.front[i]?.getD aq.overflow)

lemma queueConcretizes_empty : queueConcretizes [] emptyAbsQueue := by
  intro i p hi
  simp at hi

def absQueueLeTail (oy ox : AbsPendingOp) : List AbsPendingOp → Bool
  | [] => slotLe ox oy
  | y :: yr => slotLe ox y && absQueueLeTail oy ox yr

def absQueueLeAux (xs ys : List AbsPendingOp) (ox oy : AbsPendingOp) : Bool :=
  match xs with
  | [] => absQueueLeTail oy ox ys
  | x :: xr =>
      match ys with
      | [] => slotLe x oy && absQueueLeAux xr [] ox oy
      | y :: yr => slotLe x y && absQueueLeAux xr yr ox oy

def absQueueLe (a b : AbsQueue) : Bool :=
  absQueueLeAux a.front b.front a.overflow b.overflow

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
  intro i p hi
  exact slotLe_sound (absQueueLeAux_sound a.front b.front a.overflow b.overflow hle i) (hc i p hi)

def absRegPending (r : ℕ) (aq : AbsQueue) : Bool :=
  if aq.front.isEmpty && aq.overflow.writtenRegs.isEmpty then false
  else aq.front.any (slotHasReg r) || slotHasReg r aq.overflow

lemma slotHasReg_nil (r : ℕ) (b1 b2 : Bool) : slotHasReg r ⟨[], b1, b2⟩ = false := rfl

lemma absRegPending_sound {r : ℕ} {q : List PendingOp} {aq : AbsQueue}
    (hpend : regPendingIn r q = true) (hc : queueConcretizes q aq) :
    absRegPending r aq = true := by
  unfold regPendingIn at hpend
  rw [List.any_eq_true] at hpend
  obtain ⟨op, hopmem, hopr⟩ := hpend
  have hoprev : op ∈ q.reverse := List.mem_reverse.mpr hopmem
  obtain ⟨i, hil, hi⟩ := List.mem_iff_getElem.mp hoprev
  have hiopt : q.reverse[i]? = some op := by rw [List.getElem?_eq_getElem hil, hi]
  have hs := (hc i op hiopt).1 r hopr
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

def absLdsPending (aq : AbsQueue) : Bool :=
  aq.front.any (·.writesLds) || aq.overflow.writesLds

lemma absLdsPending_sound {q : List PendingOp} {aq : AbsQueue}
    (hlds : q.any (fun op => op.writesLds) = true) (hc : queueConcretizes q aq) :
    absLdsPending aq = true := by
  rw [List.any_eq_true] at hlds
  obtain ⟨op, hopmem, hoplds⟩ := hlds
  have hoprev : op ∈ q.reverse := List.mem_reverse.mpr hopmem
  obtain ⟨i, hil, hi⟩ := List.mem_iff_getElem.mp hoprev
  have hiopt : q.reverse[i]? = some op := by rw [List.getElem?_eq_getElem hil, hi]
  have hs := (hc i op hiopt).2.1 hoplds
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

def absPushQueue (p : AbsPendingOp) (aq : AbsQueue) : AbsQueue :=
  ⟨p :: aq.front, aq.overflow⟩

lemma absPushQueue_sound {q : List PendingOp} {aq : AbsQueue}
    (hc : queueConcretizes q aq) (wRegs : List ℕ) (wLds wHbm : Bool) :
    queueConcretizes
      (q ++ [{ writtenRegs := wRegs, writesLds := wLds, writesHbm := wHbm }])
      (absPushQueue ⟨wRegs, wLds, wHbm⟩ aq) := by
  intro i p hi
  rw [List.reverse_append] at hi
  simp only [List.reverse_cons, List.reverse_nil, List.nil_append, List.singleton_append] at hi
  cases i with
  | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hi
      subst hi
      exact ⟨fun _ hr => hr, fun hl => hl, fun hh => hh⟩
  | succ k =>
      simp only [List.getElem?_cons_succ] at hi
      exact hc k p hi

def absWaitQueue (k : ℕ) (aq : AbsQueue) : AbsQueue :=
  if k ≤ aq.front.length then ⟨aq.front.take k, emptyAbsSlot⟩ else aq

theorem absWaitQueue_sound (k : ℕ) {q : List PendingOp} {aq : AbsQueue}
    (hc : queueConcretizes q aq) :
    queueConcretizes (q.drop (q.length - k)) (absWaitQueue k aq) := by
  intro i p hi
  rw [reverse_drop_sub_eq_take_reverse, List.getElem?_take] at hi
  split_ifs at hi with hik
  unfold absWaitQueue
  split_ifs with hkle
  · have hiLen : i < aq.front.length := by omega
    have htake : (aq.front.take k)[i]? = some aq.front[i] := by simp [hik, hiLen]
    have horig : aq.front[i]? = some aq.front[i] := by simp [hiLen]
    rw [htake]
    simp only [Option.getD_some]
    have hcon := hc i p hi
    rw [horig] at hcon
    simp only [Option.getD_some] at hcon
    exact hcon
  · exact hc i p hi

/-! ## Abstract Scoreboard Domain and Step/Block Soundness -/

/-- Abstract hardware scoreboard state for multi-path & loop CFG verification. -/
structure AbsScoreboard where
  vm : AbsQueue
  lgkm : AbsQueue
  deriving Repr, DecidableEq

def emptyAbs : AbsScoreboard := ⟨emptyAbsQueue, emptyAbsQueue⟩

def absConcretizes (st : ScoreboardState) (a : AbsScoreboard) : Prop :=
  queueConcretizes st.vmQueue a.vm ∧ queueConcretizes st.lgkmQueue a.lgkm

theorem absConcretizes_empty : absConcretizes ⟨[], []⟩ emptyAbs :=
  ⟨queueConcretizes_empty, queueConcretizes_empty⟩

def absLe (a b : AbsScoreboard) : Bool :=
  absQueueLe a.vm b.vm && absQueueLe a.lgkm b.lgkm

theorem absLe_sound {a b : AbsScoreboard} (hle : absLe a b = true)
    {st : ScoreboardState} (hc : absConcretizes st a) : absConcretizes st b := by
  unfold absLe at hle
  rw [Bool.and_eq_true] at hle
  exact ⟨absQueueLe_sound hle.1 hc.1, absQueueLe_sound hle.2 hc.2⟩

def absAnyRegPending (regs : List ℕ) (a : AbsScoreboard) : Bool :=
  if regs.isEmpty then false
  else if a.vm.front.isEmpty && a.vm.overflow.writtenRegs.isEmpty &&
      a.lgkm.front.isEmpty && a.lgkm.overflow.writtenRegs.isEmpty then false
  else regs.any (fun r => absRegPending r a.vm || absRegPending r a.lgkm)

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
  have habsR : (absRegPending r a.vm || absRegPending r a.lgkm) = true := by
    rw [Bool.or_eq_true] at hrp ⊢
    rcases hrp with hvm | hlg
    · exact Or.inl (absRegPending_sound hvm hc.1)
    · exact Or.inr (absRegPending_sound hlg hc.2)
  have hallFalse :
      ¬ (a.vm.front.isEmpty && a.vm.overflow.writtenRegs.isEmpty &&
         a.lgkm.front.isEmpty && a.lgkm.overflow.writtenRegs.isEmpty) = true := by
    intro ht
    simp only [Bool.and_eq_true] at ht
    rcases ht with ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩
    have hvmF : absRegPending r a.vm = false := by simp [absRegPending, h1, h2]
    have hlgF : absRegPending r a.lgkm = false := by simp [absRegPending, h3, h4]
    rw [hvmF, hlgF] at habsR
    cases habsR
  have hflagF :
      (a.vm.front.isEmpty && a.vm.overflow.writtenRegs.isEmpty &&
       a.lgkm.front.isEmpty && a.lgkm.overflow.writtenRegs.isEmpty) = false :=
    Bool.eq_false_iff.mpr hallFalse
  unfold absAnyRegPending
  simp only [hneRegsB, Bool.false_eq_true, ↓reduceIte, hflagF]
  rw [List.any_eq_true]
  exact ⟨r, hrmem, habsR⟩

def absLdsWritePending (a : AbsScoreboard) : Bool :=
  absLdsPending a.lgkm || absLdsPending a.vm

lemma absLdsWritePending_sound {st : ScoreboardState} {a : AbsScoreboard}
    (hp : ldsWritePending st = true) (hc : absConcretizes st a) :
    absLdsWritePending a = true := by
  unfold ldsWritePending at hp
  unfold absLdsWritePending
  rw [Bool.or_eq_true] at hp ⊢
  rcases hp with hlg | hvm
  · exact Or.inl (absLdsPending_sound hlg hc.2)
  · exact Or.inr (absLdsPending_sound hvm hc.1)

def absStepRegSafe (a : AbsScoreboard) (op : SbOp) : Bool :=
  match op with
  | .issueVm readRegs writeRegs _ =>
      !absAnyRegPending readRegs a && !absAnyRegPending writeRegs a
  | .issueVmLds readRegs =>
      !absAnyRegPending readRegs a
  | .issueLgkm readRegs writeRegs _ _ =>
      !absAnyRegPending readRegs a && !absAnyRegPending writeRegs a
  | .valuOrMfma readRegs writeRegs =>
      !absAnyRegPending readRegs a && !absAnyRegPending writeRegs a
  | .waitcnt _ _ => true
  | .sBarrier => true

def absStepLdsSafe (a : AbsScoreboard) (op : SbOp) : Bool :=
  match op with
  | .issueLgkm _ _ readsLds _ => !(readsLds && absLdsWritePending a)
  | .sBarrier => !absLdsWritePending a
  | _ => true

def absStepSafe (a : AbsScoreboard) (op : SbOp) : Bool :=
  absStepRegSafe a op && absStepLdsSafe a op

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
        have hbad' : anyRegPending w st = true := by simpa using hbad
        have h1 := absAnyRegPending_sound hbad' hc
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
        have hbad' : anyRegPending w st = true := by simpa using hbad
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
  | sBarrier => rfl

theorem absStepLdsSafe_sound {a : AbsScoreboard} {st : ScoreboardState} {op : SbOp}
    (hc : absConcretizes st a) (hs : absStepLdsSafe a op = true) :
    stepLdsSafe st op = true := by
  cases op with
  | issueVm _ _ _ => rfl
  | issueVmLds _ => rfl
  | issueLgkm _ _ rLds _ =>
      unfold absStepLdsSafe at hs
      unfold stepLdsSafe
      cases rLds
      · rfl
      · simp only [Bool.true_and] at hs ⊢
        by_contra hbad
        have hbad' : ldsWritePending st = true := by simpa using hbad
        have h1 := absLdsWritePending_sound hbad' hc
        rw [h1] at hs
        cases hs
  | valuOrMfma _ _ => rfl
  | waitcnt _ _ => rfl
  | sBarrier =>
      unfold absStepLdsSafe at hs
      unfold stepLdsSafe
      by_contra hbad
      have hbad' : ldsWritePending st = true := by simpa using hbad
      have h1 := absLdsWritePending_sound hbad' hc
      rw [h1] at hs
      cases hs

theorem absStepSafe_sound {a : AbsScoreboard} {st : ScoreboardState} {op : SbOp}
    (hc : absConcretizes st a) (hs : absStepSafe a op = true) :
    stepSafe st op = true := by
  unfold absStepSafe at hs
  rw [Bool.and_eq_true] at hs
  unfold stepSafe
  rw [Bool.and_eq_true]
  exact ⟨absStepRegSafe_sound hc hs.1, absStepLdsSafe_sound hc hs.2⟩

def absStepNext (a : AbsScoreboard) (op : SbOp) : AbsScoreboard :=
  match op with
  | .issueVm _ writeRegs wHbm =>
      { a with vm := absPushQueue ⟨writeRegs, false, wHbm⟩ a.vm }
  | .issueVmLds _ =>
      { a with vm := absPushQueue ⟨[], true, false⟩ a.vm }
  | .issueLgkm _ writeRegs _ wLds =>
      { a with lgkm := absPushQueue ⟨writeRegs, wLds, false⟩ a.lgkm }
  | .valuOrMfma _ _ => a
  | .waitcnt vm lgkm =>
      { vm := absWaitQueue vm a.vm
        lgkm := absWaitQueue lgkm a.lgkm }
  | .sBarrier => a

theorem absStepNext_sound {a : AbsScoreboard} {st : ScoreboardState} (op : SbOp)
    (hc : absConcretizes st a) :
    absConcretizes (stepNext st op) (absStepNext a op) := by
  cases op with
  | issueVm r w wHbm =>
      exact ⟨absPushQueue_sound hc.1 w false wHbm, hc.2⟩
  | issueVmLds r =>
      exact ⟨absPushQueue_sound hc.1 [] true false, hc.2⟩
  | issueLgkm r w rLds wLds =>
      exact ⟨hc.1, absPushQueue_sound hc.2 w wLds false⟩
  | valuOrMfma r w => exact hc
  | waitcnt vm lgkm =>
      exact ⟨absWaitQueue_sound vm hc.1, absWaitQueue_sound lgkm hc.2⟩
  | sBarrier => exact hc

def absBlockSafe (a : AbsScoreboard) : List SbOp → Bool
  | [] => true
  | op :: rest => absStepSafe a op && absBlockSafe (absStepNext a op) rest

def absBlockRegSafe (a : AbsScoreboard) : List SbOp → Bool
  | [] => true
  | op :: rest => absStepRegSafe a op && absBlockRegSafe (absStepNext a op) rest

def absRunBlock (a : AbsScoreboard) (ops : List SbOp) : AbsScoreboard :=
  ops.foldl absStepNext a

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

/-! ## Proof-Carrying CFG Invariant Checkers & Global Soundness -/

def checkEdgeSuccs (aOut : AbsScoreboard) (inv : List AbsScoreboard) : List ℕ → Bool
  | [] => true
  | s :: rest =>
      (match inv[s]? with
       | some aSucc => absLe aOut aSucc
       | none => false) && checkEdgeSuccs aOut inv rest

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

def checkBlockInvariant (cfg : SbCfg) (inv : List AbsScoreboard) (pc : ℕ) : Bool :=
  match cfg[pc]?, inv[pc]? with
  | some bb, some aIn =>
      absBlockSafe aIn bb.ops && checkEdgeSuccs (absRunBlock aIn bb.ops) inv bb.succs
  | _, _ => false

def checkBlockRegInvariant (cfg : SbCfg) (inv : List AbsScoreboard) (pc : ℕ) : Bool :=
  match cfg[pc]?, inv[pc]? with
  | some bb, some aIn =>
      absBlockRegSafe aIn bb.ops && checkEdgeSuccs (absRunBlock aIn bb.ops) inv bb.succs
  | _, _ => false

def checkEntryInvariant (cfg : SbCfg) (inv : List AbsScoreboard) : Bool :=
  match cfg[0]?, inv[0]? with
  | none, _ => cfg.isEmpty
  | some _, some a0 => absLe emptyAbs a0
  | some _, none => false

def checkCfgInvariant (cfg : SbCfg) (inv : List AbsScoreboard) : Bool :=
  (inv.length == cfg.length) &&
  checkEntryInvariant cfg inv &&
  (List.range cfg.length).all (checkBlockInvariant cfg inv)

def checkCfgRegInvariant (cfg : SbCfg) (inv : List AbsScoreboard) : Bool :=
  (inv.length == cfg.length) &&
  checkEntryInvariant cfg inv &&
  (List.range cfg.length).all (checkBlockRegInvariant cfg inv)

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
  , { vm := ⟨[⟨[0, 1, 2, 3], false, false⟩], emptyAbsSlot⟩, lgkm := emptyAbsQueue }
  , { vm := ⟨[⟨[0, 1, 2, 3], false, false⟩], emptyAbsSlot⟩, lgkm := emptyAbsQueue }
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
  , { vm := ⟨[⟨[], true, false⟩], emptyAbsSlot⟩, lgkm := emptyAbsQueue }
  , { vm := ⟨[⟨[], true, false⟩], emptyAbsSlot⟩, lgkm := emptyAbsQueue }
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
    hsafe 0 ⟨[], []⟩ { ops := [.issueVmLds [10, 11, 12], .sBarrier], succs := [] }
      CfgReachable.entry rfl
  cases htr with
  | cons h1 hrest =>
      cases hrest with
      | cons h2 _ =>
          simp [stepSafe, stepLdsSafe, stepNext, ldsWritePending] at h2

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
              , { vm := ⟨[⟨[0, 1, 2, 3], false, false⟩], emptyAbsSlot⟩, lgkm := emptyAbsQueue }
              , { vm := ⟨[⟨[0, 1, 2, 3], false, false⟩], emptyAbsSlot⟩, lgkm := emptyAbsQueue }
              ])
      (by decide)
  · exact cdna3_cfg_doublebuf_loop_safe

end RoofLean.AMDGPU
