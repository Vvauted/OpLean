/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Opt.ConstantOpt

/-!
# AMD AMDGPU Hardware Scoreboard (`s_waitcnt vmcnt` / `lgkmcnt`) Formalization

Formalizes the open-source AMD CDNA3 (`gfx942` / MI300X) asynchronous memory scoreboard:
* Explicit FIFO issue queues `vmQueue` (global/buffer/scratch vector memory operations tracked by
  `vmcnt`) and `lgkmQueue` (LDS `ds_read`/`ds_write` and scalar memory operations tracked by
  `lgkmcnt`).
* Exact `s_waitcnt vmcnt(k) lgkmcnt(m)` retirement semantics retaining only the newest `k` global
  and `m` LDS/scalar operations in flight (`List.drop (q.length - cnt)`).
* Decidable hazard checker `checkScoreboard` proved equivalent (`checkScoreboard_iff_sbTraceSafe`)
  to inductive RAW/WAW/LDS-barrier trace safety `SbTraceSafe`.
* Parametric proof (`cdna3_doublebuf_vmcnt1_safe`) that double-buffered `s_waitcnt vmcnt(1)`
  prefetch + `v_mfma` overlap is hazard-free for arbitrary loop trip counts `K : ℕ`, alongside
  exact counterexample `cdna3_bug_vmcnt2_fails` proving `s_waitcnt vmcnt(2)` violates RAW.
-/

@[expose] public section

namespace RoofLean.AMDGPU

/-! ## Hardware FIFO Queues and Operations -/

/-- Entry in an AMDGPU asynchronous completion FIFO (`vmQueue` or `lgkmQueue`). -/
structure PendingOp where
  writtenRegs : List ℕ
  writesLds : Bool
  writesHbm : Bool
  deriving Repr, DecidableEq

/-- Combined in-flight scoreboard state (`vmcnt = vmQueue.length`, `lgkmcnt = lgkmQueue.length`). -/
structure ScoreboardState where
  vmQueue : List PendingOp
  lgkmQueue : List PendingOp
  deriving Repr, DecidableEq

/-- Abstract scoreboard events lowered from `gfx942` native assembly. -/
inductive SbOp where
  | issueVm (readRegs writeRegs : List ℕ) (writesHbm : Bool)
  | issueVmLds (readRegs : List ℕ)
  | issueLgkm (readRegs writeRegs : List ℕ) (readsLds writesLds : Bool)
  | valuOrMfma (readRegs writeRegs : List ℕ)
  | waitcnt (vmcnt lgkmcnt : ℕ)
  | sBarrier
  deriving Repr, DecidableEq

def regPendingIn (r : ℕ) (q : List PendingOp) : Bool :=
  q.any (fun op => op.writtenRegs.any (· == r))

def anyRegPending (regs : List ℕ) (st : ScoreboardState) : Bool :=
  regs.any (fun r => regPendingIn r st.vmQueue || regPendingIn r st.lgkmQueue)

def ldsWritePending (st : ScoreboardState) : Bool :=
  st.lgkmQueue.any (fun op => op.writesLds) || st.vmQueue.any (fun op => op.writesLds)

/-- Local register hazard check: no RAW on read registers and no WAW on destination registers. -/
def stepRegSafe (st : ScoreboardState) (op : SbOp) : Bool :=
  match op with
  | .issueVm readRegs writeRegs _ =>
      !anyRegPending readRegs st && !anyRegPending writeRegs st
  | .issueVmLds readRegs =>
      !anyRegPending readRegs st
  | .issueLgkm readRegs writeRegs _ _ =>
      !anyRegPending readRegs st && !anyRegPending writeRegs st
  | .valuOrMfma readRegs writeRegs =>
      !anyRegPending readRegs st && !anyRegPending writeRegs st
  | .waitcnt _ _ => true
  | .sBarrier => true

/-- Local LDS ordering hazard check: no unread LDS writes (via `ds_write` or `buffer_load ... lds`)
consumed across an unawaited `ds_read`, and all LDS writes drained before `s_barrier`. -/
def stepLdsSafe (st : ScoreboardState) (op : SbOp) : Bool :=
  match op with
  | .issueLgkm _ _ readsLds _ => !(readsLds && ldsWritePending st)
  | .sBarrier => !ldsWritePending st
  | _ => true

/-- Combined local hazard check: register RAW/WAW freedom and LDS synchronization order. -/
def stepSafe (st : ScoreboardState) (op : SbOp) : Bool :=
  stepRegSafe st op && stepLdsSafe st op

/-- Hardware FIFO queue transition on instruction issue or `s_waitcnt vmcnt(vm) lgkmcnt(lgkm)`. -/
def stepNext (st : ScoreboardState) (op : SbOp) : ScoreboardState :=
  match op with
  | .issueVm _ writeRegs wHbm =>
      { st with
        vmQueue := st.vmQueue ++ [{ writtenRegs := writeRegs, writesLds := false, writesHbm := wHbm }] }
  | .issueVmLds _ =>
      { st with
        vmQueue := st.vmQueue ++ [{ writtenRegs := [], writesLds := true, writesHbm := false }] }
  | .issueLgkm _ writeRegs _ wLds =>
      { st with
        lgkmQueue := st.lgkmQueue ++ [{ writtenRegs := writeRegs, writesLds := wLds, writesHbm := false }] }
  | .valuOrMfma _ _ => st
  | .waitcnt vm lgkm =>
      { vmQueue := st.vmQueue.drop (st.vmQueue.length - vm)
        lgkmQueue := st.lgkmQueue.drop (st.lgkmQueue.length - lgkm) }
  | .sBarrier => st

/-! ## Decidable Checker and Propositional Hazard-Free Trace Semantics -/

def checkScoreboardAux (st : ScoreboardState) : List SbOp → Bool
  | [] => true
  | op :: rest => stepSafe st op && checkScoreboardAux (stepNext st op) rest

def checkScoreboard (prog : List SbOp) : Bool :=
  checkScoreboardAux ⟨[], []⟩ prog

def checkScoreboardRegAux (st : ScoreboardState) : List SbOp → Bool
  | [] => true
  | op :: rest => stepRegSafe st op && checkScoreboardRegAux (stepNext st op) rest

def checkScoreboardReg (prog : List SbOp) : Bool :=
  checkScoreboardRegAux ⟨[], []⟩ prog

/-- Inductive hazard-free execution trace over `ScoreboardState`. -/
inductive SbTraceSafe : ScoreboardState → List SbOp → ScoreboardState → Prop where
  | nil (st : ScoreboardState) : SbTraceSafe st [] st
  | cons {st st' : ScoreboardState} {op : SbOp} {rest : List SbOp} :
      stepSafe st op = true →
      SbTraceSafe (stepNext st op) rest st' →
      SbTraceSafe st (op :: rest) st'

/-- Inductive register RAW/WAW hazard-free execution trace over `ScoreboardState`. -/
inductive SbTraceRegSafe : ScoreboardState → List SbOp → ScoreboardState → Prop where
  | nil (st : ScoreboardState) : SbTraceRegSafe st [] st
  | cons {st st' : ScoreboardState} {op : SbOp} {rest : List SbOp} :
      stepRegSafe st op = true →
      SbTraceRegSafe (stepNext st op) rest st' →
      SbTraceRegSafe st (op :: rest) st'

theorem SbTraceSafe.to_regSafe {st st' : ScoreboardState} {prog : List SbOp}
    (h : SbTraceSafe st prog st') : SbTraceRegSafe st prog st' := by
  induction h with
  | nil st0 => exact SbTraceRegSafe.nil st0
  | cons hs _ ih =>
      unfold stepSafe at hs
      rw [Bool.and_eq_true] at hs
      exact SbTraceRegSafe.cons hs.1 ih

lemma checkScoreboardAux_append (st : ScoreboardState) (xs ys : List SbOp)
    (h1 : checkScoreboardAux st xs = true)
    (h2 : checkScoreboardAux (xs.foldl stepNext st) ys = true) :
    checkScoreboardAux st (xs ++ ys) = true := by
  induction xs generalizing st with
  | nil => simpa using h2
  | cons x xs ih =>
      simp only [List.cons_append, checkScoreboardAux, Bool.and_eq_true, List.foldl_cons] at h1 h2 ⊢
      exact ⟨h1.1, ih (stepNext st x) h1.2 h2⟩

theorem checkScoreboardAux_iff (st : ScoreboardState) (prog : List SbOp) :
    checkScoreboardAux st prog = true ↔ ∃ stFinal, SbTraceSafe st prog stFinal := by
  induction prog generalizing st with
  | nil =>
      constructor
      · intro _; exact ⟨st, SbTraceSafe.nil st⟩
      · intro _; rfl
  | cons op rest ih =>
      constructor
      · intro h
        unfold checkScoreboardAux at h
        simp only [Bool.and_eq_true] at h
        obtain ⟨stFinal, hrest⟩ := (ih (stepNext st op)).mp h.2
        exact ⟨stFinal, SbTraceSafe.cons h.1 hrest⟩
      · rintro ⟨stFinal, htr⟩
        cases htr with
        | cons hs hrest =>
            unfold checkScoreboardAux
            simp only [Bool.and_eq_true]
            exact ⟨hs, (ih (stepNext st op)).mpr ⟨stFinal, hrest⟩⟩

/-- Soundness and completeness bridge: `checkScoreboard prog = true` iff `prog` is hazard-free. -/
theorem checkScoreboard_sound (prog : List SbOp)
    (h : checkScoreboard prog = true) :
    ∃ stFinal, SbTraceSafe ⟨[], []⟩ prog stFinal :=
  (checkScoreboardAux_iff ⟨[], []⟩ prog).mp h

theorem checkScoreboard_complete (prog : List SbOp)
    (h : ∃ stFinal, SbTraceSafe ⟨[], []⟩ prog stFinal) :
    checkScoreboard prog = true :=
  (checkScoreboardAux_iff ⟨[], []⟩ prog).mpr h

theorem checkScoreboardRegAux_iff (st : ScoreboardState) (prog : List SbOp) :
    checkScoreboardRegAux st prog = true ↔ ∃ stFinal, SbTraceRegSafe st prog stFinal := by
  induction prog generalizing st with
  | nil =>
      constructor
      · intro _; exact ⟨st, SbTraceRegSafe.nil st⟩
      · intro _; rfl
  | cons op rest ih =>
      constructor
      · intro h
        unfold checkScoreboardRegAux at h
        simp only [Bool.and_eq_true] at h
        obtain ⟨stFinal, hrest⟩ := (ih (stepNext st op)).mp h.2
        exact ⟨stFinal, SbTraceRegSafe.cons h.1 hrest⟩
      · rintro ⟨stFinal, htr⟩
        cases htr with
        | cons hs hrest =>
            unfold checkScoreboardRegAux
            simp only [Bool.and_eq_true]
            exact ⟨hs, (ih (stepNext st op)).mpr ⟨stFinal, hrest⟩⟩

theorem checkScoreboardReg_sound (prog : List SbOp)
    (h : checkScoreboardReg prog = true) :
    ∃ stFinal, SbTraceRegSafe ⟨[], []⟩ prog stFinal :=
  (checkScoreboardRegAux_iff ⟨[], []⟩ prog).mp h

theorem checkScoreboardReg_complete (prog : List SbOp)
    (h : ∃ stFinal, SbTraceRegSafe ⟨[], []⟩ prog stFinal) :
    checkScoreboardReg prog = true :=
  (checkScoreboardRegAux_iff ⟨[], []⟩ prog).mpr h

/-! ## Parametric Double-Buffered `s_waitcnt vmcnt(1)` Pipelining Certification -/

def cdna3Bank0 : List ℕ := [0, 1, 2, 3]
def cdna3Bank1 : List ℕ := [4, 5, 6, 7]
def cdna3Bank (k : ℕ) : List ℕ := if k % 2 = 0 then cdna3Bank0 else cdna3Bank1
def cdna3AddrRegs : List ℕ := [10, 11]
def cdna3AccumRegs : List ℕ := [20, 21, 22, 23]

/-- One steady-state double-buffered iteration: prefetch tile `k+1`, `s_waitcnt vmcnt(1)` to retire
only tile `k` while leaving `k+1` in flight, and run `v_mfma` on tile `k`. -/
def cdna3DoubleBufStep (k : ℕ) : List SbOp :=
  [ .issueVm cdna3AddrRegs (cdna3Bank (k + 1)) false
  , .waitcnt 1 0
  , .valuOrMfma (cdna3Bank k) cdna3AccumRegs ]

def cdna3DoubleBufTail : ℕ → ℕ → List SbOp
  | k, 0 => [.waitcnt 0 0, .valuOrMfma (cdna3Bank k) cdna3AccumRegs]
  | k, n + 1 => cdna3DoubleBufStep k ++ cdna3DoubleBufTail (k + 1) n

/-- Full `K`-step overlapped double-buffered global-load + MFMA schedule. -/
def cdna3DoubleBufProg (K : ℕ) : List SbOp :=
  .issueVm cdna3AddrRegs (cdna3Bank 0) false :: cdna3DoubleBufTail 0 K

private lemma check_doubleBufTail (k n : ℕ) :
    checkScoreboardAux
      { vmQueue := [{ writtenRegs := cdna3Bank k, writesLds := false, writesHbm := false }],
        lgkmQueue := [] }
      (cdna3DoubleBufTail k n) = true := by
  induction n generalizing k with
  | zero =>
      unfold cdna3DoubleBufTail
      rcases Nat.mod_two_eq_zero_or_one k with hk | hk
      · simp [cdna3Bank, hk, cdna3Bank0, cdna3AccumRegs, checkScoreboardAux, stepSafe, stepRegSafe,
          stepLdsSafe, stepNext, anyRegPending, regPendingIn]
      · simp [cdna3Bank, hk, cdna3Bank1, cdna3AccumRegs, checkScoreboardAux, stepSafe, stepRegSafe,
          stepLdsSafe, stepNext, anyRegPending, regPendingIn]
  | succ m ih =>
      unfold cdna3DoubleBufTail
      let st0 : ScoreboardState :=
        { vmQueue := [{ writtenRegs := cdna3Bank k, writesLds := false, writesHbm := false }],
          lgkmQueue := [] }
      apply checkScoreboardAux_append st0 (cdna3DoubleBufStep k) (cdna3DoubleBufTail (k + 1) m)
      · rcases Nat.mod_two_eq_zero_or_one k with hk | hk
        · have hk1 : (k + 1) % 2 = 1 := by omega
          dsimp [st0, cdna3DoubleBufStep, cdna3Bank]
          simp [hk, hk1]
          decide
        · have hk1 : (k + 1) % 2 = 0 := by omega
          dsimp [st0, cdna3DoubleBufStep, cdna3Bank]
          simp [hk, hk1]
          decide
      · have hfold : (cdna3DoubleBufStep k).foldl stepNext st0 =
            { vmQueue := [{ writtenRegs := cdna3Bank (k + 1), writesLds := false, writesHbm := false }],
              lgkmQueue := [] } := by
          rcases Nat.mod_two_eq_zero_or_one k with hk | hk
          · have hk1 : (k + 1) % 2 = 1 := by omega
            simp [st0, cdna3DoubleBufStep, cdna3Bank, hk, hk1, stepNext]
          · have hk1 : (k + 1) % 2 = 0 := by omega
            simp [st0, cdna3DoubleBufStep, cdna3Bank, hk, hk1, stepNext]
        rw [hfold]
        exact ih (k + 1)

/-- Parametric certification: for ALL loop trip counts `K : ℕ`, double-buffered overlapped
`s_waitcnt vmcnt(1)` execution never suffers a RAW, WAW, or pending-queue hazard. -/
theorem cdna3_doublebuf_vmcnt1_safe (K : ℕ) :
    ∃ stFinal, SbTraceSafe ⟨[], []⟩ (cdna3DoubleBufProg K) stFinal := by
  apply checkScoreboard_sound
  unfold checkScoreboard cdna3DoubleBufProg
  unfold checkScoreboardAux
  simp only [Bool.and_eq_true]
  refine ⟨by decide, ?_⟩
  simpa [stepNext, cdna3Bank, cdna3Bank0] using check_doubleBufTail 0 K

/-- Concrete bug witness: replacing `s_waitcnt vmcnt(1)` by `vmcnt(2)` leaves `cdna3Bank0` pending
when `v_mfma` executes, failing `checkScoreboard` and violating `SbTraceSafe`. -/
def cdna3BuggyWait2Prog : List SbOp :=
  [ .issueVm cdna3AddrRegs cdna3Bank0 false
  , .issueVm cdna3AddrRegs cdna3Bank1 false
  , .waitcnt 2 0
  , .valuOrMfma cdna3Bank0 cdna3AccumRegs ]

theorem cdna3_bug_vmcnt2_fails : checkScoreboard cdna3BuggyWait2Prog = false := by
  decide

theorem cdna3_bug_vmcnt2_not_safe :
    ¬ ∃ stFinal, SbTraceSafe ⟨[], []⟩ cdna3BuggyWait2Prog stFinal := by
  intro h
  have htrue := checkScoreboard_complete cdna3BuggyWait2Prog h
  rw [cdna3_bug_vmcnt2_fails] at htrue
  cases htrue

/-- Connects the hazard-free `s_waitcnt vmcnt(1)` schedule to full Max-Plus load-latency hiding
over `T` tiles when `tLoad ≤ tMfma`. -/
theorem cdna3_vmcnt1_hides_latency (T tLoad tMfma : ℕ) (hT : 0 < T) (hdom : tLoad ≤ tMfma) :
    RoofLean.Opt.pipelinedMakespan T tLoad tMfma = tLoad + T * tMfma ∧
    RoofLean.Opt.pipelinedMakespan T tLoad tMfma + (T - 1) * tLoad =
      RoofLean.Opt.serialMakespan T tLoad tMfma := by
  have hfull := RoofLean.Opt.pipelined_full_hiding T tLoad tMfma hT hdom
  refine ⟨hfull, ?_⟩
  rw [hfull]
  unfold RoofLean.Opt.serialMakespan
  have h1 : (T - 1) * tLoad + tLoad = T * tLoad := by
    have hmul : (T - 1) * tLoad + 1 * tLoad = (T - 1 + 1) * tLoad := by rw [← Nat.add_mul]
    rw [Nat.one_mul, Nat.sub_add_cancel hT] at hmul
    exact hmul
  rw [Nat.mul_add]
  omega

end RoofLean.AMDGPU
