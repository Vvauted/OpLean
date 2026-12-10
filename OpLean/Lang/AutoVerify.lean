/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.Verified

/-!
# Automated Low-Level `VerifiedKernel` Discharge & Minimal Sync Synthesis (`OpLean.Lang.AutoVerify`)

Eliminates manual low-level proof engineering whenever a high-level kernel algorithm or tiling
schedule is modified:
1. **`insertAutoSync`**: Computes live abstract scoreboards across `GStmt` constructs (`seq`,
   `ifScalar`, `predSplit`, `forRange`, `pingPong`, `ctaGrid`, `call`) and inserts *minimal*
   `waitVm` / `waitLgkm` / `waitBoth` / `waitVs` waits (preserving asynchronous double-buffered
   prefetches in flight via largest-safe-`k` search), while strictly preserving HBM I/O, bank
   replays, FLOPs, and barriers (`insertAutoSync_preserves_io_flops`).
2. **General Loop/Ping-Pong `GSyncTripleArch` Discharge (`checkSyncAuto` + `checkSyncAuto_sound`)**:
   Automatically infers & verifies branch joins, loop invariants (`forRange`), and 2-phase
   alternating invariants (`pingPong`) with **zero** hand-written invariants.
3. **Computable Sound Checkers for `GLayoutSafe`, `GAbiValid`, `GRealizable` + Diagnostics**:
   `checkLayoutSafeBool_sound`, `checkAbiValidBool_sound`, `checkRealizableBool_sound`, plus
   structured high-level-actionable diagnostics (`diagnoseKernel`).
4. **Zero-Touch Builder (`buildVerifiedKernel`)**: Packages any valid `GKernel` + high-level
   `(SpecProp, specProof)` directly into `OpLean.Lang.VerifiedKernel`.
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

-- ===========================================================================
-- 1. Abstract Scoreboard Join & Minimal Wait Synthesis
-- ===========================================================================

def absQueueJoinFront (xs ys : List AbsPendingOp) : List AbsPendingOp :=
  match xs, ys with
  | [], _ => []
  | _, [] => []
  | x :: xr, y :: yr => slotJoin x y :: absQueueJoinFront xr yr

def absQueueTailOverflow (startIdx : Nat) (xs : List AbsPendingOp) (ov : AbsPendingOp) :
    AbsPendingOp :=
  (xs.drop startIdx).foldl slotJoin ov

/-- Sound over-approximate join on `AbsQueue`. -/
def absQueueJoin (a b : AbsQueue) : AbsQueue :=
  if absQueueLe a b then b
  else if absQueueLe b a then a
  else
    let k := min a.front.length b.front.length
    let front := absQueueJoinFront a.front b.front
    let ov := slotJoin (absQueueTailOverflow k a.front a.overflow)
                       (absQueueTailOverflow k b.front b.overflow)
    ⟨front, ov⟩

/-- Sound over-approximate join on `AbsScoreboard`. -/
def absScoreboardJoin (a b : AbsScoreboard) : AbsScoreboard :=
  if absLe a b then b
  else if absLe b a then a
  else {
    vm := absQueueJoin a.vm b.vm
    lgkm := absQueueJoin a.lgkm b.lgkm
    vs := absQueueJoin a.vs b.vs
  }

def maxSafeKeep (len : Nat) (pred : Nat → Bool) : Option Nat :=
  let rec go (rem : Nat) : Option Nat :=
    match rem with
    | 0 => if pred 0 then some 0 else none
    | k + 1 => if pred (k + 1) then some (k + 1) else go k
  go len

def absLgkmSgprPending (regs : List Nat) (a : AbsScoreboard) : Bool :=
  regs.any (fun r => r ≥ 2000 && absRegPending r a.lgkm)

def absSmemPending (a : AbsScoreboard) : Bool :=
  a.lgkm.front.any (fun p => p.writtenRegs.any (· ≥ 2000)) ||
  a.lgkm.overflow.writtenRegs.any (· ≥ 2000)

def sbOpAllRegs : SbOp → List Nat
  | .issueVm rs ws _ | .issueLgkm rs ws _ _ | .valuOrMfma rs ws => rs ++ ws
  | .issueVmLds rs | .issueVs rs => rs
  | .waitcnt _ _ | .waitVscnt _ | .sBarrier => []

/-- Finds minimal wait statement (largest remaining queue depth `k`) making `absStepSafe` true.
Search order: `vscnt` alone, `vmcnt` alone, `lgkmcnt` alone, `vmcnt`+`lgkmcnt`, then `vscnt(0)`
together with `lgkmcnt` alone or with `vmcnt`+`lgkmcnt`, and finally a full drain. Before an
`s_barrier` (`absBarrierSafe`) this yields `lgkmcnt(0)`, `vscnt(0)` if a store is pending in `vs`,
and the largest `vmcnt` retiring every pending `vm` store / LDS-DMA, keeping pending global loads
in flight across the barrier. -/
def minimalWaitForOp (sb : AbsScoreboard) (op : SbOp) : GStmt × AbsScoreboard :=
  if absStepSafe sb op then
    (.skip, sb)
  else
    let vmLen := sb.vm.front.length
    let lgLen := sb.lgkm.front.length
    let vsLen := sb.vs.front.length
    match maxSafeKeep vsLen (fun k =>
      absStepSafe { sb with vs := absWaitQueue k sb.vs } op) with
    | some k =>
        (.waitVs k, { sb with vs := absWaitQueue k sb.vs })
    | none =>
        match maxSafeKeep vmLen (fun k =>
          absStepSafe { sb with vm := absWaitQueue k sb.vm } op) with
        | some k =>
            (.waitVm k, { sb with vm := absWaitQueue k sb.vm })
        | none =>
            match maxSafeKeep lgLen (fun k =>
              absStepSafe { sb with lgkm := absWaitLgkmQueue k sb.lgkm } op) with
            | some k =>
                (.waitLgkm k, { sb with lgkm := absWaitLgkmQueue k sb.lgkm })
            | none =>
                let tryBoth := (List.range (vmLen + 1)).reverse.findSome? fun vk =>
                  let sb1 := { sb with vm := absWaitQueue vk sb.vm }
                  (maxSafeKeep lgLen (fun lk =>
                    absStepSafe { sb1 with lgkm := absWaitLgkmQueue lk sb.lgkm } op)).map fun lk =>
                      (vk, lk)
                match tryBoth with
                | some (vk, lk) =>
                    (.waitBoth vk lk,
                      { sb with vm := absWaitQueue vk sb.vm, lgkm := absWaitLgkmQueue lk sb.lgkm })
                | none =>
                    let sbV := { sb with vs := absWaitQueue 0 sb.vs }
                    match maxSafeKeep lgLen (fun lk =>
                      absStepSafe { sbV with lgkm := absWaitLgkmQueue lk sb.lgkm } op) with
                    | some lk =>
                        (.seq (.waitLgkm lk) (.waitVs 0),
                          { sbV with lgkm := absWaitLgkmQueue lk sb.lgkm })
                    | none =>
                        let tryAll := (List.range (vmLen + 1)).reverse.findSome? fun vk =>
                          let sb1 := { sbV with vm := absWaitQueue vk sb.vm }
                          (maxSafeKeep lgLen (fun lk =>
                            absStepSafe { sb1 with lgkm := absWaitLgkmQueue lk sb.lgkm } op)).map
                              fun lk => (vk, lk)
                        match tryAll with
                        | some (vk, lk) =>
                            (.seq (.waitBoth vk lk) (.waitVs 0),
                              { sbV with vm := absWaitQueue vk sb.vm,
                                         lgkm := absWaitLgkmQueue lk sb.lgkm })
                        | none =>
                            let waitStmt : GStmt :=
                              if vsLen > 0 then .seq (.waitBoth 0 0) (.waitVs 0)
                              else .waitBoth 0 0
                            (waitStmt, emptyAbs)

def drainAllWait (sb : AbsScoreboard) : GStmt × AbsScoreboard :=
  let needVm := !absQueueIsEmpty sb.vm
  let needLg := !absQueueIsEmpty sb.lgkm
  let needVs := !absQueueIsEmpty sb.vs
  let s1 : GStmt :=
    if needVm && needLg then .waitBoth 0 0
    else if needVm then .waitVm 0
    else if needLg then .waitLgkm 0
    else .skip
  let sFull : GStmt :=
    if needVs then
      if s1 == .skip then .waitVs 0 else .seq s1 (.waitVs 0)
    else s1
  (sFull, emptyAbs)

def drainIfPending (regs : List Nat) (sb : AbsScoreboard) : GStmt × AbsScoreboard :=
  if absAnyRegPending regs sb then drainAllWait sb else (.skip, sb)

def wrapSeq (a b : GStmt) : GStmt :=
  match a, b with
  | .skip, x => x
  | x, .skip => x
  | x, y => .seq x y

def pingPongBackEdgeWait (inv0Next inv0' : AbsScoreboard) : GStmt :=
  if absLe inv0Next inv0' then .skip
  else
    match maxSafeKeep inv0Next.vm.front.length (fun vk =>
      absLe { inv0Next with vm := absWaitQueue vk inv0Next.vm, lgkm := emptyAbsQueue } inv0') with
    | some vk =>
        if absQueueIsEmpty inv0Next.lgkm then .waitVm vk else .waitBoth vk 0
    | none => (drainAllWait inv0Next).1

/-- Automatically inserts minimal `waitVm`/`waitLgkm`/`waitBoth`/`waitVs` statements across
`GStmt` (including branches, `forRange`, and double-buffered `pingPong` loops). -/
def insertAutoSyncAux (arch : String) (sb : AbsScoreboard) : GStmt → GStmt × AbsScoreboard
  | .skip => (.skip, sb)
  | .comment t => (.comment t, sb)
  | .seq s₁ s₂ =>
      let (r₁, sb1) := insertAutoSyncAux arch sb s₁
      let (r₂, sb2) := insertAutoSyncAux arch sb1 s₂
      (wrapSeq r₁ r₂, sb2)
  | .ctaGrid tag n waves body =>
      let (rb, sb1) := insertAutoSyncAux arch sb body
      (.ctaGrid tag n waves rb, sb1)
  | .call nm body =>
      let (rb, sb1) := insertAutoSyncAux arch sb body
      (.call nm rb, sb1)
  | .ifScalar tag cond t e =>
      let (wc, sb0) := drainIfPending [2000 + cond] sb
      let (rt, sbt) := insertAutoSyncAux arch sb0 t
      let (re, sbe) := insertAutoSyncAux arch sb0 e
      (wrapSeq wc (.ifScalar tag cond rt re), absScoreboardJoin sbt sbe)
  | .predSplit tag cond t e =>
      let (wc, sb0) := drainIfPending [2000 + cond] sb
      let (rt, sbt) := insertAutoSyncAux arch sb0 t
      let (re, sbe) := insertAutoSyncAux arch sb0 e
      (wrapSeq wc (.predSplit tag cond rt re), absScoreboardJoin sbt sbe)
  | .forRange tag iter lim trips body =>
      let (wEntry, sbEntry) := drainAllWait sb
      let (rb, sbBody) := insertAutoSyncAux arch sbEntry body
      let (wBack, _) := drainAllWait sbBody
      (wrapSeq wEntry (.forRange tag iter lim trips (wrapSeq rb wBack)), sbEntry)
  | .pingPong tag iter lim halfTrips prolog phase0 phase1 epilog =>
      let (rp, inv0) := insertAutoSyncAux arch sb prolog
      let (wc0, inv0') := drainIfPending [2000 + iter, 2000 + lim] inv0
      let (rp0, inv1) := insertAutoSyncAux arch inv0' phase0
      let (wc1, inv1') := drainIfPending [2000 + iter] inv1
      let (rp1, inv0Next) := insertAutoSyncAux arch inv1' phase1
      let wBack := pingPongBackEdgeWait inv0Next inv0'
      let (re, sbEnd) := insertAutoSyncAux arch inv0' epilog
      (.pingPong tag iter lim halfTrips (wrapSeq rp wc0) (wrapSeq rp0 wc1) (wrapSeq rp1 wBack) re, sbEnd)
  | s =>
      match s.atomicSbOpFor? arch with
      | some op =>
          let (w, sb1) := minimalWaitForOp sb op
          (wrapSeq w s, absStepNext sb1 op)
      | none => (s, sb)

/-- Synthesizes minimal synchronization waits starting from `emptyAbs`, draining residual async
stores before kernel exit if needed. -/
def insertAutoSync (arch : String) (s : GStmt) : GStmt :=
  let (s1, sbEnd) := insertAutoSyncAux arch emptyAbs s
  let (wEnd, _) := drainAllWait sbEnd
  wrapSeq s1 wEnd

-- ===========================================================================
-- 2. Preservation of HBM I/O, Bank Replays, FLOPs & Barriers under `insertAutoSync`
-- ===========================================================================

/-- Equivalence of computational & memory cost fields (ignores only `waitcnt` latency `span`). -/
def IoFlopsBarrierEq (c₁ c₂ : HardwareCost) : Prop :=
  c₁.hbmReadElems = c₂.hbmReadElems ∧
  c₁.hbmWriteElems = c₂.hbmWriteElems ∧
  c₁.hbmTransactions = c₂.hbmTransactions ∧
  c₁.smemExtraReplays = c₂.smemExtraReplays ∧
  c₁.flops = c₂.flops ∧
  c₁.syncBarriers = c₂.syncBarriers

private lemma IoFlopsBarrierEq_refl (c : HardwareCost) : IoFlopsBarrierEq c c :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

private lemma IoFlopsBarrierEq_seq {a₁ a₂ b₁ b₂ : HardwareCost}
    (ha : IoFlopsBarrierEq a₁ a₂) (hb : IoFlopsBarrierEq b₁ b₂) :
    IoFlopsBarrierEq (HardwareCost.seq a₁ b₁) (HardwareCost.seq a₂ b₂) := by
  rcases ha with ⟨a1, a2, a3, a4, a5, a6⟩
  rcases hb with ⟨b1, b2, b3, b4, b5, b6⟩
  simp [IoFlopsBarrierEq, HardwareCost.seq, a1, a2, a3, a4, a5, a6, b1, b2, b3, b4, b5, b6]

private lemma IoFlopsBarrierEq_maxCost {a₁ a₂ b₁ b₂ : HardwareCost}
    (ha : IoFlopsBarrierEq a₁ a₂) (hb : IoFlopsBarrierEq b₁ b₂) :
    IoFlopsBarrierEq (HardwareCost.maxCost a₁ b₁) (HardwareCost.maxCost a₂ b₂) := by
  rcases ha with ⟨a1, a2, a3, a4, a5, a6⟩
  rcases hb with ⟨b1, b2, b3, b4, b5, b6⟩
  simp [IoFlopsBarrierEq, HardwareCost.maxCost, a1, a2, a3, a4, a5, a6, b1, b2, b3, b4, b5, b6]

private lemma IoFlopsBarrierEq_repeatN (k : ℕ) {a₁ a₂ : HardwareCost}
    (ha : IoFlopsBarrierEq a₁ a₂) :
    IoFlopsBarrierEq (HardwareCost.repeatN k a₁) (HardwareCost.repeatN k a₂) := by
  rcases ha with ⟨a1, a2, a3, a4, a5, a6⟩
  simp [IoFlopsBarrierEq, HardwareCost.repeatN, a1, a2, a3, a4, a5, a6]

private lemma IoFlopsBarrierEq_parN (k : ℕ) {a₁ a₂ : HardwareCost}
    (ha : IoFlopsBarrierEq a₁ a₂) :
    IoFlopsBarrierEq (HardwareCost.parN k a₁) (HardwareCost.parN k a₂) := by
  rcases ha with ⟨a1, a2, a3, a4, a5, a6⟩
  simp [IoFlopsBarrierEq, HardwareCost.parN, a1, a2, a3, a4, a5, a6]

def isWaitOnlyStmt : GStmt → Bool
  | .skip | .waitVm _ | .waitLgkm _ | .waitBoth _ _ | .waitVs _ => true
  | .seq a b => isWaitOnlyStmt a && isWaitOnlyStmt b
  | _ => false

private lemma isWaitOnlyStmt_zeroCost (env : String → ℕ) (w : GStmt)
    (hw : isWaitOnlyStmt w = true) :
    stmtCost env w = HardwareCost.zero := by
  induction w with
  | skip | waitVm _ | waitLgkm _ | waitBoth _ _ | waitVs _ => rfl
  | seq a b iha ihb =>
      simp only [isWaitOnlyStmt, Bool.and_eq_true] at hw
      simp [stmtCost, iha hw.1, ihb hw.2, HardwareCost.seq, HardwareCost.zero]
  | _ => simp [isWaitOnlyStmt] at hw

private lemma seq_zero_left (c : HardwareCost) : HardwareCost.seq HardwareCost.zero c = c := by
  cases c; simp [HardwareCost.seq, HardwareCost.zero]

private lemma seq_zero_right (c : HardwareCost) : HardwareCost.seq c HardwareCost.zero = c := by
  cases c; simp [HardwareCost.seq, HardwareCost.zero]

private lemma stmtCost_wrapSeq_eq (env : String → ℕ) (a b : GStmt) :
    stmtCost env (wrapSeq a b) = HardwareCost.seq (stmtCost env a) (stmtCost env b) := by
  cases a <;> cases b <;>
    simp only [wrapSeq, stmtCost, seq_zero_left, seq_zero_right]

theorem minimalWaitForOp_isWait (sb : AbsScoreboard) (op : SbOp) :
    isWaitOnlyStmt (minimalWaitForOp sb op).1 = true := by
  unfold minimalWaitForOp
  dsimp only
  repeat (first | rfl | dsimp only | split)

theorem drainAllWait_isWait (sb : AbsScoreboard) :
    isWaitOnlyStmt (drainAllWait sb).1 = true := by
  unfold drainAllWait
  dsimp only
  cases absQueueIsEmpty sb.vm <;> cases absQueueIsEmpty sb.lgkm <;>
    cases absQueueIsEmpty sb.vs <;> rfl

theorem drainIfPending_isWait (regs : List Nat) (sb : AbsScoreboard) :
    isWaitOnlyStmt (drainIfPending regs sb).1 = true := by
  unfold drainIfPending
  split
  · exact drainAllWait_isWait sb
  · rfl

theorem pingPongBackEdgeWait_isWait (a b : AbsScoreboard) :
    isWaitOnlyStmt (pingPongBackEdgeWait a b) = true := by
  unfold pingPongBackEdgeWait
  split
  · rfl
  · cases maxSafeKeep a.vm.front.length _
    · exact drainAllWait_isWait a
    · dsimp only; split <;> rfl

private theorem insertAutoSyncAux_preserves_io_flops (arch : String) (env : String → ℕ)
    (s : GStmt) (sb : AbsScoreboard) :
    IoFlopsBarrierEq (stmtCost env (insertAutoSyncAux arch sb s).1) (stmtCost env s) := by
  induction s generalizing sb with
  | skip | comment _ =>
      exact IoFlopsBarrierEq_refl _
  | seq s₁ s₂ ih1 ih2 =>
      dsimp only [insertAutoSyncAux]
      rw [stmtCost_wrapSeq_eq]
      exact IoFlopsBarrierEq_seq (ih1 sb) (ih2 (insertAutoSyncAux arch sb s₁).2)
  | ctaGrid tag n waves body ih =>
      dsimp only [insertAutoSyncAux, stmtCost]
      exact IoFlopsBarrierEq_parN _ (IoFlopsBarrierEq_parN _ (ih sb))
  | call nm body ih =>
      exact ih sb
  | ifScalar tag cond t e iht ihe =>
      dsimp only [insertAutoSyncAux]
      rw [stmtCost_wrapSeq_eq, isWaitOnlyStmt_zeroCost _ _ (drainIfPending_isWait _ _), seq_zero_left]
      exact IoFlopsBarrierEq_maxCost (iht _) (ihe _)
  | predSplit tag cond t e iht ihe =>
      dsimp only [insertAutoSyncAux]
      rw [stmtCost_wrapSeq_eq, isWaitOnlyStmt_zeroCost _ _ (drainIfPending_isWait _ _), seq_zero_left]
      exact IoFlopsBarrierEq_maxCost (iht _) (ihe _)
  | forRange tag iter lim trips body ih =>
      dsimp only [insertAutoSyncAux]
      rw [stmtCost_wrapSeq_eq, isWaitOnlyStmt_zeroCost _ _ (drainAllWait_isWait _), seq_zero_left]
      dsimp only [stmtCost]
      apply IoFlopsBarrierEq_repeatN
      rw [stmtCost_wrapSeq_eq, isWaitOnlyStmt_zeroCost _ _ (drainAllWait_isWait _), seq_zero_right]
      exact ih _
  | pingPong tag iter lim halfTrips p p0 p1 e ihp ih0 ih1 ihe =>
      dsimp only [insertAutoSyncAux, stmtCost]
      refine IoFlopsBarrierEq_seq ?_ (IoFlopsBarrierEq_seq (IoFlopsBarrierEq_repeatN _ (IoFlopsBarrierEq_seq ?_ ?_)) ?_)
      · rw [stmtCost_wrapSeq_eq, isWaitOnlyStmt_zeroCost _ _ (drainIfPending_isWait _ _), seq_zero_right]
        exact ihp sb
      · rw [stmtCost_wrapSeq_eq, isWaitOnlyStmt_zeroCost _ _ (drainIfPending_isWait _ _), seq_zero_right]
        exact ih0 _
      · rw [stmtCost_wrapSeq_eq, isWaitOnlyStmt_zeroCost _ _ (pingPongBackEdgeWait_isWait _ _), seq_zero_right]
        exact ih1 _
      · exact ihe _
  | _ =>
      dsimp only [insertAutoSyncAux]
      first
      | exact IoFlopsBarrierEq_refl _
      | (split
         · rw [stmtCost_wrapSeq_eq, isWaitOnlyStmt_zeroCost _ _ (minimalWaitForOp_isWait _ _), seq_zero_left]
           exact IoFlopsBarrierEq_refl _
         · exact IoFlopsBarrierEq_refl _)

/-- **Zero-Overhead Cost Preservation**: Automatic wait insertion adds ZERO HBM reads/writes/transactions,
ZERO LDS bank replays, ZERO FLOPs, and ZERO barriers. -/
theorem insertAutoSync_preserves_io_flops (arch : String) (env : String → ℕ) (s : GStmt) :
    IoFlopsBarrierEq (stmtCost env (insertAutoSync arch s)) (stmtCost env s) := by
  unfold insertAutoSync
  rw [stmtCost_wrapSeq_eq, isWaitOnlyStmt_zeroCost _ _ (drainAllWait_isWait _), seq_zero_right]
  exact insertAutoSyncAux_preserves_io_flops arch env s emptyAbs

-- ===========================================================================
-- 3. General Sound Computable Checker for `GSyncTripleArch` (0 User Invariants)
-- ===========================================================================

def findLoopInvAux (iter lim : Nat) (pre : AbsScoreboard)
    (stepBody : AbsScoreboard → Option AbsScoreboard) :
    Nat → AbsScoreboard → Option AbsScoreboard
  | 0, _ => none
  | fuel + 1, curInv =>
      if absAnyRegPending [2000 + iter] curInv || absAnyRegPending [2000 + lim] curInv then
        none
      else
        match stepBody curInv with
        | none => none
        | some bodyPost =>
            if absLe pre curInv && absLe bodyPost curInv then
              some curInv
            else
              findLoopInvAux iter lim pre stepBody fuel (absScoreboardJoin curInv bodyPost)

def findPingPongInvs (iter lim : Nat)
    (step0 step1 : AbsScoreboard → Option AbsScoreboard) :
    Nat → AbsScoreboard → Option (AbsScoreboard × AbsScoreboard)
  | 0, _ => none
  | fuel + 1, cur0 =>
      if absAnyRegPending [2000 + iter] cur0 || absAnyRegPending [2000 + lim] cur0 then
        none
      else
        match step0 cur0 with
        | none => none
        | some out1 =>
            if absAnyRegPending [2000 + iter] out1 then none
            else
              match step1 out1 with
              | none => none
              | some out0 =>
                  if absLe out0 cur0 then
                    some (cur0, out1)
                  else
                    findPingPongInvs iter lim step0 step1 fuel (absScoreboardJoin cur0 out0)

def checkAtomicSync (arch : String) (pre : AbsScoreboard) (s : GStmt) : Option AbsScoreboard :=
  match s.atomicSbOpFor? arch with
  | some op => if absStepSafe pre op then some (absStepNext pre op) else none
  | none => none

private theorem checkAtomicSync_sound (arch : String) (pre post : AbsScoreboard) (s : GStmt)
    (h : checkAtomicSync arch pre s = some post) :
    GSyncTripleArch arch pre s post := by
  unfold checkAtomicSync at h
  cases hop : s.atomicSbOpFor? arch with
  | none => simp [hop] at h
  | some op =>
      simp only [hop] at h
      split at h
      · rename_i hsafe
        injection h with hp; subst hp
        exact .atomic pre s op hop hsafe
      · contradiction

/-- General recursive computable synchronization verifier inferring all branch joins,
`forRange` invariants, and 2-phase `pingPong` invariants automatically. -/
def checkSyncAuto (arch : String) (pre : AbsScoreboard) : GStmt → Option AbsScoreboard
  | .skip => some pre
  | .comment _ => some pre
  | .seq s₁ s₂ =>
      match checkSyncAuto arch pre s₁ with
      | some mid => checkSyncAuto arch mid s₂
      | none => none
  | .ctaGrid _ _ _ body => checkSyncAuto arch pre body
  | .call _ body => checkSyncAuto arch pre body
  | .ifScalar _ cond t e =>
      if absAnyRegPending [2000 + cond] pre then none
      else
        match checkSyncAuto arch pre t, checkSyncAuto arch pre e with
        | some tp, some ep =>
            let j := absScoreboardJoin tp ep
            if absLe tp j && absLe ep j then some j else none
        | _, _ => none
  | .predSplit _ cond t e =>
      if absAnyRegPending [2000 + cond] pre then none
      else
        match checkSyncAuto arch pre t, checkSyncAuto arch pre e with
        | some tp, some ep =>
            let j := absScoreboardJoin tp ep
            if absLe tp j && absLe ep j then some j else none
        | _, _ => none
  | .forRange _ iter lim _ body =>
      match findLoopInvAux iter lim pre (fun inv => checkSyncAuto arch inv body) 6 pre with
      | none => none
      | some inv =>
          if absLe pre inv &&
             !absAnyRegPending [2000 + iter] inv &&
             !absAnyRegPending [2000 + lim] inv then
            match checkSyncAuto arch inv body with
            | some bodyPost => if absLe bodyPost inv then some inv else none
            | none => none
          else none
  | .pingPong _ iter lim _ prolog p0 p1 epilog =>
      match checkSyncAuto arch pre prolog with
      | none => none
      | some preInv0 =>
          match findPingPongInvs iter lim (fun s0 => checkSyncAuto arch s0 p0) (fun s1 => checkSyncAuto arch s1 p1) 6 preInv0 with
          | none => none
          | some (inv0, inv1) =>
              if absLe preInv0 inv0 &&
                 !absAnyRegPending [2000 + iter] inv0 &&
                 !absAnyRegPending [2000 + lim] inv0 &&
                 !absAnyRegPending [2000 + iter] inv1 then
                match checkSyncAuto arch inv0 p0, checkSyncAuto arch inv1 p1, checkSyncAuto arch inv0 epilog with
                | some out1, some out0, some post =>
                    if absLe out1 inv1 && absLe out0 inv0 then some post else none
                | _, _, _ => none
              else none
  | s => checkAtomicSync arch pre s

/-- **Machine-Checked Soundness of `checkSyncAuto`**:
Any `checkSyncAuto arch pre s = some post` result yields a full inductive `GSyncTripleArch`
proof across branches and unbounded loops without manual invariants! -/
theorem checkSyncAuto_sound (arch : String) (pre post : AbsScoreboard) (s : GStmt)
    (h : checkSyncAuto arch pre s = some post) :
    GSyncTripleArch arch pre s post := by
  induction s generalizing pre post with
  | skip =>
      simp only [checkSyncAuto, Option.some.injEq] at h
      subst h; exact .skip pre
  | comment tag =>
      simp only [checkSyncAuto, Option.some.injEq] at h
      subst h; exact .comment pre tag
  | seq s₁ s₂ ih1 ih2 =>
      unfold checkSyncAuto at h
      cases h1 : checkSyncAuto arch pre s₁ with
      | none => simp [h1] at h
      | some mid =>
          simp only [h1] at h
          exact .seq (ih1 pre mid h1) (ih2 mid post h)
  | ctaGrid tag n w body ih =>
      unfold checkSyncAuto at h
      exact .ctaGrid (ih pre post h)
  | call nm body ih =>
      unfold checkSyncAuto at h
      exact .call (ih pre post h)
  | ifScalar tag cond t e iht ihe =>
      unfold checkSyncAuto at h
      cases hc : absAnyRegPending [2000 + cond] pre
      · simp only [hc, Bool.false_eq_true, ↓reduceIte] at h
        cases ht : checkSyncAuto arch pre t with
        | none => simp [ht] at h
        | some tp =>
            cases he : checkSyncAuto arch pre e with
            | none => simp [ht, he] at h
            | some ep =>
                simp only [ht, he, Bool.and_eq_true] at h
                split at h
                · rename_i hle
                  injection h with hp; subst hp
                  exact .ifScalar hc (iht pre tp ht) (ihe pre ep he) hle.1 hle.2
                · contradiction
      · simp [hc] at h
  | predSplit tag cond t e iht ihe =>
      unfold checkSyncAuto at h
      cases hc : absAnyRegPending [2000 + cond] pre
      · simp only [hc, Bool.false_eq_true, ↓reduceIte] at h
        cases ht : checkSyncAuto arch pre t with
        | none => simp [ht] at h
        | some tp =>
            cases he : checkSyncAuto arch pre e with
            | none => simp [ht, he] at h
            | some ep =>
                simp only [ht, he, Bool.and_eq_true] at h
                split at h
                · rename_i hle
                  injection h with hp; subst hp
                  exact .predSplit hc (iht pre tp ht) (ihe pre ep he) hle.1 hle.2
                · contradiction
      · simp [hc] at h
  | forRange tag iter lim trips body ih =>
      unfold checkSyncAuto at h
      cases hf : findLoopInvAux iter lim pre (fun inv => checkSyncAuto arch inv body) 6 pre with
      | none => simp [hf] at h
      | some inv =>
          simp only [hf] at h
          split at h
          · rename_i hguards
            simp only [Bool.and_eq_true, Bool.not_eq_true'] at hguards
            rcases hguards with ⟨⟨hpre, hiter⟩, hlim⟩
            cases hb : checkSyncAuto arch inv body with
            | none => simp [hb] at h
            | some bodyPost =>
                simp only [hb] at h
                split at h
                · rename_i hbLe
                  injection h with hp; subst hp
                  exact .forRange hpre hiter hlim
                    (.conseq (absLe_refl inv) (ih inv bodyPost hb) hbLe)
                    (absLe_refl inv)
                · contradiction
          · contradiction
  | pingPong tag iter lim halfTrips p p0 p1 e ihp ih0 ih1 ihe =>
      unfold checkSyncAuto at h
      cases hp : checkSyncAuto arch pre p with
      | none => simp [hp] at h
      | some preInv0 =>
          simp only [hp] at h
          cases hpp : findPingPongInvs iter lim (fun s0 => checkSyncAuto arch s0 p0) (fun s1 => checkSyncAuto arch s1 p1) 6 preInv0 with
          | none => simp [hpp] at h
          | some pair =>
              rcases pair with ⟨inv0, inv1⟩
              simp only [hpp] at h
              split at h
              · rename_i hguards
                simp only [Bool.and_eq_true, Bool.not_eq_true'] at hguards
                rcases hguards with ⟨⟨⟨hle0, hit0⟩, hlm0⟩, hit1⟩
                cases ho1 : checkSyncAuto arch inv0 p0 with
                | none => simp [ho1] at h
                | some out1 =>
                    cases ho0 : checkSyncAuto arch inv1 p1 with
                    | none => simp [ho1, ho0] at h
                    | some out0 =>
                        cases hep : checkSyncAuto arch inv0 e with
                        | none => simp [ho1, ho0, hep] at h
                        | some epPost =>
                            simp only [ho1, ho0, hep, Bool.and_eq_true] at h
                            split at h
                            · rename_i hback
                              injection h with hEq; subst hEq
                              exact .pingPong
                                (.conseq (absLe_refl pre) (ihp pre preInv0 hp) hle0)
                                hit0 hlm0 hit1
                                (.conseq (absLe_refl inv0) (ih0 inv0 out1 ho1) hback.1)
                                (.conseq (absLe_refl inv1) (ih1 inv1 out0 ho0) hback.2)
                                (ihe inv0 epPost hep)
                            · contradiction
              · contradiction
  | _ => unfold checkSyncAuto at h; exact checkAtomicSync_sound arch pre post _ h

-- ===========================================================================
-- 4. Computable Sound Checkers for `GLayoutSafe`, `GAbiValid`, `GRealizable`
-- ===========================================================================

def isValidValuSrcBool : GValuSrc → Bool
  | .reg r =>
      match r.kind with
      | .sgpr => r.base ≤ 101 && r.count == 1
      | .vgpr => r.base < 256 && r.count == 1
      | .agpr => false
  | .imm k => k ≤ 64

private lemma isValidValuSrcBool_sound (v : GValuSrc) :
    isValidValuSrcBool v = true → isValidValuSrc v := by
  intro h
  cases v with
  | reg r =>
      cases hk : r.kind <;> simp [isValidValuSrcBool, isValidValuSrc, hk] at h ⊢ <;> exact h
  | imm k => simpa [isValidValuSrcBool, isValidValuSrc] using h

def allValidValuSrcsBool : List GValuSrc → Bool
  | [] => true
  | s :: rest => isValidValuSrcBool s && allValidValuSrcsBool rest

private lemma allValidValuSrcsBool_sound (xs : List GValuSrc) :
    allValidValuSrcsBool xs = true → allValidValuSrcs xs := by
  induction xs with
  | nil => intro _; exact trivial
  | cons x xs ih =>
      intro h
      simp only [allValidValuSrcsBool, Bool.and_eq_true] at h
      exact ⟨isValidValuSrcBool_sound x h.1, ih h.2⟩

def isVgprSrcBool : GValuSrc → Bool
  | .reg r => r.kind == .vgpr && r.base < 256 && r.count == 1
  | .imm _ => false

private lemma isVgprSrcBool_sound (v : GValuSrc) :
    isVgprSrcBool v = true → isVgprSrc v := by
  intro h
  cases v with
  | reg r =>
      cases hk : r.kind <;> simp [isVgprSrcBool, isVgprSrc, hk] at h ⊢
      exact h
  | imm _ => simp [isVgprSrcBool] at h

/-- Executable boolean decision procedure for `GLayoutSafe`. -/
def checkLayoutSafeBool : GStmt → Bool
  | .skip | .comment _ | .waitVm _ | .waitLgkm _ | .waitBoth .. | .waitVs _ | .barrier => true
  | .letScalar dst op src0 src1 =>
      decide (2 ≤ dst ∧ dst ≤ 101) &&
      (match op with
       | .mov => src0 ≤ 101
       | .add | .sub | .cmpLt | .mul => src0 ≤ 101 && src1 ≤ 101
       | .shl k | .addImm k => src0 ≤ 101 && k ≤ 64
       | .movk k => k < 65536)
  | .sLoad sdst count sbase offset =>
      (count == 1 || count == 2 || count == 4) &&
      sbase % 2 == 0 && sbase + 1 ≤ 101 && sdst + count ≤ 102 && offset % 4 == 0 && offset < 2 ^ 20 &&
      sbase == 0 && 2 ≤ sdst
  | .valu dst op srcs _ =>
      dst.kind == .vgpr && dst.count == 1 && dst.base < 256 &&
      (match op with
       | .mov | .exp | .frcp => 1 ≤ srcs.length
       | .add | .xor | .and_ | .shr | .shl
       | .fadd | .fsub | .fmul | .fmax =>
           2 ≤ srcs.length && (srcs[1]?.getD (GRegSpan.v 0)).kind == .vgpr
       | .mulLo => 2 ≤ srcs.length
       | .fma | .perm | .lshlAdd | .madU24 => 3 ≤ srcs.length)
  | .valuOp dst op srcs _ =>
      dst.kind == .vgpr && dst.count == 1 && dst.base < 256 &&
      allValidValuSrcsBool srcs &&
      (match op with
       | .mov | .exp | .frcp => 1 ≤ srcs.length
       | .add | .xor | .and_ | .shr | .shl
       | .fadd | .fsub | .fmul | .fmax =>
           match srcs with
           | _ :: s1 :: _ => isVgprSrcBool s1
           | _ => false
       | .mulLo => 2 ≤ srcs.length && valuSrcSgprCount (srcs.take 2) ≤ 1
       | .fma | .perm | .lshlAdd | .madU24 =>
           3 ≤ srcs.length && valuSrcSgprCount (srcs.take 3) ≤ 1)
  | .mfma accDst srcA srcB accSrc m n k _ =>
      accDst.count == 4 && srcA.count == 2 && srcB.count == 2 && accSrc.count == 4 &&
      0 < m && 0 < n && 0 < k
  | .wmma dst srcA srcB accSrc m n k _ =>
      dst.kind == .vgpr && srcA.kind == .vgpr && srcB.kind == .vgpr && accSrc.kind == .vgpr &&
      dst.count == 8 && srcA.count == 8 && srcB.count == 8 && accSrc.count == 8 &&
      dst.base + 8 ≤ 256 && srcA.base + 8 ≤ 256 && srcB.base + 8 ≤ 256 && accSrc.base + 8 ≤ 256 &&
      0 < m && 0 < n && 0 < k && GRegSpan.wmmaRegsOk dst srcA srcB accSrc
  | .hbmLoad dst addrVgpr srsrc soffset width tx elems =>
      0 < tx && 0 < elems && dst.kind != .sgpr && dst.count == width.dwords &&
      dst.base + dst.count ≤ 256 && addrVgpr < 256 &&
      srsrc % 4 == 0 && srsrc + 3 ≤ 101 && soffset ≤ 101
  | .hbmLoadToLds addrVgpr srsrc soffset ldsOff _ tx elems =>
      0 < tx && 0 < elems && addrVgpr < 256 &&
      srsrc % 4 == 0 && srsrc + 3 ≤ 101 && soffset ≤ 101 && ldsOff < cdna3LdsBytesMax && ldsOff % 4 == 0
  | .hbmStore src addrVgpr srsrc soffset width tx elems =>
      0 < tx && 0 < elems && src.kind != .sgpr && src.count == width.dwords &&
      src.base + src.count ≤ 256 && addrVgpr < 256 &&
      srsrc % 4 == 0 && srsrc + 3 ≤ 101 && soffset ≤ 101
  | .globalLoad dst vaddr saddr offset width tx elems =>
      0 < tx && 0 < elems && dst.kind != .sgpr && dst.count == width.dwords &&
      dst.base + dst.count ≤ 256 && vaddr < 256 &&
      saddr % 2 == 0 && saddr + 1 ≤ 101 && offset < 4096 && offset % 4 == 0
  | .globalStore src vaddr saddr offset width tx elems =>
      0 < tx && 0 < elems && src.kind != .sgpr && src.count == width.dwords &&
      src.base + src.count ≤ 256 && vaddr < 256 &&
      saddr % 2 == 0 && saddr + 1 ≤ 101 && offset < 4096 && offset % 4 == 0
  | .ldsRead dst addrVgpr offset width _ replays =>
      replays == 0 && dst.kind != .sgpr && dst.count == width.dwords &&
      dst.base + dst.count ≤ 256 && addrVgpr < 256 && offset < cdna3LdsBytesMax && offset % 4 == 0
  | .ldsWrite addrVgpr src offset width _ replays =>
      replays == 0 && src.kind != .sgpr && src.count == width.dwords &&
      src.base + src.count ≤ 256 && addrVgpr < 256 && offset < cdna3LdsBytesMax && offset % 4 == 0
  | .dsSwizzle dst srcVgpr offset =>
      dst.kind != .sgpr && dst.count == 1 &&
      dst.base + 1 ≤ 256 && srcVgpr < 256 && offset < 65536
  | .seq s₁ s₂ => checkLayoutSafeBool s₁ && checkLayoutSafeBool s₂
  | .ifScalar _ cond t e => cond ≤ 101 && checkLayoutSafeBool t && checkLayoutSafeBool e
  | .predSplit _ cond t e => cond ≤ 101 && checkLayoutSafeBool t && checkLayoutSafeBool e
  | .forRange _ iter lim _ body => decide (2 ≤ iter ∧ iter ≤ 101) && lim ≤ 101 && checkLayoutSafeBool body
  | .pingPong _ iter lim _ p p0 p1 e =>
      decide (2 ≤ iter ∧ iter ≤ 101) && lim ≤ 101 &&
      checkLayoutSafeBool p && checkLayoutSafeBool p0 && checkLayoutSafeBool p1 && checkLayoutSafeBool e
  | .ctaGrid _ _ waves body => 0 < waves && checkLayoutSafeBool body
  | .call _ body => checkLayoutSafeBool body

theorem checkLayoutSafeBool_sound (s : GStmt) :
    checkLayoutSafeBool s = true → GLayoutSafe s := by
  induction s with
  | skip | comment _ | waitVm _ | waitLgkm _ | waitBoth _ _ | waitVs _ | barrier =>
      intro _; trivial
  | letScalar dst op src0 src1 =>
      intro h
      cases op <;> simp [checkLayoutSafeBool, GLayoutSafe] at h ⊢ <;> exact h
  | sLoad sdst count sbase offset =>
      intro h
      simp only [checkLayoutSafeBool, Bool.and_eq_true, Bool.or_eq_true,
        beq_iff_eq, decide_eq_true_eq] at h
      rcases h with ⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩
      refine ⟨?_, h2, h3, h4, h5, h6, h7, h8⟩
      rcases h1 with h1 | h1
      · rcases h1 with h1 | h1 <;> [exact Or.inl h1; exact Or.inr (Or.inl h1)]
      · exact Or.inr (Or.inr h1)
  | valu dst op srcs _ =>
      intro h
      cases op <;> simp [checkLayoutSafeBool, GLayoutSafe, and_assoc] at h ⊢ <;> exact h
  | valuOp dst op srcs _ =>
      intro h
      simp only [checkLayoutSafeBool, Bool.and_eq_true, beq_iff_eq,
        decide_eq_true_eq] at h
      rcases h with ⟨⟨⟨⟨hk, hc⟩, hb⟩, hvs⟩, hrest⟩
      refine ⟨hk, hc, hb, allValidValuSrcsBool_sound srcs hvs, ?_⟩
      cases op with
      | mov | exp | frcp => simpa using hrest
      | mulLo => simpa [Bool.and_eq_true, decide_eq_true_eq] using hrest
      | fma | perm | lshlAdd | madU24 => simpa [Bool.and_eq_true, decide_eq_true_eq] using hrest
      | add | xor | and_ | shr | shl | fadd | fsub | fmul | fmax =>
          cases srcs with
          | nil => simp at hrest
          | cons _ r =>
              cases r with
              | nil => simp at hrest
              | cons s1 _ => exact isVgprSrcBool_sound s1 hrest
  | mfma accDst srcA srcB accSrc m n k _ =>
      intro h
      simp only [checkLayoutSafeBool, GLayoutSafe, Bool.and_eq_true, beq_iff_eq,
        decide_eq_true_eq, and_assoc] at h ⊢
      exact h
  | wmma dst srcA srcB accSrc m n k _ =>
      intro h
      simp only [checkLayoutSafeBool, GLayoutSafe, Bool.and_eq_true, beq_iff_eq,
        decide_eq_true_eq, and_assoc] at h ⊢
      exact h
  | hbmLoad dst addrVgpr srsrc soffset width tx elems =>
      intro h
      simp only [checkLayoutSafeBool, GLayoutSafe, Bool.and_eq_true, bne_iff_ne, ne_eq, beq_iff_eq,
        decide_eq_true_eq, and_assoc] at h ⊢
      exact h
  | hbmLoadToLds addrVgpr srsrc soffset ldsOff _ tx elems =>
      intro h
      simp only [checkLayoutSafeBool, GLayoutSafe, Bool.and_eq_true, beq_iff_eq,
        decide_eq_true_eq, and_assoc] at h ⊢
      exact h
  | hbmStore src addrVgpr srsrc soffset width tx elems =>
      intro h
      simp only [checkLayoutSafeBool, GLayoutSafe, Bool.and_eq_true, bne_iff_ne, ne_eq,
        beq_iff_eq, decide_eq_true_eq, and_assoc] at h ⊢
      exact h
  | globalLoad dst vaddr saddr offset width tx elems =>
      intro h
      simp only [checkLayoutSafeBool, GLayoutSafe, Bool.and_eq_true, bne_iff_ne, ne_eq,
        beq_iff_eq, decide_eq_true_eq, and_assoc] at h ⊢
      exact h
  | globalStore src vaddr saddr offset width tx elems =>
      intro h
      simp only [checkLayoutSafeBool, GLayoutSafe, Bool.and_eq_true, bne_iff_ne, ne_eq,
        beq_iff_eq, decide_eq_true_eq, and_assoc] at h ⊢
      exact h
  | ldsRead dst addrVgpr offset width _ replays =>
      intro h
      simp only [checkLayoutSafeBool, GLayoutSafe, Bool.and_eq_true, bne_iff_ne, ne_eq,
        beq_iff_eq, decide_eq_true_eq, and_assoc] at h ⊢
      exact h
  | ldsWrite addrVgpr src offset width _ replays =>
      intro h
      simp only [checkLayoutSafeBool, GLayoutSafe, Bool.and_eq_true, bne_iff_ne, ne_eq,
        beq_iff_eq, decide_eq_true_eq, and_assoc] at h ⊢
      exact h
  | dsSwizzle dst srcVgpr offset =>
      intro h
      simp only [checkLayoutSafeBool, GLayoutSafe, Bool.and_eq_true, bne_iff_ne, ne_eq,
        beq_iff_eq, decide_eq_true_eq, and_assoc] at h ⊢
      exact h
  | seq s₁ s₂ ih1 ih2 =>
      intro h
      simp only [checkLayoutSafeBool, Bool.and_eq_true] at h
      exact ⟨ih1 h.1, ih2 h.2⟩
  | ifScalar _ cond t e iht ihe =>
      intro h
      simp only [checkLayoutSafeBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨h.1.1, iht h.1.2, ihe h.2⟩
  | predSplit _ cond t e iht ihe =>
      intro h
      simp only [checkLayoutSafeBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨h.1.1, iht h.1.2, ihe h.2⟩
  | forRange _ iter lim _ body ih =>
      intro h
      simp only [checkLayoutSafeBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨h.1.1, h.1.2, ih h.2⟩
  | pingPong _ iter lim _ p p0 p1 e ihp ih0 ih1 ihe =>
      intro h
      simp only [checkLayoutSafeBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨h.1.1.1.1.1, h.1.1.1.1.2, ihp h.1.1.1.2, ih0 h.1.1.2, ih1 h.1.2, ihe h.2⟩
  | ctaGrid _ _ waves body ih =>
      intro h
      simp only [checkLayoutSafeBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨h.1, ih h.2⟩
  | call _ body ih =>
      intro h; exact ih h

def kernArgValidBool (kernargBytes : Nat) (arg : GKernArg) : Bool :=
  arg.offset + arg.size ≤ kernargBytes &&
  match arg.kind with
  | .globalPtr _ => arg.size == 8 && arg.offset % 8 == 0
  | .u32 => arg.size == 4 && arg.offset % 4 == 0

private lemma kernArgValidBool_sound (kb : Nat) (arg : GKernArg) :
    kernArgValidBool kb arg = true → kernArgValid kb arg := by
  intro h
  cases hk : arg.kind <;>
    simp [kernArgValidBool, kernArgValid, hk] at h ⊢ <;> exact h

def allKernArgsValidBool (kernargBytes : Nat) : List GKernArg → Bool
  | [] => true
  | a :: rest => kernArgValidBool kernargBytes a && allKernArgsValidBool kernargBytes rest

private lemma allKernArgsValidBool_sound (kb : Nat) (xs : List GKernArg) :
    allKernArgsValidBool kb xs = true → allKernArgsValid kb xs := by
  induction xs with
  | nil => intro _; exact trivial
  | cons x xs ih =>
      intro h
      simp only [allKernArgsValidBool, Bool.and_eq_true] at h
      exact ⟨kernArgValidBool_sound kb x h.1, ih h.2⟩

/-- Executable boolean decision procedure for `GAbiValid`. -/
def checkAbiValidBool (k : GKernel) : Bool :=
  !k.abi.args.isEmpty &&
  k.abi.kernargBytes % 8 == 0 &&
  k.abi.vgprWorkitemIdMode ≤ 2 &&
  k.abi.reqdWorkgroupSize.1 * k.abi.reqdWorkgroupSize.2.1 * k.abi.reqdWorkgroupSize.2.2 ≤
    k.maxFlatWorkgroupSize &&
  allKernArgsValidBool k.abi.kernargBytes k.abi.args &&
  decide (k.abi.vgprWorkitemIdMode = 0 ∧ k.abi.reqdWorkgroupSize.2.1 = 1 ∧
    k.abi.reqdWorkgroupSize.2.2 = 1)

theorem checkAbiValidBool_sound (k : GKernel) :
    checkAbiValidBool k = true → GAbiValid k := by
  intro h
  simp only [checkAbiValidBool, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq,
    decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨hne, hkb⟩, hwi⟩, hwg⟩, hargs⟩, h1d⟩
  refine ⟨?_, hkb, hwi, hwg, allKernArgsValidBool_sound k.abi.kernargBytes k.abi.args hargs, h1d⟩
  intro hempty
  rw [hempty] at hne
  simp at hne

/-- Executable boolean decision procedure for `GRealizable`. -/
def checkRealizableBool (k : GKernel) (minWaves : Nat := 1) : Bool :=
  k.scratchBytes == 0 &&
  (k.ldsBytes ≤ cdna3LdsBytesMax && k.body.ldsStaticFit k.ldsBytes) &&
  k.usedVgprs ≤ k.vgprCount &&
  k.usedAgprs ≤ k.agprCount &&
  k.usedSgprs ≤ k.sgprCount &&
  k.vgprCount ≤ 256 &&
  if k.arch == "gfx1100" then
    k.agprCount == 0 &&
    k.sgprCount ≤ rdna3MaxSgprs &&
    minWaves ≤ rdna3WavesPerSimd k.vgprCount k.wavefrontSize
  else
    k.agprCount ≤ 256 &&
    k.vgprCount + k.agprCount ≤ cdna3TotalVecRegsPerSimd &&
    k.sgprCount ≤ cdna3MaxSgprs &&
    minWaves ≤ cdna3WavesPerSimd k.vgprCount k.agprCount k.sgprCount

theorem checkRealizableBool_sound (k : GKernel) (minWaves : Nat) :
    checkRealizableBool k minWaves = true → GRealizable k minWaves := by
  intro h
  simp only [checkRealizableBool, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨hs, hl⟩, hv⟩, ha⟩, hsg⟩, hvcap⟩, harch⟩
  refine ⟨hs, hl, hv, ha, hsg, hvcap, ?_⟩
  by_cases haeq : k.arch = "gfx1100"
  · have hbe : (k.arch == "gfx1100") = true := beq_iff_eq.mpr haeq
    simp only [haeq, ↓reduceIte, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at harch
    simp only [hbe, ↓reduceIte]
    exact ⟨harch.1.1, harch.1.2, harch.2⟩
  · have hbf : (k.arch == "gfx1100") = false := Bool.eq_false_iff.mpr (fun he => haeq (beq_iff_eq.mp he))
    simp only [haeq, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at harch
    simp only [hbf, Bool.false_eq_true, ↓reduceIte]
    exact ⟨harch.1.1.1, harch.1.1.2, harch.1.2, harch.2⟩

-- ===========================================================================
-- 5. Structured Diagnostics & Zero-Touch `buildVerifiedKernel`
-- ===========================================================================

/-- Structured diagnostic returned when a high-level schedule fails hardware constraints. -/
structure LowLevelDiag where
  code : String
  message : String
  deriving Repr, DecidableEq, Inhabited

/-- Computes exact hardware diagnostics for any failed low-level obligation. -/
def diagnoseKernel (k : GKernel) (minWaves : Nat := 1) : List LowLevelDiag :=
  let d0 : List LowLevelDiag :=
    if (checkSyncAuto k.arch emptyAbs k.body).isSome then []
    else [{ code := "SYNC_HAZARD"
            message := s!"Scoreboard synchronization failed on arch={k.arch}" }]
  let d1 :=
    if checkLayoutSafeBool k.body then d0
    else d0 ++ [{ code := "LAYOUT_BANK_CONFLICT"
                  message := "GLayoutSafe violated (non-zero bank replays, uncoalesced tx, or out-of-range registers)" }]
  let d2 :=
    if checkAbiValidBool k then d1
    else d1 ++ [{ code := "ABI_INVALID"
                  message := s!"AMDHSA kernarg/workgroup ABI invalid (kernargBytes={k.abi.kernargBytes})" }]
  let d3 :=
    if k.ldsBytes ≤ cdna3LdsBytesMax then d2
    else d2 ++ [{ code := "LDS_OVERFLOW"
                  message := s!"LDS allocation {k.ldsBytes}B exceeds 64KB cap ({cdna3LdsBytesMax}B)" }]
  let d4 :=
    if checkRealizableBool k minWaves then d3
    else d3 ++ [{ code := "REG_PRESSURE_OCCUPANCY"
                  message := s!"Occupancy/register budget violated (vgpr={k.vgprCount}, agpr={k.agprCount}, sgpr={k.sgprCount}, scratch={k.scratchBytes}, targetWaves={minWaves})" }]
  d4

/-- **Zero-Touch `VerifiedKernel` Builder**:
Discharges ALL 5 low-level obligations (`syncProof`, `layoutProof`, `abiProof`, `realizeProof`,
`costProof`) automatically via computable checkers and `GCostBound.of_eq rfl` — requiring only
high-level functional/complexity `(SpecProp, specProof)`. -/
def buildVerifiedKernel (k : GKernel) (minWaves : Nat) (postSync : AbsScoreboard)
    (hSync : checkSyncAuto k.arch emptyAbs k.body = some postSync)
    (hLayout : checkLayoutSafeBool k.body = true)
    (hAbi : checkAbiValidBool k = true)
    (hReal : checkRealizableBool k minWaves = true)
    (SpecProp : Prop) (specProof : SpecProp)
    (hEmit : gfx11EmitCheck (elideFallthrough (compileKernel k)) = true := by decide +kernel)
    (hCdna3 : cdna3KernelEmitCheck k = true := by decide +kernel) :
    VerifiedKernel where
  kernel := k
  postSync := postSync
  syncProof := checkSyncAuto_sound k.arch emptyAbs postSync k.body hSync
  layoutProof := checkLayoutSafeBool_sound k.body hLayout
  abiProof := checkAbiValidBool_sound k hAbi
  minWaves := minWaves
  realizeProof := checkRealizableBool_sound k minWaves hReal
  costSpec := fun env => stmtCost env k.body
  costProof := fun _ => GCostBound.of_eq rfl
  SpecProp := SpecProp
  specProof := specProof
  emitProof := hEmit
  cdna3Proof := hCdna3

end OpLean.Lang
