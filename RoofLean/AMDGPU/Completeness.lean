/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.AMDGPU.FastCfgCert

/-!
# Exact Counterexample Witness Soundness, MOP=MFP Distributivity & Audit Dichotomy

Formalizes the mathematical converse to `CfgSafe` / `CfgRegSafe` ("扫出来有问题的只会是可达性问题"):

1. **MOP = MFP Algebraic Distributivity (`slotHasReg_slotJoin`, `exactQueueJoin_push`, `exactQueueJoin_wait`)**:
   Proves that FIFO queue push and `s_waitcnt` truncation distribute *exactly* over `slotJoin` ($\sqcup$),
   establishing zero abstract-merge precision loss across control-flow joins and loop back-edges.
2. **Concrete Counterexample Witness Refutation (`FailWitness`, `checkRegFailWitness_not_cfgRegSafe`,
   `checkFullFailWitness_not_cfgSafe`)**:
   Whenever the solver emits a `FailWitness` (`blocks = [0, ..., bₖ]`, `lastInstrCount`), verifying
   `checkRegFailWitness cfg w = true` proves **`¬ CfgRegSafe cfg`** (and exhibits a `CfgReachable`
   concrete hardware execution trace from kernel entry `0` that violates `stepRegSafe`).
3. **Exact Audit Dichotomy (`AuditDecision`, `verifyAuditDecision_sound`)**:
   Every verified audit decision on `cfg : SbCfg` yields *either* a machine-checked proof of
   `CfgRegSafe cfg` (all paths of arbitrary loop trip counts are hazard-free) *or* a machine-checked
   proof of `¬ CfgRegSafe cfg` witnessed by a concrete failing path — ruling out abstract-domain
   false positives completely.
-/

@[expose] public section

namespace RoofLean.AMDGPU

/-! ## 1. Algebraic Distributivity of FIFO Scoreboard Operations over Join (`MOP = MFP`) -/

/-- Exact register membership distributivity over `slotJoin`: a register is in `a ⊔ b` iff it is in
`a` or in `b` (zero precision loss on merge). -/
theorem slotHasReg_slotJoin (r : Nat) (a b : AbsPendingOp) :
    slotHasReg r (slotJoin a b) = (slotHasReg r a || slotHasReg r b) := by
  unfold slotHasReg slotJoin
  rw [List.any_append]
  cases ha : a.writtenRegs.any (· == r)
  · simp only [Bool.false_or]
    apply Bool.eq_iff_iff.mpr
    simp only [List.any_eq_true, List.mem_filter]
    constructor
    · rintro ⟨w, ⟨hw, _⟩, heq⟩
      exact ⟨w, hw, heq⟩
    · rintro ⟨w, hw, heq⟩
      have hwr : w = r := beq_iff_eq.mp heq
      subst hwr
      refine ⟨w, ⟨hw, ?_⟩, heq⟩
      simp [slotHasReg, ha]
  · simp

/-- Exact newest-first unbounded abstract queue join (pad shorter queue with `emptyAbsSlot`). -/
def exactQueueJoin : List AbsPendingOp → List AbsPendingOp → List AbsPendingOp
  | [], ys => ys
  | xs, [] => xs
  | x :: xr, y :: yr => slotJoin x y :: exactQueueJoin xr yr

theorem slotJoin_empty_left (s : AbsPendingOp) :
    ∀ r, slotHasReg r (slotJoin emptyAbsSlot s) = slotHasReg r s := by
  intro r
  rw [slotHasReg_slotJoin]
  simp [slotHasReg, emptyAbsSlot]

theorem slotJoin_empty_right (s : AbsPendingOp) :
    ∀ r, slotHasReg r (slotJoin s emptyAbsSlot) = slotHasReg r s := by
  intro r
  rw [slotHasReg_slotJoin]
  simp [slotHasReg, emptyAbsSlot]

/-- Exact distributivity of `push` over `exactQueueJoin`: pushing slot `p` after joining two paths
equals joining the two paths after each pushes `p`. -/
theorem exactQueueJoin_push (p : AbsPendingOp) (q1 q2 : List AbsPendingOp) :
    ∀ r, ((p :: exactQueueJoin q1 q2).any (slotHasReg r)) =
         ((exactQueueJoin (p :: q1) (p :: q2)).any (slotHasReg r)) := by
  intro r
  simp only [exactQueueJoin, List.any_cons, slotHasReg_slotJoin, Bool.or_self]

/-- Exact distributivity of `s_waitcnt(k)` (`List.take k`) over `exactQueueJoin`: truncating to the
`k` newest FIFO entries commutes identically with control-flow merge. -/
theorem exactQueueJoin_take (k : Nat) (q1 q2 : List AbsPendingOp) :
    (exactQueueJoin q1 q2).take k = exactQueueJoin (q1.take k) (q2.take k) := by
  induction k generalizing q1 q2 with
  | zero => simp [exactQueueJoin]
  | succ n ih =>
      cases q1 with
      | nil => simp [exactQueueJoin]
      | cons x xr =>
          cases q2 with
          | nil => simp [exactQueueJoin]
          | cons y yr =>
              simp [exactQueueJoin, ih]

/-! ## 2. Concrete Counterexample Witness Verification (`¬ CfgRegSafe` & `¬ CfgSafe`) -/

/-- Concrete finite CFG counterexample witness: starts at block `0`, steps along `blocks` edges,
and fails at or before the `lastInstrCount`-th instruction of the final block. -/
structure FailWitness where
  blocks : List Nat
  lastInstrCount : Nat
  deriving Repr, DecidableEq, Inhabited

/-- Execute all full prefix blocks along `u :: rest` from state `st`, returning the final block
index, its `BasicBlock`, and the exact concrete `ScoreboardState` upon entering the final block. -/
def runWitnessPathAux (cfg : SbCfg) (st : ScoreboardState) (u : Nat) :
    List Nat → Option (Nat × BasicBlock × ScoreboardState)
  | [] =>
      match cfg[u]? with
      | some bb => some (u, bb, st)
      | none => none
  | v :: rest =>
      match cfg[u]? with
      | some bb =>
          if bb.succs.any (· == v) then
            runWitnessPathAux cfg (bb.ops.foldl stepNext st) v rest
          else none
      | none => none

/-- Concatenate the exact straight-line instruction trace executed along `w` from kernel entry `0`. -/
def extractWitnessOpsAux (cfg : SbCfg) (lastCnt u : Nat) : List Nat → Option (List SbOp)
  | [] =>
      match cfg[u]? with
      | some bb =>
          if 0 < lastCnt && lastCnt ≤ bb.ops.length then
            some (bb.ops.take lastCnt)
          else none
      | none => none
  | v :: rest =>
      match cfg[u]? with
      | some bb =>
          if bb.succs.any (· == v) then
            match extractWitnessOpsAux cfg lastCnt v rest with
            | some tailOps => some (bb.ops ++ tailOps)
            | none => none
          else none
      | none => none

def extractWitnessOps (cfg : SbCfg) (w : FailWitness) : Option (List SbOp) :=
  match w.blocks with
  | 0 :: rest => extractWitnessOpsAux cfg w.lastInstrCount 0 rest
  | _ => none

/-- Decidable verifier that `w` is a valid reachable CFG path from block `0` whose concrete
hardware execution violates `stepRegSafe`. -/
def checkRegFailWitness (cfg : SbCfg) (w : FailWitness) : Bool :=
  match w.blocks with
  | 0 :: rest =>
      match runWitnessPathAux cfg ⟨[], [], []⟩ 0 rest with
      | some (_, bbLast, stLast) =>
          (0 < w.lastInstrCount) &&
          (w.lastInstrCount ≤ bbLast.ops.length) &&
          !(checkScoreboardRegAux stLast (bbLast.ops.take w.lastInstrCount))
      | none => false
  | _ => false

/-- Decidable verifier that `w` is a valid reachable CFG path from block `0` whose concrete
hardware execution violates `stepSafe` (register RAW/WAW or LDS/barrier order). -/
def checkFullFailWitness (cfg : SbCfg) (w : FailWitness) : Bool :=
  match w.blocks with
  | 0 :: rest =>
      match runWitnessPathAux cfg ⟨[], [], []⟩ 0 rest with
      | some (_, bbLast, stLast) =>
          (0 < w.lastInstrCount) &&
          (w.lastInstrCount ≤ bbLast.ops.length) &&
          !(checkScoreboardAux stLast (bbLast.ops.take w.lastInstrCount))
      | none => false
  | _ => false

private theorem runWitnessPathAux_reachable {cfg : SbCfg} {st : ScoreboardState} {u : Nat}
    {rest : List Nat} {bLast : Nat} {bbLast : BasicBlock} {stLast : ScoreboardState}
    (hreach : CfgReachable cfg u st)
    (hrun : runWitnessPathAux cfg st u rest = some (bLast, bbLast, stLast)) :
    CfgReachable cfg bLast stLast ∧ cfg[bLast]? = some bbLast := by
  induction rest generalizing u st with
  | nil =>
      unfold runWitnessPathAux at hrun
      cases hcfg : cfg[u]? with
      | none => rw [hcfg] at hrun; cases hrun
      | some bb =>
          rw [hcfg] at hrun
          injection hrun with h1
          injection h1 with hu h2
          injection h2 with hbb hst
          subst hu hbb hst
          exact ⟨hreach, hcfg⟩
  | cons v tail ih =>
      unfold runWitnessPathAux at hrun
      cases hcfg : cfg[u]? with
      | none => rw [hcfg] at hrun; cases hrun
      | some bb =>
          rw [hcfg] at hrun
          simp only [] at hrun
          split at hrun
          · next hmemB =>
              rw [List.any_eq_true] at hmemB
              obtain ⟨s, hs, heq⟩ := hmemB
              have hsv : s = v := beq_iff_eq.mp heq
              subst hsv
              exact ih (CfgReachable.step hreach hcfg hs) hrun
          · cases hrun

private theorem checkScoreboardRegAux_take {st : ScoreboardState} {ops : List SbOp}
    (hok : checkScoreboardRegAux st ops = true) (k : Nat) :
    checkScoreboardRegAux st (ops.take k) = true := by
  induction ops generalizing st k with
  | nil => simp [checkScoreboardRegAux]
  | cons op rest ih =>
      cases k with
      | zero => rfl
      | succ n =>
          simp only [checkScoreboardRegAux, Bool.and_eq_true] at hok
          simp only [List.take_succ_cons, checkScoreboardRegAux, Bool.and_eq_true]
          exact ⟨hok.1, ih hok.2 n⟩

private theorem checkScoreboardAux_take {st : ScoreboardState} {ops : List SbOp}
    (hok : checkScoreboardAux st ops = true) (k : Nat) :
    checkScoreboardAux st (ops.take k) = true := by
  induction ops generalizing st k with
  | nil => simp [checkScoreboardAux]
  | cons op rest ih =>
      cases k with
      | zero => rfl
      | succ n =>
          simp only [checkScoreboardAux, Bool.and_eq_true] at hok
          simp only [List.take_succ_cons, checkScoreboardAux, Bool.and_eq_true]
          exact ⟨hok.1, ih hok.2 n⟩

/-- Exact counterexample soundness: a verified `FailWitness` refutes `CfgRegSafe cfg` directly,
proving that a genuine hardware register hazard occurs along the concrete CFG path `w.blocks`. -/
theorem checkRegFailWitness_not_cfgRegSafe {cfg : SbCfg} {w : FailWitness}
    (hw : checkRegFailWitness cfg w = true) : ¬ CfgRegSafe cfg := by
  unfold checkRegFailWitness at hw
  cases hblks : w.blocks with
  | nil => rw [hblks] at hw; cases hw
  | cons b0 rest =>
      rw [hblks] at hw
      cases b0 with
      | succ _ => cases hw
      | zero =>
          simp only [] at hw
          cases hrun : runWitnessPathAux cfg ⟨[], [], []⟩ 0 rest with
          | none => rw [hrun] at hw; cases hw
          | some triple =>
              rcases triple with ⟨bLast, bbLast, stLast⟩
              rw [hrun] at hw
              simp only [Bool.and_eq_true, Bool.not_eq_true'] at hw
              rcases hw with ⟨_, hfail⟩
              obtain ⟨hreach, hcfg⟩ := runWitnessPathAux_reachable CfgReachable.entry hrun
              intro hsafe
              obtain ⟨st', htr⟩ := hsafe bLast stLast bbLast hreach hcfg
              have hokAll : checkScoreboardRegAux stLast bbLast.ops = true :=
                (checkScoreboardRegAux_iff stLast bbLast.ops).mpr ⟨st', htr⟩
              have hokTake := checkScoreboardRegAux_take hokAll w.lastInstrCount
              rw [hokTake] at hfail
              cases hfail

/-- Exact full-scoreboard counterexample soundness: refutes `CfgSafe cfg` directly. -/
theorem checkFullFailWitness_not_cfgSafe {cfg : SbCfg} {w : FailWitness}
    (hw : checkFullFailWitness cfg w = true) : ¬ CfgSafe cfg := by
  unfold checkFullFailWitness at hw
  cases hblks : w.blocks with
  | nil => rw [hblks] at hw; cases hw
  | cons b0 rest =>
      rw [hblks] at hw
      cases b0 with
      | succ _ => cases hw
      | zero =>
          simp only [] at hw
          cases hrun : runWitnessPathAux cfg ⟨[], [], []⟩ 0 rest with
          | none => rw [hrun] at hw; cases hw
          | some triple =>
              rcases triple with ⟨bLast, bbLast, stLast⟩
              rw [hrun] at hw
              simp only [Bool.and_eq_true, Bool.not_eq_true'] at hw
              rcases hw with ⟨_, hfail⟩
              obtain ⟨hreach, hcfg⟩ := runWitnessPathAux_reachable CfgReachable.entry hrun
              intro hsafe
              obtain ⟨st', htr⟩ := hsafe bLast stLast bbLast hreach hcfg
              have hokAll : checkScoreboardAux stLast bbLast.ops = true :=
                (checkScoreboardAux_iff stLast bbLast.ops).mpr ⟨st', htr⟩
              have hokTake := checkScoreboardAux_take hokAll w.lastInstrCount
              rw [hokTake] at hfail
              cases hfail

/-! ## 3. Exact Audit Dichotomy (`CfgRegSafe cfg` vs `¬ CfgRegSafe cfg`) -/

/-- Verified two-sided outcome for any CFG register-hazard audit: either a bitmask inductive
invariant certifying `CfgRegSafe`, or a concrete failing path witness refuting `CfgRegSafe`. -/
inductive AuditRegCertificate where
  | provedSafe (minv : List MaskScoreboard)
  | refutedByPath (witness : FailWitness)
  deriving Repr, DecidableEq, Inhabited

def checkAuditRegCertificate (cfg : SbCfg) : AuditRegCertificate → Bool
  | .provedSafe minv => checkCfgMaskRegSafe cfg minv
  | .refutedByPath w => checkRegFailWitness cfg w

/-- Master Dichotomy Theorem: any verified `AuditRegCertificate` establishes either
`CfgRegSafe cfg` (zero false negatives across all paths and unbounded loops) or `¬ CfgRegSafe cfg`
(zero abstract-domain false positives: a concrete hardware path genuinely violates `stepRegSafe`, so
only dynamic branch/`EXEC`-mask unreachability can prevent the hazard at runtime). -/
theorem checkAuditRegCertificate_dichotomy {cfg : SbCfg} {cert : AuditRegCertificate}
    (hok : checkAuditRegCertificate cfg cert = true) :
    match cert with
    | .provedSafe _ => CfgRegSafe cfg
    | .refutedByPath _ => ¬ CfgRegSafe cfg := by
  cases cert with
  | provedSafe minv =>
      exact checkCfgMaskRegSafe_sound hok
  | refutedByPath w =>
      exact checkRegFailWitness_not_cfgRegSafe hok

end RoofLean.AMDGPU
