/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public meta import Lean.Elab.Tactic
public import RoofLean.Lang.Verified
public import RoofLean.Lang.SymbolicExec.Frame
public import RoofLean.Lang.SymbolicExec.Word
public import RoofLean.Lang.SymbolicExec.BvFrame
public import RoofLean.Lang.SymbolicExec.MemRep
public import RoofLean.Lang.SymbolicExec.BitVec
public import RoofLean.Lang.SymbolicExec.Workgroup

/-!
# Proof Automation Tactics for `RoofLean.Lang` (`RoofLean.Lang.Tactic`)

Structural, sound proof-automation modeled on `Vvauted/Complexity`: routine sequential chaining,
queue stepping, register/LDS realizability bounds, and linear cost-field splitting are discharged
automatically inside Lean 4, while any non-trivial loop invariant, ping-pong state split, Roofline
inequality, or missing synchronization hazard remains an explicit Lean goal for the author to fill.

Exported tactics:
* `roof_sync` — discharges straight-line / `seq` / `cta_grid` / `call` `GSyncTriple` goals,
  inferring intermediate scoreboard queues automatically and stopping cleanly at loops/branches/hazards.
* `roof_sync_loop inv` — verifies a `for_range` loop against explicit loop invariant `inv`.
* `roof_sync_pingpong inv0, inv1` — verifies a 2-phase double-buffered `ping_pong` loop.
* `roof_sync_split` / `roof_sync_split (post := p)` — verifies `pred_split` / `if_scalar` branches.
* `roof_cost` / `roof_cost using [defs...]` — decomposes `GCostBound` into component inequalities.
* `roof_layout` — decomposes & checks `GLayoutSafe` and `GRealizable` MI300X constraints.
* `roof_vc` / `roof_vc_loop inv` — structural Hoare/WP automation on `GTotalContract`.
* `roof_asymptotic` — applies asymptotic big-O / little-o / Roofline lemmas.
* `roof_bv_peel`, `roof_wg_exec`, `roof_wg_split`, `roof_wg_loop`, `roof_wg_pingpong`,
  `roof_wg_if`, `roof_wg_frame` — schedule-universal multi-wave bitvector automation
  (`RoofLean.Lang.SymbolicExec.Workgroup`).
-/

public meta section

namespace RoofLean.Lang.Tactic

open Lean Meta Elab Tactic

/-- Run `action` across each remaining open goal in order, preserving goal order cleanly. -/
def onGoals (action : TacticM Unit) : TacticM Unit := do
  let goals ← getUnsolvedGoals
  let mut remaining : List MVarId := []
  for goal in goals do
    unless ← goal.isAssigned do
      setGoals [goal]
      action
      remaining := remaining ++ (← getUnsolvedGoals)
  setGoals remaining

/-- Normalize only the `GStmt` argument (position `pos`) of the goal head so concrete kernel ASTs
expose their constructors without prematurely expanding `AbsScoreboard` values. -/
def exposeStmtAt (headName : Name) (pos : Nat) : TacticM (Option Lean.Expr) := withMainContext do
  let target := (← instantiateMVars (← getMainTarget)).consumeMData.headBeta.consumeMData
  unless target.isAppOf headName do
    return none
  let args := target.getAppArgs
  if h : pos < args.size then
    let stmt ← whnf args[pos]
    let updated := mkAppN target.getAppFn (args.set! pos stmt)
    liftMetaTactic fun goal => do
      return [← goal.replaceTargetDefEq updated]
    return some stmt
  else
    return none

private def ensureSyncArchHead : TacticM Unit := withMainContext do
  let target := (← instantiateMVars (← getMainTarget)).consumeMData.headBeta.consumeMData
  if target.isAppOf ``RoofLean.Lang.GSyncTriple then
    evalTactic (← `(tactic| dsimp only [RoofLean.Lang.GSyncTriple]))

private def getSyncArgs? : TacticM (Option (Lean.Expr × Lean.Expr × Lean.Expr)) := withMainContext do
  ensureSyncArchHead
  let target := (← instantiateMVars (← getMainTarget)).consumeMData.headBeta.consumeMData
  if target.isAppOf ``RoofLean.Lang.GSyncTripleArch then
    let args := target.getAppArgs
    if args.size ≥ 4 then
      return some (args[args.size - 3]!, args[args.size - 2]!, args[args.size - 1]!)
  return none

/-- Try `decide` on current goal cleanly without throwing if unsolved. -/
private def tryDecide : TacticM Unit := do
  try
    evalTactic (← `(tactic| decide))
  catch _ =>
    pure ()

private def solveSyncSideGoal : TacticM Unit := withMainContext do
  let target ← instantiateMVars (← getMainTarget)
  if target.isAppOf ``Eq then
    let lhs := target.getAppArgs[1]?.getD target
    let rhs := target.getAppArgs[2]?.getD target
    if lhs.isAppOf ``RoofLean.AMDGPU.absLe && rhs == mkConst ``Bool.true then
      let leArgs := lhs.getAppArgs
      if leArgs.size ≥ 2 then
        let sub := leArgs[0]!
        let sup := leArgs[1]!
        if sup.isMVar && !sub.hasMVar then
          try
            evalTactic (← `(tactic| exact RoofLean.Lang.absLe_refl _))
            return
          catch _ => pure ()
  tryDecide

/-- Core recursive scoreboard stepper for `GSyncTripleArch arch pre s post`.
Automatically steps forward across `skip`, `comment`, `seq`, atomic ops, `ctaGrid`, and `call`,
and stops cleanly at `forRange`, `pingPong`, `ifScalar`, `predSplit`, or unresolved hazards. -/
partial def roofSyncCore : TacticM Unit := withMainContext do
  ensureSyncArchHead
  let _ ← exposeStmtAt ``RoofLean.Lang.GSyncTripleArch 2
  let some (pre, stmt, post) ← getSyncArgs? | return
  if pre.isMVar then return
  let sFn := stmt.consumeMData.getAppFn
  let .const sName _ := sFn | return
  if sName == ``RoofLean.Lang.GStmt.skip then
    if post.isMVar then
      evalTactic (← `(tactic| exact RoofLean.Lang.GSyncTripleArch.skip _))
    else
      evalTactic (← `(tactic| refine RoofLean.Lang.GSyncTripleArch.conseq (RoofLean.Lang.absLe_refl _) (RoofLean.Lang.GSyncTripleArch.skip _) ?_))
      onGoals solveSyncSideGoal
  else if sName == ``RoofLean.Lang.GStmt.comment then
    if post.isMVar then
      evalTactic (← `(tactic| exact RoofLean.Lang.GSyncTripleArch.comment _ _))
    else
      evalTactic (← `(tactic| refine RoofLean.Lang.GSyncTripleArch.conseq (RoofLean.Lang.absLe_refl _) (RoofLean.Lang.GSyncTripleArch.comment _ _) ?_))
      onGoals solveSyncSideGoal
  else if sName == ``RoofLean.Lang.GStmt.seq then
    evalTactic (← `(tactic| apply RoofLean.Lang.GSyncTripleArch.seq))
    onGoals roofSyncCore
  else if sName == ``RoofLean.Lang.GStmt.ctaGrid then
    evalTactic (← `(tactic| apply RoofLean.Lang.GSyncTripleArch.ctaGrid))
    onGoals roofSyncCore
  else if sName == ``RoofLean.Lang.GStmt.call then
    evalTactic (← `(tactic| apply RoofLean.Lang.GSyncTripleArch.call))
    onGoals roofSyncCore
  else if sName == ``RoofLean.Lang.GStmt.forRange ||
          sName == ``RoofLean.Lang.GStmt.pingPong ||
          sName == ``RoofLean.Lang.GStmt.ifScalar ||
          sName == ``RoofLean.Lang.GStmt.predSplit then
    -- Control-flow boundaries remain explicit for user-supplied loop/branch tactics
    return
  else if sName == ``RoofLean.Lang.GStmt.globalStore then
    if post.isMVar then
      try
        evalTactic (← `(tactic|
          refine RoofLean.Lang.GSyncTripleArch.atomic _ _ _
            (by simp only [RoofLean.Lang.GStmt.atomicSbOpFor?,
                           beq_self_eq_true, RoofLean.Lang.gfx942_beq_gfx1100_false,
                           Bool.false_eq_true, ↓reduceIte]; rfl)
            (by decide)))
      catch _ => pure ()
    else
      try
        evalTactic (← `(tactic|
          refine RoofLean.Lang.GSyncTripleArch.conseq (RoofLean.Lang.absLe_refl _)
            (RoofLean.Lang.GSyncTripleArch.atomic _ _ _
              (by simp only [RoofLean.Lang.GStmt.atomicSbOpFor?,
                             beq_self_eq_true, RoofLean.Lang.gfx942_beq_gfx1100_false,
                             Bool.false_eq_true, ↓reduceIte]; rfl)
              (by decide))
            ?_))
        onGoals solveSyncSideGoal
      catch _ => pure ()
  else
    -- Atomic hardware statement: lower via GSyncTripleArch.atomic and check safety decidably
    if post.isMVar then
      try
        evalTactic (← `(tactic| refine RoofLean.Lang.GSyncTripleArch.atomic _ _ _ rfl ?_))
        onGoals tryDecide
      catch _ => pure ()
    else
      try
        evalTactic (← `(tactic| refine RoofLean.Lang.GSyncTripleArch.conseq (RoofLean.Lang.absLe_refl _) (RoofLean.Lang.GSyncTripleArch.atomic _ _ _ rfl ?_) ?_))
        onGoals solveSyncSideGoal
      catch _ => pure ()

elab "roof_sync" : tactic =>
  onGoals roofSyncCore

elab "roof_sync_loop " inv:term : tactic =>
  onGoals do
    ensureSyncArchHead
    let _ ← exposeStmtAt ``RoofLean.Lang.GSyncTripleArch 2
    evalTactic (← `(tactic| apply RoofLean.Lang.GSyncTripleArch.forRange (inv := $inv)))
    onGoals do
      if (← getSyncArgs?).isSome then
        roofSyncCore
      else
        solveSyncSideGoal

elab "roof_sync_pingpong " inv0:term "," inv1:term : tactic =>
  onGoals do
    ensureSyncArchHead
    let _ ← exposeStmtAt ``RoofLean.Lang.GSyncTripleArch 2
    evalTactic (← `(tactic| apply RoofLean.Lang.GSyncTripleArch.pingPong (inv0 := $inv0) (inv1 := $inv1)))
    onGoals do
      if (← getSyncArgs?).isSome then
        roofSyncCore
      else
        solveSyncSideGoal

private def runSyncSplit (postStx? : Option (TSyntax `term)) : TacticM Unit :=
  onGoals do
    ensureSyncArchHead
    let _ ← exposeStmtAt ``RoofLean.Lang.GSyncTripleArch 2
    let some (_, stmt, post) ← getSyncArgs? | throwError "expected a GSyncTripleArch goal"
    let sName := stmt.consumeMData.getAppFn.constName?
    let usePredSplit := sName == some ``RoofLean.Lang.GStmt.predSplit
    match postStx? with
    | none =>
        if usePredSplit then
          evalTactic (← `(tactic| apply RoofLean.Lang.GSyncTripleArch.predSplit))
        else
          evalTactic (← `(tactic| apply RoofLean.Lang.GSyncTripleArch.ifScalar))
    | some postStx =>
        if post.isMVar then
          if usePredSplit then
            evalTactic (← `(tactic| apply RoofLean.Lang.GSyncTripleArch.predSplit (post := $postStx)))
          else
            evalTactic (← `(tactic| apply RoofLean.Lang.GSyncTripleArch.ifScalar (post := $postStx)))
        else
          if usePredSplit then
            evalTactic (← `(tactic| refine RoofLean.Lang.GSyncTripleArch.conseq (RoofLean.Lang.absLe_refl _) (RoofLean.Lang.GSyncTripleArch.predSplit (post := $postStx) ?_ ?_ ?_ ?_ ?_) ?_))
          else
            evalTactic (← `(tactic| refine RoofLean.Lang.GSyncTripleArch.conseq (RoofLean.Lang.absLe_refl _) (RoofLean.Lang.GSyncTripleArch.ifScalar (post := $postStx) ?_ ?_ ?_ ?_ ?_) ?_))
    onGoals do
      if (← getSyncArgs?).isSome then
        roofSyncCore
      else
        solveSyncSideGoal

elab "roof_sync_split" : tactic =>
  runSyncSplit none

elab "roof_sync_split" "(" "post" ":=" postStx:term ")" : tactic =>
  runSyncSplit (some postStx)

/-- Structural automation for `GCostBound` goals: unfolds AST & dimension eval, splits the 7
`HardwareCost` fields, and discharges linear goals via `omega`, leaving non-trivial bounds open. -/
syntax "roof_cost" (" using " "[" ident,* "]")? : tactic

elab_rules : tactic
  | `(tactic| roof_cost $[using [$ids:ident,*]]?) => do
      evalTactic (← `(tactic| unfold RoofLean.Lang.GCostBound RoofLean.Lang.HardwareCost.le))
      if let some extra := ids then
        let extraArr := extra.getElems
        for id in extraArr do
          try evalTactic (← `(tactic| unfold $id:ident)) catch _ => pure ()
      evalTactic (← `(tactic|
        simp only [RoofLean.Lang.stmtCost, RoofLean.Lang.GDimExpr.eval,
                   RoofLean.HardwareCost.seq, RoofLean.HardwareCost.par,
                   RoofLean.HardwareCost.repeatN, RoofLean.HardwareCost.parN,
                   RoofLean.HardwareCost.zero, RoofLean.Lang.HardwareCost.maxCost,
                   RoofLean.HardwareCost.add_def]))
      evalTactic (← `(tactic| repeat' apply And.intro))
      onGoals (try evalTactic (← `(tactic| omega)) catch _ => pure ())

/-- Structural automation for `GLayoutSafe` and `GRealizable` goals, leaving symbolic gaps open. -/
syntax "roof_layout" (" using " "[" ident,* "]")? : tactic

elab_rules : tactic
  | `(tactic| roof_layout $[using [$ids:ident,*]]?) => do
      if let some extra := ids then
        for id in extra.getElems do
          try evalTactic (← `(tactic| unfold $id:ident)) catch _ => pure ()
      onGoals do
        let target ← instantiateMVars (← getMainTarget)
        if target.isAppOf ``RoofLean.Lang.GLayoutSafe then
          evalTactic (← `(tactic|
            simp only [RoofLean.Lang.GLayoutSafe, RoofLean.Lang.GWidth.dwords,
                       RoofLean.Lang.allValidValuSrcs, RoofLean.Lang.isValidValuSrc,
                       RoofLean.Lang.isVgprSrc, RoofLean.Lang.valuSrcSgprCount,
                       RoofLean.AMDGPU.cdna3LdsBytesMax]))
          evalTactic (← `(tactic| repeat' apply And.intro))
          onGoals do
            try evalTactic (← `(tactic| decide))
            catch _ => try evalTactic (← `(tactic| omega)) catch _ => pure ()
        else if target.isAppOf ``RoofLean.Lang.GAbiValid then
          evalTactic (← `(tactic|
            simp only [RoofLean.Lang.GAbiValid, RoofLean.Lang.allKernArgsValid,
                       RoofLean.Lang.kernArgValid]))
          evalTactic (← `(tactic| repeat' apply And.intro))
          onGoals do
            try evalTactic (← `(tactic| decide))
            catch _ => try evalTactic (← `(tactic| omega)) catch _ => pure ()
        else if target.isAppOf ``RoofLean.Lang.GRealizable then
          evalTactic (← `(tactic|
            simp only [RoofLean.Lang.GRealizable, RoofLean.Lang.GKernel.usedVgprs,
                       RoofLean.Lang.GKernel.usedAgprs, RoofLean.Lang.GKernel.usedSgprs,
                       RoofLean.Lang.GStmt.maxVgprUsed, RoofLean.Lang.GStmt.maxAgprUsed,
                       RoofLean.Lang.GStmt.maxSgprUsed, RoofLean.Lang.GStmt.maxList,
                       RoofLean.Lang.GRegSpan.maxVgprEnd, RoofLean.Lang.GRegSpan.maxAgprEnd,
                       RoofLean.Lang.GRegSpan.maxSgprEnd,
                       RoofLean.Lang.GValuSrc.maxVgprEnd, RoofLean.Lang.GValuSrc.maxAgprEnd,
                       RoofLean.Lang.GValuSrc.maxSgprEnd, RoofLean.AMDGPU.cdna3LdsBytesMax,
                       RoofLean.AMDGPU.cdna3TotalVecRegsPerSimd, RoofLean.AMDGPU.cdna3MaxSgprs,
                       RoofLean.AMDGPU.cdna3WavesPerSimd, RoofLean.AMDGPU.cdna3VecRegGranule,
                       RoofLean.AMDGPU.rdna3MaxSgprs, RoofLean.AMDGPU.rdna3MaxVgprs,
                       RoofLean.AMDGPU.rdna3WavesPerSimd, RoofLean.AMDGPU.rdna3MaxWavesPerSimd,
                       RoofLean.AMDGPU.rdna3TotalVgprsPerSimd, RoofLean.AMDGPU.rdna3VgprAllocGranule,
                       RoofLean.Lang.gfx942_beq_gfx1100_false,
                       beq_self_eq_true, Bool.false_eq_true, ↓reduceIte]))
          evalTactic (← `(tactic| repeat' apply And.intro))
          onGoals do
            try evalTactic (← `(tactic| decide))
            catch _ => try evalTactic (← `(tactic| omega)) catch _ => pure ()

/-- Structural Hoare/WP stepper for `GTotalContract`. -/
partial def roofVcCore : TacticM Unit := withMainContext do
  let tgt0 := (← instantiateMVars (← getMainTarget)).consumeMData.headBeta.consumeMData
  if tgt0.isForall then
    let isContract ← forallTelescope tgt0 fun xs body =>
      return !xs.isEmpty && body.consumeMData.headBeta.consumeMData.isAppOf ``RoofLean.Lang.GTotalContract
    if isContract then
      try evalTactic (← `(tactic| intros)) catch _ => pure ()
  let _ ← exposeStmtAt ``RoofLean.Lang.GTotalContract 3
  let target := (← instantiateMVars (← getMainTarget)).consumeMData.headBeta.consumeMData
  unless target.isAppOf ``RoofLean.Lang.GTotalContract do return
  let args := target.getAppArgs
  let some stmt := args[3]? | return
  let .const sName _ := stmt.consumeMData.getAppFn | return
  if sName == ``RoofLean.Lang.GStmt.skip then
    evalTactic (← `(tactic| apply RoofLean.Lang.GTotalContract.skip))
  else if sName == ``RoofLean.Lang.GStmt.comment then
    evalTactic (← `(tactic| apply RoofLean.Lang.GTotalContract.comment))
  else if sName == ``RoofLean.Lang.GStmt.seq then
    evalTactic (← `(tactic| apply RoofLean.Lang.GTotalContract.seq))
    onGoals roofVcCore
  else if sName == ``RoofLean.Lang.GStmt.ctaGrid then
    evalTactic (← `(tactic| apply RoofLean.Lang.GTotalContract.ctaGrid))
    onGoals roofVcCore
  else if sName == ``RoofLean.Lang.GStmt.call then
    evalTactic (← `(tactic| apply RoofLean.Lang.GTotalContract.call))
    onGoals roofVcCore
  else if sName == ``RoofLean.Lang.GStmt.ifScalar then
    evalTactic (← `(tactic| apply RoofLean.Lang.GTotalContract.ifScalar))
    onGoals roofVcCore
  else if sName == ``RoofLean.Lang.GStmt.predSplit then
    evalTactic (← `(tactic| apply RoofLean.Lang.GTotalContract.predSplit))
    onGoals roofVcCore
  else
    return

elab "roof_vc" : tactic =>
  onGoals roofVcCore

elab "roof_vc_loop " inv:term : tactic =>
  onGoals do
    let _ ← exposeStmtAt ``RoofLean.Lang.GTotalContract 3
    evalTactic (← `(tactic| apply RoofLean.Lang.GTotalContract.forRange (I := $inv)))
    onGoals roofVcCore

elab "roof_asymptotic" : tactic =>
  onGoals do
    let target ← instantiateMVars (← getMainTarget)
    if target.isAppOf ``RoofLean.Lang.IsLittleO_nat then
      try
        evalTactic (← `(tactic| exact RoofLean.Lang.IsLittleO_nat.linear_vs_sq _))
      catch _ => pure ()
    else if target.isAppOf ``RoofLean.Lang.IsBigO_nat then
      try
        evalTactic (← `(tactic|
          first
          | exact RoofLean.Lang.IsBigO_nat.refl _
          | exact RoofLean.Lang.IsBigO_nat.triangular))
      catch _ => pure ()

end RoofLean.Lang.Tactic
