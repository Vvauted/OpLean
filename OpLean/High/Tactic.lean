/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public meta import Lean.Elab.Tactic
public import OpLean.High.Refinement
public import OpLean.High.MatrixRefinement
public import OpLean.Lang.Tactic

/-!
# High-Level WP Automation for `StrongIR` (`OpLean.High.Tactic`)

Structural proof-automation tactics stepping `HExecWP` (`h_wp`) and multi-wave `HWgExec`
(`h_wg_wp`) goals forward symbolically across `parGrid`, `seq`, `skip`, `syncThreads`,
`loadTile`, `storeTile`, `tileMap`, `tileReduce`, and `condBranch` splits — eliminating all manual
intermediate state construction (`st1`, `st2`, ...) and leaving only clean high-level mathematical /
algebraic obligations.
-/

public meta section

namespace OpLean.High.Tactic

open Lean Meta Elab Tactic
open OpLean.Lang.Tactic

private def runHWpLeaf (isWg : Bool) (n : Name) : TacticM Bool := do
  if n == ``OpLean.High.HStmt.skip then
    if isWg then evalTactic (← `(tactic| apply OpLean.High.HWgExec.skip))
    else evalTactic (← `(tactic| apply OpLean.High.HExecWP.skip))
    return true
  else if n == ``OpLean.High.HStmt.syncThreads then
    if isWg then evalTactic (← `(tactic| apply OpLean.High.HWgExec.syncThreads))
    else evalTactic (← `(tactic| apply OpLean.High.HExecWP.syncThreads))
    return true
  else if n == ``OpLean.High.HStmt.loadTile then
    if isWg then evalTactic (← `(tactic| apply OpLean.High.HWgExec.loadTile))
    else evalTactic (← `(tactic| apply OpLean.High.HExecWP.loadTile))
    return true
  else if n == ``OpLean.High.HStmt.tileMap then
    if isWg then evalTactic (← `(tactic| apply OpLean.High.HWgExec.tileMap))
    else evalTactic (← `(tactic| apply OpLean.High.HExecWP.tileMap))
    return true
  else if n == ``OpLean.High.HStmt.tileReduce then
    if isWg then evalTactic (← `(tactic| apply OpLean.High.HWgExec.tileReduce))
    else evalTactic (← `(tactic| apply OpLean.High.HExecWP.tileReduce))
    return true
  else if n == ``OpLean.High.HStmt.storeTile then
    if isWg then evalTactic (← `(tactic| apply OpLean.High.HWgExec.storeTile))
    else evalTactic (← `(tactic| apply OpLean.High.HExecWP.storeTile))
    return true
  else if n == ``OpLean.High.HStmt.loadTileTail then
    if !isWg then
      evalTactic (← `(tactic| apply OpLean.High.HExecWP.loadTileTail))
      return true
    else return false
  else if n == ``OpLean.High.HStmt.storeTileTail then
    if !isWg then
      evalTactic (← `(tactic| apply OpLean.High.HExecWP.storeTileTail))
      return true
    else return false
  else
    return false

private def getStmtHeadName? (headName : Name) (stmtPos : Nat) : TacticM (Option (Name × Lean.Expr)) :=
  withMainContext do
    let some _ ← exposeStmtAt headName stmtPos | return none
    let target := (← instantiateMVars (← getMainTarget)).consumeMData.headBeta.consumeMData
    let args := target.getAppArgs
    let some stExpr := args[stmtPos]? | return none
    let stWhnf ← whnf stExpr
    let .const sName _ := stWhnf.consumeMData.getAppFn | return none
    return some (sName, stWhnf)

/-- Recursive high-level WP stepper parameterized over single-wave `HExecWP` (`isWg = false`)
or schedule-universal multi-wave `HWgExec` (`isWg = true`). -/
partial def stepHighWpCore (isWg : Bool) : TacticM Unit := withMainContext do
  let headName := if isWg then ``OpLean.High.HWgExec else ``OpLean.High.HExecWP
  let stmtPos := if isWg then 4 else 2
  let some (sName, stWhnf) ← getStmtHeadName? headName stmtPos | return
  if sName == ``OpLean.High.HStmt.parGrid then
    if isWg then evalTactic (← `(tactic| apply OpLean.High.HWgExec.parGrid))
    else evalTactic (← `(tactic| apply OpLean.High.HExecWP.parGrid))
    onGoals (stepHighWpCore isWg)
  else if sName == ``OpLean.High.HStmt.condBranch then
    if isWg then evalTactic (← `(tactic| apply OpLean.High.HWgExec.condBranch))
    else evalTactic (← `(tactic| apply OpLean.High.HExecWP.condBranch))
    onGoals do
      let introduced ← try
        let (fv, g') ← (← getMainGoal).intro1
        replaceMainGoal [g']
        pure (some fv)
      catch _ => pure none
      stepHighWpCore isWg
      if let some fv := introduced then
        onGoals do
          let g ← getMainGoal
          try
            let (_, g') ← g.revert #[fv]
            replaceMainGoal [g']
            (try evalTactic (← `(tactic| dsimp only)) catch _ => pure ())
          catch _ => pure ()
  else if sName == ``OpLean.High.HStmt.seq then
    let sArgs := stWhnf.getAppArgs
    if sArgs.size < 2 then return
    let s1Whnf ← whnf sArgs[0]!
    let .const s1Name _ := s1Whnf.consumeMData.getAppFn | return
    if s1Name == ``OpLean.High.HStmt.seq then
      if isWg then evalTactic (← `(tactic| apply OpLean.High.HWgExec.seq_assoc))
      else evalTactic (← `(tactic| apply OpLean.High.HExecWP.seq_assoc))
      onGoals (stepHighWpCore isWg)
    else if s1Name == ``OpLean.High.HStmt.condBranch then
      if isWg then evalTactic (← `(tactic| apply OpLean.High.HWgExec.seq_condBranch))
      else evalTactic (← `(tactic| apply OpLean.High.HExecWP.seq_condBranch))
      onGoals do
        let introduced ← try
          let (fv, g') ← (← getMainGoal).intro1
          replaceMainGoal [g']
          pure (some fv)
        catch _ => pure none
        stepHighWpCore isWg
        if let some fv := introduced then
          onGoals do
            let g ← getMainGoal
            try
              let (_, g') ← g.revert #[fv]
              replaceMainGoal [g']
              (try evalTactic (← `(tactic| dsimp only)) catch _ => pure ())
            catch _ => pure ()
    else
      if isWg && s1Name == ``OpLean.High.HStmt.storeTile then
        return
      if isWg then
        evalTactic (← `(tactic| apply OpLean.High.HWgExec.seq_let))
      else
        evalTactic (← `(tactic| apply OpLean.High.HExecWP.seq_let))
      let goals ← getUnsolvedGoals
      match goals with
      | g1 :: g2 :: rest =>
          setGoals [g1]
          let ok ← runHWpLeaf isWg s1Name
          if ok then
            try evalTactic (← `(tactic| rfl)) catch _ => pure ()
          let g1Rem ← getUnsolvedGoals
          let mut tailRest : List MVarId := []
          for m in rest do
            unless ← m.isAssigned do
              tailRest := tailRest ++ [m]
          setGoals [g2]
          try evalTactic (← `(tactic| dsimp only)) catch _ => pure ()
          onGoals (stepHighWpCore isWg)
          let g2Rem ← getUnsolvedGoals
          setGoals (g1Rem ++ g2Rem ++ tailRest)
      | _ => return
  else
    let ok ← runHWpLeaf isWg sName
    if ok then
      onGoals do
        try evalTactic (← `(tactic| dsimp only)) catch _ => pure ()

/-- Automated symbolic weakest-precondition stepper for single-wave `HExecWP` goals. -/
elab "h_wp" : tactic =>
  onGoals (stepHighWpCore false)

/-- Automated symbolic weakest-precondition stepper for multi-wave `HWgExec` goals. -/
elab "h_wg_wp" : tactic =>
  onGoals (stepHighWpCore true)

private def runHMatWpLeaf (n : Name) : TacticM Bool := do
  if n == ``OpLean.High.HStmt.skip then
    evalTactic (← `(tactic| apply OpLean.High.HMatrixExecWP.skip))
    return true
  else if n == ``OpLean.High.HStmt.syncThreads then
    evalTactic (← `(tactic| apply OpLean.High.HMatrixExecWP.syncThreads))
    return true
  else if n == ``OpLean.High.HStmt.tileZero then
    evalTactic (← `(tactic| apply OpLean.High.HMatrixExecWP.tileZero))
    return true
  else if n == ``OpLean.High.HStmt.loadMatrixTile then
    evalTactic (← `(tactic| apply OpLean.High.HMatrixExecWP.loadMatrixTile))
    return true
  else if n == ``OpLean.High.HStmt.stageToSmem then
    evalTactic (← `(tactic| apply OpLean.High.HMatrixExecWP.stageToSmem))
    return true
  else if n == ``OpLean.High.HStmt.loadFromSmem then
    evalTactic (← `(tactic| apply OpLean.High.HMatrixExecWP.loadFromSmem))
    return true
  else if n == ``OpLean.High.HStmt.tileContract then
    evalTactic (← `(tactic| apply OpLean.High.HMatrixExecWP.tileContract))
    return true
  else if n == ``OpLean.High.HStmt.storeMatrixTile then
    evalTactic (← `(tactic| apply OpLean.High.HMatrixExecWP.storeMatrixTile))
    return true
  else
    return false

/-- Recursive high-level WP stepper for double-buffered Wave32 tensor-core `HMatrixExecWP` goals. -/
partial def stepMatrixWpCore : TacticM Unit := withMainContext do
  let some (sName, stWhnf) ← getStmtHeadName? ``OpLean.High.HMatrixExecWP 1 | return
  if sName == ``OpLean.High.HStmt.parGrid then
    evalTactic (← `(tactic| apply OpLean.High.HMatrixExecWP.parGrid))
    onGoals stepMatrixWpCore
  else if sName == ``OpLean.High.HStmt.seq then
    let sArgs := stWhnf.getAppArgs
    if sArgs.size < 2 then return
    let s1Whnf ← whnf sArgs[0]!
    let .const s1Name _ := s1Whnf.consumeMData.getAppFn | return
    if s1Name == ``OpLean.High.HStmt.seq then
      evalTactic (← `(tactic| apply OpLean.High.HMatrixExecWP.seq_assoc))
      onGoals stepMatrixWpCore
    else
      evalTactic (← `(tactic| apply OpLean.High.HMatrixExecWP.seq_let))
      let goals ← getUnsolvedGoals
      match goals with
      | g1 :: g2 :: rest =>
          setGoals [g1]
          let ok ← runHMatWpLeaf s1Name
          if ok then
            if s1Name == ``OpLean.High.HStmt.loadMatrixTile then
              try evalTactic (← `(tactic| refine ⟨?_, rfl⟩)) catch _ => pure ()
            else if s1Name == ``OpLean.High.HStmt.storeMatrixTile then
              try evalTactic (← `(tactic| refine ⟨?_, ?_, rfl⟩)) catch _ => pure ()
            else
              try evalTactic (← `(tactic| rfl)) catch _ => pure ()
          let g1Rem ← getUnsolvedGoals
          let mut tailRest : List MVarId := []
          for m in rest do
            unless ← m.isAssigned do
              tailRest := tailRest ++ [m]
          setGoals [g2]
          try evalTactic (← `(tactic| dsimp only)) catch _ => pure ()
          onGoals stepMatrixWpCore
          let g2Rem ← getUnsolvedGoals
          setGoals (g1Rem ++ g2Rem ++ tailRest)
      | _ => return
  else
    let ok ← runHMatWpLeaf sName
    if ok then
      onGoals do
        try evalTactic (← `(tactic| dsimp only)) catch _ => pure ()

/-- Automated symbolic weakest-precondition stepper for `HMatrixExecWP` goals. -/
elab "h_mat_wp" : tactic =>
  onGoals stepMatrixWpCore

end OpLean.High.Tactic
