/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public meta import Lean.Elab.Tactic
public import OpLean.High.Refinement
public import OpLean.High.MatrixRefinement
public import OpLean.High.MatrixAuto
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

-- ===========================================================================
-- Multi-Wave `HWgMatrixExecWP` & Frame-Chain Proof Automation
-- ===========================================================================

private def dischargeIntervalGuard (guardType : Lean.Expr) : TacticM (Option Lean.Expr) := do
  let saved ← saveState
  try
    let mvar ← mkFreshExprSyntheticOpaqueMVar guardType
    let oldGoals ← getUnsolvedGoals
    setGoals [mvar.mvarId!]
    evalTactic (← `(tactic| try dsimp only))
    evalTactic (← `(tactic| try simp only [OpLean.High.tileRegBase_vec, OpLean.High.tileRegBase_acc, OpLean.High.tileRegDwords_vec, OpLean.High.tileRegDwords_acc]))
    try
      evalTactic (← `(tactic| (first | left; omega | right; omega)))
    catch _ =>
      let lctx ← getLCtx
      for ldecl in lctx do
        if ldecl.isImplementationDetail then continue
        let ty ← whnf (← instantiateMVars ldecl.type)
        if ty.isAppOf ``Or then
          let s1 ← saveState
          try
            let g :: _ ← getUnsolvedGoals | break
            let sub ← g.cases ldecl.fvarId
            setGoals (sub.toList.map (·.mvarId))
            evalTactic (← `(tactic| all_goals (first | left; omega | right; omega)))
            if (← getUnsolvedGoals).isEmpty then break
            restoreState s1
          catch _ =>
            restoreState s1
    if (← getUnsolvedGoals).isEmpty then
      let res ← instantiateMVars mvar
      setGoals oldGoals
      return some res
    else
      restoreState saved
      return none
  catch _ =>
    restoreState saved
    return none

private partial def collectMetaEdges : TacticM (List (Lean.Expr × Lean.Expr × Lean.Expr)) := do
  let lctx ← getLCtx
  let mut edges : List (Lean.Expr × Lean.Expr × Lean.Expr) := []
  for ldecl in lctx do
    if ldecl.isImplementationDetail then continue
    let ty ← instantiateMVars ldecl.type
    let tyClean := ty.consumeMData
    if tyClean.isAppOfArity ``OpLean.High.WgStateMetaEq 3 then
      let args := tyClean.getAppArgs
      let s1 := args[1]!
      let s0 := args[2]!
      let pf := ldecl.toExpr
      edges := edges ++ [(s1, s0, pf), (s0, s1, ← mkAppM ``OpLean.High.WgStateMetaEq.symm #[pf])]
    else if tyClean.isAppOfArity ``Eq 3 then
      let args := tyClean.getAppArgs
      let eqTy ← whnf args[0]!
      if eqTy.isAppOf ``OpLean.High.HWgMatrixState then
        let s1 := args[1]!
        let s0 := args[2]!
        let pf1 ← mkAppM ``OpLean.High.WgStateMetaEq.of_eq #[ldecl.toExpr]
        let pf2 ← mkAppM ``OpLean.High.WgStateMetaEq.symm #[pf1]
        edges := edges ++ [(s1, s0, pf1), (s0, s1, pf2)]
  return edges

private partial def bfsComposePath (compose : Lean.Expr → Lean.Expr → MetaM Lean.Expr)
    (edges : List (Lean.Expr × Lean.Expr × Lean.Expr))
    (queue : List (Lean.Expr × Lean.Expr)) (visited : List Lean.Expr)
    (target : Lean.Expr) : MetaM (Option Lean.Expr) := do
  match queue with
  | [] => return none
  | (cur, pf) :: rest =>
      if ← isDefEq cur target then
        return some pf
      let mut nextQ := rest
      let mut nextVis := visited
      for (a, b, edgePf) in edges do
        if ← isDefEq cur a then
          let mut seen := false
          for v in nextVis do
            if ← isDefEq b v then
              seen := true
              break
          if !seen then
            let compPf ← compose pf edgePf
            if ← isDefEq b target then
              return some compPf
            nextVis := nextVis ++ [b]
            nextQ := nextQ ++ [(b, compPf)]
      bfsComposePath compose edges nextQ nextVis target

private def bfsMetaPath (edges : List (Lean.Expr × Lean.Expr × Lean.Expr))
    (start reflPf target : Lean.Expr) : MetaM (Option Lean.Expr) :=
  bfsComposePath (fun pf edgePf => mkAppM ``OpLean.High.WgStateMetaEq.trans #[pf, edgePf])
    edges [(start, reflPf)] [start] target

private def metaProjName? (fnName : Name) : Option Name :=
  if fnName == ``OpLean.High.HWgMatrixState.hbm then some ``OpLean.High.WgStateMetaEq.hbm
  else if fnName == ``OpLean.High.HWgMatrixState.wgX then some ``OpLean.High.WgStateMetaEq.wgX
  else if fnName == ``OpLean.High.HWgMatrixState.wgY then some ``OpLean.High.WgStateMetaEq.wgY
  else if fnName == ``OpLean.High.HWgMatrixState.ptrs then some ``OpLean.High.WgStateMetaEq.ptrs
  else if fnName == ``OpLean.High.HWgMatrixState.u32s then some ``OpLean.High.WgStateMetaEq.u32s
  else if fnName == ``OpLean.High.HWgMatrixState.loopIters then some ``OpLean.High.WgStateMetaEq.loopIters
  else if fnName == ``OpLean.High.HWgMatrixState.loopLims then some ``OpLean.High.WgStateMetaEq.loopLims
  else none

/-- Discharges `WgStateMetaEq s1 s0` or any metadata field equality (`hbm`, `wgX`, `wgY`,
`ptrs`, `u32s`, `loopIters`, `loopLims`, including `s1.ptrs idx = p` or chaining to a root hypothesis)
via BFS over `WgStateMetaEq` / `HWgMatrixState` equalities in the local context. -/
elab "wg_meta" : tactic => withMainContext do
  let target := (← instantiateMVars (← getMainTarget)).consumeMData
  let edges ← collectMetaEdges
  if target.isAppOfArity ``OpLean.High.WgStateMetaEq 3 then
    let args := target.getAppArgs
    let s1 := args[1]!
    let s0 := args[2]!
    let reflPf ← mkAppM ``OpLean.High.WgStateMetaEq.refl #[s1]
    let some pf ← bfsMetaPath edges s1 reflPf s0
      | throwError "wg_meta: could not find WgStateMetaEq path between states"
    closeMainGoal `wg_meta pf
    return
  if target.isAppOfArity ``Eq 3 then
    let eqArgs := target.getAppArgs
    let lhs := eqArgs[1]!.consumeMData
    let rhs := eqArgs[2]!.consumeMData
    let lhsFn := lhs.getAppFn
    let .const fnName _ := lhsFn | throwError "wg_meta: unsupported goal shape"
    let some projName := metaProjName? fnName
      | throwError "wg_meta: unsupported equality LHS `{fnName}`"
    let lhsArgs := lhs.getAppArgs
    if lhsArgs.size < 2 then throwError "wg_meta: malformed state projection"
    let sEnd := lhsArgs[1]!
    let extraArgs := lhsArgs.extract 2 lhsArgs.size
    let reflPf ← mkAppM ``OpLean.High.WgStateMetaEq.refl #[sEnd]
    let buildProjEq (metaPf : Lean.Expr) : MetaM Lean.Expr := do
      let mut eqPf ← mkAppM projName #[metaPf]
      for a in extraArgs do
        eqPf ← mkAppM ``congrFun #[eqPf, a]
      return eqPf
    -- Direct check if RHS is also a projection of some reachable state `sStart`
    let rhsFn := rhs.getAppFn
    if let .const rName _ := rhsFn then
      if rName == fnName then
        let rhsArgs := rhs.getAppArgs
        if rhsArgs.size == lhsArgs.size then
          let sStart := rhsArgs[1]!
          if let some metaPf ← bfsMetaPath edges sEnd reflPf sStart then
            let eqPf ← buildProjEq metaPf
            closeMainGoal `wg_meta eqPf
            return
    -- Otherwise scan local context for `h0 : sStart.<field> ... = rhs` (or `rhs = ...`)
    let lctx ← getLCtx
    for ldecl in lctx do
      if ldecl.isImplementationDetail then continue
      let hTy := (← instantiateMVars ldecl.type).consumeMData
      if hTy.isAppOfArity ``Eq 3 then
        let hArgs := hTy.getAppArgs
        let tryDir (hl hr : Lean.Expr) (hPf : Lean.Expr) : MetaM (Option Lean.Expr) := do
          let hl := hl.consumeMData
          if hl.getAppFn.constName? == some fnName then
            let hLArgs := hl.getAppArgs
            if hLArgs.size == lhsArgs.size then
              let mut argsOk := ← isDefEq hr rhs
              if argsOk then
                for i in [2:lhsArgs.size] do
                  unless ← isDefEq hLArgs[i]! lhsArgs[i]! do
                    argsOk := false
                    break
              if argsOk then
                let sStart := hLArgs[1]!
                if let some metaPf ← bfsMetaPath edges sEnd reflPf sStart then
                  let projPf ← buildProjEq metaPf
                  return some (← mkEqTrans projPf hPf)
          return none
        if let some sol ← tryDir hArgs[1]! hArgs[2]! ldecl.toExpr then
          closeMainGoal `wg_meta sol
          return
        if let some sol ← tryDir hArgs[2]! hArgs[1]! (← mkEqSymm ldecl.toExpr) then
          closeMainGoal `wg_meta sol
          return
    throwError "wg_meta: could not close metadata goal"
  else
    throwError "wg_meta: expected WgStateMetaEq or field equality"

private inductive LdsStepEdge where
  | eq (s1 s0 pf : Lean.Expr)
  | frame (s1 s0 lo hi pf : Lean.Expr)

private partial def collectLdsEdges : TacticM (List LdsStepEdge × List (Lean.Expr × Lean.Expr × Lean.Expr)) := do
  let lctx ← getLCtx
  let mut allEdges : List LdsStepEdge := []
  let mut eqEdges : List (Lean.Expr × Lean.Expr × Lean.Expr) := []
  for ldecl in lctx do
    if ldecl.isImplementationDetail then continue
    let ty := (← instantiateMVars ldecl.type).consumeMData
    if ty.isAppOfArity ``OpLean.High.LdsFrame 5 then
      let args := ty.getAppArgs
      allEdges := allEdges ++ [.frame args[1]! args[2]! args[3]! args[4]! ldecl.toExpr]
    else if ty.isAppOfArity ``Eq 3 then
      let args := ty.getAppArgs
      let lhs := args[1]!.consumeMData
      let rhs := args[2]!.consumeMData
      if lhs.isAppOfArity ``OpLean.High.HWgMatrixState.lds 2 &&
         rhs.isAppOfArity ``OpLean.High.HWgMatrixState.lds 2 then
        let s1 := lhs.getAppArgs[1]!
        let s0 := rhs.getAppArgs[1]!
        let pf := ldecl.toExpr
        let sym ← mkEqSymm pf
        eqEdges := eqEdges ++ [(s1, s0, pf), (s0, s1, sym)]
        allEdges := allEdges ++ [.eq s1 s0 pf, .eq s0 s1 sym]
  return (allEdges, eqEdges)

private partial def bfsLdsAtAddr (edges : List LdsStepEdge) (addr : Lean.Expr)
    (queue : List (Lean.Expr × Lean.Expr)) (visited : List Lean.Expr)
    (target? : Option Lean.Expr) : TacticM (List (Lean.Expr × Lean.Expr)) := do
  match queue with
  | [] => return []
  | (cur, pf) :: rest =>
      let mut res : List (Lean.Expr × Lean.Expr) := [(cur, pf)]
      if let some tgt := target? then
        if ← isDefEq cur tgt then
          return [(cur, pf)]
      let mut nextQ := rest
      let mut nextVis := visited
      for e in edges do
        match e with
        | .eq a b edgePf =>
            if ← isDefEq cur a then
              let mut seen := false
              for v in nextVis do
                if ← isDefEq b v then seen := true; break
              if !seen then
                let addrEq ← mkAppM ``congrFun #[edgePf, addr]
                let compPf ← mkEqTrans pf addrEq
                nextVis := nextVis ++ [b]
                nextQ := nextQ ++ [(b, compPf)]
                res := res ++ [(b, compPf)]
                if let some tgt := target? then
                  if ← isDefEq b tgt then
                    return [(b, compPf)]
        | .frame a b lo hi frPf =>
            if ← isDefEq cur a then
              let mut seen := false
              for v in nextVis do
                if ← isDefEq b v then seen := true; break
              if !seen then
                let guard ← mkAppM ``Or #[← mkAppM ``LT.lt #[addr, lo], ← mkAppM ``LE.le #[hi, addr]]
                if let some gPf ← dischargeIntervalGuard guard then
                  let stepEq ← mkAppM ``OpLean.High.LdsFrame.lds_eq #[frPf, addr, gPf]
                  let compPf ← mkEqTrans pf stepEq
                  nextVis := nextVis ++ [b]
                  nextQ := nextQ ++ [(b, compPf)]
                  res := res ++ [(b, compPf)]
                  if let some tgt := target? then
                    if ← isDefEq b tgt then
                      return [(b, compPf)]
      let more ← bfsLdsAtAddr edges addr nextQ nextVis target?
      return res ++ more

/-- Discharges `s1.lds = s0.lds` or pointwise `s1.lds addr = s0.lds addr` across `LdsFrame` steps. -/
elab "wg_lds_eq" : tactic => withMainContext do
  let target := (← instantiateMVars (← getMainTarget)).consumeMData
  let (allEdges, eqEdges) ← collectLdsEdges
  if target.isAppOfArity ``Eq 3 then
    let eqArgs := target.getAppArgs
    let lhs := eqArgs[1]!.consumeMData
    let rhs := eqArgs[2]!.consumeMData
    if lhs.isAppOfArity ``OpLean.High.HWgMatrixState.lds 2 &&
       rhs.isAppOfArity ``OpLean.High.HWgMatrixState.lds 2 then
      let s1 := lhs.getAppArgs[1]!
      let s0 := rhs.getAppArgs[1]!
      let refl ← mkEqRefl lhs
      let some pf ← bfsComposePath mkEqTrans eqEdges [(s1, refl)] [s1] s0
        | throwError "wg_lds_eq: no pure lds equality path"
      closeMainGoal `wg_lds_eq pf
      return
    if lhs.isAppOfArity ``OpLean.High.HWgMatrixState.lds 3 &&
       rhs.isAppOfArity ``OpLean.High.HWgMatrixState.lds 3 then
      let s1 := lhs.getAppArgs[1]!
      let addr1 := lhs.getAppArgs[2]!
      let s0 := rhs.getAppArgs[1]!
      let addr0 := rhs.getAppArgs[2]!
      unless ← isDefEq addr1 addr0 do
        throwError "wg_lds_eq: LDS address mismatch"
      let refl ← mkEqRefl lhs
      let found ← bfsLdsAtAddr allEdges addr1 [(s1, refl)] [s1] (some s0)
      for (st, pf) in found do
        if ← isDefEq st s0 then
          closeMainGoal `wg_lds_eq pf
          return
      throwError "wg_lds_eq: could not prove LDS preservation at target address"
  throwError "wg_lds_eq: expected `s1.lds = s0.lds` or `s1.lds a = s0.lds a`"

private inductive VRegEdge where
  | eq (s1 s0 pf : Lean.Expr)
  | frame (s1 s0 lo hi pf : Lean.Expr)

private partial def collectVRegEdges : TacticM (List VRegEdge) := do
  let lctx ← getLCtx
  let mut edges : List VRegEdge := []
  for ldecl in lctx do
    if ldecl.isImplementationDetail then continue
    let ty := (← instantiateMVars ldecl.type).consumeMData
    if ty.isAppOfArity ``OpLean.High.VRegFrame 5 then
      let args := ty.getAppArgs
      edges := edges ++ [.frame args[1]! args[2]! args[3]! args[4]! ldecl.toExpr]
    else if ty.isAppOfArity ``Eq 3 then
      let args := ty.getAppArgs
      let lhs := args[1]!.consumeMData
      let rhs := args[2]!.consumeMData
      if lhs.isAppOfArity ``OpLean.High.HWgMatrixState.vregs 2 &&
         rhs.isAppOfArity ``OpLean.High.HWgMatrixState.vregs 2 then
        let s1 := lhs.getAppArgs[1]!
        let s0 := rhs.getAppArgs[1]!
        let pf := ldecl.toExpr
        let sym ← mkEqSymm pf
        edges := edges ++ [.eq s1 s0 pf, .eq s0 s1 sym]
  return edges

private partial def bfsVRegReachable (edges : List VRegEdge) (w l r : Lean.Expr)
    (queue : List (Lean.Expr × Lean.Expr)) (visited : List Lean.Expr) :
    TacticM (List (Lean.Expr × Lean.Expr)) := do
  match queue with
  | [] => return []
  | (cur, pf) :: rest =>
      let mut res : List (Lean.Expr × Lean.Expr) := [(cur, pf)]
      let mut nextQ := rest
      let mut nextVis := visited
      for e in edges do
        match e with
        | .eq a b edgePf =>
            if ← isDefEq cur a then
              let mut seen := false
              for v in nextVis do
                if ← isDefEq b v then seen := true; break
              if !seen then
                let eq1 ← mkAppM ``congrFun #[edgePf, w]
                let eq2 ← mkAppM ``congrFun #[eq1, l]
                let eq3 ← mkAppM ``congrFun #[eq2, r]
                let compPf ← mkEqTrans pf eq3
                nextVis := nextVis ++ [b]
                nextQ := nextQ ++ [(b, compPf)]
        | .frame a b lo hi frPf =>
            if ← isDefEq cur a then
              let mut seen := false
              for v in nextVis do
                if ← isDefEq b v then seen := true; break
              if !seen then
                let guard ← mkAppM ``Or #[← mkAppM ``LT.lt #[r, lo], ← mkAppM ``LE.le #[hi, r]]
                if let some gPf ← dischargeIntervalGuard guard then
                  let stepEq ← mkAppM ``OpLean.High.VRegFrame.vregs_eq #[frPf, w, l, r, gPf]
                  let compPf ← mkEqTrans pf stepEq
                  nextVis := nextVis ++ [b]
                  nextQ := nextQ ++ [(b, compPf)]
      let tail ← bfsVRegReachable edges w l r nextQ nextVis
      return res ++ tail

private def extractVRegLhs? (lhs : Lean.Expr) : Option (Lean.Expr × Lean.Expr × Lean.Expr × Lean.Expr) :=
  let lhs := lhs.consumeMData
  if lhs.isAppOfArity ``OpLean.High.HWgMatrixState.vregs 5 then
    let args := lhs.getAppArgs
    some (args[1]!, args[2]!, args[3]!, args[4]!)
  else
    none

private def stripForallsHead : Lean.Expr → Lean.Expr
  | .mdata _ b => stripForallsHead b
  | .forallE _ _ body _ => stripForallsHead body
  | inner => inner

private def tryApplyHyp (curGoal : MVarId) (hyp : Lean.Expr) : TacticM Bool := do
  let s1 ← saveState
  try
    let subgoals ← curGoal.apply hyp
    setGoals subgoals
    evalTactic (← `(tactic|
      all_goals try simp only [OpLean.High.HWgMatrixState.readTile, OpLean.High.tileRegDwords_vec, OpLean.High.tileRegDwords_acc]))
    evalTactic (← `(tactic| all_goals (first | assumption | omega)))
    if (← getUnsolvedGoals).isEmpty then
      return true
    restoreState s1
    return false
  catch _ =>
    restoreState s1
    return false

private def solveWithLocalHyp (newGoal : MVarId) : TacticM Bool := do
  let saved ← saveState
  let oldGoals ← getUnsolvedGoals
  try
    setGoals [newGoal]
    (try evalTactic (← `(tactic| dsimp only [OpLean.High.HWgMatrixState.readTile] at *)) catch _ => pure ())
    let [curGoal] ← getUnsolvedGoals | do setGoals oldGoals; return true
    let found ← curGoal.withContext do
      let lctx ← getLCtx
      for ldecl in lctx do
        if ldecl.isImplementationDetail then continue
        if !(← isProp ldecl.type) then continue
        let tyClean := (← instantiateMVars ldecl.type).consumeMData
        if tyClean.isAppOf ``OpLean.High.VRegFrame ||
           tyClean.isAppOf ``OpLean.High.WgStateMetaEq ||
           tyClean.isAppOf ``OpLean.High.WgLdsStageOk ||
           tyClean.isAppOf ``Or ||
           tyClean.isAppOf ``LT.lt ||
           tyClean.isAppOf ``LE.le ||
           tyClean.isAppOf ``Ne then
          continue
        if (stripForallsHead tyClean).isAppOf ``OpLean.High.HWgMatrixExecWP then
          continue
        if tyClean.isAppOf ``OpLean.High.WgGmemStageOk then
          let okL ← try
            let hL ← mkAppM ``And.left #[ldecl.toExpr]
            tryApplyHyp curGoal hL
          catch _ => pure false
          if okL then return true
          let okR ← try
            let hR ← mkAppM ``And.right #[ldecl.toExpr]
            tryApplyHyp curGoal hR
          catch _ => pure false
          if okR then return true
        else
          if ← tryApplyHyp curGoal ldecl.toExpr then
            return true
      return false
    if found then
      setGoals oldGoals
      return true
    restoreState saved
    return false
  catch _ =>
    restoreState saved
    return false

/-- Automated VGPR preservation and register-invariant forwarding across arbitrary `VRegFrame` chains.
Closes `VRegFrame s1 s0 lo hi`, `∀ w l r, ... → s1.vregs w l r = s0.vregs w l r`, and
`s1.vregs w l r = rhs` (or `s1.readTile w tr l d = rhs`) by BFS over `VRegFrame` and `vregs` equalities. -/
elab "wg_frame" : tactic => withMainContext do
  (try evalTactic (← `(tactic| dsimp only [OpLean.High.VRegFrame])) catch _ => pure ())
  evalTactic (← `(tactic| repeat intro))
  (try evalTactic (← `(tactic| dsimp only [OpLean.High.HWgMatrixState.readTile])) catch _ => pure ())
  withMainContext do
    let target := (← instantiateMVars (← getMainTarget)).consumeMData
    unless target.isAppOfArity ``Eq 3 do
      throwError "wg_frame: expected equality goal after intros"
    let eqArgs := target.getAppArgs
    let lhs := eqArgs[1]!
    let rhs := eqArgs[2]!
    let some (sEnd, w, l, r) := extractVRegLhs? lhs
      | throwError "wg_frame: expected `st.vregs w l r = ...` on LHS"
    let edges ← collectVRegEdges
    let reflPf ← mkEqRefl lhs
    let reach ← bfsVRegReachable edges w l r [(sEnd, reflPf)] [sEnd]
    -- Direct match when RHS is `sStart.vregs w' l' r'`
    if let some (sStart, w', l', r') := extractVRegLhs? rhs then
      if (← isDefEq w w') && (← isDefEq l l') && (← isDefEq r r') then
        for (st, pf) in reach do
          if ← isDefEq st sStart then
            closeMainGoal `wg_frame pf
            return
    -- Otherwise try closing `st.vregs w l r = rhs` using local hypotheses along reachable chain (reverse for root-first)
    for (st, eqPf) in reach.reverse do
      let newLhs ← mkAppM ``OpLean.High.HWgMatrixState.vregs #[st, w, l, r]
      let newGoalType ← mkEq newLhs rhs
      let newMVar ← mkFreshExprSyntheticOpaqueMVar newGoalType
      let fullPf ← mkEqTrans eqPf newMVar
      let ok ← solveWithLocalHyp newMVar.mvarId!
      if ok then
        closeMainGoal `wg_frame (← instantiateMVars fullPf)
        return
    throwError "wg_frame: no valid VRegFrame path closed target"

private def stepWgMatCore : TacticM Bool := withMainContext do
  let some (sName, stWhnf) ← getStmtHeadName? ``OpLean.High.HWgMatrixExecWP 2 | return false
  if sName == ``OpLean.High.HStmt.parGrid then
    evalTactic (← `(tactic| apply OpLean.High.HWgMatrixExecWP.parGrid))
    return true
  else if sName == ``OpLean.High.HStmt.skip then
    evalTactic (← `(tactic| apply OpLean.High.HWgMatrixExecWP.skip))
    return true
  else if sName == ``OpLean.High.HStmt.syncThreads then
    evalTactic (← `(tactic| apply OpLean.High.HWgMatrixExecWP.syncThreads))
    return true
  else if sName == ``OpLean.High.HStmt.tileContract then
    evalTactic (← `(tactic| refine OpLean.High.wgMat_end_tileContract _ _ _ _ _ _ ?_))
    evalTactic (← `(tactic| intros))
    return true
  else if sName == ``OpLean.High.HStmt.seq then
    let sArgs := stWhnf.getAppArgs
    if sArgs.size < 2 then return false
    let s1Whnf ← whnf sArgs[0]!
    let .const s1Name _ := s1Whnf.consumeMData.getAppFn | return false
    if s1Name == ``OpLean.High.HStmt.seq then
      evalTactic (← `(tactic| apply OpLean.High.HWgMatrixExecWP.seq_assoc))
      return true
    else if s1Name == ``OpLean.High.HStmt.skip then
      evalTactic (← `(tactic| apply OpLean.High.wgMat_seq_skip))
      return true
    else if s1Name == ``OpLean.High.HStmt.syncThreads then
      evalTactic (← `(tactic| apply OpLean.High.wgMat_seq_syncThreads))
      return true
    else if s1Name == ``OpLean.High.HStmt.tileZero then
      evalTactic (← `(tactic| refine OpLean.High.wgMat_seq_tileZero _ _ _ ?_))
      evalTactic (← `(tactic| intros))
      return true
    else if s1Name == ``OpLean.High.HStmt.stageToSmem then
      evalTactic (← `(tactic| refine OpLean.High.wgMat_seq_stageToSmem _ _ _ _ _ _ ?_))
      evalTactic (← `(tactic| intros))
      return true
    else if s1Name == ``OpLean.High.HStmt.loadFromSmem then
      evalTactic (← `(tactic| refine OpLean.High.wgMat_seq_loadFromSmem _ _ _ _ _ _ _ ?_))
      evalTactic (← `(tactic| intros))
      return true
    else if s1Name == ``OpLean.High.HStmt.tileMapElem then
      evalTactic (← `(tactic| refine OpLean.High.wgMat_seq_tileMapElem _ _ _ _ _ _ _ ?_))
      evalTactic (← `(tactic| intros))
      return true
    else if s1Name == ``OpLean.High.HStmt.tileRowReduce16 then
      evalTactic (← `(tactic| refine OpLean.High.wgMat_seq_tileRowReduce16 _ _ _ _ _ ?_))
      evalTactic (← `(tactic| intros))
      return true
    else if s1Name == ``OpLean.High.HStmt.tilePackBf16ToSmem then
      evalTactic (← `(tactic| refine OpLean.High.wgMat_seq_tilePackBf16ToSmem _ _ _ _ _ ?_))
      evalTactic (← `(tactic| intros))
      return true
    else if s1Name == ``OpLean.High.HStmt.tileContract then
      evalTactic (← `(tactic| refine OpLean.High.wgMat_seq_tileContract _ _ _ _ _ _ _ ?_))
      evalTactic (← `(tactic| intros))
      return true
    else if s1Name == ``OpLean.High.HStmt.loadMatrixTile then
      try
        evalTactic (← `(tactic|
          refine OpLean.High.wgMat_seq_loadMatrixTile _ _ _ _ _ _ _ _ _ _ _ _ _ ?_ ?_))
      catch _ =>
        evalTactic (← `(tactic|
          refine OpLean.High.wgMat_seq_loadMatrixTile_row _ _ _ _ _ _ _ _ _ _ _ _ _ ?_ ?_))
      let gs ← getUnsolvedGoals
      match gs with
      | gBound :: gCont :: rest =>
          setGoals [gBound]
          try
            evalTactic (← `(tactic| (dsimp; first | assumption | omega)))
          catch _ => pure ()
          let gBoundRem ← getUnsolvedGoals
          setGoals [gCont]
          try
            evalTactic (← `(tactic| intros))
          catch _ => pure ()
          let gContRem ← getUnsolvedGoals
          setGoals (gContRem ++ gBoundRem ++ rest)
          return true
      | _ => return true
    else
      return false
  else
    return false

/-- Single-step symbolic WP stepper for `HWgMatrixExecWP`. -/
elab "h_wg_mat_step" : tactic => do
  let _ ← stepWgMatCore

/-- Automated straight-line ANF-CPS WP stepper for `HWgMatrixExecWP`, stopping cleanly at
`pipelinedLoop`, `storeMatrixTile`, or non-`HWgMatrixExecWP` goals. -/
partial def stepWgMatLoop : TacticM Unit := do
  if ← stepWgMatCore then
    onGoals stepWgMatLoop

elab "h_wg_mat_wp" : tactic =>
  onGoals stepWgMatLoop

end OpLean.High.Tactic
