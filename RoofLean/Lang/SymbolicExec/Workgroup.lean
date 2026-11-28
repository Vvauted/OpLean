/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public meta import Lean.Elab.Tactic
public import RoofLean.Lang.WorkgroupSem
public import RoofLean.Lang.SymbolicExec.BvFrame

/-!
# Schedule-Universal Multi-Wave Proof Automation (`SymbolicExec.Workgroup`)

Zero-Mathlib tactic suite for composing multi-wave `BvWorkgroupState NW W` and `RoofWgWP` proofs:

* `roof_bv_peel`: multi-phase `upd*` state-chain peeling in separate `simp` phases so `decide` and
  `omega` dischargers never collide on `updWmma` vs `updVgprRange`.
* `roof_wg_exec`: unwraps `∃ stF, BvWgExec (compileKernel k) _ stF ∧ _` (via `roofWgWP_init`),
  reduces `.ctaGrid`/`.call` wrappers, steps leading synchronization/noop prefixes (`skip`,
  `comment`, `barrier`, `wait_vm`, `wait_lgkm`, `wait_both`, `wait_vs`), and stops cleanly on
  computation/memory/control-flow goals.
* `roof_wg_split n`: splits a flat sequential `RoofWgWP` or `RoofBvWP` block at statement index `n`
  via `roofWgWP_splitSeqAt` / `roofBvWP_splitSeqAt`.
* `roof_wg_loop inv, n`: applies `roofWgWP_forRange inv n`.
* `roof_wg_pingpong inv, n`: applies `roofWgWP_pingPong inv n`.
* `roof_wg_if` / `roof_wg_if_true` / `roof_wg_if_false`: dispatches `.ifScalar` and `.predSplit`
  workgroup weakest-precondition goals.
* `roof_wg_frame [h] [using [facts...]]`: normalizes workgroup projections (`waveView_*`,
  `privOfWaveState_*`, `setAllWavesScc_*`, `bumpAllWavesIter_*`, `applyWaveResult_*`), runs
  `roof_bv_peel`, and delegates structure/conjunction framing to `roof_bv_frame`.
-/

@[expose] public section

namespace RoofLean.Lang

/-- Multi-phase state-chain peeler separating cross-field `rfl` lemmas, `_v` WMMA rules,
general `updWmma` rules (`decide` + `omega`), and ranged VGPR/SGPR `omega` rules. -/
macro "roof_bv_peel" : tactic =>
  `(tactic| (
    try simp only [
      RoofLean.Lang.privOfWaveState_sgprs, RoofLean.Lang.privOfWaveState_vgprs,
      RoofLean.Lang.privOfWaveState_agprs, RoofLean.Lang.privOfWaveState_scc,
      RoofLean.Lang.privOfWaveState_waveView,
      RoofLean.Lang.waveView_sgprs, RoofLean.Lang.waveView_vgprs,
      RoofLean.Lang.waveView_agprs, RoofLean.Lang.waveView_hbm,
      RoofLean.Lang.waveView_lds, RoofLean.Lang.waveView_kernarg,
      RoofLean.Lang.waveView_scc,
      RoofLean.Lang.setAllWavesScc_hbm, RoofLean.Lang.setAllWavesScc_lds,
      RoofLean.Lang.setAllWavesScc_kernarg,
      RoofLean.Lang.setAllWavesScc_waves_sgprs, RoofLean.Lang.setAllWavesScc_waves_vgprs,
      RoofLean.Lang.setAllWavesScc_waves_agprs, RoofLean.Lang.setAllWavesScc_waves_scc,
      RoofLean.Lang.updSgpr_vgprs, RoofLean.Lang.updSgpr_agprs,
      RoofLean.Lang.updSgpr_hbm, RoofLean.Lang.updSgpr_lds,
      RoofLean.Lang.updSgpr_kernarg, RoofLean.Lang.updSgpr_scc,
      RoofLean.Lang.updSgpr_vgprs_fn, RoofLean.Lang.updSgpr_agprs_fn,
      RoofLean.Lang.updSgpr_hbm_fn, RoofLean.Lang.updSgpr_lds_fn,
      RoofLean.Lang.updSgpr_kernarg_fn,
      RoofLean.Lang.updSgprRange_vgprs, RoofLean.Lang.updSgprRange_agprs,
      RoofLean.Lang.updSgprRange_hbm, RoofLean.Lang.updSgprRange_lds,
      RoofLean.Lang.updSgprRange_kernarg, RoofLean.Lang.updSgprRange_scc,
      RoofLean.Lang.updSgprRange_vgprs_fn, RoofLean.Lang.updSgprRange_agprs_fn,
      RoofLean.Lang.updSgprRange_hbm_fn, RoofLean.Lang.updSgprRange_lds_fn,
      RoofLean.Lang.updSgprRange_kernarg_fn,
      RoofLean.Lang.updVgpr_sgprs, RoofLean.Lang.updVgpr_agprs,
      RoofLean.Lang.updVgpr_hbm, RoofLean.Lang.updVgpr_lds,
      RoofLean.Lang.updVgpr_kernarg, RoofLean.Lang.updVgpr_scc,
      RoofLean.Lang.updVgpr_sgprs_fn, RoofLean.Lang.updVgpr_agprs_fn,
      RoofLean.Lang.updVgpr_hbm_fn, RoofLean.Lang.updVgpr_lds_fn,
      RoofLean.Lang.updVgpr_kernarg_fn,
      RoofLean.Lang.updVgprRange_sgprs, RoofLean.Lang.updVgprRange_agprs,
      RoofLean.Lang.updVgprRange_hbm, RoofLean.Lang.updVgprRange_lds,
      RoofLean.Lang.updVgprRange_kernarg, RoofLean.Lang.updVgprRange_scc,
      RoofLean.Lang.updVgprRange_sgprs_fn, RoofLean.Lang.updVgprRange_agprs_fn,
      RoofLean.Lang.updVgprRange_hbm_fn, RoofLean.Lang.updVgprRange_lds_fn,
      RoofLean.Lang.updVgprRange_kernarg_fn,
      RoofLean.Lang.updHbm_hbm, RoofLean.Lang.updHbm_hbm_fn,
      RoofLean.Lang.updHbm_sgprs, RoofLean.Lang.updHbm_vgprs,
      RoofLean.Lang.updHbm_agprs, RoofLean.Lang.updHbm_lds,
      RoofLean.Lang.updHbm_kernarg, RoofLean.Lang.updHbm_scc,
      RoofLean.Lang.updHbm_sgprs_fn, RoofLean.Lang.updHbm_vgprs_fn,
      RoofLean.Lang.updHbm_agprs_fn, RoofLean.Lang.updHbm_lds_fn,
      RoofLean.Lang.updHbm_kernarg_fn,
      RoofLean.Lang.updLds_lds, RoofLean.Lang.updLds_lds_fn,
      RoofLean.Lang.updLds_sgprs, RoofLean.Lang.updLds_vgprs,
      RoofLean.Lang.updLds_agprs, RoofLean.Lang.updLds_hbm,
      RoofLean.Lang.updLds_kernarg, RoofLean.Lang.updLds_scc,
      RoofLean.Lang.updLds_sgprs_fn, RoofLean.Lang.updLds_vgprs_fn,
      RoofLean.Lang.updLds_agprs_fn, RoofLean.Lang.updLds_hbm_fn,
      RoofLean.Lang.updLds_kernarg_fn,
      RoofLean.Lang.updScc_scc, RoofLean.Lang.updScc_sgprs,
      RoofLean.Lang.updScc_vgprs, RoofLean.Lang.updScc_agprs,
      RoofLean.Lang.updScc_hbm, RoofLean.Lang.updScc_lds,
      RoofLean.Lang.updScc_kernarg,
      RoofLean.Lang.updScc_sgprs_fn, RoofLean.Lang.updScc_vgprs_fn,
      RoofLean.Lang.updScc_agprs_fn, RoofLean.Lang.updScc_hbm_fn,
      RoofLean.Lang.updScc_lds_fn, RoofLean.Lang.updScc_kernarg_fn]
    try simp (disch := omega) only [
      RoofLean.Lang.updWmma_vgprs_out_v, RoofLean.Lang.updWmma_vgprs_in_v]
    try simp (disch := first | decide | (dsimp only [RoofLean.Lang.GRegSpan.v]; omega)) only [
      RoofLean.Lang.updWmma_vgprs_out, RoofLean.Lang.updWmma_sgprs,
      RoofLean.Lang.updWmma_agprs, RoofLean.Lang.updWmma_hbm,
      RoofLean.Lang.updWmma_lds, RoofLean.Lang.updWmma_kernarg,
      RoofLean.Lang.updWmma_scc,
      RoofLean.Lang.updWmma_sgprs_fn, RoofLean.Lang.updWmma_agprs_fn,
      RoofLean.Lang.updWmma_hbm_fn, RoofLean.Lang.updWmma_lds_fn,
      RoofLean.Lang.updWmma_kernarg_fn]
    try simp (disch := omega) only [
      RoofLean.Lang.updVgprRange_vgprs_out, RoofLean.Lang.updVgprRange_vgprs_in,
      RoofLean.Lang.updSgprRange_sgprs_out, RoofLean.Lang.updSgprRange_sgprs_in,
      RoofLean.Lang.updVgpr_vgprs_ne, RoofLean.Lang.updVgpr_vgprs_same,
      RoofLean.Lang.updSgpr_sgprs_ne, RoofLean.Lang.updSgpr_sgprs_same,
      RoofLean.Lang.updLds_sgprs, RoofLean.Lang.updLds_vgprs,
      RoofLean.Lang.updLds_agprs, RoofLean.Lang.updLds_hbm,
      RoofLean.Lang.updLds_kernarg, RoofLean.Lang.updLds_scc,
      RoofLean.Lang.updHbm_sgprs, RoofLean.Lang.updHbm_vgprs,
      RoofLean.Lang.updHbm_agprs, RoofLean.Lang.updHbm_lds,
      RoofLean.Lang.updHbm_kernarg, RoofLean.Lang.updHbm_scc,
      RoofLean.Lang.updScc_sgprs, RoofLean.Lang.updScc_vgprs,
      RoofLean.Lang.updScc_agprs, RoofLean.Lang.updScc_hbm,
      RoofLean.Lang.updScc_lds, RoofLean.Lang.updScc_kernarg,
      RoofLean.Lang.updVgpr_sgprs, RoofLean.Lang.updSgpr_vgprs,
      RoofLean.Lang.updVgpr_agprs, RoofLean.Lang.updSgpr_agprs,
      RoofLean.Lang.updVgpr_hbm, RoofLean.Lang.updSgpr_hbm,
      RoofLean.Lang.updVgpr_lds, RoofLean.Lang.updSgpr_lds,
      RoofLean.Lang.updVgpr_scc, RoofLean.Lang.updSgpr_scc,
      RoofLean.Lang.privOfWaveState_sgprs, RoofLean.Lang.privOfWaveState_vgprs,
      RoofLean.Lang.privOfWaveState_agprs, RoofLean.Lang.privOfWaveState_scc,
      RoofLean.Lang.waveView_sgprs, RoofLean.Lang.waveView_vgprs,
      RoofLean.Lang.waveView_agprs, RoofLean.Lang.waveView_scc,
      RoofLean.Lang.setAllWavesScc_waves_sgprs, RoofLean.Lang.setAllWavesScc_waves_vgprs,
      RoofLean.Lang.setAllWavesScc_waves_agprs, RoofLean.Lang.setAllWavesScc_waves_scc]
  ))

/-- Split a sequential `RoofWgWP` or `RoofBvWP` goal at statement depth `n`. -/
macro "roof_wg_split " n:term : tactic =>
  `(tactic|
    first
    | refine RoofLean.Lang.roofWgWP_splitSeqAt $n _ _ (by decide) (by decide) (RoofLean.Lang.roofWgWP_seq ?_)
    | refine RoofLean.Lang.roofBvWP_splitSeqAt $n _ _ (by decide) (by decide) ?_)

/-- Apply schedule-universal `forRange` workgroup lifting rule with invariant `inv` and `n` trips. -/
macro "roof_wg_loop " inv:term "," n:term : tactic =>
  `(tactic| refine RoofLean.Lang.roofWgWP_forRange $inv $n _ ?_ ?_ ?_ ?_)

/-- Apply schedule-universal `pingPong` workgroup lifting rule with invariant `inv` and `n` half-trips. -/
macro "roof_wg_pingpong " inv:term "," n:term : tactic =>
  `(tactic| refine RoofLean.Lang.roofWgWP_pingPong $inv $n _ ?_ ?_ ?_ ?_)

/-- Split a uniform scalar conditional (`if_scalar` / `pred_split`) in `RoofWgWP`. -/
macro "roof_wg_if" : tactic =>
  `(tactic|
    first
    | refine RoofLean.Lang.roofWgWP_ifScalar ?_ ?_ ?_
    | refine RoofLean.Lang.roofWgWP_predSplit ?_ ?_ ?_)

/-- Take the `then` branch of `if_scalar` / `pred_split` in `RoofWgWP`. -/
macro "roof_wg_if_true" : tactic =>
  `(tactic|
    first
    | refine RoofLean.Lang.roofWgWP_ifScalar_true ?_ ?_
    | refine RoofLean.Lang.roofWgWP_predSplit_true ?_ ?_)

/-- Take the `else` branch of `if_scalar` / `pred_split` in `RoofWgWP`. -/
macro "roof_wg_if_false" : tactic =>
  `(tactic|
    first
    | refine RoofLean.Lang.roofWgWP_ifScalar_false ?_ ?_
    | refine RoofLean.Lang.roofWgWP_predSplit_false ?_ ?_)

public meta section

namespace SymbolicExec.Workgroup

open Lean Meta Elab Tactic

meta def syncRuleFor? (headName : Name) : Option Name :=
  if headName == ``RoofLean.Lang.GStmt.skip then some ``RoofLean.Lang.roofWgWP_skip
  else if headName == ``RoofLean.Lang.GStmt.comment then some ``RoofLean.Lang.roofWgWP_comment
  else if headName == ``RoofLean.Lang.GStmt.barrier then some ``RoofLean.Lang.roofWgWP_barrier
  else if headName == ``RoofLean.Lang.GStmt.waitVm then some ``RoofLean.Lang.roofWgWP_waitVm
  else if headName == ``RoofLean.Lang.GStmt.waitLgkm then some ``RoofLean.Lang.roofWgWP_waitLgkm
  else if headName == ``RoofLean.Lang.GStmt.waitBoth then some ``RoofLean.Lang.roofWgWP_waitBoth
  else if headName == ``RoofLean.Lang.GStmt.waitVs then some ``RoofLean.Lang.roofWgWP_waitVs
  else none

meta partial def stepWgGoal (g : MVarId) : TacticM Unit := g.withContext do
  setGoals [g]
  let tgt ← instantiateMVars (← g.getType)
  let tgt := tgt.cleanupAnnotations
  if tgt.isAppOf ``Exists then
    let exArgs := tgt.getAppArgs
    if exArgs.size == 2 then
      if let .lam bName bTy bBody bBi := exArgs[1]! then
        if let some (p, q) := bBody.and? then
          if p.isAppOfArity ``RoofLean.Lang.BvWgExec 5 then
            let pArgs := p.getAppArgs
            let nw := pArgs[0]!
            let w := pArgs[1]!
            let prog := pArgs[2]!
            let st0 := pArgs[3]!
            let prog' ←
              if prog.isAppOfArity ``RoofLean.Lang.compileKernel 1 then
                pure prog
              else
                match ← unfoldDefinition? prog with
                | some p' => pure p'
                | none => throwError "roof_wg_exec: expected `compileKernel _`, got{indentExpr prog}"
            unless prog'.isAppOfArity ``RoofLean.Lang.compileKernel 1 do
              throwError "roof_wg_exec: unfolded program is not `compileKernel _`:{indentExpr prog'}"
            let k := prog'.getAppArgs[0]!
            let qLam := Expr.lam bName bTy q bBi
            let kBody := mkApp (mkConst ``RoofLean.Lang.GKernel.body) k
            let kLen := mkApp (mkConst ``RoofLean.Lang.compileStmtLen) kBody
            let hwpTy ← mkAppOptM ``RoofLean.Lang.RoofWgWP
              #[some nw, some w, some prog', some (mkNatLit 0), some kLen, some kBody, some st0, some qLam]
            let gNext ← mkFreshExprSyntheticOpaqueMVar hwpTy (← g.getTag)
            let pf ← mkAppOptM ``RoofLean.Lang.roofWgWP_init
              #[some nw, some w, some k, some st0, some qLam, some gNext]
            g.assign pf
            stepWgGoal gNext.mvarId!
            return
  let tgt := tgt.consumeMData
  unless tgt.isAppOfArity ``RoofLean.Lang.RoofWgWP 8 do
    return
  let args := tgt.getAppArgs
  let s ← whnf args[5]!
  let s := s.consumeMData
  let tgt' := mkAppN tgt.getAppFn (args.set! 5 s)
  let g ← g.replaceTargetDefEq tgt'
  setGoals [g]
  let some sName := s.getAppFn.constName? | return
  if sName == ``RoofLean.Lang.GStmt.ctaGrid then
    evalTactic (← `(tactic| refine RoofLean.Lang.roofWgWP_ctaGrid ?_))
    let [gNext] ← getGoals | return
    stepWgGoal gNext
  else if sName == ``RoofLean.Lang.GStmt.call then
    evalTactic (← `(tactic| refine RoofLean.Lang.roofWgWP_call ?_))
    let [gNext] ← getGoals | return
    stepWgGoal gNext
  else if let some rule := syncRuleFor? sName then
    let ruleId := mkIdent rule
    evalTactic (← `(tactic| refine $ruleId ?_))
  else if sName == ``RoofLean.Lang.GStmt.seq then
    let seqArgs := s.getAppArgs
    if seqArgs.size == 2 then
      let s1 ← whnf seqArgs[0]!
      let s1 := s1.consumeMData
      if let some s1Name := s1.getAppFn.constName? then
        if let some rule := syncRuleFor? s1Name then
          let ruleId := mkIdent rule
          evalTactic (← `(tactic| refine RoofLean.Lang.roofWgWP_seq ($ruleId ?_)))
          let [gNext] ← getGoals | return
          stepWgGoal gNext
          return
        else if s1Name == ``RoofLean.Lang.GStmt.ctaGrid then
          evalTactic (← `(tactic| refine RoofLean.Lang.roofWgWP_seq (RoofLean.Lang.roofWgWP_ctaGrid ?_)))
          return
        else if s1Name == ``RoofLean.Lang.GStmt.call then
          evalTactic (← `(tactic| refine RoofLean.Lang.roofWgWP_seq (RoofLean.Lang.roofWgWP_call ?_)))
          return

end SymbolicExec.Workgroup

/-- `roof_wg_exec` steps workgroup `RoofWgWP` goals through `roofWgWP_init`, `.ctaGrid`, `.call`,
and leading synchronization/noop statements (`skip`, `note`, `barrier`, `wait_vm`, `wait_lgkm`,
`wait_both`, `wait_vs`), stopping cleanly at compute, memory, or structured control flow. -/
syntax (name := roofWgExec) "roof_wg_exec" : tactic

open _root_.Lean _root_.Lean.Elab _root_.Lean.Elab.Tactic in
elab_rules : tactic
  | `(tactic| roof_wg_exec) => withMainContext do
    let g0 ← getMainGoal
    SymbolicExec.Workgroup.stepWgGoal g0

/-- `roof_wg_frame [h] [using [facts...]]` normalizes workgroup projection fields (`waveView`,
`privOfWaveState`, `setAllWavesScc`, `bumpAllWavesIter`, `applyWaveResult`), peels bitvector state
chains with `roof_bv_peel`, and transports matching `Prop` invariant structures via `roof_bv_frame`. -/
syntax (name := roofWgFrame) "roof_wg_frame" (ppSpace term:max)?
  (" using " "[" (Lean.Parser.Tactic.simpStar <|> Lean.Parser.Tactic.simpErase <|>
    Lean.Parser.Tactic.simpLemma),* "]")? : tactic

open _root_.Lean _root_.Lean.Meta _root_.Lean.Elab _root_.Lean.Elab.Tactic in
elab_rules : tactic
  | `(tactic| roof_wg_frame $[$h?]? $[using [$args,*]]?) => withMainContext do
    evalTactic (← `(tactic| (
      try simp only [
        RoofLean.Lang.waveView_hbm, RoofLean.Lang.waveView_lds,
        RoofLean.Lang.waveView_kernarg, RoofLean.Lang.waveView_sgprs,
        RoofLean.Lang.waveView_vgprs, RoofLean.Lang.waveView_agprs,
        RoofLean.Lang.waveView_scc,
        RoofLean.Lang.privOfWaveState_sgprs, RoofLean.Lang.privOfWaveState_vgprs,
        RoofLean.Lang.privOfWaveState_agprs, RoofLean.Lang.privOfWaveState_scc,
        RoofLean.Lang.privOfWaveState_waveView,
        RoofLean.Lang.setAllWavesScc_hbm, RoofLean.Lang.setAllWavesScc_lds,
        RoofLean.Lang.setAllWavesScc_kernarg, RoofLean.Lang.setAllWavesScc_waves_sgprs,
        RoofLean.Lang.setAllWavesScc_waves_vgprs, RoofLean.Lang.setAllWavesScc_waves_agprs,
        RoofLean.Lang.setAllWavesScc_waves_scc, RoofLean.Lang.waveView_setAllWavesScc,
        RoofLean.Lang.bumpAllWavesIter_hbm, RoofLean.Lang.bumpAllWavesIter_lds,
        RoofLean.Lang.bumpAllWavesIter_kernarg, RoofLean.Lang.bumpAllWavesIter_waves_sgprs,
        RoofLean.Lang.bumpAllWavesIter_waves_sgprs_same,
        RoofLean.Lang.bumpAllWavesIter_waves_sgprs_ne,
        RoofLean.Lang.bumpAllWavesIter_waves_vgprs, RoofLean.Lang.bumpAllWavesIter_waves_agprs,
        RoofLean.Lang.bumpAllWavesIter_waves_scc,
        RoofLean.Lang.applyWaveResult_hbm, RoofLean.Lang.applyWaveResult_lds,
        RoofLean.Lang.applyWaveResult_kernarg, RoofLean.Lang.applyWaveResult_waves_same]
      try roof_bv_peel
    )))
    if (← getGoals).isEmpty then return
    let gs ← getUnsolvedGoals
    let mut rem : List MVarId := []
    for g in gs do
      unless ← g.isAssigned do
        setGoals [g]
        evalTactic (← `(tactic| try roof_bv_frame $[$h?]? $[using [$args,*]]?))
        rem := rem ++ (← getUnsolvedGoals)
    setGoals rem

end

end RoofLean.Lang
