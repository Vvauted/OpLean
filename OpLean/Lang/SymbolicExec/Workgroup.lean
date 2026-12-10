/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public meta import Lean.Elab.Tactic
public import OpLean.Lang.WorkgroupSem
public import OpLean.Lang.SymbolicExec.BvFrame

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

namespace OpLean.Lang

variable [HwFp]

/-- Multi-phase state-chain peeler separating cross-field `rfl` lemmas, `_v` WMMA rules,
general `updWmma` rules (`decide` + `omega`), and ranged VGPR/SGPR `omega` rules. -/
macro "roof_bv_peel" : tactic =>
  `(tactic| (
    try simp only [
      OpLean.Lang.privOfWaveState_sgprs, OpLean.Lang.privOfWaveState_vgprs,
      OpLean.Lang.privOfWaveState_agprs, OpLean.Lang.privOfWaveState_scc,
      OpLean.Lang.privOfWaveState_waveView,
      OpLean.Lang.waveView_sgprs, OpLean.Lang.waveView_vgprs,
      OpLean.Lang.waveView_agprs, OpLean.Lang.waveView_hbm,
      OpLean.Lang.waveView_lds, OpLean.Lang.waveView_kernarg,
      OpLean.Lang.waveView_scc,
      OpLean.Lang.setAllWavesScc_hbm, OpLean.Lang.setAllWavesScc_lds,
      OpLean.Lang.setAllWavesScc_kernarg,
      OpLean.Lang.setAllWavesScc_waves_sgprs, OpLean.Lang.setAllWavesScc_waves_vgprs,
      OpLean.Lang.setAllWavesScc_waves_agprs, OpLean.Lang.setAllWavesScc_waves_scc,
      OpLean.Lang.updSgpr_vgprs, OpLean.Lang.updSgpr_agprs,
      OpLean.Lang.updSgpr_hbm, OpLean.Lang.updSgpr_lds,
      OpLean.Lang.updSgpr_kernarg, OpLean.Lang.updSgpr_scc,
      OpLean.Lang.updSgpr_vgprs_fn, OpLean.Lang.updSgpr_agprs_fn,
      OpLean.Lang.updSgpr_hbm_fn, OpLean.Lang.updSgpr_lds_fn,
      OpLean.Lang.updSgpr_kernarg_fn,
      OpLean.Lang.updSgprRange_vgprs, OpLean.Lang.updSgprRange_agprs,
      OpLean.Lang.updSgprRange_hbm, OpLean.Lang.updSgprRange_lds,
      OpLean.Lang.updSgprRange_kernarg, OpLean.Lang.updSgprRange_scc,
      OpLean.Lang.updSgprRange_vgprs_fn, OpLean.Lang.updSgprRange_agprs_fn,
      OpLean.Lang.updSgprRange_hbm_fn, OpLean.Lang.updSgprRange_lds_fn,
      OpLean.Lang.updSgprRange_kernarg_fn,
      OpLean.Lang.updVgpr_sgprs, OpLean.Lang.updVgpr_agprs,
      OpLean.Lang.updVgpr_hbm, OpLean.Lang.updVgpr_lds,
      OpLean.Lang.updVgpr_kernarg, OpLean.Lang.updVgpr_scc,
      OpLean.Lang.updVgpr_sgprs_fn, OpLean.Lang.updVgpr_agprs_fn,
      OpLean.Lang.updVgpr_hbm_fn, OpLean.Lang.updVgpr_lds_fn,
      OpLean.Lang.updVgpr_kernarg_fn,
      OpLean.Lang.updVgprRange_sgprs, OpLean.Lang.updVgprRange_agprs,
      OpLean.Lang.updVgprRange_hbm, OpLean.Lang.updVgprRange_lds,
      OpLean.Lang.updVgprRange_kernarg, OpLean.Lang.updVgprRange_scc,
      OpLean.Lang.updVgprRange_sgprs_fn, OpLean.Lang.updVgprRange_agprs_fn,
      OpLean.Lang.updVgprRange_hbm_fn, OpLean.Lang.updVgprRange_lds_fn,
      OpLean.Lang.updVgprRange_kernarg_fn,
      OpLean.Lang.updHbm_hbm, OpLean.Lang.updHbm_hbm_fn,
      OpLean.Lang.updHbm_sgprs, OpLean.Lang.updHbm_vgprs,
      OpLean.Lang.updHbm_agprs, OpLean.Lang.updHbm_lds,
      OpLean.Lang.updHbm_kernarg, OpLean.Lang.updHbm_scc,
      OpLean.Lang.updHbm_sgprs_fn, OpLean.Lang.updHbm_vgprs_fn,
      OpLean.Lang.updHbm_agprs_fn, OpLean.Lang.updHbm_lds_fn,
      OpLean.Lang.updHbm_kernarg_fn,
      OpLean.Lang.updLds_lds, OpLean.Lang.updLds_lds_fn,
      OpLean.Lang.updLds_sgprs, OpLean.Lang.updLds_vgprs,
      OpLean.Lang.updLds_agprs, OpLean.Lang.updLds_hbm,
      OpLean.Lang.updLds_kernarg, OpLean.Lang.updLds_scc,
      OpLean.Lang.updLds_sgprs_fn, OpLean.Lang.updLds_vgprs_fn,
      OpLean.Lang.updLds_agprs_fn, OpLean.Lang.updLds_hbm_fn,
      OpLean.Lang.updLds_kernarg_fn,
      OpLean.Lang.updScc_scc, OpLean.Lang.updScc_sgprs,
      OpLean.Lang.updScc_vgprs, OpLean.Lang.updScc_agprs,
      OpLean.Lang.updScc_hbm, OpLean.Lang.updScc_lds,
      OpLean.Lang.updScc_kernarg,
      OpLean.Lang.updScc_sgprs_fn, OpLean.Lang.updScc_vgprs_fn,
      OpLean.Lang.updScc_agprs_fn, OpLean.Lang.updScc_hbm_fn,
      OpLean.Lang.updScc_lds_fn, OpLean.Lang.updScc_kernarg_fn]
    try simp (disch := omega) only [
      OpLean.Lang.updWmma_vgprs_out_v, OpLean.Lang.updWmma_vgprs_in_v]
    try simp (disch := first | decide | (dsimp only [OpLean.Lang.GRegSpan.v]; omega)) only [
      OpLean.Lang.updWmma_vgprs_out, OpLean.Lang.updWmma_sgprs,
      OpLean.Lang.updWmma_agprs, OpLean.Lang.updWmma_hbm,
      OpLean.Lang.updWmma_lds, OpLean.Lang.updWmma_kernarg,
      OpLean.Lang.updWmma_scc,
      OpLean.Lang.updWmma_sgprs_fn, OpLean.Lang.updWmma_agprs_fn,
      OpLean.Lang.updWmma_hbm_fn, OpLean.Lang.updWmma_lds_fn,
      OpLean.Lang.updWmma_kernarg_fn]
    try simp (disch := omega) only [
      OpLean.Lang.updVgprRange_vgprs_out, OpLean.Lang.updVgprRange_vgprs_in,
      OpLean.Lang.updSgprRange_sgprs_out, OpLean.Lang.updSgprRange_sgprs_in,
      OpLean.Lang.updVgpr_vgprs_ne, OpLean.Lang.updVgpr_vgprs_same,
      OpLean.Lang.updSgpr_sgprs_ne, OpLean.Lang.updSgpr_sgprs_same,
      OpLean.Lang.updLds_sgprs, OpLean.Lang.updLds_vgprs,
      OpLean.Lang.updLds_agprs, OpLean.Lang.updLds_hbm,
      OpLean.Lang.updLds_kernarg, OpLean.Lang.updLds_scc,
      OpLean.Lang.updHbm_sgprs, OpLean.Lang.updHbm_vgprs,
      OpLean.Lang.updHbm_agprs, OpLean.Lang.updHbm_lds,
      OpLean.Lang.updHbm_kernarg, OpLean.Lang.updHbm_scc,
      OpLean.Lang.updScc_sgprs, OpLean.Lang.updScc_vgprs,
      OpLean.Lang.updScc_agprs, OpLean.Lang.updScc_hbm,
      OpLean.Lang.updScc_lds, OpLean.Lang.updScc_kernarg,
      OpLean.Lang.updVgpr_sgprs, OpLean.Lang.updSgpr_vgprs,
      OpLean.Lang.updVgpr_agprs, OpLean.Lang.updSgpr_agprs,
      OpLean.Lang.updVgpr_hbm, OpLean.Lang.updSgpr_hbm,
      OpLean.Lang.updVgpr_lds, OpLean.Lang.updSgpr_lds,
      OpLean.Lang.updVgpr_scc, OpLean.Lang.updSgpr_scc,
      OpLean.Lang.privOfWaveState_sgprs, OpLean.Lang.privOfWaveState_vgprs,
      OpLean.Lang.privOfWaveState_agprs, OpLean.Lang.privOfWaveState_scc,
      OpLean.Lang.waveView_sgprs, OpLean.Lang.waveView_vgprs,
      OpLean.Lang.waveView_agprs, OpLean.Lang.waveView_scc,
      OpLean.Lang.setAllWavesScc_waves_sgprs, OpLean.Lang.setAllWavesScc_waves_vgprs,
      OpLean.Lang.setAllWavesScc_waves_agprs, OpLean.Lang.setAllWavesScc_waves_scc]
    try simp (disch := decide) only [OpLean.Lang.bv_signExtend_ofNat16_lt]
  ))

/-- Split a sequential `RoofWgWP` or `RoofBvWP` goal at statement depth `n`. -/
macro "roof_wg_split " n:term : tactic =>
  `(tactic|
    first
    | refine OpLean.Lang.roofWgWP_splitSeqAt $n _ _ (by decide) (by decide) (OpLean.Lang.roofWgWP_seq ?_)
    | refine OpLean.Lang.roofBvWP_splitSeqAt $n _ _ (by decide) (by decide) ?_)

/-- Apply schedule-universal `forRange` workgroup lifting rule with invariant `inv` and `n` trips. -/
macro "roof_wg_loop " inv:term "," n:term : tactic =>
  `(tactic| refine OpLean.Lang.roofWgWP_forRange $inv $n _ ?_ ?_ ?_ ?_)

/-- Apply schedule-universal `pingPong` workgroup lifting rule with invariant `inv` and `n` half-trips. -/
macro "roof_wg_pingpong " inv:term "," n:term : tactic =>
  `(tactic| refine OpLean.Lang.roofWgWP_pingPong $inv $n _ ?_ ?_ ?_ ?_)

/-- Split a uniform scalar conditional (`if_scalar` / `pred_split`) in `RoofWgWP`. -/
macro "roof_wg_if" : tactic =>
  `(tactic|
    first
    | refine OpLean.Lang.roofWgWP_ifScalar ?_ ?_ ?_
    | refine OpLean.Lang.roofWgWP_predSplit ?_ ?_ ?_)

/-- Take the `then` branch of `if_scalar` / `pred_split` in `RoofWgWP`. -/
macro "roof_wg_if_true" : tactic =>
  `(tactic|
    first
    | refine OpLean.Lang.roofWgWP_ifScalar_true ?_ ?_
    | refine OpLean.Lang.roofWgWP_predSplit_true ?_ ?_)

/-- Take the `else` branch of `if_scalar` / `pred_split` in `RoofWgWP`. -/
macro "roof_wg_if_false" : tactic =>
  `(tactic|
    first
    | refine OpLean.Lang.roofWgWP_ifScalar_false ?_ ?_
    | refine OpLean.Lang.roofWgWP_predSplit_false ?_ ?_)

public meta section

namespace SymbolicExec.Workgroup

open Lean Meta Elab Tactic

meta def syncRuleFor? (headName : Name) : Option Name :=
  if headName == ``OpLean.Lang.GStmt.skip then some ``OpLean.Lang.roofWgWP_skip
  else if headName == ``OpLean.Lang.GStmt.comment then some ``OpLean.Lang.roofWgWP_comment
  else if headName == ``OpLean.Lang.GStmt.barrier then some ``OpLean.Lang.roofWgWP_barrier
  else if headName == ``OpLean.Lang.GStmt.waitVm then some ``OpLean.Lang.roofWgWP_waitVm
  else if headName == ``OpLean.Lang.GStmt.waitLgkm then some ``OpLean.Lang.roofWgWP_waitLgkm
  else if headName == ``OpLean.Lang.GStmt.waitBoth then some ``OpLean.Lang.roofWgWP_waitBoth
  else if headName == ``OpLean.Lang.GStmt.waitVs then some ``OpLean.Lang.roofWgWP_waitVs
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
          if p.isAppOfArity ``OpLean.Lang.BvWgExec 6 then
            let pArgs := p.getAppArgs
            let inst := pArgs[0]!
            let nw := pArgs[1]!
            let w := pArgs[2]!
            let prog := pArgs[3]!
            let st0 := pArgs[4]!
            let prog' ←
              if prog.isAppOfArity ``OpLean.Lang.compileKernel 1 then
                pure prog
              else
                match ← unfoldDefinition? prog with
                | some p' => pure p'
                | none => throwError "roof_wg_exec: expected `compileKernel _`, got{indentExpr prog}"
            unless prog'.isAppOfArity ``OpLean.Lang.compileKernel 1 do
              throwError "roof_wg_exec: unfolded program is not `compileKernel _`:{indentExpr prog'}"
            let k := prog'.getAppArgs[0]!
            let qLam := Expr.lam bName bTy q bBi
            let kBody := mkApp (mkConst ``OpLean.Lang.GKernel.body) k
            let kLen := mkApp (mkConst ``OpLean.Lang.compileStmtLen) kBody
            let hwpTy ← mkAppOptM ``OpLean.Lang.RoofWgWP
              #[some inst, some nw, some w, some prog', some (mkNatLit 0), some kLen, some kBody, some st0, some qLam]
            let gNext ← mkFreshExprSyntheticOpaqueMVar hwpTy (← g.getTag)
            let pf ← mkAppOptM ``OpLean.Lang.roofWgWP_init
              #[some inst, some nw, some w, some k, some st0, some qLam, some gNext]
            g.assign pf
            stepWgGoal gNext.mvarId!
            return
  let tgt := tgt.consumeMData
  unless tgt.isAppOfArity ``OpLean.Lang.RoofWgWP 9 do
    return
  let args := tgt.getAppArgs
  let s ← whnf args[6]!
  let s := s.consumeMData
  let tgt' := mkAppN tgt.getAppFn (args.set! 6 s)
  let g ← g.replaceTargetDefEq tgt'
  setGoals [g]
  let some sName := s.getAppFn.constName? | return
  if sName == ``OpLean.Lang.GStmt.ctaGrid then
    evalTactic (← `(tactic| refine OpLean.Lang.roofWgWP_ctaGrid ?_))
    let [gNext] ← getGoals | return
    stepWgGoal gNext
  else if sName == ``OpLean.Lang.GStmt.call then
    evalTactic (← `(tactic| refine OpLean.Lang.roofWgWP_call ?_))
    let [gNext] ← getGoals | return
    stepWgGoal gNext
  else if let some rule := syncRuleFor? sName then
    let ruleId := mkIdent rule
    evalTactic (← `(tactic| refine $ruleId ?_))
  else if sName == ``OpLean.Lang.GStmt.seq then
    let seqArgs := s.getAppArgs
    if seqArgs.size == 2 then
      let s1 ← whnf seqArgs[0]!
      let s1 := s1.consumeMData
      if let some s1Name := s1.getAppFn.constName? then
        if let some rule := syncRuleFor? s1Name then
          let ruleId := mkIdent rule
          evalTactic (← `(tactic| refine OpLean.Lang.roofWgWP_seq ($ruleId ?_)))
          let [gNext] ← getGoals | return
          stepWgGoal gNext
          return
        else if s1Name == ``OpLean.Lang.GStmt.ctaGrid then
          evalTactic (← `(tactic| refine OpLean.Lang.roofWgWP_seq (OpLean.Lang.roofWgWP_ctaGrid ?_)))
          return
        else if s1Name == ``OpLean.Lang.GStmt.call then
          evalTactic (← `(tactic| refine OpLean.Lang.roofWgWP_seq (OpLean.Lang.roofWgWP_call ?_)))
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
        OpLean.Lang.waveView_hbm, OpLean.Lang.waveView_lds,
        OpLean.Lang.waveView_kernarg, OpLean.Lang.waveView_sgprs,
        OpLean.Lang.waveView_vgprs, OpLean.Lang.waveView_agprs,
        OpLean.Lang.waveView_scc,
        OpLean.Lang.privOfWaveState_sgprs, OpLean.Lang.privOfWaveState_vgprs,
        OpLean.Lang.privOfWaveState_agprs, OpLean.Lang.privOfWaveState_scc,
        OpLean.Lang.privOfWaveState_waveView,
        OpLean.Lang.setAllWavesScc_hbm, OpLean.Lang.setAllWavesScc_lds,
        OpLean.Lang.setAllWavesScc_kernarg, OpLean.Lang.setAllWavesScc_waves_sgprs,
        OpLean.Lang.setAllWavesScc_waves_vgprs, OpLean.Lang.setAllWavesScc_waves_agprs,
        OpLean.Lang.setAllWavesScc_waves_scc, OpLean.Lang.waveView_setAllWavesScc,
        OpLean.Lang.bumpAllWavesIter_hbm, OpLean.Lang.bumpAllWavesIter_lds,
        OpLean.Lang.bumpAllWavesIter_kernarg, OpLean.Lang.bumpAllWavesIter_waves_sgprs,
        OpLean.Lang.bumpAllWavesIter_waves_sgprs_same,
        OpLean.Lang.bumpAllWavesIter_waves_sgprs_ne,
        OpLean.Lang.bumpAllWavesIter_waves_vgprs, OpLean.Lang.bumpAllWavesIter_waves_agprs,
        OpLean.Lang.bumpAllWavesIter_waves_scc,
        OpLean.Lang.applyWaveResult_hbm, OpLean.Lang.applyWaveResult_lds,
        OpLean.Lang.applyWaveResult_kernarg, OpLean.Lang.applyWaveResult_waves_same]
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

end OpLean.Lang
