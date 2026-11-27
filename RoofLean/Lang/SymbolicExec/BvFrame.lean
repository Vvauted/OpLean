/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public meta import Lean.Elab.Tactic
public import RoofLean.Lang.SymbolicExec.BitVec
public import RoofLean.Lang.SymbolicExec.Word

/-!
# Native `BvWaveState` Invariant & Frame Transport (`SymbolicExec.BvFrame`)

Zero-Mathlib structural invariant decomposition (`roof_bv_struct`) and state-frame transport
(`roof_bv_frame`) tailored for `BvWaveState W` (`BitVec 32 / 64` + Wave32/Wave64 states):

* `roof_bv_frame [h] [using [facts...]]` aligns a `Prop`-valued invariant `structure` or
  conjunction 1-to-1 against a previous invariant hypothesis `h`, automatically discharging
  unchanged `sgprs`, `vgprs`, `agprs`, `hbm`, `lds`, `scc`, and `BitVec` counter updates via
  `roof_bv_simp` + `roof_bv_word` + `omega`, while leaving genuine semantic obligations focused
  with `hprev` in context.
* `roof_bv_struct [using [facts...]]` decomposes initial invariant goals and closes scalar/vector
  register and `BitVec` initialization obligations automatically.
-/

@[expose] public section

namespace RoofLean.Lang

public meta section

namespace SymbolicExec.BvFrame

open Lean Meta Elab Tactic
open RoofLean.Lang.SymbolicExec.BitVec

meta def isPropStruct (c : Name) : MetaM Bool := do
  let env ← getEnv
  if c == ``Iff || c == ``And then return false
  if !isStructure env c || isClass env c then return false
  let some info := env.find? c | return false
  return info.type.getForallBody.isProp

meta def tryTacticClose (g : MVarId) (tac : TacticM Unit) : MetaM Bool := do
  let saved ← saveState
  try
    let rem ← Term.TermElabM.run' <| Tactic.run g tac
    if rem.isEmpty then return true
    saved.restore
    return false
  catch _ =>
    saved.restore
    return false

meta def isBvSimpEqualityFact (ty : Expr) : MetaM Bool := do
  let ty := ty.cleanupAnnotations
  if let some (_, lhs, _) := ty.eq? then
    return lhs.isAppOf ``BvWaveState.sgprs ||
      lhs.isAppOf ``BvWaveState.hbm ||
      lhs.isAppOf ``BvWaveState.lds ||
      lhs.isAppOf ``BvWaveState.scc ||
      lhs.isAppOf ``BvWaveState.kernarg ||
      lhs.isAppOf ``bvAddr64
  let (xs, _, body) ← forallMetaTelescopeReducing ty
  if xs.size == 1 then
    if let some (_, lhs, _) := body.cleanupAnnotations.eq? then
      return lhs.isAppOf ``BvWaveState.vgprs ||
        lhs.isAppOf ``BvWaveState.agprs
  return false

meta partial def collectAuxFacts (h ty : Expr) (out : Array Expr) (depth : Nat := 0) :
    MetaM (Array Expr) := do
  if depth ≥ 2 then return out
  let ty := ty.cleanupAnnotations
  if let some (p, q) := ty.and? then
    let out ← collectAuxFacts (mkApp3 (mkConst ``And.left) p q h) p out depth
    return ← collectAuxFacts (mkApp3 (mkConst ``And.right) p q h) q out depth
  let .const c _ := ty.getAppFn | do
    if ← isBvSimpEqualityFact ty then return out.push h
    return out
  if ← isPropStruct c then
    let env ← getEnv
    let mut cur := out
    for field in getStructureFields env c do
      let some proj := getProjFnForField? env c field | continue
      let p ← mkAppOptM proj ((ty.getAppArgs.map some).push (some h))
      let pty ← inferType p
      if ← isBvSimpEqualityFact pty then
        cur := cur.push p
    return cur
  if ← isBvSimpEqualityFact ty then
    return out.push h
  return out

meta def findMatchingHyp? (tgt : Expr) : MetaM (Option Expr) := do
  let .const c _ := tgt.getAppFn | return none
  let mut found : Option Expr := none
  for d in ← getLCtx do
    if d.isImplementationDetail then continue
    let ty ← instantiateMVars d.type
    if ty.getAppFn.isConstOf c then
      found := some d.toExpr
  return found

meta def simpWithAux (g : MVarId) (auxFacts : Array Expr) (userArgs : Array Syntax) :
    TacticM (Option MVarId) := g.withContext do
  let disch ← liftMacroM <| `(Lean.Parser.Tactic.tacticSeq| first | omega | rfl)
  withBvSimpContext disch userArgs fun ctx simprocs simpDisch => do
    let mut localThms := ({} : SimpTheorems)
    for idx in [:auxFacts.size] do
      let f := auxFacts[idx]!
      if ← isBvSimpEqualityFact (← inferType f) then
        localThms ← localThms.add (Origin.other (`bvFrameAux ++ .num .anonymous idx)) #[] f
    let ctx' := ctx.setSimpTheorems (ctx.simpTheorems.push localThms)
    let tgt ← instantiateMVars (← g.getType)
    let (res, _) ← Lean.Meta.simp tgt ctx' simprocs simpDisch
    if res.expr.isTrue then
      g.assign (← mkOfEqTrue (← res.getProof))
      return none
    let g' ← mkFreshExprSyntheticOpaqueMVar res.expr (← g.getTag)
    g.assign (← mkEqMPR (← res.getProof) g')
    return some g'.mvarId!

meta def tryCloseLeafWith (g : MVarId) (h? : Option Expr) (auxFacts : Array Expr)
    (userArgs : Array Syntax) : MetaM Bool := do
  let saved ← saveState
  let ok ← g.withContext <| tryTacticClose g do
    let some g1 ← simpWithAux g auxFacts userArgs
      | replaceMainGoal []; return
    let solved ← g1.withContext do
      let tgt1 ← instantiateMVars (← g1.getType)
      if let some (_, lhs, rhs) := tgt1.eq? then
        if ← withReducible (isDefEq lhs rhs) then
          g1.assign (← mkEqRefl lhs)
          return true
      if let some h := h? then
        if ← withReducible (isDefEq (← inferType h) tgt1) then
          g1.assign h
          return true
      return false
    if solved then
      replaceMainGoal []
      return
    replaceMainGoal [g1]
    evalTactic (← `(tactic| first | roof_bv_word | omega))
  if ok then return true
  saved.restore
  return false

meta def unfoldSameHead? (tgt hty : Expr) : MetaM (Option (Expr × Expr)) := do
  let .const c₁ _ := tgt.getAppFn | return none
  let .const c₂ _ := hty.getAppFn | return none
  if c₁ != c₂ then return none
  if c₁ == ``And || c₁ == ``Eq || c₁ == ``Iff then return none
  if ← isPropStruct c₁ then return none
  let env ← getEnv
  let some (.defnInfo _) := env.find? c₁ | return none
  let some tgt' ← unfoldDefinition? tgt | return none
  let some hty' ← unfoldDefinition? hty | return none
  return some (tgt', hty')

meta def simpLeafOnce (g : MVarId) (auxFacts : Array Expr) (userArgs : Array Syntax) :
    MetaM MVarId := do
  let saved ← saveState
  try
    let rem ← g.withContext <| Term.TermElabM.run' <| Tactic.run g do
      match ← simpWithAux g auxFacts userArgs with
      | none => replaceMainGoal []
      | some g1 => replaceMainGoal [g1]
    match rem with
    | [g1] => return g1
    | _ =>
      saved.restore
      return g
  catch _ =>
    saved.restore
    return g

meta partial def frameField (g : MVarId) (h : Expr) (auxFacts : Array Expr)
    (userArgs : Array Syntax) (depth : Nat := 0) : MetaM (Array MVarId) := g.withContext do
  let tgt := (← instantiateMVars (← g.getType)).cleanupAnnotations
  let hty := (← instantiateMVars (← inferType h)).cleanupAnnotations
  if tgt.isLet || hty.isLet then
    let tgt' ← zetaReduce tgt
    let hty' ← zetaReduce hty
    let g' ← g.change tgt'
    let h' ← mkExpectedTypeHint h hty'
    return ← frameField g' h' auxFacts userArgs depth
  if let .const c _ := tgt.getAppFn then
    if let .const c' _ := hty.getAppFn then
      if c == c' && (← isPropStruct c) then
        let env ← getEnv
        let fields := getStructureFields env c
        let gs ← g.constructor
        let args := hty.getAppArgs.map some
        let mut rem : Array MVarId := #[]
        for i in [:gs.length] do
          let gi := gs[i]!
          if hlt : i < fields.size then
            let some proj := getProjFnForField? env c fields[i] | do
              rem := rem.push gi
              continue
            let hi ← gi.withContext <| mkAppOptM proj (args.push (some h))
            rem := rem ++ (← frameField gi hi auxFacts userArgs (depth + 1))
          else
            rem := rem.push gi
        return rem
  if let some (_, _) := tgt.and? then
    if let some (hp, hq) := hty.and? then
      let gs ← g.constructor
      if gs.length == 2 then
        let hl := mkApp3 (mkConst ``And.left) hp hq h
        let hr := mkApp3 (mkConst ``And.right) hp hq h
        let r1 ← frameField gs[0]! hl auxFacts userArgs depth
        let r2 ← frameField gs[1]! hr auxFacts userArgs depth
        return r1 ++ r2
  if tgt.isForall && hty.isForall then
    if ← isDefEq tgt.bindingDomain! hty.bindingDomain! then
      let (fv, g1) ← g.intro1P
      let r ← g1.withContext do
        let hNext := mkApp h (mkFVar fv)
        frameField g1 hNext auxFacts userArgs depth
      return r
  if ← tryCloseLeafWith g (some h) auxFacts userArgs then
    return #[]
  if depth < 6 then
    if let some (tgt', hty') ← unfoldSameHead? tgt hty then
      let g' ← g.change tgt'
      let h' ← mkExpectedTypeHint h hty'
      return ← frameField g' h' auxFacts userArgs (depth + 1)
  if tgt == hty then
    g.assign h
    return #[]
  let gNorm ← simpLeafOnce g auxFacts userArgs
  let hprevNm ←
    if (← gNorm.withContext <| getLCtx).usesUserName `hprev then mkFreshUserName `hprev else pure `hprev
  let (_, gOut) ← gNorm.note hprevNm h
  return #[gOut]

meta partial def structClose (g : MVarId) (userArgs : Array Syntax)
    (depth : Nat := 0) : MetaM (Array MVarId) := g.withContext do
  let tgt := (← instantiateMVars (← g.getType)).cleanupAnnotations
  if tgt.isLet then
    let tgt' ← zetaReduce tgt
    let g' ← g.change tgt'
    return ← structClose g' userArgs depth
  if let .const c _ := tgt.getAppFn then
    if ← isPropStruct c then
      let gs ← g.constructor
      let mut rem : Array MVarId := #[]
      for gi in gs do
        rem := rem ++ (← structClose gi userArgs (depth + 1))
      return rem
  if let some (_, _) := tgt.and? then
    let gs ← g.constructor
    let mut rem : Array MVarId := #[]
    for gi in gs do
      rem := rem ++ (← structClose gi userArgs depth)
    return rem
  if tgt.isForall then
    let (_, g1) ← g.intro1P
    return ← structClose g1 userArgs depth
  if ← tryCloseLeafWith g none #[] userArgs then
    return #[]
  let gNorm ← simpLeafOnce g #[] userArgs
  return #[gNorm]

end SymbolicExec.BvFrame

/-- `roof_bv_frame` transports a `Prop`-valued `BvWaveState` invariant `structure` or
conjunction from a prior state hypothesis `h : Inv ... st` to `Inv ... st'`, automatically
closing unchanged register/memory fields and `BitVec` counter arithmetic via `roof_bv_simp`,
`roof_bv_word`, and `omega`, while leaving genuine semantic obligations focused with `hprev`. -/
syntax (name := roofBvFrame) "roof_bv_frame" (ppSpace term:max)?
  (" using " "[" (Lean.Parser.Tactic.simpStar <|> Lean.Parser.Tactic.simpErase <|>
    Lean.Parser.Tactic.simpLemma),* "]")? : tactic

/-- `roof_bv_struct` decomposes an initial `Prop`-valued `BvWaveState` invariant `structure`
or conjunction goal and closes closed register/memory/`BitVec` initialization obligations. -/
syntax (name := roofBvStruct) "roof_bv_struct"
  (" using " "[" (Lean.Parser.Tactic.simpStar <|> Lean.Parser.Tactic.simpErase <|>
    Lean.Parser.Tactic.simpLemma),* "]")? : tactic

open Lean Meta Elab Tactic in
elab_rules : tactic
  | `(tactic| roof_bv_frame $[$h?]? $[using [$args,*]]?) => withMainContext do
    let g0 ← getMainGoal
    let tgt ← instantiateMVars (← g0.getType)
    let hExpr ← match h? with
      | some hTerm => Term.elabTerm hTerm none
      | none =>
        let some e ← SymbolicExec.BvFrame.findMatchingHyp? tgt
          | throwError "roof_bv_frame: no hypothesis matches goal head{indentExpr tgt}"
        pure e
    let hTy ← instantiateMVars (← inferType hExpr)
    if let (.const c₁ _, .const c₂ _) := (tgt.cleanupAnnotations.getAppFn,
        hTy.cleanupAnnotations.getAppFn) then
      if c₁ == c₂ then
        let tgtArgs := tgt.cleanupAnnotations.getAppArgs
        let hArgs := hTy.cleanupAnnotations.getAppArgs
        let n := min tgtArgs.size hArgs.size
        for idx in [:n] do
          if idx + 1 < tgtArgs.size && tgtArgs[idx]!.hasExprMVar then
            discard <| isDefEq tgtArgs[idx]! hArgs[idx]!
    let auxFacts ← SymbolicExec.BvFrame.collectAuxFacts hExpr hTy #[]
    let userArgs := args.map (·.getElems.map (·.raw)) |>.getD #[]
    let rem ← SymbolicExec.BvFrame.frameField g0 hExpr auxFacts userArgs
    replaceMainGoal rem.toList

open Lean Meta Elab Tactic in
elab_rules : tactic
  | `(tactic| roof_bv_struct $[using [$args,*]]?) => withMainContext do
    let g0 ← getMainGoal
    let userArgs := args.map (·.getElems.map (·.raw)) |>.getD #[]
    let rem ← SymbolicExec.BvFrame.structClose g0 userArgs
    replaceMainGoal rem.toList

end

end RoofLean.Lang
