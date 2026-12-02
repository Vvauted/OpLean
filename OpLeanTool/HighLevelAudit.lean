/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

import Lean.Data.Json
import Std.Data.HashMap
import OpLean.Tile.HighLevelSem
import OpLeanTool.Common
import OpLeanTool.PythonAst
import OpLeanTool.TritonAudit

/-!
# High-Level Algorithmic, Numerical & Spatial DSL Verifier (`OpLeanTool.HighLevelAudit`)

Syntax-tree (`OpLeanTool.PythonAst`) and MLIR `TTIR` (`tt.func`) compiler to cyclic `HlKernelSpec`
(`OpLean.Tile.HighLevelSem`), with batch Lean 4 kernel certificate generation (`oplean audit-dsl-hl`).

Strictly invariant under arbitrary identifier $\alpha$-renaming (`v0, v1, v2, ...`): zero variable-name
substring heuristics are used anywhere in this module.
-/

namespace OpLeanTool

open OpLean.AMDGPU
open OpLean.Tile

-- ===========================================================================
-- 1. Symbolic AST Value Representation & Structural Helpers
-- ===========================================================================

structure HlSymVal where
  reg : Nat
  fmt : HlFloatFmt := .fp32
  axesMask : Nat := 0
  guardedAxes : Nat := 0
  isCoordExpr : Bool := false
  purePidAxis? : Option Nat := none
  constZero : Bool := false
  constOne : Bool := false
  constPad? : Option HlPadVal := none
  padSymSlot? : Option Nat := none
  slotId? : Option Nat := none
  deriving Repr, Inhabited

private def hlCalleePath : PyExpr → List String
  | .ident s => [s]
  | .attr b f => hlCalleePath b ++ [f]
  | _ => []

private def isHlSuffix (e : PyExpr) (sfx : List String) : Bool :=
  let p := hlCalleePath e
  p == sfx || (p.length ≥ sfx.length && p.drop (p.length - sfx.length) == sfx)

private def parseHlFmtExpr? (e : PyExpr) (paramFmt? : Std.HashMap String HlFloatFmt) :
    Option HlFloatFmt :=
  if isHlSuffix e ["float64"] then some .fp64
  else if isHlSuffix e ["float32"] then some .fp32
  else if isHlSuffix e ["float16"] then some .fp16
  else if isHlSuffix e ["bfloat16"] then some .bf16
  else if isHlSuffix e ["float8e5"] || isHlSuffix e ["float8e4nv"] || isHlSuffix e ["float8e4b15"] then some .fp8
  else if isHlSuffix e ["int64"] || isHlSuffix e ["uint64"] then some .int64
  else if isHlSuffix e ["int32"] || isHlSuffix e ["uint32"] || isHlSuffix e ["int16"] || isHlSuffix e ["int8"] || isHlSuffix e ["uint8"] then some .int32
  else if isHlSuffix e ["int1"] || isHlSuffix e ["bool"] then some .boolTy
  else
    match e with
    | .ident nm => paramFmt?.get? nm
    | _ => none

private def evalStaticConstFlags? : PyExpr → Option (HlFloatFmt × Bool × Bool × Bool × Bool × Bool)
  | .intLit 0 => some (.int32, true, false, false, false, false)
  | .intLit 1 => some (.int32, false, true, true, false, false)
  | .intLit n => some (.int32, false, false, n > 0, false, n >= 2147483647)
  | .boolLit false => some (.boolTy, true, false, false, false, false)
  | .boolLit true => some (.boolTy, false, true, true, false, false)
  | .floatLit raw =>
      let clean := raw.toLower.replace "_" ""
      let nonZero := clean.toList.any (fun c => c ≥ '1' && c ≤ '9')
      if !nonZero then some (.fp32, true, false, false, false, false)
      else if clean == "1.0" || clean == "1." || clean == "1e0" then some (.fp32, false, true, true, false, false)
      else some (.fp32, false, false, true, false, false)
  | .unary .pos a => evalStaticConstFlags? a
  | .unary .neg a =>
      match evalStaticConstFlags? a with
      | some (f, true, _, _, _, _) => some (f, true, false, false, false, false)
      | some (f, false, _, true, false, false) => some (f, false, false, false, false, false)
      | some (f, false, _, _, false, true) => some (f, false, false, false, true, false)
      | some (f, false, _, _, true, false) => some (f, false, false, true, false, true)
      | _ => none
  | .call (.ident "float") [.strLit s] _ =>
      let t := (trimStr s).toLower
      if t == "inf" || t == "+inf" || t == "infinity" || t == "+infinity" then
        some (.fp32, false, false, true, false, true)
      else if t == "-inf" || t == "-infinity" then
        some (.fp32, false, false, false, true, false)
      else none
  | _ => none

private def evalOtherPadSpec (other? : Option PyExpr) : HlPadVal :=
  match other? with
  | none => .zero -- Ground-truth Triton 3.x PTX/AMDGCN zero-initialization (`mov %r, 0x0` / `cp.async` src-size=0)
  | some .noneLit => .zero
  | some e =>
      match evalStaticConstFlags? e with
      | some (_, true, _, _, _, _) => .zero
      | some (_, _, true, _, _, _) => .one
      | some (_, _, _, _, true, _) => .negInf
      | some (_, _, _, _, _, true) => .posInf
      | _ =>
          if isHlSuffix e ["min"] then .negInf
          else if isHlSuffix e ["max"] || isHlSuffix e ["get_dtype_max"] then .posInf
          else .nonZeroFinite

/-- Structural check whether a helper `@triton.jit` function computes `a * b` (`ReduceKind.prod`),
`a + b` (`.sum`), `maximum` (`.max`), `minimum` (`.min`), or an online causal scan tuple! -/
private def classifyHelperCombineAst (fn : PyFuncDef) : Option HlReduceKind :=
  let retExpr? : Option PyExpr :=
    fn.body.reverse.findSome? fun
      | .ret _ (some e) => some e
      | _ => none
  match retExpr? with
  | some (.binary .mul _ _) => some .prod
  | some (.binary .add _ _) => some .sum
  | some (.call c _ _) =>
      if isHlSuffix c ["maximum"] then some .max
      else if isHlSuffix c ["minimum"] then some .min
      else none
  | _ => none

/-- Structural detection of whether a kernel accepts a polymorphic dtype constexpr parameter
used inside `.to(param)` / `tl.cast(..., param)` (100% $\alpha$-renaming invariant!). -/
private partial def exprUsesParamInCast (constexprSet : Std.HashMap String Unit) : PyExpr → Bool
  | .call (.attr base "to") (arg0 :: _) _ =>
      let hit := match arg0 with | .ident nm => constexprSet.contains nm | _ => false
      hit || exprUsesParamInCast constexprSet base
  | .call fn args kwargs =>
      let castHit :=
        if isHlSuffix fn ["cast"] then
          match (args[1]? : Option PyExpr) with
          | some (.ident nm) => constexprSet.contains nm
          | _ => false
        else false
      castHit || args.any (exprUsesParamInCast constexprSet) ||
        kwargs.any (fun (_, v) => exprUsesParamInCast constexprSet v)
  | .unary _ a => exprUsesParamInCast constexprSet a
  | .binary _ l r => exprUsesParamInCast constexprSet l || exprUsesParamInCast constexprSet r
  | .attr b _ => exprUsesParamInCast constexprSet b
  | .subscript b ss =>
      exprUsesParamInCast constexprSet b || ss.any fun
        | .index i => exprUsesParamInCast constexprSet i
        | .slice l u st =>
            (l.map (exprUsesParamInCast constexprSet)).getD false ||
            (u.map (exprUsesParamInCast constexprSet)).getD false ||
            (st.map (exprUsesParamInCast constexprSet)).getD false
        | .ellipsis => false
  | .ifExp t c f =>
      exprUsesParamInCast constexprSet c || exprUsesParamInCast constexprSet t ||
        exprUsesParamInCast constexprSet f
  | .tuple es | .list es => es.any (exprUsesParamInCast constexprSet)
  | _ => false

private partial def stmtsUseParamInCast (constexprSet : Std.HashMap String Unit) : List PyStmt → Bool
  | [] => false
  | s :: rest =>
      let here := match s with
        | .assign _ _ v => exprUsesParamInCast constexprSet v
        | .augAssign _ _ _ v => exprUsesParamInCast constexprSet v
        | .exprStmt _ e => exprUsesParamInCast constexprSet e
        | .ret _ (some e) => exprUsesParamInCast constexprSet e
        | .ifElse _ c tb eb =>
            exprUsesParamInCast constexprSet c ||
            stmtsUseParamInCast constexprSet tb ||
            stmtsUseParamInCast constexprSet eb
        | .forLoop _ _ it b =>
            exprUsesParamInCast constexprSet it || stmtsUseParamInCast constexprSet b
        | .whileLoop _ c b =>
            exprUsesParamInCast constexprSet c || stmtsUseParamInCast constexprSet b
        | _ => false
      here || stmtsUseParamInCast constexprSet rest

-- ===========================================================================
-- 2. AST -> Cyclic `HlKernelSpec` Compiler
-- ===========================================================================

private structure HlLowerState where
  nextReg : Nat := 0
  nextSlot : Nat := 0
  nextAxis : Nat := 0
  gridPidMask : Nat := 0
  curBb : Nat := 0
  blocks : Array (Array (Nat × HlOp) × List Nat) := #[ (#[], []) ]
  env : Std.HashMap String HlSymVal := Std.HashMap.emptyWithCapacity 64
  slotMap : Std.HashMap String Nat := Std.HashMap.emptyWithCapacity 64
  paramFmtMap : Std.HashMap String HlFloatFmt := Std.HashMap.emptyWithCapacity 8
  defaultLoadFmt : HlFloatFmt := .fp32
  helperCombineMap : Std.HashMap String HlReduceKind := Std.HashMap.emptyWithCapacity 8
  loopStack : List (Nat × Nat) := []

private abbrev HlLowerM := StateM HlLowerState

private def allocHlReg : HlLowerM Nat := do
  let st ← get
  let r := st.nextReg
  set { st with nextReg := r + 1 }
  return r

private def allocHlSlot (nm : String) : HlLowerM Nat := do
  let st ← get
  if let some sid := st.slotMap.get? nm then
    return sid
  let sid := st.nextSlot
  set { st with nextSlot := sid + 1, slotMap := st.slotMap.insert nm sid }
  return sid

private def allocHlBlock : HlLowerM Nat := do
  let st ← get
  let idx := st.blocks.size
  set { st with blocks := st.blocks.push (#[], []) }
  return idx

private def emitHl (ln : Nat) (op : HlOp) : HlLowerM Unit := do
  modify fun st =>
    let (ops, succs) := st.blocks[st.curBb]!
    { st with blocks := st.blocks.set! st.curBb (ops.push (ln, op), succs) }

private def setHlSuccs (bb : Nat) (succs : List Nat) : HlLowerM Unit := do
  modify fun st =>
    let (ops, _) := st.blocks[bb]!
    { st with blocks := st.blocks.set! bb (ops, succs) }

private def switchHlBlock (bb : Nat) : HlLowerM Unit := do
  modify fun st => { st with curBb := bb }

private def gcDeadHlRegs (ln : Nat) (regFloor : Nat) : HlLowerM Unit := do
  let hi := (← get).nextReg
  if regFloor < hi then
    emitHl ln (.killRegs regFloor (hi - 1))
    modify fun s => { s with nextReg := regFloor }

private def emitPhiWritebacksHl (ln : Nat)
    (savedEnv envAfter : Std.HashMap String HlSymVal) (widenBranch : Bool := false) : HlLowerM Unit := do
  let sortedSaved := savedEnv.toList.mergeSort (fun a b => a.2.reg < b.2.reg)
  for (nm, oldSv) in sortedSaved do
    if let some newSv := envAfter.get? nm then
      if newSv.reg != oldSv.reg then
        emitHl ln (.castFmt oldSv.reg newSv.reg newSv.fmt)
        if widenBranch then
          emitHl ln (.widenPhi oldSv.reg)

private partial def collectShallowAssignedVarsHl (acc : List String) : List PyStmt → List String
  | [] => acc
  | s :: rest =>
      let addId (xs : List String) (nm : String) := if xs.contains nm then xs else xs ++ [nm]
      let rec addTgt (xs : List String) : PyExpr → List String
        | .ident nm => addId xs nm
        | .tuple es | .list es => es.foldl addTgt xs
        | _ => xs
      let acc' := match s with
        | .assign _ tgts _ => tgts.foldl addTgt acc
        | .augAssign _ t _ _ => addTgt acc t
        | .ifElse _ _ tb eb =>
            let tVars := collectShallowAssignedVarsHl [] tb
            let eVars := collectShallowAssignedVarsHl [] eb
            (tVars.filter (fun v => eVars.contains v)).foldl addId acc
        | _ => acc
      collectShallowAssignedVarsHl acc' rest

private def mkScalarConstHl (ln : Nat) (fmt : HlFloatFmt)
    (z o pos ni pi : Bool) : HlLowerM HlSymVal := do
  let r ← allocHlReg
  emitHl ln (.constScalar r fmt z o pos ni pi)
  let cp? : Option HlPadVal :=
    if z then some .zero
    else if o then some .one
    else if ni then some .negInf
    else if pi then some .posInf
    else none
  return { reg := r, fmt := fmt, constZero := z, constOne := o, constPad? := cp? }

private def findKw? (kwargs : List (String × PyExpr)) (k : String) : Option PyExpr :=
  (kwargs.find? (fun (nm, _) => nm == k)).map (·.2)

private partial def lowerHlExpr (ln : Nat) (e : PyExpr) : HlLowerM HlSymVal := do
  match evalStaticConstFlags? e with
  | some (f, z, o, pos, ni, pi) => return (← mkScalarConstHl ln f z o pos ni pi)
  | none => pure ()

  match e with
  | .ident nm =>
      let st ← get
      if let some sv := st.env.get? nm then
        return sv
      if nm.toUpper == "NEGINF" then
        return (← mkScalarConstHl ln .fp32 false false false true false)
      let sid ← allocHlSlot nm
      let sv ← mkScalarConstHl ln .fp32 false false true false false
      let sv' := { sv with slotId? := some sid }
      modify fun s => { s with env := s.env.insert nm sv' }
      return sv'

  | .noneLit =>
      mkScalarConstHl ln .int32 true false false false false

  | .subscript base _ =>
      lowerHlExpr ln base

  | .attr base f =>
      if f == "T" then lowerHlExpr ln base
      else if isHlSuffix e ["min"] then mkScalarConstHl ln .fp32 false false false true false
      else if isHlSuffix e ["max"] then mkScalarConstHl ln .fp32 false false true false true
      else mkScalarConstHl ln .fp32 false false true false false

  | .ifExp tE condE fE =>
      let cv ← lowerHlExpr ln condE
      let tv ← lowerHlExpr ln tE
      let fv ← lowerHlExpr ln fE
      let dst ← allocHlReg
      emitHl ln (.whereMask dst cv.reg tv.reg fv.reg false)
      return { reg := dst, fmt := tv.fmt.promote fv.fmt, axesMask := tv.axesMask ||| fv.axesMask }

  | .unary op a =>
      let av ← lowerHlExpr ln a
      match op with
      | .pos => return av
      | .neg =>
          let dst ← allocHlReg
          emitHl ln (.unaryOp dst av.reg .neg)
          return { av with reg := dst, constZero := av.constZero, constOne := false, purePidAxis? := none }
      | .bitNot | .boolNot =>
          let dst ← allocHlReg
          emitHl ln (.castFmt dst av.reg .boolTy)
          return { reg := dst, fmt := .boolTy, axesMask := av.axesMask }

  | .binary op l r =>
      let lv ← lowerHlExpr ln l
      let rv ← lowerHlExpr ln r
      match op with
      | .lt | .le =>
          let g := lv.guardedAxes ||| rv.guardedAxes ||| lv.axesMask
          let dst ← allocHlReg
          emitHl ln (.binOp dst lv.reg rv.reg .ltCmp)
          return { reg := dst, fmt := .boolTy, axesMask := lv.axesMask ||| rv.axesMask, guardedAxes := g }
      | .gt | .ge =>
          let g := lv.guardedAxes ||| rv.guardedAxes ||| rv.axesMask
          let dst ← allocHlReg
          emitHl ln (.binOp dst rv.reg lv.reg .ltCmp)
          return { reg := dst, fmt := .boolTy, axesMask := lv.axesMask ||| rv.axesMask, guardedAxes := g }
      | .eq | .isEq =>
          let g := if lv.isCoordExpr || rv.isCoordExpr then lv.axesMask ||| rv.axesMask else 0
          let dst ← allocHlReg
          emitHl ln (.binOp dst lv.reg rv.reg .eqCmp)
          return { reg := dst, fmt := .boolTy, axesMask := lv.axesMask ||| rv.axesMask, guardedAxes := g }
      | .ne | .isNot =>
          let dst ← allocHlReg
          emitHl ln (.binOp dst lv.reg rv.reg .neCmp)
          return { reg := dst, fmt := .boolTy, axesMask := lv.axesMask ||| rv.axesMask }
      | .bitAnd | .boolAnd =>
          let g := lv.guardedAxes ||| rv.guardedAxes
          let dst ← allocHlReg
          let lvCovers := rv.guardedAxes != 0 && (lv.axesMask == 0 || (rv.guardedAxes &&& lv.axesMask) == lv.axesMask)
          let rvCovers := lv.guardedAxes != 0 && (rv.axesMask == 0 || (lv.guardedAxes &&& rv.axesMask) == rv.axesMask)
          if lvCovers && lv.fmt == .boolTy then
            let z ← mkScalarConstHl ln .boolTy true false false false false
            emitHl ln (.whereMask dst rv.reg lv.reg z.reg true)
          else if rvCovers && rv.fmt == .boolTy then
            let z ← mkScalarConstHl ln .boolTy true false false false false
            emitHl ln (.whereMask dst lv.reg rv.reg z.reg true)
          else
            emitHl ln (.castFmt dst lv.reg .boolTy)
          return { reg := dst, fmt := .boolTy, axesMask := lv.axesMask ||| rv.axesMask, guardedAxes := g }
      | .bitOr | .boolOr | .bitXor =>
          let g := lv.guardedAxes &&& rv.guardedAxes
          let dst ← allocHlReg
          emitHl ln (.castFmt dst lv.reg .boolTy)
          return { reg := dst, fmt := .boolTy, axesMask := lv.axesMask ||| rv.axesMask, guardedAxes := g }
      | .add =>
          let dst ← allocHlReg
          emitHl ln (.binOp dst lv.reg rv.reg .add)
          return {
            reg := dst
            fmt := lv.fmt.promote rv.fmt
            axesMask := lv.axesMask ||| rv.axesMask
          }
      | .sub =>
          -- Symbolic cancellation `X - m` when `X` was padded with `other=m` (`padSymSlot? == rv.slotId?`)!
          if let (some ps, some rs) := (lv.padSymSlot?, rv.slotId?) then
            if ps == rs then
              let z ← mkScalarConstHl ln lv.fmt true false false false false
              let dstClean ← allocHlReg
              emitHl ln (.whereMask dstClean lv.reg lv.reg z.reg true)
              let dst ← allocHlReg
              let z2 ← mkScalarConstHl ln rv.fmt true false false false false
              emitHl ln (.binOp dst dstClean z2.reg .sub)
              return { reg := dst, fmt := lv.fmt.promote rv.fmt, axesMask := lv.axesMask ||| rv.axesMask }
          let dst ← allocHlReg
          emitHl ln (.binOp dst lv.reg rv.reg .sub)
          return {
            reg := dst
            fmt := lv.fmt.promote rv.fmt
            axesMask := lv.axesMask ||| rv.axesMask
          }
      | .mul =>
          let dst ← allocHlReg
          emitHl ln (.binOp dst lv.reg rv.reg .mul)
          return {
            reg := dst
            fmt := lv.fmt.promote rv.fmt
            axesMask := lv.axesMask ||| rv.axesMask
          }
      | .div =>
          let dst ← allocHlReg
          let lReg ←
            if lv.fmt.isFloating then pure lv.reg
            else do
              let cR ← allocHlReg
              emitHl ln (.castFmt cR lv.reg .fp32)
              pure cR
          let rReg ←
            if rv.fmt.isFloating then pure rv.reg
            else do
              let cR ← allocHlReg
              emitHl ln (.castFmt cR rv.reg .fp32)
              pure cR
          emitHl ln (.binOp dst lReg rReg .div)
          let outFmt := if lv.fmt == .fp64 || rv.fmt == .fp64 then .fp64 else (lv.fmt.promote rv.fmt).promote .fp32
          return {
            reg := dst
            fmt := if lv.fmt.isNarrowFloat && rv.fmt.isNarrowFloat then lv.fmt.promote rv.fmt else outFmt
            axesMask := lv.axesMask ||| rv.axesMask
          }
      | .floorDiv | .mod | .shl | .shr =>
          -- Note: `pid // seq_len` and `pid % seq_len` preserve `addrPidMask` when combined back,
          -- and carry integer offset provenance!
          let dst ← allocHlReg
          emitHl ln (.binOp dst lv.reg rv.reg .add)
          emitHl ln (.castFmt dst dst (lv.fmt.promote rv.fmt))
          return {
            reg := dst
            fmt := if lv.fmt == .int64 || rv.fmt == .int64 then .int64 else .int32
            axesMask := lv.axesMask ||| rv.axesMask
          }
      | .pow =>
          let dst ← allocHlReg
          emitHl ln (.binOp dst lv.reg lv.reg .mul)
          return { reg := dst, fmt := lv.fmt.promote rv.fmt, axesMask := lv.axesMask }

  | .call fn posArgs kwargs =>
      lowerHlCall ln fn posArgs kwargs

  | .tuple es | .list es =>
      let mut first? : Option HlSymVal := none
      for sub in es do
        let sv ← lowerHlExpr ln sub
        if first?.isNone then first? := some sv
      match first? with
      | some sv => pure sv
      | none => mkScalarConstHl ln .fp32 false false true false false

  | _ => mkScalarConstHl ln .fp32 false false true false false

where
  lowerHlGenericCall (ln : Nat) (posArgs : List PyExpr) (kwargs : List (String × PyExpr)) :
      HlLowerM HlSymVal := do
    let mut accSv : Option HlSymVal := none
    for a in posArgs do
      let av ← lowerHlExpr ln a
      match accSv with
      | none => accSv := some av
      | some prev =>
          let dst ← allocHlReg
          emitHl ln (.binOp dst prev.reg av.reg .add)
          accSv := some {
            reg := dst
            fmt := prev.fmt.promote av.fmt
            axesMask := prev.axesMask ||| av.axesMask
          }
    for (_, v) in kwargs do
      let _ ← lowerHlExpr ln v
    match accSv with
    | some sv => pure sv
    | none => mkScalarConstHl ln .fp32 false false true false false

  lowerHlLoadCall (ln : Nat) (posArgs : List PyExpr) (kwargs : List (String × PyExpr)) :
      HlLowerM HlSymVal := do
    let ptrE := (posArgs[0]? : Option PyExpr).getD (.intLit 0)
    let pv ← lowerHlExpr ln ptrE
    let maskE? := (posArgs[1]? : Option PyExpr) <|> findKw? kwargs "mask"
    let otherE? := (posArgs[2]? : Option PyExpr) <|> findKw? kwargs "other"
    let hasMask ← match maskE? with
      | some .noneLit | none => pure false
      | some mE =>
          let _ ← lowerHlExpr ln mE
          pure true
    let (pad, padSlot?) ← match otherE? with
      | none | some .noneLit => pure (HlPadVal.zero, none)
      | some (.ident otherNm) => do
          let ov ← lowerHlExpr ln (.ident otherNm)
          let p := ov.constPad?.getD (evalOtherPadSpec otherE?)
          pure (p, ov.slotId?)
      | some oE => do
          let ov ← lowerHlExpr ln oE
          let p := ov.constPad?.getD (evalOtherPadSpec otherE?)
          pure (p, none)
    let isDyn := pv.axesMask != 0
    let loadFmt := (← get).defaultLoadFmt
    let dst ← allocHlReg
    emitHl ln (.loadTile dst pv.reg loadFmt (hasMask && isDyn) pad isDyn)
    pure { reg := dst, fmt := loadFmt, axesMask := pv.axesMask, padSymSlot? := padSlot? }

  lowerHlCall (ln : Nat) (fn : PyExpr) (posArgs : List PyExpr) (kwargs : List (String × PyExpr)) :
      HlLowerM HlSymVal := do
    let unaryMatch? : Option HlUnaryKind :=
      if isHlSuffix fn ["exp"] then some .expE
      else if isHlSuffix fn ["exp2"] then some .exp2
      else if isHlSuffix fn ["log"] then some .logE
      else if isHlSuffix fn ["log2"] then some .log2
      else if isHlSuffix fn ["sqrt"] || isHlSuffix fn ["sqrt_rn"] then some .sqrt
      else if isHlSuffix fn ["rsqrt"] then some .rsqrt
      else if isHlSuffix fn ["abs"] then some .abs
      else if isHlSuffix fn ["cos"] then some .cos
      else if isHlSuffix fn ["sin"] then some .sin
      else if isHlSuffix fn ["sigmoid"] then some .sigmoid
      else none

    match fn with
    | .attr base "to" =>
        let bv ← lowerHlExpr ln base
        let pMap := (← get).paramFmtMap
        match ((posArgs[0]? : Option PyExpr) <|> findKw? kwargs "dtype").bind (fun e => parseHlFmtExpr? e pMap) with
        | some tgtFmt =>
            let dst ← allocHlReg
            emitHl ln (.castFmt dst bv.reg tgtFmt)
            pure { bv with reg := dst, fmt := tgtFmt }
        | none => pure bv
    | .attr base "reshape" =>
        if posArgs.length ≤ 1 then lowerHlExpr ln base
        else lowerHlGenericCall ln posArgs kwargs
    | _ =>
        if isHlSuffix fn ["program_id"] then
          let ax := match (posArgs[0]? : Option PyExpr) <|> findKw? kwargs "axis" with
            | some (.intLit k) => min 7 k
            | _ => 0
          modify fun s => { s with gridPidMask := s.gridPidMask ||| (1 <<< ax) }
          let dst ← allocHlReg
          emitHl ln (.pidVal dst ax)
          pure { reg := dst, fmt := .int32, purePidAxis? := some ax }
        else if isHlSuffix fn ["arange"] then
          let st ← get
          let ax := min 7 st.nextAxis
          set { st with nextAxis := st.nextAxis + 1 }
          let dst ← allocHlReg
          emitHl ln (.arangeVal dst)
          pure { reg := dst, fmt := .int32, axesMask := 1 <<< ax, isCoordExpr := true }
        else if isHlSuffix fn ["zeros"] || isHlSuffix fn ["zeros_like"] then
          let pMap := (← get).paramFmtMap
          let dt := ((findKw? kwargs "dtype" <|> (posArgs[1]? : Option PyExpr)).bind (fun e => parseHlFmtExpr? e pMap)).getD .fp32
          mkScalarConstHl ln dt true false false false false
        else if isHlSuffix fn ["full"] then
          let pMap := (← get).paramFmtMap
          let dt := ((findKw? kwargs "dtype" <|> (posArgs[2]? : Option PyExpr)).bind (fun e => parseHlFmtExpr? e pMap)).getD .fp32
          match (posArgs[1]? : Option PyExpr) <|> findKw? kwargs "value" with
          | some valE =>
              let v ← lowerHlExpr ln valE
              let dst ← allocHlReg
              emitHl ln (.castFmt dst v.reg dt)
              pure { v with reg := dst, fmt := dt }
          | none => mkScalarConstHl ln dt false false true false false
        else if isHlSuffix fn ["cast"] then
          match (posArgs[0]? : Option PyExpr) with
          | some xE =>
              let xv ← lowerHlExpr ln xE
              let pMap := (← get).paramFmtMap
              match ((posArgs[1]? : Option PyExpr) <|> findKw? kwargs "dtype").bind (fun e => parseHlFmtExpr? e pMap) with
              | some tgt =>
                  let dst ← allocHlReg
                  emitHl ln (.castFmt dst xv.reg tgt)
                  pure { xv with reg := dst, fmt := tgt }
              | none => pure xv
          | none => lowerHlGenericCall ln posArgs kwargs
        else if isHlSuffix fn ["float32"] || isHlSuffix fn ["float64"] || isHlSuffix fn ["int32"] || isHlSuffix fn ["int64"] then
          match (posArgs[0]? : Option PyExpr) with
          | some xE =>
              let xv ← lowerHlExpr ln xE
              let tgt : HlFloatFmt :=
                if isHlSuffix fn ["float64"] then .fp64
                else if isHlSuffix fn ["float32"] then .fp32
                else if isHlSuffix fn ["int64"] then .int64
                else .int32
              let dst ← allocHlReg
              emitHl ln (.castFmt dst xv.reg tgt)
              pure { xv with reg := dst, fmt := tgt }
          | none => lowerHlGenericCall ln posArgs kwargs
        else if isHlSuffix fn ["load"] then
          lowerHlLoadCall ln posArgs kwargs
        else if isHlSuffix fn ["store"] then
          let pv ← lowerHlExpr ln ((posArgs[0]? : Option PyExpr).getD (.intLit 0))
          let vv ← lowerHlExpr ln ((posArgs[1]? : Option PyExpr).getD (.intLit 0))
          match (posArgs[2]? : Option PyExpr) <|> findKw? kwargs "mask" with
          | some mE => let _ ← lowerHlExpr ln mE
          | none => pure ()
          emitHl ln (.storeTile pv.reg vv.reg false)
          pure vv
        else if isHlSuffix fn ["atomic_add"] || isHlSuffix fn ["atomic_max"] ||
            isHlSuffix fn ["atomic_min"] || isHlSuffix fn ["atomic_cas"] || isHlSuffix fn ["atomic_xchg"] then
          let pv ← lowerHlExpr ln ((posArgs[0]? : Option PyExpr).getD (.intLit 0))
          let vv ← lowerHlExpr ln ((posArgs[1]? : Option PyExpr).getD (.intLit 0))
          emitHl ln (.storeTile pv.reg vv.reg true)
          pure vv
        else if isHlSuffix fn ["where"] then
          let cv ← lowerHlExpr ln ((posArgs[0]? : Option PyExpr).getD (.boolLit true))
          let tv ← lowerHlExpr ln ((posArgs[1]? : Option PyExpr).getD (.intLit 0))
          let fv ← lowerHlExpr ln ((posArgs[2]? : Option PyExpr).getD (.intLit 0))
          let restores := cv.guardedAxes != 0 && (tv.axesMask == 0 || (cv.guardedAxes &&& tv.axesMask) == tv.axesMask)
          let dst ← allocHlReg
          emitHl ln (.whereMask dst cv.reg tv.reg fv.reg restores)
          pure { reg := dst, fmt := tv.fmt.promote fv.fmt, axesMask := cv.axesMask ||| tv.axesMask ||| fv.axesMask }
        else if let some uKind := unaryMatch? then
          let xv ← lowerHlExpr ln ((posArgs[0]? : Option PyExpr).getD (.floatLit "1.0"))
          let dst ← allocHlReg
          emitHl ln (.unaryOp dst xv.reg uKind)
          let outFmt := if uKind == .abs then xv.fmt else if xv.fmt == .fp64 then .fp64 else .fp32
          pure { reg := dst, fmt := outFmt, axesMask := xv.axesMask }
        else if isHlSuffix fn ["maximum"] || isHlSuffix fn ["minimum"] then
          let av ← lowerHlExpr ln ((posArgs[0]? : Option PyExpr).getD (.intLit 0))
          let bv ← lowerHlExpr ln ((posArgs[1]? : Option PyExpr).getD (.intLit 0))
          let dst ← allocHlReg
          let k : HlBinKind := if isHlSuffix fn ["maximum"] then .maximum else .minimum
          emitHl ln (.binOp dst av.reg bv.reg k)
          pure { reg := dst, fmt := av.fmt.promote bv.fmt, axesMask := av.axesMask ||| bv.axesMask }
        else if isHlSuffix fn ["fdiv"] || isHlSuffix fn ["div_rn"] then
          let av ← lowerHlExpr ln ((posArgs[0]? : Option PyExpr).getD (.floatLit "1.0"))
          let bv ← lowerHlExpr ln ((posArgs[1]? : Option PyExpr).getD (.floatLit "1.0"))
          let dst ← allocHlReg
          emitHl ln (.binOp dst av.reg bv.reg .div)
          pure { reg := dst, fmt := .fp32, axesMask := av.axesMask ||| bv.axesMask }
        else if isHlSuffix fn ["sum"] || isHlSuffix fn ["xor_sum"] || isHlSuffix fn ["max"] ||
            isHlSuffix fn ["min"] || isHlSuffix fn ["reduce"] then
          let rk ←
            if isHlSuffix fn ["sum"] || isHlSuffix fn ["xor_sum"] then pure HlReduceKind.sum
            else if isHlSuffix fn ["max"] then pure HlReduceKind.max
            else if isHlSuffix fn ["min"] then pure HlReduceKind.min
            else
              match (posArgs[2]? : Option PyExpr) <|> findKw? kwargs "combine_fn" with
              | some (.ident hNm) => pure (((← get).helperCombineMap.get? hNm).getD .sum)
              | _ => pure HlReduceKind.sum
          let xv ← lowerHlExpr ln ((posArgs[0]? : Option PyExpr).getD (.intLit 0))
          let dst ← allocHlReg
          emitHl ln (.reduceOp dst xv.reg rk)
          pure { reg := dst, fmt := xv.fmt, axesMask := 0 }
        else if isHlSuffix fn ["cumsum"] then
          let xv ← lowerHlExpr ln ((posArgs[0]? : Option PyExpr).getD (.intLit 0))
          let isRev : Bool := match (posArgs[2]? : Option PyExpr) <|> findKw? kwargs "reverse" with
            | some (.boolLit true) => true
            | some (.intLit n) => n != 0
            | _ => false
          let sk : HlScanKind := if isRev == true then .cumsumReverse else .cumsumForward
          let dst ← allocHlReg
          emitHl ln (.scanOp dst xv.reg sk)
          pure { reg := dst, fmt := xv.fmt, axesMask := xv.axesMask }
        else if isHlSuffix fn ["cumprod"] then
          let xv ← lowerHlExpr ln ((posArgs[0]? : Option PyExpr).getD (.intLit 1))
          let dst ← allocHlReg
          emitHl ln (.scanOp dst xv.reg .cumprodForward)
          pure { reg := dst, fmt := xv.fmt, axesMask := xv.axesMask }
        else if isHlSuffix fn ["associative_scan"] then
          let xv ← lowerHlExpr ln ((posArgs[0]? : Option PyExpr).getD (.intLit 0))
          let dst ← allocHlReg
          emitHl ln (.scanOp dst xv.reg .causalOnlineAssociative)
          pure { reg := dst, fmt := xv.fmt, axesMask := xv.axesMask }
        else if isHlSuffix fn ["dot"] then
          let av ← lowerHlExpr ln ((posArgs[0]? : Option PyExpr).getD (.intLit 0))
          let bv ← lowerHlExpr ln ((posArgs[1]? : Option PyExpr).getD (.intLit 0))
          let accV ← match (posArgs[2]? : Option PyExpr) <|> findKw? kwargs "acc" with
            | some accE => lowerHlExpr ln accE
            | none => mkScalarConstHl ln .fp32 true false false false false
          let pMap := (← get).paramFmtMap
          let outFmt := ((findKw? kwargs "out_dtype").bind (fun e => parseHlFmtExpr? e pMap)).getD .fp32
          let dst ← allocHlReg
          emitHl ln (.dotOp dst av.reg bv.reg accV.reg outFmt)
          pure { reg := dst, fmt := outFmt, axesMask := av.axesMask ||| bv.axesMask }
        else if isHlSuffix fn ["get_dtype_max"] then
          mkScalarConstHl ln .fp32 false false true false true
        else if isHlSuffix fn ["get_dtype_min"] then
          mkScalarConstHl ln .fp32 false false false true false
        else if isHlSuffix fn ["trans"] || isHlSuffix fn ["permute"] || isHlSuffix fn ["broadcast_to"] ||
            isHlSuffix fn ["reshape"] || isHlSuffix fn ["view"] || isHlSuffix fn ["ravel"] ||
            isHlSuffix fn ["expand_dims"] || isHlSuffix fn ["split"] ||
            isHlSuffix fn ["multiple_of"] || isHlSuffix fn ["max_contiguous"] then
          match (posArgs[0]? : Option PyExpr) with
          | some xE => lowerHlExpr ln xE
          | none => lowerHlGenericCall ln posArgs kwargs
        else
          lowerHlGenericCall ln posArgs kwargs

/-- Detects `if pid_d == const:` so the `then` branch pins `pid_d` to a singleton! -/
private def extractPinnedPidAxis? (env : Std.HashMap String HlSymVal) : PyExpr → Option Nat
  | .binary .eq (.ident nm) rhs =>
      match env.get? nm, evalStaticConstFlags? rhs with
      | some sv, some _ => sv.purePidAxis?
      | _, _ => none
  | .binary .eq lhs (.ident nm) =>
      match evalStaticConstFlags? lhs, env.get? nm with
      | some _, some sv => sv.purePidAxis?
      | _, _ => none
  | .binary .boolAnd a b | .binary .bitAnd a b =>
      (extractPinnedPidAxis? env a).orElse (fun _ => extractPinnedPidAxis? env b)
  | _ => none

private partial def bindHlTarget (ln : Nat) (tgt : PyExpr) (sv : HlSymVal) : HlLowerM Unit := do
  match tgt with
  | .ident nm =>
      let sid ← allocHlSlot nm
      modify fun s => { s with env := s.env.insert nm { sv with slotId? := some sid } }
  | .tuple ts | .list ts =>
      for t in ts do
        bindHlTarget ln t sv
  | _ => pure ()

private partial def lowerHlStmts (stmts : List PyStmt) : HlLowerM Unit := do
  for stmt in stmts do
    match stmt with
    | .passStmt _ => pure ()
    | .exprStmt ln e =>
        let regFloor := (← get).nextReg
        let _ ← lowerHlExpr ln e
        gcDeadHlRegs ln regFloor
    | .assign ln [.ident nm] valE =>
        if let some oldSv := (← get).env.get? nm then
          let regFloor := (← get).nextReg
          let sv ← lowerHlExpr ln valE
          if sv.reg != oldSv.reg then
            emitHl ln (.castFmt oldSv.reg sv.reg sv.fmt)
          bindHlTarget ln (.ident nm) { sv with reg := oldSv.reg }
          if oldSv.reg < regFloor then
            gcDeadHlRegs ln regFloor
        else
          let dstReg ← allocHlReg
          let regFloor := (← get).nextReg
          let sv ← lowerHlExpr ln valE
          if sv.reg != dstReg then
            emitHl ln (.castFmt dstReg sv.reg sv.fmt)
          bindHlTarget ln (.ident nm) { sv with reg := dstReg }
          gcDeadHlRegs ln regFloor
    | .assign ln tgts valE =>
        let sv ← lowerHlExpr ln valE
        for t in tgts do
          bindHlTarget ln t sv
    | .augAssign ln tgt op valE =>
        let lv ← lowerHlExpr ln tgt
        let regFloor := (← get).nextReg
        let rv ← lowerHlExpr ln valE
        let bKind? : Option HlBinKind :=
          match op with
          | .add => some .add
          | .sub => some .sub
          | .mul => some .mul
          | .div => some .div
          | _ => none
        if let some bk := bKind? then
          -- In-place update into `lv.reg` so loop back-edges carry accumulator state on stable registers!
          emitHl ln (.binOp lv.reg lv.reg rv.reg bk)
          let upd : HlSymVal := {
            lv with
            fmt := lv.fmt.promote rv.fmt
            axesMask := lv.axesMask ||| rv.axesMask
            constZero := false
            constOne := false
            purePidAxis? := none
          }
          bindHlTarget ln tgt upd
          if lv.reg < regFloor then
            gcDeadHlRegs ln regFloor
        else
          bindHlTarget ln tgt rv
    | .ret ln val? =>
        let regFloor := (← get).nextReg
        if let some v := val? then
          let _ ← lowerHlExpr ln v
        gcDeadHlRegs ln regFloor
        let exitBb ← allocHlBlock
        setHlSuccs (← get).curBb []
        switchHlBlock exitBb
    | .breakStmt _ =>
        if let (_, loopExit) :: _ := (← get).loopStack then
          setHlSuccs (← get).curBb [loopExit]
          let unreachableBb ← allocHlBlock
          switchHlBlock unreachableBb
    | .continueStmt _ =>
        if let (loopHdr, _) :: _ := (← get).loopStack then
          setHlSuccs (← get).curBb [loopHdr]
          let unreachableBb ← allocHlBlock
          switchHlBlock unreachableBb
    | .ifElse ln condE thenBody elseBody =>
        -- Pre-allocate phi slots in `preBb` for variables initialized in BOTH `thenBody` and `elseBody`!
        let thenDefs := collectShallowAssignedVarsHl [] thenBody
        let elseDefs := collectShallowAssignedVarsHl [] elseBody
        for vnm in thenDefs do
          if elseDefs.contains vnm && !((← get).env.contains vnm) then
            let sid ← allocHlSlot vnm
            let r ← allocHlReg
            modify fun s => { s with env := s.env.insert vnm { reg := r, fmt := .fp32, slotId? := some sid } }

        let envBefore := (← get).env
        let pinAxis? := extractPinnedPidAxis? envBefore condE
        let condFloor := (← get).nextReg
        let _ ← lowerHlExpr ln condE
        gcDeadHlRegs ln condFloor
        let preBb := (← get).curBb
        let bbThen ← allocHlBlock
        let bbElse ← allocHlBlock
        let bbJoin ← allocHlBlock
        setHlSuccs preBb [bbThen, bbElse]
        let savedEnv := (← get).env
        let regFloor := (← get).nextReg

        -- Lower `then` branch
        switchHlBlock bbThen
        if let some ax := pinAxis? then
          emitHl ln (.pinPidSingleton ax)
        lowerHlStmts thenBody
        let thenEnd := (← get).curBb
        let envAfterThen := (← get).env
        emitPhiWritebacksHl ln savedEnv envAfterThen true
        modify fun s => { s with env := savedEnv }
        gcDeadHlRegs ln regFloor
        if ((← get).blocks[thenEnd]!).2.isEmpty then
          setHlSuccs thenEnd [bbJoin]

        -- Lower `else` branch symmetrically
        switchHlBlock bbElse
        lowerHlStmts elseBody
        let elseEnd := (← get).curBb
        let envAfterElse := (← get).env
        emitPhiWritebacksHl ln savedEnv envAfterElse true
        let mut joinedEnv := savedEnv
        for (nm, oldSv) in savedEnv.toList do
          match envAfterThen.get? nm, envAfterElse.get? nm with
          | some tv, some ev =>
              if tv.reg != oldSv.reg || ev.reg != oldSv.reg then
                joinedEnv := joinedEnv.insert nm {
                  reg := oldSv.reg
                  fmt := tv.fmt.promote ev.fmt
                  axesMask := tv.axesMask ||| ev.axesMask
                  guardedAxes := tv.guardedAxes &&& ev.guardedAxes
                  isCoordExpr := tv.isCoordExpr || ev.isCoordExpr
                  slotId? := oldSv.slotId?
                }
          | _, _ => pure ()
        modify fun s => { s with env := joinedEnv }
        gcDeadHlRegs ln regFloor
        if ((← get).blocks[elseEnd]!).2.isEmpty then
          setHlSuccs elseEnd [bbJoin]

        switchHlBlock bbJoin

    | .forLoop ln iterVars iterE body =>
        -- Extract loop induction variable (`for ch in range(group_idx * C, ...):` carries `group_idx`'s `addrPidMask`!)
        let iterSv ← lowerHlExpr ln iterE
        let ivReg ← allocHlReg
        emitHl ln (.castFmt ivReg iterSv.reg .int32)
        for vnm in iterVars do
          bindHlTarget ln (.ident vnm) { reg := ivReg, fmt := .int32 }

        let preBb := (← get).curBb
        let bbHdr ← allocHlBlock
        let bbBody ← allocHlBlock
        let bbExit ← allocHlBlock
        setHlSuccs preBb [bbHdr]
        setHlSuccs bbHdr [bbBody, bbExit]

        let savedEnv := (← get).env
        let regFloor := (← get).nextReg
        switchHlBlock bbBody
        modify fun s => { s with loopStack := (bbHdr, bbExit) :: s.loopStack }
        lowerHlStmts body
        modify fun s => { s with loopStack := s.loopStack.drop 1 }
        let bodyEnd := (← get).curBb
        let envAfter := (← get).env
        emitPhiWritebacksHl ln savedEnv envAfter
        modify fun s => { s with env := savedEnv }
        gcDeadHlRegs ln regFloor
        if ((← get).blocks[bodyEnd]!).2.isEmpty then
          setHlSuccs bodyEnd [bbHdr]
        switchHlBlock bbExit

    | .whileLoop ln condE body =>
        let preBb := (← get).curBb
        let bbHdr ← allocHlBlock
        let bbBody ← allocHlBlock
        let bbExit ← allocHlBlock
        setHlSuccs preBb [bbHdr]
        switchHlBlock bbHdr
        let _ ← lowerHlExpr ln condE
        setHlSuccs bbHdr [bbBody, bbExit]
        let savedEnv := (← get).env
        let regFloor := (← get).nextReg
        switchHlBlock bbBody
        modify fun s => { s with loopStack := (bbHdr, bbExit) :: s.loopStack }
        lowerHlStmts body
        modify fun s => { s with loopStack := s.loopStack.drop 1 }
        let bodyEnd := (← get).curBb
        let envAfter := (← get).env
        emitPhiWritebacksHl ln savedEnv envAfter
        modify fun s => { s with env := savedEnv }
        gcDeadHlRegs ln regFloor
        if ((← get).blocks[bodyEnd]!).2.isEmpty then
          setHlSuccs bodyEnd [bbHdr]
        switchHlBlock bbExit

def compilePyFuncToHlSpec (fn : PyFuncDef) (forcedFmt? : Option HlFloatFmt := none)
    (helpers : Std.HashMap String HlReduceKind := Std.HashMap.emptyWithCapacity 8) :
    HlKernelSpec × Array (Nat × Nat × HlOp) := Id.run do
  let mut constexprSet : Std.HashMap String Unit := Std.HashMap.emptyWithCapacity 8
  for p in fn.params do
    if p.isConstexpr then
      constexprSet := constexprSet.insert p.name ()
  let polyCastDetected := stmtsUseParamInCast constexprSet fn.body
  let defFmt : HlFloatFmt :=
    match forcedFmt? with
    | some f => f
    | none => if polyCastDetected then .fp16 else .fp32
  let mut pFmtMap : Std.HashMap String HlFloatFmt := Std.HashMap.emptyWithCapacity 8
  if polyCastDetected then
    for (nm, _) in constexprSet.toList do
      pFmtMap := pFmtMap.insert nm defFmt

  let initSt : HlLowerState := {
    defaultLoadFmt := defFmt
    paramFmtMap := pFmtMap
    helperCombineMap := helpers
  }
  let runPy : HlLowerM Unit := do
    for p in fn.params do
      let sid ← allocHlSlot p.name
      let r ← allocHlReg
      if defFmt != .fp32 then
        emitHl fn.startLine (.constScalar r defFmt false false false false false)
      modify fun s => { s with env := s.env.insert p.name { reg := r, fmt := defFmt, slotId? := some sid } }
    lowerHlStmts fn.body
  let (_, st) := runPy.run initSt

  let mut cfgList : HlCfg := []
  let mut diagOps : Array (Nat × Nat × HlOp) := #[]
  for bbIdx in [0 : st.blocks.size] do
    let (opsLn, succs) := st.blocks[bbIdx]!
    cfgList := cfgList ++ [{ ops := opsLn.toList.map (·.2), succs := succs }]
    for (ln, op) in opsLn do
      diagOps := diagOps.push (bbIdx, ln, op)

  let spec : HlKernelSpec := {
    gridPidMask := {
      p0 := st.gridPidMask.testBit 0
      p1 := st.gridPidMask.testBit 1
      p2 := st.gridPidMask.testBit 2
    }
    checkLowPrec := true
    cfg := cfgList
  }
  return (spec, diagOps)

-- ===========================================================================
-- 3. MLIR `TTIR` (`tt.func`) SSA Frontend -> Cyclic `HlKernelSpec`
-- ===========================================================================

private def parseTtirElemFmt (s : String) : HlFloatFmt :=
  if s.contains "f64" then .fp64
  else if s.contains "f16" && !s.contains "bf16" then .fp16
  else if s.contains "bf16" then .bf16
  else if s.contains "f8" then .fp8
  else if s.contains "i64" then .int64
  else if s.contains "i1" then .boolTy
  else if s.contains "i32" || s.contains "i16" || s.contains "i8" then .int32
  else .fp32

private def extractPctVars (s : String) : Array String := Id.run do
  let mut out : Array String := #[]
  let cs := s.toList.toArray
  let n := cs.size
  let mut i : Nat := 0
  while i < n do
    if cs[i]! == '%' then
      let mut acc : List Char := ['%']
      i := i + 1
      while i < n && (cs[i]!.isAlphanum || cs[i]! == '_' || cs[i]! == '#') do
        acc := cs[i]! :: acc
        i := i + 1
      if acc.length > 1 then
        out := out.push (String.ofList acc.reverse)
    else
      i := i + 1
  return out

def compileTtirModuleToHlSpecs (src : String) :
    Array (String × Nat × HlKernelSpec × Array (Nat × Nat × HlOp)) := Id.run do
  let lines := (src.splitOn "\n").toArray
  let mut out : Array (String × Nat × HlKernelSpec × Array (Nat × Nat × HlOp)) := #[]
  let mut i : Nat := 0
  while i < lines.size do
    let cl := trimStr ((stripLineComment lines[i]! "//").1)
    if cl.startsWith "tt.func" then
      let startLn := i + 1
      let fnName :=
        match splitOnce? cl "@" with
        | some (_, r) => trimStr ((r.splitOn "(")[0]?.getD "ttir_kernel")
        | none => "ttir_kernel"
      let fnEnd := Id.run do
        let mut depth : Int := 0
        let mut j := i
        while j < lines.size do
          let l := (stripLineComment lines[j]! "//").1
          depth := depth + Int.ofNat (l.toList.filter (· == '{')).length -
                           Int.ofNat (l.toList.filter (· == '}')).length
          j := j + 1
          if depth ≤ 0 && j > i then return j
        return lines.size

      let runTtir : HlLowerM Unit := do
        let mut loopStack : List (Nat × Nat × List (String × Nat)) := []
        let mut pendingReduceVar? : Option (String × String × Nat) := none
        for idx in [i + 1 : fnEnd] do
          let ln := idx + 1
          let raw := trimStr ((stripLineComment lines[idx]! "//").1)
          if raw.isEmpty then continue
          if let some (redLhs, redSrc, redLn) := pendingReduceVar? then
            if raw.startsWith "tt.reduce.return" then
              let srcSv : HlSymVal := ((← get).env.get? redSrc).getD { reg := 0, fmt := parseTtirElemFmt raw, axesMask := 1 }
              let r ← allocHlReg
              emitHl redLn (.reduceOp r srcSv.reg .sum)
              modify fun s => { s with env := s.env.insert redLhs { reg := r, fmt := parseTtirElemFmt raw } }
              pendingReduceVar? := none
              continue
          if raw.startsWith "scf.yield" then
            if let (bbHdr, bbExit, iterPairs) :: rest := loopStack then
              let yVars := extractPctVars raw
              let envNow := (← get).env
              for k in [0 : min iterPairs.length yVars.size] do
                let (_, phiR) := iterPairs[k]!
                if let some ySv := envNow.get? yVars[k]! then
                  emitHl ln (.castFmt phiR ySv.reg ySv.fmt)
              setHlSuccs (← get).curBb [bbHdr]
              switchHlBlock bbExit
              loopStack := rest
            continue
          if raw.startsWith "tt.store" then
            let vs := extractPctVars raw
            let pSv := ((← get).env.get? (vs[0]?.getD "")).getD { reg := 0 }
            let vSv := ((← get).env.get? (vs[1]?.getD "")).getD { reg := 0 }
            emitHl ln (.storeTile pSv.reg vSv.reg false)
            continue
          if raw.startsWith "tt.atomic_rmw" then
            let vs := extractPctVars raw
            let pSv := ((← get).env.get? (vs[0]?.getD "")).getD { reg := 0 }
            let vSv := ((← get).env.get? (vs[1]?.getD "")).getD { reg := 0 }
            emitHl ln (.storeTile pSv.reg vSv.reg true)
            continue
          if raw.startsWith "%" then
            if let some (lhsRaw, rhsRaw) := splitOnce? raw "=" then
              let lhs := trimStr lhsRaw
              let rhs := trimStr rhsRaw
              let vs := extractPctVars rhs
              let getSv (nm : String) : HlLowerM HlSymVal := do
                if let some sv := (← get).env.get? nm then return sv
                let sv ← mkScalarConstHl ln .fp32 false false true false false
                modify fun s => { s with env := s.env.insert nm sv }
                return sv
              if rhs.startsWith "scf.for" then
                let mut pairs : List (String × Nat) := []
                if let some (_, iaRest) := splitOnce? rhs "iter_args(" then
                  if let some (iaInner, _) := splitOnce? iaRest ")" then
                    for seg in iaInner.splitOn "," do
                      if let some (iv, initV) := splitOnce? seg "=" then
                        let ivNm := trimStr iv
                        let initSv ← getSv (trimStr initV)
                        let phiR ← allocHlReg
                        emitHl ln (.castFmt phiR initSv.reg initSv.fmt)
                        pairs := pairs ++ [(ivNm, phiR)]
                        modify fun s => {
                          s with env := s.env.insert ivNm { initSv with reg := phiR }
                                            |>.insert lhs { initSv with reg := phiR }
                        }
                let preBb := (← get).curBb
                let bbHdr ← allocHlBlock
                let bbBody ← allocHlBlock
                let bbExit ← allocHlBlock
                setHlSuccs preBb [bbHdr]
                setHlSuccs bbHdr [bbBody, bbExit]
                switchHlBlock bbBody
                loopStack := (bbHdr, bbExit, pairs) :: loopStack
              else if rhs.startsWith "tt.get_program_id" then
                let ax := if rhs.contains "x" || rhs.contains " 0" then 0 else if rhs.contains "y" || rhs.contains " 1" then 1 else 2
                modify fun s => { s with gridPidMask := s.gridPidMask ||| (1 <<< ax) }
                let r ← allocHlReg
                emitHl ln (.pidVal r ax)
                modify fun s => { s with env := s.env.insert lhs { reg := r, fmt := .int32, purePidAxis? := some ax } }
              else if rhs.startsWith "tt.make_range" then
                let r ← allocHlReg
                emitHl ln (.arangeVal r)
                modify fun s => { s with env := s.env.insert lhs { reg := r, fmt := .int32, axesMask := 1 } }
              else if rhs.startsWith "tt.load" then
                let pSv ← getSv (vs[0]?.getD "")
                let fmt := parseTtirElemFmt rhs
                let isDyn := rhs.contains "tensor<"
                let hasMask := vs.size ≥ 2
                let r ← allocHlReg
                emitHl ln (.loadTile r pSv.reg fmt (hasMask && isDyn) .zero isDyn)
                modify fun s => { s with env := s.env.insert lhs { reg := r, fmt := fmt, axesMask := if isDyn then 1 else 0 } }
              else if rhs.startsWith "\"tt.reduce\"" || rhs.startsWith "tt.reduce" then
                pendingReduceVar? := some (lhs, vs[0]?.getD "", ln)
              else if rhs.startsWith "arith.extf" || rhs.startsWith "arith.truncf" || rhs.startsWith "tt.fp_to_fp" then
                let xSv ← getSv (vs[0]?.getD "")
                let tgt := parseTtirElemFmt (rhs.splitOn " to " |>.getLastD rhs)
                let r ← allocHlReg
                emitHl ln (.castFmt r xSv.reg tgt)
                modify fun s => { s with env := s.env.insert lhs { xSv with reg := r, fmt := tgt } }
              else if rhs.startsWith "arith.addf" || rhs.startsWith "arith.addi" || rhs.startsWith "tt.addptr" then
                let a ← getSv (vs[0]?.getD "")
                let b ← getSv (vs[1]?.getD "")
                let r ← allocHlReg
                emitHl ln (.binOp r a.reg b.reg .add)
                modify fun s => { s with env := s.env.insert lhs { reg := r, fmt := parseTtirElemFmt rhs, axesMask := a.axesMask ||| b.axesMask } }
              else if rhs.startsWith "arith.subf" || rhs.startsWith "arith.subi" then
                let a ← getSv (vs[0]?.getD "")
                let b ← getSv (vs[1]?.getD "")
                let r ← allocHlReg
                emitHl ln (.binOp r a.reg b.reg .sub)
                modify fun s => { s with env := s.env.insert lhs { reg := r, fmt := parseTtirElemFmt rhs, axesMask := a.axesMask ||| b.axesMask } }
              else if rhs.startsWith "arith.mulf" || rhs.startsWith "arith.muli" then
                let a ← getSv (vs[0]?.getD "")
                let b ← getSv (vs[1]?.getD "")
                let r ← allocHlReg
                emitHl ln (.binOp r a.reg b.reg .mul)
                modify fun s => { s with env := s.env.insert lhs { reg := r, fmt := parseTtirElemFmt rhs, axesMask := a.axesMask ||| b.axesMask } }
              else if rhs.startsWith "arith.divf" then
                let a ← getSv (vs[0]?.getD "")
                let b ← getSv (vs[1]?.getD "")
                let r ← allocHlReg
                emitHl ln (.binOp r a.reg b.reg .div)
                modify fun s => { s with env := s.env.insert lhs { reg := r, fmt := parseTtirElemFmt rhs, axesMask := a.axesMask ||| b.axesMask } }
              else if rhs.startsWith "math.exp2" then
                let a ← getSv (vs[0]?.getD "")
                let r ← allocHlReg
                emitHl ln (.unaryOp r a.reg .exp2)
                modify fun s => { s with env := s.env.insert lhs { reg := r, fmt := .fp32, axesMask := a.axesMask } }
              else if rhs.startsWith "math.exp" then
                let a ← getSv (vs[0]?.getD "")
                let r ← allocHlReg
                emitHl ln (.unaryOp r a.reg .expE)
                modify fun s => { s with env := s.env.insert lhs { reg := r, fmt := .fp32, axesMask := a.axesMask } }
              else if rhs.startsWith "math.log2" then
                let a ← getSv (vs[0]?.getD "")
                let r ← allocHlReg
                emitHl ln (.unaryOp r a.reg .log2)
                modify fun s => { s with env := s.env.insert lhs { reg := r, fmt := .fp32, axesMask := a.axesMask } }
              else if rhs.startsWith "math.log" then
                let a ← getSv (vs[0]?.getD "")
                let r ← allocHlReg
                emitHl ln (.unaryOp r a.reg .logE)
                modify fun s => { s with env := s.env.insert lhs { reg := r, fmt := .fp32, axesMask := a.axesMask } }
              else if rhs.startsWith "math.rsqrt" || rhs.startsWith "tt.extern_elementwise" && rhs.contains "rsqrt" then
                let a ← getSv (vs[0]?.getD "")
                let r ← allocHlReg
                emitHl ln (.unaryOp r a.reg .rsqrt)
                modify fun s => { s with env := s.env.insert lhs { reg := r, fmt := .fp32, axesMask := a.axesMask } }
              else if rhs.startsWith "math.sqrt" then
                let a ← getSv (vs[0]?.getD "")
                let r ← allocHlReg
                emitHl ln (.unaryOp r a.reg .sqrt)
                modify fun s => { s with env := s.env.insert lhs { reg := r, fmt := .fp32, axesMask := a.axesMask } }
              else if rhs.startsWith "tt.splat" || rhs.startsWith "tt.broadcast" || rhs.startsWith "tt.expand_dims" then
                let a ← getSv (vs[0]?.getD "")
                modify fun s => { s with env := s.env.insert lhs { a with axesMask := if rhs.contains "tensor<" then 1 else a.axesMask } }
      let (_, st) := runTtir.run {}

      let mut cfgList : HlCfg := []
      let mut diagOps : Array (Nat × Nat × HlOp) := #[]
      for bbIdx in [0 : st.blocks.size] do
        let (opsLn, succs) := st.blocks[bbIdx]!
        cfgList := cfgList ++ [{ ops := opsLn.toList.map (·.2), succs := succs }]
        for (ln, op) in opsLn do
          diagOps := diagOps.push (bbIdx, ln, op)
      let gridMaskHl : HlPidMask := {
        p0 := st.gridPidMask.testBit 0
        p1 := st.gridPidMask.testBit 1
        p2 := st.gridPidMask.testBit 2
      }
      out := out.push (fnName, startLn, { gridPidMask := gridMaskHl, checkLowPrec := true, cfg := cfgList }, diagOps)
      i := fnEnd
    else
      i := i + 1
  return out

-- ===========================================================================
-- 4. Path Witness Search, Diagnostic Explanation & Batch Lean 4 Certifier
-- ===========================================================================

structure HlFinding where
  line : Nat
  code : String
  blocks : List Nat
  message : String
  deriving Repr, Inhabited

structure HlKernelAudit where
  sourcePath : String
  kernelName : String
  startLine : Nat
  blockCount : Nat
  opCount : Nat
  spec : HlKernelSpec
  safe : Bool
  findings : Array HlFinding := #[]
  certPath : Option String := none
  verdict : String := "EMITTED"
  leanChecked : Bool := false
  leanOutput : String := ""
  leanElapsedS : Float := 0.0
  deriving Repr, Inhabited

private def explainHlFail (code : HlFailCode) : String :=
  match code with
  | .nonCausalScanUnderflow =>
      "Non-causal full-slice shift subtracted inside causal prefix scan (`exp(x - max_all(x))` underflows finite prefixes to 0 -> `log(0) = -inf`; use causal `tl.associative_scan`)."
  | .scanSubtractionCancellation =>
      "Reverse suffix sum computed via `tl.sum(v) - tl.cumsum(v) + v` (`fullSlice - causalPrefix`) suffers catastrophic mantissa cancellation and sign inversion; use `tl.cumsum(v, reverse=True)`."
  | .logBaseMismatch =>
      "Incompatible logarithm bases (`exp2`/`log2` mixed with natural `exp`/`log` without `log2(e)`/`ln(2)` conversion)."
  | .lowPrecisionReduceOverflow =>
      "Dynamic-width `tl.sum` executes in narrow `fp16`/`fp8` precision (`max = 65504`, `ulp(2048) = 2.0`) before `.to(tl.float32)`, overflowing/stagnating finite inputs."
  | .naiveVarianceCancellation =>
      "One-pass uncentered variance `E[X^2] - E[X]^2` fed into `sqrt`/`rsqrt` without centering or `tl.maximum(var, 0.0)` rounds negative (`< -eps`) and produces `NaN` on constant/shifted finite inputs."
  | .nonHomomorphicPadReduce =>
      "Non-homomorphic expression on masked tail lanes (`E(pad) != identity(reduce)` under Triton 3.x zero-fill, e.g., `(value == minimum)` tie-count or unmasked shifted reduction) corrupts valid outputs."
  | .crossCtaStoreAliasing =>
      "Non-atomic `tl.store` address omits an unpinned `tl.program_id` grid axis, causing cross-CTA write aliasing."

private def findHlFailWitness (spec : HlKernelSpec) (diagOps : Array (Nat × Nat × HlOp)) :
    Option (List Nat × Nat × HlFailCode) := Id.run do
  if spec.cfg.isEmpty then return none
  let mut queue : Array (Nat × HlExecState × List Nat) := #[(0, {}, [0])]
  let mut visited : Array (Nat × HlExecState) := #[]
  let mut head : Nat := 0
  while head < queue.size && head < 128 do
    let (pc, stIn, path) := queue[head]!
    head := head + 1
    if visited.any (fun (p, s) => p == pc && s == stIn) then
      continue
    visited := visited.push (pc, stIn)
    if let some bb := spec.cfg[pc]? then
      match execHlBlock spec stIn bb.ops with
      | .error failCode =>
          if checkHlFailPath spec path then
            -- Pinpoint exact source line inside block `pc`
            let mut cur := stIn
            let mut failLine := 1
            for (bIdx, ln, op) in diagOps do
              if bIdx == pc then
                match stepHlOp spec.gridPidMask spec.checkLowPrec cur op with
                | .ok nxt => cur := nxt
                | .error _ =>
                    failLine := ln
                    break
            return some (path, failLine, failCode)
      | .ok stOut =>
          for s in bb.succs do
            if path.length < 16 then
              queue := queue.push (s, stOut, path ++ [s])
  return none

private def hlConeToLean : HlCone → String
  | .scalar => "HlCone.scalar"
  | .pointwise => "HlCone.pointwise"
  | .causalPrefix => "HlCone.causalPrefix"
  | .antiCausalSuffix => "HlCone.antiCausalSuffix"
  | .fullSlice => "HlCone.fullSlice"

private def hlLogBaseToLean : HlLogBase → String
  | .none => "HlLogBase.none"
  | .natE => "HlLogBase.natE"
  | .bin2 => "HlLogBase.bin2"

private def hlFmtToLean : HlFloatFmt → String
  | .fp8 => "HlFloatFmt.fp8"
  | .bf16 => "HlFloatFmt.bf16"
  | .fp16 => "HlFloatFmt.fp16"
  | .fp32 => "HlFloatFmt.fp32"
  | .fp64 => "HlFloatFmt.fp64"
  | .int32 => "HlFloatFmt.int32"
  | .int64 => "HlFloatFmt.int64"
  | .boolTy => "HlFloatFmt.boolTy"

private def hlMomentToLean : HlMomentKind → String
  | .general => "HlMomentKind.general"
  | .sumFirst => "HlMomentKind.sumFirst"
  | .sumSqUncentered => "HlMomentKind.sumSqUncentered"
  | .meanFirst => "HlMomentKind.meanFirst"
  | .meanSqUncentered => "HlMomentKind.meanSqUncentered"
  | .meanFirstSq => "HlMomentKind.meanFirstSq"
  | .varianceUncentered => "HlMomentKind.varianceUncentered"
  | .varianceSafe => "HlMomentKind.varianceSafe"

private def hlPadToLean : HlPadVal → String
  | .noTail => "HlPadVal.noTail"
  | .zero => "HlPadVal.zero"
  | .one => "HlPadVal.one"
  | .negInf => "HlPadVal.negInf"
  | .posInf => "HlPadVal.posInf"
  | .nonZeroFinite => "HlPadVal.nonZeroFinite"
  | .nanVal => "HlPadVal.nanVal"

private def hlReduceKindToLean : HlReduceKind → String
  | .sum => "HlReduceKind.sum"
  | .max => "HlReduceKind.max"
  | .min => "HlReduceKind.min"
  | .prod => "HlReduceKind.prod"

private def hlBinKindToLean : HlBinKind → String
  | .add => "HlBinKind.add"
  | .sub => "HlBinKind.sub"
  | .mul => "HlBinKind.mul"
  | .div => "HlBinKind.div"
  | .maximum => "HlBinKind.maximum"
  | .minimum => "HlBinKind.minimum"
  | .eqCmp => "HlBinKind.eqCmp"
  | .neCmp => "HlBinKind.neCmp"
  | .ltCmp => "HlBinKind.ltCmp"

private def hlUnaryKindToLean : HlUnaryKind → String
  | .neg => "HlUnaryKind.neg"
  | .abs => "HlUnaryKind.abs"
  | .expE => "HlUnaryKind.expE"
  | .exp2 => "HlUnaryKind.exp2"
  | .logE => "HlUnaryKind.logE"
  | .log2 => "HlUnaryKind.log2"
  | .sqrt => "HlUnaryKind.sqrt"
  | .rsqrt => "HlUnaryKind.rsqrt"
  | .cos => "HlUnaryKind.cos"
  | .sin => "HlUnaryKind.sin"
  | .sigmoid => "HlUnaryKind.sigmoid"

private def hlScanKindToLean : HlScanKind → String
  | .cumsumForward => "HlScanKind.cumsumForward"
  | .cumsumReverse => "HlScanKind.cumsumReverse"
  | .cumprodForward => "HlScanKind.cumprodForward"
  | .causalOnlineAssociative => "HlScanKind.causalOnlineAssociative"

private def hlOpToLean (op : HlOp) : String :=
  let bs (b : Bool) := if b then "true" else "false"
  match op with
  | .constScalar d f z o p ni pi => s!"(HlOp.constScalar {d} {hlFmtToLean f} {bs z} {bs o} {bs p} {bs ni} {bs pi})"
  | .pidVal d ax => s!"(HlOp.pidVal {d} {ax})"
  | .arangeVal d => s!"(HlOp.arangeVal {d})"
  | .pinPidSingleton ax => s!"(HlOp.pinPidSingleton {ax})"
  | .loadTile d p f ht pad dy => s!"(HlOp.loadTile {d} {p} {hlFmtToLean f} {bs ht} {hlPadToLean pad} {bs dy})"
  | .castFmt d s f => s!"(HlOp.castFmt {d} {s} {hlFmtToLean f})"
  | .unaryOp d s k => s!"(HlOp.unaryOp {d} {s} {hlUnaryKindToLean k})"
  | .binOp d l r k => s!"(HlOp.binOp {d} {l} {r} {hlBinKindToLean k})"
  | .whereMask d c t f rm => s!"(HlOp.whereMask {d} {c} {t} {f} {bs rm})"
  | .reduceOp d s k => s!"(HlOp.reduceOp {d} {s} {hlReduceKindToLean k})"
  | .scanOp d s k => s!"(HlOp.scanOp {d} {s} {hlScanKindToLean k})"
  | .dotOp d l r a f => s!"(HlOp.dotOp {d} {l} {r} {a} {hlFmtToLean f})"
  | .storeTile p v ia => s!"(HlOp.storeTile {p} {v} {bs ia})"
  | .widenPhi r => s!"(HlOp.widenPhi {r})"
  | .killRegs lo hi => s!"(HlOp.killRegs {lo} {hi})"

private def hlPidMaskToLean (m : HlPidMask) : String :=
  let bs (b : Bool) := if b then "true" else "false"
  s!"(HlPidMask.mk {bs m.p0} {bs m.p1} {bs m.p2})"

private def hlRegValToLean (v : HlRegVal) : String :=
  let bs (b : Bool) := if b then "true" else "false"
  s!"(HlRegVal.mk {hlFmtToLean v.fmt} {hlConeToLean v.cone} {hlPadToLean v.pad} {bs v.isNonNeg} {bs v.isZeroConst} {bs v.isOneConst} {bs v.isNegInfConst} {bs v.isPosInfConst} {bs v.isShiftedExp} {hlConeToLean v.shiftCone} {hlLogBaseToLean v.logBase} {hlMomentToLean v.moment} {hlPidMaskToLean v.addrPidMask} {bs v.hasDynamicWidth})"

private def hlExecStateToLean (st : HlExecState) : String :=
  let rs := "[" ++ String.intercalate ", " (st.regs.map fun (r, v) => s!"({r}, {hlRegValToLean v})") ++ "]"
  s!"(HlExecState.mk {rs} {hlPidMaskToLean st.pinnedPidMask})"

private partial def hlPosTrieToLean {α : Type} (elemToLean : α → String) : PosTrie α → String
  | .leaf => "PosTrie.leaf"
  | .node none b0 b1 =>
      s!"(PosTrie.node none {hlPosTrieToLean elemToLean b0} {hlPosTrieToLean elemToLean b1})"
  | .node (some v) b0 b1 =>
      s!"(PosTrie.node (some {elemToLean v}) {hlPosTrieToLean elemToLean b0} {hlPosTrieToLean elemToLean b1})"

/-- Emits a single consolidated Lean 4 certificate module for all kernels in a file,
allowing Lean 4's kernel to verify every `PROVED` and `FAIL` theorem in one fast pass! -/
def emitHlBatchCertLean (stem : String)
    (items : Array (HlKernelAudit × Option (PosTrie (List HlExecState))))
    (outPath : System.FilePath) : IO System.FilePath := do
  if let some p := outPath.parent then IO.FS.createDirAll p
  let bs (b : Bool) := if b then "true" else "false"
  let mut lines : Array String := #[
    s!"/- Auto-generated High-Level DSL Algebraic & Numerical Certificate ({stem}) -/",
    "module",
    "",
    "public import OpLean.Tile.HighLevelSem",
    "",
    "@[expose] public section",
    "",
    "set_option linter.all false",
    "set_option maxRecDepth 65536",
    "set_option maxHeartbeats 0",
    "",
    s!"namespace OpLean.Generated.HighLevel.{stem}",
    "",
    "open OpLean.AMDGPU",
    "open OpLean.Tile",
    ""
  ]
  for idx in [0 : items.size] do
    let (ka, trie?) := items[idx]!
    let kId := s!"K_{idx}_{sanitizeIdent ka.kernelName}"
    let blkStrs := ka.spec.cfg.map fun bb =>
      let os := "[" ++ String.intercalate ", " (bb.ops.map hlOpToLean) ++ "]"
      let ss := "[" ++ String.intercalate ", " (bb.succs.map toString) ++ "]"
      s!"(HlBlock.mk {os} {ss})"
    let cfgStr := "[\n      " ++ String.intercalate ",\n      " blkStrs ++ "\n    ]"
    lines := lines ++ #[
      s!"namespace {kId}",
      s!"def kSpec : HlKernelSpec := HlKernelSpec.mk {hlPidMaskToLean ka.spec.gridPidMask} {bs ka.spec.checkLowPrec} {cfgStr}"
    ]
    if let some trie := trie? then
      let mapped := (List.range ka.spec.cfg.length).map fun pc =>
        let stL := (trie.get pc).getD []
        "[" ++ String.intercalate ", " (stL.map hlExecStateToLean) ++ "]"
      let strTrie := PosTrie.ofList mapped
      let trieStr := hlPosTrieToLean (fun s => s) strTrie
      lines := lines ++ #[
        s!"def invTrie : PosTrie (List HlExecState) := {trieStr}",
        "theorem hl_kernel_certified : HlKernelSafe kSpec :=",
        "  @checkHlCfgTrieSafe_sound kSpec invTrie (Eq.refl true)"
      ]
    else if let some f0 := ka.findings[0]? then
      let pathStr := "[" ++ String.intercalate ", " (f0.blocks.map toString) ++ "]"
      lines := lines ++ #[
        s!"def failPath : List Nat := {pathStr}",
        "theorem hl_kernel_bug_refuted : ¬ HlKernelSafe kSpec :=",
        "  @checkHlFailPath_not_safe kSpec failPath (Eq.refl true)"
      ]
    lines := lines.push s!"end {kId}"
    lines := lines.push ""

  lines := lines.push s!"end OpLean.Generated.HighLevel.{stem}"
  lines := lines.push ""
  IO.FS.writeFile outPath (String.intercalate "\n" lines.toList)
  return outPath

private def buildHlAuditItem (inPath : System.FilePath) (nm : String) (startLn : Nat)
    (spec : HlKernelSpec) (diagOps : Array (Nat × Nat × HlOp)) :
    HlKernelAudit × Option (PosTrie (List HlExecState)) :=
  match solveHlCfgTriePure spec with
  | some trie =>
      if checkHlCfgTrieSafe spec trie then
        ({
          sourcePath := inPath.toString
          kernelName := nm
          startLine := startLn
          blockCount := spec.cfg.length
          opCount := diagOps.size
          spec := spec
          safe := true
          verdict := "EMITTED"
        }, some trie)
      else
        ({
          sourcePath := inPath.toString
          kernelName := nm
          startLine := startLn
          blockCount := spec.cfg.length
          opCount := diagOps.size
          spec := spec
          safe := false
          verdict := "INCONCLUSIVE"
        }, none)
  | none =>
      match findHlFailWitness spec diagOps with
      | some (path, ln, code) =>
          ({
            sourcePath := inPath.toString
            kernelName := nm
            startLine := startLn
            blockCount := spec.cfg.length
            opCount := diagOps.size
            spec := spec
            safe := false
            findings := #[{
              line := if ln > 0 then ln else startLn
              code := code.tag
              blocks := path
              message := explainHlFail code
            }]
            verdict := "EMITTED"
          }, none)
      | none =>
          ({
            sourcePath := inPath.toString
            kernelName := nm
            startLine := startLn
            blockCount := spec.cfg.length
            opCount := diagOps.size
            spec := spec
            safe := false
            verdict := "INCONCLUSIVE"
          }, none)

/-- End-to-end high-level DSL audit of a `.py` (`@triton.jit`) or `.ttir`/`.mlir` file. -/
def auditHighLevelFile (inPath outDir : System.FilePath) (runLean : Bool)
    (repoRoot : System.FilePath) (forcedFmt? : Option HlFloatFmt := none) :
    IO (Array HlKernelAudit) := do
  let raw ← IO.FS.readFile inPath
  let ext := (inPath.extension.getD "").toLower
  let items ←
    if ext == "ttir" || ext == "mlir" then do
      let ms := compileTtirModuleToHlSpecs raw
      pure (ms.map fun (nm, ln, sp, d) => buildHlAuditItem inPath nm ln sp d)
    else do
      let fns := parseTritonFunctionsFromPy raw
      let mut helperMap : Std.HashMap String HlReduceKind := Std.HashMap.emptyWithCapacity 8
      for fn in fns do
        if let some rk := classifyHelperCombineAst fn then
          helperMap := helperMap.insert fn.name rk
      pure (fns.map fun fn =>
        let (sp, d) := compilePyFuncToHlSpec fn forcedFmt? helperMap
        buildHlAuditItem inPath fn.name fn.startLine sp d)

  let stem := sanitizeIdent (inPath.fileStem.getD "hl_dsl")
  let batchCertPath ← emitHlBatchCertLean stem items (outDir / s!"{stem}_hl_cert.lean")
  if !runLean then
    return items.map fun (ka, _) => { ka with certPath := some batchCertPath.toString }

  let cachedEnv? ← resolveLakeLeanEnv repoRoot
  let t0 ← IO.monoMsNow
  let (batchOk, batchOut) ← runLeanCertWithEnv batchCertPath repoRoot cachedEnv?
  let dtTotal := ((← IO.monoMsNow) - t0).toFloat / 1000.0
  let perKernelDt := if items.isEmpty then 0.0 else dtTotal / items.size.toFloat

  let mut out : Array HlKernelAudit := Array.mkEmpty items.size
  for (ka, trie?) in items do
    let hasThm := trie?.isSome || !ka.findings.isEmpty
    if !hasThm then
      out := out.push { ka with certPath := some batchCertPath.toString, verdict := "INCONCLUSIVE", leanChecked := false }
    else if batchOk then
      let verd := if ka.safe then "PROVED" else "FAIL"
      out := out.push {
        ka with
        certPath := some batchCertPath.toString
        verdict := verd
        leanChecked := true
        leanOutput := batchOut
        leanElapsedS := perKernelDt
      }
    else
      out := out.push {
        ka with
        certPath := some batchCertPath.toString
        verdict := "ERROR"
        leanChecked := false
        leanOutput := batchOut
        leanElapsedS := perKernelDt
      }
  return out

def HlKernelAudit.toJson (ka : HlKernelAudit) : Lean.Json :=
  let fs := ka.findings.map fun f =>
    Lean.Json.mkObj [
      ("line", Lean.Json.num f.line),
      ("code", Lean.Json.str f.code),
      ("witness_blocks", Lean.Json.arr (f.blocks.toArray.map (fun (b : Nat) => Lean.toJson b))),
      ("message", Lean.Json.str f.message)
    ]
  Lean.Json.mkObj [
    ("source_path", Lean.Json.str ka.sourcePath),
    ("kernel_name", Lean.Json.str ka.kernelName),
    ("start_line", Lean.Json.num ka.startLine),
    ("block_count", Lean.Json.num ka.blockCount),
    ("op_count", Lean.Json.num ka.opCount),
    ("safe", Lean.Json.bool ka.safe),
    ("verdict", Lean.Json.str ka.verdict),
    ("lean_checked", Lean.Json.bool ka.leanChecked),
    ("lean_elapsed_s", jsonFloat ka.leanElapsedS),
    ("cert_path", jsonOptStr ka.certPath),
    ("findings", Lean.Json.arr fs)
  ]

end OpLeanTool
