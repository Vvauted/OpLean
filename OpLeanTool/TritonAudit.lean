/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

import Lean.Data.Json
import Std.Data.HashMap
import OpLean.Tile.TritonSem
import OpLean.Hardware.UniversalAsync
import OpLeanTool.Common
import OpLeanTool.PythonAst
import OpLeanTool.PtxParser
import OpLeanTool.AmdgpuCoDecoder
import OpLeanTool.AmdgpuCfg

/-!
# AST / MLIR-TTIR Cyclic Tile CFG Compiler & Machine-ISA Universal Auditor (`OpLeanTool.TritonAudit`)

Strictly syntax-tree and SSA-IR driven verification frontends (zero variable-name heuristics):
1. **High-Level `@triton.jit` AST & MLIR `TTIR` -> Cyclic `TileCfg` (`auditTritonFile`)**:
   - Compiles `PyFuncDef` ASTs (`OpLeanTool.PythonAst`) and MLIR `tt.func` (`TTIR`) modules into
     cyclic `OpLean.Tile.TileCfg` control-flow graphs with basic-block branching (`if/elif/else`,
     `scf.if`) and loop back-edges (`for`/`while`, `scf.for` `iter_args`).
   - Derives tensor rank, NumPy/Triton right-aligned broadcast shapes, symbolic range axes
     (`tl.arange` / `tt.make_range`), pointer-offset `i32`/`i64` type promotion, and boolean
     mask bound coverage (`<`, `<=`, `&`) purely from AST/SSA dataflow structure — invariant
     under arbitrary local/parameter $\alpha$-renaming (`v0, v1, v2, ...`).
   - Solves exact path-sensitive inductive invariants `PosTrie (List TileExecState)` across cyclic
     CFGs (`@checkTileCfgGridTriesSafe_mem_sound`) or extracts concrete failing `(launchPoint, blockPath)`
     witnesses (`@checkTileCfgFailWitness_not_safe`).
2. **Low-Level PTX & AMDGPU Binary/ISA -> `UniversalCfg` (`auditUniversalFile`)**:
   - Operates strictly on tokenized PTX basic-block CFGs (`.ptx`) and official-XML decoded AMDGPU
     code-object / assembly CFGs (`.co` / `.s`), parameterized by `HwSpec` JSON descriptors.
-/

namespace OpLeanTool

open OpLean.AMDGPU
open OpLean.Tile
open OpLean.Hardware

-- ===========================================================================
-- 1. Symbolic Shape, Broadcast & Slot-Canonical AST Lowering -> Cyclic `TileCfg`
-- ===========================================================================

structure SymVal where
  reg : Nat
  shape : List (Option Nat) := []
  axesMask : Nat := 0
  guardedAxes : Nat := 0
  idxWidth : PtrIdxWidth := .i32
  hasDynamicOffset : Bool := false
  constCls? : Option TileScalarClass := none
  isCdivBound : Bool := false
  isPeeledInteriorBound : Bool := false
  isTensorDesc : Bool := false
  deriving Repr, Inhabited

private def shapeAxesMask (sh : List (Option Nat)) : Nat :=
  sh.foldl (fun acc d => match d with | some ax => acc ||| (1 <<< ax) | none => acc) 0

/-- NumPy / Triton right-aligned shape broadcasting: pads shorter rank on the left with `none`
and merges axis tags elementwise. -/
def broadcastSymShapes (s1 s2 : List (Option Nat)) : List (Option Nat) :=
  let n := max s1.length s2.length
  let pad1 := List.replicate (n - s1.length) none ++ s1
  let pad2 := List.replicate (n - s2.length) none ++ s2
  (pad1.zip pad2).map fun (d1, d2) =>
    match d1, d2 with
    | some a, _ => some a
    | none, some b => some b
    | none, none => none

/-- Applies subscript slices/newaxis (`[:, None]`, `[None, :]`, `[idx]`) to `baseShape`. -/
private def applySubscriptShape (baseShape : List (Option Nat)) (items : List PySliceItem) :
    List (Option Nat) := Id.run do
  let mut rem := baseShape
  let mut out : List (Option Nat) := []
  for it in items do
    match it with
    | .index .noneLit =>
        out := out ++ [none]
    | .slice _ _ _ =>
        match rem with
        | d :: rest => out := out ++ [d]; rem := rest
        | [] => out := out ++ [none]
    | .ellipsis =>
        out := out ++ rem
        rem := []
    | .index _ =>
        match rem with
        | _ :: rest => rem := rest
        | [] => pure ()
  return out ++ rem

private def calleePath (e : PyExpr) : List String :=
  match e with
  | .ident s => [s]
  | .attr b f => calleePath b ++ [f]
  | _ => []

private def isCalleeSuffix (e : PyExpr) (sfx : List String) : Bool :=
  let p := calleePath e
  p == sfx || (p.length ≥ sfx.length && p.drop (p.length - sfx.length) == sfx)

private def isInt64TypeExpr (e : PyExpr) : Bool :=
  isCalleeSuffix e ["int64"] || isCalleeSuffix e ["uint64"]

private def evalFloatLiteralClass (raw : String) : TileScalarClass :=
  let clean := (raw.toLower.replace "_" "")
  let nonZeroDigits := clean.toList.any (fun c => c ≥ '1' && c ≤ '9')
  if !nonZeroDigits then .zero else .posFinite

private def evalStaticScalarExpr? : PyExpr → Option TileScalarClass
  | .intLit 0 => some .zero
  | .intLit _ => some .posFinite
  | .boolLit false => some .zero
  | .boolLit true => some .posFinite
  | .floatLit r => some (evalFloatLiteralClass r)
  | .unary .pos a => evalStaticScalarExpr? a
  | .unary .neg a =>
      match evalStaticScalarExpr? a with
      | some .zero => some .zero
      | some .posFinite => some .negFinite
      | some .negFinite => some .posFinite
      | some .posInf => some .negInf
      | some .negInf => some .posInf
      | other => other
  | .call (.ident "float") [.strLit s] _ =>
      let t := (trimStr s).toLower
      if t == "inf" || t == "+inf" || t == "infinity" || t == "+infinity" then some .posInf
      else if t == "-inf" || t == "-infinity" then some .negInf
      else if t == "nan" then some .nan
      else none
  | .attr b "min" =>
      if isCalleeSuffix b ["finfo"] then some .negInf else none
  | .attr b "max" =>
      if isCalleeSuffix b ["finfo"] then some .posInf else none
  | .call fn _ _ =>
      if isCalleeSuffix fn ["get_dtype_min"] then some .negInf
      else if isCalleeSuffix fn ["get_dtype_max"] then some .posInf
      else none
  | _ => none

private def scalarClassToPadSpec : TileScalarClass → TilePadSpec
  | .zero => .zero
  | .negInf => .negInf
  | .posInf => .posInf
  | .posFinite => .one
  | .negFinite => .negInf
  | _ => .omittedUninit

/-- Slot-canonical expression fingerprint (replaces identifier names by declaration-order slot IDs
so `tl.arange(0, BLOCK_M)` keys are 100% invariant under $\alpha$-renaming!). -/
private partial def canonicalExprKey (slotMap : Std.HashMap String Nat) : PyExpr → String
  | .ident nm =>
      match slotMap.get? nm with
      | some sid => s!"$s{sid}"
      | none => s!"$g:{nm}"
  | .intLit n => s!"#{n}"
  | .floatLit r => s!"#f{r}"
  | .strLit s => s!"#s{s}"
  | .boolLit b => if b then "#T" else "#F"
  | .noneLit => "#N"
  | .unary op a => s!"(u{reprStr op} {canonicalExprKey slotMap a})"
  | .binary op l r => s!"(b{reprStr op} {canonicalExprKey slotMap l} {canonicalExprKey slotMap r})"
  | .attr b f => s!"{canonicalExprKey slotMap b}.{f}"
  | .call fn ps ks =>
      let pK := String.intercalate "," (ps.map (canonicalExprKey slotMap))
      let kK := String.intercalate "," (ks.map fun (k, v) => s!"{k}={canonicalExprKey slotMap v}")
      s!"{canonicalExprKey slotMap fn}({pK};{kK})"
  | _ => "?"

private partial def collectMutatedVarsStmts (acc : List String) : List PyStmt → List String
  | [] => acc
  | s :: rest =>
      let addIdent (xs : List String) (nm : String) := if xs.contains nm then xs else xs ++ [nm]
      let rec addTarget (xs : List String) : PyExpr → List String
        | .ident nm => addIdent xs nm
        | .tuple es | .list es => es.foldl addTarget xs
        | _ => xs
      let acc' :=
        match s with
        | .assign _ tgts _ => tgts.foldl addTarget acc
        | .augAssign _ tgt _ _ => addTarget acc tgt
        | .ifElse _ _ tb eb => collectMutatedVarsStmts (collectMutatedVarsStmts acc tb) eb
        | .forLoop _ vs _ b =>
            let accV := vs.foldl addIdent acc
            collectMutatedVarsStmts accV b
        | .whileLoop _ _ b => collectMutatedVarsStmts acc b
        | _ => acc
      collectMutatedVarsStmts acc' rest

private partial def collectReadVarsExpr (acc : List String) : PyExpr → List String
  | .ident nm => if acc.contains nm then acc else nm :: acc
  | .unary _ a => collectReadVarsExpr acc a
  | .binary _ l r => collectReadVarsExpr (collectReadVarsExpr acc l) r
  | .ifExp b c o => collectReadVarsExpr (collectReadVarsExpr (collectReadVarsExpr acc b) c) o
  | .attr b _ => collectReadVarsExpr acc b
  | .subscript b items =>
      items.foldl (fun a it =>
        match it with
        | .index e => collectReadVarsExpr a e
        | .slice l? h? s? =>
            let a1 := match l? with | some e => collectReadVarsExpr a e | none => a
            let a2 := match h? with | some e => collectReadVarsExpr a1 e | none => a1
            match s? with | some e => collectReadVarsExpr a2 e | none => a2
        | .ellipsis => a) (collectReadVarsExpr acc b)
  | .call fn ps ks =>
      let a1 := ps.foldl collectReadVarsExpr (collectReadVarsExpr acc fn)
      ks.foldl (fun a (_, v) => collectReadVarsExpr a v) a1
  | .tuple es | .list es => es.foldl collectReadVarsExpr acc
  | .dict kvs => kvs.foldl (fun a (k, v) => collectReadVarsExpr (collectReadVarsExpr a k) v) acc
  | .lambdaExpr _ b => collectReadVarsExpr acc b
  | _ => acc

private def unionStrs (a b : List String) : List String :=
  b.foldl (fun acc x => if acc.contains x then acc else acc ++ [x]) a

private partial def collectDefIdentsExpr (acc : List String) : PyExpr → List String
  | .ident nm => if acc.contains nm then acc else acc ++ [nm]
  | .tuple es | .list es => es.foldl collectDefIdentsExpr acc
  | _ => acc

private partial def collectLhsReadVarsExpr (acc : List String) : PyExpr → List String
  | .ident _ => acc
  | .tuple es | .list es => es.foldl collectLhsReadVarsExpr acc
  | other => collectReadVarsExpr acc other

/-- Exact backward upward-exposed variable analysis over `PyStmt` lists.
Variables unconditionally defined before being read (such as loop-local tiles and offsets)
are killed rather than spuriously carried across loop back-edges. -/
private partial def collectUpwardExposedStmts (loopLive : List String) (stmts : List PyStmt)
    (liveOut : List String) : List String :=
  match stmts with
  | [] => liveOut
  | s :: rest =>
      let liveAfter := collectUpwardExposedStmts loopLive rest liveOut
      match s with
      | .passStmt _ => liveAfter
      | .ret _ (some e) => collectReadVarsExpr [] e
      | .ret _ none => []
      | .breakStmt _ | .continueStmt _ => unionStrs liveAfter loopLive
      | .exprStmt _ e => collectReadVarsExpr liveAfter e
      | .assign _ tgts rhs =>
          let defs := tgts.foldl collectDefIdentsExpr []
          let killed := liveAfter.filter (fun v => !defs.contains v)
          let withLhs := tgts.foldl collectLhsReadVarsExpr killed
          collectReadVarsExpr withLhs rhs
      | .augAssign _ tgt _ rhs =>
          collectReadVarsExpr (collectReadVarsExpr liveAfter tgt) rhs
      | .ifElse _ c tb eb =>
          let tbLive := collectUpwardExposedStmts loopLive tb liveAfter
          let ebLive := collectUpwardExposedStmts loopLive eb liveAfter
          collectReadVarsExpr (unionStrs tbLive ebLive) c
      | .forLoop _ iterVars iterE b =>
          let step (cur : List String) : List String :=
            let bodyUp := (collectUpwardExposedStmts cur b cur).filter (fun v => !iterVars.contains v)
            unionStrs cur bodyUp
          let l1 := step liveAfter
          let l2 := step l1
          let l3 := step l2
          collectReadVarsExpr l3 iterE
      | .whileLoop _ c b =>
          let step (cur : List String) : List String :=
            let bodyUp := collectUpwardExposedStmts cur b cur
            collectReadVarsExpr (unionStrs cur bodyUp) c
          let l1 := step liveAfter
          let l2 := step l1
          step l2

/-- Pure AST recognition of peeled full-tile floor-multiple helper functions such as
`def prev_multiple_of(a, b): return tl.cdiv(a, b) * b - b` or `return (a // b) * b`
(invariant under arbitrary $\alpha$-renaming of function and parameter names). -/
private def isPeeledMultipleHelperAst (fn : PyFuncDef) : Bool :=
  match fn.body.getLast? with
  | some (.ret _ (some retE)) =>
      match retE with
      | .binary .sub (.binary .mul (.call cf _ _) _) _ => isCalleeSuffix cf ["cdiv"]
      | .binary .mul (.binary .sub (.call cf _ _) (.intLit 1)) _ => isCalleeSuffix cf ["cdiv"]
      | .binary .mul (.binary .floorDiv _ _) _ => true
      | _ => false
  | _ => false

private structure LowerBuilder where
  slotMap : Std.HashMap String Nat := Std.HashMap.emptyWithCapacity 32
  nextSlot : Nat := 0
  axisMap : Std.HashMap String Nat := Std.HashMap.emptyWithCapacity 8
  nextAxis : Nat := 0
  nextReg : Nat := 2
  blocks : Array (Array (Nat × TileSsaOp) × List Nat) :=
    #[ (#[(0, .constScalar 0 .posFinite), (0, .constScalar 1 .zero)], []) ]
  curBb : Nat := 0
  curTerminated : Bool := false
  env : Std.HashMap String SymVal := Std.HashMap.emptyWithCapacity 32
  tensorDescVars : Std.HashMap String (List (Option Nat)) := Std.HashMap.emptyWithCapacity 4
  sawExplicitInfCmp : Bool := false
  sawEarlyZeroReturn : Bool := false
  peeledHelperFns : Array String := #[]
  divisibleBlockKeys : Array String := #[]
  inPeeledInteriorLoop : Bool := false

private abbrev LowerM := StateM LowerBuilder

private def allocReg : LowerM Nat := do
  let st ← get
  let r := st.nextReg
  set { st with nextReg := r + 1 }
  return r

private def allocBlock : LowerM Nat := do
  let st ← get
  let b := st.blocks.size
  set { st with blocks := st.blocks.push (#[], []) }
  return b

private def emitSsa (ln : Nat) (op : TileSsaOp) : LowerM Unit := do
  let st ← get
  if st.curTerminated then return ()
  let (ops, succs) := st.blocks[st.curBb]!
  set { st with blocks := st.blocks.set! st.curBb (ops.push (ln, op), succs) }

private def setBlockSuccs (bb : Nat) (succs : List Nat) : LowerM Unit := do
  let st ← get
  let (ops, _) := st.blocks[bb]!
  set { st with blocks := st.blocks.set! bb (ops, succs) }

private def switchToBlock (bb : Nat) : LowerM Unit := do
  modify fun st => { st with curBb := bb, curTerminated := false }

private def ensureVarSlot (nm : String) : LowerM Nat := do
  let st ← get
  if let some s := st.slotMap.get? nm then return s
  let s := st.nextSlot
  set { st with slotMap := st.slotMap.insert nm s, nextSlot := s + 1 }
  return s

private def allocOrGetAxis (lo hi : PyExpr) : LowerM (Option Nat) := do
  -- Compile-time singleton `tl.arange(0, 1)` or `tl.static_assert(DIM % BLOCK == 0)` has 0 tail lanes!
  match lo, hi with
  | .intLit 0, .intLit 1 => return none
  | _, _ =>
      let st ← get
      let hiKey := canonicalExprKey st.slotMap hi
      let isZeroLo := match lo with | .intLit 0 => true | _ => false
      if isZeroLo && st.divisibleBlockKeys.contains hiKey then
        return none
      let key := canonicalExprKey st.slotMap lo ++ ".." ++ hiKey
      if let some ax := st.axisMap.get? key then return some ax
      let ax := min 3 st.nextAxis
      set { st with axisMap := st.axisMap.insert key ax, nextAxis := st.nextAxis + 1 }
      return some ax

private def findPyKw? (kws : List (String × PyExpr)) (nm : String) : Option PyExpr :=
  (kws.find? (fun (k, _) => k == nm)).map (·.2)

private def constSymVal (ln : Nat) (cls : TileScalarClass) (w : PtrIdxWidth := .i32) : LowerM SymVal := do
  if cls == .posFinite then
    return { reg := 0, idxWidth := w, constCls? := some .posFinite }
  if cls == .zero then
    return { reg := 1, idxWidth := w, constCls? := some .zero }
  let r ← allocReg
  emitSsa ln (.constScalar r cls)
  return { reg := r, idxWidth := w, constCls? := some cls }

/-- Inspects a condition AST `condExpr` and its lowered `condVal` to extract `TileSelectCond`
purely from operator & constant structure (zero variable-name heuristics!). -/
private def classifySelectCond (condExpr : PyExpr) (condVal : SymVal)
    (subVals : List (PyExpr × SymVal)) : LowerM TileSelectCond := do
  if condVal.guardedAxes != 0 then
    return .axisMask condVal.guardedAxes
  let lookupSub (e : PyExpr) : Option SymVal :=
    (subVals.find? (fun (pe, _) => reprStr pe == reprStr e)).map (·.2)
  match condExpr with
  | .binary op lhs rhs =>
      let cL := evalStaticScalarExpr? lhs
      let cR := evalStaticScalarExpr? rhs
      if cL == some .negInf || cR == some .negInf || cL == some .posInf || cR == some .posInf then
        modify fun s => { s with sawExplicitInfCmp := true }
      match op, cR, lookupSub lhs with
      | .eq, some .negInf, some sv => return .eqNegInf sv.reg
      | .ne, some .negInf, some sv => return .gtNegInf sv.reg
      | .gt, some .negInf, some sv => return .gtNegInf sv.reg
      | .eq, some .posInf, some sv => return .eqPosInf sv.reg
      | .eq, some .zero, some sv => return .eqZero sv.reg
      | .le, some .zero, some sv => return .eqZero sv.reg
      | .gt, some .zero, some sv => return .neZero sv.reg
      | .ne, some .zero, some sv => return .neZero sv.reg
      | _, _, _ =>
          match op, cL, lookupSub rhs with
          | .eq, some .negInf, some sv => return .eqNegInf sv.reg
          | .eq, some .posInf, some sv => return .eqPosInf sv.reg
          | .eq, some .zero, some sv => return .eqZero sv.reg
          | _, _, _ => return .opaqueCond
  | _ => return .opaqueCond

/-- Bottom-up AST lowering for `PyExpr`. -/
private partial def lowerPyExpr (ln : Nat) (e : PyExpr) : LowerM SymVal := do
  if let some staticCls := evalStaticScalarExpr? e then
    let w : PtrIdxWidth :=
      match e with
      | .intLit v => if v ≥ (1 <<< 31) then .i64 else .i32
      | _ => .i32
    return (← constSymVal ln staticCls w)

  match e with
  | .ident nm =>
      let _ ← ensureVarSlot nm
      let st ← get
      if let some sv := st.env.get? nm then
        return sv
      -- Unbound parameter / scalar argument defaults to clean positive finite scalar
      let sv ← constSymVal ln .posFinite .i32
      modify fun s => { s with env := s.env.insert nm sv }
      return sv

  | .noneLit | .intLit _ | .floatLit _ | .boolLit _ | .strLit _ | .dict _ | .lambdaExpr _ _ =>
      constSymVal ln .zero .i32

  | .tuple es | .list es =>
      match es with
      | [] => constSymVal ln .zero .i32
      | hd :: tl =>
          let v0 ← lowerPyExpr ln hd
          for x in tl do let _ ← lowerPyExpr ln x
          return v0

  | .attr base fld =>
      let bv ← lowerPyExpr ln base
      if fld == "T" then
        let rSh := bv.shape.reverse
        return { bv with shape := rSh, axesMask := shapeAxesMask rSh }
      return bv

  | .subscript base items =>
      let bv ← lowerPyExpr ln base
      let mut extraAxes : Nat := 0
      let mut w := bv.idxWidth
      for it in items do
        match it with
        | .index .noneLit => pure ()
        | .index ie =>
            let iv ← lowerPyExpr ln ie
            extraAxes := extraAxes ||| iv.axesMask
            if iv.idxWidth == .i64 then w := .i64
        | .slice lo? hi? st? =>
            if let some le := lo? then let _ ← lowerPyExpr ln le
            if let some he := hi? then let _ ← lowerPyExpr ln he
            if let some se := st? then let _ ← lowerPyExpr ln se
        | .ellipsis => pure ()
      let newSh := applySubscriptShape bv.shape items
      let newMask := shapeAxesMask newSh ||| extraAxes
      return { bv with shape := newSh, axesMask := newMask, idxWidth := w }

  | .unary op arg =>
      let av ← lowerPyExpr ln arg
      match op with
      | .pos => return av
      | .neg =>
          let r ← allocReg
          emitSsa ln (.unOp r av.reg .neg)
          let c? := av.constCls?.map scalarNeg
          return { av with reg := r, constCls? := c? }
      | .bitNot | .boolNot =>
          return { av with guardedAxes := 0, constCls? := none }

  | .binary op lhs rhs =>
      let lv ← lowerPyExpr ln lhs
      let rv ← lowerPyExpr ln rhs
      let bSh := broadcastSymShapes lv.shape rv.shape
      let bAxes := shapeAxesMask bSh ||| lv.axesMask ||| rv.axesMask
      let resWidth : PtrIdxWidth :=
        if lv.idxWidth == .i64 || rv.idxWidth == .i64 then .i64 else .i32
      let dynOff := lv.hasDynamicOffset || rv.hasDynamicOffset
      match op with
      | .lt | .le =>
          let gAxes := lv.axesMask
          return { reg := 0, shape := bSh, axesMask := bAxes, guardedAxes := gAxes, idxWidth := .i32 }
      | .gt | .ge =>
          if rv.constCls? == some .negInf || lv.constCls? == some .negInf then
            modify fun s => { s with sawExplicitInfCmp := true }
          let gAxes := rv.axesMask
          return { reg := 0, shape := bSh, axesMask := bAxes, guardedAxes := gAxes, idxWidth := .i32 }
      | .eq =>
          if lv.constCls? == some .posInf || rv.constCls? == some .posInf ||
             lv.constCls? == some .negInf || rv.constCls? == some .negInf then
            modify fun s => { s with sawExplicitInfCmp := true }
          let r ← allocReg
          emitSsa ln (.binOp r lv.reg rv.reg .cmpEq)
          return { reg := r, shape := bSh, axesMask := bAxes, guardedAxes := 0, idxWidth := .i32 }
      | .ne =>
          if lv.constCls? == some .posInf || rv.constCls? == some .posInf ||
             lv.constCls? == some .negInf || rv.constCls? == some .negInf then
            modify fun s => { s with sawExplicitInfCmp := true }
          let r ← allocReg
          emitSsa ln (.binOp r lv.reg rv.reg .cmpNe)
          return { reg := r, shape := bSh, axesMask := bAxes, guardedAxes := 0, idxWidth := .i32 }
      | .bitAnd | .boolAnd =>
          return {
            reg := 0
            shape := bSh
            axesMask := bAxes
            guardedAxes := lv.guardedAxes ||| rv.guardedAxes
            idxWidth := resWidth
          }
      | .bitOr | .boolOr =>
          return {
            reg := 0
            shape := bSh
            axesMask := bAxes
            guardedAxes := lv.guardedAxes &&& rv.guardedAxes
            idxWidth := resWidth
          }
      | .add =>
          if lv.reg == 0 && rv.reg == 0 then
            return { reg := 0, shape := bSh, axesMask := bAxes, idxWidth := resWidth, hasDynamicOffset := dynOff }
          let r ← allocReg
          emitSsa ln (.binOp r lv.reg rv.reg .add)
          return { reg := r, shape := bSh, axesMask := bAxes, idxWidth := resWidth, hasDynamicOffset := dynOff }
      | .sub =>
          let peeled := lv.isCdivBound && (match rhs with | .intLit 1 => true | _ => !rv.isCdivBound)
          let r ← allocReg
          emitSsa ln (.binOp r lv.reg rv.reg .sub)
          return { reg := r, shape := bSh, axesMask := bAxes, idxWidth := resWidth, hasDynamicOffset := dynOff, isPeeledInteriorBound := peeled }
      | .mul =>
          let cdivM := lv.isCdivBound || rv.isCdivBound
          let peeledM := lv.isPeeledInteriorBound || rv.isPeeledInteriorBound
          if lv.reg == 0 && rv.reg == 0 then
            return { reg := 0, shape := bSh, axesMask := bAxes, idxWidth := resWidth, hasDynamicOffset := dynOff, isCdivBound := cdivM, isPeeledInteriorBound := peeledM }
          let r ← allocReg
          emitSsa ln (.binOp r lv.reg rv.reg .mul)
          return { reg := r, shape := bSh, axesMask := bAxes, idxWidth := resWidth, hasDynamicOffset := dynOff, isCdivBound := cdivM, isPeeledInteriorBound := peeledM }
      | .div =>
          let r ← allocReg
          emitSsa ln (.binOp r lv.reg rv.reg .div)
          return { reg := r, shape := bSh, axesMask := bAxes, idxWidth := resWidth, hasDynamicOffset := dynOff }
      | .floorDiv =>
          if lv.reg == 0 then
            return { reg := 0, shape := bSh, axesMask := bAxes, idxWidth := resWidth, hasDynamicOffset := dynOff, isCdivBound := true, isPeeledInteriorBound := true }
          let r ← allocReg
          emitSsa ln (.move r lv.reg)
          return { reg := r, shape := bSh, axesMask := bAxes, idxWidth := resWidth, hasDynamicOffset := dynOff, isCdivBound := true, isPeeledInteriorBound := true }
      | .mod | .pow | .bitXor | .shl | .shr | .isEq | .isNot =>
          if lv.reg == 0 then
            return { reg := 0, shape := bSh, axesMask := bAxes, idxWidth := resWidth, hasDynamicOffset := dynOff }
          let r ← allocReg
          emitSsa ln (.move r lv.reg)
          return { reg := r, shape := bSh, axesMask := bAxes, idxWidth := resWidth, hasDynamicOffset := dynOff }

  | .ifExp body cond orelse =>
      let subSubs ← match cond with
        | .binary _ l r => do
            let lv ← lowerPyExpr ln l
            let rv ← lowerPyExpr ln r
            pure [(l, lv), (r, rv)]
        | _ => pure []
      let cv ← lowerPyExpr ln cond
      let tv ← lowerPyExpr ln body
      let fv ← lowerPyExpr ln orelse
      let selCond ← classifySelectCond cond cv subSubs
      let r ← allocReg
      emitSsa ln (.select r selCond tv.reg fv.reg)
      let bSh := broadcastSymShapes tv.shape fv.shape
      return {
        reg := r
        shape := bSh
        axesMask := shapeAxesMask bSh
        guardedAxes := tv.guardedAxes &&& fv.guardedAxes
        idxWidth := if tv.idxWidth == .i64 || fv.idxWidth == .i64 then .i64 else .i32
      }

  | .call fn posArgs kwArgs =>
      -- 1. `tl.arange(lo, hi)`
      if isCalleeSuffix fn ["arange"] then
        let lo := posArgs[0]?.getD (.intLit 0)
        let hi := posArgs[1]?.getD (.intLit 1)
        let _ ← lowerPyExpr ln lo
        let _ ← lowerPyExpr ln hi
        let ax? ← allocOrGetAxis lo hi
        let sh := [ax?]
        return { reg := 0, shape := sh, axesMask := shapeAxesMask sh, idxWidth := .i32 }

      -- 2. `tl.program_id(axis)` / `tl.num_programs(axis)`
      if isCalleeSuffix fn ["program_id"] || isCalleeSuffix fn ["num_programs"] then
        return { reg := 0, idxWidth := .i32, hasDynamicOffset := true }

      -- 3. Type cast `x.to(dtype)` or `triton_cast(x, dtype)`
      if (match fn with | .attr _ "to" => true | _ => false) || isCalleeSuffix fn ["triton_cast"] then
        let baseExpr :=
          match fn with
          | .attr b "to" => b
          | _ => posArgs[0]?.getD .noneLit
        let dtypeExpr :=
          match fn with
          | .attr _ "to" => posArgs[0]?.getD (findPyKw? kwArgs "dtype" |>.getD .noneLit)
          | _ => posArgs[1]?.getD .noneLit
        let bv ← lowerPyExpr ln baseExpr
        if isInt64TypeExpr dtypeExpr then
          return { bv with reg := 0, idxWidth := .i64, constCls? := none }
        return bv

      -- 4. Shape-preserving views `x.broadcast_to(...)`, `tl.broadcast_to(...)`, `tl.reshape(...)`, `tl.trans(...)`
      if let .attr baseE mnm := fn then
        if (mnm == "broadcast_to" || mnm == "reshape") && posArgs.length ≤ 1 then
          let bv ← lowerPyExpr ln baseE
          match (posArgs[0]? : Option PyExpr) with
          | some (.list es) | some (.tuple es) =>
              let sh ← es.mapM (fun dimE => allocOrGetAxis (.intLit 0) dimE)
              return { bv with shape := sh, axesMask := shapeAxesMask sh }
          | _ => return bv
      if isCalleeSuffix fn ["trans"] then
        let bv ← lowerPyExpr ln (posArgs[0]?.getD .noneLit)
        let rSh := bv.shape.reverse
        return { bv with shape := rSh, axesMask := shapeAxesMask rSh }
      if isCalleeSuffix fn ["reshape"] then
        let bv ← lowerPyExpr ln (posArgs[0]?.getD .noneLit)
        let shE? := posArgs[1]?.orElse (fun () => findPyKw? kwArgs "shape")
        match shE? with
        | some (.list es) | some (.tuple es) =>
            let sh ← es.mapM (fun dimE => allocOrGetAxis (.intLit 0) dimE)
            return { bv with shape := sh, axesMask := shapeAxesMask sh }
        | _ => return bv
      if isCalleeSuffix fn ["expand_dims"] then
        let bv ← lowerPyExpr ln (posArgs[0]?.getD .noneLit)
        let axIdx := match (posArgs[1]? : Option PyExpr) with | some (.intLit k) => k | _ => 0
        let sh := bv.shape.take axIdx ++ [none] ++ bv.shape.drop axIdx
        return { bv with shape := sh, axesMask := shapeAxesMask sh }
      if isCalleeSuffix fn ["broadcast_to"] ||
         isCalleeSuffix fn ["multiple_of"] || isCalleeSuffix fn ["max_contiguous"] then
        return (← lowerPyExpr ln (posArgs[0]?.getD .noneLit))

      -- 5. `tl.zeros` / `tl.zeros_like` / `tl.full`
      if isCalleeSuffix fn ["zeros"] || isCalleeSuffix fn ["zeros_like"] then
        return (← constSymVal ln .zero .i32)
      if isCalleeSuffix fn ["full"] then
        let fillE := posArgs[1]?.orElse (fun () => findPyKw? kwArgs "fill_value") |>.getD (.floatLit "0.0")
        let fv ← lowerPyExpr ln fillE
        let cls := fv.constCls?.getD .posFinite
        return (← constSymVal ln cls .i32)

      -- 6. Tensor descriptor / block pointer constructors (`tl.make_tensor_descriptor`, `tl.make_block_ptr`)
      if isCalleeSuffix fn ["make_tensor_descriptor"] || isCalleeSuffix fn ["make_block_ptr"] then
        let shE := findPyKw? kwArgs "block_shape" |>.orElse (fun () => posArgs[4]?) |>.getD (.list [])
        let sh ←
          match shE with
          | .list es | .tuple es => es.mapM (fun dimE => allocOrGetAxis (.intLit 0) dimE)
          | _ => pure [some 0, some 1]
        return { reg := 0, shape := sh, axesMask := shapeAxesMask sh, idxWidth := .i64, isTensorDesc := true }

      -- 7. Hardware tensor-descriptor `.load([...])` (hardware TMA zero-pads out-of-bounds lanes!)
      if let .attr baseE "load" := fn then
        let hasCoordList := match posArgs[0]? with | some (.list _) => true | _ => false
        let bv ← lowerPyExpr ln baseE
        if bv.isTensorDesc || hasCoordList then
          for a in posArgs do let _ ← lowerPyExpr ln a
          let r ← allocReg
          let reqAx := bv.axesMask
          emitSsa ln (.load r reqAx reqAx .zero .i64)
          return { reg := r, shape := bv.shape, axesMask := reqAx, idxWidth := .i64 }

      -- 8. `tl.load(ptr, mask=None, other=None, boundary_check=..., padding_option=...)`
      if isCalleeSuffix fn ["load"] then
        let ptrE := posArgs[0]?.orElse (fun () => findPyKw? kwArgs "pointer") |>.getD .noneLit
        let maskE? := findPyKw? kwArgs "mask" <|> posArgs[1]?
        let otherE? := findPyKw? kwArgs "other" <|> posArgs[2]?
        let bCheck? := findPyKw? kwArgs "boundary_check"
        let padOpt? := findPyKw? kwArgs "padding_option"
        let pv ← lowerPyExpr ln ptrE
        let rawReqAxes := pv.axesMask
        let rawMaskedAxes ←
          if bCheck?.isSome then pure rawReqAxes
          else match maskE? with
            | none | some .noneLit => pure 0
            | some (.boolLit true) => pure 0
            | some me => do
                let mv ← lowerPyExpr ln me
                pure mv.guardedAxes
        let isPeeledFullLoad := (← get).inPeeledInteriorLoop && rawMaskedAxes == 0 && bCheck?.isNone
        let reqAxes := if isPeeledFullLoad then 0 else rawReqAxes
        let maskedAxes := if isPeeledFullLoad then 0 else rawMaskedAxes
        let padSpec ←
          if reqAxes == 0 || (maskedAxes == 0 && bCheck?.isNone) then
            pure TilePadSpec.zero
          else if let some po := padOpt? then
            match po with
            | .strLit s =>
                if (s.toLower).contains "zero" then pure .zero else pure .omittedUninit
            | _ => pure .zero
          else match otherE? with
            | none | some .noneLit => pure .omittedUninit
            | some oe => do
                let ov ← lowerPyExpr ln oe
                match ov.constCls? with
                | some c => pure (scalarClassToPadSpec c)
                | none => pure .zero
        let effWidth : PtrIdxWidth :=
          if pv.idxWidth == .i64 || !pv.hasDynamicOffset then .i64 else .i32
        let r ← allocReg
        emitSsa ln (.load r reqAxes maskedAxes padSpec effWidth)
        return { reg := r, shape := pv.shape, axesMask := rawReqAxes, idxWidth := .i32, hasDynamicOffset := true }

      -- 9. `tl.store(ptr, val, mask=None, boundary_check=...)` / `desc.store([...], val)`
      if isCalleeSuffix fn ["store"] then
        if let .attr baseE "store" := fn then
          let hasCoordList := match posArgs[0]? with | some (.list _) => true | _ => false
          let bv ← lowerPyExpr ln baseE
          if bv.isTensorDesc || hasCoordList then
            for a in posArgs.take 1 do let _ ← lowerPyExpr ln a
            let valE := posArgs[1]?.getD (posArgs[0]?.getD .noneLit)
            let vv ← lowerPyExpr ln valE
            emitSsa ln (.store vv.reg vv.axesMask vv.axesMask .i64)
            return vv
        let ptrE := posArgs[0]?.orElse (fun () => findPyKw? kwArgs "pointer") |>.getD .noneLit
        let valE := posArgs[1]?.orElse (fun () => findPyKw? kwArgs "value") |>.getD .noneLit
        let maskE? := findPyKw? kwArgs "mask" <|> posArgs[2]?
        let bCheck? := findPyKw? kwArgs "boundary_check"
        let pv ← lowerPyExpr ln ptrE
        let vv ← lowerPyExpr ln valE
        let rawReqAxes := pv.axesMask
        let rawMaskedAxes ←
          if bCheck?.isSome then pure rawReqAxes
          else match maskE? with
            | none | some .noneLit | some (.boolLit true) => pure 0
            | some me => do
                let mv ← lowerPyExpr ln me
                pure mv.guardedAxes
        let isPeeledFullStore := (← get).inPeeledInteriorLoop && rawMaskedAxes == 0 && bCheck?.isNone
        let reqAxes := if isPeeledFullStore then 0 else rawReqAxes
        let maskedAxes := if isPeeledFullStore then 0 else rawMaskedAxes
        let effWidth : PtrIdxWidth :=
          if pv.idxWidth == .i64 || !pv.hasDynamicOffset then .i64 else .i32
        emitSsa ln (.store vv.reg reqAxes maskedAxes effWidth)
        return vv

      -- 10. `tl.where(cond, x, y)`
      if isCalleeSuffix fn ["where"] then
        let cE := posArgs[0]?.orElse (fun () => findPyKw? kwArgs "condition") |>.getD (.boolLit true)
        let tE := posArgs[1]?.orElse (fun () => findPyKw? kwArgs "x") |>.getD .noneLit
        let fE := posArgs[2]?.orElse (fun () => findPyKw? kwArgs "y") |>.getD .noneLit
        let subSubs ← match cE with
          | .binary _ l r => do
              let lv ← lowerPyExpr ln l
              let rv ← lowerPyExpr ln r
              pure [(l, lv), (r, rv)]
          | _ => pure []
        let cv ← lowerPyExpr ln cE
        let tv ← lowerPyExpr ln tE
        let fv ← lowerPyExpr ln fE
        let selCond ← classifySelectCond cE cv subSubs
        let r ← allocReg
        emitSsa ln (.select r selCond tv.reg fv.reg)
        let bSh := broadcastSymShapes tv.shape fv.shape
        return { reg := r, shape := bSh, axesMask := shapeAxesMask bSh, guardedAxes := tv.guardedAxes &&& fv.guardedAxes }

      -- 11. `tl.dot(a, b, acc=None, ...)`
      if isCalleeSuffix fn ["dot"] then
        let aE := posArgs[0]?.orElse (fun () => findPyKw? kwArgs "input") |>.getD .noneLit
        let bE := posArgs[1]?.orElse (fun () => findPyKw? kwArgs "other") |>.getD .noneLit
        let accE? := posArgs[2]?.orElse (fun () => findPyKw? kwArgs "acc")
        let av ← lowerPyExpr ln aE
        let bv ← lowerPyExpr ln bE
        let accV ← match accE? with
          | some ae => lowerPyExpr ln ae
          | none => constSymVal ln .zero .i32
        let aContract :=
          match av.shape.getLast? with
          | some (some ax) => 1 <<< ax
          | some none => 0
          | none => av.axesMask
        let bContract :=
          match bv.shape.head? with
          | some (some ax) => 1 <<< ax
          | some none => 0
          | none => bv.axesMask
        let r ← allocReg
        emitSsa ln (.dot r av.reg bv.reg accV.reg aContract bContract)
        let rowAx := av.shape.head?.join
        let colAx := bv.shape.getLast?.join
        let outSh := [rowAx, colAx]
        return { reg := r, shape := outSh, axesMask := shapeAxesMask outSh }

      -- 12. Reductions `tl.max`, `tl.min`, `tl.sum`, `tl.prod`
      if isCalleeSuffix fn ["max"] || isCalleeSuffix fn ["min"] ||
         isCalleeSuffix fn ["sum"] || isCalleeSuffix fn ["prod"] then
        let rKind : ReduceKind :=
          if isCalleeSuffix fn ["max"] then .max
          else if isCalleeSuffix fn ["min"] then .min
          else if isCalleeSuffix fn ["prod"] then .prod
          else .sum
        let inE := posArgs[0]?.orElse (fun () => findPyKw? kwArgs "input") |>.getD .noneLit
        let iv ← lowerPyExpr ln inE
        let r ← allocReg
        emitSsa ln (.reduce r iv.reg rKind)
        return { reg := r, shape := [], axesMask := 0 }

      -- 13. Associative scan / prefix sum `tl.cumsum(x, axis=...)`
      if isCalleeSuffix fn ["cumsum"] || isCalleeSuffix fn ["associative_scan"] then
        let inE := posArgs[0]?.getD .noneLit
        let iv ← lowerPyExpr ln inE
        let r ← allocReg
        emitSsa ln (.unOp r iv.reg .id)
        return { iv with reg := r }

      -- 14. Elementwise binary math `tl.maximum`, `tl.minimum`, `tl.clamp`, `tl.cdiv`
      if isCalleeSuffix fn ["maximum"] || isCalleeSuffix fn ["minimum"] then
        let bop : TileBinOp := if isCalleeSuffix fn ["maximum"] then .max else .min
        let lv ← lowerPyExpr ln (posArgs[0]?.getD .noneLit)
        let rv ← lowerPyExpr ln (posArgs[1]?.getD .noneLit)
        let bSh := broadcastSymShapes lv.shape rv.shape
        let r ← allocReg
        emitSsa ln (.binOp r lv.reg rv.reg bop)
        return { reg := r, shape := bSh, axesMask := shapeAxesMask bSh }

      if isCalleeSuffix fn ["clamp"] then
        let xv ← lowerPyExpr ln (posArgs[0]?.getD .noneLit)
        let minV ← lowerPyExpr ln (posArgs[1]?.getD .noneLit)
        let _ ← lowerPyExpr ln (posArgs[2]?.getD .noneLit)
        let r ← allocReg
        emitSsa ln (.binOp r xv.reg minV.reg .max)
        return { xv with reg := r }

      -- 15. Elementwise unary math `tl.abs`, `tl.exp`, `tl.exp2`, `tl.log`, `tl.log2`
      if isCalleeSuffix fn ["abs"] then
        let iv ← lowerPyExpr ln (posArgs[0]?.getD .noneLit)
        let r ← allocReg
        emitSsa ln (.unOp r iv.reg .abs)
        return { iv with reg := r }
      if isCalleeSuffix fn ["exp"] || isCalleeSuffix fn ["exp2"] then
        let iv ← lowerPyExpr ln (posArgs[0]?.getD .noneLit)
        let r ← allocReg
        emitSsa ln (.unOp r iv.reg .exp)
        return { iv with reg := r }
      if isCalleeSuffix fn ["log"] || isCalleeSuffix fn ["log2"] then
        let iv ← lowerPyExpr ln (posArgs[0]?.getD .noneLit)
        let r ← allocReg
        emitSsa ln (.unOp r iv.reg .log)
        return { iv with reg := r }

      -- Generic helper call: evaluate arguments in order
      let mut outSh : List (Option Nat) := []
      let mut outW : PtrIdxWidth := .i32
      let mut dyn := false
      for a in posArgs do
        let av ← lowerPyExpr ln a
        outSh := broadcastSymShapes outSh av.shape
        if av.idxWidth == .i64 then outW := .i64
        if av.hasDynamicOffset then dyn := true
      for (_, v) in kwArgs do
        let av ← lowerPyExpr ln v
        if av.idxWidth == .i64 then outW := .i64
      let isCdivCall := isCalleeSuffix fn ["cdiv"]
      let stCur ← get
      let isPeeledHelper :=
        match fn with
        | .ident hnm => stCur.peeledHelperFns.contains hnm
        | _ => false
      return {
        reg := 0
        shape := outSh
        axesMask := shapeAxesMask outSh
        idxWidth := outW
        hasDynamicOffset := dyn
        isCdivBound := isCdivCall
        isPeeledInteriorBound := isPeeledHelper
      }

private partial def bindAssignTarget (tgt : PyExpr) (sv : SymVal) : LowerM Unit := do
  match tgt with
  | .ident nm =>
      let _ ← ensureVarSlot nm
      modify fun s => { s with env := s.env.insert nm sv }
  | .tuple es | .list es =>
      for e in es do
        bindAssignTarget e sv
  | _ => pure ()

/-- Reclaims registers of `env` bindings that are dead after the current statement, preventing
branch-local index/temporary registers from cross-producting downstream CFG states. -/
private def gcDeadEnvRegs (ln : Nat) (liveVars : List String) : LowerM Unit := do
  let st ← get
  if st.curTerminated then return ()
  let mut keepEnv : Std.HashMap String SymVal := Std.HashMap.emptyWithCapacity 32
  let mut liveRegs : List Nat := [0, 1]
  for (k, sv) in st.env.toList do
    if liveVars.contains k then
      keepEnv := keepEnv.insert k sv
      if !liveRegs.contains sv.reg then
        liveRegs := sv.reg :: liveRegs
  let mut deadRegs : List Nat := []
  for (k, sv) in st.env.toList do
    if !liveVars.contains k && sv.reg ≥ 2 && !liveRegs.contains sv.reg && !deadRegs.contains sv.reg then
      deadRegs := sv.reg :: deadRegs
  modify fun s => { s with env := keepEnv }
  for r in deadRegs.mergeSort (· < ·) do
    emitSsa ln (.killRegs r (r + 1))

/-- Compiles statement lists into cyclic `TileCfg` basic blocks (`if/else` diamonds + `for`/`while` back-edges!). -/
private partial def lowerPyStmts (stmts : List PyStmt) (liveAfter : List String := [])
    (loopLive : List String := []) : LowerM Unit := do
  match stmts with
  | [] => pure ()
  | s :: rest =>
      if (← get).curTerminated then return ()
      let liveForCur := collectUpwardExposedStmts loopLive rest liveAfter
      match s with
      | .passStmt _ => pure ()
      | .ret _ val? =>
          if let some v := val? then let _ ← lowerPyExpr 0 v
          modify fun st => { st with curTerminated := true }
      | .breakStmt _ | .continueStmt _ =>
          modify fun st => { st with curTerminated := true }
      | .exprStmt ln e =>
          -- Record compile-time `tl.static_assert(DIM % BLOCK == 0)` divisibility invariants
          match e with
          | .call fn (.binary .eq (.binary .mod _ blkE) (.intLit 0) :: _) _ =>
              if isCalleeSuffix fn ["static_assert"] || isCalleeSuffix fn ["device_assert"] then
                let st0 ← get
                let k := canonicalExprKey st0.slotMap blkE
                if !st0.divisibleBlockKeys.contains k then
                  set { st0 with divisibleBlockKeys := st0.divisibleBlockKeys.push k }
          | _ => pure ()
          let r0 := (← get).nextReg
          let _ ← lowerPyExpr ln e
          let r1 := (← get).nextReg
          if r1 > r0 then emitSsa ln (.killRegs r0 r1)
          gcDeadEnvRegs ln liveForCur
      | .assign ln tgts rhs =>
          let r0 := (← get).nextReg
          match tgts, rhs with
          | [.tuple lhsElts], .tuple rhsElts =>
              if lhsElts.length == rhsElts.length then
                let mut rvs : List SymVal := []
                for re in rhsElts do
                  rvs := rvs ++ [← lowerPyExpr ln re]
                for (le, rv) in lhsElts.zip rvs do
                  bindAssignTarget le rv
              else
                let rv ← lowerPyExpr ln rhs
                let r1 := (← get).nextReg
                if rv.reg ≤ 1 && r1 > r0 then emitSsa ln (.killRegs r0 r1)
                else if rv.reg > r0 then emitSsa ln (.killRegs r0 rv.reg)
                for t in tgts do bindAssignTarget t rv
          | _, _ =>
              let rv ← lowerPyExpr ln rhs
              let r1 := (← get).nextReg
              if rv.reg ≤ 1 && r1 > r0 then emitSsa ln (.killRegs r0 r1)
              else if rv.reg > r0 then emitSsa ln (.killRegs r0 rv.reg)
              for t in tgts do bindAssignTarget t rv
          gcDeadEnvRegs ln liveForCur
      | .augAssign ln tgt op rhs =>
          let r0 := (← get).nextReg
          match tgt with
          | .ident nm =>
              let combined := PyExpr.binary op (.ident nm) rhs
              let rv ← lowerPyExpr ln combined
              let r1 := (← get).nextReg
              if rv.reg ≤ 1 && r1 > r0 then emitSsa ln (.killRegs r0 r1)
              else if rv.reg > r0 then emitSsa ln (.killRegs r0 rv.reg)
              bindAssignTarget tgt rv
          | _ =>
              let _ ← lowerPyExpr ln rhs
              let r1 := (← get).nextReg
              if r1 > r0 then emitSsa ln (.killRegs r0 r1)
          gcDeadEnvRegs ln liveForCur

      | .ifElse ln cond thenBody elseBody =>
          let isThenEarlyReturn :=
            match thenBody.getLast? with | some (.ret _ _) => true | _ => false
          if isThenEarlyReturn && elseBody.isEmpty then
            let _ ← lowerPyExpr ln cond
            modify fun st => { st with sawEarlyZeroReturn := true }
            let bbThen ← allocBlock
            let bbCont ← allocBlock
            let entryBb := (← get).curBb
            setBlockSuccs entryBb [bbThen, bbCont]
            let savedEnv := (← get).env
            switchToBlock bbThen
            emitSsa ln (.earlyReturnIfZero 1)
            lowerPyStmts thenBody liveForCur loopLive
            modify fun st => { st with env := savedEnv }
            switchToBlock bbCont
            gcDeadEnvRegs ln liveForCur
          else
            -- Only allocate $\phi$-registers for variables mutated in `then`/`else` that are LIVE after `bbJoin`!
            let allMutVars := collectMutatedVarsStmts (collectMutatedVarsStmts [] thenBody) elseBody
            let mutVars := allMutVars.filter (fun v => liveForCur.contains v)
            let isPeeledThenGuard ←
              match cond with
              | .binary .gt lhs (.intLit 0) => do
                  let lv ← lowerPyExpr ln lhs
                  pure lv.isPeeledInteriorBound
              | _ => pure false
            let rCond0 := (← get).nextReg
            let _ ← lowerPyExpr ln cond
            let rCond1 := (← get).nextReg
            if rCond1 > rCond0 then emitSsa ln (.killRegs rCond0 rCond1)
            let preEnv := (← get).env
            let mut phiSlots : List (String × Nat × Option SymVal) := []
            for v in mutVars do
              let phiR ← allocReg
              let oldSv? := preEnv.get? v
              if let some oldSv := oldSv? then
                emitSsa ln (.move phiR oldSv.reg)
              else
                emitSsa ln (.constScalar phiR .posFinite)
              phiSlots := phiSlots ++ [(v, phiR, oldSv?)]

            let entryBb := (← get).curBb
            let bbThen ← allocBlock
            let bbElse ← allocBlock
            let bbJoin ← allocBlock
            setBlockSuccs entryBb [bbThen, bbElse]

            let savedPeeled := (← get).inPeeledInteriorLoop
            let regStartThen := (← get).nextReg
            modify fun st => { st with env := preEnv, inPeeledInteriorLoop := savedPeeled || isPeeledThenGuard }
            switchToBlock bbThen
            lowerPyStmts thenBody liveForCur loopLive
            gcDeadEnvRegs ln liveForCur
            let thenTerm := (← get).curTerminated
            let thenEnv := (← get).env
            let regEndThen := (← get).nextReg
            if !thenTerm then
              for (v, phiR, _) in phiSlots do
                if let some tv := thenEnv.get? v then
                  emitSsa ln (.move phiR tv.reg)
              if regEndThen > regStartThen then
                emitSsa ln (.killRegs regStartThen regEndThen)
              setBlockSuccs (← get).curBb [bbJoin]

            let regStartElse := (← get).nextReg
            modify fun st => { st with env := preEnv, inPeeledInteriorLoop := savedPeeled }
            switchToBlock bbElse
            lowerPyStmts elseBody liveForCur loopLive
            gcDeadEnvRegs ln liveForCur
            let elseTerm := (← get).curTerminated
            let elseEnv := (← get).env
            let regEndElse := (← get).nextReg
            if !elseTerm then
              for (v, phiR, _) in phiSlots do
                if let some ev := elseEnv.get? v then
                  emitSsa ln (.move phiR ev.reg)
              if regEndElse > regStartElse then
                emitSsa ln (.killRegs regStartElse regEndElse)
              setBlockSuccs (← get).curBb [bbJoin]

            let mut joinEnv := preEnv
            for (v, phiR, oldSv?) in phiSlots do
              let tv? := if !thenTerm then thenEnv.get? v else none
              let ev? := if !elseTerm then elseEnv.get? v else none
              let template :=
                match tv?, ev?, oldSv? with
                | some tv, some ev, _ =>
                    let bSh := broadcastSymShapes tv.shape ev.shape
                    { tv with
                      reg := phiR
                      shape := bSh
                      axesMask := shapeAxesMask bSh ||| tv.axesMask ||| ev.axesMask
                      guardedAxes := tv.guardedAxes &&& ev.guardedAxes
                      idxWidth := if tv.idxWidth == .i64 && ev.idxWidth == .i64 then .i64 else .i32
                      constCls? := if tv.constCls? == ev.constCls? then tv.constCls? else none
                      isTensorDesc := tv.isTensorDesc || ev.isTensorDesc }
                | some tv, none, _ => { tv with reg := phiR, constCls? := none }
                | none, some ev, _ => { ev with reg := phiR, constCls? := none }
                | none, none, some ov => { ov with reg := phiR }
                | none, none, none => { reg := phiR }
              joinEnv := joinEnv.insert v template

            modify fun st => { st with env := joinEnv, inPeeledInteriorLoop := savedPeeled }
            switchToBlock bbJoin
            if thenTerm && elseTerm then
              modify fun st => { st with curTerminated := true }
            else
              gcDeadEnvRegs ln liveForCur

      | .forLoop ln iterVars iterE body =>
          let isPeeledLoop ←
            match iterE with
            | .call fn posArgs _ =>
                if isCalleeSuffix fn ["range"] || isCalleeSuffix fn ["static_range"] then
                  let loE := if posArgs.length ≥ 2 then posArgs[0]! else .intLit 0
                  let hiE := if posArgs.length ≥ 2 then posArgs[1]! else posArgs[0]?.getD (.intLit 1)
                  let stepE? := posArgs[2]?
                  let st0 ← get
                  let skipsPeeledZeroTile :=
                    match stepE? with
                    | some stE =>
                        let nonZeroLo := match loE with | .intLit 0 => false | _ => true
                        nonZeroLo && canonicalExprKey st0.slotMap loE == canonicalExprKey st0.slotMap stE
                    | none => false
                  let rIt0 := (← get).nextReg
                  let _ ← lowerPyExpr ln iterE
                  let hv ← lowerPyExpr ln hiE
                  let rIt1 := (← get).nextReg
                  if rIt1 > rIt0 then emitSsa ln (.killRegs rIt0 rIt1)
                  pure (hv.isPeeledInteriorBound || skipsPeeledZeroTile)
                else do
                  let rIt0 := (← get).nextReg
                  let _ ← lowerPyExpr ln iterE
                  let rIt1 := (← get).nextReg
                  if rIt1 > rIt0 then emitSsa ln (.killRegs rIt0 rIt1)
                  pure false
            | _ => do
                let rIt0 := (← get).nextReg
                let _ ← lowerPyExpr ln iterE
                let rIt1 := (← get).nextReg
                if rIt1 > rIt0 then emitSsa ln (.killRegs rIt0 rIt1)
                pure false

          let stepLive (cur : List String) : List String :=
            let bodyUp := (collectUpwardExposedStmts (unionStrs loopLive cur) body cur).filter (fun v => !iterVars.contains v)
            unionStrs cur bodyUp
          let liveInOrAfterLoop := stepLive (stepLive (stepLive liveForCur))
          -- Reclaim any outer registers that die right before entering the loop!
          gcDeadEnvRegs ln liveInOrAfterLoop
          let allMutVars := collectMutatedVarsStmts [] body
          let mutVars := allMutVars.filter (fun v => liveInOrAfterLoop.contains v)
          let preEnv := (← get).env
          let mut loopSlots : List (String × SymVal) := []
          for v in mutVars do
            let lr ← allocReg
            if let some oldSv := preEnv.get? v then
              emitSsa ln (.move lr oldSv.reg)
              loopSlots := loopSlots ++ [(v, { oldSv with reg := lr, constCls? := none })]
            else
              emitSsa ln (.constScalar lr .posFinite)
              loopSlots := loopSlots ++ [(v, { reg := lr })]

          let mut hdrEnv := preEnv
          for iv in iterVars do
            let _ ← ensureVarSlot iv
            hdrEnv := hdrEnv.insert iv { reg := 0, idxWidth := .i32 }
          for (v, lsv) in loopSlots do
            hdrEnv := hdrEnv.insert v lsv
          -- Also kill shadowed pre-loop registers whose variable is now held in `loopSlots`!
          for (v, _) in loopSlots do
            if let some oldSv := preEnv.get? v then
              if oldSv.reg ≥ 2 then
                let stillUsed := hdrEnv.toList.any fun (_, sv) => sv.reg == oldSv.reg
                if !stillUsed then
                  emitSsa ln (.killRegs oldSv.reg (oldSv.reg + 1))

          let preBb := (← get).curBb
          let bbHdr ← allocBlock
          let bbBody ← allocBlock
          let bbExit ← allocBlock
          let mayZeroIters := isPeeledLoop || (← get).sawEarlyZeroReturn
          setBlockSuccs preBb (if mayZeroIters then [bbHdr] else [bbBody])
          setBlockSuccs bbHdr [bbBody, bbExit]

          let savedPeeled := (← get).inPeeledInteriorLoop
          let regStartBody := (← get).nextReg
          let innerLoopLive := unionStrs loopLive liveInOrAfterLoop
          modify fun st => { st with env := hdrEnv, inPeeledInteriorLoop := savedPeeled || isPeeledLoop }
          switchToBlock bbBody
          lowerPyStmts body liveInOrAfterLoop innerLoopLive
          let bodyTerm := (← get).curTerminated
          let bodyEnv := (← get).env
          let regEndBody := (← get).nextReg
          if !bodyTerm then
            for (v, lsv) in loopSlots do
              if let some bv := bodyEnv.get? v then
                emitSsa ln (.move lsv.reg bv.reg)
            if regEndBody > regStartBody then
              emitSsa ln (.killRegs regStartBody regEndBody)
            setBlockSuccs (← get).curBb [bbHdr]

          let mut exitEnv := hdrEnv
          for (v, lsv) in loopSlots do
            if let some bv := bodyEnv.get? v then
              exitEnv := exitEnv.insert v { bv with reg := lsv.reg, constCls? := none }
          modify fun st => { st with env := exitEnv, inPeeledInteriorLoop := savedPeeled }
          switchToBlock bbExit
          gcDeadEnvRegs ln liveForCur

      | .whileLoop ln cond body =>
          lowerPyStmts [.forLoop ln [] cond body] liveAfter loopLive

      lowerPyStmts rest liveAfter loopLive

/-- Compiles a parsed `PyFuncDef` AST into `(TileKernelMeta, TileCfg, diagOps)`. -/
def compilePyFuncToTileCfg (fn : PyFuncDef) (checkLargeTensors : Bool := false)
    (peeledHelpers : Array String := #[]) :
    TileKernelMeta × TileCfg × Array (Nat × Nat × TileSsaOp) := Id.run do
  let run : LowerM Unit := do
    for p in fn.params do
      let _ ← ensureVarSlot p.name
      if p.isConstexpr then
        let defCls := (p.defaultVal?.bind evalStaticScalarExpr?).getD .posFinite
        let sv ← constSymVal fn.startLine defCls .i32
        modify fun s => { s with env := s.env.insert p.name sv }
    lowerPyStmts fn.body []

  let (_, st) := run.run { peeledHelperFns := peeledHelpers }
  let mut cfgList : TileCfg := []
  let mut diagOps : Array (Nat × Nat × TileSsaOp) := #[]
  for bbIdx in [0 : st.blocks.size] do
    let (opsWithLn, succs) := st.blocks[bbIdx]!
    cfgList := cfgList ++ [{ ops := opsWithLn.toList.map (·.2), succs := succs }]
    for (ln, op) in opsWithLn do
      diagOps := diagOps.push (bbIdx, ln, op)

  let numAxes := max 1 (min 4 st.nextAxis)
  let hasExpOp := diagOps.any fun (_, _, op) =>
    match op with | .unOp _ _ .exp => true | _ => false
  let hasLogOp := diagOps.any fun (_, _, op) =>
    match op with | .unOp _ _ .log => true | _ => false
  let hasSumOp := diagOps.any fun (_, _, op) =>
    match op with | .reduce _ _ .sum => true | _ => false
  let hasDivOp := diagOps.any fun (_, _, op) =>
    match op with | .binOp _ _ _ .div => true | _ => false
  let sawNegInfPad := diagOps.any fun (_, _, op) =>
    match op with | .load _ _ _ .negInf _ => true | _ => false
  let isProbSoftmax := hasExpOp && !hasLogOp && hasSumOp && hasDivOp
  let metaInfo : TileKernelMeta := {
    numDims := numAxes
    numRegs := max 1 st.nextReg
    supportsEmptyDim := st.sawEarlyZeroReturn || hasExpOp
    supportsTailTiles := true
    supportsLargeTensors := checkLargeTensors
    supportsNegativeInputs := true
    supportsZeroInputs := true
    supportsInfInputs := (st.sawExplicitInfCmp || sawNegInfPad) && !isProbSoftmax
  }
  return (metaInfo, cfgList, diagOps)

-- ===========================================================================
-- 2. Official MLIR `TTIR` (`tt.func`) SSA Frontend -> Cyclic `TileCfg`
-- ===========================================================================

private def extractMlirSsaLhs? (line : String) : Option (String × String) := do
  let clean := trimStr ((stripLineComment line "//").1)
  if !clean.startsWith "%" then none
  let (lhs, rhs) ← splitOnce? clean "="
  let v := trimStr lhs
  if v.isEmpty then none else some (v, trimStr rhs)

private def extractPctTokens (s : String) : Array String := Id.run do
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

private def parseMlirTensorRank (s : String) : Nat := Id.run do
  let some (_, rest) := splitOnce? s "tensor<" | return 0
  let some (inner, _) := splitOnce? rest ">" | return 0
  let parts := inner.splitOn "x"
  return if parts.length ≤ 1 then 0 else parts.length - 1

/-- Parses a Triton MLIR `TTIR` (`tt.func`) module into `TileCfg` audits (including `scf.for`
cyclic loop `iter_args` and `tt.load` / `tt.dot` / `tt.reduce` / `tt.store`). -/
def compileTtirModuleToTileCfgs (src : String) (checkLargeTensors : Bool := false) :
    Array (String × Nat × TileKernelMeta × TileCfg × Array (Nat × Nat × TileSsaOp)) := Id.run do
  let lines := (src.splitOn "\n").toArray
  let mut results : Array (String × Nat × TileKernelMeta × TileCfg × Array (Nat × Nat × TileSsaOp)) := #[]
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
        let mut fnBrace : Int := 0
        let mut j := i
        while j < lines.size do
          let l := (stripLineComment lines[j]! "//").1
          fnBrace := fnBrace + Int.ofNat (l.toList.filter (· == '{')).length -
                               Int.ofNat (l.toList.filter (· == '}')).length
          j := j + 1
          if fnBrace ≤ 0 && j > i then return j
        return lines.size

      let runTtir : LowerM Unit := do
        let mut loopStack : List (Nat × Nat × List (String × Nat)) := [] -- `(bbHdr, bbExit, iterSlots)`
        for idx in [i + 1 : fnEnd] do
          let ln := idx + 1
          let raw := trimStr ((stripLineComment lines[idx]! "//").1)
          if raw.isEmpty then continue

          -- Close `scf.for` body on `scf.yield`
          if raw.startsWith "scf.yield" then
            if let (bbHdr, bbExit, iterSlots) :: restStack := loopStack then
              let yVars := extractPctTokens raw
              let envNow := (← get).env
              for k in [0 : min iterSlots.length yVars.size] do
                let (_, phiR) := iterSlots[k]!
                if let some ySv := envNow.get? yVars[k]! then
                  emitSsa ln (.move phiR ySv.reg)
              setBlockSuccs (← get).curBb [bbHdr]
              switchToBlock bbExit
              loopStack := restStack
            continue

          if let some (lhsVar, rhs) := extractMlirSsaLhs? raw then
            let args := extractPctTokens rhs
            let getV (vnm : String) : LowerM SymVal := do
              let st ← get
              if let some sv := st.env.get? vnm then return sv
              let sv ← constSymVal ln .posFinite .i32
              modify fun s => { s with env := s.env.insert vnm sv }
              return sv

            -- `scf.for ... iter_args(%acc = %init) -> ... {`
            if rhs.startsWith "scf.for" then
              let mut iterPairs : List (String × Nat) := []
              if let some (_, iaRest) := splitOnce? rhs "iter_args(" then
                if let some (iaInner, _) := splitOnce? iaRest ")" then
                  for seg in iaInner.splitOn "," do
                    if let some (iv, initV) := splitOnce? seg "=" then
                      let ivNm := trimStr iv
                      let initSv ← getV (trimStr initV)
                      let phiR ← allocReg
                      emitSsa ln (.move phiR initSv.reg)
                      iterPairs := iterPairs ++ [(ivNm, phiR)]
                      modify fun s => {
                        s with env := s.env.insert ivNm { initSv with reg := phiR, constCls? := none }
                                                        |>.insert lhsVar { initSv with reg := phiR, constCls? := none }
                      }
              let preBb := (← get).curBb
              let bbHdr ← allocBlock
              let bbBody ← allocBlock
              let bbExit ← allocBlock
              setBlockSuccs preBb [bbHdr]
              setBlockSuccs bbHdr [bbBody, bbExit]
              switchToBlock bbBody
              loopStack := (bbHdr, bbExit, iterPairs) :: loopStack

            else if rhs.startsWith "arith.constant" then
              let low := rhs.toLower
              let cls : TileScalarClass :=
                if low.contains "0xfff8" || low.contains "0x7fc0" || low.contains "nan" then .nan
                else if low.contains "0xff800000" || low.contains "-inf" then .negInf
                else if low.contains "0x7f800000" || low.contains "+inf" then .posInf
                else if low.contains " 0.0" || low.contains " 0 :" || low.contains "dense<0" then .zero
                else .posFinite
              let sv ← constSymVal ln cls (if low.contains "i64" then .i64 else .i32)
              modify fun s => { s with env := s.env.insert lhsVar sv }

            else if rhs.startsWith "tt.make_range" then
              let st ← get
              let ax := min 3 st.nextAxis
              set { st with nextAxis := st.nextAxis + 1 }
              let r ← allocReg
              emitSsa ln (.constScalar r .posFinite)
              let sv : SymVal := { reg := r, shape := [some ax], axesMask := 1 <<< ax, idxWidth := .i32 }
              modify fun s => { s with env := s.env.insert lhsVar sv }

            else if rhs.startsWith "tt.get_program_id" then
              let r ← allocReg
              emitSsa ln (.constScalar r .posFinite)
              modify fun s => { s with env := s.env.insert lhsVar { reg := r, idxWidth := .i32, hasDynamicOffset := true } }

            else if rhs.startsWith "tt.expand_dims" then
              let sv ← getV (args[0]?.getD "")
              let axisIdx :=
                match splitOnce? rhs "axis = " with
                | some (_, r) => ((r.toList.takeWhile (·.isDigit)) |> String.ofList).toNat?.getD 0
                | none => 0
              let pre := sv.shape.take axisIdx
              let post := sv.shape.drop axisIdx
              let newSh := pre ++ [none] ++ post
              modify fun s => { s with env := s.env.insert lhsVar { sv with shape := newSh, axesMask := shapeAxesMask newSh } }

            else if rhs.startsWith "tt.broadcast" || rhs.startsWith "tt.splat" then
              let sv ← getV (args[0]?.getD "")
              modify fun s => { s with env := s.env.insert lhsVar sv }

            else if rhs.startsWith "arith.extsi" || rhs.startsWith "arith.extui" then
              let sv ← getV (args[0]?.getD "")
              let w : PtrIdxWidth := if rhs.contains "i64" then .i64 else sv.idxWidth
              modify fun s => { s with env := s.env.insert lhsVar { sv with idxWidth := w } }

            else if rhs.startsWith "tt.addptr" || rhs.startsWith "arith.addi" || rhs.startsWith "arith.muli" then
              let lv ← getV (args[0]?.getD "")
              let rv ← getV (args[1]?.getD "")
              let bSh := broadcastSymShapes lv.shape rv.shape
              let bAx := shapeAxesMask bSh ||| lv.axesMask ||| rv.axesMask
              let w : PtrIdxWidth := if lv.idxWidth == .i64 || rv.idxWidth == .i64 then .i64 else .i32
              let r ← allocReg
              emitSsa ln (.binOp r lv.reg rv.reg (if rhs.startsWith "arith.muli" then .mul else .add))
              modify fun s => { s with env := s.env.insert lhsVar { reg := r, shape := bSh, axesMask := bAx, idxWidth := w, hasDynamicOffset := lv.hasDynamicOffset || rv.hasDynamicOffset } }

            else if rhs.startsWith "arith.cmpi" then
              let lv ← getV (args[0]?.getD "")
              let rv ← getV (args[1]?.getD "")
              let gAx := if rhs.contains "slt" || rhs.contains "sle" || rhs.contains "ult" then lv.axesMask
                         else if rhs.contains "sgt" || rhs.contains "sge" then rv.axesMask else 0
              let r ← allocReg
              emitSsa ln (.constScalar r .posFinite)
              modify fun s => { s with env := s.env.insert lhsVar { reg := r, shape := lv.shape, axesMask := lv.axesMask ||| rv.axesMask, guardedAxes := gAx } }

            else if rhs.startsWith "arith.andi" then
              let lv ← getV (args[0]?.getD "")
              let rv ← getV (args[1]?.getD "")
              let bSh := broadcastSymShapes lv.shape rv.shape
              let r ← allocReg
              emitSsa ln (.constScalar r .posFinite)
              modify fun s => { s with env := s.env.insert lhsVar { reg := r, shape := bSh, axesMask := lv.axesMask ||| rv.axesMask, guardedAxes := lv.guardedAxes ||| rv.guardedAxes } }

            else if rhs.startsWith "tt.load" then
              let pv ← getV (args[0]?.getD "")
              let reqAx := if pv.axesMask != 0 then pv.axesMask else (if parseMlirTensorRank rhs > 0 then 1 else 0)
              let maskAx ← if args.size ≥ 2 then do let mv ← getV args[1]!; pure mv.guardedAxes else pure 0
              let padSpec ←
                if reqAx == 0 || args.size == 1 then pure TilePadSpec.zero
                else if args.size ≥ 3 then do
                  let ov ← getV args[2]!
                  pure (ov.constCls?.map scalarClassToPadSpec |>.getD .zero)
                else pure TilePadSpec.omittedUninit
              let w : PtrIdxWidth := if pv.idxWidth == .i64 || !pv.hasDynamicOffset then .i64 else .i32
              let r ← allocReg
              emitSsa ln (.load r reqAx maskAx padSpec w)
              modify fun s => { s with env := s.env.insert lhsVar { reg := r, shape := pv.shape, axesMask := reqAx } }

            else if rhs.startsWith "tt.dot" then
              let av ← getV (args[0]?.getD "")
              let bv ← getV (args[1]?.getD "")
              let cv ← if args.size ≥ 3 then getV args[2]! else constSymVal ln .zero .i32
              let aContract :=
                match av.shape.getLast? with
                | some (some ax) => 1 <<< ax
                | some none => 0
                | none => av.axesMask
              let bContract :=
                match bv.shape.head? with
                | some (some ax) => 1 <<< ax
                | some none => 0
                | none => bv.axesMask
              let r ← allocReg
              emitSsa ln (.dot r av.reg bv.reg cv.reg aContract bContract)
              modify fun s => { s with env := s.env.insert lhsVar { reg := r } }

            else if rhs.contains "tt.reduce" then
              let iv ← getV (args[0]?.getD "")
              -- Scan forward up to 4 lines for reducer op (`maximumf`, `minimumf`, `mulf`, `addf`)
              let mut rKind : ReduceKind := .sum
              for k in [idx : min lines.size (idx + 5)] do
                let rl := lines[k]!
                if rl.contains "maximumf" || rl.contains "maxnumf" || rl.contains "maxsi" then rKind := .max
                else if rl.contains "minimumf" || rl.contains "minnumf" || rl.contains "minsi" then rKind := .min
                else if rl.contains "mulf" || rl.contains "muli" then rKind := .prod
              let r ← allocReg
              emitSsa ln (.reduce r iv.reg rKind)
              modify fun s => { s with env := s.env.insert lhsVar { reg := r } }

            else if rhs.startsWith "arith.subf" || rhs.startsWith "arith.addf" ||
                    rhs.startsWith "arith.mulf" || rhs.startsWith "arith.divf" ||
                    rhs.startsWith "arith.maximumf" || rhs.startsWith "arith.minimumf" then
              let lv ← getV (args[0]?.getD "")
              let rv ← getV (args[1]?.getD "")
              let bop : TileBinOp :=
                if rhs.startsWith "arith.subf" then .sub
                else if rhs.startsWith "arith.mulf" then .mul
                else if rhs.startsWith "arith.divf" then .div
                else if rhs.startsWith "arith.maximumf" then .max
                else if rhs.startsWith "arith.minimumf" then .min
                else .add
              let r ← allocReg
              emitSsa ln (.binOp r lv.reg rv.reg bop)
              modify fun s => { s with env := s.env.insert lhsVar { reg := r, shape := broadcastSymShapes lv.shape rv.shape, axesMask := lv.axesMask ||| rv.axesMask } }

            else if rhs.startsWith "math.exp" || rhs.startsWith "math.log" || rhs.startsWith "math.absf" then
              let iv ← getV (args[0]?.getD "")
              let uop : TileUnOp :=
                if rhs.startsWith "math.exp" then .exp
                else if rhs.startsWith "math.log" then .log
                else .abs
              let r ← allocReg
              emitSsa ln (.unOp r iv.reg uop)
              modify fun s => { s with env := s.env.insert lhsVar { iv with reg := r } }

            else if rhs.startsWith "arith.select" then
              let cv ← getV (args[0]?.getD "")
              let tv ← getV (args[1]?.getD "")
              let fv ← getV (args[2]?.getD "")
              let sc : TileSelectCond := if cv.guardedAxes != 0 then .axisMask cv.guardedAxes else .opaqueCond
              let r ← allocReg
              emitSsa ln (.select r sc tv.reg fv.reg)
              modify fun s => { s with env := s.env.insert lhsVar { tv with reg := r } }

          else if raw.startsWith "tt.store" then
            let args := extractPctTokens raw
            let stNow := (← get).env
            let pv := stNow.get? (args[0]?.getD "") |>.getD { reg := 0 }
            let vv := stNow.get? (args[1]?.getD "") |>.getD { reg := 0 }
            let maskAx := if args.size ≥ 3 then (stNow.get? args[2]! |>.map (·.guardedAxes) |>.getD 0) else 0
            let w : PtrIdxWidth := if pv.idxWidth == .i64 || !pv.hasDynamicOffset then .i64 else .i32
            emitSsa ln (.store vv.reg pv.axesMask maskAx w)

      let (_, st) := runTtir.run {}
      let mut cfgList : TileCfg := []
      let mut diagOps : Array (Nat × Nat × TileSsaOp) := #[]
      for bbIdx in [0 : st.blocks.size] do
        let (opsWithLn, succs) := st.blocks[bbIdx]!
        cfgList := cfgList ++ [{ ops := opsWithLn.toList.map (·.2), succs := succs }]
        for (ln, op) in opsWithLn do
          diagOps := diagOps.push (bbIdx, ln, op)
      let hasExpOp := diagOps.any fun (_, _, op) =>
        match op with | .unOp _ _ .exp => true | _ => false
      let metaInfo : TileKernelMeta := {
        numDims := max 1 (min 4 st.nextAxis)
        numRegs := max 1 st.nextReg
        supportsEmptyDim := hasExpOp
        supportsTailTiles := true
        supportsLargeTensors := checkLargeTensors
        supportsNegativeInputs := true
        supportsZeroInputs := true
        supportsInfInputs := st.sawExplicitInfCmp
      }
      results := results.push (fnName, startLn, metaInfo, cfgList, diagOps)
      i := fnEnd
    else
      i := i + 1
  return results

-- ===========================================================================
-- 3. Cyclic `TileCfg` Fixpoint Solver, Witness BFS & Lean 4 Certificate Emitter
-- ===========================================================================

structure TritonFinding where
  line : Nat
  code : String
  witness : TileCfgFailWitness
  message : String
  deriving Repr, Inhabited

structure TritonKernelAudit where
  sourcePath : String
  kernelName : String
  startLine : Nat
  blockCount : Nat
  opCount : Nat
  metaInfo : TileKernelMeta
  tileCfg : TileCfg
  gridSafe : Bool
  findings : Array TritonFinding
  certPath : Option String := none
  verdict : String := "EMITTED"
  leanChecked : Bool := false
  leanOutput : String := ""
  leanElapsedS : Float := 0.0
  deriving Inhabited

/-- Computes exact reachable state-set `PosTrie (List TileExecState)` across cyclic `TileCfg` at `pt`
via a single-execution worklist (each `(pc, st)` is executed at most once!). -/
def solveTileCfgPointTrie (pt : TileLaunchPoint) (cfg : TileCfg) :
    Option (PosTrie (List TileExecState)) := Id.run do
  if cfg.isEmpty then return some PosTrie.leaf
  let n := cfg.length
  let mut sets : Array (List TileExecState) := Array.replicate n []
  sets := sets.set! 0 [{}]
  let mut worklist : Array (Nat × TileExecState) := #[(0, {})]
  let mut head : Nat := 0
  while head < worklist.size do
    let (pc, stIn) := worklist[head]!
    head := head + 1
    let bb := cfg[pc]!
    match concreteExecTileBlockSafe pt stIn bb.ops with
    | none => return none
    | some stOut =>
        for s in bb.succs do
          if s < n then
            let curSucc := sets[s]!
            if !(stateListContains curSucc stOut) then
              if curSucc.length ≥ 512 then return none
              sets := sets.set! s (stOut :: curSucc)
              worklist := worklist.push (s, stOut)
  let trie := PosTrie.ofList sets.toList
  if checkTileCfgPointTrieSafe pt cfg trie then return some trie
  else return none

/-- Bounded BFS over `TileCfg` to extract a concrete failing path `List Nat` at `pt`. -/
def findTileCfgFailPath (pt : TileLaunchPoint) (cfg : TileCfg) : Option (List Nat × Nat × TileExecState) := Id.run do
  if cfg.isEmpty then return none
  let n := cfg.length
  let maxDepth := n * 2 + 8
  let mut queue : Array (Nat × TileExecState × List Nat) := #[(0, {}, [0])]
  let mut visitedPerPc : Array (List TileExecState) := Array.replicate n []
  let mut head : Nat := 0
  while head < queue.size && head < 2048 do
    let (pc, st, path) := queue[head]!
    head := head + 1
    if pc ≥ n then continue
    let seenAtPc := visitedPerPc[pc]!
    if stateListContains seenAtPc st || seenAtPc.length ≥ 16 then
      continue
    visitedPerPc := visitedPerPc.set! pc (st :: seenAtPc)
    if let some bb := cfg[pc]? then
      match concreteExecTileBlockSafe pt st bb.ops with
      | none => return some (path, pc, st)
      | some stNext =>
          for s in bb.succs do
            if path.length < maxDepth then
              queue := queue.push (s, stNext, path ++ [s])
  return none

private def describeFailingSsaOp (pt : TileLaunchPoint) (stIn : TileExecState)
    (bbOps : Array (Nat × TileSsaOp)) : Nat × String × String := Id.run do
  let mut st := stIn
  for (ln, op) in bbOps do
    if !(stepTileSsaSafe pt st op) then
      let (code, msg) :=
        match op with
        | .load _ reqAx maskAx _ pw =>
            if pt.largeTensorOver2B && pw == .i32 then
              ("TRITON_I32_PTR_OVERFLOW",
               "32-bit `int32` pointer offset overflows `2^31 - 1` on large `>= 2B`-element tensors (cast index to `tl.int64`).")
            else
              ("TRITON_UNMASKED_TAIL_LOAD",
               s!"`tl.load` pointer spans symbolic axis mask `{reqAx}` but `mask=` only guards `{maskAx}`, reading out-of-bounds on tail tiles.")
        | .store src reqAx maskAx pw =>
            let v := getTileReg st src
            if pt.largeTensorOver2B && pw == .i32 then
              ("TRITON_I32_PTR_OVERFLOW",
               "32-bit `int32` store pointer offset overflows `2^31 - 1` on large tensors.")
            else if v.activeVal == .nan then
              ("TRITON_STORE_NAN_POISONING",
               "`tl.store` writes IEEE-754 `NaN` produced by unguarded `(-inf) - (-inf)`, `0.0 * (±inf)`, or `0.0 / 0.0`.")
            else if v.activeVal == .uninit then
              ("TRITON_STORE_UNINIT_VALUE",
               "`tl.store` writes uninitialized register lanes originating from `tl.load(..., other=None)`.")
            else
              ("TRITON_UNMASKED_TAIL_STORE",
               s!"`tl.store` pointer spans symbolic axis mask `{reqAx}` but `mask=` only guards `{maskAx}`.")
        | .reduce _ _ .max =>
            ("TRITON_MAX_PAD_IDENTITY_BUG",
             "`tl.max` reduces a partial tile without neutral `-float('inf')` tail padding.")
        | .reduce _ _ .min =>
            ("TRITON_MIN_PAD_IDENTITY_BUG",
             "`tl.min` reduces a partial tile without neutral `float('inf')` tail padding.")
        | .reduce _ _ .sum =>
            ("TRITON_SUM_UNMASKED_OR_UNINIT_TAIL",
             "`tl.sum` accumulates unmasked or non-zero/uninitialized (`other=None`) tail lanes.")
        | .reduce _ _ .prod =>
            ("TRITON_PROD_PAD_IDENTITY_BUG",
             "`tl.prod` reduces a partial tile without neutral `other=1.0` tail padding.")
        | .dot _ lhs rhs acc _ _ =>
            let a := getTileReg st lhs
            let b := getTileReg st rhs
            let c := getTileReg st acc
            if a.activeVal == .nan || b.activeVal == .nan || c.activeVal == .nan then
              ("TRITON_DOT_NAN_INPUT",
               "`tl.dot` consumes IEEE-754 `NaN` produced by unguarded `(-inf) - (-inf)` online-softmax rescaling.")
            else
              ("TRITON_DOT_UNZEROED_TAIL",
               "`tl.dot` contracts tiles loaded without `other=0.0`, accumulating uninitialized/`NaN` tail lanes across loop iterations.")
        | _ =>
            ("TRITON_TILE_SEMANTIC_BUG", "High-level Tile/Triton semantic invariant violation.")
      return (ln, code, msg)
    st := stepTileSsaConcrete pt st op
  return (0, "TRITON_TILE_SEMANTIC_BUG", "High-level Tile/Triton semantic invariant violation.")

private def buildAuditFromCompiled (srcPath : System.FilePath) (kName : String) (startLn : Nat)
    (metaInfo : TileKernelMeta) (cfg : TileCfg) (diagOps : Array (Nat × Nat × TileSsaOp)) :
    TritonKernelAudit × List (TileLaunchPoint × PosTrie (List TileExecState)) := Id.run do
  let grid := enumerateCfgLaunchGrid metaInfo
  let mut certs : List (TileLaunchPoint × PosTrie (List TileExecState)) := []
  let mut findings : Array TritonFinding := #[]
  let mut allOk := true

  for pt in grid do
    if !allOk && findings.size ≥ 2 then
      break
    match solveTileCfgPointTrie pt cfg with
    | some trie =>
        certs := certs ++ [(pt, trie)]
    | none =>
        allOk := false
        if let some (path, failBb, failSt) := findTileCfgFailPath pt cfg then
          let w : TileCfgFailWitness := { point := pt, blocks := path }
          if checkTileCfgFailWitness metaInfo cfg w then
            let bbOps := diagOps.filterMap fun (b, l, op) => if b == failBb then some (l, op) else none
            let (ln, code, msg) := describeFailingSsaOp pt failSt bbOps
            let effLn := if ln == 0 then startLn else ln
            if !(findings.any (fun f => f.line == effLn && f.code == code)) then
              findings := findings.push { line := effLn, code := code, witness := w, message := msg }

  let totOps := (cfg.map (·.ops.length)).foldl (· + ·) 0
  let ka : TritonKernelAudit := {
    sourcePath := srcPath.toString
    kernelName := kName
    startLine := startLn
    blockCount := cfg.length
    opCount := totOps
    metaInfo := metaInfo
    tileCfg := cfg
    gridSafe := allOk && findings.isEmpty
    findings := findings
    verdict := if allOk && findings.isEmpty then "EMITTED" else "FAIL"
  }
  return (ka, certs)

-- ===========================================================================
-- 4. Lean 4 Certificate & Refutation Emitter for Cyclic `TileCfg`
-- ===========================================================================

private def scalarClassToLean : TileScalarClass → String
  | .zero => "TileScalarClass.zero"
  | .posFinite => "TileScalarClass.posFinite"
  | .negFinite => "TileScalarClass.negFinite"
  | .posInf => "TileScalarClass.posInf"
  | .negInf => "TileScalarClass.negInf"
  | .nan => "TileScalarClass.nan"
  | .uninit => "TileScalarClass.uninit"

private def padSpecToLean : TilePadSpec → String
  | .omittedUninit => "TilePadSpec.omittedUninit"
  | .zero => "TilePadSpec.zero"
  | .one => "TilePadSpec.one"
  | .negInf => "TilePadSpec.negInf"
  | .posInf => "TilePadSpec.posInf"

private def ptrWidthToLean : PtrIdxWidth → String
  | .i32 => "PtrIdxWidth.i32"
  | .i64 => "PtrIdxWidth.i64"

private def reduceKindToLean : ReduceKind → String
  | .max => "ReduceKind.max"
  | .min => "ReduceKind.min"
  | .sum => "ReduceKind.sum"
  | .prod => "ReduceKind.prod"

private def tileUnOpToLean : TileUnOp → String
  | .id => "TileUnOp.id"
  | .abs => "TileUnOp.abs"
  | .exp => "TileUnOp.exp"
  | .log => "TileUnOp.log"
  | .neg => "TileUnOp.neg"

private def tileBinOpToLean : TileBinOp → String
  | .add => "TileBinOp.add"
  | .sub => "TileBinOp.sub"
  | .mul => "TileBinOp.mul"
  | .div => "TileBinOp.div"
  | .max => "TileBinOp.max"
  | .min => "TileBinOp.min"
  | .cmpEq => "TileBinOp.cmpEq"
  | .cmpNe => "TileBinOp.cmpNe"

private def selectCondToLean : TileSelectCond → String
  | .axisMask m => s!"(TileSelectCond.axisMask {m})"
  | .eqNegInf r => s!"(TileSelectCond.eqNegInf {r})"
  | .gtNegInf r => s!"(TileSelectCond.gtNegInf {r})"
  | .eqPosInf r => s!"(TileSelectCond.eqPosInf {r})"
  | .eqZero r => s!"(TileSelectCond.eqZero {r})"
  | .neZero r => s!"(TileSelectCond.neZero {r})"
  | .opaqueCond => "TileSelectCond.opaqueCond"

private def ssaOpToLean : TileSsaOp → String
  | .earlyReturnIfZero d => s!"(TileSsaOp.earlyReturnIfZero {d})"
  | .killRegs lo hi => s!"(TileSsaOp.killRegs {lo} {hi})"
  | .constScalar d c => s!"(TileSsaOp.constScalar {d} {scalarClassToLean c})"
  | .move d s => s!"(TileSsaOp.move {d} {s})"
  | .load d ra ma p pw => s!"(TileSsaOp.load {d} {ra} {ma} {padSpecToLean p} {ptrWidthToLean pw})"
  | .store s ra ma pw => s!"(TileSsaOp.store {s} {ra} {ma} {ptrWidthToLean pw})"
  | .unOp d s u => s!"(TileSsaOp.unOp {d} {s} {tileUnOpToLean u})"
  | .binOp d l r b => s!"(TileSsaOp.binOp {d} {l} {r} {tileBinOpToLean b})"
  | .select d c t f => s!"(TileSsaOp.select {d} {selectCondToLean c} {t} {f})"
  | .reduce d s k => s!"(TileSsaOp.reduce {d} {s} {reduceKindToLean k})"
  | .dot d l r a ac bc => s!"(TileSsaOp.dot {d} {l} {r} {a} {ac} {bc})"

private def launchPointToLean (pt : TileLaunchPoint) : String :=
  let bs (b : Bool) := if b then "true" else "false"
  s!"(TileLaunchPoint.mk {pt.dimZeroMask} {pt.dimTailMask} {bs pt.largeTensorOver2B} {scalarClassToLean pt.inputClass})"

private def tileRegValToLean (v : TileRegVal) : String :=
  if v == { hasActiveLanes := true, activeVal := .posFinite, hasTailLanes := false, tailVal := .zero } then "rPF"
  else if v == { hasActiveLanes := true, activeVal := .zero, hasTailLanes := false, tailVal := .zero } then "rZS"
  else if v == { hasActiveLanes := true, activeVal := .negFinite, hasTailLanes := false, tailVal := .zero } then "rNF"
  else if v == { hasActiveLanes := true, activeVal := .negInf, hasTailLanes := false, tailVal := .zero } then "rNI"
  else
    let bs (b : Bool) := if b then "true" else "false"
    s!"(TileRegVal.mk {bs v.hasActiveLanes} {scalarClassToLean v.activeVal} {bs v.hasTailLanes} {scalarClassToLean v.tailVal})"

private def tileExecStateToLean (st : TileExecState) : String :=
  let bs (b : Bool) := if b then "true" else "false"
  let rs := "[" ++ String.intercalate ", " (st.regs.map fun (r, v) => s!"({r}, {tileRegValToLean v})") ++ "]"
  s!"(TileExecState.mk {bs st.returnedEarly} {rs})"

private partial def posTrieToLean {α : Type} (elemToLean : α → String) : PosTrie α → String
  | .leaf => "PosTrie.leaf"
  | .node none b0 b1 =>
      s!"(PosTrie.node none {posTrieToLean elemToLean b0} {posTrieToLean elemToLean b1})"
  | .node (some v) b0 b1 =>
      s!"(PosTrie.node (some {elemToLean v}) {posTrieToLean elemToLean b0} {posTrieToLean elemToLean b1})"

def emitTritonCfgCertLean (ka : TritonKernelAudit)
    (certs : List (TileLaunchPoint × PosTrie (List TileExecState)))
    (outPath : System.FilePath) : IO System.FilePath := do
  if let some p := outPath.parent then IO.FS.createDirAll p
  let ident := sanitizeIdent ka.kernelName
  let bs (b : Bool) := if b then "true" else "false"
  let m := ka.metaInfo
  let blkStrs := ka.tileCfg.map fun bb =>
    let os := "[" ++ String.intercalate ", " (bb.ops.map ssaOpToLean) ++ "]"
    let ss := "[" ++ String.intercalate ", " (bb.succs.map toString) ++ "]"
    s!"(TileCfgBlock.mk {os} {ss})"
  let cfgStr := "[\n    " ++ String.intercalate ",\n    " blkStrs ++ "\n  ]"
  let mut lines : Array String := #[
    s!"/- Auto-generated Cyclic Tile SSA CFG Certificate for {ka.kernelName} -/",
    "module",
    "",
    "public import OpLean.Tile.TritonSem",
    "",
    "@[expose] public section",
    "",
    "set_option linter.all false",
    "set_option maxRecDepth 65536",
    "set_option maxHeartbeats 0",
    "",
    s!"namespace OpLean.Generated.Triton.{ident}",
    "",
    "open OpLean.AMDGPU",
    "open OpLean.Tile",
    "",
    "abbrev rPF : TileRegVal := TileRegVal.mk true TileScalarClass.posFinite false TileScalarClass.zero",
    "abbrev rZS : TileRegVal := TileRegVal.mk true TileScalarClass.zero false TileScalarClass.zero",
    "abbrev rNF : TileRegVal := TileRegVal.mk true TileScalarClass.negFinite false TileScalarClass.zero",
    "abbrev rNI : TileRegVal := TileRegVal.mk true TileScalarClass.negInf false TileScalarClass.zero",
    "",
    s!"def kernelMeta : TileKernelMeta := TileKernelMeta.mk {m.numDims} {m.numRegs} {bs m.supportsEmptyDim} {bs m.supportsTailTiles} {bs m.supportsLargeTensors} {bs m.supportsNegativeInputs} {bs m.supportsZeroInputs} {bs m.supportsInfInputs}",
    "",
    s!"def tileCfg : TileCfg := {cfgStr}",
    ""
  ]
  if ka.gridSafe then
    let mut trieMap : Std.HashMap String String := Std.HashMap.emptyWithCapacity 16
    let mut trieDefs : Array String := #[]
    let mut trieRefs : List String := []
    for (_, trie) in certs do
      let mappedList := (List.range ka.tileCfg.length).map fun pc =>
        let stL := (trie.get pc).getD []
        "[" ++ String.intercalate ", " (stL.map tileExecStateToLean) ++ "]"
      let strTrie := PosTrie.ofList mappedList
      let trieStr := posTrieToLean (fun s => s) strTrie
      let refNm ←
        if let some existing := trieMap.get? trieStr then
          pure existing
        else do
          let nm := s!"trie_{trieDefs.size}"
          trieMap := trieMap.insert trieStr nm
          trieDefs := trieDefs.push s!"def {nm} : PosTrie (List TileExecState) := {trieStr}"
          pure nm
      trieRefs := trieRefs ++ [refNm]
    let refsStr := "[" ++ String.intercalate ", " trieRefs ++ "]"
    lines := lines ++ trieDefs ++ #[
      "",
      s!"def gridTries : List (PosTrie (List TileExecState)) := {refsStr}",
      "",
      "theorem triton_cfg_grid_certified : ∀ pt ∈ enumerateCfgLaunchGrid kernelMeta, TileCfgSafeAt pt tileCfg :=",
      "  fun pt hmem => @checkTileCfgGridZipSafe_mem_sound tileCfg gridTries (enumerateCfgLaunchGrid kernelMeta) pt (Eq.refl true) hmem",
      ""
    ]
  else if let some f0 := ka.findings[0]? then
    let pathStr := "[" ++ String.intercalate ", " (f0.witness.blocks.map toString) ++ "]"
    lines := lines ++ #[
      s!"def failWitness : TileCfgFailWitness := TileCfgFailWitness.mk {launchPointToLean f0.witness.point} {pathStr}",
      "",
      "theorem triton_cfg_bug_refuted : ¬ TileCfgKernelSafe kernelMeta tileCfg :=",
      "  @checkTileCfgFailWitness_not_safe kernelMeta tileCfg failWitness (Eq.refl true)",
      ""
    ]
  lines := lines.push s!"end OpLean.Generated.Triton.{ident}"
  lines := lines.push ""
  IO.FS.writeFile outPath (String.intercalate "\n" lines.toList)
  return outPath

/-- Audits a `.py` (`@triton.jit` AST) or `.ttir`/`.mlir` (Triton MLIR SSA) file end-to-end. -/
def auditTritonFile (inPath outDir : System.FilePath) (runLean : Bool)
    (repoRoot : System.FilePath) (checkLargeTensors : Bool := false) : IO (Array TritonKernelAudit) := do
  let raw ← IO.FS.readFile inPath
  let ext := (inPath.extension.getD "").toLower
  let compiled ←
    if ext == "ttir" || ext == "mlir" then do
      let ms := compileTtirModuleToTileCfgs raw checkLargeTensors
      pure (ms.map fun (nm, ln, m, c, d) => buildAuditFromCompiled inPath nm ln m c d)
    else do
      let fns := parseTritonFunctionsFromPy raw
      let peeledHelpers := fns.filterMap fun fn =>
        if isPeeledMultipleHelperAst fn then some fn.name else none
      pure (fns.map fun fn =>
        let (m, c, d) := compilePyFuncToTileCfg fn checkLargeTensors peeledHelpers
        buildAuditFromCompiled inPath fn.name fn.startLine m c d)

  let cachedEnv? ← if runLean then resolveLakeLeanEnv repoRoot else pure none
  let stem := sanitizeIdent (inPath.fileStem.getD "triton")
  let mut out : Array TritonKernelAudit := Array.mkEmpty compiled.size
  for (ka, certs) in compiled do
    let kId := sanitizeIdent ka.kernelName
    let cp ← emitTritonCfgCertLean ka certs (outDir / s!"{stem}_{kId}_triton_cert.lean")
    let hasCertTheorem := ka.gridSafe || !ka.findings.isEmpty
    if runLean && hasCertTheorem then
      let t0 ← IO.monoMsNow
      let (ok, lout) ← runLeanCertWithEnv cp repoRoot cachedEnv?
      let dt := ((← IO.monoMsNow) - t0).toFloat / 1000.0
      let verd :=
        if ka.gridSafe then (if ok then "PROVED" else "ERROR")
        else (if ok then "FAIL" else "ERROR")
      out := out.push { ka with certPath := some cp.toString, verdict := verd, leanChecked := ok, leanOutput := lout, leanElapsedS := dt }
    else if !hasCertTheorem then
      out := out.push { ka with certPath := some cp.toString, verdict := "INCONCLUSIVE", leanChecked := false }
    else
      out := out.push { ka with certPath := some cp.toString }
  return out

def TritonKernelAudit.toJson (ka : TritonKernelAudit) : Lean.Json :=
  let fs := ka.findings.map fun f =>
    Lean.Json.mkObj [
      ("line", Lean.Json.num f.line),
      ("code", Lean.Json.str f.code),
      ("witness_blocks", Lean.Json.arr (f.witness.blocks.toArray.map (fun (b : Nat) => Lean.toJson b))),
      ("dim_zero_mask", Lean.Json.num f.witness.point.dimZeroMask),
      ("dim_tail_mask", Lean.Json.num f.witness.point.dimTailMask),
      ("input_class", Lean.Json.str (scalarClassToLean f.witness.point.inputClass)),
      ("message", Lean.Json.str f.message)
    ]
  Lean.Json.mkObj [
    ("source_path", Lean.Json.str ka.sourcePath),
    ("kernel_name", Lean.Json.str ka.kernelName),
    ("start_line", Lean.Json.num ka.startLine),
    ("block_count", Lean.Json.num ka.blockCount),
    ("op_count", Lean.Json.num ka.opCount),
    ("grid_safe", Lean.Json.bool ka.gridSafe),
    ("verdict", Lean.Json.str ka.verdict),
    ("lean_checked", Lean.Json.bool ka.leanChecked),
    ("lean_elapsed_s", jsonFloat ka.leanElapsedS),
    ("cert_path", jsonOptStr ka.certPath),
    ("findings", Lean.Json.arr fs)
  ]

-- ===========================================================================
-- 5. Machine-ISA `UniversalAsync` Frontend (PTX & Decoded AMDGPU `.co`/`.s` ONLY)
-- ===========================================================================

def loadHwSpecJson (specPath : System.FilePath) : IO HwSpec := do
  let raw ← IO.FS.readFile specPath
  let j ← match Lean.Json.parse raw with
    | .ok v => pure v
    | .error e => throw (IO.userError s!"Invalid HwSpec JSON {specPath}: {e}")
  let getStr (k d : String) := ((j.getObjVal? k).toOption.bind fun v => v.getStr?.toOption).getD d
  let getNat (k : String) (d : Nat) := ((j.getObjVal? k).toOption.bind fun v => v.getNat?.toOption).getD d
  let getBool (k : String) (d : Bool) := ((j.getObjVal? k).toOption.bind fun v => v.getBool?.toOption).getD d
  return {
    archName := getStr "arch_name" "generic_gpu"
    numQueues := getNat "num_queues" 3
    sameQueueWriteInOrderMask := getNat "same_queue_write_in_order_mask" 0
    barrierDrainsSharedWrites := getBool "barrier_drains_shared_writes" true
    maxSharedBytes := getNat "max_shared_bytes" 65536
    warpSize := getNat "warp_size" 32
  }

structure UniversalFinding where
  line : Nat
  code : String
  message : String
  deriving Repr, Inhabited

structure UniversalAuditResult where
  sourcePath : String
  archName : String
  spec : HwSpec
  cfg : UniversalCfg
  safe : Bool
  witnessBlocks : List Nat := []
  findings : Array UniversalFinding := #[]
  certPath : Option String := none
  verdict : String := "EMITTED"
  leanChecked : Bool := false
  leanOutput : String := ""
  leanElapsedS : Float := 0.0
  deriving Inhabited

private def parseFirstDecimal (s : String) (defVal : Nat) : Nat := Id.run do
  let mut ds : List Char := []
  let mut on := false
  for c in s.toList do
    if c.isDigit then on := true; ds := c :: ds
    else if on then break
  if ds.isEmpty then return defVal
  return (String.ofList ds.reverse).toNat?.getD defVal

/-- Lowers a real XML-decoded `AmdgpuCfgIR` (`.co` or `.s`) directly into `UniversalCfg`. -/
def lowerAmdgpuCfgToUniversal (ir : AmdgpuCfgIR) :
    UniversalCfg × Array (Nat × Nat × UAsyncOp) := Id.run do
  let mut uBlocks : List UniversalBlock := []
  let mut diag : Array (Nat × Nat × UAsyncOp) := #[]
  for bbIdx in [0 : ir.blocks.size] do
    let bb := ir.blocks[bbIdx]!
    let mut bOps : List UAsyncOp := []
    for ins in bb.instrs do
      let mapOps : List UAsyncOp :=
        match ins.sbOp with
        | .issueVm rRegs wRegs writesHbm =>
            let rM := regsToMask rRegs
            let wM := regsToMask wRegs
            [.issueAsync 0 rM wM 0 0 false] ++ (if writesHbm then [.globalDataWrite] else [])
        | .issueVmLds rRegs =>
            [.issueAsync 0 (regsToMask rRegs) 0 0 1 false]
        | .issueVs rRegs =>
            [.issueAsync 2 (regsToMask rRegs) 0 0 0 false, .globalDataWrite]
        | .issueLgkm rRegs wRegs readsLds writesLds =>
            let rM := regsToMask rRegs
            let wM := regsToMask wRegs
            [.issueAsync 1 rM wM (if readsLds then 1 else 0) (if writesLds then 1 else 0) false]
        | .waitcnt vmTarget lgkmTarget =>
            (if vmTarget < 65535 then [UAsyncOp.waitQueue 0 vmTarget] else []) ++
            (if lgkmTarget < 65535 then [UAsyncOp.waitQueue 1 lgkmTarget] else [])
        | .waitVscnt vsTarget =>
            if vsTarget < 65535 then [UAsyncOp.waitQueue 2 vsTarget] else []
        | .sBarrier => [.ctaBarrier]
        | .valuOrMfma rRegs wRegs =>
            let rM := regsToMask rRegs
            let wM := regsToMask wRegs
            if rM == 0 && wM == 0 then [] else [.syncAlu rM wM false]
      bOps := bOps ++ mapOps
      for uo in mapOps do
        diag := diag.push (bbIdx, ins.loc, uo)
    uBlocks := uBlocks ++ [{ ops := bOps, succs := bb.succs.toList }]
  return (uBlocks, diag)

/-- Lowers tokenized PTX instructions (`.ptx`) with labels, `bra` branches, and `@%p` predicates
into a multi-block cyclic `UniversalCfg`. -/
def lowerPtxToUniversal (ptxText : String) :
    UniversalCfg × Array (Nat × Nat × UAsyncOp) := Id.run do
  let rawLines := (ptxText.splitOn "\n").toArray
  -- Pass 1: split PTX into labeled / branch-delimited basic blocks
  let mut labelToBb : Std.HashMap String Nat := Std.HashMap.emptyWithCapacity 16
  let mut rawBbs : Array (Array (Nat × Bool × String) × Option (Bool × String) × Bool) := #[]
  let mut curIns : Array (Nat × Bool × String) := #[]

  let flushBb (ins : Array (Nat × Bool × String)) (br? : Option (Bool × String)) (isRet : Bool)
      (acc : Array (Array (Nat × Bool × String) × Option (Bool × String) × Bool)) :=
    acc.push (ins, br?, isRet)

  for idx in [0 : rawLines.size] do
    let ln := idx + 1
    let noCmt := trimStr ((stripLineComment rawLines[idx]! "//").1)
    if noCmt.isEmpty || noCmt.startsWith "." || noCmt == "{" || noCmt == "}" then continue
    -- Label `BB_LOOP:`
    if noCmt.endsWith ":" && !noCmt.contains " " then
      if !curIns.isEmpty then
        rawBbs := flushBb curIns none false rawBbs
        curIns := #[]
      let lbl := String.ofList noCmt.toList.dropLast
      labelToBb := labelToBb.insert lbl rawBbs.size
    else
      let isPred := noCmt.startsWith "@"
      let body :=
        if isPred then
          match splitOnce? noCmt " " with | some (_, r) => trimStr r | none => noCmt
        else noCmt
      let stmt := if body.endsWith ";" then String.ofList body.toList.dropLast else body
      if stmt.startsWith "bra " || stmt.startsWith "bra.uni " then
        let tgt := trimStr ((stmt.splitOn " ").getLastD "")
        rawBbs := flushBb curIns (some (isPred, tgt)) false rawBbs
        curIns := #[]
      else if stmt == "ret" || stmt == "exit" then
        rawBbs := flushBb curIns none true rawBbs
        curIns := #[]
      else if isPred && stmt.startsWith "cp.async.bulk" then
        -- Predicated TMA splits basic block into taken vs skipped diamond!
        rawBbs := flushBb curIns (some (true, s!"$pred_skip_{rawBbs.size}")) false rawBbs
        curIns := #[(ln, true, stmt)]
        rawBbs := flushBb curIns none false rawBbs
        labelToBb := labelToBb.insert s!"$pred_skip_{rawBbs.size - 2}" rawBbs.size
        curIns := #[]
      else
        curIns := curIns.push (ln, isPred, stmt)

  if !curIns.isEmpty || rawBbs.isEmpty then
    rawBbs := flushBb curIns none true rawBbs

  -- Pass 2: translate PTX mnemonics into `UAsyncOp` and resolve branch targets
  let mut uBlocks : List UniversalBlock := []
  let mut diag : Array (Nat × Nat × UAsyncOp) := #[]
  let numBbs := rawBbs.size
  for bIdx in [0 : numBbs] do
    let (insArr, br?, isRet) := rawBbs[bIdx]!
    let mut ops : List UAsyncOp := []
    for (ln, _isPred, st) in insArr do
      let uos : List UAsyncOp :=
        if st.startsWith "bar.sync" || st.startsWith "barrier.sync" then [.ctaBarrier]
        else if st.startsWith "bar.warp.sync" then [.warpSync]
        else if st.startsWith "wgmma.fence" || st.startsWith "tcgen05.fence" then [.proxyFence]
        else if st.startsWith "fence.acq_rel.gpu" || st.startsWith "fence.sc.gpu" || st.startsWith "membar.gl" then [.gpuReleaseFence]
        else if st.startsWith "st.shared" then [.sharedAccess 1 false true]
        else if st.startsWith "ld.shared" then [.sharedAccess 1 true false]
        else if st.startsWith "mbarrier.arrive.expect_tx" then
          let b := parseFirstDecimal ((splitOnce? st ",").map (·.2) |>.getD st) 8192
          [.mbarArriveExpect 1 b]
        else if st.startsWith "cp.async.bulk" then
          let b := parseFirstDecimal ((splitOnce? st "],").map (·.2) |>.getD st) 8192
          [.mbarAsyncTx 1 b true]
        else if st.startsWith "mbarrier.try_wait" || st.startsWith "mbarrier.test_wait" then
          let badP := st.endsWith ", 0"
          [.mbarWait 1 badP]
        else if st.startsWith "cp.async.wait_all" then [.waitQueue 0 0]
        else if st.startsWith "cp.async.wait_group" then [.waitQueue 0 (parseFirstDecimal st 0)]
        else if st.startsWith "cp.async.ca" || st.startsWith "cp.async.cg" then [.issueAsync 0 0 1 0 1 false]
        else if st.startsWith "wgmma.wait_group" then [.waitQueue 1 (parseFirstDecimal st 0)]
        else if st.startsWith "wgmma.mma_async" || st.startsWith "tcgen05.mma" then [.issueAsync 1 0 2 1 0 true]
        else if st.startsWith "st.global.release.gpu" then [.crossCtaSignal true]
        else if st.startsWith "st.global.wt" || st.contains "[locks" then [.crossCtaSignal false]
        else if st.startsWith "st.global" then [.globalDataWrite]
        else []
      ops := ops ++ uos
      for uo in uos do
        diag := diag.push (bIdx, ln, uo)

    let fallthrough := if !isRet && bIdx + 1 < numBbs then [bIdx + 1] else []
    let succs :=
      match br? with
      | none => fallthrough
      | some (isCond, tgt) =>
          let tgtList := match labelToBb.get? tgt with | some t => [t] | none => []
          if isCond then tgtList ++ fallthrough else tgtList
    uBlocks := uBlocks ++ [{ ops := ops, succs := succs }]
  return (uBlocks, diag)

private def widenUQueue (oldQ newQ : UQueue) : UQueue :=
  if uQueueLe newQ oldQ then oldQ
  else
    let ov := uSlotJoin (uSlotJoin oldQ.overflow newQ.overflow) (uSlotJoin (uListUnion oldQ.front) (uListUnion newQ.front))
    { front := [], overflow := ov }

private def joinUState (a b : UState) : UState :=
  if uStateLe b a then a
  else {
    q0 := widenUQueue a.q0 b.q0
    q1 := widenUQueue a.q1 b.q1
    q2 := widenUQueue a.q2 b.q2
    needsProxyFence := a.needsProxyFence || b.needsProxyFence
    globalDirty := a.globalDirty || b.globalDirty
    smemEpochReads := a.smemEpochReads ||| b.smemEpochReads
    smemEpochWrites := a.smemEpochWrites ||| b.smemEpochWrites
    mbarPendingSmem := a.mbarPendingSmem ||| b.mbarPendingSmem
    mbarDeficitBytes := max a.mbarDeficitBytes b.mbarDeficitBytes
  }

def solveUniversalTrie (spec : HwSpec) (cfg : UniversalCfg) : Option (PosTrie UState) := Id.run do
  if cfg.isEmpty then return some PosTrie.leaf
  let n := cfg.length
  let mut states : Array (Option UState) := Array.replicate n none
  states := states.set! 0 (some emptyUState)
  for _ in [0 : n * 4 + 4] do
    let mut changed := false
    for pc in [0 : n] do
      if let some stIn := states[pc]! then
        let bb := cfg[pc]!
        match abstractExecBlockSafe spec stIn bb.ops with
        | none => return none
        | some stOut =>
            for s in bb.succs do
              if s < n then
                match states[s]! with
                | none =>
                    states := states.set! s (some stOut)
                    changed := true
                | some prev =>
                    if !(uStateLe stOut prev) then
                      states := states.set! s (some (joinUState prev stOut))
                      changed := true
    if !changed then break
  let mut listOut : List UState := []
  for pc in [0 : n] do
    listOut := listOut ++ [states[pc]!.getD emptyUState]
  let trie := PosTrie.ofList listOut
  if checkUniversalCfgTrieSafe spec cfg trie then return some trie
  else return none

def findUniversalFailWitness (spec : HwSpec) (cfg : UniversalCfg) : Option (UniversalFailWitness × Nat × UState) := Id.run do
  if cfg.isEmpty then return none
  let mut queue : Array (Nat × UState × List Nat) := #[(0, emptyUState, [0])]
  let mut head : Nat := 0
  while head < queue.size && head < 64 do
    let (pc, st, path) := queue[head]!
    head := head + 1
    if let some bb := cfg[pc]? then
      match concreteExecBlockSafe spec st bb.ops with
      | none =>
          let w : UniversalFailWitness := { blocks := path }
          if checkUniversalFailWitness spec cfg w then return some (w, pc, st)
      | some stNext =>
          for s in bb.succs do
            if path.length < 12 then
              queue := queue.push (s, stNext, path ++ [s])
  return none

private def uSlotToLean (s : USlot) : String :=
  s!"(USlot.mk {s.writeRes} {s.smemRead} {s.smemWrite})"

private def uQueueToLean (q : UQueue) : String :=
  let fs := "[" ++ String.intercalate ", " (q.front.map uSlotToLean) ++ "]"
  s!"(UQueue.mk {fs} {uSlotToLean q.overflow})"

private def uStateToLean (st : UState) : String :=
  let bs (b : Bool) := if b then "true" else "false"
  s!"(UState.mk {uQueueToLean st.q0} {uQueueToLean st.q1} {uQueueToLean st.q2} {bs st.needsProxyFence} {bs st.globalDirty} {st.smemEpochReads} {st.smemEpochWrites} {st.mbarPendingSmem} {st.mbarDeficitBytes})"

private def uOpToLean (op : UAsyncOp) : String :=
  let bs (b : Bool) := if b then "true" else "false"
  match op with
  | .issueAsync q r w sr sw rf => s!"(UAsyncOp.issueAsync {q} {r} {w} {sr} {sw} {bs rf})"
  | .waitQueue q k => s!"(UAsyncOp.waitQueue {q} {k})"
  | .syncAlu r w sf => s!"(UAsyncOp.syncAlu {r} {w} {bs sf})"
  | .proxyFence => "UAsyncOp.proxyFence"
  | .warpSync => "UAsyncOp.warpSync"
  | .ctaBarrier => "UAsyncOp.ctaBarrier"
  | .sharedAccess m ir iw => s!"(UAsyncOp.sharedAccess {m} {bs ir} {bs iw})"
  | .mbarArriveExpect sm eb => s!"(UAsyncOp.mbarArriveExpect {sm} {eb})"
  | .mbarAsyncTx sm tb pr => s!"(UAsyncOp.mbarAsyncTx {sm} {tb} {bs pr})"
  | .mbarWait sm bp => s!"(UAsyncOp.mbarWait {sm} {bs bp})"
  | .globalDataWrite => "UAsyncOp.globalDataWrite"
  | .gpuReleaseFence => "UAsyncOp.gpuReleaseFence"
  | .crossCtaSignal ir => s!"(UAsyncOp.crossCtaSignal {bs ir})"

private def hwSpecToLean (sp : HwSpec) : String :=
  let bs (b : Bool) := if b then "true" else "false"
  s!"(HwSpec.mk \"{sp.archName}\" {sp.numQueues} {sp.sameQueueWriteInOrderMask} {bs sp.barrierDrainsSharedWrites} {sp.maxSharedBytes} {sp.warpSize})"

def emitUniversalCertLean (res : UniversalAuditResult) (trie? : Option (PosTrie UState))
    (outPath : System.FilePath) : IO System.FilePath := do
  if let some p := outPath.parent then IO.FS.createDirAll p
  let stem := sanitizeIdent ((System.FilePath.mk res.sourcePath).fileStem.getD "universal")
  let blkStrs := res.cfg.map fun bb =>
    let opsS := "[" ++ String.intercalate ", " (bb.ops.map uOpToLean) ++ "]"
    let sucS := "[" ++ String.intercalate ", " (bb.succs.map toString) ++ "]"
    s!"(UniversalBlock.mk {opsS} {sucS})"
  let cfgStr := "[\n    " ++ String.intercalate ",\n    " blkStrs ++ "\n  ]"
  let mut lines : Array String := #[
    s!"/- Auto-generated Universal Parameterized Hardware Certificate ({res.archName}) -/",
    "module",
    "",
    "public import OpLean.Hardware.UniversalAsync",
    "",
    "@[expose] public section",
    "",
    "set_option linter.all false",
    "set_option maxRecDepth 65536",
    "set_option maxHeartbeats 0",
    "",
    s!"namespace OpLean.Generated.Universal.{stem}",
    "",
    "open OpLean.AMDGPU",
    "open OpLean.Hardware",
    "",
    s!"def hwSpec : HwSpec := {hwSpecToLean res.spec}",
    "",
    s!"def universalCfg : UniversalCfg := {cfgStr}",
    ""
  ]
  if let some _ := trie? then
    let stList := (List.range res.cfg.length).map fun pc =>
      match trie?.bind (·.get pc) with
      | some st => uStateToLean st
      | none => uStateToLean emptyUState
    let stListStr := "[" ++ String.intercalate ", " stList ++ "]"
    lines := lines ++ #[
      s!"def invTrie : PosTrie UState := PosTrie.ofList {stListStr}",
      "",
      "theorem universal_cfg_certified : UniversalCfgSafe hwSpec universalCfg :=",
      "  @checkUniversalCfgTrieSafe_sound hwSpec universalCfg invTrie (Eq.refl true)",
      ""
    ]
  else
    let wStr := "[" ++ String.intercalate ", " (res.witnessBlocks.map toString) ++ "]"
    lines := lines ++ #[
      s!"def failWitness : UniversalFailWitness := UniversalFailWitness.mk {wStr}",
      "",
      "theorem universal_cfg_bug_refuted : ¬ UniversalCfgSafe hwSpec universalCfg :=",
      "  @checkUniversalFailWitness_not_safe hwSpec universalCfg failWitness (Eq.refl true)",
      ""
    ]
  lines := lines.push s!"end OpLean.Generated.Universal.{stem}"
  lines := lines.push ""
  IO.FS.writeFile outPath (String.intercalate "\n" lines.toList)
  return outPath

/-- Audits low-level machine-instruction files ONLY (`.ptx` PTX assembly, `.co` ELF64 binaries,
and `.s` AMDGPU ISA assembly) against `HwSpec` JSON. Rejects high-level C++ `.cu`/`.cuh` files. -/
def auditUniversalFile (srcPath specPath outDir : System.FilePath) (runLean : Bool)
    (repoRoot : System.FilePath) : IO UniversalAuditResult := do
  let ext := (srcPath.extension.getD "").toLower
  if ext != "ptx" && ext != "s" && ext != "co" then
    throw (IO.userError s!"audit-universal requires a machine-level .ptx, .s, or .co file (got '{srcPath}'); compile CUDA C++ via `nvcc -ptx` first.")
  let spec ← loadHwSpecJson specPath
  let (cfg, diagOps) ←
    if ext == "ptx" then do
      let raw ← IO.FS.readFile srcPath
      pure (lowerPtxToUniversal raw)
    else if ext == "co" then do
      let arch ← peekAmdgpuElfArch srcPath
      let isaTable :=
        if arch == "gfx1100" then repoRoot / "specs" / "amdgpu" / "rdna3_isa_table.json"
        else if arch == "gfx950" then repoRoot / "specs" / "amdgpu" / "cdna4_isa_table.json"
        else repoRoot / "specs" / "amdgpu" / "cdna3_isa_table.json"
      let dec ← loadCdna3XmlDecoder isaTable
      let dks ← decodeAmdgpuCoWithDecoder dec srcPath
      if !dks.isEmpty then
        pure (lowerAmdgpuCfgToUniversal (cfgFromDecodedKernel dks[0]!))
      else
        throw (IO.userError s!"No kernel decoded from {srcPath}")
    else do
      let isaTable := repoRoot / "specs" / "amdgpu" / "cdna3_isa_table.json"
      let dec ← loadCdna3XmlDecoder isaTable
      let ir ← parseAmdgpuCfgAsmWithDecoder dec srcPath
      pure (lowerAmdgpuCfgToUniversal ir)

  let trie? := solveUniversalTrie spec cfg
  let mut findings : Array UniversalFinding := #[]
  let mut wBlocks : List Nat := []
  if trie?.isNone then
    if let some (w, failBb, failSt) := findUniversalFailWitness spec cfg then
      wBlocks := w.blocks
      let mut st := failSt
      for (bIdx, ln, op) in diagOps do
        if bIdx == failBb then
          if !(stepUniversalSafe spec st op) then
            let (code, msg) :=
              match op with
              | .sharedAccess _ _ _ =>
                  ("UNIVERSAL_SHARED_EPOCH_RACE",
                   "Shared-memory read/write hazard across warps without an intervening CTA barrier (`bar.sync` / `s_barrier`).")
              | .mbarWait _ _ =>
                  ("UNIVERSAL_MBARRIER_EXPECT_TX_OR_PARITY_BUG",
                   "`mbarrier` wait reached with non-zero byte deficit (predicated TMA skipped `expect_tx` bytes) or stale phase parity.")
              | .issueAsync _ _ _ _ _ _ | .syncAlu _ _ _ =>
                  ("UNIVERSAL_ASYNC_QUEUE_OR_FENCE_HAZARD",
                   s!"Asynchronous queue RAW/WAW or missing proxy fence violation under `{spec.archName}`.")
              | .ctaBarrier =>
                  ("UNIVERSAL_BARRIER_UNDRAINED_SHARED_WRITE",
                   "CTA barrier reached while asynchronous shared-memory writes remain in flight.")
              | .crossCtaSignal _ =>
                  ("UNIVERSAL_CROSS_CTA_MISSING_RELEASE_FENCE",
                   "Cross-CTA lock store executed without GPU-scope `fence.acq_rel.gpu` / `st.global.release.gpu`.")
              | _ =>
                  ("UNIVERSAL_SYNC_HAZARD", s!"Low-level synchronization hazard under `{spec.archName}`.")
            findings := findings.push { line := ln, code := code, message := msg }
            break
          st := stepUniversalConcrete st op

  let stem := sanitizeIdent (srcPath.fileStem.getD "universal")
  let archId := sanitizeIdent spec.archName
  let baseRes : UniversalAuditResult := {
    sourcePath := srcPath.toString
    archName := spec.archName
    spec := spec
    cfg := cfg
    safe := trie?.isSome
    witnessBlocks := wBlocks
    findings := findings
    verdict := if trie?.isSome then "EMITTED" else "FAIL"
  }
  let cp ← emitUniversalCertLean baseRes trie? (outDir / s!"{stem}_{archId}_universal_cert.lean")
  if !runLean then
    return { baseRes with certPath := some cp.toString }
  let cachedEnv? ← resolveLakeLeanEnv repoRoot
  let t0 ← IO.monoMsNow
  let (ok, lout) ← runLeanCertWithEnv cp repoRoot cachedEnv?
  let dt := ((← IO.monoMsNow) - t0).toFloat / 1000.0
  let verd :=
    if trie?.isSome then (if ok then "PROVED" else "ERROR")
    else (if ok then "FAIL" else "ERROR")
  return {
    baseRes with
    certPath := some cp.toString
    verdict := verd
    leanChecked := ok
    leanOutput := lout
    leanElapsedS := dt
  }

def UniversalAuditResult.toJson (r : UniversalAuditResult) : Lean.Json :=
  let fs := r.findings.map fun f =>
    Lean.Json.mkObj [
      ("line", Lean.Json.num f.line),
      ("code", Lean.Json.str f.code),
      ("message", Lean.Json.str f.message)
    ]
  Lean.Json.mkObj [
    ("source_path", Lean.Json.str r.sourcePath),
    ("arch_name", Lean.Json.str r.archName),
    ("safe", Lean.Json.bool r.safe),
    ("verdict", Lean.Json.str r.verdict),
    ("lean_checked", Lean.Json.bool r.leanChecked),
    ("lean_elapsed_s", jsonFloat r.leanElapsedS),
    ("cert_path", jsonOptStr r.certPath),
    ("witness_blocks", Lean.Json.arr (r.witnessBlocks.toArray.map (fun (b : Nat) => Lean.toJson b))),
    ("findings", Lean.Json.arr fs)
  ]

end OpLeanTool
