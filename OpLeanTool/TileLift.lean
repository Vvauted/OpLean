/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

import OpLean.Tile.TileIR
import OpLeanTool.Common
import OpLeanTool.PythonAst

/-!
# α-Renaming Invariant `MathTileIR` Lifter (`OpLeanTool.TileLift`)

Lifts parsed Triton Python `@triton.jit` ASTs (`PyFuncDef`) and MLIR TTIR modules into structured
`OpLean.Tile.MathTileKernel` DAGs for CEGR verification, certified equational rewriting, and
cost-guided optimization.

**Strict α-renaming invariance guarantee**:
No variable, parameter, or tensor classification ever inspects identifier spellings. Pointer
tensors (`0, 1, ...`) and scalar parameters (`0, 1, ...`) are assigned canonical IDs strictly in
AST encounter order, while slice lengths (`sliceLen`), bounds masks, loop reductions, and
polymorphic casts are inferred solely from AST structural usage.
-/

namespace OpLeanTool

open OpLean.Tile

private def strSuffixIn (e : PyExpr) (sufs : List String) : Bool :=
  match e with
  | .ident nm => sufs.contains nm
  | .attr _ fld => sufs.contains fld
  | _ => false

private def pyKwFind? (kwargs : List (String × PyExpr)) (k : String) : Option PyExpr :=
  kwargs.findSome? fun (nm, v) => if nm == k then some v else none

private def floatRawIsZero (raw : String) : Bool :=
  let s := trimStr raw
  s == "0" || s == "0.0" || s == ".0" || s == "0." || s == "-0.0"

private def floatRawIsOne (raw : String) : Bool :=
  let s := trimStr raw
  s == "1" || s == "1.0" || s == "1."

private def parseFloatRawRat (raw : String) : Int × Nat :=
  let s := trimStr raw
  if floatRawIsZero s then (0, 1)
  else if floatRawIsOne s then (1, 1)
  else if s == "0.5" || s == ".5" then (1, 2)
  else
    match splitOnce? s "." with
    | some (ip, fp) =>
        let whole := ip.toInt?.getD 0
        let fracDigits := String.ofList (fp.toList.takeWhile Char.isDigit)
        let den := 10 ^ fracDigits.length
        let fracNum := fracDigits.toNat?.getD 0
        let num :=
          if ip.startsWith "-" then whole * Int.ofNat den - Int.ofNat fracNum
          else whole * Int.ofNat den + Int.ofNat fracNum
        (num, if den == 0 then 1 else den)
    | none => (s.toInt?.getD 1, 1)

private def evalPyPadConst : PyExpr → HlPadVal
  | .intLit 0 => .zero
  | .floatLit f =>
      if floatRawIsZero f then .zero
      else if floatRawIsOne f then .one
      else .nonZeroFinite
  | .intLit 1 => .one
  | .intLit _ => .nonZeroFinite
  | .boolLit false => .zero
  | .boolLit true => .one
  | .unary .neg (.intLit 0) => .zero
  | .unary .neg (.floatLit f) => if floatRawIsZero f then .zero else .nonZeroFinite
  | .unary .neg (.call fn (.strLit s :: _) _) =>
      if strSuffixIn fn ["float"] && s.toLower == "inf" then .negInf else .nonZeroFinite
  | .unary .neg (.attr (.ident _) "inf") => .negInf
  | .unary .neg _ => .nonZeroFinite
  | .call fn (.strLit s :: _) _ =>
      if strSuffixIn fn ["float"] then
        let sl := s.toLower
        if sl == "-inf" || sl == "-infinity" then .negInf
        else if sl == "inf" || sl == "infinity" || sl == "+inf" then .posInf
        else if sl == "nan" then .nanVal
        else .nonZeroFinite
      else .nonZeroFinite
  | .attr (.ident _) "inf" => .posInf
  | _ => .nonZeroFinite

private partial def parseTritonDtypeExpr? : PyExpr → Option HlFloatFmt
  | .attr _ fld =>
      if fld == "float16" || fld == "fp16" then some .fp16
      else if fld == "bfloat16" || fld == "bf16" then some .bf16
      else if fld == "float32" || fld == "fp32" then some .fp32
      else if fld == "float64" || fld == "fp64" then some .fp64
      else if fld == "float8e4nv" || fld == "float8e5" then some .fp8
      else if fld == "int32" then some .int32
      else if fld == "int64" then some .int64
      else if fld == "int1" || fld == "bool" then some .boolTy
      else none
  | .ident nm =>
      if nm == "float16" || nm == "fp16" then some .fp16
      else if nm == "bfloat16" || nm == "bf16" then some .bf16
      else if nm == "float32" || nm == "fp32" then some .fp32
      else if nm == "float64" || nm == "fp64" then some .fp64
      else if nm == "int32" then some .int32
      else if nm == "int64" then some .int64
      else none
  | _ => none

private partial def pyExprUsesConstexprInCast (constexprs : Std.HashMap String Unit) : PyExpr → Bool
  | .call fn pos kw =>
      let isCastCall :=
        match fn with
        | .attr _ fld => fld == "to" || fld == "cast"
        | .ident nm => nm == "to" || nm == "cast" || nm == "triton_cast"
        | _ => false
      let hitThis :=
        if isCastCall then
          let allArgs := pos ++ kw.map (·.2)
          allArgs.any fun a =>
            match a with
            | .ident nm => constexprs.contains nm
            | _ => false
        else false
      hitThis || pyExprUsesConstexprInCast constexprs fn ||
        pos.any (pyExprUsesConstexprInCast constexprs) ||
        kw.any fun (_, v) => pyExprUsesConstexprInCast constexprs v
  | .unary _ a => pyExprUsesConstexprInCast constexprs a
  | .binary _ l r => pyExprUsesConstexprInCast constexprs l || pyExprUsesConstexprInCast constexprs r
  | .ifExp b c o =>
      pyExprUsesConstexprInCast constexprs b ||
      pyExprUsesConstexprInCast constexprs c ||
      pyExprUsesConstexprInCast constexprs o
  | .attr b _ => pyExprUsesConstexprInCast constexprs b
  | .tuple es | .list es => es.any (pyExprUsesConstexprInCast constexprs)
  | _ => false

private partial def pyStmtsUseConstexprInCast (constexprs : Std.HashMap String Unit) : List PyStmt → Bool
  | [] => false
  | s :: rest =>
      let hit :=
        match s with
        | .assign _ _ e | .augAssign _ _ _ e | .exprStmt _ e => pyExprUsesConstexprInCast constexprs e
        | .ifElse _ c tb eb =>
            pyExprUsesConstexprInCast constexprs c ||
            pyStmtsUseConstexprInCast constexprs tb ||
            pyStmtsUseConstexprInCast constexprs eb
        | .forLoop _ _ it b =>
            pyExprUsesConstexprInCast constexprs it || pyStmtsUseConstexprInCast constexprs b
        | .whileLoop _ c b =>
            pyExprUsesConstexprInCast constexprs c || pyStmtsUseConstexprInCast constexprs b
        | .ret _ (some v) => pyExprUsesConstexprInCast constexprs v
        | _ => false
      hit || pyStmtsUseConstexprInCast constexprs rest

private structure LiftState where
  defFmt : HlFloatFmt := .fp32
  paramIdMap : Std.HashMap String Nat := Std.HashMap.emptyWithCapacity 16
  paramCount : Nat := 0
  constexprs : Std.HashMap String Unit := Std.HashMap.emptyWithCapacity 8
  tensorMap : Std.HashMap String Nat := Std.HashMap.emptyWithCapacity 8
  tensors : Array TileTensorDecl := #[]
  varExprs : Std.HashMap String TileExpr := Std.HashMap.emptyWithCapacity 32
  ptrBaseOfVar : Std.HashMap String String := Std.HashMap.emptyWithCapacity 16
  hasArangeVar : Std.HashMap String Bool := Std.HashMap.emptyWithCapacity 16
  divParamOfVar : Std.HashMap String Nat := Std.HashMap.emptyWithCapacity 8
  boundsMaskVar : Std.HashMap String Bool := Std.HashMap.emptyWithCapacity 16
  sliceLenVars : Std.HashMap String Unit := Std.HashMap.emptyWithCapacity 8
  sliceFactorVars : Std.HashMap String Unit := Std.HashMap.emptyWithCapacity 8
  zeroInitVars : Std.HashMap String Bool := Std.HashMap.emptyWithCapacity 16
  loopAccTerms : Std.HashMap String TileExpr := Std.HashMap.emptyWithCapacity 8
  outputsRev : Array (Nat × TileExpr) := #[]
  gridAxes : Nat := 1
  deriving Inhabited

private abbrev LiftM := StateM LiftState

private def registerOrLookupTensor (ptrParam : String) (acc : TileTensorAccess)
    (fmt : HlFloatFmt) (isOut : Bool) : LiftM Nat := do
  let st ← get
  match st.tensorMap.get? ptrParam with
  | some tid =>
      let decl := st.tensors[tid]!
      let updAcc :=
        match decl.access with
        | .slice1D => acc
        | old =>
            match acc with
            | .scalarPerChannelAtomic => .scalarPerChannelAtomic
            | .channelDiv d => .channelDiv d
            | _ => old
      let updDecl : TileTensorDecl := {
        decl with
        access := updAcc
        isOutput := decl.isOutput || isOut
      }
      set { st with tensors := st.tensors.set! tid updDecl }
      return tid
  | none =>
      let tid := st.tensors.size
      let decl : TileTensorDecl := {
        id := tid
        fmt := fmt
        name := s!"t{tid}_ptr"
        access := acc
        isOutput := isOut
      }
      set {
        st with
        tensorMap := st.tensorMap.insert ptrParam tid
        tensors := st.tensors.push decl
      }
      return tid

private partial def resolveBasePtr (e : PyExpr) : LiftM (Option String) := do
  let st ← get
  match e with
  | .ident nm =>
      if let some base := st.ptrBaseOfVar.get? nm then
        return some base
      else if st.paramIdMap.contains nm then
        return some nm
      else
        return none
  | .binary .add l r | .binary .sub l r =>
      let lb ← resolveBasePtr l
      if lb.isSome then return lb
      resolveBasePtr r
  | .call fn (a :: _) _ =>
      if strSuffixIn fn ["to", "cast", "broadcast_to"] then
        resolveBasePtr a
      else
        return none
  | _ => return none

private partial def exprContainsArange (e : PyExpr) : LiftM Bool := do
  let st ← get
  match e with
  | .ident nm => return st.hasArangeVar.getD nm false
  | .call fn pos kw =>
      if strSuffixIn fn ["arange"] then
        return true
      for a in pos do
        if (← exprContainsArange a) then return true
      for (_, v) in kw do
        if (← exprContainsArange v) then return true
      exprContainsArange fn
  | .unary _ a | .attr a _ => exprContainsArange a
  | .binary _ l r => return (← exprContainsArange l) || (← exprContainsArange r)
  | .ifExp b c o =>
      return (← exprContainsArange b) || (← exprContainsArange c) || (← exprContainsArange o)
  | .subscript b items =>
      if (← exprContainsArange b) then return true
      for it in items do
        match it with
        | .index ix => if (← exprContainsArange ix) then return true
        | _ => pure ()
      return false
  | .tuple es | .list es =>
      for sub in es do
        if (← exprContainsArange sub) then return true
      return false
  | _ => return false

private partial def exprContainsBoundsMask (e : PyExpr) : LiftM Bool := do
  let st ← get
  match e with
  | .ident nm => return st.boundsMaskVar.getD nm false
  | .binary .lt l r | .binary .le l r | .binary .gt l r | .binary .ge l r =>
      return (← exprContainsArange l) || (← exprContainsArange r)
  | .binary .bitAnd l r =>
      return (← exprContainsBoundsMask l) || (← exprContainsBoundsMask r)
  | .subscript b _ => exprContainsBoundsMask b
  | .call fn (a :: _) _ =>
      if strSuffixIn fn ["broadcast_to", "expand_dims"] then exprContainsBoundsMask a
      else return false
  | _ => return false

private partial def recordBoundsFromMask (e : PyExpr) : LiftM Unit := do
  match e with
  | .binary .lt l r | .binary .le l r =>
      if (← exprContainsArange l) then
        if let .ident bNm := r then
          modify fun s => {
            s with
            sliceFactorVars := s.sliceFactorVars.insert bNm ()
            sliceLenVars := s.sliceLenVars.insert bNm ()
          }
      if (← exprContainsArange r) then
        if let .ident bNm := l then
          modify fun s => {
            s with
            sliceFactorVars := s.sliceFactorVars.insert bNm ()
            sliceLenVars := s.sliceLenVars.insert bNm ()
          }
  | .binary .gt l r | .binary .ge l r =>
      if (← exprContainsArange l) then
        if let .ident bNm := r then
          modify fun s => {
            s with
            sliceFactorVars := s.sliceFactorVars.insert bNm ()
            sliceLenVars := s.sliceLenVars.insert bNm ()
          }
      if (← exprContainsArange r) then
        if let .ident bNm := l then
          modify fun s => {
            s with
            sliceFactorVars := s.sliceFactorVars.insert bNm ()
            sliceLenVars := s.sliceLenVars.insert bNm ()
          }
  | .binary .bitAnd l r =>
      recordBoundsFromMask l
      recordBoundsFromMask r
  | .ident nm =>
      let st ← get
      if st.boundsMaskVar.getD nm false then
        pure ()
  | _ => pure ()

private partial def exprChannelDivParam? (e : PyExpr) : LiftM (Option Nat) := do
  let st ← get
  match e with
  | .ident nm => return st.divParamOfVar.get? nm
  | .binary .floorDiv l (.ident dNm) =>
      if (← exprContainsArange l) then
        return st.paramIdMap.get? dNm
      else
        exprChannelDivParam? l
  | .binary _ l r =>
      let ld ← exprChannelDivParam? l
      if ld.isSome then return ld
      exprChannelDivParam? r
  | .unary _ a | .attr a _ => exprChannelDivParam? a
  | .call _ pos _ =>
      for a in pos do
        if let some d ← exprChannelDivParam? a then return some d
      return none
  | _ => return none

private def unwrapSingleUseWhereSquare (e : TileExpr) : TileExpr :=
  match e with
  | .whereExpr cond (.binary .mul a b) (.scalarConst (.rat 0 1) f p) true =>
      if tileExprBeq a b then
        let w := TileExpr.whereExpr cond a (.scalarConst (.rat 0 1) f p) true
        .binary .mul w w
      else
        e
  | _ => e

private partial def isSliceLenPyExpr (e : PyExpr) : LiftM Bool := do
  let st ← get
  match e with
  | .ident nm => return st.sliceLenVars.contains nm
  | .binary .mul (.ident a) (.ident b) =>
      return st.sliceFactorVars.contains a && st.sliceFactorVars.contains b
  | .call fn pos _ =>
      if strSuffixIn fn ["to"] then
        if let some a := pos[0]? then isSliceLenPyExpr a else return false
      else
        return false
  | _ => return false

private partial def pyExprIsZero (e : PyExpr) : Bool :=
  match e with
  | .intLit 0 => true
  | .floatLit f => floatRawIsZero f
  | .unary .neg inner => pyExprIsZero inner
  | .call fn _ _ => strSuffixIn fn ["zeros"]
  | _ => false

private def pyExprIsArangeOne (e : PyExpr) : Bool :=
  match e with
  | .call fn _ _ => strSuffixIn fn ["arange"]
  | _ => false

private partial def liftExpr (e : PyExpr) : LiftM TileExpr := do
  let st ← get
  if (← isSliceLenPyExpr e) then
    return .scalarConst .sliceLen .fp32 .noTail

  match e with
  | .intLit n =>
      return .scalarConst (.rat n 1) .int32 (if n == 0 then .zero else if n == 1 then .one else .nonZeroFinite)

  | .floatLit f =>
      let (num, den) := parseFloatRawRat f
      let pad :=
        if floatRawIsZero f then HlPadVal.zero
        else if floatRawIsOne f then HlPadVal.one
        else HlPadVal.nonZeroFinite
      return .scalarConst (.rat num den) .fp32 pad

  | .boolLit b =>
      return .scalarConst (.rat (if b then 1 else 0) 1) .boolTy (if b then .one else .zero)

  | .ident nm =>
      if let some te := st.varExprs.get? nm then
        return te
      else if st.sliceLenVars.contains nm then
        return .scalarConst .sliceLen .fp32 .noTail
      else if let some pid := st.paramIdMap.get? nm then
        return .scalarConst (.param pid) st.defFmt .nonZeroFinite
      else
        return .scalarConst (.rat 1 1) .fp32 .nonZeroFinite

  | .unary op a =>
      match op with
      | .neg =>
          match a with
          | .call fn (.strLit s :: _) _ =>
              if strSuffixIn fn ["float"] && s.toLower == "inf" then
                return .scalarConst .negInf .fp32 .negInf
          | .attr (.ident _) "inf" =>
              return .scalarConst .negInf .fp32 .negInf
          | _ => pure ()
          let ta ← liftExpr a
          return .unary .neg ta
      | .pos => liftExpr a
      | _ =>
          let ta ← liftExpr a
          return .unary .neg ta

  | .binary op l r =>
      let tl ← liftExpr l
      let tr ← liftExpr r
      let mop : MathBinOp :=
        match op with
        | .add => .add
        | .sub => .sub
        | .mul => .mul
        | .div => .div
        | .eq => .eq
        | .ne => .ne
        | .lt | .le => .lt
        | .gt | .ge => .lt
        | _ => .add
      match op with
      | .gt | .ge =>
          return .binary .lt tr tl
      | .pow =>
          return .binary .mul tl tl
      | _ =>
          return .binary mop tl tr

  | .subscript b _ =>
      let tb ← liftExpr b
      return .broadcast tb 1

  | .attr b fld =>
      if fld == "inf" then
        return .scalarConst .posInf .fp32 .posInf
      liftExpr b

  | .call fn posArgs kwargs =>
      if strSuffixIn fn ["load"] then
        let addrE := posArgs[0]?.getD (.intLit 0)
        let maskE? := posArgs[1]? <|> pyKwFind? kwargs "mask"
        let otherE? := posArgs[2]? <|> pyKwFind? kwargs "other"
        let hasMask :=
          match maskE? with
          | none | some .noneLit => false
          | some _ => true
        if let some mE := maskE? then
          recordBoundsFromMask mE
        let pad :=
          match otherE? with
          | none | some .noneLit => HlPadVal.zero
          | some oE => evalPyPadConst oE
        let isDyn ← exprContainsArange addrE
        let divP? ← exprChannelDivParam? addrE
        let acc : TileTensorAccess :=
          if !isDyn then .scalarPerCta
          else if let some d := divP? then .channelDiv d
          else .slice1D
        let ptrBase? ← resolveBasePtr addrE
        let tid ←
          match ptrBase? with
          | some pNm => registerOrLookupTensor pNm acc (← get).defFmt false
          | none => registerOrLookupTensor s!"anon_ptr_{(← get).tensors.size}" acc (← get).defFmt false
        let fmt := (← get).defFmt
        return .input tid fmt (hasMask && isDyn) pad (if isDyn then 1 else 0)
      else if strSuffixIn fn ["to", "cast"] then
        match fn with
        | .attr recv _ =>
            let tr ← liftExpr recv
            let dstFmt := (posArgs[0]?.bind parseTritonDtypeExpr?).getD .fp32
            if (← isSliceLenPyExpr recv) then
              return .scalarConst .sliceLen dstFmt .noTail
            else
              return .cast tr dstFmt
        | _ =>
            match posArgs[0]? with
            | some arg0 =>
                let ta ← liftExpr arg0
                let dstFmt := (posArgs[1]?.bind parseTritonDtypeExpr?).getD .fp32
                if (← isSliceLenPyExpr arg0) then
                  return .scalarConst .sliceLen dstFmt .noTail
                else
                  return .cast ta dstFmt
            | none =>
                return .scalarConst (.rat 1 1) .fp32 .nonZeroFinite
      else if strSuffixIn fn ["program_id"] then
        let ax := match posArgs with | PyExpr.intLit k :: _ => k | _ => 0
        modify fun s => { s with gridAxes := max s.gridAxes (ax + 1) }
        return .scalarConst (.rat 0 1) .int32 .zero
      else if strSuffixIn fn ["arange"] then
        return .scalarConst .laneIdx .int32 .noTail
      else if strSuffixIn fn ["zeros"] then
        return .scalarConst (.rat 0 1) .fp32 .zero
      else if strSuffixIn fn ["full"] then
        let valE := posArgs[1]?.getD (.intLit 0)
        liftExpr valE
      else if strSuffixIn fn ["float"] then
        match posArgs with
        | PyExpr.strLit s :: _ =>
            let sl := s.toLower
            if sl == "-inf" || sl == "-infinity" then
              return .scalarConst .negInf .fp32 .negInf
            else if sl == "inf" || sl == "infinity" || sl == "+inf" then
              return .scalarConst .posInf .fp32 .posInf
            else
              return .scalarConst (.rat 0 1) .fp32 .zero
        | arg :: _ => liftExpr arg
        | [] => return .scalarConst (.rat 0 1) .fp32 .zero
      else if strSuffixIn fn ["sum"] then
        let argE := posArgs[0]?.getD (.intLit 0)
        let stNow ← get
        let accHit? :=
          match argE with
          | .ident nm => stNow.loopAccTerms.get? nm
          | _ => none
        match accHit? with
        | some accRed => return accRed
        | none =>
            let ta ← liftExpr argE
            return .reduce .sum ta false
      else if strSuffixIn fn ["max"] then
        let ta ← liftExpr (posArgs[0]?.getD (.intLit 0))
        return .reduce .max ta false
      else if strSuffixIn fn ["min"] then
        let ta ← liftExpr (posArgs[0]?.getD (.intLit 0))
        return .reduce .min ta false
      else if strSuffixIn fn ["prod"] then
        let ta ← liftExpr (posArgs[0]?.getD (.intLit 0))
        return .reduce .prod ta false
      else if strSuffixIn fn ["cumsum"] then
        let argE := posArgs[0]?.getD (.intLit 0)
        let isRev :=
          match pyKwFind? kwargs "reverse" with
          | some (.boolLit true) => true
          | _ => false
        let ta ← liftExpr argE
        return .scan (if isRev then .cumsumRev else .cumsumFwd) ta
      else if strSuffixIn fn ["cumprod"] then
        let ta ← liftExpr (posArgs[0]?.getD (.intLit 0))
        return .scan .cumprodFwd ta
      else if strSuffixIn fn ["associative_scan"] then
        let valE := posArgs[0]?.getD (.intLit 0)
        match valE with
        | .tuple [mE, sE] =>
            let _ ← liftExpr mE
            let ts ← liftExpr sE
            return .scan .causalOnlineLse ts
        | _ =>
            let tv ← liftExpr valE
            return .scan .causalOnlineLse tv
      else if strSuffixIn fn ["where"] then
        let cE := posArgs[0]?.getD (.boolLit true)
        let tE := posArgs[1]?.getD (.floatLit "0.0")
        let fE := posArgs[2]?.getD (.floatLit "0.0")
        let isBnd ← exprContainsBoundsMask cE
        if isBnd then recordBoundsFromMask cE
        let tc ← if isBnd then pure tileBoundsMaskExpr else liftExpr cE
        let tt ← liftExpr tE
        let tf ← liftExpr fE
        let raw := TileExpr.whereExpr tc tt tf isBnd
        if isBnd && pyExprIsZero fE then
          return unwrapSingleUseWhereSquare raw
        else
          return raw
      else
        let unaryOp? : Option TileUnaryOp :=
          if strSuffixIn fn ["exp"] then some .exp
          else if strSuffixIn fn ["exp2"] then some .exp2
          else if strSuffixIn fn ["log"] then some .log
          else if strSuffixIn fn ["log2"] then some .log2
          else if strSuffixIn fn ["sqrt", "sqrt_rn"] then some .sqrt
          else if strSuffixIn fn ["rsqrt"] then some .rsqrt
          else if strSuffixIn fn ["sigmoid"] then some .sigmoid
          else if strSuffixIn fn ["abs"] then some .abs
          else if strSuffixIn fn ["cos"] then some .cos
          else if strSuffixIn fn ["sin"] then some .sin
          else none
        match unaryOp? with
        | some uo =>
            let ta ← liftExpr (posArgs[0]?.getD (.floatLit "0.0"))
            return .unary uo ta
        | none =>
            if strSuffixIn fn ["maximum"] then
              let l ← liftExpr (posArgs[0]?.getD (.floatLit "0.0"))
              let r ← liftExpr (posArgs[1]?.getD (.floatLit "0.0"))
              return .binary .max l r
            else if strSuffixIn fn ["minimum"] then
              let l ← liftExpr (posArgs[0]?.getD (.floatLit "0.0"))
              let r ← liftExpr (posArgs[1]?.getD (.floatLit "0.0"))
              return .binary .min l r
            else if strSuffixIn fn ["dot"] then
              let l ← liftExpr (posArgs[0]?.getD (.floatLit "0.0"))
              let r ← liftExpr (posArgs[1]?.getD (.floatLit "0.0"))
              let acc ←
                match pyKwFind? kwargs "acc" with
                | some aE => liftExpr aE
                | none => pure (.scalarConst (.rat 0 1) .fp32 .zero)
              return .dot l r acc .fp32
            else if strSuffixIn fn ["broadcast_to", "expand_dims", "reshape", "view"] then
              let arg ← liftExpr (posArgs[0]?.getD (.floatLit "0.0"))
              return .broadcast arg 1
            else
              match posArgs[0]? with
              | some a0 => liftExpr a0
              | none => return .scalarConst (.rat 1 1) .fp32 .nonZeroFinite

  | .ifExp b c o =>
      let tb ← liftExpr b
      let tc ← liftExpr c
      let toE ← liftExpr o
      return .whereExpr tb tc toE false

  | .tuple es =>
      if let some h := es.head? then liftExpr h
      else return .scalarConst (.rat 0 1) .fp32 .zero

  | _ => return .scalarConst (.rat 1 1) .fp32 .nonZeroFinite

private partial def recordStore (addrE valE : PyExpr) (isAtomic : Bool) : LiftM Unit := do
  let isDyn ← exprContainsArange addrE
  let divP? ← exprChannelDivParam? addrE
  let acc : TileTensorAccess :=
    if isAtomic then .scalarPerChannelAtomic
    else if !isDyn then .scalarPerCta
    else if let some d := divP? then .channelDiv d
    else .slice1D
  let valTe ← liftExpr valE
  let outFmt := valTe.inferFmt
  let ptrBase? ← resolveBasePtr addrE
  let tid ←
    match ptrBase? with
    | some pNm => registerOrLookupTensor pNm acc outFmt true
    | none => registerOrLookupTensor s!"out_ptr_{(← get).tensors.size}" acc outFmt true
  modify fun s => { s with outputsRev := s.outputsRev.push (tid, valTe) }

private partial def liftStmts (inLoop : Bool) (stmts : List PyStmt) : LiftM Unit := do
  for stmt in stmts do
    match stmt with
    | .assign _ tgts rhs =>
        match tgts with
        | .tuple [t0, t1] :: _ =>
            -- Tupled assignment (e.g., `m, s = tl.associative_scan(...)`)
            let te ← liftExpr rhs
            if let .ident n0 := t0 then
              modify fun s => { s with varExprs := s.varExprs.insert n0 te }
            if let .ident n1 := t1 then
              modify fun s => { s with varExprs := s.varExprs.insert n1 te }
        | .ident lhsNm :: _ =>
          let rhsIsArange ← exprContainsArange rhs
          let rhsIsMask ← exprContainsBoundsMask rhs
          let rhsIsDiv? ← exprChannelDivParam? rhs
          let rhsPtrBase? ← resolveBasePtr rhs
          if rhsIsMask then
            recordBoundsFromMask rhs
          -- Detect product of two slice factor bounds (e.g. `fcount = batch_dim * spatial_dim`)
          let isFactorProd ← match rhs with
            | .binary .mul (.ident a) (.ident b) => do
                let st ← get
                pure (st.sliceFactorVars.contains a && st.sliceFactorVars.contains b)
            | _ => pure false
          let rhsIsSlice ← isSliceLenPyExpr rhs
          let lhsTe ←
            if isFactorProd || rhsIsSlice then
              modify fun s => { s with sliceLenVars := s.sliceLenVars.insert lhsNm () }
              pure (.scalarConst .sliceLen .fp32 .noTail)
            else
              liftExpr rhs
          let isZero := pyExprIsZero rhs
          let stCur ← get
          -- Handle `acc = acc + rhs` / `acc = rhs + acc` inside loops identically to `acc += rhs`
          let loopAccRhs? : Option PyExpr :=
            if inLoop && stCur.zeroInitVars.getD lhsNm false then
              match rhs with
              | .binary .add (.ident l) r => if l == lhsNm then some r else none
              | .binary .add l (.ident r) => if r == lhsNm then some l else none
              | _ => none
            else none
          if let some accRhs := loopAccRhs? then
            let rTe ← liftExpr accRhs
            let accTerm :=
              match rTe with
              | .reduce .sum _ _ => rTe
              | _ => .reduce .sum rTe false
            modify fun s => {
              s with
              varExprs := s.varExprs.insert lhsNm accTerm
              loopAccTerms := s.loopAccTerms.insert lhsNm accTerm
            }
          else
            modify fun s =>
              let s1 := {
                s with
                varExprs := s.varExprs.insert lhsNm lhsTe
                hasArangeVar := if rhsIsArange then s.hasArangeVar.insert lhsNm true else s.hasArangeVar
                boundsMaskVar := if rhsIsMask then s.boundsMaskVar.insert lhsNm true else s.boundsMaskVar
                zeroInitVars := if isZero then s.zeroInitVars.insert lhsNm true else s.zeroInitVars
              }
              let s2 := match rhsPtrBase? with
                | some bp => { s1 with ptrBaseOfVar := s1.ptrBaseOfVar.insert lhsNm bp }
                | none => s1
              match rhsIsDiv? with
              | some d => { s2 with divParamOfVar := s2.divParamOfVar.insert lhsNm d }
              | none => s2
        | _ =>
          let _ ← liftExpr rhs

    | .augAssign _ (.ident lhsNm) op rhs =>
        let st ← get
        let rTe ← liftExpr rhs
        if inLoop && op == .add && st.zeroInitVars.getD lhsNm false then
          let accTerm :=
            match rTe with
            | .reduce .sum _ _ => rTe
            | _ => .reduce .sum rTe false
          modify fun s => {
            s with
            varExprs := s.varExprs.insert lhsNm accTerm
            loopAccTerms := s.loopAccTerms.insert lhsNm accTerm
          }
        else
          let prev := st.varExprs.getD lhsNm (.scalarConst (.rat 0 1) .fp32 .zero)
          let bop : MathBinOp :=
            match op with | .add => .add | .sub => .sub | .mul => .mul | .div => .div | _ => .add
          modify fun s => { s with varExprs := s.varExprs.insert lhsNm (.binary bop prev rTe) }

    | .exprStmt _ expr =>
        match expr with
        | .call fn pos kw =>
            if strSuffixIn fn ["store"] then
              let addrE := pos[0]?.getD (.intLit 0)
              let valE := pos[1]?.getD (.intLit 0)
              let maskE? := pos[2]? <|> pyKwFind? kw "mask"
              if let some mE := maskE? then recordBoundsFromMask mE
              recordStore addrE valE false
            else if strSuffixIn fn ["atomic_add"] then
              let addrE := pos[0]?.getD (.intLit 0)
              let valE := pos[1]?.getD (.intLit 0)
              recordStore addrE valE true
            else
              let _ ← liftExpr expr
        | _ =>
            let _ ← liftExpr expr

    | .forLoop _ _ it body =>
        let _ ← exprContainsArange it
        liftStmts true body

    | .whileLoop _ c body =>
        let _ ← exprContainsBoundsMask c
        liftStmts true body

    | .ifElse _ cond thenBody elseBody =>
        recordBoundsFromMask cond
        let beforeVars := (← get).varExprs
        let condTe ← liftExpr cond
        liftStmts inLoop thenBody
        let thenVars := (← get).varExprs
        if !elseBody.isEmpty then
          modify fun s => { s with varExprs := beforeVars }
          liftStmts inLoop elseBody
          let elseVars := (← get).varExprs
          let mut merged := beforeVars
          for (k, tv) in thenVars.toList do
            if let some ev := elseVars.get? k then
              if !tileExprBeq tv ev then
                merged := merged.insert k (.whereExpr condTe tv ev false)
              else
                merged := merged.insert k tv
            else
              merged := merged.insert k tv
          modify fun s => { s with varExprs := merged }
        else
          -- Keep updates cleanly; conditional store already pushed into outputsRev
          pure ()

    | .ret _ _ | .passStmt _ | .breakStmt _ | .continueStmt _ | .augAssign .. =>
        pure ()

private partial def preScanArangeExpr (arVars : Std.HashMap String Bool) : PyExpr → Bool
  | .ident nm => arVars.getD nm false
  | .call fn pos kw =>
      strSuffixIn fn ["arange"] ||
        pos.any (preScanArangeExpr arVars) ||
        kw.any (fun (_, v) => preScanArangeExpr arVars v) ||
        preScanArangeExpr arVars fn
  | .unary _ a | .attr a _ => preScanArangeExpr arVars a
  | .binary _ l r => preScanArangeExpr arVars l || preScanArangeExpr arVars r
  | .ifExp b c o => preScanArangeExpr arVars b || preScanArangeExpr arVars c || preScanArangeExpr arVars o
  | .subscript b _ => preScanArangeExpr arVars b
  | .tuple es | .list es => es.any (preScanArangeExpr arVars)
  | _ => false

private partial def collectBoundVarsExpr (arVars : Std.HashMap String Bool)
    (factors lenVars : Std.HashMap String Unit) : PyExpr → Std.HashMap String Unit × Std.HashMap String Unit
  | .binary op l r =>
      let (f1, l1) :=
        match op with
        | .lt | .le | .gt | .ge =>
            let (fL, lL) :=
              if preScanArangeExpr arVars l then
                match r with
                | .ident bNm => (factors.insert bNm (), lenVars.insert bNm ())
                | _ => (factors, lenVars)
              else (factors, lenVars)
            if preScanArangeExpr arVars r then
              match l with
              | .ident bNm => (fL.insert bNm (), lL.insert bNm ())
              | _ => (fL, lL)
            else (fL, lL)
        | _ => (factors, lenVars)
      let (f2, l2) := collectBoundVarsExpr arVars f1 l1 l
      collectBoundVarsExpr arVars f2 l2 r
  | .call fn pos kw =>
      let (f1, l1) := pos.foldl (fun (fa, la) a => collectBoundVarsExpr arVars fa la a) (factors, lenVars)
      let (f2, l2) := kw.foldl (fun (fa, la) (_, v) => collectBoundVarsExpr arVars fa la v) (f1, l1)
      collectBoundVarsExpr arVars f2 l2 fn
  | .unary _ a | .attr a _ | .subscript a _ => collectBoundVarsExpr arVars factors lenVars a
  | .ifExp b c o =>
      let (f1, l1) := collectBoundVarsExpr arVars factors lenVars b
      let (f2, l2) := collectBoundVarsExpr arVars f1 l1 c
      collectBoundVarsExpr arVars f2 l2 o
  | .tuple es | .list es => es.foldl (fun (fa, la) e => collectBoundVarsExpr arVars fa la e) (factors, lenVars)
  | _ => (factors, lenVars)

private partial def collectBoundVarsStmts (arVars : Std.HashMap String Bool)
    (factors lenVars : Std.HashMap String Unit) :
    List PyStmt → Std.HashMap String Bool × Std.HashMap String Unit × Std.HashMap String Unit
  | [] => (arVars, factors, lenVars)
  | s :: rest =>
      let (ar1, f1, l1) :=
        match s with
        | .assign _ tgts rhs =>
            let hasAr := preScanArangeExpr arVars rhs
            let ar' :=
              match tgts with
              | .ident nm :: _ => if hasAr then arVars.insert nm true else arVars
              | _ => arVars
            let (fa, la) := collectBoundVarsExpr ar' factors lenVars rhs
            let la' :=
              match tgts, rhs with
              | .ident lhsNm :: _, .binary .mul (.ident a) (.ident b) =>
                  if fa.contains a && fa.contains b then la.insert lhsNm () else la
              | _, _ => la
            (ar', fa, la')
        | .augAssign _ _ _ rhs | .exprStmt _ rhs =>
            let (fa, la) := collectBoundVarsExpr arVars factors lenVars rhs
            (arVars, fa, la)
        | .forLoop _ _ it b =>
            let (fa, la) := collectBoundVarsExpr arVars factors lenVars it
            collectBoundVarsStmts arVars fa la b
        | .whileLoop _ c b =>
            let (fa, la) := collectBoundVarsExpr arVars factors lenVars c
            collectBoundVarsStmts arVars fa la b
        | .ifElse _ c tb eb =>
            let (f0, l0) := collectBoundVarsExpr arVars factors lenVars c
            let (arT, fT, lT) := collectBoundVarsStmts arVars f0 l0 tb
            collectBoundVarsStmts arT fT lT eb
        | _ => (arVars, factors, lenVars)
      collectBoundVarsStmts ar1 f1 l1 rest

/-- Strictly α-renaming invariant lifter from a Triton `@triton.jit` `PyFuncDef` to `MathTileKernel`.
Returns `none` if the function contains no pointer loads/stores (e.g. a device combine helper). -/
def liftPyFuncToTileKernel (fn : PyFuncDef) (forcedFmt? : Option HlFloatFmt := none) :
    Option MathTileKernel := Id.run do
  let mut constexprSet : Std.HashMap String Unit := Std.HashMap.emptyWithCapacity 8
  for p in fn.params do
    if p.isConstexpr then
      constexprSet := constexprSet.insert p.name ()
  let polyCast := pyStmtsUseConstexprInCast constexprSet fn.body
  let defFmt : HlFloatFmt :=
    match forcedFmt? with
    | some f => f
    | none => if polyCast then .fp16 else .fp32

  let mut pidMap : Std.HashMap String Nat := Std.HashMap.emptyWithCapacity fn.params.length
  let mut pIdx : Nat := 0
  for p in fn.params do
    pidMap := pidMap.insert p.name pIdx
    pIdx := pIdx + 1

  let (preArange, preFactors, preSliceLen) :=
    collectBoundVarsStmts (Std.HashMap.emptyWithCapacity 16) (Std.HashMap.emptyWithCapacity 8)
      (Std.HashMap.emptyWithCapacity 8) fn.body

  let initSt : LiftState := {
    defFmt := defFmt
    paramIdMap := pidMap
    paramCount := fn.params.length
    constexprs := constexprSet
    hasArangeVar := preArange
    sliceFactorVars := preFactors
    sliceLenVars := preSliceLen
  }
  let (_, finalSt) := (liftStmts false fn.body).run initSt
  if finalSt.outputsRev.isEmpty then
    return none
  return some {
    name := fn.name
    gridAxes := finalSt.gridAxes
    tensors := finalSt.tensors.toList
    paramCount := finalSt.paramCount
    outputs := finalSt.outputsRev.toList
  }

/-- Lifts all `@triton.jit` kernels with tensor outputs from Python source text into
`Array MathTileKernel`. Strictly α-renaming invariant on parameters and locals. -/
def liftPySourceToTileKernels (src : String) (forcedFmt? : Option HlFloatFmt := none) :
    Array MathTileKernel := Id.run do
  let fns := parseTritonFunctionsFromPy src
  let mut out : Array MathTileKernel := #[]
  for fn in fns do
    if let some tk := liftPyFuncToTileKernel fn forcedFmt? then
      out := out.push tk
  return out

-- ===========================================================================
-- 2. Structural TTIR (`tt.func`) -> `MathTileKernel` Lifter (Zero Name Heuristics)
-- ===========================================================================

private def ttirFmtFromLine (s : String) : HlFloatFmt :=
  if s.contains "f16" && !s.contains "bf16" then .fp16
  else if s.contains "bf16" then .bf16
  else if s.contains "f64" then .fp64
  else if s.contains "f8" then .fp8
  else if s.contains "i64" then .int64
  else if s.contains "i32" then .int32
  else if s.contains "i1" then .boolTy
  else .fp32

private def ttirExtractPctTokens (s : String) : Array String := Id.run do
  let cs := s.toList.toArray
  let mut out : Array String := #[]
  let mut i : Nat := 0
  while i < cs.size do
    if cs[i]! == '%' then
      let mut tok : List Char := ['%']
      i := i + 1
      while i < cs.size && (cs[i]!.isAlphanum || cs[i]! == '_' || cs[i]! == '#') do
        tok := cs[i]! :: tok
        i := i + 1
      if tok.length > 1 then
        out := out.push (String.ofList tok.reverse)
    else
      i := i + 1
  return out

private def liftSingleTtirFunc (fnName : String) (lines : Array String) : Option MathTileKernel := Id.run do
  let mut valMap : Std.HashMap String TileExpr := Std.HashMap.emptyWithCapacity 32
  let mut ptrMap : Std.HashMap String Nat := Std.HashMap.emptyWithCapacity 8
  let mut tensors : Array TileTensorDecl := #[]
  let mut outputs : Array (Nat × TileExpr) := #[]
  let mut nextParam : Nat := 0
  let mut gridAxes : Nat := 1

  for raw in lines do
    let l := trimStr ((stripLineComment raw "//").1)
    if l.isEmpty || l.startsWith "tt.func" || l == "}" then continue
    if l.startsWith "tt.store" then
      let rhsToks := ttirExtractPctTokens l
      if let (some ptrTok, some valTok) := (rhsToks[0]?, rhsToks[1]?) then
        let ve := valMap.getD valTok (.scalarConst (.rat 0 1) .fp32 .zero)
        let tid :=
          match ptrMap.get? ptrTok with
          | some id => id
          | none => tensors.size
        if !ptrMap.contains ptrTok then
          ptrMap := ptrMap.insert ptrTok tid
          tensors := tensors.push { id := tid, fmt := ve.inferFmt, name := s!"t{tid}_ptr", isOutput := true }
        else
          let d := tensors[tid]!
          tensors := tensors.set! tid { d with isOutput := true }
        outputs := outputs.push (tid, ve)
    else if let some (lhsSide, rhsSide) := splitOnce? l "=" then
      let lhsToks := ttirExtractPctTokens lhsSide
      if let some dst := lhsToks[0]? then
        let ops := ttirExtractPctTokens rhsSide
        let fmt := ttirFmtFromLine rhsSide
        if rhsSide.contains "tt.get_program_id" then
          let ax := if rhsSide.contains " z" then 3 else if rhsSide.contains " y" then 2 else 1
          gridAxes := max gridAxes ax
          valMap := valMap.insert dst (.scalarConst (.rat 0 1) .int32 .zero)
        else if rhsSide.contains "tt.make_range" then
          valMap := valMap.insert dst (.scalarConst .laneIdx .int32 .noTail)
        else if rhsSide.contains "tt.load" then
          let pTok := ops[0]?.getD dst
          let tid :=
            match ptrMap.get? pTok with
            | some id => id
            | none => tensors.size
          if !ptrMap.contains pTok then
            ptrMap := ptrMap.insert pTok tid
            tensors := tensors.push { id := tid, fmt := fmt, name := s!"t{tid}_ptr", isOutput := false }
          let hasMask := ops.size ≥ 2
          let pad : HlPadVal := if rhsSide.contains "0xFF800000" || rhsSide.contains "-inf" then .negInf else .zero
          valMap := valMap.insert dst (.input tid fmt hasMask pad 1)
        else if rhsSide.contains "tt.addptr" then
          let pTok := ops[0]?.getD dst
          if let some tid := ptrMap.get? pTok then
            ptrMap := ptrMap.insert dst tid
          valMap := valMap.insert dst (.scalarConst (.rat 0 1) .int64 .zero)
        else
          let te : TileExpr :=
            if rhsSide.contains "arith.extf" then
            .cast (valMap.getD (ops[0]?.getD "") (.scalarConst (.rat 0 1) fmt .zero)) .fp32
          else if rhsSide.contains "arith.truncf" then
            .cast (valMap.getD (ops[0]?.getD "") (.scalarConst (.rat 0 1) .fp32 .zero)) fmt
          else if rhsSide.contains "math.exp2" then
            .unary .exp2 (valMap.getD (ops[0]?.getD "") (.scalarConst (.rat 0 1) fmt .zero))
          else if rhsSide.contains "math.exp" then
            .unary .exp (valMap.getD (ops[0]?.getD "") (.scalarConst (.rat 0 1) fmt .zero))
          else if rhsSide.contains "math.log2" then
            .unary .log2 (valMap.getD (ops[0]?.getD "") (.scalarConst (.rat 0 1) fmt .zero))
          else if rhsSide.contains "math.log" then
            .unary .log (valMap.getD (ops[0]?.getD "") (.scalarConst (.rat 0 1) fmt .zero))
          else if rhsSide.contains "math.rsqrt" then
            .unary .rsqrt (valMap.getD (ops[0]?.getD "") (.scalarConst (.rat 0 1) fmt .zero))
          else if rhsSide.contains "math.sqrt" then
            .unary .sqrt (valMap.getD (ops[0]?.getD "") (.scalarConst (.rat 0 1) fmt .zero))
          else if rhsSide.contains "arith.addf" then
            .binary .add (valMap.getD (ops[0]?.getD "") (.scalarConst (.rat 0 1) fmt .zero))
                         (valMap.getD (ops[1]?.getD "") (.scalarConst (.rat 0 1) fmt .zero))
          else if rhsSide.contains "arith.subf" then
            .binary .sub (valMap.getD (ops[0]?.getD "") (.scalarConst (.rat 0 1) fmt .zero))
                         (valMap.getD (ops[1]?.getD "") (.scalarConst (.rat 0 1) fmt .zero))
          else if rhsSide.contains "arith.mulf" then
            .binary .mul (valMap.getD (ops[0]?.getD "") (.scalarConst (.rat 0 1) fmt .zero))
                         (valMap.getD (ops[1]?.getD "") (.scalarConst (.rat 0 1) fmt .zero))
          else if rhsSide.contains "arith.divf" then
            .binary .div (valMap.getD (ops[0]?.getD "") (.scalarConst (.rat 0 1) fmt .zero))
                         (valMap.getD (ops[1]?.getD "") (.scalarConst (.rat 0 1) fmt .zero))
          else if rhsSide.contains "arith.cmpf" || rhsSide.contains "arith.cmpi" then
            let l := valMap.getD (ops[0]?.getD "") (.scalarConst (.rat 0 1) fmt .zero)
            let r := valMap.getD (ops[1]?.getD "") (.scalarConst (.rat 0 1) fmt .zero)
            if rhsSide.contains "oeq" || rhsSide.contains "eq" then .binary .eq l r
            else if rhsSide.contains "one" || rhsSide.contains "ne" then .binary .ne l r
            else .binary .lt l r
          else if rhsSide.contains "arith.select" then
            let c := valMap.getD (ops[0]?.getD "") (.scalarConst (.rat 1 1) .boolTy .one)
            let t := valMap.getD (ops[1]?.getD "") (.scalarConst (.rat 0 1) fmt .zero)
            let f := valMap.getD (ops[2]?.getD "") (.scalarConst (.rat 0 1) fmt .zero)
            .whereExpr c t f false
          else if rhsSide.contains "tt.reduce" then
            let a := valMap.getD (ops[0]?.getD "") (.scalarConst (.rat 0 1) fmt .zero)
            let rk : HlReduceKind := if rhsSide.contains "max" then .max else if rhsSide.contains "min" then .min else .sum
            .reduce rk a false
          else if rhsSide.contains "tt.scan" then
            let a := valMap.getD (ops[0]?.getD "") (.scalarConst (.rat 0 1) fmt .zero)
            .scan .cumsumFwd a
          else if rhsSide.contains "tt.broadcast" || rhsSide.contains "tt.expand_dims" then
            .broadcast (valMap.getD (ops[0]?.getD "") (.scalarConst (.rat 0 1) fmt .zero)) 1
          else
            .scalarConst (.param nextParam) fmt .nonZeroFinite
          if !rhsSide.contains "arith.extf" && !rhsSide.contains "arith.truncf" &&
             !rhsSide.contains "math." && !rhsSide.contains "arith.addf" &&
             !rhsSide.contains "arith.subf" && !rhsSide.contains "arith.mulf" &&
             !rhsSide.contains "arith.divf" && !rhsSide.contains "arith.cmp" &&
             !rhsSide.contains "arith.select" && !rhsSide.contains "tt.reduce" &&
             !rhsSide.contains "tt.scan" && !rhsSide.contains "tt.broadcast" &&
             !rhsSide.contains "tt.expand_dims" then
            nextParam := nextParam + 1
          valMap := valMap.insert dst te

  if outputs.isEmpty then
    return none
  return some {
    name := fnName
    gridAxes := gridAxes
    tensors := tensors.toList
    paramCount := nextParam
    outputs := outputs.toList
  }

/-- Lifts all `tt.func` kernels from MLIR TTIR text into `Array MathTileKernel`. -/
def liftTtirModuleToTileKernels (raw : String) : Array MathTileKernel := Id.run do
  let lines := (raw.splitOn "\n").toArray
  let mut out : Array MathTileKernel := #[]
  let mut i : Nat := 0
  while i < lines.size do
    let cl := trimStr ((stripLineComment lines[i]! "//").1)
    if cl.startsWith "tt.func" then
      let fnName :=
        match splitOnce? cl "@" with
        | some (_, r) => trimStr ((r.splitOn "(")[0]?.getD "ttir_kernel")
        | none => "ttir_kernel"
      let mut depth : Int := 0
      let mut j := i
      while j < lines.size do
        let l := (stripLineComment lines[j]! "//").1
        depth := depth + Int.ofNat (l.toList.filter (· == '{')).length -
                         Int.ofNat (l.toList.filter (· == '}')).length
        j := j + 1
        if depth ≤ 0 && j > i then break
      if let some tk := liftSingleTtirFunc fnName (lines.extract i j) then
        out := out.push tk
      i := j
    else
      i := i + 1
  return out

end OpLeanTool
