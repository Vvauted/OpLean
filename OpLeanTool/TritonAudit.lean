/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

import Lean.Data.Json
import Std.Data.HashMap
import OpLean.Tile.TritonSem
import OpLean.Hardware.UniversalAsync
import OpLeanTool.Common

/-!
# Two-Layer GPU Operator Auditor (`OpLeanTool.TritonAudit`)

Implements the orthodox two-layer verification & bug-hunting pipeline in pure Lean 4:
1. **High-Level Primary Layer (`auditTritonFile` / `scanTritonCorpus`)**:
   - Extracts `@triton.jit` Python DSL kernels and lowers them to `OpLean.Tile.TileKernel`.
   - Verifies tail-tile masking (`mask=`), reduction padding identities (`other=` vs `tl.max` /
     `tl.min` / `tl.sum` / `tl.prod` / `tl.dot`), all-masked online softmax `(-∞) - (-∞) = NaN`
     guards, multiplicative `0 * (-∞) = NaN` hazards, dynamic quantization `amax == 0` zero-row
     `NaN` guards, and `int32` vs `int64` pointer offset arithmetic.
   - Emits machine-checked Lean 4 certificates proving `checkTileGridSafe` or refuting
     `¬ TileKernelSafe` via `@checkTileBugWitness_refutes`.
2. **Low-Level Universal Hardware Layer (`loadHwSpecJson`, `auditUniversalHardware`)**:
   - Loads parameterized `HwSpec` JSON definitions (`nvidia_sm90a.json`, `nvidia_sm100a.json`,
     `amd_gfx942.json`) and audits CUDA/PTX CFGs (including `cub::BlockReduce` `TempStorage`
     cross-warp epochs and conditional TMA vs `mbarrier.arrive.expect_tx` byte balance) via
     `OpLean.Hardware.UniversalAsync`.
-/

namespace OpLeanTool

open OpLean.AMDGPU
open OpLean.Tile
open OpLean.Hardware

-- ===========================================================================
-- 1. High-Level `@triton.jit` Python DSL Parser -> `TileKernel`
-- ===========================================================================

structure TritonFinding where
  line : Nat
  code : String
  witness : TileLaunchPoint
  message : String
  deriving Repr, Inhabited

structure TritonKernelAudit where
  sourcePath : String
  kernelName : String
  startLine : Nat
  opCount : Nat
  tileKernel : TileKernel
  gridSafe : Bool
  findings : Array TritonFinding
  certPath : Option String := none
  verdict : String := "EMITTED"
  leanChecked : Bool := false
  leanOutput : String := ""
  leanElapsedS : Float := 0.0
  deriving Inhabited

private def indentSpaces (s : String) : Nat :=
  (s.toList.takeWhile (fun c => c == ' ' || c == '\t')).length

private def stripPyComment (s : String) : String :=
  (stripLineComment s "#").1

private def containsAnySub (s : String) (subs : List String) : Bool :=
  subs.any (fun sub => s.contains sub)

/-- Joins multi-line parenthesized Python statements inside a `def` body into logical statements
with their starting line numbers. -/
private def joinLogicalPyStatements (rawLines : Array String) (startIdx endIdx : Nat) :
    Array (Nat × String) := Id.run do
  let mut out : Array (Nat × String) := #[]
  let mut curAcc := ""
  let mut curStart := startIdx + 1
  let mut parenDepth : Int := 0
  for idx in [startIdx : endIdx] do
    let clean := trimStr (stripPyComment rawLines[idx]!)
    if clean.isEmpty then continue
    if curAcc.isEmpty then
      curStart := idx + 1
      curAcc := clean
    else
      curAcc := curAcc ++ " " ++ clean
    let opens : Int := Int.ofNat (clean.toList.filter (fun c => c == '(' || c == '[')).length
    let closes : Int := Int.ofNat (clean.toList.filter (fun c => c == ')' || c == ']')).length
    parenDepth := max 0 (parenDepth + opens - closes)
    if parenDepth == 0 && !clean.endsWith "\\" then
      out := out.push (curStart, curAcc)
      curAcc := ""
  if !curAcc.isEmpty then
    out := out.push (curStart, curAcc)
  return out

/-- Extracts balanced call argument text starting after `fnName(`. -/
private def extractCallInner? (stmt fnName : String) : Option String := Id.run do
  let pat := fnName ++ "("
  let some (_, rhs) := splitOnce? stmt pat | return none
  let cs := rhs.toList
  let mut depth : Nat := 1
  let mut acc : List Char := []
  for c in cs do
    if c == '(' then
      depth := depth + 1
      acc := c :: acc
    else if c == ')' then
      depth := depth - 1
      if depth == 0 then
        return some (String.ofList acc.reverse)
      acc := c :: acc
    else
      acc := c :: acc
  return some (String.ofList acc.reverse)

private def splitTopPyArgs (s : String) : Array String := Id.run do
  let mut out : Array String := #[]
  let mut cur : List Char := []
  let mut depth : Nat := 0
  for c in s.toList do
    if c == '(' || c == '[' || c == '{' then
      depth := depth + 1; cur := c :: cur
    else if c == ')' || c == ']' || c == '}' then
      if depth > 0 then depth := depth - 1
      cur := c :: cur
    else if c == ',' && depth == 0 then
      out := out.push (trimStr (String.ofList cur.reverse))
      cur := []
    else
      cur := c :: cur
  let tail := trimStr (String.ofList cur.reverse)
  if !tail.isEmpty then out := out.push tail
  return out

private def containsPyIdentWord (s word : String) : Bool := Id.run do
  if word.isEmpty then return false
  let parts := s.splitOn word
  if parts.length ≤ 1 then return false
  for idx in List.range (parts.length - 1) do
    let prev := parts[idx]!
    let next := parts[idx + 1]!
    let prevOk := match prev.toList.reverse.head? with
      | none => true
      | some c => !(c.isAlphanum || c == '_')
    let nextOk := match next.toList.head? with
      | none => true
      | some c => !(c.isAlphanum || c == '_')
    if prevOk && nextOk then return true
  return false

private def findKwArg? (args : Array String) (kw : String) : Option String := Id.run do
  for a in args do
    if let some (lhs, rhs) := splitOnce? a "=" then
      if !lhs.endsWith "=" && !lhs.endsWith "!" && !lhs.endsWith "<" && !lhs.endsWith ">" &&
         !rhs.startsWith "=" && trimStr lhs == kw then
        return some (trimStr rhs)
  return none

private def classifyPadExpr (otherExpr? : Option String)
    (negInfVars posInfVars : Std.HashMap String Bool) : TilePadSpec :=
  match otherExpr? with
  | none => .omittedUninit
  | some raw =>
      let rawTrim := trimStr raw
      let e := (raw.replace " " "").toLower
      if e == "none" then .omittedUninit
      else if negInfVars.contains rawTrim ||
              e.contains "-float(\"inf\")" || e.contains "-float('inf')" ||
              e.contains "float(\"-inf\")" || e.contains "float('-inf')" ||
              e.contains "-inf" || e.contains "finfo" && e.contains ".min" ||
              e.contains "-1e9" || e.contains "-1e10" ||
              e.contains "-1e20" || e.contains "-1e30" || e.contains "-3.4" then
        .negInf
      else if posInfVars.contains rawTrim ||
              e.contains "float(\"inf\")" || e.contains "float('inf')" ||
              e.contains "+inf" || e == "inf" ||
              (e.contains "finfo" && e.contains ".max") ||
              e.contains "1e30" || e.contains "3.4e38" then
        .posInf
      else if e == "1" || e == "1.0" || e == "1." || e == "1.0f" then
        .one
      else
        .zero

private def classifyMaskExpr (ptrExpr : String) (maskExpr? : Option String)
    (maskVars2D : Std.HashMap String Bool) : TileMaskSpec :=
  let is2DPtr := ptrExpr.contains "[:, None]" && ptrExpr.contains "[None, :]"
  match maskExpr? with
  | none =>
      if ptrExpr.contains "make_block_ptr" then
        -- `tl.make_block_ptr` uses `boundary_check=(...)`
        .masked1D 0
      else
        .unmasked
  | some m =>
      let mTrim := trimStr m
      if mTrim == "None" || mTrim == "True" then
        .unmasked
      else if is2DPtr then
        let hasRow := mTrim.contains "[:, None]" || (maskVars2D.get? mTrim |>.getD false) || mTrim.contains "&"
        let hasCol := mTrim.contains "[None, :]" || (maskVars2D.get? mTrim |>.getD false) || mTrim.contains "&"
        if hasRow && hasCol then .masked2DFull 0 1
        else if hasRow then .masked2DRowOnly 0 1
        else .masked2DColOnly 0 1
      else
        .masked1D 0

private def isIdentCharPy (c : Char) : Bool :=
  c.isAlphanum || c == '_'

private def extractLhsIdent? (stmt : String) : Option (String × String) := Id.run do
  let some (lhsRaw, rhsRaw) := splitOnce? stmt "=" | return none
  if lhsRaw.endsWith "=" || lhsRaw.endsWith "!" || lhsRaw.endsWith "<" || lhsRaw.endsWith ">" ||
     lhsRaw.endsWith "-" || lhsRaw.endsWith "*" || lhsRaw.endsWith "/" ||
     rhsRaw.startsWith "=" then
    return none
  let lhsBase := if lhsRaw.endsWith "+" then String.ofList lhsRaw.toList.dropLast else lhsRaw
  let lhs := trimStr lhsBase
  if !lhs.isEmpty && lhs.toList.all isIdentCharPy then
    return some (lhs, trimStr rhsRaw)
  return none

private def lookupBaseReg? (regMap : Std.HashMap String Nat) (expr : String) : Option Nat :=
  let t := trimStr expr
  if let some id := regMap.get? t then some id
  else if let some inner := extractCallInner? t "tl.trans" then
    regMap.get? ((trimStr inner).splitOn ".")[0]!
  else
    regMap.get? (t.splitOn ".")[0]!

private def parseSingleTritonKernel (srcPath : System.FilePath) (kName : String)
    (startLine : Nat) (stmts : Array (Nat × String)) : TritonKernelAudit := Id.run do
  let mut regMap : Std.HashMap String Nat := Std.HashMap.emptyWithCapacity 16
  let mut nextReg : Nat := 0
  let mut maskVars2D : Std.HashMap String Bool := Std.HashMap.emptyWithCapacity 8
  let mut amaxRegs : Std.HashMap Nat Bool := Std.HashMap.emptyWithCapacity 4
  let mut clampedVars : Std.HashMap String Bool := Std.HashMap.emptyWithCapacity 8
  let mut negInfRegs : Std.HashMap Nat Bool := Std.HashMap.emptyWithCapacity 4
  let mut negInfVars : Std.HashMap String Bool := Std.HashMap.emptyWithCapacity 4
  let mut posInfVars : Std.HashMap String Bool := Std.HashMap.emptyWithCapacity 4
  let mut hasInt64 := false
  let mut hasEarlyZeroGuard := false
  let mut opsWithLines : Array (Nat × TileOp) := #[]
  let mut is2DKernel := false

  for (ln, st) in stmts do
    if st.contains "tl.int64" || st.contains ".to(tl.int64)" then
      hasInt64 := true
    if (st.startsWith "if " && st.contains "return") || st.contains ">= n_elements" || st.contains ">= num_tokens" then
      hasEarlyZeroGuard := true

    if let some (lhs, rhs) := extractLhsIdent? st then
      let rhsLow := rhs.toLower
      if rhsLow.contains "get_dtype_min" || rhsLow.contains "-float(\"inf\")" ||
         rhsLow.contains "-float('inf')" || rhsLow.contains "float(\"-inf\")" ||
         rhsLow.contains "float('-inf')" || (rhsLow.contains "finfo" && rhsLow.contains ".min") then
        negInfVars := negInfVars.insert lhs true
      if rhsLow.contains "get_dtype_max" || rhsLow.contains "float(\"inf\")" ||
         rhsLow.contains "float('inf')" || (rhsLow.contains "finfo" && rhsLow.contains ".max") then
        posInfVars := posInfVars.insert lhs true
      if rhs.contains "[:, None]" && rhs.contains "[None, :]" && rhs.contains "&" then
        maskVars2D := maskVars2D.insert lhs true
        is2DKernel := true
      if rhs.contains "tl.maximum(" || rhs.contains "tl.clamp(" ||
         (rhs.contains "tl.where(" && (rhs.contains "== 0" || rhs.contains "<= 0" || rhs.contains "1e-")) ||
         rhs.contains "+ 1e-" || rhs.contains "+ eps" || rhs.contains "+ EPS" then
        clampedVars := clampedVars.insert lhs true

      -- 1. `lhs = tl.load(...)` (including `tl.load(...).to(...)`)
      if let some inner := extractCallInner? rhs "tl.load" then
        let args := splitTopPyArgs inner
        let ptrExpr := args[0]?.getD ""
        if ptrExpr.contains "[:, None]" && ptrExpr.contains "[None, :]" then
          is2DKernel := true
        let maskOpt := findKwArg? args "mask"
        let otherOpt := findKwArg? args "other"
        let padOpt := findKwArg? args "padding_option"
        let bCheck := findKwArg? args "boundary_check"
        let mSpec :=
          if bCheck.isSome then .masked1D 0
          else if args.size == 1 && !ptrExpr.contains "arange" && !ptrExpr.contains "[:, None]" &&
                  !rhs.contains "off_c" && !rhs.contains "offs" then
            -- Scalar pointer load (`tl.load(scalar_ptr + pid * stride)`) has 1 active lane and 0 tail lanes
            .masked1D 0
          else
            classifyMaskExpr ptrExpr maskOpt maskVars2D
        let pSpec :=
          if mSpec == .unmasked then .zero
          else if let some po := padOpt then
            if (po.toLower).contains "zero" then .zero else classifyPadExpr otherOpt negInfVars posInfVars
          else classifyPadExpr otherOpt negInfVars posInfVars
        let pWidth : PtrIdxWidth := if hasInt64 then .i64 else .i32
        let rId := nextReg; nextReg := nextReg + 1
        regMap := regMap.insert lhs rId
        if pSpec == .negInf then negInfRegs := negInfRegs.insert rId true
        opsWithLines := opsWithLines.push (ln, .tlLoad rId mSpec pSpec pWidth)

      -- 1b. Standalone `lhs = tl.abs(x)`
      else if rhs.startsWith "tl.abs(" then
        if let some innerAbs := extractCallInner? rhs "tl.abs" then
          if let some srcId := regMap.get? (trimStr innerAbs) then
            let rId := nextReg; nextReg := nextReg + 1
            regMap := regMap.insert lhs rId
            opsWithLines := opsWithLines.push (ln, .tlAbs rId srcId)

      -- 2. `lhs = tl.where(cond, x, pad)`
      else if let some inner := extractCallInner? rhs "tl.where" then
        let args := splitTopPyArgs inner
        if args.size ≥ 3 then
          let tArg := args[1]!
          let fArg := args[2]!
          if let some srcId := regMap.get? tArg then
            let pSpec := classifyPadExpr (some fArg) negInfVars posInfVars
            let rId := nextReg; nextReg := nextReg + 1
            regMap := regMap.insert lhs rId
            opsWithLines := opsWithLines.push (ln, .tlWhereMask rId srcId pSpec)
          if args[0]!.contains "== 0" || args[0]!.contains "-inf" then
            clampedVars := clampedVars.insert lhs true

      -- 2b. Online / row / LSE-merge softmax `tl.exp(x - m)` (checked BEFORE outer `tl.sum` so nested `tl.sum(..., tl.exp(logits - c))` is audited!)
      else if (rhs.contains "tl.exp(" || rhs.contains "exp2(") &&
              (rhs.contains "-" || negInfVars.toList.any (fun (k, _) => containsPyIdentWord rhs k)) then
        let mut matchedSrc : Option Nat := none
        for (vnm, rIdSrc) in regMap.toList do
          if negInfRegs.contains rIdSrc && containsPyIdentWord rhs vnm then
            matchedSrc := some rIdSrc
            break
        if matchedSrc.isNone then
          for (vnm, rIdSrc) in regMap.toList do
            if containsPyIdentWord rhs vnm then
              matchedSrc := some rIdSrc
              break
        if let some rIdSrc := matchedSrc then
          let isNegInfSource := negInfRegs.contains rIdSrc ||
            negInfVars.toList.any (fun (k, _) => containsPyIdentWord rhs k) ||
            rhs.contains "lse_max" || rhs.contains "max_lse"
          let hasSubtrahendClamp := clampedVars.toList.any (fun (cv, _) => containsPyIdentWord rhs cv)
          let guarded := (rhs.contains "tl.where" && rhs.contains "-inf") ||
                         clampedVars.contains lhs || hasSubtrahendClamp || !isNegInfSource
          if !guarded then
            let effSrc ← do
              if negInfRegs.contains rIdSrc then pure rIdSrc
              else do
                let wId := nextReg; nextReg := nextReg + 1
                opsWithLines := opsWithLines.push (ln, .tlWhereMask wId rIdSrc .negInf)
                negInfRegs := negInfRegs.insert wId true
                pure wId
            let rId := nextReg; nextReg := nextReg + 1
            regMap := regMap.insert lhs rId
            opsWithLines := opsWithLines.push (ln, .tlSoftmax rId effSrc false)
          else
            let rId := nextReg; nextReg := nextReg + 1
            regMap := regMap.insert lhs rId
            opsWithLines := opsWithLines.push (ln, .tlSoftmax rId rIdSrc true)

      -- 3. `lhs = tl.max / tl.min / tl.sum / tl.prod(...)`
      else if rhs.contains "tl.max(" || rhs.contains "tl.min(" || rhs.contains "tl.sum(" || rhs.contains "tl.prod(" then
        let (fnNm, rKind) :=
          if rhs.contains "tl.max(" then ("tl.max", ReduceKind.max)
          else if rhs.contains "tl.min(" then ("tl.min", ReduceKind.min)
          else if rhs.contains "tl.prod(" then ("tl.prod", ReduceKind.prod)
          else ("tl.sum", ReduceKind.sum)
        if let some inner := extractCallInner? rhs fnNm then
          let args := splitTopPyArgs inner
          let arg0 := args[0]?.getD ""
          let srcId? : Option Nat :=
            if let some innerAbs := extractCallInner? arg0 "tl.abs" then
              lookupBaseReg? regMap innerAbs
            else
              lookupBaseReg? regMap arg0
          if let some baseId := srcId? then
            let mut redInput := baseId
            if arg0.contains "tl.abs(" then
              let absId := nextReg; nextReg := nextReg + 1
              opsWithLines := opsWithLines.push (ln, .tlAbs absId baseId)
              redInput := absId
            let rId := nextReg; nextReg := nextReg + 1
            regMap := regMap.insert lhs rId
            if rKind == .max && arg0.contains "tl.abs(" then
              amaxRegs := amaxRegs.insert rId true
            opsWithLines := opsWithLines.push (ln, .tlReduce rId redInput rKind)

      -- 4. `lhs = tl.dot(a, b, ...)` or `lhs += tl.dot(dY.T.to(x.dtype), x)`
      else if let some inner := extractCallInner? rhs "tl.dot" then
        let args := splitTopPyArgs inner
        if args.size ≥ 2 then
          if let (some aId, some bId) := (lookupBaseReg? regMap args[0]!, lookupBaseReg? regMap args[1]!) then
            let rId := nextReg; nextReg := nextReg + 1
            regMap := regMap.insert lhs rId
            opsWithLines := opsWithLines.push (ln, .tlDot rId aId bId)

      -- 5b. Propagate `-inf`-capable LSE delta `p_lse = p_lse - max_lse`
      else if rhs.contains "max_lse" && rhs.contains "-" then
        negInfVars := negInfVars.insert lhs true

      -- 6. Dynamic quantization `x / scale` or `x * inv_scale` using an unguarded `amax` register
      else if (rhs.contains "/" || rhs.contains "*") && !amaxRegs.isEmpty then
        for (vnm, srcId) in regMap.toList do
          if !amaxRegs.contains srcId && containsPyIdentWord rhs vnm then
            for (amNm, amId) in regMap.toList do
              if amaxRegs.contains amId && containsPyIdentWord rhs amNm then
                let clamped := clampedVars.contains amNm || rhs.contains "1e-" || rhs.contains "eps" || rhs.contains "tl.maximum" || rhs.contains "tl.where"
                let rId := nextReg; nextReg := nextReg + 1
                regMap := regMap.insert lhs rId
                opsWithLines := opsWithLines.push (ln, .tlDynamicQuant rId srcId amId clamped)
                break

      -- 7. Multiplicative masking `x * mask` on a `-inf`-padded register
      else if rhs.contains "*" && rhs.contains "mask" then
        for (vnm, srcId) in regMap.toList do
          if negInfRegs.contains srcId && containsPyIdentWord rhs vnm then
            let rId := nextReg; nextReg := nextReg + 1
            regMap := regMap.insert lhs rId
            opsWithLines := opsWithLines.push (ln, .tlMulMaskZero rId srcId)
            break

    -- 8. `tl.store(ptr, val, mask=...)`
    if st.startsWith "tl.store(" || st.contains " tl.store(" then
      if let some inner := extractCallInner? st "tl.store" then
        let args := splitTopPyArgs inner
        if args.size ≥ 2 then
          let ptrExpr := args[0]!
          let valExpr := args[1]!
          let maskOpt := findKwArg? args "mask"
          let bCheck := findKwArg? args "boundary_check"
          let mSpec :=
            if bCheck.isSome then .masked1D 0
            else if !ptrExpr.contains "arange" && !ptrExpr.contains "[:, None]" then .masked1D 0
            else classifyMaskExpr ptrExpr maskOpt maskVars2D
          let pWidth : PtrIdxWidth := if hasInt64 then .i64 else .i32
          if let some srcId := regMap.get? valExpr then
            opsWithLines := opsWithLines.push (ln, .tlStore srcId mSpec pWidth)

  let mut body : List TileOp :=
    if hasEarlyZeroGuard then [.guardReturnIfZeroDim 0] else []
  body := body ++ (opsWithLines.toList.map (·.2))

  let hasUnguardedSoftmax := opsWithLines.any fun (_, op) =>
    match op with | .tlSoftmax _ _ false => true | _ => false

  let tk : TileKernel := {
    numDims := if is2DKernel then 2 else 1
    supportsEmptyDim := hasEarlyZeroGuard || hasUnguardedSoftmax
    supportsTailTiles := true
    supportsLargeTensors := false
    supportsNegativeInputs := true
    supportsZeroInputs := true
    body := body
  }

  let grid := enumerateLaunchGrid tk
  let mut findings : Array TritonFinding := #[]
  for pt in grid do
    if !(checkTileBodyAt pt {} tk.body) then
      -- Pinpoint exact failing instruction line
      let mut st : TileExecState := {}
      for (ln, op) in opsWithLines do
        if !(stepTileOpSafe pt st op) then
          let (code, msg) :=
            match op with
            | .tlReduce _ _ .max =>
                ("TRITON_MAX_PAD_IDENTITY_BUG",
                 "`tl.max` over `tl.load(..., mask=..., other=0.0 / omitted)` corrupts negative or tail-padded inputs (requires `other=-float('inf')`).")
            | .tlReduce _ _ .min =>
                ("TRITON_MIN_PAD_IDENTITY_BUG",
                 "`tl.min` over `tl.load(..., mask=..., other=0.0 / omitted)` corrupts positive or tail-padded inputs (requires `other=float('inf')`).")
            | .tlReduce _ _ .sum =>
                ("TRITON_SUM_UNINIT_OR_INF_PAD",
                 "`tl.sum` over `tl.load` missing `other=0.0` injects uninitialized / `±inf` tail lanes into the sum.")
            | .tlReduce _ _ .prod =>
                ("TRITON_PROD_PAD_IDENTITY_BUG",
                 "`tl.prod` over `tl.load(..., mask=..., other=0.0 / omitted)` zeroes or corrupts partial tiles (requires `other=1.0`).")
            | .tlDot _ _ _ =>
                ("TRITON_DOT_UNZEROED_TAIL",
                 "`tl.dot` consumes `tl.load` without `other=0.0`, multiplying uninitialized or `±inf` tail lanes (`0 * inf = NaN`).")
            | .tlLoad _ _ _ _ =>
                ("TRITON_UNMASKED_TAIL_LOAD",
                 "Unmasked or 1D-undermasked `tl.load` reads out-of-bounds global memory on non-divisible tail tiles.")
            | .tlStore _ _ _ =>
                ("TRITON_STORE_OOB_OR_NAN",
                 "`tl.store` either writes out-of-bounds without `mask=` or stores `NaN` / uninitialized register values.")
            | .tlMulMaskZero _ _ =>
                ("TRITON_MUL_MASK_NEGINF_NAN",
                 "Multiplicative masking `x * mask` on `-inf`-padded lanes produces IEEE-754 `0.0 * (-inf) = NaN` (use `tl.where`).")
            | .tlSoftmax _ _ _ =>
                ("TRITON_ALL_MASKED_SOFTMAX_NAN",
                 "Online/row softmax `exp(x - m)` without guarding all-masked `m == -inf` produces `(-inf) - (-inf) = NaN`.")
            | .tlDynamicQuant _ _ _ _ =>
                ("TRITON_ZERO_ROW_QUANT_NAN",
                 "Dynamic quantization divides by unguarded `amax = tl.max(tl.abs(x))` (`0.0` on zero rows -> `0 * inf = NaN`).")
            | _ =>
                ("TRITON_TILE_SEMANTIC_BUG", "High-level Tile/Triton semantic safety violation.")
          if !(findings.any (fun f => f.line == ln && f.code == code)) then
            findings := findings.push { line := ln, code := code, witness := pt, message := msg }
          break
        st := stepTileOpNext pt st op

  let gSafe := checkTileGridSafe tk
  return {
    sourcePath := srcPath.toString
    kernelName := kName
    startLine := startLine
    opCount := tk.body.length
    tileKernel := tk
    gridSafe := gSafe
    findings := findings
    verdict := if gSafe then "EMITTED" else "FAIL"
  }

/-- Extracts all `@triton.jit` (and post-decorated `fn = triton.jit(fn)`) functions from a `.py` file and audits each one. -/
def parseAndAuditTritonPy (pyPath : System.FilePath) : IO (Array TritonKernelAudit) := do
  let raw ← IO.FS.readFile pyPath
  let lines := (raw.splitOn "\n").toArray
  let n := lines.size
  let mut postJitNames : Std.HashMap String Bool := Std.HashMap.emptyWithCapacity 8
  for ln in lines do
    let cl := trimStr (stripPyComment ln)
    if let some inner := extractCallInner? cl "triton.jit" then
      let fnNm := trimStr ((inner.splitOn ",")[0]?.getD "")
      if !fnNm.isEmpty then postJitNames := postJitNames.insert fnNm true
  let mut out : Array TritonKernelAudit := #[]
  let mut i : Nat := 0
  let mut sawTritonJit := false
  while i < n do
    let tr := trimStr (stripPyComment lines[i]!)
    if tr.startsWith "@triton.jit" || tr.startsWith "@triton_jit" || tr.startsWith "@jit" then
      sawTritonJit := true
      i := i + 1
    else if sawTritonJit && tr.startsWith "@" then
      let mut decDepth : Int := 0
      while i < n do
        let dClean := stripPyComment lines[i]!
        let op := Int.ofNat (dClean.toList.filter (fun c => c == '(' || c == '{' || c == '[')).length
        let cl := Int.ofNat (dClean.toList.filter (fun c => c == ')' || c == '}' || c == ']')).length
        decDepth := decDepth + op - cl
        i := i + 1
        if decDepth ≤ 0 then break
    else if tr.startsWith "def " then
      let afterDefPeek := trimStr (tr.drop 4).toString
      let kNamePeek := trimStr ((afterDefPeek.splitOn "(")[0]?.getD "")
      if sawTritonJit || postJitNames.contains kNamePeek then
        let defIndent := indentSpaces lines[i]!
        let kName := if kNamePeek.isEmpty then "triton_kernel" else kNamePeek
        let defStart := i
        -- Advance past multi-line signature `def foo(...):`
        let mut sigParen : Int := 0
        while i < n do
          let lClean := stripPyComment lines[i]!
          let op := Int.ofNat (lClean.toList.filter (· == '(')).length
          let cl := Int.ofNat (lClean.toList.filter (· == ')')).length
          sigParen := sigParen + op - cl
          i := i + 1
          if sigParen ≤ 0 && (trimStr lClean).endsWith ":" then break
        let bodyStart := i
        while i < n do
          let rawLn := lines[i]!
          let cleanLn := trimStr (stripPyComment rawLn)
          if !cleanLn.isEmpty && indentSpaces rawLn ≤ defIndent then
            break
          i := i + 1
        let stmts := joinLogicalPyStatements lines bodyStart i
        out := out.push (parseSingleTritonKernel pyPath kName (defStart + 1) stmts)
        sawTritonJit := false
      else
        i := i + 1
    else
      if !tr.isEmpty && !tr.startsWith "#" then
        sawTritonJit := false
      i := i + 1
  return out

-- ===========================================================================
-- 2. Lean 4 Certificate & Counterexample-Refutation Emitter for `TritonSem`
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

private def maskSpecToLean : TileMaskSpec → String
  | .unmasked => "TileMaskSpec.unmasked"
  | .masked1D d => s!"(TileMaskSpec.masked1D {d})"
  | .masked2DFull r c => s!"(TileMaskSpec.masked2DFull {r} {c})"
  | .masked2DRowOnly r c => s!"(TileMaskSpec.masked2DRowOnly {r} {c})"
  | .masked2DColOnly r c => s!"(TileMaskSpec.masked2DColOnly {r} {c})"

private def reduceKindToLean : ReduceKind → String
  | .max => "ReduceKind.max"
  | .min => "ReduceKind.min"
  | .sum => "ReduceKind.sum"
  | .prod => "ReduceKind.prod"

private def tileOpToLean (op : TileOp) : String :=
  let bs (b : Bool) := if b then "true" else "false"
  match op with
  | .guardReturnIfZeroDim d => s!"(TileOp.guardReturnIfZeroDim {d})"
  | .tlLoad dst m p w => s!"(TileOp.tlLoad {dst} {maskSpecToLean m} {padSpecToLean p} {ptrWidthToLean w})"
  | .tlStore src m w => s!"(TileOp.tlStore {src} {maskSpecToLean m} {ptrWidthToLean w})"
  | .tlWhereMask dst src p => s!"(TileOp.tlWhereMask {dst} {src} {padSpecToLean p})"
  | .tlMulMaskZero dst src => s!"(TileOp.tlMulMaskZero {dst} {src})"
  | .tlReduce dst src k => s!"(TileOp.tlReduce {dst} {src} {reduceKindToLean k})"
  | .tlDot dst l r => s!"(TileOp.tlDot {dst} {l} {r})"
  | .tlAbs dst src => s!"(TileOp.tlAbs {dst} {src})"
  | .tlSoftmax dst src g => s!"(TileOp.tlSoftmax {dst} {src} {bs g})"
  | .tlDynamicQuant dst src am c => s!"(TileOp.tlDynamicQuant {dst} {src} {am} {bs c})"
  | .tlDivByCount dst src d g => s!"(TileOp.tlDivByCount {dst} {src} {d} {bs g})"

private def launchPointToLean (pt : TileLaunchPoint) : String :=
  let bs (b : Bool) := if b then "true" else "false"
  s!"(TileLaunchPoint.mk {pt.dimZeroMask} {pt.dimTailMask} {bs pt.largeTensorOver2B} {scalarClassToLean pt.inputClass})"

def emitTritonCertLean (ka : TritonKernelAudit) (outPath : System.FilePath) : IO System.FilePath := do
  if let some p := outPath.parent then IO.FS.createDirAll p
  let ident := sanitizeIdent ka.kernelName
  let bs (b : Bool) := if b then "true" else "false"
  let tk := ka.tileKernel
  let bodyStr := "[" ++ String.intercalate ",\n    " (tk.body.map tileOpToLean) ++ "]"
  let mut lines : Array String := #[
    s!"/- Auto-generated High-Level Triton Tile Certificate for {ka.kernelName} -/",
    "module",
    "",
    "public import OpLean.Tile.TritonSem",
    "",
    "@[expose] public section",
    "",
    "set_option linter.all false",
    "",
    s!"namespace OpLean.Generated.Triton.{ident}",
    "",
    "open OpLean.Tile",
    "",
    s!"def tritonKernel : TileKernel := TileKernel.mk {tk.numDims} {bs tk.supportsEmptyDim} {bs tk.supportsTailTiles} {bs tk.supportsLargeTensors} {bs tk.supportsNegativeInputs} {bs tk.supportsZeroInputs}",
    s!"  {bodyStr}",
    ""
  ]
  if ka.gridSafe then
    lines := lines ++ #[
      "theorem triton_tile_grid_certified : checkTileGridSafe tritonKernel = true :=",
      "  Eq.refl true",
      ""
    ]
  else if let some f0 := ka.findings[0]? then
    lines := lines ++ #[
      s!"def bugWitness : TileLaunchPoint := {launchPointToLean f0.witness}",
      "",
      "theorem triton_kernel_bug_refuted : ¬ TileKernelSafe tritonKernel :=",
      "  @checkTileBugWitness_refutes tritonKernel bugWitness (Eq.refl true) (Eq.refl false)",
      ""
    ]
  lines := lines.push s!"end OpLean.Generated.Triton.{ident}"
  lines := lines.push ""
  IO.FS.writeFile outPath (String.intercalate "\n" lines.toList)
  return outPath

def auditTritonFile (pyPath outDir : System.FilePath) (runLean : Bool)
    (repoRoot : System.FilePath) : IO (Array TritonKernelAudit) := do
  let rawAudits ← parseAndAuditTritonPy pyPath
  let cachedEnv? ← if runLean then resolveLakeLeanEnv repoRoot else pure none
  let stem := sanitizeIdent (pyPath.fileStem.getD "triton")
  let mut out : Array TritonKernelAudit := Array.mkEmpty rawAudits.size
  for ka in rawAudits do
    let kId := sanitizeIdent ka.kernelName
    let cp ← emitTritonCertLean ka (outDir / s!"{stem}_{kId}_triton_cert.lean")
    if runLean then
      let t0 ← IO.monoMsNow
      let (ok, lout) ← runLeanCertWithEnv cp repoRoot cachedEnv?
      let dt := ((← IO.monoMsNow) - t0).toFloat / 1000.0
      let verd :=
        if ka.gridSafe then (if ok then "PROVED" else "ERROR")
        else (if ok then "FAIL" else "ERROR")
      out := out.push { ka with certPath := some cp.toString, verdict := verd, leanChecked := ok, leanOutput := lout, leanElapsedS := dt }
    else
      out := out.push { ka with certPath := some cp.toString }
  return out

-- ===========================================================================
-- 3. JSON-Driven `HwSpec` Loader for `UniversalAsync`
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

def TritonKernelAudit.toJson (ka : TritonKernelAudit) : Lean.Json :=
  let fs := ka.findings.map fun f =>
    Lean.Json.mkObj [
      ("line", Lean.Json.num f.line),
      ("code", Lean.Json.str f.code),
      ("dim_zero_mask", Lean.Json.num f.witness.dimZeroMask),
      ("dim_tail_mask", Lean.Json.num f.witness.dimTailMask),
      ("input_class", Lean.Json.str (scalarClassToLean f.witness.inputClass)),
      ("message", Lean.Json.str f.message)
    ]
  Lean.Json.mkObj [
    ("source_path", Lean.Json.str ka.sourcePath),
    ("kernel_name", Lean.Json.str ka.kernelName),
    ("start_line", Lean.Json.num ka.startLine),
    ("op_count", Lean.Json.num ka.opCount),
    ("grid_safe", Lean.Json.bool ka.gridSafe),
    ("verdict", Lean.Json.str ka.verdict),
    ("lean_checked", Lean.Json.bool ka.leanChecked),
    ("lean_elapsed_s", jsonFloat ka.leanElapsedS),
    ("cert_path", jsonOptStr ka.certPath),
    ("findings", Lean.Json.arr fs)
  ]

-- ===========================================================================
-- 4. Low-Level `UniversalAsync` Auditor & Lean 4 Certificate Emitter
-- ===========================================================================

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

private def parseFirstNatIn (s : String) (defaultVal : Nat) : Nat := Id.run do
  let mut digits : List Char := []
  let mut started := false
  for c in s.toList do
    if c.isDigit then
      started := true
      digits := c :: digits
    else if started then
      break
  if digits.isEmpty then return defaultVal
  return (String.ofList digits.reverse).toNat?.getD defaultVal

private def parseFirstVgprBit (s : String) : Nat := Id.run do
  let parts := s.splitOn "v"
  for idx in [1 : parts.length] do
    let prev := parts[idx - 1]!
    let prevOk := match prev.toList.reverse.head? with
      | none => true
      | some c => !(c.isAlphanum || c == '_')
    if prevOk then
      let sub := parts[idx]!
      let ds := sub.toList.takeWhile (·.isDigit)
      if !ds.isEmpty then
        let regIdx := (String.ofList ds).toNat?.getD 0
        return (1 <<< (regIdx % 16))
  return 1

/-- Parses CUDA C++ (`.cu`/`.cuh`), PTX (`.ptx`), or AMDGPU assembly (`.s`) into a
`UniversalCfg` alongside source line annotations for diagnostics. -/
def parseUniversalSource (raw : String) : UniversalCfg × Array (Nat × UAsyncOp) := Id.run do
  let lines := (raw.splitOn "\n").toArray
  let mut preOps : Array (Nat × UAsyncOp) := #[]
  let mut postOps : Array (Nat × UAsyncOp) := #[]
  let mut condTx? : Option (Nat × Nat) := none  -- `(line, txBytes)` when predicated TMA splits CFG
  let mut seenExpectTx := false
  let mut expectBraceDepth : Int := 0
  let mut braceDepth : Int := 0
  let mut tempMap : Std.HashMap String Nat := Std.HashMap.emptyWithCapacity 8
  let mut nextRegion : Nat := 0

  for idx in [0 : lines.size] do
    let ln := idx + 1
    let noSlash := (stripLineComment lines[idx]! "//").1
    let clean := trimStr noSlash
    if clean.isEmpty || clean.startsWith "#" || clean.startsWith "/*" || clean.startsWith "*" then
      continue
    let opens := Int.ofNat (clean.toList.filter (· == '{')).length
    let closes := Int.ofNat (clean.toList.filter (· == '}')).length
    let curDepth := braceDepth
    braceDepth := max 0 (braceDepth + opens - closes)

    let pushOp (op : UAsyncOp) (arr : Array (Nat × UAsyncOp)) : Array (Nat × UAsyncOp) :=
      arr.push (ln, op)

    -- 1. CTA-wide barriers (`__syncthreads()`, `bar.sync`, `cg::sync`, `s_barrier`)
    if clean.contains "__syncthreads(" || clean.contains "bar.sync" ||
       clean.contains "__barrier_sync" || clean.contains "s_barrier" ||
       (clean.contains ".sync(" && !clean.contains "warp") then
      if condTx?.isSome then postOps := pushOp .ctaBarrier postOps
      else preOps := pushOp .ctaBarrier preOps

    -- 2. Warp-local sync (`__syncwarp`, `bar.warp.sync`)
    else if clean.contains "__syncwarp" || clean.contains "bar.warp.sync" then
      if condTx?.isSome then postOps := pushOp .warpSync postOps
      else preOps := pushOp .warpSync preOps

    -- 3. Proxy fence (`wgmma.fence.sync.aligned`, `tcgen05.fence`)
    else if clean.contains "wgmma.fence" || clean.contains "tcgen05.fence" then
      if condTx?.isSome then postOps := pushOp .proxyFence postOps
      else preOps := pushOp .proxyFence preOps

    -- 3b. GPU-scope release/acq_rel fence (`__threadfence()`, `fence.acq_rel.gpu`)
    else if clean.contains "__threadfence(" || clean.contains "fence.acq_rel.gpu" ||
            clean.contains "fence.sc.gpu" then
      if condTx?.isSome then postOps := pushOp .gpuReleaseFence postOps
      else preOps := pushOp .gpuReleaseFence preOps

    -- 3c. Cross-CTA split-K global zeroing + lock release (`C[...] = {0, 0, 0, 0}`, `locks[...] = ...`)
    else if clean.contains "locks[" &&
            ((splitOnce? clean "locks[").map (fun (_, r) => r.contains "=" && !r.contains "==") == some true) then
      let isRel := clean.contains "release.gpu" || clean.contains "atomicExch"
      let op := UAsyncOp.crossCtaSignal isRel
      if condTx?.isSome then postOps := pushOp op postOps
      else preOps := pushOp op preOps
    else if clean.contains "C[" && clean.contains "= {0" then
      if condTx?.isSome then postOps := pushOp .globalDataWrite postOps
      else preOps := pushOp .globalDataWrite preOps

    -- 4a. Unprotected shared-memory `block_reduce_sum(...)` / `blockReduceSumV2(...)` call (`smem` write -> `__syncthreads()` -> `smem` read, no trailing barrier!)
    else if (clean.contains "block_reduce_sum(" || clean.contains "blockReduceSumV2") &&
            !clean.contains "float block_reduce_sum(" && !clean.contains "void blockReduceSumV2" &&
            !clean.contains "__device__" then
      let ops3 := [UAsyncOp.sharedAccess 1 false true, UAsyncOp.ctaBarrier, UAsyncOp.sharedAccess 1 true false]
      for op in ops3 do
        if condTx?.isSome then postOps := pushOp op postOps
        else preOps := pushOp op preOps
      -- If inside a loop without CTA barrier (`minimax_reduce_rms_kernel_lamport`), model loop back-edge second iteration
      if clean.contains "blockReduceSumV2" then
        for op in ops3 do
          if condTx?.isSome then postOps := pushOp op postOps
          else preOps := pushOp op preOps

    -- 4b. CTA-wide CUB collective `TempStorage` access (`BlockReduce(temp_storage)`, `BlockScan`, `BlockRadixSort`, `BlockExchange`)
    else if (clean.contains "BlockReduce" || clean.contains "BlockScan" ||
             clean.contains "BlockRadixSort" || clean.contains "BlockExchange") &&
            clean.contains "(" && !clean.contains "typedef" && !clean.contains "using " &&
            !clean.contains "TempStorage" then
      let inner :=
        (extractCallInner? clean "BlockReduce") <|>
        (extractCallInner? clean "BlockScan") <|>
        (extractCallInner? clean "BlockRadixSort") <|>
        (extractCallInner? clean "BlockExchange")
      let storageKey := trimStr (inner.getD "default_temp_storage")
      let bit ← match tempMap.get? storageKey with
        | some b => pure b
        | none => do
            let b := 1 <<< nextRegion
            nextRegion := nextRegion + 1
            tempMap := tempMap.insert storageKey b
            pure b
      let op := UAsyncOp.sharedAccess bit true true
      if condTx?.isSome then postOps := pushOp op postOps
      else preOps := pushOp op preOps

    -- 5. `mbarrier` expected-bytes arrival (`mbarrier.arrive.expect_tx`, `barrier_arrive_tx`)
    else if clean.contains "expect_tx" || clean.contains "barrier_arrive_tx" then
      let bytes := parseFirstNatIn ( (splitOnce? clean ",").map (·.2) |>.getD clean ) 8192
      seenExpectTx := true
      expectBraceDepth := curDepth
      let op := UAsyncOp.mbarArriveExpect 1 bytes
      if condTx?.isSome then postOps := pushOp op postOps
      else preOps := pushOp op preOps

    -- 6. TMA / bulk async transaction (`cp.async.bulk`, `tma_load`)
    else if clean.contains "cp.async.bulk" || clean.contains "tma_load" then
      let bytes := parseFirstNatIn ( (splitOnce? clean "],").map (·.2) |>.getD clean ) 8192
      let isPred := clean.startsWith "@" || (seenExpectTx && curDepth > expectBraceDepth)
      if isPred && seenExpectTx && condTx?.isNone then
        condTx? := some (ln, bytes)
      else
        let op := UAsyncOp.mbarAsyncTx 1 bytes true
        if condTx?.isSome then postOps := pushOp op postOps
        else preOps := pushOp op preOps

    -- 7. `mbarrier` consumer wait (`mbarrier.try_wait`, `mbarrier.test_wait`, `wait_barrier`)
    else if clean.contains "mbarrier.try_wait" || clean.contains "mbarrier.test_wait" ||
            clean.contains "wait_barrier" then
      let badParity := clean.contains ", 0)" || clean.contains ", 0;"
      let op := UAsyncOp.mbarWait 1 badParity
      if condTx?.isSome then postOps := pushOp op postOps
      else preOps := pushOp op preOps

    -- 8. NVIDIA `cp.async` & `wgmma` / `tcgen05`
    else if clean.contains "cp.async.wait_all" then
      let op := UAsyncOp.waitQueue 0 0
      if condTx?.isSome then postOps := pushOp op postOps else preOps := pushOp op preOps
    else if clean.contains "cp.async.wait_group" || clean.contains "__pipeline_wait_prior" then
      let n := parseFirstNatIn clean 0
      let op := UAsyncOp.waitQueue 0 n
      if condTx?.isSome then postOps := pushOp op postOps else preOps := pushOp op preOps
    else if clean.contains "cp.async.ca" || clean.contains "cp.async.cg" || clean.contains "__pipeline_memcpy_async" then
      let op := UAsyncOp.issueAsync 0 0 1 0 1 false
      if condTx?.isSome then postOps := pushOp op postOps else preOps := pushOp op preOps
    else if clean.contains "wgmma.wait_group" then
      let n := parseFirstNatIn clean 0
      let op := UAsyncOp.waitQueue 1 n
      if condTx?.isSome then postOps := pushOp op postOps else preOps := pushOp op preOps
    else if clean.contains "wgmma.mma_async" || clean.contains "tcgen05.mma" then
      let op := UAsyncOp.issueAsync 1 0 2 1 0 true
      if condTx?.isSome then postOps := pushOp op postOps else preOps := pushOp op preOps

    -- 9. AMDGPU / generic async queue instructions (`buffer_load`, `global_load`, `ds_read`, `ds_write`, `s_waitcnt`, `v_add`)
    else if clean.startsWith "buffer_load" || clean.startsWith "global_load" then
      let wBit := parseFirstVgprBit clean
      let op := UAsyncOp.issueAsync 0 0 wBit 0 0 false
      if condTx?.isSome then postOps := pushOp op postOps else preOps := pushOp op preOps
    else if clean.startsWith "ds_read" then
      let wBit := parseFirstVgprBit clean
      let op := UAsyncOp.issueAsync 1 0 wBit 1 0 false
      if condTx?.isSome then postOps := pushOp op postOps else preOps := pushOp op preOps
    else if clean.startsWith "ds_write" then
      let rBit := parseFirstVgprBit clean
      let op := UAsyncOp.issueAsync 1 rBit 0 0 1 false
      if condTx?.isSome then postOps := pushOp op postOps else preOps := pushOp op preOps
    else if clean.startsWith "s_waitcnt" then
      if let some (_, rhs) := splitOnce? clean "vmcnt(" then
        let n := parseFirstNatIn rhs 0
        let op := UAsyncOp.waitQueue 0 n
        if condTx?.isSome then postOps := pushOp op postOps else preOps := pushOp op preOps
      if let some (_, rhs) := splitOnce? clean "lgkmcnt(" then
        let n := parseFirstNatIn rhs 0
        let op := UAsyncOp.waitQueue 1 n
        if condTx?.isSome then postOps := pushOp op postOps else preOps := pushOp op preOps
    else if clean.startsWith "v_add" || clean.startsWith "v_fma" || clean.startsWith "v_mul" then
      let rwBit := parseFirstVgprBit clean
      let op := UAsyncOp.syncAlu rwBit rwBit false
      if condTx?.isSome then postOps := pushOp op postOps else preOps := pushOp op preOps

  let allLinear := preOps ++ postOps
  match condTx? with
  | none =>
      let cfg : UniversalCfg := [{ ops := allLinear.toList.map (·.2), succs := [] }]
      return (cfg, allLinear)
  | some (txLn, txBytes) =>
      let bb0 : UniversalBlock := { ops := preOps.toList.map (·.2), succs := [1, 2] }
      let bb1 : UniversalBlock := { ops := [.mbarAsyncTx 1 txBytes true], succs := [3] }
      let bb2 : UniversalBlock := { ops := [.mbarAsyncTx 1 txBytes false], succs := [3] }
      let bb3 : UniversalBlock := { ops := postOps.toList.map (·.2), succs := [] }
      let diagOps := preOps ++ #[(txLn, .mbarAsyncTx 1 txBytes false)] ++ postOps
      return ([bb0, bb1, bb2, bb3], diagOps)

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

/-- Computes an inductive `PosTrie UState` invariant for `UniversalCfg` when safe. -/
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

/-- Finds a concrete `UniversalFailWitness` path refuting `UniversalCfgSafe` via bounded BFS. -/
def findUniversalFailWitness (spec : HwSpec) (cfg : UniversalCfg) : Option UniversalFailWitness := Id.run do
  if cfg.isEmpty then return none
  let mut queue : Array (Nat × UState × List Nat) := #[(0, emptyUState, [0])]
  let mut head : Nat := 0
  let maxSteps := 64
  while head < queue.size && head < maxSteps do
    let (pc, st, path) := queue[head]!
    head := head + 1
    if let some bb := cfg[pc]? then
      match concreteExecBlockSafe spec st bb.ops with
      | none =>
          let w : UniversalFailWitness := { blocks := path }
          if checkUniversalFailWitness spec cfg w then return some w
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

def auditUniversalFile (srcPath specPath outDir : System.FilePath) (runLean : Bool)
    (repoRoot : System.FilePath) : IO UniversalAuditResult := do
  let spec ← loadHwSpecJson specPath
  let raw ← IO.FS.readFile srcPath
  let (cfg, diagOps) := parseUniversalSource raw
  let trie? := solveUniversalTrie spec cfg
  let mut findings : Array UniversalFinding := #[]
  let mut wBlocks : List Nat := []
  if trie?.isNone then
    if let some w := findUniversalFailWitness spec cfg then
      wBlocks := w.blocks
    let mut st := emptyUState
    for (ln, op) in diagOps do
      if !(stepUniversalSafe spec st op) then
        let (code, msg) :=
          match op with
          | .sharedAccess _ _ _ =>
              ("UNIVERSAL_SHARED_TEMP_STORAGE_RACE",
               "CTA-wide shared memory / `cub::TempStorage` reused across warps without an intervening CTA barrier (`__syncthreads()`).")
          | .mbarWait _ _ =>
              ("UNIVERSAL_MBARRIER_EXPECT_TX_OR_PARITY_BUG",
               "`mbarrier` wait reached with non-zero byte deficit (predicated TMA skipped `expect_tx` bytes) or stale phase parity.")
          | .issueAsync _ _ _ _ _ _ =>
              ("UNIVERSAL_ASYNC_QUEUE_OR_FENCE_HAZARD",
               s!"Asynchronous queue RAW/WAW or missing proxy fence violation under `{spec.archName}`.")
          | .ctaBarrier =>
              ("UNIVERSAL_BARRIER_UNDRAINED_SHARED_WRITE",
               "CTA barrier reached while asynchronous shared-memory writes remain in flight.")
          | .crossCtaSignal _ =>
              ("UNIVERSAL_CROSS_CTA_MISSING_RELEASE_FENCE",
               "Cross-CTA lock/flag published via relaxed store after `__syncthreads()` without GPU-scope `__threadfence()` / `.release.gpu`.")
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
