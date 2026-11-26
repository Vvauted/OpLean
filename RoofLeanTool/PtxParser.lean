/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

import RoofLeanTool.Common

namespace RoofLeanTool

structure PtxOp where
  line : Nat
  kind : String
  opcode : String
  raw : String
  operands : Array String := #[]
  expectTxBytes? : Option Nat := none
  parityOperand? : Option String := none
  parityImm? : Option Nat := none
  tmaBytes? : Option Nat := none
  deriving Repr, Inhabited

structure PtxIssue where
  line : Nat
  severity : String := "FAIL"
  code : String
  message : String
  deriving Repr, Inhabited

structure PtxKernelIR where
  sourcePath : String
  kernelName : String
  targetSm : String
  sharedBytes : Nat := 0
  tileM : Nat := 32
  tileN : Nat := 32
  tileK : Nat := 32
  stages : Nat := 0
  expectTxBytes? : Option Nat := none
  tmaBytes? : Option Nat := none
  usesXorSwizzle : Bool := false
  hasPaddingStride : Bool := false
  mbarrierOps : Array PtxOp := #[]
  tmaOps : Array PtxOp := #[]
  wgmmaOps : Array PtxOp := #[]
  globalOps : Array PtxOp := #[]
  sharedOps : Array PtxOp := #[]
  syncOps : Array PtxOp := #[]
  loopRanges : Array (String × Nat × Nat) := #[]
  detectedIssues : Array PtxIssue := #[]
  deriving Inhabited

def PtxKernelIR.hasFailures (ir : PtxKernelIR) : Bool :=
  ir.detectedIssues.any (·.severity == "FAIL")

private def ptxTypeBytes (ty : String) : Nat :=
  match ty with
  | "b8" | "u8" => 1
  | "b16" | "u16" | "f16" | "bf16" => 2
  | "b32" | "u32" | "s32" | "f32" => 4
  | "b64" | "u64" => 8
  | _ => 1

private def ptxSplitOperands (stmt : String) : String × Array String :=
  let clean0 := dropRightWhile (trimStr stmt) (· == ';')
  let clean1 := trimStr clean0
  let clean :=
    if clean1.startsWith "@" then (splitFirstWs clean1).2 else clean1
  let (opcode, rest) := splitFirstWs clean
  if opcode.isEmpty then ("", #[])
  else if rest.isEmpty then (opcode, #[])
  else
    let ops := (rest.splitOn ",").map trimStr |>.filter (!·.isEmpty)
    (opcode, ops.toArray)

private def isIdentChar (c : Char) : Bool :=
  c.isAlphanum || c == '_' || c == '.' || c == '$'

private def parseSharedDecl? (code : String) : Option (Nat × String × Nat) :=
  if !code.startsWith ".shared" then none
  else
    let toks := splitWs code
    let rec findTy : List String → Option (String × List String)
      | [] => none
      | t :: ts =>
          if t.startsWith "." && t != ".shared" && t != ".align" then
            let ty := dropStr t 1
            if ["b8","u8","b16","u16","f16","bf16","b32","u32","s32","f32","b64","u64"].contains ty then
              some (ty, ts)
            else findTy ts
          else findTy ts
    match findTy toks with
    | none => none
    | some (ty, rest) =>
        match rest with
        | [] => none
        | symTok :: _ =>
            let cleanTok := dropRightWhile symTok (fun c => c == ';' || c == ',')
            match splitOnce? cleanTok "[" with
            | some (nm, br) =>
                let cntStr := (splitOnce? br "]").map (·.1) |>.getD "1"
                some (ptxTypeBytes ty, nm, (cntStr.toNat?).getD 1)
            | none => some (ptxTypeBytes ty, cleanTok, 1)

private def parseTileHint? (comment : String) : Option (Nat × Nat × Nat × Option Nat) :=
  match splitOnce? comment "@rooflean" with
  | none => none
  | some (_, rhs) =>
      match splitOnce? rhs "tile=" with
      | none => none
      | some (_, trhs) =>
          let tileTok := (splitWs trhs).headD ""
          match tileTok.splitOn "x" with
          | [sm, sn, sk] =>
              match sm.toNat?, sn.toNat?, sk.toNat? with
              | some tm, some tn, some tk =>
                  let stg? := match splitOnce? trhs "stages=" with
                    | some (_, sr) => ((splitWs sr).headD "").toNat?
                    | none => none
                  some (tm, tn, tk, stg?)
              | _, _, _ => none
          | _ => none

private def parseTmaBytesHint? (comment : String) : Option Nat :=
  let tryKey (k : String) : Option Nat :=
    match splitOnce? comment k with
    | none => none
    | some (_, rhs) =>
        let r := trimStr rhs
        if r.startsWith "=" then
          let afterEq := trimStr (dropStr r 1)
          let digits := String.ofList (afterEq.toList.takeWhile Char.isDigit)
          digits.toNat?
        else none
  tryKey "tma_bytes" <|> tryKey "bytes"

def parsePtxText (text : String) (sourcePath : String := "<memory>") : PtxKernelIR := Id.run do
  let lines := text.splitOn "\n"
  let mut targetSm := "unknown"
  let mut kernelName := "unnamed_kernel"
  let mut sharedBytes := 0
  let mut tileM := 32; let mut tileN := 32; let mut tileK := 32
  let mut hintedStages := 0

  let mut labelLines : List (String × Nat) := []
  let mut loopRanges : Array (String × Nat × Nat) := #[]
  let mut mbarrierOps : Array PtxOp := #[]
  let mut tmaOps : Array PtxOp := #[]
  let mut wgmmaOps : Array PtxOp := #[]
  let mut globalOps : Array PtxOp := #[]
  let mut sharedOps : Array PtxOp := #[]
  let mut syncOps : Array PtxOp := #[]

  let mut usesXorSwizzle := false
  let mut hasPaddingStride := false
  let mut hasParityXorToggle := false
  let mut mbarrierArraySizes : Array Nat := #[]
  let mut stride32SharedLines : Array Nat := #[]

  for (rawLine, idx0) in lines.zip (List.range lines.length) do
    let idx := idx0 + 1
    let rawTrim := trimStr rawLine
    let (code, comment) := stripLineComment rawLine "//"

    if !comment.isEmpty then
      if let some (tm, tn, tk, stg?) := parseTileHint? comment then
        tileM := tm; tileN := tn; tileK := tk
        if let some s := stg? then hintedStages := s

    if code.isEmpty then continue

    if code.startsWith ".target" then
      let rest := trimStr (dropStr code ".target".length)
      if rest.startsWith "sm_" then
        targetSm := (splitWs rest).headD targetSm
      continue

    if let some (_, erhs) := splitOnce? code ".entry" then
      let nmRaw := (splitWs erhs).headD ""
      let nm := String.ofList (nmRaw.toList.takeWhile isIdentChar)
      if !nm.isEmpty then kernelName := nm
      continue

    if let some (eb, symName, count) := parseSharedDecl? code then
      sharedBytes := sharedBytes + count * eb
      let sl := symName.toLower
      if sl.contains "bar" || sl.contains "mbar" then
        mbarrierArraySizes := mbarrierArraySizes.push count
      if count ≥ 33 && count % 33 == 0 then
        hasPaddingStride := true
      continue

    if code.endsWith ":" && !(code.contains " ") then
      let lbl := dropEndStr code 1
      labelLines := (lbl, idx) :: labelLines
      continue

    let codeNoPred :=
      if code.startsWith "@" then (splitFirstWs code).2 else code
    if (codeNoPred.startsWith "bra " || codeNoPred.startsWith "bra.uni ") && codeNoPred.endsWith ";" then
      let rest := trimStr (dropEndStr (splitFirstWs codeNoPred).2 1)
      if let some (_, startLn) := labelLines.find? (·.1 == rest) then
        if startLn < idx then
          loopRanges := loopRanges.push (rest, startLn, idx)
      continue

    let (opcode, operands) := ptxSplitOperands code
    if opcode.isEmpty then continue

    if opcode.startsWith "xor." then
      if operands.size ≥ 3 && parseNatLit? operands.back! == some 1 then
        hasParityXorToggle := true
      if (comment.toLower).contains "swiz" || operands.size ≥ 3 then
        usesXorSwizzle := true

    if opcode.startsWith "mul." && operands.size ≥ 3 then
      if let some imm := parseNatLit? operands.back! then
        if imm == 33 || imm == 132 then hasPaddingStride := true

    if opcode.startsWith "mbarrier.init" then
      mbarrierOps := mbarrierOps.push {
        line := idx, kind := "mbarrier_init", opcode := opcode, raw := rawTrim, operands := operands
      }
    else if opcode.startsWith "mbarrier.arrive.expect_tx" then
      let txVal := if operands.isEmpty then none else parseNatLit? operands.back!
      mbarrierOps := mbarrierOps.push {
        line := idx, kind := "mbarrier_expect_tx", opcode := opcode, raw := rawTrim,
        operands := operands, expectTxBytes? := txVal
      }
    else if opcode.startsWith "mbarrier.arrive" then
      mbarrierOps := mbarrierOps.push {
        line := idx, kind := "mbarrier_arrive", opcode := opcode, raw := rawTrim, operands := operands
      }
    else if opcode.startsWith "mbarrier.try_wait.parity" || opcode.startsWith "mbarrier.test_wait.parity" then
      let pOp := if operands.isEmpty then "" else operands.back!
      let pImm := parseNatLit? pOp
      mbarrierOps := mbarrierOps.push {
        line := idx, kind := "mbarrier_wait_parity", opcode := opcode, raw := rawTrim,
        operands := operands, parityOperand? := some pOp, parityImm? := pImm
      }
    else if opcode.startsWith "cp.async.bulk.tensor" || opcode.startsWith "cp.async.bulk" then
      let mut tBytes : Option Nat := if operands.isEmpty then none else parseNatLit? operands.back!
      if tBytes.isNone && !comment.isEmpty then
        tBytes := parseTmaBytesHint? comment
      tmaOps := tmaOps.push {
        line := idx, kind := "tma_copy", opcode := opcode, raw := rawTrim,
        operands := operands, tmaBytes? := tBytes
      }
    else if opcode.startsWith "wgmma.mma_async" || opcode.startsWith "wgmma." then
      wgmmaOps := wgmmaOps.push { line := idx, kind := "wgmma", opcode := opcode, raw := rawTrim, operands := operands }
    else if opcode.startsWith "bar.sync" || opcode.startsWith "bar.arrive" then
      syncOps := syncOps.push { line := idx, kind := "barrier", opcode := opcode, raw := rawTrim, operands := operands }
    else if opcode.startsWith "ld.global" || opcode.startsWith "st.global" then
      globalOps := globalOps.push { line := idx, kind := "global_mem", opcode := opcode, raw := rawTrim, operands := operands }
    else if opcode.startsWith "ld.shared" || opcode.startsWith "st.shared" then
      let cl := comment.toLower
      if cl.contains "stride32" || cl.contains "bank_conflict" then
        stride32SharedLines := stride32SharedLines.push idx
      sharedOps := sharedOps.push { line := idx, kind := "shared_mem", opcode := opcode, raw := rawTrim, operands := operands }

  let mut stages := hintedStages
  if stages == 0 && !mbarrierArraySizes.isEmpty then
    stages := mbarrierArraySizes.foldl max 0
  if stages == 0 && !mbarrierOps.isEmpty then
    let initCnt := mbarrierOps.foldl (fun acc o => if o.kind == "mbarrier_init" then acc + 1 else acc) 0
    if initCnt ≥ 2 then
      stages := if initCnt % 2 == 0 then max 1 (initCnt / 2) else initCnt

  let expectVals := mbarrierOps.filterMap fun op =>
    if op.kind == "mbarrier_expect_tx" then op.expectTxBytes? else none
  let tmaVals := tmaOps.filterMap (·.tmaBytes?)
  let expectTxBytes? := expectVals[0]?
  let tmaBytes? := tmaVals[0]?

  let mut issues : Array PtxIssue := #[]

  -- 1. Check expect_tx vs TMA bytes mismatch
  if !expectVals.isEmpty && !tmaVals.isEmpty then
    for op in mbarrierOps do
      if op.kind == "mbarrier_expect_tx" then
        if let some ev := op.expectTxBytes? then
          if let some mismatchTv := tmaVals.find? (· != ev) then
            issues := issues.push {
              line := op.line, severity := "FAIL", code := "MBARRIER_EXPECT_TX_MISMATCH",
              message := s!"mbarrier.arrive.expect_tx expects {ev} bytes, but cp.async.bulk transfers {mismatchTv} bytes (violates expect_tx_matches_tma)."
            }

  -- 2. Check stale constant parity in loops
  let inLoop (ln : Nat) : Bool :=
    loopRanges.any fun (_, s, e) => s ≤ ln && ln ≤ e

  for op in mbarrierOps do
    if op.kind == "mbarrier_wait_parity" then
      match op.parityImm? with
      | some pImm =>
          if inLoop op.line then
            issues := issues.push {
              line := op.line, severity := "FAIL", code := "MBARRIER_STALE_PARITY",
              message := s!"mbarrier.try_wait.parity uses constant parity {pImm} inside loop; violates parity_flips_on_stage_reuse and deadlocks on stage wrap-around."
            }
      | none =>
          if inLoop op.line && !hasParityXorToggle then
            issues := issues.push {
              line := op.line, severity := "FAIL", code := "MBARRIER_MISSING_PARITY_FLIP",
              message := "mbarrier.try_wait.parity uses register parity inside loop without an alternating xor ..., 1 phase toggle."
            }

  -- 3. Check pipeline stage count >= 2
  if !tmaOps.isEmpty && !wgmmaOps.isEmpty && stages < 2 then
    issues := issues.push {
      line := tmaOps[0]!.line, severity := "FAIL", code := "PIPELINE_INSUFFICIENT_STAGES",
      message := s!"Hopper TMA+WGMMA pipeline declares stages={stages} < 2; cannot overlap without WAR hazard."
    }

  -- 4. Unordered shared reuse
  let stLines := sharedOps.filter (·.opcode.startsWith "st.shared") |>.map (·.line)
  let ldLines := sharedOps.filter (·.opcode.startsWith "ld.shared") |>.map (·.line)
  let syncLines := (syncOps.map (·.line)) ++
    (mbarrierOps.filter (·.kind == "mbarrier_wait_parity") |>.map (·.line))
  if !stLines.isEmpty && !ldLines.isEmpty then
    let firstSt := stLines.foldl min stLines[0]!
    for ldLn in ldLines do
      if ldLn > firstSt && !(syncLines.any fun s => firstSt < s && s < ldLn) then
        issues := issues.push {
          line := ldLn, severity := "FAIL", code := "UNORDERED_SHARED_REUSE",
          message := s!"ld.shared at line {ldLn} reads after st.shared at line {firstSt} without an intervening bar.sync or mbarrier.try_wait."
        }
        break

  -- 5. Unswizzled stride-32 SMEM conflicts
  if !stride32SharedLines.isEmpty && !usesXorSwizzle && !hasPaddingStride then
    issues := issues.push {
      line := stride32SharedLines[0]!, severity := "FAIL", code := "SMEM_STRIDE32_BANK_CONFLICT",
      message := "Stride-32 shared memory access without XOR swizzle or +1 padding (triggers 32-way bank conflicts = 31 extra replays)."
    }

  return {
    sourcePath := sourcePath
    kernelName := kernelName
    targetSm := targetSm
    sharedBytes := sharedBytes
    tileM := tileM, tileN := tileN, tileK := tileK
    stages := stages
    expectTxBytes? := expectTxBytes?
    tmaBytes? := tmaBytes?
    usesXorSwizzle := usesXorSwizzle
    hasPaddingStride := hasPaddingStride
    mbarrierOps := mbarrierOps
    tmaOps := tmaOps
    wgmmaOps := wgmmaOps
    globalOps := globalOps
    sharedOps := sharedOps
    syncOps := syncOps
    loopRanges := loopRanges
    detectedIssues := issues
  }

def parsePtxFile (path : System.FilePath) : IO PtxKernelIR := do
  let txt ← IO.FS.readFile path
  return parsePtxText txt path.toString

end RoofLeanTool
