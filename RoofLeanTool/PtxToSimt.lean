/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

import Lean.Data.Json
import Std.Data.HashMap
import RoofLeanTool.Common

namespace RoofLeanTool

structure SimtInstrIR where
  op : String
  args : Array Nat
  lineNo : Nat
  rawLine : String
  deriving Repr, Inhabited

def SimtInstrIR.toLean (ins : SimtInstrIR) : String :=
  let fin (n : Nat) := s!"⟨{n}, by decide⟩"
  let a := ins.args
  match ins.op with
  | "barSync" => ".barSync"
  | "mov32" => s!".mov32 {fin a[0]!} {a[1]!}"
  | "xor32Imm" | "mulHi32Imm" | "div32Imm" => s!".{ins.op} {fin a[0]!} {fin a[1]!} {a[2]!}"
  | "add32" | "sub32" | "mul32" | "mul32Mod" | "xor32" =>
      s!".{ins.op} {fin a[0]!} {fin a[1]!} {fin a[2]!}"
  | "add32Imm" | "shr32Imm" | "shl32Imm" =>
      s!".{ins.op} {fin a[0]!} {fin a[1]!} {a[2]!}"
  | "madAddr64" =>
      s!".madAddr64 {fin a[0]!} {fin a[1]!} {fin a[2]!} {a[3]!}"
  | "ldGlobal32" | "stGlobal32" | "ldShared32" | "stShared32" =>
      s!".{ins.op} {fin a[0]!} {fin a[1]!}"
  | "ldGlobal128" | "stGlobal128" =>
      s!".{ins.op} {fin a[0]!} {fin a[1]!} {fin a[2]!} {fin a[3]!} {fin a[4]!}"
  | other => s!"/- unsupported: {other} -/"

structure LoweredSimtProgram where
  kernelName : String
  r32 : Nat
  r64 : Nat
  rp : Nat
  instrs : Array SimtInstrIR
  deriving Inhabited

private structure RegAllocator where
  map32 : Std.HashMap String Nat := Std.HashMap.emptyWithCapacity 16
  map64 : Std.HashMap String Nat := Std.HashMap.emptyWithCapacity 16
  mapp : Std.HashMap String Nat := Std.HashMap.emptyWithCapacity 8
  next32 : Nat := 0
  next64 : Nat := 0
  nextp : Nat := 0
  used32 : Array Nat := #[]
  used64 : Array Nat := #[]
  usedp : Array Nat := #[]

private def allocReg32 (st : RegAllocator) (name : String) : Nat × RegAllocator :=
  let reg := trimStr name
  match st.map32.get? reg with
  | some v => (v, st)
  | none =>
      let explicit? :=
        if (reg.startsWith "%r" || reg.startsWith "%f") && !reg.startsWith "%rd" then
          (dropStr reg 2).toNat?
        else none
      match explicit? with
      | some idx =>
          (idx, { st with
            map32 := st.map32.insert reg idx
            next32 := max st.next32 (idx + 1)
            used32 := st.used32.push idx })
      | none =>
          Id.run do
            let mut cur := st.next32
            while st.used32.contains cur do cur := cur + 1
            return (cur, { st with
              map32 := st.map32.insert reg cur
              next32 := cur + 1
              used32 := st.used32.push cur })

private def allocReg64 (st : RegAllocator) (name : String) : Nat × RegAllocator :=
  let reg := trimStr name
  match st.map64.get? reg with
  | some v => (v, st)
  | none =>
      let explicit? := if reg.startsWith "%rd" then (dropStr reg 3).toNat? else none
      match explicit? with
      | some idx =>
          (idx, { st with
            map64 := st.map64.insert reg idx
            next64 := max st.next64 (idx + 1)
            used64 := st.used64.push idx })
      | none =>
          Id.run do
            let mut cur := st.next64
            while st.used64.contains cur do cur := cur + 1
            return (cur, { st with
              map64 := st.map64.insert reg cur
              next64 := cur + 1
              used64 := st.used64.push cur })

private def allocPred (st : RegAllocator) (name : String) : Nat × RegAllocator :=
  let reg := trimStr name
  match st.mapp.get? reg with
  | some v => (v, st)
  | none =>
      let explicit? := if reg.startsWith "%p" then (dropStr reg 2).toNat? else none
      let idx := explicit?.getD st.nextp
      (idx, { st with
        mapp := st.mapp.insert reg idx
        nextp := max st.nextp (idx + 1)
        usedp := st.usedp.push idx })

private def parseMemReg (operand : String) : String :=
  let s0 := trimStr operand
  let s1 := if s0.startsWith "[" && s0.endsWith "]" then trimStr (dropEndStr (dropStr s0 1) 1) else s0
  match splitOnce? s1 "+" with
  | some (lhs, _) => trimStr lhs
  | none => s1

private def parseVec4 (operand : String) : Array String :=
  let s0 := trimStr operand
  let s1 := if s0.startsWith "{" && s0.endsWith "}" then trimStr (dropEndStr (dropStr s0 1) 1) else s0
  if s1.isEmpty then #[]
  else ((s1.splitOn ",").map trimStr |>.filter (!·.isEmpty)).toArray

private def stripPtxGuard (line : String) (st : RegAllocator) : String × RegAllocator :=
  let s := trimStr line
  if !s.startsWith "@" then (s, st)
  else
    let (tok, rest) := splitFirstWs s
    let predRaw := dropStr tok 1
    let pred := if predRaw.startsWith "!" then dropStr predRaw 1 else predRaw
    if pred.startsWith "%p" && (dropStr pred 2).all Char.isDigit && !(dropStr pred 2).isEmpty then
      let (_, st') := allocPred st pred
      (rest, st')
    else
      (s, st)

private def hasBitWidth (op : String) (sufs : List String) : Bool :=
  sufs.any fun s => op.endsWith ("." ++ s)

private def isLdStGlobalV4 (kind baseOp : String) : Bool :=
  baseOp.startsWith (kind ++ ".global") &&
    hasBitWidth baseOp ["u32", "s32", "b32", "f32"] &&
    baseOp.contains ".v4."

private def isLdStGlobal32 (kind baseOp : String) : Bool :=
  baseOp.startsWith (kind ++ ".global") &&
    hasBitWidth baseOp ["u32", "s32", "b32", "f32"] &&
    !(baseOp.contains ".v4.")

private def isLdStShared32 (kind baseOp : String) : Bool :=
  baseOp.startsWith (kind ++ ".shared") &&
    hasBitWidth baseOp ["u32", "s32", "b32", "f32"]

def parsePtxToSimt (ptxPath : System.FilePath) : IO LoweredSimtProgram := do
  let raw0 ← IO.FS.readFile ptxPath
  let raw := stripCBlockComments raw0
  let lines := raw.splitOn "\n"

  let mut kernelName := ptxPath.fileStem.getD "kernel"
  let mut alloc : RegAllocator := {}
  let mut instrs : Array SimtInstrIR := #[]

  for (origLine, idx0) in lines.zip (List.range lines.length) do
    let lineNo := idx0 + 1
    let origTrim := trimStr origLine
    let (line0, _) := stripLineComment origLine "//"
    if line0.isEmpty then continue

    if let some (_, erhs) := splitOnce? line0 ".entry" then
      let nm := String.ofList ((splitWs erhs).headD "" |>.toList.takeWhile fun c => c.isAlphanum || c == '_' || c == '$')
      if !nm.isEmpty then kernelName := nm
      continue

    if line0.startsWith "." || line0.startsWith "{" || line0.startsWith "}" ||
       line0.startsWith "ret" || line0.startsWith "exit" || line0.endsWith ":" then
      continue

    let (line1, alloc1) := stripPtxGuard line0 alloc
    alloc := alloc1
    let stmt := trimStr (dropRightWhile line1 (· == ';'))
    if stmt.isEmpty then continue

    let (opcode, argStr) := splitFirstWs stmt
    let args := if argStr.isEmpty then #[] else (splitTopArgs argStr).toArray

    if opcode.startsWith "bar.sync" || opcode.startsWith "barrier.sync" then
      instrs := instrs.push { op := "barSync", args := #[], lineNo := lineNo, rawLine := origTrim }
      continue

    let baseOp := opcode.toLower

    if (baseOp == "mov.u32" || baseOp == "mov.s32" || baseOp == "mov.b32") && args.size == 2 then
      let dstTok := args[0]!; let srcTok := args[1]!
      let (d, a1) := allocReg32 alloc dstTok
      if isIntLit srcTok then
        alloc := a1
        let imm := ((parseIntLit? srcTok).getD 0).toNat % (2 ^ 32)
        instrs := instrs.push { op := "mov32", args := #[d, imm], lineNo := lineNo, rawLine := origTrim }
      else
        let (s, a2) := allocReg32 a1 srcTok
        alloc := a2
        instrs := instrs.push { op := "add32Imm", args := #[d, s, 0], lineNo := lineNo, rawLine := origTrim }
    else if (baseOp == "add.u32" || baseOp == "add.s32" || baseOp == "add.cc.u32" || baseOp == "add.cc.s32") && args.size == 3 then
      let (d, a1) := allocReg32 alloc args[0]!
      let (s1, a2) := allocReg32 a1 args[1]!
      if isIntLit args[2]! then
        alloc := a2
        let imm := ((parseIntLit? args[2]!).getD 0).toNat % (2 ^ 32)
        instrs := instrs.push { op := "add32Imm", args := #[d, s1, imm], lineNo := lineNo, rawLine := origTrim }
      else
        let (s2, a3) := allocReg32 a2 args[2]!
        alloc := a3
        instrs := instrs.push { op := "add32", args := #[d, s1, s2], lineNo := lineNo, rawLine := origTrim }
    else if (baseOp == "sub.u32" || baseOp == "sub.s32") && args.size == 3 then
      let (d, a1) := allocReg32 alloc args[0]!
      let (s1, a2) := allocReg32 a1 args[1]!
      let (s2, a3) := allocReg32 a2 args[2]!
      alloc := a3
      instrs := instrs.push { op := "sub32", args := #[d, s1, s2], lineNo := lineNo, rawLine := origTrim }
    else if (baseOp == "mul.lo.u32" || baseOp == "mul.lo.s32") && args.size == 3 && !isIntLit args[2]! then
      let (d, a1) := allocReg32 alloc args[0]!
      let (s1, a2) := allocReg32 a1 args[1]!
      let (s2, a3) := allocReg32 a2 args[2]!
      alloc := a3
      instrs := instrs.push { op := "mul32Mod", args := #[d, s1, s2], lineNo := lineNo, rawLine := origTrim }
    else if (baseOp == "mul.hi.u32" || baseOp == "mul.hi.s32") && args.size == 3 && isIntLit args[2]! then
      let (d, a1) := allocReg32 alloc args[0]!
      let (s, a2) := allocReg32 a1 args[1]!
      alloc := a2
      let imm := ((parseIntLit? args[2]!).getD 0).toNat % (2 ^ 32)
      instrs := instrs.push { op := "mulHi32Imm", args := #[d, s, imm], lineNo := lineNo, rawLine := origTrim }
    else if (baseOp == "div.u32" || baseOp == "div.s32") && args.size == 3 && isIntLit args[2]! then
      let (d, a1) := allocReg32 alloc args[0]!
      let (s, a2) := allocReg32 a1 args[1]!
      alloc := a2
      let imm := ((parseIntLit? args[2]!).getD 0).toNat % (2 ^ 32)
      instrs := instrs.push { op := "div32Imm", args := #[d, s, imm], lineNo := lineNo, rawLine := origTrim }
    else if (baseOp == "shr.u32" || baseOp == "shr.s32" || baseOp == "shr.b32") && args.size == 3 && isIntLit args[2]! then
      let (d, a1) := allocReg32 alloc args[0]!
      let (s, a2) := allocReg32 a1 args[1]!
      alloc := a2
      let imm := ((parseIntLit? args[2]!).getD 0).toNat
      instrs := instrs.push { op := "shr32Imm", args := #[d, s, imm], lineNo := lineNo, rawLine := origTrim }
    else if (baseOp == "shl.u32" || baseOp == "shl.s32" || baseOp == "shl.b32") && args.size == 3 && isIntLit args[2]! then
      let (d, a1) := allocReg32 alloc args[0]!
      let (s, a2) := allocReg32 a1 args[1]!
      alloc := a2
      let imm := ((parseIntLit? args[2]!).getD 0).toNat
      instrs := instrs.push { op := "shl32Imm", args := #[d, s, imm], lineNo := lineNo, rawLine := origTrim }
    else if (baseOp == "xor.u32" || baseOp == "xor.s32" || baseOp == "xor.b32") && args.size == 3 then
      let (d, a1) := allocReg32 alloc args[0]!
      let (s1, a2) := allocReg32 a1 args[1]!
      if isIntLit args[2]! then
        alloc := a2
        let imm := ((parseIntLit? args[2]!).getD 0).toNat % (2 ^ 32)
        instrs := instrs.push { op := "xor32Imm", args := #[d, s1, imm], lineNo := lineNo, rawLine := origTrim }
      else
        let (s2, a3) := allocReg32 a2 args[2]!
        alloc := a3
        instrs := instrs.push { op := "xor32", args := #[d, s1, s2], lineNo := lineNo, rawLine := origTrim }
    else if (baseOp == "mad.wide.u32" || baseOp == "mad.wide.s32") && args.size == 4 && isIntLit args[2]! then
      let (d64, a1) := allocReg64 alloc args[0]!
      let (idx32, a2) := allocReg32 a1 args[1]!
      let (b64, a3) := allocReg64 a2 args[3]!
      alloc := a3
      let stride := ((parseIntLit? args[2]!).getD 0).toNat
      instrs := instrs.push { op := "madAddr64", args := #[d64, b64, idx32, stride], lineNo := lineNo, rawLine := origTrim }
    else if isLdStGlobalV4 "ld" baseOp && args.size == 2 then
      let vec := parseVec4 args[0]!
      let addr := parseMemReg args[1]!
      if vec.size == 4 then
        let (v0, a1) := allocReg32 alloc vec[0]!
        let (v1, a2) := allocReg32 a1 vec[1]!
        let (v2, a3) := allocReg32 a2 vec[2]!
        let (v3, a4) := allocReg32 a3 vec[3]!
        let (ra, a5) := allocReg64 a4 addr
        alloc := a5
        instrs := instrs.push { op := "ldGlobal128", args := #[v0, v1, v2, v3, ra], lineNo := lineNo, rawLine := origTrim }
    else if isLdStGlobalV4 "st" baseOp && args.size == 2 then
      let addr := parseMemReg args[0]!
      let vec := parseVec4 args[1]!
      if vec.size == 4 then
        let (ra, a1) := allocReg64 alloc addr
        let (v0, a2) := allocReg32 a1 vec[0]!
        let (v1, a3) := allocReg32 a2 vec[1]!
        let (v2, a4) := allocReg32 a3 vec[2]!
        let (v3, a5) := allocReg32 a4 vec[3]!
        alloc := a5
        instrs := instrs.push { op := "stGlobal128", args := #[ra, v0, v1, v2, v3], lineNo := lineNo, rawLine := origTrim }
    else if isLdStGlobal32 "ld" baseOp && args.size == 2 then
      let (d, a1) := allocReg32 alloc args[0]!
      let (ra, a2) := allocReg64 a1 (parseMemReg args[1]!)
      alloc := a2
      instrs := instrs.push { op := "ldGlobal32", args := #[d, ra], lineNo := lineNo, rawLine := origTrim }
    else if isLdStGlobal32 "st" baseOp && args.size == 2 then
      let (ra, a1) := allocReg64 alloc (parseMemReg args[0]!)
      let (src, a2) := allocReg32 a1 args[1]!
      alloc := a2
      instrs := instrs.push { op := "stGlobal32", args := #[ra, src], lineNo := lineNo, rawLine := origTrim }
    else if isLdStShared32 "ld" baseOp && args.size == 2 then
      let (d, a1) := allocReg32 alloc args[0]!
      let (sa, a2) := allocReg32 a1 (parseMemReg args[1]!)
      alloc := a2
      instrs := instrs.push { op := "ldShared32", args := #[d, sa], lineNo := lineNo, rawLine := origTrim }
    else if isLdStShared32 "st" baseOp && args.size == 2 then
      let (sa, a1) := allocReg32 alloc (parseMemReg args[0]!)
      let (src, a2) := allocReg32 a1 args[1]!
      alloc := a2
      instrs := instrs.push { op := "stShared32", args := #[sa, src], lineNo := lineNo, rawLine := origTrim }

  let r32 := alloc.used32.foldl (fun acc x => max acc (x + 1)) 4
  let r64 := alloc.used64.foldl (fun acc x => max acc (x + 1)) 4
  let rp := alloc.usedp.foldl (fun acc x => max acc (x + 1)) 2
  return { kernelName := kernelName, r32 := r32, r64 := r64, rp := rp, instrs := instrs }

def emitLoweredLean (ptxPath outPath : System.FilePath) : IO (LoweredSimtProgram × System.FilePath) := do
  let prog ← parsePtxToSimt ptxPath
  let stem := ptxPath.fileStem.getD "kernel"
  let ident := sanitizeIdent s!"{prog.kernelName}_{stem}"
  if let some p := outPath.parent then IO.FS.createDirAll p
  let listLit :=
    if prog.instrs.isEmpty then "[]"
    else
      let items := String.intercalate ",\n" (prog.instrs.toList.map fun i => s!"    {i.toLean}")
      s!"[\n{items}\n  ]"
  let lines := [
    "/- Auto-generated by RoofLeanTool/PtxToSimt.lean -/",
    "module",
    "",
    "public import RoofLean.Machine.SimtMachine",
    "",
    "@[expose] public section",
    "",
    s!"namespace RoofLean.Generated.Lowered.{ident}",
    "",
    "open RoofLean.Machine",
    "",
    s!"def loweredProg : SimtProg {prog.r32} {prog.r64} {prog.rp} :=",
    s!"  {listLit}",
    "",
    s!"theorem loweredProg_len : loweredProg.length = {prog.instrs.size} := rfl",
    "",
    s!"theorem loweredProg_exec_len (s s' : SimtState {prog.r32} {prog.r64} {prog.rp})",
    "    (c : SimtCost) (W : Set ℕ) (h : SimtProgExec loweredProg s s' c W) :",
    s!"    c.instrCount = {prog.instrs.size} :=",
    "  SimtProgExec.instrCount_eq_length h",
    "",
    s!"end RoofLean.Generated.Lowered.{ident}",
    ""
  ]
  IO.FS.writeFile outPath (String.intercalate "\n" lines)
  return (prog, outPath)

structure LowerPtxResult where
  sourcePath : String
  kernelName : String
  r32 : Nat
  r64 : Nat
  rp : Nat
  instrCount : Nat
  ops : Array String
  certPath : String
  leanChecked : Bool
  leanOutput : String
  verdict : String

def LowerPtxResult.toJson (r : LowerPtxResult) : Lean.Json :=
  Lean.Json.mkObj [
    ("source_path", Lean.Json.str r.sourcePath),
    ("kernel_name", Lean.Json.str r.kernelName),
    ("r32", Lean.Json.num r.r32),
    ("r64", Lean.Json.num r.r64),
    ("rp", Lean.Json.num r.rp),
    ("instr_count", Lean.Json.num r.instrCount),
    ("ops", Lean.Json.arr (r.ops.map Lean.Json.str)),
    ("cert_path", Lean.Json.str r.certPath),
    ("lean_checked", Lean.Json.bool r.leanChecked),
    ("lean_output", Lean.Json.str r.leanOutput),
    ("verdict", Lean.Json.str r.verdict)
  ]

def lowerPtx (ptxPath outDir : System.FilePath) (runLean : Bool := true)
    (repoRoot : System.FilePath) : IO LowerPtxResult := do
  let stem := ptxPath.fileStem.getD "kernel"
  let certFile := outDir / s!"{stem}_simt.lean"
  let (prog, certPath) ← emitLoweredLean ptxPath certFile
  let mut leanChecked := false
  let mut leanOutput := ""
  let mut verdict := "EMITTED"
  if runLean then
    let (ok, lout) ← runLeanCert certPath repoRoot
    leanChecked := true; leanOutput := lout
    verdict := if ok then "PROVED" else "ERROR"
  return {
    sourcePath := ptxPath.toString, kernelName := prog.kernelName,
    r32 := prog.r32, r64 := prog.r64, rp := prog.rp,
    instrCount := prog.instrs.size, ops := prog.instrs.map (·.op),
    certPath := certPath.toString, leanChecked := leanChecked,
    leanOutput := leanOutput, verdict := verdict
  }

private def stripMatchingSimtEdges (a b : Array SimtInstrIR) :
    Array SimtInstrIR × Array SimtInstrIR := Id.run do
  let same (x y : SimtInstrIR) := x.op == y.op && x.args == y.args
  let mut i := 0
  while i < a.size && i < b.size && same a[i]! b[i]! do
    i := i + 1
  let mut j := 0
  while j < a.size - i && j < b.size - i && same a[a.size - 1 - j]! b[b.size - 1 - j]! do
    j := j + 1
  return (a.extract i (a.size - j), b.extract i (b.size - j))

structure VerifyOptResult where
  beforePtx : String
  afterPtx : String
  r32 : Nat
  r64 : Nat
  rp : Nat
  beforeInstrs : Array String
  afterInstrs : Array String
  diffBefore : Array String
  diffAfter : Array String
  optKind : Option String
  certPath : Option String
  verdict : String
  reason : String
  leanChecked : Bool
  leanOutput : String

def VerifyOptResult.toJson (r : VerifyOptResult) : Lean.Json :=
  Lean.Json.mkObj [
    ("before_ptx", Lean.Json.str r.beforePtx),
    ("after_ptx", Lean.Json.str r.afterPtx),
    ("r32", Lean.Json.num r.r32),
    ("r64", Lean.Json.num r.r64),
    ("rp", Lean.Json.num r.rp),
    ("before_instrs", Lean.Json.arr (r.beforeInstrs.map Lean.Json.str)),
    ("after_instrs", Lean.Json.arr (r.afterInstrs.map Lean.Json.str)),
    ("diff_before", Lean.Json.arr (r.diffBefore.map Lean.Json.str)),
    ("diff_after", Lean.Json.arr (r.diffAfter.map Lean.Json.str)),
    ("opt_kind", jsonOptStr r.optKind),
    ("cert_path", jsonOptStr r.certPath),
    ("verdict", Lean.Json.str r.verdict),
    ("reason", Lean.Json.str r.reason),
    ("lean_checked", Lean.Json.bool r.leanChecked),
    ("lean_output", Lean.Json.str r.leanOutput)
  ]

def verifyOpt (beforePtx afterPtx outDir : System.FilePath) (runLean : Bool := true)
    (repoRoot : System.FilePath) : IO VerifyOptResult := do
  let before ← parsePtxToSimt beforePtx
  let after ← parsePtxToSimt afterPtx
  let r32 := max before.r32 after.r32
  let r64 := max before.r64 after.r64
  let rp := max before.rp after.rp
  let (diffA, diffB) := stripMatchingSimtEdges before.instrs after.instrs
  let bStem := beforePtx.fileStem.getD "before"
  let aStem := afterPtx.fileStem.getD "after"
  let ident := sanitizeIdent s!"{bStem}_to_{aStem}"
  IO.FS.createDirAll outDir
  let certPath := outDir / s!"{ident}_diff_opt.lean"

  let mkFail (optK? : Option String) (msg : String) : VerifyOptResult := {
    beforePtx := beforePtx.toString, afterPtx := afterPtx.toString,
    r32 := r32, r64 := r64, rp := rp,
    beforeInstrs := before.instrs.map (·.op),
    afterInstrs := after.instrs.map (·.op),
    diffBefore := diffA.map (·.op), diffAfter := diffB.map (·.op),
    optKind := optK?, certPath := none, verdict := "FAIL", reason := msg,
    leanChecked := false, leanOutput := ""
  }

  -- Pattern 1: fast_div32
  if diffA.size == 1 && diffB.size == 2 &&
     diffA[0]!.op == "div32Imm" && diffB[0]!.op == "mulHi32Imm" && diffB[1]!.op == "shr32Imm" then
    let dst := diffA[0]!.args[0]!; let src := diffA[0]!.args[1]!; let d := diffA[0]!.args[2]!
    let dstM := diffB[0]!.args[0]!; let srcM := diffB[0]!.args[1]!; let m := diffB[0]!.args[2]!
    let dstS := diffB[1]!.args[0]!; let srcS := diffB[1]!.args[1]!; let shift := diffB[1]!.args[2]!
    if (dst, src) != (dstM, srcM) || (dstS, srcS) != (dst, dst) then
      return mkFail (some "fast_div32")
        s!"Register mismatch between div32Imm({dst}, {src}) and mulHi32Imm({dstM}, {srcM})/shr32Imm({dstS}, {srcS})"
    if let .error msg := checkGranlundMontgomeryMsg d m shift then
      return mkFail (some "fast_div32") msg
    let leanSrc := String.intercalate "\n" [
      "/- Auto-generated by RoofLeanTool/PtxToSimt.lean -/",
      "module",
      "",
      "public import RoofLean.Opt.ConstantOpt",
      "",
      "@[expose] public section",
      "",
      s!"namespace RoofLean.Generated.DiffOpt.{ident}",
      "",
      "open RoofLean.Machine",
      "open RoofLean.Opt",
      "",
      s!"theorem verified_div_pass (s : SimtState {r32} {r64} {rp}) :",
      "    ∃ sOut cOld cNew,",
      s!"      SimtProgExec [.div32Imm ⟨{dst}, by decide⟩ ⟨{src}, by decide⟩ {d}] s sOut cOld ∅ ∧",
      s!"      SimtProgExec [.mulHi32Imm ⟨{dst}, by decide⟩ ⟨{src}, by decide⟩ {m},",
      s!"                    .shr32Imm ⟨{dst}, by decide⟩ ⟨{dst}, by decide⟩ {shift}] s sOut cNew ∅ ∧",
      "      cNew.cycles * 4 = cOld.cycles :=",
      "  simt_div32_to_fastDiv_certified",
      s!"    ⟨{dst}, by decide⟩ ⟨{src}, by decide⟩ {d} {m} {shift}",
      "    (by decide) (by decide) (by decide) s",
      "",
      s!"end RoofLean.Generated.DiffOpt.{ident}",
      ""
    ]
    IO.FS.writeFile certPath leanSrc
    let reason := s!"Verified Granlund-Montgomery fastDiv32 (d={d}, m={m}, shift={shift}, 4x cycle speedup)"
    let mut verdict := "EMITTED"; let mut leanChecked := false; let mut leanOutput := ""
    if runLean then
      let (ok, lout) ← runLeanCert certPath repoRoot
      leanChecked := true; leanOutput := lout
      verdict := if ok then "PROVED" else "ERROR"
    return {
      beforePtx := beforePtx.toString, afterPtx := afterPtx.toString,
      r32 := r32, r64 := r64, rp := rp,
      beforeInstrs := before.instrs.map (·.op),
      afterInstrs := after.instrs.map (·.op),
      diffBefore := diffA.map (·.op), diffAfter := diffB.map (·.op),
      optKind := some "fast_div32", certPath := some certPath.toString,
      verdict := verdict, reason := reason, leanChecked := leanChecked, leanOutput := leanOutput
    }

  -- Pattern 2: 4x ldGlobal32 -> 1x ldGlobal128
  if diffA.size == 4 && diffB.size == 1 &&
     diffA.all (·.op == "ldGlobal32") && diffB[0]!.op == "ldGlobal128" then
    let r0 := diffA[0]!.args[0]!; let a0 := diffA[0]!.args[1]!
    let r1 := diffA[1]!.args[0]!; let a1 := diffA[1]!.args[1]!
    let r2 := diffA[2]!.args[0]!; let a2 := diffA[2]!.args[1]!
    let r3 := diffA[3]!.args[0]!; let a3 := diffA[3]!.args[1]!
    let b := diffB[0]!.args
    let v0 := b[0]!; let v1 := b[1]!; let v2 := b[2]!; let v3 := b[3]!; let va := b[4]!
    if (r0, r1, r2, r3, a0) != (v0, v1, v2, v3, va) then
      return mkFail (some "ldg128_vectorize")
        s!"Operand mismatch between 4x ldGlobal32 and ldGlobal128 ({v0}, {v1}, {v2}, {v3}, {va})"
    let leanSrc := String.intercalate "\n" [
      "/- Auto-generated by RoofLeanTool/PtxToSimt.lean -/",
      "module",
      "",
      "public import RoofLean.Opt.ConstantOpt",
      "",
      "@[expose] public section",
      "",
      s!"namespace RoofLean.Generated.DiffOpt.{ident}",
      "",
      "open RoofLean.Machine",
      "open RoofLean.Opt",
      "",
      s!"theorem verified_ldg128_pass (s : SimtState {r32} {r64} {rp})",
      s!"    (hib : ∀ l, InBoundsHbm4 s.hbmSize ((s.lanes l).regs64 ⟨{a0}, by decide⟩))",
      s!"    (h1 : ∀ l, ((s.lanes l).regs64 ⟨{a1}, by decide⟩).toNat = ((s.lanes l).regs64 ⟨{a0}, by decide⟩).toNat + 1)",
      s!"    (h2 : ∀ l, ((s.lanes l).regs64 ⟨{a2}, by decide⟩).toNat = ((s.lanes l).regs64 ⟨{a0}, by decide⟩).toNat + 2)",
      s!"    (h3 : ∀ l, ((s.lanes l).regs64 ⟨{a3}, by decide⟩).toNat = ((s.lanes l).regs64 ⟨{a0}, by decide⟩).toNat + 3) :",
      "    ∃ sOut cOld cNew,",
      "      SimtProgExec",
      s!"        [.ldGlobal32 ⟨{r0}, by decide⟩ ⟨{a0}, by decide⟩,",
      s!"         .ldGlobal32 ⟨{r1}, by decide⟩ ⟨{a1}, by decide⟩,",
      s!"         .ldGlobal32 ⟨{r2}, by decide⟩ ⟨{a2}, by decide⟩,",
      s!"         .ldGlobal32 ⟨{r3}, by decide⟩ ⟨{a3}, by decide⟩] s sOut cOld ∅ ∧",
      "      SimtProgExec",
      s!"        [.ldGlobal128 ⟨{r0}, by decide⟩ ⟨{r1}, by decide⟩ ⟨{r2}, by decide⟩ ⟨{r3}, by decide⟩ ⟨{a0}, by decide⟩]",
      "        s sOut cNew ∅ ∧",
      "      cNew.instrCount * 4 = cOld.instrCount ∧",
      "      cNew.cycles * 4 = cOld.cycles ∧",
      "      cNew.hw.hbmReadElems = cOld.hw.hbmReadElems :=",
      "  simt_ldg128_vectorize_certified",
      s!"    ⟨{r0}, by decide⟩ ⟨{r1}, by decide⟩ ⟨{r2}, by decide⟩ ⟨{r3}, by decide⟩",
      s!"    ⟨{a0}, by decide⟩ ⟨{a1}, by decide⟩ ⟨{a2}, by decide⟩ ⟨{a3}, by decide⟩",
      "    s hib h1 h2 h3",
      "",
      s!"end RoofLean.Generated.DiffOpt.{ident}",
      ""
    ]
    IO.FS.writeFile certPath leanSrc
    let reason := "Verified 4x ldGlobal32 -> 1x ldGlobal128 vectorization (4x instr & cycle speedup)"
    let mut verdict := "EMITTED"; let mut leanChecked := false; let mut leanOutput := ""
    if runLean then
      let (ok, lout) ← runLeanCert certPath repoRoot
      leanChecked := true; leanOutput := lout
      verdict := if ok then "PROVED" else "ERROR"
    return {
      beforePtx := beforePtx.toString, afterPtx := afterPtx.toString,
      r32 := r32, r64 := r64, rp := rp,
      beforeInstrs := before.instrs.map (·.op),
      afterInstrs := after.instrs.map (·.op),
      diffBefore := diffA.map (·.op), diffAfter := diffB.map (·.op),
      optKind := some "ldg128_vectorize", certPath := some certPath.toString,
      verdict := verdict, reason := reason, leanChecked := leanChecked, leanOutput := leanOutput
    }

  let dbA := String.intercalate ", " (diffA.toList.map (·.op))
  let dbB := String.intercalate ", " (diffB.toList.map (·.op))
  return mkFail none s!"Unrecognized differential optimization pattern: before=[{dbA}], after=[{dbB}]"

end RoofLeanTool
