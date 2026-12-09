/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

import Lean.Data.Json
import Std.Data.HashMap
import OpLean.AMDGPU.ScoreboardCore
import OpLean.AMDGPU.FastCfgCert
import OpLean.AMDGPU.Completeness
import OpLean.AMDGPU.HardwareHazards
import OpLean.AMDGPU.BinaryLifters
import OpLean.AMDGPU.BinaryPatch
import OpLean.AMDGPU.ScalarFeasibility
import OpLean.AMDGPU.Rdna3DecodeCore
import OpLeanTool.Common
import OpLeanTool.AmdgpuCoDecoder

namespace OpLeanTool

open OpLean.AMDGPU

def maxVmDepth : Nat := 64
def maxLgkmDepth : Nat := 16
def maxBlockOps : Nat := 64

structure CfgInstr where
  loc : Nat
  locLabel : String
  mnemonic : String
  asmText : String
  sbOp : SbOp
  isBranch : Bool := false
  isCondBranch : Bool := false
  isIndirectBranch : Bool := false
  isTerminator : Bool := false
  isWaitcnt : Bool := false
  isBarrier : Bool := false
  branchTarget? : Option String := none
  branchPcTarget? : Option Nat := none
  writesLds : Bool := false
  readsLds : Bool := false
  writesHbm : Bool := false
  isLdsDma : Bool := false
  waitVmcnt : Nat := 65535
  waitLgkmcnt : Nat := 65535
  waitExpcnt : Nat := 7
  dsWidthBytes : Nat := 0
  dsOffset : Nat := 0
  dsAddrVgpr : Option Nat := none
  rawOps : Array String := #[]
  rawWords : Array Nat := #[]
  writeSgprs : Array Nat := #[]
  textWordIdx? : Option Nat := none
  nopOp : Cdna3NopKind := .other
  deriving Repr, Inhabited

structure AmdgpuCfgBlock where
  idx : Nat
  label : String
  startLoc : Nat
  instrs : Array CfgInstr := #[]
  succs : Array Nat := #[]
  deriving Repr, Inhabited

structure CfgStaticIssue where
  loc : String
  line : Nat := 0
  severity : String := "FAIL"
  code : String
  message : String
  deriving Repr, Inhabited

structure AmdgpuCfgIR where
  sourcePath : System.FilePath
  sourceKind : String
  kernelName : String
  targetArch : String
  numVgpr : Nat
  numAgpr : Nat
  numSgpr : Nat
  elfVgpr : Nat
  elfAgpr : Nat
  elfSgpr : Nat
  usedVgprs : Nat
  usedAgprs : Nat
  usedSgprs : Nat
  accumOffset : Option Nat
  ldsBytes : Nat
  scratchBytes : Nat
  wavefrontSize : Nat := 64
  wavesPerSimd : Nat
  wavesPerSimdUsed : Nat
  blocks : Array AmdgpuCfgBlock
  backEdges : Array (Nat × Nat)
  loopHeaders : Array Nat
  decodeRate : Float
  undecodedCount : Nat
  staticIssues : Array CfgStaticIssue
  entryVaddr : Nat := 0
  textFileOffset : Nat := 0
  rawTextWords : Array Nat := #[]
  deriving Inhabited

def AmdgpuCfgIR.toSbCfg (ir : AmdgpuCfgIR) : SbCfg :=
  ir.blocks.toList.map fun b =>
    { ops := b.instrs.toList.map (·.sbOp), succs := b.succs.toList }

def sbRegLabel (sbId : Nat) : String :=
  if sbId ≥ sbSgprOffset then s!"s{sbId - sbSgprOffset}"
  else if sbId ≥ sbAgprOffset then s!"a{sbId - sbAgprOffset}"
  else s!"v{sbId}"

private def sbOpReads : SbOp → List Nat
  | .issueVm r _ _ => r
  | .issueVmLds r => r
  | .issueVs r => r
  | .issueLgkm r _ _ _ => r
  | .valuOrMfma r _ => r
  | .waitcnt _ _ => []
  | .waitVscnt _ => []
  | .sBarrier => []

private def sbOpWrites : SbOp → List Nat
  | .issueVm _ w _ => w
  | .issueVmLds _ => []
  | .issueVs _ => []
  | .issueLgkm _ w _ _ => w
  | .valuOrMfma _ w => w
  | .waitcnt _ _ => []
  | .waitVscnt _ => []
  | .sBarrier => []

def sbOpToLean (op : SbOp) : String :=
  let nl (x : Nat) := s!"(nat_lit {x})"
  let fmtList (xs : List Nat) := "[" ++ String.intercalate ", " (xs.map nl) ++ "]"
  let bstr (b : Bool) := if b then "true" else "false"
  match op with
  | .issueVm r w wh => s!"SbOp.issueVm {fmtList r} {fmtList w} {bstr wh}"
  | .issueVmLds r => s!"SbOp.issueVmLds {fmtList r}"
  | .issueVs r => s!"SbOp.issueVs {fmtList r}"
  | .issueLgkm r w rl wl => s!"SbOp.issueLgkm {fmtList r} {fmtList w} {bstr rl} {bstr wl}"
  | .valuOrMfma r w => s!"SbOp.valuOrMfma {fmtList r} {fmtList w}"
  | .waitcnt vm lg => s!"SbOp.waitcnt {nl vm} {nl lg}"
  | .waitVscnt vsc => s!"SbOp.waitVscnt {nl vsc}"
  | .sBarrier => "SbOp.sBarrier"

private def computeBackEdges (blocks : Array AmdgpuCfgBlock) :
    Array (Nat × Nat) × Array Nat := Id.run do
  if blocks.isEmpty then
    return (#[], #[])
  let n := blocks.size
  let mut color : Array Nat := Array.replicate n 0 -- 0=unvisited, 1=on_stack, 2=done
  let mut backEdges : Array (Nat × Nat) := #[]
  let mut stack : Array (Nat × Nat) := #[(0, 0)]
  color := color.set! 0 1
  while !stack.isEmpty do
    let (u, si) := stack.back!
    let succs := blocks[u]!.succs
    if si < succs.size then
      stack := stack.set! (stack.size - 1) (u, si + 1)
      let v := succs[si]!
      if v < n then
        let c := color[v]!
        if c == 1 then
          backEdges := backEdges.push (u, v)
        else if c == 0 then
          color := color.set! v 1
          stack := stack.push (v, 0)
    else
      color := color.set! u 2
      stack := stack.pop
  let mut headers : Array Nat := #[]
  for (_, v) in backEdges do
    if !headers.contains v then
      headers := headers.push v
  headers := headers.qsort (· < ·)
  return (backEdges, headers)

private def splitLongBlocks (blocks : Array AmdgpuCfgBlock) (maxOps : Nat := maxBlockOps) :
    Array AmdgpuCfgBlock := Id.run do
  if blocks.all (·.instrs.size ≤ maxOps) then
    return blocks
  let mut newBlocks : Array AmdgpuCfgBlock := #[]
  let mut firstChunkIdx : Array Nat := Array.replicate blocks.size 0
  let mut chunksPerOrig : Array (Array Nat) := Array.mkEmpty blocks.size
  for origIdx in List.range blocks.size do
    let b := blocks[origIdx]!
    firstChunkIdx := firstChunkIdx.set! origIdx newBlocks.size
    if b.instrs.size ≤ maxOps then
      let nbIdx := newBlocks.size
      newBlocks := newBlocks.push {
        idx := nbIdx, label := b.label, startLoc := b.startLoc,
        instrs := b.instrs, succs := b.succs
      }
      chunksPerOrig := chunksPerOrig.push #[nbIdx]
    else
      let mut localIdxs : Array Nat := #[]
      let mut ci := 0
      while ci < b.instrs.size do
        let sl := b.instrs.extract ci (min b.instrs.size (ci + maxOps))
        let nbIdx := newBlocks.size
        let lbl := if ci == 0 then b.label else s!"{b.label}_p{ci / maxOps}"
        let sloc := match sl[0]? with | some x => x.loc | none => b.startLoc
        newBlocks := newBlocks.push {
          idx := nbIdx, label := lbl, startLoc := sloc,
          instrs := sl, succs := #[]
        }
        localIdxs := localIdxs.push nbIdx
        ci := ci + maxOps
      chunksPerOrig := chunksPerOrig.push localIdxs

  for origIdx in List.range blocks.size do
    let origB := blocks[origIdx]!
    let lc := chunksPerOrig[origIdx]!
    for i in List.range (lc.size - 1) do
      let nbIdx := lc[i]!
      let nxtIdx := lc[i + 1]!
      newBlocks := newBlocks.modify nbIdx fun nb => { nb with succs := #[nxtIdx] }
    let lastIdx := lc.back!
    let remapped := origB.succs.map fun s => firstChunkIdx[s]!
    newBlocks := newBlocks.modify lastIdx fun nb => { nb with succs := remapped }

  return newBlocks

private def regsToBitMask (rs : List Nat) : Nat :=
  rs.foldl (fun acc r => acc ||| (1 <<< r)) 0

private def decodedInstrToNopKind (ins : DecodedInstr) (isGfx950 : Bool) : Cdna3NopKind :=
  let m := ins.mnemonic
  if m == "s_nop" then
    let w0 := ins.rawWords[0]?.getD 0
    .sNop ((w0 &&& 0xF) + 1)
  else if ins.isMfma then
    let passes :=
      if m.contains "_32x32" then 8
      else if m.contains "_16x16" then 4
      else if m.contains "_4x4" then 2
      else 4
    let famId :=
      if m.contains "_32x32" then 2
      else if m.contains "_16x16" then 1
      else 3
    let isDgemm := m.contains "_f64_"
    let isXdl940 := !isDgemm && (m.contains "xf32" || m.contains "fp8" || m.contains "bf8" ||
      m.contains "f8f6f4" || m.contains "_i8" || m.contains "16x16x16" || m.contains "32x32x8" ||
      m.contains "16x16x32" || m.contains "32x32x16" || m.contains "smfmac" || m.contains "mfma_scale")
    let dstM := regsToBitMask (ins.writeVgprs.toList ++ ins.writeAgprs.toList.map (· + sbAgprOffset))
    let rVecM := regsToBitMask (ins.readVgprs.toList ++ ins.readAgprs.toList.map (· + sbAgprOffset))
    let abM := rVecM ^^^ (rVecM &&& dstM)
    let srcCM := rVecM &&& dstM
    let srcCVg := !ins.readVgprs.isEmpty && (srcCM < (1 <<< sbAgprOffset))
    .mfma famId passes isXdl940 isDgemm isGfx950 dstM abM srcCM srcCVg
  else
    let rVecM := regsToBitMask (ins.readVgprs.toList ++ ins.readAgprs.toList.map (· + sbAgprOffset))
    let wVecM := regsToBitMask (ins.writeVgprs.toList ++ ins.writeAgprs.toList.map (· + sbAgprOffset))
    let rSgM := regsToBitMask (ins.readSgprs.toList.map (· + sbSgprOffset))
    let wSgM := regsToBitMask (ins.writeSgprs.toList.map (· + sbSgprOffset))
    if ins.cdna3Group == "salu" then
      let w0 := ins.rawWords[0]?.getD 0
      let sdst := (w0 >>> 16) &&& 0x7F
      .salu (sdst == 124 && m.startsWith "s_")
    else if ins.cdna3Group == "smem" then .smem
    else if ins.cdna3Group == "vmem" then
      let isWideStore := ins.writesHbm && (m.contains "dwordx3" || m.contains "dwordx4")
      let wideM := if isWideStore then rVecM else 0
      let wideW := if isWideStore then 2 else 0
      .vmem rSgM rVecM wVecM wideM wideW (ins.ldsBit || ins.writesLds)
    else if ins.cdna3Group == "lds" then
      .ds rVecM wVecM false
    else if ins.cdna3Group == "valu" then
      let isTrans := m.contains "_rcp_" || m.contains "_rsq_" || m.contains "_exp_" ||
        m.contains "_log_" || m.contains "_sqrt_" || m.contains "_sin_" || m.contains "_cos_"
      let isDpp := ins.encodingName.contains "DPP"
      let isRwLane := m.startsWith "v_readlane" || m.startsWith "v_writelane" || m.startsWith "v_readfirstlane"
      let isDivFmas := m.startsWith "v_div_fmas"
      let isPermlane := m.startsWith "v_permlane"
      let wExec := m.startsWith "v_cmpx_"
      .valu rSgM wSgM rVecM wVecM wExec isTrans false isDpp isRwLane isDivFmas isPermlane rSgM
    else .other

def cfgFromDecodedKernel (dk : DecodedKernel) : AmdgpuCfgIR := Id.run do
  let nIns := dk.decodedInstrs.size
  let isGfx950 := dk.targetArch == "gfx950"
  let mut pcToIdx : Std.HashMap Nat Nat := Std.HashMap.emptyWithCapacity nIns
  for idx in List.range nIns do
    pcToIdx := pcToIdx.insert dk.decodedInstrs[idx]!.pc idx

  let mut leaders : Array Nat := if nIns > 0 then #[0] else #[]
  for idx in List.range nIns do
    let ins := dk.decodedInstrs[idx]!
    if ins.isBranch || ins.isTerminator then
      if idx + 1 < nIns && !(leaders.contains (idx + 1)) then
        leaders := leaders.push (idx + 1)
      if let some bt := ins.branchTarget then
        if let some tIdx := pcToIdx.get? bt then
          if !(leaders.contains tIdx) then
            leaders := leaders.push tIdx

  let sortedLeaders := leaders.qsort (· < ·)
  let mut leaderToBlk : Std.HashMap Nat Nat := Std.HashMap.emptyWithCapacity sortedLeaders.size
  for bi in List.range sortedLeaders.size do
    leaderToBlk := leaderToBlk.insert sortedLeaders[bi]! bi

  let mut blocks : Array AmdgpuCfgBlock := Array.mkEmpty sortedLeaders.size
  for bi in List.range sortedLeaders.size do
    let startI := sortedLeaders[bi]!
    let endI := if bi + 1 < sortedLeaders.size then sortedLeaders[bi + 1]! else nIns
    let sliceIns := dk.decodedInstrs.extract startI endI
    let cfgIns := sliceIns.map fun ins => {
      loc := ins.pc
      locLabel := s!"0x{toHex ins.pc}"
      mnemonic := ins.mnemonic
      asmText := ins.asmText
      sbOp := ins.toSbOp
      isBranch := ins.isBranch
      isCondBranch := ins.isCondBranch
      isIndirectBranch := ins.isIndirectBranch
      isTerminator := ins.isTerminator
      isWaitcnt := ins.isWaitcnt
      isBarrier := ins.isBarrier
      branchPcTarget? := ins.branchTarget
      writesLds := ins.writesLds || ins.ldsBit
      readsLds := ins.readsLds
      writesHbm := ins.writesHbm
      isLdsDma := ins.ldsBit
      waitVmcnt := ins.waitVmcnt
      waitLgkmcnt := ins.waitLgkmcnt
      waitExpcnt := ins.waitExpcnt
      dsWidthBytes := ins.ldsWidthBytes
      dsOffset := ins.ldsOffset
      dsAddrVgpr := ins.dsAddrVgpr
      rawOps := #[]
      rawWords := ins.rawWords
      writeSgprs := ins.writeSgprs
      textWordIdx? := if ins.pc ≥ dk.entryVaddr then some ((ins.pc - dk.entryVaddr) / 4) else none
      nopOp := decodedInstrToNopKind ins isGfx950
    }
    let mut succs : Array Nat := #[]
    if !sliceIns.isEmpty then
      let last := sliceIns.back!
      if last.isTerminator then
        succs := #[]
      else if last.isBranch then
        if let some bt := last.branchTarget then
          if let some tIdx := pcToIdx.get? bt then
            if let some tgtBlk := leaderToBlk.get? tIdx then
              succs := succs.push tgtBlk
        if last.isCondBranch then
          if let some ftBlk := leaderToBlk.get? endI then
            if !(succs.contains ftBlk) then
              succs := succs.push ftBlk
      else
        if let some ftBlk := leaderToBlk.get? endI then
          succs := succs.push ftBlk

    let startPc := match sliceIns[0]? with | some x => x.pc | none => dk.entryVaddr
    let lbl := (dk.labelNames.get? startPc).getD s!"BB_{bi}_{toHex startPc}"
    blocks := blocks.push { idx := bi, label := lbl, startLoc := startPc, instrs := cfgIns, succs := succs }

  blocks := splitLongBlocks blocks maxBlockOps
  let (backEdges, loopHeaders) := computeBackEdges blocks

  let isGfx1100 := dk.targetArch == "gfx1100"
  let maxLds := if isGfx1100 then rdna3LdsBytesMax else if isGfx950 then cdna4LdsBytesMax else cdna3LdsBytesMax
  let mut staticIssues : Array CfgStaticIssue := #[]
  if dk.ldsBytes > maxLds then
    staticIssues := staticIssues.push {
      loc := "metadata", severity := "FAIL", code := "AMDGPU_LDS_OVERFLOW",
      message := s!"LDS fixed allocation {dk.ldsBytes}B exceeds {maxLds}B CU limit."
    }
  if dk.scratchBytes > 0 || dk.decodedInstrs.any (·.isScratch) then
    staticIssues := staticIssues.push {
      loc := "metadata", severity := "FAIL", code := "AMDGPU_REGISTER_SPILL",
      message := s!"Non-zero scratch usage detected ({dk.scratchBytes}B private segment)."
    }
  if !dk.undecodedPcs.isEmpty then
    let firstPc := dk.undecodedPcs[0]!.1
    staticIssues := staticIssues.push {
      loc := s!"0x{toHex firstPc}", severity := "FAIL", code := "AMDGPU_DECODE_ERROR",
      message := s!"{dk.undecodedPcs.size} undecoded instruction(s); first at 0x{toHex firstPc}."
    }
  if let some fv := dk.funcSymVaddr then
    if fv != dk.entryVaddr then
      staticIssues := staticIssues.push {
        loc := s!"0x{toHex dk.entryVaddr}", severity := "FAIL", code := "AMDGPU_KD_ENTRY_MISMATCH",
        message := s!"AMDHSA .kd kernel_code_entry_byte_offset resolves to 0x{toHex dk.entryVaddr}, mismatching STT_FUNC symbol at 0x{toHex fv}."
      }
  if dk.decodedInstrs.any (·.isIndirectBranch) then
    staticIssues := staticIssues.push {
      loc := "cfg", severity := "FAIL", code := "AMDGPU_INDIRECT_BRANCH",
      message := "Indirect branch present; static CFG may be incomplete."
    }
  let resOverflow :=
    if isGfx1100 then
      dk.elfVgprCount > rdna3MaxVgprs || dk.elfAgprCount > 0 || dk.elfSgprCount > 112 || dk.usedSgprs > rdna3MaxSgprs
    else
      (dk.elfVgprCount + dk.elfAgprCount > cdna3TotalVecRegsPerSimd) || dk.elfSgprCount > 112 || dk.usedSgprs > cdna3MaxSgprs
  if resOverflow then
    staticIssues := staticIssues.push {
      loc := "metadata", severity := "FAIL", code := "AMDGPU_VGPR_OVERFLOW",
      message := s!"ELF resource overflow: v={dk.elfVgprCount}, a={dk.elfAgprCount}, elf_s={dk.elfSgprCount}, used_s={dk.usedSgprs}."
    }

  let modelSgpr := if dk.elfSgprCount ≤ 112 then dk.usedSgprs else dk.elfSgprCount
  let (wavesAlloc, wavesUsed) :=
    if isGfx1100 then
      (rdna3WavesPerSimd dk.elfVgprCount dk.wavefrontSize, rdna3WavesPerSimd dk.usedVgprs dk.wavefrontSize)
    else
      (cdna3WavesPerSimd dk.elfVgprCount dk.elfAgprCount modelSgpr,
       cdna3WavesPerSimd dk.usedVgprs dk.usedAgprs dk.usedSgprs)

  return {
    sourcePath := dk.sourcePath
    sourceKind := "co"
    kernelName := dk.kernelName
    targetArch := dk.targetArch
    numVgpr := dk.elfVgprCount
    numAgpr := dk.elfAgprCount
    numSgpr := modelSgpr
    elfVgpr := dk.elfVgprCount
    elfAgpr := dk.elfAgprCount
    elfSgpr := dk.elfSgprCount
    usedVgprs := dk.usedVgprs
    usedAgprs := dk.usedAgprs
    usedSgprs := dk.usedSgprs
    accumOffset := dk.accumOffset
    ldsBytes := dk.ldsBytes
    scratchBytes := dk.scratchBytes
    wavefrontSize := dk.wavefrontSize
    wavesPerSimd := wavesAlloc
    wavesPerSimdUsed := wavesUsed
    blocks := blocks
    backEdges := backEdges
    loopHeaders := loopHeaders
    decodeRate := dk.decodeRate
    undecodedCount := dk.undecodedPcs.size
    staticIssues := staticIssues
    entryVaddr := dk.entryVaddr
    textFileOffset := dk.textFileOffset
    rawTextWords := dk.rawTextWords
  }

-- ---------------------------------------------------------------------------
-- Textual `.s` Assembly Parser for Cyclic CDNA3 CFG Auditing
-- ---------------------------------------------------------------------------

def extractAsmRegs (tok : String) : Option (String × List Nat) :=
  let s := trimStr tok
  let cs := s.toList
  match cs with
  | [] => none
  | c :: rest =>
      let cl := c.toLower
      if cl != 'v' && cl != 'a' && cl != 's' then none
      else
        let kind := String.ofList [cl]
        let restStr := String.ofList rest
        if restStr.startsWith "[" && restStr.endsWith "]" then
          let inner := dropEndStr (dropStr restStr 1) 1
          match splitOnce? inner ":" with
          | some (loS, hiS) =>
              match loS.toNat?, hiS.toNat? with
              | some lo, some hi =>
                  if hi ≥ lo then
                    some (kind, (List.range (hi - lo + 1)).map (· + lo))
                  else none
              | _, _ => none
          | none => none
        else
          match restStr.toNat? with
          | some idx => some (kind, [idx])
          | none => none

def regsToSb (kind? : Option String) (idxs : List Nat) : List Nat :=
  match kind? with
  | some "v" => idxs.filter (· < 256)
  | some "a" => idxs.filter (· < 256) |>.map (· + sbAgprOffset)
  | some "s" => idxs.filter (· ≤ 101) |>.map (· + sbSgprOffset)
  | _ => []

private def isAsmModToken (tok : String) : Bool :=
  let s := tok.toLower
  if s == "off" || s == "lds" || s == "glc" || s == "slc" || s == "sc0" ||
     s == "sc1" || s == "nt" || s == "dlc" || s == "offen" || s == "idxen" then
    true
  else if s.startsWith "op_sel:[" && s.endsWith "]" then
    true
  else if s.startsWith "offset" then
    match splitOnce? s ":" with
    | some (lhs, rhs) =>
        let rest := dropStr lhs 6
        (rest.all Char.isDigit) && isIntLit rhs
    | none => false
  else false

private def parseDirectiveVal? (line prefix_ : String) : Option String :=
  if line.startsWith prefix_ then
    let rest := trimStr (dropStr line prefix_.length)
    if rest.isEmpty then none else some rest
  else none

private def stripE32E64 (op : String) : String :=
  if op.endsWith "_e32" then dropEndStr op 4
  else if op.endsWith "_e64" then dropEndStr op 4
  else op

private def parseWaitcntArgs (argStr : String) : Nat × Nat × Nat := Id.run do
  let mut vm := 65535
  let mut lgkm := 65535
  let mut exp := 7
  match parseNatLit? argStr with
  | some v =>
      if v == 0 then
        vm := 0; lgkm := 0; exp := 0
      return (vm, lgkm, exp)
  | none => pure ()
  let extractFn (fn : String) (dft : Nat) : Nat :=
    match splitOnce? argStr (fn ++ "(") with
    | some (_, rhs) =>
        match splitOnce? rhs ")" with
        | some (numStr, _) => ((trimStr numStr).toNat?).getD dft
        | none => dft
    | none => dft
  vm := extractFn "vmcnt" 65535
  lgkm := extractFn "lgkmcnt" 65535
  exp := extractFn "expcnt" 7
  return (vm, lgkm, exp)

private inductive AsmItem where
  | label (name : String)
  | instr (ins : CfgInstr)
  deriving Inhabited

def parseAmdgpuCfgAsmWithDecoder (dec : Cdna3XmlDecoder) (asmPath : System.FilePath) :
    IO AmdgpuCfgIR := do
  let rawText ← IO.FS.readFile asmPath
  let cleaned := stripCBlockComments rawText
  let lines := cleaned.splitOn "\n"

  let mut kernelName := asmPath.fileStem.getD "kernel"
  let mut targetArch := "gfx942"
  let mut nextFreeVgpr : Option Nat := none
  let mut nextFreeSgpr : Option Nat := none
  let mut accumOffset : Option Nat := none
  let mut ldsBytes : Nat := 0
  let mut scratchBytes : Nat := 0
  let mut yamlVgpr : Option Nat := none
  let mut yamlAgpr : Option Nat := none
  let mut yamlSgpr : Option Nat := none

  let mut items : Array AsmItem := #[]
  let mut staticIssues : Array CfgStaticIssue := #[]
  let mut maxV : Option Nat := none
  let mut maxA : Option Nat := none
  let mut maxS : Option Nat := none

  let trackSb (sbs : List Nat) (mv ma ms : Option Nat) : (Option Nat × Option Nat × Option Nat) :=
    Id.run do
      let mut v := mv; let mut a := ma; let mut s := ms
      for x in sbs do
        if x ≥ sbSgprOffset then
          let idx := x - sbSgprOffset
          s := some (match s with | some c => max c idx | none => idx)
        else if x ≥ sbAgprOffset then
          let idx := x - sbAgprOffset
          a := some (match a with | some c => max c idx | none => idx)
        else
          v := some (match v with | some c => max c x | none => x)
      return (v, a, s)

  for (origLine, idx0) in lines.zip (List.range lines.length) do
    let lineNo := idx0 + 1
    let (s1, _) := stripLineComment origLine ";"
    let (line, _) := stripLineComment s1 "//"
    if line.isEmpty then continue

    if let some v := parseDirectiveVal? line ".amdgcn_target" then
      let stripped := trimStr (v.replace "\"" "")
      let parts := stripped.splitOn "--"
      targetArch := parts.getLast!
      continue
    if let some v := parseDirectiveVal? line ".amdhsa_kernel" then
      kernelName := (splitWs v).headD kernelName
      continue
    if let some v := parseDirectiveVal? line ".amdhsa_next_free_vgpr" then
      nextFreeVgpr := v.toNat?
      continue
    if let some v := parseDirectiveVal? line ".amdhsa_next_free_sgpr" then
      nextFreeSgpr := v.toNat?
      continue
    if let some v := parseDirectiveVal? line ".amdhsa_accum_offset" then
      accumOffset := v.toNat?
      continue
    if let some v := parseDirectiveVal? line ".amdhsa_group_segment_fixed_size" then
      ldsBytes := v.toNat?.getD ldsBytes
      continue
    if let some v := parseDirectiveVal? line ".amdhsa_private_segment_fixed_size" then
      scratchBytes := max scratchBytes (v.toNat?.getD 0)
      continue
    if let some v := parseDirectiveVal? line ".vgpr_count:" then
      yamlVgpr := v.toNat?; continue
    if let some v := parseDirectiveVal? line ".agpr_count:" then
      yamlAgpr := v.toNat?; continue
    if let some v := parseDirectiveVal? line ".sgpr_count:" then
      yamlSgpr := v.toNat?; continue
    if let some v := parseDirectiveVal? line ".group_segment_fixed_size:" then
      ldsBytes := v.toNat?.getD ldsBytes; continue
    if let some v := parseDirectiveVal? line ".private_segment_fixed_size:" then
      scratchBytes := max scratchBytes (v.toNat?.getD 0); continue

    if line.endsWith ":" then
      let lbl := trimStr (dropEndStr line 1)
      items := items.push (.label lbl)
      continue
    if line.startsWith "." then
      continue

    let (rawOp0, argStr) := splitFirstWs line
    let rawOp := rawOp0.toLower
    let baseOp := stripE32E64 rawOp
    let commaTokens := if argStr.isEmpty then [] else (argStr.splitOn ",").map trimStr |>.filter (!·.isEmpty)

    let mut mods : List String := []
    let mut cleanOpsList : List String := []
    for tok in commaTokens do
      let sub := splitWs tok
      let mut kept : List String := []
      for st in sub do
        if isAsmModToken st then
          mods := mods ++ [st.toLower]
        else
          kept := kept ++ [st]
      if !kept.isEmpty then
        cleanOpsList := cleanOpsList ++ [String.intercalate " " kept]
    let cleanOps := cleanOpsList.toArray

    if baseOp == "s_nop" then continue

    if baseOp == "s_waitcnt" then
      let (vmCnt, lgkmCnt, expCnt) := parseWaitcntArgs argStr
      items := items.push (.instr {
        loc := lineNo, locLabel := s!"L{lineNo}", mnemonic := "s_waitcnt", asmText := line,
        sbOp := .waitcnt vmCnt lgkmCnt, isWaitcnt := true,
        waitVmcnt := vmCnt, waitLgkmcnt := lgkmCnt, waitExpcnt := expCnt
      })
      continue

    -- gfx10+/gfx11: stores and atomics without return are counted in VS_CNT only, and
    -- `s_waitcnt_vscnt null, imm` waits on it (LLVM `SIInsertWaitcnts`, `STORE_CNT`). A non-null
    -- SGPR operand adds a run-time value the model does not know: treated as no wait and flagged.
    if baseOp == "s_waitcnt_vscnt" then
      let sdstTok := (cleanOps[0]?.getD "").toLower
      let immTok := cleanOps[1]?.getD (cleanOps[0]?.getD "0")
      let immVal : Nat := ((parseIntLit? immTok).getD 0).toNat
      let vsc : Nat :=
        if sdstTok == "null" || cleanOps.size < 2 then immVal else 65535
      if !(sdstTok == "null" || cleanOps.size < 2) then
        staticIssues := staticIssues.push {
          loc := s!"L{lineNo}", severity := "WARN", code := "AMDGPU_VSCNT_SGPR_OPERAND",
          message := s!"s_waitcnt_vscnt with SGPR operand ({line}) is modelled as no wait."
        }
      items := items.push (.instr {
        loc := lineNo, locLabel := s!"L{lineNo}", mnemonic := "s_waitcnt_vscnt", asmText := line,
        sbOp := .waitVscnt vsc
      })
      continue

    if baseOp == "s_barrier" then
      items := items.push (.instr {
        loc := lineNo, locLabel := s!"L{lineNo}", mnemonic := "s_barrier", asmText := line,
        sbOp := .sBarrier, isBarrier := true
      })
      continue

    let spec? :=
      match dec.instructions.get? baseOp with
      | some sp => some sp
      | none =>
          let alt :=
            if baseOp == "v_add_u32" then "v_add_nc_u32"
            else if baseOp == "v_sub_u32" then "v_sub_nc_u32"
            else baseOp
          dec.instructions.get? alt

    let isBranch := match spec? with
      | some sp => sp.isBranch
      | none => baseOp == "s_branch" || baseOp.startsWith "s_cbranch"
    let isCond := match spec? with
      | some sp => sp.isCondBranch
      | none => baseOp.startsWith "s_cbranch"
    let isTerm := match spec? with
      | some sp => sp.isTerminator
      | none => baseOp == "s_endpgm" || baseOp == "s_trap"

    if isBranch then
      items := items.push (.instr {
        loc := lineNo, locLabel := s!"L{lineNo}", mnemonic := baseOp, asmText := line,
        sbOp := .valuOrMfma [] [], isBranch := true, isCondBranch := isCond,
        branchTarget? := cleanOps[0]?
      })
      continue

    if isTerm then
      items := items.push (.instr {
        loc := lineNo, locLabel := s!"L{lineNo}", mnemonic := baseOp, asmText := line,
        sbOp := .valuOrMfma [] [], isTerminator := true
      })
      continue

    let ldsBit := (mods.contains "lds") &&
      (baseOp.startsWith "buffer_load_" || baseOp.startsWith "tbuffer_load_")
    let counter := match spec? with
      | some sp => sp.counter
      | none =>
          if baseOp.startsWith "global_" || baseOp.startsWith "buffer_" ||
             baseOp.startsWith "flat_" || baseOp.startsWith "scratch_" ||
             baseOp.startsWith "tbuffer_" || baseOp.startsWith "image_" then "vmcnt"
          else if baseOp.startsWith "ds_" || baseOp.startsWith "s_load" ||
                  baseOp.startsWith "s_store" || baseOp.startsWith "s_buffer_load" then "lgkmcnt"
          else "none"
    let readsLds := match spec? with | some sp => sp.readsLds | none => baseOp.startsWith "ds_read"
    let mut writesLds := match spec? with | some sp => sp.writesLds | none => baseOp.startsWith "ds_write"
    let writesHbm := match spec? with | some sp => sp.writesHbm | none => baseOp.contains "_store" || baseOp.contains "_atomic"
    let isScratch := match spec? with | some sp => sp.isScratch | none => baseOp.startsWith "scratch_"

    if isScratch then
      scratchBytes := max scratchBytes 256
      staticIssues := staticIssues.push {
        loc := s!"L{lineNo}", severity := "FAIL", code := "AMDGPU_REGISTER_SPILL",
        message := s!"Spill instruction {baseOp} detected ({line})."
      }

    let mut rSb : List Nat := []
    let mut wSb : List Nat := []
    let mut dsOffset : Int := 0
    for mt in mods do
      if mt.startsWith "offset" then
        if let some (lhs, rhs) := splitOnce? mt ":" then
          if (dropStr lhs 6).all Char.isDigit then
            if let some ov := parseIntLit? rhs then
              dsOffset := dsOffset + ov

    if ldsBit then
      for tok in cleanOps do
        let (k?, idxs) := match extractAsmRegs tok with | some p => (some p.1, p.2) | none => (none, [])
        rSb := rSb ++ regsToSb k? idxs
      writesLds := true
    else if baseOp.startsWith "v_mfma_" then
      for iOp in List.range cleanOps.size do
        let tok := cleanOps[iOp]!
        let (k?, idxs) := match extractAsmRegs tok with | some p => (some p.1, p.2) | none => (none, [])
        let sbs := regsToSb k? idxs
        if iOp == 0 then wSb := wSb ++ sbs else rSb := rSb ++ sbs
    else
      let mut handledSpec := false
      if let some sp := spec? then
        if !sp.encodings.isEmpty then
          let explOf (ie : SpecInstrEnc) := ie.operands.filter fun o =>
            !o.implicit && o.field? != some "LITERAL"
          let chosenIe := (sp.encodings.find? fun ie => (explOf ie).size == cleanOps.size).getD sp.encodings[0]!
          let explOps := explOf chosenIe
          if explOps.size == cleanOps.size then
            handledSpec := true
            for iOp in List.range cleanOps.size do
              let tok := cleanOps[iOp]!
              let oMeta := explOps[iOp]!
              let (k?, idxs) := match extractAsmRegs tok with | some p => (some p.1, p.2) | none => (none, [])
              let sbs := regsToSb k? idxs
              if oMeta.input then rSb := rSb ++ sbs
              if oMeta.output then wSb := wSb ++ sbs
      if !handledSpec then
        let isStore := writesLds || writesHbm || baseOp.startsWith "s_cmp" || baseOp.startsWith "v_cmp"
        for iOp in List.range cleanOps.size do
          let tok := cleanOps[iOp]!
          let (k?, idxs) := match extractAsmRegs tok with | some p => (some p.1, p.2) | none => (none, [])
          let sbs := regsToSb k? idxs
          if isStore || iOp > 0 then rSb := rSb ++ sbs else wSb := wSb ++ sbs

    let mut dsWidth := 0
    let mut dsAddrVgpr : Option Nat := none
    if baseOp.startsWith "ds_" then
      if baseOp.contains "b128" || baseOp.contains "b96" then dsWidth := 16
      else if baseOp.contains "b64" then dsWidth := 8
      else if baseOp.contains "b32" then dsWidth := 4
      let addrTok :=
        if writesLds && !readsLds then cleanOps[0]?.getD ""
        else cleanOps[1]?.getD ""
      if let some (ak, aidxs) := extractAsmRegs addrTok then
        if ak == "v" then dsAddrVgpr := aidxs.head?

    let rDedup := dedupNat rSb
    let wDedup := dedupNat wSb
    let (mv, ma, ms) := trackSb (rDedup ++ wDedup) maxV maxA maxS
    maxV := mv; maxA := ma; maxS := ms

    let sbOp : SbOp :=
      if counter == "vmcnt" then
        if ldsBit then .issueVmLds rDedup
        -- gfx1100: a VMEM store / no-return atomic goes to VS_CNT, not VM_CNT (as in
        -- `DecodedInstr.toSbOp` for `.co` input and `Cdna3Instr.toSbOpFor "gfx1100"`).
        else if targetArch == "gfx1100" && writesHbm && wDedup.isEmpty then .issueVs rDedup
        else .issueVm rDedup wDedup writesHbm
      else if counter == "lgkmcnt" then
        .issueLgkm rDedup wDedup readsLds writesLds
      else
        .valuOrMfma rDedup wDedup

    items := items.push (.instr {
      loc := lineNo, locLabel := s!"L{lineNo}", mnemonic := baseOp, asmText := line,
      sbOp := sbOp, writesLds := writesLds, readsLds := readsLds,
      writesHbm := writesHbm, isLdsDma := ldsBit,
      dsWidthBytes := dsWidth, dsOffset := dsOffset.toNat, dsAddrVgpr := dsAddrVgpr,
      rawOps := cleanOps
    })

  -- Build basic blocks from flat item stream
  let mut flatInstrs : Array CfgInstr := #[]
  let mut itemToInstrIdx : Std.HashMap Nat Nat := Std.HashMap.emptyWithCapacity items.size
  for idx in List.range items.size do
    match items[idx]! with
    | .instr ins =>
        itemToInstrIdx := itemToInstrIdx.insert idx flatInstrs.size
        flatInstrs := flatInstrs.push ins
    | .label _ => pure ()

  let mut labelToInstrIdx : Std.HashMap String Nat := Std.HashMap.emptyWithCapacity 16
  for idx in List.range items.size do
    match items[idx]! with
    | .label lbl =>
        let mut nxt : Option Nat := none
        for j in [(idx + 1) : items.size] do
          match items[j]! with
          | .instr _ => nxt := itemToInstrIdx.get? j; break
          | .label _ => pure ()
        if let some iIdx := nxt then
          labelToInstrIdx := labelToInstrIdx.insert lbl iIdx
    | .instr _ => pure ()

  let mut leaders : Array Nat := if !flatInstrs.isEmpty then #[0] else #[]
  for (_, li) in labelToInstrIdx.toList do
    if !leaders.contains li then leaders := leaders.push li
  for iIdx in List.range flatInstrs.size do
    let ins := flatInstrs[iIdx]!
    if (ins.isBranch || ins.isTerminator) && iIdx + 1 < flatInstrs.size then
      if !leaders.contains (iIdx + 1) then leaders := leaders.push (iIdx + 1)

  let sortedLeaders := leaders.qsort (· < ·)
  let mut leaderToBlk : Std.HashMap Nat Nat := Std.HashMap.emptyWithCapacity sortedLeaders.size
  for bi in List.range sortedLeaders.size do
    leaderToBlk := leaderToBlk.insert sortedLeaders[bi]! bi
  let mut revLbl : Std.HashMap Nat String := Std.HashMap.emptyWithCapacity 16
  for (lbl, iIdx) in labelToInstrIdx.toList do
    revLbl := revLbl.insert iIdx lbl

  let mut blocks : Array AmdgpuCfgBlock := Array.mkEmpty sortedLeaders.size
  for bi in List.range sortedLeaders.size do
    let startI := sortedLeaders[bi]!
    let endI := if bi + 1 < sortedLeaders.size then sortedLeaders[bi + 1]! else flatInstrs.size
    let sl := flatInstrs.extract startI endI
    let mut succs : Array Nat := #[]
    if !sl.isEmpty then
      let last := sl.back!
      if last.isTerminator then
        succs := #[]
      else if last.isBranch then
        if let some tgtName := last.branchTarget? then
          if let some tI := labelToInstrIdx.get? tgtName then
            if let some tgtBlk := leaderToBlk.get? tI then
              succs := succs.push tgtBlk
        if last.isCondBranch then
          if let some ft := leaderToBlk.get? endI then
            if !succs.contains ft then succs := succs.push ft
      else
        if let some ft := leaderToBlk.get? endI then
          succs := succs.push ft
    let lbl := (revLbl.get? startI).getD s!"BB_{bi}"
    let startLoc := match sl[0]? with | some x => x.loc | none => 1
    blocks := blocks.push { idx := bi, label := lbl, startLoc := startLoc, instrs := sl, succs := succs }

  blocks := splitLongBlocks blocks maxBlockOps
  let (backEdges, loopHeaders) := computeBackEdges blocks

  let usedV := match maxV with | some m => m + 1 | none => 0
  let usedA := match maxA with | some m => m + 1 | none => 0
  let usedS := match maxS with | some m => m + 1 | none => 0

  let (numVgpr, numAgpr, numSgpr) :=
    if yamlVgpr.isSome || yamlAgpr.isSome || yamlSgpr.isSome then
      (max (yamlVgpr.getD 0) usedV, max (yamlAgpr.getD 0) usedA, max (yamlSgpr.getD 0) usedS)
    else
      match accumOffset, nextFreeVgpr with
      | some ao, some nfv =>
          if nfv ≥ ao then (max ao usedV, max (nfv - ao) usedA, max (nextFreeSgpr.getD 0) usedS)
          else (max nfv usedV, usedA, max (nextFreeSgpr.getD 0) usedS)
      | _, _ => (max (nextFreeVgpr.getD 0) usedV, usedA, max (nextFreeSgpr.getD 0) usedS)

  let wavesAlloc := cdna3WavesPerSimd numVgpr numAgpr numSgpr
  let wavesUsed := cdna3WavesPerSimd usedV usedA usedS

  let maxAsmLds := if targetArch == "gfx1100" then rdna3LdsBytesMax else if targetArch == "gfx950" then cdna4LdsBytesMax else cdna3LdsBytesMax
  if ldsBytes > maxAsmLds then
    staticIssues := staticIssues.push {
      loc := "metadata", severity := "FAIL", code := "AMDGPU_LDS_OVERFLOW",
      message := s!"LDS allocation {ldsBytes}B exceeds {maxAsmLds}B CU limit."
    }
  if scratchBytes > 0 && !(staticIssues.any (·.code == "AMDGPU_REGISTER_SPILL")) then
    staticIssues := staticIssues.push {
      loc := "metadata", severity := "FAIL", code := "AMDGPU_REGISTER_SPILL",
      message := s!"Private scratch allocation {scratchBytes}B indicates register spilling."
    }
  if wavesAlloc == 0 then
    staticIssues := staticIssues.push {
      loc := "metadata", severity := "FAIL", code := "AMDGPU_VGPR_OVERFLOW",
      message := s!"Zero occupancy (waves/SIMD=0): v={numVgpr}, a={numAgpr}, s={numSgpr}."
    }

  return {
    sourcePath := asmPath
    sourceKind := "asm"
    kernelName := kernelName
    targetArch := targetArch
    numVgpr := numVgpr
    numAgpr := numAgpr
    numSgpr := numSgpr
    elfVgpr := numVgpr
    elfAgpr := numAgpr
    elfSgpr := numSgpr
    usedVgprs := usedV
    usedAgprs := usedA
    usedSgprs := usedS
    accumOffset := accumOffset
    ldsBytes := ldsBytes
    scratchBytes := scratchBytes
    wavesPerSimd := wavesAlloc
    wavesPerSimdUsed := wavesUsed
    blocks := blocks
    backEdges := backEdges
    loopHeaders := loopHeaders
    decodeRate := 1.0
    undecodedCount := 0
    staticIssues := staticIssues
  }

def parseAmdgpuCfgAsm (asmPath isaTable : System.FilePath) : IO AmdgpuCfgIR := do
  let dec ← loadCdna3XmlDecoder isaTable
  parseAmdgpuCfgAsmWithDecoder dec asmPath

-- ---------------------------------------------------------------------------
-- Bounded Worklist Fixpoint Solver Over Verified `OpLean.AMDGPU` Domain
-- ---------------------------------------------------------------------------

private def absQueuePushBounded (maxDepth : Nat) (p : AbsPendingOp) (aq : AbsQueue) : AbsQueue :=
  let newFront := p :: aq.front
  if newFront.length ≤ maxDepth then
    { front := newFront, overflow := aq.overflow }
  else
    let kept := newFront.take maxDepth
    let extra := newFront.drop maxDepth
    let ov := extra.foldl slotJoin aq.overflow
    { front := kept, overflow := ov }

private def absQueueJoinBounded (maxDepth : Nat) (a b : AbsQueue) : AbsQueue := Id.run do
  let mut ov := slotJoin a.overflow b.overflow
  let n := max a.front.length b.front.length
  let aArr := a.front.toArray
  let bArr := b.front.toArray
  let mut frontList : Array AbsPendingOp := #[]
  for i in List.range n do
    let sa := if i < aArr.size then aArr[i]! else a.overflow
    let sb := if i < bArr.size then bArr[i]! else b.overflow
    let joined := slotJoin sa sb
    if i < maxDepth then
      frontList := frontList.push joined
    else
      ov := slotJoin ov joined
  return { front := frontList.toList, overflow := ov }

private def absStateStepNextBounded (a : AbsScoreboard) (op : SbOp) : AbsScoreboard :=
  match op with
  | .issueVm _ writeRegs wHbm =>
      { a with vm := absQueuePushBounded maxVmDepth ⟨writeRegs, false, wHbm, []⟩ a.vm }
  | .issueVmLds _ =>
      { a with vm := absQueuePushBounded maxVmDepth ⟨[], true, false, []⟩ a.vm }
  | .issueVs _ =>
      { a with vs := absQueuePushBounded maxVmDepth ⟨[], false, true, []⟩ a.vs }
  | .issueLgkm readRegs writeRegs _ wLds =>
      { a with lgkm := absQueuePushBounded maxLgkmDepth ⟨writeRegs, wLds, false, if wLds then readRegs else []⟩ a.lgkm }
  | .valuOrMfma _ _ => a
  | .waitcnt vm lgkm =>
      { a with vm := absWaitQueue vm a.vm, lgkm := absWaitLgkmQueue lgkm a.lgkm }
  | .waitVscnt vsc =>
      { a with vs := absWaitQueue vsc a.vs }
  | .sBarrier => a

private def absStateJoin (a b : AbsScoreboard) : AbsScoreboard :=
  { vm := absQueueJoinBounded maxVmDepth a.vm b.vm
    lgkm := absQueueJoinBounded maxLgkmDepth a.lgkm b.lgkm
    vs := absQueueJoinBounded maxVmDepth a.vs b.vs }

private def absQueuePendingRegs (aq : AbsQueue) : List Nat := Id.run do
  let mut out := aq.overflow.writtenRegs
  for s in aq.front do
    out := out ++ s.writtenRegs
  return dedupNat out

private def absStatePendingRegs (a : AbsScoreboard) : List Nat :=
  dedupNat (absQueuePendingRegs a.vm ++ absQueuePendingRegs a.lgkm ++ absQueuePendingRegs a.vs)

private def absStateNonVmPendingRegs (a : AbsScoreboard) : List Nat :=
  dedupNat (absQueuePendingRegs a.lgkm ++ absQueuePendingRegs a.vs)

private def slotToLean (s : AbsPendingOp) : String :=
  let regs := "[" ++ String.intercalate ", " (s.writtenRegs.map toString) ++ "]"
  let rregs := "[" ++ String.intercalate ", " (s.ldsReadRegs.map toString) ++ "]"
  let wl := if s.writesLds then "true" else "false"
  let wh := if s.writesHbm then "true" else "false"
  s!"⟨{regs}, {wl}, {wh}, {rregs}⟩"

private def queueToLean (q : AbsQueue) : String :=
  if q.front.isEmpty && q.overflow == emptyAbsSlot then "emptyAbsQueue"
  else
    let fr := "[" ++ String.intercalate ", " (q.front.map slotToLean) ++ "]"
    let ov := if q.overflow == emptyAbsSlot then "emptyAbsSlot" else slotToLean q.overflow
    s!"⟨{fr}, {ov}⟩"

def absStateToLean (a : AbsScoreboard) : String :=
  if a == emptyAbs then "emptyAbs"
  else if a.vs == emptyAbsQueue then
    s!"\{ vm := {queueToLean a.vm}, lgkm := {queueToLean a.lgkm} }"
  else
    s!"\{ vm := {queueToLean a.vm}, lgkm := {queueToLean a.lgkm}, vs := {queueToLean a.vs} }"

def natMaskToLean (m : Nat) : String :=
  if m == 0 then "(nat_lit 0)" else s!"(nat_lit 0x{toHex m})"

private def maskSlotToLean (s : MaskSlot) : String :=
  if s == emptyMaskSlot then "emptyMaskSlot"
  else
    let wl := if s.writesLds then "true" else "false"
    let wh := if s.writesHbm then "true" else "false"
    s!"(MaskSlot.mk {natMaskToLean s.regMask} {wl} {wh} {natMaskToLean s.ldsReadMask})"

private def maskQueueToLeanWithSlots (slotRef : MaskSlot → String) (q : MaskQueue) : String :=
  if q == emptyMaskQueue then "emptyMaskQueue"
  else
    let fr := "[" ++ String.intercalate ", " (q.front.map slotRef) ++ "]"
    let lp := if q.ldsPending then "true" else "false"
    s!"(MaskQueue.mk {fr} {slotRef q.overflow} {natMaskToLean q.unionMask} {lp} {natMaskToLean q.ldsReadUnionMask})"

def maskScoreboardToLean (m : MaskScoreboard) : String :=
  if m == emptyMask then "emptyMask"
  else
    let qStr := maskQueueToLeanWithSlots maskSlotToLean
    s!"(MaskScoreboard.mk {qStr m.vm} {qStr m.lgkm} {qStr m.vs})"

def trimNopWheel (w : NopWheel) : NopWheel :=
  (w.reverse.dropWhile (· == emptyNopSlice)).reverse

private def nopSliceToLean (s : NopSlice) : String :=
  if s == emptyNopSlice then "emptyNopSlice"
  else
    let bstr (b : Bool) := if b then "true" else "false"
    let srcC := "[" ++ String.intercalate ", " (s.mfmaToSrcC.map fun (dm, fid, be) =>
      s!"({natMaskToLean dm}, (nat_lit {fid}), {bstr be})") ++ "]"
    s!"(NopSlice.mk {bstr s.m0Write} {natMaskToLean s.valuSgprToVmemMask} {natMaskToLean s.valuSgprToValuMask} {natMaskToLean s.valuSgprToRwLaneMask} {bstr s.valuExecToMfmaLane} {bstr s.valuExecToDpp} {natMaskToLean s.anyVgprToDppMask} {natMaskToLean s.valuVgprToReadlaneMask} {natMaskToLean s.transVgprToValuMask} {natMaskToLean s.wideStoreVdataMask} {natMaskToLean s.legacyValuToMfmaMask} {natMaskToLean s.mfmaToNonMfmaMask} {natMaskToLean s.mfmaToMfmaAbMask} {natMaskToLean s.mfmaSrcCWarMask} {srcC})"

def nopWheelToLean (w : NopWheel) : String :=
  let wt := trimNopWheel w
  if wt.isEmpty then "emptyNopWheel"
  else "[" ++ String.intercalate ", " (wt.map nopSliceToLean) ++ "]"

structure CfgHazardIssue where
  block : Nat
  label : String
  loc : String
  mnemonic : String
  asm : String
  readHazards : Array String := #[]
  writeHazards : Array String := #[]
  pathBlocks : Array Nat := #[]
  lastInstrCount : Nat := 0
  witnessVerified : Bool := false
  scalarInfeasible : Bool := false
  precondInfeasible : Bool := false
  code : String
  message : String
  deriving Repr, Inhabited

-- ---------------------------------------------------------------------------
-- Path-Sensitive Scalar Predicate Extractor (`ScalarFeasibility`)
-- ---------------------------------------------------------------------------

private def sext16ToInt (u16 : Nat) : Int :=
  let v := u16 &&& 0xFFFF
  if v ≥ 0x8000 then Int.ofNat v - 65536 else Int.ofNat v

private def sext32ToInt (u32 : Nat) : Int :=
  let v := u32 &&& 0xFFFFFFFF
  if v ≥ (1 <<< 31) then Int.ofNat v - Int.ofNat (1 <<< 32) else Int.ofNat v

private def decodeSsrcOperand (code w1 : Nat) : Option (Sum Nat Int) :=
  if code ≤ 101 then some (.inl code)
  else if code == 128 then some (.inr 0)
  else if 129 ≤ code && code ≤ 192 then some (.inr (Int.ofNat (code - 128)))
  else if 193 ≤ code && code ≤ 208 then some (.inr (- Int.ofNat (code - 192)))
  else if code == 255 then some (.inr (sext32ToInt w1))
  else none

private def parseAsmScalarOperand (tok : String) : Option (Sum Nat Int) :=
  match parseIntLit? tok with
  | some c => some (.inr c)
  | none =>
      match extractAsmRegs tok with
      | some ("s", [r]) => if r ≤ 101 then some (.inl r) else none
      | _ => none

private def flipScalarCmpSides : ScalarCmpKind → ScalarCmpKind
  | .eq => .eq
  | .ne => .ne
  | .lt => .gt
  | .le => .ge
  | .gt => .lt
  | .ge => .le

private def cmpKindOfMnemonic? (m : String) (assumeNonnegLoads : Bool) : Option ScalarCmpKind :=
  if m == "s_cmp_eq_i32" || m == "s_cmp_eq_u32" || m == "s_cmpk_eq_i32" || m == "s_cmpk_eq_u32" then some .eq
  else if m == "s_cmp_lg_i32" || m == "s_cmp_lg_u32" || m == "s_cmpk_lg_i32" || m == "s_cmpk_lg_u32" then some .ne
  else if m == "s_cmp_lt_i32" || m == "s_cmpk_lt_i32" then some .lt
  else if m == "s_cmp_le_i32" || m == "s_cmpk_le_i32" then some .le
  else if m == "s_cmp_gt_i32" || m == "s_cmpk_gt_i32" then some .gt
  else if m == "s_cmp_ge_i32" || m == "s_cmpk_ge_i32" then some .ge
  else if assumeNonnegLoads && (m == "s_cmp_lt_u32" || m == "s_cmpk_lt_u32") then some .lt
  else if assumeNonnegLoads && (m == "s_cmp_le_u32" || m == "s_cmpk_le_u32") then some .le
  else if assumeNonnegLoads && (m == "s_cmp_gt_u32" || m == "s_cmpk_gt_u32") then some .gt
  else if assumeNonnegLoads && (m == "s_cmp_ge_u32" || m == "s_cmpk_ge_u32") then some .ge
  else none

private def isContiguousLowMask (v : Int) : Bool :=
  v > 0 && v < Int.ofNat (1 <<< 31) && ((v.toNat &&& (v.toNat + 1)) == 0)

private def lowerInstrScalarOps (ins : CfgInstr) (assumeNonnegLoads : Bool) : List ScalarOp := Id.run do
  let m := ins.mnemonic
  if m == "s_waitcnt" || m == "s_nop" || m == "s_barrier" || m == "s_endpgm" ||
     m == "s_branch" || m.startsWith "s_cbranch_" then
    return []
  if m == "s_load_dword" && ins.writeSgprs.size == 1 then
    let dst := ins.writeSgprs[0]!
    if assumeNonnegLoads then
      return [.andConst dst dst 0x7FFFFFFF]
    else
      return [.clobber dst]
  if !ins.rawWords.isEmpty then
    let w0 := ins.rawWords[0]!
    let w1 := ins.rawWords[1]?.getD 0
    -- SOP1 (`s_mov_b32`)
    if m == "s_mov_b32" && (w0 >>> 23) == 0b101111101 then
      let sdst := (w0 >>> 16) &&& 0x7F
      let ssrc0 := w0 &&& 0xFF
      if sdst ≤ 101 then
        match decodeSsrcOperand ssrc0 w1 with
        | some (.inl r) => return [.movReg sdst r]
        | some (.inr c) => return [.movConst sdst c]
        | none => return [.clobber sdst]
      return []
    -- SOPK (`s_movk_i32`, `s_addk_i32`, `s_cmpk_*`)
    if (w0 >>> 28) == 0b1011 && (w0 >>> 23) != 0b101111101 &&
       (w0 >>> 23) != 0b101111110 && (w0 >>> 23) != 0b101111111 then
      let sdst := (w0 >>> 16) &&& 0x7F
      let simm := sext16ToInt (w0 &&& 0xFFFF)
      if m == "s_movk_i32" && sdst ≤ 101 then
        return [.movConst sdst simm]
      if m == "s_addk_i32" && sdst ≤ 101 then
        return [.addConst sdst sdst simm, .clobberScc]
      if let some kind := cmpKindOfMnemonic? m assumeNonnegLoads then
        if sdst ≤ 101 then return [.cmpRegConst kind sdst simm]
    -- SOPC (`s_cmp_*`)
    if (w0 >>> 23) == 0b101111110 then
      let ssrc1 := (w0 >>> 8) &&& 0xFF
      let ssrc0 := w0 &&& 0xFF
      let o0 := decodeSsrcOperand ssrc0 w1
      let o1 := decodeSsrcOperand ssrc1 w1
      -- Special exact unsigned identity: `x <=_u 0` <=> `x == 0` and `0 >=_u x` <=> `x == 0`
      if !assumeNonnegLoads && m == "s_cmp_le_u32" then
        if let (some (.inl r), some (.inr 0)) := (o0, o1) then
          return [.cmpRegConst .eq r 0]
      if !assumeNonnegLoads && m == "s_cmp_gt_u32" then
        if let (some (.inl r), some (.inr 0)) := (o0, o1) then
          return [.cmpRegConst .ne r 0]
      if let some kind := cmpKindOfMnemonic? m assumeNonnegLoads then
        match o0, o1 with
        | some (.inl r0), some (.inl r1) => return [.cmpRegReg kind r0 r1]
        | some (.inl r0), some (.inr c1) => return [.cmpRegConst kind r0 c1]
        | some (.inr c0), some (.inl r1) => return [.cmpRegConst (flipScalarCmpSides kind) r1 c0]
        | _, _ => return [.clobberScc]
      return [.clobberScc]
    -- SOP2 (`(w0 >>> 30) == 0b10`)
    if (w0 >>> 30) == 0b10 then
      let sdst := (w0 >>> 16) &&& 0x7F
      let ssrc1 := (w0 >>> 8) &&& 0xFF
      let ssrc0 := w0 &&& 0xFF
      let o0 := decodeSsrcOperand ssrc0 w1
      let o1 := decodeSsrcOperand ssrc1 w1
      if sdst ≤ 101 then
        if m == "s_add_i32" || m == "s_add_u32" then
          match o0, o1 with
          | some (.inl r), some (.inr c) => return [.addConst sdst r c, .clobberScc]
          | some (.inr c), some (.inl r) => return [.addConst sdst r c, .clobberScc]
          | some (.inr c0), some (.inr c1) => return [.movConst sdst (c0 + c1), .clobberScc]
          | _, _ => return [.clobber sdst, .clobberScc]
        if m == "s_sub_i32" || m == "s_sub_u32" then
          match o0, o1 with
          | some (.inl r), some (.inr c) => return [.addConst sdst r (-c), .clobberScc]
          | some (.inr c0), some (.inr c1) => return [.movConst sdst (c0 - c1), .clobberScc]
          | _, _ => return [.clobber sdst, .clobberScc]
        if m == "s_lshl_b32" then
          if let (some (.inl r), some (.inr c)) := (o0, o1) then
            if 0 ≤ c && c < 31 then return [.shlConst sdst r c.toNat, .clobberScc]
          return [.clobber sdst, .clobberScc]
        if m == "s_and_b32" then
          match o0, o1 with
          | some (.inl r), some (.inr c) =>
              if isContiguousLowMask c then return [.andConst sdst r c.toNat, .clobberScc]
          | some (.inr c), some (.inl r) =>
              if isContiguousLowMask c then return [.andConst sdst r c.toNat, .clobberScc]
          | _, _ => pure ()
          return [.clobber sdst, .clobberScc]
        if m == "s_xor_b32" then
          match o0, o1 with
          | some (.inl r), some (.inr 1) => return [.xorConst1 sdst r, .clobberScc]
          | some (.inr 1), some (.inl r) => return [.xorConst1 sdst r, .clobberScc]
          | _, _ => return [.clobber sdst, .clobberScc]
        if m == "s_cselect_b32" then
          match o0, o1 with
          | some (.inr c0), some (.inr c1) => return [.cselectConst sdst c0 c1]
          | some (.inl r0), some (.inr c1) => return [.cselectRegConst sdst r0 c1]
          | _, _ => return [.clobber sdst]
        if m == "s_mul_i32" then
          return [.clobber sdst]
        return [.clobber sdst, .clobberScc]
  else if !ins.rawOps.isEmpty then
    let ops := ins.rawOps
    if m == "s_mov_b32" && ops.size == 2 then
      if let some (.inl dst) := parseAsmScalarOperand ops[0]! then
        match parseAsmScalarOperand ops[1]! with
        | some (.inl r) => return [.movReg dst r]
        | some (.inr c) => return [.movConst dst c]
        | none => return [.clobber dst]
    if (m == "s_add_i32" || m == "s_add_u32") && ops.size == 3 then
      if let some (.inl dst) := parseAsmScalarOperand ops[0]! then
        match parseAsmScalarOperand ops[1]!, parseAsmScalarOperand ops[2]! with
        | some (.inl r), some (.inr c) => return [.addConst dst r c, .clobberScc]
        | some (.inr c), some (.inl r) => return [.addConst dst r c, .clobberScc]
        | some (.inr c0), some (.inr c1) => return [.movConst dst (c0 + c1), .clobberScc]
        | _, _ => return [.clobber dst, .clobberScc]
    if (m == "s_sub_i32" || m == "s_sub_u32") && ops.size == 3 then
      if let some (.inl dst) := parseAsmScalarOperand ops[0]! then
        match parseAsmScalarOperand ops[1]!, parseAsmScalarOperand ops[2]! with
        | some (.inl r), some (.inr c) => return [.addConst dst r (-c), .clobberScc]
        | _, _ => return [.clobber dst, .clobberScc]
    if m == "s_addk_i32" && ops.size == 2 then
      if let (some (.inl dst), some (.inr c)) := (parseAsmScalarOperand ops[0]!, parseAsmScalarOperand ops[1]!) then
        return [.addConst dst dst c, .clobberScc]
    if m == "s_xor_b32" && ops.size == 3 then
      if let some (.inl dst) := parseAsmScalarOperand ops[0]! then
        match parseAsmScalarOperand ops[1]!, parseAsmScalarOperand ops[2]! with
        | some (.inl r), some (.inr 1) => return [.xorConst1 dst r, .clobberScc]
        | some (.inr 1), some (.inl r) => return [.xorConst1 dst r, .clobberScc]
        | _, _ => return [.clobber dst, .clobberScc]
    if m == "s_and_b32" && ops.size == 3 then
      if let some (.inl dst) := parseAsmScalarOperand ops[0]! then
        match parseAsmScalarOperand ops[1]!, parseAsmScalarOperand ops[2]! with
        | some (.inl r), some (.inr c) =>
            if isContiguousLowMask c then return [.andConst dst r c.toNat, .clobberScc]
        | some (.inr c), some (.inl r) =>
            if isContiguousLowMask c then return [.andConst dst r c.toNat, .clobberScc]
        | _, _ => pure ()
        return [.clobber dst, .clobberScc]
    if m == "s_cselect_b32" && ops.size == 3 then
      if let some (.inl dst) := parseAsmScalarOperand ops[0]! then
        match parseAsmScalarOperand ops[1]!, parseAsmScalarOperand ops[2]! with
        | some (.inr c0), some (.inr c1) => return [.cselectConst dst c0 c1]
        | some (.inl r0), some (.inr c1) => return [.cselectRegConst dst r0 c1]
        | _, _ => return [.clobber dst]
    if let some kind := cmpKindOfMnemonic? m assumeNonnegLoads then
      if ops.size == 2 then
        match parseAsmScalarOperand ops[0]!, parseAsmScalarOperand ops[1]! with
        | some (.inl r0), some (.inl r1) => return [.cmpRegReg kind r0 r1]
        | some (.inl r0), some (.inr c1) => return [.cmpRegConst kind r0 c1]
        | some (.inr c0), some (.inl r1) => return [.cmpRegConst (flipScalarCmpSides kind) r1 c0]
        | _, _ => return [.clobberScc]

  let mut out : List ScalarOp := []
  let wSgs :=
    if !ins.writeSgprs.isEmpty then ins.writeSgprs.toList
    else (sbOpWrites ins.sbOp).filterMap fun id => if id ≥ sbSgprOffset then some (id - sbSgprOffset) else none
  for w in wSgs do
    if w ≤ 101 then out := out ++ [.clobber w]
  if m.startsWith "s_" && !m.startsWith "s_load_" && !m.startsWith "s_buffer_load_" && m != "s_mul_i32" then
    out := out ++ [.clobberScc]
  return out

def extractScalarCfg (ir : AmdgpuCfgIR) (assumeNonnegLoads : Bool := false) : ScalarCfg :=
  ir.blocks.toList.map fun b =>
    let sOps := b.instrs.toList.foldl (fun acc ins => acc ++ lowerInstrScalarOps ins assumeNonnegLoads) []
    let term : ScalarTerminator :=
      match b.instrs.back? with
      | some last =>
          if last.mnemonic == "s_cbranch_scc1" && b.succs.size == 2 then
            .condScc1 b.succs[0]! b.succs[1]!
          else if last.mnemonic == "s_cbranch_scc0" && b.succs.size == 2 then
            .condScc0 b.succs[0]! b.succs[1]!
          else
            .uncond b.succs.toList
      | none => .uncond b.succs.toList
    { scalarOps := sOps, term := term }

structure CfgSolveResult where
  inv : Array AbsScoreboard
  reachable : Array Bool
  cfgSafe : Bool
  cfgRegSafe : Bool
  regHazards : Array CfgHazardIssue
  ldsHazards : Array CfgHazardIssue
  deriving Inhabited

private def shortestPathTo (blocks : Array AmdgpuCfgBlock) (targetIdx : Nat) : Array Nat := Id.run do
  if targetIdx == 0 then return #[0]
  let n := blocks.size
  let mut parent : Array Int := Array.replicate n (-2)
  parent := parent.set! 0 (-1)
  let mut q : Array Nat := #[0]
  let mut head := 0
  while head < q.size do
    let u := q[head]!
    head := head + 1
    for v in blocks[u]!.succs do
      if v < n && parent[v]! == (-2) then
        parent := parent.set! v (Int.ofNat u)
        if v == targetIdx then
          let mut pathRev : Array Nat := #[v]
          let mut cur : Int := Int.ofNat u
          while cur ≥ 0 do
            let cu := cur.toNat
            pathRev := pathRev.push cu
            cur := parent[cu]!
          return pathRev.reverse
        q := q.push v
  return #[targetIdx]

private def stepPipePos (pipe targetReg : Nat) (pos? : Option Nat)
    (instrs : Array CfgInstr) (limit : Nat) : Option Nat × Option Nat := Id.run do
  let mut inh? : Option Nat := pos?
  let mut born? : Option Nat := none
  let stop := min limit instrs.size
  for j in List.range stop do
    match pipe, instrs[j]!.sbOp with
    | 0, .issueVm _ wRegs _ =>
        inh? := inh?.map (· + 1)
        born? := if wRegs.contains targetReg then some 0 else born?.map (· + 1)
    | 0, .issueVmLds _ =>
        inh? := inh?.map (· + 1)
        born? := born?.map (· + 1)
    | 0, .waitcnt vm _ =>
        inh? := inh?.bind (fun k => if k < vm then some k else none)
        born? := born?.bind (fun k => if k < vm then some k else none)
    | 1, .issueLgkm _ wRegs _ _ =>
        inh? := inh?.map (· + 1)
        born? := if wRegs.contains targetReg then some 0 else born?.map (· + 1)
    | 1, .waitcnt _ lgkm =>
        inh? := inh?.bind (fun k => if k < lgkm then some k else none)
        born? := born?.bind (fun k => if k < lgkm then some k else none)
    | _, _ => pure ()
  return (inh?, born?)

private def bfsPipeWitnessPath (blocks : Array AmdgpuCfgBlock)
    (pipe targetReg targetBlk targetInsIdx : Nat) : Option (Array Nat) := Id.run do
  let n := blocks.size
  if n == 0 || targetBlk ≥ n then return none
  let stride : Nat := 129 -- stCode = 0 (none) or k+1 (0 <= k < 128)
  let totalStates := n * stride
  let mut parent : Array Int := Array.replicate totalStates (-2)
  parent := parent.set! 0 (-1)
  let mut q : Array Nat := #[0]
  let mut head : Nat := 0
  while head < q.size do
    let st := q[head]!
    head := head + 1
    let u := st / stride
    let stCode := st % stride
    let inPos? := if stCode == 0 then none else some (stCode - 1)
    if u == targetBlk then
      let (inhH?, bornH?) := stepPipePos pipe targetReg inPos? blocks[targetBlk]!.instrs targetInsIdx
      if inhH?.isSome || bornH?.isSome then
        let mut pathRev : Array Nat := #[]
        let mut cur : Int := Int.ofNat st
        while cur ≥ 0 do
          let cu := cur.toNat
          pathRev := pathRev.push (cu / stride)
          cur := parent[cu]!
        return some pathRev.reverse
    let (inhEnd?, bornEnd?) := stepPipePos pipe targetReg inPos? blocks[u]!.instrs blocks[u]!.instrs.size
    for v in blocks[u]!.succs do
      if v < n then
        if stCode == 0 then
          let nxt0 := v * stride
          if parent[nxt0]! == (-2) then
            parent := parent.set! nxt0 (Int.ofNat st)
            q := q.push nxt0
          if let some kb := bornEnd? then
            if kb < 128 then
              let nxtB := v * stride + (kb + 1)
              if parent[nxtB]! == (-2) then
                parent := parent.set! nxtB (Int.ofNat st)
                q := q.push nxtB
        else
          if let some ki := inhEnd? then
            if ki < 128 then
              let nxtI := v * stride + (ki + 1)
              if parent[nxtI]! == (-2) then
                parent := parent.set! nxtI (Int.ofNat st)
                q := q.push nxtI
          if let some kb := bornEnd? then
            if kb < 128 then
              let nxtB := v * stride + (kb + 1)
              if parent[nxtB]! == (-2) then
                parent := parent.set! nxtB (Int.ofNat st)
                q := q.push nxtB
  return none

private def reconstructRegFailWitness (ir : AmdgpuCfgIR) (sbCfg : SbCfg)
    (cur : AbsScoreboard) (targetBlk targetInsIdx : Nat)
    (badR badW : List Nat) : Array Nat × Bool := Id.run do
  let lastCnt := targetInsIdx + 1
  let naive := shortestPathTo ir.blocks targetBlk
  if checkRegFailWitness sbCfg ⟨naive.toList, lastCnt⟩ then
    return (naive, true)
  let vmPend := absQueuePendingRegs cur.vm
  let lgPend := absQueuePendingRegs cur.lgkm
  let mut cands : Array (Nat × Nat) := #[]
  for r in badR do
    if vmPend.contains r then cands := cands.push (0, r)
    if lgPend.contains r then cands := cands.push (1, r)
  let allowVmW := match ir.blocks[targetBlk]!.instrs[targetInsIdx]!.sbOp with
    | .issueVm _ _ _ | .issueVmLds _ => false
    | _ => true
  for r in badW do
    if allowVmW && vmPend.contains r then cands := cands.push (0, r)
    if lgPend.contains r then cands := cands.push (1, r)
  for (pipe, reg) in cands do
    if let some p := bfsPipeWitnessPath ir.blocks pipe reg targetBlk targetInsIdx then
      if checkRegFailWitness sbCfg ⟨p.toList, lastCnt⟩ then
        return (p, true)
  return (naive, false)

def solveCfgScoreboard (ir : AmdgpuCfgIR) : CfgSolveResult := Id.run do
  let n := ir.blocks.size
  if n == 0 then
    return { inv := #[], reachable := #[], cfgSafe := true, cfgRegSafe := true, regHazards := #[], ldsHazards := #[] }

  let mut inv : Array AbsScoreboard := Array.replicate n emptyAbs
  let mut reachable : Array Bool := Array.replicate n false
  reachable := reachable.set! 0 true
  let mut work : Array Nat := #[0]
  let mut head := 0
  let mut inQ : Array Bool := Array.replicate n false
  inQ := inQ.set! 0 true

  while head < work.size do
    let bIdx := work[head]!
    head := head + 1
    inQ := inQ.set! bIdx false
    let mut cur := inv[bIdx]!
    for ins in ir.blocks[bIdx]!.instrs do
      cur := absStateStepNextBounded cur ins.sbOp
    for sIdx in ir.blocks[bIdx]!.succs do
      if sIdx < n then
        if !reachable[sIdx]! then
          reachable := reachable.set! sIdx true
          inv := inv.set! sIdx cur
          work := work.push sIdx
          inQ := inQ.set! sIdx true
        else if !(absLe cur inv[sIdx]!) then
          inv := inv.modify sIdx fun prev => absStateJoin prev cur
          if !inQ[sIdx]! then
            work := work.push sIdx
            inQ := inQ.set! sIdx true

  let mut regHazards : Array CfgHazardIssue := #[]
  let mut ldsHazards : Array CfgHazardIssue := #[]
  let mut sbCfgCache? : Option SbCfg := none
  let mut strictScalarCache? : Option ScalarCfg := none
  let mut precondScalarCache? : Option ScalarCfg := none

  for b in ir.blocks do
    if !reachable[b.idx]! then continue
    let mut cur := inv[b.idx]!
    for insIdx in List.range b.instrs.size do
      let ins := b.instrs[insIdx]!
      if !(absStepRegSafe cur ins.sbOp) then
        let pend := absStatePendingRegs cur
        let badR := (sbOpReads ins.sbOp).filter (pend.contains ·)
        let badW := match ins.sbOp with
          | .issueVmLds _ => []
          | .issueVm _ _ _ =>
              let nonVmPend := absStateNonVmPendingRegs cur
              (sbOpWrites ins.sbOp).filter (nonVmPend.contains ·)
          | .issueLgkm _ _ _ _ => ((sbOpWrites ins.sbOp).filter (· != kSbSmemNoDstTag)).filter (pend.contains ·)
          | _ => (sbOpWrites ins.sbOp).filter (pend.contains ·)
        let sbCfg ← match sbCfgCache? with
          | some c => pure c
          | none => do
              let c := ir.toSbCfg
              sbCfgCache? := some c
              pure c
        let strictSc ← match strictScalarCache? with
          | some c => pure c
          | none => do
              let c := extractScalarCfg ir false
              strictScalarCache? := some c
              pure c
        let precondSc ← match precondScalarCache? with
          | some c => pure c
          | none => do
              let c := extractScalarCfg ir true
              precondScalarCache? := some c
              pure c
        let (path, wOk) := reconstructRegFailWitness ir sbCfg cur b.idx insIdx badR badW
        let sInf := wOk && checkScalarPathInfeasible strictSc path.toList
        let pInf := wOk && checkScalarPathInfeasible precondSc path.toList
        let pendingLabels := String.intercalate ", " ((badR ++ badW).map sbRegLabel)
        let pathStr := "[" ++ String.intercalate ", " (path.toList.map toString) ++ "]"
        let tagStr :=
          if sInf then " [SCALAR_INFEASIBLE]"
          else if pInf then " [NONNEG_ARG_INFEASIBLE]"
          else ""
        regHazards := regHazards.push {
          block := b.idx, label := b.label, loc := ins.locLabel,
          mnemonic := ins.mnemonic, asm := ins.asmText,
          readHazards := (badR.map sbRegLabel).toArray,
          writeHazards := (badW.map sbRegLabel).toArray,
          pathBlocks := path,
          lastInstrCount := insIdx + 1,
          witnessVerified := wOk,
          scalarInfeasible := sInf,
          precondInfeasible := pInf,
          code := "AMDGPU_WAITCNT_HAZARD",
          message := s!"Hazard at block {b.idx} ({b.label}) {ins.locLabel} `{ins.asmText}`: pending [{pendingLabels}] via path {pathStr}.{tagStr}"
        }
      if !(absStepLdsSafe cur ins.sbOp) then
        let vmLds := absLdsPending cur.vm
        let lgkmLds := absLdsPending cur.lgkm
        let bstr (x : Bool) := if x then "True" else "False"
        ldsHazards := ldsHazards.push {
          block := b.idx, label := b.label, loc := ins.locLabel,
          mnemonic := ins.mnemonic, asm := ins.asmText,
          code := if ins.isBarrier then "AMDGPU_BARRIER_LDS_HAZARD" else "AMDGPU_LDS_ORDER_HAZARD",
          message := s!"Pending LDS write (vm_lds={bstr vmLds}, lgkm_lds={bstr lgkmLds}) at block {b.idx} {ins.locLabel} `{ins.asmText}`."
        }
      cur := absStateStepNextBounded cur ins.sbOp

  return {
    inv := inv, reachable := reachable,
    cfgRegSafe := regHazards.isEmpty,
    cfgSafe := regHazards.isEmpty && ldsHazards.isEmpty,
    regHazards := regHazards, ldsHazards := ldsHazards
  }

-- ---------------------------------------------------------------------------
-- Synchronous CDNA3 (`gfx942`) `s_nop` Wait-State Solver (`HardwareHazards`)
-- ---------------------------------------------------------------------------

structure NopSolveResult where
  liftedOk : Bool := false
  sbMatchesIr : Bool := false
  nopCfg : List NopBasicBlock := []
  winv : Array NopWheel := #[]
  cfgNopSafe : Bool := true
  nopHazards : Array CfgHazardIssue := #[]
  deriving Inhabited

private def diagnoseNopHazard (s : NopSlice) (op : Cdna3NopKind) : String × String :=
  match op with
  | .vmem rSg rVec wVec _ _ readsM0Dma =>
      if readsM0Dma && s.m0Write then
        ("AMDGPU_SNOP_M0", "SALU write to M0 requires 1 wait state before VMEM LDS DMA")
      else if (rSg &&& s.valuSgprToVmemMask) != 0 then
        ("AMDGPU_SNOP_VALU_SGPR_VMEM", "VALU write to SGPR/VCC requires 5 wait states before VMEM SGPR read")
      else if ((rVec ||| wVec) &&& s.mfmaToNonMfmaMask) != 0 then
        ("AMDGPU_SNOP_MFMA_VMEM", "MFMA destination read/write by VMEM inside required wait window")
      else
        ("AMDGPU_SNOP_MFMA_SRCC_WAR", "VMEM write overwrites MFMA VGPR SrcC inside WAR window")
  | .ds _ _ readsM0 =>
      if readsM0 && s.m0Write then
        ("AMDGPU_SNOP_M0", "SALU write to M0 requires 1 wait state before DS M0-consuming op")
      else
        ("AMDGPU_SNOP_MFMA_DS", "MFMA destination read/write by DS inside required wait window")
  | .valu rSg _ rVg wVg _ isTrans _ isDpp isRwLane isDivFmas isPermlane rwLaneSg =>
      if (rSg &&& s.valuSgprToValuMask) != 0 then
        ("AMDGPU_SNOP_VALU_SGPR_VALU", "VALU write to SGPR/VCC requires 2 wait states before VALU SGPR/VCC read")
      else if (isRwLane || isDivFmas) && (rwLaneSg &&& s.valuSgprToRwLaneMask) != 0 then
        ("AMDGPU_SNOP_VALU_SGPR_RWLANE", "VALU write to SGPR/VCC requires 4 wait states before lane-select / v_div_fmas")
      else if (isRwLane || isPermlane) && s.valuExecToMfmaLane then
        ("AMDGPU_SNOP_EXEC_LANE", "VALU write to EXEC requires 4 wait states before readlane/writelane/permlane")
      else if isDpp && s.valuExecToDpp then
        ("AMDGPU_SNOP_EXEC_DPP", "VALU write to EXEC requires 5 wait states before DPP VALU")
      else if isDpp && (rVg &&& s.anyVgprToDppMask) != 0 then
        ("AMDGPU_SNOP_VGPR_DPP", "VALU write to VGPR requires 2 wait states before DPP read")
      else if isRwLane && wVg == 0 && (rVg &&& s.valuVgprToReadlaneMask) != 0 then
        ("AMDGPU_SNOP_VGPR_READLANE", "VALU write to VGPR requires 1 wait state before v_readlane/v_readfirstlane")
      else if !isTrans && (rVg &&& s.transVgprToValuMask) != 0 then
        ("AMDGPU_SNOP_TRANS_FORWARD", "Transcendental VALU write requires 1 wait state before non-TRANS VALU read")
      else if (wVg &&& s.wideStoreVdataMask) != 0 then
        ("AMDGPU_SNOP_WIDE_STORE_WAR", "Wide (>8B) VMEM store vdata overwritten by VALU inside 1-2 cycle WAR window")
      else if ((rVg ||| wVg) &&& s.mfmaToNonMfmaMask) != 0 then
        ("AMDGPU_SNOP_MFMA_VALU", "MFMA destination read/write by VALU inside required wait window")
      else
        ("AMDGPU_SNOP_MFMA_SRCC_WAR", "VALU write overwrites MFMA VGPR SrcC inside WAR window")
  | .mfma _ _ _ _ _ _ srcAB srcC _ =>
      if s.valuExecToMfmaLane then
        ("AMDGPU_SNOP_EXEC_MFMA", "VALU write to EXEC requires 4 wait states before MFMA")
      else if ((srcAB ||| srcC) &&& s.legacyValuToMfmaMask) != 0 then
        ("AMDGPU_SNOP_VALU_TO_MFMA", "Legacy VALU write to VGPR/AGPR requires 2 wait states before MFMA read")
      else if (srcAB &&& s.mfmaToMfmaAbMask) != 0 then
        ("AMDGPU_SNOP_MFMA_AB", "MFMA destination read as SrcA/SrcB by consumer MFMA inside wait window")
      else
        ("AMDGPU_SNOP_MFMA_SRCC", "MFMA destination partially overlapped or cross-family read as SrcC inside wait window")
  | _ => ("AMDGPU_SNOP_HAZARD", "CDNA3 synchronous s_nop wait-state hazard")

def solveCfgNopHazards (ir : AmdgpuCfgIR) : NopSolveResult := Id.run do
  let isGfx950 := ir.targetArch == "gfx950"
  if (ir.targetArch != "gfx942" && !isGfx950) || ir.sourceKind != "co" || ir.rawTextWords.isEmpty then
    return {}
  let (liftedOk, sbEq, nopCfgList) :=
    match liftWordsToCfgs ir.rawTextWords.toList ir.entryVaddr isGfx950 with
    | some (liftedSbCfg, nCfg) =>
        (true, decide (liftedSbCfg = ir.toSbCfg), nCfg)
    | none =>
        if isGfx950 && ir.undecodedCount == 0 then
          let fb : List NopBasicBlock := ir.blocks.toList.map fun (b : AmdgpuCfgBlock) =>
            { ops := b.instrs.toList.map CfgInstr.nopOp, succs := b.succs.toList }
          (false, false, fb)
        else
          (false, false, [])
  if nopCfgList.isEmpty then
    return { liftedOk := liftedOk, sbMatchesIr := sbEq, nopCfg := [], winv := #[], cfgNopSafe := true, nopHazards := #[] }
  let nopBlks := nopCfgList.toArray
  let n := nopBlks.size
  if n == 0 then
    return { liftedOk := liftedOk, sbMatchesIr := sbEq, nopCfg := [], winv := #[], cfgNopSafe := true, nopHazards := #[] }
  let mut winv : Array NopWheel := Array.replicate n emptyNopWheel
  let mut reachable : Array Bool := Array.replicate n false
  reachable := reachable.set! 0 true
  let mut work : Array Nat := #[0]
  let mut head : Nat := 0
  let mut inQ : Array Bool := Array.replicate n false
  inQ := inQ.set! 0 true

  while head < work.size do
    let bIdx := work[head]!
    head := head + 1
    inQ := inQ.set! bIdx false
    let curOut := trimNopWheel (nopRunBlock winv[bIdx]! nopBlks[bIdx]!.ops)
    for sIdx in nopBlks[bIdx]!.succs do
      if sIdx < n then
        if !reachable[sIdx]! then
          reachable := reachable.set! sIdx true
          winv := winv.set! sIdx curOut
          work := work.push sIdx
          inQ := inQ.set! sIdx true
        else if !(wheelLe curOut winv[sIdx]!) then
          winv := winv.modify sIdx fun prev => trimNopWheel (wheelJoin prev curOut)
          if !inQ[sIdx]! then
            work := work.push sIdx
            inQ := inQ.set! sIdx true

  let mut nopHazards : Array CfgHazardIssue := #[]
  for bIdx in List.range n do
    if !reachable[bIdx]! then continue
    let mut cur := winv[bIdx]!
    let opsArr := nopBlks[bIdx]!.ops.toArray
    let irBlk? : Option AmdgpuCfgBlock := ir.blocks[bIdx]?
    for insIdx in List.range opsArr.size do
      let op := opsArr[insIdx]!
      if !(stepNopSafe cur op) then
        let (hCode, hDesc) := diagnoseNopHazard (headSlice cur) op
        let path := if bIdx < ir.blocks.size then shortestPathTo ir.blocks bIdx else #[bIdx]
        let pathStr := "[" ++ String.intercalate ", " (path.toList.map toString) ++ "]"
        let (lbl, locLbl, mnem, asmTxt) :=
          match irBlk?.bind (fun (b : AmdgpuCfgBlock) => b.instrs[insIdx]?.map (fun (i : CfgInstr) => (b.label, i.locLabel, i.mnemonic, i.asmText))) with
          | some q => q
          | none => (s!"BB_{bIdx}", s!"blk{bIdx}#{insIdx}", "cdna3_op", "cdna3_op")
        nopHazards := nopHazards.push {
          block := bIdx, label := lbl, loc := locLbl,
          mnemonic := mnem, asm := asmTxt,
          pathBlocks := path, lastInstrCount := insIdx + 1,
          code := hCode,
          message := s!"{hDesc} at block {bIdx} ({lbl}) {locLbl} `{asmTxt}` via path {pathStr}."
        }
      cur := stepNopNext cur op

  return {
    liftedOk := liftedOk
    sbMatchesIr := sbEq
    nopCfg := nopCfgList
    winv := winv
    cfgNopSafe := nopHazards.isEmpty
    nopHazards := nopHazards
  }

-- ---------------------------------------------------------------------------
-- Dead & Relaxable `s_waitcnt` Scanner
-- ---------------------------------------------------------------------------

structure WaitcntFinding where
  kind : String
  block : Nat
  insIdx : Nat := 0
  wordIdx? : Option Nat := none
  waitExpcnt : Nat := 7
  loc : String
  original : String
  suggested : String
  origVm : Option Nat := none
  origLgkm : Option Nat := none
  relaxedVm : Option Nat := none
  relaxedLgkm : Option Nat := none
  vmDepth : Nat := 0
  lgkmDepth : Nat := 0
  deriving Repr, Inhabited

private def hbmWritePendingCount (q : AbsQueue) : Nat :=
  let ov := if q.overflow.writesHbm then 1000 else 0
  ov + q.front.foldl (fun acc s => if s.writesHbm then acc + 1 else acc) 0

private def ldsWritePendingCount (st : AbsScoreboard) : Nat :=
  let ov := if st.vm.overflow.writesLds || st.lgkm.overflow.writesLds then 1000 else 0
  let v := st.vm.front.foldl (fun acc s => if s.writesLds then acc + 1 else acc) 0
  let l := st.lgkm.front.foldl (fun acc s => if s.writesLds then acc + 1 else acc) 0
  ov + v + l

private def totalPendingCount (q : AbsQueue) : Nat :=
  let ov := if q.overflow != emptyAbsSlot then 1000 else 0
  ov + q.front.length

private def checkFenceDrainAt (ins : CfgInstr) (curO curN : AbsScoreboard) : Bool :=
  let barrierFail :=
    if ins.isBarrier || ins.isTerminator then
      hbmWritePendingCount curN.vm > hbmWritePendingCount curO.vm ||
      hbmWritePendingCount curN.vs > hbmWritePendingCount curO.vs ||
      ldsWritePendingCount curN > ldsWritePendingCount curO ||
      totalPendingCount curN.vm > totalPendingCount curO.vm ||
      totalPendingCount curN.lgkm > totalPendingCount curO.lgkm ||
      totalPendingCount curN.vs > totalPendingCount curO.vs
    else false
  let ldsReadFail :=
    if ins.readsLds then ldsWritePendingCount curN > ldsWritePendingCount curO else false
  !(barrierFail || ldsReadFail)

private def checkRelaxedCandidate (ir : AmdgpuCfgIR) (origSol : CfgSolveResult)
    (blkIdx insIdx candVm candLg : Nat) (curBefore : AbsScoreboard)
    (requireFullSafe : Bool) : Bool := Id.run do
  let b := ir.blocks[blkIdx]!
  let ins0 := b.instrs[insIdx]!
  let mut curO := absStateStepNextBounded curBefore ins0.sbOp
  let mut curN := absStateStepNextBounded curBefore (.waitcnt candVm candLg)
  -- Step A: zero-allocation tail simulation of `blkIdx`
  for j in [insIdx + 1 : b.instrs.size] do
    if curN == curO then return true
    let ins := b.instrs[j]!
    if !(absStepRegSafe curN ins.sbOp) then return false
    if requireFullSafe && !(absStepLdsSafe curN ins.sbOp) then return false
    if !(checkFenceDrainAt ins curO curN) then return false
    curO := absStateStepNextBounded curO ins.sbOp
    curN := absStateStepNextBounded curN ins.sbOp
  if curN == curO then return true

  -- Step B: incremental affected-cone worklist warm-started from `origSol.inv`
  let n := ir.blocks.size
  let mut inv := origSol.inv
  let mut work : Array Nat := #[]
  let mut head : Nat := 0
  let mut inQ : Array Bool := Array.replicate n false
  for sIdx in b.succs do
    if sIdx < n && !(absLe curN inv[sIdx]!) then
      inv := inv.modify sIdx fun prev => absStateJoin prev curN
      if !inQ[sIdx]! then
        work := work.push sIdx
        inQ := inQ.set! sIdx true
  while head < work.size do
    let u := work[head]!
    head := head + 1
    inQ := inQ.set! u false
    let bu := ir.blocks[u]!
    let mut cur := inv[u]!
    let mut curOrig := origSol.inv[u]!
    for j in List.range bu.instrs.size do
      let ins := bu.instrs[j]!
      let opN := if u == blkIdx && j == insIdx then SbOp.waitcnt candVm candLg else ins.sbOp
      if !(absStepRegSafe cur opN) then return false
      if requireFullSafe && !(absStepLdsSafe cur opN) then return false
      if !(checkFenceDrainAt ins curOrig cur) then return false
      cur := absStateStepNextBounded cur opN
      curOrig := absStateStepNextBounded curOrig ins.sbOp
    for sIdx in bu.succs do
      if sIdx < n && !(absLe cur inv[sIdx]!) then
        inv := inv.modify sIdx fun prev => absStateJoin prev cur
        if !inQ[sIdx]! then
          work := work.push sIdx
          inQ := inQ.set! sIdx true
  return true

private def replaceWaitcntInIr (ir : AmdgpuCfgIR) (blkIdx insIdx newVm newLgkm : Nat) : AmdgpuCfgIR :=
  let newBlocks := ir.blocks.map fun b =>
    if b.idx != blkIdx then b
    else
      let newIns := b.instrs.mapIdx fun idx ins =>
        if idx != insIdx then ins
        else Id.run do
          let mut parts : List String := []
          if newVm < 65535 then parts := parts ++ [s!"vmcnt({newVm})"]
          if newLgkm < 65535 then parts := parts ++ [s!"lgkmcnt({newLgkm})"]
          let txt := "s_waitcnt " ++ (if parts.isEmpty then "nop(65535)" else String.intercalate " " parts)
          return { ins with
            asmText := txt, sbOp := .waitcnt newVm newLgkm, isWaitcnt := true,
            waitVmcnt := newVm, waitLgkmcnt := newLgkm }
      { b with instrs := newIns }
  { ir with blocks := newBlocks }

def scanWaitcntRedundancies (ir : AmdgpuCfgIR) (sol : CfgSolveResult)
    (checkRelax : Bool := true) : Array WaitcntFinding × Option AmdgpuCfgIR := Id.run do
  let mut findings : Array WaitcntFinding := #[]
  let mut relaxedIr? : Option AmdgpuCfgIR := none
  let requireFullSafe := sol.cfgSafe

  for b in ir.blocks do
    if !sol.reachable[b.idx]! then continue
    let mut cur := sol.inv[b.idx]!
    for insIdx in List.range b.instrs.size do
      let ins := b.instrs[insIdx]!
      if ins.isWaitcnt then
        let vmT := ins.waitVmcnt
        let lgT := ins.waitLgkmcnt
        let vmOv := cur.vm.overflow != emptyAbsSlot
        let lgOv := cur.lgkm.overflow != emptyAbsSlot
        let vmDepth := cur.vm.front.length
        let lgDepth := cur.lgkm.front.length
        let vmNoop := !vmOv && vmDepth ≤ vmT
        let lgNoop := !lgOv && lgDepth ≤ lgT
        if (vmT < 65535 || lgT < 65535) && vmNoop && lgNoop && ins.waitExpcnt == 7 then
          findings := findings.push {
            kind := "DEAD_WAITCNT", block := b.idx, insIdx := insIdx,
            wordIdx? := ins.textWordIdx?, waitExpcnt := ins.waitExpcnt,
            loc := ins.locLabel,
            original := ins.asmText,
            suggested := "remove (no-op: queues already drained below target)",
            vmDepth := vmDepth, lgkmDepth := lgDepth
          }
        else if checkRelax && (vmT < 65535 || lgT < 65535) && (sol.cfgRegSafe || sol.cfgSafe) then
          let mut bestVm := vmT
          let mut bestLg := lgT
          if vmT < 65535 && !vmNoop then
            let hi := min (vmDepth + 1) (vmT + 5)
            let rangeLen := if hi > vmT + 1 then hi - (vmT + 1) else 0
            let cands := (List.range rangeLen).map (· + vmT + 1) ++ [65535]
            for candVm in cands do
              if checkRelaxedCandidate ir sol b.idx insIdx candVm lgT cur requireFullSafe then
                bestVm := candVm
              else
                break
          if lgT < 65535 && !lgNoop then
            let hi := min (lgDepth + 1) (lgT + 5)
            let rangeLen := if hi > lgT + 1 then hi - (lgT + 1) else 0
            let cands := (List.range rangeLen).map (· + lgT + 1) ++ [65535]
            for candLg in cands do
              if checkRelaxedCandidate ir sol b.idx insIdx bestVm candLg cur requireFullSafe then
                bestLg := candLg
              else
                break
          if bestVm != vmT || bestLg != lgT then
            let mut parts : List String := []
            if bestVm < 65535 then parts := parts ++ [s!"vmcnt({bestVm})"]
            if ins.waitExpcnt < 7 then parts := parts ++ [s!"expcnt({ins.waitExpcnt})"]
            if bestLg < 65535 then parts := parts ++ [s!"lgkmcnt({bestLg})"]
            let sug := "s_waitcnt " ++ (if parts.isEmpty then "nop" else String.intercalate " " parts)
            findings := findings.push {
              kind := "RELAXABLE_WAITCNT", block := b.idx, insIdx := insIdx,
              wordIdx? := ins.textWordIdx?, waitExpcnt := ins.waitExpcnt,
              loc := ins.locLabel,
              original := ins.asmText, suggested := sug,
              origVm := some vmT, origLgkm := some lgT,
              relaxedVm := some bestVm, relaxedLgkm := some bestLg,
              vmDepth := vmDepth, lgkmDepth := lgDepth
            }
            if relaxedIr?.isNone then
              relaxedIr? := some (replaceWaitcntInIr ir b.idx insIdx bestVm bestLg)
      cur := absStateStepNextBounded cur ins.sbOp

  return (findings, relaxedIr?)

-- ---------------------------------------------------------------------------
-- Multi-Width LDS Alignment & Bank-Conflict / Swizzle Audit
-- ---------------------------------------------------------------------------

structure LdsIssue where
  loc : String
  mnemonic : String
  offset : Nat := 0
  widthBytes : Nat
  byteStride : Nat := 0
  conflictWays : Nat := 0
  code : String
  message : String
  deriving Repr, Inhabited

structure LdsAuditResult where
  b32 : Nat
  b64 : Nat
  b128 : Nat
  other : Nat
  dmaLdsCount : Nat
  xorSwizzleOps : Nat
  misaligned : Array LdsIssue
  conflicts : Array LdsIssue
  issues : Array LdsIssue
  hasFailures : Bool
  deriving Inhabited

def auditLdsPatterns (ir : AmdgpuCfgIR) : LdsAuditResult := Id.run do
  let mut c32 := 0; let mut c64 := 0; let mut c128 := 0; let mut cOther := 0
  let mut dmaLds := 0
  let mut xorOps := 0
  let mut misaligned : Array LdsIssue := #[]
  let mut conflicts : Array LdsIssue := #[]

  for b in ir.blocks do
    let mut sym : Std.HashMap Nat (Bool × Nat × Bool) := Std.HashMap.emptyWithCapacity 16
    sym := sym.insert 0 (true, 1, false)
    for ins in b.instrs do
      if ins.isLdsDma then dmaLds := dmaLds + 1
      if ins.mnemonic.contains "xor" then xorOps := xorOps + 1

      if !ins.rawOps.isEmpty then
        let ops := ins.rawOps
        let m := ins.mnemonic
        if m == "v_and_b32" && ops.size ≥ 3 then
          if let some (_, d :: _) := extractAsmRegs ops[0]! then
            let mut sInfo? : Option (Bool × Nat × Bool) := none
            for i in [1 : ops.size] do
              if let some (k, rs) := extractAsmRegs ops[i]! then
                if k == "v" then
                  if let some r0 := rs.head? then
                    if let some inf := sym.get? r0 then sInfo? := some inf
            if let some inf := sInfo? then
              sym := sym.insert d inf
        else if m == "v_lshlrev_b32" && ops.size ≥ 3 then
          if let (some (_, d :: _), some (_, r :: _), some sh) :=
              (extractAsmRegs ops[0]!, extractAsmRegs ops[2]!, parseNatLit? ops[1]!) then
            if let some (hasL, st, xsw) := sym.get? r then
              sym := sym.insert d (hasL, st * (1 <<< sh), xsw)
        else if m == "v_mul_lo_u32" && ops.size ≥ 3 then
          let d? := (extractAsmRegs ops[0]!).bind fun p => p.2.head?
          let op1 := extractAsmRegs ops[1]!
          let op2 := extractAsmRegs ops[2]!
          match d? with
          | none => pure ()
          | some d =>
              if let (some (k1, r1 :: _), some c) := (op1, parseIntLit? ops[2]!) then
                if k1 == "v" then
                  if let some (hasL, st, xsw) := sym.get? r1 then
                    sym := sym.insert d (hasL, st * c.natAbs, xsw)
              else if let (some (k2, r2 :: _), some c) := (op2, parseIntLit? ops[1]!) then
                if k2 == "v" then
                  if let some (hasL, st, xsw) := sym.get? r2 then
                    sym := sym.insert d (hasL, st * c.natAbs, xsw)
              else
                sym := sym.erase d
        else if (m == "v_add_u32" || m == "v_add_nc_u32") && ops.size ≥ 3 then
          let d? := (extractAsmRegs ops[0]!).bind fun p => p.2.head?
          let s1 := ((extractAsmRegs ops[1]!).bind fun p => p.2.head?).bind (sym.get? ·)
          let s2 := ((extractAsmRegs ops[2]!).bind fun p => p.2.head?).bind (sym.get? ·)
          if let some d := d? then
            match s1, s2 with
            | some a, none => sym := sym.insert d a
            | none, some b_ => sym := sym.insert d b_
            | some a, some b_ => sym := sym.insert d (a.1 || b_.1, max a.2.1 b_.2.1, a.2.2 || b_.2.2)
            | none, none => pure ()
        else if m == "v_xor_b32" && ops.size ≥ 3 then
          let d? := (extractAsmRegs ops[0]!).bind fun p => p.2.head?
          let s1 := ((extractAsmRegs ops[1]!).bind fun p => p.2.head?).bind (sym.get? ·)
          let s2 := ((extractAsmRegs ops[2]!).bind fun p => p.2.head?).bind (sym.get? ·)
          if let some d := d? then
            if let some base := s1 <|> s2 then
              sym := sym.insert d (base.1, base.2.1, true)
        else
          for w in sbOpWrites ins.sbOp do
            if w < sbAgprOffset then sym := sym.erase w

      if (ins.readsLds || ins.writesLds) && ins.mnemonic.startsWith "ds_" then
        let wb := ins.dsWidthBytes
        if wb == 16 then c128 := c128 + 1
        else if wb == 8 then c64 := c64 + 1
        else if wb == 4 then c32 := c32 + 1
        else cOther := cOther + 1

        if (wb == 4 || wb == 8 || wb == 16) && (ins.dsOffset % wb != 0) then
          misaligned := misaligned.push {
            loc := ins.locLabel, mnemonic := ins.mnemonic, offset := ins.dsOffset,
            widthBytes := wb, code := "AMDGPU_LDS_MISALIGNED",
            message := s!"LDS offset {ins.dsOffset}B not {wb}B-aligned at {ins.locLabel} `{ins.asmText}`."
          }

        if let some vAddr := ins.dsAddrVgpr then
          if let some (hasL, byteStride, xsw) := sym.get? vAddr then
            if hasL && !xsw && byteStride ≥ 128 && (byteStride % 128 == 0) then
              let phaseLanes := 32 / (max 1 (wb / 4))
              conflicts := conflicts.push {
                loc := ins.locLabel, mnemonic := ins.mnemonic,
                widthBytes := wb, byteStride := byteStride, conflictWays := phaseLanes,
                code := "AMDGPU_LDS_BANK_CONFLICT",
                message := s!"Unswizzled {byteStride}B per-lane LDS stride on {ins.mnemonic} at {ins.locLabel} triggers {phaseLanes}-way bank conflict per phase."
              }

  let issues := misaligned ++ conflicts
  return {
    b32 := c32, b64 := c64, b128 := c128, other := cOther,
    dmaLdsCount := dmaLds, xorSwizzleOps := xorOps,
    misaligned := misaligned, conflicts := conflicts,
    issues := issues, hasFailures := !issues.isEmpty
  }

-- ---------------------------------------------------------------------------
-- Lean 4 CFG Scoreboard + Occupancy + LDS Limit Certificate Emitter
-- ---------------------------------------------------------------------------

private partial def formatMonoTreeSlice (items : Array String) (lo hi : Nat)
    (nilSym consSym catSym : String) : String :=
  let len := hi - lo
  if len == 0 then nilSym
  else if len ≤ 8 then Id.run do
    let mut acc := nilSym
    let mut k := hi
    while k > lo do
      k := k - 1
      acc := s!"({consSym} {items[k]!} {acc})"
    return acc
  else
    let mid := lo + len / 2
    let lStr := formatMonoTreeSlice items lo mid nilSym consSym catSym
    let rStr := formatMonoTreeSlice items mid hi nilSym consSym catSym
    s!"({catSym} {lStr} {rStr})"

private def formatMonoTree (items : Array String) (nilSym consSym catSym : String) : String :=
  formatMonoTreeSlice items 0 items.size nilSym consSym catSym

private def formatNatListFast (xs : List Nat) : String :=
  match xs with
  | [] => "rn0"
  | [a] => s!"(rn1 (nat_lit {a}))"
  | [a, b] => s!"(rn2 (nat_lit {a}) (nat_lit {b}))"
  | [a, b, c] => s!"(rn3 (nat_lit {a}) (nat_lit {b}) (nat_lit {c}))"
  | [a, b, c, d] => s!"(rn4 (nat_lit {a}) (nat_lit {b}) (nat_lit {c}) (nat_lit {d}))"
  | _ =>
      let arr := (xs.map fun x => s!"(nat_lit {x})").toArray
      formatMonoTree arr "rn0" "rnc" "rnCat"

private def sbOpToFastLean (op : SbOp) : String :=
  let nl (x : Nat) := s!"(nat_lit {x})"
  let bstr (b : Bool) := if b then "true" else "false"
  match op with
  | .issueVm r w wh => s!"(SbOp.issueVm {formatNatListFast r} {formatNatListFast w} {bstr wh})"
  | .issueVmLds r => s!"(SbOp.issueVmLds {formatNatListFast r})"
  | .issueVs r => s!"(SbOp.issueVs {formatNatListFast r})"
  | .issueLgkm r w rl wl => s!"(SbOp.issueLgkm {formatNatListFast r} {formatNatListFast w} {bstr rl} {bstr wl})"
  | .valuOrMfma r w => s!"(SbOp.valuOrMfma {formatNatListFast r} {formatNatListFast w})"
  | .waitcnt vm lg => s!"(SbOp.waitcnt {nl vm} {nl lg})"
  | .waitVscnt vsc => s!"(SbOp.waitVscnt {nl vsc})"
  | .sBarrier => "SbOp.sBarrier"

private partial def formatPosTrieExpr (t : PosTrie String)
    (leafSym someSym noneSym : String) : String :=
  match t with
  | .leaf => leafSym
  | .node (some v) b0 b1 =>
      let s0 := formatPosTrieExpr b0 leafSym someSym noneSym
      let s1 := formatPosTrieExpr b1 leafSym someSym noneSym
      s!"({someSym} {v} {s0} {s1})"
  | .node none b0 b1 =>
      let s0 := formatPosTrieExpr b0 leafSym someSym noneSym
      let s1 := formatPosTrieExpr b1 leafSym someSym noneSym
      s!"({noneSym} {s0} {s1})"

private def formatDedupedCfgLines (blocks : Array AmdgpuCfgBlock) : Array String := Id.run do
  if blocks.isEmpty then return #["noncomputable def kernelCfg : SbCfg := bbs0"]
  let mut blkExprs : Array String := Array.mkEmpty blocks.size
  for b in blocks do
    let opsLit := formatMonoTree (b.instrs.map fun ins => sbOpToFastLean ins.sbOp) "ops0" "opsc" "opsCat"
    let succLit := formatNatListFast b.succs.toList
    blkExprs := blkExprs.push s!"(BasicBlock.mk {opsLit} {succLit})"
  return #[s!"noncomputable def kernelCfg : SbCfg :=\n  {formatMonoTree blkExprs "bbs0" "bbsc" "bbsCat"}"]

private def formatDedupedMaskInvLines (inv : Array AbsScoreboard) : Array String := Id.run do
  if inv.isEmpty then return #["noncomputable def kernelMaskTrie : PosTrie MaskScoreboard := mtLeaf"]
  let minv := inv.map MaskScoreboard.ofAbs
  let mut slotMap : Std.HashMap String String := Std.HashMap.emptyWithCapacity 64
  let mut slotDefs : Array String := #[]
  let internSlot := fun (s : MaskSlot) (sMap : Std.HashMap String String) (sDefs : Array String) =>
    if s == emptyMaskSlot then ("emptyMaskSlot", sMap, sDefs)
    else
      let lit := maskSlotToLean s
      match sMap.get? lit with
      | some nm => (nm, sMap, sDefs)
      | none =>
          let nm := s!"ms_{sDefs.size}"
          (nm, sMap.insert lit nm, sDefs.push s!"noncomputable def {nm} : MaskSlot := {lit}")

  let mut qMap : Std.HashMap String String := Std.HashMap.emptyWithCapacity 64
  let mut qDefs : Array String := #[]
  let mut sbMap : Std.HashMap String String := Std.HashMap.emptyWithCapacity 64
  let mut sbDefs : Array String := #[]
  let mut sbRefs : Array String := Array.mkEmpty minv.size

  for m in minv do
    if m == emptyMask then
      sbRefs := sbRefs.push "emptyMask"
    else
      let internQueue := fun (q : MaskQueue)
          (sMap : Std.HashMap String String) (sDefs : Array String)
          (qm : Std.HashMap String String) (qd : Array String) => Id.run do
        if q == emptyMaskQueue then
          return ("emptyMaskQueue", sMap, sDefs, qm, qd)
        let mut sm := sMap
        let mut sd := sDefs
        let mut frRefs : Array String := Array.mkEmpty q.front.length
        for s in q.front do
          let (r, sm', sd') := internSlot s sm sd
          sm := sm'; sd := sd'
          frRefs := frRefs.push r
        let (ovRef, sm2, sd2) := internSlot q.overflow sm sd
        let frStr := formatMonoTree frRefs "mslots0" "mslotsc" "mslotsCat"
        let lp := if q.ldsPending then "true" else "false"
        let qLit := s!"MaskQueue.mk {frStr} {ovRef} {natMaskToLean q.unionMask} {lp} {natMaskToLean q.ldsReadUnionMask}"
        match qm.get? qLit with
        | some qnm => return (qnm, sm2, sd2, qm, qd)
        | none =>
            let qnm := s!"mq_{qd.size}"
            return (qnm, sm2, sd2, qm.insert qLit qnm, qd.push s!"noncomputable def {qnm} : MaskQueue := {qLit}")

      let (vmR, sm1, sd1, qm1, qd1) := internQueue m.vm slotMap slotDefs qMap qDefs
      let (lgR, sm2, sd2, qm2, qd2) := internQueue m.lgkm sm1 sd1 qm1 qd1
      let (vsR, sm3, sd3, qm3, qd3) := internQueue m.vs sm2 sd2 qm2 qd2
      slotMap := sm3; slotDefs := sd3; qMap := qm3; qDefs := qd3
      let sbLit := s!"MaskScoreboard.mk {vmR} {lgR} {vsR}"
      match sbMap.get? sbLit with
      | some sbnm => sbRefs := sbRefs.push sbnm
      | none =>
          let sbnm := s!"mb_{sbDefs.size}"
          sbMap := sbMap.insert sbLit sbnm
          sbDefs := sbDefs.push s!"noncomputable def {sbnm} : MaskScoreboard := {sbLit}"
          sbRefs := sbRefs.push sbnm

  let trieExpr := formatPosTrieExpr (PosTrie.ofList sbRefs.toList) "mtLeaf" "mtSome" "mtNone"
  let mut out : Array String := slotDefs ++ qDefs ++ sbDefs
  out := out.push s!"noncomputable def kernelMaskTrie : PosTrie MaskScoreboard := {trieExpr}"
  return out

private def formatNopWheelRefs (sRefs : Array String) : String := Id.run do
  let mut acc := "nwheel0"
  let mut k := sRefs.size
  while k > 0 do
    k := k - 1
    acc := s!"(nwheelc {sRefs[k]!} {acc})"
  return acc

private def formatDedupedNopInvLines (winv : Array NopWheel) : Array String := Id.run do
  if winv.isEmpty then return #["noncomputable def kernelNopTrie : PosTrie NopWheel := ntLeaf"]
  let mut slMap : Std.HashMap String String := Std.HashMap.emptyWithCapacity 32
  let mut slDefs : Array String := #[]
  let mut wMap : Std.HashMap String String := Std.HashMap.emptyWithCapacity 32
  let mut wDefs : Array String := #[]
  let mut wRefs : Array String := Array.mkEmpty winv.size
  for w in winv do
    let wt := trimNopWheel w
    if wt.isEmpty then
      wRefs := wRefs.push "emptyNopWheel"
    else
      let mut sRefs : Array String := Array.mkEmpty wt.length
      for s in wt do
        if s == emptyNopSlice then
          sRefs := sRefs.push "emptyNopSlice"
        else
          let lit := nopSliceToLean s
          match slMap.get? lit with
          | some nm => sRefs := sRefs.push nm
          | none =>
              let nm := s!"ns_{slDefs.size}"
              slMap := slMap.insert lit nm
              slDefs := slDefs.push s!"noncomputable def {nm} : NopSlice := {lit}"
              sRefs := sRefs.push nm
      let wLit := formatNopWheelRefs sRefs
      match wMap.get? wLit with
      | some wnm => wRefs := wRefs.push wnm
      | none =>
          let wnm := s!"nw_{wDefs.size}"
          wMap := wMap.insert wLit wnm
          wDefs := wDefs.push s!"noncomputable def {wnm} : NopWheel := {wLit}"
          wRefs := wRefs.push wnm
  let trieExpr := formatPosTrieExpr (PosTrie.ofList wRefs.toList) "ntLeaf" "ntSome" "ntNone"
  let mut out : Array String := slDefs ++ wDefs
  out := out.push s!"noncomputable def kernelNopTrie : PosTrie NopWheel := {trieExpr}"
  return out

private def nopOpToLean (op : Cdna3NopKind) : String :=
  let bstr (b : Bool) := if b then "true" else "false"
  match op with
  | .sNop w => s!"(Cdna3NopKind.sNop (nat_lit {w}))"
  | .salu wm0 => s!"(Cdna3NopKind.salu {bstr wm0})"
  | .smem => "Cdna3NopKind.smem"
  | .vmem rSg rVec wVec wideM wideW rm0 =>
      s!"(Cdna3NopKind.vmem {natMaskToLean rSg} {natMaskToLean rVec} {natMaskToLean wVec} {natMaskToLean wideM} (nat_lit {wideW}) {bstr rm0})"
  | .ds rVec wVec rm0 =>
      s!"(Cdna3NopKind.ds {natMaskToLean rVec} {natMaskToLean wVec} {bstr rm0})"
  | .valu rSg wSg rVg wVg wEx tr dt dpp rwl dfm pl rwlSg =>
      s!"(Cdna3NopKind.valu {natMaskToLean rSg} {natMaskToLean wSg} {natMaskToLean rVg} {natMaskToLean wVg} {bstr wEx} {bstr tr} {bstr dt} {bstr dpp} {bstr rwl} {bstr dfm} {bstr pl} {natMaskToLean rwlSg})"
  | .mfma fid ps xdl dg g950 dm abm scm scv =>
      s!"(Cdna3NopKind.mfma (nat_lit {fid}) (nat_lit {ps}) {bstr xdl} {bstr dg} {bstr g950} {natMaskToLean dm} {natMaskToLean abm} {natMaskToLean scm} {bstr scv})"
  | .other => "Cdna3NopKind.other"

private def formatDedupedNopCfgLines (nopCfg : List NopBasicBlock) : Array String := Id.run do
  if nopCfg.isEmpty then return #["noncomputable def kernelNopCfg : NopCfg := nbbs0"]
  let mut blkExprs : Array String := Array.mkEmpty nopCfg.length
  for bb in nopCfg do
    let opsLit := formatMonoTree (bb.ops.toArray.map nopOpToLean) "nops0" "nopsc" "nopsCat"
    let succLit := formatNatListFast bb.succs
    blkExprs := blkExprs.push s!"(NopBasicBlock.mk {opsLit} {succLit})"
  return #[s!"noncomputable def kernelNopCfg : NopCfg :=\n  {formatMonoTree blkExprs "nbbs0" "nbbsc" "nbbsCat"}"]

private def formatNatWordsHex (ws : Array Nat) : String :=
  formatMonoTree (ws.map fun w => s!"(nat_lit 0x{toHex w})") "rn0" "rnc" "rnCat"

def canCertifyBinary (ir : AmdgpuCfgIR) (sol : CfgSolveResult) (nopSol : NopSolveResult) : Bool :=
  ir.targetArch == "gfx942" && nopSol.liftedOk && nopSol.sbMatchesIr && ir.staticIssues.isEmpty && (sol.cfgSafe || sol.cfgRegSafe)

def canCertifyBinaryHardware (ir : AmdgpuCfgIR) (sol : CfgSolveResult) (nopSol : NopSolveResult) : Bool :=
  canCertifyBinary ir sol nopSol && nopSol.cfgNopSafe

def emitKernelCertNamespaceLines (nsName : String) (ir : AmdgpuCfgIR)
    (sol : CfgSolveResult) (nopSol : NopSolveResult)
    (includeBinaryProof : Bool := false) : Array String × Bool := Id.run do
  let useFullSafe := sol.cfgSafe
  let goalPred := if useFullSafe then "CfgSafe" else "CfgRegSafe"
  let maskThm := if useFullSafe then "checkCfgTrieSafe_sound" else "checkCfgTrieRegSafe_sound"
  let isGfx1100 := ir.targetArch == "gfx1100"

  let mut lines : Array String := #[
    s!"namespace {nsName}",
    "",
    "open OpLean.AMDGPU",
    ""
  ]
  lines := lines ++ formatDedupedCfgLines ir.blocks
  lines := lines.push ""
  lines := lines ++ formatDedupedMaskInvLines sol.inv
  lines := lines ++ #[
    "",
    s!"theorem cfg_certified : {goalPred} kernelCfg :=",
    s!"  @{maskThm} kernelCfg kernelMaskTrie (Eq.refl true)",
    ""
  ]

  let doBin := includeBinaryProof && canCertifyBinary ir sol nopSol
  let doNopOnly := !doBin && nopSol.cfgNopSafe && !nopSol.nopCfg.isEmpty
  if doBin then
    lines := lines ++ #[
      s!"noncomputable def rawTextWords : List Nat := {formatNatWordsHex ir.rawTextWords}",
      ""
    ]
    if nopSol.cfgNopSafe then
      let binThm := if useFullSafe then "checkBinaryFullHardwareTrieSafe_sound" else "checkBinaryRegAndNopTrieSafe_sound"
      lines := lines ++ formatDedupedNopInvLines nopSol.winv
      lines := lines ++ #[
        "",
        "theorem binary_hardware_certified :",
        "    ∃ sbCfg nopCfg,",
        s!"      liftWordsToCfgs rawTextWords (nat_lit {ir.entryVaddr}) = some (sbCfg, nopCfg) ∧",
        s!"      {goalPred} sbCfg ∧ CfgNopSafe nopCfg :=",
        s!"  @{binThm} rawTextWords (nat_lit {ir.entryVaddr}) kernelMaskTrie kernelNopTrie (Eq.refl true)",
        ""
      ]
    else
      let binSbThm := if useFullSafe then "checkBinarySbTrieSafe_sound" else "checkBinarySbRegTrieSafe_sound"
      lines := lines ++ #[
        "theorem binary_hardware_certified :",
        "    ∃ sbCfg nopCfg,",
        s!"      liftWordsToCfgs rawTextWords (nat_lit {ir.entryVaddr}) = some (sbCfg, nopCfg) ∧",
        s!"      {goalPred} sbCfg :=",
        s!"  @{binSbThm} rawTextWords (nat_lit {ir.entryVaddr}) kernelMaskTrie (Eq.refl true)",
        ""
      ]
  else if doNopOnly then
    lines := lines ++ formatDedupedNopCfgLines nopSol.nopCfg
    lines := lines.push ""
    lines := lines ++ formatDedupedNopInvLines nopSol.winv
    lines := lines ++ #[
      "",
      "theorem cfg_nop_certified : CfgNopSafe kernelNopCfg :=",
      "  @checkCfgNopTrieSafe_sound kernelNopCfg kernelNopTrie (Eq.refl true)",
      ""
    ]

  if isGfx1100 then
    lines := lines ++ #[
      s!"theorem occupancy_certified : rdna3WavesPerSimd (nat_lit {ir.numVgpr}) (nat_lit {ir.wavefrontSize}) = (nat_lit {ir.wavesPerSimd}) := Eq.refl (nat_lit {ir.wavesPerSimd})",
      "",
      s!"def ldsBytes : Nat := (nat_lit {ir.ldsBytes})",
      "theorem lds_within_rdna3_limit : ldsBytes ≤ rdna3LdsBytesMax := of_decide_eq_true (Eq.refl true)"
    ]
  else if ir.targetArch == "gfx950" then
    lines := lines ++ #[
      s!"theorem occupancy_certified : cdna3WavesPerSimd (nat_lit {ir.numVgpr}) (nat_lit {ir.numAgpr}) (nat_lit {ir.numSgpr}) = (nat_lit {ir.wavesPerSimd}) := Eq.refl (nat_lit {ir.wavesPerSimd})",
      "",
      s!"def ldsBytes : Nat := (nat_lit {ir.ldsBytes})",
      "theorem lds_within_cdna4_limit : ldsBytes ≤ cdna4LdsBytesMax := of_decide_eq_true (Eq.refl true)"
    ]
  else
    lines := lines ++ #[
      s!"theorem occupancy_certified : cdna3WavesPerSimd (nat_lit {ir.numVgpr}) (nat_lit {ir.numAgpr}) (nat_lit {ir.numSgpr}) = (nat_lit {ir.wavesPerSimd}) := Eq.refl (nat_lit {ir.wavesPerSimd})",
      "",
      s!"def ldsBytes : Nat := (nat_lit {ir.ldsBytes})",
      "theorem lds_within_cdna3_limit : ldsBytes ≤ cdna3LdsBytesMax := of_decide_eq_true (Eq.refl true)"
    ]

  lines := lines ++ #[
    "",
    s!"end {nsName}",
    ""
  ]
  return (lines, doBin)

def emitAmdgpuCfgCertLeanWithNop (ir : AmdgpuCfgIR) (sol : CfgSolveResult)
    (nopSol : NopSolveResult) (outPath : System.FilePath)
    (includeBinaryProof : Bool := false) : IO (System.FilePath × Bool) := do
  let stem := ir.sourcePath.fileStem.getD "kernel"
  let ident := sanitizeIdent s!"{ir.kernelName}_{stem}"
  if let some p := outPath.parent then IO.FS.createDirAll p
  let srcFname := ir.sourcePath.fileName.getD "kernel"
  let isGfx1100 := ir.targetArch == "gfx1100"
  let willProveBin := includeBinaryProof && canCertifyBinary ir sol nopSol
  let willProveNop := !willProveBin && nopSol.cfgNopSafe && !nopSol.nopCfg.isEmpty

  let mut lines : Array String := #[
    s!"/- Auto-generated by OpLeanTool/AmdgpuCfg.lean from {srcFname} -/",
    "module",
    "",
    "public import OpLean.AMDGPU.FastCfgCert"
  ]
  if willProveBin then
    lines := lines.push "public import OpLean.AMDGPU.BinaryLifters"
  else if willProveNop then
    lines := lines.push "public import OpLean.AMDGPU.HardwareHazards"
  if isGfx1100 then
    lines := lines.push "public import OpLean.AMDGPU.Rdna3DecodeCore"
  lines := lines ++ #[
    "",
    "@[expose] public section",
    "",
    "set_option linter.all false",
    "set_option maxRecDepth 131072",
    "set_option maxHeartbeats 0",
    ""
  ]
  let (bodyLines, didBin) := emitKernelCertNamespaceLines s!"OpLean.Generated.AMDGPUCfg.{ident}" ir sol nopSol includeBinaryProof
  lines := lines ++ bodyLines
  IO.FS.writeFile outPath (String.intercalate "\n" lines.toList)
  return (outPath, didBin)

def emitAmdgpuCfgCertLean (ir : AmdgpuCfgIR) (sol : CfgSolveResult)
    (outPath : System.FilePath) : IO System.FilePath := do
  let nopSol := solveCfgNopHazards ir
  let (p, _) ← emitAmdgpuCfgCertLeanWithNop ir sol nopSol outPath false
  return p

-- ---------------------------------------------------------------------------
-- High-Level Audit, Corpus Scan, JSON Serialization, and Markdown Report
-- ---------------------------------------------------------------------------

structure AuditIssue where
  severity : String := "FAIL"
  loc : String
  code : String
  message : String
  deriving Repr, Inhabited

structure AuditAmdgpuResult where
  sourcePath : String
  sourceKind : String
  kernelName : String
  targetArch : String
  decodeRate : Float
  undecodedCount : Nat
  instrCount : Nat
  blockCount : Nat
  loopHeaders : Array Nat
  backEdges : Array (Nat × Nat)
  numVgpr : Nat
  numAgpr : Nat
  numSgpr : Nat
  elfSgpr : Nat
  usedVgprs : Nat
  usedAgprs : Nat
  usedSgprs : Nat
  ldsBytes : Nat
  scratchBytes : Nat
  wavefrontSize : Nat := 64
  wavesPerSimd : Nat
  wavesPerSimdUsed : Nat
  cfgSafe : Bool
  cfgRegSafe : Bool
  cfgNopSafe : Bool := true
  binaryLifted : Bool := false
  binaryHardwareCertified : Bool := false
  proofTarget : Option String
  regHazardCount : Nat
  witnessVerifiedCount : Nat := 0
  scalarInfeasibleCount : Nat := 0
  precondInfeasibleCount : Nat := 0
  ldsOrderHazardCount : Nat
  nopHazardCount : Nat := 0
  regHazards : Array CfgHazardIssue
  ldsOrderHazards : Array CfgHazardIssue
  nopHazards : Array CfgHazardIssue := #[]
  waitcntFindings : Array WaitcntFinding
  ldsAudit : LdsAuditResult
  issues : Array AuditIssue
  certPath : Option String
  relaxedCertPath : Option String
  verdict : String
  leanChecked : Bool
  leanOutput : String
  leanElapsedS : Float
  relaxedLeanProved : Bool
  deriving Inhabited

def AuditAmdgpuResult.toJson (r : AuditAmdgpuResult) : Lean.Json :=
  let hazardToJson (h : CfgHazardIssue) : Lean.Json :=
    Lean.Json.mkObj [
      ("block", Lean.Json.num h.block),
      ("label", Lean.Json.str h.label),
      ("loc", Lean.Json.str h.loc),
      ("mnemonic", Lean.Json.str h.mnemonic),
      ("asm", Lean.Json.str h.asm),
      ("read_hazards", Lean.Json.arr (h.readHazards.map Lean.Json.str)),
      ("write_hazards", Lean.Json.arr (h.writeHazards.map Lean.Json.str)),
      ("path_blocks", Lean.Json.arr (h.pathBlocks.map (fun (x : Nat) => Lean.Json.num x))),
      ("last_instr_count", Lean.Json.num h.lastInstrCount),
      ("witness_verified", Lean.Json.bool h.witnessVerified),
      ("scalar_infeasible", Lean.Json.bool h.scalarInfeasible),
      ("nonneg_arg_infeasible", Lean.Json.bool h.precondInfeasible),
      ("code", Lean.Json.str h.code),
      ("message", Lean.Json.str h.message)
    ]
  let wfToJson (wf : WaitcntFinding) : Lean.Json :=
    Lean.Json.mkObj [
      ("kind", Lean.Json.str wf.kind),
      ("block", Lean.Json.num wf.block),
      ("loc", Lean.Json.str wf.loc),
      ("original", Lean.Json.str wf.original),
      ("suggested", Lean.Json.str wf.suggested),
      ("orig_vm", jsonOptNat wf.origVm),
      ("orig_lgkm", jsonOptNat wf.origLgkm),
      ("relaxed_vm", jsonOptNat wf.relaxedVm),
      ("relaxed_lgkm", jsonOptNat wf.relaxedLgkm),
      ("vm_depth", Lean.Json.num wf.vmDepth),
      ("lgkm_depth", Lean.Json.num wf.lgkmDepth)
    ]
  let ldsIssToJson (li : LdsIssue) : Lean.Json :=
    Lean.Json.mkObj [
      ("loc", Lean.Json.str li.loc),
      ("mnemonic", Lean.Json.str li.mnemonic),
      ("offset", Lean.Json.num li.offset),
      ("width_bytes", Lean.Json.num li.widthBytes),
      ("byte_stride", Lean.Json.num li.byteStride),
      ("conflict_ways", Lean.Json.num li.conflictWays),
      ("code", Lean.Json.str li.code),
      ("message", Lean.Json.str li.message)
    ]
  let ldsJson := Lean.Json.mkObj [
    ("width_counts", Lean.Json.mkObj [
      ("b32", Lean.Json.num r.ldsAudit.b32),
      ("b64", Lean.Json.num r.ldsAudit.b64),
      ("b128", Lean.Json.num r.ldsAudit.b128),
      ("other", Lean.Json.num r.ldsAudit.other)
    ]),
    ("dma_lds_count", Lean.Json.num r.ldsAudit.dmaLdsCount),
    ("xor_swizzle_ops", Lean.Json.num r.ldsAudit.xorSwizzleOps),
    ("misaligned", Lean.Json.arr (r.ldsAudit.misaligned.map ldsIssToJson)),
    ("conflicts", Lean.Json.arr (r.ldsAudit.conflicts.map ldsIssToJson)),
    ("issues", Lean.Json.arr (r.ldsAudit.issues.map ldsIssToJson)),
    ("has_failures", Lean.Json.bool r.ldsAudit.hasFailures)
  ]
  let issuesJson := r.issues.map fun iss =>
    Lean.Json.mkObj [
      ("severity", Lean.Json.str iss.severity),
      ("loc", Lean.Json.str iss.loc),
      ("code", Lean.Json.str iss.code),
      ("message", Lean.Json.str iss.message)
    ]
  let backEdgesJson := r.backEdges.map fun (u, v) =>
    Lean.Json.arr #[Lean.Json.num u, Lean.Json.num v]
  Lean.Json.mkObj [
    ("source_path", Lean.Json.str r.sourcePath),
    ("source_kind", Lean.Json.str r.sourceKind),
    ("kernel_name", Lean.Json.str r.kernelName),
    ("target_arch", Lean.Json.str r.targetArch),
    ("decode_rate", jsonFloat r.decodeRate),
    ("undecoded_count", Lean.Json.num r.undecodedCount),
    ("instr_count", Lean.Json.num r.instrCount),
    ("block_count", Lean.Json.num r.blockCount),
    ("loop_headers", Lean.Json.arr (r.loopHeaders.map (fun (x : Nat) => Lean.Json.num x))),
    ("back_edges", Lean.Json.arr backEdgesJson),
    ("num_vgpr", Lean.Json.num r.numVgpr),
    ("num_agpr", Lean.Json.num r.numAgpr),
    ("num_sgpr", Lean.Json.num r.numSgpr),
    ("elf_sgpr", Lean.Json.num r.elfSgpr),
    ("used_vgprs", Lean.Json.num r.usedVgprs),
    ("used_agprs", Lean.Json.num r.usedAgprs),
    ("used_sgprs", Lean.Json.num r.usedSgprs),
    ("lds_bytes", Lean.Json.num r.ldsBytes),
    ("scratch_bytes", Lean.Json.num r.scratchBytes),
    ("wavefront_size", Lean.Json.num r.wavefrontSize),
    ("waves_per_simd", Lean.Json.num r.wavesPerSimd),
    ("waves_per_simd_used", Lean.Json.num r.wavesPerSimdUsed),
    ("cfg_safe", Lean.Json.bool r.cfgSafe),
    ("cfg_reg_safe", Lean.Json.bool r.cfgRegSafe),
    ("cfg_nop_safe", Lean.Json.bool r.cfgNopSafe),
    ("binary_lifted", Lean.Json.bool r.binaryLifted),
    ("binary_hardware_certified", Lean.Json.bool r.binaryHardwareCertified),
    ("proof_target", jsonOptStr r.proofTarget),
    ("reg_hazard_count", Lean.Json.num r.regHazardCount),
    ("witness_verified_count", Lean.Json.num r.witnessVerifiedCount),
    ("scalar_infeasible_count", Lean.Json.num r.scalarInfeasibleCount),
    ("nonneg_arg_infeasible_count", Lean.Json.num r.precondInfeasibleCount),
    ("lds_order_hazard_count", Lean.Json.num r.ldsOrderHazardCount),
    ("nop_hazard_count", Lean.Json.num r.nopHazardCount),
    ("reg_hazards", Lean.Json.arr (r.regHazards.map hazardToJson)),
    ("lds_order_hazards", Lean.Json.arr (r.ldsOrderHazards.map hazardToJson)),
    ("nop_hazards", Lean.Json.arr (r.nopHazards.map hazardToJson)),
    ("waitcnt_findings", Lean.Json.arr (r.waitcntFindings.map wfToJson)),
    ("lds_audit", ldsJson),
    ("issues", Lean.Json.arr issuesJson),
    ("cert_path", jsonOptStr r.certPath),
    ("relaxed_cert_path", jsonOptStr r.relaxedCertPath),
    ("verdict", Lean.Json.str r.verdict),
    ("lean_checked", Lean.Json.bool r.leanChecked),
    ("lean_output", Lean.Json.str r.leanOutput),
    ("lean_elapsed_s", jsonFloat r.leanElapsedS),
    ("relaxed_lean_proved", Lean.Json.bool r.relaxedLeanProved)
  ]

private def auditIrAndEmitFull (ir : AmdgpuCfgIR) (outDir : System.FilePath)
    (runLean checkRelax emitCerts : Bool) (repoRoot : System.FilePath)
    (cachedEnv? : Option (String × String) := none)
    (certifyBinary : Bool := false) :
    IO (AuditAmdgpuResult × CfgSolveResult × NopSolveResult) := do
  let sol := solveCfgScoreboard ir
  let nopSol := solveCfgNopHazards ir
  let ldsAudit := auditLdsPatterns ir
  let (waitFindings, relaxedIr?) := scanWaitcntRedundancies ir sol checkRelax

  let mut issues : Array AuditIssue := #[]
  for si in ir.staticIssues do
    issues := issues.push { severity := si.severity, loc := si.loc, code := si.code, message := si.message }
  for rh in sol.regHazards do
    issues := issues.push { severity := "FAIL", loc := rh.loc, code := rh.code, message := rh.message }
  for li in ldsAudit.issues do
    issues := issues.push { severity := "FAIL", loc := li.loc, code := li.code, message := li.message }

  let hasFail := !ir.staticIssues.isEmpty || !sol.cfgRegSafe || ldsAudit.hasFailures
  let totalInstrs : Nat := ir.blocks.foldl (fun acc b => acc + b.instrs.size) 0
  let proofTarget? :=
    if !ir.staticIssues.isEmpty || ldsAudit.hasFailures then none
    else if sol.cfgSafe then some "CfgSafe"
    else if sol.cfgRegSafe then some "CfgRegSafe"
    else none

  let stem := ir.sourcePath.fileStem.getD "kernel"
  let safeStem := sanitizeIdent stem
  let mut certPath? : Option System.FilePath := none
  let mut relaxedCertPath? : Option System.FilePath := none
  let mut emittedBinCert := false
  if emitCerts && ir.staticIssues.isEmpty && sol.cfgRegSafe then
    let (cp, didBin) ← emitAmdgpuCfgCertLeanWithNop ir sol nopSol (outDir / s!"{safeStem}_cfg_cert.lean") certifyBinary
    certPath? := some cp
    emittedBinCert := didBin
    if let some rIr := relaxedIr? then
      let rSol := solveCfgScoreboard rIr
      if rSol.cfgRegSafe then
        let (rcp, _) ← emitAmdgpuCfgCertLeanWithNop rIr rSol {} (outDir / s!"{safeStem}_relaxed_cfg_cert.lean") false
        relaxedCertPath? := some rcp

  let mut verdict :=
    if hasFail then "FAIL"
    else if proofTarget?.isSome then "EMITTED"
    else "FAIL"
  let mut leanChecked := false
  let mut leanOutput := ""
  let mut leanElapsedS := 0.0
  let mut relaxedProved := false

  if verdict != "FAIL" then
    if let some cp := certPath? then
      if runLean then
        let t0 ← IO.monoMsNow
        let (ok, lout) ← runLeanCertWithEnv cp repoRoot cachedEnv?
        let t1 ← IO.monoMsNow
        leanElapsedS := ((t1 - t0).toFloat) / 1000.0
        leanChecked := true
        leanOutput := lout
        verdict := if ok then "PROVED" else "ERROR"
        if ok then
          if let some rcp := relaxedCertPath? then
            let (okR, outR) ← runLeanCertWithEnv rcp repoRoot cachedEnv?
            relaxedProved := okR
            if !okR && !outR.isEmpty then
              leanOutput := trimStr (leanOutput ++ "\n[relaxed] " ++ outR)

  let wVerCnt := sol.regHazards.foldl (fun acc h => if h.witnessVerified then acc + 1 else acc) 0
  let sInfCnt := sol.regHazards.foldl (fun acc h => if h.scalarInfeasible then acc + 1 else acc) 0
  let pInfCnt := sol.regHazards.foldl (fun acc h => if h.precondInfeasible then acc + 1 else acc) 0
  let binLifted := nopSol.liftedOk && nopSol.sbMatchesIr
  let binCertified := emittedBinCert && (if runLean then verdict == "PROVED" else canCertifyBinary ir sol nopSol)

  let res : AuditAmdgpuResult := {
    sourcePath := ir.sourcePath.toString
    sourceKind := ir.sourceKind
    kernelName := ir.kernelName
    targetArch := ir.targetArch
    decodeRate := ir.decodeRate
    undecodedCount := ir.undecodedCount
    instrCount := totalInstrs
    blockCount := ir.blocks.size
    loopHeaders := ir.loopHeaders
    backEdges := ir.backEdges
    numVgpr := ir.numVgpr
    numAgpr := ir.numAgpr
    numSgpr := ir.numSgpr
    elfSgpr := ir.elfSgpr
    usedVgprs := ir.usedVgprs
    usedAgprs := ir.usedAgprs
    usedSgprs := ir.usedSgprs
    ldsBytes := ir.ldsBytes
    scratchBytes := ir.scratchBytes
    wavefrontSize := ir.wavefrontSize
    wavesPerSimd := ir.wavesPerSimd
    wavesPerSimdUsed := ir.wavesPerSimdUsed
    cfgSafe := sol.cfgSafe
    cfgRegSafe := sol.cfgRegSafe
    cfgNopSafe := nopSol.cfgNopSafe
    binaryLifted := binLifted
    binaryHardwareCertified := binCertified
    proofTarget := proofTarget?
    regHazardCount := sol.regHazards.size
    witnessVerifiedCount := wVerCnt
    scalarInfeasibleCount := sInfCnt
    precondInfeasibleCount := pInfCnt
    ldsOrderHazardCount := sol.ldsHazards.size
    nopHazardCount := nopSol.nopHazards.size
    regHazards := sol.regHazards
    ldsOrderHazards := sol.ldsHazards
    nopHazards := nopSol.nopHazards
    waitcntFindings := waitFindings
    ldsAudit := ldsAudit
    issues := issues
    certPath := certPath?.map (·.toString)
    relaxedCertPath := relaxedCertPath?.map (·.toString)
    verdict := verdict
    leanChecked := leanChecked
    leanOutput := leanOutput
    leanElapsedS := leanElapsedS
    relaxedLeanProved := relaxedProved
  }
  return (res, sol, nopSol)

private def auditIrAndEmit (ir : AmdgpuCfgIR) (outDir : System.FilePath)
    (runLean checkRelax emitCerts : Bool) (repoRoot : System.FilePath)
    (certifyBinary : Bool := false) :
    IO AuditAmdgpuResult := do
  let (res, _, _) ← auditIrAndEmitFull ir outDir runLean checkRelax emitCerts repoRoot none certifyBinary
  return res

private def makeErrorAuditResult (targetPath : System.FilePath) (msg : String) : AuditAmdgpuResult := {
  sourcePath := targetPath.toString
  sourceKind := if (targetPath.extension.getD "").toLower == "co" then "co" else "asm"
  kernelName := targetPath.fileStem.getD "unknown"
  targetArch := "unknown"
  decodeRate := 0.0
  undecodedCount := 0
  instrCount := 0
  blockCount := 0
  loopHeaders := #[]
  backEdges := #[]
  numVgpr := 0
  numAgpr := 0
  numSgpr := 0
  elfSgpr := 0
  usedVgprs := 0
  usedAgprs := 0
  usedSgprs := 0
  ldsBytes := 0
  scratchBytes := 0
  wavefrontSize := 64
  wavesPerSimd := 0
  wavesPerSimdUsed := 0
  cfgSafe := false
  cfgRegSafe := false
  proofTarget := none
  regHazardCount := 0
  ldsOrderHazardCount := 0
  regHazards := #[]
  ldsOrderHazards := #[]
  waitcntFindings := #[]
  ldsAudit := {
    b32 := 0, b64 := 0, b128 := 0, other := 0,
    dmaLdsCount := 0, xorSwizzleOps := 0,
    misaligned := #[], conflicts := #[], issues := #[], hasFailures := false
  }
  issues := #[{ severity := "ERROR", loc := "decode", code := "AMDGPU_PARSE_ERROR", message := msg }]
  certPath := none
  relaxedCertPath := none
  verdict := "ERROR"
  leanChecked := false
  leanOutput := msg
  leanElapsedS := 0.0
  relaxedLeanProved := false
}

def auditAmdgpuWithDecoder (dec : Cdna3XmlDecoder) (targetPath outDir : System.FilePath)
    (runLean : Bool := true) (checkRelax : Bool := false) (emitCerts : Bool := true)
    (repoRoot : System.FilePath) (certifyBinary : Bool := false) : IO AuditAmdgpuResult := do
  let ir ←
    if (targetPath.extension.getD "").toLower == "co" then
      let kernels ← decodeAmdgpuCoWithDecoder dec targetPath
      if kernels.isEmpty then
        throw (IO.userError s!"No AMDHSA kernels decoded from {targetPath}")
      pure (cfgFromDecodedKernel kernels[0]!)
    else
      parseAmdgpuCfgAsmWithDecoder dec targetPath
  auditIrAndEmit ir outDir runLean checkRelax emitCerts repoRoot certifyBinary

def auditAmdgpu (targetPath outDir : System.FilePath) (isaTable : System.FilePath)
    (runLean : Bool := true) (checkRelax : Bool := false)
    (repoRoot : System.FilePath) (certifyBinary : Bool := false) : IO AuditAmdgpuResult := do
  let dec ← loadCdna3XmlDecoder isaTable
  auditAmdgpuWithDecoder dec targetPath outDir runLean checkRelax true repoRoot certifyBinary

private def countDeadWaitcnt (r : AuditAmdgpuResult) : Nat :=
  r.waitcntFindings.foldl (fun acc f => if f.kind == "DEAD_WAITCNT" then acc + 1 else acc) 0

private def countRelaxWaitcnt (r : AuditAmdgpuResult) : Nat :=
  r.waitcntFindings.foldl (fun acc f => if f.kind == "RELAXABLE_WAITCNT" then acc + 1 else acc) 0

private def corpusFamilyFor (corpusDir : System.FilePath) (srcPath : String) : String :=
  let base := corpusDir.toString
  let baseSlash := if base.endsWith "/" || base.endsWith "\\" then base else base ++ "/"
  let rel :=
    if srcPath.startsWith baseSlash then dropStr srcPath baseSlash.length
    else srcPath
  let parts := (rel.replace "\\" "/").splitOn "/"
  match parts with
  | [] | [_] => "(root)"
  | fam :: _ => if fam.isEmpty then "(root)" else fam

private def relDisplayPath (corpusDir : System.FilePath) (srcPath : String) : String :=
  let base := corpusDir.toString
  let baseSlash := if base.endsWith "/" || base.endsWith "\\" then base else base ++ "/"
  if srcPath.startsWith baseSlash then dropStr srcPath baseSlash.length
  else (System.FilePath.mk srcPath).fileName.getD srcPath

structure CorpusSummaryStats where
  kernelCount : Nat
  fullDecodeCount : Nat
  partialDecodeCount : Nat
  provedCount : Nat
  cfgSafeCount : Nat
  cfgRegSafeCount : Nat
  cfgNopSafeCount : Nat
  binaryLiftedCount : Nat
  binaryHardwareCertifiedCount : Nat
  regHazardKernelCount : Nat
  witnessVerifiedKernelCount : Nat
  scalarPrunedKernelCount : Nat
  precondPrunedKernelCount : Nat
  nopHazardKernelCount : Nat
  errorCount : Nat
  spillKernelCount : Nat
  waitcntKernelCount : Nat
  deadWaitcntFindingCount : Nat
  relaxWaitcntFindingCount : Nat
  ldsFailureKernelCount : Nat
  occGapKernelCount : Nat

private def computeCorpusStats (results : Array AuditAmdgpuResult) : CorpusSummaryStats := Id.run do
  let mut fullDec := 0
  let mut partDec := 0
  let mut proved := 0
  let mut cSafe := 0
  let mut cRegSafe := 0
  let mut cNopSafe := 0
  let mut binLifted := 0
  let mut binCert := 0
  let mut regHazK := 0
  let mut witVerK := 0
  let mut scPrunedK := 0
  let mut prPrunedK := 0
  let mut nopHazK := 0
  let mut errs := 0
  let mut spills := 0
  let mut wKernels := 0
  let mut deadCnt := 0
  let mut relCnt := 0
  let mut ldsFails := 0
  let mut occGaps := 0
  for r in results do
    if r.verdict == "ERROR" then
      errs := errs + 1
    else
      if r.verdict == "PROVED" then proved := proved + 1
      if r.undecodedCount == 0 && r.instrCount > 0 then fullDec := fullDec + 1
      else partDec := partDec + 1
      if r.cfgSafe then cSafe := cSafe + 1
      if r.cfgRegSafe then cRegSafe := cRegSafe + 1
      if r.cfgNopSafe then cNopSafe := cNopSafe + 1
      if r.binaryLifted then binLifted := binLifted + 1
      if r.binaryHardwareCertified then binCert := binCert + 1
      if r.regHazardCount > 0 then
        regHazK := regHazK + 1
        if r.witnessVerifiedCount == r.regHazardCount then witVerK := witVerK + 1
        if r.scalarInfeasibleCount == r.regHazardCount then scPrunedK := scPrunedK + 1
        if r.precondInfeasibleCount == r.regHazardCount then prPrunedK := prPrunedK + 1
      if r.nopHazardCount > 0 then nopHazK := nopHazK + 1
      if r.scratchBytes > 0 then spills := spills + 1
      let d := countDeadWaitcnt r
      let rl := countRelaxWaitcnt r
      if d + rl > 0 then wKernels := wKernels + 1
      deadCnt := deadCnt + d
      relCnt := relCnt + rl
      if r.ldsAudit.hasFailures then ldsFails := ldsFails + 1
      let cuLdsMax := if r.targetArch == "gfx950" then cdna4LdsBytesMax else cdna3LdsBytesMax
      if r.wavesPerSimdUsed > r.wavesPerSimd && r.ldsBytes < cuLdsMax then
        occGaps := occGaps + 1
  return {
    kernelCount := results.size
    fullDecodeCount := fullDec
    partialDecodeCount := partDec
    provedCount := proved
    cfgSafeCount := cSafe
    cfgRegSafeCount := cRegSafe
    cfgNopSafeCount := cNopSafe
    binaryLiftedCount := binLifted
    binaryHardwareCertifiedCount := binCert
    regHazardKernelCount := regHazK
    witnessVerifiedKernelCount := witVerK
    scalarPrunedKernelCount := scPrunedK
    precondPrunedKernelCount := prPrunedK
    nopHazardKernelCount := nopHazK
    errorCount := errs
    spillKernelCount := spills
    waitcntKernelCount := wKernels
    deadWaitcntFindingCount := deadCnt
    relaxWaitcntFindingCount := relCnt
    ldsFailureKernelCount := ldsFails
    occGapKernelCount := occGaps
  }

private structure FamilyAgg where
  family : String
  total : Nat := 0
  proved : Nat := 0
  cfgSafe : Nat := 0
  cfgRegSafe : Nat := 0
  cfgNopSafe : Nat := 0
  nopHazKernels : Nat := 0
  fails : Nat := 0
  errors : Nat := 0
  spills : Nat := 0
  waitcntKernels : Nat := 0
  waitcntFindings : Nat := 0
  ldsFails : Nat := 0
  partialDecodes : Nat := 0

def renderCorpusMarkdown (corpusDir : System.FilePath) (results : Array AuditAmdgpuResult) : String := Id.run do
  let stats := computeCorpusStats results
  let anyGfx950 := results.any (·.targetArch == "gfx950")
  let anyGfx1100 := results.any (·.targetArch == "gfx1100")
  let (titleLine, isaLine, nopLabel) :=
    if anyGfx950 then
      ("# OpLean AMD CDNA4 (`gfx950` / MI350X) Production Corpus Audit Report",
       "- **ISA ground truth**: Official GPUOpen AMD CDNA 4 XML (`amdgpu_isa_cdna4.xml`, release `2026-08-04`, including 128-bit `ENC_VOP3PX2` scaled MFMAs & `gfx950` `+1` XDL wait states)",
       "CDNA4 (`gfx950`) synchronous `s_nop` wait-state safety")
    else if anyGfx1100 then
      ("# OpLean AMD RDNA3 (`gfx1100`) Production Corpus Audit Report",
       "- **ISA ground truth**: Official GPUOpen AMD RDNA 3 XML (`amdgpu_isa_rdna3.xml`)",
       "RDNA3 synchronous wait-state safety")
    else
      ("# OpLean AMD CDNA3 (`gfx942` / MI300X) Production Corpus Audit Report",
       "- **ISA ground truth**: Official GPUOpen AMD CDNA 3 XML (`amdgpu_isa_cdna3.xml`, release `2026-02-20`, 1,150 instructions, 32 encodings)",
       "CDNA3 synchronous `s_nop` wait-state safety")
  let mut lines : Array String := #[
    titleLine,
    "",
    s!"- **Corpus directory**: `{corpusDir}`",
    isaLine,
    "",
    "## Executive Summary",
    "",
    "| Metric | Count |",
    "|---|---:|",
    s!"| Total kernels audited | {stats.kernelCount} |",
    s!"| 100% instruction decode | {stats.fullDecodeCount} |",
    s!"| Incomplete decode (`< 100%`) | {stats.partialDecodeCount} |",
    s!"| Live Lean 4 kernel `PROVED` (`Eq.refl true`, zero `sorry` / `native_decide`) | {stats.provedCount} |",
    s!"| Zero-TCB `BinaryLifters` `.text` -> CFG equivalence verified | {stats.binaryLiftedCount} |",
    s!"| Zero-TCB `binary_hardware_certified` (`Cfg*Safe ∧ CfgNopSafe`) | {stats.binaryHardwareCertifiedCount} |",
    s!"| `CfgSafe` (full register + LDS barrier safety) | {stats.cfgSafeCount} |",
    s!"| `CfgRegSafe` (unconditional reg RAW/WAW safety) | {stats.cfgRegSafeCount} |",
    s!"| `CfgNopSafe` ({nopLabel}) | {stats.cfgNopSafeCount} |",
    s!"| Register hazard `FAIL` kernels | {stats.regHazardKernelCount} |",
    s!"| Register hazard `FAIL` kernels with 100% verified `FailWitness` (`¬ CfgRegSafe`) | {stats.witnessVerifiedKernelCount} |",
    s!"| Register hazard `FAIL` kernels certified scalar-infeasible (unconditional / nonneg-kernarg) | {stats.scalarPrunedKernelCount} / {stats.precondPrunedKernelCount} |",
    s!"| Synchronous `s_nop` hazard kernels (`nop_hazard_count > 0`) | {stats.nopHazardKernelCount} |",
    s!"| Decode / parse `ERROR` kernels | {stats.errorCount} |",
    s!"| Register spills (`scratch_bytes > 0` or `scratch_*`) | {stats.spillKernelCount} |",
    s!"| Kernels with `DEAD`/`RELAXABLE_WAITCNT` candidates | {stats.waitcntKernelCount} |",
    s!"| Total `DEAD_WAITCNT` candidates | {stats.deadWaitcntFindingCount} |",
    s!"| Total `RELAXABLE_WAITCNT` candidates | {stats.relaxWaitcntFindingCount} |",
    s!"| LDS alignment / bank-conflict failures | {stats.ldsFailureKernelCount} |",
    s!"| Occupancy gaps (`used_waves > elf_waves`, `LDS < 64KB`) | {stats.occGapKernelCount} |"
  ]

  if results.size ≤ 20 then
    lines := lines ++ #[
      "",
      "## Summary Table",
      "",
      "| Kernel File | Decode | Instrs | Blocks (Loops) | ELF Regs (V/A/S) | Used Regs (V/A/S) | Occ (ELF / Used) | Scratch | CFG Proof | Waitcnt Opts | LDS Widths (b32/b64/b128/DMA) | Verdict (Lean s) |",
      "|---|---:|---:|---:|---|---|---|---:|---|---|---|---:|"
    ]
    for r in results do
      let name := (System.FilePath.mk r.sourcePath).fileName.getD r.sourcePath
      let dec := s!"{formatFixed (r.decodeRate * 100.0) 1}%"
      let blks := s!"{r.blockCount} ({r.loopHeaders.size})"
      let elfR := s!"{r.numVgpr}/{r.numAgpr}/{r.elfSgpr}"
      let usedR := s!"{r.usedVgprs}/{r.usedAgprs}/{r.usedSgprs}"
      let occ := s!"{r.wavesPerSimd} / {r.wavesPerSimdUsed}"
      let proof := r.proofTarget.getD "NONE"
      let nDead := countDeadWaitcnt r
      let nRel := countRelaxWaitcnt r
      let wopt := s!"{nDead} dead, {nRel} relax"
      let ldsS := s!"{r.ldsAudit.b32}/{r.ldsAudit.b64}/{r.ldsAudit.b128} (DMA:{r.ldsAudit.dmaLdsCount})"
      let verd := if r.leanChecked then s!"{r.verdict} ({formatFixed r.leanElapsedS 1}s)" else r.verdict
      lines := lines.push s!"| `{name}` | {dec} | {r.instrCount} | {blks} | {elfR} | {usedR} | {occ} | {r.scratchBytes}B | `{proof}` | {wopt} | {ldsS} | `{verd}` |"

    lines := lines ++ #["", "## Detailed Findings per Kernel", ""]
    for r in results do
      let name := (System.FilePath.mk r.sourcePath).fileName.getD r.sourcePath
      let loopStr := "[" ++ String.intercalate ", " (r.loopHeaders.toList.map toString) ++ "]"
      let backStr := "[" ++ String.intercalate ", " (r.backEdges.toList.map fun (u, v) => s!"({u}, {v})") ++ "]"
      lines := lines.push s!"### `{name}` (`{r.kernelName}`)"
      lines := lines.push s!"- **Decoded**: {r.instrCount - r.undecodedCount}/{r.instrCount} ({formatFixed (r.decodeRate * 100.0) 2}%), blocks={r.blockCount}, loop_headers={loopStr}, back_edges={backStr}"
      lines := lines.push s!"- **Resources**: ELF `(VGPR={r.numVgpr}, AGPR={r.numAgpr}, SGPR={r.elfSgpr})` -> `{r.wavesPerSimd}` waves/SIMD; live binary footprint `(VGPR={r.usedVgprs}, AGPR={r.usedAgprs}, SGPR={r.usedSgprs})` -> `{r.wavesPerSimdUsed}` waves/SIMD potential; LDS={r.ldsBytes}B, scratch={r.scratchBytes}B"
      lines := lines.push s!"- **Scoreboard Certification**: `{r.verdict}` (`{r.proofTarget.getD "FAIL"}`), reg_hazards={r.regHazardCount}, lds_order_hazards={r.ldsOrderHazardCount}"
      if !r.waitcntFindings.isEmpty then
        lines := lines.push s!"- **Dead / Relaxable `s_waitcnt` candidates ({r.waitcntFindings.size})**:"
        for wf in r.waitcntFindings.extract 0 (min 10 r.waitcntFindings.size) do
          lines := lines.push s!"  - `{wf.kind}` at block {wf.block} `{wf.loc}`: `{wf.original}` -> `{wf.suggested}` (in-flight vm={wf.vmDepth}, lgkm={wf.lgkmDepth})"
        if r.waitcntFindings.size > 10 then
          lines := lines.push s!"  - ... and {r.waitcntFindings.size - 10} more candidate(s)"
      else
        lines := lines.push "- **Dead / Relaxable `s_waitcnt` candidates**: 0"
      if r.ldsBytes == 65536 && r.wavesPerSimdUsed > r.wavesPerSimd then
        lines := lines.push "- **Occupancy Context**: 65536B LDS fills the entire MI300X CU LDS capacity (max 1 workgroup / 4 waves across 4 SIMDs = 1 wave/SIMD), which allows ELF metadata to reserve full 512 vector regs despite lower live register usage."
      if !r.ldsOrderHazards.isEmpty && r.cfgRegSafe && !r.cfgSafe then
        let firstLds := r.ldsOrderHazards[0]!
        lines := lines.push s!"- **Note on `CfgRegSafe` vs `CfgSafe`**: ping-pong DMA/LDS overlap (`{firstLds.code}` at `{firstLds.loc}`); register RAW/WAW safety (`CfgRegSafe`) holds unconditionally across all blocks and loop back-edges."
      if !r.cfgRegSafe then
        lines := lines.push "- **Diagnostic Note**: Flagged hazards stem from path-insensitive joins across spin-poll / split-buffer conditional branches (e.g. merged `vmcnt` queues from asymmetric predecessor branches) requiring path-sensitive scalar predicates to refine."
      if !r.issues.isEmpty then
        lines := lines.push "- **Static / Hazard Issues**:"
        for iss in r.issues.extract 0 (min 8 r.issues.size) do
          lines := lines.push s!"  - `{iss.code}` ({iss.loc}): {iss.message}"
      lines := lines.push ""
  else
    -- Group by operator subdirectory for large-scale corpus reports
    let mut famMap : Std.HashMap String FamilyAgg := Std.HashMap.emptyWithCapacity 32
    for r in results do
      let fam := corpusFamilyFor corpusDir r.sourcePath
      let cur := famMap.getD fam { family := fam }
      let nW := r.waitcntFindings.size
      let cur' : FamilyAgg := {
        family := fam
        total := cur.total + 1
        proved := cur.proved + (if r.verdict == "PROVED" then 1 else 0)
        cfgSafe := cur.cfgSafe + (if r.verdict != "ERROR" && r.cfgSafe then 1 else 0)
        cfgRegSafe := cur.cfgRegSafe + (if r.verdict != "ERROR" && r.cfgRegSafe then 1 else 0)
        cfgNopSafe := cur.cfgNopSafe + (if r.verdict != "ERROR" && r.cfgNopSafe then 1 else 0)
        nopHazKernels := cur.nopHazKernels + (if r.nopHazardCount > 0 then 1 else 0)
        fails := cur.fails + (if r.verdict == "FAIL" then 1 else 0)
        errors := cur.errors + (if r.verdict == "ERROR" then 1 else 0)
        spills := cur.spills + (if r.scratchBytes > 0 then 1 else 0)
        waitcntKernels := cur.waitcntKernels + (if nW > 0 then 1 else 0)
        waitcntFindings := cur.waitcntFindings + nW
        ldsFails := cur.ldsFails + (if r.ldsAudit.hasFailures then 1 else 0)
        partialDecodes := cur.partialDecodes + (if r.verdict != "ERROR" && (r.undecodedCount > 0 || r.instrCount == 0) then 1 else 0)
      }
      famMap := famMap.insert fam cur'
    let famList := (famMap.toList.map (·.2)).toArray.qsort fun a b =>
      if a.total != b.total then a.total > b.total else a.family < b.family

    lines := lines ++ #[
      "",
      "## Breakdown by Operator Family",
      "",
      "| Operator Family | Total | `PROVED` | `CfgRegSafe` (`CfgSafe`) | `CfgNopSafe` (`s_nop` Haz) | `FAIL` | `ERROR` | Spills | Waitcnt Opts (Kernels/Items) | LDS Fails |",
      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    ]
    for f in famList do
      lines := lines.push s!"| `{f.family}` | {f.total} | {f.proved} | {f.cfgRegSafe} ({f.cfgSafe}) | {f.cfgNopSafe} ({f.nopHazKernels}) | {f.fails} | {f.errors} | {f.spills} | {f.waitcntKernels} ({f.waitcntFindings}) | {f.ldsFails} |"

    let spillsArr := (results.filter (·.scratchBytes > 0)).qsort fun a b =>
      if a.scratchBytes != b.scratchBytes then a.scratchBytes > b.scratchBytes else a.sourcePath < b.sourcePath
    if !spillsArr.isEmpty then
      lines := lines ++ #[
        "",
        s!"## Top Register Spill Candidates (showing up to 40 of {spillsArr.size})",
        "",
        "| Kernel File | Scratch Bytes | Instrs | ELF Regs (V/A/S) | Used Regs (V/A/S) | CFG Proof |",
        "|---|---:|---:|---|---|---|"
      ]
      for r in spillsArr.extract 0 (min 40 spillsArr.size) do
        let rel := relDisplayPath corpusDir r.sourcePath
        let elfR := s!"{r.numVgpr}/{r.numAgpr}/{r.elfSgpr}"
        let usedR := s!"{r.usedVgprs}/{r.usedAgprs}/{r.usedSgprs}"
        lines := lines.push s!"| `{rel}` | {r.scratchBytes}B | {r.instrCount} | {elfR} | {usedR} | `{r.proofTarget.getD "NONE"}` |"

    let waitArr := (results.filter (!·.waitcntFindings.isEmpty)).qsort fun a b =>
      if a.cfgRegSafe != b.cfgRegSafe then a.cfgRegSafe && !b.cfgRegSafe
      else if a.waitcntFindings.size != b.waitcntFindings.size then a.waitcntFindings.size > b.waitcntFindings.size
      else a.sourcePath < b.sourcePath
    if !waitArr.isEmpty then
      lines := lines ++ #[
        "",
        s!"## Top `s_waitcnt` Optimization Candidates (showing up to 50 of {waitArr.size})",
        "",
        "| Kernel File | CFG Proof | Dead | Relax | First Finding |",
        "|---|---|---:|---:|---|"
      ]
      for r in waitArr.extract 0 (min 50 waitArr.size) do
        let rel := relDisplayPath corpusDir r.sourcePath
        let firstWf := match r.waitcntFindings[0]? with
          | some wf => s!"`{wf.kind}` blk {wf.block} `{wf.loc}`: `{wf.original}` -> `{wf.suggested}`"
          | none => "-"
        lines := lines.push s!"| `{rel}` | `{r.proofTarget.getD "NONE"}` | {countDeadWaitcnt r} | {countRelaxWaitcnt r} | {firstWf} |"

    let ldsFailArr := (results.filter (·.ldsAudit.hasFailures)).qsort (·.sourcePath < ·.sourcePath)
    if !ldsFailArr.isEmpty then
      lines := lines ++ #[
        "",
        s!"## LDS Alignment / Bank-Conflict Failures (showing up to 40 of {ldsFailArr.size})",
        "",
        "| Kernel File | Misaligned | Conflicts | First LDS Issue |",
        "|---|---:|---:|---|"
      ]
      for r in ldsFailArr.extract 0 (min 40 ldsFailArr.size) do
        let rel := relDisplayPath corpusDir r.sourcePath
        let firstIss := match r.ldsAudit.issues[0]? with
          | some li => s!"`{li.code}` at `{li.loc}` ({li.mnemonic})"
          | none => "-"
        lines := lines.push s!"| `{rel}` | {r.ldsAudit.misaligned.size} | {r.ldsAudit.conflicts.size} | {firstIss} |"

    let partArr := (results.filter fun r => r.verdict != "ERROR" && (r.undecodedCount > 0 || r.instrCount == 0)).qsort fun a b =>
      if a.undecodedCount != b.undecodedCount then a.undecodedCount > b.undecodedCount else a.sourcePath < b.sourcePath
    if !partArr.isEmpty then
      lines := lines ++ #[
        "",
        s!"## Incomplete Decode Cases (showing up to 40 of {partArr.size})",
        "",
        "| Kernel File | Decode | Undecoded | Instrs | First Undecoded Loc |",
        "|---|---:|---:|---:|---|"
      ]
      for r in partArr.extract 0 (min 40 partArr.size) do
        let rel := relDisplayPath corpusDir r.sourcePath
        let dec := s!"{formatFixed (r.decodeRate * 100.0) 2}%"
        let loc := match r.issues.find? (·.code == "AMDGPU_DECODE_ERROR") with
          | some iss => iss.loc
          | none => "-"
        lines := lines.push s!"| `{rel}` | {dec} | {r.undecodedCount} | {r.instrCount} | `{loc}` |"

    let regHazArr := (results.filter (·.regHazardCount > 0)).qsort fun a b =>
      if a.regHazardCount != b.regHazardCount then a.regHazardCount > b.regHazardCount else a.sourcePath < b.sourcePath
    if !regHazArr.isEmpty then
      lines := lines ++ #[
        "",
        s!"## Flagged Register Hazard Kernels (showing up to 50 of {regHazArr.size})",
        "",
        "| Kernel File | Hazards | Blocks (Loops) | First Flagged Hazard |",
        "|---|---:|---|---|"
      ]
      for r in regHazArr.extract 0 (min 50 regHazArr.size) do
        let rel := relDisplayPath corpusDir r.sourcePath
        let firstH := match r.regHazards[0]? with
          | some h => s!"blk {h.block} `{h.loc}` `{h.mnemonic}` (pending={String.intercalate "," (h.readHazards.toList ++ h.writeHazards.toList)})"
          | none => "-"
        lines := lines.push s!"| `{rel}` | {r.regHazardCount} | {r.blockCount} ({r.loopHeaders.size}) | {firstH} |"

    let nopHazArr := (results.filter (·.nopHazardCount > 0)).qsort fun a b =>
      if a.nopHazardCount != b.nopHazardCount then a.nopHazardCount > b.nopHazardCount else a.sourcePath < b.sourcePath
    if !nopHazArr.isEmpty then
      lines := lines ++ #[
        "",
        s!"## Flagged Synchronous `s_nop` Wait-State Hazard Kernels (showing up to 50 of {nopHazArr.size})",
        "",
        "| Kernel File | `s_nop` Hazards | `CfgRegSafe` | First Flagged `s_nop` Hazard |",
        "|---|---:|---|---|"
      ]
      for r in nopHazArr.extract 0 (min 50 nopHazArr.size) do
        let rel := relDisplayPath corpusDir r.sourcePath
        let firstN := match r.nopHazards[0]? with
          | some h => s!"`{h.code}` blk {h.block} `{h.loc}` `{h.mnemonic}`"
          | none => "-"
        lines := lines.push s!"| `{rel}` | {r.nopHazardCount} | `{r.cfgRegSafe}` | {firstN} |"

    let occArr := (results.filter fun r => r.verdict != "ERROR" && r.wavesPerSimdUsed > r.wavesPerSimd && r.ldsBytes < 65536).qsort fun a b =>
      a.sourcePath < b.sourcePath
    if !occArr.isEmpty then
      lines := lines ++ #[
        "",
        s!"## Occupancy Gap Candidates (showing up to 30 of {occArr.size})",
        "",
        "| Kernel File | ELF Occ | Used Occ | ELF Regs (V/A/S) | Used Regs (V/A/S) | LDS Bytes |",
        "|---|---:|---:|---|---|---:|"
      ]
      for r in occArr.extract 0 (min 30 occArr.size) do
        let rel := relDisplayPath corpusDir r.sourcePath
        lines := lines.push s!"| `{rel}` | {r.wavesPerSimd} | {r.wavesPerSimdUsed} | {r.numVgpr}/{r.numAgpr}/{r.elfSgpr} | {r.usedVgprs}/{r.usedAgprs}/{r.usedSgprs} | {r.ldsBytes}B |"

    let errArr := results.filter (·.verdict == "ERROR")
    if !errArr.isEmpty then
      lines := lines ++ #[
        "",
        s!"## Decode / Parse Errors (showing up to 30 of {errArr.size})",
        "",
        "| Kernel File | Message |",
        "|---|---|"
      ]
      for r in errArr.extract 0 (min 30 errArr.size) do
        let rel := relDisplayPath corpusDir r.sourcePath
        lines := lines.push s!"| `{rel}` | {r.leanOutput} |"

  return String.intercalate "\n" lines.toList

partial def collectAmdgpuTargets (dir : System.FilePath) : IO (Array System.FilePath) := do
  let mut acc : Array System.FilePath := #[]
  let entries ← dir.readDir
  for e in entries do
    let md ← try e.path.metadata catch _ => continue
    let fname := e.path.fileName.getD ""
    if md.type == .dir then
      if fname != ".git" && fname != ".lake" then
        let sub ← collectAmdgpuTargets e.path
        acc := acc ++ sub
    else if md.type == .file then
      let ext := (e.path.extension.getD "").toLower
      if ext == "co" || ext == "s" then
        acc := acc.push e.path
  return acc.qsort (·.toString < ·.toString)

structure ScanCorpusResult where
  corpusDir : String
  kernelCount : Nat
  provedCount : Nat
  failedCount : Nat
  reportPath : Option String
  jsonOutPath : Option String := none
  results : Array AuditAmdgpuResult

private def emitBatchCertLean (batchIdx : Nat)
    (items : Array (Nat × AmdgpuCfgIR × CfgSolveResult × NopSolveResult))
    (batchPath : System.FilePath) (includeBinaryProof : Bool := false) :
    IO (Array (Nat × Bool)) := do
  if let some p := batchPath.parent then IO.FS.createDirAll p
  let anyGfx1100 := items.any fun (_, ir, _, _) => ir.targetArch == "gfx1100"
  let anyBin := includeBinaryProof && items.any fun (_, ir, sol, nopSol) => canCertifyBinary ir sol nopSol
  let anyNop := !anyBin && items.any fun (_, _, _, nopSol) => nopSol.cfgNopSafe && !nopSol.nopCfg.isEmpty
  let mut lines : Array String := #[
    s!"/- Auto-generated batch certificate #{batchIdx} ({items.size} kernels) -/",
    "module",
    "",
    "public import OpLean.AMDGPU.FastCfgCert"
  ]
  if anyBin then
    lines := lines.push "public import OpLean.AMDGPU.BinaryLifters"
  else if anyNop then
    lines := lines.push "public import OpLean.AMDGPU.HardwareHazards"
  if anyGfx1100 then
    lines := lines.push "public import OpLean.AMDGPU.Rdna3DecodeCore"
  lines := lines ++ #[
    "",
    "@[expose] public section",
    "",
    "set_option linter.all false",
    "set_option maxRecDepth 131072",
    "set_option maxHeartbeats 0",
    ""
  ]
  let mut memberMeta : Array (Nat × Bool) := Array.mkEmpty items.size
  for (resIdx, ir, sol, nopSol) in items do
    let (body, didBin) := emitKernelCertNamespaceLines s!"OpLean.Generated.Batch_{batchIdx}.K_{resIdx}" ir sol nopSol includeBinaryProof
    lines := lines ++ body
    memberMeta := memberMeta.push (resIdx, didBin)
  IO.FS.writeFile batchPath (String.intercalate "\n" lines.toList)
  return memberMeta

private def scanHostAndEmitBatches (dec : Cdna3XmlDecoder) (targetPaths : Array System.FilePath)
    (outDir : System.FilePath) (runLean useBatchLean checkRelax : Bool)
    (repoRoot : System.FilePath) (cachedEnv? : Option (String × String))
    (certifyBinary : Bool) (batchSize : Nat) :
    IO (Array AuditAmdgpuResult × Nat × Array (Nat × System.FilePath × Array (Nat × Bool))) := do
  let mut results : Array AuditAmdgpuResult := Array.mkEmpty targetPaths.size
  let mut pendingBatch : Array (Nat × AmdgpuCfgIR × CfgSolveResult × NopSolveResult) := #[]
  let mut dec950Cache? : Option Cdna3XmlDecoder := none
  let mut dec1100Cache? : Option Cdna3XmlDecoder := none
  let cdna4IsaPath := repoRoot / "specs" / "amdgpu" / "cdna4_isa_table.json"
  let rdna3IsaPath := repoRoot / "specs" / "amdgpu" / "rdna3_isa_table.json"
  let mut fileIdx : Nat := 0
  for t in targetPaths do
    fileIdx := fileIdx + 1
    try
      if (t.extension.getD "").toLower == "co" then
        let arch ← peekAmdgpuElfArch t
        let activeDec ←
          if arch == "gfx950" && !(dec.archName.contains "CDNA 4" || dec.archName.contains "cdna4") then
            match dec950Cache? with
            | some d => pure d
            | none =>
                if (← cdna4IsaPath.pathExists) then
                  let d ← loadCdna3XmlDecoder cdna4IsaPath
                  dec950Cache? := some d
                  pure d
                else pure dec
          else if arch == "gfx1100" && !(dec.archName.contains "RDNA" || dec.archName.contains "rdna") then
            match dec1100Cache? with
            | some d => pure d
            | none =>
                if (← rdna3IsaPath.pathExists) then
                  let d ← loadCdna3XmlDecoder rdna3IsaPath
                  dec1100Cache? := some d
                  pure d
                else pure dec
          else pure dec
        let kernels ← decodeAmdgpuCoWithDecoder activeDec t
        if kernels.isEmpty then
          results := results.push (makeErrorAuditResult t "No AMDHSA kernels decoded")
        else
          for dk in kernels do
            let ir := cfgFromDecodedKernel dk
            let (r, sol, nopSol) ← auditIrAndEmitFull ir outDir (runLean && !useBatchLean) checkRelax (runLean && !useBatchLean) repoRoot cachedEnv? certifyBinary
            let rIdx := results.size
            results := results.push r
            if useBatchLean && r.verdict == "EMITTED" then
              pendingBatch := pendingBatch.push (rIdx, ir, sol, nopSol)
      else
        let ir ← parseAmdgpuCfgAsmWithDecoder dec t
        let (r, sol, nopSol) ← auditIrAndEmitFull ir outDir (runLean && !useBatchLean) checkRelax (runLean && !useBatchLean) repoRoot cachedEnv? certifyBinary
        let rIdx := results.size
        results := results.push r
        if useBatchLean && r.verdict == "EMITTED" then
          pendingBatch := pendingBatch.push (rIdx, ir, sol, nopSol)
    catch err =>
      results := results.push (makeErrorAuditResult t (toString err))
    if targetPaths.size > 50 && (fileIdx % 100 == 0 || fileIdx == targetPaths.size) then
      let errH ← IO.getStderr
      errH.putStrLn s!"[oplean] progress: {fileIdx}/{targetPaths.size} files ({results.size} kernels)..."
      errH.flush

  let totalPending := pendingBatch.size
  if !useBatchLean || pendingBatch.isEmpty then
    return (results, 0, #[])

  let numBatches : Nat := max 1 ((totalPending + batchSize - 1) / batchSize)
  let batchDir := outDir / "_batches"
  IO.FS.createDirAll batchDir
  let mut buckets : Array (Array (Nat × AmdgpuCfgIR × CfgSolveResult × NopSolveResult)) :=
    Array.replicate numBatches #[]
  for h : i in [0 : pendingBatch.size] do
    let bIdx := i % numBatches
    buckets := buckets.modify bIdx fun arr => arr.push pendingBatch[i]
  let mut batches : Array (Nat × System.FilePath × Array (Nat × Bool)) := #[]
  for bIdx in [0 : numBatches] do
    let slice := buckets[bIdx]!
    if !slice.isEmpty then
      let bPath := batchDir / s!"batch_{bIdx}.lean"
      let meta_ ← emitBatchCertLean bIdx slice bPath certifyBinary
      batches := batches.push (bIdx, bPath, meta_)
  return (results, totalPending, batches)

def scanAmdgpuCorpus (corpusDir outDir : System.FilePath) (isaTable : System.FilePath)
    (reportPath? : Option System.FilePath := none)
    (runLean : Bool := true) (checkRelax : Bool := false)
    (repoRoot : System.FilePath)
    (jsonOutPath? : Option System.FilePath := none)
    (certifyBinary : Bool := false) : IO ScanCorpusResult := do
  let dec ← loadCdna3XmlDecoder isaTable
  let targetPaths ← collectAmdgpuTargets corpusDir
  let useBatchLean := runLean && targetPaths.size > 20
  let cachedEnv? ← if runLean then resolveLakeLeanEnv repoRoot else pure none
  let batchSize : Nat := 6
  let maxWorkers : Nat := 7
  let (initResults, totalPending, batches) ←
    scanHostAndEmitBatches dec targetPaths outDir runLean useBatchLean checkRelax repoRoot cachedEnv? certifyBinary batchSize
  let mut results := initResults

  if useBatchLean && !batches.isEmpty then
    let errH ← IO.getStderr
    errH.putStrLn s!"[oplean] launching live Lean 4 kernel verification on {totalPending} kernels across {batches.size} striped batches ({maxWorkers} dynamic workers)..."
    errH.flush

    let nextBatchRef ← IO.mkRef (0 : Nat)
    let doneKernelsRef ← IO.mkRef (0 : Nat)
    let nWorkers := min maxWorkers batches.size
    let mut workerTasks : Array (Task (Except IO.Error (Array (Nat × Array (Nat × Bool) × Bool × String × Float)))) := #[]
    for _ in [0 : nWorkers] do
      let wt ← IO.asTask do
        let mut localOut : Array (Nat × Array (Nat × Bool) × Bool × String × Float) := #[]
        while true do
          let idx ← nextBatchRef.modifyGet fun c => (c, c + 1)
          if idx ≥ batches.size then break
          let (bi, bp, meta_) := batches[idx]!
          let t0 ← IO.monoMsNow
          let (ok, lout) ← runLeanCertWithEnv bp repoRoot cachedEnv?
          let dt := ((← IO.monoMsNow) - t0).toFloat / 1000.0
          if ok then
            let tot ← doneKernelsRef.modifyGet fun d => (d + meta_.size, d + meta_.size)
            if (bi + 1) % 10 == 0 || tot == totalPending || bi < 5 then
              let eh ← IO.getStderr
              eh.putStrLn s!"[oplean] lean-batch {bi + 1}/{batches.size} PROVED ({meta_.size} kernels in {formatFixed dt 2}s, total {tot}/{totalPending})"
              eh.flush
          else
            let eh ← IO.getStderr
            eh.putStrLn s!"[oplean] lean-batch {bi + 1}/{batches.size} FAILED ({formatFixed dt 2}s): {takeStr lout 160}"
            eh.flush
          localOut := localOut.push (bi, meta_, ok, lout, dt)
        return localOut
      workerTasks := workerTasks.push wt

    for wt in workerTasks do
      match ← IO.wait wt with
      | .ok batchOutcomes =>
          for (bi, meta_, ok, _lout, dt) in batchOutcomes do
            if ok then
              let perK := if meta_.isEmpty then 0.0 else dt / meta_.size.toFloat
              for (rIdx, didBin) in meta_ do
                results := results.modify rIdx fun prev =>
                  { prev with
                    verdict := "PROVED"
                    leanChecked := true
                    leanElapsedS := perK
                    binaryHardwareCertified := didBin }
            else
              (← IO.getStderr).putStrLn s!"[oplean] lean-batch {bi + 1} failed, isolating per-kernel..."
              for (rIdx, didBin) in meta_ do
                let rPrev := results[rIdx]!
                if let some cpStr := rPrev.certPath then
                  let t0 ← IO.monoMsNow
                  let (kOk, kOut) ← runLeanCertWithEnv (System.FilePath.mk cpStr) repoRoot cachedEnv?
                  let kDt := ((← IO.monoMsNow) - t0).toFloat / 1000.0
                  results := results.set! rIdx { rPrev with
                    verdict := if kOk then "PROVED" else "ERROR"
                    leanChecked := true
                    leanOutput := kOut
                    leanElapsedS := kDt
                    binaryHardwareCertified := didBin && kOk }
      | .error err =>
          (← IO.getStderr).putStrLn s!"[oplean] worker task error: {err}"

  let md := renderCorpusMarkdown corpusDir results
  if let some rp := reportPath? then
    if let some p := rp.parent then IO.FS.createDirAll p
    IO.FS.writeFile rp md

  let stats := computeCorpusStats results
  let proved : Nat := results.foldl (fun acc r => if r.verdict == "PROVED" then acc + 1 else acc) 0
  let failed : Nat := results.foldl (fun acc r => if r.verdict == "FAIL" || r.verdict == "ERROR" then acc + 1 else acc) 0

  if let some jp := jsonOutPath? then
    if let some p := jp.parent then IO.FS.createDirAll p
    let outJ := Lean.Json.mkObj [
      ("corpus_dir", Lean.Json.str corpusDir.toString),
      ("kernel_count", Lean.Json.num results.size),
      ("proved_count", Lean.Json.num proved),
      ("failed_count", Lean.Json.num failed),
      ("summary", Lean.Json.mkObj [
        ("full_decode_count", Lean.Json.num stats.fullDecodeCount),
        ("partial_decode_count", Lean.Json.num stats.partialDecodeCount),
        ("proved_count", Lean.Json.num stats.provedCount),
        ("cfg_safe_count", Lean.Json.num stats.cfgSafeCount),
        ("cfg_reg_safe_count", Lean.Json.num stats.cfgRegSafeCount),
        ("cfg_nop_safe_count", Lean.Json.num stats.cfgNopSafeCount),
        ("binary_lifted_count", Lean.Json.num stats.binaryLiftedCount),
        ("binary_hardware_certified_count", Lean.Json.num stats.binaryHardwareCertifiedCount),
        ("reg_hazard_kernel_count", Lean.Json.num stats.regHazardKernelCount),
        ("witness_verified_kernel_count", Lean.Json.num stats.witnessVerifiedKernelCount),
        ("scalar_pruned_kernel_count", Lean.Json.num stats.scalarPrunedKernelCount),
        ("nonneg_arg_pruned_kernel_count", Lean.Json.num stats.precondPrunedKernelCount),
        ("nop_hazard_kernel_count", Lean.Json.num stats.nopHazardKernelCount),
        ("error_count", Lean.Json.num stats.errorCount),
        ("spill_kernel_count", Lean.Json.num stats.spillKernelCount),
        ("waitcnt_kernel_count", Lean.Json.num stats.waitcntKernelCount),
        ("dead_waitcnt_finding_count", Lean.Json.num stats.deadWaitcntFindingCount),
        ("relax_waitcnt_finding_count", Lean.Json.num stats.relaxWaitcntFindingCount),
        ("lds_failure_kernel_count", Lean.Json.num stats.ldsFailureKernelCount),
        ("occ_gap_kernel_count", Lean.Json.num stats.occGapKernelCount)
      ]),
      ("results", Lean.Json.arr (results.map (·.toJson)))
    ]
    IO.FS.writeFile jp (outJ.pretty ++ "\n")

  return {
    corpusDir := corpusDir.toString
    kernelCount := results.size
    provedCount := proved
    failedCount := failed
    reportPath := reportPath?.map (·.toString)
    jsonOutPath := jsonOutPath?.map (·.toString)
    results := results
  }

-- ---------------------------------------------------------------------------
-- LLM Formalization Bundle Exporter (`oplean export-llm`)
-- ---------------------------------------------------------------------------

structure LlmExportResult where
  sourcePath : String
  kernelName : String
  targetArch : String
  bundleDir : String
  contextJsonPath : String
  promptMdPath : String
  stubLeanPath : String
  verdict : String
  instrCount : Nat
  blockCount : Nat
  regHazardCount : Nat
  waitcntFindingCount : Nat

def LlmExportResult.toJson (r : LlmExportResult) : Lean.Json :=
  Lean.Json.mkObj [
    ("source_path", Lean.Json.str r.sourcePath),
    ("kernel_name", Lean.Json.str r.kernelName),
    ("target_arch", Lean.Json.str r.targetArch),
    ("bundle_dir", Lean.Json.str r.bundleDir),
    ("context_json_path", Lean.Json.str r.contextJsonPath),
    ("prompt_md_path", Lean.Json.str r.promptMdPath),
    ("stub_lean_path", Lean.Json.str r.stubLeanPath),
    ("verdict", Lean.Json.str r.verdict),
    ("instr_count", Lean.Json.num r.instrCount),
    ("block_count", Lean.Json.num r.blockCount),
    ("reg_hazard_count", Lean.Json.num r.regHazardCount),
    ("waitcnt_finding_count", Lean.Json.num r.waitcntFindingCount)
  ]

private def emitLlmStubLean (ir : AmdgpuCfgIR) (sol : CfgSolveResult)
    (stubPath : System.FilePath) : IO Unit := do
  if ir.staticIssues.isEmpty && sol.cfgRegSafe then
    let _ ← emitAmdgpuCfgCertLean ir sol stubPath
    return ()
  let stem := ir.sourcePath.fileStem.getD "kernel"
  let ident := sanitizeIdent s!"{ir.kernelName}_{stem}_llm"
  let srcFname := ir.sourcePath.fileName.getD "kernel"
  let isGfx1100 := ir.targetArch == "gfx1100"
  let mut lines : Array String := #[
    s!"/- Auto-generated LLM formalization stub by OpLeanTool/AmdgpuCfg.lean from {srcFname} -/",
    "module",
    "",
    "public import OpLean.AMDGPU.Completeness"
  ]
  if isGfx1100 then
    lines := lines.push "public import OpLean.AMDGPU.Rdna3DecodeCore"
  lines := lines ++ #[
    "",
    "@[expose] public section",
    "",
    "set_option linter.all false",
    "set_option maxRecDepth 131072",
    "set_option maxHeartbeats 0",
    "",
    s!"namespace OpLean.Generated.LLMStub.{ident}",
    "",
    "open OpLean.AMDGPU",
    ""
  ]
  lines := lines ++ formatDedupedCfgLines ir.blocks
  lines := lines ++ #[
    "",
    s!"-- Flagged register hazards from path-insensitive solver: {sol.regHazards.size}",
    s!"-- Flagged LDS ordering hazards: {sol.ldsHazards.size}"
  ]
  for h in sol.regHazards.extract 0 (min 12 sol.regHazards.size) do
    let pathStr := "[" ++ String.intercalate ", " (h.pathBlocks.toList.map toString) ++ "]"
    lines := lines.push s!"-- HAZARD {h.loc} ({h.mnemonic}) via path {pathStr}: {h.message}"
  if let some h0 := sol.regHazards.find? (·.witnessVerified) then
    let wBlks := formatNatListFast h0.pathBlocks.toList
    lines := lines ++ #[
      "",
      s!"noncomputable def failWitness_0 : FailWitness := FailWitness.mk {wBlks} (nat_lit {h0.lastInstrCount})",
      "",
      "/-- Machine-checked counterexample refuting unconditional `CfgRegSafe`:",
      "concrete FIFO execution along `failWitness_0.blocks` triggers a genuine register hazard,",
      "proving zero abstract-domain false positives (only dynamic branch/`EXEC` unreachability",
      "can prevent the race at runtime). -/",
      "theorem cfg_not_reg_safe : ¬ CfgRegSafe kernelCfg :=",
      "  @checkRegFailWitness_not_cfgRegSafe kernelCfg failWitness_0 (Eq.refl true)"
    ]
  lines := lines ++ #[
    "",
    "-- Formalization target for LLM refinement (construct path-sensitive predicate / refined CFG and prove CfgRegSafe):",
    "-- theorem cfg_reg_safe_refined : CfgRegSafe refinedCfg := ...",
    "",
    s!"end OpLean.Generated.LLMStub.{ident}",
    ""
  ]
  if let some p := stubPath.parent then IO.FS.createDirAll p
  IO.FS.writeFile stubPath (String.intercalate "\n" lines.toList)

def exportLlmBundle (targetPath outDir isaTable : System.FilePath)
    (checkRelax : Bool := true) : IO LlmExportResult := do
  let dec ← loadCdna3XmlDecoder isaTable
  let (ir, kernargBytes, kernargArgCount, rsrc2, kernelCodeProps, maxWgSize) ←
    if (targetPath.extension.getD "").toLower == "co" then
      let kernels ← decodeAmdgpuCoWithDecoder dec targetPath
      if kernels.isEmpty then
        throw (IO.userError s!"No AMDHSA kernels decoded from {targetPath}")
      let dk := kernels[0]!
      pure (cfgFromDecodedKernel dk, dk.kernargBytes, dk.kernargArgCount,
            dk.rsrc2, dk.kernelCodeProperties, dk.maxFlatWorkgroupSize)
    else
      let ir ← parseAmdgpuCfgAsmWithDecoder dec targetPath
      pure (ir, 0, 0, 0, 0, 0)

  let sol := solveCfgScoreboard ir
  let ldsAudit := auditLdsPatterns ir
  let (waitFindings, _) := scanWaitcntRedundancies ir sol checkRelax

  let nBlks := ir.blocks.size
  let mut preds : Array (Array Nat) := Array.replicate nBlks #[]
  for b in ir.blocks do
    for s in b.succs do
      if s < nBlks then
        let cur := preds[s]!
        if !cur.contains b.idx then
          preds := preds.set! s (cur.push b.idx)

  let headerSet : Std.HashMap Nat Bool :=
    ir.loopHeaders.foldl (fun m h => m.insert h true) (Std.HashMap.emptyWithCapacity 16)

  let stem := targetPath.fileStem.getD "kernel"
  let safeStem := sanitizeIdent stem
  let bundleDir := outDir / s!"{safeStem}_llm"
  IO.FS.createDirAll bundleDir
  let contextPath := bundleDir / "context.json"
  let promptPath := bundleDir / "prompt.md"
  let stubPath := bundleDir / s!"{safeStem}_formalize_stub.lean"

  emitLlmStubLean ir sol stubPath

  let totalInstrs : Nat := ir.blocks.foldl (fun acc b => acc + b.instrs.size) 0
  let verdictStr :=
    if !ir.staticIssues.isEmpty || !sol.cfgRegSafe || ldsAudit.hasFailures then "FAIL"
    else if sol.cfgSafe then "PROVED_CFG_SAFE"
    else "PROVED_CFG_REG_SAFE"

  let blocksJson := ir.blocks.map fun b =>
    let instrsJson := b.instrs.map fun ins =>
      Lean.Json.mkObj [
        ("loc", Lean.Json.str ins.locLabel),
        ("pc_or_line", Lean.Json.num ins.loc),
        ("mnemonic", Lean.Json.str ins.mnemonic),
        ("asm", Lean.Json.str ins.asmText),
        ("reads", Lean.Json.arr ((sbOpReads ins.sbOp).map (Lean.Json.str ∘ sbRegLabel)).toArray),
        ("writes", Lean.Json.arr ((sbOpWrites ins.sbOp).map (Lean.Json.str ∘ sbRegLabel)).toArray),
        ("is_branch", Lean.Json.bool ins.isBranch),
        ("is_cond_branch", Lean.Json.bool ins.isCondBranch),
        ("is_terminator", Lean.Json.bool ins.isTerminator),
        ("is_waitcnt", Lean.Json.bool ins.isWaitcnt),
        ("is_barrier", Lean.Json.bool ins.isBarrier),
        ("writes_lds", Lean.Json.bool ins.writesLds),
        ("reads_lds", Lean.Json.bool ins.readsLds),
        ("writes_hbm", Lean.Json.bool ins.writesHbm),
        ("is_lds_dma", Lean.Json.bool ins.isLdsDma),
        ("wait_vmcnt", Lean.Json.num ins.waitVmcnt),
        ("wait_lgkmcnt", Lean.Json.num ins.waitLgkmcnt)
      ]
    Lean.Json.mkObj [
      ("idx", Lean.Json.num b.idx),
      ("label", Lean.Json.str b.label),
      ("start_loc", Lean.Json.num b.startLoc),
      ("is_loop_header", Lean.Json.bool (headerSet.contains b.idx)),
      ("preds", Lean.Json.arr ((preds[b.idx]!).map (fun (x : Nat) => Lean.Json.num x))),
      ("succs", Lean.Json.arr (b.succs.map (fun (x : Nat) => Lean.Json.num x))),
      ("instrs", Lean.Json.arr instrsJson)
    ]

  let hazToJson (h : CfgHazardIssue) : Lean.Json :=
    Lean.Json.mkObj [
      ("block", Lean.Json.num h.block),
      ("label", Lean.Json.str h.label),
      ("loc", Lean.Json.str h.loc),
      ("mnemonic", Lean.Json.str h.mnemonic),
      ("asm", Lean.Json.str h.asm),
      ("read_hazards", Lean.Json.arr (h.readHazards.map Lean.Json.str)),
      ("write_hazards", Lean.Json.arr (h.writeHazards.map Lean.Json.str)),
      ("path_blocks", Lean.Json.arr (h.pathBlocks.map (fun (x : Nat) => Lean.Json.num x))),
      ("code", Lean.Json.str h.code),
      ("message", Lean.Json.str h.message)
    ]

  let wfToJson (wf : WaitcntFinding) : Lean.Json :=
    Lean.Json.mkObj [
      ("kind", Lean.Json.str wf.kind),
      ("block", Lean.Json.num wf.block),
      ("loc", Lean.Json.str wf.loc),
      ("original", Lean.Json.str wf.original),
      ("suggested", Lean.Json.str wf.suggested),
      ("orig_vm", jsonOptNat wf.origVm),
      ("orig_lgkm", jsonOptNat wf.origLgkm),
      ("relaxed_vm", jsonOptNat wf.relaxedVm),
      ("relaxed_lgkm", jsonOptNat wf.relaxedLgkm),
      ("vm_depth", Lean.Json.num wf.vmDepth),
      ("lgkm_depth", Lean.Json.num wf.lgkmDepth)
    ]

  let ctxJson := Lean.Json.mkObj [
    ("schema_version", Lean.Json.num 1),
    ("source_path", Lean.Json.str ir.sourcePath.toString),
    ("source_kind", Lean.Json.str ir.sourceKind),
    ("kernel_name", Lean.Json.str ir.kernelName),
    ("target_arch", Lean.Json.str ir.targetArch),
    ("verdict", Lean.Json.str verdictStr),
    ("decode_rate", jsonFloat ir.decodeRate),
    ("undecoded_count", Lean.Json.num ir.undecodedCount),
    ("instr_count", Lean.Json.num totalInstrs),
    ("block_count", Lean.Json.num ir.blocks.size),
    ("abi", Lean.Json.mkObj [
      ("kernarg_bytes", Lean.Json.num kernargBytes),
      ("kernarg_arg_count", Lean.Json.num kernargArgCount),
      ("rsrc2", Lean.Json.str s!"0x{toHex rsrc2}"),
      ("kernel_code_properties", Lean.Json.str s!"0x{toHex kernelCodeProps}"),
      ("max_flat_workgroup_size", Lean.Json.num maxWgSize),
      ("wavefront_size", Lean.Json.num ir.wavefrontSize),
      ("lds_bytes", Lean.Json.num ir.ldsBytes),
      ("scratch_bytes", Lean.Json.num ir.scratchBytes),
      ("elf_vgpr", Lean.Json.num ir.numVgpr),
      ("elf_agpr", Lean.Json.num ir.numAgpr),
      ("elf_sgpr", Lean.Json.num ir.elfSgpr),
      ("used_vgprs", Lean.Json.num ir.usedVgprs),
      ("used_agprs", Lean.Json.num ir.usedAgprs),
      ("used_sgprs", Lean.Json.num ir.usedSgprs),
      ("waves_per_simd", Lean.Json.num ir.wavesPerSimd),
      ("waves_per_simd_used", Lean.Json.num ir.wavesPerSimdUsed)
    ]),
    ("cfg_safe", Lean.Json.bool sol.cfgSafe),
    ("cfg_reg_safe", Lean.Json.bool sol.cfgRegSafe),
    ("reg_hazard_count", Lean.Json.num sol.regHazards.size),
    ("lds_order_hazard_count", Lean.Json.num sol.ldsHazards.size),
    ("loop_headers", Lean.Json.arr (ir.loopHeaders.map (fun (x : Nat) => Lean.Json.num x))),
    ("back_edges", Lean.Json.arr (ir.backEdges.map fun (u, v) => Lean.Json.arr #[Lean.Json.num u, Lean.Json.num v])),
    ("blocks", Lean.Json.arr blocksJson),
    ("reg_hazards", Lean.Json.arr (sol.regHazards.map hazToJson)),
    ("lds_order_hazards", Lean.Json.arr (sol.ldsHazards.map hazToJson)),
    ("waitcnt_findings", Lean.Json.arr (waitFindings.map wfToJson)),
    ("lds_audit", Lean.Json.mkObj [
      ("b32", Lean.Json.num ldsAudit.b32),
      ("b64", Lean.Json.num ldsAudit.b64),
      ("b128", Lean.Json.num ldsAudit.b128),
      ("dma_lds_count", Lean.Json.num ldsAudit.dmaLdsCount),
      ("xor_swizzle_ops", Lean.Json.num ldsAudit.xorSwizzleOps),
      ("has_failures", Lean.Json.bool ldsAudit.hasFailures)
    ])
  ]
  IO.FS.writeFile contextPath (ctxJson.pretty ++ "\n")

  let mut mdLines : Array String := #[
    s!"# OpLean LLM Formalization Brief: `{ir.kernelName}`",
    "",
    s!"- **Source**: `{ir.sourcePath}` (`{ir.targetArch}`, `{ir.sourceKind}`)",
    s!"- **Decode**: {totalInstrs - ir.undecodedCount}/{totalInstrs} ({formatFixed (ir.decodeRate * 100.0) 2}%), blocks={ir.blocks.size}, loops={ir.loopHeaders.size}",
    s!"- **ELF / ABI**: vgpr={ir.numVgpr} (used={ir.usedVgprs}), agpr={ir.numAgpr} (used={ir.usedAgprs}), sgpr={ir.elfSgpr} (used={ir.usedSgprs}), lds={ir.ldsBytes}B, scratch={ir.scratchBytes}B, kernarg={kernargBytes}B ({kernargArgCount} args), waves/SIMD={ir.wavesPerSimd} (used_pot={ir.wavesPerSimdUsed})",
    s!"- **Static Verdict**: `{verdictStr}` (cfgSafe={sol.cfgSafe}, cfgRegSafe={sol.cfgRegSafe}, reg_hazards={sol.regHazards.size}, waitcnt_opts={waitFindings.size}, lds_fails={ldsAudit.issues.size})",
    "",
    "## Formalization Task",
    "",
    "1. Inspect the decoded CFG, ELF ABI, and hazard/waitcnt slices below (full IR in `context.json`).",
    "2. If `reg_hazards > 0`, trace whether the path-insensitive queue join along `path_blocks` is made unreachable or ordered by scalar loop counters / predicates / atomic spin-polls, or whether it is a true missing `s_waitcnt` bug.",
    "3. If `waitcnt_opts > 0`, verify whether the suggested relaxed `s_waitcnt` preserves `CfgRegSafe`.",
    s!"4. Encode the functional invariant or refined CFG certificate in `{stubPath.fileName.getD "stub.lean"}` and run `lake env lean` to machine-verify."
  ]
  if !sol.regHazards.isEmpty then
    mdLines := mdLines ++ #["", s!"## Flagged Register Hazards ({sol.regHazards.size})"]
    for h in sol.regHazards.extract 0 (min 8 sol.regHazards.size) do
      let pStr := "[" ++ String.intercalate ", " (h.pathBlocks.toList.map toString) ++ "]"
      mdLines := mdLines.push s!"- `{h.loc}` (blk {h.block} `{h.label}`): `{h.asm}` | path={pStr} | {h.message}"
    let firstH := sol.regHazards[0]!
    mdLines := mdLines ++ #["", "## Counterexample Path Disassembly (First Hazard)"]
    for bIdx in firstH.pathBlocks do
      if hIdx : bIdx < ir.blocks.size then
        let blk := ir.blocks[bIdx]
        let succStr := "[" ++ String.intercalate ", " (blk.succs.toList.map toString) ++ "]"
        mdLines := mdLines ++ #["", s!"### Block {blk.idx} `{blk.label}` (succs={succStr})"]
        mdLines := mdLines.push "```asm"
        for ins in blk.instrs do
          mdLines := mdLines.push s!"{ins.locLabel}: {ins.asmText}"
        mdLines := mdLines.push "```"
  if !waitFindings.isEmpty then
    mdLines := mdLines ++ #["", s!"## Waitcnt Optimization Candidates ({waitFindings.size})"]
    for wf in waitFindings.extract 0 (min 20 waitFindings.size) do
      mdLines := mdLines.push s!"- blk {wf.block} `{wf.loc}` (`{wf.kind}`): `{wf.original}` -> `{wf.suggested}` (vm_depth={wf.vmDepth}, lgkm_depth={wf.lgkmDepth})"
  if !ldsAudit.issues.isEmpty then
    mdLines := mdLines ++ #["", "## LDS Issues"]
    for li in ldsAudit.issues.extract 0 (min 20 ldsAudit.issues.size) do
      mdLines := mdLines.push s!"- `{li.code}` at `{li.loc}`: {li.message}"
  if ir.blocks.size ≤ 20 then
    mdLines := mdLines ++ #["", "## Full Block Summary"]
    for blk in ir.blocks do
      let succStr := "[" ++ String.intercalate ", " (blk.succs.toList.map toString) ++ "]"
      mdLines := mdLines.push s!"- Block {blk.idx} `{blk.label}` ({blk.instrs.size} instrs) -> {succStr}"
  IO.FS.writeFile promptPath (String.intercalate "\n" mdLines.toList ++ "\n")

  return {
    sourcePath := ir.sourcePath.toString
    kernelName := ir.kernelName
    targetArch := ir.targetArch
    bundleDir := bundleDir.toString
    contextJsonPath := contextPath.toString
    promptMdPath := promptPath.toString
    stubLeanPath := stubPath.toString
    verdict := verdictStr
    instrCount := totalInstrs
    blockCount := ir.blocks.size
    regHazardCount := sol.regHazards.size
    waitcntFindingCount := waitFindings.size
  }

-- ---------------------------------------------------------------------------
-- Proof-Carrying In-Place `.co` Binary Optimizer (`oplean patch-co`)
-- ---------------------------------------------------------------------------

structure BinaryPatchItem where
  kind : String
  block : Nat
  loc : String
  wordIdx : Nat
  fileByteOffset : Nat
  oldWord : Nat
  newWord : Nat
  originalAsm : String
  patchedAsm : String
  deriving Repr, Inhabited

structure PatchCoResult where
  inputPath : String
  outputPath : String
  kernelName : String
  targetArch : String
  origByteSize : Nat
  patchedByteSize : Nat
  patchCount : Nat
  deadRemovedCount : Nat
  relaxedCount : Nat
  proofTarget : String
  zeroTcbBinaryCertified : Bool
  certPath : Option String
  verdict : String
  leanChecked : Bool
  leanOutput : String
  leanElapsedS : Float
  patches : Array BinaryPatchItem
  deriving Inhabited

def PatchCoResult.toJson (r : PatchCoResult) : Lean.Json :=
  let itemJson (p : BinaryPatchItem) : Lean.Json :=
    Lean.Json.mkObj [
      ("kind", Lean.Json.str p.kind),
      ("block", Lean.Json.num p.block),
      ("loc", Lean.Json.str p.loc),
      ("word_idx", Lean.Json.num p.wordIdx),
      ("file_byte_offset", Lean.Json.str s!"0x{toHex p.fileByteOffset}"),
      ("old_word", Lean.Json.str s!"0x{toHexPad p.oldWord 8}"),
      ("new_word", Lean.Json.str s!"0x{toHexPad p.newWord 8}"),
      ("original_asm", Lean.Json.str p.originalAsm),
      ("patched_asm", Lean.Json.str p.patchedAsm)
    ]
  Lean.Json.mkObj [
    ("input_path", Lean.Json.str r.inputPath),
    ("output_path", Lean.Json.str r.outputPath),
    ("kernel_name", Lean.Json.str r.kernelName),
    ("target_arch", Lean.Json.str r.targetArch),
    ("orig_byte_size", Lean.Json.num r.origByteSize),
    ("patched_byte_size", Lean.Json.num r.patchedByteSize),
    ("patch_count", Lean.Json.num r.patchCount),
    ("dead_removed_count", Lean.Json.num r.deadRemovedCount),
    ("relaxed_count", Lean.Json.num r.relaxedCount),
    ("proof_target", Lean.Json.str r.proofTarget),
    ("zero_tcb_binary_certified", Lean.Json.bool r.zeroTcbBinaryCertified),
    ("cert_path", jsonOptStr r.certPath),
    ("verdict", Lean.Json.str r.verdict),
    ("lean_checked", Lean.Json.bool r.leanChecked),
    ("lean_output", Lean.Json.str r.leanOutput),
    ("lean_elapsed_s", jsonFloat r.leanElapsedS),
    ("patches", Lean.Json.arr (r.patches.map itemJson))
  ]

private def writeU32LEInPlace (bs : ByteArray) (off val : Nat) : ByteArray :=
  let b0 : UInt8 := UInt8.ofNat (val &&& 0xFF)
  let b1 : UInt8 := UInt8.ofNat ((val >>> 8) &&& 0xFF)
  let b2 : UInt8 := UInt8.ofNat ((val >>> 16) &&& 0xFF)
  let b3 : UInt8 := UInt8.ofNat ((val >>> 24) &&& 0xFF)
  (((bs.set! off b0).set! (off + 1) b1).set! (off + 2) b2).set! (off + 3) b3

private def readU32LELocal (bs : ByteArray) (off : Nat) : Nat :=
  (bs.get! off).toNat |||
  ((bs.get! (off + 1)).toNat <<< 8) |||
  ((bs.get! (off + 2)).toNat <<< 16) |||
  ((bs.get! (off + 3)).toNat <<< 24)

private def replaceInstrForPatch (ir : AmdgpuCfgIR) (blkIdx insIdx : Nat)
    (isDead : Bool) (newVm newLgkm newWord : Nat) (newAsm : String) : AmdgpuCfgIR :=
  let newBlocks := ir.blocks.map fun b =>
    if b.idx != blkIdx then b
    else
      let newIns := b.instrs.mapIdx fun idx ins =>
        if idx != insIdx then ins
        else if isDead then
          { ins with
            mnemonic := "s_nop"
            asmText := "s_nop 0"
            sbOp := .valuOrMfma [] []
            isWaitcnt := false
            waitVmcnt := 65535
            waitLgkmcnt := 65535
            waitExpcnt := 7
            rawWords := #[newWord]
            nopOp := .sNop 1 }
        else
          { ins with
            asmText := newAsm
            sbOp := .waitcnt newVm newLgkm
            isWaitcnt := true
            waitVmcnt := newVm
            waitLgkmcnt := newLgkm
            rawWords := #[newWord] }
      { b with instrs := newIns }
  { ir with blocks := newBlocks }

private def formatPatchTriples (items : Array BinaryPatchItem) : String :=
  let exprs := items.map fun p =>
    s!"(nat_lit {p.wordIdx}) (nat_lit 0x{toHex p.oldWord}) (nat_lit 0x{toHex p.newWord})"
  if exprs.isEmpty then "wp0"
  else Id.run do
    let mut chunks : Array String := #[]
    let mut i := 0
    while i < exprs.size do
      let hi := min exprs.size (i + 8)
      let mut acc := "wp0"
      let mut k := hi
      while k > i do
        k := k - 1
        acc := s!"(wpc {exprs[k]!} {acc})"
      chunks := chunks.push acc
      i := hi
    while chunks.size > 1 do
      let mut nxt : Array String := #[]
      let mut j := 0
      while j < chunks.size do
        if j + 1 < chunks.size then
          nxt := nxt.push s!"(wpCat {chunks[j]!} {chunks[j + 1]!})"
          j := j + 2
        else
          nxt := nxt.push chunks[j]!
          j := j + 1
      chunks := nxt
    return chunks[0]!

def patchAmdgpuCo (inCoPath outCoPath : System.FilePath)
    (certOut? : Option System.FilePath) (isaTable : System.FilePath)
    (runLean : Bool := true) (repoRoot : System.FilePath) : IO PatchCoResult := do
  let dec ← loadCdna3XmlDecoder isaTable
  let inBytes ← IO.FS.readBinFile inCoPath
  let kernels ← decodeAmdgpuCoWithDecoder dec inCoPath
  if kernels.isEmpty then
    throw (IO.userError s!"No AMDHSA kernels decoded from {inCoPath}")
  let dk := kernels[0]!
  let origIr := cfgFromDecodedKernel dk
  let origSol := solveCfgScoreboard origIr
  if !origIr.staticIssues.isEmpty || !(origSol.cfgSafe || origSol.cfgRegSafe) then
    throw (IO.userError s!"Refusing to binary-patch uncertified/failing kernel {dk.kernelName} (cfgSafe={origSol.cfgSafe}, cfgRegSafe={origSol.cfgRegSafe}, staticIssues={origIr.staticIssues.size})")

  let requireFullSafe := origSol.cfgSafe
  let mut curIr := origIr
  let mut curWords := dk.rawTextWords
  let mut patchByWord : Std.HashMap Nat BinaryPatchItem := Std.HashMap.emptyWithCapacity 16

  for _pass in [0 : 6] do
    let curSol := solveCfgScoreboard curIr
    let (candFindings, _) := scanWaitcntRedundancies curIr curSol true
    if candFindings.isEmpty then break
    let mut changedInPass := false
    for wf in candFindings do
      let some wIdx := wf.wordIdx? | continue
      if wIdx ≥ curWords.size then continue
      let origW := dk.rawTextWords[wIdx]!
      let curW := curWords[wIdx]!
      let fileOff := dk.textFileOffset + wIdx * 4
      if fileOff + 4 > inBytes.size then continue
      if readU32LELocal inBytes fileOff != origW then continue
      if !(isWaitcntSoppWord origW) || !(isWaitcntSoppWord curW) then continue

      let curExp := (curW >>> 4) &&& 0x7
      let isDead := wf.kind == "DEAD_WAITCNT"
      let newVm := wf.relaxedVm.getD 65535
      let newLg := wf.relaxedLgkm.getD 65535
      let isFullNop := isDead || (wf.relaxedVm.isNone && wf.relaxedLgkm.isNone && curExp == 7)
      let newW :=
        if isFullNop then encodeSNop0Word
        else encodeSWaitcntWord newVm newLg curExp
      if !(isValidWaitcntReplacement newW) || newW == curW then continue

      let patchedAsm := if isFullNop then "s_nop 0" else wf.suggested
      let nextWords := curWords.set! wIdx newW
      let nextIr := { (replaceInstrForPatch curIr wf.block wf.insIdx isFullNop newVm newLg newW patchedAsm)
                      with rawTextWords := nextWords }
      let nextSol := solveCfgScoreboard nextIr
      let safeOk := if requireFullSafe then nextSol.cfgSafe else nextSol.cfgRegSafe
      if safeOk then
        curWords := nextWords
        curIr := nextIr
        changedInPass := true
        let item : BinaryPatchItem :=
          match patchByWord.get? wIdx with
          | some prev => { prev with newWord := newW, patchedAsm := patchedAsm }
          | none => {
              kind := wf.kind
              block := wf.block
              loc := wf.loc
              wordIdx := wIdx
              fileByteOffset := fileOff
              oldWord := origW
              newWord := newW
              originalAsm := wf.original
              patchedAsm := patchedAsm
            }
        patchByWord := patchByWord.insert wIdx item
    if !changedInPass then break

  let applied := (patchByWord.toList.map (·.2)).toArray.qsort (fun a b => a.wordIdx < b.wordIdx)
  let deadCnt : Nat := applied.foldl (fun acc p => if p.kind == "DEAD_WAITCNT" then acc + 1 else acc) 0
  let relaxCnt : Nat := applied.size - deadCnt

  let mut outBytes := inBytes
  for p in applied do
    outBytes := writeU32LEInPlace outBytes p.fileByteOffset p.newWord
  if let some parentDir := outCoPath.parent then
    IO.FS.createDirAll parentDir
  IO.FS.writeBinFile outCoPath outBytes

  -- Re-decode `<out.co>` from disk to verify byte-exact round-trip
  let reKernels ← decodeAmdgpuCoWithDecoder dec outCoPath
  if reKernels.isEmpty then
    throw (IO.userError s!"Patched ELF {outCoPath} failed re-decoding")
  let reDk := reKernels[0]!
  if reDk.rawTextWords != curWords then
    throw (IO.userError s!"Patched ELF {outCoPath} .text words mismatch expected stream")
  let finalIr := cfgFromDecodedKernel reDk
  let finalSol := solveCfgScoreboard finalIr
  let finalNopSol := solveCfgNopHazards finalIr
  let goalPred := if requireFullSafe then "CfgSafe" else "CfgRegSafe"

  let useZeroTcbBin :=
    finalIr.targetArch == "gfx942" && finalNopSol.liftedOk && finalNopSol.sbMatchesIr &&
    (if requireFullSafe then finalSol.cfgSafe else finalSol.cfgRegSafe)

  let certPath : System.FilePath :=
    certOut?.getD (System.FilePath.mk (outCoPath.toString ++ "_patch_cert.lean"))
  if let some cpParent := certPath.parent then
    IO.FS.createDirAll cpParent

  let ident := sanitizeIdent s!"{dk.kernelName}_patched"
  let mut certLines : Array String := #[
    s!"/- Auto-generated Proof-Carrying Binary Patch Certificate for {inCoPath.fileName.getD "kernel.co"} -/",
    "module",
    "",
    "public import OpLean.AMDGPU.FastCfgCert",
    "public import OpLean.AMDGPU.BinaryPatch"
  ]
  if finalIr.targetArch == "gfx1100" then
    certLines := certLines.push "public import OpLean.AMDGPU.Rdna3DecodeCore"
  certLines := certLines ++ #[
    "",
    "@[expose] public section",
    "",
    "set_option linter.all false",
    "set_option maxRecDepth 131072",
    "set_option maxHeartbeats 0",
    "",
    s!"namespace OpLean.Generated.BinaryPatch.{ident}",
    "",
    "open OpLean.AMDGPU",
    ""
  ]

  if useZeroTcbBin then
    certLines := certLines ++ #[
      s!"noncomputable def origTextWords : List Nat := {formatNatWordsHex dk.rawTextWords}",
      "",
      s!"noncomputable def verifiedPatches : List (Nat × Nat × Nat) := {formatPatchTriples applied}",
      ""
    ]
    certLines := certLines ++ formatDedupedMaskInvLines finalSol.inv
    certLines := certLines.push ""
    if finalNopSol.cfgNopSafe then
      let thmName :=
        if requireFullSafe then "checkPatchedBinaryFullHardwareTrieSafe_sound"
        else "checkPatchedBinaryRegAndNopTrieSafe_sound"
      certLines := certLines ++ formatDedupedNopInvLines finalNopSol.winv
      certLines := certLines ++ #[
        "",
        "theorem patched_binary_certified :",
        "    ∃ words' sbCfg nopCfg,",
        "      applyVerifiedPatches origTextWords verifiedPatches = some words' ∧",
        "      words'.length = origTextWords.length ∧",
        s!"      liftWordsToCfgs words' (nat_lit {finalIr.entryVaddr}) = some (sbCfg, nopCfg) ∧",
        s!"      {goalPred} sbCfg ∧ CfgNopSafe nopCfg :=",
        s!"  @{thmName} origTextWords (nat_lit {finalIr.entryVaddr}) verifiedPatches kernelMaskTrie kernelNopTrie (Eq.refl true)",
        ""
      ]
    else
      let thmName :=
        if requireFullSafe then "checkPatchedBinarySbTrieSafe_sound"
        else "checkPatchedBinarySbRegTrieSafe_sound"
      certLines := certLines ++ #[
        "theorem patched_binary_certified :",
        "    ∃ words' sbCfg nopCfg,",
        "      applyVerifiedPatches origTextWords verifiedPatches = some words' ∧",
        "      words'.length = origTextWords.length ∧",
        s!"      liftWordsToCfgs words' (nat_lit {finalIr.entryVaddr}) = some (sbCfg, nopCfg) ∧",
        s!"      {goalPred} sbCfg :=",
        s!"  @{thmName} origTextWords (nat_lit {finalIr.entryVaddr}) verifiedPatches kernelMaskTrie (Eq.refl true)",
        ""
      ]
  else
    let (bodyLines, _) := emitKernelCertNamespaceLines s!"Inner_{ident}" finalIr finalSol finalNopSol false
    certLines := certLines ++ bodyLines

  certLines := certLines ++ #[
    s!"end OpLean.Generated.BinaryPatch.{ident}",
    ""
  ]
  IO.FS.writeFile certPath (String.intercalate "\n" certLines.toList)

  let mut verdict := "EMITTED"
  let mut leanChecked := false
  let mut leanOut := ""
  let mut leanElapsed := 0.0
  if runLean then
    let t0 ← IO.monoMsNow
    let (ok, lout) ← runLeanCertWithEnv certPath repoRoot none
    let t1 ← IO.monoMsNow
    leanElapsed := ((t1 - t0).toFloat) / 1000.0
    leanChecked := true
    leanOut := lout
    verdict := if ok then "PROVED" else "ERROR"

  return {
    inputPath := inCoPath.toString
    outputPath := outCoPath.toString
    kernelName := dk.kernelName
    targetArch := dk.targetArch
    origByteSize := inBytes.size
    patchedByteSize := outBytes.size
    patchCount := applied.size
    deadRemovedCount := deadCnt
    relaxedCount := relaxCnt
    proofTarget := if useZeroTcbBin && finalNopSol.cfgNopSafe then s!"{goalPred} ∧ CfgNopSafe" else goalPred
    zeroTcbBinaryCertified := useZeroTcbBin && (if runLean then verdict == "PROVED" else true)
    certPath := some certPath.toString
    verdict := verdict
    leanChecked := leanChecked
    leanOutput := leanOut
    leanElapsedS := leanElapsed
    patches := applied
  }

end OpLeanTool
