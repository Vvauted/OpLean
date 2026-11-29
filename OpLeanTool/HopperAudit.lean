/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

import Lean.Data.Json
import Std.Data.HashMap
import OpLean.AMDGPU.FastCfgCert
import OpLean.Sync.HopperCfg
import OpLeanTool.Common

namespace OpLeanTool

open OpLean.AMDGPU
open OpLean.Sync

-- ---------------------------------------------------------------------------
-- 1. Hopper SM90 / Blackwell SM100 Pipeline IR & Diagnostics
-- ---------------------------------------------------------------------------

structure HopperDecodedOp where
  line : Nat
  rawText : String
  op : HopperInstr
  deriving Repr, Inhabited

structure HopperIrBlock where
  idx : Nat
  label : String
  startLine : Nat
  ops : Array HopperDecodedOp := #[]
  succs : Array Nat := #[]
  deriving Repr, Inhabited

structure HopperKernelIR where
  sourcePath : System.FilePath
  sourceKind : String          -- "ptx" or "cuda_cute"
  kernelName : String
  targetArch : String          -- "sm_90a" or "sm_100a"
  blocks : Array HopperIrBlock
  loopHeaders : Array Nat
  backEdges : Array (Nat × Nat)
  wgmmaCount : Nat
  waitGroupCount : Nat
  tmaMbarrierCount : Nat
  accGroupNames : Array String
  deriving Inhabited

def HopperKernelIR.toHopperCfg (ir : HopperKernelIR) : HopperCfg :=
  ir.blocks.toList.map fun b =>
    { ops := b.ops.toList.map (·.op), succs := b.succs.toList }

structure HopperHazardFinding where
  block : Nat
  label : String
  line : Nat
  code : String
  rawText : String
  pathBlocks : Array Nat
  lastInstrCount : Nat
  witnessVerified : Bool
  message : String
  deriving Repr, Inhabited

structure HopperSolveResult where
  inv : Array HopperState
  reachable : Array Bool
  cfgSafe : Bool
  hazards : Array HopperHazardFinding
  deriving Inhabited

-- ---------------------------------------------------------------------------
-- 2. Back-Edge Detection & Fixpoint Solver over `HopperState`
-- ---------------------------------------------------------------------------

private def computeHopperBackEdges (blocks : Array HopperIrBlock) :
    Array (Nat × Nat) × Array Nat := Id.run do
  if blocks.isEmpty then return (#[], #[])
  let n := blocks.size
  let mut color : Array Nat := Array.replicate n 0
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
    if !headers.contains v then headers := headers.push v
  return (backEdges, headers.qsort (· < ·))

private def boundHopperState (st : HopperState) : HopperState :=
  let (trimWgmma, trimWgmmaOv) :=
    if st.wgmmaQueue.length ≤ 8 then (st.wgmmaQueue, st.wgmmaOverflow)
    else
      let hd := st.wgmmaQueue.take 8
      let tl := st.wgmmaQueue.drop 8
      let merged := tl.foldl wgmmaSlotJoin st.wgmmaOverflow
      (hd, merged)
  let trimCp :=
    if st.cpQueue.length ≤ 8 then st.cpQueue
    else
      let hd := st.cpQueue.take 7
      let tl := st.cpQueue.drop 7
      let merged := tl.foldl (· ||| ·) 0
      hd ++ [merged]
  { st with wgmmaQueue := trimWgmma, wgmmaOverflow := trimWgmmaOv, cpQueue := trimCp }

private def hopperJoinBounded (a b : HopperState) : HopperState := Id.run do
  let mut ov := wgmmaSlotJoin a.wgmmaOverflow b.wgmmaOverflow
  let n := max a.wgmmaQueue.length b.wgmmaQueue.length
  let aArr := a.wgmmaQueue.toArray
  let bArr := b.wgmmaQueue.toArray
  let mut frontList : Array HopperWgmmaSlot := #[]
  for i in List.range n do
    let sa := if i < aArr.size then aArr[i]! else a.wgmmaOverflow
    let sb := if i < bArr.size then bArr[i]! else b.wgmmaOverflow
    let joined := wgmmaSlotJoin sa sb
    if i < 8 then
      frontList := frontList.push joined
    else
      ov := wgmmaSlotJoin ov joined
  return boundHopperState {
    needsFence := a.needsFence || b.needsFence
    uncommitted := wgmmaSlotJoin a.uncommitted b.uncommitted
    wgmmaQueue := frontList.toList
    wgmmaOverflow := ov
    tmaPendingMask := a.tmaPendingMask ||| b.tmaPendingMask
    cpUncommitted := a.cpUncommitted ||| b.cpUncommitted
    cpQueue := natQueueJoin a.cpQueue b.cpQueue
  }

private def shortestHopperPath (blocks : Array HopperIrBlock) (targetIdx : Nat) : Array Nat := Id.run do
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

private def bfsHopperWitness (cfg : HopperCfg) (blocks : Array HopperIrBlock)
    (targetBlk _targetInsIdx : Nat) : Array Nat × Bool := Id.run do
  let naive := shortestHopperPath blocks targetBlk
  if checkHopperFailWitness cfg (HopperFailWitness.mk naive.toList) then
    return (naive, true)
  -- Bounded BFS up to depth 16 over paths (unrolling 1 loop iteration when needed)
  let n := blocks.size
  let mut queue : Array (Array Nat × HopperState) := #[(#[0], emptyHopperState)]
  let mut head := 0
  while head < queue.size && queue.size < 512 do
    let (path, st) := queue[head]!
    head := head + 1
    let curBlk := path.back!
    if curBlk == targetBlk then
      if checkHopperFailWitness cfg (HopperFailWitness.mk path.toList) then
        return (path, true)
    if path.size < 14 && curBlk < n then
      let bOps := blocks[curBlk]!.ops.toList.map (·.op)
      if let some stAfter := hopperExecBlockSafe st bOps then
        for v in blocks[curBlk]!.succs do
          if v < n then
            queue := queue.push (path.push v, stAfter)
  return (naive, false)

private def diagnoseHopperHazard (st : HopperState) (op : HopperInstr) : String × String :=
  match op with
  | .wgmmaIssue _ smemStage =>
      if st.needsFence then
        ("HOPPER_MISSING_WGMMA_FENCE",
         "SIMT register access to WGMMA accumulator not followed by `wgmma.fence.sync.aligned` / `warpgroup_arrive()` before `wgmma.mma_async`")
      else
        ("HOPPER_UNWAITED_TMA_SMEM",
         s!"`wgmma.mma_async` reads shared-memory stage mask 0x{toHex smemStage} while TMA / `cp.async` fill is still pending (`mbarrier` wait missing)")
  | .simtAlu rAcc wAcc =>
      ("HOPPER_WGMMA_ACCUM_RACE",
       s!"SIMT instruction accesses accumulator mask 0x{toHex (rAcc ||| wAcc)} while asynchronous WGMMA/UMMA group is still uncommitted or in flight (`wgmma.wait_group` insufficient)")
  | .tmaLoad sm | .cpAsyncLoad sm | .smemWrite sm =>
      ("HOPPER_WGMMA_SMEM_WAR_RACE",
       s!"Shared-memory stage mask 0x{toHex sm} overwritten while an in-flight WGMMA group is still reading descriptors from that stage")
  | .smemRead sm =>
      ("HOPPER_SMEM_RAW_RACE",
       s!"SIMT `ld.shared` reads stage mask 0x{toHex sm} before pending TMA / `cp.async` fill completes")
  | _ => ("HOPPER_ASYNC_HAZARD", "Asynchronous Hopper warpgroup pipeline hazard")

def solveHopperCfg (ir : HopperKernelIR) : HopperSolveResult := Id.run do
  let n := ir.blocks.size
  if n == 0 then
    return { inv := #[], reachable := #[], cfgSafe := true, hazards := #[] }
  let mut inv : Array HopperState := Array.replicate n emptyHopperState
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
    for dop in ir.blocks[bIdx]!.ops do
      cur := absStepHopperNext cur dop.op
    cur := boundHopperState cur
    for sIdx in ir.blocks[bIdx]!.succs do
      if sIdx < n then
        if !reachable[sIdx]! then
          reachable := reachable.set! sIdx true
          inv := inv.set! sIdx cur
          work := work.push sIdx
          inQ := inQ.set! sIdx true
        else if !(hopperStateLe cur inv[sIdx]!) then
          inv := inv.modify sIdx fun prev => hopperJoinBounded prev cur
          if !inQ[sIdx]! then
            work := work.push sIdx
            inQ := inQ.set! sIdx true

  let hCfg := ir.toHopperCfg
  let mut hazards : Array HopperHazardFinding := #[]
  for bIdx in List.range n do
    if !reachable[bIdx]! then continue
    let blk := ir.blocks[bIdx]!
    let mut cur := inv[bIdx]!
    for insIdx in List.range blk.ops.size do
      let dop := blk.ops[insIdx]!
      if !(stepHopperSafe cur dop.op) then
        let (code, desc) := diagnoseHopperHazard cur dop.op
        let (path, wVer) := bfsHopperWitness hCfg ir.blocks bIdx insIdx
        let pathStr := "[" ++ String.intercalate ", " (path.toList.map toString) ++ "]"
        hazards := hazards.push {
          block := bIdx
          label := blk.label
          line := dop.line
          code := code
          rawText := dop.rawText
          pathBlocks := path
          lastInstrCount := insIdx + 1
          witnessVerified := wVer
          message := s!"{desc} at line {dop.line} (`{dop.rawText}`) via block path {pathStr}."
        }
      cur := absStepHopperNext cur dop.op

  return {
    inv := inv
    reachable := reachable
    cfgSafe := hazards.isEmpty
    hazards := hazards
  }

-- ---------------------------------------------------------------------------
-- 3. Multi-Block PTX (`sm_90a` / `sm_100a`) & CuTe C++ Pipeline Parsers
-- ---------------------------------------------------------------------------

private def extractDigitsAfter (s pre : String) : Option Nat :=
  match splitOnce? s pre with
  | none => none
  | some (_, rhs) =>
      let digs := String.ofList (rhs.toList.takeWhile Char.isDigit)
      if digs.isEmpty then none else digs.toNat?

private def extractTemplateInt? (s fn : String) : Option Int :=
  match splitOnce? s fn with
  | none => none
  | some (_, rhs) =>
      match splitOnce? rhs "<" with
      | none => none
      | some (_, inside) =>
          match splitOnce? inside ">" with
          | none => none
          | some (argStr, _) =>
              let parts := argStr.splitOn ","
              let lastPart := trimStr (parts.getLastD "")
              -- Strip C++ block comments like `/*wg_wait=*/-1`
              let cleaned :=
                match splitOnce? lastPart "*/" with
                | some (_, afterC) => trimStr afterC
                | none => lastPart
              parseIntLit? cleaned

private def splitTopLevelCommas (s : String) : Array String := Id.run do
  let mut out : Array String := #[]
  let mut cur : List Char := []
  let mut depth : Int := 0
  for c in s.toList do
    if c == '(' || c == '[' || c == '{' then
      depth := depth + 1
      cur := cur ++ [c]
    else if c == ')' || c == ']' || c == '}' then
      if depth > 0 then depth := depth - 1
      cur := cur ++ [c]
    else if c == ',' && depth == 0 then
      out := out.push (trimStr (String.ofList cur))
      cur := []
    else
      cur := cur ++ [c]
  let tail := trimStr (String.ofList cur)
  if !tail.isEmpty then out := out.push tail
  return out

private def extractCallArgs? (s fn : String) : Option (Array String) :=
  match splitOnce? s fn with
  | none => none
  | some (_, rhs0) =>
      let rhs :=
        if rhs0.startsWith "<" then
          -- Find matching closing `>` for template arguments (ignoring `>=` / `->`)
          Id.run do
            let cs := rhs0.toList
            let mut tdepth : Int := 0
            let mut idx := 0
            for c in cs do
              idx := idx + 1
              if c == '<' then tdepth := tdepth + 1
              else if c == '>' then
                tdepth := tdepth - 1
                if tdepth == 0 then
                  return String.ofList (cs.drop idx)
            return rhs0
        else rhs0
      match splitOnce? rhs "(" with
      | none => none
      | some (_, body0) =>
          let callBody :=
            match splitOnce? body0 ";" with
            | some (cp, _) => cp
            | none => body0
          let inner := if callBody.endsWith ")" then dropEndStr callBody 1 else callBody
          some (splitTopLevelCommas inner)

private def parsePtxHopperKernel (ptxPath : System.FilePath) (rawText : String) : HopperKernelIR := Id.run do
  let cleaned := stripCBlockComments rawText
  let lines := cleaned.splitOn "\n"
  let mut kernelName := ptxPath.fileStem.getD "hopper_kernel"
  let mut targetArch := "sm_90a"
  let mut accRegToBit : Std.HashMap String Nat := Std.HashMap.emptyWithCapacity 16
  let mut accGroupNames : Array String := #[]
  let mut smemSymToBit : Std.HashMap String Nat := Std.HashMap.emptyWithCapacity 8

  let getSmemMask (line : String) (stRef : Std.HashMap String Nat) : Nat × Std.HashMap String Nat := Id.run do
    -- Extract stage index `[... + N]` or symbol `[sym_stageK]`
    if let some stg := extractDigitsAfter line "_stage" <|> extractDigitsAfter line "stage_" <|> extractDigitsAfter line "+ " then
      let b := stg % 8
      return (1 <<< b, stRef)
    if let some (_, afterBrk) := splitOnce? line "[" then
      if let some (inside, _) := splitOnce? afterBrk "]" then
        let base := trimStr ((inside.splitOn "+")[0]?.getD inside)
        if !base.isEmpty then
          match stRef.get? base with
          | some b => return (1 <<< b, stRef)
          | none =>
              let b := stRef.size % 8
              return (1 <<< b, stRef.insert base b)
    return (1, stRef)

  -- Collect items: labels, branches, and HopperInstr ops
  let mut rawItems : Array (Bool × String × Nat × Option HopperInstr × Option (Bool × String) × Bool) := #[]
  -- tuple: (isLabel, labelOrText, lineNo, op?, branch?(isCond, target), isRet)

  for idx in List.range lines.length do
    let lineNo := idx + 1
    let ln0 := (stripLineComment lines[idx]! "//").1
    let ln := trimStr ln0
    if ln.isEmpty then continue
    if ln.startsWith ".target" then
      let toks := (ln.splitOn " ").filter (!·.isEmpty)
      if toks.length ≥ 2 then targetArch := toks[1]!
      continue
    if ln.startsWith ".visible .entry" || ln.startsWith ".entry" then
      if let some (_, afterE) := splitOnce? ln ".entry" then
        let nm := trimStr ((afterE.splitOn "(")[0]?.getD afterE)
        if !nm.isEmpty then kernelName := nm
      continue
    if ln.endsWith ":" && !(ln.contains " ") then
      let lbl := dropEndStr ln 1
      rawItems := rawItems.push (true, lbl, lineNo, none, none, false)
      continue

    let semiClean := if ln.endsWith ";" then trimStr (dropEndStr ln 1) else ln
    if semiClean == "ret" || semiClean == "exit" then
      rawItems := rawItems.push (false, ln, lineNo, none, none, true)
      continue

    -- Predicated or unconditional branch
    if semiClean.startsWith "@" && (semiClean.contains " bra ") then
      if let some (_, tgtRaw) := splitOnce? semiClean " bra " then
        let tgt := trimStr ((tgtRaw.replace ".uni" "").trimAscii.toString)
        rawItems := rawItems.push (false, ln, lineNo, none, some (true, tgt), false)
        continue
    if semiClean.startsWith "bra " || semiClean.startsWith "bra.uni " then
      let toks := (semiClean.splitOn " ").filter (!·.isEmpty)
      if let some tgt := toks.getLast? then
        rawItems := rawItems.push (false, ln, lineNo, none, some (false, tgt), false)
        continue

    -- Hopper / Blackwell async instructions
    if semiClean.startsWith "wgmma.fence" || semiClean.startsWith "tcgen05.fence" then
      rawItems := rawItems.push (false, ln, lineNo, some .wgmmaFence, none, false)
    else if semiClean.startsWith "wgmma.commit_group" || semiClean.startsWith "tcgen05.commit" then
      rawItems := rawItems.push (false, ln, lineNo, some .wgmmaCommit, none, false)
    else if semiClean.startsWith "wgmma.wait_group" then
      let toks := (semiClean.splitOn " ").filter (!·.isEmpty)
      let nKeep := (toks.getLast?.bind (·.toNat?)).getD 0
      rawItems := rawItems.push (false, ln, lineNo, some (.wgmmaWait nKeep), none, false)
    else if semiClean.startsWith "tcgen05.wait" then
      rawItems := rawItems.push (false, ln, lineNo, some (.wgmmaWait 0), none, false)
    else if semiClean.startsWith "wgmma.mma_async" || semiClean.startsWith "tcgen05.mma" then
      -- Parse `{reg0, ...}` accumulator group and shared descriptor stage
      let grpKey :=
        match splitOnce? semiClean "{" with
        | some (_, afterBrace) =>
            match splitOnce? afterBrace "}" with
            | some (inside, _) => trimStr ((inside.splitOn ",")[0]?.getD inside)
            | none => "acc0"
        | none =>
            match splitOnce? semiClean "[" with
            | some (_, afterBrk) => trimStr ((afterBrk.splitOn "]")[0]?.getD "tmem0")
            | none => "acc0"
      let accBit ← do
        match accRegToBit.get? grpKey with
        | some b => pure b
        | none =>
            let b := accGroupNames.size
            accGroupNames := accGroupNames.push grpKey
            -- Also map consecutive registers in `{ %f0, %f1, ... }` to the same group bit
            if let some (_, ab) := splitOnce? semiClean "{" then
              if let some (insBrace, _) := splitOnce? ab "}" then
                for rTok in insBrace.splitOn "," do
                  let rt := trimStr rTok
                  if !rt.isEmpty then accRegToBit := accRegToBit.insert rt b
            accRegToBit := accRegToBit.insert grpKey b
            pure b
      let smMask :=
        if let some stg := extractDigitsAfter semiClean "desc_s" <|> extractDigitsAfter semiClean "stage" then
          1 <<< (stg % 8)
        else 1
      rawItems := rawItems.push (false, ln, lineNo, some (.wgmmaIssue (1 <<< accBit) smMask), none, false)
    else if semiClean.startsWith "cp.async.bulk" then
      let (sm, m') := getSmemMask semiClean smemSymToBit
      smemSymToBit := m'
      rawItems := rawItems.push (false, ln, lineNo, some (.tmaLoad sm), none, false)
    else if semiClean.startsWith "mbarrier.try_wait" || semiClean.startsWith "mbarrier.test_wait" ||
            semiClean.startsWith "mbarrier.wait" then
      let (sm, m') := getSmemMask semiClean smemSymToBit
      smemSymToBit := m'
      let badConst := semiClean.endsWith ", 0" || semiClean.endsWith ", 1"
      rawItems := rawItems.push (false, ln, lineNo, some (.mbarrierWait sm badConst), none, false)
    else if semiClean.startsWith "cp.async.commit_group" then
      rawItems := rawItems.push (false, ln, lineNo, some .cpAsyncCommit, none, false)
    else if semiClean.startsWith "cp.async.wait_all" then
      rawItems := rawItems.push (false, ln, lineNo, some (.cpAsyncWait 0), none, false)
    else if semiClean.startsWith "cp.async.wait_group" then
      let toks := (semiClean.splitOn " ").filter (!·.isEmpty)
      let nKeep := (toks.getLast?.bind (·.toNat?)).getD 0
      rawItems := rawItems.push (false, ln, lineNo, some (.cpAsyncWait nKeep), none, false)
    else if semiClean.startsWith "cp.async." then
      let (sm, m') := getSmemMask semiClean smemSymToBit
      smemSymToBit := m'
      rawItems := rawItems.push (false, ln, lineNo, some (.cpAsyncLoad sm), none, false)
    else if semiClean.startsWith "bar.sync" || semiClean.startsWith "barrier.cluster.wait" then
      rawItems := rawItems.push (false, ln, lineNo, some .ctaBarrier, none, false)
    else if semiClean.startsWith "ld.shared" then
      let (sm, m') := getSmemMask semiClean smemSymToBit
      smemSymToBit := m'
      rawItems := rawItems.push (false, ln, lineNo, some (.smemRead sm), none, false)
    else if semiClean.startsWith "st.shared" then
      let (sm, m') := getSmemMask semiClean smemSymToBit
      smemSymToBit := m'
      -- Also check if storing from an accumulator register!
      let mut rMask := 0
      for (regNm, bit) in accRegToBit.toList do
        if semiClean.contains regNm then rMask := rMask ||| (1 <<< bit)
      if rMask != 0 then
        rawItems := rawItems.push (false, ln, lineNo, some (.simtAlu rMask 0), none, false)
      rawItems := rawItems.push (false, ln, lineNo, some (.smemWrite sm), none, false)
    else if semiClean.startsWith "tcgen05.ld" then
      let mut rMask := 0
      for (regNm, bit) in accRegToBit.toList do
        if semiClean.contains regNm then rMask := rMask ||| (1 <<< bit)
      if rMask == 0 && !accGroupNames.isEmpty then rMask := 1
      rawItems := rawItems.push (false, ln, lineNo, some (.simtAlu rMask 0), none, false)
    else if !semiClean.startsWith "." && !semiClean.startsWith "{" && !semiClean.startsWith "}" then
      -- Check if SIMT instruction reads or writes any tracked WGMMA accumulator register
      let parts := (semiClean.splitOn ",").map trimStr
      let mut rMask := 0
      let mut wMask := 0
      let isStore := semiClean.startsWith "st."
      for pIdx in List.range parts.length do
        let tok := parts[pIdx]!
        for (regNm, bit) in accRegToBit.toList do
          if tok.contains regNm then
            if !isStore && pIdx == 0 then wMask := wMask ||| (1 <<< bit)
            else rMask := rMask ||| (1 <<< bit)
      if rMask != 0 || wMask != 0 then
        rawItems := rawItems.push (false, ln, lineNo, some (.simtAlu rMask wMask), none, false)

  -- Partition `rawItems` into basic blocks
  let mut blocks : Array HopperIrBlock := #[]
  let mut labelToBlk : Std.HashMap String Nat := Std.HashMap.emptyWithCapacity 16
  let mut pendingBr : Array (Nat × Option (Bool × String) × Bool) := #[]
  let mut curLbl := "BB_entry"
  let mut curStart := 1
  let mut curOps : Array HopperDecodedOp := #[]

  let flushBlock (lbl : String) (sLine : Nat) (ops : Array HopperDecodedOp)
      (br? : Option (Bool × String)) (isRet : Bool)
      (blks : Array HopperIrBlock) (lmap : Std.HashMap String Nat)
      (pbr : Array (Nat × Option (Bool × String) × Bool)) :
      Array HopperIrBlock × Std.HashMap String Nat × Array (Nat × Option (Bool × String) × Bool) :=
    let idx := blks.size
    let b : HopperIrBlock := { idx := idx, label := lbl, startLine := sLine, ops := ops, succs := #[] }
    (blks.push b, lmap.insert lbl idx, pbr.push (idx, br?, isRet))

  for (isLbl, txt, lno, op?, br?, isRet) in rawItems do
    if isLbl then
      if !curOps.isEmpty || blocks.isEmpty && curLbl != "BB_entry" then
        let (b', m', p') := flushBlock curLbl curStart curOps none false blocks labelToBlk pendingBr
        blocks := b'; labelToBlk := m'; pendingBr := p'
        curOps := #[]
      curLbl := txt
      curStart := lno
    else if br?.isSome || isRet then
      let (b', m', p') := flushBlock curLbl curStart curOps br? isRet blocks labelToBlk pendingBr
      blocks := b'; labelToBlk := m'; pendingBr := p'
      curOps := #[]
      curLbl := s!"BB_{blocks.size}_L{lno}"
      curStart := lno + 1
    else if let some op := op? then
      if curOps.isEmpty && blocks.isEmpty then curStart := lno
      curOps := curOps.push { line := lno, rawText := txt, op := op }

  if !curOps.isEmpty || blocks.isEmpty then
    let (b', m', p') := flushBlock curLbl curStart curOps none true blocks labelToBlk pendingBr
    blocks := b'; labelToBlk := m'; pendingBr := p'

  for (bIdx, br?, isRet) in pendingBr do
    if isRet then
      blocks := blocks.modify bIdx fun b => { b with succs := #[] }
    else
      match br? with
      | none =>
          let nxt := if bIdx + 1 < blocks.size then #[bIdx + 1] else #[]
          blocks := blocks.modify bIdx fun b => { b with succs := nxt }
      | some (isCond, tgt) =>
          let mut ss : Array Nat := #[]
          if let some tIdx := labelToBlk.get? tgt then ss := ss.push tIdx
          if isCond && bIdx + 1 < blocks.size && !(ss.contains (bIdx + 1)) then
            ss := ss.push (bIdx + 1)
          blocks := blocks.modify bIdx fun b => { b with succs := ss }

  let (backEdges, loopHeaders) := computeHopperBackEdges blocks
  let mut wCnt := 0; let mut wgCnt := 0; let mut tmaCnt := 0
  for b in blocks do
    for dop in b.ops do
      match dop.op with
      | .wgmmaIssue _ _ => wCnt := wCnt + 1
      | .wgmmaWait _ => wgCnt := wgCnt + 1
      | .tmaLoad _ | .mbarrierWait _ _ => tmaCnt := tmaCnt + 1
      | _ => pure ()

  return {
    sourcePath := ptxPath
    sourceKind := "ptx"
    kernelName := kernelName
    targetArch := targetArch
    blocks := blocks
    loopHeaders := loopHeaders
    backEdges := backEdges
    wgmmaCount := wCnt
    waitGroupCount := wgCnt
    tmaMbarrierCount := tmaCnt
    accGroupNames := accGroupNames
  }

/-- Determine whether a C++/CUDA file contains Hopper SM90 (`wgmma`) or Blackwell SM100 (`tcgen05`/`umma`)
asynchronous warpgroup Tensor Core pipelines. -/
def isHopperCudaPipelineText (rawText : String) : Bool :=
  (rawText.contains "warpgroup_arrive" || rawText.contains "wgmma" ||
   rawText.contains "warpgroup_wait" || rawText.contains "tcgen05" ||
   rawText.contains "mma_t::fma" || rawText.contains "utcmma_") &&
  (rawText.contains "warpgroup_wait" || rawText.contains "wgmma.wait_group" ||
   rawText.contains "warpgroup_commit_batch" || rawText.contains "tmem_full_barrier" ||
   rawText.contains "tcgen05.mma" || rawText.contains "umma_arrive")

private def isIdentChar (c : Char) : Bool :=
  c.isAlphanum || c == '_'

private def containsIdentWord (line ident : String) : Bool := Id.run do
  if ident.isEmpty then return false
  let parts := line.splitOn ident
  if parts.length ≤ 1 then return false
  for i in List.range (parts.length - 1) do
    let pre := parts[i]!
    let post := parts[i + 1]!
    let prevOk := match pre.toList.getLast? with | some c => !isIdentChar c | none => true
    let nextOk := match post.toList.head? with | some c => !isIdentChar c | none => true
    if prevOk && nextOk then return true
  return false

private def parseCudaCuteHopperKernel (srcPath : System.FilePath) (rawText : String) : HopperKernelIR := Id.run do
  let cleaned := stripCBlockComments rawText
  let lines := cleaned.splitOn "\n"
  let stem := srcPath.fileStem.getD "hopper_cute_kernel"
  let isSm100 := rawText.contains "tcgen05" || rawText.contains "SM100_MMA" || stem.contains "sm100"
  let targetArch := if isSm100 then "sm_100a" else "sm_90a"

  let mut accMap : Std.HashMap String Nat := Std.HashMap.emptyWithCapacity 8
  let mut accNames : Array String := #[]

  -- Segment into `prologue` (0), `mainloop` (1, cyclic self-loop + exit), `epilogue` (2)
  let mut phaseIdx : Nat := 0 -- 0=pre-loop, 1=in-mainloop, 2=post-loop
  let mut loopBraceDepth : Int := 0
  let mut curBraceDepth : Int := 0
  let mut inProducerOnlyBranch := false
  let mut prodBranchDepth : Int := 0

  let mut preOps : Array HopperDecodedOp := #[]
  let mut loopOps : Array HopperDecodedOp := #[]
  let mut postOps : Array HopperDecodedOp := #[]
  let mut loopStartLine : Nat := 1

  let getAccBit (nmRaw : String) (m : Std.HashMap String Nat) (arr : Array String) :
      Nat × Std.HashMap String Nat × Array String :=
    let nm := trimStr ((nmRaw.splitOn "(")[0]?.getD nmRaw |>.splitOn "[" |>.headD nmRaw)
    let cleanNm := if nm.isEmpty then "accum" else nm
    match m.get? cleanNm with
    | some b => (b, m, arr)
    | none =>
        let b := arr.size
        (b, m.insert cleanNm b, arr.push cleanNm)

  for idx in List.range lines.length do
    let lineNo := idx + 1
    let ln := trimStr (stripLineComment lines[idx]! "//").1
    if ln.isEmpty then continue

    let openBraces : Int := Int.ofNat (ln.toList.filter (· == '{')).length
    let closeBraces : Int := Int.ofNat (ln.toList.filter (· == '}')).length

    -- Detect TMA-only producer warp role (`if (warp_idx == 0 and cute::elect_one_sync())` / `is_producer`)
    if !inProducerOnlyBranch &&
       ((ln.contains "warp_idx == 0" && ln.contains "elect_one_sync") ||
        ln.contains "// TMA load warp") then
      inProducerOnlyBranch := true
      prodBranchDepth := curBraceDepth + openBraces - closeBraces
      curBraceDepth := curBraceDepth + openBraces - closeBraces
      continue

    if inProducerOnlyBranch then
      let nextDepth := curBraceDepth + openBraces - closeBraces
      if nextDepth < prodBranchDepth || ln.contains "} else" || (ln.contains "else if" && !ln.contains "warp_idx == 0") then
        inProducerOnlyBranch := false
      else
        curBraceDepth := nextDepth
        continue

    -- Detect outer mainloop (`for (... k_block ...)` or `for (; n_block ...)` or `auto fwd_step =`)
    if phaseIdx == 0 &&
       ((ln.startsWith "for" && (ln.contains "k_block" || ln.contains "n_block" || ln.contains "iter")) ||
        ln.contains "auto fwd_step =") then
      phaseIdx := 1
      loopStartLine := lineNo
      loopBraceDepth := curBraceDepth + openBraces - closeBraces

    let pushOp (op : HopperInstr) (p : Nat) (a0 a1 a2 : Array HopperDecodedOp) :
        Array HopperDecodedOp × Array HopperDecodedOp × Array HopperDecodedOp :=
      let dop : HopperDecodedOp := { line := lineNo, rawText := ln, op := op }
      if p == 0 then (a0.push dop, a1, a2)
      else if p == 1 then (a0, a1.push dop, a2)
      else (a0, a1, a2.push dop)

    -- 1. Barriers / TMA waits
    if (ln.contains "full_barriers" && ln.contains "wait(") ||
       (ln.contains "bar_kv_ready" && ln.contains "wait(") ||
       ln.contains "consumer_wait(" || ln.contains "mbarrier_wait(" then
      let stg :=
        if ln.contains "pipeline_v" then 2
        else 1
      let (p0, p1, p2) := pushOp (.mbarrierWait stg false) phaseIdx preOps loopOps postOps
      preOps := p0; loopOps := p1; postOps := p2

    -- 2. Explicit WGMMA / TCGEN05 arrival fence
    if (ln.contains "warpgroup_arrive(" || ln.contains "wgmma_fence(" ||
        ln.contains "tcgen05_after_thread_sync(") &&
       !ln.startsWith "CUTLASS_DEVICE void" && !ln.startsWith "CUTE_DEVICE void" then
      let (p0, p1, p2) := pushOp .wgmmaFence phaseIdx preOps loopOps postOps
      preOps := p0; loopOps := p1; postOps := p2

    -- 3. Compound `flash::gemm<..., wg_wait>(tiled_mma, A, B, acc)` (FlashAttention-3)
    if ln.contains "flash::gemm<" then
      let wgWait : Int := (extractTemplateInt? ln "flash::gemm").getD (-1)
      let accName :=
        match extractCallArgs? ln "flash::gemm" with
        | some args => if args.size ≥ 4 then args[3]! else "tSrS"
        | none => "tSrS"
      let (abit, m', a') := getAccBit accName accMap accNames
      accMap := m'; accNames := a'
      let stg := if ln.contains "tOrV" || ln.contains "tSrV" then 2 else 1
      let (q0, q1, q2) := pushOp .wgmmaFence phaseIdx preOps loopOps postOps
      let (r0, r1, r2) := pushOp (.wgmmaIssue (1 <<< abit) stg) phaseIdx q0 q1 q2
      let (s0, s1, s2) := pushOp .wgmmaCommit phaseIdx r0 r1 r2
      preOps := s0; loopOps := s1; postOps := s2
      if wgWait ≥ 0 then
        let (t0, t1, t2) := pushOp (.wgmmaWait wgWait.toNat) phaseIdx preOps loopOps postOps
        preOps := t0; loopOps := t1; postOps := t2

    -- 4. Compound `kerutils::wgmma` / `ku::wgmma`
    else if (ln.contains "ku::wgmma(" || ln.contains "kerutils::wgmma(") then
      let accName :=
        match extractCallArgs? ln "wgmma" with
        | some args => if args.size ≥ 4 then args[3]! else "tCrC"
        | none => "tCrC"
      let (abit, m', a') := getAccBit accName accMap accNames
      accMap := m'; accNames := a'
      let (q0, q1, q2) := pushOp .wgmmaFence phaseIdx preOps loopOps postOps
      let (r0, r1, r2) := pushOp (.wgmmaIssue (1 <<< abit) 1) phaseIdx q0 q1 q2
      let (s0, s1, s2) := pushOp .wgmmaCommit phaseIdx r0 r1 r2
      preOps := s0; loopOps := s1; postOps := s2

    -- 5. Direct `WGMMA::wgmma(...)` / `cute::gemm(...)` / `mma_t::fma(...)` / `utcmma_*` / inline `wgmma.mma_async` / `tcgen05.mma`
    else if ln.contains "WGMMA::wgmma(" || ln.contains "cute::gemm(" ||
            ln.contains "mma_t::fma(" || ln.contains "utcmma_ts(" || ln.contains "utcmma_ss(" ||
            ln.contains "tcgen05.mma" || ln.contains "wgmma.mma_async" then
      let accName :=
        if ln.contains "WGMMA::wgmma(" then
          match extractCallArgs? ln "WGMMA::wgmma" with
          | some args => if args.size ≥ 3 then args[2]! else "accum"
          | none => "accum"
        else if ln.contains "cute::gemm(" then
          match extractCallArgs? ln "cute::gemm" with
          | some args => if args.size ≥ 4 then args[3]! else "tCrC"
          | none => "tCrC"
        else if ln.contains "utcmma_ts(" || ln.contains "utcmma_ss(" then "tmem_accum"
        else if ln.contains "mma_t::fma(" then "tmem_accum"
        else "accum"
      let (abit, m', a') := getAccBit accName accMap accNames
      accMap := m'; accNames := a'
      if ln.contains "tcgen05.mma" && !rawText.contains "tcgen05_after_thread_sync" then
        let (f0, f1, f2) := pushOp .wgmmaFence phaseIdx preOps loopOps postOps
        preOps := f0; loopOps := f1; postOps := f2
      let (p0, p1, p2) := pushOp (.wgmmaIssue (1 <<< abit) 1) phaseIdx preOps loopOps postOps
      preOps := p0; loopOps := p1; postOps := p2

    -- 6. Commit batch (`warpgroup_commit_batch` / `umma_arrive` / `umma_arrive_noelect`)
    if (ln.contains "warpgroup_commit_batch(" || ln.contains "wgmma_commit_group(" ||
        ln.contains "umma_arrive_noelect(" ||
        (ln.contains "umma_arrive(" && (ln.contains "tmem_full" || ln.contains "tensor_core_full")) ||
        ln.contains "empty_barrier_arrive(") &&
       !ln.startsWith "CUTLASS_DEVICE void" && !ln.startsWith "auto empty_barrier_arrive" then
      if !ln.contains "empty_barrier_arrive()" || isSm100 then
        let (p0, p1, p2) := pushOp .wgmmaCommit phaseIdx preOps loopOps postOps
        preOps := p0; loopOps := p1; postOps := p2

    -- 7. Wait group (`warpgroup_wait<N>()` / `tmem_full_barriers.wait` / `bar_qk_done.wait` / `bar_sv_done.wait`)
    if (ln.contains "warpgroup_wait<" || ln.contains "wgmma_wait_group<" ||
        (ln.contains "tmem_full_barrier" && ln.contains ".wait(") ||
        (ln.contains "tensor_core_full_barrier" && ln.contains ".wait(") ||
        (ln.contains "bar_qk_done" && ln.contains ".wait(") ||
        (ln.contains "bar_sv_done" && ln.contains ".wait(") ||
        (ln.contains "bar_p_free" && ln.contains ".wait(")) &&
       !ln.contains "wg_wait >= 0" && !ln.startsWith "//" then
      let nKeep : Nat :=
        match extractTemplateInt? ln "warpgroup_wait" <|> extractTemplateInt? ln "wgmma_wait_group" with
        | some k => if k ≥ 0 then k.toNat else 0
        | none => 0
      let (p0, p1, p2) := pushOp (.wgmmaWait nKeep) phaseIdx preOps loopOps postOps
      preOps := p0; loopOps := p1; postOps := p2

    -- 8. SIMT reads/writes of tracked accumulator fragments (`online_softmax`, `rescale_o`, `convert_type_out`, promotion)
    else if !ln.contains "warpgroup_fence_operand" && !ln.contains "partition_fragment_C" &&
            !ln.contains "flash::gemm" && !ln.contains "WGMMA::wgmma" &&
            !ln.contains "cute::gemm" && !ln.contains "clear(" &&
            !ln.startsWith "Tensor " && !ln.startsWith "float " then
      let mut rMask := 0
      for (anm, bit) in accMap.toList do
        if containsIdentWord ln anm then
          rMask := rMask ||| (1 <<< bit)
      if ln.contains "tcgen05_ld" || ln.contains "tmem_load" then
        if let some b := accMap.get? "tmem_accum" then
          rMask := rMask ||| (1 <<< b)
      if rMask != 0 then
        let wMask := if ln.contains "rescale_o" || ln.contains "online_softmax" then rMask else 0
        let (p0, p1, p2) := pushOp (.simtAlu rMask wMask) phaseIdx preOps loopOps postOps
        preOps := p0; loopOps := p1; postOps := p2

    curBraceDepth := curBraceDepth + openBraces - closeBraces
    if phaseIdx == 1 && curBraceDepth < loopBraceDepth then
      phaseIdx := 2

  -- Assemble cyclic 3-block CFG (`BB_entry -> BB_mainloop <-> BB_mainloop -> BB_epilogue`) when a loop was found
  let blocks : Array HopperIrBlock :=
    if !loopOps.isEmpty then
      #[
        { idx := 0, label := "BB_prologue", startLine := 1, ops := preOps, succs := #[1] },
        { idx := 1, label := "BB_warpgroup_mainloop", startLine := loopStartLine, ops := loopOps, succs := #[1, 2] },
        { idx := 2, label := "BB_epilogue", startLine := loopStartLine + 1, ops := postOps, succs := #[] }
      ]
    else
      #[{ idx := 0, label := "BB_body", startLine := 1, ops := preOps ++ postOps, succs := #[] }]

  let (backEdges, loopHeaders) := computeHopperBackEdges blocks
  let mut wCnt := 0; let mut wgCnt := 0; let mut tmaCnt := 0
  for b in blocks do
    for dop in b.ops do
      match dop.op with
      | .wgmmaIssue _ _ => wCnt := wCnt + 1
      | .wgmmaWait _ => wgCnt := wgCnt + 1
      | .tmaLoad _ | .mbarrierWait _ _ => tmaCnt := tmaCnt + 1
      | _ => pure ()

  return {
    sourcePath := srcPath
    sourceKind := "cuda_cute"
    kernelName := stem
    targetArch := targetArch
    blocks := blocks
    loopHeaders := loopHeaders
    backEdges := backEdges
    wgmmaCount := wCnt
    waitGroupCount := wgCnt
    tmaMbarrierCount := tmaCnt
    accGroupNames := accNames
  }

def parseHopperTarget (path : System.FilePath) : IO HopperKernelIR := do
  let raw ← IO.FS.readFile path
  let ext := (path.extension.getD "").toLower
  if ext == "ptx" then
    return parsePtxHopperKernel path raw
  else
    return parseCudaCuteHopperKernel path raw

-- ---------------------------------------------------------------------------
-- 4. Constructive Lean 4 Certificate & Refutation Emitter (`HopperCfg.lean`)
-- ---------------------------------------------------------------------------

private def hopperInstrToLean (op : HopperInstr) : String :=
  let nl (x : Nat) := s!"(nat_lit 0x{toHex x})"
  let nd (x : Nat) := s!"(nat_lit {x})"
  let bs (b : Bool) := if b then "true" else "false"
  match op with
  | .wgmmaFence => "HopperInstr.wgmmaFence"
  | .wgmmaIssue a s => s!"(HopperInstr.wgmmaIssue {nl a} {nl s})"
  | .wgmmaCommit => "HopperInstr.wgmmaCommit"
  | .wgmmaWait n => s!"(HopperInstr.wgmmaWait {nd n})"
  | .tmaLoad s => s!"(HopperInstr.tmaLoad {nl s})"
  | .mbarrierWait s c => s!"(HopperInstr.mbarrierWait {nl s} {bs c})"
  | .cpAsyncLoad s => s!"(HopperInstr.cpAsyncLoad {nl s})"
  | .cpAsyncCommit => "HopperInstr.cpAsyncCommit"
  | .cpAsyncWait n => s!"(HopperInstr.cpAsyncWait {nd n})"
  | .ctaBarrier => "HopperInstr.ctaBarrier"
  | .simtAlu r w => s!"(HopperInstr.simtAlu {nl r} {nl w})"
  | .smemRead s => s!"(HopperInstr.smemRead {nl s})"
  | .smemWrite s => s!"(HopperInstr.smemWrite {nl s})"

private def hopperSlotToLean (s : HopperWgmmaSlot) : String :=
  if s == emptyWgmmaSlot then "emptyWgmmaSlot"
  else s!"(HopperWgmmaSlot.mk (nat_lit 0x{toHex s.accMask}) (nat_lit 0x{toHex s.smemMask}))"

private def hopperStateToLean (st : HopperState) : String :=
  if st == emptyHopperState then "emptyHopperState"
  else
    let bs (b : Bool) := if b then "true" else "false"
    let wq := "[" ++ String.intercalate ", " (st.wgmmaQueue.map hopperSlotToLean) ++ "]"
    let cq := "[" ++ String.intercalate ", " (st.cpQueue.map fun x => s!"(nat_lit 0x{toHex x})") ++ "]"
    s!"(HopperState.mk {bs st.needsFence} {hopperSlotToLean st.uncommitted} {wq} {hopperSlotToLean st.wgmmaOverflow} (nat_lit 0x{toHex st.tmaPendingMask}) (nat_lit 0x{toHex st.cpUncommitted}) {cq})"

private def formatHopperPosTrie (t : PosTrie String) : String :=
  match t with
  | .leaf => "htLeaf"
  | .node (some v) l r => s!"(htSome {v} {formatHopperPosTrie l} {formatHopperPosTrie r})"
  | .node none l r => s!"(htNone {formatHopperPosTrie l} {formatHopperPosTrie r})"

private def emitHopperNamespaceLines (nsName : String) (ir : HopperKernelIR)
    (sol : HopperSolveResult) : Array String := Id.run do
  let mut lines : Array String := #[
    s!"namespace {nsName}",
    "",
    "open OpLean.AMDGPU",
    "open OpLean.Sync",
    ""
  ]
  let mut blkLits : List String := []
  for b in ir.blocks do
    let opsStr := b.ops.toList.foldr (fun dop acc => s!"(hopsc {hopperInstrToLean dop.op} {acc})") "hops0"
    let succStr := "[" ++ String.intercalate ", " (b.succs.toList.map fun s => s!"(nat_lit {s})") ++ "]"
    blkLits := blkLits ++ [s!"(HopperBasicBlock.mk {opsStr} {succStr})"]
  let cfgExpr := blkLits.foldr (fun b acc => s!"(hbbsc {b} {acc})") "hbbs0"
  lines := lines.push s!"noncomputable def kernelHopperCfg : HopperCfg := {cfgExpr}"
  lines := lines.push ""

  if sol.cfgSafe then
    let stExprs := sol.inv.toList.map hopperStateToLean
    let trieStr := formatHopperPosTrie (PosTrie.ofList stExprs)
    lines := lines ++ #[
      s!"noncomputable def kernelHopperTrie : PosTrie HopperState := {trieStr}",
      "",
      "theorem hopper_pipeline_certified : HopperCfgSafe kernelHopperCfg :=",
      "  @checkHopperCfgTrieSafe_sound kernelHopperCfg kernelHopperTrie (Eq.refl true)",
      ""
    ]
  else if let some h0 := sol.hazards.find? (·.witnessVerified) then
    let pStr := "[" ++ String.intercalate ", " (h0.pathBlocks.toList.map fun x => s!"(nat_lit {x})") ++ "]"
    lines := lines ++ #[
      s!"noncomputable def failWitness_0 : HopperFailWitness := HopperFailWitness.mk {pStr}",
      "",
      "theorem hopper_pipeline_refuted : ¬ HopperCfgSafe kernelHopperCfg :=",
      "  @checkHopperFailWitness_not_safe kernelHopperCfg failWitness_0 (Eq.refl true)",
      ""
    ]
  lines := lines.push s!"end {nsName}"
  lines := lines.push ""
  return lines

-- ---------------------------------------------------------------------------
-- 5. Single-Target & Corpus Audit Entry Points + Markdown Report
-- ---------------------------------------------------------------------------

structure AuditHopperResult where
  sourcePath : String
  sourceKind : String
  kernelName : String
  targetArch : String
  blockCount : Nat
  loopCount : Nat
  opCount : Nat
  wgmmaCount : Nat
  waitGroupCount : Nat
  tmaMbarrierCount : Nat
  accGroupCount : Nat
  cfgSafe : Bool
  hazardCount : Nat
  witnessVerifiedCount : Nat
  hazards : Array HopperHazardFinding
  certPath : Option String
  verdict : String
  leanChecked : Bool
  leanOutput : String
  leanElapsedS : Float
  deriving Inhabited

def AuditHopperResult.toJson (r : AuditHopperResult) : Lean.Json :=
  let hazJson (h : HopperHazardFinding) : Lean.Json :=
    Lean.Json.mkObj [
      ("block", Lean.Json.num h.block),
      ("label", Lean.Json.str h.label),
      ("line", Lean.Json.num h.line),
      ("code", Lean.Json.str h.code),
      ("raw_text", Lean.Json.str h.rawText),
      ("path_blocks", Lean.Json.arr (h.pathBlocks.map fun (x : Nat) => Lean.Json.num x)),
      ("last_instr_count", Lean.Json.num h.lastInstrCount),
      ("witness_verified", Lean.Json.bool h.witnessVerified),
      ("message", Lean.Json.str h.message)
    ]
  Lean.Json.mkObj [
    ("source_path", Lean.Json.str r.sourcePath),
    ("source_kind", Lean.Json.str r.sourceKind),
    ("kernel_name", Lean.Json.str r.kernelName),
    ("target_arch", Lean.Json.str r.targetArch),
    ("block_count", Lean.Json.num r.blockCount),
    ("loop_count", Lean.Json.num r.loopCount),
    ("op_count", Lean.Json.num r.opCount),
    ("wgmma_count", Lean.Json.num r.wgmmaCount),
    ("wait_group_count", Lean.Json.num r.waitGroupCount),
    ("tma_mbarrier_count", Lean.Json.num r.tmaMbarrierCount),
    ("acc_group_count", Lean.Json.num r.accGroupCount),
    ("cfg_safe", Lean.Json.bool r.cfgSafe),
    ("hazard_count", Lean.Json.num r.hazardCount),
    ("witness_verified_count", Lean.Json.num r.witnessVerifiedCount),
    ("hazards", Lean.Json.arr (r.hazards.map hazJson)),
    ("cert_path", jsonOptStr r.certPath),
    ("verdict", Lean.Json.str r.verdict),
    ("lean_checked", Lean.Json.bool r.leanChecked),
    ("lean_output", Lean.Json.str r.leanOutput),
    ("lean_elapsed_s", jsonFloat r.leanElapsedS)
  ]

def auditHopper (targetPath outDir : System.FilePath) (runLean : Bool := true)
    (repoRoot : System.FilePath) (cachedEnv? : Option (String × String) := none) :
    IO AuditHopperResult := do
  let ir ← parseHopperTarget targetPath
  let sol := solveHopperCfg ir
  let opCount := ir.blocks.foldl (fun acc b => acc + b.ops.size) 0
  let wVerCnt := sol.hazards.foldl (fun acc h => if h.witnessVerified then acc + 1 else acc) 0
  let canEmitProof := sol.cfgSafe || wVerCnt > 0

  let stem := sanitizeIdent (targetPath.fileStem.getD "hopper")
  let suffix := if sol.cfgSafe then "hopper_cert.lean" else "hopper_refute.lean"
  let certPath := outDir / s!"{stem}_{suffix}"
  let mut certPath? : Option System.FilePath := none
  if canEmitProof then
    if let some p := certPath.parent then IO.FS.createDirAll p
    let hdr : Array String := #[
      s!"/- Auto-generated Hopper/Blackwell Async Pipeline Certificate from {targetPath.fileName.getD "kernel"} -/",
      "module",
      "",
      "public import OpLean.Sync.HopperCfg",
      "",
      "@[expose] public section",
      "",
      "set_option linter.all false",
      "set_option maxRecDepth 131072",
      "set_option maxHeartbeats 0",
      ""
    ]
    let body := emitHopperNamespaceLines s!"OpLean.Generated.Hopper.{stem}" ir sol
    IO.FS.writeFile certPath (String.intercalate "\n" (hdr ++ body).toList)
    certPath? := some certPath

  let mut verdict := if sol.cfgSafe then "EMITTED" else "FAIL"
  let mut leanChecked := false
  let mut leanOut := ""
  let mut leanDt := 0.0
  if runLean then
    if let some cp := certPath? then
      let t0 ← IO.monoMsNow
      let (ok, lout) ← runLeanCertWithEnv cp repoRoot cachedEnv?
      leanDt := ((← IO.monoMsNow) - t0).toFloat / 1000.0
      leanChecked := true
      leanOut := lout
      if sol.cfgSafe then
        verdict := if ok then "PROVED" else "ERROR"
      else
        verdict := if ok then "FAIL" else "ERROR"

  return {
    sourcePath := targetPath.toString
    sourceKind := ir.sourceKind
    kernelName := ir.kernelName
    targetArch := ir.targetArch
    blockCount := ir.blocks.size
    loopCount := ir.loopHeaders.size
    opCount := opCount
    wgmmaCount := ir.wgmmaCount
    waitGroupCount := ir.waitGroupCount
    tmaMbarrierCount := ir.tmaMbarrierCount
    accGroupCount := ir.accGroupNames.size
    cfgSafe := sol.cfgSafe
    hazardCount := sol.hazards.size
    witnessVerifiedCount := wVerCnt
    hazards := sol.hazards
    certPath := certPath?.map (·.toString)
    verdict := verdict
    leanChecked := leanChecked
    leanOutput := leanOut
    leanElapsedS := leanDt
  }

partial def collectHopperTargets (dir : System.FilePath) : IO (Array System.FilePath) := do
  let mut acc : Array System.FilePath := #[]
  let entries ← dir.readDir
  for e in entries do
    let md ← try e.path.metadata catch _ => continue
    let fname := e.path.fileName.getD ""
    if md.type == .dir then
      if fname != ".git" && fname != ".lake" && fname != "cutlass" && fname != "ascend_kernels" then
        let sub ← collectHopperTargets e.path
        acc := acc ++ sub
    else if md.type == .file then
      let ext := (e.path.extension.getD "").toLower
      if ext == "ptx" then
        acc := acc.push e.path
      else if ext == "cu" || ext == "cuh" || ext == "hpp" || ext == "h" then
        if fname != "utils.h" && fname != "helpers.cuh" && fname != "wgmma.cuh" &&
           fname != "tcgen05.cuh" && fname != "gemm.cuh" && fname != "intrinsics.cuh" then
          let raw ← try IO.FS.readFile e.path catch _ => continue
          if isHopperCudaPipelineText raw then
            let ir := parseCudaCuteHopperKernel e.path raw
            if ir.wgmmaCount > 0 && ir.waitGroupCount > 0 then
              acc := acc.push e.path
  return acc.qsort (·.toString < ·.toString)

structure ScanHopperCorpusResult where
  corpusDir : String
  kernelCount : Nat
  provedCount : Nat
  failedCount : Nat
  reportPath : Option String
  jsonOutPath : Option String
  results : Array AuditHopperResult

private def hopperRelPath (corpusDir : System.FilePath) (srcPath : String) : String :=
  let base := corpusDir.toString
  let baseSlash := if base.endsWith "/" || base.endsWith "\\" then base else base ++ "/"
  if srcPath.startsWith baseSlash then dropStr srcPath baseSlash.length
  else (System.FilePath.mk srcPath).fileName.getD srcPath

def renderHopperCorpusMarkdown (corpusDirLabel : String) (corpusDir : System.FilePath)
    (results : Array AuditHopperResult) : String := Id.run do
  let proved := results.foldl (fun a r => if r.verdict == "PROVED" then a + 1 else a) 0
  let safeCnt := results.foldl (fun a r => if r.cfgSafe then a + 1 else a) 0
  let failCnt := results.foldl (fun a r => if r.verdict == "FAIL" then a + 1 else a) 0
  let sm90Cnt := results.foldl (fun a r => if r.targetArch == "sm_90a" then a + 1 else a) 0
  let sm100Cnt := results.foldl (fun a r => if r.targetArch == "sm_100a" then a + 1 else a) 0
  let mut lines : Array String := #[
    "# OpLean NVIDIA Hopper (`sm_90a`) & Blackwell (`sm_100a`) Asynchronous Pipeline Audit Report",
    "",
    s!"- **Corpus root**: `{corpusDirLabel}`",
    "- **Formal semantics**: `OpLean/Sync/HopperCfg.lean` (asynchronous `wgmma` / `tcgen05` FIFO commit/wait queues, `wgmma.fence` register-ownership discipline, and TMA / `mbarrier` shared-memory stage ownership over cyclic CFGs)",
    "- **Kernel checker**: `@checkHopperCfgTrieSafe_sound` (`[propext, Quot.sound]` only, zero `sorry`, zero `native_decide`)",
    "",
    "## Executive Summary",
    "",
    "| Metric | Count |",
    "|---|---:|",
    s!"| Total Hopper / Blackwell warpgroup kernels audited | {results.size} |",
    s!"| Hopper `sm_90a` (`wgmma` + TMA/`mbarrier`) kernels | {sm90Cnt} |",
    s!"| Blackwell `sm_100a` (`tcgen05` / UMMA + TMA/`mbarrier`) kernels | {sm100Cnt} |",
    s!"| `HopperCfgSafe` verified | {safeCnt} |",
    s!"| Live Lean 4 kernel `PROVED` (`Eq.refl true`) | {proved} |",
    s!"| Asynchronous hazard `FAIL` kernels | {failCnt} |",
    "",
    "## Per-Kernel Verification Table",
    "",
    "| Kernel File | Arch | Kind | Blocks (Loops) | Async Ops (WGMMA / Wait / TMA) | Accum Groups | Verdict (Lean s) |",
    "|---|---|---|---:|---|---:|---|"
  ]
  for r in results do
    let rel := hopperRelPath corpusDir r.sourcePath
    let opsS := s!"{r.wgmmaCount} / {r.waitGroupCount} / {r.tmaMbarrierCount}"
    let verd := if r.leanChecked then s!"`{r.verdict}` ({formatFixed r.leanElapsedS 2}s)" else s!"`{r.verdict}`"
    lines := lines.push s!"| `{rel}` | `{r.targetArch}` | `{r.sourceKind}` | {r.blockCount} ({r.loopCount}) | {opsS} | {r.accGroupCount} | {verd} |"

  let fails := results.filter (!·.cfgSafe)
  if !fails.isEmpty then
    lines := lines ++ #["", "## Flagged Asynchronous Pipeline Hazards", ""]
    for r in fails do
      let rel := hopperRelPath corpusDir r.sourcePath
      lines := lines.push s!"### `{rel}` (`{r.kernelName}`)"
      for h in r.hazards do
        lines := lines.push s!"- **`{h.code}`** (line {h.line}, witness_verified={h.witnessVerified}): {h.message}"
      lines := lines.push ""

  return String.intercalate "\n" lines.toList ++ "\n"

def scanHopperCorpus (corpusDir outDir : System.FilePath)
    (reportPath? : Option System.FilePath := none)
    (jsonOutPath? : Option System.FilePath := none)
    (runLean : Bool := true) (repoRoot : System.FilePath)
    (corpusLabel? : Option String := none) : IO ScanHopperCorpusResult := do
  let targets ← collectHopperTargets corpusDir
  let cachedEnv? ← if runLean then resolveLakeLeanEnv repoRoot else pure none
  let mut results : Array AuditHopperResult := Array.mkEmpty targets.size
  for t in targets do
    let r ← auditHopper t outDir runLean repoRoot cachedEnv?
    results := results.push r

  let proved : Nat := results.foldl (fun a r => if r.verdict == "PROVED" then a + 1 else a) 0
  let failed : Nat := results.foldl (fun a r => if r.verdict == "FAIL" || r.verdict == "ERROR" then a + 1 else a) 0
  let label := corpusLabel?.getD (corpusDir.fileName.getD corpusDir.toString)
  let md := renderHopperCorpusMarkdown label corpusDir results
  if let some rp := reportPath? then
    if let some p := rp.parent then IO.FS.createDirAll p
    IO.FS.writeFile rp md
  if let some jp := jsonOutPath? then
    if let some p := jp.parent then IO.FS.createDirAll p
    let j := Lean.Json.mkObj [
      ("corpus_dir", Lean.Json.str label),
      ("kernel_count", Lean.Json.num results.size),
      ("proved_count", Lean.Json.num proved),
      ("failed_count", Lean.Json.num failed),
      ("results", Lean.Json.arr (results.map (·.toJson)))
    ]
    IO.FS.writeFile jp (j.pretty ++ "\n")

  return {
    corpusDir := label
    kernelCount := results.size
    provedCount := proved
    failedCount := failed
    reportPath := reportPath?.map (·.toString)
    jsonOutPath := jsonOutPath?.map (·.toString)
    results := results
  }

end OpLeanTool
