/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

import Lean.Data.Json
import RoofLean.AMDGPU.ScoreboardCore
import RoofLeanTool.Common
import RoofLeanTool.AmdgpuCfg

namespace RoofLeanTool

open RoofLean.AMDGPU

structure AmdgpuIssue where
  line : Nat
  severity : String
  code : String
  message : String
  deriving Repr, Inhabited

structure Cdna3InstrIR where
  op : String
  args : Array Nat
  sbOp : SbOp
  lineNo : Nat
  rawLine : String
  deriving Repr, Inhabited

def Cdna3InstrIR.toLeanInstr (ins : Cdna3InstrIR) : String :=
  let fin (n : Nat) := s!"⟨{n}, by decide⟩"
  let a := ins.args
  match ins.op with
  | "s_barrier" => ".s_barrier"
  | "s_waitcnt" => s!".s_waitcnt {a[0]!} {a[1]!}"
  | "s_mov_b32" | "v_mov_b32" => s!".{ins.op} {fin a[0]!} {a[1]!}"
  | "v_mul_hi_u32_imm" | "v_lshrrev_b32_imm" | "v_lshlrev_b32_imm" | "v_xor_b32_imm" =>
      s!".{ins.op} {fin a[0]!} {fin a[1]!} {a[2]!}"
  | "v_add_u32" | "v_sub_u32" | "v_mul_lo_u32" | "v_xor_b32" =>
      s!".{ins.op} {fin a[0]!} {fin a[1]!} {fin a[2]!}"
  | "global_load_dword" =>
      s!".global_load_dword {fin a[0]!} {fin a[1]!} {fin a[2]!}"
  | "global_load_dwordx4" =>
      s!".global_load_dwordx4 {fin a[0]!} {fin a[1]!} {fin a[2]!} {fin a[3]!} {fin a[4]!} {fin a[5]!}"
  | "global_store_dword" =>
      s!".global_store_dword {fin a[0]!} {fin a[1]!} {fin a[2]!}"
  | "global_store_dwordx4" =>
      s!".global_store_dwordx4 {fin a[0]!} {fin a[1]!} {fin a[2]!} {fin a[3]!} {fin a[4]!} {fin a[5]!}"
  | "ds_read_b32" | "ds_write_b32" | "scratch_load_dword" | "scratch_store_dword" =>
      s!".{ins.op} {fin a[0]!} {fin a[1]!}"
  | "ds_read_b128" =>
      s!".ds_read_b128 {fin a[0]!} {fin a[1]!} {fin a[2]!} {fin a[3]!} {fin a[4]!}"
  | "ds_write_b128" =>
      s!".ds_write_b128 {fin a[0]!} {fin a[1]!} {fin a[2]!} {fin a[3]!} {fin a[4]!}"
  | "v_mfma_f32_16x16x16_bf16" =>
      s!".v_mfma_f32_16x16x16_bf16 {fin a[0]!} {fin a[1]!} {fin a[2]!} {fin a[3]!}"
  | other => s!"/- unsupported: {other} -/"

structure AmdgpuKernelIR where
  sourcePath : System.FilePath
  kernelName : String
  targetArch : String := "gfx942"
  numVgpr : Nat := 0
  numAgpr : Nat := 0
  numSgpr : Nat := 0
  accumOffset : Option Nat := none
  nextFreeVgpr : Option Nat := none
  nextFreeSgpr : Option Nat := none
  ldsBytes : Nat := 0
  scratchBytes : Nat := 0
  wavesPerSimd : Nat := 8
  nS : Nat := 4
  nV : Nat := 8
  nA : Nat := 4
  instrs : Array Cdna3InstrIR := #[]
  issues : Array AmdgpuIssue := #[]
  deriving Inhabited

def AmdgpuKernelIR.hasFailures (ir : AmdgpuKernelIR) : Bool :=
  ir.issues.any (·.severity == "FAIL")

private def isMemMod (tok : String) : Bool :=
  let s := tok.toLower
  if s == "off" || s == "glc" || s == "slc" || s == "sc0" || s == "sc1" || s == "nt" then true
  else if s.startsWith "offset:" then isIntLit (dropStr s 7)
  else false

private def isTrackedMemOp (op : String) : Bool :=
  op == "global_load_dword" || op == "global_load_dwordx4" ||
  op == "global_store_dword" || op == "global_store_dwordx4" ||
  op == "ds_read_b32" || op == "ds_write_b32" ||
  op == "ds_read_b128" || op == "ds_write_b128" ||
  op == "scratch_load_dword" || op == "scratch_store_dword"

private def simulateScoreboard (instrs : Array Cdna3InstrIR) : Array AmdgpuIssue := Id.run do
  let mut st : ScoreboardState := ⟨[], [], []⟩
  let mut issues : Array AmdgpuIssue := #[]
  let pendingIn (r : Nat) (s : ScoreboardState) : Bool :=
    regPendingIn r s.vmQueue || regPendingIn r s.lgkmQueue || regPendingIn r s.vsQueue
  let nonVmPendingIn (r : Nat) (s : ScoreboardState) : Bool :=
    regPendingIn r s.lgkmQueue || regPendingIn r s.vsQueue

  for ins in instrs do
    match ins.sbOp with
    | .issueVm readR writeR _ =>
        let badR := readR.filter (pendingIn · st)
        let badW := writeR.filter (nonVmPendingIn · st)
        if !badR.isEmpty then
          let rs := String.intercalate ", " (badR.map sbRegLabel)
          issues := issues.push {
            line := ins.lineNo, severity := "FAIL", code := "AMDGPU_WAITCNT_HAZARD",
            message := s!"RAW hazard on in-flight register(s) [{rs}] before {ins.op} ({ins.rawLine})."
          }
        if !badW.isEmpty then
          let ws := String.intercalate ", " (badW.map sbRegLabel)
          issues := issues.push {
            line := ins.lineNo, severity := "FAIL", code := "AMDGPU_WAITCNT_HAZARD",
            message := s!"WAW hazard on in-flight register(s) [{ws}] at {ins.op}."
          }
    | .valuOrMfma readR writeR =>
        let badR := readR.filter (pendingIn · st)
        let badW := writeR.filter (pendingIn · st)
        if !badR.isEmpty then
          let rs := String.intercalate ", " (badR.map sbRegLabel)
          issues := issues.push {
            line := ins.lineNo, severity := "FAIL", code := "AMDGPU_WAITCNT_HAZARD",
            message := s!"RAW hazard on in-flight register(s) [{rs}] before {ins.op} ({ins.rawLine})."
          }
        if !badW.isEmpty then
          let ws := String.intercalate ", " (badW.map sbRegLabel)
          issues := issues.push {
            line := ins.lineNo, severity := "FAIL", code := "AMDGPU_WAITCNT_HAZARD",
            message := s!"WAW hazard on in-flight register(s) [{ws}] at {ins.op}."
          }
    | .issueVmLds readR | .issueVs readR =>
        let badR := readR.filter (pendingIn · st)
        if !badR.isEmpty then
          let rs := String.intercalate ", " (badR.map sbRegLabel)
          issues := issues.push {
            line := ins.lineNo, severity := "FAIL", code := "AMDGPU_WAITCNT_HAZARD",
            message := s!"RAW hazard on in-flight register(s) [{rs}] before {ins.op}."
          }
    | .issueLgkm readR writeR readsLds _ =>
        let badR := readR.filter (pendingIn · st)
        let badW := writeR.filter (pendingIn · st)
        if !badR.isEmpty || !badW.isEmpty || (readsLds && ldsWritePending st) then
          issues := issues.push {
            line := ins.lineNo, severity := "FAIL", code := "AMDGPU_WAITCNT_HAZARD",
            message := s!"LDS/lgkm hazard at {ins.op} ({ins.rawLine})."
          }
    | .sBarrier =>
        if ldsWritePending st then
          issues := issues.push {
            line := ins.lineNo, severity := "FAIL", code := "AMDGPU_BARRIER_LDS_HAZARD",
            message := "s_barrier reached with unawaited LDS write still in lgkmcnt queue."
          }
    | .waitcnt _ _ | .waitVscnt _ => pure ()
    st := stepNext st ins.sbOp
  return issues

def parseAmdgpuAsm (asmPath : System.FilePath) : IO AmdgpuKernelIR := do
  let raw0 ← IO.FS.readFile asmPath
  let cleaned := stripCBlockComments raw0
  let lines := cleaned.splitOn "\n"

  let mut kernelName := asmPath.fileStem.getD "kernel"
  let mut targetArch := "gfx942"
  let mut nextFreeVgpr : Option Nat := none
  let mut nextFreeSgpr : Option Nat := none
  let mut accumOffset : Option Nat := none
  let mut ldsBytes := 0
  let mut scratchBytes := 0
  let mut instrs : Array Cdna3InstrIR := #[]
  let mut issues : Array AmdgpuIssue := #[]

  let mut maxV : Option Nat := none
  let mut maxA : Option Nat := none
  let mut maxS : Option Nat := none
  let trackMax (cur? : Option Nat) (x : Nat) : Option Nat :=
    some (match cur? with | some c => max c x | none => x)

  for (origLine, idx0) in lines.zip (List.range lines.length) do
    let lineNo := idx0 + 1
    let rawTrim := trimStr origLine
    let (s1, _) := stripLineComment origLine ";"
    let (line, _) := stripLineComment s1 "//"
    if line.isEmpty then continue

    if line.startsWith ".amdgcn_target" then
      let rest := trimStr (dropStr line ".amdgcn_target".length) |>.replace "\"" ""
      targetArch := (rest.splitOn "--").getLast!
      continue
    if line.startsWith ".amdhsa_kernel" then
      let rest := trimStr (dropStr line ".amdhsa_kernel".length)
      if !rest.isEmpty then kernelName := (splitWs rest).headD kernelName
      continue
    if line.startsWith ".amdhsa_next_free_vgpr" then
      nextFreeVgpr := (trimStr (dropStr line ".amdhsa_next_free_vgpr".length)).toNat?
      continue
    if line.startsWith ".amdhsa_next_free_sgpr" then
      nextFreeSgpr := (trimStr (dropStr line ".amdhsa_next_free_sgpr".length)).toNat?
      continue
    if line.startsWith ".amdhsa_accum_offset" then
      accumOffset := (trimStr (dropStr line ".amdhsa_accum_offset".length)).toNat?
      continue
    if line.startsWith ".amdhsa_group_segment_fixed_size" then
      ldsBytes := ((trimStr (dropStr line ".amdhsa_group_segment_fixed_size".length)).toNat?).getD ldsBytes
      if ldsBytes > cdna3LdsBytesMax then
        issues := issues.push {
          line := lineNo, severity := "FAIL", code := "AMDGPU_LDS_OVERFLOW",
          message := s!"LDS allocation {ldsBytes}B exceeds CDNA3 65536B CU limit."
        }
      continue
    if line.startsWith ".amdhsa_private_segment_fixed_size" then
      scratchBytes := max scratchBytes (((trimStr (dropStr line ".amdhsa_private_segment_fixed_size".length)).toNat?).getD 0)
      if scratchBytes > 0 then
        issues := issues.push {
          line := lineNo, severity := "FAIL", code := "AMDGPU_REGISTER_SPILL",
          message := s!"Non-zero private scratch segment ({scratchBytes}B) indicates register spilling."
        }
      continue

    if line.startsWith "." || line.endsWith ":" then continue

    let (rawOp0, argStr) := splitFirstWs line
    let rawOp := rawOp0.toLower
    let baseOp :=
      if rawOp.endsWith "_e32" || rawOp.endsWith "_e64" then dropEndStr rawOp 4 else rawOp
    let rawArgs := if argStr.isEmpty then [] else (argStr.splitOn ",").map trimStr |>.filter (!·.isEmpty)

    if baseOp == "s_endpgm" || baseOp == "s_nop" then continue

    if baseOp == "s_barrier" then
      instrs := instrs.push {
        op := "s_barrier", args := #[], sbOp := .sBarrier, lineNo := lineNo, rawLine := rawTrim
      }
      continue

    if baseOp == "s_waitcnt" then
      let mut vmCnt := 65535
      let mut lgkmCnt := 65535
      match parseNatLit? argStr with
      | some v => if v == 0 then vmCnt := 0; lgkmCnt := 0
      | none =>
          if let some (_, rhs) := splitOnce? argStr "vmcnt(" then
            if let some (ns, _) := splitOnce? rhs ")" then
              vmCnt := ((trimStr ns).toNat?).getD vmCnt
          if let some (_, rhs) := splitOnce? argStr "lgkmcnt(" then
            if let some (ns, _) := splitOnce? rhs ")" then
              lgkmCnt := ((trimStr ns).toNat?).getD lgkmCnt
      instrs := instrs.push {
        op := "s_waitcnt", args := #[vmCnt, lgkmCnt],
        sbOp := .waitcnt vmCnt lgkmCnt, lineNo := lineNo, rawLine := rawTrim
      }
      continue

    let mut cleanArgs := (rawArgs.filter (!isMemMod ·)).toArray
    if isTrackedMemOp baseOp then
      let mut exp : Array String := #[]
      for tok in cleanArgs do
        for sub in splitWs tok do
          if !isMemMod sub then exp := exp.push sub
      cleanArgs := exp

    let parseReg! (tok : String) : String × List Nat :=
      (extractAsmRegs tok).getD ("v", [0])

    if baseOp == "s_mov_b32" && cleanArgs.size == 2 && isIntLit cleanArgs[1]! then
      let (_, idxs) := parseReg! cleanArgs[0]!
      let dst := idxs.headD 0
      maxS := trackMax maxS dst
      let imm := ((parseIntLit? cleanArgs[1]!).getD 0).toNat % (2 ^ 32)
      instrs := instrs.push {
        op := "s_mov_b32", args := #[dst, imm],
        sbOp := .valuOrMfma [] [sbSgprOffset + dst], lineNo := lineNo, rawLine := rawTrim
      }
    else if baseOp == "v_mov_b32" && cleanArgs.size == 2 && isIntLit cleanArgs[1]! then
      let (_, idxs) := parseReg! cleanArgs[0]!
      let dst := idxs.headD 0
      maxV := trackMax maxV dst
      let imm := ((parseIntLit? cleanArgs[1]!).getD 0).toNat % (2 ^ 32)
      instrs := instrs.push {
        op := "v_mov_b32", args := #[dst, imm],
        sbOp := .valuOrMfma [] [dst], lineNo := lineNo, rawLine := rawTrim
      }
    else if (baseOp == "v_add_u32" || baseOp == "v_add_nc_u32" || baseOp == "v_sub_u32" || baseOp == "v_mul_lo_u32") && cleanArgs.size == 3 then
      let normOp := if baseOp == "v_add_nc_u32" then "v_add_u32" else baseOp
      let d := (parseReg! cleanArgs[0]!).2.headD 0
      let s1 := (parseReg! cleanArgs[1]!).2.headD 0
      let s2 := (parseReg! cleanArgs[2]!).2.headD 0
      maxV := trackMax (trackMax (trackMax maxV d) s1) s2
      instrs := instrs.push {
        op := normOp, args := #[d, s1, s2],
        sbOp := .valuOrMfma [s1, s2] [d], lineNo := lineNo, rawLine := rawTrim
      }
    else if baseOp == "v_mul_hi_u32" && cleanArgs.size == 3 then
      let d := (parseReg! cleanArgs[0]!).2.headD 0
      maxV := trackMax maxV d
      let sAndImm? : Option (Nat × Nat) :=
        if isIntLit cleanArgs[2]! then
          some ((parseReg! cleanArgs[1]!).2.headD 0, ((parseIntLit? cleanArgs[2]!).getD 0).toNat % (2 ^ 32))
        else if isIntLit cleanArgs[1]! then
          some ((parseReg! cleanArgs[2]!).2.headD 0, ((parseIntLit? cleanArgs[1]!).getD 0).toNat % (2 ^ 32))
        else none
      if let some (s, mImm) := sAndImm? then
        maxV := trackMax maxV s
        instrs := instrs.push {
          op := "v_mul_hi_u32_imm", args := #[d, s, mImm],
          sbOp := .valuOrMfma [s] [d], lineNo := lineNo, rawLine := rawTrim
        }
    else if (baseOp == "v_lshrrev_b32" || baseOp == "v_lshlrev_b32") && cleanArgs.size == 3 then
      let normOp := s!"{baseOp}_imm"
      let d := (parseReg! cleanArgs[0]!).2.headD 0
      maxV := trackMax maxV d
      let sAndSh? : Option (Nat × Nat) :=
        if isIntLit cleanArgs[1]! then
          some ((parseReg! cleanArgs[2]!).2.headD 0, ((parseIntLit? cleanArgs[1]!).getD 0).toNat)
        else if isIntLit cleanArgs[2]! then
          some ((parseReg! cleanArgs[1]!).2.headD 0, ((parseIntLit? cleanArgs[2]!).getD 0).toNat)
        else none
      if let some (s, sh) := sAndSh? then
        maxV := trackMax maxV s
        instrs := instrs.push {
          op := normOp, args := #[d, s, sh],
          sbOp := .valuOrMfma [s] [d], lineNo := lineNo, rawLine := rawTrim
        }
    else if baseOp == "v_xor_b32" && cleanArgs.size == 3 then
      let d := (parseReg! cleanArgs[0]!).2.headD 0
      maxV := trackMax maxV d
      if isIntLit cleanArgs[1]! then
        let imm := ((parseIntLit? cleanArgs[1]!).getD 0).toNat % (2 ^ 32)
        let s := (parseReg! cleanArgs[2]!).2.headD 0
        maxV := trackMax maxV s
        instrs := instrs.push {
          op := "v_xor_b32_imm", args := #[d, s, imm],
          sbOp := .valuOrMfma [s] [d], lineNo := lineNo, rawLine := rawTrim
        }
      else if isIntLit cleanArgs[2]! then
        let imm := ((parseIntLit? cleanArgs[2]!).getD 0).toNat % (2 ^ 32)
        let s := (parseReg! cleanArgs[1]!).2.headD 0
        maxV := trackMax maxV s
        instrs := instrs.push {
          op := "v_xor_b32_imm", args := #[d, s, imm],
          sbOp := .valuOrMfma [s] [d], lineNo := lineNo, rawLine := rawTrim
        }
      else
        let s1 := (parseReg! cleanArgs[1]!).2.headD 0
        let s2 := (parseReg! cleanArgs[2]!).2.headD 0
        maxV := trackMax (trackMax maxV s1) s2
        instrs := instrs.push {
          op := "v_xor_b32", args := #[d, s1, s2],
          sbOp := .valuOrMfma [s1, s2] [d], lineNo := lineNo, rawLine := rawTrim
        }
    else if baseOp == "global_load_dword" && cleanArgs.size == 2 then
      let d := (parseReg! cleanArgs[0]!).2.headD 0
      let aIdx := (parseReg! cleanArgs[1]!).2
      let alo := aIdx.headD 0
      let ahi := aIdx[1]?.getD (alo + 1)
      maxV := trackMax (trackMax (trackMax maxV d) alo) ahi
      instrs := instrs.push {
        op := "global_load_dword", args := #[d, alo, ahi],
        sbOp := .issueVm [alo, ahi] [d] false, lineNo := lineNo, rawLine := rawTrim
      }
    else if baseOp == "global_load_dwordx4" && cleanArgs.size == 2 then
      let ds := ((parseReg! cleanArgs[0]!).2.take 4)
      for x in ds do maxV := trackMax maxV x
      let aIdx := (parseReg! cleanArgs[1]!).2
      let alo := aIdx.headD 0
      let ahi := aIdx[1]?.getD (alo + 1)
      maxV := trackMax (trackMax maxV alo) ahi
      instrs := instrs.push {
        op := "global_load_dwordx4", args := (ds ++ [alo, ahi]).toArray,
        sbOp := .issueVm [alo, ahi] ds false, lineNo := lineNo, rawLine := rawTrim
      }
    else if baseOp == "global_store_dword" && cleanArgs.size == 2 then
      let aIdx := (parseReg! cleanArgs[0]!).2
      let alo := aIdx.headD 0
      let ahi := aIdx[1]?.getD (alo + 1)
      let src := (parseReg! cleanArgs[1]!).2.headD 0
      maxV := trackMax (trackMax (trackMax maxV alo) ahi) src
      instrs := instrs.push {
        op := "global_store_dword", args := #[alo, ahi, src],
        sbOp := .issueVm [alo, ahi, src] [] true, lineNo := lineNo, rawLine := rawTrim
      }
    else if baseOp == "global_store_dwordx4" && cleanArgs.size == 2 then
      let aIdx := (parseReg! cleanArgs[0]!).2
      let alo := aIdx.headD 0
      let ahi := aIdx[1]?.getD (alo + 1)
      let srcs := ((parseReg! cleanArgs[1]!).2.take 4)
      for x in srcs do maxV := trackMax maxV x
      maxV := trackMax (trackMax maxV alo) ahi
      instrs := instrs.push {
        op := "global_store_dwordx4", args := ([alo, ahi] ++ srcs).toArray,
        sbOp := .issueVm ([alo, ahi] ++ srcs) [] true, lineNo := lineNo, rawLine := rawTrim
      }
    else if baseOp == "ds_read_b32" && cleanArgs.size == 2 then
      let d := (parseReg! cleanArgs[0]!).2.headD 0
      let a := (parseReg! cleanArgs[1]!).2.headD 0
      maxV := trackMax (trackMax maxV d) a
      instrs := instrs.push {
        op := "ds_read_b32", args := #[d, a],
        sbOp := .issueLgkm [a] [d] true false, lineNo := lineNo, rawLine := rawTrim
      }
    else if baseOp == "ds_write_b32" && cleanArgs.size == 2 then
      let a := (parseReg! cleanArgs[0]!).2.headD 0
      let s := (parseReg! cleanArgs[1]!).2.headD 0
      maxV := trackMax (trackMax maxV a) s
      instrs := instrs.push {
        op := "ds_write_b32", args := #[a, s],
        sbOp := .issueLgkm [a, s] [] false true, lineNo := lineNo, rawLine := rawTrim
      }
    else if baseOp == "ds_read_b128" && cleanArgs.size == 2 then
      let ds := ((parseReg! cleanArgs[0]!).2.take 4)
      let a := (parseReg! cleanArgs[1]!).2.headD 0
      for x in ds do maxV := trackMax maxV x
      maxV := trackMax maxV a
      instrs := instrs.push {
        op := "ds_read_b128", args := (ds ++ [a]).toArray,
        sbOp := .issueLgkm [a] ds true false, lineNo := lineNo, rawLine := rawTrim
      }
    else if baseOp == "ds_write_b128" && cleanArgs.size == 2 then
      let a := (parseReg! cleanArgs[0]!).2.headD 0
      let srcs := ((parseReg! cleanArgs[1]!).2.take 4)
      maxV := trackMax maxV a
      for x in srcs do maxV := trackMax maxV x
      instrs := instrs.push {
        op := "ds_write_b128", args := (a :: srcs).toArray,
        sbOp := .issueLgkm (a :: srcs) [] false true, lineNo := lineNo, rawLine := rawTrim
      }
    else if baseOp == "v_mfma_f32_16x16x16_bf16" && cleanArgs.size == 4 then
      let (kd, dIdxs) := parseReg! cleanArgs[0]!
      let (ka, aIdxs) := parseReg! cleanArgs[1]!
      let (kb, bIdxs) := parseReg! cleanArgs[2]!
      let (kc, cIdxs) := parseReg! cleanArgs[3]!
      for x in dIdxs ++ cIdxs do maxA := trackMax maxA x
      for x in aIdxs ++ bIdxs do maxV := trackMax maxV x
      let reads := regsToSb (some ka) aIdxs ++ regsToSb (some kb) bIdxs ++ regsToSb (some kc) cIdxs
      let writes := regsToSb (some kd) dIdxs
      instrs := instrs.push {
        op := "v_mfma_f32_16x16x16_bf16",
        args := #[dIdxs.headD 0, aIdxs.headD 0, bIdxs.headD 0, cIdxs.headD 0],
        sbOp := .valuOrMfma reads writes, lineNo := lineNo, rawLine := rawTrim
      }
    else if (baseOp == "scratch_load_dword" || baseOp == "scratch_store_dword") && cleanArgs.size ≥ 2 then
      let r0 := (parseReg! cleanArgs[0]!).2.headD 0
      let r1 := (parseReg! cleanArgs[1]!).2.headD 0
      maxV := trackMax (trackMax maxV r0) r1
      scratchBytes := max scratchBytes 256
      issues := issues.push {
        line := lineNo, severity := "FAIL", code := "AMDGPU_REGISTER_SPILL",
        message := s!"Spill instruction {baseOp} detected ({rawTrim})."
      }
      let rSb := if baseOp == "scratch_load_dword" then [r1] else [r0, r1]
      let wSb := if baseOp == "scratch_load_dword" then [r0] else []
      instrs := instrs.push {
        op := baseOp, args := #[r0, r1],
        sbOp := .issueVm rSb wSb false, lineNo := lineNo, rawLine := rawTrim
      }

  let seenV := match maxV with | some m => m + 1 | none => 0
  let seenA := match maxA with | some m => m + 1 | none => 0
  let seenS := match maxS with | some m => m + 1 | none => 0

  let (numVgpr, numAgpr) :=
    match accumOffset, nextFreeVgpr with
    | some ao, some nfv =>
        if nfv ≥ ao then (max ao seenV, max (nfv - ao) seenA)
        else (max nfv seenV, seenA)
    | _, _ => (max (nextFreeVgpr.getD 0) seenV, seenA)
  let numSgpr := max (nextFreeSgpr.getD 0) seenS
  let waves := cdna3WavesPerSimd numVgpr numAgpr numSgpr
  if waves == 0 then
    issues := issues.push {
      line := 1, severity := "FAIL", code := "AMDGPU_VGPR_OVERFLOW",
      message := s!"Zero occupancy (waves/SIMD=0): vgpr={numVgpr}, agpr={numAgpr}, sgpr={numSgpr} exceeds CDNA3 512 vec / 102 SGPR limits."
    }

  issues := issues ++ simulateScoreboard instrs
  return {
    sourcePath := asmPath
    kernelName := kernelName
    targetArch := targetArch
    numVgpr := numVgpr
    numAgpr := numAgpr
    numSgpr := numSgpr
    accumOffset := accumOffset
    nextFreeVgpr := nextFreeVgpr
    nextFreeSgpr := nextFreeSgpr
    ldsBytes := ldsBytes
    scratchBytes := scratchBytes
    wavesPerSimd := waves
    nS := max 4 (max numSgpr seenS)
    nV := max 12 (max numVgpr seenV)
    nA := max 8 (max numAgpr seenA)
    instrs := instrs
    issues := issues
  }

def emitAmdgpuCertLean (ir : AmdgpuKernelIR) (outPath : System.FilePath) : IO System.FilePath := do
  let stem := ir.sourcePath.fileStem.getD "kernel"
  let ident := sanitizeIdent s!"{ir.kernelName}_{stem}"
  if let some p := outPath.parent then IO.FS.createDirAll p

  let nativeLit :=
    if ir.instrs.isEmpty then "[]"
    else
      let items := String.intercalate ",\n" (ir.instrs.toList.map fun i => s!"    {i.toLeanInstr}")
      s!"[\n{items}\n  ]"
  let sbLit :=
    if ir.instrs.isEmpty then "[]"
    else
      let items := String.intercalate ",\n" (ir.instrs.toList.map fun i => s!"    {sbOpToLean i.sbOp}")
      s!"[\n{items}\n  ]"

  let lines := [
    "/- Auto-generated by RoofLeanTool/AmdgpuAsm.lean -/",
    "module",
    "",
    "public import RoofLean.AMDGPU.Cdna3",
    "",
    "@[expose] public section",
    "",
    s!"namespace RoofLean.Generated.AMDGPU.{ident}",
    "",
    "open RoofLean.AMDGPU",
    "",
    s!"def nativeProg : List (Cdna3Instr {ir.nS} {ir.nV} {ir.nA}) :=",
    s!"  {nativeLit}",
    "",
    "def sbProg : List SbOp :=",
    s!"  {sbLit}",
    "",
    "theorem scoreboard_safe : ∃ stFinal, SbTraceSafe ⟨[], [], []⟩ sbProg stFinal :=",
    "  checkScoreboard_sound sbProg (by decide)",
    "",
    "theorem no_spills : zeroSpills nativeProg = true := by decide",
    "",
    "theorem no_spills_exec",
    s!"    (s s' : Wave64State {ir.nS} {ir.nV} {ir.nA}) (c : Cdna3Cost) (W : Set ℕ)",
    "    (h : Cdna3ProgExec nativeProg s s' c W) : c.scratchBytes = 0 :=",
    "  Cdna3ProgExec.zero_spills_sound no_spills h",
    "",
    s!"theorem occupancy_certified : cdna3WavesPerSimd {ir.numVgpr} {ir.numAgpr} {ir.numSgpr} = {ir.wavesPerSimd} := by decide",
    "",
    "theorem instr_count_exact",
    s!"    (s s' : Wave64State {ir.nS} {ir.nV} {ir.nA}) (c : Cdna3Cost) (W : Set ℕ)",
    s!"    (h : Cdna3ProgExec nativeProg s s' c W) : c.instrCount = {ir.instrs.size} :=",
    "  Cdna3ProgExec.instrCount_eq_length h",
    "",
    s!"end RoofLean.Generated.AMDGPU.{ident}",
    ""
  ]
  IO.FS.writeFile outPath (String.intercalate "\n" lines)
  return outPath

private def stripMatchingAmdgpuEdges (a b : Array Cdna3InstrIR) :
    Array Cdna3InstrIR × Array Cdna3InstrIR := Id.run do
  let same (x y : Cdna3InstrIR) := x.op == y.op && x.args == y.args
  let mut i := 0
  while i < a.size && i < b.size && same a[i]! b[i]! do
    i := i + 1
  let mut j := 0
  while j < a.size - i && j < b.size - i && same a[a.size - 1 - j]! b[b.size - 1 - j]! do
    j := j + 1
  return (a.extract i (a.size - j), b.extract i (b.size - j))

structure VerifyAmdgpuResult where
  sourcePath : String
  kernelName : String
  targetArch : String
  numVgpr : Nat
  numAgpr : Nat
  numSgpr : Nat
  ldsBytes : Nat
  scratchBytes : Nat
  wavesPerSimd : Nat
  instrCount : Nat
  issues : Array AmdgpuIssue
  certPath : Option String
  leanChecked : Bool
  leanOutput : String
  verdict : String

def VerifyAmdgpuResult.toJson (r : VerifyAmdgpuResult) : Lean.Json :=
  let issJson := r.issues.map fun iss =>
    Lean.Json.mkObj [
      ("line", Lean.Json.num iss.line),
      ("severity", Lean.Json.str iss.severity),
      ("code", Lean.Json.str iss.code),
      ("message", Lean.Json.str iss.message)
    ]
  Lean.Json.mkObj [
    ("source_path", Lean.Json.str r.sourcePath),
    ("kernel_name", Lean.Json.str r.kernelName),
    ("target_arch", Lean.Json.str r.targetArch),
    ("num_vgpr", Lean.Json.num r.numVgpr),
    ("num_agpr", Lean.Json.num r.numAgpr),
    ("num_sgpr", Lean.Json.num r.numSgpr),
    ("lds_bytes", Lean.Json.num r.ldsBytes),
    ("scratch_bytes", Lean.Json.num r.scratchBytes),
    ("waves_per_simd", Lean.Json.num r.wavesPerSimd),
    ("instr_count", Lean.Json.num r.instrCount),
    ("issues", Lean.Json.arr issJson),
    ("cert_path", jsonOptStr r.certPath),
    ("lean_checked", Lean.Json.bool r.leanChecked),
    ("lean_output", Lean.Json.str r.leanOutput),
    ("verdict", Lean.Json.str r.verdict)
  ]

def verifyAmdgpu (asmPath outDir : System.FilePath) (runLean : Bool := true)
    (repoRoot : System.FilePath) : IO VerifyAmdgpuResult := do
  let ir ← parseAmdgpuAsm asmPath
  if ir.hasFailures then
    return {
      sourcePath := asmPath.toString, kernelName := ir.kernelName, targetArch := ir.targetArch,
      numVgpr := ir.numVgpr, numAgpr := ir.numAgpr, numSgpr := ir.numSgpr,
      ldsBytes := ir.ldsBytes, scratchBytes := ir.scratchBytes, wavesPerSimd := ir.wavesPerSimd,
      instrCount := ir.instrs.size, issues := ir.issues, certPath := none,
      leanChecked := false, leanOutput := "", verdict := "FAIL"
    }
  let certFile ← emitAmdgpuCertLean ir (outDir / s!"{ir.kernelName}_AMDGPU_Cert.lean")
  let mut leanChecked := false
  let mut leanOutput := ""
  let mut verdict := "CHECKED_STATIC_ONLY"
  if runLean then
    let (ok, lout) ← runLeanCert certFile repoRoot
    leanChecked := true
    leanOutput := lout
    verdict := if ok then "PROVED" else "ERROR"
  return {
    sourcePath := asmPath.toString, kernelName := ir.kernelName, targetArch := ir.targetArch,
    numVgpr := ir.numVgpr, numAgpr := ir.numAgpr, numSgpr := ir.numSgpr,
    ldsBytes := ir.ldsBytes, scratchBytes := ir.scratchBytes, wavesPerSimd := ir.wavesPerSimd,
    instrCount := ir.instrs.size, issues := ir.issues, certPath := some certFile.toString,
    leanChecked := leanChecked, leanOutput := leanOutput, verdict := verdict
  }

structure VerifyAmdgpuOptResult where
  beforeAsm : String
  afterAsm : String
  nS : Nat
  nV : Nat
  nA : Nat
  optKind : Option String
  certPath : Option String
  verdict : String
  reason : String
  leanChecked : Bool
  leanOutput : String

def VerifyAmdgpuOptResult.toJson (r : VerifyAmdgpuOptResult) : Lean.Json :=
  Lean.Json.mkObj [
    ("before_asm", Lean.Json.str r.beforeAsm),
    ("after_asm", Lean.Json.str r.afterAsm),
    ("n_s", Lean.Json.num r.nS),
    ("n_v", Lean.Json.num r.nV),
    ("n_a", Lean.Json.num r.nA),
    ("opt_kind", jsonOptStr r.optKind),
    ("cert_path", jsonOptStr r.certPath),
    ("verdict", Lean.Json.str r.verdict),
    ("reason", Lean.Json.str r.reason),
    ("lean_checked", Lean.Json.bool r.leanChecked),
    ("lean_output", Lean.Json.str r.leanOutput)
  ]

def verifyAmdgpuOpt (beforeS afterS outDir : System.FilePath) (divisor? : Option Nat := none)
    (runLean : Bool := true) (repoRoot : System.FilePath) : IO VerifyAmdgpuOptResult := do
  let before ← parseAmdgpuAsm beforeS
  let after ← parseAmdgpuAsm afterS
  let nS := max before.nS after.nS
  let nV := max before.nV after.nV
  let nA := max before.nA after.nA
  let bStem := beforeS.fileStem.getD "before"
  let aStem := afterS.fileStem.getD "after"
  let ident := sanitizeIdent s!"{bStem}_to_{aStem}"
  IO.FS.createDirAll outDir
  let certPath := outDir / s!"{ident}_amdgpu_opt.lean"

  let mkFail (optK? : Option String) (msg : String) : VerifyAmdgpuOptResult := {
    beforeAsm := beforeS.toString, afterAsm := afterS.toString, nS := nS, nV := nV, nA := nA,
    optKind := optK?, certPath := none, verdict := "FAIL", reason := msg,
    leanChecked := false, leanOutput := ""
  }

  if before.hasFailures || after.hasFailures then
    let errs := (before.issues ++ after.issues).filter (·.severity == "FAIL") |>.toList.map (·.message)
    return mkFail none (String.intercalate "; " errs)

  if let some divisor := divisor? then
    let mut pair? : Option (Cdna3InstrIR × Cdna3InstrIR) := none
    for idx in List.range (after.instrs.size - 1) do
      let a0 := after.instrs[idx]!
      let a1 := after.instrs[idx + 1]!
      if a0.op == "v_mul_hi_u32_imm" && a1.op == "v_lshrrev_b32_imm" then
        pair? := some (a0, a1)
        break
    let some (p0, p1) := pair?
      | return mkFail (some "cdna3_fast_div32") "Could not locate [v_mul_hi_u32_imm, v_lshrrev_b32_imm] in target assembly."
    let dst := p0.args[0]!; let src := p0.args[1]!; let m := p0.args[2]!
    let dst2 := p1.args[0]!; let src2 := p1.args[1]!; let shift := p1.args[2]!
    if dst2 != dst || src2 != dst then
      return mkFail (some "cdna3_fast_div32")
        s!"Expected v_lshrrev_b32_imm dst=v{dst}, src=v{dst}, found dst=v{dst2}, src=v{src2}."
    if let .error msg := checkGranlundMontgomeryMsg divisor m shift then
      return mkFail (some "cdna3_fast_div32") msg

    let leanSrc := String.intercalate "\n" [
      "/- Auto-generated by RoofLeanTool/AmdgpuAsm.lean -/",
      "module",
      "",
      "public import RoofLean.AMDGPU.Cdna3",
      "",
      "@[expose] public section",
      "",
      s!"namespace RoofLean.Generated.AMDGPUOpt.{ident}",
      "",
      "open RoofLean.AMDGPU",
      "",
      s!"theorem verified_cdna3_div_pass (s : Wave64State {nS} {nV} {nA}) :",
      "    ∃ sOut cNew,",
      s!"      sOut = setVgprLane s ⟨{dst}, by decide⟩ (fun _ v => v ⟨{src}, by decide⟩ / {divisor}) ∧",
      s!"      Cdna3ProgExec [.v_mul_hi_u32_imm ⟨{dst}, by decide⟩ ⟨{src}, by decide⟩ {m},",
      s!"                     .v_lshrrev_b32_imm ⟨{dst}, by decide⟩ ⟨{dst}, by decide⟩ {shift}] s sOut cNew ∅ ∧",
      "      cNew.instrCount = 2 ∧",
      "      cNew.cycles = 6 ∧",
      "      cNew.scratchBytes = 0 :=",
      "  cdna3_fastDiv32_certified",
      s!"    ⟨{dst}, by decide⟩ ⟨{src}, by decide⟩ {divisor} {m} {shift}",
      "    (by decide) (by decide) (by decide) s",
      "",
      s!"end RoofLean.Generated.AMDGPUOpt.{ident}",
      ""
    ]
    IO.FS.writeFile certPath leanSrc
    let reason := s!"Verified CDNA3 Wave64 fastDiv32 (d={divisor}, m={m}, shift={shift}, 6 cycles, 0 spills)"
    let mut verdict := "EMITTED"; let mut leanChecked := false; let mut leanOutput := ""
    if runLean then
      let (ok, lout) ← runLeanCert certPath repoRoot
      leanChecked := true; leanOutput := lout
      verdict := if ok then "PROVED" else "ERROR"
    return {
      beforeAsm := beforeS.toString, afterAsm := afterS.toString, nS := nS, nV := nV, nA := nA,
      optKind := some "cdna3_fast_div32", certPath := some certPath.toString,
      verdict := verdict, reason := reason, leanChecked := leanChecked, leanOutput := leanOutput
    }

  let (diffA, diffB) := stripMatchingAmdgpuEdges before.instrs after.instrs
  if diffA.size == 4 && diffB.size == 1 &&
     diffA.all (·.op == "global_load_dword") && diffB[0]!.op == "global_load_dwordx4" then
    let d0 := diffA[0]!.args[0]!; let a0lo := diffA[0]!.args[1]!; let a0hi := diffA[0]!.args[2]!
    let d1 := diffA[1]!.args[0]!; let a1lo := diffA[1]!.args[1]!; let a1hi := diffA[1]!.args[2]!
    let d2 := diffA[2]!.args[0]!; let a2lo := diffA[2]!.args[1]!; let a2hi := diffA[2]!.args[2]!
    let d3 := diffA[3]!.args[0]!; let a3lo := diffA[3]!.args[1]!; let a3hi := diffA[3]!.args[2]!
    let b := diffB[0]!.args
    let v0 := b[0]!; let v1 := b[1]!; let v2 := b[2]!; let v3 := b[3]!; let valo := b[4]!; let vahi := b[5]!
    if (d0, d1, d2, d3, a0lo, a0hi) != (v0, v1, v2, v3, valo, vahi) then
      return mkFail (some "cdna3_global_load_dwordx4")
        "Register operand mismatch between 4x global_load_dword and global_load_dwordx4."
    if [a1lo, a1hi, a2lo, a2hi, a3lo, a3hi].contains d0 ||
       [a2lo, a2hi, a3lo, a3hi].contains d1 || [a3lo, a3hi].contains d2 then
      return mkFail (some "cdna3_global_load_dwordx4")
        "Destination VGPR clobbers later scalar address register pair; vectorization unsound."
    let leanSrc := String.intercalate "\n" [
      "/- Auto-generated by RoofLeanTool/AmdgpuAsm.lean -/",
      "module",
      "",
      "public import RoofLean.AMDGPU.Cdna3",
      "",
      "@[expose] public section",
      "",
      s!"namespace RoofLean.Generated.AMDGPUOpt.{ident}",
      "",
      "open RoofLean.Machine",
      "open RoofLean.AMDGPU",
      "",
      s!"theorem verified_cdna3_dwordx4_pass (s : Wave64State {nS} {nV} {nA})",
      s!"    (hib : ∀ l : Fin 64, InBoundsHbm4 s.hbmSize (pairAddr64 (s.vgpr l ⟨{a0lo}, by decide⟩) (s.vgpr l ⟨{a0hi}, by decide⟩)))",
      s!"    (h1 : ∀ l : Fin 64, (pairAddr64 (s.vgpr l ⟨{a1lo}, by decide⟩) (s.vgpr l ⟨{a1hi}, by decide⟩)).toNat = (pairAddr64 (s.vgpr l ⟨{a0lo}, by decide⟩) (s.vgpr l ⟨{a0hi}, by decide⟩)).toNat + 1)",
      s!"    (h2 : ∀ l : Fin 64, (pairAddr64 (s.vgpr l ⟨{a2lo}, by decide⟩) (s.vgpr l ⟨{a2hi}, by decide⟩)).toNat = (pairAddr64 (s.vgpr l ⟨{a0lo}, by decide⟩) (s.vgpr l ⟨{a0hi}, by decide⟩)).toNat + 2)",
      s!"    (h3 : ∀ l : Fin 64, (pairAddr64 (s.vgpr l ⟨{a3lo}, by decide⟩) (s.vgpr l ⟨{a3hi}, by decide⟩)).toNat = (pairAddr64 (s.vgpr l ⟨{a0lo}, by decide⟩) (s.vgpr l ⟨{a0hi}, by decide⟩)).toNat + 3) :",
      "    ∃ sOut cOld cNew,",
      "      Cdna3ProgExec",
      s!"        [ .global_load_dword ⟨{d0}, by decide⟩ ⟨{a0lo}, by decide⟩ ⟨{a0hi}, by decide⟩,",
      s!"          .global_load_dword ⟨{d1}, by decide⟩ ⟨{a1lo}, by decide⟩ ⟨{a1hi}, by decide⟩,",
      s!"          .global_load_dword ⟨{d2}, by decide⟩ ⟨{a2lo}, by decide⟩ ⟨{a2hi}, by decide⟩,",
      s!"          .global_load_dword ⟨{d3}, by decide⟩ ⟨{a3lo}, by decide⟩ ⟨{a3hi}, by decide⟩ ] s sOut cOld ∅ ∧",
      s!"      Cdna3ProgExec [.global_load_dwordx4 ⟨{d0}, by decide⟩ ⟨{d1}, by decide⟩ ⟨{d2}, by decide⟩ ⟨{d3}, by decide⟩ ⟨{a0lo}, by decide⟩ ⟨{a0hi}, by decide⟩] s sOut cNew ∅ ∧",
      "      cNew.instrCount * 4 = cOld.instrCount ∧",
      "      cNew.cycles * 4 = cOld.cycles ∧",
      "      cNew.vmcntIssued * 4 = cOld.vmcntIssued ∧",
      "      cNew.hw.hbmReadElems = cOld.hw.hbmReadElems :=",
      "  cdna3_global_load_dwordx4_certified",
      s!"    ⟨{d0}, by decide⟩ ⟨{d1}, by decide⟩ ⟨{d2}, by decide⟩ ⟨{d3}, by decide⟩",
      s!"    ⟨{a0lo}, by decide⟩ ⟨{a0hi}, by decide⟩ ⟨{a1lo}, by decide⟩ ⟨{a1hi}, by decide⟩",
      s!"    ⟨{a2lo}, by decide⟩ ⟨{a2hi}, by decide⟩ ⟨{a3lo}, by decide⟩ ⟨{a3hi}, by decide⟩",
      "    s hib h1 h2 h3",
      "    ⟨by decide, by decide⟩ ⟨by decide, by decide⟩ ⟨by decide, by decide⟩",
      "    ⟨by decide, by decide⟩ ⟨by decide, by decide⟩ ⟨by decide, by decide⟩",
      "",
      s!"end RoofLean.Generated.AMDGPUOpt.{ident}",
      ""
    ]
    IO.FS.writeFile certPath leanSrc
    let reason := "Verified 4x global_load_dword -> global_load_dwordx4 (4x instr/cycles/vmcnt reduction)"
    let mut verdict := "EMITTED"; let mut leanChecked := false; let mut leanOutput := ""
    if runLean then
      let (ok, lout) ← runLeanCert certPath repoRoot
      leanChecked := true; leanOutput := lout
      verdict := if ok then "PROVED" else "ERROR"
    return {
      beforeAsm := beforeS.toString, afterAsm := afterS.toString, nS := nS, nV := nV, nA := nA,
      optKind := some "cdna3_global_load_dwordx4", certPath := some certPath.toString,
      verdict := verdict, reason := reason, leanChecked := leanChecked, leanOutput := leanOutput
    }

  let dbA := String.intercalate ", " (diffA.toList.map (·.op))
  let dbB := String.intercalate ", " (diffB.toList.map (·.op))
  return mkFail none s!"Unrecognized AMDGPU optimization diff: before=[{dbA}], after=[{dbB}]"

end RoofLeanTool
