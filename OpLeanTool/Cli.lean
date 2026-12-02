/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

import Lean.Data.Json
import OpLeanTool.Common
import OpLeanTool.GenCdna3Isa
import OpLeanTool.AmdgpuCoDecoder
import OpLeanTool.AmdgpuCfg
import OpLeanTool.AmdgpuAsm
import OpLeanTool.PtxParser
import OpLeanTool.PtxToSimt
import OpLeanTool.EmitLean
import OpLeanTool.NcuReconcile
import OpLeanTool.HopperAudit
import OpLeanTool.TritonAudit
import OpLeanTool.HighLevelAudit
import OpLeanTool.VerifiedTileEmit
import OpLeanTool.TileCodegen
import OpLeanTool.AutoPipeline

namespace OpLeanTool

private def parseFloatArg? (s : String) : Option Float :=
  let t := trimStr s
  if t.isEmpty then none
  else
    match t.toNat? with
    | some n => some n.toFloat
    | none =>
        match splitOnce? t "." with
        | some (a, b) =>
            match a.toNat?, b.toNat? with
            | some iv, some fv =>
                let denom := (Nat.pow 10 b.length).toFloat
                some (iv.toFloat + fv.toFloat / denom)
            | _, _ => none
        | none => none

private structure ParsedArgs where
  pos : Array String := #[]
  kv : List (String × String) := []
  flags : List String := []
  rest : Array String := #[]

private def splitEqArg (s : String) : Option (String × String) :=
  if s.startsWith "--" then splitOnce? s "=" else none

private def parseCliArgs (args : List String) (valueFlags : List String) : Except String ParsedArgs := do
  let mut res : ParsedArgs := {}
  let mut cur := args
  let mut afterSep := false
  while !cur.isEmpty do
    let a := cur.head!
    cur := cur.tail!
    if afterSep then
      res := { res with rest := res.rest.push a }
    else if a == "--" then
      afterSep := true
    else if let some (k, v) := splitEqArg a then
      res := { res with kv := (k, v) :: res.kv }
    else if valueFlags.contains a then
      match cur with
      | [] => throw s!"Missing value for flag {a}"
      | v :: restCur =>
          res := { res with kv := (a, v) :: res.kv }
          cur := restCur
    else if a.startsWith "-" && a != "-" then
      if a == "--json" || a == "--no-lean" || a == "--check-relax" || a == "--certify-binary" || a == "--check-large-tensor" || a == "--list" || a == "--all" || a == "--tileir" || a == "--co" || a == "--self-test" || a == "--help" || a == "-h" then
        res := { res with flags := a :: res.flags }
      else
        throw s!"Unknown flag: {a}"
    else
      res := { res with pos := res.pos.push a }
  return res

private def ParsedArgs.hasFlag (p : ParsedArgs) (f : String) : Bool :=
  p.flags.contains f

private def ParsedArgs.getOpt (p : ParsedArgs) (k : String) : Option String :=
  (p.kv.find? (·.1 == k)).map (·.2)

private def printUsage : IO Unit := do
  IO.println "OpLean Pure Lean 4 GPU Formal Verifier (v0.5)"
  IO.println ""
  IO.println "Usage: oplean <command> [options]"
  IO.println ""
  IO.println "Commands:"
  IO.println "  verify-ptx <ptx_file> [--out DIR] [--json] [--no-lean]"
  IO.println "  certify-kernel <spec_json> [--out DIR] [--json] [--no-lean]"
  IO.println "  lower-ptx <ptx_file> [--out DIR] [--json] [--no-lean]"
  IO.println "  verify-opt <before_ptx> <after_ptx> [--out DIR] [--json] [--no-lean]"
  IO.println "  verify-amdgpu <asm_file> [--out DIR] [--json] [--no-lean]"
  IO.println "  verify-amdgpu-opt <before_s> <after_s> [--divisor N] [--out DIR] [--json] [--no-lean]"
  IO.println "  audit-amdgpu <target_file> [--isa FILE] [--out DIR] [--json] [--no-lean] [--check-relax] [--certify-binary]"
  IO.println "  scan-amdgpu-corpus <corpus_dir> [--isa FILE] [--out DIR] [--report FILE] [--json-out FILE] [--json] [--no-lean] [--check-relax] [--certify-binary]"
  IO.println "  patch-co <in_co> --out <out_co> [--cert-out FILE] [--isa FILE] [--json] [--no-lean]"
  IO.println "  audit-triton <triton_py_or_ttir_file> [--out DIR] [--check-large-tensor] [--json] [--no-lean]"
  IO.println "  audit-dsl-hl <triton_py_or_ttir_file> [--out DIR] [--dtype fp16|bf16|fp32] [--json] [--no-lean]"
  IO.println "  heal <in_py_or_ttir> --out <out_py> [--cert-out DIR] [--dtype fp16|bf16|fp32] [--json] [--no-lean]"
  IO.println "  optimize <in_py_ttir_or_co> --out <out_file> [--cert-out DIR] [--dtype fp16|bf16|fp32] [--max-steps N] [--ptx FILE] [--hw-spec FILE] [--co] [--isa FILE] [--json] [--no-lean]"
  IO.println "  emit-triton (--list | --all [--out DIR] | [--tileir] <kernel> --out FILE)"
  IO.println "  verify-pipeline (<kernel> | --all) [--out DIR] [--ptx FILE] [--hw-spec FILE] [--json] [--no-lean]"
  IO.println "  audit-universal <ptx_s_or_co_file> [--hw-spec FILE] [--out DIR] [--json] [--no-lean]"
  IO.println "  audit-hopper <target_ptx_or_cu> [--out DIR] [--json] [--no-lean]"
  IO.println "  scan-hopper-corpus <corpus_dir> [--out DIR] [--report FILE] [--json-out FILE] [--label NAME] [--json] [--no-lean]"
  IO.println "  export-llm <target_file> [--isa FILE] [--out DIR] [--json] [--check-relax]"
  IO.println "  reconcile-ncu --spec FILE [--from-csv FILE] [--max-hbm-overhead F] [--min-hbm-ratio F] [--json] [-- <cmd...>]"
  IO.println "  gen-cdna3-isa [--xml FILE] [--zip FILE] [--out-json FILE] [--out-lean FILE]"
  IO.println "  gen-cdna4-isa [--xml FILE] [--zip FILE] [--out-json FILE]"
  IO.println "  gen-rdna3-isa [--xml FILE] [--zip FILE] [--out-json FILE] [--out-lean FILE]"
  IO.println "  emit-co (--list | --self-test | --all [--out DIR] [--manifest FILE] | <kernel> [--out FILE] [--manifest FILE]) [--isa FILE]"
  IO.println "  bounds --kernel (tiled_gemm|flash_attention) [--M N] [--N N] [--K N] [--B N] [--d N] [--Br N] [--elem-bytes N]"

private def eprintln (s : String) : IO Unit := do
  (← IO.getStderr).putStrLn s

private def runSubcmd (cmd : String) (rest : List String) (repoRoot : System.FilePath) : IO UInt32 := do
  let defaultOut : System.FilePath := System.FilePath.mk "/tmp/oplean_out"
  let defaultIsa : System.FilePath := repoRoot / "specs" / "amdgpu" / "cdna3_isa_table.json"

  match cmd with
  | "verify-ptx" =>
      let pa ← match parseCliArgs rest ["--out"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      if pa.pos.size != 1 then eprintln "verify-ptx requires <ptx_file>"; return 2
      let ptxFile := System.FilePath.mk pa.pos[0]!
      let outDir := System.FilePath.mk (pa.getOpt "--out" |>.getD defaultOut.toString)
      let res ← verifyPtx ptxFile outDir (!pa.hasFlag "--no-lean") repoRoot
      if pa.hasFlag "--json" then
        IO.println res.toJson.pretty
      else
        IO.println s!"[oplean] {res.verdict}: {res.kernelName} ({res.targetSm})"
        IO.println s!"  stages={res.stages}, shared_bytes={res.sharedBytes}, expect_tx={res.expectTxBytes}, tma={res.tmaBytes}, xor_swizzle={res.usesXorSwizzle}"
        for iss in res.issues do
          IO.println s!"  [{iss.severity}] {ptxFile}:{iss.line} {iss.code}: {iss.message}"
        if let some cp := res.certPath then
          IO.println s!"  lean_cert={cp} (checked={res.leanChecked})"
        if !res.leanOutput.isEmpty then
          IO.println s!"  lean_output: {res.leanOutput}"
      return if res.verdict == "PROVED" || res.verdict == "CHECKED_STATIC_ONLY" then 0
             else if res.verdict == "FAIL" then 1 else 2

  | "certify-kernel" =>
      let pa ← match parseCliArgs rest ["--out"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      if pa.pos.size != 1 then eprintln "certify-kernel requires <spec_json>"; return 2
      let specFile := System.FilePath.mk pa.pos[0]!
      let outDir := System.FilePath.mk (pa.getOpt "--out" |>.getD defaultOut.toString)
      try
        let res ← certifyKernel specFile outDir (!pa.hasFlag "--no-lean") repoRoot
        if pa.hasFlag "--json" then
          IO.println res.toJson.pretty
        else
          let kName := ((res.summary.getObjVal? "kernel").toOption.bind fun v => (v.getStr?).toOption).getD ""
          IO.println s!"[oplean] {res.verdict}: {kName}"
          IO.println s!"  certified_bounds={res.summary.compress}"
          IO.println s!"  lean_cert={res.certPath} (checked={res.leanChecked})"
          if !res.leanOutput.isEmpty then IO.println s!"  lean_output: {res.leanOutput}"
        return if res.verdict == "PROVED" || res.verdict == "EMITTED" then 0 else 2
      catch err =>
        if pa.hasFlag "--json" then
          IO.println (Lean.Json.mkObj [("verdict", Lean.Json.str "ERROR"), ("error", Lean.Json.str (toString err))]).pretty
        else
          eprintln s!"[oplean] ERROR: {err}"
        return 2

  | "lower-ptx" =>
      let pa ← match parseCliArgs rest ["--out"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      if pa.pos.size != 1 then eprintln "lower-ptx requires <ptx_file>"; return 2
      let ptxFile := System.FilePath.mk pa.pos[0]!
      let outDir := System.FilePath.mk (pa.getOpt "--out" |>.getD defaultOut.toString)
      let res ← lowerPtx ptxFile outDir (!pa.hasFlag "--no-lean") repoRoot
      if pa.hasFlag "--json" then
        IO.println res.toJson.pretty
      else
        IO.println s!"[oplean] {res.verdict}: {res.kernelName} ({res.instrCount} SimtInstr)"
        let opsStr := String.intercalate ", " res.ops.toList
        IO.println s!"  ops=[{opsStr}]"
        IO.println s!"  lean_cert={res.certPath} (checked={res.leanChecked})"
        if !res.leanOutput.isEmpty then IO.println s!"  lean_output: {res.leanOutput}"
      return if res.verdict == "PROVED" || res.verdict == "EMITTED" then 0 else 2

  | "verify-opt" =>
      let pa ← match parseCliArgs rest ["--out"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      if pa.pos.size != 2 then eprintln "verify-opt requires <before_ptx> <after_ptx>"; return 2
      let beforeFile := System.FilePath.mk pa.pos[0]!
      let afterFile := System.FilePath.mk pa.pos[1]!
      let outDir := System.FilePath.mk (pa.getOpt "--out" |>.getD defaultOut.toString)
      let res ← verifyOpt beforeFile afterFile outDir (!pa.hasFlag "--no-lean") repoRoot
      if pa.hasFlag "--json" then
        IO.println res.toJson.pretty
      else
        IO.println s!"[oplean] {res.verdict}: {res.optKind.getD "unknown"} -> {res.reason}"
        if let some cp := res.certPath then
          IO.println s!"  lean_cert={cp} (checked={res.leanChecked})"
        if !res.leanOutput.isEmpty then IO.println s!"  lean_output: {res.leanOutput}"
      return if res.verdict == "PROVED" || res.verdict == "EMITTED" then 0
             else if res.verdict == "FAIL" then 1 else 2

  | "verify-amdgpu" =>
      let pa ← match parseCliArgs rest ["--out"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      if pa.pos.size != 1 then eprintln "verify-amdgpu requires <asm_file>"; return 2
      let asmFile := System.FilePath.mk pa.pos[0]!
      let outDir := System.FilePath.mk (pa.getOpt "--out" |>.getD defaultOut.toString)
      let res ← verifyAmdgpu asmFile outDir (!pa.hasFlag "--no-lean") repoRoot
      if pa.hasFlag "--json" then
        IO.println res.toJson.pretty
      else
        IO.println s!"[oplean] {res.verdict}: {res.kernelName} ({res.targetArch})"
        IO.println s!"  vgpr={res.numVgpr}, agpr={res.numAgpr}, sgpr={res.numSgpr}, waves/simd={res.wavesPerSimd}, lds={res.ldsBytes}B, scratch={res.scratchBytes}B, instrs={res.instrCount}"
        for iss in res.issues do
          IO.println s!"  [{iss.severity}] {asmFile}:{iss.line} {iss.code}: {iss.message}"
        if let some cp := res.certPath then
          IO.println s!"  lean_cert={cp} (checked={res.leanChecked})"
        if !res.leanOutput.isEmpty then IO.println s!"  lean_output: {res.leanOutput}"
      return if res.verdict == "PROVED" || res.verdict == "CHECKED_STATIC_ONLY" then 0
             else if res.verdict == "FAIL" then 1 else 2

  | "verify-amdgpu-opt" =>
      let pa ← match parseCliArgs rest ["--out", "--divisor"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      if pa.pos.size != 2 then eprintln "verify-amdgpu-opt requires <before_s> <after_s>"; return 2
      let beforeS := System.FilePath.mk pa.pos[0]!
      let afterS := System.FilePath.mk pa.pos[1]!
      let outDir := System.FilePath.mk (pa.getOpt "--out" |>.getD defaultOut.toString)
      let divisor? := match pa.getOpt "--divisor" with | some ds => ds.toNat? | none => none
      let res ← verifyAmdgpuOpt beforeS afterS outDir divisor? (!pa.hasFlag "--no-lean") repoRoot
      if pa.hasFlag "--json" then
        IO.println res.toJson.pretty
      else
        IO.println s!"[oplean] {res.verdict}: {res.optKind.getD "unknown"} -> {res.reason}"
        if let some cp := res.certPath then
          IO.println s!"  lean_cert={cp} (checked={res.leanChecked})"
        if !res.leanOutput.isEmpty then IO.println s!"  lean_output: {res.leanOutput}"
      return if res.verdict == "PROVED" || res.verdict == "EMITTED" then 0
             else if res.verdict == "FAIL" then 1 else 2

  | "audit-amdgpu" =>
      let pa ← match parseCliArgs rest ["--out", "--isa"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      if pa.pos.size != 1 then eprintln "audit-amdgpu requires <target_file>"; return 2
      let targetFile := System.FilePath.mk pa.pos[0]!
      let outDir := System.FilePath.mk (pa.getOpt "--out" |>.getD defaultOut.toString)
      let isaTable ←
        match pa.getOpt "--isa" with
        | some p => pure (System.FilePath.mk p)
        | none =>
            if (targetFile.extension.getD "").toLower == "co" then
              let arch ← peekAmdgpuElfArch targetFile
              if arch == "gfx1100" then
                pure (repoRoot / "specs" / "amdgpu" / "rdna3_isa_table.json")
              else if arch == "gfx950" then
                let c4 := repoRoot / "specs" / "amdgpu" / "cdna4_isa_table.json"
                if (← c4.pathExists) then pure c4 else pure defaultIsa
              else
                pure defaultIsa
            else
              pure defaultIsa
      let res ← auditAmdgpu targetFile outDir isaTable (!pa.hasFlag "--no-lean") (pa.hasFlag "--check-relax") repoRoot (pa.hasFlag "--certify-binary")
      if pa.hasFlag "--json" then
        IO.println res.toJson.pretty
      else
        IO.println s!"[oplean] {res.verdict}: {res.kernelName} ({res.sourceKind}, {res.proofTarget.getD "FAIL"})"
        IO.println s!"  decode={formatFixed (res.decodeRate * 100.0) 2}%, instrs={res.instrCount}, blocks={res.blockCount}, loops={res.loopHeaders.size}, waves/simd={res.wavesPerSimd} (used_pot={res.wavesPerSimdUsed}), lds={res.ldsBytes}B, scratch={res.scratchBytes}B"
        for iss in res.issues do
          IO.println s!"  [{iss.code}] {iss.loc}: {iss.message}"
        for wf in res.waitcntFindings.extract 0 (min 6 res.waitcntFindings.size) do
          IO.println s!"  [{wf.kind}] blk={wf.block} {wf.loc}: {wf.original} -> {wf.suggested}"
        if let some cp := res.certPath then
          IO.println s!"  lean_cert={cp} (checked={res.leanChecked}, {formatFixed res.leanElapsedS 3}s)"
        if !res.leanOutput.isEmpty then IO.println s!"  lean_output: {res.leanOutput}"
      return if res.verdict == "PROVED" || res.verdict == "EMITTED" then 0
             else if res.verdict == "FAIL" then 1 else 2

  | "scan-amdgpu-corpus" =>
      let pa ← match parseCliArgs rest ["--out", "--report", "--isa", "--json-out"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      if pa.pos.size != 1 then eprintln "scan-amdgpu-corpus requires <corpus_dir>"; return 2
      let corpusDir := System.FilePath.mk pa.pos[0]!
      let outDir := System.FilePath.mk (pa.getOpt "--out" |>.getD defaultOut.toString)
      let isaTable := System.FilePath.mk (pa.getOpt "--isa" |>.getD defaultIsa.toString)
      let report? := (pa.getOpt "--report").map System.FilePath.mk
      let jsonOut? := (pa.getOpt "--json-out").map System.FilePath.mk
      let res ← scanAmdgpuCorpus corpusDir outDir isaTable report? (!pa.hasFlag "--no-lean") (pa.hasFlag "--check-relax") repoRoot jsonOut? (pa.hasFlag "--certify-binary")
      if pa.hasFlag "--json" then
        let outJ := Lean.Json.mkObj [
          ("corpus_dir", Lean.Json.str res.corpusDir),
          ("kernel_count", Lean.Json.num res.kernelCount),
          ("proved_count", Lean.Json.num res.provedCount),
          ("failed_count", Lean.Json.num res.failedCount),
          ("report_path", jsonOptStr res.reportPath),
          ("json_out_path", jsonOptStr res.jsonOutPath),
          ("results", Lean.Json.arr (res.results.map (·.toJson)))
        ]
        IO.println outJ.pretty
      else
        let cSafeCnt := res.results.foldl (fun acc r => if r.verdict != "ERROR" && r.cfgSafe then acc + 1 else acc) 0
        let cRegCnt := res.results.foldl (fun acc r => if r.verdict != "ERROR" && r.cfgRegSafe then acc + 1 else acc) 0
        let spillCnt := res.results.foldl (fun acc r => if r.scratchBytes > 0 then acc + 1 else acc) 0
        let waitK := res.results.foldl (fun acc r => if !r.waitcntFindings.isEmpty then acc + 1 else acc) 0
        IO.println s!"[oplean] scanned {res.kernelCount} kernel(s): proved={res.provedCount}, failed={res.failedCount}, cfg_safe={cSafeCnt}, cfg_reg_safe={cRegCnt}, spills={spillCnt}, waitcnt_opt_kernels={waitK}"
        if res.kernelCount ≤ 30 then
          for r in res.results do
            let nm := (System.FilePath.mk r.sourcePath).fileName.getD r.sourcePath
            IO.println s!"  - {nm}: {r.verdict} ({r.proofTarget.getD "FAIL"}, {r.instrCount} instrs, {r.blockCount} blks, waitcnt_opts={r.waitcntFindings.size}, {formatFixed r.leanElapsedS 3}s)"
        else
          let notable := (res.results.filter fun r =>
            r.scratchBytes > 0 || !r.waitcntFindings.isEmpty || r.verdict == "ERROR" || r.undecodedCount > 0).extract 0 20
          for r in notable do
            let nm := (System.FilePath.mk r.sourcePath).fileName.getD r.sourcePath
            IO.println s!"  - {nm}: {r.verdict} ({r.proofTarget.getD "FAIL"}, dec={formatFixed (r.decodeRate * 100.0) 1}%, scratch={r.scratchBytes}B, waitcnt_opts={r.waitcntFindings.size})"
        if let some rp := res.reportPath then IO.println s!"  report={rp}"
        if let some jp := res.jsonOutPath then IO.println s!"  json_out={jp}"
      return if res.failedCount == 0 then 0 else 1

  | "export-llm" =>
      let pa ← match parseCliArgs rest ["--out", "--isa"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      if pa.pos.size != 1 then eprintln "export-llm requires <target_file>"; return 2
      let targetFile := System.FilePath.mk pa.pos[0]!
      let outDir := System.FilePath.mk (pa.getOpt "--out" |>.getD defaultOut.toString)
      let isaTable ←
        match pa.getOpt "--isa" with
        | some p => pure (System.FilePath.mk p)
        | none =>
            if (targetFile.extension.getD "").toLower == "co" then
              let arch ← peekAmdgpuElfArch targetFile
              if arch == "gfx1100" then
                pure (repoRoot / "specs" / "amdgpu" / "rdna3_isa_table.json")
              else if arch == "gfx950" then
                let c4 := repoRoot / "specs" / "amdgpu" / "cdna4_isa_table.json"
                if (← c4.pathExists) then pure c4 else pure defaultIsa
              else
                pure defaultIsa
            else
              pure defaultIsa
      let _ := pa.hasFlag "--check-relax"
      let res ← exportLlmBundle targetFile outDir isaTable true
      if pa.hasFlag "--json" then
        IO.println res.toJson.pretty
      else
        IO.println s!"[oplean] EXPORT-LLM: {res.kernelName} ({res.targetArch}, {res.verdict})"
        IO.println s!"  instrs={res.instrCount}, blocks={res.blockCount}, reg_hazards={res.regHazardCount}, waitcnt_opts={res.waitcntFindingCount}"
        IO.println s!"  context_json={res.contextJsonPath}"
        IO.println s!"  prompt_md={res.promptMdPath}"
        IO.println s!"  stub_lean={res.stubLeanPath}"
      return 0

  | "reconcile-ncu" =>
      let pa ← match parseCliArgs rest ["--spec", "--from-csv", "--max-hbm-overhead", "--min-hbm-ratio"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      let some specStr := pa.getOpt "--spec"
        | eprintln "reconcile-ncu requires --spec <file.json>"; return 2
      let maxOh := (pa.getOpt "--max-hbm-overhead" |>.bind parseFloatArg?).getD 1.25
      let minRat := (pa.getOpt "--min-hbm-ratio" |>.bind parseFloatArg?).getD 0.85
      let fromCsv? := (pa.getOpt "--from-csv").map System.FilePath.mk
      try
        let rep ← runNcuReconcile (System.FilePath.mk specStr) fromCsv? pa.rest maxOh minRat
        if pa.hasFlag "--json" then
          IO.println rep.toJson.pretty
        else
          IO.println s!"[ncu_reconcile] {rep.verdict}: kernel={rep.kernel}"
          for chk in rep.checks do
            let extra := match chk.ratio? with
              | some r => s!" (ratio={formatFixed r 3})"
              | none => ""
            IO.println s!"  [{chk.status}] {chk.metric}: certified={formatFixed chk.certified 0}, measured={formatFixed chk.measured 0}{extra}"
        return if rep.verdict == "PASS" then 0 else 1
      catch err =>
        eprintln s!"[ncu_reconcile] ERROR: {err}"
        return 2

  | "gen-cdna3-isa" =>
      let pa ← match parseCliArgs rest ["--xml", "--zip", "--out-json", "--out-lean"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      let xml? := (pa.getOpt "--xml").map System.FilePath.mk
      let zip? := (pa.getOpt "--zip").map System.FilePath.mk
      let outJson := System.FilePath.mk (pa.getOpt "--out-json" |>.getD defaultIsa.toString)
      let outLean := System.FilePath.mk (pa.getOpt "--out-lean" |>.getD (repoRoot / "OpLean" / "AMDGPU" / "Cdna3IsaSpec.lean").toString)
      try
        let (cnt, encs, sha) ← runGenCdna3Isa xml? zip? outJson outLean
        IO.println s!"Generated {outJson} and {outLean}; {cnt} instructions, {encs} encodings, sha256={sha}."
        return 0
      catch err =>
        eprintln s!"[gen-cdna3-isa] ERROR: {err}"
        return 2

  | "gen-cdna4-isa" =>
      let pa ← match parseCliArgs rest ["--xml", "--zip", "--out-json"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      let xml? := (pa.getOpt "--xml").map System.FilePath.mk
      let zip? := (pa.getOpt "--zip").map System.FilePath.mk
      let defaultCdna4Isa := repoRoot / "specs" / "amdgpu" / "cdna4_isa_table.json"
      let outJson := System.FilePath.mk (pa.getOpt "--out-json" |>.getD defaultCdna4Isa.toString)
      try
        let (cnt, encs, sha) ← runGenCdna4Isa xml? zip? outJson
        IO.println s!"Generated {outJson}; {cnt} instructions, {encs} encodings, sha256={sha}."
        return 0
      catch err =>
        eprintln s!"[gen-cdna4-isa] ERROR: {err}"
        return 2

  | "patch-co" =>
      let pa ← match parseCliArgs rest ["--out", "--cert-out", "--isa"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      if pa.pos.size != 1 then eprintln "patch-co requires <in_co> --out <out_co>"; return 2
      let some outStr := pa.getOpt "--out"
        | eprintln "patch-co requires --out <out_co>"; return 2
      let inCo := System.FilePath.mk pa.pos[0]!
      let outCo := System.FilePath.mk outStr
      let certOut? := (pa.getOpt "--cert-out").map System.FilePath.mk
      let isaTable ←
        match pa.getOpt "--isa" with
        | some p => pure (System.FilePath.mk p)
        | none =>
            let arch ← peekAmdgpuElfArch inCo
            if arch == "gfx1100" then
              pure (repoRoot / "specs" / "amdgpu" / "rdna3_isa_table.json")
            else if arch == "gfx950" then
              let c4 := repoRoot / "specs" / "amdgpu" / "cdna4_isa_table.json"
              if (← c4.pathExists) then pure c4 else pure defaultIsa
            else
              pure defaultIsa
      try
        let res ← patchAmdgpuCo inCo outCo certOut? isaTable (!pa.hasFlag "--no-lean") repoRoot
        if pa.hasFlag "--json" then
          IO.println res.toJson.pretty
        else
          IO.println s!"[oplean] PATCH-CO {res.verdict}: {res.kernelName} ({res.targetArch}, {res.proofTarget})"
          IO.println s!"  size={res.origByteSize}B -> {res.patchedByteSize}B, patches={res.patchCount} (dead_removed={res.deadRemovedCount}, relaxed={res.relaxedCount}), zero_tcb_binary={res.zeroTcbBinaryCertified}"
          for p in res.patches.extract 0 (min 10 res.patches.size) do
            IO.println s!"  [{p.kind}] word#{p.wordIdx} @0x{toHex p.fileByteOffset}: 0x{toHexPad p.oldWord 8} (`{p.originalAsm}`) -> 0x{toHexPad p.newWord 8} (`{p.patchedAsm}`)"
          if let some cp := res.certPath then
            IO.println s!"  lean_cert={cp} (checked={res.leanChecked}, {formatFixed res.leanElapsedS 3}s)"
          if !res.leanOutput.isEmpty then IO.println s!"  lean_output: {res.leanOutput}"
        return if res.verdict == "PROVED" || res.verdict == "EMITTED" then 0 else 2
      catch err =>
        if pa.hasFlag "--json" then
          IO.println (Lean.Json.mkObj [("verdict", Lean.Json.str "ERROR"), ("error", Lean.Json.str (toString err))]).pretty
        else
          eprintln s!"[patch-co] ERROR: {err}"
        return 2

  | "audit-hopper" =>
      let pa ← match parseCliArgs rest ["--out"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      if pa.pos.size != 1 then eprintln "audit-hopper requires <target_file>"; return 2
      let targetFile := System.FilePath.mk pa.pos[0]!
      let outDir := System.FilePath.mk (pa.getOpt "--out" |>.getD defaultOut.toString)
      try
        let res ← auditHopper targetFile outDir (!pa.hasFlag "--no-lean") repoRoot
        if pa.hasFlag "--json" then
          IO.println res.toJson.pretty
        else
          IO.println s!"[oplean] {res.verdict}: {res.kernelName} ({res.targetArch}, {res.sourceKind})"
          IO.println s!"  blocks={res.blockCount}, loops={res.loopCount}, async_ops={res.opCount} (wgmma={res.wgmmaCount}, wait_group={res.waitGroupCount}, tma_mbar={res.tmaMbarrierCount}), accum_groups={res.accGroupCount}"
          for h in res.hazards do
            IO.println s!"  [{h.code}] line {h.line} (witness={h.witnessVerified}): {h.message}"
          if let some cp := res.certPath then
            IO.println s!"  lean_cert={cp} (checked={res.leanChecked}, {formatFixed res.leanElapsedS 3}s)"
          if !res.leanOutput.isEmpty then IO.println s!"  lean_output: {res.leanOutput}"
        return if res.verdict == "PROVED" || res.verdict == "EMITTED" then 0
               else if res.verdict == "FAIL" then 1 else 2
      catch err =>
        eprintln s!"[audit-hopper] ERROR: {err}"
        return 2

  | "scan-hopper-corpus" =>
      let pa ← match parseCliArgs rest ["--out", "--report", "--json-out", "--label"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      if pa.pos.size != 1 then eprintln "scan-hopper-corpus requires <corpus_dir>"; return 2
      let corpusDir := System.FilePath.mk pa.pos[0]!
      let outDir := System.FilePath.mk (pa.getOpt "--out" |>.getD defaultOut.toString)
      let report? := (pa.getOpt "--report").map System.FilePath.mk
      let jsonOut? := (pa.getOpt "--json-out").map System.FilePath.mk
      let label? := pa.getOpt "--label"
      let res ← scanHopperCorpus corpusDir outDir report? jsonOut? (!pa.hasFlag "--no-lean") repoRoot label?
      if pa.hasFlag "--json" then
        let outJ := Lean.Json.mkObj [
          ("corpus_dir", Lean.Json.str res.corpusDir),
          ("kernel_count", Lean.Json.num res.kernelCount),
          ("proved_count", Lean.Json.num res.provedCount),
          ("failed_count", Lean.Json.num res.failedCount),
          ("results", Lean.Json.arr (res.results.map (·.toJson)))
        ]
        IO.println outJ.pretty
      else
        IO.println s!"[oplean] scanned {res.kernelCount} Hopper/Blackwell kernel(s): proved={res.provedCount}, failed={res.failedCount}"
        for r in res.results do
          let nm := (System.FilePath.mk r.sourcePath).fileName.getD r.sourcePath
          IO.println s!"  - {nm} ({r.targetArch}): {r.verdict} (wgmma={r.wgmmaCount}, wait={r.waitGroupCount}, tma={r.tmaMbarrierCount}, {formatFixed r.leanElapsedS 2}s)"
        if let some rp := res.reportPath then IO.println s!"  report={rp}"
      return if res.failedCount == 0 then 0 else 1

  | "gen-rdna3-isa" =>
      let pa ← match parseCliArgs rest ["--xml", "--zip", "--out-json", "--out-lean"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      let xml? := (pa.getOpt "--xml").map System.FilePath.mk
      let zip? := (pa.getOpt "--zip").map System.FilePath.mk
      let defaultRdna3Isa := repoRoot / "specs" / "amdgpu" / "rdna3_isa_table.json"
      let outJson := System.FilePath.mk (pa.getOpt "--out-json" |>.getD defaultRdna3Isa.toString)
      let outLean := System.FilePath.mk (pa.getOpt "--out-lean" |>.getD (repoRoot / "OpLean" / "AMDGPU" / "Rdna3IsaSpec.lean").toString)
      try
        let (cnt, encs, sha) ← runGenRdna3Isa xml? zip? outJson outLean
        IO.println s!"Generated {outJson} and {outLean}; {cnt} instructions, {encs} encodings, sha256={sha}."
        return 0
      catch err =>
        eprintln s!"[gen-rdna3-isa] ERROR: {err}"
        return 2

  | "emit-co" =>
      let candidateRepo := repoRoot / ".lake" / "build" / "bin" / "oplean_emit"
      let appDir? := (← IO.appPath).parent
      let emitBin ← do
        if (← candidateRepo.pathExists) then pure candidateRepo
        else
          match appDir? with
          | some d =>
              let sib := d / "oplean_emit"
              if (← sib.pathExists) then pure sib else pure candidateRepo
          | none => pure candidateRepo
      if !(← emitBin.pathExists) then
        eprintln s!"[emit-co] ERROR: proof-gated emitter binary not built ({emitBin}). Run `lake build oplean_emit` first."
        return 2
      let out ← IO.Process.output {
        cmd := emitBin.toString
        args := rest.toArray
        cwd := some repoRoot
      }
      if !out.stdout.isEmpty then IO.print out.stdout
      if !out.stderr.isEmpty then (← IO.getStderr).putStr out.stderr
      return out.exitCode

  | "bounds" =>
      let pa ← match parseCliArgs rest ["--kernel", "--M", "--N", "--K", "--B", "--d", "--Br", "--br", "--elem-bytes"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      let kernel := pa.getOpt "--kernel" |>.getD "tiled_gemm"
      let eb := (pa.getOpt "--elem-bytes" |>.bind (·.toNat?)).getD 2
      if kernel == "tiled_gemm" then
        let m := (pa.getOpt "--M" |>.bind (·.toNat?)).getD 2048
        let n := (pa.getOpt "--N" |>.bind (·.toNat?)).getD 2048
        let k := (pa.getOpt "--K" |>.bind (·.toNat?)).getD 2048
        let b := (pa.getOpt "--B" |>.bind (·.toNat?)).getD 64
        IO.println (computeGemmBounds m n k b eb).pretty
        return 0
      else if kernel == "flash_attention" then
        let n := (pa.getOpt "--N" |>.bind (·.toNat?)).getD 4096
        let d := (pa.getOpt "--d" |>.bind (·.toNat?)).getD 128
        let br := ((pa.getOpt "--Br" <|> pa.getOpt "--br") |>.bind (·.toNat?)).getD 64
        IO.println (computeFlashBounds n d br eb).pretty
        return 0
      else
        eprintln s!"Unsupported kernel for bounds: '{kernel}'"
        return 2

  | "audit-triton" =>
      let pa ← match parseCliArgs rest ["--out"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      if pa.pos.size != 1 then eprintln "audit-triton requires <triton_py_or_ttir_file>"; return 2
      let pyFile := System.FilePath.mk pa.pos[0]!
      let outDir := System.FilePath.mk (pa.getOpt "--out" |>.getD defaultOut.toString)
      try
        let results ← auditTritonFile pyFile outDir (!pa.hasFlag "--no-lean") repoRoot (pa.hasFlag "--check-large-tensor")
        if pa.hasFlag "--json" then
          IO.println (Lean.Json.arr (results.map (·.toJson))).pretty
        else
          IO.println s!"[oplean] audited {results.size} Triton kernel(s) in {pyFile}"
          for r in results do
            IO.println s!"  - {r.kernelName} (line {r.startLine}): {r.verdict} (blocks={r.blockCount}, ops={r.opCount}, lean={r.leanChecked}, {formatFixed r.leanElapsedS 2}s)"
            for f in r.findings do
              IO.println s!"    [{f.code}] line {f.line} (blocks={f.witness.blocks}): {f.message}"
        let anyFail := results.any (fun r => r.verdict == "FAIL" || r.verdict == "ERROR")
        return if anyFail then 1 else 0
      catch err =>
        eprintln s!"[audit-triton] ERROR: {err}"
        return 2

  | "audit-dsl-hl" =>
      let pa ← match parseCliArgs rest ["--out", "--dtype"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      if pa.pos.size != 1 then eprintln "audit-dsl-hl requires <triton_py_or_ttir_file>"; return 2
      let pyFile := System.FilePath.mk pa.pos[0]!
      let outDir := System.FilePath.mk (pa.getOpt "--out" |>.getD defaultOut.toString)
      let forcedFmt? : Option OpLean.Tile.HlFloatFmt :=
        match (pa.getOpt "--dtype").map (·.toLower) with
        | some "fp16" | some "float16" => some .fp16
        | some "bf16" | some "bfloat16" => some .bf16
        | some "fp8" => some .fp8
        | some "fp32" | some "float32" => some .fp32
        | some "fp64" | some "float64" => some .fp64
        | _ => none
      try
        let results ← auditHighLevelFile pyFile outDir (!pa.hasFlag "--no-lean") repoRoot forcedFmt?
        if pa.hasFlag "--json" then
          IO.println (Lean.Json.arr (results.map (·.toJson))).pretty
        else
          IO.println s!"[oplean] high-level DSL audit: {results.size} kernel(s) in {pyFile}"
          for r in results do
            IO.println s!"  - {r.kernelName} (line {r.startLine}): {r.verdict} (blocks={r.blockCount}, ops={r.opCount}, lean={r.leanChecked}, {formatFixed r.leanElapsedS 2}s)"
            for f in r.findings do
              IO.println s!"    [{f.code}] line {f.line} (blocks={f.blocks}): {f.message}"
        let anyFail := results.any (fun r => r.verdict == "FAIL" || r.verdict == "ERROR")
        return if anyFail then 1 else 0
      catch err =>
        eprintln s!"[audit-dsl-hl] ERROR: {err}"
        return 2

  | "audit-universal" =>
      let pa ← match parseCliArgs rest ["--hw-spec", "--out"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      if pa.pos.size != 1 then eprintln "audit-universal requires <ptx_s_or_co_file>"; return 2
      let srcFile := System.FilePath.mk pa.pos[0]!
      let defaultSpec := repoRoot / "specs" / "hardware" / "nvidia_sm90a.json"
      let specFile := System.FilePath.mk (pa.getOpt "--hw-spec" |>.getD defaultSpec.toString)
      let outDir := System.FilePath.mk (pa.getOpt "--out" |>.getD defaultOut.toString)
      try
        let res ← auditUniversalFile srcFile specFile outDir (!pa.hasFlag "--no-lean") repoRoot
        if pa.hasFlag "--json" then
          IO.println res.toJson.pretty
        else
          IO.println s!"[oplean] {res.verdict}: {srcFile} ({res.archName}, lean={res.leanChecked}, {formatFixed res.leanElapsedS 2}s)"
          for f in res.findings do
            IO.println s!"  [{f.code}] line {f.line}: {f.message}"
        return if res.verdict == "PROVED" || res.verdict == "EMITTED" then 0 else 1
      catch err =>
        eprintln s!"[audit-universal] ERROR: {err}"
        return 2

  | "emit-triton" =>
      let pa ← match parseCliArgs rest ["--out"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      if pa.hasFlag "--tileir" then
        if pa.hasFlag "--list" then
          for tk in OpLean.Tile.allMathTileKernels do
            let c := tk.costModel
            IO.println s!"{tk.name}  (passes={c.hbmPasses}, rBytes={c.hbmReadBytes}, wBytes={c.hbmWriteBytes}, ops={c.opCount})"
          return 0
        else if pa.hasFlag "--all" then
          let outDir := System.FilePath.mk (pa.getOpt "--out" |>.getD (defaultOut / "tileir_triton").toString)
          IO.FS.createDirAll outDir
          for tk in OpLean.Tile.allMathTileKernels do
            let outFile := outDir / s!"{tk.name}.py"
            IO.FS.writeFile outFile (emitTileKernelTriton tk)
            IO.println s!"[oplean] EMIT-TRITON-TILEIR: {tk.name} -> {outFile}"
          return 0
        else if pa.pos.size == 1 then
          let kName := pa.pos[0]!
          let some tk := OpLean.Tile.findMathTileKernel? kName
            | eprintln s!"[emit-triton] Unknown MathTileKernel: '{kName}'"; return 2
          let outFile := System.FilePath.mk (pa.getOpt "--out" |>.getD (defaultOut / s!"{kName}.py").toString)
          if let some p := outFile.parent then IO.FS.createDirAll p
          IO.FS.writeFile outFile (emitTileKernelTriton tk)
          IO.println s!"[oplean] EMIT-TRITON-TILEIR: {kName} -> {outFile}"
          return 0
        else
          eprintln "emit-triton --tileir requires (--list | --all [--out DIR] | <kernel> [--out FILE])"
          return 2
      else if pa.hasFlag "--list" then
        for vk in OpLean.Tile.allVerifiedTileKernels do
          IO.println s!"{vk.config.name}  ({vk.mathTheoremName}; HBM passes {vk.hbmPassesOriginal} -> {vk.hbmPassesVerified})"
        return 0
      else if pa.hasFlag "--all" then
        let outDir := System.FilePath.mk (pa.getOpt "--out" |>.getD (defaultOut / "verified_triton").toString)
        let emitted ← emitVerifiedTileAll outDir
        for (nm, path) in emitted do
          IO.println s!"[oplean] EMIT-TRITON: {nm} -> {path}"
        return 0
      else if pa.pos.size == 1 then
        let kName := pa.pos[0]!
        let some vk := OpLean.Tile.findVerifiedTileKernel? kName
          | eprintln s!"[emit-triton] Unknown VerifiedTileKernel: '{kName}'"; return 2
        let outFile := System.FilePath.mk (pa.getOpt "--out" |>.getD (defaultOut / s!"{kName}.py").toString)
        if let some p := outFile.parent then IO.FS.createDirAll p
        IO.FS.writeFile outFile (emitVerifiedTileTritonPy vk)
        IO.println s!"[oplean] EMIT-TRITON: {kName} -> {outFile}"
        return 0
      else
        eprintln "emit-triton requires (--list | --all [--out DIR] | <kernel> [--out FILE])"
        return 2

  | "verify-pipeline" =>
      let pa ← match parseCliArgs rest ["--out", "--ptx", "--hw-spec"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      let kernelOpt? : Option String :=
        if pa.hasFlag "--all" then none
        else if pa.pos.size == 1 then some pa.pos[0]!
        else none
      if !pa.hasFlag "--all" && pa.pos.size != 1 then
        eprintln "verify-pipeline requires (<kernel> | --all) [--out DIR] [--ptx FILE] [--hw-spec FILE]"
        return 2
      let outDir := System.FilePath.mk (pa.getOpt "--out" |>.getD (defaultOut / "verified_pipeline").toString)
      let ptx? := (pa.getOpt "--ptx").map System.FilePath.mk
      let hwSpec? := (pa.getOpt "--hw-spec").map System.FilePath.mk
      try
        let (hlAudits, uniRes?) ← runVerifiedPipeline kernelOpt? outDir (!pa.hasFlag "--no-lean") repoRoot ptx? hwSpec?
        if pa.hasFlag "--json" then
          let jObj := Lean.Json.mkObj [
            ("hl_audits", Lean.Json.arr (hlAudits.map (·.toJson))),
            ("universal_audit", match uniRes? with | some u => u.toJson | none => Lean.Json.null)
          ]
          IO.println jObj.pretty
        else
          IO.println s!"[oplean] VERIFY-PIPELINE: {hlAudits.size} kernel(s) emitted & round-trip audited"
          for r in hlAudits do
            IO.println s!"  - {r.kernelName}: {r.verdict} (blocks={r.blockCount}, ops={r.opCount}, lean={r.leanChecked}, {formatFixed r.leanElapsedS 2}s)"
            for f in r.findings do
              IO.println s!"    [{f.code}] line {f.line}: {f.message}"
          if let some u := uniRes? then
            IO.println s!"  - PTX/ISA ({u.archName}): {u.verdict} (lean={u.leanChecked}, {formatFixed u.leanElapsedS 2}s)"
        let hlFail := hlAudits.any (fun r => r.verdict != "PROVED" && r.verdict != "EMITTED")
        let uniFail := match uniRes? with | some u => (u.verdict != "PROVED" && u.verdict != "EMITTED") | none => false
        return if hlFail || uniFail then 1 else 0
      catch err =>
        eprintln s!"[verify-pipeline] ERROR: {err}"
        return 2

  | "heal" =>
      let pa ← match parseCliArgs rest ["--out", "--cert-out", "--dtype"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      if pa.pos.size != 1 then
        eprintln "heal requires <in_py_or_ttir> --out <out_py> [--cert-out DIR] [--dtype fp16|bf16|fp32]"
        return 2
      let inFile := System.FilePath.mk pa.pos[0]!
      let stem := sanitizeIdent (inFile.fileStem.getD "healed_kernel")
      let outFile := System.FilePath.mk (pa.getOpt "--out" |>.getD (defaultOut / s!"{stem}_healed.py").toString)
      let certDir := System.FilePath.mk (pa.getOpt "--cert-out" |>.getD (defaultOut / "heal_certs").toString)
      let forcedFmt? : Option OpLean.Tile.HlFloatFmt :=
        match (pa.getOpt "--dtype").map (·.toLower) with
        | some "fp16" | some "float16" => some .fp16
        | some "bf16" | some "bfloat16" => some .bf16
        | some "fp32" | some "float32" => some .fp32
        | _ => none
      try
        let res ← healFile inFile outFile certDir forcedFmt? (!pa.hasFlag "--no-lean") repoRoot
        if pa.hasFlag "--json" then
          IO.println res.toJson.pretty
        else
          IO.println s!"[oplean] HEAL {res.verdict}: {inFile} -> {outFile} (lean={res.leanChecked}, {formatFixed res.leanElapsedS 2}s)"
          IO.println s!"  rewrites=[{String.intercalate ", " res.appliedRewrites.toList}]"
          IO.println s!"  cost: passes {res.costBefore.hbmPasses} -> {res.costAfter.hbmPasses}, ops {res.costBefore.opCount} -> {res.costAfter.opCount}"
          if let some eqp := res.eqCertPath then IO.println s!"  eq_cert={eqp}"
          if let some hlp := res.hlCertPath then IO.println s!"  hl_cert={hlp}"
        return if res.verdict == "HEALED" || res.verdict == "ALREADY_SAFE" || res.verdict == "EMITTED" then 0 else 1
      catch err =>
        if pa.hasFlag "--json" then
          IO.println (Lean.Json.mkObj [("verdict", Lean.Json.str "ERROR"), ("error", Lean.Json.str (toString err))]).pretty
        else
          eprintln s!"[heal] ERROR: {err}"
        return 2

  | "optimize" =>
      let pa ← match parseCliArgs rest ["--out", "--cert-out", "--dtype", "--max-steps", "--ptx", "--hw-spec", "--isa"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      if pa.pos.size != 1 then
        eprintln "optimize requires <in_py_ttir_or_co> --out <out_file> [--cert-out DIR] [--max-steps N] [--ptx FILE] [--hw-spec FILE] [--co]"
        return 2
      let inFile := System.FilePath.mk pa.pos[0]!
      let isCo := pa.hasFlag "--co" || (inFile.extension.getD "").toLower == "co"
      let stem := sanitizeIdent (inFile.fileStem.getD "optimized_kernel")
      let defaultOptOut := if isCo then defaultOut / s!"{stem}_opt.co" else defaultOut / s!"{stem}_opt.py"
      let outFile := System.FilePath.mk (pa.getOpt "--out" |>.getD defaultOptOut.toString)
      let certDir := System.FilePath.mk (pa.getOpt "--cert-out" |>.getD (defaultOut / "opt_certs").toString)
      let maxSteps := (pa.getOpt "--max-steps").bind (·.toNat?) |>.getD 4
      let ptx? := (pa.getOpt "--ptx").map System.FilePath.mk
      let hwSpec? := (pa.getOpt "--hw-spec").map System.FilePath.mk
      let isa? := (pa.getOpt "--isa").map System.FilePath.mk
      let forcedFmt? : Option OpLean.Tile.HlFloatFmt :=
        match (pa.getOpt "--dtype").map (·.toLower) with
        | some "fp16" | some "float16" => some .fp16
        | some "bf16" | some "bfloat16" => some .bf16
        | some "fp32" | some "float32" => some .fp32
        | _ => none
      try
        let res ← optimizeFile inFile outFile certDir forcedFmt? maxSteps ptx? hwSpec? isCo isa? (!pa.hasFlag "--no-lean") repoRoot
        if pa.hasFlag "--json" then
          IO.println res.toJson.pretty
        else
          IO.println s!"[oplean] OPTIMIZE {res.verdict}: {inFile} -> {outFile} (lean={res.leanChecked}, {formatFixed res.leanElapsedS 2}s)"
          IO.println s!"  rewrites=[{String.intercalate ", " res.appliedRewrites.toList}]"
          IO.println s!"  cost: passes {res.costBefore.hbmPasses} -> {res.costAfter.hbmPasses}, readB {res.costBefore.hbmReadBytes} -> {res.costAfter.hbmReadBytes}, ops {res.costBefore.opCount} -> {res.costAfter.opCount}"
          if let some eqp := res.eqCertPath then IO.println s!"  eq_cert={eqp}"
          if let some hlp := res.hlCertPath then IO.println s!"  hl_cert={hlp}"
        return if res.verdict == "PROVED" || res.verdict == "EMITTED" then 0 else 1
      catch err =>
        if pa.hasFlag "--json" then
          IO.println (Lean.Json.mkObj [("verdict", Lean.Json.str "ERROR"), ("error", Lean.Json.str (toString err))]).pretty
        else
          eprintln s!"[optimize] ERROR: {err}"
        return 2

  | other =>
      eprintln s!"Unknown subcommand: '{other}'"
      printUsage
      return 2

def cliMain (args : List String) (repoRoot? : Option System.FilePath := none) : IO UInt32 := do
  match args with
  | [] => printUsage; return 2
  | cmd :: rest =>
      if cmd == "--help" || cmd == "-h" then
        printUsage
        return 0
      let root ← match repoRoot? with | some r => pure r | none => discoverRepoRoot
      runSubcmd cmd rest root

end OpLeanTool
