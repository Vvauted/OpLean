/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

import Lean.Data.Json
import Std.Data.HashMap
import RoofLeanTool.Common

namespace RoofLeanTool

def ncuMetrics : Array String := #[
  "dram__bytes_read.sum",
  "dram__bytes_write.sum",
  "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
  "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum"
]

structure CertifiedBounds where
  kernel : String
  hbmReadBytes : Float
  hbmWriteBytes : Float
  hbmTotalBytes : Float
  expectedBankConflicts : Float
  deriving Inhabited

def computeGemmBounds (M N K B : Nat) (elemBytes : Nat := 2) : Lean.Json :=
  let naiveReads := 2 * M * N * K * elemBytes
  let tiledReads := (M / B) * (N / B) * (K / B) * (2 * B * B) * elemBytes
  let writes := M * N * elemBytes
  let flops := 2 * M * N * K
  Lean.Json.mkObj [
    ("kernel", Lean.Json.str "tiled_gemm"),
    ("naive_hbm_read_bytes", jsonFloat naiveReads.toFloat),
    ("tiled_hbm_read_bytes", jsonFloat tiledReads.toFloat),
    ("hbm_write_bytes", jsonFloat writes.toFloat),
    ("tiled_hbm_total_bytes", jsonFloat (tiledReads + writes).toFloat),
    ("flops", jsonFloat flops.toFloat),
    ("read_compression_factor", jsonFloat B.toFloat),
    ("naive_read_ai", jsonFloat (flops.toFloat / naiveReads.toFloat)),
    ("tiled_read_ai", jsonFloat (flops.toFloat / tiledReads.toFloat))
  ]

def computeFlashBounds (N d : Nat) (Br : Nat := 64) (elemBytes : Nat := 2) : Lean.Json :=
  let Tr := N / Br
  let stdReads := (3 * N * d + 2 * N * N) * elemBytes
  let stdWrites := (N * d + 2 * N * N) * elemBytes
  let flashReads := (N * d + 2 * Tr * N * d) * elemBytes
  let flashWrites := N * d * elemBytes
  Lean.Json.mkObj [
    ("kernel", Lean.Json.str "flash_attention"),
    ("std_hbm_total_bytes", jsonFloat (stdReads + stdWrites).toFloat),
    ("flash_hbm_read_bytes", jsonFloat flashReads.toFloat),
    ("flash_hbm_write_bytes", jsonFloat flashWrites.toFloat),
    ("flash_hbm_total_bytes", jsonFloat (flashReads + flashWrites).toFloat),
    ("hbm_reduction_ratio", jsonFloat ((stdReads + stdWrites).toFloat / (flashReads + flashWrites).toFloat)),
    ("quadratic_writes_eliminated_bytes", jsonFloat (2 * N * N * elemBytes).toFloat)
  ]

private def optNatSpec (spec : Lean.Json) (k : String) (d : Nat) : Nat :=
  ((spec.getObjVal? k).toOption.bind fun v => (v.getNat?).toOption).getD d

def computeCertifiedBounds (spec : Lean.Json) : Except String CertifiedBounds := do
  let kind ← (spec.getObjVal? "kernel").bind (·.getStr?)
  if kind == "transpose" then
    let M ← (spec.getObjVal? "M").bind (·.getNat?)
    let N ← (spec.getObjVal? "N").bind (·.getNat?)
    let eb := optNatSpec spec "elem_bytes" 4
    let rb := (M * N * eb).toFloat
    let wb := (M * N * eb).toFloat
    return { kernel := "transpose", hbmReadBytes := rb, hbmWriteBytes := wb,
             hbmTotalBytes := rb + wb, expectedBankConflicts := 0.0 }
  else if kind == "tiled_gemm" then
    let M ← (spec.getObjVal? "M").bind (·.getNat?)
    let N ← (spec.getObjVal? "N").bind (·.getNat?)
    let K ← (spec.getObjVal? "K").bind (·.getNat?)
    let B := optNatSpec spec "B" 32
    let eb := optNatSpec spec "elem_bytes" 2
    let rb := ((M / B) * (N / B) * (K / B) * (2 * B * B) * eb).toFloat
    let wb := (M * N * eb).toFloat
    return { kernel := "tiled_gemm", hbmReadBytes := rb, hbmWriteBytes := wb,
             hbmTotalBytes := rb + wb, expectedBankConflicts := 0.0 }
  else if kind == "flash_attention" then
    let N ← (spec.getObjVal? "N").bind (·.getNat?)
    let d ← (spec.getObjVal? "d").bind (·.getNat?)
    let Br := optNatSpec spec "Br" 64
    let eb := optNatSpec spec "elem_bytes" 2
    let Tr := N / Br
    let rb := ((N * d + 2 * Tr * N * d) * eb).toFloat
    let wb := (N * d * eb).toFloat
    return { kernel := "flash_attention", hbmReadBytes := rb, hbmWriteBytes := wb,
             hbmTotalBytes := rb + wb, expectedBankConflicts := 0.0 }
  else
    throw s!"Unsupported kernel in spec: '{kind}'"

private def parseCsvRow (line : String) : Array String := Id.run do
  let cs := line.toList.toArray
  let mut fields : Array String := #[]
  let mut cur : List Char := []
  let mut inQuotes := false
  let mut i := 0
  while i < cs.size do
    let c := cs[i]!
    if inQuotes then
      if c == '"' then
        if i + 1 < cs.size && cs[i + 1]! == '"' then
          cur := '"' :: cur
          i := i + 2
          continue
        else
          inQuotes := false
      else
        cur := c :: cur
    else
      if c == '"' then
        inQuotes := true
      else if c == ',' then
        fields := fields.push (String.ofList cur.reverse)
        cur := []
      else
        cur := c :: cur
    i := i + 1
  fields := fields.push (String.ofList cur.reverse)
  return fields

private def parseFloatStr (val : String) : Float :=
  let cleaned := trimStr (val.replace "," "")
  if cleaned.isEmpty then 0.0
  else
    match cleaned.toNat? with
    | some n => n.toFloat
    | none =>
        match splitOnce? cleaned "." with
        | some (intS, fracS) =>
            let iV := (intS.toNat?).getD 0
            let fV := (fracS.toNat?).getD 0
            let denom := (Nat.pow 10 fracS.length).toFloat
            iV.toFloat + (fV.toFloat / denom)
        | none => 0.0

private def scaleUnit (val : Float) (unit : String) : Float :=
  let u := (trimStr unit).toLower
  if u == "" || u == "byte" || u == "bytes" then val
  else if u == "kbyte" || u == "kb" then val * 1024.0
  else if u == "mbyte" || u == "mb" then val * 1024.0 * 1024.0
  else if u == "gbyte" || u == "gb" then val * 1024.0 * 1024.0 * 1024.0
  else val

def parseNcuCsv (csvText : String) : Except String (Std.HashMap String Float) := do
  let rawLines := csvText.splitOn "\n"
  let lines := (rawLines.map trimStr).filter fun ln => !ln.isEmpty && !(ln.startsWith "==PROF==")
  if lines.isEmpty then
    throw "Empty NCU CSV output."
  let arr := lines.toArray
  let mut headerIdx := 0
  for i in List.range arr.size do
    if arr[i]!.contains "Metric Name" || arr[i]!.contains "dram__bytes_read.sum" then
      headerIdx := i
      break
  let headers := parseCsvRow arr[headerIdx]!
  let mut colIdx : Std.HashMap String Nat := Std.HashMap.emptyWithCapacity headers.size
  for i in List.range headers.size do
    colIdx := colIdx.insert (trimStr headers[i]!) i

  let mut totals : Std.HashMap String Float := Std.HashMap.emptyWithCapacity 8
  for m in ncuMetrics do
    totals := totals.insert m 0.0

  if let (some mCol, some vCol) := (colIdx.get? "Metric Name", colIdx.get? "Metric Value") then
    let uCol? := colIdx.get? "Metric Unit"
    for rIdx in [(headerIdx + 1) : arr.size] do
      let row := parseCsvRow arr[rIdx]!
      let metric := trimStr (row[mCol]?.getD "")
      if totals.contains metric then
        let val := parseFloatStr (row[vCol]?.getD "0")
        let unit := match uCol? with | some uc => row[uc]?.getD "" | none => ""
        let scaled := scaleUnit val unit
        totals := totals.insert metric ((totals.getD metric 0.0) + scaled)
  else
    for rIdx in [(headerIdx + 1) : arr.size] do
      let row := parseCsvRow arr[rIdx]!
      for m in ncuMetrics do
        if let some ci := colIdx.get? m then
          let val := parseFloatStr (row[ci]?.getD "0")
          totals := totals.insert m ((totals.getD m 0.0) + val)

  return totals

structure ReconcileCheck where
  metric : String
  certified : Float
  measured : Float
  ratio? : Option Float := none
  status : String
  deriving Inhabited

structure ReconcileReport where
  kernel : String
  verdict : String
  bounds : CertifiedBounds
  dramReadBytes : Float
  dramWriteBytes : Float
  dramTotalBytes : Float
  smemBankConflictsLd : Float
  smemBankConflictsSt : Float
  smemBankConflictsTotal : Float
  checks : Array ReconcileCheck
  deriving Inhabited

def ReconcileReport.toJson (r : ReconcileReport) : Lean.Json :=
  let checksJson := r.checks.map fun chk =>
    let base := [
      ("metric", Lean.Json.str chk.metric),
      ("certified", jsonFloat chk.certified),
      ("measured", jsonFloat chk.measured),
      ("status", Lean.Json.str chk.status)
    ]
    let withRatio := match chk.ratio? with
      | some rat => base ++ [("ratio", jsonFloat rat)]
      | none => base
    Lean.Json.mkObj withRatio
  Lean.Json.mkObj [
    ("kernel", Lean.Json.str r.kernel),
    ("verdict", Lean.Json.str r.verdict),
    ("certified", Lean.Json.mkObj [
      ("hbm_read_bytes", jsonFloat r.bounds.hbmReadBytes),
      ("hbm_write_bytes", jsonFloat r.bounds.hbmWriteBytes),
      ("hbm_total_bytes", jsonFloat r.bounds.hbmTotalBytes),
      ("expected_bank_conflicts", jsonFloat r.bounds.expectedBankConflicts)
    ]),
    ("measured", Lean.Json.mkObj [
      ("dram_read_bytes", jsonFloat r.dramReadBytes),
      ("dram_write_bytes", jsonFloat r.dramWriteBytes),
      ("dram_total_bytes", jsonFloat r.dramTotalBytes),
      ("smem_bank_conflicts_ld", jsonFloat r.smemBankConflictsLd),
      ("smem_bank_conflicts_st", jsonFloat r.smemBankConflictsSt),
      ("smem_bank_conflicts_total", jsonFloat r.smemBankConflictsTotal)
    ]),
    ("checks", Lean.Json.arr checksJson)
  ]

def reconcileCounters (spec : Lean.Json) (counters : Std.HashMap String Float)
    (maxHbmOverhead : Float := 1.25) (minHbmRatio : Float := 0.85) :
    Except String ReconcileReport := do
  let bounds ← computeCertifiedBounds spec
  let measRead := counters.getD "dram__bytes_read.sum" 0.0
  let measWrite := counters.getD "dram__bytes_write.sum" 0.0
  let measTotal := measRead + measWrite
  let bcLd := counters.getD "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum" 0.0
  let bcSt := counters.getD "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum" 0.0
  let measBc := bcLd + bcSt

  let bcOk := measBc ≤ bounds.expectedBankConflicts
  let ratio := if bounds.hbmTotalBytes > 0.0 then measTotal / bounds.hbmTotalBytes else 1.0
  let hbmOk := minHbmRatio ≤ ratio && ratio ≤ maxHbmOverhead
  let passed := bcOk && hbmOk

  let checks := #[
    { metric := "smem_bank_conflicts", certified := bounds.expectedBankConflicts,
      measured := measBc, status := if bcOk then "PASS" else "FAIL" },
    { metric := "hbm_total_bytes", certified := bounds.hbmTotalBytes,
      measured := measTotal, ratio? := some ratio, status := if hbmOk then "PASS" else "FAIL" }
  ]
  return {
    kernel := bounds.kernel, verdict := if passed then "PASS" else "FAIL",
    bounds := bounds, dramReadBytes := measRead, dramWriteBytes := measWrite,
    dramTotalBytes := measTotal, smemBankConflictsLd := bcLd,
    smemBankConflictsSt := bcSt, smemBankConflictsTotal := measBc,
    checks := checks
  }

def runNcuReconcile (specPath : System.FilePath) (fromCsv? : Option System.FilePath)
    (targetCmd : Array String) (maxHbmOverhead : Float := 1.25)
    (minHbmRatio : Float := 0.85) : IO ReconcileReport := do
  let specTxt ← IO.FS.readFile specPath
  let spec ← match Lean.Json.parse specTxt with
    | .ok j => pure j
    | .error e => throw (IO.userError s!"Invalid spec JSON {specPath}: {e}")
  let csvText ← match fromCsv? with
    | some cp => IO.FS.readFile cp
    | none =>
        let cleanCmd := targetCmd.filter (· != "--")
        if cleanCmd.isEmpty then
          throw (IO.userError "Provide --from-csv <file.csv> or `-- <command>` to profile under ncu.")
        let metricsArg := String.intercalate "," ncuMetrics.toList
        let args := #["--csv", "--metrics", metricsArg] ++ cleanCmd
        let out ← IO.Process.output { cmd := "ncu", args := args }
        if out.exitCode != 0 then
          throw (IO.userError (if out.stderr.isEmpty then out.stdout else out.stderr))
        pure out.stdout
  let counters ← match parseNcuCsv csvText with
    | .ok c => pure c
    | .error e => throw (IO.userError e)
  match reconcileCounters spec counters maxHbmOverhead minHbmRatio with
  | .ok rep => return rep
  | .error e => throw (IO.userError e)

end RoofLeanTool
