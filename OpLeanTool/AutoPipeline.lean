/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

import OpLean.Tile.HighLevelSem
import OpLean.Tile.TileIR
import OpLean.Tile.VerifiedRewrite
import OpLeanTool.Common
import OpLeanTool.PythonAst
import OpLeanTool.HighLevelAudit
import OpLeanTool.TileLift
import OpLeanTool.TileCodegen
import OpLeanTool.TritonAudit
import OpLeanTool.AmdgpuCfg

/-!
# Closed-Loop Self-Healing & Cost-Guided Auto-Optimizer (`OpLeanTool.AutoPipeline`)

Unifies the L3 ↔ L2 ↔ L0 verification tower into two closed-loop compilers:
1. **`healFile` (`oplean heal`)**:
   - Lifts `.py` (`@triton.jit`) or `.ttir` kernels to `MathTileKernel`.
   - Runs L2 `solveHlCfgTriePure` + BFS counterexample localization.
   - Applies formally proved `VerifiedTileRewrite` rules (`rewritesForBug`) in a CEGR loop
     until every kernel certifies `HlKernelSafe`.
   - Emits repaired Triton Python via generic `emitTileModuleTriton`, plus:
     (a) `*_eq_cert.lean` proving `opt_i.denoteReal env = orig_i.denoteReal env` via `applyChain_sound`
     (b) `*_hl_cert.lean` live-checking `auditHighLevelFile` on the emitted Python.
2. **`optimizeFile` (`oplean optimize`)**:
   - On `.co` / `--co`: delegates to verified AMDGPU ELF `patchAmdgpuCo`.
   - On `.py` / `.ttir`: auto-heals if unsafe, then runs cost-guided beam search (`TileCost.lt`)
     over `optRewrites` gated by L2 `HlKernelSafe`, emitting optimized Triton + live equational
     and L2 safety certificates + optional L0 PTX `auditUniversalFile` certification.
-/

namespace OpLeanTool

open OpLean.Tile

-- ===========================================================================
-- 1. Lean 4 Serialization for `TileExpr` & `applyChain_sound` Certificates
-- ===========================================================================

private def fmtToLean : HlFloatFmt → String
  | .fp8 => "HlFloatFmt.fp8"
  | .bf16 => "HlFloatFmt.bf16"
  | .fp16 => "HlFloatFmt.fp16"
  | .fp32 => "HlFloatFmt.fp32"
  | .fp64 => "HlFloatFmt.fp64"
  | .int32 => "HlFloatFmt.int32"
  | .int64 => "HlFloatFmt.int64"
  | .boolTy => "HlFloatFmt.boolTy"

private def padToLean : HlPadVal → String
  | .noTail => "HlPadVal.noTail"
  | .zero => "HlPadVal.zero"
  | .one => "HlPadVal.one"
  | .negInf => "HlPadVal.negInf"
  | .posInf => "HlPadVal.posInf"
  | .nonZeroFinite => "HlPadVal.nonZeroFinite"
  | .nanVal => "HlPadVal.nanVal"

private def reduceKindToLean : HlReduceKind → String
  | .sum => "HlReduceKind.sum"
  | .max => "HlReduceKind.max"
  | .min => "HlReduceKind.min"
  | .prod => "HlReduceKind.prod"

private def intLitToLean (n : Int) : String :=
  if n < 0 then s!"({n})" else toString n

private def constValToLean : TileConstVal → String
  | .rat num den => s!"(TileConstVal.rat {intLitToLean num} {den})"
  | .sliceLen => "TileConstVal.sliceLen"
  | .laneIdx => "TileConstVal.laneIdx"
  | .param pid => s!"(TileConstVal.param {pid})"
  | .negInf => "TileConstVal.negInf"
  | .posInf => "TileConstVal.posInf"

private def unaryOpToLean : TileUnaryOp → String
  | .neg => "TileUnaryOp.neg"
  | .abs => "TileUnaryOp.abs"
  | .exp => "TileUnaryOp.exp"
  | .exp2 => "TileUnaryOp.exp2"
  | .log => "TileUnaryOp.log"
  | .log2 => "TileUnaryOp.log2"
  | .sqrt => "TileUnaryOp.sqrt"
  | .rsqrt => "TileUnaryOp.rsqrt"
  | .sigmoid => "TileUnaryOp.sigmoid"
  | .silu => "TileUnaryOp.silu"
  | .cos => "TileUnaryOp.cos"
  | .sin => "TileUnaryOp.sin"

private def binOpToLean : MathBinOp → String
  | .add => "MathBinOp.add"
  | .sub => "MathBinOp.sub"
  | .mul => "MathBinOp.mul"
  | .div => "MathBinOp.div"
  | .max => "MathBinOp.max"
  | .min => "MathBinOp.min"
  | .eq => "MathBinOp.eq"
  | .ne => "MathBinOp.ne"
  | .lt => "MathBinOp.lt"

private def scanOpToLean : TileScanOp → String
  | .cumsumFwd => "TileScanOp.cumsumFwd"
  | .cumsumRev => "TileScanOp.cumsumRev"
  | .cumprodFwd => "TileScanOp.cumprodFwd"
  | .causalOnlineLse => "TileScanOp.causalOnlineLse"

private partial def tileExprToLean : TileExpr → String
  | .input tid fmt hm pad am =>
      s!"(TileExpr.input {tid} {fmtToLean fmt} {hm} {padToLean pad} {am})"
  | .scalarConst val fmt ph =>
      s!"(TileExpr.scalarConst {constValToLean val} {fmtToLean fmt} {padToLean ph})"
  | .broadcast arg am =>
      s!"(TileExpr.broadcast {tileExprToLean arg} {am})"
  | .cast arg fmt =>
      s!"(TileExpr.cast {tileExprToLean arg} {fmtToLean fmt})"
  | .unary op arg =>
      s!"(TileExpr.unary {unaryOpToLean op} {tileExprToLean arg})"
  | .binary op l r =>
      s!"(TileExpr.binary {binOpToLean op} {tileExprToLean l} {tileExprToLean r})"
  | .whereExpr c t f rt =>
      s!"(TileExpr.whereExpr {tileExprToLean c} {tileExprToLean t} {tileExprToLean f} {rt})"
  | .reduce k a kd =>
      s!"(TileExpr.reduce {reduceKindToLean k} {tileExprToLean a} {kd})"
  | .scan k a =>
      s!"(TileExpr.scan {scanOpToLean k} {tileExprToLean a})"
  | .dot l r a fmt =>
      s!"(TileExpr.dot {tileExprToLean l} {tileExprToLean r} {tileExprToLean a} {fmtToLean fmt})"
  | .letBind vid rhs body =>
      s!"(TileExpr.letBind {vid} {tileExprToLean rhs} {tileExprToLean body})"
  | .varRef vid =>
      s!"(TileExpr.varRef {vid})"

/-- Emits a Lean 4 equational certificate proving `opt_i.denoteReal env = orig_i.denoteReal env`
from `applyChain_sound` and kernel-checked definitional equality `by rfl`. -/
def emitRewriteEqCertLean (stem : String)
    (entries : Array (Nat × TileExpr × List String × TileExpr))
    (outPath : System.FilePath) : IO (System.FilePath × Array String) := do
  if let some p := outPath.parent then
    IO.FS.createDirAll p
  let safeStem := sanitizeIdent stem
  let mut lines : Array String := #[
    "import OpLean.Tile.VerifiedRewrite",
    "",
    s!"namespace OpLean.Generated.TileEq.{safeStem}",
    "",
    "open OpLean.Tile",
    ""
  ]
  let mut thmNames : Array String := #[]
  for (idx, origE, rws, optE) in entries do
    let thmNm := s!"out_{idx}_math_equiv"
    thmNames := thmNames.push thmNm
    let chainStr := "[" ++ String.intercalate ", " rws ++ "]"
    lines := lines.push s!"def orig_{idx} : TileExpr :=\n  {tileExprToLean origE}"
    lines := lines.push s!"def opt_{idx} : TileExpr :=\n  {tileExprToLean optE}"
    lines := lines.push s!"def chain_{idx} : List VerifiedTileRewrite := {chainStr}"
    lines := lines.push ""
    lines := lines.push s!"theorem chain_{idx}_eq : applyChain chain_{idx} orig_{idx} = opt_{idx} := by rfl"
    lines := lines.push ""
    lines := lines.push s!"theorem {thmNm} (env : TileRealEnv) :"
    lines := lines.push s!"    opt_{idx}.denoteReal env = orig_{idx}.denoteReal env := by"
    lines := lines.push s!"  rw [← chain_{idx}_eq]"
    lines := lines.push s!"  exact applyChain_sound chain_{idx} env orig_{idx}"
    lines := lines.push ""
  lines := lines.push s!"end OpLean.Generated.TileEq.{safeStem}"
  lines := lines.push ""
  IO.FS.writeFile outPath (String.intercalate "\n" lines.toList)
  return (outPath, thmNames)

-- ===========================================================================
-- 2. L2 Safety Gate & CEGR Counterexample Localization on `MathTileKernel`
-- ===========================================================================

private def findTileFailWitness (spec : HlKernelSpec) : Option (HlFailCode × List Nat) := Id.run do
  if spec.cfg.isEmpty then return none
  let mut queue : Array (Nat × HlExecState × List Nat) := #[(0, {}, [0])]
  let mut visited : Array (Nat × HlExecState) := #[]
  let mut head : Nat := 0
  while head < queue.size && head < 128 do
    let (pc, stIn, path) := queue[head]!
    head := head + 1
    if visited.any (fun (p, s) => p == pc && s == stIn) then
      continue
    visited := visited.push (pc, stIn)
    if let some bb := spec.cfg[pc]? then
      match execHlBlock spec stIn bb.ops with
      | .error failCode =>
          if checkHlFailPath spec path then
            return some (failCode, path)
      | .ok stOut =>
          for s in bb.succs do
            if path.length < 16 then
              queue := queue.push (s, stOut, path ++ [s])
  return none

/-- Returns `none` iff `tk` lowers to an `HlKernelSpec` that passes `solveHlCfgTriePure` +
`checkHlCfgTrieSafe`; otherwise returns `some (failCode, failPath)`. -/
def checkTileKernelL2Safe (tk : MathTileKernel) : Option (HlFailCode × List Nat) :=
  let (spec, _) := tk.lowerToHlSpecWithMap
  match solveHlCfgTriePure spec with
  | some trie =>
      if checkHlCfgTrieSafe spec trie then none
      else some (findTileFailWitness spec |>.getD (.nonCausalScanUnderflow, [0]))
  | none =>
      some (findTileFailWitness spec |>.getD (.nonCausalScanUnderflow, [0]))

private structure KernelTransformTrace where
  kernelName : String
  origKernel : MathTileKernel
  finalKernel : MathTileKernel
  origOutputs : Array TileExpr
  finalOutputs : Array TileExpr
  chains : Array (List String)
  healed : Bool
  remainingBug? : Option HlFailCode := none
  deriving Inhabited

private def sumTileCosts (xs : Array TileCost) : TileCost :=
  xs.foldl TileCost.add {}

private def applyRewriteToKernelOutputs (rw : VerifiedTileRewrite)
    (curOutputs : List (Nat × TileExpr)) (chains : Array (List String)) :
    Option (List (Nat × TileExpr) × Array (List String)) := Id.run do
  let mut changed := false
  let mut newOuts : List (Nat × TileExpr) := []
  let mut newChains := chains
  let mut idx : Nat := 0
  for (tid, expr) in curOutputs do
    let nxt := applyEverywhere rw expr
    if !tileExprBeq expr nxt then
      changed := true
      newOuts := newOuts ++ [(tid, nxt)]
      newChains := newChains.set! idx (chains[idx]! ++ [rw.name])
    else
      newOuts := newOuts ++ [(tid, expr)]
    idx := idx + 1
  if changed then some (newOuts, newChains) else none

/-- Core CEGR self-healing loop on a single `MathTileKernel`. Strictly preserves α-invariance. -/
def healTileKernelCore (tk : MathTileKernel) (maxRounds : Nat := 8) : KernelTransformTrace := Id.run do
  let origOuts := (tk.outputs.map (·.2)).toArray
  let initChains := Array.replicate origOuts.size ([] : List String)
  if (checkTileKernelL2Safe tk).isNone then
    return {
      kernelName := tk.name
      origKernel := tk
      finalKernel := tk
      origOutputs := origOuts
      finalOutputs := origOuts
      chains := initChains
      healed := false
    }

  let mut curTk := tk
  let mut curChains := initChains
  for _ in [0 : maxRounds] do
    match checkTileKernelL2Safe curTk with
    | none =>
        return {
          kernelName := tk.name
          origKernel := tk
          finalKernel := curTk
          origOutputs := origOuts
          finalOutputs := (curTk.outputs.map (·.2)).toArray
          chains := curChains
          healed := true
        }
    | some (failCode, _) =>
        let mut appliedAny := false
        for rw in rewritesForBug failCode do
          if let some (newOuts, newCh) := applyRewriteToKernelOutputs rw curTk.outputs curChains then
            curTk := { curTk with outputs := newOuts }
            curChains := newCh
            appliedAny := true
            break
        if !appliedAny then
          -- Try any bug-fixing rewrite that fires when chained failures mask an inner pattern
          for rw in allVerifiedRewrites do
            if rw.targetBug?.isSome then
              if let some (newOuts, newCh) := applyRewriteToKernelOutputs rw curTk.outputs curChains then
                curTk := { curTk with outputs := newOuts }
                curChains := newCh
                appliedAny := true
                break
        if !appliedAny then
          break

  let rem := (checkTileKernelL2Safe curTk).map (·.1)
  return {
    kernelName := tk.name
    origKernel := tk
    finalKernel := curTk
    origOutputs := origOuts
    finalOutputs := (curTk.outputs.map (·.2)).toArray
    chains := curChains
    healed := rem.isNone
    remainingBug? := rem
  }

-- ===========================================================================
-- 3. Cost-Guided Beam Search Optimizer (Gated by L2 `HlKernelSafe`)
-- ===========================================================================

private structure BeamNode where
  tk : MathTileKernel
  chains : Array (List String)
  cost : TileCost
  deriving Inhabited

private def kernelExprKey (tk : MathTileKernel) (cand : MathTileKernel) : Bool :=
  tk.outputs.length == cand.outputs.length &&
    (List.zip tk.outputs cand.outputs).all fun ((id1, e1), (id2, e2)) =>
      id1 == id2 && tileExprBeq e1 e2

/-- Cost-guided beam search (beam width = 4, depth = `maxSteps`) over `optRewrites`, starting
from `trace.finalKernel`. Every candidate is strictly gated by `checkTileKernelL2Safe`. -/
def optimizeKernelBeam (trace : KernelTransformTrace) (maxSteps : Nat := 4) :
    KernelTransformTrace := Id.run do
  let optPool := allVerifiedRewrites.filter (·.reducesCost)
  let initCost := trace.finalKernel.costModel
  let initNode : BeamNode := {
    tk := trace.finalKernel
    chains := trace.chains
    cost := initCost
  }
  let mut best : BeamNode := initNode
  let mut frontier : Array BeamNode := #[initNode]

  for _ in [0 : maxSteps] do
    let mut nextCands : Array BeamNode := #[]
    for node in frontier do
      for rw in optPool do
        if let some (newOuts, newCh) := applyRewriteToKernelOutputs rw node.tk.outputs node.chains then
          let candTk : MathTileKernel := { node.tk with outputs := newOuts }
          if (checkTileKernelL2Safe candTk).isNone then
            let c := candTk.costModel
            let bn : BeamNode := { tk := candTk, chains := newCh, cost := c }
            if !nextCands.any (fun ex => kernelExprKey ex.tk bn.tk) then
              nextCands := nextCands.push bn
            if TileCost.lt c best.cost then
              best := bn
    if nextCands.isEmpty then
      break
    let sorted := nextCands.qsort (fun a b => TileCost.lt a.cost b.cost)
    frontier := sorted.extract 0 (min 4 sorted.size)

  return {
    trace with
    finalKernel := best.tk
    finalOutputs := (best.tk.outputs.map (·.2)).toArray
    chains := best.chains
  }

-- ===========================================================================
-- 4. Unified Public Pipeline (`healFile`, `optimizeFile`) & JSON Output
-- ===========================================================================

structure AutoPipelineResult where
  mode : String
  verdict : String
  sourcePath : String
  outputPath : Option String := none
  eqCertPath : Option String := none
  hlCertPath : Option String := none
  mathEquivTheorems : Array String := #[]
  leanChecked : Bool := false
  costBefore : TileCost := {}
  costAfter : TileCost := {}
  appliedRewrites : Array String := #[]
  findingsBefore : Array HlFinding := #[]
  findingsAfter : Array HlFinding := #[]
  l0Audit : Option UniversalAuditResult := none
  coPatch : Option PatchCoResult := none
  leanElapsedS : Float := 0.0
  error? : Option String := none
  deriving Inhabited

private def tileCostToJson (c : TileCost) : Lean.Json :=
  Lean.Json.mkObj [
    ("hbm_passes", Lean.Json.num c.hbmPasses),
    ("hbm_read_bytes", Lean.Json.num c.hbmReadBytes),
    ("hbm_write_bytes", Lean.Json.num c.hbmWriteBytes),
    ("total_bytes", Lean.Json.num c.totalBytes),
    ("reduce_count", Lean.Json.num c.reduceCount),
    ("scan_count", Lean.Json.num c.scanCount),
    ("op_count", Lean.Json.num c.opCount)
  ]

private def hlFindingToJson (f : HlFinding) : Lean.Json :=
  Lean.Json.mkObj [
    ("line", Lean.Json.num f.line),
    ("code", Lean.Json.str f.code),
    ("blocks", Lean.Json.arr (f.blocks.toArray.map (fun (b : Nat) => Lean.toJson b))),
    ("message", Lean.Json.str f.message)
  ]

def AutoPipelineResult.toJson (r : AutoPipelineResult) : Lean.Json :=
  let l0Json : Lean.Json :=
    match r.l0Audit with
    | some u => u.toJson
    | none =>
        match r.coPatch with
        | some p => p.toJson
        | none => Lean.Json.null
  Lean.Json.mkObj [
    ("mode", Lean.Json.str r.mode),
    ("verdict", Lean.Json.str r.verdict),
    ("source_path", Lean.Json.str r.sourcePath),
    ("output_path", jsonOptStr r.outputPath),
    ("lean_checked", Lean.Json.bool r.leanChecked),
    ("cert_path", jsonOptStr (r.hlCertPath <|> r.coPatch.bind (·.certPath))),
    ("eq_cert_path", jsonOptStr r.eqCertPath),
    ("math_equiv_theorems", Lean.Json.arr (r.mathEquivTheorems.map Lean.Json.str)),
    ("cost_before", tileCostToJson r.costBefore),
    ("cost_after", tileCostToJson r.costAfter),
    ("applied_rewrites", Lean.Json.arr (r.appliedRewrites.map Lean.Json.str)),
    ("structured_findings", Lean.Json.mkObj [
      ("before", Lean.Json.arr (r.findingsBefore.map hlFindingToJson)),
      ("after", Lean.Json.arr (r.findingsAfter.map hlFindingToJson))
    ]),
    ("l0_audit", l0Json),
    ("lean_elapsed_s", jsonFloat r.leanElapsedS),
    ("error", jsonOptStr r.error?)
  ]

private def liftSourceKernels (inPath : System.FilePath) (forcedFmt? : Option HlFloatFmt) :
    IO (Array MathTileKernel) := do
  let raw ← IO.FS.readFile inPath
  let ext := (inPath.extension.getD "").toLower
  if ext == "ttir" || ext == "mlir" then
    return liftTtirModuleToTileKernels raw
  else
    return liftPySourceToTileKernels raw forcedFmt?

private def runPostTransformCerts (mode : String) (inPath outPyPath certDir : System.FilePath)
    (traces : Array KernelTransformTrace)
    (findingsBefore : Array HlFinding)
    (forcedFmt? : Option HlFloatFmt)
    (runLean : Bool) (repoRoot : System.FilePath)
    (ptxPath? : Option System.FilePath := none)
    (hwSpec? : Option System.FilePath := none) : IO AutoPipelineResult := do
  let stem := sanitizeIdent (inPath.fileStem.getD "tile_kernel")
  let costBefore := sumTileCosts (traces.map (·.origKernel.costModel))
  let costAfter := sumTileCosts (traces.map (·.finalKernel.costModel))

  let mut eqEntries : Array (Nat × TileExpr × List String × TileExpr) := #[]
  let mut appliedSet : Array String := #[]
  let mut gIdx : Nat := 0
  let mut unhealedBugs : Array HlFinding := #[]
  for tr in traces do
    if let some b := tr.remainingBug? then
      unhealedBugs := unhealedBugs.push {
        line := 1
        code := b.tag
        blocks := [0]
        message := s!"Kernel {tr.kernelName} could not auto-heal {b.tag}"
      }
    for i in [0 : tr.origOutputs.size] do
      let ch := tr.chains[i]!
      for rwNm in ch do
        if !appliedSet.contains rwNm then
          appliedSet := appliedSet.push rwNm
      eqEntries := eqEntries.push (gIdx, tr.origOutputs[i]!, ch, tr.finalOutputs[i]!)
      gIdx := gIdx + 1

  let mut headerComments : List String := [
    s!"OpLean v2 {mode} output for {inPath.fileName.getD inPath.toString}"
  ]
  if !appliedSet.isEmpty then
    headerComments := headerComments ++ [
      s!"Applied formally proved rewrites: {String.intercalate ", " appliedSet.toList}"
    ]

  if let some p := outPyPath.parent then
    IO.FS.createDirAll p
  let pySrc := emitTileModuleTriton (traces.map (·.finalKernel)).toList headerComments
  IO.FS.writeFile outPyPath pySrc

  let t0 ← IO.monoMsNow
  let (eqCertPath, thmNames) ←
    emitRewriteEqCertLean s!"{stem}_{mode}" eqEntries (certDir / s!"{stem}_{mode}_eq_cert.lean")

  let cachedEnv? ← if runLean then resolveLakeLeanEnv repoRoot else pure none
  let (eqOk, eqOut) ←
    if runLean then runLeanCertWithEnv eqCertPath repoRoot cachedEnv?
    else pure (true, "")

  let hlAudits ← auditHighLevelFile outPyPath certDir runLean repoRoot forcedFmt?
  let hlCertPath? := hlAudits[0]?.bind (·.certPath)
  let mut findingsAfter : Array HlFinding := unhealedBugs
  for a in hlAudits do
    for f in a.findings do
      findingsAfter := findingsAfter.push f
  let hlAllProved := !hlAudits.isEmpty && hlAudits.all (fun a => a.verdict == "PROVED" && a.leanChecked)
  let hlAllSafeNoLean := !hlAudits.isEmpty && hlAudits.all (fun a => a.safe)

  let l0Res? ←
    match ptxPath? with
    | some ptxFile =>
        let specFile := hwSpec?.getD (repoRoot / "specs" / "hardware" / "nvidia_sm90a.json")
        let u ← auditUniversalFile ptxFile specFile certDir runLean repoRoot
        pure (some u)
    | none => pure none
  let l0Ok :=
    match l0Res? with
    | some u => if runLean then u.verdict == "PROVED" && u.leanChecked else u.safe
    | none => true

  let dt := ((← IO.monoMsNow) - t0).toFloat / 1000.0
  let allRewritesOk := unhealedBugs.isEmpty
  let verdict :=
    if !allRewritesOk then "FAIL"
    else if !runLean then
      if hlAllSafeNoLean && l0Ok then "EMITTED" else "FAIL"
    else
      if eqOk && hlAllProved && l0Ok then
        if mode == "heal" then
          if appliedSet.isEmpty then "ALREADY_SAFE" else "HEALED"
        else
          "PROVED"
      else
        "FAIL"

  let errMsg? :=
    if runLean && !eqOk then some s!"Equational Lean cert failed: {eqOut}"
    else none

  return {
    mode := mode
    verdict := verdict
    sourcePath := inPath.toString
    outputPath := some outPyPath.toString
    eqCertPath := some eqCertPath.toString
    hlCertPath := hlCertPath?
    mathEquivTheorems := thmNames
    leanChecked := runLean && eqOk && (hlAudits.all (·.leanChecked)) && l0Ok
    costBefore := costBefore
    costAfter := costAfter
    appliedRewrites := appliedSet
    findingsBefore := findingsBefore
    findingsAfter := findingsAfter
    l0Audit := l0Res?
    leanElapsedS := dt
    error? := errMsg?
  }

/-- **Engine 1 (`oplean heal`)**: Automated CEGR vulnerability localization and formally
verified self-healing on `.py` (`@triton.jit`) or `.ttir`/`.mlir` files. -/
def healFile (inPath outPyPath certDir : System.FilePath)
    (forcedFmt? : Option HlFloatFmt := none) (runLean : Bool := true)
    (repoRoot : System.FilePath) : IO AutoPipelineResult := do
  let kernels ← liftSourceKernels inPath forcedFmt?
  if kernels.isEmpty then
    throw (IO.userError s!"heal: no tensor-writing @triton.jit / tt.func kernels lifted from {inPath}")

  let beforeAudits ← auditHighLevelFile inPath (certDir / "before") false repoRoot forcedFmt?
  let mut findingsBefore : Array HlFinding := #[]
  for a in beforeAudits do
    for f in a.findings do
      findingsBefore := findingsBefore.push f

  let traces := kernels.map (fun tk => healTileKernelCore tk 8)
  runPostTransformCerts "heal" inPath outPyPath certDir traces findingsBefore forcedFmt? runLean repoRoot

/-- **Engine 2 (`oplean optimize`)**: Unified auto-healing + cost-guided beam optimization on
`.py`/`.ttir` (gated by L2 `HlKernelSafe` and optional L0 PTX `auditUniversalFile`), or binary
AMDGPU `.co` `s_waitcnt` optimization via `patchAmdgpuCo`. -/
def optimizeFile (inPath outPath certDir : System.FilePath)
    (forcedFmt? : Option HlFloatFmt := none) (maxSteps : Nat := 4)
    (ptxPath? : Option System.FilePath := none) (hwSpec? : Option System.FilePath := none)
    (forceCo : Bool := false) (isaOverride? : Option System.FilePath := none)
    (runLean : Bool := true) (repoRoot : System.FilePath) : IO AutoPipelineResult := do
  let ext := (inPath.extension.getD "").toLower
  if forceCo || ext == "co" then
    let isaTable ←
      match isaOverride? with
      | some p => pure p
      | none =>
          let arch ← peekAmdgpuElfArch inPath
          let defIsa := repoRoot / "specs" / "amdgpu" / "cdna3_isa_table.json"
          if arch == "gfx1100" then
            pure (repoRoot / "specs" / "amdgpu" / "rdna3_isa_table.json")
          else if arch == "gfx950" then
            let c4 := repoRoot / "specs" / "amdgpu" / "cdna4_isa_table.json"
            if (← c4.pathExists) then pure c4 else pure defIsa
          else
            pure defIsa
    let stem := sanitizeIdent (inPath.fileStem.getD "co_kernel")
    let coCert := certDir / s!"{stem}_co_cert.lean"
    let coRes ← patchAmdgpuCo inPath outPath (some coCert) isaTable runLean repoRoot
    return {
      mode := "optimize-co"
      verdict := coRes.verdict
      sourcePath := inPath.toString
      outputPath := some outPath.toString
      hlCertPath := coRes.certPath
      leanChecked := coRes.leanChecked
      coPatch := some coRes
      leanElapsedS := coRes.leanElapsedS
    }

  let kernels ← liftSourceKernels inPath forcedFmt?
  if kernels.isEmpty then
    throw (IO.userError s!"optimize: no tensor-writing @triton.jit / tt.func kernels lifted from {inPath}")

  let beforeAudits ← auditHighLevelFile inPath (certDir / "before") false repoRoot forcedFmt?
  let mut findingsBefore : Array HlFinding := #[]
  for a in beforeAudits do
    for f in a.findings do
      findingsBefore := findingsBefore.push f

  let healedTraces := kernels.map (fun tk => healTileKernelCore tk 8)
  let optTraces := healedTraces.map (fun tr =>
    if tr.remainingBug?.isSome then tr else optimizeKernelBeam tr maxSteps)

  runPostTransformCerts "optimize" inPath outPath certDir optTraces findingsBefore forcedFmt? runLean repoRoot
    ptxPath? hwSpec?

end OpLeanTool
