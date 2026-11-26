/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

import RoofLean.Examples.SwizzledTranspose
import RoofLean.Examples.TiledMfmaGemm
import RoofLean.Examples.FlashAttentionKernel
import RoofLean.Examples.AllReduceKernel
import RoofLeanTool.Common
import RoofLeanTool.AmdgpuCoEmitter

/-!
# Proof-Gated AMDGPU ELF64 `.co` Binary Emitter (`RoofLean.EmitVerified`)

Only values of type `RoofLean.Lang.VerifiedKernel` (carrying machine-checked proofs of
`GSyncTriple`, `GLayoutSafe`, `GRealizable`, `GCostBound`, and kernel `SpecProp`) are accepted
by `emitVerifiedKernel` to emit verified CDNA3 (`gfx942`) ELF64 code objects (`*_verified.co`),
which are then round-trip decoded against `specs/amdgpu/cdna3_isa_table.json`.
-/

namespace RoofLean.EmitVerified

open RoofLean.Lang
open RoofLeanTool

/-- Catalog of certified kernels built with `roof_kernel` and `VerifiedKernel`. -/
def verifiedCatalog : List (String × VerifiedKernel) :=
  [ ("swizzled_transpose", RoofLean.Examples.SwizzledTranspose.verified)
  , ("tiled_mfma_gemm", RoofLean.Examples.TiledMfmaGemm.verified)
  , ("flash_attention", RoofLean.Examples.FlashAttentionKernel.verified)
  , ("all_reduce", RoofLean.Examples.AllReduceKernel.verified)
  ]

/-- Proof-gated emission: consumes a `VerifiedKernel`, anchors its machine-checked proofs,
and emits a round-trip verified AMDGPU ELF64 `.co` binary to `outPath`. -/
def emitVerifiedKernel (vk : VerifiedKernel) (isaPath outPath : System.FilePath) :
    IO CoEmitReport := do
  let _hSafe := vk.compiled_cfgSafe
  let _hReg := vk.compiled_cfgRegSafe
  let _hZeroSpill := vk.compiled_zeroSpill
  let _hLds := vk.compiled_ldsFit
  emitAndVerifyCo vk.compiled isaPath outPath

private def printUsage : IO Unit := do
  IO.println "RoofLean Proof-Gated Verified CDNA3 .co Binary Emitter"
  IO.println ""
  IO.println "Usage:"
  IO.println "  rooflean_emit --list"
  IO.println "  rooflean_emit --all [--out DIR] [--isa FILE]"
  IO.println "  rooflean_emit <kernel_name> [--out FILE] [--isa FILE]"

private def parseEmitArgs (args : List String) :
    Except String (Bool × Bool × Option String × Option String × Option String) := do
  let mut listFlag := false
  let mut allFlag := false
  let mut outOpt : Option String := none
  let mut isaOpt : Option String := none
  let mut nameOpt : Option String := none
  let mut cur := args
  while !cur.isEmpty do
    let a := cur.head!
    cur := cur.tail!
    if a == "--list" then
      listFlag := true
    else if a == "--all" then
      allFlag := true
    else if a == "--out" then
      match cur with
      | [] => throw "Missing value for --out"
      | v :: rest => outOpt := some v; cur := rest
    else if let some (_, v) := splitOnce? a "=" then
      if a.startsWith "--out=" then outOpt := some v
      else if a.startsWith "--isa=" then isaOpt := some v
      else throw s!"Unknown flag: {a}"
    else if a == "--isa" then
      match cur with
      | [] => throw "Missing value for --isa"
      | v :: rest => isaOpt := some v; cur := rest
    else if a.startsWith "-" then
      throw s!"Unknown flag: {a}"
    else if nameOpt.isNone then
      nameOpt := some a
    else
      throw s!"Unexpected positional argument: {a}"
  return (listFlag, allFlag, outOpt, isaOpt, nameOpt)

private def printReport (slug : String) (vk : VerifiedKernel) (rep : CoEmitReport) : IO Unit := do
  let decPct := formatFixed (rep.decodeRate * 100.0) 2
  IO.println s!"[rooflean_emit] VERIFIED & EMITTED: {slug} ({rep.kernelName}) -> {rep.outPath}"
  IO.println s!"  arch={rep.arch}, bytes={rep.bytesWritten}, instrs={rep.emittedInstrs} (decoded={rep.decodedInstrs}, decode={decPct}%, mnemonics_match={rep.mnemonicsMatch})"
  IO.println s!"  vgpr={rep.vgprCount}, agpr={rep.agprCount}, sgpr={rep.sgprCount}, lds={rep.ldsBytes}B, scratch={rep.scratchBytes}B, min_waves={vk.minWaves}"
  IO.println s!"  proof=CfgSafe+CfgRegSafe+ZeroSpill+LdsFit+CostBound+Spec"

end RoofLean.EmitVerified

def main (args : List String) : IO UInt32 := do
  if args.isEmpty || args.contains "--help" || args.contains "-h" then
    RoofLean.EmitVerified.printUsage
    return if args.isEmpty then 2 else 0
  let (listFlag, allFlag, outOpt, isaOpt, nameOpt) ←
    match RoofLean.EmitVerified.parseEmitArgs args with
    | .ok x => pure x
    | .error e =>
        (← IO.getStderr).putStrLn s!"[rooflean_emit] ERROR: {e}"
        return 2
  if listFlag then
    for (slug, vk) in RoofLean.EmitVerified.verifiedCatalog do
      IO.println s!"{slug}\t{vk.kernel.name}\tvgpr={vk.kernel.vgprCount}\tagpr={vk.kernel.agprCount}\tsgpr={vk.kernel.sgprCount}\tlds={vk.kernel.ldsBytes}B\tmin_waves={vk.minWaves}"
    return 0
  let repoRoot ← RoofLeanTool.discoverRepoRoot
  let isaPath := System.FilePath.mk
    (isaOpt.getD (repoRoot / "specs" / "amdgpu" / "cdna3_isa_table.json").toString)
  if allFlag then
    let outDir := System.FilePath.mk (outOpt.getD "/tmp/rooflean_verified_co")
    for (slug, vk) in RoofLean.EmitVerified.verifiedCatalog do
      let outPath := outDir / s!"{slug}_verified.co"
      let rep ← RoofLean.EmitVerified.emitVerifiedKernel vk isaPath outPath
      RoofLean.EmitVerified.printReport slug vk rep
    return 0
  match nameOpt with
  | none =>
      (← IO.getStderr).putStrLn "[rooflean_emit] ERROR: specify --list, --all, or <kernel_name>"
      RoofLean.EmitVerified.printUsage
      return 2
  | some targetName =>
      let found? := RoofLean.EmitVerified.verifiedCatalog.find? fun (slug, vk) =>
        slug == targetName || vk.kernel.name == targetName
      match found? with
      | none =>
          let avail := String.intercalate ", " (RoofLean.EmitVerified.verifiedCatalog.map (·.1))
          (← IO.getStderr).putStrLn s!"[rooflean_emit] ERROR: unknown verified kernel '{targetName}'. Available: {avail}"
          return 2
      | some (slug, vk) =>
          let defaultOut := System.FilePath.mk s!"/tmp/rooflean_verified_co/{slug}_verified.co"
          let outPath := System.FilePath.mk (outOpt.getD defaultOut.toString)
          let rep ← RoofLean.EmitVerified.emitVerifiedKernel vk isaPath outPath
          RoofLean.EmitVerified.printReport slug vk rep
          return 0
