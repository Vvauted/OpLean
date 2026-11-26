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
`GSyncTriple`, `GLayoutSafe`, `GAbiValid`, `GRealizable`, `GCostBound`, and kernel `SpecProp`) are
accepted by `emitVerifiedKernel` to emit verified CDNA3 (`gfx942`) ELF64 code objects (`*_verified.co`),
which are then round-trip decoded against `specs/amdgpu/cdna3_isa_table.json`.

`rooflean_emit --self-test` additionally runs concrete Wave64 machine simulation (`runCdna3Program`)
over the compiled programs of all 4 verified showcase kernels and checks exact HBM/register output.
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
  let _hAbi := vk.abiProof
  let _hZeroSpill := vk.compiled_zeroSpill
  let _hLds := vk.compiled_ldsFit
  emitAndVerifyCo vk.compiled isaPath outPath

private def expectEq (actual expected : Nat) (msg : String) : IO Unit := do
  if actual != expected then
    throw (IO.userError s!"{msg}: expected {expected}, got {actual}")

/-- Concrete Wave64 machine-code execution self-test across all 4 compiled showcase kernels. -/
def runSelfTests : IO Unit := do
  -- 1. SwizzledTranspose (32x32 tile at wgX=0, wgY=0)
  let trInPtr := 0x1000
  let trOutPtr := 0x8000
  let trHbm : Nat → Nat := fun a => a + 17
  let trKa := RoofLean.Examples.SwizzledTranspose.mkKernarg trInPtr trOutPtr 32 32
  let trSt0 := abiInitWaveState 64 RoofLean.Examples.SwizzledTranspose.kernel.abi trHbm trKa 0 0 0
  let some trStF := runCdna3Program RoofLean.Examples.SwizzledTranspose.compiled 2000 trSt0
    | throw (IO.userError "SwizzledTranspose runCdna3Program timed out")
  for r in List.range 32 do
    for c in List.range 32 do
      expectEq
        (trStF.hbm (trOutPtr + 4 * (c * 32 + r)))
        (trHbm (trInPtr + 4 * (r * 32 + c)))
        s!"SwizzledTranspose ({r},{c})"
  expectEq (trStF.hbm 0xDEAD0) (trHbm 0xDEAD0) "SwizzledTranspose sentinel frame"
  IO.println "[rooflean_emit] self-test swizzled_transpose (32x32=1024 dwords) ... ok"

  -- 2. TiledMfmaGemm (8x5 * 5x8, kHalf=2 => 2*kHalf+1 = 5 inner-product steps)
  let gAPtr := 0x1000
  let gBPtr := 0x4000
  let gCPtr := 0x8000
  let gN := 8
  let gK := 5
  let gKHalf := 2
  let gHbm : Nat → Nat := fun a => (a / 4) % 13 + 1
  let gKa := RoofLean.Examples.TiledMfmaGemm.mkKernarg gAPtr gBPtr gCPtr gN gK gKHalf
  let gSt0 := abiInitWaveState 64 RoofLean.Examples.TiledMfmaGemm.kernel.abi gHbm gKa 0 0 0
  let some gStF := runCdna3Program RoofLean.Examples.TiledMfmaGemm.compiled 2000 gSt0
    | throw (IO.userError "TiledMfmaGemm runCdna3Program timed out")
  for l in List.finRange 64 do
    let row := l.val / 8
    let col := l.val % 8
    let expected := (List.range (2 * gKHalf + 1)).foldl
      (fun acc k => acc + gHbm (gAPtr + 4 * (row * gK + k)) * gHbm (gBPtr + 4 * (k * gN + col))) 0
    expectEq (gStF.hbm (gCPtr + 4 * (row * gN + col))) expected s!"TiledMfmaGemm lane {l.val}"
  expectEq (gStF.hbm 0xDEAD0) (gHbm 0xDEAD0) "TiledMfmaGemm sentinel frame"
  IO.println "[rooflean_emit] self-test tiled_mfma_gemm (64 lanes x 5 K-steps) ... ok"

  -- 3. FlashAttentionKernel (kvHalf=2 => 2*kvHalf+1 = 5 KV steps, verifying HBM O and a[0])
  let fQPtr := 0x1000
  let fKPtr := 0x2000
  let fVPtr := 0x4000
  let fOPtr := 0x8000
  let fd := 64
  let fKHalf := 2
  let fHbm : Nat → Nat := fun a => (a / 4) % 11 + 1
  let fKa := RoofLean.Examples.FlashAttentionKernel.mkKernarg fQPtr fKPtr fVPtr fOPtr fd fKHalf
  let fSt0 := abiInitWaveState 64 RoofLean.Examples.FlashAttentionKernel.kernel.abi fHbm fKa 0 0 0
  let some fStF := runCdna3Program RoofLean.Examples.FlashAttentionKernel.compiled 2000 fSt0
    | throw (IO.userError "FlashAttentionKernel runCdna3Program timed out")
  for l in List.finRange 64 do
    let expO := (List.range (2 * fKHalf + 1)).foldl
      (fun acc k =>
        acc + (fHbm (fQPtr + 4 * l.val) * fHbm (fKPtr + 4 * (k * fd + l.val))) *
          fHbm (fVPtr + 4 * (k * fd + l.val)))
      0
    let expA := (List.range (2 * fKHalf + 1)).foldl
      (fun acc k => acc + fHbm (fQPtr + 4 * l.val) * fHbm (fKPtr + 4 * (k * fd + l.val)))
      0
    expectEq (fStF.hbm (fOPtr + 4 * l.val)) expO s!"FlashAttention O lane {l.val}"
    expectEq (fStF.agprs l 0) expA s!"FlashAttention a[0] lane {l.val}"
  expectEq (fStF.hbm 0xDEAD0) (fHbm 0xDEAD0) "FlashAttention sentinel frame"
  IO.println "[rooflean_emit] self-test flash_attention (64 lanes O + a[0] x 5 KV-steps) ... ok"

  -- 4. AllReduceKernel (both mode=1 peer reduce and mode=0 scale+bias)
  let aAPtr := 0x1000
  let aBPtr := 0x2000
  let aOutPtr := 0x3000
  let aScale := 3
  let aBias := 7
  let aWgX := 1
  let aHbm : Nat → Nat := fun a => (a / 4) % 17 + 1
  let ka1 := RoofLean.Examples.AllReduceKernel.mkKernarg aAPtr aBPtr aOutPtr 1 aScale aBias
  let st0_1 := abiInitWaveState 64 RoofLean.Examples.AllReduceKernel.kernel.abi aHbm ka1 aWgX 0 0
  let some stF_1 := runCdna3Program RoofLean.Examples.AllReduceKernel.compiled 2000 st0_1
    | throw (IO.userError "AllReduceKernel mode=1 runCdna3Program timed out")
  for l in List.finRange 64 do
    let memIdx := 4 * (aWgX * 64 + l.val)
    expectEq (stF_1.hbm (aOutPtr + memIdx)) (aHbm (aAPtr + memIdx) + aHbm (aBPtr + memIdx))
      s!"AllReduce mode=1 lane {l.val}"
  expectEq (stF_1.hbm 0xDEAD0) (aHbm 0xDEAD0) "AllReduce mode=1 sentinel frame"
  let ka0 := RoofLean.Examples.AllReduceKernel.mkKernarg aAPtr aBPtr aOutPtr 0 aScale aBias
  let st0_0 := abiInitWaveState 64 RoofLean.Examples.AllReduceKernel.kernel.abi aHbm ka0 aWgX 0 0
  let some stF_0 := runCdna3Program RoofLean.Examples.AllReduceKernel.compiled 2000 st0_0
    | throw (IO.userError "AllReduceKernel mode=0 runCdna3Program timed out")
  for l in List.finRange 64 do
    let memIdx := 4 * (aWgX * 64 + l.val)
    expectEq (stF_0.hbm (aOutPtr + memIdx)) (aHbm (aAPtr + memIdx) * aScale + aBias)
      s!"AllReduce mode=0 lane {l.val}"
  expectEq (stF_0.hbm 0xDEAD0) (aHbm 0xDEAD0) "AllReduce mode=0 sentinel frame"
  IO.println "[rooflean_emit] self-test all_reduce (mode=1 and mode=0 across 64 lanes) ... ok"

private def printUsage : IO Unit := do
  IO.println "RoofLean Proof-Gated Verified CDNA3 .co Binary Emitter"
  IO.println ""
  IO.println "Usage:"
  IO.println "  rooflean_emit --list"
  IO.println "  rooflean_emit --self-test"
  IO.println "  rooflean_emit --all [--out DIR] [--isa FILE]"
  IO.println "  rooflean_emit <kernel_name> [--out FILE] [--isa FILE]"

private def parseEmitArgs (args : List String) :
    Except String (Bool × Bool × Bool × Option String × Option String × Option String) := do
  let mut listFlag := false
  let mut allFlag := false
  let mut selfTestFlag := false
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
    else if a == "--self-test" then
      selfTestFlag := true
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
  return (listFlag, allFlag, selfTestFlag, outOpt, isaOpt, nameOpt)

private def printReport (slug : String) (vk : VerifiedKernel) (rep : CoEmitReport) : IO Unit := do
  let decPct := formatFixed (rep.decodeRate * 100.0) 2
  IO.println s!"[rooflean_emit] VERIFIED & EMITTED: {slug} ({rep.kernelName}) -> {rep.outPath}"
  IO.println s!"  arch={rep.arch}, bytes={rep.bytesWritten}, instrs={rep.emittedInstrs} (decoded={rep.decodedInstrs}, decode={decPct}%, mnemonics_match={rep.mnemonicsMatch})"
  IO.println s!"  vgpr={rep.vgprCount}, agpr={rep.agprCount}, sgpr={rep.sgprCount}, lds={rep.ldsBytes}B, scratch={rep.scratchBytes}B, min_waves={vk.minWaves}"
  IO.println s!"  kernarg={rep.kernargBytes}B (args={rep.kernargArgCount}), rsrc2=0x{toHex rep.rsrc2}, props=0x{toHex rep.kernelCodeProperties}"
  IO.println s!"  proof=CfgSafe+CfgRegSafe+ABIValid+ZeroSpill+LdsFit+CostBound+Spec"

end RoofLean.EmitVerified

def main (args : List String) : IO UInt32 := do
  if args.isEmpty || args.contains "--help" || args.contains "-h" then
    RoofLean.EmitVerified.printUsage
    return if args.isEmpty then 2 else 0
  let (listFlag, allFlag, selfTestFlag, outOpt, isaOpt, nameOpt) ←
    match RoofLean.EmitVerified.parseEmitArgs args with
    | .ok x => pure x
    | .error e =>
        (← IO.getStderr).putStrLn s!"[rooflean_emit] ERROR: {e}"
        return 2
  if selfTestFlag then
    RoofLean.EmitVerified.runSelfTests
    return 0
  if listFlag then
    for (slug, vk) in RoofLean.EmitVerified.verifiedCatalog do
      IO.println s!"{slug}\t{vk.kernel.name}\tvgpr={vk.kernel.vgprCount}\tagpr={vk.kernel.agprCount}\tsgpr={vk.kernel.sgprCount}\tlds={vk.kernel.ldsBytes}B\tkargs={vk.kernel.abi.args.length}\tmin_waves={vk.minWaves}"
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
      (← IO.getStderr).putStrLn "[rooflean_emit] ERROR: specify --list, --self-test, --all, or <kernel_name>"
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
