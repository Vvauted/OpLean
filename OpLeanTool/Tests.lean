/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

import Lean.Data.Json
import OpLean.AMDGPU.ScoreboardCore
import OpLean.AMDGPU.FastCfgCert
import OpLean.AMDGPU.Completeness
import OpLean.AMDGPU.HardwareHazards
import OpLean.AMDGPU.BinaryLifters
import OpLean.AMDGPU.BinaryPatch
import OpLean.AMDGPU.ScalarFeasibility
import OpLean.Sync.HopperCfg
import OpLean.AMDGPU.Cdna3DecodeCore
import OpLean.AMDGPU.Rdna3DecodeCore
import OpLean.AMDGPU.Rdna3IsaSpec
import OpLean.AMDGPU.EncodeSound
import OpLean.AMDGPU.ElfDescriptorSound
import OpLean.Lang.CompileCore
import OpLean.Lang.BitVecMachineSem
import OpLean.Examples.SwizzledTranspose
import OpLean.Examples.TiledMfmaGemm
import OpLean.Examples.FlashAttentionKernel
import OpLean.Examples.AllReduceKernel
import OpLean.Examples.AllReduceRdna3
import OpLean.Examples.SwizzledTransposeRdna3
import OpLean.Examples.WmmaGemmRdna3
import OpLean.Examples.TiledWmmaGemmRdna3
import OpLean.Examples.IndustrialWmmaGemmRdna3
import OpLean.Examples.SwizzledTransposeMultiWaveRdna3
import OpLean.Examples.FusedFmaReduceRdna3
import OpLean.Lang.AutoVerify
import OpLean.High.StrongIR
import OpLean.High.Lowering
import OpLean.High.Examples
import OpLean.High.LowerToHopper
import OpLean.High.VerticalSoundness
import OpLean.High.MultiWaveGemmDefs
import OpLean.High.MultiWaveGemmFastDefs
import OpLean.High.FlashAttentionRdna3Defs
import OpLeanTool.AmdgpuCoEmitter
import OpLeanTool

namespace OpLeanTool.Tests

open OpLean.AMDGPU
open OpLean.Lang
open OpLean.High
open OpLean.High.Examples

attribute [local instance] refFp

private def assertTrue (cond : Bool) (msg : String) : IO Unit := do
  if !cond then
    throw (IO.userError s!"Assertion failed: {msg}")

private def assertEq {α : Type} [BEq α] [Repr α] (actual expected : α) (msg : String) : IO Unit := do
  if actual != expected then
    throw (IO.userError s!"Assertion failed ({msg}): expected {repr expected}, got {repr actual}")

private def testCommonAndSha256 (_repoRoot : System.FilePath) : IO Unit := do
  assertEq (sha256Hex "".toUTF8)
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" "sha256 empty"
  assertEq (sha256Hex "abc".toUTF8)
    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" "sha256 abc"
  assertEq (parseIntLit? "-0x10") (some (-16)) "parseIntLit hex neg"
  assertEq (sanitizeIdent "9kernel-a.b") "k_9kernel_a_b" "sanitizeIdent"
  assertEq (decodeWaitcntSimm16 0x0f71) (1, 65535, 7) "decodeWaitcntSimm16"
  assertEq (decodeBranchTarget 0x100 0xfffc) 0xf4 "decodeBranchTarget"
  assertTrue (checkGranlundMontgomeryBool 96 2863311531 6) "GM valid magic"
  assertTrue (!(checkGranlundMontgomeryBool 96 2863311530 6)) "GM under-approx rejected"
  match checkGranlundMontgomeryMsg 96 2863311530 6 with
  | .ok _ => throw (IO.userError "Expected GM error for under-approx magic")
  | .error msg => assertTrue (msg.contains "Granlund-Montgomery") "GM error message"

private def testXmlParser (_repoRoot : System.FilePath) : IO Unit := do
  let sample := "<?xml version=\"1.0\"?><ISA><Instructions><Instruction Order=\"1\"><InstructionName>v_add_u32 &amp; ok</InstructionName></Instruction></Instructions></ISA>"
  match parseXml sample.toUTF8 with
  | .error e => throw (IO.userError s!"XML parse error: {e}")
  | .ok root =>
      let insNodes := root.findAllPath ["Instructions", "Instruction"]
      assertEq insNodes.size 1 "instruction count"
      assertEq (insNodes[0]!.getAttr? "Order") (some "1") "attr Order"
      assertEq (insNodes[0]!.findText? "InstructionName") (some "v_add_u32 & ok") "entity decode"

private def testHopperGemmOkParses (repoRoot : System.FilePath) : IO Unit := do
  let ir ← parsePtxFile (repoRoot / "tests" / "fixtures" / "hopper_gemm_ok.ptx")
  assertEq ir.kernelName "hopper_gemm_ok" "kernel_name"
  assertEq ir.targetSm "sm_90a" "target_sm"
  assertEq ir.stages 3 "stages"
  assertEq ir.expectTxBytes? (some 8192) "expect_tx"
  assertEq ir.tmaBytes? (some 8192) "tma_bytes"
  assertTrue ir.usesXorSwizzle "uses_xor_swizzle"
  assertTrue (!ir.hasFailures) "no failures"

private def testHopperMbarrierBugDetects (repoRoot : System.FilePath) : IO Unit := do
  let ir ← parsePtxFile (repoRoot / "tests" / "fixtures" / "hopper_mbarrier_bug.ptx")
  assertEq ir.kernelName "hopper_mbarrier_bug" "kernel_name"
  assertTrue ir.hasFailures "expected failures"
  let stale? := ir.detectedIssues.find? (·.code == "MBARRIER_STALE_PARITY")
  let tx? := ir.detectedIssues.find? (·.code == "MBARRIER_EXPECT_TX_MISMATCH")
  assertTrue stale?.isSome "MBARRIER_STALE_PARITY"
  assertTrue tx?.isSome "MBARRIER_EXPECT_TX_MISMATCH"
  assertTrue (stale?.get!.line > 0 && tx?.get!.line > 0) "positive line numbers"

private def testTransposeSwizzleParses (repoRoot : System.FilePath) : IO Unit := do
  let ir ← parsePtxFile (repoRoot / "tests" / "fixtures" / "transpose_swizzle.ptx")
  assertEq ir.kernelName "transpose_swizzle" "kernel_name"
  assertEq ir.sharedBytes 4096 "shared_bytes"
  assertTrue ir.usesXorSwizzle "uses_xor_swizzle"
  assertTrue (!ir.hasFailures) "no failures"

private def testVerifyPtxLiveLean (repoRoot : System.FilePath) : IO Unit := do
  let fixtures := repoRoot / "tests" / "fixtures"
  IO.FS.withTempDir fun tmpDir => do
    let okGemm ← verifyPtx (fixtures / "hopper_gemm_ok.ptx") tmpDir true repoRoot
    assertEq okGemm.verdict "PROVED" okGemm.leanOutput
    assertTrue okGemm.leanChecked "lean_checked gemm"

    let okTrans ← verifyPtx (fixtures / "transpose_swizzle.ptx") tmpDir true repoRoot
    assertEq okTrans.verdict "PROVED" okTrans.leanOutput
    assertTrue okTrans.leanChecked "lean_checked trans"

    let bug ← verifyPtx (fixtures / "hopper_mbarrier_bug.ptx") tmpDir true repoRoot
    assertEq bug.verdict "FAIL" "mbarrier bug verdict"
    assertEq bug.certPath none "mbarrier bug certPath"

    let rcFail ← cliMain ["verify-ptx", (fixtures / "hopper_mbarrier_bug.ptx").toString, "--out", tmpDir.toString, "--json"] (some repoRoot)
    assertEq rcFail (1 : UInt32) "cli exit code 1 on mbarrier bug"

private def testCertifyKernelSpecsLiveLean (repoRoot : System.FilePath) : IO Unit := do
  let specs := [
    "{\"kernel\": \"transpose\", \"M\": 1024, \"N\": 1024, \"elem_bytes\": 4}",
    "{\"kernel\": \"tiled_gemm\", \"M\": 512, \"N\": 512, \"K\": 512, \"B\": 32, \"elem_bytes\": 2}",
    "{\"kernel\": \"flash_attention\", \"N\": 1024, \"d\": 128, \"Br\": 128, \"Bc\": 64, \"elem_bytes\": 2}"
  ]
  IO.FS.withTempDir fun tmpDir => do
    for (specTxt, idx) in specs.zip (List.range specs.length) do
      let sp := tmpDir / s!"spec_{idx}.json"
      IO.FS.writeFile sp specTxt
      let res ← certifyKernel sp (tmpDir / "certs") true repoRoot
      assertEq res.verdict "PROVED" res.leanOutput
      assertTrue res.leanChecked s!"spec_{idx} lean_checked"
      let bc := ((res.summary.getObjVal? "certified_bank_conflicts").toOption.bind fun v => (v.getNat?).toOption).getD 999
      assertEq bc 0 s!"spec_{idx} bank conflicts"

private def testLowerPtxAndVerifyOptLiveLean (repoRoot : System.FilePath) : IO Unit := do
  let fixtures := repoRoot / "tests" / "fixtures"
  let progFast ← parsePtxToSimt (fixtures / "div96_fast.ptx")
  assertEq (progFast.instrs.map (·.op)) #["mov32", "mulHi32Imm", "shr32Imm"] "div96_fast ops"

  IO.FS.withTempDir fun tmpDir => do
    let lowRes ← lowerPtx (fixtures / "div96_fast.ptx") tmpDir true repoRoot
    assertEq lowRes.verdict "PROVED" lowRes.leanOutput
    assertTrue lowRes.leanChecked "lowerPtx lean_checked"
    assertEq lowRes.instrCount 3 "lowerPtx instrCount"

    let optDiv ← verifyOpt (fixtures / "div96_naive.ptx") (fixtures / "div96_fast.ptx") tmpDir true repoRoot
    assertEq optDiv.verdict "PROVED" optDiv.leanOutput
    assertEq optDiv.optKind (some "fast_div32") "fast_div32"
    assertTrue optDiv.leanChecked "optDiv lean_checked"

    let rcBad ← cliMain ["verify-opt", (fixtures / "div96_naive.ptx").toString,
                          (fixtures / "div96_wrong_magic.ptx").toString, "--out", tmpDir.toString, "--json"] (some repoRoot)
    assertEq rcBad (1 : UInt32) "cli exit code 1 on wrong magic"

    let optBad ← verifyOpt (fixtures / "div96_naive.ptx") (fixtures / "div96_wrong_magic.ptx") tmpDir true repoRoot
    assertEq optBad.verdict "FAIL" "optBad verdict"
    assertTrue (optBad.reason.contains "Granlund-Montgomery") "GM reason"

    let optLdg ← verifyOpt (fixtures / "ldg_scalar4.ptx") (fixtures / "ldg_vec128.ptx") tmpDir true repoRoot
    assertEq optLdg.verdict "PROVED" optLdg.leanOutput
    assertEq optLdg.optKind (some "ldg128_vectorize") "ldg128_vectorize"
    assertTrue optLdg.leanChecked "optLdg lean_checked"

private def testAmdgpuVerifyAndDiffOptLiveLean (repoRoot : System.FilePath) : IO Unit := do
  let fixtures := repoRoot / "tests" / "fixtures"
  IO.FS.withTempDir fun tmpDir => do
    let okGemm ← verifyAmdgpu (fixtures / "mi300x_gemm_ok.s") tmpDir true repoRoot
    assertEq okGemm.verdict "PROVED" okGemm.leanOutput
    assertTrue okGemm.leanChecked "mi300x_gemm_ok checked"
    assertEq okGemm.wavesPerSimd 5 "waves_per_simd=5"
    assertEq okGemm.scratchBytes 0 "scratch=0"

    let badWait ← verifyAmdgpu (fixtures / "mi300x_waitcnt_bug.s") tmpDir true repoRoot
    assertEq badWait.verdict "FAIL" "waitcnt_bug fail"
    assertTrue (badWait.issues.any (·.code == "AMDGPU_WAITCNT_HAZARD")) "waitcnt hazard code"

    let rcWait ← cliMain ["verify-amdgpu", (fixtures / "mi300x_waitcnt_bug.s").toString, "--out", tmpDir.toString, "--json"] (some repoRoot)
    assertEq rcWait (1 : UInt32) "cli exit code 1 on waitcnt bug"

    let badSpill ← verifyAmdgpu (fixtures / "mi300x_spill_bug.s") tmpDir true repoRoot
    assertEq badSpill.verdict "FAIL" "spill_bug fail"
    assertTrue (badSpill.issues.any (·.code == "AMDGPU_REGISTER_SPILL")) "spill code"

    let rcSpill ← cliMain ["verify-amdgpu", (fixtures / "mi300x_spill_bug.s").toString, "--out", tmpDir.toString, "--json"] (some repoRoot)
    assertEq rcSpill (1 : UInt32) "cli exit code 1 on spill bug"

    let optDx4 ← verifyAmdgpuOpt (fixtures / "mi300x_load_scalar4.s") (fixtures / "mi300x_load_vec128.s") tmpDir none true repoRoot
    assertEq optDx4.verdict "PROVED" optDx4.leanOutput
    assertEq optDx4.optKind (some "cdna3_global_load_dwordx4") "cdna3_global_load_dwordx4"

    let optDiv ← verifyAmdgpuOpt (fixtures / "mi300x_div96_fast.s") (fixtures / "mi300x_div96_fast.s") tmpDir (some 96) true repoRoot
    assertEq optDiv.verdict "PROVED" optDiv.leanOutput
    assertEq optDiv.optKind (some "cdna3_fast_div32") "cdna3_fast_div32"

    let rcBadDiv ← cliMain ["verify-amdgpu-opt", (fixtures / "mi300x_div96_bad.s").toString,
                             (fixtures / "mi300x_div96_bad.s").toString, "--divisor", "96", "--out", tmpDir.toString, "--json"] (some repoRoot)
    assertEq rcBadDiv (1 : UInt32) "cli exit code 1 on bad div96"

private def testOfficialCdna3IsaTableProvenance (repoRoot : System.FilePath) : IO Unit := do
  let isaPath := repoRoot / "specs" / "amdgpu" / "cdna3_isa_table.json"
  let dec ← loadCdna3XmlDecoder isaPath
  assertEq dec.archName "AMD CDNA 3" "arch name"
  assertEq dec.instrCount 1150 "instruction_count"
  assertEq dec.encodingCount 32 "encoding_count"
  assertTrue (dec.instructions.contains "global_load_dwordx4") "contains global_load_dwordx4"
  let some perm := dec.instructions.get? "ds_permute_b32"
    | throw (IO.userError "Missing ds_permute_b32")
  assertEq perm.readsLds false "ds_permute readsLds=false"
  assertEq perm.writesLds false "ds_permute writesLds=false"

private def testDecodeAllFiveAiterCoKernels (repoRoot : System.FilePath) : IO Unit := do
  let isaPath := repoRoot / "specs" / "amdgpu" / "cdna3_isa_table.json"
  let dec ← loadCdna3XmlDecoder isaPath
  let corpusDir := repoRoot / "tests" / "corpus" / "aiter_gfx942"
  let entries ← corpusDir.readDir
  let coPaths := (entries.filter fun e => (e.path.extension.getD "").toLower == "co").map (·.path)
  let sortedCos := coPaths.qsort fun a b => (a.fileName.getD "") < (b.fileName.getD "")
  assertEq sortedCos.size 5 "5 .co files"
  let mut totalInstrs := 0
  for co in sortedCos do
    let ks ← decodeAmdgpuCoWithDecoder dec co
    assertTrue (ks.size ≥ 1) s!"{co} decoded kernel count"
    let k := ks[0]!
    assertEq k.decodeRate 1.0 s!"{co} decode rate"
    assertTrue k.undecodedPcs.isEmpty s!"{co} undecoded empty"
    assertEq k.scratchBytes 0 s!"{co} scratch=0"
    totalInstrs := totalInstrs + k.decodedInstrs.size
  assertEq totalInstrs 7220 "total decoded instructions across 5 aiter .co kernels"

private def testAiterRealCoCfgLiveLean (repoRoot : System.FilePath) : IO Unit := do
  let isaPath := repoRoot / "specs" / "amdgpu" / "cdna3_isa_table.json"
  let corpusDir := repoRoot / "tests" / "corpus" / "aiter_gfx942"
  IO.FS.withTempDir fun tmpDir => do
    for (name, expInstrs) in [
      ("bf16gemm_fp32bf16_tn_32x64_bshuffle_splitk.co", 1159),
      ("flatmm_uk_gfx9_f16f8_128x256x128_1x4x1_16x16x32.co", 1375)
    ] do
      let res ← auditAmdgpu (corpusDir / name) tmpDir isaPath true false repoRoot
      assertEq res.verdict "PROVED" res.leanOutput
      assertEq res.proofTarget (some "CfgRegSafe") s!"{name} proofTarget"
      assertEq res.instrCount expInstrs s!"{name} instrCount"
      assertTrue (res.loopHeaders.size ≥ 1) s!"{name} loopHeaders >= 1"
      assertTrue res.leanChecked s!"{name} leanChecked"

private def testCyclicAndLdsFixturesLiveLean (repoRoot : System.FilePath) : IO Unit := do
  let isaPath := repoRoot / "specs" / "amdgpu" / "cdna3_isa_table.json"
  let fixtures := repoRoot / "tests" / "fixtures"
  IO.FS.withTempDir fun tmpDir => do
    let okLoop ← auditAmdgpu (fixtures / "mi300x_cfg_gemm_loop_ok.s") tmpDir isaPath true true repoRoot
    assertEq okLoop.verdict "PROVED" okLoop.leanOutput
    assertEq okLoop.proofTarget (some "CfgSafe") "okLoop CfgSafe"
    assertTrue (okLoop.loopHeaders.size ≥ 1) "okLoop loopHeaders"

    let bugLoop ← auditAmdgpu (fixtures / "mi300x_cfg_loop_waitcnt_bug.s") tmpDir isaPath true false repoRoot
    assertEq bugLoop.verdict "FAIL" "bugLoop fail"
    assertTrue (bugLoop.issues.any (·.code == "AMDGPU_WAITCNT_HAZARD")) "bugLoop hazard"

    let rcBug ← cliMain ["audit-amdgpu", (fixtures / "mi300x_cfg_loop_waitcnt_bug.s").toString,
                         "--out", tmpDir.toString, "--no-lean", "--json"] (some repoRoot)
    assertEq rcBug (1 : UInt32) "cli exit code 1 on loop bug"

    let optLoop ← auditAmdgpu (fixtures / "mi300x_cfg_redundant_waitcnt.s") tmpDir isaPath true true repoRoot
    assertEq optLoop.verdict "PROVED" optLoop.leanOutput
    assertTrue optLoop.relaxedLeanProved "relaxedLeanProved"
    assertTrue (optLoop.waitcntFindings.any (·.kind == "DEAD_WAITCNT")) "DEAD_WAITCNT"
    assertTrue (optLoop.waitcntFindings.any (·.kind == "RELAXABLE_WAITCNT")) "RELAXABLE_WAITCNT"

    let ldsBug ← auditAmdgpu (fixtures / "mi300x_lds_conflict_bug.s") tmpDir isaPath true false repoRoot
    assertEq ldsBug.verdict "FAIL" "ldsBug fail"
    assertTrue (!ldsBug.ldsAudit.conflicts.isEmpty) "lds conflict detected"
    assertEq ldsBug.ldsAudit.conflicts[0]!.conflictWays 8 "8-way conflict"

private def testNcuReconcileAndBounds (_repoRoot : System.FilePath) : IO Unit := do
  let spec := Lean.Json.mkObj [
    ("kernel", Lean.Json.str "transpose"),
    ("M", Lean.Json.num 4096), ("N", Lean.Json.num 4096), ("elem_bytes", Lean.Json.num 4)
  ]
  let passCsv := String.intercalate "\n" [
    "==PROF== Profiling transpose_smem_swizzle_kernel",
    "\"ID\",\"Kernel Name\",\"Metric Name\",\"Metric Unit\",\"Metric Value\"",
    "\"0\",\"transpose_smem_swizzle_kernel\",\"dram__bytes_read.sum\",\"byte\",\"67,108,864\"",
    "\"0\",\"transpose_smem_swizzle_kernel\",\"dram__bytes_write.sum\",\"byte\",\"67,108,864\"",
    "\"0\",\"transpose_smem_swizzle_kernel\",\"l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum\",\"\",\"0\"",
    "\"0\",\"transpose_smem_swizzle_kernel\",\"l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum\",\"\",\"0\""
  ]
  let counters ← match parseNcuCsv passCsv with
    | .ok c => pure c | .error e => throw (IO.userError e)
  let repPass ← match reconcileCounters spec counters with
    | .ok r => pure r | .error e => throw (IO.userError e)
  assertEq repPass.verdict "PASS" "NCU PASS"

  let failCsv := passCsv.replace
    "\"l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum\",\"\",\"0\""
    "\"l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum\",\"\",\"1,015,808\""
  let countersF ← match parseNcuCsv failCsv with
    | .ok c => pure c | .error e => throw (IO.userError e)
  let repFail ← match reconcileCounters spec countersF with
    | .ok r => pure r | .error e => throw (IO.userError e)
  assertEq repFail.verdict "FAIL" "NCU FAIL"

  let rcBounds ← cliMain ["bounds", "--kernel", "tiled_gemm", "--M", "2048", "--N", "2048", "--K", "2048", "--B", "64"] none
  assertEq rcBounds (0 : UInt32) "bounds exit 0"

private def testCdna3EncodeDecodeCodec (_repoRoot : System.FilePath) : IO Unit := do
  assertEq (decodeWaitcntSimm16 (encodeWaitcntSimm16 0 0 0)) (0, 0, 0) "waitcnt (0,0,0)"
  assertEq (decodeWaitcntSimm16 (encodeWaitcntSimm16 1 65535 7)) (1, 65535, 7) "waitcnt vmcnt(1)"
  assertEq (decodeWaitcntSimm16 (encodeWaitcntSimm16 65535 0 7)) (65535, 0, 7) "waitcnt lgkmcnt(0)"
  assertEq (decodeWaitcntSimm16 (encodeWaitcntSimm16 62 14 6)) (62, 14, 6) "waitcnt max finite"
  assertEq (decodeWaitcntSimm16 (encodeWaitcntSimm16 65535 65535 7)) (65535, 65535, 7) "waitcnt ignore"
  match encodeBranchSimm16 0x100 0x114 with
  | some rawFwd => assertEq (decodeBranchTarget 0x100 rawFwd) 0x114 "branch forward"
  | none => throw (IO.userError "encodeBranchSimm16 failed on forward branch")
  match encodeBranchSimm16 0x120 0x100 with
  | some rawBwd => assertEq (decodeBranchTarget 0x120 rawBwd) 0x100 "branch backward"
  | none => throw (IO.userError "encodeBranchSimm16 failed on backward branch")

private def testCdna3OfficialXmlEncoderRoundtrip (repoRoot : System.FilePath) : IO Unit := do
  let isaPath := repoRoot / "specs" / "amdgpu" / "cdna3_isa_table.json"
  let syntheticProg : Cdna3Program := {
    name := "synthetic_all_encodings"
    «arch» := "gfx942"
    vgprCount := 16
    agprCount := 8
    sgprCount := 32
    ldsBytes := 4096
    scratchBytes := 0
    wavefrontSize := 64
    maxFlatWorkgroupSize := 256
    «abi» := {
      kernargBytes := 16
      enableWgIdX := true
      enableWgIdY := false
      enableWgIdZ := false
      vgprWorkitemIdMode := 0
      reqdWorkgroupSize := (64, 1, 1)
      args := [
        { name := "in_ptr", kind := .globalPtr true, offset := 0, size := 8 },
        { name := "n", kind := .u32, offset := 8, size := 4 }
      ]
    }
    blocks := [
      { id := 0
        label := "BB_0_entry"
        instrs := [
          .bufferLoad .b32 (.v 4 1) 0 4 12,
          .bufferLoad .b64 (.v 6 2) 0 4 12,
          .bufferLoad .b128 (.v 8 4) 0 4 12,
          .bufferLoadLds .b32 0 4 12 0,
          .bufferLoadLds .b64 0 4 12 64,
          .bufferLoadLds .b128 0 4 12 128,
          .bufferStore .b32 (.v 4 1) 1 8 13,
          .bufferStore .b64 (.v 6 2) 1 8 13,
          .bufferStore .b128 (.v 8 4) 1 8 13,
          .dsRead .b32 (.v 4 1) 2 0,
          .dsRead .b64 (.v 6 2) 2 16,
          .dsRead .b128 (.v 8 4) 2 32,
          .dsWrite .b32 2 (.v 4 1) 0,
          .dsWrite .b64 2 (.v 6 2) 16,
          .dsWrite .b128 2 (.v 8 4) 32,
          .vAlu .mov (.v 4 1) [.v 5 1],
          .vAlu .add (.v 4 1) [.v 5 1, .v 6 1],
          .vAlu .xor (.v 4 1) [.v 5 1, .v 6 1],
          .vAlu .fma (.v 4 1) [.v 5 1, .v 6 1, .v 7 1],
          .vAlu .exp (.v 4 1) [.v 5 1],
          .vAlu .perm (.v 4 1) [.v 5 1, .v 6 1, .v 7 1],
          .vMfma "v_mfma_f32_16x16x16_bf16" (.a 0 4) (.v 12 2) (.v 14 2) (.a 0 4),
          .sMovB32 10 11,
          .sAddU32 10 11 12,
          .sAddImm1U32 10 10,
          .sSubU32 10 11 12,
          .sCmpLtU32 10 12,
          .sCmpLgZeroU32 2,
          .sWaitcnt 1 65535,
          .sBarrier,
          .sNop,
          .sCbranchScc1 1,
          .sBranch 1,
          .sLoad 1 10 0 8,
          .sLoad 2 4 0 0,
          .sLoad 4 12 0 0,
          .sMovkI32 14 7,
          .sLshlB32 14 2 5,
          .sAddImmU32 14 14 3,
          .sMulI32 15 14 10,
          .vAluOp .and_ (.v 2) [.imm 31, .reg (.v 0)],
          .vAluOp .shr (.v 3) [.imm 5, .reg (.v 0)],
          .vAluOp .shl (.v 2) [.imm 2, .reg (.v 2)],
          .vAluOp .xor (.v 3) [.reg (.v 7), .reg (.v 1)],
          .vAluOp .add (.v 2) [.reg (.s 10), .reg (.v 2)],
          .vAluOp .mulLo (.v 2) [.reg (.v 2), .reg (.s 9)],
          .vAluOp .lshlAdd (.v 3) [.reg (.v 7), .imm 5, .reg (.v 3)],
          .globalLoad .b32 (.v 4 1) 2 4 0,
          .globalLoad .b64 (.v 6 2) 2 4 16,
          .globalLoad .b128 (.v 8 4) 2 4 32,
          .globalStore .b32 (.v 4 1) 2 4 0,
          .globalStore .b32 (.a 0 1) 2 4 4,
          .globalStore .b64 (.v 6 2) 2 4 16,
          .globalStore .b128 (.v 8 4) 2 4 32
        ]
        succs := [1] },
      { id := 1
        label := "BB_1_exit"
        instrs := [.sCbranchScc0 0, .sEndpgm]
        succs := [0] }
    ]
  }
  IO.FS.withTempDir fun tmpDir => do
    let outCo := tmpDir / "synthetic_all.co"
    let rep ← emitAndVerifyCo syntheticProg isaPath outCo (requireEncodeCheck := false)
    assertEq rep.decodeRate 1.0 "synthetic decode rate 1.0"
    assertTrue rep.mnemonicsMatch "synthetic mnemonics match"
    assertEq rep.scratchBytes 0 "synthetic scratch=0"
    assertEq rep.emittedInstrs 56 "synthetic emitted instr count"
    assertEq rep.decodedInstrs 56 "synthetic decoded instr count"
    assertEq rep.kernargArgCount 2 "synthetic kernargArgCount=2"
    assertEq rep.kernelCodeProperties 8 "synthetic kernelCodeProperties=0x0008"
    assertTrue (rep.rsrc2 != 0) "synthetic rsrc2 nonzero"

private def testRdna3EncodeDecodeAndOccupancy (_repoRoot : System.FilePath) : IO Unit := do
  assertEq rdna3MachGfx1100 0x041 "rdna3 ELF e_flags mach=gfx1100"
  assertEq (decodeWaitcntSimm16Rdna3 (encodeWaitcntSimm16Rdna3 0 0 0)) (0, 0, 0) "rdna3 waitcnt (0,0,0)"
  assertEq (decodeWaitcntSimm16Rdna3 (encodeWaitcntSimm16Rdna3 5 12 3)) (5, 12, 3) "rdna3 waitcnt (5,12,3)"
  assertEq (decodeWaitcntSimm16Rdna3 (encodeWaitcntSimm16Rdna3 62 62 6)) (62, 62, 6) "rdna3 waitcnt (62,62,6)"
  assertEq (decodeWaitcntSimm16Rdna3 (encodeWaitcntSimm16Rdna3 1 65535 7)) (1, 65535, 7) "rdna3 waitcnt vmcnt(1)"
  assertEq (decodeWaitcntSimm16Rdna3 (encodeWaitcntSimm16Rdna3 65535 0 7)) (65535, 0, 7) "rdna3 waitcnt lgkmcnt(0)"
  assertEq (decodeWaitcntVscntRdna3 (encodeWaitcntVscntRdna3 0)) 0 "rdna3 vscnt 0"
  assertEq (decodeWaitcntVscntRdna3 (encodeWaitcntVscntRdna3 17)) 17 "rdna3 vscnt 17"
  assertEq (decodeWaitcntVscntRdna3 (encodeWaitcntVscntRdna3 62)) 62 "rdna3 vscnt 62"
  assertEq (rdna3WavesPerSimd 8 32) 16 "rdna3 16 waves/SIMD at 8 vgprs (Wave32)"
  assertEq (rdna3WavesPerSimd 96 32) 16 "rdna3 16 waves/SIMD at 96 vgprs (Wave32)"
  assertEq (rdna3WavesPerSimd 128 32) 10 "rdna3 10 waves/SIMD at 128 vgprs (Wave32)"
  assertEq (rdna3WavesPerSimd 257 32) 0 "rdna3 overflow >256 vgprs"

private def testIeee754Bf16F32Semantics (_repoRoot : System.FilePath) : IO Unit := do
  let packed := packBf16Pair 0xc010#16 0x3fc0#16
  assertEq (unpackBf16Lo packed) 0xc010#16 "unpackBf16Lo -2.25"
  assertEq (unpackBf16Hi packed) 0x3fc0#16 "unpackBf16Hi 1.5"
  assertEq (bf16ToF32Bits 0x3fc0#16) 0x3fc00000#32 "bf16ToF32 1.5"
  assertEq (f32Mul (bf16ToF32Bits 0x3fc0#16) (bf16ToF32Bits 0x3f00#16)) 0x3f400000#32 "1.5 * 0.5 = 0.75"
  assertEq (f32Mul (bf16ToF32Bits 0xc010#16) (bf16ToF32Bits 0x3f00#16)) 0xbf900000#32 "-2.25 * 0.5 = -1.125"
  assertEq (f32Add 0x3fc00000#32 0x3f400000#32) 0x40100000#32 "1.5 + 0.75 = 2.25"
  assertEq (f32Add 0xc0100000#32 0x3fc00000#32) 0xbf400000#32 "-2.25 + 1.5 = -0.75"
  let dotPos := wmmaDot16Bf16F32
    (fun k : Fin 16 => if k.val < 4 then 0x3fc0#16 else 0#16)
    (fun k : Fin 16 => if k.val < 4 then 0x3f00#16 else 0#16)
    0x40000000#32
  assertEq dotPos 0x40a00000#32 "wmma 16x16x16 frac 2.0 + 4*(1.5*0.5) = 5.0"
  let dotCancel := wmmaDot16Bf16F32
    (fun k : Fin 16 => if k.val % 2 == 0 then 0x3fc0#16 else 0xbfc0#16)
    (fun _ : Fin 16 => 0x3f00#16)
    0x3f400000#32
  assertEq dotCancel 0x3f400000#32 "wmma 16x16x16 alternating +/- cancellation + 0.75"
  assertEq (f32Sub 0x40100000#32 0x3fc00000#32) 0x3f400000#32 "f32Sub 2.25 - 1.5 = 0.75"
  assertEq (f32Max 0xbf800000#32 0x3f800000#32) 0x3f800000#32 "f32Max(-1.0, 1.0) = 1.0"
  -- IEEE_MODE sNaN quieting vs qNaN propagation in v_max_f32:
  assertTrue (f32IsSNan 0x7f800001#32) "0x7f800001 is sNaN"
  assertTrue (!(f32IsSNan 0x7fc00001#32)) "0x7fc00001 is qNaN"
  assertEq (f32Max 0x7f800001#32 0x3f800000#32) 0x7fc00001#32 "f32Max quiets first-arg sNaN"
  assertEq (f32Max 0x3f800000#32 0x7f800005#32) 0x7fc00005#32 "f32Max quiets second-arg sNaN"
  assertEq (f32Max 0x7fc00000#32 0x3f800000#32) 0x3f800000#32 "f32Max(qNaN, 1.0) = 1.0"
  assertEq (f32Max 0x3f800000#32 0x7fc00000#32) 0x3f800000#32 "f32Max(1.0, qNaN) = 1.0"
  -- Single-rounding IEEE-754 f32Fma vs doubly-rounded f32Add(f32Mul):
  -- a = b = 1 + 2^-12 (0x3f800800), c = -(1 + 2^-11) (0xbf801000):
  -- exact a*b + c = 2^-24 (0x33800000), while double rounding flushes a*b to 1 + 2^-11 -> 0.0!
  let fmaA := 0x3f800800#32
  let fmaC := 0xbf801000#32
  assertEq (f32Add (f32Mul fmaA fmaA) fmaC) 0x00000000#32 "doubly-rounded mul+add loses 2^-24"
  assertEq (f32Fma fmaA fmaA fmaC) 0x33800000#32 "single-rounded f32Fma preserves exact 2^-24"
  assertEq (f32Rcp (natToF32Bits 1)) (natToF32Bits 1) "f32Rcp 1.0 = 1.0"
  assertEq (f32Rcp (natToF32Bits 4)) 0x3e800000#32 "f32Rcp 4.0 = 0.25"
  assertEq (f32Exp2 0#32) (natToF32Bits 1) "f32Exp2 0.0 = 1.0"
  assertEq (f32Exp2 (natToF32Bits 5)) (natToF32Bits 32) "f32Exp2 5.0 = 32.0"
  assertEq (vPermB32 0x3fc01234#32 0x3f805678#32 0x07060302#32) (packBf16Pair 0x3f80#16 0x3fc0#16) "vPermB32 bf16 pack"
  assertEq (dsSwizzleBitMode 0x041F 0) 1 "dsSwizzleBitMode xor1 lane 0 -> 1"

private def testOfficialRdna3IsaTableProvenance (repoRoot : System.FilePath) : IO Unit := do
  let isaPath := repoRoot / "specs" / "amdgpu" / "rdna3_isa_table.json"
  let dec ← loadCdna3XmlDecoder isaPath
  assertEq dec.archName "AMD RDNA 3" "rdna3 arch name"
  assertEq dec.instrCount 1148 "rdna3 instruction_count"
  assertEq dec.encodingCount 47 "rdna3 encoding_count"
  assertTrue (dec.instructions.contains "v_wmma_f32_16x16x16_bf16") "contains v_wmma_f32_16x16x16_bf16"
  assertTrue (dec.instructions.contains "global_load_b128") "contains global_load_b128"
  assertTrue (dec.instructions.contains "global_store_b32") "contains global_store_b32"
  assertTrue (dec.instructions.contains "ds_load_b32") "contains ds_load_b32"
  assertTrue (dec.instructions.contains "ds_store_b32") "contains ds_store_b32"
  assertTrue (dec.instructions.contains "s_waitcnt_vscnt") "contains s_waitcnt_vscnt"
  assertEq rdna3SpecArch "AMD RDNA 3" "Rdna3IsaSpec arch"
  assertEq rdna3OfficialInstrCount 1148 "Rdna3IsaSpec instr count"
  assertEq rdna3SpecXmlSha256 "6eee5f8737172adf08c0e7d5994ea916e9555b9c23ccb9ec80d9ee38678733b4" "Rdna3IsaSpec sha256"
  assertTrue (lookupRdna3Spec "v_wmma_f32_16x16x16_bf16").isSome "lookupRdna3Spec wmma"

private def testRdna3OfficialXmlEncoderRoundtrip (repoRoot : System.FilePath) : IO Unit := do
  let isaPath := repoRoot / "specs" / "amdgpu" / "rdna3_isa_table.json"
  let syntheticProg : Cdna3Program := {
    name := "synthetic_rdna3_all_encodings"
    «arch» := "gfx1100"
    vgprCount := 32
    agprCount := 0
    sgprCount := 32
    ldsBytes := 4096
    scratchBytes := 0
    wavefrontSize := 32
    maxFlatWorkgroupSize := 256
    «abi» := {
      kernargBytes := 16
      enableWgIdX := true
      enableWgIdY := false
      enableWgIdZ := false
      vgprWorkitemIdMode := 0
      reqdWorkgroupSize := (32, 1, 1)
      args := [
        { name := "in_ptr", kind := .globalPtr true, offset := 0, size := 8 },
        { name := "n", kind := .u32, offset := 8, size := 4 }
      ]
    }
    blocks := [
      { id := 0
        label := "BB_0_entry"
        instrs := [
          .dsRead .b32 (.v 4 1) 2 0,
          .dsRead .b64 (.v 6 2) 2 16,
          .dsRead .b128 (.v 8 4) 2 32,
          .dsWrite .b32 2 (.v 4 1) 0,
          .dsWrite .b64 2 (.v 6 2) 16,
          .dsWrite .b128 2 (.v 8 4) 32,
          .vAlu .mov (.v 4 1) [.v 5 1],
          .vAlu .add (.v 4 1) [.v 5 1, .v 6 1],
          .vAlu .xor (.v 4 1) [.v 5 1, .v 6 1],
          .sMovB32 10 11,
          .sAddU32 10 11 12,
          .sSubU32 10 11 12,
          .sCmpLtU32 10 12,
          .sCmpLgZeroU32 2,
          .sWaitcnt 0 0,
          .sBarrier,
          .sNop,
          .sCbranchScc1 1,
          .sBranch 1,
          .sLoad 1 10 0 8,
          .sLoad 2 4 0 0,
          .sLoad 4 12 0 0,
          .sMovkI32 14 7,
          .sLshlB32 14 2 5,
          .sAddImmU32 14 14 3,
          .sMulI32 15 14 10,
          .vAluOp .and_ (.v 2) [.imm 31, .reg (.v 0)],
          .vAluOp .shr (.v 3) [.imm 5, .reg (.v 0)],
          .vAluOp .shl (.v 2) [.imm 2, .reg (.v 2)],
          .vAluOp .xor (.v 3) [.reg (.v 7), .reg (.v 1)],
          .vAluOp .add (.v 2) [.reg (.s 10), .reg (.v 2)],
          .vAluOp .mulLo (.v 2) [.reg (.v 2), .reg (.s 9)],
          .vAluOp .lshlAdd (.v 3) [.reg (.v 7), .imm 5, .reg (.v 3)],
          .globalLoad .b32 (.v 4 1) 2 4 0,
          .globalLoad .b64 (.v 6 2) 2 4 16,
          .globalLoad .b128 (.v 8 4) 2 4 32,
          .globalStore .b32 (.v 4 1) 2 4 0,
          .globalStore .b64 (.v 6 2) 2 4 16,
          .globalStore .b128 (.v 8 4) 2 4 32
        ]
        succs := [1] },
      { id := 1
        label := "BB_1_exit"
        instrs := [.sCbranchScc0 0, .sEndpgm]
        succs := [0] }
    ]
  }
  IO.FS.withTempDir fun tmpDir => do
    let outCo := tmpDir / "synthetic_rdna3.co"
    let rep ← emitAndVerifyCo syntheticProg isaPath outCo (requireEncodeCheck := false)
    assertEq rep.decodeRate 1.0 "rdna3 synthetic decode rate 1.0"
    assertTrue rep.mnemonicsMatch "rdna3 synthetic mnemonics match"
    assertEq rep.scratchBytes 0 "rdna3 synthetic scratch=0"
    assertEq rep.emittedInstrs 41 "rdna3 synthetic emitted instr count"
    assertEq rep.decodedInstrs 41 "rdna3 synthetic decoded instr count"
    assertEq rep.kernargArgCount 2 "rdna3 synthetic kernargArgCount=2"
    assertEq rep.kernelCodeProperties 1032 "rdna3 synthetic kernelCodeProperties=0x0408"
    assertTrue (rep.rsrc2 != 0) "rdna3 synthetic rsrc2 nonzero"

private def branchTargetPc? (blockPc : Std.HashMap Nat Nat) : Cdna3Instr → Option Nat
  | .sCbranchScc1 tb | .sCbranchScc0 tb | .sBranch tb => blockPc.get? tb
  | _ => none

private def testEncodeSoundMatchesXmlEmitter (repoRoot : System.FilePath) : IO Unit := do
  let cdna3Dec ← loadCdna3XmlDecoder (repoRoot / "specs" / "amdgpu" / "cdna3_isa_table.json")
  let rdna3Dec ← loadCdna3XmlDecoder (repoRoot / "specs" / "amdgpu" / "rdna3_isa_table.json")
  let catalog : List (String × VerifiedKernel) := [
    ("swizzled_transpose", OpLean.Examples.SwizzledTranspose.verified),
    ("tiled_mfma_gemm", OpLean.Examples.TiledMfmaGemm.verified),
    ("flash_attention", OpLean.Examples.FlashAttentionKernel.verified),
    ("all_reduce", OpLean.Examples.AllReduceKernel.verified),
    ("all_reduce_rdna3", OpLean.Examples.AllReduceRdna3.verified),
    ("swizzled_transpose_rdna3", OpLean.Examples.SwizzledTransposeRdna3.verified),
    ("wmma_gemm_rdna3", OpLean.Examples.WmmaGemmRdna3.verified),
    ("tiled_wmma_gemm_rdna3", OpLean.Examples.TiledWmmaGemmRdna3.verified),
    ("industrial_wmma_gemm_rdna3", OpLean.Examples.IndustrialWmmaGemmRdna3.verified),
    ("swizzled_transpose_64_rdna3", OpLean.Examples.SwizzledTransposeMultiWaveRdna3.verified),
    ("fused_fma_reduce_rdna3", OpLean.Examples.FusedFmaReduceRdna3.verified)
  ]
  let mut rdna3Instrs := 0
  let mut cdna3Instrs := 0
  let mut rawInstrs := 0
  let mut optInstrs := 0
  for (name, vk) in catalog do
    let checkProg := fun (tag : String) (prog : Cdna3Program) => do
      let isGfx1100 := prog.arch == "gfx1100"
      let dec := if isGfx1100 then rdna3Dec else cdna3Dec
      let descBs := OpLean.AMDGPU.packKernelDescriptor prog 0
      assertEq (OpLean.AMDGPU.unpackKernelDescriptor descBs)
        (some {
          ldsBytes := prog.ldsBytes
          scratchBytes := prog.scratchBytes
          kernargBytes := prog.abi.kernargBytes
          kdDelta := 0
          rsrc3 := OpLean.AMDGPU.packRsrc3For prog
          rsrc1 := OpLean.AMDGPU.packRsrc1For prog
          rsrc2 := OpLean.AMDGPU.packRsrc2For prog
          kernelProps := OpLean.AMDGPU.packKernelPropsFor prog
        }) s!"{name} ({tag}) ElfDescriptorSound round-trip"
      let mut blockPc : Std.HashMap Nat Nat := {}
      let mut byteOff := 0
      for blk in prog.blocks do
        blockPc := blockPc.insert blk.id byteOff
        for ins in blk.instrs do
          let sz ← match OpLeanTool.cdna3InstrByteSize dec prog.arch ins with
            | .ok s => pure s
            | .error e => throw (IO.userError s!"{name} ({tag}): cdna3InstrByteSize failed: {e}")
          byteOff := byteOff + sz
      let mut curPc := 0
      let mut cnt := 0
      for blk in prog.blocks do
        for ins in blk.instrs do
          let emitBytes ← match OpLeanTool.encodeCdna3Instr dec prog.arch curPc blockPc ins with
            | .ok b => pure b
            | .error e => throw (IO.userError s!"{name} ({tag}): encodeCdna3Instr failed at pc={curPc}: {e}")
          let targetPc? := branchTargetPc? blockPc ins
          if isGfx1100 then
            let some word := lowerCdna3InstrRdna3 curPc targetPc? ins
              | throw (IO.userError s!"{name} ({tag}): lowerCdna3InstrRdna3 returned none at pc={curPc} for {ins.mnemonicFor prog.arch}")
            assertEq word.encodeBytes.toList emitBytes.toList s!"{name} ({tag}) gfx1100 bytes@{curPc}"
            assertEq (Rdna3DecodedWord.decodeBytes word.encodeBytes) (some word)
              s!"{name} ({tag}) gfx1100 decode@{curPc}"
          else
            let some word := lowerCdna3InstrCdna3 curPc targetPc? ins
              | throw (IO.userError s!"{name} ({tag}): lowerCdna3InstrCdna3 returned none at pc={curPc} for {ins.mnemonicFor prog.arch}")
            assertEq word.encodeBytes.toList emitBytes.toList s!"{name} ({tag}) gfx942 bytes@{curPc}"
            assertEq (Cdna3DecodedWord.decodeBytes word.encodeBytes) (some word)
              s!"{name} ({tag}) gfx942 decode@{curPc}"
          curPc := curPc + emitBytes.size
          cnt := cnt + 1
      return cnt
    let nRaw ← checkProg "raw" vk.compiled
    let nOpt ← checkProg "opt" vk.compiledOptimized
    let _ ← checkProg "emitted" vk.emitted
    rawInstrs := rawInstrs + nRaw
    optInstrs := optInstrs + nOpt
    if vk.compiled.arch == "gfx1100" then
      rdna3Instrs := rdna3Instrs + nRaw
    else
      cdna3Instrs := cdna3Instrs + nRaw
  assertTrue (optInstrs < rawInstrs)
    s!"Expected fallthrough elision to strictly reduce instruction count (raw={rawInstrs}, opt={optInstrs})"
  assertTrue (rdna3Instrs > 0 && cdna3Instrs > 0)
    s!"Expected non-zero verified instructions on both architectures (gfx1100={rdna3Instrs}, gfx942={cdna3Instrs})"
  let newOpsInstrs : List Cdna3Instr := [
    .vAlu .fadd (.v 4 1) [.v 5 1, .v 6 1],
    .vAlu .fsub (.v 4 1) [.v 5 1, .v 6 1],
    .vAlu .fmul (.v 4 1) [.v 5 1, .v 6 1],
    .vAlu .fmax (.v 4 1) [.v 5 1, .v 6 1],
    .vAlu .frcp (.v 4 1) [.v 5 1],
    .vAluOp .fadd (.v 4 1) [.imm 1, .reg (.v 6 1)],
    .vAluOp .fsub (.v 4 1) [.reg (.s 2), .reg (.v 6 1)],
    .vAluOp .fmul (.v 4 1) [.reg (.s 2), .reg (.v 6 1)],
    .vAluOp .fmax (.v 4 1) [.imm 0, .reg (.v 6 1)],
    .vAluOp .frcp (.v 4 1) [.reg (.v 5 1)],
    .dsSwizzle (.v 4 1) 5 0x041F
  ]
  for targetArch in ["gfx1100", "gfx942"] do
    let isGfx1100 := targetArch == "gfx1100"
    let dec := if isGfx1100 then rdna3Dec else cdna3Dec
    for ins in newOpsInstrs do
      let emitBytes ← match OpLeanTool.encodeCdna3Instr dec targetArch 0 {} ins with
        | .ok b => pure b
        | .error e => throw (IO.userError s!"newOps ({targetArch}): encodeCdna3Instr failed for {ins.mnemonicFor targetArch}: {e}")
      if isGfx1100 then
        let some word := lowerCdna3InstrRdna3 0 none ins
          | throw (IO.userError s!"newOps (gfx1100): lowerCdna3InstrRdna3 returned none")
        assertEq word.encodeBytes.toList emitBytes.toList s!"newOps (gfx1100) {ins.mnemonicFor targetArch} bytes"
        assertEq (Rdna3DecodedWord.decodeBytes word.encodeBytes) (some word) s!"newOps (gfx1100) decode"
      else
        let some word := lowerCdna3InstrCdna3 0 none ins
          | throw (IO.userError s!"newOps (gfx942): lowerCdna3InstrCdna3 returned none")
        assertEq word.encodeBytes.toList emitBytes.toList s!"newOps (gfx942) {ins.mnemonicFor targetArch} bytes"
        assertEq (Cdna3DecodedWord.decodeBytes word.encodeBytes) (some word) s!"newOps (gfx942) decode"
  IO.println s!"[tests] EncodeSound + ElfDescriptorSound byte-for-byte XML emitter match verified: gfx1100={rdna3Instrs}, gfx942={cdna3Instrs}, raw={rawInstrs}, opt={optInstrs}, newOps={newOpsInstrs.length}x2"

private def testVerifiedDslEmitAndAuditLiveLean (repoRoot : System.FilePath) : IO Unit := do
  let cdna3IsaPath := repoRoot / "specs" / "amdgpu" / "cdna3_isa_table.json"
  let rdna3IsaPath := repoRoot / "specs" / "amdgpu" / "rdna3_isa_table.json"
  let repoBin := repoRoot / ".lake" / "build" / "bin" / "oplean_emit"
  let appSib? := (← IO.appPath).parent.map (· / "oplean_emit")
  let emitBin ← do
    if (← repoBin.pathExists) then pure repoBin
    else match appSib? with
      | some sib => if (← sib.pathExists) then pure sib else pure repoBin
      | none => pure repoBin
  assertTrue (← emitBin.pathExists) s!"oplean_emit binary exists at {emitBin}"
  let rcList ← cliMain ["emit-co", "--list"] (some repoRoot)
  assertEq rcList (0 : UInt32) "emit-co --list exit 0"
  let outSelf ← IO.Process.output {
    cmd := emitBin.toString
    args := #["--self-test"]
    cwd := some repoRoot
  }
  assertEq outSelf.exitCode (0 : UInt32) s!"oplean_emit --self-test exit 0: {outSelf.stderr}"
  let cdna3Dec ← loadCdna3XmlDecoder cdna3IsaPath
  let rdna3Dec ← loadCdna3XmlDecoder rdna3IsaPath
  IO.FS.withTempDir fun tmpDir => do
    let coOutDir := tmpDir / "verified_co"
    let out ← IO.Process.output {
      cmd := emitBin.toString
      args := #["--all", "--out", coOutDir.toString]
      cwd := some repoRoot
    }
    assertEq out.exitCode (0 : UInt32) s!"oplean_emit --all exit 0: {out.stderr}"
    let specs : List (String × Nat × System.FilePath × Cdna3XmlDecoder) := [
      ("swizzled_transpose", 8, cdna3IsaPath, cdna3Dec),
      ("tiled_mfma_gemm", 8, cdna3IsaPath, cdna3Dec),
      ("flash_attention", 8, cdna3IsaPath, cdna3Dec),
      ("all_reduce", 8, cdna3IsaPath, cdna3Dec),
      ("all_reduce_rdna3", 1032, rdna3IsaPath, rdna3Dec),
      ("swizzled_transpose_rdna3", 1032, rdna3IsaPath, rdna3Dec),
      ("wmma_gemm_rdna3", 1032, rdna3IsaPath, rdna3Dec),
      ("tiled_wmma_gemm_rdna3", 1032, rdna3IsaPath, rdna3Dec),
      ("industrial_wmma_gemm_rdna3", 1032, rdna3IsaPath, rdna3Dec),
      ("swizzled_transpose_64_rdna3", 1032, rdna3IsaPath, rdna3Dec),
      ("fused_fma_reduce_rdna3", 1032, rdna3IsaPath, rdna3Dec)
    ]
    for (slug, expProps, isaPath, dec) in specs do
      let coPath := coOutDir / s!"{slug}_verified.co"
      assertTrue (← coPath.pathExists) s!"{coPath} exists"
      let ks ← decodeAmdgpuCoWithDecoder dec coPath
      assertTrue (ks.size ≥ 1) s!"{slug} decoded kernel count"
      assertEq ks[0]!.decodeRate 1.0 s!"{slug} decodeRate"
      assertTrue ks[0]!.undecodedPcs.isEmpty s!"{slug} undecoded empty"
      assertEq ks[0]!.scratchBytes 0 s!"{slug} scratch=0"
      assertTrue (ks[0]!.kernargArgCount > 0) s!"{slug} kernargArgCount > 0"
      assertEq ks[0]!.kernelCodeProperties expProps s!"{slug} kernelCodeProperties"
      assertTrue (ks[0]!.rsrc2 != 0) s!"{slug} rsrc2 != 0"
      let res ← auditAmdgpu coPath (tmpDir / "audit" / slug) isaPath true false repoRoot
      assertEq res.verdict "PROVED" s!"{slug} audit verdict: {res.leanOutput}"
      assertTrue res.leanChecked s!"{slug} audit leanChecked"

private def isLowerHex64 (s : String) : Bool :=
  s.length == 64 && s.toList.all fun c =>
    ('0' ≤ c && c ≤ '9') || ('a' ≤ c && c ≤ 'f')

private def testEmitCertificationManifest (repoRoot : System.FilePath) : IO Unit := do
  let repoBin := repoRoot / ".lake" / "build" / "bin" / "oplean_emit"
  let appSib? := (← IO.appPath).parent.map (· / "oplean_emit")
  let emitBin ← do
    if (← repoBin.pathExists) then pure repoBin
    else match appSib? with
      | some sib => if (← sib.pathExists) then pure sib else pure repoBin
      | none => pure repoBin
  assertTrue (← emitBin.pathExists) s!"oplean_emit binary exists at {emitBin}"
  IO.FS.withTempDir fun tmpDir => do
    let coOutDir := tmpDir / "verified_co"
    let manifestPath := tmpDir / "manifest" / "cert_manifest.json"
    let out ← IO.Process.output {
      cmd := emitBin.toString
      args := #["--all", "--out", coOutDir.toString, "--manifest", manifestPath.toString]
      cwd := some repoRoot
    }
    assertEq out.exitCode (0 : UInt32) s!"oplean_emit --manifest exit 0: {out.stderr}"
    assertTrue (← manifestPath.pathExists) s!"manifest exists at {manifestPath}"
    let rawJson ← IO.FS.readFile manifestPath
    let doc ← match Lean.Json.parse rawJson with
      | .ok j => pure j
      | .error e => throw (IO.userError s!"Manifest JSON parse error: {e}")
    let schemaVer := ((doc.getObjVal? "schema_version").toOption.bind fun v => (v.getNat?).toOption).getD 0
    assertEq schemaVer 1 "manifest schema_version"
    let kernelCount := ((doc.getObjVal? "kernel_count").toOption.bind fun v => (v.getNat?).toOption).getD 0
    assertEq kernelCount 11 "manifest kernel_count"
    let kernels ← match (doc.getObjVal? "kernels").toOption.bind fun v => (v.getArr?).toOption with
      | some arr => pure arr
      | none => throw (IO.userError "Manifest missing kernels array")
    assertEq kernels.size 11 "manifest kernels.size"
    for entry in kernels do
      let slug := ((entry.getObjVal? "slug").toOption.bind fun v => (v.getStr?).toOption).getD "<missing>"
      let outPathStr ← match (entry.getObjVal? "out_path").toOption.bind fun v => (v.getStr?).toOption with
        | some s => pure s
        | none => throw (IO.userError s!"{slug}: missing out_path")
      let coSha := ((entry.getObjVal? "co_sha256").toOption.bind fun v => (v.getStr?).toOption).getD ""
      let kdSha := ((entry.getObjVal? "kd_sha256").toOption.bind fun v => (v.getStr?).toOption).getD ""
      assertTrue (isLowerHex64 coSha) s!"{slug}: valid 64-hex co_sha256"
      assertTrue (isLowerHex64 kdSha) s!"{slug}: valid 64-hex kd_sha256"
      let actualCoBytes ← IO.FS.readBinFile (System.FilePath.mk outPathStr)
      assertEq coSha (sha256Hex actualCoBytes) s!"{slug}: co_sha256 matches on-disk .co"
      let decRate := ((entry.getObjVal? "decode_rate").toOption.bind fun v => (v.getNum?).toOption).map (·.toFloat)
      assertEq decRate (some 1.0) s!"{slug}: decode_rate == 1.0"
      let mnemMatch := ((entry.getObjVal? "mnemonics_match").toOption.bind fun v => (v.getBool?).toOption).getD false
      assertTrue mnemMatch s!"{slug}: mnemonics_match == true"
      let scrBytes := ((entry.getObjVal? "scratch_bytes").toOption.bind fun v => (v.getNat?).toOption).getD 999
      assertEq scrBytes 0 s!"{slug}: scratch_bytes == 0"
      let rawInstrs := ((entry.getObjVal? "raw_instrs").toOption.bind fun v => (v.getNat?).toOption).getD 0
      let optInstrs := ((entry.getObjVal? "opt_instrs").toOption.bind fun v => (v.getNat?).toOption).getD 0
      assertTrue (optInstrs > 0 && optInstrs ≤ rawInstrs) s!"{slug}: 0 < opt_instrs ({optInstrs}) <= raw_instrs ({rawInstrs})"

private def testExportLlmAndRecursiveCorpusScan (repoRoot : System.FilePath) : IO Unit := do
  let isaPath := repoRoot / "specs" / "amdgpu" / "cdna3_isa_table.json"
  let corpusDir := repoRoot / "tests" / "corpus" / "aiter_gfx942"
  IO.FS.withTempDir fun tmpDir => do
    -- 1. Export LLM bundle on a CfgRegSafe kernel and verify its generated stub passes live Lean!
    let provedCo := corpusDir / "bf16gemm_fp32bf16_tn_32x64_bshuffle_splitk.co"
    let expProved ← exportLlmBundle provedCo (tmpDir / "llm_out") isaPath true
    assertEq expProved.verdict "PROVED_CFG_REG_SAFE" "exportLlm proved verdict"
    assertTrue (← (System.FilePath.mk expProved.contextJsonPath).pathExists) "context.json exists"
    assertTrue (← (System.FilePath.mk expProved.promptMdPath).pathExists) "prompt.md exists"
    let stubPath := System.FilePath.mk expProved.stubLeanPath
    assertTrue (← stubPath.pathExists) "stub.lean exists"
    let ctxRaw ← IO.FS.readFile (System.FilePath.mk expProved.contextJsonPath)
    let ctxJson ← match Lean.Json.parse ctxRaw with
      | .ok j => pure j
      | .error e => throw (IO.userError s!"exportLlm context.json parse error: {e}")
    let schemaVer := ((ctxJson.getObjVal? "schema_version").toOption.bind fun v => (v.getNat?).toOption).getD 0
    assertEq schemaVer 1 "exportLlm schema_version"
    let blks := ((ctxJson.getObjVal? "blocks").toOption.bind fun v => (v.getArr?).toOption).getD #[]
    assertTrue (!blks.isEmpty) "exportLlm blocks non-empty"
    let (okStub, stubOut) ← runLeanCert stubPath repoRoot
    assertTrue okStub s!"exportLlm proved stub live Lean failed: {stubOut}"

    -- 2. Verify all_reduce.co is provably safe under CDNA3 FeatureVmemWriteVgprInOrder,
    --    and export LLM bundle on a real FAIL hazard kernel (fwd_hd128_bf16_causal_rtz.co)
    let allReduceCo := corpusDir / "all_reduce.co"
    let expAllReduce ← exportLlmBundle allReduceCo (tmpDir / "llm_out") isaPath true
    assertTrue (expAllReduce.verdict.startsWith "PROVED_CFG_") s!"all_reduce proved verdict: {expAllReduce.verdict}"
    assertEq expAllReduce.regHazardCount 0 "all_reduce regHazardCount == 0"

    let failCo := corpusDir / "fwd_hd128_bf16_causal_rtz.co"
    let expFail ← exportLlmBundle failCo (tmpDir / "llm_out") isaPath true
    assertEq expFail.verdict "FAIL" "exportLlm fail verdict"
    assertEq expFail.regHazardCount 8 "fwd_hd128_bf16_causal_rtz regHazardCount"
    let promptMd ← IO.FS.readFile (System.FilePath.mk expFail.promptMdPath)
    assertTrue (promptMd.contains "Counterexample Path Disassembly") "prompt.md has counterexample disassembly"

    -- 3. Test scanAmdgpuCorpus with --no-lean + json-out on corpusDir
    let scanJsonPath := tmpDir / "scan" / "corpus_scan.json"
    let scanReportPath := tmpDir / "scan" / "corpus_scan.md"
    let scanRes ← scanAmdgpuCorpus corpusDir (tmpDir / "scan_certs") isaPath (some scanReportPath) false true repoRoot (some scanJsonPath)
    assertEq scanRes.kernelCount 5 "scanAmdgpuCorpus kernelCount == 5"
    assertTrue (← scanJsonPath.pathExists) "scan jsonOutPath exists"
    let scanRaw ← IO.FS.readFile scanJsonPath
    let scanJson ← match Lean.Json.parse scanRaw with
      | .ok j => pure j
      | .error e => throw (IO.userError s!"scanJson parse error: {e}")
    let kc := ((scanJson.getObjVal? "kernel_count").toOption.bind fun v => (v.getNat?).toOption).getD 0
    assertEq kc 5 "scanJson kernel_count"

private def encodeU32PairLE (w0 w1 : Nat) : ByteArray :=
  ByteArray.mk #[
    UInt8.ofNat (w0 &&& 0xFF),
    UInt8.ofNat ((w0 >>> 8) &&& 0xFF),
    UInt8.ofNat ((w0 >>> 16) &&& 0xFF),
    UInt8.ofNat ((w0 >>> 24) &&& 0xFF),
    UInt8.ofNat (w1 &&& 0xFF),
    UInt8.ofNat ((w1 >>> 8) &&& 0xFF),
    UInt8.ofNat ((w1 >>> 16) &&& 0xFF),
    UInt8.ofNat ((w1 >>> 24) &&& 0xFF)
  ]

private def testDecoderLiteralAndDsRead2Regression (repoRoot : System.FilePath) : IO Unit := do
  let isaPath := repoRoot / "specs" / "amdgpu" / "cdna3_isa_table.json"
  let dec ← loadCdna3XmlDecoder isaPath

  -- 1. VOP2 literal constant: `v_mul_i32_i24 v72, 80, v72` (0x0c9090ff 0x00000050)
  -- Must NOT mis-decode LITERAL=0x50 as scalar register s80.
  let litBytes := encodeU32PairLE 0x0c9090ff 0x00000050
  let diLit := dec.decodeOne litBytes 0 0
  assertTrue diLit.decodedOk "v_mul_i32_i24 literal decodedOk"
  assertEq diLit.mnemonic "v_mul_i32_i24" "v_mul_i32_i24 mnemonic"
  assertEq diLit.readSgprs #[] "v_mul_i32_i24 literal must not emit s80"
  assertEq diLit.readVgprs #[72] "v_mul_i32_i24 readVgprs"
  assertEq diLit.writeVgprs #[72] "v_mul_i32_i24 writeVgprs"

  -- 2. Two-offset ENC_DS: `ds_read2_b32` with offset0=2, offset1=3 (0xd86e0302 0x0a000002)
  -- OFFSET0=2 scales by 4B -> byte offset 8 (4B-aligned), NOT raw packed 0x0302 = 770.
  let dsBytes := encodeU32PairLE 0xd86e0302 0x0a000002
  let diDs := dec.decodeOne dsBytes 0 0
  assertTrue diDs.decodedOk "ds_read2_b32 decodedOk"
  assertEq diDs.mnemonic "ds_read2_b32" "ds_read2_b32 mnemonic"
  assertEq diDs.ldsWidthBytes 4 "ds_read2_b32 ldsWidthBytes"
  assertEq diDs.ldsOffset 8 "ds_read2_b32 scaled ldsOffset"
  assertTrue (diDs.ldsOffset % 4 == 0) "ds_read2_b32 aligned mod 4"

  -- 3. CDNA3 FeatureVmemWriteVgprInOrder: VMEM->VMEM WAW allowed, VMEM->VALU and LGKM->VMEM WAW rejected
  assertTrue (OpLean.AMDGPU.checkScoreboardReg [
    .issueVm [10, 11] [16] false,
    .issueVm [10, 11] [16] false
  ]) "VMEM->VMEM WAW allowed under FeatureVmemWriteVgprInOrder"
  assertEq (OpLean.AMDGPU.checkScoreboardReg [
    .issueVm [10, 11] [44] false,
    .valuOrMfma [] [44]
  ]) false "VMEM->VALU WAW rejected"
  assertEq (OpLean.AMDGPU.checkScoreboardReg [
    .issueLgkm [10] [16] false false,
    .issueVm [10, 11] [16] false
  ]) false "LGKM->VMEM cross-pipe WAW rejected"

private def testFastCfgCertAndZeroTcbBinaryLifterLiveLean (repoRoot : System.FilePath) : IO Unit := do
  let isaPath := repoRoot / "specs" / "amdgpu" / "cdna3_isa_table.json"
  let dec ← loadCdna3XmlDecoder isaPath
  let corpusDir := repoRoot / "tests" / "corpus" / "aiter_gfx942"
  let entries ← corpusDir.readDir
  let coPaths := ((entries.filter fun e => (e.path.extension.getD "").toLower == "co").map (·.path)).qsort
    fun a b => (a.fileName.getD "") < (b.fileName.getD "")
  assertEq coPaths.size 5 "5 corpus .co files"
  for co in coPaths do
    let ks ← decodeAmdgpuCoWithDecoder dec co
    let ir := cfgFromDecodedKernel ks[0]!
    let nopSol := solveCfgNopHazards ir
    assertTrue nopSol.liftedOk s!"{co} in-kernel liftWordsToCfgs succeeded"
    assertTrue nopSol.sbMatchesIr s!"{co} lifted SbCfg matches host CFG block-for-block"

  let repoBin := repoRoot / ".lake" / "build" / "bin" / "oplean_emit"
  let appSib? := (← IO.appPath).parent.map (· / "oplean_emit")
  let emitBin ← do
    if (← repoBin.pathExists) then pure repoBin
    else match appSib? with
      | some sib => if (← sib.pathExists) then pure sib else pure repoBin
      | none => pure repoBin

  IO.FS.withTempDir fun tmpDir => do
    let swizCo := tmpDir / "swizzled_transpose_verified.co"
    let out ← IO.Process.output {
      cmd := emitBin.toString
      args := #["swizzled_transpose", "--out", swizCo.toString]
      cwd := some repoRoot
    }
    assertEq out.exitCode (0 : UInt32) s!"emit swizzled_transpose: {out.stderr}"
    let resFull ← auditAmdgpu swizCo (tmpDir / "cert_swiz") isaPath true false repoRoot true
    assertEq resFull.verdict "PROVED" s!"swizzled_transpose --certify-binary: {resFull.leanOutput}"
    assertTrue resFull.leanChecked "swizzled_transpose leanChecked"
    assertTrue resFull.binaryLifted "swizzled_transpose binaryLifted"
    assertTrue resFull.cfgNopSafe "swizzled_transpose cfgNopSafe"
    assertTrue resFull.binaryHardwareCertified "swizzled_transpose binaryHardwareCertified"
    let certTxt ← IO.FS.readFile (System.FilePath.mk (resFull.certPath.getD ""))
    assertTrue (certTxt.contains "checkBinaryFullHardwareTrieSafe_sound") "uses checkBinaryFullHardwareTrieSafe_sound"

    let allRedCo := corpusDir / "all_reduce.co"
    let resAr ← auditAmdgpu allRedCo (tmpDir / "cert_ar") isaPath true false repoRoot true
    assertEq resAr.verdict "PROVED" s!"all_reduce --certify-binary: {resAr.leanOutput}"
    assertTrue resAr.binaryLifted "all_reduce binaryLifted"
    assertTrue resAr.binaryHardwareCertified "all_reduce binaryHardwareCertified"
    let arTxt ← IO.FS.readFile (System.FilePath.mk (resAr.certPath.getD ""))
    -- With destination-less SMEM ops (`s_store_dword`/`s_atomic_inc`) honestly tracked via
    -- `kSbSmemNoDstTag`, AITER `all_reduce.co` has an unwaited SMEM op across `s_barrier` at block 94,
    -- so its Zero-TCB binary certificate is `checkBinarySbRegTrieSafe_sound` (CfgRegSafe).
    assertTrue (arTxt.contains "checkBinarySbRegTrieSafe_sound") "all_reduce uses checkBinarySbRegTrieSafe_sound"

private def testCdna3SnopHardwareHazardsVerifier (repoRoot : System.FilePath) : IO Unit := do
  let mS20 := regsToMask [2020]
  let mV4 := regsToMask [4]
  let mV5 := regsToMask [5]
  let mA0_3 := regsToMask [1000, 1001, 1002, 1003]

  -- 1. SALU writes M0 -> VMEM LDS DMA (1 wait state)
  let saluM0 := Cdna3NopKind.salu true
  let ldsDma := Cdna3NopKind.vmem 0 mV4 0 0 0 true
  assertEq (nopBlockSafe emptyNopWheel [saluM0, ldsDma]) false "M0->LDS DMA 0 waits rejected"
  assertEq (nopBlockSafe emptyNopWheel [saluM0, .sNop 1, ldsDma]) true "M0->LDS DMA 1 wait safe"

  -- 2. VALU writes SGPR -> VALU reads SGPR (2 waits) & VMEM reads SGPR (5 waits)
  let valuDefSg := Cdna3NopKind.valu 0 mS20 mV4 0 false false false false false false false 0
  let valuUseSg := Cdna3NopKind.valu mS20 0 0 mV5 false false false false false false false 0
  let vmemUseSg := Cdna3NopKind.vmem mS20 mV4 0 0 0 false
  assertEq (nopBlockSafe emptyNopWheel [valuDefSg, .sNop 1, valuUseSg]) false "VALU->SGPR->VALU 1 wait rejected"
  assertEq (nopBlockSafe emptyNopWheel [valuDefSg, .sNop 2, valuUseSg]) true "VALU->SGPR->VALU 2 waits safe"
  assertEq (nopBlockSafe emptyNopWheel [valuDefSg, .sNop 4, vmemUseSg]) false "VALU->SGPR->VMEM 4 waits rejected"
  assertEq (nopBlockSafe emptyNopWheel [valuDefSg, .sNop 5, vmemUseSg]) true "VALU->SGPR->VMEM 5 waits safe"

  -- 3. VALU writes VGPR -> DPP (2 waits), v_readlane (1 wait), v_writelane (0 waits!)
  let valuDefVg := Cdna3NopKind.valu 0 0 0 mV4 false false false false false false false 0
  let dppUseVg  := Cdna3NopKind.valu 0 0 mV4 mV5 false false false true false false false 0
  let rlaneUseVg := Cdna3NopKind.valu 0 mS20 mV4 0 false false false false true false false 0
  let wlaneDefVg := Cdna3NopKind.valu mS20 0 mV4 mV4 false false false false true false false 0
  assertEq (nopBlockSafe emptyNopWheel [valuDefVg, .sNop 1, dppUseVg]) false "VGPR->DPP 1 wait rejected"
  assertEq (nopBlockSafe emptyNopWheel [valuDefVg, .sNop 2, dppUseVg]) true "VGPR->DPP 2 waits safe"
  assertEq (nopBlockSafe emptyNopWheel [valuDefVg, rlaneUseVg]) false "VGPR->v_readlane 0 waits rejected"
  assertEq (nopBlockSafe emptyNopWheel [valuDefVg, .sNop 1, rlaneUseVg]) true "VGPR->v_readlane 1 wait safe"
  assertEq (nopBlockSafe emptyNopWheel [valuDefVg, wlaneDefVg]) true "VGPR->v_writelane 0 waits allowed"

  -- 4. TRANS -> non-TRANS VALU (1 wait) vs TRANS -> TRANS (0 waits)
  let transDef := Cdna3NopKind.valu 0 0 mV5 mV4 false true false false false false false 0
  let valuUse  := Cdna3NopKind.valu 0 0 mV4 mV5 false false false false false false false 0
  let transUse := Cdna3NopKind.valu 0 0 mV4 mV5 false true false false false false false 0
  assertEq (nopBlockSafe emptyNopWheel [transDef, valuUse]) false "TRANS->VALU 0 waits rejected"
  assertEq (nopBlockSafe emptyNopWheel [transDef, .sNop 1, valuUse]) true "TRANS->VALU 1 wait safe"
  assertEq (nopBlockSafe emptyNopWheel [transDef, transUse]) true "TRANS->TRANS forwarding allowed"

  -- 5. XDL MFMA 2-pass (5 waits), 4-pass (7 waits), same-MFMA SrcC forwarding (0 waits), VGPR SrcC WAR (3 waits)
  let mfma2p := Cdna3NopKind.mfma 25 2 true false false mA0_3 mV4 mA0_3 false
  let mfma4p := Cdna3NopKind.mfma 7 4 true false false mA0_3 mV4 mA0_3 false
  let mfma4pVgC := Cdna3NopKind.mfma 7 4 true false false mA0_3 mV5 mV4 true
  let readA := Cdna3NopKind.valu 0 0 mA0_3 mV5 false false false false false false false 0
  assertEq (nopBlockSafe emptyNopWheel [mfma2p, .sNop 4, readA]) false "2-pass XDL MFMA 4 waits rejected"
  assertEq (nopBlockSafe emptyNopWheel [mfma2p, .sNop 5, readA]) true "2-pass XDL MFMA 5 waits safe"
  assertEq (nopBlockSafe emptyNopWheel [mfma4p, .sNop 6, readA]) false "4-pass XDL MFMA 6 waits rejected"
  assertEq (nopBlockSafe emptyNopWheel [mfma4p, .sNop 7, readA]) true "4-pass XDL MFMA 7 waits safe"
  assertEq (nopBlockSafe emptyNopWheel [mfma4p, mfma4p]) true "4-pass same-MFMA full SrcC 0 waits safe"
  assertEq (nopBlockSafe emptyNopWheel [mfma4pVgC, .sNop 2, valuDefVg]) false "4-pass XDL VGPR SrcC WAR 2 waits rejected"
  assertEq (nopBlockSafe emptyNopWheel [mfma4pVgC, .sNop 3, valuDefVg]) true "4-pass XDL VGPR SrcC WAR 3 waits safe"

  -- 6. Cyclic NopCfg across loop back-edge + real aiter .co s_nop detection
  let badLoopCfg : NopCfg := [⟨[ldsDma, saluM0], [0]⟩]
  let okLoopCfg  : NopCfg := [⟨[ldsDma, saluM0, .sNop 1], [0]⟩]
  assertEq (checkCfgNopSafe badLoopCfg [emptyNopWheel]) false "cyclic M0->LDS DMA back-edge hazard rejected"
  assertEq (checkCfgNopSafe okLoopCfg [emptyNopWheel]) true "cyclic M0->LDS DMA with s_nop safe"

  let isaPath := repoRoot / "specs" / "amdgpu" / "cdna3_isa_table.json"
  let dec ← loadCdna3XmlDecoder isaPath
  let corpusDir := repoRoot / "tests" / "corpus" / "aiter_gfx942"
  let ksAr ← decodeAmdgpuCoWithDecoder dec (corpusDir / "all_reduce.co")
  let nopAr := solveCfgNopHazards (cfgFromDecodedKernel ksAr[0]!)
  assertEq nopAr.cfgNopSafe false "all_reduce.co has s_nop hazard on gfx942"
  assertTrue (nopAr.nopHazards.any (·.code == "AMDGPU_SNOP_VALU_SGPR_VALU")) "all_reduce.co AMDGPU_SNOP_VALU_SGPR_VALU"
  let ksFm ← decodeAmdgpuCoWithDecoder dec (corpusDir / "flatmm_uk_gfx9_f16f8_128x256x128_1x4x1_16x16x32.co")
  let nopFm := solveCfgNopHazards (cfgFromDecodedKernel ksFm[0]!)
  assertEq nopFm.cfgNopSafe false "flatmm.co has s_nop hazard on gfx942"
  assertTrue (nopFm.nopHazards.any (·.code == "AMDGPU_SNOP_M0")) "flatmm.co AMDGPU_SNOP_M0"

private def testCompletenessFailWitnessRefutationLiveLean (repoRoot : System.FilePath) : IO Unit := do
  let isaPath := repoRoot / "specs" / "amdgpu" / "cdna3_isa_table.json"
  let loopBugPath := repoRoot / "tests" / "fixtures" / "mi300x_cfg_loop_waitcnt_bug.s"
  let loopIr ← parseAmdgpuCfgAsm loopBugPath isaPath
  let loopSol := solveCfgScoreboard loopIr
  assertEq loopSol.cfgRegSafe false "loop bug cfgRegSafe == false"
  assertTrue (!loopSol.regHazards.isEmpty) "loop bug has regHazards"
  for h in loopSol.regHazards do
    assertTrue h.witnessVerified s!"loop bug witnessVerified at {h.loc}"
    let w : FailWitness := ⟨h.pathBlocks.toList, h.lastInstrCount⟩
    assertTrue (checkRegFailWitness loopIr.toSbCfg w) "checkRegFailWitness == true on loop bug"
    assertTrue (checkAuditRegCertificate loopIr.toSbCfg (.refutedByPath w)) "dichotomy verifies .refutedByPath"

  let failCo := repoRoot / "tests" / "corpus" / "aiter_gfx942" / "fwd_hd128_bf16_causal_rtz.co"
  IO.FS.withTempDir fun tmpDir => do
    let failRes ← auditAmdgpu failCo (tmpDir / "audit_fail") isaPath false false repoRoot
    assertEq failRes.verdict "FAIL" "fwd_hd128 verdict == FAIL"
    assertEq failRes.regHazardCount 8 "fwd_hd128 regHazardCount == 8"
    assertEq failRes.witnessVerifiedCount 8 "100% of fwd_hd128 hazards have verified FailWitness"
    let expFail ← exportLlmBundle failCo (tmpDir / "llm_fail") isaPath true
    let stubPath := System.FilePath.mk expFail.stubLeanPath
    let stubTxt ← IO.FS.readFile stubPath
    assertTrue (stubTxt.contains "theorem cfg_not_reg_safe : ¬ CfgRegSafe kernelCfg") "stub emits cfg_not_reg_safe"
    let (okStub, stubOut) ← runLeanCert stubPath repoRoot
    assertTrue okStub s!"live Lean check of ¬ CfgRegSafe failed: {stubOut}"

private def testPatchCoBinaryOptimizerLiveLean (repoRoot : System.FilePath) : IO Unit := do
  let isaPath := repoRoot / "specs" / "amdgpu" / "cdna3_isa_table.json"
  let inCo := repoRoot / "tests" / "corpus" / "aiter_gfx942" / "all_reduce.co"
  IO.FS.withTempDir fun tmpDir => do
    let outCo := tmpDir / "all_reduce_patched.co"
    let certOut := tmpDir / "all_reduce_patch_cert.lean"
    let res ← patchAmdgpuCo inCo outCo (some certOut) isaPath true repoRoot
    assertEq res.verdict "PROVED" s!"patch-co live Lean verdict: {res.leanOutput}"
    assertTrue res.leanChecked "patch-co leanChecked"
    assertTrue res.zeroTcbBinaryCertified "patch-co zeroTcbBinaryCertified"
    assertEq res.origByteSize res.patchedByteSize "patch-co preserves exact ELF byte size"
    -- Under non-FIFO SMEM hazard checking (`waitLgkmQueue`), 1 of 8 waitcnt relaxations is rejected:
    assertEq res.patchCount 7 "all_reduce.co 7 waitcnt patches applied"
    assertEq res.relaxedCount 7 "all_reduce.co 7 relaxations"
    let certTxt ← IO.FS.readFile certOut
    assertTrue (certTxt.contains "checkPatchedBinarySbRegTrieSafe_sound") "uses Zero-TCB checkPatchedBinarySbRegTrieSafe_sound"

    -- Re-audit patched .co: must remain CfgRegSafe with 0 remaining relaxable waitcnts!
    let reAudit ← auditAmdgpu outCo (tmpDir / "reaudit") isaPath false true repoRoot
    assertTrue reAudit.cfgRegSafe "patched all_reduce.co remains CfgRegSafe"
    assertEq reAudit.waitcntFindings.size 0 "patched all_reduce.co has 0 remaining waitcnt redundancies"

private def testScalarFeasibilityBranchPruning (repoRoot : System.FilePath) : IO Unit := do
  let b0 : OpLean.AMDGPU.ScalarBasicBlock := {
    scalarOps := [.addConst 38 7 32, .movConst 39 0, .cmpRegConst .le 7 0]
    term := .condScc1 3 1
  }
  let b1 : OpLean.AMDGPU.ScalarBasicBlock := {
    scalarOps := [.addConst 39 39 32, .cmpRegReg .lt 39 38]
    term := .condScc0 2 1
  }
  let b2 : OpLean.AMDGPU.ScalarBasicBlock := { scalarOps := [], term := .uncond [] }
  let b3 : OpLean.AMDGPU.ScalarBasicBlock := { scalarOps := [], term := .uncond [] }
  let demoCfg : OpLean.AMDGPU.ScalarCfg := [b0, b1, b2, b3]
  assertTrue (OpLean.AMDGPU.checkScalarPathInfeasible demoCfg [0, 1, 2])
    "demoCfg bypass path [0, 1, 2] certified infeasible"
  assertEq (OpLean.AMDGPU.checkScalarPathInfeasible demoCfg [0, 1, 1]) false
    "demoCfg valid loop path [0, 1, 1] remains feasible"

  let isaPath := repoRoot / "specs" / "amdgpu" / "cdna3_isa_table.json"
  IO.FS.withTempDir fun tmpDir => do
    let unreachAsm := tmpDir / "scalar_unreachable_race.s"
    IO.FS.writeFile unreachAsm (String.intercalate "\n" [
      ".text",
      ".globl scalar_unreachable_race",
      "scalar_unreachable_race:",
      "  s_mov_b32 s2, 0",
      "  s_add_i32 s3, s1, 32",
      "  s_cmp_le_i32 s1, 0",
      "  s_cbranch_scc1 BB_EXIT",
      "BB_LOAD:",
      "  global_load_dword v4, v[0:1], off",
      "  s_addk_i32 s2, 32",
      "  s_cmp_lt_i32 s2, s3",
      "  s_cbranch_scc0 BB_UNREACH_RACE",
      "BB_SAFE:",
      "  s_waitcnt vmcnt(0)",
      "  v_add_f32 v5, v4, v4",
      "  s_branch BB_EXIT",
      "BB_UNREACH_RACE:",
      "  v_add_f32 v5, v4, v4",
      "BB_EXIT:",
      "  s_endpgm",
      ""
    ])
    let rUnreach ← auditAmdgpu unreachAsm (tmpDir / "u_out") isaPath false false repoRoot
    assertEq rUnreach.regHazardCount 1 "unreachAsm has 1 path-insensitive reg hazard"
    assertEq rUnreach.scalarInfeasibleCount 1 "unreachAsm hazard certified unconditionally scalar-infeasible"

    let reachAsm := tmpDir / "scalar_reachable_race.s"
    IO.FS.writeFile reachAsm (String.intercalate "\n" [
      ".text",
      ".globl scalar_reachable_race",
      "scalar_reachable_race:",
      "  s_mov_b32 s2, 0",
      "  s_add_i32 s3, s1, 32",
      "  s_cmp_le_i32 s1, 0",
      "  s_cbranch_scc1 BB_EXIT",
      "BB_LOAD:",
      "  global_load_dword v4, v[0:1], off",
      "  s_addk_i32 s2, 32",
      "  s_cmp_lt_i32 s2, s3",
      "  s_cbranch_scc1 BB_REACH_RACE",
      "BB_SAFE:",
      "  s_waitcnt vmcnt(0)",
      "  v_add_f32 v5, v4, v4",
      "  s_branch BB_EXIT",
      "BB_REACH_RACE:",
      "  v_add_f32 v5, v4, v4",
      "BB_EXIT:",
      "  s_endpgm",
      ""
    ])
    let rReach ← auditAmdgpu reachAsm (tmpDir / "r_out") isaPath false false repoRoot
    assertEq rReach.regHazardCount 1 "reachAsm has 1 reg hazard"
    assertEq rReach.scalarInfeasibleCount 0 "reachAsm genuine race is NOT pruned"

private def testCdna4Gfx950IsaAndSnop (repoRoot : System.FilePath) : IO Unit := do
  let cdna4Path := repoRoot / "specs" / "amdgpu" / "cdna4_isa_table.json"
  assertTrue (← cdna4Path.pathExists) "cdna4_isa_table.json exists"
  let dec ← loadCdna3XmlDecoder cdna4Path
  assertTrue (dec.archName.contains "CDNA 4") s!"CDNA4 archName: {dec.archName}"
  assertEq dec.instrCount 1240 "CDNA4 instruction_count == 1240"
  assertEq dec.encodingCount 33 "CDNA4 encoding_count == 33"

  let some mfmaScale := dec.instructions.get? "v_mfma_scale_f32_16x16x128_f8f6f4"
    | throw (IO.userError "Missing CDNA4 v_mfma_scale_f32_16x16x128_f8f6f4")
  assertTrue mfmaScale.isMfma "v_mfma_scale isMfma"
  assertTrue (mfmaScale.encodings.any (·.encodingName == "ENC_VOP3PX2")) "uses 128-bit ENC_VOP3PX2"

  let some smfmac := dec.instructions.get? "v_smfmac_f32_16x16x64_bf16"
    | throw (IO.userError "Missing CDNA4 v_smfmac_f32_16x16x64_bf16")
  assertTrue smfmac.isMfma "v_smfmac isMfma"

  let some gLds := dec.instructions.get? "global_load_lds_dwordx4"
    | throw (IO.userError "Missing CDNA4 global_load_lds_dwordx4")
  assertEq gLds.counter "vmcnt" "global_load_lds_dwordx4 vmcnt"
  assertTrue gLds.writesLds "global_load_lds_dwordx4 writesLds"

  -- HardwareHazards: P-pass intervening MFMA advances P wait states, and gfx950 adds +1 wait state
  let mA0 := regsToMask [1000, 1001, 1002, 1003]
  let mA4 := regsToMask [1004, 1005, 1006, 1007]
  let mV0 := regsToMask [0, 1]
  let mV8 := regsToMask [8]
  let mfmaA0_942 := Cdna3NopKind.mfma 7 4 true false false mA0 mV0 mA0 false
  let mfmaA4_942 := Cdna3NopKind.mfma 7 4 true false false mA4 mV0 mA4 false
  let readA0 := Cdna3NopKind.valu 0 0 mA0 mV8 false false false false false false false 0
  assertEq (nopBlockSafe emptyNopWheel [mfmaA0_942, mfmaA4_942, .sNop 2, readA0]) false "4+2=6 < 7 rejected on gfx942"
  assertEq (nopBlockSafe emptyNopWheel [mfmaA0_942, mfmaA4_942, .sNop 3, readA0]) true "4+3=7 >= 7 accepted on gfx942"

  let mfmaA0_950 := Cdna3NopKind.mfma 7 4 true false true mA0 mV0 mA0 false
  assertEq (nopBlockSafe emptyNopWheel [mfmaA0_950, .sNop 7, readA0]) false "gfx950 4-pass MFMA 7 waits rejected"
  assertEq (nopBlockSafe emptyNopWheel [mfmaA0_950, .sNop 8, readA0]) true "gfx950 4-pass MFMA 8 waits accepted"

private def testHopperWgmmaCfgAuditLiveLean (repoRoot : System.FilePath) : IO Unit := do
  IO.FS.withTempDir fun tmpDir => do
    let okPtx := tmpDir / "hopper_doublebuf_ok.ptx"
    IO.FS.writeFile okPtx (String.intercalate "\n" [
      ".version 8.4",
      ".target sm_90a",
      ".visible .entry hopper_doublebuf_ok() {",
      "BB_PROLOG:",
      "  cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [smem_stage0], [tmapA, {%r1, %r2}], [mbar_stage0];",
      "BB_LOOP:",
      "  mbarrier.try_wait.parity.shared::cta.b64 %p1, [mbar_stage0], %r_phase;",
      "  wgmma.fence.sync.aligned;",
      "  wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%f0, %f1}, desc_s0_a, desc_s0_b, 1, 1, 1;",
      "  wgmma.commit_group.sync.aligned;",
      "  mbarrier.try_wait.parity.shared::cta.b64 %p2, [mbar_stage1], %r_phase;",
      "  wgmma.fence.sync.aligned;",
      "  wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%f64, %f65}, desc_s1_a, desc_s1_b, 1, 1, 1;",
      "  wgmma.commit_group.sync.aligned;",
      "  wgmma.wait_group.sync.aligned 1;",
      "  mul.f32 %f0, %f0, %f99;",
      "  wgmma.wait_group.sync.aligned 0;",
      "  mul.f32 %f64, %f64, %f99;",
      "  @%p3 bra BB_LOOP;",
      "BB_EPILOG:",
      "  st.global.f32 [%rd0], %f64;",
      "  ret;",
      "}",
      ""
    ])
    let resOk ← auditHopper okPtx (tmpDir / "hop_ok") true repoRoot
    assertEq resOk.verdict "PROVED" s!"Hopper doublebuf PTX live Lean: {resOk.leanOutput}"
    assertTrue resOk.leanChecked "Hopper ok leanChecked"
    assertTrue resOk.cfgSafe "Hopper ok cfgSafe"
    let okCert ← IO.FS.readFile (System.FilePath.mk (resOk.certPath.getD ""))
    assertTrue (okCert.contains "checkHopperCfgTrieSafe_sound") "uses checkHopperCfgTrieSafe_sound"

    let bugPtx := tmpDir / "hopper_wait1_bug.ptx"
    IO.FS.writeFile bugPtx (String.intercalate "\n" [
      ".version 8.4",
      ".target sm_90a",
      ".visible .entry hopper_wait1_bug() {",
      "BB_ENTRY:",
      "  wgmma.fence.sync.aligned;",
      "  wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%f0, %f1}, desc_s0_a, desc_s0_b, 1, 1, 1;",
      "  wgmma.commit_group.sync.aligned;",
      "  wgmma.fence.sync.aligned;",
      "  wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%f64, %f65}, desc_s1_a, desc_s1_b, 1, 1, 1;",
      "  wgmma.commit_group.sync.aligned;",
      "  wgmma.wait_group.sync.aligned 1;",
      "  st.global.f32 [%rd0], %f64;",
      "  ret;",
      "}",
      ""
    ])
    let resBug ← auditHopper bugPtx (tmpDir / "hop_bug") true repoRoot
    assertEq resBug.verdict "FAIL" s!"Hopper buggy wait_group 1 refuted: {resBug.leanOutput}"
    assertTrue resBug.leanChecked "Hopper bug refutation live Lean checked"
    assertEq resBug.cfgSafe false "Hopper bug cfgSafe == false"
    assertTrue (resBug.witnessVerifiedCount ≥ 1) "Hopper bug FailWitness verified"
    let bugCert ← IO.FS.readFile (System.FilePath.mk (resBug.certPath.getD ""))
    assertTrue (bugCert.contains "checkHopperFailWitness_not_safe") "proves ¬ HopperCfgSafe via checkHopperFailWitness_not_safe"

private def testTritonSemAndAuditTritonLiveLean (repoRoot : System.FilePath) : IO Unit := do
  IO.FS.withTempDir fun tmpDir => do
    -- 1. Multi-block cyclic `@triton.jit` AST suite (`for` loops + `if/else` diamonds)
    let pySrc := String.intercalate "\n" [
      "import triton",
      "import triton.language as tl",
      "",
      "@triton.jit",
      "def safe_loop_scaled_mm_kernel(a_ptr, b_ptr, c_ptr, M, N, K, USE_TD: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):",
      "    offs_m = tl.arange(0, BLOCK_M).to(tl.int64)",
      "    offs_n = tl.arange(0, BLOCK_N).to(tl.int64)",
      "    offs_k = tl.arange(0, BLOCK_K).to(tl.int64)",
      "    a_desc = tl.make_tensor_descriptor(a_ptr, shape=[M, K], strides=[K, 1], block_shape=[BLOCK_M, BLOCK_K])",
      "    b_desc = tl.make_tensor_descriptor(b_ptr, shape=[K, N], strides=[N, 1], block_shape=[BLOCK_K, BLOCK_N])",
      "    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)",
      "    for k_off in range(0, K, BLOCK_K):",
      "        if USE_TD:",
      "            a = a_desc.load([0, k_off])",
      "            b = b_desc.load([k_off, 0])",
      "        else:",
      "            k_cur = k_off + offs_k",
      "            mask_a = (offs_m[:, None] < M) & (k_cur[None, :] < K)",
      "            mask_b = (k_cur[:, None] < K) & (offs_n[None, :] < N)",
      "            a = tl.load(a_ptr + offs_m[:, None] * K + k_cur[None, :], mask=mask_a, other=0.0)",
      "            b = tl.load(b_ptr + k_cur[:, None] * N + offs_n[None, :], mask=mask_b, other=0.0)",
      "        acc += tl.dot(a, b)",
      "    mask_c = (offs_m[:, None] < M) & (offs_n[None, :] < N)",
      "    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc, mask=mask_c)",
      "",
      "@triton.jit",
      "def buggy_loop_scaled_mm_kernel(a_ptr, b_ptr, c_ptr, M, N, K, USE_TD: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):",
      "    offs_m = tl.arange(0, BLOCK_M).to(tl.int64)",
      "    offs_n = tl.arange(0, BLOCK_N).to(tl.int64)",
      "    offs_k = tl.arange(0, BLOCK_K).to(tl.int64)",
      "    a_desc = tl.make_tensor_descriptor(a_ptr, shape=[M, K], strides=[K, 1], block_shape=[BLOCK_M, BLOCK_K])",
      "    b_desc = tl.make_tensor_descriptor(b_ptr, shape=[K, N], strides=[N, 1], block_shape=[BLOCK_K, BLOCK_N])",
      "    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)",
      "    for k_off in range(0, K, BLOCK_K):",
      "        if USE_TD:",
      "            a = a_desc.load([0, k_off])",
      "            b = b_desc.load([k_off, 0])",
      "        else:",
      "            k_cur = k_off + offs_k",
      "            mask_a = (offs_m[:, None] < M) & (k_cur[None, :] < K)",
      "            mask_b = (k_cur[:, None] < K) & (offs_n[None, :] < N)",
      "            a = tl.load(a_ptr + offs_m[:, None] * K + k_cur[None, :], mask=mask_a)",
      "            b = tl.load(b_ptr + k_cur[:, None] * N + offs_n[None, :], mask=mask_b)",
      "        acc += tl.dot(a, b)",
      "    mask_c = (offs_m[:, None] < M) & (offs_n[None, :] < N)",
      "    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc, mask=mask_c)",
      "",
      "@triton.jit",
      "def safe_guarded_lse_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):",
      "    offs = tl.arange(0, BLOCK).to(tl.int64)",
      "    mask = offs < N",
      "    x = tl.load(x_ptr + offs, mask=mask, other=-float('inf'))",
      "    m = tl.max(x, axis=0)",
      "    m_safe = tl.where(m == -float('inf'), 0.0, m)",
      "    lse = m_safe + tl.log(tl.sum(tl.exp(x - m_safe), axis=0))",
      "    tl.store(out_ptr, lse)",
      "",
      "@triton.jit",
      "def buggy_unguarded_lse_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):",
      "    offs = tl.arange(0, BLOCK).to(tl.int64)",
      "    mask = offs < N",
      "    x = tl.load(x_ptr + offs, mask=mask, other=-float('inf'))",
      "    m = tl.max(x, axis=0)",
      "    lse = m + tl.log(tl.sum(tl.exp(x - m), axis=0))",
      "    tl.store(out_ptr, lse)",
      "",
      "@triton.jit",
      "def buggy_amin_backward_kernel(x_ptr, grad_ptr, N, BLOCK: tl.constexpr):",
      "    offs = tl.arange(0, BLOCK).to(tl.int64)",
      "    mask = offs < N",
      "    x_min = tl.min(tl.load(x_ptr + offs, mask=mask, other=float('inf')), axis=0)",
      "    val = tl.load(x_ptr + offs, mask=mask)",
      "    ties = tl.sum((val == x_min).to(tl.int32), axis=0)",
      "    tl.store(grad_ptr + offs, (val == x_min).to(tl.float32) / ties, mask=mask)",
      ""
    ]
    let pyFile := tmpDir / "triton_audit_suite.py"
    IO.FS.writeFile pyFile pySrc
    let results ← auditTritonFile pyFile (tmpDir / "triton_certs") true repoRoot
    assertEq results.size 5 "5 @triton.jit kernels extracted via AST parser"

    let rSafe := results[0]!
    assertEq rSafe.verdict "PROVED" s!"safe_loop_scaled_mm_kernel PROVED: {rSafe.leanOutput}"
    assertTrue rSafe.leanChecked "safe_loop_scaled_mm_kernel leanChecked"
    assertTrue (rSafe.blockCount ≥ 6) "cyclic CFG has >= 6 basic blocks"
    let safeCert ← IO.FS.readFile (System.FilePath.mk (rSafe.certPath.getD ""))
    assertTrue (safeCert.contains "checkTileCfgGridZipSafe_mem_sound") "uses checkTileCfgGridZipSafe_mem_sound"

    let rDot := results[1]!
    assertEq rDot.verdict "FAIL" s!"buggy_loop_scaled_mm_kernel FAIL: {rDot.leanOutput}"
    assertTrue rDot.leanChecked "buggy_loop_scaled_mm_kernel refutation live Lean checked"
    assertTrue (rDot.findings.any (·.code == "TRITON_DOT_UNZEROED_TAIL")) "flags TRITON_DOT_UNZEROED_TAIL"
    assertTrue (rDot.findings[0]!.witness.blocks.length ≥ 4) "multi-block cyclic witness path"
    let dotCert ← IO.FS.readFile (System.FilePath.mk (rDot.certPath.getD ""))
    assertTrue (dotCert.contains "checkTileCfgFailWitness_not_safe") "uses checkTileCfgFailWitness_not_safe"

    let rLseOk := results[2]!
    assertEq rLseOk.verdict "PROVED" s!"safe_guarded_lse_kernel PROVED: {rLseOk.leanOutput}"
    assertTrue rLseOk.leanChecked "safe_guarded_lse_kernel leanChecked"

    let rLseBug := results[3]!
    assertEq rLseBug.verdict "FAIL" s!"buggy_unguarded_lse_kernel FAIL: {rLseBug.leanOutput}"
    assertTrue rLseBug.leanChecked "buggy_unguarded_lse_kernel leanChecked"
    assertTrue (rLseBug.findings.any (·.code == "TRITON_STORE_NAN_POISONING")) "flags TRITON_STORE_NAN_POISONING"

    let rAmin := results[4]!
    assertEq rAmin.verdict "FAIL" s!"buggy_amin_backward_kernel FAIL: {rAmin.leanOutput}"
    assertTrue rAmin.leanChecked "buggy_amin_backward_kernel leanChecked"
    assertTrue (rAmin.findings.any (·.code == "TRITON_SUM_UNMASKED_OR_UNINIT_TAIL")) "flags TRITON_SUM_UNMASKED_OR_UNINIT_TAIL"

    -- 2. Mandatory α-Renaming Invariance Gate: rename EVERY param & local var to `v0, v1, ...`!
    let parsedFns := parseTritonFunctionsFromPy pySrc
    assertEq parsedFns.size 5 "5 AST functions parsed"
    let obfChunks := parsedFns.toList.map (fun fn => renderPyFuncDef (alphaRenamePyFunc fn))
    let obfSrc := "import triton\nimport triton.language as tl\n\n" ++ String.intercalate "\n" obfChunks
    assertTrue (!(obfSrc.contains "offs_m") && !(obfSrc.contains "mask_a") && !(obfSrc.contains "BLOCK_K") && !(obfSrc.contains "m_safe"))
      "alpha-renamed source strips all original parameter and variable names"
    let obfFile := tmpDir / "triton_obf_suite.py"
    IO.FS.writeFile obfFile obfSrc
    let obfResults ← auditTritonFile obfFile (tmpDir / "triton_obf_certs") true repoRoot
    assertEq obfResults.size 5 "5 obfuscated @triton.jit kernels audited"
    for idx in [0 : 5] do
      let orig := results[idx]!
      let obf := obfResults[idx]!
      assertEq obf.blockCount orig.blockCount s!"alpha-invariance blockCount[{idx}]"
      assertEq obf.opCount orig.opCount s!"alpha-invariance opCount[{idx}]"
      assertEq (reprStr obf.tileCfg) (reprStr orig.tileCfg) s!"alpha-invariance exact TileCfg[{idx}]"
      assertEq obf.verdict orig.verdict s!"alpha-invariance verdict[{idx}]"
      assertTrue obf.leanChecked s!"alpha-invariance leanChecked[{idx}]"
      assertEq (obf.findings.map (·.code)) (orig.findings.map (·.code)) s!"alpha-invariance findings[{idx}]"

    -- 3. Official Triton MLIR `TTIR` (`tt.func` + `scf.for`) frontend live Lean verification
    let ttirFile := tmpDir / "gemm_suite.ttir"
    IO.FS.writeFile ttirFile (String.intercalate "\n" [
      "module {",
      "  tt.func @safe_ttir_gemm(%aptr: !tt.ptr<f16>, %bptr: !tt.ptr<f16>, %cptr: !tt.ptr<f32>, %K: i64) {",
      "    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf32>",
      "    %c0 = arith.constant 0 : i64",
      "    %c64 = arith.constant 64 : i64",
      "    %rk = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>",
      "    %rk64 = arith.extsi %rk : tensor<64xi32> to tensor<64xi64>",
      "    %acc_out = scf.for %iv = %c0 to %K step %c64 iter_args(%acc = %zero) -> (tensor<64x64xf32>) {",
      "      %koffs = arith.addi %iv, %rk64 : tensor<64xi64>",
      "      %kmask = arith.cmpi slt, %koffs, %K : tensor<64xi64>",
      "      %pa = tt.addptr %aptr, %koffs : tensor<64x!tt.ptr<f16>>",
      "      %pb = tt.addptr %bptr, %koffs : tensor<64x!tt.ptr<f16>>",
      "      %a = tt.load %pa, %kmask, %zero : tensor<64xf16>",
      "      %b = tt.load %pb, %kmask, %zero : tensor<64xf16>",
      "      %next = tt.dot %a, %b, %acc : tensor<64xf16> * tensor<64xf16> -> tensor<64x64xf32>",
      "      scf.yield %next : tensor<64x64xf32>",
      "    }",
      "    tt.store %cptr, %acc_out : tensor<64x64xf32>",
      "    tt.return",
      "  }",
      "  tt.func @buggy_ttir_gemm(%aptr: !tt.ptr<f16>, %bptr: !tt.ptr<f16>, %cptr: !tt.ptr<f32>, %K: i64) {",
      "    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf32>",
      "    %c0 = arith.constant 0 : i64",
      "    %c64 = arith.constant 64 : i64",
      "    %rk = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>",
      "    %rk64 = arith.extsi %rk : tensor<64xi32> to tensor<64xi64>",
      "    %acc_out = scf.for %iv = %c0 to %K step %c64 iter_args(%acc = %zero) -> (tensor<64x64xf32>) {",
      "      %koffs = arith.addi %iv, %rk64 : tensor<64xi64>",
      "      %kmask = arith.cmpi slt, %koffs, %K : tensor<64xi64>",
      "      %pa = tt.addptr %aptr, %koffs : tensor<64x!tt.ptr<f16>>",
      "      %pb = tt.addptr %bptr, %koffs : tensor<64x!tt.ptr<f16>>",
      "      %a = tt.load %pa, %kmask : tensor<64xf16>",
      "      %b = tt.load %pb, %kmask : tensor<64xf16>",
      "      %next = tt.dot %a, %b, %acc : tensor<64xf16> * tensor<64xf16> -> tensor<64x64xf32>",
      "      scf.yield %next : tensor<64x64xf32>",
      "    }",
      "    tt.store %cptr, %acc_out : tensor<64x64xf32>",
      "    tt.return",
      "  }",
      "}",
      ""
    ])
    let ttirRes ← auditTritonFile ttirFile (tmpDir / "ttir_certs") true repoRoot
    assertEq ttirRes.size 2 "2 tt.func kernels parsed from MLIR TTIR"
    assertEq ttirRes[0]!.verdict "PROVED" s!"safe_ttir_gemm PROVED: {ttirRes[0]!.leanOutput}"
    assertTrue ttirRes[0]!.leanChecked "safe_ttir_gemm leanChecked"
    assertEq ttirRes[1]!.verdict "FAIL" s!"buggy_ttir_gemm FAIL: {ttirRes[1]!.leanOutput}"
    assertTrue ttirRes[1]!.leanChecked "buggy_ttir_gemm leanChecked"
    assertTrue (ttirRes[1]!.findings.any (·.code == "TRITON_DOT_UNZEROED_TAIL")) "TTIR flags TRITON_DOT_UNZEROED_TAIL"

private def testUniversalAsyncHwSpecAndAuditLiveLean (repoRoot : System.FilePath) : IO Unit := do
  let sm90Path := repoRoot / "specs" / "hardware" / "nvidia_sm90a.json"
  let sm100Path := repoRoot / "specs" / "hardware" / "nvidia_sm100a.json"
  let gfx942Path := repoRoot / "specs" / "hardware" / "amd_gfx942.json"
  let sm90 ← loadHwSpecJson sm90Path
  let sm100 ← loadHwSpecJson sm100Path
  let gfx942 ← loadHwSpecJson gfx942Path
  assertEq sm90.sameQueueWriteInOrderMask 0 "SM90 sameQueueWriteInOrderMask == 0"
  assertEq sm100.archName "nvidia_sm100a" "SM100 archName"
  assertEq gfx942.sameQueueWriteInOrderMask 1 "GFX942 sameQueueWriteInOrderMask == 1"

  IO.FS.withTempDir fun tmpDir => do
    -- 0. Strict machine-ISA boundary: reject raw `.cu` C++ files!
    let dummyCu := tmpDir / "rejected.cu"
    IO.FS.writeFile dummyCu "__global__ void k() {}\n"
    let mut rejectedCu := false
    try
      let _ ← auditUniversalFile dummyCu sm90Path (tmpDir / "u_rej") false repoRoot
    catch _ =>
      rejectedCu := true
    assertTrue rejectedCu "auditUniversalFile strictly rejects raw .cu C++ files"

    -- 1. Same-queue WAW in real AMDGPU `.s` ISA: PROVED on GFX942, FAIL (refuted) on SM90!
    let wawAsm := tmpDir / "same_queue_waw.s"
    IO.FS.writeFile wawAsm "  buffer_load_dword v4, v0, s[0:3], 0\n  buffer_load_dword v4, v1, s[0:3], 0\n  s_waitcnt vmcnt(0)\n"
    let rGfx ← auditUniversalFile wawAsm gfx942Path (tmpDir / "u_gfx") true repoRoot
    assertEq rGfx.verdict "PROVED" s!"same-queue WAW PROVED on gfx942: {rGfx.leanOutput}"
    assertTrue rGfx.leanChecked "gfx942 WAW leanChecked"
    let rNv ← auditUniversalFile wawAsm sm90Path (tmpDir / "u_nv") true repoRoot
    assertEq rNv.verdict "FAIL" s!"same-queue WAW refuted on sm90a: {rNv.leanOutput}"
    assertTrue rNv.leanChecked "sm90a WAW refutation leanChecked"

    -- 2. Cross-warp shared-memory WAR race in PTX (`block_reduce_sum` missing trailing `bar.sync`)
    let smemRacePtx := tmpDir / "allreduce_norm_race.ptx"
    IO.FS.writeFile smemRacePtx (String.intercalate "\n" [
      ".version 8.5",
      ".target sm_90a",
      ".visible .entry norm_race() {",
      "  st.shared.f32 [%r1], %f1;",
      "  bar.sync 0;",
      "  ld.shared.f32 %f2, [%r2];",
      "  st.shared.f32 [%r1], %f3;",
      "  bar.sync 0;",
      "  ret;",
      "}"
    ])
    let rSmem ← auditUniversalFile smemRacePtx sm90Path (tmpDir / "u_smem") true repoRoot
    assertEq rSmem.verdict "FAIL" s!"PTX shared WAR race refuted: {rSmem.leanOutput}"
    assertTrue rSmem.leanChecked "PTX shared WAR race leanChecked"
    assertTrue (rSmem.findings.any (·.code == "UNIVERSAL_SHARED_EPOCH_RACE")) "flags UNIVERSAL_SHARED_EPOCH_RACE"

    -- 3. Predicated TMA `@%p0 cp.async.bulk` after unconditional `mbarrier.arrive.expect_tx` in PTX
    let tmaPredPtx := tmpDir / "predicated_tma_hang.ptx"
    IO.FS.writeFile tmaPredPtx (String.intercalate "\n" [
      ".version 8.5",
      ".target sm_90a",
      ".visible .entry tma_pred_bug() {",
      "  mbarrier.arrive.expect_tx.shared.b64 [%r1], 8192;",
      "  @%p0 cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r2], [%rd1], 8192, [%r1];",
      "  mbarrier.try_wait.parity.shared.b64 %p1, [%r1], 1;",
      "  ret;",
      "}"
    ])
    let rTma ← auditUniversalFile tmaPredPtx sm90Path (tmpDir / "u_tma") true repoRoot
    assertEq rTma.verdict "FAIL" s!"PTX predicated TMA expect_tx deficit refuted: {rTma.leanOutput}"
    assertTrue rTma.leanChecked "PTX predicated TMA refutation leanChecked"
    assertTrue (rTma.findings.any (·.code == "UNIVERSAL_MBARRIER_EXPECT_TX_OR_PARITY_BUG")) "flags UNIVERSAL_MBARRIER_EXPECT_TX_OR_PARITY_BUG"

    -- 4. Split-K cross-CTA relaxed lock store vs GPU-scope `.release.gpu` in PTX
    let marlinBugPtx := tmpDir / "marlin_splitk_bug.ptx"
    IO.FS.writeFile marlinBugPtx (String.intercalate "\n" [
      ".version 8.5",
      ".target sm_90a",
      ".visible .entry marlin_splitk_bug() {",
      "  st.global.v4.u32 [%rd1], {0, 0, 0, 0};",
      "  bar.sync 0;",
      "  st.global.b32 [locks], %r3;",
      "  ret;",
      "}"
    ])
    let rMarlin ← auditUniversalFile marlinBugPtx sm90Path (tmpDir / "u_marlin_bug") true repoRoot
    assertEq rMarlin.verdict "FAIL" s!"Marlin PTX missing release fence refuted: {rMarlin.leanOutput}"
    assertTrue rMarlin.leanChecked "Marlin PTX refutation leanChecked"
    assertTrue (rMarlin.findings.any (·.code == "UNIVERSAL_CROSS_CTA_MISSING_RELEASE_FENCE")) "flags UNIVERSAL_CROSS_CTA_MISSING_RELEASE_FENCE"

    let marlinFixedPtx := tmpDir / "marlin_splitk_ok.ptx"
    IO.FS.writeFile marlinFixedPtx (String.intercalate "\n" [
      ".version 8.5",
      ".target sm_90a",
      ".visible .entry marlin_splitk_ok() {",
      "  st.global.v4.u32 [%rd1], {0, 0, 0, 0};",
      "  bar.sync 0;",
      "  st.global.release.gpu.b32 [locks], %r3;",
      "  ret;",
      "}"
    ])
    let rMarlinOk ← auditUniversalFile marlinFixedPtx sm90Path (tmpDir / "u_marlin_ok") true repoRoot
    assertEq rMarlinOk.verdict "PROVED" s!"Marlin PTX with release.gpu PROVED: {rMarlinOk.leanOutput}"
    assertTrue rMarlinOk.leanChecked "Marlin PTX PROVED leanChecked"

    -- 5. Consecutive shared stores in one write epoch + bar.sync PROVED, RAW without bar.sync FAIL
    let okMultiPtx := tmpDir / "smem_multi_write_ok.ptx"
    IO.FS.writeFile okMultiPtx (String.intercalate "\n" [
      ".version 8.5",
      ".target sm_90a",
      ".visible .entry smem_multi_write_ok() {",
      "  st.shared.f32 [%r1], %f1;",
      "  st.shared.f32 [%r2], %f2;",
      "  bar.sync 0;",
      "  ld.shared.f32 %f3, [%r1];",
      "  ret;",
      "}"
    ])
    let rMultiOk ← auditUniversalFile okMultiPtx sm90Path (tmpDir / "u_multi_ok") true repoRoot
    assertEq rMultiOk.verdict "PROVED" s!"multi-write shared epoch + bar.sync PROVED: {rMultiOk.leanOutput}"
    assertTrue rMultiOk.leanChecked "multi-write shared epoch PROVED leanChecked"

    let rawBugPtx := tmpDir / "smem_raw_bug.ptx"
    IO.FS.writeFile rawBugPtx (String.intercalate "\n" [
      ".version 8.5",
      ".target sm_90a",
      ".visible .entry smem_raw_bug() {",
      "  st.shared.f32 [%r1], %f1;",
      "  ld.shared.f32 %f2, [%r1];",
      "  ret;",
      "}"
    ])
    let rRawBug ← auditUniversalFile rawBugPtx sm90Path (tmpDir / "u_raw_bug") true repoRoot
    assertEq rRawBug.verdict "FAIL" s!"missing bar.sync RAW race refuted: {rRawBug.leanOutput}"
    assertTrue rRawBug.leanChecked "missing bar.sync RAW race leanChecked"
    assertTrue (rRawBug.findings.any (·.code == "UNIVERSAL_SHARED_EPOCH_RACE")) "RAW race flags UNIVERSAL_SHARED_EPOCH_RACE"

private def testHighLevelSemAndAuditDslHlLiveLean (repoRoot : System.FilePath) : IO Unit := do
  IO.FS.withTempDir fun tmpDir => do
    -- 1. Live Lean 4 Python `@triton.jit` suite covering all 6 high-level bug/proof pairs
    let pySrc := String.intercalate "\n" [
      "import triton",
      "import triton.language as tl",
      "",
      "@triton.jit",
      "def buggy_noncausal_lce_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):",
      "    pid = tl.program_id(0)",
      "    offs = pid * BLOCK + tl.arange(0, BLOCK)",
      "    mask = tl.arange(0, BLOCK) < N",
      "    x = tl.load(x_ptr + offs, mask=mask, other=-float('inf'))",
      "    row_max = tl.max(x, axis=0)",
      "    y = row_max + tl.log(tl.cumsum(tl.exp(x - row_max), axis=0))",
      "    tl.store(out_ptr + offs, y, mask=mask)",
      "",
      "@triton.jit",
      "def safe_causal_lce_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):",
      "    pid = tl.program_id(0)",
      "    offs = pid * BLOCK + tl.arange(0, BLOCK)",
      "    mask = tl.arange(0, BLOCK) < N",
      "    x = tl.load(x_ptr + offs, mask=mask, other=-float('inf'))",
      "    y = tl.associative_scan(x, axis=0)",
      "    tl.store(out_ptr + offs, y, mask=mask)",
      "",
      "@triton.jit",
      "def buggy_cumprod_bwd_kernel(go_ptr, dx_ptr, N, BLOCK: tl.constexpr):",
      "    pid = tl.program_id(0)",
      "    offs = pid * BLOCK + tl.arange(0, BLOCK)",
      "    mask = tl.arange(0, BLOCK) < N",
      "    go = tl.load(go_ptr + offs, mask=mask, other=0.0)",
      "    total = tl.sum(go, axis=0)",
      "    rev_cs = total - tl.cumsum(go, axis=0) + go",
      "    tl.store(dx_ptr + offs, rev_cs, mask=mask)",
      "",
      "@triton.jit",
      "def safe_cumprod_bwd_kernel(go_ptr, dx_ptr, N, BLOCK: tl.constexpr):",
      "    pid = tl.program_id(0)",
      "    offs = pid * BLOCK + tl.arange(0, BLOCK)",
      "    mask = tl.arange(0, BLOCK) < N",
      "    go = tl.load(go_ptr + offs, mask=mask, other=0.0)",
      "    rev_cs = tl.cumsum(go, axis=0, reverse=True)",
      "    tl.store(dx_ptr + offs, rev_cs, mask=mask)",
      "",
      "@triton.jit",
      "def buggy_naive_var_kernel(x_ptr, out_ptr, N, eps, BLOCK: tl.constexpr):",
      "    pid = tl.program_id(0)",
      "    cols = tl.arange(0, BLOCK)",
      "    mask = cols < N",
      "    x = tl.load(x_ptr + pid * N + cols, mask=mask, other=0.0).to(tl.float32)",
      "    mean = tl.sum(x, axis=0) / N",
      "    var = tl.sum(x * x, axis=0) / N - mean * mean",
      "    invstd = tl.rsqrt(var + eps)",
      "    tl.store(out_ptr + pid, invstd)",
      "",
      "@triton.jit",
      "def safe_clamped_var_kernel(x_ptr, out_ptr, N, eps, BLOCK: tl.constexpr):",
      "    pid = tl.program_id(0)",
      "    cols = tl.arange(0, BLOCK)",
      "    mask = cols < N",
      "    x = tl.load(x_ptr + pid * N + cols, mask=mask, other=0.0).to(tl.float32)",
      "    mean = tl.sum(x, axis=0) / N",
      "    var = tl.maximum(tl.sum(x * x, axis=0) / N - mean * mean, 0.0)",
      "    invstd = tl.rsqrt(var + eps)",
      "    tl.store(out_ptr + pid, invstd)",
      "",
      "@triton.jit",
      "def buggy_fp16_reduce_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):",
      "    pid = tl.program_id(0)",
      "    cols = tl.arange(0, BLOCK)",
      "    mask = cols < N",
      "    x = tl.load(x_ptr + pid * N + cols, mask=mask, other=0.0).to(tl.float16)",
      "    acc = tl.sum(x, axis=0).to(tl.float32)",
      "    tl.store(out_ptr + pid, acc)",
      "",
      "@triton.jit",
      "def safe_fp32_reduce_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):",
      "    pid = tl.program_id(0)",
      "    cols = tl.arange(0, BLOCK)",
      "    mask = cols < N",
      "    x = tl.load(x_ptr + pid * N + cols, mask=mask, other=0.0).to(tl.float16)",
      "    acc = tl.sum(x.to(tl.float32), axis=0)",
      "    tl.store(out_ptr + pid, acc)",
      "",
      "@triton.jit",
      "def buggy_amin_tie_kernel(x_ptr, dx_ptr, N, BLOCK: tl.constexpr):",
      "    pid = tl.program_id(0)",
      "    cols = tl.arange(0, BLOCK)",
      "    mask = cols < N",
      "    x_min = tl.min(tl.load(x_ptr + pid * N + cols, mask=mask, other=float('inf')), axis=0)",
      "    val = tl.load(x_ptr + pid * N + cols, mask=mask)",
      "    ties = tl.sum((val == x_min).to(tl.int32), axis=0)",
      "    tl.store(dx_ptr + pid * N + cols, (val == x_min).to(tl.float32) / ties, mask=mask)",
      "",
      "@triton.jit",
      "def safe_amin_tie_kernel(x_ptr, dx_ptr, N, BLOCK: tl.constexpr):",
      "    pid = tl.program_id(0)",
      "    cols = tl.arange(0, BLOCK)",
      "    mask = cols < N",
      "    x_min = tl.min(tl.load(x_ptr + pid * N + cols, mask=mask, other=float('inf')), axis=0)",
      "    val = tl.load(x_ptr + pid * N + cols, mask=mask)",
      "    ties = tl.sum(((val == x_min) & mask).to(tl.int32), axis=0)",
      "    tl.store(dx_ptr + pid * N + cols, ((val == x_min) & mask).to(tl.float32) / ties, mask=mask)",
      "",
      "@triton.jit",
      "def buggy_grid_aliasing_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):",
      "    pid_m = tl.program_id(0)",
      "    pid_k = tl.program_id(1)",
      "    cols = tl.arange(0, BLOCK)",
      "    mask = cols < N",
      "    x = tl.load(x_ptr + (pid_m * N + pid_k * BLOCK + cols), mask=mask, other=0.0)",
      "    tl.store(out_ptr + pid_m * BLOCK + cols, x, mask=mask)",
      "",
      "@triton.jit",
      "def safe_pinned_grid_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):",
      "    pid_m = tl.program_id(0)",
      "    pid_k = tl.program_id(1)",
      "    cols = tl.arange(0, BLOCK)",
      "    mask = cols < N",
      "    x = tl.load(x_ptr + (pid_m * N + pid_k * BLOCK + cols), mask=mask, other=0.0)",
      "    if pid_k == 0:",
      "        tl.store(out_ptr + pid_m * BLOCK + cols, x, mask=mask)",
      ""
    ]
    let pyFile := tmpDir / "hl_dsl_suite.py"
    IO.FS.writeFile pyFile pySrc
    let results ← auditHighLevelFile pyFile (tmpDir / "hl_certs") true repoRoot
    assertEq results.size 12 "12 @triton.jit kernels extracted for high-level DSL suite"

    let expected : Array (String × Option String) := #[
      ("FAIL", some "HL_NONCAUSAL_SCAN_UNDERFLOW"),
      ("PROVED", none),
      ("FAIL", some "HL_SCAN_SUBTRACTION_CANCELLATION"),
      ("PROVED", none),
      ("FAIL", some "HL_NAIVE_VARIANCE_CANCELLATION"),
      ("PROVED", none),
      ("FAIL", some "HL_LOW_PRECISION_REDUCE_OVERFLOW"),
      ("PROVED", none),
      ("FAIL", some "HL_NONHOMOMORPHIC_PAD_REDUCE"),
      ("PROVED", none),
      ("FAIL", some "HL_CROSS_CTA_STORE_ALIASING"),
      ("PROVED", none)
    ]
    for idx in [0 : 12] do
      let r := results[idx]!
      let (expVerdict, expCode?) := expected[idx]!
      assertEq r.verdict expVerdict s!"hl verdict[{idx}] ({r.kernelName}): {r.leanOutput}"
      assertTrue r.leanChecked s!"hl leanChecked[{idx}] ({r.kernelName})"
      if let some ec := expCode? then
        assertTrue (r.findings.any (·.code == ec)) s!"hl finding code[{idx}] == {ec}"

    -- 2. Mandatory α-Renaming Invariance Gate (`v0, v1, v2, ...`)
    let parsedFns := parseTritonFunctionsFromPy pySrc
    assertEq parsedFns.size 12 "12 AST functions parsed for hl α-renaming"
    let obfChunks := parsedFns.toList.map (fun fn => renderPyFuncDef (alphaRenamePyFunc fn))
    let obfSrc := "import triton\nimport triton.language as tl\n\n" ++ String.intercalate "\n" obfChunks
    assertTrue (!(obfSrc.contains "row_max") && !(obfSrc.contains "rev_cs") &&
        !(obfSrc.contains "invstd") && !(obfSrc.contains "pid_k"))
      "alpha-renamed HL source strips all original parameter and variable names"
    let obfFile := tmpDir / "hl_dsl_obf_suite.py"
    IO.FS.writeFile obfFile obfSrc
    let obfResults ← auditHighLevelFile obfFile (tmpDir / "hl_obf_certs") true repoRoot
    assertEq obfResults.size 12 "12 obfuscated HL kernels audited"
    for idx in [0 : 12] do
      let orig := results[idx]!
      let obf := obfResults[idx]!
      assertEq obf.blockCount orig.blockCount s!"hl alpha-invariance blockCount[{idx}]"
      assertEq obf.opCount orig.opCount s!"hl alpha-invariance opCount[{idx}]"
      assertEq (reprStr obf.spec) (reprStr orig.spec) s!"hl alpha-invariance exact HlKernelSpec[{idx}]"
      assertEq obf.verdict orig.verdict s!"hl alpha-invariance verdict[{idx}]"
      assertTrue obf.leanChecked s!"hl alpha-invariance leanChecked[{idx}]"
      assertEq (obf.findings.map (·.code)) (orig.findings.map (·.code)) s!"hl alpha-invariance findings[{idx}]"

    -- 3. Official Triton MLIR `TTIR` (`tt.func`) narrow-precision vs fp32 `tt.reduce` live Lean check
    let ttirFile := tmpDir / "hl_reduce_suite.ttir"
    IO.FS.writeFile ttirFile (String.intercalate "\n" [
      "module {",
      "  tt.func @buggy_ttir_fp16_reduce(%xptr: !tt.ptr<f16>, %out: !tt.ptr<f32>) {",
      "    %pid = tt.get_program_id x : i32",
      "    %rk = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>",
      "    %px = tt.addptr %xptr, %rk : tensor<128x!tt.ptr<f16>>",
      "    %x = tt.load %px : tensor<128xf16>",
      "    %s = \"tt.reduce\"(%x) <{axis = 0 : i32}> ({",
      "    ^bb0(%arg0: f16, %arg1: f16):",
      "      %sum = arith.addf %arg0, %arg1 : f16",
      "      tt.reduce.return %sum : f16",
      "    }) : (tensor<128xf16>) -> f16",
      "    %po = tt.addptr %out, %pid : !tt.ptr<f32>",
      "    tt.store %po, %s : !tt.ptr<f32>, f32",
      "    tt.return",
      "  }",
      "  tt.func @safe_ttir_fp32_reduce(%xptr: !tt.ptr<f16>, %out: !tt.ptr<f32>) {",
      "    %pid = tt.get_program_id x : i32",
      "    %rk = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>",
      "    %px = tt.addptr %xptr, %rk : tensor<128x!tt.ptr<f16>>",
      "    %x = tt.load %px : tensor<128xf16>",
      "    %xf = arith.extf %x : tensor<128xf16> to tensor<128xf32>",
      "    %s = \"tt.reduce\"(%xf) <{axis = 0 : i32}> ({",
      "    ^bb0(%arg0: f32, %arg1: f32):",
      "      %sum = arith.addf %arg0, %arg1 : f32",
      "      tt.reduce.return %sum : f32",
      "    }) : (tensor<128xf32>) -> f32",
      "    %po = tt.addptr %out, %pid : !tt.ptr<f32>",
      "    tt.store %po, %s : !tt.ptr<f32>, f32",
      "    tt.return",
      "  }",
      "}",
      ""
    ])
    let ttirRes ← auditHighLevelFile ttirFile (tmpDir / "hl_ttir_certs") true repoRoot
    assertEq ttirRes.size 2 "2 tt.func kernels parsed for HL TTIR check"
    assertEq ttirRes[0]!.verdict "FAIL" s!"buggy_ttir_fp16_reduce FAIL: {ttirRes[0]!.leanOutput}"
    assertTrue ttirRes[0]!.leanChecked "buggy_ttir_fp16_reduce leanChecked"
    assertTrue (ttirRes[0]!.findings.any (·.code == "HL_LOW_PRECISION_REDUCE_OVERFLOW"))
      "TTIR flags HL_LOW_PRECISION_REDUCE_OVERFLOW"
    assertEq ttirRes[1]!.verdict "PROVED" s!"safe_ttir_fp32_reduce PROVED: {ttirRes[1]!.leanOutput}"
    assertTrue ttirRes[1]!.leanChecked "safe_ttir_fp32_reduce leanChecked"

private def testAutoverifySoundnessAndDiagnostics (_repoRoot : System.FilePath) : IO Unit := do
  -- 1. Automatic `insertAutoSync` repairs unsynchronized RAW schedules while preserving I/O & FLOPs
  let v4 := GRegSpan.v 4 1
  let v5 := GRegSpan.v 5 1
  let rawSchedule : GStmt :=
    .seq (.sLoad 4 2 0 0)
      (.seq (.globalLoad v4 2 4 0 .b32 2 64)
        (.seq (.valu v5 .add [GRegSpan.v 4 1, GRegSpan.v 4 1] 1)
              (.globalStore v5 2 4 0 .b32 2 64)))
  assertTrue (checkSyncAuto "gfx942" emptyAbs rawSchedule).isNone
    "unsynchronized schedule fails checkSyncAuto"
  let synced := insertAutoSync "gfx942" rawSchedule
  assertTrue (checkSyncAuto "gfx942" emptyAbs synced).isSome
    "insertAutoSync output passes checkSyncAuto"
  let cRaw := stmtCost (fun _ => 1) rawSchedule
  let cSync := stmtCost (fun _ => 1) synced
  assertEq cSync.hbmReadElems cRaw.hbmReadElems "insertAutoSync preserves hbmReadElems"
  assertEq cSync.hbmWriteElems cRaw.hbmWriteElems "insertAutoSync preserves hbmWriteElems"
  assertEq cSync.flops cRaw.flops "insertAutoSync preserves flops"

  -- 2. Auto-discharging bool checkers agree with VerifiedKernel lowering
  let gkFused := lowerHKernel fusedResidualRmsNormHK
  assertTrue (checkLayoutSafeBool gkFused.body) "fusedResidualRmsNormHK layout safe"
  assertTrue (checkAbiValidBool gkFused) "fusedResidualRmsNormHK ABI valid"
  assertTrue (checkRealizableBool gkFused fusedResidualRmsNormHK.minWaves) "fusedResidualRmsNormHK realizable"
  assertEq (diagnoseKernel gkFused fusedResidualRmsNormHK.minWaves) [] "fusedResidualRmsNormHK zero diags"

  -- 3. Negative hardware diagnostics: LDS overflow and unswizzled bank conflict
  let ovDiags := diagnoseKernel (lowerHKernel oversizedLdsGemmHK) oversizedLdsGemmHK.minWaves
  assertTrue (ovDiags.any (·.code == "LDS_OVERFLOW")) "oversizedLdsGemmHK flagged LDS_OVERFLOW"
  let lcDiags := diagnoseKernel (lowerHKernel linearConflictGemmHK) linearConflictGemmHK.minWaves
  assertTrue (lcDiags.any (·.code == "LAYOUT_BANK_CONFLICT")) "linearConflictGemmHK flagged LAYOUT_BANK_CONFLICT"

private def testStrongIrComplexityAndZeroTouchCoLiveLean (repoRoot : System.FilePath) : IO Unit := do
  -- 1. High-level cost comparisons & Roofline gains match lowered physical kernels
  let envRms := rmsnormEnv 8 16
  let cUnfused := hKernelCost unfusedResidualRmsNormHK envRms
  let cFused := hKernelCost fusedResidualRmsNormHK envRms
  assertEq (cFused.hbmTotalElems * 7) (cUnfused.hbmTotalElems * 3) "fused RMSNorm 7/3 HBM reduction"
  assertEq cFused.flops cUnfused.flops "fused RMSNorm FLOPs preserved"
  let cFusedLow := stmtCost envRms (lowerHKernel fusedResidualRmsNormHK).body
  assertEq cFusedLow.hbmTotalElems cFused.hbmTotalElems "lowerHKernel preserves HBM total elems"
  assertEq cFusedLow.flops cFused.flops "lowerHKernel preserves FLOPs"

  let envGemm := gemmEnv 4 4 8
  let cGemm := hKernelCost doubleBufSwizzledGemmHK envGemm
  assertEq cGemm.smemExtraReplays 0 "doubleBufSwizzledGemm zero SMEM bank replays"
  let cGemmLow := stmtCost envGemm (lowerHKernel doubleBufSwizzledGemmHK).body
  assertEq cGemmLow.flops cGemm.flops "doubleBufSwizzledGemm lowerHKernel preserves FLOPs"
  assertEq cGemmLow.hbmReadElems cGemm.hbmReadElems "doubleBufSwizzledGemm lowerHKernel preserves HBM reads"

  -- 2. Emit real CDNA3 & RDNA3 `.co` ELF64 binaries directly from zero-touch VerifiedKernels and run live binary audit
  let cdna3IsaPath := repoRoot / "specs" / "amdgpu" / "cdna3_isa_table.json"
  let rdna3IsaPath := repoRoot / "specs" / "amdgpu" / "rdna3_isa_table.json"
  let dec ← loadCdna3XmlDecoder cdna3IsaPath
  let rdna3Dec ← loadCdna3XmlDecoder rdna3IsaPath
  IO.FS.withTempDir fun tmpDir => do
    let specs := [
      ("fused_residual_rmsnorm", fusedResidualRmsNormVerified, cdna3IsaPath, dec),
      ("double_buf_swizzled_gemm", doubleBufSwizzledGemmVerified, cdna3IsaPath, dec),
      ("dual_path_reduce_rdna3", dualPathReduceRdna3Verified, rdna3IsaPath, rdna3Dec),
      ("multi_wave_wmma_gemm64_rdna3", multiWaveWmmaGemm64Rdna3Verified, rdna3IsaPath, rdna3Dec),
      ("multi_wave_wmma_gemm128_rdna3", multiWaveWmmaGemm128Rdna3Verified, rdna3IsaPath, rdna3Dec),
      ("multi_wave_wmma_gemm128_fast_rdna3", multiWaveWmmaGemm128FastRdna3Verified, rdna3IsaPath, rdna3Dec),
      ("flash_attn2_rdna3", flashAttn2Rdna3Verified, rdna3IsaPath, rdna3Dec),
      ("multiwave_fma_reduce_rdna3", multiWaveFmaReduceRdna3Verified, rdna3IsaPath, rdna3Dec),
      ("double_buf_wmma_gemm_rdna3", doubleBufWmmaGemmRdna3Verified, rdna3IsaPath, rdna3Dec),
      ("predicated_tail_reduce_rdna3", predicatedTailReduceRdna3Verified, rdna3IsaPath, rdna3Dec)
    ]
    for (slug, vk, isaPath, isaDec) in specs do
      let _hSafe := vk.emitted_cfgSafe
      let _hReg := vk.emitted_cfgRegSafe
      let _hAbi := vk.abiProof
      let _hZero := vk.emitted_zeroSpill
      let _hLds := vk.emitted_ldsFit
      let _hHz := vk.emitted_execHazardSafe
      let _hEnc := vk.encoded_encode_ok
      let _hNop := vk.encoded_cdna3NopSafe
      let coPath := tmpDir / s!"{slug}_verified.co"
      let rep ← emitAndVerifyCo vk.encoded isaPath coPath
      assertTrue rep.vendorBytesMatch s!"{slug} verified encoder = vendor-table encoder (all operand fields)"
      assertTrue rep.encodeCheckOk s!"{slug} checkProgramEncodeBool on the emitted program"
      assertEq rep.decodeRate 1.0 s!"{slug} CoEmitter decodeRate=1.0"
      assertTrue rep.mnemonicsMatch s!"{slug} CoEmitter mnemonicsMatch"
      assertEq rep.scratchBytes 0 s!"{slug} CoEmitter scratchBytes=0"
      let ks ← decodeAmdgpuCoWithDecoder isaDec coPath
      assertTrue (ks.size ≥ 1) s!"{slug} decoded kernel count >= 1"
      assertEq ks[0]!.decodeRate 1.0 s!"{slug} decoded decodeRate=1.0"
      assertTrue ks[0]!.undecodedPcs.isEmpty s!"{slug} undecoded empty"
      assertEq ks[0]!.scratchBytes 0 s!"{slug} decoded scratch=0"
      let res ← auditAmdgpu coPath (tmpDir / "audit" / slug) isaPath true false repoRoot true
      assertEq res.verdict "PROVED" s!"{slug} live binary audit verdict=PROVED: {res.leanOutput}"
      assertTrue res.leanChecked s!"{slug} live binary audit leanChecked=true"

private def countLdsReads : GStmt → Nat
  | .seq a b => countLdsReads a + countLdsReads b
  | .ldsRead .. => 1
  | _ => 0

private def testHighFlagshipHopperPtxAndCliLiveLean (repoRoot : System.FilePath) : IO Unit := do
  let sm90Path := repoRoot / "specs" / "hardware" / "nvidia_sm90a.json"
  IO.FS.withTempDir fun tmpDir => do
    let highTargets : List (String × HKernel) := [
      ("double_buf_wmma_gemm_rdna3", doubleBufWmmaGemmRdna3HK),
      ("predicated_tail_reduce_rdna3", predicatedTailReduceRdna3HK),
      ("multi_wave_wmma_gemm64_rdna3", multiWaveWmmaGemm64Rdna3HK),
      ("multi_wave_wmma_gemm128_rdna3", multiWaveWmmaGemm128Rdna3HK),
      ("multi_wave_wmma_gemm128_fast_rdna3", multiWaveWmmaGemm128FastRdna3HK),
      ("flash_attn2_rdna3", flashAttn2Rdna3HK)
    ]
    for (slug, hk) in highTargets do
      let ptxPath := tmpDir / s!"{slug}_hopper.ptx"
      let ptxSrc := OpLean.High.lowerHKernelToHopperPtx hk
      assertTrue (ptxSrc.contains ".entry") s!"{slug} emitted Hopper PTX contains .entry"
      IO.FS.writeFile ptxPath ptxSrc
      let resHop ← auditHopper ptxPath (tmpDir / s!"{slug}_hop") true repoRoot
      assertEq resHop.verdict "PROVED" s!"{slug} auditHopper PROVED: {resHop.leanOutput}"
      assertTrue resHop.leanChecked s!"{slug} auditHopper leanChecked=true"
      assertTrue resHop.cfgSafe s!"{slug} auditHopper cfgSafe=true"
      let resUniv ← auditUniversalFile ptxPath sm90Path (tmpDir / s!"{slug}_univ") true repoRoot
      assertEq resUniv.verdict "PROVED" s!"{slug} auditUniversalFile sm_90a PROVED: {resUniv.leanOutput}"
      assertTrue resUniv.leanChecked s!"{slug} auditUniversalFile sm_90a leanChecked=true"

    -- CLI smoke checks: emit-high-co, emit-high-ptx, diagnose-high (--json)
    let cliCo1 := tmpDir / "cli_wmma.co"
    let rcCo1 ← OpLeanTool.cliMain ["emit-high-co", "double_buf_wmma_gemm_rdna3", "--out", cliCo1.toString] (some repoRoot)
    assertEq rcCo1 0 "CLI emit-high-co double_buf_wmma_gemm_rdna3"
    assertTrue (← cliCo1.pathExists) "CLI emit-high-co wrote .co"

    let cliCo2 := tmpDir / "cli_tail.co"
    let rcCo2 ← OpLeanTool.cliMain ["emit-high-co", "predicated_tail_reduce_rdna3", "--out", cliCo2.toString] (some repoRoot)
    assertEq rcCo2 0 "CLI emit-high-co predicated_tail_reduce_rdna3"
    assertTrue (← cliCo2.pathExists) "CLI emit-high-co wrote tail .co"

    let cliPtx1 := tmpDir / "cli_wmma.ptx"
    let rcPtx1 ← OpLeanTool.cliMain ["emit-high-ptx", "double_buf_wmma_gemm_rdna3", "--out", cliPtx1.toString] (some repoRoot)
    assertEq rcPtx1 0 "CLI emit-high-ptx double_buf_wmma_gemm_rdna3"
    let cliPtx1Body ← IO.FS.readFile cliPtx1
    assertTrue (cliPtx1Body.contains ".target sm_90a") "CLI emit-high-ptx sm_90a target"
    assertTrue (cliPtx1Body.contains "smem_stage0[512];") "CLI emit-high-ptx parameterizes 16x16x2B stageBytes=512"
    assertTrue (cliPtx1Body.contains ", 512;") "CLI emit-high-ptx parameterizes expect_tx 512"
    assertTrue (cliPtx1Body.contains ", 512, [gmem_tile]") "CLI emit-high-ptx parameterizes cp.async.bulk 512"

    let cliPtx2 := tmpDir / "cli_tail.ptx"
    let rcPtx2 ← OpLeanTool.cliMain ["emit-high-ptx", "predicated_tail_reduce_rdna3", "--out", cliPtx2.toString] (some repoRoot)
    assertEq rcPtx2 0 "CLI emit-high-ptx predicated_tail_reduce_rdna3"
    assertTrue (← cliPtx2.pathExists) "CLI emit-high-ptx wrote tail .ptx"

    -- Proof-gate rejects unverified/negative kernels by default, allows only with --allow-skeleton
    let cliPtxBad := tmpDir / "cli_bad.ptx"
    let rcPtxBad1 ← OpLeanTool.cliMain ["emit-high-ptx", "oversized_lds_gemm", "--out", cliPtxBad.toString] (some repoRoot)
    assertEq rcPtxBad1 1 "CLI emit-high-ptx rejects oversized_lds_gemm by default"
    assertTrue (!(← cliPtxBad.pathExists)) "CLI emit-high-ptx did not write gated output on rejection"
    let rcPtxBad2 ← OpLeanTool.cliMain ["emit-high-ptx", "linear_conflict_gemm", "--out", cliPtxBad.toString] (some repoRoot)
    assertEq rcPtxBad2 1 "CLI emit-high-ptx rejects linear_conflict_gemm by default"
    let rcPtxSkel ← OpLeanTool.cliMain ["emit-high-ptx", "linear_conflict_gemm", "--allow-skeleton", "--out", cliPtxBad.toString] (some repoRoot)
    assertEq rcPtxSkel 0 "CLI emit-high-ptx --allow-skeleton emits unverified skeleton"
    assertTrue (← cliPtxBad.pathExists) "CLI emit-high-ptx --allow-skeleton wrote .ptx"

    -- Parameterized non-16x16x2B SMEM/matrix layout lowering check (8x32x2B xorSwizzle -> 4 frags/row)
    let smem8x32 : OpLean.High.SmemTileSpec :=
      OpLean.High.SmemTileSpec.mk 0 "lds_8x32" 8 32 2 2 (.xorSwizzle 4 4) 0 1
    assertTrue (smem8x32.usesMatrixFragLayout .b128) "8x32x2B .b128 usesMatrixFragLayout=true"
    assertEq (smem8x32.loadFragCount .b128) 4 "8x32x2B .b128 loadFragCount=4"
    let hStmt8x32 :=
      OpLean.High.HStmt.seq (.stageToSmem 0 (.vec 0 4) 0 .b128)
        (.loadFromSmem (.vec 4 16) 0 0 .b128)
    let cost8x32 := OpLean.High.hStmtCost (fun _ => 1) [smem8x32] hStmt8x32
    assertEq cost8x32.span 5 "8x32x2B xorSwizzle hStmtCost span=5 (1 stage + 4 frag loads)"
    assertEq cost8x32.smemExtraReplays 0 "8x32x2B xorSwizzle smemExtraReplays=0"
    let g8x32 := OpLean.High.lowerHStmtRaw "gfx1100" [smem8x32] hStmt8x32
    assertEq (countLdsReads g8x32) 4 "8x32x2B lowered loadFromSmem emits 4 .ldsRead fragments"
    assertEq (stmtCost (fun _ => 1) g8x32).smemExtraReplays 0 "8x32x2B lowered smemExtraReplays=0"

    let rcDiagOk ← OpLeanTool.cliMain ["diagnose-high", "double_buf_wmma_gemm_rdna3", "--json"] (some repoRoot)
    assertEq rcDiagOk 0 "CLI diagnose-high double_buf_wmma_gemm_rdna3 clean"
    for slug in ["multi_wave_wmma_gemm64_rdna3", "multi_wave_wmma_gemm128_rdna3", "multi_wave_wmma_gemm128_fast_rdna3"] do
      let mwCo := tmpDir / s!"cli_{slug}.co"
      let rcMwCo ← OpLeanTool.cliMain ["emit-high-co", slug, "--out", mwCo.toString] (some repoRoot)
      assertEq rcMwCo 0 s!"CLI emit-high-co {slug}"
      assertTrue (← mwCo.pathExists) s!"CLI emit-high-co wrote {slug}.co"
      let mwPtx := tmpDir / s!"cli_{slug}.ptx"
      let rcMwPtx ← OpLeanTool.cliMain ["emit-high-ptx", slug, "--out", mwPtx.toString] (some repoRoot)
      assertEq rcMwPtx 0 s!"CLI emit-high-ptx {slug}"
      assertTrue (← mwPtx.pathExists) s!"CLI emit-high-ptx wrote {slug}.ptx"
      let rcMwDiag ← OpLeanTool.cliMain ["diagnose-high", slug, "--json"] (some repoRoot)
      assertEq rcMwDiag 0 s!"CLI diagnose-high {slug} clean"
    let rcDiagBad ← OpLeanTool.cliMain ["diagnose-high", "oversized_lds_gemm", "--json"] (some repoRoot)
    assertEq rcDiagBad 1 "CLI diagnose-high oversized_lds_gemm detects error"

    -- Vertical TCB closure check: ELF64 .co disk bytes match assembleAmdgpuCoBytes & VerticalElfCoCert
    assertTrue (OpLean.High.checkProgramEncodeBool doubleBufWmmaGemmRdna3Verified.compiled)
      "checkProgramEncodeBool doubleBufWmmaGemmRdna3"
    assertTrue (OpLean.High.checkProgramEncodeBool predicatedTailReduceRdna3Verified.compiled)
      "checkProgramEncodeBool predicatedTailReduceRdna3"
    assertTrue (OpLean.High.checkProgramEncodeBool multiWaveWmmaGemm64Rdna3Verified.compiled)
      "checkProgramEncodeBool multiWaveWmmaGemm64Rdna3"
    assertTrue (OpLean.High.checkProgramEncodeBool multiWaveWmmaGemm128Rdna3Verified.compiled)
      "checkProgramEncodeBool multiWaveWmmaGemm128Rdna3"
    assertTrue (OpLean.High.checkProgramEncodeBool multiWaveWmmaGemm128FastRdna3Verified.compiled)
      "checkProgramEncodeBool multiWaveWmmaGemm128FastRdna3"
    assertTrue (OpLean.High.checkProgramEncodeBool flashAttn2Rdna3Verified.compiled)
      "checkProgramEncodeBool flashAttn2Rdna3"
    assertTrue (OpLean.High.checkProgramEncodeBool multiWaveWmmaGemm128FastRdna3Verified.compiledOptimized)
      "checkProgramEncodeBool multiWaveWmmaGemm128FastRdna3Optimized"
    assertTrue (OpLean.High.checkProgramEncodeBool flashAttn2Rdna3Verified.compiledOptimized)
      "checkProgramEncodeBool flashAttn2Rdna3Optimized"
    assertTrue (OpLean.High.checkProgramEncodeBool multiWaveWmmaGemm128FastRdna3Verified.emitted)
      "checkProgramEncodeBool multiWaveWmmaGemm128FastRdna3 emitted"
    assertTrue (OpLean.High.checkProgramEncodeBool flashAttn2Rdna3Verified.emitted)
      "checkProgramEncodeBool flashAttn2Rdna3 emitted"
    let cliCo1Bytes ← IO.FS.readBinFile cliCo1
    let layCo1 := OpLean.AMDGPU.computeElfCoLayout doubleBufWmmaGemmRdna3Verified.compiled.name 0 0
    assertEq (cliCo1Bytes.extract 0 4).toList [0x7F, 69, 76, 70] "ELF64 magic in emitted cli_wmma.co"
    assertTrue ((cliCo1Bytes.size > layCo1.rodataOff + 64)) "cli_wmma.co covers .rodata descriptor"

/-- gfx1100 `.s` path: VMEM stores go to `VS_CNT` (`issueVs`), `s_waitcnt_vscnt null, imm` is
honoured (`waitVscnt`), and the fixture is scoreboard-safe. -/
def testRdna3AsmVscntFixture (repoRoot : System.FilePath) : IO Unit := do
  let isaPath := repoRoot / "specs" / "amdgpu" / "rdna3_isa_table.json"
  IO.FS.withTempDir fun tmpDir => do
    let asmPath := tmpDir / "rdna3_vscnt.s"
    IO.FS.writeFile asmPath (String.intercalate "\n" [
      ".amdgcn_target \"amdgcn-amd-amdhsa--gfx1100\"",
      ".text",
      ".globl rdna3_vscnt",
      "rdna3_vscnt:",
      "    global_load_b32 v1, v[2:3], off",
      "    s_waitcnt vmcnt(0)",
      "    global_store_b32 v[2:3], v1, off",
      "    s_waitcnt_vscnt null, 0x0",
      "    v_mov_b32 v1, 0",
      "    s_endpgm",
      "",
      ".amdhsa_kernel rdna3_vscnt",
      "    .amdhsa_group_segment_fixed_size 0",
      "    .amdhsa_private_segment_fixed_size 0",
      "    .amdhsa_next_free_vgpr 8",
      "    .amdhsa_next_free_sgpr 16",
      ".end_amdhsa_kernel",
      ""])
    let ir ← parseAmdgpuCfgAsm asmPath isaPath
    assertEq ir.targetArch "gfx1100" "rdna3 .s fixture target arch"
    let ops := ir.blocks.toList.flatMap (fun b => b.instrs.toList.map (·.sbOp))
    assertTrue (ops.any fun op => match op with | .issueVs _ => true | _ => false)
      "gfx1100 global_store_b32 classified as issueVs (VS_CNT)"
    assertTrue (ops.any fun op => op == .waitVscnt 0)
      "s_waitcnt_vscnt null, 0x0 classified as waitVscnt 0"
    assertTrue (!(ops.any fun op => match op with | .issueVm _ [] true => true | _ => false))
      "no gfx1100 store counted on VM_CNT"
    let sol := solveCfgScoreboard ir
    assertTrue sol.cfgSafe "rdna3 vscnt fixture cfgSafe"
    assertTrue sol.cfgRegSafe "rdna3 vscnt fixture cfgRegSafe"

def allTests : List (String × (System.FilePath → IO Unit)) := [
  ("test_common_sha256_and_decode_core", testCommonAndSha256),
  ("test_xml_parser_roundtrip", testXmlParser),
  ("test_hopper_gemm_ok_parses", testHopperGemmOkParses),
  ("test_hopper_mbarrier_bug_detects", testHopperMbarrierBugDetects),
  ("test_transpose_swizzle_parses", testTransposeSwizzleParses),
  ("test_verify_ptx_live_lean", testVerifyPtxLiveLean),
  ("test_certify_kernel_specs_live_lean", testCertifyKernelSpecsLiveLean),
  ("test_lower_ptx_and_verify_opt_live_lean", testLowerPtxAndVerifyOptLiveLean),
  ("test_amdgpu_verify_and_diff_opt_live_lean", testAmdgpuVerifyAndDiffOptLiveLean),
  ("test_official_cdna3_isa_table_provenance", testOfficialCdna3IsaTableProvenance),
  ("test_decode_all_five_aiter_co_kernels", testDecodeAllFiveAiterCoKernels),
  ("test_aiter_real_co_cfg_live_lean", testAiterRealCoCfgLiveLean),
  ("test_cyclic_and_lds_fixtures_live_lean", testCyclicAndLdsFixturesLiveLean),
  ("test_ncu_reconcile_and_bounds", testNcuReconcileAndBounds),
  ("test_cdna3_encode_decode_codec", testCdna3EncodeDecodeCodec),
  ("test_cdna3_official_xml_encoder_roundtrip", testCdna3OfficialXmlEncoderRoundtrip),
  ("test_rdna3_encode_decode_and_occupancy", testRdna3EncodeDecodeAndOccupancy),
  ("test_ieee754_bf16_f32_semantics", testIeee754Bf16F32Semantics),
  ("test_official_rdna3_isa_table_provenance", testOfficialRdna3IsaTableProvenance),
  ("test_rdna3_official_xml_encoder_roundtrip", testRdna3OfficialXmlEncoderRoundtrip),
  ("test_encode_sound_matches_xml_emitter", testEncodeSoundMatchesXmlEmitter),
  ("test_verified_dsl_emit_and_audit_live_lean", testVerifiedDslEmitAndAuditLiveLean),
  ("test_emit_certification_manifest", testEmitCertificationManifest),
  ("test_export_llm_and_recursive_corpus_scan", testExportLlmAndRecursiveCorpusScan),
  ("test_decoder_literal_and_ds_read2_regression", testDecoderLiteralAndDsRead2Regression),
  ("test_fast_cfg_cert_and_zero_tcb_binary_lifter_live_lean", testFastCfgCertAndZeroTcbBinaryLifterLiveLean),
  ("test_cdna3_snop_hardware_hazards_verifier", testCdna3SnopHardwareHazardsVerifier),
  ("test_completeness_fail_witness_refutation_live_lean", testCompletenessFailWitnessRefutationLiveLean),
  ("test_patch_co_binary_optimizer_live_lean", testPatchCoBinaryOptimizerLiveLean),
  ("test_scalar_feasibility_branch_pruning", testScalarFeasibilityBranchPruning),
  ("test_cdna4_gfx950_isa_and_snop", testCdna4Gfx950IsaAndSnop),
  ("test_hopper_wgmma_cfg_audit_live_lean", testHopperWgmmaCfgAuditLiveLean),
  ("test_triton_sem_and_audit_triton_live_lean", testTritonSemAndAuditTritonLiveLean),
  ("test_universal_async_hw_spec_and_audit_live_lean", testUniversalAsyncHwSpecAndAuditLiveLean),
  ("test_high_level_sem_and_audit_dsl_hl_live_lean", testHighLevelSemAndAuditDslHlLiveLean),
  ("test_autoverify_soundness_and_diagnostics", testAutoverifySoundnessAndDiagnostics),
  ("test_strong_ir_complexity_and_zero_touch_co_live_lean", testStrongIrComplexityAndZeroTouchCoLiveLean),
  ("test_high_flagship_hopper_ptx_and_cli_live_lean", testHighFlagshipHopperPtxAndCliLiveLean),
  ("test_rdna3_asm_vscnt_fixture", testRdna3AsmVscntFixture)
]

end OpLeanTool.Tests

def main (_args : List String) : IO UInt32 := do
  let root ← OpLeanTool.discoverRepoRoot
  let tStart ← IO.monoMsNow
  let mut passed := 0
  let mut failed := 0
  -- Optional test-name filter: `oplean_test name1 name2 ...` runs only those tests.
  let sel := OpLeanTool.Tests.allTests.filter (fun (n, _) => _args.isEmpty || _args.contains n)
  for (name, fn) in sel do
    let t0 ← IO.monoMsNow
    try
      fn root
      let dt := ((← IO.monoMsNow) - t0).toFloat / 1000.0
      IO.println s!"{name} ... ok ({OpLeanTool.formatFixed dt 2}s)"
      passed := passed + 1
    catch err =>
      let dt := ((← IO.monoMsNow) - t0).toFloat / 1000.0
      IO.println s!"{name} ... FAIL ({OpLeanTool.formatFixed dt 2}s): {err}"
      failed := failed + 1
  let totalDt := ((← IO.monoMsNow) - tStart).toFloat / 1000.0
  IO.println "----------------------------------------------------------------------"
  IO.println s!"Ran {passed + failed} tests in {OpLeanTool.formatFixed totalDt 3}s"
  if failed == 0 then
    IO.println "OK"
    return 0
  else
    IO.println s!"FAILED (failures={failed})"
    return 1
