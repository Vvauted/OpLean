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
import OpLeanTool.AmdgpuCoEmitter
import OpLean.High.Examples
import OpLean.High.LowerToHopper
import OpLean.High.MultiWaveGemmDefs
import OpLean.High.MultiWaveGemmFastDefs
import OpLean.High.FlashAttentionRdna3Defs
import OpLean.High.MultiWaveGemmReluDefs
import OpLean.High.InitFidelity
import OpLean.Compiler.Language.Realize
import OpLean.High.GemmAblationDefs
import OpLean.High.SuiteNormReduce
import OpLean.High.SuiteMatrixEpilogueDefs
import OpLean.High.SuiteTailCond
import OpLean.High.SuiteMultiWave
import OpLean.High.MultiWaveGemmScaleDefs
import OpLean.Llm.Verified
import OpLean.Lang.VerifiedEncoded

namespace OpLeanTool

private def highKernelCatalog :
    List (String × OpLean.High.HKernel × Option OpLean.Lang.VerifiedKernel) :=
  [ ("double_buf_wmma_gemm_rdna3", OpLean.High.Examples.doubleBufWmmaGemmRdna3HK,
      some OpLean.High.Examples.doubleBufWmmaGemmRdna3Verified)
  , ("predicated_tail_reduce_rdna3", OpLean.High.Examples.predicatedTailReduceRdna3HK,
      some OpLean.High.Examples.predicatedTailReduceRdna3Verified)
  , ("fused_residual_rmsnorm", OpLean.High.Examples.fusedResidualRmsNormHK,
      some OpLean.High.Examples.fusedResidualRmsNormVerified)
  , ("double_buf_swizzled_gemm", OpLean.High.Examples.doubleBufSwizzledGemmHK,
      some OpLean.High.Examples.doubleBufSwizzledGemmVerified)
  , ("dual_path_reduce_rdna3", OpLean.High.Examples.dualPathReduceRdna3HK,
      some OpLean.High.Examples.dualPathReduceRdna3Verified)
  , ("multiwave_fma_reduce_rdna3", OpLean.High.Examples.multiWaveFmaReduceRdna3HK,
      some OpLean.High.Examples.multiWaveFmaReduceRdna3Verified)
  , ("oversized_lds_gemm", OpLean.High.Examples.oversizedLdsGemmHK, none)
  , ("linear_conflict_gemm", OpLean.High.Examples.linearConflictGemmHK, none)
  , ("multi_wave_wmma_gemm64_rdna3", OpLean.High.multiWaveWmmaGemm64Rdna3HK,
      some OpLean.High.multiWaveWmmaGemm64Rdna3Verified)
  , ("multi_wave_wmma_gemm128_rdna3", OpLean.High.multiWaveWmmaGemm128Rdna3HK,
      some OpLean.High.multiWaveWmmaGemm128Rdna3Verified)
  , ("multi_wave_wmma_gemm128_fast_rdna3", OpLean.High.multiWaveWmmaGemm128FastRdna3HK,
      some OpLean.High.multiWaveWmmaGemm128FastRdna3Verified)
  , ("flash_attn2_rdna3", OpLean.High.flashAttn2Rdna3HK,
      some OpLean.High.flashAttn2Rdna3Verified)
  , ("multi_wave_wmma_gemm128_relu_rdna3", OpLean.High.multiWaveWmmaGemm128ReluRdna3HK,
      some OpLean.High.multiWaveWmmaGemm128ReluRdna3Verified)
  , ("gemm128_ablation_2x4_unhoisted", OpLean.High.gemm128Ablation2x4UnhoistedHK,
      some OpLean.High.gemm128Ablation2x4UnhoistedVerified)
  , ("gemm128_ablation_2x4_hoisted_1deep", OpLean.High.gemm128Ablation2x4Hoisted1DeepHK,
      some OpLean.High.gemm128Ablation2x4Hoisted1DeepVerified)
  , ("exp_sum_norm32_fp32_rdna3", OpLean.High.Suite.expSumNorm32Fp32Rdna3HK, some OpLean.High.Suite.expSumNorm32Fp32Rdna3Verified)
  , ("exp_sum_norm64_wg2_fp32_rdna3", OpLean.High.Suite.expSumNorm64Wg2Fp32Rdna3HK, some OpLean.High.Suite.expSumNorm64Wg2Fp32Rdna3Verified)
  , ("exp_sum_norm128_wg4_fp32_rdna3", OpLean.High.Suite.expSumNorm128Wg4Fp32Rdna3HK, some OpLean.High.Suite.expSumNorm128Wg4Fp32Rdna3Verified)
  , ("rms_var_norm64_wg2_fp32_rdna3", OpLean.High.Suite.rmsVarNorm64Wg2Fp32Rdna3HK, some OpLean.High.Suite.rmsVarNorm64Wg2Fp32Rdna3Verified)
  , ("rms_var_norm128_wg4_fp32_rdna3", OpLean.High.Suite.rmsVarNorm128Wg4Fp32Rdna3HK, some OpLean.High.Suite.rmsVarNorm128Wg4Fp32Rdna3Verified)
  , ("layer_norm_core64_wg2_fp32_rdna3", OpLean.High.Suite.layerNormCore64Wg2Fp32Rdna3HK, some OpLean.High.Suite.layerNormCore64Wg2Fp32Rdna3Verified)
  , ("residual_rms_var_norm64_wg2_fp32_rdna3", OpLean.High.Suite.residualRmsVarNorm64Wg2Fp32Rdna3HK, some OpLean.High.Suite.residualRmsVarNorm64Wg2Fp32Rdna3Verified)
  , ("l2_energy_norm256_wg8_fp32_rdna3", OpLean.High.Suite.l2EnergyNorm256Wg8Fp32Rdna3HK, some OpLean.High.Suite.l2EnergyNorm256Wg8Fp32Rdna3Verified)
  , ("tail_vec_add_u32_rdna3", OpLean.High.Suite.tailVecAddU32Rdna3HK, some OpLean.High.Suite.tailVecAddU32Rdna3Verified)
  , ("tail_fma_axpy_fp32_rdna3", OpLean.High.Suite.tailFmaAxpyFp32Rdna3HK, some OpLean.High.Suite.tailFmaAxpyFp32Rdna3Verified)
  , ("tail_bias_relu_fp32_rdna3", OpLean.High.Suite.tailBiasReluFp32Rdna3HK, some OpLean.High.Suite.tailBiasReluFp32Rdna3Verified)
  , ("tail_dot_reduce_u32_rdna3", OpLean.High.Suite.tailDotReduceU32Rdna3HK, some OpLean.High.Suite.tailDotReduceU32Rdna3Verified)
  , ("cond_add_or_mul_u32_rdna3", OpLean.High.Suite.condAddOrMulU32Rdna3HK, some OpLean.High.Suite.condAddOrMulU32Rdna3Verified)
  , ("cond_fadd_or_fsub_fp32_rdna3", OpLean.High.Suite.condFaddOrFsubFp32Rdna3HK, some OpLean.High.Suite.condFaddOrFsubFp32Rdna3Verified)
  , ("cond_fma_or_fmul_fp32_rdna3", OpLean.High.Suite.condFmaOrFmulFp32Rdna3HK, some OpLean.High.Suite.condFmaOrFmulFp32Rdna3Verified)
  , ("cond_relu_or_pass_fp32_rdna3", OpLean.High.Suite.condReluOrPassFp32Rdna3HK, some OpLean.High.Suite.condReluOrPassFp32Rdna3Verified)
  , ("wg2_wave_add_u32_rdna3", OpLean.High.Suite.wg2WaveAddU32Rdna3HK, some OpLean.High.Suite.wg2WaveAddU32Rdna3Verified)
  , ("wg4_wave_bias_relu_fp32_rdna3", OpLean.High.Suite.wg4WaveBiasReluFp32Rdna3HK, some OpLean.High.Suite.wg4WaveBiasReluFp32Rdna3Verified)
  , ("wg8_wave_axpy_fp32_rdna3", OpLean.High.Suite.wg8WaveAxpyFp32Rdna3HK, some OpLean.High.Suite.wg8WaveAxpyFp32Rdna3Verified)
  , ("wg2_wave_sum_reduce_u32_rdna3", OpLean.High.Suite.wg2WaveSumReduceU32Rdna3HK, some OpLean.High.Suite.wg2WaveSumReduceU32Rdna3Verified)
  , ("wg4_wave_dot_reduce_u32_rdna3", OpLean.High.Suite.wg4WaveDotReduceU32Rdna3HK, some OpLean.High.Suite.wg4WaveDotReduceU32Rdna3Verified)
  , ("wg4_wave_cond_reduce_u32_rdna3", OpLean.High.Suite.wg4WaveCondReduceU32Rdna3HK, some OpLean.High.Suite.wg4WaveCondReduceU32Rdna3Verified)
  , ("wg8_wave_sum_reduce_u32_rdna3", OpLean.High.Suite.wg8WaveSumReduceU32Rdna3HK, some OpLean.High.Suite.wg8WaveSumReduceU32Rdna3Verified)
  , ("wg8_wave_cond_dot_or_sum_fp32_rdna3", OpLean.High.Suite.wg8WaveCondDotOrSumFp32Rdna3HK, some OpLean.High.Suite.wg8WaveCondDotOrSumFp32Rdna3Verified)
  , ("multi_wave_wmma_gemm128_scale_rdna3", OpLean.High.multiWaveWmmaGemm128ScaleRdna3HK,
      some OpLean.High.multiWaveWmmaGemm128ScaleRdna3Verified)
  , ("multi_wave_wmma_gemm128_bias_add_rdna3", OpLean.High.multiWaveWmmaGemm128BiasAddRdna3HK,
      some OpLean.High.multiWaveWmmaGemm128BiasAddRdna3Verified)
  , ("multi_wave_wmma_gemm128_scale_relu_rdna3", OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3HK,
      some OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3Verified)
  , ("multi_wave_wmma_gemm128_affine_rdna3", OpLean.High.multiWaveWmmaGemm128AffineRdna3HK,
      some OpLean.High.multiWaveWmmaGemm128AffineRdna3Verified)
  , ("multi_wave_wmma_gemm128_affine_relu_rdna3", OpLean.High.multiWaveWmmaGemm128AffineReluRdna3HK,
      some OpLean.High.multiWaveWmmaGemm128AffineReluRdna3Verified)
  , ("multi_wave_wmma_gemm128_exp2_rdna3", OpLean.High.multiWaveWmmaGemm128Exp2Rdna3HK,
      some OpLean.High.multiWaveWmmaGemm128Exp2Rdna3Verified)
  , ("multi_wave_wmma_gemm128_square_rdna3", OpLean.High.multiWaveWmmaGemm128SquareRdna3HK,
      some OpLean.High.multiWaveWmmaGemm128SquareRdna3Verified)
  , ("multi_wave_wmma_gemm128_clamp_low_rdna3", OpLean.High.multiWaveWmmaGemm128ClampLowRdna3HK,
      some OpLean.High.multiWaveWmmaGemm128ClampLowRdna3Verified)
  , ("pack_bf16_rdna3", OpLean.Llm.LaneKernel.shell (OpLean.Llm.packBf16LK),
      some OpLean.Llm.packBf16Verified)
  , ("swiglu_bf16_rdna3", OpLean.Llm.LaneKernel.shell (OpLean.Llm.swigluLK),
      some OpLean.Llm.swigluVerified)
  , ("rope_bf16_rdna3", OpLean.Llm.LaneKernel.shell (OpLean.Llm.ropeLK),
      some OpLean.Llm.ropeVerified)
  , ("res_rmsnorm_bf16_c2_rdna3", OpLean.Llm.LaneKernel.shell (OpLean.Llm.resRmsNormLK 2),
      some OpLean.Llm.resRmsNormC2Verified)
  , ("res_rmsnorm_bf16_c10_rdna3", OpLean.Llm.LaneKernel.shell (OpLean.Llm.resRmsNormLK 10),
      some OpLean.Llm.resRmsNormC10Verified)
  , ("causal_softmax_bf16_c2_rdna3", OpLean.Llm.LaneKernel.shell (OpLean.Llm.causalSoftmaxLK 2),
      some OpLean.Llm.causalSoftmaxC2Verified)
  , ("causal_softmax_bf16_c4_rdna3", OpLean.Llm.LaneKernel.shell (OpLean.Llm.causalSoftmaxLK 4),
      some OpLean.Llm.causalSoftmaxC4Verified)
  , ("causal_softmax_bf16_c8_rdna3", OpLean.Llm.LaneKernel.shell (OpLean.Llm.causalSoftmaxLK 8),
      some OpLean.Llm.causalSoftmaxC8Verified) ]

private def findHighKernel? (name : String) :
    Option (String × OpLean.High.HKernel × Option OpLean.Lang.VerifiedKernel) :=
  highKernelCatalog.find? (fun e => e.1 == name)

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
      if a == "--json" || a == "--no-lean" || a == "--check-relax" || a == "--certify-binary" || a == "--check-large-tensor" || a == "--list" || a == "--all" || a == "--self-test" || a == "--allow-skeleton" || a == "--help" || a == "-h" then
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
  IO.println "  audit-universal <ptx_s_or_co_file> [--hw-spec FILE] [--out DIR] [--json] [--no-lean]"
  IO.println "  audit-hopper <target_ptx_or_cu> [--out DIR] [--json] [--no-lean]"
  IO.println "  scan-hopper-corpus <corpus_dir> [--out DIR] [--report FILE] [--json-out FILE] [--label NAME] [--json] [--no-lean]"
  IO.println "  export-llm <target_file> [--isa FILE] [--out DIR] [--json] [--check-relax]"
  IO.println "  reconcile-ncu --spec FILE [--from-csv FILE] [--max-hbm-overhead F] [--min-hbm-ratio F] [--json] [-- <cmd...>]"
  IO.println "  gen-cdna3-isa [--xml FILE] [--zip FILE] [--out-json FILE] [--out-lean FILE]"
  IO.println "  gen-cdna4-isa [--xml FILE] [--zip FILE] [--out-json FILE]"
  IO.println "  gen-rdna3-isa [--xml FILE] [--zip FILE] [--out-json FILE] [--out-lean FILE]"
  IO.println "  emit-co (--list | --self-test | --all [--out DIR] [--manifest FILE] | <kernel> [--out FILE] [--manifest FILE]) [--isa FILE]"
  IO.println "  emit-high-co (--list | <kernel> [--out FILE | FILE])"
  IO.println "  verify-cand (--list | <kernel>) [--json] [--out FILE]"
  IO.println "  emit-high-ptx (--list | <kernel> [--allow-skeleton] [--out FILE | FILE])"
  IO.println "  diagnose-high (--list | <kernel>) [--json]"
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
              let elfArch ← peekAmdgpuElfArch targetFile
              if elfArch == "gfx1100" then
                pure (repoRoot / "specs" / "amdgpu" / "rdna3_isa_table.json")
              else if elfArch == "gfx950" then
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
              let elfArch ← peekAmdgpuElfArch targetFile
              if elfArch == "gfx1100" then
                pure (repoRoot / "specs" / "amdgpu" / "rdna3_isa_table.json")
              else if elfArch == "gfx950" then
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
            let elfArch ← peekAmdgpuElfArch inCo
            if elfArch == "gfx1100" then
              pure (repoRoot / "specs" / "amdgpu" / "rdna3_isa_table.json")
            else if elfArch == "gfx950" then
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

  | "verify-cand" =>
      let pa ← match parseCliArgs rest ["--out"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      if pa.hasFlag "--list" then
        for (nm, nw, _) in OpLean.High.gfx1100VerifiedCatalog do
          IO.println s!"{nm} (waves={nw})"
        return 0
      if pa.pos.size < 1 then
        eprintln "verify-cand requires (--list | <kernel>) [--json] [--out FILE]"
        return 2
      let name := pa.pos[0]!
      let t0 ← IO.monoNanosNow
      match OpLean.High.gfx1100VerifiedCatalog.find? (fun e => e.1 == name) with
      | none =>
          eprintln s!"Unknown verified gfx1100 candidate: '{name}'"
          return 2
      | some (_, nw, vk) =>
          let inflightOk := vk.kernel.inflightCheck nw 32
          let defUseOk := vk.defUseOk
          let vgprs := vk.kernel.vgprCount
          let wps := OpLean.AMDGPU.rdna3WavesPerSimd vgprs 32
          let cost := OpLean.Compiler.Language.DerivedGpuCost.ofGKernel (fun _ => 64) vk.kernel
          let allOk := inflightOk && defUseOk && (cost.smemExtraReplays == 0)
          let mut emittedPath := ""
          let mut decodeRate := 1.0
          if let some outStr := pa.getOpt "--out" then
            let outPath := System.FilePath.mk outStr
            if let some par := outPath.parent then IO.FS.createDirAll par
            let isaPath := repoRoot / "specs" / "amdgpu" / "rdna3_isa_table.json"
            let rep ← emitAndVerifyCo vk.encoded isaPath outPath
            emittedPath := outPath.toString
            decodeRate := rep.decodeRate
          let t1 ← IO.monoNanosNow
          let elapsedMs := (t1 - t0).toFloat / 1000000.0
          if pa.hasFlag "--json" then
            let j := Lean.Json.mkObj
              [ ("ok", Lean.toJson allOk)
              , ("kernel", Lean.toJson name)
              , ("waves", Lean.toJson nw)
              , ("vgprs", Lean.toJson vgprs)
              , ("wavesPerSimd", Lean.toJson wps)
              , ("inflightCheck", Lean.toJson inflightOk)
              , ("defUseOk", Lean.toJson defUseOk)
              , ("flops", Lean.toJson cost.flops)
              , ("hbmReadElems", Lean.toJson cost.hbmReadElems)
              , ("hbmWriteElems", Lean.toJson cost.hbmWriteElems)
              , ("smemExtraReplays", Lean.toJson cost.smemExtraReplays)
              , ("syncBarriers", Lean.toJson cost.syncBarriers)
              , ("emittedCo", Lean.toJson emittedPath)
              , ("decodeRate", Lean.toJson decodeRate)
              , ("elapsedMs", Lean.toJson elapsedMs)
              ]
            IO.println j.pretty
          else
            IO.println s!"[verify-cand] {name}: ok={allOk} waves={nw} vgprs={vgprs} waves/SIMD={wps} inflight={inflightOk} defUse={defUseOk} replays={cost.smemExtraReplays} flops={cost.flops} ({elapsedMs} ms)"
          return if allOk then 0 else 1

  | "emit-high-co" =>
      let pa ← match parseCliArgs rest ["--out"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      if pa.hasFlag "--list" then
        for (nm, hk, vk?) in highKernelCatalog do
          if vk?.isSome then
            IO.println s!"{nm} ({hk.arch})"
        return 0
      if pa.pos.size < 1 || pa.pos.size > 2 then
        eprintln "emit-high-co requires (--list | <kernel> [--out FILE | FILE])"
        return 2
      let name := pa.pos[0]!
      match findHighKernel? name with
      | none => eprintln s!"Unknown high-level kernel: '{name}'"; return 2
      | some (_, _, none) => eprintln s!"Kernel '{name}' is a negative diagnostic example and has no VerifiedKernel"; return 1
      | some (_, hk, some vk) =>
          let outPath :=
            if pa.pos.size == 2 then System.FilePath.mk pa.pos[1]!
            else System.FilePath.mk (pa.getOpt "--out" |>.getD s!"/tmp/{name}_verified.co")
          if let some p := outPath.parent then IO.FS.createDirAll p
          let isaPath :=
            if hk.arch == "gfx1100" then repoRoot / "specs" / "amdgpu" / "rdna3_isa_table.json"
            else repoRoot / "specs" / "amdgpu" / "cdna3_isa_table.json"
          try
            let _hHz := vk.encoded_gfx11HazardSafe
            let _hNop := vk.encoded_cdna3NopSafe
            let rep ← emitAndVerifyCo vk.encoded isaPath outPath
            let hzLabel := if vk.kernel.arch == "gfx1100" then "Gfx11HazardSafe" else "Cdna3NopSafe"
            IO.println s!"[emit-high-co] {name} ({hk.arch}) -> {outPath} (decodeRate={rep.decodeRate}, scratchBytes={rep.scratchBytes}, hazard={hzLabel})"
            return 0
          catch err =>
            eprintln s!"[emit-high-co] ERROR: {err}"
            return 2

  | "emit-high-ptx" =>
      let pa ← match parseCliArgs rest ["--out"] with
        | .ok x => pure x | .error e => eprintln e; return 2
      if pa.hasFlag "--list" then
        for (nm, hk, vk?) in highKernelCatalog do
          let hopperOk := OpLean.High.isHopperSafeBool hk
          let gate := if vk?.isSome && hopperOk then "verified+hopper-safe" else "unverified/skeleton-only"
          IO.println s!"{nm} ({hk.arch} -> sm_90a, {gate})"
        return 0
      if pa.pos.size < 1 || pa.pos.size > 2 then
        eprintln "emit-high-ptx requires (--list | <kernel> [--allow-skeleton] [--out FILE | FILE])"
        return 2
      let name := pa.pos[0]!
      let allowSkeleton := pa.hasFlag "--allow-skeleton"
      match findHighKernel? name with
      | none => eprintln s!"Unknown high-level kernel: '{name}'"; return 2
      | some (_, hk, vk?) =>
          let hopperSafe := OpLean.High.isHopperSafeBool hk
          if !allowSkeleton then
            if vk?.isNone then
              eprintln s!"Kernel '{name}' is an unverified/negative diagnostic example and has no VerifiedKernel (pass --allow-skeleton to emit an unverified Hopper sync skeleton)"
              return 1
            if !hopperSafe then
              eprintln s!"Kernel '{name}' failed Hopper async pipeline verification (`isHopperSafeBool = false`, pass --allow-skeleton to force unverified sync skeleton)"
              return 1
          let outPath :=
            if pa.pos.size == 2 then System.FilePath.mk pa.pos[1]!
            else System.FilePath.mk (pa.getOpt "--out" |>.getD s!"/tmp/{name}_hopper.ptx")
          if let some p := outPath.parent then IO.FS.createDirAll p
          let ptx := OpLean.High.lowerHKernelToHopperPtx hk
          IO.FS.writeFile outPath ptx
          let status := if vk?.isSome && hopperSafe then "verified+hopper-safe" else "skeleton-unverified"
          IO.println s!"[emit-high-ptx] {name} (sm_90a, {status}) -> {outPath} ({ptx.length} bytes)"
          return 0

  | "diagnose-high" =>
      let pa ← match parseCliArgs rest [] with
        | .ok x => pure x | .error e => eprintln e; return 2
      if pa.hasFlag "--list" then
        for (nm, hk, _) in highKernelCatalog do
          IO.println s!"{nm} ({hk.arch})"
        return 0
      if pa.pos.size != 1 then
        eprintln "diagnose-high requires (--list | <kernel>) [--json]"
        return 2
      let name := pa.pos[0]!
      match findHighKernel? name with
      | none => eprintln s!"Unknown high-level kernel: '{name}'"; return 2
      | some (_, hk, _) =>
          let gk := OpLean.High.lowerHKernel hk
          let diags := OpLean.Lang.diagnoseKernel gk hk.minWaves
          if pa.hasFlag "--json" then
            let diagJson := diags.map fun d => Lean.Json.mkObj [
              ("code", Lean.Json.str d.code),
              ("message", Lean.Json.str d.message)
            ]
            IO.println (Lean.Json.mkObj [
              ("kernel", Lean.Json.str name),
              ("arch", Lean.Json.str hk.arch),
              ("ok", Lean.Json.bool diags.isEmpty),
              ("diagnostics", Lean.Json.arr diagJson.toArray)
            ]).pretty
          else
            IO.println s!"[diagnose-high] {name} ({hk.arch}): ok={diags.isEmpty}, diagnostics={diags.length}"
            for d in diags do
              IO.println s!"  [{d.code}] {d.message}"
          return if diags.isEmpty then 0 else 1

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
