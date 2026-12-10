/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.Language.Compile

/-!
# Compiled `gpu_program` AST Definitions (`OpLean.Examples.Language.CompiledGpuProgramsDefs`)

Five register-free, schedule-independent source ASTs compiled automatically by
`OpLean.Compiler.Language.Compile` into **8** distinct RDNA3 `gfx1100` kernels:

1. `fusedAxpySumAst : WordKernelAst` → compiled under **both** `cfgWaves2` (64 lanes, 6-stage
   butterfly) and `cfgWaves4` (128 lanes, 7-stage butterfly);
2. `condFmaOrMaxAst : WordKernelAst` → compiled under `cfgWaves2` (scalar conditional FMA vs fmax);
3. `gemmScaleBiasReluSquareAst : GemmKernelAst` → **novel 4-stage composed epilogue**
   `max(alpha * (A * B^T) + beta, 0)^2` compiled to an 8-wave 2-deep hoisted `128×128×32` WMMA GEMM;
4. `gemmIdAst : GemmKernelAst` → **one** GEMM AST compiled under **three** distinct schedules
   (`cfgGemm2DeepHoisted`, `cfgGemm1DeepHoisted`, `cfgGemm1DeepUnhoisted`);
5. `scaledSwigluAst : LaneKernelAst` → **novel** single-wave LLM Lane kernel computing
   `gamma * (x * rcp(1 + exp2(negLog2e * x)) * u)` with zero LDS reads.
-/

@[expose] public section

namespace OpLean.Examples.Language

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.Language OpLean.Compiler.Language OpLean.Llm
open OpLean.Llm.E

-- ===========================================================================
-- 1. Multi-Wave Word ASTs (Compiled Across Multiple Wavefront Schedules)
-- ===========================================================================

/-- Register-free AST: cross-workgroup FP32 butterfly sum of `fma(a, b, c)`. -/
def fusedAxpySumAst : WordKernelAst where
  name := "compiled_fused_axpy_sum_fp32_rdna3"
  numInputs := 3
  u32Params := ["n"]
  expr := .reduce .fsum (.fma (.input 0) (.input 1) (.input 2))

/-- Compiled 2-wave (64-lane, 6-stage butterfly) RDNA3 kernel from `fusedAxpySumAst`. -/
def fusedAxpySumW2HK : HKernel :=
  compileWordAst fusedAxpySumAst cfgWaves2 "_w2"

/-- Compiled 4-wave (128-lane, 7-stage butterfly) RDNA3 kernel from the SAME `fusedAxpySumAst`. -/
def fusedAxpySumW4HK : HKernel :=
  compileWordAst fusedAxpySumAst cfgWaves4 "_w4"

/-- Register-free AST: scalar-predicated `if mode ≠ 0 then fma(a, b, c) else fmax(a, b)`. -/
def condFmaOrMaxAst : WordKernelAst where
  name := "compiled_cond_fma_or_fmax_fp32_rdna3"
  numInputs := 3
  u32Params := ["mode"]
  expr := .cond 0 (.fma (.input 0) (.input 1) (.input 2)) (.bin .fmax (.input 0) (.input 1))

/-- Compiled 2-wave (64-lane) RDNA3 kernel from `condFmaOrMaxAst`. -/
def condFmaOrMaxW2HK : HKernel :=
  compileWordAst condFmaOrMaxAst cfgWaves2 "_w2"

-- ===========================================================================
-- 2. Cooperative 8-Wave GEMM ASTs (Novel 4-Stage Epilogue + 3-Schedule GEMM)
-- ===========================================================================

/-- **Brand-new 4-stage composed epilogue GEMM AST** (not in the 58-kernel catalog):
computes `max(alpha * (A * B^T) + beta, 0)^2` on a `128×128×32` cooperative WMMA tile. -/
def gemmScaleBiasReluSquareAst : GemmKernelAst where
  name := "compiled_gemm128_scale_bias_relu_square_rdna3"
  extraParams := ["ALPHA", "BETA"]
  epilogue := .seq (.scale 0) (.seq (.bias 1) (.seq .relu .square))

/-- Compiled 8-wave 2-deep hoisted `128×128×32` WMMA GEMM from `gemmScaleBiasReluSquareAst`. -/
def gemmScaleBiasReluSquareHK : HKernel :=
  compileGemmAst gemmScaleBiasReluSquareAst cfgGemm2DeepHoisted

/-- Single schedule-independent identity GEMM AST compiled under 3 distinct `CompileConfig`s. -/
def gemmIdAst : GemmKernelAst where
  name := "compiled_gemm128_id_rdna3"
  extraParams := []
  epilogue := .id

/-- Schedule 1: 8-wave 2-deep VMEM-prefetched, hoisted-address `128×128×32` WMMA GEMM. -/
def gemmId2DeepHoistedHK : HKernel :=
  compileGemmAst gemmIdAst cfgGemm2DeepHoisted "_2deep"

/-- Schedule 2: 8-wave 1-deep hoisted-address `128×128` WMMA GEMM. -/
def gemmId1DeepHoistedHK : HKernel :=
  compileGemmAst gemmIdAst cfgGemm1DeepHoisted "_1deep_hoisted"

/-- Schedule 3: 8-wave 1-deep unhoisted `128×128` WMMA GEMM. -/
def gemmId1DeepUnhoistedHK : HKernel :=
  compileGemmAst gemmIdAst cfgGemm1DeepUnhoisted "_1deep_unhoisted"

-- ===========================================================================
-- 3. Single-Wave LLM Lane AST (Novel Scaled SwiGLU, LDS-Read-Free)
-- ===========================================================================

/-- **Brand-new single-wave LLM Lane AST**: computes `gamma * (x * rcp(1 + exp2(negLog2e * x)) * u)`
for 32 FP32 elements per workgroup (tensors: `0 = gate x`, `1 = up u`, `2 = out y`;
`u32Params`: `0 = negLog2e`, `1 = oneF32`, `2 = gammaF32`). -/
def scaledSwigluStmt : LStmt := LB.run <|
  lbind (add (shl 5 .wgX) .lane) fun idx =>
  lbind (ld 0 (v idx)) fun x =>
  lbind (ld 1 (v idx)) fun u =>
  lbind (fmul (c 0) (v x)) fun negScaled =>
  lbind (exp2 (v negScaled)) fun ex =>
  lbind (fadd (c 1) (v ex)) fun denom =>
  lbind (rcp (v denom)) fun sig =>
  lbind (fmul (v x) (v sig)) fun silu =>
  lbind (fmul (v silu) (v u)) fun gated =>
  lbind (fmul (c 2) (v gated)) fun out =>
  lstore 2 (v idx) (v out) ldone

def scaledSwigluAst : LaneKernelAst where
  name := "compiled_scaled_swiglu_fp32_rdna3"
  tensors :=
    [ { name := "gate", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := true }
    , { name := "up", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := true }
    , { name := "out", dims := [.param "N"], strides := [.const 1], elemBytes := 4, readOnly := false } ]
  u32Params := ["NEG_LOG2E", "ONE_F32", "GAMMA_F32"]
  stmt := scaledSwigluStmt

/-- Compiled single-wave RDNA3 `LaneKernel` from `scaledSwigluAst`. -/
def scaledSwigluLK : LaneKernel :=
  compileLaneAst scaledSwigluAst

end OpLean.Examples.Language
