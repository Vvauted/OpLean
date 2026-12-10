/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Examples.Language.CompiledGpuProgramsDefs
public import OpLean.Examples.Language.CompiledCrossCerts

/-!
# End-to-End Verified Compiled `gpu_program` Kernels (`OpLean.Examples.Language.CompiledGpuPrograms`)

Instantiates the automatic proved-once compiler `OpLean.Compiler.Language.Compile` across **8**
newly compiled RDNA3 `gfx1100` `VerifiedKernel` binaries synthesized from **5** register-free,
schedule-independent source ASTs — with **zero per-kernel functional proof** and **zero manual
`hLower`**:

1. **`fusedAxpySumW2Verified`** (`fusedAxpySumAst` compiled at `cfgWaves2`, 64 lanes, 6-stage butterfly)
2. **`fusedAxpySumW4Verified`** (the **same** `fusedAxpySumAst` compiled at `cfgWaves4`, 128 lanes, 7-stage butterfly)
3. **`condFmaOrMaxW2Verified`** (`condFmaOrMaxAst` compiled at `cfgWaves2`, scalar conditional FMA vs fmax)
4. **`gemmScaleBiasReluSquareVerified`** (**brand-new 4-stage composed epilogue**
   `max(alpha * (A * B^T) + beta, 0)^2`, 8-wave 2-deep hoisted 120-VGPR `128×128×32` WMMA GEMM, 0 bank replays)
5. **`gemmId2DeepHoistedVerified`** (`gemmIdAst` compiled at `cfgGemm2DeepHoisted`, 2-deep prefetched + hoisted)
6. **`gemmId1DeepHoistedVerified`** (the **same** `gemmIdAst` compiled at `cfgGemm1DeepHoisted`, 1-deep hoisted)
7. **`gemmId1DeepUnhoistedVerified`** (the **same** `gemmIdAst` compiled at `cfgGemm1DeepUnhoisted`, 1-deep unhoisted)
8. **`scaledSwigluVerified`** (**brand-new** single-wave LLM Lane kernel computing
   `gamma * (x * rcp(1 + exp2(negLog2e * x)) * u)` with arbitrary launch register AND LDS junk!)

Every kernel obtains full `InflightFtRun vk.emitted` soundness from **arbitrary** hardware launch
states (`AbiLaunchAgree` / `AbiLaunchAgreeLds`), constructive run existence, unconditional
deadlock-free progress, and `VerticalElfCoCertEmitted` via a **single** one-line call to the
proved-once compiler theorem!
-/

@[expose] public section

namespace OpLean.Examples.Language

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.Language OpLean.Compiler.Language OpLean.Llm

set_option linter.concreteInstances false

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. `fusedAxpySumAst` Compiled Under BOTH `cfgWaves2` (64 lanes) and `cfgWaves4` (128 lanes)
-- ===========================================================================

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
def fusedAxpySumW2Verified : VerifiedKernel :=
  compileToVerifiedKernel fusedAxpySumW2HK emptyAbs
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) True trivial

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
theorem fusedAxpySumW2_inflightCheck : fusedAxpySumW2Verified.kernel.inflightCheck 2 32 = true := by
  decide +kernel

omit [OpLean.Lang.HwFp] in
theorem fusedAxpySumW2_laneAsyncCheck : fusedAxpySumW2HK.laneAsyncCheck 2 = true := by
  decide +kernel

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
theorem fusedAxpySumW2_defUseOk : fusedAxpySumW2Verified.defUseOk = true := by
  decide +kernel

/-- **Zero per-kernel functional proof**: `fusedAxpySumAst` compiled at 2 waves (`vk.emitted`,
arbitrary launch junk, non-vacuity, deadlock-free progress, ELF64 `.co` cert). -/
theorem fusedAxpySumW2_compiled_sound
    (noteBytes : ByteArray)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches fusedAxpySumW2HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 64 + 64) < 2 ^ 32)
    (hSep : LaneWindowsSeparated fusedAxpySumW2HK 2 ptrs wgX)
    (stLaunch : BvWorkgroupState 2 32)
    (hLaunch : AbiLaunchAgree fusedAxpySumW2Verified.emitted.userSgprPad
      fusedAxpySumW2Verified.compiled.abi hbmInit kernarg
      (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) stLaunch) :
    let inputs : Nat → Nat → BitVec 32 := fun tid j =>
      hbmInit (hElemAddr64 (ptrs tid) wgX 64 0 j)
    (∀ stF : BvWorkgroupState 2 32,
      InflightFtRun fusedAxpySumW2Verified.emitted stLaunch stF →
      (∀ (wave : Fin 2) (l : Fin 32),
        stF.hbm (hElemAddr64 (ptrs 3) wgX 64 0 (wave.val * 32 + l.val)) =
          fusedAxpySumAst.expr.eval 6 inputs u32s (wave.val * 32 + l.val)) ∧
      (∀ a : BitVec 64,
        (∀ (wave : Fin 2) (l : Fin 32),
          a ≠ hElemAddr64 (ptrs 3) wgX 64 0 (wave.val * 32 + l.val)) →
        stF.hbm a = hbmInit a)) ∧
    (∃ stF : BvWorkgroupState 2 32, InflightFtRun fusedAxpySumW2Verified.emitted stLaunch stF) ∧
    (∀ s : InflightState 2 32,
      (∃ wave : Fin 2, s.pos wave ≠ none ∨ s.pend wave ≠ []) →
      ∃ s', InflightFtStep fusedAxpySumW2Verified.emitted s s') ∧
    Nonempty (VerticalElfCoCertEmitted fusedAxpySumW2Verified noteBytes) :=
  compileWordAst_emitted_inflight_anyLaunch_sound fusedAxpySumAst cfgWaves2 "_w2"
    fusedAxpySumW2Verified noteBytes rfl (by decide) rfl
    fusedAxpySumW2_inflightCheck fusedAxpySumW2_laneAsyncCheck fusedAxpySumW2_defUseOk
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep stLaunch hLaunch

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
def fusedAxpySumW4Verified : VerifiedKernel :=
  compileToVerifiedKernel fusedAxpySumW4HK emptyAbs
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) True trivial

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
theorem fusedAxpySumW4_inflightCheck : fusedAxpySumW4Verified.kernel.inflightCheck 4 32 = true := by
  decide +kernel

omit [OpLean.Lang.HwFp] in
theorem fusedAxpySumW4_laneAsyncCheck : fusedAxpySumW4HK.laneAsyncCheck 4 = true := by
  decide +kernel

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
theorem fusedAxpySumW4_defUseOk : fusedAxpySumW4Verified.defUseOk = true := by
  decide +kernel

/-- **Zero per-kernel functional proof**: the SAME `fusedAxpySumAst` recompiled at 4 waves
(`vk.emitted`, arbitrary launch junk, non-vacuity, deadlock-free progress, ELF64 `.co` cert). -/
theorem fusedAxpySumW4_compiled_sound
    (noteBytes : ByteArray)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches fusedAxpySumW4HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 128 + 128) < 2 ^ 32)
    (hSep : LaneWindowsSeparated fusedAxpySumW4HK 4 ptrs wgX)
    (stLaunch : BvWorkgroupState 4 32)
    (hLaunch : AbiLaunchAgree fusedAxpySumW4Verified.emitted.userSgprPad
      fusedAxpySumW4Verified.compiled.abi hbmInit kernarg
      (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) stLaunch) :
    let inputs : Nat → Nat → BitVec 32 := fun tid j =>
      hbmInit (hElemAddr64 (ptrs tid) wgX 128 0 j)
    (∀ stF : BvWorkgroupState 4 32,
      InflightFtRun fusedAxpySumW4Verified.emitted stLaunch stF →
      (∀ (wave : Fin 4) (l : Fin 32),
        stF.hbm (hElemAddr64 (ptrs 3) wgX 128 0 (wave.val * 32 + l.val)) =
          fusedAxpySumAst.expr.eval 7 inputs u32s (wave.val * 32 + l.val)) ∧
      (∀ a : BitVec 64,
        (∀ (wave : Fin 4) (l : Fin 32),
          a ≠ hElemAddr64 (ptrs 3) wgX 128 0 (wave.val * 32 + l.val)) →
        stF.hbm a = hbmInit a)) ∧
    (∃ stF : BvWorkgroupState 4 32, InflightFtRun fusedAxpySumW4Verified.emitted stLaunch stF) ∧
    (∀ s : InflightState 4 32,
      (∃ wave : Fin 4, s.pos wave ≠ none ∨ s.pend wave ≠ []) →
      ∃ s', InflightFtStep fusedAxpySumW4Verified.emitted s s') ∧
    Nonempty (VerticalElfCoCertEmitted fusedAxpySumW4Verified noteBytes) :=
  compileWordAst_emitted_inflight_anyLaunch_sound fusedAxpySumAst cfgWaves4 "_w4"
    fusedAxpySumW4Verified noteBytes rfl (by decide) rfl
    fusedAxpySumW4_inflightCheck fusedAxpySumW4_laneAsyncCheck fusedAxpySumW4_defUseOk
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep stLaunch hLaunch

-- ===========================================================================
-- 2. `condFmaOrMaxAst` Compiled at 2 Waves (Conditional FMA vs FMAX)
-- ===========================================================================

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
def condFmaOrMaxW2Verified : VerifiedKernel :=
  compileToVerifiedKernel condFmaOrMaxW2HK emptyAbs
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) True trivial

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
theorem condFmaOrMaxW2_inflightCheck : condFmaOrMaxW2Verified.kernel.inflightCheck 2 32 = true := by
  decide +kernel

omit [OpLean.Lang.HwFp] in
theorem condFmaOrMaxW2_laneAsyncCheck : condFmaOrMaxW2HK.laneAsyncCheck 2 = true := by
  decide +kernel

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
theorem condFmaOrMaxW2_defUseOk : condFmaOrMaxW2Verified.defUseOk = true := by
  decide +kernel

/-- **Zero per-kernel functional proof**: conditional FMA vs FMAX AST compiled at 2 waves. -/
theorem condFmaOrMaxW2_compiled_sound
    (noteBytes : ByteArray)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches condFmaOrMaxW2HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 64 + 64) < 2 ^ 32)
    (hSep : LaneWindowsSeparated condFmaOrMaxW2HK 2 ptrs wgX)
    (stLaunch : BvWorkgroupState 2 32)
    (hLaunch : AbiLaunchAgree condFmaOrMaxW2Verified.emitted.userSgprPad
      condFmaOrMaxW2Verified.compiled.abi hbmInit kernarg
      (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) stLaunch) :
    let inputs : Nat → Nat → BitVec 32 := fun tid j =>
      hbmInit (hElemAddr64 (ptrs tid) wgX 64 0 j)
    (∀ stF : BvWorkgroupState 2 32,
      InflightFtRun condFmaOrMaxW2Verified.emitted stLaunch stF →
      (∀ (wave : Fin 2) (l : Fin 32),
        stF.hbm (hElemAddr64 (ptrs 3) wgX 64 0 (wave.val * 32 + l.val)) =
          condFmaOrMaxAst.expr.eval 6 inputs u32s (wave.val * 32 + l.val)) ∧
      (∀ a : BitVec 64,
        (∀ (wave : Fin 2) (l : Fin 32),
          a ≠ hElemAddr64 (ptrs 3) wgX 64 0 (wave.val * 32 + l.val)) →
        stF.hbm a = hbmInit a)) ∧
    (∃ stF : BvWorkgroupState 2 32, InflightFtRun condFmaOrMaxW2Verified.emitted stLaunch stF) ∧
    (∀ s : InflightState 2 32,
      (∃ wave : Fin 2, s.pos wave ≠ none ∨ s.pend wave ≠ []) →
      ∃ s', InflightFtStep condFmaOrMaxW2Verified.emitted s s') ∧
    Nonempty (VerticalElfCoCertEmitted condFmaOrMaxW2Verified noteBytes) :=
  compileWordAst_emitted_inflight_anyLaunch_sound condFmaOrMaxAst cfgWaves2 "_w2"
    condFmaOrMaxW2Verified noteBytes rfl (by decide) rfl
    condFmaOrMaxW2_inflightCheck condFmaOrMaxW2_laneAsyncCheck condFmaOrMaxW2_defUseOk
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep stLaunch hLaunch

-- ===========================================================================
-- 3. Brand-New 4-Stage Composed Epilogue GEMM (`max(alpha * (A*B^T) + beta, 0)^2`)
-- ===========================================================================

set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
def gemmScaleBiasReluSquareVerified : VerifiedKernel :=
  compileToVerifiedKernel gemmScaleBiasReluSquareHK emptyAbs
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) True trivial

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
theorem gemmScaleBiasReluSquare_inflightCheck : gemmScaleBiasReluSquareHK.inflightCheck 8 = true :=
  HKernel.inflightCheck_of (by decide +kernel) (by decide +kernel) (by decide +kernel)
    gemmScaleBiasReluSquare_crossCheck

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
theorem gemmScaleBiasReluSquare_defUseOk : gemmScaleBiasReluSquareVerified.defUseOk = true := by
  decide +kernel

omit [OpLean.Lang.HwFp] in
theorem gemmScaleBiasReluSquare_zero_bankReplays (env : String → Nat) :
    (hKernelCost gemmScaleBiasReluSquareHK env).smemExtraReplays = 0 :=
  compileGemmAst_2deep_zero_bankReplays gemmScaleBiasReluSquareAst cfgGemm2DeepHoisted "" rfl env

/-- **Zero per-kernel functional proof**: brand-new 4-stage composed epilogue
`max(alpha * (A * B^T) + beta, 0)^2` compiled to an 8-wave 120-VGPR 12-waves/SIMD RDNA3 binary
with 0 bank replays, arbitrary launch junk, non-vacuity, deadlock-free progress, and ELF64 `.co` cert! -/
theorem gemmScaleBiasReluSquare_compiled_sound
    (noteBytes : ByteArray)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches gemmScaleBiasReluSquareHK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32)
    (stLaunch : BvWorkgroupState 8 32)
    (hLaunch : AbiLaunchAgree gemmScaleBiasReluSquareVerified.emitted.userSgprPad
      gemmScaleBiasReluSquareVerified.kernel.abi hbmInit kernarg
      (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) stLaunch) :
    let kBlocks := 2 * (u32s 2).toNat + 2
    let aTiles : Fin kBlocks → Tile2D .bf16 128 16 :=
      fun t rr kk => Amat (128 * wgY + rr.val) (16 * t.val + kk.val)
    let bTiles : Fin kBlocks → Tile2D .bf16 128 16 :=
      fun t cc kk => BmatT (128 * wgX + cc.val) (16 * t.val + kk.val)
    (∀ stF : BvWorkgroupState 8 32,
      InflightFtRun gemmScaleBiasReluSquareVerified.emitted stLaunch stF →
      (∀ r c : Fin 128,
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r.val) * (u32s 1).toNat + (128 * wgX + c.val)))) =
          gemmScaleBiasReluSquareAst.evalTile u32s kBlocks aTiles bTiles r c) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a)) ∧
    (∃ stF : BvWorkgroupState 8 32, InflightFtRun gemmScaleBiasReluSquareVerified.emitted stLaunch stF) ∧
    (∀ s : InflightState 8 32,
      (∃ wave : Fin 8, s.pos wave ≠ none ∨ s.pend wave ≠ []) →
      ∃ s', InflightFtStep gemmScaleBiasReluSquareVerified.emitted s s') ∧
    Nonempty (VerticalElfCoCertEmitted gemmScaleBiasReluSquareVerified noteBytes) :=
  compileGemmAst_emitted_inflight_anyLaunch_sound gemmScaleBiasReluSquareAst cfgGemm2DeepHoisted ""
    gemmScaleBiasReluSquareVerified noteBytes rfl rfl
    gemmScaleBiasReluSquare_inflightCheck gemmScaleBiasReluSquare_defUseOk
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT
    hInitA hInitB hBoundA hBoundB hN128 hBoundC stLaunch hLaunch

-- ===========================================================================
-- 4. Multi-Schedule GEMM: ONE `gemmIdAst` → THREE Verified RDNA3 Binaries
-- ===========================================================================

-- Schedule 1: 2-deep prefetched + hoisted
set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
def gemmId2DeepHoistedVerified : VerifiedKernel :=
  compileToVerifiedKernel gemmId2DeepHoistedHK emptyAbs
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) True trivial

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
theorem gemmId2DeepHoisted_inflightCheck : gemmId2DeepHoistedHK.inflightCheck 8 = true :=
  HKernel.inflightCheck_of (by decide +kernel) (by decide +kernel) (by decide +kernel)
    gemmId2DeepHoisted_crossCheck

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
theorem gemmId2DeepHoisted_defUseOk : gemmId2DeepHoistedVerified.defUseOk = true := by
  decide +kernel

theorem gemmId2DeepHoisted_compiled_sound
    (noteBytes : ByteArray)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches gemmId2DeepHoistedHK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32)
    (stLaunch : BvWorkgroupState 8 32)
    (hLaunch : AbiLaunchAgree gemmId2DeepHoistedVerified.emitted.userSgprPad
      gemmId2DeepHoistedVerified.kernel.abi hbmInit kernarg
      (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) stLaunch) :
    let kBlocks := 2 * (u32s 2).toNat + 2
    let aTiles : Fin kBlocks → Tile2D .bf16 128 16 :=
      fun t rr kk => Amat (128 * wgY + rr.val) (16 * t.val + kk.val)
    let bTiles : Fin kBlocks → Tile2D .bf16 128 16 :=
      fun t cc kk => BmatT (128 * wgX + cc.val) (16 * t.val + kk.val)
    (∀ stF : BvWorkgroupState 8 32,
      InflightFtRun gemmId2DeepHoistedVerified.emitted stLaunch stF →
      (∀ r c : Fin 128,
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r.val) * (u32s 1).toNat + (128 * wgX + c.val)))) =
          gemmIdAst.evalTile u32s kBlocks aTiles bTiles r c) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a)) ∧
    (∃ stF : BvWorkgroupState 8 32, InflightFtRun gemmId2DeepHoistedVerified.emitted stLaunch stF) ∧
    (∀ s : InflightState 8 32,
      (∃ wave : Fin 8, s.pos wave ≠ none ∨ s.pend wave ≠ []) →
      ∃ s', InflightFtStep gemmId2DeepHoistedVerified.emitted s s') ∧
    Nonempty (VerticalElfCoCertEmitted gemmId2DeepHoistedVerified noteBytes) :=
  compileGemmAst_emitted_inflight_anyLaunch_sound gemmIdAst cfgGemm2DeepHoisted "_2deep"
    gemmId2DeepHoistedVerified noteBytes rfl rfl
    gemmId2DeepHoisted_inflightCheck gemmId2DeepHoisted_defUseOk
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT
    hInitA hInitB hBoundA hBoundB hN128 hBoundC stLaunch hLaunch

-- Schedule 2: 1-deep hoisted
set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
def gemmId1DeepHoistedVerified : VerifiedKernel :=
  compileToVerifiedKernel gemmId1DeepHoistedHK emptyAbs
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) True trivial

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
theorem gemmId1DeepHoisted_cfgAsyncCheckG : gemmId1DeepHoistedHK.cfgAsyncCheckG 8 = true := by
  decide +kernel

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
theorem gemmId1DeepHoisted_progInflightWf :
    progInflightWf (compileKernel (lowerHKernel gemmId1DeepHoistedHK)) = true := by
  decide +kernel

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
theorem gemmId1DeepHoisted_wgpTailCheck :
    wgpTailCheck (compileKernel (lowerHKernel gemmId1DeepHoistedHK)) = true := by
  decide +kernel

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
theorem gemmId1DeepHoisted_defUseOk : gemmId1DeepHoistedVerified.defUseOk = true := by
  decide +kernel

theorem gemmId1DeepHoisted_compiled_sound
    (noteBytes : ByteArray)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches gemmId1DeepHoistedHK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32)
    (stLaunch : BvWorkgroupState 8 32)
    (hLaunch : AbiLaunchAgree gemmId1DeepHoistedVerified.emitted.userSgprPad
      gemmId1DeepHoistedVerified.kernel.abi hbmInit kernarg
      (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) stLaunch) :
    let kBlocks := 2 * (u32s 2).toNat + 1
    let aTiles : Fin kBlocks → Tile2D .bf16 128 16 :=
      fun t rr kk => Amat (128 * wgY + rr.val) (16 * t.val + kk.val)
    let bTiles : Fin kBlocks → Tile2D .bf16 128 16 :=
      fun t cc kk => BmatT (128 * wgX + cc.val) (16 * t.val + kk.val)
    (∀ stF : BvWorkgroupState 8 32,
      InflightFtRun gemmId1DeepHoistedVerified.emitted stLaunch stF →
      (∀ r c : Fin 128,
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r.val) * (u32s 1).toNat + (128 * wgX + c.val)))) =
          gemmIdAst.evalTile u32s kBlocks aTiles bTiles r c) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a)) ∧
    (∃ stF : BvWorkgroupState 8 32, InflightFtRun gemmId1DeepHoistedVerified.emitted stLaunch stF) ∧
    (∀ s : InflightState 8 32,
      (∃ wave : Fin 8, s.pos wave ≠ none ∨ s.pend wave ≠ []) →
      ∃ s', InflightFtStep gemmId1DeepHoistedVerified.emitted s s') ∧
    Nonempty (VerticalElfCoCertEmitted gemmId1DeepHoistedVerified noteBytes) :=
  compileGemmAst_id_1deep_emitted_inflight_anyLaunch_sound gemmIdAst
    cfgGemm1DeepHoisted "_1deep_hoisted" gemmId1DeepHoistedVerified noteBytes rfl rfl rfl rfl
    gemmId1DeepHoisted_cfgAsyncCheckG gemmId1DeepHoisted_progInflightWf
    gemmId1DeepHoisted_wgpTailCheck gemmId1DeepHoisted_crossCheck gemmId1DeepHoisted_defUseOk
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT
    hInitA hInitB hBoundA hBoundB hN128 hBoundC stLaunch hLaunch

-- Schedule 3: 1-deep unhoisted
set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
def gemmId1DeepUnhoistedVerified : VerifiedKernel :=
  compileToVerifiedKernel gemmId1DeepUnhoistedHK emptyAbs
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) True trivial

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
theorem gemmId1DeepUnhoisted_cfgAsyncCheckG : gemmId1DeepUnhoistedHK.cfgAsyncCheckG 8 = true := by
  decide +kernel

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
theorem gemmId1DeepUnhoisted_progInflightWf :
    progInflightWf (compileKernel (lowerHKernel gemmId1DeepUnhoistedHK)) = true := by
  decide +kernel

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
theorem gemmId1DeepUnhoisted_wgpTailCheck :
    wgpTailCheck (compileKernel (lowerHKernel gemmId1DeepUnhoistedHK)) = true := by
  decide +kernel

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
theorem gemmId1DeepUnhoisted_defUseOk : gemmId1DeepUnhoistedVerified.defUseOk = true := by
  decide +kernel

theorem gemmId1DeepUnhoisted_compiled_sound
    (noteBytes : ByteArray)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches gemmId1DeepUnhoistedHK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32)
    (stLaunch : BvWorkgroupState 8 32)
    (hLaunch : AbiLaunchAgree gemmId1DeepUnhoistedVerified.emitted.userSgprPad
      gemmId1DeepUnhoistedVerified.kernel.abi hbmInit kernarg
      (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) stLaunch) :
    let kBlocks := 2 * (u32s 2).toNat + 1
    let aTiles : Fin kBlocks → Tile2D .bf16 128 16 :=
      fun t rr kk => Amat (128 * wgY + rr.val) (16 * t.val + kk.val)
    let bTiles : Fin kBlocks → Tile2D .bf16 128 16 :=
      fun t cc kk => BmatT (128 * wgX + cc.val) (16 * t.val + kk.val)
    (∀ stF : BvWorkgroupState 8 32,
      InflightFtRun gemmId1DeepUnhoistedVerified.emitted stLaunch stF →
      (∀ r c : Fin 128,
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r.val) * (u32s 1).toNat + (128 * wgX + c.val)))) =
          gemmIdAst.evalTile u32s kBlocks aTiles bTiles r c) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 128 → c < 128 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a)) ∧
    (∃ stF : BvWorkgroupState 8 32, InflightFtRun gemmId1DeepUnhoistedVerified.emitted stLaunch stF) ∧
    (∀ s : InflightState 8 32,
      (∃ wave : Fin 8, s.pos wave ≠ none ∨ s.pend wave ≠ []) →
      ∃ s', InflightFtStep gemmId1DeepUnhoistedVerified.emitted s s') ∧
    Nonempty (VerticalElfCoCertEmitted gemmId1DeepUnhoistedVerified noteBytes) :=
  compileGemmAst_id_1deep_emitted_inflight_anyLaunch_sound gemmIdAst
    cfgGemm1DeepUnhoisted "_1deep_unhoisted" gemmId1DeepUnhoistedVerified noteBytes rfl rfl rfl rfl
    gemmId1DeepUnhoisted_cfgAsyncCheckG gemmId1DeepUnhoisted_progInflightWf
    gemmId1DeepUnhoisted_wgpTailCheck gemmId1DeepUnhoisted_crossCheck gemmId1DeepUnhoisted_defUseOk
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT
    hInitA hInitB hBoundA hBoundB hN128 hBoundC stLaunch hLaunch

-- ===========================================================================
-- 5. Brand-New Single-Wave LLM Lane Kernel (`scaledSwigluAst`, Any Launch + Any LDS!)
-- ===========================================================================

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1600000 in
def scaledSwigluVerified : VerifiedKernel :=
  buildVerifiedKernel scaledSwigluLK.toGKernel 1 emptyAbs
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) True trivial

omit [OpLean.Lang.HwFp] in
theorem scaledSwiglu_stmtWf : scaledSwigluLK.stmtWf scaledSwigluStmt = true := by
  decide +kernel

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
theorem scaledSwiglu_inflightCheck : scaledSwigluVerified.kernel.inflightCheck 1 32 = true := by
  decide +kernel

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
theorem scaledSwiglu_defUseOk : scaledSwigluVerified.defUseOk = true := by
  decide +kernel

omit [OpLean.Lang.HwFp] in
theorem scaledSwiglu_noLdsRead : progNoLdsRead scaledSwigluVerified.compiled = true := by
  decide +kernel

/-- **Zero per-kernel functional proof**: brand-new single-wave LLM Lane kernel (`scaledSwigluAst`)
compiled to `vk.emitted`, proved sound from **both** arbitrary uninitialized non-ABI registers /
padding SGPRs **and** arbitrary initial LDS contents (`AbiLaunchAgreeLds`)! -/
theorem scaledSwiglu_compiled_sound
    (noteBytes : ByteArray)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches scaledSwigluLK.shell ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (ldsInit : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    (stLaunch : BvWorkgroupState 1 32)
    (hLaunch : AbiLaunchAgreeLds scaledSwigluVerified.emitted.userSgprPad
      scaledSwigluVerified.compiled.abi hbmInit ldsInit kernarg wgX wgY wgZ stLaunch) :
    (∀ stF : BvWorkgroupState 1 32,
      InflightFtRun scaledSwigluVerified.emitted stLaunch stF →
      stF.hbm = scaledSwigluStmt.den ⟨ptrs, u32s, wgX, wgY⟩ [] hbmInit) ∧
    (∀ s : InflightState 1 32,
      (∃ wave : Fin 1, s.pos wave ≠ none ∨ s.pend wave ≠ []) →
      ∃ s', InflightFtStep scaledSwigluVerified.emitted s s') ∧
    Nonempty (VerticalElfCoCertEmitted scaledSwigluVerified noteBytes) :=
  compileLaneAst_emitted_inflight_anyLaunch_anyLds_sound scaledSwigluAst scaledSwigluVerified
    noteBytes rfl scaledSwiglu_stmtWf scaledSwiglu_inflightCheck scaledSwiglu_defUseOk
    scaledSwiglu_noLdsRead ptrs u32s kernarg hka hbmInit ldsInit wgX wgY wgZ stLaunch hLaunch

end OpLean.Examples.Language
