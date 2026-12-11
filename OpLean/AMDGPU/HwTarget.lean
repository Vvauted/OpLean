/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.RegMapLimits

/-!
# Hardware targets: one record per architecture (`OpLean.AMDGPU.HwTarget`)

Single source of truth for the hardware constants that the checkers, gates and lemmas use:
register-file sizes, LDS size, workgroup limits, wave size, and the instruction-encoding ranges
the checks actually rely on (global / SMEM / DS immediate offsets, `ds_swizzle` offset, 16-bit
immediates, `s_branch` reach, `s_waitcnt` counter maxima, inline-constant range).

* `gfx1100` (RDNA3, RX 7900 XT/XTX, wave32 WMMA path),
* `gfx942`  (CDNA3, MI300X, wave64),
* `gfx950`  (CDNA4, MI350X: CDNA3 with 160 KiB LDS; used by the CLI resource checks).

`HwTarget.ofArch` selects the record a `GKernel` is checked against. The compiler emits gfx1100
code for `"gfx1100"` and CDNA3 code for every other target string (the CDNA3 encoder, the CDNA3
`s_nop` checker and `cdna3KernelEmitCheck` apply to every non-gfx1100 target), so `ofArch` maps
every other string to `gfx942`.

The older names (`rdna3MaxSgprs`, `cdna3LdsBytesMax`, …) are kept as abbreviations of the fields.
Every field has a `@[simp]` value lemma (`gfx1100_sgprs : gfx1100.sgprs = 106`), so `simp` turns a
field into its literal and `omega` can use it.

The scoreboard register-class offsets (`sbAgprOffset`, `sbSgprOffset`) are an encoding internal to
the verifier, identical for every target; they are defined here next to the targets with the
facts that they exceed every register file (`sbAgprOffset_ge`, `sbSgprOffset_ge`).
-/

@[expose] public section

namespace OpLean.AMDGPU

/-- Hardware constants of one GPU architecture (see the module docstring). -/
structure HwTarget where
  /-- LLVM target name. -/
  arch : String
  /-- Lanes per wave on the compiled path (32: gfx1100 wave32 WMMA; 64: CDNA wave64). -/
  waveSize : Nat
  /-- Architectural VGPRs addressable by one wave (`v0 … v(vgprs-1)`). -/
  vgprs : Nat
  /-- Architectural AGPRs addressable by one wave (0 on RDNA3). -/
  agprs : Nat
  /-- Addressable SGPRs (`s0 … s(sgprs-1)`; `vcc` etc. are above). -/
  sgprs : Nat
  /-- Combined VGPR + AGPR file per SIMD lane (CDNA unified register file; RDNA3: `vgprs`). -/
  vecRegsPerSimd : Nat
  /-- LDS bytes available to one workgroup. -/
  ldsBytes : Nat
  /-- Maximum threads in one workgroup. -/
  maxWorkgroupThreads : Nat
  /-- Maximum resident waves per SIMD (occupancy limit; not a per-workgroup limit). -/
  maxWavesPerSimd : Nat
  /-- VGPR allocation granule of the kernel descriptor. -/
  vgprGranule : Nat
  /-- Alignment (in registers) of multi-register VGPR / AGPR operand tuples: `1` on RDNA3 (no tuple
  alignment rule), `2` on gfx90a and later CDNA targets, which require 64-bit-aligned register
  tuples (LLVM `GCNSubtarget::needsAlignedVGPRs`, i.e. `hasGFX90AInsts`). -/
  vgprTupleAlign : Nat
  /-- Largest non-negative integer inline constant (`0 … 64`). -/
  inlineConstMax : Nat
  /-- Exclusive bound of the non-negative FLAT / global immediate offset used by the checks
  (13-bit signed field: `0 … 4095`). -/
  globalOffsetLimit : Nat
  /-- Exclusive bound of the non-negative SMEM immediate offset used by the checks (21-bit signed
  field: `0 … 2^20 - 1`). -/
  smemOffsetLimit : Nat
  /-- Exclusive bound of the 16-bit DS immediate offset. -/
  dsOffsetLimit : Nat
  /-- Exclusive bound of the `ds_swizzle_b32` offset accepted by the encoder (bit-mask mode,
  `offset[15] = 0`). -/
  dsSwizzleOffsetLimit : Nat
  /-- Exclusive bound of a 16-bit SOPP / SOPK immediate. -/
  simm16Limit : Nat
  /-- Byte range covered by the signed 16-bit dword offset of `s_branch` / `s_cbranch_*`
  (`2^15` dwords = `2^17` bytes); the encoder accepts programs shorter than this. -/
  branchRangeBytes : Nat
  /-- `s_waitcnt vmcnt` maximum (6 bits). -/
  waitVmMax : Nat
  /-- `s_waitcnt lgkmcnt` maximum (6 bits on gfx11, 4 bits on gfx9). -/
  waitLgkmMax : Nat
  /-- `s_waitcnt expcnt` maximum (3 bits). -/
  waitExpMax : Nat
  /-- `s_waitcnt_vscnt` maximum (6 bits on gfx11; no separate store counter on gfx9). -/
  waitVsMax : Nat
  deriving Repr, DecidableEq, Inhabited

/-- RDNA3 (`gfx1100`), wave32. -/
@[reducible] def gfx1100 : HwTarget where
  arch := "gfx1100"
  waveSize := 32
  vgprs := 256
  agprs := 0
  sgprs := 106
  vecRegsPerSimd := 256
  ldsBytes := 65536
  maxWorkgroupThreads := 1024
  maxWavesPerSimd := 16
  vgprGranule := 8
  vgprTupleAlign := 1
  inlineConstMax := 64
  globalOffsetLimit := 4096
  smemOffsetLimit := 2 ^ 20
  dsOffsetLimit := 65536
  dsSwizzleOffsetLimit := 32768
  simm16Limit := 65536
  branchRangeBytes := 131072
  waitVmMax := 63
  waitLgkmMax := 63
  waitExpMax := 7
  waitVsMax := 63

/-- CDNA3 (`gfx942`, MI300X), wave64. -/
@[reducible] def gfx942 : HwTarget where
  arch := "gfx942"
  waveSize := 64
  vgprs := 256
  agprs := 256
  sgprs := 102
  vecRegsPerSimd := 512
  ldsBytes := 65536
  maxWorkgroupThreads := 1024
  maxWavesPerSimd := 8
  vgprGranule := 8
  vgprTupleAlign := 2
  inlineConstMax := 64
  globalOffsetLimit := 4096
  smemOffsetLimit := 2 ^ 20
  dsOffsetLimit := 65536
  dsSwizzleOffsetLimit := 32768
  simm16Limit := 65536
  branchRangeBytes := 131072
  waitVmMax := 63
  waitLgkmMax := 15
  waitExpMax := 7
  waitVsMax := 0

/-- CDNA4 (`gfx950`, MI350X): CDNA3 with 160 KiB of LDS per workgroup. -/
@[reducible] def gfx950 : HwTarget := { gfx942 with arch := "gfx950", ldsBytes := 163840 }

/-- The record a kernel for target `arch` is checked against: `gfx1100` for `"gfx1100"`, `gfx942`
for every other string (the compiler emits CDNA3 code for every non-gfx1100 target). -/
def HwTarget.ofArch (arch : String) : HwTarget :=
  if arch == "gfx1100" then gfx1100 else gfx942

/-- Highest addressable SGPR index. -/
abbrev HwTarget.maxSgpr (hw : HwTarget) : Nat := hw.sgprs - 1

/-! ## Value lemmas -/

section Values

@[simp] theorem gfx1100_arch : gfx1100.arch = "gfx1100" := rfl
@[simp] theorem gfx1100_waveSize : gfx1100.waveSize = 32 := rfl
@[simp] theorem gfx1100_vgprs : gfx1100.vgprs = 256 := rfl
@[simp] theorem gfx1100_agprs : gfx1100.agprs = 0 := rfl
@[simp] theorem gfx1100_sgprs : gfx1100.sgprs = 106 := rfl
@[simp] theorem gfx1100_vecRegsPerSimd : gfx1100.vecRegsPerSimd = 256 := rfl
@[simp] theorem gfx1100_ldsBytes : gfx1100.ldsBytes = 65536 := rfl
@[simp] theorem gfx1100_maxWorkgroupThreads : gfx1100.maxWorkgroupThreads = 1024 := rfl
@[simp] theorem gfx1100_maxWavesPerSimd : gfx1100.maxWavesPerSimd = 16 := rfl
@[simp] theorem gfx1100_vgprGranule : gfx1100.vgprGranule = 8 := rfl
@[simp] theorem gfx1100_vgprTupleAlign : gfx1100.vgprTupleAlign = 1 := rfl
@[simp] theorem gfx1100_inlineConstMax : gfx1100.inlineConstMax = 64 := rfl
@[simp] theorem gfx1100_globalOffsetLimit : gfx1100.globalOffsetLimit = 4096 := rfl
@[simp] theorem gfx1100_smemOffsetLimit : gfx1100.smemOffsetLimit = 2 ^ 20 := rfl
@[simp] theorem gfx1100_dsOffsetLimit : gfx1100.dsOffsetLimit = 65536 := rfl
@[simp] theorem gfx1100_dsSwizzleOffsetLimit : gfx1100.dsSwizzleOffsetLimit = 32768 := rfl
@[simp] theorem gfx1100_simm16Limit : gfx1100.simm16Limit = 65536 := rfl
@[simp] theorem gfx1100_branchRangeBytes : gfx1100.branchRangeBytes = 131072 := rfl
@[simp] theorem gfx1100_waitVmMax : gfx1100.waitVmMax = 63 := rfl
@[simp] theorem gfx1100_waitLgkmMax : gfx1100.waitLgkmMax = 63 := rfl
@[simp] theorem gfx1100_waitExpMax : gfx1100.waitExpMax = 7 := rfl
@[simp] theorem gfx1100_waitVsMax : gfx1100.waitVsMax = 63 := rfl

@[simp] theorem gfx942_arch : gfx942.arch = "gfx942" := rfl
@[simp] theorem gfx942_waveSize : gfx942.waveSize = 64 := rfl
@[simp] theorem gfx942_vgprs : gfx942.vgprs = 256 := rfl
@[simp] theorem gfx942_agprs : gfx942.agprs = 256 := rfl
@[simp] theorem gfx942_sgprs : gfx942.sgprs = 102 := rfl
@[simp] theorem gfx942_vecRegsPerSimd : gfx942.vecRegsPerSimd = 512 := rfl
@[simp] theorem gfx942_ldsBytes : gfx942.ldsBytes = 65536 := rfl
@[simp] theorem gfx942_maxWorkgroupThreads : gfx942.maxWorkgroupThreads = 1024 := rfl
@[simp] theorem gfx942_maxWavesPerSimd : gfx942.maxWavesPerSimd = 8 := rfl
@[simp] theorem gfx942_vgprGranule : gfx942.vgprGranule = 8 := rfl
@[simp] theorem gfx942_vgprTupleAlign : gfx942.vgprTupleAlign = 2 := rfl
@[simp] theorem gfx942_inlineConstMax : gfx942.inlineConstMax = 64 := rfl
@[simp] theorem gfx942_globalOffsetLimit : gfx942.globalOffsetLimit = 4096 := rfl
@[simp] theorem gfx942_smemOffsetLimit : gfx942.smemOffsetLimit = 2 ^ 20 := rfl
@[simp] theorem gfx942_dsOffsetLimit : gfx942.dsOffsetLimit = 65536 := rfl
@[simp] theorem gfx942_dsSwizzleOffsetLimit : gfx942.dsSwizzleOffsetLimit = 32768 := rfl
@[simp] theorem gfx942_simm16Limit : gfx942.simm16Limit = 65536 := rfl
@[simp] theorem gfx942_branchRangeBytes : gfx942.branchRangeBytes = 131072 := rfl
@[simp] theorem gfx942_waitVmMax : gfx942.waitVmMax = 63 := rfl
@[simp] theorem gfx942_waitLgkmMax : gfx942.waitLgkmMax = 15 := rfl
@[simp] theorem gfx942_waitExpMax : gfx942.waitExpMax = 7 := rfl
@[simp] theorem gfx942_waitVsMax : gfx942.waitVsMax = 0 := rfl

@[simp] theorem gfx950_ldsBytes : gfx950.ldsBytes = 163840 := rfl
@[simp] theorem gfx950_sgprs : gfx950.sgprs = 102 := rfl
@[simp] theorem gfx950_vgprs : gfx950.vgprs = 256 := rfl

@[simp] theorem HwTarget.ofArch_gfx1100 : HwTarget.ofArch "gfx1100" = gfx1100 := by
  simp [HwTarget.ofArch]

theorem HwTarget.ofArch_of_ne {a : String} (h : (a == "gfx1100") = false) :
    HwTarget.ofArch a = gfx942 := by
  simp [HwTarget.ofArch, h]

/-- Every target of `ofArch` has at least the CDNA3 SGPR file, the 256-VGPR file and 64 KiB LDS
(the bounds the target-independent facts below rely on). -/
theorem HwTarget.ofArch_bounds (a : String) :
    102 ≤ (HwTarget.ofArch a).sgprs ∧ (HwTarget.ofArch a).sgprs ≤ 106 ∧
      (HwTarget.ofArch a).vgprs = 256 ∧ (HwTarget.ofArch a).ldsBytes = 65536 ∧
      (HwTarget.ofArch a).inlineConstMax = 64 ∧ (HwTarget.ofArch a).globalOffsetLimit = 4096 ∧
      (HwTarget.ofArch a).smemOffsetLimit = 2 ^ 20 ∧ (HwTarget.ofArch a).dsOffsetLimit = 65536 ∧
      (HwTarget.ofArch a).simm16Limit = 65536 := by
  unfold HwTarget.ofArch; split <;> decide

end Values

/-! ## Scoreboard register-class offsets (target independent) -/

/-- Scoreboard register identifiers: VGPR `v` is `v`, AGPR `a` is `sbAgprOffset + a` (`1000`).
A term macro that elaborates to the literal, so `omega` / `decide` / `simp` proofs about the
encoding see the value (a `def` would be an opaque atom for `omega`). -/
macro "sbAgprOffset" : term => `((1000 : Nat))
/-- Scoreboard register identifiers: SGPR `s` is `sbSgprOffset + s` (`2000`). Term macro, see
`sbAgprOffset`. -/
macro "sbSgprOffset" : term => `((2000 : Nat))

theorem sbAgprOffset_ge : gfx1100.vgprs ≤ sbAgprOffset ∧ gfx942.vgprs ≤ sbAgprOffset := by decide
theorem sbSgprOffset_ge : sbAgprOffset + gfx942.agprs ≤ sbSgprOffset := by decide

end OpLean.AMDGPU
