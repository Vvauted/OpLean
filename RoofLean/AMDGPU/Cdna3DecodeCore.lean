/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

/-!
# Zero-Mathlib Verified CDNA3 Bitfield Decoding & Granlund-Montgomery Preconditions

Provides pure Lean 4 hardware decoding primitives used directly inside the native `.co` decoder
and verified differential optimizer:
* `extractBitRanges`: little-endian bitfield concatenation across ordered `(bitOffset, bitCount)` ranges.
* `decodeWaitcntSimm16`: exact CDNA3 `s_waitcnt` `SIMM16` encoding decoder returning `(vmcnt, lgkmcnt, expcnt)`.
* `decodeBranchTarget`: exact PC-relative signed 16-bit branch target decoder (`pc + 4 + 4 * sext(simm16)`).
* `checkGranlundMontgomeryBool`: decidable precondition checker matching `ConstantOpt` & `Cdna3` theorems.
-/

@[expose] public section

namespace RoofLean.AMDGPU

/-- Concatenate ordered `(bitOffset, bitCount)` slices of a 64-bit instruction word in LSB-first order. -/
def extractBitRanges (qword : UInt64) (ranges : List (Nat × Nat)) : Nat :=
  let res := ranges.foldl
    (fun (acc : Nat × Nat) (rng : Nat × Nat) =>
      let val := acc.1
      let shift := acc.2
      let bitOff := rng.1
      let bitCnt := rng.2
      let part := (qword.toNat >>> bitOff) &&& ((1 <<< bitCnt) - 1)
      (val ||| (part <<< shift), shift + bitCnt))
    (0, 0)
  res.1

/-- Decode CDNA3 `s_waitcnt` 16-bit immediate into `(vmcnt, lgkmcnt, expcnt)` (`65535` = ignore). -/
def decodeWaitcntSimm16 (simm16 : Nat) : Nat × Nat × Nat :=
  let vm := (simm16 &&& 0xF) ||| (((simm16 >>> 14) &&& 0x3) <<< 4)
  let exp := (simm16 >>> 4) &&& 0x7
  let lgkm := (simm16 >>> 8) &&& 0xF
  (if vm == 63 then 65535 else vm, if lgkm == 15 then 65535 else lgkm, exp)

/-- Decode CDNA3 PC-relative signed `SIMM16` branch target (`pc + 4 + 4 * sext(simm16Raw)`). -/
def decodeBranchTarget (pc simm16Raw : Nat) : Nat :=
  if simm16Raw < 0x8000 then
    pc + 4 + simm16Raw * 4
  else
    pc + 4 - (65536 - simm16Raw) * 4

/-- Decidable check of the Granlund-Montgomery 32-bit unsigned magic-division hypotheses. -/
def checkGranlundMontgomeryBool (d m shift : Nat) : Bool :=
  decide (
    0 < d ∧
    d < 2 ^ 32 ∧
    m < 2 ^ 32 ∧
    2 ^ (32 + shift) ≤ d * m ∧
    (2 ^ 32 - 1) * (d * m - 2 ^ (32 + shift)) < 2 ^ (32 + shift)
  )

theorem decodeWaitcntSimm16_zero :
    decodeWaitcntSimm16 0 = (0, 0, 0) := by
  decide

theorem decodeWaitcntSimm16_vmcnt1_only :
    decodeWaitcntSimm16 0x0f71 = (1, 65535, 7) := by
  decide

theorem decodeWaitcntSimm16_nop :
    decodeWaitcntSimm16 0xcf7f = (65535, 65535, 7) := by
  decide

theorem decodeBranchTarget_backward_loop :
    decodeBranchTarget 0x100 0xfffc = 0xf4 := by
  decide

theorem checkGranlundMontgomeryBool_sound (d m shift : Nat)
    (h : checkGranlundMontgomeryBool d m shift = true) :
    0 < d ∧ d < 2 ^ 32 ∧ m < 2 ^ 32 ∧
      2 ^ (32 + shift) ≤ d * m ∧
      (2 ^ 32 - 1) * (d * m - 2 ^ (32 + shift)) < 2 ^ (32 + shift) := by
  unfold checkGranlundMontgomeryBool at h
  exact of_decide_eq_true h

end RoofLean.AMDGPU
