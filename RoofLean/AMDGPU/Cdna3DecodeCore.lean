/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

/-!
# Zero-Mathlib Verified CDNA3 Bitfield Codecs & Granlund-Montgomery Preconditions

Provides pure Lean 4 hardware decoding and encoding primitives shared between the native `.co`
decoder, official-XML CDNA3 ELF64 emitter (`AmdgpuCoEmitter`), and verified optimizer:
* `extractBitRanges` / `insertBitRanges`: dual LSB-first bitfield codecs over 64-bit instructions.
* `decodeWaitcntSimm16` / `encodeWaitcntSimm16`: exact CDNA3 `s_waitcnt` `SIMM16` codecs with
  verified round-trip theorems (`decodeWaitcntSimm16_encode`).
* `decodeBranchTarget` / `encodeBranchSimm16`: exact PC-relative signed 16-bit branch target
  codecs with verified forward/backward round-trip theorems.
* `checkGranlundMontgomeryBool`: decidable precondition checker matching `ConstantOpt` & `Cdna3`.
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

/-- Insert an integer value into ordered `(bitOffset, bitCount)` slices of a 64-bit word (LSB-first). -/
def insertBitRanges (base : UInt64) (ranges : List (Nat × Nat)) (val : Nat) : UInt64 :=
  let res := ranges.foldl
    (fun (acc : Nat × Nat) (rng : Nat × Nat) =>
      let word := acc.1
      let shift := acc.2
      let bitOff := rng.1
      let bitCnt := rng.2
      let mask := (1 <<< bitCnt) - 1
      let cleared := word &&& (Nat.xor (Nat.pow 2 64 - 1) (mask <<< bitOff))
      let slice := (val >>> shift) &&& mask
      (cleared ||| (slice <<< bitOff), shift + bitCnt))
    (base.toNat, 0)
  UInt64.ofNat res.1

/-- Decode CDNA3 `s_waitcnt` 16-bit immediate into `(vmcnt, lgkmcnt, expcnt)` (`65535` = ignore). -/
def decodeWaitcntSimm16 (simm16 : Nat) : Nat × Nat × Nat :=
  let vm := (simm16 &&& 0xF) ||| (((simm16 >>> 14) &&& 0x3) <<< 4)
  let exp := (simm16 >>> 4) &&& 0x7
  let lgkm := (simm16 >>> 8) &&& 0xF
  (if vm == 63 then 65535 else vm, if lgkm == 15 then 65535 else lgkm, exp)

/-- Encode `(vmcnt, lgkmcnt, expcnt)` (`≥63` / `≥15` / `≥7` = max/ignore sentinel) into CDNA3 `SIMM16`. -/
def encodeWaitcntSimm16 (vm lgkm exp : Nat) : Nat :=
  let vm6 := if vm ≥ 63 then 63 else vm
  let lgkm4 := if lgkm ≥ 15 then 15 else lgkm
  let exp3 := if exp ≥ 7 then 7 else exp
  (vm6 &&& 0xF) ||| (exp3 <<< 4) ||| (lgkm4 <<< 8) ||| (((vm6 >>> 4) &&& 0x3) <<< 14)

/-- Decode CDNA3 PC-relative signed `SIMM16` branch target (`pc + 4 + 4 * sext(simm16Raw)`). -/
def decodeBranchTarget (pc simm16Raw : Nat) : Nat :=
  if simm16Raw < 0x8000 then
    pc + 4 + simm16Raw * 4
  else
    pc + 4 - (65536 - simm16Raw) * 4

/-- Encode CDNA3 PC-relative branch target into raw unsigned 16-bit two's-complement dword offset. -/
def encodeBranchSimm16 (pc target : Nat) : Option Nat :=
  let nextPc := pc + 4
  if target ≥ nextPc then
    let diff := target - nextPc
    if diff % 4 == 0 then
      let dwords := diff / 4
      if dwords < 0x8000 then some dwords else none
    else none
  else
    let diff := nextPc - target
    if diff % 4 == 0 then
      let dwords := diff / 4
      if dwords ≤ 0x8000 then some (65536 - dwords) else none
    else none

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

private theorem pow2_ge_of_le {a b : Nat} (h : a ≤ b) : 2 ^ a ≤ 2 ^ b :=
  Nat.pow_le_pow_right (by omega) h

private theorem testBit15_true : ∀ i < 4, Nat.testBit 15 i = true := by decide
private theorem testBit15_false : ∀ i, 4 ≤ i → Nat.testBit 15 i = false := fun i hi =>
  Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by omega : 15 < 2 ^ 4) (pow2_ge_of_le hi))
private theorem testBit7_true : ∀ i < 3, Nat.testBit 7 i = true := by decide
private theorem testBit7_false : ∀ i, 3 ≤ i → Nat.testBit 7 i = false := fun i hi =>
  Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by omega : 7 < 2 ^ 3) (pow2_ge_of_le hi))
private theorem testBit3_true : ∀ i < 2, Nat.testBit 3 i = true := by decide
private theorem testBit3_false : ∀ i, 2 ≤ i → Nat.testBit 3 i = false := fun i hi =>
  Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by omega : 3 < 2 ^ 2) (pow2_ge_of_le hi))

private theorem encodeWaitcnt_bits (vm lgkm exp : Nat)
    (hvm : vm < 64) (hlgkm : lgkm < 16) (hexp : exp < 8) :
    let w := (vm &&& 0xF) ||| (exp <<< 4) ||| (lgkm <<< 8) ||| (((vm >>> 4) &&& 0x3) <<< 14)
    (w &&& 0xF) ||| (((w >>> 14) &&& 0x3) <<< 4) = vm ∧
    (w >>> 4) &&& 0x7 = exp ∧
    (w >>> 8) &&& 0xF = lgkm := by
  intro w
  have hexp_hi : ∀ j ≥ 3, exp.testBit j = false := fun j hj =>
    Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hexp (pow2_ge_of_le hj))
  have hlgkm_hi : ∀ j ≥ 4, lgkm.testBit j = false := fun j hj =>
    Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hlgkm (pow2_ge_of_le hj))
  have hvm_hi : ∀ j ≥ 6, vm.testBit j = false := fun j hj =>
    Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hvm (pow2_ge_of_le hj))
  refine ⟨?_, ?_, ?_⟩
  · apply Nat.eq_of_testBit_eq
    intro i
    simp only [w, Nat.testBit_or, Nat.testBit_and, Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
    rcases i with _ | _ | _ | _ | _ | _ | k
    · simp [testBit15_true 0 (by omega)]
    · simp [testBit15_true 1 (by omega)]
    · simp [testBit15_true 2 (by omega)]
    · simp [testBit15_true 3 (by omega)]
    · simp [testBit15_false 4 (by omega), testBit15_false 14 (by omega),
            testBit3_true 0 (by omega), hexp_hi 10 (by omega), hlgkm_hi 6 (by omega)]
    · simp [testBit15_false 5 (by omega), testBit15_false 15 (by omega),
            testBit3_true 1 (by omega), hexp_hi 11 (by omega), hlgkm_hi 7 (by omega)]
    · have hge4 : k + 6 ≥ 4 := by omega
      simp [hge4, hvm_hi (k + 6) (by omega),
            testBit15_false (k + 6) (by omega), testBit3_false (k + 2) (by omega)]
  · apply Nat.eq_of_testBit_eq
    intro i
    simp only [w, Nat.testBit_or, Nat.testBit_and, Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
    rcases i with _ | _ | _ | k
    · simp [testBit15_false 4 (by omega), testBit7_true 0 (by omega)]
    · simp [testBit15_false 5 (by omega), testBit7_true 1 (by omega)]
    · simp [testBit15_false 6 (by omega), testBit7_true 2 (by omega)]
    · simp [hexp_hi (k + 3) (by omega), testBit7_false (k + 3) (by omega)]
  · apply Nat.eq_of_testBit_eq
    intro i
    simp only [w, Nat.testBit_or, Nat.testBit_and, Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
    rcases i with _ | _ | _ | _ | k
    · simp [testBit15_false 8 (by omega), testBit15_true 0 (by omega), hexp_hi 4 (by omega)]
    · simp [testBit15_false 9 (by omega), testBit15_true 1 (by omega), hexp_hi 5 (by omega)]
    · simp [testBit15_false 10 (by omega), testBit15_true 2 (by omega), hexp_hi 6 (by omega)]
    · simp [testBit15_false 11 (by omega), testBit15_true 3 (by omega), hexp_hi 7 (by omega)]
    · simp [hlgkm_hi (k + 4) (by omega), testBit15_false (k + 4) (by omega)]

/-- Exact `s_waitcnt` codec round-trip for bounded `(vmcnt, lgkmcnt, expcnt)`. -/
theorem decodeWaitcntSimm16_encode (vm lgkm exp : Nat)
    (hvm : vm < 63) (hlgkm : lgkm < 15) (hexp : exp < 8) :
    decodeWaitcntSimm16 (encodeWaitcntSimm16 vm lgkm exp) = (vm, lgkm, exp) := by
  have hvm' : (if vm ≥ 63 then 63 else vm) = vm := by simp [show ¬(vm ≥ 63) by omega]
  have hlg' : (if lgkm ≥ 15 then 15 else lgkm) = lgkm := by simp [show ¬(lgkm ≥ 15) by omega]
  have hexp' : (if exp ≥ 7 then 7 else exp) = exp := by
    by_cases h : exp ≥ 7 <;> simp [h] <;> omega
  unfold decodeWaitcntSimm16 encodeWaitcntSimm16
  rw [hvm', hlg', hexp']
  obtain ⟨h1, h2, h3⟩ := encodeWaitcnt_bits vm lgkm exp (by omega) (by omega) hexp
  dsimp only at h1 h2 h3 ⊢
  rw [h1, h2, h3]
  have hne1 : (vm == 63) = false := beq_false_of_ne (by omega)
  have hne2 : (lgkm == 15) = false := beq_false_of_ne (by omega)
  simp [hne1, hne2]

/-- Exact `s_waitcnt` codec round-trip when waiting only on `vmcnt` (`lgkm ≥ 15` = ignore sentinel). -/
theorem decodeWaitcntSimm16_encode_vmOnly (vm : Nat) (hvm : vm < 63) :
    decodeWaitcntSimm16 (encodeWaitcntSimm16 vm 65535 7) = (vm, 65535, 7) := by
  unfold decodeWaitcntSimm16 encodeWaitcntSimm16
  have hvm' : (if vm ≥ 63 then 63 else vm) = vm := by simp [show ¬(vm ≥ 63) by omega]
  have hlg' : (if 65535 ≥ 15 then 15 else 65535) = 15 := by decide
  have hexp' : (if 7 ≥ 7 then 7 else 7) = 7 := by decide
  rw [hvm', hlg', hexp']
  obtain ⟨h1, h2, h3⟩ := encodeWaitcnt_bits vm 15 7 (by omega) (by omega) (by omega)
  dsimp only at h1 h2 h3 ⊢
  rw [h1, h2, h3]
  have hne1 : (vm == 63) = false := beq_false_of_ne (by omega)
  simp [hne1]

/-- Exact `s_waitcnt` codec round-trip when waiting only on `lgkmcnt` (`vm ≥ 63` = ignore sentinel). -/
theorem decodeWaitcntSimm16_encode_lgkmOnly (lgkm : Nat) (hlgkm : lgkm < 15) :
    decodeWaitcntSimm16 (encodeWaitcntSimm16 65535 lgkm 7) = (65535, lgkm, 7) := by
  unfold decodeWaitcntSimm16 encodeWaitcntSimm16
  have hvm' : (if 65535 ≥ 63 then 63 else 65535) = 63 := by decide
  have hlg' : (if lgkm ≥ 15 then 15 else lgkm) = lgkm := by simp [show ¬(lgkm ≥ 15) by omega]
  have hexp' : (if 7 ≥ 7 then 7 else 7) = 7 := by decide
  rw [hvm', hlg', hexp']
  obtain ⟨h1, h2, h3⟩ := encodeWaitcnt_bits 63 lgkm 7 (by omega) (by omega) (by omega)
  dsimp only at h1 h2 h3 ⊢
  rw [h1, h2, h3]
  have hne2 : (lgkm == 15) = false := beq_false_of_ne (by omega)
  simp [hne2]

/-- Forward PC-relative branch codec round-trip (`pc + 4 ≤ target`). -/
theorem decodeBranchTarget_encode_fwd (pc target raw : Nat)
    (hge : pc + 4 ≤ target) (henc : encodeBranchSimm16 pc target = some raw) :
    decodeBranchTarget pc raw = target := by
  unfold encodeBranchSimm16 at henc
  simp only [hge, ↓reduceIte] at henc
  split at henc
  · rename_i hmod
    split at henc
    · rename_i hlt
      injection henc with hraw
      subst hraw
      unfold decodeBranchTarget
      simp only [hlt, ↓reduceIte]
      have hdvd : (target - (pc + 4)) % 4 = 0 := by simpa using hmod
      omega
    · cases henc
  · cases henc

/-- Backward PC-relative branch codec round-trip (`target < pc + 4`). -/
theorem decodeBranchTarget_encode_bwd (pc target raw : Nat)
    (hlt : target < pc + 4)
    (henc : encodeBranchSimm16 pc target = some raw) :
    decodeBranchTarget pc raw = target := by
  unfold encodeBranchSimm16 at henc
  have hnot : ¬ (target ≥ pc + 4) := by omega
  simp only [hnot, ↓reduceIte] at henc
  split at henc
  · rename_i hmod
    split at henc
    · injection henc with hraw
      subst hraw
      unfold decodeBranchTarget
      have hdvd : (pc + 4 - target) % 4 = 0 := by simpa using hmod
      have hpos : 0 < (pc + 4 - target) / 4 := by omega
      have hnotlt : ¬ (65536 - (pc + 4 - target) / 4 < 0x8000) := by omega
      simp only [hnotlt, ↓reduceIte]
      have hsub : 65536 - (65536 - (pc + 4 - target) / 4) = (pc + 4 - target) / 4 := by omega
      rw [hsub]
      omega
    · cases henc
  · cases henc

end RoofLean.AMDGPU
