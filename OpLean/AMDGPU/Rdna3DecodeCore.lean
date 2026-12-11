/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.Cdna3DecodeCore
public import OpLean.AMDGPU.HwTarget

/-!
# Zero-Mathlib Verified AMD RDNA3 (`gfx1100`) Bitfield Codecs & Occupancy

Provides pure Lean 4 hardware parameters and verified codecs for AMD RDNA3 (`gfx1100`, RX 7900 XT)
derived from AMD's official GPUOpen RDNA3 ISA XML specification and LLVM AMDGPU backend metadata:
* `rdna3MachGfx1100`: ELF `e_flags` machine ID (`0x041`).
* `rdna3WavesPerSimd`: exact Wave32/Wave64 VGPR occupancy model (`1536`/`768` physical VGPRs/SIMD,
  granules `24`/`12`, max 16 waves/SIMD, 106 SGPRs, 64KB LDS).
* `decodeWaitcntSimm16Rdna3` / `encodeWaitcntSimm16Rdna3`: exact official-XML RDNA3 `s_waitcnt`
  bitfield codecs (`EXP[0:3]`, `LGKM[4:6]`, `VM[10:6]`) with pure `Nat.testBit` round-trip proofs.
* `decodeWaitcntVscntRdna3` / `encodeWaitcntVscntRdna3`: exact `s_waitcnt_vscnt` (`SIMM16[5:0]`)
  codecs and round-trip theorem.
-/

@[expose] public section

namespace OpLean.AMDGPU

/-! ## RDNA3 (`gfx1100`) Hardware Parameters & Occupancy -/

def rdna3MachGfx1100 : Nat := 0x041
def rdna3NullSgpr : Nat := 124
/-- `gfx1100.sgprs`. -/
def rdna3MaxSgprs : Nat := gfx1100.sgprs
/-- `gfx1100.vgprs`. -/
def rdna3MaxVgprs : Nat := gfx1100.vgprs
/-- `gfx1100.ldsBytes`. -/
def rdna3LdsBytesMax : Nat := gfx1100.ldsBytes
/-- `gfx1100.maxWavesPerSimd`. -/
def rdna3MaxWavesPerSimd : Nat := gfx1100.maxWavesPerSimd

def rdna3TotalVgprsPerSimd (waveSize : Nat) : Nat :=
  if waveSize == 32 then 1536 else 768

def rdna3VgprAllocGranule (waveSize : Nat) : Nat :=
  if waveSize == 32 then 24 else 12

def rdna3VgprEncodingGranule (waveSize : Nat) : Nat :=
  if waveSize == 32 then 8 else 4

/-- Exact RDNA3 (`gfx1100`) SIMD wave occupancy (`1536` physical VGPRs in Wave32, granule `24`, max `16` waves/SIMD). -/
def rdna3WavesPerSimd (vgprs : Nat) (waveSize : Nat := 32) : Nat :=
  if vgprs > rdna3MaxVgprs then 0
  else if vgprs == 0 then rdna3MaxWavesPerSimd
  else
    let gran := rdna3VgprAllocGranule waveSize
    let alloc := ((vgprs + gran - 1) / gran) * gran
    let total := rdna3TotalVgprsPerSimd waveSize
    Nat.min rdna3MaxWavesPerSimd (Nat.max 1 (total / alloc))

theorem rdna3WavesPerSimd_le_96_wave32 (v : Nat) (hv0 : 0 < v) (hv : v ≤ 96) :
    rdna3WavesPerSimd v 32 = 16 := by
  unfold rdna3WavesPerSimd rdna3MaxVgprs rdna3MaxWavesPerSimd
    rdna3VgprAllocGranule rdna3TotalVgprsPerSimd
  simp only [gfx1100_vgprs, gfx1100_maxWavesPerSimd]
  have hnotGt : ¬ (v > 256) := by omega
  have hnotZero : (v == 0) = false := beq_false_of_ne (by omega)
  simp only [hnotGt, hnotZero, Bool.false_eq_true, ↓reduceIte, beq_self_eq_true]
  have halloc_pos : 0 < ((v + 24 - 1) / 24) * 24 := by omega
  have halloc_le : ((v + 24 - 1) / 24) * 24 ≤ 96 := by omega
  have hdiv : 16 ≤ 1536 / (((v + 24 - 1) / 24) * 24) :=
    (Nat.le_div_iff_mul_le halloc_pos).mpr (by omega)
  exact Nat.min_eq_left (Nat.le_trans hdiv (Nat.le_max_right 1 _))

theorem rdna3WavesPerSimd_128_wave32 :
    rdna3WavesPerSimd 128 32 = 10 := by
  decide

theorem rdna3WavesPerSimd_overflow (v waveSize : Nat) (hv : rdna3MaxVgprs < v) :
    rdna3WavesPerSimd v waveSize = 0 := by
  unfold rdna3WavesPerSimd
  have hgt : v > rdna3MaxVgprs := hv
  simp [hgt]

/-! ## Official RDNA3 `s_waitcnt` & `s_waitcnt_vscnt` Bitfield Codecs -/

/-- Decode RDNA3 `s_waitcnt` 16-bit immediate (`EXP[0:3]`, `LGKM[4:6]`, `VM[10:6]`) into
`(vmcnt, lgkmcnt, expcnt)` (`65535` = ignore sentinel). -/
def decodeWaitcntSimm16Rdna3 (simm16 : Nat) : Nat × Nat × Nat :=
  let exp := simm16 &&& 0x7
  let lgkm := (simm16 >>> 4) &&& 0x3F
  let vm := (simm16 >>> 10) &&& 0x3F
  (if vm == 63 then 65535 else vm, if lgkm == 63 then 65535 else lgkm, exp)

/-- Encode `(vmcnt, lgkmcnt, expcnt)` (`≥63` / `≥63` / `≥7` = max/ignore sentinel) into RDNA3 `SIMM16`. -/
def encodeWaitcntSimm16Rdna3 (vm lgkm exp : Nat) : Nat :=
  let vm6 := if vm ≥ 63 then 63 else vm
  let lgkm6 := if lgkm ≥ 63 then 63 else lgkm
  let exp3 := if exp ≥ 7 then 7 else exp
  exp3 ||| (lgkm6 <<< 4) ||| (vm6 <<< 10)

/-- Decode RDNA3 `s_waitcnt_vscnt` 16-bit immediate (`SIMM16[5:0]`). -/
def decodeWaitcntVscntRdna3 (simm16 : Nat) : Nat :=
  simm16 &&& 0x3F

/-- Encode RDNA3 `s_waitcnt_vscnt` count (`≥63` saturates to `63`). -/
def encodeWaitcntVscntRdna3 (vscnt : Nat) : Nat :=
  if vscnt ≥ 63 then 63 else vscnt

theorem decodeWaitcntSimm16Rdna3_zero :
    decodeWaitcntSimm16Rdna3 0 = (0, 0, 0) := by
  decide

theorem decodeWaitcntSimm16Rdna3_nop :
    decodeWaitcntSimm16Rdna3 0xFFF7 = (65535, 65535, 7) := by
  decide

theorem decodeWaitcntSimm16Rdna3_vm0_only :
    decodeWaitcntSimm16Rdna3 0x03F7 = (0, 65535, 7) := by
  decide

theorem decodeWaitcntSimm16Rdna3_lgkm0_only :
    decodeWaitcntSimm16Rdna3 0xFC07 = (65535, 0, 7) := by
  decide

private theorem pow2_ge_of_le_rdna3 {a b : Nat} (h : a ≤ b) : 2 ^ a ≤ 2 ^ b :=
  Nat.pow_le_pow_right (by omega) h

private theorem testBit7_true_rdna3 : ∀ i < 3, Nat.testBit 7 i = true := by decide
private theorem testBit7_false_rdna3 : ∀ i, 3 ≤ i → Nat.testBit 7 i = false := fun i hi =>
  Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by omega : 7 < 2 ^ 3) (pow2_ge_of_le_rdna3 hi))

private theorem testBit63_true_rdna3 : ∀ i < 6, Nat.testBit 63 i = true := by decide
private theorem testBit63_false_rdna3 : ∀ i, 6 ≤ i → Nat.testBit 63 i = false := fun i hi =>
  Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by omega : 63 < 2 ^ 6) (pow2_ge_of_le_rdna3 hi))

private theorem encodeWaitcntRdna3_bits (vm lgkm exp : Nat)
    (hvm : vm < 64) (hlgkm : lgkm < 64) (hexp : exp < 8) :
    let w := exp ||| (lgkm <<< 4) ||| (vm <<< 10)
    (w >>> 10) &&& 0x3F = vm ∧
    (w >>> 4) &&& 0x3F = lgkm ∧
    w &&& 0x7 = exp := by
  intro w
  have hexp_hi : ∀ j ≥ 3, exp.testBit j = false := fun j hj =>
    Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hexp (pow2_ge_of_le_rdna3 hj))
  have hlgkm_hi : ∀ j ≥ 6, lgkm.testBit j = false := fun j hj =>
    Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hlgkm (pow2_ge_of_le_rdna3 hj))
  have hvm_hi : ∀ j ≥ 6, vm.testBit j = false := fun j hj =>
    Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hvm (pow2_ge_of_le_rdna3 hj))
  refine ⟨?_, ?_, ?_⟩
  · apply Nat.eq_of_testBit_eq
    intro i
    simp only [w, Nat.testBit_and, Nat.testBit_shiftRight, Nat.testBit_or, Nat.testBit_shiftLeft]
    rcases i with _ | _ | _ | _ | _ | _ | k
    · simp [testBit63_true_rdna3 0 (by omega), hexp_hi 10 (by omega), hlgkm_hi 6 (by omega)]
    · simp [testBit63_true_rdna3 1 (by omega), hexp_hi 11 (by omega), hlgkm_hi 7 (by omega)]
    · simp [testBit63_true_rdna3 2 (by omega), hexp_hi 12 (by omega), hlgkm_hi 8 (by omega)]
    · simp [testBit63_true_rdna3 3 (by omega), hexp_hi 13 (by omega), hlgkm_hi 9 (by omega)]
    · simp [testBit63_true_rdna3 4 (by omega), hexp_hi 14 (by omega), hlgkm_hi 10 (by omega)]
    · simp [testBit63_true_rdna3 5 (by omega), hexp_hi 15 (by omega), hlgkm_hi 11 (by omega)]
    · simp [hvm_hi (k + 6) (by omega), testBit63_false_rdna3 (k + 6) (by omega)]
  · apply Nat.eq_of_testBit_eq
    intro i
    simp only [w, Nat.testBit_and, Nat.testBit_shiftRight, Nat.testBit_or, Nat.testBit_shiftLeft]
    rcases i with _ | _ | _ | _ | _ | _ | k
    · simp [testBit63_true_rdna3 0 (by omega), hexp_hi 4 (by omega)]
    · simp [testBit63_true_rdna3 1 (by omega), hexp_hi 5 (by omega)]
    · simp [testBit63_true_rdna3 2 (by omega), hexp_hi 6 (by omega)]
    · simp [testBit63_true_rdna3 3 (by omega), hexp_hi 7 (by omega)]
    · simp [testBit63_true_rdna3 4 (by omega), hexp_hi 8 (by omega)]
    · simp [testBit63_true_rdna3 5 (by omega), hexp_hi 9 (by omega)]
    · simp [hlgkm_hi (k + 6) (by omega), testBit63_false_rdna3 (k + 6) (by omega)]
  · apply Nat.eq_of_testBit_eq
    intro i
    simp only [w, Nat.testBit_and, Nat.testBit_or, Nat.testBit_shiftLeft]
    rcases i with _ | _ | _ | k
    · simp [testBit7_true_rdna3 0 (by omega)]
    · simp [testBit7_true_rdna3 1 (by omega)]
    · simp [testBit7_true_rdna3 2 (by omega)]
    · simp [hexp_hi (k + 3) (by omega), testBit7_false_rdna3 (k + 3) (by omega)]

/-- Exact RDNA3 `s_waitcnt` codec round-trip for bounded `(vmcnt, lgkmcnt, expcnt)`. -/
theorem decodeWaitcntSimm16Rdna3_encode (vm lgkm exp : Nat)
    (hvm : vm < 63) (hlgkm : lgkm < 63) (hexp : exp < 8) :
    decodeWaitcntSimm16Rdna3 (encodeWaitcntSimm16Rdna3 vm lgkm exp) = (vm, lgkm, exp) := by
  have hvm' : (if vm ≥ 63 then 63 else vm) = vm := by simp [show ¬(vm ≥ 63) by omega]
  have hlg' : (if lgkm ≥ 63 then 63 else lgkm) = lgkm := by simp [show ¬(lgkm ≥ 63) by omega]
  have hexp' : (if exp ≥ 7 then 7 else exp) = exp := by
    by_cases h : exp ≥ 7 <;> simp [h] <;> omega
  unfold decodeWaitcntSimm16Rdna3 encodeWaitcntSimm16Rdna3
  rw [hvm', hlg', hexp']
  obtain ⟨h1, h2, h3⟩ := encodeWaitcntRdna3_bits vm lgkm exp (by omega) (by omega) hexp
  dsimp only at h1 h2 h3 ⊢
  rw [h1, h2, h3]
  have hne1 : (vm == 63) = false := beq_false_of_ne (by omega)
  have hne2 : (lgkm == 63) = false := beq_false_of_ne (by omega)
  simp [hne1, hne2]

/-- Exact RDNA3 `s_waitcnt` codec round-trip when waiting only on `vmcnt` (`lgkm ≥ 63` sentinel). -/
theorem decodeWaitcntSimm16Rdna3_encode_vmOnly (vm : Nat) (hvm : vm < 63) :
    decodeWaitcntSimm16Rdna3 (encodeWaitcntSimm16Rdna3 vm 65535 7) = (vm, 65535, 7) := by
  unfold decodeWaitcntSimm16Rdna3 encodeWaitcntSimm16Rdna3
  have hvm' : (if vm ≥ 63 then 63 else vm) = vm := by simp [show ¬(vm ≥ 63) by omega]
  have hlg' : (if 65535 ≥ 63 then 63 else 65535) = 63 := by decide
  have hexp' : (if 7 ≥ 7 then 7 else 7) = 7 := by decide
  rw [hvm', hlg', hexp']
  obtain ⟨h1, h2, h3⟩ := encodeWaitcntRdna3_bits vm 63 7 (by omega) (by omega) (by omega)
  dsimp only at h1 h2 h3 ⊢
  rw [h1, h2, h3]
  have hne1 : (vm == 63) = false := beq_false_of_ne (by omega)
  simp [hne1]

/-- Exact RDNA3 `s_waitcnt` codec round-trip when waiting only on `lgkmcnt` (`vm ≥ 63` sentinel). -/
theorem decodeWaitcntSimm16Rdna3_encode_lgkmOnly (lgkm : Nat) (hlgkm : lgkm < 63) :
    decodeWaitcntSimm16Rdna3 (encodeWaitcntSimm16Rdna3 65535 lgkm 7) = (65535, lgkm, 7) := by
  unfold decodeWaitcntSimm16Rdna3 encodeWaitcntSimm16Rdna3
  have hvm' : (if 65535 ≥ 63 then 63 else 65535) = 63 := by decide
  have hlg' : (if lgkm ≥ 63 then 63 else lgkm) = lgkm := by simp [show ¬(lgkm ≥ 63) by omega]
  have hexp' : (if 7 ≥ 7 then 7 else 7) = 7 := by decide
  rw [hvm', hlg', hexp']
  obtain ⟨h1, h2, h3⟩ := encodeWaitcntRdna3_bits 63 lgkm 7 (by omega) (by omega) (by omega)
  dsimp only at h1 h2 h3 ⊢
  rw [h1, h2, h3]
  have hne2 : (lgkm == 63) = false := beq_false_of_ne (by omega)
  simp [hne2]

/-- Exact RDNA3 `s_waitcnt_vscnt` codec round-trip for bounded `vscnt < 64`. -/
theorem decodeWaitcntVscntRdna3_encode (vscnt : Nat) (hv : vscnt < 64) :
    decodeWaitcntVscntRdna3 (encodeWaitcntVscntRdna3 vscnt) = vscnt := by
  unfold decodeWaitcntVscntRdna3 encodeWaitcntVscntRdna3
  by_cases h63 : vscnt ≥ 63
  · have hv63 : vscnt = 63 := by omega
    subst hv63
    decide
  · have hnot : ¬ (vscnt ≥ 63) := h63
    simp only [hnot, ↓reduceIte]
    have hv_hi : ∀ j ≥ 6, vscnt.testBit j = false := fun j hj =>
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hv (pow2_ge_of_le_rdna3 hj))
    apply Nat.eq_of_testBit_eq
    intro i
    simp only [Nat.testBit_and]
    rcases i with _ | _ | _ | _ | _ | _ | k
    · simp [testBit63_true_rdna3 0 (by omega)]
    · simp [testBit63_true_rdna3 1 (by omega)]
    · simp [testBit63_true_rdna3 2 (by omega)]
    · simp [testBit63_true_rdna3 3 (by omega)]
    · simp [testBit63_true_rdna3 4 (by omega)]
    · simp [testBit63_true_rdna3 5 (by omega)]
    · simp [hv_hi (k + 6) (by omega), testBit63_false_rdna3 (k + 6) (by omega)]

end OpLean.AMDGPU
