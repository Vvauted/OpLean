/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.AMDGPU.EncodeSound
public import RoofLean.Lang.CompileCore

/-!
# Zero-Mathlib Formal AMDHSA Kernel Descriptor & RSRC Bitfield Codec (`ElfDescriptorSound`)

Machine-checked Lean 4 verification closing the ELF `.rodata` descriptor (`amdhsa_kernel_descriptor_t`)
and RSRC1/RSRC2/KERNEL_CODE_PROPERTIES bitfield packing trust gap for both RDNA3 (`gfx1100`) and
CDNA3 (`gfx942`):
* Exact pure pack/unpack codecs (`packRsrc1Rdna3`, `packRsrc1Cdna3`, `packRsrc2`,
  `packKernelProps`, `packKernelDescriptor` / `unpackKernelDescriptor`).
* Pure `Nat.testBit` round-trip theorems (`decodeRsrc1Rdna3_pack`, `decodeRsrc2_pack`,
  `decodeKernelProps_pack`).
* 64-byte binary layout round-trip theorem (`unpackKernelDescriptor_packKernelDescriptor`).
-/

@[expose] public section

namespace RoofLean.AMDGPU

open RoofLean.Lang

private theorem pow2_le_of_le_ed {a b : Nat} (h : a ≤ b) : 2 ^ a ≤ 2 ^ b :=
  Nat.pow_le_pow_right (by omega) h

private theorem testBit_lt_of_lt_pow2 {x n k : Nat} (hx : x < 2 ^ n) (hk : n ≤ k) :
    x.testBit k = false :=
  Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hx (pow2_le_of_le_ed hk))

private theorem u8_val_of_and_ff (x : Nat) : (UInt8.ofNat (x &&& 0xFF)).toNat = x &&& 0xFF := by
  have hle : x &&& 0xFF ≤ 0xFF := Nat.and_le_right
  change (x &&& 0xFF) % 2 ^ 8 = x &&& 0xFF
  exact Nat.mod_eq_of_lt (by omega)

-- ---------------------------------------------------------------------------
-- Exact Bitfield Codecs for RSRC1 / RSRC2 / KERNEL_CODE_PROPERTIES / RSRC3
-- ---------------------------------------------------------------------------

/-- RDNA3 (`gfx1100`) `COMPUTE_PGM_RSRC1` packing (bits `[5:0]` encode VGPR granule). -/
@[inline] def packRsrc1Rdna3 (vgprCount wavefrontSize : Nat) : Nat :=
  let granule := rdna3VgprEncodingGranule wavefrontSize
  let rsrc1Vec := if vgprCount == 0 then 0 else ((vgprCount - 1) / granule) &&& 0x3F
  rsrc1Vec ||| 0x60AF0000

@[inline] def decodeRsrc1Rdna3VgprGranule (rsrc1 : Nat) : Nat :=
  rsrc1 &&& 0x3F

/-- CDNA3 (`gfx942`) `COMPUTE_PGM_RSRC1` & `COMPUTE_PGM_RSRC3` packing. -/
@[inline] def packRsrc3Cdna3 (vgprCount : Nat) : Nat :=
  let accumAligned := if vgprCount == 0 then 4 else ((vgprCount + 3) / 4) * 4
  if accumAligned == 0 then 0 else (accumAligned / 4) - 1

@[inline] def packRsrc1Cdna3 (vgprCount agprCount sgprCount : Nat) : Nat :=
  let accumAligned := if vgprCount == 0 then 4 else ((vgprCount + 3) / 4) * 4
  let minTotalVec :=
    if agprCount > 0 then max (vgprCount + agprCount) (accumAligned + agprCount)
    else vgprCount
  let totalVecAligned :=
    if minTotalVec == 0 then 8 else ((minTotalVec + 7) / 8) * 8
  let sgprAligned :=
    if sgprCount == 0 then 8 else ((sgprCount + 7) / 8) * 8
  let r1v := if totalVecAligned == 0 then 0 else (totalVecAligned / 8) - 1
  let r1s := if sgprAligned == 0 then 0 else ((sgprAligned / 8) - 1) &&& 0xF
  (r1v &&& 0x3F) ||| (r1s <<< 6) ||| 0x000C0000

/-- Unified `COMPUTE_PGM_RSRC2` bitfield packing for AMDHSA CP microcode. -/
@[inline] def packRsrc2 (abi : GAbiConfig) : Nat :=
  let userSgprCnt := if !abi.args.isEmpty then 2 else 0
  (userSgprCnt <<< 1) |||
  (if abi.enableWgIdX then 0x80 else 0) |||
  (if abi.enableWgIdY then 0x100 else 0) |||
  (if abi.enableWgIdZ then 0x200 else 0) |||
  ((abi.vgprWorkitemIdMode &&& 0x3) <<< 11)

@[inline] def decodeRsrc2UserSgprs (rsrc2 : Nat) : Nat := (rsrc2 >>> 1) &&& 0x1F
@[inline] def decodeRsrc2WgIdX (rsrc2 : Nat) : Bool := (rsrc2 &&& 0x80) != 0
@[inline] def decodeRsrc2WgIdY (rsrc2 : Nat) : Bool := (rsrc2 &&& 0x100) != 0
@[inline] def decodeRsrc2WgIdZ (rsrc2 : Nat) : Bool := (rsrc2 &&& 0x200) != 0
@[inline] def decodeRsrc2WiMode (rsrc2 : Nat) : Nat := (rsrc2 >>> 11) &&& 0x3

/-- Unified 16-bit `KERNEL_CODE_PROPERTIES` bitfield packing (`0x0008`=kernarg, `0x0400`=Wave32). -/
@[inline] def packKernelProps (arch : String) (hasKernargs : Bool) (wavefrontSize : Nat) : Nat :=
  if arch == "gfx1100" then
    (if hasKernargs then 0x0008 else 0) ||| (if wavefrontSize == 32 then 0x0400 else 0)
  else
    if hasKernargs then 0x0008 else 0

@[inline] def decodeKernelPropsKernarg (props : Nat) : Bool := (props &&& 0x0008) != 0
@[inline] def decodeKernelPropsWave32 (props : Nat) : Bool := (props &&& 0x0400) != 0

@[inline] def packRsrc3For (prog : Cdna3Program) : Nat :=
  if prog.arch == "gfx1100" then 0 else packRsrc3Cdna3 prog.vgprCount

@[inline] def packRsrc1For (prog : Cdna3Program) : Nat :=
  if prog.arch == "gfx1100" then packRsrc1Rdna3 prog.vgprCount prog.wavefrontSize
  else packRsrc1Cdna3 prog.vgprCount prog.agprCount prog.sgprCount

@[inline] def packKernelPropsFor (prog : Cdna3Program) : Nat :=
  packKernelProps prog.arch (!prog.abi.args.isEmpty) prog.wavefrontSize

/-- Disjointness & exact recovery of RDNA3 VGPR granule field from `COMPUTE_PGM_RSRC1`. -/
theorem decodeRsrc1Rdna3_pack (vgprCount wavefrontSize : Nat)
    (hvg : vgprCount ≤ 256) (hwf : wavefrontSize = 32 ∨ wavefrontSize = 64) :
    decodeRsrc1Rdna3VgprGranule (packRsrc1Rdna3 vgprCount wavefrontSize) =
      if vgprCount == 0 then 0 else (vgprCount - 1) / rdna3VgprEncodingGranule wavefrontSize := by
  unfold decodeRsrc1Rdna3VgprGranule packRsrc1Rdna3
  dsimp only
  by_cases hv : (vgprCount == 0) = true
  · simp [hv]
  · have hbf : (vgprCount == 0) = false := Bool.eq_false_iff.mpr hv
    rw [hbf]
    simp only [Bool.false_eq_true, ↓reduceIte]
    have hlt : (vgprCount - 1) / rdna3VgprEncodingGranule wavefrontSize < 64 := by
      rcases hwf with rfl | rfl <;> simp [rdna3VgprEncodingGranule] <;> omega
    have hmod : ((vgprCount - 1) / rdna3VgprEncodingGranule wavefrontSize) &&& 0x3F =
        (vgprCount - 1) / rdna3VgprEncodingGranule wavefrontSize := by
      apply Nat.eq_of_testBit_eq; intro i
      rw [Nat.testBit_and, show (0x3F : Nat) = 2 ^ 6 - 1 from rfl, testBit_pow2_sub_one]
      by_cases hi : i < 6
      · simp only [hi, decide_true, Bool.and_true]
      · rw [decide_eq_false hi, Bool.and_false]
        exact (testBit_lt_of_lt_pow2 hlt (by omega : 6 ≤ i)).symm
    have hmask : ((((vgprCount - 1) / rdna3VgprEncodingGranule wavefrontSize) &&& 0x3F) ||| 0x60AF0000) &&& 0x3F =
        ((vgprCount - 1) / rdna3VgprEncodingGranule wavefrontSize) &&& 0x3F := by
      apply Nat.eq_of_testBit_eq; intro i
      rw [Nat.testBit_and, Nat.testBit_or, Nat.testBit_and]
      by_cases hi : i < 6
      · have hconst : (0x60AF0000 : Nat).testBit i = false := by
          rcases (by omega : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5) with
            rfl | rfl | rfl | rfl | rfl | rfl <;> decide
        have hm : (0x3F : Nat).testBit i = true := by
          rw [show (0x3F : Nat) = 2 ^ 6 - 1 from rfl, testBit_pow2_sub_one]
          exact decide_eq_true hi
        simp [hconst, hm]
      · have hm : (0x3F : Nat).testBit i = false := by
          rw [show (0x3F : Nat) = 2 ^ 6 - 1 from rfl, testBit_pow2_sub_one]
          exact decide_eq_false hi
        simp only [hm, Bool.and_false]
    rw [hmask, hmod]

private theorem decodeRsrc2_pack_aux (hasKa wx wy wz : Bool) (wi : Nat) (hwi : wi ≤ 2) :
    let uCnt := if hasKa then 2 else 0
    let r2 := (uCnt <<< 1) ||| (if wx then 0x80 else 0) ||| (if wy then 0x100 else 0) |||
      (if wz then 0x200 else 0) ||| ((wi &&& 0x3) <<< 11)
    decodeRsrc2UserSgprs r2 = uCnt ∧
    decodeRsrc2WgIdX r2 = wx ∧
    decodeRsrc2WgIdY r2 = wy ∧
    decodeRsrc2WgIdZ r2 = wz ∧
    decodeRsrc2WiMode r2 = wi := by
  dsimp only
  cases hasKa <;> cases wx <;> cases wy <;> cases wz <;>
  rcases (by omega : wi = 0 ∨ wi = 1 ∨ wi = 2) with rfl | rfl | rfl <;>
  simp [decodeRsrc2UserSgprs, decodeRsrc2WgIdX, decodeRsrc2WgIdY, decodeRsrc2WgIdZ,
        decodeRsrc2WiMode] <;> decide

/-- Exact bitfield round-trip for ALL 5 packed subfields of `COMPUTE_PGM_RSRC2`. -/
theorem decodeRsrc2_pack (abi : GAbiConfig) (hwi : abi.vgprWorkitemIdMode ≤ 2) :
    decodeRsrc2UserSgprs (packRsrc2 abi) = (if !abi.args.isEmpty then 2 else 0) ∧
    decodeRsrc2WgIdX (packRsrc2 abi) = abi.enableWgIdX ∧
    decodeRsrc2WgIdY (packRsrc2 abi) = abi.enableWgIdY ∧
    decodeRsrc2WgIdZ (packRsrc2 abi) = abi.enableWgIdZ ∧
    decodeRsrc2WiMode (packRsrc2 abi) = abi.vgprWorkitemIdMode := by
  simpa [packRsrc2] using
    decodeRsrc2_pack_aux (!abi.args.isEmpty) abi.enableWgIdX abi.enableWgIdY
      abi.enableWgIdZ abi.vgprWorkitemIdMode hwi

/-- Exact bitfield round-trip for `KERNEL_CODE_PROPERTIES` (`kernarg_ptr` & `wave32` bits). -/
theorem decodeKernelProps_pack (arch : String) (hasKa : Bool) (wf : Nat) (hwf : wf = 32 ∨ wf = 64) :
    decodeKernelPropsKernarg (packKernelProps arch hasKa wf) = hasKa ∧
    decodeKernelPropsWave32 (packKernelProps arch hasKa wf) = (arch == "gfx1100" && wf == 32) := by
  by_cases ha : (arch == "gfx1100") = true <;>
  cases hasKa <;>
  rcases hwf with rfl | rfl <;>
  simp [decodeKernelPropsKernarg, decodeKernelPropsWave32, packKernelProps, ha] <;> decide

-- ---------------------------------------------------------------------------
-- 64-Byte `amdhsa_kernel_descriptor_t` Pack / Unpack Codec & Round-Trip
-- ---------------------------------------------------------------------------

/-- Unpacked hardware fields of the 64-byte AMDHSA ELF `.rodata` kernel descriptor. -/
structure UnpackedKernelDescriptor where
  ldsBytes : Nat
  scratchBytes : Nat
  kernargBytes : Nat
  kdDelta : Int
  rsrc3 : Nat
  rsrc1 : Nat
  rsrc2 : Nat
  kernelProps : Nat
  deriving Repr, DecidableEq, Inhabited

@[inline] def u8ByteLE (x idx : Nat) : UInt8 :=
  UInt8.ofNat ((x >>> (8 * idx)) &&& 0xFF)

/-- Pack a complete 64-byte `amdhsa_kernel_descriptor_t` matching ROCr/ROCm ABI verbatim. -/
def packKernelDescriptor (prog : Cdna3Program) (kdDelta : Int) : ByteArray :=
  let lds := prog.ldsBytes
  let scr := prog.scratchBytes
  let karg := prog.abi.kernargBytes
  let kdU64 : Nat := if kdDelta ≥ 0 then kdDelta.toNat else (1 <<< 64) - (-kdDelta).toNat
  let r3 := packRsrc3For prog
  let r1 := packRsrc1For prog
  let r2 := packRsrc2 prog.abi
  let kp := packKernelPropsFor prog
  ByteArray.mk #[
    -- 0..3: group_segment_fixed_size
    u8ByteLE lds 0, u8ByteLE lds 1, u8ByteLE lds 2, u8ByteLE lds 3,
    -- 4..7: private_segment_fixed_size
    u8ByteLE scr 0, u8ByteLE scr 1, u8ByteLE scr 2, u8ByteLE scr 3,
    -- 8..11: kernarg_size
    u8ByteLE karg 0, u8ByteLE karg 1, u8ByteLE karg 2, u8ByteLE karg 3,
    -- 12..15: reserved0
    0, 0, 0, 0,
    -- 16..23: kernel_code_entry_byte_offset (signed int64)
    u8ByteLE kdU64 0, u8ByteLE kdU64 1, u8ByteLE kdU64 2, u8ByteLE kdU64 3,
    u8ByteLE kdU64 4, u8ByteLE kdU64 5, u8ByteLE kdU64 6, u8ByteLE kdU64 7,
    -- 24..43: reserved1[20]
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    -- 44..47: compute_pgm_rsrc3
    u8ByteLE r3 0, u8ByteLE r3 1, u8ByteLE r3 2, u8ByteLE r3 3,
    -- 48..51: compute_pgm_rsrc1
    u8ByteLE r1 0, u8ByteLE r1 1, u8ByteLE r1 2, u8ByteLE r1 3,
    -- 52..55: compute_pgm_rsrc2
    u8ByteLE r2 0, u8ByteLE r2 1, u8ByteLE r2 2, u8ByteLE r2 3,
    -- 56..57: kernel_code_properties
    u8ByteLE kp 0, u8ByteLE kp 1,
    -- 58..63: reserved2[6]
    0, 0, 0, 0, 0, 0
  ]

theorem packKernelDescriptor_size (prog : Cdna3Program) (kdDelta : Int) :
    (packKernelDescriptor prog kdDelta).size = 64 := rfl

@[inline] def rdU16LE (bs : ByteArray) (off : Nat) : Nat :=
  (bs.get! off).toNat ||| ((bs.get! (off + 1)).toNat <<< 8)

@[inline] def rdU32LE (bs : ByteArray) (off : Nat) : Nat :=
  (bs.get! off).toNat |||
  ((bs.get! (off + 1)).toNat <<< 8) |||
  ((bs.get! (off + 2)).toNat <<< 16) |||
  ((bs.get! (off + 3)).toNat <<< 24)

@[inline] def rdU64LE (bs : ByteArray) (off : Nat) : Nat :=
  rdU32LE bs off ||| (rdU32LE bs (off + 4) <<< 32)

@[inline] def rdI64LE (bs : ByteArray) (off : Nat) : Int :=
  let u := rdU64LE bs off
  if u ≥ (1 <<< 63) then Int.ofNat u - Int.ofNat (1 <<< 64)
  else Int.ofNat u

/-- Decode a 64-byte `.rodata` descriptor back into its hardware fields. -/
def unpackKernelDescriptor (bs : ByteArray) : Option UnpackedKernelDescriptor :=
  if bs.size == 64 then
    some {
      ldsBytes := rdU32LE bs 0
      scratchBytes := rdU32LE bs 4
      kernargBytes := rdU32LE bs 8
      kdDelta := rdI64LE bs 16
      rsrc3 := rdU32LE bs 44
      rsrc1 := rdU32LE bs 48
      rsrc2 := rdU32LE bs 52
      kernelProps := rdU16LE bs 56
    }
  else none

private theorem reassemble16_of_lt {x : Nat} (hx : x < 2 ^ 16) :
    (x &&& 0xFF) ||| (((x >>> 8) &&& 0xFF) <<< 8) = x := by
  apply Nat.eq_of_testBit_eq; intro i
  have h255 : ∀ k, (0xFF : Nat).testBit k = decide (k < 8) := fun k => testBit_pow2_sub_one k 8
  simp only [Nat.testBit_or, Nat.testBit_shiftLeft, Nat.testBit_and, Nat.testBit_shiftRight, h255]
  by_cases h0 : i < 8
  · simp [h0, show ¬ (8 ≤ i) by omega]
  · by_cases h1 : i < 16
    · simp [h0, show 8 ≤ i by omega, show i - 8 < 8 by omega, show 8 + (i - 8) = i by omega]
    · simp [h0, show ¬ (i - 8 < 8) by omega, testBit_lt_of_lt_pow2 hx (by omega : 16 ≤ i)]

private theorem reassemble32_of_lt {x : Nat} (hx : x < 2 ^ 32) :
    (x &&& 0xFF) ||| (((x >>> 8) &&& 0xFF) <<< 8) |||
      (((x >>> 16) &&& 0xFF) <<< 16) ||| (((x >>> 24) &&& 0xFF) <<< 24) = x := by
  apply Nat.eq_of_testBit_eq; intro i
  have h255 : ∀ k, (0xFF : Nat).testBit k = decide (k < 8) := fun k => testBit_pow2_sub_one k 8
  simp only [Nat.testBit_or, Nat.testBit_shiftLeft, Nat.testBit_and, Nat.testBit_shiftRight, h255]
  by_cases h0 : i < 8
  · simp [h0, show ¬ (8 ≤ i) by omega, show ¬ (16 ≤ i) by omega, show ¬ (24 ≤ i) by omega]
  · by_cases h1 : i < 16
    · simp [h0, show 8 ≤ i by omega, show i - 8 < 8 by omega,
        show ¬ (16 ≤ i) by omega, show ¬ (24 ≤ i) by omega, show 8 + (i - 8) = i by omega]
    · by_cases h2 : i < 24
      · simp [h0, show ¬ (i - 8 < 8) by omega, show 16 ≤ i by omega, show i - 16 < 8 by omega,
          show ¬ (24 ≤ i) by omega, show 16 + (i - 16) = i by omega]
      · by_cases h3 : i < 32
        · simp [h0, show ¬ (i - 8 < 8) by omega, show ¬ (i - 16 < 8) by omega,
            show 24 ≤ i by omega, show i - 24 < 8 by omega, show 24 + (i - 24) = i by omega]
        · simp [h0, show ¬ (i - 8 < 8) by omega, show ¬ (i - 16 < 8) by omega,
            show ¬ (i - 24 < 8) by omega, testBit_lt_of_lt_pow2 hx (by omega : 32 ≤ i)]

private theorem and_3f_lt_2_32 (n : Nat) : (n &&& 0x3F) < 2 ^ 32 := by
  have := Nat.and_le_right (n := n) (m := 0x3F)
  omega

private theorem and_f_shl6_lt_2_32 (n : Nat) : ((n &&& 0xF) <<< 6) < 2 ^ 32 := by
  have := Nat.and_le_right (n := n) (m := 0xF)
  rw [Nat.shiftLeft_eq]
  omega

private theorem reassemble64_of_lt {x : Nat} (hx : x < 2 ^ 64) :
    let lo := (x &&& 0xFF) ||| (((x >>> 8) &&& 0xFF) <<< 8) |||
      (((x >>> 16) &&& 0xFF) <<< 16) ||| (((x >>> 24) &&& 0xFF) <<< 24)
    let hi := ((x >>> 32) &&& 0xFF) ||| (((x >>> 40) &&& 0xFF) <<< 8) |||
      (((x >>> 48) &&& 0xFF) <<< 16) ||| (((x >>> 56) &&& 0xFF) <<< 24)
    lo ||| (hi <<< 32) = x := by
  have hlo : ((x &&& 0xFF) ||| (((x >>> 8) &&& 0xFF) <<< 8) |||
      (((x >>> 16) &&& 0xFF) <<< 16) ||| (((x >>> 24) &&& 0xFF) <<< 24)) = x &&& (2 ^ 32 - 1) := by
    have hx32 : x &&& (2 ^ 32 - 1) < 2 ^ 32 := by
      have := Nat.and_le_right (n := x) (m := 2 ^ 32 - 1); omega
    have hR := reassemble32_of_lt hx32
    have hS : ∀ k, k ≤ 24 → ((x &&& (2 ^ 32 - 1)) >>> k) &&& 0xFF = (x >>> k) &&& 0xFF := by
      intro k hk
      apply Nat.eq_of_testBit_eq; intro j
      rw [Nat.testBit_and, Nat.testBit_and, Nat.testBit_shiftRight, Nat.testBit_shiftRight]
      by_cases hj : j < 8
      · rw [Nat.testBit_and]
        have hm : (2 ^ 32 - 1 : Nat).testBit (k + j) = true := by
          rw [testBit_pow2_sub_one]; exact decide_eq_true (by omega)
        rw [hm, Bool.and_true]
      · have hff : (0xFF : Nat).testBit j = false :=
          testBit_lt_of_lt_pow2 (by decide : 0xFF < 2 ^ 8) (by omega)
        rw [hff, Bool.and_false, Bool.and_false]
    have hS0 : (x &&& (2 ^ 32 - 1)) &&& 0xFF = x &&& 0xFF := by
      simpa [Nat.shiftRight_zero] using hS 0 (by omega)
    rw [hS0, hS 8 (by omega), hS 16 (by omega), hS 24 (by omega)] at hR
    exact hR
  have hhi : (((x >>> 32) &&& 0xFF) ||| (((x >>> 40) &&& 0xFF) <<< 8) |||
      (((x >>> 48) &&& 0xFF) <<< 16) ||| (((x >>> 56) &&& 0xFF) <<< 24)) = x >>> 32 := by
    have hx32 : x >>> 32 < 2 ^ 32 := by
      rw [Nat.shiftRight_eq_div_pow]
      exact (Nat.div_lt_iff_lt_mul (by decide : 0 < 2 ^ 32)).mpr (by simpa using hx)
    have hR := reassemble32_of_lt hx32
    have hSr : ∀ k, (x >>> 32) >>> k = x >>> (32 + k) := fun k => by
      apply Nat.eq_of_testBit_eq; intro i
      simp [Nat.testBit_shiftRight, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
    rw [hSr 8, hSr 16, hSr 24] at hR
    exact hR
  dsimp only
  rw [hlo, hhi]
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_or, Nat.testBit_and, testBit_pow2_sub_one, Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
  by_cases hi : i < 32
  · simp [hi, show ¬ (32 ≤ i) by omega]
  · simp [hi, show 32 ≤ i by omega]

private theorem packRsrc3For_lt (prog : Cdna3Program) (hvg : prog.vgprCount ≤ 256) :
    packRsrc3For prog < 2 ^ 32 := by
  unfold packRsrc3For packRsrc3Cdna3
  dsimp only
  split
  · decide
  · split
    · decide
    · split <;> omega

private theorem ite_and_3f_lt (c : Bool) (n : Nat) :
    (if c then 0 else n &&& 0x3F) < 2 ^ 32 := by
  cases c
  · exact and_3f_lt_2_32 n
  · simp

private theorem shl6_lt_2_32_of_le (x : Nat) (hx : x ≤ 0xF) : x <<< 6 < 2 ^ 32 := by
  rw [Nat.shiftLeft_eq]; omega

private theorem packRsrc1For_lt (prog : Cdna3Program)
    (_hvg : prog.vgprCount ≤ 256) (_hag : prog.agprCount ≤ 256) (_hsg : prog.sgprCount ≤ 128)
    (_hwf : prog.wavefrontSize = 32 ∨ prog.wavefrontSize = 64) :
    packRsrc1For prog < 2 ^ 32 := by
  unfold packRsrc1For packRsrc1Rdna3 packRsrc1Cdna3
  dsimp only
  have hMagic1 : (0x60AF0000 : Nat) < 2 ^ 32 := by decide
  have hMagic2 : (0x000C0000 : Nat) < 2 ^ 32 := by decide
  split
  · exact Nat.or_lt_two_pow (ite_and_3f_lt (prog.vgprCount == 0) _) hMagic1
  · refine Nat.or_lt_two_pow (Nat.or_lt_two_pow (and_3f_lt_2_32 _) (shl6_lt_2_32_of_le _ ?_)) hMagic2
    split <;> (split <;> first | omega | exact Nat.and_le_right)

private theorem packRsrc2_lt (abi : GAbiConfig) : packRsrc2 abi < 2 ^ 32 := by
  unfold packRsrc2
  have h1 : (if !abi.args.isEmpty then 2 else 0) <<< 1 < 2 ^ 32 := by split <;> decide
  have h2 : (if abi.enableWgIdX then 0x80 else 0) < 2 ^ 32 := by split <;> decide
  have h3 : (if abi.enableWgIdY then 0x100 else 0) < 2 ^ 32 := by split <;> decide
  have h4 : (if abi.enableWgIdZ then 0x200 else 0) < 2 ^ 32 := by split <;> decide
  have h5 : (abi.vgprWorkitemIdMode &&& 0x3) <<< 11 < 2 ^ 32 := by
    have := Nat.and_le_right (n := abi.vgprWorkitemIdMode) (m := 0x3)
    rw [Nat.shiftLeft_eq]; omega
  exact Nat.or_lt_two_pow (Nat.or_lt_two_pow (Nat.or_lt_two_pow (Nat.or_lt_two_pow h1 h2) h3) h4) h5

private theorem packKernelPropsFor_lt (prog : Cdna3Program) : packKernelPropsFor prog < 2 ^ 16 := by
  unfold packKernelPropsFor packKernelProps
  split
  · apply Nat.or_lt_two_pow <;> split <;> decide
  · split <;> decide

private theorem rdU16LE_eq_of_bytes (x : Nat) (hx : x < 2 ^ 16) (bs : ByteArray) (off : Nat)
    (h0 : bs.get! off = u8ByteLE x 0) (h1 : bs.get! (off + 1) = u8ByteLE x 1) :
    rdU16LE bs off = x := by
  unfold rdU16LE
  rw [h0, h1]
  simp only [u8ByteLE, u8_val_of_and_ff, Nat.mul_zero, Nat.mul_one, Nat.shiftRight_zero]
  exact reassemble16_of_lt hx

private theorem rdU32LE_eq_of_bytes (x : Nat) (hx : x < 2 ^ 32) (bs : ByteArray) (off : Nat)
    (h0 : bs.get! off = u8ByteLE x 0)
    (h1 : bs.get! (off + 1) = u8ByteLE x 1)
    (h2 : bs.get! (off + 2) = u8ByteLE x 2)
    (h3 : bs.get! (off + 3) = u8ByteLE x 3) :
    rdU32LE bs off = x := by
  unfold rdU32LE
  rw [h0, h1, h2, h3]
  simp only [u8ByteLE, u8_val_of_and_ff, Nat.mul_zero, Nat.mul_one, Nat.shiftRight_zero]
  exact reassemble32_of_lt hx

private theorem rdU64LE_eq_of_bytes (x : Nat) (hx : x < 2 ^ 64) (bs : ByteArray) (off : Nat)
    (h0 : bs.get! off = u8ByteLE x 0)
    (h1 : bs.get! (off + 1) = u8ByteLE x 1)
    (h2 : bs.get! (off + 2) = u8ByteLE x 2)
    (h3 : bs.get! (off + 3) = u8ByteLE x 3)
    (h4 : bs.get! (off + 4) = u8ByteLE x 4)
    (h5 : bs.get! (off + 5) = u8ByteLE x 5)
    (h6 : bs.get! (off + 6) = u8ByteLE x 6)
    (h7 : bs.get! (off + 7) = u8ByteLE x 7) :
    rdU64LE bs off = x := by
  unfold rdU64LE rdU32LE
  rw [h0, h1, h2, h3, h4, h5, h6, h7]
  simp only [u8ByteLE, u8_val_of_and_ff, Nat.mul_zero, Nat.mul_one, Nat.shiftRight_zero]
  exact reassemble64_of_lt hx

/-- Soundness theorem closing the `.rodata` ELF kernel descriptor gap: unpacking the 64-byte
`packKernelDescriptor` output recovers `ldsBytes`, `scratchBytes`, `kernargBytes`, `kdDelta`,
`rsrc3`, `rsrc1`, `rsrc2`, and `kernelProps` verbatim for any realizable program. -/
theorem unpackKernelDescriptor_packKernelDescriptor (prog : Cdna3Program) (kdDelta : Int)
    (hLds : prog.ldsBytes < 2 ^ 32)
    (hScr : prog.scratchBytes < 2 ^ 32)
    (hKa : prog.abi.kernargBytes < 2 ^ 32)
    (hKd0 : 0 ≤ kdDelta) (hKd1 : kdDelta < 2 ^ 63)
    (hVg : prog.vgprCount ≤ 256) (hAg : prog.agprCount ≤ 256) (hSg : prog.sgprCount ≤ 128)
    (hWf : prog.wavefrontSize = 32 ∨ prog.wavefrontSize = 64) :
    unpackKernelDescriptor (packKernelDescriptor prog kdDelta) = some {
      ldsBytes := prog.ldsBytes
      scratchBytes := prog.scratchBytes
      kernargBytes := prog.abi.kernargBytes
      kdDelta := kdDelta
      rsrc3 := packRsrc3For prog
      rsrc1 := packRsrc1For prog
      rsrc2 := packRsrc2 prog.abi
      kernelProps := packKernelPropsFor prog
    } := by
  have hKdNat : kdDelta.toNat < 2 ^ 63 := by omega
  have hr3 : packRsrc3For prog < 2 ^ 32 := packRsrc3For_lt prog hVg
  have hr1 : packRsrc1For prog < 2 ^ 32 := packRsrc1For_lt prog hVg hAg hSg hWf
  have hr2 : packRsrc2 prog.abi < 2 ^ 32 := packRsrc2_lt prog.abi
  have hkp : packKernelPropsFor prog < 2 ^ 16 := packKernelPropsFor_lt prog
  have hLdsEq : rdU32LE (packKernelDescriptor prog kdDelta) 0 = prog.ldsBytes :=
    rdU32LE_eq_of_bytes prog.ldsBytes hLds _ 0 rfl rfl rfl rfl
  have hScrEq : rdU32LE (packKernelDescriptor prog kdDelta) 4 = prog.scratchBytes :=
    rdU32LE_eq_of_bytes prog.scratchBytes hScr _ 4 rfl rfl rfl rfl
  have hKaEq : rdU32LE (packKernelDescriptor prog kdDelta) 8 = prog.abi.kernargBytes :=
    rdU32LE_eq_of_bytes prog.abi.kernargBytes hKa _ 8 rfl rfl rfl rfl
  have hKdPos : (if kdDelta ≥ 0 then kdDelta.toNat else 1 <<< 64 - (-kdDelta).toNat) = kdDelta.toNat := by
    split
    · rfl
    · omega
  have hb16 : (packKernelDescriptor prog kdDelta).get! 16 = u8ByteLE kdDelta.toNat 0 := by
    dsimp only [packKernelDescriptor]; rw [hKdPos]; rfl
  have hb17 : (packKernelDescriptor prog kdDelta).get! 17 = u8ByteLE kdDelta.toNat 1 := by
    dsimp only [packKernelDescriptor]; rw [hKdPos]; rfl
  have hb18 : (packKernelDescriptor prog kdDelta).get! 18 = u8ByteLE kdDelta.toNat 2 := by
    dsimp only [packKernelDescriptor]; rw [hKdPos]; rfl
  have hb19 : (packKernelDescriptor prog kdDelta).get! 19 = u8ByteLE kdDelta.toNat 3 := by
    dsimp only [packKernelDescriptor]; rw [hKdPos]; rfl
  have hb20 : (packKernelDescriptor prog kdDelta).get! 20 = u8ByteLE kdDelta.toNat 4 := by
    dsimp only [packKernelDescriptor]; rw [hKdPos]; rfl
  have hb21 : (packKernelDescriptor prog kdDelta).get! 21 = u8ByteLE kdDelta.toNat 5 := by
    dsimp only [packKernelDescriptor]; rw [hKdPos]; rfl
  have hb22 : (packKernelDescriptor prog kdDelta).get! 22 = u8ByteLE kdDelta.toNat 6 := by
    dsimp only [packKernelDescriptor]; rw [hKdPos]; rfl
  have hb23 : (packKernelDescriptor prog kdDelta).get! 23 = u8ByteLE kdDelta.toNat 7 := by
    dsimp only [packKernelDescriptor]; rw [hKdPos]; rfl
  have hKdU : rdU64LE (packKernelDescriptor prog kdDelta) 16 = kdDelta.toNat :=
    rdU64LE_eq_of_bytes kdDelta.toNat (Nat.lt_trans hKdNat (by decide)) _ 16
      hb16 hb17 hb18 hb19 hb20 hb21 hb22 hb23
  have hKdEq : rdI64LE (packKernelDescriptor prog kdDelta) 16 = kdDelta := by
    simp only [rdI64LE, hKdU]
    have hnot : ¬ (kdDelta.toNat ≥ 1 <<< 63) := by
      rw [show (1 : Nat) <<< 63 = 2 ^ 63 from rfl]
      omega
    split
    · omega
    · exact Int.toNat_of_nonneg hKd0
  have hr3Eq : rdU32LE (packKernelDescriptor prog kdDelta) 44 = packRsrc3For prog :=
    rdU32LE_eq_of_bytes (packRsrc3For prog) hr3 _ 44 rfl rfl rfl rfl
  have hr1Eq : rdU32LE (packKernelDescriptor prog kdDelta) 48 = packRsrc1For prog :=
    rdU32LE_eq_of_bytes (packRsrc1For prog) hr1 _ 48 rfl rfl rfl rfl
  have hr2Eq : rdU32LE (packKernelDescriptor prog kdDelta) 52 = packRsrc2 prog.abi :=
    rdU32LE_eq_of_bytes (packRsrc2 prog.abi) hr2 _ 52 rfl rfl rfl rfl
  have hkpEq : rdU16LE (packKernelDescriptor prog kdDelta) 56 = packKernelPropsFor prog :=
    rdU16LE_eq_of_bytes (packKernelPropsFor prog) hkp _ 56 rfl rfl
  unfold unpackKernelDescriptor
  have hsz : ((packKernelDescriptor prog kdDelta).size == 64) = true := rfl
  split
  · rw [hLdsEq, hScrEq, hKaEq, hKdEq, hr3Eq, hr1Eq, hr2Eq, hkpEq]
  · next hn => exact absurd hsz hn

end RoofLean.AMDGPU
