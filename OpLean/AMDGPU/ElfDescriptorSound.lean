/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.EncodeSound
public import OpLean.Lang.CompileCore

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

namespace OpLean.AMDGPU

open OpLean.Lang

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

/-- `COMPUTE_PGM_RSRC2` bits above the `USER_SGPR_COUNT` field: `ENABLE_SGPR_WORKGROUP_ID_X/Y/Z`
(bits 7, 8, 9) and `ENABLE_VGPR_WORKITEM_ID` (bits 12:11). -/
@[inline] def rsrc2Flags (abi : GAbiConfig) : Nat :=
  (if abi.enableWgIdX then 0x80 else 0) |||
  (if abi.enableWgIdY then 0x100 else 0) |||
  (if abi.enableWgIdZ then 0x200 else 0) |||
  ((abi.vgprWorkitemIdMode &&& 0x3) <<< 11)

/-- User SGPRs requested by the descriptor: the kernarg pointer `s[0:1]` (if there are kernel
arguments) followed by `pad` reserved SGPRs (`Cdna3Program.userSgprPad`, the gfx1100 wave32
`UserSGPRInit16Bug` padding). The hardware places the workgroup ids right after them. -/
@[inline] def rsrc2UserSgprCount (abi : GAbiConfig) (pad : Nat) : Nat :=
  (if !abi.args.isEmpty then 2 else 0) + pad

/-- Unified `COMPUTE_PGM_RSRC2` bitfield packing for AMDHSA CP microcode (`USER_SGPR_COUNT` in
bits 5:1). -/
@[inline] def packRsrc2 (abi : GAbiConfig) (pad : Nat) : Nat :=
  ((rsrc2UserSgprCount abi pad &&& 0x1F) <<< 1) ||| rsrc2Flags abi

/-- `packRsrc2` for a program (its own `userSgprPad`). -/
@[inline] def packRsrc2For (prog : Cdna3Program) : Nat := packRsrc2 prog.abi prog.userSgprPad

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

private theorem testBit_ite_pow (b : Bool) (k i : Nat) (hi : i < k) :
    (if b = true then 2 ^ k else 0).testBit i = false := by
  cases b
  · simp
  · simp only [if_true, Nat.testBit_two_pow]
    exact decide_eq_false (by omega)

private theorem rsrc2Flags_low (abi : GAbiConfig) : ∀ i, i < 7 → (rsrc2Flags abi).testBit i = false := by
  intro i hi
  unfold rsrc2Flags
  rw [show (0x80 : Nat) = 2 ^ 7 from rfl, show (0x100 : Nat) = 2 ^ 8 from rfl,
    show (0x200 : Nat) = 2 ^ 9 from rfl]
  have h11 : ¬ (11 ≤ i) := by omega
  rw [Nat.testBit_or, Nat.testBit_or, Nat.testBit_or, testBit_ite_pow _ 7 i hi,
    testBit_ite_pow _ 8 i (by omega), testBit_ite_pow _ 9 i (by omega), Nat.testBit_shiftLeft]
  simp [h11]

private theorem or_shl1_testBit_hi {u : Nat} (hu : u < 32) (F : Nat) {j : Nat} (hj : 6 ≤ j) :
    ((u <<< 1) ||| F).testBit j = F.testBit j := by
  rw [Nat.testBit_or, Nat.testBit_shiftLeft]
  have hu5 : u < 2 ^ 5 := by simpa using hu
  have : u.testBit (j - 1) = false := testBit_lt_of_lt_pow2 hu5 (by omega)
  simp [this]

private theorem and_mask_hi_eq {u : Nat} (hu : u < 32) (F M : Nat)
    (hM : ∀ i, i < 6 → M.testBit i = false) :
    ((u <<< 1) ||| F) &&& M = F &&& M := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_and, Nat.testBit_and]
  by_cases hi : 6 ≤ i
  · rw [or_shl1_testBit_hi hu F hi]
  · rw [hM i (by omega)]; simp

/-- Exact bitfield round-trip for ALL 5 packed subfields of `COMPUTE_PGM_RSRC2`; `USER_SGPR_COUNT`
is the kernarg pointer plus the `pad` reserved SGPRs. -/
theorem decodeRsrc2_pack (abi : GAbiConfig) (pad : Nat) (hwi : abi.vgprWorkitemIdMode ≤ 2)
    (hpad : rsrc2UserSgprCount abi pad < 32) :
    decodeRsrc2UserSgprs (packRsrc2 abi pad) = rsrc2UserSgprCount abi pad ∧
    decodeRsrc2WgIdX (packRsrc2 abi pad) = abi.enableWgIdX ∧
    decodeRsrc2WgIdY (packRsrc2 abi pad) = abi.enableWgIdY ∧
    decodeRsrc2WgIdZ (packRsrc2 abi pad) = abi.enableWgIdZ ∧
    decodeRsrc2WiMode (packRsrc2 abi pad) = abi.vgprWorkitemIdMode := by
  have hu : rsrc2UserSgprCount abi pad &&& 0x1F < 32 := by
    have := Nat.and_le_right (n := rsrc2UserSgprCount abi pad) (m := 0x1F); omega
  have hueq : rsrc2UserSgprCount abi pad &&& 0x1F = rsrc2UserSgprCount abi pad := by
    rw [show (0x1F : Nat) = 2 ^ 5 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
    exact Nat.mod_eq_of_lt hpad
  generalize hU : rsrc2UserSgprCount abi pad &&& 0x1F = u at hu hueq
  have hF := rsrc2Flags_low abi
  -- the flag decoders only see bits ≥ 6
  have base := decodeRsrc2_pack_aux false abi.enableWgIdX abi.enableWgIdY abi.enableWgIdZ
    abi.vgprWorkitemIdMode hwi
  simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_shiftLeft, Nat.zero_or] at base
  obtain ⟨_, bX, bY, bZ, bW⟩ := base
  unfold packRsrc2
  rw [hU]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · unfold decodeRsrc2UserSgprs
    rw [← hueq]
    apply Nat.eq_of_testBit_eq; intro i
    rw [Nat.testBit_and, Nat.testBit_shiftRight, Nat.testBit_or, Nat.testBit_shiftLeft]
    by_cases hi : i < 5
    · have h1 : (rsrc2Flags abi).testBit (1 + i) = false := hF _ (by omega)
      have h2 : (0x1F : Nat).testBit i = true := by
        rw [show (0x1F : Nat) = 2 ^ 5 - 1 from rfl, testBit_pow2_sub_one]; simp [hi]
      simp [h1, h2, show 1 + i ≥ 1 by omega, show 1 + i - 1 = i by omega]
    · have h2 : (0x1F : Nat).testBit i = false := by
        rw [show (0x1F : Nat) = 2 ^ 5 - 1 from rfl, testBit_pow2_sub_one]; simp [hi]
      have hu5 : u < 2 ^ 5 := by simpa using hu
      have h3 : u.testBit i = false := testBit_lt_of_lt_pow2 hu5 (by omega)
      simp [h2, h3]
  · unfold decodeRsrc2WgIdX at bX ⊢
    rw [and_mask_hi_eq hu _ _ (fun i hi => by
      rw [show (0x80 : Nat) = 2 ^ 7 from rfl, Nat.testBit_two_pow]; simp; omega)]
    exact bX
  · unfold decodeRsrc2WgIdY at bY ⊢
    rw [and_mask_hi_eq hu _ _ (fun i hi => by
      rw [show (0x100 : Nat) = 2 ^ 8 from rfl, Nat.testBit_two_pow]; simp; omega)]
    exact bY
  · unfold decodeRsrc2WgIdZ at bZ ⊢
    rw [and_mask_hi_eq hu _ _ (fun i hi => by
      rw [show (0x200 : Nat) = 2 ^ 9 from rfl, Nat.testBit_two_pow]; simp; omega)]
    exact bZ
  · unfold decodeRsrc2WiMode at bW ⊢
    have : ((u <<< 1) ||| rsrc2Flags abi) >>> 11 = rsrc2Flags abi >>> 11 := by
      apply Nat.eq_of_testBit_eq; intro i
      rw [Nat.testBit_shiftRight, Nat.testBit_shiftRight, or_shl1_testBit_hi hu _ (by omega)]
    rw [this]; exact bW

/-- Exact bitfield round-trip for `KERNEL_CODE_PROPERTIES` (`kernarg_ptr` & `wave32` bits). -/
theorem decodeKernelProps_pack (arch : String) (hasKa : Bool) (wf : Nat) (hwf : wf = 32 ∨ wf = 64) :
    decodeKernelPropsKernarg (packKernelProps arch hasKa wf) = hasKa ∧
    decodeKernelPropsWave32 (packKernelProps arch hasKa wf) = (arch == "gfx1100" && wf == 32) := by
  by_cases ha : (arch == "gfx1100") = true <;>
  cases hasKa <;>
  rcases hwf with rfl | rfl <;>
  simp [decodeKernelPropsKernarg, decodeKernelPropsWave32, packKernelProps, ha] <;> decide

-- ---------------------------------------------------------------------------
-- `COMPUTE_PGM_RSRC1` mode bits (gfx10+ layout) and the semantic assumptions they justify
-- ---------------------------------------------------------------------------

/-- `FLOAT_ROUND_MODE_32` (`RSRC1[13:12]`); `0` = round to nearest even. -/
@[inline] def rsrc1FloatRoundMode32 (r : Nat) : Nat := (r >>> 12) &&& 3
/-- `FLOAT_ROUND_MODE_16_64` (`RSRC1[15:14]`); `0` = round to nearest even. -/
@[inline] def rsrc1FloatRoundMode16_64 (r : Nat) : Nat := (r >>> 14) &&& 3
/-- `FLOAT_DENORM_MODE_32` (`RSRC1[17:16]`); `3` = f32 denormals preserved on input and output. -/
@[inline] def rsrc1FloatDenormMode32 (r : Nat) : Nat := (r >>> 16) &&& 3
/-- `FLOAT_DENORM_MODE_16_64` (`RSRC1[19:18]`); `3` = f16/f64 denormals preserved. -/
@[inline] def rsrc1FloatDenormMode16_64 (r : Nat) : Nat := (r >>> 18) &&& 3
/-- `ENABLE_DX10_CLAMP` (`RSRC1[21]`). -/
@[inline] def rsrc1Dx10Clamp (r : Nat) : Bool := r.testBit 21
/-- `ENABLE_IEEE_MODE` (`RSRC1[23]`). -/
@[inline] def rsrc1IeeeMode (r : Nat) : Bool := r.testBit 23
/-- `WGP_MODE` (`RSRC1[29]`, gfx10+). -/
@[inline] def rsrc1WgpMode (r : Nat) : Bool := r.testBit 29
/-- `MEM_ORDERED` (`RSRC1[30]`, gfx10+). -/
@[inline] def rsrc1MemOrdered (r : Nat) : Bool := r.testBit 30
/-- `FWD_PROGRESS` (`RSRC1[31]`, gfx10+). -/
@[inline] def rsrc1FwdProgress (r : Nat) : Bool := r.testBit 31

/-- **The gfx1100 descriptor mode bits the semantics relies on.** Each conjunct is an assumption of
the BitVec semantics or of the scoreboard/in-flight model that the emitted descriptor discharges:
* `FLOAT_ROUND_MODE_32 = 0`, `FLOAT_ROUND_MODE_16_64 = 0` (round to nearest even) and
  `FLOAT_DENORM_MODE_32 = 3`, `FLOAT_DENORM_MODE_16_64 = 3` (denormals neither flushed on input nor
  on output): the f32 operations (`f32Add`, `f32Mul`, `f32FromDyadic`, …) round to nearest even and
  keep subnormal results; with a flush-to-zero or directed-rounding MODE the hardware result would
  differ from the model.
* `ENABLE_IEEE_MODE = 1`, `ENABLE_DX10_CLAMP = 1` (the LLVM defaults for compute kernels): these
  fix the hardware NaN conventions, but they do **not** fully justify the f32 model. `f32Max`
  returns the non-NaN operand for any NaN input and `0x7FC00000` if both are NaN; in IEEE mode the
  hardware instead returns a quieted NaN when an input is a *signalling* NaN and propagates NaN
  payloads, so model and hardware can differ on sNaN / NaN-payload inputs (an open item of the FP
  semantics work, `design_fp-semantics.txt` §C). For non-NaN inputs (and qNaN-vs-number) they agree.
  DX10 clamping only affects `clamp`-modified results, which OpLean never emits.
* `MEM_ORDERED = 1`: vector memory loads (and, separately, stores) of one type return in issue
  order, so `VM_CNT`/`VS_CNT` decrement in FIFO order. This is the hardware fact behind the FIFO
  `vm`/`vs` queues of the scoreboard (`stepNext`, `waitVmQueue`) and of the in-flight model
  (`InflightDefs`): `s_waitcnt vmcnt(k)` retires the oldest entries.
* `WGP_MODE = 1`: the workgroup's waves may run on both CUs of a WGP, which do not share an L0
  cache; this is why the workgroup theorems require the `wgpTailCheck` coherence condition (no
  global load of data another wave stored in an earlier barrier epoch). -/
def Rdna3Rsrc1ModeOk (r : Nat) : Prop :=
  rsrc1FloatRoundMode32 r = 0 ∧ rsrc1FloatRoundMode16_64 r = 0 ∧
  rsrc1FloatDenormMode32 r = 3 ∧ rsrc1FloatDenormMode16_64 r = 3 ∧
  rsrc1IeeeMode r = true ∧ rsrc1Dx10Clamp r = true ∧
  rsrc1MemOrdered r = true ∧ rsrc1WgpMode r = true

private theorem or_low6_testBit_hi {v : Nat} (hv : v < 64) (C : Nat) {j : Nat} (hj : 6 ≤ j) :
    (v ||| C).testBit j = C.testBit j := by
  rw [Nat.testBit_or]
  have hv6 : v < 2 ^ 6 := by simpa using hv
  have : v.testBit j = false := testBit_lt_of_lt_pow2 hv6 hj
  simp [this]

private theorem or_low6_shr {v : Nat} (hv : v < 64) (C k : Nat) (hk : 6 ≤ k) :
    (v ||| C) >>> k = C >>> k := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_shiftRight, Nat.testBit_shiftRight, or_low6_testBit_hi hv C (by omega)]

/-- The RDNA3 `COMPUTE_PGM_RSRC1` packing satisfies `Rdna3Rsrc1ModeOk` for every VGPR count: the
VGPR granule occupies bits 5:0 only, and the constant `0x60AF0000` sets RNE rounding, preserved
denormals, `DX10_CLAMP`, `IEEE_MODE`, `WGP_MODE` and `MEM_ORDERED`. -/
theorem packRsrc1Rdna3_modeOk (vgprCount wavefrontSize : Nat) :
    Rdna3Rsrc1ModeOk (packRsrc1Rdna3 vgprCount wavefrontSize) := by
  unfold packRsrc1Rdna3
  dsimp only
  have hv : (if vgprCount == 0 then 0 else ((vgprCount - 1) / rdna3VgprEncodingGranule wavefrontSize) &&& 0x3F) < 64 := by
    split
    · decide
    · have := Nat.and_le_right (n := (vgprCount - 1) / rdna3VgprEncodingGranule wavefrontSize) (m := 0x3F)
      omega
  generalize (if vgprCount == 0 then 0 else ((vgprCount - 1) / rdna3VgprEncodingGranule wavefrontSize) &&& 0x3F) = v at hv
  unfold Rdna3Rsrc1ModeOk rsrc1FloatRoundMode32 rsrc1FloatRoundMode16_64 rsrc1FloatDenormMode32
    rsrc1FloatDenormMode16_64 rsrc1IeeeMode rsrc1Dx10Clamp rsrc1MemOrdered rsrc1WgpMode
  rw [or_low6_shr hv _ 12 (by omega), or_low6_shr hv _ 14 (by omega), or_low6_shr hv _ 16 (by omega),
    or_low6_shr hv _ 18 (by omega), or_low6_testBit_hi hv _ (by omega : 6 ≤ 23),
    or_low6_testBit_hi hv _ (by omega : 6 ≤ 21), or_low6_testBit_hi hv _ (by omega : 6 ≤ 30),
    or_low6_testBit_hi hv _ (by omega : 6 ≤ 29)]
  decide

private theorem or3_testBit_hi {A B : Nat} (C : Nat) {j : Nat} (hA : A < 64) (hB : B < 16)
    (hj : 10 ≤ j) : ((A ||| (B <<< 6)) ||| C).testBit j = C.testBit j := by
  have hA6 : A < 2 ^ 6 := by simpa using hA
  have hB4 : B < 2 ^ 4 := by simpa using hB
  rw [Nat.testBit_or, Nat.testBit_or, Nat.testBit_shiftLeft, testBit_lt_of_lt_pow2 hA6 (by omega),
    testBit_lt_of_lt_pow2 hB4 (by omega : 4 ≤ j - 6)]
  simp

/-- The CDNA3 (`gfx942`) `COMPUTE_PGM_RSRC1` mode bits as emitted (constant `0x000C0000` above the
VGPR/SGPR granules): round to nearest even, `FLOAT_DENORM_MODE_32 = 0` (**f32 denormals flushed**),
`FLOAT_DENORM_MODE_16_64 = 3`, `IEEE_MODE = 0`, `DX10_CLAMP = 0`. The f32 model's subnormal results
and IEEE-mode NaN behaviour are therefore *not* justified by the gfx942 descriptor; the gfx942
kernels are not part of the gfx1100 end-to-end chain. -/
theorem packRsrc1Cdna3_modeBits (vgprCount agprCount sgprCount : Nat) :
    let r := packRsrc1Cdna3 vgprCount agprCount sgprCount
    rsrc1FloatRoundMode32 r = 0 ∧ rsrc1FloatRoundMode16_64 r = 0 ∧
    rsrc1FloatDenormMode32 r = 0 ∧ rsrc1FloatDenormMode16_64 r = 3 ∧
    rsrc1IeeeMode r = false ∧ rsrc1Dx10Clamp r = false := by
  intro r
  have hlow : ∀ j, 10 ≤ j → r.testBit j = (0x000C0000 : Nat).testBit j := by
    intro j hj
    simp only [r, packRsrc1Cdna3]
    apply or3_testBit_hi _ _ _ hj
    · exact Nat.lt_of_le_of_lt Nat.and_le_right (by decide)
    · repeat' split
      all_goals first | decide | exact Nat.lt_of_le_of_lt Nat.and_le_right (by decide)
  have hshr : ∀ k, 10 ≤ k → r >>> k = (0x000C0000 : Nat) >>> k := by
    intro k hk
    apply Nat.eq_of_testBit_eq; intro i
    rw [Nat.testBit_shiftRight, Nat.testBit_shiftRight, hlow _ (by omega)]
  unfold rsrc1FloatRoundMode32 rsrc1FloatRoundMode16_64 rsrc1FloatDenormMode32
    rsrc1FloatDenormMode16_64 rsrc1IeeeMode rsrc1Dx10Clamp
  rw [hshr 12 (by omega), hshr 14 (by omega), hshr 16 (by omega), hshr 18 (by omega),
    hlow 23 (by omega), hlow 21 (by omega)]
  decide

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
  let r2 := packRsrc2For prog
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

private theorem packRsrc2_lt (abi : GAbiConfig) (pad : Nat) : packRsrc2 abi pad < 2 ^ 32 := by
  unfold packRsrc2 rsrc2Flags
  have h1 : (rsrc2UserSgprCount abi pad &&& 0x1F) <<< 1 < 2 ^ 32 := by
    have := Nat.and_le_right (n := rsrc2UserSgprCount abi pad) (m := 0x1F)
    rw [Nat.shiftLeft_eq]; omega
  have h2 : (if abi.enableWgIdX then 0x80 else 0) < 2 ^ 32 := by split <;> decide
  have h3 : (if abi.enableWgIdY then 0x100 else 0) < 2 ^ 32 := by split <;> decide
  have h4 : (if abi.enableWgIdZ then 0x200 else 0) < 2 ^ 32 := by split <;> decide
  have h5 : (abi.vgprWorkitemIdMode &&& 0x3) <<< 11 < 2 ^ 32 := by
    have := Nat.and_le_right (n := abi.vgprWorkitemIdMode) (m := 0x3)
    rw [Nat.shiftLeft_eq]; omega
  exact Nat.or_lt_two_pow h1 (Nat.or_lt_two_pow (Nat.or_lt_two_pow (Nat.or_lt_two_pow h2 h3) h4) h5)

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
      rsrc2 := packRsrc2For prog
      kernelProps := packKernelPropsFor prog
    } := by
  have hKdNat : kdDelta.toNat < 2 ^ 63 := by omega
  have hr3 : packRsrc3For prog < 2 ^ 32 := packRsrc3For_lt prog hVg
  have hr1 : packRsrc1For prog < 2 ^ 32 := packRsrc1For_lt prog hVg hAg hSg hWf
  have hr2 : packRsrc2For prog < 2 ^ 32 := packRsrc2_lt prog.abi prog.userSgprPad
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
  have hr2Eq : rdU32LE (packKernelDescriptor prog kdDelta) 52 = packRsrc2For prog :=
    rdU32LE_eq_of_bytes (packRsrc2For prog) hr2 _ 52 rfl rfl rfl rfl
  have hkpEq : rdU16LE (packKernelDescriptor prog kdDelta) 56 = packKernelPropsFor prog :=
    rdU16LE_eq_of_bytes (packKernelPropsFor prog) hkp _ 56 rfl rfl
  unfold unpackKernelDescriptor
  have hsz : ((packKernelDescriptor prog kdDelta).size == 64) = true := rfl
  split
  · rw [hLdsEq, hScrEq, hKaEq, hKdEq, hr3Eq, hr1Eq, hr2Eq, hkpEq]
  · next hn => exact absurd hsz hn

end OpLean.AMDGPU
