/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.CompileCore
public import OpLean.Lang.MachineSemCore

/-!
# Zero-Mathlib `BitVec 32/64` & IEEE-754 BF16/FP32 Machine Semantics (`BitVecMachineSem`)

Provides hardware-faithful `BitVec 32` / `BitVec 64` wave semantics for compiled `Cdna3Program`s:
* True 64-bit byte pointers (`bvAddr64` / `bvSplitPtr64` with wrap-around `BitVec 64` arithmetic).
* Exact IEEE-754 binary16-brain (BF16) and binary32 (FP32) codecs and round-to-nearest-even
  `f32Add` / `f32Mul` with pure exact-integer theorems (`f32Mul_nat`, `f32Add_nat`).
* Hardware-faithful RDNA3 (`gfx1100`) Wave32 `v_wmma_f32_16x16x16_bf16` lane/fragment semantics.
* Compositional block-indexed CFG execution (`BvCfgSteps`, `BvCfgExec`), bounded interpreter
  (`runBvProgram` + `runBvProgram_sound`), and compositional compilation lemmas for `roof_kernel`.
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

-- ---------------------------------------------------------------------------
-- Pure `Nat.log2` Helpers (Zero-Mathlib)
-- ---------------------------------------------------------------------------

private theorem nat_log2_le_of_lt_pow {n e : Nat} (hlt : n < 2 ^ (e + 1)) :
    Nat.log2 n ≤ e := by
  by_cases h0 : n = 0
  · subst h0; simp
  · have hpow : 2 ^ Nat.log2 n ≤ n := Nat.log2_self_le h0
    have hltpow : 2 ^ Nat.log2 n < 2 ^ (e + 1) := Nat.lt_of_le_of_lt hpow hlt
    have hlt_exp : Nat.log2 n < e + 1 := (Nat.pow_lt_pow_iff_right (by omega : 1 < 2)).mp hltpow
    omega

private theorem nat_pow_log2_le_and_lt {n : Nat} (hn : 0 < n) :
    2 ^ Nat.log2 n ≤ n ∧ n < 2 ^ (Nat.log2 n + 1) :=
  ⟨Nat.log2_self_le (Nat.ne_of_gt hn), Nat.lt_log2_self⟩

private theorem nat_log2_mul_pow2 {n s : Nat} (hn : 0 < n) :
    Nat.log2 (n * 2 ^ s) = Nat.log2 n + s := by
  have h0 : 0 < n * 2 ^ s := Nat.mul_pos hn (Nat.pow_pos (by omega))
  have h1 : 2 ^ Nat.log2 n ≤ n := Nat.log2_self_le (Nat.ne_of_gt hn)
  have h2 : n < 2 ^ (Nat.log2 n + 1) := Nat.lt_log2_self
  have hle : 2 ^ (Nat.log2 n + s) ≤ n * 2 ^ s := by
    rw [Nat.pow_add]
    exact Nat.mul_le_mul_right (2 ^ s) h1
  have hlt : n * 2 ^ s < 2 ^ (Nat.log2 n + s + 1) := by
    rw [show Nat.log2 n + s + 1 = (Nat.log2 n + 1) + s by omega, Nat.pow_add]
    exact Nat.mul_lt_mul_of_pos_right h2 (Nat.pow_pos (by omega))
  have hup : Nat.log2 (n * 2 ^ s) ≤ Nat.log2 n + s := nat_log2_le_of_lt_pow hlt
  have hdn : Nat.log2 n + s ≤ Nat.log2 (n * 2 ^ s) := by
    have hm : 2 ^ (Nat.log2 n + s) < 2 ^ (Nat.log2 (n * 2 ^ s) + 1) :=
      Nat.lt_of_le_of_lt hle Nat.lt_log2_self
    have hexp : Nat.log2 n + s < Nat.log2 (n * 2 ^ s) + 1 :=
      (Nat.pow_lt_pow_iff_right (by omega : 1 < 2)).mp hm
    omega
  omega

private theorem nat_log2_shiftLeft {n s : Nat} (hn : 0 < n) :
    Nat.log2 (n <<< s) = Nat.log2 n + s := by
  rw [Nat.shiftLeft_eq]
  exact nat_log2_mul_pow2 hn

-- ---------------------------------------------------------------------------
-- BitVec 32/64 Slot Updates & Pointer Assembly
-- ---------------------------------------------------------------------------

@[inline] def bvSetIdx {w : Nat} (f : Nat → BitVec w) (k : Nat) (v : BitVec w) : Nat → BitVec w :=
  fun i => if i == k then v else f i

@[simp] theorem bvSetIdx_same {w : Nat} (f : Nat → BitVec w) (k : Nat) (v : BitVec w) :
    bvSetIdx f k v k = v := by
  simp [bvSetIdx]

@[simp] theorem bvSetIdx_of_ne {w : Nat} (f : Nat → BitVec w) {k i : Nat} (v : BitVec w)
    (hne : i ≠ k) : bvSetIdx f k v i = f i := by
  have hbeq : (i == k) = false := beq_false_of_ne hne
  simp [bvSetIdx, hbeq]

@[inline] def bvSetLaneReg {W w : Nat} (rf : Fin W → Nat → BitVec w) (reg : Nat)
    (val : Fin W → BitVec w) : Fin W → Nat → BitVec w :=
  fun l i => if i == reg then val l else rf l i

@[simp] theorem bvSetLaneReg_same {W w : Nat} (rf : Fin W → Nat → BitVec w) (reg : Nat)
    (val : Fin W → BitVec w) (l : Fin W) : bvSetLaneReg rf reg val l reg = val l := by
  simp [bvSetLaneReg]

@[simp] theorem bvSetLaneReg_of_ne {W w : Nat} (rf : Fin W → Nat → BitVec w) {reg i : Nat}
    (val : Fin W → BitVec w) (hne : i ≠ reg) (l : Fin W) :
    bvSetLaneReg rf reg val l i = rf l i := by
  have hbeq : (i == reg) = false := beq_false_of_ne hne
  simp [bvSetLaneReg, hbeq]

/-- Reassemble a 64-bit AMDGPU pointer from two 32-bit scalar registers `(lo, hi)`. -/
@[inline] def bvAddr64 (lo hi : BitVec 32) : BitVec 64 :=
  (hi.zeroExtend 64 <<< 32) ||| lo.zeroExtend 64

/-- Split a 64-bit AMDGPU pointer into its low and high 32-bit scalar words. -/
@[inline] def bvSplitPtr64 (p : BitVec 64) : BitVec 32 × BitVec 32 :=
  (p.truncate 32, (p >>> 32).truncate 32)

theorem bvAddr64_bvSplitPtr64 (p : BitVec 64) :
    bvAddr64 (bvSplitPtr64 p).1 (bvSplitPtr64 p).2 = p := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  by_cases h32 : i < 32
  · simp [bvAddr64, bvSplitPtr64, h32, hi]
  · have hge : 32 ≤ i := by omega
    have hsub32 : i - 32 < 32 := by omega
    have hsub64 : i - 32 < 64 := by omega
    have hadd : 32 + (i - 32) = i := by omega
    simp [bvAddr64, bvSplitPtr64, h32, hge, hsub32, hsub64, hadd, hi]

-- ---------------------------------------------------------------------------
-- Exact IEEE-754 BF16 / FP32 Codecs & Arithmetic
-- ---------------------------------------------------------------------------

/-- Widen an IEEE-754 BF16 (`BitVec 16`) value to IEEE-754 binary32 (`BitVec 32`) in exact hardware bit layout. -/
@[inline] def bf16ToF32Bits (x : BitVec 16) : BitVec 32 :=
  x.zeroExtend 32 <<< 16

/-- Pack two BF16 values `(lo, hi)` into one 32-bit dword (even K in bits `[15:0]`, odd K in bits `[31:16]`). -/
@[inline] def packBf16Pair (lo hi : BitVec 16) : BitVec 32 :=
  (hi.zeroExtend 32 <<< 16) ||| lo.zeroExtend 32

@[inline] def unpackBf16Lo (w : BitVec 32) : BitVec 16 :=
  w.truncate 16

@[inline] def unpackBf16Hi (w : BitVec 32) : BitVec 16 :=
  (w >>> 16).truncate 16

theorem unpackBf16Lo_packBf16Pair (lo hi : BitVec 16) :
    unpackBf16Lo (packBf16Pair lo hi) = lo := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hiLt
  simp [unpackBf16Lo, packBf16Pair, hiLt]

theorem unpackBf16Hi_packBf16Pair (lo hi : BitVec 16) :
    unpackBf16Hi (packBf16Pair lo hi) = hi := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hiLt
  have h32 : 16 + i < 32 := by omega
  have hnot16 : ¬(16 + i < 16) := by omega
  simp [unpackBf16Hi, packBf16Pair, hiLt, h32, hnot16]

/-- Encode a natural number into its canonical IEEE-754 binary32 `BitVec 32` (exact for all `n ≤ 2^24`). -/
def natToF32Bits (n : Nat) : BitVec 32 :=
  if n == 0 then 0#32
  else
    let e := Nat.log2 n
    let expField := 127 + e
    let mant :=
      if e ≤ 23 then (n - 2 ^ e) <<< (23 - e)
      else (n - 2 ^ e) >>> (e - 23)
    BitVec.ofNat 32 (expField * 2 ^ 23 + mant)

/-- Encode a natural number into its IEEE-754 BF16 `BitVec 16` (exact for all `n < 256`). -/
def natToBf16Bits (n : Nat) : BitVec 16 :=
  if n == 0 then 0#16
  else
    let e := Nat.log2 n
    let expField := 127 + e
    let mant :=
      if e ≤ 7 then (n - 2 ^ e) <<< (7 - e)
      else (n - 2 ^ e) >>> (e - 7)
    BitVec.ofNat 16 (expField * 2 ^ 7 + mant)

theorem bf16ToF32Bits_nat (n : Nat) (hn : n < 256) :
    bf16ToF32Bits (natToBf16Bits n) = natToF32Bits n := by
  by_cases h0 : n = 0
  · subst h0; rfl
  · have hpos : 0 < n := Nat.pos_of_ne_zero h0
    have hl2_le : Nat.log2 n ≤ 7 := nat_log2_le_of_lt_pow (by simpa using hn)
    have hl2_le23 : Nat.log2 n ≤ 23 := by omega
    have hpow_bounds := nat_pow_log2_le_and_lt hpos
    have hmant_lt : n - 2 ^ Nat.log2 n < 2 ^ Nat.log2 n := by
      have hpow2 : 2 ^ (Nat.log2 n + 1) = 2 ^ Nat.log2 n * 2 := by rw [Nat.pow_succ]
      omega
    have hshift7_lt : (n - 2 ^ Nat.log2 n) <<< (7 - Nat.log2 n) < 2 ^ 7 := by
      rw [Nat.shiftLeft_eq]
      calc (n - 2 ^ Nat.log2 n) * 2 ^ (7 - Nat.log2 n)
          < 2 ^ Nat.log2 n * 2 ^ (7 - Nat.log2 n) :=
            Nat.mul_lt_mul_of_pos_right hmant_lt (Nat.pow_pos (by omega))
        _ = 2 ^ 7 := by rw [← Nat.pow_add, Nat.add_sub_of_le hl2_le]
    have h16lt : (127 + Nat.log2 n) * 2 ^ 7 + (n - 2 ^ Nat.log2 n) <<< (7 - Nat.log2 n) < 2 ^ 16 := by
      have hexp : 127 + Nat.log2 n ≤ 134 := by omega
      calc (127 + Nat.log2 n) * 2 ^ 7 + (n - 2 ^ Nat.log2 n) <<< (7 - Nat.log2 n)
          < 135 * 2 ^ 7 := by omega
        _ < 2 ^ 16 := by decide
    have hbeq : (n == 0) = false := beq_false_of_ne h0
    apply BitVec.eq_of_toNat_eq
    simp only [bf16ToF32Bits, natToBf16Bits, natToF32Bits, hbeq, hl2_le, hl2_le23, ite_true,
      Bool.false_eq_true, ite_false, BitVec.zeroExtend]
    rw [BitVec.toNat_shiftLeft, BitVec.toNat_setWidth, BitVec.toNat_ofNat, BitVec.toNat_ofNat]
    have hmod16 : ((127 + Nat.log2 n) * 2 ^ 7 + (n - 2 ^ Nat.log2 n) <<< (7 - Nat.log2 n)) % 2 ^ 16 =
        (127 + Nat.log2 n) * 2 ^ 7 + (n - 2 ^ Nat.log2 n) <<< (7 - Nat.log2 n) :=
      Nat.mod_eq_of_lt h16lt
    have hmod_ge16 : ((127 + Nat.log2 n) * 2 ^ 7 + (n - 2 ^ Nat.log2 n) <<< (7 - Nat.log2 n)) % 2 ^ 32 =
        (127 + Nat.log2 n) * 2 ^ 7 + (n - 2 ^ Nat.log2 n) <<< (7 - Nat.log2 n) :=
      Nat.mod_eq_of_lt (Nat.lt_trans h16lt (by decide))
    simp only [hmod16]
    rw [Nat.mod_eq_of_lt (Nat.lt_trans h16lt (by decide)), Nat.shiftLeft_eq]
    have hpow23 : 2 ^ 7 * 2 ^ 16 = 2 ^ 23 := by decide
    have hshift23 : (n - 2 ^ Nat.log2 n) <<< (7 - Nat.log2 n) * 2 ^ 16 =
        (n - 2 ^ Nat.log2 n) <<< (23 - Nat.log2 n) := by
      rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.mul_assoc, ← Nat.pow_add,
        show 7 - Nat.log2 n + 16 = 23 - Nat.log2 n by omega]
    have hlhs : ((127 + Nat.log2 n) * 2 ^ 7 + (n - 2 ^ Nat.log2 n) <<< (7 - Nat.log2 n)) * 2 ^ 16 =
        (127 + Nat.log2 n) * 2 ^ 23 + (n - 2 ^ Nat.log2 n) <<< (23 - Nat.log2 n) := by
      rw [Nat.add_mul, Nat.mul_assoc, hpow23, hshift23]
    rw [hlhs]

@[inline] def packF32Fields (sign : Bool) (expField frac : Nat) : BitVec 32 :=
  BitVec.ofNat 32 ((if sign then 2 ^ 31 else 0) + expField * 2 ^ 23 + frac)

@[inline] def f32IsNan (w : BitVec 32) : Bool :=
  ((w.toNat >>> 23) % 256 == 255) && (w.toNat % 2 ^ 23 != 0)

@[inline] def f32IsInf (w : BitVec 32) : Bool :=
  ((w.toNat >>> 23) % 256 == 255) && (w.toNat % 2 ^ 23 == 0)

@[inline] def f32Sign (w : BitVec 32) : Bool :=
  (w.toNat >>> 31) != 0

/-- Decode any non-special IEEE-754 binary32 word to exact dyadic `(sign, significand, exp2)`
representing `(-1)^sign * significand * 2^exp2`. -/
def f32ToDyadic (w : BitVec 32) : Bool × Nat × Int :=
  let u := w.toNat
  let sign := decide (2 ^ 31 ≤ u)
  let expBits := (u >>> 23) % 256
  let frac := u % 2 ^ 23
  if expBits == 0 then
    (sign, frac, -149)
  else
    (sign, 2 ^ 23 + frac, (expBits : Int) - 150)

/-- Normalize and round-to-nearest-even a dyadic value `(sign, sig, exp2)` back into IEEE-754 binary32. -/
def f32FromDyadic (sign : Bool) (sig : Nat) (exp2 : Int) : BitVec 32 :=
  if sig == 0 then 0#32
  else
    let k := Nat.log2 sig
    let biased : Int := exp2 + (k : Int) + 127
    if 255 ≤ biased then
      if sign then 0xFF800000#32 else 0x7F800000#32
    else if biased ≤ 0 then
      if exp2 ≤ -149 then
        let sh := (-149 - exp2).toNat
        let q := sig >>> sh
        let rem := sig % (2 ^ sh)
        let half := 2 ^ (sh - 1)
        let roundUp := if sh == 0 then false else decide (rem > half ∨ (rem = half ∧ q % 2 = 1))
        let sigR := if roundUp then q + 1 else q
        if sigR == 0 then (if sign then 0x80000000#32 else 0#32)
        else if sigR ≥ 2 ^ 23 then packF32Fields sign 1 (sigR - 2 ^ 23)
        else packF32Fields sign 0 sigR
      else
        let sigS := sig <<< (exp2 + 149).toNat
        if sigS ≥ 2 ^ 23 then packF32Fields sign 1 (sigS - 2 ^ 23)
        else packF32Fields sign 0 sigS
    else
      let bNat := biased.toNat
      if k ≤ 23 then
        let sig24 := sig <<< (23 - k)
        packF32Fields sign bNat (sig24 - 2 ^ 23)
      else
        let sh := k - 23
        let q := sig >>> sh
        let rem := sig % (2 ^ sh)
        let half := 2 ^ (sh - 1)
        let roundUp := decide (rem > half ∨ (rem = half ∧ q % 2 = 1))
        let sigR := if roundUp then q + 1 else q
        if sigR ≥ 2 ^ 24 then
          if bNat + 1 ≥ 255 then
            (if sign then 0xFF800000#32 else 0x7F800000#32)
          else
            packF32Fields sign (bNat + 1) 0
        else
          packF32Fields sign bNat (sigR - 2 ^ 23)

/-- IEEE-754 binary32 multiplication (round-to-nearest-even). -/
def f32Mul (a b : BitVec 32) : BitVec 32 :=
  if f32IsNan a || f32IsNan b then 0x7FC00000#32
  else
    let (sa, siga, ea) := f32ToDyadic a
    let (sb, sigb, eb) := f32ToDyadic b
    let s := xor sa sb
    if f32IsInf a then
      if sigb == 0 && !f32IsInf b then 0x7FC00000#32
      else if s then 0xFF800000#32 else 0x7F800000#32
    else if f32IsInf b then
      if siga == 0 then 0x7FC00000#32
      else if s then 0xFF800000#32 else 0x7F800000#32
    else if siga == 0 || sigb == 0 then
      if s then 0x80000000#32 else 0#32
    else
      f32FromDyadic s (siga * sigb) (ea + eb)

/-- IEEE-754 binary32 addition (round-to-nearest-even). -/
def f32Add (a b : BitVec 32) : BitVec 32 :=
  if f32IsNan a || f32IsNan b then 0x7FC00000#32
  else if f32IsInf a && f32IsInf b then
    if f32Sign a == f32Sign b then a else 0x7FC00000#32
  else if f32IsInf a then a
  else if f32IsInf b then b
  else
    let (sa, siga, ea) := f32ToDyadic a
    let (sb, sigb, eb) := f32ToDyadic b
    if siga == 0 && sigb == 0 then
      if sa && sb then 0x80000000#32 else 0#32
    else if siga == 0 then
      f32FromDyadic sb sigb eb
    else if sigb == 0 then
      f32FromDyadic sa siga ea
    else
      let minE := min ea eb
      let aa := siga <<< (ea - minE).toNat
      let bb := sigb <<< (eb - minE).toNat
      if sa == sb then
        f32FromDyadic sa (aa + bb) minE
      else if aa == bb then
        0#32
      else if aa > bb then
        f32FromDyadic sa (aa - bb) minE
      else
        f32FromDyadic sb (bb - aa) minE

/-- IEEE-754 binary32 subtraction `a - b = f32Add a (-b)` (exact sign-bit flip). -/
@[inline] def f32Sub (a b : BitVec 32) : BitVec 32 :=
  f32Add a (b ^^^ 0x80000000#32)

/-- Signalling NaN: exponent all ones, non-zero fraction, quiet bit (bit 22) clear. -/
@[inline] def f32IsSNan (w : BitVec 32) : Bool :=
  f32IsNan w && (w.toNat >>> 22) % 2 == 0

/-- IEEE-754 binary32 maximum under `IEEE_MODE = 1` (`v_max_f32` on RDNA3 with the RSRC1 bits our
descriptor sets): a signalling NaN operand is returned quieted (`w ||| 0x00400000`); otherwise a
quiet NaN loses to a number; `+0.0` ≥ `-0.0`. -/
def f32Max (a b : BitVec 32) : BitVec 32 :=
  if f32IsSNan a then a ||| 0x00400000#32
  else if f32IsSNan b then b ||| 0x00400000#32
  else if f32IsNan a then
    if f32IsNan b then a else b
  else if f32IsNan b then
    a
  else
    let sa := f32Sign a
    let sb := f32Sign b
    let magA := a.toNat % 2 ^ 31
    let magB := b.toNat % 2 ^ 31
    if magA == 0 && magB == 0 then
      if sa && sb then 0x80000000#32 else 0#32
    else if sa != sb then
      if sa then b else a
    else if !sa then
      if magA ≥ magB then a else b
    else
      if magA ≤ magB then a else b

/-- Computable IEEE-754 binary32 reciprocal `1 / a` (with sticky remainder into round-to-nearest-even). -/
def f32Rcp (a : BitVec 32) : BitVec 32 :=
  if f32IsNan a then 0x7FC00000#32
  else
    let (sa, siga, ea) := f32ToDyadic a
    if f32IsInf a then
      if sa then 0x80000000#32 else 0#32
    else if siga == 0 then
      if sa then 0xFF800000#32 else 0x7F800000#32
    else
      let num := 1 <<< 52
      let q := num / siga
      let rem := num % siga
      let sigSticky := if rem == 0 then q <<< 1 else (q <<< 1) ||| 1
      f32FromDyadic sa sigSticky (-ea - 53)

/-- Pure `BitVec 32` base-2 exponential `2^a` (`v_exp_f32`): exact `2^n` on integers and Q30 degree-9
Horner minimax/Taylor expansion on fractional part `f ∈ [0, 1)` (`< 0.5` ULP error). -/
def f32Exp2 (a : BitVec 32) : BitVec 32 :=
  if f32IsNan a then 0x7FC00000#32
  else if f32IsInf a then
    if f32Sign a then 0#32 else 0x7F800000#32
  else if a.toNat % 2 ^ 31 == 0 then
    0x3F800000#32
  else
    let (sa, siga, ea) := f32ToDyadic a
    let k : Int := (Nat.log2 siga : Int)
    if 8 ≤ ea + k then
      if sa then 0#32 else 0x7F800000#32
    else
      let mag24 : Nat :=
        if -24 ≤ ea then siga <<< (ea + 24).toNat
        else
          let sh := (-24 - ea).toNat
          if sh < 32 then siga >>> sh else 0
      let x24 : Int := if sa then -(mag24 : Int) else (mag24 : Int)
      let scale24 : Int := (2 ^ 24 : Int)
      let nInt : Int := x24.ediv scale24
      let f24 : Nat := (x24.emod scale24).toNat
      if f24 == 0 then
        f32FromDyadic false 1 nInt
      else
        let acc := 109
        let acc := 1419 + ((f24 * acc) >>> 24)
        let acc := 16377 + ((f24 * acc) >>> 24)
        let acc := 165394 + ((f24 * acc) >>> 24)
        let acc := 1431680 + ((f24 * acc) >>> 24)
        let acc := 10327387 + ((f24 * acc) >>> 24)
        let acc := 59597083 + ((f24 * acc) >>> 24)
        let acc := 257941248 + ((f24 * acc) >>> 24)
        let acc := 744261118 + ((f24 * acc) >>> 24)
        let res := 1073741824 + ((f24 * acc) >>> 24)
        f32FromDyadic false res (nInt - 30)

/-- Hardware 8-byte mux selector for one output byte of `v_perm_b32(src0, src1, src2)`. -/
@[inline] def vPermByte (src0 src1 : BitVec 32) (sel : Nat) : Nat :=
  let s := sel &&& 0xFF
  if s < 4 then (src1.toNat >>> (8 * s)) &&& 0xFF
  else if s < 8 then (src0.toNat >>> (8 * (s - 4))) &&& 0xFF
  else if s == 8 then if ((src1.toNat >>> 15) &&& 1) == 1 then 0xFF else 0
  else if s == 9 then if ((src1.toNat >>> 31) &&& 1) == 1 then 0xFF else 0
  else if s == 10 then if ((src0.toNat >>> 15) &&& 1) == 1 then 0xFF else 0
  else if s == 11 then if ((src0.toNat >>> 31) &&& 1) == 1 then 0xFF else 0
  else if s == 12 then 0
  else 0xFF

/-- Exact RDNA3/CDNA3 `v_perm_b32(src0, src1, src2)` 8-byte permutation. -/
def vPermB32 (src0 src1 src2 : BitVec 32) : BitVec 32 :=
  let s := src2.toNat
  let b0 := vPermByte src0 src1 s
  let b1 := vPermByte src0 src1 (s >>> 8)
  let b2 := vPermByte src0 src1 (s >>> 16)
  let b3 := vPermByte src0 src1 (s >>> 24)
  BitVec.ofNat 32 (b0 ||| (b1 <<< 8) ||| (b2 <<< 16) ||| (b3 <<< 24))

theorem vPermB32_packBf16Pair (sOdd sEven : BitVec 32) :
    vPermB32 sOdd sEven 0x07060302#32 =
      packBf16Pair (sEven.extractLsb' 16 16) (sOdd.extractLsb' 16 16) := by
  have hMod : (0x07060302#32 : BitVec 32).toNat = 0x07060302 := by decide
  have h255 : ∀ k : Nat, k < 8 → Nat.testBit 255 k = true := fun k hk => by
    match k with
    | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 => decide
    | _ + 8 => omega
  have h255_ge : ∀ k : Nat, 8 ≤ k → Nat.testBit 255 k = false := fun k hk =>
    Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by decide : 255 < 2 ^ 8) (Nat.pow_le_pow_right (by omega) hk))
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  unfold vPermB32 vPermByte packBf16Pair
  simp only [hMod]
  have h16e : sEven.extractLsb' 16 16 = (sEven >>> 16).truncate 16 := rfl
  have h16o : sOdd.extractLsb' 16 16 = (sOdd >>> 16).truncate 16 := rfl
  rw [h16e, h16o]
  simp only [BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_ofNat,
    BitVec.getLsbD_setWidth,
    Nat.testBit_or, Nat.testBit_shiftLeft,
    hi, decide_true, Bool.true_and]
  rcases Nat.lt_or_ge i 8 with h8 | h8
  · have ht := h255 i h8
    have h16 : i < 16 := by omega
    have h1 : ¬ 8 ≤ i := by omega
    have h2 : ¬ 16 ≤ i := by omega
    have h3 : ¬ 24 ≤ i := by omega
    simp [h16, h1, h2, h3, ht, Nat.add_comm, BitVec.getLsbD]
  · rcases Nat.lt_or_ge i 16 with h16 | h16
    · have ht := h255 (i - 8) (by omega)
      have hf0 := h255_ge i h8
      have h1 : ¬ 16 ≤ i := by omega
      have h2 : ¬ 24 ≤ i := by omega
      have hsub : 24 + (i - 8) = 16 + i := by omega
      simp [h8, h16, h1, h2, ht, hf0, hsub, Nat.add_comm, BitVec.getLsbD]
    · rcases Nat.lt_or_ge i 24 with h24 | h24
      · have ht := h255 (i - 16) (by omega)
        have hf0 := h255_ge i (by omega)
        have hf1 := h255_ge (i - 8) (by omega)
        have h3 : ¬ 24 ≤ i := by omega
        have hnot16 : ¬ i < 16 := by omega
        have hlt16 : i - 16 < 16 := by omega
        have hsub32 : i - 16 < 32 := by omega
        simp [h8, h16, h3, hnot16, hlt16, hsub32, ht, hf0, hf1, BitVec.getLsbD]
      · have ht := h255 (i - 24) (by omega)
        have hf0 := h255_ge i (by omega)
        have hf1 := h255_ge (i - 8) (by omega)
        have hf2 := h255_ge (i - 16) (by omega)
        have hnot16 : ¬ i < 16 := by omega
        have hlt16 : i - 16 < 16 := by omega
        have hsub32 : i - 16 < 32 := by omega
        have hsub : 24 + (i - 24) = 16 + (i - 16) := by omega
        simp [h8, h16, h24, hnot16, hlt16, hsub32, ht, hf0, hf1, hf2, hsub, BitVec.getLsbD]

/-- RDNA3/CDNA3 `ds_swizzle_b32` bit-mode lane permutation (offset bits `[14:0]` = `(xor << 10) | (or << 5) | and`). -/
@[inline] def dsSwizzleBitMode (offset l : Nat) : Nat :=
  ((l &&& (offset &&& 0x1F)) ||| ((offset >>> 5) &&& 0x1F)) ^^^ ((offset >>> 10) &&& 0x1F)

private theorem natToF32Bits_fields {n : Nat} (hn0 : 0 < n) (hn : n < 2 ^ 24) :
    let e := Nat.log2 n
    let expField := 127 + e
    let mant := (n - 2 ^ e) <<< (23 - e)
    e ≤ 23 ∧
    mant < 2 ^ 23 ∧
    expField < 255 ∧
    expField * 2 ^ 23 + mant < 2 ^ 31 ∧
    (natToF32Bits n).toNat = expField * 2 ^ 23 + mant := by
  have he : Nat.log2 n ≤ 23 := nat_log2_le_of_lt_pow (by simpa using hn)
  have hbounds := nat_pow_log2_le_and_lt hn0
  have hdiff : n - 2 ^ Nat.log2 n < 2 ^ Nat.log2 n := by
    have h2 : 2 ^ (Nat.log2 n + 1) = 2 ^ Nat.log2 n * 2 := Nat.pow_succ ..
    omega
  have hmant : (n - 2 ^ Nat.log2 n) <<< (23 - Nat.log2 n) < 2 ^ 23 := by
    rw [Nat.shiftLeft_eq]
    calc (n - 2 ^ Nat.log2 n) * 2 ^ (23 - Nat.log2 n)
        < 2 ^ Nat.log2 n * 2 ^ (23 - Nat.log2 n) :=
          Nat.mul_lt_mul_of_pos_right hdiff (Nat.pow_pos (by omega))
      _ = 2 ^ 23 := by rw [← Nat.pow_add, Nat.add_sub_of_le he]
  have hexp : 127 + Nat.log2 n < 255 := by omega
  have hval : (127 + Nat.log2 n) * 2 ^ 23 + (n - 2 ^ Nat.log2 n) <<< (23 - Nat.log2 n) < 2 ^ 31 := by
    have hexp_le : 127 + Nat.log2 n ≤ 150 := by omega
    calc (127 + Nat.log2 n) * 2 ^ 23 + (n - 2 ^ Nat.log2 n) <<< (23 - Nat.log2 n)
        < 151 * 2 ^ 23 := by omega
      _ < 2 ^ 31 := by decide
  have hbeq : (n == 0) = false := beq_false_of_ne (Nat.ne_of_gt hn0)
  have hto : (natToF32Bits n).toNat =
      (127 + Nat.log2 n) * 2 ^ 23 + (n - 2 ^ Nat.log2 n) <<< (23 - Nat.log2 n) := by
    simp only [natToF32Bits, hbeq, he, ite_true, Bool.false_eq_true, ite_false, BitVec.toNat_ofNat]
    exact Nat.mod_eq_of_lt (Nat.lt_trans hval (by decide))
  exact ⟨he, hmant, hexp, hval, hto⟩

private theorem natToF32Bits_not_nan_not_inf {n : Nat} (hn : n < 2 ^ 24) :
    f32IsNan (natToF32Bits n) = false ∧ f32IsInf (natToF32Bits n) = false := by
  by_cases h0 : n = 0
  · subst h0; decide
  · have hn0 : 0 < n := Nat.pos_of_ne_zero h0
    rcases natToF32Bits_fields hn0 hn with ⟨_, hmant, hexp, _, hto⟩
    have hdiv : (natToF32Bits n).toNat >>> 23 = 127 + Nat.log2 n := by
      rw [hto, Nat.shiftRight_eq_div_pow, Nat.add_comm, Nat.add_mul_div_right _ _ (by decide),
        Nat.div_eq_of_lt hmant, Nat.zero_add]
    have hlt255 : (natToF32Bits n).toNat >>> 23 % 256 < 255 := by
      rw [hdiv, Nat.mod_eq_of_lt (Nat.lt_trans hexp (by omega))]
      exact hexp
    have hne : ((natToF32Bits n).toNat >>> 23 % 256 == 255) = false :=
      beq_false_of_ne (Nat.ne_of_lt hlt255)
    simp [f32IsNan, f32IsInf, hne]

private theorem f32IsNan_zero : f32IsNan 0#32 = false := by decide
private theorem f32IsInf_zero : f32IsInf 0#32 = false := by decide
private theorem f32Sign_zero : f32Sign 0#32 = false := by decide
private theorem f32ToDyadic_zero : f32ToDyadic 0#32 = (false, 0, -149) := by decide
private theorem natToF32Bits_zero : natToF32Bits 0 = 0#32 := by decide

private theorem f32ToDyadic_natToF32Bits {n : Nat} (hn0 : 0 < n) (hn : n < 2 ^ 24) :
    f32ToDyadic (natToF32Bits n) =
      (false, n <<< (23 - Nat.log2 n), -((23 - Nat.log2 n : Nat) : Int)) := by
  rcases natToF32Bits_fields hn0 hn with ⟨he, hmant, hexp, hval, hto⟩
  have hpow_le : 2 ^ Nat.log2 n ≤ n := Nat.log2_self_le (Nat.ne_of_gt hn0)
  have hsig_eq : 2 ^ 23 + (n - 2 ^ Nat.log2 n) <<< (23 - Nat.log2 n) =
      n <<< (23 - Nat.log2 n) := by
    rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq]
    have hp : 2 ^ 23 = 2 ^ Nat.log2 n * 2 ^ (23 - Nat.log2 n) := by
      rw [← Nat.pow_add, Nat.add_sub_of_le he]
    rw [hp, ← Nat.add_mul, Nat.add_sub_of_le hpow_le]
  have hu_lt : ¬(2 ^ 31 ≤ (natToF32Bits n).toNat) := by rw [hto]; omega
  have hexpBits : ((natToF32Bits n).toNat >>> 23) % 256 = 127 + Nat.log2 n := by
    rw [hto, Nat.shiftRight_eq_div_pow, Nat.add_comm, Nat.add_mul_div_right _ _ (by decide),
      Nat.div_eq_of_lt hmant, Nat.zero_add, Nat.mod_eq_of_lt (Nat.lt_trans hexp (by omega))]
  have hfrac : (natToF32Bits n).toNat % 2 ^ 23 = (n - 2 ^ Nat.log2 n) <<< (23 - Nat.log2 n) := by
    rw [hto, Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hmant]
  have hexp_ne0 : ((127 + Nat.log2 n) == 0) = false := beq_false_of_ne (by omega)
  have hint : ((127 + Nat.log2 n : Nat) : Int) - 150 = -((23 - Nat.log2 n : Nat) : Int) := by
    omega
  simp only [f32ToDyadic, hu_lt, hexpBits, hfrac, decide_false, hexp_ne0, Bool.false_eq_true,
    ite_false, hsig_eq, hint]

private theorem f32ToDyadic_fst_natToF32Bits (n : Nat) (hn : n < 2 ^ 24) :
    (f32ToDyadic (natToF32Bits n)).1 = false := by
  by_cases h0 : n = 0
  · subst h0; rw [natToF32Bits_zero, f32ToDyadic_zero]
  · rw [f32ToDyadic_natToF32Bits (Nat.pos_of_ne_zero h0) hn]

private theorem f32FromDyadic_nat_shift {n s : Nat} (hn : n < 2 ^ 24) :
    f32FromDyadic false (n <<< s) (-(s : Int)) = natToF32Bits n := by
  by_cases h0 : n = 0
  · subst h0
    simp [f32FromDyadic, natToF32Bits]
  · have hn0 : 0 < n := Nat.pos_of_ne_zero h0
    have he : Nat.log2 n ≤ 23 := nat_log2_le_of_lt_pow (by simpa using hn)
    have hpow_le : 2 ^ Nat.log2 n ≤ n := Nat.log2_self_le h0
    have hs_pos : 0 < n <<< s := by rw [Nat.shiftLeft_eq]; exact Nat.mul_pos hn0 (Nat.pow_pos (by omega))
    have hs_ne0 : ((n <<< s) == 0) = false := beq_false_of_ne (Nat.ne_of_gt hs_pos)
    have hlog : Nat.log2 (n <<< s) = Nat.log2 n + s := nat_log2_shiftLeft hn0
    have hbiased_eq : -(s : Int) + ((Nat.log2 (n <<< s) : Nat) : Int) + 127 =
        ((127 + Nat.log2 n : Nat) : Int) := by
      rw [hlog]; omega
    have hnot_hi : ¬((255 : Int) ≤ ((127 + Nat.log2 n : Nat) : Int)) := by omega
    have hnot_lo : ¬(((127 + Nat.log2 n : Nat) : Int) ≤ 0) := by omega
    have hbeq : (n == 0) = false := beq_false_of_ne h0
    have hbnat : ((127 + Nat.log2 n : Nat) : Int).toNat = 127 + Nat.log2 n := by omega
    unfold f32FromDyadic
    simp only [hs_ne0, Bool.false_eq_true, ite_false, hbiased_eq, hnot_hi, hnot_lo]
    rw [hlog]
    by_cases hkle : Nat.log2 n + s ≤ 23
    · have hsig24 : (n <<< s) <<< (23 - (Nat.log2 n + s)) = n <<< (23 - Nat.log2 n) := by
        rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.mul_assoc, ← Nat.pow_add,
          show s + (23 - (Nat.log2 n + s)) = 23 - Nat.log2 n by omega]
      have hsub : n <<< (23 - Nat.log2 n) - 2 ^ 23 = (n - 2 ^ Nat.log2 n) <<< (23 - Nat.log2 n) := by
        rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq]
        have hp : 2 ^ 23 = 2 ^ Nat.log2 n * 2 ^ (23 - Nat.log2 n) := by
          rw [← Nat.pow_add, Nat.add_sub_of_le he]
        rw [hp, ← Nat.sub_mul]
      simp only [hkle, ite_true, hsig24, hsub, hbnat, packF32Fields, natToF32Bits, hbeq, he,
        Bool.false_eq_true, ite_false, Nat.zero_add]
    · have hkgt : 23 < Nat.log2 n + s := by omega
      have hsh_le : Nat.log2 n + s - 23 ≤ s := by omega
      have hrem_zero : (n <<< s) % 2 ^ (Nat.log2 n + s - 23) = 0 := by
        rw [Nat.shiftLeft_eq]
        have hp : 2 ^ s = 2 ^ (s - (Nat.log2 n + s - 23)) * 2 ^ (Nat.log2 n + s - 23) := by
          rw [← Nat.pow_add, Nat.sub_add_cancel hsh_le]
        rw [hp, ← Nat.mul_assoc, Nat.mul_mod_left]
      have hhalf_pos : 0 < 2 ^ (Nat.log2 n + s - 23 - 1) := Nat.pow_pos (by omega)
      have hq_eq : (n <<< s) >>> (Nat.log2 n + s - 23) = n <<< (23 - Nat.log2 n) := by
        rw [Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow, Nat.shiftLeft_eq]
        have hp : 2 ^ s = 2 ^ (23 - Nat.log2 n) * 2 ^ (Nat.log2 n + s - 23) := by
          rw [← Nat.pow_add, show (23 - Nat.log2 n) + (Nat.log2 n + s - 23) = s by omega]
        rw [hp, ← Nat.mul_assoc, Nat.mul_div_cancel _ (Nat.pow_pos (by omega))]
      have hlt24 : n <<< (23 - Nat.log2 n) < 2 ^ 24 := by
        rw [Nat.shiftLeft_eq]
        have hlt2 : n < 2 ^ (Nat.log2 n + 1) := Nat.lt_log2_self
        calc n * 2 ^ (23 - Nat.log2 n)
            < 2 ^ (Nat.log2 n + 1) * 2 ^ (23 - Nat.log2 n) :=
              Nat.mul_lt_mul_of_pos_right hlt2 (Nat.pow_pos (by omega))
          _ = 2 ^ 24 := by rw [← Nat.pow_add, show Nat.log2 n + 1 + (23 - Nat.log2 n) = 24 by omega]
      have hround_false : decide ((n <<< s) % 2 ^ (Nat.log2 n + s - 23) > 2 ^ (Nat.log2 n + s - 23 - 1) ∨
          ((n <<< s) % 2 ^ (Nat.log2 n + s - 23) = 2 ^ (Nat.log2 n + s - 23 - 1) ∧
          ((n <<< s) >>> (Nat.log2 n + s - 23)) % 2 = 1)) = false := by
        rw [hrem_zero]
        exact decide_eq_false (by omega)
      have hsub : n <<< (23 - Nat.log2 n) - 2 ^ 23 = (n - 2 ^ Nat.log2 n) <<< (23 - Nat.log2 n) := by
        rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq]
        have hp : 2 ^ 23 = 2 ^ Nat.log2 n * 2 ^ (23 - Nat.log2 n) := by
          rw [← Nat.pow_add, Nat.add_sub_of_le he]
        rw [hp, ← Nat.sub_mul]
      have hnot24 : ¬(n <<< (23 - Nat.log2 n) ≥ 2 ^ 24) := by omega
      simp only [hkle, ite_false]
      rw [hround_false, hq_eq]
      simp only [Bool.false_eq_true, ite_false, hnot24, hsub, hbnat, packF32Fields, natToF32Bits,
        hbeq, he, ite_true, Nat.zero_add]

theorem f32Mul_nat (a b : Nat) (ha : a < 2 ^ 24) (hb : b < 2 ^ 24) (hab : a * b < 2 ^ 24) :
    f32Mul (natToF32Bits a) (natToF32Bits b) = natToF32Bits (a * b) := by
  rcases natToF32Bits_not_nan_not_inf ha with ⟨hnanA, hinfA⟩
  rcases natToF32Bits_not_nan_not_inf hb with ⟨hnanB, hinfB⟩
  by_cases ha0 : a = 0
  · subst ha0
    rw [natToF32Bits_zero, Nat.zero_mul, natToF32Bits_zero]
    have hsb := f32ToDyadic_fst_natToF32Bits b hb
    unfold f32Mul
    rw [f32IsNan_zero, f32IsInf_zero, f32ToDyadic_zero]
    simp only [hnanB, hinfB, hsb, Bool.or_false, Bool.false_eq_true, ite_false,
      beq_self_eq_true, Bool.true_or, ite_true, Bool.false_xor]
  · by_cases hb0 : b = 0
    · subst hb0
      rw [natToF32Bits_zero, Nat.mul_zero, natToF32Bits_zero]
      have hsa := f32ToDyadic_fst_natToF32Bits a ha
      unfold f32Mul
      rw [f32IsNan_zero, f32IsInf_zero, f32ToDyadic_zero]
      simp only [hnanA, hinfA, hsa, Bool.or_false, Bool.false_eq_true, ite_false,
        beq_self_eq_true, Bool.or_true, ite_true, Bool.false_xor]
    · have haPos : 0 < a := Nat.pos_of_ne_zero ha0
      have hbPos : 0 < b := Nat.pos_of_ne_zero hb0
      have hsigaPos : 0 < a <<< (23 - Nat.log2 a) := by
        rw [Nat.shiftLeft_eq]; exact Nat.mul_pos haPos (Nat.pow_pos (by omega))
      have hsigbPos : 0 < b <<< (23 - Nat.log2 b) := by
        rw [Nat.shiftLeft_eq]; exact Nat.mul_pos hbPos (Nat.pow_pos (by omega))
      have haNe : (a <<< (23 - Nat.log2 a) == 0) = false := beq_false_of_ne (Nat.ne_of_gt hsigaPos)
      have hbNe : (b <<< (23 - Nat.log2 b) == 0) = false := beq_false_of_ne (Nat.ne_of_gt hsigbPos)
      unfold f32Mul
      simp only [hnanA, hnanB, hinfA, hinfB, Bool.or_false, Bool.false_eq_true, ite_false]
      rw [f32ToDyadic_natToF32Bits haPos ha, f32ToDyadic_natToF32Bits hbPos hb]
      simp only [haNe, hbNe, Bool.or_false, Bool.false_eq_true, ite_false, Bool.false_xor]
      have hmul_shift : (a <<< (23 - Nat.log2 a)) * (b <<< (23 - Nat.log2 b)) =
          (a * b) <<< ((23 - Nat.log2 a) + (23 - Nat.log2 b)) := by
        rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.pow_add]
        exact Nat.mul_mul_mul_comm _ _ _ _
      have hexp_sum : (-((23 - Nat.log2 a : Nat) : Int)) + (-((23 - Nat.log2 b : Nat) : Int)) =
          -(((23 - Nat.log2 a) + (23 - Nat.log2 b) : Nat) : Int) := by omega
      rw [hmul_shift, hexp_sum]
      exact f32FromDyadic_nat_shift hab

theorem f32Add_nat (a b : Nat) (ha : a < 2 ^ 24) (hb : b < 2 ^ 24) (hab : a + b < 2 ^ 24) :
    f32Add (natToF32Bits a) (natToF32Bits b) = natToF32Bits (a + b) := by
  rcases natToF32Bits_not_nan_not_inf ha with ⟨hnanA, hinfA⟩
  rcases natToF32Bits_not_nan_not_inf hb with ⟨hnanB, hinfB⟩
  by_cases ha0 : a = 0
  · subst ha0
    by_cases hb0 : b = 0
    · subst hb0
      rw [Nat.zero_add, natToF32Bits_zero]
      decide
    · have hbPos : 0 < b := Nat.pos_of_ne_zero hb0
      have hsigbPos : 0 < b <<< (23 - Nat.log2 b) := by
        rw [Nat.shiftLeft_eq]; exact Nat.mul_pos hbPos (Nat.pow_pos (by omega))
      have hbNe : (b <<< (23 - Nat.log2 b) == 0) = false := beq_false_of_ne (Nat.ne_of_gt hsigbPos)
      rw [Nat.zero_add, natToF32Bits_zero]
      unfold f32Add
      rw [f32IsNan_zero, f32IsInf_zero, f32ToDyadic_zero]
      simp only [hnanB, hinfB, Bool.or_false, Bool.false_and, Bool.false_eq_true, ite_false]
      rw [f32ToDyadic_natToF32Bits hbPos hb]
      simp only [hbNe, beq_self_eq_true, Bool.true_and, Bool.false_eq_true, ite_false, ite_true]
      exact f32FromDyadic_nat_shift hb
  · by_cases hb0 : b = 0
    · subst hb0
      have haPos : 0 < a := Nat.pos_of_ne_zero ha0
      have hsigaPos : 0 < a <<< (23 - Nat.log2 a) := by
        rw [Nat.shiftLeft_eq]; exact Nat.mul_pos haPos (Nat.pow_pos (by omega))
      have haNe : (a <<< (23 - Nat.log2 a) == 0) = false := beq_false_of_ne (Nat.ne_of_gt hsigaPos)
      rw [Nat.add_zero, natToF32Bits_zero]
      unfold f32Add
      rw [f32IsNan_zero, f32IsInf_zero, f32ToDyadic_zero]
      simp only [hnanA, hinfA, Bool.or_false, Bool.false_and, Bool.false_eq_true, ite_false]
      rw [f32ToDyadic_natToF32Bits haPos ha]
      simp only [haNe, beq_self_eq_true, Bool.false_and, Bool.false_eq_true, ite_false, ite_true]
      exact f32FromDyadic_nat_shift ha
    · have haPos : 0 < a := Nat.pos_of_ne_zero ha0
      have hbPos : 0 < b := Nat.pos_of_ne_zero hb0
      have hsigaPos : 0 < a <<< (23 - Nat.log2 a) := by
        rw [Nat.shiftLeft_eq]; exact Nat.mul_pos haPos (Nat.pow_pos (by omega))
      have hsigbPos : 0 < b <<< (23 - Nat.log2 b) := by
        rw [Nat.shiftLeft_eq]; exact Nat.mul_pos hbPos (Nat.pow_pos (by omega))
      have haNe : (a <<< (23 - Nat.log2 a) == 0) = false := beq_false_of_ne (Nat.ne_of_gt hsigaPos)
      have hbNe : (b <<< (23 - Nat.log2 b) == 0) = false := beq_false_of_ne (Nat.ne_of_gt hsigbPos)
      unfold f32Add
      simp only [hnanA, hnanB, hinfA, hinfB, Bool.or_false, Bool.false_eq_true, ite_false]
      rw [f32ToDyadic_natToF32Bits haPos ha, f32ToDyadic_natToF32Bits hbPos hb]
      simp only [haNe, hbNe, Bool.and_self, Bool.false_eq_true, ite_false, beq_self_eq_true, ite_true]
      let ea := 23 - Nat.log2 a
      let eb := 23 - Nat.log2 b
      let maxE := max ea eb
      have hmin : min (-(ea : Int)) (-(eb : Int)) = -(maxE : Int) := by omega
      have hda : (-(ea : Int) - min (-(ea : Int)) (-(eb : Int))).toNat = maxE - ea := by omega
      have hdb : (-(eb : Int) - min (-(ea : Int)) (-(eb : Int))).toNat = maxE - eb := by omega
      have hshA : (a <<< ea) <<< (-(ea : Int) - min (-(ea : Int)) (-(eb : Int))).toNat = a <<< maxE := by
        rw [hda, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.mul_assoc, ← Nat.pow_add,
          Nat.add_sub_of_le (Nat.le_max_left ea eb)]
      have hshB : (b <<< eb) <<< (-(eb : Int) - min (-(ea : Int)) (-(eb : Int))).toNat = b <<< maxE := by
        rw [hdb, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.mul_assoc, ← Nat.pow_add,
          Nat.add_sub_of_le (Nat.le_max_right ea eb)]
      have hadd_shift : a <<< maxE + b <<< maxE = (a + b) <<< maxE := by
        rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.add_mul]
      rw [hshA, hshB, hmin, hadd_shift]
      exact f32FromDyadic_nat_shift hab

/-- Exact doubly-rounded `f32Add (f32Mul a b) c` (the `v_mul_f32` + `v_add_f32` pair) on integers
`< 2 ^ 24`. -/
theorem f32AddMul_nat (a b c : Nat)
    (ha : a < 2 ^ 24) (hb : b < 2 ^ 24) (habc : a * b + c < 2 ^ 24) :
    f32Add (f32Mul (natToF32Bits a) (natToF32Bits b)) (natToF32Bits c) =
      natToF32Bits (a * b + c) := by
  have hab : a * b < 2 ^ 24 := by omega
  have hc : c < 2 ^ 24 := by omega
  rw [f32Mul_nat a b ha hb hab, f32Add_nat (a * b) c hab hc habc]

-- ---------------------------------------------------------------------------
-- Single-Rounding IEEE-754 Fused Multiply-Add (`v_fma_f32`)
-- ---------------------------------------------------------------------------

/-- Exact signed dyadic sum `(-1)^sa siga 2^ea + (-1)^sb sigb 2^eb`, rounded ONCE to binary32
(round-to-nearest-even; an exact zero of two non-zero operands is `+0`, two zero operands give `-0`
only if both are `-0`). -/
def f32DyadicSum (sa : Bool) (siga : Nat) (ea : Int) (sb : Bool) (sigb : Nat) (eb : Int) :
    BitVec 32 :=
  if siga == 0 && sigb == 0 then
    if sa && sb then 0x80000000#32 else 0#32
  else if siga == 0 then
    f32FromDyadic sb sigb eb
  else if sigb == 0 then
    f32FromDyadic sa siga ea
  else
    let minE := min ea eb
    let aa := siga <<< (ea - minE).toNat
    let bb := sigb <<< (eb - minE).toNat
    if sa == sb then
      f32FromDyadic sa (aa + bb) minE
    else if aa == bb then
      0#32
    else if aa > bb then
      f32FromDyadic sa (aa - bb) minE
    else
      f32FromDyadic sb (bb - aa) minE

/-- IEEE-754 binary32 fused multiply-add `a * b + c` with a SINGLE rounding of the exact value
(`v_fma_f32`, round-to-nearest-even, denormals preserved). The product significand (at most 48
bits) is kept exact before the aligned addition. -/
def f32Fma (a b c : BitVec 32) : BitVec 32 :=
  if f32IsNan a || f32IsNan b || f32IsNan c then 0x7FC00000#32
  else
    let da := f32ToDyadic a
    let db := f32ToDyadic b
    let dc := f32ToDyadic c
    let sp := xor da.1 db.1
    if (f32IsInf a && (db.2.1 == 0 && !f32IsInf b)) ||
        (f32IsInf b && (da.2.1 == 0 && !f32IsInf a)) then 0x7FC00000#32
    else if f32IsInf a || f32IsInf b then
      if f32IsInf c && (f32Sign c != sp) then 0x7FC00000#32
      else if sp then 0xFF800000#32 else 0x7F800000#32
    else if f32IsInf c then c
    else f32DyadicSum sp (da.2.1 * db.2.1) (da.2.2 + db.2.2) dc.1 dc.2.1 dc.2.2

private theorem f32ToDyadic_natToF32Bits_shift (n : Nat) (hn : n < 2 ^ 24) :
    ∃ s : Nat, f32ToDyadic (natToF32Bits n) = (false, n <<< s, -(s : Int)) := by
  by_cases h0 : n = 0
  · subst h0
    exact ⟨149, by rw [natToF32Bits_zero, f32ToDyadic_zero, Nat.zero_shiftLeft]; rfl⟩
  · exact ⟨_, f32ToDyadic_natToF32Bits (Nat.pos_of_ne_zero h0) hn⟩

private theorem f32DyadicSum_nat (x y s t : Nat) (hxy : x + y < 2 ^ 24) :
    f32DyadicSum false (x <<< s) (-(s : Int)) false (y <<< t) (-(t : Int)) =
      natToF32Bits (x + y) := by
  by_cases hx0 : x = 0
  · subst hx0
    by_cases hy0 : y = 0
    · subst hy0
      simp [f32DyadicSum, Nat.zero_shiftLeft, natToF32Bits_zero]
    · have hyt : 0 < y <<< t := by
        rw [Nat.shiftLeft_eq]; exact Nat.mul_pos (Nat.pos_of_ne_zero hy0) (Nat.pow_pos (by omega))
      have hyNe : (y <<< t == 0) = false := beq_false_of_ne (Nat.ne_of_gt hyt)
      unfold f32DyadicSum
      simp only [Nat.zero_shiftLeft, beq_self_eq_true, hyNe, Bool.true_and, Bool.false_eq_true,
        ite_false, ite_true, Nat.zero_add]
      exact f32FromDyadic_nat_shift (by omega)
  · have hxs : 0 < x <<< s := by
      rw [Nat.shiftLeft_eq]; exact Nat.mul_pos (Nat.pos_of_ne_zero hx0) (Nat.pow_pos (by omega))
    have hxNe : (x <<< s == 0) = false := beq_false_of_ne (Nat.ne_of_gt hxs)
    by_cases hy0 : y = 0
    · subst hy0
      unfold f32DyadicSum
      simp only [Nat.zero_shiftLeft, beq_self_eq_true, hxNe, Bool.false_and, Bool.false_eq_true,
        ite_false, ite_true, Nat.add_zero]
      exact f32FromDyadic_nat_shift (by omega)
    · have hyt : 0 < y <<< t := by
        rw [Nat.shiftLeft_eq]; exact Nat.mul_pos (Nat.pos_of_ne_zero hy0) (Nat.pow_pos (by omega))
      have hyNe : (y <<< t == 0) = false := beq_false_of_ne (Nat.ne_of_gt hyt)
      unfold f32DyadicSum
      simp only [hxNe, hyNe, Bool.and_self, Bool.false_eq_true, ite_false, beq_self_eq_true,
        ite_true]
      have hmin : min (-(s : Int)) (-(t : Int)) = -((max s t : Nat) : Int) := by omega
      have hda : (-(s : Int) - min (-(s : Int)) (-(t : Int))).toNat = max s t - s := by omega
      have hdb : (-(t : Int) - min (-(s : Int)) (-(t : Int))).toNat = max s t - t := by omega
      have hshA : (x <<< s) <<< (-(s : Int) - min (-(s : Int)) (-(t : Int))).toNat =
          x <<< max s t := by
        rw [hda, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.mul_assoc, ← Nat.pow_add,
          Nat.add_sub_of_le (Nat.le_max_left s t)]
      have hshB : (y <<< t) <<< (-(t : Int) - min (-(s : Int)) (-(t : Int))).toNat =
          y <<< max s t := by
        rw [hdb, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.mul_assoc, ← Nat.pow_add,
          Nat.add_sub_of_le (Nat.le_max_right s t)]
      have hadd : x <<< max s t + y <<< max s t = (x + y) <<< max s t := by
        rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.add_mul]
      rw [hshA, hshB, hmin, hadd]
      exact f32FromDyadic_nat_shift hxy

/-- Exact single-rounding IEEE-754 FP32 FMA (`f32Fma`, `v_fma_f32`) on integers `< 2 ^ 24`. -/
theorem f32Fma_nat (a b c : Nat)
    (ha : a < 2 ^ 24) (hb : b < 2 ^ 24) (habc : a * b + c < 2 ^ 24) :
    f32Fma (natToF32Bits a) (natToF32Bits b) (natToF32Bits c) = natToF32Bits (a * b + c) := by
  have hc : c < 2 ^ 24 := by omega
  rcases natToF32Bits_not_nan_not_inf ha with ⟨hnA, hiA⟩
  rcases natToF32Bits_not_nan_not_inf hb with ⟨hnB, hiB⟩
  rcases natToF32Bits_not_nan_not_inf hc with ⟨hnC, hiC⟩
  obtain ⟨sa, hA⟩ := f32ToDyadic_natToF32Bits_shift a ha
  obtain ⟨sb, hB⟩ := f32ToDyadic_natToF32Bits_shift b hb
  obtain ⟨sc, hC⟩ := f32ToDyadic_natToF32Bits_shift c hc
  unfold f32Fma
  simp only [hnA, hnB, hnC, hiA, hiB, hiC, Bool.or_false, Bool.false_and,
    Bool.false_eq_true, ite_false, hA, hB, hC, Bool.xor_false]
  have hprod : (a <<< sa) * (b <<< sb) = (a * b) <<< (sa + sb) := by
    rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.pow_add]
    exact Nat.mul_mul_mul_comm _ _ _ _
  have hexp : -(sa : Int) + -(sb : Int) = -((sa + sb : Nat) : Int) := by omega
  rw [hprod, hexp]
  exact f32DyadicSum_nat (a * b) c (sa + sb) sc habc

-- ---------------------------------------------------------------------------
-- Hardware-Faithful RDNA3 Wave32 `v_wmma_f32_16x16x16_bf16` Semantics
-- ---------------------------------------------------------------------------

/-- 16-element BF16 × BF16 -> FP32 dot product accumulation matching `v_wmma_f32_16x16x16_bf16`. -/
def wmmaDot16Bf16F32 (aRow bCol : Fin 16 → BitVec 16) (acc : BitVec 32) : BitVec 32 :=
  (List.finRange 16).foldl
    (fun cur k => f32Add cur (f32Mul (bf16ToF32Bits (aRow k)) (bf16ToF32Bits (bCol k))))
    acc

private theorem foldl_wmma_nat (A B : Fin 16 → Nat)
    (hA : ∀ k, A k < 256) (hB : ∀ k, B k < 256) :
    ∀ (ks : List (Fin 16)) (c0 : Nat),
      c0 + ks.foldl (fun s k => s + A k * B k) 0 < 2 ^ 24 →
      ks.foldl (fun cur k => f32Add cur
        (f32Mul (bf16ToF32Bits (natToBf16Bits (A k))) (bf16ToF32Bits (natToBf16Bits (B k)))))
        (natToF32Bits c0) =
      natToF32Bits (c0 + ks.foldl (fun s k => s + A k * B k) 0)
  | [], c0, _ => by simp
  | k :: rest, c0, htot => by
      have hsum_add : ∀ (l : List (Fin 16)) (init : Nat),
          l.foldl (fun s j => s + A j * B j) init =
            init + l.foldl (fun s j => s + A j * B j) 0 := by
        intro l
        induction l with
        | nil => intro init; simp
        | cons x xs ihx =>
            intro init
            simp only [List.foldl_cons, Nat.zero_add]
            rw [ihx (init + A x * B x), ihx (A x * B x)]
            omega
      simp only [List.foldl_cons, Nat.zero_add] at htot ⊢
      rw [hsum_add rest (A k * B k)] at htot
      have hc0 : c0 < 2 ^ 24 := by omega
      have hak : A k < 2 ^ 24 := Nat.lt_trans (hA k) (by decide)
      have hbk : B k < 2 ^ 24 := Nat.lt_trans (hB k) (by decide)
      have hprod : A k * B k < 2 ^ 24 := by
        have h1 := hA k
        have h2 := hB k
        have hm : A k * B k < 256 * 256 := Nat.mul_lt_mul'' h1 h2
        omega
      have hstep : c0 + A k * B k < 2 ^ 24 := by omega
      rw [bf16ToF32Bits_nat (A k) (hA k), bf16ToF32Bits_nat (B k) (hB k),
        f32Mul_nat (A k) (B k) hak hbk hprod, f32Add_nat c0 (A k * B k) hc0 hprod hstep]
      have hih := foldl_wmma_nat A B hA hB rest (c0 + A k * B k) (by omega)
      rw [hih, hsum_add rest (A k * B k)]
      congr 1
      omega

theorem wmmaDot16Bf16F32_nat (A B : Fin 16 → Nat) (c0 : Nat)
    (hA : ∀ k, A k < 256) (hB : ∀ k, B k < 256)
    (htot : c0 + (List.finRange 16).foldl (fun s k => s + A k * B k) 0 < 2 ^ 24) :
    wmmaDot16Bf16F32 (fun k => natToBf16Bits (A k)) (fun k => natToBf16Bits (B k))
      (natToF32Bits c0) =
      natToF32Bits (c0 + (List.finRange 16).foldl (fun s k => s + A k * B k) 0) :=
  foldl_wmma_nat A B hA hB (List.finRange 16) c0 htot

-- ---------------------------------------------------------------------------
-- Hardware Floating-Point Oracles (`v_rcp_f32`, `v_exp_f32`, `v_wmma_f32_16x16x16_bf16`)
-- ---------------------------------------------------------------------------

/-- The single law ever placed on the matrix-instruction dot product: a 16-term BF16 dot product
of non-negative integers below `256` accumulated onto an integer `c0` with total below `2^24` is
exact. It holds for ANY summation order or tree, any rounding mode and any accumulator of at least
24 significand bits (bf16 × bf16 products of such integers are exact and every partial sum of
non-negative terms is at most the total). -/
def WmmaIntExact (dot : (Fin 16 → BitVec 16) → (Fin 16 → BitVec 16) → BitVec 32 → BitVec 32) :
    Prop :=
  ∀ (A B : Fin 16 → Nat) (c0 : Nat), (∀ k, A k < 256) → (∀ k, B k < 256) →
    c0 + (List.finRange 16).foldl (fun s k => s + A k * B k) 0 < 2 ^ 24 →
    dot (fun k => natToBf16Bits (A k)) (fun k => natToBf16Bits (B k)) (natToF32Bits c0) =
      natToF32Bits (c0 + (List.finRange 16).foldl (fun s k => s + A k * B k) 0)

/-- Hardware floating-point behaviour left uninterpreted by the semantics: the vendor documents
`v_rcp_f32` and `v_exp_f32` only to about 1 ulp (with denormal flushing for `v_exp_f32`) and leaves
the summation order and internal precision of `v_wmma_f32_16x16x16_bf16` unspecified. One output
element `(i, j)` of the matrix instruction depends only on row `i` of `A`, column `j` of `B` and
`C(i, j)`, and is deterministic. Integer exactness (`WmmaIntExact`) is kept as a separate explicit
law rather than baked into the class, so non-integer theorems make zero assumptions on `HwFp`. -/
class HwFp where
  rcp : BitVec 32 → BitVec 32
  exp2 : BitVec 32 → BitVec 32
  wmmaDot : (Fin 16 → BitVec 16) → (Fin 16 → BitVec 16) → BitVec 32 → BitVec 32

/-- The executable reference model (correctly rounded reciprocal and `exp2`, sequential FP32
WMMA accumulation). It satisfies `WmmaIntExact`, witnessing consistency of the law. -/
@[instance_reducible] def refFp : HwFp where
  rcp := f32Rcp
  exp2 := f32Exp2
  wmmaDot := wmmaDot16Bf16F32

instance : Inhabited HwFp := ⟨refFp⟩

/-- Consistency witness: the executable reference model `refFp` satisfies `WmmaIntExact`. -/
theorem refFp_wmmaIntExact : WmmaIntExact refFp.wmmaDot :=
  fun A B c0 hA hB htot => wmmaDot16Bf16F32_nat A B c0 hA hB htot

/-- Row coordinate of element `ele < 8` in lane `l : Fin 32` for Wave32 `v_wmma_f32_16x16x16_bf16`. -/
@[inline] def wmmaRowOf (l : Fin 32) (ele : Nat) : Nat :=
  2 * ele + l.val / 16

/-- Column coordinate of lane `l : Fin 32` for Wave32 `v_wmma_f32_16x16x16_bf16`. -/
@[inline] def wmmaColOf (l : Fin 32) : Nat :=
  l.val % 16

/-- Extract BF16 element `k < 16` from 8 consecutive VGPRs `[base .. base+7]` on `laneIdx < 32`. -/
@[inline] def wmmaExtractBf16 (vgprs : Fin 32 → Nat → BitVec 32) (laneIdx base k : Nat) : BitVec 16 :=
  if h : laneIdx < 32 then
    let dw := vgprs ⟨laneIdx, h⟩ (base + k / 2)
    if k % 2 == 0 then unpackBf16Lo dw else unpackBf16Hi dw
  else 0#16

-- ---------------------------------------------------------------------------
-- Multi-Lane `BitVec 64` and `Nat` Parallel Memory Write Semantics
-- ---------------------------------------------------------------------------

/-- Parallel multi-lane write to 64-bit byte-addressed HBM (`BitVec 64 → BitVec 32`). -/
def bvWriteLanes {W : Nat} (mem : BitVec 64 → BitVec 32)
    (addr : Fin W → BitVec 64) (val : Fin W → BitVec 32) : BitVec 64 → BitVec 32 :=
  fun a =>
    match (List.finRange W).find? (fun l => addr l == a) with
    | some l => val l
    | none => mem a

private theorem bv_list_find?_eq_some_of_mem_inj {W : Nat} (addr : Fin W → BitVec 64)
    (hinj : ∀ l₁ l₂ : Fin W, addr l₁ = addr l₂ → l₁ = l₂) (l : Fin W) :
    ∀ xs : List (Fin W), l ∈ xs → xs.find? (fun l' => addr l' == addr l) = some l
  | [], hm => by simp at hm
  | x :: xr, hm => by
      by_cases hx : x = l
      · subst hx; simp [List.find?]
      · have hne : addr x ≠ addr l := fun h => hx (hinj x l h)
        have hbeq : (addr x == addr l) = false := beq_false_of_ne hne
        simp only [List.find?, hbeq]
        exact bv_list_find?_eq_some_of_mem_inj addr hinj l xr
          ((List.mem_cons.mp hm).resolve_left (fun h => hx h.symm))

theorem bvWriteLanes_eq_of_inj {W : Nat} (mem : BitVec 64 → BitVec 32)
    (addr : Fin W → BitVec 64) (val : Fin W → BitVec 32)
    (hinj : ∀ l₁ l₂ : Fin W, addr l₁ = addr l₂ → l₁ = l₂) (l : Fin W) :
    bvWriteLanes mem addr val (addr l) = val l := by
  unfold bvWriteLanes
  rw [bv_list_find?_eq_some_of_mem_inj addr hinj l (List.finRange W) (List.mem_finRange l)]

theorem bvWriteLanes_outside {W : Nat} (mem : BitVec 64 → BitVec 32)
    (addr : Fin W → BitVec 64) (val : Fin W → BitVec 32) {a : BitVec 64}
    (hout : ∀ l : Fin W, addr l ≠ a) :
    bvWriteLanes mem addr val a = mem a := by
  unfold bvWriteLanes
  have hnone : (List.finRange W).find? (fun l => addr l == a) = none := by
    rw [List.find?_eq_none]
    intro l _
    simp [hout l]
  rw [hnone]

attribute [irreducible] bvWriteLanes

/-- Parallel multi-lane write to LDS (`Nat → BitVec 32`). -/
def bvWriteLanesNat {W : Nat} (mem : Nat → BitVec 32)
    (addr : Fin W → Nat) (val : Fin W → BitVec 32) : Nat → BitVec 32 :=
  fun a =>
    match (List.finRange W).find? (fun l => addr l == a) with
    | some l => val l
    | none => mem a

private theorem bv_nat_list_find?_eq_some_of_mem_inj {W : Nat} (addr : Fin W → Nat)
    (hinj : ∀ l₁ l₂ : Fin W, addr l₁ = addr l₂ → l₁ = l₂) (l : Fin W) :
    ∀ xs : List (Fin W), l ∈ xs → xs.find? (fun l' => addr l' == addr l) = some l
  | [], hm => by simp at hm
  | x :: xr, hm => by
      by_cases hx : x = l
      · subst hx; simp [List.find?]
      · have hne : addr x ≠ addr l := fun h => hx (hinj x l h)
        have hbeq : (addr x == addr l) = false := beq_false_of_ne hne
        simp only [List.find?, hbeq]
        exact bv_nat_list_find?_eq_some_of_mem_inj addr hinj l xr
          ((List.mem_cons.mp hm).resolve_left (fun h => hx h.symm))

theorem bvWriteLanesNat_eq_of_inj {W : Nat} (mem : Nat → BitVec 32)
    (addr : Fin W → Nat) (val : Fin W → BitVec 32)
    (hinj : ∀ l₁ l₂ : Fin W, addr l₁ = addr l₂ → l₁ = l₂) (l : Fin W) :
    bvWriteLanesNat mem addr val (addr l) = val l := by
  unfold bvWriteLanesNat
  rw [bv_nat_list_find?_eq_some_of_mem_inj addr hinj l (List.finRange W) (List.mem_finRange l)]

theorem bvWriteLanesNat_outside {W : Nat} (mem : Nat → BitVec 32)
    (addr : Fin W → Nat) (val : Fin W → BitVec 32) {a : Nat}
    (hout : ∀ l : Fin W, addr l ≠ a) :
    bvWriteLanesNat mem addr val a = mem a := by
  unfold bvWriteLanesNat
  have hnone : (List.finRange W).find? (fun l => addr l == a) = none := by
    rw [List.find?_eq_none]
    intro l _
    simp [hout l]
  rw [hnone]

attribute [irreducible] bvWriteLanesNat

/-- Multi-dword (`b32`/`b64`/`b128`) multi-lane write to 64-bit byte-addressed HBM. -/
def bvWriteLanesWidth {W : Nat} (w : GWidth) (mem : BitVec 64 → BitVec 32)
    (baseAddr : Fin W → BitVec 64) (readVal : Fin W → Nat → BitVec 32) :
    BitVec 64 → BitVec 32 :=
  (List.range w.dwords).foldl
    (fun m d => bvWriteLanes m (fun l => baseAddr l + BitVec.ofNat 64 (4 * d)) (fun l => readVal l d))
    mem

@[simp] theorem bvWriteLanesWidth_b32 {W : Nat} (mem : BitVec 64 → BitVec 32)
    (baseAddr : Fin W → BitVec 64) (readVal : Fin W → Nat → BitVec 32) :
    bvWriteLanesWidth .b32 mem baseAddr readVal =
      bvWriteLanes mem baseAddr (fun l => readVal l 0) := by
  simp [bvWriteLanesWidth, GWidth.dwords]

private theorem bv_foldl_writeLanes_eq_self {W : Nat} (baseAddr : Fin W → BitVec 64)
    (readVal : Fin W → Nat → BitVec 32) {a : BitVec 64} (ds : List Nat)
    (m : BitVec 64 → BitVec 32)
    (hout : ∀ d ∈ ds, ∀ l : Fin W, baseAddr l + BitVec.ofNat 64 (4 * d) ≠ a) :
    (ds.foldl (fun cur d => bvWriteLanes cur
      (fun l => baseAddr l + BitVec.ofNat 64 (4 * d)) (fun l => readVal l d)) m) a = m a := by
  induction ds generalizing m with
  | nil => rfl
  | cons d rest ih =>
      simp only [List.foldl_cons]
      rw [ih _ (fun d' hd' => hout d' (List.mem_cons_of_mem d hd'))]
      exact bvWriteLanes_outside m _ _ (hout d List.mem_cons_self)

theorem bvWriteLanesWidth_outside {W : Nat} (w : GWidth) (mem : BitVec 64 → BitVec 32)
    (baseAddr : Fin W → BitVec 64) (readVal : Fin W → Nat → BitVec 32) {a : BitVec 64}
    (hout : ∀ (l : Fin W) (d : Nat), d < w.dwords → baseAddr l + BitVec.ofNat 64 (4 * d) ≠ a) :
    bvWriteLanesWidth w mem baseAddr readVal a = mem a := by
  unfold bvWriteLanesWidth
  apply bv_foldl_writeLanes_eq_self
  intro d hd l
  simp only [List.mem_range] at hd
  exact hout l d hd

/-- Multi-dword (`b32`/`b64`/`b128`) multi-lane write to LDS. -/
def bvWriteLanesNatWidth {W : Nat} (w : GWidth) (mem : Nat → BitVec 32)
    (baseAddr : Fin W → Nat) (readVal : Fin W → Nat → BitVec 32) : Nat → BitVec 32 :=
  (List.range w.dwords).foldl
    (fun m d => bvWriteLanesNat m (fun l => baseAddr l + 4 * d) (fun l => readVal l d))
    mem

@[simp] theorem bvWriteLanesNatWidth_b32 {W : Nat} (mem : Nat → BitVec 32)
    (baseAddr : Fin W → Nat) (readVal : Fin W → Nat → BitVec 32) :
    bvWriteLanesNatWidth .b32 mem baseAddr readVal =
      bvWriteLanesNat mem baseAddr (fun l => readVal l 0) := by
  simp [bvWriteLanesNatWidth, GWidth.dwords]

private theorem bv_nat_foldl_writeLanes_eq_self {W : Nat} (baseAddr : Fin W → Nat)
    (readVal : Fin W → Nat → BitVec 32) {a : Nat} (ds : List Nat) (m : Nat → BitVec 32)
    (hout : ∀ d ∈ ds, ∀ l : Fin W, baseAddr l + 4 * d ≠ a) :
    (ds.foldl (fun cur d => bvWriteLanesNat cur
      (fun l => baseAddr l + 4 * d) (fun l => readVal l d)) m) a = m a := by
  induction ds generalizing m with
  | nil => rfl
  | cons d rest ih =>
      simp only [List.foldl_cons]
      rw [ih _ (fun d' hd' => hout d' (List.mem_cons_of_mem d hd'))]
      exact bvWriteLanesNat_outside m _ _ (hout d List.mem_cons_self)

theorem bvWriteLanesNatWidth_outside {W : Nat} (w : GWidth) (mem : Nat → BitVec 32)
    (baseAddr : Fin W → Nat) (readVal : Fin W → Nat → BitVec 32) {a : Nat}
    (hout : ∀ (l : Fin W) (d : Nat), d < w.dwords → baseAddr l + 4 * d ≠ a) :
    bvWriteLanesNatWidth w mem baseAddr readVal a = mem a := by
  unfold bvWriteLanesNatWidth
  apply bv_nat_foldl_writeLanes_eq_self
  intro d hd l
  simp only [List.mem_range] at hd
  exact hout l d hd

theorem bvWriteLanesNatWidth_b128_eq_of_inj {W : Nat} (mem : Nat → BitVec 32)
    (baseAddr : Fin W → Nat) (readVal : Fin W → Nat → BitVec 32)
    (hinj : ∀ l₁ l₂ : Fin W, ∀ d₁ d₂ : Nat, d₁ < 4 → d₂ < 4 →
      baseAddr l₁ + 4 * d₁ = baseAddr l₂ + 4 * d₂ → l₁ = l₂ ∧ d₁ = d₂)
    (l : Fin W) {d : Nat} (hd : d < 4) :
    bvWriteLanesNatWidth .b128 mem baseAddr readVal (baseAddr l + 4 * d) = readVal l d := by
  unfold bvWriteLanesNatWidth
  have hdw : GWidth.b128.dwords = 4 := rfl
  have hr4 : List.range 4 = [0, 1, 2, 3] := by decide
  rw [hdw, hr4, List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_nil]
  have stepInj : ∀ k : Nat, k < 4 → ∀ l₁ l₂ : Fin W,
      baseAddr l₁ + 4 * k = baseAddr l₂ + 4 * k → l₁ = l₂ := fun k hk l₁ l₂ h =>
    (hinj l₁ l₂ k k hk hk h).1
  have stepDisj : ∀ k₁ k₂ : Nat, k₁ < 4 → k₂ < 4 → k₁ ≠ k₂ → ∀ l₁ : Fin W,
      baseAddr l₁ + 4 * k₁ ≠ baseAddr l + 4 * k₂ := fun k₁ k₂ hk1 hk2 hne l₁ h =>
    hne (hinj l₁ l k₁ k₂ hk1 hk2 h).2
  rcases d with _ | _ | _ | _ | d'
  · rw [bvWriteLanesNat_outside _ _ _ (stepDisj 3 0 (by decide) (by decide) (by decide))]
    rw [bvWriteLanesNat_outside _ _ _ (stepDisj 2 0 (by decide) (by decide) (by decide))]
    rw [bvWriteLanesNat_outside _ _ _ (stepDisj 1 0 (by decide) (by decide) (by decide))]
    exact bvWriteLanesNat_eq_of_inj _ _ _ (stepInj 0 (by decide)) l
  · rw [bvWriteLanesNat_outside _ _ _ (stepDisj 3 1 (by decide) (by decide) (by decide))]
    rw [bvWriteLanesNat_outside _ _ _ (stepDisj 2 1 (by decide) (by decide) (by decide))]
    exact bvWriteLanesNat_eq_of_inj _ _ _ (stepInj 1 (by decide)) l
  · rw [bvWriteLanesNat_outside _ _ _ (stepDisj 3 2 (by decide) (by decide) (by decide))]
    exact bvWriteLanesNat_eq_of_inj _ _ _ (stepInj 2 (by decide)) l
  · exact bvWriteLanesNat_eq_of_inj _ _ _ (stepInj 3 (by decide)) l
  · omega

-- ---------------------------------------------------------------------------
-- `BitVec 32/64` AMDGPU Machine State & Operational Semantics
-- ---------------------------------------------------------------------------

/-- Bit-exact AMDGPU wave machine state of width `W` (e.g. `W = 32` for RDNA3 Wave32). -/
structure BvWaveState (W : Nat) where
  hbm : BitVec 64 → BitVec 32
  lds : Nat → BitVec 32
  kernarg : Nat → BitVec 32
  sgprs : Nat → BitVec 32
  vgprs : Fin W → Nat → BitVec 32
  agprs : Fin W → Nat → BitVec 32
  scc : Bool

/-- Initial hardware state configured by AMDHSA CP microcode on wave launch (`BitVec 32` registers). -/
def abiInitBvWaveState (W : Nat) (abi : GAbiConfig) (hbm : BitVec 64 → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) : BvWaveState W where
  hbm := hbm
  lds := fun _ => 0#32
  kernarg := kernarg
  sgprs := fun s =>
    let baseX := 2
    let baseY := if abi.enableWgIdX then 3 else 2
    let baseZ := 2 + (if abi.enableWgIdX then 1 else 0) + (if abi.enableWgIdY then 1 else 0)
    if s == 0 then 0#32
    else if s == 1 then 0#32
    else if abi.enableWgIdX && s == baseX then wgX
    else if abi.enableWgIdY && s == baseY then wgY
    else if abi.enableWgIdZ && s == baseZ then wgZ
    else 0#32
  vgprs := fun l r => if r == 0 then BitVec.ofNat 32 l.val else 0#32
  agprs := fun _ _ => 0#32
  scc := false

@[simp] theorem abiInitBvWaveState_hbm {W : Nat} (abi : GAbiConfig) (hbm : BitVec 64 → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    (abiInitBvWaveState W abi hbm kernarg wgX wgY wgZ).hbm = hbm := rfl

@[simp] theorem abiInitBvWaveState_kernarg {W : Nat} (abi : GAbiConfig)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    (abiInitBvWaveState W abi hbm kernarg wgX wgY wgZ).kernarg = kernarg := rfl

@[inline] def bvReadSpanDword {W : Nat} (st : BvWaveState W) (sp : GRegSpan)
    (l : Fin W) (d : Nat) : BitVec 32 :=
  match sp.kind with
  | .vgpr => st.vgprs l (sp.base + d)
  | .agpr => st.agprs l (sp.base + d)
  | .sgpr => st.sgprs (sp.base + d)

def bvWriteSpanDwords {W : Nat} (st : BvWaveState W) (sp : GRegSpan) (count : Nat)
    (vals : Fin W → Nat → BitVec 32) : BvWaveState W :=
  (List.range count).foldl
    (fun cur d =>
      match sp.kind with
      | .vgpr => { cur with vgprs := bvSetLaneReg cur.vgprs (sp.base + d) (fun l => vals l d) }
      | .agpr => { cur with agprs := bvSetLaneReg cur.agprs (sp.base + d) (fun l => vals l d) }
      | .sgpr =>
          let sv := if hW : 0 < W then vals ⟨0, hW⟩ d else 0#32
          { cur with sgprs := bvSetIdx cur.sgprs (sp.base + d) sv })
    st

@[simp] theorem bvWriteSpanDwords_vgpr1 {W : Nat} (st : BvWaveState W) (base : Nat)
    (vals : Fin W → Nat → BitVec 32) :
    bvWriteSpanDwords st (GRegSpan.v base 1) 1 vals =
      { st with vgprs := bvSetLaneReg st.vgprs base (fun l => vals l 0) } := by
  simp [bvWriteSpanDwords, GRegSpan.v, List.range_succ]

@[inline] def bvEvalValuSrc {W : Nat} (st : BvWaveState W) (l : Fin W) : GValuSrc → BitVec 32
  | .reg r => bvReadSpanDword st r l 0
  | .imm k => BitVec.ofNat 32 k

variable [HwFp]

@[inline] def bvEvalValuOp (op : GValuOp) (s0 s1 s2 : BitVec 32) : BitVec 32 :=
  match op with
  | .mov => s0
  | .add => s0 + s1
  | .xor => s0 ^^^ s1
  | .fma => f32Fma s0 s1 s2
  | .exp => HwFp.exp2 s0
  | .perm => vPermB32 s0 s1 s2
  | .and_ => s0 &&& s1
  | .shr => s1 >>> (s0.toNat &&& 31)
  | .shl => s1 <<< (s0.toNat &&& 31)
  | .mulLo => s0 * s1
  | .lshlAdd => (s0 <<< (s1.toNat &&& 31)) + s2
  | .madU24 => ((s0 &&& 0xFFFFFF#32) * (s1 &&& 0xFFFFFF#32)) + s2
  | .fadd => f32Add s0 s1
  | .fsub => f32Sub s0 s1
  | .fmul => f32Mul s0 s1
  | .fmax => f32Max s0 s1
  | .frcp => HwFp.rcp s0

/-- Read `count` scalar dwords from `kernarg`. -/
def bvLoadKernargs {W : Nat} (st : BvWaveState W) (sdst count sbase offset : Nat) :
    BvWaveState W :=
  let baseAddr := (bvAddr64 (st.sgprs sbase) (st.sgprs (sbase + 1))).toNat + offset
  (List.range count).foldl
    (fun cur d => { cur with sgprs := bvSetIdx cur.sgprs (sdst + d) (st.kernarg (baseAddr + 4 * d)) })
    st

/-- Hardware-faithful RDNA3 Wave32 `v_wmma_f32_16x16x16_bf16` semantics. -/
def execWmma16x16x16Bf16 {W : Nat} (st : BvWaveState W) (vdst srcA srcB accSrc : GRegSpan) :
    BvWaveState W :=
  if hW : W = 32 then
    let vg32 : Fin 32 → Nat → BitVec 32 := fun l r => st.vgprs (hW ▸ l) r
    bvWriteSpanDwords st vdst 8 (fun l ele =>
      let l32 : Fin 32 := hW ▸ l
      let row := wmmaRowOf l32 ele
      let col := wmmaColOf l32
      let aRow : Fin 16 → BitVec 16 := fun k => wmmaExtractBf16 vg32 row srcA.base k.val
      let bCol : Fin 16 → BitVec 16 := fun k => wmmaExtractBf16 vg32 col srcB.base k.val
      let acc := bvReadSpanDword st accSrc l ele
      HwFp.wmmaDot aRow bCol acc)
  else st

/-- Single-instruction functional `BitVec 32/64` semantics for non-branch `Cdna3Instr`. -/
def execBvInstr {W : Nat} (ins : Cdna3Instr) (st : BvWaveState W) : BvWaveState W :=
  match ins with
  | .sLoad count sdst sbase offset =>
      bvLoadKernargs st sdst count sbase offset
  | .sMovB32 dst src0 =>
      { st with sgprs := bvSetIdx st.sgprs dst (st.sgprs src0) }
  | .sMovkI32 dst imm16 =>
      -- `s_movk_i32` sign-extends its 16-bit immediate (`D = signext(SIMM16)`); SCC unchanged.
      { st with sgprs := bvSetIdx st.sgprs dst ((BitVec.ofNat 16 imm16).signExtend 32) }
  -- RDNA3 `s_add_u32` / `s_sub_u32` write the carry / borrow into SCC, `s_lshl_b32` writes
  -- `result ≠ 0`; `s_mul_i32` and `s_mov*` leave SCC unchanged.
  | .sAddU32 dst src0 src1 =>
      { st with sgprs := bvSetIdx st.sgprs dst (st.sgprs src0 + st.sgprs src1)
                scc := decide (2 ^ 32 ≤ (st.sgprs src0).toNat + (st.sgprs src1).toNat) }
  | .sAddImm1U32 dst src0 =>
      { st with sgprs := bvSetIdx st.sgprs dst (st.sgprs src0 + 1#32)
                scc := decide (2 ^ 32 ≤ (st.sgprs src0).toNat + 1) }
  | .sAddImmU32 dst src0 imm =>
      { st with sgprs := bvSetIdx st.sgprs dst (st.sgprs src0 + BitVec.ofNat 32 imm)
                scc := decide (2 ^ 32 ≤ (st.sgprs src0).toNat + (BitVec.ofNat 32 imm).toNat) }
  | .sSubU32 dst src0 src1 =>
      { st with sgprs := bvSetIdx st.sgprs dst (st.sgprs src0 - st.sgprs src1)
                scc := decide (st.sgprs src0 < st.sgprs src1) }
  | .sMulI32 dst src0 src1 =>
      { st with sgprs := bvSetIdx st.sgprs dst (st.sgprs src0 * st.sgprs src1) }
  | .sLshlB32 dst src0 imm =>
      { st with sgprs := bvSetIdx st.sgprs dst (st.sgprs src0 <<< (imm &&& 31))
                scc := decide (st.sgprs src0 <<< (imm &&& 31) ≠ 0#32) }
  | .sCmpLtU32 src0 src1 =>
      { st with scc := decide (st.sgprs src0 < st.sgprs src1) }
  | .sCmpLgZeroU32 src0 =>
      { st with scc := decide (st.sgprs src0 ≠ 0#32) }
  | .vAlu op dst srcs =>
      let r0 := srcs[0]?.getD (GRegSpan.v 0)
      let r1 := srcs[1]?.getD (GRegSpan.v 0)
      let r2 := srcs[2]?.getD (GRegSpan.v 0)
      bvWriteSpanDwords st dst 1 (fun l _ =>
        bvEvalValuOp op (bvReadSpanDword st r0 l 0) (bvReadSpanDword st r1 l 0) (bvReadSpanDword st r2 l 0))
  | .vAluOp op dst srcs =>
      let s0 := srcs[0]?.getD (.imm 0)
      let s1 := srcs[1]?.getD (.imm 0)
      let s2 := srcs[2]?.getD (.imm 0)
      bvWriteSpanDwords st dst 1 (fun l _ =>
        bvEvalValuOp op (bvEvalValuSrc st l s0) (bvEvalValuSrc st l s1) (bvEvalValuSrc st l s2))
  | .vMfma _ vdst srcA srcB accSrc =>
      bvWriteSpanDwords st vdst 1 (fun l _ =>
        f32Add (f32Mul (bvReadSpanDword st srcA l 0) (bvReadSpanDword st srcB l 0))
          (bvReadSpanDword st accSrc l 0))
  | .vWmma _ vdst srcA srcB accSrc =>
      execWmma16x16x16Bf16 st vdst srcA srcB accSrc
  | .globalLoad width vdst vaddr saddr offset =>
      let basePtr := bvAddr64 (st.sgprs saddr) (st.sgprs (saddr + 1)) + BitVec.ofNat 64 offset
      bvWriteSpanDwords st vdst width.dwords (fun l d =>
        st.hbm (basePtr + (st.vgprs l vaddr).zeroExtend 64 + BitVec.ofNat 64 (4 * d)))
  | .globalStore width vsrc vaddr saddr offset =>
      let basePtr := bvAddr64 (st.sgprs saddr) (st.sgprs (saddr + 1)) + BitVec.ofNat 64 offset
      let nextHbm := bvWriteLanesWidth width st.hbm
        (fun l => basePtr + (st.vgprs l vaddr).zeroExtend 64)
        (fun l d => bvReadSpanDword st vsrc l d)
      { st with hbm := nextHbm }
  | .bufferLoad width vdata vaddr _ soffset =>
      let basePtr := (st.sgprs soffset).zeroExtend 64
      bvWriteSpanDwords st vdata width.dwords (fun l d =>
        st.hbm (basePtr + (st.vgprs l vaddr).zeroExtend 64 + BitVec.ofNat 64 (4 * d)))
  | .bufferLoadLds width vaddr _ soffset ldsOff =>
      let basePtr := (st.sgprs soffset).zeroExtend 64
      let nextLds := bvWriteLanesNatWidth width st.lds
        (fun l => ldsOff + 4 * l.val)
        (fun l d => st.hbm (basePtr + (st.vgprs l vaddr).zeroExtend 64 + BitVec.ofNat 64 (4 * d)))
      { st with lds := nextLds }
  | .bufferStore width vdata vaddr _ soffset =>
      let basePtr := (st.sgprs soffset).zeroExtend 64
      let nextHbm := bvWriteLanesWidth width st.hbm
        (fun l => basePtr + (st.vgprs l vaddr).zeroExtend 64)
        (fun l d => bvReadSpanDword st vdata l d)
      { st with hbm := nextHbm }
  | .dsRead width vdst addr offset =>
      bvWriteSpanDwords st vdst width.dwords (fun l d =>
        st.lds ((st.vgprs l addr).toNat + offset + 4 * d))
  | .dsWrite width addr src offset =>
      let nextLds := bvWriteLanesNatWidth width st.lds
        (fun l => (st.vgprs l addr).toNat + offset)
        (fun l d => bvReadSpanDword st src l d)
      { st with lds := nextLds }
  | .dsSwizzle vdst addr offset =>
      bvWriteSpanDwords st vdst 1 (fun l _ =>
        if hW : 0 < W then
          st.vgprs ⟨dsSwizzleBitMode offset l.val % W, Nat.mod_lt _ hW⟩ addr
        else 0#32)
  | .sWaitcnt .. | .sWaitcntVscnt _ | .sBarrier | .sNop | .sEndpgm
  | .sWaitcntDepctr _ | .vNop
  | .sCbranchScc1 _ | .sCbranchScc0 _ | .sBranch _ => st

def execBvBlockInstrs {W : Nat} (instrs : List Cdna3Instr) (st : BvWaveState W) :
    BvWaveState W × Option Nat :=
  match instrs with
  | [] => (st, none)
  | ins :: rest =>
      match ins with
      | .sEndpgm => (st, none)
      | .sBranch tgt => (st, some tgt)
      | .sCbranchScc1 tgt => if st.scc then (st, some tgt) else execBvBlockInstrs rest st
      | .sCbranchScc0 tgt => if !st.scc then (st, some tgt) else execBvBlockInstrs rest st
      | _ => execBvBlockInstrs rest (execBvInstr ins st)

inductive BvCfgSteps {W : Nat} (prog : Cdna3Program) :
    Nat → BvWaveState W → Nat → BvWaveState W → Prop where
  | refl (pc : Nat) (st : BvWaveState W) :
      BvCfgSteps prog pc st pc st
  | step {pc nextPc target : Nat} {st st₁ st₂ : BvWaveState W} {blk : Cdna3Block} :
      prog.blocks[pc]? = some blk →
      execBvBlockInstrs blk.instrs st = (st₁, some nextPc) →
      BvCfgSteps prog nextPc st₁ target st₂ →
      BvCfgSteps prog pc st target st₂

theorem BvCfgSteps.trans {W : Nat} {prog : Cdna3Program}
    {pc₁ pc₂ pc₃ : Nat} {st₁ st₂ st₃ : BvWaveState W}
    (h₁ : BvCfgSteps prog pc₁ st₁ pc₂ st₂)
    (h₂ : BvCfgSteps prog pc₂ st₂ pc₃ st₃) :
    BvCfgSteps prog pc₁ st₁ pc₃ st₃ := by
  induction h₁ with
  | refl => exact h₂
  | step hblk hex _ ih => exact BvCfgSteps.step hblk hex (ih h₂)

def BvCfgExec {W : Nat} (prog : Cdna3Program) (st₀ stF : BvWaveState W) : Prop :=
  ∃ termPc exitBlk stTerm,
    BvCfgSteps prog 0 st₀ termPc stTerm ∧
    prog.blocks[termPc]? = some exitBlk ∧
    execBvBlockInstrs exitBlk.instrs stTerm = (stF, none)

def runBvProgramAux {W : Nat} (prog : Cdna3Program) :
    Nat → Nat → BvWaveState W → Option (BvWaveState W)
  | 0, _, _ => none
  | fuel + 1, pc, st =>
      match prog.blocks[pc]? with
      | none => none
      | some blk =>
          match execBvBlockInstrs blk.instrs st with
          | (st', some nextPc) => runBvProgramAux prog fuel nextPc st'
          | (st', none) => some st'

def runBvProgram {W : Nat} (prog : Cdna3Program) (fuel : Nat) (st₀ : BvWaveState W) :
    Option (BvWaveState W) :=
  runBvProgramAux prog fuel 0 st₀

theorem runBvProgramAux_sound {W : Nat} (prog : Cdna3Program)
    (fuel pc : Nat) (st stF : BvWaveState W)
    (h : runBvProgramAux prog fuel pc st = some stF) :
    ∃ termPc exitBlk stTerm,
      BvCfgSteps prog pc st termPc stTerm ∧
      prog.blocks[termPc]? = some exitBlk ∧
      execBvBlockInstrs exitBlk.instrs stTerm = (stF, none) := by
  induction fuel generalizing pc st with
  | zero => simp [runBvProgramAux] at h
  | succ f ih =>
      unfold runBvProgramAux at h
      split at h
      · cases h
      · rename_i blk hblk
        split at h
        · rename_i st' nextPc hex
          obtain ⟨tp, eb, stT, hsteps, he, hterm⟩ := ih nextPc st' h
          exact ⟨tp, eb, stT, BvCfgSteps.step hblk hex hsteps, he, hterm⟩
        · rename_i st' hex
          injection h with hEq
          subst hEq
          exact ⟨pc, blk, st, BvCfgSteps.refl pc st, hblk, hex⟩

theorem runBvProgram_sound {W : Nat} (prog : Cdna3Program)
    (fuel : Nat) (st₀ stF : BvWaveState W)
    (h : runBvProgram prog fuel st₀ = some stF) :
    BvCfgExec prog st₀ stF :=
  runBvProgramAux_sound prog fuel 0 st₀ stF h

-- ---------------------------------------------------------------------------
-- Compositional Compiler Block Match & `BvCfgSteps` Refinement Lemmas
-- ---------------------------------------------------------------------------

structure BvProgBlocksMatch (prog : Cdna3Program) (base : Nat) (blks : List Cdna3Block) : Prop where
  get : ∀ (i : Nat) (hi : i < blks.length), prog.blocks[base + i]? = some (blks[i]'hi)

namespace BvProgBlocksMatch

omit [HwFp] in
theorem head {prog : Cdna3Program} {base : Nat} {b : Cdna3Block} {bs : List Cdna3Block}
    (hm : BvProgBlocksMatch prog base (b :: bs)) :
    prog.blocks[base]? = some b :=
  hm.get 0 (by simp)

omit [HwFp] in
theorem tail {prog : Cdna3Program} {base : Nat} {b : Cdna3Block} {bs : List Cdna3Block}
    (hm : BvProgBlocksMatch prog base (b :: bs)) :
    BvProgBlocksMatch prog (base + 1) bs := by
  refine ⟨fun i hi => ?_⟩
  have h := hm.get (i + 1) (by simpa using Nat.succ_lt_succ hi)
  have heq : base + 1 + i = base + (i + 1) := by omega
  rw [heq]
  simpa using h

omit [HwFp] in
theorem append_left {prog : Cdna3Program} {base : Nat} {bs₁ bs₂ : List Cdna3Block}
    (hm : BvProgBlocksMatch prog base (bs₁ ++ bs₂)) :
    BvProgBlocksMatch prog base bs₁ := by
  refine ⟨fun i hi => ?_⟩
  have hlt : i < (bs₁ ++ bs₂).length := by simp; omega
  have hget := hm.get i hlt
  have happ : (bs₁ ++ bs₂)[i]'hlt = bs₁[i]'hi := List.getElem_append_left hi
  rwa [happ] at hget

omit [HwFp] in
theorem append_right {prog : Cdna3Program} {base : Nat} {bs₁ bs₂ : List Cdna3Block}
    (hm : BvProgBlocksMatch prog base (bs₁ ++ bs₂)) :
    BvProgBlocksMatch prog (base + bs₁.length) bs₂ := by
  refine ⟨fun i hi => ?_⟩
  have hlt : bs₁.length + i < (bs₁ ++ bs₂).length := by simp; omega
  have hget := hm.get (bs₁.length + i) hlt
  have hle : bs₁.length ≤ bs₁.length + i := by omega
  have happ : (bs₁ ++ bs₂)[bs₁.length + i]'hlt = bs₂[i]'hi := by
    rw [List.getElem_append_right hle (h₂ := hlt)]
    simp [Nat.add_sub_cancel_left]
  have hpc : base + bs₁.length + i = base + (bs₁.length + i) := by omega
  rw [hpc]
  rwa [happ] at hget

end BvProgBlocksMatch

omit [HwFp] in
theorem bvProgBlocksMatch_compileKernel (k : GKernel) :
    BvProgBlocksMatch (compileKernel k) 0 (compileStmtAux 0 (compileStmtLen k.body) k.body) := by
  refine ⟨fun i hi => ?_⟩
  dsimp only [compileKernel]
  rw [Nat.zero_add, List.getElem?_append_left hi, List.getElem?_eq_getElem hi]

theorem compileKernel_bv_exitBlock {W : Nat} (k : GKernel) (st : BvWaveState W) :
    ∃ exitBlk,
      (compileKernel k).blocks[compileStmtLen k.body]? = some exitBlk ∧
      execBvBlockInstrs exitBlk.instrs st = (st, none) := by
  let exitId := compileStmtLen k.body
  let exitBlk : Cdna3Block :=
    { id := exitId, label := s!"BB_{exitId}_endpgm", instrs := [.sEndpgm], succs := [] }
  refine ⟨exitBlk, ?_, rfl⟩
  dsimp only [compileKernel]
  have hlen : (compileStmtAux 0 (compileStmtLen k.body) k.body).length = compileStmtLen k.body :=
    compileStmtAux_length k.body 0 (compileStmtLen k.body)
  rw [List.getElem?_append_right (by omega), hlen, Nat.sub_self]
  rfl

theorem compileStmtAux_bv_steps_skip {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    (hm : BvProgBlocksMatch prog base (compileStmtAux base exitId .skip))
    (st : BvWaveState W) :
    BvCfgSteps prog base st exitId st := by
  simp only [compileStmtAux] at hm
  exact BvCfgSteps.step hm.head (by rfl) (BvCfgSteps.refl _ _)

theorem compileStmtAux_bv_steps_comment {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String}
    (hm : BvProgBlocksMatch prog base (compileStmtAux base exitId (.comment tag)))
    (st : BvWaveState W) :
    BvCfgSteps prog base st exitId st := by
  simp only [compileStmtAux] at hm
  exact BvCfgSteps.step hm.head (by rfl) (BvCfgSteps.refl _ _)

theorem compileStmtAux_bv_steps_atomicInstr {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {s : GStmt} {op : SbOp} {ins : Cdna3Instr}
    (hop : s.atomicSbOp? = some op)
    (hins : compileAtomicInstr? s = some ins)
    (hm : BvProgBlocksMatch prog base (compileStmtAux base exitId s))
    (st : BvWaveState W) :
    BvCfgSteps prog base st exitId (execBvInstr ins st) := by
  have hcomp : compileStmtAux base exitId s =
      [{ id := base, label := s!"BB_{base}_{ins.mnemonic}",
         instrs := ins :: branchEnd exitId, succs := [exitId] }] := by
    cases s <;> simp [GStmt.atomicSbOp?, GStmt.atomicSbOpFor?] at hop <;> simp [compileStmtAux, hins]
  rw [hcomp] at hm
  have hex : execBvBlockInstrs (ins :: branchEnd exitId) st = (execBvInstr ins st, some exitId) := by
    cases s with
    | letScalar _ sop _ _ =>
        cases sop <;> simp [compileAtomicInstr?] at hins <;> subst hins <;> rfl
    | _ =>
        simp [GStmt.atomicSbOp?, GStmt.atomicSbOpFor?] at hop
        all_goals (simp [compileAtomicInstr?] at hins; subst hins; rfl)
  exact BvCfgSteps.step hm.head hex (BvCfgSteps.refl _ _)

theorem compileStmtAux_bv_steps_seq {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {s₁ s₂ : GStmt}
    (hm : BvProgBlocksMatch prog base (compileStmtAux base exitId (.seq s₁ s₂)))
    {st stMid stF : BvWaveState W}
    (h₁ : BvProgBlocksMatch prog base (compileStmtAux base (base + compileStmtLen s₁) s₁) →
      BvCfgSteps prog base st (base + compileStmtLen s₁) stMid)
    (h₂ : BvProgBlocksMatch prog (base + compileStmtLen s₁)
        (compileStmtAux (base + compileStmtLen s₁) exitId s₂) →
      BvCfgSteps prog (base + compileStmtLen s₁) stMid exitId stF) :
    BvCfgSteps prog base st exitId stF := by
  simp only [compileStmtAux] at hm
  have hm₁ := hm.append_left
  have hm₂ := hm.append_right
  rw [compileStmtAux_length] at hm₂
  exact (h₁ hm₁).trans (h₂ hm₂)

theorem compileStmtAux_bv_steps_ifScalar_true {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {cond : Nat} {t e : GStmt} {st₀ st₁ : BvWaveState W}
    (hm : BvProgBlocksMatch prog base (compileStmtAux base exitId (.ifScalar tag cond t e)))
    (hcond : st₀.sgprs cond ≠ 0#32)
    (ht : BvProgBlocksMatch prog (base + 1) (compileStmtAux (base + 1) exitId t) →
          BvCfgSteps prog (base + 1) { st₀ with scc := true } exitId st₁) :
    BvCfgSteps prog base st₀ exitId st₁ := by
  simp only [compileStmtAux] at hm
  have hmHdr := hm.head
  have hmTail := hm.tail
  have hmT := hmTail.append_left
  have hex : execBvBlockInstrs [.sCmpLgZeroU32 cond, .sCbranchScc1 (base + 1),
      .sBranch (base + 1 + compileStmtLen t)] st₀ = ({ st₀ with scc := true }, some (base + 1)) := by
    simp [execBvBlockInstrs, execBvInstr, hcond]
  exact BvCfgSteps.step hmHdr hex (ht hmT)

theorem compileStmtAux_bv_steps_ifScalar_false {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {cond : Nat} {t e : GStmt} {st₀ st₁ : BvWaveState W}
    (hm : BvProgBlocksMatch prog base (compileStmtAux base exitId (.ifScalar tag cond t e)))
    (hcond : st₀.sgprs cond = 0#32)
    (he : BvProgBlocksMatch prog (base + 1 + compileStmtLen t)
            (compileStmtAux (base + 1 + compileStmtLen t) exitId e) →
          BvCfgSteps prog (base + 1 + compileStmtLen t) { st₀ with scc := false } exitId st₁) :
    BvCfgSteps prog base st₀ exitId st₁ := by
  simp only [compileStmtAux] at hm
  have hmHdr := hm.head
  have hmTail := hm.tail
  have hmE := hmTail.append_right
  rw [compileStmtAux_length] at hmE
  have hex : execBvBlockInstrs [.sCmpLgZeroU32 cond, .sCbranchScc1 (base + 1),
      .sBranch (base + 1 + compileStmtLen t)] st₀ =
      ({ st₀ with scc := false }, some (base + 1 + compileStmtLen t)) := by
    simp [execBvBlockInstrs, execBvInstr, hcond]
  exact BvCfgSteps.step hmHdr hex (he hmE)

theorem compileStmtAux_bv_steps_predSplit_true {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {cond : Nat} {t e : GStmt} {st₀ st₁ : BvWaveState W}
    (hm : BvProgBlocksMatch prog base (compileStmtAux base exitId (.predSplit tag cond t e)))
    (hcond : st₀.sgprs cond ≠ 0#32)
    (ht : BvProgBlocksMatch prog (base + 1) (compileStmtAux (base + 1) exitId t) →
          BvCfgSteps prog (base + 1) { st₀ with scc := true } exitId st₁) :
    BvCfgSteps prog base st₀ exitId st₁ := by
  simp only [compileStmtAux] at hm
  have hmHdr := hm.head
  have hmTail := hm.tail
  have hmT := hmTail.append_left
  have hex : execBvBlockInstrs [.sCmpLgZeroU32 cond, .sCbranchScc1 (base + 1),
      .sBranch (base + 1 + compileStmtLen t)] st₀ = ({ st₀ with scc := true }, some (base + 1)) := by
    simp [execBvBlockInstrs, execBvInstr, hcond]
  exact BvCfgSteps.step hmHdr hex (ht hmT)

theorem compileStmtAux_bv_steps_predSplit_false {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {cond : Nat} {t e : GStmt} {st₀ st₁ : BvWaveState W}
    (hm : BvProgBlocksMatch prog base (compileStmtAux base exitId (.predSplit tag cond t e)))
    (hcond : st₀.sgprs cond = 0#32)
    (he : BvProgBlocksMatch prog (base + 1 + compileStmtLen t)
            (compileStmtAux (base + 1 + compileStmtLen t) exitId e) →
          BvCfgSteps prog (base + 1 + compileStmtLen t) { st₀ with scc := false } exitId st₁) :
    BvCfgSteps prog base st₀ exitId st₁ := by
  simp only [compileStmtAux] at hm
  have hmHdr := hm.head
  have hmTail := hm.tail
  have hmE := hmTail.append_right
  rw [compileStmtAux_length] at hmE
  have hex : execBvBlockInstrs [.sCmpLgZeroU32 cond, .sCbranchScc1 (base + 1),
      .sBranch (base + 1 + compileStmtLen t)] st₀ =
      ({ st₀ with scc := false }, some (base + 1 + compileStmtLen t)) := by
    simp [execBvBlockInstrs, execBvInstr, hcond]
  exact BvCfgSteps.step hmHdr hex (he hmE)

private theorem bvForRange_loop_rem {W : Nat} {prog : Cdna3Program} {base exitId iter lim : Nat}
    {body : GStmt} (hdrBlk latchBlk : Cdna3Block)
    (hhdr : prog.blocks[base]? = some hdrBlk)
    (hhdrIns : hdrBlk.instrs = [.sCmpLtU32 iter lim, .sCbranchScc1 (base + 1), .sBranch exitId])
    (hlatch : prog.blocks[base + 1 + compileStmtLen body]? = some latchBlk)
    (hlatchIns : latchBlk.instrs = [.sAddImm1U32 iter iter, .sBranch base])
    (Inv : Nat → BvWaveState W → Prop) (n : Nat)
    (hStep : ∀ i < n, ∀ st, Inv i st →
      st.sgprs iter < st.sgprs lim ∧
      ∃ st', BvCfgSteps prog (base + 1) { st with scc := true } (base + 1 + compileStmtLen body) st' ∧
             Inv (i + 1) (execBvInstr (.sAddImm1U32 iter iter) st'))
    (hDone : ∀ st, Inv n st → ¬ st.sgprs iter < st.sgprs lim) :
    ∀ rem k st, k + rem = n → Inv k st →
      ∃ stN, Inv n stN ∧ BvCfgSteps prog base st exitId { stN with scc := false } := by
  intro rem
  induction rem with
  | zero =>
      intro k st hkr hk
      have hkn : k = n := by omega
      subst hkn
      have hge := hDone st hk
      have hex : execBvBlockInstrs hdrBlk.instrs st = ({ st with scc := false }, some exitId) := by
        simp [hhdrIns, execBvBlockInstrs, execBvInstr, hge]
      exact ⟨st, hk, BvCfgSteps.step hhdr hex (BvCfgSteps.refl _ _)⟩
  | succ r ih =>
      intro k st hkr hk
      have hlt : k < n := by omega
      obtain ⟨hcmp, st', hbodySteps, hnextInv⟩ := hStep k hlt st hk
      have hexHdr : execBvBlockInstrs hdrBlk.instrs st = ({ st with scc := true }, some (base + 1)) := by
        simp [hhdrIns, execBvBlockInstrs, execBvInstr, hcmp]
      have hexLatch : execBvBlockInstrs latchBlk.instrs st' =
          (execBvInstr (.sAddImm1U32 iter iter) st', some base) := by
        simp [hlatchIns, execBvBlockInstrs]
      obtain ⟨stN, hInvN, hRest⟩ := ih (k + 1) (execBvInstr (.sAddImm1U32 iter iter) st') (by omega) hnextInv
      refine ⟨stN, hInvN, ?_⟩
      exact BvCfgSteps.step hhdr hexHdr (hbodySteps.trans (BvCfgSteps.step hlatch hexLatch hRest))

theorem compileStmtAux_bv_steps_forRange {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {iter lim : Nat} {trips : GDimExpr} {body : GStmt}
    (hm : BvProgBlocksMatch prog base (compileStmtAux base exitId (.forRange tag iter lim trips body)))
    (Inv : Nat → BvWaveState W → Prop) (n : Nat) (st₀ : BvWaveState W)
    (hInit : Inv 0 st₀)
    (hStep : ∀ i < n, ∀ st, Inv i st →
      st.sgprs iter < st.sgprs lim ∧
      ∃ st', (BvProgBlocksMatch prog (base + 1)
                (compileStmtAux (base + 1) (base + 1 + compileStmtLen body) body) →
              BvCfgSteps prog (base + 1) { st with scc := true }
                (base + 1 + compileStmtLen body) st') ∧
             Inv (i + 1) (execBvInstr (.sAddImm1U32 iter iter) st'))
    (hDone : ∀ st, Inv n st → ¬ st.sgprs iter < st.sgprs lim) :
    ∃ stN, Inv n stN ∧ BvCfgSteps prog base st₀ exitId { stN with scc := false } := by
  simp only [compileStmtAux] at hm
  have hmTail := hm.tail
  have hmBody := hmTail.append_left
  have hmLatch := hmTail.append_right
  rw [compileStmtAux_length] at hmLatch
  refine bvForRange_loop_rem
    { id := base, label := s!"BB_{base}_loop_{tag}",
      instrs := [.sCmpLtU32 iter lim, .sCbranchScc1 (base + 1), .sBranch exitId],
      succs := [base + 1, exitId] }
    { id := base + 1 + compileStmtLen body,
      label := s!"BB_{base + 1 + compileStmtLen body}_latch_{tag}",
      instrs := [.sAddImm1U32 iter iter, .sBranch base],
      succs := [base] }
    hm.head rfl hmLatch.head rfl Inv n
    (fun i hi st hinv => by
      obtain ⟨hlt, st', hbfn, hnext⟩ := hStep i hi st hinv
      exact ⟨hlt, st', hbfn hmBody, hnext⟩)
    hDone n 0 st₀ (Nat.zero_add n) hInit

private theorem bvPingPong_loop_rem {W : Nat} {prog : Cdna3Program}
    {hdrId p0Id p1Id latchId epiId iter lim : Nat}
    (hdrBlk latchBlk : Cdna3Block)
    (hhdr : prog.blocks[hdrId]? = some hdrBlk)
    (hhdrIns : hdrBlk.instrs = [.sCmpLtU32 iter lim, .sCbranchScc1 p0Id, .sBranch epiId])
    (hlatch : prog.blocks[latchId]? = some latchBlk)
    (hlatchIns : latchBlk.instrs = [.sAddImm1U32 iter iter, .sBranch hdrId])
    (Inv : Nat → BvWaveState W → Prop) (n : Nat)
    (hStep : ∀ i < n, ∀ st, Inv i st →
      st.sgprs iter < st.sgprs lim ∧
      ∃ stM stN,
        BvCfgSteps prog p0Id { st with scc := true } p1Id stM ∧
        BvCfgSteps prog p1Id stM latchId stN ∧
        Inv (i + 1) (execBvInstr (.sAddImm1U32 iter iter) stN))
    (hDone : ∀ st, Inv n st → ¬ st.sgprs iter < st.sgprs lim) :
    ∀ rem k st, k + rem = n → Inv k st →
      ∃ stN, Inv n stN ∧ BvCfgSteps prog hdrId st epiId { stN with scc := false } := by
  intro rem
  induction rem with
  | zero =>
      intro k st hkr hk
      have hkn : k = n := by omega
      subst hkn
      have hge := hDone st hk
      have hex : execBvBlockInstrs hdrBlk.instrs st = ({ st with scc := false }, some epiId) := by
        simp [hhdrIns, execBvBlockInstrs, execBvInstr, hge]
      exact ⟨st, hk, BvCfgSteps.step hhdr hex (BvCfgSteps.refl _ _)⟩
  | succ r ih =>
      intro k st hkr hk
      have hlt : k < n := by omega
      obtain ⟨hcmp, stM, stN, h0Steps, h1Steps, hnextInv⟩ := hStep k hlt st hk
      have hexHdr : execBvBlockInstrs hdrBlk.instrs st = ({ st with scc := true }, some p0Id) := by
        simp [hhdrIns, execBvBlockInstrs, execBvInstr, hcmp]
      have hexLatch : execBvBlockInstrs latchBlk.instrs stN =
          (execBvInstr (.sAddImm1U32 iter iter) stN, some hdrId) := by
        simp [hlatchIns, execBvBlockInstrs]
      obtain ⟨stOut, hInvOut, hRest⟩ := ih (k + 1) (execBvInstr (.sAddImm1U32 iter iter) stN) (by omega) hnextInv
      exact ⟨stOut, hInvOut,
        BvCfgSteps.step hhdr hexHdr (h0Steps.trans (h1Steps.trans (BvCfgSteps.step hlatch hexLatch hRest)))⟩

theorem compileStmtAux_bv_steps_pingPong {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {iter lim : Nat} {halfTrips : GDimExpr} {prolog phase0 phase1 epilog : GStmt}
    (hm : BvProgBlocksMatch prog base (compileStmtAux base exitId (.pingPong tag iter lim halfTrips prolog phase0 phase1 epilog)))
    (Inv : Nat → BvWaveState W → Prop) (n : Nat) (st₀ : BvWaveState W)
    (hProlog : BvProgBlocksMatch prog base (compileStmtAux base (base + compileStmtLen prolog) prolog) →
      ∃ stPr, BvCfgSteps prog base st₀ (base + compileStmtLen prolog) stPr ∧ Inv 0 stPr)
    (hStep : ∀ i < n, ∀ st, Inv i st →
      st.sgprs iter < st.sgprs lim ∧
      (BvProgBlocksMatch prog (base + compileStmtLen prolog + 1)
         (compileStmtAux (base + compileStmtLen prolog + 1)
           (base + compileStmtLen prolog + 1 + compileStmtLen phase0) phase0) →
       BvProgBlocksMatch prog (base + compileStmtLen prolog + 1 + compileStmtLen phase0)
         (compileStmtAux (base + compileStmtLen prolog + 1 + compileStmtLen phase0)
           (base + compileStmtLen prolog + 1 + compileStmtLen phase0 + compileStmtLen phase1) phase1) →
       ∃ stM stN,
         BvCfgSteps prog (base + compileStmtLen prolog + 1) { st with scc := true }
           (base + compileStmtLen prolog + 1 + compileStmtLen phase0) stM ∧
         BvCfgSteps prog (base + compileStmtLen prolog + 1 + compileStmtLen phase0) stM
           (base + compileStmtLen prolog + 1 + compileStmtLen phase0 + compileStmtLen phase1) stN ∧
         Inv (i + 1) (execBvInstr (.sAddImm1U32 iter iter) stN)))
    (hDone : ∀ st, Inv n st → ¬ st.sgprs iter < st.sgprs lim)
    {P : BvWaveState W → Prop}
    (hEpilog : ∀ stN, Inv n stN →
      BvProgBlocksMatch prog
        (base + compileStmtLen prolog + 1 + compileStmtLen phase0 + compileStmtLen phase1 + 1)
        (compileStmtAux
          (base + compileStmtLen prolog + 1 + compileStmtLen phase0 + compileStmtLen phase1 + 1)
          exitId epilog) →
      ∃ stF,
        BvCfgSteps prog
          (base + compileStmtLen prolog + 1 + compileStmtLen phase0 + compileStmtLen phase1 + 1)
          { stN with scc := false } exitId stF ∧ P stF) :
    ∃ stF, BvCfgSteps prog base st₀ exitId stF ∧ P stF := by
  let hdrId := base + compileStmtLen prolog
  let p0Id := hdrId + 1
  let p1Id := p0Id + compileStmtLen phase0
  let latchId := p1Id + compileStmtLen phase1
  let epiId := latchId + 1
  let blkPr := compileStmtAux base hdrId prolog
  let blk0 := compileStmtAux p0Id p1Id phase0
  let blk1 := compileStmtAux p1Id latchId phase1
  let blkEp := compileStmtAux epiId exitId epilog
  have hlenPr : blkPr.length = compileStmtLen prolog := compileStmtAux_length prolog _ _
  have hlen0 : blk0.length = compileStmtLen phase0 := compileStmtAux_length phase0 _ _
  have hlen1 : blk1.length = compileStmtLen phase1 := compileStmtAux_length phase1 _ _
  let hdrBlk : Cdna3Block :=
    { id := hdrId, label := s!"BB_{hdrId}_pp_hdr_{tag}",
      instrs := [.sCmpLtU32 iter lim, .sCbranchScc1 p0Id, .sBranch epiId],
      succs := [p0Id, epiId] }
  let latchBlk : Cdna3Block :=
    { id := latchId, label := s!"BB_{latchId}_pp_latch_{tag}",
      instrs := [.sAddImm1U32 iter iter, .sBranch hdrId],
      succs := [hdrId] }
  have hm' : BvProgBlocksMatch prog base
      (blkPr ++ ([hdrBlk] ++ (blk0 ++ (blk1 ++ ([latchBlk] ++ blkEp))))) := by
    simpa [hdrId, p0Id, p1Id, latchId, epiId, blkPr, blk0, blk1, blkEp,
           hdrBlk, latchBlk, compileStmtAux, List.append_assoc] using hm
  have hmPr := hm'.append_left
  have hmRest1 : BvProgBlocksMatch prog hdrId ([hdrBlk] ++ (blk0 ++ (blk1 ++ ([latchBlk] ++ blkEp)))) := by
    simpa [hdrId, hlenPr] using hm'.append_right
  have hmRest2 : BvProgBlocksMatch prog p0Id (blk0 ++ (blk1 ++ ([latchBlk] ++ blkEp))) := by
    simpa [p0Id, hdrId] using hmRest1.tail
  have hm0 := hmRest2.append_left
  have hmRest3 : BvProgBlocksMatch prog p1Id (blk1 ++ ([latchBlk] ++ blkEp)) := by
    simpa [p1Id, p0Id, hlen0] using hmRest2.append_right
  have hm1 := hmRest3.append_left
  have hmRest4 : BvProgBlocksMatch prog latchId ([latchBlk] ++ blkEp) := by
    simpa [latchId, p1Id, hlen1] using hmRest3.append_right
  have hmEp : BvProgBlocksMatch prog epiId blkEp := by
    simpa [epiId, latchId] using hmRest4.tail
  obtain ⟨stPr, hPrSteps, hInitInv⟩ := hProlog hmPr
  obtain ⟨stN, hInvN, hLoopSteps⟩ := bvPingPong_loop_rem
    hdrBlk latchBlk hmRest1.head rfl hmRest4.head rfl Inv n
    (fun i hi st hinv => by
      obtain ⟨hlt, hstepfn⟩ := hStep i hi st hinv
      obtain ⟨stM, stN, h0, h1, hnext⟩ := hstepfn hm0 hm1
      exact ⟨hlt, stM, stN, h0, h1, hnext⟩)
    hDone n 0 stPr (Nat.zero_add n) hInitInv
  obtain ⟨stF, hEpiSteps, hPost⟩ := hEpilog stN hInvN hmEp
  exact ⟨stF, hPrSteps.trans (hLoopSteps.trans hEpiSteps), hPost⟩

theorem compileStmtAux_bv_steps_call {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {nm : String} {body : GStmt}
    (hm : BvProgBlocksMatch prog base (compileStmtAux base exitId (.call nm body)))
    {st stF : BvWaveState W}
    (hBody : BvProgBlocksMatch prog base (compileStmtAux base exitId body) →
      BvCfgSteps prog base st exitId stF) :
    BvCfgSteps prog base st exitId stF := by
  simp only [compileStmtAux] at hm
  exact hBody hm

theorem compileStmtAux_bv_steps_ctaGrid {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {nCtas : GDimExpr} {w : Nat} {body : GStmt}
    (hm : BvProgBlocksMatch prog base (compileStmtAux base exitId (.ctaGrid tag nCtas w body)))
    {st stF : BvWaveState W}
    (hBody : BvProgBlocksMatch prog base (compileStmtAux base exitId body) →
      BvCfgSteps prog base st exitId stF) :
    BvCfgSteps prog base st exitId stF := by
  simp only [compileStmtAux] at hm
  exact hBody hm

theorem compileKernel_bv_exec_of_body {W : Nat} (k : GKernel) (st₀ stF : BvWaveState W)
    (hBody : BvProgBlocksMatch (compileKernel k) 0 (compileStmtAux 0 (compileStmtLen k.body) k.body) →
      BvCfgSteps (compileKernel k) 0 st₀ (compileStmtLen k.body) stF) :
    BvCfgExec (compileKernel k) st₀ stF := by
  have hSteps := hBody (bvProgBlocksMatch_compileKernel k)
  obtain ⟨exitBlk, hExit, hTerm⟩ := compileKernel_bv_exitBlock k stF
  exact ⟨compileStmtLen k.body, exitBlk, stF, hSteps, hExit, hTerm⟩

theorem compileKernel_bv_exec_of_exists {W : Nat} (k : GKernel) (st₀ : BvWaveState W)
    {P : BvWaveState W → Prop}
    (hBody : BvProgBlocksMatch (compileKernel k) 0 (compileStmtAux 0 (compileStmtLen k.body) k.body) →
      ∃ stF, BvCfgSteps (compileKernel k) 0 st₀ (compileStmtLen k.body) stF ∧ P stF) :
    ∃ stF, BvCfgExec (compileKernel k) st₀ stF ∧ P stF := by
  obtain ⟨stF, hSteps, hP⟩ := hBody (bvProgBlocksMatch_compileKernel k)
  obtain ⟨exitBlk, hExit, hTerm⟩ := compileKernel_bv_exitBlock k stF
  exact ⟨stF, ⟨compileStmtLen k.body, exitBlk, stF, hSteps, hExit, hTerm⟩, hP⟩

end OpLean.Lang
