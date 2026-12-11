/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.StraightRO

/-!
# 32-bit scalar constants on the machine (`OpLean.High.Const32`)

* `exec_const32`: `emitConst32 dst tmp c` (one `s_movk_i32` below `2^15`, else three non-negative
  15-bit chunks combined by `s_lshl_b32` / `s_add_u32`) leaves `c mod 2^32` in `s[dst]` and
  changes only `s[dst]`, `s[tmp]`; no range restriction on `c`;
* `exec_scalarMulConst`: `emitScalarMulConst dst src imm` leaves `s[src] * imm` in `s[dst]` for
  ANY constant `imm`, changing only `s[dst]`, `s38`, `s39`.

Moved here from `Compiler/IR/RowLeaf` (`const32_val`, `exec_const32`) and
`MultiWaveMatrixRefinement` so that every refinement layer can use them.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang OpLean.AMDGPU

set_option linter.concreteInstances false

variable [OpLean.Lang.HwFp]

omit [OpLean.Lang.HwFp] in
lemma bv_shl_eq_mul_pow (x : BitVec 32) {k : Nat} (hk : k < 32) :
    x <<< k = x * BitVec.ofNat 32 (2 ^ k) := by
  apply BitVec.eq_of_toNat_eq
  have hp : 2 ^ k < 2 ^ 32 := Nat.pow_lt_pow_right (by decide) hk
  simp [BitVec.toNat_shiftLeft, BitVec.toNat_mul, Nat.shiftLeft_eq, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt hp, Nat.mul_mod_mod]

omit [OpLean.Lang.HwFp] in
/-- The 15-bit-chunk materialisation of `emitConst32` computes `c mod 2^32`. -/
theorem const32_val (c : Nat) :
    (BitVec.ofNat 32 (c / 1073741824 % 4) <<< (15 &&& 31) + BitVec.ofNat 32 (c / 32768 % 32768)) <<<
        (15 &&& 31) + BitVec.ofNat 32 (c % 32768) = BitVec.ofNat 32 c := by
  have h15 : (15 &&& 31 : Nat) = 15 := by decide
  rw [h15, bv_shl_eq_mul_pow _ (by decide : 15 < 32), bv_shl_eq_mul_pow _ (by decide : 15 < 32)]
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_add, BitVec.toNat_mul, BitVec.toNat_ofNat]
  omega

section
variable {W : Nat} (ws : BvWaveState W)
theorem rxMovk_s (d k : Nat) : (execBvInstr (.sMovkI32 d k) ws).sgprs = bvSetIdx ws.sgprs d ((BitVec.ofNat 16 k).signExtend 32) := rfl
theorem rxMovk_v (d k : Nat) : (execBvInstr (.sMovkI32 d k) ws).vgprs = ws.vgprs := rfl
theorem rxMovk_h (d k : Nat) : (execBvInstr (.sMovkI32 d k) ws).hbm = ws.hbm := rfl
theorem rxMovk_l (d k : Nat) : (execBvInstr (.sMovkI32 d k) ws).lds = ws.lds := rfl
theorem rxMovk_k (d k : Nat) : (execBvInstr (.sMovkI32 d k) ws).kernarg = ws.kernarg := rfl
theorem rxShl_s (d a k : Nat) : (execBvInstr (.sLshlB32 d a k) ws).sgprs = bvSetIdx ws.sgprs d (ws.sgprs a <<< (k &&& 31)) := rfl
theorem rxShl_v (d a k : Nat) : (execBvInstr (.sLshlB32 d a k) ws).vgprs = ws.vgprs := rfl
theorem rxShl_h (d a k : Nat) : (execBvInstr (.sLshlB32 d a k) ws).hbm = ws.hbm := rfl
theorem rxShl_l (d a k : Nat) : (execBvInstr (.sLshlB32 d a k) ws).lds = ws.lds := rfl
theorem rxShl_k (d a k : Nat) : (execBvInstr (.sLshlB32 d a k) ws).kernarg = ws.kernarg := rfl
theorem rxAdd_s (d a b : Nat) : (execBvInstr (.sAddU32 d a b) ws).sgprs = bvSetIdx ws.sgprs d (ws.sgprs a + ws.sgprs b) := rfl
theorem rxAdd_v (d a b : Nat) : (execBvInstr (.sAddU32 d a b) ws).vgprs = ws.vgprs := rfl
theorem rxAdd_h (d a b : Nat) : (execBvInstr (.sAddU32 d a b) ws).hbm = ws.hbm := rfl
theorem rxAdd_l (d a b : Nat) : (execBvInstr (.sAddU32 d a b) ws).lds = ws.lds := rfl
theorem rxAdd_k (d a b : Nat) : (execBvInstr (.sAddU32 d a b) ws).kernarg = ws.kernarg := rfl
end

theorem exec_const32 {W : Nat} (ws : BvWaveState W) (dst tmp c : Nat) (hdt : dst ≠ tmp) :
    (execStraightRO (emitConst32 dst tmp c) ws).sgprs dst = BitVec.ofNat 32 c ∧
    (∀ s, s ≠ dst → s ≠ tmp → (execStraightRO (emitConst32 dst tmp c) ws).sgprs s = ws.sgprs s) ∧
    (execStraightRO (emitConst32 dst tmp c) ws).vgprs = ws.vgprs ∧
    (execStraightRO (emitConst32 dst tmp c) ws).hbm = ws.hbm ∧
    (execStraightRO (emitConst32 dst tmp c) ws).lds = ws.lds ∧
    (execStraightRO (emitConst32 dst tmp c) ws).kernarg = ws.kernarg := by
  unfold emitConst32
  split
  · rename_i h
    refine ⟨?_, fun s h1 _ => ?_, rfl, rfl, rfl, rfl⟩
    · simp only [execStraightRO_letScalar_movk, rxMovk_s, bvSetIdx_same, bv_signExtend_ofNat16_lt c h]
    · simp only [execStraightRO_letScalar_movk, rxMovk_s, bvSetIdx_of_ne _ _ h1]
  · have hA : c / 1073741824 % 4 < 32768 := by omega
    have hB : c / 32768 % 32768 < 32768 := by omega
    have hD : c % 32768 < 32768 := by omega
    have htd : tmp ≠ dst := fun h => hdt h.symm
    simp only [execStraightRO_seq, execStraightRO_letScalar_movk, execStraightRO_letScalar_shl,
        execStraightRO_letScalar_add, rxMovk_s, rxMovk_v, rxMovk_h, rxMovk_l, rxMovk_k, rxShl_s, rxShl_v, rxShl_h, rxShl_l,
        rxShl_k, rxAdd_s, rxAdd_v, rxAdd_h, rxAdd_l, rxAdd_k]
    refine ⟨?_, fun s h1 h2 => ?_, trivial, trivial, trivial, trivial⟩
    · simp only [bvSetIdx_same, bvSetIdx_of_ne _ _ hdt,
        bv_signExtend_ofNat16_lt _ hA, bv_signExtend_ofNat16_lt _ hB, bv_signExtend_ofNat16_lt _ hD]
      exact const32_val c
    · simp only [bvSetIdx_of_ne _ _ h1, bvSetIdx_of_ne _ _ h2]

section
variable {W : Nat} (ws : BvWaveState W)
theorem rxMul_s (d a b : Nat) : (execBvInstr (.sMulI32 d a b) ws).sgprs = bvSetIdx ws.sgprs d (ws.sgprs a * ws.sgprs b) := rfl
theorem rxMul_v (d a b : Nat) : (execBvInstr (.sMulI32 d a b) ws).vgprs = ws.vgprs := rfl
theorem rxMul_h (d a b : Nat) : (execBvInstr (.sMulI32 d a b) ws).hbm = ws.hbm := rfl
theorem rxMul_l (d a b : Nat) : (execBvInstr (.sMulI32 d a b) ws).lds = ws.lds := rfl
theorem rxMul_k (d a b : Nat) : (execBvInstr (.sMulI32 d a b) ws).kernarg = ws.kernarg := rfl
end

omit [OpLean.Lang.HwFp] in
theorem emitConst32_straightRO (d t c : Nat) : IsStraightRO (emitConst32 d t c) = true := by
  unfold emitConst32; split <;> rfl

omit [OpLean.Lang.HwFp] in
/-- A power of two (`isPow2Bool`) is `2 ^ Nat.log2 n`. -/
theorem isPow2Bool_eq_two_pow {n : Nat} (h : isPow2Bool n = true) : 2 ^ Nat.log2 n = n := by
  simp only [isPow2Bool, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  obtain ⟨hpos, hand⟩ := h
  have hle : 2 ^ Nat.log2 n ≤ n := Nat.log2_self_le (by omega)
  have hlt : n < 2 ^ (Nat.log2 n + 1) := Nat.lt_log2_self
  generalize Nat.log2 n = k at hle hlt ⊢
  refine Nat.le_antisymm hle (Nat.not_lt.mp fun hgt => ?_)
  -- every `x ∈ [2^k, 2^(k+1))` has bit `k` set; `n` and `n - 1` both lie there
  have hbit : ∀ x, 2 ^ k ≤ x → x < 2 ^ (k + 1) → x.testBit k = true := by
    intro x h1 h2
    rw [Nat.pow_succ] at h2
    have ha : x - 2 ^ k < 2 ^ k := by omega
    have e : x = 2 ^ k + (x - 2 ^ k) := by omega
    rw [e, Nat.testBit_two_pow_add_eq, Nat.testBit_lt_two_pow ha]; rfl
  have hk : Nat.testBit (n &&& (n - 1)) k = true := by
    rw [Nat.testBit_and, hbit n hle hlt, hbit (n - 1) (by omega) (by omega)]; rfl
  rw [hand, Nat.zero_testBit] at hk
  exact Bool.false_ne_true hk

omit [OpLean.Lang.HwFp] in
theorem emitScalarMulConst_straightRO (dst src imm : Nat) :
    IsStraightRO (emitScalarMulConst dst src imm) = true := by
  unfold emitScalarMulConst
  split
  · rfl
  · split
    · rfl
    · simp [IsStraightRO, emitConst32_straightRO]

/-- **`emitScalarMulConst` computes `s[dst] = s[src] * imm` for ANY constant** (one `s_mov` for
`1`, one `s_lshl` for a power of two below `2^32`, otherwise `emitConst32` into `s39` (scratch
`s38`) and `s_mul_i32`); every other SGPR except `s38`, `s39` is preserved. -/
theorem exec_scalarMulConst {W : Nat} (ws : BvWaveState W) (dst src imm : Nat)
    (hsrc38 : src ≠ 38) (hsrc39 : src ≠ 39) :
    (execStraightRO (emitScalarMulConst dst src imm) ws).sgprs dst =
        ws.sgprs src * BitVec.ofNat 32 imm ∧
    (∀ s, s ≠ dst → s ≠ 38 → s ≠ 39 →
        (execStraightRO (emitScalarMulConst dst src imm) ws).sgprs s = ws.sgprs s) ∧
    (execStraightRO (emitScalarMulConst dst src imm) ws).vgprs = ws.vgprs ∧
    (execStraightRO (emitScalarMulConst dst src imm) ws).hbm = ws.hbm ∧
    (execStraightRO (emitScalarMulConst dst src imm) ws).lds = ws.lds ∧
    (execStraightRO (emitScalarMulConst dst src imm) ws).kernarg = ws.kernarg := by
  unfold emitScalarMulConst
  by_cases h1 : (imm == 1) = true
  · have him1 : imm = 1 := by simpa using h1
    subst him1
    simp only [h1, ↓reduceIte, execStraightRO_letScalar_mov]
    dsimp only [execBvInstr]
    refine ⟨?_, fun s hs _ _ => bvSetIdx_of_ne _ _ hs, rfl, rfl, rfl, rfl⟩
    rw [bvSetIdx_same, show BitVec.ofNat 32 1 = 1#32 from rfl, BitVec.mul_one]
  · simp only [h1, Bool.false_eq_true, ↓reduceIte]
    by_cases hp : (isPow2Bool imm && decide (Nat.log2 imm < 32)) = true
    · simp only [hp, ↓reduceIte, execStraightRO_letScalar_shl]
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hp
      dsimp only [execBvInstr]
      refine ⟨?_, fun s hs _ _ => bvSetIdx_of_ne _ _ hs, rfl, rfl, rfl, rfl⟩
      have hAnd : Nat.log2 imm &&& 31 = Nat.log2 imm := by
        have h31 : (31 : Nat) = 2 ^ 5 - 1 := rfl
        rw [h31, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt (by omega)]
      rw [bvSetIdx_same, hAnd, bv_shl_eq_mul_pow _ hp.2, isPow2Bool_eq_two_pow hp.1]
    · simp only [hp, Bool.false_eq_true, ↓reduceIte, execStraightRO_seq,
        execStraightRO_letScalar_mul]
      obtain ⟨c1, c2, c3, c4, c5, c6⟩ := exec_const32 ws 39 38 imm (by decide)
      refine ⟨?_, fun s hs h38 h39 => ?_, ?_, ?_, ?_, ?_⟩
      · rw [rxMul_s, bvSetIdx_same, c1, c2 src hsrc39 hsrc38]
      · rw [rxMul_s, bvSetIdx_of_ne _ _ hs, c2 s h39 h38]
      · rw [rxMul_v, c3]
      · rw [rxMul_h, c4]
      · rw [rxMul_l, c5]
      · rw [rxMul_k, c6]

end OpLean.High
