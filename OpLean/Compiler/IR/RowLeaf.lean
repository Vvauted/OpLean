/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.IR.ScalarComplete
public import OpLean.High.LinearGTrace

/-!
# Row tiles on the machine (`OpLean.Compiler.IR.RowLeaf`)

Per-construct machine lemmas of the row-tile leaves `loadRows` / `storeRows` of the IR
(several words per lane, origin row `wg_id_y`, arbitrary row stride; stride `0` is a broadcast
load), at the workgroup layer `BvWgGStmtWP` where the compositional simulation
`lowerHStmt_sim` lives:

* `emitConst32` materialises ANY 32-bit constant (one `s_movk_i32` below `2^15`, else three
  non-negative 15-bit chunks) -- `exec_const32`; no immediate range restriction;
* `loadRows_wp`: the lowering (`emitRowsBase` + one address computation and `global_load_b32`
  per element) is straight-line read-only; its final register file is `rowLoadRegs` (the IR
  semantics) on every VGPR `>= 8`, scratch only in `v[2]`, `v[4]`, `s[36..39]`;
* `storeRows_wp`: one lane-ordered workgroup write per element (`hbmWriteAtomic`; the lanes of
  one element are pairwise distinct while `4 * 32 NW <= 2^32`), final HBM `rowStoreHbm`;
* `storeRows_drf`: race freedom of the lock-step trace of a store (the write envelope of wave `u`
  is the words of its own lanes; disjoint across waves while the tile spans at most `2^30` words).

The byte offset is 32-bit arithmetic (as on the machine: `v[2]` is a 32-bit VGPR), and the IR
semantics `rowAddr` models exactly that wrap, so the load lemma needs no address bound.
-/

@[expose] public section

namespace OpLean.Compiler.IR

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.Compiler.Language

set_option linter.concreteInstances false

variable [OpLean.Lang.HwFp]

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
theorem rxSrc_v (l : Fin W) (r : Nat) : bvEvalValuSrc ws l (.reg (GRegSpan.v r 1)) = ws.vgprs l r := rfl
theorem rxSrc_s (l : Fin W) (r : Nat) : bvEvalValuSrc ws l (.reg (GRegSpan.s r 1)) = ws.sgprs r := rfl
theorem rxSrc_i (l : Fin W) (k : Nat) : bvEvalValuSrc ws l (.imm k) = BitVec.ofNat 32 k := rfl
theorem rxValu_v (op : GValuOp) (d : Nat) (srcs : List GValuSrc) : (execBvInstr (.vAluOp op (GRegSpan.v d 1) srcs) ws).vgprs =
    bvSetLaneReg ws.vgprs d (fun l => bvEvalValuOp op (bvEvalValuSrc ws l (srcs[0]?.getD (.imm 0)))
      (bvEvalValuSrc ws l (srcs[1]?.getD (.imm 0))) (bvEvalValuSrc ws l (srcs[2]?.getD (.imm 0)))) := by
  simp [execBvInstr]
theorem rxValu_s (op : GValuOp) (d : Nat) (srcs : List GValuSrc) : (execBvInstr (.vAluOp op (GRegSpan.v d 1) srcs) ws).sgprs = ws.sgprs := by
  simp [execBvInstr]
theorem rxValu_h (op : GValuOp) (d : Nat) (srcs : List GValuSrc) : (execBvInstr (.vAluOp op (GRegSpan.v d 1) srcs) ws).hbm = ws.hbm := by
  simp [execBvInstr]
theorem rxValu_l (op : GValuOp) (d : Nat) (srcs : List GValuSrc) : (execBvInstr (.vAluOp op (GRegSpan.v d 1) srcs) ws).lds = ws.lds := by
  simp [execBvInstr]
theorem rxValu_k (op : GValuOp) (d : Nat) (srcs : List GValuSrc) : (execBvInstr (.vAluOp op (GRegSpan.v d 1) srcs) ws).kernarg = ws.kernarg := by
  simp [execBvInstr]
theorem rxLoad_v (d va sa off : Nat) : (execBvInstr (.globalLoad .b32 (GRegSpan.v d 1) va sa off) ws).vgprs =
    bvSetLaneReg ws.vgprs d (fun l => ws.hbm (bvAddr64 (ws.sgprs sa) (ws.sgprs (sa + 1)) + BitVec.ofNat 64 off +
      (ws.vgprs l va).zeroExtend 64 + BitVec.ofNat 64 (4 * 0))) := by
  simp [execBvInstr, GWidth.dwords]
theorem rxLoad_s (d va sa off : Nat) : (execBvInstr (.globalLoad .b32 (GRegSpan.v d 1) va sa off) ws).sgprs = ws.sgprs := by
  simp [execBvInstr, GWidth.dwords]
theorem rxLoad_h (d va sa off : Nat) : (execBvInstr (.globalLoad .b32 (GRegSpan.v d 1) va sa off) ws).hbm = ws.hbm := by
  simp [execBvInstr, GWidth.dwords]
theorem rxLoad_l (d va sa off : Nat) : (execBvInstr (.globalLoad .b32 (GRegSpan.v d 1) va sa off) ws).lds = ws.lds := by
  simp [execBvInstr, GWidth.dwords]
theorem rxLoad_k (d va sa off : Nat) : (execBvInstr (.globalLoad .b32 (GRegSpan.v d 1) va sa off) ws).kernarg = ws.kernarg := by
  simp [execBvInstr, GWidth.dwords]
end

theorem exec_rowsBase {W : Nat} (ws : BvWaveState W) (rs : Nat) :
    (execStraightRO (emitRowsBase rs) ws).sgprs 36 = ws.sgprs 3 * BitVec.ofNat 32 rs ∧
    (∀ s, s ≠ 36 → s ≠ 38 → s ≠ 39 → (execStraightRO (emitRowsBase rs) ws).sgprs s = ws.sgprs s) ∧
    (execStraightRO (emitRowsBase rs) ws).vgprs = ws.vgprs ∧
    (execStraightRO (emitRowsBase rs) ws).hbm = ws.hbm ∧
    (execStraightRO (emitRowsBase rs) ws).lds = ws.lds ∧
    (execStraightRO (emitRowsBase rs) ws).kernarg = ws.kernarg := by
  obtain ⟨c1, c2, c3, c4, c5, c6⟩ := exec_const32 ws 39 38 rs (by decide)
  simp only [emitRowsBase, execStraightRO_seq, execStraightRO_letScalar_mul, rxMul_s, rxMul_v, rxMul_h,
    rxMul_l, rxMul_k, c3, c4, c5, c6, bvSetIdx_same]
  refine ⟨?_, fun s h1 h2 h3 => ?_, trivial, trivial, trivial, trivial⟩
  · rw [c2 3 (by decide) (by decide), c1]
  · rw [bvSetIdx_of_ne _ _ h1, c2 s h3 h2]

theorem exec_rowElemAddr {W : Nat} (ws : BvWaveState W) (cta e : Nat) :
    (∀ l, (execStraightRO (emitRowElemAddr cta e) ws).vgprs l 2 =
      (ws.sgprs 36 + BitVec.ofNat 32 (e * cta) + ws.vgprs l 0) * 4#32) ∧
    (∀ l r, r ≠ 2 → r ≠ 4 → (execStraightRO (emitRowElemAddr cta e) ws).vgprs l r = ws.vgprs l r) ∧
    (∀ s, s ≠ 37 → s ≠ 38 → (execStraightRO (emitRowElemAddr cta e) ws).sgprs s = ws.sgprs s) ∧
    (execStraightRO (emitRowElemAddr cta e) ws).hbm = ws.hbm ∧
    (execStraightRO (emitRowElemAddr cta e) ws).lds = ws.lds ∧
    (execStraightRO (emitRowElemAddr cta e) ws).kernarg = ws.kernarg := by
  obtain ⟨c1, c2, c3, c4, c5, c6⟩ := exec_const32 ws 37 38 (e * cta) (by decide)
  simp only [emitRowElemAddr, execStraightRO_seq, execStraightRO_letScalar_add, execStraightRO_valuOp,
    rxAdd_s, rxAdd_v, rxAdd_h, rxAdd_l, rxAdd_k, rxValu_v, rxValu_s, rxValu_h, rxValu_l, rxValu_k, c3, c4, c5, c6]
  refine ⟨fun l => ?_, fun l r h2 h4 => ?_, fun s h1 h2 => ?_, trivial, trivial, trivial⟩
  · simp only [bvSetLaneReg_same, List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some,
      bvEvalValuOp, rxSrc_v, rxSrc_s, rxSrc_i, rxValu_v, rxAdd_s, rxAdd_v, c3,
      bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 4), bvSetIdx_same, c1, c2 36 (by decide) (by decide)]
    rw [show ((BitVec.ofNat 32 2).toNat &&& 31) = 2 by decide, bv_shl_eq_mul_pow _ (by decide : 2 < 32)]
    rfl
  · simp only [bvSetLaneReg_of_ne _ _ h2, bvSetLaneReg_of_ne _ _ h4]
  · rw [bvSetIdx_of_ne _ _ h1, c2 s h1 h2]

omit [OpLean.Lang.HwFp] in
theorem rowAddr_eq (ptr : BitVec 64) (Y rs cta e t : Nat) :
    ptr + BitVec.ofNat 64 0 +
      (((BitVec.ofNat 32 Y * BitVec.ofNat 32 rs + BitVec.ofNat 32 (e * cta) + BitVec.ofNat 32 t) *
        4#32).zeroExtend 64) + BitVec.ofNat 64 (4 * 0) = rowAddr ptr Y rs cta e t := by
  unfold rowAddr
  rw [← BitVec.ofNat_mul, ← BitVec.ofNat_add, ← BitVec.ofNat_add,
    show (4#32) = BitVec.ofNat 32 4 from rfl, ← BitVec.ofNat_mul]
  simp only [Nat.mul_zero, BitVec.add_zero]
  rw [show (Y * rs + e * cta + t) * 4 = 4 * (Y * rs + e * cta + t) by ring]

/-- Wave-level execution of the element loop of `loadRows`. -/
theorem exec_loadRowsAux (NW cta tid dstId Y rs : Nat) (ptr : BitVec 64) (hcta : cta = NW * 32)
    (w : Fin NW) :
    ∀ n e (ws : BvWaveState 32) (R : Fin NW → Fin 32 → Nat → BitVec 32),
      dstId + e + n ≤ 40 →
      ws.sgprs 36 = BitVec.ofNat 32 Y * BitVec.ofNat 32 rs →
      bvAddr64 (ws.sgprs (physPtrSaddr tid)) (ws.sgprs (physPtrSaddr tid + 1)) = ptr →
      (∀ l : Fin 32, ws.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)) →
      (∀ l r, 8 ≤ r → ws.vgprs l r = R w l r) →
      (execStraightRO (emitLoadRowsAux cta tid dstId e n) ws).sgprs 36 = ws.sgprs 36 ∧
      (∀ s, s ≠ 37 → s ≠ 38 → (execStraightRO (emitLoadRowsAux cta tid dstId e n) ws).sgprs s = ws.sgprs s) ∧
      (∀ l, (execStraightRO (emitLoadRowsAux cta tid dstId e n) ws).vgprs l 0 = ws.vgprs l 0) ∧
      (execStraightRO (emitLoadRowsAux cta tid dstId e n) ws).hbm = ws.hbm ∧
      (execStraightRO (emitLoadRowsAux cta tid dstId e n) ws).lds = ws.lds ∧
      (execStraightRO (emitLoadRowsAux cta tid dstId e n) ws).kernarg = ws.kernarg ∧
      (∀ l r, 8 ≤ r → (execStraightRO (emitLoadRowsAux cta tid dstId e n) ws).vgprs l r =
        rowLoadRegs ws.hbm ptr Y rs dstId R e n w l r)
  | 0, e, ws, R, _, _, _, _, hR => ⟨rfl, fun _ _ _ => rfl, fun _ => rfl, rfl, rfl, rfl, fun l r hr => hR l r hr⟩
  | n + 1, e, ws, R, hd, h36, hp, h0, hR => by
      obtain ⟨a2, aV, aS, aH, aL, aK⟩ := exec_rowElemAddr ws cta e
      have hD : physVec1 (TileReg.vec (dstId + e)) = GRegSpan.v (8 + 4 * (dstId + e)) 1 := by
        simp [physVec1, TileReg.vec, Nat.mod_eq_of_lt (show dstId + e < 40 by omega)]
      have hsa : physPtrSaddr tid + 1 < 36 := by simp [physPtrSaddr]; omega
      have hS1 : ∀ s, s < 36 → (execStraightRO (emitRowElemAddr cta e) ws).sgprs s = ws.sgprs s :=
        fun s hs => aS s (by omega) (by omega)
      have e2v : (execStraightRO (.globalLoad (physVec1 (TileReg.vec (dstId + e))) 2 (physPtrSaddr tid) 0
            .b32 1 1) (execStraightRO (emitRowElemAddr cta e) ws)).vgprs =
          bvSetLaneReg (execStraightRO (emitRowElemAddr cta e) ws).vgprs (8 + 4 * (dstId + e)) (fun l =>
            ws.hbm (rowAddr ptr Y rs cta e (w.val * 32 + l.val))) := by
        rw [hD, execStraightRO_globalLoad, rxLoad_v]
        congr 1; funext l
        rw [hS1 _ (by omega), hS1 _ hsa, hp, a2 l, h36, h0 l, aH, rowAddr_eq]
      have e2s : (execStraightRO (.globalLoad (physVec1 (TileReg.vec (dstId + e))) 2 (physPtrSaddr tid) 0
            .b32 1 1) (execStraightRO (emitRowElemAddr cta e) ws)).sgprs =
          (execStraightRO (emitRowElemAddr cta e) ws).sgprs := by
        rw [hD, execStraightRO_globalLoad, rxLoad_s]
      have e2h : (execStraightRO (.globalLoad (physVec1 (TileReg.vec (dstId + e))) 2 (physPtrSaddr tid) 0
            .b32 1 1) (execStraightRO (emitRowElemAddr cta e) ws)).hbm = ws.hbm := by
        rw [hD, execStraightRO_globalLoad, rxLoad_h, aH]
      have e2l : (execStraightRO (.globalLoad (physVec1 (TileReg.vec (dstId + e))) 2 (physPtrSaddr tid) 0
            .b32 1 1) (execStraightRO (emitRowElemAddr cta e) ws)).lds = ws.lds := by
        rw [hD, execStraightRO_globalLoad, rxLoad_l, aL]
      have e2k : (execStraightRO (.globalLoad (physVec1 (TileReg.vec (dstId + e))) 2 (physPtrSaddr tid) 0
            .b32 1 1) (execStraightRO (emitRowElemAddr cta e) ws)).kernarg = ws.kernarg := by
        rw [hD, execStraightRO_globalLoad, rxLoad_k, aK]
      have ih := exec_loadRowsAux NW cta tid dstId Y rs ptr hcta w n (e + 1)
        (execStraightRO (.globalLoad (physVec1 (TileReg.vec (dstId + e))) 2 (physPtrSaddr tid) 0
            .b32 1 1) (execStraightRO (emitRowElemAddr cta e) ws))
        (setSReg R (dstId + e) (fun w l => ws.hbm (rowAddr ptr Y rs (NW * 32) e (w.val * 32 + l.val))))
        (by omega) (by rw [e2s, aS 36 (by decide) (by decide), h36])
        (by rw [e2s, hS1 _ (by omega), hS1 _ hsa, hp])
        (fun l => by rw [e2v, bvSetLaneReg_of_ne _ _ (by omega), aV l 0 (by decide) (by decide), h0 l])
        (fun l r hr => by
          rw [e2v]
          by_cases hr2 : r = 8 + 4 * (dstId + e)
          · subst hr2; simp [setSReg, sReg, hcta]
          · rw [bvSetLaneReg_of_ne _ _ hr2, aV l r (by omega) (by omega), hR l r hr]
            simp [setSReg, sReg, hr2])
      obtain ⟨i1, i2, i3, i4, i5, i6, i7⟩ := ih
      simp only [emitLoadRowsAux, execStraightRO_seq]
      refine ⟨?_, fun s h1 h2 => ?_, fun l => ?_, ?_, ?_, ?_, fun l r hr => ?_⟩
      · rw [i1, e2s, aS 36 (by decide) (by decide)]
      · rw [i2 s h1 h2, e2s, aS s h1 h2]
      · rw [i3 l, e2v, bvSetLaneReg_of_ne _ _ (by omega), aV l 0 (by decide) (by decide)]
      · rw [i4, e2h]
      · rw [i5, e2l]
      · rw [i6, e2k]
      · rw [i7 l r hr, e2h]; rfl

omit [OpLean.Lang.HwFp] in
theorem emitConst32_straightRO (d t c : Nat) : IsStraightRO (emitConst32 d t c) = true := by
  unfold emitConst32; split <;> rfl

omit [OpLean.Lang.HwFp] in
theorem emitRowsBase_straightRO (rs : Nat) : IsStraightRO (emitRowsBase rs) = true := by
  simp [emitRowsBase, IsStraightRO, emitConst32_straightRO]

omit [OpLean.Lang.HwFp] in
theorem emitRowElemAddr_straightRO (cta e : Nat) : IsStraightRO (emitRowElemAddr cta e) = true := by
  simp [emitRowElemAddr, IsStraightRO, emitConst32_straightRO]

omit [OpLean.Lang.HwFp] in
theorem emitLoadRowsAux_straightRO (cta tid d : Nat) :
    ∀ n e, IsStraightRO (emitLoadRowsAux cta tid d e n) = true
  | 0, _ => rfl
  | n + 1, e => by
      simp [emitLoadRowsAux, IsStraightRO, emitRowElemAddr_straightRO,
        emitLoadRowsAux_straightRO cta tid d n (e + 1)]

/-- **Workgroup-level simulation of the `loadRows` lowering.** -/
theorem loadRows_wp {NW : Nat} (rs tid dstId k Y : Nat) (ptr : BitVec 64) (cta : Nat)
    (hcta : cta = NW * 32) (hd : dstId + k ≤ 40) (bv : BvWorkgroupState NW 32)
    (R : Fin NW → Fin 32 → Nat → BitVec 32)
    (hY : ∀ w, (bv.waves w).sgprs 3 = BitVec.ofNat 32 Y)
    (hp : ∀ w, bvAddr64 ((bv.waves w).sgprs (physPtrSaddr tid))
      ((bv.waves w).sgprs (physPtrSaddr tid + 1)) = ptr)
    (h0 : ∀ w l, (bv.waves w).vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val))
    (hR : ∀ w l r, 8 ≤ r → (bv.waves w).vgprs l r = R w l r) :
    BvWgGStmtWP (.seq (emitRowsBase rs) (emitLoadRowsAux cta tid dstId 0 k)) bv (fun bvF =>
      bvF.hbm = bv.hbm ∧ bvF.lds = bv.lds ∧ bvF.kernarg = bv.kernarg ∧
      (∀ w s, (s < 36 ∨ 39 < s) → (bvF.waves w).sgprs s = (bv.waves w).sgprs s) ∧
      (∀ w l, (bvF.waves w).vgprs l 0 = (bv.waves w).vgprs l 0) ∧
      (∀ w l r, 8 ≤ r → (bvF.waves w).vgprs l r = rowLoadRegs bv.hbm ptr Y rs dstId R 0 k w l r)) := by
  have hro : IsStraightRO (.seq (emitRowsBase rs) (emitLoadRowsAux cta tid dstId 0 k)) = true := by
    simp [IsStraightRO, emitRowsBase_straightRO, emitLoadRowsAux_straightRO]
  refine .mono (bvWgGStmtWP_lift_ro hro bv) ?_
  rintro bvF rfl
  have hsa : physPtrSaddr tid + 1 < 36 := by simp [physPtrSaddr]; omega
  have hW : ∀ w : Fin NW,
      let ws1 := execStraightRO (emitRowsBase rs) (waveView bv w)
      ws1.sgprs 36 = BitVec.ofNat 32 Y * BitVec.ofNat 32 rs ∧
      (∀ s, s ≠ 36 → s ≠ 38 → s ≠ 39 → ws1.sgprs s = (bv.waves w).sgprs s) ∧
      ws1.vgprs = (bv.waves w).vgprs ∧ ws1.hbm = bv.hbm ∧ ws1.lds = bv.lds ∧ ws1.kernarg = bv.kernarg := by
    intro w
    obtain ⟨b1, b2, b3, b4, b5, b6⟩ := exec_rowsBase (waveView bv w) rs
    exact ⟨by rw [b1]; simp [hY w], b2, b3, b4, b5, b6⟩
  have hA : ∀ w : Fin NW, _ := fun w => by
    obtain ⟨b1, b2, b3, b4, b5, b6⟩ := hW w
    exact exec_loadRowsAux NW cta tid dstId Y rs ptr hcta w k 0
      (execStraightRO (emitRowsBase rs) (waveView bv w)) R (by omega) b1
      (by rw [b2 _ (by simp [physPtrSaddr]; omega) (by simp [physPtrSaddr]; omega)
          (by simp [physPtrSaddr]; omega), b2 _ (by omega) (by omega) (by omega)]; exact hp w)
      (fun l => by rw [b3]; exact h0 w l) (fun l r hr => by rw [b3]; exact hR w l r hr)
  refine ⟨rfl, rfl, rfl, fun w s hs => ?_, fun w l => ?_, fun w l r hr => ?_⟩
  · obtain ⟨_, b2, _⟩ := hW w
    obtain ⟨_, a2, _⟩ := hA w
    show (execStraightRO (emitLoadRowsAux cta tid dstId 0 k)
      (execStraightRO (emitRowsBase rs) (waveView bv w))).sgprs s = _
    rw [a2 s (by omega) (by omega), b2 s (by omega) (by omega) (by omega)]
  · obtain ⟨_, _, b3, _⟩ := hW w
    obtain ⟨_, _, a3, _⟩ := hA w
    show (execStraightRO (emitLoadRowsAux cta tid dstId 0 k)
      (execStraightRO (emitRowsBase rs) (waveView bv w))).vgprs l 0 = _
    rw [a3 l, b3]
  · obtain ⟨_, _, _, b4, _⟩ := hW w
    obtain ⟨_, _, _, _, _, _, a7⟩ := hA w
    show (execStraightRO (emitLoadRowsAux cta tid dstId 0 k)
      (execStraightRO (emitRowsBase rs) (waveView bv w))).vgprs l r = _
    rw [a7 l r hr, b4]

omit [OpLean.Lang.HwFp] in
/-- Row-tile addresses are injective on the element/lane index while the whole tile spans at most
`2^30` words (the 32-bit byte offset does not wrap within it). -/
theorem rowAddr_inj {ptr : BitVec 64} {Y rs cta e₁ e₂ t₁ t₂ K : Nat}
    (h₁ : e₁ * cta + t₁ < K) (h₂ : e₂ * cta + t₂ < K) (hK : 4 * K ≤ 2 ^ 32)
    (h : rowAddr ptr Y rs cta e₁ t₁ = rowAddr ptr Y rs cta e₂ t₂) :
    e₁ * cta + t₁ = e₂ * cta + t₂ := by
  unfold rowAddr at h
  have h' := congrArg BitVec.toNat ((BitVec.add_right_inj ptr).mp h)
  simp only [BitVec.toNat_setWidth, BitVec.toNat_ofNat] at h'
  rw [show Y * rs + e₁ * cta + t₁ = Y * rs + (e₁ * cta + t₁) by ring,
    show Y * rs + e₂ * cta + t₂ = Y * rs + (e₂ * cta + t₂) by ring] at h'
  generalize Y * rs = B at h'
  generalize e₁ * cta + t₁ = m₁ at h₁ h' ⊢
  generalize e₂ * cta + t₂ = m₂ at h₂ h' ⊢
  omega

omit [OpLean.Lang.HwFp] in
theorem rowAddr_lane_inj {ptr : BitVec 64} {Y rs cta e t₁ t₂ : Nat}
    (h₁ : t₁ < cta) (h₂ : t₂ < cta) (hK : 4 * cta ≤ 2 ^ 32)
    (h : rowAddr ptr Y rs cta e t₁ = rowAddr ptr Y rs cta e t₂) : t₁ = t₂ := by
  unfold rowAddr at h
  have h' := congrArg BitVec.toNat ((BitVec.add_right_inj ptr).mp h)
  simp only [BitVec.toNat_setWidth, BitVec.toNat_ofNat] at h'
  generalize Y * rs + e * cta = B at h'
  omega

omit [OpLean.Lang.HwFp] in
theorem flat_lane_inj {NW : Nat} {w₁ w₂ : Fin NW} {l₁ l₂ : Fin 32}
    (h : w₁.val * 32 + l₁.val = w₂.val * 32 + l₂.val) : w₁ = w₂ ∧ l₁ = l₂ := by
  have := l₁.isLt; have := l₂.isLt
  exact ⟨Fin.ext (by omega), Fin.ext (by omega)⟩

omit [OpLean.Lang.HwFp] in
theorem flat_lane_lt {NW : Nat} (w : Fin NW) (l : Fin 32) : w.val * 32 + l.val < NW * 32 := by
  have hw := w.isLt; have hl := l.isLt
  calc w.val * 32 + l.val < w.val * 32 + 32 := by omega
    _ = (w.val + 1) * 32 := by ring
    _ ≤ NW * 32 := Nat.mul_le_mul_right 32 hw

/-- **Workgroup-level simulation of one element of the `storeRows` lowering.** -/
theorem storeElem_wp {NW : Nat} (cta e tid srcId Y rs : Nat) (ptr : BitVec 64)
    (hcta : cta = NW * 32) (hNW : 4 * cta ≤ 2 ^ 32) (hs : srcId + e < 40)
    (bv : BvWorkgroupState NW 32) (R : Fin NW → Fin 32 → Nat → BitVec 32)
    (h36 : ∀ w, (bv.waves w).sgprs 36 = BitVec.ofNat 32 Y * BitVec.ofNat 32 rs)
    (hp : ∀ w, bvAddr64 ((bv.waves w).sgprs (physPtrSaddr tid))
      ((bv.waves w).sgprs (physPtrSaddr tid + 1)) = ptr)
    (h0 : ∀ w l, (bv.waves w).vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val))
    (hR : ∀ w l r, 8 ≤ r → (bv.waves w).vgprs l r = R w l r) :
    BvWgGStmtWP (.seq (emitRowElemAddr cta e)
        (.globalStore (physVec1 (TileReg.vec (srcId + e))) 2 (physPtrSaddr tid) 0 .b32 1 1)) bv
      (fun bvF =>
        bvF.hbm = wgWriteLanes bv.hbm (fun w l => rowAddr ptr Y rs cta e (w.val * 32 + l.val))
          (fun w l => R w l (sReg (srcId + e))) ∧
        bvF.lds = bv.lds ∧ bvF.kernarg = bv.kernarg ∧
        (∀ w s, s ≠ 37 → s ≠ 38 → (bvF.waves w).sgprs s = (bv.waves w).sgprs s) ∧
        (∀ w l r, r ≠ 2 → r ≠ 4 → (bvF.waves w).vgprs l r = (bv.waves w).vgprs l r)) := by
  refine .seq _ _ (bvWgGStmtWP_lift_ro (emitRowElemAddr_straightRO cta e) bv) ?_
  rintro st rfl
  have hD : physVec1 (TileReg.vec (srcId + e)) = GRegSpan.v (8 + 4 * (srcId + e)) 1 := by
    simp [physVec1, TileReg.vec, Nat.mod_eq_of_lt hs]
  have hsa : physPtrSaddr tid + 1 < 36 := by simp [physPtrSaddr]; omega
  rw [hD]
  set adr : Fin NW → Fin 32 → BitVec 64 := fun w l => rowAddr ptr Y rs cta e (w.val * 32 + l.val)
    with hadr
  set val : Fin NW → Fin 32 → BitVec 32 := fun w l => R w l (sReg (srcId + e)) with hval
  have hinj : ∀ w₁ w₂ l₁ l₂, adr w₁ l₁ = adr w₂ l₂ → w₁ = w₂ ∧ l₁ = l₂ := by
    intro w₁ w₂ l₁ l₂ h
    have := flat_lane_lt w₁ l₁; have := flat_lane_lt w₂ l₂
    exact flat_lane_inj (rowAddr_lane_inj (by omega) (by omega) hNW h)
  -- registers after the address code
  have hA : ∀ w : Fin NW, _ := fun w => exec_rowElemAddr (waveView bv w) cta e
  set st : BvWorkgroupState NW 32 := { bv with waves := fun w => privOfWaveState (execStraightRO (emitRowElemAddr cta e) (waveView bv w)) } with hst
  have hst_s : ∀ w s, s ≠ 37 → s ≠ 38 → (st.waves w).sgprs s = (bv.waves w).sgprs s :=
    fun w s h1 h2 => (hA w).2.2.1 s h1 h2
  have hst_v : ∀ w l r, r ≠ 2 → r ≠ 4 → (st.waves w).vgprs l r = (bv.waves w).vgprs l r :=
    fun w l r h1 h2 => (hA w).2.1 l r h1 h2
  have hst_2 : ∀ w l, (st.waves w).vgprs l 2 =
      ((bv.waves w).sgprs 36 + BitVec.ofNat 32 (e * cta) + (bv.waves w).vgprs l 0) * 4#32 :=
    fun w l => (hA w).1 l
  have hLaneAddr : ∀ w (l : Fin 32),
      bvAddr64 ((st.waves w).sgprs (physPtrSaddr tid)) ((st.waves w).sgprs (physPtrSaddr tid + 1)) +
        BitVec.ofNat 64 0 + ((st.waves w).vgprs l 2).zeroExtend 64 = adr w l := by
    intro w l
    rw [hst_s w _ (by simp [physPtrSaddr]; omega) (by simp [physPtrSaddr]; omega),
      hst_s w _ (by omega) (by omega), hp w, hst_2 w l, h36 w, h0 w l]
    have := rowAddr_eq ptr Y rs cta e (w.val * 32 + l.val)
    simpa using this
  have hVal : ∀ w (l : Fin 32), (st.waves w).vgprs l (8 + 4 * (srcId + e)) = val w l := by
    intro w l
    rw [hst_v w l _ (by omega) (by omega), hR w l _ (by omega)]
    rfl
  let Owned : Fin NW → BitVec 64 → Prop := fun w a => ∃ l, a = adr w l
  have hDisj : ∀ w₁ w₂ a, w₁ ≠ w₂ → Owned w₁ a → ¬ Owned w₂ a := by
    rintro w₁ w₂ a hne ⟨l₁, rfl⟩ ⟨l₂, h⟩
    exact hne (hinj _ _ _ _ h).1
  refine .hbmWriteAtomic st Owned st.waves (fun _ => wgWriteLanes bv.hbm adr val) rfl rfl hDisj ?_ ?_
  · intro w hbmCur _
    apply BvGStmtWP.atomic _ rfl rfl
    have hInjL : ∀ l₁ l₂ : Fin 32, adr w l₁ = adr w l₂ → l₁ = l₂ := fun l₁ l₂ h => (hinj _ _ _ _ h).2
    refine ⟨rfl, fun a ha => ?_, ?_, fun a ⟨l, ha⟩ => ?_⟩
    · simp only [execBvInstr, bvWriteLanesWidth_b32]
      rw [bvWriteLanes_outside]
      intro l hl
      apply ha
      refine ⟨l, ?_⟩
      rw [← hl]
      simpa using hLaneAddr w l
    · rfl
    · subst ha
      simp only [execBvInstr, bvWriteLanesWidth_b32]
      have hfun : (fun l : Fin 32 =>
          bvAddr64 ((waveView st w).sgprs (physPtrSaddr tid)) ((waveView st w).sgprs (physPtrSaddr tid + 1)) +
            BitVec.ofNat 64 0 + ((waveView st w).vgprs l 2).zeroExtend 64) = adr w :=
        funext fun l => hLaneAddr w l
      simp only [waveView_sgprs, waveView_vgprs] at hfun ⊢
      rw [hfun, bvWriteLanes_eq_of_inj _ _ _ hInjL l, wgWriteLanes_at _ _ _ hinj w l]
      simp only [bvReadSpanDword, GRegSpan.v, Nat.add_zero]
      exact hVal w l
  · intro outHbm hO hF
    refine ⟨?_, rfl, rfl, fun w s h1 h2 => hst_s w s h1 h2, fun w l r h1 h2 => hst_v w l r h1 h2⟩
    apply eq_wgWriteLanes
    · intro w l
      show outHbm (adr w l) = val w l
      rw [hO w (adr w l) ⟨l, rfl⟩, wgWriteLanes_at _ _ _ hinj w l]
    · intro a ha
      exact hF a (fun w ⟨l, hl⟩ => ha w l hl)

theorem storeRowsAux_wp {NW : Nat} (cta tid srcId Y rs : Nat) (ptr : BitVec 64)
    (hcta : cta = NW * 32) (hNW : 4 * cta ≤ 2 ^ 32) (R : Fin NW → Fin 32 → Nat → BitVec 32) :
    ∀ n e (bv : BvWorkgroupState NW 32), srcId + e + n ≤ 40 →
      (∀ w, (bv.waves w).sgprs 36 = BitVec.ofNat 32 Y * BitVec.ofNat 32 rs) →
      (∀ w, bvAddr64 ((bv.waves w).sgprs (physPtrSaddr tid))
        ((bv.waves w).sgprs (physPtrSaddr tid + 1)) = ptr) →
      (∀ w l, (bv.waves w).vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)) →
      (∀ w l r, 8 ≤ r → (bv.waves w).vgprs l r = R w l r) →
      BvWgGStmtWP (emitStoreRowsAux cta tid srcId e n) bv (fun bvF =>
        bvF.hbm = rowStoreHbm R ptr Y rs srcId bv.hbm e n ∧ bvF.lds = bv.lds ∧
        bvF.kernarg = bv.kernarg ∧
        (∀ w s, s ≠ 37 → s ≠ 38 → (bvF.waves w).sgprs s = (bv.waves w).sgprs s) ∧
        (∀ w l r, r ≠ 2 → r ≠ 4 → (bvF.waves w).vgprs l r = (bv.waves w).vgprs l r))
  | 0, e, bv, _, _, _, _, _ => .skip bv ⟨rfl, rfl, rfl, fun _ _ _ _ => rfl, fun _ _ _ _ _ => rfl⟩
  | n + 1, e, bv, hd, h36, hp, h0, hR => by
      have hsa : physPtrSaddr tid + 1 < 36 := by simp [physPtrSaddr]; omega
      refine .seq _ _ (storeElem_wp cta e tid srcId Y rs ptr hcta hNW (by omega) bv R h36 hp h0 hR) ?_
      rintro bv1 ⟨e1, e2, e3, e4, e5⟩
      refine .mono (storeRowsAux_wp cta tid srcId Y rs ptr hcta hNW R n (e + 1) bv1 (by omega)
        (fun w => by rw [e4 w 36 (by decide) (by decide)]; exact h36 w)
        (fun w => by
          rw [e4 w _ (by simp [physPtrSaddr]; omega) (by simp [physPtrSaddr]; omega),
            e4 w _ (by omega) (by omega)]; exact hp w)
        (fun w l => by rw [e5 w l 0 (by decide) (by decide)]; exact h0 w l)
        (fun w l r hr => by rw [e5 w l r (by omega) (by omega)]; exact hR w l r hr)) ?_
      rintro bvF ⟨f1, f2, f3, f4, f5⟩
      refine ⟨?_, f2.trans e2, f3.trans e3, fun w s h1 h2 => (f4 w s h1 h2).trans (e4 w s h1 h2),
        fun w l r h1 h2 => (f5 w l r h1 h2).trans (e5 w l r h1 h2)⟩
      rw [f1, e1]
      subst hcta
      rfl

theorem storeRows_wp {NW : Nat} (rs tid srcId k Y : Nat) (ptr : BitVec 64) (cta : Nat)
    (hcta : cta = NW * 32) (hNW : 4 * cta ≤ 2 ^ 32) (hs : srcId + k ≤ 40) (bv : BvWorkgroupState NW 32)
    (R : Fin NW → Fin 32 → Nat → BitVec 32)
    (hY : ∀ w, (bv.waves w).sgprs 3 = BitVec.ofNat 32 Y)
    (hp : ∀ w, bvAddr64 ((bv.waves w).sgprs (physPtrSaddr tid))
      ((bv.waves w).sgprs (physPtrSaddr tid + 1)) = ptr)
    (h0 : ∀ w l, (bv.waves w).vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val))
    (hR : ∀ w l r, 8 ≤ r → (bv.waves w).vgprs l r = R w l r) :
    BvWgGStmtWP (.seq (emitRowsBase rs) (emitStoreRowsAux cta tid srcId 0 k)) bv (fun bvF =>
      bvF.hbm = rowStoreHbm R ptr Y rs srcId bv.hbm 0 k ∧ bvF.lds = bv.lds ∧
      bvF.kernarg = bv.kernarg ∧
      (∀ w s, (s < 36 ∨ 39 < s) → (bvF.waves w).sgprs s = (bv.waves w).sgprs s) ∧
      (∀ w l r, r ≠ 2 → r ≠ 4 → (bvF.waves w).vgprs l r = (bv.waves w).vgprs l r)) := by
  have hsa : physPtrSaddr tid + 1 < 36 := by simp [physPtrSaddr]; omega
  refine .seq _ _ (bvWgGStmtWP_lift_ro (emitRowsBase_straightRO rs) bv) ?_
  rintro bv1 rfl
  have hW : ∀ w : Fin NW, _ := fun w => exec_rowsBase (waveView bv w) rs
  refine .mono (storeRowsAux_wp cta tid srcId Y rs ptr hcta hNW R k 0 _ (by omega)
    (fun w => by
      show (execStraightRO (emitRowsBase rs) (waveView bv w)).sgprs 36 = _
      rw [(hW w).1]; simp [hY w])
    (fun w => by
      show bvAddr64 ((execStraightRO (emitRowsBase rs) (waveView bv w)).sgprs _)
        ((execStraightRO (emitRowsBase rs) (waveView bv w)).sgprs _) = _
      rw [(hW w).2.1 _ (by simp [physPtrSaddr]; omega) (by simp [physPtrSaddr]; omega)
          (by simp [physPtrSaddr]; omega), (hW w).2.1 _ (by omega) (by omega) (by omega)]
      exact hp w)
    (fun w l => by
      show (execStraightRO (emitRowsBase rs) (waveView bv w)).vgprs l 0 = _
      rw [(hW w).2.2.1]; exact h0 w l)
    (fun w l r hr => by
      show (execStraightRO (emitRowsBase rs) (waveView bv w)).vgprs l r = _
      rw [(hW w).2.2.1]; exact hR w l r hr)) ?_
  rintro bvF ⟨f1, f2, f3, f4, f5⟩
  refine ⟨f1, f2, f3, fun w s hs => ?_, fun w l r h1 h2 => ?_⟩
  · rw [f4 w s (by omega) (by omega)]
    exact (hW w).2.1 s (by omega) (by omega) (by omega)
  · rw [f5 w l r h1 h2]
    exact congrFun (congrFun (hW w).2.2.1 l) r

theorem bvWgGStmtWP_post_of_gtrace' {NW W : Nat} (hNW : 0 < NW) {g : GStmt}
    {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop} {tr : MProg W}
    (hW : BvWgGStmtWP g st Q) (hT : GTrace g st tr) : Q (MProg.lockRun tr st) := by
  obtain ⟨tr', hT', hQ⟩ := bvWgGStmtWP_gtrace hW
  obtain rfl := GTrace.det hNW hT hT'
  exact hQ

omit [OpLean.Lang.HwFp] in
theorem emitRowElemAddr_noMem (cta e : Nat) :
    (emitRowElemAddr cta e).checkAll (fun ins => !instrTouchesMem ins) (fun _ => true) = true ∧
    (emitRowElemAddr cta e).hasBarrier = false := by
  unfold emitRowElemAddr emitConst32
  split <;> simp [GStmt.checkAll, compileAtomicInstr?, instrTouchesMem, GStmt.hasBarrier]

omit [OpLean.Lang.HwFp] in
theorem emitRowsBase_noMem (rs : Nat) :
    (emitRowsBase rs).checkAll (fun ins => !instrTouchesMem ins) (fun _ => true) = true ∧
    (emitRowsBase rs).hasBarrier = false := by
  unfold emitRowsBase emitConst32
  split <;> simp [GStmt.checkAll, compileAtomicInstr?, instrTouchesMem, GStmt.hasBarrier]

/-- The write envelope of a row store: wave `u` writes the addresses of its own lanes. -/
def rowStoreWH {NW : Nat} (ptr : BitVec 64) (Y rs cta k : Nat) (u : Fin NW) (a : BitVec 64) : Prop :=
  ∃ e, e < k ∧ ∃ l : Fin 32, a = rowAddr ptr Y rs cta e (u.val * 32 + l.val)

theorem storeRowsAux_fp {NW : Nat} (hNW : 0 < NW) (cta tid srcId Y rs k : Nat) (ptr : BitVec 64)
    (hcta : cta = NW * 32) (h4 : 4 * cta ≤ 2 ^ 32) :
    ∀ n e (st : BvWorkgroupState NW 32) (tr : MProg 32), srcId + e + n ≤ 40 → e + n ≤ k →
      (∀ w, (st.waves w).sgprs 36 = BitVec.ofNat 32 Y * BitVec.ofNat 32 rs) →
      (∀ w, bvAddr64 ((st.waves w).sgprs (physPtrSaddr tid))
        ((st.waves w).sgprs (physPtrSaddr tid + 1)) = ptr) →
      (∀ w l, (st.waves w).vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)) →
      GTrace (emitStoreRowsAux cta tid srcId e n) st tr →
      EpochFpOk (fun _ _ => False) (fun _ _ => False) (rowStoreWH ptr Y rs cta k)
        (fun _ _ => False) tr st
  | 0, e, st, tr, _, _, _, _, _, hT => by
      rw [show emitStoreRowsAux cta tid srcId e 0 = .skip from rfl, GTrace.skip_iff] at hT
      subst hT; exact EpochFpOk.nil _ _ _ _ st
  | n + 1, e, st, tr, hd, hk, h36, hp, h0, hT => by
      have hsa : physPtrSaddr tid + 1 < 36 := by simp [physPtrSaddr]; omega
      simp only [emitStoreRowsAux] at hT
      obtain ⟨trE, trR, hTE, hTR, rfl⟩ := GTrace.seq_iff.1 hT
      obtain ⟨trA, trS, hTA, hTS, rfl⟩ := GTrace.seq_iff.1 hTE
      have hA := bvWgGStmtWP_post_of_gtrace' hNW (bvWgGStmtWP_lift_ro (emitRowElemAddr_straightRO cta e) st) hTA
      have hD : physVec1 (TileReg.vec (srcId + e)) = GRegSpan.v (8 + 4 * (srcId + e)) 1 := by
        simp [physVec1, TileReg.vec, Nat.mod_eq_of_lt (show srcId + e < 40 by omega)]
      have hS := GTrace.atomic_inv hTS rfl (by simp) rfl
      subst hS
      refine EpochFpOk.append (EpochFpOk.append ?_ ?_) ?_
      · have := EpochFpOk.of_noMem hTA (emitRowElemAddr_noMem cta e).2 (emitRowElemAddr_noMem cta e).1
        exact this.mono (fun _ _ h => h.elim) (fun _ _ h => h.elim) (fun _ _ h => h.elim)
          (fun _ _ h => h.elim)
      · refine EpochFpOk.single_op (fun u => ⟨fun a ha => ?_, fun a ha => ?_, fun a ha => ?_,
          fun a ha => ?_⟩)
        · simp [instrOp, instrFp, MemFp.empty] at ha
        · simp [instrOp, instrFp, MemFp.empty] at ha
        · simp only [instrOp, instrFp] at ha
          obtain ⟨l, d, hd1, rfl⟩ := ha
          have hd0 : d = 0 := by simpa [GWidth.dwords] using hd1
          subst hd0
          refine ⟨e, by omega, l, ?_⟩
          rw [hA]
          obtain ⟨a2, _, aS, _⟩ := exec_rowElemAddr (waveView st u) cta e
          simp only [privOfWaveState]
          rw [aS _ (by simp [physPtrSaddr]; omega) (by simp [physPtrSaddr]; omega),
            aS _ (by omega) (by omega), a2 l]
          simp only [waveView_sgprs, waveView_vgprs]
          rw [hp u, h36 u, h0 u l]
          have := rowAddr_eq ptr Y rs cta e (u.val * 32 + l.val)
          simpa using this
        · simp [instrOp, instrFp, MemFp.empty] at ha
      · have hE := bvWgGStmtWP_post_of_gtrace' hNW (storeElem_wp cta e tid srcId Y rs ptr hcta h4 (by omega) st
          (fun w l r => (st.waves w).vgprs l r) h36 hp h0 (fun _ _ _ _ => rfl))
          (GTrace.seq hTA hTS)
        obtain ⟨_, _, _, e4, e5⟩ := hE
        exact storeRowsAux_fp hNW cta tid srcId Y rs k ptr hcta h4 n (e + 1) _ trR (by omega) (by omega)
          (fun w => by rw [e4 w 36 (by decide) (by decide)]; exact h36 w)
          (fun w => by
            rw [e4 w _ (by simp [physPtrSaddr]; omega) (by simp [physPtrSaddr]; omega),
              e4 w _ (by omega) (by omega)]; exact hp w)
          (fun w l => by rw [e5 w l 0 (by decide) (by decide)]; exact h0 w l) hTR

/-- **Race freedom of a row store**: distinct waves write distinct words while the whole tile
spans at most `2^30` words. -/
theorem storeRows_drf {NW : Nat} (hNW : 0 < NW) (rs tid srcId k Y : Nat) (ptr : BitVec 64)
    (cta : Nat) (hcta : cta = NW * 32) (hK : 4 * (k * cta) ≤ 2 ^ 32) (hs : srcId + k ≤ 40)
    (bv : BvWorkgroupState NW 32)
    (hY : ∀ w, (bv.waves w).sgprs 3 = BitVec.ofNat 32 Y)
    (hp : ∀ w, bvAddr64 ((bv.waves w).sgprs (physPtrSaddr tid))
      ((bv.waves w).sgprs (physPtrSaddr tid + 1)) = ptr)
    (h0 : ∀ w l, (bv.waves w).vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val))
    {tr : MProg 32}
    (hT : GTrace (.seq (emitRowsBase rs) (emitStoreRowsAux cta tid srcId 0 k)) bv tr) :
    DrfAlongLockstep tr bv := by
  have hsa : physPtrSaddr tid + 1 < 36 := by simp [physPtrSaddr]; omega
  have h4 : k = 0 ∨ 4 * cta ≤ 2 ^ 32 := by
    rcases Nat.eq_zero_or_pos k with h | h
    · exact Or.inl h
    · refine Or.inr (le_trans ?_ hK)
      exact Nat.mul_le_mul_left 4 (Nat.le_mul_of_pos_left cta h)
  obtain ⟨tr₁, tr₂, hT₁, hT₂, rfl⟩ := GTrace.seq_iff.1 hT
  have hB := bvWgGStmtWP_post_of_gtrace' hNW (bvWgGStmtWP_lift_ro (emitRowsBase_straightRO rs) bv) hT₁
  have hW : ∀ w : Fin NW, _ := fun w => exec_rowsBase (waveView bv w) rs
  have hEnv : EpochFpOk (fun _ _ => False) (fun _ _ => False) (rowStoreWH ptr Y rs cta k)
      (fun _ _ => False) (tr₁ ++ tr₂) bv := by
    refine EpochFpOk.append ?_ ?_
    · have := EpochFpOk.of_noMem hT₁ (emitRowsBase_noMem rs).2 (emitRowsBase_noMem rs).1
      exact this.mono (fun _ _ h => h.elim) (fun _ _ h => h.elim) (fun _ _ h => h.elim)
        (fun _ _ h => h.elim)
    · rcases h4 with h4 | h4
      · subst h4
        rw [show emitStoreRowsAux cta tid srcId 0 0 = .skip from rfl, GTrace.skip_iff] at hT₂
        subst hT₂; exact EpochFpOk.nil _ _ _ _ _
      · rw [hB] at hT₂ ⊢
        refine storeRowsAux_fp hNW cta tid srcId Y rs k ptr hcta h4 k 0 _ tr₂ (by omega) (by omega)
          (fun w => ?_) (fun w => ?_) (fun w l => ?_) hT₂
        · show (execStraightRO (emitRowsBase rs) (waveView bv w)).sgprs 36 = _
          rw [(hW w).1]; simp [hY w]
        · show bvAddr64 ((execStraightRO (emitRowsBase rs) (waveView bv w)).sgprs _)
            ((execStraightRO (emitRowsBase rs) (waveView bv w)).sgprs _) = _
          rw [(hW w).2.1 _ (by simp [physPtrSaddr]; omega) (by simp [physPtrSaddr]; omega)
              (by simp [physPtrSaddr]; omega), (hW w).2.1 _ (by omega) (by omega) (by omega)]
          exact hp w
        · show (execStraightRO (emitRowsBase rs) (waveView bv w)).vgprs l 0 = _
          rw [(hW w).2.2.1]; exact h0 w l
  refine hEnv.drf (fun _ _ _ _ h => h.elim) (fun u₁ u₂ a hne h₁ => ⟨fun h => h.elim, ?_⟩)
  rintro ⟨e₂, he₂, l₂, h₂⟩
  obtain ⟨e₁, he₁, l₁, h₁'⟩ := h₁
  have h : rowAddr ptr Y rs cta e₁ (u₁.val * 32 + l₁.val) =
      rowAddr ptr Y rs cta e₂ (u₂.val * 32 + l₂.val) := h₁'.symm.trans h₂
  have hlt1 : u₁.val * 32 + l₁.val < cta := hcta ▸ flat_lane_lt u₁ l₁
  have hlt2 : u₂.val * 32 + l₂.val < cta := hcta ▸ flat_lane_lt u₂ l₂
  have helt : ∀ e f, e < k → f < cta → e * cta + f < k * cta := fun e f he hf => by
    calc e * cta + f < e * cta + cta := by omega
      _ = (e + 1) * cta := by ring
      _ ≤ k * cta := Nat.mul_le_mul_right _ he
  have hm := rowAddr_inj (K := k * cta) (helt _ _ he₁ hlt1) (helt _ _ he₂ hlt2) hK h
  have he : e₁ = e₂ := by
    by_contra hne'
    rcases Nat.lt_or_gt_of_ne hne' with h' | h'
    · have : (e₁ + 1) * cta ≤ e₂ * cta := Nat.mul_le_mul_right cta h'
      rw [Nat.add_mul] at this; omega
    · have : (e₂ + 1) * cta ≤ e₁ * cta := Nat.mul_le_mul_right cta h'
      rw [Nat.add_mul] at this; omega
  subst he
  exact hne (flat_lane_inj (l₁ := l₁) (l₂ := l₂) (by omega)).1

end OpLean.Compiler.IR
