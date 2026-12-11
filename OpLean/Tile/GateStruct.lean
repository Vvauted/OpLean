/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.GateComplete

/-!
# Structural certificate gates for every elaborated program (`OpLean.Tile.GateStruct`)

D4, task 1: the structural gates of `Prog.compile` hold for **every** well-typed program that fits
`gfx1100` (`Fits`), lies in the fragment `MixFrag` and elaborates, without evaluating them on the
kernel:

* `checkLayoutSafeBool` of the lowered body (register kinds and ranges, scalar register indices,
  immediates, LDS offsets, `s_load` offsets, `v_wmma` operand separation);
* `checkRealizableBool` (no scratch, LDS within 64 KiB and every static LDS offset inside the
  allocation, VGPR watermark at most 240, no AGPRs, SGPR watermark inside the RDNA3 limit,
  occupancy at least 1);
* `checkAbiValidBool` (kernel-argument layout, workgroup shape);
* `cdna3KernelEmitCheck` (vacuous: the elaborated kernels target `gfx1100`).

Method: one predicate `GOk lb s` on `GStmt` (layout-safe, VGPR watermark at most 240, no AGPR,
SGPR watermark at most 102, static LDS offsets inside `lb`), compositional over `seq` /
`forRange` / `ctaGrid`, preserved by `insertAutoSync` (which only adds wait statements,
`GOk.insertAutoSync`), proved for the lowering of every elaborated leaf (`gok_*` lemmas, symbolic
in the register / parameter / stage indices) and lifted along the elaboration (`gok_elabS`).
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.AMDGPU OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false
set_option linter.unusedSimpArgs false

/-- Per-instruction conditions of the in-flight theorems on a compiled instruction: control purity
(`instrCtrlPure`), register-frame well-formedness (`instrInflightWf` on `gfx1100`) and the `v_wmma`
operand rule (`instrOperandsOk`). -/
def pcomb (i : Cdna3Instr) : Bool := instrCtrlPure i && instrInflightWf "gfx1100" i && instrOperandsOk i

/-- Structural well-formedness of a lowered gfx1100 statement: layout-safe for `gfx1100`, VGPR
watermark inside the fixed tile-register map (`regMapVgprWatermark`), no AGPR, SGPR watermark inside
the gfx1100 SGPR file, static LDS offsets inside `lb`, per-instruction in-flight conditions. -/
def GOk (lb : Nat) (s : GStmt) : Prop :=
  checkLayoutSafeBool gfx1100 s = true ∧ s.maxVgprUsed ≤ regMapVgprWatermark ∧ s.maxAgprUsed ≤ 0 ∧
    s.maxSgprUsed ≤ gfx1100.sgprs ∧
    s.ldsStaticFit lb = true ∧ s.checkAll pcomb (fun _ => true) = true

def gWaitOnly : GStmt → Bool
  | .skip | .waitVm _ | .waitLgkm _ | .waitBoth .. | .waitVs _ => true
  | .seq a b => gWaitOnly a && gWaitOnly b
  | _ => false

theorem GOk.seq {lb : Nat} {a b : GStmt} (ha : GOk lb a) (hb : GOk lb b) : GOk lb (.seq a b) := by
  obtain ⟨a1, a2, a3, a4, a5, a6⟩ := ha
  obtain ⟨b1, b2, b3, b4, b5, b6⟩ := hb
  refine ⟨by simp [checkLayoutSafeBool, a1, b1], ?_, ?_, ?_, by simp [GStmt.ldsStaticFit, a5, b5],
    by simp [a6, b6]⟩ <;>
    simp only [GStmt.maxVgprUsed, GStmt.maxAgprUsed, GStmt.maxSgprUsed, Nat.max_le, gfx1100_sgprs] at * <;>
    omega

theorem GOk.of_waitOnly (lb : Nat) (s : GStmt) (h : gWaitOnly s = true) : GOk lb s := by
  induction s with
  | «seq» a b iha ihb =>
      simp only [gWaitOnly, Bool.and_eq_true] at h
      exact (iha h.1).seq (ihb h.2)
  | _ => simp_all [gWaitOnly, GOk, checkLayoutSafeBool, GStmt.maxVgprUsed, GStmt.maxAgprUsed,
      GStmt.maxSgprUsed, GStmt.ldsStaticFit]

theorem waitOnly_drainAllWait (sb : AbsScoreboard) : gWaitOnly (drainAllWait sb).1 = true := by
  unfold drainAllWait
  dsimp only
  split_ifs <;> simp [gWaitOnly]

theorem waitOnly_drainIfPending (r : List Nat) (sb : AbsScoreboard) :
    gWaitOnly (drainIfPending r sb).1 = true := by
  unfold drainIfPending
  split
  · exact waitOnly_drainAllWait sb
  · rfl

theorem waitOnly_minimalWaitForOp (sb : AbsScoreboard) (op : SbOp) :
    gWaitOnly (minimalWaitForOp sb op).1 = true := by
  unfold minimalWaitForOp
  dsimp only
  repeat' split
  all_goals simp [gWaitOnly]

theorem waitOnly_pingPongBackEdgeWait (a b : AbsScoreboard) : gWaitOnly (pingPongBackEdgeWait a b) = true := by
  unfold pingPongBackEdgeWait
  repeat' split
  all_goals first | rfl | simp [gWaitOnly] | exact waitOnly_drainAllWait _

theorem GOk.wrapSeq {lb : Nat} {a b : GStmt} (ha : GOk lb a) (hb : GOk lb b) :
    GOk lb (OpLean.Lang.wrapSeq a b) := by
  unfold OpLean.Lang.wrapSeq
  split
  · exact hb
  · exact ha
  · exact ha.seq hb


section Ctrl
variable {lb : Nat}

theorem GOk.iff_forRange {tag : String} {iter lim : Nat} {trp : GDimExpr} {bd : GStmt} :
    GOk lb (.forRange tag iter lim trp bd) ↔
      (2 ≤ iter ∧ iter < gfx1100.sgprs ∧ lim < gfx1100.sgprs) ∧ GOk lb bd := by
  simp only [GOk, checkLayoutSafeBool, GStmt.maxVgprUsed, GStmt.maxAgprUsed, GStmt.maxSgprUsed,
    gfx1100_sgprs, gfx1100_vgprs, gfx1100_ldsBytes, gfx1100_inlineConstMax, gfx1100_simm16Limit,
    gfx1100_smemOffsetLimit, gfx1100_globalOffsetLimit, gfx1100_dsOffsetLimit,
    GStmt.ldsStaticFit, GStmt.checkAll_forRange, Bool.true_and, Bool.and_eq_true, decide_eq_true_eq,
    Nat.max_le]
  constructor
  · rintro ⟨⟨⟨⟨a, b⟩, c⟩, d⟩, e, f, ⟨g, h, i⟩, j, k⟩; exact ⟨⟨a, b, c⟩, d, e, f, i, j, k⟩
  · rintro ⟨⟨a, b, c⟩, d, e, f, i, j, k⟩; exact ⟨⟨⟨⟨a, b⟩, c⟩, d⟩, e, f, ⟨by omega, by omega, i⟩, j, k⟩

theorem GOk.iff_ctaGrid {tag : String} {n : GDimExpr} {w : Nat} {bd : GStmt} :
    GOk lb (.ctaGrid tag n w bd) ↔ 0 < w ∧ GOk lb bd := by
  simp only [GOk, checkLayoutSafeBool, GStmt.maxVgprUsed, GStmt.maxAgprUsed, GStmt.maxSgprUsed,
    gfx1100_sgprs, gfx1100_vgprs, gfx1100_ldsBytes, gfx1100_inlineConstMax, gfx1100_simm16Limit,
    gfx1100_smemOffsetLimit, gfx1100_globalOffsetLimit, gfx1100_dsOffsetLimit,
    GStmt.ldsStaticFit, GStmt.checkAll_ctaGrid, Bool.and_eq_true, decide_eq_true_eq]
  tauto

theorem GOk.iff_call {nm : String} {bd : GStmt} : GOk lb (.call nm bd) ↔ GOk lb bd := by
  simp only [GOk, checkLayoutSafeBool, GStmt.maxVgprUsed, GStmt.maxAgprUsed, GStmt.maxSgprUsed,
    gfx1100_sgprs, gfx1100_vgprs, gfx1100_ldsBytes, gfx1100_inlineConstMax, gfx1100_simm16Limit,
    gfx1100_smemOffsetLimit, gfx1100_globalOffsetLimit, gfx1100_dsOffsetLimit,
    GStmt.ldsStaticFit, GStmt.checkAll_call]

theorem GOk.iff_ifScalar {tag : String} {c : Nat} {t e : GStmt} :
    GOk lb (.ifScalar tag c t e) ↔ c < gfx1100.sgprs ∧ GOk lb t ∧ GOk lb e := by
  simp only [GOk, checkLayoutSafeBool, GStmt.maxVgprUsed, GStmt.maxAgprUsed, GStmt.maxSgprUsed,
    gfx1100_sgprs, gfx1100_vgprs, gfx1100_ldsBytes, gfx1100_inlineConstMax, gfx1100_simm16Limit,
    gfx1100_smemOffsetLimit, gfx1100_globalOffsetLimit, gfx1100_dsOffsetLimit,
    GStmt.ldsStaticFit, GStmt.checkAll_ifScalar, Bool.and_eq_true, decide_eq_true_eq, Nat.max_le]
  constructor
  · rintro ⟨⟨⟨a, b⟩, c⟩, ⟨d1, d2⟩, ⟨e1, e2⟩, ⟨f0, f1, f2⟩, ⟨g1, g2⟩, h1, h2⟩
    exact ⟨a, ⟨b, d1, e1, f1, g1, h1⟩, c, d2, e2, f2, g2, h2⟩
  · rintro ⟨a, ⟨b, d1, e1, f1, g1, h1⟩, c, d2, e2, f2, g2, h2⟩
    exact ⟨⟨⟨a, b⟩, c⟩, ⟨d1, d2⟩, ⟨e1, e2⟩, ⟨by omega, f1, f2⟩, ⟨g1, g2⟩, h1, h2⟩

theorem GOk.iff_predSplit {tag : String} {c : Nat} {t e : GStmt} :
    GOk lb (.predSplit tag c t e) ↔ c < gfx1100.sgprs ∧ GOk lb t ∧ GOk lb e := by
  simp only [GOk, checkLayoutSafeBool, GStmt.maxVgprUsed, GStmt.maxAgprUsed, GStmt.maxSgprUsed,
    gfx1100_sgprs, gfx1100_vgprs, gfx1100_ldsBytes, gfx1100_inlineConstMax, gfx1100_simm16Limit,
    gfx1100_smemOffsetLimit, gfx1100_globalOffsetLimit, gfx1100_dsOffsetLimit,
    GStmt.ldsStaticFit, GStmt.checkAll_predSplit, Bool.and_eq_true, decide_eq_true_eq, Nat.max_le]
  constructor
  · rintro ⟨⟨⟨a, b⟩, c⟩, ⟨d1, d2⟩, ⟨e1, e2⟩, ⟨f0, f1, f2⟩, ⟨g1, g2⟩, h1, h2⟩
    exact ⟨a, ⟨b, d1, e1, f1, g1, h1⟩, c, d2, e2, f2, g2, h2⟩
  · rintro ⟨a, ⟨b, d1, e1, f1, g1, h1⟩, c, d2, e2, f2, g2, h2⟩
    exact ⟨⟨⟨a, b⟩, c⟩, ⟨d1, d2⟩, ⟨e1, e2⟩, ⟨by omega, f1, f2⟩, ⟨g1, g2⟩, h1, h2⟩

theorem GOk.iff_pingPong {tag : String} {iter lim : Nat} {ht : GDimExpr} {p p0 p1 e : GStmt} :
    GOk lb (.pingPong tag iter lim ht p p0 p1 e) ↔
      (2 ≤ iter ∧ iter < gfx1100.sgprs ∧ lim < gfx1100.sgprs) ∧ GOk lb p ∧ GOk lb p0 ∧ GOk lb p1 ∧ GOk lb e := by
  simp only [GOk, checkLayoutSafeBool, GStmt.maxVgprUsed, GStmt.maxAgprUsed, GStmt.maxSgprUsed,
    gfx1100_sgprs, gfx1100_vgprs, gfx1100_ldsBytes, gfx1100_inlineConstMax, gfx1100_simm16Limit,
    gfx1100_smemOffsetLimit, gfx1100_globalOffsetLimit, gfx1100_dsOffsetLimit,
    GStmt.ldsStaticFit, GStmt.checkAll_pingPong, Bool.true_and, Bool.and_eq_true, decide_eq_true_eq,
    Nat.max_le]
  constructor
  · intro h; obtain ⟨⟨⟨⟨⟨⟨⟨a, b⟩, c⟩, d⟩, e⟩, f⟩, g⟩, ⟨v1, v2, v3, v4⟩, ⟨w1, w2, w3, w4⟩,
      ⟨x0, x00, x1, x2, x3, x4⟩, ⟨⟨⟨y1, y2⟩, y3⟩, y4⟩, z1, z2, z3, z4⟩ := h
    exact ⟨⟨a, b, c⟩, ⟨d, v1, w1, x1, y1, z1⟩, ⟨e, v2, w2, x2, y2, z2⟩, ⟨f, v3, w3, x3, y3, z3⟩,
      ⟨g, v4, w4, x4, y4, z4⟩⟩
  · rintro ⟨⟨a, b, c⟩, ⟨d, v1, w1, x1, y1, z1⟩, ⟨e, v2, w2, x2, y2, z2⟩, ⟨f, v3, w3, x3, y3, z3⟩,
      ⟨g, v4, w4, x4, y4, z4⟩⟩
    exact ⟨⟨⟨⟨⟨⟨⟨a, b⟩, c⟩, d⟩, e⟩, f⟩, g⟩, ⟨v1, v2, v3, v4⟩, ⟨w1, w2, w3, w4⟩,
      ⟨by omega, by omega, x1, x2, x3, x4⟩, ⟨⟨⟨y1, y2⟩, y3⟩, y4⟩, z1, z2, z3, z4⟩

end Ctrl

/-- `insertAutoSync` only adds wait statements: it preserves `GOk`. -/
theorem GOk.insertAutoSyncAux {lb : Nat} (ar : String) :
    ∀ (s : GStmt) (sb : AbsScoreboard), GOk lb s → GOk lb (insertAutoSyncAux ar sb s).1 := by
  intro s
  induction s with
  | «skip» => intro sb h; exact h
  | comment => intro sb h; exact h
  | «seq» a b iha ihb =>
      intro sb h
      have h' := h
      simp only [GOk, checkLayoutSafeBool, GStmt.maxVgprUsed, GStmt.maxAgprUsed, GStmt.maxSgprUsed,
        GStmt.ldsStaticFit, GStmt.checkAll_seq, Bool.and_eq_true, Nat.max_le] at h'
      obtain ⟨⟨a1, b1⟩, ⟨a2, b2⟩, ⟨a3, b3⟩, ⟨a4, b4⟩, ⟨a5, b5⟩, a6, b6⟩ := h'
      simp only [OpLean.Lang.insertAutoSyncAux]
      exact (iha sb ⟨a1, a2, a3, a4, a5, a6⟩).wrapSeq (ihb _ ⟨b1, b2, b3, b4, b5, b6⟩)
  | ctaGrid tag n w bd ih =>
      intro sb h
      obtain ⟨hw, hb⟩ := GOk.iff_ctaGrid.1 h
      simp only [OpLean.Lang.insertAutoSyncAux]
      exact GOk.iff_ctaGrid.2 ⟨hw, ih sb hb⟩
  | «call» nm bd ih =>
      intro sb h
      simp only [OpLean.Lang.insertAutoSyncAux]
      exact GOk.iff_call.2 (ih sb (GOk.iff_call.1 h))
  | ifScalar tag c t e iht ihe =>
      intro sb h
      obtain ⟨hc, ht, he⟩ := GOk.iff_ifScalar.1 h
      simp only [OpLean.Lang.insertAutoSyncAux]
      exact (GOk.of_waitOnly lb _ (waitOnly_drainIfPending _ _)).wrapSeq
        (GOk.iff_ifScalar.2 ⟨hc, iht _ ht, ihe _ he⟩)
  | predSplit tag c t e iht ihe =>
      intro sb h
      obtain ⟨hc, ht, he⟩ := GOk.iff_predSplit.1 h
      simp only [OpLean.Lang.insertAutoSyncAux]
      exact (GOk.of_waitOnly lb _ (waitOnly_drainIfPending _ _)).wrapSeq
        (GOk.iff_predSplit.2 ⟨hc, iht _ ht, ihe _ he⟩)
  | forRange tag iter lim trp bd ih =>
      intro sb h
      obtain ⟨hc, hb⟩ := GOk.iff_forRange.1 h
      simp only [OpLean.Lang.insertAutoSyncAux]
      exact (GOk.of_waitOnly lb _ (waitOnly_drainAllWait _)).wrapSeq
        (GOk.iff_forRange.2 ⟨hc, (ih _ hb).wrapSeq (GOk.of_waitOnly lb _ (waitOnly_drainAllWait _))⟩)
  | pingPong tag iter lim ht p p0 p1 e ihp ih0 ih1 ihe =>
      intro sb h
      obtain ⟨hc, hp, h0, h1, he⟩ := GOk.iff_pingPong.1 h
      simp only [OpLean.Lang.insertAutoSyncAux]
      exact GOk.iff_pingPong.2 ⟨hc, (ihp _ hp).wrapSeq (GOk.of_waitOnly lb _ (waitOnly_drainIfPending _ _)),
        (ih0 _ h0).wrapSeq (GOk.of_waitOnly lb _ (waitOnly_drainIfPending _ _)),
        (ih1 _ h1).wrapSeq (GOk.of_waitOnly lb _ (waitOnly_pingPongBackEdgeWait _ _)), ihe _ he⟩
  | _ =>
      intro sb h
      simp only [OpLean.Lang.insertAutoSyncAux]
      split
      · exact (GOk.of_waitOnly lb _ (waitOnly_minimalWaitForOp _ _)).wrapSeq h
      · exact h

theorem GOk.insertAutoSync {lb : Nat} (ar : String) (s : GStmt) (h : GOk lb s) :
    GOk lb (insertAutoSync ar s) := by
  unfold OpLean.Lang.insertAutoSync
  exact (GOk.insertAutoSyncAux ar s emptyAbs h).wrapSeq (GOk.of_waitOnly lb _ (waitOnly_drainAllWait _))

/-! ## Leaf lowerings -/

theorem log2_le_of_lt_pow {k n : Nat} (h : k < 2 ^ (n + 1)) : Nat.log2 k ≤ n := by
  rcases Nat.eq_zero_or_pos k with h0 | h0
  · subst h0; simp
  · have := (Nat.log2_lt (by omega)).2 h; omega

theorem log2_le_64 {k : Nat} (h : k ≤ 64) : Nat.log2 k ≤ 6 := log2_le_of_lt_pow (by omega)

/-- Closing tactic for the lowering of one leaf. -/
macro "gok_close" : tactic => `(tactic| (
  (try dsimp only [GRegSpan.v, GRegSpan.s, gReg, zReg, TileReg.vec, TileReg.acc,
    physPtrSaddr, physLoopIterSgpr, physLoopLimSgpr, physContractAcc] at *);
  (try simp only [gfx1100_sgprs, gfx1100_vgprs, gfx1100_ldsBytes] at *);
  simp [GOk, checkLayoutSafeBool, GStmt.maxVgprUsed, GStmt.maxAgprUsed, GStmt.maxSgprUsed,
    GStmt.ldsStaticFit, allValidValuSrcsBool, isValidValuSrcBool, isVgprSrcBool, GRegSpan.maxVgprEnd,
    GRegSpan.maxAgprEnd, GRegSpan.maxSgprEnd, GValuSrc.maxVgprEnd, GValuSrc.maxAgprEnd,
    GValuSrc.maxSgprEnd, GStmt.maxList, valuSrcSgprCount, GWidth.dwords, GWidth.bytes,
    decide_eq_true_eq, Nat.max_le, GRegSpan.wmmaRegsOk, GRegSpan.disjointB, cdna3LdsBytesMax,
    GStmt.checkAll, compileAtomicInstr?, pcomb, instrCtrlPure, instrInflightWf, instrOperandsOk,
    GRegSpan.sbWf, GRegSpan.vecWf, valuArity] <;>
  (repeat' apply And.intro) <;> first | omega | exact decide_eq_true (by omega)))

theorem gok_skip (lb : Nat) : GOk lb .skip := by
  simp [GOk, checkLayoutSafeBool, GStmt.maxVgprUsed, GStmt.maxAgprUsed, GStmt.maxSgprUsed,
    GStmt.ldsStaticFit]

theorem gok_barrier (lb : Nat) : GOk lb .barrier := by
  simp [GOk, checkLayoutSafeBool, GStmt.maxVgprUsed, GStmt.maxAgprUsed, GStmt.maxSgprUsed,
    GStmt.ldsStaticFit]

theorem gok_zeroSpan (lb : Nat) : ∀ (n base : Nat), base + n ≤ regMapVgprWatermark → GOk lb (emitZeroVgprSpan base n)
  | 0, _, _ => by simp only [emitZeroVgprSpan]; exact gok_skip lb
  | 1, base, h => by simp only [emitZeroVgprSpan]; gok_close
  | n + 2, base, h => by
      simp only [emitZeroVgprSpan]
      exact GOk.seq (by gok_close) (gok_zeroSpan lb (n + 1) (base + 1) (by omega))

theorem gok_storeElems (lb accBase sAddr sStride els txn : Nat) (he : 0 < els) (ht : 0 < txn) (hs : sAddr % 2 = 0)
    (hs1 : sAddr + 1 < gfx1100.sgprs) (hst : sStride < gfx1100.sgprs) :
    ∀ (n i : Nat), accBase + i + n ≤ regMapVgprWatermark → GOk lb (emitStoreMatrixElemsAux accBase sAddr sStride els txn i n)
  | 0, _, _ => by simp only [emitStoreMatrixElemsAux]; exact gok_skip lb
  | 1, i, h => by simp only [emitStoreMatrixElemsAux]; gok_close
  | n + 2, i, h => by
      simp only [emitStoreMatrixElemsAux]
      exact GOk.seq (by gok_close) (GOk.seq (by gok_close)
        (gok_storeElems lb accBase sAddr sStride els txn he ht hs hs1 hst (n + 1) (i + 1) (by omega)))

/-- Source operands of an elaborated elementwise map: a register (VGPR span below the watermark) or
a `u32` parameter. -/
def SrcFine (lim : Nat) : HTileSrc → Prop
  | .reg t => (physTileReg "gfx1100" t).base + lim ≤ regMapVgprWatermark
  | .u32Param _ => True
  | .negInf => False

theorem SrcFine.mono {lim lim' : Nat} {s : HTileSrc} (h : SrcFine lim s) (hl : lim' ≤ lim) :
    SrcFine lim' s := by
  cases s <;> simp_all [SrcFine]; omega

theorem gok_mapElemAux (lb fl : Nat) (op : HMapOp) (s0 s1 : HTileSrc) (dstBase : Nat)
    (hop : op = .mov ∨ op = .exp ∨ ((op = .fadd ∨ op = .fmul ∨ op = .fmax) ∧ ∃ t, s1 = .reg t)) :
    ∀ (n ele : Nat), dstBase + ele + n ≤ regMapVgprWatermark → SrcFine (ele + n) s0 → SrcFine (ele + n) s1 →
      GOk lb (emitTileMapElemAux "gfx1100" dstBase op s0 s1 fl ele n)
  | 0, _, _, _, _ => by simp only [emitTileMapElemAux]; exact gok_skip lb
  | n + 1, ele, h, h0, h1 => by
      simp only [emitTileMapElemAux]
      refine GOk.seq ?_ (gok_mapElemAux lb fl op s0 s1 dstBase hop n (ele + 1) (by omega)
        (h0.mono (by omega)) (h1.mono (by omega)))
      rcases hop with rfl | rfl | ⟨hb, t, rfl⟩
      · cases s0 <;> simp only [SrcFine] at h0 <;> simp only [lowerTileSrc, lowerMapOp] <;> gok_close
      · cases s0 <;> simp only [SrcFine] at h0 <;> simp only [lowerTileSrc, lowerMapOp] <;> gok_close
      · simp only [SrcFine] at h1
        rcases hb with rfl | rfl | rfl <;>
          cases s0 <;> simp only [SrcFine] at h0 <;> simp only [lowerTileSrc, lowerMapOp] <;> gok_close

/-! ### Address computations -/

theorem gok_smemWrite (lb NW s o m : Nat) (hNW : 2 ≤ NW) :
    GOk lb (emitMatrixSmemWriteAddrSpec (smSpec NW s o m) .b128) := by
  have h1 : ¬ NW ≤ 1 := by omega
  simp only [emitMatrixSmemWriteAddrSpec, smSpec, h1, ite_false, SmemTileSpec.rowFragShift,
    SmemTileSpec.rowFrags, SmemTileSpec.rowBytes, SmemTileSpec.rowByteShift, GWidth.byteShift]
  gok_close

theorem gok_fragAddr (lb NW s o m fi : Nat) (sel : SmemWaveSel) (hfi : fi ≤ 64)
    (hsel : match sel with
      | .single => True
      | .waveRow cs st bi => cs ≤ 64 ∧ st ≤ 64 ∧ bi ≤ 64
      | .waveCol cm st bi => cm ≤ 64 ∧ st ≤ 64 ∧ bi ≤ 64) :
    GOk lb (emitMatrixSmemFragAddrSpec (smSpec NW s o m) .b128 fi sel) := by
  cases sel with
  | single =>
      simp only [emitMatrixSmemFragAddrSpec, smSpec, SmemTileSpec.rowFrags, SmemTileSpec.rowBytes,
        SmemTileSpec.rowByteShift, GWidth.byteShift]
      split_ifs <;> gok_close
  | waveRow cs st bi =>
      obtain ⟨h1, h2, h3⟩ := hsel
      simp only [emitMatrixSmemFragAddrSpec, smSpec, SmemTileSpec.rowFrags, SmemTileSpec.rowBytes,
        SmemTileSpec.rowByteShift, GWidth.byteShift]
      split_ifs <;> gok_close
  | waveCol cm st bi =>
      obtain ⟨h1, h2, h3⟩ := hsel
      simp only [emitMatrixSmemFragAddrSpec, smSpec, SmemTileSpec.rowFrags, SmemTileSpec.rowBytes,
        SmemTileSpec.rowByteShift, GWidth.byteShift]
      split_ifs <;> gok_close

theorem gok_ldsRead (lb base ofs NW s o m : Nat) (hb : base + 4 ≤ regMapVgprWatermark) (ho : ofs + 16 ≤ lb)
    (hlb : lb ≤ gfx1100.ldsBytes) (h4 : ofs % 4 = 0) :
    GOk lb (.ldsRead (GRegSpan.v base 4) 4 ofs .b128 (smSpec NW s o m).swizzle
      (smSpec NW s o m).bankReplays) := by
  simp only [smSpec, SmemTileSpec.bankReplays]
  gok_close

theorem gok_loadFromSmemFrags (lb dstBase ofs NW s o m : Nat) (sel : SmemWaveSel)
    (hsel : match sel with
      | .single => True
      | .waveRow cs st bi => cs ≤ 64 ∧ st ≤ 64 ∧ bi ≤ 64
      | .waveCol cm st bi => cm ≤ 64 ∧ st ≤ 64 ∧ bi ≤ 64)
    (ho : ofs + 16 ≤ lb) (hlb : lb ≤ gfx1100.ldsBytes) (h4 : ofs % 4 = 0) :
    ∀ (n i : Nat), i + n ≤ 64 → dstBase + 4 * (i + n) ≤ regMapVgprWatermark →
      GOk lb (emitLoadFromSmemFrags dstBase ofs .b128 (smSpec NW s o m) sel i n)
  | 0, _, _, _ => by simp only [emitLoadFromSmemFrags]; exact gok_skip lb
  | 1, i, hi, h => by
      simp only [emitLoadFromSmemFrags, GWidth.dwords]
      exact (gok_fragAddr lb NW s o m i sel (by omega) hsel).seq
        (gok_ldsRead lb _ ofs NW s o m (by rw [Nat.mul_comm]; omega) ho hlb h4)
  | n + 2, i, hi, h => by
      simp only [emitLoadFromSmemFrags, GWidth.dwords]
      exact ((gok_fragAddr lb NW s o m i sel (by omega) hsel).seq
        (gok_ldsRead lb _ ofs NW s o m (by rw [Nat.mul_comm]; omega) ho hlb h4)).seq
        (gok_loadFromSmemFrags lb dstBase ofs NW s o m sel hsel ho hlb h4 (n + 1) (i + 1) (by omega)
          (by omega))

theorem gok_matStoreAddr (lb NW j : Nat) (g : AccGeo) (sr sc : Nat) (hNW : 2 ≤ NW) (hN16 : NW ≤ 16)
    (hsr : sr ≤ 64) (hsc : sc ≤ 64) (hwc : g.wc ≤ 64) (hra : g.ra ≤ 64) (hcb : g.cb ≤ 64) :
    GOk lb (emitMatrixStoreAddrSpec (layC NW g sr sc) j) := by
  have h1 : ¬ NW ≤ 1 := by omega
  have hl : Nat.log2 NW ≤ 4 := log2_le_of_lt_pow (by omega)
  have hl1 := log2_le_64 hwc
  have hl2 := log2_le_64 hra
  have hl3 := log2_le_64 hcb
  by_cases h0 : sr = 0 <;> by_cases h0' : sc = 0 <;>
  simp only [emitMatrixStoreAddrSpec, layC, h1, ite_false, MatrixTileSpec.rowShift,
    MatrixTileSpec.colShift, MatrixTileSpec.elemByteShift, MatrixTileSpec.fragStrideShift, beq_iff_eq,
    h0, h0', ite_true] <;> gok_close

theorem gok_matTileAddr (lb NW j it k bias : Nat) (byY : Bool) (hNW : 2 ≤ NW) (hN16 : NW ≤ 16)
    (hit : it < regMapLoopSlots) :
    GOk lb (emitMatrixTileAddrSpec (layAB NW) j it k bias byY) := by
  have hl : Nat.log2 NW ≤ 4 := log2_le_of_lt_pow (by omega)
  have h1 : ¬ NW ≤ 1 := by omega
  simp only [emitMatrixTileAddrSpec, layAB, h1, ite_false, emitScalarMulConst, emitConst32,
    MatrixTileSpec.rowShift, MatrixTileSpec.colShift, MatrixTileSpec.elemByteShift,
    MatrixTileSpec.chunkShift, MatrixTileSpec.chunksPerRow, MatrixTileSpec.chunkByteShift,
    MatrixTileSpec.chunkElems]
  split_ifs <;> (try simp only [Bool.and_eq_true, decide_eq_true_eq] at *) <;> gok_close

theorem gok_loopInit (lb iS lS : Nat) (nm : String) (us : List String) (h1 : 2 ≤ iS) (h2 : iS < gfx1100.sgprs)
    (h3 : 2 ≤ lS) (h4 : lS < gfx1100.sgprs) : GOk lb (emitLoopInit iS lS (.param nm) us) := by
  simp only [emitLoopInit]
  split <;> gok_close

/-! ### Lowering of the elaborated leaves (`gfx1100`, no address hoisting) -/

section Leaves

variable (lb cta : Nat) (ts : List TensorLayout) (us : List String) (sm : List SmemTileSpec)
  (li : List (Nat × Nat))

theorem gok_l_tileZero_acc (id : Nat) :
    GOk lb (lowerHStmtRawAux "gfx1100" cta ts us sm li (.tileZero (TileReg.acc id 8)) none) := by
  simp only [lowerHStmtRawAux, physTileReg, TileReg.acc, GRegSpan.v]
  exact gok_zeroSpan lb 8 _ (by simp; omega)

theorem gok_l_tileZero_z :
    GOk lb (lowerHStmtRawAux "gfx1100" cta ts us sm li (.tileZero zReg) none) := by
  simp only [lowerHStmtRawAux, physTileReg, zReg, TileReg.vec, GRegSpan.v]
  exact gok_zeroSpan lb 8 _ (by simp)

theorem gok_l_mapElem (dst : TileReg) (op : HMapOp) (s0 s1 : HTileSrc) (fl : Nat)
    (hop : op = .mov ∨ op = .exp ∨ ((op = .fadd ∨ op = .fmul ∨ op = .fmax) ∧ ∃ t, s1 = .reg t))
    (hd : (physTileReg "gfx1100" dst).base + dst.dwords ≤ regMapVgprWatermark) (h0 : SrcFine dst.dwords s0)
    (h1 : SrcFine dst.dwords s1) :
    GOk lb (lowerHStmtRawAux "gfx1100" cta ts us sm li (.tileMapElem dst op s0 s1 fl) none) := by
  have hn0 : (s0 == .negInf) = false := by cases s0 <;> simp_all [SrcFine]
  have hn1 : (s1 == .negInf) = false := by cases s1 <;> simp_all [SrcFine]
  simp only [lowerHStmtRawAux, emitTileMapElem, hn0, hn1, Bool.or_false, Bool.false_eq_true,
    ite_false]
  exact (gok_skip lb).seq (gok_mapElemAux lb fl op s0 s1 _ hop dst.dwords 0 (by omega)
    (by simpa using h0) (by simpa using h1))

theorem srcFine_acc (id : Nat) : SrcFine 8 (.reg (TileReg.acc id 8)) := by
  simp only [SrcFine, physTileReg, TileReg.acc, GRegSpan.v]; simp; omega

theorem srcFine_z : SrcFine 8 (.reg zReg) := by
  simp [SrcFine, physTileReg, zReg, TileReg.vec, GRegSpan.v]

theorem gok_l_epi (id nL : Nat) :
    ∀ e : EpilogueAst, GOk lb (lowerHStmtRawAux "gfx1100" cta ts us sm li (epiStmt (TileReg.acc id 8) nL e) none)
  | .id => by simp only [epiStmt, lowerHStmtRawAux]; exact gok_skip lb
  | .relu => by
      simp only [epiStmt, lowerHStmtRawAux]
      exact (gok_l_tileZero_z lb cta ts us sm li).seq
        (gok_l_mapElem lb cta ts us sm li _ _ _ _ _ (Or.inr (Or.inr ⟨Or.inr (Or.inr rfl), _, rfl⟩))
          (by simp only [physTileReg, TileReg.acc, GRegSpan.v]; simp; omega) (srcFine_acc id) srcFine_z)
  | .exp2 => gok_l_mapElem lb cta ts us sm li _ _ _ _ _ (Or.inr (Or.inl rfl))
      (by simp only [physTileReg, TileReg.acc, GRegSpan.v]; simp; omega) (srcFine_acc id) (srcFine_acc id)
  | .square => gok_l_mapElem lb cta ts us sm li _ _ _ _ _ (Or.inr (Or.inr ⟨Or.inr (Or.inl rfl), _, rfl⟩))
      (by simp only [physTileReg, TileReg.acc, GRegSpan.v]; simp; omega) (srcFine_acc id) (srcFine_acc id)
  | .scale q => by
      simp only [epiStmt, lowerHStmtRawAux]
      exact (gok_l_mapElem lb cta ts us sm li _ _ _ _ _ (Or.inl rfl)
          (by simp [physTileReg, zReg, TileReg.vec, GRegSpan.v]) (by simp [SrcFine]) (by simp [SrcFine])).seq
        (gok_l_mapElem lb cta ts us sm li _ _ _ _ _ (Or.inr (Or.inr ⟨Or.inr (Or.inl rfl), _, rfl⟩))
          (by simp only [physTileReg, TileReg.acc, GRegSpan.v]; simp; omega) (srcFine_acc id) srcFine_z)
  | .bias q => by
      simp only [epiStmt, lowerHStmtRawAux]
      exact (gok_l_mapElem lb cta ts us sm li _ _ _ _ _ (Or.inl rfl)
          (by simp [physTileReg, zReg, TileReg.vec, GRegSpan.v]) (by simp [SrcFine]) (by simp [SrcFine])).seq
        (gok_l_mapElem lb cta ts us sm li _ _ _ _ _ (Or.inr (Or.inr ⟨Or.inl rfl, _, rfl⟩))
          (by simp only [physTileReg, TileReg.acc, GRegSpan.v]; simp; omega) (srcFine_acc id) srcFine_z)
  | .clampLo q => by
      simp only [epiStmt, lowerHStmtRawAux]
      exact (gok_l_mapElem lb cta ts us sm li _ _ _ _ _ (Or.inl rfl)
          (by simp [physTileReg, zReg, TileReg.vec, GRegSpan.v]) (by simp [SrcFine]) (by simp [SrcFine])).seq
        (gok_l_mapElem lb cta ts us sm li _ _ _ _ _ (Or.inr (Or.inr ⟨Or.inr (Or.inr rfl), _, rfl⟩))
          (by simp only [physTileReg, TileReg.acc, GRegSpan.v]; simp; omega) (srcFine_acc id) srcFine_z)
  | .seq a b => by
      simp only [epiStmt, lowerHStmtRawAux]
      exact (gok_l_epi id nL a).seq (gok_l_epi id nL b)

theorem gok_l_load (NW b j it k bias : Nat) (byY : Bool) (hNW : 2 ≤ NW) (hN16 : NW ≤ 16)
    (hit : it < regMapLoopSlots) :
    GOk lb (lowerHStmtRawAux "gfx1100" cta ts us sm li
      (.loadMatrixTile gReg b j it k bias byY 256 16 .b128 (layAB NW)) none) := by
  simp only [lowerHStmtRawAux, Bool.false_eq_true, ite_false]
  exact (gok_matTileAddr lb NW j it k bias byY hNW hN16 hit).seq (by
    simp only [gReg, physTileReg, TileReg.vec]; gok_close)

theorem gok_l_stage (NW s o m t : Nat) (hs : lookupSmemTile sm s = smSpec NW s o m) (hNW : 2 ≤ NW)
    (ho : o + 512 * NW * t + 16 ≤ lb) (hlb : lb ≤ gfx1100.ldsBytes) (h4 : o % 4 = 0) :
    GOk lb (lowerHStmtRawAux "gfx1100" cta ts us sm li (.stageToSmem s gReg t .b128) none) := by
  have hu := (smSpec_wf NW s o m).2.2.2.2
  simp only [lowerHStmtRawAux, hs, Bool.false_eq_true, ite_false, hu, ite_true,
    smSpec_stageOffset _ _ _ _ _ hNW]
  refine (gok_smemWrite lb NW s o m hNW).seq ?_
  have h4' : (o + 512 * NW * t) % 4 = 0 := by
    rw [show 512 * NW * t = 4 * (128 * NW * t) by ring]; omega
  simp only [smSpec, SmemTileSpec.bankReplays, gReg, physTileReg, TileReg.vec]
  gok_close

theorem gok_l_loadFromSmem (NW s o m t x : Nat) (sel : SmemWaveSel)
    (hs : lookupSmemTile sm s = smSpec NW s o m) (hNW : 2 ≤ NW) (hx : x < regMapVecSlots)
    (hsel : match sel with
      | .single => True
      | .waveRow cs st bi => cs ≤ 64 ∧ st ≤ 64 ∧ bi ≤ 64
      | .waveCol cm st bi => cm ≤ 64 ∧ st ≤ 64 ∧ bi ≤ 64)
    (ho : o + 512 * NW * t + 16 ≤ lb) (hlb : lb ≤ gfx1100.ldsBytes) (h4 : o % 4 = 0) :
    GOk lb (lowerHStmtRawAux "gfx1100" cta ts us sm li (.loadFromSmem (TileReg.vec x 8) s t .b128 sel)
      none) := by
  have hu := (smSpec_wf NW s o m).2.2.2.2
  have hfc : (smSpec NW s o m).loadFragCount .b128 = 2 := by
    rw [SmemTileSpec.loadFragCount, if_pos hu]
    simp [smSpec, SmemTileSpec.rowFrags, SmemTileSpec.rowBytes, GWidth.dwords]
  have h4' : (o + 512 * NW * t) % 4 = 0 := by
    rw [show 512 * NW * t = 4 * (128 * NW * t) by ring]; omega
  have hb : (physTileReg "gfx1100" (TileReg.vec x 8)).base = 8 + 4 * x := by
    simp [physTileReg, TileReg.vec, GRegSpan.v, Nat.mod_eq_of_lt hx]
  cases sel <;>
  · simp only [lowerHStmtRawAux, hs, hu, ite_true, hfc, smSpec_stageOffset _ _ _ _ _ hNW, hb]
    exact gok_loadFromSmemFrags lb _ _ NW s o m _ hsel ho hlb h4' 2 0 (by omega) (by omega)

theorem gok_l_contract (a x y : Nat) (mn : String) (ha : a < regMapAccSlots) (hx : x < regMapVecSlots) (hy : y < regMapVecSlots)
    (hxa : 8 + 4 * x + 8 ≤ 16 + 8 * a) (hya : 8 + 4 * y + 8 ≤ 16 + 8 * a) :
    GOk lb (lowerHStmtRawAux "gfx1100" cta ts us sm li (.tileContract (TileReg.acc a 8)
      (TileReg.vec x 8) (TileReg.vec y 8) (TileReg.acc a 8) (.wmmaBf16 16 16 16 mn)) none) := by
  simp only [lowerHStmtRawAux, physContractAcc, TileReg.acc, TileReg.vec, beq_self_eq_true, ite_true,
    Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]
  gok_close

theorem gok_l_store (NW id b j : Nat) (g : AccGeo) (sr sc : Nat) (hNW : 2 ≤ NW) (hN16 : NW ≤ 16)
    (hsr : sr ≤ 64) (hsc : sc ≤ 64) (hwc : g.wc ≤ 64) (hra : g.ra ≤ 64) (hcb : g.cb ≤ 64) :
    GOk lb (lowerHStmtRawAux "gfx1100" cta ts us sm li
      (.storeMatrixTile (TileReg.acc id 8) b j 32 32 .b32 (layC NW g sr sc)) none) := by
  simp only [lowerHStmtRawAux]
  refine (gok_matStoreAddr lb NW j g sr sc hNW hN16 hsr hsc hwc hra hcb).seq ?_
  have hid : id % 28 < 28 := Nat.mod_lt _ (by omega)
  have hb8 : b % 8 < 8 := Nat.mod_lt _ (by omega)
  simp only [physTileReg, TileReg.acc, beq_self_eq_true, ite_true, GRegSpan.v, layC, physPtrSaddr]
  exact gok_storeElems lb _ _ 37 32 32 (by omega) (by omega) (by omega) (by simp only [gfx1100_sgprs]; omega)
    (by simp only [gfx1100_sgprs]; omega) 8 0 (by omega)

theorem gok_l_sync : GOk lb (lowerHStmtRawAux "gfx1100" cta ts us sm li .syncThreads none) := by
  simp only [lowerHStmtRawAux]; exact gok_barrier lb

theorem gok_l_forLoop (tag : String) (it : Nat) (nm : String) (bd : HStmt)
    (hb : ∀ li', GOk lb (lowerHStmtRawAux "gfx1100" cta ts us sm li' bd none)) :
    GOk lb (lowerHStmtRawAux "gfx1100" cta ts us sm li (.forLoop tag it (.param nm) bd) none) := by
  have h18 : it % 18 < 18 := Nat.mod_lt _ (by omega)
  simp only [lowerHStmtRawAux]
  exact (gok_loopInit lb _ _ nm us (by simp only [physLoopIterSgpr]; omega)
      (by simp only [physLoopIterSgpr, gfx1100_sgprs]; omega)
      (by simp only [physLoopLimSgpr]; omega) (by simp only [physLoopLimSgpr, gfx1100_sgprs]; omega)).seq
    (GOk.iff_forRange.2 ⟨⟨by simp only [physLoopIterSgpr]; omega,
      by simp only [physLoopIterSgpr, gfx1100_sgprs]; omega,
      by simp only [physLoopLimSgpr, gfx1100_sgprs]; omega⟩, hb _⟩)

theorem gok_l_seqN (f : Nat → HStmt) :
    ∀ n, (∀ k, k < n → ∀ li', GOk lb (lowerHStmtRawAux "gfx1100" cta ts us sm li' (f k) none)) →
      GOk lb (lowerHStmtRawAux "gfx1100" cta ts us sm li (seqN f n) none)
  | 0, _ => by simp only [seqN, lowerHStmtRawAux]; exact gok_skip lb
  | n + 1, h => by
      simp only [seqN, lowerHStmtRawAux]
      exact (gok_l_seqN f n fun k hk => h k (by omega)).seq (h n (by omega) li)

end Leaves

/-! ## Lowering of elaborated statements -/

theorem smOff_mod4 (c : ECtx) (NW s : Nat) : c.smOff NW s % 4 = 0 := by
  rw [ECtx.smOff_eq]
  apply Nat.mod_eq_zero_of_dvd
  apply List.dvd_sum
  intro x hx
  obtain ⟨y, -, rfl⟩ := List.mem_map.1 (List.mem_of_mem_take hx)
  exact ⟨128 * NW * y, by ring⟩

section Elab

variable {c : ECtx} {p : Prog} (hc : CtxOk c p) (lb cta : Nat) (ts : List TensorLayout)
  (us : List String) (hNW : p.waves = 2 ∨ p.waves = 4 ∨ p.waves = 8 ∨ p.waves = 16)
  (hlds : ∀ s m, c.stg[s]? = some m → c.smOff p.waves s + 512 * p.waves * m ≤ lb)
  (hlb : lb ≤ gfx1100.ldsBytes)

include hc hNW hlds hlb in
/-- **Structural well-formedness of the lowering of every elaborated statement.** -/
theorem gok_elabS (nS : Nat) : ∀ (s : Stmt) (sc : List Nat) (h : HStmt), c.elabS p nS sc s = some h →
    s.loadsOk p = true →
      ∀ li, GOk lb (lowerHStmtRawAux "gfx1100" cta ts us (smSpecs p.waves 0 0 c.stg) li h none) := by
  have hW2 : 2 ≤ p.waves := by omega
  have hW16 : p.waves ≤ 16 := by omega
  have hacc : ∀ f g k, c.geos[f]? = some g → k < g.n → c.a0 ≤ c.accBase f + k ∧ c.accBase f + k < 28 := by
    intro f g k hg hk
    have h1 := c.acc_le hg
    have h2 := hc.regs
    have h3 : c.a0 ≤ c.accBase f := by rw [c.accBase_eq]; omega
    omega
  have hstage : ∀ s m t, c.stg[s]? = some m → t < m →
      c.smOff p.waves s + 512 * p.waves * t + 16 ≤ lb := by
    intro s m t hm ht
    have := hlds s m hm
    have : 512 * p.waves * t + 512 * p.waves ≤ 512 * p.waves * m := by
      rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left _ ht
    have : 16 ≤ 512 * p.waves := by omega
    omega
  have hgeo : ∀ (f : Nat) (g : AccGeo), c.geos[f]? = some g → g.wc ≤ 16 ∧ g.ra ≤ 18 ∧ g.cb ≤ 18 ∧ 0 < g.cb := by
    intro f g hg
    obtain ⟨F, -, hgo⟩ := hc.geo hg
    have := (grid_pow2 hgo.grid hNW hgo.pow2).2.2.2.2.1
    have := hc.raLe f g hg
    have := hc.cbLe f g hg
    have := hc.ops
    exact ⟨by omega, by omega, by omega, hgo.cbPos⟩
  intro s
  induction s with
  | «skip» =>
      intro sc h he _ li; simp [ECtx.elabS] at he; subst he
      simp only [lowerHStmtRawAux]; exact gok_skip lb
  | «barrier» =>
      intro sc h he _ li; simp [ECtx.elabS] at he; subst he
      exact gok_l_sync lb cta ts us (smSpecs p.waves 0 0 c.stg) li
  | «seq» a b iha ihb =>
      intro sc h he hl li
      obtain ⟨y, z, hy, hz, rfl⟩ := elabS_seq_inv he
      simp only [Stmt.loadsOk, Bool.and_eq_true] at hl
      simp only [lowerHStmtRawAux]
      exact (iha sc y hy hl.1 li).seq (ihb sc z hz hl.2 li)
  | «loop» it tr stg bdy ih =>
      intro sc h he hl li
      obtain ⟨-, -, j, hb, -, hb1, -, -, rfl⟩ := elabS_loop_inv he
      simp only [Stmt.loadsOk] at hl
      exact gok_l_forLoop lb cta ts us (smSpecs p.waves 0 0 c.stg) li _ _ _ _ fun li' => by
        simp only [lowerHStmtRawAux]
        exact (ih _ hb hb1 hl li').seq (gok_l_sync lb cta ts us (smSpecs p.waves 0 0 c.stg) li')
  | «ite» cnd a b iha ihb => intro sc h he; simp [ECtx.elabS] at he
  | «copy» src dst mask =>
      intro sc h he hl li
      cases src <;> cases dst <;> cases mask <;> simp only [ECtx.elabS] at he <;> try cases he
      · rename_i v r col s
        obtain ⟨V, B, S, km, j, it, k16, byY, hv, hS', hkm, hj, hit, -, hcond, rfl⟩ := elabLoad_inv he
        simp only [Stmt.loadsOk, hit, decide_eq_true_eq] at hl
        obtain ⟨hit18, -, -⟩ := hl
        have hsp := c.lookup_spec p.waves s km hkm
        refine gok_l_seqN lb cta ts us (smSpecs p.waves 0 0 c.stg) li _ km fun t ht li' => ?_
        simp only [lowerHStmtRawAux]
        exact (gok_l_load lb cta ts us (smSpecs p.waves 0 0 c.stg) li' _ _ _ _ _ _ _ hW2 hW16 hit18).seq
          (gok_l_stage lb cta ts us (smSpecs p.waves 0 0 c.stg) li' _ _ _ _ _ hsp hW2 (hstage s km t hkm ht) hlb (smOff_mod4 c _ _))
      · rename_i f v r col
        obtain ⟨V, B, g, j, hv, hg, hj, hcond, rfl⟩ := elabStore_inv he
        obtain ⟨hwc, hra, hcb, hcb0⟩ := hgeo f g hg
        refine gok_l_seqN lb cta ts us (smSpecs p.waves 0 0 c.stg) li _ _ fun k hk li' => ?_
        obtain ⟨hsr, hsc⟩ := div_mod_lt (show k < g.ra * g.cb from hk)
        exact gok_l_store lb cta ts us (smSpecs p.waves 0 0 c.stg) li' _ _ _ _ _ _ _ hW2 hW16 (by omega) (by omega) (by omega)
          (by omega) (by omega)
  | «fill» dst w =>
      intro sc h he hl li
      cases dst <;> simp only [ECtx.elabS] at he <;> try cases he
      simp only [Option.bind_eq_some_iff] at he
      obtain ⟨g, hg, hg'⟩ := he
      split at hg'
      · cases hg'
        exact gok_l_seqN lb cta ts us (smSpecs p.waves 0 0 c.stg) li _ _ fun k _ li' => by
          simp only [ECtx.accReg]; exact gok_l_tileZero_acc lb cta ts us (smSpecs p.waves 0 0 c.stg) li' _
      · cases hg'
  | «gemm» a b cc =>
      intro sc h he hl li
      cases a <;> cases b <;> simp only [ECtx.elabS] at he <;> try cases he
      rename_i a b
      obtain ⟨ma, mb, g, hma, hmb, hg, ⟨rfl, -, -⟩, rfl⟩ := elabGemm_inv he
      have hspa := c.lookup_spec p.waves a ma hma
      have hspb := c.lookup_spec p.waves b ma hmb
      obtain ⟨hwc, hra, hcb, hcb0⟩ := hgeo cc g hg
      have hraLe := hc.raLe cc g hg
      have hcbLe := hc.cbLe cc g hg
      have hops := hc.ops
      have hl2 : Nat.log2 g.wc ≤ 64 := by have := Nat.log2_le_self g.wc; omega
      refine gok_l_seqN lb cta ts us (smSpecs p.waves 0 0 c.stg) li _ _ fun t ht li' => ?_
      simp only [ECtx.gemmStep, lowerHStmtRawAux]
      refine (gok_l_seqN lb cta ts us (smSpecs p.waves 0 0 c.stg) li' _ _ fun sr hsr li'' => ?_).seq
        ((gok_l_seqN lb cta ts us (smSpecs p.waves 0 0 c.stg) li' _ _ fun s hs li'' => ?_).seq
          (gok_l_seqN lb cta ts us (smSpecs p.waves 0 0 c.stg) li' _ _ fun k hk li'' => ?_))
      · exact gok_l_loadFromSmem lb cta ts us (smSpecs p.waves 0 0 c.stg) li'' _ _ _ _ _ _ _ hspa hW2 (by omega)
          ⟨hl2, by omega, by omega⟩ (hstage a ma t hma ht) hlb (smOff_mod4 c _ _)
      · exact gok_l_loadFromSmem lb cta ts us (smSpecs p.waves 0 0 c.stg) li'' _ _ _ _ _ _ _ hspb hW2 (by omega)
          ⟨by omega, by omega, by omega⟩ (hstage b ma t hmb ht) hlb (smOff_mod4 c _ _)
      · obtain ⟨hsr, hsc⟩ := div_mod_lt (show k < g.ra * g.cb from hk)
        obtain ⟨h1, h2⟩ := hacc cc g k hg hk
        simp only [ECtx.a0] at h1
        exact gok_l_contract lb cta ts us (smSpecs p.waves 0 0 c.stg) li'' _ _ _ _ h2 (by omega) (by omega) (by omega) (by omega)
  | «map» => intro sc h he; simp [ECtx.elabS] at he
  | «epi» f e =>
      intro sc h he hl li
      simp only [ECtx.elabS, Option.map_eq_some_iff] at he
      obtain ⟨g, hg, rfl⟩ := he
      exact gok_l_seqN lb cta ts us (smSpecs p.waves 0 0 c.stg) li _ _ fun k _ li' => by
        simp only [ECtx.accReg]; exact gok_l_epi lb cta ts us (smSpecs p.waves 0 0 c.stg) li' _ _ e
  | «reduce» => intro sc h he; simp [ECtx.elabS] at he

end Elab

/-! ## The kernel prologue -/

theorem GOk.foldl_seq (lb : Nat) : ∀ (xs : List GStmt) (acc : GStmt), GOk lb acc →
    (∀ x ∈ xs, GOk lb x) → GOk lb (xs.foldl .seq acc)
  | [], _, h, _ => h
  | x :: xs, acc, h, hx => GOk.foldl_seq lb xs (.seq acc x) (h.seq (hx x (by simp)))
      (fun y hy => hx y (by simp [hy]))

theorem GOk.seqSkip {lb : Nat} {a b : GStmt} (ha : GOk lb a) (hb : GOk lb b) : GOk lb (seqSkip a b) := by
  unfold OpLean.High.seqSkip
  split
  · exact hb
  · exact ha
  · exact ha.seq hb

theorem gok_prologue (lb : Nat) (hk : HKernel) (hT : hk.tensors.length ≤ regMapPtrSlots) (hU : hk.u32Params.length ≤ regMapU32Slots)
    (hh : hk.hoistMatrixAddrs = none) (hpp : GOk lb (collectPipelinedLoopInit hk.u32Params hk.body)) :
    GOk lb (emitAbiLoadPrologue hk) := by
  unfold emitAbiLoadPrologue
  simp only [hh]
  refine GOk.seq (GOk.foldl_seq lb _ _ (gok_skip lb) ?_) (GOk.seq ?_ (GOk.seq hpp (gok_skip lb)))
  · intro x hx
    rcases List.mem_append.1 hx with hx | hx
    · obtain ⟨⟨t, i⟩, hm, rfl⟩ := List.mem_map.1 hx
      have hi := List.snd_lt_add_of_mem_zipIdx hm
      simp only [Nat.zero_add] at hi
      simp only [physPtrSaddr]
      gok_close
    · obtain ⟨⟨t, i⟩, hm, rfl⟩ := List.mem_map.1 hx
      have hi := List.snd_lt_add_of_mem_zipIdx hm
      simp only [Nat.zero_add] at hi
      have : i % 16 < 16 := Nat.mod_lt _ (by omega)
      gok_close
  · split
    · exact gok_skip lb
    · gok_close

theorem collect_seqN (us : List String) (f : Nat → HStmt) (hf : ∀ k, collectPipelinedLoopInit us (f k) = .skip) :
    ∀ n, collectPipelinedLoopInit us (seqN f n) = .skip
  | 0 => rfl
  | n + 1 => by simp [seqN, collectPipelinedLoopInit, collect_seqN us f hf n, hf n, seqSkip]

theorem collect_epi (us : List String) (r : TileReg) (nL : Nat) :
    ∀ e : EpilogueAst, collectPipelinedLoopInit us (epiStmt r nL e) = .skip
  | .id | .exp2 | .square => rfl
  | .relu | .scale _ | .bias _ | .clampLo _ => by simp [epiStmt, collectPipelinedLoopInit, seqSkip, bcastParam]
  | .seq a b => by simp [epiStmt, collectPipelinedLoopInit, collect_epi us r nL a, collect_epi us r nL b, seqSkip]

/-- Elaborated statements contain no pipelined loop: the pipelined-loop prologue is empty. -/
theorem collect_elabS {c : ECtx} {p : Prog} (nS : Nat) (us : List String) :
    ∀ (s : Stmt) (sc : List Nat) (h : HStmt), c.elabS p nS sc s = some h →
      collectPipelinedLoopInit us h = .skip := by
  intro s
  induction s with
  | «skip» => intro sc h he; simp [ECtx.elabS] at he; subst he; rfl
  | «barrier» => intro sc h he; simp [ECtx.elabS] at he; subst he; rfl
  | «seq» a b iha ihb =>
      intro sc h he
      obtain ⟨y, z, hy, hz, rfl⟩ := elabS_seq_inv he
      simp [collectPipelinedLoopInit, iha sc y hy, ihb sc z hz, seqSkip]
  | «loop» it tr stg bdy ih =>
      intro sc h he
      obtain ⟨-, -, j, hb, -, hb1, -, -, rfl⟩ := elabS_loop_inv he
      simp [collectPipelinedLoopInit, ih _ hb hb1, seqSkip]
  | «ite» cnd a b iha ihb => intro sc h he; simp [ECtx.elabS] at he
  | «copy» src dst mask =>
      intro sc h he
      cases src <;> cases dst <;> cases mask <;> simp only [ECtx.elabS] at he <;> try cases he
      · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, rfl⟩ := elabLoad_inv he
        exact collect_seqN us _ (fun _ => by simp [collectPipelinedLoopInit, seqSkip]) _
      · obtain ⟨_, _, _, _, _, _, _, _, rfl⟩ := elabStore_inv he
        exact collect_seqN us _ (fun _ => rfl) _
  | «fill» dst w =>
      intro sc h he
      cases dst <;> simp only [ECtx.elabS] at he <;> try cases he
      simp only [Option.bind_eq_some_iff] at he
      obtain ⟨g, -, hg⟩ := he
      split at hg
      · cases hg; exact collect_seqN us _ (fun _ => rfl) _
      · cases hg
  | «gemm» a b cc =>
      intro sc h he
      cases a <;> cases b <;> simp only [ECtx.elabS] at he <;> try cases he
      obtain ⟨_, _, _, _, _, _, _, rfl⟩ := elabGemm_inv he
      refine collect_seqN us _ (fun t => ?_) _
      simp only [ECtx.gemmStep, collectPipelinedLoopInit]
      rw [collect_seqN us _ (fun _ => rfl), collect_seqN us _ (fun _ => rfl),
        collect_seqN us _ (fun _ => rfl)]
      rfl
  | «map» => intro sc h he; simp [ECtx.elabS] at he
  | «epi» f e =>
      intro sc h he
      simp only [ECtx.elabS, Option.map_eq_some_iff] at he
      obtain ⟨g, -, rfl⟩ := he
      exact collect_seqN us _ (fun _ => collect_epi us _ _ e) _
  | «reduce» => intro sc h he; simp [ECtx.elabS] at he

/-! ## LDS allocation -/

theorem le_foldl_max {α : Type} (g : α → Nat) : ∀ (l : List α) (a : Nat),
    a ≤ l.foldl (fun acc s => max acc (g s)) a ∧ ∀ x ∈ l, g x ≤ l.foldl (fun acc s => max acc (g s)) a
  | [], a => ⟨le_rfl, fun _ h => absurd h List.not_mem_nil⟩
  | y :: l, a => by
      obtain ⟨h1, h2⟩ := le_foldl_max g l (max a (g y))
      refine ⟨le_trans (le_max_left _ _) h1, fun x hx => ?_⟩
      rcases List.mem_cons.1 hx with rfl | hx
      · exact le_trans (le_max_right _ _) h1
      · exact h2 x hx

theorem foldl_max_le {α : Type} (g : α → Nat) (B : Nat) : ∀ (l : List α) (a : Nat), a ≤ B →
    (∀ x ∈ l, g x ≤ B) → l.foldl (fun acc s => max acc (g s)) a ≤ B
  | [], _, ha, _ => ha
  | y :: l, a, ha, hl => foldl_max_le g B l _ (max_le ha (hl y (by simp)))
      (fun x hx => hl x (by simp [hx]))

theorem smSpec_byteSize (NW s o m : Nat) (hNW : 2 ≤ NW) : (smSpec NW s o m).byteSize = 512 * NW * m := by
  have h1 : ¬ NW ≤ 1 := by omega
  simp only [SmemTileSpec.byteSize, SmemTileSpec.singleStageBytes, smSpec, h1, ite_false]
  try ring


theorem smSpecs_bound (NW : Nat) (hNW : 2 ≤ NW) : ∀ (ms : List Nat) (k of0 : Nat) (x : SmemTileSpec),
    x ∈ smSpecs NW k of0 ms → x.offsetBytes + x.byteSize ≤ of0 + (ms.map (512 * NW * ·)).sum
  | [], _, _, _, h => absurd h List.not_mem_nil
  | m :: ms, k, of0, x, h => by
      simp only [smSpecs, List.mem_cons] at h
      rcases h with rfl | h
      · rw [smSpec_byteSize _ _ _ _ hNW]; simp [smSpec]
      · have := smSpecs_bound NW hNW ms (k + 1) (of0 + 512 * NW * m) x h
        simp only [List.map_cons, List.sum_cons]; omega

theorem smSpec_mem (c : ECtx) (NW s m : Nat) (h : c.stg[s]? = some m) :
    smSpec NW s (c.smOff NW s) m ∈ smSpecs NW 0 0 c.stg := by
  have hl := c.lookup_spec NW s m h
  unfold lookupSmemTile at hl
  cases hf : (smSpecs NW 0 0 c.stg).find? (·.id == s) with
  | none => rw [hf] at hl; simp [smSpec] at hl
  | some x => rw [hf] at hl; simp only [Option.getD_some] at hl; subst hl; exact List.mem_of_find?_eq_some hf

theorem stg_bytes {c : ECtx} {p : Prog} (hc : CtxOk c p) (hlen : c.stg.length = p.shared.length) :
    c.stg.map (512 * p.waves * ·) = p.shared.map SBuf.bytes := by
  apply List.ext_getElem?
  intro i
  have hst := hc.stg i
  simp only [List.getElem?_map]
  cases hS : p.shared[i]? with
  | none => rw [hS] at hst; simp [hst]
  | some S =>
      have hi : i < c.stg.length := by
        rw [hlen]; exact (List.getElem?_eq_some_iff.1 hS).1
      rw [hS, Option.bind_some, List.getElem?_eq_getElem hi] at hst
      obtain ⟨hdt, hr, hcl, -⟩ := shStages?_ok hst.symm
      rw [List.getElem?_eq_getElem hi]
      simp only [Option.map_some, SBuf.bytes, hdt, hr, hcl, DType.bytes, DType.bits, Option.some.injEq]
      ring

/-! ## The lowered kernel -/

/-- **Structural well-formedness of the lowered kernel** of every well-typed elaborated program of
the fragment: `GOk` of the synchronised body w.r.t. the kernel's LDS allocation, and the allocation
fits the 64 KiB of LDS. -/
theorem gok_lowerHKernel_elab {p : Prog} {hk : HKernel} (he : p.elab = some hk) (hW : WellTyped p)
    (hFit : Fits gfx1100 p) (hF : MixFrag p) :
    GOk (lowerHKernel hk).ldsBytes (lowerHKernel hk).body ∧ (lowerHKernel hk).ldsBytes ≤ gfx1100.ldsBytes := by
  obtain ⟨c, bd, hc, hb, rfl⟩ := elab_inv he
  have hok := mkCtx_ok hc
  have hlins := mkCtx_lins hc
  have hNW : p.waves = 2 ∨ p.waves = 4 ∨ p.waves = 8 ∨ p.waves = 16 := by
    have h1 := hW.1.1; have h2 := hok.waves; simp only [wavesOk] at h1; omega
  have hW2 : 2 ≤ p.waves := hok.waves
  have hstg := mkCtx_stg_length hc
  have hsum : (c.stg.map (512 * p.waves * ·)).sum ≤ 65536 := by
    rw [stg_bytes hok hstg]; exact hFit.lds
  have htot : totalSmemBytes (smSpecs p.waves 0 0 c.stg) ≤ 65536 :=
    foldl_max_le _ _ _ _ (by omega) fun x hx => by
      have := smSpecs_bound _ hW2 _ _ _ x hx; omega
  have hlb : (lowerHKernel (c.kernel p p.body.nScalars bd)).ldsBytes ≤ gfx1100.ldsBytes := by
    show totalKernelLdsBytes _ ≤ 65536
    unfold totalKernelLdsBytes
    refine max_le htot ?_
    split
    · simp only [HKernel.ctaThreads, ECtx.kernel]; omega
    · omega
  have hlds : ∀ s m, c.stg[s]? = some m →
      c.smOff p.waves s + 512 * p.waves * m ≤ (lowerHKernel (c.kernel p p.body.nScalars bd)).ldsBytes := by
    intro s m hm
    have hmem := smSpec_mem c p.waves s m hm
    have := (le_foldl_max (fun s : SmemTileSpec => s.offsetBytes + s.byteSize) _ 0).2 _ hmem
    rw [smSpec_byteSize _ _ _ _ hW2] at this
    show _ ≤ totalKernelLdsBytes _
    exact le_trans this (le_max_left _ _)
  refine ⟨?_, hlb⟩
  show GOk _ (insertAutoSync _ (lowerHKernelRaw _))
  apply GOk.insertAutoSync
  have hU16 : (c.kernel p p.body.nScalars bd).u32Params.length ≤ 16 := by
    simp only [ECtx.kernel, ECtx.u32Names, List.length_append, List.length_map, List.length_range, hlins]
    exact hFit.elabParams
  have hT8 : (c.kernel p p.body.nScalars bd).tensors.length ≤ 8 := by
    simp only [ECtx.kernel, List.length_map]; exact hFit.ptrs
  refine GOk.seq (gok_prologue _ _ hT8 hU16 rfl ?_) ?_
  · show GOk _ (collectPipelinedLoopInit _ (.parGrid _ _ _ bd))
    simp only [collectPipelinedLoopInit, collect_elabS _ _ p.body [] bd hb]
    exact gok_skip _
  · show GOk _ (lowerHStmtRawAux "gfx1100" _ _ _ (smSpecs p.waves 0 0 c.stg) [] (.parGrid _ _ p.waves bd) none)
    simp only [lowerHStmtRawAux]
    exact GOk.iff_ctaGrid.2 ⟨by omega, gok_elabS hok _ _ _ _ hNW hlds hlb _ _ _ _ hb hF.loads []⟩

theorem one_le_rdna3WavesPerSimd {v : Nat} (h0 : 0 < v) (h : v ≤ 256) : 1 ≤ rdna3WavesPerSimd v 32 := by
  have h1 : ¬ v > rdna3MaxVgprs := by simp only [rdna3MaxVgprs, gfx1100_vgprs]; omega
  have h2 : ¬ (v == 0) = true := by simp only [beq_iff_eq]; omega
  unfold rdna3WavesPerSimd
  rw [if_neg h1, if_neg h2]
  exact Nat.le_min.2 ⟨by simp [rdna3MaxWavesPerSimd, gfx1100_maxWavesPerSimd], Nat.le_max_left _ _⟩

/-! ## The gates -/

section Gates

variable {p : Prog} {hk : HKernel} (he : p.elab = some hk) (hW : WellTyped p) (hFit : Fits gfx1100 p)
  (hF : MixFrag p)
include he hW hFit hF

/-- **Layout gate, universally.** -/
theorem checkLayoutSafe_of_elab : checkLayoutSafeBool (lowerHKernel hk).hw (lowerHKernel hk).body = true := by
  have h := (gok_lowerHKernel_elab he hW hFit hF).1.1
  obtain ⟨c, bd, hc, hb, rfl⟩ := elab_inv he
  have e4 : (lowerHKernel (c.kernel p p.body.nScalars bd)).hw = gfx1100 := by
    show HwTarget.ofArch "gfx1100" = gfx1100
    exact HwTarget.ofArch_gfx1100
  rw [e4]; exact h

/-- **Realisability gate, universally** (scratch, LDS allocation and static offsets, VGPR / AGPR /
SGPR budgets, occupancy). -/
theorem checkRealizable_of_elab : checkRealizableBool (lowerHKernel hk) hk.minWaves = true := by
  obtain ⟨⟨-, hV, hA, hS, hL, -⟩, hlb⟩ := gok_lowerHKernel_elab he hW hFit hF
  obtain ⟨c, bd, hc, hb, rfl⟩ := elab_inv he
  have e1 : (lowerHKernel (c.kernel p p.body.nScalars bd)).vgprCount =
      max 8 ((((lowerHKernel (c.kernel p p.body.nScalars bd)).body.maxVgprUsed + 7) / 8) * 8) := rfl
  have e2 : (lowerHKernel (c.kernel p p.body.nScalars bd)).agprCount = 0 := rfl
  have e3 : (lowerHKernel (c.kernel p p.body.nScalars bd)).sgprCount =
      min rdna3MaxSgprs (max 16 ((lowerHKernel (c.kernel p p.body.nScalars bd)).body.maxSgprUsed + 2)) := rfl
  have e4 : (lowerHKernel (c.kernel p p.body.nScalars bd)).arch = "gfx1100" := rfl
  have e5 : (lowerHKernel (c.kernel p p.body.nScalars bd)).scratchBytes = 0 := rfl
  have e6 : (lowerHKernel (c.kernel p p.body.nScalars bd)).wavefrontSize = 32 := rfl
  have e7 : (c.kernel p p.body.nScalars bd).minWaves = 1 := rfl
  generalize (lowerHKernel (c.kernel p p.body.nScalars bd)) = k at *
  simp only [gfx1100_sgprs, gfx1100_ldsBytes] at hS hlb
  unfold checkRealizableBool
  simp only [e1, e2, e3, e4, e5, e6, e7, GKernel.usedVgprs, GKernel.usedAgprs, GKernel.usedSgprs,
    hL, rdna3MaxSgprs, cdna3LdsBytesMax, beq_self_eq_true, ite_true, Bool.and_eq_true, decide_eq_true_eq,
    Bool.true_and, Bool.and_true, GKernel.hw, HwTarget.ofArch_gfx1100, gfx1100_sgprs, gfx1100_ldsBytes,
    gfx1100_vgprs]
  have e8 : rdna3MaxSgprs = 106 := rfl
  repeat' apply And.intro
  all_goals first | omega | exact decide_eq_true hlb | (refine one_le_rdna3WavesPerSimd ?_ ?_ <;> omega)

omit hW hFit hF in
/-- **CDNA3 emission gate**: vacuous for the elaborated kernels (`gfx1100`). -/
theorem cdna3KernelEmitCheck_of_elab : cdna3KernelEmitCheck (lowerHKernel hk) = true := by
  obtain ⟨c, bd, hc, hb, rfl⟩ := elab_inv he
  simp [cdna3KernelEmitCheck, lowerHKernel, ECtx.kernel]

end Gates

theorem allKernArgsValidBool_eq (kb : Nat) : ∀ xs : List GKernArg,
    allKernArgsValidBool kb xs = xs.all (kernArgValidBool kb)
  | [] => rfl
  | x :: xs => by simp [allKernArgsValidBool, allKernArgsValidBool_eq kb xs]

/-- **ABI gate, universally** (an empty kernel-argument list is rejected by the gate; the typing
requires at least one buffer, `ProgOk.bufs_ne`). -/
theorem checkAbiValid_of_elab {p : Prog} {hk : HKernel} (he : p.elab = some hk) (hW : WellTyped p)
    (hFit : Fits gfx1100 p) : checkAbiValidBool (lowerHKernel hk) = true := by
  have hB := hW.1.bufs_ne
  obtain ⟨c, bd, hc, hb, rfl⟩ := elab_inv he
  have hlins := mkCtx_lins hc
  have hU16 : (c.kernel p p.body.nScalars bd).u32Params.length ≤ 16 := by
    simp only [ECtx.kernel, ECtx.u32Names, List.length_append, List.length_map, List.length_range, hlins]
    exact hFit.elabParams
  have hT8 : (c.kernel p p.body.nScalars bd).tensors.length ≤ 8 := by
    simp only [ECtx.kernel, List.length_map]; exact hFit.ptrs
  have hT0 : (c.kernel p p.body.nScalars bd).tensors ≠ [] := by
    simp only [ECtx.kernel, ne_eq, List.map_eq_nil_iff]; exact hB
  have habi : (lowerHKernel (c.kernel p p.body.nScalars bd)).abi = buildAbiConfig (c.kernel p p.body.nScalars bd) :=
    rfl
  have hmf : (lowerHKernel (c.kernel p p.body.nScalars bd)).maxFlatWorkgroupSize =
      max 256 (32 * p.waves * 1 * 1) := rfl
  generalize hK : c.kernel p p.body.nScalars bd = K at *
  have hbd : K.blockDim = (32 * p.waves, 1, 1) := by rw [← hK]; rfl
  unfold checkAbiValidBool
  rw [habi, hmf]
  simp only [buildAbiConfig, hbd, allKernArgsValidBool_eq, List.all_append, List.all_map,
    List.all_eq_true, Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq, beq_iff_eq,
    List.isEmpty_append, List.isEmpty_map, Bool.and_eq_false_iff]
  generalize K.tensors = ts at *
  generalize K.u32Params = us at *
  have hts : ts.isEmpty = false := by cases ts with | nil => exact absurd rfl hT0 | cons _ _ => rfl
  repeat' apply And.intro
  all_goals first
    | omega
    | rfl
    | (rintro ⟨t, i⟩ hm
       have hi := List.snd_lt_add_of_mem_zipIdx hm
       simp only [Nat.zero_add] at hi
       simp [kernArgValidBool]
       omega)
    | trivial
    | (exact Or.inl (by cases ts with
        | nil => simp at hts
        | cons _ _ => simp [List.zipIdx_cons]))

/-- **The certificate gates of `Prog.compile`, universally up to the gfx11 emission check**: for a
well-typed elaborated program that fits `gfx1100` and lies in the fragment, layout, ABI,
realisability and CDNA3 gates hold; only `gfx11EmitCheck` (hazard fixing + instruction encoding of
the emitted program) is still evaluated per kernel. -/
theorem certGates_of_elab {p : Prog} {hk : HKernel} (he : p.elab = some hk) (hW : WellTyped p)
    (hFit : Fits gfx1100 p) (hF : MixFrag p)
    (hG : gfx11EmitCheck (elideFallthrough (compileKernel (lowerHKernel hk))) = true) : CertGates hk :=
  ⟨checkLayoutSafe_of_elab he hW hFit hF, checkAbiValid_of_elab he hW hFit,
    checkRealizable_of_elab he hW hFit hF, hG, cdna3KernelEmitCheck_of_elab he⟩

/-- The structural gates of the elaborated GEMM from the universal theorems. -/
theorem gemm128_structGates (epi : EpilogueAst) (htc : (gemm128 epi).typeCheck = true) (hk : HKernel)
    (he : (gemm128 epi).elab = some hk) (h : epiNScalars epi ≤ 13) :
    checkLayoutSafeBool (lowerHKernel hk).hw (lowerHKernel hk).body = true ∧ checkAbiValidBool (lowerHKernel hk) = true ∧
      checkRealizableBool (lowerHKernel hk) hk.minWaves = true ∧ cdna3KernelEmitCheck (lowerHKernel hk) = true :=
  have hW := gemm128_wellTyped epi htc
  have hFit := gemm128_fits epi h
  have hF := gemm128_mixFrag epi
  ⟨checkLayoutSafe_of_elab he hW hFit hF, checkAbiValid_of_elab he hW hFit,
    checkRealizable_of_elab he hW hFit hF, cdna3KernelEmitCheck_of_elab he⟩

end OpLean.TileLang
