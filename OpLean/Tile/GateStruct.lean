/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.GateComplete

/-!
# Structural certificate gates for every elaborated program (`OpLean.Tile.GateStruct`)

D4, task 1: the structural gates of `Prog.compile` hold for **every** well-typed program of the
fragment `MixFrag` that elaborates, without evaluating them on the kernel:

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

def GOk (lb : Nat) (s : GStmt) : Prop :=
  checkLayoutSafeBool s = true ∧ s.maxVgprUsed ≤ 240 ∧ s.maxAgprUsed ≤ 0 ∧ s.maxSgprUsed ≤ 102 ∧
    s.ldsStaticFit lb = true

def gWaitOnly : GStmt → Bool
  | .skip | .waitVm _ | .waitLgkm _ | .waitBoth .. | .waitVs _ => true
  | .seq a b => gWaitOnly a && gWaitOnly b
  | _ => false

theorem GOk.seq {lb : Nat} {a b : GStmt} (ha : GOk lb a) (hb : GOk lb b) : GOk lb (.seq a b) := by
  obtain ⟨a1, a2, a3, a4, a5⟩ := ha
  obtain ⟨b1, b2, b3, b4, b5⟩ := hb
  refine ⟨by simp [checkLayoutSafeBool, a1, b1], ?_, ?_, ?_, by simp [GStmt.ldsStaticFit, a5, b5]⟩ <;>
    simp only [GStmt.maxVgprUsed, GStmt.maxAgprUsed, GStmt.maxSgprUsed, Nat.max_le] <;> omega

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
    GOk lb (.forRange tag iter lim trp bd) ↔ (2 ≤ iter ∧ iter ≤ 101 ∧ lim ≤ 101) ∧ GOk lb bd := by
  simp only [GOk, checkLayoutSafeBool, GStmt.maxVgprUsed, GStmt.maxAgprUsed, GStmt.maxSgprUsed,
    GStmt.ldsStaticFit, Bool.and_eq_true, decide_eq_true_eq, Nat.max_le]
  constructor
  · rintro ⟨⟨⟨⟨a, b⟩, c⟩, d⟩, e, f, ⟨g, h, i⟩, j⟩; exact ⟨⟨a, b, c⟩, d, e, f, i, j⟩
  · rintro ⟨⟨a, b, c⟩, d, e, f, i, j⟩; exact ⟨⟨⟨⟨a, b⟩, c⟩, d⟩, e, f, ⟨by omega, by omega, i⟩, j⟩

theorem GOk.iff_ctaGrid {tag : String} {n : GDimExpr} {w : Nat} {bd : GStmt} :
    GOk lb (.ctaGrid tag n w bd) ↔ 0 < w ∧ GOk lb bd := by
  simp only [GOk, checkLayoutSafeBool, GStmt.maxVgprUsed, GStmt.maxAgprUsed, GStmt.maxSgprUsed,
    GStmt.ldsStaticFit, Bool.and_eq_true, decide_eq_true_eq]
  tauto

theorem GOk.iff_call {nm : String} {bd : GStmt} : GOk lb (.call nm bd) ↔ GOk lb bd := by
  simp only [GOk, checkLayoutSafeBool, GStmt.maxVgprUsed, GStmt.maxAgprUsed, GStmt.maxSgprUsed,
    GStmt.ldsStaticFit]

theorem GOk.iff_ifScalar {tag : String} {c : Nat} {t e : GStmt} :
    GOk lb (.ifScalar tag c t e) ↔ c ≤ 101 ∧ GOk lb t ∧ GOk lb e := by
  simp only [GOk, checkLayoutSafeBool, GStmt.maxVgprUsed, GStmt.maxAgprUsed, GStmt.maxSgprUsed,
    GStmt.ldsStaticFit, Bool.and_eq_true, decide_eq_true_eq, Nat.max_le]
  constructor
  · rintro ⟨⟨⟨a, b⟩, c⟩, ⟨d1, d2⟩, ⟨e1, e2⟩, ⟨f0, f1, f2⟩, g1, g2⟩
    exact ⟨a, ⟨b, d1, e1, f1, g1⟩, c, d2, e2, f2, g2⟩
  · rintro ⟨a, ⟨b, d1, e1, f1, g1⟩, c, d2, e2, f2, g2⟩
    exact ⟨⟨⟨a, b⟩, c⟩, ⟨d1, d2⟩, ⟨e1, e2⟩, ⟨by omega, f1, f2⟩, g1, g2⟩

theorem GOk.iff_predSplit {tag : String} {c : Nat} {t e : GStmt} :
    GOk lb (.predSplit tag c t e) ↔ c ≤ 101 ∧ GOk lb t ∧ GOk lb e := by
  simp only [GOk, checkLayoutSafeBool, GStmt.maxVgprUsed, GStmt.maxAgprUsed, GStmt.maxSgprUsed,
    GStmt.ldsStaticFit, Bool.and_eq_true, decide_eq_true_eq, Nat.max_le]
  constructor
  · rintro ⟨⟨⟨a, b⟩, c⟩, ⟨d1, d2⟩, ⟨e1, e2⟩, ⟨f0, f1, f2⟩, g1, g2⟩
    exact ⟨a, ⟨b, d1, e1, f1, g1⟩, c, d2, e2, f2, g2⟩
  · rintro ⟨a, ⟨b, d1, e1, f1, g1⟩, c, d2, e2, f2, g2⟩
    exact ⟨⟨⟨a, b⟩, c⟩, ⟨d1, d2⟩, ⟨e1, e2⟩, ⟨by omega, f1, f2⟩, g1, g2⟩

theorem GOk.iff_pingPong {tag : String} {iter lim : Nat} {ht : GDimExpr} {p p0 p1 e : GStmt} :
    GOk lb (.pingPong tag iter lim ht p p0 p1 e) ↔
      (2 ≤ iter ∧ iter ≤ 101 ∧ lim ≤ 101) ∧ GOk lb p ∧ GOk lb p0 ∧ GOk lb p1 ∧ GOk lb e := by
  simp only [GOk, checkLayoutSafeBool, GStmt.maxVgprUsed, GStmt.maxAgprUsed, GStmt.maxSgprUsed,
    GStmt.ldsStaticFit, Bool.and_eq_true, decide_eq_true_eq, Nat.max_le]
  constructor
  · intro h; obtain ⟨⟨⟨⟨⟨⟨⟨a, b⟩, c⟩, d⟩, e⟩, f⟩, g⟩, ⟨v1, v2, v3, v4⟩, ⟨w1, w2, w3, w4⟩,
      ⟨x0, x00, x1, x2, x3, x4⟩, ⟨⟨y1, y2⟩, y3⟩, y4⟩ := h
    exact ⟨⟨a, b, c⟩, ⟨d, v1, w1, x1, y1⟩, ⟨e, v2, w2, x2, y2⟩, ⟨f, v3, w3, x3, y3⟩, ⟨g, v4, w4, x4, y4⟩⟩
  · rintro ⟨⟨a, b, c⟩, ⟨d, v1, w1, x1, y1⟩, ⟨e, v2, w2, x2, y2⟩, ⟨f, v3, w3, x3, y3⟩, ⟨g, v4, w4, x4, y4⟩⟩
    exact ⟨⟨⟨⟨⟨⟨⟨a, b⟩, c⟩, d⟩, e⟩, f⟩, g⟩, ⟨v1, v2, v3, v4⟩, ⟨w1, w2, w3, w4⟩,
      ⟨by omega, by omega, x1, x2, x3, x4⟩, ⟨⟨y1, y2⟩, y3⟩, y4⟩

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
        GStmt.ldsStaticFit, Bool.and_eq_true, Nat.max_le] at h'
      obtain ⟨⟨a1, b1⟩, ⟨a2, b2⟩, ⟨a3, b3⟩, ⟨a4, b4⟩, a5, b5⟩ := h'
      simp only [OpLean.Lang.insertAutoSyncAux]
      exact (iha sb ⟨a1, a2, a3, a4, a5⟩).wrapSeq (ihb _ ⟨b1, b2, b3, b4, b5⟩)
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
  simp [GOk, checkLayoutSafeBool, GStmt.maxVgprUsed, GStmt.maxAgprUsed, GStmt.maxSgprUsed,
    GStmt.ldsStaticFit, allValidValuSrcsBool, isValidValuSrcBool, isVgprSrcBool, GRegSpan.maxVgprEnd,
    GRegSpan.maxAgprEnd, GRegSpan.maxSgprEnd, GValuSrc.maxVgprEnd, GValuSrc.maxAgprEnd,
    GValuSrc.maxSgprEnd, GStmt.maxList, valuSrcSgprCount, GWidth.dwords, GWidth.bytes,
    decide_eq_true_eq, Nat.max_le, GRegSpan.wmmaRegsOk, GRegSpan.disjointB, cdna3LdsBytesMax] <;>
  (repeat' apply And.intro) <;> first | omega | exact decide_eq_true (by omega)))

theorem gok_skip (lb : Nat) : GOk lb .skip := by
  simp [GOk, checkLayoutSafeBool, GStmt.maxVgprUsed, GStmt.maxAgprUsed, GStmt.maxSgprUsed,
    GStmt.ldsStaticFit]

theorem gok_barrier (lb : Nat) : GOk lb .barrier := by
  simp [GOk, checkLayoutSafeBool, GStmt.maxVgprUsed, GStmt.maxAgprUsed, GStmt.maxSgprUsed,
    GStmt.ldsStaticFit]

theorem gok_zeroSpan (lb : Nat) : ∀ (n base : Nat), base + n ≤ 240 → GOk lb (emitZeroVgprSpan base n)
  | 0, _, _ => by simp only [emitZeroVgprSpan]; exact gok_skip lb
  | 1, base, h => by simp only [emitZeroVgprSpan]; gok_close
  | n + 2, base, h => by
      simp only [emitZeroVgprSpan]
      exact GOk.seq (by gok_close) (gok_zeroSpan lb (n + 1) (base + 1) (by omega))

theorem gok_storeElems (lb accBase sAddr sStride els txn : Nat) (he : 0 < els) (ht : 0 < txn) (hs : sAddr % 2 = 0)
    (hs1 : sAddr + 1 ≤ 101) (hst : sStride ≤ 101) :
    ∀ (n i : Nat), accBase + i + n ≤ 240 → GOk lb (emitStoreMatrixElemsAux accBase sAddr sStride els txn i n)
  | 0, _, _ => by simp only [emitStoreMatrixElemsAux]; exact gok_skip lb
  | 1, i, h => by simp only [emitStoreMatrixElemsAux]; gok_close
  | n + 2, i, h => by
      simp only [emitStoreMatrixElemsAux]
      exact GOk.seq (by gok_close) (GOk.seq (by gok_close)
        (gok_storeElems lb accBase sAddr sStride els txn he ht hs hs1 hst (n + 1) (i + 1) (by omega)))

/-- Source operands of an elaborated elementwise map: a register (VGPR span below the watermark) or
a `u32` parameter. -/
def SrcFine (lim : Nat) : HTileSrc → Prop
  | .reg t => (physTileReg "gfx1100" t).base + lim ≤ 240
  | .u32Param _ => True
  | .negInf => False

theorem SrcFine.mono {lim lim' : Nat} {s : HTileSrc} (h : SrcFine lim s) (hl : lim' ≤ lim) :
    SrcFine lim' s := by
  cases s <;> simp_all [SrcFine]; omega

theorem gok_mapElemAux (lb fl : Nat) (op : HMapOp) (s0 s1 : HTileSrc) (dstBase : Nat)
    (hop : op = .mov ∨ op = .exp ∨ ((op = .fadd ∨ op = .fmul ∨ op = .fmax) ∧ ∃ t, s1 = .reg t)) :
    ∀ (n ele : Nat), dstBase + ele + n ≤ 240 → SrcFine (ele + n) s0 → SrcFine (ele + n) s1 →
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

theorem gok_ldsRead (lb base ofs NW s o m : Nat) (hb : base + 4 ≤ 240) (ho : ofs + 16 ≤ lb)
    (hlb : lb ≤ 65536) (h4 : ofs % 4 = 0) :
    GOk lb (.ldsRead (GRegSpan.v base 4) 4 ofs .b128 (smSpec NW s o m).swizzle
      (smSpec NW s o m).bankReplays) := by
  simp only [smSpec, SmemTileSpec.bankReplays]
  gok_close

theorem gok_loadFromSmemFrags (lb dstBase ofs NW s o m : Nat) (sel : SmemWaveSel)
    (hsel : match sel with
      | .single => True
      | .waveRow cs st bi => cs ≤ 64 ∧ st ≤ 64 ∧ bi ≤ 64
      | .waveCol cm st bi => cm ≤ 64 ∧ st ≤ 64 ∧ bi ≤ 64)
    (ho : ofs + 16 ≤ lb) (hlb : lb ≤ 65536) (h4 : ofs % 4 = 0) :
    ∀ (n i : Nat), i + n ≤ 64 → dstBase + 4 * (i + n) ≤ 240 →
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
    (hit : it < 18) (hk : k ≤ 64) :
    GOk lb (emitMatrixTileAddrSpec (layAB NW) j it k bias byY) := by
  have hl : Nat.log2 NW ≤ 4 := log2_le_of_lt_pow (by omega)
  have h1 : ¬ NW ≤ 1 := by omega
  have hkl : Nat.log2 k ≤ 6 := log2_le_64 hk
  simp only [emitMatrixTileAddrSpec, layAB, h1, ite_false, emitScalarMulConst,
    MatrixTileSpec.rowShift, MatrixTileSpec.colShift, MatrixTileSpec.elemByteShift,
    MatrixTileSpec.chunkShift, MatrixTileSpec.chunksPerRow, MatrixTileSpec.chunkByteShift,
    MatrixTileSpec.chunkElems]
  split_ifs <;> gok_close

theorem gok_loopInit (lb iS lS : Nat) (nm : String) (us : List String) (h1 : 2 ≤ iS) (h2 : iS ≤ 101)
    (h3 : 2 ≤ lS) (h4 : lS ≤ 101) : GOk lb (emitLoopInit iS lS (.param nm) us) := by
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
    (hd : (physTileReg "gfx1100" dst).base + dst.dwords ≤ 240) (h0 : SrcFine dst.dwords s0)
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
    (hit : it < 18) (hk : k ≤ 64) :
    GOk lb (lowerHStmtRawAux "gfx1100" cta ts us sm li
      (.loadMatrixTile gReg b j it k bias byY 256 16 .b128 (layAB NW)) none) := by
  simp only [lowerHStmtRawAux, Bool.false_eq_true, ite_false]
  exact (gok_matTileAddr lb NW j it k bias byY hNW hN16 hit k_le).seq (by
    simp only [gReg, physTileReg, TileReg.vec]; gok_close)
where k_le : k ≤ 64 := hk

end Leaves

end OpLean.TileLang
