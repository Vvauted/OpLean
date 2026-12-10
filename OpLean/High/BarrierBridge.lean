/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.BarrierReduction
public import OpLean.High.MultiWaveMatrixRefinement

/-!
# Bridge from `HStmt.checkBarrierDiscipline` to `BarrierDrfProg` (`OpLean.High.BarrierBridge`)

Connects the decidable staging-buffer barrier discipline checker (`HStmt.checkBarrierDiscipline`),
SMEM layout disjointness (`SmemLayoutSafe`), and same-epoch tensor write/read compatibility
(`HStmt.checkSameEpochHbmSafe`) to the mechanized barrier-epoch DRF reduction theorem
(`bvWgBarrierDrf_reduces_async_to_lockstep` in `BarrierReduction`):

1. **`SmemLayoutSafe` Disjointness**: any two accesses `(id₁, st₁) ≠ (id₂, st₂)` span disjoint
   LDS byte intervals (including `tilePackBf16ToSmem`'s packed BF16 odd-lane shadow region).
2. **`checkBarrierEpoch` / `checkSameEpochHbm` Affine Stabilization**: for every `HStmt`
   (including `forLoop`, `pipelinedLoop`, and `condBranch`), arbitrary `n`-iteration runtime
   unrollings stay sound for all runtime trip counts `n : Nat`.
3. **`checkBarrierDiscipline_implies_async_eq_lockstep`**: proves that every `HKernel` passing
   `checkBarrierDiscipline`, `SmemLayoutSafe`, and `checkSameEpochHbmSafe` unrolls at arbitrary
   runtime trip counts and branch outcomes to a `BarrierDrfProg`, hence every fine-grained
   asynchronous wave interleaving (`BvWgAsyncExec`) computes the exact same workgroup state as
   canonical lockstep execution (`lockstepFrom`).
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Decidable Staging-Buffer Geometry & Same-Epoch HBM Disjointness Checkers
-- ===========================================================================

/-- Per-SMEM descriptor bounds check for `NW` cooperative waves: exact `waveSlices = NW`,
non-empty stage count, and `512 * NW ≤ singleStageBytes`. -/
def smemSpecBoundsOk (NW : Nat) (s : SmemTileSpec) : Bool :=
  s.waveSlices == NW &&
  0 < s.stages &&
  512 * NW ≤ s.singleStageBytes &&
  s.byteSize == s.singleStageBytes * s.stages

/-- Pairwise distinct SMEM IDs and disjoint `[offsetBytes, offsetBytes + byteSize)` intervals. -/
def smemSpecsPairwiseOk : List SmemTileSpec → Bool
  | [] => true
  | a :: rest =>
      rest.all (fun b => a.id != b.id &&
        (a.offsetBytes + a.byteSize ≤ b.offsetBytes || b.offsetBytes + b.byteSize ≤ a.offsetBytes)) &&
      smemSpecsPairwiseOk rest

/-- Collect all `(smemId, stageIdx, isWrite, isPack)` staging accesses occurring in an `HStmt`. -/
def HStmt.smemOps : HStmt → List (Nat × Nat × Bool × Bool)
  | .stageToSmem id _ st _ => [(id, st, true, false)]
  | .tilePackBf16ToSmem id _ st => [(id, st, true, true)]
  | .loadFromSmem _ id st _ _ => [(id, st, false, false)]
  | .seq a b | .condBranch _ _ a b => a.smemOps ++ b.smemOps
  | .parGrid _ _ _ b | .forLoop _ _ _ b => b.smemOps
  | .pipelinedLoop _ _ _ p s0 s1 e => p.smemOps ++ s0.smemOps ++ s1.smemOps ++ e.smemOps
  | _ => []

/-- Collect the `(tensorId, ldParamId, layout)` triple of every `storeMatrixTile` occurring in an
`HStmt`. These are exactly the HBM store sites whose runtime address bounds an `HMatUnrollEnv`
has to certify (`HMatUnrollEnv.hbmWriteBoundsOk`). -/
def HStmt.storeSites : HStmt → List (Nat × Nat × MatrixTileSpec)
  | .storeMatrixTile _ tid ldParamId _ _ _ lay => [(tid, ldParamId, lay)]
  | .seq a b | .condBranch _ _ a b => a.storeSites ++ b.storeSites
  | .parGrid _ _ _ b | .forLoop _ _ _ b => b.storeSites
  | .pipelinedLoop _ _ _ p s0 s1 e =>
      p.storeSites ++ s0.storeSites ++ s1.storeSites ++ e.storeSites
  | _ => []

/-- Verifies that every `loadFromSmem` wave selector stays strictly inside `< NW` slices. -/
def HStmt.smemWaveSelOk (NW : Nat) : HStmt → Bool
  | .loadFromSmem _ _ _ _ sel => (List.finRange NW).all (fun w => evalSmemWaveSel w.val sel < NW)
  | .seq a b | .condBranch _ _ a b => a.smemWaveSelOk NW && b.smemWaveSelOk NW
  | .parGrid _ _ _ b | .forLoop _ _ _ b => b.smemWaveSelOk NW
  | .pipelinedLoop _ _ _ p s0 s1 e =>
      p.smemWaveSelOk NW && s0.smemWaveSelOk NW && s1.smemWaveSelOk NW && e.smemWaveSelOk NW
  | _ => true

/-- Decidable check ensuring all `(smemId, stageIdx)` slots referenced by `s` map to pairwise
disjoint byte ranges in `smems` (including the BF16 packed odd-lane shadow region for
`tilePackBf16ToSmem`) and every wave's slice access stays within bounds. -/
def SmemLayoutSafe (smems : List SmemTileSpec) (NW : Nat) (s : HStmt) : Bool :=
  let ops := s.smemOps
  (0 < NW) &&
  smems.all (smemSpecBoundsOk NW) &&
  smemSpecsPairwiseOk smems &&
  s.smemWaveSelOk NW &&
  ops.all (fun (id, st, _isW, isPack) =>
    smems.any (fun spec => spec.id == id && st < spec.stages &&
      (!isPack || spec.stageOffset st + 1024 * NW + 64 ≤ spec.offsetBytes + spec.byteSize)) &&
    (!isPack || ops.all (fun (id', st', isW', isPack') =>
      !(id' == id) || (st' == st && (!isW' || isPack')))))

/-- Store geometry record tracked per tensor ID inside a barrier-free epoch:
`(tid, waveRowsPerWave, waveColsPerWave, waveRowDiv, rowMode, ldParamId)`. -/
abbrev HbmStoreSig := Nat × Nat × Nat × Nat × MatrixRowMode × Nat

abbrev HbmEpochState := List HbmStoreSig × List Nat

@[inline] def hbmSigIn (sig : HbmStoreSig) (xs : List HbmStoreSig) : Bool :=
  xs.any (· == sig)

@[inline] def hbmTidIn (tid : Nat) (xs : List Nat) : Bool :=
  xs.any (· == tid)

@[inline] def hbmAddSig (sig : HbmStoreSig) (xs : List HbmStoreSig) : List HbmStoreSig :=
  if hbmSigIn sig xs then xs else sig :: xs

@[inline] def hbmAddTid (tid : Nat) (xs : List Nat) : List Nat :=
  if hbmTidIn tid xs then xs else tid :: xs

@[inline] def hbmMergeSigs (xs ys : List HbmStoreSig) : List HbmStoreSig :=
  ys.foldl (fun acc s => hbmAddSig s acc) xs

@[inline] def hbmMergeTids (xs ys : List Nat) : List Nat :=
  ys.foldl (fun acc t => hbmAddTid t acc) xs

@[inline] def storeSigOf (tid ldParamId : Nat) (lay : MatrixTileSpec) : HbmStoreSig :=
  (tid, lay.waveRowsPerWave, lay.waveColsPerWave, lay.waveRowDiv, lay.rowMode, ldParamId)

@[inline] def storeLayoutCanonical (lay : MatrixTileSpec) : Bool :=
  0 < lay.waveRowsPerWave && 0 < lay.waveColsPerWave && 0 < lay.waveRowDiv &&
  lay.subTileRow < lay.waveRowsPerWave && lay.subTileCol < lay.waveColsPerWave

/-- Decidable same-epoch global-memory tensor/store compatibility tracker (`stores, loadTids`).
Ensures no barrier-free epoch both loads from and stores to the same tensor ID, and ensures every
pair of same-tensor stores in an epoch agrees on canonical wave-grid dimensions and leading
dimension parameter so distinct waves `w₁ ≠ w₂` always write disjoint HBM tiles. -/
def HStmt.checkSameEpochHbm : HbmEpochState → HStmt → Option HbmEpochState
  | _, .syncThreads => some ([], [])
  | (ws, rs), .loadMatrixTile _ tid .. =>
      if ws.any (·.1 == tid) then none else some (ws, hbmAddTid tid rs)
  | (ws, rs), .storeMatrixTile _ tid ldParamId _ _ _ lay =>
      let sig := storeSigOf tid ldParamId lay
      if !storeLayoutCanonical lay || !(ws.all (fun s => !(s.1 == tid) || s == sig)) || hbmTidIn tid rs
      then none else some (hbmAddSig sig ws, rs)
  | st, .seq a b =>
      match a.checkSameEpochHbm st with
      | none => none
      | some st1 => b.checkSameEpochHbm st1
  | st, .parGrid _ _ _ b => b.checkSameEpochHbm st
  | st, .condBranch _ _ t e =>
      match t.checkSameEpochHbm st, e.checkSameEpochHbm st with
      | some stT, some stE => some (hbmMergeSigs stT.1 stE.1, hbmMergeTids stT.2 stE.2)
      | _, _ => none
  | st, .forLoop _ _ _ b =>
      match b.checkSameEpochHbm st with
      | none => none
      | some st1 =>
          match b.checkSameEpochHbm st1 with
          | none => none
          | some st2 => some (hbmMergeSigs st.1 st2.1, hbmMergeTids st.2 st2.2)
  | st, .pipelinedLoop _ _ _ p s0 s1 e =>
      match p.checkSameEpochHbm st with
      | none => none
      | some stP =>
          match s0.checkSameEpochHbm stP with
          | none => none
          | some st0a =>
              match s1.checkSameEpochHbm st0a with
              | none => none
              | some st1a =>
                  match s0.checkSameEpochHbm st1a with
                  | none => none
                  | some st0b =>
                      match s1.checkSameEpochHbm st0b with
                      | none => none
                      | some st1b =>
                          match e.checkSameEpochHbm stP, e.checkSameEpochHbm st1b with
                          | some stE0, some stE1 =>
                              some (hbmMergeSigs stE0.1 stE1.1, hbmMergeTids stE0.2 stE1.2)
                          | _, _ => none
  | st, _ => some st

def HStmt.checkSameEpochHbmSafe (s : HStmt) : Bool :=
  (s.checkSameEpochHbm ([], [])).isSome

-- ===========================================================================
-- 2. SMEM Range Disjointness Lemmas from `SmemLayoutSafe`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
theorem lookupSmemTile_of_pairwise {smems : List SmemTileSpec}
    (hPair : smemSpecsPairwiseOk smems = true) {spec : SmemTileSpec} (hMem : spec ∈ smems) :
    lookupSmemTile smems spec.id = spec := by
  induction smems with
  | nil => cases hMem
  | cons a rest ih =>
      simp only [smemSpecsPairwiseOk, Bool.and_eq_true, List.all_eq_true, bne_iff_ne] at hPair
      rcases List.mem_cons.mp hMem with rfl | hRest
      · simp [lookupSmemTile, List.find?_cons_of_pos]
      · have hB : (a.id == spec.id) = false := beq_false_of_ne (hPair.1 spec hRest).1
        dsimp only [lookupSmemTile]
        rw [List.find?_cons]; simp only [hB, Bool.false_eq_true, ↓reduceIte]
        exact ih hPair.2 hRest

omit [OpLean.Lang.HwFp] in
theorem smemSpecsPairwise_disjoint {smems : List SmemTileSpec}
    (hPair : smemSpecsPairwiseOk smems = true) {a b : SmemTileSpec}
    (ha : a ∈ smems) (hb : b ∈ smems) (hne : a.id ≠ b.id) :
    a.offsetBytes + a.byteSize ≤ b.offsetBytes ∨
    b.offsetBytes + b.byteSize ≤ a.offsetBytes := by
  induction smems with
  | nil => cases ha
  | cons x rest ih =>
      simp only [smemSpecsPairwiseOk, Bool.and_eq_true, List.all_eq_true, bne_iff_ne] at hPair
      rcases List.mem_cons.mp ha with rfl | ha'
      · rcases List.mem_cons.mp hb with rfl | hb'
        · exact False.elim (hne rfl)
        · have hxb := (hPair.1 b hb').2
          simp only [Bool.or_eq_true, decide_eq_true_eq] at hxb
          exact hxb
      · rcases List.mem_cons.mp hb with rfl | hb'
        · have hxa := (hPair.1 a ha').2
          simp only [Bool.or_eq_true, decide_eq_true_eq] at hxa
          rcases hxa with h | h <;> [right; left] <;> exact h
        · exact ih hPair.2 ha' hb'

omit [OpLean.Lang.HwFp] in
lemma smemStageOffset_bounds (spec : SmemTileSpec) {st : Nat} (hst : st < spec.stages)
    (hByte : spec.byteSize = spec.singleStageBytes * spec.stages) :
    spec.offsetBytes ≤ spec.stageOffset st ∧
    spec.stageOffset st + spec.singleStageBytes ≤ spec.offsetBytes + spec.byteSize := by
  simp only [SmemTileSpec.stageOffset, hByte]
  have hmul : st * spec.singleStageBytes + spec.singleStageBytes ≤ spec.singleStageBytes * spec.stages := by
    rw [← Nat.succ_mul]
    calc (st + 1) * spec.singleStageBytes ≤ spec.stages * spec.singleStageBytes :=
           Nat.mul_le_mul_right _ hst
      _ = spec.singleStageBytes * spec.stages := Nat.mul_comm _ _
  omega

omit [OpLean.Lang.HwFp] in
lemma smem_sameId_stage_disjoint (spec : SmemTileSpec) {st₁ st₂ : Nat} (hne : st₁ ≠ st₂) :
    spec.stageOffset st₁ + spec.singleStageBytes ≤ spec.stageOffset st₂ ∨
    spec.stageOffset st₂ + spec.singleStageBytes ≤ spec.stageOffset st₁ := by
  simp only [SmemTileSpec.stageOffset]
  rcases Nat.lt_or_gt_of_ne hne with h12 | h21
  · left
    have hmul : (st₁ + 1) * spec.singleStageBytes ≤ st₂ * spec.singleStageBytes :=
      Nat.mul_le_mul_right _ h12
    rw [Nat.succ_mul] at hmul
    omega
  · right
    have hmul : (st₂ + 1) * spec.singleStageBytes ≤ st₁ * spec.singleStageBytes :=
      Nat.mul_le_mul_right _ h21
    rw [Nat.succ_mul] at hmul
    omega

/-- Range spanned in LDS by an access `(id, st, isPack)` relative to `smems`. -/
def accessByteRange (smems : List SmemTileSpec) (NW : Nat) (id st : Nat) (isPack : Bool) : Nat × Nat :=
  let spec := lookupSmemTile smems id
  let off := spec.stageOffset st
  (off, off + (if isPack then 1024 * NW + 64 else spec.singleStageBytes))

omit [OpLean.Lang.HwFp] in
/-- Any two staging accesses in `s` with distinct `(smemId, stageIdx)` pairs span strictly
disjoint LDS byte intervals whenever `SmemLayoutSafe smems NW s = true`. -/
theorem smemLayoutSafe_distinct_tags_disjoint {smems : List SmemTileSpec} {NW : Nat} {s : HStmt}
    (hSafe : SmemLayoutSafe smems NW s = true)
    {id₁ st₁ : Nat} {w₁ p₁ : Bool} (hMem₁ : (id₁, st₁, w₁, p₁) ∈ s.smemOps)
    {id₂ st₂ : Nat} {w₂ p₂ : Bool} (hMem₂ : (id₂, st₂, w₂, p₂) ∈ s.smemOps)
    (hNe : (id₁, st₁) ≠ (id₂, st₂)) :
    (accessByteRange smems NW id₁ st₁ p₁).2 ≤ (accessByteRange smems NW id₂ st₂ p₂).1 ∨
    (accessByteRange smems NW id₂ st₂ p₂).2 ≤ (accessByteRange smems NW id₁ st₁ p₁).1 := by
  simp only [SmemLayoutSafe, Bool.and_eq_true, List.all_eq_true, List.any_eq_true,
    decide_eq_true_eq] at hSafe
  rcases hSafe with ⟨⟨⟨⟨_, hBnds⟩, hPair⟩, _⟩, hOps⟩
  have hOp1 := hOps (id₁, st₁, w₁, p₁) hMem₁
  have hOp2 := hOps (id₂, st₂, w₂, p₂) hMem₂
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', Bool.eq_false_iff,
    beq_iff_eq, decide_eq_true_eq] at hOp1 hOp2
  obtain ⟨⟨spec₁, hSpec1Mem, ⟨hId1, hSt1⟩, hPack1⟩, hOnly1⟩ := hOp1
  obtain ⟨⟨spec₂, hSpec2Mem, ⟨hId2, hSt2⟩, hPack2⟩, hOnly2⟩ := hOp2
  subst hId1; subst hId2
  have hLk1 : lookupSmemTile smems spec₁.id = spec₁ := lookupSmemTile_of_pairwise hPair hSpec1Mem
  have hLk2 : lookupSmemTile smems spec₂.id = spec₂ := lookupSmemTile_of_pairwise hPair hSpec2Mem
  have hBd1 := hBnds spec₁ hSpec1Mem
  have hBd2 := hBnds spec₂ hSpec2Mem
  simp only [smemSpecBoundsOk, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hBd1 hBd2
  by_cases hIds : spec₁.id = spec₂.id
  · have hStNe : st₁ ≠ st₂ := fun h => hNe (Prod.ext hIds h)
    by_cases hp1t : p₁ = true
    · subst hp1t
      rcases hOnly1 with h | h
      · exact False.elim (h rfl)
      · have hSame := (List.all_eq_true.mp h) (spec₂.id, st₂, w₂, p₂) hMem₂
        simp only [Bool.or_eq_true, Bool.not_eq_true', Bool.and_eq_true, Bool.eq_false_iff,
          beq_iff_eq] at hSame
        rcases hSame with hNeId | hEqSt
        · exact False.elim (hNeId (by simp [hIds]))
        · exact False.elim (hStNe hEqSt.1.symm)
    · have hp1f : p₁ = false := Bool.eq_false_iff.mpr hp1t
      by_cases hp2t : p₂ = true
      · subst hp2t
        rcases hOnly2 with h | h
        · exact False.elim (h rfl)
        · have hSame := (List.all_eq_true.mp h) (spec₁.id, st₁, w₁, p₁) hMem₁
          simp only [Bool.or_eq_true, Bool.not_eq_true', Bool.and_eq_true, Bool.eq_false_iff,
            beq_iff_eq] at hSame
          rcases hSame with hNeId | hEqSt
          · exact False.elim (hNeId (by simp [hIds]))
          · exact False.elim (hStNe hEqSt.1)
      · have hp2f : p₂ = false := Bool.eq_false_iff.mpr hp2t
        have hEqSpec : spec₁ = spec₂ := by rw [← hLk1, ← hLk2, hIds]
        subst hEqSpec
        simp only [accessByteRange, hLk1, hp1f, hp2f, Bool.false_eq_true, ↓reduceIte]
        exact smem_sameId_stage_disjoint spec₁ hStNe
  · have hSpan1 : spec₁.offsetBytes ≤ (accessByteRange smems NW spec₁.id st₁ p₁).1 ∧
        (accessByteRange smems NW spec₁.id st₁ p₁).2 ≤ spec₁.offsetBytes + spec₁.byteSize := by
      simp only [accessByteRange, hLk1]
      have hS1 := smemStageOffset_bounds spec₁ hSt1 hBd1.2
      by_cases hp1t : p₁ = true
      · simp only [hp1t, ↓reduceIte]
        rcases hPack1 with h | h; exact False.elim (h hp1t); exact ⟨hS1.1, h⟩
      · simp only [Bool.eq_false_iff.mpr hp1t, Bool.false_eq_true, ↓reduceIte]
        exact hS1
    have hSpan2 : spec₂.offsetBytes ≤ (accessByteRange smems NW spec₂.id st₂ p₂).1 ∧
        (accessByteRange smems NW spec₂.id st₂ p₂).2 ≤ spec₂.offsetBytes + spec₂.byteSize := by
      simp only [accessByteRange, hLk2]
      have hS2 := smemStageOffset_bounds spec₂ hSt2 hBd2.2
      by_cases hp2t : p₂ = true
      · simp only [hp2t, ↓reduceIte]
        rcases hPack2 with h | h; exact False.elim (h hp2t); exact ⟨hS2.1, h⟩
      · simp only [Bool.eq_false_iff.mpr hp2t, Bool.false_eq_true, ↓reduceIte]
        exact hS2
    rcases smemSpecsPairwise_disjoint hPair hSpec1Mem hSpec2Mem hIds with h12 | h21
    · left; omega
    · right; omega

omit [OpLean.Lang.HwFp] in
theorem smemLayoutSafe_stage_singleBytes {smems : List SmemTileSpec} {NW : Nat} {s : HStmt}
    (hSafe : SmemLayoutSafe smems NW s = true) {id st : Nat} {w p : Bool}
    (hMem : (id, st, w, p) ∈ s.smemOps) :
    0 < NW ∧ 512 * NW ≤ (lookupSmemTile smems id).singleStageBytes := by
  simp only [SmemLayoutSafe, Bool.and_eq_true, List.all_eq_true, List.any_eq_true,
    decide_eq_true_eq, beq_iff_eq] at hSafe
  rcases hSafe with ⟨⟨⟨⟨hNw, hBnds⟩, hPair⟩, _⟩, hOps⟩
  obtain ⟨⟨spec, hSpecMem, ⟨hId, _⟩, _⟩, _⟩ := hOps (id, st, w, p) hMem
  dsimp only at hId
  have hBd := hBnds spec hSpecMem
  simp only [smemSpecBoundsOk, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hBd
  rw [← hId, lookupSmemTile_of_pairwise hPair hSpecMem]
  exact ⟨hNw, hBd.1.2⟩

omit [OpLean.Lang.HwFp] in
theorem smemLayoutSafe_no_mixed_pack_same_tag {smems : List SmemTileSpec} {NW : Nat} {s : HStmt}
    (hSafe : SmemLayoutSafe smems NW s = true) {id st : Nat}
    (hPack : (id, st, true, true) ∈ s.smemOps) {p' : Bool} (hOther : (id, st, true, p') ∈ s.smemOps) :
    p' = true := by
  simp only [SmemLayoutSafe, Bool.and_eq_true, List.all_eq_true] at hSafe
  have hOp := (hSafe.2 (id, st, true, true) hPack).2
  simp only [Bool.or_eq_true, Bool.not_eq_true', Bool.eq_false_iff] at hOp
  rcases hOp with h | h
  · exact False.elim (h rfl)
  · have hSame := (List.all_eq_true.mp h) (id, st, true, p') hOther
    simp only [Bool.or_eq_true, Bool.not_eq_true', Bool.and_eq_true, Bool.eq_false_iff,
      beq_iff_eq] at hSame
    rcases hSame with hNe | hEq
    · exact False.elim (hNe (beq_self_eq_true id))
    · simpa using hEq.2

-- ===========================================================================
-- 3. `PairSub` Monotonicity & Fixpoint Stabilization (for Both SMEM & HBM)
-- ===========================================================================

def PairSub {α β : Type} (a b : List α × List β) : Prop :=
  (∀ x, x ∈ a.1 → x ∈ b.1) ∧ (∀ y, y ∈ a.2 → y ∈ b.2)

def PairEqv {α β : Type} (a b : List α × List β) : Prop :=
  PairSub a b ∧ PairSub b a

omit [OpLean.Lang.HwFp] in
theorem pairSub_refl {α β : Type} (a : List α × List β) : PairSub a a :=
  ⟨fun _ h => h, fun _ h => h⟩

omit [OpLean.Lang.HwFp] in
theorem pairSub_trans {α β : Type} {a b c : List α × List β}
    (h1 : PairSub a b) (h2 : PairSub b c) : PairSub a c :=
  ⟨fun x h => h2.1 x (h1.1 x h), fun y h => h2.2 y (h1.2 y h)⟩

omit [OpLean.Lang.HwFp] in
theorem pairEqv_trans {α β : Type} {a b c : List α × List β}
    (h1 : PairEqv a b) (h2 : PairEqv b c) : PairEqv a c :=
  ⟨pairSub_trans h1.1 h2.1, pairSub_trans h2.2 h1.2⟩

omit [OpLean.Lang.HwFp] in
theorem mem_addUnique {α : Type} [DecidableEq α] (t : α) (xs : List α) (x : α) :
    x ∈ (if xs.any (· == t) then xs else t :: xs) ↔ x = t ∨ x ∈ xs := by
  split
  · rename_i hAny
    rw [List.any_eq_true] at hAny
    obtain ⟨y, hy, hEq⟩ := hAny
    simp only [beq_iff_eq] at hEq; subst hEq
    constructor
    · intro hx; exact Or.inr hx
    · intro hx; rcases hx with rfl | hx <;> assumption
  · simp [List.mem_cons]

omit [OpLean.Lang.HwFp] in
theorem mem_mergeUnique {α : Type} [DecidableEq α] (xs ys : List α) (x : α) :
    x ∈ ys.foldl (fun acc t => if acc.any (· == t) then acc else t :: acc) xs ↔ x ∈ xs ∨ x ∈ ys := by
  induction ys generalizing xs with
  | nil => simp
  | cons y rest ih =>
      simp only [List.foldl_cons] at ih ⊢
      rw [ih _, mem_addUnique, List.mem_cons]
      tauto

omit [OpLean.Lang.HwFp] in
theorem mem_smemAddTag (t : Nat × Nat) (xs : List (Nat × Nat)) (x : Nat × Nat) :
    x ∈ smemAddTag t xs ↔ x = t ∨ x ∈ xs :=
  mem_addUnique t xs x

omit [OpLean.Lang.HwFp] in
theorem mem_smemMergeTags (xs ys : List (Nat × Nat)) (x : Nat × Nat) :
    x ∈ smemMergeTags xs ys ↔ x ∈ xs ∨ x ∈ ys :=
  mem_mergeUnique xs ys x

omit [OpLean.Lang.HwFp] in
theorem mem_hbmAddSig (t : HbmStoreSig) (xs : List HbmStoreSig) (x : HbmStoreSig) :
    x ∈ hbmAddSig t xs ↔ x = t ∨ x ∈ xs :=
  mem_addUnique t xs x

omit [OpLean.Lang.HwFp] in
theorem mem_hbmAddTid (t : Nat) (xs : List Nat) (x : Nat) :
    x ∈ hbmAddTid t xs ↔ x = t ∨ x ∈ xs :=
  mem_addUnique t xs x

omit [OpLean.Lang.HwFp] in
theorem mem_hbmMergeSigs (xs ys : List HbmStoreSig) (x : HbmStoreSig) :
    x ∈ hbmMergeSigs xs ys ↔ x ∈ xs ∨ x ∈ ys :=
  mem_mergeUnique xs ys x

omit [OpLean.Lang.HwFp] in
theorem mem_hbmMergeTids (xs ys : List Nat) (x : Nat) :
    x ∈ hbmMergeTids xs ys ↔ x ∈ xs ∨ x ∈ ys :=
  mem_mergeUnique xs ys x


def PairEvalSpec {α β : Type} (f : List α × List β → Option (List α × List β))
    (k : Bool) (kw : List α) (kr : List β) : Prop :=
  ∀ st r, f st = some r → PairEqv r (if k then st.1 ++ kw else kw, if k then st.2 ++ kr else kr)

omit [OpLean.Lang.HwFp] in
theorem pairEvalSpec_compose {α β : Type}
    {f g : List α × List β → Option (List α × List β)}
    {ka kb : Bool} {wa wb : List α} {ra rb : List β}
    (hf : PairEvalSpec f ka wa ra) (hg : PairEvalSpec g kb wb rb) :
    PairEvalSpec (fun st => (f st).bind g) (ka && kb)
      (if kb then wa ++ wb else wb) (if kb then ra ++ rb else rb) := by
  intro st r h
  simp only [Option.bind] at h
  cases h1 : f st with
  | none => rw [h1] at h; cases h
  | some rm =>
      rw [h1] at h
      have hA := hf st rm h1
      have hB := hg rm r h
      cases ka <;> cases kb <;> simp only [Bool.and_false, Bool.and_true] at hA hB ⊢ <;> simp only [Bool.false_eq_true, ↓reduceIte] at hA hB ⊢
      · exact hB
      · constructor <;> refine ⟨fun x hx => ?_, fun x hx => ?_⟩
        · have hx' := hB.1.1 x hx; rw [List.mem_append] at hx' ⊢
          rcases hx' with hm | hb'; exact Or.inl (hA.1.1 x hm); exact Or.inr hb'
        · have hx' := hB.1.2 x hx; rw [List.mem_append] at hx' ⊢
          rcases hx' with hm | hb'; exact Or.inl (hA.1.2 x hm); exact Or.inr hb'
        · apply hB.2.1; rw [List.mem_append] at hx ⊢
          rcases hx with ha' | hb'; exact Or.inl (hA.2.1 x ha'); exact Or.inr hb'
        · apply hB.2.2; rw [List.mem_append] at hx ⊢
          rcases hx with ha' | hb'; exact Or.inl (hA.2.2 x ha'); exact Or.inr hb'
      · exact hB
      · constructor <;> refine ⟨fun x hx => ?_, fun x hx => ?_⟩
        · have hx' := hB.1.1 x hx; rw [List.mem_append] at hx' ⊢
          rcases hx' with hm | hb'
          · have h2 := hA.1.1 x hm; rw [List.mem_append] at h2 ⊢; tauto
          · rw [List.mem_append]; exact Or.inr (Or.inr hb')
        · have hx' := hB.1.2 x hx; rw [List.mem_append] at hx' ⊢
          rcases hx' with hm | hb'
          · have h2 := hA.1.2 x hm; rw [List.mem_append] at h2 ⊢; tauto
          · rw [List.mem_append]; exact Or.inr (Or.inr hb')
        · apply hB.2.1; rw [List.mem_append] at hx ⊢
          rcases hx with hs | hw'
          · exact Or.inl (hA.2.1 x (by rw [List.mem_append]; exact Or.inl hs))
          · rw [List.mem_append] at hw'
            rcases hw' with hwa | hwb
            · exact Or.inl (hA.2.1 x (by rw [List.mem_append]; exact Or.inr hwa))
            · exact Or.inr hwb
        · apply hB.2.2; rw [List.mem_append] at hx ⊢
          rcases hx with hs | hr'
          · exact Or.inl (hA.2.2 x (by rw [List.mem_append]; exact Or.inl hs))
          · rw [List.mem_append] at hr'
            rcases hr' with hra | hrb
            · exact Or.inl (hA.2.2 x (by rw [List.mem_append]; exact Or.inr hra))
            · exact Or.inr hrb

omit [OpLean.Lang.HwFp] in
theorem pairEvalSpec_merge {α β : Type} [DecidableEq α] [DecidableEq β]
    {ft fe : List α × List β → Option (List α × List β)}
    {kt ke : Bool} {wt we : List α} {rt re : List β}
    (ht : PairEvalSpec ft kt wt rt) (he : PairEvalSpec fe ke we re) :
    PairEvalSpec (fun st => match ft st, fe st with
      | some a, some b =>
          some (b.1.foldl (fun acc x => if acc.any (· == x) then acc else x :: acc) a.1,
                b.2.foldl (fun acc x => if acc.any (· == x) then acc else x :: acc) a.2)
      | _, _ => none) (kt || ke) (wt ++ we) (rt ++ re) := by
  intro st r h
  dsimp only at h
  cases h1 : ft st with
  | none => rw [h1] at h; cases h
  | some a =>
      cases h2 : fe st with
      | none => rw [h1, h2] at h; cases h
      | some b =>
          rw [h1, h2] at h; cases h
          have hT := ht st a h1
          have hE := he st b h2
          cases kt <;> cases ke
          · simp only [Bool.or_false, Bool.false_eq_true, ↓reduceIte] at hT hE ⊢
            refine ⟨⟨fun x hx => ?_, fun x hx => ?_⟩, ⟨fun x hx => ?_, fun x hx => ?_⟩⟩
            · dsimp only at hx ⊢; rw [mem_mergeUnique] at hx; simp only [List.mem_append]
              rcases hx with hxa | hxb; exact Or.inl (hT.1.1 x hxa); exact Or.inr (hE.1.1 x hxb)
            · dsimp only at hx ⊢; rw [mem_mergeUnique] at hx; simp only [List.mem_append]
              rcases hx with hxa | hxb; exact Or.inl (hT.1.2 x hxa); exact Or.inr (hE.1.2 x hxb)
            · dsimp only at hx ⊢; rw [mem_mergeUnique]; simp only [List.mem_append] at hx
              rcases hx with hx1 | hx2; exact Or.inl (hT.2.1 x hx1); exact Or.inr (hE.2.1 x hx2)
            · dsimp only at hx ⊢; rw [mem_mergeUnique]; simp only [List.mem_append] at hx
              rcases hx with hx1 | hx2; exact Or.inl (hT.2.2 x hx1); exact Or.inr (hE.2.2 x hx2)
          · simp only [Bool.or_true, Bool.false_eq_true, ↓reduceIte] at hT hE ⊢
            refine ⟨⟨fun x hx => ?_, fun x hx => ?_⟩, ⟨fun x hx => ?_, fun x hx => ?_⟩⟩
            · dsimp only at hx ⊢; rw [mem_mergeUnique] at hx; simp only [List.mem_append]
              rcases hx with hxa | hxb
              · exact Or.inr (Or.inl (hT.1.1 x hxa))
              · have := hE.1.1 x hxb; simp only [List.mem_append] at this
                rcases this with hs | hw; exact Or.inl hs; exact Or.inr (Or.inr hw)
            · dsimp only at hx ⊢; rw [mem_mergeUnique] at hx; simp only [List.mem_append]
              rcases hx with hxa | hxb
              · exact Or.inr (Or.inl (hT.1.2 x hxa))
              · have := hE.1.2 x hxb; simp only [List.mem_append] at this
                rcases this with hs | hr; exact Or.inl hs; exact Or.inr (Or.inr hr)
            · dsimp only at hx ⊢; rw [mem_mergeUnique]; simp only [List.mem_append] at hx
              rcases hx with hs | hwe
              · exact Or.inr (hE.2.1 x (List.mem_append_left _ hs))
              · rcases hwe with hw | he'
                · exact Or.inl (hT.2.1 x hw)
                · exact Or.inr (hE.2.1 x (List.mem_append_right _ he'))
            · dsimp only at hx ⊢; rw [mem_mergeUnique]; simp only [List.mem_append] at hx
              rcases hx with hs | hre
              · exact Or.inr (hE.2.2 x (List.mem_append_left _ hs))
              · rcases hre with hr | he'
                · exact Or.inl (hT.2.2 x hr)
                · exact Or.inr (hE.2.2 x (List.mem_append_right _ he'))
          · simp only [Bool.or_false, ↓reduceIte] at hT hE ⊢
            refine ⟨⟨fun x hx => ?_, fun x hx => ?_⟩, ⟨fun x hx => ?_, fun x hx => ?_⟩⟩
            · dsimp only at hx ⊢; rw [mem_mergeUnique] at hx; simp only [List.mem_append]
              rcases hx with hxa | hxb
              · have := hT.1.1 x hxa; simp only [List.mem_append] at this
                rcases this with hs | hw; exact Or.inl hs; exact Or.inr (Or.inl hw)
              · exact Or.inr (Or.inr (hE.1.1 x hxb))
            · dsimp only at hx ⊢; rw [mem_mergeUnique] at hx; simp only [List.mem_append]
              rcases hx with hxa | hxb
              · have := hT.1.2 x hxa; simp only [List.mem_append] at this
                rcases this with hs | hr; exact Or.inl hs; exact Or.inr (Or.inl hr)
              · exact Or.inr (Or.inr (hE.1.2 x hxb))
            · dsimp only at hx ⊢; rw [mem_mergeUnique]; simp only [List.mem_append] at hx
              rcases hx with hs | hwe
              · exact Or.inl (hT.2.1 x (List.mem_append_left _ hs))
              · rcases hwe with hw | he'
                · exact Or.inl (hT.2.1 x (List.mem_append_right _ hw))
                · exact Or.inr (hE.2.1 x he')
            · dsimp only at hx ⊢; rw [mem_mergeUnique]; simp only [List.mem_append] at hx
              rcases hx with hs | hre
              · exact Or.inl (hT.2.2 x (List.mem_append_left _ hs))
              · rcases hre with hr | he'
                · exact Or.inl (hT.2.2 x (List.mem_append_right _ hr))
                · exact Or.inr (hE.2.2 x he')
          · simp only [Bool.or_true, ↓reduceIte] at hT hE ⊢
            refine ⟨⟨fun x hx => ?_, fun x hx => ?_⟩, ⟨fun x hx => ?_, fun x hx => ?_⟩⟩
            · dsimp only at hx ⊢; rw [mem_mergeUnique] at hx; simp only [List.mem_append]
              rcases hx with hxa | hxb
              · have := hT.1.1 x hxa; simp only [List.mem_append] at this
                rcases this with hs | hw; exact Or.inl hs; exact Or.inr (Or.inl hw)
              · have := hE.1.1 x hxb; simp only [List.mem_append] at this
                rcases this with hs | hw; exact Or.inl hs; exact Or.inr (Or.inr hw)
            · dsimp only at hx ⊢; rw [mem_mergeUnique] at hx; simp only [List.mem_append]
              rcases hx with hxa | hxb
              · have := hT.1.2 x hxa; simp only [List.mem_append] at this
                rcases this with hs | hr; exact Or.inl hs; exact Or.inr (Or.inl hr)
              · have := hE.1.2 x hxb; simp only [List.mem_append] at this
                rcases this with hs | hr; exact Or.inl hs; exact Or.inr (Or.inr hr)
            · dsimp only at hx ⊢; rw [mem_mergeUnique]; simp only [List.mem_append] at hx
              rcases hx with hs | hwe
              · exact Or.inl (hT.2.1 x (List.mem_append_left _ hs))
              · rcases hwe with hw | he'
                · exact Or.inl (hT.2.1 x (List.mem_append_right _ hw))
                · exact Or.inr (hE.2.1 x (List.mem_append_right _ he'))
            · dsimp only at hx ⊢; rw [mem_mergeUnique]; simp only [List.mem_append] at hx
              rcases hx with hs | hre
              · exact Or.inl (hT.2.2 x (List.mem_append_left _ hs))
              · rcases hre with hr | he'
                · exact Or.inl (hT.2.2 x (List.mem_append_right _ hr))
                · exact Or.inr (hE.2.2 x (List.mem_append_right _ he'))

omit [OpLean.Lang.HwFp] in
theorem checkBarrierEpoch_mono {s : HStmt} :
    ∀ {stA stB stB' : SmemEpochState},
      PairSub stA stB → HStmt.checkBarrierEpoch stB s = some stB' →
      ∃ stA', HStmt.checkBarrierEpoch stA s = some stA' ∧ PairSub stA' stB' := by
  induction s
  case syncThreads =>
      intro _ _ _ _ h; cases h; exact ⟨([], []), rfl, pairSub_refl _⟩
  case stageToSmem id _ stageIdx _ =>
      intro stA stB _ hSub h
      simp only [HStmt.checkBarrierEpoch] at h ⊢
      split at h
      · cases h
      · rename_i hNotB; cases h
        have hNotA : smemTagIn (id, stageIdx) stA.2 = false := by
          by_contra hT; simp only [Bool.not_eq_false] at hT
          rw [smemTagIn, List.any_eq_true] at hT
          obtain ⟨y, hy, hyEq⟩ := hT; have hyEq' := beq_iff_eq.mp hyEq; subst y
          have hTrueB : smemTagIn (id, stageIdx) stB.2 = true := by
            rw [smemTagIn, List.any_eq_true]; exact ⟨_, hSub.2 _ hy, by simp⟩
          exact absurd hTrueB hNotB
        rw [hNotA]; refine ⟨(smemAddTag (id, stageIdx) stA.1, stA.2), rfl, ?_, hSub.2⟩
        intro t ht; rw [mem_smemAddTag] at ht ⊢; rcases ht with rfl | ht; exact Or.inl rfl; exact Or.inr (hSub.1 t ht)
  case tilePackBf16ToSmem id _ stageIdx =>
      intro stA stB _ hSub h
      simp only [HStmt.checkBarrierEpoch] at h ⊢
      split at h
      · cases h
      · rename_i hNotB; cases h
        have hNotA : smemTagIn (id, stageIdx) stA.2 = false := by
          by_contra hT; simp only [Bool.not_eq_false] at hT
          rw [smemTagIn, List.any_eq_true] at hT
          obtain ⟨y, hy, hyEq⟩ := hT; have hyEq' := beq_iff_eq.mp hyEq; subst y
          have hTrueB : smemTagIn (id, stageIdx) stB.2 = true := by
            rw [smemTagIn, List.any_eq_true]; exact ⟨_, hSub.2 _ hy, by simp⟩
          exact absurd hTrueB hNotB
        rw [hNotA]; refine ⟨(smemAddTag (id, stageIdx) stA.1, stA.2), rfl, ?_, hSub.2⟩
        intro t ht; rw [mem_smemAddTag] at ht ⊢; rcases ht with rfl | ht; exact Or.inl rfl; exact Or.inr (hSub.1 t ht)
  case loadFromSmem _ id stageIdx _ _ =>
      intro stA stB _ hSub h
      simp only [HStmt.checkBarrierEpoch] at h ⊢
      split at h
      · cases h
      · rename_i hNotB; cases h
        have hNotA : smemTagIn (id, stageIdx) stA.1 = false := by
          by_contra hT; simp only [Bool.not_eq_false] at hT
          rw [smemTagIn, List.any_eq_true] at hT
          obtain ⟨y, hy, hyEq⟩ := hT; have hyEq' := beq_iff_eq.mp hyEq; subst y
          have hTrueB : smemTagIn (id, stageIdx) stB.1 = true := by
            rw [smemTagIn, List.any_eq_true]; exact ⟨_, hSub.1 _ hy, by simp⟩
          exact absurd hTrueB hNotB
        rw [hNotA]; refine ⟨(stA.1, smemAddTag (id, stageIdx) stA.2), rfl, hSub.1, ?_⟩
        intro t ht; rw [mem_smemAddTag] at ht ⊢; rcases ht with rfl | ht; exact Or.inl rfl; exact Or.inr (hSub.2 t ht)
  case seq a b iha ihb =>
      intro stA stB _ hSub h
      simp only [HStmt.checkBarrierEpoch] at h ⊢
      cases hb1 : HStmt.checkBarrierEpoch stB a with
      | none => simp [hb1] at h
      | some stBm =>
          simp only [hb1] at h
          obtain ⟨stAm, haA, hSubM⟩ := iha hSub hb1
          obtain ⟨stA', hbA, hSubF⟩ := ihb hSubM h
          exact ⟨stA', by simp [haA, hbA], hSubF⟩
  case parGrid _ _ _ b ih => exact ih
  case condBranch _ _ t e iht ihe =>
      intro stA stB _ hSub h
      simp only [HStmt.checkBarrierEpoch] at h ⊢
      cases htB : HStmt.checkBarrierEpoch stB t with
      | none => simp [htB] at h
      | some stBT =>
          cases heB : HStmt.checkBarrierEpoch stB e with
          | none => simp [htB, heB] at h
          | some stBE =>
              simp only [htB, heB] at h; cases h
              obtain ⟨stAT, htA, hSubT⟩ := iht hSub htB
              obtain ⟨stAE, heA, hSubE⟩ := ihe hSub heB
              refine ⟨(smemMergeTags stAT.1 stAE.1, smemMergeTags stAT.2 stAE.2), by simp [htA, heA], ?_, ?_⟩
              · intro x hx; rw [mem_smemMergeTags] at hx ⊢
                rcases hx with hx | hx; exact Or.inl (hSubT.1 x hx); exact Or.inr (hSubE.1 x hx)
              · intro x hx; rw [mem_smemMergeTags] at hx ⊢
                rcases hx with hx | hx; exact Or.inl (hSubT.2 x hx); exact Or.inr (hSubE.2 x hx)
  case forLoop _ _ _ b ih =>
      intro stA stB _ hSub h
      simp only [HStmt.checkBarrierEpoch] at h ⊢
      cases hb1 : HStmt.checkBarrierEpoch stB b with
      | none => simp [hb1] at h
      | some st1B =>
          simp only [hb1] at h
          cases hb2 : HStmt.checkBarrierEpoch st1B b with
          | none => simp [hb2] at h
          | some _ =>
              simp only [hb2] at h; cases h
              obtain ⟨st1A, ha1, hSub1⟩ := ih hSub hb1
              obtain ⟨st2A, ha2, hSub2⟩ := ih hSub1 hb2
              refine ⟨(smemMergeTags stA.1 st2A.1, smemMergeTags stA.2 st2A.2), by simp [ha1, ha2], ?_, ?_⟩
              · intro x hx; rw [mem_smemMergeTags] at hx ⊢
                rcases hx with hx | hx; exact Or.inl (hSub.1 x hx); exact Or.inr (hSub2.1 x hx)
              · intro x hx; rw [mem_smemMergeTags] at hx ⊢
                rcases hx with hx | hx; exact Or.inl (hSub.2 x hx); exact Or.inr (hSub2.2 x hx)
  case pipelinedLoop _ _ _ p s0 s1 ep ihp ih0 ih1 ihe =>
      intro stA stB _ hSub h
      simp only [HStmt.checkBarrierEpoch] at h ⊢
      cases hpB : HStmt.checkBarrierEpoch stB p with
      | none => simp [hpB] at h
      | some stPB =>
          simp only [hpB] at h
          cases h0aB : HStmt.checkBarrierEpoch stPB s0 with
          | none => simp [h0aB] at h
          | some st0aB =>
              simp only [h0aB] at h
              cases h1aB : HStmt.checkBarrierEpoch st0aB s1 with
              | none => simp [h1aB] at h
              | some st1aB =>
                  simp only [h1aB] at h
                  cases h0bB : HStmt.checkBarrierEpoch st1aB s0 with
                  | none => simp [h0bB] at h
                  | some st0bB =>
                      simp only [h0bB] at h
                      cases h1bB : HStmt.checkBarrierEpoch st0bB s1 with
                      | none => simp [h1bB] at h
                      | some st1bB =>
                          simp only [h1bB] at h
                          cases he0B : HStmt.checkBarrierEpoch stPB ep with
                          | none => simp [he0B] at h
                          | some stE0B =>
                              cases he1B : HStmt.checkBarrierEpoch st1bB ep with
                              | none => simp [he0B, he1B] at h
                              | some stE1B =>
                                  simp only [he0B, he1B] at h; cases h
                                  obtain ⟨stPA, hpA, hSubP⟩ := ihp hSub hpB
                                  obtain ⟨st0aA, h0aA, hSub0a⟩ := ih0 hSubP h0aB
                                  obtain ⟨st1aA, h1aA, hSub1a⟩ := ih1 hSub0a h1aB
                                  obtain ⟨st0bA, h0bA, hSub0b⟩ := ih0 hSub1a h0bB
                                  obtain ⟨st1bA, h1bA, hSub1b⟩ := ih1 hSub0b h1bB
                                  obtain ⟨stE0A, he0A, hSubE0⟩ := ihe hSubP he0B
                                  obtain ⟨stE1A, he1A, hSubE1⟩ := ihe hSub1b he1B
                                  refine ⟨(smemMergeTags stE0A.1 stE1A.1, smemMergeTags stE0A.2 stE1A.2),
                                    by simp [hpA, h0aA, h1aA, h0bA, h1bA, he0A, he1A], ?_, ?_⟩
                                  · intro x hx; rw [mem_smemMergeTags] at hx ⊢
                                    rcases hx with hx | hx; exact Or.inl (hSubE0.1 x hx); exact Or.inr (hSubE1.1 x hx)
                                  · intro x hx; rw [mem_smemMergeTags] at hx ⊢
                                    rcases hx with hx | hx; exact Or.inl (hSubE0.2 x hx); exact Or.inr (hSubE1.2 x hx)
  all_goals
    intro stA _ _ hSub h; cases h; exact ⟨stA, rfl, hSub⟩

omit [OpLean.Lang.HwFp] in
theorem checkSameEpochHbm_mono {s : HStmt} :
    ∀ {stA stB stB' : HbmEpochState},
      PairSub stA stB → HStmt.checkSameEpochHbm stB s = some stB' →
      ∃ stA', HStmt.checkSameEpochHbm stA s = some stA' ∧ PairSub stA' stB' := by
  induction s
  case syncThreads =>
      intro _ _ _ _ h; cases h; exact ⟨([], []), rfl, pairSub_refl _⟩
  case loadMatrixTile _ tid _ _ _ _ _ _ _ _ _ =>
      intro stA stB _ hSub h
      simp only [HStmt.checkSameEpochHbm] at h ⊢
      split at h
      · cases h
      · rename_i hNotB; cases h
        have hNotA : stA.1.any (·.1 == tid) = false := by
          by_contra hT; simp only [Bool.not_eq_false] at hT
          rw [List.any_eq_true] at hT
          obtain ⟨y, hy, hyEq⟩ := hT
          have hTrueB : stB.1.any (·.1 == tid) = true := by
            rw [List.any_eq_true]; exact ⟨y, hSub.1 y hy, hyEq⟩
          exact absurd hTrueB hNotB
        rw [hNotA]; refine ⟨(stA.1, hbmAddTid tid stA.2), rfl, hSub.1, ?_⟩
        intro t ht; rw [mem_hbmAddTid] at ht ⊢; rcases ht with rfl | ht; exact Or.inl rfl; exact Or.inr (hSub.2 t ht)
  case storeMatrixTile _ tid ldParamId _ _ _ lay =>
      intro stA stB _ hSub h
      simp only [HStmt.checkSameEpochHbm] at h ⊢
      split at h
      · cases h
      · rename_i hNotB; cases h
        have hLayOk' : storeLayoutCanonical lay = true := by
          by_contra hF; simp [Bool.eq_false_iff.mpr hF] at hNotB
        have hCompatB' : stB.1.all (fun s => !(s.1 == tid) || s == storeSigOf tid ldParamId lay) = true := by
          by_contra hF; simp [Bool.eq_false_iff.mpr hF] at hNotB
        have hCompatA : stA.1.all (fun s => !(s.1 == tid) || s == storeSigOf tid ldParamId lay) = true := by
          rw [List.all_eq_true] at hCompatB' ⊢
          intro s hs; exact hCompatB' s (hSub.1 s hs)
        have hNotRsB : hbmTidIn tid stB.2 = false := by
          by_contra hF; simp [hF] at hNotB
        have hNotRsA : hbmTidIn tid stA.2 = false := by
          by_contra hT; simp only [Bool.not_eq_false] at hT
          rw [hbmTidIn, List.any_eq_true] at hT
          obtain ⟨y, hy, hyEq⟩ := hT; have hyEq' := beq_iff_eq.mp hyEq; subst y
          have : hbmTidIn tid stB.2 = true := by
            rw [hbmTidIn, List.any_eq_true]; exact ⟨_, hSub.2 _ hy, by simp⟩
          simp_all
        simp only [hLayOk', hCompatA, hNotRsA, Bool.not_true, Bool.not_false, Bool.or_self,
          ↓reduceIte]
        refine ⟨(hbmAddSig (storeSigOf tid ldParamId lay) stA.1, stA.2), rfl, ?_, hSub.2⟩
        intro x hx; rw [mem_hbmAddSig] at hx ⊢; rcases hx with rfl | hx; exact Or.inl rfl; exact Or.inr (hSub.1 x hx)
  case seq a b iha ihb =>
      intro stA stB _ hSub h
      simp only [HStmt.checkSameEpochHbm] at h ⊢
      cases hb1 : HStmt.checkSameEpochHbm stB a with
      | none => simp [hb1] at h
      | some stBm =>
          simp only [hb1] at h
          obtain ⟨stAm, haA, hSubM⟩ := iha hSub hb1
          obtain ⟨stA', hbA, hSubF⟩ := ihb hSubM h
          exact ⟨stA', by simp [haA, hbA], hSubF⟩
  case parGrid _ _ _ b ih => exact ih
  case condBranch _ _ t e iht ihe =>
      intro stA stB _ hSub h
      simp only [HStmt.checkSameEpochHbm] at h ⊢
      cases htB : HStmt.checkSameEpochHbm stB t with
      | none => simp [htB] at h
      | some stBT =>
          cases heB : HStmt.checkSameEpochHbm stB e with
          | none => simp [htB, heB] at h
          | some stBE =>
              simp only [htB, heB] at h; cases h
              obtain ⟨stAT, htA, hSubT⟩ := iht hSub htB
              obtain ⟨stAE, heA, hSubE⟩ := ihe hSub heB
              refine ⟨(hbmMergeSigs stAT.1 stAE.1, hbmMergeTids stAT.2 stAE.2), by simp [htA, heA], ?_, ?_⟩
              · intro x hx; rw [mem_hbmMergeSigs] at hx ⊢
                rcases hx with hx | hx; exact Or.inl (hSubT.1 x hx); exact Or.inr (hSubE.1 x hx)
              · intro x hx; rw [mem_hbmMergeTids] at hx ⊢
                rcases hx with hx | hx; exact Or.inl (hSubT.2 x hx); exact Or.inr (hSubE.2 x hx)
  case forLoop _ _ _ b ih =>
      intro stA stB _ hSub h
      simp only [HStmt.checkSameEpochHbm] at h ⊢
      cases hb1 : HStmt.checkSameEpochHbm stB b with
      | none => simp [hb1] at h
      | some st1B =>
          simp only [hb1] at h
          cases hb2 : HStmt.checkSameEpochHbm st1B b with
          | none => simp [hb2] at h
          | some _ =>
              simp only [hb2] at h; cases h
              obtain ⟨st1A, ha1, hSub1⟩ := ih hSub hb1
              obtain ⟨st2A, ha2, hSub2⟩ := ih hSub1 hb2
              refine ⟨(hbmMergeSigs stA.1 st2A.1, hbmMergeTids stA.2 st2A.2), by simp [ha1, ha2], ?_, ?_⟩
              · intro x hx; rw [mem_hbmMergeSigs] at hx ⊢
                rcases hx with hx | hx; exact Or.inl (hSub.1 x hx); exact Or.inr (hSub2.1 x hx)
              · intro x hx; rw [mem_hbmMergeTids] at hx ⊢
                rcases hx with hx | hx; exact Or.inl (hSub.2 x hx); exact Or.inr (hSub2.2 x hx)
  case pipelinedLoop _ _ _ p s0 s1 ep ihp ih0 ih1 ihe =>
      intro stA stB _ hSub h
      simp only [HStmt.checkSameEpochHbm] at h ⊢
      cases hpB : HStmt.checkSameEpochHbm stB p with
      | none => simp [hpB] at h
      | some stPB =>
          simp only [hpB] at h
          cases h0aB : HStmt.checkSameEpochHbm stPB s0 with
          | none => simp [h0aB] at h
          | some st0aB =>
              simp only [h0aB] at h
              cases h1aB : HStmt.checkSameEpochHbm st0aB s1 with
              | none => simp [h1aB] at h
              | some st1aB =>
                  simp only [h1aB] at h
                  cases h0bB : HStmt.checkSameEpochHbm st1aB s0 with
                  | none => simp [h0bB] at h
                  | some st0bB =>
                      simp only [h0bB] at h
                      cases h1bB : HStmt.checkSameEpochHbm st0bB s1 with
                      | none => simp [h1bB] at h
                      | some st1bB =>
                          simp only [h1bB] at h
                          cases he0B : HStmt.checkSameEpochHbm stPB ep with
                          | none => simp [he0B] at h
                          | some stE0B =>
                              cases he1B : HStmt.checkSameEpochHbm st1bB ep with
                              | none => simp [he0B, he1B] at h
                              | some stE1B =>
                                  simp only [he0B, he1B] at h; cases h
                                  obtain ⟨stPA, hpA, hSubP⟩ := ihp hSub hpB
                                  obtain ⟨st0aA, h0aA, hSub0a⟩ := ih0 hSubP h0aB
                                  obtain ⟨st1aA, h1aA, hSub1a⟩ := ih1 hSub0a h1aB
                                  obtain ⟨st0bA, h0bA, hSub0b⟩ := ih0 hSub1a h0bB
                                  obtain ⟨st1bA, h1bA, hSub1b⟩ := ih1 hSub0b h1bB
                                  obtain ⟨stE0A, he0A, hSubE0⟩ := ihe hSubP he0B
                                  obtain ⟨stE1A, he1A, hSubE1⟩ := ihe hSub1b he1B
                                  refine ⟨(hbmMergeSigs stE0A.1 stE1A.1, hbmMergeTids stE0A.2 stE1A.2),
                                    by simp [hpA, h0aA, h1aA, h0bA, h1bA, he0A, he1A], ?_, ?_⟩
                                  · intro x hx; rw [mem_hbmMergeSigs] at hx ⊢
                                    rcases hx with hx | hx; exact Or.inl (hSubE0.1 x hx); exact Or.inr (hSubE1.1 x hx)
                                  · intro x hx; rw [mem_hbmMergeTids] at hx ⊢
                                    rcases hx with hx | hx; exact Or.inl (hSubE0.2 x hx); exact Or.inr (hSubE1.2 x hx)
  all_goals
    intro stA _ _ hSub h; cases h; exact ⟨stA, rfl, hSub⟩
omit [OpLean.Lang.HwFp] in
theorem checkBarrierEpoch_affine (s : HStmt) :
    ∃ (k : Bool) (kw kr : List (Nat × Nat)),
      PairEvalSpec (fun st => HStmt.checkBarrierEpoch st s) k kw kr := by
  induction s
  case syncThreads =>
      refine ⟨false, [], [], fun _ _ h => ?_⟩
      cases h; exact ⟨pairSub_refl _, pairSub_refl _⟩
  case stageToSmem id _ stageIdx _ =>
      refine ⟨true, [(id, stageIdx)], [], fun _ _ h => ?_⟩
      simp only [HStmt.checkBarrierEpoch] at h
      split at h
      · cases h
      · cases h
        constructor <;> refine ⟨fun x hx => ?_, fun x hx => ?_⟩
        · dsimp only at hx ⊢; simp only [↓reduceIte, mem_smemAddTag, List.mem_append, List.mem_singleton] at hx ⊢; tauto
        · dsimp only at hx ⊢; simp only [↓reduceIte] at hx ⊢; simpa using hx
        · dsimp only at hx ⊢; simp only [↓reduceIte, mem_smemAddTag, List.mem_append, List.mem_singleton] at hx ⊢; tauto
        · dsimp only at hx ⊢; simp only [↓reduceIte] at hx ⊢; simpa using hx
  case tilePackBf16ToSmem id _ stageIdx =>
      refine ⟨true, [(id, stageIdx)], [], fun _ _ h => ?_⟩
      simp only [HStmt.checkBarrierEpoch] at h
      split at h
      · cases h
      · cases h
        constructor <;> refine ⟨fun x hx => ?_, fun x hx => ?_⟩
        · dsimp only at hx ⊢; simp only [↓reduceIte, mem_smemAddTag, List.mem_append, List.mem_singleton] at hx ⊢; tauto
        · dsimp only at hx ⊢; simp only [↓reduceIte] at hx ⊢; simpa using hx
        · dsimp only at hx ⊢; simp only [↓reduceIte, mem_smemAddTag, List.mem_append, List.mem_singleton] at hx ⊢; tauto
        · dsimp only at hx ⊢; simp only [↓reduceIte] at hx ⊢; simpa using hx
  case loadFromSmem _ id stageIdx _ _ =>
      refine ⟨true, [], [(id, stageIdx)], fun _ _ h => ?_⟩
      simp only [HStmt.checkBarrierEpoch] at h
      split at h
      · cases h
      · cases h
        constructor <;> refine ⟨fun x hx => ?_, fun x hx => ?_⟩
        · dsimp only at hx ⊢; simp only [↓reduceIte] at hx ⊢; simpa using hx
        · dsimp only at hx ⊢; simp only [↓reduceIte, mem_smemAddTag, List.mem_append, List.mem_singleton] at hx ⊢; tauto
        · dsimp only at hx ⊢; simp only [↓reduceIte] at hx ⊢; simpa using hx
        · dsimp only at hx ⊢; simp only [↓reduceIte, mem_smemAddTag, List.mem_append, List.mem_singleton] at hx ⊢; tauto
  case seq a b iha ihb =>
      obtain ⟨ka, wa, ra, ha⟩ := iha
      obtain ⟨kb, wb, rb, hb⟩ := ihb
      refine ⟨ka && kb, if kb then wa ++ wb else wb, if kb then ra ++ rb else rb, fun st r h => ?_⟩
      simp only [HStmt.checkBarrierEpoch] at h
      exact pairEvalSpec_compose ha hb st r (by cases h1 : HStmt.checkBarrierEpoch st a <;> simp_all [Option.bind])
  case parGrid _ _ _ b ih => exact ih
  case condBranch _ _ t e iht ihe =>
      obtain ⟨kt, wt, rt, ht⟩ := iht
      obtain ⟨ke, we, re, he⟩ := ihe
      refine ⟨kt || ke, wt ++ we, rt ++ re, fun st r h => ?_⟩
      simp only [HStmt.checkBarrierEpoch] at h
      cases htB : HStmt.checkBarrierEpoch st t <;> cases heB : HStmt.checkBarrierEpoch st e <;> simp [htB, heB] at h
      cases h
      exact pairEvalSpec_merge ht he st _ (by simp [htB, heB, smemMergeTags, smemAddTag, smemTagIn])
  case forLoop _ _ _ b ih =>
      obtain ⟨kb, wb, rb, hb⟩ := ih
      have hStep2 := pairEvalSpec_compose hb hb
      refine ⟨true, if kb then wb ++ wb else wb, if kb then rb ++ rb else rb, fun st r h => ?_⟩
      simp only [HStmt.checkBarrierEpoch] at h
      cases hx : HStmt.checkBarrierEpoch st b with
      | none => simp [hx] at h
      | some st1 =>
          simp only [hx] at h
          cases hy : HStmt.checkBarrierEpoch st1 b with
          | none => simp [hy] at h
          | some st2 =>
              simp only [hy] at h; cases h
              have hEq2 := hStep2 st st2 (by dsimp only [Option.bind]; simp [hx, hy])
              cases kb <;> simp only [Bool.and_self, Bool.false_eq_true, ↓reduceIte] at hEq2 ⊢
              · constructor <;> refine ⟨fun x hmem => ?_, fun x hmem => ?_⟩
                · try dsimp only at hmem ⊢
                  rw [mem_smemMergeTags] at hmem; simp only [List.mem_append]
                  rcases hmem with hs | h2; exact Or.inl hs; exact Or.inr (hEq2.1.1 x h2)
                · try dsimp only at hmem ⊢
                  rw [mem_smemMergeTags] at hmem; simp only [List.mem_append]
                  rcases hmem with hs | h2; exact Or.inl hs; exact Or.inr (hEq2.1.2 x h2)
                · try dsimp only at hmem ⊢
                  rw [mem_smemMergeTags]; simp only [List.mem_append] at hmem
                  rcases hmem with hs | hw; exact Or.inl hs; exact Or.inr (hEq2.2.1 x hw)
                · try dsimp only at hmem ⊢
                  rw [mem_smemMergeTags]; simp only [List.mem_append] at hmem
                  rcases hmem with hs | hr; exact Or.inl hs; exact Or.inr (hEq2.2.2 x hr)
              · constructor <;> refine ⟨fun x hmem => ?_, fun x hmem => ?_⟩
                · try dsimp only at hmem ⊢
                  rw [mem_smemMergeTags] at hmem; simp only [List.mem_append]
                  rcases hmem with hs | h2; exact Or.inl hs
                  have := hEq2.1.1 x h2; simp only [List.mem_append] at this; exact this
                · try dsimp only at hmem ⊢
                  rw [mem_smemMergeTags] at hmem; simp only [List.mem_append]
                  rcases hmem with hs | h2; exact Or.inl hs
                  have := hEq2.1.2 x h2; simp only [List.mem_append] at this; exact this
                · try dsimp only at hmem ⊢
                  rw [mem_smemMergeTags]; simp only [List.mem_append] at hmem
                  rcases hmem with hs | hw; exact Or.inl hs
                  right; exact hEq2.2.1 x (by simp only [List.mem_append]; exact Or.inr hw)
                · try dsimp only at hmem ⊢
                  rw [mem_smemMergeTags]; simp only [List.mem_append] at hmem
                  rcases hmem with hs | hr; exact Or.inl hs
                  right; exact hEq2.2.2 x (by simp only [List.mem_append]; exact Or.inr hr)
  case pipelinedLoop _ _ _ p s0 s1 ep ihp ih0 ih1 ihe =>
      obtain ⟨kp, wp, rp, hp⟩ := ihp
      obtain ⟨k0, w0, r0, h0⟩ := ih0
      obtain ⟨k1, w1, r1, h1⟩ := ih1
      obtain ⟨ke, we, re, hep⟩ := ihe
      have h01 := pairEvalSpec_compose h0 h1
      have h012 := pairEvalSpec_compose h01 h01
      have h012e := pairEvalSpec_compose h012 hep
      have hp0 := pairEvalSpec_compose hp hep
      have hp1 := pairEvalSpec_compose hp h012e
      have hM := pairEvalSpec_merge hp0 hp1
      refine ⟨_, _, _, fun st r h => hM st r ?_⟩
      simp only [HStmt.checkBarrierEpoch] at h
      cases hpB : HStmt.checkBarrierEpoch st p with
      | none => simp [hpB] at h
      | some stP =>
          cases h0aB : HStmt.checkBarrierEpoch stP s0 with
          | none => simp [hpB, h0aB] at h
          | some st0a =>
              cases h1aB : HStmt.checkBarrierEpoch st0a s1 with
              | none => simp [hpB, h0aB, h1aB] at h
              | some st1a =>
                  cases h0bB : HStmt.checkBarrierEpoch st1a s0 with
                  | none => simp [hpB, h0aB, h1aB, h0bB] at h
                  | some st0b =>
                      cases h1bB : HStmt.checkBarrierEpoch st0b s1 with
                      | none => simp [hpB, h0aB, h1aB, h0bB, h1bB] at h
                      | some st1b =>
                          cases he0B : HStmt.checkBarrierEpoch stP ep with
                          | none => simp [hpB, h0aB, h1aB, h0bB, h1bB, he0B] at h
                          | some stE0 =>
                              cases he1B : HStmt.checkBarrierEpoch st1b ep with
                              | none => simp [hpB, h0aB, h1aB, h0bB, h1bB, he0B, he1B] at h
                              | some stE1 =>
                                  simp [hpB, h0aB, h1aB, h0bB, h1bB, he0B, he1B] at h
                                  cases h
                                  simp [Option.bind, hpB, h0aB, h1aB, h0bB, h1bB, he0B, he1B,
                                    smemMergeTags, smemAddTag, smemTagIn]
  all_goals
    refine ⟨true, [], [], fun _ _ h => ?_⟩
    cases h
    exact ⟨⟨fun _ hx => by simpa using hx, fun _ hx => by simpa using hx⟩,
           ⟨fun _ hx => by simpa using hx, fun _ hx => by simpa using hx⟩⟩

omit [OpLean.Lang.HwFp] in
theorem checkSameEpochHbm_affine (s : HStmt) :
    ∃ (k : Bool) (kw : List HbmStoreSig) (kr : List Nat),
      PairEvalSpec (fun st => HStmt.checkSameEpochHbm st s) k kw kr := by
  induction s
  case syncThreads =>
      refine ⟨false, [], [], fun _ _ h => ?_⟩
      cases h; exact ⟨pairSub_refl _, pairSub_refl _⟩
  case loadMatrixTile _ tid _ _ _ _ _ _ _ _ _ =>
      refine ⟨true, [], [tid], fun _ _ h => ?_⟩
      simp only [HStmt.checkSameEpochHbm] at h
      split at h
      · cases h
      · cases h
        constructor <;> refine ⟨fun x hx => ?_, fun x hx => ?_⟩
        · dsimp only at hx ⊢; simp only [↓reduceIte] at hx ⊢; simpa using hx
        · dsimp only at hx ⊢; simp only [↓reduceIte, mem_hbmAddTid, List.mem_append, List.mem_singleton] at hx ⊢; tauto
        · dsimp only at hx ⊢; simp only [↓reduceIte] at hx ⊢; simpa using hx
        · dsimp only at hx ⊢; simp only [↓reduceIte, mem_hbmAddTid, List.mem_append, List.mem_singleton] at hx ⊢; tauto
  case storeMatrixTile _ tid ldParamId _ _ _ lay =>
      refine ⟨true, [storeSigOf tid ldParamId lay], [], fun _ _ h => ?_⟩
      simp only [HStmt.checkSameEpochHbm] at h
      split at h
      · cases h
      · cases h
        constructor <;> refine ⟨fun x hx => ?_, fun x hx => ?_⟩
        · dsimp only at hx ⊢; simp only [↓reduceIte, mem_hbmAddSig, List.mem_append, List.mem_singleton] at hx ⊢; tauto
        · dsimp only at hx ⊢; simp only [↓reduceIte] at hx ⊢; simpa using hx
        · dsimp only at hx ⊢; simp only [↓reduceIte, mem_hbmAddSig, List.mem_append, List.mem_singleton] at hx ⊢; tauto
        · dsimp only at hx ⊢; simp only [↓reduceIte] at hx ⊢; simpa using hx
  case seq a b iha ihb =>
      obtain ⟨ka, wa, ra, ha⟩ := iha
      obtain ⟨kb, wb, rb, hb⟩ := ihb
      refine ⟨ka && kb, if kb then wa ++ wb else wb, if kb then ra ++ rb else rb, fun st r h => ?_⟩
      simp only [HStmt.checkSameEpochHbm] at h
      exact pairEvalSpec_compose ha hb st r (by cases h1 : HStmt.checkSameEpochHbm st a <;> simp_all [Option.bind])
  case parGrid _ _ _ b ih => exact ih
  case condBranch _ _ t e iht ihe =>
      obtain ⟨kt, wt, rt, ht⟩ := iht
      obtain ⟨ke, we, re, he⟩ := ihe
      refine ⟨kt || ke, wt ++ we, rt ++ re, fun st r h => ?_⟩
      simp only [HStmt.checkSameEpochHbm] at h
      cases htB : HStmt.checkSameEpochHbm st t <;> cases heB : HStmt.checkSameEpochHbm st e <;> simp [htB, heB] at h
      cases h
      exact pairEvalSpec_merge ht he st _ (by simp [htB, heB, hbmMergeSigs, hbmMergeTids, hbmAddSig, hbmAddTid, hbmSigIn, hbmTidIn])
  case forLoop _ _ _ b ih =>
      obtain ⟨kb, wb, rb, hb⟩ := ih
      have hStep2 := pairEvalSpec_compose hb hb
      refine ⟨true, if kb then wb ++ wb else wb, if kb then rb ++ rb else rb, fun st r h => ?_⟩
      simp only [HStmt.checkSameEpochHbm] at h
      cases hx : HStmt.checkSameEpochHbm st b with
      | none => simp [hx] at h
      | some st1 =>
          simp only [hx] at h
          cases hy : HStmt.checkSameEpochHbm st1 b with
          | none => simp [hy] at h
          | some st2 =>
              simp only [hy] at h; cases h
              have hEq2 := hStep2 st st2 (by dsimp only [Option.bind]; simp [hx, hy])
              cases kb <;> simp only [Bool.and_self, Bool.false_eq_true, ↓reduceIte] at hEq2 ⊢
              · constructor <;> refine ⟨fun x hmem => ?_, fun x hmem => ?_⟩
                · try dsimp only at hmem ⊢
                  rw [mem_hbmMergeSigs] at hmem; simp only [List.mem_append]
                  rcases hmem with hs | h2; exact Or.inl hs; exact Or.inr (hEq2.1.1 x h2)
                · try dsimp only at hmem ⊢
                  rw [mem_hbmMergeTids] at hmem; simp only [List.mem_append]
                  rcases hmem with hs | h2; exact Or.inl hs; exact Or.inr (hEq2.1.2 x h2)
                · try dsimp only at hmem ⊢
                  rw [mem_hbmMergeSigs]; simp only [List.mem_append] at hmem
                  rcases hmem with hs | hw; exact Or.inl hs; exact Or.inr (hEq2.2.1 x hw)
                · try dsimp only at hmem ⊢
                  rw [mem_hbmMergeTids]; simp only [List.mem_append] at hmem
                  rcases hmem with hs | hr; exact Or.inl hs; exact Or.inr (hEq2.2.2 x hr)
              · constructor <;> refine ⟨fun x hmem => ?_, fun x hmem => ?_⟩
                · try dsimp only at hmem ⊢
                  rw [mem_hbmMergeSigs] at hmem; simp only [List.mem_append]
                  rcases hmem with hs | h2; exact Or.inl hs
                  have := hEq2.1.1 x h2; simp only [List.mem_append] at this; exact this
                · try dsimp only at hmem ⊢
                  rw [mem_hbmMergeTids] at hmem; simp only [List.mem_append]
                  rcases hmem with hs | h2; exact Or.inl hs
                  have := hEq2.1.2 x h2; simp only [List.mem_append] at this; exact this
                · try dsimp only at hmem ⊢
                  rw [mem_hbmMergeSigs]; simp only [List.mem_append] at hmem
                  rcases hmem with hs | hw; exact Or.inl hs
                  right; exact hEq2.2.1 x (by simp only [List.mem_append]; exact Or.inr hw)
                · try dsimp only at hmem ⊢
                  rw [mem_hbmMergeTids]; simp only [List.mem_append] at hmem
                  rcases hmem with hs | hr; exact Or.inl hs
                  right; exact hEq2.2.2 x (by simp only [List.mem_append]; exact Or.inr hr)
  case pipelinedLoop _ _ _ p s0 s1 ep ihp ih0 ih1 ihe =>
      obtain ⟨kp, wp, rp, hp⟩ := ihp
      obtain ⟨k0, w0, r0, h0⟩ := ih0
      obtain ⟨k1, w1, r1, h1⟩ := ih1
      obtain ⟨ke, we, re, hep⟩ := ihe
      have h01 := pairEvalSpec_compose h0 h1
      have h012 := pairEvalSpec_compose h01 h01
      have h012e := pairEvalSpec_compose h012 hep
      have hp0 := pairEvalSpec_compose hp hep
      have hp1 := pairEvalSpec_compose hp h012e
      have hM := pairEvalSpec_merge hp0 hp1
      refine ⟨_, _, _, fun st r h => hM st r ?_⟩
      simp only [HStmt.checkSameEpochHbm] at h
      cases hpB : HStmt.checkSameEpochHbm st p with
      | none => simp [hpB] at h
      | some stP =>
          cases h0aB : HStmt.checkSameEpochHbm stP s0 with
          | none => simp [hpB, h0aB] at h
          | some st0a =>
              cases h1aB : HStmt.checkSameEpochHbm st0a s1 with
              | none => simp [hpB, h0aB, h1aB] at h
              | some st1a =>
                  cases h0bB : HStmt.checkSameEpochHbm st1a s0 with
                  | none => simp [hpB, h0aB, h1aB, h0bB] at h
                  | some st0b =>
                      cases h1bB : HStmt.checkSameEpochHbm st0b s1 with
                      | none => simp [hpB, h0aB, h1aB, h0bB, h1bB] at h
                      | some st1b =>
                          cases he0B : HStmt.checkSameEpochHbm stP ep with
                          | none => simp [hpB, h0aB, h1aB, h0bB, h1bB, he0B] at h
                          | some stE0 =>
                              cases he1B : HStmt.checkSameEpochHbm st1b ep with
                              | none => simp [hpB, h0aB, h1aB, h0bB, h1bB, he0B, he1B] at h
                              | some stE1 =>
                                  simp [hpB, h0aB, h1aB, h0bB, h1bB, he0B, he1B] at h
                                  cases h
                                  simp [Option.bind, hpB, h0aB, h1aB, h0bB, h1bB, he0B, he1B,
                                    hbmMergeSigs, hbmMergeTids, hbmAddSig, hbmAddTid, hbmSigIn, hbmTidIn]
  all_goals
    refine ⟨true, [], [], fun _ _ h => ?_⟩
    cases h
    exact ⟨⟨fun _ hx => by simpa using hx, fun _ hx => by simpa using hx⟩,
           ⟨fun _ hx => by simpa using hx, fun _ hx => by simpa using hx⟩⟩

omit [OpLean.Lang.HwFp] in
theorem twoPass_idemp_of_affine {α β : Type} {f : List α × List β → Option (List α × List β)}
    (hAff : ∃ (k : Bool) (kw : List α) (kr : List β), PairEvalSpec f k kw kr)
    {st₀ st₁ st₂ : List α × List β} (h1 : f st₀ = some st₁) (h2 : f st₁ = some st₂) :
    PairEqv st₁ st₂ := by
  obtain ⟨k, kw, kr, hs⟩ := hAff
  have he1 := hs st₀ st₁ h1
  have he2 := hs st₁ st₂ h2
  cases k
  · simp only [Bool.false_eq_true, ↓reduceIte] at he1 he2
    exact pairEqv_trans he1 ⟨he2.2, he2.1⟩
  · simp only [↓reduceIte] at he1 he2
    have hMid : PairEqv st₁ (st₁.1 ++ kw, st₁.2 ++ kr) := by
      refine ⟨⟨fun x hx => List.mem_append_left _ hx, fun y hy => List.mem_append_left _ hy⟩,
        ⟨fun x hx => ?_, fun y hy => ?_⟩⟩
      · rcases List.mem_append.mp hx with hx | hkw
        · exact hx
        · exact he1.2.1 x (List.mem_append_right _ hkw)
      · rcases List.mem_append.mp hy with hy | hkr
        · exact hy
        · exact he1.2.2 y (List.mem_append_right _ hkr)
    exact pairEqv_trans hMid ⟨he2.2, he2.1⟩

omit [OpLean.Lang.HwFp] in
theorem checkSameEpochHbm_congr {s : HStmt} {stA stB stA' : HbmEpochState}
    (hEq : PairEqv stA stB) (hA : HStmt.checkSameEpochHbm stA s = some stA') :
    ∃ stB', HStmt.checkSameEpochHbm stB s = some stB' ∧ PairEqv stA' stB' := by
  obtain ⟨stB', hB, hSubBA⟩ := checkSameEpochHbm_mono hEq.2 hA
  obtain ⟨stA'', hA'', hSubAB⟩ := checkSameEpochHbm_mono hEq.1 hB
  rw [hA] at hA''; cases hA''
  exact ⟨stB', hB, ⟨hSubAB, hSubBA⟩⟩

omit [OpLean.Lang.HwFp] in
theorem checkBarrierEpoch_congr {s : HStmt} {stA stB stA' : SmemEpochState}
    (hEq : PairEqv stA stB) (hA : HStmt.checkBarrierEpoch stA s = some stA') :
    ∃ stB', HStmt.checkBarrierEpoch stB s = some stB' ∧ PairEqv stA' stB' := by
  obtain ⟨stB', hB, hSubBA⟩ := checkBarrierEpoch_mono hEq.2 hA
  obtain ⟨stA'', hA'', hSubAB⟩ := checkBarrierEpoch_mono hEq.1 hB
  rw [hA] at hA''; cases hA''
  exact ⟨stB', hB, ⟨hSubAB, hSubBA⟩⟩

-- ===========================================================================
-- 4. Workgroup Operational Representation (`unrollHMatProg`) & WaveLocal Proofs
-- ===========================================================================

/-- Runtime parameters determining loop trip counts, branch choices, and tensor memory bounds
for unrolling a `StrongIR` workgroup matrix `HKernel`.

`sites` lists the `(tensorId, ldParamId, layout)` store sites the environment certifies bounds for
(instantiated with `hk.body.storeSites` in the main theorems). The bounds obligation
`hbmWriteBoundsOk` ranges only over these sites: quantifying over *all* layouts would be
unsatisfiable, since `MatrixTileSpec.subTileCol` is an unbounded `Nat`. -/
structure HMatUnrollEnv (NW : Nat) (sites : List (Nat × Nat × MatrixTileSpec)) where
  ptrs : Nat → BitVec 64
  u32s : Nat → BitVec 32
  wgX : Nat
  wgY : Nat
  loopTrips : Nat → Nat
  branchTaken : Nat → Bool
  /-- Per-tensor HBM address predicate distinguishing non-aliasing tensors (`t₁ ≠ t₂`). -/
  tidRegion : Nat → BitVec 64 → Prop
  tidDisjoint : ∀ t₁ t₂ a, t₁ ≠ t₂ → ¬ (tidRegion t₁ a ∧ tidRegion t₂ a)
  /-- For every store site `(tid, ldParamId, lay) ∈ sites`: each wave's `16×16` tile stays inside
  the leading dimension, its byte offsets fit in 32 bits, and every stored address lies in
  tensor `tid`'s region. -/
  hbmWriteBoundsOk : ∀ (tid ldParamId : Nat) (lay : MatrixTileSpec),
    (tid, ldParamId, lay) ∈ sites →
    (∀ w : Fin NW,
      evalStoreColBase lay wgX NW + 16 * waveGridCol w.val lay + 16 ≤ (u32s ldParamId).toNat) ∧
    (∀ w : Fin NW,
      4 * ((evalStoreRowBase lay wgX wgY NW u32s + 16 * waveGridRow w.val lay + 16) * (u32s ldParamId).toNat +
           (evalStoreColBase lay wgX NW + 16 * waveGridCol w.val lay + 16)) < 2 ^ 32) ∧
    (∀ (ele : Nat) (w : Fin NW) (l : Fin 32), ele < 8 →
      tidRegion tid (ptrs tid + BitVec.ofNat 64
        (matStoreWgRowByteOff (evalStoreRowBase lay wgX wgY NW u32s) (evalStoreColBase lay wgX NW)
          NW (u32s ldParamId).toNat ele lay w l)))

/-- Purely wave-private `BvWgWaveOp` modifying only wave `w`'s VGPR slice. -/
def hMatPrivWaveOp {NW : Nat} (stepV : Fin NW → BvWavePriv 32 → BvWavePriv 32) :
    BvWgWaveOp NW 32 where
  apply w st := { st with waves := fun u => if u = w then stepV w (st.waves w) else st.waves u }
  readSmem _ _ := False
  writeSmem _ _ := False
  readGmem _ _ := False
  writeGmem _ _ := False

/-- Cooperative `loadMatrixTile` wave operation reading global memory tensor `tid`. -/
def hMatLoadMatrixWaveOp {NW : Nat} {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites) (tid : Nat) : BvWgWaveOp NW 32 where
  apply w st := { st with waves := fun u => if u = w then st.waves w else st.waves u }
  readSmem _ _ := False
  writeSmem _ _ := False
  readGmem _ a := env.tidRegion tid a
  writeGmem _ _ := False

/-- Cooperative `stageToSmem` wave operation: wave `w` writes solely to its 512B slice
`[off + 512 * w, off + 512 * (w + 1))`. -/
def hMatStageToSmemWaveOp (smems : List SmemTileSpec) (NW smemId stageIdx : Nat)
    (src : TileReg) : BvWgWaveOp NW 32 where
  apply w st :=
    let off := (lookupSmemTile smems smemId).stageOffset stageIdx
    let lds' := stageToSmemLds st.lds (off + 512 * w.val)
      (fun l d => (st.waves w).vgprs l (tileRegBase src + d))
    { st with lds := lds' }
  readSmem w a :=
    let off := (lookupSmemTile smems smemId).stageOffset stageIdx
    off + 512 * w.val ≤ a ∧ a < off + 512 * (w.val + 1)
  writeSmem w a :=
    let off := (lookupSmemTile smems smemId).stageOffset stageIdx
    off + 512 * w.val ≤ a ∧ a < off + 512 * (w.val + 1)
  readGmem _ _ := False
  writeGmem _ _ := False

/-- Cooperative `tilePackBf16ToSmem` wave operation: wave `w` writes solely to its pairwise
disjoint BF16-packed addresses inside `(smemId, stageIdx)` (`packBf16LaneOff_inj`). -/
def hMatPackBf16WaveOp (smems : List SmemTileSpec) (NW smemId stageIdx : Nat)
    (src : TileReg) : BvWgWaveOp NW 32 where
  apply w st :=
    let off := (lookupSmemTile smems smemId).stageOffset stageIdx
    let lds' := (List.range 8).foldl
      (fun cur ele => packBf16WaveEleLds NW cur off ele w.val
        (fun l => (st.waves w).vgprs l (tileRegBase src + ele)))
      st.lds
    { st with lds := lds' }
  readSmem w a :=
    let off := (lookupSmemTile smems smemId).stageOffset stageIdx
    ∃ ele < 8, ∃ l : Fin 32, a = off + 64 * ele + packBf16LaneOff NW w.val l
  writeSmem w a :=
    let off := (lookupSmemTile smems smemId).stageOffset stageIdx
    ∃ ele < 8, ∃ l : Fin 32, a = off + 64 * ele + packBf16LaneOff NW w.val l
  readGmem _ _ := False
  writeGmem _ _ := False

/-- Cooperative `loadFromSmem` wave operation reading inside `(smemId, stageIdx)` and writing
solely wave `w`'s VGPR fragment slice. -/
def hMatLoadFromSmemWaveOp (smems : List SmemTileSpec) (NW : Nat) (dst : TileReg)
    (smemId stageIdx : Nat) (waveSel : SmemWaveSel) : BvWgWaveOp NW 32 where
  apply w st :=
    let spec := lookupSmemTile smems smemId
    let off := spec.stageOffset stageIdx
    let sliceOff := 512 * evalSmemWaveSel w.val waveSel
    { st with
      waves := fun u =>
        if u = w then
          let old := st.waves w
          { old with vgprs := fun l r =>
              if tileRegBase dst ≤ r ∧ r < tileRegBase dst + 8 then
                let d := r - tileRegBase dst
                if d < 4 then st.lds (off + sliceOff + matSmemFragOff 0 l + 4 * d)
                else st.lds (off + sliceOff + matSmemFragOff 1 l + 4 * (d - 4))
              else old.vgprs l r }
        else st.waves u }
  readSmem _ a :=
    let spec := lookupSmemTile smems smemId
    let off := spec.stageOffset stageIdx
    off ≤ a ∧ a < off + spec.singleStageBytes
  writeSmem _ _ := False
  readGmem _ _ := False
  writeGmem _ _ := False

/-- Cooperative `storeMatrixTile` wave operation writing solely wave `w`'s `16×16` C-tile in
tensor `tid` via `matStoreWgWaveEleRowHbm`. -/
def hMatStoreMatrixWaveOp {NW : Nat} {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites) (srcAcc : TileReg)
    (tid ldParamId : Nat) (lay : MatrixTileSpec) : BvWgWaveOp NW 32 where
  apply w st :=
    let rowBase := evalStoreRowBase lay env.wgX env.wgY NW env.u32s
    let colBase := evalStoreColBase lay env.wgX NW
    let ld := (env.u32s ldParamId).toNat
    let nextHbm := (List.range 8).foldl
      (fun cur ele => matStoreWgWaveEleRowHbm cur (env.ptrs tid) rowBase colBase ld ele lay w
        (fun l => (st.waves w).vgprs l (tileRegBase srcAcc + ele)))
      st.hbm
    { st with hbm := nextHbm }
  readSmem _ _ := False
  writeSmem _ _ := False
  readGmem w a :=
    let rowBase := evalStoreRowBase lay env.wgX env.wgY NW env.u32s
    let colBase := evalStoreColBase lay env.wgX NW
    let ld := (env.u32s ldParamId).toNat
    ∃ ele < 8, ∃ l : Fin 32,
      a = env.ptrs tid + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld ele lay w l)
  writeGmem w a :=
    let rowBase := evalStoreRowBase lay env.wgX env.wgY NW env.u32s
    let colBase := evalStoreColBase lay env.wgX NW
    let ld := (env.u32s ldParamId).toNat
    ∃ ele < 8, ∃ l : Fin 32,
      a = env.ptrs tid + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld ele lay w l)

/-- Metadata-annotated wave operation tracking its exact SMEM/HBM barrier tag. -/
structure TaggedWaveOp (NW : Nat) where
  op : BvWgWaveOp NW 32
  smemWrite? : Option (Nat × Nat × Bool) := none
  smemRead? : Option (Nat × Nat) := none
  hbmWrite? : Option (Nat × Nat × MatrixTileSpec) := none
  hbmReadTid? : Option Nat := none

inductive TaggedProgItem (NW : Nat) where
  | atomic (t : TaggedWaveOp NW)
  | barrier

def TaggedProgItem.toProgOp {NW : Nat} : TaggedProgItem NW → BvWgProgramOp NW 32
  | .atomic t => .atomic t.op
  | .barrier => .barrier

def evalPrivTileSrc {NW : Nat} {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites)
    (p : BvWavePriv 32) (l : Fin 32) (ele : Nat) : HTileSrc → BitVec 32
  | .reg tr => p.vgprs l (tileRegBase tr + ele)
  | .u32Param pid => env.u32s pid
  | .negInf => 0xFF800000#32

def privStepOfHStmt {NW : Nat} {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites) :
    HStmt → Fin NW → BvWavePriv 32 → BvWavePriv 32
  | .tileZero dst, _, p =>
      { p with vgprs := fun l r =>
          if tileRegBase dst ≤ r ∧ r < tileRegBase dst + dst.dwords then 0#32 else p.vgprs l r }
  | .tileMapElem dst op src0 src1 _, _, p =>
      { p with vgprs := fun l r =>
          if tileRegBase dst ≤ r ∧ r < tileRegBase dst + dst.dwords then
            (let ele := r - tileRegBase dst; bvEvalValuOp (lowerMapOp op) (evalPrivTileSrc env p l ele src0) (if op.isUnaryWgMat then 0#32 else evalPrivTileSrc env p l ele src1) 0#32)
          else p.vgprs l r }
  | .tileContract accDst srcA srcB accSrc _, _, p =>
      { p with vgprs := fun l r =>
          if tileRegBase accDst ≤ r ∧ r < tileRegBase accDst + 8 then
            wmmaTileStep p.vgprs srcA srcB accSrc l (r - tileRegBase accDst)
          else p.vgprs l r }
  | .tileRowReduce16 dst op _, _, p =>
      { p with vgprs := fun l r =>
          if tileRegBase dst ≤ r ∧ r < tileRegBase dst + dst.dwords then
            (let ele := r - tileRegBase dst; rowReduce16Op (lowerMapOp op) (fun l' => p.vgprs l' (tileRegBase dst + ele)) l)
          else p.vgprs l r }
  | _, _, p => p

/-- Annotated multi-wave unroller translating structured `StrongIR` `HStmt`s (with arbitrary
runtime trip counts `env.loopTrips` and conditional branches `env.branchTaken`) into flat
`List (TaggedProgItem NW)`. -/
def unrollHMatTagged (hk : HKernel) (NW : Nat) {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites) :
    HStmt → List (TaggedProgItem NW)
  | .skip => []
  | .syncThreads => [.barrier]
  | .seq a b => unrollHMatTagged hk NW env a ++ unrollHMatTagged hk NW env b
  | .parGrid _ _ _ b => unrollHMatTagged hk NW env b
  | .condBranch _ cid t e =>
      if env.branchTaken cid then unrollHMatTagged hk NW env t else unrollHMatTagged hk NW env e
  | .forLoop _ id _ b =>
      (List.replicate (env.loopTrips id) (unrollHMatTagged hk NW env b)).flatten
  | .pipelinedLoop _ id _ p s0 s1 ep =>
      unrollHMatTagged hk NW env p ++
      (List.replicate (env.loopTrips id)
        (unrollHMatTagged hk NW env s0 ++ unrollHMatTagged hk NW env s1)).flatten ++
      unrollHMatTagged hk NW env ep
  | .stageToSmem id src st _ =>
      [.atomic { op := hMatStageToSmemWaveOp hk.smemTiles NW id st src,
                 smemWrite? := some (id, st, false) }]
  | .tilePackBf16ToSmem id src st =>
      [.atomic { op := hMatPackBf16WaveOp hk.smemTiles NW id st src,
                 smemWrite? := some (id, st, true) }]
  | .loadFromSmem dst id st _ sel =>
      [.atomic { op := hMatLoadFromSmemWaveOp hk.smemTiles NW dst id st sel,
                 smemRead? := some (id, st) }]
  | .loadMatrixTile _ tid _ _ _ _ _ _ _ _ _ =>
      [.atomic { op := hMatLoadMatrixWaveOp env tid,
                 hbmReadTid? := some tid }]
  | .storeMatrixTile srcAcc tid ldParamId _ _ _ lay =>
      [.atomic { op := hMatStoreMatrixWaveOp env srcAcc tid ldParamId lay,
                 hbmWrite? := some (tid, ldParamId, lay) }]
  | leaf =>
      [.atomic { op := hMatPrivWaveOp (privStepOfHStmt env leaf) }]

/-- Target flat `BvWgProgramOp` list obtained by erasing metadata tags from `unrollHMatTagged`. -/
def unrollHMatProg (hk : HKernel) (NW : Nat) {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites) (s : HStmt) :
    List (BvWgProgramOp NW 32) :=
  (unrollHMatTagged hk NW env s).map TaggedProgItem.toProgOp

-- ===========================================================================
-- 5. WaveLocal Proofs for All Leaf Wave Operations
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
theorem hMatPrivWaveOp_local {NW : Nat}
    (stepV : Fin NW → BvWavePriv 32 → BvWavePriv 32) :
    WaveLocal (hMatPrivWaveOp stepV) := by
  refine ⟨fun _ _ => rfl, fun w w' _ hne => by simp [hMatPrivWaveOp, hne],
    fun _ _ _ _ => rfl, fun _ _ _ _ => rfl, fun w st₁ st₂ _ hW _ _ => ?_⟩
  exact ⟨by simp [hMatPrivWaveOp, hW], fun _ h => False.elim h, fun _ h => False.elim h⟩

omit [OpLean.Lang.HwFp] in
theorem hMatLoadMatrixWaveOp_local {NW : Nat} {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites) (tid : Nat) :
    WaveLocal (hMatLoadMatrixWaveOp env tid) := by
  refine ⟨fun _ _ => rfl, fun w w' _ hne => by simp [hMatLoadMatrixWaveOp, hne],
    fun _ _ _ _ => rfl, fun _ _ _ _ => rfl, fun w st₁ st₂ _ hW _ _ => ?_⟩
  exact ⟨by simp [hMatLoadMatrixWaveOp, hW], fun _ h => False.elim h, fun _ h => False.elim h⟩

omit [OpLean.Lang.HwFp] in
theorem hMatStageToSmemWaveOp_local (smems : List SmemTileSpec)
    (NW smemId stageIdx : Nat) (src : TileReg) :
    WaveLocal (hMatStageToSmemWaveOp smems NW smemId stageIdx src) := by
  refine ⟨fun _ _ => rfl, fun _ _ _ _ => rfl, ?_, fun _ _ _ _ => rfl, fun w st₁ st₂ _ hW hS _ => ?_⟩
  · intro w st a hNot
    have hOut : a < (lookupSmemTile smems smemId).stageOffset stageIdx + 512 * w.val ∨
        (lookupSmemTile smems smemId).stageOffset stageIdx + 512 * w.val + 512 ≤ a := by
      simp only [hMatStageToSmemWaveOp] at hNot; omega
    simpa [hMatStageToSmemWaveOp] using stageToSmemLds_outside st.lds _ _ hOut
  · refine ⟨by simp [hMatStageToSmemWaveOp, hW], ?_, fun _ h => by simp [hMatStageToSmemWaveOp] at h⟩
    intro a ha
    simp only [hMatStageToSmemWaveOp] at ha ⊢
    set off := (lookupSmemTile smems smemId).stageOffset stageIdx
    have hStep : ∀ (ds : List Nat) (m₁ m₂ : Nat → BitVec 32),
        (∀ x, off + 512 * w.val ≤ x → x < off + 512 * (w.val + 1) → m₁ x = m₂ x) →
        ∀ x, off + 512 * w.val ≤ x → x < off + 512 * (w.val + 1) →
          ds.foldl (fun cur d => bvWriteLanesNat cur (fun l => off + 512 * w.val + matSmemWriteOff l + 4 * d)
            (fun l => (st₁.waves w).vgprs l (tileRegBase src + d))) m₁ x =
          ds.foldl (fun cur d => bvWriteLanesNat cur (fun l => off + 512 * w.val + matSmemWriteOff l + 4 * d)
            (fun l => (st₂.waves w).vgprs l (tileRegBase src + d))) m₂ x := by
      intro ds; induction ds with
      | nil => intro m₁ m₂ hm x hx1 hx2; exact hm x hx1 hx2
      | cons d rest ih =>
          intro m₁ m₂ hm x hx1 hx2
          apply ih _ _ _ x hx1 hx2
          intro y hy1 hy2
          dsimp only
          rw [hW]
          simp only [bvWriteLanesNat]
          split
          · rfl
          · exact hm y hy1 hy2
    have hRes := hStep (List.range 4) st₁.lds st₂.lds (fun x hx1 hx2 => hS x ⟨hx1, hx2⟩) a ha.1 ha.2
    simpa only [stageToSmemLds, bvWriteLanesNatWidth, GWidth.dwords] using hRes

omit [OpLean.Lang.HwFp] in
theorem hMatPackBf16WaveOp_local (smems : List SmemTileSpec)
    (NW smemId stageIdx : Nat) (src : TileReg) :
    WaveLocal (hMatPackBf16WaveOp smems NW smemId stageIdx src) := by
  refine ⟨fun _ _ => rfl, fun _ _ _ _ => rfl, ?_, fun _ _ _ _ => rfl, fun w st₁ st₂ _ hW hS _ => ?_⟩
  · intro w st a hNot
    set off := (lookupSmemTile smems smemId).stageOffset stageIdx
    have hAux : ∀ (es : List Nat) (cur : Nat → BitVec 32),
        (∀ ele ∈ es, ∀ l : Fin 32, a ≠ off + 64 * ele + packBf16LaneOff NW w.val l) →
        (es.foldl (fun c ele => packBf16WaveEleLds NW c off ele w.val
          (fun l => (st.waves w).vgprs l (tileRegBase src + ele))) cur) a = cur a := by
      intro es; induction es with
      | nil => intro _ _; rfl
      | cons e rest ih =>
          intro cur hOut
          simp only [List.foldl_cons]
          rw [ih _ (fun ele' hele' => hOut ele' (List.mem_cons_of_mem e hele'))]
          simp only [packBf16WaveEleLds, bvWriteLanesNatWidth_b32, bvWriteLanesNat]
          have hnone : (List.finRange 32).find? (fun l =>
              off + 64 * e + packBf16LaneOff NW w.val l == a) = none := by
            rw [List.find?_eq_none]
            intro l _ heq; simp only [beq_iff_eq] at heq
            exact hOut e List.mem_cons_self l heq.symm
          rw [hnone]
    exact hAux (List.range 8) st.lds (fun ele hele l heq =>
      hNot ⟨ele, List.mem_range.mp hele, l, heq⟩)
  · refine ⟨by simp [hMatPackBf16WaveOp, hW], ?_, fun _ h => by simp [hMatPackBf16WaveOp] at h⟩
    intro a ha
    set off := (lookupSmemTile smems smemId).stageOffset stageIdx
    have hAux : ∀ (es : List Nat) (m₁ m₂ : Nat → BitVec 32),
        m₁ a = m₂ a →
        (es.foldl (fun cur ele => packBf16WaveEleLds NW cur off ele w.val
          (fun l => (st₁.waves w).vgprs l (tileRegBase src + ele))) m₁) a =
        (es.foldl (fun cur ele => packBf16WaveEleLds NW cur off ele w.val
          (fun l => (st₂.waves w).vgprs l (tileRegBase src + ele))) m₂) a := by
      intro es; induction es with
      | nil => intro _ _ hm; exact hm
      | cons e rest ih =>
          intro m₁ m₂ hm
          simp only [List.foldl_cons]
          apply ih
          simp only [packBf16WaveEleLds, bvWriteLanesNatWidth_b32, bvWriteLanesNat, hW]
          split
          · rfl
          · exact hm
    exact hAux (List.range 8) st₁.lds st₂.lds (hS a ha)

omit [OpLean.Lang.HwFp] in
lemma matSmemFragOff_lt512 : ∀ (hb : Nat) (l : Fin 32) (d : Nat),
    d < 4 → matSmemFragOff hb l + 4 * d < 512 := by
  intro hb l d hd
  have h1 := l.isLt
  have hx : (hb % 2) ^^^ ((l.val % 16) % 2) < 2 :=
    Nat.xor_lt_two_pow (n := 1) (Nat.mod_lt hb (by omega)) (Nat.mod_lt _ (by omega))
  simp only [matSmemFragOff]; omega

omit [OpLean.Lang.HwFp] in
lemma bvWavePriv_with_vgprs_eq {p₁ p₂ : BvWavePriv 32} (hEq : p₁ = p₂)
    {v₁ v₂ : Fin 32 → Nat → BitVec 32} (hVg : ∀ l r, v₁ l r = v₂ l r) :
    { p₁ with vgprs := v₁ } = { p₂ with vgprs := v₂ } := by
  subst hEq
  have hv : v₁ = v₂ := funext fun l => funext (hVg l)
  subst hv; rfl

omit [OpLean.Lang.HwFp] in
theorem hMatLoadFromSmemWaveOp_local (smems : List SmemTileSpec) (NW : Nat)
    (dst : TileReg) (smemId stageIdx : Nat) (waveSel : SmemWaveSel)
    (hSel : (List.finRange NW).all (fun w => evalSmemWaveSel w.val waveSel < NW) = true)
    (hSingle : 512 * NW ≤ (lookupSmemTile smems smemId).singleStageBytes) :
    WaveLocal (hMatLoadFromSmemWaveOp smems NW dst smemId stageIdx waveSel) := by
  refine ⟨fun _ _ => rfl, fun w w' _ hne => by simp [hMatLoadFromSmemWaveOp, hne],
    fun _ _ _ _ => rfl, fun _ _ _ _ => rfl, fun w st₁ st₂ _ hW hS _ => ?_⟩
  refine ⟨?_, fun _ h => by simp [hMatLoadFromSmemWaveOp] at h,
    fun _ h => by simp [hMatLoadFromSmemWaveOp] at h⟩
  simp only [hMatLoadFromSmemWaveOp, ↓reduceIte]
  rw [List.all_eq_true] at hSel
  have hwSel : evalSmemWaveSel w.val waveSel < NW :=
    decide_eq_true_eq.mp (hSel w (List.mem_finRange w))
  refine bvWavePriv_with_vgprs_eq hW (fun l r => ?_)
  split
  · rename_i hr
    set d := r - tileRegBase dst
    set off := (lookupSmemTile smems smemId).stageOffset stageIdx
    set sliceOff := 512 * evalSmemWaveSel w.val waveSel
    split
    · rename_i hd
      have hm := matSmemFragOff_lt512 0 l d hd
      apply hS
      simp only [hMatLoadFromSmemWaveOp]
      have hMul : sliceOff + 512 ≤ 512 * NW := by
        dsimp only [sliceOff]; rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left 512 hwSel
      omega
    · have hm := matSmemFragOff_lt512 1 l (d - 4) (by omega)
      apply hS
      simp only [hMatLoadFromSmemWaveOp]
      have hMul : sliceOff + 512 ≤ 512 * NW := by
        dsimp only [sliceOff]; rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left 512 hwSel
      omega
  · simp [hW]

omit [OpLean.Lang.HwFp] in
theorem hMatStoreMatrixWaveOp_local {NW : Nat} {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites)
    (srcAcc : TileReg) (tid ldParamId : Nat) (lay : MatrixTileSpec) :
    WaveLocal (hMatStoreMatrixWaveOp env srcAcc tid ldParamId lay) := by
  refine ⟨fun _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ _ _ => rfl, ?_, fun w st₁ st₂ _ hW _ hG => ?_⟩
  · intro w st a hNot
    set rowBase := evalStoreRowBase lay env.wgX env.wgY NW env.u32s
    set colBase := evalStoreColBase lay env.wgX NW
    set ld := (env.u32s ldParamId).toNat
    have hAux : ∀ (es : List Nat) (cur : BitVec 64 → BitVec 32),
        (∀ ele ∈ es, ∀ l : Fin 32,
          a ≠ env.ptrs tid + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld ele lay w l)) →
        (es.foldl (fun c ele => matStoreWgWaveEleRowHbm c (env.ptrs tid) rowBase colBase ld ele lay w
          (fun l => (st.waves w).vgprs l (tileRegBase srcAcc + ele))) cur) a = cur a := by
      intro es; induction es with
      | nil => intro _ _; rfl
      | cons e rest ih =>
          intro cur hOut
          simp only [List.foldl_cons]
          rw [ih _ (fun ele' hele' => hOut ele' (List.mem_cons_of_mem e hele'))]
          simp only [matStoreWgWaveEleRowHbm, bvWriteLanesWidth_b32, bvWriteLanes]
          have hnone : (List.finRange 32).find? (fun l =>
              env.ptrs tid + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld e lay w l) == a) = none := by
            rw [List.find?_eq_none]
            intro l _ heq; simp only [beq_iff_eq] at heq
            exact hOut e List.mem_cons_self l heq.symm
          rw [hnone]
    exact hAux (List.range 8) st.hbm (fun ele hele l heq =>
      hNot ⟨ele, List.mem_range.mp hele, l, heq⟩)
  · refine ⟨hW, fun _ h => False.elim h, ?_⟩
    intro a ha
    set rowBase := evalStoreRowBase lay env.wgX env.wgY NW env.u32s
    set colBase := evalStoreColBase lay env.wgX NW
    set ld := (env.u32s ldParamId).toNat
    have ha' : ∃ ele < 8, ∃ l : Fin 32,
        a = env.ptrs tid + BitVec.ofNat 64 (matStoreWgRowByteOff rowBase colBase NW ld ele lay w l) := by
      simpa [hMatStoreMatrixWaveOp] using ha
    have hAux : ∀ (es : List Nat) (m₁ m₂ : BitVec 64 → BitVec 32),
        m₁ a = m₂ a →
        (es.foldl (fun cur ele => matStoreWgWaveEleRowHbm cur (env.ptrs tid) rowBase colBase ld ele lay w
          (fun l => (st₁.waves w).vgprs l (tileRegBase srcAcc + ele))) m₁) a =
        (es.foldl (fun cur ele => matStoreWgWaveEleRowHbm cur (env.ptrs tid) rowBase colBase ld ele lay w
          (fun l => (st₂.waves w).vgprs l (tileRegBase srcAcc + ele))) m₂) a := by
      intro es; induction es with
      | nil => intro _ _ hm; exact hm
      | cons e rest ih =>
          intro m₁ m₂ hm
          simp only [List.foldl_cons]
          apply ih
          simp only [matStoreWgWaveEleRowHbm, bvWriteLanesWidth_b32, bvWriteLanes, hW]
          split
          · rfl
          · exact hm
    exact hAux (List.range 8) st₁.hbm st₂.hbm (hG a ha')

-- ===========================================================================
-- 6. Cross-Wave `OpsDisjoint` & Epoch Safety Verification
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
lemma bv64_add_ofNat_inj_bridge {base : BitVec 64} {a b : Nat}
    (ha : a < 2 ^ 64) (hb : b < 2 ^ 64)
    (heq : base + BitVec.ofNat 64 a = base + BitVec.ofNat 64 b) : a = b := by
  have hs : BitVec.ofNat 64 a = BitVec.ofNat 64 b := by
    have hsub := congrArg (fun x => x - base) heq
    simpa [BitVec.add_comm base, BitVec.add_sub_cancel] using hsub
  have hto := congrArg BitVec.toNat hs
  rw [BitVec.toNat_ofNat, BitVec.toNat_ofNat, Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at hto
  exact hto

omit [OpLean.Lang.HwFp] in
lemma nat_mul_add_inj {m d₁ s₁ d₂ s₂ : Nat}
    (hs₁ : s₁ < m) (hs₂ : s₂ < m) (heq : m * d₁ + s₁ = m * d₂ + s₂) : d₁ = d₂ := by
  by_contra hne
  rcases lt_or_gt_of_ne hne with h12 | h21
  · have hmul := Nat.mul_le_mul_left m h12
    rw [Nat.mul_succ] at hmul; omega
  · have hmul := Nat.mul_le_mul_left m h21
    rw [Nat.mul_succ] at hmul; omega

omit [OpLean.Lang.HwFp] in
lemma matStoreWgRowByteOff_diff_wave_ne {wgX wgY NW ld : Nat} (lay₁ lay₂ : MatrixTileSpec)
    (hSameRow : lay₁.waveRowsPerWave = lay₂.waveRowsPerWave)
    (hSameCol : lay₁.waveColsPerWave = lay₂.waveColsPerWave)
    (hSameDiv : lay₁.waveRowDiv = lay₂.waveRowDiv)
    (hSameMode : lay₁.rowMode = lay₂.rowMode)
    (hPos₁ : 0 < lay₁.waveRowsPerWave ∧ 0 < lay₁.waveColsPerWave ∧ 0 < lay₁.waveRowDiv)
    (hSub₁ : lay₁.subTileRow < lay₁.waveRowsPerWave ∧ lay₁.subTileCol < lay₁.waveColsPerWave)
    (hSub₂ : lay₂.subTileRow < lay₂.waveRowsPerWave ∧ lay₂.subTileCol < lay₂.waveColsPerWave)
    (u32s : Nat → BitVec 32)
    (hColBound₁ : ∀ w : Fin NW, evalStoreColBase lay₁ wgX NW + 16 * waveGridCol w.val lay₁ + 16 ≤ ld)
    (hColBound₂ : ∀ w : Fin NW, evalStoreColBase lay₂ wgX NW + 16 * waveGridCol w.val lay₂ + 16 ≤ ld)
    {w₁ w₂ : Fin NW} (hwNe : w₁ ≠ w₂) {e₁ e₂ : Nat} (he₁ : e₁ < 8) (he₂ : e₂ < 8)
    {l₁ l₂ : Fin 32} :
    matStoreWgRowByteOff (evalStoreRowBase lay₁ wgX wgY NW u32s) (evalStoreColBase lay₁ wgX NW)
      NW ld e₁ lay₁ w₁ l₁ ≠
    matStoreWgRowByteOff (evalStoreRowBase lay₂ wgX wgY NW u32s) (evalStoreColBase lay₂ wgX NW)
      NW ld e₂ lay₂ w₂ l₂ := by
  have hrbEq : evalStoreRowBase lay₁ wgX wgY NW u32s = evalStoreRowBase lay₂ wgX wgY NW u32s := by
    simp [evalStoreRowBase, hSameMode]
  have hcbEq : evalStoreColBase lay₁ wgX NW = evalStoreColBase lay₂ wgX NW := by
    simp [evalStoreColBase, hSameMode]
  intro hEq
  rw [hrbEq, hcbEq] at hEq
  simp only [matStoreWgRowByteOff, wmmaRowOf, wmmaColOf] at hEq
  have hl1 := l₁.isLt; have hl2 := l₂.isLt
  have hc1 := hColBound₁ w₁; have hc2 := hColBound₂ w₂
  rw [hcbEq] at hc1
  have hRowEq :
      evalStoreRowBase lay₂ wgX wgY NW u32s + 16 * waveGridRow w₁.val lay₁ + (2 * e₁ + l₁.val / 16) =
      evalStoreRowBase lay₂ wgX wgY NW u32s + 16 * waveGridRow w₂.val lay₂ + (2 * e₂ + l₂.val / 16) := by
    by_contra hne
    rcases lt_or_gt_of_ne hne with h12 | h21
    · have hmul := Nat.mul_le_mul_right ld h12; rw [Nat.succ_mul] at hmul; omega
    · have hmul := Nat.mul_le_mul_right ld h21; rw [Nat.succ_mul] at hmul; omega
  have hColEq :
      evalStoreColBase lay₂ wgX NW + 16 * waveGridCol w₁.val lay₁ + l₁.val % 16 =
      evalStoreColBase lay₂ wgX NW + 16 * waveGridCol w₂.val lay₂ + l₂.val % 16 := by
    rw [hRowEq] at hEq; omega
  have hm1 : l₁.val % 16 < 16 := Nat.mod_lt _ (by decide)
  have hm2 : l₂.val % 16 < 16 := Nat.mod_lt _ (by decide)
  have hWrowEq : waveGridRow w₁.val lay₁ = waveGridRow w₂.val lay₂ := by omega
  have hWcolEq : waveGridCol w₁.val lay₁ = waveGridCol w₂.val lay₂ := by omega
  simp only [waveGridRow] at hWrowEq
  simp only [waveGridCol] at hWcolEq
  rw [← hSameRow] at hWrowEq
  rw [← hSameCol] at hWcolEq
  have hDivEq : w₁.val / lay₁.waveRowDiv = w₂.val / lay₂.waveRowDiv :=
    nat_mul_add_inj hSub₁.1 (hSameRow ▸ hSub₂.1) hWrowEq
  have hModEq : w₁.val % lay₁.waveRowDiv = w₂.val % lay₂.waveRowDiv :=
    nat_mul_add_inj hSub₁.2 (hSameCol ▸ hSub₂.2) hWcolEq
  have hwVal : w₁.val = w₂.val := by
    calc w₁.val
        = lay₁.waveRowDiv * (w₁.val / lay₁.waveRowDiv) + w₁.val % lay₁.waveRowDiv := (Nat.div_add_mod _ _).symm
      _ = lay₂.waveRowDiv * (w₂.val / lay₂.waveRowDiv) + w₂.val % lay₂.waveRowDiv := by
          rw [hDivEq, hModEq, hSameDiv]
      _ = w₂.val := Nat.div_add_mod _ _
  exact hwNe (Fin.ext hwVal)

omit [OpLean.Lang.HwFp] in
lemma matStoreWgRowByteOff_lt64 {wgX wgY NW ld ele : Nat} {lay : MatrixTileSpec}
    {u32s : Nat → BitVec 32} {w : Fin NW} (l : Fin 32) (hele : ele < 8)
    (hBound : 4 * ((evalStoreRowBase lay wgX wgY NW u32s + 16 * waveGridRow w.val lay + 16) * ld +
                   (evalStoreColBase lay wgX NW + 16 * waveGridCol w.val lay + 16)) < 2 ^ 32) :
    matStoreWgRowByteOff (evalStoreRowBase lay wgX wgY NW u32s) (evalStoreColBase lay wgX NW)
      NW ld ele lay w l < 2 ^ 64 := by
  simp only [matStoreWgRowByteOff, wmmaRowOf, wmmaColOf]
  have hl := l.isLt
  have hmul := Nat.mul_le_mul_right ld
    (show evalStoreRowBase lay wgX wgY NW u32s + 16 * waveGridRow w.val lay + (2 * ele + l.val / 16) ≤
      evalStoreRowBase lay wgX wgY NW u32s + 16 * waveGridRow w.val lay + 16 by omega)
  have h64 : (2 ^ 32 : Nat) < 2 ^ 64 := by decide
  omega

/-- Soundness invariant connecting a `TaggedWaveOp` to its originating kernel AST & env. -/
def ValidTaggedOp (hk : HKernel) (NW : Nat) {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites) (t : TaggedWaveOp NW) : Prop :=
  WaveLocal t.op ∧
  (match t.smemWrite? with
   | none => ∀ w a, ¬ t.op.writeSmem w a
   | some (id, st, isPack) =>
       (id, st, true, isPack) ∈ hk.body.smemOps ∧
       (∀ w a, (t.op.writeSmem w a ∨ t.op.readSmem w a) →
         (accessByteRange hk.smemTiles NW id st isPack).1 ≤ a ∧
         a < (accessByteRange hk.smemTiles NW id st isPack).2) ∧
       (if isPack then
          ∀ w a, (t.op.writeSmem w a ∨ t.op.readSmem w a) →
            ∃ ele < 8, ∃ l : Fin 32,
              a = (lookupSmemTile hk.smemTiles id).stageOffset st + 64 * ele + packBf16LaneOff NW w.val l
        else
          ∀ w a, (t.op.writeSmem w a ∨ t.op.readSmem w a) →
            let off := (lookupSmemTile hk.smemTiles id).stageOffset st
            off + 512 * w.val ≤ a ∧ a < off + 512 * (w.val + 1))) ∧
  (match t.smemRead? with
   | none => match t.smemWrite? with | some _ => True | none => ∀ w a, ¬ t.op.readSmem w a
   | some (id, st) =>
       (id, st, false, false) ∈ hk.body.smemOps ∧
       (∀ w a, t.op.readSmem w a →
         (accessByteRange hk.smemTiles NW id st false).1 ≤ a ∧
         a < (accessByteRange hk.smemTiles NW id st false).2)) ∧
  (match t.hbmWrite? with
   | none => ∀ w a, ¬ t.op.writeGmem w a
   | some (tid, ldParamId, lay) =>
       storeLayoutCanonical lay = true ∧
       (tid, ldParamId, lay) ∈ sites ∧
       (∀ w a, (t.op.writeGmem w a ∨ t.op.readGmem w a) → env.tidRegion tid a) ∧
       (∀ w a, (t.op.writeGmem w a ∨ t.op.readGmem w a) →
         ∃ ele < 8, ∃ l : Fin 32,
           a = env.ptrs tid + BitVec.ofNat 64
             (matStoreWgRowByteOff (evalStoreRowBase lay env.wgX env.wgY NW env.u32s)
               (evalStoreColBase lay env.wgX NW) NW (env.u32s ldParamId).toNat ele lay w l))) ∧
  (match t.hbmReadTid? with
   | none => match t.hbmWrite? with | some _ => True | none => ∀ w a, ¬ t.op.readGmem w a
   | some tid => ∀ w a, t.op.readGmem w a → env.tidRegion tid a)

/-- The footprint part of `ValidTaggedOp`: what the tags of `t` assert about the declared
shared-memory footprints of `t.op`, without the `WaveLocal` contract on `t.op.apply`. Footprint
disjointness of compatible tags (`tagFpOk_opsDisjoint`) needs only this part, which lets the
instruction-level development (`OpLean.High.AsyncTagged`) reuse it for footprints of real
instructions. -/
def TagFpOk (hk : HKernel) (NW : Nat) {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites) (t : TaggedWaveOp NW) : Prop :=
  (match t.smemWrite? with
   | none => ∀ w a, ¬ t.op.writeSmem w a
   | some (id, st, isPack) =>
       (id, st, true, isPack) ∈ hk.body.smemOps ∧
       (∀ w a, (t.op.writeSmem w a ∨ t.op.readSmem w a) →
         (accessByteRange hk.smemTiles NW id st isPack).1 ≤ a ∧
         a < (accessByteRange hk.smemTiles NW id st isPack).2) ∧
       (if isPack then
          ∀ w a, (t.op.writeSmem w a ∨ t.op.readSmem w a) →
            ∃ ele < 8, ∃ l : Fin 32,
              a = (lookupSmemTile hk.smemTiles id).stageOffset st + 64 * ele + packBf16LaneOff NW w.val l
        else
          ∀ w a, (t.op.writeSmem w a ∨ t.op.readSmem w a) →
            let off := (lookupSmemTile hk.smemTiles id).stageOffset st
            off + 512 * w.val ≤ a ∧ a < off + 512 * (w.val + 1))) ∧
  (match t.smemRead? with
   | none => match t.smemWrite? with | some _ => True | none => ∀ w a, ¬ t.op.readSmem w a
   | some (id, st) =>
       (id, st, false, false) ∈ hk.body.smemOps ∧
       (∀ w a, t.op.readSmem w a →
         (accessByteRange hk.smemTiles NW id st false).1 ≤ a ∧
         a < (accessByteRange hk.smemTiles NW id st false).2)) ∧
  (match t.hbmWrite? with
   | none => ∀ w a, ¬ t.op.writeGmem w a
   | some (tid, ldParamId, lay) =>
       storeLayoutCanonical lay = true ∧
       (tid, ldParamId, lay) ∈ sites ∧
       (∀ w a, (t.op.writeGmem w a ∨ t.op.readGmem w a) → env.tidRegion tid a) ∧
       (∀ w a, (t.op.writeGmem w a ∨ t.op.readGmem w a) →
         ∃ ele < 8, ∃ l : Fin 32,
           a = env.ptrs tid + BitVec.ofNat 64
             (matStoreWgRowByteOff (evalStoreRowBase lay env.wgX env.wgY NW env.u32s)
               (evalStoreColBase lay env.wgX NW) NW (env.u32s ldParamId).toNat ele lay w l))) ∧
  (match t.hbmReadTid? with
   | none => match t.hbmWrite? with | some _ => True | none => ∀ w a, ¬ t.op.readGmem w a
   | some tid => ∀ w a, t.op.readGmem w a → env.tidRegion tid a)

omit [OpLean.Lang.HwFp] in
theorem ValidTaggedOp.fpOk {hk : HKernel} {NW : Nat} {sites : List (Nat × Nat × MatrixTileSpec)}
    {env : HMatUnrollEnv NW sites} {t : TaggedWaveOp NW} (h : ValidTaggedOp hk NW env t) :
    TagFpOk hk NW env t := h.2

def HStmt.storeLayoutsOk : HStmt → Bool
  | .storeMatrixTile _ _ _ _ _ _ lay => storeLayoutCanonical lay
  | .seq a b | .condBranch _ _ a b => a.storeLayoutsOk && b.storeLayoutsOk
  | .parGrid _ _ _ b | .forLoop _ _ _ b => b.storeLayoutsOk
  | .pipelinedLoop _ _ _ p s0 s1 e =>
      p.storeLayoutsOk && s0.storeLayoutsOk && s1.storeLayoutsOk && e.storeLayoutsOk
  | _ => true

omit [OpLean.Lang.HwFp] in
theorem checkSameEpochHbm_implies_storeLayoutsOk :
    ∀ {s : HStmt} {st₀ st₁ : HbmEpochState},
      HStmt.checkSameEpochHbm st₀ s = some st₁ → s.storeLayoutsOk = true := by
  intro s
  induction s
  case storeMatrixTile _ _ _ _ _ _ lay =>
      intro st₀ st₁ h
      simp only [HStmt.checkSameEpochHbm] at h
      split at h
      · cases h
      · rename_i hNot
        dsimp only [HStmt.storeLayoutsOk]
        by_contra hF; simp [Bool.eq_false_iff.mpr hF] at hNot
  case seq a b iha ihb =>
      intro st₀ st₁ h; simp only [HStmt.checkSameEpochHbm] at h
      cases ha : HStmt.checkSameEpochHbm st₀ a with
      | none => simp [ha] at h
      | some sm => rw [ha] at h; exact (Bool.and_eq_true _ _).mpr ⟨iha ha, ihb h⟩
  case parGrid _ _ _ b ih => intro st₀ st₁ h; exact ih h
  case condBranch _ _ t e iht ihe =>
      intro st₀ st₁ h; simp only [HStmt.checkSameEpochHbm] at h
      cases ht : HStmt.checkSameEpochHbm st₀ t with
      | none => simp [ht] at h
      | some sT =>
          cases he : HStmt.checkSameEpochHbm st₀ e with
          | none => rw [ht, he] at h; cases h
          | some sE => exact (Bool.and_eq_true _ _).mpr ⟨iht ht, ihe he⟩
  case forLoop _ _ _ b ih =>
      intro st₀ st₁ h; simp only [HStmt.checkSameEpochHbm] at h
      cases h1 : HStmt.checkSameEpochHbm st₀ b with
      | none => simp [h1] at h
      | some s1 => exact ih h1
  case pipelinedLoop _ _ _ p s0 s1 ep ihp ih0 ih1 ihe =>
      intro st₀ st₁ h; simp only [HStmt.checkSameEpochHbm] at h
      cases hp : HStmt.checkSameEpochHbm st₀ p with
      | none => simp [hp] at h
      | some stP =>
          simp only [hp] at h
          cases h0a : HStmt.checkSameEpochHbm stP s0 with
          | none => simp [h0a] at h
          | some st0a =>
              simp only [h0a] at h
              cases h1a : HStmt.checkSameEpochHbm st0a s1 with
              | none => simp [h1a] at h
              | some st1a =>
                  simp only [h1a] at h
                  cases h0b : HStmt.checkSameEpochHbm st1a s0 with
                  | none => simp [h0b] at h
                  | some st0b =>
                      simp only [h0b] at h
                      cases h1b : HStmt.checkSameEpochHbm st0b s1 with
                      | none => simp [h1b] at h
                      | some st1b =>
                          simp only [h1b] at h
                          cases he0 : HStmt.checkSameEpochHbm stP ep with
                          | none => simp [he0] at h
                          | some stE0 =>
                              simp only [HStmt.storeLayoutsOk, ihp hp, ih0 h0a, ih1 h1a, ihe he0, Bool.and_self]
  all_goals (intro _ _ _; rfl)
theorem unrollHMatTagged_valid_aux (hk : HKernel) (NW : Nat) {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites)
    (hSafe : SmemLayoutSafe hk.smemTiles NW hk.body = true) :
    ∀ (s : HStmt),
      (∀ x ∈ s.smemOps, x ∈ hk.body.smemOps) →
      (∀ x ∈ s.storeSites, x ∈ sites) →
      s.smemWaveSelOk NW = true →
      s.storeLayoutsOk = true →
      ∀ t, .atomic t ∈ unrollHMatTagged hk NW env s → ValidTaggedOp hk NW env t := by
  intro s
  induction s
  case skip =>
      intro _ _ _ _ t h; simp [unrollHMatTagged] at h
  case syncThreads =>
      intro _ _ _ _ t h; simp [unrollHMatTagged] at h
  case seq a b iha ihb =>
      intro hMem hSites hSel hLay t h
      simp only [HStmt.smemWaveSelOk, HStmt.storeLayoutsOk, Bool.and_eq_true] at hSel hLay
      simp only [unrollHMatTagged, List.mem_append] at h
      rcases h with ha | hb
      · exact iha (fun x hx => hMem x (List.mem_append_left _ hx))
          (fun x hx => hSites x (List.mem_append_left _ hx)) hSel.1 hLay.1 t ha
      · exact ihb (fun x hx => hMem x (List.mem_append_right _ hx))
          (fun x hx => hSites x (List.mem_append_right _ hx)) hSel.2 hLay.2 t hb
  case parGrid _ _ _ b ih => exact ih
  case condBranch _ _ tbr ebr iht ihe =>
      intro hMem hSites hSel hLay t h
      simp only [HStmt.smemWaveSelOk, HStmt.storeLayoutsOk, Bool.and_eq_true] at hSel hLay
      simp only [unrollHMatTagged] at h
      split at h
      · exact iht (fun x hx => hMem x (List.mem_append_left _ hx))
          (fun x hx => hSites x (List.mem_append_left _ hx)) hSel.1 hLay.1 t h
      · exact ihe (fun x hx => hMem x (List.mem_append_right _ hx))
          (fun x hx => hSites x (List.mem_append_right _ hx)) hSel.2 hLay.2 t h
  case forLoop _ _ _ b ih =>
      intro hMem hSites hSel hLay t h
      simp only [unrollHMatTagged, List.mem_flatten] at h
      obtain ⟨xs, hxs, ht⟩ := h
      rw [List.eq_of_mem_replicate hxs] at ht
      exact ih hMem hSites hSel hLay t ht
  case pipelinedLoop _ _ _ p s0 s1 ep ihp ih0 ih1 ihe =>
      intro hMem hSites hSel hLay t h
      simp only [HStmt.smemWaveSelOk, HStmt.storeLayoutsOk, Bool.and_eq_true] at hSel hLay
      simp only [unrollHMatTagged, List.mem_append, List.mem_flatten] at h
      rcases h with (hp | ⟨xs, hxs, h01⟩) | hep
      · exact ihp (fun x hx => hMem x (by simp [HStmt.smemOps, hx]))
          (fun x hx => hSites x (by simp [HStmt.storeSites, hx])) hSel.1.1.1 hLay.1.1.1 t hp
      · rw [List.eq_of_mem_replicate hxs] at h01
        simp only [List.mem_append] at h01
        rcases h01 with h0 | h1
        · exact ih0 (fun x hx => hMem x (by simp [HStmt.smemOps, hx]))
            (fun x hx => hSites x (by simp [HStmt.storeSites, hx])) hSel.1.1.2 hLay.1.1.2 t h0
        · exact ih1 (fun x hx => hMem x (by simp [HStmt.smemOps, hx]))
            (fun x hx => hSites x (by simp [HStmt.storeSites, hx])) hSel.1.2 hLay.1.2 t h1
      · exact ihe (fun x hx => hMem x (by simp [HStmt.smemOps, hx]))
          (fun x hx => hSites x (by simp [HStmt.storeSites, hx])) hSel.2 hLay.2 t hep
  case stageToSmem id src st _ =>
      intro hMem _ _ _ t h
      simp only [unrollHMatTagged, List.mem_singleton] at h; cases h
      have hInBody : (id, st, true, false) ∈ hk.body.smemOps := hMem _ (by simp [HStmt.smemOps])
      have ⟨hNw, hSingle⟩ := smemLayoutSafe_stage_singleBytes hSafe hInBody
      refine ⟨hMatStageToSmemWaveOp_local hk.smemTiles NW id st src, ?_, ?_, ?_, ?_⟩
      · refine ⟨hInBody, ?_, ?_⟩
        · intro w a ha
          rcases ha with ha | ha <;>
          · simp only [hMatStageToSmemWaveOp, accessByteRange, Bool.false_eq_true, ↓reduceIte] at ha ⊢
            have hw := w.isLt
            have hMul : 512 * (w.val + 1) ≤ 512 * NW := Nat.mul_le_mul_left 512 hw
            omega
        · intro w a ha
          rcases ha with ha | ha <;> simpa only [hMatStageToSmemWaveOp] using ha
      · exact trivial
      · intro w a h'; simpa [hMatStageToSmemWaveOp] using h'
      · intro w a h'; simpa [hMatStageToSmemWaveOp] using h'
  case tilePackBf16ToSmem id src st =>
      intro hMem _ _ _ t h
      simp only [unrollHMatTagged, List.mem_singleton] at h; cases h
      have hInBody : (id, st, true, true) ∈ hk.body.smemOps := hMem _ (by simp [HStmt.smemOps])
      refine ⟨hMatPackBf16WaveOp_local hk.smemTiles NW id st src, ?_, ?_, ?_, ?_⟩
      · refine ⟨hInBody, ?_, ?_⟩
        · intro w a ha
          simp only [hMatPackBf16WaveOp] at ha
          rcases ha with ⟨ele, hele, l, rfl⟩ | ⟨ele, hele, l, rfl⟩ <;>
          · simp only [accessByteRange, ↓reduceIte]
            have hw := w.isLt
            have hBase : 32 * (l.val / 16) + (((l.val / 8) % 2 ^^^ l.val / 16) * 16 + 4 * ((l.val / 2) % 4)) < 64 := by
              revert l; decide
            rcases Nat.mod_two_eq_zero_or_one l.val with hp | hp <;>
              simp only [packBf16LaneOff, hp] <;> omega
        · intro w a ha
          rcases ha with ha | ha <;> simpa only [hMatPackBf16WaveOp] using ha
      · exact trivial
      · intro w a h'; simpa [hMatPackBf16WaveOp] using h'
      · intro w a h'; simpa [hMatPackBf16WaveOp] using h'
  case loadFromSmem dst id st _ sel =>
      intro hMem _ hSel _ t h
      simp only [unrollHMatTagged, List.mem_singleton] at h; cases h
      have hInBody : (id, st, false, false) ∈ hk.body.smemOps := hMem _ (by simp [HStmt.smemOps])
      have ⟨hNw, hSingle⟩ := smemLayoutSafe_stage_singleBytes hSafe hInBody
      simp only [HStmt.smemWaveSelOk] at hSel
      refine ⟨hMatLoadFromSmemWaveOp_local hk.smemTiles NW dst id st sel hSel hSingle, ?_, ?_, ?_, ?_⟩
      · intro w a h'; simpa [hMatLoadFromSmemWaveOp] using h'
      · refine ⟨hInBody, ?_⟩
        intro w a ha
        simpa only [hMatLoadFromSmemWaveOp, accessByteRange, Bool.false_eq_true, ↓reduceIte] using ha
      · intro w a h'; simpa [hMatLoadFromSmemWaveOp] using h'
      · intro w a h'; simpa [hMatLoadFromSmemWaveOp] using h'
  case loadMatrixTile _ tid _ _ _ _ _ _ _ _ _ =>
      intro _ _ _ _ t h
      simp only [unrollHMatTagged, List.mem_singleton] at h; cases h
      refine ⟨hMatLoadMatrixWaveOp_local env tid, ?_, ?_, ?_, ?_⟩
      · intro _ _ h'; simpa [hMatLoadMatrixWaveOp] using h'
      · intro _ _ h'; simpa [hMatLoadMatrixWaveOp] using h'
      · intro _ _ h'; simpa [hMatLoadMatrixWaveOp] using h'
      · intro _ _ ha; exact ha
  case storeMatrixTile srcAcc tid ldParamId _ _ _ lay =>
      intro _ hSites _ hLay t h
      simp only [unrollHMatTagged, List.mem_singleton] at h; cases h
      simp only [HStmt.storeLayoutsOk] at hLay
      have hSite : (tid, ldParamId, lay) ∈ sites := hSites _ (by simp [HStmt.storeSites])
      refine ⟨hMatStoreMatrixWaveOp_local env srcAcc tid ldParamId lay, ?_, ?_, ?_, ?_⟩
      · intro _ _ h'; simpa [hMatStoreMatrixWaveOp] using h'
      · intro _ _ h'; simpa [hMatStoreMatrixWaveOp] using h'
      · refine ⟨hLay, hSite, ?_, ?_⟩
        · intro w a ha
          simp only [hMatStoreMatrixWaveOp] at ha
          rcases ha with ⟨ele, hele, l, rfl⟩ | ⟨ele, hele, l, rfl⟩ <;>
            exact (env.hbmWriteBoundsOk tid ldParamId lay hSite).2.2 ele w l hele
        · intro w a ha
          rcases ha with ha | ha <;> simpa [hMatStoreMatrixWaveOp] using ha
      · exact trivial
  all_goals
    intro _ _ _ _ t h
    simp only [unrollHMatTagged, List.mem_singleton] at h; cases h
    refine ⟨hMatPrivWaveOp_local _, ?_, ?_, ?_, ?_⟩
    · intro _ _ h'; simpa [hMatPrivWaveOp] using h'
    · intro _ _ h'; simpa [hMatPrivWaveOp] using h'
    · intro _ _ h'; simpa [hMatPrivWaveOp] using h'
    · intro _ _ h'; simpa [hMatPrivWaveOp] using h'

/-- Two valid tagged wave ops whose tags do not conflict satisfy `OpsDisjoint` for `w₁ ≠ w₂`. -/
def TagsCompatible {NW : Nat} (t₁ t₂ : TaggedWaveOp NW) : Prop :=
  (∀ id st p, t₁.smemWrite? = some (id, st, p) → t₂.smemRead? ≠ some (id, st)) ∧
  (∀ id st p, t₂.smemWrite? = some (id, st, p) → t₁.smemRead? ≠ some (id, st)) ∧
  (∀ tid ld₁ lay₁, t₁.hbmWrite? = some (tid, ld₁, lay₁) → t₂.hbmReadTid? ≠ some tid) ∧
  (∀ tid ld₂ lay₂, t₂.hbmWrite? = some (tid, ld₂, lay₂) → t₁.hbmReadTid? ≠ some tid) ∧
  (∀ tid ld₁ lay₁ ld₂ lay₂,
    t₁.hbmWrite? = some (tid, ld₁, lay₁) →
    t₂.hbmWrite? = some (tid, ld₂, lay₂) →
    storeSigOf tid ld₁ lay₁ = storeSigOf tid ld₂ lay₂)

omit [OpLean.Lang.HwFp] in
lemma packBf16BaseOff_lt64_bb (l : Fin 32) :
    32 * (l.val / 16) + (((l.val / 8) % 2 ^^^ l.val / 16) * 16 + 4 * ((l.val / 2) % 4)) < 64 := by
  revert l; decide

omit [OpLean.Lang.HwFp] in
lemma packBf16BaseOff_inj_bb (l₁ l₂ : Fin 32) (hPar : l₁.val % 2 = l₂.val % 2)
    (hOff : 32 * (l₁.val / 16) + (((l₁.val / 8) % 2 ^^^ l₁.val / 16) * 16 + 4 * ((l₁.val / 2) % 4)) =
            32 * (l₂.val / 16) + (((l₂.val / 8) % 2 ^^^ l₂.val / 16) * 16 + 4 * ((l₂.val / 2) % 4))) :
    l₁ = l₂ := by
  revert l₁ l₂ hPar hOff; decide

omit [OpLean.Lang.HwFp] in
lemma packBf16LaneOff_inj_bb {NW : Nat} {w₁ w₂ : Fin NW} {e₁ e₂ : Nat} (he1 : e₁ < 8) (he2 : e₂ < 8)
    {l₁ l₂ : Fin 32}
    (heq : 64 * e₁ + packBf16LaneOff NW w₁.val l₁ = 64 * e₂ + packBf16LaneOff NW w₂.val l₂) :
    w₁ = w₂ ∧ e₁ = e₂ ∧ l₁ = l₂ := by
  have hb1 := packBf16BaseOff_lt64_bb l₁
  have hb2 := packBf16BaseOff_lt64_bb l₂
  have hw1 := w₁.isLt; have hw2 := w₂.isLt
  have hPar : l₁.val % 2 = l₂.val % 2 := by
    by_contra hne
    rcases Nat.mod_two_eq_zero_or_one l₁.val with h1 | h1 <;>
      rcases Nat.mod_two_eq_zero_or_one l₂.val with h2 | h2
    · omega
    · simp only [packBf16LaneOff, h1, h2] at heq; omega
    · simp only [packBf16LaneOff, h1, h2] at heq; omega
    · omega
  have hStrip : 512 * w₁.val + (64 * e₁ + (32 * (l₁.val / 16) + (((l₁.val / 8) % 2 ^^^ l₁.val / 16) * 16 + 4 * ((l₁.val / 2) % 4)))) =
      512 * w₂.val + (64 * e₂ + (32 * (l₂.val / 16) + (((l₂.val / 8) % 2 ^^^ l₂.val / 16) * 16 + 4 * ((l₂.val / 2) % 4)))) := by
    simp only [packBf16LaneOff, hPar] at heq; omega
  have hw : w₁.val = w₂.val := by omega
  have he : e₁ = e₂ := by omega
  have hL := packBf16BaseOff_inj_bb l₁ l₂ hPar (by omega)
  exact ⟨Fin.ext hw, he, hL⟩

omit [OpLean.Lang.HwFp] in
theorem smemWriteRead_disjoint_half {hk : HKernel} {NW : Nat} {sites : List (Nat × Nat × MatrixTileSpec)} {env : HMatUnrollEnv NW sites}
    (hSafe : SmemLayoutSafe hk.smemTiles NW hk.body = true)
    {t₁ t₂ : TaggedWaveOp NW} (hV₁ : TagFpOk hk NW env t₁) (hV₂ : TagFpOk hk NW env t₂)
    (hS12 : ∀ id st p, t₁.smemWrite? = some (id, st, p) → t₂.smemRead? ≠ some (id, st))
    {w₁ w₂ : Fin NW} (hwNe : w₁ ≠ w₂) {a : Nat} :
    ¬ (t₁.op.writeSmem w₁ a ∧ (t₂.op.readSmem w₂ a ∨ t₂.op.writeSmem w₂ a)) := by
  rintro ⟨hw1, hrw2⟩
  rcases hV₁ with ⟨hSW₁, _, _, _⟩
  rcases hV₂ with ⟨hSW₂, hSR₂, _, _⟩
  cases h1 : t₁.smemWrite? with
  | none => simp only [h1] at hSW₁; exact hSW₁ w₁ a hw1
  | some sw₁ =>
      rcases sw₁ with ⟨id₁, st₁, p₁⟩
      simp only [h1] at hSW₁
      have hRange₁ := hSW₁.2.1 w₁ a (Or.inl hw1)
      rcases hrw2 with hr2 | hw2
      · cases h2r : t₂.smemRead? with
        | some sr₂ =>
            rcases sr₂ with ⟨id₂, st₂⟩
            simp only [h2r] at hSR₂
            have hRange₂ := hSR₂.2 w₂ a hr2
            have hTagNe : (id₁, st₁) ≠ (id₂, st₂) := by
              intro hEq; cases hEq; exact hS12 id₁ st₁ p₁ h1 h2r
            rcases smemLayoutSafe_distinct_tags_disjoint hSafe hSW₁.1 hSR₂.1 hTagNe with h12 | h21 <;>
              omega
        | none =>
            cases h2w : t₂.smemWrite? with
            | none => simp only [h2r, h2w] at hSR₂; exact hSR₂ w₂ a hr2
            | some sw₂ =>
                rcases sw₂ with ⟨id₂, st₂, p₂⟩
                simp only [h2w] at hSW₂
                by_cases hTag : (id₁, st₁) = (id₂, st₂)
                · cases hTag
                  have hp : p₁ = p₂ := by
                    cases p₁ <;> cases p₂
                    · rfl
                    · exact smemLayoutSafe_no_mixed_pack_same_tag hSafe hSW₂.1 hSW₁.1
                    · exact (smemLayoutSafe_no_mixed_pack_same_tag hSafe hSW₁.1 hSW₂.1).symm
                    · rfl
                  subst hp
                  cases p₁
                  · simp only [Bool.false_eq_true, ↓reduceIte] at hSW₁ hSW₂
                    have hA := hSW₁.2.2 w₁ a (Or.inl hw1)
                    have hB := hSW₂.2.2 w₂ a (Or.inr hr2)
                    have hwne : w₁.val ≠ w₂.val := fun h => hwNe (Fin.ext h)
                    omega
                  · simp only [↓reduceIte] at hSW₁ hSW₂
                    obtain ⟨e₁, he₁, l₁, hEq₁⟩ := hSW₁.2.2 w₁ a (Or.inl hw1)
                    obtain ⟨e₂, he₂, l₂, hEq₂⟩ := hSW₂.2.2 w₂ a (Or.inr hr2)
                    have hInj := @packBf16LaneOff_inj_bb NW w₁ w₂ e₁ e₂ he₁ he₂ l₁ l₂ (by omega)
                    exact hwNe hInj.1
                · have hRange₂ := hSW₂.2.1 w₂ a (Or.inr hr2)
                  rcases smemLayoutSafe_distinct_tags_disjoint hSafe hSW₁.1 hSW₂.1 hTag with h12 | h21 <;>
                    omega
      · cases h2w : t₂.smemWrite? with
        | none => simp only [h2w] at hSW₂; exact hSW₂ w₂ a hw2
        | some sw₂ =>
            rcases sw₂ with ⟨id₂, st₂, p₂⟩
            simp only [h2w] at hSW₂
            by_cases hTag : (id₁, st₁) = (id₂, st₂)
            · cases hTag
              have hp : p₁ = p₂ := by
                cases p₁ <;> cases p₂
                · rfl
                · exact smemLayoutSafe_no_mixed_pack_same_tag hSafe hSW₂.1 hSW₁.1
                · exact (smemLayoutSafe_no_mixed_pack_same_tag hSafe hSW₁.1 hSW₂.1).symm
                · rfl
              subst hp
              cases p₁
              · simp only [Bool.false_eq_true, ↓reduceIte] at hSW₁ hSW₂
                have hA := hSW₁.2.2 w₁ a (Or.inl hw1)
                have hB := hSW₂.2.2 w₂ a (Or.inl hw2)
                have hwne : w₁.val ≠ w₂.val := fun h => hwNe (Fin.ext h)
                omega
              · simp only [↓reduceIte] at hSW₁ hSW₂
                obtain ⟨e₁, he₁, l₁, hEq₁⟩ := hSW₁.2.2 w₁ a (Or.inl hw1)
                obtain ⟨e₂, he₂, l₂, hEq₂⟩ := hSW₂.2.2 w₂ a (Or.inl hw2)
                have hInj := @packBf16LaneOff_inj_bb NW w₁ w₂ e₁ e₂ he₁ he₂ l₁ l₂ (by omega)
                exact hwNe hInj.1
            · have hRange₂ := hSW₂.2.1 w₂ a (Or.inl hw2)
              rcases smemLayoutSafe_distinct_tags_disjoint hSafe hSW₁.1 hSW₂.1 hTag with h12 | h21 <;>
                omega

omit [OpLean.Lang.HwFp] in
theorem gmemWriteRead_disjoint_half {hk : HKernel} {NW : Nat} {sites : List (Nat × Nat × MatrixTileSpec)} {env : HMatUnrollEnv NW sites}
    {t₁ t₂ : TaggedWaveOp NW} (hV₁ : TagFpOk hk NW env t₁) (hV₂ : TagFpOk hk NW env t₂)
    (hG12 : ∀ tid ld₁ lay₁, t₁.hbmWrite? = some (tid, ld₁, lay₁) → t₂.hbmReadTid? ≠ some tid)
    (hGW_eq : ∀ tid ld₁ lay₁ ld₂ lay₂,
      t₁.hbmWrite? = some (tid, ld₁, lay₁) → t₂.hbmWrite? = some (tid, ld₂, lay₂) →
      storeSigOf tid ld₁ lay₁ = storeSigOf tid ld₂ lay₂)
    {w₁ w₂ : Fin NW} (hwNe : w₁ ≠ w₂) {a : BitVec 64} :
    ¬ (t₁.op.writeGmem w₁ a ∧ (t₂.op.readGmem w₂ a ∨ t₂.op.writeGmem w₂ a)) := by
  rintro ⟨hw1, hrw2⟩
  rcases hV₁ with ⟨_, _, hGW₁, _⟩
  rcases hV₂ with ⟨_, _, hGW₂, hGR₂⟩
  cases h1 : t₁.hbmWrite? with
  | none => simp only [h1] at hGW₁; exact hGW₁ w₁ a hw1
  | some gw1 =>
      rcases gw1 with ⟨tid₁, ld₁, lay₁⟩
      simp only [h1] at hGW₁
      have hReg₁ := hGW₁.2.2.1 w₁ a (Or.inl hw1)
      have hCheckStorePair : ∀ {ld₂ : Nat} {lay₂ : MatrixTileSpec},
          t₂.hbmWrite? = some (tid₁, ld₂, lay₂) →
          storeLayoutCanonical lay₂ = true →
          (tid₁, ld₂, lay₂) ∈ sites →
          (∀ w a, (t₂.op.writeGmem w a ∨ t₂.op.readGmem w a) →
            ∃ ele < 8, ∃ l : Fin 32,
              a = env.ptrs tid₁ + BitVec.ofNat 64
                (matStoreWgRowByteOff (evalStoreRowBase lay₂ env.wgX env.wgY NW env.u32s)
                  (evalStoreColBase lay₂ env.wgX NW) NW (env.u32s ld₂).toNat ele lay₂ w l)) →
          (t₂.op.writeGmem w₂ a ∨ t₂.op.readGmem w₂ a) → False := by
        intro ld₂ lay₂ h2w hCan2 hSite2 hOff2 ha2
        have hSig := hGW_eq tid₁ ld₁ lay₁ ld₂ lay₂ h1 h2w
        simp only [storeSigOf, Prod.mk.injEq] at hSig
        rcases hSig with ⟨_, hSameRow, hSameCol, hSameDiv, hSameMode, hSameLd⟩
        -- Same-epoch stores to one tensor share `ldParamId`, so `t₂`'s own store site
        -- `(tid₁, ld₂, lay₂) ∈ sites` is the site whose bounds are needed below.
        subst hSameLd
        have hCan1 := hGW₁.1
        simp only [storeLayoutCanonical, Bool.and_eq_true, decide_eq_true_eq] at hCan1 hCan2
        rcases hCan1 with ⟨⟨⟨⟨h1a, h1b⟩, h1c⟩, h1d⟩, h1e⟩
        rcases hCan2 with ⟨⟨⟨⟨_, _⟩, _⟩, h2d⟩, h2e⟩
        obtain ⟨e₁, he₁, l₁, hEq₁⟩ := hGW₁.2.2.2 w₁ a (Or.inl hw1)
        obtain ⟨e₂, he₂, l₂, hEq₂⟩ := hOff2 w₂ a ha2
        have hB1 := env.hbmWriteBoundsOk tid₁ ld₁ lay₁ hGW₁.2.1
        have hB2 := env.hbmWriteBoundsOk tid₁ ld₁ lay₂ hSite2
        have hLt1 := matStoreWgRowByteOff_lt64 l₁ he₁ (hB1.2.1 w₁)
        have hLt2 := matStoreWgRowByteOff_lt64 l₂ he₂ (hB2.2.1 w₂)
        have hNatEq := bv64_add_ofNat_inj_bridge hLt1 hLt2 (hEq₁.symm.trans hEq₂)
        exact matStoreWgRowByteOff_diff_wave_ne lay₁ lay₂ hSameRow hSameCol hSameDiv hSameMode
          ⟨h1a, h1b, h1c⟩ ⟨h1d, h1e⟩ ⟨h2d, h2e⟩ env.u32s hB1.1 hB2.1 hwNe he₁ he₂ hNatEq
      rcases hrw2 with hr2 | hw2
      · cases h2r : t₂.hbmReadTid? with
        | some tid₂ =>
            simp only [h2r] at hGR₂
            have hReg₂ := hGR₂ w₂ a hr2
            have hNeTid : tid₁ ≠ tid₂ := fun h => by subst h; exact hG12 tid₁ ld₁ lay₁ h1 h2r
            exact env.tidDisjoint tid₁ tid₂ a hNeTid ⟨hReg₁, hReg₂⟩
        | none =>
            cases h2w : t₂.hbmWrite? with
            | none => simp only [h2r, h2w] at hGR₂; exact hGR₂ w₂ a hr2
            | some gw2 =>
                rcases gw2 with ⟨tid₂, ld₂, lay₂⟩
                simp only [h2w] at hGW₂
                by_cases hSameTid : tid₁ = tid₂
                · subst hSameTid
                  exact hCheckStorePair h2w hGW₂.1 hGW₂.2.1 hGW₂.2.2.2 (Or.inr hr2)
                · exact env.tidDisjoint tid₁ tid₂ a hSameTid ⟨hReg₁, hGW₂.2.2.1 w₂ a (Or.inr hr2)⟩
      · cases h2w : t₂.hbmWrite? with
        | none => simp only [h2w] at hGW₂; exact hGW₂ w₂ a hw2
        | some gw2 =>
            rcases gw2 with ⟨tid₂, ld₂, lay₂⟩
            simp only [h2w] at hGW₂
            by_cases hSameTid : tid₁ = tid₂
            · subst hSameTid
              exact hCheckStorePair h2w hGW₂.1 hGW₂.2.1 hGW₂.2.2.2 (Or.inl hw2)
            · exact env.tidDisjoint tid₁ tid₂ a hSameTid ⟨hReg₁, hGW₂.2.2.1 w₂ a (Or.inl hw2)⟩

omit [OpLean.Lang.HwFp] in
/-- Operations whose footprints satisfy compatible tags have disjoint footprints on distinct
waves. Only the footprint part `TagFpOk` of the tags is used. -/
theorem tagFpOk_opsDisjoint {hk : HKernel} {NW : Nat} {sites : List (Nat × Nat × MatrixTileSpec)} {env : HMatUnrollEnv NW sites}
    (hSafe : SmemLayoutSafe hk.smemTiles NW hk.body = true)
    {t₁ t₂ : TaggedWaveOp NW} (hV₁ : TagFpOk hk NW env t₁) (hV₂ : TagFpOk hk NW env t₂)
    (hComp : TagsCompatible t₁ t₂) {w₁ w₂ : Fin NW} (hwNe : w₁ ≠ w₂) :
    OpsDisjoint t₁.op w₁ t₂.op w₂ := by
  refine ⟨hwNe,
    fun _ => smemWriteRead_disjoint_half hSafe hV₁ hV₂ hComp.1 hwNe,
    fun _ => smemWriteRead_disjoint_half hSafe hV₂ hV₁ hComp.2.1 hwNe.symm,
    fun _ => gmemWriteRead_disjoint_half hV₁ hV₂ hComp.2.2.1 hComp.2.2.2.2 hwNe,
    fun _ => gmemWriteRead_disjoint_half hV₂ hV₁ hComp.2.2.2.1 (fun tid ld₂ lay₂ ld₁ lay₁ h2 h1 =>
      (hComp.2.2.2.2 tid ld₁ lay₁ ld₂ lay₂ h1 h2).symm) hwNe.symm⟩

omit [OpLean.Lang.HwFp] in
theorem validTaggedOp_opsDisjoint {hk : HKernel} {NW : Nat} {sites : List (Nat × Nat × MatrixTileSpec)} {env : HMatUnrollEnv NW sites}
    (hSafe : SmemLayoutSafe hk.smemTiles NW hk.body = true)
    {t₁ t₂ : TaggedWaveOp NW} (hV₁ : ValidTaggedOp hk NW env t₁) (hV₂ : ValidTaggedOp hk NW env t₂)
    (hComp : TagsCompatible t₁ t₂) {w₁ w₂ : Fin NW} (hwNe : w₁ ≠ w₂) :
    OpsDisjoint t₁.op w₁ t₂.op w₂ :=
  tagFpOk_opsDisjoint hSafe hV₁.fpOk hV₂.fpOk hComp hwNe

-- ===========================================================================
-- 7. Linear SMEM/HBM Epoch Checkers & Main `checkBarrierDiscipline` Reduction Theorem
-- ===========================================================================

def stepTaggedSmem {NW : Nat} (st : SmemEpochState) :
    TaggedProgItem NW → Option SmemEpochState
  | .barrier => some ([], [])
  | .atomic t =>
      match t.smemWrite?, t.smemRead? with
      | some (id, s, _), none =>
          if smemTagIn (id, s) st.2 then none else some (smemAddTag (id, s) st.1, st.2)
      | none, some (id, s) =>
          if smemTagIn (id, s) st.1 then none else some (st.1, smemAddTag (id, s) st.2)
      | none, none => some st
      | some _, some _ => none

def stepTaggedHbm {NW : Nat} (st : HbmEpochState) :
    TaggedProgItem NW → Option HbmEpochState
  | .barrier => some ([], [])
  | .atomic t =>
      match t.hbmWrite?, t.hbmReadTid? with
      | some (tid, ld, lay), none =>
          let sig := storeSigOf tid ld lay
          if !storeLayoutCanonical lay || !(st.1.all (fun s => !(s.1 == tid) || s == sig)) ||
              hbmTidIn tid st.2
          then none else some (hbmAddSig sig st.1, st.2)
      | none, some tid =>
          if st.1.any (·.1 == tid) then none else some (st.1, hbmAddTid tid st.2)
      | none, none => some st
      | some _, some _ => none

def checkUnrolledSmem {NW : Nat} (st : SmemEpochState) :
    List (TaggedProgItem NW) → Option SmemEpochState
  | [] => some st
  | x :: rest => (stepTaggedSmem st x).bind (fun st' => checkUnrolledSmem st' rest)

def checkUnrolledHbm {NW : Nat} (st : HbmEpochState) :
    List (TaggedProgItem NW) → Option HbmEpochState
  | [] => some st
  | x :: rest => (stepTaggedHbm st x).bind (fun st' => checkUnrolledHbm st' rest)

omit [OpLean.Lang.HwFp] in
theorem checkUnrolledSmem_append {NW : Nat} (st : SmemEpochState)
    (xs ys : List (TaggedProgItem NW)) :
    checkUnrolledSmem st (xs ++ ys) = (checkUnrolledSmem st xs).bind (fun st' => checkUnrolledSmem st' ys) := by
  induction xs generalizing st with
  | nil => simp [checkUnrolledSmem]
  | cons x rest ih =>
      simp only [List.cons_append, checkUnrolledSmem, Option.bind]
      cases stepTaggedSmem st x with
      | none => rfl
      | some st' => exact ih st'

omit [OpLean.Lang.HwFp] in
theorem checkUnrolledHbm_append {NW : Nat} (st : HbmEpochState)
    (xs ys : List (TaggedProgItem NW)) :
    checkUnrolledHbm st (xs ++ ys) = (checkUnrolledHbm st xs).bind (fun st' => checkUnrolledHbm st' ys) := by
  induction xs generalizing st with
  | nil => simp [checkUnrolledHbm]
  | cons x rest ih =>
      simp only [List.cons_append, checkUnrolledHbm, Option.bind]
      cases stepTaggedHbm st x with
      | none => rfl
      | some st' => exact ih st'

omit [OpLean.Lang.HwFp] in
theorem stepTaggedSmem_mono {NW : Nat} {x : TaggedProgItem NW}
    {stA stB stB' : SmemEpochState} (hSub : PairSub stA stB) (hB : stepTaggedSmem stB x = some stB') :
    ∃ stA', stepTaggedSmem stA x = some stA' ∧ PairSub stA' stB' := by
  cases x with
  | barrier => cases hB; exact ⟨([], []), rfl, pairSub_refl _⟩
  | atomic t =>
      simp only [stepTaggedSmem] at hB ⊢
      cases hsw : t.smemWrite? with
      | none =>
          cases hsr : t.smemRead? with
          | none => simp only [hsw, hsr] at hB ⊢; cases hB; exact ⟨stA, rfl, hSub⟩
          | some sr =>
              simp only [hsw, hsr] at hB ⊢
              split at hB
              · cases hB
              · cases hB; rename_i hNotB
                have hNotA : smemTagIn sr stA.1 = false := by
                  by_contra hT; simp only [Bool.not_eq_false] at hT
                  rw [smemTagIn, List.any_eq_true] at hT
                  obtain ⟨y, hy, hyEq⟩ := hT; have hyEq' := beq_iff_eq.mp hyEq; subst y
                  have : smemTagIn sr stB.1 = true := List.any_eq_true.mpr ⟨_, hSub.1 _ hy, by simp⟩
                  exact absurd this hNotB
                rw [hNotA]; refine ⟨_, rfl, hSub.1, fun z hz => ?_⟩
                rw [mem_smemAddTag] at hz ⊢; rcases hz with rfl | hz; exact Or.inl rfl; exact Or.inr (hSub.2 z hz)
      | some sw =>
          cases hsr : t.smemRead? with
          | none =>
              simp only [hsw, hsr] at hB ⊢
              split at hB
              · cases hB
              · cases hB; rename_i hNotB
                have hNotA : smemTagIn (sw.1, sw.2.1) stA.2 = false := by
                  by_contra hT; simp only [Bool.not_eq_false] at hT
                  rw [smemTagIn, List.any_eq_true] at hT
                  obtain ⟨y, hy, hyEq⟩ := hT; have hyEq' := beq_iff_eq.mp hyEq; subst y
                  have : smemTagIn (sw.1, sw.2.1) stB.2 = true := List.any_eq_true.mpr ⟨_, hSub.2 _ hy, by simp⟩
                  exact absurd this hNotB
                rw [hNotA]; refine ⟨_, rfl, (fun z hz => ?_), hSub.2⟩
                rw [mem_smemAddTag] at hz ⊢; rcases hz with rfl | hz; exact Or.inl rfl; exact Or.inr (hSub.1 z hz)
          | some sr => simp only [hsw, hsr] at hB; cases hB

omit [OpLean.Lang.HwFp] in
theorem stepTaggedHbm_mono {NW : Nat} {x : TaggedProgItem NW}
    {stA stB stB' : HbmEpochState} (hSub : PairSub stA stB) (hB : stepTaggedHbm stB x = some stB') :
    ∃ stA', stepTaggedHbm stA x = some stA' ∧ PairSub stA' stB' := by
  cases x with
  | barrier => cases hB; exact ⟨([], []), rfl, pairSub_refl _⟩
  | atomic t =>
      simp only [stepTaggedHbm] at hB ⊢
      cases hhw : t.hbmWrite? with
      | none =>
          cases hhr : t.hbmReadTid? with
          | none => simp only [hhw, hhr] at hB ⊢; cases hB; exact ⟨stA, rfl, hSub⟩
          | some tid =>
              simp only [hhw, hhr] at hB ⊢
              split at hB
              · cases hB
              · cases hB; rename_i hNotB
                have hNotA : stA.1.any (·.1 == tid) = false := by
                  by_contra hT; simp only [Bool.not_eq_false] at hT
                  rw [List.any_eq_true] at hT; obtain ⟨y, hy, hyEq⟩ := hT
                  have : stB.1.any (·.1 == tid) = true := List.any_eq_true.mpr ⟨y, hSub.1 y hy, hyEq⟩
                  exact absurd this hNotB
                rw [hNotA]; refine ⟨_, rfl, hSub.1, fun z hz => ?_⟩
                rw [mem_hbmAddTid] at hz ⊢; rcases hz with rfl | hz; exact Or.inl rfl; exact Or.inr (hSub.2 z hz)
      | some hw =>
          rcases hw with ⟨tid, ld, lay⟩
          cases hhr : t.hbmReadTid? with
          | none =>
              simp only [hhw, hhr] at hB ⊢
              split at hB
              · cases hB
              · cases hB; rename_i hNotB
                have hLayOk' : storeLayoutCanonical lay = true := by
                  by_contra hF; simp [Bool.eq_false_iff.mpr hF] at hNotB
                have hCompatB : stB.1.all (fun s => !(s.1 == tid) || s == storeSigOf tid ld lay) = true := by
                  by_contra hF; simp [Bool.eq_false_iff.mpr hF] at hNotB
                have hCompat : stA.1.all (fun s => !(s.1 == tid) || s == storeSigOf tid ld lay) = true := by
                  rw [List.all_eq_true]; intro s hs; exact (List.all_eq_true.mp hCompatB) s (hSub.1 s hs)
                have hNotRsB : hbmTidIn tid stB.2 = false := by by_contra hF; simp [hF] at hNotB
                have hN : hbmTidIn tid stA.2 = false := by
                  by_contra hT; simp only [Bool.not_eq_false] at hT
                  rw [hbmTidIn, List.any_eq_true] at hT; obtain ⟨y, hy, hyEq⟩ := hT
                  have hyEq' := beq_iff_eq.mp hyEq; subst y
                  have : hbmTidIn tid stB.2 = true := List.any_eq_true.mpr ⟨_, hSub.2 _ hy, by simp⟩
                  simp_all
                simp only [hLayOk', hCompat, hN, Bool.not_true, Bool.not_false, Bool.or_self, ↓reduceIte]
                refine ⟨_, rfl, (fun z hz => ?_), hSub.2⟩
                rw [mem_hbmAddSig] at hz ⊢; rcases hz with rfl | hz; exact Or.inl rfl; exact Or.inr (hSub.1 z hz)
          | some hr => simp only [hhw, hhr] at hB; cases hB

omit [OpLean.Lang.HwFp] in
theorem checkUnrolledSmem_mono {NW : Nat} {xs : List (TaggedProgItem NW)} :
    ∀ {stA stB stB' : SmemEpochState}, PairSub stA stB → checkUnrolledSmem stB xs = some stB' →
      ∃ stA', checkUnrolledSmem stA xs = some stA' ∧ PairSub stA' stB' := by
  induction xs with
  | nil => intro _ _ _ hSub h; cases h; exact ⟨_, rfl, hSub⟩
  | cons x rest ih =>
      intro stA stB stB' hSub h
      simp only [checkUnrolledSmem, Option.bind] at h ⊢
      cases hx : stepTaggedSmem stB x with
      | none => rw [hx] at h; cases h
      | some stBm =>
          rw [hx] at h
          obtain ⟨stAm, haX, hSubM⟩ := stepTaggedSmem_mono hSub hx
          rw [haX]; exact ih hSubM h

omit [OpLean.Lang.HwFp] in
theorem checkUnrolledHbm_mono {NW : Nat} {xs : List (TaggedProgItem NW)} :
    ∀ {stA stB stB' : HbmEpochState}, PairSub stA stB → checkUnrolledHbm stB xs = some stB' →
      ∃ stA', checkUnrolledHbm stA xs = some stA' ∧ PairSub stA' stB' := by
  induction xs with
  | nil => intro _ _ _ hSub h; cases h; exact ⟨_, rfl, hSub⟩
  | cons x rest ih =>
      intro stA stB stB' hSub h
      simp only [checkUnrolledHbm, Option.bind] at h ⊢
      cases hx : stepTaggedHbm stB x with
      | none => rw [hx] at h; cases h
      | some stBm =>
          rw [hx] at h
          obtain ⟨stAm, haX, hSubM⟩ := stepTaggedHbm_mono hSub hx
          rw [haX]; exact ih hSubM h

omit [OpLean.Lang.HwFp] in
theorem smemCheck_unroll_loop {NW : Nat} (body : List (TaggedProgItem NW))
    {f : SmemEpochState → Option SmemEpochState}
    (hAff : ∃ (k : Bool) (kw kr : List (Nat × Nat)), PairEvalSpec f k kw kr)
    (hfBody : ∀ stA stB stF, PairSub stA stB → f stB = some stF →
      ∃ stA', checkUnrolledSmem stA body = some stA' ∧ PairSub stA' stF)
    {st0 st1 st2 : SmemEpochState} (h1 : f st0 = some st1) (h2 : f st1 = some st2) :
    ∀ n : Nat, ∀ stA, PairSub stA (smemMergeTags st0.1 st2.1, smemMergeTags st0.2 st2.2) →
      PairSub stA st0 →
      ∃ stF, checkUnrolledSmem stA (List.replicate n body).flatten = some stF ∧
        PairSub stF (smemMergeTags st0.1 st2.1, smemMergeTags st0.2 st2.2) := by
  have hIdemp := twoPass_idemp_of_affine hAff h1 h2
  have hSubMerge2 : PairSub st2 (smemMergeTags st0.1 st2.1, smemMergeTags st0.2 st2.2) :=
    ⟨fun x hx => (mem_smemMergeTags _ _ _).mpr (Or.inr hx), fun y hy => (mem_smemMergeTags _ _ _).mpr (Or.inr hy)⟩
  have hSub1Merge : PairSub st1 (smemMergeTags st0.1 st2.1, smemMergeTags st0.2 st2.2) :=
    pairSub_trans hIdemp.1 hSubMerge2
  intro n
  cases n with
  | zero =>
      intro stA hSubM _
      exact ⟨stA, by simp [checkUnrolledSmem], hSubM⟩
  | succ k =>
      have hStep : ∀ (m : Nat) (stCur : SmemEpochState), PairSub stCur st1 →
          ∃ stF, checkUnrolledSmem stCur (List.replicate m body).flatten = some stF ∧ PairSub stF st1 := by
        intro m
        induction m with
        | zero => intro stCur hCur; exact ⟨stCur, by simp [checkUnrolledSmem], hCur⟩
        | succ m' ihM =>
            intro stCur hCur
            simp only [List.replicate_succ, List.flatten_cons, checkUnrolledSmem_append, Option.bind]
            obtain ⟨stMid, hM1, hSub2⟩ := hfBody stCur st1 st2 hCur h2
            rw [hM1]
            exact ihM stMid (pairSub_trans hSub2 hIdemp.2)
      intro stA _ hSub0
      simp only [List.replicate_succ, List.flatten_cons, checkUnrolledSmem_append, Option.bind]
      obtain ⟨stMid, hM1, hSub1⟩ := hfBody stA st0 st1 hSub0 h1
      rw [hM1]
      obtain ⟨stF, hF, hSubF⟩ := hStep k stMid hSub1
      exact ⟨stF, hF, pairSub_trans hSubF hSub1Merge⟩

theorem unrollHMatTagged_smem_ok (hk : HKernel) (NW : Nat) {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites) :
    ∀ (s : HStmt) (stA stB stF : SmemEpochState),
      PairSub stA stB → HStmt.checkBarrierEpoch stB s = some stF →
      ∃ stA', checkUnrolledSmem stA (unrollHMatTagged hk NW env s) = some stA' ∧ PairSub stA' stF := by
  intro s
  induction s
  case skip => intro stA _ _ hSub h; cases h; exact ⟨stA, rfl, hSub⟩
  case syncThreads => intro _ _ _ _ h; cases h; exact ⟨([], []), rfl, pairSub_refl _⟩
  case stageToSmem id src st _ =>
      intro stA stB stF hSub h
      have hStep : stepTaggedSmem stB (.atomic { op := hMatStageToSmemWaveOp hk.smemTiles NW id st src, smemWrite? := some (id, st, false) }) = some stF := h
      obtain ⟨stA', ha, hSub'⟩ := stepTaggedSmem_mono hSub hStep
      exact ⟨stA', by simp [unrollHMatTagged, checkUnrolledSmem, Option.bind, ha], hSub'⟩
  case tilePackBf16ToSmem id src st =>
      intro stA stB stF hSub h
      have hStep : stepTaggedSmem stB (.atomic { op := hMatPackBf16WaveOp hk.smemTiles NW id st src, smemWrite? := some (id, st, true) }) = some stF := h
      obtain ⟨stA', ha, hSub'⟩ := stepTaggedSmem_mono hSub hStep
      exact ⟨stA', by simp [unrollHMatTagged, checkUnrolledSmem, Option.bind, ha], hSub'⟩
  case loadFromSmem dst id st _ sel =>
      intro stA stB stF hSub h
      have hStep : stepTaggedSmem stB (.atomic { op := hMatLoadFromSmemWaveOp hk.smemTiles NW dst id st sel, smemRead? := some (id, st) }) = some stF := h
      obtain ⟨stA', ha, hSub'⟩ := stepTaggedSmem_mono hSub hStep
      exact ⟨stA', by simp [unrollHMatTagged, checkUnrolledSmem, Option.bind, ha], hSub'⟩
  case seq a b iha ihb =>
      intro stA stB stF hSub h
      simp only [HStmt.checkBarrierEpoch] at h
      cases h1 : HStmt.checkBarrierEpoch stB a with
      | none => rw [h1] at h; cases h
      | some stM =>
          rw [h1] at h
          obtain ⟨stA1, ha1, hSub1⟩ := iha stA stB stM hSub h1
          obtain ⟨stA2, ha2, hSub2⟩ := ihb stA1 stM stF hSub1 h
          exact ⟨stA2, by simp [unrollHMatTagged, checkUnrolledSmem_append, ha1, ha2], hSub2⟩
  case parGrid _ _ _ b ih => exact ih
  case condBranch _ cid tbr ebr iht ihe =>
      intro stA stB stF hSub h
      simp only [HStmt.checkBarrierEpoch] at h
      cases ht : HStmt.checkBarrierEpoch stB tbr with
      | none => rw [ht] at h; cases h
      | some stT =>
          cases he : HStmt.checkBarrierEpoch stB ebr with
          | none => rw [ht, he] at h; cases h
          | some stE =>
              rw [ht, he] at h; cases h
              simp only [unrollHMatTagged]
              split
              · obtain ⟨stA', ha, hSub'⟩ := iht stA stB stT hSub ht
                exact ⟨stA', ha, pairSub_trans hSub' ⟨fun x hx => (mem_smemMergeTags _ _ _).mpr (Or.inl hx),
                  fun y hy => (mem_smemMergeTags _ _ _).mpr (Or.inl hy)⟩⟩
              · obtain ⟨stA', ha, hSub'⟩ := ihe stA stB stE hSub he
                exact ⟨stA', ha, pairSub_trans hSub' ⟨fun x hx => (mem_smemMergeTags _ _ _).mpr (Or.inr hx),
                  fun y hy => (mem_smemMergeTags _ _ _).mpr (Or.inr hy)⟩⟩
  case forLoop _ id _ b ih =>
      intro stA stB stF hSub h
      simp only [HStmt.checkBarrierEpoch] at h
      cases h1 : HStmt.checkBarrierEpoch stB b with
      | none => simp [h1] at h
      | some st1 =>
          simp only [h1] at h
          cases h2 : HStmt.checkBarrierEpoch st1 b with
          | none => rw [h2] at h; cases h
          | some st2 =>
              simp only [h2] at h; cases h
              have hSubM : PairSub stA (smemMergeTags stB.1 st2.1, smemMergeTags stB.2 st2.2) :=
                pairSub_trans hSub ⟨fun x hx => (mem_smemMergeTags stB.1 st2.1 x).mpr (Or.inl hx),
                  fun y hy => (mem_smemMergeTags stB.2 st2.2 y).mpr (Or.inl hy)⟩
              exact smemCheck_unroll_loop (unrollHMatTagged hk NW env b) (checkBarrierEpoch_affine b)
                (fun a b' f hs hb => ih a b' f hs hb) h1 h2 (env.loopTrips id) stA hSubM hSub
  case pipelinedLoop _ id _ p s0 s1 ep ihp ih0 ih1 ihe =>
      intro stA stB stF hSub h
      simp only [HStmt.checkBarrierEpoch] at h
      cases hp : HStmt.checkBarrierEpoch stB p with
      | none => simp [hp] at h
      | some stP =>
          simp only [hp] at h
          cases h0a : HStmt.checkBarrierEpoch stP s0 with
          | none => rw [h0a] at h; cases h
          | some st0a =>
              rw [h0a] at h
              cases h1a : HStmt.checkBarrierEpoch st0a s1 with
              | none => simp [h1a] at h
              | some st1a =>
                  simp only [h1a] at h
                  cases h0b : HStmt.checkBarrierEpoch st1a s0 with
                  | none => simp [h0b] at h
                  | some st0b =>
                      simp only [h0b] at h
                      cases h1b : HStmt.checkBarrierEpoch st0b s1 with
                      | none => simp [h1b] at h
                      | some st1b =>
                          simp only [h1b] at h
                          cases he0 : HStmt.checkBarrierEpoch stP ep with
                          | none => simp [he0] at h
                          | some stE0 =>
                              cases he1 : HStmt.checkBarrierEpoch st1b ep with
                              | none => simp [he0, he1] at h
                              | some stE1 =>
                                  simp only [he0, he1] at h; cases h
                                  simp only [unrollHMatTagged]; rw [checkUnrolledSmem_append, checkUnrolledSmem_append]
                                  obtain ⟨stPA, hPA, hSubP⟩ := ihp stA stB stP hSub hp
                                  simp only [hPA, Option.bind]
                                  let f01 := fun st => (HStmt.checkBarrierEpoch st s0).bind (fun st' => HStmt.checkBarrierEpoch st' s1)
                                  have hAff01 := checkBarrierEpoch_affine s0
                                  have hAff01' : ∃ (k : Bool) (kw kr : List _), PairEvalSpec f01 k kw kr := by
                                    obtain ⟨k0, w0, r0, s0a⟩ := checkBarrierEpoch_affine s0
                                    obtain ⟨k1, w1, r1, s1a⟩ := checkBarrierEpoch_affine s1
                                    exact ⟨_, _, _, pairEvalSpec_compose s0a s1a⟩
                                  have h11 : f01 stP = some st1a := by simp [f01, h0a, h1a]
                                  have h12 : f01 st1a = some st1b := by simp [f01, h0b, h1b]
                                  have hIdemp := twoPass_idemp_of_affine hAff01' h11 h12
                                  have hBody01 : ∀ stX stY stZ, PairSub stX stY → f01 stY = some stZ →
                                      ∃ stX', checkUnrolledSmem stX (unrollHMatTagged hk NW env s0 ++ unrollHMatTagged hk NW env s1) = some stX' ∧ PairSub stX' stZ := by
                                    intro stX stY stZ hsXY hfYZ
                                    simp only [f01, Option.bind] at hfYZ
                                    cases hy0 : HStmt.checkBarrierEpoch stY s0 with
                                    | none => simp [hy0] at hfYZ
                                    | some sm =>
                                        simp only [hy0] at hfYZ
                                        obtain ⟨sx1, hx1, hs1⟩ := ih0 stX stY sm hsXY hy0
                                        obtain ⟨sx2, hx2, hs2⟩ := ih1 sx1 sm stZ hs1 hfYZ
                                        exact ⟨sx2, by simp [checkUnrolledSmem_append, hx1, hx2], hs2⟩
                                  cases hn : env.loopTrips id with
                                  | zero =>
                                      simp only [List.replicate_zero, List.flatten_nil, checkUnrolledSmem, Option.bind]
                                      obtain ⟨stEA, hEA, hSubEA⟩ := ihe stPA stP stE0 hSubP he0
                                      exact ⟨stEA, hEA, pairSub_trans hSubEA
                                        ⟨fun x hx => (mem_smemMergeTags _ _ _).mpr (Or.inl hx),
                                         fun y hy => (mem_smemMergeTags _ _ _).mpr (Or.inl hy)⟩⟩
                                  | succ k =>
                                      have hStepPos : ∀ m stCur, PairSub stCur st1a →
                                          ∃ stOut, checkUnrolledSmem stCur (List.replicate m (unrollHMatTagged hk NW env s0 ++ unrollHMatTagged hk NW env s1)).flatten = some stOut ∧
                                            PairSub stOut st1a := by
                                        intro m
                                        induction m with
                                        | zero => intro sc hs; exact ⟨sc, by simp [checkUnrolledSmem], hs⟩
                                        | succ m' ihM =>
                                            intro sc hs
                                            rw [List.replicate_succ, List.flatten_cons, checkUnrolledSmem_append]
                                            obtain ⟨sm, hm, hsm⟩ := hBody01 sc st1a st1b hs h12
                                            simp only [hm, Option.bind]; exact ihM sm (pairSub_trans hsm hIdemp.2)
                                      have hLoopAll : ∃ stOut, checkUnrolledSmem stPA
                                          ((unrollHMatTagged hk NW env s0 ++ unrollHMatTagged hk NW env s1) ++
                                            (List.replicate k (unrollHMatTagged hk NW env s0 ++ unrollHMatTagged hk NW env s1)).flatten) = some stOut ∧
                                          PairSub stOut st1b := by
                                        obtain ⟨sm0, hm0, hsm0⟩ := hBody01 stPA stP st1a hSubP h11
                                        obtain ⟨sLoop, hLoop, hsLoop⟩ := hStepPos k sm0 hsm0
                                        rw [checkUnrolledSmem_append, hm0]; simp only [Option.bind]
                                        exact ⟨sLoop, hLoop, pairSub_trans hsLoop hIdemp.1⟩
                                      obtain ⟨sAll, hAll, hsAll⟩ := hLoopAll
                                      rw [List.replicate_succ, List.flatten_cons]
                                      simp only [hAll, Option.bind]
                                      obtain ⟨stEA, hEA, hSubEA⟩ := ihe sAll st1b stE1 hsAll he1
                                      exact ⟨stEA, hEA, pairSub_trans hSubEA
                                        ⟨fun x hx => (mem_smemMergeTags _ _ _).mpr (Or.inr hx),
                                         fun y hy => (mem_smemMergeTags _ _ _).mpr (Or.inr hy)⟩⟩
  all_goals
      intro stA stB stF hSub h; cases h
      exact ⟨stA, by simp [unrollHMatTagged, checkUnrolledSmem, stepTaggedSmem], hSub⟩

omit [OpLean.Lang.HwFp] in
theorem hbmCheck_unroll_loop {NW : Nat} (body : List (TaggedProgItem NW))
    {f : HbmEpochState → Option HbmEpochState}
    (hAff : ∃ (k : Bool) (kw : List HbmStoreSig) (kr : List Nat), PairEvalSpec f k kw kr)
    (hfBody : ∀ stA stB stF, PairSub stA stB → f stB = some stF →
      ∃ stA', checkUnrolledHbm stA body = some stA' ∧ PairSub stA' stF)
    {st0 st1 st2 : HbmEpochState} (h1 : f st0 = some st1) (h2 : f st1 = some st2) :
    ∀ n : Nat, ∀ stA, PairSub stA (hbmMergeSigs st0.1 st2.1, hbmMergeTids st0.2 st2.2) →
      PairSub stA st0 →
      ∃ stF, checkUnrolledHbm stA (List.replicate n body).flatten = some stF ∧
        PairSub stF (hbmMergeSigs st0.1 st2.1, hbmMergeTids st0.2 st2.2) := by
  have hIdemp := twoPass_idemp_of_affine hAff h1 h2
  have hSubMerge2 : PairSub st2 (hbmMergeSigs st0.1 st2.1, hbmMergeTids st0.2 st2.2) :=
    ⟨fun x hx => (mem_hbmMergeSigs _ _ _).mpr (Or.inr hx), fun y hy => (mem_hbmMergeTids _ _ _).mpr (Or.inr hy)⟩
  have hSub1Merge : PairSub st1 (hbmMergeSigs st0.1 st2.1, hbmMergeTids st0.2 st2.2) :=
    pairSub_trans hIdemp.1 hSubMerge2
  intro n
  cases n with
  | zero => intro stA hSubM _; exact ⟨stA, by simp [checkUnrolledHbm], hSubM⟩
  | succ k =>
      have hStep : ∀ (m : Nat) (stCur : HbmEpochState), PairSub stCur st1 →
          ∃ stF, checkUnrolledHbm stCur (List.replicate m body).flatten = some stF ∧ PairSub stF st1 := by
        intro m
        induction m with
        | zero => intro stCur hCur; exact ⟨stCur, by simp [checkUnrolledHbm], hCur⟩
        | succ m' ihM =>
            intro stCur hCur
            simp only [List.replicate_succ, List.flatten_cons, checkUnrolledHbm_append, Option.bind]
            obtain ⟨stMid, hM1, hSub2⟩ := hfBody stCur st1 st2 hCur h2
            rw [hM1]; exact ihM stMid (pairSub_trans hSub2 hIdemp.2)
      intro stA _ hSub0
      simp only [List.replicate_succ, List.flatten_cons, checkUnrolledHbm_append, Option.bind]
      obtain ⟨stMid, hM1, hSub1⟩ := hfBody stA st0 st1 hSub0 h1
      rw [hM1]
      obtain ⟨stF, hF, hSubF⟩ := hStep k stMid hSub1
      exact ⟨stF, hF, pairSub_trans hSubF hSub1Merge⟩

theorem unrollHMatTagged_hbm_ok (hk : HKernel) (NW : Nat) {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites) :
    ∀ (s : HStmt) (stA stB stF : HbmEpochState),
      PairSub stA stB → HStmt.checkSameEpochHbm stB s = some stF →
      ∃ stA', checkUnrolledHbm stA (unrollHMatTagged hk NW env s) = some stA' ∧ PairSub stA' stF := by
  intro s
  induction s
  case skip => intro stA _ _ hSub h; cases h; exact ⟨stA, rfl, hSub⟩
  case syncThreads => intro _ _ _ _ h; cases h; exact ⟨([], []), rfl, pairSub_refl _⟩
  case loadMatrixTile _ tid _ _ _ _ _ _ _ _ _ =>
      intro stA stB stF hSub h
      have hStep : stepTaggedHbm stB (.atomic { op := hMatLoadMatrixWaveOp env tid, hbmReadTid? := some tid }) = some stF := h
      obtain ⟨stA', ha, hSub'⟩ := stepTaggedHbm_mono hSub hStep
      exact ⟨stA', by simp [unrollHMatTagged, checkUnrolledHbm, Option.bind, ha], hSub'⟩
  case storeMatrixTile srcAcc tid ldParamId _ _ _ lay =>
      intro stA stB stF hSub h
      have hStep : stepTaggedHbm stB (.atomic { op := hMatStoreMatrixWaveOp env srcAcc tid ldParamId lay, hbmWrite? := some (tid, ldParamId, lay) }) = some stF := h
      obtain ⟨stA', ha, hSub'⟩ := stepTaggedHbm_mono hSub hStep
      exact ⟨stA', by simp [unrollHMatTagged, checkUnrolledHbm, Option.bind, ha], hSub'⟩
  case seq a b iha ihb =>
      intro stA stB stF hSub h
      simp only [HStmt.checkSameEpochHbm] at h
      cases h1 : HStmt.checkSameEpochHbm stB a with
      | none => rw [h1] at h; cases h
      | some stM =>
          rw [h1] at h
          obtain ⟨stA1, ha1, hSub1⟩ := iha stA stB stM hSub h1
          obtain ⟨stA2, ha2, hSub2⟩ := ihb stA1 stM stF hSub1 h
          exact ⟨stA2, by simp [unrollHMatTagged, checkUnrolledHbm_append, ha1, ha2], hSub2⟩
  case parGrid _ _ _ b ih => exact ih
  case condBranch _ cid tbr ebr iht ihe =>
      intro stA stB stF hSub h
      simp only [HStmt.checkSameEpochHbm] at h
      cases ht : HStmt.checkSameEpochHbm stB tbr with
      | none => rw [ht] at h; cases h
      | some stT =>
          cases he : HStmt.checkSameEpochHbm stB ebr with
          | none => rw [ht, he] at h; cases h
          | some stE =>
              rw [ht, he] at h; cases h
              simp only [unrollHMatTagged]
              split
              · obtain ⟨stA', ha, hSub'⟩ := iht stA stB stT hSub ht
                exact ⟨stA', ha, pairSub_trans hSub' ⟨fun x hx => (mem_hbmMergeSigs _ _ _).mpr (Or.inl hx),
                  fun y hy => (mem_hbmMergeTids _ _ _).mpr (Or.inl hy)⟩⟩
              · obtain ⟨stA', ha, hSub'⟩ := ihe stA stB stE hSub he
                exact ⟨stA', ha, pairSub_trans hSub' ⟨fun x hx => (mem_hbmMergeSigs _ _ _).mpr (Or.inr hx),
                  fun y hy => (mem_hbmMergeTids _ _ _).mpr (Or.inr hy)⟩⟩
  case forLoop _ id _ b ih =>
      intro stA stB stF hSub h
      simp only [HStmt.checkSameEpochHbm] at h
      cases h1 : HStmt.checkSameEpochHbm stB b with
      | none => simp [h1] at h
      | some st1 =>
          simp only [h1] at h
          cases h2 : HStmt.checkSameEpochHbm st1 b with
          | none => rw [h2] at h; cases h
          | some st2 =>
              simp only [h2] at h; cases h
              have hSubM : PairSub stA (hbmMergeSigs stB.1 st2.1, hbmMergeTids stB.2 st2.2) :=
                pairSub_trans hSub ⟨fun x hx => (mem_hbmMergeSigs stB.1 st2.1 x).mpr (Or.inl hx),
                  fun y hy => (mem_hbmMergeTids stB.2 st2.2 y).mpr (Or.inl hy)⟩
              exact hbmCheck_unroll_loop (unrollHMatTagged hk NW env b) (checkSameEpochHbm_affine b)
                (fun a b' f hs hb => ih a b' f hs hb) h1 h2 (env.loopTrips id) stA hSubM hSub
  case pipelinedLoop _ id _ p s0 s1 ep ihp ih0 ih1 ihe =>
      intro stA stB stF hSub h
      simp only [HStmt.checkSameEpochHbm] at h
      cases hp : HStmt.checkSameEpochHbm stB p with
      | none => simp [hp] at h
      | some stP =>
          simp only [hp] at h
          cases h0a : HStmt.checkSameEpochHbm stP s0 with
          | none => rw [h0a] at h; cases h
          | some st0a =>
              rw [h0a] at h
              cases h1a : HStmt.checkSameEpochHbm st0a s1 with
              | none => simp [h1a] at h
              | some st1a =>
                  simp only [h1a] at h
                  cases h0b : HStmt.checkSameEpochHbm st1a s0 with
                  | none => simp [h0b] at h
                  | some st0b =>
                      simp only [h0b] at h
                      cases h1b : HStmt.checkSameEpochHbm st0b s1 with
                      | none => simp [h1b] at h
                      | some st1b =>
                          simp only [h1b] at h
                          cases he0 : HStmt.checkSameEpochHbm stP ep with
                          | none => simp [he0] at h
                          | some stE0 =>
                              cases he1 : HStmt.checkSameEpochHbm st1b ep with
                              | none => simp [he0, he1] at h
                              | some stE1 =>
                                  simp only [he0, he1] at h; cases h
                                  simp only [unrollHMatTagged]; rw [checkUnrolledHbm_append, checkUnrolledHbm_append]
                                  obtain ⟨stPA, hPA, hSubP⟩ := ihp stA stB stP hSub hp
                                  simp only [hPA, Option.bind]
                                  let f01 := fun st => (HStmt.checkSameEpochHbm st s0).bind (fun st' => HStmt.checkSameEpochHbm st' s1)
                                  have hAff01 := checkSameEpochHbm_affine s0
                                  have hAff01' : ∃ (k : Bool) (kw kr : List _), PairEvalSpec f01 k kw kr := by
                                    obtain ⟨k0, w0, r0, s0a⟩ := checkSameEpochHbm_affine s0
                                    obtain ⟨k1, w1, r1, s1a⟩ := checkSameEpochHbm_affine s1
                                    exact ⟨_, _, _, pairEvalSpec_compose s0a s1a⟩
                                  have h11 : f01 stP = some st1a := by simp [f01, h0a, h1a]
                                  have h12 : f01 st1a = some st1b := by simp [f01, h0b, h1b]
                                  have hIdemp := twoPass_idemp_of_affine hAff01' h11 h12
                                  have hBody01 : ∀ stX stY stZ, PairSub stX stY → f01 stY = some stZ →
                                      ∃ stX', checkUnrolledHbm stX (unrollHMatTagged hk NW env s0 ++ unrollHMatTagged hk NW env s1) = some stX' ∧ PairSub stX' stZ := by
                                    intro stX stY stZ hsXY hfYZ
                                    simp only [f01, Option.bind] at hfYZ
                                    cases hy0 : HStmt.checkSameEpochHbm stY s0 with
                                    | none => simp [hy0] at hfYZ
                                    | some sm =>
                                        simp only [hy0] at hfYZ
                                        obtain ⟨sx1, hx1, hs1⟩ := ih0 stX stY sm hsXY hy0
                                        obtain ⟨sx2, hx2, hs2⟩ := ih1 sx1 sm stZ hs1 hfYZ
                                        exact ⟨sx2, by simp [checkUnrolledHbm_append, hx1, hx2], hs2⟩
                                  cases hn : env.loopTrips id with
                                  | zero =>
                                      simp only [List.replicate_zero, List.flatten_nil, checkUnrolledHbm, Option.bind]
                                      obtain ⟨stEA, hEA, hSubEA⟩ := ihe stPA stP stE0 hSubP he0
                                      exact ⟨stEA, hEA, pairSub_trans hSubEA
                                        ⟨fun x hx => (mem_hbmMergeSigs _ _ _).mpr (Or.inl hx),
                                         fun y hy => (mem_hbmMergeTids _ _ _).mpr (Or.inl hy)⟩⟩
                                  | succ k =>
                                      have hStepPos : ∀ m stCur, PairSub stCur st1a →
                                          ∃ stOut, checkUnrolledHbm stCur (List.replicate m (unrollHMatTagged hk NW env s0 ++ unrollHMatTagged hk NW env s1)).flatten = some stOut ∧
                                            PairSub stOut st1a := by
                                        intro m
                                        induction m with
                                        | zero => intro sc hs; exact ⟨sc, by simp [checkUnrolledHbm], hs⟩
                                        | succ m' ihM =>
                                            intro sc hs
                                            rw [List.replicate_succ, List.flatten_cons, checkUnrolledHbm_append]
                                            obtain ⟨sm, hm, hsm⟩ := hBody01 sc st1a st1b hs h12
                                            simp only [hm, Option.bind]; exact ihM sm (pairSub_trans hsm hIdemp.2)
                                      have hLoopAll : ∃ stOut, checkUnrolledHbm stPA
                                          ((unrollHMatTagged hk NW env s0 ++ unrollHMatTagged hk NW env s1) ++
                                            (List.replicate k (unrollHMatTagged hk NW env s0 ++ unrollHMatTagged hk NW env s1)).flatten) = some stOut ∧
                                          PairSub stOut st1b := by
                                        obtain ⟨sm0, hm0, hsm0⟩ := hBody01 stPA stP st1a hSubP h11
                                        obtain ⟨sLoop, hLoop, hsLoop⟩ := hStepPos k sm0 hsm0
                                        rw [checkUnrolledHbm_append, hm0]; simp only [Option.bind]
                                        exact ⟨sLoop, hLoop, pairSub_trans hsLoop hIdemp.1⟩
                                      obtain ⟨sAll, hAll, hsAll⟩ := hLoopAll
                                      rw [List.replicate_succ, List.flatten_cons]
                                      simp only [hAll, Option.bind]
                                      obtain ⟨stEA, hEA, hSubEA⟩ := ihe sAll st1b stE1 hsAll he1
                                      exact ⟨stEA, hEA, pairSub_trans hSubEA
                                        ⟨fun x hx => (mem_hbmMergeSigs _ _ _).mpr (Or.inr hx),
                                         fun y hy => (mem_hbmMergeTids _ _ _).mpr (Or.inr hy)⟩⟩
  all_goals
      intro stA stB stF hSub h; cases h
      exact ⟨stA, by simp [unrollHMatTagged, checkUnrolledHbm, stepTaggedHbm], hSub⟩

def SmemInSt {NW : Nat} (t : TaggedWaveOp NW) (st : SmemEpochState) : Prop :=
  (∀ id s p, t.smemWrite? = some (id, s, p) → (id, s) ∈ st.1) ∧
  (∀ id s, t.smemRead? = some (id, s) → (id, s) ∈ st.2)

def HbmInSt {NW : Nat} (t : TaggedWaveOp NW) (st : HbmEpochState) : Prop :=
  (∀ tid ld lay, t.hbmWrite? = some (tid, ld, lay) → storeSigOf tid ld lay ∈ st.1) ∧
  (∀ tid, t.hbmReadTid? = some tid → tid ∈ st.2)

omit [OpLean.Lang.HwFp] in
theorem smemSlice_compatible {NW : Nat} :
    ∀ (xs : List (TaggedProgItem NW)) (st₀ stF : SmemEpochState),
      (∀ x ∈ xs, x ≠ .barrier) →
      checkUnrolledSmem st₀ xs = some stF →
      ∀ (i j : Nat) (t₁ t₂ : TaggedWaveOp NW),
        i ≤ j → xs[i]? = some (.atomic t₁) → xs[j]? = some (.atomic t₂) →
        (∀ id st p, t₁.smemWrite? = some (id, st, p) → t₂.smemRead? ≠ some (id, st)) ∧
        (∀ id st p, t₂.smemWrite? = some (id, st, p) → t₁.smemRead? ≠ some (id, st)) := by
  intro xs
  induction xs with
  | nil => intro _ _ _ _ _ _ _ _ _ hi; cases List.mem_of_getElem? hi
  | cons x rest ih =>
      intro st₀ stF hNoBar hCk i j t₁ t₂ hij hi hj
      cases x with
      | barrier => exact False.elim (hNoBar .barrier List.mem_cons_self rfl)
      | atomic t0 =>
          simp only [checkUnrolledSmem, Option.bind] at hCk
          cases hx : stepTaggedSmem st₀ (.atomic t0) with
          | none => simp [hx] at hCk
          | some st1 =>
              simp only [hx] at hCk
              have hMonoStep : ∀ (y : TaggedWaveOp NW) (sA sB : SmemEpochState),
                  stepTaggedSmem sA (.atomic y) = some sB → PairSub sA sB ∧ SmemInSt y sB := by
                intro y sA sB hs
                simp only [stepTaggedSmem] at hs
                cases hsw : y.smemWrite? with
                | none =>
                    cases hsr : y.smemRead? with
                    | none =>
                        simp only [hsw, hsr] at hs; cases hs
                        exact ⟨pairSub_refl _, ⟨fun _ _ _ h => by simp [hsw] at h, fun _ _ h => by simp [hsr] at h⟩⟩
                    | some sr =>
                        simp only [hsw, hsr] at hs
                        split at hs
                        · cases hs
                        · cases hs
                          refine ⟨⟨fun _ hz => hz, fun _ hz => (mem_smemAddTag _ _ _).mpr (Or.inr hz)⟩,
                            ⟨fun _ _ _ h => by simp [hsw] at h, fun id s h => ?_⟩⟩
                          rw [hsr] at h; cases h
                          exact (mem_smemAddTag _ _ _).mpr (Or.inl rfl)
                | some sw =>
                    cases hsr : y.smemRead? with
                    | none =>
                        simp only [hsw, hsr] at hs
                        split at hs
                        · cases hs
                        · cases hs
                          refine ⟨⟨fun _ hz => (mem_smemAddTag _ _ _).mpr (Or.inr hz), fun _ hz => hz⟩,
                            ⟨fun id s p h => ?_, fun _ _ h => by simp [hsr] at h⟩⟩
                          rw [hsw] at h; cases h
                          exact (mem_smemAddTag _ _ _).mpr (Or.inl rfl)
                    | some sr => simp only [hsw, hsr] at hs; cases hs
              rcases i with _ | i' <;> rcases j with _ | j'
              · cases hi; cases hj
                cases h1 : t₁.smemWrite? with
                | none =>
                    exact ⟨fun _ _ _ h _ => (by cases h), fun _ _ _ h _ => (by cases h)⟩
                | some sw =>
                    cases h2 : t₁.smemRead? with
                    | none =>
                        exact ⟨fun _ _ _ _ hc => (by cases hc), fun _ _ _ _ hc => (by cases hc)⟩
                    | some sr => simp [stepTaggedSmem, h1, h2] at hx
              · cases hi
                have ⟨_, hIn1⟩ := hMonoStep t₁ st₀ st1 hx
                have hAcc : ∀ (ys : List (TaggedProgItem NW)) (sa sb : SmemEpochState) (k : Nat) (tk : TaggedWaveOp NW),
                    (∀ x ∈ ys, x ≠ .barrier) → checkUnrolledSmem sa ys = some sb →
                    SmemInSt t₁ sa → ys[k]? = some (.atomic tk) →
                    (∀ id st p, t₁.smemWrite? = some (id, st, p) → tk.smemRead? ≠ some (id, st)) ∧
                    (∀ id st p, tk.smemWrite? = some (id, st, p) → t₁.smemRead? ≠ some (id, st)) := by
                  intro ys
                  induction ys with
                  | nil => intro _ _ _ _ _ _ _ hk; cases hk
                  | cons y r ihY =>
                      intro sa sb k tk hNB hC hIn hk
                      cases y with
                      | barrier => exact False.elim (hNB .barrier List.mem_cons_self rfl)
                      | atomic ty =>
                          simp only [checkUnrolledSmem, Option.bind] at hC
                          cases hy : stepTaggedSmem sa (.atomic ty) with
                          | none => simp [hy] at hC
                          | some sm =>
                              simp only [hy] at hC
                              rcases k with _ | k'
                              · cases hk
                                simp only [stepTaggedSmem] at hy
                                cases hw : tk.smemWrite? with
                                | none =>
                                    cases hr : tk.smemRead? with
                                    | none =>
                                        exact ⟨fun _ _ _ _ hc => (by cases hc),
                                               fun _ _ _ h => (by cases h)⟩
                                    | some sr =>
                                        simp only [hw, hr] at hy
                                        split at hy
                                        · cases hy
                                        · rename_i hNotIn
                                          refine ⟨fun id st p h1w hc => ?_, fun _ _ _ h => (by cases h)⟩
                                          cases hc
                                          have hInA := hIn.1 id st p h1w
                                          have hTrue : smemTagIn (id, st) sa.1 = true :=
                                            List.any_eq_true.mpr ⟨_, hInA, by simp⟩
                                          exact absurd hTrue hNotIn
                                | some sw =>
                                    cases hr : tk.smemRead? with
                                    | none =>
                                        simp only [hw, hr] at hy
                                        split at hy
                                        · cases hy
                                        · rename_i hNotIn
                                          refine ⟨fun _ _ _ _ hc => (by cases hc),
                                                 fun id st p hkw h1r => ?_⟩
                                          cases hkw
                                          have hInA := hIn.2 id st h1r
                                          have hTrue : smemTagIn (id, st) sa.2 = true :=
                                            List.any_eq_true.mpr ⟨_, hInA, by simp⟩
                                          exact absurd hTrue hNotIn
                                    | some sr => simp only [hw, hr] at hy; cases hy
                              · have hSubM := (hMonoStep ty sa sm hy).1
                                exact ihY sm sb k' tk (fun z hz => hNB z (List.mem_cons_of_mem _ hz)) hC
                                  ⟨fun id st p h => hSubM.1 _ (hIn.1 id st p h),
                                   fun id st h => hSubM.2 _ (hIn.2 id st h)⟩ hk
                exact hAcc rest st1 stF j' t₂ (fun z hz => hNoBar z (List.mem_cons_of_mem _ hz)) hCk hIn1 hj
              · omega
              · exact ih st1 stF (fun z hz => hNoBar z (List.mem_cons_of_mem _ hz)) hCk i' j' t₁ t₂ (by omega) hi hj

omit [OpLean.Lang.HwFp] in
theorem hbmSlice_compatible {NW : Nat} :
    ∀ (xs : List (TaggedProgItem NW)) (st₀ stF : HbmEpochState),
      (∀ x ∈ xs, x ≠ .barrier) →
      checkUnrolledHbm st₀ xs = some stF →
      ∀ (i j : Nat) (t₁ t₂ : TaggedWaveOp NW),
        i ≤ j → xs[i]? = some (.atomic t₁) → xs[j]? = some (.atomic t₂) →
        (∀ tid ld₁ lay₁, t₁.hbmWrite? = some (tid, ld₁, lay₁) → t₂.hbmReadTid? ≠ some tid) ∧
        (∀ tid ld₂ lay₂, t₂.hbmWrite? = some (tid, ld₂, lay₂) → t₁.hbmReadTid? ≠ some tid) ∧
        (∀ tid ld₁ lay₁ ld₂ lay₂,
          t₁.hbmWrite? = some (tid, ld₁, lay₁) → t₂.hbmWrite? = some (tid, ld₂, lay₂) →
          storeSigOf tid ld₁ lay₁ = storeSigOf tid ld₂ lay₂) := by
  intro xs
  induction xs with
  | nil => intro _ _ _ _ _ _ _ _ _ hi; cases List.mem_of_getElem? hi
  | cons x rest ih =>
      intro st₀ stF hNoBar hCk i j t₁ t₂ hij hi hj
      cases x with
      | barrier => exact False.elim (hNoBar .barrier List.mem_cons_self rfl)
      | atomic t0 =>
          simp only [checkUnrolledHbm, Option.bind] at hCk
          cases hx : stepTaggedHbm st₀ (.atomic t0) with
          | none => simp [hx] at hCk
          | some st1 =>
              simp only [hx] at hCk
              have hMonoStep : ∀ (y : TaggedWaveOp NW) (sA sB : HbmEpochState),
                  stepTaggedHbm sA (.atomic y) = some sB → PairSub sA sB ∧ HbmInSt y sB := by
                intro y sA sB hs
                simp only [stepTaggedHbm] at hs
                cases hhw : y.hbmWrite? with
                | none =>
                    cases hhr : y.hbmReadTid? with
                    | none =>
                        simp only [hhw, hhr] at hs; cases hs
                        exact ⟨pairSub_refl _, ⟨fun _ _ _ h => by simp [hhw] at h, fun _ h => by simp [hhr] at h⟩⟩
                    | some tid =>
                        simp only [hhw, hhr] at hs
                        split at hs
                        · cases hs
                        · cases hs
                          refine ⟨⟨fun _ hz => hz, fun _ hz => (mem_hbmAddTid _ _ _).mpr (Or.inr hz)⟩,
                            ⟨fun _ _ _ h => by simp [hhw] at h, fun tid' h => ?_⟩⟩
                          rw [hhr] at h; cases h
                          exact (mem_hbmAddTid _ _ _).mpr (Or.inl rfl)
                | some hw =>
                    rcases hw with ⟨tid, ld, lay⟩
                    cases hhr : y.hbmReadTid? with
                    | none =>
                        simp only [hhw, hhr] at hs
                        split at hs
                        · cases hs
                        · cases hs
                          refine ⟨⟨fun _ hz => (mem_hbmAddSig _ _ _).mpr (Or.inr hz), fun _ hz => hz⟩,
                            ⟨fun tid' ld' lay' h => ?_, fun _ h => by simp [hhr] at h⟩⟩
                          rw [hhw] at h; cases h
                          exact (mem_hbmAddSig _ _ _).mpr (Or.inl rfl)
                    | some hr => simp only [hhw, hhr] at hs; cases hs
              rcases i with _ | i' <;> rcases j with _ | j'
              · cases hi; cases hj
                cases h1 : t₁.hbmWrite? with
                | none =>
                    exact ⟨fun _ _ _ h _ => (by cases h), fun _ _ _ h _ => (by cases h), fun _ _ _ _ _ h _ => (by cases h)⟩
                | some hw =>
                    cases h2 : t₁.hbmReadTid? with
                    | none =>
                        refine ⟨fun _ _ _ _ hc => (by cases hc), fun _ _ _ _ hc => (by cases hc), ?_⟩
                        intro _ _ _ _ _ hA hB; rw [hA] at hB; cases hB; rfl
                    | some hr => simp [stepTaggedHbm, h1, h2] at hx
              · cases hi
                have ⟨_, hIn1⟩ := hMonoStep t₁ st₀ st1 hx
                have hAcc : ∀ (ys : List (TaggedProgItem NW)) (sa sb : HbmEpochState) (k : Nat) (tk : TaggedWaveOp NW),
                    (∀ x ∈ ys, x ≠ .barrier) → checkUnrolledHbm sa ys = some sb →
                    HbmInSt t₁ sa → ys[k]? = some (.atomic tk) →
                    (∀ tid ld₁ lay₁, t₁.hbmWrite? = some (tid, ld₁, lay₁) → tk.hbmReadTid? ≠ some tid) ∧
                    (∀ tid ld₂ lay₂, tk.hbmWrite? = some (tid, ld₂, lay₂) → t₁.hbmReadTid? ≠ some tid) ∧
                    (∀ tid ld₁ lay₁ ld₂ lay₂,
                      t₁.hbmWrite? = some (tid, ld₁, lay₁) → tk.hbmWrite? = some (tid, ld₂, lay₂) →
                      storeSigOf tid ld₁ lay₁ = storeSigOf tid ld₂ lay₂) := by
                  intro ys
                  induction ys with
                  | nil => intro _ _ _ _ _ _ _ hk; cases hk
                  | cons y r ihY =>
                      intro sa sb k tk hNB hC hIn hk
                      cases y with
                      | barrier => exact False.elim (hNB .barrier List.mem_cons_self rfl)
                      | atomic ty =>
                          simp only [checkUnrolledHbm, Option.bind] at hC
                          cases hy : stepTaggedHbm sa (.atomic ty) with
                          | none => simp [hy] at hC
                          | some sm =>
                              simp only [hy] at hC
                              rcases k with _ | k'
                              · cases hk
                                simp only [stepTaggedHbm] at hy
                                cases hw : tk.hbmWrite? with
                                | none =>
                                    cases hr : tk.hbmReadTid? with
                                    | none =>
                                        exact ⟨fun _ _ _ _ hc => (by cases hc),
                                               fun _ _ _ h => (by cases h),
                                               fun _ _ _ _ _ _ h => (by cases h)⟩
                                    | some tid =>
                                        simp only [hw, hr] at hy
                                        split at hy
                                        · cases hy
                                        · rename_i hNotIn
                                          refine ⟨fun tid' ld₁ lay₁ h1w hc => ?_,
                                                 fun _ _ _ h _ => (by cases h),
                                                 fun _ _ _ _ _ _ h => (by cases h)⟩
                                          cases hc
                                          have hInA := hIn.1 tid ld₁ lay₁ h1w
                                          have hTrue : sa.1.any (·.1 == tid) = true := by
                                            rw [List.any_eq_true]; exact ⟨_, hInA, by simp [storeSigOf]⟩
                                          exact absurd hTrue hNotIn
                                | some w =>
                                    rcases w with ⟨tid, ld, lay⟩
                                    cases hr : tk.hbmReadTid? with
                                    | none =>
                                        simp only [hw, hr] at hy
                                        split at hy
                                        · cases hy
                                        · rename_i hNotIn
                                          have hNotIn2 : hbmTidIn tid sa.2 = false := by
                                            by_contra hF; simp [hF] at hNotIn
                                          have hCompat : sa.1.all (fun s => !(s.1 == tid) || s == storeSigOf tid ld lay) = true := by
                                            by_contra hF; simp [Bool.eq_false_iff.mpr hF] at hNotIn
                                          refine ⟨fun _ _ _ _ hc => (by cases hc),
                                                 fun tid₂ ld₂ lay₂ hkw h1r => ?_,
                                                 fun tid₁ ld₁ lay₁ ld₂ lay₂ h1w hkw => ?_⟩
                                          · cases hkw
                                            have hInA := hIn.2 tid h1r
                                            have hTrue : hbmTidIn tid sa.2 = true :=
                                              List.any_eq_true.mpr ⟨_, hInA, by simp⟩
                                            simp_all
                                          · cases hkw
                                            have hInA := hIn.1 tid ld₁ lay₁ h1w
                                            have hAll := List.all_eq_true.mp hCompat _ hInA
                                            simp only [Bool.or_eq_true, Bool.not_eq_true', Bool.eq_false_iff,
                                              beq_iff_eq] at hAll
                                            rcases hAll with hne | heq
                                            · exact False.elim (hne (by simp [storeSigOf]))
                                            · exact heq
                                    | some hr' => simp only [hw, hr] at hy; cases hy
                              · have hSubM := (hMonoStep ty sa sm hy).1
                                exact ihY sm sb k' tk (fun z hz => hNB z (List.mem_cons_of_mem _ hz)) hC
                                  ⟨fun tid ld lay h => hSubM.1 _ (hIn.1 tid ld lay h),
                                   fun tid h => hSubM.2 _ (hIn.2 tid h)⟩ hk
                exact hAcc rest st1 stF j' t₂ (fun z hz => hNoBar z (List.mem_cons_of_mem _ hz)) hCk hIn1 hj
              · omega
              · exact ih st1 stF (fun z hz => hNoBar z (List.mem_cons_of_mem _ hz)) hCk i' j' t₁ t₂ (by omega) hi hj

omit [OpLean.Lang.HwFp] in
theorem checkUnrolledSmem_take_some {NW : Nat} :
    ∀ (xs : List (TaggedProgItem NW)) (st₀ stF : SmemEpochState) (hi : Nat),
      checkUnrolledSmem st₀ xs = some stF → ∃ stR, checkUnrolledSmem st₀ (xs.take hi) = some stR := by
  intro xs
  induction xs with
  | nil => intro st₀ _ _ _; exact ⟨st₀, by simp [checkUnrolledSmem]⟩
  | cons x rest ih =>
      intro st₀ stF hi hCk
      cases hi with
      | zero => exact ⟨st₀, rfl⟩
      | succ hi' =>
          simp only [checkUnrolledSmem, Option.bind] at hCk
          cases hx : stepTaggedSmem st₀ x with
          | none => rw [hx] at hCk; cases hCk
          | some st1 =>
              rw [hx] at hCk
              obtain ⟨stR, hR⟩ := ih st1 stF hi' hCk
              exact ⟨stR, by simp [List.take_succ_cons, checkUnrolledSmem, Option.bind, hx, hR]⟩

omit [OpLean.Lang.HwFp] in
theorem checkUnrolledHbm_take_some {NW : Nat} :
    ∀ (xs : List (TaggedProgItem NW)) (st₀ stF : HbmEpochState) (hi : Nat),
      checkUnrolledHbm st₀ xs = some stF → ∃ stR, checkUnrolledHbm st₀ (xs.take hi) = some stR := by
  intro xs
  induction xs with
  | nil => intro st₀ _ _ _; exact ⟨st₀, by simp [checkUnrolledHbm]⟩
  | cons x rest ih =>
      intro st₀ stF hi hCk
      cases hi with
      | zero => exact ⟨st₀, rfl⟩
      | succ hi' =>
          simp only [checkUnrolledHbm, Option.bind] at hCk
          cases hx : stepTaggedHbm st₀ x with
          | none => rw [hx] at hCk; cases hCk
          | some st1 =>
              rw [hx] at hCk
              obtain ⟨stR, hR⟩ := ih st1 stF hi' hCk
              exact ⟨stR, by simp [List.take_succ_cons, checkUnrolledHbm, Option.bind, hx, hR]⟩

omit [OpLean.Lang.HwFp] in
theorem checkUnrolledSmem_drop_some {NW : Nat} :
    ∀ (xs : List (TaggedProgItem NW)) (st₀ stF : SmemEpochState) (lo : Nat),
      checkUnrolledSmem st₀ xs = some stF → ∃ stL, checkUnrolledSmem stL (xs.drop lo) = some stF := by
  intro xs
  induction xs with
  | nil => intro st₀ stF _ h; cases h; exact ⟨st₀, by simp [checkUnrolledSmem]⟩
  | cons x rest ih =>
      intro st₀ stF lo hCk
      cases lo with
      | zero => exact ⟨st₀, hCk⟩
      | succ lo' =>
          simp only [checkUnrolledSmem, Option.bind] at hCk
          cases hx : stepTaggedSmem st₀ x with
          | none => rw [hx] at hCk; cases hCk
          | some st1 =>
              rw [hx] at hCk
              exact ih st1 stF lo' hCk

omit [OpLean.Lang.HwFp] in
theorem checkUnrolledHbm_drop_some {NW : Nat} :
    ∀ (xs : List (TaggedProgItem NW)) (st₀ stF : HbmEpochState) (lo : Nat),
      checkUnrolledHbm st₀ xs = some stF → ∃ stL, checkUnrolledHbm stL (xs.drop lo) = some stF := by
  intro xs
  induction xs with
  | nil => intro st₀ stF _ h; cases h; exact ⟨st₀, by simp [checkUnrolledHbm]⟩
  | cons x rest ih =>
      intro st₀ stF lo hCk
      cases lo with
      | zero => exact ⟨st₀, hCk⟩
      | succ lo' =>
          simp only [checkUnrolledHbm, Option.bind] at hCk
          cases hx : stepTaggedHbm st₀ x with
          | none => rw [hx] at hCk; cases hCk
          | some st1 =>
              rw [hx] at hCk
              exact ih st1 stF lo' hCk

/-- **Main Bridge Theorem (Staging-Buffer Discipline ⇒ Barrier-Epoch DRF)**:
For any `StrongIR` workgroup kernel `hk` satisfying `hk.body.checkBarrierDiscipline = true`,
`SmemLayoutSafe hk.smemTiles NW hk.body = true`, and `hk.body.checkSameEpochHbmSafe = true`,
and for **any** runtime loop trip counts, branch choices, and disjoint tensor bounds `env`
(whose store-bounds obligation ranges over the kernel's own store sites `hk.body.storeSites`),
the unrolled program `unrollHMatProg hk NW env hk.body` satisfies `BarrierDrfProg`. -/
theorem checkBarrierDiscipline_implies_barrierDrf (hk : HKernel) (NW : Nat)
    (env : HMatUnrollEnv NW hk.body.storeSites)
    (hBar : hk.body.checkBarrierDiscipline = true)
    (hSafe : SmemLayoutSafe hk.smemTiles NW hk.body = true)
    (hHbm : hk.body.checkSameEpochHbmSafe = true) :
    BarrierDrfProg (unrollHMatProg hk NW env hk.body) := by
  have hBarSome : ∃ smF, hk.body.checkBarrierEpoch ([], []) = some smF :=
    Option.isSome_iff_exists.mp hBar
  have hHbmSome : ∃ hbF, hk.body.checkSameEpochHbm ([], []) = some hbF :=
    Option.isSome_iff_exists.mp hHbm
  obtain ⟨smF, hSmEq⟩ := hBarSome
  obtain ⟨hbF, hHbEq⟩ := hHbmSome
  obtain ⟨smU, hSmCk, _⟩ := unrollHMatTagged_smem_ok hk NW env hk.body ([], []) ([], []) smF (pairSub_refl _) hSmEq
  obtain ⟨hbU, hHbCk, _⟩ := unrollHMatTagged_hbm_ok hk NW env hk.body ([], []) ([], []) hbF (pairSub_refl _) hHbEq
  have hSel : hk.body.smemWaveSelOk NW = true := by
    simp only [SmemLayoutSafe, Bool.and_eq_true] at hSafe; exact hSafe.1.2
  have hLay : hk.body.storeLayoutsOk = true := checkSameEpochHbm_implies_storeLayoutsOk hHbEq
  have hAllValid : ∀ t, .atomic t ∈ unrollHMatTagged hk NW env hk.body → ValidTaggedOp hk NW env t :=
    unrollHMatTagged_valid_aux hk NW env hSafe hk.body (fun _ h => h) (fun _ h => h) hSel hLay
  set ts := unrollHMatTagged hk NW env hk.body
  intro lo hi hLoHi hHiLen hNoBar pc₁ pc₂ h1l h1h h2l h2h
  change hi ≤ (ts.map TaggedProgItem.toProgOp).length at hHiLen
  rw [List.length_map] at hHiLen
  have hp1Len : pc₁ < ts.length := by omega
  have hp2Len : pc₂ < ts.length := by omega
  have hGet1 : (ts.map TaggedProgItem.toProgOp)[pc₁]? = some (ts[pc₁]).toProgOp := by
    rw [List.getElem?_map, List.getElem?_eq_getElem hp1Len]; rfl
  have hGet2 : (ts.map TaggedProgItem.toProgOp)[pc₂]? = some (ts[pc₂]).toProgOp := by
    rw [List.getElem?_map, List.getElem?_eq_getElem hp2Len]; rfl
  have hNb1 : (ts[pc₁]).toProgOp ≠ .barrier := by
    have hBar1 := hNoBar pc₁ h1l h1h
    change (ts.map TaggedProgItem.toProgOp)[pc₁]? ≠ some .barrier at hBar1
    rw [hGet1] at hBar1; exact fun h => hBar1 (congrArg some h)
  have hNb2 : (ts[pc₂]).toProgOp ≠ .barrier := by
    have hBar2 := hNoBar pc₂ h2l h2h
    change (ts.map TaggedProgItem.toProgOp)[pc₂]? ≠ some .barrier at hBar2
    rw [hGet2] at hBar2; exact fun h => hBar2 (congrArg some h)
  cases hIt1 : ts[pc₁] with
  | barrier => rw [hIt1] at hNb1; exact False.elim (hNb1 rfl)
  | atomic t₁ =>
      cases hIt2 : ts[pc₂] with
      | barrier => rw [hIt2] at hNb2; exact False.elim (hNb2 rfl)
      | atomic t₂ =>
          have hT1Mem : .atomic t₁ ∈ ts := hIt1 ▸ List.getElem_mem hp1Len
          have hT2Mem : .atomic t₂ ∈ ts := hIt2 ▸ List.getElem_mem hp2Len
          have hV₁ := hAllValid t₁ hT1Mem
          have hV₂ := hAllValid t₂ hT2Mem
          have hPre1 : (ts.map TaggedProgItem.toProgOp)[pc₁]? = some (.atomic t₁.op) := by
            rw [hGet1, hIt1]; rfl
          have hPre2 : (ts.map TaggedProgItem.toProgOp)[pc₂]? = some (.atomic t₂.op) := by
            rw [hGet2, hIt2]; rfl
          obtain ⟨smR, hSmTake⟩ := checkUnrolledSmem_take_some ts ([], []) smU hi hSmCk
          obtain ⟨smL, hSmSlice⟩ := checkUnrolledSmem_drop_some (ts.take hi) ([], []) smR lo hSmTake
          obtain ⟨hbR, hHbTake⟩ := checkUnrolledHbm_take_some ts ([], []) hbU hi hHbCk
          obtain ⟨hbL, hHbSlice⟩ := checkUnrolledHbm_drop_some (ts.take hi) ([], []) hbR lo hHbTake
          have hSliceNoBar : ∀ x ∈ (ts.take hi).drop lo, x ≠ .barrier := by
            intro x hx hbar; subst hbar
            obtain ⟨idx, hidx, hEqX⟩ := List.getElem_of_mem hx
            have hidxTake : lo + idx < (ts.take hi).length := by
              rw [List.length_drop] at hidx; omega
            have hltHi : lo + idx < hi := by
              rw [List.length_take] at hidxTake; omega
            have hltTs : lo + idx < ts.length := by omega
            have hEqTake : ((ts.take hi).drop lo)[idx] = (ts.take hi)[lo + idx] := List.getElem_drop
            have hEqTs : (ts.take hi)[lo + idx] = ts[lo + idx] := List.getElem_take
            have hNb := hNoBar (lo + idx) (by omega) hltHi
            have hMapBar : (ts.map TaggedProgItem.toProgOp)[lo + idx]? = some .barrier := by
              rw [List.getElem?_map, List.getElem?_eq_getElem hltTs, ← hEqTs, ← hEqTake, hEqX]
              rfl
            exact hNb hMapBar
          have hSliceGet1 : ((ts.take hi).drop lo)[pc₁ - lo]? = some (.atomic t₁) := by
            simp [List.getElem?_drop, Nat.add_sub_of_le h1l, h1h, hp1Len, hIt1]
          have hSliceGet2 : ((ts.take hi).drop lo)[pc₂ - lo]? = some (.atomic t₂) := by
            simp [List.getElem?_drop, Nat.add_sub_of_le h2l, h2h, hp2Len, hIt2]
          have hComp : TagsCompatible t₁ t₂ := by
            by_cases h12 : pc₁ ≤ pc₂
            · have hSmC := smemSlice_compatible ((ts.take hi).drop lo) smL smR hSliceNoBar hSmSlice
                (pc₁ - lo) (pc₂ - lo) t₁ t₂ (by omega) hSliceGet1 hSliceGet2
              have hHbC := hbmSlice_compatible ((ts.take hi).drop lo) hbL hbR hSliceNoBar hHbSlice
                (pc₁ - lo) (pc₂ - lo) t₁ t₂ (by omega) hSliceGet1 hSliceGet2
              exact ⟨hSmC.1, hSmC.2, hHbC.1, hHbC.2.1, hHbC.2.2⟩
            · have hSmC := smemSlice_compatible ((ts.take hi).drop lo) smL smR hSliceNoBar hSmSlice
                (pc₂ - lo) (pc₁ - lo) t₂ t₁ (by omega) hSliceGet2 hSliceGet1
              have hHbC := hbmSlice_compatible ((ts.take hi).drop lo) hbL hbR hSliceNoBar hHbSlice
                (pc₂ - lo) (pc₁ - lo) t₂ t₁ (by omega) hSliceGet2 hSliceGet1
              exact ⟨hSmC.2, hSmC.1, hHbC.2.1, hHbC.1, fun tid ld₁ lay₁ ld₂ lay₂ hA hB =>
                (hHbC.2.2 tid ld₂ lay₂ ld₁ lay₁ hB hA).symm⟩
          exact ⟨t₁.op, t₂.op, hPre1, hPre2, hV₁.1, hV₂.1,
            fun w₁ w₂ hwNe => validTaggedOp_opsDisjoint hSafe hV₁ hV₂ hComp hwNe⟩

/-- **End-to-End Asynchronous Epoch Confluence from `checkBarrierDiscipline`**:
Any kernel passing `checkBarrierDiscipline`, `SmemLayoutSafe`, and `checkSameEpochHbmSafe` reduces
**every** fine-grained asynchronous multi-wave interleaving (`BvWgAsyncExec` on `unrollHMatProg`)
at arbitrary runtime loop bounds and branches to canonical lockstep execution (`lockstepFrom`). -/
theorem checkBarrierDiscipline_implies_async_eq_lockstep (hk : HKernel) (NW : Nat)
    (env : HMatUnrollEnv NW hk.body.storeSites)
    (hBar : hk.body.checkBarrierDiscipline = true)
    (hSafe : SmemLayoutSafe hk.smemTiles NW hk.body = true)
    (hHbm : hk.body.checkSameEpochHbmSafe = true)
    (st₀ stF : BvWorkgroupState NW 32)
    (hExec : BvWgAsyncExec (unrollHMatProg hk NW env hk.body)
      ⟨st₀, fun _ => 0⟩ ⟨stF, fun _ => (unrollHMatProg hk NW env hk.body).length⟩) :
    stF = lockstepFrom (unrollHMatProg hk NW env hk.body) st₀ := by
  have hNw : 0 < NW := by
    simp only [SmemLayoutSafe, Bool.and_eq_true, decide_eq_true_eq] at hSafe
    exact hSafe.1.1.1.1
  exact bvWgBarrierDrf_reduces_async_to_lockstep (unrollHMatProg hk NW env hk.body) hNw
    (checkBarrierDiscipline_implies_barrierDrf hk NW env hBar hSafe hHbm) st₀ stF hExec

end OpLean.High
