/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.AsyncTaggedDefs
public import OpLean.Lang.AsyncReduction

/-!
# Tagged Instruction Traces (`OpLean.High.AsyncTagged`)

Carries the barrier-discipline argument of `BarrierBridge` down to instruction traces whose
footprints are computed from registers (`AsyncTaggedDefs`):

1. Basic facts about `TraceTagged` (composition, indexing).
2. The `TagSpec` algebra: one lemma per `StrongIR` statement form, showing that the tag list of a
   trace of that statement passes the three linear epoch checkers whenever the statement passes
   the three structured checks.
3. `TraceTagged.drf`: a tagged trace covered by the three checks is data-race free along its
   lock-step run (`DrfAlongLockstep`).
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

variable {hk : HKernel} {NW : Nat} {sites : List (Nat × Nat × MatrixTileSpec)}
  {env : HMatUnrollEnv NW sites}

-- ===========================================================================
-- 1. `TraceTagged` Basics
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
theorem MTag.fpOk_default_of_empty (o : WaveOp 32) (S : BvWorkgroupState NW 32)
    (h : ∀ w : Fin NW, o.fp (S.waves w) = MemFp.empty) : ({} : MTag).FpOk hk NW env o S := by
  simp [MTag.FpOk, TagFpOk, MTag.tagged, fpOpAt, h, MemFp.empty]

omit [OpLean.Lang.HwFp] in
theorem TraceTagged.single {o : WaveOp 32} {τ : MTag} {st : BvWorkgroupState NW 32}
    (h : τ.FpOk hk NW env o st) : TraceTagged hk NW env [MItem.op o] st [MTagItem.op τ] :=
  .op h .nil

omit [OpLean.Lang.HwFp] in
theorem TraceTagged.barrier_single {st : BvWorkgroupState NW 32} :
    TraceTagged hk NW env [MItem.barrier] st [MTagItem.barrier] :=
  .barrier .nil

omit [OpLean.Lang.HwFp] in
theorem TraceTagged.append {tr₁ tr₂ : MProg 32} {st : BvWorkgroupState NW 32}
    {tags₁ tags₂ : List MTagItem}
    (h₁ : TraceTagged hk NW env tr₁ st tags₁)
    (h₂ : TraceTagged hk NW env tr₂ (MProg.lockRun tr₁ st) tags₂) :
    TraceTagged hk NW env (tr₁ ++ tr₂) st (tags₁ ++ tags₂) := by
  revert h₂
  induction h₁ with
  | nil => intro h₂; exact h₂
  | barrier _ ih => intro h₂; exact .barrier (ih h₂)
  | op hok _ ih =>
      intro h₂
      rw [MProg.lockRun_cons] at h₂
      exact .op hok (ih h₂)

omit [OpLean.Lang.HwFp] in
/-- A trace of operations with empty footprints is tagged by default tags. -/
theorem TraceTagged.of_emptyFp (tr : MProg 32) (st : BvWorkgroupState NW 32)
    (h : ∀ o : WaveOp 32, MItem.op o ∈ tr → ∀ p, o.fp p = MemFp.empty) :
    TraceTagged hk NW env tr st
      (tr.map (fun x => match x with | .barrier => MTagItem.barrier | .op _ => MTagItem.op {})) := by
  induction tr generalizing st with
  | nil => exact .nil
  | cons x tr ih =>
      cases x with
      | barrier => exact .barrier (ih st (fun o ho p => h o (List.mem_cons_of_mem _ ho) p))
      | op o =>
          exact .op (MTag.fpOk_default_of_empty o st (fun w => h o List.mem_cons_self _))
            (ih _ (fun o' ho p => h o' (List.mem_cons_of_mem _ ho) p))

omit [OpLean.Lang.HwFp] in
theorem TraceTagged.length_eq {tr : MProg 32} {st : BvWorkgroupState NW 32}
    {tags : List MTagItem} (h : TraceTagged hk NW env tr st tags) : tags.length = tr.length := by
  induction h with
  | nil => rfl
  | barrier _ ih => simp [ih]
  | op _ _ ih => simp [ih]

omit [OpLean.Lang.HwFp] in
theorem TraceTagged.getElem?_op {tr : MProg 32} {st : BvWorkgroupState NW 32}
    {tags : List MTagItem} (h : TraceTagged hk NW env tr st tags) {k : Nat} {o : WaveOp 32}
    (hk' : tr[k]? = some (MItem.op o)) :
    ∃ τ, tags[k]? = some (MTagItem.op τ) ∧ τ.FpOk hk NW env o (MProg.lockAt tr st k) := by
  induction h generalizing k with
  | nil => simp at hk'
  | barrier _ ih =>
      cases k with
      | zero => simp at hk'
      | succ k =>
          obtain ⟨τ, h1, h2⟩ := ih (k := k) (by simpa using hk')
          exact ⟨τ, by simpa using h1, h2⟩
  | @op o' τ' tr' st' tags' hok _ ih =>
      cases k with
      | zero =>
          simp at hk'
          subst hk'
          exact ⟨τ', by simp, hok⟩
      | succ k =>
          obtain ⟨τ, h1, h2⟩ := ih (k := k) (by simpa using hk')
          refine ⟨τ, by simpa using h1, ?_⟩
          unfold MProg.lockAt
          rw [List.take_succ_cons, MProg.lockRun_cons]
          exact h2

omit [OpLean.Lang.HwFp] in
theorem TraceTagged.getElem?_barrier_iff {tr : MProg 32} {st : BvWorkgroupState NW 32}
    {tags : List MTagItem} (h : TraceTagged hk NW env tr st tags) (k : Nat) :
    tr[k]? = some MItem.barrier ↔ tags[k]? = some MTagItem.barrier := by
  induction h generalizing k with
  | nil => simp
  | barrier _ ih =>
      cases k with
      | zero => simp
      | succ k => simpa using ih k
  | op _ _ ih =>
      cases k with
      | zero => simp
      | succ k => simpa using ih k

-- ===========================================================================
-- 2. `TagSpec` Algebra
-- ===========================================================================

/-! ### Generic facts about the linear checkers -/

omit [OpLean.Lang.HwFp] in
private theorem smemTagIn_iff {t : Nat × Nat} {xs : List (Nat × Nat)} :
    smemTagIn t xs = true ↔ t ∈ xs := by
  unfold smemTagIn; simp

omit [OpLean.Lang.HwFp] in
private theorem hbmTidIn_iff {t : Nat} {xs : List Nat} : hbmTidIn t xs = true ↔ t ∈ xs := by
  unfold hbmTidIn; simp

/-- Stepping `x` from any state below `stF` succeeds and stays below `stF`. -/
private def SmemStepIn {NW : Nat} (stF : SmemEpochState) (x : TaggedProgItem NW) : Prop :=
  ∀ st, PairSub st stF → ∃ st', stepTaggedSmem st x = some st' ∧ PairSub st' stF

private def HbmStepIn {NW : Nat} (stF : HbmEpochState) (x : TaggedProgItem NW) : Prop :=
  ∀ st, PairSub st stF → ∃ st', stepTaggedHbm st x = some st' ∧ PairSub st' stF

omit [OpLean.Lang.HwFp] in
private theorem smemStepIn_of_id {NW : Nat} {stF : SmemEpochState} {x : TaggedProgItem NW}
    (h : ∀ st, stepTaggedSmem st x = some st) : SmemStepIn stF x :=
  fun st hs => ⟨st, h st, hs⟩

omit [OpLean.Lang.HwFp] in
private theorem hbmStepIn_of_id {NW : Nat} {stF : HbmEpochState} {x : TaggedProgItem NW}
    (h : ∀ st, stepTaggedHbm st x = some st) : HbmStepIn stF x :=
  fun st hs => ⟨st, h st, hs⟩

omit [OpLean.Lang.HwFp] in
private theorem smemStepIn_write {NW : Nat} {t : TaggedWaveOp NW} {id s : Nat} {p : Bool}
    {stF : SmemEpochState} (hw : t.smemWrite? = some (id, s, p)) (hr : t.smemRead? = none)
    (hIn : (id, s) ∈ stF.1) (hOut : (id, s) ∉ stF.2) : SmemStepIn stF (.atomic t) := by
  intro st hst
  have hn : smemTagIn (id, s) st.2 = false := by
    cases hb : smemTagIn (id, s) st.2
    · rfl
    · exact absurd (hst.2 _ (smemTagIn_iff.1 hb)) hOut
  refine ⟨(smemAddTag (id, s) st.1, st.2), by simp [stepTaggedSmem, hw, hr, hn], ?_, hst.2⟩
  intro x hx
  rcases (mem_smemAddTag _ _ _).1 hx with rfl | hx
  · exact hIn
  · exact hst.1 x hx

omit [OpLean.Lang.HwFp] in
private theorem smemStepIn_read {NW : Nat} {t : TaggedWaveOp NW} {id s : Nat}
    {stF : SmemEpochState} (hw : t.smemWrite? = none) (hr : t.smemRead? = some (id, s))
    (hIn : (id, s) ∈ stF.2) (hOut : (id, s) ∉ stF.1) : SmemStepIn stF (.atomic t) := by
  intro st hst
  have hn : smemTagIn (id, s) st.1 = false := by
    cases hb : smemTagIn (id, s) st.1
    · rfl
    · exact absurd (hst.1 _ (smemTagIn_iff.1 hb)) hOut
  refine ⟨(st.1, smemAddTag (id, s) st.2), by simp [stepTaggedSmem, hw, hr, hn], hst.1, ?_⟩
  intro x hx
  rcases (mem_smemAddTag _ _ _).1 hx with rfl | hx
  · exact hIn
  · exact hst.2 x hx

omit [OpLean.Lang.HwFp] in
private theorem hbmStepIn_write {NW : Nat} {t : TaggedWaveOp NW} {tid ld : Nat}
    {lay : MatrixTileSpec} {stF : HbmEpochState}
    (hw : t.hbmWrite? = some (tid, ld, lay)) (hr : t.hbmReadTid? = none)
    (hLay : storeLayoutCanonical lay = true) (hIn : storeSigOf tid ld lay ∈ stF.1)
    (hAll : ∀ s ∈ stF.1, s.1 = tid → s = storeSigOf tid ld lay) (hOut : tid ∉ stF.2) :
    HbmStepIn stF (.atomic t) := by
  intro st hst
  have hc : st.1.all (fun s => !(s.1 == tid) || s == storeSigOf tid ld lay) = true := by
    rw [List.all_eq_true]
    intro s hs
    by_cases h1 : s.1 = tid
    · simp [hAll s (hst.1 s hs) h1]
    · simp [h1]
  have hn : hbmTidIn tid st.2 = false := by
    cases hb : hbmTidIn tid st.2
    · rfl
    · exact absurd (hst.2 _ (hbmTidIn_iff.1 hb)) hOut
  refine ⟨(hbmAddSig (storeSigOf tid ld lay) st.1, st.2), ?_, ?_, hst.2⟩
  · simp only [stepTaggedHbm, hw, hr, hLay, hc, hn, Bool.not_true, Bool.or_self,
      Bool.false_eq_true, ↓reduceIte]
  · intro x hx
    rcases (mem_hbmAddSig _ _ _).1 hx with rfl | hx
    · exact hIn
    · exact hst.1 x hx

omit [OpLean.Lang.HwFp] in
private theorem checkUnrolledSmem_of_stepIn {NW : Nat} {stF : SmemEpochState}
    {xs : List (TaggedProgItem NW)} (hx : ∀ x ∈ xs, SmemStepIn stF x) :
    ∀ stA, PairSub stA stF → ∃ stA', checkUnrolledSmem stA xs = some stA' ∧ PairSub stA' stF := by
  induction xs with
  | nil => intro stA h; exact ⟨stA, rfl, h⟩
  | cons x xs ih =>
      intro stA h
      obtain ⟨s1, e1, p1⟩ := hx x List.mem_cons_self stA h
      obtain ⟨s2, e2, p2⟩ := ih (fun y hy => hx y (List.mem_cons_of_mem _ hy)) s1 p1
      exact ⟨s2, by simp [checkUnrolledSmem, Option.bind, e1, e2], p2⟩

omit [OpLean.Lang.HwFp] in
private theorem checkUnrolledHbm_of_stepIn {NW : Nat} {stF : HbmEpochState}
    {xs : List (TaggedProgItem NW)} (hx : ∀ x ∈ xs, HbmStepIn stF x) :
    ∀ stA, PairSub stA stF → ∃ stA', checkUnrolledHbm stA xs = some stA' ∧ PairSub stA' stF := by
  induction xs with
  | nil => intro stA h; exact ⟨stA, rfl, h⟩
  | cons x xs ih =>
      intro stA h
      obtain ⟨s1, e1, p1⟩ := hx x List.mem_cons_self stA h
      obtain ⟨s2, e2, p2⟩ := ih (fun y hy => hx y (List.mem_cons_of_mem _ hy)) s1 p1
      exact ⟨s2, by simp [checkUnrolledHbm, Option.bind, e1, e2], p2⟩

omit [OpLean.Lang.HwFp] in
private theorem checkUnrolledSmem_cons_nop {NW : Nat} {x : TaggedProgItem NW}
    (h : ∀ st, stepTaggedSmem st x = some st) {st : SmemEpochState}
    {xs : List (TaggedProgItem NW)} :
    checkUnrolledSmem st (x :: xs) = checkUnrolledSmem st xs := by
  simp [checkUnrolledSmem, Option.bind, h]

omit [OpLean.Lang.HwFp] in
private theorem checkUnrolledHbm_cons_nop {NW : Nat} {x : TaggedProgItem NW}
    (h : ∀ st, stepTaggedHbm st x = some st) {st : HbmEpochState}
    {xs : List (TaggedProgItem NW)} :
    checkUnrolledHbm st (x :: xs) = checkUnrolledHbm st xs := by
  simp [checkUnrolledHbm, Option.bind, h]

omit [OpLean.Lang.HwFp] in
private theorem checkUnrolledSmem_nop_prefix {NW : Nat} {ys zs : List (TaggedProgItem NW)}
    (h : ∀ x ∈ ys, ∀ st, stepTaggedSmem st x = some st) {st : SmemEpochState} :
    checkUnrolledSmem st (ys ++ zs) = checkUnrolledSmem st zs := by
  induction ys with
  | nil => rfl
  | cons y ys ih =>
      rw [List.cons_append, checkUnrolledSmem_cons_nop (h y List.mem_cons_self),
        ih (fun x hx => h x (List.mem_cons_of_mem _ hx))]

omit [OpLean.Lang.HwFp] in
private theorem checkUnrolledHbm_nop_prefix {NW : Nat} {ys zs : List (TaggedProgItem NW)}
    (h : ∀ x ∈ ys, ∀ st, stepTaggedHbm st x = some st) {st : HbmEpochState} :
    checkUnrolledHbm st (ys ++ zs) = checkUnrolledHbm st zs := by
  induction ys with
  | nil => rfl
  | cons y ys ih =>
      rw [List.cons_append, checkUnrolledHbm_cons_nop (h y List.mem_cons_self),
        ih (fun x hx => h x (List.mem_cons_of_mem _ hx))]

/-! ### Items of tag lists -/

/-- The shadow record of a tag (the item `MTagItem.shadow NW (.op τ)`). -/
private def shadowOp (NW : Nat) (τ : MTag) : TaggedWaveOp NW :=
  { op := idWaveOp NW
    smemWrite? := if τ.hbmWrite?.isSome then some (0, 0, false) else none
    smemRead? := if τ.gload then some (0, 0) else none }

omit [OpLean.Lang.HwFp] in
private theorem tile_smem_nop {NW : Nat} {τ : MTag} (hw : τ.smemWrite? = none)
    (hr : τ.smemRead? = none) : ∀ st, stepTaggedSmem st (MTagItem.tile NW (.op τ)) = some st := by
  intro st; simp [MTagItem.tile, MTag.tagged, stepTaggedSmem, hw, hr]

omit [OpLean.Lang.HwFp] in
private theorem tile_hbm_nop {NW : Nat} {τ : MTag} (hw : τ.hbmWrite? = none) :
    ∀ st, stepTaggedHbm st (MTagItem.tile NW (.op τ)) = some st := by
  intro st; simp [MTagItem.tile, MTag.tagged, stepTaggedHbm, hw]

omit [OpLean.Lang.HwFp] in
private theorem shadow_nop {NW : Nat} {τ : MTag} (hw : τ.hbmWrite? = none)
    (hg : τ.gload = false) : ∀ st, stepTaggedSmem st (MTagItem.shadow NW (.op τ)) = some st := by
  intro st; simp [MTagItem.shadow, stepTaggedSmem, hw, hg]

omit [OpLean.Lang.HwFp] in
private theorem tile_smemStepIn_write {NW : Nat} {τ : MTag} {id s : Nat} {p : Bool}
    {stF : SmemEpochState} (hw : τ.smemWrite? = some (id, s, p)) (hr : τ.smemRead? = none)
    (hIn : (id, s) ∈ stF.1) (hOut : (id, s) ∉ stF.2) :
    SmemStepIn stF (MTagItem.tile NW (.op τ)) :=
  smemStepIn_write (t := τ.tagged (idWaveOp NW)) hw hr hIn hOut

omit [OpLean.Lang.HwFp] in
private theorem tile_smemStepIn_read {NW : Nat} {τ : MTag} {id s : Nat}
    {stF : SmemEpochState} (hw : τ.smemWrite? = none) (hr : τ.smemRead? = some (id, s))
    (hIn : (id, s) ∈ stF.2) (hOut : (id, s) ∉ stF.1) :
    SmemStepIn stF (MTagItem.tile NW (.op τ)) :=
  smemStepIn_read (t := τ.tagged (idWaveOp NW)) hw hr hIn hOut

omit [OpLean.Lang.HwFp] in
private theorem tile_hbmStepIn_write {NW : Nat} {τ : MTag} {tid ld : Nat}
    {lay : MatrixTileSpec} {stF : HbmEpochState}
    (hw : τ.hbmWrite? = some (tid, ld, lay)) (hLay : storeLayoutCanonical lay = true)
    (hIn : storeSigOf tid ld lay ∈ stF.1)
    (hAll : ∀ s ∈ stF.1, s.1 = tid → s = storeSigOf tid ld lay) (hOut : tid ∉ stF.2) :
    HbmStepIn stF (MTagItem.tile NW (.op τ)) :=
  hbmStepIn_write (t := τ.tagged (idWaveOp NW)) hw rfl hLay hIn hAll hOut

omit [OpLean.Lang.HwFp] in
private theorem shadow_smemStepIn_write {NW : Nat} {τ : MTag} {stF : SmemEpochState}
    (hw : τ.hbmWrite?.isSome = true) (hg : τ.gload = false)
    (hIn : ((0 : Nat), (0 : Nat)) ∈ stF.1) (hOut : ((0 : Nat), (0 : Nat)) ∉ stF.2) :
    SmemStepIn stF (MTagItem.shadow NW (.op τ)) :=
  smemStepIn_write (t := shadowOp NW τ) (id := 0) (s := 0) (p := false)
    (by simp [shadowOp, hw]) (by simp [shadowOp, hg]) hIn hOut

omit [OpLean.Lang.HwFp] in
private theorem shadow_smemStepIn_read {NW : Nat} {τ : MTag} {stF : SmemEpochState}
    (hw : τ.hbmWrite? = none) (hg : τ.gload = true)
    (hIn : ((0 : Nat), (0 : Nat)) ∈ stF.2) (hOut : ((0 : Nat), (0 : Nat)) ∉ stF.1) :
    SmemStepIn stF (MTagItem.shadow NW (.op τ)) :=
  smemStepIn_read (t := shadowOp NW τ) (id := 0) (s := 0)
    (by simp [shadowOp, hw]) (by simp [shadowOp, hg]) hIn hOut

/-! ### Structured checks of leaves -/

omit [OpLean.Lang.HwFp] in
private theorem chk_stage {stB stF : SmemEpochState} {id : Nat} {src : TileReg} {st : Nat}
    {w : GWidth} (h : HStmt.checkBarrierEpoch stB (.stageToSmem id src st w) = some stF) :
    (id, st) ∈ stF.1 ∧ (id, st) ∉ stF.2 ∧ PairSub stB stF := by
  obtain ⟨ws, rs⟩ := stB
  simp only [HStmt.checkBarrierEpoch] at h
  split at h
  · cases h
  · rename_i hn
    cases h
    exact ⟨(mem_smemAddTag _ _ _).2 (Or.inl rfl), fun hm => hn (smemTagIn_iff.2 hm),
      fun x hx => (mem_smemAddTag _ _ _).2 (Or.inr hx), fun y hy => hy⟩

omit [OpLean.Lang.HwFp] in
private theorem chk_load {stB stF : SmemEpochState} {dst : TileReg} {id st : Nat} {w : GWidth}
    {sel : SmemWaveSel}
    (h : HStmt.checkBarrierEpoch stB (.loadFromSmem dst id st w sel) = some stF) :
    (id, st) ∈ stF.2 ∧ (id, st) ∉ stF.1 ∧ PairSub stB stF := by
  obtain ⟨ws, rs⟩ := stB
  simp only [HStmt.checkBarrierEpoch] at h
  split at h
  · cases h
  · rename_i hn
    cases h
    exact ⟨(mem_smemAddTag _ _ _).2 (Or.inl rfl), fun hm => hn (smemTagIn_iff.2 hm),
      fun x hx => hx, fun y hy => (mem_smemAddTag _ _ _).2 (Or.inr hy)⟩

omit [OpLean.Lang.HwFp] in
private theorem hchk_loadM {stB stF : HbmEpochState} {dst : TileReg}
    {tid ld i sc b : Nat} {r : Bool} {el tx : Nat} {w : GWidth} {lay : MatrixTileSpec}
    (h : HStmt.checkSameEpochHbm stB (.loadMatrixTile dst tid ld i sc b r el tx w lay) = some stF) :
    PairSub stB stF := by
  obtain ⟨ws, rs⟩ := stB
  simp only [HStmt.checkSameEpochHbm] at h
  split at h
  · cases h
  · cases h
    exact ⟨fun x hx => hx, fun y hy => (mem_hbmAddTid _ _ _).2 (Or.inr hy)⟩

omit [OpLean.Lang.HwFp] in
private theorem hchk_store {stB stF : HbmEpochState} {src : TileReg} {tid ld pe pt : Nat}
    {w : GWidth} {lay : MatrixTileSpec}
    (h : HStmt.checkSameEpochHbm stB (.storeMatrixTile src tid ld pe pt w lay) = some stF) :
    storeLayoutCanonical lay = true ∧ storeSigOf tid ld lay ∈ stF.1 ∧
      (∀ s ∈ stF.1, s.1 = tid → s = storeSigOf tid ld lay) ∧ tid ∉ stF.2 ∧ PairSub stB stF := by
  obtain ⟨ws, rs⟩ := stB
  simp only [HStmt.checkSameEpochHbm] at h
  split at h
  · cases h
  · rename_i hn
    cases h
    have hLay : storeLayoutCanonical lay = true := by
      by_contra hF; simp [Bool.eq_false_iff.mpr hF] at hn
    have hAll : ws.all (fun s => !(s.1 == tid) || s == storeSigOf tid ld lay) = true := by
      by_contra hF; simp [Bool.eq_false_iff.mpr hF] at hn
    have hTid : hbmTidIn tid rs = false := by
      by_contra hF; simp [hF] at hn
    refine ⟨hLay, (mem_hbmAddSig _ _ _).2 (Or.inl rfl), ?_, fun hm => ?_,
      fun x hx => (mem_hbmAddSig _ _ _).2 (Or.inr hx), fun y hy => hy⟩
    · intro s hs hs1
      rcases (mem_hbmAddSig _ _ _).1 hs with rfl | hs
      · rfl
      · have := List.all_eq_true.1 hAll s hs
        simpa [hs1] using this
    · rw [hbmTidIn_iff.2 hm] at hTid; cases hTid

/-! ### Generic `SmemSpecFor` / `HbmSpecFor` lemmas -/

omit [OpLean.Lang.HwFp] in
private theorem smemSpec_leaf {NW : Nat} {s : HStmt} {xs : List (TaggedProgItem NW)}
    (h : ∀ stB stF, HStmt.checkBarrierEpoch stB s = some stF →
      PairSub stB stF ∧ ∀ x ∈ xs, SmemStepIn stF x) : SmemSpecFor s xs := by
  intro stA stB stF hSub hc
  obtain ⟨h1, h2⟩ := h stB stF hc
  exact checkUnrolledSmem_of_stepIn h2 stA (pairSub_trans hSub h1)

omit [OpLean.Lang.HwFp] in
private theorem hbmSpec_leaf {NW : Nat} {s : HStmt} {xs : List (TaggedProgItem NW)}
    (h : ∀ stB stF, HStmt.checkSameEpochHbm stB s = some stF →
      PairSub stB stF ∧ ∀ x ∈ xs, HbmStepIn stF x) : HbmSpecFor s xs := by
  intro stA stB stF hSub hc
  obtain ⟨h1, h2⟩ := h stB stF hc
  exact checkUnrolledHbm_of_stepIn h2 stA (pairSub_trans hSub h1)

omit [OpLean.Lang.HwFp] in
private theorem smemSpec_seq {NW : Nat} {a b : HStmt} {xa xb : List (TaggedProgItem NW)}
    (ha : SmemSpecFor a xa) (hb : SmemSpecFor b xb) : SmemSpecFor (.seq a b) (xa ++ xb) := by
  intro stA stB stF hSub h
  simp only [HStmt.checkBarrierEpoch] at h
  rcases h1 : HStmt.checkBarrierEpoch stB a with _ | stM
  · simp [h1] at h
  simp only [h1] at h
  obtain ⟨s1, e1, p1⟩ := ha stA stB stM hSub h1
  obtain ⟨s2, e2, p2⟩ := hb s1 stM stF p1 h
  exact ⟨s2, by simp [checkUnrolledSmem_append, e1, e2], p2⟩

omit [OpLean.Lang.HwFp] in
private theorem hbmSpec_seq {NW : Nat} {a b : HStmt} {xa xb : List (TaggedProgItem NW)}
    (ha : HbmSpecFor a xa) (hb : HbmSpecFor b xb) : HbmSpecFor (.seq a b) (xa ++ xb) := by
  intro stA stB stF hSub h
  simp only [HStmt.checkSameEpochHbm] at h
  rcases h1 : HStmt.checkSameEpochHbm stB a with _ | stM
  · simp [h1] at h
  simp only [h1] at h
  obtain ⟨s1, e1, p1⟩ := ha stA stB stM hSub h1
  obtain ⟨s2, e2, p2⟩ := hb s1 stM stF p1 h
  exact ⟨s2, by simp [checkUnrolledHbm_append, e1, e2], p2⟩

omit [OpLean.Lang.HwFp] in
private theorem smemSpec_parGrid {NW : Nat} {tag : String} {dims : List GDimExpr} {waves : Nat}
    {b : HStmt} {xs : List (TaggedProgItem NW)} (h : SmemSpecFor b xs) :
    SmemSpecFor (.parGrid tag dims waves b) xs := by
  intro stA stB stF hSub hc
  exact h stA stB stF hSub hc

omit [OpLean.Lang.HwFp] in
private theorem hbmSpec_parGrid {NW : Nat} {tag : String} {dims : List GDimExpr} {waves : Nat}
    {b : HStmt} {xs : List (TaggedProgItem NW)} (h : HbmSpecFor b xs) :
    HbmSpecFor (.parGrid tag dims waves b) xs := by
  intro stA stB stF hSub hc
  exact h stA stB stF hSub hc

omit [OpLean.Lang.HwFp] in
/-- One pass over a `LoopTags` list, for the staging checker: started below the post-prologue
state or below the fixed-point state, it ends below the merged epilogue state. -/
private theorem smemLoop {NW : Nat} {s0 s1 e a0 a1 ae : HStmt} {g : MTagItem → TaggedProgItem NW}
    (hg0 : ∀ t, TagSpec NW s0 t → SmemSpecFor a0 (t.map g))
    (hg1 : ∀ t, TagSpec NW s1 t → SmemSpecFor a1 (t.map g))
    (hge : ∀ t, TagSpec NW e t → SmemSpecFor ae (t.map g))
    (hnop : ∀ st, stepTaggedSmem st (g (MTagItem.op {})) = some st)
    {stP st0a st1a st0b st1b stE0 stE1 stF : SmemEpochState}
    (h0a : HStmt.checkBarrierEpoch stP a0 = some st0a)
    (h1a : HStmt.checkBarrierEpoch st0a a1 = some st1a)
    (h0b : HStmt.checkBarrierEpoch st1a a0 = some st0b)
    (h1b : HStmt.checkBarrierEpoch st0b a1 = some st1b)
    (he0 : HStmt.checkBarrierEpoch stP ae = some stE0)
    (he1 : HStmt.checkBarrierEpoch st1b ae = some stE1)
    (hab : PairSub st1a st1b) (hba : PairSub st1b st1a)
    (hE0 : PairSub stE0 stF) (hE1 : PairSub stE1 stF)
    {tl : List MTagItem} (hl : LoopTags NW s0 s1 e tl) :
    ∀ cur, (PairSub cur stP ∨ PairSub cur st1a) →
      ∃ r, checkUnrolledSmem cur (tl.map g) = some r ∧ PairSub r stF := by
  induction hl with
  | @exit te hte =>
      intro cur hcur
      rw [List.map_cons, checkUnrolledSmem_cons_nop hnop]
      rcases hcur with hc | hc
      · obtain ⟨r, er, sr⟩ := hge te hte cur stP stE0 hc he0
        exact ⟨r, er, pairSub_trans sr hE0⟩
      · obtain ⟨r, er, sr⟩ := hge te hte cur st1b stE1 (pairSub_trans hc hab) he1
        exact ⟨r, er, pairSub_trans sr hE1⟩
  | @iter t0 t1 rest h0 h1 _ ih =>
      intro cur hcur
      obtain ⟨r1, e1, s1'⟩ : ∃ r1, checkUnrolledSmem cur ((t0 ++ t1).map g) = some r1 ∧
          PairSub r1 st1a := by
        rcases hcur with hc | hc
        · obtain ⟨r0, e0, s0'⟩ := hg0 t0 h0 cur stP st0a hc h0a
          obtain ⟨r1, e1, s1'⟩ := hg1 t1 h1 r0 st0a st1a s0' h1a
          exact ⟨r1, by rw [List.map_append, checkUnrolledSmem_append, e0]; exact e1, s1'⟩
        · obtain ⟨r0, e0, s0'⟩ := hg0 t0 h0 cur st1a st0b hc h0b
          obtain ⟨r1, e1, s1'⟩ := hg1 t1 h1 r0 st0b st1b s0' h1b
          exact ⟨r1, by rw [List.map_append, checkUnrolledSmem_append, e0]; exact e1,
            pairSub_trans s1' hba⟩
      obtain ⟨r, er, sr⟩ := ih r1 (Or.inr s1')
      refine ⟨r, ?_, sr⟩
      have hm : (MTagItem.op {} :: (t0 ++ t1 ++ MTagItem.op {} :: rest)).map g =
          g (MTagItem.op {}) :: ((t0 ++ t1).map g ++ (g (MTagItem.op {}) :: rest.map g)) := by
        simp
      rw [hm, checkUnrolledSmem_cons_nop hnop, checkUnrolledSmem_append, e1]
      exact (checkUnrolledSmem_cons_nop hnop).trans er

omit [OpLean.Lang.HwFp] in
private theorem hbmLoop {NW : Nat} {s0 s1 e a0 a1 ae : HStmt} {g : MTagItem → TaggedProgItem NW}
    (hg0 : ∀ t, TagSpec NW s0 t → HbmSpecFor a0 (t.map g))
    (hg1 : ∀ t, TagSpec NW s1 t → HbmSpecFor a1 (t.map g))
    (hge : ∀ t, TagSpec NW e t → HbmSpecFor ae (t.map g))
    (hnop : ∀ st, stepTaggedHbm st (g (MTagItem.op {})) = some st)
    {stP st0a st1a st0b st1b stE0 stE1 stF : HbmEpochState}
    (h0a : HStmt.checkSameEpochHbm stP a0 = some st0a)
    (h1a : HStmt.checkSameEpochHbm st0a a1 = some st1a)
    (h0b : HStmt.checkSameEpochHbm st1a a0 = some st0b)
    (h1b : HStmt.checkSameEpochHbm st0b a1 = some st1b)
    (he0 : HStmt.checkSameEpochHbm stP ae = some stE0)
    (he1 : HStmt.checkSameEpochHbm st1b ae = some stE1)
    (hab : PairSub st1a st1b) (hba : PairSub st1b st1a)
    (hE0 : PairSub stE0 stF) (hE1 : PairSub stE1 stF)
    {tl : List MTagItem} (hl : LoopTags NW s0 s1 e tl) :
    ∀ cur, (PairSub cur stP ∨ PairSub cur st1a) →
      ∃ r, checkUnrolledHbm cur (tl.map g) = some r ∧ PairSub r stF := by
  induction hl with
  | @exit te hte =>
      intro cur hcur
      rw [List.map_cons, checkUnrolledHbm_cons_nop hnop]
      rcases hcur with hc | hc
      · obtain ⟨r, er, sr⟩ := hge te hte cur stP stE0 hc he0
        exact ⟨r, er, pairSub_trans sr hE0⟩
      · obtain ⟨r, er, sr⟩ := hge te hte cur st1b stE1 (pairSub_trans hc hab) he1
        exact ⟨r, er, pairSub_trans sr hE1⟩
  | @iter t0 t1 rest h0 h1 _ ih =>
      intro cur hcur
      obtain ⟨r1, e1, s1'⟩ : ∃ r1, checkUnrolledHbm cur ((t0 ++ t1).map g) = some r1 ∧
          PairSub r1 st1a := by
        rcases hcur with hc | hc
        · obtain ⟨r0, e0, s0'⟩ := hg0 t0 h0 cur stP st0a hc h0a
          obtain ⟨r1, e1, s1'⟩ := hg1 t1 h1 r0 st0a st1a s0' h1a
          exact ⟨r1, by rw [List.map_append, checkUnrolledHbm_append, e0]; exact e1, s1'⟩
        · obtain ⟨r0, e0, s0'⟩ := hg0 t0 h0 cur st1a st0b hc h0b
          obtain ⟨r1, e1, s1'⟩ := hg1 t1 h1 r0 st0b st1b s0' h1b
          exact ⟨r1, by rw [List.map_append, checkUnrolledHbm_append, e0]; exact e1,
            pairSub_trans s1' hba⟩
      obtain ⟨r, er, sr⟩ := ih r1 (Or.inr s1')
      refine ⟨r, ?_, sr⟩
      have hm : (MTagItem.op {} :: (t0 ++ t1 ++ MTagItem.op {} :: rest)).map g =
          g (MTagItem.op {}) :: ((t0 ++ t1).map g ++ (g (MTagItem.op {}) :: rest.map g)) := by
        simp
      rw [hm, checkUnrolledHbm_cons_nop hnop, checkUnrolledHbm_append, e1]
      exact (checkUnrolledHbm_cons_nop hnop).trans er

omit [OpLean.Lang.HwFp] in
private theorem smemSpec_pipelined {NW : Nat} {tag : String} {id : Nat} {ht : GDimExpr}
    {s0 s1 e ap a0 a1 ae : HStmt} {g : MTagItem → TaggedProgItem NW} {tp tl : List MTagItem}
    (hp : SmemSpecFor ap (tp.map g))
    (hg0 : ∀ t, TagSpec NW s0 t → SmemSpecFor a0 (t.map g))
    (hg1 : ∀ t, TagSpec NW s1 t → SmemSpecFor a1 (t.map g))
    (hge : ∀ t, TagSpec NW e t → SmemSpecFor ae (t.map g))
    (hnop : ∀ st, stepTaggedSmem st (g (MTagItem.op {})) = some st)
    (hl : LoopTags NW s0 s1 e tl) :
    SmemSpecFor (.pipelinedLoop tag id ht ap a0 a1 ae) ((tp ++ tl).map g) := by
  intro stA stB stF hSub hc
  simp only [HStmt.checkBarrierEpoch] at hc
  rcases hP : HStmt.checkBarrierEpoch stB ap with _ | stP
  · simp [hP] at hc
  simp only [hP] at hc
  rcases h0a : HStmt.checkBarrierEpoch stP a0 with _ | st0a
  · simp [h0a] at hc
  simp only [h0a] at hc
  rcases h1a : HStmt.checkBarrierEpoch st0a a1 with _ | st1a
  · simp [h1a] at hc
  simp only [h1a] at hc
  rcases h0b : HStmt.checkBarrierEpoch st1a a0 with _ | st0b
  · simp [h0b] at hc
  simp only [h0b] at hc
  rcases h1b : HStmt.checkBarrierEpoch st0b a1 with _ | st1b
  · simp [h1b] at hc
  simp only [h1b] at hc
  rcases he0 : HStmt.checkBarrierEpoch stP ae with _ | stE0
  · simp [he0] at hc
  rcases he1 : HStmt.checkBarrierEpoch st1b ae with _ | stE1
  · simp [he0, he1] at hc
  simp only [he0, he1] at hc
  cases hc
  obtain ⟨stPA, ePA, sPA⟩ := hp stA stB stP hSub hP
  have hAff : ∃ (k : Bool) (kw kr : List (Nat × Nat)), PairEvalSpec
      (fun st => (HStmt.checkBarrierEpoch st a0).bind (fun st' => HStmt.checkBarrierEpoch st' a1))
      k kw kr := by
    obtain ⟨k0, w0, r0, s0a⟩ := checkBarrierEpoch_affine a0
    obtain ⟨k1, w1, r1, s1a⟩ := checkBarrierEpoch_affine a1
    exact ⟨_, _, _, pairEvalSpec_compose s0a s1a⟩
  have hI := twoPass_idemp_of_affine hAff (st₀ := stP) (st₁ := st1a) (st₂ := st1b)
    (by simp [h0a, h1a]) (by simp [h0b, h1b])
  have hE0 : PairSub stE0 (smemMergeTags stE0.1 stE1.1, smemMergeTags stE0.2 stE1.2) :=
    ⟨fun x hx => (mem_smemMergeTags _ _ _).2 (Or.inl hx),
     fun y hy => (mem_smemMergeTags _ _ _).2 (Or.inl hy)⟩
  have hE1 : PairSub stE1 (smemMergeTags stE0.1 stE1.1, smemMergeTags stE0.2 stE1.2) :=
    ⟨fun x hx => (mem_smemMergeTags _ _ _).2 (Or.inr hx),
     fun y hy => (mem_smemMergeTags _ _ _).2 (Or.inr hy)⟩
  obtain ⟨r, er, sr⟩ := smemLoop hg0 hg1 hge hnop h0a h1a h0b h1b he0 he1 hI.1 hI.2 hE0 hE1 hl
    stPA (Or.inl sPA)
  exact ⟨r, by rw [List.map_append, checkUnrolledSmem_append, ePA]; exact er, sr⟩

omit [OpLean.Lang.HwFp] in
private theorem hbmSpec_pipelined {NW : Nat} {tag : String} {id : Nat} {ht : GDimExpr}
    {s0 s1 e ap a0 a1 ae : HStmt} {g : MTagItem → TaggedProgItem NW} {tp tl : List MTagItem}
    (hp : HbmSpecFor ap (tp.map g))
    (hg0 : ∀ t, TagSpec NW s0 t → HbmSpecFor a0 (t.map g))
    (hg1 : ∀ t, TagSpec NW s1 t → HbmSpecFor a1 (t.map g))
    (hge : ∀ t, TagSpec NW e t → HbmSpecFor ae (t.map g))
    (hnop : ∀ st, stepTaggedHbm st (g (MTagItem.op {})) = some st)
    (hl : LoopTags NW s0 s1 e tl) :
    HbmSpecFor (.pipelinedLoop tag id ht ap a0 a1 ae) ((tp ++ tl).map g) := by
  intro stA stB stF hSub hc
  simp only [HStmt.checkSameEpochHbm] at hc
  rcases hP : HStmt.checkSameEpochHbm stB ap with _ | stP
  · simp [hP] at hc
  simp only [hP] at hc
  rcases h0a : HStmt.checkSameEpochHbm stP a0 with _ | st0a
  · simp [h0a] at hc
  simp only [h0a] at hc
  rcases h1a : HStmt.checkSameEpochHbm st0a a1 with _ | st1a
  · simp [h1a] at hc
  simp only [h1a] at hc
  rcases h0b : HStmt.checkSameEpochHbm st1a a0 with _ | st0b
  · simp [h0b] at hc
  simp only [h0b] at hc
  rcases h1b : HStmt.checkSameEpochHbm st0b a1 with _ | st1b
  · simp [h1b] at hc
  simp only [h1b] at hc
  rcases he0 : HStmt.checkSameEpochHbm stP ae with _ | stE0
  · simp [he0] at hc
  rcases he1 : HStmt.checkSameEpochHbm st1b ae with _ | stE1
  · simp [he0, he1] at hc
  simp only [he0, he1] at hc
  cases hc
  obtain ⟨stPA, ePA, sPA⟩ := hp stA stB stP hSub hP
  have hAff : ∃ (k : Bool) (kw : List HbmStoreSig) (kr : List Nat), PairEvalSpec
      (fun st => (HStmt.checkSameEpochHbm st a0).bind (fun st' => HStmt.checkSameEpochHbm st' a1))
      k kw kr := by
    obtain ⟨k0, w0, r0, s0a⟩ := checkSameEpochHbm_affine a0
    obtain ⟨k1, w1, r1, s1a⟩ := checkSameEpochHbm_affine a1
    exact ⟨_, _, _, pairEvalSpec_compose s0a s1a⟩
  have hI := twoPass_idemp_of_affine hAff (st₀ := stP) (st₁ := st1a) (st₂ := st1b)
    (by simp [h0a, h1a]) (by simp [h0b, h1b])
  have hE0 : PairSub stE0 (hbmMergeSigs stE0.1 stE1.1, hbmMergeTids stE0.2 stE1.2) :=
    ⟨fun x hx => (mem_hbmMergeSigs _ _ _).2 (Or.inl hx),
     fun y hy => (mem_hbmMergeTids _ _ _).2 (Or.inl hy)⟩
  have hE1 : PairSub stE1 (hbmMergeSigs stE0.1 stE1.1, hbmMergeTids stE0.2 stE1.2) :=
    ⟨fun x hx => (mem_hbmMergeSigs _ _ _).2 (Or.inr hx),
     fun y hy => (mem_hbmMergeTids _ _ _).2 (Or.inr hy)⟩
  obtain ⟨r, er, sr⟩ := hbmLoop hg0 hg1 hge hnop h0a h1a h0b h1b he0 he1 hI.1 hI.2 hE0 hE1 hl
    stPA (Or.inl sPA)
  exact ⟨r, by rw [List.map_append, checkUnrolledHbm_append, ePA]; exact er, sr⟩

/-! ### The `TagSpec` lemmas -/

omit [OpLean.Lang.HwFp] in
theorem TagSpec.skip : TagSpec NW .skip [] := by
  refine ⟨?_, ?_, ?_⟩ <;> intro stA stB stF hSub hc <;> cases hc <;> exact ⟨stA, rfl, hSub⟩

omit [OpLean.Lang.HwFp] in
theorem TagSpec.syncThreads : TagSpec NW .syncThreads [MTagItem.barrier] := by
  refine ⟨?_, ?_, ?_⟩ <;> intro stA stB stF hSub hc <;> cases hc <;>
    exact ⟨([], []), rfl, pairSub_refl _⟩

omit [OpLean.Lang.HwFp] in
theorem TagSpec.seq {a b : HStmt} {ta tb : List MTagItem}
    (ha : TagSpec NW a ta) (hb : TagSpec NW b tb) : TagSpec NW (.seq a b) (ta ++ tb) := by
  refine ⟨?_, ?_, ?_⟩ <;> simp only [List.map_append]
  · exact smemSpec_seq ha.smem hb.smem
  · exact hbmSpec_seq ha.hbm hb.hbm
  · exact smemSpec_seq ha.shadow hb.shadow

omit [OpLean.Lang.HwFp] in
theorem TagSpec.parGrid {tag dims waves} {b : HStmt} {t : List MTagItem}
    (h : TagSpec NW b t) : TagSpec NW (.parGrid tag dims waves b) t :=
  ⟨smemSpec_parGrid h.smem, hbmSpec_parGrid h.hbm, smemSpec_parGrid h.shadow⟩

omit [OpLean.Lang.HwFp] in
/-- Untagged operations may be put in front of a covered tag list. -/
theorem TagSpec.prepend_untagged {s : HStmt} {pre tags : List MTagItem}
    (hpre : ∀ x ∈ pre, x = MTagItem.op {}) (h : TagSpec NW s tags) :
    TagSpec NW s (pre ++ tags) := by
  have n1 : ∀ x ∈ pre.map (MTagItem.tile NW), ∀ st, stepTaggedSmem st x = some st := by
    intro x hx st
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    rw [hpre y hy]; exact tile_smem_nop (τ := {}) rfl rfl st
  have n2 : ∀ x ∈ pre.map (MTagItem.tile NW), ∀ st, stepTaggedHbm st x = some st := by
    intro x hx st
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    rw [hpre y hy]; exact tile_hbm_nop (τ := {}) rfl st
  have n3 : ∀ x ∈ pre.map (MTagItem.shadow NW), ∀ st, stepTaggedSmem st x = some st := by
    intro x hx st
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    rw [hpre y hy]; exact shadow_nop (τ := {}) rfl rfl st
  refine ⟨?_, ?_, ?_⟩ <;> intro stA stB stF hSub hc <;> rw [List.map_append]
  · rw [checkUnrolledSmem_nop_prefix n1]; exact h.smem stA stB stF hSub hc
  · rw [checkUnrolledHbm_nop_prefix n2]; exact h.hbm stA stB stF hSub hc
  · rw [checkUnrolledSmem_nop_prefix n3]; exact h.shadow stA stB stF hSub hc

omit [OpLean.Lang.HwFp] in
private theorem privLeaf_props {s : HStmt} (hs : s.isPrivLeaf = true) :
    (∀ st, HStmt.checkBarrierEpoch st s = some st) ∧
    (∀ st, HStmt.checkSameEpochHbm st s = some st) ∧ s.loadStoreShadow = .skip := by
  cases s <;> first
    | (cases hs; done)
    | exact ⟨fun _ => rfl, fun _ => rfl, rfl⟩

omit [OpLean.Lang.HwFp] in
theorem TagSpec.privLeaf {s : HStmt} (hs : s.isPrivLeaf = true) {tags : List MTagItem}
    (h : ∀ x ∈ tags, x = MTagItem.op {}) : TagSpec NW s tags := by
  obtain ⟨h1, h2, h3⟩ := privLeaf_props hs
  have base : TagSpec NW s [] := by
    refine ⟨?_, ?_, ?_⟩ <;> intro stA stB stF hSub hc
    · rw [h1] at hc; cases hc; exact ⟨stA, rfl, hSub⟩
    · rw [h2] at hc; cases hc; exact ⟨stA, rfl, hSub⟩
    · rw [h3] at hc; cases hc; exact ⟨stA, rfl, hSub⟩
  have := TagSpec.prepend_untagged h base
  rwa [List.append_nil] at this

omit [OpLean.Lang.HwFp] in
theorem TagSpec.stageToSmem {id : Nat} {src : TileReg} {st : Nat} {width : GWidth}
    {tags : List MTagItem}
    (h : ∀ x ∈ tags, ∃ τ : MTag, x = MTagItem.op τ ∧ τ.smemRead? = none ∧ τ.hbmWrite? = none ∧
      τ.gload = false ∧ (τ.smemWrite? = none ∨ τ.smemWrite? = some (id, st, false))) :
    TagSpec NW (.stageToSmem id src st width) tags := by
  refine ⟨smemSpec_leaf fun stB stF hc => ?_, hbmSpec_leaf fun stB stF hc => ?_,
    smemSpec_leaf fun stB stF hc => ?_⟩
  · obtain ⟨hIn, hOut, hSub⟩ := chk_stage hc
    refine ⟨hSub, fun x hx => ?_⟩
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    obtain ⟨τ, rfl, hr, -, -, hw⟩ := h y hy
    rcases hw with hw | hw
    · exact smemStepIn_of_id (tile_smem_nop hw hr)
    · exact tile_smemStepIn_write hw hr hIn hOut
  · cases hc
    refine ⟨pairSub_refl _, fun x hx => ?_⟩
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    obtain ⟨τ, rfl, -, hh, -, -⟩ := h y hy
    exact hbmStepIn_of_id (tile_hbm_nop hh)
  · cases hc
    refine ⟨pairSub_refl _, fun x hx => ?_⟩
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    obtain ⟨τ, rfl, -, hh, hg, -⟩ := h y hy
    exact smemStepIn_of_id (shadow_nop hh hg)

omit [OpLean.Lang.HwFp] in
theorem TagSpec.loadFromSmem {dst : TileReg} {id st : Nat} {width : GWidth} {sel : SmemWaveSel}
    {tags : List MTagItem}
    (h : ∀ x ∈ tags, ∃ τ : MTag, x = MTagItem.op τ ∧ τ.smemWrite? = none ∧ τ.hbmWrite? = none ∧
      τ.gload = false ∧ (τ.smemRead? = none ∨ τ.smemRead? = some (id, st))) :
    TagSpec NW (.loadFromSmem dst id st width sel) tags := by
  refine ⟨smemSpec_leaf fun stB stF hc => ?_, hbmSpec_leaf fun stB stF hc => ?_,
    smemSpec_leaf fun stB stF hc => ?_⟩
  · obtain ⟨hIn, hOut, hSub⟩ := chk_load hc
    refine ⟨hSub, fun x hx => ?_⟩
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    obtain ⟨τ, rfl, hw, -, -, hr⟩ := h y hy
    rcases hr with hr | hr
    · exact smemStepIn_of_id (tile_smem_nop hw hr)
    · exact tile_smemStepIn_read hw hr hIn hOut
  · cases hc
    refine ⟨pairSub_refl _, fun x hx => ?_⟩
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    obtain ⟨τ, rfl, -, hh, -, -⟩ := h y hy
    exact hbmStepIn_of_id (tile_hbm_nop hh)
  · cases hc
    refine ⟨pairSub_refl _, fun x hx => ?_⟩
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    obtain ⟨τ, rfl, -, hh, hg, -⟩ := h y hy
    exact smemStepIn_of_id (shadow_nop hh hg)

omit [OpLean.Lang.HwFp] in
theorem TagSpec.loadMatrixTile {dst tid ldParamId iterId iterScale iterBias isRowByWgY elems tx
    width layout} {tags : List MTagItem}
    (h : ∀ x ∈ tags, ∃ τ : MTag, x = MTagItem.op τ ∧ τ.smemWrite? = none ∧ τ.smemRead? = none ∧
      τ.hbmWrite? = none) :
    TagSpec NW (.loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY elems tx
      width layout) tags := by
  refine ⟨smemSpec_leaf fun stB stF hc => ?_, hbmSpec_leaf fun stB stF hc => ?_,
    smemSpec_leaf fun stB stF hc => ?_⟩
  · cases hc
    refine ⟨pairSub_refl _, fun x hx => ?_⟩
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    obtain ⟨τ, rfl, hw, hr, -⟩ := h y hy
    exact smemStepIn_of_id (tile_smem_nop hw hr)
  · refine ⟨hchk_loadM hc, fun x hx => ?_⟩
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    obtain ⟨τ, rfl, -, -, hh⟩ := h y hy
    exact hbmStepIn_of_id (tile_hbm_nop hh)
  · obtain ⟨hIn, hOut, hSub⟩ := chk_load hc
    refine ⟨hSub, fun x hx => ?_⟩
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    obtain ⟨τ, rfl, -, -, hh⟩ := h y hy
    cases hg : τ.gload
    · exact smemStepIn_of_id (shadow_nop hh hg)
    · exact shadow_smemStepIn_read hh hg hIn hOut

omit [OpLean.Lang.HwFp] in
theorem TagSpec.storeMatrixTile {srcAcc tid ldParamId perStoreElems perStoreTx width lay}
    {tags : List MTagItem}
    (h : ∀ x ∈ tags, ∃ τ : MTag, x = MTagItem.op τ ∧ τ.smemWrite? = none ∧ τ.smemRead? = none ∧
      τ.gload = false ∧ (τ.hbmWrite? = none ∨ τ.hbmWrite? = some (tid, ldParamId, lay))) :
    TagSpec NW (.storeMatrixTile srcAcc tid ldParamId perStoreElems perStoreTx width lay) tags := by
  refine ⟨smemSpec_leaf fun stB stF hc => ?_, hbmSpec_leaf fun stB stF hc => ?_,
    smemSpec_leaf fun stB stF hc => ?_⟩
  · cases hc
    refine ⟨pairSub_refl _, fun x hx => ?_⟩
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    obtain ⟨τ, rfl, hw, hr, -⟩ := h y hy
    exact smemStepIn_of_id (tile_smem_nop hw hr)
  · obtain ⟨hLay, hIn, hAll, hOut, hSub⟩ := hchk_store hc
    refine ⟨hSub, fun x hx => ?_⟩
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    obtain ⟨τ, rfl, -, -, -, hh⟩ := h y hy
    rcases hh with hh | hh
    · exact hbmStepIn_of_id (tile_hbm_nop hh)
    · exact tile_hbmStepIn_write hh hLay hIn hAll hOut
  · obtain ⟨hIn, hOut, hSub⟩ := chk_stage hc
    refine ⟨hSub, fun x hx => ?_⟩
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    obtain ⟨τ, rfl, -, -, hg, hh⟩ := h y hy
    rcases hh with hh | hh
    · exact smemStepIn_of_id (shadow_nop hh hg)
    · exact shadow_smemStepIn_write (by simp [hh]) hg hIn hOut

omit [OpLean.Lang.HwFp] in
theorem TagSpec.pipelinedLoop {tag id ht} {p s0 s1 e : HStmt} {tp tl : List MTagItem}
    (hp : TagSpec NW p tp) (hl : LoopTags NW s0 s1 e tl) :
    TagSpec NW (.pipelinedLoop tag id ht p s0 s1 e) (tp ++ tl) :=
  ⟨smemSpec_pipelined hp.smem (fun _ h => h.smem) (fun _ h => h.smem) (fun _ h => h.smem)
      (tile_smem_nop (τ := {}) rfl rfl) hl,
   hbmSpec_pipelined hp.hbm (fun _ h => h.hbm) (fun _ h => h.hbm) (fun _ h => h.hbm)
      (tile_hbm_nop (τ := {}) rfl) hl,
   smemSpec_pipelined hp.shadow (fun _ h => h.shadow) (fun _ h => h.shadow) (fun _ h => h.shadow)
      (shadow_nop (τ := {}) rfl rfl) hl⟩

-- ===========================================================================
-- 3. Data-Race Freedom of Covered Tagged Traces
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
private theorem epochOf_le_succ {W : Nat} (p : MProg W) (k : Nat) :
    MProg.epochOf p k ≤ MProg.epochOf p (k + 1) := by
  simp only [MProg.epochOf, List.take_add_one, List.filter_append, List.length_append]
  omega

omit [OpLean.Lang.HwFp] in
private theorem epochOf_mono {W : Nat} (p : MProg W) {a b : Nat} (h : a ≤ b) :
    MProg.epochOf p a ≤ MProg.epochOf p b := by
  induction h with
  | refl => exact Nat.le_refl _
  | step _ ih => exact Nat.le_trans ih (epochOf_le_succ p _)

omit [OpLean.Lang.HwFp] in
/-- Two positions in the same segment have no barrier between them. -/
private theorem epochOf_noBarrier {W : Nat} (p : MProg W) {k₁ k₂ j : Nat}
    (hE : MProg.epochOf p k₁ = MProg.epochOf p k₂) (h1 : k₁ ≤ j) (h2 : j < k₂) :
    p[j]? ≠ some .barrier := by
  intro hb
  have e1 := MProg.epochOf_succ_barrier p hb
  have e2 := epochOf_mono p h1
  have e3 := epochOf_mono p (show j + 1 ≤ k₂ from h2)
  omega

omit [OpLean.Lang.HwFp] in
private theorem tile_eq_barrier {NW : Nat} :
    ∀ x : MTagItem, MTagItem.tile NW x = .barrier → x = .barrier
  | .barrier, _ => rfl
  | .op _, h => by cases h

omit [OpLean.Lang.HwFp] in
private theorem shadow_eq_barrier {NW : Nat} :
    ∀ x : MTagItem, MTagItem.shadow NW x = .barrier → x = .barrier
  | .barrier, _ => rfl
  | .op _, h => by cases h

omit [OpLean.Lang.HwFp] in
private theorem slice_noBarrier {NW : Nat} {g : MTagItem → TaggedProgItem NW}
    (hg : ∀ x, g x = .barrier → x = .barrier) {tags : List MTagItem} {lo hi : Nat}
    (h : ∀ j, lo ≤ j → j < hi → tags[j]? ≠ some .barrier) :
    ∀ x ∈ ((tags.map g).take hi).drop lo, x ≠ .barrier := by
  intro x hx hxb
  subst hxb
  obtain ⟨i, hi'⟩ := List.mem_iff_getElem?.1 hx
  rw [List.getElem?_drop, List.getElem?_take] at hi'
  split at hi'
  · rename_i hlt
    rw [List.getElem?_map] at hi'
    cases ht : tags[lo + i]? with
    | none => rw [ht] at hi'; cases hi'
    | some y =>
        rw [ht] at hi'
        exact h (lo + i) (Nat.le_add_right _ _) hlt (by rw [ht, hg y (Option.some.inj hi')])
  · cases hi'

omit [OpLean.Lang.HwFp] in
private theorem slice_map_get {NW : Nat} (g : MTagItem → TaggedProgItem NW)
    (tags : List MTagItem) {lo hi k : Nat} (h1 : lo ≤ k) (h2 : k < hi) {x : MTagItem}
    (hx : tags[k]? = some x) : (((tags.map g).take hi).drop lo)[k - lo]? = some (g x) := by
  rw [List.getElem?_drop, Nat.add_sub_of_le h1, List.getElem?_take, ite_eq_left h2, List.getElem?_map,
    hx]
  rfl

/-- What the three linear checkers guarantee about two tags of the same segment. -/
private def MTagCompat (τ₁ τ₂ : MTag) : Prop :=
  (∀ id s p, τ₁.smemWrite? = some (id, s, p) → τ₂.smemRead? ≠ some (id, s)) ∧
  (∀ id s p, τ₂.smemWrite? = some (id, s, p) → τ₁.smemRead? ≠ some (id, s)) ∧
  (∀ tid ld₁ lay₁ ld₂ lay₂, τ₁.hbmWrite? = some (tid, ld₁, lay₁) →
    τ₂.hbmWrite? = some (tid, ld₂, lay₂) → storeSigOf tid ld₁ lay₁ = storeSigOf tid ld₂ lay₂) ∧
  ¬ (τ₁.hbmWrite?.isSome = true ∧ τ₂.gload = true) ∧
  ¬ (τ₂.hbmWrite?.isSome = true ∧ τ₁.gload = true)

omit [OpLean.Lang.HwFp] in
private theorem MTagCompat.symm {τ₁ τ₂ : MTag} (h : MTagCompat τ₁ τ₂) : MTagCompat τ₂ τ₁ :=
  ⟨h.2.1, h.1, fun tid l1 y1 l2 y2 a b => (h.2.2.1 tid l2 y2 l1 y1 b a).symm, h.2.2.2.2,
    h.2.2.2.1⟩

omit [OpLean.Lang.HwFp] in
private theorem sameEpoch_compat {tr : MProg 32} {st : BvWorkgroupState NW 32}
    {tags : List MTagItem} (hT : TraceTagged hk NW env tr st tags)
    {smU shU : SmemEpochState} {hbU : HbmEpochState}
    (hSmCk : checkUnrolledSmem ([], []) (tags.map (MTagItem.tile NW)) = some smU)
    (hHbCk : checkUnrolledHbm ([], []) (tags.map (MTagItem.tile NW)) = some hbU)
    (hShCk : checkUnrolledSmem ([], []) (tags.map (MTagItem.shadow NW)) = some shU)
    {k₁ k₂ : Nat} (hle : k₁ ≤ k₂) (hE : MProg.epochOf tr k₁ = MProg.epochOf tr k₂)
    {τ₁ τ₂ : MTag} (ht₁ : tags[k₁]? = some (.op τ₁)) (ht₂ : tags[k₂]? = some (.op τ₂)) :
    MTagCompat τ₁ τ₂ := by
  have hNo : ∀ j, k₁ ≤ j → j < k₂ + 1 → tags[j]? ≠ some .barrier := by
    intro j h1 h2 hb
    rcases Nat.lt_or_ge j k₂ with h3 | h3
    · exact epochOf_noBarrier tr hE h1 h3 ((hT.getElem?_barrier_iff j).2 hb)
    · have hj : j = k₂ := by omega
      rw [hj, ht₂] at hb; cases hb
  have hlt : k₁ < k₂ + 1 := Nat.lt_succ_of_le hle
  have hij : k₁ - k₁ ≤ k₂ - k₁ := Nat.sub_le_sub_right hle k₁
  obtain ⟨smR, hSmT⟩ := checkUnrolledSmem_take_some _ _ _ (k₂ + 1) hSmCk
  obtain ⟨smL, hSmS⟩ := checkUnrolledSmem_drop_some _ _ _ k₁ hSmT
  have hSm := smemSlice_compatible _ smL smR (slice_noBarrier tile_eq_barrier hNo) hSmS _ _
    (τ₁.tagged (idWaveOp NW)) (τ₂.tagged (idWaveOp NW)) hij
    (slice_map_get (MTagItem.tile NW) tags (Nat.le_refl k₁) hlt ht₁)
    (slice_map_get (MTagItem.tile NW) tags hle (Nat.lt_succ_self k₂) ht₂)
  obtain ⟨hbR, hHbT⟩ := checkUnrolledHbm_take_some _ _ _ (k₂ + 1) hHbCk
  obtain ⟨hbL, hHbS⟩ := checkUnrolledHbm_drop_some _ _ _ k₁ hHbT
  have hHb := hbmSlice_compatible _ hbL hbR (slice_noBarrier tile_eq_barrier hNo) hHbS _ _
    (τ₁.tagged (idWaveOp NW)) (τ₂.tagged (idWaveOp NW)) hij
    (slice_map_get (MTagItem.tile NW) tags (Nat.le_refl k₁) hlt ht₁)
    (slice_map_get (MTagItem.tile NW) tags hle (Nat.lt_succ_self k₂) ht₂)
  obtain ⟨shR, hShT⟩ := checkUnrolledSmem_take_some _ _ _ (k₂ + 1) hShCk
  obtain ⟨shL, hShS⟩ := checkUnrolledSmem_drop_some _ _ _ k₁ hShT
  have hSh := smemSlice_compatible _ shL shR (slice_noBarrier shadow_eq_barrier hNo) hShS _ _
    (shadowOp NW τ₁) (shadowOp NW τ₂) hij
    (slice_map_get (MTagItem.shadow NW) tags (Nat.le_refl k₁) hlt ht₁)
    (slice_map_get (MTagItem.shadow NW) tags hle (Nat.lt_succ_self k₂) ht₂)
  refine ⟨hSm.1, hSm.2, hHb.2.2, ?_, ?_⟩
  · rintro ⟨h1, h2⟩
    exact hSh.1 0 0 false (by simp [shadowOp, h1]) (by simp [shadowOp, h2])
  · rintro ⟨h1, h2⟩
    exact hSh.2 0 0 false (by simp [shadowOp, h1]) (by simp [shadowOp, h2])

omit [OpLean.Lang.HwFp] in
/-- A tagged trace covered by the three checks is data-race free along its lock-step run. -/
theorem TraceTagged.drf
    (hSafe : SmemLayoutSafe hk.smemTiles NW hk.body = true)
    {s : HStmt} (hBar : s.checkBarrierDiscipline = true) (hHbm : s.checkSameEpochHbmSafe = true)
    (hLS : s.checkLoadStoreEpochs = true)
    {tr : MProg 32} {st : BvWorkgroupState NW 32} {tags : List MTagItem}
    (hT : TraceTagged hk NW env tr st tags) (hSpec : TagSpec NW s tags) :
    DrfAlongLockstep tr st := by
  obtain ⟨smF, hSmEq⟩ := Option.isSome_iff_exists.mp hBar
  obtain ⟨hbF, hHbEq⟩ := Option.isSome_iff_exists.mp hHbm
  obtain ⟨shF, hShEq⟩ := Option.isSome_iff_exists.mp
    (show (HStmt.checkBarrierEpoch ([], []) s.loadStoreShadow).isSome = true from hLS)
  obtain ⟨smU, hSmCk, -⟩ := hSpec.smem ([], []) ([], []) smF (pairSub_refl _) hSmEq
  obtain ⟨hbU, hHbCk, -⟩ := hSpec.hbm ([], []) ([], []) hbF (pairSub_refl _) hHbEq
  obtain ⟨shU, hShCk, -⟩ := hSpec.shadow ([], []) ([], []) shF (pairSub_refl _) hShEq
  intro k₁ k₂ o₁ o₂ u₁ u₂ hk₁ hk₂ hE hne
  obtain ⟨τ₁, ht₁, hF₁⟩ := hT.getElem?_op hk₁
  obtain ⟨τ₂, ht₂, hF₂⟩ := hT.getElem?_op hk₂
  have hC : MTagCompat τ₁ τ₂ := by
    rcases Nat.le_total k₁ k₂ with h | h
    · exact sameEpoch_compat hT hSmCk hHbCk hShCk h hE ht₁ ht₂
    · exact MTagCompat.symm (sameEpoch_compat hT hSmCk hHbCk hShCk h hE.symm ht₂ ht₁)
  cases hg₁ : τ₁.gload with
  | true =>
      unfold MTag.FpOk at hF₁
      rw [ite_eq_left hg₁] at hF₁
      obtain ⟨-, -, -, hw⟩ := hF₁
      exact ⟨fun a ha => absurd ha ((hw u₁).2.1 a), fun a ha => absurd ha ((hw u₁).2.2 a)⟩
  | false =>
      have hn₁ : ¬ τ₁.gload = true := by simp [hg₁]
      unfold MTag.FpOk at hF₁
      rw [ite_eq_right hn₁] at hF₁
      cases hg₂ : τ₂.gload with
      | true =>
          unfold MTag.FpOk at hF₂
          rw [ite_eq_left hg₂] at hF₂
          obtain ⟨-, -, -, hw⟩ := hF₂
          refine ⟨fun a _ hR => hR.elim ((hw u₂).1 a) ((hw u₂).2.1 a), fun a hW _ => ?_⟩
          cases hw1 : τ₁.hbmWrite? with
          | none =>
              have h3 := hF₁.2.2.1
              simp only [MTag.tagged, hw1] at h3
              exact h3 u₁ a hW
          | some x => exact hC.2.2.2.1 ⟨by simp [hw1], hg₂⟩
      | false =>
          have hn₂ : ¬ τ₂.gload = true := by simp [hg₂]
          unfold MTag.FpOk at hF₂
          rw [ite_eq_right hn₂] at hF₂
          have hTC : TagsCompatible (τ₁.tagged (fpOpAt o₁ (MProg.lockAt tr st k₁)))
              (τ₂.tagged (fpOpAt o₂ (MProg.lockAt tr st k₂))) :=
            ⟨hC.1, hC.2.1, fun _ _ _ _ h => by simp [MTag.tagged] at h,
              fun _ _ _ _ h => by simp [MTag.tagged] at h, hC.2.2.1⟩
          have hD := tagFpOk_opsDisjoint hSafe hF₁ hF₂ hTC hne
          exact ⟨fun a hW hR => hD.2.1 a ⟨hW, hR⟩, fun a hW hR => hD.2.2.2.1 a ⟨hW, hR⟩⟩

end OpLean.High
