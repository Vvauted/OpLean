/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.AsyncLeaves
public import OpLean.High.AsyncStoreLeaf
public import OpLean.High.MultiWaveMatrixRefinement

/-!
# Generalized Lowered-Leaf Trace Tagging (`OpLean.High.AsyncLeavesU`)

Extends `OpLean.High.AsyncLeaves` to cover:
* Unhoisted (`hk.hoistMatrixAddrs = none`, `live = false`) cooperative matrix staging leaves
  `stageToSmem` (`emitMatrixSmemWriteAddrSpec`) and `loadFromSmem` (`emitLoadFromSmemFrags`);
* The FlashAttention-2 packed-BF16 transpose staging leaf `tilePackBf16ToSmem`
  (`emitTilePackBf16ToSmem`);
* `TagSpec.tilePackBf16ToSmem` and `TagSpec.forLoop`, reusing `TagSpec.stageToSmem` and
  `TagSpec.pipelinedLoop` without touching `OpLean.High.AsyncTagged`.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. `TagSpec` Extensions: `tilePackBf16ToSmem` and `forLoop`
-- ===========================================================================

private def unPackTag (τ : MTag) : MTag :=
  { τ with smemWrite? := τ.smemWrite?.map fun (id, st, _) => (id, st, false) }

private def unPackItem : MTagItem → MTagItem
  | .barrier => .barrier
  | .op τ => .op (unPackTag τ)

omit [OpLean.Lang.HwFp] in
private theorem stepTaggedSmem_tile_unPack {NW : Nat} (st : SmemEpochState) (x : MTagItem) :
    stepTaggedSmem st (MTagItem.tile NW (unPackItem x)) =
      stepTaggedSmem st (MTagItem.tile NW x) := by
  cases x with
  | barrier => rfl
  | op τ =>
      cases hsw : τ.smemWrite? <;> cases hsr : τ.smemRead? <;>
        simp [unPackItem, unPackTag, MTagItem.tile, MTag.tagged, stepTaggedSmem, hsw, hsr]

omit [OpLean.Lang.HwFp] in
private theorem checkUnrolledSmem_tile_unPack {NW : Nat} :
    ∀ (tags : List MTagItem) (st : SmemEpochState),
      checkUnrolledSmem st ((tags.map unPackItem).map (MTagItem.tile NW)) =
        checkUnrolledSmem st (tags.map (MTagItem.tile NW))
  | [], _ => rfl
  | x :: xs, st => by
      simp only [List.map_cons, checkUnrolledSmem, stepTaggedSmem_tile_unPack]
      cases stepTaggedSmem st (MTagItem.tile NW x) with
      | none => rfl
      | some st' => exact checkUnrolledSmem_tile_unPack xs st'

omit [OpLean.Lang.HwFp] in
private theorem stepTaggedHbm_tile_unPack {NW : Nat} (st : HbmEpochState) (x : MTagItem) :
    stepTaggedHbm st (MTagItem.tile NW (unPackItem x)) =
      stepTaggedHbm st (MTagItem.tile NW x) := by
  cases x <;> rfl

omit [OpLean.Lang.HwFp] in
private theorem checkUnrolledHbm_tile_unPack {NW : Nat} :
    ∀ (tags : List MTagItem) (st : HbmEpochState),
      checkUnrolledHbm st ((tags.map unPackItem).map (MTagItem.tile NW)) =
        checkUnrolledHbm st (tags.map (MTagItem.tile NW))
  | [], _ => rfl
  | x :: xs, st => by
      simp only [List.map_cons, checkUnrolledHbm, stepTaggedHbm_tile_unPack]
      cases stepTaggedHbm st (MTagItem.tile NW x) with
      | none => rfl
      | some st' => exact checkUnrolledHbm_tile_unPack xs st'

omit [OpLean.Lang.HwFp] in
private theorem shadow_unPack {NW : Nat} (x : MTagItem) :
    MTagItem.shadow NW (unPackItem x) = MTagItem.shadow NW x := by
  cases x <;> rfl

omit [OpLean.Lang.HwFp] in
/-- `TagSpec` for `tilePackBf16ToSmem`: reduces directly to `TagSpec.stageToSmem` because
`stepTaggedSmem` and `HStmt.checkBarrierEpoch` depend only on `(smemId, stageIdx)`. -/
theorem TagSpec.tilePackBf16ToSmem {NW id : Nat} {src : TileReg} {st : Nat}
    {tags : List MTagItem}
    (h : ∀ x ∈ tags, ∃ τ : MTag, x = MTagItem.op τ ∧ τ.smemRead? = none ∧ τ.hbmWrite? = none ∧
      τ.gload = false ∧ (τ.smemWrite? = none ∨ τ.smemWrite? = some (id, st, true))) :
    TagSpec NW (.tilePackBf16ToSmem id src st) tags := by
  have hStage : TagSpec NW (.stageToSmem id src st .b128) (tags.map unPackItem) := by
    refine TagSpec.stageToSmem (fun y hy => ?_)
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
    obtain ⟨τ, rfl, hr, hh, hg, hw⟩ := h x hx
    refine ⟨unPackTag τ, rfl, hr, hh, hg, ?_⟩
    rcases hw with hw | hw <;> simp [unPackTag, hw]
  refine ⟨?_, ?_, ?_⟩
  · intro stA stB stF hSub hc
    have hc' : (HStmt.stageToSmem id src st .b128).checkBarrierEpoch stB = some stF := hc
    obtain ⟨stA', hCk, hSub'⟩ := hStage.smem stA stB stF hSub hc'
    rw [checkUnrolledSmem_tile_unPack] at hCk
    exact ⟨stA', hCk, hSub'⟩
  · intro stA stB stF hSub hc
    have hc' : (HStmt.stageToSmem id src st .b128).checkSameEpochHbm stB = some stF := hc
    obtain ⟨stA', hCk, hSub'⟩ := hStage.hbm stA stB stF hSub hc'
    rw [checkUnrolledHbm_tile_unPack] at hCk
    exact ⟨stA', hCk, hSub'⟩
  · intro stA stB stF hSub hc
    have hc' : (HStmt.stageToSmem id src st .b128).loadStoreShadow.checkBarrierEpoch stB =
        some stF := hc
    obtain ⟨stA', hCk, hSub'⟩ := hStage.shadow stA stB stF hSub hc'
    have hMapEq : (tags.map unPackItem).map (MTagItem.shadow NW) =
        tags.map (MTagItem.shadow NW) := by
      rw [List.map_map]; apply List.map_congr_left; intro x _; exact shadow_unPack x
    rw [hMapEq] at hCk
    exact ⟨stA', hCk, hSub'⟩

omit [OpLean.Lang.HwFp] in
private theorem checkBarrierEpoch_forLoop_eq_pipelined (tag : String) (id : Nat) (trips : GDimExpr)
    (b : HStmt) (st : SmemEpochState) :
    (HStmt.forLoop tag id trips b).checkBarrierEpoch st =
      (HStmt.pipelinedLoop tag id trips .skip b .skip .skip).checkBarrierEpoch st := by
  simp only [HStmt.checkBarrierEpoch]

omit [OpLean.Lang.HwFp] in
private theorem checkSameEpochHbm_forLoop_eq_pipelined (tag : String) (id : Nat) (trips : GDimExpr)
    (b : HStmt) (st : HbmEpochState) :
    (HStmt.forLoop tag id trips b).checkSameEpochHbm st =
      (HStmt.pipelinedLoop tag id trips .skip b .skip .skip).checkSameEpochHbm st := by
  simp only [HStmt.checkSameEpochHbm]

omit [OpLean.Lang.HwFp] in
/-- `TagSpec` for `forLoop`: reduces directly to `TagSpec.pipelinedLoop TagSpec.skip` with empty
second stage and epilogue. -/
theorem TagSpec.forLoop {NW : Nat} {tag : String} {id : Nat} {trips : GDimExpr} {b : HStmt}
    {pre tl : List MTagItem} (hpre : ∀ x ∈ pre, x = MTagItem.op {})
    (hl : LoopTags NW b .skip .skip tl) :
    TagSpec NW (.forLoop tag id trips b) (pre ++ tl) := by
  refine TagSpec.prepend_untagged hpre ?_
  have hPipe : TagSpec NW (.pipelinedLoop tag id trips .skip b .skip .skip) ([] ++ tl) :=
    TagSpec.pipelinedLoop TagSpec.skip hl
  rw [List.nil_append] at hPipe
  refine ⟨?_, ?_, ?_⟩
  · intro stA stB stF hSub hc
    rw [checkBarrierEpoch_forLoop_eq_pipelined] at hc
    exact hPipe.smem stA stB stF hSub hc
  · intro stA stB stF hSub hc
    rw [checkSameEpochHbm_forLoop_eq_pipelined] at hc
    exact hPipe.hbm stA stB stF hSub hc
  · intro stA stB stF hSub hc
    simp only [HStmt.loadStoreShadow] at hc
    rw [checkBarrierEpoch_forLoop_eq_pipelined] at hc
    exact hPipe.shadow stA stB stF hSub hc

-- ===========================================================================
-- 2. Generalized Kernel Context & Straight-Line RO Helper
-- ===========================================================================

/-- Kernel-level facts shared by both hoisted and unhoisted cooperative-matrix leaves. -/
structure AsyncCtxG (hk : HKernel) (NW : Nat) (hs : MatrixAddrHoistSpec) : Prop where
  hoistOk : hk.hoistMatrixAddrs = none ∨ hk.hoistMatrixAddrs = some hs
  safe : SmemLayoutSafe hk.smemTiles NW hk.body = true
  u32Len : hk.u32Params.length ≤ 16
  nwGt : 1 < NW
  nwLe : NW ≤ 16

omit [OpLean.Lang.HwFp] in
private theorem uFpOk_empty {hk : HKernel} {NW : Nat}
    {sites : List (Nat × Nat × MatrixTileSpec)} {env : HMatUnrollEnv NW sites}
    (o : WaveOp 32) (S : BvWorkgroupState NW 32) (h : ∀ w : Fin NW, o.fp (S.waves w) = MemFp.empty) :
    ({} : MTag).FpOk hk NW env o S :=
  MTag.fpOk_default_of_empty o S h

private theorem uTagged_private {hk : HKernel} {NW : Nat}
    {sites : List (Nat × Nat × MatrixTileSpec)} {env : HMatUnrollEnv NW sites} :
    ∀ (tr : MProg 32) (st : BvWorkgroupState NW 32),
      (∀ x ∈ tr, ∃ ins, x = MItem.op (instrOp ins) ∧ instrTouchesMem ins = false) →
      TraceTagged hk NW env tr st (tr.map (fun _ => MTagItem.op {}))
  | [], _, _ => .nil
  | x :: tr, st, h => by
      obtain ⟨ins, rfl, hm⟩ := h x List.mem_cons_self
      exact .op (uFpOk_empty _ _ (fun w => instrFp_of_not_touchesMem ins _ hm))
        (uTagged_private tr _ (fun y hy => h y (List.mem_cons_of_mem _ hy)))

private theorem uStraight_atom {NW : Nat} {s : GStmt} {ins : Cdna3Instr}
    (hw : isWaitOnlyStmt s = false) (hb : s ≠ .barrier) (hins : compileAtomicInstr? s = some ins)
    (hex : ∀ v : BvWaveState 32, execStraightRO s v = execBvInstr ins v)
    (hck : s.checkAll (fun ins => !instrTouchesMem ins) loopCtrOk = true)
    (st : BvWorkgroupState NW 32) (tr : MProg 32) (h : GTrace s st tr) :
    (∀ x ∈ tr, ∃ ins, x = MItem.op (instrOp ins) ∧ instrTouchesMem ins = false) ∧
    MProg.lockRun tr st =
      { st with waves := fun w => privOfWaveState (execStraightRO s (waveView st w)) } := by
  obtain rfl := h.atomic_inv hw hb hins
  rw [GStmt.checkAll_atomic hw hb hins] at hck
  have hm : instrTouchesMem ins = false := by simpa using hck
  refine ⟨fun x hx => ⟨ins, List.mem_singleton.1 hx, hm⟩, ?_⟩
  rw [MProg.lockRun_instrOp_private ins hm st]
  simp only [hex]

private theorem uStraight {NW : Nat} :
    ∀ (g : GStmt), IsStraightRO g = true →
      g.checkAll (fun ins => !instrTouchesMem ins) loopCtrOk = true →
      ∀ (st : BvWorkgroupState NW 32) (tr : MProg 32), GTrace g st tr →
      (∀ x ∈ tr, ∃ ins, x = MItem.op (instrOp ins) ∧ instrTouchesMem ins = false) ∧
      MProg.lockRun tr st =
        { st with waves := fun w => privOfWaveState (execStraightRO g (waveView st w)) } := by
  intro g
  induction g with
  | skip =>
      intro _ _ st tr h
      obtain rfl := GTrace.skip_iff.1 h
      exact ⟨fun x hx => (by cases hx), rfl⟩
  | seq a b iha ihb =>
      intro hro hck st tr h
      simp only [IsStraightRO, Bool.and_eq_true] at hro
      simp only [GStmt.checkAll_seq, Bool.and_eq_true] at hck
      obtain ⟨tr₁, tr₂, h₁, h₂, rfl⟩ := GTrace.seq_iff.1 h
      obtain ⟨hA1, hA2⟩ := iha hro.1 hck.1 st tr₁ h₁
      obtain ⟨hB1, hB2⟩ := ihb hro.2 hck.2 _ tr₂ h₂
      refine ⟨fun x hx => ?_, ?_⟩
      · rcases List.mem_append.1 hx with hx | hx
        · exact hA1 x hx
        · exact hB1 x hx
      · rw [MProg.lockRun_append, hB2, hA2]
        have hv : ∀ w, waveView
            ({ st with waves := fun w => privOfWaveState (execStraightRO a (waveView st w)) } :
              BvWorkgroupState NW 32) w = execStraightRO a (waveView st w) := fun w =>
          waveView_with_waves_eq st (fun w => execStraightRO a (waveView st w))
            (fun w => (execStraightRO_preserves_shared hro.1 _).1)
            (fun w => (execStraightRO_preserves_shared hro.1 _).2.1)
            (fun w => (execStraightRO_preserves_shared hro.1 _).2.2) w
        simp only [hv, execStraightRO_seq]
  | letScalar d op a b =>
      cases op <;>
        exact fun _ hck st tr h =>
          uStraight_atom rfl (fun h => by cases h) rfl (fun _ => rfl) hck st tr h
  | sLoad a b c d =>
      exact fun _ hck st tr h =>
        uStraight_atom rfl (fun h => by cases h) rfl (fun _ => rfl) hck st tr h
  | valu a b c d =>
      exact fun _ hck st tr h =>
        uStraight_atom rfl (fun h => by cases h) rfl (fun _ => rfl) hck st tr h
  | valuOp a b c d =>
      exact fun _ hck st tr h =>
        uStraight_atom rfl (fun h => by cases h) rfl (fun _ => rfl) hck st tr h
  | globalLoad a b c d e f g =>
      exact fun _ hck st tr h =>
        uStraight_atom rfl (fun h => by cases h) rfl (fun _ => rfl) hck st tr h
  | ldsRead a b c d e f =>
      exact fun _ hck st tr h =>
        uStraight_atom rfl (fun h => by cases h) rfl (fun _ => rfl) hck st tr h
  | dsSwizzle a b c =>
      exact fun _ hck st tr h =>
        uStraight_atom rfl (fun h => by cases h) rfl (fun _ => rfl) hck st tr h
  | wmma a b c d e f g h =>
      exact fun _ hck st tr h =>
        uStraight_atom rfl (fun h => by cases h) rfl (fun _ => rfl) hck st tr h
  | _ => intro hro; simp [IsStraightRO] at hro

omit [OpLean.Lang.HwFp] in
private theorem uMInv_of_eq {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32} {wgX wgY : Nat} {live : Bool}
    {S S' : BvWorkgroupState NW 32} (hM : MInv hk NW hs ptrs u32s wgX wgY live S)
    (hlen : hk.u32Params.length ≤ 16)
    (hs' : ∀ w : Fin NW, ∀ s, s ≤ 35 → (S'.waves w).sgprs s = (S.waves w).sgprs s)
    (hv : ∀ w : Fin NW, ∀ l : Fin 32, (S'.waves w).vgprs l 0 = (S.waves w).vgprs l 0) :
    MInv hk NW hs ptrs u32s wgX wgY false S' where
  wgX_eq w := by rw [hs' w 2 (by omega)]; exact hM.wgX_eq w
  wgY_eq w := by rw [hs' w 3 (by omega)]; exact hM.wgY_eq w
  ptrs_eq w idx hidx := by
    have h8 := Nat.mod_lt idx (by decide : 8 > 0)
    rw [hs' w _ (by unfold physPtrSaddr; omega), hs' w _ (by unfold physPtrSaddr; omega)]
    exact hM.ptrs_eq w idx hidx
  u32s_eq w j hj := by rw [hs' w _ (by omega)]; exact hM.u32s_eq w j hj
  lane_eq w l := by rw [hv w l]; exact hM.lane_eq w l
  hoist h := absurd h Bool.false_ne_true

-- ===========================================================================
-- 3. Unhoisted `stageToSmem` and `loadFromSmem`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
private theorem matSmemWriteOff_lt512' (l : Fin 32) (d : Nat) (hd : d < 4) :
    matSmemWriteOff l + 4 * d < 512 := by
  have := l.isLt
  simp only [matSmemWriteOff]
  have hx : (l.val % 2) ^^^ ((l.val / 2) % 2) < 2 := by
    rcases Nat.mod_two_eq_zero_or_one l.val with h1 | h1 <;>
      rcases Nat.mod_two_eq_zero_or_one (l.val / 2) with h2 | h2 <;> simp [h1, h2]
  omega

/-- Decidable check for unhoisted `.stageToSmem id src st .b128`. -/
def uStageLeafOk (hk : HKernel) (NW id _st : Nat) (width : GWidth) : Bool :=
  let spec := lookupSmemTile hk.smemTiles id
  hk.hoistMatrixAddrs.isNone && width == .b128 &&
  spec.usesMatrixFragLayout .b128 &&
  spec.cols == 16 && spec.elemBytes == 2 && spec.waveSlices == NW &&
  (emitMatrixSmemWriteAddrSpec spec .b128).checkAll (fun ins => !instrTouchesMem ins) loopCtrOk

private theorem uStageToSmem_traced {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites)
    (ctx : AsyncCtxG hk NW hs) {id stIdx : Nat} {src : TileReg} {width : GWidth}
    (li : List (Nat × Nat))
    (hOk : uStageLeafOk hk NW id stIdx width = true)
    (hOps : ∀ x ∈ (HStmt.stageToSmem id src stIdx width).smemOps, x ∈ hk.body.smemOps) :
    LeafTraced hk NW hs env li false (.stageToSmem id src stIdx width) := by
  intro st tr hM hT
  have hOk' := hOk
  simp only [uStageLeafOk, Bool.and_eq_true, Option.isNone_iff_eq_none, beq_iff_eq] at hOk'
  obtain ⟨⟨⟨⟨⟨⟨hNoHo, rfl⟩, hFrag⟩, hCols⟩, hEb⟩, hWs⟩, hCk⟩ := hOk'
  let spec := lookupSmemTile hk.smemTiles id
  let srcReg := { physTileReg hk.arch src with count := GWidth.b128.dwords }
  have hLower : lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles li
      (.stageToSmem id src stIdx .b128) hk.hoistMatrixAddrs =
      .seq (emitMatrixSmemWriteAddrSpec spec .b128)
        (.ldsWrite 4 srcReg (spec.stageOffset stIdx) .b128 spec.swizzle spec.bankReplays) := by
    simp [lowerHStmtRawAux, hNoHo, spec, hFrag, srcReg]
  rw [hLower] at hT
  obtain ⟨trA, trW, hTA, hTW, rfl⟩ := GTrace.seq_iff.1 hT
  obtain ⟨hA1, hA2⟩ := uStraight _ (emitMatrixSmemWriteAddrSpec_straightRO spec .b128) hCk st trA hTA
  obtain rfl := hTW.atomic_inv rfl (fun h => by cases h) rfl
  let stA := MProg.lockRun trA st
  have hExecW : ∀ w : Fin NW,
      let stF := execStraightRO (emitMatrixSmemWriteAddrSpec spec .b128) (waveView st w)
      stF.sgprs = (st.waves w).sgprs ∧
      (∀ l : Fin 32, stF.vgprs l 0 = (st.waves w).vgprs l 0) ∧
      (∀ l : Fin 32, (stF.vgprs l 4).toNat = 512 * w.val + matSmemWriteOff l) := fun w => by
    have H := emitMatrixSmemWriteAddrSpec_wg_execRO NW spec ctx.nwGt ctx.nwLe hCols hEb hWs w
      (waveView st w) (hM.lane_eq w)
    exact ⟨H.1, H.2.1, H.2.2.2⟩
  have hMA : MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY false stA := by
    refine uMInv_of_eq hM ctx.u32Len (fun w s _ => ?_) (fun w l => ?_)
    · change ((MProg.lockRun trA st).waves w).sgprs s = _
      rw [hA2]; exact congrFun (hExecW w).1 s
    · change ((MProg.lockRun trA st).waves w).vgprs l 0 = _
      rw [hA2]; exact (hExecW w).2.1 l
  have hmem : (id, stIdx, true, false) ∈ hk.body.smemOps := hOps _ (by simp [HStmt.smemOps])
  have hSB := (smemLayoutSafe_stage_singleBytes ctx.safe hmem).2
  have hFpW : ({ smemWrite? := some (id, stIdx, false) } : MTag).FpOk hk NW env
      (instrOp (.dsWrite .b128 4 srcReg (spec.stageOffset stIdx))) stA := by
    have hslice : ∀ (w : Fin NW) (a : Nat),
        (instrFp (W := 32) (.dsWrite .b128 4 srcReg (spec.stageOffset stIdx))
          (stA.waves w)).ldsW a →
        spec.stageOffset stIdx + 512 * w.val ≤ a ∧
          a < spec.stageOffset stIdx + 512 * (w.val + 1) := by
      intro w a ha
      obtain ⟨l, d, hd, rfl⟩ := (instrFp_dsWrite_ldsW _ _ _ _ _ _).1 ha
      have hv4 : ((stA.waves w).vgprs l 4).toNat = 512 * w.val + matSmemWriteOff l := by
        change (((MProg.lockRun trA st).waves w).vgprs l 4).toNat = _
        rw [hA2]; exact (hExecW w).2.2 l
      have hlt := matSmemWriteOff_lt512' l d hd
      rw [hv4]; omega
    simp only [MTag.FpOk, Bool.false_eq_true, ↓reduceIte]
    unfold TagFpOk MTag.tagged fpOpAt
    dsimp only [accessByteRange]
    refine ⟨⟨hmem, ?_, ?_⟩, trivial, fun _ _ ha => ha, fun _ _ ha => ha⟩
    · rintro w a (ha | ha)
      · obtain ⟨h1, h2⟩ := hslice w a ha
        dsimp only [spec] at h1 h2
        have hw : 512 * (w.val + 1) ≤ 512 * NW := Nat.mul_le_mul_left 512 (Nat.succ_le_of_lt w.isLt)
        simp only [Bool.false_eq_true, ↓reduceIte]
        exact ⟨by omega, by omega⟩
      · exact False.elim ha
    · simp only [Bool.false_eq_true, ↓reduceIte]
      rintro w a (ha | ha)
      · exact hslice w a ha
      · exact False.elim ha
  have hMW : MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY false
      (MProg.lockRun [MItem.op (instrOp (.dsWrite .b128 4 srcReg (spec.stageOffset stIdx)))] stA) :=
    MInv.lockRun_of_checkAll (g := .ldsWrite 4 srcReg (spec.stageOffset stIdx) .b128 spec.swizzle spec.bankReplays)
      ctx.u32Len (.atomic rfl (fun h => by cases h) rfl rfl) rfl hMA
  refine ⟨trA.map (fun _ => MTagItem.op {}) ++ [MTagItem.op { smemWrite? := some (id, stIdx, false) }],
    TraceTagged.append (uTagged_private trA st hA1) (TraceTagged.single hFpW),
    TagSpec.stageToSmem (fun x hx => ?_), ?_⟩
  · rcases List.mem_append.1 hx with hx | hx
    · obtain ⟨_, _, rfl⟩ := List.mem_map.1 hx
      exact ⟨{}, rfl, rfl, rfl, rfl, Or.inl rfl⟩
    · obtain rfl := List.mem_singleton.1 hx
      exact ⟨_, rfl, rfl, rfl, rfl, Or.inr rfl⟩
  · simp only [HStmt.hasStoreMatrixTile, Bool.not_false, Bool.and_true, MProg.lockRun_append]
    exact hMW

/-- Bounds predicate required by `emitMatrixSmemFragAddrSpec_wg_execRO`. -/
def uWaveSelBoundsOk : SmemWaveSel → Bool
  | .single => false
  | .waveRow cs st bi => decide (cs < 32) && decide (0 < st) && decide (st ≤ 64) && decide (bi ≤ 64)
  | .waveCol cm st bi => decide (cm ≤ 64) && decide (0 < st) && decide (st ≤ 64) && decide (bi ≤ 64)

/-- Decidable check for unhoisted `.loadFromSmem dst id st .b128 sel`. -/
def uLoadLeafOk (hk : HKernel) (dst : TileReg) (id st : Nat) (width : GWidth)
    (sel : SmemWaveSel) : Bool :=
  let spec := lookupSmemTile hk.smemTiles id
  let dstBase := (physTileReg hk.arch dst).base
  let off := spec.stageOffset st
  hk.hoistMatrixAddrs.isNone && width == .b128 &&
  spec.usesMatrixFragLayout .b128 && spec.loadFragCount .b128 == 2 &&
  spec.rows == 16 && spec.cols == 16 && spec.elemBytes == 2 &&
  uWaveSelBoundsOk sel &&
  (emitMatrixSmemFragAddrSpec spec .b128 0 sel).checkAll (fun ins => !instrTouchesMem ins) loopCtrOk &&
  (emitMatrixSmemFragAddrSpec spec .b128 1 sel).checkAll (fun ins => !instrTouchesMem ins) loopCtrOk &&
  instrKeeps false (.dsRead .b128 (GRegSpan.v dstBase 4) 4 off) &&
  instrKeeps false (.dsRead .b128 (GRegSpan.v (dstBase + 4) 4) 4 off)

private theorem uLoadOneFrag_traced {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites)
    (ctx : AsyncCtxG hk NW hs) {id stIdx : Nat} (hmem : (id, stIdx, false, false) ∈ hk.body.smemOps)
    (hb : Nat) (hHb : hb = 0 ∨ hb = 1) (dstSpan : GRegSpan) (sel : SmemWaveSel)
    (hRows : (lookupSmemTile hk.smemTiles id).rows = 16)
    (hCols : (lookupSmemTile hk.smemTiles id).cols = 16)
    (hEb : (lookupSmemTile hk.smemTiles id).elemBytes = 2)
    (hSelB : uWaveSelBoundsOk sel = true)
    (hSelW : ∀ w : Fin NW, evalSmemWaveSel w.val sel < NW)
    (hCkA : (emitMatrixSmemFragAddrSpec (lookupSmemTile hk.smemTiles id) .b128 hb sel).checkAll
      (fun ins => !instrTouchesMem ins) loopCtrOk = true)
    (hKeepR : instrKeeps false (.dsRead .b128 dstSpan 4 ((lookupSmemTile hk.smemTiles id).stageOffset stIdx)) = true)
    (st : BvWorkgroupState NW 32) (tr : MProg 32)
    (hM : MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY false st)
    (hT : GTrace (.seq (emitMatrixSmemFragAddrSpec (lookupSmemTile hk.smemTiles id) .b128 hb sel)
      (.ldsRead dstSpan 4 ((lookupSmemTile hk.smemTiles id).stageOffset stIdx) .b128
        (lookupSmemTile hk.smemTiles id).swizzle (lookupSmemTile hk.smemTiles id).bankReplays)) st tr) :
    ∃ tags : List MTagItem, TraceTagged hk NW env tr st tags ∧
      (∀ x ∈ tags, x = MTagItem.op {} ∨ x = MTagItem.op { smemRead? := some (id, stIdx) }) ∧
      MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY false (MProg.lockRun tr st) := by
  let spec := lookupSmemTile hk.smemTiles id
  obtain ⟨trA, trR, hTA, hTR, rfl⟩ := GTrace.seq_iff.1 hT
  obtain ⟨hA1, hA2⟩ := uStraight _ (emitMatrixSmemFragAddrSpec_straightRO spec .b128 hb sel) hCkA st trA hTA
  obtain rfl := hTR.atomic_inv rfl (fun h => by cases h) rfl
  let stA := MProg.lockRun trA st
  have hExecF : ∀ w : Fin NW,
      let stF := execStraightRO (emitMatrixSmemFragAddrSpec spec .b128 hb sel) (waveView st w)
      stF.sgprs = (st.waves w).sgprs ∧
      (∀ l : Fin 32, stF.vgprs l 0 = (st.waves w).vgprs l 0) ∧
      (∀ l : Fin 32, (stF.vgprs l 4).toNat = 512 * evalSmemWaveSel w.val sel + matSmemFragOff hb l) := fun w => by
    have H := emitMatrixSmemFragAddrSpec_wg_execRO NW spec ctx.nwLe hRows hCols hEb hb hHb sel
      (by unfold uWaveSelBoundsOk at hSelB; exact hSelB) w
      (waveView st w) (hM.lane_eq w)
    exact ⟨H.1, H.2.1, H.2.2.2⟩
  have hMA : MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY false stA := by
    refine uMInv_of_eq hM ctx.u32Len (fun w s _ => ?_) (fun w l => ?_)
    · change ((MProg.lockRun trA st).waves w).sgprs s = _
      rw [hA2]; exact congrFun (hExecF w).1 s
    · change ((MProg.lockRun trA st).waves w).vgprs l 0 = _
      rw [hA2]; exact (hExecF w).2.1 l
  have hSB := (smemLayoutSafe_stage_singleBytes ctx.safe hmem).2
  have hFpR : ({ smemRead? := some (id, stIdx) } : MTag).FpOk hk NW env
      (instrOp (.dsRead .b128 dstSpan 4 (spec.stageOffset stIdx))) stA := by
    simp only [MTag.FpOk, Bool.false_eq_true, ↓reduceIte]
    unfold TagFpOk MTag.tagged fpOpAt
    dsimp only [accessByteRange]
    refine ⟨fun _ _ ha => ha, ⟨hmem, fun w a ha => ?_⟩, fun _ _ ha => ha, fun _ _ ha => ha⟩
    obtain ⟨l, d, hd, rfl⟩ := (instrFp_dsRead_ldsR .b128 dstSpan 4 _ _ a).1 ha
    have hv4 : ((stA.waves w).vgprs l 4).toNat = 512 * evalSmemWaveSel w.val sel + matSmemFragOff hb l := by
      change (((MProg.lockRun trA st).waves w).vgprs l 4).toNat = _
      rw [hA2]; exact (hExecF w).2.2 l
    have hf : matSmemFragOff hb l + 4 * d < 512 := by
      have hd4 : d < 4 := hd
      have hlt0 : ∀ x : Fin 32, matSmemFragOff 0 x < 497 := by decide
      have hlt1 : ∀ x : Fin 32, matSmemFragOff 1 x < 497 := by decide
      rcases hHb with rfl | rfl
      · have := hlt0 l; omega
      · have := hlt1 l; omega
    have hkw := hSelW w
    have hmul : 512 * (evalSmemWaveSel w.val sel + 1) ≤ 512 * NW :=
      Nat.mul_le_mul_left 512 (Nat.succ_le_of_lt hkw)
    simp only [Bool.false_eq_true, ↓reduceIte]
    dsimp only [spec]
    rw [hv4]
    exact ⟨by omega, by omega⟩
  have hMR : MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY false
      (MProg.lockRun [MItem.op (instrOp (.dsRead .b128 dstSpan 4 (spec.stageOffset stIdx)))] stA) :=
    MInv.lockRun_of_checkAll
      (g := .ldsRead dstSpan 4 (spec.stageOffset stIdx) .b128 spec.swizzle spec.bankReplays)
      ctx.u32Len (.atomic rfl (fun h => by cases h) rfl rfl) hKeepR hMA
  refine ⟨trA.map (fun _ => MTagItem.op {}) ++ [MTagItem.op { smemRead? := some (id, stIdx) }],
    TraceTagged.append (uTagged_private trA st hA1) (TraceTagged.single hFpR), ?_, ?_⟩
  · intro x hx
    rcases List.mem_append.1 hx with hx | hx
    · obtain ⟨_, _, rfl⟩ := List.mem_map.1 hx; exact Or.inl rfl
    · obtain rfl := List.mem_singleton.1 hx; exact Or.inr rfl
  · rw [MProg.lockRun_append]; exact hMR

private theorem uLoadFromSmem_traced {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites)
    (ctx : AsyncCtxG hk NW hs) {dst : TileReg} {id stIdx : Nat} {width : GWidth} {sel : SmemWaveSel}
    (li : List (Nat × Nat))
    (hOk : uLoadLeafOk hk dst id stIdx width sel = true)
    (hOps : ∀ x ∈ (HStmt.loadFromSmem dst id stIdx width sel).smemOps, x ∈ hk.body.smemOps)
    (hSel : (HStmt.loadFromSmem dst id stIdx width sel).smemWaveSelOk NW = true) :
    LeafTraced hk NW hs env li false (.loadFromSmem dst id stIdx width sel) := by
  intro st tr hM hT
  have hOk' := hOk
  simp only [uLoadLeafOk, Bool.and_eq_true, Option.isNone_iff_eq_none, beq_iff_eq] at hOk'
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hNoHo, rfl⟩, hFrag⟩, hCnt⟩, hRows⟩, hCols⟩, hEb⟩, hSelB⟩, hCk0⟩, hCk1⟩, hK0⟩, hK1⟩ := hOk'
  let spec := lookupSmemTile hk.smemTiles id
  let dstBase := (physTileReg hk.arch dst).base
  have hLower : lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles li
      (.loadFromSmem dst id stIdx .b128 sel) hk.hoistMatrixAddrs =
      .seq (.seq (emitMatrixSmemFragAddrSpec spec .b128 0 sel)
                 (.ldsRead (GRegSpan.v dstBase 4) 4 (spec.stageOffset stIdx) .b128 spec.swizzle spec.bankReplays))
           (.seq (emitMatrixSmemFragAddrSpec spec .b128 1 sel)
                 (.ldsRead (GRegSpan.v (dstBase + 4) 4) 4 (spec.stageOffset stIdx) .b128 spec.swizzle spec.bankReplays)) := by
    simp [lowerHStmtRawAux, hNoHo, spec, hFrag, hCnt, emitLoadFromSmemFrags, dstBase, GWidth.dwords]
  rw [hLower] at hT
  obtain ⟨tr₀, tr₁, hT₀, hT₁, rfl⟩ := GTrace.seq_iff.1 hT
  have hmem : (id, stIdx, false, false) ∈ hk.body.smemOps := hOps _ (by simp [HStmt.smemOps])
  simp only [HStmt.smemWaveSelOk, List.all_eq_true, decide_eq_true_eq] at hSel
  have hSelW : ∀ w : Fin NW, evalSmemWaveSel w.val sel < NW := fun w => hSel w (List.mem_finRange w)
  obtain ⟨tags₀, hTT₀, hC₀, hM₀⟩ := uLoadOneFrag_traced env ctx hmem 0 (Or.inl rfl)
    (GRegSpan.v dstBase 4) sel hRows hCols hEb hSelB hSelW hCk0 hK0 st tr₀ hM hT₀
  obtain ⟨tags₁, hTT₁, hC₁, hM₁⟩ := uLoadOneFrag_traced env ctx hmem 1 (Or.inr rfl)
    (GRegSpan.v (dstBase + 4) 4) sel hRows hCols hEb hSelB hSelW hCk1 hK1 _ tr₁ hM₀ hT₁
  refine ⟨tags₀ ++ tags₁, TraceTagged.append hTT₀ hTT₁, TagSpec.loadFromSmem (fun x hx => ?_), ?_⟩
  · rcases List.mem_append.1 hx with hx | hx
    · rcases hC₀ x hx with rfl | rfl
      · exact ⟨{}, rfl, rfl, rfl, rfl, Or.inl rfl⟩
      · exact ⟨_, rfl, rfl, rfl, rfl, Or.inr rfl⟩
    · rcases hC₁ x hx with rfl | rfl
      · exact ⟨{}, rfl, rfl, rfl, rfl, Or.inl rfl⟩
      · exact ⟨_, rfl, rfl, rfl, rfl, Or.inr rfl⟩
  · simp only [HStmt.hasStoreMatrixTile, Bool.not_false, Bool.and_true, MProg.lockRun_append]
    exact hM₁

-- ===========================================================================
-- 4. `tilePackBf16ToSmem`
-- ===========================================================================

/-- Decidable check for `.tilePackBf16ToSmem id src st`. -/
def packLeafOk (hk : HKernel) (NW id : Nat) (live : Bool) : Bool :=
  !live && (lookupSmemTile hk.smemTiles id).waveSlices == NW

omit [OpLean.Lang.HwFp] in
private theorem packBf16LaneOff_bound {NW : Nat} (hNW : NW ≤ 16) (w : Fin NW) (l : Fin 32) :
    packBf16LaneOff NW w.val l + 448 < 1024 * NW + 64 ∧
      packBf16LaneOff NW w.val l < 2 ^ 32 := by
  have hw := w.isLt
  have hBase : 32 * (l.val / 16) + (((l.val / 8) % 2 ^^^ l.val / 16) * 16 + 4 * ((l.val / 2) % 4)) < 64 := by
    revert l; decide
  rcases Nat.mod_two_eq_zero_or_one l.val with hp | hp <;>
    simp only [packBf16LaneOff, hp] <;> omega

private theorem packElems_loop {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites)
    (ctx : AsyncCtxG hk NW hs) {id stIdx : Nat}
    (hmem : (id, stIdx, true, true) ∈ hk.body.smemOps)
    (srcBase : Nat) :
    ∀ (n ele : Nat), ele + n = 8 →
      ∀ (S : BvWorkgroupState NW 32) (tr : MProg 32),
        MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY false S →
        (∀ w : Fin NW, ∀ l : Fin 32,
          (S.waves w).vgprs l 4 = BitVec.ofNat 32 (packBf16LaneOff NW w.val l)) →
        GTrace (emitTilePackBf16ElemsAux srcBase
          ((lookupSmemTile hk.smemTiles id).stageOffset stIdx)
          (lookupSmemTile hk.smemTiles id).swizzle
          (lookupSmemTile hk.smemTiles id).bankReplays ele n) S tr →
        ∃ tags : List MTagItem, TraceTagged hk NW env tr S tags ∧
          (∀ x ∈ tags, x = MTagItem.op {} ∨ x = MTagItem.op { smemWrite? := some (id, stIdx, true) }) ∧
          MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY false (MProg.lockRun tr S)
  | 0, _, _, S, tr, hM, _, hT => by
      obtain rfl := GTrace.skip_iff.1 hT
      exact ⟨[], .nil, fun _ hx => absurd hx List.not_mem_nil, hM⟩
  | n + 1, ele, hsum, S, tr, hM, hv4, hT => by
      let spec := lookupSmemTile hk.smemTiles id
      let stageOff := spec.stageOffset stIdx
      simp only [emitTilePackBf16ElemsAux] at hT
      obtain ⟨trStep, trRest, hTStep, hTRest, rfl⟩ := GTrace.seq_iff.1 hT
      obtain ⟨trSw, trPW, hTSw, hTPW, rfl⟩ := GTrace.seq_iff.1 hTStep
      obtain ⟨trPm, trWr, hTPm, hTWr, rfl⟩ := GTrace.seq_iff.1 hTPW
      obtain rfl := hTSw.atomic_inv rfl (fun h => by cases h) rfl
      obtain rfl := hTPm.atomic_inv rfl (fun h => by cases h) rfl
      obtain rfl := hTWr.atomic_inv rfl (fun h => by cases h) rfl
      let insSw : Cdna3Instr := .dsSwizzle (GRegSpan.v 5 1) (srcBase + ele) 0x041F
      let S1 := MProg.lockRun [MItem.op (instrOp insSw)] S
      have hM1 : MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY false S1 :=
        MInv.lockRun_of_checkAll (g := .dsSwizzle (GRegSpan.v 5 1) (srcBase + ele) 0x041F)
          ctx.u32Len (.atomic rfl (fun h => by cases h) rfl rfl) rfl hM
      have hv4_1 : ∀ w l, (S1.waves w).vgprs l 4 = BitVec.ofNat 32 (packBf16LaneOff NW w.val l) := fun w l => by
        rw [GTrace.lockRun_vgpr_frame (g := .dsSwizzle (GRegSpan.v 5 1) (srcBase + ele) 0x041F)
          (.atomic rfl (fun h => by cases h) rfl rfl) 4 rfl w l, hv4 w l]
      let S2 := MProg.lockRun [MItem.op (instrOp (.vAluOp .perm (GRegSpan.v 6 1)
        [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v (srcBase + ele) 1), .reg (GRegSpan.s 38 1)]))] S1
      have hM2 : MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY false S2 :=
        MInv.lockRun_of_checkAll
          (g := .valuOp (GRegSpan.v 6 1) .perm
            [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v (srcBase + ele) 1), .reg (GRegSpan.s 38 1)] 0)
          ctx.u32Len (.atomic rfl (fun h => by cases h) rfl rfl) rfl hM1
      have hv4_2 : ∀ w l, (S2.waves w).vgprs l 4 = BitVec.ofNat 32 (packBf16LaneOff NW w.val l) := fun w l => by
        rw [GTrace.lockRun_vgpr_frame
          (g := .valuOp (GRegSpan.v 6 1) .perm
            [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v (srcBase + ele) 1), .reg (GRegSpan.s 38 1)] 0)
          (.atomic rfl (fun h => by cases h) rfl rfl) 4 rfl w l, hv4_1 w l]
      have hFpWr : ({ smemWrite? := some (id, stIdx, true) } : MTag).FpOk hk NW env
          (instrOp (.dsWrite .b32 4 (GRegSpan.v 6 1) (stageOff + 64 * ele))) S2 := by
        have hele : ele < 8 := by omega
        simp only [MTag.FpOk, Bool.false_eq_true, ↓reduceIte]
        unfold TagFpOk MTag.tagged fpOpAt
        dsimp only [accessByteRange]
        refine ⟨⟨hmem, ?_, ?_⟩, trivial, fun _ _ ha => ha, fun _ _ ha => ha⟩
        · rintro w a (ha | ha)
          · obtain ⟨l, d, hd, rfl⟩ :=
              (instrFp_dsWrite_ldsW .b32 4 (GRegSpan.v 6 1) (stageOff + 64 * ele) (S2.waves w) a).1 ha
            have hd0 : d = 0 := by simp [GWidth.dwords] at hd; omega
            subst hd0
            obtain ⟨hb1, hb2⟩ := packBf16LaneOff_bound ctx.nwLe w l
            rw [hv4_2 w l, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hb2]
            simp only [↓reduceIte]
            dsimp only [stageOff, spec]
            exact ⟨by omega, by omega⟩
          · exact False.elim ha
        · simp only [↓reduceIte]
          rintro w a (ha | ha)
          · obtain ⟨l, d, hd, rfl⟩ :=
              (instrFp_dsWrite_ldsW .b32 4 (GRegSpan.v 6 1) (stageOff + 64 * ele) (S2.waves w) a).1 ha
            have hd0 : d = 0 := by simp [GWidth.dwords] at hd; omega
            subst hd0
            obtain ⟨_, hb2⟩ := packBf16LaneOff_bound ctx.nwLe w l
            rw [hv4_2 w l, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hb2]
            dsimp only [stageOff, spec]
            exact ⟨ele, hele, l, by omega⟩
          · exact False.elim ha
      let S3 := MProg.lockRun [MItem.op (instrOp (.dsWrite .b32 4 (GRegSpan.v 6 1) (stageOff + 64 * ele)))] S2
      have hM3 : MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY false S3 :=
        MInv.lockRun_of_checkAll
          (g := .ldsWrite 4 (GRegSpan.v 6 1) (stageOff + 64 * ele) .b32 spec.swizzle spec.bankReplays)
          ctx.u32Len (.atomic rfl (fun h => by cases h) rfl rfl) rfl hM2
      have hv4_3 : ∀ w l, (S3.waves w).vgprs l 4 = BitVec.ofNat 32 (packBf16LaneOff NW w.val l) := fun w l => by
        rw [GTrace.lockRun_vgpr_frame
          (g := .ldsWrite 4 (GRegSpan.v 6 1) (stageOff + 64 * ele) .b32 spec.swizzle spec.bankReplays)
          (.atomic rfl (fun h => by cases h) rfl rfl) 4 rfl w l, hv4_2 w l]
      have hRunStep : MProg.lockRun ([MItem.op (instrOp insSw)] ++
          ([MItem.op (instrOp (.vAluOp .perm (GRegSpan.v 6 1)
            [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v (srcBase + ele) 1), .reg (GRegSpan.s 38 1)]))] ++
          [MItem.op (instrOp (.dsWrite .b32 4 (GRegSpan.v 6 1) (stageOff + 64 * ele)))])) S = S3 := by
        simp only [MProg.lockRun_append, S1, S2, S3]
      rw [hRunStep] at hTRest
      obtain ⟨tagsR, hTTR, hCR, hMR⟩ := packElems_loop env ctx hmem srcBase n (ele + 1) (by omega) S3 trRest hM3 hv4_3 hTRest
      have hFpSw : ({} : MTag).FpOk hk NW env (instrOp insSw) S :=
        uFpOk_empty _ _ (fun _ => rfl)
      have hFpPm : ({} : MTag).FpOk hk NW env (instrOp (.vAluOp .perm (GRegSpan.v 6 1)
          [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v (srcBase + ele) 1), .reg (GRegSpan.s 38 1)])) S1 :=
        uFpOk_empty _ _ (fun _ => rfl)
      have hTTStep : TraceTagged hk NW env
          ([MItem.op (instrOp insSw)] ++
           ([MItem.op (instrOp (.vAluOp .perm (GRegSpan.v 6 1)
             [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v (srcBase + ele) 1), .reg (GRegSpan.s 38 1)]))] ++
            [MItem.op (instrOp (.dsWrite .b32 4 (GRegSpan.v 6 1) (stageOff + 64 * ele)))])) S
          ([MTagItem.op {}] ++ ([MTagItem.op {}] ++ [MTagItem.op { smemWrite? := some (id, stIdx, true) }])) :=
        TraceTagged.append (TraceTagged.single hFpSw)
          (TraceTagged.append (TraceTagged.single hFpPm) (TraceTagged.single hFpWr))
      refine ⟨([MTagItem.op {}] ++ ([MTagItem.op {}] ++ [MTagItem.op { smemWrite? := some (id, stIdx, true) }])) ++ tagsR,
        TraceTagged.append hTTStep (by rw [hRunStep]; exact hTTR), ?_, ?_⟩
      · intro x hx
        rcases List.mem_append.1 hx with hx | hx
        · simp only [List.mem_append, List.mem_singleton] at hx
          rcases hx with rfl | rfl | rfl
          · exact Or.inl rfl
          · exact Or.inl rfl
          · exact Or.inr rfl
        · exact hCR x hx
      · rw [MProg.lockRun_append, hRunStep]; exact hMR

private def packSetupStmt (shadowOff : Nat) : GStmt :=
  .seq
    (.seq (.letScalar 38 (.movk 0x0706) 0 0)
    (.seq (.letScalar 38 (.shl 16) 38 0)
    (.seq (.letScalar 39 (.movk 0x0302) 0 0)
          (.letScalar 38 .add 38 39))))
    (.seq (.valuOp (GRegSpan.v 7 1) .and_ [.imm 31, .reg (GRegSpan.v 0 1)] 0)
    (.seq (.valuOp (GRegSpan.v 5 1) .shr [.imm 4, .reg (GRegSpan.v 7 1)] 0)
    (.seq (.valuOp (GRegSpan.v 6 1) .shr [.imm 3, .reg (GRegSpan.v 7 1)] 0)
    (.seq (.valuOp (GRegSpan.v 6 1) .and_ [.imm 1, .reg (GRegSpan.v 6 1)] 0)
    (.seq (.valuOp (GRegSpan.v 6 1) .xor [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v 6 1)] 0)
    (.seq (.valuOp (GRegSpan.v 6 1) .shl [.imm 4, .reg (GRegSpan.v 6 1)] 0)
    (.seq (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 5 1), .imm 5, .reg (GRegSpan.v 6 1)] 0)
    (.seq (.valuOp (GRegSpan.v 5 1) .shr [.imm 1, .reg (GRegSpan.v 7 1)] 0)
    (.seq (.valuOp (GRegSpan.v 5 1) .and_ [.imm 3, .reg (GRegSpan.v 5 1)] 0)
    (.seq (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 5 1), .imm 2, .reg (GRegSpan.v 4 1)] 0)
    (.seq (.valuOp (GRegSpan.v 5 1) .shr [.imm 5, .reg (GRegSpan.v 0 1)] 0)
    (.seq (.valuOp (GRegSpan.v 4 1) .lshlAdd [.reg (GRegSpan.v 5 1), .imm 9, .reg (GRegSpan.v 4 1)] 0)
    (.seq (.valuOp (GRegSpan.v 6 1) .and_ [.imm 1, .reg (GRegSpan.v 7 1)] 0)
    (.seq (.letScalar 39 (.movk shadowOff) 0 0)
    (.seq (.valuOp (GRegSpan.v 6 1) .mulLo [.reg (GRegSpan.s 39 1), .reg (GRegSpan.v 6 1)] 0)
          (.valuOp (GRegSpan.v 4 1) .add [.reg (GRegSpan.v 6 1), .reg (GRegSpan.v 4 1)] 0))))))))))))))))

omit [OpLean.Lang.HwFp] in
private theorem packSetupStmt_ro (shadowOff : Nat) :
    IsStraightRO (packSetupStmt shadowOff) = true := rfl

omit [OpLean.Lang.HwFp] in
private theorem packSetupStmt_noMem (shadowOff : Nat) :
    (packSetupStmt shadowOff).checkAll (fun ins => !instrTouchesMem ins) loopCtrOk = true := by
  have hAtom : ∀ (s : GStmt) (ins : Cdna3Instr),
      isWaitOnlyStmt s = false → s ≠ .barrier → compileAtomicInstr? s = some ins →
      instrTouchesMem ins = false →
      s.checkAll (fun ins => !instrTouchesMem ins) loopCtrOk = true := by
    intro s ins hw hb hins hm
    rw [GStmt.checkAll_atomic hw hb hins]; simpa using hm
  unfold packSetupStmt
  simp only [GStmt.checkAll_seq, Bool.and_eq_true]
  repeat (first
    | exact And.intro (hAtom _ _ rfl (fun h => by cases h) rfl rfl)
        (hAtom _ _ rfl (fun h => by cases h) rfl rfl)
    | refine And.intro (hAtom _ _ rfl (fun h => by cases h) rfl rfl) ?_
    | refine And.intro ?_ ?_)

private theorem tilePackBf16ToSmem_traced {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites)
    (ctx : AsyncCtxG hk NW hs) {id stIdx : Nat} {src : TileReg}
    (li : List (Nat × Nat)) {live : Bool}
    (hOk : packLeafOk hk NW id live = true)
    (hOps : ∀ x ∈ (HStmt.tilePackBf16ToSmem id src stIdx).smemOps, x ∈ hk.body.smemOps) :
    LeafTraced hk NW hs env li live (.tilePackBf16ToSmem id src stIdx) := by
  intro st tr hM hT
  simp only [packLeafOk, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq] at hOk
  obtain ⟨rfl, hWs⟩ := hOk
  let spec := lookupSmemTile hk.smemTiles id
  let srcBase := (physTileReg hk.arch src).base
  let shadowOff := (512 * spec.waveSlices + 64) % 65536
  simp only [lowerHStmtRawAux, emitTilePackBf16ToSmem] at hT
  obtain ⟨tr1, tr23, hT1, hT23, rfl⟩ := GTrace.seq_iff.1 hT
  obtain ⟨tr2, trE, hT2, hTE, rfl⟩ := GTrace.seq_iff.1 hT23
  have hTSetup : GTrace (packSetupStmt shadowOff) st (tr1 ++ tr2) :=
    GTrace.seq hT1 hT2
  obtain ⟨hS1, hS2⟩ := uStraight _ (packSetupStmt_ro shadowOff) (packSetupStmt_noMem shadowOff)
    st (tr1 ++ tr2) hTSetup
  let stS := MProg.lockRun (tr1 ++ tr2) st
  have hExecS : ∀ w : Fin NW,
      (∀ s, s ≤ 35 → ((stS.waves w).sgprs s) = (st.waves w).sgprs s) ∧
      (∀ l : Fin 32, (stS.waves w).vgprs l 0 = (st.waves w).vgprs l 0) ∧
      (∀ l : Fin 32, (stS.waves w).vgprs l 4 = BitVec.ofNat 32 (packBf16LaneOff NW w.val l)) := fun w => by
    have H := emitTilePackBf16Setup_execRO NW spec ctx.nwLe hWs w (waveView st w) (hM.lane_eq w)
    dsimp only at H
    generalize hStF : execStraightRO (packSetupStmt shadowOff) (waveView st w) = stF
    have hStF' : execStraightRO (packSetupStmt ((512 * spec.waveSlices + 64) % 65536)) (waveView st w) = stF := hStF
    unfold packSetupStmt at hStF'
    rw [hStF'] at H
    have hWavesEq : stS.waves w = privOfWaveState stF := by
      show (MProg.lockRun (tr1 ++ tr2) st).waves w = privOfWaveState stF
      rw [hS2]; dsimp only; rw [hStF]
    refine ⟨fun s hs => ?_, fun l => ?_, fun l => ?_⟩
    · rw [hWavesEq]; exact H.1 s (Or.inl hs)
    · rw [hWavesEq]; exact H.2.2.1 l
    · rw [hWavesEq]; exact H.2.2.2.2 l
  have hMS : MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY false stS :=
    uMInv_of_eq hM ctx.u32Len (fun w s hs => (hExecS w).1 s hs) (fun w l => (hExecS w).2.1 l)
  have hmem : (id, stIdx, true, true) ∈ hk.body.smemOps := hOps _ (by simp [HStmt.smemOps])
  rw [← MProg.lockRun_append] at hTE
  obtain ⟨tagsE, hTTE, hCE, hME⟩ := packElems_loop env ctx hmem srcBase 8 0 rfl stS trE hMS
    (fun w l => (hExecS w).2.2 l) hTE
  rw [← List.append_assoc]
  refine ⟨(tr1 ++ tr2).map (fun _ => MTagItem.op {}) ++ tagsE,
    TraceTagged.append (uTagged_private (tr1 ++ tr2) st hS1) hTTE,
    TagSpec.tilePackBf16ToSmem (fun x hx => ?_), ?_⟩
  · rcases List.mem_append.1 hx with hx | hx
    · obtain ⟨_, _, rfl⟩ := List.mem_map.1 hx
      exact ⟨{}, rfl, rfl, rfl, rfl, Or.inl rfl⟩
    · rcases hCE x hx with rfl | rfl
      · exact ⟨{}, rfl, rfl, rfl, rfl, Or.inl rfl⟩
      · exact ⟨_, rfl, rfl, rfl, rfl, Or.inr rfl⟩
  · simp only [HStmt.hasStoreMatrixTile, Bool.not_false, Bool.and_true, MProg.lockRun_append]
    dsimp only [stS] at hME; rw [MProg.lockRun_append] at hME
    exact hME

-- ===========================================================================
-- 5. Unified Leaf Check & Dispatch (`HStmt.asyncLeafOkG`)
-- ===========================================================================

/-- Generalized leaf check accepting both hoisted (`live = true`) and unhoisted (`live = false`)
cooperative matrix leaves, plus `tilePackBf16ToSmem`. -/
def HStmt.asyncLeafOkG (hk : HKernel) (NW : Nat) (hs : MatrixAddrHoistSpec)
    (li : List (Nat × Nat)) (live : Bool) (s : HStmt) : Bool :=
  match s with
  | .stageToSmem id _ st width =>
      if live then s.asyncLeafOk hk NW hs li true
      else uStageLeafOk hk NW id st width
  | .loadFromSmem dst id st width sel =>
      if live then s.asyncLeafOk hk NW hs li true
      else uLoadLeafOk hk dst id st width sel
  | .tilePackBf16ToSmem id _ _ => packLeafOk hk NW id live
  | _ => s.asyncLeafOk hk NW hs li live

private theorem tag_opsG {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} {env : HMatUnrollEnv NW sites} {live : Bool}
    (hU : hk.u32Params.length ≤ 16) (P : Cdna3Instr → Bool) (tagOf : Cdna3Instr → MTag)
    (hK : ∀ ins, P ins = true → instrKeeps live ins = true)
    (hF : ∀ ins, P ins = true → ∀ S : BvWorkgroupState NW 32,
      MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY live S →
      (tagOf ins).FpOk hk NW env (instrOp ins) S) :
    ∀ (tr : MProg 32) (st : BvWorkgroupState NW 32),
      (∀ o : WaveOp 32, MItem.op o ∈ tr →
        (∃ ins, o = instrOp ins ∧ P ins = true) ∨ (∃ b, o = privOp (privSetScc b)) ∨
        (∃ it, o = privOp (privBumpIter it) ∧ loopCtrOk it = true)) →
      MItem.barrier ∉ tr →
      MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY live st →
      ∃ tags : List MTagItem, TraceTagged hk NW env tr st tags ∧
        (∀ x ∈ tags, x = MTagItem.op {} ∨ ∃ ins, P ins = true ∧ x = MTagItem.op (tagOf ins)) ∧
        MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY live (MProg.lockRun tr st)
  | [], _, _, _, hm => ⟨[], .nil, fun _ hx => absurd hx List.not_mem_nil, hm⟩
  | .barrier :: _, _, _, hb, _ => absurd List.mem_cons_self hb
  | .op o :: tr, st, hops, hb, hm => by
      have hcl := hops o List.mem_cons_self
      have hm' : MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY live (MProg.lockRun [MItem.op o] st) := by
        rcases hcl with ⟨ins, rfl, hP⟩ | ⟨b, rfl⟩ | ⟨it, rfl, hit⟩
        · exact MInv.lockRun_of_ops_aux hU ins (hK ins hP) hm
        · rw [MProg.lockRun_setScc]; exact ⟨hm.wgX_eq, hm.wgY_eq, hm.ptrs_eq, hm.u32s_eq, hm.lane_eq, hm.hoist⟩
        · rw [MProg.lockRun_bumpIter]
          have hit' : 36 ≤ it := by simpa [loopCtrOk] using hit
          refine ⟨fun w => ?_, fun w => ?_, fun w idx hidx => ?_, fun w j hj => ?_, hm.lane_eq, hm.hoist⟩
          · show bvSetIdx (st.waves w).sgprs it _ 2 = _; rw [bvSetIdx_of_ne _ _ (by omega)]; exact hm.wgX_eq w
          · show bvSetIdx (st.waves w).sgprs it _ 3 = _; rw [bvSetIdx_of_ne _ _ (by omega)]; exact hm.wgY_eq w
          · show bvAddr64 (bvSetIdx _ it _ _) (bvSetIdx _ it _ _) = _
            have := Nat.mod_lt idx (by decide : 8 > 0)
            rw [bvSetIdx_of_ne _ _ (by unfold physPtrSaddr; omega), bvSetIdx_of_ne _ _ (by unfold physPtrSaddr; omega)]
            exact hm.ptrs_eq w idx hidx
          · show bvSetIdx (st.waves w).sgprs it _ (20 + j) = _
            rw [bvSetIdx_of_ne _ _ (by omega)]; exact hm.u32s_eq w j hj
      obtain ⟨tags, htr, htags, hmF⟩ := tag_opsG hU P tagOf hK hF tr _
        (fun o' ho' => hops o' (List.mem_cons_of_mem _ ho'))
        (fun h => hb (List.mem_cons_of_mem _ h)) hm'
      have hτ : ∃ τ : MTag, τ.FpOk hk NW env o st ∧
          (τ = {} ∨ ∃ ins, P ins = true ∧ τ = tagOf ins) := by
        rcases hcl with ⟨ins, rfl, hP⟩ | ⟨b, rfl⟩ | ⟨it, rfl, _⟩
        · exact ⟨_, hF ins hP st hm, Or.inr ⟨ins, hP, rfl⟩⟩
        · exact ⟨{}, MTag.fpOk_default_of_empty _ _ (fun _ => rfl), Or.inl rfl⟩
        · exact ⟨{}, MTag.fpOk_default_of_empty _ _ (fun _ => rfl), Or.inl rfl⟩
      obtain ⟨τ, hτ, hτc⟩ := hτ
      refine ⟨MTagItem.op τ :: tags, .op hτ htr, ?_, ?_⟩
      · intro x hx
        rcases List.mem_cons.mp hx with rfl | hx
        · rcases hτc with rfl | ⟨ins, hP, rfl⟩
          · exact Or.inl rfl
          · exact Or.inr ⟨ins, hP, rfl⟩
        · exact htags x hx
      · rw [MProg.lockRun_cons]; exact hmF
where
  MInv.lockRun_of_ops_aux {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
      {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32} {wgX wgY : Nat} {live : Bool}
      (hU : hk.u32Params.length ≤ 16) (ins : Cdna3Instr) (hK : instrKeeps live ins = true)
      {st : BvWorkgroupState NW 32} (hm : MInv hk NW hs ptrs u32s wgX wgY live st) :
      MInv hk NW hs ptrs u32s wgX wgY live (MProg.lockRun [MItem.op (instrOp ins)] st) := by
    have hS : ∀ (w : Fin NW) (s : Nat), 2 ≤ s → s < 36 →
        ((MProg.lockRun [MItem.op (instrOp ins)] st).waves w).sgprs s = (st.waves w).sgprs s := by
      intro w s h1 h2
      have hns : instrWritesSgpr ins s = false := by
        simp only [instrKeeps, instrKeepsBase, Bool.and_eq_true, List.all_eq_true] at hK
        have := hK.1.1 (s - 2) (List.mem_range.mpr (by omega))
        rw [show 2 + (s - 2) = s by omega] at this
        simpa using this
      exact MProg.lockRun_pres [MItem.op (instrOp ins)] (fun p => p.sgprs s = (st.waves w).sgprs s)
        (fun o ho => by obtain rfl := MItem.op.inj (List.mem_singleton.1 ho); exact instrOp_pres_sgpr ins s _ hns) st w rfl
    have hV : ∀ (w : Fin NW) (l : Fin 32) (r : Nat), (r = 0 ∨ (live = true ∧ 3 ≤ r ∧ r < 8)) →
        ((MProg.lockRun [MItem.op (instrOp ins)] st).waves w).vgprs l r = (st.waves w).vgprs l r := by
      intro w l r hr
      have hnv : instrWritesVgpr ins r = false := by
        simp only [instrKeeps, instrKeepsBase, instrKeepsHoist, Bool.and_eq_true, List.all_eq_true,
          Bool.or_eq_true] at hK
        rcases hr with rfl | ⟨rfl, h1, h2⟩
        · simpa using hK.1.2
        · rcases hK.2 with h' | h'
          · simp at h'
          · have := h' (r - 3) (List.mem_range.mpr (by omega))
            rw [show 3 + (r - 3) = r by omega] at this
            simpa using this
      exact MProg.lockRun_pres [MItem.op (instrOp ins)] (fun p => p.vgprs l r = (st.waves w).vgprs l r)
        (fun o ho => by obtain rfl := MItem.op.inj (List.mem_singleton.1 ho); exact instrOp_pres_vgpr ins l r _ hnv) st w rfl
    refine ⟨fun w => ?_, fun w => ?_, fun w idx hidx => ?_, fun w j hj => ?_, fun w l => ?_, fun hl w l => ?_⟩
    · rw [hS w 2 (by decide) (by decide)]; exact hm.wgX_eq w
    · rw [hS w 3 (by decide) (by decide)]; exact hm.wgY_eq w
    · have := Nat.mod_lt idx (by decide : 8 > 0)
      rw [hS w _ (by unfold physPtrSaddr; omega) (by unfold physPtrSaddr; omega),
        hS w _ (by unfold physPtrSaddr; omega) (by unfold physPtrSaddr; omega)]
      exact hm.ptrs_eq w idx hidx
    · rw [hS w (20 + j) (by omega) (by omega)]; exact hm.u32s_eq w j hj
    · rw [hV w l 0 (Or.inl rfl)]; exact hm.lane_eq w l
    · obtain ⟨h3, h4, h5, h6, h7⟩ := hm.hoist hl w l
      exact ⟨by rw [hV w l 3 (Or.inr ⟨hl, by decide, by decide⟩)]; exact h3,
             by rw [hV w l 4 (Or.inr ⟨hl, by decide, by decide⟩)]; exact h4,
             by rw [hV w l 5 (Or.inr ⟨hl, by decide, by decide⟩)]; exact h5,
             by rw [hV w l 6 (Or.inr ⟨hl, by decide, by decide⟩)]; exact h6,
             by rw [hV w l 7 (Or.inr ⟨hl, by decide, by decide⟩)]; exact h7⟩

set_option linter.unusedTactic false in
/-- Every leaf other than `storeMatrixTile` passing `HStmt.asyncLeafOkG` is traced. -/
theorem asyncLeafG_traced {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites)
    (ctx : AsyncCtxG hk NW hs)
    {s : HStmt} (li : List (Nat × Nat)) (live : Bool)
    (hLive : live = true → hk.hoistMatrixAddrs = some hs)
    (hNS : s.hasStoreMatrixTile = false)
    (hOk : s.asyncLeafOkG hk NW hs li live = true)
    (hOps : ∀ x ∈ s.smemOps, x ∈ hk.body.smemOps)
    (hSel : s.smemWaveSelOk NW = true) :
    LeafTraced hk NW hs env li live s := by
  cases s with
  | stageToSmem id src st width =>
      cases live with
      | true =>
          simp only [HStmt.asyncLeafOkG, ↓reduceIte] at hOk
          exact asyncLeaf_traced env ⟨hLive rfl, ctx.safe, ctx.u32Len, ctx.nwGt, ctx.nwLe⟩
            li true hNS hOk hOps hSel
      | false =>
          simp only [HStmt.asyncLeafOkG, Bool.false_eq_true, ↓reduceIte] at hOk
          exact uStageToSmem_traced env ctx li hOk hOps
  | loadFromSmem dst id st width sel =>
      cases live with
      | true =>
          simp only [HStmt.asyncLeafOkG, ↓reduceIte] at hOk
          exact asyncLeaf_traced env ⟨hLive rfl, ctx.safe, ctx.u32Len, ctx.nwGt, ctx.nwLe⟩
            li true hNS hOk hOps hSel
      | false =>
          simp only [HStmt.asyncLeafOkG, Bool.false_eq_true, ↓reduceIte] at hOk
          exact uLoadFromSmem_traced env ctx li hOk hOps hSel
  | tilePackBf16ToSmem id src st =>
      simp only [HStmt.asyncLeafOkG] at hOk
      exact tilePackBf16ToSmem_traced env ctx li hOk hOps
  | loadMatrixTile dst tid ld iterId iterScale iterBias isRow elems tx width layout =>
      simp only [HStmt.asyncLeafOkG, HStmt.asyncLeafOk, Bool.and_eq_true,
        Bool.not_eq_eq_eq_not, Bool.not_true] at hOk
      obtain ⟨hB, hC⟩ := hOk
      intro st tr hm hT
      obtain ⟨tags, htr, htags, hmF⟩ := tag_opsG ctx.u32Len _
        (fun ins => if isGlobalLoad ins = true then { gload := true } else {})
        (fun ins hP => by simp only [Bool.and_eq_true] at hP; exact hP.1)
        (fun ins hP S _ => by
          simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_eq_eq_not, Bool.not_true] at hP
          by_cases hg : isGlobalLoad ins = true
          · simp only [hg, ↓reduceIte]
            cases ins with
            | globalLoad _ _ _ _ _ =>
                simp only [MTag.FpOk, ↓reduceIte]
                exact ⟨by trivial, by trivial, by trivial,
                  fun _ => ⟨fun _ h => h, fun _ h => h, fun _ h => h⟩⟩
            | _ => simp [isGlobalLoad] at hg
          · simp only [hg]
            rcases hP.2 with h | h
            · exact MTag.fpOk_default_of_empty _ _ (fun _ => instrFp_of_not_touchesMem ins _ h)
            · exact absurd h hg)
        tr st (hT.ops_checkAll hC) (hT.barrier_not_mem hB) hm
      refine ⟨tags, htr, TagSpec.loadMatrixTile (fun x hx => ?_), ?_⟩
      · rcases htags x hx with rfl | ⟨ins, _, rfl⟩
        · exact ⟨{}, rfl, rfl, rfl, rfl⟩
        · refine ⟨_, rfl, ?_⟩; split <;> simp
      · rw [hNS, Bool.not_false, Bool.and_true]; exact hmF
  | storeMatrixTile => simp [HStmt.hasStoreMatrixTile] at hNS
  | _ =>
      simp only [HStmt.asyncLeafOkG, HStmt.asyncLeafOk, HStmt.isPrivLeaf, Bool.and_eq_true,
        Bool.not_eq_eq_eq_not, Bool.not_true, Bool.true_and, Bool.false_and, Bool.false_eq_true]
        at hOk
      all_goals
        obtain ⟨hB, hC⟩ := hOk
        intro st tr hm hT
        obtain ⟨tags, htr, htags, hmF⟩ := tag_opsG ctx.u32Len _ (fun _ => {})
          (fun ins hP => by simp only [Bool.and_eq_true] at hP; exact hP.1)
          (fun ins hP S _ => by
            simp only [Bool.and_eq_true, Bool.not_eq_eq_eq_not, Bool.not_true] at hP
            exact MTag.fpOk_default_of_empty _ _ (fun _ => instrFp_of_not_touchesMem ins _ hP.2))
          tr st (hT.ops_checkAll hC) (hT.barrier_not_mem hB) hm
        refine ⟨tags, htr, TagSpec.privLeaf rfl (fun x hx => ?_), ?_⟩
        · rcases htags x hx with h | ⟨_, _, h⟩ <;> exact h
        · rw [hNS, Bool.not_false, Bool.and_true]; exact hmF

omit [OpLean.Lang.HwFp] in
private theorem traceTagged_of_hoist_override {hk : HKernel} {NW : Nat}
    {hoist? : Option MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} {env : HMatUnrollEnv NW sites}
    {tr : MProg 32} {st : BvWorkgroupState NW 32} {tags : List MTagItem}
    (h : TraceTagged { hk with hoistMatrixAddrs := hoist? } NW env tr st tags) :
    TraceTagged hk NW env tr st tags := by
  induction h with
  | nil => exact .nil
  | barrier _ ih => exact .barrier ih
  | op hfp _ ih => exact .op hfp ih

/-- `storeMatrixTile` lowering is independent of `hk.hoistMatrixAddrs`, so `asyncStoreLeaf_traced`
applies directly under `AsyncCtxG`. -/
theorem asyncStoreLeafG_traced {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites)
    (ctx : AsyncCtxG hk NW hs)
    (srcAcc : TileReg) (tid ld perStoreElems perStoreTx : Nat) (width : GWidth) (lay : MatrixTileSpec)
    (li : List (Nat × Nat)) (live : Bool)
    (hOk : storeLeafOk hk NW tid ld lay = true)
    (hSite : (tid, ld, lay) ∈ sites)
    (hCanon : storeLayoutCanonical lay = true) :
    LeafTraced hk NW hs env li live
      (.storeMatrixTile srcAcc tid ld perStoreElems perStoreTx width lay) := by
  intro st tr hM hT
  let hkH : HKernel := { hk with hoistMatrixAddrs := some hs }
  have ctxH : AsyncCtx hkH NW hs := ⟨rfl, ctx.safe, ctx.u32Len, ctx.nwGt, ctx.nwLe⟩
  have hMH : MInv hkH NW hs env.ptrs env.u32s env.wgX env.wgY live st :=
    ⟨hM.wgX_eq, hM.wgY_eq, hM.ptrs_eq, hM.u32s_eq, hM.lane_eq, hM.hoist⟩
  obtain ⟨tags, hTT, hSpec, hMF⟩ :=
    asyncStoreLeaf_traced (hk := hkH) env ctxH srcAcc tid ld perStoreElems perStoreTx width lay
      li live hOk hSite hCanon st tr hMH hT
  exact ⟨tags, traceTagged_of_hoist_override hTT, hSpec,
    ⟨hMF.wgX_eq, hMF.wgY_eq, hMF.ptrs_eq, hMF.u32s_eq, hMF.lane_eq, hMF.hoist⟩⟩

end OpLean.High
