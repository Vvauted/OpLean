/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.AsyncLoweringDefs
public import OpLean.High.AsyncTagged

/-!
# Instruction Traces of Lowered Leaves (`OpLean.High.AsyncLeaves`)

Every leaf of a kernel body other than `storeMatrixTile` whose lowered code passes
`HStmt.asyncLeafOk` is traced (`LeafTraced`): its instruction trace carries a justified tag list
covered by the structured checks of the leaf, and the run preserves `MInv`.

* `GTrace.barrier_not_mem`: a program without `barrier` statements leaves no barrier in a trace.
* `MInv.lockRun_of_checkAll`: instructions that keep the registers of `MInv` preserve `MInv`.
* `asyncLeaf_traced`: the main result.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- A. Barriers and the Register Invariant
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
private theorem not_mem_cons_op {W : Nat} {o : WaveOp W} {tr : MProg W}
    (h : MItem.barrier ∉ tr) : MItem.barrier ∉ MItem.op o :: tr := by
  simp [h]

/-- A program without `barrier` statements leaves no barrier in a trace. -/
theorem GTrace.barrier_not_mem {NW W : Nat} {g : GStmt} {st : BvWorkgroupState NW W}
    {tr : MProg W} (h : GTrace g st tr) (hb : g.hasBarrier = false) : MItem.barrier ∉ tr := by
  induction h with
  | skip | comment | waitVm | waitLgkm | waitBoth | waitVs => exact List.not_mem_nil
  | barrier => simp [GStmt.hasBarrier] at hb
  | atomic => simp
  | seq _ _ ih₁ ih₂ =>
      simp only [GStmt.hasBarrier, Bool.or_eq_false_iff] at hb
      simp only [List.mem_append, not_or]
      exact ⟨ih₁ hb.1, ih₂ hb.2⟩
  | ctaGrid _ ih => exact ih hb
  | call _ ih => exact ih hb
  | ifScalar_true _ _ ih =>
      simp only [GStmt.hasBarrier, Bool.or_eq_false_iff] at hb
      exact not_mem_cons_op (ih hb.1)
  | ifScalar_false _ _ ih =>
      simp only [GStmt.hasBarrier, Bool.or_eq_false_iff] at hb
      exact not_mem_cons_op (ih hb.2)
  | forRange_exit _ => simp
  | forRange_iter _ _ _ ihB ihR =>
      have hb' := hb
      simp only [GStmt.hasBarrier] at hb'
      refine not_mem_cons_op ?_
      simp only [List.mem_append, not_or]
      exact ⟨ihB hb', not_mem_cons_op (ihR hb)⟩
  | pingPong_exit _ _ _ ihP ihE =>
      simp only [GStmt.hasBarrier, Bool.or_eq_false_iff] at hb
      simp only [List.mem_append, not_or]
      exact ⟨ihP hb.1, not_mem_cons_op (ihE hb.2.2.2)⟩
  | pingPong_iter _ _ _ _ _ ihP ih0 ih1 ihR =>
      simp only [GStmt.hasBarrier, Bool.or_eq_false_iff] at hb
      simp only [List.mem_append, not_or]
      refine ⟨ihP hb.1, not_mem_cons_op ?_⟩
      simp only [List.mem_append, not_or]
      refine ⟨⟨ih0 hb.2.1, ih1 hb.2.2.1⟩, not_mem_cons_op (ihR ?_)⟩
      simp only [GStmt.hasBarrier, Bool.or_eq_false_iff]
      simpa [GStmt.hasBarrier] using hb.2

/-- The operations that a trace of a program passing `checkAll (instrKeeps live) loopCtrOk` can
contain. -/
private def OpKeeps (live : Bool) (o : WaveOp 32) : Prop :=
  (∃ ins, o = instrOp ins ∧ instrKeeps live ins = true) ∨ (∃ b, o = privOp (privSetScc b)) ∨
    (∃ it, o = privOp (privBumpIter it) ∧ loopCtrOk it = true)

omit [OpLean.Lang.HwFp] in
private theorem instrKeeps_sgpr {live : Bool} {ins : Cdna3Instr} (h : instrKeeps live ins = true)
    {s : Nat} (h1 : 2 ≤ s) (h2 : s < 36) : instrWritesSgpr ins s = false := by
  simp only [instrKeeps, instrKeepsBase, Bool.and_eq_true, List.all_eq_true] at h
  have := h.1.1 (s - 2) (List.mem_range.mpr (by omega))
  rw [show 2 + (s - 2) = s by omega] at this
  simpa using this

omit [OpLean.Lang.HwFp] in
private theorem instrKeeps_vgpr {live : Bool} {ins : Cdna3Instr} (h : instrKeeps live ins = true)
    {r : Nat} (hr : r = 0 ∨ (live = true ∧ 3 ≤ r ∧ r < 8)) : instrWritesVgpr ins r = false := by
  simp only [instrKeeps, instrKeepsBase, instrKeepsHoist, Bool.and_eq_true, List.all_eq_true,
    Bool.or_eq_true] at h
  rcases hr with rfl | ⟨rfl, h1, h2⟩
  · simpa using h.1.2
  · rcases h.2 with h' | h'
    · simp at h'
    · have := h' (r - 3) (List.mem_range.mpr (by omega))
      rw [show 3 + (r - 3) = r by omega] at this
      simpa using this

private theorem opKeeps_pres_sgpr {live : Bool} {o : WaveOp 32} (h : OpKeeps live o) {s : Nat}
    (h1 : 2 ≤ s) (h2 : s < 36) (c : BitVec 32) : o.Pres (fun p => p.sgprs s = c) := by
  rcases h with ⟨ins, rfl, hk⟩ | ⟨b, rfl⟩ | ⟨it, rfl, hit⟩
  · exact instrOp_pres_sgpr ins s c (instrKeeps_sgpr hk h1 h2)
  · exact privOp_setScc_pres_sgpr b s c
  · refine privOp_bumpIter_pres_sgpr it s c ?_
    simp only [loopCtrOk, decide_eq_true_eq] at hit
    omega

private theorem opKeeps_pres_vgpr {live : Bool} {o : WaveOp 32} (h : OpKeeps live o) {r : Nat}
    (hr : r = 0 ∨ (live = true ∧ 3 ≤ r ∧ r < 8)) (l : Fin 32) (c : BitVec 32) :
    o.Pres (fun p => p.vgprs l r = c) := by
  rcases h with ⟨ins, rfl, hk⟩ | ⟨b, rfl⟩ | ⟨it, rfl, _⟩
  · exact instrOp_pres_vgpr ins l r c (instrKeeps_vgpr hk hr)
  · exact privOp_setScc_pres_vgpr b l r c
  · exact privOp_bumpIter_pres_vgpr it l r c

/-- A trace of operations that keep the registers of `MInv` preserves `MInv`. -/
private theorem MInv.lockRun_of_ops {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32} {wgX wgY : Nat} {live : Bool}
    (hU : hk.u32Params.length ≤ 16) (tr : MProg 32)
    (h : ∀ o : WaveOp 32, MItem.op o ∈ tr → OpKeeps live o) {st : BvWorkgroupState NW 32}
    (hm : MInv hk NW hs ptrs u32s wgX wgY live st) :
    MInv hk NW hs ptrs u32s wgX wgY live (MProg.lockRun tr st) := by
  have hS : ∀ (w : Fin NW) (s : Nat), 2 ≤ s → s < 36 →
      ((MProg.lockRun tr st).waves w).sgprs s = (st.waves w).sgprs s :=
    fun w s h1 h2 => MProg.lockRun_pres tr (fun p => p.sgprs s = (st.waves w).sgprs s)
      (fun o ho => opKeeps_pres_sgpr (h o ho) h1 h2 _) st w rfl
  have hV : ∀ (w : Fin NW) (l : Fin 32) (r : Nat), (r = 0 ∨ (live = true ∧ 3 ≤ r ∧ r < 8)) →
      ((MProg.lockRun tr st).waves w).vgprs l r = (st.waves w).vgprs l r :=
    fun w l r hr => MProg.lockRun_pres tr (fun p => p.vgprs l r = (st.waves w).vgprs l r)
      (fun o ho => opKeeps_pres_vgpr (h o ho) hr l _) st w rfl
  refine ⟨fun w => ?_, fun w => ?_, fun w idx hidx => ?_, fun w j hj => ?_, fun w l => ?_,
    fun hl w l => ?_⟩
  · rw [hS w 2 (by decide) (by decide)]
    exact hm.wgX_eq w
  · rw [hS w 3 (by decide) (by decide)]
    exact hm.wgY_eq w
  · have h8 : idx % 8 < 8 := Nat.mod_lt _ (by decide)
    rw [hS w (physPtrSaddr idx) (by unfold physPtrSaddr; omega) (by unfold physPtrSaddr; omega),
      hS w (physPtrSaddr idx + 1) (by unfold physPtrSaddr; omega)
        (by unfold physPtrSaddr; omega)]
    exact hm.ptrs_eq w idx hidx
  · rw [hS w (20 + j) (by omega) (by omega)]
    exact hm.u32s_eq w j hj
  · rw [hV w l 0 (Or.inl rfl)]
    exact hm.lane_eq w l
  · obtain ⟨h3, h4, h5, h6, h7⟩ := hm.hoist hl w l
    refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · rw [hV w l 3 (Or.inr ⟨hl, by decide, by decide⟩)]; exact h3
    · rw [hV w l 4 (Or.inr ⟨hl, by decide, by decide⟩)]; exact h4
    · rw [hV w l 5 (Or.inr ⟨hl, by decide, by decide⟩)]; exact h5
    · rw [hV w l 6 (Or.inr ⟨hl, by decide, by decide⟩)]; exact h6
    · rw [hV w l 7 (Or.inr ⟨hl, by decide, by decide⟩)]; exact h7

/-- A trace whose instructions all preserve the registers of `MInv` preserves `MInv`. -/
theorem MInv.lockRun_of_checkAll {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32} {wgX wgY : Nat}
    {live : Bool} {g : GStmt} {st : BvWorkgroupState NW 32} {tr : MProg 32}
    (hU : hk.u32Params.length ≤ 16) (hT : GTrace g st tr)
    (hC : g.checkAll (fun ins => instrKeeps live ins) loopCtrOk = true)
    (h : MInv hk NW hs ptrs u32s wgX wgY live st) :
    MInv hk NW hs ptrs u32s wgX wgY live (MProg.lockRun tr st) :=
  MInv.lockRun_of_ops hU tr (fun o ho => hT.ops_checkAll hC o ho) h

-- ===========================================================================
-- B. Pointwise Tagging
-- ===========================================================================

private theorem tag_ops {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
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
      have hkeep : OpKeeps live o := by
        rcases hcl with ⟨ins, rfl, hP⟩ | h | ⟨it, rfl, hit⟩
        · exact Or.inl ⟨ins, rfl, hK ins hP⟩
        · exact Or.inr (Or.inl h)
        · exact Or.inr (Or.inr ⟨it, rfl, hit⟩)
      have hm' := MInv.lockRun_of_ops hU [MItem.op o] (fun o' ho' => by
        rw [List.mem_singleton] at ho'
        cases ho'
        exact hkeep) hm
      obtain ⟨tags, htr, htags, hmF⟩ := tag_ops hU P tagOf hK hF tr _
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
      · rw [MProg.lockRun_cons]
        exact hmF

-- ===========================================================================
-- C. Footprints of the Leaf Instructions
-- ===========================================================================

/-- A memory-free instruction carries the default tag. -/
private theorem fpOk_private {hk : HKernel} {NW : Nat}
    {sites : List (Nat × Nat × MatrixTileSpec)} {env : HMatUnrollEnv NW sites}
    (ins : Cdna3Instr) (S : BvWorkgroupState NW 32) (h : instrTouchesMem ins = false) :
    ({} : MTag).FpOk hk NW env (instrOp ins) S :=
  MTag.fpOk_default_of_empty _ _ (fun _ => instrFp_of_not_touchesMem ins _ h)

omit [OpLean.Lang.HwFp] in
private theorem isSliceWrite_eq {off : Nat} {ins : Cdna3Instr} (h : isSliceWrite off ins = true) :
    ∃ src, ins = .dsWrite .b128 3 src off := by
  unfold isSliceWrite at h
  split at h
  · rename_i src o
    exact ⟨src, by rw [beq_iff_eq.mp h]⟩
  · exact absurd h Bool.false_ne_true

omit [OpLean.Lang.HwFp] in
private theorem isStageRead_eq {a₁ a₂ off : Nat} {ins : Cdna3Instr}
    (h : isStageRead a₁ a₂ off ins = true) :
    ∃ dst a, ins = .dsRead .b128 dst a off ∧ (a = a₁ ∨ a = a₂) := by
  unfold isStageRead at h
  split at h
  · rename_i dst a o
    simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
    exact ⟨dst, a, by rw [h.2], h.1⟩
  · exact absurd h Bool.false_ne_true

omit [OpLean.Lang.HwFp] in
private theorem isGlobalLoad_eq {ins : Cdna3Instr} (h : isGlobalLoad ins = true) :
    ∃ w vd va sa o, ins = .globalLoad w vd va sa o := by
  cases ins with
  | globalLoad w vd va sa o => exact ⟨w, vd, va, sa, o, rfl⟩
  | _ => simp [isGlobalLoad] at h

omit [OpLean.Lang.HwFp] in
private theorem matSmemWriteOff_lt512 (l : Fin 32) (d : Nat) (hd : d < 4) :
    matSmemWriteOff l + 4 * d < 512 := by
  have := l.isLt
  simp only [matSmemWriteOff]
  have hx : (l.val % 2) ^^^ ((l.val / 2) % 2) < 2 := by
    rcases Nat.mod_two_eq_zero_or_one l.val with h1 | h1 <;>
      rcases Nat.mod_two_eq_zero_or_one (l.val / 2) with h2 | h2 <;> simp [h1, h2]
  omega

omit [OpLean.Lang.HwFp] in
private theorem two_pow_32 : (2 : Nat) ^ 32 = 4294967296 := rfl

omit [OpLean.Lang.HwFp] in
/-- The bytes written through the hoisted write pointer `v3` lie in the wave's slice. -/
private theorem slice_addr {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32} {wgX wgY : Nat}
    {S : BvWorkgroupState NW 32} (hNW : NW ≤ 16) (hm : MInv hk NW hs ptrs u32s wgX wgY true S)
    (w : Fin NW) (l : Fin 32) (d off : Nat) (hd : d < 4) :
    off + 512 * w.val ≤ ((S.waves w).vgprs l 3).toNat + off + 4 * d ∧
      ((S.waves w).vgprs l 3).toNat + off + 4 * d < off + 512 * (w.val + 1) := by
  have h3 := (hm.hoist rfl w l).1
  have hlt := matSmemWriteOff_lt512 l d hd
  have hw := w.isLt
  rw [h3, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by rw [two_pow_32]; omega)]
  omega

/-- A slice write at the stage offset carries the tag of a staging write of its slot. -/
private theorem fpOk_sliceWrite {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} {env : HMatUnrollEnv NW sites}
    (ctx : AsyncCtx hk NW hs) {id st : Nat} (hmem : (id, st, true, false) ∈ hk.body.smemOps)
    {src : GRegSpan} {S : BvWorkgroupState NW 32}
    (hm : MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY true S) :
    ({ smemWrite? := some (id, st, false) } : MTag).FpOk hk NW env
      (instrOp (.dsWrite .b128 3 src ((lookupSmemTile hk.smemTiles id).stageOffset st))) S := by
  have hSB := (smemLayoutSafe_stage_singleBytes ctx.safe hmem).2
  have hslice : ∀ (w : Fin NW) (a : Nat),
      (instrFp (W := 32) (.dsWrite .b128 3 src ((lookupSmemTile hk.smemTiles id).stageOffset st))
        (S.waves w)).ldsW a →
      (lookupSmemTile hk.smemTiles id).stageOffset st + 512 * w.val ≤ a ∧
        a < (lookupSmemTile hk.smemTiles id).stageOffset st + 512 * (w.val + 1) := by
    intro w a ha
    obtain ⟨l, d, hd, rfl⟩ := (instrFp_dsWrite_ldsW _ _ _ _ _ _).1 ha
    exact slice_addr ctx.nwLe hm w l d _ hd
  simp only [MTag.FpOk, Bool.false_eq_true, ↓reduceIte]
  unfold TagFpOk MTag.tagged fpOpAt
  dsimp only [accessByteRange]
  refine ⟨⟨hmem, ?_, ?_⟩, trivial, fun w a ha => ?_, fun w a ha => ?_⟩
  · rintro w a (ha | ha)
    · obtain ⟨h1, h2⟩ := hslice w a ha
      have hw : 512 * (w.val + 1) ≤ 512 * NW := Nat.mul_le_mul_left 512 (Nat.succ_le_of_lt w.isLt)
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact ⟨by omega, by omega⟩
    · exact False.elim ha
  · simp only [Bool.false_eq_true, ↓reduceIte]
    rintro w a (ha | ha)
    · exact hslice w a ha
    · exact False.elim ha
  · exact ha
  · exact ha

/-- A stage read through a register holding `512 * k w + matSmemFragOff hb l`, at the stage
offset plus `512 * bias`, carries the tag of a staging read of its slot. -/
private theorem fpOk_stageRead {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} {env : HMatUnrollEnv NW sites}
    (ctx : AsyncCtx hk NW hs) {id st : Nat} (hmem : (id, st, false, false) ∈ hk.body.smemOps)
    {dst : GRegSpan} {r bias : Nat} {S : BvWorkgroupState NW 32}
    (k : Fin NW → Nat) (hkw : ∀ w, k w + bias < NW)
    (hreg : ∀ w l, ∃ hb, (S.waves w).vgprs l r = BitVec.ofNat 32 (512 * k w + matSmemFragOff hb l)) :
    ({ smemRead? := some (id, st) } : MTag).FpOk hk NW env
      (instrOp (.dsRead .b128 dst r ((lookupSmemTile hk.smemTiles id).stageOffset st + 512 * bias)))
      S := by
  have hSB := (smemLayoutSafe_stage_singleBytes ctx.safe hmem).2
  simp only [MTag.FpOk, Bool.false_eq_true, ↓reduceIte]
  unfold TagFpOk MTag.tagged fpOpAt
  dsimp only [accessByteRange]
  refine ⟨fun w a ha => ?_, ⟨hmem, fun w a ha => ?_⟩, fun w a ha => ?_, fun w a ha => ?_⟩
  · exact ha
  · obtain ⟨l, d, hd, rfl⟩ := (instrFp_dsRead_ldsR .b128 dst r _ _ a).1 ha
    obtain ⟨hb, h⟩ := hreg w l
    have hf := matSmemFragOff_lt512 hb l d hd
    have hf0 := matSmemFragOff_lt512 hb l 0 (by decide)
    have hkw' := hkw w
    have hNW := ctx.nwLe
    have hmul : 512 * (k w + bias + 1) ≤ 512 * NW :=
      Nat.mul_le_mul_left 512 (Nat.succ_le_of_lt hkw')
    simp only [Bool.false_eq_true, ↓reduceIte]
    rw [h, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by rw [two_pow_32]; omega)]
    exact ⟨by omega, by omega⟩
  · exact ha
  · exact ha

/-- A global load carries the `gload` tag. -/
private theorem fpOk_globalLoad {hk : HKernel} {NW : Nat}
    {sites : List (Nat × Nat × MatrixTileSpec)} {env : HMatUnrollEnv NW sites}
    {w : GWidth} {vd : GRegSpan} {va sa o : Nat} {S : BvWorkgroupState NW 32} :
    ({ gload := true } : MTag).FpOk hk NW env (instrOp (.globalLoad w vd va sa o)) S := by
  simp only [MTag.FpOk, ↓reduceIte]
  exact ⟨by trivial, by trivial, by trivial, fun _ => ⟨fun _ h => h, fun _ h => h, fun _ h => h⟩⟩

-- ===========================================================================
-- D. Assembly
-- ===========================================================================

/-- Generic leaf lemma: a barrier-free lowered leaf whose instructions all satisfy `P` is traced
with tags `tagOf ins` (or the default tag for pseudo-operations), provided `P` keeps `MInv`, the
tags are justified, and every such tag list is covered by the structured checks. -/
private theorem leafTraced_of {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} {env : HMatUnrollEnv NW sites}
    {li : List (Nat × Nat)} {live : Bool} {s : HStmt}
    (hU : hk.u32Params.length ≤ 16) (hNS : s.hasStoreMatrixTile = false)
    (P : Cdna3Instr → Bool) (tagOf : Cdna3Instr → MTag)
    (hB : (lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles li s
      hk.hoistMatrixAddrs).hasBarrier = false)
    (hC : (lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles li s
      hk.hoistMatrixAddrs).checkAll P loopCtrOk = true)
    (hK : ∀ ins, P ins = true → instrKeeps live ins = true)
    (hF : ∀ ins, P ins = true → ∀ S : BvWorkgroupState NW 32,
      MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY live S →
      (tagOf ins).FpOk hk NW env (instrOp ins) S)
    (hSpec : ∀ tags : List MTagItem,
      (∀ x ∈ tags, x = MTagItem.op {} ∨ ∃ ins, P ins = true ∧ x = MTagItem.op (tagOf ins)) →
      TagSpec NW s tags) :
    LeafTraced hk NW hs env li live s := by
  intro st tr hm hT
  obtain ⟨tags, htr, htags, hmF⟩ :=
    tag_ops hU P tagOf hK hF tr st (hT.ops_checkAll hC) (hT.barrier_not_mem hB) hm
  refine ⟨tags, htr, hSpec tags htags, ?_⟩
  rw [hNS, Bool.not_false, Bool.and_true]
  exact hmF

-- In the catch-all case below, `all_goals` is needed for the cases that `simp` does not close.
set_option linter.unusedTactic false in
/-- The case analysis of `asyncLeaf_traced`, with the four `TagSpec` lemmas it needs as
hypotheses. -/
private theorem asyncLeaf_traced_aux {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites)
    (ctx : AsyncCtx hk NW hs) {s : HStmt} (li : List (Nat × Nat)) (live : Bool)
    (hNS : s.hasStoreMatrixTile = false)
    (hOk : s.asyncLeafOk hk NW hs li live = true)
    (hOps : ∀ x ∈ s.smemOps, x ∈ hk.body.smemOps)
    (hSel : s.smemWaveSelOk NW = true)
    (hPriv : ∀ {s : HStmt}, s.isPrivLeaf = true → ∀ {tags : List MTagItem},
      (∀ x ∈ tags, x = MTagItem.op {}) → TagSpec NW s tags)
    (hStage : ∀ {id : Nat} {src : TileReg} {st : Nat} {width : GWidth} {tags : List MTagItem},
      (∀ x ∈ tags, ∃ τ : MTag, x = MTagItem.op τ ∧ τ.smemRead? = none ∧ τ.hbmWrite? = none ∧
        τ.gload = false ∧ (τ.smemWrite? = none ∨ τ.smemWrite? = some (id, st, false))) →
      TagSpec NW (.stageToSmem id src st width) tags)
    (hLoad : ∀ {dst : TileReg} {id st : Nat} {width : GWidth} {sel : SmemWaveSel}
      {tags : List MTagItem},
      (∀ x ∈ tags, ∃ τ : MTag, x = MTagItem.op τ ∧ τ.smemWrite? = none ∧ τ.hbmWrite? = none ∧
        τ.gload = false ∧ (τ.smemRead? = none ∨ τ.smemRead? = some (id, st))) →
      TagSpec NW (.loadFromSmem dst id st width sel) tags)
    (hMat : ∀ {dst : TileReg} {tid ldParamId iterId iterScale iterBias : Nat} {isRowByWgY : Bool}
      {elems tx : Nat} {width : GWidth} {layout : MatrixTileSpec} {tags : List MTagItem},
      (∀ x ∈ tags, ∃ τ : MTag, x = MTagItem.op τ ∧ τ.smemWrite? = none ∧ τ.smemRead? = none ∧
        τ.hbmWrite? = none) →
      TagSpec NW (.loadMatrixTile dst tid ldParamId iterId iterScale iterBias isRowByWgY elems tx
        width layout) tags) :
    LeafTraced hk NW hs env li live s := by
  have hU := ctx.u32Len
  cases s with
  | stageToSmem id src st width =>
      simp only [HStmt.asyncLeafOk, Bool.and_eq_true, Bool.not_eq_eq_eq_not, Bool.not_true] at hOk
      obtain ⟨⟨rfl, hB⟩, hC⟩ := hOk
      have hmem : (id, st, true, false) ∈ hk.body.smemOps := hOps _ (by simp [HStmt.smemOps])
      refine leafTraced_of hU hNS _
        (fun ins => if isSliceWrite ((lookupSmemTile hk.smemTiles id).stageOffset st) ins = true
          then { smemWrite? := some (id, st, false) } else {}) hB hC
        (fun ins hP => by simp only [Bool.and_eq_true] at hP; exact hP.1) ?_ ?_
      · intro ins hP S hm
        simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_eq_eq_not, Bool.not_true] at hP
        by_cases hsw : isSliceWrite ((lookupSmemTile hk.smemTiles id).stageOffset st) ins = true
        · simp only [hsw, ↓reduceIte]
          obtain ⟨src', rfl⟩ := isSliceWrite_eq hsw
          exact fpOk_sliceWrite ctx hmem hm
        · simp only [hsw]
          refine fpOk_private ins S ?_
          rcases hP.2 with h | h
          · exact h
          · exact absurd h hsw
      · intro tags htags
        refine hStage (fun x hx => ?_)
        rcases htags x hx with rfl | ⟨ins, _, rfl⟩
        · exact ⟨{}, rfl, rfl, rfl, rfl, Or.inl rfl⟩
        · refine ⟨_, rfl, ?_⟩
          split <;> simp
  | loadFromSmem dst id st width sel =>
      have hmem : (id, st, false, false) ∈ hk.body.smemOps := hOps _ (by simp [HStmt.smemOps])
      simp only [HStmt.smemWaveSelOk, List.all_eq_true, decide_eq_true_eq] at hSel
      have hSpec : ∀ (a₁ a₂ off : Nat) (tags : List MTagItem),
          (∀ x ∈ tags, x = MTagItem.op {} ∨ ∃ ins, (instrKeeps live ins &&
            (!instrTouchesMem ins || isStageRead a₁ a₂ off ins)) = true ∧
            x = MTagItem.op ((fun ins => if isStageRead a₁ a₂ off ins = true
              then ({ smemRead? := some (id, st) } : MTag) else {}) ins)) →
          TagSpec NW (.loadFromSmem dst id st width sel) tags := by
        intro a₁ a₂ off tags htags
        refine hLoad (fun x hx => ?_)
        rcases htags x hx with rfl | ⟨ins, _, rfl⟩
        · exact ⟨{}, rfl, rfl, rfl, rfl, Or.inl rfl⟩
        · refine ⟨_, rfl, ?_⟩
          beta_reduce; split <;> simp
      cases sel with
      | single => simp [HStmt.asyncLeafOk] at hOk
      | waveRow cs rs bias =>
          simp only [HStmt.asyncLeafOk, Bool.and_eq_true, Bool.not_eq_eq_eq_not, Bool.not_true,
            beq_iff_eq] at hOk
          obtain ⟨⟨rfl, hB⟩, ⟨rfl, rfl⟩, hC⟩ := hOk
          refine leafTraced_of hU hNS _
            (fun ins => if isStageRead 4 5
                ((lookupSmemTile hk.smemTiles id).stageOffset st + 512 * bias) ins = true
              then { smemRead? := some (id, st) } else {}) hB hC
            (fun ins hP => by simp only [Bool.and_eq_true] at hP; exact hP.1) ?_ (hSpec _ _ _)
          intro ins hP S hm
          simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_eq_eq_not, Bool.not_true] at hP
          by_cases hsr : isStageRead 4 5
              ((lookupSmemTile hk.smemTiles id).stageOffset st + 512 * bias) ins = true
          · simp only [hsr, ↓reduceIte]
            obtain ⟨dst', a, rfl, ha⟩ := isStageRead_eq hsr
            refine fpOk_stageRead ctx hmem
              (fun w => hs.waveRowStride * (w.val >>> hs.waveRowColShift)) (fun w => ?_)
              (fun w l => ?_)
            · have := hSel w (List.mem_finRange w)
              simp only [evalSmemWaveSel] at this
              rw [Nat.mul_comm]
              exact this
            · rcases ha with rfl | rfl
              · exact ⟨0, (hm.hoist rfl w l).2.1⟩
              · exact ⟨1, (hm.hoist rfl w l).2.2.1⟩
          · simp only [hsr]
            refine fpOk_private ins S ?_
            rcases hP.2 with h | h
            · exact h
            · exact absurd h hsr
      | waveCol cm cst bias =>
          simp only [HStmt.asyncLeafOk, Bool.and_eq_true, Bool.not_eq_eq_eq_not, Bool.not_true,
            beq_iff_eq] at hOk
          obtain ⟨⟨rfl, hB⟩, ⟨rfl, rfl⟩, hC⟩ := hOk
          refine leafTraced_of hU hNS _
            (fun ins => if isStageRead 6 7
                ((lookupSmemTile hk.smemTiles id).stageOffset st + 512 * bias) ins = true
              then { smemRead? := some (id, st) } else {}) hB hC
            (fun ins hP => by simp only [Bool.and_eq_true] at hP; exact hP.1) ?_ (hSpec _ _ _)
          intro ins hP S hm
          simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_eq_eq_not, Bool.not_true] at hP
          by_cases hsr : isStageRead 6 7
              ((lookupSmemTile hk.smemTiles id).stageOffset st + 512 * bias) ins = true
          · simp only [hsr, ↓reduceIte]
            obtain ⟨dst', a, rfl, ha⟩ := isStageRead_eq hsr
            refine fpOk_stageRead ctx hmem
              (fun w => hs.waveColStride * (w.val &&& hs.waveColMask)) (fun w => ?_)
              (fun w l => ?_)
            · have := hSel w (List.mem_finRange w)
              simp only [evalSmemWaveSel] at this
              rw [Nat.mul_comm]
              exact this
            · rcases ha with rfl | rfl
              · exact ⟨0, (hm.hoist rfl w l).2.2.2.1⟩
              · exact ⟨1, (hm.hoist rfl w l).2.2.2.2⟩
          · simp only [hsr]
            refine fpOk_private ins S ?_
            rcases hP.2 with h | h
            · exact h
            · exact absurd h hsr
  | loadMatrixTile dst tid ld iterId iterScale iterBias isRow elems tx width layout =>
      simp only [HStmt.asyncLeafOk, Bool.and_eq_true, Bool.not_eq_eq_eq_not, Bool.not_true] at hOk
      obtain ⟨hB, hC⟩ := hOk
      refine leafTraced_of hU hNS _
        (fun ins => if isGlobalLoad ins = true then { gload := true } else {}) hB hC
        (fun ins hP => by simp only [Bool.and_eq_true] at hP; exact hP.1) ?_ ?_
      · intro ins hP S _
        simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_eq_eq_not, Bool.not_true] at hP
        by_cases hg : isGlobalLoad ins = true
        · simp only [hg, ↓reduceIte]
          obtain ⟨w, vd, va, sa, o, rfl⟩ := isGlobalLoad_eq hg
          exact fpOk_globalLoad
        · simp only [hg]
          refine fpOk_private ins S ?_
          rcases hP.2 with h | h
          · exact h
          · exact absurd h hg
      · intro tags htags
        refine hMat (fun x hx => ?_)
        rcases htags x hx with rfl | ⟨ins, _, rfl⟩
        · exact ⟨{}, rfl, rfl, rfl, rfl⟩
        · refine ⟨_, rfl, ?_⟩
          split <;> simp
  | storeMatrixTile => simp [HStmt.hasStoreMatrixTile] at hNS
  | _ =>
      simp only [HStmt.asyncLeafOk, HStmt.isPrivLeaf, Bool.and_eq_true, Bool.not_eq_eq_eq_not,
        Bool.not_true, Bool.true_and, Bool.false_and, Bool.false_eq_true]
        at hOk
      all_goals
        obtain ⟨hB, hC⟩ := hOk
        exact leafTraced_of hU hNS _ (fun _ => {}) hB hC
          (fun ins hP => by simp only [Bool.and_eq_true] at hP; exact hP.1)
          (fun ins hP S _ => fpOk_private ins S (by
            simp only [Bool.and_eq_true, Bool.not_eq_eq_eq_not, Bool.not_true] at hP
            exact hP.2))
          (fun tags htags => hPriv rfl (fun x hx => by
            rcases htags x hx with h | ⟨_, _, h⟩ <;> exact h))

/-- Every leaf other than `storeMatrixTile` whose lowered code passes `asyncLeafOk` is traced. -/
theorem asyncLeaf_traced {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites)
    (ctx : AsyncCtx hk NW hs) {s : HStmt} (li : List (Nat × Nat)) (live : Bool)
    (hNS : s.hasStoreMatrixTile = false)
    (hOk : s.asyncLeafOk hk NW hs li live = true)
    (hOps : ∀ x ∈ s.smemOps, x ∈ hk.body.smemOps)
    (hSel : s.smemWaveSelOk NW = true) :
    LeafTraced hk NW hs env li live s :=
  asyncLeaf_traced_aux env ctx li live hNS hOk hOps hSel
    (fun hs' _ h => TagSpec.privLeaf hs' h) (fun h => TagSpec.stageToSmem h)
    (fun h => TagSpec.loadFromSmem h) (fun h => TagSpec.loadMatrixTile h)

end OpLean.High
