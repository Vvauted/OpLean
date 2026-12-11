/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.LaneAsyncDefs
public import OpLean.High.InflightGeneric

/-!
# Cross-Wave Data-Race Freedom of Multi-Wave Scalar & Butterfly-Reduction Kernels
(`OpLean.High.LaneAsync`)

Proves cross-wave data-race freedom (`DrfAlongLockstep`) along the lock-step trace of every lowered
multi-wave scalar and LDS-butterfly-reduction `StrongIR` kernel (`hk.laneAsyncCheck NW = true`)
under `LaneWindowsSeparated`:

1. **`SInv` preservation & `TraceTaggedS` algebra**: base registers (`s2..s35`, `v0`) are preserved
   across private computations, loop headers/latches, HBM loads/stores, and LDS butterfly stages.
2. **Leaf & structural trace tagging (`HStmt.scalarWg_traced`)**: every `HStmt` passing `HStmt.wfRef`
   produces a `TraceTaggedS` tag list that preserves `ph ≠ .readLds` through `sTagsOk`.
   In particular, `emitButterflyReduce` maintains `v1 = 4 * (32 * w + l)` across all stages and
   alternates `[ldsR] barrier [ldsOwnW] barrier` in `.clean` epochs without needing any dynamic
   address bound on the cross-wave XOR partner `ds_read`.
3. **Epoch compatibility & DRF (`TraceTaggedS.drf`, `lowerHKernelRaw_scalar_trace_drf`)**:
   `sTagsOk .clean tags = some _` forbids mixing `ldsOwnW` and `ldsR` in one barrier-free epoch;
   `ldsOwnW` lanes are disjoint across waves; and `LaneWindowsSeparated` + `hBound` prevent HBM
   write-read / write-write collisions across waves.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. `SInv` Preservation & `TraceTaggedS` Basics
-- ===========================================================================

private def OpKeepsBase (o : WaveOp 32) : Prop :=
  (∃ ins, o = instrOp ins ∧ instrKeepsBase ins = true) ∨
  (∃ b, o = privOp (privSetScc b)) ∨
  (∃ it, o = privOp (privBumpIter it) ∧ loopCtrOk it = true)

omit [OpLean.Lang.HwFp] in
private theorem instrKeepsBase_sgpr {ins : Cdna3Instr} (h : instrKeepsBase ins = true)
    {s : Nat} (h1 : 2 ≤ s) (h2 : s < 36) : instrWritesSgpr ins s = false := by
  simp only [instrKeepsBase, Bool.and_eq_true, List.all_eq_true] at h
  have := h.1 (s - 2) (List.mem_range.mpr (by omega))
  rw [show 2 + (s - 2) = s by omega] at this
  simpa using this

omit [OpLean.Lang.HwFp] in
private theorem instrKeepsBase_vgpr0 {ins : Cdna3Instr} (h : instrKeepsBase ins = true) :
    instrWritesVgpr ins 0 = false := by
  simp only [instrKeepsBase, Bool.and_eq_true] at h
  simpa using h.2

private theorem opKeepsBase_pres_sgpr {o : WaveOp 32} (h : OpKeepsBase o) {s : Nat}
    (h1 : 2 ≤ s) (h2 : s < 36) (c : BitVec 32) : o.Pres (fun p => p.sgprs s = c) := by
  rcases h with ⟨ins, rfl, hk⟩ | ⟨b, rfl⟩ | ⟨it, rfl, hit⟩
  · exact instrOp_pres_sgpr ins s c (instrKeepsBase_sgpr hk h1 h2)
  · exact privOp_setScc_pres_sgpr b s c
  · refine privOp_bumpIter_pres_sgpr it s c ?_
    simp only [loopCtrOk, decide_eq_true_eq] at hit
    omega

private theorem opKeepsBase_pres_vgpr0 {o : WaveOp 32} (h : OpKeepsBase o)
    (l : Fin 32) (c : BitVec 32) : o.Pres (fun p => p.vgprs l 0 = c) := by
  rcases h with ⟨ins, rfl, hk⟩ | ⟨b, rfl⟩ | ⟨it, rfl, _⟩
  · exact instrOp_pres_vgpr ins l 0 c (instrKeepsBase_vgpr0 hk)
  · exact privOp_setScc_pres_vgpr b l 0 c
  · exact privOp_bumpIter_pres_vgpr it l 0 c

omit [OpLean.Lang.HwFp] in
theorem SInv.setScc {hk : HKernel} {NW : Nat} {ptrs : Nat → BitVec 64}
    {u32s : Nat → BitVec 32} {wgX : Nat} {st : BvWorkgroupState NW 32}
    (h : SInv hk NW ptrs u32s wgX st) (b : Bool) :
    SInv hk NW ptrs u32s wgX (setAllWavesScc st b) :=
  ⟨h.wgX_eq, h.ptrs_eq, h.u32s_eq, h.lane_eq⟩

omit [OpLean.Lang.HwFp] in
theorem SInv.bump {hk : HKernel} {NW : Nat} {ptrs : Nat → BitVec 64}
    {u32s : Nat → BitVec 32} {wgX : Nat} {st : BvWorkgroupState NW 32}
    (hU : hk.u32Params.length ≤ 16) {it : Nat} (hit : 36 ≤ it)
    (h : SInv hk NW ptrs u32s wgX st) :
    SInv hk NW ptrs u32s wgX (bumpAllWavesIter st it) where
  wgX_eq w := by
    show bvSetIdx (st.waves w).sgprs it _ 2 = _
    rw [bvSetIdx_of_ne _ _ (by omega)]; exact h.wgX_eq w
  ptrs_eq w idx hidx := by
    show bvAddr64 (bvSetIdx (st.waves w).sgprs it _ (physPtrSaddr idx))
      (bvSetIdx (st.waves w).sgprs it _ (physPtrSaddr idx + 1)) = _
    rw [bvSetIdx_of_ne _ _ (by unfold physPtrSaddr; omega),
      bvSetIdx_of_ne _ _ (by unfold physPtrSaddr; omega)]
    exact h.ptrs_eq w idx hidx
  u32s_eq w j hj := by
    show bvSetIdx (st.waves w).sgprs it _ (20 + j) = _
    rw [bvSetIdx_of_ne _ _ (by omega)]; exact h.u32s_eq w j hj
  lane_eq := h.lane_eq

private theorem SInv.lockRun_of_ops {hk : HKernel} {NW : Nat} {ptrs : Nat → BitVec 64}
    {u32s : Nat → BitVec 32} {wgX : Nat} (hU : hk.u32Params.length ≤ 16)
    (tr : MProg 32) (h : ∀ o : WaveOp 32, MItem.op o ∈ tr → OpKeepsBase o)
    {st : BvWorkgroupState NW 32} (hm : SInv hk NW ptrs u32s wgX st) :
    SInv hk NW ptrs u32s wgX (MProg.lockRun tr st) := by
  have hS : ∀ (w : Fin NW) (s : Nat), 2 ≤ s → s < 36 →
      ((MProg.lockRun tr st).waves w).sgprs s = (st.waves w).sgprs s :=
    fun w s h1 h2 => MProg.lockRun_pres tr (fun p => p.sgprs s = (st.waves w).sgprs s)
      (fun o ho => opKeepsBase_pres_sgpr (h o ho) h1 h2 _) st w rfl
  have hV0 : ∀ (w : Fin NW) (l : Fin 32),
      ((MProg.lockRun tr st).waves w).vgprs l 0 = (st.waves w).vgprs l 0 :=
    fun w l => MProg.lockRun_pres tr (fun p => p.vgprs l 0 = (st.waves w).vgprs l 0)
      (fun o ho => opKeepsBase_pres_vgpr0 (h o ho) l _) st w rfl
  refine ⟨fun w => ?_, fun w idx hidx => ?_, fun w j hj => ?_, fun w l => ?_⟩
  · rw [hS w 2 (by decide) (by decide)]; exact hm.wgX_eq w
  · rw [hS w (physPtrSaddr idx) (by unfold physPtrSaddr; omega) (by unfold physPtrSaddr; omega),
      hS w (physPtrSaddr idx + 1) (by unfold physPtrSaddr; omega) (by unfold physPtrSaddr; omega)]
    exact hm.ptrs_eq w idx hidx
  · rw [hS w (20 + j) (by omega) (by omega)]; exact hm.u32s_eq w j hj
  · rw [hV0 w l]; exact hm.lane_eq w l

theorem SInv.lockRun_of_checkAll {hk : HKernel} {NW : Nat} {ptrs : Nat → BitVec 64}
    {u32s : Nat → BitVec 32} {wgX : Nat} {g : GStmt} {st : BvWorkgroupState NW 32}
    {tr : MProg 32} (hU : hk.u32Params.length ≤ 16) (hT : GTrace g st tr)
    (hC : g.checkAll instrKeepsBase loopCtrOk = true)
    (hm : SInv hk NW ptrs u32s wgX st) :
    SInv hk NW ptrs u32s wgX (MProg.lockRun tr st) :=
  SInv.lockRun_of_ops hU tr (fun o ho => hT.ops_checkAll hC o ho) hm

omit [OpLean.Lang.HwFp] in
theorem TraceTaggedS.single {hk : HKernel} {NW : Nat} {ptrs : Nat → BitVec 64} {wgX : Nat}
    {o : WaveOp 32} {τ : STag} {st : BvWorkgroupState NW 32}
    (h : τ.FpOk hk NW ptrs wgX o st) :
    TraceTaggedS hk NW ptrs wgX [MItem.op o] st [STagItem.op τ] :=
  .op h .nil

omit [OpLean.Lang.HwFp] in
theorem TraceTaggedS.barrier_single {hk : HKernel} {NW : Nat} {ptrs : Nat → BitVec 64}
    {wgX : Nat} {st : BvWorkgroupState NW 32} :
    TraceTaggedS hk NW ptrs wgX [MItem.barrier] st [STagItem.barrier] :=
  .barrier .nil

omit [OpLean.Lang.HwFp] in
theorem TraceTaggedS.append {hk : HKernel} {NW : Nat} {ptrs : Nat → BitVec 64} {wgX : Nat}
    {tr₁ tr₂ : MProg 32} {st : BvWorkgroupState NW 32} {tags₁ tags₂ : List STagItem}
    (h₁ : TraceTaggedS hk NW ptrs wgX tr₁ st tags₁)
    (h₂ : TraceTaggedS hk NW ptrs wgX tr₂ (MProg.lockRun tr₁ st) tags₂) :
    TraceTaggedS hk NW ptrs wgX (tr₁ ++ tr₂) st (tags₁ ++ tags₂) := by
  revert h₂
  induction h₁ with
  | nil => intro h₂; exact h₂
  | barrier _ ih => intro h₂; exact .barrier (ih h₂)
  | op hok _ ih =>
      intro h₂
      rw [MProg.lockRun_cons] at h₂
      exact .op hok (ih h₂)

omit [OpLean.Lang.HwFp] in
theorem TraceTaggedS.of_emptyFp {hk : HKernel} {NW : Nat} {ptrs : Nat → BitVec 64} {wgX : Nat}
    (tr : MProg 32) (st : BvWorkgroupState NW 32)
    (h : ∀ o : WaveOp 32, MItem.op o ∈ tr → ∀ p, o.fp p = MemFp.empty) :
    TraceTaggedS hk NW ptrs wgX tr st
      (tr.map (fun x => match x with | .barrier => STagItem.barrier | .op _ => STagItem.op .priv)) := by
  induction tr generalizing st with
  | nil => exact .nil
  | cons x tr ih =>
      cases x with
      | barrier => exact .barrier (ih st (fun o ho p => h o (List.mem_cons_of_mem _ ho) p))
      | op o =>
          exact .op (fun w => h o List.mem_cons_self _)
            (ih _ (fun o' ho p => h o' (List.mem_cons_of_mem _ ho) p))

omit [OpLean.Lang.HwFp] in
theorem TraceTaggedS.getElem?_op {hk : HKernel} {NW : Nat} {ptrs : Nat → BitVec 64} {wgX : Nat}
    {tr : MProg 32} {st : BvWorkgroupState NW 32} {tags : List STagItem}
    (h : TraceTaggedS hk NW ptrs wgX tr st tags) {k : Nat} {o : WaveOp 32}
    (hk' : tr[k]? = some (MItem.op o)) :
    ∃ τ, tags[k]? = some (STagItem.op τ) ∧ τ.FpOk hk NW ptrs wgX o (MProg.lockAt tr st k) := by
  induction h generalizing k with
  | nil => simp at hk'
  | barrier _ ih =>
      cases k with
      | zero => simp at hk'
      | succ k =>
          obtain ⟨τ, h1, h2⟩ := ih (k := k) (by simpa using hk')
          exact ⟨τ, by simpa using h1, h2⟩
  | op hok _ ih =>
      cases k with
      | zero =>
          simp at hk'
          subst hk'
          exact ⟨_, by simp, hok⟩
      | succ k =>
          obtain ⟨τ, h1, h2⟩ := ih (k := k) (by simpa using hk')
          refine ⟨τ, by simpa using h1, ?_⟩
          unfold MProg.lockAt
          rw [List.take_succ_cons, MProg.lockRun_cons]
          exact h2

omit [OpLean.Lang.HwFp] in
theorem TraceTaggedS.getElem?_barrier_iff {hk : HKernel} {NW : Nat} {ptrs : Nat → BitVec 64}
    {wgX : Nat} {tr : MProg 32} {st : BvWorkgroupState NW 32} {tags : List STagItem}
    (h : TraceTaggedS hk NW ptrs wgX tr st tags) (k : Nat) :
    tr[k]? = some MItem.barrier ↔ tags[k]? = some STagItem.barrier := by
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

omit [OpLean.Lang.HwFp] in
theorem sTagsOk_append {ph₁ ph₂ ph₃ : SPhase} {xs ys : List STagItem}
    (h₁ : sTagsOk ph₁ xs = some ph₂) (h₂ : sTagsOk ph₂ ys = some ph₃) :
    sTagsOk ph₁ (xs ++ ys) = some ph₃ := by
  induction xs generalizing ph₁ with
  | nil =>
      simp only [sTagsOk, Option.some.injEq] at h₁
      subst h₁
      exact h₂
  | cons x xs ih =>
      simp only [List.cons_append, sTagsOk] at h₁ ⊢
      cases hs : sStepItem ph₁ x with
      | none => rw [hs] at h₁; cases h₁
      | some ph' =>
          rw [hs] at h₁
          exact ih h₁

omit [OpLean.Lang.HwFp] in
private theorem sTagsOk_map_priv {tr : MProg 32} (hNoBar : MItem.barrier ∉ tr) (ph : SPhase) :
    sTagsOk ph
      (tr.map (fun x => match x with | .barrier => STagItem.barrier | .op _ => STagItem.op .priv)) =
      some ph := by
  induction tr with
  | nil => rfl
  | cons x xs ih =>
      cases x with
      | barrier => exact absurd List.mem_cons_self hNoBar
      | op o =>
          simp only [List.map_cons, sTagsOk, sStepItem, sStepTag]
          exact ih (fun h => hNoBar (List.mem_cons_of_mem _ h))

private theorem gtrace_noBarrier {NW W : Nat} {g : GStmt} {st : BvWorkgroupState NW W}
    {tr : MProg W} (h : GTrace g st tr) (hb : g.hasBarrier = false) : MItem.barrier ∉ tr := by
  induction h <;> simp_all [GStmt.hasBarrier]

/-- Master helper for barrier-free, memory-free sub-statements keeping base registers. -/
private theorem privStmt_traced {hk : HKernel} {NW : Nat} {ptrs : Nat → BitVec 64}
    {u32s : Nat → BitVec 32} {wgX : Nat} (hU : hk.u32Params.length ≤ 16)
    {g : GStmt} {st : BvWorkgroupState NW 32} {tr : MProg 32}
    (hT : GTrace g st tr) (hNoBar : g.hasBarrier = false)
    (hKeep : g.checkAll instrKeepsBase loopCtrOk = true)
    (hNoMem : g.checkAll (fun ins => !instrTouchesMem ins) (fun _ => true) = true)
    (hm : SInv hk NW ptrs u32s wgX st) :
    ∃ tags : List STagItem,
      TraceTaggedS hk NW ptrs wgX tr st tags ∧
      (∀ ph, sTagsOk ph tags = some ph) ∧
      SInv hk NW ptrs u32s wgX (MProg.lockRun tr st) :=
  ⟨_, TraceTaggedS.of_emptyFp tr st (hT.ops_fp_empty hNoMem),
    sTagsOk_map_priv (gtrace_noBarrier hT hNoBar),
    SInv.lockRun_of_checkAll hU hT hKeep hm⟩

-- ===========================================================================
-- 2. Leaf Lemmas: `emitGlobalTileAddr`, `loadTile`, `storeTile`, `tileMap`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
private theorem tensorByteShift_b32_eq_two {tensors : List TensorLayout} {tid : Nat}
    (hAll : tensors.all (fun t => t.elemBytes == 4) = true) (hTid : tid < tensors.length) :
    tensorByteShift tensors tid .b32 = 2 := by
  unfold tensorByteShift
  have hmem : tensors[tid] ∈ tensors := List.getElem_mem hTid
  have heb4 : tensors[tid].elemBytes = 4 := by
    simpa [beq_iff_eq] using (List.all_eq_true.mp hAll tensors[tid] hmem)
  rw [List.getElem?_eq_getElem hTid]
  simp [heb4, TensorLayout.elemShift]

omit [OpLean.Lang.HwFp] in
private theorem nat_and_31_lt16 {n : Nat} (hn : n < 16) : n &&& 31 = n := by
  have hfin : ∀ k : Fin 16, k.val &&& 31 = k.val := by decide
  exact hfin ⟨n, hn⟩

omit [OpLean.Lang.HwFp] in
private theorem wfForRefinement_u32Len {hk : HKernel} {NW W : Nat}
    (hwf : hk.wfForRefinement NW W = true) : hk.u32Params.length ≤ 16 := by
  simp only [HKernel.wfForRefinement, Bool.and_eq_true, decide_eq_true_eq] at hwf
  exact hwf.1.1.1.1.1.1.1.1.1.2

omit [OpLean.Lang.HwFp] in
@[local simp] private theorem checkAll_letScalar_movk (P : Cdna3Instr → Bool) (Pit : Nat → Bool)
    (dst imm a b : Nat) :
    (GStmt.letScalar dst (.movk imm) a b).checkAll P Pit = P (.sMovkI32 dst imm) := rfl

omit [OpLean.Lang.HwFp] in
@[local simp] private theorem checkAll_letScalar_shl (P : Cdna3Instr → Bool) (Pit : Nat → Bool)
    (dst sh a b : Nat) :
    (GStmt.letScalar dst (.shl sh) a b).checkAll P Pit = P (.sLshlB32 dst a sh) := rfl

omit [OpLean.Lang.HwFp] in
@[local simp] private theorem checkAll_valuOp (P : Cdna3Instr → Bool) (Pit : Nat → Bool)
    (dst : GRegSpan) (op : GValuOp) (srcs : List GValuSrc) (fl : Nat) :
    (GStmt.valuOp dst op srcs fl).checkAll P Pit = P (.vAluOp op dst srcs) := rfl

omit [OpLean.Lang.HwFp] in
@[local simp] private theorem checkAll_valu (P : Cdna3Instr → Bool) (Pit : Nat → Bool)
    (dst : GRegSpan) (op : GValuOp) (srcs : List GRegSpan) (fl : Nat) :
    (GStmt.valu dst op srcs fl).checkAll P Pit = P (.vAlu op dst srcs) := rfl

omit [OpLean.Lang.HwFp] in
@[local simp] private theorem checkAll_ldsRead (P : Cdna3Instr → Bool) (Pit : Nat → Bool)
    (dst : GRegSpan) (addr off : Nat) (w : GWidth) (sw : GSwizzle) (rep : Nat) :
    (GStmt.ldsRead dst addr off w sw rep).checkAll P Pit = P (.dsRead w dst addr off) := rfl

omit [OpLean.Lang.HwFp] in
@[local simp] private theorem checkAll_ldsWrite (P : Cdna3Instr → Bool) (Pit : Nat → Bool)
    (addr : Nat) (src : GRegSpan) (off : Nat) (w : GWidth) (sw : GSwizzle) (rep : Nat) :
    (GStmt.ldsWrite addr src off w sw rep).checkAll P Pit = P (.dsWrite w addr src off) := rfl

omit [OpLean.Lang.HwFp] in
@[local simp] private theorem checkAll_globalLoad (P : Cdna3Instr → Bool) (Pit : Nat → Bool)
    (dst : GRegSpan) (va sa off : Nat) (w : GWidth) (tx el : Nat) :
    (GStmt.globalLoad dst va sa off w tx el).checkAll P Pit = P (.globalLoad w dst va sa off) := rfl

omit [OpLean.Lang.HwFp] in
@[local simp] private theorem checkAll_globalStore (P : Cdna3Instr → Bool) (Pit : Nat → Bool)
    (src : GRegSpan) (va sa off : Nat) (w : GWidth) (tx el : Nat) :
    (GStmt.globalStore src va sa off w tx el).checkAll P Pit = P (.globalStore w src va sa off) := rfl

omit [OpLean.Lang.HwFp] in
@[local simp] private theorem spanWritesReg_sgpr_v (base cnt r : Nat) :
    spanWritesReg .sgpr (GRegSpan.v base cnt) cnt r = false := rfl

omit [OpLean.Lang.HwFp] in
private theorem spanWritesReg_vgpr_lt (base cnt r : Nat) (h : r < base) :
    spanWritesReg .vgpr (GRegSpan.v base cnt) cnt r = false := by
  unfold spanWritesReg GRegSpan.v
  have h1 : decide (base ≤ r) = false := decide_eq_false (by omega)
  simp [h1]

omit [OpLean.Lang.HwFp] in
private theorem instrKeepsBase_vAlu_ge8 (op : GValuOp) (r : Nat) (hr : 8 ≤ r)
    (srcs : List GRegSpan) : instrKeepsBase (.vAlu op (GRegSpan.v r 1) srcs) = true := by
  have hv0 : spanWritesReg .vgpr (GRegSpan.v r 1) 1 0 = false :=
    spanWritesReg_vgpr_lt r 1 0 (by omega)
  simp [instrKeepsBase, instrWritesSgpr, instrWritesVgpr, hv0]

omit [OpLean.Lang.HwFp] in
private theorem instrKeepsBase_vAluOp_ge1 (op : GValuOp) (r : Nat) (hr : 1 ≤ r)
    (srcs : List GValuSrc) : instrKeepsBase (.vAluOp op (GRegSpan.v r 1) srcs) = true := by
  have hv0 : spanWritesReg .vgpr (GRegSpan.v r 1) 1 0 = false :=
    spanWritesReg_vgpr_lt r 1 0 (by omega)
  simp [instrKeepsBase, instrWritesSgpr, instrWritesVgpr, hv0]

omit [OpLean.Lang.HwFp] in
private theorem instrKeepsBase_sDst_ge36_movk (dst : Nat) (hd : 36 ≤ dst) (imm : Nat) :
    instrKeepsBase (.sMovkI32 dst imm) = true := by
  simp only [instrKeepsBase, Bool.and_eq_true, List.all_eq_true, List.mem_range,
    instrWritesSgpr, instrWritesVgpr, Bool.not_eq_true']
  exact ⟨fun _ _ => beq_false_of_ne (by omega), trivial⟩

omit [OpLean.Lang.HwFp] in
private theorem instrKeepsBase_sDst_ge36_lshl (dst : Nat) (hd : 36 ≤ dst) (src sh : Nat) :
    instrKeepsBase (.sLshlB32 dst src sh) = true := by
  simp only [instrKeepsBase, Bool.and_eq_true, List.all_eq_true, List.mem_range,
    instrWritesSgpr, instrWritesVgpr, Bool.not_eq_true']
  exact ⟨fun _ _ => beq_false_of_ne (by omega), trivial⟩

private theorem emitGlobalTileAddr_traced {hk : HKernel} {NW : Nat}
    {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32} {wgX : Nat}
    (hwf : hk.wfForRefinement NW 32 = true)
    (tid : Nat) (hTid : tid < hk.tensors.length)
    (hBound : 4 * (wgX * (NW * 32) + NW * 32) < 2 ^ 32)
    {st : BvWorkgroupState NW 32} {tr : MProg 32}
    (hm : SInv hk NW ptrs u32s wgX st)
    (hT : GTrace (emitGlobalTileAddr hk.tensors hk.ctaThreads tid .b32 []) st tr) :
    ∃ tags : List STagItem,
      TraceTaggedS hk NW ptrs wgX tr st tags ∧
      (∀ ph, sTagsOk ph tags = some ph) ∧
      SInv hk NW ptrs u32s wgX (MProg.lockRun tr st) ∧
      (∀ w : Fin NW, ∀ l : Fin 32,
        (((MProg.lockRun tr st).waves w).vgprs l 2).zeroExtend 64 =
          BitVec.ofNat 64 (4 * (wgX * (NW * 32) + (w.val * 32 + l.val)))) := by
  have hwf' := hwf
  simp only [HKernel.wfForRefinement, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hwf'
  rcases hwf' with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, hNWpos⟩, _⟩, hU32Len⟩, _⟩, hCtaEq⟩, hPow2⟩, hStgEq⟩, hElem4⟩, hStgLt⟩, _⟩, _⟩, _⟩
  have hPow2Cta : isPow2Bool hk.ctaThreads = true := by rw [hCtaEq]; exact hPow2
  have hCtaNe1 : (hk.ctaThreads == 1) = false := by
    apply beq_false_of_ne; omega
  have hsh : tensorByteShift hk.tensors tid .b32 = 2 := tensorByteShift_b32_eq_two hElem4 hTid
  have hStgLt16 : Nat.log2 hk.ctaThreads < 16 := by rw [hCtaEq]; omega
  have hAnd : Nat.log2 hk.ctaThreads &&& 31 = Nat.log2 hk.ctaThreads := nat_and_31_lt16 hStgLt16
  have hStgEqCta : hk.ctaThreads = 2 ^ Nat.log2 hk.ctaThreads := by rw [hCtaEq]; exact hStgEq
  have hShl : (isPow2Bool hk.ctaThreads && decide (Nat.log2 hk.ctaThreads < 32)) = true := by
    simp only [hPow2Cta, Bool.true_and, decide_eq_true_eq]; omega
  -- Check private + base-preserving properties on the whole address calculation
  have hNoBar : (emitGlobalTileAddr hk.tensors hk.ctaThreads tid .b32 []).hasBarrier = false := by
    simp [emitGlobalTileAddr, emitLoopOffsets, emitScalarMulConst, hCtaNe1, hShl, hsh,
      GStmt.hasBarrier]
  have hKeep : (emitGlobalTileAddr hk.tensors hk.ctaThreads tid .b32 []).checkAll
      instrKeepsBase loopCtrOk = true := by
    simp [emitGlobalTileAddr, emitLoopOffsets, emitScalarMulConst, hCtaNe1, hShl, hsh,
      instrKeepsBase_sDst_ge36_lshl 36 (by decide),
      instrKeepsBase_vAluOp_ge1 _ 4 (by decide), instrKeepsBase_vAluOp_ge1 _ 2 (by decide)]
  have hNoMem : (emitGlobalTileAddr hk.tensors hk.ctaThreads tid .b32 []).checkAll
      (fun ins => !instrTouchesMem ins) (fun _ => true) = true := by
    simp [emitGlobalTileAddr, emitLoopOffsets, emitScalarMulConst, hCtaNe1, hShl, hsh,
      instrTouchesMem]
  obtain ⟨tags, hTT, hPh, hmF⟩ := privStmt_traced hU32Len hT hNoBar hKeep hNoMem hm
  refine ⟨tags, hTT, hPh, hmF, ?_⟩
  -- Unpack the 3 instructions of `emitGlobalTileAddr` to read off `v2`
  unfold emitGlobalTileAddr emitLoopOffsets emitScalarMulConst at hT
  simp only [hCtaNe1, Bool.false_eq_true, ↓reduceIte, hShl, hsh,
    show ((2 : Nat) == 0) = false by decide] at hT
  obtain ⟨tr₁, trRest₁, h₁, hRest₁, rfl⟩ := GTrace.seq_iff.1 hT
  obtain ⟨tr₂, trRest₂, h₂, hRest₂, rfl⟩ := GTrace.seq_iff.1 hRest₁
  obtain ⟨tr₃, tr₄, h₃, h₄, rfl⟩ := GTrace.seq_iff.1 hRest₂
  obtain rfl := h₁.atomic_inv rfl (by intro h; cases h) rfl
  obtain rfl := GTrace.skip_iff.1 h₂
  obtain rfl := h₃.atomic_inv rfl (by intro h; cases h) rfl
  obtain rfl := h₄.atomic_inv rfl (by intro h; cases h) rfl
  intro w l
  rw [MProg.lockRun_append, MProg.lockRun_append, MProg.lockRun_nil, MProg.lockRun_append]
  set st₁ := MProg.lockRun [MItem.op (instrOp (.sLshlB32 36 2 (Nat.log2 hk.ctaThreads)))] st
  have hs36 : (st₁.waves w).sgprs 36 = BitVec.ofNat 32 (wgX * (NW * 32)) := by
    dsimp only [st₁]
    rw [MProg.lockRun_instrOp_private _ rfl]
    simp only [privOfWaveState, waveView, execBvInstr, bvSetIdx_same, hm.wgX_eq w]
    rw [hAnd, bv32_ofNat_shl, ← hStgEqCta, hCtaEq]
  have hv0_1 : (st₁.waves w).vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val) := by
    dsimp only [st₁]
    rw [MProg.lockRun_instrOp_private _ rfl]
    simpa [privOfWaveState, waveView, execBvInstr] using hm.lane_eq w l
  set st₂ := MProg.lockRun
    [MItem.op (instrOp (.vAluOp .add (GRegSpan.v 4 1) [.reg (GRegSpan.s 36 1), .reg (GRegSpan.v 0 1)]))] st₁
  have hv4 : (st₂.waves w).vgprs l 4 = BitVec.ofNat 32 (wgX * (NW * 32) + (w.val * 32 + l.val)) := by
    dsimp only [st₂]
    rw [MProg.lockRun_instrOp_private _ rfl]
    simp only [privOfWaveState, waveView, execBvInstr, bvWriteSpanDwords_vgpr1]
    simp [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, GRegSpan.s, GRegSpan.v,
      bvSetLaneReg_same, hs36, hv0_1, bv32_add_ofNat]
  rw [MProg.lockRun_instrOp_private _ rfl]
  have hwLt : w.val * 32 + l.val < NW * 32 := by omega
  have hlt : 4 * (wgX * (NW * 32) + (w.val * 32 + l.val)) < 2 ^ 32 := by omega
  have hv2 : ((execBvInstr (.vAluOp .shl (GRegSpan.v 2 1) [.imm 2, .reg (GRegSpan.v 4 1)])
      (waveView st₂ w)).vgprs l 2) =
      BitVec.ofNat 32 (wgX * (NW * 32) + (w.val * 32 + l.val)) <<< ((2#32).toNat % 32) := by
    simp only [waveView, execBvInstr, bvWriteSpanDwords_vgpr1]
    simp [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, GRegSpan.v,
      bvSetLaneReg_same, hv4]
  simp only [privOfWaveState]
  rw [hv2]
  exact bv32_shl2_toNat (wgX * (NW * 32) + (w.val * 32 + l.val)) hlt

-- ===========================================================================
-- 3. Leaf Lemma: `emitButterflyReduce`
-- ===========================================================================

private theorem butterflyLoopBody_traced {hk : HKernel} {NW : Nat}
    {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32} {wgX : Nat}
    (hU : hk.u32Params.length ≤ 16) (ctaThreads : Nat) (dst : TileReg) (hdst : dst.id < 40)
    (kind : HReduceKind) (flopsPerLane : Nat)
    {st : BvWorkgroupState NW 32} {tr : MProg 32}
    (hm : SInv hk NW ptrs u32s wgX st)
    (hv1 : ∀ w : Fin NW, ∀ l : Fin 32, ((st.waves w).vgprs l 1).toNat = 4 * (w.val * 32 + l.val))
    (hT : GTrace
      (.seq (.valuOp (GRegSpan.v 3 1) .xor [.reg (GRegSpan.s 78 1), .reg (GRegSpan.v 0 1)] 0)
      (.seq (.valuOp (GRegSpan.v 3 1) .shl [.imm 2, .reg (GRegSpan.v 3 1)] 0)
      (.seq (.ldsRead (GRegSpan.v 5 1) 3 0 .b32 (.linear ctaThreads) 0)
      (.seq (if kind.isFloat then
               .valuOp (physVec1 dst) .fma
                 [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v 6 1), .reg (physVec1 dst)] flopsPerLane
             else if kind == .fmax then .valuOp (physVec1 dst) .fmax [.reg (GRegSpan.v 5 1), .reg (physVec1 dst)] flopsPerLane else
               .valuOp (physVec1 dst) .add [.reg (GRegSpan.v 5 1), .reg (physVec1 dst)] flopsPerLane)
      (.seq .barrier
      (.seq (.ldsWrite 1 (physVec1 dst) 0 .b32 (.linear ctaThreads) 0)
      (.seq .barrier
            (.letScalar 78 (.shl 1) 78 0)))))))) st tr) :
    ∃ tags : List STagItem,
      TraceTaggedS hk NW ptrs wgX tr st tags ∧
      sTagsOk .clean tags = some .clean ∧
      SInv hk NW ptrs u32s wgX (MProg.lockRun tr st) ∧
      (∀ w : Fin NW, ∀ l : Fin 32,
        (((MProg.lockRun tr st).waves w).vgprs l 1).toNat = 4 * (w.val * 32 + l.val)) := by
  have hvDstEq : physVec1 dst = GRegSpan.v (8 + 4 * dst.id) 1 := by
    simp [physVec1, Nat.mod_eq_of_lt hdst, GRegSpan.v]
  obtain ⟨tr1, trR1, h1, hR1, rfl⟩ := GTrace.seq_iff.1 hT
  obtain ⟨tr2, trR2, h2, hR2, rfl⟩ := GTrace.seq_iff.1 hR1
  obtain ⟨tr3, trR3, h3, hR3, rfl⟩ := GTrace.seq_iff.1 hR2
  obtain ⟨tr4, trR4, h4, hR4, rfl⟩ := GTrace.seq_iff.1 hR3
  obtain ⟨tr5, trR5, h5, hR5, rfl⟩ := GTrace.seq_iff.1 hR4
  obtain ⟨tr6, trR6, h6, hR6, rfl⟩ := GTrace.seq_iff.1 hR5
  obtain ⟨tr7, tr8, h7, h8, rfl⟩ := GTrace.seq_iff.1 hR6
  -- 1. xor into v3
  obtain ⟨tg1, hTT1, hPh1, hm1⟩ := privStmt_traced hU h1 rfl
    (by simp [instrKeepsBase_vAluOp_ge1 _ 3 (by decide)])
    (by simp [instrTouchesMem]) hm
  have hv1_1 : ∀ w l, (((MProg.lockRun tr1 st).waves w).vgprs l 1).toNat = 4 * (w.val * 32 + l.val) := by
    intro w l
    rw [h1.lockRun_vgpr_frame 1 (by simp [instrWritesVgpr, spanWritesReg, GRegSpan.v])]
    exact hv1 w l
  -- 2. shl into v3
  obtain ⟨tg2, hTT2, hPh2, hm2⟩ := privStmt_traced hU h2 rfl
    (by simp [instrKeepsBase_vAluOp_ge1 _ 3 (by decide)])
    (by simp [instrTouchesMem]) hm1
  have hv1_2 : ∀ w l, (((MProg.lockRun tr2 (MProg.lockRun tr1 st)).waves w).vgprs l 1).toNat =
      4 * (w.val * 32 + l.val) := by
    intro w l
    rw [h2.lockRun_vgpr_frame 1 (by simp [instrWritesVgpr, spanWritesReg, GRegSpan.v])]
    exact hv1_1 w l
  -- 3. ds_read into v5 (`ldsR`)
  obtain rfl := h3.atomic_inv rfl (by intro h; cases h) rfl
  set st2 := MProg.lockRun tr2 (MProg.lockRun tr1 st)
  have hTT3 : TraceTaggedS hk NW ptrs wgX [MItem.op (instrOp (.dsRead .b32 (GRegSpan.v 5 1) 3 0))]
      st2 [STagItem.op .ldsR] :=
    TraceTaggedS.single fun _ => ⟨fun _ h => h, fun _ h => h, fun _ h => h⟩
  set st3 := MProg.lockRun [MItem.op (instrOp (.dsRead .b32 (GRegSpan.v 5 1) 3 0))] st2
  have hm3 : SInv hk NW ptrs u32s wgX st3 :=
    SInv.lockRun_of_checkAll hU h3
      (by simp [instrKeepsBase, instrWritesSgpr, instrWritesVgpr,
        spanWritesReg, GRegSpan.v, GWidth.dwords]) hm2
  have hv1_3 : ∀ w l, ((st3.waves w).vgprs l 1).toNat = 4 * (w.val * 32 + l.val) := by
    intro w l
    rw [h3.lockRun_vgpr_frame 1
      (by simp [instrWritesVgpr, spanWritesReg, GRegSpan.v, GWidth.dwords])]
    exact hv1_2 w l
  -- 4. combineOp into vDst (`priv`)
  have hCombNoBar : (if kind.isFloat then
      GStmt.valuOp (physVec1 dst) .fma
        [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v 6 1), .reg (physVec1 dst)] flopsPerLane
    else if kind == .fmax then .valuOp (physVec1 dst) .fmax [.reg (GRegSpan.v 5 1), .reg (physVec1 dst)] flopsPerLane else
      .valuOp (physVec1 dst) .add [.reg (GRegSpan.v 5 1), .reg (physVec1 dst)] flopsPerLane).hasBarrier = false := by
    (repeat' split) <;> rfl
  have hCombKeep : (if kind.isFloat then
      GStmt.valuOp (physVec1 dst) .fma
        [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v 6 1), .reg (physVec1 dst)] flopsPerLane
    else if kind == .fmax then .valuOp (physVec1 dst) .fmax [.reg (GRegSpan.v 5 1), .reg (physVec1 dst)] flopsPerLane else
      .valuOp (physVec1 dst) .add [.reg (GRegSpan.v 5 1), .reg (physVec1 dst)] flopsPerLane).checkAll
        instrKeepsBase loopCtrOk = true := by
    rw [hvDstEq]
    (repeat' split) <;>
      simp [instrKeepsBase_vAluOp_ge1 _ (8 + 4 * dst.id) (by omega)]
  have hCombNoMem : (if kind.isFloat then
      GStmt.valuOp (physVec1 dst) .fma
        [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v 6 1), .reg (physVec1 dst)] flopsPerLane
    else if kind == .fmax then .valuOp (physVec1 dst) .fmax [.reg (GRegSpan.v 5 1), .reg (physVec1 dst)] flopsPerLane else
      .valuOp (physVec1 dst) .add [.reg (GRegSpan.v 5 1), .reg (physVec1 dst)] flopsPerLane).checkAll
        (fun ins => !instrTouchesMem ins) (fun _ => true) = true := by
    (repeat' split) <;> simp [instrTouchesMem]
  have hCombKeepV1 : (if kind.isFloat then
      GStmt.valuOp (physVec1 dst) .fma
        [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v 6 1), .reg (physVec1 dst)] flopsPerLane
    else if kind == .fmax then .valuOp (physVec1 dst) .fmax [.reg (GRegSpan.v 5 1), .reg (physVec1 dst)] flopsPerLane else
      .valuOp (physVec1 dst) .add [.reg (GRegSpan.v 5 1), .reg (physVec1 dst)] flopsPerLane).checkAll
        (fun ins => !instrWritesVgpr ins 1) (fun _ => true) = true := by
    rw [hvDstEq]
    have hv1f : spanWritesReg .vgpr (GRegSpan.v (8 + 4 * dst.id) 1) 1 1 = false :=
      spanWritesReg_vgpr_lt (8 + 4 * dst.id) 1 1 (by omega)
    (repeat' split) <;> simp [instrWritesVgpr, hv1f]
  obtain ⟨tg4, hTT4, hPh4, hm4⟩ := privStmt_traced hU h4 hCombNoBar hCombKeep hCombNoMem hm3
  set st4 := MProg.lockRun tr4 st3
  have hv1_4 : ∀ w l, ((st4.waves w).vgprs l 1).toNat = 4 * (w.val * 32 + l.val) := by
    intro w l; rw [h4.lockRun_vgpr_frame 1 hCombKeepV1]; exact hv1_3 w l
  -- 5. barrier
  obtain rfl := GTrace.barrier_iff.1 h5
  -- 6. ds_write through v1 (`ldsOwnW`)
  change GTrace _ st4 tr6 at h6
  have h6' := h6
  obtain rfl := h6.atomic_inv rfl (by intro h; cases h) rfl
  have hFp6 : STag.ldsOwnW.FpOk hk NW ptrs wgX (instrOp (.dsWrite .b32 1 (physVec1 dst) 0)) st4 := by
    intro w
    refine ⟨fun _ h => h, fun _ h => h, fun _ h => h, fun a ha => ?_⟩
    obtain ⟨l, d, hd, rfl⟩ := ha
    have hd0 : d = 0 := by simp [GWidth.dwords] at hd; omega
    subst hd0
    exact ⟨l, by rw [hv1_4 w l]; omega⟩
  have hTT6 : TraceTaggedS hk NW ptrs wgX [MItem.op (instrOp (.dsWrite .b32 1 (physVec1 dst) 0))]
      st4 [STagItem.op .ldsOwnW] :=
    TraceTaggedS.single hFp6
  set st6 := MProg.lockRun [MItem.op (instrOp (.dsWrite .b32 1 (physVec1 dst) 0))] st4
  have hm6 : SInv hk NW ptrs u32s wgX st6 :=
    SInv.lockRun_of_checkAll hU h6'
      (by simp [instrKeepsBase, instrWritesSgpr, instrWritesVgpr]) hm4
  have hv1_6 : ∀ w l, ((st6.waves w).vgprs l 1).toNat = 4 * (w.val * 32 + l.val) := by
    intro w l
    dsimp only [st6]
    rw [h6'.lockRun_vgpr_frame 1 (by simp [instrWritesVgpr])]
    exact hv1_4 w l
  -- 7. barrier
  obtain rfl := GTrace.barrier_iff.1 h7
  -- 8. letScalar 78 shl 1
  change GTrace _ st6 tr8 at h8
  obtain ⟨tg8, hTT8, hPh8, hm8⟩ := privStmt_traced hU h8 rfl
    (by simp [instrKeepsBase_sDst_ge36_lshl 78 (by decide)])
    (by simp [instrTouchesMem]) hm6
  have hv1_8 : ∀ w l, (((MProg.lockRun tr8 st6).waves w).vgprs l 1).toNat =
      4 * (w.val * 32 + l.val) := by
    intro w l
    rw [h8.lockRun_vgpr_frame 1 (by simp [instrWritesVgpr])]
    exact hv1_6 w l
  -- Assemble trace & tags
  refine ⟨tg1 ++ (tg2 ++ ([STagItem.op .ldsR] ++ (tg4 ++ ([STagItem.barrier] ++
      ([STagItem.op .ldsOwnW] ++ ([STagItem.barrier] ++ tg8)))))),
    ?_, ?_, ?_, ?_⟩
  · refine TraceTaggedS.append hTT1 ?_
    refine TraceTaggedS.append hTT2 ?_
    refine TraceTaggedS.append hTT3 ?_
    refine TraceTaggedS.append hTT4 ?_
    refine TraceTaggedS.append TraceTaggedS.barrier_single ?_
    rw [MProg.lockRun_barrier]
    refine TraceTaggedS.append hTT6 ?_
    refine TraceTaggedS.append TraceTaggedS.barrier_single ?_
    rw [MProg.lockRun_barrier]
    exact hTT8
  · refine sTagsOk_append (hPh1 .clean) ?_
    refine sTagsOk_append (hPh2 .clean) ?_
    refine sTagsOk_append (ph₂ := .readLds) rfl ?_
    refine sTagsOk_append (hPh4 .readLds) ?_
    refine sTagsOk_append (ph₂ := .clean) rfl ?_
    refine sTagsOk_append (ph₂ := .wroteLds) rfl ?_
    refine sTagsOk_append (ph₂ := .clean) rfl ?_
    exact hPh8 .clean
  · simp only [MProg.lockRun_append, MProg.lockRun_barrier]
    exact hm8
  · simp only [MProg.lockRun_append, MProg.lockRun_barrier]
    exact hv1_8

private theorem butterflyForRange_traced {hk : HKernel} {NW : Nat}
    {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32} {wgX : Nat}
    (hU : hk.u32Params.length ≤ 16) (ctaThreads stg : Nat) (dst : TileReg) (hdst : dst.id < 40)
    (kind : HReduceKind) (flopsPerLane : Nat) :
    let loopBody : GStmt :=
      .seq (.valuOp (GRegSpan.v 3 1) .xor [.reg (GRegSpan.s 78 1), .reg (GRegSpan.v 0 1)] 0)
      (.seq (.valuOp (GRegSpan.v 3 1) .shl [.imm 2, .reg (GRegSpan.v 3 1)] 0)
      (.seq (.ldsRead (GRegSpan.v 5 1) 3 0 .b32 (.linear ctaThreads) 0)
      (.seq (if kind.isFloat then
               .valuOp (physVec1 dst) .fma
                 [.reg (GRegSpan.v 5 1), .reg (GRegSpan.v 6 1), .reg (physVec1 dst)] flopsPerLane
             else if kind == .fmax then .valuOp (physVec1 dst) .fmax [.reg (GRegSpan.v 5 1), .reg (physVec1 dst)] flopsPerLane else
               .valuOp (physVec1 dst) .add [.reg (GRegSpan.v 5 1), .reg (physVec1 dst)] flopsPerLane)
      (.seq .barrier
      (.seq (.ldsWrite 1 (physVec1 dst) 0 .b32 (.linear ctaThreads) 0)
      (.seq .barrier
            (.letScalar 78 (.shl 1) 78 0)))))))
    ∀ (n : Nat) (st : BvWorkgroupState NW 32) (tr : MProg 32),
      tr.length ≤ n →
      SInv hk NW ptrs u32s wgX st →
      (∀ w : Fin NW, ∀ l : Fin 32, ((st.waves w).vgprs l 1).toNat = 4 * (w.val * 32 + l.val)) →
      GTrace (.forRange "lds_butterfly" 76 77 (.const stg) loopBody) st tr →
      ∃ tags : List STagItem,
        TraceTaggedS hk NW ptrs wgX tr st tags ∧
        sTagsOk .clean tags = some .clean ∧
        SInv hk NW ptrs u32s wgX (MProg.lockRun tr st) := by
  intro loopBody n
  induction n with
  | zero =>
      intro st tr hlen _ _ hT
      rcases GTrace.forRange_iff.1 hT with ⟨_, rfl⟩ | ⟨_, trB, trR, _, _, rfl⟩ <;> simp at hlen
  | succ n ih =>
      intro st tr hlen hm hv1 hT
      rcases GTrace.forRange_iff.1 hT with ⟨_, rfl⟩ | ⟨_, trB, trR, hB, hR, rfl⟩
      · refine ⟨[STagItem.op .priv], TraceTaggedS.single (fun _ => rfl), rfl, ?_⟩
        rw [MProg.lockRun_setScc]
        exact hm.setScc false
      · have hv1_scc : ∀ w l, (((setAllWavesScc st true).waves w).vgprs l 1).toNat =
            4 * (w.val * 32 + l.val) := hv1
        obtain ⟨tgB, hTTB, hPhB, hmB, hv1B⟩ :=
          butterflyLoopBody_traced hU ctaThreads dst hdst kind flopsPerLane
            (hm.setScc true) hv1_scc hB
        have hlenR : trR.length ≤ n := by simp at hlen; omega
        have hmBump : SInv hk NW ptrs u32s wgX
            (bumpAllWavesIter (MProg.lockRun trB (setAllWavesScc st true)) 76) :=
          hmB.bump hU (by decide)
        have hv1Bump : ∀ w l,
            (((bumpAllWavesIter (MProg.lockRun trB (setAllWavesScc st true)) 76).waves w).vgprs l 1).toNat =
            4 * (w.val * 32 + l.val) := hv1B
        obtain ⟨tgR, hTTR, hPhR, hmR⟩ := ih _ _ hlenR hmBump hv1Bump hR
        refine ⟨STagItem.op .priv :: (tgB ++ STagItem.op .priv :: tgR), ?_, ?_, ?_⟩
        · refine .op (fun _ => rfl) ?_
          rw [MProg.lockRun_setScc]
          refine TraceTaggedS.append hTTB ?_
          refine .op (fun _ => rfl) ?_
          rw [MProg.lockRun_bumpIter]
          exact hTTR
        · simp only [sTagsOk, sStepItem, sStepTag]
          refine sTagsOk_append hPhB ?_
          simp only [sTagsOk, sStepItem, sStepTag]
          exact hPhR
        · rw [MProg.lockRun_cons_setScc, MProg.lockRun_append, MProg.lockRun_cons_bumpIter]
          exact hmR

private theorem emitButterflyReduce_traced {hk : HKernel} {NW : Nat}
    {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32} {wgX : Nat}
    (hwf : hk.wfForRefinement NW 32 = true)
    (dst src : TileReg) (hdst : dst.id < 40) (_hsrc : src.id < 40)
    (kind : HReduceKind) (flopsPerLane stages : Nat)
    (hBound : 4 * (wgX * (NW * 32) + NW * 32) < 2 ^ 32)
    {st : BvWorkgroupState NW 32} {tr : MProg 32}
    (hm : SInv hk NW ptrs u32s wgX st)
    (hT : GTrace (emitButterflyReduce hk.ctaThreads dst src kind flopsPerLane stages) st tr) :
    ∃ tags : List STagItem,
      TraceTaggedS hk NW ptrs wgX tr st tags ∧
      (∀ ph, ph ≠ .readLds → sTagsOk ph tags = some .clean) ∧
      SInv hk NW ptrs u32s wgX (MProg.lockRun tr st) := by
  have hU : hk.u32Params.length ≤ 16 := wfForRefinement_u32Len hwf
  have hvDstEq : physVec1 dst = GRegSpan.v (8 + 4 * dst.id) 1 := by
    simp [physVec1, Nat.mod_eq_of_lt hdst, GRegSpan.v]
  unfold emitButterflyReduce at hT
  obtain ⟨tr1, trR1, h1, hR1, rfl⟩ := GTrace.seq_iff.1 hT
  obtain ⟨tr2, trR2, h2, hR2, rfl⟩ := GTrace.seq_iff.1 hR1
  obtain ⟨tr3, trR3, h3, hR3, rfl⟩ := GTrace.seq_iff.1 hR2
  obtain ⟨tr4, trR4, h4, hR4, rfl⟩ := GTrace.seq_iff.1 hR3
  obtain ⟨tr5, trR5, h5, hR5, rfl⟩ := GTrace.seq_iff.1 hR4
  obtain ⟨tr6, trR6, h6, hR6, rfl⟩ := GTrace.seq_iff.1 hR5
  obtain ⟨tr7, trR7, h7, hR7, rfl⟩ := GTrace.seq_iff.1 hR6
  obtain ⟨tr8, tr9, h8, h9, rfl⟩ := GTrace.seq_iff.1 hR7
  -- 1. copyInit
  have hCopyNoBar : (if dst.id == src.id then GStmt.skip
      else .valu (physVec1 dst) .mov [physVec1 src] 0).hasBarrier = false := by
    cases dst.id == src.id <;> rfl
  have hCopyKeep : (if dst.id == src.id then GStmt.skip
      else .valu (physVec1 dst) .mov [physVec1 src] 0).checkAll instrKeepsBase loopCtrOk = true := by
    rw [hvDstEq]
    cases dst.id == src.id <;>
      simp [instrKeepsBase_vAlu_ge8 _ (8 + 4 * dst.id) (by omega)]
  have hCopyNoMem : (if dst.id == src.id then GStmt.skip
      else .valu (physVec1 dst) .mov [physVec1 src] 0).checkAll
        (fun ins => !instrTouchesMem ins) (fun _ => true) = true := by
    cases dst.id == src.id <;> simp [instrTouchesMem]
  obtain ⟨tg1, hTT1, hPh1, hm1⟩ := privStmt_traced hU h1 hCopyNoBar hCopyKeep hCopyNoMem hm
  set st1 := MProg.lockRun tr1 st
  -- 2. ldsLaneAddr (`v1 := v0 << 2`)
  obtain ⟨tg2, hTT2, hPh2, hm2⟩ := privStmt_traced hU h2 rfl
    (by simp [instrKeepsBase_vAluOp_ge1 _ 1 (by decide)])
    (by simp [instrTouchesMem]) hm1
  set st2 := MProg.lockRun tr2 st1
  have hv1_2 : ∀ w : Fin NW, ∀ l : Fin 32, ((st2.waves w).vgprs l 1).toNat = 4 * (w.val * 32 + l.val) := by
    obtain rfl := h2.atomic_inv rfl (by intro h; cases h) rfl
    intro w l
    have hwLt : w.val * 32 + l.val < NW * 32 := by omega
    have hlt : 4 * (w.val * 32 + l.val) < 2 ^ 32 := by omega
    have hv1Eq : (st2.waves w).vgprs l 1 =
        BitVec.ofNat 32 (w.val * 32 + l.val) <<< ((2#32).toNat % 32) := by
      show ((MProg.lockRun [MItem.op (instrOp
        (.vAluOp .shl (GRegSpan.v 1 1) [.imm 2, .reg (GRegSpan.v 0 1)]))] st1).waves w).vgprs l 1 = _
      rw [MProg.lockRun_instrOp_private _ rfl]
      simp only [privOfWaveState, waveView, execBvInstr, bvWriteSpanDwords_vgpr1]
      simp [bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, GRegSpan.v,
        bvSetLaneReg_same, hm1.lane_eq w l]
    rw [hv1Eq]
    exact bv32_shl2_nat_toNat (w.val * 32 + l.val) hlt
  -- 3. oneInit
  have hOneNoBar : (if kind.isFloat then
      GStmt.seq (.letScalar 79 (.movk 16256) 0 0)
      (.seq (.letScalar 79 (.shl 16) 79 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .xor [.reg (GRegSpan.v 0 1), .reg (GRegSpan.v 0 1)] 0)
            (.valuOp (GRegSpan.v 6 1) .add [.reg (GRegSpan.s 79 1), .reg (GRegSpan.v 6 1)] 0)))
    else .skip).hasBarrier = false := by
    (repeat' split) <;> rfl
  have hOneKeep : (if kind.isFloat then
      GStmt.seq (.letScalar 79 (.movk 16256) 0 0)
      (.seq (.letScalar 79 (.shl 16) 79 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .xor [.reg (GRegSpan.v 0 1), .reg (GRegSpan.v 0 1)] 0)
            (.valuOp (GRegSpan.v 6 1) .add [.reg (GRegSpan.s 79 1), .reg (GRegSpan.v 6 1)] 0)))
    else .skip).checkAll instrKeepsBase loopCtrOk = true := by
    (repeat' split) <;>
      simp [instrKeepsBase_sDst_ge36_movk 79 (by decide),
        instrKeepsBase_sDst_ge36_lshl 79 (by decide),
        instrKeepsBase_vAluOp_ge1 _ 6 (by decide)]
  have hOneNoMem : (if kind.isFloat then
      GStmt.seq (.letScalar 79 (.movk 16256) 0 0)
      (.seq (.letScalar 79 (.shl 16) 79 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .xor [.reg (GRegSpan.v 0 1), .reg (GRegSpan.v 0 1)] 0)
            (.valuOp (GRegSpan.v 6 1) .add [.reg (GRegSpan.s 79 1), .reg (GRegSpan.v 6 1)] 0)))
    else .skip).checkAll (fun ins => !instrTouchesMem ins) (fun _ => true) = true := by
    (repeat' split) <;> simp [instrTouchesMem]
  have hOneKeepV1 : (if kind.isFloat then
      GStmt.seq (.letScalar 79 (.movk 16256) 0 0)
      (.seq (.letScalar 79 (.shl 16) 79 0)
      (.seq (.valuOp (GRegSpan.v 6 1) .xor [.reg (GRegSpan.v 0 1), .reg (GRegSpan.v 0 1)] 0)
            (.valuOp (GRegSpan.v 6 1) .add [.reg (GRegSpan.s 79 1), .reg (GRegSpan.v 6 1)] 0)))
    else .skip).checkAll (fun ins => !instrWritesVgpr ins 1) (fun _ => true) = true := by
    (repeat' split) <;>
      simp [instrWritesVgpr, spanWritesReg, GRegSpan.v]
  obtain ⟨tg3, hTT3, hPh3, hm3⟩ := privStmt_traced hU h3 hOneNoBar hOneKeep hOneNoMem hm2
  set st3 := MProg.lockRun tr3 st2
  have hv1_3 : ∀ w l, ((st3.waves w).vgprs l 1).toNat = 4 * (w.val * 32 + l.val) := by
    intro w l; rw [h3.lockRun_vgpr_frame 1 hOneKeepV1]; exact hv1_2 w l
  -- 4. initial ds_write through v1 (`ldsOwnW`)
  obtain rfl := h4.atomic_inv rfl (by intro h; cases h) rfl
  have hFp4 : STag.ldsOwnW.FpOk hk NW ptrs wgX (instrOp (.dsWrite .b32 1 (physVec1 dst) 0)) st3 := by
    intro w
    refine ⟨fun _ h => h, fun _ h => h, fun _ h => h, fun a ha => ?_⟩
    obtain ⟨l, d, hd, rfl⟩ := ha
    have hd0 : d = 0 := by simp [GWidth.dwords] at hd; omega
    subst hd0
    exact ⟨l, by rw [hv1_3 w l]; omega⟩
  have hTT4 : TraceTaggedS hk NW ptrs wgX [MItem.op (instrOp (.dsWrite .b32 1 (physVec1 dst) 0))]
      st3 [STagItem.op .ldsOwnW] :=
    TraceTaggedS.single hFp4
  set st4 := MProg.lockRun [MItem.op (instrOp (.dsWrite .b32 1 (physVec1 dst) 0))] st3
  have hm4 : SInv hk NW ptrs u32s wgX st4 :=
    SInv.lockRun_of_checkAll hU h4
      (by simp [instrKeepsBase, instrWritesSgpr, instrWritesVgpr]) hm3
  have hv1_4 : ∀ w l, ((st4.waves w).vgprs l 1).toNat = 4 * (w.val * 32 + l.val) := by
    intro w l
    rw [h4.lockRun_vgpr_frame 1 (by simp [instrWritesVgpr])]
    exact hv1_3 w l
  -- 5. barrier
  obtain rfl := GTrace.barrier_iff.1 h5
  -- 6, 7, 8. letScalar 78, 76, 77
  change GTrace _ st4 tr6 at h6
  obtain ⟨tg6, hTT6, hPh6, hm6⟩ := privStmt_traced hU h6 rfl
    (by simp [instrKeepsBase_sDst_ge36_movk 78 (by decide)])
    (by simp [instrTouchesMem]) hm4
  set st6 := MProg.lockRun tr6 st4
  have hv1_6 : ∀ w l, ((st6.waves w).vgprs l 1).toNat = 4 * (w.val * 32 + l.val) := by
    intro w l; dsimp only [st6]; rw [h6.lockRun_vgpr_frame 1 (by simp [instrWritesVgpr])]; exact hv1_4 w l
  change GTrace _ st6 tr7 at h7
  obtain ⟨tg7, hTT7, hPh7, hm7⟩ := privStmt_traced hU h7 rfl
    (by simp [instrKeepsBase_sDst_ge36_movk 76 (by decide)])
    (by simp [instrTouchesMem]) hm6
  set st7 := MProg.lockRun tr7 st6
  have hv1_7 : ∀ w l, ((st7.waves w).vgprs l 1).toNat = 4 * (w.val * 32 + l.val) := by
    intro w l; dsimp only [st7]; rw [h7.lockRun_vgpr_frame 1 (by simp [instrWritesVgpr])]; exact hv1_6 w l
  change GTrace _ st7 tr8 at h8
  obtain ⟨tg8, hTT8, hPh8, hm8⟩ := privStmt_traced hU h8 rfl
    (by simp [instrKeepsBase_sDst_ge36_movk 77 (by decide)])
    (by simp [instrTouchesMem]) hm7
  set st8 := MProg.lockRun tr8 st7
  have hv1_8 : ∀ w l, ((st8.waves w).vgprs l 1).toNat = 4 * (w.val * 32 + l.val) := by
    intro w l; dsimp only [st8]; rw [h8.lockRun_vgpr_frame 1 (by simp [instrWritesVgpr])]; exact hv1_7 w l
  -- 9. forRange loop
  obtain ⟨tg9, hTT9, hPh9, hm9⟩ :=
    butterflyForRange_traced hU hk.ctaThreads (max 1 stages) dst hdst kind flopsPerLane
      tr9.length st8 tr9 (Nat.le_refl _) hm8 hv1_8 h9
  refine ⟨tg1 ++ (tg2 ++ (tg3 ++ ([STagItem.op .ldsOwnW] ++ ([STagItem.barrier] ++
      (tg6 ++ (tg7 ++ (tg8 ++ tg9))))))), ?_, ?_, ?_⟩
  · refine TraceTaggedS.append hTT1 ?_
    refine TraceTaggedS.append hTT2 ?_
    refine TraceTaggedS.append hTT3 ?_
    refine TraceTaggedS.append hTT4 ?_
    refine TraceTaggedS.append TraceTaggedS.barrier_single ?_
    rw [MProg.lockRun_barrier]
    refine TraceTaggedS.append hTT6 ?_
    refine TraceTaggedS.append hTT7 ?_
    refine TraceTaggedS.append hTT8 ?_
    exact hTT9
  · intro ph hph
    refine sTagsOk_append (hPh1 ph) ?_
    refine sTagsOk_append (hPh2 ph) ?_
    refine sTagsOk_append (hPh3 ph) ?_
    have hW : sTagsOk ph [STagItem.op .ldsOwnW] = some .wroteLds := by
      cases ph with
      | clean => rfl
      | wroteLds => rfl
      | readLds => exact absurd rfl hph
    refine sTagsOk_append hW ?_
    refine sTagsOk_append (ph₂ := .clean) rfl ?_
    refine sTagsOk_append (hPh6 .clean) ?_
    refine sTagsOk_append (hPh7 .clean) ?_
    refine sTagsOk_append (hPh8 .clean) ?_
    exact hPh9
  · simp only [MProg.lockRun_append, MProg.lockRun_barrier]
    exact hm9

-- ===========================================================================
-- 4. Structural Induction over Scalar / Reduction `StrongIR` Statements
-- ===========================================================================

private theorem gtrace_tailLoad_false {NW W : Nat} (arch : String) (cta : Nat)
    (tensors : List TensorLayout) (li : List (Nat × Nat)) (dst : TileReg)
    (tid lenId bs padVal : Nat) (st : BvWorkgroupState NW W) (tr : MProg W) :
    ¬ GTrace (lowerTileTailLoad arch cta tensors li dst tid lenId bs padVal) st tr := by
  intro h
  unfold lowerTileTailLoad at h
  obtain ⟨_, _, _, h2, _⟩ := GTrace.seq_iff.1 h
  obtain ⟨_, _, _, h3, _⟩ := GTrace.seq_iff.1 h2
  exact GTrace.predSplit_not h3

private theorem gtrace_tailStore_false {NW W : Nat} (arch : String) (cta : Nat)
    (tensors : List TensorLayout) (li : List (Nat × Nat)) (src : TileReg)
    (tid lenId bs : Nat) (st : BvWorkgroupState NW W) (tr : MProg W) :
    ¬ GTrace (lowerTileTailStore arch cta tensors li src tid lenId bs) st tr := by
  intro h
  unfold lowerTileTailStore at h
  obtain ⟨_, _, _, h2, _⟩ := GTrace.seq_iff.1 h
  obtain ⟨_, _, _, h3, _⟩ := GTrace.seq_iff.1 h2
  exact GTrace.predSplit_not h3

/-- **Structural trace tagging for Class S**: every `HStmt` passing `wfRef` whose lowered code has
a `GTrace` from `SInv` produces a justified `TraceTaggedS` list preserving `ph ≠ .readLds` and
re-establishing `SInv`. -/
theorem HStmt.scalarWg_traced {hk : HKernel} {NW : Nat}
    {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32} {wgX : Nat}
    (hwf : hk.wfForRefinement NW 32 = true)
    (hBound : 4 * (wgX * (NW * 32) + NW * 32) < 2 ^ 32) :
    ∀ (s : HStmt),
      s.wfRef (Nat.log2 (NW * 32)) hk.tensors.length hk.u32Params.length = true →
      (∀ t ∈ s.storeTileTids, t ∈ hk.body.storeTileTids) →
      ∀ (st : BvWorkgroupState NW 32) (tr : MProg 32),
        SInv hk NW ptrs u32s wgX st →
        GTrace (lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles [] s)
          st tr →
        ∃ tags : List STagItem,
          TraceTaggedS hk NW ptrs wgX tr st tags ∧
          (∀ ph, ph ≠ .readLds → ∃ ph', sTagsOk ph tags = some ph' ∧ ph' ≠ .readLds) ∧
          SInv hk NW ptrs u32s wgX (MProg.lockRun tr st) := by
  have hU32Len : hk.u32Params.length ≤ 16 := wfForRefinement_u32Len hwf
  intro s
  induction s with
  | skip =>
      intro _ _ st tr hm hT
      obtain rfl := GTrace.skip_iff.1 hT
      exact ⟨[], .nil, fun ph hph => ⟨ph, rfl, hph⟩, hm⟩
  | syncThreads =>
      intro _ _ st tr hm hT
      obtain rfl := GTrace.barrier_iff.1 hT
      exact ⟨[STagItem.barrier], TraceTaggedS.barrier_single,
        fun _ _ => ⟨.clean, rfl, by decide⟩, hm⟩
  | seq a b iha ihb =>
      intro hsWf hSub st tr hm hT
      simp only [HStmt.wfRef, Bool.and_eq_true] at hsWf
      obtain ⟨tr₁, tr₂, h₁, h₂, rfl⟩ := GTrace.seq_iff.1 hT
      obtain ⟨tg₁, hTT₁, hPh₁, hm₁⟩ := iha hsWf.1
        (fun t ht => hSub t (by simp [HStmt.storeTileTids, ht])) st tr₁ hm h₁
      obtain ⟨tg₂, hTT₂, hPh₂, hm₂⟩ := ihb hsWf.2
        (fun t ht => hSub t (by simp [HStmt.storeTileTids, ht])) _ tr₂ hm₁ h₂
      refine ⟨tg₁ ++ tg₂, TraceTaggedS.append hTT₁ hTT₂, ?_, ?_⟩
      · intro ph hph
        obtain ⟨ph₁, hOk₁, hNe₁⟩ := hPh₁ ph hph
        obtain ⟨ph₂, hOk₂, hNe₂⟩ := hPh₂ ph₁ hNe₁
        exact ⟨ph₂, sTagsOk_append hOk₁ hOk₂, hNe₂⟩
      · rw [MProg.lockRun_append]; exact hm₂
  | parGrid _ _ _ b ih =>
      intro hsWf hSub st tr hm hT
      exact ih hsWf hSub st tr hm (GTrace.ctaGrid_iff.1 hT)
  | condBranch _ cid t e iht ihe =>
      intro hsWf hSub st tr hm hT
      simp only [HStmt.wfRef, Bool.and_eq_true] at hsWf
      rcases GTrace.ifScalar_iff.1 hT with ⟨_, tr', h', rfl⟩ | ⟨_, tr', h', rfl⟩
      · obtain ⟨tg', hTT', hPh', hm'⟩ := iht hsWf.1.2
          (fun x hx => hSub x (by simp [HStmt.storeTileTids, hx]))
          (setAllWavesScc st true) tr' (hm.setScc true) h'
        refine ⟨STagItem.op .priv :: tg', .op (fun _ => rfl) (by rwa [MProg.lockRun_setScc]),
          fun ph hph => hPh' ph hph, by rwa [MProg.lockRun_cons_setScc]⟩
      · obtain ⟨tg', hTT', hPh', hm'⟩ := ihe hsWf.2
          (fun x hx => hSub x (by simp [HStmt.storeTileTids, hx]))
          (setAllWavesScc st false) tr' (hm.setScc false) h'
        refine ⟨STagItem.op .priv :: tg', .op (fun _ => rfl) (by rwa [MProg.lockRun_setScc]),
          fun ph hph => hPh' ph hph, by rwa [MProg.lockRun_cons_setScc]⟩
  | loadTile dst tid elems tx width =>
      intro hsWf _ st tr hm hT
      simp only [HStmt.wfRef, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq,
        decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨hdstAcc, hdst40⟩, hTid⟩, rfl⟩
      obtain ⟨trA, trL, hA, hL, rfl⟩ := GTrace.seq_iff.1 hT
      obtain ⟨tgA, hTTA, hPhA, hmA, hv2⟩ :=
        emitGlobalTileAddr_traced hwf tid hTid hBound hm hA
      have hDstReg : { physTileReg hk.arch dst with count := GWidth.b32.dwords } =
          GRegSpan.v (8 + 4 * dst.id) 1 := by
        simp [physTileReg, hdstAcc, Nat.mod_eq_of_lt hdst40, GRegSpan.v, GWidth.dwords]
      have hL' : GTrace (.globalLoad (GRegSpan.v (8 + 4 * dst.id) 1) 2 (physPtrSaddr tid)
          0 .b32 tx elems) (MProg.lockRun trA st) trL := by
        simpa [hDstReg] using hL
      obtain rfl := hL'.atomic_inv rfl (by intro h; cases h) rfl
      set stA := MProg.lockRun trA st
      have hFpL : (STag.hbmRead tid).FpOk hk NW ptrs wgX
          (instrOp (.globalLoad .b32 (GRegSpan.v (8 + 4 * dst.id) 1) 2 (physPtrSaddr tid) 0)) stA := by
        refine ⟨hTid, fun w => ⟨fun _ h => h, fun _ h => h, fun _ h => h, fun a ha => ?_⟩⟩
        obtain ⟨l, d, hd, rfl⟩ := ha
        have hd0 : d = 0 := by simp [GWidth.dwords] at hd; omega
        subst hd0
        refine ⟨l, ?_⟩
        rw [hmA.ptrs_eq w tid hTid, hv2 w l]
        simp [hElemAddr64]
      have hKeepL : instrKeepsBase
          (.globalLoad .b32 (GRegSpan.v (8 + 4 * dst.id) 1) 2 (physPtrSaddr tid) 0) = true := by
        have hv0 : spanWritesReg .vgpr (GRegSpan.v (8 + 4 * dst.id) 1) 1 0 = false :=
          spanWritesReg_vgpr_lt (8 + 4 * dst.id) 1 0 (by omega)
        simp [instrKeepsBase, instrWritesSgpr, instrWritesVgpr, GWidth.dwords, hv0]
      have hmF : SInv hk NW ptrs u32s wgX
          (MProg.lockRun [MItem.op (instrOp (.globalLoad .b32 (GRegSpan.v (8 + 4 * dst.id) 1) 2
            (physPtrSaddr tid) 0))] stA) :=
        SInv.lockRun_of_checkAll hU32Len hL' (by simpa using hKeepL) hmA
      refine ⟨tgA ++ [STagItem.op (.hbmRead tid)],
        TraceTaggedS.append hTTA (TraceTaggedS.single hFpL), ?_, ?_⟩
      · intro ph hph
        exact ⟨ph, sTagsOk_append (hPhA ph) rfl, hph⟩
      · rw [MProg.lockRun_append]; exact hmF
  | storeTile src tid elems tx width =>
      intro hsWf hSub st tr hm hT
      simp only [HStmt.wfRef, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq,
        decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨hsrcAcc, hsrc40⟩, hTid⟩, rfl⟩
      have hTidIn : tid ∈ hk.body.storeTileTids := hSub tid (by simp [HStmt.storeTileTids])
      obtain ⟨trA, trS, hA, hS, rfl⟩ := GTrace.seq_iff.1 hT
      obtain ⟨tgA, hTTA, hPhA, hmA, hv2⟩ :=
        emitGlobalTileAddr_traced hwf tid hTid hBound hm hA
      have hSrcReg : { physTileReg hk.arch src with count := GWidth.b32.dwords } =
          GRegSpan.v (8 + 4 * src.id) 1 := by
        simp [physTileReg, hsrcAcc, Nat.mod_eq_of_lt hsrc40, GRegSpan.v, GWidth.dwords]
      have hS' : GTrace (.globalStore (GRegSpan.v (8 + 4 * src.id) 1) 2 (physPtrSaddr tid)
          0 .b32 tx elems) (MProg.lockRun trA st) trS := by
        simpa [hSrcReg] using hS
      obtain rfl := hS'.atomic_inv rfl (by intro h; cases h) rfl
      set stA := MProg.lockRun trA st
      have hFpS : (STag.hbmWrite tid).FpOk hk NW ptrs wgX
          (instrOp (.globalStore .b32 (GRegSpan.v (8 + 4 * src.id) 1) 2 (physPtrSaddr tid) 0)) stA := by
        refine ⟨hTid, hTidIn, fun w => ⟨fun _ h => h, fun _ h => h, fun _ h => h, fun a ha => ?_⟩⟩
        obtain ⟨l, d, hd, rfl⟩ := ha
        have hd0 : d = 0 := by simp [GWidth.dwords] at hd; omega
        subst hd0
        refine ⟨l, ?_⟩
        rw [hmA.ptrs_eq w tid hTid, hv2 w l]
        simp [hElemAddr64]
      have hmF : SInv hk NW ptrs u32s wgX
          (MProg.lockRun [MItem.op (instrOp (.globalStore .b32 (GRegSpan.v (8 + 4 * src.id) 1) 2
            (physPtrSaddr tid) 0))] stA) :=
        SInv.lockRun_of_checkAll hU32Len hS'
          (by simp [instrKeepsBase, instrWritesSgpr, instrWritesVgpr]) hmA
      refine ⟨tgA ++ [STagItem.op (.hbmWrite tid)],
        TraceTaggedS.append hTTA (TraceTaggedS.single hFpS), ?_, ?_⟩
      · intro ph hph
        exact ⟨ph, sTagsOk_append (hPhA ph) rfl, hph⟩
      · rw [MProg.lockRun_append]; exact hmF
  | tileMap dst op srcs flops =>
      intro hsWf _ st tr hm hT
      simp only [HStmt.wfRef, Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨_, hdst40⟩, _⟩, _⟩
      have hvDstEq : physVec1 dst = GRegSpan.v (8 + 4 * dst.id) 1 := by
        simp [physVec1, Nat.mod_eq_of_lt hdst40, GRegSpan.v]
      obtain ⟨tg, hTT, hPh, hmF⟩ := privStmt_traced hU32Len hT rfl
        (by simp [lowerHStmtRawAux, hvDstEq,
          instrKeepsBase_vAlu_ge8 _ (8 + 4 * dst.id) (by omega)])
        (by simp [lowerHStmtRawAux, instrTouchesMem]) hm
      exact ⟨tg, hTT, fun ph hph => ⟨ph, hPh ph, hph⟩, hmF⟩
  | tileReduce dst src kind flops stages =>
      intro hsWf _ st tr hm hT
      simp only [HStmt.wfRef, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq,
        decide_eq_true_eq] at hsWf
      rcases hsWf with ⟨⟨⟨⟨⟨_, _⟩, hdst40⟩, hsrc40⟩, _⟩, _⟩
      obtain ⟨tg, hTT, hPh, hmF⟩ :=
        emitButterflyReduce_traced hwf dst src hdst40 hsrc40 kind flops stages hBound hm hT
      exact ⟨tg, hTT, fun ph hph => ⟨.clean, hPh ph hph, by decide⟩, hmF⟩
  | loadTileTail dst tid lenId bs padVal =>
      intro _ _ st tr _ hT
      exact (gtrace_tailLoad_false _ _ _ _ _ _ _ _ _ st tr hT).elim
  | storeTileTail src tid lenId bs =>
      intro _ _ st tr _ hT
      exact (gtrace_tailStore_false _ _ _ _ _ _ _ _ st tr hT).elim
  | _ =>
      intro hsWf
      simp [HStmt.wfRef] at hsWf

-- ===========================================================================
-- 5. Epoch Phase Soundness & `TraceTaggedS.drf`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
private theorem epochOf_le_succ_s {W : Nat} (p : MProg W) (k : Nat) :
    MProg.epochOf p k ≤ MProg.epochOf p (k + 1) := by
  simp only [MProg.epochOf, List.take_add_one, List.filter_append, List.length_append]
  omega

omit [OpLean.Lang.HwFp] in
private theorem epochOf_mono_s {W : Nat} (p : MProg W) {a b : Nat} (h : a ≤ b) :
    MProg.epochOf p a ≤ MProg.epochOf p b := by
  induction h with
  | refl => exact Nat.le_refl _
  | step _ ih => exact Nat.le_trans ih (epochOf_le_succ_s p _)

omit [OpLean.Lang.HwFp] in
private theorem epochOf_noBarrier_s {W : Nat} (p : MProg W) {k₁ k₂ j : Nat}
    (hE : MProg.epochOf p k₁ = MProg.epochOf p k₂) (h1 : k₁ ≤ j) (h2 : j < k₂) :
    p[j]? ≠ some .barrier := by
  intro hb
  have e1 := MProg.epochOf_succ_barrier p hb
  have e2 := epochOf_mono_s p h1
  have e3 := epochOf_mono_s p (show j + 1 ≤ k₂ from h2)
  omega

omit [OpLean.Lang.HwFp] in
private theorem sTagsOk_drop {ph phF : SPhase} {tags : List STagItem}
    (hOk : sTagsOk ph tags = some phF) :
    ∀ k : Nat, ∃ phK, sTagsOk phK (tags.drop k) = some phF := by
  intro k
  induction k generalizing ph tags with
  | zero => exact ⟨ph, hOk⟩
  | succ k ih =>
      cases tags with
      | nil => exact ⟨ph, hOk⟩
      | cons x xs =>
          simp only [sTagsOk] at hOk
          cases hs : sStepItem ph x with
          | none => rw [hs] at hOk; cases hOk
          | some ph' =>
              rw [hs] at hOk
              simpa using ih hOk

omit [OpLean.Lang.HwFp] in
private theorem sTagsOk_wroteLds_no_read :
    ∀ (xs : List STagItem) {phF : SPhase},
      sTagsOk .wroteLds xs = some phF →
      ∀ (k : Nat), (∀ i < k, xs[i]? ≠ some .barrier) →
        xs[k]? ≠ some (.op .ldsR)
  | [], _, _, k, _ => by simp
  | .barrier :: _, _, _, 0, _ => by simp
  | .barrier :: _, _, _, k + 1, hNo => absurd rfl (hNo 0 (by omega))
  | .op τ :: rest, phF, hOk, k, hNo => by
      simp only [sTagsOk, sStepItem] at hOk
      cases τ with
      | ldsR => simp [sStepTag] at hOk
      | priv | hbmRead _ | hbmWrite _ | ldsOwnW =>
          simp only [sStepTag] at hOk
          cases k with
          | zero => simp
          | succ k' =>
              exact sTagsOk_wroteLds_no_read rest hOk k'
                (fun i hi => by simpa using hNo (i + 1) (by omega))

omit [OpLean.Lang.HwFp] in
private theorem sTagsOk_readLds_no_write :
    ∀ (xs : List STagItem) {phF : SPhase},
      sTagsOk .readLds xs = some phF →
      ∀ (k : Nat), (∀ i < k, xs[i]? ≠ some .barrier) →
        xs[k]? ≠ some (.op .ldsOwnW)
  | [], _, _, k, _ => by simp
  | .barrier :: _, _, _, 0, _ => by simp
  | .barrier :: _, _, _, k + 1, hNo => absurd rfl (hNo 0 (by omega))
  | .op τ :: rest, phF, hOk, k, hNo => by
      simp only [sTagsOk, sStepItem] at hOk
      cases τ with
      | ldsOwnW => simp [sStepTag] at hOk
      | priv | hbmRead _ | hbmWrite _ | ldsR =>
          simp only [sStepTag] at hOk
          cases k with
          | zero => simp
          | succ k' =>
              exact sTagsOk_readLds_no_write rest hOk k'
                (fun i hi => by simpa using hNo (i + 1) (by omega))

omit [OpLean.Lang.HwFp] in
private theorem sameEpoch_no_lds_rw {tags : List STagItem} {ph₀ phF : SPhase}
    (hOk : sTagsOk ph₀ tags = some phF) {k₁ k₂ : Nat} (hle : k₁ ≤ k₂)
    (hNo : ∀ j, k₁ ≤ j → j < k₂ → tags[j]? ≠ some .barrier) :
    ¬ (tags[k₁]? = some (.op .ldsOwnW) ∧ tags[k₂]? = some (.op .ldsR)) ∧
    ¬ (tags[k₁]? = some (.op .ldsR) ∧ tags[k₂]? = some (.op .ldsOwnW)) := by
  obtain ⟨ph₁, hDrop⟩ := sTagsOk_drop hOk k₁
  cases hxs : tags.drop k₁ with
  | nil =>
      have hnone : tags[k₁]? = none := by
        have := congrArg (fun l => l[0]?) hxs
        simpa [Nat.add_zero] using this
      simp [hnone]
  | cons x rest =>
      rw [hxs] at hDrop
      have hx : tags[k₁]? = some x := by
        have := congrArg (fun l => l[0]?) hxs
        simpa [Nat.add_zero] using this
      by_cases heq : k₁ = k₂
      · subst heq; rw [hx]; constructor <;> rintro ⟨h1, h2⟩ <;> rw [h1] at h2 <;> cases h2
      · have hlt : k₁ < k₂ := Nat.lt_of_le_of_ne hle heq
        have hRestGet : rest[k₂ - k₁ - 1]? = tags[k₂]? := by
          have := congrArg (fun l => l[k₂ - k₁]?) hxs
          have hksub : k₂ - k₁ = (k₂ - k₁ - 1) + 1 := by omega
          rw [hksub] at this
          simpa [show k₁ + (k₂ - k₁ - 1 + 1) = k₂ by omega] using this.symm
        have hRestNo : ∀ i < k₂ - k₁ - 1, rest[i]? ≠ some .barrier := by
          intro i hi
          have hget : rest[i]? = tags[k₁ + 1 + i]? := by
            have := congrArg (fun l => l[i + 1]?) hxs
            simpa [show k₁ + (i + 1) = k₁ + 1 + i by omega] using this.symm
          rw [hget]
          exact hNo (k₁ + 1 + i) (by omega) (by omega)
        constructor
        · rintro ⟨h1, h2⟩
          rw [hx, Option.some.injEq] at h1; subst h1
          simp only [sTagsOk, sStepItem] at hDrop
          cases hs : sStepTag ph₁ .ldsOwnW with
          | none => rw [hs] at hDrop; cases hDrop
          | some ph' =>
              rw [hs] at hDrop
              have hph' : ph' = .wroteLds := by
                cases ph₁ <;> simp [sStepTag] at hs <;> exact hs.symm
              subst hph'
              exact sTagsOk_wroteLds_no_read rest hDrop (k₂ - k₁ - 1) hRestNo
                (hRestGet.trans h2)
        · rintro ⟨h1, h2⟩
          rw [hx, Option.some.injEq] at h1; subst h1
          simp only [sTagsOk, sStepItem] at hDrop
          cases hs : sStepTag ph₁ .ldsR with
          | none => rw [hs] at hDrop; cases hDrop
          | some ph' =>
              rw [hs] at hDrop
              have hph' : ph' = .readLds := by
                cases ph₁ <;> simp [sStepTag] at hs <;> exact hs.symm
              subst hph'
              exact sTagsOk_readLds_no_write rest hDrop (k₂ - k₁ - 1) hRestNo
                (hRestGet.trans h2)

omit [OpLean.Lang.HwFp] in
private theorem flat_idx_unique_32 {NW : Nat} (u₁ u₂ : Fin NW) (l₁ l₂ : Fin 32)
    (heq : u₁.val * 32 + l₁.val = u₂.val * 32 + l₂.val) : u₁ = u₂ := by
  apply Fin.ext
  omega

omit [OpLean.Lang.HwFp] in
private theorem elemAddr64_inj_32 {wgX NW i₁ i₂ : Nat} (base : BitVec 64)
    (hi₁ : i₁ < NW * 32) (hi₂ : i₂ < NW * 32)
    (hBound : 4 * (wgX * (NW * 32) + NW * 32) < 2 ^ 32)
    (heq : hElemAddr64 base wgX (NW * 32) 0 i₁ = hElemAddr64 base wgX (NW * 32) 0 i₂) :
    i₁ = i₂ := by
  simp only [hElemAddr64, Nat.add_zero] at heq
  have h1 : BitVec.ofNat 64 (4 * (wgX * (NW * 32) + i₁)) =
      BitVec.ofNat 64 (4 * (wgX * (NW * 32) + i₂)) := by
    have hs := congrArg (fun x => x - base) heq
    simpa [BitVec.add_comm base, BitVec.add_sub_cancel] using hs
  have hto := congrArg BitVec.toNat h1
  have hlt1 : 4 * (wgX * (NW * 32) + i₁) < 2 ^ 64 :=
    lt_trans (by omega : 4 * (wgX * (NW * 32) + i₁) < 2 ^ 32) (by decide : 2 ^ 32 < 2 ^ 64)
  have hlt2 : 4 * (wgX * (NW * 32) + i₂) < 2 ^ 64 :=
    lt_trans (by omega : 4 * (wgX * (NW * 32) + i₂) < 2 ^ 32) (by decide : 2 ^ 32 < 2 ^ 64)
  simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt1, Nat.mod_eq_of_lt hlt2] at hto
  omega

/-- **Data-race freedom of scalar-tagged traces**: any `TraceTaggedS` trace passing `sTagsOk`
under `hBound` and `LaneWindowsSeparated` satisfies `DrfAlongLockstep`. -/
theorem TraceTaggedS.drf {hk : HKernel} {NW : Nat} {ptrs : Nat → BitVec 64} {wgX : Nat}
    {tr : MProg 32} {st : BvWorkgroupState NW 32} {tags : List STagItem} {phF : SPhase}
    (hT : TraceTaggedS hk NW ptrs wgX tr st tags)
    (hOk : sTagsOk .clean tags = some phF)
    (hBound : 4 * (wgX * (NW * 32) + NW * 32) < 2 ^ 32)
    (hSep : LaneWindowsSeparated hk NW ptrs wgX) :
    DrfAlongLockstep tr st := by
  intro k₁ k₂ o₁ o₂ u₁ u₂ hk₁ hk₂ hE hne
  obtain ⟨τ₁, ht₁, hF₁⟩ := hT.getElem?_op hk₁
  obtain ⟨τ₂, ht₂, hF₂⟩ := hT.getElem?_op hk₂
  have hNoRW : ¬ (τ₁ = .ldsOwnW ∧ τ₂ = .ldsR) := by
    rintro ⟨rfl, rfl⟩
    rcases Nat.le_total k₁ k₂ with hle | hle
    · have hNo : ∀ j, k₁ ≤ j → j < k₂ → tags[j]? ≠ some .barrier := fun j h1 h2 hb =>
        epochOf_noBarrier_s tr hE h1 h2 ((hT.getElem?_barrier_iff j).2 hb)
      exact (sameEpoch_no_lds_rw hOk hle hNo).1 ⟨ht₁, ht₂⟩
    · have hNo : ∀ j, k₂ ≤ j → j < k₁ → tags[j]? ≠ some .barrier := fun j h1 h2 hb =>
        epochOf_noBarrier_s tr hE.symm h1 h2 ((hT.getElem?_barrier_iff j).2 hb)
      exact (sameEpoch_no_lds_rw hOk hle hNo).2 ⟨ht₂, ht₁⟩
  -- Check LDS and HBM disjointness across the 5 cases of `τ₁`
  cases τ₁ with
  | priv =>
      refine ⟨fun a ha => ?_, fun a ha => ?_⟩
      · rw [hF₁ u₁] at ha; exact False.elim ha
      · rw [hF₁ u₁] at ha; exact False.elim ha
  | hbmRead t₁ =>
      refine ⟨fun a ha => absurd ha ((hF₁.2 u₁).2.1 a),
        fun a ha => absurd ha ((hF₁.2 u₁).2.2.1 a)⟩
  | ldsR =>
      refine ⟨fun a ha => absurd ha ((hF₁ u₁).1 a),
        fun a ha => absurd ha ((hF₁ u₁).2.2 a)⟩
  | ldsOwnW =>
      refine ⟨fun a hW₁ hRW₂ => ?_, fun a ha => absurd ha ((hF₁ u₁).2.2.1 a)⟩
      obtain ⟨l₁, rfl⟩ := (hF₁ u₁).2.2.2 a hW₁
      cases τ₂ with
      | priv =>
          rw [hF₂ u₂] at hRW₂
          exact hRW₂.elim id id
      | hbmRead t₂ =>
          exact hRW₂.elim ((hF₂.2 u₂).1 _) ((hF₂.2 u₂).2.1 _)
      | hbmWrite t₂ =>
          exact hRW₂.elim ((hF₂.2.2 u₂).1 _) ((hF₂.2.2 u₂).2.1 _)
      | ldsR =>
          exact hNoRW ⟨rfl, rfl⟩
      | ldsOwnW =>
          rcases hRW₂ with hR₂ | hW₂
          · exact (hF₂ u₂).1 _ hR₂
          · obtain ⟨l₂, hEq⟩ := (hF₂ u₂).2.2.2 _ hW₂
            exact hne (flat_idx_unique_32 u₁ u₂ l₁ l₂ (by omega))
  | hbmWrite t₁ =>
      obtain ⟨ht₁Lt, ht₁In, hW₁F⟩ := hF₁
      refine ⟨fun a ha => absurd ha ((hW₁F u₁).2.1 a), fun a hW₁ hRW₂ => ?_⟩
      obtain ⟨l₁, ha₁⟩ := (hW₁F u₁).2.2.2 a hW₁
      have hi₁ : u₁.val * 32 + l₁.val < NW * 32 := by omega
      cases τ₂ with
      | priv =>
          rw [hF₂ u₂] at hRW₂
          exact hRW₂.elim id id
      | ldsOwnW =>
          exact hRW₂.elim ((hF₂ u₂).2.1 _) ((hF₂ u₂).2.2.1 _)
      | ldsR =>
          exact hRW₂.elim ((hF₂ u₂).2.1 _) ((hF₂ u₂).2.2 _)
      | hbmRead t₂ =>
          obtain ⟨ht₂Lt, hR₂F⟩ := hF₂
          rcases hRW₂ with hR₂ | hW₂
          · obtain ⟨l₂, ha₂⟩ := (hR₂F u₂).2.2.2 a hR₂
            have hi₂ : u₂.val * 32 + l₂.val < NW * 32 := by omega
            have hAddrEq := ha₂.symm.trans ha₁
            by_cases hteq : t₂ = t₁
            · subst hteq
              exact hne (flat_idx_unique_32 u₂ u₁ l₂ l₁
                (elemAddr64_inj_32 (ptrs t₂) hi₂ hi₁ hBound hAddrEq)).symm
            · rcases hSep t₂ t₁ ht₂Lt ht₁Lt hteq ht₁In with hPtrEq | hDisj
              · rw [hPtrEq] at hAddrEq
                exact hne (flat_idx_unique_32 u₂ u₁ l₂ l₁
                  (elemAddr64_inj_32 (ptrs t₁) hi₂ hi₁ hBound hAddrEq)).symm
              · exact hDisj _ _ hi₂ hi₁ hAddrEq
          · exact (hR₂F u₂).2.2.1 a hW₂
      | hbmWrite t₂ =>
          obtain ⟨ht₂Lt, _, hW₂F⟩ := hF₂
          rcases hRW₂ with hR₂ | hW₂
          · exact (hW₂F u₂).2.2.1 a hR₂
          · obtain ⟨l₂, ha₂⟩ := (hW₂F u₂).2.2.2 a hW₂
            have hi₂ : u₂.val * 32 + l₂.val < NW * 32 := by omega
            have hAddrEq := ha₂.symm.trans ha₁
            by_cases hteq : t₂ = t₁
            · subst hteq
              exact hne (flat_idx_unique_32 u₂ u₁ l₂ l₁
                (elemAddr64_inj_32 (ptrs t₂) hi₂ hi₁ hBound hAddrEq)).symm
            · rcases hSep t₂ t₁ ht₂Lt ht₁Lt hteq ht₁In with hPtrEq | hDisj
              · rw [hPtrEq] at hAddrEq
                exact hne (flat_idx_unique_32 u₂ u₁ l₂ l₁
                  (elemAddr64_inj_32 (ptrs t₁) hi₂ hi₁ hBound hAddrEq)).symm
              · exact hDisj _ _ hi₂ hi₁ hAddrEq

-- ===========================================================================
-- 6. Prologue `SInv` & Whole-Kernel `DrfAlongLockstep`
-- ===========================================================================

private theorem waveView_lockRun_private_instr {NW W : Nat} (ins : Cdna3Instr)
    (h : instrTouchesMem ins = false) (st : BvWorkgroupState NW W) (w : Fin NW) :
    waveView (MProg.lockRun [MItem.op (instrOp ins)] st) w = execBvInstr ins (waveView st w) := by
  have hh : st.hbm = (execBvInstr ins (waveView st w)).hbm :=
    (execBvInstr_hbm_of_not_touchesMem ins (waveView st w) h).symm
  have hl : st.lds = (execBvInstr ins (waveView st w)).lds :=
    (execBvInstr_lds_of_not_touchesMem ins (waveView st w) h).symm
  have hk : st.kernarg = (execBvInstr ins (waveView st w)).kernarg :=
    (execBvInstr_kernarg ins (waveView st w)).symm
  rw [MProg.lockRun_instrOp_private ins h]
  show ({ hbm := st.hbm, lds := st.lds, kernarg := st.kernarg,
          sgprs := (execBvInstr ins (waveView st w)).sgprs,
          vgprs := (execBvInstr ins (waveView st w)).vgprs,
          agprs := (execBvInstr ins (waveView st w)).agprs,
          scc := (execBvInstr ins (waveView st w)).scc } : BvWaveState W) =
    execBvInstr ins (waveView st w)
  rw [hh, hl, hk]

private theorem gtrace_foldl_sLoads_waveView {NW W : Nat} :
    ∀ (xs : List GStmt),
      (∀ x ∈ xs, isWaitOnlyStmt x = false ∧ x ≠ .barrier ∧
        ∃ ins, compileAtomicInstr? x = some ins ∧ instrTouchesMem ins = false) →
      ∀ (acc : GStmt) (st₀ : BvWorkgroupState NW W) (tr : MProg W),
        GTrace (xs.foldl GStmt.seq acc) st₀ tr →
        ∃ trAcc, GTrace acc st₀ trAcc ∧
          ∀ w : Fin NW,
            waveView (MProg.lockRun tr st₀) w =
              xs.foldl (fun c x => execBvInstr ((compileAtomicInstr? x).getD .sNop) c)
                (waveView (MProg.lockRun trAcc st₀) w)
  | [], _, acc, st₀, tr, hT => ⟨tr, hT, fun _ => rfl⟩
  | x :: rest, hxs, acc, st₀, tr, hT => by
      simp only [List.foldl_cons] at hT ⊢
      obtain ⟨trAX, hAX, hRest⟩ := gtrace_foldl_sLoads_waveView rest
        (fun y hy => hxs y (List.mem_cons_of_mem _ hy)) (GStmt.seq acc x) st₀ tr hT
      obtain ⟨trA, trX, hA, hX, rfl⟩ := GTrace.seq_iff.1 hAX
      obtain ⟨hw, hb, ins, hins, hnm⟩ := hxs x List.mem_cons_self
      obtain rfl := hX.atomic_inv hw hb hins
      refine ⟨trA, hA, fun w => ?_⟩
      rw [hRest w, MProg.lockRun_append, waveView_lockRun_private_instr ins hnm, hins]
      rfl

omit [OpLean.Lang.HwFp] in
private theorem physPtrSaddr_bounds {i : Nat} (_hi : i < 8) :
    physPtrSaddr i < 20 ∧ physPtrSaddr i + 1 < 20 := by
  unfold physPtrSaddr; omega

private theorem emitAbiLoadPrologue_sinv {hk : HKernel} {NW : Nat}
    (hwf : hk.wfForRefinement NW 32 = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    {tr₀ : MProg 32}
    (hT₀ : GTrace (emitAbiLoadPrologue hk)
      (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) tr₀) :
    SInv hk NW ptrs u32s wgX
      (MProg.lockRun tr₀
        (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ))) := by
  set initBv := abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)
  have hwf' := hwf
  simp only [HKernel.wfForRefinement, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hwf'
  rcases hwf' with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, hPtrLen⟩, hU32Len⟩, hSmem⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, hBodyWf⟩, hNoHoist⟩
  have hNoHo : hk.hoistMatrixAddrs = none := Option.isNone_iff_eq_none.mp hNoHoist
  let ptrList := (List.range hk.tensors.length).map (fun i => GStmt.sLoad (physPtrSaddr i) 2 0 (8 * i))
  let u32List := (List.range hk.u32Params.length).map
    (fun j => GStmt.sLoad (20 + j % 16) 1 0 (8 * hk.tensors.length + 4 * j))
  have hPtrMap : (hk.tensors.zipIdx.map fun x => GStmt.sLoad (physPtrSaddr x.2) 2 0 (8 * x.2)) = ptrList :=
    zipIdx_map_range hk.tensors (fun i => GStmt.sLoad (physPtrSaddr i) 2 0 (8 * i))
  have hU32Map : (hk.u32Params.zipIdx.map fun x =>
      GStmt.sLoad (20 + x.2 % 16) 1 0 (8 * hk.tensors.length + 4 * x.2)) = u32List :=
    zipIdx_map_range hk.u32Params (fun j => GStmt.sLoad (20 + j % 16) 1 0 (8 * hk.tensors.length + 4 * j))
  have hPrologueEq : emitAbiLoadPrologue hk =
      ((ptrList ++ u32List).foldl GStmt.seq GStmt.skip).seq (GStmt.skip.seq (GStmt.skip.seq GStmt.skip)) := by
    simp only [emitAbiLoadPrologue, hPtrMap, hU32Map, hSmem, ↓reduceIte, hNoHo,
      Option.isSome_none, Bool.or_false,
      collectPipelinedLoopInit_eq_skip_of_wfRef hk.u32Params (Nat.log2 (NW * 32))
        hk.tensors.length hk.u32Params.length hk.body hBodyWf]
  rw [hPrologueEq] at hT₀
  obtain ⟨trLoads, trS1, hLoads, hS1, rfl⟩ := GTrace.seq_iff.1 hT₀
  obtain ⟨trSk1, trS2, hSk1, hS2, rfl⟩ := GTrace.seq_iff.1 hS1
  obtain ⟨trSk2, trSk3, hSk2, hSk3, rfl⟩ := GTrace.seq_iff.1 hS2
  obtain rfl := GTrace.skip_iff.1 hSk1
  obtain rfl := GTrace.skip_iff.1 hSk2
  obtain rfl := GTrace.skip_iff.1 hSk3
  simp only [List.append_nil]
  have hAllSLoad : ∀ x ∈ ptrList ++ u32List, isWaitOnlyStmt x = false ∧ x ≠ .barrier ∧
      ∃ ins, compileAtomicInstr? x = some ins ∧ instrTouchesMem ins = false := by
    intro x hx
    rcases List.mem_append.mp hx with hp | hu
    · simp only [ptrList, List.mem_map, List.mem_range] at hp
      rcases hp with ⟨i, _, rfl⟩
      exact ⟨rfl, (fun h => by cases h), _, rfl, rfl⟩
    · simp only [u32List, List.mem_map, List.mem_range] at hu
      rcases hu with ⟨j, _, rfl⟩
      exact ⟨rfl, (fun h => by cases h), _, rfl, rfl⟩
  obtain ⟨trAcc, hAcc, hFoldView⟩ :=
    gtrace_foldl_sLoads_waveView (ptrList ++ u32List) hAllSLoad .skip initBv trLoads hLoads
  obtain rfl := GTrace.skip_iff.1 hAcc
  have hWavePro : ∀ w : Fin NW,
      let wF := waveView (MProg.lockRun trLoads initBv) w
      wF.vgprs = (waveView initBv w).vgprs ∧ wF.sgprs 2 = BitVec.ofNat 32 wgX ∧
      (∀ idx < hk.tensors.length,
        bvAddr64 (wF.sgprs (physPtrSaddr idx)) (wF.sgprs (physPtrSaddr idx + 1)) = ptrs idx) ∧
      (∀ j < hk.u32Params.length, wF.sgprs (20 + j) = u32s j) := by
    intro w
    dsimp only
    rw [hFoldView w, MProg.lockRun_nil, List.foldl_append]
    set w0 := waveView initBv w
    have hs0 : w0.sgprs 0 = 0#32 := by simp [w0, initBv, abiInitBvWorkgroupState, abiInitBvWaveState]
    have hs1 : w0.sgprs 1 = 0#32 := by simp [w0, initBv, abiInitBvWorkgroupState, abiInitBvWaveState]
    have hs2 : w0.sgprs 2 = BitVec.ofNat 32 wgX := by
      have hEnableX : (buildAbiConfig hk).enableWgIdX = true := rfl
      simp [w0, initBv, abiInitBvWorkgroupState, abiInitBvWaveState, hEnableX]
    have hpRes := prologue_ptr_loop ptrs kernarg hk.tensors.length hPtrLen wgX hka.1 w0
      rfl hs0 hs1 hs2 hk.tensors.length (le_refl _)
    set wP := ptrList.foldl
      (fun (c : BvWaveState 32) (x : GStmt) => execBvInstr ((compileAtomicInstr? x).getD .sNop) c) w0
    have huRes := prologue_u32_loop (8 * hk.tensors.length) u32s kernarg hk.u32Params.length hU32Len
      hka.2 wP hpRes.2.2.1 hpRes.2.2.2.2.1 hpRes.2.2.2.2.2.1 hk.u32Params.length (le_refl _)
    refine ⟨by rw [huRes.2.2.2.1, hpRes.2.2.2.1],
      by rw [huRes.2.2.2.2.1 2 (by omega), hpRes.2.2.2.2.2.2.1],
      fun idx hidx => ?_,
      fun j hj => huRes.2.2.2.2.2 j hj⟩
    have hi8 := Nat.lt_of_lt_of_le hidx hPtrLen
    obtain ⟨hlo, hhi⟩ := physPtrSaddr_bounds hi8
    rw [huRes.2.2.2.2.1 _ hlo, huRes.2.2.2.2.1 _ hhi]
    exact hpRes.2.2.2.2.2.2.2.2 idx hidx
  refine
    { wgX_eq := fun w => (hWavePro w).2.1
      ptrs_eq := fun w idx hidx => (hWavePro w).2.2.1 idx hidx
      u32s_eq := fun w j hj => (hWavePro w).2.2.2 j hj
      lane_eq := fun w l => by
        show (waveView (MProg.lockRun trLoads initBv) w).vgprs l 0 = _
        rw [(hWavePro w).1]
        simp [waveView, initBv, abiInitBvWorkgroupState] }

/-- **Whole-kernel DRF for Class S**: every trace of `lowerHKernelRaw hk` from `abiInitBvWorkgroupState`
for a kernel passing `hk.laneAsyncCheck NW` under `hBound` and `LaneWindowsSeparated` is data-race
free along its lock-step run. -/
theorem lowerHKernelRaw_scalar_trace_drf {hk : HKernel} {NW : Nat}
    (hC : hk.laneAsyncCheck NW = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * (NW * 32) + NW * 32) < 2 ^ 32)
    (hSep : LaneWindowsSeparated hk NW ptrs wgX)
    {tr : MProg 32}
    (hT : GTrace (lowerHKernelRaw hk)
      (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) tr) :
    DrfAlongLockstep tr
      (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) := by
  simp only [HKernel.laneAsyncCheck, Bool.and_eq_true, Bool.not_eq_true'] at hC
  obtain ⟨⟨hwf, hProMem⟩, hProBar⟩ := hC
  have hBodyWf : hk.body.wfRef (Nat.log2 (NW * 32)) hk.tensors.length hk.u32Params.length = true := by
    have h := hwf
    simp only [HKernel.wfForRefinement, Bool.and_eq_true] at h
    exact h.1.2
  have hNoHo : hk.hoistMatrixAddrs = none := by
    have h := hwf
    simp only [HKernel.wfForRefinement, Bool.and_eq_true] at h
    exact Option.isNone_iff_eq_none.mp h.2
  set initBv := abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)
  have hT' : GTrace (.seq (emitAbiLoadPrologue hk)
      (lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles [] hk.body))
      initBv tr := by
    unfold lowerHKernelRaw at hT
    rwa [hNoHo] at hT
  obtain ⟨tr₀, tr₁, h₀, h₁, rfl⟩ := GTrace.seq_iff.1 hT'
  have hm₀ := emitAbiLoadPrologue_sinv hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ h₀
  have hTT₀ := TraceTaggedS.of_emptyFp (hk := hk) (ptrs := ptrs) (wgX := wgX) tr₀ initBv
    (h₀.ops_fp_empty hProMem)
  have hPh₀ := sTagsOk_map_priv (gtrace_noBarrier h₀ hProBar) .clean
  obtain ⟨tg₁, hTT₁, hPh₁, _⟩ :=
    HStmt.scalarWg_traced hwf hBound hk.body hBodyWf (fun _ h => h)
      (MProg.lockRun tr₀ initBv) tr₁ hm₀ h₁
  obtain ⟨phF, hOk₁, _⟩ := hPh₁ .clean (by decide)
  exact TraceTaggedS.drf (TraceTaggedS.append hTT₀ hTT₁) (sTagsOk_append hPh₀ hOk₁) hBound hSep

/-- Generic `LockTraceCert` constructor from any `BvWgGStmtWP (lowerHKernel hk).body` proof and
`hk.laneAsyncCheck NW = true`. -/
theorem lockTraceCert_of_scalar_wp {hk : HKernel} {NW : Nat}
    (hC : hk.laneAsyncCheck NW = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * (NW * 32) + NW * 32) < 2 ^ 32)
    (hSep : LaneWindowsSeparated hk NW ptrs wgX)
    {P : BvWorkgroupState NW 32 → Prop}
    (hWP : BvWgGStmtWP (lowerHKernel hk).body
      (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) P) :
    LockTraceCert (lowerHKernel hk)
      (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) P := by
  obtain ⟨tr, hT, hP⟩ := bvWgGStmtWP_gtrace hWP
  have hBody : (lowerHKernel hk).body = insertAutoSync hk.arch (lowerHKernelRaw hk) := rfl
  have hTRaw : GTrace (lowerHKernelRaw hk) _ tr :=
    (GTrace.insertAutoSync_iff hk.arch (lowerHKernelRaw hk) _ tr).1 (hBody ▸ hT)
  exact ⟨tr, hT,
    lowerHKernelRaw_scalar_trace_drf hC ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep hTRaw,
    hP⟩

end OpLean.High
