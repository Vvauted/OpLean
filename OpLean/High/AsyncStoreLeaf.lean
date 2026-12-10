/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.AsyncLoweringDefs
public import OpLean.High.AsyncTagged
public import OpLean.High.MultiWaveMatrixRefinement

/-!
# The `storeMatrixTile` Leaf at the Instruction Level (`OpLean.High.AsyncStoreLeaf`)

A `storeMatrixTile` leaf lowers to a memory-free, barrier-free address computation
(`emitMatrixStoreAddrSpec`) followed by eight `global_store` instructions separated by
`v_add` stride steps (`emitStoreMatrixElemsAux`). This file shows that, when the leaf passes
`storeLeafOk`, every trace of the lowered code is tagged (`TraceTagged`): the address part and the
stride steps carry the default tag, and each `global_store` carries the tag of its store site and
writes exactly the closed-form addresses `ptrs tid + matStoreWgRowByteOff …` of that site.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Generic Facts about Tags
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
/-- The default tag is justified for an operation with empty footprint. -/
private theorem storeLeaf_fpOk_empty {hk : HKernel} {NW : Nat}
    {sites : List (Nat × Nat × MatrixTileSpec)} {env : HMatUnrollEnv NW sites}
    (o : WaveOp 32) (S : BvWorkgroupState NW 32) (h : ∀ w : Fin NW, o.fp (S.waves w) = MemFp.empty) :
    ({} : MTag).FpOk hk NW env o S := by
  unfold MTag.FpOk TagFpOk
  simp only [MTag.tagged, fpOpAt, h, MemFp.empty, Bool.false_eq_true, ite_false]
  exact ⟨fun _ _ h => h, fun _ _ h => h, fun _ _ h => h, fun _ _ h => h⟩

omit [OpLean.Lang.HwFp] in
private theorem storeLeaf_tagged_append {hk : HKernel} {NW : Nat}
    {sites : List (Nat × Nat × MatrixTileSpec)} {env : HMatUnrollEnv NW sites}
    {tr₁ : MProg 32} {st : BvWorkgroupState NW 32} {tags₁ : List MTagItem}
    (h₁ : TraceTagged hk NW env tr₁ st tags₁) :
    ∀ {tr₂ : MProg 32} {tags₂ : List MTagItem},
      TraceTagged hk NW env tr₂ (MProg.lockRun tr₁ st) tags₂ →
      TraceTagged hk NW env (tr₁ ++ tr₂) st (tags₁ ++ tags₂) := by
  induction h₁ with
  | nil => exact fun h => h
  | barrier _ ih => exact fun h => .barrier (ih h)
  | op hfp _ ih =>
      intro _ _ h
      rw [MProg.lockRun_cons] at h
      exact .op hfp (ih h)

/-- A trace of memory-free instructions is tagged by default tags. -/
private theorem storeLeaf_tagged_private {hk : HKernel} {NW : Nat}
    {sites : List (Nat × Nat × MatrixTileSpec)} {env : HMatUnrollEnv NW sites} :
    ∀ (tr : MProg 32) (st : BvWorkgroupState NW 32),
      (∀ x ∈ tr, ∃ ins, x = MItem.op (instrOp ins) ∧ instrTouchesMem ins = false) →
      TraceTagged hk NW env tr st (tr.map (fun _ => MTagItem.op {}))
  | [], _, _ => .nil
  | x :: tr, st, h => by
      obtain ⟨ins, rfl, hm⟩ := h x List.mem_cons_self
      exact .op (storeLeaf_fpOk_empty _ _ (fun w => instrFp_of_not_touchesMem ins _ hm))
        (storeLeaf_tagged_private tr _ (fun y hy => h y (List.mem_cons_of_mem _ hy)))

-- ===========================================================================
-- 2. Straight-Line Memory-Free Programs
-- ===========================================================================

private theorem storeLeaf_straight_atom {NW : Nat} {s : GStmt} {ins : Cdna3Instr}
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

/-- Lock-step run of a straight-line program without memory instructions: every wave runs the
program on its own view, and every trace item is a memory-free instruction. -/
private theorem storeLeaf_straight {NW : Nat} :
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
          storeLeaf_straight_atom rfl (fun h => by cases h) rfl (fun _ => rfl) hck st tr h
  | sLoad a b c d =>
      exact fun _ hck st tr h =>
        storeLeaf_straight_atom rfl (fun h => by cases h) rfl (fun _ => rfl) hck st tr h
  | valu a b c d =>
      exact fun _ hck st tr h =>
        storeLeaf_straight_atom rfl (fun h => by cases h) rfl (fun _ => rfl) hck st tr h
  | valuOp a b c d =>
      exact fun _ hck st tr h =>
        storeLeaf_straight_atom rfl (fun h => by cases h) rfl (fun _ => rfl) hck st tr h
  | globalLoad a b c d e f g =>
      exact fun _ hck st tr h =>
        storeLeaf_straight_atom rfl (fun h => by cases h) rfl (fun _ => rfl) hck st tr h
  | ldsRead a b c d e f =>
      exact fun _ hck st tr h =>
        storeLeaf_straight_atom rfl (fun h => by cases h) rfl (fun _ => rfl) hck st tr h
  | dsSwizzle a b c =>
      exact fun _ hck st tr h =>
        storeLeaf_straight_atom rfl (fun h => by cases h) rfl (fun _ => rfl) hck st tr h
  | wmma a b c d e f g h =>
      exact fun _ hck st tr h =>
        storeLeaf_straight_atom rfl (fun h => by cases h) rfl (fun _ => rfl) hck st tr h
  | _ => intro hro; simp [IsStraightRO] at hro

-- ===========================================================================
-- 3. The Base Invariant and the Address Computation
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
private theorem storeLeaf_bv_ofNat_toNat (x : BitVec 32) : x = BitVec.ofNat 32 x.toNat := by
  apply BitVec.eq_of_toNat_eq
  simp

omit [OpLean.Lang.HwFp] in
/-- `MInv` without hoisted pointers is preserved when scalar registers `≤ 35` and `v0` are. -/
private theorem storeLeaf_minv_of_eq {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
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

/-- Value of the batch-row parameter used by `emitMatrixStoreAddrSpec_row_wg_execRO`. -/
private def storeLeafHeadRows (lay : MatrixTileSpec) (u32s : Nat → BitVec 32) : Nat :=
  match lay.rowMode with
  | .byWg => 0
  | .batchedWgY hp | .batchedLoop hp | .batchedZero hp => (u32s hp).toNat

/-- Closed form of one wave's registers after the address computation of a store leaf. -/
private theorem storeLeaf_addr_exec {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites)
    {tid ld : Nat} {lay : MatrixTileSpec} {live : Bool}
    (hOk : storeLeafOk hk NW tid ld lay = true) (st : BvWorkgroupState NW 32)
    (hM : MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY live st) (w : Fin NW) :
    (∀ s, s ≤ 35 → (execStraightRO (emitMatrixStoreAddrSpec lay ld) (waveView st w)).sgprs s =
      (st.waves w).sgprs s) ∧
    (execStraightRO (emitMatrixStoreAddrSpec lay ld) (waveView st w)).sgprs 37 =
      BitVec.ofNat 32 (8 * (env.u32s ld).toNat) ∧
    (∀ l : Fin 32, (execStraightRO (emitMatrixStoreAddrSpec lay ld) (waveView st w)).vgprs l 0 =
      (st.waves w).vgprs l 0) ∧
    (∀ l : Fin 32, (execStraightRO (emitMatrixStoreAddrSpec lay ld) (waveView st w)).vgprs l 4 =
      BitVec.ofNat 32 (matStoreWgRowByteOff (evalStoreRowBase lay env.wgX env.wgY NW env.u32s)
        (evalStoreColBase lay env.wgX NW) NW (env.u32s ld).toNat 0 lay w l)) := by
  simp only [storeLeafOk, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, and_assoc] at hOk
  obtain ⟨hNw1, hNwLe, hNwPow, hRows, hCols, hEb, hFs, hCta, hDivPos, hDivPow, hDivLe, hWrPos,
    hWrLe, hWrPow, hWcPos, hWcLe, hWcPow, hLd16, hLdLen, _hTid, hMode, _hCheck, _hNoBar⟩ := hOk
  have H := emitMatrixStoreAddrSpec_row_wg_execRO NW lay hNw1 hNwLe hNwPow hRows hCols hEb hFs hCta
    hDivPos hDivPow hDivLe hWrPos hWrLe hWrPow hWcPos hWcLe hWcPow ld env.wgX env.wgY
    (storeLeafHeadRows lay env.u32s) (env.u32s ld).toNat hLd16 w (waveView st w)
    (hM.wgX_eq w) (hM.wgY_eq w)
    (by
      simp only [waveView_sgprs, Nat.mod_eq_of_lt hLd16]
      exact (hM.u32s_eq w ld hLdLen).trans (storeLeaf_bv_ofNat_toNat _))
    (by
      rcases hRm : lay.rowMode with _ | hp | hp | hp
      · trivial
      all_goals
        simp only [hRm, Bool.and_eq_true, decide_eq_true_eq] at hMode
        refine ⟨hMode.1, ?_⟩
        simp only [storeLeafHeadRows, hRm, waveView_sgprs, Nat.mod_eq_of_lt hMode.1]
        exact (hM.u32s_eq w hp hMode.2).trans (storeLeaf_bv_ofNat_toNat _))
    (hM.lane_eq w)
  dsimp only at H
  obtain ⟨h1, h2, h3, _, h5⟩ := H
  refine ⟨fun s hs => h1 s (Or.inl hs), h2, h3, fun l => ?_⟩
  rw [h5 l]
  congr 2
  rcases hRm : lay.rowMode with _ | hp | hp | hp <;>
    simp [evalStoreRowBase, storeLeafHeadRows, hRm]

-- ===========================================================================
-- 4. The Store Loop
-- ===========================================================================

/-- State of the store loop before element `i`: base `MInv`, the row stride in `s37`, and the
byte offset of element `i` in `v4`. -/
private def storeLeafInv (hk : HKernel) (NW : Nat) (hs : MatrixAddrHoistSpec)
    {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites)
    (ld : Nat) (lay : MatrixTileSpec) (i : Nat) (S : BvWorkgroupState NW 32) : Prop :=
  MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY false S ∧
  (∀ w : Fin NW, (S.waves w).sgprs 37 = BitVec.ofNat 32 (8 * (env.u32s ld).toNat)) ∧
  (∀ w : Fin NW, ∀ l : Fin 32, (S.waves w).vgprs l 4 = BitVec.ofNat 32
    (matStoreWgRowByteOff (evalStoreRowBase lay env.wgX env.wgY NW env.u32s)
      (evalStoreColBase lay env.wgX NW) NW (env.u32s ld).toNat i lay w l))

omit [OpLean.Lang.HwFp] in
private theorem storeLeafInv_congr {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} {env : HMatUnrollEnv NW sites}
    {ld : Nat} {lay : MatrixTileSpec} {i : Nat} {S S' : BvWorkgroupState NW 32}
    (hw : ∀ w, S'.waves w = S.waves w) (h : storeLeafInv hk NW hs env ld lay i S) :
    storeLeafInv hk NW hs env ld lay i S' := by
  obtain ⟨hM, h37, h4⟩ := h
  refine ⟨⟨fun w => ?_, fun w => ?_, fun w idx hidx => ?_, fun w j hj => ?_, fun w l => ?_,
    fun h => absurd h Bool.false_ne_true⟩, fun w => ?_, fun w l => ?_⟩ <;> rw [hw w]
  · exact hM.wgX_eq w
  · exact hM.wgY_eq w
  · exact hM.ptrs_eq w idx hidx
  · exact hM.u32s_eq w j hj
  · exact hM.lane_eq w l
  · exact h37 w
  · exact h4 w l

/-- A `global_store` changes no register. -/
private theorem storeLeaf_store_waves {NW : Nat} (accBase i tid : Nat)
    (S : BvWorkgroupState NW 32) (w : Fin NW) :
    (MProg.lockRun [MItem.op (instrOp
      (.globalStore .b32 (GRegSpan.v (accBase + i) 1) 4 (physPtrSaddr tid) 0))] S).waves w =
      S.waves w :=
  MProg.lockRun_pres _ (fun p => p = S.waves w) (fun o ho => by
    obtain rfl := MItem.op.inj (List.mem_singleton.1 ho)
    exact fun v hv => hv) S w rfl

/-- The stride step `v4 := s37 + v4`. -/
private theorem storeLeaf_add_waves {NW : Nat} (S : BvWorkgroupState NW 32) (w : Fin NW) :
    (MProg.lockRun [MItem.op (instrOp (.vAluOp .add (GRegSpan.v 4 1)
      [.reg (GRegSpan.s 37 1), .reg (GRegSpan.v 4 1)]))] S).waves w =
      BvWavePriv.mk (S.waves w).sgprs
        (bvSetLaneReg (S.waves w).vgprs 4 (fun l => (S.waves w).sgprs 37 + (S.waves w).vgprs l 4))
        (S.waves w).agprs (S.waves w).scc := by
  rw [MProg.lockRun_instrOp_private _ rfl S]
  simp only [execBvInstr, bvWriteSpanDwords_vgpr1]
  rfl

private theorem storeLeaf_add_fp (p : BvWavePriv 32) :
    (instrOp (W := 32) (.vAluOp .add (GRegSpan.v 4 1)
      [.reg (GRegSpan.s 37 1), .reg (GRegSpan.v 4 1)])).fp p = MemFp.empty :=
  instrFp_of_not_touchesMem (.vAluOp .add (GRegSpan.v 4 1)
    [.reg (GRegSpan.s 37 1), .reg (GRegSpan.v 4 1)]) p rfl

/-- The tag of a store is justified: it writes exactly the closed-form addresses of element `i`
of its store site, and touches no other memory. -/
private theorem storeLeaf_store_fpOk {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} {env : HMatUnrollEnv NW sites}
    {tid ld : Nat} {lay : MatrixTileSpec} (accBase i : Nat)
    (hSite : (tid, ld, lay) ∈ sites) (hCanon : storeLayoutCanonical lay = true)
    (hTid : tid < hk.tensors.length) (hi : i < 8) {S : BvWorkgroupState NW 32}
    (hI : storeLeafInv hk NW hs env ld lay i S) :
    ({ hbmWrite? := some (tid, ld, lay) } : MTag).FpOk hk NW env
      (instrOp (.globalStore .b32 (GRegSpan.v (accBase + i) 1) 4 (physPtrSaddr tid) 0)) S := by
  obtain ⟨hM, _, hv4⟩ := hI
  have hB := env.hbmWriteBoundsOk tid ld lay hSite
  have hAddr : ∀ (w : Fin NW) (l : Fin 32),
      bvAddr64 ((S.waves w).sgprs (physPtrSaddr tid)) ((S.waves w).sgprs (physPtrSaddr tid + 1)) +
          BitVec.ofNat 64 0 + ((S.waves w).vgprs l 4).zeroExtend 64 + BitVec.ofNat 64 (4 * 0) =
        env.ptrs tid + BitVec.ofNat 64
          (matStoreWgRowByteOff (evalStoreRowBase lay env.wgX env.wgY NW env.u32s)
            (evalStoreColBase lay env.wgX NW) NW (env.u32s ld).toNat i lay w l) := by
    intro w l
    rw [hM.ptrs_eq w tid hTid, hv4 w l]
    have h32 := matStoreWgWaveEleRowHbm_lt64 l hi (hB.2.1 w)
    have h64 := lt_trans h32 (by decide : (2 : Nat) ^ 32 < 2 ^ 64)
    have hz : (BitVec.ofNat 32 (matStoreWgRowByteOff (evalStoreRowBase lay env.wgX env.wgY NW env.u32s)
        (evalStoreColBase lay env.wgX NW) NW (env.u32s ld).toNat i lay w l)).zeroExtend 64 =
        BitVec.ofNat 64 (matStoreWgRowByteOff (evalStoreRowBase lay env.wgX env.wgY NW env.u32s)
          (evalStoreColBase lay env.wgX NW) NW (env.u32s ld).toNat i lay w l) := by
      apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_setWidth, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
        Nat.mod_eq_of_lt h32, Nat.mod_eq_of_lt h64]
    rw [hz, Nat.mul_zero, BitVec.add_zero, BitVec.add_zero]
  have hW : ∀ (w : Fin NW) (a : BitVec 64),
      (instrFp (W := 32) (.globalStore .b32 (GRegSpan.v (accBase + i) 1) 4 (physPtrSaddr tid) 0)
        (S.waves w)).hbmW a →
      ∃ l : Fin 32, a = env.ptrs tid + BitVec.ofNat 64
          (matStoreWgRowByteOff (evalStoreRowBase lay env.wgX env.wgY NW env.u32s)
            (evalStoreColBase lay env.wgX NW) NW (env.u32s ld).toNat i lay w l) := by
    intro w a ha
    obtain ⟨l, d, hd, rfl⟩ := (instrFp_globalStore_hbmW _ _ _ _ _ _ a).1 ha
    have hd0 : d = 0 := by simp only [GWidth.dwords] at hd; omega
    subst hd0
    exact ⟨l, hAddr w l⟩
  unfold MTag.FpOk TagFpOk
  simp only [MTag.tagged, fpOpAt, instrOp, Bool.false_eq_true, ite_false]
  refine ⟨fun w a h => instrFp_globalStore_ldsW _ _ _ _ _ _ a h,
    fun w a h => instrFp_globalStore_ldsR _ _ _ _ _ _ a h, ⟨hCanon, hSite, ?_, ?_⟩, trivial⟩
  · rintro w a (h | h)
    · obtain ⟨l, rfl⟩ := hW w a h
      exact hB.2.2 i w l hi
    · exact absurd h (instrFp_globalStore_hbmR _ _ _ _ _ _ a)
  · rintro w a (h | h)
    · obtain ⟨l, rfl⟩ := hW w a h
      exact ⟨i, hi, l, rfl⟩
    · exact absurd h (instrFp_globalStore_hbmR _ _ _ _ _ _ a)

/-- **The store loop.** From element `i` on, a trace of the store loop is tagged with the store
tag (for each `global_store`) and the default tag (for each stride step), and base `MInv` holds
afterwards. -/
private theorem storeLeaf_loop {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites)
    {tid ld : Nat} {lay : MatrixTileSpec} (accBase e t : Nat)
    (hSite : (tid, ld, lay) ∈ sites) (hCanon : storeLayoutCanonical lay = true)
    (hTid : tid < hk.tensors.length) (hlen : hk.u32Params.length ≤ 16) :
    ∀ n i, i + n ≤ 8 → ∀ (S : BvWorkgroupState NW 32) (tr : MProg 32),
      storeLeafInv hk NW hs env ld lay i S →
      GTrace (emitStoreMatrixElemsAux accBase (physPtrSaddr tid) 37 e t i n) S tr →
      ∃ tags : List MTagItem, TraceTagged hk NW env tr S tags ∧
        (∀ x ∈ tags, x = MTagItem.op {} ∨ x = MTagItem.op { hbmWrite? := some (tid, ld, lay) }) ∧
        MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY false (MProg.lockRun tr S) := by
  intro n
  induction n with
  | zero =>
      intro i _ S tr hI h
      obtain rfl := GTrace.skip_iff.1 h
      exact ⟨[], .nil, fun x hx => (by cases hx), hI.1⟩
  | succ n ih =>
      intro i hi S tr hI h
      have hStoreTr : ∀ tr', GTrace (GStmt.globalStore (GRegSpan.v (accBase + i) 1) 4
          (physPtrSaddr tid) 0 .b32 t e) S tr' →
          tr' = [MItem.op (instrOp
            (.globalStore .b32 (GRegSpan.v (accBase + i) 1) 4 (physPtrSaddr tid) 0))] :=
        fun tr' h' => h'.atomic_inv rfl (fun h => by cases h) rfl
      have hFp := storeLeaf_store_fpOk accBase i hSite hCanon hTid (by omega) hI
      have hI1 := storeLeafInv_congr (storeLeaf_store_waves accBase i tid S) hI
      cases n with
      | zero =>
          obtain rfl := hStoreTr tr h
          exact ⟨[MTagItem.op { hbmWrite? := some (tid, ld, lay) }], .op hFp .nil,
            fun x hx => Or.inr (List.mem_singleton.1 hx), hI1.1⟩
      | succ m =>
          obtain ⟨tr₁, tr₂, h₁, h₂, rfl⟩ := GTrace.seq_iff.1 h
          obtain rfl := hStoreTr tr₁ h₁
          obtain ⟨tr₃, tr₄, h₃, h₄, rfl⟩ := GTrace.seq_iff.1 h₂
          obtain rfl := h₃.atomic_inv rfl (fun h => by cases h) rfl
          set S1 := MProg.lockRun [MItem.op (instrOp
            (.globalStore .b32 (GRegSpan.v (accBase + i) 1) 4 (physPtrSaddr tid) 0))] S with hS1
          have hw2 := storeLeaf_add_waves S1
          have hw1 : ∀ w, S1.waves w = S.waves w := storeLeaf_store_waves accBase i tid S
          obtain ⟨hM, h37, h4⟩ := hI
          have hI2 : storeLeafInv hk NW hs env ld lay (i + 1) (MProg.lockRun [MItem.op (instrOp
              (.vAluOp .add (GRegSpan.v 4 1) [.reg (GRegSpan.s 37 1), .reg (GRegSpan.v 4 1)]))] S1) := by
            refine ⟨storeLeaf_minv_of_eq hM hlen (fun w s _ => ?_) (fun w l => ?_), fun w => ?_,
              fun w l => ?_⟩
            · rw [hw2, hw1]
            · rw [hw2, hw1]
              simp [bvSetLaneReg]
            · rw [hw2, hw1]
              exact h37 w
            · rw [hw2, hw1]
              simp only [bvSetLaneReg_same]
              rw [h37 w, h4 w l, ← BitVec.ofNat_add]
              congr 1
              simp only [matStoreWgRowByteOff, wmmaRowOf]
              ring
          obtain ⟨tags, hT, hTags, hMF⟩ := ih (i + 1) (by omega) _ tr₄ hI2 h₄
          refine ⟨MTagItem.op { hbmWrite? := some (tid, ld, lay) } :: MTagItem.op {} :: tags,
            .op hFp (.op (storeLeaf_fpOk_empty _ _
              (fun w => storeLeaf_add_fp _)) hT), ?_, ?_⟩
          · intro x hx
            rcases List.mem_cons.1 hx with rfl | hx
            · exact Or.inr rfl
            rcases List.mem_cons.1 hx with rfl | hx
            · exact Or.inl rfl
            exact hTags x hx
          · rw [MProg.lockRun_append, MProg.lockRun_append]
            exact hMF

-- ===========================================================================
-- 5. Assembly
-- ===========================================================================

/-- Everything but the epoch-check part: a trace of a store leaf is tagged by default tags and
store tags of its site, and base `MInv` holds afterwards. -/
private theorem storeLeaf_traced_core {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites)
    (ctx : AsyncCtx hk NW hs)
    (srcAcc : TileReg) (tid ld perStoreElems perStoreTx : Nat) (width : GWidth)
    (lay : MatrixTileSpec) (li : List (Nat × Nat)) (live : Bool)
    (hOk : storeLeafOk hk NW tid ld lay = true)
    (hSite : (tid, ld, lay) ∈ sites)
    (hCanon : storeLayoutCanonical lay = true)
    (st : BvWorkgroupState NW 32) (tr : MProg 32)
    (hM : MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY live st)
    (h : GTrace (lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles li
      (.storeMatrixTile srcAcc tid ld perStoreElems perStoreTx width lay) hk.hoistMatrixAddrs) st tr) :
    ∃ tags : List MTagItem, TraceTagged hk NW env tr st tags ∧
      (∀ x ∈ tags, x = MTagItem.op {} ∨ x = MTagItem.op { hbmWrite? := some (tid, ld, lay) }) ∧
      MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY false (MProg.lockRun tr st) := by
  have hOk' := hOk
  simp only [storeLeafOk, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, and_assoc] at hOk'
  obtain ⟨-, -, -, -, -, -, hFs, -, -, -, -, -, -, -, -, -, -, -, -, hTid, -, hCheck, -⟩ := hOk'
  obtain ⟨trA, trE, hA, hE, rfl⟩ := GTrace.seq_iff.1 h
  obtain ⟨hA1, hA2⟩ :=
    storeLeaf_straight _ (emitMatrixStoreAddrSpec_straightRO lay ld) hCheck st trA hA
  have hI : storeLeafInv hk NW hs env ld lay 0 (MProg.lockRun trA st) := by
    rw [hA2]
    exact ⟨storeLeaf_minv_of_eq hM ctx.u32Len
        (fun w s hs => (storeLeaf_addr_exec env hOk st hM w).1 s hs)
        (fun w l => (storeLeaf_addr_exec env hOk st hM w).2.2.1 l),
      fun w => (storeLeaf_addr_exec env hOk st hM w).2.1,
      fun w l => (storeLeaf_addr_exec env hOk st hM w).2.2.2 l⟩
  obtain ⟨tagsE, hTE, hTagsE, hME⟩ := storeLeaf_loop env _ perStoreElems perStoreTx hSite hCanon
    hTid ctx.u32Len lay.fragStores 0 (by omega) _ trE hI hE
  refine ⟨trA.map (fun _ => MTagItem.op {}) ++ tagsE,
    storeLeaf_tagged_append (storeLeaf_tagged_private trA st hA1) hTE, ?_, ?_⟩
  · intro x hx
    rcases List.mem_append.1 hx with hx | hx
    · obtain ⟨y, _, rfl⟩ := List.mem_map.1 hx
      exact Or.inl rfl
    · exact hTagsE x hx
  · rw [MProg.lockRun_append]
    exact hME

/-- A `storeMatrixTile` leaf whose parameters pass `storeLeafOk` is traced: its eight
`global_store` instructions write exactly the closed-form addresses of its store site. -/
theorem asyncStoreLeaf_traced {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites)
    (ctx : AsyncCtx hk NW hs)
    (srcAcc : TileReg) (tid ld perStoreElems perStoreTx : Nat) (width : GWidth) (lay : MatrixTileSpec)
    (li : List (Nat × Nat)) (live : Bool)
    (hOk : storeLeafOk hk NW tid ld lay = true)
    (hSite : (tid, ld, lay) ∈ sites)
    (hCanon : storeLayoutCanonical lay = true) :
    LeafTraced hk NW hs env li live
      (.storeMatrixTile srcAcc tid ld perStoreElems perStoreTx width lay) := by
  intro st tr hM h
  obtain ⟨tags, hT, hTags, hMF⟩ := storeLeaf_traced_core env ctx srcAcc tid ld perStoreElems
    perStoreTx width lay li live hOk hSite hCanon st tr hM h
  refine ⟨tags, hT, TagSpec.storeMatrixTile (fun x hx => ?_), ?_⟩
  · rcases hTags x hx with rfl | rfl
    · exact ⟨{}, rfl, rfl, rfl, rfl, Or.inl rfl⟩
    · exact ⟨_, rfl, rfl, rfl, rfl, Or.inr rfl⟩
  · have hL : (live && !(HStmt.storeMatrixTile srcAcc tid ld perStoreElems perStoreTx width
        lay).hasStoreMatrixTile) = false := by
      simp [HStmt.hasStoreMatrixTile]
    rw [hL]
    exact hMF

end OpLean.High
