/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.IR.Scalar
public import OpLean.Compiler.IR.Frame
public import OpLean.Compiler.IR.RowLeaf

/-!
# The compositional lock-step simulation of the IR (`OpLean.Compiler.IR.Lockstep`)

ONE machine relation `TMatchesBv hk NW t bv` between the unified IR state `TState NW` and the
workgroup machine state (HBM, LDS, the SGPR ABI parameters incl. loop counters, the lane-id VGPR
and EVERY VGPR `≥ 8`, i.e. every scalar tile register and every matrix fragment / accumulator),
and ONE simulation theorem by induction over `HStmt`:

* `matLeaf_sim` — every matrix leaf (`tileZero`, `loadMatrixTile`, `storeMatrixTile`,
  `stageToSmem`, `loadFromSmem`, `tileMapElem`, `tileRowReduce16`, `tilePackBf16ToSmem`,
  `tileContract`): the per-construct case of `lowerHStmtRawAux_wgMatrix_refines_bvWgGStmtWP`,
  reused verbatim through the evaluator (`wgEval_sound`);
* `scalarLeaf_sim` — every scalar leaf (`loadTile`, `storeTile`, `tileMap`, `tileReduce`):
  the per-construct case of `lowerHStmtRawAux_refines_bvWgGStmtWP` (whose relation only tracks the
  scalar tile VGPRs), extended to the full relation by the register frame theorem
  `bvWgGStmtWP_frame` (the scalar lowering writes only `v[0..7]`, its destination VGPR and scratch
  SGPRs `s[36..39]`, `s[76..79]`); the float butterfly kinds include `fmax` (`v_max_f32`);
* `rowLeaf_sim` — the row-tile leaves `loadRows` / `storeRows` (several words per lane, row
  `wg_id_y`, any row stride incl. `0`), from the machine lemmas of `OpLean.Compiler.IR.RowLeaf`
  and the relation transport `TMatchesBv.of_frame`;
* `lowerHStmt_sim` — the structural cases (`seq`, `parGrid`, `condBranch`, `forLoop`,
  `pipelinedLoop`) over the one relation, for arbitrary mixtures of the leaves accepted by the
  decidable well-formedness check `mixWf`.

The target layer is `BvWgGStmtWP`, where both existing multi-wave lowerings land.
-/

@[expose] public section

namespace OpLean.Compiler.IR

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.Compiler.Language

set_option linter.concreteInstances false

-- ===========================================================================
-- 1. The unified machine relation
-- ===========================================================================

/-- **The unified machine relation** (multi-wave): HBM / LDS identity, workgroup ids, tensor
pointers, `u32` parameters and loop counters in their ABI SGPRs, lane ids in `v[0]`, and every
VGPR `≥ 8` equal to the IR register file (`wgY` only when the ABI enables it; the hoisted matrix
addresses `v[1..7]` when hoisting is live). -/
structure TMatchesBv (hk : HKernel) (NW : Nat) (t : TState NW) (bv : BvWorkgroupState NW 32)
    (hoistLive : Bool := false) : Prop where
  hbm_eq : bv.hbm = t.hbm
  lds_eq : bv.lds = t.lds
  wgX_eq : ∀ w : Fin NW, (bv.waves w).sgprs 2 = BitVec.ofNat 32 t.wgX
  wgY_eq : (buildAbiConfig hk).enableWgIdY = true →
    ∀ w : Fin NW, (bv.waves w).sgprs 3 = BitVec.ofNat 32 t.wgY
  ptrs_eq : ∀ w : Fin NW, ∀ idx, idx < hk.tensors.length →
    bvAddr64 ((bv.waves w).sgprs (physPtrSaddr idx)) ((bv.waves w).sgprs (physPtrSaddr idx + 1)) =
      t.ptrs idx
  u32s_eq : ∀ w : Fin NW, ∀ j, j < hk.u32Params.length → (bv.waves w).sgprs (20 + j) = t.u32s j
  loopIters_eq : ∀ w : Fin NW, ∀ id, id < 18 →
    (bv.waves w).sgprs (physLoopIterSgpr id) = t.loopIters id
  loopLims_eq : ∀ w : Fin NW, ∀ id, id < 18 →
    (bv.waves w).sgprs (physLoopLimSgpr id) = t.loopLims id
  lane_eq : ∀ w : Fin NW, ∀ l : Fin 32, (bv.waves w).vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)
  vregs_eq : ∀ w : Fin NW, ∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → (bv.waves w).vgprs l r = t.regs w l r
  hoist_ok : hoistLive = true → HoistAddrsOk hk NW t.toMat bv

/-- Invariant fields of a run (workgroup ids, pointers, parameters). -/
def TInv {NW : Nat} (t t' : TState NW) : Prop :=
  t'.wgX = t.wgX ∧ t'.wgY = t.wgY ∧ t'.ptrs = t.ptrs ∧ t'.u32s = t.u32s

theorem TInv.refl {NW : Nat} (t : TState NW) : TInv t t := ⟨rfl, rfl, rfl, rfl⟩

theorem TInv.trans {NW : Nat} {a b c : TState NW} (h1 : TInv a b) (h2 : TInv b c) : TInv a c :=
  ⟨h2.1.trans h1.1, h2.2.1.trans h1.2.1, h2.2.2.1.trans h1.2.2.1, h2.2.2.2.trans h1.2.2.2⟩

theorem TMatchesBv.scc {hk : HKernel} {NW : Nat} {t : TState NW} {bv : BvWorkgroupState NW 32}
    {hl : Bool} (b : Bool) (h : TMatchesBv hk NW t bv hl) : TMatchesBv hk NW t (setAllWavesScc bv b) hl :=
  ⟨h.hbm_eq, h.lds_eq, h.wgX_eq, h.wgY_eq, h.ptrs_eq, h.u32s_eq, h.loopIters_eq, h.loopLims_eq,
   h.lane_eq, h.vregs_eq, h.hoist_ok⟩

theorem TMatchesBv.dropHoist {hk : HKernel} {NW : Nat} {t : TState NW} {bv : BvWorkgroupState NW 32}
    {hl : Bool} (h : TMatchesBv hk NW t bv hl) : TMatchesBv hk NW t bv false :=
  ⟨h.hbm_eq, h.lds_eq, h.wgX_eq, h.wgY_eq, h.ptrs_eq, h.u32s_eq, h.loopIters_eq, h.loopLims_eq,
   h.lane_eq, h.vregs_eq, fun h => Bool.noConfusion h⟩

-- ===========================================================================
-- 2. Kernel-level conditions and the decidable well-formedness of mixed programs
-- ===========================================================================

/-- The kernel seen by the matrix per-construct lemmas (same arch / geometry / tensors /
parameters / staging tiles / hoisting; a dummy 2-D body, so that the kernel-level matrix gate does
not inspect the — possibly mixed — real body). -/
def matK (hk : HKernel) (NW : Nat) : HKernel :=
  { hk with body := .parGrid "ir" [.const 1, .const 1] NW .skip }

/-- The kernel seen by the scalar per-construct lemmas (word tensors, no staging tiles, no
hoisting, dummy body). -/
def scK (hk : HKernel) : HKernel :=
  { hk with tensors := hk.tensors.map (fun t => { t with elemBytes := 4 }), smemTiles := [],
            hoistMatrixAddrs := none, body := .skip }

theorem scK_ctaThreads (hk : HKernel) : (scK hk).ctaThreads = hk.ctaThreads := rfl
theorem scK_arch (hk : HKernel) : (scK hk).arch = hk.arch := rfl
theorem scK_tensors (hk : HKernel) :
    (scK hk).tensors = hk.tensors.map (fun t => { t with elemBytes := 4 }) := rfl

/-- Kernel-level conditions for matrix leaves. -/
def matKernelOk (hk : HKernel) (NW : Nat) : Bool :=
  (matK hk NW).wfForWgMatrixRefinement NW && (buildAbiConfig hk).enableWgIdY

/-- Kernel-level conditions for scalar leaves. -/
def scalarKernelOk (hk : HKernel) (NW : Nat) : Bool :=
  (scK hk).wfForRefinement NW 32 && hk.hoistMatrixAddrs.isNone

/-- Static loop-trip check. -/
def tripsOkB (u32Len : Nat) : GDimExpr → Bool
  | .const n => decide (n < 32768)
  | .param nm => decide (u32Len > 0) && !nm.isEmpty
  | _ => false

theorem tripsOkB_valid {u32Params : List String} {trips : GDimExpr}
    (h : tripsOkB u32Params.length trips = true) : ValidLoopTrips u32Params trips := by
  cases trips <;> simp_all [tripsOkB, ValidLoopTrips]

/-- Tensor `tid` holds 4-byte words. -/
def elem4 (tensors : List TensorLayout) (tid : Nat) : Bool :=
  match tensors[tid]? with
  | some t => t.elemBytes == 4
  | none => false

/-- Static conditions of a row-tile leaf over tile registers `r.id, …, r.id + k - 1` of tensor
`tid`: the registers are scalar tile registers (the physical map `8 + 4 · (id mod 40)`), the
tensor has an ABI pointer, the workgroup is `NW` waves of 32 lanes, and the ABI provides
`wg_id_y`. A store additionally needs its words pairwise distinct as 32-bit byte offsets
(`rowStoreOk`). -/
def rowLeafOk (hk : HKernel) (NW : Nat) (r : TileReg) (tid k : Nat) : Bool :=
  decide (r.id + k ≤ 40) && decide (tid < hk.tensors.length) && decide (hk.ctaThreads = NW * 32) &&
    (buildAbiConfig hk).enableWgIdY && decide (hk.u32Params.length ≤ 16)

/-- Row-tile store: `rowLeafOk` and the `k · 32 NW` words of the tile are distinct 32-bit byte
offsets (the address width of the `global_store` VGPR offset). -/
def rowStoreOk (hk : HKernel) (NW : Nat) (r : TileReg) (tid k : Nat) : Bool :=
  rowLeafOk hk NW r tid k && decide (4 * (k * (NW * 32)) ≤ 2 ^ 32) && decide (4 * (NW * 32) ≤ 2 ^ 32)

/-- Matrix leaves. -/
def isMatLeaf : HStmt → Bool
  | .tileZero _ | .loadMatrixTile .. | .storeMatrixTile .. | .stageToSmem .. | .loadFromSmem ..
  | .tileMapElem .. | .tileRowReduce16 .. | .tilePackBf16ToSmem .. | .tileContract .. => true
  | _ => false

/-- **Decidable well-formedness of (mixed) programs.** `mOk` / `sOk` are the kernel-level matrix /
scalar conditions; `allow` = "not inside a loop" (scalar HBM tiles and loops only there). -/
def mixWf (hk : HKernel) (NW : Nat) (mOk sOk : Bool) : Bool → HStmt → Bool
  | _, .skip => true
  | _, .syncThreads => true
  | allow, .seq a b => mixWf hk NW mOk sOk allow a && mixWf hk NW mOk sOk allow b
  | allow, .parGrid _ _ _ b => mixWf hk NW mOk sOk allow b
  | allow, .condBranch _ cid t e =>
      decide (cid < hk.u32Params.length) && decide (hk.u32Params.length ≤ 16) &&
        mixWf hk NW mOk sOk allow t &&
        mixWf hk NW mOk sOk allow e
  | allow, .forLoop _ iterId trips body =>
      allow && decide (iterId < 18) && decide (hk.u32Params.length ≤ 16) &&
        tripsOkB hk.u32Params.length trips && mixWf hk NW mOk sOk false body
  | allow, .pipelinedLoop _ iterId ht p s0 s1 e =>
      allow && decide (iterId < 18) && decide (hk.u32Params.length ≤ 16) &&
        tripsOkB hk.u32Params.length ht && mixWf hk NW mOk sOk false p && mixWf hk NW mOk sOk false s0 &&
        mixWf hk NW mOk sOk false s1 && mixWf hk NW mOk sOk false e
  | allow, .loadTile dst tid el tx w =>
      sOk && allow && (HStmt.loadTile dst tid el tx w).wfRef (Nat.log2 (NW * 32))
        hk.tensors.length hk.u32Params.length && elem4 hk.tensors tid
  | allow, .storeTile src tid el tx w =>
      sOk && allow && (HStmt.storeTile src tid el tx w).wfRef (Nat.log2 (NW * 32))
        hk.tensors.length hk.u32Params.length && elem4 hk.tensors tid
  | _, .tileMap dst op srcs fl =>
      sOk && (HStmt.tileMap dst op srcs fl).wfRef (Nat.log2 (NW * 32)) hk.tensors.length
        hk.u32Params.length
  | _, .tileReduce dst src kind fl stg =>
      sOk && (HStmt.tileReduce dst src kind fl stg).wfRef (Nat.log2 (NW * 32)) hk.tensors.length
        hk.u32Params.length
  | _, .loadRows dst tid _ k => rowLeafOk hk NW dst tid k
  | _, .storeRows src tid _ k => rowStoreOk hk NW src tid k
  | allow, s => mOk && isMatLeaf s &&
      s.wfWgMatRef NW hk.tensors.length hk.u32Params.length hk.smemTiles allow

-- ===========================================================================
-- 3. Matrix leaves
-- ===========================================================================

section Leaves

variable [OpLean.Lang.HwFp]

theorem run_matLeaf (hk : HKernel) (n : Nat) {s : HStmt} (hL : isMatLeaf s = true)
    (t : TState (n + 2)) : s.run hk (n + 2) t = (wgEval hk (n + 2) s t.toMat).map t.ofMat := by
  cases s <;> simp only [isMatLeaf, Bool.false_eq_true] at hL <;> rfl

theorem wgEval_matK (hk : HKernel) (NW : Nat) {s : HStmt} (hL : isMatLeaf s = true)
    (st : HWgMatrixState NW) : wgEval (matK hk NW) NW s st = wgEval hk NW s st := by
  cases s <;> simp only [isMatLeaf, Bool.false_eq_true] at hL <;> rfl

theorem wgEval_leaf_inv {hk : HKernel} {NW : Nat} {s : HStmt} (hL : isMatLeaf s = true)
    {st m : HWgMatrixState NW} (h : wgEval hk NW s st = some m) :
    m.wgX = st.wgX ∧ m.wgY = st.wgY ∧ m.ptrs = st.ptrs ∧ m.u32s = st.u32s ∧
      m.loopIters = st.loopIters ∧ m.loopLims = st.loopLims := by
  cases s <;> simp only [isMatLeaf, Bool.false_eq_true] at hL <;> simp only [wgEval] at h <;>
    (repeat' split at h) <;> (cases h <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩)

theorem TMatchesBv.toMatK {hk : HKernel} {NW : Nat} {t : TState NW} {bv : BvWorkgroupState NW 32}
    {hl : Bool} (h : TMatchesBv hk NW t bv hl) (hY : (buildAbiConfig hk).enableWgIdY = true) :
    HWgMatrixMatchesBv (matK hk NW) NW t.ptrs t.u32s t.toMat bv hl :=
  ⟨h.hbm_eq, h.lds_eq, h.wgX_eq, h.wgY_eq hY, h.ptrs_eq, h.u32s_eq, h.loopIters_eq,
   h.loopLims_eq, h.lane_eq, h.vregs_eq, rfl, rfl, h.hoist_ok⟩

theorem TMatchesBv.ofMatK {hk : HKernel} {NW : Nat} (t : TState NW) {m : HWgMatrixState NW}
    {bv : BvWorkgroupState NW 32} {hl : Bool}
    (h : HWgMatrixMatchesBv (matK hk NW) NW t.ptrs t.u32s m bv hl) :
    TMatchesBv hk NW (t.ofMat m) bv hl where
  hbm_eq := h.hbm_eq
  lds_eq := h.lds_eq
  wgX_eq := h.wgX_eq
  wgY_eq := fun _ => h.wgY_eq
  ptrs_eq := fun w idx hidx => by
    show _ = m.ptrs idx
    rw [h.ptrs_st]; exact h.ptrs_eq w idx hidx
  u32s_eq := fun w j hj => by
    show _ = m.u32s j
    rw [h.u32s_st]; exact h.u32s_eq w j hj
  loopIters_eq := h.loopIters_eq
  loopLims_eq := h.loopLims_eq
  lane_eq := h.lane_eq
  vregs_eq := h.vregs_eq
  hoist_ok := fun hh => by
    rw [TState.toMat_ofMat]; exact h.hoist_ok hh

/-- **Simulation of every matrix leaf** (reuses the matrix per-construct lemma). -/
theorem matLeaf_sim (hk : HKernel) (n : Nat) (hmK : matKernelOk hk (n + 2) = true)
    {s : HStmt} (hL : isMatLeaf s = true) (allow hoistLive : Bool)
    (hwfm : s.wfWgMatRef (n + 2) hk.tensors.length hk.u32Params.length hk.smemTiles allow = true)
    (hHo : match hk.hoistMatrixAddrs with
       | none => hoistLive = false
       | some hs => s.wfHoistSpec hs hk.smemTiles hoistLive = true)
    (t t' : TState (n + 2)) (hrun : s.run hk (n + 2) t = some t') (loopIters : List (Nat × Nat))
    (bv : BvWorkgroupState (n + 2) 32) (hm : TMatchesBv hk (n + 2) t bv hoistLive) :
    BvWgGStmtWP (lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles
        loopIters s hk.hoistMatrixAddrs) bv
      (fun bvF => TMatchesBv hk (n + 2) t' bvF (hoistLive && !s.hasStoreMatrixTile) ∧
        t'.loopLims = t.loopLims ∧ TInv t t') := by
  simp only [matKernelOk, Bool.and_eq_true] at hmK
  obtain ⟨hwf, hY⟩ := hmK
  rw [run_matLeaf hk n hL, Option.map_eq_some_iff] at hrun
  obtain ⟨m, hm', rfl⟩ := hrun
  have hE : HWgMatrixExecWP (matK hk (n + 2)) (n + 2) s t.toMat (· = m) :=
    wgEval_sound _ _ s _ _ (by rw [wgEval_matK hk (n + 2) hL]; exact hm')
  have hSim := lowerHStmtRawAux_wgMatrix_refines_bvWgGStmtWP (matK hk (n + 2)) t.ptrs t.u32s hwf
    allow hoistLive hwfm hHo hE loopIters bv (hm.toMatK hY)
  obtain ⟨h1, h2, h3, h4, _, h6⟩ := wgEval_leaf_inv hL hm'
  refine .mono hSim ?_
  rintro bvF ⟨hstF, hmF, _, rfl⟩
  exact ⟨TMatchesBv.ofMatK t hmF, h6, h1, h2, h3, h4⟩

-- ===========================================================================
-- 4. Scalar leaves
-- ===========================================================================

/-- SGPRs that the scalar lowering never writes (ABI parameters and loop counters). -/
def scalarProtS (x : Nat) : Prop := x < 36 ∨ (40 ≤ x ∧ x < 76)

theorem tensorByteShift_map4 (tensors : List TensorLayout) (tid : Nat) (w : GWidth)
    (h : elem4 tensors tid = true) :
    tensorByteShift (tensors.map (fun t => { t with elemBytes := 4 })) tid w =
      tensorByteShift tensors tid w := by
  unfold elem4 at h
  unfold tensorByteShift
  rw [List.getElem?_map]
  cases ht : tensors[tid]? with
  | none => simp [ht] at h
  | some t =>
      simp only [ht, beq_iff_eq] at h
      simp [TensorLayout.elemShift, h]

/-- Combining the scalar per-construct postcondition with the register frame. -/
theorem scalar_combine {hk : HKernel} {NW : Nat} {t t' : TState NW}
    {bv bvF : BvWorkgroupState NW 32} (V : Nat → Prop)
    (hm : TMatchesBv hk NW t bv false)
    (hW : HWgMatchesBv (scK hk) NW 32 t.ptrs t.u32s t'.toWg bvF)
    (hF : WgFrame V scalarProtS bv bvF)
    (hregs : ∀ w l r, V r → t'.regs w l r = t.regs w l r)
    (hV : ∀ r, 8 ≤ r → ¬ V r → ∃ k, k < 40 ∧ r = 8 + 4 * k)
    (hI : TInv t t') (hIt : t'.loopIters = t.loopIters) (hLl : t'.loopLims = t.loopLims) :
    TMatchesBv hk NW t' bvF false where
  hbm_eq := hW.hbm_eq
  lds_eq := hW.lds_eq
  wgX_eq := hW.wg_eq
  wgY_eq := fun hY w => by
    rw [(hF w).2 3 (by unfold scalarProtS; omega), hm.wgY_eq hY w, hI.2.1]
  ptrs_eq := fun w idx hidx => by
    rw [hW.ptrs_eq w idx (by simpa [scK] using hidx), hI.2.2.1]
  u32s_eq := fun w j hj => by
    rw [hW.u32s_eq w j hj, hI.2.2.2]
  loopIters_eq := fun w id hid => by
    rw [(hF w).2 _ (by unfold scalarProtS physLoopIterSgpr; omega), hm.loopIters_eq w id hid, hIt]
  loopLims_eq := fun w id hid => by
    rw [(hF w).2 _ (by unfold scalarProtS physLoopLimSgpr; omega), hm.loopLims_eq w id hid, hLl]
  lane_eq := hW.lane_eq
  vregs_eq := fun w l r hr => by
    by_cases hv : V r
    · rw [(hF w).1 l r hv, hm.vregs_eq w l r hr, hregs w l r hv]
    · obtain ⟨k, hk, rfl⟩ := hV r hr hv
      exact hW.tregs_eq w l k hk
  hoist_ok := fun h => Bool.noConfusion h

theorem TMatchesBv.toScK {hk : HKernel} {NW : Nat} {t : TState NW} {bv : BvWorkgroupState NW 32}
    (h : TMatchesBv hk NW t bv false) : HWgMatchesBv (scK hk) NW 32 t.ptrs t.u32s t.toWg bv where
  hbm_eq := h.hbm_eq
  lds_eq := h.lds_eq
  wg_eq := h.wgX_eq
  ptrs_eq := fun w idx hidx => h.ptrs_eq w idx (by simpa [scK] using hidx)
  u32s_eq := h.u32s_eq
  lane_eq := h.lane_eq
  tregs_eq := fun w l r _ => h.vregs_eq w l (8 + 4 * r) (by omega)
  ptrs_st := rfl
  u32s_st := rfl

/-- Scalar leaves. -/
def isScalarLeaf : HStmt → Bool
  | .loadTile .. | .storeTile .. | .tileMap .. | .tileReduce .. => true
  | _ => false

/-- **Simulation of every scalar leaf** (reuses the scalar per-construct lemma + frame). -/
theorem scalarLeaf_sim (hk : HKernel) (n : Nat) (mOk : Bool)
    (hsK : scalarKernelOk hk (n + 2) = true) {s : HStmt} (hS : isScalarLeaf s = true)
    (allow : Bool) (hwf : mixWf hk (n + 2) mOk true allow s = true)
    (t t' : TState (n + 2)) (hrun : s.run hk (n + 2) t = some t')
    (hB : 4 * (t.wgX * ((n + 2) * 32) + (n + 2) * 32) < 2 ^ 32)
    (loopIters : List (Nat × Nat)) (hLoop : allow = true → loopIters = [])
    (bv : BvWorkgroupState (n + 2) 32) (hm : TMatchesBv hk (n + 2) t bv false) :
    BvWgGStmtWP (lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles
        loopIters s hk.hoistMatrixAddrs) bv
      (fun bvF => TMatchesBv hk (n + 2) t' bvF false ∧ t'.loopLims = t.loopLims ∧ TInv t t') := by
  simp only [scalarKernelOk, Bool.and_eq_true] at hsK
  obtain ⟨hwfK, _⟩ := hsK
  cases s with
  | loadTile dst tid el tx w =>
      simp only [mixWf, Bool.true_and, Bool.and_eq_true] at hwf
      obtain ⟨⟨hA, hwr⟩, hel⟩ := hwf
      subst hA
      rw [hLoop rfl]
      have hwr' := hwr
      simp only [HStmt.wfRef, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq,
        decide_eq_true_eq] at hwr'
      obtain ⟨⟨⟨hdA, hd40⟩, _⟩, rfl⟩ := hwr'
      simp only [HStmt.run, leafStep, wgLeaf, Option.some.injEq] at hrun
      subst hrun
      have hExec := run_agree_wg (scK hk) n (.loadTile dst tid el tx .b32) rfl t _ rfl
      have hSim := lowerHStmtRawAux_refines_bvWgGStmtWP (scK hk) t.ptrs t.u32s hwfK
        (by simpa [scK] using hwr) hB hExec bv hm.toScK
      have hEq : lowerHStmtRawAux (scK hk).arch (scK hk).ctaThreads (scK hk).tensors
          (scK hk).u32Params (scK hk).smemTiles [] (.loadTile dst tid el tx .b32) =
          lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles []
            (.loadTile dst tid el tx .b32) hk.hoistMatrixAddrs := by
        simp only [lowerHStmtRawAux, emitGlobalTileAddr, scK_ctaThreads, scK_arch, scK_tensors,
          tensorByteShift_map4 _ _ _ hel]
      rw [← hEq]
      let V : Nat → Prop := fun r => 8 ≤ r ∧ r ≠ 8 + 4 * dst.id
      have hNo : NoWr V scalarProtS (lowerHStmtRawAux (scK hk).arch (scK hk).ctaThreads
          (scK hk).tensors (scK hk).u32Params (scK hk).smemTiles [] (.loadTile dst tid el tx .b32)) := by
        simp only [lowerHStmtRawAux, emitGlobalTileAddr, emitScalarMulConst, emitConst32, emitLoopOffsets,
          emitButterflyReduce, physTileReg, hdA, Bool.false_eq_true, if_false, ite_false, GRegSpan.v, GRegSpan.s]
        nowr
        all_goals first
          | (unfold scalarProtS; omega)
          | (intro r hr; simp only [V, Nat.mod_eq_of_lt hd40] at hr ⊢; omega)
      refine .mono (bvWgGStmtWP_frame hSim hNo) ?_
      rintro bvF ⟨⟨hstF, hmF, _, rfl⟩, hF⟩
      refine ⟨scalar_combine V hm hmF hF (fun w l r hr => ?_) (fun r hr hv => ?_)
        (TInv.refl _) rfl rfl, rfl, TInv.refl _⟩
      · simp only [setSReg, sReg]; exact if_neg hr.2
      · exact ⟨dst.id, hd40, by simp only [V, not_and, Decidable.not_not] at hv; exact hv hr⟩
  | storeTile src tid el tx w =>
      simp only [mixWf, Bool.true_and, Bool.and_eq_true] at hwf
      obtain ⟨⟨hA, hwr⟩, hel⟩ := hwf
      subst hA
      rw [hLoop rfl]
      have hwr' := hwr
      simp only [HStmt.wfRef, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq,
        decide_eq_true_eq] at hwr'
      obtain ⟨⟨⟨hsA, hs40⟩, _⟩, rfl⟩ := hwr'
      simp only [HStmt.run, leafStep, wgLeaf, Option.some.injEq] at hrun
      subst hrun
      have hExec := run_agree_wg (scK hk) n (.storeTile src tid el tx .b32) rfl t _ rfl
      have hSim := lowerHStmtRawAux_refines_bvWgGStmtWP (scK hk) t.ptrs t.u32s hwfK
        (by simpa [scK] using hwr) hB hExec bv hm.toScK
      have hEq : lowerHStmtRawAux (scK hk).arch (scK hk).ctaThreads (scK hk).tensors
          (scK hk).u32Params (scK hk).smemTiles [] (.storeTile src tid el tx .b32) =
          lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles []
            (.storeTile src tid el tx .b32) hk.hoistMatrixAddrs := by
        simp only [lowerHStmtRawAux, emitGlobalTileAddr, scK_ctaThreads, scK_arch, scK_tensors,
          tensorByteShift_map4 _ _ _ hel]
      rw [← hEq]
      let V : Nat → Prop := fun r => 8 ≤ r
      have hNo : NoWr V scalarProtS (lowerHStmtRawAux (scK hk).arch (scK hk).ctaThreads
          (scK hk).tensors (scK hk).u32Params (scK hk).smemTiles [] (.storeTile src tid el tx .b32)) := by
        simp only [lowerHStmtRawAux, emitGlobalTileAddr, emitScalarMulConst, emitConst32, emitLoopOffsets,
          emitButterflyReduce, physTileReg, hsA, Bool.false_eq_true, if_false, ite_false, GRegSpan.v, GRegSpan.s]
        nowr
        all_goals first
          | (unfold scalarProtS; omega)
          | (intro r hr; simp only [V, Nat.mod_eq_of_lt hs40] at hr ⊢; omega)
      refine .mono (bvWgGStmtWP_frame hSim hNo) ?_
      rintro bvF ⟨⟨hstF, hmF, _, rfl⟩, hF⟩
      refine ⟨scalar_combine V hm hmF hF (fun w l r hr => rfl) (fun r hr hv => absurd hr hv)
        (TInv.refl _) rfl rfl, rfl, TInv.refl _⟩
  | tileMap dst op srcs fl =>
      simp only [mixWf, Bool.true_and] at hwf
      have hwr' := hwf
      simp only [HStmt.wfRef, Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hwr'
      obtain ⟨⟨⟨_, hd40⟩, _⟩, _⟩ := hwr'
      simp only [HStmt.run, leafStep, wgLeaf, Option.some.injEq] at hrun
      subst hrun
      have hExec := run_agree_wg (scK hk) n (.tileMap dst op srcs fl) rfl t _ rfl
      have hSim := lowerHStmtRawAux_refines_bvWgGStmtWP (scK hk) t.ptrs t.u32s hwfK
        (by simpa [scK] using hwf) hB hExec bv hm.toScK
      have hEq : lowerHStmtRawAux (scK hk).arch (scK hk).ctaThreads (scK hk).tensors
          (scK hk).u32Params (scK hk).smemTiles [] (.tileMap dst op srcs fl) =
          lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles loopIters
            (.tileMap dst op srcs fl) hk.hoistMatrixAddrs := by
        simp only [lowerHStmtRawAux, scK_ctaThreads, scK_arch]
      rw [← hEq]
      let V : Nat → Prop := fun r => 8 ≤ r ∧ r ≠ 8 + 4 * dst.id
      have hNo : NoWr V scalarProtS (lowerHStmtRawAux (scK hk).arch (scK hk).ctaThreads
          (scK hk).tensors (scK hk).u32Params (scK hk).smemTiles [] (.tileMap dst op srcs fl)) := by
        simp only [lowerHStmtRawAux, emitGlobalTileAddr, emitScalarMulConst, emitConst32, emitLoopOffsets,
          emitButterflyReduce, physVec1, GRegSpan.v, GRegSpan.s]
        nowr
        all_goals first
          | (unfold scalarProtS; omega)
          | (intro r hr; simp only [V, Nat.mod_eq_of_lt hd40] at hr ⊢; omega)
      refine .mono (bvWgGStmtWP_frame hSim hNo) ?_
      rintro bvF ⟨⟨hstF, hmF, _, rfl⟩, hF⟩
      refine ⟨scalar_combine V hm hmF hF (fun w l r hr => ?_) (fun r hr hv => ?_)
        (TInv.refl _) rfl rfl, rfl, TInv.refl _⟩
      · simp only [setSReg, sReg]; exact if_neg hr.2
      · exact ⟨dst.id, hd40, by simp only [V, not_and, Decidable.not_not] at hv; exact hv hr⟩
  | tileReduce dst src kind fl stg =>
      simp only [mixWf, Bool.true_and] at hwf
      have hwr' := hwf
      simp only [HStmt.wfRef, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq,
        decide_eq_true_eq] at hwr'
      obtain ⟨⟨⟨⟨⟨_, _⟩, hd40⟩, _⟩, _⟩, _⟩ := hwr'
      simp only [HStmt.run, leafStep, wgLeaf, Option.some.injEq] at hrun
      subst hrun
      have hExec := run_agree_wg (scK hk) n (.tileReduce dst src kind fl stg) rfl t _ rfl
      have hSim := lowerHStmtRawAux_refines_bvWgGStmtWP (scK hk) t.ptrs t.u32s hwfK
        (by simpa [scK] using hwf) hB hExec bv hm.toScK
      have hEq : lowerHStmtRawAux (scK hk).arch (scK hk).ctaThreads (scK hk).tensors
          (scK hk).u32Params (scK hk).smemTiles [] (.tileReduce dst src kind fl stg) =
          lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles loopIters
            (.tileReduce dst src kind fl stg) hk.hoistMatrixAddrs := by
        simp only [lowerHStmtRawAux, scK_ctaThreads, scK_arch]
      rw [← hEq]
      let V : Nat → Prop := fun r => 8 ≤ r ∧ r ≠ 8 + 4 * dst.id
      have hNo : NoWr V scalarProtS (lowerHStmtRawAux (scK hk).arch (scK hk).ctaThreads
          (scK hk).tensors (scK hk).u32Params (scK hk).smemTiles [] (.tileReduce dst src kind fl stg)) := by
        simp only [lowerHStmtRawAux, emitGlobalTileAddr, emitScalarMulConst, emitConst32, emitLoopOffsets,
          emitButterflyReduce, physVec1, GRegSpan.v, GRegSpan.s]
        nowr
        all_goals first
          | (unfold scalarProtS; omega)
          | (intro r hr; simp only [V, Nat.mod_eq_of_lt hd40] at hr ⊢; omega)
      refine .mono (bvWgGStmtWP_frame hSim hNo) ?_
      rintro bvF ⟨⟨hstF, hmF, _, rfl⟩, hF⟩
      refine ⟨scalar_combine V hm hmF hF (fun w l r hr => ?_) (fun r hr hv => ?_)
        (TInv.refl _) rfl rfl, rfl, TInv.refl _⟩
      · simp only [setSReg, sReg]; exact if_neg hr.2
      · exact ⟨dst.id, hd40, by simp only [V, not_and, Decidable.not_not] at hv; exact hv hr⟩
  | _ => simp [isScalarLeaf] at hS

-- ===========================================================================
-- 4b. Row-tile leaves
-- ===========================================================================

/-- **Relation transport** across code that writes only the scratch SGPRs `s[36..39]` and VGPRs
`< 8` besides the IR-visible effect described by `t'`. -/
theorem TMatchesBv.of_frame {hk : HKernel} {NW : Nat} {t t' : TState NW}
    {bv bv' : BvWorkgroupState NW 32} (hm : TMatchesBv hk NW t bv false)
    (hU : hk.u32Params.length ≤ 16)
    (hh : bv'.hbm = t'.hbm) (hl : bv'.lds = t'.lds) (hI : TInv t t')
    (hIt : t'.loopIters = t.loopIters) (hLl : t'.loopLims = t.loopLims)
    (hS : ∀ w s, (s < 36 ∨ 39 < s) → (bv'.waves w).sgprs s = (bv.waves w).sgprs s)
    (h0 : ∀ w l, (bv'.waves w).vgprs l 0 = (bv.waves w).vgprs l 0)
    (hV : ∀ w l r, 8 ≤ r → (bv'.waves w).vgprs l r = t'.regs w l r) :
    TMatchesBv hk NW t' bv' false where
  hbm_eq := hh
  lds_eq := hl
  wgX_eq := fun w => by rw [hS w 2 (by omega), hm.wgX_eq w, hI.1]
  wgY_eq := fun hY w => by rw [hS w 3 (by omega), hm.wgY_eq hY w, hI.2.1]
  ptrs_eq := fun w idx hidx => by
    rw [hS w _ (by simp [physPtrSaddr]; omega), hS w _ (by simp [physPtrSaddr]; omega),
      hm.ptrs_eq w idx hidx, hI.2.2.1]
  u32s_eq := fun w j hj => by rw [hS w _ (by omega), hm.u32s_eq w j hj, hI.2.2.2]
  loopIters_eq := fun w id hid => by
    rw [hS w _ (by simp [physLoopIterSgpr]; omega), hm.loopIters_eq w id hid, hIt]
  loopLims_eq := fun w id hid => by
    rw [hS w _ (by simp [physLoopLimSgpr]; omega), hm.loopLims_eq w id hid, hLl]
  lane_eq := fun w l => by rw [h0 w l, hm.lane_eq w l]
  vregs_eq := hV
  hoist_ok := fun h => Bool.noConfusion h

/-- Row-tile leaves. -/
def isRowLeaf : HStmt → Bool
  | .loadRows .. | .storeRows .. => true
  | _ => false

/-- **Simulation of the row-tile leaves** (`loadRows` / `storeRows`). -/
theorem rowLeaf_sim (hk : HKernel) (n : Nat) (mOk sOk : Bool) {s : HStmt}
    (hS : isRowLeaf s = true) (allow : Bool) (hwf : mixWf hk (n + 2) mOk sOk allow s = true)
    (t t' : TState (n + 2)) (hrun : s.run hk (n + 2) t = some t')
    (loopIters : List (Nat × Nat)) (bv : BvWorkgroupState (n + 2) 32)
    (hm : TMatchesBv hk (n + 2) t bv false) :
    BvWgGStmtWP (lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles
        loopIters s hk.hoistMatrixAddrs) bv
      (fun bvF => TMatchesBv hk (n + 2) t' bvF false ∧ t'.loopLims = t.loopLims ∧ TInv t t') := by
  cases s with
  | loadRows dst tid rs k =>
      simp only [mixWf, rowLeafOk, Bool.and_eq_true, decide_eq_true_eq] at hwf
      obtain ⟨⟨⟨⟨hd, htid⟩, hcta⟩, hY⟩, hU⟩ := hwf
      simp only [HStmt.run, leafStep, wgLeaf, Option.some.injEq] at hrun
      subst hrun
      dsimp only [lowerHStmtRawAux]
      refine .mono (loadRows_wp rs tid dst.id k t.wgY (t.ptrs tid) hk.ctaThreads hcta hd bv t.regs
        (fun w => hm.wgY_eq hY w) (fun w => hm.ptrs_eq w tid htid) hm.lane_eq hm.vregs_eq) ?_
      rintro bvF ⟨f1, f2, _, f4, f5, f6⟩
      refine ⟨TMatchesBv.of_frame hm hU (by rw [f1, hm.hbm_eq]) (by rw [f2, hm.lds_eq])
        ⟨rfl, rfl, rfl, rfl⟩ rfl rfl f4 f5 (fun w l r hr => ?_), rfl, ⟨rfl, rfl, rfl, rfl⟩⟩
      rw [f6 w l r hr, hm.hbm_eq]
  | storeRows src tid rs k =>
      simp only [mixWf, rowStoreOk, rowLeafOk, Bool.and_eq_true, decide_eq_true_eq] at hwf
      obtain ⟨⟨⟨⟨⟨⟨hd, htid⟩, hcta⟩, hY⟩, hU⟩, _⟩, h4⟩ := hwf
      simp only [HStmt.run, leafStep, wgLeaf, Option.some.injEq] at hrun
      subst hrun
      dsimp only [lowerHStmtRawAux]
      refine .mono (storeRows_wp rs tid src.id k t.wgY (t.ptrs tid) hk.ctaThreads hcta
        (by rw [hcta]; exact h4) hd bv t.regs (fun w => hm.wgY_eq hY w)
        (fun w => hm.ptrs_eq w tid htid) hm.lane_eq hm.vregs_eq) ?_
      rintro bvF ⟨f1, f2, _, f4, f5⟩
      refine ⟨TMatchesBv.of_frame hm hU (by rw [f1, hm.hbm_eq]) (by rw [f2, hm.lds_eq])
        ⟨rfl, rfl, rfl, rfl⟩ rfl rfl f4 (fun w l => f5 w l 0 (by decide) (by decide))
        (fun w l r hr => ?_), rfl, ⟨rfl, rfl, rfl, rfl⟩⟩
      rw [f5 w l r (by omega) (by omega), hm.vregs_eq w l r hr]
  | _ => simp [isRowLeaf] at hS

end Leaves

-- ===========================================================================
-- 5. Loop bookkeeping
-- ===========================================================================

section Loops

variable [OpLean.Lang.HwFp]

theorem TMatchesBv.bump {hk : HKernel} {NW : Nat} {t : TState NW} {bv : BvWorkgroupState NW 32}
    {hl : Bool} {iterId : Nat} (hIterLt : iterId < 18) (hU : hk.u32Params.length ≤ 16)
    (h : TMatchesBv hk NW t bv hl) :
    TMatchesBv hk NW (t.incr iterId) (bumpAllWavesIter bv (physLoopIterSgpr iterId)) hl where
  hbm_eq := h.hbm_eq
  lds_eq := h.lds_eq
  wgX_eq := fun w => by
    simp only [bumpAllWavesIter,
      bvSetIdx_of_ne _ _ (show (2 : Nat) ≠ physLoopIterSgpr iterId by simp [physLoopIterSgpr]; omega)]
    exact h.wgX_eq w
  wgY_eq := fun hY w => by
    simp only [bumpAllWavesIter,
      bvSetIdx_of_ne _ _ (show (3 : Nat) ≠ physLoopIterSgpr iterId by simp [physLoopIterSgpr]; omega)]
    exact h.wgY_eq hY w
  ptrs_eq := fun w idx hidx => by
    simp only [bumpAllWavesIter,
      bvSetIdx_of_ne _ _ (show physPtrSaddr idx ≠ physLoopIterSgpr iterId by
        simp [physLoopIterSgpr, physPtrSaddr]; omega),
      bvSetIdx_of_ne _ _ (show physPtrSaddr idx + 1 ≠ physLoopIterSgpr iterId by
        simp [physLoopIterSgpr, physPtrSaddr]; omega)]
    exact h.ptrs_eq w idx hidx
  u32s_eq := fun w j hj => by
    have := h.u32s_eq w j hj
    by_cases hj' : 20 + j = physLoopIterSgpr iterId
    · simp only [bumpAllWavesIter, hj', bvSetIdx_same]
      exact absurd hj (by simp [physLoopIterSgpr] at hj'; omega)
    · simp only [bumpAllWavesIter, bvSetIdx_of_ne _ _ hj']
      exact this
  loopIters_eq := fun w id hid => by
    simp only [bumpAllWavesIter]
    by_cases heq : id = iterId
    · subst heq
      simp only [bvSetIdx_same, TState.incr, Nat.mod_eq_of_lt hid]
      rw [h.loopIters_eq w id hid]
    · have hne : physLoopIterSgpr id ≠ physLoopIterSgpr iterId := by
        simp [physLoopIterSgpr, Nat.mod_eq_of_lt hid, Nat.mod_eq_of_lt hIterLt]; omega
      have hneMod : id ≠ iterId % 18 := by rw [Nat.mod_eq_of_lt hIterLt]; exact heq
      simp only [bvSetIdx_of_ne _ _ hne, TState.incr, bvSetIdx_of_ne _ _ hneMod]
      exact h.loopIters_eq w id hid
  loopLims_eq := fun w id hid => by
    simp only [bumpAllWavesIter,
      bvSetIdx_of_ne _ _ (show physLoopLimSgpr id ≠ physLoopIterSgpr iterId by
        simp [physLoopLimSgpr, physLoopIterSgpr]; omega)]
    exact h.loopLims_eq w id hid
  lane_eq := h.lane_eq
  vregs_eq := h.vregs_eq
  hoist_ok := fun hL =>
    hoistAddrsOk_preserve rfl rfl rfl (fun _ _ _ _ _ => rfl) (h.hoist_ok hL)

theorem run_forLoop_inv {hk : HKernel} {NW : Nat} {tag : String} {iterId : Nat}
    {trips : GDimExpr} {body : HStmt} {t t' : TState NW}
    (h : (HStmt.forLoop tag iterId trips body).run hk NW t = some t') :
    ∃ sN, loopRun (fun i s => if s.loopIters iterId = BitVec.ofNat 32 i then
          (body.run hk NW s).map (TState.incr iterId) else none)
        (evalPipelinedLoopLim hk.u32Params t.u32s trips).toNat
        { t with
          loopIters := bvSetIdx t.loopIters (iterId % 18) 0#32
          loopLims := bvSetIdx t.loopLims (iterId % 18)
            (BitVec.ofNat 32 (evalPipelinedLoopLim hk.u32Params t.u32s trips).toNat) } = some sN ∧
      sN.loopIters iterId = BitVec.ofNat 32 (evalPipelinedLoopLim hk.u32Params t.u32s trips).toNat ∧
      sN = t' := by
  simp only [HStmt.run] at h
  split at h
  · rename_i sN hsN
    split at h
    · exact ⟨sN, hsN, ‹_›, Option.some.inj h⟩
    · cases h
  · cases h

theorem run_pipelinedLoop_inv {hk : HKernel} {NW : Nat} {tag : String} {iterId : Nat}
    {ht : GDimExpr} {prolog s0 s1 epilog : HStmt} {t t' : TState NW}
    (h : (HStmt.pipelinedLoop tag iterId ht prolog s0 s1 epilog).run hk NW t = some t') :
    t.loopIters iterId = 0#32 ∧ ∃ sP sN, prolog.run hk NW t = some sP ∧
      loopRun (fun i s => if s.loopIters iterId = BitVec.ofNat 32 i then
          ((s0.run hk NW s).bind (s1.run hk NW)).map (TState.incr iterId) else none)
        (t.loopLims iterId).toNat sP = some sN ∧
      sN.loopIters iterId = BitVec.ofNat 32 (t.loopLims iterId).toNat ∧
      epilog.run hk NW sN = some t' := by
  simp only [HStmt.run] at h
  split_ifs at h with hz
  · refine ⟨hz, ?_⟩
    split at h
    · cases h
    · rename_i sP hP
      split at h
      · rename_i sN hsN
        split_ifs at h with hc
        exact ⟨sP, sN, hP, hsN, hc, h⟩
      · cases h

theorem bv32_ofNat_toNat (x : BitVec 32) : BitVec.ofNat 32 x.toNat = x :=
  BitVec.eq_of_toNat_eq (by simp)

end Loops

-- ===========================================================================
-- 6. The compositional simulation theorem
-- ===========================================================================

section Main

variable [OpLean.Lang.HwFp]

/-- **Compositional lock-step simulation (multi-wave, `NW = n + 2`)**: for every statement
accepted by `mixWf` (arbitrary mixtures of scalar and matrix leaves under `seq`, `parGrid`,
`condBranch`, `forLoop`, `pipelinedLoop`), a successful run of the reference interpreter from `t`
to `t'` is simulated by the lowered code from every machine state related to `t` by the ONE
relation `TMatchesBv`, ending in a machine state related to `t'`. -/
theorem lowerHStmt_sim (hk : HKernel) (n : Nat) (mOk sOk : Bool)
    (hmK : mOk = true → matKernelOk hk (n + 2) = true)
    (hsK : sOk = true → scalarKernelOk hk (n + 2) = true) :
    ∀ (s : HStmt) (allow hoistLive : Bool), mixWf hk (n + 2) mOk sOk allow s = true →
      (match hk.hoistMatrixAddrs with
       | none => hoistLive = false
       | some hs => s.wfHoistSpec hs hk.smemTiles hoistLive = true) →
      ∀ (t t' : TState (n + 2)), s.run hk (n + 2) t = some t' →
      (sOk = true → 4 * (t.wgX * ((n + 2) * 32) + (n + 2) * 32) < 2 ^ 32) →
      ∀ (loopIters : List (Nat × Nat)), (allow = true → loopIters = []) →
      ∀ bv, TMatchesBv hk (n + 2) t bv hoistLive →
      BvWgGStmtWP (lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles
          loopIters s hk.hoistMatrixAddrs) bv
        (fun bvF => TMatchesBv hk (n + 2) t' bvF (hoistLive && !s.hasStoreMatrixTile) ∧
          (allow = false → t'.loopLims = t.loopLims) ∧ TInv t t') := by
  intro s
  induction s with
  | skip =>
      intro allow hl _ _ t t' hrun _ loopIters _ bv hm
      simp only [HStmt.run, Option.some.injEq] at hrun
      subst hrun
      exact .skip bv ⟨by simpa [HStmt.hasStoreMatrixTile] using hm, fun _ => rfl, TInv.refl _⟩
  | syncThreads =>
      intro allow hl _ _ t t' hrun _ loopIters _ bv hm
      simp only [HStmt.run, Option.some.injEq] at hrun
      subst hrun
      exact .barrier bv ⟨by simpa [HStmt.hasStoreMatrixTile] using hm, fun _ => rfl, TInv.refl _⟩
  | seq a b iha ihb =>
      intro allow hl hwf hHo t t' hrun hB loopIters hLoop bv hm
      simp only [mixWf, Bool.and_eq_true] at hwf
      simp only [HStmt.run, Option.bind_eq_some_iff] at hrun
      obtain ⟨t1, h1, h2⟩ := hrun
      have hHo1 : match hk.hoistMatrixAddrs with
          | none => hl = false
          | some hs => a.wfHoistSpec hs hk.smemTiles hl = true := by
        cases hHo' : hk.hoistMatrixAddrs with
        | none => rw [hHo'] at hHo; exact hHo
        | some hs =>
            rw [hHo'] at hHo
            simp only [HStmt.wfHoistSpec, Bool.and_eq_true] at hHo
            exact hHo.1
      have hHo2 : match hk.hoistMatrixAddrs with
          | none => (hl && !a.hasStoreMatrixTile) = false
          | some hs => b.wfHoistSpec hs hk.smemTiles (hl && !a.hasStoreMatrixTile) = true := by
        cases hHo' : hk.hoistMatrixAddrs with
        | none => rw [hHo'] at hHo; simp [hHo]
        | some hs =>
            rw [hHo'] at hHo
            simp only [HStmt.wfHoistSpec, Bool.and_eq_true] at hHo
            exact hHo.2
      refine .seq _ _ (iha allow hl hwf.1 hHo1 t t1 h1 hB loopIters hLoop bv hm) ?_
      rintro bv1 ⟨hm1, hl1, hi1⟩
      have hB1 : sOk = true → 4 * (t1.wgX * ((n + 2) * 32) + (n + 2) * 32) < 2 ^ 32 :=
        fun h => by rw [hi1.1]; exact hB h
      refine .mono (ihb allow _ hwf.2 hHo2 t1 t' h2 hB1 loopIters hLoop bv1 hm1) ?_
      rintro bvF ⟨hmF, hlF, hiF⟩
      have hLiveEq : ((hl && !a.hasStoreMatrixTile) && !b.hasStoreMatrixTile) =
          (hl && !(HStmt.seq a b).hasStoreMatrixTile) := by
        cases hl <;> cases h1 : a.hasStoreMatrixTile <;> cases h2 : b.hasStoreMatrixTile <;>
          simp [HStmt.hasStoreMatrixTile, h1, h2]
      rw [hLiveEq] at hmF
      exact ⟨hmF, fun hA => (hlF hA).trans (hl1 hA), hi1.trans hiF⟩
  | parGrid tag dims waves body ih =>
      intro allow hl hwf hHo t t' hrun hB loopIters hLoop bv hm
      simp only [mixWf] at hwf
      have hHoB : match hk.hoistMatrixAddrs with
          | none => hl = false
          | some hs => body.wfHoistSpec hs hk.smemTiles hl = true := by
        cases hHo' : hk.hoistMatrixAddrs <;> simp [hHo', HStmt.wfHoistSpec] at hHo ⊢ <;> exact hHo
      exact .ctaGrid (ih allow hl hwf hHoB t t' hrun hB loopIters hLoop bv hm)
  | condBranch tag cid th el iht ihe =>
      intro allow hl hwf hHo t t' hrun hB loopIters hLoop bv hm
      simp only [mixWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
      obtain ⟨⟨⟨hcid, _⟩, hwt⟩, hwe⟩ := hwf
      have hNone : hk.hoistMatrixAddrs = none ∧ hl = false := by
        cases hHo' : hk.hoistMatrixAddrs with
        | none => rw [hHo'] at hHo; exact ⟨rfl, hHo⟩
        | some hs => rw [hHo'] at hHo; simp [HStmt.wfHoistSpec] at hHo
      obtain ⟨hHoN, rfl⟩ := hNone
      have hHoSub : ∀ s' : HStmt, match hk.hoistMatrixAddrs with
          | none => false = false
          | some hs => s'.wfHoistSpec hs hk.smemTiles false = true := by
        intro s'; rw [hHoN]
      have hPhys : physCondSgpr hk.u32Params cid = 20 + cid := by simp [physCondSgpr, hcid]
      simp only [HStmt.run] at hrun
      by_cases hc : t.u32s cid ≠ 0#32
      · rw [if_pos hc] at hrun
        have hBv : ∀ w : Fin (n + 2),
            (bv.waves w).sgprs (physCondSgpr hk.u32Params cid) ≠ 0#32 := fun w => by
          rw [hPhys, hm.u32s_eq w cid hcid]; exact hc
        refine .ifScalar_true hBv (.mono (iht allow false hwt (hHoSub th) t t' hrun hB loopIters
          hLoop _ (hm.scc true)) ?_)
        rintro bvF ⟨hmF, hlF, hiF⟩
        exact ⟨by simpa using hmF, hlF, hiF⟩
      · rw [if_neg hc] at hrun
        have hBv : ∀ w : Fin (n + 2),
            (bv.waves w).sgprs (physCondSgpr hk.u32Params cid) = 0#32 := fun w => by
          rw [hPhys, hm.u32s_eq w cid hcid]; exact not_not.1 hc
        refine .ifScalar_false hBv (.mono (ihe allow false hwe (hHoSub el) t t' hrun hB loopIters
          hLoop _ (hm.scc false)) ?_)
        rintro bvF ⟨hmF, hlF, hiF⟩
        exact ⟨by simpa using hmF, hlF, hiF⟩
  | forLoop tag iterId trips body ih =>
      intro allow hl hwf hHo t t' hrun hB loopIters hLoop bv hm
      simp only [mixWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
      obtain ⟨⟨⟨⟨hA, hIterLt⟩, hU32Len⟩, hTripsOk⟩, hwB⟩ := hwf
      have hNone : hk.hoistMatrixAddrs = none ∧ hl = false := by
        cases hHo' : hk.hoistMatrixAddrs with
        | none => rw [hHo'] at hHo; exact ⟨rfl, hHo⟩
        | some hs => rw [hHo'] at hHo; simp [HStmt.wfHoistSpec] at hHo
      obtain ⟨hHoN, rfl⟩ := hNone
      have hHoSub : ∀ s' : HStmt, match hk.hoistMatrixAddrs with
          | none => false = false
          | some hs => s'.wfHoistSpec hs hk.smemTiles false = true := by
        intro s'; rw [hHoN]
      have hTr := tripsOkB_valid hTripsOk
      obtain ⟨sN, hsN, hiN, rfl⟩ := run_forLoop_inv hrun
      generalize hNdef : (evalPipelinedLoopLim hk.u32Params t.u32s trips).toNat = N at hsN hiN
      have hNlt : N < 2 ^ 32 := hNdef ▸ BitVec.isLt _
      have hLimN : evalPipelinedLoopLim hk.u32Params t.u32s trips = BitVec.ofNat 32 N := by
        rw [← hNdef, bv32_ofNat_toNat]
      dsimp only [lowerHStmtRawAux]
      refine .seq _ _ (bvWgGStmtWP_lift_ro (emitLoopInit_straightRO iterId trips hk.u32Params) bv) ?_
      intro bv1 hbv1
      subst hbv1
      let t0 : TState (n + 2) :=
        { t with
          loopIters := bvSetIdx t.loopIters (iterId % 18) 0#32
          loopLims := bvSetIdx t.loopLims (iterId % 18) (BitVec.ofNat 32 N) }
      have hEm := fun w => emitLoopInit_execRO hk.u32Params t.u32s hU32Len iterId hIterLt trips hTr
        (waveView bv w) t.loopLims (fun j hj => hm.u32s_eq w j hj) (fun id hid => hm.loopLims_eq w id hid)
      have hMatchInit : TMatchesBv hk (n + 2) t0
          { bv with waves := fun w => privOfWaveState (execStraightRO
            (emitLoopInit (physLoopIterSgpr iterId) (physLoopLimSgpr iterId) trips hk.u32Params)
            (waveView bv w)) } false :=
        { hbm_eq := hm.hbm_eq
          lds_eq := hm.lds_eq
          wgX_eq := fun w => by
            dsimp only [waves_privOf_sgprs, privOfWaveState] at hEm ⊢
            rw [(hEm w).2.1 2 (by omega)]; exact hm.wgX_eq w
          wgY_eq := fun hY w => by
            dsimp only [waves_privOf_sgprs, privOfWaveState] at hEm ⊢
            rw [(hEm w).2.1 3 (by omega)]; exact hm.wgY_eq hY w
          ptrs_eq := fun w idx hidx => by
            have h1 : physPtrSaddr idx + 1 < 40 := by simp [physPtrSaddr]; omega
            dsimp only [waves_privOf_sgprs, privOfWaveState] at hEm ⊢
            rw [(hEm w).2.1 _ (by omega), (hEm w).2.1 _ (by omega)]; exact hm.ptrs_eq w idx hidx
          u32s_eq := fun w j hj => by
            dsimp only [waves_privOf_sgprs, privOfWaveState] at hEm ⊢
            rw [(hEm w).2.1 _ (by omega)]; exact hm.u32s_eq w j hj
          loopIters_eq := fun w id hid => by
            dsimp only [waves_privOf_sgprs, privOfWaveState, t0] at hEm ⊢
            rw [(hEm w).2.2.1 id hid]
            by_cases heq : id = iterId
            · subst heq; simp [bvSetIdx, Nat.mod_eq_of_lt hid]
            · have hneMod : id ≠ iterId % 18 := by rw [Nat.mod_eq_of_lt hIterLt]; exact heq
              simp [heq, bvSetIdx_of_ne _ _ hneMod, waveView, hm.loopIters_eq w id hid]
          loopLims_eq := fun w id hid => by
            dsimp only [waves_privOf_sgprs, privOfWaveState, t0] at hEm ⊢
            rw [(hEm w).2.2.2 id hid, hLimN]
          lane_eq := fun w l => by
            dsimp only [waves_privOf_vgprs, privOfWaveState] at hEm ⊢
            rw [(hEm w).1]; exact hm.lane_eq w l
          vregs_eq := fun w l r hr => by
            dsimp only [waves_privOf_vgprs, privOfWaveState] at hEm ⊢
            rw [(hEm w).1]; exact hm.vregs_eq w l r hr
          hoist_ok := fun h => Bool.noConfusion h }
      let F := fun (i : Nat) (s : TState (n + 2)) =>
        if s.loopIters iterId = BitVec.ofNat 32 i then
          (body.run hk (n + 2) s).map (TState.incr iterId) else none
      let BvInv (i : Nat) (bv' : BvWorkgroupState (n + 2) 32) : Prop :=
        ∃ ti, loopRun F i t0 = some ti ∧ TMatchesBv hk (n + 2) ti bv' false ∧
          ti.loopLims iterId = BitVec.ofNat 32 N ∧ TInv t ti
      have hStep : ∀ i < N, ∀ ti, loopRun F i t0 = some ti →
          ti.loopIters iterId = BitVec.ofNat 32 i ∧ ∃ e, body.run hk (n + 2) ti = some e ∧
            loopRun F (i + 1) t0 = some (e.incr iterId) := by
        intro i hi ti hti
        obtain ⟨d, hFd, hd⟩ := loopRun_step_of_lt F t0 hsN hi hti
        simp only [F] at hFd
        split_ifs at hFd with hit
        rw [Option.map_eq_some_iff] at hFd
        obtain ⟨e, he, rfl⟩ := hFd
        exact ⟨hit, e, he, hd⟩
      refine .forRange BvInv N ⟨t0, rfl, hMatchInit, by simp [t0, bvSetIdx, Nat.mod_eq_of_lt hIterLt],
        ⟨rfl, rfl, rfl, rfl⟩⟩ ?_ ?_ ?_
      · intro i hi bv' ⟨ti, hti, hm', hl', _⟩ w
        rw [hm'.loopIters_eq w iterId hIterLt, (hStep i hi ti hti).1,
          hm'.loopLims_eq w iterId hIterLt, hl', bv32_ofNat_lt_eq i N (by omega) hNlt]
        exact hi
      · intro i hi bv' ⟨ti, hti, hm', hl', hI⟩
        obtain ⟨_, e, he, hd⟩ := hStep i hi ti hti
        have hBi : sOk = true → 4 * (ti.wgX * ((n + 2) * 32) + (n + 2) * 32) < 2 ^ 32 :=
          fun h => by rw [hI.1]; exact hB h
        refine .mono (ih false false hwB (hHoSub body) ti e he hBi
          (loopIters ++ [(physLoopIterSgpr iterId, hk.ctaThreads)]) (fun h => Bool.noConfusion h)
          (setAllWavesScc bv' true) (hm'.scc true)) ?_
        rintro bvN ⟨hmN, hlN, hiN⟩
        refine ⟨e.incr iterId, hd, TMatchesBv.bump hIterLt hU32Len (by simpa using hmN), ?_, hI.trans hiN⟩
        show e.loopLims iterId = _
        rw [hlN rfl, hl']
      · intro bv' ⟨ti, hti, hm', hl', hI⟩
        rw [hsN] at hti
        cases hti
        refine ⟨fun w => ?_, ⟨by simpa using hm'.scc false, fun hF => by simp [hA] at hF, hI⟩⟩
        rw [hm'.loopIters_eq w iterId hIterLt, hiN, hm'.loopLims_eq w iterId hIterLt, hl']
        exact fun hlt => Nat.lt_irrefl _ (BitVec.lt_def.mp hlt)
  | pipelinedLoop tag iterId ht prolog s0 s1 epilog ihP ih0 ih1 ihE =>
      intro allow hl hwf hHo t t' hrun hB loopIters hLoop bv hm
      simp only [mixWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
      obtain ⟨⟨⟨⟨⟨⟨⟨hA, hIterLt⟩, hU32Len⟩, _⟩, hwP⟩, hw0⟩, hw1⟩, hwE⟩ := hwf
      have hSubLive :
          (match hk.hoistMatrixAddrs with
           | none => hl = false
           | some hs => prolog.wfHoistSpec hs hk.smemTiles hl = true) ∧
          (match hk.hoistMatrixAddrs with
           | none => hl = false
           | some hs => s0.wfHoistSpec hs hk.smemTiles hl = true) ∧
          (match hk.hoistMatrixAddrs with
           | none => hl = false
           | some hs => s1.wfHoistSpec hs hk.smemTiles hl = true) ∧
          (match hk.hoistMatrixAddrs with
           | none => hl = false
           | some hs => epilog.wfHoistSpec hs hk.smemTiles hl = true) ∧
          ((hl && !prolog.hasStoreMatrixTile) = hl) ∧
          ((hl && !s0.hasStoreMatrixTile) = hl) ∧
          ((hl && !s1.hasStoreMatrixTile) = hl) ∧
          ((hl && !epilog.hasStoreMatrixTile) = hl) ∧
          ((hl && !(HStmt.pipelinedLoop tag iterId ht prolog s0 s1 epilog).hasStoreMatrixTile) = hl) := by
        cases hHo' : hk.hoistMatrixAddrs with
        | none =>
            rw [hHo'] at hHo; subst hHo
            simp [HStmt.hasStoreMatrixTile]
        | some hs =>
            rw [hHo'] at hHo
            simp only [HStmt.wfHoistSpec, Bool.and_eq_true, Bool.not_eq_true'] at hHo
            rcases hHo with ⟨⟨⟨⟨⟨⟨⟨⟨hLive, hp0⟩, hs0⟩, hs1⟩, he0⟩, hwp⟩, hws0⟩, hws1⟩, hwe⟩
            subst hLive
            simp [hp0, hs0, hs1, he0, hwp, hws0, hws1, hwe, HStmt.hasStoreMatrixTile]
      rcases hSubLive with ⟨hHoPr, hHoS0, hHoS1, hHoEp, hEqPr, hEqS0, hEqS1, hEqEp, hEqLoop⟩
      obtain ⟨hz, sP, sN, hP, hsN, hiN, hEp⟩ := run_pipelinedLoop_inv hrun
      generalize hNdef : (t.loopLims iterId).toNat = N at hsN hiN
      have hNlt : N < 2 ^ 32 := hNdef ▸ BitVec.isLt _
      have hLimN : t.loopLims iterId = BitVec.ofNat 32 N := by rw [← hNdef, bv32_ofNat_toNat]
      dsimp only [lowerHStmtRawAux]
      let F := fun (i : Nat) (s : TState (n + 2)) =>
        if s.loopIters iterId = BitVec.ofNat 32 i then
          ((s0.run hk (n + 2) s).bind (s1.run hk (n + 2))).map (TState.incr iterId) else none
      let nextLoops := loopIters ++ [(physLoopIterSgpr iterId, hk.ctaThreads)]
      have hBs : ∀ x : TState (n + 2), TInv t x →
          sOk = true → 4 * (x.wgX * ((n + 2) * 32) + (n + 2) * 32) < 2 ^ 32 :=
        fun x hx h => by rw [hx.1]; exact hB h
      have hStep : ∀ i < N, ∀ ti, loopRun F i sP = some ti →
          ti.loopIters iterId = BitVec.ofNat 32 i ∧ ∃ tm e, s0.run hk (n + 2) ti = some tm ∧
            s1.run hk (n + 2) tm = some e ∧ loopRun F (i + 1) sP = some (e.incr iterId) := by
        intro i hi ti hti
        obtain ⟨d, hFd, hd⟩ := loopRun_step_of_lt F sP hsN hi hti
        simp only [F] at hFd
        split_ifs at hFd with hit
        rw [Option.map_eq_some_iff] at hFd
        obtain ⟨e, he, rfl⟩ := hFd
        rw [Option.bind_eq_some_iff] at he
        obtain ⟨tm, htm, he⟩ := he
        exact ⟨hit, tm, e, htm, he, hd⟩
      let BvInv (i : Nat) (bv' : BvWorkgroupState (n + 2) 32) : Prop :=
        ∃ ti, loopRun F i sP = some ti ∧ TMatchesBv hk (n + 2) ti bv' hl ∧
          ti.loopLims = t.loopLims ∧ TInv t ti
      let BvMid (i : Nat) (bv' : BvWorkgroupState (n + 2) 32) : Prop :=
        ∃ ti tm, loopRun F i sP = some ti ∧ s0.run hk (n + 2) ti = some tm ∧
          TMatchesBv hk (n + 2) tm bv' hl ∧ tm.loopLims = t.loopLims ∧ TInv t tm
      have hPrWP := ihP false hl hwP hHoPr t sP hP hB loopIters (fun h => Bool.noConfusion h) bv hm
      refine .pingPong BvInv BvMid N (.mono hPrWP ?_) ?_ ?_ ?_ ?_ ?_
      · rintro bvM ⟨hmM, hlM, hiM⟩
        rw [hEqPr] at hmM
        exact ⟨sP, rfl, hmM, hlM rfl, hiM⟩
      · intro i hi bv' ⟨ti, hti, hm', hl', _⟩ w
        rw [hm'.loopIters_eq w iterId hIterLt, (hStep i hi ti hti).1,
          hm'.loopLims_eq w iterId hIterLt, hl', hLimN, bv32_ofNat_lt_eq i N (by omega) hNlt]
        exact hi
      · intro i hi bv' ⟨ti, hti, hm', hl', hI⟩
        obtain ⟨_, tm, e, htm, _, _⟩ := hStep i hi ti hti
        refine .mono (ih0 false hl hw0 hHoS0 ti tm htm (hBs ti hI) nextLoops
          (fun h => Bool.noConfusion h) (setAllWavesScc bv' true) (hm'.scc true)) ?_
        rintro bvM ⟨hmM, hlM, hiM⟩
        rw [hEqS0] at hmM
        exact ⟨ti, tm, hti, htm, hmM, (hlM rfl).trans hl', hI.trans hiM⟩
      · intro i hi bv' bvM _ ⟨ti, tm, hti, htm, hmM, hlM, hiM⟩
        obtain ⟨_, tm', e, htm', he, hd⟩ := hStep i hi ti hti
        rw [htm] at htm'
        cases htm'
        refine .mono (ih1 false hl hw1 hHoS1 tm e he (hBs tm hiM) nextLoops
          (fun h => Bool.noConfusion h) bvM hmM) ?_
        rintro bvN ⟨hmN, hlN, hiN⟩
        rw [hEqS1] at hmN
        exact ⟨e.incr iterId, hd, TMatchesBv.bump hIterLt hU32Len hmN, (hlN rfl).trans hlM, hiM.trans hiN⟩
      · intro bv' ⟨ti, hti, hm', hl', _⟩ w
        rw [hsN] at hti
        cases hti
        rw [hm'.loopIters_eq w iterId hIterLt, hiN, hm'.loopLims_eq w iterId hIterLt, hl', hLimN]
        exact fun hlt => Nat.lt_irrefl _ (BitVec.lt_def.mp hlt)
      · intro bvN ⟨ti, hti, hm', hl', hI⟩
        rw [hsN] at hti
        cases hti
        refine .mono (ihE false hl hwE hHoEp sN t' hEp (hBs sN hI) loopIters
          (fun h => Bool.noConfusion h) (setAllWavesScc bvN false) (hm'.scc false)) ?_
        rintro bvF ⟨hmF, hlF, hiF⟩
        rw [hEqEp, ← hEqLoop] at hmF
        exact ⟨hmF, fun _ => (hlF rfl).trans hl', hI.trans hiF⟩
  | loadTile dst tid el tx w =>
      intro allow hl hwf hHo t t' hrun hB loopIters hLoop bv hm
      have hsOk : sOk = true := by simp only [mixWf, Bool.and_eq_true] at hwf; exact hwf.1.1.1
      have hHoN : hl = false := by
        cases hHo' : hk.hoistMatrixAddrs with
        | none => rw [hHo'] at hHo; exact hHo
        | some hs => rw [hHo'] at hHo; simp [HStmt.wfHoistSpec] at hHo
      subst hHoN
      rw [hsOk] at hwf
      refine .mono (scalarLeaf_sim hk n mOk (hsK hsOk) rfl allow hwf t t' hrun (hB hsOk) loopIters
        hLoop bv hm) ?_
      rintro bvF ⟨hmF, hlF, hiF⟩
      exact ⟨hmF, fun _ => hlF, hiF⟩
  | storeTile src tid el tx w =>
      intro allow hl hwf hHo t t' hrun hB loopIters hLoop bv hm
      have hsOk : sOk = true := by simp only [mixWf, Bool.and_eq_true] at hwf; exact hwf.1.1.1
      have hHoN : hl = false := by
        cases hHo' : hk.hoistMatrixAddrs with
        | none => rw [hHo'] at hHo; exact hHo
        | some hs => rw [hHo'] at hHo; simp [HStmt.wfHoistSpec] at hHo
      subst hHoN
      rw [hsOk] at hwf
      refine .mono (scalarLeaf_sim hk n mOk (hsK hsOk) rfl allow hwf t t' hrun (hB hsOk) loopIters
        hLoop bv hm) ?_
      rintro bvF ⟨hmF, hlF, hiF⟩
      exact ⟨hmF, fun _ => hlF, hiF⟩
  | tileMap dst op srcs fl =>
      intro allow hl hwf hHo t t' hrun hB loopIters hLoop bv hm
      have hsOk : sOk = true := by simp only [mixWf, Bool.and_eq_true] at hwf; exact hwf.1
      have hHoN : hl = false := by
        cases hHo' : hk.hoistMatrixAddrs with
        | none => rw [hHo'] at hHo; exact hHo
        | some hs => rw [hHo'] at hHo; simp [HStmt.wfHoistSpec] at hHo
      subst hHoN
      rw [hsOk] at hwf
      refine .mono (scalarLeaf_sim hk n mOk (hsK hsOk) rfl allow hwf t t' hrun (hB hsOk) loopIters
        hLoop bv hm) ?_
      rintro bvF ⟨hmF, hlF, hiF⟩
      exact ⟨hmF, fun _ => hlF, hiF⟩
  | tileReduce dst src kind fl stg =>
      intro allow hl hwf hHo t t' hrun hB loopIters hLoop bv hm
      have hsOk : sOk = true := by simp only [mixWf, Bool.and_eq_true] at hwf; exact hwf.1
      have hHoN : hl = false := by
        cases hHo' : hk.hoistMatrixAddrs with
        | none => rw [hHo'] at hHo; exact hHo
        | some hs => rw [hHo'] at hHo; simp [HStmt.wfHoistSpec] at hHo
      subst hHoN
      rw [hsOk] at hwf
      refine .mono (scalarLeaf_sim hk n mOk (hsK hsOk) rfl allow hwf t t' hrun (hB hsOk) loopIters
        hLoop bv hm) ?_
      rintro bvF ⟨hmF, hlF, hiF⟩
      exact ⟨hmF, fun _ => hlF, hiF⟩
  | tileZero dst =>
      intro allow hl hwf hHo t t' hrun _ loopIters _ bv hm
      have hw := hwf
      simp only [mixWf, Bool.and_eq_true] at hw
      refine .mono (matLeaf_sim hk n (hmK hw.1.1) rfl allow hl hw.2 hHo t t' hrun loopIters bv hm) ?_
      rintro bvF ⟨hmF, hlF, hiF⟩
      exact ⟨hmF, fun _ => hlF, hiF⟩
  | loadMatrixTile =>
      intro allow hl hwf hHo t t' hrun _ loopIters _ bv hm
      have hw := hwf
      simp only [mixWf, Bool.and_eq_true] at hw
      refine .mono (matLeaf_sim hk n (hmK hw.1.1) rfl allow hl hw.2 hHo t t' hrun loopIters bv hm) ?_
      rintro bvF ⟨hmF, hlF, hiF⟩
      exact ⟨hmF, fun _ => hlF, hiF⟩
  | storeMatrixTile =>
      intro allow hl hwf hHo t t' hrun _ loopIters _ bv hm
      have hw := hwf
      simp only [mixWf, Bool.and_eq_true] at hw
      refine .mono (matLeaf_sim hk n (hmK hw.1.1) rfl allow hl hw.2 hHo t t' hrun loopIters bv hm) ?_
      rintro bvF ⟨hmF, hlF, hiF⟩
      exact ⟨hmF, fun _ => hlF, hiF⟩
  | stageToSmem =>
      intro allow hl hwf hHo t t' hrun _ loopIters _ bv hm
      have hw := hwf
      simp only [mixWf, Bool.and_eq_true] at hw
      refine .mono (matLeaf_sim hk n (hmK hw.1.1) rfl allow hl hw.2 hHo t t' hrun loopIters bv hm) ?_
      rintro bvF ⟨hmF, hlF, hiF⟩
      exact ⟨hmF, fun _ => hlF, hiF⟩
  | loadFromSmem =>
      intro allow hl hwf hHo t t' hrun _ loopIters _ bv hm
      have hw := hwf
      simp only [mixWf, Bool.and_eq_true] at hw
      refine .mono (matLeaf_sim hk n (hmK hw.1.1) rfl allow hl hw.2 hHo t t' hrun loopIters bv hm) ?_
      rintro bvF ⟨hmF, hlF, hiF⟩
      exact ⟨hmF, fun _ => hlF, hiF⟩
  | tileMapElem =>
      intro allow hl hwf hHo t t' hrun _ loopIters _ bv hm
      have hw := hwf
      simp only [mixWf, Bool.and_eq_true] at hw
      refine .mono (matLeaf_sim hk n (hmK hw.1.1) rfl allow hl hw.2 hHo t t' hrun loopIters bv hm) ?_
      rintro bvF ⟨hmF, hlF, hiF⟩
      exact ⟨hmF, fun _ => hlF, hiF⟩
  | tileRowReduce16 =>
      intro allow hl hwf hHo t t' hrun _ loopIters _ bv hm
      have hw := hwf
      simp only [mixWf, Bool.and_eq_true] at hw
      refine .mono (matLeaf_sim hk n (hmK hw.1.1) rfl allow hl hw.2 hHo t t' hrun loopIters bv hm) ?_
      rintro bvF ⟨hmF, hlF, hiF⟩
      exact ⟨hmF, fun _ => hlF, hiF⟩
  | tilePackBf16ToSmem =>
      intro allow hl hwf hHo t t' hrun _ loopIters _ bv hm
      have hw := hwf
      simp only [mixWf, Bool.and_eq_true] at hw
      refine .mono (matLeaf_sim hk n (hmK hw.1.1) rfl allow hl hw.2 hHo t t' hrun loopIters bv hm) ?_
      rintro bvF ⟨hmF, hlF, hiF⟩
      exact ⟨hmF, fun _ => hlF, hiF⟩
  | tileContract =>
      intro allow hl hwf hHo t t' hrun _ loopIters _ bv hm
      have hw := hwf
      simp only [mixWf, Bool.and_eq_true] at hw
      refine .mono (matLeaf_sim hk n (hmK hw.1.1) rfl allow hl hw.2 hHo t t' hrun loopIters bv hm) ?_
      rintro bvF ⟨hmF, hlF, hiF⟩
      exact ⟨hmF, fun _ => hlF, hiF⟩
  | loadTileTail => intro _ _ hwf; simp [mixWf, isMatLeaf] at hwf
  | storeTileTail => intro _ _ hwf; simp [mixWf, isMatLeaf] at hwf
  | tileScan => intro _ _ hwf; simp [mixWf, isMatLeaf] at hwf
  | loadRows dst tid rs k =>
      intro allow hl hwf hHo t t' hrun _ loopIters _ bv hm
      have hHoN : hl = false := by
        cases hHo' : hk.hoistMatrixAddrs with
        | none => rw [hHo'] at hHo; exact hHo
        | some hs => rw [hHo'] at hHo; simp [HStmt.wfHoistSpec] at hHo
      subst hHoN
      refine .mono (rowLeaf_sim hk n mOk sOk rfl allow hwf t t' hrun loopIters bv hm) ?_
      rintro bvF ⟨hmF, hlF, hiF⟩
      exact ⟨by simpa [HStmt.hasStoreMatrixTile] using hmF, fun _ => hlF, hiF⟩
  | storeRows src tid rs k =>
      intro allow hl hwf hHo t t' hrun _ loopIters _ bv hm
      have hHoN : hl = false := by
        cases hHo' : hk.hoistMatrixAddrs with
        | none => rw [hHo'] at hHo; exact hHo
        | some hs => rw [hHo'] at hHo; simp [HStmt.wfHoistSpec] at hHo
      subst hHoN
      refine .mono (rowLeaf_sim hk n mOk sOk rfl allow hwf t t' hrun loopIters bv hm) ?_
      rintro bvF ⟨hmF, hlF, hiF⟩
      exact ⟨by simpa [HStmt.hasStoreMatrixTile] using hmF, fun _ => hlF, hiF⟩

end Main

end OpLean.Compiler.IR
