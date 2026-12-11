/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.IR.LockstepKernel
public import OpLean.High.LaneAsync
public import OpLean.High.AsyncLoweringG
public import OpLean.High.LinearGTrace

/-!
# Race freedom of mixed programs by barrier-separated phases (`OpLean.Compiler.IR.PhaseRace`)

Transitional race gate for MIXED programs (A5): no new race analysis, only a composition of the two
existing per-class footprint analyses along barrier-separated phases.

The body is read as `p₁ ; syncThreads ; p₂ ; syncThreads ; … ; pₖ` (`phasesOk`). Each phase is
checked by ONE of the existing class analyses, applied to that phase only:

* a scalar phase (`scalarPhaseOk`): the tagging of the scalar / butterfly class
  (`HStmt.scalarWg_traced`, `TraceTaggedS.drf`, i.e. the analysis behind `laneAsyncCheck`), run on
  the scalar view `{ scK hk with body := p }` of the kernel;
* a matrix phase (`matPhaseOk`): the tagging of the cooperative-matrix class
  (`HStmt.asyncOkG_traced`, `TraceTagged.drf`, i.e. the analysis behind `asyncCheckG`) with the
  phase-local epoch checks `checkBarrierDiscipline`, `checkSameEpochHbmSafe`,
  `checkLoadStoreEpochs`.

Operations of different phases lie in different barrier epochs, so the phase certificates compose
(`DrfAlongLockstep.append_barrier`). The register invariant each analysis needs at the start of a
phase (`SInv` / `MInv`) is read off the ONE machine relation `TMatchesBv`, which the compositional
simulation `lowerHStmt_sim` establishes at every phase boundary of the lock-step run.
-/

@[expose] public section

namespace OpLean.Compiler.IR

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.Compiler.Language

set_option linter.concreteInstances false
set_option linter.unusedSectionVars false

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Generic facts about traces
-- ===========================================================================

/-- The postcondition of a `BvWgGStmtWP` derivation holds at the end of the (unique) lock-step
trace. -/
theorem bvWgGStmtWP_post_of_gtrace {NW W : Nat} (hNW : 0 < NW) {g : GStmt}
    {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop} {tr : MProg W}
    (hW : BvWgGStmtWP g st Q) (hT : GTrace g st tr) : Q (MProg.lockRun tr st) := by
  obtain ⟨tr', hT', hQ⟩ := bvWgGStmtWP_gtrace hW
  obtain rfl := GTrace.det hNW hT hT'
  exact hQ

theorem gtrace_barrier_not_mem {NW W : Nat} {g : GStmt} {st : BvWorkgroupState NW W}
    {tr : MProg W} (h : GTrace g st tr) (hb : g.hasBarrier = false) : MItem.barrier ∉ tr := by
  induction h <;> simp_all [GStmt.hasBarrier]

theorem epochOf_append_noBarrier {W : Nat} {p₀ p₁ : MProg W} (hB : MItem.barrier ∉ p₀) (j : Nat) :
    MProg.epochOf (p₀ ++ p₁) (p₀.length + j) = MProg.epochOf p₁ j := by
  unfold MProg.epochOf
  have hTake : (p₀ ++ p₁).take (p₀.length + j) = p₀ ++ p₁.take j := by
    rw [List.take_append, List.take_of_length_le (by omega), Nat.add_sub_cancel_left]
  have hF : p₀.filter MItem.isBarrier = [] := by
    rw [List.filter_eq_nil_iff]
    intro x hx
    cases x with
    | op _ => simp [MItem.isBarrier]
    | barrier => exact absurd hx hB
  rw [hTake, List.filter_append, hF, List.nil_append]

theorem lockAt_append {NW W : Nat} (p₀ p₁ : MProg W) (st : BvWorkgroupState NW W) (j : Nat) :
    MProg.lockAt (p₀ ++ p₁) st (p₀.length + j) = MProg.lockAt p₁ (MProg.lockRun p₀ st) j := by
  unfold MProg.lockAt
  rw [List.take_append, List.take_of_length_le (by omega), Nat.add_sub_cancel_left,
    MProg.lockRun_append]

/-- **Prepending a memory-free, barrier-free trace** preserves race freedom. -/
theorem DrfAlongLockstep.prepend_emptyFp {NW W : Nat} {p₀ p₁ : MProg W}
    {st : BvWorkgroupState NW W}
    (hE : ∀ o : WaveOp W, MItem.op o ∈ p₀ → ∀ q, o.fp q = MemFp.empty)
    (hB : MItem.barrier ∉ p₀) (h₁ : DrfAlongLockstep p₁ (MProg.lockRun p₀ st)) :
    DrfAlongLockstep (p₀ ++ p₁) st := by
  intro k₁ k₂ o₁ o₂ u₁ u₂ hk₁ hk₂ hEp hne
  by_cases hl₁ : k₁ < p₀.length
  · rw [List.getElem?_append_left hl₁] at hk₁
    have hfp := hE o₁ (List.mem_of_getElem? hk₁)
    refine ⟨fun a ha => ?_, fun a ha => ?_⟩ <;> rw [hfp] at ha <;> exact ha.elim
  by_cases hl₂ : k₂ < p₀.length
  · rw [List.getElem?_append_left hl₂] at hk₂
    have hfp := hE o₂ (List.mem_of_getElem? hk₂)
    refine ⟨fun a _ h => ?_, fun a _ h => ?_⟩ <;> rw [hfp] at h <;>
      rcases h with h | h <;> exact h.elim
  obtain ⟨j₁, rfl⟩ : ∃ j, k₁ = p₀.length + j := ⟨k₁ - p₀.length, by omega⟩
  obtain ⟨j₂, rfl⟩ : ∃ j, k₂ = p₀.length + j := ⟨k₂ - p₀.length, by omega⟩
  rw [List.getElem?_append_right (by omega), Nat.add_sub_cancel_left] at hk₁ hk₂
  rw [epochOf_append_noBarrier hB, epochOf_append_noBarrier hB] at hEp
  rw [lockAt_append, lockAt_append]
  exact h₁ j₁ j₂ o₁ o₂ u₁ u₂ hk₁ hk₂ hEp hne

-- ===========================================================================
-- 2. Scalar phases
-- ===========================================================================

/-- Statements of the scalar class whose tile loads / stores address 4-byte tensors (on these the
scalar view `scK hk` and the real kernel lower identically). -/
def scalarLowerOk (tensors : List TensorLayout) : HStmt → Bool
  | .skip | .syncThreads => true
  | .seq a b | .condBranch _ _ a b => scalarLowerOk tensors a && scalarLowerOk tensors b
  | .parGrid _ _ _ b => scalarLowerOk tensors b
  | .loadTile _ tid _ _ _ | .storeTile _ tid _ _ _ => elem4 tensors tid
  | .tileMap .. | .tileReduce .. => true
  | _ => false

theorem lowerScalar_eq (hk : HKernel) (smems : List SmemTileSpec)
    (hoist : Option MatrixAddrHoistSpec) :
    ∀ s : HStmt, scalarLowerOk hk.tensors s = true →
      lowerHStmtRawAux hk.arch hk.ctaThreads (hk.tensors.map (fun t => { t with elemBytes := 4 }))
          hk.u32Params [] [] s none =
        lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params smems [] s hoist := by
  intro s
  induction s with
  | skip => intro _; rfl
  | syncThreads => intro _; rfl
  | seq a b iha ihb =>
      intro h
      simp only [scalarLowerOk, Bool.and_eq_true] at h
      simp only [lowerHStmtRawAux, iha h.1, ihb h.2]
  | condBranch tag c a b iha ihb =>
      intro h
      simp only [scalarLowerOk, Bool.and_eq_true] at h
      simp only [lowerHStmtRawAux, iha h.1, ihb h.2]
  | parGrid tag d w b ih =>
      intro h
      simp only [scalarLowerOk] at h
      simp only [lowerHStmtRawAux, ih h]
  | loadTile dst tid el tx w =>
      intro h
      simp only [scalarLowerOk] at h
      simp only [lowerHStmtRawAux, emitGlobalTileAddr, tensorByteShift_map4 _ _ _ h]
  | storeTile src tid el tx w =>
      intro h
      simp only [scalarLowerOk] at h
      simp only [lowerHStmtRawAux, emitGlobalTileAddr, tensorByteShift_map4 _ _ _ h]
  | tileMap => intro _; rfl
  | tileReduce => intro _; rfl
  | _ => intro h; simp [scalarLowerOk] at h

/-- The scalar view of the kernel restricted to one phase. -/
def scPhaseK (hk : HKernel) (s : HStmt) : HKernel := { scK hk with body := s }

/-- **Scalar phase check**: the phase is in the scalar class, and the scalar view of the kernel
with this phase as body passes the scalar well-formedness check of `laneAsyncCheck`. -/
def scalarPhaseOk (hk : HKernel) (NW : Nat) (s : HStmt) : Bool :=
  hasScalarLeaf s && scalarLowerOk hk.tensors s && (scPhaseK hk s).wfForRefinement NW 32

theorem LaneWindowsSeparated.phase {hk : HKernel} {NW : Nat} {ptrs : Nat → BitVec 64} {wgX : Nat}
    {s : HStmt} (hSep : LaneWindowsSeparated hk NW ptrs wgX)
    (hSub : ∀ t ∈ s.storeTileTids, t ∈ hk.body.storeTileTids) :
    LaneWindowsSeparated (scPhaseK hk s) NW ptrs wgX := by
  intro t t' ht ht' hne hmem
  have hlen : (scPhaseK hk s).tensors.length = hk.tensors.length := by simp [scPhaseK, scK]
  rw [hlen] at ht ht'
  exact hSep t t' ht ht' hne (hSub t' hmem)

/-- **Race freedom of a scalar phase** from any machine state related to an IR state by the
unified relation. -/
theorem scalarPhase_drf (hk : HKernel) (NW : Nat) {s : HStmt}
    (hS : scalarPhaseOk hk NW s = true)
    (hSub : ∀ t ∈ s.storeTileTids, t ∈ hk.body.storeTileTids)
    {t : TState NW} {bv : BvWorkgroupState NW 32} (hm : TMatchesBv hk NW t bv false)
    (hBound : 4 * (t.wgX * (NW * 32) + NW * 32) < 2 ^ 32)
    (hSep : LaneWindowsSeparated hk NW t.ptrs t.wgX) {tr : MProg 32}
    (hT : GTrace (lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles [] s
      hk.hoistMatrixAddrs) bv tr) :
    DrfAlongLockstep tr bv := by
  simp only [scalarPhaseOk, Bool.and_eq_true] at hS
  obtain ⟨⟨_, hLow⟩, hwf⟩ := hS
  have hBodyWf : s.wfRef (Nat.log2 (NW * 32)) (scPhaseK hk s).tensors.length
      (scPhaseK hk s).u32Params.length = true := by
    have h := hwf
    simp only [HKernel.wfForRefinement, Bool.and_eq_true] at h
    exact h.1.2
  have hT' : GTrace (lowerHStmtRawAux (scPhaseK hk s).arch (scPhaseK hk s).ctaThreads
      (scPhaseK hk s).tensors (scPhaseK hk s).u32Params (scPhaseK hk s).smemTiles [] s) bv tr := by
    have hEq := lowerScalar_eq hk hk.smemTiles hk.hoistMatrixAddrs s hLow
    exact hEq ▸ hT
  have hInv : SInv (scPhaseK hk s) NW t.ptrs t.u32s t.wgX bv :=
    { wgX_eq := hm.wgX_eq
      ptrs_eq := fun w idx hidx => hm.ptrs_eq w idx (by simpa [scPhaseK, scK] using hidx)
      u32s_eq := hm.u32s_eq
      lane_eq := hm.lane_eq }
  obtain ⟨tags, hTT, hPh, _⟩ := HStmt.scalarWg_traced (hk := scPhaseK hk s) hwf hBound s hBodyWf
    (fun _ h => h) bv tr hInv hT'
  obtain ⟨phF, hOk, _⟩ := hPh .clean (by decide)
  exact TraceTaggedS.drf hTT hOk hBound (LaneWindowsSeparated.phase hSep hSub)

-- ===========================================================================
-- 3. Matrix phases
-- ===========================================================================

/-- **Matrix phase check**: the cooperative-matrix footprint checks, on this phase only. -/
def matPhaseOk (hk : HKernel) (NW : Nat) (s : HStmt) : Bool :=
  (buildAbiConfig hk).enableWgIdY && s.asyncOkG hk NW {} [] false && s.checkBarrierDiscipline &&
    s.checkSameEpochHbmSafe && s.checkLoadStoreEpochs && s.smemWaveSelOk NW

/-- **Race freedom of a matrix phase** from any machine state related to an IR state by the
unified relation. -/
theorem matPhase_drf (hk : HKernel) (NW : Nat) {s : HStmt} (hM : matPhaseOk hk NW s = true)
    (hNone : hk.hoistMatrixAddrs = none)
    (hSafe : SmemLayoutSafe hk.smemTiles NW hk.body = true)
    (hSingle : singleStoreTensor hk.body.storeSites = true)
    (hU32 : hk.u32Params.length ≤ regMapU32Slots) (hGt : 1 < NW) (hLe : NW ≤ 16)
    (hSm : ∀ x ∈ s.smemOps, x ∈ hk.body.smemOps)
    (hSites : ∀ x ∈ s.storeSites, x ∈ hk.body.storeSites)
    {t : TState NW} {bv : BvWorkgroupState NW 32} (hm : TMatchesBv hk NW t bv false)
    (hBounds : HStoreBoundsOk NW hk.body.storeSites t.u32s t.wgX t.wgY) {tr : MProg 32}
    (hT : GTrace (lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles [] s
      hk.hoistMatrixAddrs) bv tr) :
    DrfAlongLockstep tr bv := by
  simp only [matPhaseOk, Bool.and_eq_true] at hM
  obtain ⟨⟨⟨⟨⟨hY, hA⟩, hBar⟩, hHbm⟩, hLS⟩, hSel⟩ := hM
  let env := HMatUnrollEnv.ofSingleTensor hk.body.storeSites hSingle t.ptrs t.u32s t.wgX t.wgY
    hBounds
  have ctx : AsyncCtxG hk NW {} := ⟨Or.inl hNone, hSafe, hU32, hGt, hLe⟩
  have hInv : MInv hk NW {} env.ptrs env.u32s env.wgX env.wgY false bv :=
    { wgX_eq := hm.wgX_eq
      wgY_eq := hm.wgY_eq hY
      ptrs_eq := hm.ptrs_eq
      u32s_eq := hm.u32s_eq
      lane_eq := hm.lane_eq
      hoist := fun h => Bool.noConfusion h }
  obtain ⟨_, hHbEq⟩ := Option.isSome_iff_exists.1 hHbm
  have hLay : s.storeLayoutsOk = true := checkSameEpochHbm_implies_storeLayoutsOk hHbEq
  obtain ⟨tags, hTT, hSpec, _⟩ := HStmt.asyncOkG_traced (env := env) ctx s [] false
    (fun h => Bool.noConfusion h) hA hSm hSites hSel hLay bv tr hInv hT
  exact TraceTagged.drf hSafe hBar hHbm hLS hTT hSpec

-- ===========================================================================
-- 4. Phase decomposition
-- ===========================================================================

-- ===========================================================================
-- 3b. Read-only phases and row-store phases
-- ===========================================================================

/-- The lowering of a phase (as `lowerHStmt_sim` sees it at top level). -/
def phaseLower (hk : HKernel) (s : HStmt) : GStmt :=
  lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles [] s
    hk.hoistMatrixAddrs

/-- **Read-only phase** (decided on the lowered code): no instruction writes LDS or HBM and there
is no barrier. Such a phase is race free whatever its statements are (`readOnlyPhase_drf`);
e.g. row-tile loads (`loadRows`, broadcast loads) with element-wise maps. -/
def readOnlyPhaseOk (hk : HKernel) (s : HStmt) : Bool :=
  (phaseLower hk s).checkAll (fun ins => !instrHasLdsW ins && !instrHasHbmW ins) (fun _ => true) &&
    !(phaseLower hk s).hasBarrier

theorem readOnlyPhase_drf (hk : HKernel) (NW : Nat) {s : HStmt} (hR : readOnlyPhaseOk hk s = true)
    {bv : BvWorkgroupState NW 32} {tr : MProg 32} (hT : GTrace (phaseLower hk s) bv tr) :
    DrfAlongLockstep tr bv := by
  simp only [readOnlyPhaseOk, Bool.and_eq_true, Bool.not_eq_true'] at hR
  exact DrfAlongLockstep.of_readOnly hT hR.2 hR.1

/-- **Row-store phase**: exactly one row-tile store (`rowStoreOk`). -/
def rowStorePhaseOk (hk : HKernel) (NW : Nat) : HStmt → Bool
  | .storeRows src tid _ k => rowStoreOk hk NW src tid k
  | _ => false

theorem rowStorePhase_drf (hk : HKernel) (n : Nat) {s : HStmt}
    (hR : rowStorePhaseOk hk (n + 2) s = true) {t : TState (n + 2)}
    {bv : BvWorkgroupState (n + 2) 32} (hm : TMatchesBv hk (n + 2) t bv false) {tr : MProg 32}
    (hT : GTrace (phaseLower hk s) bv tr) : DrfAlongLockstep tr bv := by
  cases s with
  | storeRows src tid rs k =>
      simp only [rowStorePhaseOk, rowStoreOk, rowLeafOk, Bool.and_eq_true, decide_eq_true_eq] at hR
      obtain ⟨⟨⟨⟨⟨⟨hd, htid⟩, hcta⟩, hY⟩, _⟩, hK⟩, _⟩ := hR
      simp only [phaseLower, lowerHStmtRawAux] at hT
      exact storeRows_drf (by omega) rs tid src.id k t.wgY (t.ptrs tid) hk.ctaThreads hcta
        (by rw [hcta]; exact hK) hd bv (fun w => hm.wgY_eq hY w) (fun w => hm.ptrs_eq w tid htid)
        hm.lane_eq hT
  | _ => simp [rowStorePhaseOk] at hR

/-- One phase: scalar, matrix, read-only, or a row-tile store. -/
def phaseOk (hk : HKernel) (NW : Nat) (s : HStmt) : Bool :=
  scalarPhaseOk hk NW s || matPhaseOk hk NW s || readOnlyPhaseOk hk s || rowStorePhaseOk hk NW s

/-- **Phase decomposition** `p₁ ; syncThreads ; p₂ ; … ; pₖ` (under an optional `parGrid`), each
`pᵢ` passing `phaseOk`. -/
def phasesOk (hk : HKernel) (NW : Nat) : HStmt → Bool
  | .parGrid _ _ _ b => phasesOk hk NW b
  | .seq a r =>
      match r with
      | .seq .syncThreads b => (phaseOk hk NW a && phasesOk hk NW b) || phaseOk hk NW (.seq a r)
      | _ => phaseOk hk NW (.seq a r)
  | s => phaseOk hk NW s

/-- Launch facts the phase certificates use (all are launch conditions of the theorem). -/
structure PhaseLaunch (hk : HKernel) (NW : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (wgX wgY : Nat) : Prop where
  bound : hasScalarLeaf hk.body = true → 4 * (wgX * (NW * 32) + NW * 32) < 2 ^ 32
  sep : LaneWindowsSeparated hk NW ptrs wgX
  stores : HStoreBoundsOk NW hk.body.storeSites u32s wgX wgY


/-- Separator form `syncThreads ; p` with `p` a phase decomposition. -/
def sepPhasesOk (hk : HKernel) (NW : Nat) : HStmt → Bool
  | .seq .syncThreads b => phasesOk hk NW b
  | _ => false

theorem phasesOk_seq {hk : HKernel} {NW : Nat} {a r : HStmt}
    (h : phasesOk hk NW (.seq a r) = true) :
    (phaseOk hk NW a = true ∧ sepPhasesOk hk NW r = true) ∨ phaseOk hk NW (.seq a r) = true := by
  unfold phasesOk at h
  split at h
  · simp only [Bool.or_eq_true, Bool.and_eq_true] at h
    rcases h with h | h
    · exact Or.inl ⟨h.1, by simp only [sepPhasesOk]; exact h.2⟩
    · exact Or.inr h
  · exact Or.inr h

theorem DrfAlongLockstep.nil {NW W : Nat} (st : BvWorkgroupState NW W) :
    DrfAlongLockstep ([] : MProg W) st := by
  intro k₁ _ _ _ _ _ hk₁
  simp at hk₁

/-- Dropping a leading barrier preserves race freedom. -/
theorem DrfAlongLockstep.of_cons_barrier {NW W : Nat} {p : MProg W} {st : BvWorkgroupState NW W}
    (h : DrfAlongLockstep (MItem.barrier :: p) st) : DrfAlongLockstep p st := by
  intro k₁ k₂ o₁ o₂ u₁ u₂ hk₁ hk₂ hEp hne
  have hE : ∀ k, MProg.epochOf (MItem.barrier :: p) (k + 1) = MProg.epochOf p k + 1 := by
    intro k
    simp [MProg.epochOf, List.take_succ_cons, List.filter_cons, MItem.isBarrier]
  have hL : ∀ k, MProg.lockAt (MItem.barrier :: p) st (k + 1) = MProg.lockAt p st k := by
    intro k
    simp only [MProg.lockAt, List.take_succ_cons, MProg.lockRun_cons_barrier]
  have := h (k₁ + 1) (k₂ + 1) o₁ o₂ u₁ u₂ (by simpa using hk₁) (by simpa using hk₂)
    (by rw [hE, hE, hEp]) hne
  rwa [hL, hL] at this

/-- Kernel-level conditions of the phase gate. -/
def phaseKernelOk (hk : HKernel) (NW : Nat) : Bool :=
  hk.hoistMatrixAddrs.isNone && SmemLayoutSafe hk.smemTiles NW hk.body &&
    singleStoreTensor hk.body.storeSites && decide (hk.u32Params.length ≤ regMapU32Slots) &&
    decide (1 < NW) && decide (NW ≤ 16)

/-- **The phase induction**: along the lock-step run of the lowered body, from every machine state
related to an IR state by `TMatchesBv`, the trace of a phase decomposition is race free. -/
theorem phases_drf (hk : HKernel) (n : Nat) (mOk sOk : Bool)
    (hmK : mOk = true → matKernelOk hk (n + 2) = true)
    (hsK : sOk = true → scalarKernelOk hk (n + 2) = true)
    (hKO : phaseKernelOk hk (n + 2) = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (wgX wgY : Nat)
    (hPL : PhaseLaunch hk (n + 2) ptrs u32s wgX wgY)
    (hB : sOk = true → 4 * (wgX * ((n + 2) * 32) + (n + 2) * 32) < 2 ^ 32) :
    ∀ s : HStmt, (phasesOk hk (n + 2) s = true ∨ sepPhasesOk hk (n + 2) s = true) →
      mixWf hk (n + 2) mOk sOk true s = true →
      (∀ x ∈ s.smemOps, x ∈ hk.body.smemOps) → (∀ x ∈ s.storeSites, x ∈ hk.body.storeSites) →
      (∀ x ∈ s.storeTileTids, x ∈ hk.body.storeTileTids) →
      (hasScalarLeaf s = true → hasScalarLeaf hk.body = true) →
      ∀ (t t' : TState (n + 2)), s.run hk (n + 2) t = some t' →
      t.ptrs = ptrs → t.u32s = u32s → t.wgX = wgX → t.wgY = wgY →
      ∀ bv, TMatchesBv hk (n + 2) t bv false →
      ∀ tr, GTrace (lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles []
        s hk.hoistMatrixAddrs) bv tr →
      DrfAlongLockstep tr bv := by
  have hKO' := hKO
  simp only [phaseKernelOk, Bool.and_eq_true, decide_eq_true_eq, Option.isNone_iff_eq_none] at hKO'
  obtain ⟨⟨⟨⟨⟨hNone, hSafe⟩, hSingle⟩, hU32⟩, hGt⟩, hLe⟩ := hKO'
  -- one phase
  have hOne : ∀ s : HStmt, phaseOk hk (n + 2) s = true →
      (∀ x ∈ s.smemOps, x ∈ hk.body.smemOps) → (∀ x ∈ s.storeSites, x ∈ hk.body.storeSites) →
      (∀ x ∈ s.storeTileTids, x ∈ hk.body.storeTileTids) →
      (hasScalarLeaf s = true → hasScalarLeaf hk.body = true) →
      ∀ (t : TState (n + 2)), t.ptrs = ptrs → t.u32s = u32s → t.wgX = wgX → t.wgY = wgY →
      ∀ bv, TMatchesBv hk (n + 2) t bv false →
      ∀ tr, GTrace (lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles []
        s hk.hoistMatrixAddrs) bv tr →
      DrfAlongLockstep tr bv := by
    intro s hP hSm hSi hTi hSL t hp hu hx hy bv hm tr hT
    simp only [phaseOk, Bool.or_eq_true] at hP
    rcases hP with ((hS | hM) | hRO) | hRS
    · have hL : hasScalarLeaf s = true := by
        simp only [scalarPhaseOk, Bool.and_eq_true] at hS; exact hS.1.1
      refine scalarPhase_drf hk (n + 2) hS hTi hm ?_ ?_ hT
      · rw [hx]; exact hPL.bound (hSL hL)
      · rw [hp, hx]; exact hPL.sep
    · refine matPhase_drf hk (n + 2) hM hNone hSafe hSingle hU32 hGt hLe hSm hSi hm ?_ hT
      rw [hu, hx, hy]; exact hPL.stores
    · exact readOnlyPhase_drf hk (n + 2) hRO hT
    · exact rowStorePhase_drf hk n hRS hm hT
  intro s
  induction s with
  | parGrid tag dims waves b ih =>
      intro hP hwf hSm hSi hTi hSL t t' hrun hp hu hx hy bv hm tr hT
      have hP' : phasesOk hk (n + 2) b = true ∨ sepPhasesOk hk (n + 2) b = true := by
        rcases hP with hP | hP
        · exact Or.inl hP
        · simp [sepPhasesOk] at hP
      simp only [lowerHStmtRawAux] at hT
      exact ih hP' hwf hSm hSi hTi hSL t t' hrun hp hu hx hy bv hm tr (GTrace.ctaGrid_iff.1 hT)
  | seq a r iha ihr =>
      intro hP hwf hSm hSi hTi hSL t t' hrun hp hu hx hy bv hm tr hT
      have hwf' := hwf
      simp only [mixWf, Bool.and_eq_true] at hwf'
      simp only [HStmt.run, Option.bind_eq_some_iff] at hrun
      obtain ⟨t1, hra, hrr⟩ := hrun
      simp only [lowerHStmtRawAux] at hT
      obtain ⟨tra, trr, hTa, hTr, rfl⟩ := GTrace.seq_iff.1 hT
      have hSmR : ∀ x ∈ r.smemOps, x ∈ hk.body.smemOps :=
        fun x hx => hSm x (by simp [HStmt.smemOps, hx])
      have hSiR : ∀ x ∈ r.storeSites, x ∈ hk.body.storeSites :=
        fun x hx => hSi x (by simp [HStmt.storeSites, hx])
      have hTiR : ∀ x ∈ r.storeTileTids, x ∈ hk.body.storeTileTids :=
        fun x hx => hTi x (by simp [HStmt.storeTileTids, hx])
      have hSLR : hasScalarLeaf r = true → hasScalarLeaf hk.body = true :=
        fun h => hSL (by simp [hasScalarLeaf, h])
      rcases hP with hP | hP
      · rcases phasesOk_seq hP with ⟨hPa, hPr⟩ | hP1
        · -- phase `a`, then `syncThreads ; …`
          have hSim := lowerHStmt_sim hk n mOk sOk hmK hsK a true false hwf'.1 (by rw [hNone])
            t t1 hra (fun h => by rw [hx]; exact hB h) [] (fun _ => rfl) bv hm
          obtain ⟨hm1, _, hI⟩ := bvWgGStmtWP_post_of_gtrace (by omega) hSim hTa
          have hm1' : TMatchesBv hk (n + 2) t1 (MProg.lockRun tra bv) false := by
            simpa using hm1
          have hDa := hOne a hPa (fun x hx => hSm x (by simp [HStmt.smemOps, hx]))
            (fun x hx => hSi x (by simp [HStmt.storeSites, hx]))
            (fun x hx => hTi x (by simp [HStmt.storeTileTids, hx]))
            (fun h => hSL (by simp [hasScalarLeaf, h])) t hp hu hx hy bv hm tra hTa
          have hDr := ihr (Or.inr hPr) hwf'.2 hSmR hSiR hTiR hSLR t1 t' hrr
            (by rw [hI.2.2.1, hp]) (by rw [hI.2.2.2, hu]) (by rw [hI.1, hx]) (by rw [hI.2.1, hy])
            _ hm1' trr hTr
          -- `r = syncThreads ; b`: its trace starts with the barrier
          cases r with
          | seq x b =>
              cases x with
              | syncThreads =>
                  simp only [lowerHStmtRawAux] at hTr
                  obtain ⟨trs, trb, hTs, _, rfl⟩ := GTrace.seq_iff.1 hTr
                  obtain rfl := GTrace.barrier_iff.1 hTs
                  exact DrfAlongLockstep.append_barrier hDa (DrfAlongLockstep.of_cons_barrier hDr)
              | _ => simp [sepPhasesOk] at hPr
          | _ => simp [sepPhasesOk] at hPr
        · exact hOne _ hP1 hSm hSi hTi hSL t hp hu hx hy bv hm _ hT
      · -- separator `syncThreads ; r`
        cases a with
        | syncThreads =>
            have hPr : phasesOk hk (n + 2) r = true := by simpa [sepPhasesOk] using hP
            simp only [HStmt.run, Option.some.injEq] at hra
            subst hra
            simp only [lowerHStmtRawAux] at hTa
            obtain rfl := GTrace.barrier_iff.1 hTa
            have hDr := ihr (Or.inl hPr) hwf'.2 hSmR hSiR hTiR hSLR t t' hrr hp hu hx hy
              _ hm trr hTr
            have := DrfAlongLockstep.append_barrier (DrfAlongLockstep.nil bv) hDr
            simpa using this
        | _ => simp [sepPhasesOk] at hP
  | _ =>
      intro hP hwf hSm hSi hTi hSL t t' _ hp hu hx hy bv hm tr hT
      rcases hP with hP | hP
      · exact hOne _ hP hSm hSi hTi hSL t hp hu hx hy bv hm tr hT
      · simp [sepPhasesOk] at hP

/-- **Phase race gate** (decidable). -/
def phaseRaceCheck (hk : HKernel) (NW : Nat) : Bool :=
  phaseKernelOk hk NW && phasesOk hk NW hk.body &&
    (emitAbiLoadPrologue hk).checkAll (fun i => !instrTouchesMem i) (fun _ => true) &&
    !(emitAbiLoadPrologue hk).hasBarrier

/-- **Lock-step trace certificate of a mixed kernel from the phase gate**: race freedom of the
lowered kernel along its lock-step run, for every launch, transferred to any postcondition of a
`BvWgGStmtWP` derivation of the compiled body (in particular the one of the compositional
simulation, `lowerHKernel_mix_bvWgGStmtWP`). -/
theorem lockTraceCert_of_phases (hk : HKernel) (n : Nat) (hK : MixKernelOk hk (n + 2) = true)
    (hP : phaseRaceCheck hk (n + 2) = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hPL : PhaseLaunch hk (n + 2) ptrs u32s wgX wgY) (tF : TState (n + 2))
    (hrun : hk.body.run hk (n + 2) (TState.init hk (n + 2) hbmInit ptrs u32s wgX wgY wgZ) = some tF)
    {Q : BvWorkgroupState (n + 2) 32 → Prop}
    (hWP : BvWgGStmtWP (lowerHKernel hk).body
      (abiInitBvWorkgroupState (n + 2) 32 (buildAbiConfig hk) hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) Q) :
    LockTraceCert (lowerHKernel hk)
      (abiInitBvWorkgroupState (n + 2) 32 (buildAbiConfig hk) hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) Q := by
  simp only [phaseRaceCheck, Bool.and_eq_true, Bool.not_eq_true'] at hP
  obtain ⟨⟨⟨hKO, hPh⟩, hPro⟩, hProBar⟩ := hP
  have hNone : hk.hoistMatrixAddrs = none := by
    have h := hKO
    simp only [phaseKernelOk, Bool.and_eq_true, Option.isNone_iff_eq_none] at h
    exact h.1.1.1.1.1
  have hK' := hK
  simp only [MixKernelOk, Bool.and_eq_true, decide_eq_true_eq, Bool.or_eq_true,
    Bool.not_eq_true'] at hK'
  obtain ⟨⟨⟨⟨hPtrLen, hU32Len⟩, hHoK⟩, hwfB⟩, _⟩ := hK'
  have hHoK' : hk.hoistMatrixAddrs.isSome = true → matKernelOk hk (n + 2) = true := by
    intro h; rw [hNone] at h; cases h
  set initBv := abiInitBvWorkgroupState (n + 2) 32 (buildAbiConfig hk) hbmInit kernarg
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)
  obtain ⟨tr, hT, hQ⟩ := bvWgGStmtWP_gtrace hWP
  have hBody : (lowerHKernel hk).body = insertAutoSync hk.arch (lowerHKernelRaw hk) := rfl
  have hTRaw : GTrace (lowerHKernelRaw hk) initBv tr :=
    (GTrace.insertAutoSync_iff hk.arch (lowerHKernelRaw hk) _ tr).1 (hBody ▸ hT)
  unfold lowerHKernelRaw at hTRaw
  obtain ⟨tr₀, tr₁, h₀, h₁, hEq⟩ := GTrace.seq_iff.1 hTRaw
  have hPro0 := abi_init_mix_prologue hk _ _ hwfB hPtrLen hU32Len hHoK' ptrs u32s kernarg hka
    hbmInit wgX wgY wgZ
  have hm₀ := bvWgGStmtWP_post_of_gtrace (by omega) hPro0 h₀
  rw [hNone] at hm₀
  have hD₁ := phases_drf hk n (matKernelOk hk (n + 2)) (sOkOf hk (n + 2)) id
    (fun h => by simp only [sOkOf, Bool.and_eq_true] at h; exact h.1) hKO ptrs u32s wgX wgY hPL
    (fun h => by
      simp only [sOkOf, Bool.and_eq_true] at h
      exact hPL.bound h.2)
    hk.body (Or.inl hPh) hwfB (fun _ h => h) (fun _ h => h) (fun _ h => h) id _ tF hrun
    rfl rfl rfl rfl _ hm₀ tr₁ h₁
  have hD : DrfAlongLockstep tr initBv := by
    rw [hEq]
    exact DrfAlongLockstep.prepend_emptyFp (h₀.ops_fp_empty hPro)
      (gtrace_barrier_not_mem h₀ hProBar) hD₁
  exact ⟨tr, hT, hD, hQ⟩

end OpLean.Compiler.IR
