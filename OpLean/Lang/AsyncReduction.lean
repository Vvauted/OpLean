/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.AsyncMachineDefs

/-!
# Asynchronous Execution of Machine-Instruction Traces: Reduction to Lock-Step (`OpLean.Lang.AsyncReduction`)

`AsyncMachineDefs` sets up machine traces (`MProg`) whose operations have footprints that depend on
the acting wave's private registers, and data-race freedom along the lock-step run
(`DrfAlongLockstep`). This file proves that under that hypothesis every complete asynchronous
execution computes the lock-step result.

* `MProg.lockAt_zero`, `MProg.lockAt_succ_barrier`, `MProg.lockAt_succ_op_eq`,
  `MProg.lockAt_of_length_le`, `MProg.lockAt_kernarg`: unfolding of the lock-step run.
* `WaveOp.applyWaves_lift_finRange`, `MProg.lockAt_succ_op`, `MProg.lockAt_succ_op_of_drf`: one
  lock-step step of a local operation whose waves do not conflict gives every wave the result it
  computes from its own view of the state before the step.
* `MProg.epochOf_succ_op`, `MProg.epochOf_succ_barrier`: segment index across one item.
* `MProg.async_eq_lockstep`: the reduction theorem.

The reduction is proved by an invariant on the reachable asynchronous states: all waves are in the
same barrier-free segment, every wave's private state is the lock-step one at its own program
counter, and a shared-memory cell that no *other* wave writes anywhere in the current segment looks
to a wave exactly as in the lock-step run at that wave's program counter.
-/

@[expose] public section

namespace OpLean.Lang

variable [OpLean.Lang.HwFp]

/-! ## 1. Unfolding the lock-step run -/

omit [OpLean.Lang.HwFp] in
theorem lockstepFrom_append {NW W : Nat} (xs ys : List (BvWgProgramOp NW W))
    (st : BvWorkgroupState NW W) :
    lockstepFrom (xs ++ ys) st = lockstepFrom ys (lockstepFrom xs st) := by
  induction xs generalizing st with
  | nil => rfl
  | cons x xs ih =>
      cases x with
      | atomic op => exact ih _
      | barrier => exact ih _

omit [OpLean.Lang.HwFp] in
/-- The lock-step state before item `0` is the initial state. -/
theorem MProg.lockAt_zero {NW W : Nat} (p : MProg W) (st₀ : BvWorkgroupState NW W) :
    MProg.lockAt p st₀ 0 = st₀ := rfl

omit [OpLean.Lang.HwFp] in
/-- Past the end of the trace the lock-step state is the final lock-step state. -/
theorem MProg.lockAt_of_length_le {NW W : Nat} (p : MProg W) (st₀ : BvWorkgroupState NW W)
    {k : Nat} (hk : p.length ≤ k) : MProg.lockAt p st₀ k = MProg.lockRun p st₀ := by
  unfold MProg.lockAt
  rw [List.take_of_length_le hk]

omit [OpLean.Lang.HwFp] in
/-- The lock-step state after item `k` is one lock-step step of that item from the state before. -/
theorem MProg.lockAt_succ {NW W : Nat} (p : MProg W) (st₀ : BvWorkgroupState NW W) {k : Nat}
    {x : MItem W} (hk : p[k]? = some x) :
    MProg.lockAt p st₀ (k + 1) = lockstepFrom [x.toProgOp] (MProg.lockAt p st₀ k) := by
  unfold MProg.lockAt MProg.lockRun MProg.toProg
  rw [List.take_add_one, hk]
  simp only [Option.toList_some, List.map_append, List.map_cons, List.map_nil]
  exact lockstepFrom_append _ _ _

omit [OpLean.Lang.HwFp] in
/-- A barrier does not change the lock-step state. -/
theorem MProg.lockAt_succ_barrier {NW W : Nat} (p : MProg W) (st₀ : BvWorkgroupState NW W)
    {k : Nat} (hk : p[k]? = some .barrier) :
    MProg.lockAt p st₀ (k + 1) = MProg.lockAt p st₀ k := by
  rw [MProg.lockAt_succ p st₀ hk]
  rfl

omit [OpLean.Lang.HwFp] in
/-- An operation item runs every wave once, in the canonical order. -/
theorem MProg.lockAt_succ_op_eq {NW W : Nat} (p : MProg W) (st₀ : BvWorkgroupState NW W)
    {k : Nat} {o : WaveOp W} (hk : p[k]? = some (.op o)) :
    MProg.lockAt p st₀ (k + 1) =
      applyWaves o.lift (List.finRange NW) (MProg.lockAt p st₀ k) := by
  rw [MProg.lockAt_succ p st₀ hk]
  rfl

omit [OpLean.Lang.HwFp] in
theorem WaveOp.applyWaves_lift_kernarg {NW W : Nat} (o : WaveOp W) (ws : List (Fin NW))
    (st : BvWorkgroupState NW W) :
    (applyWaves o.lift ws st).kernarg = st.kernarg := by
  induction ws generalizing st with
  | nil => rfl
  | cons w ws ih => exact ih _

omit [OpLean.Lang.HwFp] in
/-- Kernel arguments are read-only along the lock-step run. -/
theorem MProg.lockRun_kernarg {NW W : Nat} (p : MProg W) (st : BvWorkgroupState NW W) :
    (MProg.lockRun p st).kernarg = st.kernarg := by
  induction p generalizing st with
  | nil => rfl
  | cons x xs ih =>
      cases x with
      | op o =>
          have h := ih (applyWaves o.lift (List.finRange NW) st)
          rw [WaveOp.applyWaves_lift_kernarg] at h
          exact h
      | barrier => exact ih st

omit [OpLean.Lang.HwFp] in
theorem MProg.lockAt_kernarg {NW W : Nat} (p : MProg W) (st₀ : BvWorkgroupState NW W) (k : Nat) :
    (MProg.lockAt p st₀ k).kernarg = st₀.kernarg :=
  MProg.lockRun_kernarg _ _

/-! ## 2. One lock-step step of a local operation without same-item conflicts -/

omit [OpLean.Lang.HwFp] in
/-- Invariant of the wave-by-wave execution of one item: `ws` are the waves still to run. -/
private theorem applyWaves_lift_inv {NW W : Nat} (o : WaveOp W) (hLoc : o.Local)
    (S : BvWorkgroupState NW W)
    (hD : ∀ u₁ u₂ : Fin NW, u₁ ≠ u₂ →
      (∀ a, (o.fp (S.waves u₁)).ldsW a →
        ¬ ((o.fp (S.waves u₂)).ldsR a ∨ (o.fp (S.waves u₂)).ldsW a)) ∧
      (∀ a, (o.fp (S.waves u₁)).hbmW a →
        ¬ ((o.fp (S.waves u₂)).hbmR a ∨ (o.fp (S.waves u₂)).hbmW a))) :
    ∀ (ws : List (Fin NW)) (T : BvWorkgroupState NW W), ws.Nodup →
      T.kernarg = S.kernarg →
      (∀ u, u ∉ ws → T.waves u = privOfWaveState (o.step (waveView S u))) →
      (∀ u, u ∈ ws → T.waves u = S.waves u) →
      (∀ u a, u ∉ ws → (o.fp (S.waves u)).ldsW a → T.lds a = (o.step (waveView S u)).lds a) →
      (∀ a, (∀ u, u ∉ ws → ¬ (o.fp (S.waves u)).ldsW a) → T.lds a = S.lds a) →
      (∀ u a, u ∉ ws → (o.fp (S.waves u)).hbmW a → T.hbm a = (o.step (waveView S u)).hbm a) →
      (∀ a, (∀ u, u ∉ ws → ¬ (o.fp (S.waves u)).hbmW a) → T.hbm a = S.hbm a) →
      (applyWaves o.lift ws T).kernarg = S.kernarg ∧
      (∀ u, (applyWaves o.lift ws T).waves u = privOfWaveState (o.step (waveView S u))) ∧
      (∀ u a, (o.fp (S.waves u)).ldsW a →
        (applyWaves o.lift ws T).lds a = (o.step (waveView S u)).lds a) ∧
      (∀ a, (∀ u, ¬ (o.fp (S.waves u)).ldsW a) → (applyWaves o.lift ws T).lds a = S.lds a) ∧
      (∀ u a, (o.fp (S.waves u)).hbmW a →
        (applyWaves o.lift ws T).hbm a = (o.step (waveView S u)).hbm a) ∧
      (∀ a, (∀ u, ¬ (o.fp (S.waves u)).hbmW a) → (applyWaves o.lift ws T).hbm a = S.hbm a) := by
  intro ws
  induction ws with
  | nil =>
      intro T _ hK hDone _ hLW hLF hHW hHF
      exact ⟨hK, fun u => hDone u List.not_mem_nil, fun u a => hLW u a List.not_mem_nil,
        fun a h => hLF a (fun u _ => h u), fun u a => hHW u a List.not_mem_nil,
        fun a h => hHF a (fun u _ => h u)⟩
  | cons w ws ih =>
      intro T hNd hK hDone hTodo hLW hLF hHW hHF
      have hwNot : w ∉ ws := (List.nodup_cons.mp hNd).1
      have hNd' : ws.Nodup := (List.nodup_cons.mp hNd).2
      have hOther : ∀ u, u ∉ w :: ws → u ≠ w := fun u hu h => hu (h ▸ List.mem_cons_self)
      have hTail : ∀ u, u ∉ w :: ws → u ∉ ws := fun u hu h => hu (List.mem_cons_of_mem _ h)
      have hSplit : ∀ u, u ∉ ws → u = w ∨ u ∉ w :: ws := by
        intro u hu
        by_cases h : u = w
        · exact Or.inl h
        · exact Or.inr (fun hm => by
            rcases List.mem_cons.mp hm with h' | h'
            · exact h h'
            · exact hu h')
      -- the acting wave sees what it would see in `S`, wherever it looks
      have hPriv : privOfWaveState (waveView T w) = privOfWaveState (waveView S w) :=
        hTodo w List.mem_cons_self
      have hfp : o.fp (privOfWaveState (waveView T w)) = o.fp (S.waves w) := by
        rw [hPriv]; rfl
      have hRdL : ∀ a, (o.fp (privOfWaveState (waveView T w))).ldsR a →
          (waveView T w).lds a = (waveView S w).lds a := by
        intro a ha
        rw [hfp] at ha
        exact hLF a (fun u hu hwr => (hD u w (hOther u hu)).1 a hwr (Or.inl ha))
      have hRdH : ∀ a, (o.fp (privOfWaveState (waveView T w))).hbmR a →
          (waveView T w).hbm a = (waveView S w).hbm a := by
        intro a ha
        rw [hfp] at ha
        exact hHF a (fun u hu hwr => (hD u w (hOther u hu)).2 a hwr (Or.inl ha))
      obtain ⟨hStepPriv, hStepL, hStepH⟩ :=
        hLoc.dep (waveView T w) (waveView S w) hPriv hK hRdL hRdH
      have hFrL : ∀ a, ¬ (o.fp (S.waves w)).ldsW a →
          (o.step (waveView T w)).lds a = T.lds a := by
        intro a ha
        exact hLoc.lds_frame (waveView T w) a (by rw [hfp]; exact ha)
      have hFrH : ∀ a, ¬ (o.fp (S.waves w)).hbmW a →
          (o.step (waveView T w)).hbm a = T.hbm a := by
        intro a ha
        exact hLoc.hbm_frame (waveView T w) a (by rw [hfp]; exact ha)
      refine ih (applyWaveResult T w (o.step (waveView T w))) hNd' hK ?_ ?_ ?_ ?_ ?_ ?_
      · intro u hu
        rcases hSplit u hu with h | h
        · rw [h, applyWaveResult_waves_same]
          exact hStepPriv
        · rw [applyWaveResult_waves_ne _ _ (hOther u h)]
          exact hDone u h
      · intro u hu
        have hne : u ≠ w := fun h => hwNot (h ▸ hu)
        rw [applyWaveResult_waves_ne _ _ hne]
        exact hTodo u (List.mem_cons_of_mem _ hu)
      · intro u a hu hwr
        show (o.step (waveView T w)).lds a = _
        rcases hSplit u hu with h | h
        · rw [h] at hwr ⊢
          exact hStepL a (by rw [hfp]; exact hwr)
        · have hnw : ¬ (o.fp (S.waves w)).ldsW a :=
            fun hw => (hD u w (hOther u h)).1 a hwr (Or.inr hw)
          rw [hFrL a hnw]
          exact hLW u a h hwr
      · intro a hno
        show (o.step (waveView T w)).lds a = _
        rw [hFrL a (hno w hwNot)]
        exact hLF a (fun u hu => hno u (hTail u hu))
      · intro u a hu hwr
        show (o.step (waveView T w)).hbm a = _
        rcases hSplit u hu with h | h
        · rw [h] at hwr ⊢
          exact hStepH a (by rw [hfp]; exact hwr)
        · have hnw : ¬ (o.fp (S.waves w)).hbmW a :=
            fun hw => (hD u w (hOther u h)).2 a hwr (Or.inr hw)
          rw [hFrH a hnw]
          exact hHW u a h hwr
      · intro a hno
        show (o.step (waveView T w)).hbm a = _
        rw [hFrH a (hno w hwNot)]
        exact hHF a (fun u hu => hno u (hTail u hu))

omit [OpLean.Lang.HwFp] in
/-- Running a local operation on every wave, from a state `S` in which what one wave writes no
other wave reads or writes (footprints at `S`): kernel arguments are unchanged, every wave's new
private state and the values on its write footprint are what it computes from its own view of `S`,
and shared memory outside all write footprints is unchanged. -/
theorem WaveOp.applyWaves_lift_finRange {NW W : Nat} (o : WaveOp W) (hLoc : o.Local)
    (S : BvWorkgroupState NW W)
    (hD : ∀ u₁ u₂ : Fin NW, u₁ ≠ u₂ →
      (∀ a, (o.fp (S.waves u₁)).ldsW a →
        ¬ ((o.fp (S.waves u₂)).ldsR a ∨ (o.fp (S.waves u₂)).ldsW a)) ∧
      (∀ a, (o.fp (S.waves u₁)).hbmW a →
        ¬ ((o.fp (S.waves u₂)).hbmR a ∨ (o.fp (S.waves u₂)).hbmW a))) :
    (applyWaves o.lift (List.finRange NW) S).kernarg = S.kernarg ∧
    (∀ w, (applyWaves o.lift (List.finRange NW) S).waves w =
      privOfWaveState (o.step (waveView S w))) ∧
    (∀ w a, (o.fp (S.waves w)).ldsW a →
      (applyWaves o.lift (List.finRange NW) S).lds a = (o.step (waveView S w)).lds a) ∧
    (∀ a, (∀ w, ¬ (o.fp (S.waves w)).ldsW a) →
      (applyWaves o.lift (List.finRange NW) S).lds a = S.lds a) ∧
    (∀ w a, (o.fp (S.waves w)).hbmW a →
      (applyWaves o.lift (List.finRange NW) S).hbm a = (o.step (waveView S w)).hbm a) ∧
    (∀ a, (∀ w, ¬ (o.fp (S.waves w)).hbmW a) →
      (applyWaves o.lift (List.finRange NW) S).hbm a = S.hbm a) :=
  applyWaves_lift_inv o hLoc S hD (List.finRange NW) S (List.nodup_finRange NW) rfl
    (fun u hu => absurd (List.mem_finRange u) hu) (fun _ _ => rfl)
    (fun u _ hu => absurd (List.mem_finRange u) hu) (fun _ _ => rfl)
    (fun u _ hu => absurd (List.mem_finRange u) hu) (fun _ _ => rfl)

omit [OpLean.Lang.HwFp] in
/-- One lock-step step under same-item data-race freedom: every wave's result is what it computes
from its own view of the lock-step state before the item. With `S := MProg.lockAt p st₀ k` and
`S' := MProg.lockAt p st₀ (k + 1)`: kernel arguments are unchanged; `S'.waves w` is the private
part of `o.step (waveView S w)`; on wave `w`'s write footprint `S'` holds the values written by
`o.step (waveView S w)`; outside all write footprints shared memory is unchanged. -/
theorem MProg.lockAt_succ_op {NW W : Nat} (p : MProg W) (st₀ : BvWorkgroupState NW W) {k : Nat}
    {o : WaveOp W} (hk : p[k]? = some (.op o)) (hoLoc : o.Local)
    (hD : ∀ u₁ u₂ : Fin NW, u₁ ≠ u₂ →
      (∀ a, (o.fp ((MProg.lockAt p st₀ k).waves u₁)).ldsW a →
        ¬ ((o.fp ((MProg.lockAt p st₀ k).waves u₂)).ldsR a ∨
           (o.fp ((MProg.lockAt p st₀ k).waves u₂)).ldsW a)) ∧
      (∀ a, (o.fp ((MProg.lockAt p st₀ k).waves u₁)).hbmW a →
        ¬ ((o.fp ((MProg.lockAt p st₀ k).waves u₂)).hbmR a ∨
           (o.fp ((MProg.lockAt p st₀ k).waves u₂)).hbmW a))) :
    (MProg.lockAt p st₀ (k + 1)).kernarg = (MProg.lockAt p st₀ k).kernarg ∧
    (∀ w, (MProg.lockAt p st₀ (k + 1)).waves w =
      privOfWaveState (o.step (waveView (MProg.lockAt p st₀ k) w))) ∧
    (∀ w a, (o.fp ((MProg.lockAt p st₀ k).waves w)).ldsW a →
      (MProg.lockAt p st₀ (k + 1)).lds a =
        (o.step (waveView (MProg.lockAt p st₀ k) w)).lds a) ∧
    (∀ a, (∀ w, ¬ (o.fp ((MProg.lockAt p st₀ k).waves w)).ldsW a) →
      (MProg.lockAt p st₀ (k + 1)).lds a = (MProg.lockAt p st₀ k).lds a) ∧
    (∀ w a, (o.fp ((MProg.lockAt p st₀ k).waves w)).hbmW a →
      (MProg.lockAt p st₀ (k + 1)).hbm a =
        (o.step (waveView (MProg.lockAt p st₀ k) w)).hbm a) ∧
    (∀ a, (∀ w, ¬ (o.fp ((MProg.lockAt p st₀ k).waves w)).hbmW a) →
      (MProg.lockAt p st₀ (k + 1)).hbm a = (MProg.lockAt p st₀ k).hbm a) := by
  rw [MProg.lockAt_succ_op_eq p st₀ hk]
  exact o.applyWaves_lift_finRange hoLoc _ hD

omit [OpLean.Lang.HwFp] in
/-- `MProg.lockAt_succ_op` with the same-item hypothesis discharged by `DrfAlongLockstep`. -/
theorem MProg.lockAt_succ_op_of_drf {NW W : Nat} (p : MProg W) (st₀ : BvWorkgroupState NW W)
    (hDrf : DrfAlongLockstep p st₀) {k : Nat} {o : WaveOp W} (hk : p[k]? = some (.op o))
    (hoLoc : o.Local) :
    (MProg.lockAt p st₀ (k + 1)).kernarg = (MProg.lockAt p st₀ k).kernarg ∧
    (∀ w, (MProg.lockAt p st₀ (k + 1)).waves w =
      privOfWaveState (o.step (waveView (MProg.lockAt p st₀ k) w))) ∧
    (∀ w a, (o.fp ((MProg.lockAt p st₀ k).waves w)).ldsW a →
      (MProg.lockAt p st₀ (k + 1)).lds a =
        (o.step (waveView (MProg.lockAt p st₀ k) w)).lds a) ∧
    (∀ a, (∀ w, ¬ (o.fp ((MProg.lockAt p st₀ k).waves w)).ldsW a) →
      (MProg.lockAt p st₀ (k + 1)).lds a = (MProg.lockAt p st₀ k).lds a) ∧
    (∀ w a, (o.fp ((MProg.lockAt p st₀ k).waves w)).hbmW a →
      (MProg.lockAt p st₀ (k + 1)).hbm a =
        (o.step (waveView (MProg.lockAt p st₀ k) w)).hbm a) ∧
    (∀ a, (∀ w, ¬ (o.fp ((MProg.lockAt p st₀ k).waves w)).hbmW a) →
      (MProg.lockAt p st₀ (k + 1)).hbm a = (MProg.lockAt p st₀ k).hbm a) :=
  MProg.lockAt_succ_op p st₀ hk hoLoc (fun u₁ u₂ hne => hDrf k k o o u₁ u₂ hk hk rfl hne)

/-! ## 3. Segments and program items -/

omit [OpLean.Lang.HwFp] in
/-- An operation item does not change the segment index. -/
theorem MProg.epochOf_succ_op {W : Nat} (p : MProg W) {k : Nat} {o : WaveOp W}
    (hk : p[k]? = some (.op o)) : MProg.epochOf p (k + 1) = MProg.epochOf p k := by
  simp [MProg.epochOf, List.take_add_one, hk, List.filter_append, MItem.isBarrier]

omit [OpLean.Lang.HwFp] in
/-- A barrier starts the next segment. -/
theorem MProg.epochOf_succ_barrier {W : Nat} (p : MProg W) {k : Nat}
    (hk : p[k]? = some .barrier) : MProg.epochOf p (k + 1) = MProg.epochOf p k + 1 := by
  simp [MProg.epochOf, List.take_add_one, hk, List.filter_append]
  rfl

omit [OpLean.Lang.HwFp] in
/-- An atomic item of the translated program is the lift of an operation item of the trace. -/
theorem MProg.toProg_getElem?_atomic {NW W : Nat} (p : MProg W) {k : Nat}
    {op : BvWgWaveOp NW W} (h : (MProg.toProg (NW := NW) p)[k]? = some (.atomic op)) :
    ∃ o : WaveOp W, p[k]? = some (.op o) ∧ op = o.lift := by
  unfold MProg.toProg at h
  rw [List.getElem?_map] at h
  cases hx : p[k]? with
  | none => rw [hx] at h; simp at h
  | some x =>
      rw [hx] at h
      cases x with
      | op o =>
          refine ⟨o, rfl, ?_⟩
          simp only [Option.map_some, MItem.toProgOp, Option.some.injEq,
            BvWgProgramOp.atomic.injEq] at h
          exact h.symm
      | barrier => simp [MItem.toProgOp] at h

omit [OpLean.Lang.HwFp] in
/-- A barrier of the translated program is a barrier of the trace. -/
theorem MProg.toProg_getElem?_barrier {NW W : Nat} (p : MProg W) {k : Nat}
    (h : (MProg.toProg (NW := NW) p)[k]? = some .barrier) : p[k]? = some .barrier := by
  unfold MProg.toProg at h
  rw [List.getElem?_map] at h
  cases hx : p[k]? with
  | none => rw [hx] at h; simp at h
  | some x =>
      rw [hx] at h
      cases x with
      | op o => simp [MItem.toProgOp] at h
      | barrier => rfl

/-! ## 4. The invariant of asynchronous execution -/

/-- Invariant relating an asynchronous state `⟨wg, pcs⟩` to the lock-step run: all waves are in
the same segment; kernel arguments are the initial ones; each wave's private state is the
lock-step one at its program counter; a shared cell that no other wave writes anywhere in the
current segment has, for wave `w`, the lock-step value at `w`'s program counter. -/
private structure AsyncInv {NW W : Nat} (p : MProg W) (st₀ : BvWorkgroupState NW W)
    (wg : BvWorkgroupState NW W) (pcs : Fin NW → Nat) : Prop where
  epoch : ∀ u w, MProg.epochOf p (pcs u) = MProg.epochOf p (pcs w)
  kernarg : wg.kernarg = st₀.kernarg
  waves : ∀ w, wg.waves w = (MProg.lockAt p st₀ (pcs w)).waves w
  lds : ∀ a w,
    (∀ k o u, p[k]? = some (MItem.op o) → MProg.epochOf p k = MProg.epochOf p (pcs w) → u ≠ w →
      ¬ (o.fp ((MProg.lockAt p st₀ k).waves u)).ldsW a) →
    wg.lds a = (MProg.lockAt p st₀ (pcs w)).lds a
  hbm : ∀ a w,
    (∀ k o u, p[k]? = some (MItem.op o) → MProg.epochOf p k = MProg.epochOf p (pcs w) → u ≠ w →
      ¬ (o.fp ((MProg.lockAt p st₀ k).waves u)).hbmW a) →
    wg.hbm a = (MProg.lockAt p st₀ (pcs w)).hbm a

omit [OpLean.Lang.HwFp] in
private theorem AsyncInv.init {NW W : Nat} (p : MProg W) (st₀ : BvWorkgroupState NW W) :
    AsyncInv p st₀ st₀ (fun _ : Fin NW => 0) where
  epoch _ _ := rfl
  kernarg := rfl
  waves _ := rfl
  lds _ _ _ := rfl
  hbm _ _ _ := rfl

omit [OpLean.Lang.HwFp] in
/-- When all waves are at the same position, the asynchronous state is the lock-step state. -/
private theorem AsyncInv.eq_lockAt {NW W : Nat} {p : MProg W} {st₀ wg : BvWorkgroupState NW W}
    {pcs : Fin NW → Nat} (hNW : 0 < NW) (hDrf : DrfAlongLockstep p st₀)
    (hInv : AsyncInv p st₀ wg pcs) {b : Nat} (hb : ∀ w, pcs w = b) :
    wg = MProg.lockAt p st₀ b := by
  refine BvWorkgroupState.ext_fields ?_ ?_ ?_ ?_
  · funext a
    by_cases hW : ∃ k o, ∃ u : Fin NW, p[k]? = some (MItem.op o) ∧
        MProg.epochOf p k = MProg.epochOf p b ∧ (o.fp ((MProg.lockAt p st₀ k).waves u)).hbmW a
    · obtain ⟨k, o, u, hk, hke, hwr⟩ := hW
      have h := hInv.hbm a u (by
        intro k' o' u' hk' hke' hne hwr'
        rw [hb u] at hke'
        exact (hDrf k k' o o' u u' hk hk' (hke.trans hke'.symm) (Ne.symm hne)).2 a hwr
          (Or.inr hwr'))
      rw [hb u] at h
      exact h
    · have h := hInv.hbm a ⟨0, hNW⟩ (by
        intro k' o' u' hk' hke' _ hwr'
        rw [hb] at hke'
        exact hW ⟨k', o', u', hk', hke', hwr'⟩)
      rw [hb] at h
      exact h
  · funext a
    by_cases hW : ∃ k o, ∃ u : Fin NW, p[k]? = some (MItem.op o) ∧
        MProg.epochOf p k = MProg.epochOf p b ∧ (o.fp ((MProg.lockAt p st₀ k).waves u)).ldsW a
    · obtain ⟨k, o, u, hk, hke, hwr⟩ := hW
      have h := hInv.lds a u (by
        intro k' o' u' hk' hke' hne hwr'
        rw [hb u] at hke'
        exact (hDrf k k' o o' u u' hk hk' (hke.trans hke'.symm) (Ne.symm hne)).1 a hwr
          (Or.inr hwr'))
      rw [hb u] at h
      exact h
    · have h := hInv.lds a ⟨0, hNW⟩ (by
        intro k' o' u' hk' hke' _ hwr'
        rw [hb] at hke'
        exact hW ⟨k', o', u', hk', hke', hwr'⟩)
      rw [hb] at h
      exact h
  · rw [hInv.kernarg, MProg.lockAt_kernarg]
  · funext w
    rw [hInv.waves w, hb w]

omit [OpLean.Lang.HwFp] in
/-- A wave executing its current operation preserves the invariant. -/
private theorem AsyncInv.waveStep {NW W : Nat} {p : MProg W} {st₀ wg : BvWorkgroupState NW W}
    {pcs : Fin NW → Nat} (hDrf : DrfAlongLockstep p st₀) (hInv : AsyncInv p st₀ wg pcs)
    {w : Fin NW} {o : WaveOp W} (hk : p[pcs w]? = some (.op o)) (hoLoc : o.Local) :
    AsyncInv p st₀ (applyWaveResult wg w (o.step (waveView wg w)))
      (updatePc pcs w (pcs w + 1)) := by
  obtain ⟨_, hSW, hSLW, hSLF, hSHW, hSHF⟩ := MProg.lockAt_succ_op_of_drf p st₀ hDrf hk hoLoc
  have hEp : MProg.epochOf p (pcs w + 1) = MProg.epochOf p (pcs w) := MProg.epochOf_succ_op p hk
  -- the acting wave's view agrees with its lock-step view wherever it looks
  have hPriv : privOfWaveState (waveView wg w) =
      privOfWaveState (waveView (MProg.lockAt p st₀ (pcs w)) w) := hInv.waves w
  have hKern : (waveView wg w).kernarg = (waveView (MProg.lockAt p st₀ (pcs w)) w).kernarg := by
    show wg.kernarg = (MProg.lockAt p st₀ (pcs w)).kernarg
    rw [hInv.kernarg, MProg.lockAt_kernarg]
  have hfp : o.fp (privOfWaveState (waveView wg w)) =
      o.fp ((MProg.lockAt p st₀ (pcs w)).waves w) := by
    rw [hPriv]; rfl
  have hRdL : ∀ a, (o.fp (privOfWaveState (waveView wg w))).ldsR a →
      (waveView wg w).lds a = (waveView (MProg.lockAt p st₀ (pcs w)) w).lds a := by
    intro a ha
    rw [hfp] at ha
    exact hInv.lds a w (fun k' o' u hk' hke hne hwr =>
      (hDrf k' (pcs w) o' o u w hk' hk hke hne).1 a hwr (Or.inl ha))
  have hRdH : ∀ a, (o.fp (privOfWaveState (waveView wg w))).hbmR a →
      (waveView wg w).hbm a = (waveView (MProg.lockAt p st₀ (pcs w)) w).hbm a := by
    intro a ha
    rw [hfp] at ha
    exact hInv.hbm a w (fun k' o' u hk' hke hne hwr =>
      (hDrf k' (pcs w) o' o u w hk' hk hke hne).2 a hwr (Or.inl ha))
  obtain ⟨hStepPriv, hStepL, hStepH⟩ := hoLoc.dep _ _ hPriv hKern hRdL hRdH
  have hFrL : ∀ a, ¬ (o.fp ((MProg.lockAt p st₀ (pcs w)).waves w)).ldsW a →
      (o.step (waveView wg w)).lds a = wg.lds a := by
    intro a ha
    exact hoLoc.lds_frame (waveView wg w) a (by rw [hfp]; exact ha)
  have hFrH : ∀ a, ¬ (o.fp ((MProg.lockAt p st₀ (pcs w)).waves w)).hbmW a →
      (o.step (waveView wg w)).hbm a = wg.hbm a := by
    intro a ha
    exact hoLoc.hbm_frame (waveView wg w) a (by rw [hfp]; exact ha)
  have hEpAll : ∀ x, MProg.epochOf p (updatePc pcs w (pcs w + 1) x) = MProg.epochOf p (pcs w) := by
    intro x
    by_cases hx : x = w
    · rw [hx, updatePc_self, hEp]
    · rw [updatePc_ne _ _ hx]
      exact hInv.epoch x w
  refine ⟨?_, hInv.kernarg, ?_, ?_, ?_⟩
  · intro u v
    rw [hEpAll u, hEpAll v]
  · intro u
    by_cases hu : u = w
    · rw [hu, updatePc_self, applyWaveResult_waves_same, hSW w]
      exact hStepPriv
    · rw [updatePc_ne _ _ hu, applyWaveResult_waves_ne _ _ hu]
      exact hInv.waves u
  · intro a u hP
    show (o.step (waveView wg w)).lds a = _
    by_cases hu : u = w
    · have hP' : ∀ k' o' u', p[k']? = some (MItem.op o') →
          MProg.epochOf p k' = MProg.epochOf p (pcs w) → u' ≠ w →
          ¬ (o'.fp ((MProg.lockAt p st₀ k').waves u')).ldsW a := by
        intro k' o' u' hk' hke hne
        exact hP k' o' u' hk' (by rw [hEpAll u]; exact hke) (by rw [hu]; exact hne)
      rw [hu, updatePc_self]
      by_cases hwr : (o.fp ((MProg.lockAt p st₀ (pcs w)).waves w)).ldsW a
      · rw [hSLW w a hwr]
        exact hStepL a (by rw [hfp]; exact hwr)
      · have hno : ∀ u', ¬ (o.fp ((MProg.lockAt p st₀ (pcs w)).waves u')).ldsW a := by
          intro u'
          by_cases hu' : u' = w
          · rw [hu']; exact hwr
          · exact hP' (pcs w) o u' hk rfl hu'
        rw [hFrL a hwr, hSLF a hno]
        exact hInv.lds a w hP'
    · have hP' : ∀ k' o' u', p[k']? = some (MItem.op o') →
          MProg.epochOf p k' = MProg.epochOf p (pcs u) → u' ≠ u →
          ¬ (o'.fp ((MProg.lockAt p st₀ k').waves u')).ldsW a := by
        intro k' o' u' hk' hke hne
        exact hP k' o' u' hk' (by rw [updatePc_ne _ _ hu]; exact hke) hne
      have hnw : ¬ (o.fp ((MProg.lockAt p st₀ (pcs w)).waves w)).ldsW a :=
        hP' (pcs w) o w hk (hInv.epoch w u) (Ne.symm hu)
      rw [updatePc_ne _ _ hu, hFrL a hnw]
      exact hInv.lds a u hP'
  · intro a u hP
    show (o.step (waveView wg w)).hbm a = _
    by_cases hu : u = w
    · have hP' : ∀ k' o' u', p[k']? = some (MItem.op o') →
          MProg.epochOf p k' = MProg.epochOf p (pcs w) → u' ≠ w →
          ¬ (o'.fp ((MProg.lockAt p st₀ k').waves u')).hbmW a := by
        intro k' o' u' hk' hke hne
        exact hP k' o' u' hk' (by rw [hEpAll u]; exact hke) (by rw [hu]; exact hne)
      rw [hu, updatePc_self]
      by_cases hwr : (o.fp ((MProg.lockAt p st₀ (pcs w)).waves w)).hbmW a
      · rw [hSHW w a hwr]
        exact hStepH a (by rw [hfp]; exact hwr)
      · have hno : ∀ u', ¬ (o.fp ((MProg.lockAt p st₀ (pcs w)).waves u')).hbmW a := by
          intro u'
          by_cases hu' : u' = w
          · rw [hu']; exact hwr
          · exact hP' (pcs w) o u' hk rfl hu'
        rw [hFrH a hwr, hSHF a hno]
        exact hInv.hbm a w hP'
    · have hP' : ∀ k' o' u', p[k']? = some (MItem.op o') →
          MProg.epochOf p k' = MProg.epochOf p (pcs u) → u' ≠ u →
          ¬ (o'.fp ((MProg.lockAt p st₀ k').waves u')).hbmW a := by
        intro k' o' u' hk' hke hne
        exact hP k' o' u' hk' (by rw [updatePc_ne _ _ hu]; exact hke) hne
      have hnw : ¬ (o.fp ((MProg.lockAt p st₀ (pcs w)).waves w)).hbmW a :=
        hP' (pcs w) o w hk (hInv.epoch w u) (Ne.symm hu)
      rw [updatePc_ne _ _ hu, hFrH a hnw]
      exact hInv.hbm a u hP'

omit [OpLean.Lang.HwFp] in
/-- Passing a barrier preserves the invariant. -/
private theorem AsyncInv.barrierStep {NW W : Nat} {p : MProg W} {st₀ wg : BvWorkgroupState NW W}
    {pcs : Fin NW → Nat} (hNW : 0 < NW) (hDrf : DrfAlongLockstep p st₀)
    (hInv : AsyncInv p st₀ wg pcs) {b : Nat} (hk : p[b]? = some .barrier)
    (hAll : ∀ w, pcs w = b) : AsyncInv p st₀ wg (fun _ : Fin NW => b + 1) := by
  have hEq : wg = MProg.lockAt p st₀ (b + 1) := by
    rw [MProg.lockAt_succ_barrier p st₀ hk]
    exact hInv.eq_lockAt hNW hDrf hAll
  exact
    { epoch := fun _ _ => rfl
      kernarg := hInv.kernarg
      waves := fun w => by rw [← hEq]
      lds := fun a _ _ => by rw [← hEq]
      hbm := fun a _ _ => by rw [← hEq] }

omit [OpLean.Lang.HwFp] in
private theorem AsyncInv.step {NW W : Nat} {p : MProg W} {st₀ : BvWorkgroupState NW W}
    (hNW : 0 < NW) (hLoc : ∀ o : WaveOp W, MItem.op o ∈ p → o.Local)
    (hDrf : DrfAlongLockstep p st₀) {s s' : BvAsyncState NW W}
    (hInv : AsyncInv p st₀ s.wg s.pcs) (hStep : BvWgAsyncStep (MProg.toProg p) s s') :
    AsyncInv p st₀ s'.wg s'.pcs := by
  cases hStep with
  | waveStep w op hAt =>
      obtain ⟨o, hk, rfl⟩ := MProg.toProg_getElem?_atomic p hAt
      exact hInv.waveStep hDrf hk (hLoc o (List.mem_of_getElem? hk))
  | barrierStep pc hAt hAll =>
      exact hInv.barrierStep hNW hDrf (MProg.toProg_getElem?_barrier p hAt) hAll

omit [OpLean.Lang.HwFp] in
private theorem AsyncInv.exec {NW W : Nat} {p : MProg W} {st₀ : BvWorkgroupState NW W}
    (hNW : 0 < NW) (hLoc : ∀ o : WaveOp W, MItem.op o ∈ p → o.Local)
    (hDrf : DrfAlongLockstep p st₀) {s s' : BvAsyncState NW W}
    (hExec : BvWgAsyncExec (MProg.toProg p) s s') :
    AsyncInv p st₀ s.wg s.pcs → AsyncInv p st₀ s'.wg s'.pcs := by
  induction hExec with
  | refl _ => exact id
  | step hs _ ih => exact fun h => ih (AsyncInv.step hNW hLoc hDrf h hs)

/-! ## 5. Reduction theorem -/

omit [OpLean.Lang.HwFp] in
/-- **Asynchronous execution reduces to lock-step.** For a trace of local operations that is
data-race free along its lock-step run, every complete asynchronous execution (per-wave program
counters, arbitrary interleaving between barriers) ends in the lock-step final state. -/
theorem MProg.async_eq_lockstep {NW W : Nat} (p : MProg W) (hNW : 0 < NW)
    (hLoc : ∀ o : WaveOp W, MItem.op o ∈ p → o.Local)
    (st₀ stF : BvWorkgroupState NW W)
    (hDrf : DrfAlongLockstep p st₀)
    (hExec : BvWgAsyncExec (MProg.toProg (NW := NW) p) ⟨st₀, fun _ => 0⟩ ⟨stF, fun _ => p.length⟩) :
    stF = MProg.lockRun p st₀ := by
  have hFin : AsyncInv p st₀ stF (fun _ : Fin NW => p.length) :=
    AsyncInv.exec hNW hLoc hDrf hExec (AsyncInv.init p st₀)
  rw [hFin.eq_lockAt hNW hDrf (b := p.length) (fun _ => rfl)]
  exact MProg.lockAt_of_length_le p st₀ (Nat.le_refl _)

end OpLean.Lang
