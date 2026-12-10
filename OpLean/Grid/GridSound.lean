/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Grid.InflightGrid

/-!
# Grid soundness from reachable-state footprint confinement (`OpLean.Grid.GridSound`)

`inflightGrid_disjoint_sound` of `OpLean.Grid.InflightGrid` assumes footprint and independence
facts about **every** `InflightFtStep` from **every** state, reachable or not; no real kernel
satisfies them. This file replaces those hypotheses by facts that real kernels do satisfy and that
are discharged mechanically (`OpLean.Grid.PtrProv`):

* `FpConfined O s`: every pending, not yet performed memory operation of `s` reads HBM only
  outside the region `O` and writes HBM only inside `O`. It is required **only for the states the
  workgroup reaches in isolation from its launch state** (`hConf`).
* The per-workgroup functional theorem (`hFunc`), for every initial HBM that agrees with the real
  one outside `O`: a complete isolated run leaves the workgroup's output tile at its expected
  values and every other address unchanged. The existing per-kernel theorems have this form (their
  hypotheses only constrain input tensors, which lie outside `O`).
* Pairwise disjoint output tiles.

**Main theorem (`inflightGrid_sound_of_confined`).** Under these hypotheses, every complete
concurrent execution of the grid (`InflightGridExec`, any interleaving of the workgroups' in-flight
steps over one shared HBM) ends with every workgroup's tile holding that workgroup's expected values
and every address outside all tiles unchanged.

Proof idea:
1. *Projection* (`grid_project`): because a workgroup never reads `O` and every workgroup writes
   only inside `O`, each workgroup's steps in the concurrent execution can be replayed in isolation
   from its own launch state; the replay agrees with the concurrent state outside `O` and is
   locally equivalent (`LocEqv`: same positions, registers, LDS, in-flight queues up to the HBM
   snapshots stored in performed entries).
2. *No stray writes* (twin runs): a write by workgroup `g` to an address `b ∈ O` outside its own
   tile would be visible at the end of a "twin" isolated run started from an HBM that differs from
   the real one only at `b`; since `g` never reads `O`, the twin behaves identically, so its final
   value at `b` is the value written — contradicting the frame part of `hFunc` for the twin's
   initial HBM. Hence every write of every workgroup lands in its own tile, and the concurrent final
   HBM is the per-tile merge of the isolated runs.
-/

@[expose] public section

namespace OpLean.Grid

open OpLean.Lang
open OpLean.AMDGPU

variable [HwFp]

-- ===========================================================================
-- 1. Local equivalence of in-flight states
-- ===========================================================================

/-- A performed result with its HBM snapshot erased. -/
def stripHbm {W : Nat} (v : BvWaveState W) : BvWaveState W := { v with hbm := fun _ => 0#32 }

/-- Two in-flight entries are equivalent: same instruction, queue, issue registers, and results
that agree except on the HBM snapshot. -/
def OpEqv {W : Nat} (e₁ e₂ : InflightOp W) : Prop :=
  e₁.ins = e₂.ins ∧ e₁.queue = e₂.queue ∧ e₁.issueRegs = e₂.issueRegs ∧
    e₁.result.map stripHbm = e₂.result.map stripHbm

omit [HwFp] in
theorem OpEqv.refl {W : Nat} (e : InflightOp W) : OpEqv e e := ⟨rfl, rfl, rfl, rfl⟩

omit [HwFp] in
theorem OpEqv.symm {W : Nat} {e₁ e₂ : InflightOp W} (h : OpEqv e₁ e₂) : OpEqv e₂ e₁ :=
  ⟨h.1.symm, h.2.1.symm, h.2.2.1.symm, h.2.2.2.symm⟩

omit [HwFp] in
theorem OpEqv.trans {W : Nat} {e₁ e₂ e₃ : InflightOp W} (h : OpEqv e₁ e₂) (h' : OpEqv e₂ e₃) :
    OpEqv e₁ e₃ :=
  ⟨h.1.trans h'.1, h.2.1.trans h'.2.1, h.2.2.1.trans h'.2.2.1, h.2.2.2.trans h'.2.2.2⟩

omit [HwFp] in
theorem OpEqv.fp_eq {W : Nat} {e₁ e₂ : InflightOp W} (h : OpEqv e₁ e₂) (c : BvWavePriv W) :
    e₁.fp c = e₂.fp c := by
  obtain ⟨hi, _, hr, _⟩ := h
  simp only [InflightOp.fp, InflightOp.operandRegs, hi, hr]

/-- Local equivalence of two in-flight states of one workgroup: everything except HBM agrees
(in-flight entries up to `OpEqv`). -/
structure LocEqv {NW W : Nat} (s₁ s₂ : InflightState NW W) : Prop where
  pos : s₁.pos = s₂.pos
  «lds» : s₁.wg.lds = s₂.wg.lds
  kernarg : s₁.wg.kernarg = s₂.wg.kernarg
  «waves» : s₁.wg.waves = s₂.wg.waves
  pend : ∀ w, List.Forall₂ OpEqv (s₁.pend w) (s₂.pend w)

section ListLemmas

variable {α : Type} {R : α → α → Prop}

omit [HwFp] in
theorem forall₂_refl' (hR : ∀ a, R a a) : ∀ l : List α, List.Forall₂ R l l
  | [] => .nil
  | a :: l => .cons (hR a) (forall₂_refl' hR l)

omit [HwFp] in
theorem forall₂_symm' (hR : ∀ a b, R a b → R b a) :
    ∀ {l₁ l₂ : List α}, List.Forall₂ R l₁ l₂ → List.Forall₂ R l₂ l₁
  | _, _, .nil => .nil
  | _, _, .cons h t => .cons (hR _ _ h) (forall₂_symm' hR t)

omit [HwFp] in
theorem forall₂_trans' (hR : ∀ a b c, R a b → R b c → R a c) :
    ∀ {l₁ l₂ l₃ : List α}, List.Forall₂ R l₁ l₂ → List.Forall₂ R l₂ l₃ → List.Forall₂ R l₁ l₃
  | _, _, _, .nil, .nil => .nil
  | _, _, _, .cons h t, .cons h' t' => .cons (hR _ _ _ h h') (forall₂_trans' hR t t')

omit [HwFp] in
theorem forall₂_getElem? : ∀ {l₁ l₂ : List α}, List.Forall₂ R l₁ l₂ → ∀ {i : Nat} {a : α},
    l₁[i]? = some a → ∃ b, l₂[i]? = some b ∧ R a b
  | _, _, .nil, _, _, h => by simp at h
  | _, _, .cons hab t, 0, _, h => by
      simp only [List.getElem?_cons_zero, Option.some.injEq] at h
      subst h; exact ⟨_, rfl, hab⟩
  | _, _, .cons _ t, i + 1, _, h => by
      simp only [List.getElem?_cons_succ] at h ⊢
      exact forall₂_getElem? t h

omit [HwFp] in
theorem forall₂_getElem?_rev : ∀ {l₁ l₂ : List α}, List.Forall₂ R l₁ l₂ → ∀ {i : Nat} {b : α},
    l₂[i]? = some b → ∃ a, l₁[i]? = some a ∧ R a b
  | _, _, .nil, _, _, h => by simp at h
  | _, _, .cons hab t, 0, _, h => by
      simp only [List.getElem?_cons_zero, Option.some.injEq] at h
      subst h; exact ⟨_, rfl, hab⟩
  | _, _, .cons _ t, i + 1, _, h => by
      simp only [List.getElem?_cons_succ] at h ⊢
      exact forall₂_getElem?_rev t h

omit [HwFp] in
theorem forall₂_mem : ∀ {l₁ l₂ : List α}, List.Forall₂ R l₁ l₂ → ∀ {a : α}, a ∈ l₁ →
    ∃ b ∈ l₂, R a b
  | _, _, .nil, _, h => by simp at h
  | _, _, .cons hab t, _, h => by
      rcases List.mem_cons.1 h with rfl | h
      · exact ⟨_, List.mem_cons_self .., hab⟩
      · obtain ⟨b, hb, hr⟩ := forall₂_mem t h
        exact ⟨b, List.mem_cons_of_mem _ hb, hr⟩

omit [HwFp] in
theorem forall₂_append_single {l₁ l₂ : List α} {a b : α} (h : List.Forall₂ R l₁ l₂) (hab : R a b) :
    List.Forall₂ R (l₁ ++ [a]) (l₂ ++ [b]) :=
  List.rel_append h (.cons hab .nil)

omit [HwFp] in
theorem forall₂_set : ∀ {l₁ l₂ : List α}, List.Forall₂ R l₁ l₂ → ∀ (i : Nat) {a b : α}, R a b →
    List.Forall₂ R (l₁.set i a) (l₂.set i b)
  | _, _, .nil, _, _, _, _ => by simp
  | _, _, .cons hab t, 0, _, _, h => by simpa using List.Forall₂.cons h t
  | _, _, .cons hab t, i + 1, _, _, h => by
      simpa using List.Forall₂.cons hab (forall₂_set t i h)

omit [HwFp] in
theorem forall₂_eraseIdx : ∀ {l₁ l₂ : List α}, List.Forall₂ R l₁ l₂ → ∀ (i : Nat),
    List.Forall₂ R (l₁.eraseIdx i) (l₂.eraseIdx i)
  | _, _, .nil, _ => by simp
  | _, _, .cons _ t, 0 => by simpa using t
  | _, _, .cons hab t, i + 1 => by
      simpa using List.Forall₂.cons hab (forall₂_eraseIdx t i)

omit [HwFp] in
theorem forall₂_nil_right {l : List α} (h : List.Forall₂ R l []) : l = [] := by
  cases h; rfl

end ListLemmas

omit [HwFp] in
theorem LocEqv.refl {NW W : Nat} (s : InflightState NW W) : LocEqv s s :=
  ⟨rfl, rfl, rfl, rfl, fun _ => forall₂_refl' OpEqv.refl _⟩

omit [HwFp] in
theorem LocEqv.symm {NW W : Nat} {s₁ s₂ : InflightState NW W} (h : LocEqv s₁ s₂) : LocEqv s₂ s₁ :=
  ⟨h.pos.symm, h.«lds».symm, h.kernarg.symm, h.«waves».symm,
    fun w => forall₂_symm' (fun _ _ => OpEqv.symm) (h.pend w)⟩

omit [HwFp] in
theorem LocEqv.trans {NW W : Nat} {s₁ s₂ s₃ : InflightState NW W} (h : LocEqv s₁ s₂)
    (h' : LocEqv s₂ s₃) : LocEqv s₁ s₃ :=
  ⟨h.pos.trans h'.pos, h.«lds».trans h'.«lds», h.kernarg.trans h'.kernarg, h.«waves».trans h'.«waves»,
    fun w => forall₂_trans' (R := OpEqv) (fun _ _ _ => OpEqv.trans) (h.pend w) (h'.pend w)⟩

omit [HwFp] in
/-- A locally equivalent copy of a halted, drained state is halted and drained. -/
theorem LocEqv.final_eq {NW W : Nat} {st : BvWorkgroupState NW W} {s : InflightState NW W}
    (h : LocEqv ⟨st, fun _ => none, fun _ => []⟩ s) :
    s = ⟨s.wg, fun _ => none, fun _ => []⟩ := by
  obtain ⟨wg, pos, pend⟩ := s
  have hp : pos = fun _ => none := h.pos.symm
  have hq : pend = fun _ => [] := funext fun w => forall₂_nil_right (forall₂_symm'
    (fun _ _ => OpEqv.symm) (h.pend w))
  subst hp hq; rfl

-- ===========================================================================
-- 2. Auxiliary facts about the machine
-- ===========================================================================

omit [HwFp] in
theorem instrFp_empty_of_hwQueue_none {W : Nat} {ar : String} {ins : Cdna3Instr}
    (h : hwQueue? ar ins = none) (p : BvWavePriv W) : instrFp ins p = MemFp.empty := by
  cases ins <;> (try rfl) <;> simp [hwQueue?] at h <;> split at h <;> cases h

omit [HwFp] in
theorem queueCount_forall₂ {W : Nat} (q : MemQueue) :
    ∀ {l₁ l₂ : List (InflightOp W)}, List.Forall₂ OpEqv l₁ l₂ → queueCount q l₁ = queueCount q l₂
  | _, _, .nil => rfl
  | _, _, .cons h t => by
      have ih := queueCount_forall₂ q t
      simp only [queueCount, List.filter_cons, h.2.1] at ih ⊢
      split <;> simp [ih]

omit [HwFp] in
theorem retireOrderOk_forall₂ {W : Nat} {l₁ l₂ : List (InflightOp W)} (h : List.Forall₂ OpEqv l₁ l₂)
    {i : Nat} {e₁ e₂ : InflightOp W} (he : OpEqv e₁ e₂) (hr : RetireOrderOk l₁ i e₁) :
    RetireOrderOk l₂ i e₂ := by
  unfold RetireOrderOk at hr ⊢
  rw [← he.2.1]
  revert hr
  cases e₁.queue with
  | lgkm =>
      intro hr
      rcases hr with hs | hall
      · exact Or.inl (he.1 ▸ hs)
      · refine Or.inr fun j hj e' hj' hq => ?_
        obtain ⟨e'', h'', hr''⟩ := forall₂_getElem?_rev h hj'
        rw [← hr''.1]; exact hall j hj e'' h'' (hr''.2.1.trans hq)
  | vm =>
      intro hall j hj e' hj' hq
      obtain ⟨e'', h'', hr''⟩ := forall₂_getElem?_rev h hj'
      exact hall j hj e'' h'' (hr''.2.1.trans hq)
  | vs =>
      intro hall j hj e' hj' hq
      obtain ⟨e'', h'', hr''⟩ := forall₂_getElem?_rev h hj'
      exact hall j hj e'' h'' (hr''.2.1.trans hq)

omit [HwFp] in
theorem foldl_hbm_comm {W : Nat} (h : BitVec 64 → BitVec 32) (f : BvWaveState W → Nat → BvWaveState W)
    (hf : ∀ cur d, f { cur with hbm := h } d = { f cur d with hbm := h }) :
    ∀ (L : List Nat) (st : BvWaveState W),
      L.foldl f { st with hbm := h } = { L.foldl f st with hbm := h }
  | [], _ => rfl
  | d :: L, st => by
      simp only [List.foldl_cons]
      rw [hf]; exact foldl_hbm_comm h f hf L _

omit [HwFp] in
theorem bvWriteSpanDwords_hbm_irrel {W : Nat} (st : BvWaveState W) (h : BitVec 64 → BitVec 32)
    (sp : GRegSpan) (n : Nat) (vals : Fin W → Nat → BitVec 32) :
    bvWriteSpanDwords { st with hbm := h } sp n vals =
      { bvWriteSpanDwords st sp n vals with hbm := h } := by
  unfold bvWriteSpanDwords
  refine foldl_hbm_comm h _ (fun cur d => ?_) _ _
  obtain ⟨kind, base, count⟩ := sp
  cases kind <;> rfl

omit [HwFp] in
theorem privWriteSpan_hbm_irrel {W : Nat} (cur : BvWavePriv W) (sp : GRegSpan) (n : Nat)
    (v : BvWaveState W) (h : BitVec 64 → BitVec 32) :
    privWriteSpan cur sp n { v with hbm := h } = privWriteSpan cur sp n v := by
  unfold privWriteSpan
  exact (congrArg privOfWaveState (bvWriteSpanDwords_hbm_irrel
    { v with sgprs := cur.sgprs, vgprs := cur.vgprs, agprs := cur.agprs, scc := cur.scc } h sp n
    (fun l d => bvReadSpanDword v sp l d))).trans rfl

omit [HwFp] in
theorem retireRegs_hbm_irrel {W : Nat} (ins : Cdna3Instr) (cur : BvWavePriv W) (v : BvWaveState W)
    (h : BitVec 64 → BitVec 32) : retireRegs ins cur { v with hbm := h } = retireRegs ins cur v := by
  cases ins <;> simp only [retireRegs, privWriteSpan_hbm_irrel]

omit [HwFp] in
theorem retireRegs_strip {W : Nat} (ins : Cdna3Instr) (cur : BvWavePriv W) {v₁ v₂ : BvWaveState W}
    (h : stripHbm v₁ = stripHbm v₂) : retireRegs ins cur v₁ = retireRegs ins cur v₂ := by
  have h₂ : v₂ = { v₁ with hbm := v₂.hbm } := by
    obtain ⟨_, _, _, _, _, _, _⟩ := v₁
    obtain ⟨_, _, _, _, _, _, _⟩ := v₂
    simp only [stripHbm, BvWaveState.mk.injEq] at h
    obtain ⟨_, h1, h2, h3, h4, h5, h6⟩ := h
    subst h1 h2 h3 h4 h5 h6; rfl
  rw [h₂]; exact (retireRegs_hbm_irrel ins cur v₁ _).symm

omit [HwFp] in
theorem stripHbm_eq_of {W : Nat} {R₁ R₂ : BvWaveState W}
    (hp : privOfWaveState R₁ = privOfWaveState R₂) (hl : R₁.lds = R₂.lds)
    (hk : R₁.kernarg = R₂.kernarg) : stripHbm R₁ = stripHbm R₂ := by
  obtain ⟨_, _, _, _, _, _, _⟩ := R₁
  obtain ⟨_, _, _, _, _, _, _⟩ := R₂
  simp only [privOfWaveState, BvWavePriv.mk.injEq] at hp
  obtain ⟨rfl, rfl, rfl, rfl⟩ := hp
  simp only at hl hk
  subst hl hk; rfl

omit [HwFp] in
theorem ofInflight_toInflight {NW W : Nat} (s : InflightState NW W) :
    (WgLocalState.ofInflight s).toInflight s.wg.hbm = s := by
  obtain ⟨⟨_, _, _, _⟩, _, _⟩ := s; rfl

omit [HwFp] in
/-- `LocEqv` does not look at the HBM of a reconstructed workgroup state. -/
theorem LocEqv.toInflight_hbm {NW W : Nat} {loc : WgLocalState NW W} {h h' : BitVec 64 → BitVec 32}
    {s : InflightState NW W} (hE : LocEqv (loc.toInflight h) s) : LocEqv (loc.toInflight h') s :=
  ⟨hE.pos, hE.«lds», hE.kernarg, hE.«waves», hE.pend⟩

theorem _root_.OpLean.Lang.InflightFtExec.gridSnoc {NW W : Nat} {prog : Cdna3Program} {s₁ s₂ s₃ : InflightState NW W}
    (h : InflightFtExec prog s₁ s₂) (h' : InflightFtStep prog s₂ s₃) : InflightFtExec prog s₁ s₃ := by
  induction h with
  | refl => exact .step h' (.refl _)
  | step hs _ ih => exact .step hs (ih h')

theorem _root_.OpLean.Lang.InflightFtExec.gridTrans {NW W : Nat} {prog : Cdna3Program} {s₁ s₂ s₃ : InflightState NW W}
    (h : InflightFtExec prog s₁ s₂) (h' : InflightFtExec prog s₂ s₃) : InflightFtExec prog s₁ s₃ := by
  induction h with
  | refl => exact h'
  | step hs _ ih => exact .step hs (ih h')

-- ===========================================================================
-- 3. One-step write set and relational simulation
-- ===========================================================================

/-- Footprint confinement of one in-flight state: every pending, unperformed operation reads HBM
only outside `O` and writes HBM only inside `O`. -/
def FpConfined {NW W : Nat} (O : BitVec 64 → Prop) (s : InflightState NW W) : Prop :=
  ∀ (w : Fin NW) (e : InflightOp W), e ∈ s.pend w → e.result = none →
    (∀ a, (e.fp (s.wg.waves w)).hbmR a → ¬ O a) ∧ (∀ a, (e.fp (s.wg.waves w)).hbmW a → O a)

omit [HwFp] in
theorem FpConfined.of_locEqv {NW W : Nat} {O : BitVec 64 → Prop} {s₁ s₂ : InflightState NW W}
    (hE : LocEqv s₁ s₂) (hC : FpConfined O s₂) : FpConfined O s₁ := by
  intro w e he hres
  obtain ⟨e', he', hr⟩ := forall₂_mem (hE.pend w) he
  have hres' : e'.result = none := by
    have := hr.2.2.2; rw [hres] at this
    exact Option.map_eq_none_iff.1 this.symm
  rw [hr.fp_eq, hE.«waves»]
  exact hC w e' he' hres'

/-- **One-step write set.** Every step changes HBM only inside a set `X` of addresses written by a
pending unperformed operation, and every locally equivalent state whose HBM agrees outside a set
`D` that the step's reads avoid can take a matching step with the same write set and the same
written values. -/
theorem inflightFtStep_writeSet {NW W : Nat} {prog : Cdna3Program} {s₁ s₁' : InflightState NW W}
    (hst : InflightFtStep prog s₁ s₁') :
    ∃ X : BitVec 64 → Prop,
      (∀ a, X a → ∃ w e, e ∈ s₁.pend w ∧ e.result = none ∧ (e.fp (s₁.wg.waves w)).hbmW a) ∧
      (∀ a, ¬ X a → s₁'.wg.hbm a = s₁.wg.hbm a) ∧
      ∀ (D : BitVec 64 → Prop) (s₂ : InflightState NW W), LocEqv s₁ s₂ →
        (∀ a, ¬ D a → s₁.wg.hbm a = s₂.wg.hbm a) →
        (∀ w e, e ∈ s₁.pend w → e.result = none → ∀ a, (e.fp (s₁.wg.waves w)).hbmR a → ¬ D a) →
        ∃ s₂', InflightFtStep prog s₂ s₂' ∧ LocEqv s₁' s₂' ∧
          (∀ a, ¬ X a → s₂'.wg.hbm a = s₂.wg.hbm a) ∧
          (∀ a, X a → s₂'.wg.hbm a = s₁'.wg.hbm a) := by
  cases hst with
  | exec w p ins hp hi hq hs =>
      have hL := instrOp_local (W := W) ins
      have hfp : ∀ v : BvWaveState W, instrFp ins (privOfWaveState v) = MemFp.empty :=
        fun v => instrFp_empty_of_hwQueue_none hq _
      refine ⟨fun _ => False, fun _ h => h.elim, fun a _ => ?_, ?_⟩
      · show (execBvInstr ins (waveView s₁.wg w)).hbm a = s₁.wg.hbm a
        exact hL.hbm_frame _ a (by
          show ¬ (instrFp ins (privOfWaveState (waveView s₁.wg w))).hbmW a
          rw [hfp]; exact id)
      intro D s₂ hE _ _
      have hp₂ : s₂.pos w = some p := hE.pos ▸ hp
      refine ⟨_, InflightFtStep.exec s₂ w p ins hp₂ hi hq hs, ?_, fun a _ => ?_, fun _ h => h.elim⟩
      · have hpriv : privOfWaveState (waveView s₁.wg w) = privOfWaveState (waveView s₂.wg w) := by
          simp only [privOfWaveState, waveView, hE.«waves»]
        obtain ⟨hpr, -, -⟩ := hL.dep (waveView s₁.wg w) (waveView s₂.wg w) hpriv
          (by simp only [waveView, hE.kernarg])
          (fun a ha => by
            change (instrFp ins _).ldsR a at ha; rw [hfp] at ha; exact ha.elim)
          (fun a ha => by
            change (instrFp ins _).hbmR a at ha; rw [hfp] at ha; exact ha.elim)
        have hpr' : privOfWaveState (execBvInstr ins (waveView s₁.wg w)) =
            privOfWaveState (execBvInstr ins (waveView s₂.wg w)) := hpr
        have hscc : (execBvInstr ins (waveView s₁.wg w)).scc =
            (execBvInstr ins (waveView s₂.wg w)).scc := congrArg BvWavePriv.scc hpr'
        have hlds : ∀ s : InflightState NW W,
            (execBvInstr ins (waveView s.wg w)).lds = s.wg.lds := fun s => funext fun a =>
          hL.lds_frame _ a (by
            show ¬ (instrFp ins (privOfWaveState (waveView s.wg w))).ldsW a
            rw [hfp]; exact id)
        refine ⟨?_, ?_, ?_, ?_, ?_⟩
        · show updWave s₁.pos w _ = updWave s₂.pos w _
          rw [hE.pos, hscc]
        · show (execBvInstr ins (waveView s₁.wg w)).lds = (execBvInstr ins (waveView s₂.wg w)).lds
          rw [hlds s₁, hlds s₂, hE.«lds»]
        · exact hE.kernarg
        · show (fun w' => if w' = w then _ else s₁.wg.waves w') =
            (fun w' => if w' = w then _ else s₂.wg.waves w')
          rw [hpr', hE.«waves»]
        · exact hE.pend
      · show (execBvInstr ins (waveView s₂.wg w)).hbm a = s₂.wg.hbm a
        exact hL.hbm_frame _ a (by
          show ¬ (instrFp ins (privOfWaveState (waveView s₂.wg w))).hbmW a
          rw [hfp]; exact id)
  | issue w p ins q hp hi hq =>
      refine ⟨fun _ => False, fun _ h => h.elim, fun _ _ => rfl, ?_⟩
      intro D s₂ hE _ _
      have hp₂ : s₂.pos w = some p := hE.pos ▸ hp
      refine ⟨_, InflightFtStep.issue s₂ w p ins q hp₂ hi hq, ?_, fun _ _ => rfl,
        fun _ h => h.elim⟩
      refine ⟨?_, hE.«lds», hE.kernarg, hE.«waves», fun u => ?_⟩
      · show updWave s₁.pos w _ = updWave s₂.pos w _
        rw [hE.pos, hE.«waves»]
      · show List.Forall₂ OpEqv (updWave s₁.pend w _ u) (updWave s₂.pend w _ u)
        unfold updWave
        split
        · subst u
          refine forall₂_append_single (hE.pend w) ⟨rfl, rfl, ?_, rfl⟩
          show s₁.wg.waves w = s₂.wg.waves w
          rw [hE.«waves»]
        · exact hE.pend u
  | waitcnt w p vm lgkm hp hi h1 h2 =>
      refine ⟨fun _ => False, fun _ h => h.elim, fun _ _ => rfl, ?_⟩
      intro D s₂ hE _ _
      have hp₂ : s₂.pos w = some p := hE.pos ▸ hp
      refine ⟨_, InflightFtStep.waitcnt s₂ w p vm lgkm hp₂ hi
        (by rw [← queueCount_forall₂ _ (hE.pend w)]; exact h1)
        (by rw [← queueCount_forall₂ _ (hE.pend w)]; exact h2), ?_, fun _ _ => rfl,
        fun _ h => h.elim⟩
      refine ⟨?_, hE.«lds», hE.kernarg, hE.«waves», hE.pend⟩
      show updWave s₁.pos w _ = updWave s₂.pos w _
      rw [hE.pos]
  | waitVs w p k hp hi h1 =>
      refine ⟨fun _ => False, fun _ h => h.elim, fun _ _ => rfl, ?_⟩
      intro D s₂ hE _ _
      have hp₂ : s₂.pos w = some p := hE.pos ▸ hp
      refine ⟨_, InflightFtStep.waitVs s₂ w p k hp₂ hi
        (by rw [← queueCount_forall₂ _ (hE.pend w)]; exact h1), ?_, fun _ _ => rfl,
        fun _ h => h.elim⟩
      refine ⟨?_, hE.«lds», hE.kernarg, hE.«waves», hE.pend⟩
      show updWave s₁.pos w _ = updWave s₂.pos w _
      rw [hE.pos]
  | perform w i e₁ hget hok =>
      have hL := instrOp_local (W := W) e₁.ins
      have hmem : e₁ ∈ s₁.pend w := List.mem_of_getElem? hget
      refine ⟨fun a => (e₁.fp (s₁.wg.waves w)).hbmW a,
        fun a ha => ⟨w, e₁, hmem, hok.1, ha⟩, fun a ha => ?_, ?_⟩
      · show (e₁.perform s₁.wg (s₁.wg.waves w)).hbm a = s₁.wg.hbm a
        exact hL.hbm_frame _ a ha
      intro D s₂ hE hAg hRd
      obtain ⟨e₂, hget₂, hE₂⟩ := forall₂_getElem? (hE.pend w) hget
      have hres₂ : e₂.result = none := by
        have := hE₂.2.2.2; rw [hok.1] at this
        exact Option.map_eq_none_iff.1 this.symm
      have hok₂ : PerformOk (s₂.pend w) (s₂.wg.waves w) i e₂ := by
        refine ⟨hres₂, fun j hj e' hj' hr' => ?_⟩
        obtain ⟨e'', hj'', hr''⟩ := forall₂_getElem?_rev (hE.pend w) hj'
        have hres'' : e''.result = none := by
          have := hr''.2.2.2; rw [hr'] at this
          exact Option.map_eq_none_iff.1 this
        have := hok.2 j hj e'' hj'' hres''
        rwa [hr''.fp_eq, hE₂.fp_eq, hE.«waves»] at this
      refine ⟨_, InflightFtStep.perform s₂ w i e₂ hget₂ hok₂, ?_⟩
      have hops : e₁.operandRegs (s₁.wg.waves w) = e₂.operandRegs (s₂.wg.waves w) := by
        simp only [InflightOp.operandRegs, hE₂.1, hE₂.2.2.1, hE.«waves»]
      let V₁ : BvWaveState W := wgViewWith s₁.wg (e₁.operandRegs (s₁.wg.waves w))
      let V₂ : BvWaveState W := wgViewWith s₂.wg (e₁.operandRegs (s₁.wg.waves w))
      have hP₁ : e₁.perform s₁.wg (s₁.wg.waves w) = execBvInstr e₁.ins V₁ := rfl
      have hP₂ : e₂.perform s₂.wg (s₂.wg.waves w) = execBvInstr e₁.ins V₂ := by
        show execBvInstr e₂.ins (wgViewWith s₂.wg (e₂.operandRegs (s₂.wg.waves w))) = _
        rw [← hops, ← hE₂.1]
      obtain ⟨hpr, hldsW, hhbmW⟩ := hL.dep V₁ V₂ rfl
        (by simp only [V₁, V₂, wgViewWith, hE.kernarg])
        (fun a _ => by simp only [V₁, V₂, wgViewWith, hE.«lds»])
        (fun a ha => hAg a (hRd w e₁ hmem hok.1 a ha))
      have hpr' : privOfWaveState (execBvInstr e₁.ins V₁) =
          privOfWaveState (execBvInstr e₁.ins V₂) := hpr
      have hldsW' : ∀ a, (instrFp e₁.ins (e₁.operandRegs (s₁.wg.waves w))).ldsW a →
          (execBvInstr e₁.ins V₁).lds a = (execBvInstr e₁.ins V₂).lds a := hldsW
      have hhbmW' : ∀ a, (e₁.fp (s₁.wg.waves w)).hbmW a →
          (execBvInstr e₁.ins V₁).hbm a = (execBvInstr e₁.ins V₂).hbm a := hhbmW
      have hfrL : ∀ V : BvWaveState W, privOfWaveState V = e₁.operandRegs (s₁.wg.waves w) →
          ∀ a, ¬ (instrFp e₁.ins (e₁.operandRegs (s₁.wg.waves w))).ldsW a →
          (execBvInstr e₁.ins V).lds a = V.lds a :=
        fun V hV a ha => hL.lds_frame V a (by
          show ¬ (instrFp e₁.ins (privOfWaveState V)).ldsW a
          rw [hV]; exact ha)
      have hfrH : ∀ V : BvWaveState W, privOfWaveState V = e₁.operandRegs (s₁.wg.waves w) →
          ∀ a, ¬ (e₁.fp (s₁.wg.waves w)).hbmW a → (execBvInstr e₁.ins V).hbm a = V.hbm a :=
        fun V hV a ha => hL.hbm_frame V a (by
          show ¬ (instrFp e₁.ins (privOfWaveState V)).hbmW a
          rw [hV]; exact ha)
      have hlds : (execBvInstr e₁.ins V₁).lds = (execBvInstr e₁.ins V₂).lds := by
        funext a
        by_cases ha : (instrFp e₁.ins (e₁.operandRegs (s₁.wg.waves w))).ldsW a
        · exact hldsW' a ha
        · rw [hfrL V₁ rfl a ha, hfrL V₂ rfl a ha]
          simp only [V₁, V₂, wgViewWith, hE.«lds»]
      have hk : (execBvInstr e₁.ins V₁).kernarg = (execBvInstr e₁.ins V₂).kernarg := by
        have k1 : (execBvInstr e₁.ins V₁).kernarg = V₁.kernarg := hL.kernarg V₁
        have k2 : (execBvInstr e₁.ins V₂).kernarg = V₂.kernarg := hL.kernarg V₂
        rw [k1, k2]
        simp only [V₁, V₂, wgViewWith, hE.kernarg]
      have hstrip := stripHbm_eq_of hpr' hlds hk
      refine ⟨⟨hE.pos, ?_, hE.kernarg, hE.«waves», fun u => ?_⟩, fun a ha => ?_, fun a ha => ?_⟩
      · show (e₁.perform s₁.wg (s₁.wg.waves w)).lds = (e₂.perform s₂.wg (s₂.wg.waves w)).lds
        rw [hP₁, hP₂]; exact hlds
      · show List.Forall₂ OpEqv (updWave s₁.pend w _ u) (updWave s₂.pend w _ u)
        unfold updWave
        split
        · subst u
          refine forall₂_set (hE.pend w) i ⟨hE₂.1, hE₂.2.1, hE₂.2.2.1, ?_⟩
          show some (stripHbm _) = some (stripHbm _)
          rw [hP₁, hP₂, hstrip]
        · exact hE.pend u
      · show (e₂.perform s₂.wg (s₂.wg.waves w)).hbm a = s₂.wg.hbm a
        rw [hP₂]; exact hfrH V₂ rfl a ha
      · show (e₂.perform s₂.wg (s₂.wg.waves w)).hbm a = (e₁.perform s₁.wg (s₁.wg.waves w)).hbm a
        rw [hP₁, hP₂]; exact (hhbmW' a ha).symm
  | retire w i e₁ v₁ hget hres hro =>
      refine ⟨fun _ => False, fun _ h => h.elim, fun _ _ => rfl, ?_⟩
      intro D s₂ hE _ _
      obtain ⟨e₂, hget₂, hE₂⟩ := forall₂_getElem? (hE.pend w) hget
      obtain ⟨v₂, hres₂, hv⟩ : ∃ v₂, e₂.result = some v₂ ∧ stripHbm v₁ = stripHbm v₂ := by
        have := hE₂.2.2.2; rw [hres] at this
        cases h : e₂.result with
        | none => rw [h] at this; cases this
        | some v₂ => rw [h] at this; exact ⟨v₂, rfl, Option.some.inj this⟩
      refine ⟨_, InflightFtStep.retire s₂ w i e₂ v₂ hget₂ hres₂
        (retireOrderOk_forall₂ (hE.pend w) hE₂ hro), ?_, fun _ _ => rfl, fun _ h => h.elim⟩
      refine ⟨hE.pos, hE.«lds», hE.kernarg, ?_, fun u => ?_⟩
      · show updWave s₁.wg.waves w _ = updWave s₂.wg.waves w _
        rw [hE₂.1, retireRegs_strip _ _ hv, hE.«waves»]
      · show List.Forall₂ OpEqv (updWave s₁.pend w _ u) (updWave s₂.pend w _ u)
        unfold updWave
        split
        · subst u; exact forall₂_eraseIdx (hE.pend w) i
        · exact hE.pend u
  | fallThrough w p hp hi =>
      refine ⟨fun _ => False, fun _ h => h.elim, fun _ _ => rfl, ?_⟩
      intro D s₂ hE _ _
      have hp₂ : s₂.pos w = some p := hE.pos ▸ hp
      refine ⟨_, InflightFtStep.fallThrough s₂ w p hp₂ hi, ?_, fun _ _ => rfl, fun _ h => h.elim⟩
      refine ⟨?_, hE.«lds», hE.kernarg, hE.«waves», hE.pend⟩
      show updWave s₁.pos w _ = updWave s₂.pos w _
      rw [hE.pos]
  | «barrier» hall hex =>
      refine ⟨fun _ => False, fun _ h => h.elim, fun _ _ => rfl, ?_⟩
      intro D s₂ hE _ _
      refine ⟨_, InflightFtStep.barrier s₂ (fun w p hp => hall w p (hE.pos ▸ hp))
        (by rw [← hE.pos]; exact hex), ?_, fun _ _ => rfl, fun _ h => h.elim⟩
      refine ⟨?_, hE.«lds», hE.kernarg, hE.«waves», hE.pend⟩
      show (fun w => (s₁.pos w).map _) = (fun w => (s₂.pos w).map _)
      rw [hE.pos]

/-- **Multi-step relational simulation.** An isolated execution whose reads avoid `D` is matched,
step by step, from any locally equivalent state whose HBM agrees outside `D`. -/
theorem inflightFtExec_sim {NW W : Nat} {prog : Cdna3Program} (D : BitVec 64 → Prop)
    {s₁ s₁F : InflightState NW W} (hex : InflightFtExec prog s₁ s₁F) :
    (∀ s, InflightFtExec prog s₁ s → ∀ w e, e ∈ s.pend w → e.result = none →
      ∀ a, (e.fp (s.wg.waves w)).hbmR a → ¬ D a) →
    ∀ s₂ : InflightState NW W, LocEqv s₁ s₂ → (∀ a, ¬ D a → s₁.wg.hbm a = s₂.wg.hbm a) →
    ∃ s₂F, InflightFtExec prog s₂ s₂F ∧ LocEqv s₁F s₂F ∧
      (∀ a, ¬ D a → s₁F.wg.hbm a = s₂F.wg.hbm a) := by
  induction hex with
  | refl s => exact fun _ s₂ hE hAg => ⟨s₂, .refl _, hE, hAg⟩
  | @step sA sB sC hst _ ih =>
      intro hRd s₂ hE hAg
      obtain ⟨X, _, hfr₁, hsim⟩ := inflightFtStep_writeSet hst
      obtain ⟨s₂', hst₂, hE', hfr₂, hX⟩ := hsim D s₂ hE hAg (hRd sA (.refl _))
      have hAg' : ∀ a, ¬ D a → sB.wg.hbm a = s₂'.wg.hbm a := by
        intro a ha
        by_cases hx : X a
        · exact (hX a hx).symm
        · rw [hfr₁ a hx, hfr₂ a hx]; exact hAg a ha
      obtain ⟨s₂F, hex₂, hEF, hAgF⟩ :=
        ih (fun s hs => hRd s (.step hst hs)) s₂' hE' hAg'
      exact ⟨s₂F, .step hst₂ hex₂, hEF, hAgF⟩

-- ===========================================================================
-- 4. The grid: projection of concurrent executions
-- ===========================================================================

/-- The in-flight start state of a workgroup launched in `st₀`. -/
def inflightInit {NW W : Nat} (st₀ : BvWorkgroupState NW W) : InflightState NW W :=
  ⟨st₀, fun _ => some (0, 0), fun _ => []⟩

/-- Grid start state: workgroup `g` launched in `launch g hbm₀`, sharing `hbm₀`. -/
def gridInit {N NW W : Nat} (launch : Fin N → (BitVec 64 → BitVec 32) → BvWorkgroupState NW W)
    (hbm₀ : BitVec 64 → BitVec 32) : InflightGridState N NW W :=
  ⟨hbm₀, fun g => WgLocalState.ofInflight (inflightInit (launch g hbm₀))⟩

/-- Relation between a grid state and per-workgroup isolated states: local equivalence, and HBM
agreement outside `O`. -/
structure GridRel {N NW W : Nat} (O : BitVec 64 → Prop) (gs : InflightGridState N NW W)
    (iso : Fin N → InflightState NW W) : Prop where
  loc : ∀ g, LocEqv ((gs.wgs g).toInflight gs.hbm) (iso g)
  agree : ∀ g a, ¬ O a → gs.hbm a = (iso g).wg.hbm a

section GridProof

variable {N NW W : Nat} {prog : Cdna3Program}
  {launch : Fin N → (BitVec 64 → BitVec 32) → BvWorkgroupState NW W}
  {hbm₀ : BitVec 64 → BitVec 32} {O : BitVec 64 → Prop}

/-- One concurrent step of workgroup `gAct`, projected: the isolated replay, the step's write
set (inside `O`), and the new relation. -/
theorem grid_project_step
    (hConf : ∀ g s, InflightFtExec prog (inflightInit (launch g hbm₀)) s → FpConfined O s)
    {gs : InflightGridState N NW W} {gAct : Fin N} {s' : InflightState NW W}
    (hft : InflightFtStep prog ((gs.wgs gAct).toInflight gs.hbm) s')
    {iso : Fin N → InflightState NW W} (hR : GridRel O gs iso)
    (hReach : ∀ g, InflightFtExec prog (inflightInit (launch g hbm₀)) (iso g)) :
    ∃ (X : BitVec 64 → Prop) (t' : InflightState NW W),
      InflightFtStep prog (iso gAct) t' ∧ LocEqv s' t' ∧
      (∀ a, X a → O a) ∧
      (∀ a, ¬ X a → s'.wg.hbm a = gs.hbm a) ∧
      (∀ a, ¬ X a → t'.wg.hbm a = (iso gAct).wg.hbm a) ∧
      (∀ a, X a → t'.wg.hbm a = s'.wg.hbm a) ∧
      (∀ (D : BitVec 64 → Prop) (s₂ : InflightState NW W),
        LocEqv ((gs.wgs gAct).toInflight gs.hbm) s₂ →
        (∀ a, ¬ D a → gs.hbm a = s₂.wg.hbm a) → (∀ a, D a → O a) →
        ∃ s₂', InflightFtStep prog s₂ s₂' ∧ LocEqv s' s₂' ∧
          (∀ a, ¬ X a → s₂'.wg.hbm a = s₂.wg.hbm a) ∧
          (∀ a, X a → s₂'.wg.hbm a = s'.wg.hbm a)) := by
  set s₁ := (gs.wgs gAct).toInflight gs.hbm with hs₁
  have hC₁ : FpConfined O s₁ := (hConf gAct _ (hReach gAct)).of_locEqv (hR.loc gAct)
  obtain ⟨X, hXw, hfr₁, hsim⟩ := inflightFtStep_writeSet hft
  have hXO : ∀ a, X a → O a := by
    intro a ha
    obtain ⟨w, e, he, hres, hw⟩ := hXw a ha
    exact (hC₁ w e he hres).2 a hw
  have hRdO : ∀ (D : BitVec 64 → Prop), (∀ a, D a → O a) →
      ∀ w e, e ∈ s₁.pend w → e.result = none → ∀ a, (e.fp (s₁.wg.waves w)).hbmR a → ¬ D a :=
    fun D hD w e he hres a ha hd => (hC₁ w e he hres).1 a ha (hD a hd)
  obtain ⟨t', hst, hE', hfr₂, hX⟩ := hsim O (iso gAct) (hR.loc gAct)
    (fun a ha => hR.agree gAct a ha) (hRdO O (fun _ h => h))
  exact ⟨X, t', hst, hE', hXO, hfr₁, hfr₂, hX,
    fun D s₂ hE hAg hD => hsim D s₂ hE hAg (hRdO D hD)⟩

/-- **Projection.** A concurrent grid execution is replayed by isolated executions of every
workgroup, preserving `GridRel`. -/
theorem grid_project
    (hConf : ∀ g s, InflightFtExec prog (inflightInit (launch g hbm₀)) s → FpConfined O s)
    {gs gs' : InflightGridState N NW W} (hex : InflightGridExec prog gs gs') :
    ∀ iso : Fin N → InflightState NW W, GridRel O gs iso →
      (∀ g, InflightFtExec prog (inflightInit (launch g hbm₀)) (iso g)) →
      ∃ iso', GridRel O gs' iso' ∧
        (∀ g, InflightFtExec prog (inflightInit (launch g hbm₀)) (iso' g)) ∧
        ∀ g, InflightFtExec prog (iso g) (iso' g) := by
  induction hex with
  | refl gs => exact fun iso hR hReach => ⟨iso, hR, hReach, fun _ => .refl _⟩
  | @step gs₁ gs₂ gs₃ hStep _ ih =>
      intro iso hR hReach
      cases hStep with
      | wgStep gAct s' hft =>
          obtain ⟨X, t', hst, hE', hXO, hfr₁, hfr₂, _, _⟩ :=
            grid_project_step hConf hft hR hReach
          let iso₂ : Fin N → InflightState NW W := Function.update iso gAct t'
          have hR₂ : GridRel O ⟨s'.wg.hbm, fun g' => if g' == gAct then WgLocalState.ofInflight s'
              else gs₁.wgs g'⟩ iso₂ := by
            refine ⟨fun g => ?_, fun g a ha => ?_⟩
            · by_cases hg : g = gAct
              · subst hg
                simp only [beq_self_eq_true, ↓reduceIte, iso₂, Function.update_self]
                rw [ofInflight_toInflight]; exact hE'
              · have hb : (g == gAct) = false := by simpa using hg
                simp only [hb, Bool.false_eq_true, ↓reduceIte, iso₂,
                  Function.update_of_ne hg]
                exact (hR.loc g).toInflight_hbm
            · have hx : ¬ X a := fun hx => ha (hXO a hx)
              show s'.wg.hbm a = (iso₂ g).wg.hbm a
              by_cases hg : g = gAct
              · subst hg
                simp only [iso₂, Function.update_self]
                rw [hfr₁ a hx, hfr₂ a hx]; exact hR.agree g a ha
              · simp only [iso₂, Function.update_of_ne hg]
                rw [hfr₁ a hx]; exact hR.agree g a ha
          have hReach₂ : ∀ g, InflightFtExec prog (inflightInit (launch g hbm₀)) (iso₂ g) := by
            intro g
            by_cases hg : g = gAct
            · subst hg; simp only [iso₂, Function.update_self]
              exact (hReach g).gridSnoc hst
            · simp only [iso₂, Function.update_of_ne hg]; exact hReach g
          obtain ⟨iso', hR', hReach', hex'⟩ := ih iso₂ hR₂ hReach₂
          refine ⟨iso', hR', hReach', fun g => ?_⟩
          by_cases hg : g = gAct
          · subst hg
            have := hex' g
            simp only [iso₂, Function.update_self] at this
            exact .step hst this
          · have := hex' g
            simp only [iso₂, Function.update_of_ne hg] at this
            exact this

/-- Final states of a complete grid execution: every workgroup halted with empty queues. -/
def GridComplete {N NW W : Nat} (gs : InflightGridState N NW W) : Prop :=
  ∀ g w, (gs.wgs g).pos w = none ∧ (gs.wgs g).pend w = []

omit [HwFp] in
theorem GridRel.complete {gs : InflightGridState N NW W} {iso : Fin N → InflightState NW W}
    (hR : GridRel O gs iso) (hC : GridComplete gs) (g : Fin N) :
    iso g = ⟨(iso g).wg, fun _ => none, fun _ => []⟩ := by
  have hloc := hR.loc g
  have hpos : (gs.wgs g).pos = fun _ => none := funext fun w => (hC g w).1
  have hpend : (gs.wgs g).pend = fun _ => [] := funext fun w => (hC g w).2
  have : (gs.wgs g).toInflight gs.hbm =
      ⟨((gs.wgs g).toInflight gs.hbm).wg, fun _ => none, fun _ => []⟩ := by
    unfold WgLocalState.toInflight; rw [hpos, hpend]
  rw [this] at hloc
  exact hloc.final_eq

end GridProof

-- ===========================================================================
-- 5. Main theorem
-- ===========================================================================

omit [HwFp] in
theorem bitvec_ne_add_one (x : BitVec 32) : x ≠ x + 1 := by
  intro h
  bv_omega

/-- **Concurrent-grid soundness from reachable-state footprint confinement.**

Hypotheses (all about the isolated behaviour of one workgroup):
* `hLhbm`, `hLind`: the launch state of workgroup `g` depends on the initial HBM only through its
  `hbm` field;
* `hConf`: every state workgroup `g` reaches **in isolation** from its launch state on `hbm₀`
  is `FpConfined O` (reads outside `O`, writes inside `O`);
* `hFunc`: every complete isolated run of workgroup `g` from its launch state on `hbm₀` ends in
  an HBM satisfying the per-workgroup postcondition `Post g`;
* `hFrame`: for every initial HBM `h` agreeing with `hbm₀` outside `O`, every complete isolated
  run of workgroup `g` leaves every address outside `tile g` at its value in `h`;
* `hPostLocal`: `Post g` only looks at `tile g`;
* `hDisj`: the tiles are pairwise disjoint.

Conclusion: every complete concurrent execution of the whole grid from `gridInit launch hbm₀`
(any interleaving) ends in an HBM satisfying every `Post g` and equal to `hbm₀` outside all
tiles. -/
theorem inflightGrid_sound_of_confined {N NW W : Nat} (prog : Cdna3Program)
    (launch : Fin N → (BitVec 64 → BitVec 32) → BvWorkgroupState NW W)
    (hLhbm : ∀ g h, (launch g h).hbm = h)
    (hLind : ∀ g h h', { launch g h with hbm := h' } = launch g h')
    (hbm₀ : BitVec 64 → BitVec 32) (O : BitVec 64 → Prop)
    (tile : Fin N → BitVec 64 → Prop) (Post : Fin N → (BitVec 64 → BitVec 32) → Prop)
    (hPostLocal : ∀ g (h h' : BitVec 64 → BitVec 32), (∀ a, tile g a → h a = h' a) →
      Post g h → Post g h')
    (hDisj : ∀ g₁ g₂ a, g₁ ≠ g₂ → tile g₁ a → ¬ tile g₂ a)
    (hConf : ∀ g s, InflightFtExec prog (inflightInit (launch g hbm₀)) s → FpConfined O s)
    (hFunc : ∀ g stF, InflightFtRun prog (launch g hbm₀) stF → Post g stF.hbm)
    (hFrame : ∀ g (h : BitVec 64 → BitVec 32), (∀ a, ¬ O a → h a = hbm₀ a) →
      ∀ stF, InflightFtRun prog (launch g h) stF → ∀ a, ¬ tile g a → stF.hbm a = h a)
    {gsF : InflightGridState N NW W} (hComplete : GridComplete gsF)
    (hExec : InflightGridExec prog (gridInit launch hbm₀) gsF) :
    (∀ g, Post g gsF.hbm) ∧ (∀ a, (∀ g, ¬ tile g a) → gsF.hbm a = hbm₀ a) := by
  -- invariant over the concurrent execution
  have main : ∀ {gs₁ gs₃ : InflightGridState N NW W}, InflightGridExec prog gs₁ gs₃ →
      GridComplete gs₃ → ∀ iso : Fin N → InflightState NW W, GridRel O gs₁ iso →
      (∀ g, InflightFtExec prog (inflightInit (launch g hbm₀)) (iso g)) →
      (∀ g a, tile g a → gs₁.hbm a = (iso g).wg.hbm a) →
      (∀ a, (∀ g, ¬ tile g a) → gs₁.hbm a = hbm₀ a) →
      (∀ g, Post g gs₃.hbm) ∧ (∀ a, (∀ g, ¬ tile g a) → gs₃.hbm a = hbm₀ a) := by
    intro gs₁ gs₃ hex
    induction hex with
    | refl gs =>
        intro hC iso hR hReach hTile hOut
        refine ⟨fun g => ?_, hOut⟩
        have hiso := hR.complete hC g
        have hRun : InflightFtRun prog (launch g hbm₀) (iso g).wg := by
          have := hReach g; rw [hiso] at this; exact this
        exact hPostLocal g _ _ (fun a ha => (hTile g a ha).symm) (hFunc g _ hRun)
    | @step gs₁ gs₂ gs₃ hStep hTail ih =>
        intro hC iso hR hReach hTile hOut
        cases hStep with
        | wgStep gAct s' hft =>
            obtain ⟨X, t', hst, hE', hXO, hfr₁, hfr₂, hX, hsimD⟩ :=
              grid_project_step hConf hft hR hReach
            let iso₂ : Fin N → InflightState NW W := Function.update iso gAct t'
            let gs₂ : InflightGridState N NW W := ⟨s'.wg.hbm, fun g' =>
              if g' == gAct then WgLocalState.ofInflight s' else gs₁.wgs g'⟩
            have hR₂ : GridRel O gs₂ iso₂ := by
              refine ⟨fun g => ?_, fun g a ha => ?_⟩
              · by_cases hg : g = gAct
                · subst hg
                  simp only [gs₂, beq_self_eq_true, ↓reduceIte, iso₂, Function.update_self]
                  rw [ofInflight_toInflight]; exact hE'
                · have hb : (g == gAct) = false := by simpa using hg
                  simp only [gs₂, hb, Bool.false_eq_true, ↓reduceIte, iso₂,
                    Function.update_of_ne hg]
                  exact (hR.loc g).toInflight_hbm
              · have hx : ¬ X a := fun hx => ha (hXO a hx)
                show s'.wg.hbm a = (iso₂ g).wg.hbm a
                by_cases hg : g = gAct
                · subst hg
                  simp only [iso₂, Function.update_self]
                  rw [hfr₁ a hx, hfr₂ a hx]; exact hR.agree g a ha
                · simp only [iso₂, Function.update_of_ne hg]
                  rw [hfr₁ a hx]; exact hR.agree g a ha
            have hReach₂ : ∀ g, InflightFtExec prog (inflightInit (launch g hbm₀)) (iso₂ g) := by
              intro g
              by_cases hg : g = gAct
              · subst hg; simp only [iso₂, Function.update_self]
                exact (hReach g).gridSnoc hst
              · simp only [iso₂, Function.update_of_ne hg]; exact hReach g
            -- the isolated replay of `gAct` completes
            obtain ⟨isoF, hRF, hReachF, hexF⟩ := grid_project hConf hTail iso₂ hR₂ hReach₂
            have hisoF := hRF.complete hC gAct
            have hexT : InflightFtExec prog t' (isoF gAct) := by
              have := hexF gAct; simp only [iso₂, Function.update_self] at this; exact this
            have hRunF : InflightFtRun prog (launch gAct hbm₀) (isoF gAct).wg := by
              have := hReachF gAct; rw [hisoF] at this; exact this
            -- no stray writes: the write set lies in `gAct`'s tile
            have hXtile : ∀ b, X b → tile gAct b := by
              intro b hb
              by_contra hnt
              have hOb : O b := hXO b hb
              let h' : BitVec 64 → BitVec 32 := Function.update hbm₀ b (hbm₀ b + 1)
              have hadm : ∀ a, ¬ O a → h' a = hbm₀ a := by
                intro a ha
                have : a ≠ b := fun h => ha (h ▸ hOb)
                simp [h', Function.update_of_ne this]
              -- twin prefix
              have hInitE : LocEqv (inflightInit (launch gAct hbm₀)) (inflightInit (launch gAct h')) := by
                refine ⟨rfl, ?_, ?_, ?_, fun _ => .nil⟩ <;>
                  simp only [inflightInit, ← hLind gAct hbm₀ h']
              have hInitA : ∀ a, ¬ (a = b) → (inflightInit (launch gAct hbm₀)).wg.hbm a =
                  (inflightInit (launch gAct h')).wg.hbm a := by
                intro a ha
                simp only [inflightInit, hLhbm, h', Function.update_of_ne ha]
              obtain ⟨t, hext, hEt, hAgt⟩ := inflightFtExec_sim (fun a => a = b) (hReach gAct)
                (fun s hs w e he hres a ha hab =>
                  (hConf gAct s hs w e he hres).1 a ha (hab ▸ hOb))
                _ hInitE hInitA
              -- twin step, from the concurrent state
              obtain ⟨t₂', hst₂, hE₂', hfrT, hXT⟩ := hsimD O t ((hR.loc gAct).trans hEt)
                (fun a ha => by
                  rw [hR.agree gAct a ha]
                  exact hAgt a (fun hab => ha (hab ▸ hOb)))
                (fun _ h => h)
              -- full agreement of the twin with the replay after the step
              have hfull : ∀ a, t'.wg.hbm a = t₂'.wg.hbm a := by
                intro a
                by_cases hxa : X a
                · rw [hX a hxa, hXT a hxa]
                · rw [hfr₂ a hxa, hfrT a hxa]
                  exact hAgt a (fun hab => hxa (hab ▸ hb))
              obtain ⟨tF, hexTF, hETF, hAgTF⟩ := inflightFtExec_sim (fun _ => False) hexT
                (fun _ _ _ _ _ _ _ _ h => h) t₂' (hE'.symm.trans hE₂') (fun a _ => hfull a)
              have htF := (hETF.symm.trans (LocEqv.refl _)).symm
              have hcF : LocEqv ⟨(isoF gAct).wg, fun _ => none, fun _ => []⟩ tF := by
                rw [← hisoF]; exact hETF
              have htFeq := hcF.final_eq
              have hRunT : InflightFtRun prog (launch gAct h') tF.wg := by
                have := (hext.gridSnoc hst₂).gridTrans hexTF
                rw [htFeq] at this; exact this
              have e1 := hFrame gAct hbm₀ (fun _ _ => rfl) _ hRunF b hnt
              have e2 := hFrame gAct h' hadm _ hRunT b hnt
              have e3 := hAgTF b (fun h => h)
              simp only [h', Function.update_self] at e2
              exact bitvec_ne_add_one (hbm₀ b) (e1.symm.trans (e3.trans e2))
            -- the invariant is preserved
            refine ih hC iso₂ hR₂ hReach₂ (fun g a ha => ?_) (fun a ha => ?_)
            · show s'.wg.hbm a = (iso₂ g).wg.hbm a
              by_cases hg : g = gAct
              · subst hg
                simp only [iso₂, Function.update_self]
                by_cases hxa : X a
                · exact (hX a hxa).symm
                · rw [hfr₁ a hxa, hfr₂ a hxa]; exact hTile g a ha
              · simp only [iso₂, Function.update_of_ne hg]
                have hxa : ¬ X a := fun hxa => hDisj gAct g a (Ne.symm hg) (hXtile a hxa) ha
                rw [hfr₁ a hxa]; exact hTile g a ha
            · show s'.wg.hbm a = hbm₀ a
              have hxa : ¬ X a := fun hxa => ha gAct (hXtile a hxa)
              rw [hfr₁ a hxa]; exact hOut a ha
  refine main hExec hComplete (fun g => inflightInit (launch g hbm₀)) ⟨fun g => ?_, fun g a _ => ?_⟩
    (fun g => .refl _) (fun g a _ => ?_) (fun a _ => rfl)
  · show LocEqv ((WgLocalState.ofInflight (inflightInit (launch g hbm₀))).toInflight hbm₀) _
    have := ofInflight_toInflight (inflightInit (launch g hbm₀))
    simp only [inflightInit, hLhbm] at this
    simp only [inflightInit]; rw [this]; exact LocEqv.refl _
  · show hbm₀ a = (launch g hbm₀).hbm a; rw [hLhbm]
  · show hbm₀ a = (launch g hbm₀).hbm a; rw [hLhbm]

/-- `inflightGrid_sound_of_confined` with explicit expected values on each tile. -/
theorem inflightGrid_sound_of_confined_val {N NW W : Nat} (prog : Cdna3Program)
    (launch : Fin N → (BitVec 64 → BitVec 32) → BvWorkgroupState NW W)
    (hLhbm : ∀ g h, (launch g h).hbm = h)
    (hLind : ∀ g h h', { launch g h with hbm := h' } = launch g h')
    (hbm₀ : BitVec 64 → BitVec 32) (O : BitVec 64 → Prop)
    (tile : Fin N → BitVec 64 → Prop) (val : Fin N → BitVec 64 → BitVec 32)
    (hDisj : ∀ g₁ g₂ a, g₁ ≠ g₂ → tile g₁ a → ¬ tile g₂ a)
    (hConf : ∀ g s, InflightFtExec prog (inflightInit (launch g hbm₀)) s → FpConfined O s)
    (hFunc : ∀ g (h : BitVec 64 → BitVec 32), (∀ a, ¬ O a → h a = hbm₀ a) →
      ∀ stF, InflightFtRun prog (launch g h) stF →
        (∀ a, tile g a → stF.hbm a = val g a) ∧ (∀ a, ¬ tile g a → stF.hbm a = h a))
    {gsF : InflightGridState N NW W} (hComplete : GridComplete gsF)
    (hExec : InflightGridExec prog (gridInit launch hbm₀) gsF) :
    (∀ g a, tile g a → gsF.hbm a = val g a) ∧ (∀ a, (∀ g, ¬ tile g a) → gsF.hbm a = hbm₀ a) :=
  inflightGrid_sound_of_confined prog launch hLhbm hLind hbm₀ O tile
    (fun g h => ∀ a, tile g a → h a = val g a)
    (fun g h h' hag hP a ha => (hag a ha).symm.trans (hP a ha)) hDisj hConf
    (fun g stF hRun => (hFunc g hbm₀ (fun _ _ => rfl) stF hRun).1)
    (fun g h hadm stF hRun => (hFunc g h hadm stF hRun).2) hComplete hExec

end OpLean.Grid
