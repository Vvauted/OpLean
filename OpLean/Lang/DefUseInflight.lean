/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.DefUseCfg
public import OpLean.Lang.InflightGroup

/-!
# Relational `DefUse` Simulation on `InflightRun` (`OpLean.Lang.DefUseInflight`)

Extends `DefUseCfg` (`cfgAsyncRun_defTransfer`) to the full out-of-order asynchronous memory queue
semantics `InflightStep` / `InflightRun`:

1. **`PendEntryRel`**: Pairs each pending memory operation `(e₁, e₂)` across two runs with identical
   `ins` and `queue`, agreeing `issueRegs` on `instrReadRegs`, agreeing live registers for
   perform-time register readers (`ds_write`), and `WrittenAgree` on performed results.
2. **`InflightDefRel`**: Maintains `WaveInvU prog s₁ w` (reusing `InflightGroup.step_waveInvU` under
   `CfgSafe` + `progInflightWf`), shared `pos`/`hbm`/`lds`/`kernarg`, `Forall₂ PendEntryRel` on
   pending queues, and `DefAgree ((defsAt prog cert p).diff (pendDefWrites (s₁.pend w)))` on active
   waves.
3. **`inflightRun_defTransfer`**: Transfers any complete `InflightRun prog st₁ stF₁` across
   `InitAgree abi st₁ st₂` to `∃ stF₂, InflightRun prog st₂ stF₂ ∧ stF₁.hbm = stF₂.hbm ∧ stF₁.lds = stF₂.lds`.
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Bitwise Characterization of `DefSet.le` & `DefSet.ofCodes`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
theorem DefSet.le_of_testBit {A B : DefSet}
    (hv : ∀ r, A.v.testBit r = true → B.v.testBit r = true)
    (ha : ∀ r, A.a.testBit r = true → B.a.testBit r = true)
    (hs : ∀ s, A.s.testBit s = true → B.s.testBit s = true)
    (hc : A.scc = true → B.scc = true) :
    A.le B = true := by
  have eqOr : ∀ {x y : Nat}, (∀ i, x.testBit i = true → y.testBit i = true) → (x ||| y) = y := by
    intro x y h
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_or]
    cases hx : x.testBit i
    · simp
    · simp [h i hx]
  simp only [DefSet.le, Bool.and_eq_true, beq_iff_eq]
  refine ⟨⟨⟨eqOr hv, eqOr ha⟩, eqOr hs⟩, ?_⟩
  cases hAs : A.scc
  · rfl
  · simp [hc hAs]

omit [OpLean.Lang.HwFp] in
private theorem foldl_addCode_inv :
    ∀ (codes : List Nat) (D : DefSet),
      (∀ r, (codes.foldl DefSet.addCode D).v.testBit r = true →
        D.v.testBit r = true ∨ (r < sbAgprOffset ∧ r ∈ codes)) ∧
      (∀ r, (codes.foldl DefSet.addCode D).a.testBit r = true →
        D.a.testBit r = true ∨ (r < sbAgprOffset ∧ sbAgprOffset + r ∈ codes)) ∧
      (∀ s, (codes.foldl DefSet.addCode D).s.testBit s = true →
        D.s.testBit s = true ∨ sbSgprOffset + s ∈ codes) ∧
      (codes.foldl DefSet.addCode D).scc = D.scc
  | [], D => ⟨fun _ h => Or.inl h, fun _ h => Or.inl h, fun _ h => Or.inl h, rfl⟩
  | c :: rest, D => by
      obtain ⟨ihV, ihA, ihS, ihC⟩ := foldl_addCode_inv rest (D.addCode c)
      refine ⟨fun r hr => ?_, fun r hr => ?_, fun s hs => ?_, ?_⟩
      · rcases ihV r hr with h0 | ⟨hlt, hm⟩
        · unfold DefSet.addCode at h0
          by_cases h1 : c < sbAgprOffset
          · simp only [h1, ↓reduceIte, Nat.testBit_or, nat_testBit_one_shiftLeft,
              Bool.or_eq_true, decide_eq_true_eq] at h0
            rcases h0 with hd | rfl
            · exact Or.inl hd
            · exact Or.inr ⟨h1, List.mem_cons_self⟩
          · by_cases h2 : c < sbSgprOffset <;> simp only [h1, h2, ↓reduceIte] at h0 <;> exact Or.inl h0
        · exact Or.inr ⟨hlt, List.mem_cons_of_mem c hm⟩
      · rcases ihA r hr with h0 | ⟨hlt, hm⟩
        · unfold DefSet.addCode at h0
          by_cases h1 : c < sbAgprOffset
          · simp only [h1, ↓reduceIte] at h0; exact Or.inl h0
          · by_cases h2 : c < sbSgprOffset
            · simp only [h1, h2, ↓reduceIte, Nat.testBit_or, nat_testBit_one_shiftLeft,
                Bool.or_eq_true, decide_eq_true_eq] at h0
              rcases h0 with hd | rfl
              · exact Or.inl hd
              · exact Or.inr ⟨by omega, by rw [show sbAgprOffset + (c - sbAgprOffset) = c by omega]; exact List.mem_cons_self⟩
            · simp only [h1, h2, ↓reduceIte] at h0; exact Or.inl h0
        · exact Or.inr ⟨hlt, List.mem_cons_of_mem c hm⟩
      · rcases ihS s hs with h0 | hm
        · unfold DefSet.addCode at h0
          by_cases h1 : c < sbAgprOffset
          · simp only [h1, ↓reduceIte] at h0; exact Or.inl h0
          · by_cases h2 : c < sbSgprOffset
            · simp only [h1, h2, ↓reduceIte] at h0; exact Or.inl h0
            · simp only [h1, h2, ↓reduceIte, Nat.testBit_or, nat_testBit_one_shiftLeft,
                Bool.or_eq_true, decide_eq_true_eq] at h0
              rcases h0 with hd | rfl
              · exact Or.inl hd
              · exact Or.inr (by rw [show sbSgprOffset + (c - sbSgprOffset) = c by omega]; exact List.mem_cons_self)
        · exact Or.inr (List.mem_cons_of_mem c hm)
      · simp only [List.foldl_cons]
        rw [ihC]
        unfold DefSet.addCode
        split <;> first | rfl | (split <;> rfl)

omit [OpLean.Lang.HwFp] in
theorem ofCodes_testBit_mem (codes : List Nat) :
    (∀ r, (DefSet.ofCodes codes).v.testBit r = true → r < sbAgprOffset ∧ r ∈ codes) ∧
    (∀ r, (DefSet.ofCodes codes).a.testBit r = true → r < sbAgprOffset ∧ sbAgprOffset + r ∈ codes) ∧
    (∀ s, (DefSet.ofCodes codes).s.testBit s = true → sbSgprOffset + s ∈ codes) := by
  obtain ⟨hv, ha, hs, _⟩ := foldl_addCode_inv codes DefSet.empty
  exact ⟨fun r hr => (hv r hr).resolve_left (by simp [DefSet.empty]),
    fun r hr => (ha r hr).resolve_left (by simp [DefSet.empty]),
    fun s hs' => (hs s hs').resolve_left (by simp [DefSet.empty])⟩

-- ===========================================================================
-- 2. Pending Write Mask (`pendDefWrites`) & Boolean Set-Difference Lemmas
-- ===========================================================================

/-- Union of `instrDefWrites e.ins` across all pending entries `e ∈ pend`. -/
def pendDefWrites {W : Nat} (pend : List (InflightOp W)) : DefSet :=
  pend.foldr (fun e acc => (instrDefWrites e.ins).union acc) DefSet.empty

omit [OpLean.Lang.HwFp] in
@[simp] theorem pendDefWrites_nil {W : Nat} :
    pendDefWrites ([] : List (InflightOp W)) = DefSet.empty := rfl

omit [OpLean.Lang.HwFp] in
theorem pendDefWrites_v_any {W : Nat} (pend : List (InflightOp W)) (r : Nat) :
    (pendDefWrites pend).v.testBit r = pend.any (fun e => instrWritesVgpr e.ins r) := by
  induction pend with
  | nil => simp [pendDefWrites, DefSet.empty]
  | cons e rest ih =>
      simp [pendDefWrites, List.foldr_cons, DefSet.union, Nat.testBit_or, instrDefWrites_v_testBit, ← ih]

omit [OpLean.Lang.HwFp] in
theorem pendDefWrites_a_any {W : Nat} (pend : List (InflightOp W)) (r : Nat) :
    (pendDefWrites pend).a.testBit r = pend.any (fun e => instrWritesAgpr e.ins r) := by
  induction pend with
  | nil => simp [pendDefWrites, DefSet.empty]
  | cons e rest ih =>
      simp [pendDefWrites, List.foldr_cons, DefSet.union, Nat.testBit_or, instrDefWrites_a_testBit, ← ih]

omit [OpLean.Lang.HwFp] in
theorem pendDefWrites_s_any {W : Nat} (pend : List (InflightOp W)) (s : Nat) :
    (pendDefWrites pend).s.testBit s = pend.any (fun e => instrWritesSgpr e.ins s) := by
  induction pend with
  | nil => simp [pendDefWrites, DefSet.empty]
  | cons e rest ih =>
      simp [pendDefWrites, List.foldr_cons, DefSet.union, Nat.testBit_or, instrDefWrites_s_testBit, ← ih]

omit [OpLean.Lang.HwFp] in
theorem pendDefWrites_scc_false {W : Nat} {arch : String} (pend : List (InflightOp W))
    (hok : ∀ e ∈ pend, EntryOk arch e) :
    (pendDefWrites pend).scc = false := by
  induction pend with
  | nil => rfl
  | cons e rest ih =>
      have he := hok e List.mem_cons_self
      have hscc : instrWritesScc e.ins = false := instrWritesScc_eq_false_of_hwQueue he.queue
      have ih' := ih (fun x hx => hok x (List.mem_cons_of_mem e hx))
      simpa [pendDefWrites, List.foldr_cons, DefSet.union, instrDefWrites_scc, hscc] using ih'

omit [OpLean.Lang.HwFp] in
theorem instrDefReads_le_diff_pend {W : Nat} {arch : String} {ins : Cdna3Instr}
    {D : DefSet} {pend : List (InflightOp W)}
    (hok : ∀ e ∈ pend, EntryOk arch e)
    (hdisj : ∀ e ∈ pend, RegDisj (instrWriteRegs arch e.ins) (instrReadRegs arch ins))
    (hle : (instrDefReads arch ins).le D = true) :
    (instrDefReads arch ins).le (D.diff (pendDefWrites pend)) = true := by
  obtain ⟨hV, hA, hS⟩ := ofCodes_testBit_mem (instrReadRegs arch ins)
  apply DefSet.le_of_testBit
  · intro r hr
    have hDr : D.v.testBit r = true := DefSet.le_v hle hr
    obtain ⟨_, hmemR⟩ := hV r hr
    simp only [DefSet.diff, nat_testBit_diff, hDr, Bool.true_and, Bool.not_eq_true',
      pendDefWrites_v_any]
    apply List.any_eq_false.2
    intro e he
    cases hw : instrWritesVgpr e.ins r
    · simp
    · exact absurd hmemR (hdisj e he r (instrWritesVgpr_mem (hok e he).wf hw).2)
  · intro r hr
    have hDr : D.a.testBit r = true := DefSet.le_a hle hr
    obtain ⟨_, hmemR⟩ := hA r hr
    simp only [DefSet.diff, nat_testBit_diff, hDr, Bool.true_and, Bool.not_eq_true',
      pendDefWrites_a_any]
    apply List.any_eq_false.2
    intro e he
    cases hw : instrWritesAgpr e.ins r
    · simp
    · exact absurd hmemR (hdisj e he (sbAgprOffset + r) (instrWritesAgpr_mem (hok e he).wf hw).2)
  · intro s hs
    have hDs : D.s.testBit s = true := DefSet.le_s hle hs
    have hmemR := hS s hs
    simp only [DefSet.diff, nat_testBit_diff, hDs, Bool.true_and, Bool.not_eq_true',
      pendDefWrites_s_any]
    apply List.any_eq_false.2
    intro e he
    cases hw : instrWritesSgpr e.ins s
    · simp
    · exact absurd hmemR (hdisj e he (sbSgprOffset + s) (instrWritesSgpr_mem (hok e he).wf hw))
  · intro hc
    have hDc : D.scc = true := DefSet.le_scc hle hc
    simp [DefSet.diff, hDc, pendDefWrites_scc_false pend hok]

omit [OpLean.Lang.HwFp] in
theorem diff_le_diff_union {D' D P Wset : DefSet} (hle : D'.le (D.union Wset) = true) :
    (D'.diff P).le ((D.diff P).union Wset) = true := by
  have blem : ∀ d' d p w : Bool, (d' = true → (d || w) = true) →
      (d' && !p) = true → ((d && !p) || w) = true := by
    intro d' d p w h1 h2
    cases d' <;> cases d <;> cases p <;> cases w <;> simp_all
  apply DefSet.le_of_testBit
  · intro r hr
    simp only [DefSet.diff, DefSet.union, Nat.testBit_or, nat_testBit_diff] at hr ⊢
    exact blem _ _ _ _ (fun h => by simpa [DefSet.union, Nat.testBit_or] using DefSet.le_v hle h) hr
  · intro r hr
    simp only [DefSet.diff, DefSet.union, Nat.testBit_or, nat_testBit_diff] at hr ⊢
    exact blem _ _ _ _ (fun h => by simpa [DefSet.union, Nat.testBit_or] using DefSet.le_a hle h) hr
  · intro s hs
    simp only [DefSet.diff, DefSet.union, Nat.testBit_or, nat_testBit_diff] at hs ⊢
    exact blem _ _ _ _ (fun h => by simpa [DefSet.union, Nat.testBit_or] using DefSet.le_s hle h) hs
  · intro hc
    simp only [DefSet.diff, DefSet.union] at hc ⊢
    exact blem _ _ _ _ (fun h => by simpa [DefSet.union] using DefSet.le_scc hle h) hc

omit [OpLean.Lang.HwFp] in
theorem diff_append_le_diff {W : Nat} {D' D : DefSet} (pend : List (InflightOp W))
    (x : InflightOp W) (hle : D'.le (D.union (instrDefWrites x.ins)) = true) :
    (D'.diff (pendDefWrites (pend ++ [x]))).le (D.diff (pendDefWrites pend)) = true := by
  have blem : ∀ d' d p w : Bool, (d' = true → (d || w) = true) →
      (d' && !(p || w)) = true → (d && !p) = true := by
    intro d' d p w h1 h2
    cases d' <;> cases d <;> cases p <;> cases w <;> simp_all
  have hsc : ∀ (L : List (InflightOp W)),
      (pendDefWrites L).scc = L.any (fun e => instrWritesScc e.ins) := by
    intro L
    induction L with
    | nil => rfl
    | cons e rest ih =>
        simp [pendDefWrites, List.foldr_cons, DefSet.union, instrDefWrites_scc, ← ih]
  apply DefSet.le_of_testBit
  · intro r hr
    simp only [DefSet.diff, nat_testBit_diff, pendDefWrites_v_any, List.any_append,
      List.any_cons, List.any_nil, Bool.or_false] at hr ⊢
    exact blem _ _ _ _ (fun h => by simpa [DefSet.union, Nat.testBit_or] using DefSet.le_v hle h) hr
  · intro r hr
    simp only [DefSet.diff, nat_testBit_diff, pendDefWrites_a_any, List.any_append,
      List.any_cons, List.any_nil, Bool.or_false] at hr ⊢
    exact blem _ _ _ _ (fun h => by simpa [DefSet.union, Nat.testBit_or] using DefSet.le_a hle h) hr
  · intro s hs
    simp only [DefSet.diff, nat_testBit_diff, pendDefWrites_s_any, List.any_append,
      List.any_cons, List.any_nil, Bool.or_false] at hs ⊢
    exact blem _ _ _ _ (fun h => by simpa [DefSet.union, Nat.testBit_or] using DefSet.le_s hle h) hs
  · intro hc
    simp only [DefSet.diff, hsc, List.any_append, List.any_cons, List.any_nil, Bool.or_false] at hc ⊢
    exact blem _ _ _ _ (fun h => by simpa [DefSet.union] using DefSet.le_scc hle h) hc

omit [OpLean.Lang.HwFp] in
theorem pendDefWrites_set_same_ins {W : Nat} (pre post : List (InflightOp W))
    {e e' : InflightOp W} (hins : e'.ins = e.ins) :
    pendDefWrites (pre ++ e' :: post) = pendDefWrites (pre ++ e :: post) := by
  induction pre with
  | nil => simp [pendDefWrites, List.foldr_cons, hins]
  | cons a rest ih =>
      show (instrDefWrites a.ins).union (pendDefWrites (rest ++ e' :: post)) =
        (instrDefWrites a.ins).union (pendDefWrites (rest ++ e :: post))
      rw [ih]

omit [OpLean.Lang.HwFp] in
theorem diff_erase_le_diff_union {W : Nat} (D : DefSet) (pre post : List (InflightOp W))
    (e : InflightOp W) :
    (D.diff (pendDefWrites (pre ++ post))).le
      ((D.diff (pendDefWrites (pre ++ e :: post))).union (instrDefWrites e.ins)) = true := by
  have blem : ∀ d p1 p2 w : Bool,
      (d && !(p1 || p2)) = true → ((d && !(p1 || (w || p2))) || w) = true := by
    intro d p1 p2 w h
    cases d <;> cases p1 <;> cases p2 <;> cases w <;> simp_all
  have hsc : ∀ (L : List (InflightOp W)),
      (pendDefWrites L).scc = L.any (fun x => instrWritesScc x.ins) := by
    intro L
    induction L with
    | nil => rfl
    | cons x rest ih =>
        simp [pendDefWrites, List.foldr_cons, DefSet.union, instrDefWrites_scc, ← ih]
  apply DefSet.le_of_testBit
  · intro r hr
    simp only [DefSet.diff, DefSet.union, Nat.testBit_or, nat_testBit_diff, pendDefWrites_v_any,
      List.any_append, List.any_cons, instrDefWrites_v_testBit] at hr ⊢
    exact blem _ _ _ _ hr
  · intro r hr
    simp only [DefSet.diff, DefSet.union, Nat.testBit_or, nat_testBit_diff, pendDefWrites_a_any,
      List.any_append, List.any_cons, instrDefWrites_a_testBit] at hr ⊢
    exact blem _ _ _ _ hr
  · intro s hs
    simp only [DefSet.diff, DefSet.union, Nat.testBit_or, nat_testBit_diff, pendDefWrites_s_any,
      List.any_append, List.any_cons, instrDefWrites_s_testBit] at hs ⊢
    exact blem _ _ _ _ hs
  · intro hc
    simp only [DefSet.diff, DefSet.union, hsc, List.any_append, List.any_cons,
      instrDefWrites_scc] at hc ⊢
    exact blem _ _ _ _ hc

-- ===========================================================================
-- 3. Per-Entry & Workgroup In-Flight Simulation Relation
-- ===========================================================================

/-- Relational pairing of two pending memory entries `(e₁, e₂)` in wave `w`'s queue. -/
structure PendEntryRel {W : Nat} (arch : String) (e₁ e₂ : InflightOp W) : Prop where
  ins_eq : e₁.ins = e₂.ins
  queue_eq : e₁.queue = e₂.queue
  issue_agree : RegsAgree (instrReadRegs arch e₁.ins) e₁.issueRegs e₂.issueRegs
  res_rel :
    (e₁.result = none ∧ e₂.result = none) ∨
    ∃ v₁ v₂, e₁.result = some v₁ ∧ e₂.result = some v₂ ∧
      (∀ l r, instrWritesVgpr e₁.ins r = true → v₁.vgprs l r = v₂.vgprs l r) ∧
      (∀ l r, instrWritesAgpr e₁.ins r = true → v₁.agprs l r = v₂.agprs l r) ∧
      (∀ s, instrWritesSgpr e₁.ins s = true → v₁.sgprs s = v₂.sgprs s)

/-- Full relational `DefUse` invariant between two `InflightState` configurations. -/
structure InflightDefRel {NW W : Nat} (prog : Cdna3Program) (cert : Array DefSet)
    (s₁ s₂ : InflightState NW W) : Prop where
  wave_inv : ∀ w : Fin NW, WaveInvU prog s₁ w
  pos_eq : s₁.pos = s₂.pos
  hbm_eq : s₁.wg.hbm = s₂.wg.hbm
  lds_eq : s₁.wg.lds = s₂.wg.lds
  kernarg_eq : s₁.wg.kernarg = s₂.wg.kernarg
  pend_rel : ∀ w : Fin NW, List.Forall₂ (PendEntryRel prog.arch) (s₁.pend w) (s₂.pend w)
  lds_write_agree : ∀ (w : Fin NW), ∀ e ∈ s₁.pend w,
    readsRegsAtPerform e.ins = true →
      RegsAgree (instrReadRegs prog.arch e.ins) (s₁.wg.waves w) (s₂.wg.waves w)
  waves_agree : ∀ (w : Fin NW) (p : CfgPos),
    s₁.pos w = some p →
      DefAgree ((defsAt prog cert p).diff (pendDefWrites (s₁.pend w)))
        (s₁.wg.waves w) (s₂.wg.waves w)

-- ===========================================================================
-- 4. Queue Counter, Perform, and Retire Relational Helpers
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
private theorem forall2_queueCount {W : Nat} {arch : String} (q : MemQueue)
    {L₁ L₂ : List (InflightOp W)} (h : List.Forall₂ (PendEntryRel arch) L₁ L₂) :
    queueCount q L₁ = queueCount q L₂ := by
  induction h with
  | nil => rfl
  | @cons e₁ e₂ r₁ r₂ hrel _ ih =>
      simp only [queueCount, List.filter_cons, hrel.queue_eq]
      split <;> simp [queueCount] at ih ⊢ <;> omega

omit [OpLean.Lang.HwFp] in
private theorem forall2_getElem?_left {α β : Type _} {R : α → β → Prop}
    {L₁ : List α} {L₂ : List β} (h : List.Forall₂ R L₁ L₂) :
    ∀ {i : Nat} {x : α}, L₁[i]? = some x → ∃ y, L₂[i]? = some y ∧ R x y := by
  induction h with
  | nil => intro i x hget; simp at hget
  | @cons a b r₁ r₂ hab hrest ih =>
      intro i x hget
      cases i with
      | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hget
          subst hget
          exact ⟨b, rfl, hab⟩
      | succ i' =>
          simp only [List.getElem?_cons_succ] at hget
          exact ih hget

omit [OpLean.Lang.HwFp] in
private theorem forall2_getElem?_right {α β : Type _} {R : α → β → Prop}
    {L₁ : List α} {L₂ : List β} (h : List.Forall₂ R L₁ L₂) :
    ∀ {i : Nat} {y : β}, L₂[i]? = some y → ∃ x, L₁[i]? = some x ∧ R x y := by
  induction h with
  | nil => intro i y hget; simp at hget
  | @cons a b r₁ r₂ hab hrest ih =>
      intro i y hget
      cases i with
      | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hget
          subst hget
          exact ⟨a, rfl, hab⟩
      | succ i' =>
          simp only [List.getElem?_cons_succ] at hget
          exact ih hget

omit [OpLean.Lang.HwFp] in
private theorem forall2_set {α β : Type _} {R : α → β → Prop}
    {L₁ : List α} {L₂ : List β} (h : List.Forall₂ R L₁ L₂) :
    ∀ (i : Nat) {a' : α} {b' : β}, R a' b' →
      List.Forall₂ R (L₁.set i a') (L₂.set i b') := by
  induction h with
  | nil => intro i _ _ _; simp
  | @cons a b r₁ r₂ hab hrest ih =>
      intro i a' b' hr'
      cases i with
      | zero => exact List.Forall₂.cons hr' hrest
      | succ i' => exact List.Forall₂.cons hab (ih i' hr')

omit [OpLean.Lang.HwFp] in
private theorem forall2_append_one {α β : Type _} {R : α → β → Prop}
    {L₁ : List α} {L₂ : List β} (h : List.Forall₂ R L₁ L₂) {a : α} {b : β} (hab : R a b) :
    List.Forall₂ R (L₁ ++ [a]) (L₂ ++ [b]) := by
  induction h with
  | nil => exact List.Forall₂.cons hab List.Forall₂.nil
  | cons h0 _ ih => exact List.Forall₂.cons h0 ih

omit [OpLean.Lang.HwFp] in
private theorem forall2_eraseIdx {α β : Type _} {R : α → β → Prop}
    {L₁ : List α} {L₂ : List β} (h : List.Forall₂ R L₁ L₂) :
    ∀ (i : Nat), List.Forall₂ R (L₁.eraseIdx i) (L₂.eraseIdx i) := by
  induction h with
  | nil => intro _; simp
  | @cons a b r₁ r₂ hab hrest ih =>
      intro i
      cases i with
      | zero => exact hrest
      | succ i' => exact List.Forall₂.cons hab (ih i')

omit [OpLean.Lang.HwFp] in
private theorem pendEntryRel_operandRegs_agree {W : Nat} {arch : String}
    {e₁ e₂ : InflightOp W} (hrel : PendEntryRel arch e₁ e₂)
    {c₁ c₂ : BvWavePriv W}
    (hcur : readsRegsAtPerform e₁.ins = true → RegsAgree (instrReadRegs arch e₁.ins) c₁ c₂) :
    RegsAgree (instrReadRegs arch e₁.ins) (e₁.operandRegs c₁) (e₂.operandRegs c₂) := by
  unfold InflightOp.operandRegs
  rw [← hrel.ins_eq]
  split
  · next hr => exact hcur hr
  · exact hrel.issue_agree

private theorem pendEntryRel_perform {NW W : Nat} {arch : String}
    {e₁ e₂ : InflightOp W} (he₁ : EntryOk arch e₁) (hrel : PendEntryRel arch e₁ e₂)
    {Y₁ Y₂ : BvWorkgroupState NW W} {c₁ c₂ : BvWavePriv W}
    (hH : Y₁.hbm = Y₂.hbm) (hL : Y₁.lds = Y₂.lds) (hK : Y₁.kernarg = Y₂.kernarg)
    (hcur : readsRegsAtPerform e₁.ins = true → RegsAgree (instrReadRegs arch e₁.ins) c₁ c₂) :
    (e₁.perform Y₁ c₁).hbm = (e₂.perform Y₂ c₂).hbm ∧
    (e₁.perform Y₁ c₁).lds = (e₂.perform Y₂ c₂).lds ∧
    (∀ l r, instrWritesVgpr e₁.ins r = true →
      (e₁.perform Y₁ c₁).vgprs l r = (e₂.perform Y₂ c₂).vgprs l r) ∧
    (∀ l r, instrWritesAgpr e₁.ins r = true →
      (e₁.perform Y₁ c₁).agprs l r = (e₂.perform Y₂ c₂).agprs l r) ∧
    (∀ s, instrWritesSgpr e₁.ins s = true →
      (e₁.perform Y₁ c₁).sgprs s = (e₂.perform Y₂ c₂).sgprs s) := by
  have hRA := pendEntryRel_operandRegs_agree hrel hcur
  unfold InflightOp.perform
  rw [← hrel.ins_eq]
  let v₁ := wgViewWith Y₁ (e₁.operandRegs c₁)
  let v₂ := wgViewWith Y₂ (e₂.operandRegs c₂)
  obtain ⟨mh, ml⟩ := execBvInstr_mem_sameMem (v₁ := v₁) (v₂ := v₂) he₁.wf hH hL hRA
  let v₂' : BvWaveState W := { v₂ with scc := v₁.scc }
  have hw' := execBvInstr_writtenAgree_sameMem (v₁ := v₁) (v₂ := v₂')
    he₁.wf (instrWmmaSrcVgpr_of_hwQueue he₁.queue) (wmmaLanesOk_of_hwQueue he₁.queue)
    hH hL hK rfl hRA
  obtain ⟨hVg, hAg, hSg, _, _, _⟩ := execBvInstr_with_scc e₁.ins v₂ v₁.scc
  exact ⟨mh, ml,
    fun l r hr => (hw'.vgprs l r hr).trans (congrFun (congrFun hVg l) r),
    fun l r hr => (hw'.agprs l r hr).trans (congrFun (congrFun hAg l) r),
    fun s hs => (hw'.sgprs s hs).trans (congrFun hSg s)⟩

omit [OpLean.Lang.HwFp] in
private theorem retireRegs_defAgree {W : Nat} {arch : String} {ins : Cdna3Instr} {q : MemQueue}
    (hq : hwQueue? arch ins = some q) (hwf : instrInflightWf arch ins = true)
    {D : DefSet} {c₁ c₂ : BvWavePriv W} {v₁ v₂ : BvWaveState W}
    (hD : DefAgree D c₁ c₂)
    (hV : ∀ l r, instrWritesVgpr ins r = true → v₁.vgprs l r = v₂.vgprs l r)
    (hA : ∀ l r, instrWritesAgpr ins r = true → v₁.agprs l r = v₂.agprs l r)
    (hS : ∀ s, instrWritesSgpr ins s = true → v₁.sgprs s = v₂.sgprs s) :
    DefAgree (D.union (instrDefWrites ins)) (retireRegs ins c₁ v₁) (retireRegs ins c₂ v₂) where
  v := fun r hr l => by
    simp only [DefSet.union, Nat.testBit_or, instrDefWrites_v_testBit, Bool.or_eq_true] at hr
    rw [retireRegs_vgprs hq, retireRegs_vgprs hq]
    cases hw : instrWritesVgpr ins r
    · simp only [Bool.false_eq_true, ↓reduceIte]
      exact hD.v r (by simpa [hw] using hr) l
    · simp only [↓reduceIte]; exact hV l r hw
  a := fun r hr l => by
    simp only [DefSet.union, Nat.testBit_or, instrDefWrites_a_testBit, Bool.or_eq_true] at hr
    rw [retireRegs_agprs hq, retireRegs_agprs hq]
    cases hw : instrWritesAgpr ins r
    · simp only [Bool.false_eq_true, ↓reduceIte]
      exact hD.a r (by simpa [hw] using hr) l
    · simp only [↓reduceIte]; exact hA l r hw
  s := fun s hs => by
    simp only [DefSet.union, Nat.testBit_or, instrDefWrites_s_testBit, Bool.or_eq_true] at hs
    rw [retireRegs_sgprs hq hwf, retireRegs_sgprs hq hwf]
    cases hw : instrWritesSgpr ins s
    · simp only [Bool.false_eq_true, ↓reduceIte]
      exact hD.s s (by simpa [hw] using hs)
    · simp only [↓reduceIte]; exact hS s hw
  scc := fun hc => by
    have hscc_f : instrWritesScc ins = false := instrWritesScc_eq_false_of_hwQueue hq
    simp only [DefSet.union, instrDefWrites_scc, hscc_f, Bool.or_false] at hc
    rw [retireRegs_scc, retireRegs_scc]
    exact hD.scc hc

-- ===========================================================================
-- 5. Single-Step & Complete-Run `DefUse` Simulation (`inflightRun_defTransfer`)
-- ===========================================================================

/-- **Single-step `DefUse` simulation for `InflightStep`.** -/
theorem inflightDefRel_step {NW W : Nat} {prog : Cdna3Program} {entryD : DefSet}
    {cert : Array DefSet}
    (hDU : defUseCheck prog entryD cert = true)
    (hSafe : CfgSafe prog.toSbCfg)
    (hWf : progInflightWf prog = true)
    (hLanes : ∀ p ins, cfgInstrAt prog p = some ins → wmmaLanesOk W ins = true)
    {s₁ s₂ s₁' : InflightState NW W}
    (hRel : InflightDefRel prog cert s₁ s₂)
    (hStep : InflightStep prog s₁ s₁') :
    ∃ s₂', InflightStep prog s₂ s₂' ∧ InflightDefRel prog cert s₁' s₂' := by
  have hWave' : ∀ u, WaveInvU prog s₁' u := step_waveInvU hSafe hWf hRel.wave_inv hStep
  cases hStep with
  | fallOff w p hp hnone =>
      have hp₂ : s₂.pos w = some p := by rw [← hRel.pos_eq]; exact hp
      refine ⟨_, InflightStep.fallOff s₂ w p hp₂ hnone, ?_⟩
      refine ⟨hWave', by simp [hRel.pos_eq], hRel.hbm_eq, hRel.lds_eq, hRel.kernarg_eq,
        hRel.pend_rel, hRel.lds_write_agree, ?_⟩
      intro u q hq
      dsimp only at hq ⊢
      by_cases hu : u = w
      · subst hu; simp [updWave] at hq
      · rw [updWave_ne _ _ hu] at hq
        exact hRel.waves_agree u q hq
  | barrier hbar hexist =>
      have hbar₂ : ∀ w p, s₂.pos w = some p → cfgInstrAt prog p = some .sBarrier := by
        rw [← hRel.pos_eq]; exact hbar
      have hexist₂ : ∃ w, s₂.pos w ≠ none := by
        rw [← hRel.pos_eq]; exact hexist
      refine ⟨_, InflightStep.barrier s₂ hbar₂ hexist₂, ?_⟩
      refine ⟨hWave', by simp [hRel.pos_eq], hRel.hbm_eq, hRel.lds_eq, hRel.kernarg_eq,
        hRel.pend_rel, hRel.lds_write_agree, ?_⟩
      intro u q hq
      cases hpu : s₁.pos u with
      | none => simp [hpu] at hq
      | some pu =>
          simp only [hpu, Option.map_some, Option.some.injEq] at hq
          subst hq
          have ⟨_, hsucc⟩ := defUseCheck_instr hDU (hbar u pu hpu)
          have hle := hsucc false (pu.1, pu.2 + 1) rfl
          have hle_diff := diff_le_diff_union (P := pendDefWrites (s₁.pend u)) hle
          have hbar_empty : ((defsAt prog cert pu).diff (pendDefWrites (s₁.pend u))).union
              (instrDefWrites .sBarrier) =
              (defsAt prog cert pu).diff (pendDefWrites (s₁.pend u)) := by
            cases hd : (defsAt prog cert pu).diff (pendDefWrites (s₁.pend u))
            simp [DefSet.union, instrDefWrites, instrWritesScc]
          rw [hbar_empty] at hle_diff
          exact (hRel.waves_agree u pu hpu).mono hle_diff
  | waitcnt w p vm lgkm hp hins hvm hlg =>
      have hp₂ : s₂.pos w = some p := by rw [← hRel.pos_eq]; exact hp
      have hvm₂ : queueCount .vm (s₂.pend w) ≤ vm := by
        rwa [← forall2_queueCount .vm (hRel.pend_rel w)]
      have hlg₂ : queueCount .lgkm (s₂.pend w) ≤ lgkm := by
        rwa [← forall2_queueCount .lgkm (hRel.pend_rel w)]
      refine ⟨_, InflightStep.waitcnt s₂ w p vm lgkm hp₂ hins hvm₂ hlg₂, ?_⟩
      refine ⟨hWave', by simp [updWave, hRel.pos_eq], hRel.hbm_eq, hRel.lds_eq, hRel.kernarg_eq,
        hRel.pend_rel, hRel.lds_write_agree, ?_⟩
      intro u q hq
      dsimp only at hq ⊢
      by_cases hu : u = w
      · subst hu
        rw [updWave_self] at hq
        obtain rfl : (p.1, p.2 + 1) = q := Option.some.inj hq
        have ⟨_, hsucc⟩ := defUseCheck_instr hDU hins
        have hle := hsucc false (p.1, p.2 + 1) rfl
        have hle_diff := diff_le_diff_union (P := pendDefWrites (s₁.pend u)) hle
        have hwait_empty : ((defsAt prog cert p).diff (pendDefWrites (s₁.pend u))).union
            (instrDefWrites (.sWaitcnt vm lgkm)) =
            (defsAt prog cert p).diff (pendDefWrites (s₁.pend u)) := by
          cases hd : (defsAt prog cert p).diff (pendDefWrites (s₁.pend u))
          simp [DefSet.union, instrDefWrites, instrWritesScc]
        rw [hwait_empty] at hle_diff
        exact (hRel.waves_agree u p hp).mono hle_diff
      · rw [updWave_ne _ _ hu] at hq
        exact hRel.waves_agree u q hq
  | waitVs w p k hp hins hvs =>
      have hp₂ : s₂.pos w = some p := by rw [← hRel.pos_eq]; exact hp
      have hvs₂ : queueCount .vs (s₂.pend w) ≤ k := by
        rwa [← forall2_queueCount .vs (hRel.pend_rel w)]
      refine ⟨_, InflightStep.waitVs s₂ w p k hp₂ hins hvs₂, ?_⟩
      refine ⟨hWave', by simp [updWave, hRel.pos_eq], hRel.hbm_eq, hRel.lds_eq, hRel.kernarg_eq,
        hRel.pend_rel, hRel.lds_write_agree, ?_⟩
      intro u q hq
      dsimp only at hq ⊢
      by_cases hu : u = w
      · subst hu
        rw [updWave_self] at hq
        obtain rfl : (p.1, p.2 + 1) = q := Option.some.inj hq
        have ⟨_, hsucc⟩ := defUseCheck_instr hDU hins
        have hle := hsucc false (p.1, p.2 + 1) rfl
        have hle_diff := diff_le_diff_union (P := pendDefWrites (s₁.pend u)) hle
        have hwait_empty : ((defsAt prog cert p).diff (pendDefWrites (s₁.pend u))).union
            (instrDefWrites (.sWaitcntVscnt k)) =
            (defsAt prog cert p).diff (pendDefWrites (s₁.pend u)) := by
          cases hd : (defsAt prog cert p).diff (pendDefWrites (s₁.pend u))
          simp [DefSet.union, instrDefWrites, instrWritesScc]
        rw [hwait_empty] at hle_diff
        exact (hRel.waves_agree u p hp).mono hle_diff
      · rw [updWave_ne _ _ hu] at hq
        exact hRel.waves_agree u q hq
  | exec w p ins hp hins hq hsync =>
      have hp₂ : s₂.pos w = some p := by rw [← hRel.pos_eq]; exact hp
      have hwfi : instrInflightWf prog.arch ins = true := (instr_wf_of_cfgInstrAt hWf hins).1
      have hlanes : wmmaLanesOk W ins = true := hLanes p ins hins
      obtain ⟨Q, hsb, hE⟩ := (hRel.wave_inv w).sb p hp
      have hd := nonMem_disj hE (hRel.wave_inv w).ok hq hsync (sbAt_safe hSafe hsb hins)
      obtain ⟨hRead0, hSuccDef⟩ := defUseCheck_instr hDU hins
      have hReadDiff : (instrDefReads prog.arch ins).le
          ((defsAt prog cert p).diff (pendDefWrites (s₁.pend w))) = true :=
        instrDefReads_le_diff_pend (hRel.wave_inv w).ok (fun e he => (hd e he).1) hRead0
      have hDA_pre : DefAgree ((defsAt prog cert p).diff (pendDefWrites (s₁.pend w)))
          (privOfWaveState (waveView s₁.wg w)) (privOfWaveState (waveView s₂.wg w)) := by
        simpa using hRel.waves_agree w p hp
      obtain ⟨hDA_post, hL', hH', _, hSuccEq⟩ :=
        execBvInstr_defAgree (pos := p) hwfi hlanes hReadDiff hDA_pre
          hRel.kernarg_eq hRel.lds_eq hRel.hbm_eq
      refine ⟨_, InflightStep.exec s₂ w p ins hp₂ hins hq hsync, ?_⟩
      refine ⟨hWave', ?_, hH', hL', hRel.kernarg_eq, hRel.pend_rel, ?_, ?_⟩
      · funext u
        by_cases hu : u = w
        · subst hu; simp [updWave, hSuccEq]
        · simp [updWave, hu, hRel.pos_eq]
      · intro u e he hr
        by_cases hu : u = w
        · subst hu
          rw [applyWaveResult_waves_same, applyWaveResult_waves_same]
          have hdisj_lds := (hd e he).2.2 hr
          have hold := hRel.lds_write_agree u e he hr
          intro n hn
          have hnotin : n ∉ instrWriteRegs prog.arch ins := fun hm => hdisj_lds n hm hn
          have hf1 := execBvInstr_sbRegEq_of_not_mem_writeRegs hwfi (waveView s₁.wg u) hnotin
          have hf2 := execBvInstr_sbRegEq_of_not_mem_writeRegs hwfi (waveView s₂.wg u) hnotin
          exact hf1.trans ((hold n hn).trans hf2.symm)
        · rw [applyWaveResult_waves_ne _ _ hu, applyWaveResult_waves_ne _ _ hu]
          exact hRel.lds_write_agree u e he hr
      · intro u q hq'
        dsimp only at hq' ⊢
        by_cases hu : u = w
        · subst hu
          rw [updWave_self] at hq'
          rw [applyWaveResult_waves_same, applyWaveResult_waves_same]
          have hle_q := hSuccDef (execBvInstr ins (waveView s₁.wg u)).scc q hq'
          exact hDA_post.mono (diff_le_diff_union hle_q)
        · rw [updWave_ne _ _ hu] at hq'
          rw [applyWaveResult_waves_ne _ _ hu, applyWaveResult_waves_ne _ _ hu]
          exact hRel.waves_agree u q hq'
  | issue w p ins q hp hins hq =>
      have hp₂ : s₂.pos w = some p := by rw [← hRel.pos_eq]; exact hp
      obtain ⟨hwfi, hsli⟩ := instr_wf_of_cfgInstrAt hWf hins
      obtain ⟨Q, hsb, hE⟩ := (hRel.wave_inv w).sb p hp
      let e₁_new : InflightOp W := { ins := ins, queue := q, issueRegs := s₁.wg.waves w }
      let e₂_new : InflightOp W := { ins := ins, queue := q, issueRegs := s₂.wg.waves w }
      have hxok : EntryOk prog.arch e₁_new := ⟨hq, hwfi, hsli⟩
      have hnew := pairOk_new hE (hRel.wave_inv w).ok hxok (sbAt_safe hSafe hsb hins)
      obtain ⟨hRead0, hSuccDef⟩ := defUseCheck_instr hDU hins
      have hReadDiff : (instrDefReads prog.arch ins).le
          ((defsAt prog cert p).diff (pendDefWrites (s₁.pend w))) = true :=
        instrDefReads_le_diff_pend (hRel.wave_inv w).ok (fun e he => (hnew e he).wr) hRead0
      have hIssueAgree : RegsAgree (instrReadRegs prog.arch ins) (s₁.wg.waves w) (s₂.wg.waves w) :=
        (hRel.waves_agree w p hp).regsAgree_instrReadRegs hReadDiff
      have hSucc_mem : cfgSucc p ins (s₁.wg.waves w).scc = cfgSucc p ins (s₂.wg.waves w).scc := by
        cases ins <;> first | (simp [hwQueue?] at hq; done) | simp [cfgSucc]
      refine ⟨_, InflightStep.issue s₂ w p ins q hp₂ hins hq, ?_⟩
      refine ⟨hWave', ?_, hRel.hbm_eq, hRel.lds_eq, hRel.kernarg_eq, ?_, ?_, ?_⟩
      · funext u
        by_cases hu : u = w
        · subst hu; simp [updWave, hSucc_mem]
        · simp [updWave, hu, hRel.pos_eq]
      · intro u
        dsimp only
        by_cases hu : u = w
        · subst hu
          simp only [updWave_self]
          exact forall2_append_one (hRel.pend_rel u) ⟨rfl, rfl, hIssueAgree, Or.inl ⟨rfl, rfl⟩⟩
        · simp only [updWave_ne _ _ hu]; exact hRel.pend_rel u
      · intro u e he hr
        dsimp only at he ⊢
        by_cases hu : u = w
        · subst hu
          simp only [updWave_self, List.mem_append, List.mem_singleton] at he
          rcases he with he | rfl
          · exact hRel.lds_write_agree u e he hr
          · exact hIssueAgree
        · rw [updWave_ne _ _ hu] at he
          exact hRel.lds_write_agree u e he hr
      · intro u q' hq'
        dsimp only at hq' ⊢
        by_cases hu : u = w
        · subst hu
          rw [updWave_self] at hq' ⊢
          have hle_q := hSuccDef (s₁.wg.waves u).scc q' hq'
          exact (hRel.waves_agree u p hp).mono (diff_append_le_diff (s₁.pend u) e₁_new hle_q)
        · rw [updWave_ne _ _ hu] at hq' ⊢
          exact hRel.waves_agree u q' hq'
  | perform w i e₁ hget₁ hpo₁ =>
      obtain ⟨e₂, hget₂, hERel⟩ := forall2_getElem?_left (hRel.pend_rel w) hget₁
      have he₁_mem : e₁ ∈ s₁.pend w := List.mem_of_getElem? hget₁
      have he₁_ok : EntryOk prog.arch e₁ := (hRel.wave_inv w).ok e₁ he₁_mem
      have he₂_none : e₂.result = none := by
        rcases hERel.res_rel with ⟨_, h2⟩ | ⟨_, _, h1, _, _⟩
        · exact h2
        · rw [hpo₁.1] at h1; cases h1
      have hfp_eq : ∀ {j : Nat} {x₁ x₂ : InflightOp W},
          (s₁.pend w)[j]? = some x₁ → (s₂.pend w)[j]? = some x₂ →
          PendEntryRel prog.arch x₁ x₂ →
          x₁.fp (s₁.wg.waves w) = x₂.fp (s₂.wg.waves w) := by
        intro j x₁ x₂ hx1 _ hxr
        have hx1_ok : EntryOk prog.arch x₁ :=
          (hRel.wave_inv w).ok x₁ (List.mem_of_getElem? hx1)
        have hRAx := pendEntryRel_operandRegs_agree hxr
          (hRel.lds_write_agree w x₁ (List.mem_of_getElem? hx1))
        unfold InflightOp.fp
        rw [← hxr.ins_eq]
        exact instrFp_congr hx1_ok.wf hRAx
      have hpo₂ : PerformOk (s₂.pend w) (s₂.wg.waves w) i e₂ := by
        refine ⟨he₂_none, fun j hj x₂ hx₂ hx₂_none => ?_⟩
        obtain ⟨x₁, hx₁, hxr⟩ := forall2_getElem?_right (hRel.pend_rel w) hx₂
        have hx₁_none : x₁.result = none := by
          rcases hxr.res_rel with ⟨h1, _⟩ | ⟨_, _, _, h2, _⟩
          · exact h1
          · rw [hx₂_none] at h2; cases h2
        rw [← hfp_eq hx₁ hx₂ hxr, ← hfp_eq hget₁ hget₂ hERel]
        exact hpo₁.2 j hj x₁ hx₁ hx₁_none
      obtain ⟨hH', hL', hVg', hAg', hSg'⟩ :=
        pendEntryRel_perform he₁_ok hERel hRel.hbm_eq hRel.lds_eq hRel.kernarg_eq
          (hRel.lds_write_agree w e₁ he₁_mem)
      let e₁' : InflightOp W := { e₁ with result := some (e₁.perform s₁.wg (s₁.wg.waves w)) }
      let e₂' : InflightOp W := { e₂ with result := some (e₂.perform s₂.wg (s₂.wg.waves w)) }
      have hERel' : PendEntryRel prog.arch e₁' e₂' :=
        ⟨hERel.ins_eq, hERel.queue_eq, hERel.issue_agree,
          Or.inr ⟨_, _, rfl, rfl, hVg', hAg', hSg'⟩⟩
      refine ⟨_, InflightStep.perform s₂ w i e₂ hget₂ hpo₂, ?_⟩
      refine ⟨hWave', hRel.pos_eq, hH', hL', hRel.kernarg_eq, ?_, ?_, ?_⟩
      · intro u
        dsimp only
        by_cases hu : u = w
        · subst hu
          simp only [updWave_self]
          exact forall2_set (hRel.pend_rel u) i hERel'
        · simp only [updWave_ne _ _ hu]; exact hRel.pend_rel u
      · intro u x hx hr
        dsimp only at hx ⊢
        by_cases hu : u = w
        · subst hu
          obtain ⟨pre, post, hsplit, hlen⟩ := split_of_getElem? hget₁
          have hset : (s₁.pend u).set i e₁' = pre ++ e₁' :: post := by
            rw [hsplit, ← hlen, set_mid]
          rw [updWave_self] at hx
          change x ∈ (s₁.pend u).set i e₁' at hx
          rw [hset, List.mem_append, List.mem_cons] at hx
          rcases hx with hx | hx_eq | hx
          · exact hRel.lds_write_agree u x (by rw [hsplit]; simp [hx]) hr
          · rw [hx_eq] at hr ⊢
            exact hRel.lds_write_agree u e₁ he₁_mem hr
          · exact hRel.lds_write_agree u x (by rw [hsplit]; simp [hx]) hr
        · rw [updWave_ne _ _ hu] at hx
          exact hRel.lds_write_agree u x hx hr
      · intro u q hq
        dsimp only at hq ⊢
        by_cases hu : u = w
        · subst hu
          obtain ⟨pre, post, hsplit, hlen⟩ := split_of_getElem? hget₁
          have hset : (s₁.pend u).set i e₁' = pre ++ e₁' :: post := by
            rw [hsplit, ← hlen, set_mid]
          have hpw_eq : pendDefWrites ((s₁.pend u).set i e₁') = pendDefWrites (s₁.pend u) := by
            rw [hset, hsplit]
            exact pendDefWrites_set_same_ins pre post rfl
          rw [updWave_self, hpw_eq]
          exact hRel.waves_agree u q hq
        · rw [updWave_ne _ _ hu]
          exact hRel.waves_agree u q hq
  | retire w i e₁ v₁ hget₁ hres₁ hro₁ =>
      obtain ⟨e₂, hget₂, hERel⟩ := forall2_getElem?_left (hRel.pend_rel w) hget₁
      have he₁_mem : e₁ ∈ s₁.pend w := List.mem_of_getElem? hget₁
      have he₁_ok : EntryOk prog.arch e₁ := (hRel.wave_inv w).ok e₁ he₁_mem
      obtain ⟨v₂, hres₂, hVg, hAg, hSg⟩ : ∃ v₂, e₂.result = some v₂ ∧
          (∀ l r, instrWritesVgpr e₁.ins r = true → v₁.vgprs l r = v₂.vgprs l r) ∧
          (∀ l r, instrWritesAgpr e₁.ins r = true → v₁.agprs l r = v₂.agprs l r) ∧
          (∀ s, instrWritesSgpr e₁.ins s = true → v₁.sgprs s = v₂.sgprs s) := by
        rcases hERel.res_rel with ⟨h1, _⟩ | ⟨v₁', v₂, h1, h2, hv, ha, hs⟩
        · rw [hres₁] at h1; cases h1
        · rw [hres₁] at h1
          obtain rfl := Option.some.inj h1
          exact ⟨v₂, h2, hv, ha, hs⟩
      have hro₂ : RetireOrderOk (s₂.pend w) i e₂ := by
        unfold RetireOrderOk at hro₁ ⊢
        rw [← hERel.queue_eq, ← hERel.ins_eq]
        cases hqe : e₁.queue with
        | lgkm =>
            rw [hqe] at hro₁
            rcases hro₁ with hsm | hall
            · exact Or.inl hsm
            · refine Or.inr (fun j hj x₂ hx₂ hxq₂ => ?_)
              obtain ⟨x₁, hx₁, hxr⟩ := forall2_getElem?_right (hRel.pend_rel w) hx₂
              rw [← hxr.ins_eq]
              exact hall j hj x₁ hx₁ (hxr.queue_eq.trans hxq₂)
        | vm =>
            rw [hqe] at hro₁
            intro j hj x₂ hx₂
            obtain ⟨x₁, hx₁, hxr⟩ := forall2_getElem?_right (hRel.pend_rel w) hx₂
            rw [← hxr.queue_eq]
            exact hro₁ j hj x₁ hx₁
        | vs =>
            rw [hqe] at hro₁
            intro j hj x₂ hx₂
            obtain ⟨x₁, hx₁, hxr⟩ := forall2_getElem?_right (hRel.pend_rel w) hx₂
            rw [← hxr.queue_eq]
            exact hro₁ j hj x₁ hx₁
      refine ⟨_, InflightStep.retire s₂ w i e₂ v₂ hget₂ hres₂ hro₂, ?_⟩
      refine ⟨hWave', hRel.pos_eq, hRel.hbm_eq, hRel.lds_eq, hRel.kernarg_eq, ?_, ?_, ?_⟩
      · intro u
        dsimp only
        by_cases hu : u = w
        · subst hu; simp only [updWave_self]; exact forall2_eraseIdx (hRel.pend_rel u) i
        · simp only [updWave_ne _ _ hu]; exact hRel.pend_rel u
      · intro u x hx hr
        dsimp only at hx ⊢
        by_cases hu : u = w
        · subst hu
          obtain ⟨pre, post, hsplit, hlen⟩ := split_of_getElem? hget₁
          have herase : (s₁.pend u).eraseIdx i = pre ++ post := by
            rw [hsplit, ← hlen, eraseIdx_mid]
          simp only [updWave_self, herase, List.mem_append] at hx
          have hpw := (hRel.wave_inv u).pw
          rw [hsplit] at hpw
          have hdisj : RegDisj (instrWriteRegs prog.arch e₁.ins) (instrReadRegs prog.arch x.ins) := by
            rcases hx with hx_pre | hx_post
            · exact (pw_before hpw rfl x hx_pre).rw hr
            · have hcons := (List.pairwise_cons.1 (List.pairwise_append.1 hpw).2.1).1
              exact (hcons x hx_post).wr
          have hx_mem : x ∈ s₁.pend u := by
            rw [hsplit]
            rcases hx with h1 | h2
            · exact List.mem_append_left _ h1
            · exact List.mem_append_right _ (List.mem_cons_of_mem _ h2)
          have hold := hRel.lds_write_agree u x hx_mem hr
          rw [updWave_self, updWave_self, ← hERel.ins_eq]
          intro n hn
          have hnotin : n ∉ instrWriteRegs prog.arch e₁.ins := fun hm => hdisj n hm hn
          have hf1 := retireRegs_sbRegEq_of_not_mem_writeRegs he₁_ok.queue he₁_ok.wf
            (s₁.wg.waves u) v₁ hnotin
          have hf2 := retireRegs_sbRegEq_of_not_mem_writeRegs he₁_ok.queue he₁_ok.wf
            (s₂.wg.waves u) v₂ hnotin
          exact hf1.trans ((hold n hn).trans hf2.symm)
        · rw [updWave_ne _ _ hu] at hx
          rw [updWave_ne _ _ hu, updWave_ne _ _ hu]
          exact hRel.lds_write_agree u x hx hr
      · intro u q hq
        dsimp only at hq ⊢
        by_cases hu : u = w
        · subst hu
          obtain ⟨pre, post, hsplit, hlen⟩ := split_of_getElem? hget₁
          have herase : (s₁.pend u).eraseIdx i = pre ++ post := by
            rw [hsplit, ← hlen, eraseIdx_mid]
          rw [updWave_self, updWave_self, updWave_self, herase, ← hERel.ins_eq]
          have hDA_old := hRel.waves_agree u q hq
          rw [hsplit] at hDA_old
          have hDA_ret := retireRegs_defAgree he₁_ok.queue he₁_ok.wf hDA_old hVg hAg hSg
          exact hDA_ret.mono (diff_erase_le_diff_union (defsAt prog cert q) pre post e₁)
        · rw [updWave_ne _ _ hu, updWave_ne _ _ hu, updWave_ne _ _ hu]
          exact hRel.waves_agree u q hq

/-- Multi-step `DefUse` simulation for `InflightExec`. -/
theorem inflightDefRel_exec {NW W : Nat} {prog : Cdna3Program} {entryD : DefSet}
    {cert : Array DefSet}
    (hDU : defUseCheck prog entryD cert = true)
    (hSafe : CfgSafe prog.toSbCfg)
    (hWf : progInflightWf prog = true)
    (hLanes : ∀ p ins, cfgInstrAt prog p = some ins → wmmaLanesOk W ins = true)
    {s₁ t₁ s₂ : InflightState NW W}
    (hRel : InflightDefRel prog cert s₁ s₂)
    (hExec : InflightExec prog s₁ t₁) :
    ∃ t₂, InflightExec prog s₂ t₂ ∧ InflightDefRel prog cert t₁ t₂ := by
  induction hExec generalizing s₂ with
  | refl => exact ⟨s₂, .refl _, hRel⟩
  | step hs _ ih =>
      obtain ⟨s₂', hs₂', hRel'⟩ := inflightDefRel_step hDU hSafe hWf hLanes hRel hs
      obtain ⟨t₂, ht₂, hRelF⟩ := ih hRel'
      exact ⟨t₂, .step hs₂' ht₂, hRelF⟩

/-- **Complete-run `DefUse` transfer (`InflightRun`).** Every complete in-flight run from `st₁`
transfers to a complete in-flight run from any `st₂` satisfying `InitAgree abi st₁ st₂`, ending with
identical `hbm` and `lds`. -/
theorem inflightRun_defTransfer {NW W : Nat} {prog : Cdna3Program} {abi : GAbiConfig}
    {cert : Array DefSet}
    (hDU : defUseCheck prog (entryDefs abi) cert = true)
    (hSafe : CfgSafe prog.toSbCfg)
    (hWf : progInflightWf prog = true)
    (hLanes : ∀ p ins, cfgInstrAt prog p = some ins → wmmaLanesOk W ins = true)
    {st₁ st₂ stF₁ : BvWorkgroupState NW W}
    (hInit : InitAgree abi st₁ st₂)
    (hRun : InflightRun prog st₁ stF₁) :
    ∃ stF₂, InflightRun prog st₂ stF₂ ∧ stF₁.hbm = stF₂.hbm ∧ stF₁.lds = stF₂.lds := by
  have hEnt := defUseCheck_entry hDU
  have hdiff_empty : ∀ D : DefSet, D.diff DefSet.empty = D := by
    intro ⟨v, a, s, scc⟩
    simp [DefSet.diff, DefSet.empty]
  have hRel₀ : InflightDefRel prog cert
      ⟨st₁, fun _ => some (0, 0), fun _ => []⟩
      ⟨st₂, fun _ => some (0, 0), fun _ => []⟩ := by
    refine ⟨waveInvU_init prog st₁, rfl, hInit.1, hInit.2.1, hInit.2.2.1,
      fun _ => List.Forall₂.nil, fun _ _ he => by simp at he, fun w p hp => ?_⟩
    obtain rfl : ((0, 0) : CfgPos) = p := Option.some.inj hp
    rw [pendDefWrites_nil, hdiff_empty]
    exact (hInit.2.2.2 w).mono hEnt
  obtain ⟨⟨stF₂, posF₂, pendF₂⟩, hExec₂, hRelF⟩ :=
    inflightDefRel_exec hDU hSafe hWf hLanes hRel₀ hRun
  have hpos : posF₂ = (fun _ => none) := hRelF.pos_eq.symm
  have hpend : pendF₂ = (fun _ => []) := by
    funext w
    have hw : List.Forall₂ (PendEntryRel prog.arch) [] (pendF₂ w) := hRelF.pend_rel w
    generalize hL : pendF₂ w = L at hw
    cases hw; rfl
  subst hpos hpend
  exact ⟨stF₂, hExec₂, hRelF.hbm_eq, hRelF.lds_eq⟩

end OpLean.Lang
