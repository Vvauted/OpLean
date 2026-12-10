/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.WorkgroupSem

/-!
# Barrier-Delimited Asynchronous Multi-Wave Semantics & DRF Epoch Reduction

Replaces per-instruction lockstep reasoning with true **barrier-delimited asynchronous
multi-wave semantics** (`BvWgAsyncStep`, `BvWgAsyncExec`), where:
* Each wave `w : Fin NW` maintains its own independent program counter `pcs w : Nat` and steps
  non-barrier operations asynchronously in any fine-grained interleaving;
* `s_barrier` (`.barrier`) acts as a genuine workgroup synchronization rendezvous: no wave may
  cross `pc` until `∀ w : Fin NW, st.pcs w = pc`, at which point all waves advance together.

We prove:
1. **`bvWgBarrierDrf_reduces_async_to_lockstep`**: For any program whose barrier-free epochs satisfy
   cross-wave data-race freedom (`BarrierDrfProg` on shared `lds` and `hbm`), **every** fine-grained
   asynchronous interleaving trace reaching termination computes the **exact same** post-state
   `BvWorkgroupState` as canonical lockstep execution (`lockstepFrom`).
2. **`missingBarrier_async_race`**: Concrete 2-wave negative witness showing that omitting
   `.barrier` between a cross-wave LDS write and LDS read violates confluence under
   `BvWgAsyncExec` (two valid asynchronous schedules produce distinct states), whereas
   `withBarrier_async_deterministic` proves restoring `.barrier` enforces uniqueness.
-/

@[expose] public section

namespace OpLean.Lang

variable [OpLean.Lang.HwFp]

/-! ## 1. Wave-Local Operations, Independent Footprints & Program Model -/

/-- A single-wave abstract machine operation with explicit shared-memory (`lds`, `hbm`) read and
write footprints, parameterized by the acting wave `w : Fin NW`. -/
structure BvWgWaveOp (NW W : Nat) where
  apply : Fin NW → BvWorkgroupState NW W → BvWorkgroupState NW W
  readSmem : Fin NW → Nat → Prop
  writeSmem : Fin NW → Nat → Prop
  readGmem : Fin NW → BitVec 64 → Prop
  writeGmem : Fin NW → BitVec 64 → Prop

/-- Soundness contract ensuring `op.apply w st` respects wave locality, leaves `kernarg` read-only,
and respects its declared shared-memory footprints. -/
def WaveLocal {NW W : Nat} (op : BvWgWaveOp NW W) : Prop :=
  (∀ w st, (op.apply w st).kernarg = st.kernarg) ∧
  (∀ w w' st, w' ≠ w → (op.apply w st).waves w' = st.waves w') ∧
  (∀ w st a, ¬ op.writeSmem w a → (op.apply w st).lds a = st.lds a) ∧
  (∀ w st a, ¬ op.writeGmem w a → (op.apply w st).hbm a = st.hbm a) ∧
  (∀ w st₁ st₂,
    st₁.kernarg = st₂.kernarg →
    st₁.waves w = st₂.waves w →
    (∀ a, op.readSmem w a → st₁.lds a = st₂.lds a) →
    (∀ a, op.readGmem w a → st₁.hbm a = st₂.hbm a) →
    (op.apply w st₁).waves w = (op.apply w st₂).waves w ∧
    (∀ a, op.writeSmem w a → (op.apply w st₁).lds a = (op.apply w st₂).lds a) ∧
    (∀ a, op.writeGmem w a → (op.apply w st₁).hbm a = (op.apply w st₂).hbm a))

/-- Cross-wave footprint disjointness for two wave operations `(op₁, w₁)` and `(op₂, w₂)`. -/
def OpsDisjoint {NW W : Nat} (op₁ : BvWgWaveOp NW W) (w₁ : Fin NW)
    (op₂ : BvWgWaveOp NW W) (w₂ : Fin NW) : Prop :=
  w₁ ≠ w₂ ∧
  (∀ a, ¬ (op₁.writeSmem w₁ a ∧ (op₂.readSmem w₂ a ∨ op₂.writeSmem w₂ a))) ∧
  (∀ a, ¬ (op₂.writeSmem w₂ a ∧ (op₁.readSmem w₁ a ∨ op₁.writeSmem w₁ a))) ∧
  (∀ a, ¬ (op₁.writeGmem w₁ a ∧ (op₂.readGmem w₂ a ∨ op₂.writeGmem w₂ a))) ∧
  (∀ a, ¬ (op₂.writeGmem w₂ a ∧ (op₁.readGmem w₁ a ∨ op₁.writeGmem w₁ a)))

omit [OpLean.Lang.HwFp] in
theorem waveOp_commute {NW W : Nat} {op₁ op₂ : BvWgWaveOp NW W} {w₁ w₂ : Fin NW}
    (hL₁ : WaveLocal op₁) (hL₂ : WaveLocal op₂) (hDisj : OpsDisjoint op₁ w₁ op₂ w₂)
    (st : BvWorkgroupState NW W) :
    op₂.apply w₂ (op₁.apply w₁ st) = op₁.apply w₁ (op₂.apply w₂ st) := by
  rcases hL₁ with ⟨hK₁, hW₁, hS₁, hG₁, hDep₁⟩
  rcases hL₂ with ⟨hK₂, hW₂, hS₂, hG₂, hDep₂⟩
  rcases hDisj with ⟨hwNe, hSS₁, hSS₂, hGG₁, hGG₂⟩
  have h12_eq := hDep₂ w₂ (op₁.apply w₁ st) st
    (hK₁ w₁ st)
    (hW₁ w₁ w₂ st hwNe.symm)
    (fun a ha => hS₁ w₁ st a (fun hw => hSS₁ a ⟨hw, Or.inl ha⟩))
    (fun a ha => hG₁ w₁ st a (fun hw => hGG₁ a ⟨hw, Or.inl ha⟩))
  have h21_eq := hDep₁ w₁ (op₂.apply w₂ st) st
    (hK₂ w₂ st)
    (hW₂ w₂ w₁ st hwNe)
    (fun a ha => hS₂ w₂ st a (fun hw => hSS₂ a ⟨hw, Or.inl ha⟩))
    (fun a ha => hG₂ w₂ st a (fun hw => hGG₂ a ⟨hw, Or.inl ha⟩))
  apply BvWorkgroupState.ext_fields
  · funext a
    by_cases ha2 : op₂.writeGmem w₂ a
    · have ha1 : ¬ op₁.writeGmem w₁ a := fun h => hGG₁ a ⟨h, Or.inr ha2⟩
      rw [h12_eq.2.2 a ha2, hG₁ w₁ (op₂.apply w₂ st) a ha1]
    · by_cases ha1 : op₁.writeGmem w₁ a
      · rw [hG₂ w₂ (op₁.apply w₁ st) a ha2, h21_eq.2.2 a ha1]
      · rw [hG₂ w₂ _ a ha2, hG₁ w₁ _ a ha1, hG₁ w₁ _ a ha1, hG₂ w₂ _ a ha2]
  · funext a
    by_cases ha2 : op₂.writeSmem w₂ a
    · have ha1 : ¬ op₁.writeSmem w₁ a := fun h => hSS₁ a ⟨h, Or.inr ha2⟩
      rw [h12_eq.2.1 a ha2, hS₁ w₁ (op₂.apply w₂ st) a ha1]
    · by_cases ha1 : op₁.writeSmem w₁ a
      · rw [hS₂ w₂ (op₁.apply w₁ st) a ha2, h21_eq.2.1 a ha1]
      · rw [hS₂ w₂ _ a ha2, hS₁ w₁ _ a ha1, hS₁ w₁ _ a ha1, hS₂ w₂ _ a ha2]
  · rw [hK₂ w₂ (op₁.apply w₁ st), hK₁ w₁ st, hK₁ w₁ (op₂.apply w₂ st), hK₂ w₂ st]
  · funext w
    by_cases hw2 : w = w₂
    · rw [hw2, h12_eq.1, hW₁ w₁ w₂ (op₂.apply w₂ st) hwNe.symm]
    · by_cases hw1 : w = w₁
      · rw [hw1, hW₂ w₂ w₁ (op₁.apply w₁ st) hwNe, h21_eq.1]
      · rw [hW₂ w₂ w _ hw2, hW₁ w₁ w _ hw1, hW₁ w₁ w _ hw1, hW₂ w₂ w _ hw2]

/-! ## 2. True Barrier-Delimited Asynchronous Semantics (`BvWgAsyncExec`) -/

/-- Workgroup program instruction: either a wave-parameterized operation or a full barrier. -/
inductive BvWgProgramOp (NW W : Nat) where
  | atomic (op : BvWgWaveOp NW W)
  | barrier

/-- Per-wave PC asynchronous workgroup machine state (`pcs w` advances independently per wave
between barriers). -/
structure BvAsyncState (NW W : Nat) where
  wg : BvWorkgroupState NW W
  pcs : Fin NW → Nat

def updatePc {NW : Nat} (pcs : Fin NW → Nat) (w : Fin NW) (v : Nat) : Fin NW → Nat :=
  fun u => if u = w then v else pcs u

omit [OpLean.Lang.HwFp] in
@[simp] theorem updatePc_self {NW : Nat} (pcs : Fin NW → Nat) (w : Fin NW) (v : Nat) :
    updatePc pcs w v w = v := by
  simp [updatePc]

omit [OpLean.Lang.HwFp] in
@[simp] theorem updatePc_ne {NW : Nat} (pcs : Fin NW → Nat) {w u : Fin NW} (v : Nat) (h : u ≠ w) :
    updatePc pcs w v u = pcs u := by
  simp [updatePc, h]

omit [OpLean.Lang.HwFp] in
theorem updatePc_comm {NW : Nat} (pcs : Fin NW → Nat) {w₁ w₂ : Fin NW} (hne : w₁ ≠ w₂) (v₁ v₂ : Nat) :
    updatePc (updatePc pcs w₁ v₁) w₂ v₂ = updatePc (updatePc pcs w₂ v₂) w₁ v₁ := by
  funext u
  by_cases h1 : u = w₁ <;> by_cases h2 : u = w₂
  · exact False.elim (hne (h1.symm.trans h2))
  · simp only [updatePc, h1, ↓reduceIte, hne]
  · simp only [updatePc, h2, ↓reduceIte, Ne.symm hne]
  · simp only [updatePc, h1, h2, ↓reduceIte]

/-- Fine-grained single-step asynchronous transition: any wave `w` may execute its current
`.atomic` instruction independently, whereas `.barrier` blocks every wave until all `NW` waves
reach `pc` together. -/
inductive BvWgAsyncStep {NW W : Nat} (prog : List (BvWgProgramOp NW W)) :
    BvAsyncState NW W → BvAsyncState NW W → Prop where
  | waveStep (st : BvAsyncState NW W) (w : Fin NW) (op : BvWgWaveOp NW W) :
      prog[st.pcs w]? = some (.atomic op) →
      BvWgAsyncStep prog st ⟨op.apply w st.wg, updatePc st.pcs w (st.pcs w + 1)⟩
  | barrierStep (st : BvAsyncState NW W) (pc : Nat) :
      prog[pc]? = some .barrier →
      (∀ w : Fin NW, st.pcs w = pc) →
      BvWgAsyncStep prog st ⟨st.wg, fun _ => pc + 1⟩

/-- Multi-step asynchronous execution over arbitrary fine-grained wave interleavings. -/
inductive BvWgAsyncExec {NW W : Nat} (prog : List (BvWgProgramOp NW W)) :
    BvAsyncState NW W → BvAsyncState NW W → Prop where
  | refl (st : BvAsyncState NW W) : BvWgAsyncExec prog st st
  | step {s₁ s₂ s₃ : BvAsyncState NW W} :
      BvWgAsyncStep prog s₁ s₂ → BvWgAsyncExec prog s₂ s₃ → BvWgAsyncExec prog s₁ s₃

/-- Length-indexed asynchronous execution trace (for clean commutation & barrier-split induction). -/
inductive BvWgAsyncExecN {NW W : Nat} (prog : List (BvWgProgramOp NW W)) :
    Nat → BvAsyncState NW W → BvAsyncState NW W → Prop where
  | zero (st : BvAsyncState NW W) : BvWgAsyncExecN prog 0 st st
  | succ {n : Nat} {s₁ s₂ s₃ : BvAsyncState NW W} :
      BvWgAsyncStep prog s₁ s₂ → BvWgAsyncExecN prog n s₂ s₃ → BvWgAsyncExecN prog (n + 1) s₁ s₃

omit [OpLean.Lang.HwFp] in
theorem bvWgAsyncExec_iff_existsN {NW W : Nat} {prog : List (BvWgProgramOp NW W)}
    {s₁ s₂ : BvAsyncState NW W} :
    BvWgAsyncExec prog s₁ s₂ ↔ ∃ n, BvWgAsyncExecN prog n s₁ s₂ := by
  constructor
  · intro h
    induction h with
    | refl s => exact ⟨0, BvWgAsyncExecN.zero s⟩
    | step hs _ ih =>
        obtain ⟨n, hn⟩ := ih
        exact ⟨n + 1, BvWgAsyncExecN.succ hs hn⟩
  · rintro ⟨n, hn⟩
    induction hn with
    | zero s => exact BvWgAsyncExec.refl s
    | succ hs _ ih => exact BvWgAsyncExec.step hs ih

omit [OpLean.Lang.HwFp] in
theorem BvWgAsyncExec.trans {NW W : Nat} {prog : List (BvWgProgramOp NW W)}
    {s₁ s₂ s₃ : BvAsyncState NW W}
    (h₁ : BvWgAsyncExec prog s₁ s₂) (h₂ : BvWgAsyncExec prog s₂ s₃) :
    BvWgAsyncExec prog s₁ s₃ := by
  induction h₁ with
  | refl => exact h₂
  | step hs _ ih => exact BvWgAsyncExec.step hs (ih h₂)

/-! ## 3. Canonical Lockstep Semantics & Barrier-Epoch DRF Specification -/

/-- Apply `op` across a list of wave indices in canonical order. -/
def applyWaves {NW W : Nat} (op : BvWgWaveOp NW W) :
    List (Fin NW) → BvWorkgroupState NW W → BvWorkgroupState NW W
  | [], st => st
  | w :: ws, st => applyWaves op ws (op.apply w st)

/-- Canonical lockstep execution of `prog` suffix. -/
def lockstepFrom {NW W : Nat} :
    List (BvWgProgramOp NW W) → BvWorkgroupState NW W → BvWorkgroupState NW W
  | [], st => st
  | .atomic op :: rest, st => lockstepFrom rest (applyWaves op (List.finRange NW) st)
  | .barrier :: rest, st => lockstepFrom rest st

/-- Canonical lockstep execution of slice `[lo, hi)` of `prog`. -/
def lockstepSlice {NW W : Nat} (prog : List (BvWgProgramOp NW W)) (lo hi : Nat)
    (st : BvWorkgroupState NW W) : BvWorkgroupState NW W :=
  lockstepFrom ((prog.take hi).drop lo) st

/-- Barrier-free slice invariant on `[lo, hi)`: every instruction in `[lo, hi)` is `.atomic`,
satisfies `WaveLocal`, and all distinct waves within `[lo, hi)` are pairwise footprint-disjoint. -/
def EpochDrfSlice {NW W : Nat} (prog : List (BvWgProgramOp NW W)) (lo hi : Nat) : Prop :=
  ∀ pc₁ pc₂, lo ≤ pc₁ → pc₁ < hi → lo ≤ pc₂ → pc₂ < hi →
    ∃ op₁ op₂,
      prog[pc₁]? = some (.atomic op₁) ∧
      prog[pc₂]? = some (.atomic op₂) ∧
      WaveLocal op₁ ∧ WaveLocal op₂ ∧
      (∀ w₁ w₂, w₁ ≠ w₂ → OpsDisjoint op₁ w₁ op₂ w₂)

/-- Whole-program Barrier-Epoch DRF: every contiguous barrier-free slice `[lo, hi)` is
`EpochDrfSlice`. -/
def BarrierDrfProg {NW W : Nat} (prog : List (BvWgProgramOp NW W)) : Prop :=
  ∀ lo hi, lo ≤ hi → hi ≤ prog.length →
    (∀ pc, lo ≤ pc → pc < hi → prog[pc]? ≠ some .barrier) →
    EpochDrfSlice prog lo hi

/-! ## 4. Commutation & Reduction Theorems: Asynchronous Interleaving ⇒ Lockstep -/

omit [OpLean.Lang.HwFp] in
private theorem asyncStep_pcs_mono {NW W : Nat} {prog : List (BvWgProgramOp NW W)}
    {s₁ s₂ : BvAsyncState NW W} (h : BvWgAsyncStep prog s₁ s₂) (w : Fin NW) :
    s₁.pcs w ≤ s₂.pcs w := by
  cases h with
  | waveStep w' op _ =>
      by_cases hw : w = w'
      · rw [hw]; simp [updatePc]
      · simp [updatePc, hw]
  | barrierStep pc _ hall =>
      rw [hall w]
      exact Nat.le_succ pc

omit [OpLean.Lang.HwFp] in
private theorem asyncExecN_pcs_mono {NW W : Nat} {prog : List (BvWgProgramOp NW W)}
    {n : Nat} {s₁ s₂ : BvAsyncState NW W} (h : BvWgAsyncExecN prog n s₁ s₂) (w : Fin NW) :
    s₁.pcs w ≤ s₂.pcs w := by
  induction h with
  | zero => exact Nat.le_refl _
  | succ hs _ ih => exact Nat.le_trans (asyncStep_pcs_mono hs w) ih

omit [OpLean.Lang.HwFp] in
private theorem asyncExecN_allAt_eq_zero {NW W : Nat} {prog : List (BvWgProgramOp NW W)}
    (hNw : 0 < NW) {hi m : Nat} {st : BvWorkgroupState NW W} {sF : BvAsyncState NW W}
    (hEnd : ∀ u, sF.pcs u = hi)
    (hExec : BvWgAsyncExecN prog m ⟨st, fun _ => hi⟩ sF) :
    m = 0 ∧ sF.wg = st := by
  cases m with
  | zero =>
      cases hExec
      exact ⟨rfl, rfl⟩
  | succ _ =>
      cases hExec with
      | succ hStep hRest =>
          let w0 : Fin NW := ⟨0, hNw⟩
          cases hStep with
          | waveStep w _ _ =>
              have hle : hi + 1 ≤ hi := by
                have h1 := asyncExecN_pcs_mono hRest w
                simpa [updatePc, hEnd w] using h1
              omega
          | barrierStep pc _ hall =>
              have hpc : pc = hi := (hall w0).symm
              have hle : hi + 1 ≤ hi := by
                have h1 := asyncExecN_pcs_mono hRest w0
                simpa [hpc, hEnd w0] using h1
              omega

omit [OpLean.Lang.HwFp] in
private theorem pull_waveStep_to_front {NW W : Nat} {prog : List (BvWgProgramOp NW W)}
    {lo hi : Nat} (hDrf : EpochDrfSlice prog lo hi)
    (hNoBar : ∀ pc, lo ≤ pc → pc < hi → prog[pc]? ≠ some .barrier)
    (w : Fin NW) {op₀ : BvWgWaveOp NW W} :
    ∀ (n : Nat) (s₁ sF : BvAsyncState NW W),
      (∀ u, lo ≤ s₁.pcs u) →
      (∀ u, sF.pcs u ≤ hi) →
      s₁.pcs w < hi →
      s₁.pcs w < sF.pcs w →
      prog[s₁.pcs w]? = some (.atomic op₀) →
      BvWgAsyncExecN prog (n + 1) s₁ sF →
      BvWgAsyncExecN prog n ⟨op₀.apply w s₁.wg, updatePc s₁.pcs w (s₁.pcs w + 1)⟩ sF := by
  intro n
  induction n with
  | zero =>
      intro s₁ sF hLo₁ _ hWlt hWFge hAt₀ hExec
      cases hExec with
      | succ hStep hRest =>
          cases hRest
          cases hStep with
          | waveStep w' op' hAt' =>
              by_cases hw : w' = w
              · subst hw
                rw [hAt'] at hAt₀
                have hOpEq : op' = op₀ := by cases hAt₀; rfl
                subst hOpEq
                exact BvWgAsyncExecN.zero _
              · have hEqW : s₁.pcs w = (updatePc s₁.pcs w' (s₁.pcs w' + 1)) w :=
                  (updatePc_ne s₁.pcs (s₁.pcs w' + 1) (Ne.symm hw)).symm
                dsimp only at hWFge
                rw [← hEqW] at hWFge
                exact False.elim (Nat.lt_irrefl _ hWFge)
          | barrierStep pc hBar hall =>
              have hle : lo ≤ pc := hall w ▸ hLo₁ w
              have hlt : pc < hi := hall w ▸ hWlt
              exact False.elim (hNoBar pc hle hlt hBar)
  | succ m ih =>
      intro s₁ sF hLo₁ hHiF hWlt hWFge hAt₀ hExec
      cases hExec with
      | succ hStep hRest =>
          cases hStep with
          | barrierStep pc hBar hall =>
              have hle : lo ≤ pc := hall w ▸ hLo₁ w
              have hlt : pc < hi := hall w ▸ hWlt
              exact False.elim (hNoBar pc hle hlt hBar)
          | waveStep w' op' hAt' =>
              by_cases hw : w' = w
              · subst hw
                rw [hAt'] at hAt₀
                have hOpEq : op' = op₀ := by cases hAt₀; rfl
                subst hOpEq
                exact hRest
              · have hLo₂ : ∀ u, lo ≤ (updatePc s₁.pcs w' (s₁.pcs w' + 1)) u := by
                  intro u
                  by_cases hu : u = w'
                  · rw [hu]; simp [updatePc]; exact Nat.le_succ_of_le (hLo₁ w')
                  · simp [updatePc, hu]; exact hLo₁ u
                have hw2Eq : (updatePc s₁.pcs w' (s₁.pcs w' + 1)) w = s₁.pcs w :=
                  updatePc_ne s₁.pcs (s₁.pcs w' + 1) (Ne.symm hw)
                have hRec := ih ⟨op'.apply w' s₁.wg, updatePc s₁.pcs w' (s₁.pcs w' + 1)⟩ sF
                  hLo₂ hHiF
                  (by dsimp only; rw [hw2Eq]; exact hWlt)
                  (by dsimp only; rw [hw2Eq]; exact hWFge)
                  (by dsimp only; rw [hw2Eq]; exact hAt₀)
                  hRest
                have hw'lt : s₁.pcs w' < hi := by
                  have h1 : (updatePc s₁.pcs w' (s₁.pcs w' + 1)) w' ≤ sF.pcs w' :=
                    asyncExecN_pcs_mono hRest w'
                  simp only [updatePc_self] at h1
                  have h2 := hHiF w'
                  omega
                obtain ⟨aOp₀, aOp', ha0, ha', hL₀, hL', hDisj⟩ :=
                  hDrf (s₁.pcs w) (s₁.pcs w') (hLo₁ w) hWlt (hLo₁ w') hw'lt
                rw [ha0] at hAt₀
                rw [ha'] at hAt'
                have hE₀ : aOp₀ = op₀ := by cases hAt₀; rfl
                have hE' : aOp' = op' := by cases hAt'; rfl
                have hCommWg :
                    op'.apply w' (op₀.apply w s₁.wg) = op₀.apply w (op'.apply w' s₁.wg) := by
                  rw [← hE₀, ← hE']
                  exact waveOp_commute hL₀ hL' (hDisj w w' (Ne.symm hw)) s₁.wg
                have hCommPc :
                    updatePc (updatePc s₁.pcs w (s₁.pcs w + 1)) w' (s₁.pcs w' + 1) =
                    updatePc (updatePc s₁.pcs w' (s₁.pcs w' + 1)) w (s₁.pcs w + 1) :=
                  updatePc_comm s₁.pcs (Ne.symm hw) (s₁.pcs w + 1) (s₁.pcs w' + 1)
                have hStepNext :
                    BvWgAsyncStep prog
                      ⟨op₀.apply w s₁.wg, updatePc s₁.pcs w (s₁.pcs w + 1)⟩
                      ⟨op₀.apply w (op'.apply w' s₁.wg),
                        updatePc (updatePc s₁.pcs w' (s₁.pcs w' + 1)) w (s₁.pcs w + 1)⟩ := by
                  have hAtW' : prog[(updatePc s₁.pcs w (s₁.pcs w + 1)) w']? = some (.atomic op') := by
                    rw [updatePc_ne s₁.pcs (s₁.pcs w + 1) hw, ← hE']
                    exact ha'
                  simpa [hCommWg, hCommPc, updatePc_ne s₁.pcs (s₁.pcs w + 1) hw] using
                    BvWgAsyncStep.waveStep
                      ⟨op₀.apply w s₁.wg, updatePc s₁.pcs w (s₁.pcs w + 1)⟩ w' op' hAtW'
                exact BvWgAsyncExecN.succ hStepNext (by simpa [hw2Eq] using hRec)

omit [OpLean.Lang.HwFp] in
private theorem pull_waveList_to_front {NW W : Nat} {prog : List (BvWgProgramOp NW W)}
    {lo hi : Nat} (hDrf : EpochDrfSlice prog lo hi)
    (hNoBar : ∀ pc, lo ≤ pc → pc < hi → prog[pc]? ≠ some .barrier)
    {pc : Nat} (hpcHi : pc < hi) {op : BvWgWaveOp NW W}
    (hAt : prog[pc]? = some (.atomic op)) :
    ∀ (ws : List (Fin NW)) (n : Nat) (wg : BvWorkgroupState NW W)
      (pcs : Fin NW → Nat) (sF : BvAsyncState NW W),
      ws.Nodup →
      (∀ w, w ∈ ws → pcs w = pc) →
      (∀ w, lo ≤ pcs w) →
      (∀ u, sF.pcs u = hi) →
      BvWgAsyncExecN prog n ⟨wg, pcs⟩ sF →
      ∃ n', n' ≤ n ∧
        BvWgAsyncExecN prog n'
          ⟨applyWaves op ws wg, fun w => if w ∈ ws then pc + 1 else pcs w⟩ sF := by
  intro ws
  induction ws with
  | nil =>
      intro n wg pcs sF _ _ _ _ hExec
      refine ⟨n, Nat.le_refl n, ?_⟩
      simpa [applyWaves] using hExec
  | cons w rest ih =>
      intro n wg pcs sF hNodup hInWs hLo hEnd hExec
      rw [List.nodup_cons] at hNodup
      have hwEq : pcs w = pc := hInWs w List.mem_cons_self
      have hWFge : pcs w < sF.pcs w := by rw [hwEq, hEnd w]; exact hpcHi
      cases n with
      | zero =>
          cases hExec
          dsimp only at hWFge
          exact False.elim (Nat.lt_irrefl _ hWFge)
      | succ m =>
          have hPulled := pull_waveStep_to_front hDrf hNoBar w m ⟨wg, pcs⟩ sF
            hLo (fun u => by rw [hEnd u]; exact Nat.le_refl hi)
            (by dsimp only; rw [hwEq]; exact hpcHi) hWFge (by dsimp only; rw [hwEq]; exact hAt) hExec
          have hLo' : ∀ u, lo ≤ updatePc pcs w (pcs w + 1) u := by
            intro u
            by_cases hu : u = w
            · rw [hu]; simp [updatePc]; exact Nat.le_succ_of_le (hLo w)
            · simp [updatePc, hu]; exact hLo u
          have hInRest : ∀ u, u ∈ rest → updatePc pcs w (pcs w + 1) u = pc := by
            intro u hu
            have hne : u ≠ w := fun h => hNodup.1 (h ▸ hu)
            rw [updatePc_ne pcs (pcs w + 1) hne]
            exact hInWs u (List.mem_cons_of_mem w hu)
          obtain ⟨n', hn'le, hRec⟩ := ih m (op.apply w wg) (updatePc pcs w (pcs w + 1)) sF
            hNodup.2 hInRest hLo' hEnd hPulled
          refine ⟨n', Nat.le_trans hn'le (Nat.le_succ m), ?_⟩
          have hPcEq :
              (fun u => if u ∈ rest then pc + 1 else updatePc pcs w (pcs w + 1) u) =
              (fun u => if u ∈ w :: rest then pc + 1 else pcs u) := by
            funext u
            by_cases huW : u = w
            · rw [huW]
              simp [hNodup.1, updatePc_self, hwEq]
            · simp [List.mem_cons, huW]
          rw [hPcEq] at hRec
          exact hRec

omit [OpLean.Lang.HwFp] in
private theorem drop_take_cons_of_getElem {α : Type} {xs : List α} {lo hi : Nat} {x : α}
    (hlt : lo < hi) (hHiLen : hi ≤ xs.length) (hGet : xs[lo]? = some x) :
    (xs.take hi).drop lo = x :: (xs.take hi).drop (lo + 1) := by
  have hloTake : lo < (xs.take hi).length := by simp [List.length_take]; omega
  have hTakeGet : (xs.take hi)[lo] = x := by
    have hq : (xs.take hi)[lo]? = some x := by
      rw [List.getElem?_take]
      simp [hlt, hGet]
    exact (List.getElem?_eq_some_iff.mp hq).2
  have hcons := List.drop_eq_getElem_cons (i := lo) (l := xs.take hi) hloTake
  rwa [hTakeGet] at hcons

omit [OpLean.Lang.HwFp] in
/-- For any barrier-free epoch `[lo, hi)` satisfying `EpochDrfSlice`, EVERY asynchronous
interleaving reaching `(pcs = fun _ => hi)` produces the exact same `BvWorkgroupState` as
`lockstepSlice prog lo hi st₀`. -/
theorem asyncEpoch_eq_lockstep {NW W : Nat} (prog : List (BvWgProgramOp NW W))
    (hNw : 0 < NW) {lo hi : Nat} (_ : lo ≤ hi) (hHiLen : hi ≤ prog.length)
    (hDrf : EpochDrfSlice prog lo hi)
    (hNoBar : ∀ pc, lo ≤ pc → pc < hi → prog[pc]? ≠ some .barrier)
    (n : Nat) (st₀ : BvWorkgroupState NW W) (sF : BvAsyncState NW W)
    (hEnd : ∀ u, sF.pcs u = hi)
    (hExec : BvWgAsyncExecN prog n ⟨st₀, fun _ => lo⟩ sF) :
    sF.wg = lockstepSlice prog lo hi st₀ := by
  have hAux :
      ∀ (k lo' : Nat), lo ≤ lo' → lo' + k = hi →
        ∀ (m : Nat) (st : BvWorkgroupState NW W),
          BvWgAsyncExecN prog m ⟨st, fun _ => lo'⟩ sF →
          sF.wg = lockstepSlice prog lo' hi st := by
    intro k
    induction k with
    | zero =>
        intro lo' _ hsum m st hEx
        have heq : lo' = hi := by omega
        subst heq
        have ⟨_, hwg⟩ := asyncExecN_allAt_eq_zero hNw hEnd hEx
        rw [hwg]
        simp [lockstepSlice, lockstepFrom]
    | succ k' ih =>
        intro lo' hlo' hsum m st hEx
        have hlt : lo' < hi := by omega
        have hDrf' : EpochDrfSlice prog lo' hi :=
          fun p1 p2 hp1 hp1h hp2 hp2h => hDrf p1 p2 (by omega) hp1h (by omega) hp2h
        have hNoBar' : ∀ pc, lo' ≤ pc → pc < hi → prog[pc]? ≠ some .barrier :=
          fun pc hp1 hp2 => hNoBar pc (by omega) hp2
        obtain ⟨op, _, hAt, _⟩ := hDrf lo' lo' hlo' hlt hlo' hlt
        obtain ⟨m', _, hPost⟩ := pull_waveList_to_front hDrf' hNoBar'
          hlt hAt (List.finRange NW) m st (fun _ => lo') sF
          (List.nodup_finRange NW) (fun _ _ => rfl) (fun _ => Nat.le_refl _) hEnd hEx
        have hPcAll : (fun w : Fin NW => if w ∈ List.finRange NW then lo' + 1 else lo') =
            (fun _ => lo' + 1) := by
          funext w
          simp [List.mem_finRange]
        rw [hPcAll] at hPost
        have hRec := ih (lo' + 1) (by omega) (by omega) m' (applyWaves op (List.finRange NW) st) hPost
        rw [hRec]
        unfold lockstepSlice
        rw [drop_take_cons_of_getElem hlt hHiLen hAt]
        rfl
  exact hAux (hi - lo) lo (Nat.le_refl lo) (by omega) n st₀ hExec

/-! ## 5. Multi-Barrier Reduction Theorem (`bvWgBarrierDrf_reduces_async_to_lockstep`) -/

private def findBarrierIn {NW W : Nat} (prog : List (BvWgProgramOp NW W)) : Nat → Nat → Option Nat
  | _, 0 => none
  | lo, k + 1 =>
      match prog[lo]? with
      | some .barrier => some lo
      | _ => findBarrierIn prog (lo + 1) k

omit [OpLean.Lang.HwFp] in
private theorem findBarrierIn_spec {NW W : Nat} (prog : List (BvWgProgramOp NW W)) :
    ∀ k lo, lo + k ≤ prog.length →
      match findBarrierIn prog lo k with
      | none => ∀ pc, lo ≤ pc → pc < lo + k → prog[pc]? ≠ some .barrier
      | some b => lo ≤ b ∧ b < lo + k ∧ prog[b]? = some .barrier ∧
                  (∀ pc, lo ≤ pc → pc < b → prog[pc]? ≠ some .barrier) := by
  intro k
  induction k with
  | zero =>
      intro lo _
      simp only [findBarrierIn]
      intro pc h1 h2
      omega
  | succ k' ih =>
      intro lo hlen
      unfold findBarrierIn
      cases hGet : prog[lo]? with
      | none =>
          have hSub := ih (lo + 1) (by omega)
          cases hf : findBarrierIn prog (lo + 1) k' with
          | none =>
              rw [hf] at hSub
              intro pc h1 h2
              by_cases hpc : pc = lo
              · subst hpc; simp [hGet]
              · exact hSub pc (by omega) (by omega)
          | some b =>
              rw [hf] at hSub
              refine ⟨by omega, by omega, hSub.2.2.1, ?_⟩
              intro pc h1 h2
              by_cases hpc : pc = lo
              · subst hpc; simp [hGet]
              · exact hSub.2.2.2 pc (by omega) h2
      | some inst =>
          cases inst with
          | atomic op =>
              have hSub := ih (lo + 1) (by omega)
              cases hf : findBarrierIn prog (lo + 1) k' with
              | none =>
                  rw [hf] at hSub
                  intro pc h1 h2
                  by_cases hpc : pc = lo
                  · subst hpc; simp [hGet]
                  · exact hSub pc (by omega) (by omega)
              | some b =>
                  rw [hf] at hSub
                  refine ⟨by omega, by omega, hSub.2.2.1, ?_⟩
                  intro pc h1 h2
                  by_cases hpc : pc = lo
                  · subst hpc; simp [hGet]
                  · exact hSub.2.2.2 pc (by omega) h2
          | barrier =>
              refine ⟨Nat.le_refl lo, by omega, hGet, ?_⟩
              intro pc h1 h2
              omega

omit [OpLean.Lang.HwFp] in
private theorem split_at_first_barrier {NW W : Nat} (prog : List (BvWgProgramOp NW W))
    (hNw : 0 < NW) {lo b : Nat} (_ : lo ≤ b) (hbHi : b < prog.length)
    (hBar : prog[b]? = some .barrier)
    (hNoBar : ∀ pc, lo ≤ pc → pc < b → prog[pc]? ≠ some .barrier) :
    ∀ (n : Nat) (s₁ sF : BvAsyncState NW W),
      (∀ u, lo ≤ s₁.pcs u) →
      (∀ u, s₁.pcs u ≤ b) →
      (∀ u, sF.pcs u = prog.length) →
      BvWgAsyncExecN prog n s₁ sF →
      ∃ stMid n₁ n₂,
        n₁ + 1 + n₂ = n ∧
        BvWgAsyncExecN prog n₁ s₁ ⟨stMid, fun _ => b⟩ ∧
        BvWgAsyncExecN prog n₂ ⟨stMid, fun _ => b + 1⟩ sF := by
  intro n
  induction n with
  | zero =>
      intro s₁ sF _ hLe hEnd hEx
      cases hEx
      let w0 : Fin NW := ⟨0, hNw⟩
      have h1 := hLe w0
      have h2 := hEnd w0
      omega
  | succ m ih =>
      intro s₁ sF hGe hLe hEnd hEx
      cases hEx with
      | succ hStep hRest =>
          cases hStep with
          | barrierStep pc hBarPc hall =>
              let w0 : Fin NW := ⟨0, hNw⟩
              have hPcEq : pc = b := by
                have h1 : lo ≤ pc := hall w0 ▸ hGe w0
                have h2 : pc ≤ b := hall w0 ▸ hLe w0
                if hEq : pc = b then exact hEq
                else exact False.elim (hNoBar pc h1 (by omega) hBarPc)
              subst hPcEq
              have hsPc : s₁.pcs = fun _ => pc := by funext u; exact hall u
              have hRest' : BvWgAsyncExecN prog m ⟨s₁.wg, fun _ => pc + 1⟩ sF := hRest
              have hs1Eq : ⟨s₁.wg, fun _ => pc⟩ = s₁ := by
                cases s₁; simp only [BvAsyncState.mk.injEq, true_and]; exact hsPc.symm
              refine ⟨s₁.wg, 0, m, by omega, ?_, hRest'⟩
              rw [hs1Eq]
              exact BvWgAsyncExecN.zero s₁
          | waveStep w op hAt =>
              have hwLt : s₁.pcs w < b := by
                have h1 := hLe w
                if h : s₁.pcs w < b then exact h
                else
                  have heq : s₁.pcs w = b := by omega
                  rw [heq, hBar] at hAt
                  cases hAt
              have hGe' : ∀ u, lo ≤ updatePc s₁.pcs w (s₁.pcs w + 1) u := by
                intro u
                by_cases hu : u = w
                · rw [hu]; simp [updatePc]; exact Nat.le_succ_of_le (hGe w)
                · simp [updatePc, hu]; exact hGe u
              have hLe' : ∀ u, updatePc s₁.pcs w (s₁.pcs w + 1) u ≤ b := by
                intro u
                by_cases hu : u = w
                · rw [hu]; simp [updatePc]; omega
                · simp [updatePc, hu]; exact hLe u
              obtain ⟨stMid, n₁, n₂, hSum, hPre, hPost⟩ :=
                ih ⟨op.apply w s₁.wg, updatePc s₁.pcs w (s₁.pcs w + 1)⟩ sF hGe' hLe' hEnd hRest
              refine ⟨stMid, n₁ + 1, n₂, by omega,
                BvWgAsyncExecN.succ (BvWgAsyncStep.waveStep s₁ w op hAt) hPre, hPost⟩

omit [OpLean.Lang.HwFp] in
private theorem lockstepSlice_split_at_barrier {NW W : Nat} (prog : List (BvWgProgramOp NW W))
    {lo b : Nat} (hle : lo ≤ b) (hbHi : b < prog.length) (hBar : prog[b]? = some .barrier)
    (st : BvWorkgroupState NW W) :
    lockstepFrom (prog.drop lo) st =
      lockstepFrom (prog.drop (b + 1)) (lockstepSlice prog lo b st) := by
  have hAux : ∀ k lo' (st' : BvWorkgroupState NW W), lo' + k = b →
      lockstepFrom (prog.drop lo') st' =
        lockstepFrom (prog.drop (b + 1)) (lockstepSlice prog lo' b st') := by
    intro k
    induction k with
    | zero =>
        intro lo' st' hsum
        have heq : lo' = b := by omega
        subst heq
        have hbVal : prog[lo'] = BvWgProgramOp.barrier := (List.getElem?_eq_some_iff.mp hBar).2
        have hcons : prog.drop lo' = .barrier :: prog.drop (lo' + 1) := by
          have := List.drop_eq_getElem_cons (i := lo') (l := prog) hbHi
          rwa [hbVal] at this
        rw [lockstepSlice]
        simp [lockstepFrom, hcons]
    | succ k' ih =>
        intro lo' st' hsum
        have hlt : lo' < b := by omega
        have hloLen : lo' < prog.length := by omega
        have hdropCons : prog.drop lo' = prog[lo'] :: prog.drop (lo' + 1) :=
          List.drop_eq_getElem_cons hloLen
        have hsliceCons : (prog.take b).drop lo' = prog[lo'] :: (prog.take b).drop (lo' + 1) :=
          drop_take_cons_of_getElem hlt (Nat.le_of_lt hbHi) (List.getElem?_eq_getElem hloLen)
        cases hInst : prog[lo'] with
        | barrier =>
            rw [hdropCons, hInst, lockstepSlice, hsliceCons, hInst]
            simp only [lockstepFrom]
            exact ih (lo' + 1) st' (by omega)
        | atomic op =>
            rw [hdropCons, hInst, lockstepSlice, hsliceCons, hInst]
            simp only [lockstepFrom]
            exact ih (lo' + 1) (applyWaves op (List.finRange NW) st') (by omega)
  exact hAux (b - lo) lo st (by omega)

omit [OpLean.Lang.HwFp] in
/-- Inductive suffix form of the Barrier-Epoch DRF Reduction Theorem. -/
private theorem bvWgBarrierDrf_reduces_asyncN_bound {NW W : Nat} (prog : List (BvWgProgramOp NW W))
    (hNw : 0 < NW) (hDrf : BarrierDrfProg prog) :
    ∀ (bound rem lo n : Nat) (st : BvWorkgroupState NW W) (sF : BvAsyncState NW W),
      rem ≤ bound →
      lo + rem = prog.length →
      (∀ u, sF.pcs u = prog.length) →
      BvWgAsyncExecN prog n ⟨st, fun _ => lo⟩ sF →
      sF.wg = lockstepFrom (prog.drop lo) st := by
  intro bound
  induction bound with
  | zero =>
      intro rem lo n st sF hLe hSum hEnd hEx
      have hRem0 : rem = 0 := by omega
      subst hRem0
      have hLoEnd : lo = prog.length := by omega
      subst hLoEnd
      have ⟨_, hwg⟩ := asyncExecN_allAt_eq_zero hNw hEnd hEx
      rw [hwg]
      simp [lockstepFrom]
  | succ bnd ih =>
      intro rem lo n st sF hLe hSum hEnd hEx
      have hSpec := findBarrierIn_spec prog rem lo (by omega)
      cases hf : findBarrierIn prog lo rem with
      | none =>
          rw [hf] at hSpec
          have hNoBar : ∀ pc, lo ≤ pc → pc < prog.length → prog[pc]? ≠ some .barrier := by
            intro pc hp1 hp2
            exact hSpec pc hp1 (by omega)
          have hEq := asyncEpoch_eq_lockstep prog hNw (by omega) (Nat.le_refl prog.length)
            (hDrf lo prog.length (by omega) (Nat.le_refl _) hNoBar) hNoBar n st sF hEnd hEx
          rw [hEq, lockstepSlice, List.take_length]
      | some b =>
          rw [hf] at hSpec
          rcases hSpec with ⟨hbLo, hbHi, hBar, hNoBar⟩
          have hbLen : b < prog.length := by omega
          obtain ⟨stMid, n₁, n₂, _, hPre, hPost⟩ :=
            split_at_first_barrier prog hNw hbLo hbLen hBar hNoBar n ⟨st, fun _ => lo⟩ sF
              (fun _ => Nat.le_refl lo) (fun _ => hbLo) hEnd hEx
          have hMidEq := asyncEpoch_eq_lockstep prog hNw hbLo (Nat.le_of_lt hbLen)
            (hDrf lo b hbLo (Nat.le_of_lt hbLen) hNoBar) hNoBar n₁ st ⟨stMid, fun _ => b⟩
            (fun _ => rfl) hPre
          dsimp only at hMidEq
          let rem' := prog.length - (b + 1)
          have hRemLe : rem' ≤ bnd := by omega
          have hPostEq := ih rem' (b + 1) n₂ stMid sF hRemLe (by omega) hEnd hPost
          rw [hPostEq, hMidEq, ← lockstepSlice_split_at_barrier prog hbLo hbLen hBar st]

omit [OpLean.Lang.HwFp] in
/-- **Barrier-Epoch DRF Reduction Theorem**:
For any workgroup program `prog` (`0 < NW`) whose barrier-free epochs satisfy `BarrierDrfProg`,
**every** complete fine-grained asynchronous execution `BvWgAsyncExec prog ⟨st₀, fun _ => 0⟩ ⟨stF, fun _ => prog.length⟩`
produces the **exact same** post-state as canonical lockstep execution `lockstepFrom prog st₀`. -/
theorem bvWgBarrierDrf_reduces_async_to_lockstep {NW W : Nat}
    (prog : List (BvWgProgramOp NW W)) (hNw : 0 < NW) (hDrf : BarrierDrfProg prog)
    (st₀ stF : BvWorkgroupState NW W)
    (hExec : BvWgAsyncExec prog ⟨st₀, fun _ => 0⟩ ⟨stF, fun _ => prog.length⟩) :
    stF = lockstepFrom prog st₀ := by
  obtain ⟨n, hn⟩ := bvWgAsyncExec_iff_existsN.mp hExec
  have hRes := bvWgBarrierDrf_reduces_asyncN_bound prog hNw hDrf prog.length prog.length 0 n st₀
    ⟨stF, fun _ => prog.length⟩ (Nat.le_refl _) (Nat.zero_add _) (fun _ => rfl) hn
  simpa using hRes

/-! ## 6. Negative Counterexample: Omitting `s_barrier` Causes Asynchronous Race -/

/-- Wave 0 writes `0xDEADBEEF#32` to `lds[0]`; Wave 1 reads `lds[0]` into its VGPR `r0`. -/
def writeSmem0Wave0 : BvWgWaveOp 2 32 where
  apply w st :=
    if w = (0 : Fin 2) then
      { st with lds := fun a => if a = 0 then 0xDEADBEEF#32 else st.lds a }
    else st
  readSmem _ _ := False
  writeSmem w a := w = 0 ∧ a = 0
  readGmem _ _ := False
  writeGmem _ _ := False

def readSmem0ToV0Wave1 : BvWgWaveOp 2 32 where
  apply w st :=
    if w = (1 : Fin 2) then
      { st with
        waves := fun u =>
          if u = (1 : Fin 2) then
            let old := st.waves 1
            { old with vgprs := fun l r => if r = 0 then st.lds 0 else old.vgprs l r }
          else st.waves u }
    else st
  readSmem w a := w = 1 ∧ a = 0
  writeSmem _ _ := False
  readGmem _ _ := False
  writeGmem _ _ := False

def buggyNoBarrierProg : List (BvWgProgramOp 2 32) :=
  [.atomic writeSmem0Wave0, .atomic readSmem0ToV0Wave1]

def fixedWithBarrierProg : List (BvWgProgramOp 2 32) :=
  [.atomic writeSmem0Wave0, .barrier, .atomic readSmem0ToV0Wave1]

def raceInitPriv : BvWavePriv 32 where
  sgprs _ := 0#32
  vgprs _ _ := 0#32
  agprs _ _ := 0#32
  scc := false

def raceInitState : BvWorkgroupState 2 32 where
  hbm _ := 0#32
  lds _ := 0#32
  kernarg _ := 0#32
  waves _ := raceInitPriv

omit [OpLean.Lang.HwFp] in
private theorem writeSmem0Wave0_local : WaveLocal writeSmem0Wave0 := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro w st; by_cases hw : w = 0 <;> simp [writeSmem0Wave0, hw]
  · intro w w' st _; by_cases hw : w = 0 <;> simp [writeSmem0Wave0, hw]
  · intro w st a hnw
    by_cases hw : w = 0
    · have hne : a ≠ 0 := fun ha => hnw ⟨hw, ha⟩
      simp [writeSmem0Wave0, hw, hne]
    · simp [writeSmem0Wave0, hw]
  · intro w st a _; by_cases hw : w = 0 <;> simp [writeSmem0Wave0, hw]
  · intro w st₁ st₂ _ hw _ _
    by_cases hw0 : w = 0
    · subst hw0
      refine ⟨by simpa [writeSmem0Wave0] using hw, ?_, fun _ h => False.elim h⟩
      intro a haMem
      have ha0 : a = 0 := haMem.2
      subst ha0
      simp [writeSmem0Wave0]
    · refine ⟨by simpa [writeSmem0Wave0, hw0] using hw,
        fun _ h => False.elim (hw0 h.1), fun _ h => False.elim h⟩

omit [OpLean.Lang.HwFp] in
private theorem readSmem0ToV0Wave1_local : WaveLocal readSmem0ToV0Wave1 := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro w st; by_cases hw : w = 1 <;> simp [readSmem0ToV0Wave1, hw]
  · intro w w' st hne
    by_cases hw : w = 1
    · subst hw
      simp [readSmem0ToV0Wave1, hne]
    · simp [readSmem0ToV0Wave1, hw]
  · intro w st a _; by_cases hw : w = 1 <;> simp [readSmem0ToV0Wave1, hw]
  · intro w st a _; by_cases hw : w = 1 <;> simp [readSmem0ToV0Wave1, hw]
  · intro w st₁ st₂ _ hw hs _
    by_cases hw1 : w = 1
    · subst hw1
      refine ⟨?_, fun _ h => False.elim h, fun _ h => False.elim h⟩
      have hlds0 : st₁.lds 0 = st₂.lds 0 := hs 0 ⟨rfl, rfl⟩
      simp only [readSmem0ToV0Wave1, ↓reduceIte, hlds0, hw]
    · refine ⟨by simpa [readSmem0ToV0Wave1, hw1] using hw,
        fun _ h => False.elim h, fun _ h => False.elim h⟩

omit [OpLean.Lang.HwFp] in
private theorem fin2_fun_ext {α : Type} {f g : Fin 2 → α}
    (h0 : f 0 = g 0) (h1 : f 1 = g 1) : f = g := by
  funext u
  match u with
  | ⟨0, _⟩ => exact h0
  | ⟨1, _⟩ => exact h1

omit [OpLean.Lang.HwFp] in
/-- **Negative Missing-Barrier Counterexample**: without `.barrier` between a cross-wave LDS
write and read, `BvWgAsyncExec` permits two valid asynchronous schedules from the same initial
state that terminate in **strictly different** workgroup states (`vgprs 0` is `0xDEADBEEF` vs `0`). -/
theorem missingBarrier_async_race :
    ∃ st₁ st₂ : BvWorkgroupState 2 32,
      BvWgAsyncExec buggyNoBarrierProg ⟨raceInitState, fun _ => 0⟩ ⟨st₁, fun _ => 2⟩ ∧
      BvWgAsyncExec buggyNoBarrierProg ⟨raceInitState, fun _ => 0⟩ ⟨st₂, fun _ => 2⟩ ∧
      st₁ ≠ st₂ := by
  let s0 := raceInitState
  let p00 : Fin 2 → Nat := fun _ => 0
  let p10 : Fin 2 → Nat := updatePc p00 0 1
  let p20 : Fin 2 → Nat := updatePc p10 0 2
  let p21 : Fin 2 → Nat := updatePc p20 1 1
  let p01 : Fin 2 → Nat := updatePc p00 1 1
  let p02 : Fin 2 → Nat := updatePc p01 1 2
  let p12 : Fin 2 → Nat := updatePc p02 0 1
  let st1_1 := writeSmem0Wave0.apply 0 s0
  let st1_2 := readSmem0ToV0Wave1.apply 0 st1_1
  let st1_3 := writeSmem0Wave0.apply 1 st1_2
  let st1_4 := readSmem0ToV0Wave1.apply 1 st1_3
  let st2_1 := writeSmem0Wave0.apply 1 s0
  let st2_2 := readSmem0ToV0Wave1.apply 1 st2_1
  let st2_3 := writeSmem0Wave0.apply 0 st2_2
  let st2_4 := readSmem0ToV0Wave1.apply 0 st2_3
  have hpEnd1 : updatePc p21 1 2 = (fun _ => 2) :=
    fin2_fun_ext (by simp [p21, p20, p10, p00, updatePc]) (by simp [updatePc])
  have hpEnd2 : updatePc p12 0 2 = (fun _ => 2) :=
    fin2_fun_ext (by simp [updatePc]) (by simp [p12, p02, p01, p00, updatePc])
  refine ⟨st1_4, st2_4, ?_, ?_, ?_⟩
  · refine BvWgAsyncExec.step (BvWgAsyncStep.waveStep (prog := buggyNoBarrierProg) ⟨s0, p00⟩ 0 writeSmem0Wave0 rfl) ?_
    refine BvWgAsyncExec.step (BvWgAsyncStep.waveStep (prog := buggyNoBarrierProg) ⟨st1_1, p10⟩ 0 readSmem0ToV0Wave1 (by simp [p10, p00, buggyNoBarrierProg])) ?_
    refine BvWgAsyncExec.step (BvWgAsyncStep.waveStep (prog := buggyNoBarrierProg) ⟨st1_2, p20⟩ 1 writeSmem0Wave0 (by simp [p20, p10, p00, updatePc, buggyNoBarrierProg])) ?_
    have h4 := BvWgAsyncStep.waveStep (prog := buggyNoBarrierProg) ⟨st1_3, p21⟩ 1 readSmem0ToV0Wave1 (by simp [p21, buggyNoBarrierProg])
    exact BvWgAsyncExec.step (by simpa [p21, p20, p10, p00, updatePc, hpEnd1] using h4) (BvWgAsyncExec.refl _)
  · refine BvWgAsyncExec.step (BvWgAsyncStep.waveStep (prog := buggyNoBarrierProg) ⟨s0, p00⟩ 1 writeSmem0Wave0 rfl) ?_
    refine BvWgAsyncExec.step (BvWgAsyncStep.waveStep (prog := buggyNoBarrierProg) ⟨st2_1, p01⟩ 1 readSmem0ToV0Wave1 (by simp [p01, p00, buggyNoBarrierProg])) ?_
    refine BvWgAsyncExec.step (BvWgAsyncStep.waveStep (prog := buggyNoBarrierProg) ⟨st2_2, p02⟩ 0 writeSmem0Wave0 (by simp [p02, p01, p00, updatePc, buggyNoBarrierProg])) ?_
    have h4 := BvWgAsyncStep.waveStep (prog := buggyNoBarrierProg) ⟨st2_3, p12⟩ 0 readSmem0ToV0Wave1 (by simp [p12, buggyNoBarrierProg])
    exact BvWgAsyncExec.step (by simpa [p12, p02, p01, p00, updatePc, hpEnd2] using h4) (BvWgAsyncExec.refl _)
  · intro hEq
    have hVal : (st1_4.waves 1).vgprs 0 0 = (st2_4.waves 1).vgprs 0 0 := by rw [hEq]
    have hL : (st1_4.waves 1).vgprs 0 0 = 0xDEADBEEF#32 := by decide
    have hR : (st2_4.waves 1).vgprs 0 0 = 0#32 := by decide
    rw [hL, hR] at hVal
    exact absurd hVal (by decide)

omit [OpLean.Lang.HwFp] in
theorem fixedWithBarrier_drf : BarrierDrfProg fixedWithBarrierProg := by
  intro lo hi hlo hhi hNoBar pc₁ pc₂ hp1l hp1h hp2l hp2h
  have hnot1LoHi : ¬ (lo ≤ 1 ∧ 1 < hi) := by
    rintro ⟨h1, h2⟩; exact hNoBar 1 h1 h2 rfl
  have hCases : (hi ≤ 1) ∨ (2 ≤ lo ∧ hi ≤ 3) := by
    have hlen : fixedWithBarrierProg.length = 3 := rfl
    omega
  rcases hCases with h1 | ⟨h2l, h3r⟩
  · have hpc1 : pc₁ = 0 := by omega
    have hpc2 : pc₂ = 0 := by omega
    subst hpc1; subst hpc2
    refine ⟨writeSmem0Wave0, writeSmem0Wave0, rfl, rfl,
      writeSmem0Wave0_local, writeSmem0Wave0_local, ?_⟩
    intro w₁ w₂ hne
    refine ⟨hne, ?_, ?_, fun _ h => h.1.elim, fun _ h => h.1.elim⟩
    · intro a ⟨⟨hw1, _⟩, hrw⟩
      rcases hrw with h | ⟨hw2, _⟩
      · exact h
      · exact False.elim (hne (hw1.trans hw2.symm))
    · intro a ⟨⟨hw2, _⟩, hrw⟩
      rcases hrw with h | ⟨hw1, _⟩
      · exact h
      · exact False.elim (hne (hw1.trans hw2.symm))
  · have hpc1 : pc₁ = 2 := by omega
    have hpc2 : pc₂ = 2 := by omega
    subst hpc1; subst hpc2
    refine ⟨readSmem0ToV0Wave1, readSmem0ToV0Wave1, rfl, rfl,
      readSmem0ToV0Wave1_local, readSmem0ToV0Wave1_local, ?_⟩
    intro w₁ w₂ hne
    exact ⟨hne, fun _ h => h.1.elim, fun _ h => h.1.elim, fun _ h => h.1.elim, fun _ h => h.1.elim⟩

omit [OpLean.Lang.HwFp] in
/-- Restoring `.barrier` between the cross-wave write and read forces **all** asynchronous
schedules to terminate in the deterministic lockstep state (`vgprs 0 = 0xDEADBEEF#32`). -/
theorem withBarrier_async_deterministic (stF : BvWorkgroupState 2 32)
    (hExec : BvWgAsyncExec fixedWithBarrierProg ⟨raceInitState, fun _ => 0⟩ ⟨stF, fun _ => 3⟩) :
    stF = lockstepFrom fixedWithBarrierProg raceInitState ∧
    (stF.waves 1).vgprs 0 0 = 0xDEADBEEF#32 := by
  have hDet := bvWgBarrierDrf_reduces_async_to_lockstep
    fixedWithBarrierProg (by decide) fixedWithBarrier_drf raceInitState stF hExec
  refine ⟨hDet, ?_⟩
  rw [hDet]
  decide

/-! ## 7. Invariant-Relative Asynchronous DRF Reduction (`WaveLocalOn`, `BarrierDrfProgOn`) -/

/-- Invariant-relative wave-locality contract: `op.apply w` preserves `Inv` and behaves
locally/within its declared shared-memory footprints on all states satisfying `Inv`. This allows
physical address-register-indexed memory instructions (whose safe footprints depend on register
invariants) to instantiate asynchronous DRF epoch reduction cleanly. -/
def WaveLocalOn {NW W : Nat} (Inv : BvWorkgroupState NW W → Prop)
    (op : BvWgWaveOp NW W) : Prop :=
  (∀ w st, Inv st → Inv (op.apply w st)) ∧
  (∀ w st, Inv st → (op.apply w st).kernarg = st.kernarg) ∧
  (∀ w w' st, Inv st → w' ≠ w → (op.apply w st).waves w' = st.waves w') ∧
  (∀ w st a, Inv st → ¬ op.writeSmem w a → (op.apply w st).lds a = st.lds a) ∧
  (∀ w st a, Inv st → ¬ op.writeGmem w a → (op.apply w st).hbm a = st.hbm a) ∧
  (∀ w st₁ st₂, Inv st₁ → Inv st₂ →
    st₁.kernarg = st₂.kernarg →
    st₁.waves w = st₂.waves w →
    (∀ a, op.readSmem w a → st₁.lds a = st₂.lds a) →
    (∀ a, op.readGmem w a → st₁.hbm a = st₂.hbm a) →
    (op.apply w st₁).waves w = (op.apply w st₂).waves w ∧
    (∀ a, op.writeSmem w a → (op.apply w st₁).lds a = (op.apply w st₂).lds a) ∧
    (∀ a, op.writeGmem w a → (op.apply w st₁).hbm a = (op.apply w st₂).hbm a))

omit [OpLean.Lang.HwFp] in
theorem waveLocal_to_on {NW W : Nat} {op : BvWgWaveOp NW W} (h : WaveLocal op) :
    WaveLocalOn (fun _ => True) op :=
  ⟨fun _ _ _ => trivial, fun w st _ => h.1 w st, fun w w' st _ hne => h.2.1 w w' st hne,
   fun w st a _ hnw => h.2.2.1 w st a hnw, fun w st a _ hnw => h.2.2.2.1 w st a hnw,
   fun w st₁ st₂ _ _ => h.2.2.2.2 w st₁ st₂⟩

omit [OpLean.Lang.HwFp] in
theorem waveOp_commute_on {NW W : Nat} {Inv : BvWorkgroupState NW W → Prop}
    {op₁ op₂ : BvWgWaveOp NW W} {w₁ w₂ : Fin NW}
    (hL₁ : WaveLocalOn Inv op₁) (hL₂ : WaveLocalOn Inv op₂) (hDisj : OpsDisjoint op₁ w₁ op₂ w₂)
    {st : BvWorkgroupState NW W} (hInv : Inv st) :
    op₂.apply w₂ (op₁.apply w₁ st) = op₁.apply w₁ (op₂.apply w₂ st) := by
  rcases hL₁ with ⟨hI₁, hK₁, hW₁, hS₁, hG₁, hDep₁⟩
  rcases hL₂ with ⟨hI₂, hK₂, hW₂, hS₂, hG₂, hDep₂⟩
  rcases hDisj with ⟨hwNe, hSS₁, hSS₂, hGG₁, hGG₂⟩
  have hInv1 : Inv (op₁.apply w₁ st) := hI₁ w₁ st hInv
  have hInv2 : Inv (op₂.apply w₂ st) := hI₂ w₂ st hInv
  have h12_eq := hDep₂ w₂ (op₁.apply w₁ st) st hInv1 hInv
    (hK₁ w₁ st hInv)
    (hW₁ w₁ w₂ st hInv hwNe.symm)
    (fun a ha => hS₁ w₁ st a hInv (fun hw => hSS₁ a ⟨hw, Or.inl ha⟩))
    (fun a ha => hG₁ w₁ st a hInv (fun hw => hGG₁ a ⟨hw, Or.inl ha⟩))
  have h21_eq := hDep₁ w₁ (op₂.apply w₂ st) st hInv2 hInv
    (hK₂ w₂ st hInv)
    (hW₂ w₂ w₁ st hInv hwNe)
    (fun a ha => hS₂ w₂ st a hInv (fun hw => hSS₂ a ⟨hw, Or.inl ha⟩))
    (fun a ha => hG₂ w₂ st a hInv (fun hw => hGG₂ a ⟨hw, Or.inl ha⟩))
  apply BvWorkgroupState.ext_fields
  · funext a
    by_cases ha2 : op₂.writeGmem w₂ a
    · have ha1 : ¬ op₁.writeGmem w₁ a := fun h => hGG₁ a ⟨h, Or.inr ha2⟩
      rw [h12_eq.2.2 a ha2, hG₁ w₁ (op₂.apply w₂ st) a hInv2 ha1]
    · by_cases ha1 : op₁.writeGmem w₁ a
      · rw [hG₂ w₂ (op₁.apply w₁ st) a hInv1 ha2, h21_eq.2.2 a ha1]
      · rw [hG₂ w₂ _ a hInv1 ha2, hG₁ w₁ _ a hInv ha1,
            hG₁ w₁ _ a hInv2 ha1, hG₂ w₂ _ a hInv ha2]
  · funext a
    by_cases ha2 : op₂.writeSmem w₂ a
    · have ha1 : ¬ op₁.writeSmem w₁ a := fun h => hSS₁ a ⟨h, Or.inr ha2⟩
      rw [h12_eq.2.1 a ha2, hS₁ w₁ (op₂.apply w₂ st) a hInv2 ha1]
    · by_cases ha1 : op₁.writeSmem w₁ a
      · rw [hS₂ w₂ (op₁.apply w₁ st) a hInv1 ha2, h21_eq.2.1 a ha1]
      · rw [hS₂ w₂ _ a hInv1 ha2, hS₁ w₁ _ a hInv ha1,
            hS₁ w₁ _ a hInv2 ha1, hS₂ w₂ _ a hInv ha2]
  · rw [hK₂ w₂ _ hInv1, hK₁ w₁ st hInv, hK₁ w₁ _ hInv2, hK₂ w₂ st hInv]
  · funext w
    by_cases hw2 : w = w₂
    · rw [hw2, h12_eq.1, hW₁ w₁ w₂ _ hInv2 hwNe.symm]
    · by_cases hw1 : w = w₁
      · rw [hw1, hW₂ w₂ w₁ _ hInv1 hwNe, h21_eq.1]
      · rw [hW₂ w₂ w _ hInv1 hw2, hW₁ w₁ w _ hInv hw1,
            hW₁ w₁ w _ hInv2 hw1, hW₂ w₂ w _ hInv hw2]

/-- Invariant-relative barrier-free slice DRF invariant on `[lo, hi)`. -/
def EpochDrfSliceOn {NW W : Nat} (Inv : BvWorkgroupState NW W → Prop)
    (prog : List (BvWgProgramOp NW W)) (lo hi : Nat) : Prop :=
  ∀ pc₁ pc₂, lo ≤ pc₁ → pc₁ < hi → lo ≤ pc₂ → pc₂ < hi →
    ∃ op₁ op₂,
      prog[pc₁]? = some (.atomic op₁) ∧
      prog[pc₂]? = some (.atomic op₂) ∧
      WaveLocalOn Inv op₁ ∧ WaveLocalOn Inv op₂ ∧
      (∀ w₁ w₂, w₁ ≠ w₂ → OpsDisjoint op₁ w₁ op₂ w₂)

/-- Whole-program invariant-relative Barrier-Epoch DRF. -/
def BarrierDrfProgOn {NW W : Nat} (Inv : BvWorkgroupState NW W → Prop)
    (prog : List (BvWgProgramOp NW W)) : Prop :=
  ∀ lo hi, lo ≤ hi → hi ≤ prog.length →
    (∀ pc, lo ≤ pc → pc < hi → prog[pc]? ≠ some .barrier) →
    EpochDrfSliceOn Inv prog lo hi

omit [OpLean.Lang.HwFp] in
private theorem applyWaves_inv {NW W : Nat} {Inv : BvWorkgroupState NW W → Prop}
    {op : BvWgWaveOp NW W} (hLoc : WaveLocalOn Inv op) :
    ∀ (ws : List (Fin NW)) {st : BvWorkgroupState NW W}, Inv st → Inv (applyWaves op ws st)
  | [], _, hInv => hInv
  | w :: rest, st, hInv => applyWaves_inv hLoc rest (hLoc.1 w st hInv)

omit [OpLean.Lang.HwFp] in
private theorem pull_waveStep_to_front_on {NW W : Nat} {Inv : BvWorkgroupState NW W → Prop}
    {prog : List (BvWgProgramOp NW W)} {lo hi : Nat} (hDrf : EpochDrfSliceOn Inv prog lo hi)
    (hNoBar : ∀ pc, lo ≤ pc → pc < hi → prog[pc]? ≠ some .barrier)
    (w : Fin NW) {op₀ : BvWgWaveOp NW W} :
    ∀ (n : Nat) (s₁ sF : BvAsyncState NW W),
      Inv s₁.wg →
      (∀ u, lo ≤ s₁.pcs u) →
      (∀ u, sF.pcs u ≤ hi) →
      s₁.pcs w < hi →
      s₁.pcs w < sF.pcs w →
      prog[s₁.pcs w]? = some (.atomic op₀) →
      BvWgAsyncExecN prog (n + 1) s₁ sF →
      BvWgAsyncExecN prog n ⟨op₀.apply w s₁.wg, updatePc s₁.pcs w (s₁.pcs w + 1)⟩ sF := by
  intro n
  induction n with
  | zero =>
      intro s₁ sF _ hLo₁ _ hWlt hWFge hAt₀ hExec
      cases hExec with
      | succ hStep hRest =>
          cases hRest
          cases hStep with
          | waveStep w' op' hAt' =>
              by_cases hw : w' = w
              · subst hw
                rw [hAt'] at hAt₀
                have hOpEq : op' = op₀ := by cases hAt₀; rfl
                subst hOpEq
                exact BvWgAsyncExecN.zero _
              · have hEqW : s₁.pcs w = (updatePc s₁.pcs w' (s₁.pcs w' + 1)) w :=
                  (updatePc_ne s₁.pcs (s₁.pcs w' + 1) (Ne.symm hw)).symm
                dsimp only at hWFge
                rw [← hEqW] at hWFge
                exact False.elim (Nat.lt_irrefl _ hWFge)
          | barrierStep pc hBar hall =>
              have hle : lo ≤ pc := hall w ▸ hLo₁ w
              have hlt : pc < hi := hall w ▸ hWlt
              exact False.elim (hNoBar pc hle hlt hBar)
  | succ m ih =>
      intro s₁ sF hInv₁ hLo₁ hHiF hWlt hWFge hAt₀ hExec
      cases hExec with
      | succ hStep hRest =>
          cases hStep with
          | barrierStep pc hBar hall =>
              have hle : lo ≤ pc := hall w ▸ hLo₁ w
              have hlt : pc < hi := hall w ▸ hWlt
              exact False.elim (hNoBar pc hle hlt hBar)
          | waveStep w' op' hAt' =>
              by_cases hw : w' = w
              · subst hw
                rw [hAt'] at hAt₀
                have hOpEq : op' = op₀ := by cases hAt₀; rfl
                subst hOpEq
                exact hRest
              · have hLo₂ : ∀ u, lo ≤ (updatePc s₁.pcs w' (s₁.pcs w' + 1)) u := by
                  intro u
                  by_cases hu : u = w'
                  · rw [hu]; simp [updatePc]; exact Nat.le_succ_of_le (hLo₁ w')
                  · simp [updatePc, hu]; exact hLo₁ u
                have hWlt₂ : (updatePc s₁.pcs w' (s₁.pcs w' + 1)) w < hi := by
                  rw [updatePc_ne s₁.pcs _ (Ne.symm hw)]; exact hWlt
                have hWFge₂ : (updatePc s₁.pcs w' (s₁.pcs w' + 1)) w < sF.pcs w := by
                  rw [updatePc_ne s₁.pcs _ (Ne.symm hw)]; exact hWFge
                have hAt₂ : prog[(updatePc s₁.pcs w' (s₁.pcs w' + 1)) w]? = some (.atomic op₀) := by
                  rw [updatePc_ne s₁.pcs _ (Ne.symm hw)]; exact hAt₀
                have hW'lt : s₁.pcs w' < hi := by
                  have hm1 : s₁.pcs w' + 1 ≤ sF.pcs w' := by
                    simpa [updatePc] using asyncExecN_pcs_mono hRest w'
                  have hm2 := hHiF w'
                  omega
                obtain ⟨opA, opB, hA, hB, hLocA, hLocB, hDisjFn⟩ :=
                  hDrf (s₁.pcs w) (s₁.pcs w') (hLo₁ w) hWlt (hLo₁ w') hW'lt
                rw [hAt₀] at hA; cases hA
                rw [hAt'] at hB; cases hB
                have hInv₂ : Inv (op'.apply w' s₁.wg) := hLocB.1 w' s₁.wg hInv₁
                have hRec := ih ⟨op'.apply w' s₁.wg, updatePc s₁.pcs w' (s₁.pcs w' + 1)⟩ sF
                  hInv₂ hLo₂ hHiF hWlt₂ hWFge₂ hAt₂ hRest
                have hCommWg : op'.apply w' (op₀.apply w s₁.wg) = op₀.apply w (op'.apply w' s₁.wg) :=
                  waveOp_commute_on hLocA hLocB (hDisjFn w w' (Ne.symm hw)) hInv₁
                have hCommPc :
                    updatePc (updatePc s₁.pcs w (s₁.pcs w + 1)) w' (s₁.pcs w' + 1) =
                    updatePc (updatePc s₁.pcs w' (s₁.pcs w' + 1)) w (s₁.pcs w + 1) :=
                  updatePc_comm s₁.pcs (Ne.symm hw) (s₁.pcs w + 1) (s₁.pcs w' + 1)
                have hE' : (updatePc s₁.pcs w' (s₁.pcs w' + 1)) w = s₁.pcs w :=
                  updatePc_ne s₁.pcs (s₁.pcs w' + 1) (Ne.symm hw)
                have hw2Eq : (updatePc s₁.pcs w' (s₁.pcs w' + 1)) w + 1 = s₁.pcs w + 1 := by
                  rw [hE']
                have hStepNext :
                    BvWgAsyncStep prog
                      ⟨op₀.apply w s₁.wg, updatePc s₁.pcs w (s₁.pcs w + 1)⟩
                      ⟨op₀.apply w (op'.apply w' s₁.wg),
                        updatePc (updatePc s₁.pcs w' (s₁.pcs w' + 1)) w (s₁.pcs w + 1)⟩ := by
                  have hAtW' : prog[(updatePc s₁.pcs w (s₁.pcs w + 1)) w']? = some (.atomic op') := by
                    rw [updatePc_ne s₁.pcs (s₁.pcs w + 1) hw]
                    exact hAt'
                  simpa [hCommWg, hCommPc, updatePc_ne s₁.pcs (s₁.pcs w + 1) hw] using
                    BvWgAsyncStep.waveStep
                      ⟨op₀.apply w s₁.wg, updatePc s₁.pcs w (s₁.pcs w + 1)⟩ w' op' hAtW'
                exact BvWgAsyncExecN.succ hStepNext (by simpa [hw2Eq] using hRec)

omit [OpLean.Lang.HwFp] in
private theorem pull_waveList_to_front_on {NW W : Nat} {Inv : BvWorkgroupState NW W → Prop}
    {prog : List (BvWgProgramOp NW W)} {lo hi : Nat} (hDrf : EpochDrfSliceOn Inv prog lo hi)
    (hNoBar : ∀ pc, lo ≤ pc → pc < hi → prog[pc]? ≠ some .barrier)
    {pc : Nat} (hpcLo : lo ≤ pc) (hpcHi : pc < hi) {op : BvWgWaveOp NW W}
    (hAt : prog[pc]? = some (.atomic op)) :
    ∀ (ws : List (Fin NW)) (n : Nat) (wg : BvWorkgroupState NW W)
      (pcs : Fin NW → Nat) (sF : BvAsyncState NW W),
      Inv wg →
      ws.Nodup →
      (∀ w, w ∈ ws → pcs w = pc) →
      (∀ w, lo ≤ pcs w) →
      (∀ u, sF.pcs u = hi) →
      BvWgAsyncExecN prog n ⟨wg, pcs⟩ sF →
      ∃ n', n' ≤ n ∧
        BvWgAsyncExecN prog n'
          ⟨applyWaves op ws wg, fun w => if w ∈ ws then pc + 1 else pcs w⟩ sF := by
  intro ws
  induction ws with
  | nil =>
      intro n wg pcs sF _ _ _ _ _ hExec
      refine ⟨n, Nat.le_refl n, ?_⟩
      simpa [applyWaves] using hExec
  | cons w rest ih =>
      intro n wg pcs sF hInvWg hNodup hInWs hLo hEnd hExec
      rw [List.nodup_cons] at hNodup
      have hwEq : pcs w = pc := hInWs w List.mem_cons_self
      have hWFge : pcs w < sF.pcs w := by rw [hwEq, hEnd w]; exact hpcHi
      cases n with
      | zero =>
          cases hExec
          dsimp only at hWFge
          exact False.elim (Nat.lt_irrefl _ hWFge)
      | succ m =>
          have hPulled := pull_waveStep_to_front_on hDrf hNoBar w m ⟨wg, pcs⟩ sF hInvWg
            hLo (fun u => by rw [hEnd u]; exact Nat.le_refl hi)
            (by dsimp only; rw [hwEq]; exact hpcHi) hWFge (by dsimp only; rw [hwEq]; exact hAt) hExec
          have hLo' : ∀ u, lo ≤ updatePc pcs w (pcs w + 1) u := by
            intro u
            by_cases hu : u = w
            · rw [hu]; simp [updatePc]; exact Nat.le_succ_of_le (hLo w)
            · simp [updatePc, hu]; exact hLo u
          have hInRest : ∀ u, u ∈ rest → updatePc pcs w (pcs w + 1) u = pc := by
            intro u hu
            have hne : u ≠ w := fun h => hNodup.1 (h ▸ hu)
            rw [updatePc_ne pcs (pcs w + 1) hne]
            exact hInWs u (List.mem_cons_of_mem w hu)
          obtain ⟨op', _, hAt', _, hLoc', _⟩ := hDrf pc pc hpcLo hpcHi hpcLo hpcHi
          rw [hAt] at hAt'; cases hAt'
          have hInvNext : Inv (op.apply w wg) := hLoc'.1 w wg hInvWg
          obtain ⟨n', hn'le, hRec⟩ := ih m (op.apply w wg) (updatePc pcs w (pcs w + 1)) sF
            hInvNext hNodup.2 hInRest hLo' hEnd hPulled
          refine ⟨n', Nat.le_trans hn'le (Nat.le_succ m), ?_⟩
          have hPcEq :
              (fun u => if u ∈ rest then pc + 1 else updatePc pcs w (pcs w + 1) u) =
              (fun u => if u ∈ w :: rest then pc + 1 else pcs u) := by
            funext u
            by_cases huW : u = w
            · rw [huW]
              simp [hNodup.1, updatePc_self, hwEq]
            · simp [List.mem_cons, huW]
          rw [hPcEq] at hRec
          exact hRec

omit [OpLean.Lang.HwFp] in
/-- Invariant-relative epoch reduction: for any barrier-free epoch `[lo, hi)` satisfying
`EpochDrfSliceOn Inv`, every asynchronous execution from an `Inv`-valid state equals canonical
lockstep execution AND preserves `Inv`. -/
theorem asyncEpochOn_eq_lockstep {NW W : Nat} {Inv : BvWorkgroupState NW W → Prop}
    (prog : List (BvWgProgramOp NW W))
    (hNw : 0 < NW) {lo hi : Nat} (_ : lo ≤ hi) (hHiLen : hi ≤ prog.length)
    (hDrf : EpochDrfSliceOn Inv prog lo hi)
    (hNoBar : ∀ pc, lo ≤ pc → pc < hi → prog[pc]? ≠ some .barrier)
    (n : Nat) (st₀ : BvWorkgroupState NW W) (hInv₀ : Inv st₀) (sF : BvAsyncState NW W)
    (hEnd : ∀ u, sF.pcs u = hi)
    (hExec : BvWgAsyncExecN prog n ⟨st₀, fun _ => lo⟩ sF) :
    sF.wg = lockstepSlice prog lo hi st₀ ∧ Inv sF.wg := by
  have hAux :
      ∀ (k lo' : Nat), lo ≤ lo' → lo' + k = hi →
        ∀ (m : Nat) (st : BvWorkgroupState NW W), Inv st →
          BvWgAsyncExecN prog m ⟨st, fun _ => lo'⟩ sF →
          sF.wg = lockstepSlice prog lo' hi st ∧ Inv sF.wg := by
    intro k
    induction k with
    | zero =>
        intro lo' _ hsum m st hInvSt hEx
        have heq : lo' = hi := by omega
        subst heq
        have ⟨_, hwg⟩ := asyncExecN_allAt_eq_zero hNw hEnd hEx
        rw [hwg]
        refine ⟨?_, hInvSt⟩
        simp [lockstepSlice, lockstepFrom]
    | succ k' ih =>
        intro lo' hlo' hsum m st hInvSt hEx
        have hlt : lo' < hi := by omega
        have hDrf' : EpochDrfSliceOn Inv prog lo' hi :=
          fun p1 p2 hp1 hp1h hp2 hp2h => hDrf p1 p2 (by omega) hp1h (by omega) hp2h
        have hNoBar' : ∀ pc, lo' ≤ pc → pc < hi → prog[pc]? ≠ some .barrier :=
          fun pc hp1 hp2 => hNoBar pc (by omega) hp2
        obtain ⟨op, _, hAt, _, hLoc, _⟩ := hDrf lo' lo' hlo' hlt hlo' hlt
        obtain ⟨m', _, hPost⟩ := pull_waveList_to_front_on hDrf' hNoBar' (Nat.le_refl lo')
          hlt hAt (List.finRange NW) m st (fun _ => lo') sF hInvSt
          (List.nodup_finRange NW) (fun _ _ => rfl) (fun _ => Nat.le_refl _) hEnd hEx
        have hPcAll : (fun w : Fin NW => if w ∈ List.finRange NW then lo' + 1 else lo') =
            (fun _ => lo' + 1) := by
          funext w
          simp [List.mem_finRange]
        rw [hPcAll] at hPost
        have hInvNext : Inv (applyWaves op (List.finRange NW) st) :=
          applyWaves_inv hLoc (List.finRange NW) hInvSt
        obtain ⟨hEqRec, hInvF⟩ :=
          ih (lo' + 1) (by omega) (by omega) m' (applyWaves op (List.finRange NW) st) hInvNext hPost
        refine ⟨?_, hInvF⟩
        rw [hEqRec]
        unfold lockstepSlice
        rw [drop_take_cons_of_getElem hlt hHiLen hAt]
        rfl
  exact hAux (hi - lo) lo (Nat.le_refl lo) (by omega) n st₀ hInv₀ hExec

omit [OpLean.Lang.HwFp] in
private theorem bvWgBarrierDrfOn_reduces_asyncN_bound {NW W : Nat}
    {Inv : BvWorkgroupState NW W → Prop} (prog : List (BvWgProgramOp NW W))
    (hNw : 0 < NW) (hDrf : BarrierDrfProgOn Inv prog) :
    ∀ (bound rem lo n : Nat) (st : BvWorkgroupState NW W), Inv st → ∀ (sF : BvAsyncState NW W),
      rem ≤ bound →
      lo + rem = prog.length →
      (∀ u, sF.pcs u = prog.length) →
      BvWgAsyncExecN prog n ⟨st, fun _ => lo⟩ sF →
      sF.wg = lockstepFrom (prog.drop lo) st ∧ Inv sF.wg := by
  intro bound
  induction bound with
  | zero =>
      intro rem lo n st hInvSt sF hLe hSum hEnd hEx
      have hRem0 : rem = 0 := by omega
      subst hRem0
      have hLoEnd : lo = prog.length := by omega
      subst hLoEnd
      have ⟨_, hwg⟩ := asyncExecN_allAt_eq_zero hNw hEnd hEx
      rw [hwg]
      refine ⟨?_, hInvSt⟩
      simp [lockstepFrom]
  | succ bnd ih =>
      intro rem lo n st hInvSt sF hLe hSum hEnd hEx
      have hSpec := findBarrierIn_spec prog rem lo (by omega)
      cases hf : findBarrierIn prog lo rem with
      | none =>
          rw [hf] at hSpec
          have hNoBar : ∀ pc, lo ≤ pc → pc < prog.length → prog[pc]? ≠ some .barrier := by
            intro pc hp1 hp2
            exact hSpec pc hp1 (by omega)
          obtain ⟨hEq, hInvF⟩ := asyncEpochOn_eq_lockstep prog hNw (by omega) (Nat.le_refl prog.length)
            (hDrf lo prog.length (by omega) (Nat.le_refl _) hNoBar) hNoBar n st hInvSt sF hEnd hEx
          refine ⟨?_, hInvF⟩
          rw [hEq, lockstepSlice, List.take_length]
      | some b =>
          rw [hf] at hSpec
          rcases hSpec with ⟨hbLo, hbHi, hBar, hNoBar⟩
          have hbLen : b < prog.length := by omega
          obtain ⟨stMid, n₁, n₂, _, hPre, hPost⟩ :=
            split_at_first_barrier prog hNw hbLo hbLen hBar hNoBar n ⟨st, fun _ => lo⟩ sF
              (fun _ => Nat.le_refl lo) (fun _ => hbLo) hEnd hEx
          obtain ⟨hMidEq, hInvMid⟩ := asyncEpochOn_eq_lockstep prog hNw hbLo (Nat.le_of_lt hbLen)
            (hDrf lo b hbLo (Nat.le_of_lt hbLen) hNoBar) hNoBar n₁ st hInvSt ⟨stMid, fun _ => b⟩
            (fun _ => rfl) hPre
          dsimp only at hMidEq hInvMid
          let rem' := prog.length - (b + 1)
          have hRemLe : rem' ≤ bnd := by omega
          obtain ⟨hPostEq, hInvF⟩ := ih rem' (b + 1) n₂ stMid hInvMid sF hRemLe (by omega) hEnd hPost
          refine ⟨?_, hInvF⟩
          rw [hPostEq, hMidEq, ← lockstepSlice_split_at_barrier prog hbLo hbLen hBar st]

omit [OpLean.Lang.HwFp] in
/-- **Invariant-Relative Barrier-Epoch DRF Reduction Theorem**:
If `Inv st₀` and every barrier-free epoch of `prog` satisfies `BarrierDrfProgOn Inv prog`,
then **every** complete asynchronous execution `BvWgAsyncExec prog ⟨st₀, 0⟩ ⟨stF, prog.length⟩`
produces the exact same post-state as canonical lockstep execution `lockstepFrom prog st₀`
AND preserves `Inv`. -/
theorem bvWgBarrierDrfOn_reduces_async_to_lockstep {NW W : Nat}
    {Inv : BvWorkgroupState NW W → Prop}
    (prog : List (BvWgProgramOp NW W)) (hNw : 0 < NW) (hDrf : BarrierDrfProgOn Inv prog)
    (st₀ stF : BvWorkgroupState NW W) (hInv₀ : Inv st₀)
    (hExec : BvWgAsyncExec prog ⟨st₀, fun _ => 0⟩ ⟨stF, fun _ => prog.length⟩) :
    stF = lockstepFrom prog st₀ ∧ Inv stF := by
  obtain ⟨n, hn⟩ := bvWgAsyncExec_iff_existsN.mp hExec
  have hRes := bvWgBarrierDrfOn_reduces_asyncN_bound prog hNw hDrf prog.length prog.length 0 n st₀
    hInv₀ ⟨stF, fun _ => prog.length⟩ (Nat.le_refl _) (Nat.zero_add _) (fun _ => rfl) hn
  simpa using hRes

/-! ## 8. Concrete Physical RDNA3 `ds_store_b128` / `ds_load_b128` Invariant-Relative Instantiation -/

omit [OpLean.Lang.HwFp] in
private theorem bvWriteSpanDwords_vgpr_reg_eq {W : Nat} (base n : Nat)
    (st : BvWaveState W) (vals : Fin W → Nat → BitVec 32) (l : Fin W) {r : Nat}
    (hNe : ∀ d < n, base + d ≠ r) :
    (bvWriteSpanDwords st (GRegSpan.v base 4) n vals).vgprs l r = st.vgprs l r := by
  have hAux : ∀ (ds : List Nat) (cur : BvWaveState W),
      (∀ d ∈ ds, base + d ≠ r) →
      (ds.foldl (fun c d => { c with vgprs := bvSetLaneReg c.vgprs (base + d) (fun l => vals l d) }) cur).vgprs l r =
        cur.vgprs l r := by
    intro ds
    induction ds with
    | nil => intro cur _; rfl
    | cons d rest ih =>
        intro cur hds
        simp only [List.foldl_cons]
        rw [ih _ (fun x hx => hds x (List.mem_cons_of_mem d hx))]
        simpa using bvSetLaneReg_of_ne cur.vgprs (fun l => vals l d) (hds d List.mem_cons_self).symm l
  simpa [bvWriteSpanDwords, GRegSpan.v] using
    hAux (List.range n) st (fun d hd => hNe d (List.mem_range.mp hd))

omit [OpLean.Lang.HwFp] in
private theorem bvWriteSpanDwords_vgpr_congr {W : Nat} (base n : Nat)
    (st₁ st₂ : BvWaveState W) (vals₁ vals₂ : Fin W → Nat → BitVec 32)
    (hSg : st₁.sgprs = st₂.sgprs) (hVg : st₁.vgprs = st₂.vgprs)
    (hAg : st₁.agprs = st₂.agprs) (hSc : st₁.scc = st₂.scc)
    (hVals : ∀ l d, d < n → vals₁ l d = vals₂ l d) :
    privOfWaveState (bvWriteSpanDwords st₁ (GRegSpan.v base 4) n vals₁) =
    privOfWaveState (bvWriteSpanDwords st₂ (GRegSpan.v base 4) n vals₂) := by
  have hAux : ∀ (ds : List Nat) (c₁ c₂ : BvWaveState W),
      (∀ l, ∀ d ∈ ds, vals₁ l d = vals₂ l d) →
      c₁.sgprs = c₂.sgprs → c₁.vgprs = c₂.vgprs → c₁.agprs = c₂.agprs → c₁.scc = c₂.scc →
      privOfWaveState (ds.foldl (fun c d => { c with vgprs := bvSetLaneReg c.vgprs (base + d) (fun l => vals₁ l d) }) c₁) =
      privOfWaveState (ds.foldl (fun c d => { c with vgprs := bvSetLaneReg c.vgprs (base + d) (fun l => vals₂ l d) }) c₂) := by
    intro ds
    induction ds with
    | nil =>
        intro c₁ c₂ _ hs hv ha hc
        exact BvWavePriv.ext_fields hs hv ha hc
    | cons d rest ih =>
        intro c₁ c₂ hvs hs hv ha hc
        simp only [List.foldl_cons]
        have hValFun : (fun l => vals₁ l d) = (fun l => vals₂ l d) :=
          funext fun l => hvs l d List.mem_cons_self
        refine ih _ _ (fun l x hx => hvs l x (List.mem_cons_of_mem d hx)) hs ?_ ha hc
        dsimp only
        rw [hv, hValFun]
  simpa [bvWriteSpanDwords, GRegSpan.v] using
    hAux (List.range n) st₁ st₂ (fun l d hd => hVals l d (List.mem_range.mp hd)) hSg hVg hAg hSc

/-- State invariant pinning every wave `w : Fin NW` executing an address-register-indexed
`ds_store_b128` strictly within its disjoint 512B slice `[stageOff + 512 * w, stageOff + 512 * (w + 1))`. -/
def Rdna3DsWriteSliceInv (NW : Nat) (stageOff addrReg offset : Nat)
    (st : BvWorkgroupState NW 32) : Prop :=
  ∀ w : Fin NW, ∀ l : Fin 32, ∀ d < 4,
    stageOff + 512 * w.val ≤ ((st.waves w).vgprs l addrReg).toNat + offset + 4 * d ∧
    ((st.waves w).vgprs l addrReg).toNat + offset + 4 * d < stageOff + 512 * (w.val + 1)

/-- Concrete physical RDNA3 `ds_write_b128` lifted to a workgroup wave operation with per-wave
512B staging-slice footprint `[stageOff + 512 * w, stageOff + 512 * (w + 1))`. -/
def rdna3DsWriteSliceOp (NW stageOff addrReg srcReg offset : Nat) : BvWgWaveOp NW 32 where
  apply w st :=
    applyWaveResult st w (execBvInstr (.dsWrite .b128 addrReg (GRegSpan.v srcReg 4) offset) (waveView st w))
  readSmem w a := stageOff + 512 * w.val ≤ a ∧ a < stageOff + 512 * (w.val + 1)
  writeSmem w a := stageOff + 512 * w.val ≤ a ∧ a < stageOff + 512 * (w.val + 1)
  readGmem _ _ := False
  writeGmem _ _ := False

/-- Concrete physical RDNA3 `ds_load_b128` lifted to a workgroup wave operation reading within
stage `[stageOff, stageOff + stageBytes)`. -/
def rdna3DsReadSliceOp (NW stageOff stageBytes vdstReg addrReg offset : Nat) : BvWgWaveOp NW 32 where
  apply w st :=
    applyWaveResult st w (execBvInstr (.dsRead .b128 (GRegSpan.v vdstReg 4) addrReg offset) (waveView st w))
  readSmem _ a := stageOff ≤ a ∧ a < stageOff + stageBytes
  writeSmem _ _ := False
  readGmem _ _ := False
  writeGmem _ _ := False

/-- State invariant pinning `ds_load_b128` address registers inside `[stageOff, stageOff + stageBytes)`. -/
def Rdna3DsReadRangeInv (NW stageOff stageBytes addrReg offset : Nat)
    (st : BvWorkgroupState NW 32) : Prop :=
  ∀ w : Fin NW, ∀ l : Fin 32, ∀ d < 4,
    stageOff ≤ ((st.waves w).vgprs l addrReg).toNat + offset + 4 * d ∧
    ((st.waves w).vgprs l addrReg).toNat + offset + 4 * d < stageOff + stageBytes

/-- Proof that actual `execBvInstr (.dsWrite .b128 ...)` satisfies `WaveLocalOn` relative to the
address-register slice invariant `Rdna3DsWriteSliceInv`. -/
theorem rdna3DsWriteSliceOp_waveLocalOn (NW stageOff addrReg srcReg offset : Nat) :
    WaveLocalOn (Rdna3DsWriteSliceInv NW stageOff addrReg offset)
      (rdna3DsWriteSliceOp NW stageOff addrReg srcReg offset) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro w st hInv w' l d hd
    by_cases hw : w' = w
    · subst hw
      simpa [rdna3DsWriteSliceOp, applyWaveResult, privOfWaveState, execBvInstr, waveView] using
        hInv w' l d hd
    · simpa [rdna3DsWriteSliceOp, applyWaveResult_waves_ne _ _ hw] using hInv w' l d hd
  · intro _ _ _; rfl
  · intro w w' st _ hne
    exact applyWaveResult_waves_ne st _ hne
  · intro w st a hInv hNot
    have hOut : ∀ l : Fin 32, ∀ d < GWidth.b128.dwords,
        ((waveView st w).vgprs l addrReg).toNat + offset + 4 * d ≠ a := by
      intro l d hd heq
      have hIn := hInv w l d (by simpa [GWidth.dwords] using hd)
      have hSub : stageOff + 512 * w.val ≤ a ∧ a < stageOff + 512 * (w.val + 1) := by
        rw [← heq]; simpa [waveView] using hIn
      exact hNot hSub
    simpa [rdna3DsWriteSliceOp, applyWaveResult, execBvInstr, waveView] using
      bvWriteLanesNatWidth_outside .b128 (waveView st w).lds _ _ hOut
  · intro _ _ _ _ _; rfl
  · intro w st₁ st₂ _ _ _ hW hS _
    refine ⟨by simp [rdna3DsWriteSliceOp, applyWaveResult, privOfWaveState, execBvInstr, waveView, hW],
      ?_, fun _ h => False.elim h⟩
    intro a haSlice
    simp only [rdna3DsWriteSliceOp, applyWaveResult, execBvInstr, waveView, bvWriteLanesNatWidth,
      GWidth.dwords] at haSlice ⊢
    have hAddrEq : ∀ d : Nat,
        (fun l : Fin 32 => ((st₁.waves w).vgprs l addrReg).toNat + offset + 4 * d) =
        (fun l : Fin 32 => ((st₂.waves w).vgprs l addrReg).toNat + offset + 4 * d) := fun d => by
      funext l'; simp [hW]
    have hValEq : ∀ d : Nat,
        (fun l : Fin 32 => bvReadSpanDword (waveView st₁ w) (GRegSpan.v srcReg 4) l d) =
        (fun l : Fin 32 => bvReadSpanDword (waveView st₂ w) (GRegSpan.v srcReg 4) l d) := fun d => by
      funext l'; simp [bvReadSpanDword, GRegSpan.v, hW]
    have hStep : ∀ (ds : List Nat) (m₁ m₂ : Nat → BitVec 32),
        (∀ x, stageOff + 512 * w.val ≤ x → x < stageOff + 512 * (w.val + 1) → m₁ x = m₂ x) →
        ∀ x, stageOff + 512 * w.val ≤ x → x < stageOff + 512 * (w.val + 1) →
          ds.foldl (fun cur d => bvWriteLanesNat cur
            (fun l => ((st₁.waves w).vgprs l addrReg).toNat + offset + 4 * d)
            (fun l => bvReadSpanDword (waveView st₁ w) (GRegSpan.v srcReg 4) l d)) m₁ x =
          ds.foldl (fun cur d => bvWriteLanesNat cur
            (fun l => ((st₂.waves w).vgprs l addrReg).toNat + offset + 4 * d)
            (fun l => bvReadSpanDword (waveView st₂ w) (GRegSpan.v srcReg 4) l d)) m₂ x := by
      intro ds
      induction ds with
      | nil => intro m₁ m₂ hm x hx1 hx2; exact hm x hx1 hx2
      | cons d rest ih =>
          intro m₁ m₂ hm x hx1 hx2
          apply ih _ _ _ x hx1 hx2
          intro y hy1 hy2
          dsimp only
          rw [hAddrEq d, hValEq d]
          simp only [bvWriteLanesNat]
          split
          · rfl
          · exact hm y hy1 hy2
    exact hStep (List.range 4) st₁.lds st₂.lds (fun x hx1 hx2 => hS x ⟨hx1, hx2⟩) a haSlice.1 haSlice.2

/-- Distinct waves executing `rdna3DsWriteSliceOp` occupy disjoint 512B slices and hence commute
asynchronously in the same barrier epoch. -/
theorem rdna3DsWriteSliceOp_opsDisjoint (NW stageOff addrReg srcReg offset : Nat)
    {w₁ w₂ : Fin NW} (hne : w₁ ≠ w₂) :
    OpsDisjoint (rdna3DsWriteSliceOp NW stageOff addrReg srcReg offset) w₁
      (rdna3DsWriteSliceOp NW stageOff addrReg srcReg offset) w₂ := by
  have hwne : w₁.val ≠ w₂.val := fun h => hne (Fin.ext h)
  refine ⟨hne, ?_, ?_, fun _ h => False.elim h.1, fun _ h => False.elim h.1⟩
  · intro a ⟨h1, h2⟩
    rcases h2 with h2 | h2 <;> simp only [rdna3DsWriteSliceOp] at h1 h2 <;> omega
  · intro a ⟨h1, h2⟩
    rcases h2 with h2 | h2 <;> simp only [rdna3DsWriteSliceOp] at h1 h2 <;> omega

/-- Proof that actual `execBvInstr (.dsRead .b128 ...)` satisfies `WaveLocalOn` relative to
`Rdna3DsReadRangeInv` when `vdstReg..vdstReg+3` does not overwrite `addrReg`. -/
theorem rdna3DsReadSliceOp_waveLocalOn (NW stageOff stageBytes vdstReg addrReg offset : Nat)
    (hDisjReg : addrReg < vdstReg ∨ vdstReg + 4 ≤ addrReg) :
    WaveLocalOn (Rdna3DsReadRangeInv NW stageOff stageBytes addrReg offset)
      (rdna3DsReadSliceOp NW stageOff stageBytes vdstReg addrReg offset) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro w st hInv w' l d hd
    by_cases hw : w' = w
    · subst hw
      have hKeep : ((execBvInstr (.dsRead .b128 (GRegSpan.v vdstReg 4) addrReg offset)
          (waveView st w')).vgprs l addrReg) = (st.waves w').vgprs l addrReg := by
        simpa [execBvInstr, GWidth.dwords] using
          bvWriteSpanDwords_vgpr_reg_eq vdstReg 4 (waveView st w')
            (fun l' d' => st.lds (((waveView st w').vgprs l' addrReg).toNat + offset + 4 * d'))
            l (fun d' hd' => by omega)
      have hSub := hInv w' l d hd
      simpa [rdna3DsReadSliceOp, applyWaveResult, privOfWaveState, hKeep] using hSub
    · simpa [rdna3DsReadSliceOp, applyWaveResult_waves_ne _ _ hw] using hInv w' l d hd
  · intro _ _ _; rfl
  · intro w w' st _ hne
    exact applyWaveResult_waves_ne st _ hne
  · intro _ _ _ _ _; rfl
  · intro _ _ _ _ _; rfl
  · intro w st₁ st₂ hInv₁ _ _ hW hS _
    refine ⟨?_, fun _ h => False.elim h, fun _ h => False.elim h⟩
    simp only [rdna3DsReadSliceOp, applyWaveResult, ↓reduceIte, execBvInstr, GWidth.dwords]
    have hSg : (waveView st₁ w).sgprs = (waveView st₂ w).sgprs := by simp [waveView, hW]
    have hVg : (waveView st₁ w).vgprs = (waveView st₂ w).vgprs := by simp [waveView, hW]
    have hAg : (waveView st₁ w).agprs = (waveView st₂ w).agprs := by simp [waveView, hW]
    have hSc : (waveView st₁ w).scc = (waveView st₂ w).scc := by simp [waveView, hW]
    apply bvWriteSpanDwords_vgpr_congr vdstReg 4 _ _ _ _ hSg hVg hAg hSc
    intro l d hd
    have hIn := hInv₁ w l d hd
    have hLdsEq := hS (((st₁.waves w).vgprs l addrReg).toNat + offset + 4 * d) ⟨hIn.1, hIn.2⟩
    simp only [waveView, hW] at hLdsEq ⊢
    exact hLdsEq

/-- Writing to one staging slot (`stageOffW`) and reading from a disjoint staging slot
(`stageOffR`) satisfy cross-wave `OpsDisjoint` within the same barrier epoch (double buffering). -/
theorem rdna3DsWrite_dsRead_disjoint_stage_opsDisjoint
    (NW stageOffW stageOffR stageBytesR vdstReg addrW srcW offW addrR offR : Nat)
    (hStageDisj : stageOffW + 512 * NW ≤ stageOffR ∨ stageOffR + stageBytesR ≤ stageOffW)
    {w₁ w₂ : Fin NW} (hne : w₁ ≠ w₂) :
    OpsDisjoint (rdna3DsWriteSliceOp NW stageOffW addrW srcW offW) w₁
      (rdna3DsReadSliceOp NW stageOffR stageBytesR vdstReg addrR offR) w₂ := by
  have hw1 := w₁.isLt
  refine ⟨hne, ?_, ?_, fun _ h => False.elim h.1, fun _ h => False.elim h.1⟩
  · intro a ⟨h1, h2⟩
    rcases h2 with h2 | h2
    · simp only [rdna3DsWriteSliceOp, rdna3DsReadSliceOp] at h1 h2
      rcases hStageDisj with hL | hR <;> omega
    · exact h2
  · intro a ⟨h1, _⟩
    exact h1

end OpLean.Lang
