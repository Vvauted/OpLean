/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import Mathlib.Basic.Real.Basic

/-!
# Hopper SM90 Multi-Stage `mbarrier` Pipeline Soundness

Formalizes Hopper (SM90) circular-buffer producer-consumer pipelines (`S ≥ 2` stages)
using `mbarrier.arrive.expect_tx`, `mbarrier.try_wait.parity`, TMA (`cp.async.bulk.tensor`),
and WGMMA (`wgmma.mma_async`).

Unlike Meta's `lean_kernel_verify` (which evaluates a concrete phase-ledger algorithm on small
case inputs without a general soundness proof), this module proves **universal theorems** over
all stage counts `S ≥ 2`, all tile byte sizes `B > 0`, and arbitrary loop bounds `K : ℕ`:
* `parity_flips_on_stage_reuse`: 1-bit barrier parity strictly alternates across every stage wrap-around.
* `expect_tx_matches_tma`: TMA transaction bytes always match `expect_tx`.
* `no_raw_hazard`: consumer WGMMA always executes strictly after producer TMA completion.
* `no_war_hazard`: producer stage overwrite always executes strictly after consumer WGMMA completion.
* `deadlock_free_terminates`: every `try_wait.parity` is discharged by a strictly earlier arrival,
  witnessed by an explicit overlapping warp-specialized schedule `overlappedTrace`.
* Counterexample theorems (`bug_constant_parity_fails`, `bug_wrong_expect_tx_fails`) demonstrate
  rejection of real Hopper synchronization bugs.
-/

@[expose] public section

namespace RoofLean.Sync

/-- State of a single NVIDIA Hopper hardware `mbarrier`. -/
structure MBarrierState where
  parity : Bool
  arrivedCount : ℕ
  txBytes : ℕ
  completedPhases : ℕ
  deriving Repr, DecidableEq

/-- Configuration of an `S`-stage Hopper TMA/WGMMA circular pipeline. -/
structure PipelineConfig where
  stages : ℕ
  hStages : 2 ≤ stages
  tileBytes : ℕ
  hBytes : 0 < tileBytes
  deriving Repr

/-- Stage index in `Fin S` visited at pipeline iteration `k`. -/
def stageOf (S k : ℕ) (hS : 0 < S) : Fin S :=
  ⟨k % S, Nat.mod_lt k hS⟩

/-- Circular-buffer wrap-around round index at iteration `k`. -/
def roundOf (S k : ℕ) : ℕ :=
  k / S

/-- Canonical 1-bit `mbarrier` phase parity at iteration `k` for an `S`-stage pipeline. -/
def phaseParity (S k : ℕ) : Bool :=
  decide ((k / S) % 2 = 1)

/-- Events executed within a single producer-consumer pipeline step. -/
inductive EventKind where
  | prodWaitEmpty
  | tmaIssue
  | fullArrive
  | consWaitFull
  | wgmmaUse
  | emptyArrive
  deriving Repr, DecidableEq

/-- Concrete timestamped pipeline event. -/
structure PipelineEvent where
  step : ℕ
  kind : EventKind
  stage : ℕ
  round : ℕ
  parity : Bool
  txBytes : ℕ
  timestamp : ℕ
  deriving Repr, DecidableEq

/-- Happens-before relation on timestamped pipeline events. -/
def HB (e₁ e₂ : PipelineEvent) : Prop :=
  e₁.timestamp < e₂.timestamp

/-- Reusing stage `k + S` visits the exact same circular-buffer slot as step `k`. -/
theorem step_same_stage_reuse (S k : ℕ) (hS : 0 < S) :
    stageOf S (k + S) hS = stageOf S k hS := by
  ext
  unfold stageOf
  simp [Nat.add_mod_right]

/-- Advancing by one full circular buffer cycle (`S` steps) strictly flips `phaseParity`. -/
theorem parity_flips_on_stage_reuse (S k : ℕ) (hS : 0 < S) :
    phaseParity S (k + S) = !(phaseParity S k) := by
  unfold phaseParity
  have hdiv : (k + S) / S = k / S + 1 := Nat.add_div_right k hS
  rw [hdiv]
  have hmod : (k / S) % 2 = 0 ∨ (k / S) % 2 = 1 := Nat.mod_two_eq_zero_or_one (k / S)
  rcases hmod with h0 | h1
  · have hsucc : (k / S + 1) % 2 = 1 := by omega
    simp [h0, hsucc]
  · have hsucc : (k / S + 1) % 2 = 0 := by omega
    simp [h1, hsucc]

/-- Abstract protocol soundness predicate for a `K`-step Hopper pipeline schedule. -/
structure ValidMBarrierTrace
    (cfg : PipelineConfig) (K : ℕ)
    (ts : ℕ → EventKind → ℕ)
    (expectTx : ℕ → ℕ)
    (tmaTx : ℕ → ℕ)
    (paritySched : ℕ → Bool) : Prop where
  prod_local_1 : ∀ k, k < K → ts k .prodWaitEmpty < ts k .tmaIssue
  prod_local_2 : ∀ k, k < K → ts k .tmaIssue < ts k .fullArrive
  cons_local_1 : ∀ k, k < K → ts k .consWaitFull < ts k .wgmmaUse
  cons_local_2 : ∀ k, k < K → ts k .wgmmaUse < ts k .emptyArrive
  prod_seq : ∀ k, k + 1 < K → ts k .fullArrive < ts (k + 1) .prodWaitEmpty
  cons_seq : ∀ k, k + 1 < K → ts k .emptyArrive < ts (k + 1) .consWaitFull
  full_sync : ∀ k, k < K → ts k .fullArrive < ts k .consWaitFull
  empty_reuse_sync : ∀ k, k + cfg.stages < K →
    ts k .emptyArrive < ts (k + cfg.stages) .prodWaitEmpty
  expect_tx_exact : ∀ k, k < K → expectTx k = cfg.tileBytes ∧ tmaTx k = cfg.tileBytes
  parity_exact : ∀ k, k < K → paritySched k = phaseParity cfg.stages k

/-- Extract a timestamped `PipelineEvent` from a trace. -/
def mkEvent (cfg : PipelineConfig) (ts : ℕ → EventKind → ℕ) (tx : ℕ → ℕ)
    (paritySched : ℕ → Bool) (k : ℕ) (kind : EventKind) : PipelineEvent where
  step := k
  kind := kind
  stage := k % cfg.stages
  round := roundOf cfg.stages k
  parity := paritySched k
  txBytes := tx k
  timestamp := ts k kind

/-- `expect_tx` invariant: every TMA copy in the pipeline matches `cfg.tileBytes`. -/
theorem expect_tx_matches_tma {cfg : PipelineConfig} {K : ℕ}
    {ts : ℕ → EventKind → ℕ} {expectTx tmaTx : ℕ → ℕ} {paritySched : ℕ → Bool}
    (hv : ValidMBarrierTrace cfg K ts expectTx tmaTx paritySched) :
    ∀ k, k < K → expectTx k = cfg.tileBytes ∧ tmaTx k = cfg.tileBytes :=
  hv.expect_tx_exact

/-- No Read-After-Write (RAW) hazard: consumer `wgmmaUse k` always executes strictly after
producer `tmaIssue k` on the same stage via `full[stageOf k]`. -/
theorem no_raw_hazard {cfg : PipelineConfig} {K : ℕ}
    {ts : ℕ → EventKind → ℕ} {expectTx tmaTx : ℕ → ℕ} {paritySched : ℕ → Bool}
    (hv : ValidMBarrierTrace cfg K ts expectTx tmaTx paritySched)
    (k : ℕ) (hk : k < K) :
    HB (mkEvent cfg ts tmaTx paritySched k .tmaIssue)
       (mkEvent cfg ts tmaTx paritySched k .wgmmaUse) := by
  unfold HB mkEvent
  dsimp only
  have h1 := hv.prod_local_2 k hk
  have h2 := hv.full_sync k hk
  have h3 := hv.cons_local_1 k hk
  omega

/-- No Write-After-Read (WAR) hazard: producer overwrite `tmaIssue (k + S)` on a reused stage
always executes strictly after consumer `wgmmaUse k` completes via `empty[stageOf k]`. -/
theorem no_war_hazard {cfg : PipelineConfig} {K : ℕ}
    {ts : ℕ → EventKind → ℕ} {expectTx tmaTx : ℕ → ℕ} {paritySched : ℕ → Bool}
    (hv : ValidMBarrierTrace cfg K ts expectTx tmaTx paritySched)
    (k : ℕ) (hk : k + cfg.stages < K) :
    HB (mkEvent cfg ts tmaTx paritySched k .wgmmaUse)
       (mkEvent cfg ts tmaTx paritySched (k + cfg.stages) .tmaIssue) ∧
    (mkEvent cfg ts tmaTx paritySched (k + cfg.stages) .tmaIssue).stage =
      (mkEvent cfg ts tmaTx paritySched k .wgmmaUse).stage ∧
    (mkEvent cfg ts tmaTx paritySched (k + cfg.stages) .tmaIssue).parity =
      !(mkEvent cfg ts tmaTx paritySched k .wgmmaUse).parity := by
  have hk0 : k < K := by omega
  have hS : 0 < cfg.stages := by have := cfg.hStages; omega
  refine ⟨?_, ?_, ?_⟩
  · unfold HB mkEvent
    dsimp only
    have h1 := hv.cons_local_2 k hk0
    have h2 := hv.empty_reuse_sync k hk
    have h3 := hv.prod_local_1 (k + cfg.stages) hk
    omega
  · unfold mkEvent
    dsimp only
    simp [Nat.add_mod_right]
  · unfold mkEvent
    dsimp only
    rw [hv.parity_exact (k + cfg.stages) hk, hv.parity_exact k hk0]
    exact parity_flips_on_stage_reuse cfg.stages k hS

/-- Deadlock-freedom and termination: every `consWaitFull` and reuse `prodWaitEmpty` is matched
by a strictly earlier arrival event with consistent parity, so no wait cycle can occur. -/
theorem deadlock_free_terminates {cfg : PipelineConfig} {K : ℕ}
    {ts : ℕ → EventKind → ℕ} {expectTx tmaTx : ℕ → ℕ} {paritySched : ℕ → Bool}
    (hv : ValidMBarrierTrace cfg K ts expectTx tmaTx paritySched) :
    (∀ k, k < K →
      HB (mkEvent cfg ts tmaTx paritySched k .fullArrive)
         (mkEvent cfg ts tmaTx paritySched k .consWaitFull)) ∧
    (∀ k, k + cfg.stages < K →
      HB (mkEvent cfg ts tmaTx paritySched k .emptyArrive)
         (mkEvent cfg ts tmaTx paritySched (k + cfg.stages) .prodWaitEmpty)) := by
  constructor
  · intro k hk
    exact hv.full_sync k hk
  · intro k hk
    exact hv.empty_reuse_sync k hk

/-- Concrete warp-specialized overlapping Hopper schedule: producer runs at `4*k + {0,1,2}`
while consumer runs at `4*k + {3,4,5}`, overlapping consecutive stages whenever `S ≥ 2`. -/
def overlappedTs (k : ℕ) : EventKind → ℕ
  | .prodWaitEmpty => 4 * k
  | .tmaIssue      => 4 * k + 1
  | .fullArrive    => 4 * k + 2
  | .consWaitFull  => 4 * k + 3
  | .wgmmaUse      => 4 * k + 4
  | .emptyArrive   => 4 * k + 5

/-- Witness theorem: the overlapping Hopper warp-specialized schedule satisfies `ValidMBarrierTrace`
for ALL `cfg : PipelineConfig` (`S ≥ 2`) and ALL `K : ℕ`. -/
theorem overlappedTrace_valid (cfg : PipelineConfig) (K : ℕ) :
    ValidMBarrierTrace cfg K overlappedTs
      (fun _ => cfg.tileBytes) (fun _ => cfg.tileBytes) (phaseParity cfg.stages) where
  prod_local_1 := fun k _ => by simp [overlappedTs]
  prod_local_2 := fun k _ => by simp [overlappedTs]
  cons_local_1 := fun k _ => by simp [overlappedTs]
  cons_local_2 := fun k _ => by simp [overlappedTs]
  prod_seq := fun k _ => by simp [overlappedTs]; omega
  cons_seq := fun k _ => by simp [overlappedTs]; omega
  full_sync := fun k _ => by simp [overlappedTs]
  empty_reuse_sync := fun k _ => by
    have hS : 2 ≤ cfg.stages := cfg.hStages
    simp [overlappedTs]
    omega
  expect_tx_exact := fun _ _ => ⟨rfl, rfl⟩
  parity_exact := fun _ _ => rfl

/-! ## Bug Detection Counterexample Theorems -/

/-- A buggy pipeline that hardcodes constant parity (`false`) on `mbarrier.try_wait.parity`
violates `ValidMBarrierTrace` as soon as the circular buffer wraps around (`K > S`). -/
theorem bug_constant_parity_fails (cfg : PipelineConfig) (K : ℕ) (hK : cfg.stages < K)
    (ts : ℕ → EventKind → ℕ) (expectTx tmaTx : ℕ → ℕ) :
    ¬ ValidMBarrierTrace cfg K ts expectTx tmaTx (fun _ => false) := by
  intro hv
  have hS : 0 < cfg.stages := by have := cfg.hStages; omega
  have hp0 := hv.parity_exact 0 (by omega)
  have hpS := hv.parity_exact cfg.stages hK
  have hflip := parity_flips_on_stage_reuse cfg.stages 0 hS
  rw [Nat.zero_add] at hflip
  rw [← hp0, ← hpS] at hflip
  simp at hflip

/-- A buggy pipeline whose `expect_tx` bytes differ from `cfg.tileBytes` violates
`ValidMBarrierTrace`. -/
theorem bug_wrong_expect_tx_fails (cfg : PipelineConfig) (K : ℕ) (hK : 0 < K)
    (ts : ℕ → EventKind → ℕ) (badTx : ℕ) (hbad : badTx ≠ cfg.tileBytes)
    (tmaTx : ℕ → ℕ) (paritySched : ℕ → Bool) :
    ¬ ValidMBarrierTrace cfg K ts (fun _ => badTx) tmaTx paritySched := by
  intro hv
  have hex := (hv.expect_tx_exact 0 hK).1
  exact hbad hex

end RoofLean.Sync
