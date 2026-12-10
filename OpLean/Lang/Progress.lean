/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.CfgAsync
public import OpLean.Lang.InflightGroup

/-!
# Deadlock-Free Progress and Non-Vacuous Run Existence (`OpLean.Lang.Progress`)

With halted waves permitted to pass `s_barrier` (matching AMDGPU hardware), neither `CfgAsyncStep`
nor `InflightStep` has any reachable stuck non-terminal state:

1. **`cfgAsync_progress`**: Every state with at least one non-halted wave (`∃ w, s.pos w ≠ none`)
   takes a `CfgAsyncStep` (unconditionally, with zero program or state invariants).
2. **`inflight_progress`**: Every state with at least one non-halted wave or pending memory entry
   (`∃ w, s.pos w ≠ none ∨ s.pend w ≠ []`) takes an `InflightStep` (unconditionally: any non-empty
   pending queue can perform or retire its oldest entry `i = 0`, and when all queues are empty any
   `s_waitcnt` / `s_waitcnt_vscnt` passes with counter `0`).
3. **`LockWalk.toCfgAsyncExec` & `cfgAsyncRun_exists`**: Every finite lock-step walk `LockWalk`
   from `(0, 0)` embeds constructively into a complete `CfgAsyncRun` ending in
   `MProg.lockRun (σ.map cfgItem) st₀`.
4. **`cfgAsyncRun_to_inflightRun` & `inflightRun_exists`**: For any `progInflightWf` program, every
   `CfgAsyncRun` (and hence every `LockWalk`) embeds constructively into a complete `InflightRun`
   (issuing, performing, and retiring each memory instruction immediately).
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Unconditional Deadlock-Free Progress
-- ===========================================================================

/-- **Progress for `CfgAsyncStep`.** Any state with at least one active wave can step. -/
theorem cfgAsync_progress {NW W : Nat} (prog : Cdna3Program) (s : CfgAsyncState NW W)
    (h : ∃ w : Fin NW, s.pos w ≠ none) :
    ∃ s', CfgAsyncStep prog s s' := by
  by_cases hnonbar : ∃ w : Fin NW, ∃ p : CfgPos,
      s.pos w = some p ∧ cfgInstrAt prog p ≠ some .sBarrier
  · obtain ⟨w, p, hp, hnb⟩ := hnonbar
    cases hi : cfgInstrAt prog p with
    | none => exact ⟨_, CfgAsyncStep.fallOff s w p hp hi⟩
    | some ins =>
        have hne : ins ≠ .sBarrier := fun he => hnb (by rw [hi, he])
        exact ⟨_, CfgAsyncStep.wave s w p ins hp hi hne⟩
  · refine ⟨_, CfgAsyncStep.barrier s (fun w p hp => ?_) h⟩
    exact Classical.byContradiction fun hnb => hnonbar ⟨w, p, hp, hnb⟩

/-- **Progress for `InflightStep`.** Any state with at least one active wave or pending memory
operation can step. -/
theorem inflight_progress {NW W : Nat} (prog : Cdna3Program) (s : InflightState NW W)
    (h : ∃ w : Fin NW, s.pos w ≠ none ∨ s.pend w ≠ []) :
    ∃ s', InflightStep prog s s' := by
  by_cases hpend : ∃ w : Fin NW, s.pend w ≠ []
  · obtain ⟨w, hne⟩ := hpend
    cases hpw : s.pend w with
    | nil => exact absurd hpw hne
    | cons e₀ rest =>
        have hget : (s.pend w)[0]? = some e₀ := by simp [hpw]
        cases hres : e₀.result with
        | none =>
            have hpo : PerformOk (s.pend w) (s.wg.waves w) 0 e₀ :=
              ⟨hres, fun j hj => absurd hj (Nat.not_lt_zero j)⟩
            exact ⟨_, InflightStep.perform s w 0 e₀ hget hpo⟩
        | some v =>
            have hro : RetireOrderOk (s.pend w) 0 e₀ := by
              unfold RetireOrderOk
              cases e₀.queue with
              | lgkm => exact Or.inr (fun j hj => absurd hj (Nat.not_lt_zero j))
              | vm => exact fun j hj => absurd hj (Nat.not_lt_zero j)
              | vs => exact fun j hj => absurd hj (Nat.not_lt_zero j)
            exact ⟨_, InflightStep.retire s w 0 e₀ v hget hres hro⟩
  · have hallEmpty : ∀ w : Fin NW, s.pend w = [] :=
      fun w => Classical.byContradiction fun hne => hpend ⟨w, hne⟩
    have hact : ∃ w : Fin NW, s.pos w ≠ none := by
      obtain ⟨w, hw | hw⟩ := h
      · exact ⟨w, hw⟩
      · exact absurd (hallEmpty w) hw
    by_cases hnonbar : ∃ w : Fin NW, ∃ p : CfgPos,
        s.pos w = some p ∧ cfgInstrAt prog p ≠ some .sBarrier
    · obtain ⟨w, p, hp, hnb⟩ := hnonbar
      cases hi : cfgInstrAt prog p with
      | none => exact ⟨_, InflightStep.fallOff s w p hp hi⟩
      | some ins =>
          have hne : ins ≠ .sBarrier := fun he => hnb (by rw [hi, he])
          cases hq : hwQueue? prog.arch ins with
          | some q => exact ⟨_, InflightStep.issue s w p ins q hp hi hq⟩
          | none =>
              cases hsync : isSyncInstr ins with
              | false => exact ⟨_, InflightStep.exec s w p ins hp hi hq hsync⟩
              | true =>
                  have hemp : s.pend w = [] := hallEmpty w
                  cases ins with
                  | sWaitcnt vm lgkm =>
                      refine ⟨_, InflightStep.waitcnt s w p vm lgkm hp hi ?_ ?_⟩ <;>
                        simp [queueCount, hemp]
                  | sWaitcntVscnt k =>
                      refine ⟨_, InflightStep.waitVs s w p k hp hi ?_⟩
                      simp [queueCount, hemp]
                  | sBarrier => exact absurd rfl hne
                  | _ => simp [isSyncInstr] at hsync
    · refine ⟨_, InflightStep.barrier s (fun w p hp => ?_) hact⟩
      exact Classical.byContradiction fun hnb => hnonbar ⟨w, p, hp, hnb⟩

-- ===========================================================================
-- 2. Constructive Run Existence from `LockWalk` (`cfgAsyncRun_exists`)
-- ===========================================================================

private theorem cfgExec_trans {NW W : Nat} {prog : Cdna3Program}
    {s₁ s₂ s₃ : CfgAsyncState NW W}
    (h₁ : CfgAsyncExec prog s₁ s₂) (h₂ : CfgAsyncExec prog s₂ s₃) :
    CfgAsyncExec prog s₁ s₃ := by
  induction h₁ with
  | refl => exact h₂
  | step hs _ ih => exact .step hs (ih h₂)

private theorem inflightExec_trans {NW W : Nat} {prog : Cdna3Program}
    {s₁ s₂ s₃ : InflightState NW W}
    (h₁ : InflightExec prog s₁ s₂) (h₂ : InflightExec prog s₂ s₃) :
    InflightExec prog s₁ s₃ := by
  induction h₁ with
  | refl => exact h₂
  | step hs _ ih => exact .step hs (ih h₂)

omit [OpLean.Lang.HwFp] in
private theorem applyWaves_lift_waves_not_mem {NW W : Nat} (o : WaveOp W)
    (ws : List (Fin NW)) (st : BvWorkgroupState NW W) {u : Fin NW} (hu : u ∉ ws) :
    (applyWaves o.lift ws st).waves u = st.waves u := by
  induction ws generalizing st with
  | nil => rfl
  | cons w rest ih =>
      have huw : u ≠ w := fun h => hu (by simp [h])
      have hurest : u ∉ rest := fun h => hu (List.mem_cons_of_mem w h)
      exact (ih _ hurest).trans (applyWaveResult_waves_ne st _ huw)

private theorem fallOff_waves_exec {NW W : Nat} {prog : Cdna3Program} {p : CfgPos}
    (hnone : cfgInstrAt prog p = none) (st : BvWorkgroupState NW W) :
    ∀ (ws : List (Fin NW)), ws.Nodup →
      CfgAsyncExec prog
        ⟨st, fun u => if u ∈ ws then some p else none⟩
        ⟨st, fun _ => none⟩
  | [], _ => .refl _
  | w :: rest, hnd => by
      have ⟨hw_not, hnd'⟩ := List.nodup_cons.1 hnd
      have hp : (if w ∈ w :: rest then some p else none) = some p := by simp
      have hstep := CfgAsyncStep.fallOff
        ⟨st, fun u => if u ∈ w :: rest then some p else none⟩ w p hp hnone
      have hpos_eq :
          (fun u => if u = w then none else if u ∈ w :: rest then some p else none) =
          (fun u => if u ∈ rest then some p else none) := by
        funext u
        by_cases hu : u = w
        · subst hu; simp [hw_not]
        · simp [hu]
      exact .step (hpos_eq ▸ hstep) (fallOff_waves_exec hnone st rest hnd')

private theorem wave_list_exec {NW W : Nat} {prog : Cdna3Program} {p : CfgPos}
    {ins : Cdna3Instr} (hins : cfgInstrAt prog p = some ins) (hnb : ins ≠ .sBarrier)
    (b : Bool) :
    ∀ (ws : List (Fin NW)) (cur : BvWorkgroupState NW W),
      ws.Nodup →
      (∀ u ∈ ws, ((applyWaves (instrOp ins).lift ws cur).waves u).scc = b) →
      CfgAsyncExec prog
        ⟨cur, fun u => if u ∈ ws then some p else cfgSucc p ins b⟩
        ⟨applyWaves (instrOp ins).lift ws cur, fun _ => cfgSucc p ins b⟩
  | [], cur, _, _ => .refl _
  | w :: rest, cur, hnd, hscc => by
      have ⟨hw_not, hnd'⟩ := List.nodup_cons.1 hnd
      let cur' := applyWaveResult cur w (execBvInstr ins (waveView cur w))
      have hw_scc : (execBvInstr ins (waveView cur w)).scc = b := by
        have h1 := hscc w List.mem_cons_self
        have h2 : (applyWaves (instrOp ins).lift (w :: rest) cur).waves w =
            cur'.waves w :=
          applyWaves_lift_waves_not_mem (instrOp ins) rest cur' hw_not
        rw [h2] at h1
        simpa [cur', applyWaveResult_waves_same] using h1
      have hp : (if w ∈ w :: rest then some p else cfgSucc p ins b) = some p := by simp
      have hstep := CfgAsyncStep.wave
        ⟨cur, fun u => if u ∈ w :: rest then some p else cfgSucc p ins b⟩ w p ins hp hins hnb
      have hpos_eq :
          (fun u => if u = w then cfgSucc p ins (execBvInstr ins (waveView cur w)).scc
            else if u ∈ w :: rest then some p else cfgSucc p ins b) =
          (fun u => if u ∈ rest then some p else cfgSucc p ins b) := by
        funext u
        by_cases hu : u = w
        · subst hu; simp [hw_not, hw_scc]
        · simp [hu]
      have hscc' : ∀ u ∈ rest, ((applyWaves (instrOp ins).lift rest cur').waves u).scc = b :=
        fun u hu => hscc u (List.mem_cons_of_mem w hu)
      exact .step (hpos_eq ▸ hstep) (wave_list_exec hins hnb b rest cur' hnd' hscc')

/-- **Constructive embedding of `LockWalk` into `CfgAsyncExec`.** -/
theorem LockWalk.toCfgAsyncExec {NW W : Nat} (hNW : 0 < NW) {prog : Cdna3Program}
    {pos₀ : Option CfgPos} {st₀ : BvWorkgroupState NW W} {σ : List Cdna3Instr}
    (hw : LockWalk prog pos₀ st₀ σ) :
    CfgAsyncExec prog ⟨st₀, fun _ => pos₀⟩
      ⟨MProg.lockRun (σ.map (cfgItem (W := W))) st₀, fun _ => none⟩ := by
  induction hw with
  | halted st => exact .refl _
  | fallOff p st hnone =>
      have hinit : (fun _ : Fin NW => (some p : Option CfgPos)) =
          (fun u => if u ∈ List.finRange NW then some p else none) := by
        funext u; simp [List.mem_finRange]
      rw [hinit]
      exact fallOff_waves_exec hnone st (List.finRange NW) (List.nodup_finRange NW)
  | @step p ins b st tail hins hscc _ ih =>
      by_cases hbar : ins = .sBarrier
      · subst hbar
        let w0 : Fin NW := ⟨0, hNW⟩
        have hstep := CfgAsyncStep.barrier ⟨st, fun _ => some p⟩
          (fun _ q hq => by cases hq; exact hins)
          ⟨w0, by simp⟩
        have h1 : ({ wg := st, pos := fun _ => (some p).map fun q => (q.1, q.2 + 1) } :
            CfgAsyncState NW W) = ⟨MProg.lockRun [cfgItem .sBarrier] st, fun _ => cfgSucc p .sBarrier b⟩ := by
          rfl
        rw [h1] at hstep
        exact .step hstep ih
      · have hci : cfgItem (W := W) ins = .op (instrOp ins) := by
          unfold cfgItem; simp
        have hinit : (fun _ : Fin NW => (some p : Option CfgPos)) =
            (fun u => if u ∈ List.finRange NW then some p else cfgSucc p ins b) := by
          funext u; simp [List.mem_finRange]
        have hscc_all : ∀ u ∈ List.finRange NW,
            ((applyWaves (instrOp ins).lift (List.finRange NW) st).waves u).scc = b := by
          intro u _
          have h := hscc u
          rwa [hci] at h
        have hex1 := wave_list_exec hins hbar b (List.finRange NW) st (List.nodup_finRange NW) hscc_all
        rw [← hinit] at hex1
        have hrun_eq : MProg.lockRun ((ins :: tail).map (cfgItem (W := W))) st =
            MProg.lockRun (List.map (cfgItem (W := W)) tail)
              (applyWaves (instrOp ins).lift (List.finRange NW) st) := by
          simp only [List.map_cons, hci]
          rfl
        have ih' : CfgAsyncExec prog
            ⟨applyWaves (instrOp ins).lift (List.finRange NW) st, fun _ => cfgSucc p ins b⟩
            ⟨MProg.lockRun (List.map (cfgItem (W := W)) tail)
              (applyWaves (instrOp ins).lift (List.finRange NW) st), fun _ => none⟩ := by
          rw [hci] at ih
          exact ih
        rw [hrun_eq]
        exact cfgExec_trans hex1 ih'

/-- Every finite `LockWalk` from `(0, 0)` realizes a complete `CfgAsyncRun` ending in the lock-step
final state. -/
theorem cfgAsyncRun_of_lockWalk {NW W : Nat} (hNW : 0 < NW) {prog : Cdna3Program}
    {st₀ : BvWorkgroupState NW W} {σ : List Cdna3Instr}
    (hw : LockWalk prog (some (0, 0)) st₀ σ) :
    CfgAsyncRun prog st₀ (MProg.lockRun (σ.map (cfgItem (W := W))) st₀) :=
  hw.toCfgAsyncExec hNW

/-- **Non-vacuity (`CfgAsyncRun`).** Every finite `LockWalk` from `(0, 0)` witnesses existence of
at least one complete `CfgAsyncRun`. -/
theorem cfgAsyncRun_exists {NW W : Nat} (hNW : 0 < NW) {prog : Cdna3Program}
    {st₀ : BvWorkgroupState NW W} {σ : List Cdna3Instr}
    (hw : LockWalk prog (some (0, 0)) st₀ σ) :
    ∃ stF, CfgAsyncRun prog st₀ stF :=
  ⟨_, cfgAsyncRun_of_lockWalk hNW hw⟩

-- ===========================================================================
-- 3. Constructive Embedding of `CfgAsyncRun` into `InflightRun` (`inflightRun_exists`)
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
private theorem applyWaveResult_self_view {NW W : Nat} (st : BvWorkgroupState NW W) (w : Fin NW) :
    applyWaveResult st w (waveView st w) = st := by
  refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
  funext u
  by_cases h : u = w
  · subst h; simp [applyWaveResult, privOfWaveState, waveView]
  · simp [applyWaveResult, h]

/-- One step of `CfgAsyncStep` embeds into `InflightExec` with empty pending queues (issuing,
performing, and retiring memory operations immediately). -/
theorem cfgAsyncStep_to_inflightExec {NW W : Nat} {prog : Cdna3Program}
    (hwf : progInflightWf prog = true) {c c' : CfgAsyncState NW W}
    (hs : CfgAsyncStep prog c c') :
    InflightExec prog ⟨c.wg, c.pos, fun _ => []⟩ ⟨c'.wg, c'.pos, fun _ => []⟩ := by
  cases hs with
  | fallOff w p hp hnone =>
      exact .step (InflightStep.fallOff ⟨c.wg, c.pos, fun _ => []⟩ w p hp hnone) (.refl _)
  | barrier hbar hexist =>
      exact .step (InflightStep.barrier ⟨c.wg, c.pos, fun _ => []⟩ hbar hexist) (.refl _)
  | wave w p ins hp hins hnb =>
      cases hq : hwQueue? prog.arch ins with
      | none =>
          cases hsync : isSyncInstr ins with
          | false =>
              exact .step (InflightStep.exec ⟨c.wg, c.pos, fun _ => []⟩ w p ins hp hins hq hsync)
                (.refl _)
          | true =>
              cases ins with
              | sWaitcnt vm lgkm =>
                  have hs1 := InflightStep.waitcnt ⟨c.wg, c.pos, fun _ => []⟩ w p vm lgkm hp hins
                    (Nat.zero_le _) (Nat.zero_le _)
                  have heq : applyWaveResult c.wg w
                      (execBvInstr (.sWaitcnt vm lgkm) (waveView c.wg w)) = c.wg :=
                    applyWaveResult_self_view c.wg w
                  rw [heq]
                  exact .step hs1 (.refl _)
              | sWaitcntVscnt k =>
                  have hs1 := InflightStep.waitVs ⟨c.wg, c.pos, fun _ => []⟩ w p k hp hins
                    (Nat.zero_le _)
                  have heq : applyWaveResult c.wg w
                      (execBvInstr (.sWaitcntVscnt k) (waveView c.wg w)) = c.wg :=
                    applyWaveResult_self_view c.wg w
                  rw [heq]
                  exact .step hs1 (.refl _)
              | sBarrier => exact absurd rfl hnb
              | _ => simp [isSyncInstr] at hsync
      | some q =>
          have hwfi : instrInflightWf prog.arch ins = true :=
            (instr_wf_of_cfgInstrAt hwf hins).1
          let e₀ : InflightOp W := { ins := ins, queue := q, issueRegs := c.wg.waves w }
          let pos' := updWave c.pos w (cfgSucc p ins (c.wg.waves w).scc)
          let s₁ : InflightState NW W :=
            ⟨c.wg, pos', updWave (fun _ => []) w [e₀]⟩
          have hIssue : InflightStep prog ⟨c.wg, c.pos, fun _ => []⟩ s₁ :=
            InflightStep.issue ⟨c.wg, c.pos, fun _ => []⟩ w p ins q hp hins hq
          have hget₁ : (s₁.pend w)[0]? = some e₀ := by simp [s₁, updWave]
          have hpo₁ : PerformOk (s₁.pend w) (s₁.wg.waves w) 0 e₀ :=
            ⟨rfl, fun j hj => absurd hj (Nat.not_lt_zero j)⟩
          let vRes := e₀.perform c.wg (c.wg.waves w)
          let e₁ : InflightOp W := { e₀ with result := some vRes }
          let s₂ : InflightState NW W :=
            ⟨{ c.wg with hbm := vRes.hbm, lds := vRes.lds }, pos',
              updWave (fun _ => []) w [e₁]⟩
          have hPerf0 := InflightStep.perform (prog := prog) s₁ w 0 e₀ hget₁ hpo₁
          have hs2_eq :
              ({ s₁ with
                wg := { s₁.wg with
                  hbm := (e₀.perform s₁.wg (s₁.wg.waves w)).hbm
                  lds := (e₀.perform s₁.wg (s₁.wg.waves w)).lds }
                pend := updWave s₁.pend w
                  ((s₁.pend w).set 0 { e₀ with result := some (e₀.perform s₁.wg (s₁.wg.waves w)) }) } :
                InflightState NW W) = s₂ := by
            simp only [s₁, s₂, vRes, e₁]
            congr 1
            funext u
            by_cases hu : u = w
            · subst hu; simp [updWave]
            · simp [updWave, hu]
          have hPerf : InflightStep prog s₁ s₂ := hs2_eq ▸ hPerf0
          have hget₂ : (s₂.pend w)[0]? = some e₁ := by simp [s₂, updWave]
          have hro₂ : RetireOrderOk (s₂.pend w) 0 e₁ := by
            unfold RetireOrderOk
            cases e₁.queue with
            | lgkm => exact Or.inr (fun j hj => absurd hj (Nat.not_lt_zero j))
            | vm => exact fun j hj => absurd hj (Nat.not_lt_zero j)
            | vs => exact fun j hj => absurd hj (Nat.not_lt_zero j)
          have hRet0 := InflightStep.retire (prog := prog) s₂ w 0 e₁ vRes hget₂ rfl hro₂
          have hscc_eq : (execBvInstr ins (waveView c.wg w)).scc = (c.wg.waves w).scc :=
            execBvInstr_scc_frame ins (waveView c.wg w) (instrWritesScc_eq_false_of_hwQueue hq)
          have hwg_eq :
              applyWaveResult c.wg w (execBvInstr ins (waveView c.wg w)) =
              { s₂.wg with waves := updWave s₂.wg.waves w (retireRegs e₁.ins (s₂.wg.waves w) vRes) } :=
            applyWaveResult_execBvInstr_eq_perform_retire hq hwfi c.wg w
          have hpend_eq :
              updWave s₂.pend w ((s₂.pend w).eraseIdx 0) = (fun _ : Fin NW => ([] : List (InflightOp W))) := by
            funext u
            by_cases hu : u = w
            · subst hu; simp [s₂, updWave]
            · simp [s₂, updWave, hu]
          have hpos_eq :
              (fun u => if u = w then cfgSucc p ins (execBvInstr ins (waveView c.wg w)).scc
                else c.pos u) = pos' := by
            funext u
            by_cases hu : u = w
            · subst hu; simp [pos', hscc_eq]
            · simp [pos', updWave, hu]
          have hRet : InflightStep prog s₂
              ⟨applyWaveResult c.wg w (execBvInstr ins (waveView c.wg w)),
               (fun u => if u = w then cfgSucc p ins (execBvInstr ins (waveView c.wg w)).scc
                 else c.pos u),
               fun _ => []⟩ := by
            rw [hwg_eq, hpos_eq, ← hpend_eq]
            exact hRet0
          exact .step hIssue (.step hPerf (.step hRet (.refl _)))

/-- Multi-step embedding of `CfgAsyncExec` into `InflightExec`. -/
theorem cfgAsyncExec_to_inflightExec {NW W : Nat} {prog : Cdna3Program}
    (hwf : progInflightWf prog = true) {c c' : CfgAsyncState NW W}
    (hex : CfgAsyncExec prog c c') :
    InflightExec prog ⟨c.wg, c.pos, fun _ => []⟩ ⟨c'.wg, c'.pos, fun _ => []⟩ := by
  induction hex with
  | refl => exact .refl _
  | step hs _ ih => exact inflightExec_trans (cfgAsyncStep_to_inflightExec hwf hs) ih

/-- Every complete `CfgAsyncRun` of a well-formed program is a complete `InflightRun`. -/
theorem cfgAsyncRun_to_inflightRun {NW W : Nat} {prog : Cdna3Program}
    (hwf : progInflightWf prog = true) {st₀ stF : BvWorkgroupState NW W}
    (hrun : CfgAsyncRun prog st₀ stF) :
    InflightRun prog st₀ stF :=
  cfgAsyncExec_to_inflightExec hwf hrun

/-- Every finite `LockWalk` from `(0, 0)` of a well-formed program realizes a complete
`InflightRun` ending in the lock-step final state. -/
theorem inflightRun_of_lockWalk {NW W : Nat} (hNW : 0 < NW) {prog : Cdna3Program}
    (hwf : progInflightWf prog = true) {st₀ : BvWorkgroupState NW W} {σ : List Cdna3Instr}
    (hw : LockWalk prog (some (0, 0)) st₀ σ) :
    InflightRun prog st₀ (MProg.lockRun (σ.map (cfgItem (W := W))) st₀) :=
  cfgAsyncRun_to_inflightRun hwf (cfgAsyncRun_of_lockWalk hNW hw)

/-- **Non-vacuity (`InflightRun`).** Every finite `LockWalk` from `(0, 0)` of a well-formed program
witnesses existence of at least one complete `InflightRun`. -/
theorem inflightRun_exists {NW W : Nat} (hNW : 0 < NW) {prog : Cdna3Program}
    (hwf : progInflightWf prog = true) {st₀ : BvWorkgroupState NW W} {σ : List Cdna3Instr}
    (hw : LockWalk prog (some (0, 0)) st₀ σ) :
    ∃ stF, InflightRun prog st₀ stF :=
  ⟨_, inflightRun_of_lockWalk hNW hwf hw⟩

end OpLean.Lang
