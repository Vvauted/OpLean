/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.Progress
public import OpLean.High.InflightEmitCore

/-!
# Deadlock-Free Progress and Constructive Run Existence on `vk.emitted`
(`OpLean.High.EmittedProgress`)

Extends `OpLean.Lang.Progress` (`cfgAsync_progress`, `inflight_progress`, `cfgAsyncRun_exists`,
`inflightRun_exists`) across fallthrough elision (`elideFallthrough`), RDNA3 hazard-wait insertion
(`gfx11FixHazards`), and `UserSGPRInit16Bug` user-SGPR prologue prepending (`addUserSgprPrologue`)
all the way to the emitted ELF64 `.co` program `vk.emitted`:

1. **`cfgFtAsync_progress` & `inflightFt_progress`**: Unconditional deadlock-free progress on
   `CfgFtAsyncStep` and `InflightFtStep` (including `vk.emitted`).
2. **`cfgAsyncRun_to_cfgFtAsyncRun_elide`**: Constructive forward lifting from `CfgAsyncRun prog`
   to `CfgFtAsyncRun (elideFallthrough prog)` for any block-terminated program (`compileKernel k`).
3. **`cfgFtAsyncRun_to_gfx11FixHazards` & `cfgFtAsyncRun_to_gfx11EmitStage`**: Constructive forward
   lifting across inserted `s_waitcnt_depctr` / `v_nop` waits and the Wave32 user-SGPR prologue
   from `abiLaunchBvWorkgroupState`.
4. **`cfgFtAsyncRun_to_inflightFtRun` & `VerifiedKernel.emitted_inflightFtRun_of_lockWalk`**:
   Constructive embedding into `InflightFtRun vk.emitted`.
5. **`inflightFtRun_emitted_exists_of_lockTraceCert`**: Non-vacuity on `vk.emitted` — every
   `LockTraceCert` witnesses `∃ stF, InflightFtRun vk.emitted stLaunch stF ∧ P stF`.
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Unconditional Progress for Fallthrough Machines (`CfgFtAsyncStep`, `InflightFtStep`)
-- ===========================================================================

/-- **Progress for `CfgFtAsyncStep`.** Any state with at least one active wave can step. -/
theorem cfgFtAsync_progress {NW W : Nat} (prog : Cdna3Program) (s : CfgAsyncState NW W)
    (h : ∃ w : Fin NW, s.pos w ≠ none) :
    ∃ s', CfgFtAsyncStep prog s s' := by
  by_cases hnonbar : ∃ w : Fin NW, ∃ p : CfgPos,
      s.pos w = some p ∧ cfgInstrAt prog p ≠ some .sBarrier
  · obtain ⟨w, p, hp, hnb⟩ := hnonbar
    cases hi : cfgInstrAt prog p with
    | none => exact ⟨_, CfgFtAsyncStep.fallThrough s w p hp hi⟩
    | some ins =>
        have hne : ins ≠ .sBarrier := fun he => hnb (by rw [hi, he])
        exact ⟨_, CfgFtAsyncStep.wave s w p ins hp hi hne⟩
  · refine ⟨_, CfgFtAsyncStep.barrier s (fun w p hp => ?_) h⟩
    exact Classical.byContradiction fun hnb => hnonbar ⟨w, p, hp, hnb⟩

/-- **Progress for `InflightFtStep`.** Any state with at least one active wave or pending memory
operation can step (including on `vk.emitted`). -/
theorem inflightFt_progress {NW W : Nat} (prog : Cdna3Program) (s : InflightState NW W)
    (h : ∃ w : Fin NW, s.pos w ≠ none ∨ s.pend w ≠ []) :
    ∃ s', InflightFtStep prog s s' := by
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
            exact ⟨_, InflightFtStep.perform s w 0 e₀ hget hpo⟩
        | some v =>
            have hro : RetireOrderOk (s.pend w) 0 e₀ := by
              unfold RetireOrderOk
              cases e₀.queue with
              | lgkm => exact Or.inr (fun j hj => absurd hj (Nat.not_lt_zero j))
              | vm => exact fun j hj => absurd hj (Nat.not_lt_zero j)
              | vs => exact fun j hj => absurd hj (Nat.not_lt_zero j)
            exact ⟨_, InflightFtStep.retire s w 0 e₀ v hget hres hro⟩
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
      | none => exact ⟨_, InflightFtStep.fallThrough s w p hp hi⟩
      | some ins =>
          have hne : ins ≠ .sBarrier := fun he => hnb (by rw [hi, he])
          cases hq : hwQueue? prog.arch ins with
          | some q => exact ⟨_, InflightFtStep.issue s w p ins q hp hi hq⟩
          | none =>
              cases hsync : isSyncInstr ins with
              | false => exact ⟨_, InflightFtStep.exec s w p ins hp hi hq hsync⟩
              | true =>
                  have hemp : s.pend w = [] := hallEmpty w
                  cases ins with
                  | sWaitcnt vm lgkm =>
                      refine ⟨_, InflightFtStep.waitcnt s w p vm lgkm hp hi ?_ ?_⟩ <;>
                        simp [queueCount, hemp]
                  | sWaitcntVscnt k =>
                      refine ⟨_, InflightFtStep.waitVs s w p k hp hi ?_⟩
                      simp [queueCount, hemp]
                  | sBarrier => exact absurd rfl hne
                  | _ => simp [isSyncInstr] at hsync
    · refine ⟨_, InflightFtStep.barrier s (fun w p hp => ?_) hact⟩
      exact Classical.byContradiction fun hnb => hnonbar ⟨w, p, hp, hnb⟩

-- ===========================================================================
-- 2. Forward Lifting: `CfgAsyncRun prog` → `CfgFtAsyncRun (elideFallthrough prog)`
-- ===========================================================================

private theorem cfgFtExec_trans {NW W : Nat} {prog : Cdna3Program}
    {s₁ s₂ s₃ : CfgAsyncState NW W}
    (h₁ : CfgFtAsyncExec prog s₁ s₂) (h₂ : CfgFtAsyncExec prog s₂ s₃) :
    CfgFtAsyncExec prog s₁ s₃ := by
  induction h₁ with
  | refl => exact h₂
  | step hs _ ih => exact .step hs (ih h₂)

private theorem inflightFtExec_trans {NW W : Nat} {prog : Cdna3Program}
    {s₁ s₂ s₃ : InflightState NW W}
    (h₁ : InflightFtExec prog s₁ s₂) (h₂ : InflightFtExec prog s₂ s₃) :
    InflightFtExec prog s₁ s₃ := by
  induction h₁ with
  | refl => exact h₂
  | step hs _ ih => exact .step hs (ih h₂)

omit [OpLean.Lang.HwFp] in
private theorem elideFallthrough_cfgInstrAt_of_not_branch {prog : Cdna3Program} {p : CfgPos}
    {ins : Cdna3Instr} (h : cfgInstrAt prog p = some ins) (hnb : ∀ t, ins ≠ .sBranch t) :
    cfgInstrAt (elideFallthrough prog) p = some ins := by
  cases hel : cfgInstrAt (elideFallthrough prog) p with
  | some ins' =>
      have h' := elideFallthrough_cfgInstrAt_some hel
      rw [h] at h'
      exact congrArg some (Option.some.inj h').symm
  | none =>
      cases hb : prog.blocks[p.1]? with
      | none => simp [cfgInstrAt, hb] at h
      | some blk =>
          obtain ⟨nid, heq, _⟩ := elideFallthrough_fallThrough hb h hel
          exact absurd heq (hnb nid)

theorem cfgAsyncStep_to_cfgFtAsyncStep_elide {NW W : Nat} {prog : Cdna3Program}
    (hT : ∀ b ∈ prog.blocks, EndsInTermOrBranch b.instrs) {s s' : CfgAsyncState NW W}
    (hs : CfgAsyncStep prog s s') (hG : s.Good prog) :
    CfgFtAsyncStep (elideFallthrough prog) s s' ∧ s'.Good prog := by
  cases hs with
  | fallOff w p hp hnone =>
      rcases hG w p hp with hb | hsome
      · have hel : cfgInstrAt (elideFallthrough prog) p = none := by
          simp [cfgInstrAt, elideFallthrough_blocks_getElem?, hb]
        have hft : cfgFtNext (elideFallthrough prog) p = none := by
          simp [cfgFtNext, elideFallthrough_blocks_getElem?, hb]
        have hstep := CfgFtAsyncStep.fallThrough s w p hp hel
        rw [hft] at hstep
        refine ⟨hstep, fun u q hq => ?_⟩
        simp only at hq
        split at hq
        · cases hq
        · exact hG u q hq
      · rw [hnone] at hsome; simp at hsome
  | barrier hbar hexist =>
      have hbar' : ∀ w p, s.pos w = some p →
          cfgInstrAt (elideFallthrough prog) p = some .sBarrier :=
        fun w p hp => elideFallthrough_cfgInstrAt_of_not_branch (hbar w p hp)
          (fun _ h => by cases h)
      refine ⟨CfgFtAsyncStep.barrier s hbar' hexist, fun u q hq => ?_⟩
      cases hpu : s.pos u with
      | none => simp [hpu] at hq
      | some pu =>
          simp only [hpu, Option.map_some, Option.some.injEq] at hq
          subst hq
          exact cfgGoodPos_next hT (hbar u pu hpu) (by intro h; cases h) (fun _ h => by cases h)
  | wave w p ins hp hins hnb =>
      cases hel : cfgInstrAt (elideFallthrough prog) p with
      | some ins' =>
          have heq : ins' = ins := by
            have h' := elideFallthrough_cfgInstrAt_some hel
            rw [hins] at h'
            exact (Option.some.inj h').symm
          subst heq
          refine ⟨CfgFtAsyncStep.wave s w p ins' hp hel hnb, fun u q hq => ?_⟩
          simp only at hq
          split at hq
          · exact cfgGoodPos_succ hT hins hq
          · exact hG u q hq
      | none =>
          cases hb : prog.blocks[p.1]? with
          | none => simp [cfgInstrAt, hb] at hins
          | some blk =>
              obtain ⟨nid, rfl, hft⟩ := elideFallthrough_fallThrough hb hins hel
              have hstep := CfgFtAsyncStep.fallThrough s w p hp hel
              rw [hft] at hstep
              have heq_st :
                  ({ wg := applyWaveResult s.wg w (execBvInstr (.sBranch nid) (waveView s.wg w))
                     pos := fun u => if u = w then
                       cfgSucc p (.sBranch nid) (execBvInstr (.sBranch nid) (waveView s.wg w)).scc
                     else s.pos u } : CfgAsyncState NW W) =
                  { s with pos := fun u => if u = w then some (nid, 0) else s.pos u } := by
                show ({ wg := applyWaveResult s.wg w (waveView s.wg w)
                        pos := fun u => if u = w then some (nid, 0) else s.pos u } :
                      CfgAsyncState NW W) = _
                rw [applyWaveResult_waveView_self]
              rw [heq_st]
              refine ⟨hstep, fun u q hq => ?_⟩
              simp only at hq
              split at hq
              · cases hq; exact cfgGoodPos_target hT nid
              · exact hG u q hq

theorem cfgAsyncExec_to_cfgFtAsyncExec_elide {NW W : Nat} {prog : Cdna3Program}
    (hT : ∀ b ∈ prog.blocks, EndsInTermOrBranch b.instrs) {s t : CfgAsyncState NW W}
    (hex : CfgAsyncExec prog s t) (hG : s.Good prog) :
    CfgFtAsyncExec (elideFallthrough prog) s t := by
  induction hex with
  | refl => exact .refl _
  | step hs _ ih =>
      obtain ⟨hs', hG'⟩ := cfgAsyncStep_to_cfgFtAsyncStep_elide hT hs hG
      exact .step hs' (ih hG')

theorem cfgAsyncRun_to_cfgFtAsyncRun_elide {NW W : Nat} {prog : Cdna3Program}
    (hT : ∀ b ∈ prog.blocks, EndsInTermOrBranch b.instrs) {st₀ stF : BvWorkgroupState NW W}
    (hrun : CfgAsyncRun prog st₀ stF) :
    CfgFtAsyncRun (elideFallthrough prog) st₀ stF :=
  cfgAsyncExec_to_cfgFtAsyncExec_elide hT hrun fun _ p hp => by
    obtain rfl : ((0, 0) : CfgPos) = p := Option.some.inj hp
    exact cfgGoodPos_target hT 0

-- ===========================================================================
-- 3. Forward Lifting Across `gfx11FixHazards`
-- ===========================================================================

private def hzStart : Gfx11HzState → List Cdna3Instr → Nat → Nat
  | _, [], k => k
  | _, _ :: _, 0 => 0
  | s, ins :: rest, k + 1 =>
      let op := ins.gfx11HzOp
      if gfx11StepSafe s op then
        1 + hzStart (gfx11StepNext s op) rest k
      else
        let s1 := gfx11StepNext s (.depctr 0x0fff)
        if gfx11StepSafe s1 op then
          2 + hzStart (gfx11StepNext s1 op) rest k
        else
          let s2 := gfx11StepNext s1 (.valu 0 0 false)
          3 + hzStart (gfx11StepNext s2 op) rest k

private def hzReal : Gfx11HzState → List Cdna3Instr → Nat → Nat
  | _, [], k => k
  | s, ins :: _, 0 =>
      let op := ins.gfx11HzOp
      if gfx11StepSafe s op then 0
      else
        let s1 := gfx11StepNext s (.depctr 0x0fff)
        if gfx11StepSafe s1 op then 1 else 2
  | s, ins :: rest, k + 1 =>
      let op := ins.gfx11HzOp
      if gfx11StepSafe s op then
        1 + hzReal (gfx11StepNext s op) rest k
      else
        let s1 := gfx11StepNext s (.depctr 0x0fff)
        if gfx11StepSafe s1 op then
          2 + hzReal (gfx11StepNext s1 op) rest k
        else
          let s2 := gfx11StepNext s1 (.valu 0 0 false)
          3 + hzReal (gfx11StepNext s2 op) rest k

omit [OpLean.Lang.HwFp] in
private theorem hzStart_zero (s : Gfx11HzState) (l : List Cdna3Instr) :
    hzStart s l 0 = 0 := by
  cases l <;> rfl

omit [OpLean.Lang.HwFp] in
private theorem hzStart_le_hzReal :
    ∀ (s : Gfx11HzState) (l : List Cdna3Instr) (k : Nat),
      hzStart s l k ≤ hzReal s l k
  | _, [], _ => Nat.le_refl _
  | _, _ :: _, 0 => Nat.zero_le _
  | s, ins :: rest, k + 1 => by
      simp only [hzStart, hzReal]
      split
      · have := hzStart_le_hzReal (gfx11StepNext s ins.gfx11HzOp) rest k; omega
      · split
        · have := hzStart_le_hzReal (gfx11StepNext (gfx11StepNext s (.depctr 0x0fff)) ins.gfx11HzOp) rest k
          omega
        · have := hzStart_le_hzReal
            (gfx11StepNext (gfx11StepNext (gfx11StepNext s (.depctr 0x0fff)) (.valu 0 0 false)) ins.gfx11HzOp)
            rest k
          omega

omit [OpLean.Lang.HwFp] in
private theorem hzBetween_isHzNop :
    ∀ (s : Gfx11HzState) (l : List Cdna3Instr) (k j : Nat),
      hzStart s l k ≤ j → j < hzReal s l k →
      ∃ nop, (gfx11FixInstrs s l)[j]? = some nop ∧ nop.isHzNop = true
  | _, [], _, _, h1, h2 => by simp [hzStart, hzReal] at h1 h2; omega
  | s, ins :: rest, 0, j, h1, h2 => by
      simp only [hzStart] at h1
      simp only [hzReal, gfx11FixInstrs] at h2 ⊢
      split at h2
      · omega
      · rename_i hs0
        simp only [hs0, Bool.false_eq_true, ↓reduceIte]
        split at h2
        · rename_i hs1
          simp only [hs1, ↓reduceIte]
          have hj0 : j = 0 := by omega
          subst hj0
          exact ⟨.sWaitcntDepctr 0x0fff, rfl, rfl⟩
        · rename_i hs1
          simp only [hs1, Bool.false_eq_true, ↓reduceIte]
          rcases (show j = 0 ∨ j = 1 by omega) with rfl | rfl
          · exact ⟨.sWaitcntDepctr 0x0fff, rfl, rfl⟩
          · exact ⟨.vNop, rfl, rfl⟩
  | s, ins :: rest, k + 1, j, h1, h2 => by
      simp only [hzStart, hzReal, gfx11FixInstrs] at h1 h2 ⊢
      split at h1
      · rename_i hs0
        simp only [hs0, ↓reduceIte] at h2 ⊢
        obtain ⟨j', rfl⟩ : ∃ j', j = j' + 1 := ⟨j - 1, by omega⟩
        simp only [List.getElem?_cons_succ]
        exact hzBetween_isHzNop (gfx11StepNext s ins.gfx11HzOp) rest k j' (by omega) (by omega)
      · rename_i hs0
        simp only [hs0, Bool.false_eq_true, ↓reduceIte] at h1 h2 ⊢
        split at h1
        · rename_i hs1
          simp only [hs1, ↓reduceIte] at h2 ⊢
          obtain ⟨j', rfl⟩ : ∃ j', j = j' + 2 := ⟨j - 2, by omega⟩
          simp only [List.getElem?_cons_succ]
          exact hzBetween_isHzNop
            (gfx11StepNext (gfx11StepNext s (.depctr 0x0fff)) ins.gfx11HzOp) rest k j'
            (by omega) (by omega)
        · rename_i hs1
          simp only [hs1, Bool.false_eq_true, ↓reduceIte] at h2 ⊢
          obtain ⟨j', rfl⟩ : ∃ j', j = j' + 3 := ⟨j - 3, by omega⟩
          simp only [List.getElem?_cons_succ]
          exact hzBetween_isHzNop
            (gfx11StepNext (gfx11StepNext (gfx11StepNext s (.depctr 0x0fff)) (.valu 0 0 false)) ins.gfx11HzOp)
            rest k j' (by omega) (by omega)

omit [OpLean.Lang.HwFp] in
private theorem hzReal_some :
    ∀ (s : Gfx11HzState) (l : List Cdna3Instr) (k : Nat) {ins : Cdna3Instr},
      l[k]? = some ins →
      (gfx11FixInstrs s l)[hzReal s l k]? = some ins ∧
        hzReal s l k + 1 = hzStart s l (k + 1)
  | _, [], _, _, h => by simp at h
  | s, x :: rest, 0, ins, h => by
      simp only [List.getElem?_cons_zero, Option.some.injEq] at h
      subst h
      simp only [hzReal, hzStart, gfx11FixInstrs]
      split
      · exact ⟨rfl, by simp [hzStart_zero]⟩
      · split
        · exact ⟨rfl, by simp [hzStart_zero]⟩
        · exact ⟨rfl, by simp [hzStart_zero]⟩
  | s, x :: rest, k + 1, ins, h => by
      simp only [List.getElem?_cons_succ] at h
      simp only [hzReal, hzStart, gfx11FixInstrs]
      split
      · obtain ⟨h1, h2⟩ := hzReal_some (gfx11StepNext s x.gfx11HzOp) rest k h
        exact ⟨by simpa [Nat.add_comm 1] using h1, by omega⟩
      · split
        · obtain ⟨h1, h2⟩ := hzReal_some
            (gfx11StepNext (gfx11StepNext s (.depctr 0x0fff)) x.gfx11HzOp) rest k h
          exact ⟨by simpa [Nat.add_comm 2] using h1, by omega⟩
        · obtain ⟨h1, h2⟩ := hzReal_some
            (gfx11StepNext (gfx11StepNext (gfx11StepNext s (.depctr 0x0fff)) (.valu 0 0 false)) x.gfx11HzOp)
            rest k h
          exact ⟨by simpa [Nat.add_comm 3] using h1, by omega⟩

omit [OpLean.Lang.HwFp] in
private theorem hzReal_none :
    ∀ (s : Gfx11HzState) (l : List Cdna3Instr) (k : Nat),
      l[k]? = none →
      hzStart s l k = hzReal s l k ∧ (gfx11FixInstrs s l)[hzReal s l k]? = none
  | _, [], _, _ => ⟨rfl, by simp [gfx11FixInstrs]⟩
  | _, _ :: _, 0, h => by simp at h
  | s, x :: rest, k + 1, h => by
      simp only [List.getElem?_cons_succ] at h
      simp only [hzStart, hzReal, gfx11FixInstrs]
      split
      · obtain ⟨h1, h2⟩ := hzReal_none (gfx11StepNext s x.gfx11HzOp) rest k h
        exact ⟨by omega, by simpa [Nat.add_comm 1] using h2⟩
      · split
        · obtain ⟨h1, h2⟩ := hzReal_none
            (gfx11StepNext (gfx11StepNext s (.depctr 0x0fff)) x.gfx11HzOp) rest k h
          exact ⟨by omega, by simpa [Nat.add_comm 2] using h2⟩
        · obtain ⟨h1, h2⟩ := hzReal_none
            (gfx11StepNext (gfx11StepNext (gfx11StepNext s (.depctr 0x0fff)) (.valu 0 0 false)) x.gfx11HzOp)
            rest k h
          exact ⟨by omega, by simpa [Nat.add_comm 3] using h2⟩

private def hzStartPos (bs : List Cdna3Block) (ss : List Gfx11HzState) (pos : CfgPos) : CfgPos :=
  match bs[pos.1]?, ss[pos.1]? with
  | some blk, some hz => (pos.1, hzStart hz blk.instrs pos.2)
  | _, _ => pos

private def hzRealPos (bs : List Cdna3Block) (ss : List Gfx11HzState) (pos : CfgPos) : CfgPos :=
  match bs[pos.1]?, ss[pos.1]? with
  | some blk, some hz => (pos.1, hzReal hz blk.instrs pos.2)
  | _, _ => pos

omit [OpLean.Lang.HwFp] in
private theorem hzStartPos_zero (bs : List Cdna3Block) (ss : List Gfx11HzState) (b : Nat) :
    hzStartPos bs ss (b, 0) = (b, 0) := by
  unfold hzStartPos
  cases bs[b]? with
  | none => rfl
  | some blk =>
      cases ss[b]? with
      | none => rfl
      | some hz => simp [hzStart_zero]

omit [OpLean.Lang.HwFp] in
private theorem gfx11FixBlocks_get? :
    ∀ (bs : List Cdna3Block) (ss : List Gfx11HzState) (b : Nat),
      (gfx11FixBlocks bs ss)[b]? =
        match bs[b]?, ss[b]? with
        | some blk, some hz => some { blk with instrs := gfx11FixInstrs hz blk.instrs }
        | some blk, none => some blk
        | none, _ => none
  | [], _, _ => by simp [gfx11FixBlocks]
  | _ :: _, [], 0 => rfl
  | _ :: bs, [], b + 1 => gfx11FixBlocks_get? bs [] b
  | _ :: _, _ :: _, 0 => rfl
  | _ :: bs, _ :: ss, b + 1 => gfx11FixBlocks_get? bs ss b

omit [OpLean.Lang.HwFp] in
private theorem gfx11FixBlocks_id_map (bs : List Cdna3Block) (ss : List Gfx11HzState) (b : Nat) :
    (gfx11FixBlocks bs ss)[b]?.map (·.id) = bs[b]?.map (·.id) := by
  rw [gfx11FixBlocks_get?]
  cases bs[b]? with
  | none => rfl
  | some blk => cases ss[b]? <;> rfl

omit [OpLean.Lang.HwFp] in
private theorem gfx11FixBlocks_ftNext {p q : Cdna3Program} {ss : List Gfx11HzState}
    (hq : q.blocks = gfx11FixBlocks p.blocks ss) (pos : CfgPos) :
    cfgFtNext q (hzRealPos p.blocks ss pos) =
      (cfgFtNext p pos).map (hzStartPos p.blocks ss) := by
  have hfst : (hzRealPos p.blocks ss pos).1 = pos.1 := by
    unfold hzRealPos
    cases p.blocks[pos.1]? <;> first | rfl | (cases ss[pos.1]? <;> rfl)
  simp only [cfgFtNext, hq, hfst]
  rw [gfx11FixBlocks_get? p.blocks ss pos.1]
  cases hb : p.blocks[pos.1]? with
  | none => rfl
  | some blk =>
      have hid := gfx11FixBlocks_id_map p.blocks ss (pos.1 + 1)
      cases hs : ss[pos.1]? <;> simp only [hid]
      · cases p.blocks[pos.1 + 1]? <;> simp [hzStartPos_zero]
      · cases p.blocks[pos.1 + 1]? <;> simp [hzStartPos_zero]

omit [OpLean.Lang.HwFp] in
private theorem hzNop_not_barrier {ins : Cdna3Instr} (h : ins.isHzNop = true) :
    ins ≠ .sBarrier := by
  rintro rfl; simp [Cdna3Instr.isHzNop] at h

omit [OpLean.Lang.HwFp] in
private theorem hzNop_succ_eq {pos : CfgPos} {ins : Cdna3Instr} (h : ins.isHzNop = true)
    (b : Bool) : cfgSucc pos ins b = some (pos.1, pos.2 + 1) := by
  cases ins <;> simp [Cdna3Instr.isHzNop] at h <;> rfl

private theorem advance_hzNops {NW W : Nat} {q : Cdna3Program}
    (wg : BvWorkgroupState NW W) (basePos : Fin NW → Option CfgPos) (w : Fin NW)
    (b : Nat) :
    ∀ (d j target : Nat), j + d = target →
      (∀ m, j ≤ m → m < target → ∃ nop, cfgInstrAt q (b, m) = some nop ∧ nop.isHzNop = true) →
      CfgFtAsyncExec q
        ⟨wg, fun u => if u = w then some (b, j) else basePos u⟩
        ⟨wg, fun u => if u = w then some (b, target) else basePos u⟩
  | 0, j, target, hsum, _ => by
      have : j = target := by omega
      subst this; exact .refl _
  | d + 1, j, target, hsum, hnops => by
      obtain ⟨nop, hnopAt, hnop⟩ := hnops j (Nat.le_refl j) (by omega)
      have hp : (if w = w then some (b, j) else basePos w) = some (b, j) := by simp
      have hstep := CfgFtAsyncStep.wave
        ⟨wg, fun u => if u = w then some (b, j) else basePos u⟩
        w (b, j) nop hp hnopAt (hzNop_not_barrier hnop)
      have hwg_eq : applyWaveResult wg w (execBvInstr nop (waveView wg w)) = wg := by
        rw [execBvInstr_hzNop hnop, applyWaveResult_waveView_self]
      have hpos_eq :
          (fun u => if u = w then cfgSucc (b, j) nop (execBvInstr nop (waveView wg w)).scc
            else if u = w then some (b, j) else basePos u) =
          (fun u => if u = w then some (b, j + 1) else basePos u) := by
        funext u
        by_cases hu : u = w
        · subst hu; simp [hzNop_succ_eq hnop]
        · simp [hu]
      have hstep' : CfgFtAsyncStep q
          ⟨wg, fun u => if u = w then some (b, j) else basePos u⟩
          ⟨wg, fun u => if u = w then some (b, j + 1) else basePos u⟩ := by
        simpa [hwg_eq, hpos_eq] using hstep
      exact .step hstep' (advance_hzNops wg basePos w b d (j + 1) target (by omega)
        (fun m hm1 hm2 => hnops m (by omega) hm2))

private theorem advance_wave_to_hzReal {NW W : Nat} {p q : Cdna3Program} {ss : List Gfx11HzState}
    (hq : q.blocks = gfx11FixBlocks p.blocks ss)
    (wg : BvWorkgroupState NW W) (curPos : Fin NW → Option CfgPos) (w : Fin NW) (pos : CfgPos)
    (hpw : curPos w = some (hzStartPos p.blocks ss pos)) :
    CfgFtAsyncExec q ⟨wg, curPos⟩
      ⟨wg, fun u => if u = w then some (hzRealPos p.blocks ss pos) else curPos u⟩ := by
  have hstart_eq : (⟨wg, curPos⟩ : CfgAsyncState NW W) =
      ⟨wg, fun u => if u = w then some (hzStartPos p.blocks ss pos) else curPos u⟩ := by
    congr 1; funext u
    by_cases hu : u = w
    · subst hu; simp [hpw]
    · simp [hu]
  rw [hstart_eq]
  unfold hzStartPos hzRealPos
  cases hb : p.blocks[pos.1]? with
  | none => exact .refl _
  | some blk =>
      cases hs : ss[pos.1]? with
      | none => exact .refl _
      | some hz =>
          simp only
          have hle := hzStart_le_hzReal hz blk.instrs pos.2
          refine advance_hzNops wg curPos w pos.1
            (hzReal hz blk.instrs pos.2 - hzStart hz blk.instrs pos.2)
            (hzStart hz blk.instrs pos.2) (hzReal hz blk.instrs pos.2) (by omega) ?_
          intro m hm1 hm2
          obtain ⟨nop, hget, hnop⟩ := hzBetween_isHzNop hz blk.instrs pos.2 m hm1 hm2
          refine ⟨nop, ?_, hnop⟩
          simp [cfgInstrAt, hq, gfx11FixBlocks_get?, hb, hs, hget]

private theorem hzReal_cfgInstrAt_some {p q : Cdna3Program} {ss : List Gfx11HzState}
    (hq : q.blocks = gfx11FixBlocks p.blocks ss) {pos : CfgPos} {ins : Cdna3Instr}
    (h : cfgInstrAt p pos = some ins) :
    cfgInstrAt q (hzRealPos p.blocks ss pos) = some ins ∧
      ((hzRealPos p.blocks ss pos).1, (hzRealPos p.blocks ss pos).2 + 1) =
        hzStartPos p.blocks ss (pos.1, pos.2 + 1) := by
  unfold cfgInstrAt at h
  cases hb : p.blocks[pos.1]? with
  | none => rw [hb] at h; cases h
  | some blk =>
      rw [hb] at h
      cases hs : ss[pos.1]? with
      | none =>
          refine ⟨?_, ?_⟩
          · simp [hzRealPos, hb, hs, cfgInstrAt, hq, gfx11FixBlocks_get?, h]
          · simp [hzRealPos, hzStartPos, hb, hs]
      | some hz =>
          obtain ⟨hget, hnext⟩ := hzReal_some hz blk.instrs pos.2 h
          refine ⟨?_, ?_⟩
          · simp [hzRealPos, hb, hs, cfgInstrAt, hq, gfx11FixBlocks_get?, hget]
          · simp [hzRealPos, hzStartPos, hb, hs, hnext]

private theorem hzReal_cfgInstrAt_none {p q : Cdna3Program} {ss : List Gfx11HzState}
    (hq : q.blocks = gfx11FixBlocks p.blocks ss) {pos : CfgPos}
    (h : cfgInstrAt p pos = none) :
    hzStartPos p.blocks ss pos = hzRealPos p.blocks ss pos ∧
      cfgInstrAt q (hzRealPos p.blocks ss pos) = none := by
  unfold cfgInstrAt at h
  cases hb : p.blocks[pos.1]? with
  | none =>
      exact ⟨by simp [hzStartPos, hzRealPos, hb],
        by simp [hzRealPos, hb, cfgInstrAt, hq, gfx11FixBlocks_get?]⟩
  | some blk =>
      rw [hb] at h
      cases hs : ss[pos.1]? with
      | none =>
          exact ⟨by simp [hzStartPos, hzRealPos, hb, hs],
            by simp [hzRealPos, hb, hs, cfgInstrAt, hq, gfx11FixBlocks_get?, h]⟩
      | some hz =>
          obtain ⟨heq, hget⟩ := hzReal_none hz blk.instrs pos.2 h
          exact ⟨by simp [hzStartPos, hzRealPos, hb, hs, heq],
            by simp [hzRealPos, hb, hs, cfgInstrAt, hq, gfx11FixBlocks_get?, hget]⟩

omit [OpLean.Lang.HwFp] in
private theorem hzStartPos_cfgSucc (bs : List Cdna3Block) (ss : List Gfx11HzState)
    (pos : CfgPos) (ins : Cdna3Instr) (scc : Bool)
    (hnext : ((hzRealPos bs ss pos).1, (hzRealPos bs ss pos).2 + 1) =
      hzStartPos bs ss (pos.1, pos.2 + 1)) :
    cfgSucc (hzRealPos bs ss pos) ins scc = (cfgSucc pos ins scc).map (hzStartPos bs ss) := by
  cases ins <;> simp only [cfgSucc]
  all_goals
    first
    | (split <;> simp [hzStartPos_zero, hnext])
    | simp [hzStartPos_zero, hnext]

private theorem advance_all_waves_to_hzReal {NW W : Nat} {p q : Cdna3Program}
    {ss : List Gfx11HzState} (hq : q.blocks = gfx11FixBlocks p.blocks ss)
    (wg : BvWorkgroupState NW W) (origPos : Fin NW → Option CfgPos) :
    ∀ (ws : List (Fin NW)), ws.Nodup →
      CfgFtAsyncExec q
        ⟨wg, fun u => if u ∈ ws then (origPos u).map (hzStartPos p.blocks ss)
          else (origPos u).map (hzRealPos p.blocks ss)⟩
        ⟨wg, fun u => (origPos u).map (hzRealPos p.blocks ss)⟩
  | [], _ => .refl _
  | w :: rest, hnd => by
      have ⟨hw_not, hnd'⟩ := List.nodup_cons.1 hnd
      cases hpw : origPos w with
      | none =>
          have heq :
              (fun u => if u ∈ w :: rest then (origPos u).map (hzStartPos p.blocks ss)
                else (origPos u).map (hzRealPos p.blocks ss)) =
              (fun u => if u ∈ rest then (origPos u).map (hzStartPos p.blocks ss)
                else (origPos u).map (hzRealPos p.blocks ss)) := by
            funext u
            by_cases hu : u = w
            · subst hu; simp [hpw, hw_not]
            · simp [hu]
          rw [heq]
          exact advance_all_waves_to_hzReal hq wg origPos rest hnd'
      | some pos =>
          let curPos : Fin NW → Option CfgPos :=
            fun u => if u ∈ w :: rest then (origPos u).map (hzStartPos p.blocks ss)
              else (origPos u).map (hzRealPos p.blocks ss)
          have hcur_w : curPos w = some (hzStartPos p.blocks ss pos) := by
            simp [curPos, hpw]
          have hex1 := advance_wave_to_hzReal hq wg curPos w pos hcur_w
          have hnext_eq :
              (fun u => if u = w then some (hzRealPos p.blocks ss pos) else curPos u) =
              (fun u => if u ∈ rest then (origPos u).map (hzStartPos p.blocks ss)
                else (origPos u).map (hzRealPos p.blocks ss)) := by
            funext u
            by_cases hu : u = w
            · subst hu; simp [hw_not, hpw]
            · simp [curPos, hu]
          rw [hnext_eq] at hex1
          exact cfgFtExec_trans hex1 (advance_all_waves_to_hzReal hq wg origPos rest hnd')

private theorem gfx11FixBlocks_forward_step {NW W : Nat} {p q : Cdna3Program}
    {ss : List Gfx11HzState} (hq : q.blocks = gfx11FixBlocks p.blocks ss)
    {s s' : CfgAsyncState NW W} (hs : CfgFtAsyncStep p s s') :
    CfgFtAsyncExec q
      ⟨s.wg, fun u => (s.pos u).map (hzStartPos p.blocks ss)⟩
      ⟨s'.wg, fun u => (s'.pos u).map (hzStartPos p.blocks ss)⟩ := by
  let PosStart : Fin NW → Option CfgPos := fun u => (s.pos u).map (hzStartPos p.blocks ss)
  cases hs with
  | wave w pos ins hp hins hnb =>
      have hcur : PosStart w = some (hzStartPos p.blocks ss pos) := by simp [PosStart, hp]
      have hexPre := advance_wave_to_hzReal hq s.wg PosStart w pos hcur
      obtain ⟨hins', hnext⟩ := hzReal_cfgInstrAt_some hq hins
      let midPos : Fin NW → Option CfgPos :=
        fun u => if u = w then some (hzRealPos p.blocks ss pos) else PosStart u
      have hstep := CfgFtAsyncStep.wave ⟨s.wg, midPos⟩ w (hzRealPos p.blocks ss pos) ins
        (by simp [midPos]) hins' hnb
      have hpos_eq :
          (fun u => if u = w then
              cfgSucc (hzRealPos p.blocks ss pos) ins (execBvInstr ins (waveView s.wg w)).scc
            else midPos u) =
          (fun u => ((if u = w then cfgSucc pos ins (execBvInstr ins (waveView s.wg w)).scc
            else s.pos u)).map (hzStartPos p.blocks ss)) := by
        funext u
        by_cases hu : u = w
        · subst hu; simp [hzStartPos_cfgSucc p.blocks ss pos ins _ hnext]
        · simp [midPos, PosStart, hu]
      rw [hpos_eq] at hstep
      exact cfgFtExec_trans hexPre (.step hstep (.refl _))
  | fallThrough w pos hp hnone =>
      obtain ⟨heqSR, hnone'⟩ := hzReal_cfgInstrAt_none hq hnone
      have hp' : PosStart w = some (hzRealPos p.blocks ss pos) := by
        simp [PosStart, hp, heqSR]
      have hstep := CfgFtAsyncStep.fallThrough ⟨s.wg, PosStart⟩ w (hzRealPos p.blocks ss pos)
        hp' hnone'
      have hpos_eq :
          (fun u => if u = w then cfgFtNext q (hzRealPos p.blocks ss pos) else PosStart u) =
          (fun u => (if u = w then cfgFtNext p pos else s.pos u).map (hzStartPos p.blocks ss)) := by
        funext u
        by_cases hu : u = w
        · subst hu; simp [gfx11FixBlocks_ftNext hq pos]
        · simp [PosStart, hu]
      rw [hpos_eq] at hstep
      exact .step hstep (.refl _)
  | barrier hbar hexist =>
      have hexPre := advance_all_waves_to_hzReal hq s.wg s.pos
        (List.finRange NW) (List.nodup_finRange NW)
      have hinit_eq :
          (fun u => if u ∈ List.finRange NW then (s.pos u).map (hzStartPos p.blocks ss)
            else (s.pos u).map (hzRealPos p.blocks ss)) = PosStart := by
        funext u; simp [PosStart, List.mem_finRange]
      rw [hinit_eq] at hexPre
      let midPos : Fin NW → Option CfgPos := fun u => (s.pos u).map (hzRealPos p.blocks ss)
      have hbar' : ∀ u p', midPos u = some p' → cfgInstrAt q p' = some .sBarrier := by
        intro u p' hp'
        cases hpu : s.pos u with
        | none => simp [midPos, hpu] at hp'
        | some pu =>
            simp only [midPos, hpu, Option.map_some, Option.some.injEq] at hp'
            subst hp'
            exact (hzReal_cfgInstrAt_some hq (hbar u pu hpu)).1
      have hexist' : ∃ u, midPos u ≠ none := by
        obtain ⟨w₁, hw₁⟩ := hexist
        refine ⟨w₁, ?_⟩
        cases h1 : s.pos w₁ with
        | none => exact absurd h1 hw₁
        | some _ => simp [midPos, h1]
      have hstep := CfgFtAsyncStep.barrier ⟨s.wg, midPos⟩ hbar' hexist'
      have hpos_eq :
          (fun u => (midPos u).map fun p' => (p'.1, p'.2 + 1)) =
          (fun u => ((s.pos u).map fun pu => (pu.1, pu.2 + 1)).map (hzStartPos p.blocks ss)) := by
        funext u
        cases hpu : s.pos u with
        | none => simp [midPos, hpu]
        | some pu =>
            simp only [midPos, hpu, Option.map_some]
            rw [(hzReal_cfgInstrAt_some hq (hbar u pu hpu)).2]
      rw [hpos_eq] at hstep
      exact cfgFtExec_trans hexPre (.step hstep (.refl _))

private theorem gfx11FixBlocks_forward_exec {NW W : Nat} {p q : Cdna3Program}
    {ss : List Gfx11HzState} (hq : q.blocks = gfx11FixBlocks p.blocks ss)
    {s t : CfgAsyncState NW W} (hex : CfgFtAsyncExec p s t) :
    CfgFtAsyncExec q
      ⟨s.wg, fun u => (s.pos u).map (hzStartPos p.blocks ss)⟩
      ⟨t.wg, fun u => (t.pos u).map (hzStartPos p.blocks ss)⟩ := by
  induction hex with
  | refl => exact .refl _
  | step hs _ ih => exact cfgFtExec_trans (gfx11FixBlocks_forward_step hq hs) ih

/-- **Forward run lifting across `gfx11FixHazards`.** -/
theorem cfgFtAsyncRun_to_gfx11FixHazards {NW W : Nat} (p : Cdna3Program)
    {st₀ stF : BvWorkgroupState NW W} (hrun : CfgFtAsyncRun p st₀ stF) :
    CfgFtAsyncRun (gfx11FixHazards p) st₀ stF := by
  unfold gfx11FixHazards
  split
  · exact hrun
  · have hex := gfx11FixBlocks_forward_exec (p := p)
      (q := { p with blocks := gfx11FixBlocks p.blocks (gfx11HzAnalyze p.blocks) })
      (ss := gfx11HzAnalyze p.blocks) rfl hrun
    simpa [CfgFtAsyncRun, hzStartPos_zero] using hex

-- ===========================================================================
-- 4. Forward Lifting Across `addUserSgprPrologue` & `gfx11EmitStage`
-- ===========================================================================

private def liftProPos (n : Nat) : Option CfgPos → Option CfgPos
  | some (0, idx) => some (0, n + idx)
  | other => other

omit [OpLean.Lang.HwFp] in
private theorem liftProPos_cfgInstrAt {p q : Cdna3Program} {pro : List Cdna3Instr}
    (hq : q.blocks = prependEntry pro p.blocks) (pos : CfgPos) :
    cfgInstrAt q (if pos.1 = 0 then (0, pro.length + pos.2) else pos) = cfgInstrAt p pos := by
  obtain ⟨b, idx⟩ := pos
  cases b with
  | zero =>
      simp only [↓reduceIte, cfgInstrAt, hq]
      cases p.blocks with
      | nil => rfl
      | cons b0 bs =>
          simp [prependEntry, List.getElem?_append_right (Nat.le_add_right pro.length idx)]
  | succ b' =>
      simp only [Nat.succ_ne_zero, ↓reduceIte, cfgInstrAt, hq]
      cases p.blocks <;> rfl

omit [OpLean.Lang.HwFp] in
private theorem liftProPos_some (n : Nat) (pos : CfgPos) :
    liftProPos n (some pos) = some (if pos.1 = 0 then (0, n + pos.2) else pos) := by
  obtain ⟨b, idx⟩ := pos
  cases b <;> rfl

omit [OpLean.Lang.HwFp] in
private theorem liftProPos_cfgSucc {p : Cdna3Program} (n : Nat)
    (hne : noEntryReentryBool p = true) {pos : CfgPos} {ins : Cdna3Instr}
    (hins : cfgInstrAt p pos = some ins) (scc : Bool) :
    cfgSucc (if pos.1 = 0 then (0, n + pos.2) else pos) ins scc =
      liftProPos n (cfgSucc pos ins scc) := by
  obtain ⟨_, hbr, _, _, _⟩ := noEntry_facts hne
  have hnb0 : branchTargetId? ins ≠ some 0 := by
    unfold cfgInstrAt at hins
    cases hb : p.blocks[pos.1]? with
    | none => rw [hb] at hins; cases hins
    | some blk =>
        rw [hb] at hins
        exact hbr blk (List.mem_of_getElem? hb) ins (List.mem_of_getElem? hins)
  have hnext :
      some ((if pos.1 = 0 then (0, n + pos.2) else pos).1,
            (if pos.1 = 0 then (0, n + pos.2) else pos).2 + 1) =
      liftProPos n (some (pos.1, pos.2 + 1)) := by
    obtain ⟨b, idx⟩ := pos
    cases b <;> simp [liftProPos, Nat.add_assoc]
  cases ins with
  | sEndpgm => rfl
  | sBranch t =>
      have ht : t ≠ 0 := fun h0 => hnb0 (by simp [branchTargetId?, h0])
      obtain ⟨m, rfl⟩ : ∃ m, t = m + 1 := ⟨t - 1, by omega⟩
      rfl
  | sCbranchScc1 t =>
      have ht : t ≠ 0 := fun h0 => hnb0 (by simp [branchTargetId?, h0])
      obtain ⟨m, rfl⟩ : ∃ m, t = m + 1 := ⟨t - 1, by omega⟩
      cases scc with
      | true => rfl
      | false => exact hnext
  | sCbranchScc0 t =>
      have ht : t ≠ 0 := fun h0 => hnb0 (by simp [branchTargetId?, h0])
      obtain ⟨m, rfl⟩ : ∃ m, t = m + 1 := ⟨t - 1, by omega⟩
      cases scc with
      | false => rfl
      | true => exact hnext
  | _ => exact hnext

omit [OpLean.Lang.HwFp] in
private theorem liftProPos_ftNext {p q : Cdna3Program} {pro : List Cdna3Instr}
    (hq : q.blocks = prependEntry pro p.blocks) (hne : noEntryReentryBool p = true)
    (pos : CfgPos) :
    cfgFtNext q (if pos.1 = 0 then (0, pro.length + pos.2) else pos) =
      liftProPos pro.length (cfgFtNext p pos) := by
  obtain ⟨_, _, hid, _, _⟩ := noEntry_facts hne
  have hfst : (if pos.1 = 0 then (0, pro.length + pos.2) else pos).1 = pos.1 := by
    obtain ⟨b, _⟩ := pos; cases b <;> rfl
  have hblk_isSome : (q.blocks[pos.1]?).isSome = (p.blocks[pos.1]?).isSome := by
    rw [hq]; obtain ⟨b, _⟩ := pos; cases b <;> cases p.blocks <;> rfl
  have hsucc : q.blocks[pos.1 + 1]? = p.blocks[pos.1 + 1]? := by
    rw [hq]; cases p.blocks <;> rfl
  unfold cfgFtNext
  rw [hfst]
  cases hb : p.blocks[pos.1]? with
  | none =>
      cases hqb : q.blocks[pos.1]? with
      | none => rfl
      | some _ => rw [hb, hqb] at hblk_isSome; cases hblk_isSome
  | some _ =>
      cases hqb : q.blocks[pos.1]? with
      | none => rw [hb, hqb] at hblk_isSome; cases hblk_isSome
      | some _ =>
          rw [hsucc]
          cases hnb : p.blocks[pos.1 + 1]? with
          | none => rfl
          | some nb =>
              have hne0 := hid pos.1 nb hnb
              obtain ⟨m, hm⟩ : ∃ m, nb.id = m + 1 := ⟨nb.id - 1, by omega⟩
              simp [hm, liftProPos]

private theorem prologue_forward_step {NW W : Nat} {p q : Cdna3Program} {pro : List Cdna3Instr}
    (hq : q.blocks = prependEntry pro p.blocks) (hne : noEntryReentryBool p = true)
    {s s' : CfgAsyncState NW W} (hs : CfgFtAsyncStep p s s') :
    CfgFtAsyncStep q
      ⟨s.wg, fun u => liftProPos pro.length (s.pos u)⟩
      ⟨s'.wg, fun u => liftProPos pro.length (s'.pos u)⟩ := by
  let LPos : Fin NW → Option CfgPos := fun u => liftProPos pro.length (s.pos u)
  cases hs with
  | wave w pos ins hp hins hnb =>
      let qpos : CfgPos := if pos.1 = 0 then (0, pro.length + pos.2) else pos
      have hp' : LPos w = some qpos := by simp [LPos, hp, liftProPos_some, qpos]
      have hins' : cfgInstrAt q qpos = some ins := by
        simpa [qpos] using (liftProPos_cfgInstrAt hq pos).trans hins
      have hstep := CfgFtAsyncStep.wave ⟨s.wg, LPos⟩ w qpos ins hp' hins' hnb
      have hpos_eq :
          (fun u => if u = w then cfgSucc qpos ins (execBvInstr ins (waveView s.wg w)).scc
            else LPos u) =
          (fun u => liftProPos pro.length
            (if u = w then cfgSucc pos ins (execBvInstr ins (waveView s.wg w)).scc else s.pos u)) := by
        funext u
        by_cases hu : u = w
        · subst hu; simp [qpos, liftProPos_cfgSucc pro.length hne hins]
        · simp [LPos, hu]
      rwa [hpos_eq] at hstep
  | fallThrough w pos hp hnone =>
      let qpos : CfgPos := if pos.1 = 0 then (0, pro.length + pos.2) else pos
      have hp' : LPos w = some qpos := by simp [LPos, hp, liftProPos_some, qpos]
      have hnone' : cfgInstrAt q qpos = none := by
        simpa [qpos] using (liftProPos_cfgInstrAt hq pos).trans hnone
      have hstep := CfgFtAsyncStep.fallThrough ⟨s.wg, LPos⟩ w qpos hp' hnone'
      have hpos_eq :
          (fun u => if u = w then cfgFtNext q qpos else LPos u) =
          (fun u => liftProPos pro.length (if u = w then cfgFtNext p pos else s.pos u)) := by
        funext u
        by_cases hu : u = w
        · subst hu; simp [qpos, liftProPos_ftNext hq hne pos]
        · simp [LPos, hu]
      rwa [hpos_eq] at hstep
  | barrier hbar hexist =>
      have hbar' : ∀ u p', LPos u = some p' → cfgInstrAt q p' = some .sBarrier := by
        intro u p' hp'
        cases hpu : s.pos u with
        | none => simp [LPos, liftProPos, hpu] at hp'
        | some pu =>
            simp only [LPos, hpu, liftProPos_some, Option.some.injEq] at hp'
            subst hp'
            exact (liftProPos_cfgInstrAt hq pu).trans (hbar u pu hpu)
      have hexist' : ∃ u, LPos u ≠ none := by
        obtain ⟨w₁, hw₁⟩ := hexist
        refine ⟨w₁, ?_⟩
        cases h1 : s.pos w₁ with
        | none => exact absurd h1 hw₁
        | some pu => simp [LPos, h1, liftProPos_some]
      have hstep := CfgFtAsyncStep.barrier ⟨s.wg, LPos⟩ hbar' hexist'
      have hpos_eq :
          (fun u => (LPos u).map fun p' => (p'.1, p'.2 + 1)) =
          (fun u => liftProPos pro.length ((s.pos u).map fun pu => (pu.1, pu.2 + 1))) := by
        funext u
        cases hpu : s.pos u with
        | none => simp [LPos, liftProPos, hpu]
        | some pu =>
            obtain ⟨b, idx⟩ := pu
            cases b <;> simp [LPos, liftProPos, hpu, Nat.add_assoc]
      rwa [hpos_eq] at hstep

private theorem prologue_forward_exec {NW W : Nat} {p q : Cdna3Program} {pro : List Cdna3Instr}
    (hq : q.blocks = prependEntry pro p.blocks) (hne : noEntryReentryBool p = true)
    {s t : CfgAsyncState NW W} (hex : CfgFtAsyncExec p s t) :
    CfgFtAsyncExec q
      ⟨s.wg, fun u => liftProPos pro.length (s.pos u)⟩
      ⟨t.wg, fun u => liftProPos pro.length (t.pos u)⟩ := by
  induction hex with
  | refl => exact .refl _
  | step hs _ ih => exact .step (prologue_forward_step hq hne hs) ih

omit [OpLean.Lang.HwFp] in
private theorem salMov_ne_sBarrier {ins : Cdna3Instr} (hsal : isSalMov ins = true) :
    ins ≠ .sBarrier := by
  intro h; subst h; simp [isSalMov] at hsal

private theorem salMov_execBvInstr {W : Nat} {ins : Cdna3Instr} (hsal : isSalMov ins = true)
    (v : BvWaveState W) :
    execBvInstr ins v = { v with sgprs := salMovSgprs [ins] v.sgprs } := by
  cases ins <;> first | (simp [isSalMov] at hsal; done) | rfl

omit [OpLean.Lang.HwFp] in
private theorem salMov_cfgSucc (pos : CfgPos) {ins : Cdna3Instr} (hsal : isSalMov ins = true)
    (b : Bool) : cfgSucc pos ins b = some (pos.1, pos.2 + 1) := by
  cases ins <;> first | (simp [isSalMov] at hsal; done) | rfl

omit [OpLean.Lang.HwFp] in
private theorem salMov_cons_sgprs {ins : Cdna3Instr} (hsal : isSalMov ins = true)
    (rest : List Cdna3Instr) (sg : Nat → BitVec 32) :
    salMovSgprs (ins :: rest) sg = salMovSgprs rest (salMovSgprs [ins] sg) := by
  cases ins <;> first | (simp [isSalMov] at hsal; done) | rfl

private theorem run_prologue_one_wave {NW W : Nat} {p q : Cdna3Program} {pro : List Cdna3Instr}
    (hq : q.blocks = prependEntry pro p.blocks) (hne : noEntryReentryBool p = true)
    (hpro : pro.all isSalMov = true) (basePos : Fin NW → Option CfgPos) (w : Fin NW) :
    ∀ (d idx : Nat) (wg : BvWorkgroupState NW W),
      idx + d = pro.length →
      CfgFtAsyncExec q
        ⟨wg, fun u => if u = w then some (0, idx) else basePos u⟩
        ⟨{ wg with waves := fun u =>
            if u = w then { wg.waves w with sgprs := salMovSgprs (pro.drop idx) (wg.waves w).sgprs }
            else wg.waves u },
         fun u => if u = w then some (0, pro.length) else basePos u⟩
  | 0, idx, wg, hsum => by
      have hidx : idx = pro.length := by omega
      subst hidx
      have hwg_eq :
          ({ wg with waves := fun u =>
              if u = w then { wg.waves w with sgprs := salMovSgprs (pro.drop pro.length) (wg.waves w).sgprs }
              else wg.waves u } : BvWorkgroupState NW W) = wg := by
        refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
        funext u
        by_cases hu : u = w
        · subst hu; simp [salMovSgprs]
        · simp [hu]
      rw [hwg_eq]
      exact .refl _
  | d + 1, idx, wg, hsum => by
      have hlt : idx < pro.length := by omega
      obtain ⟨_, _, _, hlen, _⟩ := noEntry_facts hne
      cases hp0 : p.blocks with
      | nil => simp [hp0] at hlen
      | cons b0 bs =>
          let ins := pro[idx]'hlt
          have hsal : isSalMov ins = true :=
            List.all_eq_true.mp hpro _ (List.getElem_mem hlt)
          have hget_q : cfgInstrAt q (0, idx) = some ins := by
            simp [cfgInstrAt, hq, hp0, prependEntry, List.getElem?_append_left hlt, ins]
          have hnb : ins ≠ .sBarrier := salMov_ne_sBarrier hsal
          have hexec_ins : execBvInstr ins (waveView wg w) =
              { waveView wg w with sgprs := salMovSgprs [ins] (wg.waves w).sgprs } :=
            salMov_execBvInstr hsal (waveView wg w)
          have hstep := CfgFtAsyncStep.wave
            ⟨wg, fun u => if u = w then some (0, idx) else basePos u⟩
            w (0, idx) ins (by simp) hget_q hnb
          let wg' := applyWaveResult wg w (execBvInstr ins (waveView wg w))
          have hpos1 :
              (fun u => if u = w then cfgSucc (0, idx) ins (execBvInstr ins (waveView wg w)).scc
                else if u = w then some (0, idx) else basePos u) =
              (fun u => if u = w then some (0, idx + 1) else basePos u) := by
            funext u
            by_cases hu : u = w
            · subst hu; simp [salMov_cfgSucc (0, idx) hsal]
            · simp [hu]
          have hstep' : CfgFtAsyncStep q
              ⟨wg, fun u => if u = w then some (0, idx) else basePos u⟩
              ⟨wg', fun u => if u = w then some (0, idx + 1) else basePos u⟩ := by
            simpa [wg', hpos1] using hstep
          have ih := run_prologue_one_wave hq hne hpro basePos w d (idx + 1) wg' (by omega)
          have hdrop_eq : pro.drop idx = ins :: pro.drop (idx + 1) :=
            List.drop_eq_getElem_cons hlt
          have hwg_final :
              ({ wg' with waves := fun u =>
                  if u = w then
                    { wg'.waves w with sgprs := salMovSgprs (pro.drop (idx + 1)) (wg'.waves w).sgprs }
                  else wg'.waves u } : BvWorkgroupState NW W) =
              { wg with waves := fun u =>
                  if u = w then
                    { wg.waves w with sgprs := salMovSgprs (pro.drop idx) (wg.waves w).sgprs }
                  else wg.waves u } := by
            refine BvWorkgroupState.ext_fields ?_ ?_ rfl ?_
            · simp [wg', applyWaveResult, hexec_ins]
            · simp [wg', applyWaveResult, hexec_ins]
            · funext u
              by_cases hu : u = w
              · subst hu
                rw [hdrop_eq, salMov_cons_sgprs hsal]
                dsimp only [wg']
                rw [applyWaveResult_waves_same, hexec_ins]
                simp [privOfWaveState, waveView]
              · simp [wg', applyWaveResult, hu]
          rw [hwg_final] at ih
          exact .step hstep' ih

private theorem run_prologue_waves {NW W : Nat} {p q : Cdna3Program} {pro : List Cdna3Instr}
    (hq : q.blocks = prependEntry pro p.blocks) (hne : noEntryReentryBool p = true)
    (hpro : pro.all isSalMov = true) (stLaunch : BvWorkgroupState NW W) :
    ∀ (ws : List (Fin NW)), ws.Nodup →
      CfgFtAsyncExec q
        ⟨{ stLaunch with waves := fun u =>
            if u ∈ ws then stLaunch.waves u
            else { stLaunch.waves u with sgprs := salMovSgprs pro (stLaunch.waves u).sgprs } },
         fun u => if u ∈ ws then some (0, 0) else some (0, pro.length)⟩
        ⟨{ stLaunch with waves := fun u =>
            { stLaunch.waves u with sgprs := salMovSgprs pro (stLaunch.waves u).sgprs } },
         fun _ => some (0, pro.length)⟩
  | [], _ => .refl _
  | w :: rest, hnd => by
      have ⟨hw_not, hnd'⟩ := List.nodup_cons.1 hnd
      let wgCur : BvWorkgroupState NW W :=
        { stLaunch with waves := fun u =>
            if u ∈ w :: rest then stLaunch.waves u
            else { stLaunch.waves u with sgprs := salMovSgprs pro (stLaunch.waves u).sgprs } }
      let basePos : Fin NW → Option CfgPos :=
        fun u => if u ∈ w :: rest then some (0, 0) else some (0, pro.length)
      have hex1 := run_prologue_one_wave hq hne hpro basePos w pro.length 0 wgCur (Nat.zero_add _)
      have hstart_pos :
          (fun u => if u = w then some (0, 0) else basePos u) = basePos := by
        funext u
        by_cases hu : u = w
        · subst hu; simp [basePos]
        · simp [hu]
      have hend_pos :
          (fun u => if u = w then some (0, pro.length) else basePos u) =
          (fun u => if u ∈ rest then some (0, 0) else some (0, pro.length)) := by
        funext u
        by_cases hu : u = w
        · subst hu; simp [hw_not]
        · simp [basePos, hu]
      have hend_wg :
          ({ wgCur with waves := fun u =>
              if u = w then { wgCur.waves w with sgprs := salMovSgprs (pro.drop 0) (wgCur.waves w).sgprs }
              else wgCur.waves u } : BvWorkgroupState NW W) =
          { stLaunch with waves := fun u =>
              if u ∈ rest then stLaunch.waves u
              else { stLaunch.waves u with sgprs := salMovSgprs pro (stLaunch.waves u).sgprs } } := by
        refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
        funext u
        by_cases hu : u = w
        · subst hu; simp [wgCur, hw_not]
        · simp [wgCur, hu]
      rw [hstart_pos, hend_pos, hend_wg] at hex1
      exact cfgFtExec_trans hex1 (run_prologue_waves hq hne hpro stLaunch rest hnd')

/-- Post-prologue workgroup state after running `userSgprPrologue (gfx11UserSgprPad p) p.abi`
when `gfx11UserSgprPad p ≠ 0`, or `stLaunch` itself when `gfx11UserSgprPad p = 0`. -/
def postPrologueWg {NW W : Nat} (p : Cdna3Program) (stLaunch : BvWorkgroupState NW W) :
    BvWorkgroupState NW W :=
  if gfx11UserSgprPad p = 0 then stLaunch
  else
    let pro := userSgprPrologue (gfx11UserSgprPad p) p.abi
    { stLaunch with
      waves := fun u => { stLaunch.waves u with sgprs := salMovSgprs pro (stLaunch.waves u).sgprs } }

/-- **Forward run lifting across `gfx11EmitStage` from any launch state `stLaunch`.** -/
theorem cfgFtAsyncRun_to_gfx11EmitStage_any {NW W : Nat} (p : Cdna3Program)
    (hne : gfx11UserSgprPad p ≠ 0 → noEntryReentryBool (gfx11FixHazards p) = true)
    (stLaunch stF : BvWorkgroupState NW W)
    (hrun : CfgFtAsyncRun p (postPrologueWg p stLaunch) stF) :
    CfgFtAsyncRun (gfx11EmitStage p) stLaunch stF := by
  have hfixRun := cfgFtAsyncRun_to_gfx11FixHazards p hrun
  obtain ⟨bs', hfix, _⟩ := gfx11FixHazards_spec p
  have ha : (gfx11FixHazards p).arch = p.arch := by rw [hfix]
  have hw : (gfx11FixHazards p).wavefrontSize = p.wavefrontSize := by rw [hfix]
  have hb : (gfx11FixHazards p).abi = p.abi := by rw [hfix]
  have hpadEq : gfx11UserSgprPad (gfx11FixHazards p) = gfx11UserSgprPad p := by
    simp only [gfx11UserSgprPad, ha, hw, hb]
  by_cases hz : gfx11UserSgprPad p = 0
  · simp only [postPrologueWg, hz, ↓reduceIte] at hfixRun
    have he : gfx11EmitStage p = gfx11FixHazards p := by
      unfold gfx11EmitStage; exact addUserSgprPrologue_eq_self (by rw [hpadEq, hz])
    rwa [he]
  · simp only [postPrologueWg, hz, ↓reduceIte] at hfixRun
    have he : gfx11EmitStage p =
        { (gfx11FixHazards p) with
          userSgprPad := gfx11UserSgprPad p
          blocks := prependEntry (userSgprPrologue (gfx11UserSgprPad p) p.abi)
            (gfx11FixHazards p).blocks } := by
      unfold gfx11EmitStage
      rw [addUserSgprPrologue_eq (by rw [hpadEq]; exact hz)]
      simp only [hpadEq, hb]
    rw [he]
    let pad := gfx11UserSgprPad p
    let pro := userSgprPrologue pad p.abi
    let q : Cdna3Program :=
      { (gfx11FixHazards p) with
        userSgprPad := pad
        blocks := prependEntry pro (gfx11FixHazards p).blocks }
    have hexPro := run_prologue_waves (p := gfx11FixHazards p) (q := q) (pro := pro)
      rfl (hne hz) (userSgprPrologue_salMov pad p.abi) stLaunch
      (List.finRange NW) (List.nodup_finRange NW)
    have hinit_wg :
        ({ stLaunch with waves := fun u =>
            if u ∈ List.finRange NW then stLaunch.waves u
            else { stLaunch.waves u with sgprs := salMovSgprs pro (stLaunch.waves u).sgprs } } :
          BvWorkgroupState NW W) = stLaunch := by
      refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
      funext u; simp [List.mem_finRange]
    have hinit_pos :
        (fun u : Fin NW => if u ∈ List.finRange NW then some (0, 0) else some (0, pro.length)) =
        (fun _ => some (0, 0)) := by
      funext u; simp [List.mem_finRange]
    rw [hinit_wg, hinit_pos] at hexPro
    have hexBody := prologue_forward_exec (p := gfx11FixHazards p) (q := q) (pro := pro)
      rfl (hne hz) hfixRun
    have hbody_start :
        (fun _ : Fin NW => liftProPos pro.length (some (0, 0))) =
        (fun _ => some (0, pro.length)) := by
      funext _; simp [liftProPos]
    have hbody_end :
        (fun _ : Fin NW => liftProPos pro.length none) = (fun _ => none) := rfl
    rw [hbody_start, hbody_end] at hexBody
    exact cfgFtExec_trans hexPro hexBody

/-- **Forward run lifting across `gfx11EmitStage`.** -/
theorem cfgFtAsyncRun_to_gfx11EmitStage {NW W : Nat} (p : Cdna3Program) (h0 : p.userSgprPad = 0)
    (hne : gfx11UserSgprPad p ≠ 0 → noEntryReentryBool (gfx11FixHazards p) = true)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    {stF : BvWorkgroupState NW W}
    (hrun : CfgFtAsyncRun p (abiInitBvWorkgroupState NW W p.abi hbm kernarg wgX wgY wgZ) stF) :
    CfgFtAsyncRun (gfx11EmitStage p)
      (abiLaunchBvWorkgroupState (gfx11EmitStage p).userSgprPad NW W p.abi hbm kernarg wgX wgY wgZ)
      stF := by
  rw [gfx11EmitStage_userSgprPad p h0]
  apply cfgFtAsyncRun_to_gfx11EmitStage_any p hne
  unfold postPrologueWg
  by_cases hz : gfx11UserSgprPad p = 0
  · simpa [hz, abiLaunchBvWorkgroupState_zero] using hrun
  · simp only [hz, ↓reduceIte]
    have hpost :
        ({ (abiLaunchBvWorkgroupState (gfx11UserSgprPad p) NW W p.abi hbm kernarg wgX wgY wgZ) with
           waves := fun u =>
             { (abiLaunchBvWorkgroupState (gfx11UserSgprPad p) NW W p.abi hbm kernarg wgX wgY wgZ).waves u with
               sgprs := salMovSgprs (userSgprPrologue (gfx11UserSgprPad p) p.abi)
                 ((abiLaunchBvWorkgroupState (gfx11UserSgprPad p) NW W p.abi hbm kernarg wgX wgY wgZ).waves u).sgprs } } :
          BvWorkgroupState NW W) =
        abiInitBvWorkgroupState NW W p.abi hbm kernarg wgX wgY wgZ := by
      refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
      funext u
      have hsg := userSgprPrologue_sgprs (gfx11UserSgprPad p) (gfx11UserSgprPad_ge hz) W p.abi hbm kernarg wgX wgY wgZ
      dsimp only [abiLaunchBvWorkgroupState, abiInitBvWorkgroupState, privOfWaveState]
      rw [hsg]
    rwa [hpost]

-- ===========================================================================
-- 5. Embedding `CfgFtAsyncRun` into `InflightFtRun` on `vk.emitted`
-- ===========================================================================

/-- One step of `CfgFtAsyncStep` embeds into `InflightFtExec` with empty pending queues whenever
every instruction at a valid position satisfies `instrInflightWf`. -/
theorem cfgFtAsyncStep_to_inflightFtExec {NW W : Nat} {prog : Cdna3Program}
    (hwf : ∀ pos ins, cfgInstrAt prog pos = some ins → instrInflightWf prog.arch ins = true)
    {c c' : CfgAsyncState NW W} (hs : CfgFtAsyncStep prog c c') :
    InflightFtExec prog ⟨c.wg, c.pos, fun _ => []⟩ ⟨c'.wg, c'.pos, fun _ => []⟩ := by
  cases hs with
  | fallThrough w p hp hnone =>
      exact .step (InflightFtStep.fallThrough ⟨c.wg, c.pos, fun _ => []⟩ w p hp hnone) (.refl _)
  | barrier hbar hexist =>
      exact .step (InflightFtStep.barrier ⟨c.wg, c.pos, fun _ => []⟩ hbar hexist) (.refl _)
  | wave w p ins hp hins hnb =>
      cases hq : hwQueue? prog.arch ins with
      | none =>
          cases hsync : isSyncInstr ins with
          | false =>
              exact .step (InflightFtStep.exec ⟨c.wg, c.pos, fun _ => []⟩ w p ins hp hins hq hsync)
                (.refl _)
          | true =>
              cases ins with
              | sWaitcnt vm lgkm =>
                  have hs1 := InflightFtStep.waitcnt ⟨c.wg, c.pos, fun _ => []⟩ w p vm lgkm hp hins
                    (Nat.zero_le _) (Nat.zero_le _)
                  have heq : applyWaveResult c.wg w
                      (execBvInstr (.sWaitcnt vm lgkm) (waveView c.wg w)) = c.wg :=
                    applyWaveResult_waveView_self c.wg w
                  rw [heq]
                  exact .step hs1 (.refl _)
              | sWaitcntVscnt k =>
                  have hs1 := InflightFtStep.waitVs ⟨c.wg, c.pos, fun _ => []⟩ w p k hp hins
                    (Nat.zero_le _)
                  have heq : applyWaveResult c.wg w
                      (execBvInstr (.sWaitcntVscnt k) (waveView c.wg w)) = c.wg :=
                    applyWaveResult_waveView_self c.wg w
                  rw [heq]
                  exact .step hs1 (.refl _)
              | sBarrier => exact absurd rfl hnb
              | _ => simp [isSyncInstr] at hsync
      | some q =>
          have hwfi : instrInflightWf prog.arch ins = true := hwf p ins hins
          let e₀ : InflightOp W := { ins := ins, queue := q, issueRegs := c.wg.waves w }
          let pos' := updWave c.pos w (cfgSucc p ins (c.wg.waves w).scc)
          let s₁ : InflightState NW W :=
            ⟨c.wg, pos', updWave (fun _ => []) w [e₀]⟩
          have hIssue : InflightFtStep prog ⟨c.wg, c.pos, fun _ => []⟩ s₁ :=
            InflightFtStep.issue ⟨c.wg, c.pos, fun _ => []⟩ w p ins q hp hins hq
          have hget₁ : (s₁.pend w)[0]? = some e₀ := by simp [s₁, updWave]
          have hpo₁ : PerformOk (s₁.pend w) (s₁.wg.waves w) 0 e₀ :=
            ⟨rfl, fun j hj => absurd hj (Nat.not_lt_zero j)⟩
          let vRes := e₀.perform c.wg (c.wg.waves w)
          let e₁ : InflightOp W := { e₀ with result := some vRes }
          let s₂ : InflightState NW W :=
            ⟨{ c.wg with hbm := vRes.hbm, lds := vRes.lds }, pos',
              updWave (fun _ => []) w [e₁]⟩
          have hPerf0 := InflightFtStep.perform (prog := prog) s₁ w 0 e₀ hget₁ hpo₁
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
          have hPerf : InflightFtStep prog s₁ s₂ := hs2_eq ▸ hPerf0
          have hget₂ : (s₂.pend w)[0]? = some e₁ := by simp [s₂, updWave]
          have hro₂ : RetireOrderOk (s₂.pend w) 0 e₁ := by
            unfold RetireOrderOk
            cases e₁.queue with
            | lgkm => exact Or.inr (fun j hj => absurd hj (Nat.not_lt_zero j))
            | vm => exact fun j hj => absurd hj (Nat.not_lt_zero j)
            | vs => exact fun j hj => absurd hj (Nat.not_lt_zero j)
          have hRet0 := InflightFtStep.retire (prog := prog) s₂ w 0 e₁ vRes hget₂ rfl hro₂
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
          have hRet : InflightFtStep prog s₂
              ⟨applyWaveResult c.wg w (execBvInstr ins (waveView c.wg w)),
               (fun u => if u = w then cfgSucc p ins (execBvInstr ins (waveView c.wg w)).scc
                 else c.pos u),
               fun _ => []⟩ := by
            rw [hwg_eq, hpos_eq, ← hpend_eq]
            exact hRet0
          exact .step hIssue (.step hPerf (.step hRet (.refl _)))

theorem cfgFtAsyncExec_to_inflightFtExec {NW W : Nat} {prog : Cdna3Program}
    (hwf : ∀ pos ins, cfgInstrAt prog pos = some ins → instrInflightWf prog.arch ins = true)
    {c c' : CfgAsyncState NW W} (hex : CfgFtAsyncExec prog c c') :
    InflightFtExec prog ⟨c.wg, c.pos, fun _ => []⟩ ⟨c'.wg, c'.pos, fun _ => []⟩ := by
  induction hex with
  | refl => exact .refl _
  | step hs _ ih => exact inflightFtExec_trans (cfgFtAsyncStep_to_inflightFtExec hwf hs) ih

theorem cfgFtAsyncRun_to_inflightFtRun {NW W : Nat} {prog : Cdna3Program}
    (hwf : ∀ pos ins, cfgInstrAt prog pos = some ins → instrInflightWf prog.arch ins = true)
    {st₀ stF : BvWorkgroupState NW W} (hrun : CfgFtAsyncRun prog st₀ stF) :
    InflightFtRun prog st₀ stF :=
  cfgFtAsyncExec_to_inflightFtExec hwf hrun

omit [OpLean.Lang.HwFp] in
private theorem instrInflightWf_of_hzNop (arch : String) {ins : Cdna3Instr}
    (h : ins.isHzNop = true) : instrInflightWf arch ins = true := by
  cases ins <;> simp [Cdna3Instr.isHzNop] at h <;> rfl

omit [OpLean.Lang.HwFp] in
private theorem instrInflightWf_of_salMov (arch : String) {ins : Cdna3Instr}
    (h : isSalMov ins = true) : instrInflightWf arch ins = true := by
  cases ins <;> simp [isSalMov] at h <;> rfl

omit [OpLean.Lang.HwFp] in
private theorem gfx11FixInstrs_mem_or_nop :
    ∀ (l : List Cdna3Instr) (s : Gfx11HzState) {ins : Cdna3Instr},
      ins ∈ gfx11FixInstrs s l → ins.isHzNop = true ∨ ins ∈ l
  | [], _, _, h => by simp [gfx11FixInstrs] at h
  | x :: rest, s, ins, h => by
      simp only [gfx11FixInstrs] at h
      split at h
      · rcases List.mem_cons.1 h with rfl | hm
        · exact Or.inr List.mem_cons_self
        · exact (gfx11FixInstrs_mem_or_nop rest _ hm).imp_right (List.mem_cons_of_mem x)
      · split at h
        · rcases List.mem_cons.1 h with rfl | h1
          · exact Or.inl rfl
          · rcases List.mem_cons.1 h1 with rfl | hm
            · exact Or.inr List.mem_cons_self
            · exact (gfx11FixInstrs_mem_or_nop rest _ hm).imp_right (List.mem_cons_of_mem x)
        · rcases List.mem_cons.1 h with rfl | h1
          · exact Or.inl rfl
          · rcases List.mem_cons.1 h1 with rfl | h2
            · exact Or.inl rfl
            · rcases List.mem_cons.1 h2 with rfl | hm
              · exact Or.inr List.mem_cons_self
              · exact (gfx11FixInstrs_mem_or_nop rest _ hm).imp_right (List.mem_cons_of_mem x)

omit [OpLean.Lang.HwFp] in
private theorem instrInflightWf_gfx11FixHazards {p : Cdna3Program}
    (hwf : ∀ pos ins, cfgInstrAt p pos = some ins → instrInflightWf p.arch ins = true) :
    ∀ pos ins, cfgInstrAt (gfx11FixHazards p) pos = some ins →
      instrInflightWf (gfx11FixHazards p).arch ins = true := by
  intro pos ins hins
  unfold gfx11FixHazards at hins ⊢
  split at hins
  · rename_i hc; simp [hc]; exact hwf pos ins hins
  · rename_i hc; simp only [hc, Bool.false_eq_true, ↓reduceIte]
    simp only [cfgInstrAt, gfx11FixBlocks_get?] at hins
    cases hb : p.blocks[pos.1]? with
    | none => simp [hb] at hins
    | some blk =>
        rw [hb] at hins
        cases hs : (gfx11HzAnalyze p.blocks)[pos.1]? with
        | none =>
            rw [hs] at hins
            exact hwf pos ins (by simp [cfgInstrAt, hb, hins])
        | some hz =>
            rw [hs] at hins
            rcases gfx11FixInstrs_mem_or_nop blk.instrs hz (List.mem_of_getElem? hins) with
              hnop | hmem
            · exact instrInflightWf_of_hzNop p.arch hnop
            · obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hmem
              exact hwf (pos.1, k) _ (by simp [cfgInstrAt, hb, List.getElem?_eq_getElem hk])

omit [OpLean.Lang.HwFp] in
private theorem instrInflightWf_addUserSgprPrologue {p : Cdna3Program}
    (hwf : ∀ pos ins, cfgInstrAt p pos = some ins → instrInflightWf p.arch ins = true) :
    ∀ pos ins, cfgInstrAt (addUserSgprPrologue p) pos = some ins →
      instrInflightWf (addUserSgprPrologue p).arch ins = true := by
  intro pos ins hins
  unfold addUserSgprPrologue at hins ⊢
  dsimp only at hins ⊢
  split at hins
  · rename_i hc; simp [hc]; exact hwf pos ins hins
  · rename_i hc; simp only [hc]
    obtain ⟨b, idx⟩ := pos
    cases b with
    | zero =>
        simp only [cfgInstrAt] at hins
        cases hb0 : p.blocks with
        | nil => simp [hb0, prependEntry] at hins
        | cons blk0 rest =>
            simp only [hb0, prependEntry, List.getElem?_cons_zero] at hins
            let pro := userSgprPrologue (gfx11UserSgprPad p) p.abi
            by_cases hlt : idx < pro.length
            · rw [List.getElem?_append_left hlt] at hins
              have hmem : ins ∈ pro := List.mem_of_getElem? hins
              have hsal : isSalMov ins = true :=
                List.all_eq_true.mp (userSgprPrologue_salMov _ _) _ hmem
              exact instrInflightWf_of_salMov p.arch hsal
            · have hle : pro.length ≤ idx := by omega
              rw [List.getElem?_append_right hle] at hins
              exact hwf (0, idx - pro.length) ins (by simp [cfgInstrAt, hb0, hins])
    | succ b' =>
        have horig : cfgInstrAt p (b' + 1, idx) = some ins := by
          simp only [cfgInstrAt] at hins ⊢
          cases hb0 : p.blocks with
          | nil => simp [hb0, prependEntry] at hins
          | cons blk0 rest => simpa [hb0, prependEntry] using hins
        exact hwf (b' + 1, idx) ins horig

omit [OpLean.Lang.HwFp] in
theorem instrInflightWf_emitted_of_compiled (vk : VerifiedKernel)
    (hwf : progInflightWf vk.compiled = true) :
    ∀ pos ins, cfgInstrAt vk.emitted pos = some ins →
      instrInflightWf vk.emitted.arch ins = true := by
  have h1 : ∀ pos ins, cfgInstrAt vk.compiled pos = some ins →
      instrInflightWf vk.compiled.arch ins = true :=
    fun _ _ h => (instr_wf_of_cfgInstrAt hwf h).1
  have h2 : ∀ pos ins, cfgInstrAt vk.compiledOptimized pos = some ins →
      instrInflightWf vk.compiledOptimized.arch ins = true :=
    fun _ _ h => h1 _ _ (elideFallthrough_cfgInstrAt_some h)
  exact instrInflightWf_addUserSgprPrologue (instrInflightWf_gfx11FixHazards h2)

/-- **Constructive forward run construction on `vk.emitted` from any launch state `stLaunch`.** -/
theorem VerifiedKernel.emitted_inflightFtRun_of_cfgAsyncRun_any {NW W : Nat} (vk : VerifiedKernel)
    (hwf : progInflightWf vk.compiled = true)
    (stLaunch stF : BvWorkgroupState NW W)
    (hCfg : CfgAsyncRun vk.compiled (postPrologueWg vk.compiledOptimized stLaunch) stF) :
    InflightFtRun vk.emitted stLaunch stF := by
  have hFt := cfgAsyncRun_to_cfgFtAsyncRun_elide
    (compileKernel_contiguous_and_terminated vk.kernel).2 hCfg
  have hEmitCfg := cfgFtAsyncRun_to_gfx11EmitStage_any vk.compiledOptimized
    (gfx11EmitCheck_noEntry vk.emitProof) stLaunch stF hFt
  exact cfgFtAsyncRun_to_inflightFtRun (instrInflightWf_emitted_of_compiled vk hwf) hEmitCfg

/-- **Constructive forward run construction on `vk.emitted` from any `LockWalk` of `vk.compiled`.** -/
theorem VerifiedKernel.emitted_inflightFtRun_of_lockWalk {NW W : Nat} (vk : VerifiedKernel)
    (hNW : 0 < NW) (hwf : progInflightWf vk.compiled = true)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    {σ : List Cdna3Instr}
    (hW : LockWalk vk.compiled (some (0, 0))
      (abiInitBvWorkgroupState NW W vk.compiled.abi hbm kernarg wgX wgY wgZ) σ) :
    InflightFtRun vk.emitted
      (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW W vk.compiled.abi hbm kernarg wgX wgY wgZ)
      (MProg.lockRun (σ.map (cfgItem (W := W)))
        (abiInitBvWorkgroupState NW W vk.compiled.abi hbm kernarg wgX wgY wgZ)) := by
  have hCfg := cfgAsyncRun_of_lockWalk hNW hW
  have hFt := cfgAsyncRun_to_cfgFtAsyncRun_elide
    (compileKernel_contiguous_and_terminated vk.kernel).2 hCfg
  have hEmitCfg := cfgFtAsyncRun_to_gfx11EmitStage vk.compiledOptimized rfl
    (gfx11EmitCheck_noEntry vk.emitProof) hbm kernarg wgX wgY wgZ hFt
  exact cfgFtAsyncRun_to_inflightFtRun (instrInflightWf_emitted_of_compiled vk hwf) hEmitCfg

end OpLean.Lang

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

/-- Constructive `LockWalk` extraction from a `LockTraceCert`. -/
theorem lockWalk_of_lockTraceCert {NW : Nat} {k : GKernel}
    (hP : k.body.checkAll instrCtrlPure (fun _ => true) = true)
    {st₀ : BvWorkgroupState NW 32} (hU : CtrlUniform st₀)
    {P : BvWorkgroupState NW 32 → Prop} (hL : LockTraceCert k st₀ P) :
    ∃ σ : List Cdna3Instr, LockWalk (compileKernel k) (some (0, 0)) st₀ σ := by
  obtain ⟨tr, hT, _, _⟩ := hL
  obtain ⟨σ₁, hPath, _⟩ := hT.lockPath_of_checkAll (compileKernel k) 0 (compileStmtLen k.body)
    (bvProgBlocksMatch_compileKernel k) hP hU
  obtain ⟨b, hb⟩ := (hT.sccUniformAlong hP hU).last
  have hW1 : LockWalk (compileKernel k) (some (compileStmtLen k.body, 0))
      (MProg.lockRun tr st₀) [Cdna3Instr.sEndpgm] :=
    LockWalk.step _ _ b _ (cfgInstrAt_compileKernel_exit k)
      (fun w => by
        show ((MProg.lockRun [MItem.op (instrOp .sEndpgm)] _).waves w).scc = b
        rw [lockRun_sEndpgm]; exact hb w)
      (LockWalk.halted _)
  exact ⟨_, hPath.walk hW1⟩

/-- **Non-vacuous `InflightFtRun vk.emitted` existence from `WalkCert` + explicit `LockWalk`.** -/
theorem inflightFtRun_emitted_exists_of_walkCert {NW W : Nat} (vk : VerifiedKernel)
    (hI : vk.kernel.inflightCheck NW W = true)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    {P : BvWorkgroupState NW W → Prop}
    (hC : WalkCert vk.compiled
      (abiInitBvWorkgroupState NW W vk.compiled.abi hbm kernarg wgX wgY wgZ) P)
    {σ : List Cdna3Instr}
    (hW : LockWalk vk.compiled (some (0, 0))
      (abiInitBvWorkgroupState NW W vk.compiled.abi hbm kernarg wgX wgY wgZ) σ) :
    ∃ stF,
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW W vk.compiled.abi hbm kernarg wgX wgY wgZ)
        stF ∧ P stF := by
  have F := GKernel.inflightCheck_sound hI
  have hRun := vk.emitted_inflightFtRun_of_lockWalk F.nwPos F.wf hbm kernarg wgX wgY wgZ hW
  exact ⟨_, hRun, inflightFt_emitted_of_walkCert_vk vk hI hbm kernarg wgX wgY wgZ hC _ hRun⟩

/-- **Non-vacuous `InflightFtRun vk.emitted` existence from `LockTraceCert` (`∃ stF, InflightFtRun vk.emitted ... stF ∧ P stF`).** -/
theorem inflightFtRun_emitted_exists {NW : Nat} (vk : VerifiedKernel)
    (hI : vk.kernel.inflightCheck NW 32 = true)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    {P : BvWorkgroupState NW 32 → Prop}
    (hL : LockTraceCert vk.kernel
      (abiInitBvWorkgroupState NW 32 vk.compiled.abi hbm kernarg wgX wgY wgZ) P) :
    ∃ stF,
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW 32 vk.compiled.abi hbm kernarg wgX wgY wgZ)
        stF ∧ P stF := by
  have F := GKernel.inflightCheck_sound hI
  have hU : CtrlUniform (abiInitBvWorkgroupState NW 32 vk.compiled.abi hbm kernarg wgX wgY wgZ) :=
    ctrlUniform_abiInit _ _ _ _ _ _ _ _
  obtain ⟨σ, hW⟩ := lockWalk_of_lockTraceCert F.bodyCtrlPure hU hL
  have hRun := vk.emitted_inflightFtRun_of_lockWalk F.nwPos F.wf hbm kernarg wgX wgY wgZ hW
  exact ⟨_, hRun, inflightFt_emitted_of_lockTraceCert_vk vk hI hbm kernarg wgX wgY wgZ hL _ hRun⟩

end OpLean.High
