/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.BlockCoalesce
public import OpLean.Lang.WorkgroupSem

/-!
# Fallthrough-Elided Multi-Wave Workgroup Semantics Preservation (`BlockCoalesceWg`)

Lifts fallthrough branch elision (`elideFallthrough`) from single-wave `BvCfgExec` (`BlockCoalesce`)
to schedule-universal multi-wave workgroup semantics (`BvWgExec`) and provides a bounded
fallthrough multi-wave simulator (`runBvWgFallthroughProgram`) with soundness theorem
`runBvWgFallthroughProgram_sound`. Strictly zero-Mathlib.
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

-- ---------------------------------------------------------------------------
-- Multi-Wave Fallthrough Workgroup Operational Semantics
-- ---------------------------------------------------------------------------

/-- Schedule-parameterized sequential multi-wave execution of one CFG epoch with fallthrough. -/
inductive BvWgFallthroughEpochRun {NW W : Nat} (prog : Cdna3Program) (pc nextPc : Nat) :
    List (Fin NW) → BvWorkgroupState NW W → BvWorkgroupState NW W → Prop where
  | nil (st : BvWorkgroupState NW W) :
      BvWgFallthroughEpochRun prog pc nextPc [] st st
  | cons {w : Fin NW} {rest : List (Fin NW)} {st cur st' : BvWorkgroupState NW W}
      {ws' : BvWaveState W} :
      BvFallthroughCfgSteps prog pc (waveView st w) nextPc ws' →
      cur = applyWaveResult st w ws' →
      BvWgFallthroughEpochRun prog pc nextPc rest cur st' →
      BvWgFallthroughEpochRun prog pc nextPc (w :: rest) st st'

/-- Schedule-universal fallthrough barrier epoch step across every valid schedule. -/
def BvWgFallthroughEpochStep {NW W : Nat} (prog : Cdna3Program) (pc nextPc : Nat)
    (st st' : BvWorkgroupState NW W) : Prop :=
  ∀ sched : List (Fin NW), ValidWaveSchedule NW sched →
    BvWgFallthroughEpochRun prog pc nextPc sched st st'

/-- Schedule-universal sequence of multi-wave barrier epochs under fallthrough semantics. -/
inductive BvWgFallthroughSteps {NW W : Nat} (prog : Cdna3Program) :
    Nat → BvWorkgroupState NW W → Nat → BvWorkgroupState NW W → Prop where
  | refl (pc : Nat) (st : BvWorkgroupState NW W) :
      BvWgFallthroughSteps prog pc st pc st
  | epoch {pc nextPc target : Nat} {st st₁ st₂ : BvWorkgroupState NW W} :
      BvWgFallthroughEpochStep prog pc nextPc st st₁ →
      BvWgFallthroughSteps prog nextPc st₁ target st₂ →
      BvWgFallthroughSteps prog pc st target st₂

theorem BvWgFallthroughSteps.trans {NW W : Nat} {prog : Cdna3Program}
    {pc₁ pc₂ pc₃ : Nat} {st₁ st₂ st₃ : BvWorkgroupState NW W}
    (h₁ : BvWgFallthroughSteps prog pc₁ st₁ pc₂ st₂)
    (h₂ : BvWgFallthroughSteps prog pc₂ st₂ pc₃ st₃) :
    BvWgFallthroughSteps prog pc₁ st₁ pc₃ st₃ := by
  induction h₁ with
  | refl => exact h₂
  | epoch hep _ ih => exact BvWgFallthroughSteps.epoch hep (ih h₂)

/-- Complete schedule-universal workgroup fallthrough execution to a terminating `s_endpgm` block. -/
def BvWgFallthroughExec {NW W : Nat} (prog : Cdna3Program)
    (st₀ stF : BvWorkgroupState NW W) : Prop :=
  ∃ termPc exitBlk,
    BvWgFallthroughSteps prog 0 st₀ termPc stF ∧
    prog.blocks[termPc]? = some exitBlk ∧
    ∀ w : Fin NW,
      execBvFallthroughBlockInstrs (prog.blocks[termPc + 1]?.map (·.id)) exitBlk.instrs
        (waveView stF w) = (waveView stF w, none)

-- ---------------------------------------------------------------------------
-- Schedule-Specific Simulator & Soundness under Fallthrough Semantics
-- ---------------------------------------------------------------------------

/-- Schedule-specific lockstep block-to-block workgroup execution with fallthrough. -/
inductive BvWgFallthroughSchedSteps {NW W : Nat} (prog : Cdna3Program) (sched : List (Fin NW)) :
    Nat → BvWorkgroupState NW W → Nat → BvWorkgroupState NW W → Prop where
  | refl (pc : Nat) (st : BvWorkgroupState NW W) :
      BvWgFallthroughSchedSteps prog sched pc st pc st
  | step {pc nextPc target : Nat} {st st₁ st₂ : BvWorkgroupState NW W} {blk : Cdna3Block} :
      prog.blocks[pc]? = some blk →
      BvWgFallthroughEpochRun prog pc nextPc sched st st₁ →
      BvWgFallthroughSchedSteps prog sched nextPc st₁ target st₂ →
      BvWgFallthroughSchedSteps prog sched pc st target st₂

/-- Exit block completion trace across wave schedule `sched` with fallthrough semantics. -/
inductive BvWgFallthroughEpochEnd {NW W : Nat} (next? : Option Nat) (blk : Cdna3Block) :
    List (Fin NW) → BvWorkgroupState NW W → BvWorkgroupState NW W → Prop where
  | nil (st : BvWorkgroupState NW W) :
      BvWgFallthroughEpochEnd next? blk [] st st
  | cons {w : Fin NW} {rest : List (Fin NW)} {st st' : BvWorkgroupState NW W}
      {ws' : BvWaveState W} :
      execBvFallthroughBlockInstrs next? blk.instrs (waveView st w) = (ws', none) →
      BvWgFallthroughEpochEnd next? blk rest (applyWaveResult st w ws') st' →
      BvWgFallthroughEpochEnd next? blk (w :: rest) st st'

/-- Schedule-specific complete multi-wave fallthrough execution to an `s_endpgm` block. -/
def BvWgFallthroughSchedExec {NW W : Nat} (prog : Cdna3Program) (sched : List (Fin NW))
    (st₀ stF : BvWorkgroupState NW W) : Prop :=
  ∃ termPc exitBlk stTerm,
    BvWgFallthroughSchedSteps prog sched 0 st₀ termPc stTerm ∧
    prog.blocks[termPc]? = some exitBlk ∧
    BvWgFallthroughEpochEnd (prog.blocks[termPc + 1]?.map (·.id)) exitBlk sched stTerm stF

/-- Step every wave in `sched` through basic block `blk` with fallthrough target `ft?`. -/
def runWaveFallthroughBlockSched {NW W : Nat} (ft? : Option Nat) (blk : Cdna3Block) :
    List (Fin NW) → BvWorkgroupState NW W → Option (Option Nat) →
      Option (BvWorkgroupState NW W × Option Nat)
  | [], st, some target? => some (st, target?)
  | [], _, none => none
  | w :: rest, st, target? =>
      let (ws', next?) := execBvFallthroughBlockInstrs ft? blk.instrs (waveView st w)
      let st' := applyWaveResult st w ws'
      match target? with
      | none => runWaveFallthroughBlockSched ft? blk rest st' (some next?)
      | some prevNext? =>
          if next? = prevNext? then
            runWaveFallthroughBlockSched ft? blk rest st' (some prevNext?)
          else
            none

/-- Bounded-fuel multi-wave fallthrough CFG simulator along schedule `sched`. -/
def runBvWgFallthroughProgramAux {NW W : Nat} (prog : Cdna3Program) (sched : List (Fin NW)) :
    Nat → Nat → BvWorkgroupState NW W → Option (BvWorkgroupState NW W)
  | 0, _, _ => none
  | fuel + 1, pc, st =>
      match prog.blocks[pc]? with
      | none => none
      | some blk =>
          let ft? := prog.blocks[pc + 1]?.map (·.id)
          match runWaveFallthroughBlockSched ft? blk sched st none with
          | some (st', some nextPc) =>
              runBvWgFallthroughProgramAux prog sched fuel nextPc st'
          | some (st', none) => some st'
          | none => none

/-- Execute a fallthrough-elided `Cdna3Program` over `NW` waves of width `W` along schedule `sched`. -/
def runBvWgFallthroughProgram {NW W : Nat} (prog : Cdna3Program) (fuel : Nat)
    (sched : List (Fin NW)) (st₀ : BvWorkgroupState NW W) :
    Option (BvWorkgroupState NW W) :=
  runBvWgFallthroughProgramAux prog sched fuel 0 st₀

private theorem runWaveFallthroughBlockSched_step_sound {NW W : Nat} {prog : Cdna3Program}
    {pc npc : Nat} {blk : Cdna3Block} (hblk : prog.blocks[pc]? = some blk) :
    ∀ (rem : List (Fin NW)) (st st' : BvWorkgroupState NW W) (t? : Option (Option Nat)),
      runWaveFallthroughBlockSched (prog.blocks[pc + 1]?.map (·.id)) blk rem st t? =
        some (st', some npc) →
      BvWgFallthroughEpochRun prog pc npc rem st st' := by
  intro rem
  induction rem with
  | nil =>
      intro st st' t? h
      cases t? with
      | none => simp [runWaveFallthroughBlockSched] at h
      | some target? =>
          simp only [runWaveFallthroughBlockSched, Option.some.injEq, Prod.mk.injEq] at h
          rcases h with ⟨rfl, rfl⟩
          exact BvWgFallthroughEpochRun.nil _
  | cons w rest ih =>
      intro st st' t? h
      dsimp only [runWaveFallthroughBlockSched] at h
      cases t? with
      | none =>
          dsimp only at h
          have h1 := ih (applyWaveResult st w
            (execBvFallthroughBlockInstrs (prog.blocks[pc + 1]?.map (·.id)) blk.instrs
              (waveView st w)).1)
            st' (some (execBvFallthroughBlockInstrs (prog.blocks[pc + 1]?.map (·.id))
              blk.instrs (waveView st w)).2) h
          have hn : (execBvFallthroughBlockInstrs (prog.blocks[pc + 1]?.map (·.id))
              blk.instrs (waveView st w)).2 = some npc := by
            clear h1
            suffices ∀ (xs : List (Fin NW)) (s s' : BvWorkgroupState NW W) (tx : Option Nat),
                runWaveFallthroughBlockSched (prog.blocks[pc + 1]?.map (·.id)) blk xs s (some tx) =
                  some (s', some npc) → tx = some npc from
              this rest _ st' _ h
            intro xs
            induction xs with
            | nil =>
                intro s s' tx h0
                simp [runWaveFallthroughBlockSched] at h0
                exact h0.2
            | cons u us ihu =>
                intro s s' tx h0
                dsimp only [runWaveFallthroughBlockSched] at h0
                split at h0
                · exact ihu _ s' tx h0
                · cases h0
          have hex : execBvFallthroughBlockInstrs (prog.blocks[pc + 1]?.map (·.id)) blk.instrs
              (waveView st w) =
              ((execBvFallthroughBlockInstrs (prog.blocks[pc + 1]?.map (·.id)) blk.instrs
                (waveView st w)).1, some npc) :=
            Prod.ext rfl hn
          exact BvWgFallthroughEpochRun.cons
            (BvFallthroughCfgSteps.step hblk hex (BvFallthroughCfgSteps.refl _ _)) rfl h1
      | some prev =>
          dsimp only at h
          split at h
          · rename_i heq
            have h1 := ih _ st' (some prev) h
            have hprev : prev = some npc := by
              suffices ∀ (xs : List (Fin NW)) (s s' : BvWorkgroupState NW W) (tx : Option Nat),
                  runWaveFallthroughBlockSched (prog.blocks[pc + 1]?.map (·.id)) blk xs s (some tx) =
                    some (s', some npc) → tx = some npc from
                this rest _ st' prev h
              intro xs
              induction xs with
              | nil =>
                  intro s s' tx h0
                  simp [runWaveFallthroughBlockSched] at h0
                  exact h0.2
              | cons u us ihu =>
                  intro s s' tx h0
                  dsimp only [runWaveFallthroughBlockSched] at h0
                  split at h0
                  · exact ihu _ s' tx h0
                  · cases h0
            subst hprev
            have hex : execBvFallthroughBlockInstrs (prog.blocks[pc + 1]?.map (·.id)) blk.instrs
                (waveView st w) =
                ((execBvFallthroughBlockInstrs (prog.blocks[pc + 1]?.map (·.id)) blk.instrs
                  (waveView st w)).1, some npc) :=
              Prod.ext rfl heq
            exact BvWgFallthroughEpochRun.cons
              (BvFallthroughCfgSteps.step hblk hex (BvFallthroughCfgSteps.refl _ _)) rfl h1
          · cases h

private theorem runWaveFallthroughBlockSched_none_sound {NW W : Nat} (ft? : Option Nat)
    (blk : Cdna3Block) :
    ∀ (rem : List (Fin NW)) (st st' : BvWorkgroupState NW W) (t? : Option (Option Nat)),
      runWaveFallthroughBlockSched ft? blk rem st t? = some (st', none) →
      BvWgFallthroughEpochEnd ft? blk rem st st' := by
  intro rem
  induction rem with
  | nil =>
      intro st st' t? h
      cases t? with
      | none => simp [runWaveFallthroughBlockSched] at h
      | some target? =>
          simp only [runWaveFallthroughBlockSched, Option.some.injEq, Prod.mk.injEq] at h
          rcases h with ⟨rfl, rfl⟩
          exact BvWgFallthroughEpochEnd.nil _
  | cons w rest ih =>
      intro st st' t? h
      dsimp only [runWaveFallthroughBlockSched] at h
      cases t? with
      | none =>
          dsimp only at h
          have h1 := ih (applyWaveResult st w
            (execBvFallthroughBlockInstrs ft? blk.instrs (waveView st w)).1)
            st' (some (execBvFallthroughBlockInstrs ft? blk.instrs (waveView st w)).2) h
          have hn : (execBvFallthroughBlockInstrs ft? blk.instrs (waveView st w)).2 = none := by
            suffices ∀ (xs : List (Fin NW)) (s s' : BvWorkgroupState NW W) (tx : Option Nat),
                runWaveFallthroughBlockSched ft? blk xs s (some tx) = some (s', none) →
                  tx = none from
              this rest _ st' _ h
            intro xs
            induction xs with
            | nil => intro s s' tx h0; simp [runWaveFallthroughBlockSched] at h0; exact h0.2
            | cons z zs ihz =>
                intro s s' tx h0
                dsimp only [runWaveFallthroughBlockSched] at h0
                split at h0
                · exact ihz _ s' tx h0
                · cases h0
          have hex : execBvFallthroughBlockInstrs ft? blk.instrs (waveView st w) =
              ((execBvFallthroughBlockInstrs ft? blk.instrs (waveView st w)).1, none) :=
            Prod.ext rfl hn
          exact BvWgFallthroughEpochEnd.cons hex h1
      | some prev =>
          dsimp only at h
          split at h
          · rename_i heq
            have h1 := ih _ st' (some prev) h
            have hprev : prev = none := by
              suffices ∀ (xs : List (Fin NW)) (s s' : BvWorkgroupState NW W) (tx : Option Nat),
                  runWaveFallthroughBlockSched ft? blk xs s (some tx) = some (s', none) →
                    tx = none from
                this rest _ st' prev h
              intro xs
              induction xs with
              | nil => intro s s' tx h0; simp [runWaveFallthroughBlockSched] at h0; exact h0.2
              | cons z zs ihz =>
                  intro s s' tx h0
                  dsimp only [runWaveFallthroughBlockSched] at h0
                  split at h0
                  · exact ihz _ s' tx h0
                  · cases h0
            subst hprev
            have hex : execBvFallthroughBlockInstrs ft? blk.instrs (waveView st w) =
                ((execBvFallthroughBlockInstrs ft? blk.instrs (waveView st w)).1, none) :=
              Prod.ext rfl heq
            exact BvWgFallthroughEpochEnd.cons hex h1
          · cases h

private theorem runBvWgFallthroughProgramAux_sound {NW W : Nat} (prog : Cdna3Program)
    (sched : List (Fin NW)) (fuel pc : Nat) (st stF : BvWorkgroupState NW W)
    (h : runBvWgFallthroughProgramAux prog sched fuel pc st = some stF) :
    ∃ termPc exitBlk stTerm,
      BvWgFallthroughSchedSteps prog sched pc st termPc stTerm ∧
      prog.blocks[termPc]? = some exitBlk ∧
      BvWgFallthroughEpochEnd (prog.blocks[termPc + 1]?.map (·.id)) exitBlk sched stTerm stF := by
  induction fuel generalizing pc st with
  | zero => simp [runBvWgFallthroughProgramAux] at h
  | succ f ih =>
      unfold runBvWgFallthroughProgramAux at h
      cases hblk : prog.blocks[pc]? with
      | none => simp [hblk] at h
      | some blk =>
          simp only [hblk] at h
          cases hrun : runWaveFallthroughBlockSched (prog.blocks[pc + 1]?.map (·.id)) blk sched st none with
          | none => simp [hrun] at h
          | some res =>
              simp only [hrun] at h
              rcases res with ⟨st', next?⟩
              cases next? with
              | none =>
                  simp only [Option.some.injEq] at h
                  subst h
                  exact ⟨pc, blk, st, BvWgFallthroughSchedSteps.refl _ _, hblk,
                    runWaveFallthroughBlockSched_none_sound (prog.blocks[pc + 1]?.map (·.id)) blk
                      sched st st' none hrun⟩
              | some npc =>
                  obtain ⟨tp, eb, stT, hrest, heb, hterm⟩ := ih npc st' h
                  have hep := runWaveFallthroughBlockSched_step_sound hblk sched st st' none hrun
                  exact ⟨tp, eb, stT, BvWgFallthroughSchedSteps.step hblk hep hrest, heb, hterm⟩

/-- Any terminating run of `runBvWgFallthroughProgram` certifies a concrete schedule trace
`BvWgFallthroughSchedExec prog sched st₀ stF`. -/
theorem runBvWgFallthroughProgram_sound {NW W : Nat} (prog : Cdna3Program) (fuel : Nat)
    (sched : List (Fin NW)) (st₀ stF : BvWorkgroupState NW W)
    (h : runBvWgFallthroughProgram prog fuel sched st₀ = some stF) :
    BvWgFallthroughSchedExec prog sched st₀ stF :=
  runBvWgFallthroughProgramAux_sound prog sched fuel 0 st₀ stF h

-- ---------------------------------------------------------------------------
-- Multi-Wave Fallthrough Semantics Preservation Theorem
-- ---------------------------------------------------------------------------

private theorem wgEpochRun_iff_fallthrough {NW W : Nat} (prog : Cdna3Program)
    (hTerm : ∀ b ∈ prog.blocks, EndsInTermOrBranch b.instrs)
    (pc nextPc : Nat) (sched : List (Fin NW)) (st st' : BvWorkgroupState NW W) :
    BvWgEpochRun prog pc nextPc sched st st' ↔
      BvWgFallthroughEpochRun (elideFallthrough prog) pc nextPc sched st st' := by
  constructor
  · intro h
    induction h with
    | nil s => exact BvWgFallthroughEpochRun.nil s
    | cons hcfg hcur _ ih =>
        exact BvWgFallthroughEpochRun.cons
          ((bvCfgSteps_iff_fallthrough prog hTerm _ _ _ _).mp hcfg) hcur ih
  · intro h
    induction h with
    | nil s => exact BvWgEpochRun.nil s
    | cons hcfg hcur _ ih =>
        exact BvWgEpochRun.cons
          ((bvCfgSteps_iff_fallthrough prog hTerm _ _ _ _).mpr hcfg) hcur ih

private theorem wgEpochStep_iff_fallthrough {NW W : Nat} (prog : Cdna3Program)
    (hTerm : ∀ b ∈ prog.blocks, EndsInTermOrBranch b.instrs)
    (pc nextPc : Nat) (st st' : BvWorkgroupState NW W) :
    BvWgEpochStep prog pc nextPc st st' ↔
      BvWgFallthroughEpochStep (elideFallthrough prog) pc nextPc st st' := by
  constructor
  · intro h sched hs
    exact (wgEpochRun_iff_fallthrough prog hTerm pc nextPc sched st st').mp (h sched hs)
  · intro h sched hs
    exact (wgEpochRun_iff_fallthrough prog hTerm pc nextPc sched st st').mpr (h sched hs)

private theorem wgSteps_iff_fallthrough {NW W : Nat} (prog : Cdna3Program)
    (hTerm : ∀ b ∈ prog.blocks, EndsInTermOrBranch b.instrs)
    (pc₀ : Nat) (st₀ : BvWorkgroupState NW W) (pcF : Nat) (stF : BvWorkgroupState NW W) :
    BvWgSteps prog pc₀ st₀ pcF stF ↔
      BvWgFallthroughSteps (elideFallthrough prog) pc₀ st₀ pcF stF := by
  constructor
  · intro h
    induction h with
    | refl p s => exact BvWgFallthroughSteps.refl p s
    | epoch hep _ ih =>
        exact BvWgFallthroughSteps.epoch
          ((wgEpochStep_iff_fallthrough prog hTerm _ _ _ _).mp hep) ih
  · intro h
    induction h with
    | refl p s => exact BvWgSteps.refl p s
    | epoch hep _ ih =>
        exact BvWgSteps.epoch
          ((wgEpochStep_iff_fallthrough prog hTerm _ _ _ _).mpr hep) ih

/-- Machine-checked multi-wave semantics preservation theorem: fallthrough branch elision
preserves schedule-universal `BvWgExec` on every compiled kernel `compileKernel k`. -/
theorem elideFallthrough_preserves_bvWgExec {NW W : Nat} (k : GKernel)
    (st₀ stF : BvWorkgroupState NW W) :
    BvWgExec (compileKernel k) st₀ stF ↔
      BvWgFallthroughExec (elideFallthrough (compileKernel k)) st₀ stF := by
  have hTerm := (compileKernel_contiguous_and_terminated k).2
  constructor
  · rintro ⟨termPc, exitBlk, hSteps, hExit, hEnd⟩
    have hlt : termPc < (compileKernel k).blocks.length := by
      by_contra hge
      rw [List.getElem?_eq_none (by omega)] at hExit
      cases hExit
    have hltE : termPc < (elideFallthrough (compileKernel k)).blocks.length := by
      simpa [elideFallthrough, elideFallthroughBlocks_length] using hlt
    obtain ⟨bElide, hElide⟩ : ∃ be, (elideFallthrough (compileKernel k)).blocks[termPc]? = some be :=
      ⟨_, List.getElem?_eq_getElem hltE⟩
    refine ⟨termPc, bElide,
      (wgSteps_iff_fallthrough (compileKernel k) hTerm 0 st₀ termPc stF).mp hSteps,
      hElide, fun w => ?_⟩
    have hEq := execBvBlock_elide_eq (compileKernel k) hTerm termPc (waveView stF w)
      exitBlk bElide hExit hElide
    exact hEq.trans (hEnd w)
  · rintro ⟨termPc, bElide, hStepsE, hElide, hEndE⟩
    have hltE : termPc < (elideFallthrough (compileKernel k)).blocks.length := by
      by_contra hge
      rw [List.getElem?_eq_none (by omega)] at hElide
      cases hElide
    have hlt : termPc < (compileKernel k).blocks.length := by
      simpa [elideFallthrough, elideFallthroughBlocks_length] using hltE
    obtain ⟨exitBlk, hExit⟩ : ∃ bo, (compileKernel k).blocks[termPc]? = some bo :=
      ⟨_, List.getElem?_eq_getElem hlt⟩
    refine ⟨termPc, exitBlk,
      (wgSteps_iff_fallthrough (compileKernel k) hTerm 0 st₀ termPc stF).mpr hStepsE,
      hExit, fun w => ?_⟩
    have hEq := execBvBlock_elide_eq (compileKernel k) hTerm termPc (waveView stF w)
      exitBlk bElide hExit hElide
    exact hEq.symm.trans (hEndE w)

end OpLean.Lang
