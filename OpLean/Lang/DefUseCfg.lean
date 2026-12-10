/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.DefUse
public import OpLean.Lang.CfgAsyncDefs
public import OpLean.Lang.InflightWave

/-!
# Relational `DefUse` Simulation on `CfgAsyncRun` (`OpLean.Lang.DefUseCfg`)

Proves that for any program `prog` passing `defUseCheck prog (entryDefs abi) cert = true` and
`progInflightWf prog = true`, any two initial workgroup states `st₁, st₂` satisfying
`InitAgree abi st₁ st₂` (agreeing only on `hbm`, `lds`, `kernarg`, `s[0:1]`, enabled workgroup-ID
SGPRs, and `v[0]`, with arbitrary per-wave/per-lane junk in all other registers and `scc`) simulate
step-for-step under `CfgAsyncStep` with identical control flow, identical `hbm`, and identical `lds`
(`cfgAsyncRun_defTransfer`).
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

/-- Relational simulation invariant between two `CfgAsyncState` runs sharing positions, `hbm`,
`lds`, and `kernarg`, and agreeing on `defsAt prog cert p` at each active wave's position `p`. -/
structure CfgDefRel {NW W : Nat} (prog : Cdna3Program) (cert : Array DefSet)
    (s₁ s₂ : CfgAsyncState NW W) : Prop where
  pos_eq : s₁.pos = s₂.pos
  hbm_eq : s₁.wg.hbm = s₂.wg.hbm
  lds_eq : s₁.wg.lds = s₂.wg.lds
  kernarg_eq : s₁.wg.kernarg = s₂.wg.kernarg
  waves_agree : ∀ (w : Fin NW) (p : CfgPos),
    s₁.pos w = some p → DefAgree (defsAt prog cert p) (s₁.wg.waves w) (s₂.wg.waves w)

omit [OpLean.Lang.HwFp] in
theorem wmmaLanesOk_32 (ins : Cdna3Instr) : wmmaLanesOk 32 ins = true := by
  cases ins <;> rfl

/-- **Single-step `DefUse` simulation for `CfgAsyncStep`.** -/
theorem cfgDefRel_step {NW W : Nat} {prog : Cdna3Program} {entryD : DefSet} {cert : Array DefSet}
    (hDU : defUseCheck prog entryD cert = true)
    (hWf : progInflightWf prog = true)
    (hLanes : ∀ p ins, cfgInstrAt prog p = some ins → wmmaLanesOk W ins = true)
    {s₁ s₂ s₁' : CfgAsyncState NW W}
    (hRel : CfgDefRel prog cert s₁ s₂)
    (hStep : CfgAsyncStep prog s₁ s₁') :
    ∃ s₂', CfgAsyncStep prog s₂ s₂' ∧ CfgDefRel prog cert s₁' s₂' := by
  cases hStep with
  | fallOff w p hp hnone =>
      have hp₂ : s₂.pos w = some p := by rw [← hRel.pos_eq]; exact hp
      refine ⟨_, CfgAsyncStep.fallOff s₂ w p hp₂ hnone, ?_⟩
      refine ⟨by simp [hRel.pos_eq], hRel.hbm_eq, hRel.lds_eq, hRel.kernarg_eq, ?_⟩
      intro u q hq
      by_cases hu : u = w
      · subst hu; simp at hq
      · simp only [hu, ↓reduceIte] at hq
        exact hRel.waves_agree u q hq
  | barrier hbar hexist =>
      have hbar₂ : ∀ w p, s₂.pos w = some p → cfgInstrAt prog p = some .sBarrier := by
        rw [← hRel.pos_eq]; exact hbar
      have hexist₂ : ∃ w, s₂.pos w ≠ none := by
        rw [← hRel.pos_eq]; exact hexist
      refine ⟨_, CfgAsyncStep.barrier s₂ hbar₂ hexist₂, ?_⟩
      refine ⟨by simp [hRel.pos_eq], hRel.hbm_eq, hRel.lds_eq, hRel.kernarg_eq, ?_⟩
      intro u q hq
      cases hpu : s₁.pos u with
      | none => simp [hpu] at hq
      | some pu =>
          simp only [hpu, Option.map_some, Option.some.injEq] at hq
          subst hq
          have ⟨_, hsucc⟩ := defUseCheck_instr hDU (hbar u pu hpu)
          have hle := hsucc false (pu.1, pu.2 + 1) rfl
          have hbar_empty : (defsAt prog cert pu).union (instrDefWrites .sBarrier) =
              defsAt prog cert pu := by
            cases hd : defsAt prog cert pu
            simp [DefSet.union, instrDefWrites, instrWritesScc]
          rw [hbar_empty] at hle
          exact (hRel.waves_agree u pu hpu).mono hle
  | wave w p ins hp hins hnb =>
      have hp₂ : s₂.pos w = some p := by rw [← hRel.pos_eq]; exact hp
      have hwfi : instrInflightWf prog.arch ins = true := (instr_wf_of_cfgInstrAt hWf hins).1
      have hlanes : wmmaLanesOk W ins = true := hLanes p ins hins
      obtain ⟨hRead, hSuccDef⟩ := defUseCheck_instr hDU hins
      have hDA_pre : DefAgree (defsAt prog cert p)
          (privOfWaveState (waveView s₁.wg w)) (privOfWaveState (waveView s₂.wg w)) := by
        simpa using hRel.waves_agree w p hp
      obtain ⟨hDA_post, hL', hH', _, hSuccEq⟩ :=
        execBvInstr_defAgree (pos := p) hwfi hlanes hRead hDA_pre
          hRel.kernarg_eq hRel.lds_eq hRel.hbm_eq
      refine ⟨_, CfgAsyncStep.wave s₂ w p ins hp₂ hins hnb, ?_⟩
      refine ⟨?_, hH', hL', hRel.kernarg_eq, ?_⟩
      · funext u
        by_cases hu : u = w
        · subst hu; simp [hSuccEq]
        · simp [hu, hRel.pos_eq]
      · intro u q hq
        by_cases hu : u = w
        · subst hu
          simp only [↓reduceIte] at hq
          rw [applyWaveResult_waves_same, applyWaveResult_waves_same]
          exact hDA_post.mono (hSuccDef (execBvInstr ins (waveView s₁.wg u)).scc q hq)
        · simp only [hu, ↓reduceIte] at hq
          rw [applyWaveResult_waves_ne _ _ hu, applyWaveResult_waves_ne _ _ hu]
          exact hRel.waves_agree u q hq

/-- Multi-step `DefUse` simulation for `CfgAsyncExec`. -/
theorem cfgDefRel_exec {NW W : Nat} {prog : Cdna3Program} {entryD : DefSet} {cert : Array DefSet}
    (hDU : defUseCheck prog entryD cert = true)
    (hWf : progInflightWf prog = true)
    (hLanes : ∀ p ins, cfgInstrAt prog p = some ins → wmmaLanesOk W ins = true)
    {s₁ t₁ s₂ : CfgAsyncState NW W}
    (hRel : CfgDefRel prog cert s₁ s₂)
    (hExec : CfgAsyncExec prog s₁ t₁) :
    ∃ t₂, CfgAsyncExec prog s₂ t₂ ∧ CfgDefRel prog cert t₁ t₂ := by
  induction hExec generalizing s₂ with
  | refl => exact ⟨s₂, .refl _, hRel⟩
  | step hs _ ih =>
      obtain ⟨s₂', hs₂', hRel'⟩ := cfgDefRel_step hDU hWf hLanes hRel hs
      obtain ⟨t₂, ht₂, hRelF⟩ := ih hRel'
      exact ⟨t₂, .step hs₂' ht₂, hRelF⟩

/-- **Complete-run `DefUse` transfer (`CfgAsyncRun`).** Every complete run from `st₁` transfers to a
complete run from any `st₂` with `InitAgree abi st₁ st₂`, ending with identical `hbm` and `lds`. -/
theorem cfgAsyncRun_defTransfer {NW W : Nat} {prog : Cdna3Program} {abi : GAbiConfig}
    {cert : Array DefSet}
    (hDU : defUseCheck prog (entryDefs abi) cert = true)
    (hWf : progInflightWf prog = true)
    (hLanes : ∀ p ins, cfgInstrAt prog p = some ins → wmmaLanesOk W ins = true)
    {st₁ st₂ stF₁ : BvWorkgroupState NW W}
    (hInit : InitAgree abi st₁ st₂)
    (hRun : CfgAsyncRun prog st₁ stF₁) :
    ∃ stF₂, CfgAsyncRun prog st₂ stF₂ ∧ stF₁.hbm = stF₂.hbm ∧ stF₁.lds = stF₂.lds := by
  have hEnt := defUseCheck_entry hDU
  have hRel₀ : CfgDefRel prog cert
      ⟨st₁, fun _ => some (0, 0)⟩ ⟨st₂, fun _ => some (0, 0)⟩ := by
    refine ⟨rfl, hInit.1, hInit.2.1, hInit.2.2.1, fun w p hp => ?_⟩
    obtain rfl : ((0, 0) : CfgPos) = p := Option.some.inj hp
    exact (hInit.2.2.2 w).mono hEnt
  obtain ⟨⟨stF₂, posF₂⟩, hExec₂, hRelF⟩ := cfgDefRel_exec hDU hWf hLanes hRel₀ hRun
  have hpos : posF₂ = (fun _ => none) := hRelF.pos_eq.symm
  subst hpos
  exact ⟨stF₂, hExec₂, hRelF.hbm_eq, hRelF.lds_eq⟩

end OpLean.Lang
