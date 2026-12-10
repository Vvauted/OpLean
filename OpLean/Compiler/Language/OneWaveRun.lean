/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.InflightSingleWave
public import OpLean.High.InitFidelity

/-!
# Single-wave run existence (`OpLean.Compiler.Language.OneWaveRun`)

`OpLean.High.InflightSingleWave` proves that every 1-wave `LockWalk` agrees with a given
`BvCfgExec` (`bvCfgExec_lockWalk_one`). This file proves the converse existence direction:

* `lockWalk_exists_of_bvCfgExec_one` — a 1-wave `BvCfgExec prog (waveView st₀ 0) wsF` yields a
  complete `LockWalk prog (some (0, 0)) st₀ σ` (the walk follows the executed blocks);
* `inflightFtRun_emitted_anyLaunch_exists_of_bvCfgExec` — hence, for any `VerifiedKernel` whose
  single-wave functional theorem is a `BvCfgExec` (every single-wave `StrongIR` and Lane-DSL
  kernel), a complete free-running `InflightFtRun vk.emitted stLaunch stF` exists from **every**
  hardware launch state `stLaunch` satisfying `AbiLaunchAgree` (non-vacuity of the single-wave
  in-flight theorems).
-/

@[expose] public section

namespace OpLean.Compiler.Language

set_option linter.concreteInstances false

open OpLean.Lang OpLean.AMDGPU OpLean.High

private theorem fin_one_eq_zero (w : Fin 1) : w = 0 := Subsingleton.elim _ _

private theorem execBvBlockInstrs_walk_one [HwFp] {W : Nat} {prog : Cdna3Program}
    {pc : Nat} {blk : Cdna3Block} (hblk : prog.blocks[pc]? = some blk) :
    ∀ (l : List Cdna3Instr) (idx : Nat),
      (∀ k, blk.instrs[idx + k]? = l[k]?) →
      ∀ (st : BvWorkgroupState 1 W) (ws₁ : BvWaveState W) (res : Option Nat),
        execBvBlockInstrs l (waveView st 0) = (ws₁, res) →
        match res with
        | none => ∃ σ, LockWalk prog (some (pc, idx)) st σ
        | some nextPc =>
            ∃ st₁ : BvWorkgroupState 1 W, waveView st₁ 0 = ws₁ ∧
              ((∃ σ', LockWalk prog (some (nextPc, 0)) st₁ σ') →
                ∃ σ, LockWalk prog (some (pc, idx)) st σ)
  | [], idx, hmatch, st, ws₁, res, hex => by
      simp only [execBvBlockInstrs, Prod.mk.injEq] at hex
      rcases hex with ⟨rfl, rfl⟩
      have hnone : cfgInstrAt prog (pc, idx) = none := by
        simp only [cfgInstrAt, hblk]
        simpa using hmatch 0
      exact ⟨[], LockWalk.fallOff _ _ hnone⟩
  | ins :: rest, idx, hmatch, st, ws₁, res, hex => by
      have hins_at : cfgInstrAt prog (pc, idx) = some ins := by
        simp only [cfgInstrAt, hblk]
        simpa using hmatch 0
      have hmatch' : ∀ k, blk.instrs[idx + 1 + k]? = rest[k]? := by
        intro k
        have h1 := hmatch (k + 1)
        rw [show idx + (k + 1) = idx + 1 + k by omega] at h1
        simpa using h1
      let st' := MProg.lockRun [cfgItem (W := W) ins] st
      have hwv' : waveView st' 0 = execBvInstr ins (waveView st 0) :=
        waveView_lockRun_cfgItem_one ins st
      have hb : ∀ w : Fin 1, (st'.waves w).scc = (execBvInstr ins (waveView st 0)).scc := by
        intro w
        rw [fin_one_eq_zero w]
        have hscc : (st'.waves 0).scc = (waveView st' 0).scc := rfl
        rw [hscc, hwv']
      -- one lock-step from `(pc, idx)` given a walk from the successor
      have hstep : ∀ {σ'}, LockWalk prog (cfgSucc (pc, idx) ins (execBvInstr ins (waveView st 0)).scc)
          st' σ' → ∃ σ, LockWalk prog (some (pc, idx)) st σ :=
        fun hw => ⟨_, LockWalk.step _ ins _ st hins_at hb hw⟩
      cases ins with
      | sEndpgm =>
          simp only [execBvBlockInstrs, Prod.mk.injEq] at hex
          rcases hex with ⟨rfl, rfl⟩
          exact hstep (LockWalk.halted _)
      | sBranch tgt =>
          simp only [execBvBlockInstrs, Prod.mk.injEq] at hex
          rcases hex with ⟨rfl, rfl⟩
          exact ⟨st', by simpa [execBvInstr] using hwv', fun ⟨_, hw⟩ => hstep hw⟩
      | sCbranchScc1 tgt =>
          simp only [execBvBlockInstrs] at hex
          have hscc_id : (execBvInstr (.sCbranchScc1 tgt) (waveView st 0)).scc =
              (waveView st 0).scc := rfl
          have hwv_eq : waveView st' 0 = waveView st 0 := by simpa [execBvInstr] using hwv'
          cases hc : (waveView st 0).scc
          · simp only [hc, Bool.false_eq_true, ↓reduceIte] at hex
            rw [← hwv_eq] at hex
            have ih := execBvBlockInstrs_walk_one hblk rest (idx + 1) hmatch' st' ws₁ res hex
            have hsucc : cfgSucc (pc, idx) (.sCbranchScc1 tgt)
                (execBvInstr (.sCbranchScc1 tgt) (waveView st 0)).scc = some (pc, idx + 1) := by
              rw [hscc_id, hc]; rfl
            cases res with
            | none =>
                obtain ⟨σ, hw⟩ := ih
                exact hstep (by rw [hsucc]; exact hw)
            | some nextPc =>
                obtain ⟨st₁, h1, h2⟩ := ih
                exact ⟨st₁, h1, fun hw => by
                  obtain ⟨σ, hw'⟩ := h2 hw
                  exact hstep (by rw [hsucc]; exact hw')⟩
          · simp only [hc, ↓reduceIte, Prod.mk.injEq] at hex
            rcases hex with ⟨rfl, rfl⟩
            have hsucc : cfgSucc (pc, idx) (.sCbranchScc1 tgt)
                (execBvInstr (.sCbranchScc1 tgt) (waveView st 0)).scc = some (tgt, 0) := by
              rw [hscc_id, hc]; rfl
            exact ⟨st', hwv_eq, fun ⟨_, hw⟩ => hstep (by rw [hsucc]; exact hw)⟩
      | sCbranchScc0 tgt =>
          simp only [execBvBlockInstrs] at hex
          have hscc_id : (execBvInstr (.sCbranchScc0 tgt) (waveView st 0)).scc =
              (waveView st 0).scc := rfl
          have hwv_eq : waveView st' 0 = waveView st 0 := by simpa [execBvInstr] using hwv'
          cases hc : (waveView st 0).scc
          · simp only [hc, Bool.not_false, ↓reduceIte, Prod.mk.injEq] at hex
            rcases hex with ⟨rfl, rfl⟩
            have hsucc : cfgSucc (pc, idx) (.sCbranchScc0 tgt)
                (execBvInstr (.sCbranchScc0 tgt) (waveView st 0)).scc = some (tgt, 0) := by
              rw [hscc_id, hc]; rfl
            exact ⟨st', hwv_eq, fun ⟨_, hw⟩ => hstep (by rw [hsucc]; exact hw)⟩
          · simp only [hc, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hex
            rw [← hwv_eq] at hex
            have ih := execBvBlockInstrs_walk_one hblk rest (idx + 1) hmatch' st' ws₁ res hex
            have hsucc : cfgSucc (pc, idx) (.sCbranchScc0 tgt)
                (execBvInstr (.sCbranchScc0 tgt) (waveView st 0)).scc = some (pc, idx + 1) := by
              rw [hscc_id, hc]; rfl
            cases res with
            | none =>
                obtain ⟨σ, hw⟩ := ih
                exact hstep (by rw [hsucc]; exact hw)
            | some nextPc =>
                obtain ⟨st₁, h1, h2⟩ := ih
                exact ⟨st₁, h1, fun hw => by
                  obtain ⟨σ, hw'⟩ := h2 hw
                  exact hstep (by rw [hsucc]; exact hw')⟩
      | _ =>
          have hstep_rest : execBvBlockInstrs rest (waveView st' 0) = (ws₁, res) := by
            rw [hwv']; exact hex
          have ih := execBvBlockInstrs_walk_one hblk rest (idx + 1) hmatch' st' ws₁ res hstep_rest
          cases res with
          | none =>
              obtain ⟨σ, hw⟩ := ih
              exact hstep hw
          | some nextPc =>
              obtain ⟨st₁, h1, h2⟩ := ih
              exact ⟨st₁, h1, fun hw => by
                obtain ⟨σ, hw'⟩ := h2 hw
                exact hstep hw'⟩

private theorem bvCfgSteps_walk_one [HwFp] {W : Nat} {prog : Cdna3Program}
    {pc termPc : Nat} {ws₀ wsTerm : BvWaveState W}
    (hs : BvCfgSteps prog pc ws₀ termPc wsTerm) :
    ∀ (st : BvWorkgroupState 1 W), waveView st 0 = ws₀ →
      ∃ stTerm : BvWorkgroupState 1 W, waveView stTerm 0 = wsTerm ∧
        ((∃ σ', LockWalk prog (some (termPc, 0)) stTerm σ') →
          ∃ σ, LockWalk prog (some (pc, 0)) st σ) := by
  induction hs with
  | refl _ _ =>
      intro st hview
      exact ⟨st, hview, id⟩
  | @step pc nextPc target ws ws₁ ws₂ blk hblk hex _ ih =>
      intro st hview
      rw [← hview] at hex
      have hB := execBvBlockInstrs_walk_one hblk blk.instrs 0 (fun k => by simp) st ws₁
        (some nextPc) hex
      obtain ⟨st₁, hview₁, hback₁⟩ := hB
      obtain ⟨stTerm, hviewT, hbackT⟩ := ih st₁ hview₁
      exact ⟨stTerm, hviewT, fun hw => hback₁ (hbackT hw)⟩

/-- **1-wave `BvCfgExec` → existence of a complete `LockWalk`.** -/
theorem lockWalk_exists_of_bvCfgExec_one [HwFp] {W : Nat} {prog : Cdna3Program}
    {st₀ : BvWorkgroupState 1 W} {wsF : BvWaveState W}
    (hex : BvCfgExec prog (waveView st₀ 0) wsF) :
    ∃ σ, LockWalk prog (some (0, 0)) st₀ σ := by
  obtain ⟨termPc, exitBlk, wsTerm, hsteps, hblk, hterm⟩ := hex
  obtain ⟨stTerm, hviewT, hback⟩ := bvCfgSteps_walk_one hsteps st₀ rfl
  rw [← hviewT] at hterm
  have hEnd := execBvBlockInstrs_walk_one hblk exitBlk.instrs 0 (fun k => by simp) stTerm wsF
    none hterm
  exact hback hEnd

/-- **Non-vacuity for single-wave kernels from ANY hardware launch state.** Any single-wave
`VerifiedKernel` with a `BvCfgExec` functional run from the canonical ABI state, passing the
decidable gates `inflightCheck 1 32` and `defUseOk`, has a complete free-running
`InflightFtRun vk.emitted stLaunch stF` from every `stLaunch` satisfying `AbiLaunchAgree`. -/
theorem inflightFtRun_emitted_anyLaunch_exists_of_bvCfgExec [HwFp] (vk : VerifiedKernel)
    (hI : vk.kernel.inflightCheck 1 32 = true)
    (hDU : vk.defUseOk = true)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    {wsF : BvWaveState 32}
    (hex : BvCfgExec vk.compiled
      (abiInitBvWaveState 32 vk.compiled.abi hbm kernarg wgX wgY wgZ) wsF)
    {stLaunch : BvWorkgroupState 1 32}
    (hL : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi hbm kernarg wgX wgY wgZ stLaunch) :
    ∃ stF, InflightFtRun vk.emitted stLaunch stF := by
  have F := GKernel.inflightCheck_sound hI
  rw [← abiInitBvWorkgroupState_waveView_zero (W := 32) vk.compiled.abi hbm kernarg wgX wgY wgZ]
    at hex
  obtain ⟨σ, hW⟩ := lockWalk_exists_of_bvCfgExec_one hex
  have hCfg₀ := cfgAsyncRun_of_lockWalk (by decide : 0 < 1) hW
  have hCfgLds : CfgAsyncRun vk.compiled
      (abiInitBvWorkgroupStateLds 1 32 vk.compiled.abi hbm (fun _ => 0#32) kernarg wgX wgY wgZ)
      (MProg.lockRun (σ.map (cfgItem (W := 32)))
        (abiInitBvWorkgroupState 1 32 vk.compiled.abi hbm kernarg wgX wgY wgZ)) := by
    simpa using hCfg₀
  have hL' : AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi hbm (fun _ => 0#32)
      kernarg wgX wgY wgZ stLaunch := by
    simpa [AbiLaunchAgreeLds, AbiLaunchAgree] using hL
  obtain ⟨cert, hCert⟩ := progDefUseOk_exists_cert hDU
  obtain ⟨stF, hRun, _, _⟩ := inflightFtRun_emitted_anyLaunch_of_cfgAsyncRun vk hCert F.wf hL' hCfgLds
  exact ⟨stF, hRun⟩

end OpLean.Compiler.Language
