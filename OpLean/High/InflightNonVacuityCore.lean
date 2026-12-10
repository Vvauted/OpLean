/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.InitFidelity
import Lean

/-!
# Non-Vacuity Core for the `vk.emitted` In-Flight Theorems (`OpLean.High.InflightNonVacuityCore`)

The catalogue theorems of `OpLean.High.InflightAll` have the shape
`∀ hyps, ∀ stF, InflightFtRun vk.emitted (abiLaunchBvWorkgroupState …) stF → post stF`, which is
vacuous unless a complete in-flight run exists. This file provides the generic run-existence
constructions used to discharge that, one per proof route of the catalogue:

1. **Single wave (`NW = 1`, any `W`)**: `lockWalk_of_bvCfgExec_one` — every sequential
   `BvCfgExec` execution of a CFG is realized by a lock-step `LockWalk` (the converse of
   `bvCfgExec_lockWalk_one`), hence (`inflightFtRun_emitted_exists_one`) by a complete
   `InflightFtRun vk.emitted` run from the padded hardware launch state.
2. **`HKernel.inflightCheck` (hoisted cooperative GEMMs)**: `lowerHKernel_emitted_inflightFt_exists_of_check`.
3. **`HKernel.cfgAsyncCheckG` (unhoisted GEMMs, FlashAttention-2)**:
   `lowerHKernel_emitted_inflightFt_exists_of_checkG`.
4. **`HKernel.laneAsyncCheck` (multi-wave scalar kernels)**: `lowerHKernel_scalar_emitted_inflightFt_exists`
   and `symWg_emitted_inflight_exists`.
5. **LLM lane kernels**: `LaneKernel.emitted_inflight_exists_of_functional`.

It also provides the term elaborator `nonvac_of% thm`, which turns the statement
`∀ xs, ∀ stF, InflightFtRun P S stF → Q` of a theorem `thm` into its non-vacuity statement
`∀ xs, ∃ stF, InflightFtRun P S stF ∧ Q` (same hypotheses `xs`), and the combinator
`exists_and_of_forall`.
-/

@[expose] public section

set_option linter.concreteInstances false

namespace OpLean.Lang

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Single-Wave `BvCfgExec` → `LockWalk` (converse of `bvCfgExec_lockWalk_one`)
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
private theorem fin_one_eq_zero (w : Fin 1) : w = 0 := Subsingleton.elim _ _

private theorem lockWalk_of_execBvBlockInstrs_one {W : Nat} {prog : Cdna3Program}
    {pc : Nat} {blk : Cdna3Block} (hblk : prog.blocks[pc]? = some blk) :
    ∀ (l : List Cdna3Instr) (idx : Nat),
      (∀ k, blk.instrs[idx + k]? = l[k]?) →
      ∀ (st : BvWorkgroupState 1 W) (ws₁ : BvWaveState W) (res : Option Nat),
        execBvBlockInstrs l (waveView st 0) = (ws₁, res) →
        (∀ nextPc, res = some nextPc → ∀ st₁ : BvWorkgroupState 1 W, waveView st₁ 0 = ws₁ →
          ∃ σ, LockWalk prog (some (nextPc, 0)) st₁ σ) →
        ∃ σ, LockWalk prog (some (pc, idx)) st σ
  | [], idx, hmatch, st, ws₁, res, _, _ => by
      have hnone : cfgInstrAt prog (pc, idx) = none := by
        simp only [cfgInstrAt, hblk]
        simpa using hmatch 0
      exact ⟨[], LockWalk.fallOff _ _ hnone⟩
  | ins :: rest, idx, hmatch, st, ws₁, res, hex, hK => by
      have hins_at : cfgInstrAt prog (pc, idx) = some ins := by
        simp only [cfgInstrAt, hblk]
        simpa using hmatch 0
      have hmatch' : ∀ k, blk.instrs[idx + 1 + k]? = rest[k]? := by
        intro k
        have h1 := hmatch (k + 1)
        rw [show idx + (k + 1) = idx + 1 + k by omega] at h1
        simpa using h1
      have hwv' : waveView (MProg.lockRun [cfgItem (W := W) ins] st) 0 =
          execBvInstr ins (waveView st 0) :=
        waveView_lockRun_cfgItem_one ins st
      have hb : ∀ w : Fin 1, ((MProg.lockRun [cfgItem (W := W) ins] st).waves w).scc =
          (execBvInstr ins (waveView st 0)).scc := by
        intro w
        rw [fin_one_eq_zero w, ← hwv']
        rfl
      suffices h : ∃ σ', LockWalk prog (cfgSucc (pc, idx) ins (execBvInstr ins (waveView st 0)).scc)
          (MProg.lockRun [cfgItem (W := W) ins] st) σ' by
        obtain ⟨σ', h⟩ := h
        exact ⟨ins :: σ', LockWalk.step _ ins _ st hins_at hb h⟩
      cases ins with
      | sEndpgm => exact ⟨[], LockWalk.halted _⟩
      | sBranch tgt =>
          simp only [execBvBlockInstrs, Prod.mk.injEq] at hex
          rcases hex with ⟨rfl, rfl⟩
          exact hK tgt rfl _ (by simpa [execBvInstr] using hwv')
      | sCbranchScc1 tgt =>
          simp only [execBvBlockInstrs] at hex
          have hscc_id : (execBvInstr (.sCbranchScc1 tgt) (waveView st 0)).scc =
              (waveView st 0).scc := rfl
          rw [hscc_id]
          have hwv_eq : waveView (MProg.lockRun [cfgItem (W := W) (.sCbranchScc1 tgt)] st) 0 =
              waveView st 0 := by
            simpa [execBvInstr] using hwv'
          cases hc : (waveView st 0).scc
          · simp only [hc, Bool.false_eq_true, ↓reduceIte] at hex
            simp only [cfgSucc, Bool.false_eq_true, ↓reduceIte]
            rw [← hwv_eq] at hex
            exact lockWalk_of_execBvBlockInstrs_one hblk rest (idx + 1) hmatch' _ ws₁ res hex hK
          · simp only [hc, ↓reduceIte, Prod.mk.injEq] at hex
            rcases hex with ⟨rfl, rfl⟩
            simp only [cfgSucc, ↓reduceIte]
            exact hK tgt rfl _ hwv_eq
      | sCbranchScc0 tgt =>
          simp only [execBvBlockInstrs] at hex
          have hscc_id : (execBvInstr (.sCbranchScc0 tgt) (waveView st 0)).scc =
              (waveView st 0).scc := rfl
          rw [hscc_id]
          have hwv_eq : waveView (MProg.lockRun [cfgItem (W := W) (.sCbranchScc0 tgt)] st) 0 =
              waveView st 0 := by
            simpa [execBvInstr] using hwv'
          cases hc : (waveView st 0).scc
          · simp only [hc, Bool.not_false, ↓reduceIte, Prod.mk.injEq] at hex
            rcases hex with ⟨rfl, rfl⟩
            simp only [cfgSucc, Bool.not_false, ↓reduceIte]
            exact hK tgt rfl _ hwv_eq
          · simp only [hc, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hex
            simp only [cfgSucc, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
            rw [← hwv_eq] at hex
            exact lockWalk_of_execBvBlockInstrs_one hblk rest (idx + 1) hmatch' _ ws₁ res hex hK
      | _ =>
          exact lockWalk_of_execBvBlockInstrs_one hblk rest (idx + 1) hmatch' _ ws₁ res
            (by rw [hwv']; exact hex) hK

private theorem lockWalk_of_bvCfgSteps_one {W : Nat} {prog : Cdna3Program}
    {pc termPc : Nat} {ws₀ wsTerm : BvWaveState W}
    (hs : BvCfgSteps prog pc ws₀ termPc wsTerm) :
    (∀ st : BvWorkgroupState 1 W, waveView st 0 = wsTerm →
      ∃ σ, LockWalk prog (some (termPc, 0)) st σ) →
    ∀ st : BvWorkgroupState 1 W, waveView st 0 = ws₀ →
      ∃ σ, LockWalk prog (some (pc, 0)) st σ := by
  induction hs with
  | refl _ _ => exact fun hK => hK
  | @step pc nextPc target ws ws₁ ws₂ blk hblk hex _ ih =>
      intro hK st hview
      rw [← hview] at hex
      exact lockWalk_of_execBvBlockInstrs_one hblk blk.instrs 0 (fun k => by simp) st ws₁
        (some nextPc) hex (fun n hn st₁ hv => by cases hn; exact ih hK st₁ hv)

/-- **Every single-wave sequential `BvCfgExec` execution is realized by a lock-step `LockWalk`**
(the converse of `bvCfgExec_lockWalk_one`): a terminating sequential run of the CFG witnesses a
finite lock-step walk from `(0, 0)`. -/
theorem lockWalk_of_bvCfgExec_one {W : Nat} {prog : Cdna3Program}
    {st₀ : BvWorkgroupState 1 W} {wsF : BvWaveState W}
    (hex : BvCfgExec prog (waveView st₀ 0) wsF) :
    ∃ σ, LockWalk prog (some (0, 0)) st₀ σ := by
  obtain ⟨termPc, exitBlk, wsTerm, hsteps, hblk, hterm⟩ := hex
  refine lockWalk_of_bvCfgSteps_one hsteps ?_ st₀ rfl
  intro st hv
  rw [← hv] at hterm
  exact lockWalk_of_execBvBlockInstrs_one hblk exitBlk.instrs 0 (fun k => by simp) st wsF none
    hterm (fun _ h => by cases h)

end OpLean.Lang

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

-- ===========================================================================
-- 2. Generic Combinator and the `nonvac_of%` Statement Elaborator
-- ===========================================================================

/-- Existence of a run plus a universally quantified postcondition gives a run satisfying it. -/
theorem exists_and_of_forall {α : Sort _} {R Q : α → Prop} (hQ : ∀ s, R s → Q s)
    (hR : ∃ s, R s) : ∃ s, R s ∧ Q s := by
  obtain ⟨s, h⟩ := hR
  exact ⟨s, h, hQ s h⟩

open Lean Meta Elab Term in
/-- `nonvac_of% thm`: for a theorem `thm : ∀ xs, ∀ stF, InflightFtRun P S stF → Q` (`let`s and
definitions in the binder spine are unfolded), the proposition
`∀ xs, ∃ stF, InflightFtRun P S stF ∧ Q` over the *same* hypotheses `xs`. -/
elab "nonvac_of% " id:ident : term => do
  let n ← resolveGlobalConstNoOverload id
  let c ← getConstInfo n
  forallTelescopeReducing c.type fun xs bd => do
    let mut idx : Option Nat := none
    for i in [0:xs.size] do
      let t ← inferType xs[i]!
      if t.getAppFn.isConstOf ``OpLean.Lang.InflightFtRun then idx := some i
    let some i := idx | throwError "nonvac_of%: no `InflightFtRun` hypothesis in {n}"
    let hRunTy ← inferType xs[i]!
    let stF := hRunTy.appArg!
    let some j := xs.findIdx? (· == stF) |
      throwError "nonvac_of%: final state of the `InflightFtRun` hypothesis is not a binder"
    unless j + 1 == i do
      throwError "nonvac_of%: binders between the final state and the run hypothesis"
    let inner ← mkForallFVars (xs.extract (i + 1) xs.size) bd
    let conj ← mkAppM ``And #[hRunTy, inner]
    let ex ← mkAppM ``Exists #[← mkLambdaFVars #[stF] conj]
    mkForallFVars (xs.extract 0 j) ex

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 3. Single-Wave Run Existence on `vk.emitted`
-- ===========================================================================

/-- **Single-wave run existence on `vk.emitted`.** Any sequential `BvCfgExec` execution of
`vk.compiled` from the ABI initial wave state witnesses a complete
`InflightFtRun vk.emitted` from the padded hardware launch state. -/
theorem inflightFtRun_emitted_exists_one {W : Nat} (vk : VerifiedKernel)
    (hI : vk.kernel.inflightCheck 1 W = true)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    {wsF : BvWaveState W}
    (hex : BvCfgExec vk.compiled
      (abiInitBvWaveState W vk.compiled.abi hbm kernarg wgX wgY wgZ) wsF) :
    ∃ stF : BvWorkgroupState 1 W,
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad 1 W vk.compiled.abi hbm kernarg
          wgX wgY wgZ) stF := by
  rw [← abiInitBvWorkgroupState_waveView_zero (W := W) vk.compiled.abi hbm kernarg wgX wgY wgZ]
    at hex
  obtain ⟨σ, hW⟩ := lockWalk_of_bvCfgExec_one hex
  have F := GKernel.inflightCheck_sound hI
  exact ⟨_, vk.emitted_inflightFtRun_of_lockWalk F.nwPos F.wf hbm kernarg wgX wgY wgZ hW⟩

/-- `inflightFtRun_emitted_exists_one` from an `∃ wsF, BvCfgExec … ∧ P wsF` functional theorem. -/
theorem inflightFtRun_emitted_exists_one_of_ex {W : Nat} (vk : VerifiedKernel)
    (hI : vk.kernel.inflightCheck 1 W = true)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    {P : BvWaveState W → Prop}
    (hex : ∃ wsF : BvWaveState W, BvCfgExec vk.compiled
      (abiInitBvWaveState W vk.compiled.abi hbm kernarg wgX wgY wgZ) wsF ∧ P wsF) :
    ∃ stF : BvWorkgroupState 1 W,
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad 1 W vk.compiled.abi hbm kernarg
          wgX wgY wgZ) stF := by
  obtain ⟨_, hCfg, _⟩ := hex
  exact inflightFtRun_emitted_exists_one vk hI hbm kernarg wgX wgY wgZ hCfg

-- ===========================================================================
-- 4. Multi-Wave `LockTraceCert` Routes (H, MU + FA, S)
-- ===========================================================================

/-- **Run existence for `HKernel.inflightCheck` kernels (Class H).** Same hypotheses as
`lowerHKernel_emitted_inflightFt_of_check`. -/
theorem lowerHKernel_emitted_inflightFt_exists_of_check {hk : HKernel} {NW : Nat}
    (vk : VerifiedKernel) (hVk : vk.kernel = lowerHKernel hk)
    (hI : hk.inflightCheck NW = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (wgX wgY : Nat)
    (hBounds : HStoreBoundsOk NW hk.body.storeSites u32s wgX wgY)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgZ : Nat) {Q : HWgMatrixState NW → Prop}
    (hExecWP : HWgMatrixExecWP hk NW hk.body
      { hbm := hbmInit
        «lds» := fun _ => 0#32
        wgX := wgX
        wgY := wgY
        ptrs := ptrs
        u32s := u32s
        loopIters := fun _ => 0#32
        loopLims := collectPipelinedLoopLims hk.u32Params u32s hk.body (fun _ => 0#32)
        vregs := fun _ _ _ => 0#32 } Q) :
    ∃ stF : BvWorkgroupState NW 32,
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW 32 vk.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∃ hstF : HWgMatrixState NW, stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧ Q hstF := by
  have hGI : vk.kernel.inflightCheck NW 32 = true := by
    rw [hVk]; exact HKernel.inflightCheck_gkernel hI
  obtain ⟨hC, _, _, _⟩ := HKernel.inflightCheck_sound hI
  have hAbiEq : vk.compiled.abi = buildAbiConfig hk := by
    show vk.kernel.abi = buildAbiConfig hk; rw [hVk]; rfl
  have hCert : LockTraceCert vk.kernel
      (abiInitBvWorkgroupState NW 32 vk.compiled.abi hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ))
      (fun st => ∃ hstF : HWgMatrixState NW, st.hbm = hstF.hbm ∧ st.lds = hstF.lds ∧ Q hstF) := by
    rw [hVk, hAbiEq]
    exact lockTraceCert_of_asyncCheck (HKernel.cfgAsyncCheck_sound hC).1 ptrs u32s wgX wgY
      hBounds kernarg hka hbmInit wgZ hExecWP
  exact inflightFtRun_emitted_exists vk hGI hbmInit kernarg _ _ _ hCert

/-- **Run existence for `HKernel.cfgAsyncCheckG` kernels (Class MU + FA).** Same hypotheses as
`lowerHKernel_emitted_inflightFt_of_checkG`. -/
theorem lowerHKernel_emitted_inflightFt_exists_of_checkG {hk : HKernel} {NW : Nat}
    (vk : VerifiedKernel) (hVk : vk.kernel = lowerHKernel hk)
    (hC : hk.cfgAsyncCheckG NW = true)
    (hW : progInflightWf (compileKernel (lowerHKernel hk)) = true)
    (hG : wgpTailCheck (compileKernel (lowerHKernel hk)) = true)
    (hX : crossCheck (compileKernel (lowerHKernel hk)) = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (wgX wgY : Nat)
    (hBounds : HStoreBoundsOk NW hk.body.storeSites u32s wgX wgY)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgZ : Nat) {Q : HWgMatrixState NW → Prop}
    (hExecWP : HWgMatrixExecWP hk NW hk.body
      (HWgMatrixState.mk hbmInit (fun _ => 0#32) wgX wgY ptrs u32s (fun _ => 0#32)
        (collectPipelinedLoopLims hk.u32Params u32s hk.body (fun _ => 0#32))
        (fun _ _ _ => 0#32)) Q) :
    ∃ stF : BvWorkgroupState NW 32,
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW 32 vk.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∃ hstF : HWgMatrixState NW, stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧ Q hstF := by
  have hGI : vk.kernel.inflightCheck NW 32 = true := by
    rw [hVk]; exact HKernel.cfgAsyncCheckG_gkernelInflightCheck hC hW hG hX
  have hA : hk.asyncCheckG NW = true := by
    unfold HKernel.cfgAsyncCheckG at hC; simp only [Bool.and_eq_true] at hC; exact hC.1.1
  have hAbiEq : vk.compiled.abi = buildAbiConfig hk := by
    show vk.kernel.abi = buildAbiConfig hk; rw [hVk]; rfl
  have hCert : LockTraceCert vk.kernel
      (abiInitBvWorkgroupState NW 32 vk.compiled.abi hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ))
      (fun st => ∃ hstF : HWgMatrixState NW, st.hbm = hstF.hbm ∧ st.lds = hstF.lds ∧ Q hstF) := by
    rw [hVk, hAbiEq]
    exact lockTraceCert_of_asyncCheckG hA ptrs u32s wgX wgY hBounds kernarg hka hbmInit wgZ hExecWP
  exact inflightFtRun_emitted_exists vk hGI hbmInit kernarg _ _ _ hCert

/-- **Run existence for `HKernel.laneAsyncCheck` kernels (Class S).** Same hypotheses as
`lowerHKernel_scalar_emitted_inflightFt`. -/
theorem lowerHKernel_scalar_emitted_inflightFt_exists {hk : HKernel} {NW : Nat}
    (vk : VerifiedKernel) (hVk : vk.kernel = lowerHKernel hk)
    (hI : (lowerHKernel hk).inflightCheck NW 32 = true)
    (hC : hk.laneAsyncCheck NW = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * (NW * 32) + NW * 32) < 2 ^ 32)
    (hSep : LaneWindowsSeparated hk NW ptrs wgX)
    {Q : HWgState NW 32 → Prop}
    (hExec : HWgExec hk NW 32 0 hk.body
      ⟨hbmInit, fun _ => 0#32, wgX, ptrs, u32s, fun _ _ _ => 0#32⟩ Q) :
    ∃ stF : BvWorkgroupState NW 32,
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW 32 vk.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      ∃ hstF : HWgState NW 32, HWgMatchesBv hk NW 32 ptrs u32s hstF stF ∧ Q hstF := by
  have hIvk : vk.kernel.inflightCheck NW 32 = true := by rwa [hVk]
  have hAbi : vk.compiled.abi = buildAbiConfig hk := by
    simp [VerifiedKernel.compiled, compileKernel, hVk, lowerHKernel]
  have hL : LockTraceCert vk.kernel
      (abiInitBvWorkgroupState NW 32 vk.compiled.abi hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ))
      (fun bvF => ∃ hstF : HWgState NW 32, HWgMatchesBv hk NW 32 ptrs u32s hstF bvF ∧ Q hstF) := by
    rw [hVk, hAbi]
    exact lockTraceCert_of_wg hC ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep hExec
  exact inflightFtRun_emitted_exists vk hIvk hbmInit kernarg _ _ _ hL

end OpLean.High

namespace OpLean.High.Auto

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Suite

variable [OpLean.Lang.HwFp]

/-- **Run existence for symbolically evaluated Class S kernels** (same hypotheses as
`symWg_emitted_inflight_refines_hbm`, minus nothing). -/
theorem symWg_emitted_inflight_exists {NW : Nat} (hk : HKernel) (vk : VerifiedKernel)
    (hVk : vk.kernel = lowerHKernel hk)
    (hI : (lowerHKernel hk).inflightCheck NW 32 = true)
    (hC : hk.laneAsyncCheck NW = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * (NW * 32) + NW * 32) < 2 ^ 32)
    (hSep : LaneWindowsSeparated hk NW ptrs wgX)
    (aF : WState) (hSym : symStep true hk.body {} = some aF) :
    ∃ stF : BvWorkgroupState NW 32,
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW 32 vk.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF := by
  obtain ⟨stF, hRun, _⟩ :=
    lowerHKernel_scalar_emitted_inflightFt_exists
      (Q := fun st => StoresWg NW 32 (initEnv hbmInit ptrs u32s wgX) aF.outs st.hbm)
      vk hVk hI hC ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep
      (symStep_wg_sound NW 32 (initEnv hbmInit ptrs u32s wgX) hk hk.body {} aF hSym _ _
        (initAbsWg NW 32 hbmInit ptrs u32s wgX) (fun _ h => h.2.2.2.2))
  exact ⟨stF, hRun⟩

/-- `symWg_emitted_inflight_exists` from the `Option.map WState.outs` form used by
`symWg_emitted_inflight_refines_hbm_single`. -/
theorem symWg_emitted_inflight_exists_single {NW : Nat} (hk : HKernel) (vk : VerifiedKernel)
    (hVk : vk.kernel = lowerHKernel hk)
    (hI : (lowerHKernel hk).inflightCheck NW 32 = true)
    (hC : hk.laneAsyncCheck NW = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * (NW * 32) + NW * 32) < 2 ^ 32)
    (hSep : LaneWindowsSeparated hk NW ptrs wgX)
    {outs : List WOut} (hSym : (symStep true hk.body {}).map WState.outs = some outs) :
    ∃ stF : BvWorkgroupState NW 32,
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW 32 vk.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF := by
  rw [Option.map_eq_some_iff] at hSym
  obtain ⟨aF, hS, _⟩ := hSym
  exact symWg_emitted_inflight_exists hk vk hVk hI hC ptrs u32s kernarg hka hbmInit wgX wgY wgZ
    hBound hSep aF hS

end OpLean.High.Auto

namespace OpLean.Llm

open OpLean OpLean.Lang OpLean.AMDGPU OpLean.High

variable [OpLean.Lang.HwFp]

/-- **Run existence for LLM lane kernels** from `LaneKernel.FunctionalSpec` (same hypotheses as
`LaneKernel.EmittedInflightSpec`). -/
theorem LaneKernel.emitted_inflight_exists_of_functional {k : LaneKernel} {vk : VerifiedKernel}
    {s : LStmt} (hVk : vk.kernel = k.toGKernel)
    (hI : vk.kernel.inflightCheck 1 32 = true) (hF : k.FunctionalSpec s)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches k.shell ptrs u32s kernarg)
    (hbm : BitVec 64 → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    ∃ stF : BvWorkgroupState 1 32,
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad 1 32 vk.compiled.abi hbm kernarg
          wgX wgY wgZ) stF := by
  have hex : ∃ wsF : BvWaveState 32,
      BvCfgExec vk.compiled
        (abiInitBvWaveState 32 vk.compiled.abi hbm kernarg wgX wgY wgZ) wsF ∧
      wsF.hbm = s.den ⟨ptrs, u32s, wgX, wgY⟩ [] hbm := by
    unfold VerifiedKernel.compiled
    rw [hVk]
    exact hF ptrs u32s kernarg hka hbm wgX wgY wgZ
  exact inflightFtRun_emitted_exists_one_of_ex vk hI hbm kernarg wgX wgY wgZ hex

end OpLean.Llm
