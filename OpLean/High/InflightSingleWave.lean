/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.InflightEmitCore
public import OpLean.High.InflightGenericChecks
public import OpLean.High.Auto.Reproofs.WordExamples
public import OpLean.High.Auto.Reproofs.WordSuiteNormReduce
public import OpLean.High.Auto.Reproofs.WordSuiteTailCond
public import OpLean.Llm.Verified
public import OpLean.Llm.Spec

/-!
# Emitted-Binary In-Flight Soundness for All Single-Wave & LLM Kernels (`OpLean.High.InflightSingleWave`)

Proves the generic single-wave (`NW = 1`, arbitrary wave width `W`) bridge from sequential
`BvCfgExec` functional refinement directly to free-running asynchronous in-flight execution
`InflightFtRun vk.emitted` on the emitted ELF64 `.co` program from the padded hardware launch state
`abiLaunchBvWorkgroupState vk.emitted.userSgprPad`, and instantiates it across **24** verified
single-wave RDNA3 kernels:

1. **Generic 1-Wave Bridge (`bvCfgExec_lockWalk_one`, `walkCert_of_bvCfgExec`,
   `inflightFt_emitted_one_of_bvCfgExec_vk`, `inflightFt_emitted_one_hbm_of_bvCfgExec_vk`)**:
   With `NW = 1`, every `LockWalk` of a CFG from `(0, 0)` deterministic-matches any `BvCfgExec`
   execution (`waveView (MProg.lockRun (σ.map cfgItem) st₀) 0 = wsF`), avoiding `GTrace` so
   predicated tail splits (`GStmt.predSplit`), scalar conditionals, runtime-trip loops, low-level
   `GKernel`s, and LLM `LaneKernel`s are all covered uniformly without re-proving functional specs.
2. **All 12 Class W High-Level RDNA3 Kernels** (`double_buf_wmma_gemm`, `predicated_tail_reduce`,
   `dual_path_reduce`, `exp_sum_norm32`, 4 `tail_*`, 4 `cond_*`), each with full HBM frame
   preservation outside written addresses.
3. **All 4 Class LW Low-Level RDNA3 Kernels** (`all_reduce_rdna3`, `swizzled_transpose_rdna3`,
   `wmma_gemm_rdna3`, `tiled_wmma_gemm_rdna3`), each with full HBM frame preservation.
4. **All 8 LLM Inference Lane Kernels** (`pack_bf16`, `swiglu_bf16`, `rope_bf16`,
   `res_rmsnorm_bf16_c{2,10}`, `causal_softmax_bf16_c{2,4,8}`): `_gInflightCheck` certificates,
   `*_emitted_inflight_functional` theorems, and `packBf16_emitted_inflight_spec`.
-/

@[expose] public section

namespace OpLean.Lang

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Generic 1-Wave Bridge: `BvCfgExec` → `LockWalk` (`NW = 1`, any `W`)
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
private theorem finRange_one : List.finRange 1 = [(0 : Fin 1)] := by decide

omit [OpLean.Lang.HwFp] in
private theorem lockRun_cons_item {NW W : Nat} (x : MItem W) (xs : MProg W)
    (st : BvWorkgroupState NW W) :
    MProg.lockRun (x :: xs) st = MProg.lockRun xs (MProg.lockRun [x] st) := by
  cases x <;> rfl

theorem waveView_lockRun_cfgItem_one {W : Nat} (ins : Cdna3Instr)
    (st : BvWorkgroupState 1 W) :
    waveView (MProg.lockRun [cfgItem (W := W) ins] st) 0 =
      execBvInstr ins (waveView st 0) := by
  by_cases hb : ins = .sBarrier
  · subst hb; rfl
  · have hci : cfgItem (W := W) ins = .op (instrOp ins) := by
      cases ins <;> first | rfl | exact absurd rfl hb
    have hlr : MProg.lockRun [cfgItem (W := W) ins] st =
        applyWaveResult st 0 (execBvInstr ins (waveView st 0)) := by
      simp only [hci, MProg.lockRun, MProg.toProg, List.map_cons, List.map_nil, MItem.toProgOp,
        lockstepFrom, finRange_one, applyWaves, WaveOp.lift, instrOp]
    rw [hlr]
    have hk : (execBvInstr ins (waveView st 0)).kernarg = st.kernarg :=
      (instrOp_local (W := W) ins).kernarg (waveView st 0)
    cases hws : execBvInstr ins (waveView st 0)
    simp only [hws] at hk
    subst hk
    rfl

omit [OpLean.Lang.HwFp] in
theorem abiInitBvWorkgroupState_waveView_zero {W : Nat} (abiCfg : GAbiConfig)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    waveView (abiInitBvWorkgroupState 1 W abiCfg hbm kernarg wgX wgY wgZ) 0 =
      abiInitBvWaveState W abiCfg hbm kernarg wgX wgY wgZ := by
  have hz : ∀ l : Fin W, (0 : Fin 1).val * W + l.val = l.val := fun l => by
    show 0 * W + l.val = l.val; omega
  simp only [waveView, abiInitBvWorkgroupState, hz]
  rfl

private theorem execBvBlockInstrs_lockWalk_one {W : Nat} {prog : Cdna3Program}
    {pc : Nat} {blk : Cdna3Block} (hblk : prog.blocks[pc]? = some blk) :
    ∀ (l : List Cdna3Instr) (idx : Nat),
      (∀ k, blk.instrs[idx + k]? = l[k]?) →
      ∀ (st : BvWorkgroupState 1 W) (σ : List Cdna3Instr)
        (ws₁ : BvWaveState W) (res : Option Nat),
        execBvBlockInstrs l (waveView st 0) = (ws₁, res) →
        LockWalk prog (some (pc, idx)) st σ →
        match res with
        | none => waveView (MProg.lockRun (σ.map (cfgItem (W := W))) st) 0 = ws₁
        | some nextPc =>
            ∃ st₁ σ₁,
              MProg.lockRun (σ.map (cfgItem (W := W))) st =
                MProg.lockRun (σ₁.map (cfgItem (W := W))) st₁ ∧
              waveView st₁ 0 = ws₁ ∧
              LockWalk prog (some (nextPc, 0)) st₁ σ₁
  | [], idx, hmatch, st, σ, ws₁, res, hex, hw => by
      simp only [execBvBlockInstrs, Prod.mk.injEq] at hex
      rcases hex with ⟨rfl, rfl⟩
      have hnone : cfgInstrAt prog (pc, idx) = none := by
        simp only [cfgInstrAt, hblk]
        simpa using hmatch 0
      cases hw with
      | fallOff _ _ _ => rfl
      | step _ _ _ _ hins _ _ => rw [hnone] at hins; cases hins
  | ins :: rest, idx, hmatch, st, σ, ws₁, res, hex, hw => by
      have hins_at : cfgInstrAt prog (pc, idx) = some ins := by
        simp only [cfgInstrAt, hblk]
        simpa using hmatch 0
      have hmatch' : ∀ k, blk.instrs[idx + 1 + k]? = rest[k]? := by
        intro k
        have h1 := hmatch (k + 1)
        rw [show idx + (k + 1) = idx + 1 + k by omega] at h1
        simpa using h1
      cases hw with
      | fallOff _ _ hnone => rw [hins_at] at hnone; cases hnone
      | step _ ins' b _ hins hb hw' =>
          rw [hins_at] at hins; cases hins
          rename_i σ'
          let st' := MProg.lockRun [cfgItem (W := W) ins] st
          have hlr_step :
              MProg.lockRun ((ins :: σ').map (cfgItem (W := W))) st =
                MProg.lockRun (σ'.map (cfgItem (W := W))) st' := by
            rw [List.map_cons, lockRun_cons_item]
          have hwv' : waveView st' 0 = execBvInstr ins (waveView st 0) :=
            waveView_lockRun_cfgItem_one ins st
          have hb_eq : b = (execBvInstr ins (waveView st 0)).scc := by
            have hb0 := hb 0
            have hscc : (st'.waves 0).scc = (waveView st' 0).scc := rfl
            rw [← hb0, hscc, hwv']
          subst hb_eq
          cases ins with
          | sEndpgm =>
              simp only [execBvBlockInstrs, Prod.mk.injEq] at hex
              rcases hex with ⟨rfl, rfl⟩
              simp only [cfgSucc] at hw'
              cases hw'
              rw [hlr_step]
              change waveView st' 0 = waveView st 0
              simpa [execBvInstr] using hwv'
          | sBranch tgt =>
              simp only [execBvBlockInstrs, Prod.mk.injEq] at hex
              rcases hex with ⟨rfl, rfl⟩
              simp only [cfgSucc] at hw'
              exact ⟨st', σ', hlr_step, by simpa [execBvInstr] using hwv', hw'⟩
          | sCbranchScc1 tgt =>
              simp only [execBvBlockInstrs] at hex
              have hscc_id : (execBvInstr (.sCbranchScc1 tgt) (waveView st 0)).scc =
                  (waveView st 0).scc := rfl
              rw [hscc_id] at hw'
              cases hc : (waveView st 0).scc
              · simp only [hc, Bool.false_eq_true, ↓reduceIte] at hex
                simp only [cfgSucc, hc, Bool.false_eq_true, ↓reduceIte] at hw'
                have hwv_eq : waveView st' 0 = waveView st 0 := by
                  simpa [execBvInstr] using hwv'
                rw [← hwv_eq] at hex
                have ih := execBvBlockInstrs_lockWalk_one hblk rest (idx + 1) hmatch'
                  st' σ' ws₁ res hex hw'
                cases res with
                | none => rw [hlr_step]; exact ih
                | some nextPc =>
                    obtain ⟨st₁, σ₁, h1, h2, h3⟩ := ih
                    exact ⟨st₁, σ₁, hlr_step.trans h1, h2, h3⟩
              · simp only [hc, ↓reduceIte, Prod.mk.injEq] at hex
                rcases hex with ⟨rfl, rfl⟩
                simp only [cfgSucc, hc, ↓reduceIte] at hw'
                exact ⟨st', σ', hlr_step, by simpa [execBvInstr] using hwv', hw'⟩
          | sCbranchScc0 tgt =>
              simp only [execBvBlockInstrs] at hex
              have hscc_id : (execBvInstr (.sCbranchScc0 tgt) (waveView st 0)).scc =
                  (waveView st 0).scc := rfl
              rw [hscc_id] at hw'
              cases hc : (waveView st 0).scc
              · simp only [hc, Bool.not_false, ↓reduceIte, Prod.mk.injEq] at hex
                rcases hex with ⟨rfl, rfl⟩
                simp only [cfgSucc, hc, Bool.not_false, ↓reduceIte] at hw'
                exact ⟨st', σ', hlr_step, by simpa [execBvInstr] using hwv', hw'⟩
              · simp only [hc, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hex
                simp only [cfgSucc, hc, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hw'
                have hwv_eq : waveView st' 0 = waveView st 0 := by
                  simpa [execBvInstr] using hwv'
                rw [← hwv_eq] at hex
                have ih := execBvBlockInstrs_lockWalk_one hblk rest (idx + 1) hmatch'
                  st' σ' ws₁ res hex hw'
                cases res with
                | none => rw [hlr_step]; exact ih
                | some nextPc =>
                    obtain ⟨st₁, σ₁, h1, h2, h3⟩ := ih
                    exact ⟨st₁, σ₁, hlr_step.trans h1, h2, h3⟩
          | _ =>
              have hstep_rest :
                  execBvBlockInstrs rest (waveView st' 0) = (ws₁, res) := by
                rw [hwv']; exact hex
              have hw_next : LockWalk prog (some (pc, idx + 1)) st' σ' := hw'
              have ih := execBvBlockInstrs_lockWalk_one hblk rest (idx + 1) hmatch'
                st' σ' ws₁ res hstep_rest hw_next
              cases res with
              | none => rw [hlr_step]; exact ih
              | some nextPc =>
                  obtain ⟨st₁, σ₁, h1, h2, h3⟩ := ih
                  exact ⟨st₁, σ₁, hlr_step.trans h1, h2, h3⟩

private theorem bvCfgSteps_lockWalk_one {W : Nat} {prog : Cdna3Program}
    {pc termPc : Nat} {ws₀ wsTerm : BvWaveState W}
    (hs : BvCfgSteps prog pc ws₀ termPc wsTerm) :
    ∀ (st : BvWorkgroupState 1 W) (σ : List Cdna3Instr),
      waveView st 0 = ws₀ →
      LockWalk prog (some (pc, 0)) st σ →
      ∃ stTerm σTerm,
        MProg.lockRun (σ.map (cfgItem (W := W))) st =
          MProg.lockRun (σTerm.map (cfgItem (W := W))) stTerm ∧
        waveView stTerm 0 = wsTerm ∧
        LockWalk prog (some (termPc, 0)) stTerm σTerm := by
  induction hs with
  | refl _ _ =>
      intro st σ hview hw
      exact ⟨st, σ, rfl, hview, hw⟩
  | @step pc nextPc target ws ws₁ ws₂ blk hblk hex _ ih =>
      intro st σ hview hw
      rw [← hview] at hex
      obtain ⟨st₁, σ₁, hlr, hview₁, hw₁⟩ :=
        execBvBlockInstrs_lockWalk_one hblk blk.instrs 0
          (fun k => by simp) st σ ws₁ (some nextPc) hex hw
      obtain ⟨stTerm, σTerm, hlr₂, hview₂, hw₂⟩ := ih st₁ σ₁ hview₁ hw₁
      exact ⟨stTerm, σTerm, hlr.trans hlr₂, hview₂, hw₂⟩

/-- **Deterministic agreement of `BvCfgExec` and 1-wave `LockWalk`.** For a single wave of any
width `W`, if `BvCfgExec prog (waveView st₀ 0) wsF` holds, then every `LockWalk` of `prog` from
`(0, 0)` and `st₀` finishes with `waveView (MProg.lockRun (σ.map cfgItem) st₀) 0 = wsF`. -/
theorem bvCfgExec_lockWalk_one {W : Nat} {prog : Cdna3Program}
    {st₀ : BvWorkgroupState 1 W} {wsF : BvWaveState W} {σ : List Cdna3Instr}
    (hex : BvCfgExec prog (waveView st₀ 0) wsF)
    (hw : LockWalk prog (some (0, 0)) st₀ σ) :
    waveView (MProg.lockRun (σ.map (cfgItem (W := W))) st₀) 0 = wsF := by
  obtain ⟨termPc, exitBlk, wsTerm, hsteps, hblk, hterm⟩ := hex
  obtain ⟨stTerm, σTerm, hlr, hviewTerm, hwTerm⟩ :=
    bvCfgSteps_lockWalk_one hsteps st₀ σ rfl hw
  rw [← hviewTerm] at hterm
  have hEnd := execBvBlockInstrs_lockWalk_one hblk exitBlk.instrs 0
    (fun k => by simp) stTerm σTerm wsF none hterm hwTerm
  rw [hlr]
  exact hEnd

end OpLean.Lang

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU
open OpLean.High.Examples
open OpLean.High.Suite

-- ===========================================================================
-- 2. Single-Wave `WalkCert` and `vk.emitted` In-Flight Adapters
-- ===========================================================================


variable [OpLean.Lang.HwFp]

/-- Any single-wave `BvCfgExec` proof yields a `WalkCert` of the same program. -/
theorem walkCert_of_bvCfgExec {W : Nat} {prog : Cdna3Program}
    {st₀ : BvWorkgroupState 1 W} {wsF : BvWaveState W}
    (hex : BvCfgExec prog (waveView st₀ 0) wsF) :
    WalkCert prog st₀ (fun stF => waveView stF 0 = wsF) :=
  walkCert_one fun _ hw => bvCfgExec_lockWalk_one hex hw

/-- Single-wave `BvCfgExec` → `InflightFtRun vk.compiledOptimized` for any `VerifiedKernel`. -/
theorem inflightFt_one_of_bvCfgExec_vk {W : Nat} (vk : VerifiedKernel)
    (hI : vk.kernel.inflightCheck 1 W = true)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    {wsF : BvWaveState W}
    (hex : BvCfgExec vk.compiled
      (abiInitBvWaveState W vk.compiled.abi hbm kernarg wgX wgY wgZ) wsF) :
    ∀ stF : BvWorkgroupState 1 W,
      InflightFtRun vk.compiledOptimized
        (abiInitBvWorkgroupState 1 W vk.compiled.abi hbm kernarg wgX wgY wgZ) stF →
      waveView stF 0 = wsF := by
  rw [← abiInitBvWorkgroupState_waveView_zero (W := W) vk.compiled.abi hbm kernarg wgX wgY wgZ] at hex
  exact inflightFt_of_walkCert_vk vk hI (ctrlUniform_abiInit _ _ _ _ _ _ _ _)
    (walkCert_of_bvCfgExec hex)

/-- **Single-wave `BvCfgExec` → `InflightFtRun vk.emitted` (full wave state).** -/
theorem inflightFt_emitted_one_of_bvCfgExec_vk {W : Nat} (vk : VerifiedKernel)
    (hI : vk.kernel.inflightCheck 1 W = true)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    {wsF : BvWaveState W}
    (hex : BvCfgExec vk.compiled
      (abiInitBvWaveState W vk.compiled.abi hbm kernarg wgX wgY wgZ) wsF) :
    ∀ stF : BvWorkgroupState 1 W,
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad 1 W vk.compiled.abi hbm kernarg wgX wgY wgZ)
        stF →
      waveView stF 0 = wsF :=
  fun stF hRun =>
    inflightFt_one_of_bvCfgExec_vk vk hI hbm kernarg wgX wgY wgZ hex stF
      (vk.emitted_inflightFtRun hRun)

/-- **Single-wave `BvCfgExec` → `InflightFtRun vk.emitted` (first-order HBM equality).** -/
theorem inflightFt_emitted_one_hbm_eq_vk {W : Nat} (vk : VerifiedKernel)
    (hI : vk.kernel.inflightCheck 1 W = true)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    {wsF : BvWaveState W}
    (hex : BvCfgExec vk.compiled
      (abiInitBvWaveState W vk.compiled.abi hbm kernarg wgX wgY wgZ) wsF)
    {stF : BvWorkgroupState 1 W}
    (hRun : InflightFtRun vk.emitted
      (abiLaunchBvWorkgroupState vk.emitted.userSgprPad 1 W vk.compiled.abi hbm kernarg wgX wgY wgZ)
      stF) :
    stF.hbm = wsF.hbm :=
  congrArg BvWaveState.hbm
    (inflightFt_emitted_one_of_bvCfgExec_vk vk hI hbm kernarg wgX wgY wgZ hex stF hRun)

/-- **Single-wave `BvCfgExec` → `InflightFtRun vk.emitted` (HBM postcondition adapter).**
Directly lifts any `∃ wsF, BvCfgExec vk.compiled (abiInitBvWaveState …) wsF ∧ P wsF.hbm`
functional theorem to `∀ stF, InflightFtRun vk.emitted (abiLaunchBvWorkgroupState …) stF → P stF.hbm`. -/
theorem inflightFt_emitted_one_hbm_of_bvCfgExec_vk {W : Nat} (vk : VerifiedKernel)
    (hI : vk.kernel.inflightCheck 1 W = true)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    (P : (BitVec 64 → BitVec 32) → Prop)
    (hex : ∃ wsF : BvWaveState W,
      BvCfgExec vk.compiled
        (abiInitBvWaveState W vk.compiled.abi hbm kernarg wgX wgY wgZ) wsF ∧
      P wsF.hbm) :
    ∀ stF : BvWorkgroupState 1 W,
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad 1 W vk.compiled.abi hbm kernarg wgX wgY wgZ)
        stF →
      P stF.hbm := by
  intro stF hRun
  obtain ⟨wsF, hCfg, hP⟩ := hex
  rwa [inflightFt_emitted_one_hbm_eq_vk vk hI hbm kernarg wgX wgY wgZ hCfg hRun]

-- ===========================================================================
-- 3. Class W: All 12 High-Level Single-Wave RDNA3 Kernels (`vk.emitted`)
-- ===========================================================================

/-- 1/12 Class W: `double_buf_wmma_gemm_rdna3` (`vk.emitted`, in-flight + HBM frame). -/
theorem doubleBufWmmaGemmRdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches doubleBufWmmaGemmRdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (Amat BmatT : Nat → Nat → Nat)
    (hA_lt : ∀ r k, r < 16 → k < 16 * (2 * (u32s 2).toNat + 1) → Amat (16 * wgY + r) k < 256)
    (hB_lt : ∀ c k, c < 16 → k < 16 * (2 * (u32s 2).toNat + 1) → BmatT (16 * wgX + c) k < 256)
    (hInitA : ∀ r j, r < 16 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((16 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (natToBf16Bits (Amat (16 * wgY + r) (2 * j)))
                     (natToBf16Bits (Amat (16 * wgY + r) (2 * j + 1))))
    (hInitB : ∀ c j, c < 16 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((16 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (natToBf16Bits (BmatT (16 * wgX + c) (2 * j)))
                     (natToBf16Bits (BmatT (16 * wgX + c) (2 * j + 1))))
    (hTotLt : ∀ r c, r < 16 → c < 16 →
      (∑ k : Fin (16 * (2 * (u32s 2).toNat + 1)),
        Amat (16 * wgY + r) k.val * BmatT (16 * wgX + c) k.val) < 2 ^ 24)
    (hBoundA : 2 * ((16 * wgY + 16) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((16 * wgX + 16) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hN16 : 16 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((16 * wgY + 16) * (u32s 1).toNat + (16 * wgX + 16)) < 2 ^ 32)
    (hW : WmmaIntExact HwFp.wmmaDot) :
    ∀ stF : BvWorkgroupState 1 32,
      InflightFtRun doubleBufWmmaGemmRdna3Verified.emitted
        (abiLaunchBvWorkgroupState doubleBufWmmaGemmRdna3Verified.emitted.userSgprPad 1 32
          doubleBufWmmaGemmRdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ r c : Nat, r < 16 → c < 16 →
        stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((16 * wgY + r) * (u32s 1).toNat + (16 * wgX + c)))) =
          natToF32Bits
            (∑ k : Fin (16 * (2 * (u32s 2).toNat + 1)),
              Amat (16 * wgY + r) k.val * BmatT (16 * wgX + c) k.val)) ∧
      (∀ a : BitVec 64,
        (∀ r c : Nat, r < 16 → c < 16 →
          ptrs 2 + BitVec.ofNat 64 (4 * ((16 * wgY + r) * (u32s 1).toNat + (16 * wgX + c))) ≠ a) →
        stF.hbm a = hbmInit a) := by
  intro stF hRun
  obtain ⟨wsF, hCfg, hPost⟩ :=
    doubleBufWmmaGemmRdna3_bv_refines_hbm ptrs u32s kernarg hka hbmInit wgX wgY wgZ
      Amat BmatT hA_lt hB_lt hInitA hInitB hTotLt hBoundA hBoundB hN16 hBoundC
  rwa [inflightFt_emitted_one_hbm_eq_vk doubleBufWmmaGemmRdna3Verified
    doubleBufWmmaGemmRdna3_gInflightCheck hbmInit kernarg
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) hCfg hRun]

/-- 2/12 Class W: `predicated_tail_reduce_rdna3` (`vk.emitted`, in-flight + HBM frame). -/
theorem predicatedTailReduceRdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches predicatedTailReduceRdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (valNat : Nat → Nat)
    (hInitX : ∀ l : Fin 32, wgX * 32 + l.val < (u32s 0).toNat →
      hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val) = BitVec.ofNat 32 (valNat l.val))
    (hBound : 4 * (wgX * 32 + 32) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 1 32,
      InflightFtRun predicatedTailReduceRdna3Verified.emitted
        (abiLaunchBvWorkgroupState predicatedTailReduceRdna3Verified.emitted.userSgprPad 1 32
          predicatedTailReduceRdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ l : Fin 32, wgX * 32 + l.val < (u32s 0).toNat →
        stF.hbm (hElemAddr64 (ptrs 1) wgX 32 0 l.val) =
          BitVec.ofNat 32 ((List.range 32).foldl
            (fun s k => s + if wgX * 32 + k < (u32s 0).toNat then valNat k else 0) 0)) ∧
      (∀ a : BitVec 64,
        (∀ l : Fin 32, wgX * 32 + l.val < (u32s 0).toNat →
          a ≠ hElemAddr64 (ptrs 1) wgX 32 0 l.val) →
        stF.hbm a = hbmInit a) := by
  intro stF hRun
  obtain ⟨wsF, hCfg, hPost⟩ :=
    predicatedTailReduceRdna3_auto ptrs u32s kernarg hka hbmInit wgX wgY wgZ valNat hInitX hBound
  rwa [inflightFt_emitted_one_hbm_eq_vk predicatedTailReduceRdna3Verified
    predicatedTailReduceRdna3_gInflightCheck hbmInit kernarg
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) hCfg hRun]

/-- 3/12 Class W: `dual_path_reduce_rdna3` (`vk.emitted`, in-flight + HBM frame). -/
theorem dualPathReduceRdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches dualPathReduceRdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 32 + 32) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 1 32,
      InflightFtRun dualPathReduceRdna3Verified.emitted
        (abiLaunchBvWorkgroupState dualPathReduceRdna3Verified.emitted.userSgprPad 1 32
          dualPathReduceRdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 2) wgX 32 0 l.val) =
          let laneVal := fun j =>
            let xj := hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 j)
            let yj := hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 j)
            if u32s 0 ≠ 0#32 then (xj + yj).toNat else (xj ^^^ yj).toNat
          BitVec.ofNat 32 ((List.range 32).foldl (fun s j => s + laneVal j) 0)) ∧
      (∀ a : BitVec 64,
        (∀ l : Fin 32, a ≠ hElemAddr64 (ptrs 2) wgX 32 0 l.val) →
        stF.hbm a = hbmInit a) := by
  intro stF hRun
  obtain ⟨wsF, hCfg, hPost⟩ :=
    dualPathReduceRdna3_auto ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound
  rwa [inflightFt_emitted_one_hbm_eq_vk dualPathReduceRdna3Verified
    dualPathReduceRdna3_gInflightCheck hbmInit kernarg
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) hCfg hRun]

/-- 4/12 Class W: `exp_sum_norm32_fp32_rdna3` (`vk.emitted`, in-flight + HBM frame). -/
theorem expSumNorm32Fp32Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches expSumNorm32Fp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 32 + 32) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 1 32,
      InflightFtRun expSumNorm32Fp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState expSumNorm32Fp32Rdna3Verified.emitted.userSgprPad 1 32
          expSumNorm32Fp32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ l : Fin 32,
        let eVal := fun j =>
          evalHMapWord .exp (f32Sub (hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 j))
                                    (hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 j))) 0#32 0#32
        stF.hbm (hElemAddr64 (ptrs 2) wgX 32 0 l.val) =
          f32Mul (eVal l.val) (evalHMapWord .frcp (butterflyTree .sum eVal 5 l.val) 0#32 0#32)) ∧
      (∀ a : BitVec 64,
        (∀ l : Fin 32, a ≠ hElemAddr64 (ptrs 2) wgX 32 0 l.val) →
        stF.hbm a = hbmInit a) := by
  intro stF hRun
  obtain ⟨wsF, hCfg, hPost⟩ :=
    expSumNorm32Fp32Rdna3_auto ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound
  rwa [inflightFt_emitted_one_hbm_eq_vk expSumNorm32Fp32Rdna3Verified
    expSumNorm32Fp32Rdna3_gInflightCheck hbmInit kernarg
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) hCfg hRun]

/-- 5/12 Class W: `tail_vec_add_u32_rdna3` (`vk.emitted`, in-flight + HBM frame). -/
theorem tailVecAddU32Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches tailVecAddU32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 32 + 32) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 1 32,
      InflightFtRun tailVecAddU32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState tailVecAddU32Rdna3Verified.emitted.userSgprPad 1 32
          tailVecAddU32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ l : Fin 32, wgX * 32 + l.val < (u32s 0).toNat →
        stF.hbm (hElemAddr64 (ptrs 2) wgX 32 0 l.val) =
          hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val) +
            hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 l.val)) ∧
      (∀ a : BitVec 64,
        (∀ l : Fin 32, wgX * 32 + l.val < (u32s 0).toNat →
          a ≠ hElemAddr64 (ptrs 2) wgX 32 0 l.val) →
        stF.hbm a = hbmInit a) := by
  intro stF hRun
  obtain ⟨wsF, hCfg, hPost⟩ :=
    tailVecAddU32Rdna3_auto ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound
  rwa [inflightFt_emitted_one_hbm_eq_vk tailVecAddU32Rdna3Verified
    tailVecAddU32Rdna3_gInflightCheck hbmInit kernarg
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) hCfg hRun]

/-- 6/12 Class W: `tail_fma_axpy_fp32_rdna3` (`vk.emitted`, in-flight + HBM frame). -/
theorem tailFmaAxpyFp32Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches tailFmaAxpyFp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 32 + 32) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 1 32,
      InflightFtRun tailFmaAxpyFp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState tailFmaAxpyFp32Rdna3Verified.emitted.userSgprPad 1 32
          tailFmaAxpyFp32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ l : Fin 32, wgX * 32 + l.val < (u32s 0).toNat →
        stF.hbm (hElemAddr64 (ptrs 3) wgX 32 0 l.val) =
          f32Fma (hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val))
                         (hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 l.val))
                 (hbmInit (hElemAddr64 (ptrs 2) wgX 32 0 l.val))) ∧
      (∀ a : BitVec 64,
        (∀ l : Fin 32, wgX * 32 + l.val < (u32s 0).toNat →
          a ≠ hElemAddr64 (ptrs 3) wgX 32 0 l.val) →
        stF.hbm a = hbmInit a) := by
  intro stF hRun
  obtain ⟨wsF, hCfg, hPost⟩ :=
    tailFmaAxpyFp32Rdna3_auto ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound
  rwa [inflightFt_emitted_one_hbm_eq_vk tailFmaAxpyFp32Rdna3Verified
    tailFmaAxpyFp32Rdna3_gInflightCheck hbmInit kernarg
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) hCfg hRun]

/-- 7/12 Class W: `tail_bias_relu_fp32_rdna3` (`vk.emitted`, in-flight + HBM frame). -/
theorem tailBiasReluFp32Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches tailBiasReluFp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 32 + 32) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 1 32,
      InflightFtRun tailBiasReluFp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState tailBiasReluFp32Rdna3Verified.emitted.userSgprPad 1 32
          tailBiasReluFp32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ l : Fin 32, wgX * 32 + l.val < (u32s 0).toNat →
        stF.hbm (hElemAddr64 (ptrs 3) wgX 32 0 l.val) =
          f32Max (f32Add (hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val))
                         (hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 l.val)))
                 (hbmInit (hElemAddr64 (ptrs 2) wgX 32 0 l.val))) ∧
      (∀ a : BitVec 64,
        (∀ l : Fin 32, wgX * 32 + l.val < (u32s 0).toNat →
          a ≠ hElemAddr64 (ptrs 3) wgX 32 0 l.val) →
        stF.hbm a = hbmInit a) := by
  intro stF hRun
  obtain ⟨wsF, hCfg, hPost⟩ :=
    tailBiasReluFp32Rdna3_auto ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound
  rwa [inflightFt_emitted_one_hbm_eq_vk tailBiasReluFp32Rdna3Verified
    tailBiasReluFp32Rdna3_gInflightCheck hbmInit kernarg
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) hCfg hRun]

/-- 8/12 Class W: `tail_dot_reduce_u32_rdna3` (`vk.emitted`, in-flight + HBM frame). -/
theorem tailDotReduceU32Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches tailDotReduceU32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 32 + 32) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 1 32,
      InflightFtRun tailDotReduceU32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState tailDotReduceU32Rdna3Verified.emitted.userSgprPad 1 32
          tailDotReduceU32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ l : Fin 32, wgX * 32 + l.val < (u32s 0).toNat →
        stF.hbm (hElemAddr64 (ptrs 2) wgX 32 0 l.val) =
          BitVec.ofNat 32 ((List.range 32).foldl
            (fun s k => s + if wgX * 32 + k < (u32s 0).toNat then
              (hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 k) *
               hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 k)).toNat else 0) 0)) ∧
      (∀ a : BitVec 64,
        (∀ l : Fin 32, wgX * 32 + l.val < (u32s 0).toNat →
          a ≠ hElemAddr64 (ptrs 2) wgX 32 0 l.val) →
        stF.hbm a = hbmInit a) := by
  intro stF hRun
  obtain ⟨wsF, hCfg, hPost⟩ :=
    tailDotReduceU32Rdna3_auto ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound
  rwa [inflightFt_emitted_one_hbm_eq_vk tailDotReduceU32Rdna3Verified
    tailDotReduceU32Rdna3_gInflightCheck hbmInit kernarg
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) hCfg hRun]

/-- 9/12 Class W: `cond_add_or_mul_u32_rdna3` (`vk.emitted`, in-flight + HBM frame). -/
theorem condAddOrMulU32Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches condAddOrMulU32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 32 + 32) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 1 32,
      InflightFtRun condAddOrMulU32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState condAddOrMulU32Rdna3Verified.emitted.userSgprPad 1 32
          condAddOrMulU32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 2) wgX 32 0 l.val) =
          (let x := hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val)
           let y := hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 l.val)
           if u32s 0 ≠ 0#32 then x + y else x * y)) ∧
      (∀ a : BitVec 64,
        (∀ l : Fin 32, a ≠ hElemAddr64 (ptrs 2) wgX 32 0 l.val) →
        stF.hbm a = hbmInit a) := by
  intro stF hRun
  obtain ⟨wsF, hCfg, hPost⟩ :=
    condAddOrMulU32Rdna3_auto ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound
  rwa [inflightFt_emitted_one_hbm_eq_vk condAddOrMulU32Rdna3Verified
    condAddOrMulU32Rdna3_gInflightCheck hbmInit kernarg
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) hCfg hRun]

/-- 10/12 Class W: `cond_fadd_or_fsub_fp32_rdna3` (`vk.emitted`, in-flight + HBM frame). -/
theorem condFaddOrFsubFp32Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches condFaddOrFsubFp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 32 + 32) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 1 32,
      InflightFtRun condFaddOrFsubFp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState condFaddOrFsubFp32Rdna3Verified.emitted.userSgprPad 1 32
          condFaddOrFsubFp32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 2) wgX 32 0 l.val) =
          (let x := hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val)
           let y := hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 l.val)
           if u32s 0 ≠ 0#32 then f32Add x y else f32Sub x y)) ∧
      (∀ a : BitVec 64,
        (∀ l : Fin 32, a ≠ hElemAddr64 (ptrs 2) wgX 32 0 l.val) →
        stF.hbm a = hbmInit a) := by
  intro stF hRun
  obtain ⟨wsF, hCfg, hPost⟩ :=
    condFaddOrFsubFp32Rdna3_auto ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound
  rwa [inflightFt_emitted_one_hbm_eq_vk condFaddOrFsubFp32Rdna3Verified
    condFaddOrFsubFp32Rdna3_gInflightCheck hbmInit kernarg
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) hCfg hRun]

/-- 11/12 Class W: `cond_fma_or_fmul_fp32_rdna3` (`vk.emitted`, in-flight + HBM frame). -/
theorem condFmaOrFmulFp32Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches condFmaOrFmulFp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 32 + 32) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 1 32,
      InflightFtRun condFmaOrFmulFp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState condFmaOrFmulFp32Rdna3Verified.emitted.userSgprPad 1 32
          condFmaOrFmulFp32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 3) wgX 32 0 l.val) =
          (let x := hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val)
           let w := hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 l.val)
           let b := hbmInit (hElemAddr64 (ptrs 2) wgX 32 0 l.val)
           if u32s 0 ≠ 0#32 then f32Fma x w b else f32Mul x w)) ∧
      (∀ a : BitVec 64,
        (∀ l : Fin 32, a ≠ hElemAddr64 (ptrs 3) wgX 32 0 l.val) →
        stF.hbm a = hbmInit a) := by
  intro stF hRun
  obtain ⟨wsF, hCfg, hPost⟩ :=
    condFmaOrFmulFp32Rdna3_auto ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound
  rwa [inflightFt_emitted_one_hbm_eq_vk condFmaOrFmulFp32Rdna3Verified
    condFmaOrFmulFp32Rdna3_gInflightCheck hbmInit kernarg
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) hCfg hRun]

/-- 12/12 Class W: `cond_relu_or_pass_fp32_rdna3` (`vk.emitted`, in-flight + HBM frame). -/
theorem condReluOrPassFp32Rdna3_emitted_inflight_refines_hbm
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches condReluOrPassFp32Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * 32 + 32) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 1 32,
      InflightFtRun condReluOrPassFp32Rdna3Verified.emitted
        (abiLaunchBvWorkgroupState condReluOrPassFp32Rdna3Verified.emitted.userSgprPad 1 32
          condReluOrPassFp32Rdna3Verified.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ l : Fin 32,
        stF.hbm (hElemAddr64 (ptrs 2) wgX 32 0 l.val) =
          (let x := hbmInit (hElemAddr64 (ptrs 0) wgX 32 0 l.val)
           let z := hbmInit (hElemAddr64 (ptrs 1) wgX 32 0 l.val)
           if u32s 0 ≠ 0#32 then f32Max x z else x)) ∧
      (∀ a : BitVec 64,
        (∀ l : Fin 32, a ≠ hElemAddr64 (ptrs 2) wgX 32 0 l.val) →
        stF.hbm a = hbmInit a) := by
  intro stF hRun
  obtain ⟨wsF, hCfg, hPost⟩ :=
    condReluOrPassFp32Rdna3_auto ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound
  rwa [inflightFt_emitted_one_hbm_eq_vk condReluOrPassFp32Rdna3Verified
    condReluOrPassFp32Rdna3_gInflightCheck hbmInit kernarg
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) hCfg hRun]

-- ===========================================================================
-- 4. Class LW: All 4 Low-Level Single-Wave RDNA3 Kernels (`vk.emitted`)
-- ===========================================================================

/-- 1/4 Class LW: `OpLean.Examples.AllReduceRdna3.verified.emitted` (in-flight + HBM frame). -/
theorem allReduceRdna3_emitted_inflight_refines_hbm
    (xPtr yPtr scalePtr outPtr : BitVec 64) (mode n : BitVec 32)
    (wgX wgY wgZ : Nat) (hwg : wgX < 2 ^ 25)
    (hbmInit : BitVec 64 → BitVec 32) :
    ∀ stF : BvWorkgroupState 1 32,
      InflightFtRun OpLean.Examples.AllReduceRdna3.verified.emitted
        (abiLaunchBvWorkgroupState OpLean.Examples.AllReduceRdna3.verified.emitted.userSgprPad 1 32
          OpLean.Examples.AllReduceRdna3.verified.compiled.abi hbmInit
          (OpLean.Examples.AllReduceRdna3.mkKernarg xPtr yPtr scalePtr outPtr mode n)
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      (∀ l : Fin 32,
        let xa := hbmInit (OpLean.Examples.AllReduceRdna3.laneByteAddr xPtr wgX l)
        let ya := hbmInit (OpLean.Examples.AllReduceRdna3.laneByteAddr yPtr wgX l)
        let sa := hbmInit (OpLean.Examples.AllReduceRdna3.laneByteAddr scalePtr wgX l)
        stF.hbm (OpLean.Examples.AllReduceRdna3.laneByteAddr outPtr wgX l) =
          if mode = 0#32 then xa + ya else (xa + ya) * sa) ∧
      (∀ memAddr : BitVec 64,
        (∀ l : Fin 32, memAddr ≠ OpLean.Examples.AllReduceRdna3.laneByteAddr outPtr wgX l) →
        stF.hbm memAddr = hbmInit memAddr) := by
  intro stF hRun
  obtain ⟨wsF, hCfg, hPost⟩ :=
    OpLean.Examples.AllReduceRdna3.allReduce_rdna3_bv_refines_hbm xPtr yPtr scalePtr outPtr
      mode n wgX wgY wgZ hwg hbmInit
  rwa [inflightFt_emitted_one_hbm_eq_vk OpLean.Examples.AllReduceRdna3.verified
    allReduceRdna3_gInflightCheck hbmInit
    (OpLean.Examples.AllReduceRdna3.mkKernarg xPtr yPtr scalePtr outPtr mode n)
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) hCfg hRun]

/-- 2/4 Class LW: `OpLean.Examples.SwizzledTransposeRdna3.verified.emitted` (in-flight + HBM frame). -/
theorem swizzledTransposeRdna3_emitted_inflight_refines_hbm
    (bm bn ti tj : Nat) (inPtr outPtr : BitVec 64) (wgZ : BitVec 32)
    (hbm_pos : 0 < bm) (hbn_pos : 0 < bn)
    (hti : ti < bm) (htj : tj < bn) (hdim : bm * bn < 2 ^ 20)
    (hbmInit : BitVec 64 → BitVec 32) :
    let ka := OpLean.Examples.SwizzledTransposeRdna3.mkKernarg inPtr outPtr
      (BitVec.ofNat 32 (32 * bm)) (BitVec.ofNat 32 (32 * bn))
    ∀ stF : BvWorkgroupState 1 32,
      InflightFtRun OpLean.Examples.SwizzledTransposeRdna3.verified.emitted
        (abiLaunchBvWorkgroupState
          OpLean.Examples.SwizzledTransposeRdna3.verified.emitted.userSgprPad 1 32
          OpLean.Examples.SwizzledTransposeRdna3.verified.compiled.abi hbmInit ka
          (BitVec.ofNat 32 tj) (BitVec.ofNat 32 ti) wgZ) stF →
      (∀ r c : Fin 32,
        stF.hbm (OpLean.Examples.SwizzledTransposeRdna3.outCellAddr64 outPtr bm ti tj r.val c.val) =
          hbmInit (OpLean.Examples.SwizzledTransposeRdna3.inCellAddr64 inPtr bn ti tj c.val r.val)) ∧
      (∀ a : BitVec 64,
        ¬ OpLean.Examples.SwizzledTransposeRdna3.tileOutAddrs64 bm outPtr ti tj a →
        stF.hbm a = hbmInit a) := by
  intro ka stF hRun
  obtain ⟨wsF, hCfg, hPost⟩ :=
    (OpLean.Examples.SwizzledTransposeRdna3.swizzledTranspose_rdna3_bv_refines_hbm
      bm bn ti tj inPtr outPtr wgZ hbm_pos hbn_pos hti htj hdim hbmInit).1
  rwa [inflightFt_emitted_one_hbm_eq_vk OpLean.Examples.SwizzledTransposeRdna3.verified
    swizzledTransposeRdna3_gInflightCheck hbmInit ka
    (BitVec.ofNat 32 tj) (BitVec.ofNat 32 ti) wgZ hCfg hRun]

/-- 3/4 Class LW: `OpLean.Examples.WmmaGemmRdna3.verified.emitted` (in-flight + HBM frame). -/
theorem wmmaGemmRdna3_emitted_inflight_refines_hbm
    (aPtr bPtr dPtr : BitVec 64) (wgX wgY wgZ : BitVec 32)
    (A B : Fin 16 → Fin 16 → Nat)
    (hA_val : ∀ r k : Fin 16, A r k < 256)
    (hB_val : ∀ k c : Fin 16, B k c < 256)
    (hAcc : ∀ r c : Fin 16, (List.finRange 16).foldl (fun s k => s + A r k * B k c) 0 < 2 ^ 24)
    (hbmInit : BitVec 64 → BitVec 32)
    (hA_mem : ∀ (r : Fin 16) (p : Fin 8),
      hbmInit (aPtr + BitVec.ofNat 64 (32 * r.val + 4 * p.val)) =
        packBf16Pair
          (natToBf16Bits (A r ⟨2 * p.val, by omega⟩))
          (natToBf16Bits (A r ⟨2 * p.val + 1, by omega⟩)))
    (hB_mem : ∀ (c : Fin 16) (p : Fin 8),
      hbmInit (bPtr + BitVec.ofNat 64 (32 * c.val + 4 * p.val)) =
        packBf16Pair
          (natToBf16Bits (B ⟨2 * p.val, by omega⟩ c))
          (natToBf16Bits (B ⟨2 * p.val + 1, by omega⟩ c)))
    (hW : WmmaIntExact HwFp.wmmaDot) :
    ∀ stF : BvWorkgroupState 1 32,
      InflightFtRun OpLean.Examples.WmmaGemmRdna3.verified.emitted
        (abiLaunchBvWorkgroupState OpLean.Examples.WmmaGemmRdna3.verified.emitted.userSgprPad 1 32
          OpLean.Examples.WmmaGemmRdna3.verified.compiled.abi hbmInit
          (OpLean.Examples.WmmaGemmRdna3.mkKernarg aPtr bPtr dPtr) wgX wgY wgZ) stF →
      (∀ row col : Fin 16,
        stF.hbm (OpLean.Examples.WmmaGemmRdna3.dCellAddr64 dPtr row.val col.val) =
          natToF32Bits ((List.finRange 16).foldl (fun s k => s + A row k * B k col) 0)) ∧
      (∀ memAddr : BitVec 64,
        ¬ OpLean.Examples.WmmaGemmRdna3.dTileAddrs64 dPtr memAddr →
        stF.hbm memAddr = hbmInit memAddr) := by
  intro stF hRun
  obtain ⟨wsF, hCfg, hPost⟩ :=
    OpLean.Examples.WmmaGemmRdna3.wmmaGemm_rdna3_bv_refines_hbm aPtr bPtr dPtr wgX wgY wgZ
      A B hA_val hB_val hAcc hbmInit hA_mem hB_mem
  rwa [inflightFt_emitted_one_hbm_eq_vk OpLean.Examples.WmmaGemmRdna3.verified
    wmmaGemmRdna3_gInflightCheck hbmInit
    (OpLean.Examples.WmmaGemmRdna3.mkKernarg aPtr bPtr dPtr) wgX wgY wgZ hCfg hRun]

/-- 4/4 Class LW: `OpLean.Examples.TiledWmmaGemmRdna3.verified.emitted` (in-flight + HBM frame). -/
theorem tiledWmmaGemmRdna3_emitted_inflight_refines_hbm
    (bm bn kLoop ti tj : Nat) (aPtr bPtr cPtr : BitVec 64) (wgZ : BitVec 32)
    (hbm_pos : 0 < bm) (hbn_pos : 0 < bn)
    (hti : ti < bm) (htj : tj < bn)
    (hDimA : 2 * (16 * bm) * (32 * (kLoop + 1)) < 2 ^ 32)
    (hDimB : 2 * (16 * bn) * (32 * (kLoop + 1)) < 2 ^ 32)
    (hDimC : 4 * (16 * bm) * (16 * bn) < 2 ^ 32)
    (A B : Nat → Nat → Nat)
    (hA_val : ∀ (r : Fin 16) (k : Nat), k < 32 * (kLoop + 1) → A (ti * 16 + r.val) k < 256)
    (hB_val : ∀ (k : Nat) (c : Fin 16), k < 32 * (kLoop + 1) → B k (tj * 16 + c.val) < 256)
    (hAcc : ∀ (row col : Fin 16),
      (List.range (32 * (kLoop + 1))).foldl
        (fun s k => s + A (ti * 16 + row.val) k * B k (tj * 16 + col.val)) 0 < 2 ^ 24)
    (hbmInit : BitVec 64 → BitVec 32)
    (hA_mem : ∀ (r : Fin 16) (p : Nat), 2 * p + 1 < 32 * (kLoop + 1) →
      hbmInit (aPtr + BitVec.ofNat 64 (2 * ((ti * 16 + r.val) * (32 * (kLoop + 1)) + 2 * p))) =
        packBf16Pair
          (natToBf16Bits (A (ti * 16 + r.val) (2 * p)))
          (natToBf16Bits (A (ti * 16 + r.val) (2 * p + 1))))
    (hB_mem : ∀ (c : Fin 16) (p : Nat), 2 * p + 1 < 32 * (kLoop + 1) →
      hbmInit (bPtr + BitVec.ofNat 64 (2 * ((tj * 16 + c.val) * (32 * (kLoop + 1)) + 2 * p))) =
        packBf16Pair
          (natToBf16Bits (B (2 * p) (tj * 16 + c.val)))
          (natToBf16Bits (B (2 * p + 1) (tj * 16 + c.val))))
    (hW : WmmaIntExact HwFp.wmmaDot) :
    let K := 32 * (kLoop + 1)
    let M := 16 * bm
    let N := 16 * bn
    let ka := OpLean.Examples.TiledWmmaGemmRdna3.mkKernarg aPtr bPtr cPtr
      (BitVec.ofNat 32 M) (BitVec.ofNat 32 N) (BitVec.ofNat 32 K) (BitVec.ofNat 32 kLoop)
    ∀ stF : BvWorkgroupState 1 32,
      InflightFtRun OpLean.Examples.TiledWmmaGemmRdna3.verified.emitted
        (abiLaunchBvWorkgroupState
          OpLean.Examples.TiledWmmaGemmRdna3.verified.emitted.userSgprPad 1 32
          OpLean.Examples.TiledWmmaGemmRdna3.verified.compiled.abi hbmInit ka
          (BitVec.ofNat 32 tj) (BitVec.ofNat 32 ti) wgZ) stF →
      (∀ row col : Fin 16,
        stF.hbm (OpLean.Examples.TiledWmmaGemmRdna3.cCellAddr64 cPtr N
          (ti * 16 + row.val) (tj * 16 + col.val)) =
          natToF32Bits ((List.range K).foldl
            (fun s k => s + A (ti * 16 + row.val) k * B k (tj * 16 + col.val)) 0)) ∧
      (∀ memAddr : BitVec 64,
        ¬ OpLean.Examples.TiledWmmaGemmRdna3.cTileAddrs64 N cPtr ti tj memAddr →
        stF.hbm memAddr = hbmInit memAddr) := by
  intro K M N ka stF hRun
  obtain ⟨wsF, hCfg, hPost⟩ :=
    OpLean.Examples.TiledWmmaGemmRdna3.tiledWmmaGemm_rdna3_bv_refines_hbm
      bm bn kLoop ti tj aPtr bPtr cPtr wgZ hbm_pos hbn_pos hti htj hDimA hDimB hDimC
      A B hA_val hB_val hAcc hbmInit hA_mem hB_mem
  rwa [inflightFt_emitted_one_hbm_eq_vk OpLean.Examples.TiledWmmaGemmRdna3.verified
    tiledWmmaGemmRdna3_gInflightCheck hbmInit ka
    (BitVec.ofNat 32 tj) (BitVec.ofNat 32 ti) wgZ hCfg hRun]

end OpLean.High

namespace OpLean.Llm

open OpLean OpLean.Lang OpLean.AMDGPU OpLean.High

-- ===========================================================================
-- 5. All 8 LLM Inference Lane Kernels (`vk.emitted` In-Flight Soundness)
-- ===========================================================================


variable [OpLean.Lang.HwFp]

/-- Emitted-binary in-flight functional specification of a lane kernel against `s : LStmt`. -/
def LaneKernel.EmittedInflightSpec (k : LaneKernel) (vk : VerifiedKernel) (s : LStmt) : Prop :=
  ∀ (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32),
    HKernelKernargMatches k.shell ptrs u32s kernarg →
    ∀ (hbm : BitVec 64 → BitVec 32) (wgX wgY wgZ : BitVec 32) (stF : BvWorkgroupState 1 32),
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad 1 32 vk.compiled.abi hbm kernarg
          wgX wgY wgZ) stF →
      stF.hbm = s.den ⟨ptrs, u32s, wgX, wgY⟩ [] hbm

/-- Generic lift from `LaneKernel.FunctionalSpec` + `GKernel.inflightCheck 1 32` to
`LaneKernel.EmittedInflightSpec`. -/
theorem LaneKernel.emitted_inflight_of_functional {k : LaneKernel} {vk : VerifiedKernel}
    {s : LStmt} (hVk : vk.kernel = k.toGKernel)
    (hI : vk.kernel.inflightCheck 1 32 = true) (hF : k.FunctionalSpec s) :
    k.EmittedInflightSpec vk s := by
  intro ptrs u32s kernarg hka hbm wgX wgY wgZ stF hRun
  have hex : ∃ wsF : BvWaveState 32,
      BvCfgExec vk.compiled
        (abiInitBvWaveState 32 vk.compiled.abi hbm kernarg wgX wgY wgZ) wsF ∧
      wsF.hbm = s.den ⟨ptrs, u32s, wgX, wgY⟩ [] hbm := by
    unfold VerifiedKernel.compiled
    rw [hVk]
    exact hF ptrs u32s kernarg hka hbm wgX wgY wgZ
  obtain ⟨wsF, hCfg, hDen⟩ := hex
  rwa [inflightFt_emitted_one_hbm_eq_vk vk hI hbm kernarg wgX wgY wgZ hCfg hRun]

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
theorem packBf16_gInflightCheck : packBf16Verified.kernel.inflightCheck 1 32 = true := by
  decide +kernel

theorem packBf16_emitted_inflight_functional :
    packBf16LK.EmittedInflightSpec packBf16Verified packBf16Stmt :=
  LaneKernel.emitted_inflight_of_functional rfl packBf16_gInflightCheck packBf16_functional

/-- **`pack_bf16` emitted-binary in-flight textbook element specification.** -/
theorem packBf16_emitted_inflight_spec
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches packBf16LK.shell ptrs u32s kernarg)
    (hbm : BitVec 64 → BitVec 32) (wgX wgY wgZ : BitVec 32)
    (h7 : u32s 4 = 0x7FFF#32) (hs : u32s 5 = 0x07060302#32)
    (hb : (wgX * u32s 2 + wgY * u32s 3).toNat + 32 ≤ 2 ^ 30) :
    let inW : Fin 32 → BitVec 32 := fun l =>
      wgX * u32s 0 + wgY * u32s 1 + (BitVec.ofNat 32 l.val <<< 1)
    ∀ stF : BvWorkgroupState 1 32,
      InflightFtRun packBf16Verified.emitted
        (abiLaunchBvWorkgroupState packBf16Verified.emitted.userSgprPad 1 32
          packBf16Verified.compiled.abi hbm kernarg wgX wgY wgZ) stF →
      (∀ l : Fin 32,
        stF.hbm (wordAddr (ptrs 1) (wgX * u32s 2 + wgY * u32s 3 + BitVec.ofNat 32 l.val)) =
          packBf16Pair (bf16RneHi (hbm (wordAddr (ptrs 0) (inW l))))
            (bf16RneHi (hbm (ptrs 0 + (4#32 + (inW l <<< 2)).zeroExtend 64)))) ∧
      (∀ a : BitVec 64,
        (∀ l : Fin 32,
          a ≠ wordAddr (ptrs 1) (wgX * u32s 2 + wgY * u32s 3 + BitVec.ofNat 32 l.val)) →
        stF.hbm a = hbm a) := by
  intro inW stF hRun
  have hEq := packBf16_emitted_inflight_functional ptrs u32s kernarg hka hbm wgX wgY wgZ stF hRun
  rw [hEq]
  exact packBf16_den_spec ptrs u32s hbm wgX wgY h7 hs hb

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
theorem swiglu_gInflightCheck : swigluVerified.kernel.inflightCheck 1 32 = true := by
  decide +kernel

theorem swiglu_emitted_inflight_functional :
    swigluLK.EmittedInflightSpec swigluVerified swigluStmt :=
  LaneKernel.emitted_inflight_of_functional rfl swiglu_gInflightCheck swiglu_functional

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
theorem rope_gInflightCheck : ropeVerified.kernel.inflightCheck 1 32 = true := by
  decide +kernel

theorem rope_emitted_inflight_functional :
    ropeLK.EmittedInflightSpec ropeVerified ropeStmt :=
  LaneKernel.emitted_inflight_of_functional rfl rope_gInflightCheck rope_functional

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
theorem resRmsNormC2_gInflightCheck : resRmsNormC2Verified.kernel.inflightCheck 1 32 = true := by
  decide +kernel

theorem resRmsNormC2_emitted_inflight_functional :
    (resRmsNormLK 2).EmittedInflightSpec resRmsNormC2Verified (resRmsNormStmt 2) :=
  LaneKernel.emitted_inflight_of_functional rfl resRmsNormC2_gInflightCheck resRmsNormC2_functional

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
theorem resRmsNormC10_gInflightCheck : resRmsNormC10Verified.kernel.inflightCheck 1 32 = true := by
  decide +kernel

theorem resRmsNormC10_emitted_inflight_functional :
    (resRmsNormLK 10).EmittedInflightSpec resRmsNormC10Verified (resRmsNormStmt 10) :=
  LaneKernel.emitted_inflight_of_functional rfl resRmsNormC10_gInflightCheck resRmsNormC10_functional

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
theorem causalSoftmaxC2_gInflightCheck : causalSoftmaxC2Verified.kernel.inflightCheck 1 32 = true := by
  decide +kernel

theorem causalSoftmaxC2_emitted_inflight_functional :
    (causalSoftmaxLK 2).EmittedInflightSpec causalSoftmaxC2Verified (causalSoftmaxStmt 2) :=
  LaneKernel.emitted_inflight_of_functional rfl causalSoftmaxC2_gInflightCheck causalSoftmaxC2_functional

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
theorem causalSoftmaxC4_gInflightCheck : causalSoftmaxC4Verified.kernel.inflightCheck 1 32 = true := by
  decide +kernel

theorem causalSoftmaxC4_emitted_inflight_functional :
    (causalSoftmaxLK 4).EmittedInflightSpec causalSoftmaxC4Verified (causalSoftmaxStmt 4) :=
  LaneKernel.emitted_inflight_of_functional rfl causalSoftmaxC4_gInflightCheck causalSoftmaxC4_functional

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 100000 in
theorem causalSoftmaxC8_gInflightCheck : causalSoftmaxC8Verified.kernel.inflightCheck 1 32 = true := by
  decide +kernel

theorem causalSoftmaxC8_emitted_inflight_functional :
    (causalSoftmaxLK 8).EmittedInflightSpec causalSoftmaxC8Verified (causalSoftmaxStmt 8) :=
  LaneKernel.emitted_inflight_of_functional rfl causalSoftmaxC8_gInflightCheck causalSoftmaxC8_functional

end OpLean.Llm
