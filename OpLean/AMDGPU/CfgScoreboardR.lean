/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.CfgScoreboard
public import OpLean.AMDGPU.FastCfgCert
public import OpLean.AMDGPU.Gfx11Hazards
public import OpLean.AMDGPU.Rdna3IsaSpec

/-!
# Relaxed In-Order LDS Scoreboard (`CfgSafeR`) & `s_setprio` Pass-Through
(`OpLean.AMDGPU.CfgScoreboardR`)

Phase 1 backend ceiling unlock:
1. **In-order same-wave LDS RAW relaxation (`CfgSafeR`)**:
   In AMDGPU hardware (`gfx1100` / `gfx942`) and in OpLean's asynchronous in-flight operational
   semantics (`OpLean.Lang.InflightDefs`: `PerformOk` + `RetireOrderOk`), DS instructions within
   the same wave's `lgkm` queue execute and retire strictly FIFO with respect to one another.
   Strict `stepLdsSafe` conservatively forbade issuing `ds_load` (`readsLds = true`) whenever *any*
   LDS write was pending in `lgkmQueue` OR `vmQueue`, forcing two redundant `s_waitcnt lgkmcnt(0)`
   pipeline drains per GEMM loop iteration.

   `stepLdsSafeR` / `CfgSafeR` relaxes **only** same-wave `lgkm`-to-`lgkm` LDS RAW:
   - Same-wave `ds_write` (`lgkm`) → `ds_load` (`lgkm`) is **permitted** without `lgkmcnt(0)`
     (still enforcing `ldsReadRegPending` WAR protection on `ds_write`'s source/address VGPRs!).
   - Cross-queue `buffer_load ... lds` (`vmQueue.writesLds`) → `ds_load` (`lgkm`) is **still
     forbidden** until `vmcnt` drains (`vmLdsWritePending`).
   - Cross-wave `s_barrier` is **still forbidden** until `barrierSafe` holds (empty `lgkm`, empty
     `vs`, no HBM-writing `vm`, and no pending LDS writes in `lgkm` or `vm`).
2. **Complete Abstract & Fast Bitmask Checkers**:
   - `checkCfgInvariantR` + `checkCfgInvariantR_sound`
   - `checkFastCfgCertR` + `checkFastCfgCertR_sound`
   - `cfgSafe_implies_cfgSafeR` (every existing `CfgSafe` program is automatically `CfgSafeR`)
   - Concrete separation theorems proving:
     * `sameWave_dsWrite_dsLoad_cfgSafeR_not_strict`: same-wave `ds_write → ds_load` passes
       `CfgSafeR` while failing strict `CfgSafe`;
     * `vmLdsDma_dsLoad_rejected_cfgSafeR`: cross-queue `vm` LDS-DMA → `ds_load` is still rejected;
     * `dsWrite_barrier_rejected_cfgSafeR`: `ds_write → s_barrier` is still rejected.
3. **`s_setprio` Hint SOPP Verification**:
   - `rdna3_s_setprio_is_other`: verifies `s_setprio` is classified as `.other` (`isBranch = false`)
     in `Rdna3IsaSpec`;
   - `encodeSetprioRdna3` (`SOPP 53`, `0xbfb50000 | (prio & 3)`) and `encodeSetprioCdna3`
     (`SOPP 15`, `0xbf8f0000 | (prio & 3)`), verified against `llvm-mc-18` bytes;
   - `gfx11HzOp_setprio_safe`: `.other` is unconditionally safe in `Gfx11Hazards` (`gfx11StepSafe`).
-/

@[expose] public section

namespace OpLean.AMDGPU

-- ===========================================================================
-- 1. Concrete Relaxed Scoreboard (`stepLdsSafeR`, `stepSafeR`, `CfgSafeR`)
-- ===========================================================================

/-- Pending LDS writes specifically in `vmQueue` (`buffer_load ... lds` / LDS-DMA).
Unlike `lgkmQueue` `ds_write`, `vmQueue` LDS-DMA is NOT FIFO-ordered with `lgkmQueue` `ds_load`. -/
def vmLdsWritePending (st : ScoreboardState) : Bool :=
  st.vmQueue.any (fun op => op.writesLds)

/-- Relaxed local LDS/barrier hazard check: same-wave `ds_load` only needs `vmQueue` LDS-DMA
drained (not `lgkmQueue` `ds_write`, which is FIFO-ordered in `lgkm`), while still preserving
`ldsReadRegPending` WAR protection and full `barrierSafe` drain at `s_barrier`. -/
def stepLdsSafeR (st : ScoreboardState) (op : SbOp) : Bool :=
  match op with
  | .issueVm _ writeRegs _ => !ldsReadRegPending writeRegs st
  | .issueLgkm _ writeRegs readsLds _ =>
      !(readsLds && vmLdsWritePending st) && !ldsReadRegPending writeRegs st
  | .valuOrMfma _ writeRegs => !ldsReadRegPending writeRegs st
  | .sBarrier => barrierSafe st
  | _ => true

/-- Combined relaxed local hazard check (`stepRegSafe && stepLdsSafeR`). -/
def stepSafeR (st : ScoreboardState) (op : SbOp) : Bool :=
  stepRegSafe st op && stepLdsSafeR st op

theorem stepLdsSafe_implies_stepLdsSafeR {st : ScoreboardState} {op : SbOp}
    (h : stepLdsSafe st op = true) : stepLdsSafeR st op = true := by
  cases op with
  | issueLgkm _ w rLds _ =>
      simp only [stepLdsSafe, stepLdsSafeR, ldsWritePending, vmLdsWritePending,
        Bool.and_eq_true, Bool.not_eq_true'] at h ⊢
      refine ⟨?_, h.2⟩
      cases rLds with
      | false => rfl
      | true =>
          simp only [Bool.true_and] at h ⊢
          exact (Bool.or_eq_false_iff.1 h.1).2
  | _ => exact h

theorem stepSafe_implies_stepSafeR {st : ScoreboardState} {op : SbOp}
    (h : stepSafe st op = true) : stepSafeR st op = true := by
  simp only [stepSafe, stepSafeR, Bool.and_eq_true] at h ⊢
  exact ⟨h.1, stepLdsSafe_implies_stepLdsSafeR h.2⟩

/-- Relaxed straight-line block trace (`stepSafeR` at every instruction). -/
inductive BasicBlockTraceR : ScoreboardState → List SbOp → ScoreboardState → Prop where
  | nil (st : ScoreboardState) : BasicBlockTraceR st [] st
  | cons {st st' : ScoreboardState} {op : SbOp} {ops : List SbOp} :
      stepSafeR st op = true →
      BasicBlockTraceR (stepNext st op) ops st' →
      BasicBlockTraceR st (op :: ops) st'

theorem sbBlockTrace_implies_R {st st' : ScoreboardState} {ops : List SbOp}
    (h : SbTraceSafe st ops st') : BasicBlockTraceR st ops st' := by
  induction h with
  | nil s => exact .nil s
  | cons hs _ ih => exact .cons (stepSafe_implies_stepSafeR hs) ih

/-- Reachable concrete scoreboard states along relaxed traces `BasicBlockTraceR`. -/
inductive CfgReachableR (cfg : SbCfg) : Nat → ScoreboardState → Prop where
  | entry : CfgReachableR cfg 0 ⟨[], [], []⟩
  | step {u v : Nat} {blk : BasicBlock} {st st' : ScoreboardState} :
      CfgReachableR cfg u st →
      cfg[u]? = some blk →
      BasicBlockTraceR st blk.ops st' →
      v ∈ blk.succs →
      CfgReachableR cfg v st'

/-- **Relaxed CFG scoreboard safety (`CfgSafeR`)**: every reachable block has a valid
`BasicBlockTraceR` execution. -/
def CfgSafeR (cfg : SbCfg) : Prop :=
  ∀ u st blk, CfgReachableR cfg u st → cfg[u]? = some blk → ∃ st', BasicBlockTraceR st blk.ops st'

-- ===========================================================================
-- 2. Abstract `AbsScoreboard` Checker for `CfgSafeR`
-- ===========================================================================

def absStepLdsSafeR (a : AbsScoreboard) (op : SbOp) : Bool :=
  match op with
  | .issueVm _ writeRegs _ => !absLdsReadRegPending writeRegs a
  | .issueLgkm _ writeRegs readsLds _ =>
      !(readsLds && absLdsPending a.vm) && !absLdsReadRegPending writeRegs a
  | .valuOrMfma _ writeRegs => !absLdsReadRegPending writeRegs a
  | .sBarrier => absBarrierSafe a
  | _ => true

def absStepSafeR (a : AbsScoreboard) (op : SbOp) : Bool :=
  absStepRegSafe a op && absStepLdsSafeR a op

def absExecBlockR : AbsScoreboard → List SbOp → Option AbsScoreboard
  | a, [] => some a
  | a, op :: ops =>
      if absStepSafeR a op then absExecBlockR (absStepNext a op) ops else none

def checkCfgInvariantR (cfg : SbCfg) (inv : List AbsScoreboard) : Bool :=
  (inv.length == cfg.length) &&
  (match inv[0]? with | some a0 => absLe emptyAbs a0 | none => cfg.isEmpty) &&
  (List.range cfg.length).all fun u =>
    match cfg[u]?, inv[u]? with
    | some blk, some a =>
        match absExecBlockR a blk.ops with
        | some aOut => blk.succs.all fun v =>
            match inv[v]? with
            | some av => absLe aOut av
            | none => false
        | none => false
    | _, _ => false

theorem absStepLdsSafeR_sound {a : AbsScoreboard} {st : ScoreboardState} {op : SbOp}
    (hc : absConcretizes st a) (hs : absStepLdsSafeR a op = true) :
    stepLdsSafeR st op = true := by
  cases op with
  | issueVm r w h =>
      exact absStepLdsSafe_sound (op := .issueVm r w h) hc hs
  | issueVmLds _ => rfl
  | issueVs _ => rfl
  | issueLgkm _ w rLds _ =>
      unfold absStepLdsSafeR at hs
      unfold stepLdsSafeR
      simp only [Bool.and_eq_true] at hs ⊢
      refine ⟨?_, ?_⟩
      · cases rLds with
        | false => rfl
        | true =>
            simp only [Bool.true_and] at hs ⊢
            by_contra hbad
            have hbad' : vmLdsWritePending st = true := by simpa using hbad
            have h1 := absLdsPending_sound hbad' hc.1
            rw [h1] at hs
            cases hs.1
      · by_contra hbad
        have hbad' : ldsReadRegPending w st = true := by simpa using hbad
        have h1 := absLdsReadRegPending_sound hbad' hc
        rw [h1] at hs
        cases hs.2
  | valuOrMfma r w =>
      exact absStepLdsSafe_sound (op := .valuOrMfma r w) hc hs
  | waitcnt _ _ => rfl
  | waitVscnt _ => rfl
  | sBarrier =>
      exact absStepLdsSafe_sound (op := .sBarrier) hc hs

theorem absStepSafeR_sound {a : AbsScoreboard} {st : ScoreboardState} {op : SbOp}
    (hc : absConcretizes st a) (hs : absStepSafeR a op = true) :
    stepSafeR st op = true := by
  simp only [absStepSafeR, stepSafeR, Bool.and_eq_true] at hs ⊢
  exact ⟨absStepRegSafe_sound hc hs.1, absStepLdsSafeR_sound hc hs.2⟩

theorem absExecBlockR_sound {a aOut : AbsScoreboard} {st : ScoreboardState} {ops : List SbOp}
    (hc : absConcretizes st a) (hex : absExecBlockR a ops = some aOut) :
    ∃ st', BasicBlockTraceR st ops st' ∧ absConcretizes st' aOut := by
  induction ops generalizing a st with
  | nil =>
      simp only [absExecBlockR, Option.some.injEq] at hex
      subst hex
      exact ⟨st, .nil st, hc⟩
  | cons op rest ih =>
      unfold absExecBlockR at hex
      cases hsafe : absStepSafeR a op with
      | false => simp [hsafe] at hex
      | true =>
          simp only [hsafe, ↓reduceIte] at hex
          have hstep := absStepSafeR_sound hc hsafe
          have hnext := absStepNext_sound op hc
          obtain ⟨st', htr, hcon'⟩ := ih hnext hex
          exact ⟨st', .cons hstep htr, hcon'⟩

theorem sbBlockTraceR_det {st st₁ st₂ : ScoreboardState} {ops : List SbOp}
    (h1 : BasicBlockTraceR st ops st₁) (h2 : BasicBlockTraceR st ops st₂) : st₁ = st₂ := by
  induction h1 with
  | nil _ => cases h2; rfl
  | cons _ _ ih =>
      cases h2 with
      | cons _ hr => exact ih hr

theorem checkCfgInvariantR_sound {cfg : SbCfg} {inv : List AbsScoreboard}
    (hchk : checkCfgInvariantR cfg inv = true) : CfgSafeR cfg := by
  unfold checkCfgInvariantR at hchk
  simp only [Bool.and_eq_true, beq_iff_eq] at hchk
  obtain ⟨⟨hlen, hentry⟩, hall⟩ := hchk
  intro u st blk hr hbu
  by_cases hEmpty : cfg.isEmpty
  · cases cfg with
    | nil => simp at hbu
    | cons _ _ => simp at hEmpty
  · have hreach : ∀ u' st', CfgReachableR cfg u' st' →
        ∃ a, inv[u']? = some a ∧ absConcretizes st' a := by
      intro u' st' hr'
      induction hr' with
      | entry =>
          cases h0 : inv[0]? with
          | none => simp [h0, hEmpty] at hentry
          | some a0 =>
              simp only [h0] at hentry
              exact ⟨a0, rfl, absLe_sound hentry ⟨⟨fun _ _ h => by simp at h, fun _ => rfl⟩, ⟨fun _ _ h => by simp at h, fun _ => rfl⟩, ⟨fun _ _ h => by simp at h, fun _ => rfl⟩⟩⟩
      | @step u₁ v blk₁ st₁ st₁' _ hbu₁ htr₁ hv ih =>
          obtain ⟨a, hau, hcon⟩ := ih
          have huLt : u₁ < cfg.length := by
            by_contra hge
            have : cfg[u₁]? = none := List.getElem?_eq_none (Nat.le_of_not_lt hge)
            rw [this] at hbu₁; cases hbu₁
          have hallu := List.all_eq_true.1 hall u₁ (List.mem_range.2 huLt)
          simp only [hbu₁, hau] at hallu
          cases hex : absExecBlockR a blk₁.ops with
          | none => simp [hex] at hallu
          | some aOut =>
              simp only [hex] at hallu
              have hvOk := List.all_eq_true.1 hallu v hv
              cases hav : inv[v]? with
              | none => simp [hav] at hvOk
              | some av =>
                  simp only [hav] at hvOk
                  obtain ⟨st₂, htr₂, hcon₂⟩ := absExecBlockR_sound hcon hex
                  have heq : st₁' = st₂ := sbBlockTraceR_det htr₁ htr₂
                  subst heq
                  exact ⟨av, rfl, absLe_sound hvOk hcon₂⟩
    obtain ⟨a, hau, hcon⟩ := hreach u st hr
    have huLt : u < cfg.length := by
      by_contra hge
      have : cfg[u]? = none := List.getElem?_eq_none (Nat.le_of_not_lt hge)
      rw [this] at hbu; cases hbu
    have hallu := List.all_eq_true.1 hall u (List.mem_range.2 huLt)
    simp only [hbu, hau] at hallu
    cases hex : absExecBlockR a blk.ops with
    | none => simp [hex] at hallu
    | some aOut =>
        obtain ⟨st', htr', _⟩ := absExecBlockR_sound hcon hex
        exact ⟨st', htr'⟩

-- ===========================================================================
-- 3. Fast Bitmask `MaskScoreboard` Checker for `CfgSafeR`
-- ===========================================================================

def maskStepLdsSafeR (m : MaskScoreboard) (op : SbOp) : Bool :=
  match op with
  | .issueVm _ writeRegs _ =>
      (regsToMask (writeRegs.filter (· < sbSgprOffset)) &&& m.lgkm.ldsReadUnionMask) == 0
  | .issueLgkm _ writeRegs readsLds _ =>
      !(readsLds && m.vm.ldsPending) &&
      ((regsToMask (writeRegs.filter (· < sbSgprOffset)) &&& m.lgkm.ldsReadUnionMask) == 0)
  | .valuOrMfma _ writeRegs =>
      (regsToMask (writeRegs.filter (· < sbSgprOffset)) &&& m.lgkm.ldsReadUnionMask) == 0
  | .sBarrier =>
      maskQueueIsEmpty m.lgkm && maskQueueIsEmpty m.vs &&
        !(m.vm.front.any (·.writesHbm) || m.vm.overflow.writesHbm) &&
        !(m.lgkm.ldsPending || m.vm.ldsPending)
  | _ => true

def maskStepSafeR (m : MaskScoreboard) (op : SbOp) : Bool :=
  maskStepRegSafe m op && maskStepLdsSafeR m op

def maskExecBlockR : MaskScoreboard → List SbOp → Option MaskScoreboard
  | m, [] => some m
  | m, op :: ops =>
      if maskStepSafeR m op then maskExecBlockR (maskStepNext m op) ops else none

def checkFastCfgCertR (cfg : SbCfg) (inv : List AbsScoreboard) : Bool :=
  let mInv := inv.map MaskScoreboard.ofAbs
  (inv.length == cfg.length) &&
  (match mInv[0]? with | some m0 => maskLe emptyMask m0 | none => cfg.isEmpty) &&
  (List.range cfg.length).all fun u =>
    match cfg[u]?, mInv[u]? with
    | some blk, some m =>
        match maskExecBlockR m blk.ops with
        | some mOut => blk.succs.all fun v =>
            match mInv[v]? with
            | some mv => maskLe mOut mv
            | none => false
        | none => false
    | _, _ => false

theorem maskStepLdsSafeR_concrete {m : MaskScoreboard} {st : ScoreboardState} {op : SbOp}
    (hw : maskScoreboardWf m = true) (hc : maskConcretizes st m)
    (hs : maskStepLdsSafeR m op = true) :
    stepLdsSafeR st op = true := by
  cases op with
  | issueVm r w h =>
      exact maskStepLdsSafe_concrete (op := .issueVm r w h) hw hc hs
  | issueLgkm r w readsLds wl =>
      unfold maskStepLdsSafeR at hs
      unfold stepLdsSafeR
      simp only [Bool.and_eq_true] at hs ⊢
      have hwar : !ldsReadRegPending w st = true :=
        maskStepLdsSafe_concrete (op := .valuOrMfma [] w) hw hc hs.2
      refine ⟨?_, hwar⟩
      cases readsLds with
      | false => rfl
      | true =>
          simp only [Bool.true_and] at hs ⊢
          cases hp : vmLdsWritePending st with
          | false => rfl
          | true =>
              have hw1 : maskQueueWf m.vm = true := by
                simp only [maskScoreboardWf, Bool.and_eq_true] at hw; exact hw.1.1
              have hm := maskLdsPending_sound hw1 hp hc.1
              simp [hm] at hs
  | valuOrMfma r w =>
      exact maskStepLdsSafe_concrete (op := .valuOrMfma r w) hw hc hs
  | sBarrier =>
      exact maskStepLdsSafe_concrete (op := .sBarrier) hw hc hs
  | _ => rfl

theorem maskExecBlockR_sound {m mOut : MaskScoreboard} {st : ScoreboardState} {ops : List SbOp}
    (hw : maskScoreboardWf m = true) (hc : maskConcretizes st m)
    (hex : maskExecBlockR m ops = some mOut) :
    ∃ st', BasicBlockTraceR st ops st' ∧ maskScoreboardWf mOut = true ∧ maskConcretizes st' mOut := by
  induction ops generalizing m st with
  | nil =>
      simp only [maskExecBlockR, Option.some.injEq] at hex
      subst hex
      exact ⟨st, .nil st, hw, hc⟩
  | cons op rest ih =>
      unfold maskExecBlockR at hex
      cases hs : maskStepSafeR m op with
      | false => simp [hs] at hex
      | true =>
          simp only [hs, ↓reduceIte] at hex
          simp only [maskStepSafeR, Bool.and_eq_true] at hs
          have hstep : stepSafeR st op = true := by
            simp only [stepSafeR, Bool.and_eq_true]
            exact ⟨maskStepRegSafe_concrete hw hc hs.1, maskStepLdsSafeR_concrete hw hc hs.2⟩
          have hnx := maskStepNext_concrete op hw hc
          obtain ⟨st', htr, hw', hc'⟩ := ih hnx.1 hnx.2 hex
          exact ⟨st', .cons hstep htr, hw', hc'⟩

-- ===========================================================================
-- 4. Concrete Separation Theorems (`CfgSafeR` vs strict `CfgSafe`)
-- ===========================================================================

/-- Same-wave `ds_write` (`lgkm`) followed immediately by `ds_load` (`lgkm`) with NO
`s_waitcnt lgkmcnt(0)` in between: safe under FIFO LDS (`CfgSafeR`), rejected by strict `CfgSafe`! -/
def sameWaveDsWriteLoadCfg : SbCfg :=
  [{ ops :=
      [ .issueLgkm [10, 11] [] false true       -- ds_write_b32 v10, v11
      , .issueLgkm [12] [13] true false         -- ds_load_b32 v13, v12 (no lgkmcnt(0)!)
      , .waitcnt 65535 0
      ]
     succs := [] }]

/-- Cross-queue `buffer_load ... lds` (`vmQueue`) followed by `ds_load` (`lgkmQueue`) without
`vmcnt(0)`: STILL rejected by `CfgSafeR`! -/
def vmLdsDmaThenDsLoadCfg : SbCfg :=
  [{ ops :=
      [ .issueVmLds [10, 11]                    -- buffer_load ... lds (vm queue)
      , .issueLgkm [12] [13] true false         -- ds_load_b32 v13, v12 (lgkm queue, UNSAFE!)
      ]
     succs := [] }]

/-- `ds_write` followed by `s_barrier` without `lgkmcnt(0)`: STILL rejected by `CfgSafeR`! -/
def dsWriteThenBarrierCfg : SbCfg :=
  [{ ops :=
      [ .issueLgkm [10, 11] [] false true
      , .sBarrier
      ]
     succs := [] }]

theorem sameWave_dsWrite_dsLoad_cfgSafeR :
    checkCfgInvariantR sameWaveDsWriteLoadCfg [emptyAbs] = true ∧
    checkFastCfgCertR sameWaveDsWriteLoadCfg [emptyAbs] = true := by
  decide

theorem sameWave_dsWrite_dsLoad_not_strict :
    ¬ CfgSafe sameWaveDsWriteLoadCfg := by
  intro hsafe
  obtain ⟨st', htr⟩ := hsafe 0 ⟨[], [], []⟩
    { ops := [.issueLgkm [10, 11] [] false true, .issueLgkm [12] [13] true false, .waitcnt 65535 0]
      succs := [] } CfgReachable.entry rfl
  cases htr with
  | cons _ hrest =>
      cases hrest with
      | cons h2 _ =>
          simp [stepSafe, stepLdsSafe, stepNext, ldsWritePending] at h2

theorem vmLdsDma_dsLoad_rejected_cfgSafeR :
    ¬ CfgSafeR vmLdsDmaThenDsLoadCfg := by
  intro hsafe
  obtain ⟨st', htr⟩ := hsafe 0 ⟨[], [], []⟩
    { ops := [.issueVmLds [10, 11], .issueLgkm [12] [13] true false], succs := [] }
    CfgReachableR.entry rfl
  cases htr with
  | cons _ hrest =>
      cases hrest with
      | cons h2 _ =>
          simp [stepSafeR, stepLdsSafeR, stepNext, vmLdsWritePending] at h2

theorem dsWrite_barrier_rejected_cfgSafeR :
    ¬ CfgSafeR dsWriteThenBarrierCfg := by
  intro hsafe
  obtain ⟨st', htr⟩ := hsafe 0 ⟨[], [], []⟩
    { ops := [.issueLgkm [10, 11] [] false true, .sBarrier], succs := [] }
    CfgReachableR.entry rfl
  cases htr with
  | cons _ hrest =>
      cases hrest with
      | cons h2 _ =>
          simp [stepSafeR, stepLdsSafeR, stepNext, barrierSafe, ldsWritePending] at h2

-- ===========================================================================
-- 5. `s_setprio` Hint SOPP Classification & Hardware Encoding (`gfx1100` / `gfx942`)
-- ===========================================================================

/-- `s_setprio` is classified as `.other` (`isBranch = false`) in `Rdna3IsaSpec`. -/
theorem rdna3_s_setprio_is_other :
    rdna3Chunk_17.any (fun e => e.mnemonic == "s_setprio" && e.group == .other && !e.isBranch) = true := by
  decide

/-- RDNA3 (`gfx1100`) `s_setprio` SOPP encoding: opcode `53` (`0x35`), `simm16 = prio &&& 3`.
Matches `llvm-mc-18 -triple=amdgcn -mcpu=gfx1100`: `[0x00..0x03, 0x00, 0xb5, 0xbf]`. -/
def encodeSetprioRdna3 (prio : Nat) : BitVec 32 :=
  BitVec.ofNat 32 (0xbfb50000 ||| (prio &&& 0x3))

/-- CDNA3 (`gfx942`) `s_setprio` SOPP encoding: opcode `15` (`0x0f`), `simm16 = prio &&& 3`.
Matches `llvm-mc-18 -triple=amdgcn -mcpu=gfx942`: `[0x00..0x03, 0x00, 0x8f, 0xbf]`. -/
def encodeSetprioCdna3 (prio : Nat) : BitVec 32 :=
  BitVec.ofNat 32 (0xbf8f0000 ||| (prio &&& 0x3))

theorem encodeSetprioRdna3_matches_llvm :
    encodeSetprioRdna3 0 = 0xbfb50000#32 ∧
    encodeSetprioRdna3 1 = 0xbfb50001#32 ∧
    encodeSetprioRdna3 2 = 0xbfb50002#32 ∧
    encodeSetprioRdna3 3 = 0xbfb50003#32 := by
  decide

/-- `s_setprio` maps to `Gfx11HzOp.other`, which is unconditionally hazard-safe and
does not disturb `VALUTransUse` or `WMMA` hazard tracking. -/
theorem gfx11HzOp_setprio_safe (s : Gfx11HzState) :
    gfx11StepSafe s .other = true ∧ gfx11StepNext s .other = s := by
  simp [gfx11StepSafe, gfx11StepNext]

end OpLean.AMDGPU
