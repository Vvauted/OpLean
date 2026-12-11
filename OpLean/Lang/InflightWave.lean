/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.InflightFrame

/-!
# The Single-Wave Link for In-Flight Memory Operations (`OpLean.Lang.InflightWave`)

Proves the single-wave link between the in-flight semantics (`InflightStep`, `InflightDefs`) and
the immediate semantics (`CfgAsyncStep`), with and without environment writes:
`inflightSingleWaveEnvLink` and `inflightSingleWaveLink`.

## Method: flushing

`flushAux w wg L` performs (unless already performed) and retires the in-flight entries `L` of
wave `w` in issue order, starting from `wg` (`flushStep`). For one wave, `flushSt s` is the
immediate-semantics state an in-flight state `s` stands for. Along an in-flight step
(`step_flush`):

* `perform` and `retire` leave `flushSt` unchanged (`flushAux_perform`, `flushAux_retire`);
* `exec`, `issue`, `s_waitcnt`, `s_waitcnt_vscnt`, `s_barrier`, falling off advance `flushSt` by
  exactly one `CfgAsyncStep` (`flushAux_applyInstr`, `flushStep_issue`);
* an environment write allowed by `EnvWriteOk` changes `flushSt` only in memory (`env_flush`,
  from `flushAux_envWrite`), i.e. it is an `AsyncEnvExec.env` step.

At the start and at the end of a complete run nothing is in flight, so `flushSt` is the state
itself. The commutation lemmas (sections 2, 3, 6) are stated for any number of waves and any
wave `w`.

## Invariant (`WaveInv`)

* every entry is well formed (`EntryOk`: queue `hwQueue?`, `instrInflightWf`, and the derived
  `instrSLoadWf`);
* the entries are pairwise compatible (`PairOk`, older vs younger): disjoint write lists unless
  both are `vm` entries (in-order writeback), the younger reads nothing the older writes (RAW),
  and the younger writes nothing an older `ds_write` still reads (`ldsReadRegs`);
* while the wave runs at position `p`, the entries embed into a concrete scoreboard state reached
  at `p` (`SbAt`, `Embed`): per queue they are the newest queue entries (`vm`, `vs`; `lgkm` while
  the queue holds no SMEM entry) and the `lgkm` entries are among the `lgkm` queue's entries.
  `CfgSafe` gives `stepSafe` at the instruction (`sbAt_safe`), from which `PairOk` for a newly
  issued entry (`pairOk_new`) and the frame conditions of a non-memory instruction
  (`nonMem_disj`) follow; waits keep the embedding because `RetireOrderOk` retires `vm`/`vs` FIFO
  and DS in order (`Embed.erase`, `Embed.waitcnt`, `Embed.waitVs`). Blocks are left only by
  branches, which by `Cdna3Block.ctrlWf` stand in the control suffix of the block and target
  listed successors, so the scoreboard state at the branch is the state after the whole block
  (`sbAt_branch`), i.e. a `CfgReachable` entry state of the target.

Memory ordering between the wave's own operations comes only from `PerformOk`: an entry performing
early conflicts with no older unperformed entry, so committing its write commutes with flushing
them (`flushStep_commit_comm`) and they leave its read footprint unchanged.

## Zero-dword `s_load`

`instrInflightWf` requires every `s_load` to load 1, 2 or 4 dwords (the hardware encodings). Without
this, a zero-dword `s_load` would have an empty scoreboard write list, so `pendingHasSmem` would not
recognise it as SMEM and `waitLgkmQueue` would treat the `lgkm` queue as FIFO, whereas
`RetireOrderOk` lets the SMEM entry retire out of order: `[ds_read v0, s_load (count 0),
s_waitcnt lgkmcnt(1), v_mov v1 v0, s_endpgm]` would be `CfgSafe` but could read a stale `v0` in
flight. The derived fact `instrSLoadWf` (`instrSLoadWf_of_wf`) is what the proofs use.
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

/-! ## 0. Nonempty `s_load` -/

/-- An `s_load` loads at least one dword. -/
def instrSLoadWf : Cdna3Instr → Bool
  | .sLoad count .. => decide (0 < count)
  | _ => true

omit [OpLean.Lang.HwFp] in
/-- `instrInflightWf` implies `instrSLoadWf` (an `s_load` loads 1, 2 or 4 dwords). -/
theorem instrSLoadWf_of_wf {arch : String} {ins : Cdna3Instr}
    (h : instrInflightWf arch ins = true) : instrSLoadWf ins = true := by
  cases ins <;> simp only [instrSLoadWf]
  simp only [instrInflightWf, Bool.and_eq_true, decide_eq_true_eq] at h
  simp only [decide_eq_true_eq]
  omega

/-! ## 1. Basic facts -/

section Basic

variable {NW W : Nat}

/-- An in-flight entry of a well-formed program. -/
structure EntryOk (arch : String) (e : InflightOp W) : Prop where
  queue : hwQueue? arch e.ins = some e.queue
  wf : instrInflightWf arch e.ins = true
  sload : instrSLoadWf e.ins = true

/-- Disjointness of two scoreboard register lists. -/
def RegDisj (l₁ l₂ : List Nat) : Prop := ∀ n ∈ l₁, n ∉ l₂

omit [OpLean.Lang.HwFp] in
theorem RegDisj.symm {l₁ l₂ : List Nat} (h : RegDisj l₁ l₂) : RegDisj l₂ l₁ :=
  fun n h2 h1 => h n h1 h2

omit [OpLean.Lang.HwFp] in
theorem ite_pos' {α : Sort _} {c : Prop} [Decidable c] {a b : α} (h : c) :
    (if c then a else b) = a := by simp [h]

omit [OpLean.Lang.HwFp] in
theorem ite_neg' {α : Sort _} {c : Prop} [Decidable c] {a b : α} (h : ¬ c) :
    (if c then a else b) = b := by simp [h]

omit [OpLean.Lang.HwFp] in
theorem RegsAgree.symm' {regs : List Nat} {p q : BvWavePriv W} (h : RegsAgree regs p q) :
    RegsAgree regs q p := fun n hn => (h n hn).symm

omit [OpLean.Lang.HwFp] in
@[simp] theorem updWave_self {α : Type} (f : Fin NW → α) (w : Fin NW) (a : α) :
    updWave f w a w = a := by simp [updWave]

omit [OpLean.Lang.HwFp] in
theorem updWave_ne {α : Type} (f : Fin NW → α) {w u : Fin NW} (a : α) (h : u ≠ w) :
    updWave f w a u = f u := by simp [updWave, h]

omit [OpLean.Lang.HwFp] in
@[simp] theorem privOfWaveState_wgViewWith (st : BvWorkgroupState NW W) (p : BvWavePriv W) :
    privOfWaveState (wgViewWith st p) = p := rfl

omit [OpLean.Lang.HwFp] in
theorem retireRegs_of_readsRegsAtPerform {ins : Cdna3Instr} (h : readsRegsAtPerform ins = true)
    (cur : BvWavePriv W) (v : BvWaveState W) : retireRegs ins cur v = cur := by
  cases ins <;> simp_all [readsRegsAtPerform, retireRegs]

omit [OpLean.Lang.HwFp] in
/-- Retirement only uses the written registers of the result. -/
theorem retireRegs_congr {arch : String} {ins : Cdna3Instr} {q : MemQueue}
    (hq : hwQueue? arch ins = some q) (hwf : instrInflightWf arch ins = true)
    {u₁ u₂ : BvWaveState W}
    (hv : ∀ l r, instrWritesVgpr ins r = true → u₁.vgprs l r = u₂.vgprs l r)
    (ha : ∀ l r, instrWritesAgpr ins r = true → u₁.agprs l r = u₂.agprs l r)
    (hs : ∀ s, instrWritesSgpr ins s = true → u₁.sgprs s = u₂.sgprs s) (cur : BvWavePriv W) :
    retireRegs ins cur u₁ = retireRegs ins cur u₂ := by
  apply BvWavePriv.ext_fields
  · funext s
    rw [retireRegs_sgprs hq hwf, retireRegs_sgprs hq hwf]
    split
    · next h => exact hs s h
    · rfl
  · funext l r
    rw [retireRegs_vgprs hq, retireRegs_vgprs hq]
    split
    · next h => exact hv l r h
    · rfl
  · funext l r
    rw [retireRegs_agprs hq, retireRegs_agprs hq]
    split
    · next h => exact ha l r h
    · rfl
  · rw [retireRegs_scc, retireRegs_scc]

omit [OpLean.Lang.HwFp] in
/-- Two retirements with disjoint write lists commute. -/
theorem retireRegs_comm {arch : String} {e₁ e₂ : Cdna3Instr} {q₁ q₂ : MemQueue}
    (hq₁ : hwQueue? arch e₁ = some q₁) (hwf₁ : instrInflightWf arch e₁ = true)
    (hq₂ : hwQueue? arch e₂ = some q₂) (hwf₂ : instrInflightWf arch e₂ = true)
    (hd : RegDisj (instrWriteRegs arch e₁) (instrWriteRegs arch e₂)) (cur : BvWavePriv W)
    (v₁ v₂ : BvWaveState W) :
    retireRegs e₁ (retireRegs e₂ cur v₂) v₁ = retireRegs e₂ (retireRegs e₁ cur v₁) v₂ := by
  apply BvWavePriv.ext_fields
  · funext s
    simp only [retireRegs_sgprs hq₁ hwf₁, retireRegs_sgprs hq₂ hwf₂]
    by_cases h₁ : instrWritesSgpr e₁ s = true
    · by_cases h₂ : instrWritesSgpr e₂ s = true
      · exact absurd (instrWritesSgpr_mem hwf₂ h₂) (hd _ (instrWritesSgpr_mem hwf₁ h₁))
      · simp [h₁, h₂]
    · simp [h₁]
  · funext l r
    simp only [retireRegs_vgprs hq₁, retireRegs_vgprs hq₂]
    by_cases h₁ : instrWritesVgpr e₁ r = true
    · by_cases h₂ : instrWritesVgpr e₂ r = true
      · exact absurd (instrWritesVgpr_mem hwf₂ h₂).2 (hd _ (instrWritesVgpr_mem hwf₁ h₁).2)
      · simp [h₁, h₂]
    · simp [h₁]
  · funext l r
    simp only [retireRegs_agprs hq₁, retireRegs_agprs hq₂]
    by_cases h₁ : instrWritesAgpr e₁ r = true
    · by_cases h₂ : instrWritesAgpr e₂ r = true
      · exact absurd (instrWritesAgpr_mem hwf₂ h₂).2 (hd _ (instrWritesAgpr_mem hwf₁ h₁).2)
      · simp [h₁, h₂]
    · simp [h₁]
  · simp only [retireRegs_scc]

omit [OpLean.Lang.HwFp] in
theorem InflightOp.operandRegs_agree {arch : String} (e : InflightOp W) {c₁ c₂ : BvWavePriv W}
    (h : readsRegsAtPerform e.ins = true → RegsAgree (instrReadRegs arch e.ins) c₁ c₂) :
    RegsAgree (instrReadRegs arch e.ins) (e.operandRegs c₁) (e.operandRegs c₂) := by
  unfold InflightOp.operandRegs
  split
  · next hr => exact h hr
  · exact fun n _ => SbRegEq.refl _ n

omit [OpLean.Lang.HwFp] in
theorem InflightOp.operandRegs_scc (e : InflightOp W) {c₁ c₂ : BvWavePriv W}
    (h : readsRegsAtPerform e.ins = true → c₁.scc = c₂.scc) :
    (e.operandRegs c₁).scc = (e.operandRegs c₂).scc := by
  unfold InflightOp.operandRegs
  split
  · next hr => exact h hr
  · rfl

omit [OpLean.Lang.HwFp] in
/-- The footprint of an entry depends only on the registers of its read list. -/
theorem InflightOp.fp_congr {arch : String} {e : InflightOp W} (he : EntryOk arch e)
    {c₁ c₂ : BvWavePriv W}
    (h : readsRegsAtPerform e.ins = true → RegsAgree (instrReadRegs arch e.ins) c₁ c₂) :
    e.fp c₁ = e.fp c₂ :=
  instrFp_congr he.wf (e.operandRegs_agree h)

/-- Performing on the same memory with agreeing operand registers. -/
theorem InflightOp.perform_sameMem {arch : String} {e : InflightOp W} (he : EntryOk arch e)
    {Y₁ Y₂ : BvWorkgroupState NW W} {c₁ c₂ : BvWavePriv W}
    (hH : Y₁.hbm = Y₂.hbm) (hL : Y₁.lds = Y₂.lds) (hK : Y₁.kernarg = Y₂.kernarg)
    (hR : readsRegsAtPerform e.ins = true → RegsAgree (instrReadRegs arch e.ins) c₁ c₂) :
    (e.perform Y₁ c₁).hbm = (e.perform Y₂ c₂).hbm ∧ (e.perform Y₁ c₁).lds = (e.perform Y₂ c₂).lds ∧
      ∀ cur, retireRegs e.ins cur (e.perform Y₁ c₁) = retireRegs e.ins cur (e.perform Y₂ c₂) := by
  have hRA := e.operandRegs_agree (arch := arch) hR
  obtain ⟨mh, ml⟩ := execBvInstr_mem_sameMem (v₁ := wgViewWith Y₁ (e.operandRegs c₁))
    (v₂ := wgViewWith Y₂ (e.operandRegs c₂)) he.wf hH hL hRA
  refine ⟨mh, ml, fun cur => ?_⟩
  cases hr : readsRegsAtPerform e.ins
  · have hc : (e.operandRegs c₁).scc = (e.operandRegs c₂).scc :=
      e.operandRegs_scc (fun h => absurd h (by simp [hr]))
    have hw := execBvInstr_writtenAgree_sameMem (v₁ := wgViewWith Y₁ (e.operandRegs c₁))
      (v₂ := wgViewWith Y₂ (e.operandRegs c₂)) he.wf (instrWmmaSrcVgpr_of_hwQueue he.queue)
      (wmmaLanesOk_of_hwQueue he.queue) hH hL hK hc hRA
    exact retireRegs_congr he.queue he.wf hw.vgprs hw.agprs hw.sgprs cur
  · rw [retireRegs_of_readsRegsAtPerform hr, retireRegs_of_readsRegsAtPerform hr]

/-- Performing on memories agreeing on the read footprint. -/
theorem InflightOp.perform_agreeMem {arch : String} {e : InflightOp W} (he : EntryOk arch e)
    {Y₁ Y₂ : BvWorkgroupState NW W} {c₁ c₂ : BvWavePriv W} (hK : Y₁.kernarg = Y₂.kernarg)
    (hR : readsRegsAtPerform e.ins = true →
      RegsAgree (instrReadRegs arch e.ins) c₁ c₂ ∧ c₁.scc = c₂.scc)
    (hLr : ∀ a, (e.fp c₁).ldsR a → Y₁.lds a = Y₂.lds a)
    (hHr : ∀ a, (e.fp c₁).hbmR a → Y₁.hbm a = Y₂.hbm a) :
    (∀ cur, retireRegs e.ins cur (e.perform Y₁ c₁) = retireRegs e.ins cur (e.perform Y₂ c₂)) ∧
    (∀ a, (e.fp c₁).ldsW a → (e.perform Y₁ c₁).lds a = (e.perform Y₂ c₂).lds a) ∧
    (∀ a, (e.fp c₁).hbmW a → (e.perform Y₁ c₁).hbm a = (e.perform Y₂ c₂).hbm a) := by
  have hra : InstrReadAgree arch e.ins (wgViewWith Y₁ (e.operandRegs c₁))
      (wgViewWith Y₂ (e.operandRegs c₂)) :=
    ⟨e.operandRegs_agree (fun h => (hR h).1), e.operandRegs_scc (fun h => (hR h).2), hK, hLr, hHr⟩
  obtain ⟨ml, mh⟩ := execBvInstr_memW_agree he.wf hra
  refine ⟨fun cur => ?_, ml, mh⟩
  have hw := execBvInstr_writtenAgree he.wf (instrWmmaSrcVgpr_of_hwQueue he.queue)
    (wmmaLanesOk_of_hwQueue he.queue) hra
  exact retireRegs_congr he.queue he.wf hw.vgprs hw.agprs hw.sgprs cur

theorem InflightOp.perform_lds_frame (e : InflightOp W) (Y : BvWorkgroupState NW W)
    (c : BvWavePriv W) (a : Nat) (h : ¬ (e.fp c).ldsW a) : (e.perform Y c).lds a = Y.lds a :=
  execBvInstr_lds_frame e.ins _ a h

theorem InflightOp.perform_hbm_frame (e : InflightOp W) (Y : BvWorkgroupState NW W)
    (c : BvWavePriv W) (a : BitVec 64) (h : ¬ (e.fp c).hbmW a) :
    (e.perform Y c).hbm a = Y.hbm a :=
  execBvInstr_hbm_frame e.ins _ a h

end Basic

/-! ## 2. Flushing the in-flight entries of a wave -/

section Flush

variable {NW W : Nat}

/-- Perform (unless already performed) and retire one in-flight entry of wave `w`. -/
def flushStep (w : Fin NW) (wg : BvWorkgroupState NW W) (e : InflightOp W) :
    BvWorkgroupState NW W :=
  match e.result with
  | some v => { wg with waves := updWave wg.waves w (retireRegs e.ins (wg.waves w) v) }
  | none =>
      { wg with
        hbm := (e.perform wg (wg.waves w)).hbm
        lds := (e.perform wg (wg.waves w)).lds
        waves := updWave wg.waves w (retireRegs e.ins (wg.waves w) (e.perform wg (wg.waves w))) }

/-- Perform and retire the entries `L` of wave `w`, in order. -/
def flushAux (w : Fin NW) (wg : BvWorkgroupState NW W) (L : List (InflightOp W)) :
    BvWorkgroupState NW W :=
  L.foldl (flushStep w) wg

/-- The result an entry retires with when flushed now. -/
def InflightOp.resAt (e : InflightOp W) (wg : BvWorkgroupState NW W) (cur : BvWavePriv W) :
    BvWaveState W :=
  match e.result with
  | some v => v
  | none => e.perform wg cur

theorem flushStep_some {w : Fin NW} {wg : BvWorkgroupState NW W} {e : InflightOp W}
    {v : BvWaveState W} (h : e.result = some v) :
    flushStep w wg e = { wg with waves := updWave wg.waves w (retireRegs e.ins (wg.waves w) v) } := by
  simp only [flushStep, h]

theorem flushStep_none {w : Fin NW} {wg : BvWorkgroupState NW W} {e : InflightOp W}
    (h : e.result = none) :
    flushStep w wg e =
      { wg with
        hbm := (e.perform wg (wg.waves w)).hbm
        lds := (e.perform wg (wg.waves w)).lds
        waves := updWave wg.waves w (retireRegs e.ins (wg.waves w) (e.perform wg (wg.waves w))) } := by
  simp only [flushStep, h]

theorem flushStep_waves (w : Fin NW) (wg : BvWorkgroupState NW W) (e : InflightOp W) :
    (flushStep w wg e).waves =
      updWave wg.waves w (retireRegs e.ins (wg.waves w) (e.resAt wg (wg.waves w))) := by
  unfold flushStep InflightOp.resAt
  cases e.result <;> rfl

theorem flushStep_kernarg (w : Fin NW) (wg : BvWorkgroupState NW W) (e : InflightOp W) :
    (flushStep w wg e).kernarg = wg.kernarg := by
  unfold flushStep
  cases e.result <;> rfl

@[simp] theorem flushAux_nil (w : Fin NW) (wg : BvWorkgroupState NW W) : flushAux w wg [] = wg :=
  rfl

@[simp] theorem flushAux_cons (w : Fin NW) (wg : BvWorkgroupState NW W) (e : InflightOp W)
    (L : List (InflightOp W)) : flushAux w wg (e :: L) = flushAux w (flushStep w wg e) L := rfl

theorem flushAux_append (w : Fin NW) (wg : BvWorkgroupState NW W) (L₁ L₂ : List (InflightOp W)) :
    flushAux w wg (L₁ ++ L₂) = flushAux w (flushAux w wg L₁) L₂ :=
  List.foldl_append ..

theorem flushAux_kernarg (w : Fin NW) :
    ∀ (L : List (InflightOp W)) (wg : BvWorkgroupState NW W), (flushAux w wg L).kernarg = wg.kernarg
  | [], _ => rfl
  | e :: L, wg => (flushAux_kernarg w L (flushStep w wg e)).trans (flushStep_kernarg w wg e)

theorem flushAux_waves_ne (w : Fin NW) {u : Fin NW} (hu : u ≠ w) :
    ∀ (L : List (InflightOp W)) (wg : BvWorkgroupState NW W),
      (flushAux w wg L).waves u = wg.waves u
  | [], _ => rfl
  | e :: L, wg => by
      rw [flushAux_cons, flushAux_waves_ne w hu L, flushStep_waves, updWave_ne _ _ hu]

theorem flushAux_scc (w : Fin NW) :
    ∀ (L : List (InflightOp W)) (wg : BvWorkgroupState NW W),
      ((flushAux w wg L).waves w).scc = (wg.waves w).scc
  | [], _ => rfl
  | e :: L, wg => by
      rw [flushAux_cons, flushAux_scc w L, flushStep_waves, updWave_self, retireRegs_scc]

/-- Flushing changes no register outside the write lists of the flushed entries. -/
theorem flushAux_regsAgree {arch : String} (w : Fin NW) {regs : List Nat} :
    ∀ (L : List (InflightOp W)) (wg : BvWorkgroupState NW W), (∀ e ∈ L, EntryOk arch e) →
    (∀ e ∈ L, RegDisj (instrWriteRegs arch e.ins) regs) →
    RegsAgree regs ((flushAux w wg L).waves w) (wg.waves w)
  | [], wg, _, _ => fun n _ => SbRegEq.refl _ n
  | e :: L, wg, hok, hd => by
      intro n hn
      have ih := flushAux_regsAgree w L (flushStep w wg e)
        (fun x hx => hok x (List.mem_cons_of_mem _ hx))
        (fun x hx => hd x (List.mem_cons_of_mem _ hx)) n hn
      refine ih.trans ?_
      rw [flushStep_waves, updWave_self]
      have he := hok e List.mem_cons_self
      exact retireRegs_sbRegEq_of_not_mem_writeRegs he.queue he.wf _ _
        (fun hm => hd e List.mem_cons_self n hm hn)

theorem flushAux_lds_frame (w : Fin NW) (a : Nat) :
    ∀ (L : List (InflightOp W)) (wg : BvWorkgroupState NW W),
    (∀ pre x post, L = pre ++ x :: post → x.result = none →
      ¬ (x.fp ((flushAux w wg pre).waves w)).ldsW a) →
    (flushAux w wg L).lds a = wg.lds a
  | [], _, _ => rfl
  | e :: L, wg, h => by
      rw [flushAux_cons, flushAux_lds_frame w a L (flushStep w wg e) (fun pre x post hL hx =>
        h (e :: pre) x post (by rw [hL]; rfl) hx)]
      unfold flushStep
      cases hr : e.result
      · exact e.perform_lds_frame wg _ a (h [] e L rfl hr)
      · rfl

theorem flushAux_hbm_frame (w : Fin NW) (a : BitVec 64) :
    ∀ (L : List (InflightOp W)) (wg : BvWorkgroupState NW W),
    (∀ pre x post, L = pre ++ x :: post → x.result = none →
      ¬ (x.fp ((flushAux w wg pre).waves w)).hbmW a) →
    (flushAux w wg L).hbm a = wg.hbm a
  | [], _, _ => rfl
  | e :: L, wg, h => by
      rw [flushAux_cons, flushAux_hbm_frame w a L (flushStep w wg e) (fun pre x post hL hx =>
        h (e :: pre) x post (by rw [hL]; rfl) hx)]
      unfold flushStep
      cases hr : e.result
      · exact e.perform_hbm_frame wg _ a (h [] e L rfl hr)
      · rfl

/-- A transformation commuting with every flush step commutes with the flush. -/
theorem flushAux_comm (w : Fin NW) (f : BvWorkgroupState NW W → BvWorkgroupState NW W)
    (P : BvWorkgroupState NW W → InflightOp W → Prop) :
    ∀ (L : List (InflightOp W)) (wg : BvWorkgroupState NW W),
    (∀ pre x post, L = pre ++ x :: post → P (flushAux w wg pre) x) →
    (∀ Y x, x ∈ L → P Y x → flushStep w (f Y) x = f (flushStep w Y x)) →
    flushAux w (f wg) L = f (flushAux w wg L)
  | [], _, _, _ => rfl
  | e :: L, wg, hP, hc => by
      rw [flushAux_cons, flushAux_cons, hc wg e List.mem_cons_self (hP [] e L rfl)]
      exact flushAux_comm w f P L (flushStep w wg e)
        (fun pre x post hL => hP (e :: pre) x post (by rw [hL]; rfl))
        (fun Y x hx => hc Y x (List.mem_cons_of_mem _ hx))

end Flush

/-! ## 3. Commutation of one flush step with the events of the wave -/

section Comm

variable {NW W : Nat}

/-- The immediate effect of a (non-memory) instruction on wave `w`. -/
def applyInstr (w : Fin NW) (ins : Cdna3Instr) (Y : BvWorkgroupState NW W) :
    BvWorkgroupState NW W :=
  applyWaveResult Y w (execBvInstr ins (waveView Y w))

/-- Retiring a stored result into wave `w`. -/
def retireAt (w : Fin NW) (ins : Cdna3Instr) (v : BvWaveState W) (Y : BvWorkgroupState NW W) :
    BvWorkgroupState NW W :=
  { Y with waves := updWave Y.waves w (retireRegs ins (Y.waves w) v) }

open Classical in
/-- Commit the memory written by a performed result `v` inside the write footprint `m`. -/
noncomputable def commitFp (m : MemFp) (v : BvWaveState W) (Y : BvWorkgroupState NW W) :
    BvWorkgroupState NW W :=
  { Y with
    hbm := fun a => if m.hbmW a then v.hbm a else Y.hbm a
    lds := fun a => if m.ldsW a then v.lds a else Y.lds a }

/-- Register part of the commutation of a retirement with a non-memory instruction. -/
theorem retire_exec_comm {arch : String} {e F : Cdna3Instr} {q : MemQueue}
    (hq : hwQueue? arch e = some q) (hwfe : instrInflightWf arch e = true)
    (hF : hwQueue? arch F = none) (hwfF : instrInflightWf arch F = true)
    (hRW : RegDisj (instrWriteRegs arch e) (instrReadRegs arch F))
    (hWW : RegDisj (instrWriteRegs arch e) (instrWriteRegs arch F))
    (res : BvWaveState W) {vA vB : BvWaveState W}
    (hA : privOfWaveState vA = retireRegs e (privOfWaveState vB) res)
    (hK : vA.kernarg = vB.kernarg) :
    retireRegs e (privOfWaveState (execBvInstr F vB)) res = privOfWaveState (execBvInstr F vA) := by
  have hfp := (execBvInstr_mem_of_hwQueue_none hF vA).2.2
  have hS : ∀ s, vA.sgprs s = (retireRegs e (privOfWaveState vB) res).sgprs s :=
    fun s => congrFun (congrArg BvWavePriv.sgprs hA) s
  have hV : ∀ l r, vA.vgprs l r = (retireRegs e (privOfWaveState vB) res).vgprs l r :=
    fun l r => congrFun (congrFun (congrArg BvWavePriv.vgprs hA) l) r
  have hAg : ∀ l r, vA.agprs l r = (retireRegs e (privOfWaveState vB) res).agprs l r :=
    fun l r => congrFun (congrFun (congrArg BvWavePriv.agprs hA) l) r
  have hC : vA.scc = vB.scc := by
    have := congrArg BvWavePriv.scc hA
    simpa [retireRegs_scc] using this
  have hra : InstrReadAgree arch F vA vB :=
    { regs := fun n hn => by
        rw [hA]
        exact retireRegs_sbRegEq_of_not_mem_writeRegs hq hwfe _ _ (fun hm => hRW n hm hn)
      scc := hC
      kernarg := hK
      ldsR := fun a h => by rw [hfp] at h; exact h.elim
      hbmR := fun a h => by rw [hfp] at h; exact h.elim }
  obtain ⟨pv, pa, ps, pc⟩ := execBvInstr_agree_preserved hwfF (instrWmmaSrcVgpr_of_wf hwfF) hra
  apply BvWavePriv.ext_fields
  · funext s
    rw [retireRegs_sgprs hq hwfe]
    split
    · next h =>
      have hm := instrWritesSgpr_mem hwfe h
      have hFs : instrWritesSgpr F s = false := by
        cases hx : instrWritesSgpr F s
        · rfl
        · exact absurd (instrWritesSgpr_mem hwfF hx) (hWW _ hm)
      simp only [privOfWaveState_sgprs]
      rw [execBvInstr_sgprs_frame F vA s hFs, hS, retireRegs_sgprs hq hwfe, ite_pos' h]
    · next h =>
      simp only [privOfWaveState_sgprs]
      refine (ps s ?_).symm
      rw [hS, retireRegs_sgprs hq hwfe, ite_neg' h]
      rfl
  · funext l r
    rw [retireRegs_vgprs hq]
    split
    · next h =>
      have hm := (instrWritesVgpr_mem hwfe h).2
      have hFs : instrWritesVgpr F r = false := by
        cases hx : instrWritesVgpr F r
        · rfl
        · exact absurd (instrWritesVgpr_mem hwfF hx).2 (hWW _ hm)
      simp only [privOfWaveState_vgprs]
      rw [execBvInstr_vgprs_frame F vA l r hFs, hV, retireRegs_vgprs hq, ite_pos' h]
    · next h =>
      simp only [privOfWaveState_vgprs]
      refine (pv l r ?_).symm
      rw [hV, retireRegs_vgprs hq, ite_neg' h]
      rfl
  · funext l r
    rw [retireRegs_agprs hq]
    split
    · next h =>
      have hm := (instrWritesAgpr_mem hwfe h).2
      have hFs : instrWritesAgpr F r = false := by
        cases hx : instrWritesAgpr F r
        · rfl
        · exact absurd (instrWritesAgpr_mem hwfF hx).2 (hWW _ hm)
      simp only [privOfWaveState_agprs]
      rw [execBvInstr_agprs_frame F vA l r hFs, hAg, retireRegs_agprs hq, ite_pos' h]
    · next h =>
      simp only [privOfWaveState_agprs]
      refine (pa l r ?_).symm
      rw [hAg, retireRegs_agprs hq, ite_neg' h]
      rfl
  · rw [retireRegs_scc]
    exact pc.symm

/-- **Commutation with a non-memory instruction.** -/
theorem flushStep_applyInstr_comm {arch : String} (w : Fin NW) {F : Cdna3Instr}
    {e : InflightOp W} (hF : hwQueue? arch F = none) (hwfF : instrInflightWf arch F = true)
    (he : EntryOk arch e)
    (hRW : RegDisj (instrWriteRegs arch e.ins) (instrReadRegs arch F))
    (hWW : RegDisj (instrWriteRegs arch e.ins) (instrWriteRegs arch F))
    (hds : readsRegsAtPerform e.ins = true →
      RegDisj (instrWriteRegs arch F) (instrReadRegs arch e.ins))
    (Y : BvWorkgroupState NW W) :
    flushStep w (applyInstr w F Y) e = applyInstr w F (flushStep w Y e) := by
  have hmem : ∀ v : BvWaveState W, (execBvInstr F v).hbm = v.hbm ∧ (execBvInstr F v).lds = v.lds :=
    fun v => ⟨(execBvInstr_mem_of_hwQueue_none hF v).1, (execBvInstr_mem_of_hwQueue_none hF v).2.1⟩
  have hagree : readsRegsAtPerform e.ins = true →
      RegsAgree (instrReadRegs arch e.ins) ((applyInstr w F Y).waves w) (Y.waves w) :=
    fun hr n hn => by
      simp only [applyInstr, applyWaveResult_waves_same]
      exact execBvInstr_sbRegEq_of_not_mem_writeRegs hwfF _ (fun hm => hds hr n hm hn)
  have hAH : ∀ Z : BvWorkgroupState NW W, (applyInstr w F Z).hbm = Z.hbm :=
    fun Z => (hmem (waveView Z w)).1
  have hAL : ∀ Z : BvWorkgroupState NW W, (applyInstr w F Z).lds = Z.lds :=
    fun Z => (hmem (waveView Z w)).2
  have hP := e.perform_sameMem (Y₁ := applyInstr w F Y) (Y₂ := Y) he (hAH Y) (hAL Y) rfl hagree
  -- the result the entry retires with is the same
  have hres : ∀ cur, retireRegs e.ins cur (e.resAt (applyInstr w F Y) ((applyInstr w F Y).waves w)) =
      retireRegs e.ins cur (e.resAt Y (Y.waves w)) := by
    intro cur
    unfold InflightOp.resAt
    cases e.result
    · exact hP.2.2 cur
    · rfl
  apply BvWorkgroupState.ext_fields
  · rw [hAH]
    cases hr : e.result with
    | some v => rw [flushStep_some hr, flushStep_some hr]; exact hAH Y
    | none => rw [flushStep_none hr, flushStep_none hr]; exact hP.1
  · rw [hAL]
    cases hr : e.result with
    | some v => rw [flushStep_some hr, flushStep_some hr]; exact hAL Y
    | none => rw [flushStep_none hr, flushStep_none hr]; exact hP.2.1
  · rw [flushStep_kernarg]
    simp only [applyInstr, applyWaveResult_kernarg, flushStep_kernarg]
  · funext u
    rw [flushStep_waves]
    by_cases hu : u = w
    · subst hu
      rw [updWave_self, hres]
      simp only [applyInstr, applyWaveResult_waves_same]
      refine retire_exec_comm he.queue he.wf hF hwfF hRW hWW _ ?_ ?_
      · simp only [privOfWaveState_waveView, flushStep_waves, updWave_self]
      · simp only [waveView_kernarg, flushStep_kernarg]
    · rw [updWave_ne _ _ hu]
      simp only [applyInstr, applyWaveResult_waves_ne _ _ hu, flushStep_waves, updWave_ne _ _ hu]

/-- **Commutation with a retirement** (of an entry with a disjoint write list). -/
theorem flushStep_retireAt_comm {arch : String} (w : Fin NW) {ins : Cdna3Instr} {q : MemQueue}
    (hq : hwQueue? arch ins = some q) (hwf : instrInflightWf arch ins = true)
    {e : InflightOp W} (he : EntryOk arch e)
    (hWW : RegDisj (instrWriteRegs arch e.ins) (instrWriteRegs arch ins))
    (hds : readsRegsAtPerform e.ins = true →
      RegDisj (instrWriteRegs arch ins) (instrReadRegs arch e.ins))
    (v : BvWaveState W) (Y : BvWorkgroupState NW W) :
    flushStep w (retireAt w ins v Y) e = retireAt w ins v (flushStep w Y e) := by
  have hagree : readsRegsAtPerform e.ins = true →
      RegsAgree (instrReadRegs arch e.ins) ((retireAt w ins v Y).waves w) (Y.waves w) :=
    fun hr n hn => by
      simp only [retireAt, updWave_self]
      exact retireRegs_sbRegEq_of_not_mem_writeRegs hq hwf _ _ (fun hm => hds hr n hm hn)
  have hP := e.perform_sameMem (Y₁ := retireAt w ins v Y) (Y₂ := Y) he rfl rfl rfl hagree
  cases hr : e.result with
  | some v' =>
    rw [flushStep_some hr, flushStep_some hr]
    refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
    funext u
    by_cases hu : u = w
    · subst hu
      simp only [retireAt, updWave_self]
      exact retireRegs_comm he.queue he.wf hq hwf hWW _ _ _
    · simp only [retireAt, updWave_ne _ _ hu]
  | none =>
    rw [flushStep_none hr, flushStep_none hr]
    apply BvWorkgroupState.ext_fields
    · exact hP.1
    · exact hP.2.1
    · rfl
    · funext u
      by_cases hu : u = w
      · subst hu
        have h2 := hP.2.2 (retireRegs ins (Y.waves u) v)
        simp only [retireAt, updWave_self] at h2 ⊢
        rw [h2]
        exact retireRegs_comm he.queue he.wf hq hwf hWW _ _ _
      · simp only [retireAt, updWave_ne _ _ hu]

open Classical in
/-- **Commutation with committing a non-conflicting performed write.** -/
theorem flushStep_commit_comm {arch : String} (w : Fin NW) {e : InflightOp W} (he : EntryOk arch e)
    (m : MemFp) (v : BvWaveState W) (Y : BvWorkgroupState NW W)
    (hnc : e.result = none → ¬ MemFp.Conflict (e.fp (Y.waves w)) m) :
    flushStep w (commitFp m v Y) e = commitFp m v (flushStep w Y e) := by
  cases hr : e.result with
  | some v' =>
    rw [flushStep_some hr, flushStep_some hr]
    rfl
  | none =>
    have hnc' := hnc hr
    have hRdL : ∀ a, (e.fp (Y.waves w)).ldsR a → ¬ m.ldsW a :=
      fun a h hm => hnc' (Or.inr (Or.inl ⟨a, hm, h⟩))
    have hWdL : ∀ a, (e.fp (Y.waves w)).ldsW a → ¬ m.ldsW a :=
      fun a h hm => hnc' (Or.inl ⟨a, h, Or.inr hm⟩)
    have hRdH : ∀ a, (e.fp (Y.waves w)).hbmR a → ¬ m.hbmW a :=
      fun a h hm => hnc' (Or.inr (Or.inr (Or.inr ⟨a, hm, h⟩)))
    have hWdH : ∀ a, (e.fp (Y.waves w)).hbmW a → ¬ m.hbmW a :=
      fun a h hm => hnc' (Or.inr (Or.inr (Or.inl ⟨a, h, Or.inr hm⟩)))
    obtain ⟨pR, mL, mH⟩ := e.perform_agreeMem (Y₁ := commitFp m v Y) (Y₂ := Y)
      (c₁ := Y.waves w) (c₂ := Y.waves w) he rfl (fun _ => ⟨fun n _ => SbRegEq.refl _ n, rfl⟩)
      (fun a h => by simp [commitFp, hRdL a h]) (fun a h => by simp [commitFp, hRdH a h])
    rw [flushStep_none hr, flushStep_none hr]
    apply BvWorkgroupState.ext_fields
    · funext a
      show (e.perform (commitFp m v Y) (Y.waves w)).hbm a =
        if m.hbmW a then v.hbm a else (e.perform Y (Y.waves w)).hbm a
      by_cases hm : m.hbmW a
      · rw [e.perform_hbm_frame _ _ a (fun h => hWdH a h hm)]
        simp [commitFp, hm]
      · rw [ite_neg' hm]
        by_cases hw : (e.fp (Y.waves w)).hbmW a
        · exact mH a hw
        · rw [e.perform_hbm_frame _ _ a hw, e.perform_hbm_frame _ _ a hw]
          simp [commitFp, hm]
    · funext a
      show (e.perform (commitFp m v Y) (Y.waves w)).lds a =
        if m.ldsW a then v.lds a else (e.perform Y (Y.waves w)).lds a
      by_cases hm : m.ldsW a
      · rw [e.perform_lds_frame _ _ a (fun h => hWdL a h hm)]
        simp [commitFp, hm]
      · rw [ite_neg' hm]
        by_cases hw : (e.fp (Y.waves w)).ldsW a
        · exact mL a hw
        · rw [e.perform_lds_frame _ _ a hw, e.perform_lds_frame _ _ a hw]
          simp [commitFp, hm]
    · rfl
    · show updWave Y.waves w (retireRegs e.ins (Y.waves w) (e.perform (commitFp m v Y) (Y.waves w))) =
        updWave Y.waves w (retireRegs e.ins (Y.waves w) (e.perform Y (Y.waves w)))
      rw [pR]

open Classical in
/-- **The performed entry.** Retiring the stored result on the committed memory is flushing the
unperformed entry, provided the flush state agrees with the performing state on what the entry
reads. -/
theorem flushStep_commit_performed {arch : String} (w : Fin NW) {e : InflightOp W}
    (he : EntryOk arch e) (hres : e.result = none) (wg X : BvWorkgroupState NW W)
    (hR : readsRegsAtPerform e.ins = true →
      RegsAgree (instrReadRegs arch e.ins) (wg.waves w) (X.waves w))
    (hC : (wg.waves w).scc = (X.waves w).scc) (hK : wg.kernarg = X.kernarg)
    (hLr : ∀ a, (e.fp (wg.waves w)).ldsR a → wg.lds a = X.lds a)
    (hHr : ∀ a, (e.fp (wg.waves w)).hbmR a → wg.hbm a = X.hbm a) :
    flushStep w (commitFp (e.fp (wg.waves w)) (e.perform wg (wg.waves w)) X)
        { e with result := some (e.perform wg (wg.waves w)) } = flushStep w X e := by
  obtain ⟨pR, mL, mH⟩ := e.perform_agreeMem (Y₁ := wg) (Y₂ := X) he hK (fun h => ⟨hR h, hC⟩)
    hLr hHr
  have hfp : e.fp (X.waves w) = e.fp (wg.waves w) :=
    e.fp_congr he (fun h => (hR h).symm')
  rw [flushStep_some rfl, flushStep_none hres]
  apply BvWorkgroupState.ext_fields
  · funext a
    show (if (e.fp (wg.waves w)).hbmW a then (e.perform wg (wg.waves w)).hbm a else X.hbm a) =
      (e.perform X (X.waves w)).hbm a
    by_cases hm : (e.fp (wg.waves w)).hbmW a
    · rw [ite_pos' hm]; exact mH a hm
    · rw [ite_neg' hm, e.perform_hbm_frame _ _ a (by rw [hfp]; exact hm)]
  · funext a
    show (if (e.fp (wg.waves w)).ldsW a then (e.perform wg (wg.waves w)).lds a else X.lds a) =
      (e.perform X (X.waves w)).lds a
    by_cases hm : (e.fp (wg.waves w)).ldsW a
    · rw [ite_pos' hm]; exact mL a hm
    · rw [ite_neg' hm, e.perform_lds_frame _ _ a (by rw [hfp]; exact hm)]
  · rfl
  · show updWave X.waves w (retireRegs e.ins (X.waves w) (e.perform wg (wg.waves w))) =
      updWave X.waves w (retireRegs e.ins (X.waves w) (e.perform X (X.waves w)))
    rw [pR]

/-- **Environment writes.** Flushing from two states that differ only in memory outside the read
footprints of the unperformed entries gives the same registers. -/
theorem flushAux_env {arch : String} (w : Fin NW) (Al : Nat → Prop) (Ah : BitVec 64 → Prop) :
    ∀ (L : List (InflightOp W)) (Y₁ Y₂ : BvWorkgroupState NW W),
    (∀ e ∈ L, EntryOk arch e) → Y₁.waves = Y₂.waves → Y₁.kernarg = Y₂.kernarg →
    (∀ a, Al a → Y₁.lds a = Y₂.lds a) → (∀ a, Ah a → Y₁.hbm a = Y₂.hbm a) →
    (∀ pre x post, L = pre ++ x :: post → x.result = none →
      (∀ a, (x.fp ((flushAux w Y₁ pre).waves w)).ldsR a → Al a) ∧
      (∀ a, (x.fp ((flushAux w Y₁ pre).waves w)).hbmR a → Ah a)) →
    (flushAux w Y₁ L).waves = (flushAux w Y₂ L).waves ∧
      (flushAux w Y₁ L).kernarg = (flushAux w Y₂ L).kernarg ∧
      (∀ a, Al a → (flushAux w Y₁ L).lds a = (flushAux w Y₂ L).lds a) ∧
      (∀ a, Ah a → (flushAux w Y₁ L).hbm a = (flushAux w Y₂ L).hbm a)
  | [], _, _, _, hW, hK, hL, hH, _ => ⟨hW, hK, hL, hH⟩
  | e :: L, Y₁, Y₂, hok, hW, hK, hL, hH, hfp => by
      have he := hok e List.mem_cons_self
      have hfp0 : (e.result = none →
          (∀ a, (e.fp (Y₁.waves w)).ldsR a → Al a) ∧ (∀ a, (e.fp (Y₁.waves w)).hbmR a → Ah a)) :=
        fun hr => hfp [] e L rfl hr
      have hc : Y₁.waves w = Y₂.waves w := by rw [hW]
      have step : (flushStep w Y₁ e).waves = (flushStep w Y₂ e).waves ∧
          (flushStep w Y₁ e).kernarg = (flushStep w Y₂ e).kernarg ∧
          (∀ a, Al a → (flushStep w Y₁ e).lds a = (flushStep w Y₂ e).lds a) ∧
          (∀ a, Ah a → (flushStep w Y₁ e).hbm a = (flushStep w Y₂ e).hbm a) := by
        cases hr : e.result with
        | some v =>
          rw [flushStep_some hr, flushStep_some hr]
          exact ⟨by simp only [hW], hK, hL, hH⟩
        | none =>
          obtain ⟨hRl, hRh⟩ := hfp0 hr
          obtain ⟨pR, mL, mH⟩ := e.perform_agreeMem (Y₁ := Y₁) (Y₂ := Y₂) (c₁ := Y₁.waves w)
            (c₂ := Y₂.waves w) he hK (fun _ => ⟨by rw [hc]; exact fun n _ => SbRegEq.refl _ n,
              by rw [hc]⟩) (fun a h => hL a (hRl a h)) (fun a h => hRh a h |> hH a)
          rw [flushStep_none hr, flushStep_none hr]
          refine ⟨?_, hK, fun a ha => ?_, fun a ha => ?_⟩
          · show updWave Y₁.waves w (retireRegs e.ins (Y₁.waves w) (e.perform Y₁ (Y₁.waves w))) =
              updWave Y₂.waves w (retireRegs e.ins (Y₂.waves w) (e.perform Y₂ (Y₂.waves w)))
            rw [pR, hW]
          · show (e.perform Y₁ (Y₁.waves w)).lds a = (e.perform Y₂ (Y₂.waves w)).lds a
            by_cases hw : (e.fp (Y₁.waves w)).ldsW a
            · exact mL a hw
            · rw [e.perform_lds_frame _ _ a hw, e.perform_lds_frame _ _ a (by rw [← hc]; exact hw)]
              exact hL a ha
          · show (e.perform Y₁ (Y₁.waves w)).hbm a = (e.perform Y₂ (Y₂.waves w)).hbm a
            by_cases hw : (e.fp (Y₁.waves w)).hbmW a
            · exact mH a hw
            · rw [e.perform_hbm_frame _ _ a hw, e.perform_hbm_frame _ _ a (by rw [← hc]; exact hw)]
              exact hH a ha
      obtain ⟨s1, s2, s3, s4⟩ := step
      exact flushAux_env w Al Ah L _ _ (fun x hx => hok x (List.mem_cons_of_mem _ hx)) s1 s2 s3 s4
        (fun pre x post hL' hx => hfp (e :: pre) x post (by rw [hL']; rfl) hx)

end Comm

/-! ## 4. The scoreboard queues embed the in-flight list -/

section Scoreboard

variable {W : Nat}

/-- The scoreboard queue entry `stepNext` appends when `ins` issues. -/
def pendOpOf (arch : String) (ins : Cdna3Instr) : PendingOp :=
  match ins.toSbOpFor arch with
  | .issueVm _ wr h => { writtenRegs := wr, writesLds := false, writesHbm := h }
  | .issueVmLds _ => { writtenRegs := [], writesLds := true, writesHbm := false }
  | .issueVs _ => { writtenRegs := [], writesLds := false, writesHbm := true }
  | .issueLgkm r wr _ wl =>
      { writtenRegs := wr, writesLds := wl, writesHbm := false,
        ldsReadRegs := if wl then r else [] }
  | _ => default

/-- Append an entry to queue `q`. -/
def pushQ (q : MemQueue) (Q : ScoreboardState) (op : PendingOp) : ScoreboardState :=
  match q with
  | .vm => { Q with vmQueue := Q.vmQueue ++ [op] }
  | .lgkm => { Q with lgkmQueue := Q.lgkmQueue ++ [op] }
  | .vs => { Q with vsQueue := Q.vsQueue ++ [op] }

/-- The scoreboard queue modelling hardware queue `q`. -/
def queueOf (q : MemQueue) (Q : ScoreboardState) : List PendingOp :=
  match q with
  | .vm => Q.vmQueue
  | .lgkm => Q.lgkmQueue
  | .vs => Q.vsQueue

omit [OpLean.Lang.HwFp] in
/-- Memory instructions are scoreboard issue events of the matching queue. -/
theorem sbOp_of_hwQueue {arch : String} {ins : Cdna3Instr} {q : MemQueue}
    (hq : hwQueue? arch ins = some q) (hwf : instrInflightWf arch ins = true) :
    (q = .vm ∧ ∃ r wr h, ins.toSbOpFor arch = .issueVm r wr h) ∨
    (q = .vm ∧ ∃ r, ins.toSbOpFor arch = .issueVmLds r) ∨
    (q = .vs ∧ ∃ r, ins.toSbOpFor arch = .issueVs r) ∨
    (q = .lgkm ∧ ∃ r wr rl wl, ins.toSbOpFor arch = .issueLgkm r wr rl wl) := by
  cases ins <;> simp only [hwQueue?, reduceCtorEq] at hq <;>
    simp only [Cdna3Instr.toSbOpFor, instrInflightWf, Bool.and_eq_true, bne_iff_ne, ne_eq] at hwf ⊢ <;>
    (try split at hq) <;> (try split) <;>
    simp_all

omit [OpLean.Lang.HwFp] in
/-- Non-memory, non-synchronisation instructions are `valuOrMfma` events. -/
theorem sbOp_of_nonMem {arch : String} {ins : Cdna3Instr} (hq : hwQueue? arch ins = none)
    (hs : isSyncInstr ins = false) : ∃ r wr, ins.toSbOpFor arch = .valuOrMfma r wr := by
  cases ins <;> simp_all [hwQueue?, isSyncInstr, Cdna3Instr.toSbOpFor] <;> (try split at hq) <;>
    simp_all

omit [OpLean.Lang.HwFp] in
theorem stepNext_nonMem {arch : String} {ins : Cdna3Instr} (hq : hwQueue? arch ins = none)
    (hs : isSyncInstr ins = false) (Q : ScoreboardState) : stepNext Q (ins.toSbOpFor arch) = Q := by
  obtain ⟨r, wr, h⟩ := sbOp_of_nonMem hq hs
  rw [h]; rfl

omit [OpLean.Lang.HwFp] in
theorem hwQueue_of_ctrl {arch : String} {ins : Cdna3Instr} (h : isCtrlInstr ins = true) :
    hwQueue? arch ins = none ∧ isSyncInstr ins = false := by
  cases ins <;> simp_all [isCtrlInstr, hwQueue?, isSyncInstr]

omit [OpLean.Lang.HwFp] in
theorem stepNext_issue {arch : String} {ins : Cdna3Instr} {q : MemQueue}
    (hq : hwQueue? arch ins = some q) (hwf : instrInflightWf arch ins = true) (Q : ScoreboardState) :
    stepNext Q (ins.toSbOpFor arch) = pushQ q Q (pendOpOf arch ins) := by
  rcases sbOp_of_hwQueue hq hwf with ⟨rfl, r, wr, h, hop⟩ | ⟨rfl, r, hop⟩ | ⟨rfl, r, hop⟩ |
      ⟨rfl, r, wr, rl, wl, hop⟩ <;>
    simp [stepNext, pushQ, pendOpOf, hop]

omit [OpLean.Lang.HwFp] in
theorem pendOpOf_writtenRegs {arch : String} {ins : Cdna3Instr} {q : MemQueue}
    (hq : hwQueue? arch ins = some q) (hwf : instrInflightWf arch ins = true) :
    (pendOpOf arch ins).writtenRegs = instrWriteRegs arch ins := by
  rcases sbOp_of_hwQueue hq hwf with ⟨rfl, r, wr, h, hop⟩ | ⟨rfl, r, hop⟩ | ⟨rfl, r, hop⟩ |
      ⟨rfl, r, wr, rl, wl, hop⟩ <;>
    simp [pendOpOf, instrWriteRegs, sbWriteRegs, hop]

omit [OpLean.Lang.HwFp] in
theorem pendOpOf_ldsReadRegs {arch : String} {ins : Cdna3Instr}
    (h : readsRegsAtPerform ins = true) :
    (pendOpOf arch ins).ldsReadRegs = instrReadRegs arch ins := by
  cases ins <;> simp_all [readsRegsAtPerform, pendOpOf, Cdna3Instr.toSbOpFor, instrReadRegs,
    sbReadRegs]

omit [OpLean.Lang.HwFp] in
theorem hwQueue_of_readsRegsAtPerform {arch : String} {ins : Cdna3Instr}
    (h : readsRegsAtPerform ins = true) : hwQueue? arch ins = some .lgkm := by
  cases ins <;> simp_all [readsRegsAtPerform, hwQueue?]

omit [OpLean.Lang.HwFp] in
theorem hwQueue_of_smem {arch : String} {ins : Cdna3Instr}
    (h : isSmemInstr ins = true) : hwQueue? arch ins = some .lgkm := by
  cases ins <;> simp_all [isSmemInstr, hwQueue?]

omit [OpLean.Lang.HwFp] in
theorem pendOpOf_smem {arch : String} {ins : Cdna3Instr} (h : isSmemInstr ins = true)
    (hs : instrSLoadWf ins = true) : pendingHasSmem (pendOpOf arch ins) = true := by
  cases ins <;> simp_all [isSmemInstr, instrSLoadWf, pendOpOf, Cdna3Instr.toSbOpFor,
    pendingHasSmem]
  exact ⟨0, hs, by omega⟩

omit [OpLean.Lang.HwFp] in
/-- The registers a `ds_write` reads at perform are VGPR/AGPR encodings (below `2000`). -/
theorem readRegs_lt_of_readsRegsAtPerform {arch : String} {ins : Cdna3Instr}
    (h : readsRegsAtPerform ins = true) (hwf : instrInflightWf arch ins = true) :
    ∀ n ∈ instrReadRegs arch ins, n < sbSgprOffset := by
  cases ins <;> simp only [readsRegsAtPerform, reduceCtorEq] at h
  case dsWrite w addr src off =>
    obtain ⟨kind, base, cnt⟩ := src
    simp only [instrInflightWf, GRegSpan.vecWf, GRegSpan.sbWf, Bool.and_eq_true,
      decide_eq_true_eq, bne_iff_ne, ne_eq] at hwf
    intro n hn
    simp only [instrReadRegs, Cdna3Instr.toSbOpFor, sbReadRegs, List.mem_cons,
      GRegSpan.toSbRegs, List.mem_map, List.mem_range] at hn
    rcases hn with rfl | ⟨i, hi, rfl⟩
    · omega
    · cases kind <;> simp_all <;> omega

/-- The entries of queue `q` of an in-flight list, as scoreboard entries. -/
def pendKeys (arch : String) (q : MemQueue) (pend : List (InflightOp W)) : List PendingOp :=
  (pend.filter (fun e => e.queue == q)).map (fun e => pendOpOf arch e.ins)

omit [OpLean.Lang.HwFp] in
theorem mem_pendKeys {arch : String} {q : MemQueue} {pend : List (InflightOp W)} {x : PendingOp} :
    x ∈ pendKeys arch q pend ↔ ∃ e ∈ pend, e.queue = q ∧ pendOpOf arch e.ins = x := by
  simp [pendKeys, and_assoc]

omit [OpLean.Lang.HwFp] in
theorem queueCount_eq (arch : String) (q : MemQueue) (pend : List (InflightOp W)) :
    queueCount q pend = (pendKeys arch q pend).length := by
  simp [queueCount, pendKeys]

/-- **Embedding.** The in-flight entries of each queue are the newest entries of the
scoreboard queue (`vm`, `vs`; `lgkm` while it holds no SMEM entry), and the `lgkm` entries are
always among the `lgkm` queue's entries. -/
structure Embed (arch : String) (Q : ScoreboardState) (pend : List (InflightOp W)) : Prop where
  vm : ∃ pre, Q.vmQueue = pre ++ pendKeys arch .vm pend
  vs : ∃ pre, Q.vsQueue = pre ++ pendKeys arch .vs pend
  lgkm : queueHasSmem Q.lgkmQueue = false → ∃ pre, Q.lgkmQueue = pre ++ pendKeys arch .lgkm pend
  lgkmMem : ∀ x ∈ pendKeys arch .lgkm pend, x ∈ Q.lgkmQueue

omit [OpLean.Lang.HwFp] in
theorem Embed.empty (arch : String) : Embed (W := W) arch ⟨[], [], []⟩ [] :=
  ⟨⟨[], rfl⟩, ⟨[], rfl⟩, fun _ => ⟨[], rfl⟩, fun _ h => by simp [pendKeys] at h⟩

omit [OpLean.Lang.HwFp] in
theorem Embed.mem_queue {arch : String} {Q : ScoreboardState} {pend : List (InflightOp W)}
    (h : Embed arch Q pend) {e : InflightOp W} (he : e ∈ pend) :
    pendOpOf arch e.ins ∈ queueOf e.queue Q := by
  have hk : ∀ q, e.queue = q → pendOpOf arch e.ins ∈ pendKeys arch q pend :=
    fun q hq => mem_pendKeys.2 ⟨e, he, hq, rfl⟩
  cases hq : e.queue
  · obtain ⟨pre, hp⟩ := h.vm
    simp only [queueOf, hp]
    exact List.mem_append_right _ (hk _ hq)
  · exact h.lgkmMem _ (hk _ hq)
  · obtain ⟨pre, hp⟩ := h.vs
    simp only [queueOf, hp]
    exact List.mem_append_right _ (hk _ hq)

omit [OpLean.Lang.HwFp] in
theorem Embed.hasSmem {arch : String} {Q : ScoreboardState} {pend : List (InflightOp W)}
    (h : Embed arch Q pend) {e : InflightOp W} (he : e ∈ pend) (hok : EntryOk arch e)
    (hs : isSmemInstr e.ins = true) : queueHasSmem Q.lgkmQueue = true := by
  have hq : e.queue = .lgkm := by
    have := hok.queue; rw [hwQueue_of_smem hs] at this; exact (Option.some.inj this).symm
  have hm := h.mem_queue he
  rw [hq] at hm
  exact List.any_eq_true.2 ⟨_, hm, pendOpOf_smem hs hok.sload⟩

omit [OpLean.Lang.HwFp] in
theorem not_mem_of_regPendingIn {r : Nat} {q : List PendingOp} (h : regPendingIn r q = false)
    {op : PendingOp} (hop : op ∈ q) : r ∉ op.writtenRegs := by
  intro hr
  have : regPendingIn r q = true :=
    List.any_eq_true.2 ⟨op, hop, List.any_eq_true.2 ⟨r, hr, by simp⟩⟩
  rw [h] at this
  exact Bool.false_ne_true this

omit [OpLean.Lang.HwFp] in
theorem Embed.disj_any {arch : String} {Q : ScoreboardState} {pend : List (InflightOp W)}
    (hE : Embed arch Q pend) (hok : ∀ e ∈ pend, EntryOk arch e) {regs : List Nat}
    (h : anyRegPending regs Q = false) :
    ∀ e ∈ pend, RegDisj (instrWriteRegs arch e.ins) regs := by
  intro e he n hnW hnR
  have hx := List.any_eq_false.1 h n hnR
  simp only [Bool.or_eq_true, not_or, Bool.not_eq_true] at hx
  have hmq := hE.mem_queue he
  rw [← pendOpOf_writtenRegs (hok e he).queue (hok e he).wf] at hnW
  cases hqe : e.queue <;> rw [hqe] at hmq <;> simp only [queueOf] at hmq
  · exact not_mem_of_regPendingIn hx.1.1 hmq hnW
  · exact not_mem_of_regPendingIn hx.1.2 hmq hnW
  · exact not_mem_of_regPendingIn hx.2 hmq hnW

omit [OpLean.Lang.HwFp] in
theorem Embed.disj_nonVm {arch : String} {Q : ScoreboardState} {pend : List (InflightOp W)}
    (hE : Embed arch Q pend) (hok : ∀ e ∈ pend, EntryOk arch e) {regs : List Nat}
    (h : nonVmRegPending regs Q = false) :
    ∀ e ∈ pend, e.queue ≠ .vm → RegDisj (instrWriteRegs arch e.ins) regs := by
  intro e he hv n hnW hnR
  have hx := List.any_eq_false.1 h n hnR
  simp only [Bool.or_eq_true, not_or, Bool.not_eq_true] at hx
  have hmq := hE.mem_queue he
  rw [← pendOpOf_writtenRegs (hok e he).queue (hok e he).wf] at hnW
  cases hqe : e.queue <;> rw [hqe] at hmq <;> simp only [queueOf] at hmq
  · exact hv hqe
  · exact not_mem_of_regPendingIn hx.1 hmq hnW
  · exact not_mem_of_regPendingIn hx.2 hmq hnW

omit [OpLean.Lang.HwFp] in
theorem Embed.disj_lds {arch : String} {Q : ScoreboardState} {pend : List (InflightOp W)}
    (hE : Embed arch Q pend) (hok : ∀ e ∈ pend, EntryOk arch e) {regs : List Nat}
    (h : ldsReadRegPending regs Q = false) :
    ∀ e ∈ pend, readsRegsAtPerform e.ins = true →
      RegDisj regs (instrReadRegs arch e.ins) := by
  intro e he hr n hn hnR
  have hlt := readRegs_lt_of_readsRegsAtPerform hr (hok e he).wf n hnR
  have hq : e.queue = .lgkm := by
    have := (hok e he).queue
    rw [hwQueue_of_readsRegsAtPerform hr] at this
    exact (Option.some.inj this).symm
  have hmq := hE.mem_queue he
  rw [hq] at hmq
  have hx := List.any_eq_false.1 h n hn
  apply hx
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  refine ⟨hlt, List.any_eq_true.2 ⟨_, hmq, ?_⟩⟩
  rw [pendOpOf_ldsReadRegs hr]
  exact List.any_eq_true.2 ⟨n, hnR, by simp⟩

/-- Pairwise conditions between an older entry `a` and a younger entry `b` of a wave's in-flight
list: write lists disjoint unless both are `vm` entries (in-order writeback), `b` reads nothing `a`
writes, and `b` writes nothing a `ds_write` `a` still reads. -/
structure PairOk (arch : String) (a b : InflightOp W) : Prop where
  ww : RegDisj (instrWriteRegs arch a.ins) (instrWriteRegs arch b.ins) ∨
    (a.queue = .vm ∧ b.queue = .vm)
  wr : RegDisj (instrWriteRegs arch a.ins) (instrReadRegs arch b.ins)
  rw : readsRegsAtPerform a.ins = true →
    RegDisj (instrWriteRegs arch b.ins) (instrReadRegs arch a.ins)

omit [OpLean.Lang.HwFp] in
theorem regDisj_nil (l : List Nat) : RegDisj [] l := fun _ h => by simp at h

omit [OpLean.Lang.HwFp] in
theorem regDisj_nil_right (l : List Nat) : RegDisj l [] := fun _ _ h => by simp at h

omit [OpLean.Lang.HwFp] in
/-- `stepSafe` at the issue of a memory instruction gives the pairwise conditions with every
entry still in flight. -/
theorem pairOk_new {arch : String} {Q : ScoreboardState} {pend : List (InflightOp W)}
    (hE : Embed arch Q pend) (hok : ∀ e ∈ pend, EntryOk arch e) {x : InflightOp W}
    (hx : EntryOk arch x) (hs : stepSafe Q (x.ins.toSbOpFor arch) = true) :
    ∀ e ∈ pend, PairOk arch e x := by
  intro e he
  have hs' : stepRegSafe Q (x.ins.toSbOpFor arch) = true ∧
      stepLdsSafe Q (x.ins.toSbOpFor arch) = true := by
    simpa [stepSafe] using hs
  rcases sbOp_of_hwQueue hx.queue hx.wf with ⟨hq, r, wr, h, hop⟩ | ⟨hq, r, hop⟩ | ⟨hq, r, hop⟩ |
      ⟨hq, r, wr, rl, wl, hop⟩
  · have eR : instrReadRegs arch x.ins = r := by simp [instrReadRegs, hop, sbReadRegs]
    have eW : instrWriteRegs arch x.ins = wr := by simp [instrWriteRegs, hop, sbWriteRegs]
    rw [hop] at hs'
    simp only [stepRegSafe, stepLdsSafe, Bool.and_eq_true, Bool.not_eq_true'] at hs'
    obtain ⟨⟨hR, hW⟩, hL⟩ := hs'
    refine ⟨?_, ?_, ?_⟩
    · by_cases hv : e.queue = .vm
      · exact Or.inr ⟨hv, hq⟩
      · exact Or.inl (by rw [eW]; exact hE.disj_nonVm hok hW e he hv)
    · rw [eR]; exact hE.disj_any hok hR e he
    · intro hr; rw [eW]; exact hE.disj_lds hok hL e he hr
  · have eR : instrReadRegs arch x.ins = r := by simp [instrReadRegs, hop, sbReadRegs]
    have eW : instrWriteRegs arch x.ins = [] := by simp [instrWriteRegs, hop, sbWriteRegs]
    rw [hop] at hs'
    simp only [stepRegSafe, Bool.not_eq_true'] at hs'
    exact ⟨Or.inl (by rw [eW]; exact regDisj_nil_right _),
      by rw [eR]; exact hE.disj_any hok hs'.1 e he, fun _ => by rw [eW]; exact regDisj_nil _⟩
  · have eR : instrReadRegs arch x.ins = r := by simp [instrReadRegs, hop, sbReadRegs]
    have eW : instrWriteRegs arch x.ins = [] := by simp [instrWriteRegs, hop, sbWriteRegs]
    rw [hop] at hs'
    simp only [stepRegSafe, Bool.not_eq_true'] at hs'
    exact ⟨Or.inl (by rw [eW]; exact regDisj_nil_right _),
      by rw [eR]; exact hE.disj_any hok hs'.1 e he, fun _ => by rw [eW]; exact regDisj_nil _⟩
  · have eR : instrReadRegs arch x.ins = r := by simp [instrReadRegs, hop, sbReadRegs]
    have eW : instrWriteRegs arch x.ins = wr := by simp [instrWriteRegs, hop, sbWriteRegs]
    have hNoTag : wr.filter (· != kSbSmemNoDstTag) = wr := by
      apply List.filter_eq_self.2
      intro a ha
      have hlt : a < kSbSmemNoDstTag := by
        have hwf := hx.wf
        cases hxi : x.ins with
        | dsRead w vdst addr off =>
          rw [hxi] at hop hwf
          simp only [Cdna3Instr.toSbOpFor, SbOp.issueLgkm.injEq] at hop
          rcases hop with ⟨_, rfl, _, _⟩
          simp only [instrInflightWf, GRegSpan.vecWf, GRegSpan.sbWf, Bool.and_eq_true, bne_iff_ne,
            decide_eq_true_eq] at hwf
          simp only [GRegSpan.toSbRegs, List.mem_map, List.mem_range] at ha
          rcases ha with ⟨i, hi, rfl⟩
          cases hk : vdst.kind <;> simp_all [kSbSmemNoDstTag] <;> omega
        | dsWrite w addr src off =>
          rw [hxi] at hop; simp only [Cdna3Instr.toSbOpFor, SbOp.issueLgkm.injEq] at hop
          rcases hop with ⟨_, rfl, _, _⟩; cases ha
        | dsSwizzle vdst addr off =>
          rw [hxi] at hop hwf
          simp only [Cdna3Instr.toSbOpFor, SbOp.issueLgkm.injEq] at hop
          rcases hop with ⟨_, rfl, _, _⟩
          simp only [instrInflightWf, GRegSpan.vecWf, GRegSpan.sbWf, Bool.and_eq_true, bne_iff_ne,
            decide_eq_true_eq] at hwf
          simp only [GRegSpan.toSbRegs, List.mem_map, List.mem_range] at ha
          rcases ha with ⟨i, hi, rfl⟩
          cases hk : vdst.kind <;> simp_all [kSbSmemNoDstTag] <;> omega
        | sLoad count sdst sbase off =>
          rw [hxi] at hop hwf
          simp only [Cdna3Instr.toSbOpFor, SbOp.issueLgkm.injEq] at hop
          rcases hop with ⟨_, rfl, _, _⟩
          simp only [instrInflightWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
          simp only [List.mem_map, List.mem_range] at ha
          rcases ha with ⟨i, hi, rfl⟩
          simp only [kSbSmemNoDstTag]; omega
        | _ =>
          rw [hxi] at hop
          simp only [Cdna3Instr.toSbOpFor] at hop
          (try split at hop) <;> cases hop
      simp [bne_iff_ne]; omega
    rw [hop] at hs'
    simp only [stepRegSafe, stepLdsSafe, hNoTag, Bool.and_eq_true, Bool.not_eq_true'] at hs'
    obtain ⟨⟨hR, hW⟩, -, hL⟩ := hs'
    exact ⟨Or.inl (by rw [eW]; exact hE.disj_any hok hW e he),
      by rw [eR]; exact hE.disj_any hok hR e he,
      fun hr => by rw [eW]; exact hE.disj_lds hok hL e he hr⟩

omit [OpLean.Lang.HwFp] in
/-- `stepSafe` at a non-memory instruction: it neither reads nor writes a register pending in
flight, nor overwrites a register a pending `ds_write` still reads. -/
theorem nonMem_disj {arch : String} {Q : ScoreboardState} {pend : List (InflightOp W)}
    (hE : Embed arch Q pend) (hok : ∀ e ∈ pend, EntryOk arch e) {F : Cdna3Instr}
    (hF : hwQueue? arch F = none) (hsync : isSyncInstr F = false)
    (hs : stepSafe Q (F.toSbOpFor arch) = true) :
    ∀ e ∈ pend, RegDisj (instrWriteRegs arch e.ins) (instrReadRegs arch F) ∧
      RegDisj (instrWriteRegs arch e.ins) (instrWriteRegs arch F) ∧
      (readsRegsAtPerform e.ins = true →
        RegDisj (instrWriteRegs arch F) (instrReadRegs arch e.ins)) := by
  intro e he
  obtain ⟨r, wr, hop⟩ := sbOp_of_nonMem hF hsync
  have eR : instrReadRegs arch F = r := by simp [instrReadRegs, hop, sbReadRegs]
  have eW : instrWriteRegs arch F = wr := by simp [instrWriteRegs, hop, sbWriteRegs]
  rw [hop] at hs
  simp only [stepSafe, stepRegSafe, stepLdsSafe, Bool.and_eq_true, Bool.not_eq_true'] at hs
  obtain ⟨⟨hR, hW⟩, hL⟩ := hs
  exact ⟨by rw [eR]; exact hE.disj_any hok hR e he, by rw [eW]; exact hE.disj_any hok hW e he,
    fun hr => by rw [eW]; exact hE.disj_lds hok hL e he hr⟩

/-! ### Embedding along the events -/

omit [OpLean.Lang.HwFp] in
theorem pendKeys_append_same {arch : String} {q : MemQueue} (pend : List (InflightOp W))
    {x : InflightOp W} (hx : x.queue = q) :
    pendKeys arch q (pend ++ [x]) = pendKeys arch q pend ++ [pendOpOf arch x.ins] := by
  simp [pendKeys, List.filter_append, hx]

omit [OpLean.Lang.HwFp] in
theorem pendKeys_append_other {arch : String} {q : MemQueue} (pend : List (InflightOp W))
    {x : InflightOp W} (hx : x.queue ≠ q) :
    pendKeys arch q (pend ++ [x]) = pendKeys arch q pend := by
  simp [pendKeys, List.filter_append, hx]

omit [OpLean.Lang.HwFp] in
theorem Embed.issue {arch : String} {Q : ScoreboardState} {pend : List (InflightOp W)}
    (hE : Embed arch Q pend) (x : InflightOp W) :
    Embed arch (pushQ x.queue Q (pendOpOf arch x.ins)) (pend ++ [x]) := by
  obtain ⟨⟨pv, hv⟩, ⟨ps, hs⟩, hl, hm⟩ := hE
  cases hq : x.queue
  · refine ⟨⟨pv, ?_⟩, ⟨ps, ?_⟩, ?_, ?_⟩
    · simp [pushQ, hv, pendKeys_append_same pend hq]
    · simp [pushQ, hs, pendKeys_append_other pend (x := x) (q := .vs) (by simp [hq])]
    · simpa [pushQ, pendKeys_append_other pend (x := x) (q := .lgkm) (by simp [hq])] using hl
    · simpa [pushQ, pendKeys_append_other pend (x := x) (q := .lgkm) (by simp [hq])] using hm
  · refine ⟨⟨pv, ?_⟩, ⟨ps, ?_⟩, ?_, ?_⟩
    · simp [pushQ, hv, pendKeys_append_other pend (x := x) (q := .vm) (by simp [hq])]
    · simp [pushQ, hs, pendKeys_append_other pend (x := x) (q := .vs) (by simp [hq])]
    · intro h
      simp only [pushQ, queueHasSmem, List.any_append, Bool.or_eq_false_iff] at h
      obtain ⟨pl, hpl⟩ := hl h.1
      exact ⟨pl, by simp [pushQ, hpl, pendKeys_append_same pend hq]⟩
    · intro y hy
      rw [pendKeys_append_same pend hq] at hy
      simp only [pushQ, List.mem_append, List.mem_singleton] at hy ⊢
      rcases hy with hy | hy
      · exact Or.inl (hm y hy)
      · exact Or.inr hy
  · refine ⟨⟨pv, ?_⟩, ⟨ps, ?_⟩, ?_, ?_⟩
    · simp [pushQ, hv, pendKeys_append_other pend (x := x) (q := .vm) (by simp [hq])]
    · simp [pushQ, hs, pendKeys_append_same pend hq]
    · simpa [pushQ, pendKeys_append_other pend (x := x) (q := .lgkm) (by simp [hq])] using hl
    · simpa [pushQ, pendKeys_append_other pend (x := x) (q := .lgkm) (by simp [hq])] using hm

omit [OpLean.Lang.HwFp] in
theorem pendKeys_mid {arch : String} {q : MemQueue} (pre post : List (InflightOp W))
    {e e' : InflightOp W} (hi : e'.ins = e.ins) (hq : e'.queue = e.queue) :
    pendKeys arch q (pre ++ e' :: post) = pendKeys arch q (pre ++ e :: post) := by
  simp only [pendKeys, List.filter_append, List.filter_cons, hq, List.map_append]
  split <;> simp [hi]

omit [OpLean.Lang.HwFp] in
theorem Embed.congr {arch : String} {Q : ScoreboardState} {p₁ p₂ : List (InflightOp W)}
    (h : ∀ q, pendKeys arch q p₁ = pendKeys arch q p₂) (hE : Embed arch Q p₁) :
    Embed arch Q p₂ := by
  obtain ⟨hv, hs, hl, hm⟩ := hE
  exact ⟨by rw [← h]; exact hv, by rw [← h]; exact hs, by rw [← h]; exact hl,
    by rw [← h]; exact hm⟩

omit [OpLean.Lang.HwFp] in
theorem pendKeys_erase_other {arch : String} {q : MemQueue} (pre post : List (InflightOp W))
    {e : InflightOp W} (hq : e.queue ≠ q) :
    pendKeys arch q (pre ++ post) = pendKeys arch q (pre ++ e :: post) := by
  simp [pendKeys, List.filter_append, hq]

omit [OpLean.Lang.HwFp] in
theorem pendKeys_erase_first {arch : String} {q : MemQueue} (pre post : List (InflightOp W))
    {e : InflightOp W} (hq : e.queue = q) (hpre : ∀ x ∈ pre, x.queue ≠ q) :
    pendKeys arch q (pre ++ e :: post) = pendOpOf arch e.ins :: pendKeys arch q (pre ++ post) := by
  have : pre.filter (fun x => x.queue == q) = [] :=
    List.filter_eq_nil_iff.2 (fun x hx => by simpa using hpre x hx)
  simp [pendKeys, List.filter_append, hq, this]

omit [OpLean.Lang.HwFp] in
/-- Retiring an entry allowed by the retirement order keeps the embedding. -/
theorem Embed.erase {arch : String} {Q : ScoreboardState} (pre post : List (InflightOp W))
    {e : InflightOp W} (hE : Embed arch Q (pre ++ e :: post))
    (hok : ∀ x ∈ pre ++ e :: post, EntryOk arch x)
    (hlg : e.queue = .lgkm → isSmemInstr e.ins = true ∨
        ∀ x ∈ pre, x.queue = .lgkm → isSmemInstr x.ins = true)
    (hfifo : e.queue ≠ .lgkm → ∀ x ∈ pre, x.queue ≠ e.queue) :
    Embed arch Q (pre ++ post) := by
  have shift : ∀ q, e.queue = q → (∀ x ∈ pre, x.queue ≠ q) → ∀ L : List PendingOp,
      (∃ p, L = p ++ pendKeys arch q (pre ++ e :: post)) →
        ∃ p, L = p ++ pendKeys arch q (pre ++ post) := by
    intro q hq hpre L ⟨p, hp⟩
    refine ⟨p ++ [pendOpOf arch e.ins], ?_⟩
    rw [hp, pendKeys_erase_first pre post hq hpre]
    simp
  have keep : ∀ q, e.queue ≠ q →
      pendKeys arch q (pre ++ post) = pendKeys arch q (pre ++ e :: post) :=
    fun q hq => pendKeys_erase_other pre post hq
  have sub : ∀ q y, y ∈ pendKeys arch q (pre ++ post) → y ∈ pendKeys arch q (pre ++ e :: post) := by
    intro q y hy
    obtain ⟨x, hx, hxq, rfl⟩ := mem_pendKeys.1 hy
    refine mem_pendKeys.2 ⟨x, ?_, hxq, rfl⟩
    simp only [List.mem_append, List.mem_cons] at hx ⊢
    rcases hx with hx | hx
    · exact Or.inl hx
    · exact Or.inr (Or.inr hx)
  have fifo : ∀ q, q ≠ .lgkm → e.queue = q → ∀ x ∈ pre, x.queue ≠ q := by
    intro q hql hq
    have := hfifo (by rw [hq]; exact hql)
    rwa [hq] at this
  refine ⟨?_, ?_, ?_, fun y hy => hE.lgkmMem y (sub _ y hy)⟩
  · by_cases hq : e.queue = .vm
    · exact shift _ hq (fifo _ (by decide) hq) _ hE.vm
    · rw [keep _ hq]; exact hE.vm
  · by_cases hq : e.queue = .vs
    · exact shift _ hq (fifo _ (by decide) hq) _ hE.vs
    · rw [keep _ hq]; exact hE.vs
  · intro hsm
    by_cases hq : e.queue = .lgkm
    · have hpre : ∀ x ∈ pre, x.queue ≠ .lgkm := by
        intro x hx hxq
        rcases hlg hq with h | h
        · have := hE.hasSmem (e := e) (by simp) (hok e (by simp)) h
          rw [hsm] at this; exact Bool.false_ne_true this
        · have hxm : x ∈ pre ++ e :: post := List.mem_append_left _ hx
          have := hE.hasSmem hxm (hok x hxm) (h x hx hxq)
          rw [hsm] at this; exact Bool.false_ne_true this
      exact shift _ hq hpre _ (hE.lgkm hsm)
    · rw [keep _ hq]; exact hE.lgkm hsm

omit [OpLean.Lang.HwFp] in
theorem drop_suffix {α : Type _} (pre K : List α) (k : Nat) (hk : K.length ≤ k) :
    ∃ p, (pre ++ K).drop ((pre ++ K).length - k) = p ++ K :=
  ⟨pre.drop ((pre ++ K).length - k),
    List.drop_append_of_le_length (by simp only [List.length_append]; omega)⟩

omit [OpLean.Lang.HwFp] in
theorem Embed.waitcnt {arch : String} {Q : ScoreboardState} {pend : List (InflightOp W)}
    (hE : Embed arch Q pend) {vm lgkm : Nat} (hvm : queueCount .vm pend ≤ vm)
    (hlg : queueCount .lgkm pend ≤ lgkm) : Embed arch (stepNext Q (.waitcnt vm lgkm)) pend := by
  rw [queueCount_eq arch] at hvm hlg
  obtain ⟨⟨pv, hv⟩, hs, hl, hm⟩ := hE
  refine ⟨?_, hs, ?_, ?_⟩
  · simp only [stepNext, hv]
    exact drop_suffix _ _ _ hvm
  · simp only [stepNext, waitLgkmQueue]
    split
    · next h =>
      have : lgkm = 0 := by simpa using h
      subst this
      have : pendKeys arch .lgkm pend = [] := List.eq_nil_of_length_eq_zero (by omega)
      intro _; exact ⟨[], by simp [this]⟩
    · split
      · intro _; exact hl ‹_›
      · next _ h =>
        have h' : queueHasSmem Q.lgkmQueue = false := by simpa using h
        obtain ⟨pl, hpl⟩ := hl h'
        intro _
        rw [hpl]
        exact drop_suffix _ _ _ hlg
  · simp only [stepNext, waitLgkmQueue]
    split
    · next h =>
      have : lgkm = 0 := by simpa using h
      subst this
      have : pendKeys arch .lgkm pend = [] := List.eq_nil_of_length_eq_zero (by omega)
      rw [this]; intro y hy; simp at hy
    · split
      · exact hm
      · next _ h =>
        have h' : queueHasSmem Q.lgkmQueue = false := by simpa using h
        obtain ⟨pl, hpl⟩ := hl h'
        rw [hpl]
        obtain ⟨p, hp⟩ := drop_suffix pl (pendKeys arch .lgkm pend) lgkm hlg
        rw [hp]
        exact fun y hy => List.mem_append_right _ hy

omit [OpLean.Lang.HwFp] in
theorem Embed.waitVs {arch : String} {Q : ScoreboardState} {pend : List (InflightOp W)}
    (hE : Embed arch Q pend) {k : Nat} (hvs : queueCount .vs pend ≤ k) :
    Embed arch (stepNext Q (.waitVscnt k)) pend := by
  rw [queueCount_eq arch] at hvs
  obtain ⟨hv, ⟨ps, hs⟩, hl, hm⟩ := hE
  refine ⟨hv, ?_, hl, hm⟩
  simp only [stepNext, hs]
  exact drop_suffix _ _ _ hvs

end Scoreboard

/-! ## 5. Positions in the CFG and the reachable scoreboard state -/

section Cfg

/-- The scoreboard events of block `b` (empty for a missing block). -/
def blockOps (prog : Cdna3Program) (b : Nat) : List SbOp :=
  match prog.toSbCfg[b]? with
  | some bb => bb.ops
  | none => []

/-- `Q` is a concrete scoreboard state the CFG analysis reaches at position `p`: some reachable
entry state of block `p.1`, followed by the block's first `p.2` events. -/
def SbAt (prog : Cdna3Program) (p : CfgPos) (Q : ScoreboardState) : Prop :=
  ∃ st₀, CfgReachable prog.toSbCfg p.1 st₀ ∧ Q = ((blockOps prog p.1).take p.2).foldl stepNext st₀

omit [OpLean.Lang.HwFp] in
theorem toSbCfg_getElem? (prog : Cdna3Program) (b : Nat) :
    prog.toSbCfg[b]? = prog.blocks[b]?.map (Cdna3Block.toBasicBlockFor prog.arch) := by
  simp [Cdna3Program.toSbCfg]

omit [OpLean.Lang.HwFp] in
theorem cfgInstrAt_some {prog : Cdna3Program} {p : CfgPos} {ins : Cdna3Instr}
    (h : cfgInstrAt prog p = some ins) :
    ∃ blk, prog.blocks[p.1]? = some blk ∧ blk.instrs[p.2]? = some ins := by
  unfold cfgInstrAt at h
  split at h
  · next blk hb => exact ⟨blk, hb, h⟩
  · exact absurd h (by simp)

omit [OpLean.Lang.HwFp] in
theorem blockOps_of {prog : Cdna3Program} {b : Nat} {blk : Cdna3Block}
    (hb : prog.blocks[b]? = some blk) :
    blockOps prog b = blk.instrs.map (Cdna3Instr.toSbOpFor prog.arch) := by
  simp [blockOps, toSbCfg_getElem?, hb, Cdna3Block.toBasicBlockFor]

omit [OpLean.Lang.HwFp] in
theorem instr_wf_of_cfgInstrAt {prog : Cdna3Program} {p : CfgPos} {ins : Cdna3Instr}
    (hwf : progInflightWf prog = true)
    (h : cfgInstrAt prog p = some ins) :
    instrInflightWf prog.arch ins = true ∧ instrSLoadWf ins = true := by
  obtain ⟨blk, hb, hk⟩ := cfgInstrAt_some h
  have hm := List.mem_of_getElem? hb
  have h1 := List.all_eq_true.1 hwf blk hm
  simp only [Bool.and_eq_true] at h1
  have hi := (Bool.and_eq_true_iff.1 (List.all_eq_true.1 h1.2 ins (List.mem_of_getElem? hk))).1
  exact ⟨hi, instrSLoadWf_of_wf hi⟩

omit [OpLean.Lang.HwFp] in
theorem sbAt_next {prog : Cdna3Program} {p : CfgPos} {Q : ScoreboardState} {ins : Cdna3Instr}
    (h : SbAt prog p Q) (hi : cfgInstrAt prog p = some ins) :
    SbAt prog (p.1, p.2 + 1) (stepNext Q (ins.toSbOpFor prog.arch)) := by
  obtain ⟨st₀, hr, rfl⟩ := h
  obtain ⟨blk, hb, hk⟩ := cfgInstrAt_some hi
  refine ⟨st₀, hr, ?_⟩
  have hk' : (blockOps prog p.1)[p.2]? = some (ins.toSbOpFor prog.arch) := by
    rw [blockOps_of hb, List.getElem?_map, hk]; rfl
  simp only
  rw [List.take_add_one, hk', List.foldl_append]
  rfl

omit [OpLean.Lang.HwFp] in
theorem sbTraceSafe_at : ∀ {st : ScoreboardState} {ops : List SbOp} {st' : ScoreboardState},
    SbTraceSafe st ops st' → ∀ {k : Nat} {op : SbOp}, ops[k]? = some op →
      stepSafe ((ops.take k).foldl stepNext st) op = true
  | _, _, _, .nil _, k, op, h => by simp at h
  | _, _, _, .cons hs _, 0, op, h => by
      simp only [List.getElem?_cons_zero, Option.some.injEq] at h
      subst h; simpa using hs
  | _, _, _, .cons _ hrest, k + 1, op, h => by
      simp only [List.getElem?_cons_succ] at h
      simpa using sbTraceSafe_at hrest h

omit [OpLean.Lang.HwFp] in
theorem sbAt_safe {prog : Cdna3Program} (hsafe : CfgSafe prog.toSbCfg) {p : CfgPos}
    {Q : ScoreboardState} {ins : Cdna3Instr} (h : SbAt prog p Q)
    (hi : cfgInstrAt prog p = some ins) : stepSafe Q (ins.toSbOpFor prog.arch) = true := by
  obtain ⟨st₀, hr, rfl⟩ := h
  obtain ⟨blk, hb, hk⟩ := cfgInstrAt_some hi
  obtain ⟨st', htr⟩ := hsafe p.1 st₀ _ hr (by rw [toSbCfg_getElem?, hb]; rfl)
  rw [blockOps_of hb]
  exact sbTraceSafe_at htr (by simp [Cdna3Block.toBasicBlockFor, hk])

omit [OpLean.Lang.HwFp] in
/-- From a control instruction on, a well-formed block holds only control instructions. -/
theorem ctrl_suffix : ∀ {l : List Cdna3Instr},
    (l.dropWhile (fun i => !isCtrlInstr i)).all isCtrlInstr = true →
    ∀ {k : Nat} {ins : Cdna3Instr}, l[k]? = some ins → isCtrlInstr ins = true →
      ∀ i ∈ l.drop k, isCtrlInstr i = true
  | [], _, k, _, hk, _ => by simp at hk
  | x :: xs, hl, k, ins, hk, hc => by
      by_cases hx : isCtrlInstr x = true
      · have : (x :: xs).dropWhile (fun i => !isCtrlInstr i) = x :: xs := by
          simp [hx]
        rw [this] at hl
        intro i hi
        exact List.all_eq_true.1 hl i (List.mem_of_mem_drop hi)
      · have : (x :: xs).dropWhile (fun i => !isCtrlInstr i) = xs.dropWhile (fun i => !isCtrlInstr i) := by
          simp [hx]
        rw [this] at hl
        cases k with
        | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hk
          subst hk; exact absurd hc hx
        | succ k =>
          simp only [List.getElem?_cons_succ] at hk
          simpa using ctrl_suffix hl hk hc

omit [OpLean.Lang.HwFp] in
theorem stepNext_ctrl {arch : String} {ins : Cdna3Instr} (h : isCtrlInstr ins = true)
    (Q : ScoreboardState) : stepNext Q (ins.toSbOpFor arch) = Q :=
  stepNext_nonMem (hwQueue_of_ctrl (arch := arch) h).1 (hwQueue_of_ctrl (arch := arch) h).2 Q

omit [OpLean.Lang.HwFp] in
theorem foldl_ctrl {arch : String} : ∀ (L : List Cdna3Instr) (Q : ScoreboardState),
    (∀ i ∈ L, isCtrlInstr i = true) → (L.map (Cdna3Instr.toSbOpFor arch)).foldl stepNext Q = Q
  | [], _, _ => rfl
  | i :: L, Q, h => by
      simp only [List.map_cons, List.foldl_cons]
      rw [stepNext_ctrl (h i List.mem_cons_self)]
      exact foldl_ctrl L Q (fun j hj => h j (List.mem_cons_of_mem _ hj))

omit [OpLean.Lang.HwFp] in
/-- A branch leaves the block with the scoreboard state of the whole block (the rest of the
block is control instructions), and its target is a listed successor. -/
theorem sbAt_branch {prog : Cdna3Program} (hwf : progInflightWf prog = true) {p : CfgPos}
    {Q : ScoreboardState} {ins : Cdna3Instr} {t : Nat} (h : SbAt prog p Q)
    (hi : cfgInstrAt prog p = some ins) (hc : isCtrlInstr ins = true)
    (ht : ctrlTarget? ins = some t) : SbAt prog (t, 0) Q := by
  obtain ⟨st₀, hr, rfl⟩ := h
  obtain ⟨blk, hb, hk⟩ := cfgInstrAt_some hi
  have hcw : blk.ctrlWf = true := by
    have := List.all_eq_true.1 hwf blk (List.mem_of_getElem? hb)
    simp only [Bool.and_eq_true] at this
    exact this.1
  simp only [Cdna3Block.ctrlWf, Bool.and_eq_true] at hcw
  have hsuf := ctrl_suffix hcw.1 hk hc
  have hsucc : t ∈ blk.succs := by
    have := List.all_eq_true.1 hcw.2 ins (List.mem_of_getElem? hk)
    rw [ht] at this
    simpa using this
  refine ⟨_, CfgReachable.step hr (by rw [toSbCfg_getElem?, hb]; rfl) hsucc, ?_⟩
  simp only [List.take_zero, List.foldl_nil]
  rw [blockOps_of hb]
  show _ = (blk.instrs.map (Cdna3Instr.toSbOpFor prog.arch)).foldl stepNext st₀
  have key : (blk.instrs.map (Cdna3Instr.toSbOpFor prog.arch)).foldl stepNext st₀ =
      ((blk.instrs.map (Cdna3Instr.toSbOpFor prog.arch)).drop p.2).foldl stepNext
        (((blk.instrs.map (Cdna3Instr.toSbOpFor prog.arch)).take p.2).foldl stepNext st₀) := by
    rw [← List.foldl_append, List.take_append_drop]
  rw [key, ← List.map_drop, foldl_ctrl _ _ hsuf]

omit [OpLean.Lang.HwFp] in
/-- The scoreboard state at the control successor. -/
theorem sbAt_succ {prog : Cdna3Program} (hwf : progInflightWf prog = true) {p : CfgPos}
    {Q : ScoreboardState} {ins : Cdna3Instr} (h : SbAt prog p Q)
    (hi : cfgInstrAt prog p = some ins) {b : Bool} {p' : CfgPos} (hs : cfgSucc p ins b = some p') :
    SbAt prog p' (stepNext Q (ins.toSbOpFor prog.arch)) := by
  by_cases hc : isCtrlInstr ins = true
  · have hnext : SbAt prog (p.1, p.2 + 1) Q := by
      have := sbAt_next h hi
      rwa [stepNext_ctrl hc] at this
    rw [stepNext_ctrl hc]
    cases ins <;> simp only [isCtrlInstr, Bool.false_eq_true] at hc <;>
      simp only [cfgSucc, reduceCtorEq] at hs
    · split at hs <;> (simp only [Option.some.injEq] at hs; subst hs)
      · exact sbAt_branch hwf h hi rfl rfl
      · exact hnext
    · split at hs <;> (simp only [Option.some.injEq] at hs; subst hs)
      · exact sbAt_branch hwf h hi rfl rfl
      · exact hnext
    · simp only [Option.some.injEq] at hs; subst hs
      exact sbAt_branch hwf h hi rfl rfl
  · have : cfgSucc p ins b = some (p.1, p.2 + 1) := by
      cases ins <;> simp_all [isCtrlInstr, cfgSucc]
    rw [this] at hs
    cases hs
    exact sbAt_next h hi

end Cfg

/-! ## 6. Flushing along the events of one wave -/

section FlushEvents

variable {NW W : Nat}

omit [OpLean.Lang.HwFp] in
theorem split_of_getElem? {α : Type _} {l : List α} {i : Nat} {x : α} (h : l[i]? = some x) :
    ∃ pre post, l = pre ++ x :: post ∧ pre.length = i := by
  have hi : i < l.length := by
    rcases Nat.lt_or_ge i l.length with hi | hi
    · exact hi
    · rw [List.getElem?_eq_none hi] at h; exact absurd h (by simp)
  refine ⟨l.take i, l.drop (i + 1), ?_, by simp; omega⟩
  have hx : l[i] = x := by rw [List.getElem?_eq_getElem hi] at h; exact Option.some.inj h
  have h2 := (List.take_append_drop i l).symm
  rw [List.drop_eq_getElem_cons hi, hx] at h2
  exact h2

omit [OpLean.Lang.HwFp] in
theorem set_mid {α : Type _} (pre post : List α) (x y : α) :
    (pre ++ x :: post).set pre.length y = pre ++ y :: post := by
  induction pre with
  | nil => rfl
  | cons a pre ih => simp [ih]

omit [OpLean.Lang.HwFp] in
theorem eraseIdx_mid {α : Type _} (pre post : List α) (x : α) :
    (pre ++ x :: post).eraseIdx pre.length = pre ++ post := by
  induction pre with
  | nil => rfl
  | cons a pre ih => simp [ih]

omit [OpLean.Lang.HwFp] in
theorem index_of_mem_pre {α : Type _} {pre L : List α} {x : α} (hx : x ∈ pre) :
    ∃ j < pre.length, (pre ++ L)[j]? = some x := by
  obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hx
  exact ⟨j, hj, by rw [List.getElem?_append_left hj, List.getElem?_eq_getElem hj]⟩

omit [OpLean.Lang.HwFp] in
theorem pw_before {α : Type _} {R : α → α → Prop} {l pre post : List α} {x : α}
    (h : l.Pairwise R) (hl : l = pre ++ x :: post) : ∀ y ∈ pre, R y x := by
  subst hl
  exact fun y hy => (List.pairwise_append.1 h).2.2 y hy x List.mem_cons_self

/-- The footprint of an entry is the same before and after flushing older entries. -/
theorem fp_flushAux {arch : String} (w : Fin NW) {pre : List (InflightOp W)} {x : InflightOp W}
    (Y : BvWorkgroupState NW W) (hok : ∀ y ∈ pre, EntryOk arch y) (hx : EntryOk arch x)
    (hpw : ∀ y ∈ pre, PairOk arch y x) :
    x.fp ((flushAux w Y pre).waves w) = x.fp (Y.waves w) :=
  x.fp_congr hx (fun _ => flushAux_regsAgree w pre Y hok (fun y hy => (hpw y hy).wr))

/-- **Exec.** A non-memory instruction commutes with the flush. -/
theorem flushAux_applyInstr {arch : String} (w : Fin NW) {F : Cdna3Instr}
    (hF : hwQueue? arch F = none) (hwfF : instrInflightWf arch F = true)
    (pend : List (InflightOp W)) (hok : ∀ e ∈ pend, EntryOk arch e)
    (hd : ∀ e ∈ pend, RegDisj (instrWriteRegs arch e.ins) (instrReadRegs arch F) ∧
      RegDisj (instrWriteRegs arch e.ins) (instrWriteRegs arch F) ∧
      (readsRegsAtPerform e.ins = true →
        RegDisj (instrWriteRegs arch F) (instrReadRegs arch e.ins)))
    (wg : BvWorkgroupState NW W) :
    flushAux w (applyInstr w F wg) pend = applyInstr w F (flushAux w wg pend) :=
  flushAux_comm w (applyInstr w F) (fun _ _ => True) pend wg (fun _ _ _ _ => trivial)
    (fun Y x hx _ => flushStep_applyInstr_comm w hF hwfF (hok x hx) (hd x hx).1 (hd x hx).2.1
      (hd x hx).2.2 Y)

/-- The condition flag after a non-memory instruction is the same on the flushed state. -/
theorem exec_scc_flushAux {arch : String} (w : Fin NW) {F : Cdna3Instr}
    (hF : hwQueue? arch F = none) (hwfF : instrInflightWf arch F = true)
    (pend : List (InflightOp W)) (hok : ∀ e ∈ pend, EntryOk arch e)
    (hRW : ∀ e ∈ pend, RegDisj (instrWriteRegs arch e.ins) (instrReadRegs arch F))
    (wg : BvWorkgroupState NW W) :
    (execBvInstr F (waveView (flushAux w wg pend) w)).scc = (execBvInstr F (waveView wg w)).scc := by
  have hfp := (execBvInstr_mem_of_hwQueue_none hF (waveView (flushAux w wg pend) w)).2.2
  have hra : InstrReadAgree arch F (waveView (flushAux w wg pend) w) (waveView wg w) :=
    { regs := flushAux_regsAgree w pend wg hok hRW
      scc := flushAux_scc w pend wg
      kernarg := flushAux_kernarg w pend wg
      ldsR := fun a h => by rw [hfp] at h; exact h.elim
      hbmR := fun a h => by rw [hfp] at h; exact h.elim }
  exact (execBvInstr_agree_preserved hwfF (instrWmmaSrcVgpr_of_wf hwfF) hra).2.2.2

theorem exec_view_sameMem {arch : String} {ins : Cdna3Instr} {q : MemQueue}
    (hq : hwQueue? arch ins = some q) (hwf : instrInflightWf arch ins = true)
    (Y : BvWorkgroupState NW W) {p₁ p₂ : BvWavePriv W}
    (hR : RegsAgree (instrReadRegs arch ins) p₁ p₂) (hC : p₁.scc = p₂.scc) :
    (execBvInstr ins (wgViewWith Y p₁)).hbm = (execBvInstr ins (wgViewWith Y p₂)).hbm ∧
      (execBvInstr ins (wgViewWith Y p₁)).lds = (execBvInstr ins (wgViewWith Y p₂)).lds ∧
      ∀ cur, retireRegs ins cur (execBvInstr ins (wgViewWith Y p₁)) =
        retireRegs ins cur (execBvInstr ins (wgViewWith Y p₂)) := by
  obtain ⟨mh, ml⟩ := execBvInstr_mem_sameMem (v₁ := wgViewWith Y p₁) (v₂ := wgViewWith Y p₂)
    hwf rfl rfl hR
  have hw := execBvInstr_writtenAgree_sameMem (v₁ := wgViewWith Y p₁) (v₂ := wgViewWith Y p₂)
    hwf (instrWmmaSrcVgpr_of_hwQueue hq) (wmmaLanesOk_of_hwQueue hq) rfl rfl rfl hC hR
  exact ⟨mh, ml, fun cur => retireRegs_congr hq hwf hw.vgprs hw.agprs hw.sgprs cur⟩

/-- **Issue.** Flushing a freshly issued entry is the immediate step, provided the snapshot agrees
with the flushed registers on what the instruction reads. -/
theorem flushStep_issue {arch : String} {ins : Cdna3Instr} {q : MemQueue}
    (hq : hwQueue? arch ins = some q) (hwf : instrInflightWf arch ins = true)
    (w : Fin NW) (X : BvWorkgroupState NW W) (c : BvWavePriv W)
    (hR : RegsAgree (instrReadRegs arch ins) c (X.waves w)) (hC : c.scc = (X.waves w).scc) :
    flushStep w X { ins := ins, queue := q, issueRegs := c } =
      applyWaveResult X w (execBvInstr ins (waveView X w)) := by
  rw [applyWaveResult_execBvInstr_eq_perform_retire hq hwf X w, flushStep_none rfl]
  have hop : RegsAgree (instrReadRegs arch ins)
      (({ ins := ins, queue := q, issueRegs := c } : InflightOp W).operandRegs (X.waves w))
      (({ ins := ins, queue := q, issueRegs := X.waves w } : InflightOp W).operandRegs (X.waves w)) ∧
      (({ ins := ins, queue := q, issueRegs := c } : InflightOp W).operandRegs (X.waves w)).scc =
      (({ ins := ins, queue := q, issueRegs := X.waves w } : InflightOp W).operandRegs (X.waves w)).scc := by
    unfold InflightOp.operandRegs
    split
    · exact ⟨fun n _ => SbRegEq.refl _ n, rfl⟩
    · exact ⟨hR, hC⟩
  obtain ⟨mh, ml, mr⟩ := exec_view_sameMem hq hwf X hop.1 hop.2
  apply BvWorkgroupState.ext_fields
  · exact mh
  · exact ml
  · rfl
  · show updWave X.waves w (retireRegs ins (X.waves w) (execBvInstr ins (wgViewWith X _))) =
      updWave X.waves w (retireRegs ins (X.waves w) (execBvInstr ins (wgViewWith X _)))
    rw [mr]

/-- **Perform.** Performing an entry (committing its memory effect now and storing its result)
leaves the flush unchanged, given per-location coherence (`PerformOk`). -/
theorem flushAux_perform {arch : String} (w : Fin NW) (wg : BvWorkgroupState NW W)
    {pre post : List (InflightOp W)} {e : InflightOp W}
    (hok : ∀ x ∈ pre ++ e :: post, EntryOk arch x) (hpw : (pre ++ e :: post).Pairwise (PairOk arch))
    (hres : e.result = none)
    (hpo : ∀ x ∈ pre, x.result = none → ¬ MemFp.Conflict (x.fp (wg.waves w)) (e.fp (wg.waves w))) :
    flushAux w { wg with hbm := (e.perform wg (wg.waves w)).hbm,
                         lds := (e.perform wg (wg.waves w)).lds }
        (pre ++ { e with result := some (e.perform wg (wg.waves w)) } :: post) =
      flushAux w wg (pre ++ e :: post) := by
  have he : EntryOk arch e := hok e (by simp)
  have hokpre : ∀ x ∈ pre, EntryOk arch x := fun x hx => hok x (List.mem_append_left _ hx)
  have hpwe : ∀ y ∈ pre, PairOk arch y e := pw_before hpw rfl
  -- the committed memory
  have hcommit : { wg with hbm := (e.perform wg (wg.waves w)).hbm,
                           lds := (e.perform wg (wg.waves w)).lds } =
      commitFp (e.fp (wg.waves w)) (e.perform wg (wg.waves w)) wg := by
    apply BvWorkgroupState.ext_fields
    · funext a
      show (e.perform wg (wg.waves w)).hbm a = (commitFp (e.fp (wg.waves w)) (e.perform wg (wg.waves w)) wg).hbm a
      by_cases ha : (e.fp (wg.waves w)).hbmW a
      · simp [commitFp, ha]
      · simp only [commitFp, ha, ↓reduceIte]
        exact e.perform_hbm_frame wg _ a ha
    · funext a
      show (e.perform wg (wg.waves w)).lds a = (commitFp (e.fp (wg.waves w)) (e.perform wg (wg.waves w)) wg).lds a
      by_cases ha : (e.fp (wg.waves w)).ldsW a
      · simp [commitFp, ha]
      · simp only [commitFp, ha, ↓reduceIte]
        exact e.perform_lds_frame wg _ a ha
    · rfl
    · rfl
  -- the footprints of older entries along the flush
  have hfpx : ∀ pre₁ x pre₂, pre = pre₁ ++ x :: pre₂ →
      x.fp ((flushAux w wg pre₁).waves w) = x.fp (wg.waves w) := by
    intro pre₁ x pre₂ hpre
    have hall : pre ++ e :: post = pre₁ ++ x :: (pre₂ ++ e :: post) := by rw [hpre]; simp
    exact fp_flushAux w wg (fun y hy => hokpre y (by rw [hpre]; simp [hy]))
      (hokpre x (by rw [hpre]; simp)) (pw_before hpw hall)
  have hxpre : ∀ pre₁ x pre₂, pre = pre₁ ++ x :: pre₂ → x ∈ pre := by
    intro pre₁ x pre₂ hpre; rw [hpre]; simp
  have hcomm : flushAux w (commitFp (e.fp (wg.waves w)) (e.perform wg (wg.waves w)) wg) pre =
      commitFp (e.fp (wg.waves w)) (e.perform wg (wg.waves w)) (flushAux w wg pre) :=
    flushAux_comm w (commitFp (e.fp (wg.waves w)) (e.perform wg (wg.waves w)))
      (fun Y x => x.result = none → ¬ MemFp.Conflict (x.fp (Y.waves w)) (e.fp (wg.waves w))) pre wg
      (fun pre₁ x pre₂ hpre hr => by
        rw [hfpx pre₁ x pre₂ hpre]; exact hpo x (hxpre _ _ _ hpre) hr)
      (fun Y x hx hP => flushStep_commit_comm w (hokpre x hx) _ _ Y hP)
  have hX := flushStep_commit_performed w he hres wg (flushAux w wg pre)
    (fun _ => (flushAux_regsAgree w pre wg hokpre (fun y hy => (hpwe y hy).wr)).symm')
    (flushAux_scc w pre wg).symm (flushAux_kernarg w pre wg).symm
    (fun a ha => (flushAux_lds_frame w a pre wg (fun pre₁ x pre₂ hpre hr hW => by
      rw [hfpx pre₁ x pre₂ hpre] at hW
      exact hpo x (hxpre _ _ _ hpre) hr (Or.inl ⟨a, hW, Or.inl ha⟩))).symm)
    (fun a ha => (flushAux_hbm_frame w a pre wg (fun pre₁ x pre₂ hpre hr hW => by
      rw [hfpx pre₁ x pre₂ hpre] at hW
      exact hpo x (hxpre _ _ _ hpre) hr (Or.inr (Or.inr (Or.inl ⟨a, hW, Or.inl ha⟩))))).symm)
  rw [hcommit, flushAux_append, flushAux_cons, hcomm, hX, flushAux_append, flushAux_cons]

/-- **Retire.** Retiring a performed entry whose write list is disjoint from those of all older
entries leaves the flush unchanged. -/
theorem flushAux_retire {arch : String} (w : Fin NW) (wg : BvWorkgroupState NW W)
    {pre post : List (InflightOp W)} {e : InflightOp W} {v : BvWaveState W}
    (hok : ∀ x ∈ pre ++ e :: post, EntryOk arch x) (hpw : (pre ++ e :: post).Pairwise (PairOk arch))
    (hres : e.result = some v)
    (hww : ∀ x ∈ pre, RegDisj (instrWriteRegs arch x.ins) (instrWriteRegs arch e.ins)) :
    flushAux w (retireAt w e.ins v wg) (pre ++ post) = flushAux w wg (pre ++ e :: post) := by
  have he : EntryOk arch e := hok e (by simp)
  have hokpre : ∀ x ∈ pre, EntryOk arch x := fun x hx => hok x (List.mem_append_left _ hx)
  have hpwe : ∀ y ∈ pre, PairOk arch y e := pw_before hpw rfl
  have hcomm : flushAux w (retireAt w e.ins v wg) pre = retireAt w e.ins v (flushAux w wg pre) :=
    flushAux_comm w (retireAt w e.ins v) (fun _ _ => True) pre wg (fun _ _ _ _ => trivial)
      (fun Y x hx _ => flushStep_retireAt_comm w he.queue he.wf (hokpre x hx) (hww x hx)
        (hpwe x hx).rw v Y)
  rw [flushAux_append, hcomm, flushAux_append, flushAux_cons, flushStep_some hres] <;> rfl

/-- **Environment write.** A memory write outside the footprints of the unperformed entries leaves
the registers of the flush unchanged. -/
theorem flushAux_envWrite {arch : String} (w : Fin NW) (wg : BvWorkgroupState NW W)
    (pend : List (InflightOp W)) (hok : ∀ e ∈ pend, EntryOk arch e)
    (hpw : pend.Pairwise (PairOk arch)) (hbm' : BitVec 64 → BitVec 32) (lds' : Nat → BitVec 32)
    (henv : ∀ e ∈ pend, e.result = none →
      (∀ a, ((e.fp (wg.waves w)).hbmR a ∨ (e.fp (wg.waves w)).hbmW a) → hbm' a = wg.hbm a) ∧
      (∀ a, ((e.fp (wg.waves w)).ldsR a ∨ (e.fp (wg.waves w)).ldsW a) → lds' a = wg.lds a)) :
    (flushAux w { wg with hbm := hbm', lds := lds' } pend).waves = (flushAux w wg pend).waves ∧
      (flushAux w { wg with hbm := hbm', lds := lds' } pend).kernarg =
        (flushAux w wg pend).kernarg := by
  have := flushAux_env w
    (fun a => ∃ e ∈ pend, e.result = none ∧ ((e.fp (wg.waves w)).ldsR a ∨ (e.fp (wg.waves w)).ldsW a))
    (fun a => ∃ e ∈ pend, e.result = none ∧ ((e.fp (wg.waves w)).hbmR a ∨ (e.fp (wg.waves w)).hbmW a))
    pend { wg with hbm := hbm', lds := lds' } wg hok rfl rfl
    (fun a ⟨e, he, hr, ha⟩ => (henv e he hr).2 a ha)
    (fun a ⟨e, he, hr, ha⟩ => (henv e he hr).1 a ha)
    (fun pre x post hL hr => by
      have hx : x ∈ pend := by rw [hL]; simp
      have hfp : x.fp ((flushAux w { wg with hbm := hbm', lds := lds' } pre).waves w) =
          x.fp (wg.waves w) :=
        fp_flushAux w _ (fun y hy => hok y (by rw [hL]; simp [hy])) (hok x hx) (pw_before hpw hL)
      rw [hfp]
      exact ⟨fun a ha => ⟨x, hx, hr, Or.inl ha⟩, fun a ha => ⟨x, hx, hr, Or.inl ha⟩⟩)
  exact ⟨this.1, this.2.1⟩

end FlushEvents

/-! ## 7. The single-wave simulation -/

section Wave

variable {W : Nat}

/-- The flushed state of a one-wave in-flight state: the state of the immediate semantics it
stands for (every in-flight entry performed and retired, in issue order). -/
def flushSt (s : InflightState 1 W) : CfgAsyncState 1 W :=
  ⟨flushAux 0 s.wg (s.pend 0), s.pos⟩

/-- Invariant of a one-wave in-flight run: the entries are well formed and pairwise compatible,
and, while the wave runs, they embed into a scoreboard state the CFG analysis reaches at the
wave's position. -/
structure WaveInv (prog : Cdna3Program) (s : InflightState 1 W) : Prop where
  ok : ∀ e ∈ s.pend 0, EntryOk prog.arch e
  pw : (s.pend 0).Pairwise (PairOk prog.arch)
  sb : ∀ p, s.pos 0 = some p → ∃ Q, SbAt prog p Q ∧ Embed prog.arch Q (s.pend 0)

omit [OpLean.Lang.HwFp] in
theorem fin1_eq (u : Fin 1) : u = 0 := Subsingleton.elim _ _

omit [OpLean.Lang.HwFp] in
@[simp] theorem updWave_fin1 {α : Type} (f : Fin 1 → α) (w : Fin 1) (a : α) (u : Fin 1) :
    updWave f w a u = a := by
  rw [fin1_eq u, fin1_eq w]; exact updWave_self f 0 a

omit [OpLean.Lang.HwFp] in
theorem applyWaveResult_waveView' {NW : Nat} (X : BvWorkgroupState NW W) (w : Fin NW) :
    applyWaveResult X w (waveView X w) = X := by
  refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
  funext u
  by_cases hu : u = w
  · subst hu; simp
  · exact applyWaveResult_waves_ne X _ hu

omit [OpLean.Lang.HwFp] in
theorem waveInv_init (prog : Cdna3Program) (st₀ : BvWorkgroupState 1 W) :
    WaveInv prog ⟨st₀, fun _ => some (0, 0), fun _ => []⟩ where
  ok := by simp
  pw := List.Pairwise.nil
  sb := by
    intro p hp
    simp only [Option.some.injEq] at hp
    subst hp
    exact ⟨⟨[], [], []⟩, ⟨⟨[], [], []⟩, CfgReachable.entry, by simp⟩, Embed.empty _⟩

/-- **One step.** Every in-flight step preserves the invariant and either leaves the flushed state
unchanged (`perform`, `retire`) or advances it by one immediate step (`exec`, `issue`, waits,
`s_barrier`, falling off). -/
theorem step_flush {prog : Cdna3Program} (hsafe : CfgSafe prog.toSbCfg)
    (hwf : progInflightWf prog = true)
    {s s' : InflightState 1 W} (hinv : WaveInv prog s) (hst : InflightStep prog s s') :
    WaveInv prog s' ∧ (flushSt s' = flushSt s ∨ CfgAsyncStep prog (flushSt s) (flushSt s')) := by
  cases hst with
  | exec w p ins hpos hi hq hsync =>
    obtain rfl : w = 0 := fin1_eq w
    obtain ⟨Q, hsb, hE⟩ := hinv.sb p hpos
    have hwfi := (instr_wf_of_cfgInstrAt hwf hi).1
    have hd := nonMem_disj hE hinv.ok hq hsync (sbAt_safe hsafe hsb hi)
    refine ⟨⟨hinv.ok, hinv.pw, fun p' hp' => ?_⟩, Or.inr ?_⟩
    · simp only [updWave_fin1] at hp'
      exact ⟨Q, by simpa [stepNext_nonMem hq hsync] using sbAt_succ hwf hsb hi hp', hE⟩
    · have hne : ins ≠ .sBarrier := by rintro rfl; simp [isSyncInstr] at hsync
      have hc := flushAux_applyInstr 0 hq hwfi (s.pend 0) hinv.ok hd s.wg
      have hscc := exec_scc_flushAux 0 hq hwfi (s.pend 0) hinv.ok (fun e he => (hd e he).1) s.wg
      show CfgAsyncStep prog (flushSt s)
        ⟨flushAux 0 (applyInstr 0 ins s.wg) (s.pend 0),
          updWave s.pos 0 (cfgSucc p ins (execBvInstr ins (waveView s.wg 0)).scc)⟩
      rw [hc, ← hscc]
      exact CfgAsyncStep.wave (flushSt s) 0 p ins hpos hi hne
  | issue w p ins q hpos hi hq =>
    obtain rfl : w = 0 := fin1_eq w
    obtain ⟨Q, hsb, hE⟩ := hinv.sb p hpos
    obtain ⟨hwfi, hsli⟩ := instr_wf_of_cfgInstrAt hwf hi
    have hxok : EntryOk prog.arch ({ ins := ins, queue := q, issueRegs := s.wg.waves 0 } : InflightOp W) :=
      ⟨hq, hwfi, hsli⟩
    have hnew := pairOk_new hE hinv.ok hxok (sbAt_safe hsafe hsb hi)
    refine ⟨⟨?_, ?_, fun p' hp' => ?_⟩, Or.inr ?_⟩
    · simp only [updWave_fin1, List.mem_append, List.mem_singleton]
      rintro e (he | rfl)
      · exact hinv.ok e he
      · exact hxok
    · simp only [updWave_fin1]
      exact List.pairwise_append.2 ⟨hinv.pw, List.pairwise_singleton _ _,
        fun a ha b hb => by simp only [List.mem_singleton] at hb; subst hb; exact hnew a ha⟩
    · simp only [updWave_fin1] at hp' ⊢
      refine ⟨_, sbAt_succ hwf hsb hi hp', ?_⟩
      rw [stepNext_issue hq hwfi Q]
      exact hE.issue ({ ins := ins, queue := q, issueRegs := s.wg.waves 0 } : InflightOp W)
    · show CfgAsyncStep prog (flushSt s)
        ⟨flushAux 0 s.wg (s.pend 0 ++ [{ ins := ins, queue := q, issueRegs := s.wg.waves 0 }]),
          updWave s.pos 0 (cfgSucc p ins (s.wg.waves 0).scc)⟩
      have hR : RegsAgree (instrReadRegs prog.arch ins) (s.wg.waves 0)
          ((flushAux 0 s.wg (s.pend 0)).waves 0) :=
        (flushAux_regsAgree 0 (s.pend 0) s.wg hinv.ok (fun e he => (hnew e he).wr)).symm'
      have hC : (s.wg.waves 0).scc = ((flushAux 0 s.wg (s.pend 0)).waves 0).scc :=
        (flushAux_scc 0 (s.pend 0) s.wg).symm
      have hscc : (execBvInstr ins (waveView (flushAux 0 s.wg (s.pend 0)) 0)).scc =
          (s.wg.waves 0).scc := by
        rw [execBvInstr_scc_frame ins _ (instrWritesScc_eq_false_of_hwQueue hq), waveView_scc, hC]
      rw [flushAux_append, flushAux_cons, flushAux_nil,
        flushStep_issue hq hwfi 0 _ (s.wg.waves 0) hR hC, ← hscc]
      exact CfgAsyncStep.wave (flushSt s) 0 p ins hpos hi (by rintro rfl; simp [hwQueue?] at hq)
  | waitcnt w p vm lgkm hpos hi hvm hlg =>
    obtain rfl : w = 0 := fin1_eq w
    obtain ⟨Q, hsb, hE⟩ := hinv.sb p hpos
    refine ⟨⟨hinv.ok, hinv.pw, fun p' hp' => ?_⟩, Or.inr ?_⟩
    · simp only [updWave_fin1, Option.some.injEq] at hp'
      subst hp'
      exact ⟨_, sbAt_next hsb hi, hE.waitcnt hvm hlg⟩
    · show CfgAsyncStep prog (flushSt s)
        ⟨flushAux 0 s.wg (s.pend 0), updWave s.pos 0 (some (p.1, p.2 + 1))⟩
      have h := CfgAsyncStep.wave (flushSt s) 0 p _ hpos hi (by simp)
      rw [show execBvInstr (Cdna3Instr.sWaitcnt vm lgkm) (waveView (flushSt s).wg 0) =
        waveView (flushSt s).wg 0 from rfl, applyWaveResult_waveView'] at h
      exact h
  | waitVs w p k hpos hi hvs =>
    obtain rfl : w = 0 := fin1_eq w
    obtain ⟨Q, hsb, hE⟩ := hinv.sb p hpos
    refine ⟨⟨hinv.ok, hinv.pw, fun p' hp' => ?_⟩, Or.inr ?_⟩
    · simp only [updWave_fin1, Option.some.injEq] at hp'
      subst hp'
      exact ⟨_, sbAt_next hsb hi, hE.waitVs hvs⟩
    · show CfgAsyncStep prog (flushSt s)
        ⟨flushAux 0 s.wg (s.pend 0), updWave s.pos 0 (some (p.1, p.2 + 1))⟩
      have h := CfgAsyncStep.wave (flushSt s) 0 p _ hpos hi (by simp)
      rw [show execBvInstr (Cdna3Instr.sWaitcntVscnt k) (waveView (flushSt s).wg 0) =
        waveView (flushSt s).wg 0 from rfl, applyWaveResult_waveView'] at h
      exact h
  | perform w i e hget hpo =>
    obtain rfl : w = 0 := fin1_eq w
    obtain ⟨pre, post, hsplit, hlen⟩ := split_of_getElem? hget
    have hset : (s.pend 0).set i { e with result := some (e.perform s.wg (s.wg.waves 0)) } =
        pre ++ { e with result := some (e.perform s.wg (s.wg.waves 0)) } :: post := by
      rw [hsplit, ← hlen, set_mid]
    have hok := hinv.ok
    have hpw := hinv.pw
    rw [hsplit] at hok hpw
    have hkeys : ∀ q, pendKeys prog.arch q (s.pend 0) =
        pendKeys prog.arch q (pre ++ { e with result := some (e.perform s.wg (s.wg.waves 0)) } :: post) :=
      fun q => by
        rw [hsplit]
        exact (pendKeys_mid (e := e)
          (e' := { e with result := some (e.perform s.wg (s.wg.waves 0)) }) pre post rfl rfl).symm
    refine ⟨⟨?_, ?_, fun p' hp' => ?_⟩, Or.inl ?_⟩
    · simp only [updWave_fin1, hset, List.mem_append, List.mem_cons]
      rintro x (hx | rfl | hx)
      · exact hok x (by simp [hx])
      · exact ⟨(hok e (by simp)).queue, (hok e (by simp)).wf, (hok e (by simp)).sload⟩
      · exact hok x (by simp [hx])
    · simp only [updWave_fin1, hset]
      rw [List.pairwise_append, List.pairwise_cons] at hpw ⊢
      obtain ⟨h1, ⟨h2, h3⟩, h4⟩ := hpw
      refine ⟨h1, ⟨fun b hb => ?_, h3⟩, fun a ha b hb => ?_⟩
      · exact ⟨(h2 b hb).ww, (h2 b hb).wr, (h2 b hb).rw⟩
      · simp only [List.mem_cons] at hb
        rcases hb with rfl | hb
        · have h5 := h4 a ha e (by simp)
          exact ⟨h5.ww, h5.wr, h5.rw⟩
        · exact h4 a ha b (by simp [hb])
    · obtain ⟨Q, hsb, hE⟩ := hinv.sb p' hp'
      simp only [updWave_fin1, hset]
      exact ⟨Q, hsb, hE.congr hkeys⟩
    · unfold flushSt
      simp only [updWave_fin1, hset]
      congr 1
      rw [hsplit]
      refine flushAux_perform 0 s.wg hok hpw hpo.1 (fun x hx hr => ?_)
      obtain ⟨j, hj, hjx⟩ := index_of_mem_pre (L := e :: post) hx
      exact hpo.2 j (hlen ▸ hj) x (by rw [hsplit]; exact hjx) hr
  | retire w i e v hget hres hro =>
    obtain rfl : w = 0 := fin1_eq w
    obtain ⟨pre, post, hsplit, hlen⟩ := split_of_getElem? hget
    have herase : (s.pend 0).eraseIdx i = pre ++ post := by rw [hsplit, ← hlen, eraseIdx_mid]
    have hok := hinv.ok
    have hpw := hinv.pw
    rw [hsplit] at hok hpw
    have he : EntryOk prog.arch e := hok e (by simp)
    -- the retirement order, by membership
    have hidx : ∀ x ∈ pre, ∃ j < i, (s.pend 0)[j]? = some x := fun x hx => by
      obtain ⟨j, hj, hjx⟩ := index_of_mem_pre (L := e :: post) hx
      exact ⟨j, hlen ▸ hj, by rw [hsplit]; exact hjx⟩
    have hord : (e.queue = .lgkm → isSmemInstr e.ins = true ∨
          ∀ x ∈ pre, x.queue = .lgkm → isSmemInstr x.ins = true) ∧
        (e.queue ≠ .lgkm → ∀ x ∈ pre, x.queue ≠ e.queue) := by
      unfold RetireOrderOk at hro
      constructor
      · intro hq
        rw [hq] at hro
        (try simp only at hro)
        rcases hro with h | h
        · exact Or.inl h
        · exact Or.inr fun x hx hxq => by
            obtain ⟨j, hj, hjx⟩ := hidx x hx
            exact h j hj x hjx hxq
      · intro hq x hx
        obtain ⟨j, hj, hjx⟩ := hidx x hx
        cases hqe : e.queue
        · rw [hqe] at hro; (try simp only at hro); exact hro j hj x hjx
        · exact absurd hqe hq
        · rw [hqe] at hro; (try simp only at hro); exact hro j hj x hjx
    have hww : ∀ x ∈ pre, RegDisj (instrWriteRegs prog.arch x.ins) (instrWriteRegs prog.arch e.ins) := by
      intro x hx
      rcases (pw_before hpw rfl x hx).ww with h | ⟨hxv, hev⟩
      · exact h
      · exact absurd (hxv.trans hev.symm) (hord.2 (by rw [hev]; decide) x hx)
    refine ⟨⟨?_, ?_, fun p' hp' => ?_⟩, Or.inl ?_⟩
    · simp only [updWave_fin1, herase]
      intro x hx
      simp only [List.mem_append] at hx
      exact hok x (by rcases hx with hx | hx <;> simp [hx])
    · simp only [updWave_fin1, herase]
      exact hpw.sublist (List.Sublist.append (List.Sublist.refl pre) (List.sublist_cons_self e post))
    · obtain ⟨Q, hsb, hE⟩ := hinv.sb p' hp'
      simp only [updWave_fin1, herase]
      rw [hsplit] at hE
      exact ⟨Q, hsb, hE.erase pre post hok hord.1 hord.2⟩
    · unfold flushSt
      simp only [updWave_fin1, herase]
      congr 1
      rw [hsplit]
      exact flushAux_retire 0 s.wg hok hpw hres hww
  | fallOff w p hpos hi =>
    obtain rfl : w = 0 := fin1_eq w
    refine ⟨⟨hinv.ok, hinv.pw, fun p' hp' => ?_⟩, Or.inr ?_⟩
    · simp at hp'
    · exact CfgAsyncStep.fallOff (flushSt s) 0 p hpos hi
  | barrier hbar hexist =>
    obtain ⟨w₁, hw₁⟩ := hexist
    obtain rfl : w₁ = 0 := fin1_eq w₁
    cases hp0 : s.pos 0 with
    | none => exact absurd hp0 hw₁
    | some p0 =>
      obtain ⟨Q, hsb, hE⟩ := hinv.sb p0 hp0
      refine ⟨⟨hinv.ok, hinv.pw, fun p' hp' => ?_⟩, Or.inr ?_⟩
      · simp only [hp0, Option.map_some, Option.some.injEq] at hp'
        subst hp'
        exact ⟨Q, sbAt_next hsb (hbar 0 p0 hp0), hE⟩
      · exact CfgAsyncStep.barrier (flushSt s) hbar ⟨0, by simp [flushSt, hp0]⟩

/-- **Environment write.** An allowed environment write keeps the invariant and changes the
flushed state only in memory. -/
theorem env_flush {prog : Cdna3Program} {s : InflightState 1 W} (hinv : WaveInv prog s)
    {hbm' : BitVec 64 → BitVec 32} {lds' : Nat → BitVec 32} (henv : EnvWriteOk s hbm' lds') :
    WaveInv prog { s with wg := { s.wg with hbm := hbm', lds := lds' } } ∧
      flushSt { s with wg := { s.wg with hbm := hbm', lds := lds' } } =
        { flushSt s with wg := { (flushSt s).wg with
            hbm := (flushAux 0 { s.wg with hbm := hbm', lds := lds' } (s.pend 0)).hbm
            lds := (flushAux 0 { s.wg with hbm := hbm', lds := lds' } (s.pend 0)).lds } } := by
  refine ⟨⟨hinv.ok, hinv.pw, hinv.sb⟩, ?_⟩
  obtain ⟨hw, hk⟩ := flushAux_envWrite 0 s.wg (s.pend 0) hinv.ok hinv.pw hbm' lds'
    (fun e he hr => henv 0 e he hr)
  show (⟨flushAux 0 { s.wg with hbm := hbm', lds := lds' } (s.pend 0), s.pos⟩ : CfgAsyncState 1 W) = _
  congr 1
  exact BvWorkgroupState.ext_fields rfl rfl hk hw

/-- Complete in-flight executions with environment writes map to immediate executions with
environment writes. -/
theorem flush_envExec {prog : Cdna3Program} (hsafe : CfgSafe prog.toSbCfg)
    (hwf : progInflightWf prog = true)
    {s t : InflightState 1 W} (hinv : WaveInv prog s) (h : InflightEnvExec prog s t) :
    AsyncEnvExec prog (flushSt s) (flushSt t) := by
  induction h with
  | refl => exact AsyncEnvExec.refl _
  | step hst _ ih =>
    obtain ⟨hinv', h⟩ := step_flush hsafe hwf hinv hst
    rcases h with h | h
    · rw [← h]; exact ih hinv'
    · exact AsyncEnvExec.step h (ih hinv')
  | env hbm' lds' hok _ ih =>
    obtain ⟨hinv', heq⟩ := env_flush hinv hok
    have := ih hinv'
    rw [heq] at this
    exact AsyncEnvExec.env _ _ this

theorem flush_exec {prog : Cdna3Program} (hsafe : CfgSafe prog.toSbCfg)
    (hwf : progInflightWf prog = true)
    {s t : InflightState 1 W} (hinv : WaveInv prog s) (h : InflightExec prog s t) :
    CfgAsyncExec prog (flushSt s) (flushSt t) := by
  induction h with
  | refl => exact CfgAsyncExec.refl _
  | step hst _ ih =>
    obtain ⟨hinv', h⟩ := step_flush hsafe hwf hinv hst
    rcases h with h | h
    · rw [← h]; exact ih hinv'
    · exact CfgAsyncExec.step h (ih hinv')

end Wave

/-! ## 8. The single-wave link theorems -/

/-- **Single-wave link with environment writes.** -/
theorem inflightSingleWaveEnvLink (W : Nat) (prog : Cdna3Program) :
    InflightSingleWaveEnvLink W prog := by
  intro hsafe hwf st₀ stF hrun
  exact flush_envExec hsafe hwf (waveInv_init prog st₀) hrun

/-- **Single-wave link.** -/
theorem inflightSingleWaveLink (W : Nat) (prog : Cdna3Program) :
    InflightSingleWaveLink W prog := by
  intro hsafe hwf st₀ stF hrun
  exact flush_exec hsafe hwf (waveInv_init prog st₀) hrun

end OpLean.Lang
