/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.InflightGroup
public import OpLean.High.CfgAsyncElided
public import OpLean.High.InflightCrossCerts
public import OpLean.Lang.InflightWgp

/-!
# In-Flight Memory Operations on the Compiled Kernels (`OpLean.High.InflightAuto`)

Plugs the workgroup link `inflightWorkgroupLink` (`OpLean.Lang.InflightGroup`) into the kernel
theorems of `OpLean.High.CfgAsyncAuto` / `OpLean.High.CfgAsyncElided`.

* `InflightFtStep`, `InflightFtExec`, `InflightFtRun`: the in-flight semantics with hardware
  sequential-PC fallthrough (`InflightStep` with `fallOff` replaced by the `fallThrough` rule of
  `CfgFtAsyncStep`), the semantics of fallthrough-elided programs (`compiledOptimized` and the
  emitted `vk.emitted`);
  `inflightFtRun_elide`, `inflightFtRun_compileKernel`: every complete fallthrough in-flight run of
  `elideFallthrough prog` is a complete `InflightRun` of `prog` (blocks ending in `s_endpgm` or
  `s_branch`, in particular every `compileKernel k`);
* `HKernel.inflightCheck`: `HKernel.cfgAsyncCheck` plus the decidable side conditions
  `progInflightWf`, `crossCheck` of the compiled program, and the hardware-coherence condition
  `wgpTailCheck` (WGP mode: no global load after a global store of an earlier barrier epoch; not
  used by the proofs, it delimits the kernels for which the coherent-`hbm` model is faithful, see
  `OpLean.Lang.InflightWgp`);
* `lockWalk_drf_lockRun`: for a compiled kernel with a race-free structured trace `tr`, the
  lock-step walk of the CFG is race free (`DrfAlongLockstep`) and ends in `MProg.lockRun tr st₀`;
* `lowerHKernel_inflight_of_check` (generic, compiled CFG), `lowerHKernel_inflightFt_of_check`
  (generic, elided CFG), `strongIR_wgMatrix_to_elfCo_opt_inflight_sound` (end to end): from
  `HKernel.inflightCheck` and `CfgSafe` of the compiled program's scoreboard CFG (which every
  `VerifiedKernel` of the kernel provides: `cfgSafe_of_verified`; or `checkSyncAuto`:
  `cfgSafe_of_checkSyncAuto`), every complete in-flight free-running run satisfies the `StrongIR`
  postcondition. The proof: `inflightWorkgroupLink` gives the walk `σ` and, under
  `DrfInflightAlongLockstep σ`, the lock-step final state; `crossCheck_drfInflight` gives
  `DrfInflightAlongLockstep σ` from `DrfAlongLockstep σ` (`lockWalk_drf_lockRun`);
* `…_inflightCheck`, `…_cfgSafe`, `…_inflight_refines_hbm_bv`: the eleven hoisted `128×128` GEMM
  kernels, for the emitted program under `InflightFtRun`. `crossCheck` of each compiled kernel is
  proved in `OpLean.High.InflightCrossCerts` from chunked `decide +kernel` facts (a single
  `decide +kernel` on `crossCheck` needs more than 10 GB for the larger kernels).
-/

@[expose] public section

namespace OpLean.Lang

-- ===========================================================================
-- 1. In-Flight Semantics with Sequential-PC Fallthrough
-- ===========================================================================

/-- One step of the in-flight machine with sequential-PC fallthrough: `InflightStep`, except that
a wave past the end of its block continues at `cfgFtNext` (as in `CfgFtAsyncStep`). -/
inductive InflightFtStep {NW W : Nat} (prog : Cdna3Program) :
    InflightState NW W → InflightState NW W → Prop where
  /-- A non-memory, non-synchronisation instruction acts immediately (`execBvInstr`). -/
  | exec (s : InflightState NW W) (w : Fin NW) (p : CfgPos) (ins : Cdna3Instr) :
      s.pos w = some p → cfgInstrAt prog p = some ins →
      hwQueue? prog.arch ins = none → isSyncInstr ins = false →
      InflightFtStep prog s
        { s with
          wg := applyWaveResult s.wg w (execBvInstr ins (waveView s.wg w))
          pos := updWave s.pos w (cfgSucc p ins (execBvInstr ins (waveView s.wg w)).scc) }
  /-- A memory instruction is issued. -/
  | issue (s : InflightState NW W) (w : Fin NW) (p : CfgPos) (ins : Cdna3Instr) (q : MemQueue) :
      s.pos w = some p → cfgInstrAt prog p = some ins → hwQueue? prog.arch ins = some q →
      InflightFtStep prog s
        { s with
          pos := updWave s.pos w (cfgSucc p ins (s.wg.waves w).scc)
          pend := updWave s.pend w
            (s.pend w ++ [{ ins := ins, queue := q, issueRegs := s.wg.waves w }]) }
  /-- `s_waitcnt vm lgkm` passes when the counters are small enough. -/
  | waitcnt (s : InflightState NW W) (w : Fin NW) (p : CfgPos) (vm lgkm : Nat) :
      s.pos w = some p → cfgInstrAt prog p = some (.sWaitcnt vm lgkm) →
      queueCount .vm (s.pend w) ≤ vm → queueCount .lgkm (s.pend w) ≤ lgkm →
      InflightFtStep prog s { s with pos := updWave s.pos w (some (p.1, p.2 + 1)) }
  /-- `s_waitcnt_vscnt k` passes when the `vs` counter is at most `k`. -/
  | waitVs (s : InflightState NW W) (w : Fin NW) (p : CfgPos) (k : Nat) :
      s.pos w = some p → cfgInstrAt prog p = some (.sWaitcntVscnt k) →
      queueCount .vs (s.pend w) ≤ k →
      InflightFtStep prog s { s with pos := updWave s.pos w (some (p.1, p.2 + 1)) }
  /-- Entry `i` of wave `w` performs its memory access. -/
  | perform (s : InflightState NW W) (w : Fin NW) (i : Nat) (e : InflightOp W) :
      (s.pend w)[i]? = some e → PerformOk (s.pend w) (s.wg.waves w) i e →
      InflightFtStep prog s
        { s with
          wg := { s.wg with
            hbm := (e.perform s.wg (s.wg.waves w)).hbm
            lds := (e.perform s.wg (s.wg.waves w)).lds }
          pend := updWave s.pend w
            ((s.pend w).set i { e with result := some (e.perform s.wg (s.wg.waves w)) }) }
  /-- Performed entry `i` of wave `w` retires, writing its destination registers. -/
  | retire (s : InflightState NW W) (w : Fin NW) (i : Nat) (e : InflightOp W)
      (v : BvWaveState W) :
      (s.pend w)[i]? = some e → e.result = some v → RetireOrderOk (s.pend w) i e →
      InflightFtStep prog s
        { s with
          wg := { s.wg with waves := updWave s.wg.waves w (retireRegs e.ins (s.wg.waves w) v) }
          pend := updWave s.pend w ((s.pend w).eraseIdx i) }
  /-- Wave `w` is past the end of its block: it falls through to the next physical block
  (`cfgFtNext`), or halts if there is none (its in-flight entries continue). -/
  | fallThrough (s : InflightState NW W) (w : Fin NW) (p : CfgPos) :
      s.pos w = some p → cfgInstrAt prog p = none →
      InflightFtStep prog s { s with pos := updWave s.pos w (cfgFtNext prog p) }
  /-- Every wave stands at an `s_barrier`; all pass it together. Nothing is drained. -/
  | barrier (s : InflightState NW W) (ps : Fin NW → CfgPos) :
      (∀ w, s.pos w = some (ps w)) → (∀ w, cfgInstrAt prog (ps w) = some .sBarrier) →
      InflightFtStep prog s { s with pos := fun w => some ((ps w).1, (ps w).2 + 1) }

/-- Reflexive-transitive closure of `InflightFtStep`. -/
inductive InflightFtExec {NW W : Nat} (prog : Cdna3Program) :
    InflightState NW W → InflightState NW W → Prop where
  | refl (s : InflightState NW W) : InflightFtExec prog s s
  | step {s₁ s₂ s₃ : InflightState NW W} :
      InflightFtStep prog s₁ s₂ → InflightFtExec prog s₂ s₃ → InflightFtExec prog s₁ s₃

/-- A complete in-flight fallthrough run: all waves start at `(0, 0)` with nothing in flight; at
the end every wave has halted and every in-flight operation has performed and retired. -/
def InflightFtRun {NW W : Nat} (prog : Cdna3Program) (st₀ stF : BvWorkgroupState NW W) : Prop :=
  InflightFtExec prog ⟨st₀, fun _ => some (0, 0), fun _ => []⟩ ⟨stF, fun _ => none, fun _ => []⟩

/-- Every wave of `s` stands at a good position of `prog`. -/
def InflightState.Good {NW W : Nat} (prog : Cdna3Program) (s : InflightState NW W) : Prop :=
  ∀ w p, s.pos w = some p → CfgGoodPos prog p

theorem inflightState_good_upd {NW W : Nat} {prog : Cdna3Program} {s : InflightState NW W}
    (hG : s.Good prog) {w : Fin NW} {x : Option CfgPos} (hx : ∀ p, x = some p → CfgGoodPos prog p) :
    ∀ u p, updWave s.pos w x u = some p → CfgGoodPos prog p := by
  intro u p hp
  by_cases hu : u = w
  · subst hu; rw [updWave_self] at hp; exact hx p hp
  · rw [updWave_ne _ _ hu] at hp; exact hG u p hp

theorem inflightFtStep_elide_sim {NW W : Nat} {prog : Cdna3Program}
    (hT : ∀ b ∈ prog.blocks, EndsInTermOrBranch b.instrs) {s s' : InflightState NW W}
    (h : InflightFtStep (elideFallthrough prog) s s') (hG : s.Good prog) :
    InflightStep prog s s' ∧ s'.Good prog := by
  cases h with
  | exec w p ins hp hins hq hs =>
    have hins' := elideFallthrough_cfgInstrAt_some hins
    exact ⟨.exec s w p ins hp hins' hq hs,
      inflightState_good_upd hG (fun q hq' => cfgGoodPos_succ hT hins' hq')⟩
  | issue w p ins q hp hins hq =>
    have hins' := elideFallthrough_cfgInstrAt_some hins
    exact ⟨.issue s w p ins q hp hins' hq,
      inflightState_good_upd hG (fun q' hq' => cfgGoodPos_succ hT hins' hq')⟩
  | waitcnt w p vm lgkm hp hins h1 h2 =>
    have hins' := elideFallthrough_cfgInstrAt_some hins
    exact ⟨.waitcnt s w p vm lgkm hp hins' h1 h2, inflightState_good_upd hG (fun q hq => by
      cases hq; exact cfgGoodPos_next hT hins' (by intro h; cases h) (fun t h => by cases h))⟩
  | waitVs w p k hp hins h1 =>
    have hins' := elideFallthrough_cfgInstrAt_some hins
    exact ⟨.waitVs s w p k hp hins' h1, inflightState_good_upd hG (fun q hq => by
      cases hq; exact cfgGoodPos_next hT hins' (by intro h; cases h) (fun t h => by cases h))⟩
  | perform w i e hget hpo => exact ⟨.perform s w i e hget hpo, hG⟩
  | retire w i e v hget hres hro => exact ⟨.retire s w i e v hget hres hro, hG⟩
  | fallThrough w p hp hnone =>
    cases hb : prog.blocks[p.1]? with
    | none =>
      have hFt : cfgFtNext (elideFallthrough prog) p = none := by
        simp [cfgFtNext, elideFallthrough_blocks_getElem?, hb]
      have hnone' : cfgInstrAt prog p = none := by simp [cfgInstrAt, hb]
      rw [hFt]
      exact ⟨.fallOff s w p hp hnone', inflightState_good_upd hG (fun q hq => by cases hq)⟩
    | some blk =>
      rcases hG w p hp with hb' | hs
      · rw [hb] at hb'; cases hb'
      obtain ⟨x, hx⟩ := Option.isSome_iff_exists.1 hs
      obtain ⟨nid, rfl, hFt⟩ := elideFallthrough_fallThrough hb hx hnone
      rw [hFt]
      have e : ({ s with
            wg := applyWaveResult s.wg w (execBvInstr (.sBranch nid) (waveView s.wg w))
            pos := updWave s.pos w
              (cfgSucc p (.sBranch nid) (execBvInstr (.sBranch nid) (waveView s.wg w)).scc) } :
            InflightState NW W) =
          { s with pos := updWave s.pos w (some (nid, 0)) } := by
        show ({ s with wg := applyWaveResult s.wg w (waveView s.wg w)
                       pos := updWave s.pos w (some (nid, 0)) } : InflightState NW W) = _
        rw [applyWaveResult_waveView_self]
      exact ⟨e ▸ InflightStep.exec s w p _ hp hx rfl rfl,
        inflightState_good_upd hG (fun q hq => by cases hq; exact cfgGoodPos_target hT nid)⟩
  | barrier ps hps hbar =>
    have hbar' : ∀ w, cfgInstrAt prog (ps w) = some .sBarrier :=
      fun w => elideFallthrough_cfgInstrAt_some (hbar w)
    refine ⟨.barrier s ps hps hbar', ?_⟩
    intro u q hq
    simp only [Option.some.injEq] at hq
    subst hq
    exact cfgGoodPos_next hT (hbar' u) (by intro h; cases h) (fun t h => by cases h)

/-- **Simulation.** For a program whose blocks all end in `s_endpgm` or `s_branch`, every
in-flight fallthrough execution of the elided program from a state whose waves stand at good
positions is an `InflightExec` of the original program between the same states. -/
theorem inflightFtExec_elide_sim {NW W : Nat} {prog : Cdna3Program}
    (hT : ∀ b ∈ prog.blocks, EndsInTermOrBranch b.instrs) {s t : InflightState NW W}
    (h : InflightFtExec (elideFallthrough prog) s t) (hG : s.Good prog) :
    InflightExec prog s t := by
  induction h with
  | refl s => exact .refl s
  | step hs _ ih =>
    obtain ⟨hs', hG'⟩ := inflightFtStep_elide_sim hT hs hG
    exact .step hs' (ih hG')

/-- **Complete runs.** -/
theorem inflightFtRun_elide {NW W : Nat} {prog : Cdna3Program}
    (hT : ∀ b ∈ prog.blocks, EndsInTermOrBranch b.instrs) {st₀ stF : BvWorkgroupState NW W}
    (h : InflightFtRun (elideFallthrough prog) st₀ stF) : InflightRun prog st₀ stF :=
  inflightFtExec_elide_sim hT h fun _ p hp => by
    obtain rfl : ((0, 0) : CfgPos) = p := Option.some.inj hp
    exact cfgGoodPos_target hT 0

/-- **Complete runs of compiled kernels.** Every complete in-flight fallthrough run of
`elideFallthrough (compileKernel k)` (= `vk.compiledOptimized` for `vk.kernel = k`) is a complete
`InflightRun` of `compileKernel k`. -/
theorem inflightFtRun_compileKernel {NW W : Nat} (k : GKernel) {st₀ stF : BvWorkgroupState NW W}
    (h : InflightFtRun (elideFallthrough (compileKernel k)) st₀ stF) :
    InflightRun (compileKernel k) st₀ stF :=
  inflightFtRun_elide (compileKernel_contiguous_and_terminated k).2 h

end OpLean.Lang

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

-- ===========================================================================
-- 2. The Check
-- ===========================================================================

/-- `HKernel.cfgAsyncCheck` plus the side conditions of the in-flight link theorems on the
compiled program (`progInflightWf` and the cross-barrier checker `crossCheck`), plus the
hardware-coherence condition `wgpTailCheck`: the descriptor runs the workgroup in WGP mode, where
a global load may read a stale per-CU L0 line written by another wave's global store (no
`buffer_gl0_inv`/`glc` is emitted); `wgpTailCheck` (the linear-time sufficient form of `wgpCheck`,
cheap enough for `decide +kernel`) rejects every program in which a global load may follow a
global store of an earlier barrier epoch, which is when the model's coherent `hbm` is faithful. -/
def HKernel.inflightCheck (hk : HKernel) (NW : Nat) : Bool :=
  hk.cfgAsyncCheck NW && progInflightWf (compileKernel (lowerHKernel hk)) &&
    wgpTailCheck (compileKernel (lowerHKernel hk)) && crossCheck (compileKernel (lowerHKernel hk))

theorem HKernel.inflightCheck_sound {hk : HKernel} {NW : Nat} (h : hk.inflightCheck NW = true) :
    hk.cfgAsyncCheck NW = true ∧ progInflightWf (compileKernel (lowerHKernel hk)) = true ∧
      wgpTailCheck (compileKernel (lowerHKernel hk)) = true ∧
      crossCheck (compileKernel (lowerHKernel hk)) = true := by
  unfold HKernel.inflightCheck at h
  simp only [Bool.and_eq_true] at h
  exact ⟨h.1.1.1, h.1.1.2, h.1.2, h.2⟩

/-- Assemble `HKernel.inflightCheck` from its four parts. -/
theorem HKernel.inflightCheck_of {hk : HKernel} {NW : Nat} (hC : hk.cfgAsyncCheck NW = true)
    (hW : progInflightWf (compileKernel (lowerHKernel hk)) = true)
    (hS : wgpTailCheck (compileKernel (lowerHKernel hk)) = true)
    (hX : crossCheck (compileKernel (lowerHKernel hk)) = true) : hk.inflightCheck NW = true := by
  unfold HKernel.inflightCheck
  rw [hC, hW, hS, hX]
  rfl

/-- Scoreboard safety of the compiled program from any verified kernel of `hk`. -/
theorem cfgSafe_of_verified {hk : HKernel} (vk : VerifiedKernel) (hVk : vk.kernel = lowerHKernel hk) :
    CfgSafe (compileKernel (lowerHKernel hk)).toSbCfg := by
  have h := vk.compiled_cfgSafe
  unfold VerifiedKernel.compiled at h
  rw [hVk] at h
  exact h

/-- Scoreboard safety of the compiled program from the `checkSyncAuto` fact that
`compileToVerifiedKernel` takes. -/
theorem cfgSafe_of_checkSyncAuto {hk : HKernel} {postS : AbsScoreboard}
    (h : checkSyncAuto (lowerHKernel hk).arch emptyAbs (lowerHKernel hk).body = some postS) :
    CfgSafe (compileKernel (lowerHKernel hk)).toSbCfg :=
  compileKernel_toSbCfg_safe _ (checkSyncAuto_sound _ _ _ _ h)

-- ===========================================================================
-- 3. The Lock-Step Walk of a Compiled Kernel
-- ===========================================================================

/-- For a compiled kernel whose body writes the condition flag only through compiled loop headers
and has a structured trace `tr` race free along its lock-step run, the lock-step walk of the CFG
from `(0, 0)` is race free along its lock-step run and ends in `MProg.lockRun tr st₀`. -/
theorem lockWalk_drf_lockRun {NW : Nat} (hNW : 0 < NW) (k : GKernel)
    {st₀ : BvWorkgroupState NW 32} {tr : MProg 32}
    (hT : GTrace k.body st₀ tr) (hD : DrfAlongLockstep tr st₀)
    (hP : k.body.checkAll instrCtrlPure (fun _ => true) = true)
    (hU : ∀ w w' : Fin NW, (st₀.waves w).sgprs = (st₀.waves w').sgprs ∧
      (st₀.waves w).scc = (st₀.waves w').scc)
    {σ : List Cdna3Instr} (hW : LockWalk (compileKernel k) (some (0, 0)) st₀ σ) :
    DrfAlongLockstep (σ.map (cfgItem (W := 32))) st₀ ∧
      MProg.lockRun (σ.map (cfgItem (W := 32))) st₀ = MProg.lockRun tr st₀ := by
  have hSU : CtrlUniform st₀ := hU
  obtain ⟨σ₁, hPath, hRef⟩ := hT.lockPath_of_checkAll (compileKernel k) 0 (compileStmtLen k.body)
    (bvProgBlocksMatch_compileKernel k) hP hSU
  obtain ⟨b, hb⟩ := (hT.sccUniformAlong hP hSU).last
  have hW1 : LockWalk (compileKernel k) (some (compileStmtLen k.body, 0))
      (MProg.lockRun tr st₀) [Cdna3Instr.sEndpgm] :=
    LockWalk.step _ _ b _ (cfgInstrAt_compileKernel_exit k)
      (fun w => by
        show ((MProg.lockRun [MItem.op (instrOp .sEndpgm)] _).waves w).scc = b
        rw [lockRun_sEndpgm]; exact hb w)
      (LockWalk.halted _)
  obtain rfl := LockWalk.det hNW hW (hPath.walk hW1)
  have hRef' : TraceRefines st₀ ((σ₁ ++ [Cdna3Instr.sEndpgm]).map (cfgItem (W := 32))) (tr ++ []) := by
    rw [List.map_append]
    refine TraceRefines.append hRef ?_
    show TraceRefines _ [MItem.op (instrOp .sEndpgm)] []
    exact TraceRefines.insert (fun _ => rfl) (lockRun_sEndpgm _) (TraceRefines.nil _)
  rw [List.append_nil] at hRef'
  exact ⟨hRef'.drf hD, hRef'.lockRun⟩

-- ===========================================================================
-- 4. The Generic Theorems
-- ===========================================================================

/-- **In-flight correctness from one check.** If `hk.inflightCheck NW` holds, the compiled
program's scoreboard CFG is safe and the store bounds hold, every complete run of the compiled
control-flow graph by free-running waves *with in-flight memory operations* (`InflightRun`: memory
instructions perform and retire asynchronously between issue and the guaranteeing `s_waitcnt`,
`s_barrier` drains nothing) ends in a state matching a `StrongIR` final state satisfying `Q`. -/
theorem lowerHKernel_inflight_of_check {hk : HKernel} {NW : Nat} (hI : hk.inflightCheck NW = true)
    (hSafe : CfgSafe (compileKernel (lowerHKernel hk)).toSbCfg)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (wgX wgY : Nat)
    (hBounds : HStoreBoundsOk NW hk.body.storeSites u32s wgX wgY)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgZ : Nat) {Q : HWgMatrixState NW → Prop}
    (hExecWP : HWgMatrixExecWP hk NW hk.body
      { hbm := hbmInit
        lds := fun _ => 0#32
        wgX := wgX
        wgY := wgY
        ptrs := ptrs
        u32s := u32s
        loopIters := fun _ => 0#32
        loopLims := collectPipelinedLoopLims hk.u32Params u32s hk.body (fun _ => 0#32)
        vregs := fun _ _ _ => 0#32 } Q) :
    ∀ stF : BvWorkgroupState NW 32,
      InflightRun (compileKernel (lowerHKernel hk))
        (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      ∃ hstF : HWgMatrixState NW, stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧ Q hstF := by
  intro stF hRun
  obtain ⟨hC, hWf, _hG, hX⟩ := HKernel.inflightCheck_sound hI
  obtain ⟨hA, hCtrl, hP⟩ := HKernel.cfgAsyncCheck_sound hC
  have hNW : 0 < NW := by
    obtain ⟨_, F⟩ := HKernel.asyncCheck_sound hA
    have := F.nwGt
    omega
  obtain ⟨tr, hT, hD, hstF, hH, hL, hQ⟩ :=
    lowerHKernel_lockTrace_of_check hA ptrs u32s wgX wgY hBounds kernarg hka hbmInit wgZ hExecWP
  obtain ⟨σ, hW, hEq⟩ := inflightWorkgroupLink NW 32 _ hNW hCtrl hSafe hWf _ stF
    (fun _ _ => ⟨rfl, rfl⟩) hRun
  obtain ⟨hDσ, hLR⟩ := lockWalk_drf_lockRun hNW _ hT hD hP (fun _ _ => ⟨rfl, rfl⟩) hW
  rw [hEq (crossCheck_drfInflight hX hW hDσ), hLR]
  exact ⟨hstF, hH, hL, hQ⟩

/-- **In-flight correctness of the emitted program.** As `lowerHKernel_inflight_of_check`, for
every complete in-flight run with sequential-PC fallthrough (`InflightFtRun`) of the
fallthrough-elided compiled program. -/
theorem lowerHKernel_inflightFt_of_check {hk : HKernel} {NW : Nat}
    (hI : hk.inflightCheck NW = true) (hSafe : CfgSafe (compileKernel (lowerHKernel hk)).toSbCfg)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (wgX wgY : Nat)
    (hBounds : HStoreBoundsOk NW hk.body.storeSites u32s wgX wgY)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgZ : Nat) {Q : HWgMatrixState NW → Prop}
    (hExecWP : HWgMatrixExecWP hk NW hk.body
      { hbm := hbmInit
        lds := fun _ => 0#32
        wgX := wgX
        wgY := wgY
        ptrs := ptrs
        u32s := u32s
        loopIters := fun _ => 0#32
        loopLims := collectPipelinedLoopLims hk.u32Params u32s hk.body (fun _ => 0#32)
        vregs := fun _ _ _ => 0#32 } Q) :
    ∀ stF : BvWorkgroupState NW 32,
      InflightFtRun (elideFallthrough (compileKernel (lowerHKernel hk)))
        (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      ∃ hstF : HWgMatrixState NW, stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧ Q hstF :=
  fun stF hRun => lowerHKernel_inflight_of_check hI hSafe ptrs u32s wgX wgY hBounds kernarg hka
    hbmInit wgZ hExecWP stF (inflightFtRun_compileKernel _ hRun)

-- ===========================================================================
-- 5. End-to-End
-- ===========================================================================

/-- **Vertical soundness with in-flight memory operations on the fallthrough-elided CFG.** The conclusion of
`strongIR_wgMatrix_to_elfCo_opt_sound` (the `.co` certificate and the lock-step execution of the
fallthrough-elided program) together with: every complete in-flight free-running fallthrough run
of `vk.compiledOptimized` — the program that certificate encodes (the input of the gfx11 emission
stage, not the written binary `vk.emitted`) — satisfies `Q`. Scoreboard safety
comes from `vk` itself (`VerifiedKernel.compiled_cfgSafe`). -/
theorem strongIR_wgMatrix_to_elfCo_opt_inflight_sound {NW : Nat} (hk : HKernel)
    (vk : VerifiedKernel) (noteBytes : ByteArray)
    (hVk : vk.kernel = lowerHKernel hk)
    (hwf : hk.wfForWgMatrixRefinement NW = true)
    (hEnc : checkProgramEncodeBool vk.compiledOptimized = true)
    (hKa32 : vk.compiledOptimized.abi.kernargBytes < 2 ^ 32)
    (hI : hk.inflightCheck NW = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBounds : HStoreBoundsOk NW hk.body.storeSites u32s wgX wgY)
    {Q : HWgMatrixState NW → Prop}
    (hExecWP : HWgMatrixExecWP hk NW hk.body
      { hbm := hbmInit
        lds := fun _ => 0#32
        wgX := wgX
        wgY := wgY
        ptrs := ptrs
        u32s := u32s
        loopIters := fun _ => 0#32
        loopLims := collectPipelinedLoopLims hk.u32Params u32s hk.body (fun _ => 0#32)
        vregs := fun _ _ _ => 0#32 } Q) :
    (∃ (cert : VerticalElfCoCertOptimized vk noteBytes) (stF : BvWorkgroupState NW 32),
      BvWgFallthroughExec vk.compiledOptimized
        (abiInitBvWorkgroupState NW 32 vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∃ hstF : HWgMatrixState NW,
        stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧
        (∀ w : Fin NW, ∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → (stF.waves w).vgprs l r = hstF.vregs w l r) ∧
        Q hstF) ∧
      decodeKernelPropsKernarg cert.desc.kernelProps = true ∧
      decodeRsrc2UserSgprs cert.desc.rsrc2 = 2) ∧
    (∀ stF : BvWorkgroupState NW 32,
      InflightFtRun vk.compiledOptimized
        (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      ∃ hstF : HWgMatrixState NW, stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧ Q hstF) := by
  refine ⟨strongIR_wgMatrix_to_elfCo_opt_sound hk vk noteBytes hVk hwf hEnc hKa32 ptrs u32s
      kernarg hka hbmInit wgX wgY wgZ hExecWP, fun stF hRun => ?_⟩
  have hRun' := inflightFtRun_compileKernel vk.kernel hRun
  rw [hVk] at hRun'
  exact lowerHKernel_inflight_of_check hI (cfgSafe_of_verified vk hVk) ptrs u32s wgX wgY hBounds
    kernarg hka hbmInit wgZ hExecWP stF hRun'

-- ===========================================================================
-- 6. Per-Kernel Instances (the kernels of `GemmAsync` and `GemmEpilogueAsync`)
-- ===========================================================================

open OpLean.High.Examples

set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
/-- `HKernel.inflightCheck` for `gemm128Ablation2x4Hoisted1DeepHK`: `gemm128Ablation2x4Hoisted1Deep_cfgAsyncCheck` plus `progInflightWf`,
`wgpTailCheck` (by kernel evaluation) and `crossCheck` (`…_crossCheck`, `InflightCrossCerts`). -/
theorem gemm128Ablation2x4Hoisted1Deep_inflightCheck : gemm128Ablation2x4Hoisted1DeepHK.inflightCheck 8 = true :=
  HKernel.inflightCheck_of gemm128Ablation2x4Hoisted1Deep_cfgAsyncCheck (by decide +kernel) (by decide +kernel)
    gemm128Ablation2x4Hoisted1Deep_crossCheck

/-- Scoreboard safety of the compiled `gemm128Ablation2x4Hoisted1DeepHK` (from `gemm128Ablation2x4Hoisted1DeepVerified`). -/
theorem gemm128Ablation2x4Hoisted1Deep_cfgSafe : CfgSafe (compileKernel (lowerHKernel gemm128Ablation2x4Hoisted1DeepHK)).toSbCfg :=
  cfgSafe_of_verified gemm128Ablation2x4Hoisted1DeepVerified rfl

set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
/-- `HKernel.inflightCheck` for `multiWaveWmmaGemm128FastRdna3HK`: `multiWaveWmmaGemm128FastRdna3_cfgAsyncCheck` plus `progInflightWf`,
`wgpTailCheck` (by kernel evaluation) and `crossCheck` (`…_crossCheck`, `InflightCrossCerts`). -/
theorem multiWaveWmmaGemm128FastRdna3_inflightCheck : multiWaveWmmaGemm128FastRdna3HK.inflightCheck 8 = true :=
  HKernel.inflightCheck_of multiWaveWmmaGemm128FastRdna3_cfgAsyncCheck (by decide +kernel) (by decide +kernel)
    multiWaveWmmaGemm128FastRdna3_crossCheck

/-- Scoreboard safety of the compiled `multiWaveWmmaGemm128FastRdna3HK` (from `multiWaveWmmaGemm128FastRdna3Verified`). -/
theorem multiWaveWmmaGemm128FastRdna3_cfgSafe : CfgSafe (compileKernel (lowerHKernel multiWaveWmmaGemm128FastRdna3HK)).toSbCfg :=
  cfgSafe_of_verified multiWaveWmmaGemm128FastRdna3Verified rfl

set_option maxHeartbeats 800000 in
/-- **`gemm128Ablation2x4Hoisted1Deep` with in-flight memory operations.** `gemm128Ablation2x4Hoisted1Deep_cfgFtAsync_refines_hbm_bv`
for every complete free-running run with in-flight memory operations and sequential-PC
fallthrough (`InflightFtRun`) of the emitted program: memory instructions perform and
retire at any time between issue and the `s_waitcnt` guaranteeing their retirement, and
`s_barrier` drains nothing. -/
theorem gemm128Ablation2x4Hoisted1Deep_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches gemm128Ablation2x4Hoisted1DeepHK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 1) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 1) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun (elideFallthrough (compileKernel (lowerHKernel gemm128Ablation2x4Hoisted1DeepHK)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig gemm128Ablation2x4Hoisted1DeepHK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 1) (128 * wgY + r) (128 * wgX + c)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) := by
  have hWP := wgGemm128Ablation1Deep_execWP "gemm128_ablation_2x4_hoisted_1deep"
    (some gemm128HoistSpec) ptrs u32s hbmInit wgX wgY Amat BmatT
    hInitA hInitB hBoundA hBoundB hN128 hBoundC
  intro stF hRun
  obtain ⟨hstF, hH, _, hQ⟩ := lowerHKernel_inflightFt_of_check gemm128Ablation2x4Hoisted1Deep_inflightCheck gemm128Ablation2x4Hoisted1Deep_cfgSafe
    ptrs u32s wgX wgY (gemm128_storeBounds (fun x hx => gemm128Ablation2x4Hoisted1Deep_storeSites ▸ hx)
      u32s wgX wgY hN128 hBoundC) kernarg hka hbmInit wgZ hWP stF hRun
  exact ⟨fun r c hr hc => by rw [hH]; exact hQ.1 r c hr hc, fun a ha => by rw [hH]; exact hQ.2 a ha⟩

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128FastRdna3` with in-flight memory operations.** `multiWaveWmmaGemm128FastRdna3_cfgFtAsync_refines_hbm_bv`
for every complete free-running run with in-flight memory operations and sequential-PC
fallthrough (`InflightFtRun`) of the emitted program: memory instructions perform and
retire at any time between issue and the `s_waitcnt` guaranteeing their retirement, and
`s_barrier` drains nothing. -/
theorem multiWaveWmmaGemm128FastRdna3_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128FastRdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun (elideFallthrough (compileKernel (lowerHKernel multiWaveWmmaGemm128FastRdna3HK)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128FastRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) := by
  have hWP := wgFastGemm128_epilogue_execWP
    "multi_wave_wmma_gemm128_fast_rdna3" "mw128_fast_wmma_gemm_grid" [] none
    ptrs u32s (fun _ h => by cases h) hbmInit wgX wgY Amat BmatT
    hInitA hInitB hBoundA hBoundB hN128 hBoundC id (fun _ _ _ _ _ _ hA => fastAccInv_to_transform hA)
  intro stF hRun
  obtain ⟨hstF, hH, _, hQ⟩ := lowerHKernel_inflightFt_of_check multiWaveWmmaGemm128FastRdna3_inflightCheck multiWaveWmmaGemm128FastRdna3_cfgSafe
    ptrs u32s wgX wgY (gemm128_storeBounds (fun _ hx => hx) u32s wgX wgY hN128 hBoundC)
    kernarg hka hbmInit wgZ hWP stF hRun
  exact ⟨fun r c hr hc => by rw [hH]; exact hQ.1 r c hr hc, fun a ha => by rw [hH]; exact hQ.2 a ha⟩

set_option maxHeartbeats 800000 in
/-- Generic in-flight theorem for a hoisted `128×128` GEMM kernel with an element-wise
epilogue `f`, from `HKernel.inflightCheck`, scoreboard safety, its store sites, and its
`StrongIR` judgment, for the emitted program under `InflightFtRun`. -/
theorem gemm128Epilogue_inflight_refines_hbm_bv {hk : HKernel}
    (hI : hk.inflightCheck 8 = true) (hSafe : CfgSafe (compileKernel (lowerHKernel hk)).toSbCfg)
    (hSites : ∀ x ∈ hk.body.storeSites, x ∈ multiWaveWmmaGemm128FastRdna3HK.body.storeSites)
    (f : BitVec 32 → BitVec 32)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32)
    (hWP : HWgMatrixExecWP hk 8 hk.body
      { hbm := hbmInit
        lds := fun _ => 0#32
        wgX := wgX
        wgY := wgY
        ptrs := ptrs
        u32s := u32s
        loopIters := fun _ => 0#32
        loopLims := collectPipelinedLoopLims hk.u32Params u32s hk.body (fun _ => 0#32)
        vregs := fun _ _ _ => 0#32 }
      (fun stF =>
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            f (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a))) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun (elideFallthrough (compileKernel (lowerHKernel hk)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig hk) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            f (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) := by
  intro stF hRun
  obtain ⟨hstF, hH, _, hQ⟩ := lowerHKernel_inflightFt_of_check hI hSafe ptrs u32s wgX wgY
    (gemm128_storeBounds hSites u32s wgX wgY hN128 hBoundC) kernarg hka hbmInit wgZ hWP stF hRun
  exact ⟨fun r c hr hc => by rw [hH]; exact hQ.1 r c hr hc, fun a ha => by rw [hH]; exact hQ.2 a ha⟩

-- ===========================================================================
-- 6.1 `multiWaveWmmaGemm128ReluRdna3HK`
-- ===========================================================================

set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
/-- `HKernel.inflightCheck` for `multiWaveWmmaGemm128ReluRdna3HK`: `multiWaveWmmaGemm128ReluRdna3_cfgAsyncCheck` plus `progInflightWf`,
`wgpTailCheck` (by kernel evaluation) and `crossCheck` (`…_crossCheck`, `InflightCrossCerts`). -/
theorem multiWaveWmmaGemm128ReluRdna3_inflightCheck : multiWaveWmmaGemm128ReluRdna3HK.inflightCheck 8 = true :=
  HKernel.inflightCheck_of multiWaveWmmaGemm128ReluRdna3_cfgAsyncCheck (by decide +kernel) (by decide +kernel)
    multiWaveWmmaGemm128ReluRdna3_crossCheck

/-- Scoreboard safety of the compiled `multiWaveWmmaGemm128ReluRdna3HK` (from `multiWaveWmmaGemm128ReluRdna3Verified`). -/
theorem multiWaveWmmaGemm128ReluRdna3_cfgSafe : CfgSafe (compileKernel (lowerHKernel multiWaveWmmaGemm128ReluRdna3HK)).toSbCfg :=
  cfgSafe_of_verified multiWaveWmmaGemm128ReluRdna3Verified rfl

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128ReluRdna3` with in-flight memory operations.** `multiWaveWmmaGemm128ReluRdna3_cfgFtAsync_refines_hbm_bv`
for every complete free-running run with in-flight memory operations and sequential-PC
fallthrough (`InflightFtRun`) of the emitted program: memory instructions perform and
retire at any time between issue and the `s_waitcnt` guaranteeing their retirement, and
`s_barrier` drains nothing. -/
theorem multiWaveWmmaGemm128ReluRdna3_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128ReluRdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun (elideFallthrough (compileKernel (lowerHKernel multiWaveWmmaGemm128ReluRdna3HK)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128ReluRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            bvEvalValuOp .fmax
              (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))
              0#32 0#32) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  gemm128Epilogue_inflight_refines_hbm_bv multiWaveWmmaGemm128ReluRdna3_inflightCheck multiWaveWmmaGemm128ReluRdna3_cfgSafe multiWaveWmmaGemm128ReluRdna3_storeSites
    (fun x => bvEvalValuOp .fmax x 0#32 0#32)
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_relu_rdna3" "mw128_relu_wmma_gemm_grid" [] (some mw128ReluEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => bvEvalValuOp .fmax x 0#32 0#32)
      (multiWaveWmmaGemm128ReluRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 6.2 `multiWaveWmmaGemm128ScaleRdna3HK`
-- ===========================================================================

set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
/-- `HKernel.inflightCheck` for `multiWaveWmmaGemm128ScaleRdna3HK`: `multiWaveWmmaGemm128ScaleRdna3_cfgAsyncCheck` plus `progInflightWf`,
`wgpTailCheck` (by kernel evaluation) and `crossCheck` (`…_crossCheck`, `InflightCrossCerts`). -/
theorem multiWaveWmmaGemm128ScaleRdna3_inflightCheck : multiWaveWmmaGemm128ScaleRdna3HK.inflightCheck 8 = true :=
  HKernel.inflightCheck_of multiWaveWmmaGemm128ScaleRdna3_cfgAsyncCheck (by decide +kernel) (by decide +kernel)
    multiWaveWmmaGemm128ScaleRdna3_crossCheck

/-- Scoreboard safety of the compiled `multiWaveWmmaGemm128ScaleRdna3HK` (from `multiWaveWmmaGemm128ScaleRdna3Verified`). -/
theorem multiWaveWmmaGemm128ScaleRdna3_cfgSafe : CfgSafe (compileKernel (lowerHKernel multiWaveWmmaGemm128ScaleRdna3HK)).toSbCfg :=
  cfgSafe_of_verified multiWaveWmmaGemm128ScaleRdna3Verified rfl

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128ScaleRdna3` with in-flight memory operations.** `multiWaveWmmaGemm128ScaleRdna3_cfgFtAsync_refines_hbm_bv`
for every complete free-running run with in-flight memory operations and sequential-PC
fallthrough (`InflightFtRun`) of the emitted program: memory instructions perform and
retire at any time between issue and the `s_waitcnt` guaranteeing their retirement, and
`s_barrier` drains nothing. -/
theorem multiWaveWmmaGemm128ScaleRdna3_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128ScaleRdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun (elideFallthrough (compileKernel (lowerHKernel multiWaveWmmaGemm128ScaleRdna3HK)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128ScaleRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            f32Mul
              (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))
              (u32s 3)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  gemm128Epilogue_inflight_refines_hbm_bv multiWaveWmmaGemm128ScaleRdna3_inflightCheck multiWaveWmmaGemm128ScaleRdna3_cfgSafe multiWaveWmmaGemm128ScaleRdna3_storeSites
    (fun x => f32Mul x (u32s 3))
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_scale_rdna3" "mw128_scale_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => f32Mul x (u32s 3))
      (multiWaveWmmaGemm128ScaleRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 6.3 `multiWaveWmmaGemm128BiasAddRdna3HK`
-- ===========================================================================

set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
/-- `HKernel.inflightCheck` for `multiWaveWmmaGemm128BiasAddRdna3HK`: `multiWaveWmmaGemm128BiasAddRdna3_cfgAsyncCheck` plus `progInflightWf`,
`wgpTailCheck` (by kernel evaluation) and `crossCheck` (`…_crossCheck`, `InflightCrossCerts`). -/
theorem multiWaveWmmaGemm128BiasAddRdna3_inflightCheck : multiWaveWmmaGemm128BiasAddRdna3HK.inflightCheck 8 = true :=
  HKernel.inflightCheck_of multiWaveWmmaGemm128BiasAddRdna3_cfgAsyncCheck (by decide +kernel) (by decide +kernel)
    multiWaveWmmaGemm128BiasAddRdna3_crossCheck

/-- Scoreboard safety of the compiled `multiWaveWmmaGemm128BiasAddRdna3HK` (from `multiWaveWmmaGemm128BiasAddRdna3Verified`). -/
theorem multiWaveWmmaGemm128BiasAddRdna3_cfgSafe : CfgSafe (compileKernel (lowerHKernel multiWaveWmmaGemm128BiasAddRdna3HK)).toSbCfg :=
  cfgSafe_of_verified multiWaveWmmaGemm128BiasAddRdna3Verified rfl

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128BiasAddRdna3` with in-flight memory operations.** `multiWaveWmmaGemm128BiasAddRdna3_cfgFtAsync_refines_hbm_bv`
for every complete free-running run with in-flight memory operations and sequential-PC
fallthrough (`InflightFtRun`) of the emitted program: memory instructions perform and
retire at any time between issue and the `s_waitcnt` guaranteeing their retirement, and
`s_barrier` drains nothing. -/
theorem multiWaveWmmaGemm128BiasAddRdna3_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128BiasAddRdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun (elideFallthrough (compileKernel (lowerHKernel multiWaveWmmaGemm128BiasAddRdna3HK)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128BiasAddRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            f32Add (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  gemm128Epilogue_inflight_refines_hbm_bv multiWaveWmmaGemm128BiasAddRdna3_inflightCheck multiWaveWmmaGemm128BiasAddRdna3_cfgSafe multiWaveWmmaGemm128BiasAddRdna3_storeSites
    (fun x => f32Add x (u32s 3))
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_bias_add_rdna3" "mw128_bias_add_wmma_gemm_grid" ["BETA"] (some mw128BiasAddEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => f32Add x (u32s 3))
      (multiWaveWmmaGemm128BiasAddRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 6.4 `multiWaveWmmaGemm128ScaleReluRdna3HK`
-- ===========================================================================

set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
/-- `HKernel.inflightCheck` for `multiWaveWmmaGemm128ScaleReluRdna3HK`: `multiWaveWmmaGemm128ScaleReluRdna3_cfgAsyncCheck` plus `progInflightWf`,
`wgpTailCheck` (by kernel evaluation) and `crossCheck` (`…_crossCheck`, `InflightCrossCerts`). -/
theorem multiWaveWmmaGemm128ScaleReluRdna3_inflightCheck : multiWaveWmmaGemm128ScaleReluRdna3HK.inflightCheck 8 = true :=
  HKernel.inflightCheck_of multiWaveWmmaGemm128ScaleReluRdna3_cfgAsyncCheck (by decide +kernel) (by decide +kernel)
    multiWaveWmmaGemm128ScaleReluRdna3_crossCheck

/-- Scoreboard safety of the compiled `multiWaveWmmaGemm128ScaleReluRdna3HK` (from `multiWaveWmmaGemm128ScaleReluRdna3Verified`). -/
theorem multiWaveWmmaGemm128ScaleReluRdna3_cfgSafe : CfgSafe (compileKernel (lowerHKernel multiWaveWmmaGemm128ScaleReluRdna3HK)).toSbCfg :=
  cfgSafe_of_verified multiWaveWmmaGemm128ScaleReluRdna3Verified rfl

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128ScaleReluRdna3` with in-flight memory operations.** `multiWaveWmmaGemm128ScaleReluRdna3_cfgFtAsync_refines_hbm_bv`
for every complete free-running run with in-flight memory operations and sequential-PC
fallthrough (`InflightFtRun`) of the emitted program: memory instructions perform and
retire at any time between issue and the `s_waitcnt` guaranteeing their retirement, and
`s_barrier` drains nothing. -/
theorem multiWaveWmmaGemm128ScaleReluRdna3_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128ScaleReluRdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun (elideFallthrough (compileKernel (lowerHKernel multiWaveWmmaGemm128ScaleReluRdna3HK)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128ScaleReluRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            bvEvalValuOp .fmax
              (f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3))
              0#32 0#32) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  gemm128Epilogue_inflight_refines_hbm_bv multiWaveWmmaGemm128ScaleReluRdna3_inflightCheck multiWaveWmmaGemm128ScaleReluRdna3_cfgSafe multiWaveWmmaGemm128ScaleReluRdna3_storeSites
    (fun x => bvEvalValuOp .fmax (f32Mul x (u32s 3)) 0#32 0#32)
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_scale_relu_rdna3" "mw128_scale_relu_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleReluEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => bvEvalValuOp .fmax (f32Mul x (u32s 3)) 0#32 0#32)
      (multiWaveWmmaGemm128ScaleReluRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 6.5 `multiWaveWmmaGemm128AffineRdna3HK`
-- ===========================================================================

set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
/-- `HKernel.inflightCheck` for `multiWaveWmmaGemm128AffineRdna3HK`: `multiWaveWmmaGemm128AffineRdna3_cfgAsyncCheck` plus `progInflightWf`,
`wgpTailCheck` (by kernel evaluation) and `crossCheck` (`…_crossCheck`, `InflightCrossCerts`). -/
theorem multiWaveWmmaGemm128AffineRdna3_inflightCheck : multiWaveWmmaGemm128AffineRdna3HK.inflightCheck 8 = true :=
  HKernel.inflightCheck_of multiWaveWmmaGemm128AffineRdna3_cfgAsyncCheck (by decide +kernel) (by decide +kernel)
    multiWaveWmmaGemm128AffineRdna3_crossCheck

/-- Scoreboard safety of the compiled `multiWaveWmmaGemm128AffineRdna3HK` (from `multiWaveWmmaGemm128AffineRdna3Verified`). -/
theorem multiWaveWmmaGemm128AffineRdna3_cfgSafe : CfgSafe (compileKernel (lowerHKernel multiWaveWmmaGemm128AffineRdna3HK)).toSbCfg :=
  cfgSafe_of_verified multiWaveWmmaGemm128AffineRdna3Verified rfl

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128AffineRdna3` with in-flight memory operations.** `multiWaveWmmaGemm128AffineRdna3_cfgFtAsync_refines_hbm_bv`
for every complete free-running run with in-flight memory operations and sequential-PC
fallthrough (`InflightFtRun`) of the emitted program: memory instructions perform and
retire at any time between issue and the `s_waitcnt` guaranteeing their retirement, and
`s_barrier` drains nothing. -/
theorem multiWaveWmmaGemm128AffineRdna3_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128AffineRdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun (elideFallthrough (compileKernel (lowerHKernel multiWaveWmmaGemm128AffineRdna3HK)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128AffineRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            f32Add (f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3)) (u32s 4)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  gemm128Epilogue_inflight_refines_hbm_bv multiWaveWmmaGemm128AffineRdna3_inflightCheck multiWaveWmmaGemm128AffineRdna3_cfgSafe multiWaveWmmaGemm128AffineRdna3_storeSites
    (fun x => f32Add (f32Mul x (u32s 3)) (u32s 4))
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_affine_rdna3" "mw128_affine_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => f32Add (f32Mul x (u32s 3)) (u32s 4))
      (multiWaveWmmaGemm128AffineRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 6.6 `multiWaveWmmaGemm128AffineReluRdna3HK`
-- ===========================================================================

set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
/-- `HKernel.inflightCheck` for `multiWaveWmmaGemm128AffineReluRdna3HK`: `multiWaveWmmaGemm128AffineReluRdna3_cfgAsyncCheck` plus `progInflightWf`,
`wgpTailCheck` (by kernel evaluation) and `crossCheck` (`…_crossCheck`, `InflightCrossCerts`). -/
theorem multiWaveWmmaGemm128AffineReluRdna3_inflightCheck : multiWaveWmmaGemm128AffineReluRdna3HK.inflightCheck 8 = true :=
  HKernel.inflightCheck_of multiWaveWmmaGemm128AffineReluRdna3_cfgAsyncCheck (by decide +kernel) (by decide +kernel)
    multiWaveWmmaGemm128AffineReluRdna3_crossCheck

/-- Scoreboard safety of the compiled `multiWaveWmmaGemm128AffineReluRdna3HK` (from `multiWaveWmmaGemm128AffineReluRdna3Verified`). -/
theorem multiWaveWmmaGemm128AffineReluRdna3_cfgSafe : CfgSafe (compileKernel (lowerHKernel multiWaveWmmaGemm128AffineReluRdna3HK)).toSbCfg :=
  cfgSafe_of_verified multiWaveWmmaGemm128AffineReluRdna3Verified rfl

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128AffineReluRdna3` with in-flight memory operations.** `multiWaveWmmaGemm128AffineReluRdna3_cfgFtAsync_refines_hbm_bv`
for every complete free-running run with in-flight memory operations and sequential-PC
fallthrough (`InflightFtRun`) of the emitted program: memory instructions perform and
retire at any time between issue and the `s_waitcnt` guaranteeing their retirement, and
`s_barrier` drains nothing. -/
theorem multiWaveWmmaGemm128AffineReluRdna3_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128AffineReluRdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun (elideFallthrough (compileKernel (lowerHKernel multiWaveWmmaGemm128AffineReluRdna3HK)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128AffineReluRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            bvEvalValuOp .fmax
              (f32Add (f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3)) (u32s 4))
              0#32 0#32) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  gemm128Epilogue_inflight_refines_hbm_bv multiWaveWmmaGemm128AffineReluRdna3_inflightCheck multiWaveWmmaGemm128AffineReluRdna3_cfgSafe multiWaveWmmaGemm128AffineReluRdna3_storeSites
    (fun x => bvEvalValuOp .fmax (f32Add (f32Mul x (u32s 3)) (u32s 4)) 0#32 0#32)
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_affine_relu_rdna3" "mw128_affine_relu_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineReluEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => bvEvalValuOp .fmax (f32Add (f32Mul x (u32s 3)) (u32s 4)) 0#32 0#32)
      (multiWaveWmmaGemm128AffineReluRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 6.7 `multiWaveWmmaGemm128Exp2Rdna3HK`
-- ===========================================================================

set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
/-- `HKernel.inflightCheck` for `multiWaveWmmaGemm128Exp2Rdna3HK`: `multiWaveWmmaGemm128Exp2Rdna3_cfgAsyncCheck` plus `progInflightWf`,
`wgpTailCheck` (by kernel evaluation) and `crossCheck` (`…_crossCheck`, `InflightCrossCerts`). -/
theorem multiWaveWmmaGemm128Exp2Rdna3_inflightCheck : multiWaveWmmaGemm128Exp2Rdna3HK.inflightCheck 8 = true :=
  HKernel.inflightCheck_of multiWaveWmmaGemm128Exp2Rdna3_cfgAsyncCheck (by decide +kernel) (by decide +kernel)
    multiWaveWmmaGemm128Exp2Rdna3_crossCheck

/-- Scoreboard safety of the compiled `multiWaveWmmaGemm128Exp2Rdna3HK` (from `multiWaveWmmaGemm128Exp2Rdna3Verified`). -/
theorem multiWaveWmmaGemm128Exp2Rdna3_cfgSafe : CfgSafe (compileKernel (lowerHKernel multiWaveWmmaGemm128Exp2Rdna3HK)).toSbCfg :=
  cfgSafe_of_verified multiWaveWmmaGemm128Exp2Rdna3Verified rfl

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128Exp2Rdna3` with in-flight memory operations.** `multiWaveWmmaGemm128Exp2Rdna3_cfgFtAsync_refines_hbm_bv`
for every complete free-running run with in-flight memory operations and sequential-PC
fallthrough (`InflightFtRun`) of the emitted program: memory instructions perform and
retire at any time between issue and the `s_waitcnt` guaranteeing their retirement, and
`s_barrier` drains nothing. -/
theorem multiWaveWmmaGemm128Exp2Rdna3_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128Exp2Rdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun (elideFallthrough (compileKernel (lowerHKernel multiWaveWmmaGemm128Exp2Rdna3HK)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128Exp2Rdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            bvEvalValuOp .exp (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) 0#32 0#32) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  gemm128Epilogue_inflight_refines_hbm_bv multiWaveWmmaGemm128Exp2Rdna3_inflightCheck multiWaveWmmaGemm128Exp2Rdna3_cfgSafe multiWaveWmmaGemm128Exp2Rdna3_storeSites
    (fun x => bvEvalValuOp .exp x 0#32 0#32)
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_exp2_rdna3" "mw128_exp2_wmma_gemm_grid" [] (some mw128Exp2Epilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => bvEvalValuOp .exp x 0#32 0#32)
      (multiWaveWmmaGemm128Exp2Rdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 6.8 `multiWaveWmmaGemm128SquareRdna3HK`
-- ===========================================================================

set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
/-- `HKernel.inflightCheck` for `multiWaveWmmaGemm128SquareRdna3HK`: `multiWaveWmmaGemm128SquareRdna3_cfgAsyncCheck` plus `progInflightWf`,
`wgpTailCheck` (by kernel evaluation) and `crossCheck` (`…_crossCheck`, `InflightCrossCerts`). -/
theorem multiWaveWmmaGemm128SquareRdna3_inflightCheck : multiWaveWmmaGemm128SquareRdna3HK.inflightCheck 8 = true :=
  HKernel.inflightCheck_of multiWaveWmmaGemm128SquareRdna3_cfgAsyncCheck (by decide +kernel) (by decide +kernel)
    multiWaveWmmaGemm128SquareRdna3_crossCheck

/-- Scoreboard safety of the compiled `multiWaveWmmaGemm128SquareRdna3HK` (from `multiWaveWmmaGemm128SquareRdna3Verified`). -/
theorem multiWaveWmmaGemm128SquareRdna3_cfgSafe : CfgSafe (compileKernel (lowerHKernel multiWaveWmmaGemm128SquareRdna3HK)).toSbCfg :=
  cfgSafe_of_verified multiWaveWmmaGemm128SquareRdna3Verified rfl

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128SquareRdna3` with in-flight memory operations.** `multiWaveWmmaGemm128SquareRdna3_cfgFtAsync_refines_hbm_bv`
for every complete free-running run with in-flight memory operations and sequential-PC
fallthrough (`InflightFtRun`) of the emitted program: memory instructions perform and
retire at any time between issue and the `s_waitcnt` guaranteeing their retirement, and
`s_barrier` drains nothing. -/
theorem multiWaveWmmaGemm128SquareRdna3_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128SquareRdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun (elideFallthrough (compileKernel (lowerHKernel multiWaveWmmaGemm128SquareRdna3HK)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128SquareRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            f32Mul
              (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))
              (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c))) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  gemm128Epilogue_inflight_refines_hbm_bv multiWaveWmmaGemm128SquareRdna3_inflightCheck multiWaveWmmaGemm128SquareRdna3_cfgSafe multiWaveWmmaGemm128SquareRdna3_storeSites
    (fun x => f32Mul x x)
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_square_rdna3" "mw128_square_wmma_gemm_grid" [] (some mw128SquareEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => f32Mul x x)
      (multiWaveWmmaGemm128SquareRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 6.9 `multiWaveWmmaGemm128ClampLowRdna3HK`
-- ===========================================================================

set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
/-- `HKernel.inflightCheck` for `multiWaveWmmaGemm128ClampLowRdna3HK`: `multiWaveWmmaGemm128ClampLowRdna3_cfgAsyncCheck` plus `progInflightWf`,
`wgpTailCheck` (by kernel evaluation) and `crossCheck` (`…_crossCheck`, `InflightCrossCerts`). -/
theorem multiWaveWmmaGemm128ClampLowRdna3_inflightCheck : multiWaveWmmaGemm128ClampLowRdna3HK.inflightCheck 8 = true :=
  HKernel.inflightCheck_of multiWaveWmmaGemm128ClampLowRdna3_cfgAsyncCheck (by decide +kernel) (by decide +kernel)
    multiWaveWmmaGemm128ClampLowRdna3_crossCheck

/-- Scoreboard safety of the compiled `multiWaveWmmaGemm128ClampLowRdna3HK` (from `multiWaveWmmaGemm128ClampLowRdna3Verified`). -/
theorem multiWaveWmmaGemm128ClampLowRdna3_cfgSafe : CfgSafe (compileKernel (lowerHKernel multiWaveWmmaGemm128ClampLowRdna3HK)).toSbCfg :=
  cfgSafe_of_verified multiWaveWmmaGemm128ClampLowRdna3Verified rfl

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128ClampLowRdna3` with in-flight memory operations.** `multiWaveWmmaGemm128ClampLowRdna3_cfgFtAsync_refines_hbm_bv`
for every complete free-running run with in-flight memory operations and sequential-PC
fallthrough (`InflightFtRun`) of the emitted program: memory instructions perform and
retire at any time between issue and the `s_waitcnt` guaranteeing their retirement, and
`s_barrier` drains nothing. -/
theorem multiWaveWmmaGemm128ClampLowRdna3_inflight_refines_hbm_bv
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches multiWaveWmmaGemm128ClampLowRdna3HK ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)
    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))
    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + 2) →
      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =
        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))
    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + 2) + 16)) < 2 ^ 32)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    ∀ stF : BvWorkgroupState 8 32,
      InflightFtRun (elideFallthrough (compileKernel (lowerHKernel multiWaveWmmaGemm128ClampLowRdna3HK)))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128ClampLowRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            bvEvalValuOp .fmax (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3) 0#32) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  gemm128Epilogue_inflight_refines_hbm_bv multiWaveWmmaGemm128ClampLowRdna3_inflightCheck multiWaveWmmaGemm128ClampLowRdna3_cfgSafe multiWaveWmmaGemm128ClampLowRdna3_storeSites
    (fun x => bvEvalValuOp .fmax x (u32s 3) 0#32)
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_clamp_low_rdna3" "mw128_clamp_low_wmma_gemm_grid" ["LO"] (some mw128ClampLowEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => bvEvalValuOp .fmax x (u32s 3) 0#32)
      (multiWaveWmmaGemm128ClampLowRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

end OpLean.High
