/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.InflightGroup
public import OpLean.Lang.InflightCross
public import OpLean.High.InflightCrossK
public import OpLean.High.CfgAsyncElided
public import OpLean.Lang.InflightWgp

/-!
# The Generic In-Flight Core (`OpLean.High.InflightGeneric`)

The kernel-independent part of the in-flight theorems, over any compiled `GKernel`.

* `InflightFtStep`, `InflightFtExec`, `InflightFtRun`: the in-flight semantics with hardware
  sequential-PC fallthrough (`InflightStep` with `fallOff` replaced by the `fallThrough` rule of
  `CfgFtAsyncStep`), the semantics of the emitted, fallthrough-elided program;
  `inflightFtRun_elide`, `inflightFtRun_compileKernel`: every complete fallthrough in-flight run of
  `elideFallthrough prog` is a complete `InflightRun` of `prog` (blocks ending in `s_endpgm` or
  `s_branch`, in particular every `compileKernel k`);
* `lockWalk_drf_lockRun`: for a compiled kernel with a race-free structured trace `tr`, the
  lock-step walk of the CFG is race free (`DrfAlongLockstep`) and ends in `MProg.lockRun tr st₀`;
* `LockTraceCert k st₀ P`: a structured trace of `k.body` from `st₀`, race free along its lock-step
  run, whose lock-step final state satisfies `P` (the kernel-specific input);
* `GKernel.inflightCheck k NW W`: the program-level side conditions (control purity,
  `progInflightWf`, for `NW ≠ 1` the cross-barrier check `crossOk` (`crossCheck`, or the
  path-sensitive `crossCheckK`) and the WGP-mode coherence check `wgpOk`, and `launchOk NW W`:
  the kernel's wave size is `W` and its required workgroup size is `(NW * W, 1, 1)`);
* `WalkCert prog st₀ P`: every lock-step walk of the CFG is race free and ends in a state
  satisfying `P` (wave-size generic); `walkCert_of_lockTraceCert`, `walkCert_one`;
  `inflight_of_walkCert`, `inflightFt_of_walkCert`, `inflightFt_of_walkCert_vk`: the in-flight
  theorem from a walk-level certificate (for kernels without a structured trace);
* `wgpOk` (`wgpTailCheck` or the fixpoint `wgpCheck`), and `crossOk` (`crossCheck` or the
  path-sensitive `crossCheckK` of `OpLean.High.InflightCrossK`);
* `inflight_of_lockTraceCert`, `inflightFt_of_lockTraceCert`, `inflightFt_of_lockTraceCert_vk`:
  from the check, scoreboard safety, a control-uniform initial state and a certificate, every
  complete in-flight free-running run ends in a state satisfying `P`;
* `drfAlongLockstep_one`, `drfInflight_one`, `lockTraceCert_one`: one wave needs no race-freedom
  argument;
* `lockTraceCert_of_asyncCheck`, `HKernel.cfgAsyncCheck_gkernelInflightCheck`: the adapter for the
  hoisted matrix kernels (`HKernel.asyncCheck` + `HWgMatrixExecWP`); the kernel theorems of
  `OpLean.High.InflightAuto` are derived through it.
-/

@[expose] public section

namespace OpLean.Lang

variable [OpLean.Lang.HwFp]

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
  /-- Every running wave stands at an `s_barrier` (and at least one wave is running; halted waves
  count as arrived, matching AMDGPU hardware); all running waves pass it together. Nothing is drained. -/
  | barrier (s : InflightState NW W) :
      (∀ w p, s.pos w = some p → cfgInstrAt prog p = some .sBarrier) →
      (∃ w, s.pos w ≠ none) →
      InflightFtStep prog s { s with pos := fun w => (s.pos w).map fun p => (p.1, p.2 + 1) }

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

omit [OpLean.Lang.HwFp] in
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
  | barrier hbar hexist =>
    have hbar' : ∀ w p, s.pos w = some p → cfgInstrAt prog p = some .sBarrier :=
      fun w p hp => elideFallthrough_cfgInstrAt_some (hbar w p hp)
    refine ⟨.barrier s hbar' hexist, ?_⟩
    intro u q hq
    cases hpu : s.pos u with
    | none => simp [hpu] at hq
    | some pu =>
      simp only [hpu, Option.map_some, Option.some.injEq] at hq
      subst hq
      exact cfgGoodPos_next hT (hbar' u pu hpu) (by intro h; cases h) (fun t h => by cases h)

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
-- 2. The Lock-Step Walk of a Compiled Kernel
-- ===========================================================================


variable [OpLean.Lang.HwFp]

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
-- 3. The Generic Core
-- ===========================================================================

/-- **Lock-step trace certificate** of a compiled kernel body: a structured trace `tr` of
`k.body` from `st₀`, race free along its lock-step run, whose lock-step final state satisfies
`P`. This is the kernel-specific input of the in-flight theorems; every functional judgment
(`HWgMatrixExecWP`, `HWgExec`, …) reaches the in-flight semantics by producing one. -/
def LockTraceCert {NW W : Nat} (k : GKernel) (st₀ : BvWorkgroupState NW W)
    (P : BvWorkgroupState NW W → Prop) : Prop :=
  ∃ tr : MProg W, GTrace k.body st₀ tr ∧ DrfAlongLockstep tr st₀ ∧ P (MProg.lockRun tr st₀)

theorem LockTraceCert.mono {NW W : Nat} {k : GKernel} {st₀ : BvWorkgroupState NW W}
    {P P' : BvWorkgroupState NW W → Prop} (h : LockTraceCert k st₀ P)
    (hPP : ∀ st, P st → P' st) : LockTraceCert k st₀ P' := by
  obtain ⟨tr, hT, hD, hP⟩ := h
  exact ⟨tr, hT, hD, hPP _ hP⟩

end OpLean.High

namespace OpLean.Lang

open OpLean.AMDGPU


variable [OpLean.Lang.HwFp]

/-- WGP-mode coherence of a program: the linear-time `wgpTailCheck`, or else the fixpoint checker
`wgpCheck` (affordable on small programs; `wgpTailCheck` rejects every program with a barrier or a
backward branch past the first global store). Either is sound for every lock-step walk
(`wgpOk_sound`). -/
def wgpOk (prog : Cdna3Program) : Bool := wgpTailCheck prog || wgpCheck prog

theorem wgpOk_sound {NW W : Nat} {prog : Cdna3Program} (hc : wgpOk prog = true)
    {st : BvWorkgroupState NW W} {σ : List Cdna3Instr}
    (hw : LockWalk prog (some (0, 0)) st σ) : wgpCoherentOk σ := by
  unfold wgpOk at hc
  rcases Bool.or_eq_true_iff.1 hc with h | h
  · exact wgpTailCheck_sound h hw
  · exact wgpCheck_sound h hw

omit [OpLean.Lang.HwFp] in
theorem wgpOk_of_tail {prog : Cdna3Program} (h : wgpTailCheck prog = true) : wgpOk prog = true := by
  simp [wgpOk, h]

/-- The launch the in-flight theorems speak about is the kernel's real launch: the wave size `W`
is the kernel's `wavefrontSize`, and `NW` waves of `W` lanes fill its one-dimensional required
workgroup size (`reqdWorkgroupSize = (NW * W, 1, 1)`). Without it `NW` and `W` would be free
parameters, and a theorem for one wave could be stated for a kernel launched with several. -/
def GKernel.launchOk (k : GKernel) (NW W : Nat) : Bool :=
  decide (k.wavefrontSize = W ∧ NW * W = k.abi.reqdWorkgroupSize.1 ∧
    k.abi.reqdWorkgroupSize.2 = (1, 1))

/-- Program-level side conditions of the in-flight theorems, on the compiled program of a
`GKernel` (no `HKernel` structure), for a launch of `NW` waves of `W` lanes: at least one wave;
control purity of the compiled program and of the kernel body (the condition flag is written only
by compiled loop headers); `progInflightWf`; for more than one wave, the cross-barrier checker
`crossOk` (`crossCheck`, or else the path-sensitive `crossCheckK` of
`OpLean.High.InflightCrossK`) and the WGP-mode hardware-coherence condition `wgpOk` (see
`HKernel.inflightCheck` and `OpLean.Lang.InflightWgp`); and `launchOk NW W` (the launch is the
kernel's own).

`crossOk` is needed by the proofs only for several waves: with one wave there is no pair of
distinct waves (`drfInflight_one`). `wgpOk` is not used by any proof; it delimits the programs for
which the coherent-HBM model of the in-flight semantics is faithful to WGP-mode hardware. Not
requiring it for one wave is a **modelling assumption**, not a theorem: a single wave's vector
memory operations go through one CU's L0 cache, so a wave's own global store is visible to its
own later global load of the same address (the stale-L0 hazard `wgpCoherentOk` excludes needs a
store by a wave on the other CU of the WGP). -/
def GKernel.inflightCheck (k : GKernel) (NW W : Nat) : Bool :=
  decide (0 < NW) && (compileKernel k).ctrlPure &&
    k.body.checkAll instrCtrlPure (fun _ => true) &&
    progInflightWf (compileKernel k) &&
    (decide (NW = 1) || (wgpOk (compileKernel k) && crossOk (compileKernel k))) &&
    k.launchOk NW W

/-- The facts certified by `GKernel.inflightCheck`. -/
structure GKernel.InflightFacts (k : GKernel) (NW W : Nat) : Prop where
  nwPos : 0 < NW
  ctrlPure : (compileKernel k).ctrlPure = true
  bodyCtrlPure : k.body.checkAll instrCtrlPure (fun _ => true) = true
  wf : progInflightWf (compileKernel k) = true
  multi : NW = 1 ∨ (wgpOk (compileKernel k) = true ∧ crossOk (compileKernel k) = true)
  launch : k.wavefrontSize = W ∧ NW * W = k.abi.reqdWorkgroupSize.1 ∧
    k.abi.reqdWorkgroupSize.2 = (1, 1)

omit [OpLean.Lang.HwFp] in
theorem GKernel.inflightCheck_sound {k : GKernel} {NW W : Nat}
    (h : k.inflightCheck NW W = true) : k.InflightFacts NW W := by
  unfold GKernel.inflightCheck GKernel.launchOk at h
  simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨hNW, hC⟩, hP⟩, hW⟩, hX⟩, hL⟩ := h
  exact ⟨hNW, hC, hP, hW, hX, hL⟩

omit [OpLean.Lang.HwFp] in
/-- `GKernel.inflightCheck` fixes the launch: the kernel's wave size is `W` and its required
workgroup size is `(NW * W, 1, 1)`. -/
theorem GKernel.inflightCheck_launch {k : GKernel} {NW W : Nat}
    (h : k.inflightCheck NW W = true) :
    k.wavefrontSize = W ∧ k.abi.reqdWorkgroupSize = (NW * W, 1, 1) := by
  obtain ⟨hW, h1, h2⟩ := (GKernel.inflightCheck_sound h).launch
  exact ⟨hW, Prod.ext h1.symm h2⟩

omit [OpLean.Lang.HwFp] in
/-- Assemble `GKernel.inflightCheck` for any number of waves from `wgpOk` and `crossOk`. -/
theorem GKernel.inflightCheck_of {k : GKernel} {NW W : Nat} (hNW : 0 < NW)
    (hC : (compileKernel k).ctrlPure = true)
    (hP : k.body.checkAll instrCtrlPure (fun _ => true) = true)
    (hW : progInflightWf (compileKernel k) = true) (hG : wgpOk (compileKernel k) = true)
    (hX : crossOk (compileKernel k) = true) (hL : k.launchOk NW W = true) :
    k.inflightCheck NW W = true := by
  unfold GKernel.inflightCheck
  simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq]
  exact ⟨⟨⟨⟨⟨hNW, hC⟩, hP⟩, hW⟩, Or.inr ⟨hG, hX⟩⟩, hL⟩

omit [OpLean.Lang.HwFp] in
/-- Assemble `GKernel.inflightCheck` for one wave (no `wgpOk`, no `crossOk`). -/
theorem GKernel.inflightCheck_one_of {k : GKernel} {W : Nat}
    (hC : (compileKernel k).ctrlPure = true)
    (hP : k.body.checkAll instrCtrlPure (fun _ => true) = true)
    (hW : progInflightWf (compileKernel k) = true) (hL : k.launchOk 1 W = true) :
    k.inflightCheck 1 W = true := by
  unfold GKernel.inflightCheck
  simp [hC, hP, hW, hL]

/-- For more than one wave, `GKernel.inflightCheck` includes the WGP-mode coherence check: every
lock-step walk of the compiled program satisfies `wgpCoherentOk`. -/
theorem GKernel.inflightCheck_wgp {k : GKernel} {NW W : Nat} (h : k.inflightCheck NW W = true)
    (hNW : NW ≠ 1) {W' : Nat} {st : BvWorkgroupState NW W'} {σ : List Cdna3Instr}
    (hw : LockWalk (compileKernel k) (some (0, 0)) st σ) : wgpCoherentOk σ := by
  rcases (GKernel.inflightCheck_sound h).multi with h1 | ⟨hG, _⟩
  · exact absurd h1 hNW
  · exact wgpOk_sound hG hw

end OpLean.Lang

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU


variable [OpLean.Lang.HwFp]

omit [OpLean.Lang.HwFp] in
/-- With one wave every trace is race free along its lock-step run (there is no pair of distinct
waves). -/
theorem drfAlongLockstep_one {W : Nat} (tr : MProg W) (st : BvWorkgroupState 1 W) :
    DrfAlongLockstep tr st := by
  intro _ _ _ _ u₁ u₂ _ _ _ hne
  exact absurd (Fin.ext (by have := u₁.isLt; have := u₂.isLt; omega)) hne

/-- With one wave every walk is race free over flight intervals. -/
theorem drfInflight_one {W : Nat} (arch : String) (σ : List Cdna3Instr)
    (st : BvWorkgroupState 1 W) : DrfInflightAlongLockstep arch σ st := by
  intro _ _ _ _ u₁ u₂ _ _ hne
  exact absurd (Fin.ext (by have := u₁.isLt; have := u₂.isLt; omega)) hne

/-- With one wave a lock-step trace certificate needs no race-freedom argument. -/
theorem lockTraceCert_one {W : Nat} {k : GKernel} {st₀ : BvWorkgroupState 1 W}
    {P : BvWorkgroupState 1 W → Prop} {tr : MProg W} (hT : GTrace k.body st₀ tr)
    (hP : P (MProg.lockRun tr st₀)) : LockTraceCert k st₀ P :=
  ⟨tr, hT, drfAlongLockstep_one tr st₀, hP⟩

omit [OpLean.Lang.HwFp] in
/-- The ABI initial workgroup state is control-uniform (every wave starts with the same scalar
registers and condition flag). -/
theorem ctrlUniform_abiInit (NW W : Nat) (abi : GAbiConfig) (hbm : BitVec 64 → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    CtrlUniform (abiInitBvWorkgroupState NW W abi hbm kernarg wgX wgY wgZ) :=
  fun _ _ => ⟨rfl, rfl⟩

/-- **Walk-level certificate** of a program: every lock-step walk of its CFG from `(0, 0)` and
`st₀` is race free along its lock-step run and ends in a state satisfying `P`. This is the input
of the link theorem itself; `LockTraceCert` (a structured trace of the kernel body) produces it
through `lockWalk_drf_lockRun` (`walkCert_of_lockTraceCert`), and kernels without a structured
trace (low-level `GStmt` bodies, single-wave functional judgments on `BvCfgExec`) can provide it
directly. Unlike `LockTraceCert` it is generic in the wave size. -/
def WalkCert {NW W : Nat} (prog : Cdna3Program) (st₀ : BvWorkgroupState NW W)
    (P : BvWorkgroupState NW W → Prop) : Prop :=
  ∀ σ : List Cdna3Instr, LockWalk prog (some (0, 0)) st₀ σ →
    DrfAlongLockstep (σ.map (cfgItem (W := W))) st₀ ∧ P (MProg.lockRun (σ.map cfgItem) st₀)

theorem WalkCert.mono {NW W : Nat} {prog : Cdna3Program} {st₀ : BvWorkgroupState NW W}
    {P P' : BvWorkgroupState NW W → Prop} (h : WalkCert prog st₀ P)
    (hPP : ∀ st, P st → P' st) : WalkCert prog st₀ P' :=
  fun σ hw => ⟨(h σ hw).1, hPP _ (h σ hw).2⟩

/-- With one wave a walk-level certificate needs no race-freedom argument. -/
theorem walkCert_one {W : Nat} {prog : Cdna3Program} {st₀ : BvWorkgroupState 1 W}
    {P : BvWorkgroupState 1 W → Prop}
    (h : ∀ σ, LockWalk prog (some (0, 0)) st₀ σ → P (MProg.lockRun (σ.map cfgItem) st₀)) :
    WalkCert prog st₀ P :=
  fun σ hw => ⟨drfAlongLockstep_one _ _, h σ hw⟩

/-- A lock-step trace certificate gives a walk-level certificate of the compiled program. -/
theorem walkCert_of_lockTraceCert {NW : Nat} {k : GKernel} (hNW : 0 < NW)
    (hP : k.body.checkAll instrCtrlPure (fun _ => true) = true)
    {st₀ : BvWorkgroupState NW 32} (hU : CtrlUniform st₀) {P : BvWorkgroupState NW 32 → Prop}
    (hL : LockTraceCert k st₀ P) : WalkCert (compileKernel k) st₀ P := by
  intro σ hW
  obtain ⟨tr, hT, hD, hQ⟩ := hL
  obtain ⟨hDσ, hLR⟩ := lockWalk_drf_lockRun hNW _ hT hD hP hU hW
  exact ⟨hDσ, by rw [hLR]; exact hQ⟩

/-- **Generic in-flight theorem from a walk-level certificate (compiled CFG, any wave size).** -/
theorem inflight_of_walkCert {NW W : Nat} {k : GKernel} (hI : k.inflightCheck NW W = true)
    (hSafe : CfgSafe (compileKernel k).toSbCfg) {st₀ : BvWorkgroupState NW W}
    (hU : CtrlUniform st₀) {P : BvWorkgroupState NW W → Prop}
    (hC : WalkCert (compileKernel k) st₀ P) :
    ∀ stF, InflightRun (compileKernel k) st₀ stF → P stF := by
  intro stF hRun
  have F := GKernel.inflightCheck_sound hI
  obtain ⟨σ, hW, hEq⟩ := inflightWorkgroupLink NW W _ F.nwPos F.ctrlPure hSafe F.wf _ stF hU hRun
  obtain ⟨hDσ, hQ⟩ := hC σ hW
  have hDI : DrfInflightAlongLockstep (compileKernel k).arch σ st₀ := by
    rcases F.multi with rfl | ⟨_, hX⟩
    · exact drfInflight_one _ _ _
    · exact crossOk_drfInflight hX F.ctrlPure F.nwPos hW hDσ
  rw [hEq hDI]
  exact hQ

/-- As `inflight_of_walkCert`, for the emitted (fallthrough-elided) program. -/
theorem inflightFt_of_walkCert {NW W : Nat} {k : GKernel} (hI : k.inflightCheck NW W = true)
    (hSafe : CfgSafe (compileKernel k).toSbCfg) {st₀ : BvWorkgroupState NW W}
    (hU : CtrlUniform st₀) {P : BvWorkgroupState NW W → Prop}
    (hC : WalkCert (compileKernel k) st₀ P) :
    ∀ stF, InflightFtRun (elideFallthrough (compileKernel k)) st₀ stF → P stF :=
  fun stF hRun => inflight_of_walkCert hI hSafe hU hC stF (inflightFtRun_compileKernel k hRun)

/-- As `inflightFt_of_walkCert`, for a verified kernel (scoreboard safety from the kernel). -/
theorem inflightFt_of_walkCert_vk {NW W : Nat} (vk : VerifiedKernel)
    (hI : vk.kernel.inflightCheck NW W = true) {st₀ : BvWorkgroupState NW W}
    (hU : CtrlUniform st₀) {P : BvWorkgroupState NW W → Prop}
    (hC : WalkCert vk.compiled st₀ P) :
    ∀ stF, InflightFtRun vk.compiledOptimized st₀ stF → P stF :=
  inflightFt_of_walkCert hI vk.compiled_cfgSafe hU hC

/-- **Generic in-flight theorem (compiled CFG).** From `GKernel.inflightCheck`, scoreboard safety
of the compiled program, a control-uniform initial state and a lock-step trace certificate, every
complete in-flight run of the compiled control-flow graph by free-running waves (`InflightRun`)
ends in a state satisfying `P`. The proof: `lockWalk_drf_lockRun` transfers race freedom and the
final state from the certificate's trace to every lock-step walk of the CFG
(`walkCert_of_lockTraceCert`); then `inflight_of_walkCert`: `inflightWorkgroupLink` gives the
lock-step walk `σ` of the run, and `crossOk_drfInflight` (or `drfInflight_one` for one wave) gives
race freedom over flight intervals, the proviso of the link. -/
theorem inflight_of_lockTraceCert {NW : Nat} {k : GKernel} (hI : k.inflightCheck NW 32 = true)
    (hSafe : CfgSafe (compileKernel k).toSbCfg) {st₀ : BvWorkgroupState NW 32}
    (hU : CtrlUniform st₀) {P : BvWorkgroupState NW 32 → Prop} (hL : LockTraceCert k st₀ P) :
    ∀ stF, InflightRun (compileKernel k) st₀ stF → P stF :=
  have F := GKernel.inflightCheck_sound hI
  inflight_of_walkCert hI hSafe hU (walkCert_of_lockTraceCert F.nwPos F.bodyCtrlPure hU hL)

/-- **Generic in-flight theorem (emitted program).** As `inflight_of_lockTraceCert`, for every
complete in-flight run with sequential-PC fallthrough (`InflightFtRun`) of the fallthrough-elided
compiled program (`VerifiedKernel.compiledOptimized`). -/
theorem inflightFt_of_lockTraceCert {NW : Nat} {k : GKernel} (hI : k.inflightCheck NW 32 = true)
    (hSafe : CfgSafe (compileKernel k).toSbCfg) {st₀ : BvWorkgroupState NW 32}
    (hU : CtrlUniform st₀) {P : BvWorkgroupState NW 32 → Prop} (hL : LockTraceCert k st₀ P) :
    ∀ stF, InflightFtRun (elideFallthrough (compileKernel k)) st₀ stF → P stF :=
  fun stF hRun => inflight_of_lockTraceCert hI hSafe hU hL stF (inflightFtRun_compileKernel k hRun)

/-- **Generic in-flight theorem for a verified kernel.** Scoreboard safety comes from the
`VerifiedKernel` itself; the program is the one its `.co` certificate encodes. -/
theorem inflightFt_of_lockTraceCert_vk {NW : Nat} (vk : VerifiedKernel)
    (hI : vk.kernel.inflightCheck NW 32 = true) {st₀ : BvWorkgroupState NW 32}
    (hU : CtrlUniform st₀) {P : BvWorkgroupState NW 32 → Prop}
    (hL : LockTraceCert vk.kernel st₀ P) :
    ∀ stF, InflightFtRun vk.compiledOptimized st₀ stF → P stF :=
  inflightFt_of_lockTraceCert hI vk.compiled_cfgSafe hU hL

-- ===========================================================================
-- 4. Class H: the Hoisted Matrix Kernels (`HKernel.asyncCheck`)
-- ===========================================================================

/-- **Adapter for `HWgMatrixExecWP` with `HKernel.asyncCheck`.** `lowerHKernel_lockTrace_of_check`
as a lock-step trace certificate. -/
theorem lockTraceCert_of_asyncCheck {hk : HKernel} {NW : Nat} (hC : hk.asyncCheck NW = true)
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
    LockTraceCert (lowerHKernel hk)
      (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ))
      (fun st => ∃ hstF : HWgMatrixState NW, st.hbm = hstF.hbm ∧ st.lds = hstF.lds ∧ Q hstF) := by
  obtain ⟨tr, hT, hD, hstF, hH, hL, hQ⟩ :=
    lowerHKernel_lockTrace_of_check hC ptrs u32s wgX wgY hBounds kernarg hka hbmInit wgZ hExecWP
  exact ⟨tr, hT, hD, hstF, hH, hL, hQ⟩

omit [OpLean.Lang.HwFp] in
/-- The matrix well-formedness check pins the architecture and the launch: `gfx1100` and
`blockDim = (NW * 32, 1, 1)`. -/
theorem HKernel.wfForWgMatrixRefinement_launch {hk : HKernel} {NW : Nat}
    (h : hk.wfForWgMatrixRefinement NW = true) :
    hk.arch = "gfx1100" ∧ hk.blockDim = (NW * 32, 1, 1) := by
  unfold HKernel.wfForWgMatrixRefinement at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  exact ⟨h.1.1.1.1.1.1.1.1.1.1.1.1.1, h.1.1.1.1.1.1.1.1.2⟩

omit [OpLean.Lang.HwFp] in
/-- A `gfx1100` high-level kernel with `blockDim = (NW * 32, 1, 1)` lowers to a kernel whose
launch is `NW` Wave32s. -/
theorem lowerHKernel_launchOk {hk : HKernel} {NW : Nat} (hA : hk.arch = "gfx1100")
    (hB : hk.blockDim = (NW * 32, 1, 1)) : (lowerHKernel hk).launchOk NW 32 = true := by
  have hWs : (lowerHKernel hk).wavefrontSize = 32 := by
    show (if hk.arch == "gfx1100" then 32 else 64) = 32
    rw [hA]; rfl
  have hR : (lowerHKernel hk).abi.reqdWorkgroupSize = (NW * 32, 1, 1) := by
    show (buildAbiConfig hk).reqdWorkgroupSize = _
    show hk.blockDim = _
    exact hB
  unfold GKernel.launchOk
  rw [hWs, hR]
  simp

omit [OpLean.Lang.HwFp] in
/-- `HKernel.cfgAsyncCheck` with `progInflightWf`, `wgpTailCheck` and `crossCheck` of the compiled
program gives `GKernel.inflightCheck` of the lowered kernel, for its launch of `NW` Wave32s. -/
theorem HKernel.cfgAsyncCheck_gkernelInflightCheck {hk : HKernel} {NW : Nat}
    (hC : hk.cfgAsyncCheck NW = true)
    (hW : progInflightWf (compileKernel (lowerHKernel hk)) = true)
    (hG : wgpTailCheck (compileKernel (lowerHKernel hk)) = true)
    (hX : crossCheck (compileKernel (lowerHKernel hk)) = true) :
    (lowerHKernel hk).inflightCheck NW 32 = true := by
  obtain ⟨hA, hCtrl, hP⟩ := HKernel.cfgAsyncCheck_sound hC
  obtain ⟨_, F⟩ := HKernel.asyncCheck_sound hA
  obtain ⟨hArch, hB⟩ := HKernel.wfForWgMatrixRefinement_launch F.wf
  exact GKernel.inflightCheck_of (by have := F.nwGt; omega) hCtrl hP hW (wgpOk_of_tail hG)
    (crossOk_of_crossCheck hX) (lowerHKernel_launchOk hArch hB)

end OpLean.High
