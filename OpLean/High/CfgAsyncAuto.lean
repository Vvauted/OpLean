/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.CfgAsync
public import OpLean.High.CfgTrace
public import OpLean.High.AsyncAuto
public import OpLean.High.GemmEpilogueAsync

/-!
# Free-Running Waves on the Compiled CFG: Automatic Correctness (`OpLean.High.CfgAsyncAuto`)

`OpLean.High.AsyncAuto` proves the postcondition for every free-running execution of the
*instruction trace* of the compiled kernel body. This file lifts the result to the compiled
control-flow graph itself (`compileKernel (lowerHKernel hk)`), executed by waves that each have
their own program counter and branch on their own condition flag (`CfgAsyncRun`):

* `HKernel.cfgAsyncCheck`: `HKernel.asyncCheck` plus control purity of the compiled program
  (`Cdna3Program.ctrlPure`) and absence of user flag writes in the kernel body;
* `lowerHKernel_lockTrace`: the structured trace of the compiled body, its race freedom and its
  postcondition in one statement;
* `cfgAsyncRun_eq_lockRun`: for a kernel body with a race-free structured trace `tr`, every
  complete free-running CFG run ends in `MProg.lockRun tr st₀`
  (`cfgAsyncRun_lockWalk` + `GTrace.lockPath_of_checkAll` + the exit block + `TraceRefines` +
  `MProg.async_eq_lockstep`);
* `lowerHKernel_cfgAsync_of_check`, `strongIR_wgMatrix_to_elfCo_opt_cfgAsync_sound`: the generic
  and the end-to-end theorems;
* `…_cfgAsyncCheck`, `…_cfgAsync_refines_hbm_bv`: the eleven hoisted `128×128` GEMM kernels of
  `OpLean.High.GemmAsync` and `OpLean.High.GemmEpilogueAsync` on the free-running CFG.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. The Check
-- ===========================================================================

/-- `HKernel.asyncCheck`, plus: every instruction of the compiled program is control-pure, and
the compiled kernel body writes the condition flag only through compiled loop headers. -/
def HKernel.cfgAsyncCheck (hk : HKernel) (NW : Nat) : Bool :=
  hk.asyncCheck NW && (compileKernel (lowerHKernel hk)).ctrlPure &&
    (lowerHKernel hk).body.checkAll instrCtrlPure (fun _ => true)

omit [OpLean.Lang.HwFp] in
theorem HKernel.cfgAsyncCheck_sound {hk : HKernel} {NW : Nat} (h : hk.cfgAsyncCheck NW = true) :
    hk.asyncCheck NW = true ∧ (compileKernel (lowerHKernel hk)).ctrlPure = true ∧
      (lowerHKernel hk).body.checkAll instrCtrlPure (fun _ => true) = true := by
  unfold HKernel.cfgAsyncCheck at h
  simp only [Bool.and_eq_true] at h
  exact ⟨h.1.1, h.1.2, h.2⟩

omit [OpLean.Lang.HwFp] in
/-- Assemble `HKernel.cfgAsyncCheck` from its three parts. -/
theorem HKernel.cfgAsyncCheck_of {hk : HKernel} {NW : Nat} (hA : hk.asyncCheck NW = true)
    (hC : (compileKernel (lowerHKernel hk)).ctrlPure = true)
    (hP : (lowerHKernel hk).body.checkAll instrCtrlPure (fun _ => true) = true) :
    hk.cfgAsyncCheck NW = true := by
  unfold HKernel.cfgAsyncCheck
  rw [hA, hC, hP]
  rfl

-- ===========================================================================
-- 2. The Structured Trace of the Compiled Body
-- ===========================================================================

/-- The compiled kernel body has a structured trace from the ABI initial state that is race free
along its lock-step run and whose lock-step final state satisfies the `StrongIR`
postcondition. -/
theorem lowerHKernel_lockTrace {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    (env : HMatUnrollEnv NW hk.body.storeSites)
    (hHoist : hk.hoistMatrixAddrs = some hs) (L : LeafLemmas hk NW hs env)
    (hwf : hk.wfForWgMatrixRefinement NW = true)
    (hSafe : SmemLayoutSafe hk.smemTiles NW hk.body = true)
    (hHbm : hk.body.checkSameEpochHbmSafe = true)
    (hLS : hk.body.checkLoadStoreEpochs = true)
    (hAsync : hk.body.asyncOk hk NW hs [] true = true)
    (hPro : (emitAbiLoadPrologue hk).checkAll (fun ins => !instrTouchesMem ins) (fun _ => true) = true)
    (hProBar : (emitAbiLoadPrologue hk).hasBarrier = false)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches hk env.ptrs env.u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgZ : Nat) {Q : HWgMatrixState NW → Prop}
    (hExecWP : HWgMatrixExecWP hk NW hk.body
      { hbm := hbmInit
        lds := fun _ => 0#32
        wgX := env.wgX
        wgY := env.wgY
        ptrs := env.ptrs
        u32s := env.u32s
        loopIters := fun _ => 0#32
        loopLims := collectPipelinedLoopLims hk.u32Params env.u32s hk.body (fun _ => 0#32)
        vregs := fun _ _ _ => 0#32 } Q) :
    ∃ tr : MProg 32,
      GTrace (lowerHKernel hk).body
        (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
          (BitVec.ofNat 32 env.wgX) (BitVec.ofNat 32 env.wgY) (BitVec.ofNat 32 wgZ)) tr ∧
      DrfAlongLockstep tr
        (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
          (BitVec.ofNat 32 env.wgX) (BitVec.ofNat 32 env.wgY) (BitVec.ofNat 32 wgZ)) ∧
      ∃ hstF : HWgMatrixState NW,
        (MProg.lockRun tr (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
          (BitVec.ofNat 32 env.wgX) (BitVec.ofNat 32 env.wgY) (BitVec.ofNat 32 wgZ))).hbm =
            hstF.hbm ∧
        (MProg.lockRun tr (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
          (BitVec.ofNat 32 env.wgX) (BitVec.ofNat 32 env.wgY) (BitVec.ofNat 32 wgZ))).lds =
            hstF.lds ∧
        Q hstF := by
  obtain ⟨tr, hT, hQ⟩ := bvWgGStmtWP_gtrace
    (lowerHKernelRaw_wgMatrix_bvWgGStmtWP hk hwf env.ptrs env.u32s kernarg hka hbmInit
      env.wgX env.wgY wgZ hExecWP)
  have hD := lowerHKernelRaw_trace_drf env hHoist L hwf hSafe hHbm hLS hAsync hPro hProBar
    kernarg hka hbmInit wgZ hT
  obtain ⟨hstF, hm, hq⟩ := hQ
  have hBody : (lowerHKernel hk).body = insertAutoSync hk.arch (lowerHKernelRaw hk) := rfl
  exact ⟨tr, hBody ▸ (GTrace.insertAutoSync_iff hk.arch (lowerHKernelRaw hk) _ tr).2 hT, hD,
    hstF, hm.hbm_eq, hm.lds_eq, hq⟩

/-- `lowerHKernel_lockTrace` from `HKernel.asyncCheck` and the store bounds. -/
theorem lowerHKernel_lockTrace_of_check {hk : HKernel} {NW : Nat} (hC : hk.asyncCheck NW = true)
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
    ∃ tr : MProg 32,
      GTrace (lowerHKernel hk).body
        (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) tr ∧
      DrfAlongLockstep tr
        (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) ∧
      ∃ hstF : HWgMatrixState NW,
        (MProg.lockRun tr (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ))).hbm = hstF.hbm ∧
        (MProg.lockRun tr (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ))).lds = hstF.lds ∧
        Q hstF := by
  obtain ⟨hs, F⟩ := HKernel.asyncCheck_sound hC
  let env := HMatUnrollEnv.ofSingleTensor hk.body.storeSites F.single ptrs u32s wgX wgY hBounds
  exact lowerHKernel_lockTrace env F.hoist (leafLemmas_of_ctx env F.ctx) F.wf F.safe F.hbm
    F.loadStore F.async F.pro F.proBar kernarg hka hbmInit wgZ hExecWP

-- ===========================================================================
-- 3. Free-Running CFG Runs End in the Lock-Step State
-- ===========================================================================

/-- `s_endpgm` is an operation of empty footprint whose lock-step effect is the identity. -/
theorem lockRun_sEndpgm {NW W : Nat} (st : BvWorkgroupState NW W) :
    MProg.lockRun [MItem.op (instrOp (W := W) .sEndpgm)] st = st := by
  rw [MProg.lockRun_instrOp_private _ rfl]
  rfl

omit [OpLean.Lang.HwFp] in
/-- The exit block of a compiled kernel holds `s_endpgm`. -/
theorem cfgInstrAt_compileKernel_exit (k : GKernel) :
    cfgInstrAt (compileKernel k) (compileStmtLen k.body, 0) = some .sEndpgm := by
  unfold cfgInstrAt
  have hlen : (compileStmtAux 0 (compileStmtLen k.body) k.body).length = compileStmtLen k.body :=
    compileStmtAux_length k.body 0 (compileStmtLen k.body)
  dsimp only [compileKernel]
  rw [List.getElem?_append_right (by omega), hlen, Nat.sub_self]
  rfl

/-- **Free-running CFG runs end in the lock-step state.** For a compiled kernel whose program is
control-pure and whose body writes the condition flag only through compiled loop headers, and a
start state in which all waves agree on their scalar registers and condition flag: if the body has
a structured trace `tr` that is race free along its lock-step run, every complete free-running run
of the compiled CFG ends in `MProg.lockRun tr st₀`. -/
theorem cfgAsyncRun_eq_lockRun {NW : Nat} (hNW : 0 < NW) (k : GKernel)
    {st₀ : BvWorkgroupState NW 32} {tr : MProg 32}
    (hT : GTrace k.body st₀ tr) (hD : DrfAlongLockstep tr st₀)
    (hCtrl : (compileKernel k).ctrlPure = true)
    (hP : k.body.checkAll instrCtrlPure (fun _ => true) = true)
    (hU : ∀ w w' : Fin NW, (st₀.waves w).sgprs = (st₀.waves w').sgprs ∧
      (st₀.waves w).scc = (st₀.waves w').scc)
    {stF : BvWorkgroupState NW 32} (hRun : CfgAsyncRun (compileKernel k) st₀ stF) :
    stF = MProg.lockRun tr st₀ := by
  obtain ⟨σ, hW, hEx⟩ := cfgAsyncRun_lockWalk hNW _ hCtrl hU hRun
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
  have hEx' : BvWgAsyncExec (MProg.toProg ((σ₁ ++ [Cdna3Instr.sEndpgm]).map (cfgItem (W := 32))))
      ⟨st₀, fun _ => 0⟩
      ⟨stF, fun _ => ((σ₁ ++ [Cdna3Instr.sEndpgm]).map (cfgItem (W := 32))).length⟩ := by
    rw [List.length_map]; exact hEx
  rw [MProg.async_eq_lockstep _ hNW (cfgItem_ops_local _) st₀ stF (hRef'.drf hD) hEx',
    hRef'.lockRun]

-- ===========================================================================
-- 4. The Generic Theorem
-- ===========================================================================

/-- **Free-running CFG correctness from one check.** If `hk.cfgAsyncCheck NW` holds and the store
bounds hold, every complete run of the compiled control-flow graph by free-running waves (each with
its own program counter, branching on its own condition flag, synchronising only at `s_barrier`)
ends in a state matching a `StrongIR` final state satisfying `Q`. -/
theorem lowerHKernel_cfgAsync_of_check {hk : HKernel} {NW : Nat} (hC : hk.cfgAsyncCheck NW = true)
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
      CfgAsyncRun (compileKernel (lowerHKernel hk))
        (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      ∃ hstF : HWgMatrixState NW, stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧ Q hstF := by
  intro stF hRun
  obtain ⟨hA, hCtrl, hP⟩ := HKernel.cfgAsyncCheck_sound hC
  have hNW : 0 < NW := by
    obtain ⟨_, F⟩ := HKernel.asyncCheck_sound hA
    have := F.nwGt
    omega
  obtain ⟨tr, hT, hD, hstF, hH, hL, hQ⟩ :=
    lowerHKernel_lockTrace_of_check hA ptrs u32s wgX wgY hBounds kernarg hka hbmInit wgZ hExecWP
  rw [cfgAsyncRun_eq_lockRun hNW _ hT hD hCtrl hP (fun _ _ => ⟨rfl, rfl⟩) hRun]
  exact ⟨hstF, hH, hL, hQ⟩

-- ===========================================================================
-- 5. End-to-End
-- ===========================================================================

/-- **Vertical soundness with free-running waves on the CFG.** The conclusion of
`strongIR_wgMatrix_to_elfCo_opt_sound` (the `.co` certificate and the lock-step execution of the
fallthrough-elided program) together with the conclusion of `lowerHKernel_cfgAsync_of_check` for
the verified kernel's compiled program `vk.compiled = compileKernel vk.kernel` (every complete
free-running run of its control-flow graph satisfies `Q`). -/
theorem strongIR_wgMatrix_to_elfCo_opt_cfgAsync_sound {NW : Nat} (hk : HKernel)
    (vk : VerifiedKernel) (noteBytes : ByteArray)
    (hVk : vk.kernel = lowerHKernel hk)
    (hwf : hk.wfForWgMatrixRefinement NW = true)
    (hEnc : checkProgramEncodeBool vk.compiledOptimized = true)
    (hKa32 : vk.compiledOptimized.abi.kernargBytes < 2 ^ 32)
    (hC : hk.cfgAsyncCheck NW = true)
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
      CfgAsyncRun vk.compiled
        (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      ∃ hstF : HWgMatrixState NW, stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧ Q hstF) := by
  have hComp : vk.compiled = compileKernel (lowerHKernel hk) := by
    rw [← hVk]; rfl
  refine ⟨strongIR_wgMatrix_to_elfCo_opt_sound hk vk noteBytes hVk hwf hEnc hKa32 ptrs u32s
      kernarg hka hbmInit wgX wgY wgZ hExecWP, fun stF hRun => ?_⟩
  rw [hComp] at hRun
  exact lowerHKernel_cfgAsync_of_check hC ptrs u32s wgX wgY hBounds kernarg hka hbmInit wgZ
    hExecWP stF hRun

-- ===========================================================================
-- 6. Per-Kernel Instances (the kernels of `GemmAsync` and `GemmEpilogueAsync`)
-- ===========================================================================

open OpLean.High.Examples

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
theorem gemm128Ablation2x4Hoisted1Deep_cfgAsyncCheck :
    gemm128Ablation2x4Hoisted1DeepHK.cfgAsyncCheck 8 = true := by decide

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
theorem multiWaveWmmaGemm128FastRdna3_cfgAsyncCheck :
    multiWaveWmmaGemm128FastRdna3HK.cfgAsyncCheck 8 = true := by decide

set_option maxHeartbeats 800000 in
/-- **Gemm-IR-1 (one-deep prefetch) on the free-running CFG.** Every complete run of the
compiled control-flow graph from the ABI initial state by eight free-running waves (each with its
own program counter and condition flag, synchronising only at `s_barrier`) ends — whatever the interleaving — in a state whose `128×128` output tile holds
`wmmaBlockDotBv Amat BmatT (2 * KH + 1)` and whose other global memory is unchanged. -/
theorem gemm128Ablation2x4Hoisted1Deep_cfgAsync_refines_hbm_bv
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
      CfgAsyncRun (compileKernel (lowerHKernel gemm128Ablation2x4Hoisted1DeepHK))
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
  obtain ⟨hstF, hH, _, hQ⟩ := lowerHKernel_cfgAsync_of_check gemm128Ablation2x4Hoisted1Deep_cfgAsyncCheck
    ptrs u32s wgX wgY (gemm128_storeBounds (fun x hx => gemm128Ablation2x4Hoisted1Deep_storeSites ▸ hx)
      u32s wgX wgY hN128 hBoundC) kernarg hka hbmInit wgZ hWP stF hRun
  exact ⟨fun r c hr hc => by rw [hH]; exact hQ.1 r c hr hc, fun a ha => by rw [hH]; exact hQ.2 a ha⟩

set_option maxHeartbeats 800000 in
/-- **Gemm-IR (two-deep prefetch) on the free-running CFG.** As
`gemm128Ablation2x4Hoisted1Deep_cfgAsync_refines_hbm_bv`, for `K = 32 * (KH + 1)`. -/
theorem multiWaveWmmaGemm128FastRdna3_cfgAsync_refines_hbm_bv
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
      CfgAsyncRun (compileKernel (lowerHKernel multiWaveWmmaGemm128FastRdna3HK))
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
  obtain ⟨hstF, hH, _, hQ⟩ := lowerHKernel_cfgAsync_of_check multiWaveWmmaGemm128FastRdna3_cfgAsyncCheck
    ptrs u32s wgX wgY (gemm128_storeBounds (fun _ hx => hx) u32s wgX wgY hN128 hBoundC)
    kernarg hka hbmInit wgZ hWP stF hRun
  exact ⟨fun r c hr hc => by rw [hH]; exact hQ.1 r c hr hc, fun a ha => by rw [hH]; exact hQ.2 a ha⟩

set_option maxHeartbeats 800000 in
/-- Generic free-running CFG theorem for a hoisted `128×128` GEMM kernel with an element-wise
epilogue `f`, from `HKernel.cfgAsyncCheck`, its store sites, and its `StrongIR` judgment. -/
theorem gemm128Epilogue_cfgAsync_refines_hbm_bv {hk : HKernel}
    (hC : hk.cfgAsyncCheck 8 = true)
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
      CfgAsyncRun (compileKernel (lowerHKernel hk))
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
  obtain ⟨hstF, hH, _, hQ⟩ := lowerHKernel_cfgAsync_of_check hC ptrs u32s wgX wgY
    (gemm128_storeBounds hSites u32s wgX wgY hN128 hBoundC) kernarg hka hbmInit wgZ hWP stF hRun
  exact ⟨fun r c hr hc => by rw [hH]; exact hQ.1 r c hr hc, fun a ha => by rw [hH]; exact hQ.2 a ha⟩

-- ===========================================================================
-- 6.1 `multiWaveWmmaGemm128ReluRdna3HK`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
theorem multiWaveWmmaGemm128ReluRdna3_cfgAsyncCheck :
    multiWaveWmmaGemm128ReluRdna3HK.cfgAsyncCheck 8 = true := by decide

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128ReluRdna3HK` on the free-running CFG.** As
`multiWaveWmmaGemm128FastRdna3_cfgAsync_refines_hbm_bv`, with the postcondition of
`multiWaveWmmaGemm128ReluRdna3_wg_refines_hbm_bv`. -/
theorem multiWaveWmmaGemm128ReluRdna3_cfgAsync_refines_hbm_bv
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
      CfgAsyncRun (compileKernel (lowerHKernel multiWaveWmmaGemm128ReluRdna3HK))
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
  gemm128Epilogue_cfgAsync_refines_hbm_bv multiWaveWmmaGemm128ReluRdna3_cfgAsyncCheck multiWaveWmmaGemm128ReluRdna3_storeSites
    (fun x => bvEvalValuOp .fmax x 0#32 0#32)
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_relu_rdna3" "mw128_relu_wmma_gemm_grid" [] (some mw128ReluEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => bvEvalValuOp .fmax x 0#32 0#32)
      (multiWaveWmmaGemm128ReluRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 6.2 `multiWaveWmmaGemm128ScaleRdna3HK`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
theorem multiWaveWmmaGemm128ScaleRdna3_cfgAsyncCheck :
    multiWaveWmmaGemm128ScaleRdna3HK.cfgAsyncCheck 8 = true := by decide

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128ScaleRdna3HK` on the free-running CFG.** As
`multiWaveWmmaGemm128FastRdna3_cfgAsync_refines_hbm_bv`, with the postcondition of
`multiWaveWmmaGemm128ScaleRdna3_wg_refines_hbm_bv`. -/
theorem multiWaveWmmaGemm128ScaleRdna3_cfgAsync_refines_hbm_bv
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
      CfgAsyncRun (compileKernel (lowerHKernel multiWaveWmmaGemm128ScaleRdna3HK))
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
  gemm128Epilogue_cfgAsync_refines_hbm_bv multiWaveWmmaGemm128ScaleRdna3_cfgAsyncCheck multiWaveWmmaGemm128ScaleRdna3_storeSites
    (fun x => f32Mul x (u32s 3))
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_scale_rdna3" "mw128_scale_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => f32Mul x (u32s 3))
      (multiWaveWmmaGemm128ScaleRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 6.3 `multiWaveWmmaGemm128BiasAddRdna3HK`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
theorem multiWaveWmmaGemm128BiasAddRdna3_cfgAsyncCheck :
    multiWaveWmmaGemm128BiasAddRdna3HK.cfgAsyncCheck 8 = true := by decide

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128BiasAddRdna3HK` on the free-running CFG.** As
`multiWaveWmmaGemm128FastRdna3_cfgAsync_refines_hbm_bv`, with the postcondition of
`multiWaveWmmaGemm128BiasAddRdna3_wg_refines_hbm_bv`. -/
theorem multiWaveWmmaGemm128BiasAddRdna3_cfgAsync_refines_hbm_bv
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
      CfgAsyncRun (compileKernel (lowerHKernel multiWaveWmmaGemm128BiasAddRdna3HK))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128BiasAddRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            f32Add (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  gemm128Epilogue_cfgAsync_refines_hbm_bv multiWaveWmmaGemm128BiasAddRdna3_cfgAsyncCheck multiWaveWmmaGemm128BiasAddRdna3_storeSites
    (fun x => f32Add x (u32s 3))
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_bias_add_rdna3" "mw128_bias_add_wmma_gemm_grid" ["BETA"] (some mw128BiasAddEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => f32Add x (u32s 3))
      (multiWaveWmmaGemm128BiasAddRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 6.4 `multiWaveWmmaGemm128ScaleReluRdna3HK`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
theorem multiWaveWmmaGemm128ScaleReluRdna3_cfgAsyncCheck :
    multiWaveWmmaGemm128ScaleReluRdna3HK.cfgAsyncCheck 8 = true := by decide

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128ScaleReluRdna3HK` on the free-running CFG.** As
`multiWaveWmmaGemm128FastRdna3_cfgAsync_refines_hbm_bv`, with the postcondition of
`multiWaveWmmaGemm128ScaleReluRdna3_wg_refines_hbm_bv`. -/
theorem multiWaveWmmaGemm128ScaleReluRdna3_cfgAsync_refines_hbm_bv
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
      CfgAsyncRun (compileKernel (lowerHKernel multiWaveWmmaGemm128ScaleReluRdna3HK))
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
  gemm128Epilogue_cfgAsync_refines_hbm_bv multiWaveWmmaGemm128ScaleReluRdna3_cfgAsyncCheck multiWaveWmmaGemm128ScaleReluRdna3_storeSites
    (fun x => bvEvalValuOp .fmax (f32Mul x (u32s 3)) 0#32 0#32)
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_scale_relu_rdna3" "mw128_scale_relu_wmma_gemm_grid" ["ALPHA"] (some mw128ScaleReluEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => bvEvalValuOp .fmax (f32Mul x (u32s 3)) 0#32 0#32)
      (multiWaveWmmaGemm128ScaleReluRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 6.5 `multiWaveWmmaGemm128AffineRdna3HK`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
theorem multiWaveWmmaGemm128AffineRdna3_cfgAsyncCheck :
    multiWaveWmmaGemm128AffineRdna3HK.cfgAsyncCheck 8 = true := by decide

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128AffineRdna3HK` on the free-running CFG.** As
`multiWaveWmmaGemm128FastRdna3_cfgAsync_refines_hbm_bv`, with the postcondition of
`multiWaveWmmaGemm128AffineRdna3_wg_refines_hbm_bv`. -/
theorem multiWaveWmmaGemm128AffineRdna3_cfgAsync_refines_hbm_bv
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
      CfgAsyncRun (compileKernel (lowerHKernel multiWaveWmmaGemm128AffineRdna3HK))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128AffineRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            f32Add (f32Mul (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3)) (u32s 4)) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  gemm128Epilogue_cfgAsync_refines_hbm_bv multiWaveWmmaGemm128AffineRdna3_cfgAsyncCheck multiWaveWmmaGemm128AffineRdna3_storeSites
    (fun x => f32Add (f32Mul x (u32s 3)) (u32s 4))
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_affine_rdna3" "mw128_affine_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => f32Add (f32Mul x (u32s 3)) (u32s 4))
      (multiWaveWmmaGemm128AffineRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 6.6 `multiWaveWmmaGemm128AffineReluRdna3HK`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
theorem multiWaveWmmaGemm128AffineReluRdna3_cfgAsyncCheck :
    multiWaveWmmaGemm128AffineReluRdna3HK.cfgAsyncCheck 8 = true := by decide

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128AffineReluRdna3HK` on the free-running CFG.** As
`multiWaveWmmaGemm128FastRdna3_cfgAsync_refines_hbm_bv`, with the postcondition of
`multiWaveWmmaGemm128AffineReluRdna3_wg_refines_hbm_bv`. -/
theorem multiWaveWmmaGemm128AffineReluRdna3_cfgAsync_refines_hbm_bv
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
      CfgAsyncRun (compileKernel (lowerHKernel multiWaveWmmaGemm128AffineReluRdna3HK))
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
  gemm128Epilogue_cfgAsync_refines_hbm_bv multiWaveWmmaGemm128AffineReluRdna3_cfgAsyncCheck multiWaveWmmaGemm128AffineReluRdna3_storeSites
    (fun x => bvEvalValuOp .fmax (f32Add (f32Mul x (u32s 3)) (u32s 4)) 0#32 0#32)
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_affine_relu_rdna3" "mw128_affine_relu_wmma_gemm_grid" ["ALPHA", "BETA"] (some mw128AffineReluEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => bvEvalValuOp .fmax (f32Add (f32Mul x (u32s 3)) (u32s 4)) 0#32 0#32)
      (multiWaveWmmaGemm128AffineReluRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 6.7 `multiWaveWmmaGemm128Exp2Rdna3HK`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
theorem multiWaveWmmaGemm128Exp2Rdna3_cfgAsyncCheck :
    multiWaveWmmaGemm128Exp2Rdna3HK.cfgAsyncCheck 8 = true := by decide

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128Exp2Rdna3HK` on the free-running CFG.** As
`multiWaveWmmaGemm128FastRdna3_cfgAsync_refines_hbm_bv`, with the postcondition of
`multiWaveWmmaGemm128Exp2Rdna3_wg_refines_hbm_bv`. -/
theorem multiWaveWmmaGemm128Exp2Rdna3_cfgAsync_refines_hbm_bv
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
      CfgAsyncRun (compileKernel (lowerHKernel multiWaveWmmaGemm128Exp2Rdna3HK))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128Exp2Rdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            bvEvalValuOp .exp (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) 0#32 0#32) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  gemm128Epilogue_cfgAsync_refines_hbm_bv multiWaveWmmaGemm128Exp2Rdna3_cfgAsyncCheck multiWaveWmmaGemm128Exp2Rdna3_storeSites
    (fun x => bvEvalValuOp .exp x 0#32 0#32)
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_exp2_rdna3" "mw128_exp2_wmma_gemm_grid" [] (some mw128Exp2Epilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => bvEvalValuOp .exp x 0#32 0#32)
      (multiWaveWmmaGemm128Exp2Rdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 6.8 `multiWaveWmmaGemm128SquareRdna3HK`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
theorem multiWaveWmmaGemm128SquareRdna3_cfgAsyncCheck :
    multiWaveWmmaGemm128SquareRdna3HK.cfgAsyncCheck 8 = true := by decide

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128SquareRdna3HK` on the free-running CFG.** As
`multiWaveWmmaGemm128FastRdna3_cfgAsync_refines_hbm_bv`, with the postcondition of
`multiWaveWmmaGemm128SquareRdna3_wg_refines_hbm_bv`. -/
theorem multiWaveWmmaGemm128SquareRdna3_cfgAsync_refines_hbm_bv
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
      CfgAsyncRun (compileKernel (lowerHKernel multiWaveWmmaGemm128SquareRdna3HK))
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
  gemm128Epilogue_cfgAsync_refines_hbm_bv multiWaveWmmaGemm128SquareRdna3_cfgAsyncCheck multiWaveWmmaGemm128SquareRdna3_storeSites
    (fun x => f32Mul x x)
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_square_rdna3" "mw128_square_wmma_gemm_grid" [] (some mw128SquareEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => f32Mul x x)
      (multiWaveWmmaGemm128SquareRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

-- ===========================================================================
-- 6.9 `multiWaveWmmaGemm128ClampLowRdna3HK`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
set_option maxRecDepth 16384 in
set_option maxHeartbeats 32000000 in
theorem multiWaveWmmaGemm128ClampLowRdna3_cfgAsyncCheck :
    multiWaveWmmaGemm128ClampLowRdna3HK.cfgAsyncCheck 8 = true := by decide

set_option maxHeartbeats 800000 in
/-- **`multiWaveWmmaGemm128ClampLowRdna3HK` on the free-running CFG.** As
`multiWaveWmmaGemm128FastRdna3_cfgAsync_refines_hbm_bv`, with the postcondition of
`multiWaveWmmaGemm128ClampLowRdna3_wg_refines_hbm_bv`. -/
theorem multiWaveWmmaGemm128ClampLowRdna3_cfgAsync_refines_hbm_bv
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
      CfgAsyncRun (compileKernel (lowerHKernel multiWaveWmmaGemm128ClampLowRdna3HK))
        (abiInitBvWorkgroupState 8 32 (buildAbiConfig multiWaveWmmaGemm128ClampLowRdna3HK) hbmInit
          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
        (∀ r c : Nat, r < 128 → c < 128 →
          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =
            bvEvalValuOp .fmax (wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + 2) (128 * wgY + r) (128 * wgX + c)) (u32s 3) 0#32) ∧
        (∀ a : BitVec 64,
          (∀ r c : Nat, r < 128 → c < 128 →
            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →
          stF.hbm a = hbmInit a) :=
  gemm128Epilogue_cfgAsync_refines_hbm_bv multiWaveWmmaGemm128ClampLowRdna3_cfgAsyncCheck multiWaveWmmaGemm128ClampLowRdna3_storeSites
    (fun x => bvEvalValuOp .fmax x (u32s 3) 0#32)
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT hN128 hBoundC
    (wgFastGemm128_epilogue_execWP "multi_wave_wmma_gemm128_clamp_low_rdna3" "mw128_clamp_low_wmma_gemm_grid" ["LO"] (some mw128ClampLowEpilogue)
      ptrs u32s (fun _ h _ => by cases h; rfl) hbmInit wgX wgY Amat BmatT
      hInitA hInitB hBoundA hBoundB hN128 hBoundC (fun x => bvEvalValuOp .fmax x (u32s 3) 0#32)
      (multiWaveWmmaGemm128ClampLowRdna3_epilogue_ok ptrs u32s hbmInit wgX wgY Amat BmatT))

end OpLean.High
