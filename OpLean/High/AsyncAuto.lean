/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.AsyncLeaves
public import OpLean.High.AsyncStoreLeaf
public import OpLean.High.AsyncLowering
public import OpLean.High.MultiWaveGemmFastUnrollEnv
public import OpLean.High.VerticalSoundness

/-!
# Automatic Free-Running-Wave Correctness of Hoisted Kernels (`OpLean.High.AsyncAuto`)

`lowerHKernel_async_refines` needs five decidable checks, the address-hoisting spec, the two leaf
lemmas, and an environment `HMatUnrollEnv`. This file packages all of it behind a single Boolean
check and one arithmetic hypothesis:

* `HKernel.asyncCheck hk NW`: one decidable check collecting every static side condition
  (`HKernel.asyncCheck_sound` extracts the individual facts);
* `HStoreBoundsOk NW sites u32s wgX wgY`: the arithmetic part of `HMatUnrollEnv.hbmWriteBoundsOk`
  (column bound and 32-bit offset bound for every store site and wave);
* `HMatUnrollEnv.ofSingleTensor`: the generic environment for kernels whose stores all go to one
  tensor (its region is "that tensor" as a whole, so there is no non-aliasing assumption);
* `lowerHKernel_async_of_check`: the free-running-wave theorem from `asyncCheck`, `HStoreBoundsOk`
  and the `StrongIR` judgment;
* `strongIR_wgMatrix_to_elfCo_opt_async_sound`: the `.co`-level vertical soundness theorem and the
  free-running-wave theorem in one statement;
* `gemm128_storeBounds`: `HStoreBoundsOk` for the `128×128` GEMM store geometry.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

/-- The two leaf lemmas, packaged for the structural induction. -/
theorem leafLemmas_of_ctx {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites)
    (ctx : AsyncCtx hk NW hs) : LeafLemmas hk NW hs env where
  leaf := fun _ li live hNS hOk hOps hSel => asyncLeaf_traced env ctx li live hNS hOk hOps hSel
  store := fun srcAcc tid ld pe pt w lay li live hOk hSite hCanon =>
    asyncStoreLeaf_traced env ctx srcAcc tid ld pe pt w lay li live hOk hSite hCanon

-- ===========================================================================
-- 1. The Single Check
-- ===========================================================================

/-- The tensor id of the first store site (`0` if there is none). -/
def storeTensorOf : List (Nat × Nat × MatrixTileSpec) → Nat
  | [] => 0
  | x :: _ => x.1

/-- All store sites write the same tensor. -/
def singleStoreTensor (sites : List (Nat × Nat × MatrixTileSpec)) : Bool :=
  sites.all (·.1 == storeTensorOf sites)

omit [OpLean.Lang.HwFp] in
theorem singleStoreTensor_mem {sites : List (Nat × Nat × MatrixTileSpec)}
    (h : singleStoreTensor sites = true) {tid ld : Nat} {lay : MatrixTileSpec}
    (hm : (tid, ld, lay) ∈ sites) : tid = storeTensorOf sites := by
  have := List.all_eq_true.1 h _ hm
  simpa using this

/-- Launch and LDS-layout conditions under which the model describes the hardware: the argument
list is non-empty (only then is the kernarg segment pointer passed in `s[0:1]`, so that the
workgroup IDs start at `s2` as `abiInitBvWaveState` assumes), and every shared-memory tile starts
and strides at a 4-byte boundary (memory is modelled as one dword per byte address, which matches
the hardware only for 4-byte-aligned dword accesses). -/
def HKernel.launchLayoutOk (hk : HKernel) : Bool :=
  !(buildAbiConfig hk).args.isEmpty &&
  hk.smemTiles.all (fun s => s.offsetBytes % 4 == 0 && s.singleStageBytes % 4 == 0)

/-- Every static side condition of the free-running-wave theorem, as one decidable check. -/
def HKernel.asyncCheck (hk : HKernel) (NW : Nat) : Bool :=
  match hk.hoistMatrixAddrs with
  | none => false
  | some hs =>
      hk.wfForWgMatrixRefinement NW &&
      SmemLayoutSafe hk.smemTiles NW hk.body &&
      hk.body.checkSameEpochHbmSafe &&
      hk.body.checkLoadStoreEpochs &&
      hk.body.asyncOk hk NW hs [] true &&
      (emitAbiLoadPrologue hk).checkAll (fun ins => !instrTouchesMem ins) (fun _ => true) &&
      !(emitAbiLoadPrologue hk).hasBarrier &&
      decide (hk.u32Params.length ≤ regMapU32Slots) && decide (1 < NW) && decide (NW ≤ 16) &&
      singleStoreTensor hk.body.storeSites && hk.launchLayoutOk

/-- The facts certified by `HKernel.asyncCheck`. -/
structure HKernel.AsyncFacts (hk : HKernel) (NW : Nat) (hs : MatrixAddrHoistSpec) : Prop where
  hoist : hk.hoistMatrixAddrs = some hs
  wf : hk.wfForWgMatrixRefinement NW = true
  safe : SmemLayoutSafe hk.smemTiles NW hk.body = true
  hbm : hk.body.checkSameEpochHbmSafe = true
  loadStore : hk.body.checkLoadStoreEpochs = true
  async : hk.body.asyncOk hk NW hs [] true = true
  pro : (emitAbiLoadPrologue hk).checkAll (fun ins => !instrTouchesMem ins) (fun _ => true) = true
  proBar : (emitAbiLoadPrologue hk).hasBarrier = false
  u32Len : hk.u32Params.length ≤ regMapU32Slots
  nwGt : 1 < NW
  nwLe : NW ≤ 16
  single : singleStoreTensor hk.body.storeSites = true
  launch : hk.launchLayoutOk = true

omit [OpLean.Lang.HwFp] in
theorem HKernel.asyncCheck_sound {hk : HKernel} {NW : Nat} (h : hk.asyncCheck NW = true) :
    ∃ hs, hk.AsyncFacts NW hs := by
  unfold HKernel.asyncCheck at h
  split at h
  · exact absurd h Bool.false_ne_true
  · rename_i hs hHoist
    simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at h
    obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hwf, hSafe⟩, hHbm⟩, hLS⟩, hAsync⟩, hPro⟩, hProBar⟩, hU⟩, hGt⟩, hLe⟩, hSingle⟩,
      hLaunch⟩ := h
    exact ⟨hs, ⟨hHoist, hwf, hSafe, hHbm, hLS, hAsync, hPro, hProBar, hU, hGt, hLe, hSingle,
      hLaunch⟩⟩

omit [OpLean.Lang.HwFp] in
theorem HKernel.AsyncFacts.ctx {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    (F : hk.AsyncFacts NW hs) : AsyncCtx hk NW hs :=
  ⟨F.hoist, F.safe, F.u32Len, F.nwGt, F.nwLe⟩

-- ===========================================================================
-- 2. The Generic Environment
-- ===========================================================================

/-- Arithmetic store bounds (the first two components of `HMatUnrollEnv.hbmWriteBoundsOk`): for
every store site and every wave, the wave's `16×16` tile stays inside the leading dimension and
its byte offsets fit in 32 bits. -/
def HStoreBoundsOk (NW : Nat) (sites : List (Nat × Nat × MatrixTileSpec))
    (u32s : Nat → BitVec 32) (wgX wgY : Nat) : Prop :=
  ∀ (tid ldParamId : Nat) (lay : MatrixTileSpec), (tid, ldParamId, lay) ∈ sites →
    (∀ w : Fin NW,
      evalStoreColBase lay wgX NW + 16 * waveGridCol w.val lay + 16 ≤ (u32s ldParamId).toNat) ∧
    (∀ w : Fin NW,
      4 * ((evalStoreRowBase lay wgX wgY NW u32s + 16 * waveGridRow w.val lay + 16) *
          (u32s ldParamId).toNat +
        (evalStoreColBase lay wgX NW + 16 * waveGridCol w.val lay + 16)) < 2 ^ 32)

/-- Environment for store sites that all write one tensor. Its output region is that tensor as a
whole, so the only obligations are the arithmetic store bounds. -/
def HMatUnrollEnv.ofSingleTensor {NW : Nat} (sites : List (Nat × Nat × MatrixTileSpec))
    (hSingle : singleStoreTensor sites = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (wgX wgY : Nat)
    (hBounds : HStoreBoundsOk NW sites u32s wgX wgY) : HMatUnrollEnv NW sites where
  ptrs := ptrs
  u32s := u32s
  wgX := wgX
  wgY := wgY
  loopTrips := fun _ => 0
  branchTaken := fun _ => false
  tidRegion := fun t _ => t = storeTensorOf sites
  tidDisjoint := fun _ _ _ hne h => hne (h.1.trans h.2.symm)
  hbmWriteBoundsOk := fun tid ld lay hSite =>
    ⟨(hBounds tid ld lay hSite).1, (hBounds tid ld lay hSite).2,
      fun _ _ _ _ => singleStoreTensor_mem hSingle hSite⟩

omit [OpLean.Lang.HwFp] in
theorem HStoreBoundsOk.mono {NW : Nat} {sites sites' : List (Nat × Nat × MatrixTileSpec)}
    {u32s : Nat → BitVec 32} {wgX wgY : Nat} (h : HStoreBoundsOk NW sites' u32s wgX wgY)
    (hSub : ∀ x ∈ sites, x ∈ sites') : HStoreBoundsOk NW sites u32s wgX wgY :=
  fun tid ld lay hSite => h tid ld lay (hSub _ hSite)

omit [OpLean.Lang.HwFp] in
/-- The store bounds of the `128×128` GEMM store geometry (the store sites of
`multiWaveWmmaGemm128FastRdna3HK`, or any subset) follow from `hN128` and `hBoundC`. -/
theorem gemm128_storeBounds {sites : List (Nat × Nat × MatrixTileSpec)}
    (hSub : ∀ x ∈ sites, x ∈ multiWaveWmmaGemm128FastRdna3HK.body.storeSites)
    (u32s : Nat → BitVec 32) (wgX wgY : Nat)
    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)
    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :
    HStoreBoundsOk 8 sites u32s wgX wgY := fun tid ld lay hSite =>
  have hB := gemm128Fast_hbmWriteBoundsOk (fun _ => 0) u32s wgX wgY
    (fun _ => 4 * ((128 * wgY + 127) * (u32s 1).toNat + (128 * wgX + 128))) hN128 hBoundC
    (Nat.le_refl _) tid ld lay (hSub _ hSite)
  ⟨hB.1, hB.2.1⟩

-- ===========================================================================
-- 3. The Generic Theorem
-- ===========================================================================

/-- **Free-running-wave correctness from one check.** If `hk.asyncCheck NW` holds and the store
bounds hold, every free-running-wave execution (`BvWgAsyncExec`) of the instruction trace of the
compiled kernel body ends in a state matching a `StrongIR` final state satisfying `Q`. -/
theorem lowerHKernel_async_of_check {hk : HKernel} {NW : Nat} (hC : hk.asyncCheck NW = true)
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
      ∀ stF : BvWorkgroupState NW 32,
        BvWgAsyncExec (MProg.toProg tr)
          ⟨abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
            (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ), fun _ => 0⟩
          ⟨stF, fun _ => tr.length⟩ →
        ∃ hstF : HWgMatrixState NW, stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧ Q hstF := by
  obtain ⟨hs, F⟩ := HKernel.asyncCheck_sound hC
  let env := HMatUnrollEnv.ofSingleTensor hk.body.storeSites F.single ptrs u32s wgX wgY hBounds
  exact lowerHKernel_async_refines env F.hoist (leafLemmas_of_ctx env F.ctx) F.wf F.safe F.hbm
    F.loadStore F.async F.pro F.proBar kernarg hka hbmInit wgZ hExecWP

-- ===========================================================================
-- 4. End-to-End
-- ===========================================================================

/-- **Vertical soundness with free-running waves.** The conclusion of
`strongIR_wgMatrix_to_elfCo_opt_sound` (the `.co` certificate and the lock-step execution of the
fallthrough-elided program) together with the conclusion of `lowerHKernel_async_of_check` (every
free-running-wave execution of the compiled body's instruction trace satisfies `Q`). -/
theorem strongIR_wgMatrix_to_elfCo_opt_async_sound {NW : Nat} (hk : HKernel) (vk : VerifiedKernel)
    (noteBytes : ByteArray)
    (hVk : vk.kernel = lowerHKernel hk)
    (hwf : hk.wfForWgMatrixRefinement NW = true)
    (hEnc : checkProgramEncodeBool vk.compiledOptimized = true)
    (hKa32 : vk.compiledOptimized.abi.kernargBytes < 2 ^ 32)
    (hC : hk.asyncCheck NW = true)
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
    (∃ tr : MProg 32,
      GTrace (lowerHKernel hk).body
        (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) tr ∧
      ∀ stF : BvWorkgroupState NW 32,
        BvWgAsyncExec (MProg.toProg tr)
          ⟨abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
            (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ), fun _ => 0⟩
          ⟨stF, fun _ => tr.length⟩ →
        ∃ hstF : HWgMatrixState NW, stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧ Q hstF) :=
  ⟨strongIR_wgMatrix_to_elfCo_opt_sound hk vk noteBytes hVk hwf hEnc hKa32 ptrs u32s kernarg hka
      hbmInit wgX wgY wgZ hExecWP,
    lowerHKernel_async_of_check hC ptrs u32s wgX wgY hBounds kernarg hka hbmInit wgZ hExecWP⟩

end OpLean.High
