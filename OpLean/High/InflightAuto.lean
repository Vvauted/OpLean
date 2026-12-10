/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.InflightGeneric
public import OpLean.High.InflightCrossCerts

/-!
# In-Flight Memory Operations on the Compiled Kernels (`OpLean.High.InflightAuto`)

Plugs the generic core of `OpLean.High.InflightGeneric` (the workgroup link
`inflightWorkgroupLink` of `OpLean.Lang.InflightGroup` packaged as `inflight_of_lockTraceCert`)
into the kernel theorems of `OpLean.High.CfgAsyncAuto` / `OpLean.High.CfgAsyncElided`. The
in-flight semantics with fallthrough (`InflightFtRun`), `inflightFtRun_compileKernel` and
`lockWalk_drf_lockRun` live in `OpLean.High.InflightGeneric`.

* `HKernel.inflightCheck`: `HKernel.cfgAsyncCheck` plus the decidable side conditions
  `progInflightWf`, `crossCheck` of the compiled program, and the hardware-coherence condition
  `wgpTailCheck` (WGP mode: no global load after a global store of an earlier barrier epoch; not
  used by the proofs, it delimits the kernels for which the coherent-`hbm` model is faithful, see
  `OpLean.Lang.InflightWgp`); `HKernel.inflightCheck_gkernel`: it implies the generic
  `GKernel.inflightCheck` of the lowered kernel;
* `lowerHKernel_inflight_of_check` (generic, compiled CFG), `lowerHKernel_inflightFt_of_check`
  (generic, elided CFG), `strongIR_wgMatrix_to_elfCo_opt_inflight_sound` (end to end): from
  `HKernel.inflightCheck` and `CfgSafe` of the compiled program's scoreboard CFG (which every
  `VerifiedKernel` of the kernel provides: `cfgSafe_of_verified`; or `checkSyncAuto`:
  `cfgSafe_of_checkSyncAuto`), every complete in-flight free-running run satisfies the `StrongIR`
  postcondition. The proof is the generic `inflight_of_lockTraceCert` applied to the certificate
  `lockTraceCert_of_asyncCheck`;
* `…_inflightCheck`, `…_cfgSafe`, `…_inflight_refines_hbm_bv`: the eleven hoisted `128×128` GEMM
  kernels, for the emitted program under `InflightFtRun`. `crossCheck` of each compiled kernel is
  proved in `OpLean.High.InflightCrossCerts` from chunked `decide +kernel` facts (a single
  `decide +kernel` on `crossCheck` needs more than 10 GB for the larger kernels).
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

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

omit [OpLean.Lang.HwFp] in
theorem HKernel.inflightCheck_sound {hk : HKernel} {NW : Nat} (h : hk.inflightCheck NW = true) :
    hk.cfgAsyncCheck NW = true ∧ progInflightWf (compileKernel (lowerHKernel hk)) = true ∧
      wgpTailCheck (compileKernel (lowerHKernel hk)) = true ∧
      crossCheck (compileKernel (lowerHKernel hk)) = true := by
  unfold HKernel.inflightCheck at h
  simp only [Bool.and_eq_true] at h
  exact ⟨h.1.1.1, h.1.1.2, h.1.2, h.2⟩

omit [OpLean.Lang.HwFp] in
/-- Assemble `HKernel.inflightCheck` from its four parts. -/
theorem HKernel.inflightCheck_of {hk : HKernel} {NW : Nat} (hC : hk.cfgAsyncCheck NW = true)
    (hW : progInflightWf (compileKernel (lowerHKernel hk)) = true)
    (hS : wgpTailCheck (compileKernel (lowerHKernel hk)) = true)
    (hX : crossCheck (compileKernel (lowerHKernel hk)) = true) : hk.inflightCheck NW = true := by
  unfold HKernel.inflightCheck
  rw [hC, hW, hS, hX]
  rfl

/-- `HKernel.inflightCheck` implies the generic `GKernel.inflightCheck` of the lowered kernel. -/
theorem HKernel.inflightCheck_gkernel {hk : HKernel} {NW : Nat} (h : hk.inflightCheck NW = true) :
    (lowerHKernel hk).inflightCheck NW 32 = true := by
  obtain ⟨hC, hW, hG, hX⟩ := HKernel.inflightCheck_sound h
  exact HKernel.cfgAsyncCheck_gkernelInflightCheck hC hW hG hX

omit [OpLean.Lang.HwFp] in
/-- Scoreboard safety of the compiled program from any verified kernel of `hk`. -/
theorem cfgSafe_of_verified {hk : HKernel} (vk : VerifiedKernel) (hVk : vk.kernel = lowerHKernel hk) :
    CfgSafe (compileKernel (lowerHKernel hk)).toSbCfg := by
  have h := vk.compiled_cfgSafe
  unfold VerifiedKernel.compiled at h
  rw [hVk] at h
  exact h

omit [OpLean.Lang.HwFp] in
/-- Scoreboard safety of the compiled program from the `checkSyncAuto` fact that
`compileToVerifiedKernel` takes. -/
theorem cfgSafe_of_checkSyncAuto {hk : HKernel} {postS : AbsScoreboard}
    (h : checkSyncAuto (lowerHKernel hk).arch emptyAbs (lowerHKernel hk).body = some postS) :
    CfgSafe (compileKernel (lowerHKernel hk)).toSbCfg :=
  compileKernel_toSbCfg_safe _ (checkSyncAuto_sound _ _ _ _ h)

-- ===========================================================================
-- 3. The Generic Theorems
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
  obtain ⟨hC, _, _, _⟩ := HKernel.inflightCheck_sound hI
  exact inflight_of_lockTraceCert (HKernel.inflightCheck_gkernel hI) hSafe
    (ctrlUniform_abiInit _ _ _ _ _ _ _ _)
    (lockTraceCert_of_asyncCheck (HKernel.cfgAsyncCheck_sound hC).1 ptrs u32s wgX wgY hBounds
      kernarg hka hbmInit wgZ hExecWP)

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
      ∃ hstF : HWgMatrixState NW, stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧ Q hstF := by
  obtain ⟨hC, _, _, _⟩ := HKernel.inflightCheck_sound hI
  exact inflightFt_of_lockTraceCert (HKernel.inflightCheck_gkernel hI) hSafe
    (ctrlUniform_abiInit _ _ _ _ _ _ _ _)
    (lockTraceCert_of_asyncCheck (HKernel.cfgAsyncCheck_sound hC).1 ptrs u32s wgX wgY hBounds
      kernarg hka hbmInit wgZ hExecWP)

-- ===========================================================================
-- 4. End-to-End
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
-- 5. Per-Kernel Instances (the kernels of `GemmAsync` and `GemmEpilogueAsync`)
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
-- 5.1 `multiWaveWmmaGemm128ReluRdna3HK`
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
-- 5.2 `multiWaveWmmaGemm128ScaleRdna3HK`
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
-- 5.3 `multiWaveWmmaGemm128BiasAddRdna3HK`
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
-- 5.4 `multiWaveWmmaGemm128ScaleReluRdna3HK`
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
-- 5.5 `multiWaveWmmaGemm128AffineRdna3HK`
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
-- 5.6 `multiWaveWmmaGemm128AffineReluRdna3HK`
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
-- 5.7 `multiWaveWmmaGemm128Exp2Rdna3HK`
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
-- 5.8 `multiWaveWmmaGemm128SquareRdna3HK`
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
-- 5.9 `multiWaveWmmaGemm128ClampLowRdna3HK`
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
